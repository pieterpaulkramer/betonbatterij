"""Cross-implementation compatibility tests for ZOH, Tobit, and Kalman/Tape.

Covers three independent cross-verification layers 100% inside `tests/`:
1. 3x ZOH discretization parity (`zoh_kalman` vs 65-digit `Decimal` Van Loan vs
   `scipy.signal.cont2discrete` + `S`-balanced 6x6 `scipy.linalg.expm`).
2. 2x Normal & Tobit deadband parity (`zoh_kalman` vs `scipy.stats.norm` and
   `scipy.stats.truncnorm`, covering unclipped interior, clipped, and tail cases).
3. 2x Internal `domain/twin/` Kalman & open-loop rollout parity (`matrix_ref` vs
   `kalman_tape`) across all 11 operational regimes and `get_zone_tape` caching.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import linalg as scipy_linalg  # type: ignore[import-untyped]
from scipy import signal as scipy_signal
from scipy import stats as scipy_stats

from custom_components.betonbatterij import const
from custom_components.betonbatterij.domain import contracts
from custom_components.betonbatterij.domain.twin import (
    episode_bank,
    evaluation,
    kalman_tape,
    preprocessing,
    priors,
    zoh_kalman,
    zone_calibration,
)
from tests.conftest import utc_ts as _utc_ts
from tests.test_calibration import _generate_calibration_dataset
from tests.test_zoh_kalman import decimal_reference_zoh

type ZohImpl = Literal["ours", "decimal", "scipy"]
type KalmanImpl = Literal["matrix_ref", "kalman_tape"]


@dataclasses.dataclass(frozen=True, slots=True)
class ZohResult:
    """Shared ZOH discretization result DTO across `ours`, `decimal`, `scipy`."""

    a_d: tuple[tuple[float, float, float], ...]
    b_d: tuple[tuple[float, ...], ...]
    q_d: tuple[tuple[float, float, float], ...]


@dataclasses.dataclass(frozen=True, slots=True)
class KalmanTrajectory:
    """Shared Kalman state trajectory DTO across `matrix_ref` and `kalman_tape`."""

    t_air_c: tuple[float, ...]
    t_floor_c: tuple[float, ...]
    d_est_w: tuple[float, ...]


# ============================================================================
# Part 1: 3x ZOH Discretization Adapters (`ours`, 65-digit `Decimal`, `scipy`)
# ============================================================================
def _scipy_reference_zoh(
    params: contracts.ZoneParameters,
    dt_s: float,
    sigma_d_w: float,
    u_pump: float,
    q_fh_w: float,
    q_air_vent: float,
) -> ZohResult:
    """Computes `(A_d, B_d)` via `cont2discrete` and `Q_d` via `S`-balanced `expm`."""
    c_air = 3600.0 * params.c_air_wh_k
    c_floor = 3600.0 * params.c_floor_wh_k
    h_fh = 1000.0 / params.r_fh_k_kw
    tau_d = 3600.0 * params.tau_d_h
    h_oa = params.h_loss_w_k
    h_up = params.h_up_w_k
    h_down = params.h_down_w_k

    a_c = np.array(
        [
            [-(h_fh + h_oa + h_up) / c_air, h_fh / c_air, 1.0 / c_air],
            [h_fh / c_floor, -(h_fh + h_down) / c_floor, 0.0],
            [0.0, 0.0, -1.0 / tau_d],
        ],
        dtype=np.float64,
    )
    b_c = np.array(
        [
            [
                h_oa / c_air,
                h_up / c_air,
                0.0,
                (params.alpha_sol * params.a_sol_m2) / c_air,
                0.0,
                1.0 / c_air,
                1.0 / c_air,
            ],
            [
                0.0,
                0.0,
                h_down / c_floor,
                ((1.0 - params.alpha_sol) * params.a_sol_m2) / c_floor,
                1.0 / c_floor,
                0.0,
                0.0,
            ],
            [0.0] * 7,
        ],
        dtype=np.float64,
    )

    ad_sp, bd_sp, _, _, _ = scipy_signal.cont2discrete(
        (a_c, b_c, np.eye(3, dtype=np.float64), np.zeros((3, 7), dtype=np.float64)),
        dt_s,
        method="zoh",
    )
    ad_arr = np.asarray(ad_sp, dtype=np.float64)
    bd_arr = np.asarray(bd_sp, dtype=np.float64)

    qc00 = zoh_kalman.Q_AIR_BASE_K2_S + max(0.0, q_air_vent)
    qc11 = (
        zoh_kalman.Q_FLOOR_IDLE_K2_S
        + u_pump * (zoh_kalman.Q_FLOOR_PUMP_K2_S - zoh_kalman.Q_FLOOR_IDLE_K2_S)
        + ((0.08 * abs(q_fh_w)) ** 2) * zoh_kalman.TAU_HYDR_S / (c_floor * c_floor)
    )
    qc22 = (2.0 * sigma_d_w * sigma_d_w) / tau_d
    q_c = np.diag(np.array([qc00, qc11, qc22], dtype=np.float64))

    # S-balanced 6x6 Van Loan matrix with S = diag(1, 1, 1e-3).
    s_mat = np.diag(np.array([1.0, 1.0, 1.0e-3], dtype=np.float64))
    s_inv = np.diag(np.array([1.0, 1.0, 1.0e3], dtype=np.float64))
    a_tilde = s_mat @ a_c @ s_inv
    q_tilde = s_mat @ q_c @ s_mat
    m_vl = np.zeros((6, 6), dtype=np.float64)
    m_vl[:3, :3] = -a_tilde * dt_s
    m_vl[:3, 3:] = q_tilde * dt_s
    m_vl[3:, 3:] = a_tilde.T * dt_s

    exp_vl = np.asarray(scipy_linalg.expm(m_vl), dtype=np.float64)
    a_tilde_d: NDArray[np.float64] = exp_vl[3:, 3:].T
    q_tilde_d: NDArray[np.float64] = a_tilde_d @ exp_vl[:3, 3:]
    qd_arr: NDArray[np.float64] = s_inv @ q_tilde_d @ s_inv
    qd_arr = 0.5 * (qd_arr + qd_arr.T)

    return ZohResult(
        a_d=tuple(
            (float(ad_arr[i, 0]), float(ad_arr[i, 1]), float(ad_arr[i, 2]))
            for i in range(3)
        ),
        b_d=tuple(tuple(float(bd_arr[i, j]) for j in range(7)) for i in range(3)),
        q_d=tuple(
            (float(qd_arr[i, 0]), float(qd_arr[i, 1]), float(qd_arr[i, 2]))
            for i in range(3)
        ),
    )


def _discretize_zoh(
    impl: ZohImpl,
    params: contracts.ZoneParameters,
    *,
    dt_s: float,
    sigma_d_w: float,
    u_pump: float,
    q_fh_w: float,
    q_air_vent: float,
) -> ZohResult:
    """Dispatches ZOH discretization to `ours`, `decimal`, or `scipy`."""
    if impl == "ours":
        ad, bd, qd = zoh_kalman.discretize_zoh_3x3(
            params,
            dt_s=dt_s,
            sigma_d_w=sigma_d_w,
            u_pump=u_pump,
            q_fh_w=q_fh_w,
            q_air_vent=q_air_vent,
        )
        return ZohResult(
            a_d=tuple((float(r[0]), float(r[1]), float(r[2])) for r in ad),
            b_d=tuple(tuple(float(v) for v in r) for r in bd),
            q_d=tuple((float(r[0]), float(r[1]), float(r[2])) for r in qd),
        )
    if impl == "decimal":
        ad_d, bd_d, qd_d = decimal_reference_zoh(
            params, dt_s, sigma_d_w, u_pump, q_fh_w, q_air_vent=q_air_vent
        )
        return ZohResult(
            a_d=tuple((r[0], r[1], r[2]) for r in ad_d),
            b_d=tuple(tuple(r) for r in bd_d),
            q_d=tuple((r[0], r[1], r[2]) for r in qd_d),
        )
    return _scipy_reference_zoh(params, dt_s, sigma_d_w, u_pump, q_fh_w, q_air_vent)


class TestZohThreeWayCompatibility:
    """3-way ZOH parity across `zoh_kalman`, 65-digit `Decimal`, and SciPy."""

    @pytest.mark.parametrize("dt_s", [300.0, 10800.0])
    @pytest.mark.parametrize("q_air_vent", [0.0, zoh_kalman.Q_AIR_OPEN_WINDOW_K2_S])
    @pytest.mark.parametrize("zone", ["wk", "kantoor"])
    def test_zoh_3x_parity_ours_decimal_scipy(
        self,
        dt_s: float,
        q_air_vent: float,
        zone: contracts.ZoneId,
    ) -> None:
        """All three ZOH implementations agree on `A_d`, `B_d`, and `Q_d`."""
        params = priors.DAY1_PRIORS_WK if zone == "wk" else priors.DAY1_PRIORS_KT
        ours = _discretize_zoh(
            "ours",
            params,
            dt_s=dt_s,
            sigma_d_w=110.0,
            u_pump=0.85,
            q_fh_w=1850.0,
            q_air_vent=q_air_vent,
        )
        dec = _discretize_zoh(
            "decimal",
            params,
            dt_s=dt_s,
            sigma_d_w=110.0,
            u_pump=0.85,
            q_fh_w=1850.0,
            q_air_vent=q_air_vent,
        )
        sp = _discretize_zoh(
            "scipy",
            params,
            dt_s=dt_s,
            sigma_d_w=110.0,
            u_pump=0.85,
            q_fh_w=1850.0,
            q_air_vent=q_air_vent,
        )

        # Exact bit-for-bit symmetry on `ours.q_d`; approx symmetry on `dec` & `sp`.
        for i in range(3):
            for j in range(3):
                assert ours.q_d[i][j] == ours.q_d[j][i]
        for res in (dec, sp):
            for i in range(3):
                for j in range(3):
                    assert res.q_d[i][j] == pytest.approx(
                        res.q_d[j][i], rel=1e-14, abs=1e-18
                    )

        # `ours` vs 65-digit `Decimal` reference (strict machine-precision bounds).
        np.testing.assert_allclose(ours.a_d, dec.a_d, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(ours.b_d, dec.b_d, rtol=0.0, atol=1e-14)
        for i in range(3):
            for j in range(3):
                denom = max(1e-20, abs(dec.q_d[i][j]))
                assert abs(ours.q_d[i][j] - dec.q_d[i][j]) / denom < 1e-13

        # `ours` vs SciPy and `Decimal` vs SciPy.
        for candidate in (ours, dec):
            np.testing.assert_allclose(candidate.a_d, sp.a_d, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(candidate.b_d, sp.b_d, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(candidate.q_d, sp.q_d, rtol=1e-12, atol=1e-14)


# ============================================================================
# Part 2: 2x Normal & Tobit Deadband Parity (`zoh_kalman` vs `scipy.stats`)
# ============================================================================
def _scipy_tobit_reference(
    y_center: float,
    half_width_k: float,
    mu_minus: float,
    p00_minus: float,
    sigma_eps_k: float = 0.03,
) -> tuple[float, float, float, float]:
    """Computes `(e_eff, r_eff, raw_var_tn, z_mass)` using `scipy.stats.truncnorm`."""
    var_y = max(1e-10, p00_minus + sigma_eps_k * sigma_eps_k)
    sigma_y = math.sqrt(var_y)
    alpha = ((y_center - half_width_k) - mu_minus) / sigma_y
    beta = ((y_center + half_width_k) - mu_minus) / sigma_y

    z_mass = float(scipy_stats.norm.cdf(beta) - scipy_stats.norm.cdf(alpha))
    mean_raw, var_raw = scipy_stats.truncnorm.stats(alpha, beta, moments="mv")
    mean_tn = float(mean_raw)
    var_tn = float(var_raw)
    gamma_clipped = max(0.02, min(0.999, var_tn))
    one_minus_g = 1.0 - gamma_clipped
    s_eff = var_y / one_minus_g
    r_eff = max(sigma_eps_k * sigma_eps_k, s_eff - p00_minus)
    e_eff = (sigma_y * mean_tn) / one_minus_g
    return e_eff, r_eff, var_tn, z_mass


class TestTobitAndNormalCompatibility:
    """Verifies `_norm_pdf`, `_norm_cdf`, and `tobit_equivalent_innovation` vs SciPy."""

    @pytest.mark.parametrize(
        "z_val",
        [-6.0, -4.5, -3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0, 4.5, 6.0],
    )
    def test_standard_normal_pdf_and_cdf_match_scipy(self, z_val: float) -> None:
        """`_norm_pdf` and `_norm_cdf` match `scipy.stats.norm` across `[-6, 6]`."""
        assert zoh_kalman._norm_pdf(z_val) == pytest.approx(
            float(scipy_stats.norm.pdf(z_val)), rel=1e-13, abs=1e-14
        )
        assert zoh_kalman._norm_cdf(z_val) == pytest.approx(
            float(scipy_stats.norm.cdf(z_val)), rel=1e-13, abs=1e-14
        )

    @pytest.mark.parametrize(
        ("y_center", "half_width_k", "mu_minus", "p00_minus"),
        [
            (20.0, 0.10, 20.00, 0.015),
            (20.0, 0.10, 20.06, 0.015),
            (20.0, 0.10, 19.91, 0.012),
            (20.0, 0.10, 20.14, 0.008),
            (20.0, 0.10, 19.75, 0.006),
        ],
    )
    def test_tobit_unclipped_interior_matches_scipy_truncnorm(
        self,
        y_center: float,
        half_width_k: float,
        mu_minus: float,
        p00_minus: float,
    ) -> None:
        """Unclipped interior cases (`0.02 < var_tn < 0.999`) match `truncnorm`."""
        res = zoh_kalman.tobit_equivalent_innovation(
            y_center=y_center,
            half_width_k=half_width_k,
            mu_minus=mu_minus,
            p00_minus=p00_minus,
            sigma_eps_k=0.03,
        )
        assert res is not None
        e_ours, r_ours = res
        e_ref, r_ref, var_tn, z_mass = _scipy_tobit_reference(
            y_center=y_center,
            half_width_k=half_width_k,
            mu_minus=mu_minus,
            p00_minus=p00_minus,
            sigma_eps_k=0.03,
        )
        assert z_mass >= 1e-11
        assert 0.02 < var_tn < 0.999
        assert e_ours == pytest.approx(e_ref, rel=1e-11, abs=1e-12)
        assert r_ours == pytest.approx(r_ref, rel=1e-11, abs=1e-12)

    @pytest.mark.parametrize(
        ("half_width_k", "mu_minus", "p00_minus", "sigma_eps_k", "expect_low_clip"),
        [
            (0.10, 20.02, 1.0, 0.03, True),
            (0.10, 20.00, 1e-5, 0.01, False),
        ],
    )
    def test_tobit_clipped_variance_matches_scipy(
        self,
        half_width_k: float,
        mu_minus: float,
        p00_minus: float,
        sigma_eps_k: float,
        *,
        expect_low_clip: bool,
    ) -> None:
        """Both lower (`0.02`) and upper (`0.999`) `gamma_var` clip regimes match."""
        res = zoh_kalman.tobit_equivalent_innovation(
            y_center=20.0,
            half_width_k=half_width_k,
            mu_minus=mu_minus,
            p00_minus=p00_minus,
            sigma_eps_k=sigma_eps_k,
        )
        assert res is not None
        e_ours, r_ours = res
        e_ref, r_ref, var_tn, z_mass = _scipy_tobit_reference(
            y_center=20.0,
            half_width_k=half_width_k,
            mu_minus=mu_minus,
            p00_minus=p00_minus,
            sigma_eps_k=sigma_eps_k,
        )
        assert z_mass >= 1e-11
        if expect_low_clip:
            assert var_tn < 0.02
        else:
            assert var_tn > 0.999
        assert e_ours == pytest.approx(e_ref, rel=1e-11, abs=1e-12)
        assert r_ours == pytest.approx(r_ref, rel=1e-11, abs=1e-12)

    @pytest.mark.parametrize(
        ("mu_minus", "expected_boundary"),
        [
            (21.6, 20.1),
            (18.4, 19.9),
        ],
    )
    def test_tobit_extreme_tail_fallback(
        self,
        mu_minus: float,
        expected_boundary: float,
    ) -> None:
        """Extreme tails (`z_mass < 1e-11`) fall back to `(boundary - mu, 0.05^2)`."""
        y_center = 20.0
        half_width_k = 0.10
        p00_minus = 0.0016
        sigma_eps_k = 0.03
        sigma_y = math.sqrt(p00_minus + sigma_eps_k * sigma_eps_k)
        alpha = ((y_center - half_width_k) - mu_minus) / sigma_y
        beta = ((y_center + half_width_k) - mu_minus) / sigma_y
        z_mass = float(scipy_stats.norm.cdf(beta) - scipy_stats.norm.cdf(alpha))
        assert z_mass < 1e-11

        res = zoh_kalman.tobit_equivalent_innovation(
            y_center=y_center,
            half_width_k=half_width_k,
            mu_minus=mu_minus,
            p00_minus=p00_minus,
            sigma_eps_k=sigma_eps_k,
        )
        assert res is not None
        e_ours, r_ours = res
        assert e_ours == pytest.approx(expected_boundary - mu_minus, abs=1e-14)
        assert r_ours == pytest.approx(0.05 * 0.05, abs=1e-14)


# ============================================================================
# Part 3: 2x Internal Kalman & Rollout Parity (`matrix_ref` vs `kalman_tape`)
# ============================================================================
def _reconstruct_trajectory(
    impl: KalmanImpl,
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
    params: contracts.ZoneParameters,
    *,
    tape: kalman_tape.PrecomputedZoneTape | None = None,
) -> KalmanTrajectory:
    """Runs state reconstruction via `matrix_ref` or `kalman_tape` into a DTO."""
    if impl == "matrix_ref":
        states, _, _, _ = evaluation.reconstruct_kalman_states(hist, zone, params)
        return KalmanTrajectory(
            t_air_c=tuple(st.t_air_c for st in states),
            t_floor_c=tuple(st.t_floor_c for st in states),
            d_est_w=tuple(st.d_est_w for st in states),
        )
    tuples = (
        kalman_tape.reconstruct_states_on_tape(tape, params)
        if tape is not None
        else kalman_tape.reconstruct_states_tuples(hist, zone, params)
    )
    return KalmanTrajectory(
        t_air_c=tuple(st[0] for st in tuples),
        t_floor_c=tuple(st[1] for st in tuples),
        d_est_w=tuple(st[2] for st in tuples),
    )


def _assert_trajectories_match(
    ref: KalmanTrajectory,
    fast: KalmanTrajectory,
) -> None:
    """Asserts trajectory parity within `1e-11` (air/floor) and `1e-9` (d_est)."""
    assert len(ref.t_air_c) == len(fast.t_air_c) > 0
    for a_r, a_f, f_r, f_f, d_r, d_f in zip(
        ref.t_air_c,
        fast.t_air_c,
        ref.t_floor_c,
        fast.t_floor_c,
        ref.d_est_w,
        fast.d_est_w,
        strict=True,
    ):
        assert math.isfinite(a_r)
        assert math.isfinite(a_f)
        assert math.isfinite(f_r)
        assert math.isfinite(f_f)
        assert math.isfinite(d_r)
        assert math.isfinite(d_f)
        assert a_f == pytest.approx(a_r, abs=1e-11)
        assert f_f == pytest.approx(f_r, abs=1e-11)
        assert d_f == pytest.approx(d_r, abs=1e-9)


def _reference_rollout_window(
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
    k0: int,
    length_steps: int,
    state_init: tuple[float, float, float],
    params: contracts.ZoneParameters,
) -> tuple[list[float], list[float]]:
    """Step-by-step reference open-loop rollout via `zoh_kalman` & `preprocessing`."""
    exogs = preprocessing.build_zone_exog_list(hist, zone)
    t_meas = hist.t_air_wk_c if zone == "wk" else hist.t_air_kt_c
    st = contracts.ThermalState(
        t_air_c=state_init[0],
        t_floor_c=state_init[1],
        d_est_w=state_init[2],
    )
    errs: list[float] = []
    q_fhs: list[float] = []
    for s in range(1, length_steps + 1):
        idx = k0 + s
        q_fh_s = preprocessing.step_q_fh_for_params(
            hist, zone, idx, st.t_floor_c, params
        )
        q_ac_s = preprocessing.step_q_ac_for_params(hist, zone, idx, params)
        st = zoh_kalman.propagate_open_loop_step(
            state=st,
            params=params,
            exog=exogs[idx],
            q_fh_w=q_fh_s,
            q_ac_w=q_ac_s,
            dt_s=hist.dt_s[idx],
        )
        errs.append(st.t_air_c - t_meas[idx])
        q_fhs.append(q_fh_s)
    return errs, q_fhs


def _reference_window_residuals(
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
    params: contracts.ZoneParameters,
    window_specs: Sequence[kalman_tape.WindowSpec],
) -> list[float]:
    """Reference window residual evaluator via Kalman reconstruction + rollout."""
    exogs = preprocessing.build_zone_exog_list(hist, zone)
    states, _, _, _ = evaluation.reconstruct_kalman_states(hist, zone, params, exogs)
    t_meas = hist.t_air_wk_c if zone == "wk" else hist.t_air_kt_c
    out: list[float] = []
    for spec in window_specs:
        st0 = states[spec.k0]
        st = contracts.ThermalState(
            t_air_c=st0.t_air_c,
            t_floor_c=st0.t_floor_c,
            d_est_w=0.0,
        )
        ptr = 0
        for s in range(1, spec.length_steps + 1):
            idx = spec.k0 + s
            q_fh_s = preprocessing.step_q_fh_for_params(
                hist, zone, idx, st.t_floor_c, params
            )
            q_ac_s = preprocessing.step_q_ac_for_params(hist, zone, idx, params)
            st = zoh_kalman.propagate_open_loop_step(
                state=st,
                params=params,
                exog=exogs[idx],
                q_fh_w=q_fh_s,
                q_ac_w=q_ac_s,
                dt_s=hist.dt_s[idx],
            )
            if ptr < len(spec.sample_pts) and s == spec.sample_pts[ptr]:
                out.append((st.t_air_c - t_meas[idx]) * spec.w_factor)
                ptr += 1
    return out


def _assert_rollout_matches(
    hist: preprocessing.PreprocessedHistory,
    tape: kalman_tape.PrecomputedZoneTape,
    zone: contracts.ZoneId,
    k0: int,
    length_steps: int,
    state_init: tuple[float, float, float],
    params: contracts.ZoneParameters,
) -> None:
    """Asserts `rollout_open_loop_window_fast` matches reference on `errs` & `q_fhs`."""
    ad_std, bd_std, _, _, _ = zoh_kalman.discretize_ab_cached(params, 300.0)
    khx_ratio, khx_scale_act = preprocessing.compute_khx_scaling(
        params.k_hx_w_k, tape.hyd_k_hx
    )
    errs_fast, q_fhs_fast = kalman_tape.rollout_open_loop_window_fast(
        tape=tape,
        k0=k0,
        length_steps=length_steps,
        state_init=state_init,
        params=params,
        ad_std=ad_std,
        bd_std=bd_std,
        khx_ratio=khx_ratio,
        khx_scale_act=khx_scale_act,
    )
    errs_ref, q_fhs_ref = _reference_rollout_window(
        hist, zone, k0, length_steps, state_init, params
    )
    assert len(errs_fast) == len(errs_ref) == length_steps
    for ef, er, qf, qr in zip(errs_fast, errs_ref, q_fhs_fast, q_fhs_ref, strict=True):
        assert ef == pytest.approx(er, abs=1e-11)
        assert qf == pytest.approx(qr, abs=1e-9)


def _build_compact_columns(
    n_rows: int,
    *,
    u_pump: float = 0.0,
    u_bg: float = 0.0,
    u_kt: float = 0.0,
    t_buf_top: float = 31.0,
) -> dict[str, list[float | int]]:
    """Builds a minimal valid columnar slice for focused regime tests."""
    ts0 = _utc_ts(2026, 1, 20, 0, 0)
    clean_flag = const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG
    if u_pump > 0.5:
        clean_flag |= const.FLAG_PUMP_SEC_ON
    return {
        "ts_utc": [ts0 + k * 300 for k in range(n_rows)],
        "flags": [clean_flag] * n_rows,
        "t_air_wk_c": [20.0 + 0.04 * math.sin(k * 0.35) for k in range(n_rows)],
        "t_air_kantoor_c": [19.0 + 0.03 * math.cos(k * 0.3) for k in range(n_rows)],
        "t_out_dak_c": [4.0] * n_rows,
        "t_out_weather_c": [4.0] * n_rows,
        "t_out_hm_c": [4.0] * n_rows,
        "v_wind_ms": [2.5] * n_rows,
        "u_pump_sec": [u_pump] * n_rows,
        "u_eff_bg": [u_bg] * n_rows,
        "u_eff_kantoor": [u_kt] * n_rows,
        "t_buf_top_start_c": [t_buf_top] * n_rows,
        "t_buf_top_end_c": [t_buf_top] * n_rows,
        "t_buf_bot_start_c": [t_buf_top - 4.0] * n_rows,
        "t_buf_bot_end_c": [t_buf_top - 4.0] * n_rows,
        "f_comp_hz": [22.0 if u_pump > 0.5 else 0.0] * n_rows,
        "p_prim_th_w": [2200.0 if u_pump > 0.5 else 0.0] * n_rows,
        "v_prim_l_min": [15.0 if u_pump > 0.5 else 0.0] * n_rows,
        "p_el_ac_kt_w": [0.0] * n_rows,
        "ac_mode_code": [float(const.AC_MODE_OFF)] * n_rows,
        "t_floor_surf_meas_wk_c": [math.nan] * n_rows,
    }


class TestKalmanTapeCompatibility:
    """2x internal Kalman & rollout parity across all 11 regimes & tape caching."""

    def test_regimes_1_to_3_and_9_multiday_windows_khx_and_ac_defrost(self) -> None:
        """Regimes 1, 2, 3, 9: CV/wind/solar, AC+defrost, k_hx!=hyd_k_hx, harvest."""
        cand_wk = dataclasses.replace(
            priors.DAY1_PRIORS_WK,
            c_floor_wh_k=4820.0,
            r_fh_k_kw=2.21,
            h_loss_w_k=54.3,
            a_sol_m2=4.22,
            k_hx_w_k=295.0,
        )
        cand_kt = dataclasses.replace(
            priors.DAY1_PRIORS_KT,
            c_floor_wh_k=1980.0,
            r_fh_k_kw=4.35,
            h_loss_w_k=35.2,
            a_sol_m2=0.71,
            eta_ac=4.18,
            k_hx_w_k=82.0,
        )

        # Generate history under Day-1 hydraulics so cand k_hx != hist.hyd_k_hx.
        cols = _generate_calibration_dataset(
            n_days=6,
            params_wk=priors.DAY1_PRIORS_WK,
            params_kt=priors.DAY1_PRIORS_KT,
        )
        # Regime 1 wind variation & Regime 2 AC standby draw.
        for k in range(0, len(cols["ts_utc"]), 5):
            cols["v_wind_ms"][k] = 6.4
        for k in range(600, 612):
            cols["ac_mode_code"][k] = float(const.AC_MODE_OFF)
            cols["p_el_ac_kt_w"][k] = 15.0
        # Inject harvest flag (regime 9) and active CV + AC defrost (regimes 2 & 3).
        for k in range(520, 532):
            cols["flags"][k] = int(cols["flags"][k]) | const.FLAG_Z1_OFF_HARVEST
            cols["u_pump_sec"][k] = 1.0
            cols["u_eff_bg"][k] = 1.0
            cols["u_eff_kantoor"][k] = 1.0
            cols["f_comp_hz"][k] = 0.0
            cols["p_prim_th_w"][k] = 0.0
            cols["t_buf_top_start_c"][k] = 31.5
            cols["t_buf_top_end_c"][k] = 31.5
        for k in range(376, 396):
            cols["u_eff_kantoor"][k] = 1.0
        for k in range(380, 386):
            cols["flags"][k] = int(cols["flags"][k]) | const.FLAG_DEFROST_AC
            cols["ac_mode_code"][k] = float(const.AC_MODE_HEAT)
            cols["p_el_ac_kt_w"][k] = 520.0

        hist = preprocessing.preprocess_history_columns(cols)
        # Apply non-unit gamma_cal so harvest scaling is non-trivial.
        hist = dataclasses.replace(
            hist,
            gamma_cal=[1.12 if k % 2 == 0 else 0.91 for k in range(hist.n_rows)],
        )
        assert cand_wk.k_hx_w_k != hist.hyd_k_hx_wk
        assert cand_kt.k_hx_w_k != hist.hyd_k_hx_kt

        for zone, cand_p in (("wk", cand_wk), ("kantoor", cand_kt)):
            z_id: contracts.ZoneId = "wk" if zone == "wk" else "kantoor"
            tape = kalman_tape.get_zone_tape(hist, z_id)

            # Contract 1: Full Kalman state reconstruction parity.
            traj_ref = _reconstruct_trajectory("matrix_ref", hist, z_id, cand_p)
            traj_fast = _reconstruct_trajectory("kalman_tape", hist, z_id, cand_p)
            _assert_trajectories_match(traj_ref, traj_fast)

            # Contract 2: Open-loop rollout with BOTH d_est == 0 and d_est != 0
            # spanning both active non-harvest CV + AC defrost (k0=376..394)
            # and active buffer-harvest + coasting (k0=516..534).
            for k0 in (376, 516):
                for d_init in (0.0, 185.0, -140.0):
                    _assert_rollout_matches(
                        hist,
                        tape,
                        z_id,
                        k0=k0,
                        length_steps=18,
                        state_init=(
                            traj_ref.t_air_c[k0],
                            traj_ref.t_floor_c[k0],
                            d_init,
                        ),
                        params=cand_p,
                    )

            # Contract 3: `evaluate_windows_on_tape` using mined regime windows,
            # `_sample_rollout_steps`, and non-unit `w_factor`.
            wins = episode_bank.extract_clean_regime_windows(
                hist, z_id, list(traj_fast.d_est_w), min_k0=144
            )
            assert len(wins) >= 4
            specs = [
                kalman_tape.WindowSpec(
                    k0=w.k0,
                    length_steps=w.length_steps,
                    sample_pts=tuple(
                        zone_calibration._sample_rollout_steps(w.regime, w.length_steps)
                    ),
                    w_factor=1.0 / zone_calibration.RESIDUAL_SIGMA_C,
                )
                for w in wins
            ]
            # Also include an explicit custom w_factor != 1.0 window covering harvest.
            specs.append(
                kalman_tape.WindowSpec(
                    k0=516,
                    length_steps=16,
                    sample_pts=(4, 8, 12, 16),
                    w_factor=2.75,
                )
            )
            res_fast = kalman_tape.evaluate_windows_on_tape(tape, cand_p, specs)
            res_ref = _reference_window_residuals(hist, z_id, cand_p, specs)
            assert len(res_fast) == len(res_ref) > 25
            for rf, rr in zip(res_fast, res_ref, strict=True):
                assert rf == pytest.approx(rr, abs=1e-11)

    def test_regime_4_pvc_floor_surface_sensor(self) -> None:
        """Regime 4: Finite `t_surf_meas_wk_c` disables `fast_300` & matches ref."""
        cols = _build_compact_columns(48, u_pump=1.0, u_bg=1.0, t_buf_top=33.0)
        for k in range(4, 48, 3):
            cols["t_floor_surf_meas_wk_c"][k] = 22.3 + 0.05 * math.sin(k * 0.2)
        hist = preprocessing.preprocess_history_columns(cols)
        tape = kalman_tape.build_zone_tape(hist, "wk")
        assert tape.has_surf_meas is True
        assert not any(tape.fast_300)

        params = priors.DAY1_PRIORS_WK
        traj_ref = _reconstruct_trajectory("matrix_ref", hist, "wk", params)
        traj_fast = _reconstruct_trajectory(
            "kalman_tape", hist, "wk", params, tape=tape
        )
        _assert_trajectories_match(traj_ref, traj_fast)

    def test_regime_5_tobit_deadband_resolution_switch_and_heartbeat(self) -> None:
        """Regime 5: Coarse 0.1 degC Tobit plateau -> fine 0.01 degC -> heartbeat."""
        n = 60
        cols = _build_compact_columns(n)
        t_wk = [20.0] * n
        # Coarse 0.1 degC updates + flat plateau (triggers TOBIT_COARSE).
        for k in range(8):
            t_wk[k] = 20.0 + 0.1 * (k % 2)
        for k in range(8, 26):
            t_wk[k] = 20.1
        # Fine 0.01 degC updates -> ResolutionDetector flips to fine.
        for k in range(26, 36):
            t_wk[k] = 20.13 + 0.01 * (k - 26)
        # Flat fine plateau >= 1800 s (6+ steps) spanning k % 6 == 0 (HEARTBEAT_FINE).
        for k in range(36, n):
            t_wk[k] = 20.22
        cols["t_air_wk_c"] = t_wk

        hist = preprocessing.preprocess_history_columns(cols)
        tape = kalman_tape.build_zone_tape(hist, "wk")
        assert int(kalman_tape.MeasMode.TOBIT_COARSE) in tape.meas_mode
        assert int(kalman_tape.MeasMode.HEARTBEAT_FINE) in tape.meas_mode

        params = priors.DAY1_PRIORS_WK
        traj_ref = _reconstruct_trajectory("matrix_ref", hist, "wk", params)
        traj_fast = _reconstruct_trajectory(
            "kalman_tape", hist, "wk", params, tape=tape
        )
        _assert_trajectories_match(traj_ref, traj_fast)

    def test_regime_6_asymmetric_open_window_decay(self) -> None:
        """Regime 6: Sharp drop triggers `OPEN_WINDOW_HOLD_S` & `TAU_D_VENT_S`."""
        n = 60
        cols = _build_compact_columns(n)
        # Start at 16:00 UTC (17:00 CET) so `sigma_d = 280 W` yields large |d_est|.
        ts0 = _utc_ts(2026, 1, 20, 16, 0)
        cols["ts_utc"] = [ts0 + k * 300 for k in range(n)]
        t_wk = [20.0 + 0.01 * math.sin(k * 0.5) for k in range(n)]
        # Sharp sustained cooling drop (slope < -0.8 K/h) across steps 16..24.
        for k in range(16, 25):
            t_wk[k] = 20.0 - 0.35 * (k - 15)
        # Gradual post-vent rebound while `d_est` decays via `TAU_D_VENT_S`.
        for k in range(25, n):
            t_wk[k] = t_wk[24] + 0.04 * (k - 24)
        cols["t_air_wk_c"] = t_wk

        hist = preprocessing.preprocess_history_columns(cols)
        params = priors.DAY1_PRIORS_WK
        traj_ref = _reconstruct_trajectory("matrix_ref", hist, "wk", params)
        traj_fast = _reconstruct_trajectory("kalman_tape", hist, "wk", params)
        assert min(traj_ref.d_est_w) < -150.0
        _assert_trajectories_match(traj_ref, traj_fast)

    def test_regime_7_and_8_missing_sensors_gaps_non300_rollout_and_cold_cap(
        self,
    ) -> None:
        """Regimes 7 & 8: Missing sensors, gaps, non-300s rollout, cold-start cap."""
        n = 64
        cols = _build_compact_columns(n, u_pump=1.0, u_bg=1.0, t_buf_top=35.0)
        ts_list: list[float | int] = [int(v) for v in cols["ts_utc"]]
        # Step 12: medium gap dt = 600 s; step 14: dt = 900 s (inside rollout window).
        for k in range(12, n):
            ts_list[k] = int(ts_list[k]) + 300
        for k in range(14, n):
            ts_list[k] = int(ts_list[k]) + 600
        # Step 32: > 3 h restart gap (dt = 14400 s) with active pump -> cold_cap_active.
        for k in range(32, n):
            ts_list[k] = int(ts_list[k]) + 14100
        cols["ts_utc"] = ts_list

        # Missing room air sensor on steps 20..23 (clears FLAG_VALID_WK).
        for k in range(20, 24):
            cols["flags"][k] = int(cols["flags"][k]) & ~const.FLAG_VALID_WK
        # Large innovation shortly after k=0 and after restart gap to engage floor cap.
        cols["t_air_wk_c"][3] = 22.8
        cols["t_air_wk_c"][35] = 22.9

        hist = preprocessing.preprocess_history_columns(cols)
        tape = kalman_tape.build_zone_tape(hist, "wk")
        assert int(kalman_tape.MeasMode.NONE) in tape.meas_mode
        assert int(kalman_tape.MeasMode.COLD_START) in tape.meas_mode[1:]
        assert any(tape.cold_cap_active)
        assert any(dt > 300.0 for dt in tape.dt_s[10:18])

        params = priors.DAY1_PRIORS_WK
        traj_ref = _reconstruct_trajectory("matrix_ref", hist, "wk", params)
        traj_fast = _reconstruct_trajectory(
            "kalman_tape", hist, "wk", params, tape=tape
        )
        _assert_trajectories_match(traj_ref, traj_fast)

        # Non-300s dt_s inside open-loop rollout window (k0=9, steps 10..17).
        for d_init in (0.0, 125.0):
            _assert_rollout_matches(
                hist,
                tape,
                "wk",
                k0=9,
                length_steps=8,
                state_init=(traj_ref.t_air_c[9], traj_ref.t_floor_c[9], d_init),
                params=params,
            )

        spec = kalman_tape.WindowSpec(
            k0=9, length_steps=8, sample_pts=(2, 4, 6, 8), w_factor=1.5
        )
        res_fast = kalman_tape.evaluate_windows_on_tape(tape, params, [spec])
        res_ref = _reference_window_residuals(hist, "wk", params, [spec])
        for rf, rr in zip(res_fast, res_ref, strict=True):
            assert rf == pytest.approx(rr, abs=1e-11)

    def test_regime_10_extreme_rv_1e15_spd_parity_both_paths(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Regime 10: `R_MEAS_FINE_K2 = 1e-15` stays finite, SPD, & matches tape."""
        monkeypatch.setattr(zoh_kalman, "R_MEAS_FINE_K2", 1e-15)
        n = 84  # > 72 steps with u_pump_sec = 0.0 -> fast_300 active.
        cols = _build_compact_columns(n, u_pump=0.0, u_bg=0.0)
        cols["t_air_wk_c"] = [20.0 + 0.05 * math.sin(k * 0.4) for k in range(n)]

        hist = preprocessing.preprocess_history_columns(cols)
        tape = kalman_tape.build_zone_tape(hist, "wk")
        assert any(tape.fast_300)
        assert any(rv == pytest.approx(1e-15, rel=1e-12, abs=0.0) for rv in tape.r_v)

        params = priors.DAY1_PRIORS_WK
        states_ref, _, _, est = evaluation.reconstruct_kalman_states(hist, "wk", params)
        states_fast = kalman_tape.reconstruct_states_on_tape(tape, params)

        cov_mat = np.asarray(est.cov_p, dtype=np.float64)
        assert all(est.cov_p[i][i] > 0.0 for i in range(3))
        for i in range(3):
            for j in range(3):
                assert est.cov_p[i][j] == pytest.approx(est.cov_p[j][i], abs=1e-15)
        assert np.all(np.linalg.eigvalsh(cov_mat) > 0.0)

        traj_ref = KalmanTrajectory(
            t_air_c=tuple(st.t_air_c for st in states_ref),
            t_floor_c=tuple(st.t_floor_c for st in states_ref),
            d_est_w=tuple(st.d_est_w for st in states_ref),
        )
        traj_fast = KalmanTrajectory(
            t_air_c=tuple(st[0] for st in states_fast),
            t_floor_c=tuple(st[1] for st in states_fast),
            d_est_w=tuple(st[2] for st in states_fast),
        )
        _assert_trajectories_match(traj_ref, traj_fast)

    def test_regime_11_nan_in_surface_sensor_ignored_on_both_paths(self) -> None:
        """Regime 11: Raw `math.nan` in `t_surf_meas_wk_c` never poisons states."""
        n = 36
        cols = _build_compact_columns(n)
        hist_base = preprocessing.preprocess_history_columns(cols)
        params = priors.DAY1_PRIORS_WK

        # Subcase A: all non-None entries are NaN -> `has_surf_meas` must be False,
        # `fast_300` stays active, and results match the `None`-only baseline.
        traj_base = _reconstruct_trajectory("matrix_ref", hist_base, "wk", params)
        surf_only_nan: list[float | None] = [
            math.nan if k % 3 == 0 else None for k in range(n)
        ]
        hist_nan = dataclasses.replace(hist_base, t_surf_meas_wk_c=surf_only_nan)
        tape_nan = kalman_tape.build_zone_tape(hist_nan, "wk")
        assert not tape_nan.has_surf_meas
        assert any(tape_nan.fast_300)

        traj_ref_a = _reconstruct_trajectory("matrix_ref", hist_nan, "wk", params)
        traj_fast_a = _reconstruct_trajectory(
            "kalman_tape", hist_nan, "wk", params, tape=tape_nan
        )
        _assert_trajectories_match(traj_ref_a, traj_fast_a)
        _assert_trajectories_match(traj_base, traj_fast_a)

        # Subcase B: mixed finite + NaN entries -> finite updates applied, NaNs skipped,
        # matching the exact series with `math.nan` replaced by `None`.
        surf_mixed: list[float | None] = [
            22.1 if k % 4 == 0 else (math.nan if k % 4 == 2 else None) for k in range(n)
        ]
        surf_mixed_none: list[float | None] = [
            22.1 if k % 4 == 0 else None for k in range(n)
        ]
        hist_mixed = dataclasses.replace(hist_base, t_surf_meas_wk_c=surf_mixed)
        hist_mixed_none = dataclasses.replace(
            hist_base, t_surf_meas_wk_c=surf_mixed_none
        )
        tape_mixed = kalman_tape.build_zone_tape(hist_mixed, "wk")
        assert tape_mixed.has_surf_meas is True

        traj_mixed_none = _reconstruct_trajectory(
            "matrix_ref", hist_mixed_none, "wk", params
        )
        traj_ref_b = _reconstruct_trajectory("matrix_ref", hist_mixed, "wk", params)
        traj_fast_b = _reconstruct_trajectory(
            "kalman_tape", hist_mixed, "wk", params, tape=tape_mixed
        )
        _assert_trajectories_match(traj_ref_b, traj_fast_b)
        _assert_trajectories_match(traj_mixed_none, traj_fast_b)

    def test_get_zone_tape_caches_identity_per_zone(self) -> None:
        """`get_zone_tape` returns the exact cached tape object per zone."""
        cols = _build_compact_columns(16)
        hist = preprocessing.preprocess_history_columns(cols)

        tape_wk_1 = kalman_tape.get_zone_tape(hist, "wk")
        tape_wk_2 = kalman_tape.get_zone_tape(hist, "wk")
        tape_kt_1 = kalman_tape.get_zone_tape(hist, "kantoor")
        tape_kt_2 = kalman_tape.get_zone_tape(hist, "kantoor")

        assert tape_wk_1 is tape_wk_2
        assert tape_kt_1 is tape_kt_2
        assert tape_wk_1 is not tape_kt_1
