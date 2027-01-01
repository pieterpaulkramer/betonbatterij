"""Offline verification suite for heat-pump COP and P1 bias model.

Verifies thermodynamic monotonicity, frost penalty bell around `+1 °C`, the
two-stage `51.0 °C` DHW backup-heater kink, nocturnal P1 flank bias recovery,
and frost-memory retention across warm spring weeks.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import pytest

from custom_components.betonbatterij import const
from custom_components.betonbatterij.domain import contracts
from custom_components.betonbatterij.domain.calibration import cop_calibration
from custom_components.betonbatterij.domain.physics import cop
from custom_components.betonbatterij.domain.twin import (
    engine,
    priors,
    raw_step,
)
from tests.conftest import utc_ts as _utc_ts


def _new_cop_columns(*, include_weather: bool = False) -> dict[str, list[float | int]]:
    """Returns an empty columnar dict for synthetic COP calibration runs."""
    cols: dict[str, list[float | int]] = {
        "ts_utc": [],
        "flags": [],
        "f_comp_hz": [],
        "p_wp_raw_el_w": [],
        "p_prim_th_w": [],
        "t_out_dak_c": [],
        "rh_out_pct": [],
        "t_wp_out_c": [],
        "t_dhw_top_c": [],
        "p_p1_net_w": [],
    }
    if include_weather:
        cols["t_out_weather_c"] = []
    return cols


def _append_cop_row(
    cols: dict[str, list[float | int]],
    *,
    ts: int,
    flags: int,
    f_comp: float,
    p_raw: float,
    p_prim: float,
    t_out: float,
    rh_out: float,
    t_sup: float,
    t_dhw_top: float,
    p_p1: float,
) -> None:
    """Appends one synthetic 5-minute row into `cols`."""
    cols["ts_utc"].append(ts)
    cols["flags"].append(flags)
    cols["f_comp_hz"].append(f_comp)
    cols["p_wp_raw_el_w"].append(p_raw)
    cols["p_prim_th_w"].append(p_prim)
    cols["t_out_dak_c"].append(t_out)
    if "t_out_weather_c" in cols:
        cols["t_out_weather_c"].append(t_out)
    cols["rh_out_pct"].append(rh_out)
    cols["t_wp_out_c"].append(t_sup)
    cols["t_dhw_top_c"].append(t_dhw_top)
    cols["p_p1_net_w"].append(p_p1)


class TestCopPhysicsAndMonotonicity:
    """Verifies Carnot curves, frost bell, and `51.0 °C` DHW heater kink."""

    def test_frost_penalty_factor_bounds_and_peak(self) -> None:
        assert cop.frost_penalty_factor(0.0, 96.0) == pytest.approx(1.0)
        assert cop.frost_penalty_factor(-10.5, 98.0) == 0.0
        assert cop.frost_penalty_factor(5.0, 98.0) == 0.0
        assert cop.frost_penalty_factor(0.0, 68.0) == 0.0
        # Sub-zero humid air retains strong frost penalty; above +3 C decays.
        assert cop.frost_penalty_factor(-2.0, 92.0) > 0.85
        assert 0.0 < cop.frost_penalty_factor(3.5, 95.0) < 0.25
        assert cop.frost_penalty_factor(-2.0, 90.0) > (
            cop.frost_penalty_factor(2.0, 90.0)
        )

    def test_predict_cop_cv_monotonicity_and_frost_dip(self) -> None:
        day1 = priors.DAY1_COP_PARAMS
        sups = [20.0, 24.0, 28.0, 32.0, 38.0, 45.0]
        cops_sup = [
            cop.predict_cop_cv(day1, t_out_c=7.0, t_sup_c=s, rh_out_pct=70.0)
            for s in sups
        ]
        for c_low, c_high in itertools.pairwise(cops_sup):
            assert c_low >= c_high

        t_outs = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0]
        cops_out = [
            cop.predict_cop_cv(day1, t_out_c=t, t_sup_c=30.0, rh_out_pct=70.0)
            for t in t_outs
        ]
        for c_cold, c_warm in itertools.pairwise(cops_out):
            assert c_cold < c_warm

        cop_dry = cop.predict_cop_cv(day1, t_out_c=0.0, t_sup_c=29.0, rh_out_pct=68.0)
        cop_fog = cop.predict_cop_cv(day1, t_out_c=0.0, t_sup_c=29.0, rh_out_pct=96.0)
        assert cop_fog == pytest.approx(cop_dry * (1.0 - day1.beta_defrost), rel=1e-6)

    def test_predict_cop_dhw_two_stage_51c_kink(self) -> None:
        day1 = priors.DAY1_COP_PARAMS
        cop_50 = cop.predict_cop_dhw(
            day1, t_out_c=7.0, t_dhw_start_c=40.0, t_dhw_target_c=50.0
        )
        cop_51 = cop.predict_cop_dhw(
            day1, t_out_c=7.0, t_dhw_start_c=40.0, t_dhw_target_c=51.0
        )
        cop_55 = cop.predict_cop_dhw(
            day1, t_out_c=7.0, t_dhw_start_c=40.0, t_dhw_target_c=55.0
        )
        cop_62 = cop.predict_cop_dhw(
            day1, t_out_c=7.0, t_dhw_start_c=40.0, t_dhw_target_c=62.0
        )
        cop_above_51 = cop.predict_cop_dhw(
            day1, t_out_c=7.0, t_dhw_start_c=52.0, t_dhw_target_c=60.0
        )

        assert cop_50 > 2.0
        slope_below = cop_50 - cop_51
        slope_above = (cop_51 - cop_55) / 4.0
        assert slope_above > 3.5 * slope_below
        assert cop_51 > cop_55 > cop_62 > 1.0
        assert cop_above_51 == pytest.approx(1.0)

    def test_corrected_electrical_power(self) -> None:
        day1 = priors.DAY1_COP_PARAMS
        assert cop.corrected_wp_electrical_power_w(day1, 0.0, f_comp_hz=0.0) == 0.0
        assert cop.corrected_wp_electrical_power_w(
            day1, 600.0, f_comp_hz=20.0
        ) == pytest.approx(745.0)
        assert cop.corrected_wp_electrical_power_w(
            day1, 800.0, f_comp_hz=35.0, internal_heater_on=True
        ) == pytest.approx(800.0 + 145.0 + 3000.0)


class TestP1FlankAndCopCalibration:
    """Verifies nocturnal P1 flank recovery and MAP COP calibration."""

    def test_calibrate_p1_power_bias_recovers_clean_night_flanks(self) -> None:
        true_bias_w = 165.0
        t0 = _utc_ts(2026, 1, 15, 1, 0)  # 02:00 CET inside 00:30..06:00.
        ts_utc: list[int] = []
        f_comp: list[float] = []
        p_raw: list[float] = []
        p_p1: list[float] = []

        for k in range(14):
            ts_utc.append(t0 + k * const.DT_STEP_S)
            if 4 <= k < 10:
                f_comp.append(21.0)
                p_raw.append(600.0)
                p_p1.append(130.0 + 600.0 + true_bias_w + (k % 2) * 2.0)
            else:
                f_comp.append(0.0)
                p_raw.append(0.0)
                p_p1.append(130.0 + (k % 2) * 2.0)

        # Daytime run at 12:00 UTC must be ignored.
        t_day = _utc_ts(2026, 1, 15, 12, 0)
        for k in range(10):
            ts_utc.append(t_day + k * const.DT_STEP_S)
            if 3 <= k < 8:
                f_comp.append(25.0)
                p_raw.append(800.0)
                p_p1.append(3500.0)
            else:
                f_comp.append(0.0)
                p_raw.append(0.0)
                p_p1.append(400.0)

        # Contaminated night flank (+1800 W appliance jump) must be rejected.
        t_n2 = _utc_ts(2026, 1, 16, 2, 0)
        for k in range(10):
            ts_utc.append(t_n2 + k * const.DT_STEP_S)
            if k < 3:
                f_comp.append(0.0)
                p_raw.append(0.0)
                p_p1.append(120.0)
            elif k < 7:
                f_comp.append(22.0)
                p_raw.append(600.0)
                p_p1.append(1920.0 + 600.0 + true_bias_w)
            else:
                f_comp.append(0.0)
                p_raw.append(0.0)
                p_p1.append(1920.0)

        est_bias = cop_calibration.calibrate_p1_power_bias(
            {
                "ts_utc": ts_utc,
                "f_comp_hz": f_comp,
                "p_wp_raw_el_w": p_raw,
                "p_p1_net_w": p_p1,
            }
        )
        assert est_bias is not None
        assert est_bias == pytest.approx(true_bias_w, abs=3.0)

    def test_fit_cop_parameters_recovery_and_frost_memory(self) -> None:
        true_params = contracts.CopParameters(
            eta_carnot_cv=0.53,
            beta_defrost=0.25,
            eta_carnot_dhw=0.39,
            delta_p_wp_bias_w=160.0,
        )
        cols = _new_cop_columns()
        t_cursor = _utc_ts(2026, 1, 10, 1, 30)

        def append_idle(steps: int, t_o: float = 4.0) -> None:
            nonlocal t_cursor
            for _ in range(steps):
                _append_cop_row(
                    cols,
                    ts=t_cursor,
                    flags=0,
                    f_comp=0.0,
                    p_raw=0.0,
                    p_prim=0.0,
                    t_out=t_o,
                    rh_out=80.0,
                    t_sup=25.0,
                    t_dhw_top=44.0,
                    p_p1=140.0,
                )
                t_cursor += const.DT_STEP_S

        cv_conditions = [
            (8.0, 28.0, 72.0),
            (1.0, 30.0, 96.0),
            (6.0, 27.0, 75.0),
            (1.0, 29.0, 95.0),
            (10.0, 26.5, 70.0),
            (0.5, 30.5, 96.0),
            (5.0, 28.5, 74.0),
            (1.2, 29.5, 95.0),
        ]
        for t_o, t_s, rh in cv_conditions:
            append_idle(4, t_o)
            cop_true = cop.predict_cop_cv(true_params, t_o, t_s, rh)
            p_el_true = 800.0 + true_params.delta_p_wp_bias_w
            for step in range(12):
                _append_cop_row(
                    cols,
                    ts=t_cursor,
                    flags=const.FLAG_DEFROST_WP if rh > 90.0 and step == 7 else 0,
                    f_comp=22.0,
                    p_raw=800.0,
                    p_prim=cop_true * p_el_true,
                    t_out=t_o,
                    rh_out=rh,
                    t_sup=t_s,
                    t_dhw_top=44.0,
                    p_p1=140.0 + p_el_true,
                )
                t_cursor += const.DT_STEP_S
        append_idle(4, 4.0)

        for dhw_idx in range(4):
            t_o = 6.0 + dhw_idx
            cop_d = cop.predict_cop_dhw(true_params, t_o, 40.0, 50.0, 75.0)
            for step in range(8):
                heater = step >= 6
                fl = const.FLAG_DHW_TANK | (const.FLAG_INTERNAL_HEATER if heater else 0)
                p_el_true = (
                    1200.0 + true_params.delta_p_wp_bias_w + (3000.0 if heater else 0.0)
                )
                t_tank = 40.0 + 2.0 * step
                _append_cop_row(
                    cols,
                    ts=t_cursor,
                    flags=fl,
                    f_comp=35.0,
                    p_raw=1200.0,
                    p_prim=(1.0 if heater else cop_d) * p_el_true,
                    t_out=t_o,
                    rh_out=75.0,
                    t_sup=t_tank + 8.5,
                    t_dhw_top=t_tank,
                    p_p1=300.0 + p_el_true,
                )
                t_cursor += const.DT_STEP_S
            append_idle(3, t_o)

        fitted_w, diag_w = cop_calibration.fit_cop_parameters(
            cols, priors.DAY1_COP_PARAMS
        )

        assert diag_w["n_cv_runs"] == 8
        assert diag_w["n_dhw_runs"] == 4
        assert diag_w["rmse_cop_14d"] < diag_w["prior_rmse_cop_14d"]
        assert fitted_w.eta_carnot_cv == pytest.approx(
            true_params.eta_carnot_cv, abs=0.02
        )
        assert fitted_w.beta_defrost == pytest.approx(
            true_params.beta_defrost, abs=0.03
        )
        assert fitted_w.eta_carnot_dhw == pytest.approx(
            true_params.eta_carnot_dhw, abs=0.025
        )
        assert fitted_w.delta_p_wp_bias_w == pytest.approx(
            true_params.delta_p_wp_bias_w, abs=15.0
        )

        # Warm spring week (`T_out = 12°C`) must retain learned `beta_defrost`.
        n_rows = len(cols["ts_utc"])
        spring_cols: dict[str, Sequence[float | int]] = {
            **cols,
            "t_out_dak_c": [12.0] * n_rows,
            "rh_out_pct": [65.0] * n_rows,
            "p_prim_th_w": [
                cop.predict_cop_cv(
                    true_params, 12.0, float(cols["t_wp_out_c"][i]), 65.0
                )
                * (float(cols["p_wp_raw_el_w"][i]) + fitted_w.delta_p_wp_bias_w)
                if float(cols["f_comp_hz"][i]) > 0
                and (int(cols["flags"][i]) & const.FLAG_DHW_TANK) == 0
                else float(cols["p_prim_th_w"][i])
                for i in range(n_rows)
            ],
        }
        fitted_s, _ = cop_calibration.fit_cop_parameters(spring_cols, fitted_w)
        assert fitted_s.beta_defrost == pytest.approx(fitted_w.beta_defrost, abs=1e-6)

    def test_cv_requires_60min_steady_run_while_dhw_keeps_20min_min(
        self,
    ) -> None:
        """CV runs < 60 min (9 steps = 45m) are rejected; >= 12 steps fit."""
        assert cop_calibration.MIN_CV_RUN_STEPS == 12
        true_params = contracts.CopParameters(
            eta_carnot_cv=0.55,
            beta_defrost=0.18,
            eta_carnot_dhw=0.41,
            delta_p_wp_bias_w=145.0,
        )

        def _build_runs(
            cv_steps: int,
            dhw_steps: int = 5,
            start_ts: int | None = None,
        ) -> dict[str, list[float | int]]:
            t_cur = start_ts or _utc_ts(2026, 1, 18, 8, 0)
            cols = _new_cop_columns(include_weather=True)
            for run_i in range(6):
                for _ in range(3):
                    _append_cop_row(
                        cols,
                        ts=t_cur,
                        flags=0,
                        f_comp=0.0,
                        p_raw=0.0,
                        p_prim=0.0,
                        t_out=6.0,
                        rh_out=75.0,
                        t_sup=25.0,
                        t_dhw_top=44.0,
                        p_p1=200.0,
                    )
                    t_cur += const.DT_STEP_S

                t_o = 4.0 + run_i
                cop_c = cop.predict_cop_cv(true_params, t_o, 28.5, 75.0)
                p_el = 600.0 + true_params.delta_p_wp_bias_w
                for _ in range(cv_steps):
                    _append_cop_row(
                        cols,
                        ts=t_cur,
                        flags=0,
                        f_comp=20.0,
                        p_raw=600.0,
                        p_prim=cop_c * p_el,
                        t_out=t_o,
                        rh_out=75.0,
                        t_sup=28.5,
                        t_dhw_top=44.0,
                        p_p1=200.0 + p_el,
                    )
                    t_cur += const.DT_STEP_S

            for d_i in range(3):
                t_o = 5.0 + d_i
                cop_d = cop.predict_cop_dhw(true_params, t_o, 42.0, 49.0, 75.0)
                p_el = 1000.0 + true_params.delta_p_wp_bias_w
                for s_i in range(dhw_steps):
                    t_tk = 41.0 + 1.6 * s_i
                    _append_cop_row(
                        cols,
                        ts=t_cur,
                        flags=const.FLAG_DHW_TANK,
                        f_comp=32.0,
                        p_raw=1000.0,
                        p_prim=cop_d * p_el,
                        t_out=t_o,
                        rh_out=75.0,
                        t_sup=t_tk + 8.5,
                        t_dhw_top=t_tk,
                        p_p1=250.0 + p_el,
                    )
                    t_cur += const.DT_STEP_S
                for _ in range(2):
                    _append_cop_row(
                        cols,
                        ts=t_cur,
                        flags=0,
                        f_comp=0.0,
                        p_raw=0.0,
                        p_prim=0.0,
                        t_out=t_o,
                        rh_out=75.0,
                        t_sup=25.0,
                        t_dhw_top=49.0,
                        p_p1=200.0,
                    )
                    t_cur += const.DT_STEP_S
            return cols

        cols_45m = _build_runs(cv_steps=9, dhw_steps=5)
        fit_short, diag_short = cop_calibration.fit_cop_parameters(
            cols_45m, priors.DAY1_COP_PARAMS
        )
        assert diag_short["n_cv_runs"] == 0
        assert diag_short["n_dhw_runs"] == 3
        assert fit_short.eta_carnot_cv == pytest.approx(
            priors.DAY1_COP_PARAMS.eta_carnot_cv, abs=1e-9
        )
        assert fit_short.eta_carnot_dhw == pytest.approx(
            true_params.eta_carnot_dhw, abs=0.025
        )

        cols_60m = _build_runs(cv_steps=12, dhw_steps=5)
        fit_steady, diag_steady = cop_calibration.fit_cop_parameters(
            cols_60m, priors.DAY1_COP_PARAMS
        )
        assert diag_steady["n_cv_runs"] == 6
        assert fit_steady.eta_carnot_cv == pytest.approx(
            true_params.eta_carnot_cv, abs=0.02
        )

        # Verify `eval_columns` computes 14d RMSE on recent evaluation slice
        old_train = _build_runs(cv_steps=12, start_ts=_utc_ts(2025, 11, 1, 8, 0))
        eval_recent = _build_runs(cv_steps=12, start_ts=_utc_ts(2026, 1, 20, 8, 0))
        combined = {k: list(old_train[k]) + list(eval_recent[k]) for k in old_train}
        _, diag_eval = cop_calibration.fit_cop_parameters(
            old_train,
            priors.DAY1_COP_PARAMS,
            eval_columns=combined,
        )
        assert diag_eval["rmse_cop_14d"] is not None
        assert diag_eval["prior_rmse_cop_14d"] is not None
        assert diag_eval["rmse_cop_14d"] < diag_eval["prior_rmse_cop_14d"]

    def test_lts_rows_and_gap_bridged_skipped_in_cop_and_p1_bias(self) -> None:
        """Both `FLAG_LTS_BACKFILL` and `FLAG_GAP_BRIDGED` rows are skipped."""
        t0 = _utc_ts(2026, 1, 12, 1, 0)  # Aligned to 3600s & nocturnal
        n = 37  # 3 full hours
        ts_utc = [t0 + k * 300 for k in range(n)]

        explicit_cols: dict[str, Sequence[float | int]] = {
            "ts_utc": ts_utc,
            "flags": [const.FLAG_LTS_BACKFILL] * n,
            "f_comp_hz": [0.0] * 4 + [22.0] * 20 + [0.0] * 13,
            "p_wp_raw_el_w": [0.0] * 4 + [600.0] * 20 + [0.0] * 13,
            "p_prim_th_w": [0.0] * 4 + [3200.0] * 20 + [0.0] * 13,
            "t_wp_out_c": [29.0] * n,
            "t_out_weather_c": [2.5] * n,
            "t_out_dak_c": [2.5 + 0.03 * math.sin(k) for k in range(n)],
            "t_out_hm_c": [2.7] * n,
            "t_air_wk_c": [19.4] * n,
            "p_p1_net_w": [150.0 + (760.0 if 4 <= k < 24 else 0.0) for k in range(n)],
        }
        assert cop_calibration.calibrate_p1_power_bias(explicit_cols) is None
        _, diag_exp = cop_calibration.fit_cop_parameters(
            explicit_cols, priors.DAY1_COP_PARAMS
        )
        assert diag_exp["n_cv_runs"] == 0

        gap_flags = [0] * n
        gap_flags[10] = const.FLAG_GAP_BRIDGED
        gap_cols: dict[str, Sequence[float | int]] = {
            **explicit_cols,
            "flags": gap_flags,
        }
        _, diag_gap = cop_calibration.fit_cop_parameters(
            gap_cols, priors.DAY1_COP_PARAMS
        )
        # Splitting a 20-step run at step 10 leaves 6 + 13 steps (1 valid run)
        assert diag_gap["n_cv_runs"] == 1

    def test_predict_live_expected_cop_idle_0hz_dhw_and_buffer_offsets(
        self,
    ) -> None:
        """Idle 0 Hz prefers offset `t_buf_top_*` over `t_wp_out`."""
        day1 = priors.DAY1_COP_PARAMS
        offsets = contracts.BufferSensorOffsets(
            buf_top_offset_c=1.2,
            buf_bot_offset_c=-0.5,
        )

        # 1. Idle 0 Hz with stagnant warm 36.0 C or cold 17.0 C wp_outlet:
        #    both must use raw 26.3 + 1.2 = 27.5 C top buffer temperature.
        expected_idle = cop.predict_cop_cv(day1, 5.0, 27.5, 82.0)
        for wp_stagnant in (36.0, 17.0):
            cop_idle = raw_step.predict_live_expected_cop_from_row(
                day1,
                {
                    "t_out_dak_c": 5.0,
                    "rh_out_pct": 82.0,
                    "f_comp_hz": 0.0,
                    "t_wp_out_c": wp_stagnant,
                    "t_buf_top_end_c": 26.3,
                    "t_buf_top_start_c": 26.0,
                },
                buffer_offsets=offsets,
            )
            assert cop_idle == pytest.approx(expected_idle, rel=1e-9)

        # 2. Idle 0 Hz with missing/invalid buffer columns falls back to
        #    t_wp_out_c in (15, 40], else 30.0 C.
        cop_idle_fb_wp = raw_step.predict_live_expected_cop_from_row(
            day1,
            {
                "t_out_dak_c": 5.0,
                "f_comp_hz": 0.0,
                "t_wp_out_c": 26.0,
                "t_buf_top_end_c": 12.0,
            },
            buffer_offsets=offsets,
        )
        assert cop_idle_fb_wp == pytest.approx(
            cop.predict_cop_cv(day1, 5.0, 26.0, 80.0), rel=1e-9
        )
        cop_idle_fb_30 = raw_step.predict_live_expected_cop_from_row(
            day1,
            {
                "t_out_dak_c": 5.0,
                "f_comp_hz": 0.0,
                "t_wp_out_c": 44.0,
            },
            buffer_offsets=offsets,
        )
        assert cop_idle_fb_30 == pytest.approx(
            cop.predict_cop_cv(day1, 5.0, 30.0, 80.0), rel=1e-9
        )

        # 3. Minimal row without `f_comp_hz` & active CV run (`20 Hz`) prefer
        #    un-offset `t_wp_out_c`, falling back to offset-calibrated buffer.
        cop_minimal = raw_step.predict_live_expected_cop_from_row(
            day1,
            {"t_out_dak_c": 5.0, "t_wp_out_c": 29.0, "t_buf_top_end_c": 25.0},
            buffer_offsets=offsets,
        )
        assert cop_minimal == pytest.approx(
            cop.predict_cop_cv(day1, 5.0, 29.0, 80.0), rel=1e-9
        )
        cop_active_fb_buf = raw_step.predict_live_expected_cop_from_row(
            day1,
            {
                "t_out_dak_c": 5.0,
                "f_comp_hz": 20.0,
                "t_wp_out_c": float("nan"),
                "t_buf_top_end_c": 26.3,
            },
            buffer_offsets=offsets,
        )
        assert cop_active_fb_buf == pytest.approx(
            cop.predict_cop_cv(day1, 5.0, 27.5, 80.0), rel=1e-9
        )

        # 4. Active DHW tank run ignores 58 C boiler water & uses offset buffer.
        cop_dhw_guard = raw_step.predict_live_expected_cop_from_row(
            day1,
            {
                "flags": const.FLAG_DHW_TANK,
                "t_out_dak_c": 5.0,
                "f_comp_hz": 35.0,
                "t_wp_out_c": 58.0,
                "t_buf_top_end_c": 26.3,
            },
            buffer_offsets=offsets,
        )
        assert cop_dhw_guard == pytest.approx(
            cop.predict_cop_cv(day1, 5.0, 27.5, 80.0), rel=1e-9
        )

        # 5. Active DHW/Tank-run with NaN buffer sensors falls back to 30.0 C.
        eng = engine.DigitalTwinEngine()
        cop_dhw_nan = eng.predict_live_expected_cop(
            {
                "flags": const.FLAG_VALID_WK | const.FLAG_DHW_TANK,
                "t_out_dak_c": 7.0,
                "rh_out_pct": 80.0,
                "f_comp_hz": 48.0,
                "t_wp_out_c": 58.5,
                "t_buf_top_end_c": float("nan"),
                "t_buf_top_start_c": float("nan"),
            }
        )
        assert math.isclose(
            cop_dhw_nan,
            cop.predict_cop_cv(eng.cop_params, 7.0, 30.0, 80.0),
            rel_tol=1e-9,
        )

        # 6. Running compressor post-DHW with hot outlet -> buffer or 30.0 C.
        cop_hot_buf = eng.predict_live_expected_cop(
            {
                "flags": const.FLAG_VALID_WK,
                "t_out_dak_c": 7.0,
                "rh_out_pct": 80.0,
                "f_comp_hz": 22.0,
                "t_wp_out_c": 45.0,
                "t_buf_top_end_c": 29.0,
            }
        )
        assert math.isclose(
            cop_hot_buf,
            cop.predict_cop_cv(eng.cop_params, 7.0, 29.0, 80.0),
            rel_tol=1e-9,
        )
        cop_hot_nan = eng.predict_live_expected_cop(
            {
                "flags": const.FLAG_VALID_WK,
                "t_out_dak_c": 7.0,
                "rh_out_pct": 80.0,
                "f_comp_hz": 22.0,
                "t_wp_out_c": 45.0,
                "t_buf_top_end_c": float("nan"),
                "t_buf_top_start_c": float("nan"),
            }
        )
        assert math.isclose(
            cop_hot_nan,
            cop.predict_cop_cv(eng.cop_params, 7.0, 30.0, 80.0),
            rel_tol=1e-9,
        )

    def test_live_expected_cop_applies_morning_sun_guard(self) -> None:
        """Live expected COP clamps sun-heated roof sensor during low eastern sun."""
        day1 = priors.DAY1_COP_PARAMS
        ts_morning = _utc_ts(2026, 6, 21, 5, 15)
        ts_noon = _utc_ts(2026, 6, 21, 11, 39)
        morning_row = {
            "ts_utc": ts_morning,
            "t_out_dak_c": 24.0,
            "t_out_weather_c": 15.0,
            "t_out_hm_c": 14.0,
            "f_comp_hz": 20.0,
            "t_wp_out_c": 29.0,
        }
        expected_clamped = cop.predict_cop_cv(day1, 15.0, 29.0, 80.0)
        assert raw_step.predict_live_expected_cop_from_row(
            day1, morning_row
        ) == pytest.approx(expected_clamped, rel=1e-9)

        eng = engine.DigitalTwinEngine()
        assert eng.predict_live_expected_cop(morning_row) == pytest.approx(
            expected_clamped, rel=1e-9
        )

        # Outside the morning solar window, the roof reading is used directly.
        noon_row = {**morning_row, "ts_utc": ts_noon}
        assert raw_step.predict_live_expected_cop_from_row(
            day1, noon_row
        ) == pytest.approx(cop.predict_cop_cv(day1, 24.0, 29.0, 80.0), rel=1e-9)

        # Missing outdoor columns still fall back to 7.0 °C (never 10.0 °C).
        assert raw_step.predict_live_expected_cop_from_row(day1, {}) == pytest.approx(
            cop.predict_cop_cv(day1, 7.0, 30.0, 80.0), rel=1e-9
        )

    def test_cop_nan_inputs_return_safe_finite_values(self) -> None:
        """Non-finite inputs return safe finite values in frost & COP grid."""
        day1 = priors.DAY1_COP_PARAMS
        assert cop.frost_penalty_factor(math.nan, 90.0) == 0.0
        assert cop.frost_penalty_factor(math.inf, 90.0) == 0.0
        frost_nan_rh = cop.frost_penalty_factor(0.0, math.nan)
        assert math.isfinite(frost_nan_rh)
        assert frost_nan_rh == pytest.approx(
            cop.frost_penalty_factor(0.0, 80.0), rel=1e-9
        )

        assert cop.predict_cop_cv(day1, math.nan, 28.0, 85.0) == 1.0
        assert cop.predict_cop_cv(day1, 5.0, math.nan, 85.0) == 1.0
        assert cop.predict_cop_cv_grid(math.nan, 85.0, (25.0, 30.0), day1) == (
            1.0,
            1.0,
        )

        grid_mixed = cop.predict_cop_cv_grid(
            5.0, math.nan, (25.0, math.nan, 35.0), day1
        )
        assert all(math.isfinite(v) for v in grid_mixed)
        assert grid_mixed[1] == 1.0
        assert grid_mixed[0] == pytest.approx(
            cop.predict_cop_cv(day1, 5.0, 25.0, 80.0), rel=1e-9
        )
        assert grid_mixed[2] == pytest.approx(
            cop.predict_cop_cv(day1, 5.0, 35.0, 80.0), rel=1e-9
        )

    def test_cop_fit_no_double_counting_kkt_bound_step_and_fisher_gate(self) -> None:
        """Verifies no double-counting, exact 2D KKT bound step, and 0.05 gate."""
        # 1. Exact 2D KKT box projection: when `beta_defrost` pins at upper bound
        #    (`0.70`), `eta_carnot_cv` must satisfy `g0 == 0` without cross-bias.
        bnd_eta = priors.COP_PARAM_BOUNDS["eta_carnot_cv"]
        bnd_beta = priors.COP_PARAM_BOUNDS["beta_defrost"]
        mu_d1 = {k: b.prior_mean for k, b in priors.COP_PARAM_BOUNDS.items()}
        tau_d1 = {
            k: 1.0 / (b.prior_std * b.prior_std)
            for k, b in priors.COP_PARAM_BOUNDS.items()
        }
        # Synthetic runs with extreme frost loss (true beta = 0.85 > upper 0.70)
        # and mild dry runs with true eta = 0.45.
        runs_bound = []
        for idx, (t_o, t_s, rh) in enumerate(
            [
                (8.0, 27.0, 75.0),
                (7.5, 28.0, 75.0),
                (0.0, 29.0, 95.0),
                (-0.5, 29.0, 95.0),
            ]
        ):
            t_evap = t_o - 4.0
            lift = max(14.0, (t_s + 3.0) - t_evap)
            c_carnot = ((t_evap + 273.15) + lift) / lift
            phi = cop.frost_penalty_factor(t_o, rh)
            y_obs = 0.45 * c_carnot * (1.0 - 0.85 * phi)
            runs_bound.append(
                cop_calibration._CvRunSample(
                    ts_end_utc=idx,
                    t_out_c=t_o,
                    t_sup_c=t_s,
                    rh_out_pct=rh,
                    cop_obs=y_obs,
                )
            )

        eta_fit, beta_fit, _f_eta, _f_beta = cop_calibration._fit_cv_carnot_huber(
            runs_bound, mu_d1, tau_d1
        )
        assert beta_fit == pytest.approx(bnd_beta.upper, abs=1e-6)
        assert bnd_eta.lower < eta_fit < bnd_eta.upper
        # Verify exact 1D KKT optimality `g0 == 0` at `(eta_fit, beta_fit)`.
        sigma_cop = 0.20
        inv_var = 1.0 / (sigma_cop * sigma_cop)
        g0_check = tau_d1["eta_carnot_cv"] * (eta_fit - mu_d1["eta_carnot_cv"])
        for sample in runs_bound:
            t_evap = sample.t_out_c - 4.0
            lift = max(14.0, (sample.t_sup_c + 3.0) - t_evap)
            c_carnot = ((t_evap + 273.15) + lift) / lift
            phi = cop.frost_penalty_factor(sample.t_out_c, sample.rh_out_pct)
            j0 = c_carnot * (1.0 - beta_fit * phi)
            err = eta_fit * j0 - sample.cop_obs
            z = abs(err) / sigma_cop
            w = 1.0 if z <= 1.35 else 1.35 / z
            g0_check += w * inv_var * err * j0
        assert abs(g0_check) < 1e-3

        # 2. Repeated `fit_cop_parameters` on the same dataset is idempotent
        #    and a single mild 4°C/75% run preserves winter `beta_defrost`.
        cols = _new_cop_columns()
        t_cur = _utc_ts(2026, 11, 20, 1, 0)
        true_p = contracts.CopParameters(
            eta_carnot_cv=0.45,
            beta_defrost=0.42,
            eta_carnot_dhw=0.30,
            delta_p_wp_bias_w=120.0,
        )
        for t_o, t_s, rh in [(8.0, 27.0, 75.0), (0.0, 29.0, 92.0)]:
            for _ in range(3):
                _append_cop_row(
                    cols,
                    ts=t_cur,
                    flags=const.FLAG_VALID_WK,
                    f_comp=0.0,
                    p_raw=0.0,
                    p_prim=0.0,
                    t_out=t_o,
                    rh_out=rh,
                    t_sup=t_s,
                    t_dhw_top=48.0,
                    p_p1=300.0,
                )
                t_cur += const.DT_STEP_S
            cop_r = cop.predict_cop_cv(true_p, t_o, t_s, rh)
            p_el = 800.0 + true_p.delta_p_wp_bias_w
            for _ in range(14):
                _append_cop_row(
                    cols,
                    ts=t_cur,
                    flags=const.FLAG_VALID_WK,
                    f_comp=22.0,
                    p_raw=800.0,
                    p_prim=cop_r * p_el,
                    t_out=t_o,
                    rh_out=rh,
                    t_sup=t_s,
                    t_dhw_top=48.0,
                    p_p1=300.0 + p_el,
                )
                t_cur += const.DT_STEP_S

        fit1, _ = cop_calibration.fit_cop_parameters(cols, priors.DAY1_COP_PARAMS)
        fit2, _ = cop_calibration.fit_cop_parameters(cols, fit1)
        assert fit2.eta_carnot_cv == pytest.approx(fit1.eta_carnot_cv, abs=1e-6)
        assert fit2.beta_defrost == pytest.approx(fit1.beta_defrost, abs=1e-6)
        assert fit2.delta_p_wp_bias_w == pytest.approx(fit1.delta_p_wp_bias_w, abs=1e-6)

        # Single mild 4.0°C / 75% RH run (`phi = 0.019`): fisher_beta < 0.05 * tau_0
        # so winter-learned `beta_defrost` must remain preserved from `fit1`.
        n_rows = len(cols["ts_utc"])
        mild_t_out = [4.0 if i < 17 else 10.0 for i in range(n_rows)]
        mild_cols: dict[str, Sequence[float | int]] = {
            **cols,
            "t_out_dak_c": mild_t_out,
            "rh_out_pct": [75.0] * n_rows,
            "p_prim_th_w": [
                cop.predict_cop_cv(
                    true_p, mild_t_out[i], float(cols["t_wp_out_c"][i]), 75.0
                )
                * (float(cols["p_wp_raw_el_w"][i]) + true_p.delta_p_wp_bias_w)
                if float(cols["f_comp_hz"][i]) > 0
                else 0.0
                for i in range(n_rows)
            ],
        }
        fit_mild, _ = cop_calibration.fit_cop_parameters(mild_cols, fit1)
        assert fit_mild.beta_defrost == pytest.approx(fit1.beta_defrost, abs=1e-6)
