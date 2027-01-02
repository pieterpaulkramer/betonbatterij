"""Precomputed 1D exogenous tape and unrolled scalar Kalman/ZOH fast paths.

Owns `MeasMode`, `WindowSpec`, `PrecomputedZoneTape`, `HistoryCache`,
`build_zone_tape`, `clone_zone_tape_for_history`, `run_kalman_on_tape`,
`evaluate_windows_on_tape`, `reconstruct_states_on_tape`,
`reconstruct_states_tuples`, and `rollout_open_loop_window_fast`.

This module is co-designed with `domain/twin/zoh_kalman.py` to execute the
exact same 3x3
ZOH Kalman recursion and 7-input open-loop rollout using pre-packed 1D arrays
and unrolled scalar math so 90-day (25,920-row) Levenberg-Marquardt parameter
identification runs in seconds on Raspberry Pi 4 and Windows.

Does not own RingBuffer ETL (`preprocessing.py`), continuous matrix
discretization (`domain/twin/zoh_kalman.py`), or multi-regime hindcast scoring
(`evaluation.py`).

Units: temperatures in °C, thermal powers in W, conductances in W/K, time in s.
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from custom_components.betonbatterij import const

from .. import (
    contracts,
    primitives,
    time_utils,
)
from ..physics import (
    building,
    solar_weather,
)
from ..twin import (
    priors,
    zoh_kalman,
)
from . import preprocessing


class MeasMode(enum.IntEnum):
    """Precomputed room-air measurement update mode per tape step."""

    NONE = 0
    DIRECT = 1
    TOBIT_COARSE = 2
    HEARTBEAT_FINE = 3
    COLD_START = 4


class WindowSpec(NamedTuple):
    """Subsampled open-loop rollout specification for MAP trajectory residuals."""

    k0: int
    length_steps: int
    sample_pts: Sequence[int]
    w_factor: float


class TapeKalmanResult(NamedTuple):
    """Outputs of `run_kalman_on_tape` for rollout and state reconstruction."""

    states: list[tuple[float, float, float]] | None
    saved_k0: dict[int, tuple[float, float]] | None
    ad_std: zoh_kalman.Mat3
    bd_std: zoh_kalman.Mat3x7
    khx_ratio: float
    khx_scale_act: float


@dataclasses.dataclass(frozen=True, slots=True)
class PrecomputedZoneTape:
    """Parameter-independent 1D exogenous & sensor tape for fast calibration."""

    zone: contracts.ZoneId
    n_rows: int
    hyd_k_hx: float
    dt_s: Sequence[float]
    t_meas: Sequence[float]
    u_pump: Sequence[float]
    u_prod: Sequence[float]
    t_buf_top: Sequence[float]
    q_fh_hyd: Sequence[float]
    is_harvest: Sequence[bool]
    ac_eff_el: Sequence[float]
    q_ac_fixed: Sequence[float]
    t_out: Sequence[float]
    i_sol: Sequence[float]
    t_down: Sequence[float]
    q_int: Sequence[float]
    t_up: Sequence[float]
    sigma_d_sq2: Sequence[float]
    qc11_pump_base: Sequence[float]
    r_v: Sequence[float]
    obs_slope: Sequence[float]
    meas_mode: Sequence[int]
    y_obs: Sequence[float]
    cold_cap_active: Sequence[bool]
    t_surf_meas: Sequence[float | None]
    has_surf_meas: bool
    fast_300: Sequence[bool]
    gamma_cal: Sequence[float]


class _ExogAndAcFields(NamedTuple):
    """Per-step harvest, AC heating, pump noise, and disturbance arrays."""

    u_prod: list[float]
    is_harvest: list[bool]
    ac_eff_el: list[float]
    q_ac_fixed: list[float]
    sigma_d_sq2: list[float]
    qc11_pump_base: list[float]


class _MeasurementSchedule(NamedTuple):
    """Precomputed measurement mode, noise, slope, and fast-path arrays."""

    r_v: list[float]
    obs_slope: list[float]
    meas_mode: list[int]
    y_obs: list[float]
    cold_cap_active: list[bool]
    fast_300: list[bool]


@dataclasses.dataclass(slots=True)
class _KalmanStepState:
    """Mutable scalar state, symmetric covariance, and open-window timer."""

    x0: float = 0.0
    x1: float = 0.0
    x2: float = 0.0
    p00: float = 0.0
    p01: float = 0.0
    p02: float = 0.0
    p11: float = 0.0
    p12: float = 0.0
    p22: float = 0.0
    open_window_hold_rem_s: float = 0.0
    open_window_active: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class _SlowStepContext:
    """Parameter-level constants and caches shared across slow Kalman steps."""

    tape: PrecomputedZoneTape
    params: contracts.ZoneParameters
    vent_params: contracts.ZoneParameters
    ad_std: zoh_kalman.Mat3
    bd_std: zoh_kalman.Mat3x7
    g0_std: zoh_kalman.Mat3
    g1_std: zoh_kalman.Mat3
    g2_std: zoh_kalman.Mat3
    gamma_cal_arr: Sequence[float]
    khx_ratio: float
    khx_scale_act: float
    qc11_qfh_factor: float
    inv_tau_d: float
    inv_tau_d_vent: float
    surf_gamma: float
    is_kt: bool


def _compute_exog_and_ac_fields(
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
    *,
    u_pump: Sequence[float],
    t_out: Sequence[float],
    is_wk: bool,
) -> _ExogAndAcFields:
    """Computes per-step harvest, AC heating, pump noise, and `sigma_d_sq2` arrays."""
    n = hist.n_rows
    u_prod = [0.0] * n
    is_harvest = [False] * n
    ac_eff_el = [0.0] * n
    q_ac_fixed = [0.0] * n
    sigma_d_sq2 = [0.0] * n
    qc11_pump_base = [0.0] * n
    u_zone_arr = hist.u_eff_wk if is_wk else hist.u_eff_kt
    ts_utc_arr = hist.ts_utc
    q_idle = zoh_kalman.Q_FLOOR_IDLE_K2_S
    q_pump_span = zoh_kalman.Q_FLOOR_PUMP_K2_S - q_idle
    harvest_mask = const.FLAG_DHW_TANK | const.FLAG_Z1_OFF_HARVEST
    ac_mode_heat_int = int(const.AC_MODE_HEAT)
    tz_name = building.TIMEZONE_NAME
    last_hr_key = -1
    cached_hr_base = 0

    for k in range(n):
        fl_k = hist.flags[k]
        up_k = u_pump[k]
        uz_k = u_zone_arr[k]
        if up_k > 1e-4 and uz_k > 1e-4:
            u_prod[k] = up_k * uz_k
            is_harvest[k] = bool(fl_k & harvest_mask) or (
                hist.f_comp_hz[k] <= 0.5 and hist.p_prim_th_w[k] <= 50.0
            )
        qc11_pump_base[k] = q_idle + max(0.0, min(1.0, up_k)) * q_pump_span

        if not is_wk:
            ac_eff_el[k], q_ac_fixed[k] = _compute_kt_ac_step(
                hist, t_out[k], k, fl_k, ac_mode_heat_int
            )

        ts_k = ts_utc_arr[k]
        hr_key = ts_k // 3600
        if hr_key != last_hr_key:
            cached_hr_base, _ = time_utils.local_hour_minute(hr_key * 3600, tz_name)
            last_hr_key = hr_key
        mins = cached_hr_base * 60 + ((ts_k % 3600) // 60)
        sd = zoh_kalman.sigma_d_for_local_minutes(
            zone, mins, aanwezig=bool(fl_k & const.FLAG_AANWEZIG)
        )
        sigma_d_sq2[k] = 2.0 * sd * sd

    return _ExogAndAcFields(
        u_prod=u_prod,
        is_harvest=is_harvest,
        ac_eff_el=ac_eff_el,
        q_ac_fixed=q_ac_fixed,
        sigma_d_sq2=sigma_d_sq2,
        qc11_pump_base=qc11_pump_base,
    )


def _compute_kt_ac_step(
    hist: preprocessing.PreprocessedHistory,
    t_out_k: float,
    k: int,
    fl_k: int,
    ac_mode_heat_int: int,
) -> tuple[float, float]:
    """Computes `kantoor` split-AC effective electrical and fixed thermal terms."""
    pac_k = hist.p_el_ac_kt_w[k]
    qbase_k = hist.q_ac_base_kt_w[k]
    am_k = hist.ac_mode_code[k]
    if fl_k & const.FLAG_DEFROST_AC:
        return (
            0.0,
            solar_weather.compute_ac_heating_power_w(
                p_el_ac_w=pac_k,
                ac_mode_code=am_k,
                ac_defrost=True,
                t_out_c=t_out_k,
                eta_ac=0.0,
                base_q_ac_w=qbase_k,
            ),
        )
    if (
        math.isfinite(am_k)
        and round(am_k) == ac_mode_heat_int
        and pac_k > solar_weather.AC_ACTIVE_POWER_MIN_W
    ):
        net_el_k = max(0.0, pac_k - solar_weather.AC_STANDBY_POWER_W)
        return (
            net_el_k * solar_weather.ac_heating_cop_scale(t_out_k),
            0.0,
        )
    return 0.0, qbase_k


def _compute_measurement_schedule(
    hist: preprocessing.PreprocessedHistory,
    *,
    dt_s: Sequence[float],
    t_meas: Sequence[float],
    u_pump: Sequence[float],
    is_harvest: Sequence[bool],
    has_surf_meas: bool,
    is_wk: bool,
) -> _MeasurementSchedule:
    """Precomputes ZHA resolution, Tobit/heartbeat modes, slopes, and `fast_300`."""
    n = hist.n_rows
    r_v = [zoh_kalman.R_MEAS_COARSE_K2] * n
    obs_slope = [0.0] * n
    meas_mode = [int(MeasMode.NONE)] * n
    y_obs = [0.0] * n
    cold_cap_active = [False] * n
    valid_flag = const.FLAG_VALID_WK if is_wk else const.FLAG_VALID_KT
    flags_arr = hist.flags
    ts_utc_arr = hist.ts_utc
    mode_none = int(MeasMode.NONE)
    mode_direct = int(MeasMode.DIRECT)
    mode_tobit = int(MeasMode.TOBIT_COARSE)
    mode_heartbeat = int(MeasMode.HEARTBEAT_FINE)
    mode_cold = int(MeasMode.COLD_START)

    if n > 0:
        det = zoh_kalman.ResolutionDetector()
        det.observe(t_meas[0])
        r_v[0] = det.r_meas_k2
        meas_mode[0] = mode_cold
        y_obs[0] = t_meas[0]
        last_meas_temp_c: float | None = t_meas[0]
        time_since_change = 0.0
        air_obs_history: collections.deque[tuple[int, float]] = collections.deque(
            maxlen=12
        )
        cold_rem = 0.0 if u_pump[0] <= 0.5 else zoh_kalman.COLD_START_CAP_DURATION_S
        max_gap_s = const.MAX_RESTART_BRIDGE_GAP_S

        for k in range(1, n):
            dt_k = dt_s[k]
            if dt_k > max_gap_s:
                det.observe(t_meas[k])
                r_v[k] = det.r_meas_k2
                meas_mode[k] = mode_cold
                y_obs[k] = t_meas[k]
                last_meas_temp_c = t_meas[k]
                time_since_change = 0.0
                air_obs_history.clear()
                cold_rem = (
                    0.0 if u_pump[k] <= 0.5 else zoh_kalman.COLD_START_CAP_DURATION_S
                )
                continue

            step_s = max(1.0, dt_k)
            cold_cap_active[k] = cold_rem > 0.0
            ts_k = ts_utc_arr[k]
            if not air_obs_history and last_meas_temp_c is not None:
                air_obs_history.append((ts_k - round(step_s), last_meas_temp_c))

            if flags_arr[k] & valid_flag:
                y_m = t_meas[k]
                if abs(y_m - t_meas[k - 1]) >= 1e-4:
                    time_since_change = 0.0
                    last_meas_temp_c = y_m
                    det.observe(y_m)
                    r_v[k] = det.r_meas_k2
                    obs_slope[k] = zoh_kalman.cooling_rate_from_history(
                        air_obs_history, ts_k, y_m
                    )
                    meas_mode[k] = mode_direct
                    y_obs[k] = y_m
                else:
                    time_since_change += step_s
                    y_obs[k] = last_meas_temp_c if last_meas_temp_c is not None else y_m
                    if not det.is_fine_resolution:
                        meas_mode[k] = mode_tobit
                        r_v[k] = det.r_meas_k2
                    elif (k % 6 == 0) and time_since_change >= 1800.0:
                        meas_mode[k] = mode_heartbeat
                        r_v[k] = zoh_kalman.R_MEAS_HEARTBEAT_FINE_K2
                    else:
                        meas_mode[k] = mode_none
                        r_v[k] = det.r_meas_k2
                air_obs_history.append((ts_k, y_m))
            else:
                time_since_change += step_s
                meas_mode[k] = mode_none
                r_v[k] = det.r_meas_k2

            if cold_rem > 0.0:
                cold_rem = max(0.0, cold_rem - step_s)

    ow_thr = zoh_kalman.OPEN_WINDOW_SLOPE_K_PER_H
    fast_300 = [
        (
            dt_s[k] == 300.0
            and meas_mode[k] == mode_direct
            and obs_slope[k] >= ow_thr
            and not cold_cap_active[k]
            and not has_surf_meas
            and not is_harvest[k]
        )
        for k in range(n)
    ]
    return _MeasurementSchedule(
        r_v=r_v,
        obs_slope=obs_slope,
        meas_mode=meas_mode,
        y_obs=y_obs,
        cold_cap_active=cold_cap_active,
        fast_300=fast_300,
    )


def build_zone_tape(
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
) -> PrecomputedZoneTape:
    """Precomputes 1D parameter-independent arrays for fast LM calibration."""
    n = hist.n_rows
    is_wk = zone == "wk"
    dt_s = hist.dt_s
    t_meas = hist.t_air_wk_c if is_wk else hist.t_air_kt_c
    u_pump = hist.u_pump_sec
    t_out = hist.t_out_c
    t_surf_meas: Sequence[float | None] = hist.t_surf_meas_wk_c if is_wk else [None] * n
    has_surf_meas = is_wk and any(primitives.is_finite_float(v) for v in t_surf_meas)
    gamma_cal: Sequence[float] = (
        hist.gamma_cal if len(hist.gamma_cal) == n else [1.0] * n
    )
    exog = _compute_exog_and_ac_fields(
        hist, zone, u_pump=u_pump, t_out=t_out, is_wk=is_wk
    )
    sched = _compute_measurement_schedule(
        hist,
        dt_s=dt_s,
        t_meas=t_meas,
        u_pump=u_pump,
        is_harvest=exog.is_harvest,
        has_surf_meas=has_surf_meas,
        is_wk=is_wk,
    )
    return PrecomputedZoneTape(
        zone=zone,
        n_rows=n,
        hyd_k_hx=hist.hyd_k_hx_wk if is_wk else hist.hyd_k_hx_kt,
        dt_s=dt_s,
        t_meas=t_meas,
        u_pump=u_pump,
        u_prod=exog.u_prod,
        t_buf_top=hist.t_buf_top_c,
        q_fh_hyd=hist.q_fh_wk_hyd_w if is_wk else hist.q_fh_kt_hyd_w,
        is_harvest=exog.is_harvest,
        ac_eff_el=exog.ac_eff_el,
        q_ac_fixed=exog.q_ac_fixed,
        t_out=t_out,
        i_sol=hist.i_sol_wk_wm2 if is_wk else hist.i_sol_kt_wm2,
        t_down=hist.t_down_wk_c if is_wk else hist.t_down_kt_c,
        q_int=hist.q_int_wk_w if is_wk else hist.q_int_kt_w,
        t_up=hist.t_up_wk_c if is_wk else [0.0] * n,
        sigma_d_sq2=exog.sigma_d_sq2,
        qc11_pump_base=exog.qc11_pump_base,
        r_v=sched.r_v,
        obs_slope=sched.obs_slope,
        meas_mode=sched.meas_mode,
        y_obs=sched.y_obs,
        cold_cap_active=sched.cold_cap_active,
        t_surf_meas=t_surf_meas,
        has_surf_meas=has_surf_meas,
        fast_300=sched.fast_300,
        gamma_cal=gamma_cal,
    )


def clone_zone_tape_for_history(
    base_tape: PrecomputedZoneTape,
    hist: preprocessing.PreprocessedHistory,
) -> PrecomputedZoneTape:
    """Clones `base_tape`, refreshing only hydraulic-pass series from `hist`."""
    gamma_cal: Sequence[float] = (
        hist.gamma_cal if len(hist.gamma_cal) == hist.n_rows else [1.0] * hist.n_rows
    )
    if base_tape.zone == "wk":
        return dataclasses.replace(
            base_tape,
            hyd_k_hx=hist.hyd_k_hx_wk,
            t_buf_top=hist.t_buf_top_c,
            q_fh_hyd=hist.q_fh_wk_hyd_w,
            q_int=hist.q_int_wk_w,
            gamma_cal=gamma_cal,
        )
    return dataclasses.replace(
        base_tape,
        hyd_k_hx=hist.hyd_k_hx_kt,
        t_buf_top=hist.t_buf_top_c,
        q_fh_hyd=hist.q_fh_kt_hyd_w,
        gamma_cal=gamma_cal,
    )


class HistoryCache:
    """Caches `PreprocessedHistory` slices and `PrecomputedZoneTape` objects.

    Keyed by `(start, end, khx_by_group, buffer_offsets, site_geometry)` and
    automatically reuses already-computed weather/solar/interfloor columns via
    `recompute_history_for_khx` whenever only `K_hx` or `buffer_offsets` vary
    for the same `(start, end)` slice. Split-AC `eta_ac` is applied per
    `ZoneParameters` in `step_q_ac_for_params` and `kalman_tape`, so cached
    histories are invariant to `eta_ac`.

    Zone tapes are cached per `(id(hist), zone)` for managed histories and
    cloned in O(1) via `clone_zone_tape_for_history` whenever a prototype tape
    already exists for the same `(start, end, site_geometry)` slice.
    """

    def __init__(
        self,
        columns: Mapping[str, Sequence[float | int]],
        *,
        flow_rates_l_min: Mapping[str, float] | None = None,
        site_geometry: contracts.SiteGeometry = building.DEFAULT_SITE_GEOMETRY,
    ) -> None:
        self._columns = columns
        self._n_total = len(columns.get("ts_utc", ()))
        self._flow_rates_l_min = flow_rates_l_min
        self._site_geometry = site_geometry
        self._slices: dict[tuple[int, int], Mapping[str, Sequence[float | int]]] = {}
        self._entries: dict[
            tuple[int, int, tuple[float, ...], float, float, contracts.SiteGeometry],
            preprocessing.PreprocessedHistory,
        ] = {}
        self._base_by_slice: dict[
            tuple[int, int, contracts.SiteGeometry],
            preprocessing.PreprocessedHistory,
        ] = {}
        self._slice_of_hist: dict[int, tuple[int, int, contracts.SiteGeometry]] = {}
        self._tapes: dict[tuple[int, contracts.ZoneId], PrecomputedZoneTape] = {}
        self._base_tape_by_slice: dict[
            tuple[tuple[int, int, contracts.SiteGeometry], contracts.ZoneId],
            PrecomputedZoneTape,
        ] = {}
        self._is_lts_row: list[bool] | None = None

    @property
    def columns(self) -> Mapping[str, Sequence[float | int]]:
        """Underlying full column mapping."""
        return self._columns

    @property
    def flow_rates_l_min(self) -> Mapping[str, float] | None:
        """Rotameter flow rates [L/min] associated with cached histories."""
        return self._flow_rates_l_min

    @property
    def site_geometry(self) -> contracts.SiteGeometry:
        """Site coordinates and PV geometry associated with cached histories."""
        return self._site_geometry

    @property
    def n_total(self) -> int:
        """Total number of rows in the underlying column mapping."""
        return self._n_total

    @property
    def is_lts_row(self) -> list[bool]:
        """Lazily computed LTS backfill mask over the full column mapping."""
        if self._is_lts_row is None:
            self._is_lts_row = preprocessing.detect_lts_and_missing_prim_rows(
                self._columns
            )[0]
        return self._is_lts_row

    def get_slice(self, start: int, end: int) -> Mapping[str, Sequence[float | int]]:
        """Returns cached `[start:end]` column slice (zero-copy when full)."""
        if start == 0 and end == self._n_total:
            return self._columns
        key = (start, end)
        sub = self._slices.get(key)
        if sub is None:
            sub = preprocessing.slice_columns(self._columns, start, end)
            self._slices[key] = sub
        return sub

    def get(
        self,
        start: int,
        end: int,
        *,
        k_hx_by_group: Mapping[str, float] | None = None,
        buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    ) -> preprocessing.PreprocessedHistory:
        """Returns cached or incrementally recomputed `PreprocessedHistory`."""
        _, k_hx_map, khx_tuple = preprocessing.resolve_flows_and_khx(
            self._flow_rates_l_min, k_hx_by_group
        )
        key = (
            start,
            end,
            khx_tuple,
            float(buffer_offsets.buf_top_offset_c),
            float(buffer_offsets.buf_bot_offset_c),
            self._site_geometry,
        )
        cached = self._entries.get(key)
        if cached is not None:
            return cached

        sub_cols = self.get_slice(start, end)
        base_key = (start, end, self._site_geometry)
        base = self._base_by_slice.get(base_key)
        if base is not None:
            hist = preprocessing.recompute_history_for_khx(
                base,
                sub_cols,
                flow_rates_l_min=self._flow_rates_l_min,
                k_hx_by_group=k_hx_map,
                buffer_offsets=buffer_offsets,
            )
        else:
            hist = preprocessing.preprocess_history_columns(
                sub_cols,
                flow_rates_l_min=self._flow_rates_l_min,
                k_hx_by_group=k_hx_map,
                lat_deg=self._site_geometry.latitude_deg,
                lon_deg=self._site_geometry.longitude_deg,
                buffer_offsets=buffer_offsets,
                pv_geometry=self._site_geometry.pv_geometry,
            )
            self._base_by_slice[base_key] = hist
        self._entries[key] = hist
        self._slice_of_hist[id(hist)] = base_key
        return hist

    def get_zone_tape(
        self,
        hist: preprocessing.PreprocessedHistory,
        zone: contracts.ZoneId,
    ) -> PrecomputedZoneTape:
        """Returns cached or O(1)-cloned `PrecomputedZoneTape` for `(hist, zone)`."""
        hist_id = id(hist)
        tape_key = (hist_id, zone)
        cached = self._tapes.get(tape_key)
        if cached is not None:
            return cached

        base_key = self._slice_of_hist.get(hist_id)
        if base_key is not None:
            proto_key = (base_key, zone)
            prototype = self._base_tape_by_slice.get(proto_key)
            if prototype is not None:
                tape = clone_zone_tape_for_history(prototype, hist)
            else:
                tape = build_zone_tape(hist, zone)
                self._base_tape_by_slice[proto_key] = tape
            self._tapes[tape_key] = tape
            return tape

        return build_zone_tape(hist, zone)


def _cold_start_step_state(
    tape: PrecomputedZoneTape,
    params: contracts.ZoneParameters,
    st: _KalmanStepState,
    k: int,
    q_fh_k: float,
    q_ac_k: float,
) -> None:
    """Resets `st` to cold-start equilibrium matching `ZoneKalmanEstimator`."""
    t_air = tape.t_meas[k]
    exog = contracts.ExogenousStepInput(
        t_out_c=tape.t_out[k],
        i_sol_wm2=tape.i_sol[k],
        t_down_c=tape.t_down[k],
        q_int_known_w=tape.q_int[k],
        t_up_c=tape.t_up[k],
    )
    t_floor_0, p11_0 = zoh_kalman.compute_cold_start_floor(
        params,
        t_air,
        exog,
        q_fh_w=q_fh_k,
        q_ac_w=q_ac_k,
        u_pump=tape.u_pump[k],
        t_buf_top_c=tape.t_buf_top[k],
    )
    st.x0 = t_air
    st.x1 = t_floor_0
    st.x2 = 0.0
    st.p00 = tape.r_v[k]
    st.p01 = 0.0
    st.p02 = 0.0
    st.p11 = p11_0
    st.p12 = 0.0
    st.p22 = 6400.0
    st.open_window_hold_rem_s = 0.0
    st.open_window_active = False


def _build_save_mask(
    save_k0_set: set[int] | None,
    limit_k: int,
) -> list[bool] | None:
    """Builds a boolean lookup mask for indices in `save_k0_set` up to `limit_k`."""
    if save_k0_set is None:
        return None
    save_mask = [False] * (limit_k + 1)
    for kk in save_k0_set:
        if 0 <= kk <= limit_k:
            save_mask[kk] = True
    return save_mask


def _build_u4_fast(
    u_prod_arr: Sequence[float],
    q_fh_hyd_arr: Sequence[float],
    khx_ratio: float,
    khx_scale_act: float,
) -> Sequence[float]:
    """Pre-scales non-harvest floor thermal power `u4` for fast-path steps."""
    if khx_scale_act == 1.0 and abs(khx_ratio - 1.0) <= 1e-9:
        return q_fh_hyd_arr
    return [
        ((qh * khx_ratio) if qh > 0.0 else 0.0) if up == 0.0 else (qh * khx_scale_act)
        for up, qh in zip(u_prod_arr, q_fh_hyd_arr, strict=True)
    ]


def _predict_slow_step(
    ctx: _SlowStepContext,
    st: _KalmanStepState,
    k: int,
    q_fh_k: float,
    q_ac_k: float,
    step_s: float,
    *,
    use_fast_vent: bool,
) -> None:
    """Runs prior state and covariance prediction in-place for a non-fast step."""
    tape = ctx.tape
    sd_sq2_k = tape.sigma_d_sq2[k]
    if step_s == 300.0 and not use_fast_vent:
        qc22 = sd_sq2_k * ctx.inv_tau_d
        ad_k = ctx.ad_std
        bd_k = ctx.bd_std
        af_row = ad_k[1]
        bf1 = bd_k[1]
        g0_k, g1_k, g2_k = ctx.g0_std, ctx.g1_std, ctx.g2_std
    elif use_fast_vent:
        # Mirror `ZoneKalmanEstimator.step` asymmetric vent-decay row split:
        # accelerated `TAU_D_VENT_S` on air/disturbance/P, nominal on floor row.
        ad_k, bd_k, _, _, _ = zoh_kalman.discretize_ab_cached(ctx.vent_params, step_s)
        g0_k, g1_k, g2_k = zoh_kalman.discretize_qd_basis_cached(
            ctx.vent_params, step_s
        )
        ad_nom, bd_nom, _, _, _ = zoh_kalman.discretize_ab_cached(ctx.params, step_s)
        af_row = ad_nom[1]
        bf1 = bd_nom[1]
        qc22 = sd_sq2_k * ctx.inv_tau_d_vent
    else:
        ad_k, bd_k, _, _, _ = zoh_kalman.discretize_ab_cached(ctx.params, step_s)
        g0_k, g1_k, g2_k = zoh_kalman.discretize_qd_basis_cached(ctx.params, step_s)
        af_row = ad_k[1]
        bf1 = bd_k[1]
        qc22 = sd_sq2_k * ctx.inv_tau_d

    ca00, ca01, ca02 = ad_k[0]
    ca10, ca11, ca12 = ad_k[1]
    ca22 = ad_k[2][2]
    af10, af11, af12 = af_row
    bk0 = bd_k[0]

    u0 = tape.t_out[k]
    u1 = tape.t_up[k]
    u2 = tape.t_down[k]
    u3 = tape.i_sol[k]
    u5 = tape.q_int[k]
    x0, x1, x2 = st.x0, st.x1, st.x2

    st.x0 = (
        ca00 * x0
        + ca01 * x1
        + ca02 * x2
        + bk0[0] * u0
        + bk0[1] * u1
        + bk0[2] * u2
        + bk0[3] * u3
        + bk0[4] * q_fh_k
        + bk0[5] * u5
        + bk0[6] * q_ac_k
    )
    st.x1 = (
        af10 * x0
        + af11 * x1
        + af12 * x2
        + bf1[0] * u0
        + bf1[1] * u1
        + bf1[2] * u2
        + bf1[3] * u3
        + bf1[4] * q_fh_k
        + bf1[5] * u5
        + bf1[6] * q_ac_k
    )
    st.x2 = ca22 * x2

    qc00 = zoh_kalman.Q_AIR_BASE_K2_S + (
        zoh_kalman.Q_AIR_OPEN_WINDOW_K2_S if st.open_window_active else 0.0
    )
    qc11 = tape.qc11_pump_base[k] + ctx.qc11_qfh_factor * q_fh_k * q_fh_k

    q00 = qc00 * g0_k[0][0] + qc11 * g1_k[0][0] + qc22 * g2_k[0][0]
    q01 = qc00 * g0_k[0][1] + qc11 * g1_k[0][1] + qc22 * g2_k[0][1]
    q02 = qc00 * g0_k[0][2] + qc11 * g1_k[0][2] + qc22 * g2_k[0][2]
    q11 = qc00 * g0_k[1][1] + qc11 * g1_k[1][1] + qc22 * g2_k[1][1]
    q12 = qc00 * g0_k[1][2] + qc11 * g1_k[1][2] + qc22 * g2_k[1][2]
    q22 = qc00 * g0_k[2][2] + qc11 * g1_k[2][2] + qc22 * g2_k[2][2]

    p00, p01, p02 = st.p00, st.p01, st.p02
    p11, p12, p22 = st.p11, st.p12, st.p22
    ap00 = ca00 * p00 + ca01 * p01 + ca02 * p02
    ap01 = ca00 * p01 + ca01 * p11 + ca02 * p12
    ap02 = ca00 * p02 + ca01 * p12 + ca02 * p22
    ap10 = ca10 * p00 + ca11 * p01 + ca12 * p02
    ap11 = ca10 * p01 + ca11 * p11 + ca12 * p12
    ap12 = ca10 * p02 + ca11 * p12 + ca12 * p22
    ap20 = ca22 * p02
    ap21 = ca22 * p12
    ap22 = ca22 * p22

    st.p00 = ap00 * ca00 + ap01 * ca01 + ap02 * ca02 + q00
    st.p01 = (
        0.5
        * (
            (ap00 * ca10 + ap01 * ca11 + ap02 * ca12)
            + (ap10 * ca00 + ap11 * ca01 + ap12 * ca02)
        )
        + q01
    )
    st.p02 = 0.5 * (ap02 * ca22 + (ap20 * ca00 + ap21 * ca01 + ap22 * ca02)) + q02
    st.p11 = ap10 * ca10 + ap11 * ca11 + ap12 * ca12 + q11
    st.p12 = 0.5 * (ap12 * ca22 + (ap20 * ca10 + ap21 * ca11 + ap22 * ca12)) + q12
    st.p22 = ap22 * ca22 + q22


def _apply_slow_air_update(
    ctx: _SlowStepContext,
    st: _KalmanStepState,
    k: int,
) -> None:
    """Applies room-air Joseph update (direct, Tobit, heartbeat, or none)."""
    tape = ctx.tape
    mm = tape.meas_mode[k]
    do_air_update = False
    e_innov = 0.0
    rv_eff = 0.0

    if mm == int(MeasMode.DIRECT):
        rv_eff = tape.r_v[k]
        e_innov = tape.y_obs[k] - st.x0
        if tape.obs_slope[k] < zoh_kalman.OPEN_WINDOW_SLOPE_K_PER_H:
            s_k = st.p00 + rv_eff
            gate_thresh = max(0.20, 2.5 * math.sqrt(max(1e-12, s_k)))
            if e_innov < -gate_thresh:
                st.open_window_hold_rem_s = zoh_kalman.OPEN_WINDOW_HOLD_S
                st.open_window_active = True
        do_air_update = True
    elif mm == int(MeasMode.TOBIT_COARSE):
        tobit = zoh_kalman.tobit_equivalent_innovation(
            y_center=tape.y_obs[k],
            half_width_k=0.10,
            mu_minus=st.x0,
            p00_minus=st.p00,
            sigma_eps_k=0.03,
        )
        if tobit is not None:
            e_innov, rv_eff = tobit
            do_air_update = True
    elif mm == int(MeasMode.HEARTBEAT_FINE):
        rv_eff = tape.r_v[k]
        e_innov = tape.y_obs[k] - st.x0
        do_air_update = True

    if not do_air_update:
        return

    pm00, pm01, pm02 = st.p00, st.p01, st.p02
    pm11, pm12, pm22 = st.p11, st.p12, st.p22
    s_val = max(1e-12, pm00 + rv_eff)
    gk0 = pm00 / s_val
    gk1 = 0.0 if st.open_window_active else (pm01 / s_val)
    gk2 = pm02 / s_val

    floor_cap_k = zoh_kalman.COLD_START_FLOOR_CAP_K
    if (
        tape.cold_cap_active[k]
        and abs(e_innov) > 1e-12
        and abs(gk1 * e_innov) > floor_cap_k
    ):
        gk1 = math.copysign(floor_cap_k / abs(e_innov), gk1)

    st.x0 += gk0 * e_innov
    st.x1 += gk1 * e_innov
    st.x2 += gk2 * e_innov

    w00 = 1.0 - gk0
    wp00 = w00 * pm00
    wp01 = w00 * pm01
    wp02 = w00 * pm02
    wp10 = -gk1 * pm00 + pm01
    wp11 = -gk1 * pm01 + pm11
    wp12 = -gk1 * pm02 + pm12
    wp20 = -gk2 * pm00 + pm02
    wp21 = -gk2 * pm01 + pm12
    wp22 = -gk2 * pm02 + pm22

    st.p00 = max(1e-14, wp00 * w00 + rv_eff * gk0 * gk0)
    st.p01 = 0.5 * (-wp00 * gk1 + wp01 + wp10 * w00) + rv_eff * gk0 * gk1
    st.p02 = 0.5 * (-wp00 * gk2 + wp02 + wp20 * w00) + rv_eff * gk0 * gk2
    st.p11 = max(1e-14, -wp10 * gk1 + wp11 + rv_eff * gk1 * gk1)
    st.p12 = 0.5 * (-wp10 * gk2 + wp12 - wp20 * gk1 + wp21) + rv_eff * gk1 * gk2
    st.p22 = max(1e-14, -wp20 * gk2 + wp22 + rv_eff * gk2 * gk2)


def _apply_surface_meas_update(
    st: _KalmanStepState,
    ys_opt: float | None,
    surf_gamma: float,
) -> None:
    """Applies optional PVC floor surface temperature Joseph update in-place."""
    if not primitives.is_finite_float(ys_opt):
        return
    h_surf = (1.0 - surf_gamma, surf_gamma, 0.0)
    e_surf = float(ys_opt) - (h_surf[0] * st.x0 + h_surf[1] * st.x1)
    x_u, p_u = zoh_kalman.joseph_scalar_update(
        (st.x0, st.x1, st.x2),
        [[st.p00, st.p01, st.p02], [st.p01, st.p11, st.p12], [st.p02, st.p12, st.p22]],
        h_row=h_surf,
        innovation=e_surf,
        r_v=zoh_kalman.R_MEAS_SURF_K2,
    )
    st.x0, st.x1, st.x2 = x_u
    st.p00, st.p01, st.p02 = p_u[0]
    st.p11, st.p12, st.p22 = p_u[1][1], p_u[1][2], p_u[2][2]


def _run_slow_kalman_step(
    ctx: _SlowStepContext,
    st: _KalmanStepState,
    k: int,
) -> None:
    """Executes one non-fast-path Kalman step in-place (cold-start, dt, vent, Tobit)."""
    tape = ctx.tape
    q_fh_k = preprocessing.compute_step_q_fh_w(
        u_prod=tape.u_prod[k],
        q_fh_hyd_w=tape.q_fh_hyd[k],
        gamma_cal=ctx.gamma_cal_arr[k],
        k_hx_w_k=ctx.params.k_hx_w_k,
        t_buf_top_c=tape.t_buf_top[k],
        t_floor_prev_c=st.x1,
        khx_ratio=ctx.khx_ratio,
        khx_scale_act=ctx.khx_scale_act,
        is_harvest=tape.is_harvest[k],
    )
    q_ac_k = (
        (tape.ac_eff_el[k] * ctx.params.eta_ac + tape.q_ac_fixed[k])
        if ctx.is_kt
        else 0.0
    )

    if tape.meas_mode[k] == int(MeasMode.COLD_START):
        _cold_start_step_state(tape, ctx.params, st, k, q_fh_k, q_ac_k)
        return

    step_s = max(1.0, tape.dt_s[k])
    if st.open_window_hold_rem_s > 0.0:
        st.open_window_hold_rem_s = max(0.0, st.open_window_hold_rem_s - step_s)
        st.open_window_active = st.open_window_hold_rem_s > 0.0
    else:
        st.open_window_active = False

    use_fast_vent = st.x2 < -1.0 and (st.open_window_active or st.x2 < -150.0)
    _predict_slow_step(ctx, st, k, q_fh_k, q_ac_k, step_s, use_fast_vent=use_fast_vent)
    _apply_slow_air_update(ctx, st, k)
    if tape.has_surf_meas:
        _apply_surface_meas_update(st, tape.t_surf_meas[k], ctx.surf_gamma)


def run_kalman_on_tape(
    tape: PrecomputedZoneTape,
    params: contracts.ZoneParameters,
    *,
    end_k: int,
    save_k0_set: set[int] | None,
    record_all: bool,
) -> TapeKalmanResult:
    """Runs unrolled scalar Kalman filter on `tape` up to `end_k` inclusive."""
    limit_k = min(end_k, tape.n_rows - 1)
    states_out: list[tuple[float, float, float]] | None = (
        [(0.0, 0.0, 0.0)] * (limit_k + 1) if record_all else None
    )
    saved_k0: dict[int, tuple[float, float]] | None = (
        {} if save_k0_set is not None else None
    )
    save_mask = _build_save_mask(save_k0_set, limit_k)

    is_kt = tape.zone == "kantoor"
    khx_ratio, khx_scale_act = preprocessing.compute_khx_scaling(
        params.k_hx_w_k, tape.hyd_k_hx
    )
    eta_ac = params.eta_ac
    c_floor_j = 3600.0 * params.c_floor_wh_k
    qc11_qfh_factor = (0.08 * 0.08) * zoh_kalman.TAU_HYDR_S / (c_floor_j * c_floor_j)
    inv_tau_d = 1.0 / (3600.0 * params.tau_d_h)
    inv_tau_d_vent = 1.0 / zoh_kalman.TAU_D_VENT_S

    # Unpack standard 300s ZOH + Q_d basis once outside the k-loop.
    ad_std, bd_std, _, _, _ = zoh_kalman.discretize_ab_cached(params, 300.0)
    g0_std, g1_std, g2_std = zoh_kalman.discretize_qd_basis_cached(params, 300.0)
    a00, a01, a02 = ad_std[0]
    a10, a11, a12 = ad_std[1]
    a22 = ad_std[2][2]
    b00, b01, b02, b03, b04, b05, b06 = bd_std[0]
    b10, b11, b12, b13, b14, b15, b16 = bd_std[1]
    b06_eta = b06 * eta_ac
    b16_eta = b16 * eta_ac

    g0_00, g0_01, g0_02 = g0_std[0]
    g0_11, g0_12, g0_22 = g0_std[1][1], g0_std[1][2], g0_std[2][2]
    g1_00, g1_01, g1_02 = g1_std[0]
    g1_11, g1_12, g1_22 = g1_std[1][1], g1_std[1][2], g1_std[2][2]
    g2_00, g2_01, g2_02 = g2_std[0]
    g2_11, g2_12, g2_22 = g2_std[1][1], g2_std[1][2], g2_std[2][2]

    gamma_cal_arr = (
        tape.gamma_cal if len(tape.gamma_cal) == tape.n_rows else [1.0] * tape.n_rows
    )
    ac_eff_arr = tape.ac_eff_el
    q_ac_fixed_arr = tape.q_ac_fixed
    t_out_arr = tape.t_out
    i_sol_arr = tape.i_sol
    t_down_arr = tape.t_down
    q_int_arr = tape.q_int
    t_up_arr = tape.t_up
    sd_sq2_arr = tape.sigma_d_sq2
    qc11_base_arr = tape.qc11_pump_base
    r_v_arr = tape.r_v
    y_obs_arr = tape.y_obs

    surf_gamma = (
        zoh_kalman.surface_temp_divider_gamma(tape.zone, params.r_fh_k_kw)
        if tape.has_surf_meas
        else 0.60
    )

    q_air_base = zoh_kalman.Q_AIR_BASE_K2_S
    qg0_00 = q_air_base * g0_00
    qg0_01 = q_air_base * g0_01
    qg0_02 = q_air_base * g0_02
    qg0_11 = q_air_base * g0_11
    qg0_12 = q_air_base * g0_12
    qg0_22 = q_air_base * g0_22
    fast_arr = tape.fast_300

    slow_ctx = _SlowStepContext(
        tape=tape,
        params=params,
        vent_params=dataclasses.replace(
            params, tau_d_h=zoh_kalman.TAU_D_VENT_S / 3600.0
        ),
        ad_std=ad_std,
        bd_std=bd_std,
        g0_std=g0_std,
        g1_std=g1_std,
        g2_std=g2_std,
        gamma_cal_arr=gamma_cal_arr,
        khx_ratio=khx_ratio,
        khx_scale_act=khx_scale_act,
        qc11_qfh_factor=qc11_qfh_factor,
        inv_tau_d=inv_tau_d,
        inv_tau_d_vent=inv_tau_d_vent,
        surf_gamma=surf_gamma,
        is_kt=is_kt,
    )
    st = _KalmanStepState()

    # k = 0 cold start
    q_ac_0 = (ac_eff_arr[0] * eta_ac + q_ac_fixed_arr[0]) if is_kt else 0.0
    _cold_start_step_state(tape, params, st, 0, tape.q_fh_hyd[0], q_ac_0)
    x0, x1, x2 = st.x0, st.x1, st.x2
    p00, p01, p02, p11, p12, p22 = st.p00, st.p01, st.p02, st.p11, st.p12, st.p22
    open_window_hold_rem_s = st.open_window_hold_rem_s

    if states_out is not None:
        states_out[0] = (x0, x1, x2)
    if save_mask is not None and saved_k0 is not None and save_mask[0]:
        saved_k0[0] = (x0, x1)

    a22_sq = a22 * a22
    u4_fast = _build_u4_fast(tape.u_prod, tape.q_fh_hyd, khx_ratio, khx_scale_act)

    for k in range(1, limit_k + 1):
        if fast_arr[k] and open_window_hold_rem_s == 0.0 and x2 >= -150.0:
            # Scalar covariance fast-path (algebraically equivalent to
            # `zoh_kalman.joseph_scalar_update` for `H = [1, 0, 0]`):
            # W = I - K*H leaves columns 1..2 of row 0 zero and columns 1..2 of
            # rows 1..2 equal to identity, so unrolling `0.5*(W*P*W^T + sym) +
            # R_v*K*K^T` with `max(1e-14, diag)` gives bit-consistent SPD
            # updates with zero per-step tuple/list allocations across 25k rows.
            u4 = u4_fast[k]
            xm0 = (
                a00 * x0
                + a01 * x1
                + a02 * x2
                + b00 * t_out_arr[k]
                + b01 * t_up_arr[k]
                + b02 * t_down_arr[k]
                + b03 * i_sol_arr[k]
                + b04 * u4
                + b05 * q_int_arr[k]
            )
            xm1 = (
                a10 * x0
                + a11 * x1
                + a12 * x2
                + b10 * t_out_arr[k]
                + b11 * t_up_arr[k]
                + b12 * t_down_arr[k]
                + b13 * i_sol_arr[k]
                + b14 * u4
                + b15 * q_int_arr[k]
            )
            if is_kt:
                ac_e = ac_eff_arr[k]
                ac_f = q_ac_fixed_arr[k]
                xm0 += b06_eta * ac_e + b06 * ac_f
                xm1 += b16_eta * ac_e + b16 * ac_f
            xm2 = a22 * x2
            qc11 = qc11_base_arr[k] + qc11_qfh_factor * u4 * u4
            qc22 = sd_sq2_arr[k] * inv_tau_d
            ap00 = a00 * p00 + a01 * p01 + a02 * p02
            ap01 = a00 * p01 + a01 * p11 + a02 * p12
            ap02 = a00 * p02 + a01 * p12 + a02 * p22
            ap10 = a10 * p00 + a11 * p01 + a12 * p02
            ap11 = a10 * p01 + a11 * p11 + a12 * p12
            ap12 = a10 * p02 + a11 * p12 + a12 * p22
            ap20 = a22 * p02
            ap21 = a22 * p12
            ap22 = a22 * p22
            pm00 = (
                ap00 * a00
                + ap01 * a01
                + ap02 * a02
                + (qg0_00 + qc11 * g1_00 + qc22 * g2_00)
            )
            pm01 = 0.5 * (
                (ap00 * a10 + ap01 * a11 + ap02 * a12)
                + (ap10 * a00 + ap11 * a01 + ap12 * a02)
            ) + (qg0_01 + qc11 * g1_01 + qc22 * g2_01)
            pm02 = 0.5 * (ap02 * a22 + (ap20 * a00 + ap21 * a01 + ap22 * a02)) + (
                qg0_02 + qc11 * g1_02 + qc22 * g2_02
            )
            pm11 = (
                ap10 * a10
                + ap11 * a11
                + ap12 * a12
                + (qg0_11 + qc11 * g1_11 + qc22 * g2_11)
            )
            pm12 = 0.5 * (ap12 * a22 + (ap20 * a10 + ap21 * a11 + ap22 * a12)) + (
                qg0_12 + qc11 * g1_12 + qc22 * g2_12
            )
            pm22 = a22_sq * p22 + (qg0_22 + qc11 * g1_22 + qc22 * g2_22)
            rv_eff = r_v_arr[k]
            e_innov = y_obs_arr[k] - xm0
            inv_s = 1.0 / max(1e-12, pm00 + rv_eff)
            gk0 = pm00 * inv_s
            gk1 = pm01 * inv_s
            gk2 = pm02 * inv_s
            x0 = xm0 + gk0 * e_innov
            x1 = xm1 + gk1 * e_innov
            x2 = xm2 + gk2 * e_innov
            w00 = 1.0 - gk0
            wp00 = w00 * pm00
            wp01 = w00 * pm01
            wp02 = w00 * pm02
            wp10 = -gk1 * pm00 + pm01
            wp11 = -gk1 * pm01 + pm11
            wp12 = -gk1 * pm02 + pm12
            wp20 = -gk2 * pm00 + pm02
            wp21 = -gk2 * pm01 + pm12
            wp22 = -gk2 * pm02 + pm22
            p00 = max(1e-14, wp00 * w00 + rv_eff * gk0 * gk0)
            p01 = 0.5 * (-wp00 * gk1 + wp01 + wp10 * w00) + rv_eff * gk0 * gk1
            p02 = 0.5 * (-wp00 * gk2 + wp02 + wp20 * w00) + rv_eff * gk0 * gk2
            p11 = max(1e-14, -wp10 * gk1 + wp11 + rv_eff * gk1 * gk1)
            p12 = 0.5 * (-wp10 * gk2 + wp12 - wp20 * gk1 + wp21) + rv_eff * gk1 * gk2
            p22 = max(1e-14, -wp20 * gk2 + wp22 + rv_eff * gk2 * gk2)
        else:
            st.x0, st.x1, st.x2 = x0, x1, x2
            st.p00, st.p01, st.p02 = p00, p01, p02
            st.p11, st.p12, st.p22 = p11, p12, p22
            st.open_window_hold_rem_s = open_window_hold_rem_s
            _run_slow_kalman_step(slow_ctx, st, k)
            x0, x1, x2 = st.x0, st.x1, st.x2
            p00, p01, p02 = st.p00, st.p01, st.p02
            p11, p12, p22 = st.p11, st.p12, st.p22
            open_window_hold_rem_s = st.open_window_hold_rem_s

        if states_out is not None:
            states_out[k] = (x0, x1, x2)
        if save_mask is not None and saved_k0 is not None and save_mask[k]:
            saved_k0[k] = (x0, x1)

    return TapeKalmanResult(
        states=states_out,
        saved_k0=saved_k0,
        ad_std=ad_std,
        bd_std=bd_std,
        khx_ratio=khx_ratio,
        khx_scale_act=khx_scale_act,
    )


def evaluate_windows_on_tape(
    tape: PrecomputedZoneTape,
    params: contracts.ZoneParameters,
    window_specs: Sequence[WindowSpec],
) -> list[float]:
    """Evaluates trajectory MAP residuals via unrolled scalar Kalman + ZOH."""
    if not window_specs or tape.n_rows == 0:
        return []

    max_k0 = max(spec.k0 for spec in window_specs)
    needed_k0 = {spec.k0 for spec in window_specs}
    run = run_kalman_on_tape(
        tape,
        params,
        end_k=max_k0,
        save_k0_set=needed_k0,
        record_all=False,
    )
    if run.saved_k0 is None:
        raise RuntimeError("run_kalman_on_tape did not return saved_k0 states")

    residuals: list[float] = []
    for spec in window_specs:
        ox0, ox1 = run.saved_k0[spec.k0]
        errs, _ = rollout_open_loop_window_fast(
            tape,
            spec.k0,
            spec.length_steps,
            (ox0, ox1, 0.0),
            params,
            run.ad_std,
            run.bd_std,
            run.khx_ratio,
            run.khx_scale_act,
        )
        w_factor = spec.w_factor
        for pt in spec.sample_pts:
            residuals.append(errs[pt - 1] * w_factor)
    return residuals


def reconstruct_states_on_tape(
    tape: PrecomputedZoneTape,
    params: contracts.ZoneParameters,
    end_k: int | None = None,
) -> list[tuple[float, float, float]]:
    """Runs unrolled scalar Kalman filter on `tape` up to `end_k` inclusive."""
    n = tape.n_rows
    if n == 0:
        return []
    limit_k = (n - 1) if end_k is None else min(end_k, n - 1)
    run = run_kalman_on_tape(
        tape,
        params,
        end_k=limit_k,
        save_k0_set=None,
        record_all=True,
    )
    if run.states is None:
        raise RuntimeError("run_kalman_on_tape did not return recorded states")
    return run.states


def reconstruct_states_tuples(
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
    params: contracts.ZoneParameters,
    *,
    history_cache: HistoryCache | None = None,
) -> list[tuple[float, float, float]]:
    """Fast scalar Kalman state reconstruction returning `(t_air, t_floor, d)`."""
    tape = (
        history_cache.get_zone_tape(hist, zone)
        if history_cache is not None
        else build_zone_tape(hist, zone)
    )
    return reconstruct_states_on_tape(tape, params)


def rollout_open_loop_window_fast(
    tape: PrecomputedZoneTape,
    k0: int,
    length_steps: int,
    state_init: tuple[float, float, float],
    params: contracts.ZoneParameters,
    ad_std: zoh_kalman.Mat3,
    bd_std: zoh_kalman.Mat3x7,
    khx_ratio: float,
    khx_scale_act: float,
) -> tuple[list[float], list[float]]:
    """Fast unrolled open-loop ZOH rollout preserving all 3 states & 7 inputs."""
    ox0, ox1, ox2 = state_init
    is_kt = tape.zone == "kantoor"
    khx = params.k_hx_w_k
    eta_ac = params.eta_ac

    a00, a01, a02 = ad_std[0]
    a10, a11, a12 = ad_std[1]
    a22 = ad_std[2][2]
    b00, b01, b02, b03, b04, b05, b06 = bd_std[0]
    b10, b11, b12, b13, b14, b15, b16 = bd_std[1]

    dt_arr = tape.dt_s
    t_meas_arr = tape.t_meas
    u_prod_arr = tape.u_prod
    t_buf_top_arr = tape.t_buf_top
    q_fh_hyd_arr = tape.q_fh_hyd
    is_harvest_arr = tape.is_harvest
    gamma_cal_arr = (
        tape.gamma_cal if len(tape.gamma_cal) == tape.n_rows else [1.0] * tape.n_rows
    )
    ac_eff_arr = tape.ac_eff_el
    q_ac_fixed_arr = tape.q_ac_fixed
    t_out_arr = tape.t_out
    i_sol_arr = tape.i_sol
    t_down_arr = tape.t_down
    q_int_arr = tape.q_int
    t_up_arr = tape.t_up

    errs: list[float] = [0.0] * length_steps
    q_fhs: list[float] = [0.0] * length_steps

    for s in range(1, length_steps + 1):
        idx = k0 + s
        q_fh_s = preprocessing.compute_step_q_fh_w(
            u_prod=u_prod_arr[idx],
            q_fh_hyd_w=q_fh_hyd_arr[idx],
            gamma_cal=gamma_cal_arr[idx],
            k_hx_w_k=khx,
            t_buf_top_c=t_buf_top_arr[idx],
            t_floor_prev_c=ox1,
            khx_ratio=khx_ratio,
            khx_scale_act=khx_scale_act,
            is_harvest=is_harvest_arr[idx],
        )
        q_ac_s = (ac_eff_arr[idx] * eta_ac + q_ac_fixed_arr[idx]) if is_kt else 0.0

        dt_idx = dt_arr[idx]
        if dt_idx == 300.0:
            nx0 = (
                a00 * ox0
                + a01 * ox1
                + a02 * ox2
                + b00 * t_out_arr[idx]
                + b01 * t_up_arr[idx]
                + b02 * t_down_arr[idx]
                + b03 * i_sol_arr[idx]
                + b04 * q_fh_s
                + b05 * q_int_arr[idx]
                + b06 * q_ac_s
            )
            nx1 = (
                a10 * ox0
                + a11 * ox1
                + a12 * ox2
                + b10 * t_out_arr[idx]
                + b11 * t_up_arr[idx]
                + b12 * t_down_arr[idx]
                + b13 * i_sol_arr[idx]
                + b14 * q_fh_s
                + b15 * q_int_arr[idx]
                + b16 * q_ac_s
            )
            ox2 = a22 * ox2
        else:
            ad_o, bd_o, _, _, _ = zoh_kalman.discretize_ab_cached(params, dt_idx)
            bo0 = bd_o[0]
            bo1 = bd_o[1]
            nx0 = (
                ad_o[0][0] * ox0
                + ad_o[0][1] * ox1
                + ad_o[0][2] * ox2
                + bo0[0] * t_out_arr[idx]
                + bo0[1] * t_up_arr[idx]
                + bo0[2] * t_down_arr[idx]
                + bo0[3] * i_sol_arr[idx]
                + bo0[4] * q_fh_s
                + bo0[5] * q_int_arr[idx]
                + bo0[6] * q_ac_s
            )
            nx1 = (
                ad_o[1][0] * ox0
                + ad_o[1][1] * ox1
                + ad_o[1][2] * ox2
                + bo1[0] * t_out_arr[idx]
                + bo1[1] * t_up_arr[idx]
                + bo1[2] * t_down_arr[idx]
                + bo1[3] * i_sol_arr[idx]
                + bo1[4] * q_fh_s
                + bo1[5] * q_int_arr[idx]
                + bo1[6] * q_ac_s
            )
            ox2 = ad_o[2][2] * ox2

        ox0, ox1 = nx0, nx1
        errs[s - 1] = ox0 - t_meas_arr[idx]
        q_fhs[s - 1] = q_fh_s

    return errs, q_fhs
