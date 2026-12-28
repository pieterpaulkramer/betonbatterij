"""Telemetry ETL and RingBuffer preprocessing.

Owns all pure-Python preprocessing steps shared across Kalman estimation,
hindcast evaluation, COP calibration, and batch parameter identification:
- Raw 5-minute step parsing (`parse_raw_step`),
- LTS backfill detection (`detect_lts_and_missing_prim_rows`),
- Chronological raw-aware train/holdout splitting (`compute_train_holdout_split`),
- Full/incremental columnar history preprocessing (`PreprocessedHistory`,
  `preprocess_history_columns`, `recompute_history_for_khx`,
  `build_zone_exog_list`), and
- Single-source waterside `Q_fh` scaling/harvest (`compute_khx_scaling`,
  `compute_step_q_fh_w`, `step_q_fh_for_params`).

Does not own Kalman filter recursion (`zoh_kalman.py`, `kalman_tape.py`),
hindcast scoring (`evaluation.py`), or file/JSON I/O (`telemetry/telemetry_export.py`).

Units: timestamps in UTC seconds, temperatures in °C, thermal/electrical powers
in W, wind speeds in m/s, irradiance in W/m².
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from custom_components.betonbatterij import const

from .. import (
    contracts,
    primitives,
)
from ..physics import (
    building,
    solar_weather,
)
from . import (
    hydraulics,
    priors,
)

if TYPE_CHECKING:
    from . import kalman_tape

EVAL_14D_STEPS: int = 14 * const.STEPS_PER_DAY  # 4,032 steps
HORIZON_6H_STEPS: int = 72  # 6.0 hours
COOLING_TAIL_STEPS: int = 24  # 2.0 hours post-cooling exclusion


def row_float(
    raw_row: Mapping[str, Any],
    key: str,
    default: float = 0.0,
    alt_key: str | None = None,
) -> float:
    """Reads a finite float from `raw_row[key]` (or `alt_key`)."""
    val = raw_row.get(key)
    if val is None and alt_key is not None:
        val = raw_row.get(alt_key)
    return float(val) if primitives.is_finite_float(val) else default


@dataclasses.dataclass(frozen=True, slots=True)
class RawStepParsed:
    """Canonical parsed inputs for a single real-time 5-minute step.

    Attributes:
        ts_utc: Window-end Unix UTC timestamp [s].
        has_flags: True when the raw row included an explicit `flags` bitmask.
        flags: Status bitmask for this step.
        aanwezig: Household occupancy flag.
        t_dak_c: Optional primary roof/garden outdoor sensor [°C].
        t_weather_c: Optional meteorological outdoor temperature [°C].
        t_hm_c: Optional HeishaMon outdoor sensor [°C].
        v_wind_ms: Non-negative outdoor wind speed [m/s].
        has_preproj_solar: True when pre-projected `i_sol_*` replace `p_pv_w`.
        i_sol_wk_preproj_wm2: Pre-projected `wk` irradiance if provided [W/m²].
        i_sol_kt_preproj_wm2: Pre-projected `kantoor` irradiance if provided [W/m²].
        p_pv_w: Measured PV inverter AC power [W] (NaN if explicitly `None`).
        p_pv_forecast_w: Forecast.Solar power estimate [W].
        epex_eur_kwh: Day-ahead electricity price [EUR/kWh].
        screen_small_pos: Small exterior screen opening `[0..100]`.
        screen_large_pos: Large exterior screen opening `[0..100]`.
        t_air_wk_c: Living-room air temperature [°C].
        t_air_kt_c: Attic-office air temperature [°C].
        room_temps: Room air temperature mapping across all 10 groups [°C].
        u_pump_sec: Secondary circulation pump duty `[0..1]`.
        u_valves: Effective valve openings `[0..1]` across all 10 groups.
        threeway_room: True when primary 3-way valve is set to `Room`.
        wp_defrost: True when primary heat pump defrost is active.
        v_prim_l_min: Primary heat-pump water flow rate [L/min].
        p_prim_th_w: Integrated primary thermal power [W].
        f_comp_hz: Compressor operating frequency [Hz].
        t_buf_top_start_c: Raw buffer top temperature at step start [°C].
        t_buf_top_end_c: Raw buffer top temperature at step end [°C].
        t_buf_bot_start_c: Raw buffer bottom temperature at step start [°C].
        t_buf_bot_end_c: Raw buffer bottom temperature at step end [°C].
        t_bg_sup_c: Optional clamp-on BG manifold supply sensor [°C].
        t_bg_ret_c: Optional clamp-on BG manifold return sensor [°C].
        p_el_ac_kt_w: Split-AC electrical power [W].
        ac_mode_code: Numeric AC mode code.
        p_desk_kt_w: Non-negative desk smart-plug power [W], or `None` if
            missing or negative (activating PIR fallback).
        pir_occ_kt: Split-AC radar occupancy fraction `[0..1]`.
        p_growlights_kt_w: Office grow-light electrical power [W].
        ac_defrost: True when split-AC defrost is active.
        t_surf_meas_wk_c: Optional PVC floor surface sensor reading in `wk` [°C].
    """

    ts_utc: int
    has_flags: bool
    flags: int
    aanwezig: bool
    t_dak_c: float | None
    t_weather_c: float | None
    t_hm_c: float | None
    v_wind_ms: float
    has_preproj_solar: bool
    i_sol_wk_preproj_wm2: float
    i_sol_kt_preproj_wm2: float
    p_pv_w: float
    p_pv_forecast_w: float
    epex_eur_kwh: float
    screen_small_pos: float
    screen_large_pos: float
    t_air_wk_c: float
    t_air_kt_c: float
    room_temps: dict[str, float | None]
    u_pump_sec: float
    u_valves: dict[str, float]
    threeway_room: bool
    wp_defrost: bool
    v_prim_l_min: float
    p_prim_th_w: float
    f_comp_hz: float
    t_buf_top_start_c: float
    t_buf_top_end_c: float
    t_buf_bot_start_c: float
    t_buf_bot_end_c: float
    t_bg_sup_c: float | None
    t_bg_ret_c: float | None
    p_el_ac_kt_w: float
    ac_mode_code: float
    p_desk_kt_w: float | None
    pir_occ_kt: float
    p_growlights_kt_w: float
    ac_defrost: bool
    t_surf_meas_wk_c: float | None


def parse_raw_step(
    raw_row: Mapping[str, Any],
    *,
    default_ts_utc: int = 0,
    default_t_wk: float = 19.5,
    default_t_kt: float = 19.0,
) -> RawStepParsed:
    """Parses one raw 5-minute row with unified bounds and glitch rejection.

    Applies `primitives.opt_float(..., min_valid=0.0)` to `p_desk_kt_w` so
    negative smart-plug glitches trigger PIR fallback consistently with
    `preprocess_history_columns`.

    Args:
        raw_row: Raw 5-minute accumulator or RingBuffer row mapping.
        default_ts_utc: Fallback UTC timestamp when `ts_utc` is omitted.
        default_t_wk: Fallback living-room air temperature [°C].
        default_t_kt: Fallback attic-office air temperature [°C].

    Returns:
        Frozen `RawStepParsed` structure.
    """
    ts_utc = int(raw_row.get("ts_utc", default_ts_utc))
    has_flags = "flags" in raw_row
    default_fl = const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG
    fl = int(raw_row["flags"]) if has_flags else default_fl
    aanwezig = (
        bool(fl & const.FLAG_AANWEZIG)
        if has_flags
        else bool(raw_row.get("aanwezig", True))
    )

    t_dak = primitives.opt_float(raw_row.get("t_out_dak_c"))
    t_wea = primitives.opt_float(raw_row.get("t_out_weather_c"))
    t_hm = primitives.opt_float(raw_row.get("t_out_hm_c"))
    if t_dak is None and t_wea is None and t_hm is None:
        t_dak = primitives.opt_float(raw_row.get("t_out_c"))

    v_wind = max(0.0, row_float(raw_row, "v_wind_ms", 3.0))

    has_preproj_solar = (
        "i_sol_wk_wm2" in raw_row
        and "i_sol_kt_wm2" in raw_row
        and "p_pv_w" not in raw_row
    )
    if has_preproj_solar:
        i_sol_wk_pre = max(0.0, row_float(raw_row, "i_sol_wk_wm2", 0.0))
        i_sol_kt_pre = max(0.0, row_float(raw_row, "i_sol_kt_wm2", 0.0))
        p_pv = 0.0
    else:
        i_sol_wk_pre = 0.0
        i_sol_kt_pre = 0.0
        if "p_pv_w" in raw_row:
            raw_pv = raw_row["p_pv_w"]
            p_pv = math.nan if raw_pv is None else float(raw_pv)
        else:
            p_pv = 0.0

    t_wk = row_float(raw_row, "t_air_wk_c", default_t_wk)
    t_kt = row_float(raw_row, "t_air_kantoor_c", default_t_kt, "t_air_kt_c")
    room_temps: dict[str, float | None] = {
        "wk": t_wk,
        "gang": t_wk - 0.8,
        "slaapkamer": primitives.opt_float(raw_row.get("t_air_slaapkamer_c")),
        "badkamer": primitives.opt_float(raw_row.get("t_air_badkamer_c")),
        "werkkamer_1e": primitives.opt_float(raw_row.get("t_air_werkkamer_1e_c")),
        "kamer_1e_midden": primitives.opt_float(raw_row.get("t_air_kamer_1e_midden_c")),
        "kamer_1e_zuid": primitives.opt_float(raw_row.get("t_air_kamer_1e_zuid_c")),
        "kantoor": t_kt,
        "badkamer_boven": primitives.opt_float(raw_row.get("t_air_badkamer_boven_c")),
        "logeerkamer": primitives.opt_float(raw_row.get("t_air_logeerkamer_c")),
    }

    u_bg = min(1.0, max(0.0, row_float(raw_row, "u_eff_bg", 0.0, "u_eff_wk")))
    u_kt = min(1.0, max(0.0, row_float(raw_row, "u_eff_kantoor", 0.0, "u_eff_kt")))
    u_pump = min(1.0, max(0.0, row_float(raw_row, "u_pump_sec", 0.0)))
    u_valves: dict[str, float] = {
        "wk": u_bg,
        "gang": u_bg,
        "slaapkamer": min(1.0, max(0.0, row_float(raw_row, "u_eff_slaapkamer", 0.0))),
        "badkamer": min(1.0, max(0.0, row_float(raw_row, "u_eff_badkamer", 0.0))),
        "werkkamer_1e": min(
            1.0, max(0.0, row_float(raw_row, "u_eff_werkkamer_1e", 0.0))
        ),
        "kamer_1e_midden": min(
            1.0, max(0.0, row_float(raw_row, "u_eff_kamer_1e_midden", 0.0))
        ),
        "kamer_1e_zuid": min(
            1.0, max(0.0, row_float(raw_row, "u_eff_kamer_1e_zuid", 0.0))
        ),
        "kantoor": u_kt,
        "badkamer_boven": min(
            1.0, max(0.0, row_float(raw_row, "u_eff_badkamer_boven", 0.0))
        ),
        "logeerkamer": min(1.0, max(0.0, row_float(raw_row, "u_eff_logeerkamer", 0.0))),
    }

    threeway_room = (
        bool(raw_row["threeway_room"])
        if "threeway_room" in raw_row
        else ((fl & const.FLAG_DHW_TANK) == 0)
    )
    wp_defrost = bool(raw_row.get("wp_defrost", bool(fl & const.FLAG_DEFROST_WP)))

    t_top_e = row_float(raw_row, "t_buf_top_end_c", 22.0, "t_buf_top_c")
    t_top_s = row_float(raw_row, "t_buf_top_start_c", t_top_e)
    t_bot_e = row_float(raw_row, "t_buf_bot_end_c", t_top_e - 1.0, "t_buf_bot_c")
    t_bot_s = row_float(raw_row, "t_buf_bot_start_c", t_bot_e)

    return RawStepParsed(
        ts_utc=ts_utc,
        has_flags=has_flags,
        flags=fl,
        aanwezig=aanwezig,
        t_dak_c=t_dak,
        t_weather_c=t_wea,
        t_hm_c=t_hm,
        v_wind_ms=v_wind,
        has_preproj_solar=has_preproj_solar,
        i_sol_wk_preproj_wm2=i_sol_wk_pre,
        i_sol_kt_preproj_wm2=i_sol_kt_pre,
        p_pv_w=p_pv,
        p_pv_forecast_w=row_float(raw_row, "p_pv_forecast_w", 0.0),
        epex_eur_kwh=row_float(raw_row, "epex_eur_kwh", 0.20),
        screen_small_pos=row_float(raw_row, "screen_small_pos", 100.0),
        screen_large_pos=row_float(raw_row, "screen_large_pos", 100.0),
        t_air_wk_c=t_wk,
        t_air_kt_c=t_kt,
        room_temps=room_temps,
        u_pump_sec=u_pump,
        u_valves=u_valves,
        threeway_room=threeway_room,
        wp_defrost=wp_defrost,
        v_prim_l_min=max(0.0, row_float(raw_row, "v_prim_l_min", 0.0)),
        p_prim_th_w=row_float(raw_row, "p_prim_th_w", 0.0),
        f_comp_hz=max(0.0, row_float(raw_row, "f_comp_hz", 0.0)),
        t_buf_top_start_c=t_top_s,
        t_buf_top_end_c=t_top_e,
        t_buf_bot_start_c=t_bot_s,
        t_buf_bot_end_c=t_bot_e,
        t_bg_sup_c=primitives.opt_float(raw_row.get("t_bg_sup_c")),
        t_bg_ret_c=primitives.opt_float(raw_row.get("t_bg_ret_c")),
        p_el_ac_kt_w=max(0.0, row_float(raw_row, "p_el_ac_kt_w", 0.0)),
        ac_mode_code=row_float(raw_row, "ac_mode_code", 0.0),
        p_desk_kt_w=primitives.opt_float(raw_row.get("p_desk_kt_w"), min_valid=0.0),
        pir_occ_kt=row_float(raw_row, "pir_occ_kt", 0.0),
        p_growlights_kt_w=max(0.0, row_float(raw_row, "p_growlights_kt_w", 0.0)),
        ac_defrost=bool(fl & const.FLAG_DEFROST_AC),
        t_surf_meas_wk_c=primitives.opt_float(raw_row.get("t_floor_surf_meas_wk_c")),
    )


# ============================================================================
# LTS Detection, Train/Holdout Split, and Columnar History Preprocessing
# ============================================================================
@dataclasses.dataclass(slots=True)
class PreprocessedHistory:
    """Precomputed exogenous, hydraulic, and flag series over a column slice.

    Attributes:
        n_rows: Number of 5-minute rows in the slice.
        ts_utc: Unix UTC timestamps at window ends [s].
        flags: Bitmask status flags per step.
        dt_s: Step duration [s].
        t_out_c: Selected outdoor temperature [°C].
        v_wind_ms: Wind speed [m/s].
        i_sol_wk_wm2: Projected solar irradiance on `wk` glazing + screens [W/m²].
        i_sol_kt_wm2: Projected solar irradiance on `kantoor` roof [W/m²].
        tau_screen_wk: Effective solar screen transmittance for `wk` [-].
        pv_fallback: Per-step flag indicating Forecast.Solar fallback usage.
        t_up_wk_c: Soft 1st-floor ceiling boundary temperature above `wk` [°C].
        t_down_wk_c: Ground temperature boundary below `wk` [°C].
        t_down_kt_c: Soft 1st-floor boundary temperature below `kantoor` [°C].
        q_int_wk_w: Known internal heat gain in `wk` (baseload + 1e leak) [W].
        q_int_kt_w: Known internal heat gain in `kantoor` (growlights + desk/PIR) [W].
        q_ac_base_kt_w: Baseline AC power for non-heating modes in `kantoor` [W].
        p_el_ac_kt_w: Electrical split-AC power in `kantoor` [W].
        ac_mode_code: Numeric AC mode code per step.
        p_desk_kt_w: Measured desk plug power in `kantoor` [W].
        pir_occ_kt: Occupancy radar duty in `kantoor` [0..1].
        u_pump_sec: Secondary circulation pump duty [0..1].
        u_eff_wk: Effective BG valve opening [0..1].
        u_eff_kt: Effective `kantoor` valve opening [0..1].
        t_buf_top_c: Calibrated top 200 L buffer temp at window end [°C].
        t_buf_bot_cal_c: Calibrated bottom 200 L buffer temperature [°C].
        t_sup_sec_c: Effective midpoint secondary manifold supply temp [°C].
        f_comp_hz: Heat pump compressor frequency [Hz].
        p_prim_th_w: Primary heat pump thermal power [W].
        q_fh_wk_hyd_w: Hydraulic floor heating power in `wk` [W].
        q_fh_kt_hyd_w: Hydraulic floor heating power in `kantoor` [W].
        q_sec_tot_w: Total secondary floor heating power across all groups [W].
        f_flow_wk: Flow share of `wk` [-].
        f_flow_kt: Flow share of `kantoor` [-].
        t_air_wk_c: Measured air temperature in `wk` [°C].
        t_air_kt_c: Measured air temperature in `kantoor` [°C].
        t_surf_meas_wk_c: Optional PVC surface sensor reading in `wk` [°C].
        d_est_col_wk_w: Stored online disturbance column for `wk` [W].
        d_est_col_kt_w: Stored online disturbance column for `kantoor` [W].
        cooling_or_tail: Mask covering active cooling plus 2.0h post-cooling tail.
        hyd_k_hx_wk: Reference `K_hx` used for `wk` in hydraulic pass [W/K].
        hyd_k_hx_kt: Reference `K_hx` used for `kantoor` in hydraulic pass [W/K].
        p_wp_raw_el_w: Raw heat-pump electrical power [W].
        is_lts_row: Per-step mask for `FLAG_LTS_BACKFILL` rows.
        missing_prim_th: Per-step mask where primary thermal power is missing.
        gamma_cal: Per-step 30-min telescoped calorimetric scale factor [-].
        buf_top_offset_c: Applied additive top 1-Wire buffer offset [°C].
        buf_bot_offset_c: Applied additive bottom 1-Wire buffer offset [°C].
        final_gamma_cal: End-of-slice `HydraulicModel.gamma_cal` [-].
        final_t_floor_proxy_c: End-of-slice unmodeled slab proxies [°C].
    """

    n_rows: int
    ts_utc: list[int]
    flags: list[int]
    dt_s: list[float]
    t_out_c: list[float]
    v_wind_ms: list[float]
    i_sol_wk_wm2: list[float]
    i_sol_kt_wm2: list[float]
    tau_screen_wk: list[float]
    pv_fallback: list[bool]
    t_up_wk_c: list[float]
    t_down_wk_c: list[float]
    t_down_kt_c: list[float]
    q_int_wk_w: list[float]
    q_int_kt_w: list[float]
    q_ac_base_kt_w: list[float]
    p_el_ac_kt_w: list[float]
    ac_mode_code: list[float]
    p_desk_kt_w: list[float]
    pir_occ_kt: list[float]
    u_pump_sec: list[float]
    u_eff_wk: list[float]
    u_eff_kt: list[float]
    t_buf_top_c: list[float]
    t_buf_bot_cal_c: list[float]
    t_sup_sec_c: list[float]
    f_comp_hz: list[float]
    p_prim_th_w: list[float]
    q_fh_wk_hyd_w: list[float]
    q_fh_kt_hyd_w: list[float]
    q_sec_tot_w: list[float]
    f_flow_wk: list[float]
    f_flow_kt: list[float]
    t_air_wk_c: list[float]
    t_air_kt_c: list[float]
    t_surf_meas_wk_c: list[float | None]
    d_est_col_wk_w: list[float]
    d_est_col_kt_w: list[float]
    cooling_or_tail: list[bool]
    hyd_k_hx_wk: float
    hyd_k_hx_kt: float
    p_wp_raw_el_w: list[float] = dataclasses.field(default_factory=list)
    is_lts_row: list[bool] = dataclasses.field(default_factory=list)
    missing_prim_th: list[bool] = dataclasses.field(default_factory=list)
    tape_wk: kalman_tape.PrecomputedZoneTape | None = dataclasses.field(
        default=None, repr=False, compare=False
    )
    tape_kt: kalman_tape.PrecomputedZoneTape | None = dataclasses.field(
        default=None, repr=False, compare=False
    )
    gamma_cal: list[float] = dataclasses.field(default_factory=list)
    buf_top_offset_c: float = 0.0
    buf_bot_offset_c: float = priors.BUF_BOT_SENSOR_OFFSET_C
    final_gamma_cal: float = 1.0
    final_t_floor_proxy_c: dict[str, float] = dataclasses.field(default_factory=dict)
    final_proxy_initialized: frozenset[str] = frozenset()
    hyd_k_hx_by_group: tuple[float, ...] = ()


def _advance_slab_temp_zoh(
    t_floor_c: float,
    t_air_c: float,
    q_w: float,
    h_fh_w_k: float,
    c_floor_j_k: float,
    dt_s: float,
) -> float:
    """Advances slab core temperature over `dt_s` via exact ZOH decay."""
    if c_floor_j_k <= 0.0 or dt_s <= 0.0:
        return t_floor_c
    if h_fh_w_k > 0.0:
        t_eq = t_air_c + q_w / h_fh_w_k
        alpha = math.exp(-dt_s * h_fh_w_k / c_floor_j_k)
        return t_eq + (t_floor_c - t_eq) * alpha
    return t_floor_c + (dt_s / c_floor_j_k) * q_w


def _is_finite_entry(seq: Sequence[float | int] | None, k: int) -> bool:
    """Returns True when `seq[k]` exists and is a finite non-boolean number."""
    return seq is not None and k < len(seq) and primitives.is_finite_float(seq[k])


def _detect_missing_prim_th_rows(
    columns: Mapping[str, Sequence[float | int]],
    n: int,
    is_lts_row: Sequence[bool],
) -> list[bool]:
    """Returns per-row mask where primary thermal power or WP temps are missing."""
    p_prim_seq = columns.get("p_prim_th_w")
    has_both_wp_temps = ("t_wp_out_c" in columns) and ("t_wp_in_c" in columns)
    wp_out_seq = columns.get("t_wp_out_c") if has_both_wp_temps else None
    wp_in_seq = columns.get("t_wp_in_c") if has_both_wp_temps else None

    missing_prim_th: list[bool] = [False] * n
    for k in range(n):
        if is_lts_row[k] or not _is_finite_entry(p_prim_seq, k):
            missing_prim_th[k] = True
            continue
        if (
            wp_out_seq is not None
            and wp_in_seq is not None
            and (
                not _is_finite_entry(wp_out_seq, k)
                or not _is_finite_entry(wp_in_seq, k)
            )
        ):
            missing_prim_th[k] = True
    return missing_prim_th


def detect_lts_and_missing_prim_rows(
    columns: Mapping[str, Sequence[float | int]],
) -> tuple[list[bool], list[bool]]:
    """Detects `FLAG_LTS_BACKFILL` rows and missing `p_prim_th_w`.

    Args:
        columns: RingBuffer column sequences.

    Returns:
        A tuple `(is_lts_row, missing_prim_th)` of equal-length boolean lists.
    """
    if "ts_utc" in columns:
        n = len(columns["ts_utc"])
    elif columns:
        n = min(len(v) for v in columns.values())
    else:
        return [], []
    if n == 0:
        return [], []

    is_lts_row: list[bool] = [False] * n
    flags_seq = columns.get("flags")
    if flags_seq is not None:
        lim_f = min(n, len(flags_seq))
        for k in range(lim_f):
            fv = flags_seq[k]
            if fv is not None and (int(fv) & const.FLAG_LTS_BACKFILL) != 0:
                is_lts_row[k] = True

    missing_prim_th = _detect_missing_prim_th_rows(columns, n, is_lts_row)
    return is_lts_row, missing_prim_th


def compute_train_holdout_split(
    columns: Mapping[str, Sequence[float | int]],
    *,
    is_lts_row: Sequence[bool] | None = None,
) -> int:
    """Computes raw-aware chronological `train_end` split index.

    Ensures both the training slice `[0, train_end)` and the out-of-sample
    holdout slice `[train_end, n_total)` contain genuine non-LTS Recorder rows
    whenever `>= 1` day of non-LTS telemetry (within `>= 4` total days) is
    available.

    Args:
        columns: Full RingBuffer column sequences.
        is_lts_row: Optional precomputed boolean mask of LTS rows matching
            `len(columns["ts_utc"])`.

    Returns:
        Exclusive end index `train_end` for the training slice.
    """
    ts_seq = columns.get("ts_utc", ())
    n_total = len(ts_seq)
    if n_total == 0:
        return 0

    if is_lts_row is not None and len(is_lts_row) == n_total:
        is_lts = is_lts_row
    else:
        is_lts = detect_lts_and_missing_prim_rows(columns)[0]

    n_raw = 0
    first_raw_idx = n_total
    for i, lts_flag in enumerate(is_lts):
        if not lts_flag:
            if first_raw_idx == n_total:
                first_raw_idx = i
            n_raw += 1

    # Case A: >= 28 days of raw Recorder data -> standard 14-day holdout.
    if n_raw >= 28 * const.STEPS_PER_DAY:
        return n_total - EVAL_14D_STEPS

    # Case B: 4..28 days of raw data -> 65/35 split on the non-LTS tail.
    if n_raw >= 4 * const.STEPS_PER_DAY:
        holdout_raw = max(2 * const.STEPS_PER_DAY, round(0.35 * n_raw))
        holdout_cap = min(
            EVAL_14D_STEPS,
            max(const.STEPS_PER_DAY, n_raw - 2 * const.STEPS_PER_DAY),
        )
        holdout_raw = min(holdout_raw, holdout_cap)
        return max(first_raw_idx + 1, n_total - holdout_raw)

    # Case C1: 1..4 days of raw data (with >= 4d total) -> 65/35 raw-tail split
    # so non-LTS rows are never buried 100% inside holdout.
    min_holdout = HORIZON_6H_STEPS + 24
    if n_raw >= const.STEPS_PER_DAY and n_total >= 4 * const.STEPS_PER_DAY:
        holdout_raw = max(min_holdout, round(0.35 * n_raw))
        holdout_cap = max(min_holdout, n_raw - min_holdout)
        holdout_raw = min(holdout_raw, holdout_cap)
        return max(first_raw_idx + 1, n_total - holdout_raw)

    # Case C2: < 1 day of raw data -> total-length fallback.
    if n_total >= 28 * const.STEPS_PER_DAY:
        return n_total - EVAL_14D_STEPS
    if n_total >= 4 * const.STEPS_PER_DAY:
        train_end = max(2 * const.STEPS_PER_DAY, int(0.70 * n_total))
        if n_total - train_end < min_holdout:
            train_end = n_total - min_holdout
        return train_end
    return n_total


def slice_columns(
    columns: Mapping[str, Sequence[float | int]],
    start: int,
    end: int,
) -> dict[str, list[float | int]]:
    """Returns a `[start:end]` list slice across all columns in `columns`."""
    return {key: list(seq[start:end]) for key, seq in columns.items()}


def sanitize_stuck_pir_occupancy(
    pir_occ: Sequence[float],
    ts_utc: Sequence[float | int],
    max_consec_s: float = solar_weather.PIR_STUCK_MAX_S,
) -> list[float]:
    """Zeros out contiguous `pir_occ` runs stuck active for `>= max_consec_s`.

    Protects historical RingBuffer slices and night-cooling window selection
    from occupancy sensors that remain permanently `"on"` for 20+ hours while
    preserving normal daytime occupancy or heating schedules.

    Args:
        pir_occ: Raw occupancy fraction sequence `[0..1]`.
        ts_utc: Corresponding Unix UTC timestamps [s].
        max_consec_s: Continuous active duration threshold [s] above which a
            run is classified as a stuck sensor.

    Returns:
        Sanitized occupancy fraction list of identical length.
    """
    n = len(pir_occ)
    out = [float(v) for v in pir_occ]
    if n == 0 or max_consec_s <= 0.0:
        return out

    threshold = solar_weather.PIR_OCC_THRESHOLD
    default_dt = float(const.DT_STEP_S)
    idx = 0
    while idx < n:
        if out[idx] <= threshold:
            idx += 1
            continue
        start = idx
        run_s = default_dt
        idx += 1
        while idx < n and out[idx] > threshold:
            if idx < len(ts_utc) and (idx - 1) < len(ts_utc):
                diff = float(int(ts_utc[idx]) - int(ts_utc[idx - 1]))
                if diff <= 0.0:
                    run_s += default_dt
                elif diff > 86400.0:
                    run_s += 86400.0
                else:
                    run_s += max(1.0, diff)
            else:
                run_s += default_dt
            idx += 1
        if run_s >= max_consec_s:
            for j in range(start, idx):
                out[j] = 0.0
    return out


def _prep_opt_temp_col(
    columns: Mapping[str, Sequence[float | int]],
    n: int,
    key: str,
    min_valid: float = -100.0,
) -> list[float | None]:
    """Extracts an optional `n`-element temperature list (`None` if missing/NaN)."""
    seq = columns.get(key)
    if seq is None:
        return [None] * n
    out: list[float | None] = [None] * n
    for i in range(min(n, len(seq))):
        out[i] = primitives.opt_float(seq[i], min_valid=min_valid)
    return out


def _prep_float_col(
    columns: Mapping[str, Sequence[float | int]],
    n: int,
    key: str,
    default: float,
    alt_key: str | None = None,
) -> list[float]:
    """Extracts a clean `n`-element float list from `columns[key]`."""
    seq = columns.get(key)
    if seq is None and alt_key is not None:
        seq = columns.get(alt_key)
    if seq is None:
        return [default] * n
    out = [default] * n
    for i in range(min(n, len(seq))):
        v = seq[i]
        if primitives.is_finite_float(v):
            out[i] = float(v)
    return out


def _prep_float_col_fallback(
    columns: Mapping[str, Sequence[float | int]],
    n: int,
    key: str,
    fb_arr: Sequence[float],
    offset: float = 0.0,
    alt_key: str | None = None,
) -> list[float]:
    """Extracts a clean float list falling back elementwise to `fb_arr + offset`."""
    seq = columns.get(key)
    if seq is None and alt_key is not None:
        seq = columns.get(alt_key)
    if seq is None:
        return list(fb_arr) if offset == 0.0 else [v + offset for v in fb_arr]
    m_len = len(seq)
    out = [0.0] * n
    for i in range(n):
        if i < m_len and primitives.is_finite_float(seq[i]):
            out[i] = float(seq[i])
        else:
            out[i] = fb_arr[i] + offset
    return out


def _resolve_flows_and_khx(
    flow_rates_l_min: Mapping[str, float] | None,
    k_hx_by_group: Mapping[str, float] | None,
) -> tuple[dict[str, float], dict[str, float], tuple[float, ...]]:
    """Resolves complete per-group flow rates and `K_hx` maps plus canonical key."""
    flows = dict(const.DEFAULT_FLOW_RATES_L_MIN)
    if flow_rates_l_min is not None:
        flows.update({k: float(v) for k, v in flow_rates_l_min.items()})

    k_hx_map = dict(priors.DAY1_K_HX_BY_GROUP_W_K)
    if k_hx_by_group is not None:
        for group_name, val in k_hx_by_group.items():
            k_hx_map[group_name] = float(val)
    khx_tuple = tuple(float(k_hx_map[g]) for g in const.ALL_HYDRAULIC_GROUPS)
    return flows, k_hx_map, khx_tuple


@dataclasses.dataclass(frozen=True, slots=True)
class _HydraulicsBaseSeries:
    """Column series shared between full preprocessing and `K_hx` recomputation."""

    n_rows: int
    ts_utc: Sequence[int]
    flags: Sequence[int]
    dt_s: Sequence[float]
    t_air_wk_c: Sequence[float]
    t_air_kt_c: Sequence[float]
    u_pump_sec: Sequence[float]
    u_eff_wk: Sequence[float]
    u_eff_kt: Sequence[float]
    p_prim_th_w: Sequence[float]
    f_comp_hz: Sequence[float]
    fallback_buf_top_c: Sequence[float] | None = None
    fallback_buf_top_offset_c: float = 0.0


@dataclasses.dataclass(slots=True)
class _HydraulicsPassResult:
    """Outputs of the shared waterside hydraulic & optional interfloor pass."""

    t_buf_top_c: list[float]
    t_buf_bot_cal_c: list[float]
    t_sup_sec_c: list[float]
    q_fh_wk_hyd_w: list[float]
    q_fh_kt_hyd_w: list[float]
    q_sec_tot_w: list[float]
    f_flow_wk: list[float]
    f_flow_kt: list[float]
    gamma_cal: list[float]
    q_int_wk_w: list[float]
    final_gamma_cal: float
    final_t_floor_proxy_c: dict[str, float]
    final_proxy_initialized: frozenset[str]
    t_up_wk_c: list[float] = dataclasses.field(default_factory=list)
    t_down_kt_c: list[float] = dataclasses.field(default_factory=list)


def _run_hydraulics_pass(
    columns: Mapping[str, Sequence[float | int]],
    base: _HydraulicsBaseSeries,
    flows: Mapping[str, float],
    k_hx_map: Mapping[str, float],
    buffer_offsets: contracts.BufferSensorOffsets,
    *,
    compute_interfloor: bool = False,
) -> _HydraulicsPassResult:
    """Runs the step-aligned hydraulic pass (and optional interfloor boundaries)."""
    n = base.n_rows
    hyd = hydraulics.HydraulicModel(
        flow_rates_l_min=flows,
        k_hx_by_group_w_k=k_hx_map,
        buffer_offsets=buffer_offsets,
    )

    t_slaap_col = _prep_opt_temp_col(columns, n, "t_air_slaapkamer_c")
    t_bad_col = _prep_opt_temp_col(columns, n, "t_air_badkamer_c")
    t_werk1e_col = _prep_opt_temp_col(columns, n, "t_air_werkkamer_1e_c")
    t_mid1e_col = _prep_opt_temp_col(columns, n, "t_air_kamer_1e_midden_c")
    t_zuid1e_col = _prep_opt_temp_col(columns, n, "t_air_kamer_1e_zuid_c")
    t_badbov_col = _prep_opt_temp_col(columns, n, "t_air_badkamer_boven_c")
    t_logeer_col = _prep_opt_temp_col(columns, n, "t_air_logeerkamer_c")

    u_slaap_col = _prep_float_col(columns, n, "u_eff_slaapkamer", 0.0)
    u_bad_col = _prep_float_col(columns, n, "u_eff_badkamer", 0.0)
    u_werk1e_col = _prep_float_col(columns, n, "u_eff_werkkamer_1e", 0.0)
    u_mid1e_col = _prep_float_col(columns, n, "u_eff_kamer_1e_midden", 0.0)
    u_zuid1e_col = _prep_float_col(columns, n, "u_eff_kamer_1e_zuid", 0.0)
    u_badbov_col = _prep_float_col(columns, n, "u_eff_badkamer_boven", 0.0)
    u_logeer_col = _prep_float_col(columns, n, "u_eff_logeerkamer", 0.0)
    v_prim_raw = _prep_float_col(columns, n, "v_prim_l_min", 0.0)

    if (
        base.fallback_buf_top_c is not None
        and "t_buf_top_end_c" not in columns
        and "t_buf_top_c" not in columns
    ):
        t_top_e_col = [
            v - base.fallback_buf_top_offset_c for v in base.fallback_buf_top_c
        ]
    else:
        t_top_e_col = _prep_float_col(
            columns, n, "t_buf_top_end_c", 22.0, "t_buf_top_c"
        )
    t_top_s_col = _prep_float_col_fallback(columns, n, "t_buf_top_start_c", t_top_e_col)
    t_bot_e_col = _prep_float_col_fallback(
        columns, n, "t_buf_bot_end_c", t_top_e_col, -1.0, "t_buf_bot_c"
    )
    t_bot_s_col = _prep_float_col_fallback(columns, n, "t_buf_bot_start_c", t_bot_e_col)
    buf_top_off = buffer_offsets.buf_top_offset_c
    buf_bot_off = buffer_offsets.buf_bot_offset_c
    t_buf_top_c = [v + buf_top_off for v in t_top_e_col]
    t_buf_bot_cal_c = [v + buf_bot_off for v in t_bot_e_col]
    bg_sup_seq = columns.get("t_bg_sup_c")
    bg_ret_seq = columns.get("t_bg_ret_c")

    t_sup_sec_c: list[float] = [20.0] * n
    q_fh_wk_hyd_w: list[float] = [0.0] * n
    q_fh_kt_hyd_w: list[float] = [0.0] * n
    q_sec_tot_w: list[float] = [0.0] * n
    f_flow_wk: list[float] = [0.0] * n
    f_flow_kt: list[float] = [0.0] * n
    gamma_cal: list[float] = [1.0] * n
    q_int_wk_w: list[float] = [building.BASELOAD_WK_W] * n
    t_up_wk_c: list[float] = [18.0] * n if compute_interfloor else []
    t_down_kt_c: list[float] = [18.0] * n if compute_interfloor else []
    interfloor_cache: dict[str, tuple[float, int]] = {}

    t_air_wk_c = base.t_air_wk_c
    t_air_kt_c = base.t_air_kt_c
    t_floor_wk_running = (t_air_wk_c[0] if n > 0 else 19.5) + 0.8
    t_floor_kt_running = (t_air_kt_c[0] if n > 0 else 19.0) + 0.5
    c_wk_j = 3600.0 * priors.DAY1_PRIORS_WK.c_floor_wh_k
    h_fh_wk = 1000.0 / priors.DAY1_PRIORS_WK.r_fh_k_kw
    c_kt_j = 3600.0 * priors.DAY1_PRIORS_KT.c_floor_wh_k
    h_fh_kt = 1000.0 / priors.DAY1_PRIORS_KT.r_fh_k_kw
    baseload_wk = building.BASELOAD_WK_W

    room_temps: dict[str, float | None] = {
        "wk": 19.5,
        "gang": 18.7,
        "slaapkamer": None,
        "badkamer": None,
        "werkkamer_1e": None,
        "kamer_1e_midden": None,
        "kamer_1e_zuid": None,
        "kantoor": 19.0,
        "badkamer_boven": None,
        "logeerkamer": None,
    }
    u_valves: dict[str, float] = {g: 0.0 for g in const.ALL_HYDRAULIC_GROUPS}

    for k in range(n):
        fl_k = base.flags[k]
        t_wk = t_air_wk_c[k]
        t_kt = t_air_kt_c[k]
        room_temps["wk"] = t_wk
        room_temps["gang"] = t_wk - 0.8
        room_temps["slaapkamer"] = t_slaap_col[k]
        room_temps["badkamer"] = t_bad_col[k]
        room_temps["werkkamer_1e"] = t_werk1e_col[k]
        room_temps["kamer_1e_midden"] = t_mid1e_col[k]
        room_temps["kamer_1e_zuid"] = t_zuid1e_col[k]
        room_temps["kantoor"] = t_kt
        room_temps["badkamer_boven"] = t_badbov_col[k]
        room_temps["logeerkamer"] = t_logeer_col[k]

        u_bg = base.u_eff_wk[k]
        u_valves["wk"] = u_bg
        u_valves["gang"] = u_bg
        u_valves["slaapkamer"] = min(1.0, max(0.0, u_slaap_col[k]))
        u_valves["badkamer"] = min(1.0, max(0.0, u_bad_col[k]))
        u_valves["werkkamer_1e"] = min(1.0, max(0.0, u_werk1e_col[k]))
        u_valves["kamer_1e_midden"] = min(1.0, max(0.0, u_mid1e_col[k]))
        u_valves["kamer_1e_zuid"] = min(1.0, max(0.0, u_zuid1e_col[k]))
        u_valves["kantoor"] = base.u_eff_kt[k]
        u_valves["badkamer_boven"] = min(1.0, max(0.0, u_badbov_col[k]))
        u_valves["logeerkamer"] = min(1.0, max(0.0, u_logeer_col[k]))

        t_bg_sup = (
            primitives.opt_float(bg_sup_seq[k], 5.0)
            if bg_sup_seq is not None and k < len(bg_sup_seq)
            else None
        )
        t_bg_ret = (
            primitives.opt_float(bg_ret_seq[k], 5.0)
            if bg_ret_seq is not None and k < len(bg_ret_seq)
            else None
        )
        dt_k = base.dt_s[k]
        hyd_res = hyd.step(
            hydraulics.HydraulicStepInput(
                dt_s=dt_k,
                u_pump_sec=base.u_pump_sec[k],
                u_valves=u_valves,
                threeway_room=(fl_k & const.FLAG_DHW_TANK) == 0,
                wp_defrost=bool(fl_k & const.FLAG_DEFROST_WP),
                v_prim_l_min=max(0.0, v_prim_raw[k]),
                p_prim_th_w=base.p_prim_th_w[k],
                f_comp_hz=base.f_comp_hz[k],
                t_buf_top_start_c=t_top_s_col[k],
                t_buf_top_end_c=t_top_e_col[k],
                t_buf_bot_start_c=t_bot_s_col[k],
                t_buf_bot_end_c=t_bot_e_col[k],
                t_floor_wk_c=t_floor_wk_running,
                t_floor_kt_c=t_floor_kt_running,
                room_temps_c=room_temps,
                t_bg_sup_c=t_bg_sup,
                t_bg_ret_c=t_bg_ret,
                bg_ret_offset_c=0.0,
            )
        )
        t_sup_sec_c[k] = hyd_res.t_sup_sec_c
        gamma_cal[k] = hyd_res.gamma_cal
        q_wk = hyd_res.q_fh_wk_w
        q_kt = hyd_res.q_fh_kt_w
        q_fh_wk_hyd_w[k] = q_wk
        q_fh_kt_hyd_w[k] = q_kt
        q_sec_tot_w[k] = sum(hyd_res.q_fh_by_group_w.values())
        f_flow_wk[k] = hyd_res.f_flow_wk
        f_flow_kt[k] = hyd_res.f_flow_kt

        t_floor_wk_running = _advance_slab_temp_zoh(
            t_floor_wk_running, t_wk, q_wk, h_fh_wk, c_wk_j, dt_k
        )
        t_floor_kt_running = _advance_slab_temp_zoh(
            t_floor_kt_running, t_kt, q_kt, h_fh_kt, c_kt_j, dt_k
        )
        leak_w = hyd_res.q_leak_1e_to_wk_w
        q_int_wk_w[k] = baseload_wk + (leak_w if leak_w > 0.0 else 0.0)
        if compute_interfloor:
            t_up_w, t_dn_k = solar_weather.compute_interfloor_boundaries(
                room_temps_c=room_temps,
                last_valid_cache=interfloor_cache,
                ts_utc=base.ts_utc[k],
            )
            t_up_wk_c[k] = t_up_w
            t_down_kt_c[k] = t_dn_k

    return _HydraulicsPassResult(
        t_buf_top_c=t_buf_top_c,
        t_buf_bot_cal_c=t_buf_bot_cal_c,
        t_sup_sec_c=t_sup_sec_c,
        q_fh_wk_hyd_w=q_fh_wk_hyd_w,
        q_fh_kt_hyd_w=q_fh_kt_hyd_w,
        q_sec_tot_w=q_sec_tot_w,
        f_flow_wk=f_flow_wk,
        f_flow_kt=f_flow_kt,
        gamma_cal=gamma_cal,
        q_int_wk_w=q_int_wk_w,
        final_gamma_cal=hyd.gamma_cal,
        final_t_floor_proxy_c=dict(hyd.t_floor_proxy_c),
        final_proxy_initialized=hyd.proxy_initialized,
        t_up_wk_c=t_up_wk_c,
        t_down_kt_c=t_down_kt_c,
    )


@dataclasses.dataclass(slots=True)
class _WeatherSolarSeries:
    """Precomputed time, flag, outdoor weather, and solar irradiance columns."""

    ts_utc: list[int]
    flags: list[int]
    dt_s: list[float]
    t_out_c: list[float]
    v_wind_ms: list[float]
    i_sol_wk_wm2: list[float]
    i_sol_kt_wm2: list[float]
    tau_screen_wk: list[float]
    pv_fallback: list[bool]


def _extract_weather_and_solar_series(
    columns: Mapping[str, Sequence[float | int]],
    ts_seq: Sequence[float | int],
    lat_deg: float,
    lon_deg: float,
    pv: contracts.PvGeometry,
) -> _WeatherSolarSeries:
    """Builds step-aligned timestamps, dt_s, outdoor temp, wind, and solar arrays."""
    n = len(ts_seq)
    ts_utc = [0] * n
    flags = [0] * n
    dt_s = [float(const.DT_STEP_S)] * n
    t_out_c = [0.0] * n
    v_wind_ms = [3.0] * n
    i_sol_wk_wm2 = [0.0] * n
    i_sol_kt_wm2 = [0.0] * n
    tau_screen_wk = [1.0] * n
    pv_fallback = [False] * n

    site_geometry = contracts.SiteGeometry(
        latitude_deg=lat_deg,
        longitude_deg=lon_deg,
        pv_geometry=pv,
    )
    flags_seq = columns.get("flags")
    t_dak_seq = columns.get("t_out_dak_c")
    t_wea_seq = columns.get("t_out_weather_c")
    t_hm_seq = columns.get("t_out_hm_c")
    t_out_direct_seq = columns.get("t_out_c")
    pv_seq = columns.get("p_pv_w")
    has_preproj_sol = (
        "i_sol_wk_wm2" in columns and "i_sol_kt_wm2" in columns and pv_seq is None
    )

    v_wind_raw = _prep_float_col(columns, n, "v_wind_ms", 3.0)
    pv_fc_raw = _prep_float_col(columns, n, "p_pv_forecast_w", 0.0)
    epex_raw = _prep_float_col(columns, n, "epex_eur_kwh", 0.20)
    scr_s_raw = _prep_float_col(columns, n, "screen_small_pos", 100.0)
    scr_l_raw = _prep_float_col(columns, n, "screen_large_pos", 100.0)
    i_wk_in = (
        _prep_float_col(columns, n, "i_sol_wk_wm2", 0.0) if has_preproj_sol else []
    )
    i_kt_in = (
        _prep_float_col(columns, n, "i_sol_kt_wm2", 0.0) if has_preproj_sol else []
    )
    tau_scr_in = (
        _prep_float_col(columns, n, "tau_screen_wk", 1.0) if has_preproj_sol else []
    )
    default_flags = const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG
    hm_ema_c: float | None = None

    for k in range(n):
        ts_k = int(ts_seq[k])
        ts_utc[k] = ts_k
        fl_k = (
            int(flags_seq[k])
            if flags_seq is not None and k < len(flags_seq)
            else default_flags
        )
        if k > 0:
            diff = float(ts_k - ts_utc[k - 1])
            if diff <= 0.0:
                dt_s[k] = float(const.DT_STEP_S)
                fl_k |= const.FLAG_GAP_BRIDGED
            elif diff > 86400.0:
                dt_s[k] = float(const.MAX_RESTART_BRIDGE_GAP_S + 1.0)
            else:
                dt_s[k] = max(1.0, diff)
        flags[k] = fl_k

        t_dak = (
            primitives.opt_float(t_dak_seq[k])
            if t_dak_seq is not None and k < len(t_dak_seq)
            else None
        )
        t_wea = (
            primitives.opt_float(t_wea_seq[k])
            if t_wea_seq is not None and k < len(t_wea_seq)
            else None
        )
        t_hm = (
            primitives.opt_float(t_hm_seq[k])
            if t_hm_seq is not None and k < len(t_hm_seq)
            else None
        )
        if (
            t_dak is None
            and t_wea is None
            and t_hm is None
            and t_out_direct_seq is not None
            and k < len(t_out_direct_seq)
        ):
            t_dak = primitives.opt_float(t_out_direct_seq[k])
        hm_ema_c = primitives.update_hm_ema(hm_ema_c, t_hm)
        t_out_c[k] = solar_weather.select_outdoor_temp(
            ts_utc=ts_k,
            t_dak_c=t_dak,
            t_weather_c=t_wea,
            t_hm_ema_c=hm_ema_c,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
        )
        v_wind_ms[k] = max(0.0, v_wind_raw[k])

        pv_fb_flag = bool(fl_k & const.FLAG_PV_FALLBACK)
        if has_preproj_sol:
            i_wk, i_kt, tau_scr, pv_fb = (
                i_wk_in[k],
                i_kt_in[k],
                tau_scr_in[k],
                pv_fb_flag,
            )
        else:
            raw_pv = pv_seq[k] if pv_seq is not None and k < len(pv_seq) else 0.0
            p_pv_k = math.nan if raw_pv is None else float(raw_pv)
            i_wk, i_kt, tau_scr, pv_fb = solar_weather.project_solar_irradiance(
                ts_utc=ts_k,
                p_pv_w=p_pv_k,
                p_pv_forecast_w=pv_fc_raw[k],
                epex_eur_kwh=epex_raw[k],
                screen_small_pos=scr_s_raw[k],
                screen_large_pos=scr_l_raw[k],
                pv_stale=pv_fb_flag,
                site_geometry=site_geometry,
            )
        i_sol_wk_wm2[k] = max(0.0, i_wk)
        i_sol_kt_wm2[k] = max(0.0, i_kt)
        tau_screen_wk[k] = tau_scr
        pv_fb_k = pv_fb or pv_fb_flag
        pv_fallback[k] = pv_fb_k
        if pv_fb_k:
            flags[k] |= const.FLAG_PV_FALLBACK

    return _WeatherSolarSeries(
        ts_utc=ts_utc,
        flags=flags,
        dt_s=dt_s,
        t_out_c=t_out_c,
        v_wind_ms=v_wind_ms,
        i_sol_wk_wm2=i_sol_wk_wm2,
        i_sol_kt_wm2=i_sol_kt_wm2,
        tau_screen_wk=tau_screen_wk,
        pv_fallback=pv_fallback,
    )


@dataclasses.dataclass(slots=True)
class _OfficeAndCoolingSeries:
    """Precomputed office internal/AC loads, surface temp, and cooling mask."""

    q_int_kt_w: list[float]
    q_ac_base_kt_w: list[float]
    p_el_ac_kt_w: list[float]
    ac_mode_code: list[float]
    p_desk_kt_w: list[float]
    pir_occ_kt: list[float]
    t_surf_meas_wk_c: list[float | None]
    cooling_or_tail: list[bool]


def _extract_office_and_cooling_series(
    columns: Mapping[str, Sequence[float | int]],
    ws: _WeatherSolarSeries,
    eta_ref: float,
) -> _OfficeAndCoolingSeries:
    """Computes attic-office internal/AC loads, PVC surface temp, and cooling mask."""
    n = len(ws.ts_utc)
    ts_seq = columns.get("ts_utc", ())
    p_ac_raw = _prep_float_col(columns, n, "p_el_ac_kt_w", 0.0)
    ac_mode_code = _prep_float_col(columns, n, "ac_mode_code", 0.0)
    pir_occ_kt = sanitize_stuck_pir_occupancy(
        _prep_float_col(columns, n, "pir_occ_kt", 0.0), ts_seq
    )
    p_grow_raw = _prep_float_col(columns, n, "p_growlights_kt_w", 0.0)
    desk_seq = columns.get("p_desk_kt_w")
    surf_seq = columns.get("t_floor_surf_meas_wk_c")

    q_int_kt_w = [0.0] * n
    q_ac_base_kt_w = [0.0] * n
    p_el_ac_kt_w = [0.0] * n
    p_desk_kt_w = [0.0] * n
    t_surf_meas_wk_c: list[float | None] = [None] * n
    cooling_raw = [False] * n
    desk_state: dict[str, Any] = {}
    ac_cool_modes = (int(const.AC_MODE_COOL), int(const.AC_MODE_DRY))
    cool_flags_mask = const.FLAG_FLOOR_COOL | const.FLAG_AC_COOL_KT | const.FLAG_SUMMER

    for k in range(n):
        fl_k = ws.flags[k]
        p_ac = max(0.0, p_ac_raw[k])
        ac_mode = ac_mode_code[k]
        p_desk_opt = (
            primitives.opt_float(desk_seq[k], min_valid=0.0)
            if desk_seq is not None and k < len(desk_seq)
            else None
        )
        p_el_ac_kt_w[k] = p_ac
        p_desk_kt_w[k] = p_desk_opt if p_desk_opt is not None else 0.0
        q_int_k, q_ac_k = solar_weather.compute_internal_and_ac_loads_kt(
            p_desk_w=p_desk_opt,
            pir_occ=pir_occ_kt[k],
            p_growlights_w=max(0.0, p_grow_raw[k]),
            p_el_ac_w=p_ac,
            ac_mode_code=ac_mode,
            ac_defrost=bool(fl_k & const.FLAG_DEFROST_AC),
            t_out_c=ws.t_out_c[k],
            eta_ac=eta_ref,
            desk_state=desk_state,
            dt_s=ws.dt_s[k],
        )
        q_int_kt_w[k] = q_int_k
        q_ac_base_kt_w[k] = q_ac_k
        if surf_seq is not None and k < len(surf_seq):
            t_surf_meas_wk_c[k] = primitives.opt_float(surf_seq[k], 5.0)
        cooling_raw[k] = bool(fl_k & cool_flags_mask) or (
            round(ac_mode) in ac_cool_modes
        )

    cooling_or_tail = [False] * n
    countdown = 0
    for k in range(n):
        if cooling_raw[k]:
            countdown = COOLING_TAIL_STEPS + 1
        if countdown > 0:
            cooling_or_tail[k] = True
            countdown -= 1

    return _OfficeAndCoolingSeries(
        q_int_kt_w=q_int_kt_w,
        q_ac_base_kt_w=q_ac_base_kt_w,
        p_el_ac_kt_w=p_el_ac_kt_w,
        ac_mode_code=ac_mode_code,
        p_desk_kt_w=p_desk_kt_w,
        pir_occ_kt=pir_occ_kt,
        t_surf_meas_wk_c=t_surf_meas_wk_c,
        cooling_or_tail=cooling_or_tail,
    )


def preprocess_history_columns(
    columns: Mapping[str, Sequence[float | int]],
    flow_rates_l_min: Mapping[str, float] | None = None,
    k_hx_by_group: Mapping[str, float] | None = None,
    eta_ac_ref: float | None = None,
    lat_deg: float = building.LATITUDE_DEG,
    lon_deg: float = building.LONGITUDE_DEG,
    buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    *,
    pv_geometry: contracts.PvGeometry | None = None,
) -> PreprocessedHistory:
    """Preprocesses raw RingBuffer columns into step-aligned physical series.

    Uses `HydraulicModel.step()`'s midpoint buffer supply temperature
    (`hyd_res.t_sup_sec_c`) directly so `t_sup_sec_c` matches the exact
    waterside energy balance across all hydraulic regimes.
    """
    ts_seq = columns.get("ts_utc", ())
    n = len(ts_seq)
    flows, k_hx_map, khx_tuple = _resolve_flows_and_khx(flow_rates_l_min, k_hx_by_group)
    eta_ref = priors.DAY1_PRIORS_KT.eta_ac if eta_ac_ref is None else eta_ac_ref
    pv = (
        pv_geometry
        if pv_geometry is not None
        else contracts.PvGeometry(
            building.PV_PEAK_KWP, building.PV_TILT_DEG, building.PV_AZIMUTH_DEG
        )
    )

    ws = _extract_weather_and_solar_series(columns, ts_seq, lat_deg, lon_deg, pv)
    t_air_wk_c = _prep_float_col(columns, n, "t_air_wk_c", 19.5)
    t_air_kt_c = _prep_float_col(columns, n, "t_air_kantoor_c", 19.0, "t_air_kt_c")
    u_eff_wk = [
        min(1.0, max(0.0, v))
        for v in _prep_float_col(columns, n, "u_eff_bg", 0.0, "u_eff_wk")
    ]
    u_eff_kt = [
        min(1.0, max(0.0, v))
        for v in _prep_float_col(columns, n, "u_eff_kantoor", 0.0, "u_eff_kt")
    ]
    u_pump_sec = [
        min(1.0, max(0.0, v)) for v in _prep_float_col(columns, n, "u_pump_sec", 0.0)
    ]
    p_prim_th_w = _prep_float_col(columns, n, "p_prim_th_w", 0.0)
    f_comp_hz = [max(0.0, v) for v in _prep_float_col(columns, n, "f_comp_hz", 0.0)]
    p_wp_raw_el_w = [
        max(0.0, v) for v in _prep_float_col(columns, n, "p_wp_raw_el_w", 0.0)
    ]
    d_est_col_wk_w = _prep_float_col(columns, n, "d_est_wk_w", 0.0)
    d_est_col_kt_w = _prep_float_col(columns, n, "d_est_kt_w", 0.0)

    hyd_pass = _run_hydraulics_pass(
        columns,
        _HydraulicsBaseSeries(
            n_rows=n,
            ts_utc=ws.ts_utc,
            flags=ws.flags,
            dt_s=ws.dt_s,
            t_air_wk_c=t_air_wk_c,
            t_air_kt_c=t_air_kt_c,
            u_pump_sec=u_pump_sec,
            u_eff_wk=u_eff_wk,
            u_eff_kt=u_eff_kt,
            p_prim_th_w=p_prim_th_w,
            f_comp_hz=f_comp_hz,
        ),
        flows,
        k_hx_map,
        buffer_offsets,
        compute_interfloor=True,
    )
    office = _extract_office_and_cooling_series(columns, ws, eta_ref)
    is_lts_row, missing_prim_th = detect_lts_and_missing_prim_rows(columns)

    return PreprocessedHistory(
        n_rows=n,
        ts_utc=ws.ts_utc,
        flags=ws.flags,
        dt_s=ws.dt_s,
        t_out_c=ws.t_out_c,
        v_wind_ms=ws.v_wind_ms,
        i_sol_wk_wm2=ws.i_sol_wk_wm2,
        i_sol_kt_wm2=ws.i_sol_kt_wm2,
        tau_screen_wk=ws.tau_screen_wk,
        pv_fallback=ws.pv_fallback,
        t_up_wk_c=hyd_pass.t_up_wk_c,
        t_down_wk_c=[building.T_GROUND_MEAN_C] * n,
        t_down_kt_c=hyd_pass.t_down_kt_c,
        q_int_wk_w=hyd_pass.q_int_wk_w,
        q_int_kt_w=office.q_int_kt_w,
        q_ac_base_kt_w=office.q_ac_base_kt_w,
        p_el_ac_kt_w=office.p_el_ac_kt_w,
        ac_mode_code=office.ac_mode_code,
        p_desk_kt_w=office.p_desk_kt_w,
        pir_occ_kt=office.pir_occ_kt,
        u_pump_sec=u_pump_sec,
        u_eff_wk=u_eff_wk,
        u_eff_kt=u_eff_kt,
        t_buf_top_c=hyd_pass.t_buf_top_c,
        t_buf_bot_cal_c=hyd_pass.t_buf_bot_cal_c,
        t_sup_sec_c=hyd_pass.t_sup_sec_c,
        f_comp_hz=f_comp_hz,
        p_prim_th_w=p_prim_th_w,
        q_fh_wk_hyd_w=hyd_pass.q_fh_wk_hyd_w,
        q_fh_kt_hyd_w=hyd_pass.q_fh_kt_hyd_w,
        q_sec_tot_w=hyd_pass.q_sec_tot_w,
        f_flow_wk=hyd_pass.f_flow_wk,
        f_flow_kt=hyd_pass.f_flow_kt,
        t_air_wk_c=t_air_wk_c,
        t_air_kt_c=t_air_kt_c,
        t_surf_meas_wk_c=office.t_surf_meas_wk_c,
        d_est_col_wk_w=d_est_col_wk_w,
        d_est_col_kt_w=d_est_col_kt_w,
        cooling_or_tail=office.cooling_or_tail,
        hyd_k_hx_wk=float(k_hx_map["wk"]),
        hyd_k_hx_kt=float(k_hx_map["kantoor"]),
        p_wp_raw_el_w=p_wp_raw_el_w,
        is_lts_row=is_lts_row,
        missing_prim_th=missing_prim_th,
        gamma_cal=hyd_pass.gamma_cal,
        buf_top_offset_c=buffer_offsets.buf_top_offset_c,
        buf_bot_offset_c=buffer_offsets.buf_bot_offset_c,
        final_gamma_cal=hyd_pass.final_gamma_cal,
        final_t_floor_proxy_c=hyd_pass.final_t_floor_proxy_c,
        final_proxy_initialized=hyd_pass.final_proxy_initialized,
        hyd_k_hx_by_group=khx_tuple,
    )


def recompute_history_for_khx(
    base_hist: PreprocessedHistory,
    columns: Mapping[str, Sequence[float | int]],
    flow_rates_l_min: Mapping[str, float] | None = None,
    k_hx_by_group: Mapping[str, float] | None = None,
    buffer_offsets: contracts.BufferSensorOffsets | None = None,
) -> PreprocessedHistory:
    """Recomputes only hydraulic fields on `base_hist` for updated `k_hx`/offsets."""
    flows, k_hx_map, khx_tuple = _resolve_flows_and_khx(flow_rates_l_min, k_hx_by_group)
    eff_offsets = (
        buffer_offsets
        if buffer_offsets is not None
        else contracts.BufferSensorOffsets(
            buf_top_offset_c=base_hist.buf_top_offset_c,
            buf_bot_offset_c=base_hist.buf_bot_offset_c,
        )
    )
    khx_matches = (
        all(
            abs(a - b) <= 1e-9
            for a, b in zip(base_hist.hyd_k_hx_by_group, khx_tuple, strict=True)
        )
        if len(base_hist.hyd_k_hx_by_group) == len(khx_tuple)
        else (
            abs(base_hist.hyd_k_hx_wk - float(k_hx_map["wk"])) <= 1e-9
            and abs(base_hist.hyd_k_hx_kt - float(k_hx_map["kantoor"])) <= 1e-9
        )
    )
    if (
        khx_matches
        and abs(base_hist.buf_top_offset_c - eff_offsets.buf_top_offset_c) <= 1e-9
        and abs(base_hist.buf_bot_offset_c - eff_offsets.buf_bot_offset_c) <= 1e-9
    ):
        return base_hist

    hyd_pass = _run_hydraulics_pass(
        columns,
        _HydraulicsBaseSeries(
            n_rows=base_hist.n_rows,
            ts_utc=base_hist.ts_utc,
            flags=base_hist.flags,
            dt_s=base_hist.dt_s,
            t_air_wk_c=base_hist.t_air_wk_c,
            t_air_kt_c=base_hist.t_air_kt_c,
            u_pump_sec=base_hist.u_pump_sec,
            u_eff_wk=base_hist.u_eff_wk,
            u_eff_kt=base_hist.u_eff_kt,
            p_prim_th_w=base_hist.p_prim_th_w,
            f_comp_hz=base_hist.f_comp_hz,
            fallback_buf_top_c=base_hist.t_buf_top_c,
            fallback_buf_top_offset_c=base_hist.buf_top_offset_c,
        ),
        flows,
        k_hx_map,
        eff_offsets,
        compute_interfloor=False,
    )

    cloned_tape_wk = (
        dataclasses.replace(
            base_hist.tape_wk,
            hyd_k_hx=float(k_hx_map["wk"]),
            t_buf_top=hyd_pass.t_buf_top_c,
            q_fh_hyd=hyd_pass.q_fh_wk_hyd_w,
            q_int=hyd_pass.q_int_wk_w,
            gamma_cal=hyd_pass.gamma_cal,
        )
        if base_hist.tape_wk is not None
        else None
    )
    cloned_tape_kt = (
        dataclasses.replace(
            base_hist.tape_kt,
            hyd_k_hx=float(k_hx_map["kantoor"]),
            t_buf_top=hyd_pass.t_buf_top_c,
            q_fh_hyd=hyd_pass.q_fh_kt_hyd_w,
            gamma_cal=hyd_pass.gamma_cal,
        )
        if base_hist.tape_kt is not None
        else None
    )

    return dataclasses.replace(
        base_hist,
        q_int_wk_w=hyd_pass.q_int_wk_w,
        t_buf_top_c=hyd_pass.t_buf_top_c,
        t_buf_bot_cal_c=hyd_pass.t_buf_bot_cal_c,
        t_sup_sec_c=hyd_pass.t_sup_sec_c,
        q_fh_wk_hyd_w=hyd_pass.q_fh_wk_hyd_w,
        q_fh_kt_hyd_w=hyd_pass.q_fh_kt_hyd_w,
        q_sec_tot_w=hyd_pass.q_sec_tot_w,
        f_flow_wk=hyd_pass.f_flow_wk,
        f_flow_kt=hyd_pass.f_flow_kt,
        hyd_k_hx_wk=float(k_hx_map["wk"]),
        hyd_k_hx_kt=float(k_hx_map["kantoor"]),
        hyd_k_hx_by_group=khx_tuple,
        tape_wk=cloned_tape_wk,
        tape_kt=cloned_tape_kt,
        gamma_cal=hyd_pass.gamma_cal,
        buf_top_offset_c=eff_offsets.buf_top_offset_c,
        buf_bot_offset_c=eff_offsets.buf_bot_offset_c,
        final_gamma_cal=hyd_pass.final_gamma_cal,
        final_t_floor_proxy_c=hyd_pass.final_t_floor_proxy_c,
        final_proxy_initialized=hyd_pass.final_proxy_initialized,
    )


class HistoryCache:
    """Caches `PreprocessedHistory` slices across calibration and evaluation.

    Keyed by `(start, end, khx_by_group, buffer_offsets, site_geometry)` and
    automatically reuses already-computed weather/solar/interfloor columns via
    `recompute_history_for_khx` whenever only `K_hx` or `buffer_offsets` vary
    for the same `(start, end)` slice. Split-AC `eta_ac` is applied per
    `ZoneParameters` in `step_q_ac_for_params` and `kalman_tape`, so cached
    histories are invariant to `eta_ac`.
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
            PreprocessedHistory,
        ] = {}
        self._base_by_slice: dict[
            tuple[int, int, contracts.SiteGeometry], PreprocessedHistory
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
            self._is_lts_row = detect_lts_and_missing_prim_rows(self._columns)[0]
        return self._is_lts_row

    def get_slice(self, start: int, end: int) -> Mapping[str, Sequence[float | int]]:
        """Returns cached `[start:end]` column slice (zero-copy when full)."""
        if start == 0 and end == self._n_total:
            return self._columns
        key = (start, end)
        sub = self._slices.get(key)
        if sub is None:
            sub = slice_columns(self._columns, start, end)
            self._slices[key] = sub
        return sub

    def get(
        self,
        start: int,
        end: int,
        *,
        k_hx_by_group: Mapping[str, float] | None = None,
        buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    ) -> PreprocessedHistory:
        """Returns cached or incrementally recomputed `PreprocessedHistory`."""
        _, k_hx_map, khx_tuple = _resolve_flows_and_khx(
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
            hist = recompute_history_for_khx(
                base,
                sub_cols,
                flow_rates_l_min=self._flow_rates_l_min,
                k_hx_by_group=k_hx_map,
                buffer_offsets=buffer_offsets,
            )
        else:
            hist = preprocess_history_columns(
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
        return hist


def build_zone_exog_list(
    hist: PreprocessedHistory,
    zone: contracts.ZoneId,
) -> list[contracts.ExogenousStepInput]:
    """Constructs per-step `ExogenousStepInput` instances for `zone`."""
    n = hist.n_rows
    if zone == "wk":
        return [
            contracts.ExogenousStepInput(
                t_out_c=hist.t_out_c[k],
                v_wind_ms=hist.v_wind_ms[k],
                i_sol_wm2=hist.i_sol_wk_wm2[k],
                t_down_c=hist.t_down_wk_c[k],
                q_int_known_w=hist.q_int_wk_w[k],
                t_up_c=hist.t_up_wk_c[k],
            )
            for k in range(n)
        ]
    return [
        contracts.ExogenousStepInput(
            t_out_c=hist.t_out_c[k],
            v_wind_ms=hist.v_wind_ms[k],
            i_sol_wm2=hist.i_sol_kt_wm2[k],
            t_down_c=hist.t_down_kt_c[k],
            q_int_known_w=hist.q_int_kt_w[k],
            t_up_c=0.0,
        )
        for k in range(n)
    ]


def compute_khx_scaling(k_hx_w_k: float, hyd_k_hx: float) -> tuple[float, float]:
    """Computes `(khx_ratio, khx_scale_act)` relative to hydraulic `hyd_k_hx`."""
    if hyd_k_hx <= 1e-6:
        return 1.0, 1.0
    ratio = k_hx_w_k / hyd_k_hx
    act = ratio if abs(k_hx_w_k - hyd_k_hx) > 1e-6 else 1.0
    return ratio, act


def compute_step_q_fh_w(
    *,
    u_prod: float,
    q_fh_hyd_w: float,
    gamma_cal: float,
    k_hx_w_k: float,
    t_buf_top_c: float,
    t_floor_prev_c: float,
    khx_ratio: float,
    khx_scale_act: float,
    is_harvest: bool,
) -> float:
    """Single SSOT for waterside floor thermal power `Q_fh` [W] for one step."""
    if u_prod <= 0.0:
        return (q_fh_hyd_w * khx_ratio) if q_fh_hyd_w > 0.0 else 0.0
    if is_harvest:
        q_fh_w = (gamma_cal * u_prod) * k_hx_w_k * (t_buf_top_c - t_floor_prev_c)
        return 0.0 if q_fh_w < 0.0 else q_fh_w
    return q_fh_hyd_w * khx_scale_act


def step_q_fh_for_params(
    hist: PreprocessedHistory,
    zone: contracts.ZoneId,
    k: int,
    t_floor_prev_c: float,
    params: contracts.ZoneParameters,
) -> float:
    """Computes step `k` floor power `Q_fh` [W] consistent with `params`."""
    fl_k = hist.flags[k]
    u_pump = hist.u_pump_sec[k]
    u_eff = hist.u_eff_wk[k] if zone == "wk" else hist.u_eff_kt[k]
    q_hyd = hist.q_fh_wk_hyd_w[k] if zone == "wk" else hist.q_fh_kt_hyd_w[k]
    base_khx = hist.hyd_k_hx_wk if zone == "wk" else hist.hyd_k_hx_kt
    khx_ratio, khx_scale_act = compute_khx_scaling(params.k_hx_w_k, base_khx)
    u_prod = (u_pump * u_eff) if (u_pump > 1e-4 and u_eff > 1e-4) else 0.0
    is_harvest = u_prod > 0.0 and (
        bool(fl_k & (const.FLAG_DHW_TANK | const.FLAG_Z1_OFF_HARVEST))
        or (hist.f_comp_hz[k] <= 0.5 and hist.p_prim_th_w[k] <= 50.0)
    )
    gamma_k = hist.gamma_cal[k] if k < len(hist.gamma_cal) else 1.0
    return compute_step_q_fh_w(
        u_prod=u_prod,
        q_fh_hyd_w=q_hyd,
        gamma_cal=gamma_k,
        k_hx_w_k=params.k_hx_w_k,
        t_buf_top_c=hist.t_buf_top_c[k],
        t_floor_prev_c=t_floor_prev_c,
        khx_ratio=khx_ratio,
        khx_scale_act=khx_scale_act,
        is_harvest=is_harvest,
    )


def step_q_ac_for_params(
    hist: PreprocessedHistory,
    zone: contracts.ZoneId,
    k: int,
    params: contracts.ZoneParameters,
) -> float:
    """Computes step `k` split-AC thermal power `Q_ac` [W] for `params`."""
    if zone != "kantoor":
        return 0.0
    ac_def = bool(hist.flags[k] & const.FLAG_DEFROST_AC)
    return solar_weather.compute_ac_heating_power_w(
        p_el_ac_w=hist.p_el_ac_kt_w[k],
        ac_mode_code=hist.ac_mode_code[k],
        ac_defrost=ac_def,
        t_out_c=hist.t_out_c[k],
        eta_ac=params.eta_ac,
        base_q_ac_w=hist.q_ac_base_kt_w[k],
    )
