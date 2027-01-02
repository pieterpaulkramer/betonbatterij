"""Online single-row telemetry parsing and live expected CV-COP evaluation.

Owns the real-time 5-minute row interpreters shared by `DigitalTwinEngine`:
- Finite-float row accessor (`row_float`),
- Raw 5-minute step parsing (`RawStepParsed`, `parse_raw_step`), and
- Authoritative live expected CV-COP evaluation from raw telemetry rows
  (`predict_live_expected_cop_from_row`), keeping `domain/physics/cop.py` free
  of `const` and `solar_weather` imports.

Does not own batch columnar ETL (`domain/calibration/preprocessing.py`), offline
COP fitting (`domain/calibration/cop_calibration.py`), or Home Assistant sensor
publishing.

Units: timestamps in UTC seconds, temperatures in °C, relative humidity in %,
thermal/electrical powers in W, wind speeds in m/s, compressor frequency in Hz,
COP dimensionless (`>= 1.0`).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

from custom_components.betonbatterij import const

from .. import (
    contracts,
    primitives,
)
from ..physics import (
    building,
    cop,
    solar_weather,
)
from . import priors


def row_float(
    raw_row: Mapping[str, Any],
    key: str,
    default: float,
) -> float:
    """Reads a finite float from `raw_row[key]`."""
    val = raw_row.get(key)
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
    p_pv_w: float
    p_pv_forecast_w: float
    epex_eur_kwh: float
    screen_small_pos: float
    screen_large_pos: float
    t_air_wk_c: float
    t_air_kt_c: float
    room_temps: Mapping[str, float | None]
    u_pump_sec: float
    u_valves: Mapping[str, float]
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

    v_wind = max(0.0, row_float(raw_row, "v_wind_ms", 3.0))

    if "p_pv_w" in raw_row:
        raw_pv = raw_row["p_pv_w"]
        p_pv = math.nan if raw_pv is None else float(raw_pv)
    else:
        p_pv = 0.0

    t_wk = row_float(raw_row, "t_air_wk_c", default_t_wk)
    t_kt = row_float(raw_row, "t_air_kantoor_c", default_t_kt)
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

    u_bg = min(1.0, max(0.0, row_float(raw_row, "u_eff_bg", 0.0)))
    u_kt = min(1.0, max(0.0, row_float(raw_row, "u_eff_kantoor", 0.0)))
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

    t_top_e = row_float(raw_row, "t_buf_top_end_c", 22.0)
    t_top_s = row_float(raw_row, "t_buf_top_start_c", t_top_e)
    t_bot_e = row_float(raw_row, "t_buf_bot_end_c", t_top_e - 1.0)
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


def predict_live_expected_cop_from_row(
    cop_params: contracts.CopParameters,
    raw_row: Mapping[str, Any],
    buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    *,
    lat_deg: float = building.LATITUDE_DEG,
    lon_deg: float = building.LONGITUDE_DEG,
) -> float:
    """Computes authoritative live expected CV-COP from a raw telemetry row.

    Applies the unified DHW, residual boiler-water, and idle `0 Hz` guard:
    whenever `FLAG_DHW_TANK` is active, `t_wp_out_c > 40.0 °C`, or the
    compressor is idle (`f_comp_hz <= 0.5 Hz`), the supply temperature is read
    first from offset-calibrated `t_buf_top_end_c` / `t_buf_top_start_c` in
    `(15.0, 40.0] °C`, falling back to `t_wp_out_c` in `(15.0, 40.0] °C` if
    buffer columns are missing/invalid, else `30.0 °C`. During active CV
    compressor runs, `t_wp_out_c` in `(15.0, 40.0] °C` is preferred over
    offset-calibrated buffer columns.

    Args:
        cop_params: Active calibrated `CopParameters`.
        raw_row: Latest raw 5-minute telemetry row mapping.
        buffer_offsets: Active 1-Wire buffer tank sensor offsets.
        lat_deg: Observer latitude in degrees North for solar sun-guard.
        lon_deg: Observer longitude in degrees East for solar sun-guard.

    Returns:
        Expected live space-heating COP (`>= 1.0`).
    """
    t_dak = (
        float(v)
        if primitives.is_finite_float(v := raw_row.get("t_out_dak_c"))
        else None
    )
    t_wea = (
        float(v)
        if primitives.is_finite_float(v := raw_row.get("t_out_weather_c"))
        else None
    )
    t_hm = (
        float(v) if primitives.is_finite_float(v := raw_row.get("t_out_hm_c")) else None
    )
    raw_ts = raw_row.get("ts_utc")
    if (
        (t_dak is not None or t_wea is not None or t_hm is not None)
        and primitives.is_finite_float(raw_ts)
        and float(raw_ts) > 0.0
    ):
        t_out = solar_weather.select_outdoor_temp(
            ts_utc=int(raw_ts),
            t_dak_c=t_dak,
            t_weather_c=t_wea,
            t_hm_ema_c=t_hm,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
        )
    elif t_dak is not None:
        t_out = t_dak
    elif t_wea is not None:
        t_out = t_wea
    elif t_hm is not None:
        t_out = t_hm
    else:
        t_out = 7.0

    raw_flags = raw_row.get("flags", 0)
    flags_val = int(raw_flags) if primitives.is_finite_float(raw_flags) else 0
    is_dhw_tank = bool(flags_val & const.FLAG_DHW_TANK)

    wp_out_raw = raw_row.get("t_wp_out_c")
    wp_out_hot_dhw = primitives.is_finite_float(wp_out_raw) and float(wp_out_raw) > 40.0

    f_comp_raw = raw_row.get("f_comp_hz")
    comp_idle = primitives.is_finite_float(f_comp_raw) and float(f_comp_raw) <= 0.5

    top_offset = float(buffer_offsets.buf_top_offset_c)
    t_sup = 30.0
    if is_dhw_tank or wp_out_hot_dhw or comp_idle:
        found_buf = False
        for col in ("t_buf_top_end_c", "t_buf_top_start_c"):
            cand = raw_row.get(col)
            if primitives.is_finite_float(cand):
                cand_cal = float(cand) + top_offset
                if 15.0 < cand_cal <= 40.0:
                    t_sup = cand_cal
                    found_buf = True
                    break
        if (
            not found_buf
            and primitives.is_finite_float(wp_out_raw)
            and 15.0 < float(wp_out_raw) <= 40.0
        ):
            t_sup = float(wp_out_raw)
    else:
        if primitives.is_finite_float(wp_out_raw) and 15.0 < float(wp_out_raw) <= 40.0:
            t_sup = float(wp_out_raw)
        else:
            for col in ("t_buf_top_end_c", "t_buf_top_start_c"):
                cand = raw_row.get(col)
                if primitives.is_finite_float(cand):
                    cand_cal = float(cand) + top_offset
                    if 15.0 < cand_cal <= 40.0:
                        t_sup = cand_cal
                        break

    rh_out = 80.0
    cand_rh = raw_row.get("rh_out_pct")
    if primitives.is_finite_float(cand_rh) and 0.0 <= float(cand_rh) <= 100.0:
        rh_out = float(cand_rh)

    return cop.predict_cop_cv(cop_params, t_out, t_sup, rh_out)
