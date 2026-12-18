"""Deterministic physical house plant and closed-loop simulation harness.

Drives the unmodified digital twin (`DigitalTwinEngine`), 15-minute planning
pipeline (`planning_pipeline.run_planning_pipeline`), 1-minute intent patcher
(`execution_helpers.patch_1m_intent`), and 1-minute execution pipeline
(`execution_pipeline.step_domain_execution`, `HpExecutor`, `MhiAcGuard`,
`sonoff_guard`) against a pure-Python physical house and heat-pump plant
(`SimulatedHousePlant`).

Verification invariants enforced by this harness:
- Zero monkeypatches on any production module, class, or function.
- Every simulated minute executes the 1-minute execution pipeline (plus any
  requested pump-stop drain follow-up tick), every 5 minutes updates the
  digital twin via `DigitalTwinEngine.process_5m_window()`, and every 15 minutes
  runs the full `planning_pipeline.run_planning_pipeline()`.
"""

from __future__ import annotations

import dataclasses
import datetime
import math
from collections.abc import Callable, Mapping
from typing import Any, Literal

from custom_components.betonbatterij import const
from custom_components.betonbatterij.domain import (
    contracts,
    primitives,
    time_utils,
)
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.control import (
    execution_pipeline,
    hp_executor,
    mhi_ac_guard,
)
from custom_components.betonbatterij.domain.planner import (
    dhw_planner,
    forecast_bridge,
    kpi_tracker,
    legionella_planner,
    planning_pipeline,
)
from custom_components.betonbatterij.domain.twin import (
    cop_model,
    engine,
    hydraulics,
    priors,
    solar_weather,
    zoh_kalman,
)
from custom_components.betonbatterij.ha_bridge import execution_helpers, watchdog

# ---------------------------------------------------------------------------
# Canonical physical & schedule constants (100% HACS-neutral, zero PII)
# ---------------------------------------------------------------------------

SECONDS_PER_DAY: int = 86_400
DT_SIM_S: int = 60
DT_TWIN_S: int = 300
DT_PLAN_S: int = cc.DT_PLAN_S  # 900 s (15 min)
_DHW_R410A_KNEE_C: float = 51.0

_WEEKDAYS: tuple[int, ...] = (0, 1, 2, 3, 4)
_ALL_DAYS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)

CANONICAL_SCHEDULES: dict[str, cc.WeeklySchedule] = {
    "schedule.woonkamer": cc.WeeklySchedule(
        days={d: (cc.TimeBlock(420, 1350),) for d in _ALL_DAYS}
    ),
    "schedule.werkkamer_1e_werktijden": cc.WeeklySchedule(
        days={d: (cc.TimeBlock(510, 1050),) for d in _WEEKDAYS}
    ),
    "schedule.kantoor_werktijden": cc.WeeklySchedule(
        days={d: (cc.TimeBlock(510, 1050),) for d in _WEEKDAYS}
    ),
}

_ACTIVE_COMFORT_SOURCES: frozenset[cc.SetpointSource] = frozenset(
    {
        cc.SetpointSource.SCHEDULE_ACTIVE,
        cc.SetpointSource.FIXED_COMFORT,
        cc.SetpointSource.GUESTS,
        cc.SetpointSource.OVERRIDE,
        cc.SetpointSource.BOOST,
    }
)

_VERDELER_1E_ZONES: tuple[cc.ZoneKey, ...] = (
    cc.ZoneKey.SLAAPKAMER,
    cc.ZoneKey.BADKAMER,
    cc.ZoneKey.WERKKAMER_1E,
    cc.ZoneKey.KAMER_1E_MIDDEN,
    cc.ZoneKey.KAMER_1E_ZUID,
)

_OP_MODE_LABELS: dict[str, str] = {
    "heat_only": "Heat only",
    "heat_dhw": "Heat+DHW",
    "dhw_only": "DHW only",
}

# Physical 1-node room parameters for the 7 non-2R2C heated zones:
# (c_air_wh_k, h_loss_out_w_k, h_house_w_k).
_UPPER_ROOM_PHYSICS: dict[cc.ZoneKey, tuple[float, float, float]] = {
    cc.ZoneKey.SLAAPKAMER: (240.0, 7.0, 32.0),
    cc.ZoneKey.BADKAMER: (120.0, 4.5, 26.0),
    cc.ZoneKey.WERKKAMER_1E: (180.0, 5.5, 28.0),
    cc.ZoneKey.KAMER_1E_MIDDEN: (180.0, 4.5, 30.0),
    cc.ZoneKey.KAMER_1E_ZUID: (180.0, 5.5, 28.0),
    cc.ZoneKey.BADKAMER_BOVEN: (120.0, 4.5, 26.0),
    cc.ZoneKey.LOGEERKAMER: (210.0, 5.5, 28.0),
}

_LEAKY_1E_ZONES: frozenset[cc.ZoneKey] = frozenset(
    {
        cc.ZoneKey.SLAAPKAMER,
        cc.ZoneKey.WERKKAMER_1E,
        cc.ZoneKey.KAMER_1E_ZUID,
    }
)
_SOLAR_UPPER_ZONES: frozenset[cc.ZoneKey] = frozenset(
    {cc.ZoneKey.KAMER_1E_ZUID, cc.ZoneKey.WERKKAMER_1E}
)

_UPPER_ROOM_SPECS: tuple[
    tuple[cc.ZoneKey, str, float, float, float, float, float, float, bool], ...
] = tuple(
    (
        zk,
        str(zk),
        c_air_z,
        h_out_z,
        h_int_z,
        priors.UNMODELED_GROUP_THERMAL_PROPS[str(zk)][0],
        1000.0 / priors.UNMODELED_GROUP_THERMAL_PROPS[str(zk)][1],
        1.0 - priors.BETA_DOWN_1E_LEAK if zk in _LEAKY_1E_ZONES else 1.0,
        zk in _SOLAR_UPPER_ZONES,
    )
    for zk, (c_air_z, h_out_z, h_int_z) in _UPPER_ROOM_PHYSICS.items()
)

_GANG_C_WH_K, _GANG_R_K_KW = priors.UNMODELED_GROUP_THERMAL_PROPS["gang"]
_GANG_H_W_K: float = 1000.0 / _GANG_R_K_KW


# ---------------------------------------------------------------------------
# Scenario Weather, Solar & EPEX Builders and Forecast Cache Helpers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class WeatherPricePoint:
    """Exogenous weather, solar, and bare EPEX price at one 15-min slot."""

    ts_utc: int
    t_out_c: float
    rh_out_pct: float
    v_wind_ms: float
    cloud_cover_frac: float
    p_pv_w: float
    epex_eur_kwh: float
    i_sol_wk_wm2: float = 0.0
    i_sol_kt_wm2: float = 0.0


@dataclasses.dataclass(frozen=True, slots=True)
class SimScenario:
    """Multi-day plus 48 h lookahead deterministic exogenous scenario."""

    name: str
    t_start_utc: int
    duration_minutes: int
    points_by_ts: Mapping[int, WeatherPricePoint]
    epex_all: Mapping[int, float]
    weather_anchors_all: tuple[cc.WeatherAnchor, ...]
    solar_hourly_wh_all: Mapping[int, float]
    schedules: Mapping[str, cc.WeeklySchedule]
    initial_last_legionella_offset_s: int = 2 * SECONDS_PER_DAY
    initial_last_dhw_offset_s: int = 16 * 3600
    initial_t_air_wk_c: float = 19.3
    initial_t_floor_wk_c: float = 21.8
    initial_t_air_kt_c: float = 16.8
    initial_t_floor_kt_c: float = 17.5
    initial_t_dhw_top_c: float = 48.0


def clear_sky_pv_w(ts_utc: int, cloud_cover_frac: float, local_hour: int) -> float:
    """Computes realistic PV AC output [W] from solar geometry and cloud cover."""
    if local_hour < 5 or local_hour >= 22:
        return 0.0
    return forecast_bridge.kasten_czeplak_pv_fallback_w(
        ts_mid_utc=ts_utc + forecast_bridge.HALF_SLOT_S,
        cloud_cover_frac=cloud_cover_frac,
        lat_deg=priors.LATITUDE_DEG,
        lon_deg=priors.LONGITUDE_DEG,
    )


def build_scenario(
    *,
    name: str,
    start_local_date: datetime.date,
    duration_hours: int,
    point_fn: Callable[[int, datetime.datetime, float], WeatherPricePoint],
    initial_last_legionella_offset_s: int = 2 * SECONDS_PER_DAY,
    initial_last_dhw_offset_s: int = 16 * 3600,
    initial_t_air_wk_c: float = 19.3,
    initial_t_floor_wk_c: float = 21.8,
    initial_t_air_kt_c: float = 16.8,
    initial_t_floor_kt_c: float = 17.5,
    initial_t_dhw_top_c: float = 48.0,
) -> SimScenario:
    """Generates a deterministic scenario with 48 h forecast lookahead."""
    t_start = time_utils.local_wall_to_utc(
        start_local_date.year, start_local_date.month, start_local_date.day, 0, 0
    )
    total_slots = (duration_hours + 48) * 4
    points_by_ts: dict[int, WeatherPricePoint] = {}
    epex_all: dict[int, float] = {}
    weather_anchors: list[cc.WeatherAnchor] = []
    solar_hourly_wh: dict[int, float] = {}

    for k in range(total_slots):
        ts_k = t_start + k * DT_PLAN_S
        local_dt = time_utils.utc_to_local_dt(ts_k)
        raw_pt = point_fn(ts_k, local_dt, (ts_k - t_start) / float(SECONDS_PER_DAY))
        if 5 <= local_dt.hour < 22 and raw_pt.p_pv_w > 0.0:
            i_sol_wk, i_sol_kt, _, _ = solar_weather.project_solar_irradiance(
                ts_utc=ts_k + forecast_bridge.HALF_SLOT_S,
                p_pv_w=raw_pt.p_pv_w,
                p_pv_forecast_w=raw_pt.p_pv_w,
                epex_eur_kwh=None,
                screen_small_pos=100.0,
                screen_large_pos=100.0,
                pv_stale=False,
                site_geometry=priors.DEFAULT_SITE_GEOMETRY,
            )
            pt = dataclasses.replace(
                raw_pt, i_sol_wk_wm2=i_sol_wk, i_sol_kt_wm2=i_sol_kt
            )
        else:
            pt = raw_pt
        points_by_ts[ts_k] = pt
        epex_all[ts_k] = pt.epex_eur_kwh
        hour_base = ts_k - (ts_k % 3600)
        solar_hourly_wh[hour_base] = (
            solar_hourly_wh.get(hour_base, 0.0) + pt.p_pv_w * 0.25
        )
        if k % 4 == 0:
            weather_anchors.append(
                cc.WeatherAnchor(
                    ts_utc=ts_k,
                    t_out_c=pt.t_out_c,
                    v_wind_ms=pt.v_wind_ms,
                    rh_pct=pt.rh_out_pct,
                    rh_source="forecast",
                    cloud_cover_frac=pt.cloud_cover_frac,
                    condition="sunny" if pt.cloud_cover_frac < 0.2 else "cloudy",
                )
            )

    return SimScenario(
        name=name,
        t_start_utc=t_start,
        duration_minutes=duration_hours * 60,
        points_by_ts=points_by_ts,
        epex_all=epex_all,
        weather_anchors_all=tuple(weather_anchors),
        solar_hourly_wh_all=solar_hourly_wh,
        schedules=CANONICAL_SCHEDULES,
        initial_last_legionella_offset_s=initial_last_legionella_offset_s,
        initial_last_dhw_offset_s=initial_last_dhw_offset_s,
        initial_t_air_wk_c=initial_t_air_wk_c,
        initial_t_floor_wk_c=initial_t_floor_wk_c,
        initial_t_air_kt_c=initial_t_air_kt_c,
        initial_t_floor_kt_c=initial_t_floor_kt_c,
        initial_t_dhw_top_c=initial_t_dhw_top_c,
    )


def build_winter_scenario(duration_days: int = 3) -> SimScenario:
    """Cold winter scenario (`-4..+3 °C`, `88-92%` RH, EPEX `0.04..0.32 €/kWh`)."""

    def _pt(
        ts_utc: int, local_dt: datetime.datetime, day_float: float
    ) -> WeatherPricePoint:
        hour_f = local_dt.hour + local_dt.minute / 60.0
        day_idx = math.floor(day_float)
        day_bias = -0.6 + 0.35 * math.sin(2.0 * math.pi * day_idx / 7.0)
        diurnal = math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0)
        t_out = max(-4.0, min(3.0, day_bias - 2.9 * diurnal))
        rh_out = 89.0 + 3.0 * diurnal
        cloud = 0.85
        p_pv = min(350.0, clear_sky_pv_w(ts_utc, cloud, local_dt.hour))

        if 1.0 <= hour_f < 5.0:
            epex = 0.04 + 0.01 * math.sin(math.pi * (hour_f - 1.0) / 4.0)
        elif 5.0 <= hour_f < 7.0:
            epex = 0.14
        elif 7.0 <= hour_f < 10.5:
            epex = 0.29 + 0.03 * math.sin(math.pi * (hour_f - 7.0) / 3.5)
        elif 10.5 <= hour_f < 12.0:
            epex = 0.20
        elif 12.0 <= hour_f < 15.0:
            epex = 0.12 + 0.02 * (day_idx % 2)
        elif 15.0 <= hour_f < 17.0:
            epex = 0.21
        elif 17.0 <= hour_f < 21.0:
            epex = 0.30 + 0.02 * math.sin(math.pi * (hour_f - 17.0) / 4.0)
        elif 21.0 <= hour_f < 23.0:
            epex = 0.18
        else:
            epex = 0.09

        return WeatherPricePoint(
            ts_utc=ts_utc,
            t_out_c=t_out,
            rh_out_pct=rh_out,
            v_wind_ms=3.5,
            cloud_cover_frac=cloud,
            p_pv_w=p_pv,
            epex_eur_kwh=epex,
        )

    return build_scenario(
        name="cold_winter",
        start_local_date=datetime.date(2025, 1, 13),  # Monday CET
        duration_hours=duration_days * 24,
        point_fn=_pt,
        initial_last_legionella_offset_s=2 * SECONDS_PER_DAY,
        initial_last_dhw_offset_s=15 * 3600,
        initial_t_air_wk_c=19.3,
        initial_t_floor_wk_c=21.9,
        initial_t_air_kt_c=16.5,
        initial_t_floor_kt_c=17.2,
        initial_t_dhw_top_c=47.5,
    )


def build_shoulder_neg_epex_scenario(
    duration_days: int = 2,
    *,
    clear_sky_day0: bool = True,
    start_local_date: datetime.date = datetime.date(2025, 4, 6),
) -> SimScenario:
    """Shoulder days with sunny solar gain and `-0.08 €/kWh` afternoon EPEX."""

    def _pt(
        ts_utc: int, local_dt: datetime.datetime, day_float: float
    ) -> WeatherPricePoint:
        hour_f = local_dt.hour + local_dt.minute / 60.0
        day_idx = math.floor(day_float)
        sunny_day = clear_sky_day0 and day_idx == 0
        diurnal = math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0)
        t_out = (9.0 if sunny_day else 7.6) - (4.2 if sunny_day else 3.2) * diurnal
        rh_out = 72.0 + 6.0 * diurnal
        cloud = 0.05 if sunny_day else (0.35 if day_idx == 1 else 0.75)
        p_pv = clear_sky_pv_w(ts_utc, cloud, local_dt.hour)

        if 12.0 <= hour_f < 16.0:
            epex = -0.08 if 13.0 <= hour_f < 15.0 else -0.05
        elif 1.0 <= hour_f < 5.0:
            epex = 0.08
        elif 7.0 <= hour_f < 10.0:
            epex = 0.24
        elif 17.0 <= hour_f < 21.0:
            epex = 0.28
        else:
            epex = 0.14

        return WeatherPricePoint(
            ts_utc=ts_utc,
            t_out_c=t_out,
            rh_out_pct=rh_out,
            v_wind_ms=2.8,
            cloud_cover_frac=cloud,
            p_pv_w=p_pv,
            epex_eur_kwh=epex,
        )

    return build_scenario(
        name="shoulder_neg_epex_solar",
        start_local_date=start_local_date,
        duration_hours=duration_days * 24,
        point_fn=_pt,
        initial_last_legionella_offset_s=3 * SECONDS_PER_DAY,
        initial_last_dhw_offset_s=14 * 3600,
        initial_t_air_wk_c=19.2,
        initial_t_floor_wk_c=21.1,
        initial_t_air_kt_c=17.5,
        initial_t_floor_kt_c=18.0,
        initial_t_dhw_top_c=46.5,
    )


def build_faults_and_life_scenario(duration_days: int = 3) -> SimScenario:
    """Cold winter period for sequential outages, hardware faults & life events."""

    def _pt(
        ts_utc: int, local_dt: datetime.datetime, _day_float: float
    ) -> WeatherPricePoint:
        hour_f = local_dt.hour + local_dt.minute / 60.0
        diurnal = math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0)
        cloud = 0.80
        if 1.0 <= hour_f < 5.0:
            epex = 0.06
        elif 7.0 <= hour_f < 10.0:
            epex = 0.28
        elif 12.0 <= hour_f < 15.0:
            epex = 0.14
        elif 17.0 <= hour_f < 21.0:
            epex = 0.30
        else:
            epex = 0.17

        return WeatherPricePoint(
            ts_utc=ts_utc,
            t_out_c=0.2 - 2.4 * diurnal,
            rh_out_pct=88.0 + 3.0 * diurnal,
            v_wind_ms=3.2,
            cloud_cover_frac=cloud,
            p_pv_w=min(450.0, clear_sky_pv_w(ts_utc, cloud, local_dt.hour)),
            epex_eur_kwh=epex,
        )

    return build_scenario(
        name="faults_and_life_events",
        start_local_date=datetime.date(2025, 1, 20),  # Monday CET
        duration_hours=duration_days * 24,
        point_fn=_pt,
        initial_last_legionella_offset_s=2 * SECONDS_PER_DAY,
        initial_last_dhw_offset_s=16 * 3600,
        initial_t_air_wk_c=19.2,
        initial_t_floor_wk_c=21.6,
        initial_t_air_kt_c=16.8,
        initial_t_floor_kt_c=17.4,
        initial_t_dhw_top_c=47.5,
    )


def build_severe_frost_away_scenario(duration_hours: int = 16) -> SimScenario:
    """Severe `-8 °C` Away frost starting Sun 22:00 -> return Mon 12:00 CET."""

    def _pt(
        ts_utc: int, local_dt: datetime.datetime, _day_float: float
    ) -> WeatherPricePoint:
        hour_f = local_dt.hour + local_dt.minute / 60.0
        t_out = -8.0 - 0.8 * math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0)
        cloud = 0.75
        epex = (
            0.08 if 1.0 <= hour_f < 5.0 else (0.28 if 17.0 <= hour_f < 21.0 else 0.16)
        )
        return WeatherPricePoint(
            ts_utc=ts_utc,
            t_out_c=t_out,
            rh_out_pct=78.0,
            v_wind_ms=3.5,
            cloud_cover_frac=cloud,
            p_pv_w=min(350.0, clear_sky_pv_w(ts_utc, cloud, local_dt.hour)),
            epex_eur_kwh=epex,
        )

    base = build_scenario(
        name="severe_frost_away",
        start_local_date=datetime.date(2025, 1, 26),  # Sunday CET
        duration_hours=duration_hours + 22,
        point_fn=_pt,
        initial_last_legionella_offset_s=2 * SECONDS_PER_DAY,
        initial_last_dhw_offset_s=18 * 3600,
        initial_t_air_wk_c=16.0,
        initial_t_floor_wk_c=18.2,
        initial_t_air_kt_c=15.2,
        initial_t_floor_kt_c=15.8,
        initial_t_dhw_top_c=45.0,
    )
    return dataclasses.replace(
        base,
        t_start_utc=base.t_start_utc + 22 * 3600,  # Start Sunday 22:00 CET
        duration_minutes=duration_hours * 60,
    )


def refresh_forecast_cache(
    existing: cc.ForecastCacheSnapshot | None,
    scenario: SimScenario,
    now_utc: int,
    *,
    epex_outage: bool,
) -> cc.ForecastCacheSnapshot:
    """Merges realistic 14:00 day-ahead EPEX, weather, and solar forecasts."""
    local_now = time_utils.utc_to_local_dt(now_utc)
    end_date = local_now.date() + datetime.timedelta(
        days=2 if local_now.hour >= 14 else 1
    )
    epex_end_utc = time_utils.local_wall_to_utc(
        end_date.year, end_date.month, end_date.day, 0, 0
    )
    epex_limit_utc = min(epex_end_utc, now_utc + 96 * DT_PLAN_S)

    new_epex: dict[int, float] | None = None
    if not epex_outage:
        new_epex = {}
        t = now_utc
        while t < epex_limit_utc:
            if (val := scenario.epex_all.get(t)) is not None:
                new_epex[t] = val
            t += DT_PLAN_S

    w_lo = max(0, (now_utc - 3600 - scenario.t_start_utc) // 3600)
    w_hi = min(
        len(scenario.weather_anchors_all),
        (now_utc + 38 * 3600 - scenario.t_start_utc) // 3600,
    )
    h_start = now_utc - (now_utc % 3600)
    new_solar = {
        ts_h: wh
        for h_off in range(38)
        if (wh := scenario.solar_hourly_wh_all.get(ts_h := h_start + h_off * 3600))
        is not None
    }

    return forecast_bridge.merge_forecast_cache(
        existing,
        now_utc=now_utc,
        new_epex=new_epex,
        epex_resolution="quarter",
        epex_fetched_utc=None if epex_outage else now_utc,
        new_weather_anchors=scenario.weather_anchors_all[w_lo:w_hi],
        weather_fetched_utc=now_utc,
        new_solar_wh=new_solar,
        solar_period_s=3600,
        solar_fetched_utc=now_utc,
        new_schedules=scenario.schedules if existing is None else None,
    )


# ---------------------------------------------------------------------------
# Pure-Python Physical House, Buffer, OSO DHW, Panasonic T-CAP & MHI AC Plant
# ---------------------------------------------------------------------------


class SimulatedHousePlant:
    """Self-contained pure-Python 1-minute physical house and heat-pump plant."""

    def __init__(
        self,
        *,
        params_wk: contracts.ZoneParameters = priors.DAY1_PRIORS_WK,
        params_kt: contracts.ZoneParameters = priors.DAY1_PRIORS_KT,
        cop_params: contracts.CopParameters = priors.DAY1_COP_PARAMS,
        buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
        flow_rates_l_min: Mapping[str, float] | None = None,
        initial_t_air_wk_c: float = 19.3,
        initial_t_floor_wk_c: float = 21.8,
        initial_t_air_kt_c: float = 16.8,
        initial_t_floor_kt_c: float = 17.5,
        initial_t_dhw_top_c: float = 48.0,
    ) -> None:
        self.params_wk = params_wk
        self.params_kt = params_kt
        self.cop_params = cop_params
        self.buffer_offsets = buffer_offsets
        self.flow_rates: dict[str, float] = (
            dict(flow_rates_l_min)
            if flow_rates_l_min is not None
            else dict(const.DEFAULT_FLOW_RATES_L_MIN)
        )
        self.k_hx: dict[str, float] = {
            g: hydraulics.scale_k_hx_eps_ntu(
                priors.DAY1_K_HX_BY_GROUP_W_K[g],
                const.DEFAULT_FLOW_RATES_L_MIN[g],
                self.flow_rates[g],
            )
            for g in const.ALL_HYDRAULIC_GROUPS
        }
        self.k_hx["wk"] = params_wk.k_hx_w_k
        self.k_hx["kantoor"] = params_kt.k_hx_w_k

        self.state_wk = contracts.ThermalState(
            t_air_c=initial_t_air_wk_c, t_floor_c=initial_t_floor_wk_c, d_est_w=0.0
        )
        self.state_kt = contracts.ThermalState(
            t_air_c=initial_t_air_kt_c, t_floor_c=initial_t_floor_kt_c, d_est_w=0.0
        )
        self.t_floor_gang_c: float = initial_t_floor_wk_c - 0.5

        self.upper_air_c: dict[cc.ZoneKey, float] = {
            cc.ZoneKey.SLAAPKAMER: 18.2,
            cc.ZoneKey.BADKAMER: 20.2,
            cc.ZoneKey.WERKKAMER_1E: 17.8,
            cc.ZoneKey.KAMER_1E_MIDDEN: 18.4,
            cc.ZoneKey.KAMER_1E_ZUID: 18.4,
            cc.ZoneKey.BADKAMER_BOVEN: 17.0,
            cc.ZoneKey.LOGEERKAMER: 17.0,
        }
        self.upper_floor_c: dict[cc.ZoneKey, float] = {
            zk: t + 0.6 for zk, t in self.upper_air_c.items()
        }

        # 200 L buffer tank true temperatures [°C].
        self.t_buf_mean_c: float = initial_t_floor_wk_c + 1.0
        self.t_buf_top_c: float = self.t_buf_mean_c + 0.2
        self.t_buf_bot_c: float = self.t_buf_mean_c - 0.2

        # 300 L OSO DHW tank state.
        self.t_dhw_mean_c: float = initial_t_dhw_top_c - 1.2
        self.t_dhw_top_c: float = initial_t_dhw_top_c
        self.t_dhw_bot_c: float = initial_t_dhw_top_c - 3.0
        self.t_dhw_ntc_c: float = initial_t_dhw_top_c - 0.8

        # Panasonic 9 kW T-CAP state (TOP0 power flag + TOP4 operating mode).
        self.heishamon_online: bool = True
        self.wp_heating_mode: str = "direct"
        self.wp_hp_on: bool = False
        self.wp_operating_mode: str = "Heat only"
        self.wp_force_dhw: bool = False
        self.wp_dhw_target_temp_c: int = 52
        self.wp_z1_target_temp_c: int = 28
        self.wp_threeway_valve: Literal["Room", "Tank"] = "Room"
        self.wp_internal_heater_on: bool = False
        self.wp_defrosting: bool = False
        self.wp_compressor_freq_hz: float = 0.0
        self.wp_outlet_temp_c: float = self.t_buf_top_c
        self.wp_inlet_temp_c: float = self.t_buf_bot_c
        self.v_prim_l_min: float = 0.0
        self.p_prim_th_w: float = 0.0
        self.p_el_wp_w: float = 0.0
        self.comp_off_elapsed_s: float = 1800.0
        self.frost_runtime_s: float = 0.0
        self.defrost_remaining_s: float = 0.0
        self.defrost_events_triggered: int = 0
        self.compressor_starts: int = 0
        self.wp_ops_counter: int = 1000
        self.dhw_runs_started: int = 0
        self.last_dhw_start_utc: int | None = None

        # Secondary EC pump & 9 wax valves (228 s open/close time).
        self.pump_sec_on: bool = False
        self.valve_cmd: dict[cc.ZoneKey, bool] = {
            zk: False for zk in cc.CANONICAL_ZONE_KEYS
        }
        self.valve_pos: dict[cc.ZoneKey, float] = {
            zk: 0.0 for zk in cc.CANONICAL_ZONE_KEYS
        }

        # MHI attic split-AC state.
        self.ac_available: bool = True
        self.ac_hvac_mode: Literal["off", "heat"] = "off"
        self.ac_target_temp_c: float | None = None
        self.ac_fan_mode: str | None = None
        self.ac_swing_mode: str | None = "lowest"
        self.ac_defrosting: bool = False
        self.p_el_ac_w: float = 0.0

        # External 2.8 kW Sonoff DHW element state.
        self.sonoff_heater_on: bool = False
        self.sonoff_power_w: float = 0.0
        self.external_sonoff_active: bool = False

        # Fault & disturbance injections.
        self.offline_manifolds: set[cc.ManifoldNodeId] = set()
        self.stale_zones: dict[cc.ZoneKey, float] = {}
        self.extra_q_int_wk_w: float = 0.0

        # Latest step electrical power breakdown [W].
        self.p_el_pump_w: float = 0.0
        self.p_el_sonoff_w: float = 0.0

    def true_surface_wk_c(self) -> float:
        """Returns true PVC top-surface temperature of `wk` [°C]."""
        return zoh_kalman.estimate_zone_surface_temp(
            "wk", self.state_wk.t_air_c, self.state_wk.t_floor_c, self.params_wk
        )

    def zone_air_temp_true(self, zk: cc.ZoneKey) -> float:
        """Returns true air temperature [°C] for any canonical zone."""
        if zk is cc.ZoneKey.WK:
            return self.state_wk.t_air_c
        if zk is cc.ZoneKey.KANTOOR:
            return self.state_kt.t_air_c
        return self.upper_air_c[zk]

    def zone_air_temp_measured(self, zk: cc.ZoneKey) -> float:
        """Returns measured air temp (frozen if `zk` is in `stale_zones`)."""
        return self.stale_zones.get(zk, self.zone_air_temp_true(zk))

    @property
    def wp_z1_hvac_mode(self) -> Literal["heat", "off"]:
        """Derived HeishaMon Z1 climate mode from `(wp_hp_on, wp_operating_mode)`."""
        if self.wp_hp_on and self.wp_operating_mode in ("Heat only", "Heat+DHW"):
            return "heat"
        return "off"

    @wp_z1_hvac_mode.setter
    def wp_z1_hvac_mode(self, mode: Literal["heat", "off"]) -> None:
        """Applies a Z1 climate mode write using HeishaMon semantics."""
        if mode == "off":
            if self.wp_hp_on and self.wp_operating_mode == "Heat+DHW":
                self.wp_operating_mode = "DHW only"
            elif self.wp_hp_on and self.wp_operating_mode == "Heat only":
                self.wp_hp_on = False
        elif mode == "heat":
            if not self.wp_hp_on:
                self.wp_hp_on = True
                self.wp_operating_mode = (
                    "Heat+DHW"
                    if self.wp_operating_mode in ("DHW only", "Heat+DHW")
                    else "Heat only"
                )
            elif self.wp_operating_mode == "DHW only":
                self.wp_operating_mode = "Heat+DHW"
        else:
            raise ValueError(f"Unsupported wp_z1_hvac_mode: {mode!r}")

    @property
    def wp_dhw_on(self) -> bool:
        """Derived HeishaMon DHW active state from `(wp_hp_on, wp_operating_mode)`."""
        return bool(
            self.wp_hp_on and self.wp_operating_mode in ("DHW only", "Heat+DHW")
        )

    def _apply_dhw_mode_cmd(self, mode: Literal["on", "off"]) -> None:
        if mode == "on":
            if not self.wp_hp_on:
                self.wp_hp_on = True
                self.wp_operating_mode = "DHW only"
            elif self.wp_operating_mode == "Heat only":
                self.wp_operating_mode = "Heat+DHW"
        elif mode == "off":
            if self.wp_hp_on and self.wp_operating_mode == "Heat+DHW":
                self.wp_operating_mode = "Heat only"
            elif self.wp_hp_on and self.wp_operating_mode == "DHW only":
                self.wp_hp_on = False
            self.wp_force_dhw = False

    def _apply_mhi_ac_cmd(self, cmd: cc.MhiAcCommand) -> None:
        """Apply an MHI split-AC command to the simulated attic unit."""
        self.ac_hvac_mode = cmd.hvac_mode
        if cmd.hvac_mode == "off":
            self.ac_target_temp_c = None
            self.ac_fan_mode = None
            return
        if cmd.target_temp_c is not None:
            self.ac_target_temp_c = float(cmd.target_temp_c)
        if cmd.fan_mode is not None:
            self.ac_fan_mode = cmd.fan_mode
        if cmd.swing_mode is not None:
            self.ac_swing_mode = cmd.swing_mode

    def apply_step_plan(self, step_plan: cc.ActuatorStepPlan) -> None:
        """Applies one `ActuatorStepPlan` in `ActuatorAdapter` bucket order."""
        if step_plan.sonoff_cmd is False:
            self.sonoff_heater_on = False
            self.external_sonoff_active = False
        if step_plan.wp_z1_mode_cmd == "off":
            self.wp_z1_hvac_mode = "off"
        if step_plan.ec_pump_cmd is False:
            self.pump_sec_on = False
        for zk, open_cmd in step_plan.valve_cmds.items():
            if open_cmd and zk.manifold_node_id not in self.offline_manifolds:
                self.valve_cmd[zk] = True
        if step_plan.ec_pump_cmd is True:
            self.pump_sec_on = True
        if step_plan.wp_dhw_mode_cmd == "on":
            self._apply_dhw_mode_cmd("on")
        if step_plan.wp_operating_mode_cmd in ("dhw_only", "heat_dhw"):
            self.wp_operating_mode = _OP_MODE_LABELS[step_plan.wp_operating_mode_cmd]
        if step_plan.wp_force_dhw_cmd and self.wp_dhw_on:
            self.wp_force_dhw = True
        if step_plan.wp_dhw_mode_cmd == "off":
            self._apply_dhw_mode_cmd("off")
        if step_plan.wp_operating_mode_cmd == "heat_only":
            self.wp_operating_mode = _OP_MODE_LABELS["heat_only"]
            self.wp_force_dhw = False
        if step_plan.wp_dhw_target_cmd is not None:
            self.wp_dhw_target_temp_c = int(step_plan.wp_dhw_target_cmd)
        if step_plan.wp_z1_mode_cmd == "heat":
            self.wp_z1_hvac_mode = "heat"
        if step_plan.wp_z1_target_cmd is not None:
            self.wp_z1_target_temp_c = int(step_plan.wp_z1_target_cmd)
        if step_plan.mhi_ac_cmd is not None and self.ac_available:
            self._apply_mhi_ac_cmd(step_plan.mhi_ac_cmd)
        for zk, open_cmd in step_plan.valve_cmds.items():
            if not open_cmd and zk.manifold_node_id not in self.offline_manifolds:
                self.valve_cmd[zk] = False
        if step_plan.sonoff_cmd is True:
            self.sonoff_heater_on = True

    def _step_valves_and_secondary(
        self, dt_s: float
    ) -> tuple[dict[str, float], dict[str, float], float, float, float, float]:
        """Advances wax-valve ramps and computes secondary manifold conductance."""
        ramp = dt_s / priors.WAX_VALVE_OPEN_TIME_S
        for zk in cc.CANONICAL_ZONE_KEYS:
            if self.valve_cmd[zk]:
                self.valve_pos[zk] = min(1.0, self.valve_pos[zk] + ramp)
            else:
                self.valve_pos[zk] = max(0.0, self.valve_pos[zk] - ramp)

        u_group: dict[str, float] = {
            "wk": self.valve_pos[cc.ZoneKey.WK],
            "gang": self.valve_pos[cc.ZoneKey.WK],
            **{
                str(zk): self.valve_pos[zk]
                for zk in cc.CANONICAL_ZONE_KEYS
                if zk is not cc.ZoneKey.WK
            },
        }
        t_floor_by_group: dict[str, float] = {
            "wk": self.state_wk.t_floor_c,
            "gang": self.t_floor_gang_c,
            "kantoor": self.state_kt.t_floor_c,
            **{str(zk): tf for zk, tf in self.upper_floor_c.items()},
        }

        k_sec_tot = 0.0
        k_t_fl_sum = 0.0
        v_sec_l_min = 0.0
        if self.pump_sec_on:
            for g in const.ALL_HYDRAULIC_GROUPS:
                ug = u_group[g]
                if ug > 1e-4:
                    v_sec_l_min += self.flow_rates[g] * ug
                    if self.t_buf_top_c > t_floor_by_group[g]:
                        kg = self.k_hx[g] * ug
                        k_sec_tot += kg
                        k_t_fl_sum += kg * t_floor_by_group[g]
        t_fl_bar = k_t_fl_sum / k_sec_tot if k_sec_tot > 1e-6 else self.t_buf_mean_c
        q_sec_est_now = k_sec_tot * max(0.0, self.t_buf_top_c - t_fl_bar)
        self.p_el_pump_w = 15.0 if self.pump_sec_on else 0.0
        return (
            u_group,
            t_floor_by_group,
            k_sec_tot,
            t_fl_bar,
            v_sec_l_min,
            q_sec_est_now,
        )

    def _update_threeway_valve(self, ts_utc: int) -> None:
        """Updates the Room/Tank three-way valve state for DHW transitions."""
        dhw_enabled = self.wp_dhw_on
        if self.wp_threeway_valve == "Tank":
            if (not dhw_enabled) or (
                self.t_dhw_ntc_c >= float(self.wp_dhw_target_temp_c)
            ):
                self.wp_threeway_valve = "Room"
                self.wp_internal_heater_on = False
                self.wp_force_dhw = False
                self.wp_compressor_freq_hz = 0.0
                self.comp_off_elapsed_s = 0.0
        elif (
            dhw_enabled
            and (
                self.wp_force_dhw
                or self.t_dhw_ntc_c <= float(self.wp_dhw_target_temp_c) - 8.0
            )
            and self.t_dhw_ntc_c < float(self.wp_dhw_target_temp_c) - 0.5
        ):
            self.wp_threeway_valve = "Tank"
            self.dhw_runs_started += 1
            self.last_dhw_start_utc = ts_utc
            if self.wp_compressor_freq_hz < 1.0:
                self.compressor_starts += 1
                self.wp_ops_counter += 1

    def _step_tank_heat_pump(self, t_out: float, rh_out: float) -> tuple[float, float]:
        """Simulates Tank-mode DHW heat-pump or internal-heater operation."""
        self.wp_defrosting = False
        self.defrost_remaining_s = 0.0
        self.v_prim_l_min = 18.0
        if self.t_dhw_ntc_c < _DHW_R410A_KNEE_C:
            self.wp_compressor_freq_hz = 48.0
            self.wp_internal_heater_on = False
            q_dhw_wp_w = 6000.0
            cop_d = cop_model.predict_cop_dhw(
                self.cop_params,
                t_out,
                self.t_dhw_mean_c,
                min(float(self.wp_dhw_target_temp_c), _DHW_R410A_KNEE_C),
                rh_out,
            )
            p_el_wp_w = q_dhw_wp_w / max(1.0, cop_d)
            self.wp_outlet_temp_c = self.t_dhw_top_c + 7.5
            self.wp_inlet_temp_c = self.t_dhw_bot_c + 2.0
        else:
            self.wp_compressor_freq_hz = 0.0
            self.wp_internal_heater_on = True
            q_dhw_wp_w = 3000.0
            p_el_wp_w = 3000.0
            self.wp_outlet_temp_c = self.t_dhw_top_c + 3.0
            self.wp_inlet_temp_c = self.t_dhw_top_c
        self.p_prim_th_w = q_dhw_wp_w
        return q_dhw_wp_w, p_el_wp_w

    def _step_room_heat_pump(
        self,
        *,
        dt_s: float,
        t_out: float,
        rh_out: float,
        q_sec_est_now: float,
    ) -> tuple[float, float]:
        """Simulates Room-mode CV inverter, defrost, and idle transitions."""
        self.wp_internal_heater_on = False
        if self.defrost_remaining_s > 0.0:
            self.wp_defrosting = True
            self.defrost_remaining_s = max(0.0, self.defrost_remaining_s - dt_s)
            if self.defrost_remaining_s <= 0.0:
                self.wp_defrosting = False
            self.v_prim_l_min = 15.0
            self.wp_compressor_freq_hz = 45.0
            q_prim_room_w, p_el_wp_w = -2400.0, 1350.0
        elif self.wp_z1_hvac_mode == "heat":
            q_prim_room_w, p_el_wp_w = self._step_room_cv_inverter(
                dt_s=dt_s, t_out=t_out, rh_out=rh_out, q_sec_est_now=q_sec_est_now
            )
        else:
            self.wp_defrosting = False
            self.v_prim_l_min = 0.0
            self.wp_compressor_freq_hz = 0.0
            self.comp_off_elapsed_s += dt_s
            q_prim_room_w, p_el_wp_w = 0.0, 0.0
        self.p_prim_th_w = max(0.0, q_prim_room_w)
        return q_prim_room_w, p_el_wp_w

    def _step_room_cv_inverter(
        self,
        *,
        dt_s: float,
        t_out: float,
        rh_out: float,
        q_sec_est_now: float,
    ) -> tuple[float, float]:
        """Simulates Panasonic T-CAP PI modulation and frost accumulation."""
        self.v_prim_l_min = 15.0
        self.wp_inlet_temp_c = self.t_buf_bot_c
        was_running = self.wp_compressor_freq_hz >= 15.0
        if not was_running:
            self.comp_off_elapsed_s += dt_s
            if (
                self.wp_inlet_temp_c <= float(self.wp_z1_target_temp_c) - 3.0
                and self.comp_off_elapsed_s >= 180.0
            ):
                self.compressor_starts += 1
                self.wp_ops_counter += 1
                was_running = True
        if not was_running:
            self.wp_compressor_freq_hz = 0.0
            return 0.0, 0.0

        q_min = cop_model.tcap_min_thermal_power_w(
            t_out, float(self.wp_z1_target_temp_c)
        )
        t_out_at_min = self.wp_inlet_temp_c + q_min / (
            priors.WATER_POWER_FACTOR_W_PER_LMIN_K * 15.0
        )
        if t_out_at_min >= float(self.wp_z1_target_temp_c) + 2.0:
            self.wp_compressor_freq_hz = 0.0
            self.comp_off_elapsed_s = 0.0
            return 0.0, 0.0

        # Panasonic T-CAP inverter PI control: tracks target + 0.5 K tightly
        # (~9 min 200 L buffer ramp), bounded by [q_min, 9000 W] & outlet cap.
        q_buf_err = 1500.0 * (float(self.wp_z1_target_temp_c) + 0.5 - self.t_buf_top_c)
        q_raw = max(q_min, min(9000.0, q_sec_est_now + q_buf_err))
        frac = (q_raw - q_min) / max(1.0, 9000.0 - q_min)
        self.v_prim_l_min = 15.0 + 11.0 * frac
        q_outlet_cap = (
            priors.WATER_POWER_FACTOR_W_PER_LMIN_K
            * self.v_prim_l_min
            * max(0.0, float(self.wp_z1_target_temp_c) + 1.0 - self.wp_inlet_temp_c)
        )
        q_prim_room_w = max(q_min, min(q_raw, q_outlet_cap))
        frac_eff = (q_prim_room_w - q_min) / max(1.0, 9000.0 - q_min)
        self.v_prim_l_min = 15.0 + 11.0 * frac_eff
        self.wp_compressor_freq_hz = 20.0 + 35.0 * frac_eff
        self.comp_off_elapsed_s = 0.0
        est_outlet = self.wp_inlet_temp_c + q_prim_room_w / (
            priors.WATER_POWER_FACTOR_W_PER_LMIN_K * self.v_prim_l_min
        )
        cop_cv = cop_model.predict_cop_cv(self.cop_params, t_out, est_outlet, rh_out)
        p_el_wp_w = q_prim_room_w / max(1.0, cop_cv)
        if -5.0 <= t_out <= 3.0 and rh_out >= 85.0:
            self.frost_runtime_s += dt_s
            if self.frost_runtime_s >= 5400.0:
                self.frost_runtime_s = 0.0
                self.defrost_remaining_s = 300.0
                self.wp_defrosting = True
                self.defrost_events_triggered += 1
        return q_prim_room_w, p_el_wp_w

    def _step_buffer_and_floor_delivery(
        self,
        *,
        dt_s: float,
        dt_h: float,
        u_group: dict[str, float],
        t_floor_by_group: dict[str, float],
        k_sec_tot: float,
        t_fl_bar: float,
        v_sec_l_min: float,
        q_prim_room_w: float,
    ) -> dict[str, float]:
        """Updates the 200 L buffer tank thermal balance and floor group powers."""
        if (
            self.wp_threeway_valve == "Room"
            and self.v_prim_l_min > 1.0
            and q_prim_room_w > 0.0
        ):
            dt_prim_est = q_prim_room_w / (
                priors.WATER_POWER_FACTOR_W_PER_LMIN_K * self.v_prim_l_min
            )
            alpha_mix = (
                min(1.0, self.v_prim_l_min / v_sec_l_min)
                if (self.pump_sec_on and v_sec_l_min > 1e-6)
                else 1.0
            )
            delta_top_eff = 0.5 * dt_prim_est * alpha_mix
        else:
            delta_top_eff = 0.0

        h_buf_loss = 25.0 / 12.0
        denom_k = k_sec_tot + h_buf_loss
        a_rate = denom_k / primitives.C_BUF_WH_K
        t_eq = (
            q_prim_room_w + k_sec_tot * (t_fl_bar - delta_top_eff) + h_buf_loss * 18.0
        ) / denom_k
        exp_fac = math.exp(-a_rate * dt_h)
        t_buf_end = t_eq + (self.t_buf_mean_c - t_eq) * exp_fac
        t_buf_avg = (
            t_eq + (self.t_buf_mean_c - t_eq) * ((1.0 - exp_fac) / (a_rate * dt_h))
            if a_rate * dt_h > 1e-9
            else self.t_buf_mean_c
        )
        self.t_buf_mean_c = max(14.0, min(42.0, t_buf_end))

        if self.wp_threeway_valve == "Room" and self.v_prim_l_min > 1.0:
            half_dt = (
                0.5
                * q_prim_room_w
                / (priors.WATER_POWER_FACTOR_W_PER_LMIN_K * self.v_prim_l_min)
            )
            self.t_buf_top_c = self.t_buf_mean_c + half_dt
            self.t_buf_bot_c = self.t_buf_mean_c - half_dt
            self.wp_inlet_temp_c = self.t_buf_bot_c
            self.wp_outlet_temp_c = self.t_buf_top_c
        else:
            strat = (
                0.5 * (self.t_buf_top_c - self.t_buf_bot_c) * math.exp(-dt_s / 600.0)
            )
            self.t_buf_top_c = self.t_buf_mean_c + strat
            self.t_buf_bot_c = self.t_buf_mean_c - strat
            if self.wp_threeway_valve == "Room":
                self.wp_inlet_temp_c = self.t_buf_bot_c
                self.wp_outlet_temp_c = self.t_buf_top_c

        t_sup_eff = t_buf_avg + delta_top_eff
        q_fh_group: dict[str, float] = {g: 0.0 for g in const.ALL_HYDRAULIC_GROUPS}
        if self.pump_sec_on and k_sec_tot > 1e-6:
            q_sec_avail = k_sec_tot * max(0.0, t_sup_eff - t_fl_bar)
            raw_q = {
                g: ug * self.k_hx[g] * max(0.0, t_sup_eff - t_floor_by_group[g])
                for g in const.ALL_HYDRAULIC_GROUPS
                if (ug := u_group[g]) > 1e-4
            }
            raw_sum = sum(raw_q.values())
            scale = (q_sec_avail / raw_sum) if raw_sum > 1e-6 else 0.0
            for g, val in raw_q.items():
                q_fh_group[g] = val * scale
        return q_fh_group

    def _step_ac(self, t_out: float) -> float:
        """Simulates MHI attic split-AC modulation and returns heating power [W]."""
        if self.ac_available and self.ac_hvac_mode == "heat" and not self.ac_defrosting:
            t_tgt_ac = (
                self.ac_target_temp_c if self.ac_target_temp_c is not None else 20.0
            )
            deficit_ac = t_tgt_ac - self.state_kt.t_air_c
            if deficit_ac <= -0.35:
                self.p_el_ac_w = 0.0
            else:
                cap_map = {"medium": 900.0, "low": 520.0, "quiet": 300.0}
                p_max = cap_map.get(self.ac_fan_mode or "low", 520.0)
                mod = max(0.30, min(1.0, (deficit_ac + 0.35) / 1.0))
                self.p_el_ac_w = max(160.0, p_max * mod)
        else:
            self.p_el_ac_w = 0.0

        return (
            solar_weather.compute_ac_heating_power_w(
                p_el_ac_w=self.p_el_ac_w,
                ac_mode_code=1.0,
                ac_defrost=False,
                t_out_c=t_out,
                eta_ac=self.params_kt.eta_ac,
            )
            if self.p_el_ac_w > 25.0
            else 0.0
        )

    def _step_thermal_zones(
        self,
        *,
        dt_s: float,
        dt_h: float,
        weather: WeatherPricePoint,
        q_fh_group: dict[str, float],
        q_ac_kt_w: float,
    ) -> None:
        """Propagates `wk`, `kantoor`, `gang`, and all 7 upper-floor zones."""
        t_out = weather.t_out_c
        t_up_wk = sum(self.upper_air_c[z] for z in _VERDELER_1E_ZONES) / 5.0
        q_leak_1e = priors.BETA_DOWN_1E_LEAK * (
            q_fh_group["slaapkamer"]
            + q_fh_group["werkkamer_1e"]
            + q_fh_group["kamer_1e_zuid"]
        )

        self.state_wk = zoh_kalman.propagate_open_loop_step(
            state=self.state_wk,
            params=self.params_wk,
            exog=contracts.ExogenousStepInput(
                t_out_c=t_out,
                v_wind_ms=weather.v_wind_ms,
                i_sol_wm2=weather.i_sol_wk_wm2,
                t_down_c=priors.T_GROUND_MEAN_C,
                q_int_known_w=priors.BASELOAD_WK_W + q_leak_1e + self.extra_q_int_wk_w,
                t_up_c=t_up_wk,
            ),
            q_fh_w=q_fh_group["wk"],
            q_ac_w=0.0,
            dt_s=dt_s,
        )
        self.state_kt = zoh_kalman.propagate_open_loop_step(
            state=self.state_kt,
            params=self.params_kt,
            exog=contracts.ExogenousStepInput(
                t_out_c=t_out,
                v_wind_ms=weather.v_wind_ms,
                i_sol_wm2=weather.i_sol_kt_wm2,
                t_down_c=t_up_wk,
                q_int_known_w=0.0,
                t_up_c=0.0,
            ),
            q_fh_w=q_fh_group["kantoor"],
            q_ac_w=q_ac_kt_w,
            dt_s=dt_s,
        )

        t_air_gang = self.state_wk.t_air_c - 0.6
        self.t_floor_gang_c += (
            (q_fh_group["gang"] - _GANG_H_W_K * (self.t_floor_gang_c - t_air_gang))
            * dt_h
            / _GANG_C_WH_K
        )

        t_house_core = 0.5 * (self.state_wk.t_air_c + t_up_wk)
        for (
            zk,
            g_name,
            c_air_z,
            h_out_z,
            h_int_z,
            c_fl_z,
            h_fh_z,
            keep_frac,
            has_sol,
        ) in _UPPER_ROOM_SPECS:
            t_fl = self.upper_floor_c[zk]
            t_air = self.upper_air_c[zk]
            q_in_z = q_fh_group[g_name] * keep_frac
            q_fl_to_air = h_fh_z * (t_fl - t_air)
            self.upper_floor_c[zk] = t_fl + (q_in_z - q_fl_to_air) * dt_h / c_fl_z
            q_air_net = (
                q_fl_to_air
                - h_out_z * (t_air - t_out)
                - h_int_z * (t_air - t_house_core)
                + (0.15 * weather.i_sol_wk_wm2 if has_sol else 0.0)
            )
            self.upper_air_c[zk] = t_air + q_air_net * dt_h / c_air_z

    def _step_dhw_tank(
        self,
        *,
        ts_utc: int,
        dt_h: float,
        system_mode: cc.SystemMode,
        guests_active: bool,
        q_dhw_wp_w: float,
    ) -> None:
        """Advances the 300 L OSO DHW tank thermal model."""
        if self.sonoff_heater_on and self.t_dhw_top_c < 66.5:
            q_sonoff_w = legionella_planner.SONOFF_HEATER_KW * 1000.0
        else:
            q_sonoff_w = 0.0
        self.sonoff_power_w = q_sonoff_w
        self.p_el_sonoff_w = q_sonoff_w

        local_dt = time_utils.utc_to_local_dt(ts_utc)
        minute_of_day = local_dt.hour * 60 + local_dt.minute
        q_draw_w = 0.0
        if system_mode is not cc.SystemMode.AFWEZIG:
            if 435 <= minute_of_day < 455:
                q_draw_w = 7800.0  # ~2.6 kWh morning family shower
            elif guests_active and 1200 <= minute_of_day < 1215:
                q_draw_w = 5600.0  # ~1.4 kWh extra guest evening shower

        dt_loss_c = dhw_planner.DHW_STANDBY_LOSS_C_PER_H * dt_h
        dt_heat_c = (q_dhw_wp_w + q_sonoff_w - q_draw_w) * dt_h / dhw_planner.C_DHW_WH_K
        self.t_dhw_mean_c = max(
            18.0, min(68.0, self.t_dhw_mean_c + dt_heat_c - dt_loss_c)
        )
        strat_dhw = 2.0 if q_sonoff_w > 0.0 else (2.5 if q_draw_w > 0.0 else 1.5)
        self.t_dhw_top_c = min(68.0, self.t_dhw_mean_c + 0.6 * strat_dhw)
        self.t_dhw_bot_c = max(15.0, self.t_dhw_mean_c - 0.9 * strat_dhw)
        self.t_dhw_ntc_c = 0.65 * self.t_dhw_top_c + 0.35 * self.t_dhw_bot_c

    def step(
        self,
        *,
        ts_utc: int,
        dt_s: float,
        weather: WeatherPricePoint,
        system_mode: cc.SystemMode,
        guests_active: bool,
    ) -> None:
        """Advances all physical plant subsystems by `dt_s` seconds."""
        dt_h = dt_s / 3600.0
        (
            u_group,
            t_floor_by_group,
            k_sec_tot,
            t_fl_bar,
            v_sec_l_min,
            q_sec_est_now,
        ) = self._step_valves_and_secondary(dt_s)

        self._update_threeway_valve(ts_utc)
        if self.wp_threeway_valve == "Tank":
            q_prim_room_w = 0.0
            q_dhw_wp_w, p_el_wp_w = self._step_tank_heat_pump(
                weather.t_out_c, weather.rh_out_pct
            )
        else:
            q_dhw_wp_w = 0.0
            q_prim_room_w, p_el_wp_w = self._step_room_heat_pump(
                dt_s=dt_s,
                t_out=weather.t_out_c,
                rh_out=weather.rh_out_pct,
                q_sec_est_now=q_sec_est_now,
            )
        self.p_el_wp_w = p_el_wp_w

        q_fh_group = self._step_buffer_and_floor_delivery(
            dt_s=dt_s,
            dt_h=dt_h,
            u_group=u_group,
            t_floor_by_group=t_floor_by_group,
            k_sec_tot=k_sec_tot,
            t_fl_bar=t_fl_bar,
            v_sec_l_min=v_sec_l_min,
            q_prim_room_w=q_prim_room_w,
        )
        q_ac_kt_w = self._step_ac(weather.t_out_c)
        self._step_thermal_zones(
            dt_s=dt_s,
            dt_h=dt_h,
            weather=weather,
            q_fh_group=q_fh_group,
            q_ac_kt_w=q_ac_kt_w,
        )
        self._step_dhw_tank(
            ts_utc=ts_utc,
            dt_h=dt_h,
            system_mode=system_mode,
            guests_active=guests_active,
            q_dhw_wp_w=q_dhw_wp_w,
        )

    def build_dhw_live(self) -> cc.DhwLiveState:
        """Builds a live `DhwLiveState` snapshot from the physical plant."""
        return cc.DhwLiveState(
            t_top_c=self.t_dhw_top_c,
            t_bot_c=self.t_dhw_bot_c,
            t_ntc_c=self.t_dhw_ntc_c,
            top_fresh=True,
            ntc_fresh=True,
            threeway_valve=self.wp_threeway_valve,
            heishamon_dhw_target_c=float(self.wp_dhw_target_temp_c),
            sonoff_heater_on=self.sonoff_heater_on,
            wp_internal_heater_on=self.wp_internal_heater_on,
            sonoff_power_w=self.sonoff_power_w,
            wp_dhw_on=self.wp_dhw_on,
        )

    def build_live_zones(self) -> dict[cc.ZoneKey, cc.ZoneLiveState]:
        """Builds 9-zone `ZoneLiveState` snapshots for planning and arbitration."""
        return {
            zk: cc.ZoneLiveState(
                zone_key=zk,
                t_air_c=self.zone_air_temp_measured(zk),
                sensor_stale=(zk in self.stale_zones),
                manifold_offline=(zk.manifold_node_id in self.offline_manifolds),
                valve_open=self.valve_cmd[zk],
                hvac_off=False,
            )
            for zk in cc.CANONICAL_ZONE_KEYS
        }

    def build_watchdog_result(self) -> watchdog.WatchdogCheckResult:
        """Builds a 1-minute watchdog result for `coordinator.patch_1m_intent`."""
        unavailable_valves = frozenset(
            zk
            for zk in cc.CANONICAL_ZONE_KEYS
            if zk.manifold_node_id in self.offline_manifolds
        )
        return watchdog.WatchdogCheckResult(
            zone_health={},
            stale_zones=frozenset(self.stale_zones),
            offline_manifolds=frozenset(self.offline_manifolds),
            unavailable_valve_zones=unavailable_valves,
            heishamon_online=self.heishamon_online,
        )

    def build_execution_telemetry(
        self,
        ts_utc: int,
        *,
        snap_wk: contracts.ZoneSnapshot,
        snap_kt: contracts.ZoneSnapshot,
        floor_proxies: Mapping[str, float],
    ) -> cc.ExecutionTelemetry:
        """Builds an immutable 1-minute `ExecutionTelemetry` for the executor."""
        return cc.ExecutionTelemetry(
            ts_utc=ts_utc,
            heishamon_online=self.heishamon_online,
            wp_heating_mode=self.wp_heating_mode,
            wp_compressor_freq_hz=self.wp_compressor_freq_hz,
            wp_outlet_temp_c=self.wp_outlet_temp_c,
            wp_inlet_temp_c=self.wp_inlet_temp_c,
            wp_z1_hvac_mode=self.wp_z1_hvac_mode,
            wp_z1_target_temp_c=self.wp_z1_target_temp_c,
            wp_operating_mode=self.wp_operating_mode,
            wp_defrosting=self.wp_defrosting,
            wp_cooling_active=False,
            t_buf_top_raw_c=self.t_buf_top_c - self.buffer_offsets.buf_top_offset_c,
            t_buf_bot_raw_c=self.t_buf_bot_c - self.buffer_offsets.buf_bot_offset_c,
            dhw=self.build_dhw_live(),
            ec_pump_on=self.pump_sec_on,
            valve_open_by_zone=dict(self.valve_cmd),
            offline_manifolds=frozenset(self.offline_manifolds),
            t_air_by_zone={
                zk: self.zone_air_temp_measured(zk) for zk in cc.CANONICAL_ZONE_KEYS
            },
            t_surface_wk_c=snap_wk.t_surface_est_c,
            t_floor_wk_c=snap_wk.state.t_floor_c,
            t_floor_kt_c=snap_kt.state.t_floor_c,
            t_floor_proxies_c=floor_proxies,
            ac_hvac_mode=self.ac_hvac_mode if self.ac_available else None,
            ac_target_temp_c=self.ac_target_temp_c,
            ac_fan_mode=self.ac_fan_mode,
            ac_swing_mode=self.ac_swing_mode,
            ac_defrosting=self.ac_defrosting,
        )


# ---------------------------------------------------------------------------
# 5-Minute Digital-Twin Accumulator, Control Context & KPI Summaries
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class _TwinWindowAccum:
    """Time-weighted 5-minute accumulator feeding `DigitalTwinEngine`."""

    weight_s: float = 0.0
    t_buf_top_start_raw: float = 24.0
    t_buf_bot_start_raw: float = 23.0
    u_pump_sum: float = 0.0
    u_valves_sum: dict[cc.ZoneKey, float] = dataclasses.field(
        default_factory=lambda: {zk: 0.0 for zk in cc.CANONICAL_ZONE_KEYS}
    )
    v_prim_sum: float = 0.0
    p_prim_sum: float = 0.0
    f_comp_sum: float = 0.0
    p_wp_el_sum: float = 0.0
    p_ac_el_sum: float = 0.0
    any_defrost: bool = False
    any_dhw_tank: bool = False
    any_internal_heater: bool = False

    @classmethod
    def started(cls, plant: SimulatedHousePlant) -> _TwinWindowAccum:
        """Creates a fresh 5-minute window anchored at current buffer temps."""
        return cls(
            t_buf_top_start_raw=(
                plant.t_buf_top_c - plant.buffer_offsets.buf_top_offset_c
            ),
            t_buf_bot_start_raw=(
                plant.t_buf_bot_c - plant.buffer_offsets.buf_bot_offset_c
            ),
        )

    def add_step(self, plant: SimulatedHousePlant, dt_s: float) -> None:
        if self.weight_s <= 0.0:
            self.t_buf_top_start_raw = (
                plant.t_buf_top_c - plant.buffer_offsets.buf_top_offset_c
            )
            self.t_buf_bot_start_raw = (
                plant.t_buf_bot_c - plant.buffer_offsets.buf_bot_offset_c
            )
        w = max(1.0, float(dt_s))
        self.weight_s += w
        if plant.pump_sec_on:
            self.u_pump_sum += w
        for zk in cc.CANONICAL_ZONE_KEYS:
            self.u_valves_sum[zk] += plant.valve_pos[zk] * w
        self.v_prim_sum += plant.v_prim_l_min * w
        self.p_prim_sum += plant.p_prim_th_w * w
        self.f_comp_sum += plant.wp_compressor_freq_hz * w
        self.p_wp_el_sum += plant.p_el_wp_w * w
        self.p_ac_el_sum += plant.p_el_ac_w * w
        self.any_defrost = self.any_defrost or plant.wp_defrosting
        self.any_dhw_tank = self.any_dhw_tank or (plant.wp_threeway_valve == "Tank")
        self.any_internal_heater = (
            self.any_internal_heater or plant.wp_internal_heater_on
        )

    def close_row(
        self,
        ts_utc: int,
        plant: SimulatedHousePlant,
        weather: WeatherPricePoint,
        system_mode: cc.SystemMode,
    ) -> dict[str, float | int]:
        n = max(1.0, self.weight_s)
        flags = 0
        if cc.ZoneKey.WK not in plant.stale_zones:
            flags |= const.FLAG_VALID_WK
        if cc.ZoneKey.KANTOOR not in plant.stale_zones:
            flags |= const.FLAG_VALID_KT
        if system_mode is not cc.SystemMode.AFWEZIG:
            flags |= const.FLAG_AANWEZIG
        if self.any_dhw_tank:
            flags |= const.FLAG_DHW_TANK
        if self.any_defrost:
            flags |= const.FLAG_DEFROST_WP
        if self.any_internal_heater:
            flags |= const.FLAG_INTERNAL_HEATER
        if (self.u_pump_sum / n) > 0.5:
            flags |= const.FLAG_PUMP_SEC_ON

        valve_duties = {
            ("u_eff_bg" if zk is cc.ZoneKey.WK else f"u_eff_{zk}"): (
                self.u_valves_sum[zk] / n
            )
            for zk in cc.CANONICAL_ZONE_KEYS
        }
        zone_temps = {
            f"t_air_{zk}_c": plant.zone_air_temp_measured(zk)
            for zk in cc.CANONICAL_ZONE_KEYS
        }
        return {
            "ts_utc": ts_utc,
            "flags": flags,
            **valve_duties,
            "u_pump_sec": self.u_pump_sum / n,
            **zone_temps,
            "v_prim_l_min": self.v_prim_sum / n,
            "t_wp_out_c": plant.wp_outlet_temp_c,
            "t_wp_in_c": plant.wp_inlet_temp_c,
            "p_prim_th_w": self.p_prim_sum / n,
            "f_comp_hz": self.f_comp_sum / n,
            "p_wp_raw_el_w": self.p_wp_el_sum / n,
            "t_buf_top_start_c": self.t_buf_top_start_raw,
            "t_buf_top_end_c": (
                plant.t_buf_top_c - plant.buffer_offsets.buf_top_offset_c
            ),
            "t_buf_bot_start_c": self.t_buf_bot_start_raw,
            "t_buf_bot_end_c": (
                plant.t_buf_bot_c - plant.buffer_offsets.buf_bot_offset_c
            ),
            "t_dhw_top_c": plant.t_dhw_top_c,
            "t_dhw_bot_c": plant.t_dhw_bot_c,
            "t_out_dak_c": weather.t_out_c,
            "rh_out_pct": weather.rh_out_pct,
            "v_wind_ms": weather.v_wind_ms,
            "p_pv_w": weather.p_pv_w,
            "p_pv_forecast_w": weather.p_pv_w,
            "epex_eur_kwh": weather.epex_eur_kwh,
            "screen_small_pos": 100.0,
            "screen_large_pos": 100.0,
            "p_el_ac_kt_w": self.p_ac_el_sum / n,
            "ac_mode_code": (
                const.AC_MODE_HEAT
                if plant.ac_hvac_mode == "heat"
                else const.AC_MODE_OFF
            ),
            "p_desk_kt_w": float("nan"),
            "pir_occ_kt": 0.0,
            "p_growlights_kt_w": 0.0,
            "t_bg_sup_c": float("nan"),
            "t_bg_ret_c": float("nan"),
            "t_floor_surf_meas_wk_c": float("nan"),
        }


@dataclasses.dataclass(slots=True)
class SimControl:
    """Mutable per-minute simulation control context for scenario hooks."""

    runtime: cc.RuntimePersistenceState
    epex_outage_active: bool = False
    clear_ac_override_once: bool = False
    force_replan: bool = False
    events: dict[str, Any] = dataclasses.field(default_factory=dict)


HookFn = Callable[
    [
        int,
        float,
        SimulatedHousePlant,
        hp_executor.HpExecutor,
        mhi_ac_guard.MhiAcGuard,
        SimControl,
    ],
    None,
]


@dataclasses.dataclass(slots=True)
class SimulationSummary:
    """Aggregated closed-loop KPIs, safety counters, and telemetry bounds."""

    strategy: str
    duration_days: float
    exec_ticks: int
    plan_ticks: int
    total_el_kwh: float
    total_wp_el_kwh: float
    total_ac_el_kwh: float
    total_sonoff_el_kwh: float
    total_cost_eur: float
    el_at_negative_epex_kwh: float
    weighted_epex_ct_kwh: float
    unweighted_epex_ct_kwh: float
    compressor_starts_total: int
    compressor_starts_per_day: float
    dhw_runs_started: int
    max_t_surface_wk_c: float
    max_t_flow_cv_c: float
    max_z1_target_cmd_c: int
    max_t_air_wk_c: float
    max_t_air_wk_overshoot_during_wp_c: float
    min_t_air_wk_c: float
    min_t_air_kt_c: float
    comfort_wk_pct: float
    comfort_active_pct: float
    kpi_snapshot: cc.KpiSnapshot
    defrost_events_triggered: int
    defrost_veto_violations: int
    pvc_overheat_violations: int
    sonoff_mutex_violations: int
    min_run_violations: int
    pump_deadhead_violations: int
    max_eeprom_writes_24h: int
    min_battery_soc_pct: float
    max_battery_soc_pct: float
    min_battery_kwh: float
    max_battery_kwh: float
    all_battery_finite: bool
    final_runtime: cc.RuntimePersistenceState
    events: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _LoopMetrics:
    """Mutable counters and safety trackers for `run_closed_loop_simulation`."""

    kpi_state: cc.KpiState = dataclasses.field(default_factory=cc.KpiState)
    exec_ticks: int = 0
    plan_ticks: int = 0
    total_wp_el_kwh: float = 0.0
    total_ac_el_kwh: float = 0.0
    total_sonoff_el_kwh: float = 0.0
    total_el_kwh: float = 0.0
    total_cost_eur: float = 0.0
    el_neg_epex_kwh: float = 0.0
    epex_sum: float = 0.0
    epex_count: int = 0
    max_t_surf_wk: float = -99.0
    max_t_flow_cv: float = -99.0
    max_z1_target_cmd: int = 0
    max_t_air_wk: float = -99.0
    max_t_air_wk_over_wp: float = -99.0
    min_t_air_wk: float = 99.0
    min_t_air_kt: float = 99.0
    comfort_wk_total_q: int = 0
    comfort_wk_ok_q: int = 0
    comfort_act_total_q: int = 0
    comfort_act_ok_q: int = 0
    defrost_veto_violations: int = 0
    pvc_overheat_violations: int = 0
    sonoff_mutex_violations: int = 0
    min_run_violations: int = 0
    pump_deadhead_violations: int = 0
    max_eeprom_24h: int = 0
    min_soc_pct: float = 999.0
    max_soc_pct: float = -999.0
    min_bat_kwh: float = 999.0
    max_bat_kwh: float = -999.0
    all_battery_finite: bool = True
    was_defrosting_prev: bool = False
    defrost_end_mono: float | None = None
    cv_started_mono: float | None = None
    outage_seen: bool = False


# ---------------------------------------------------------------------------
# Runtime Maintenance, Safety Verification & Closed-Loop Simulation Runner
# ---------------------------------------------------------------------------


def _remaining_slots(
    *, active: bool, anchor_utc: int | None, min_s: int, now_utc: int
) -> int:
    if not active or anchor_utc is None:
        return 0
    return math.ceil(max(0, min_s - max(0, now_utc - anchor_utc)) / DT_PLAN_S)


def _init_sim_events(events: dict[str, Any]) -> None:
    """Initializes diagnostic event keys on `SimControl.events`."""
    defaults: dict[str, Any] = {
        "dhw_actions": set(),
        "legionella_actions": set(),
        "fallback_horizon_ticks": 0,
        "flat_price_ticks": 0,
        "recovered_slim_after_outage": False,
        "stale_lockouts": set(),
        "verdeler_1e_lockout_seen": False,
        "kt_ac_stopped_on_stale": False,
        "guest_target_56_seen": False,
        "guest_target_restored_52_seen": False,
        "mhi_override_seen": False,
        "mhi_cmds_during_override": 0,
        "mhi_override_released": False,
        "vacation_preheat_wk_seen": False,
        "vacation_preheat_kt_ac_seen": False,
        "sonoff_deferred_dhw_ticks": 0,
        "sonoff_session_latched_seen": False,
    }
    for key, val in defaults.items():
        events.setdefault(key, val)


def _check_min_run_safety(
    metrics: _LoopMetrics,
    opts: cc.UserPlannerOptions,
    step_plan: cc.ActuatorStepPlan,
    tel: cc.ExecutionTelemetry,
    mono_now: float,
    prev_activity: cc.PrimaryActivity,
) -> None:
    """Checks non-PVC / non-external-Tank early CV stop against `min_run_s`."""
    if (
        prev_activity is not cc.PrimaryActivity.CV_HEATING
        and step_plan.primary_activity is cc.PrimaryActivity.CV_HEATING
        and prev_activity is not cc.PrimaryActivity.DEFROST_HOLD
    ):
        metrics.cv_started_mono = (
            mono_now - 120.0
            if prev_activity is cc.PrimaryActivity.CV_START_KICK
            else mono_now
        )
        return
    if (
        prev_activity is not cc.PrimaryActivity.CV_HEATING
        or step_plan.primary_activity
        in (
            cc.PrimaryActivity.CV_HEATING,
            cc.PrimaryActivity.DEFROST_HOLD,
        )
    ):
        return

    pvc_trip = (
        tel.t_surface_wk_c is not None and tel.t_surface_wk_c >= opts.max_surface_temp_c
    )
    ext_tank = tel.dhw.threeway_valve == "Tank"
    all_overheated = all(
        (ta := tel.t_air_by_zone.get(zk)) is not None
        and ta >= opts.zone_profiles[zk].comfort_temp_c + 1.5
        for zk, is_open in tel.valve_open_by_zone.items()
        if is_open
    )
    if (
        metrics.cv_started_mono is not None
        and (mono_now - metrics.cv_started_mono) < opts.min_run_s - 60.0
        and not pvc_trip
        and not ext_tank
        and not all_overheated
        and tel.heishamon_online
        and tel.wp_heating_mode == "direct"
        and not tel.wp_cooling_active
    ):
        metrics.min_run_violations += 1
    metrics.cv_started_mono = None


def _check_step_safety(
    metrics: _LoopMetrics,
    plant: SimulatedHousePlant,
    opts: cc.UserPlannerOptions,
    step_plan: cc.ActuatorStepPlan,
    tel: cc.ExecutionTelemetry,
    mono_now: float,
    prev_activity: cc.PrimaryActivity,
    t_surf_true: float,
) -> None:
    """Verifies all physical and executor safety invariants for one step."""
    metrics.max_eeprom_24h = max(metrics.max_eeprom_24h, step_plan.eeprom_writes_24h)
    if step_plan.wp_z1_target_cmd is not None:
        metrics.max_z1_target_cmd = max(
            metrics.max_z1_target_cmd, step_plan.wp_z1_target_cmd
        )

    # 1. Defrost + 300 s recovery veto check.
    if tel.wp_defrosting:
        metrics.was_defrosting_prev = True
        metrics.defrost_end_mono = None
    elif metrics.was_defrosting_prev:
        metrics.was_defrosting_prev = False
        metrics.defrost_end_mono = mono_now

    in_defrost_veto = tel.wp_defrosting or (
        metrics.defrost_end_mono is not None
        and (mono_now - metrics.defrost_end_mono)
        < hp_executor.DEFROST_RECOVERY_S - 1e-6
    )
    if in_defrost_veto and (
        step_plan.wp_z1_mode_cmd == "off"
        or any(val is False for val in step_plan.valve_cmds.values())
    ):
        metrics.defrost_veto_violations += 1

    # 2. Min-run guard check (non-PVC / non-external-Tank early stop).
    _check_min_run_safety(metrics, opts, step_plan, tel, mono_now, prev_activity)

    # 3. PVC surface and CV flow temperature limits.
    if t_surf_true > opts.max_surface_temp_c + 0.15:
        metrics.pvc_overheat_violations += 1
    if (
        plant.wp_threeway_valve == "Room"
        and plant.wp_compressor_freq_hz >= 15.0
        and plant.wp_outlet_temp_c > 35.5
    ):
        metrics.pvc_overheat_violations += 1

    # 4. Pump deadhead check (pump ON while zero valves physically open).
    if plant.pump_sec_on and not any(
        plant.valve_pos[zk] > 0.05 for zk in cc.CANONICAL_ZONE_KEYS
    ):
        metrics.pump_deadhead_violations += 1

    # 5. Sonoff hardware mutex check (external element XOR WP Tank/Heater).
    if plant.sonoff_heater_on and (
        plant.wp_threeway_valve == "Tank" or plant.wp_internal_heater_on
    ):
        metrics.sonoff_mutex_violations += 1

    # 6. Universal `DHW only` invariant: BetonBatterij must never write `Heat+DHW`.
    assert step_plan.wp_operating_mode_cmd != "heat_dhw", (
        "Executor emitted forbidden wp_operating_mode_cmd='heat_dhw'"
    )


class _ClosedLoopRunner:
    """Runs the unmodified twin, 15-min planner, and 1-min executor in closed loop."""

    def __init__(
        self,
        scenario: SimScenario,
        *,
        mode: cc.SystemMode,
        opts: cc.UserPlannerOptions,
        initial_away_started_utc: int | None,
        initial_vacation_return_utc: int | None,
    ) -> None:
        self.scenario = scenario
        self.mode = mode
        self.opts = opts
        t_start = scenario.t_start_utc

        self.plant = SimulatedHousePlant(
            initial_t_air_wk_c=scenario.initial_t_air_wk_c,
            initial_t_floor_wk_c=scenario.initial_t_floor_wk_c,
            initial_t_air_kt_c=scenario.initial_t_air_kt_c,
            initial_t_floor_kt_c=scenario.initial_t_floor_kt_c,
            initial_t_dhw_top_c=scenario.initial_t_dhw_top_c,
        )
        self.twin, self.acc = self._seed_digital_twin()

        runtime = cc.RuntimePersistenceState(
            active_control=True,
            mode=cc.ModeState(
                system_mode=mode,
                previous_non_away_mode=(
                    cc.SystemMode.SLIM if mode is cc.SystemMode.AFWEZIG else mode
                ),
                away_started_utc=initial_away_started_utc,
                vacation_return_utc=initial_vacation_return_utc,
            ),
            dhw=cc.DhwRuntimeState(
                last_legionella_60c_utc=(
                    t_start - scenario.initial_last_legionella_offset_s
                ),
                last_dhw_completed_utc=t_start - scenario.initial_last_dhw_offset_s,
            ),
            forecast_cache=refresh_forecast_cache(
                None, scenario, t_start, epex_outage=False
            ),
        )
        self.executor = hp_executor.HpExecutor(opts)
        self.mhi_guard = mhi_ac_guard.MhiAcGuard()
        self.twin_snap = self.twin.capture_planning_snapshot()
        self._refresh_twin_views()

        init_tel = self.plant.build_execution_telemetry(
            t_start,
            snap_wk=self.snap_wk,
            snap_kt=self.snap_kt,
            floor_proxies=self.floor_proxies,
        )
        self.executor.restore_from_persistence(
            runtime.execution, t_start, 0.0, live_telemetry=init_tel
        )

        self.ctrl = SimControl(runtime=runtime)
        _init_sim_events(self.ctrl.events)
        self.metrics = _LoopMetrics()
        self.last_plan_out: planning_pipeline.PlanningPipelineOutput | None = None

    def _seed_digital_twin(
        self,
    ) -> tuple[engine.DigitalTwinEngine, _TwinWindowAccum]:
        t_start = self.scenario.t_start_utc
        twin = engine.DigitalTwinEngine()
        w0 = self.scenario.points_by_ts[t_start]
        acc = _TwinWindowAccum.started(self.plant)
        acc.add_step(self.plant, float(DT_SIM_S))
        twin.process_5m_window(
            acc.close_row(t_start, self.plant, w0, self.mode), dt_s=300.0
        )
        twin.zone_runtime("wk").estimator.state = contracts.ThermalState(
            t_air_c=self.plant.state_wk.t_air_c,
            t_floor_c=self.plant.state_wk.t_floor_c,
            d_est_w=0.0,
        )
        twin.zone_runtime("kantoor").estimator.state = contracts.ThermalState(
            t_air_c=self.plant.state_kt.t_air_c,
            t_floor_c=self.plant.state_kt.t_floor_c,
            d_est_w=0.0,
        )
        twin.process_5m_window(
            acc.close_row(t_start, self.plant, w0, self.mode), dt_s=300.0
        )
        return twin, _TwinWindowAccum.started(self.plant)

    def _refresh_twin_views(self) -> None:
        self.snap_wk = self.twin_snap.get_zone_snapshot("wk")
        self.snap_kt = self.twin_snap.get_zone_snapshot("kantoor")
        self.floor_proxies = self.twin_snap.get_unmodeled_floor_proxies()

    def _run_planning_step(
        self, now_utc: int, weather: WeatherPricePoint, minute_idx: int
    ) -> None:
        self.ctrl.runtime = execution_helpers.prune_expired_runtime(
            self.ctrl.runtime, now_utc
        )
        updated_cache = refresh_forecast_cache(
            self.ctrl.runtime.forecast_cache,
            self.scenario,
            now_utc,
            epex_outage=self.ctrl.epex_outage_active,
        )
        self.ctrl.runtime = dataclasses.replace(
            self.ctrl.runtime, forecast_cache=updated_cache
        )

        wp_run = bool(
            self.executor.primary_activity
            in (cc.PrimaryActivity.CV_START_KICK, cc.PrimaryActivity.CV_HEATING)
            or self.ctrl.runtime.execution.wp_currently_running
        )
        prev_plan = self.last_plan_out
        pipe_in = planning_pipeline.PlanningPipelineInput(
            now_utc=now_utc,
            twin=self.twin_snap,
            runtime=self.ctrl.runtime,
            options=self.opts,
            live_zones=self.plant.build_live_zones(),
            dhw_live=self.plant.build_dhw_live(),
            t_out_live_c=self.scenario.points_by_ts[
                forecast_bridge.align_to_quarter_utc(now_utc)
            ].t_out_c,
            t_buf_top_cal_c=self.plant.t_buf_top_c,
            wp_cooling_active=False,
            wp_cv_running_now=wp_run,
            active_cv_t_sup_c=(
                self.plant.wp_z1_target_temp_c
                if self.plant.heishamon_online
                else self.ctrl.runtime.execution.last_z1_target_c
            ),
            remaining_min_run_slots=_remaining_slots(
                active=wp_run,
                anchor_utc=self.ctrl.runtime.execution.run_started_utc,
                min_s=self.opts.min_run_s,
                now_utc=now_utc,
            ),
            remaining_min_off_slots=_remaining_slots(
                active=not wp_run,
                anchor_utc=self.ctrl.runtime.execution.run_stopped_utc,
                min_s=self.opts.min_off_s,
                now_utc=now_utc,
            ),
            ac_defrosting=self.plant.ac_defrosting,
            was_solo_active=(
                dict(prev_plan.solo_active_zones) if prev_plan is not None else {}
            ),
            prev_office_intent=(
                prev_plan.office_intent if prev_plan is not None else None
            ),
            previous_plan=prev_plan.day_plan if prev_plan is not None else None,
            previous_dhw_plan=prev_plan.dhw_plan if prev_plan is not None else None,
            bypass_hysteresis=self.ctrl.force_replan,
            ac_available=self.plant.ac_available,
        )
        plan_out = planning_pipeline.run_planning_pipeline(pipe_in)
        self.ctrl.force_replan = False
        self.last_plan_out = plan_out
        self.metrics.plan_ticks += 1

        next_ov = dataclasses.replace(
            self.ctrl.runtime.overrides,
            hybrid_last_fan_mode=(
                plan_out.office_intent.fan_mode
                if plan_out.office_intent.hvac_mode == "heat"
                else self.ctrl.runtime.overrides.hybrid_last_fan_mode
            ),
        )
        next_dhw = dataclasses.replace(
            self.ctrl.runtime.dhw,
            saved_dhw_target_c=plan_out.guests_dhw_resolution.saved_dhw_target_c,
        )
        self.ctrl.runtime = dataclasses.replace(
            self.ctrl.runtime, overrides=next_ov, dhw=next_dhw
        )
        self._record_planning_diagnostics(plan_out, weather, minute_idx)

    def _record_planning_diagnostics(
        self,
        plan_out: planning_pipeline.PlanningPipelineOutput,
        weather: WeatherPricePoint,
        minute_idx: int,
    ) -> None:
        bat = plan_out.battery_charge
        if not (
            math.isfinite(bat.soc_pct)
            and math.isfinite(bat.usable_kwh)
            and math.isfinite(bat.max_usable_kwh)
        ):
            self.metrics.all_battery_finite = False
        self.metrics.min_soc_pct = min(self.metrics.min_soc_pct, bat.soc_pct)
        self.metrics.max_soc_pct = max(self.metrics.max_soc_pct, bat.soc_pct)
        self.metrics.min_bat_kwh = min(self.metrics.min_bat_kwh, bat.usable_kwh)
        self.metrics.max_bat_kwh = max(self.metrics.max_bat_kwh, bat.usable_kwh)

        events = self.ctrl.events
        events["dhw_actions"].add(plan_out.dhw_plan.action)
        events["legionella_actions"].add(plan_out.legionella_plan.action)
        if plan_out.horizon.quality is cc.ForecastQuality.FALLBACK:
            events["fallback_horizon_ticks"] += 1
            self.metrics.outage_seen = True
        elif (
            self.metrics.outage_seen
            and not self.ctrl.epex_outage_active
            and plan_out.mode.effective_mode is cc.SystemMode.SLIM
            and plan_out.horizon.has_live_epex_prices
        ):
            events["recovered_slim_after_outage"] = True
        if not plan_out.horizon.has_live_epex_prices:
            events["flat_price_ticks"] += 1

        for zk, dem in plan_out.zone_demands.items():
            if isinstance(dem, cc.SensorLockout):
                events["stale_lockouts"].add((zk, dem.reason))
            elif (
                zk is cc.ZoneKey.WK
                and isinstance(dem, cc.ActiveTarget)
                and dem.source is cc.SetpointSource.AWAY
                and (wk_i := plan_out.control_intent.zone_intents.get(zk)) is not None
                and wk_i.valve_open
                and wk_i.kind is cc.ValveIntentKind.PREHEAT_EPEX
            ):
                events["vacation_preheat_wk_seen"] = True
        if (
            plan_out.office_intent.mode is cc.OfficeMode.AC_PREHEAT
            and isinstance(
                kt_d := plan_out.zone_demands.get(cc.ZoneKey.KANTOOR), cc.ActiveTarget
            )
            and kt_d.source is cc.SetpointSource.AWAY
        ):
            events["vacation_preheat_kt_ac_seen"] = True

        if self.plant.offline_manifolds == {"verdeler_1e"} and all(
            isinstance(plan_out.zone_demands[z], cc.SensorLockout)
            and plan_out.control_intent.zone_intents[z].kind
            is cc.ValveIntentKind.STALE_LOCKOUT
            and not plan_out.control_intent.zone_intents[z].valve_open
            for z in _VERDELER_1E_ZONES
        ):
            events["verdeler_1e_lockout_seen"] = True

        if (minute_idx % 15) == 0:
            self._sample_quarter_comfort(weather, plan_out)

    def _sample_quarter_comfort(
        self,
        weather: WeatherPricePoint,
        plan_out: planning_pipeline.PlanningPipelineOutput,
    ) -> None:
        self.metrics.epex_sum += weather.epex_eur_kwh
        self.metrics.epex_count += 1
        wk_dem = plan_out.zone_demands.get(cc.ZoneKey.WK)
        if (
            isinstance(wk_dem, cc.ActiveTarget)
            and wk_dem.source in _ACTIVE_COMFORT_SOURCES
        ):
            self.metrics.comfort_wk_total_q += 1
            if self.plant.state_wk.t_air_c >= wk_dem.t_set_c - 0.5:
                self.metrics.comfort_wk_ok_q += 1
        for zk, dem in plan_out.zone_demands.items():
            if (
                isinstance(dem, cc.ActiveTarget)
                and dem.source in _ACTIVE_COMFORT_SOURCES
            ):
                self.metrics.comfort_act_total_q += 1
                if self.plant.zone_air_temp_true(zk) >= dem.t_set_c - 0.5:
                    self.metrics.comfort_act_ok_q += 1

    def _execute_domain_tick(
        self,
        *,
        dhw_rt: cc.DhwRuntimeState,
        eff_intent: cc.ControlIntent,
        dhw_target_c: float,
        now_utc: int,
        mono_s: float,
        dt_s: float,
    ) -> execution_pipeline.DomainExecutionResult:
        tel = self.plant.build_execution_telemetry(
            now_utc,
            snap_wk=self.snap_wk,
            snap_kt=self.snap_kt,
            floor_proxies=self.floor_proxies,
        )
        prev_activity = self.executor.primary_activity
        exec_res = execution_pipeline.step_domain_execution(
            self.executor,
            self.mhi_guard,
            dhw_rt,
            eff_intent,
            tel,
            self.opts,
            now_utc,
            mono_s,
            buffer_offsets=self.plant.buffer_offsets,
            dhw_target_c=dhw_target_c,
            dt_s=dt_s,
        )
        self.ctrl.runtime = dataclasses.replace(
            self.ctrl.runtime,
            dhw=exec_res.dhw_runtime,
            execution=exec_res.execution_state,
            overrides=dataclasses.replace(
                self.ctrl.runtime.overrides,
                mhi_override_until_utc=exec_res.mhi_override_until_utc,
                mhi_last_sent_cmd=exec_res.mhi_last_sent_cmd,
            ),
        )
        self.plant.apply_step_plan(exec_res.step_plan)
        _check_step_safety(
            self.metrics,
            self.plant,
            self.opts,
            exec_res.step_plan,
            tel,
            mono_s,
            prev_activity,
            self.plant.true_surface_wk_c(),
        )
        return exec_res

    def _run_execution_step(
        self, weather: WeatherPricePoint, now_utc: int, mono_s: float
    ) -> None:
        assert self.last_plan_out is not None
        self.ctrl.runtime = execution_helpers.prune_expired_runtime(
            self.ctrl.runtime, now_utc
        )
        guests_dhw = dhw_planner.resolve_guests_dhw_target(
            self.plant.build_dhw_live(),
            guests_active=self.ctrl.runtime.mode.guests_active,
            guests_until_utc=self.ctrl.runtime.mode.guests_until_utc,
            saved_dhw_target_c=self.ctrl.runtime.dhw.saved_dhw_target_c,
            options=self.opts,
            now_utc=now_utc,
        )
        clear_ac_now = self.ctrl.clear_ac_override_once
        self.ctrl.clear_ac_override_once = False
        eff_intent = execution_helpers.patch_1m_intent(
            self.last_plan_out.control_intent,
            self.last_plan_out.mode,
            self.plant.build_watchdog_result(),
            guests_dhw.pending_target_write_c,
            clear_ac_now=clear_ac_now,
            live_ac_mode=self.plant.ac_hvac_mode if self.plant.ac_available else None,
        )

        exec_res = self._execute_domain_tick(
            dhw_rt=dataclasses.replace(
                self.ctrl.runtime.dhw, saved_dhw_target_c=guests_dhw.saved_dhw_target_c
            ),
            eff_intent=eff_intent,
            dhw_target_c=guests_dhw.effective_target_c,
            now_utc=now_utc,
            mono_s=mono_s,
            dt_s=float(DT_SIM_S),
        )
        self.metrics.exec_ticks += 1

        events = self.ctrl.events
        if exec_res.sonoff_result.defer_planned_dhw:
            events["sonoff_deferred_dhw_ticks"] += 1
        if exec_res.dhw_runtime.legionella_session_latched:
            events["sonoff_session_latched_seen"] = True
        if exec_res.mhi_result.override_active:
            events["mhi_override_seen"] = True
            if exec_res.mhi_result.command is not None:
                events["mhi_cmds_during_override"] += 1
        elif events["mhi_override_seen"]:
            events["mhi_override_released"] = True
        if (
            cc.ZoneKey.KANTOOR in self.plant.stale_zones
            and self.plant.ac_hvac_mode == "off"
        ):
            events["kt_ac_stopped_on_stale"] = True
        if self.plant.wp_dhw_target_temp_c == 56:
            events["guest_target_56_seen"] = True
        elif events["guest_target_56_seen"] and self.plant.wp_dhw_target_temp_c == 52:
            events["guest_target_restored_52_seen"] = True

        # Handle exact 5 s pump-stop drain follow-up tick when requested.
        follow_s = exec_res.step_plan.follow_up_delay_s
        mode_now = self.ctrl.runtime.mode.system_mode
        guests_now = self.ctrl.runtime.mode.guests_active
        if follow_s is not None and 0.0 < follow_s < float(DT_SIM_S):
            self.plant.step(
                ts_utc=now_utc,
                dt_s=follow_s,
                weather=weather,
                system_mode=mode_now,
                guests_active=guests_now,
            )
            self._execute_domain_tick(
                dhw_rt=self.ctrl.runtime.dhw,
                eff_intent=eff_intent,
                dhw_target_c=guests_dhw.effective_target_c,
                now_utc=now_utc + round(follow_s),
                mono_s=mono_s + follow_s,
                dt_s=follow_s,
            )
            self.plant.step(
                ts_utc=now_utc + round(follow_s),
                dt_s=float(DT_SIM_S) - follow_s,
                weather=weather,
                system_mode=mode_now,
                guests_active=guests_now,
            )
        else:
            self.plant.step(
                ts_utc=now_utc,
                dt_s=float(DT_SIM_S),
                weather=weather,
                system_mode=mode_now,
                guests_active=guests_now,
            )

    def _record_minute_accounting(
        self, weather: WeatherPricePoint, now_utc: int
    ) -> None:
        assert self.last_plan_out is not None
        dt_h = float(DT_SIM_S) / 3600.0
        e_wp_kwh = (self.plant.p_el_wp_w + self.plant.p_el_pump_w) * dt_h / 1000.0
        e_ac_kwh = self.plant.p_el_ac_w * dt_h / 1000.0
        e_son_kwh = self.plant.p_el_sonoff_w * dt_h / 1000.0
        e_tot_kwh = e_wp_kwh + e_ac_kwh + e_son_kwh

        m = self.metrics
        m.total_wp_el_kwh += e_wp_kwh
        m.total_ac_el_kwh += e_ac_kwh
        m.total_sonoff_el_kwh += e_son_kwh
        m.total_el_kwh += e_tot_kwh
        m.total_cost_eur += e_tot_kwh * weather.epex_eur_kwh
        if weather.epex_eur_kwh < 0.0:
            m.el_neg_epex_kwh += e_wp_kwh + e_ac_kwh

        in_band: dict[cc.ZoneKey, bool] = {}
        is_heat = self.last_plan_out.mode.effective_mode is cc.SystemMode.SLIM
        if is_heat:
            for zk, dem in self.last_plan_out.zone_demands.items():
                if (
                    isinstance(dem, cc.ActiveTarget)
                    and dem.source in _ACTIVE_COMFORT_SOURCES
                    and zk not in self.plant.stale_zones
                ):
                    ta = self.plant.zone_air_temp_true(zk)
                    in_band[zk] = (
                        dem.t_set_c - kpi_tracker.COMFORT_LOWER_TOL_C - 1e-9
                        <= ta
                        <= dem.t_set_c + kpi_tracker.COMFORT_UPPER_TOL_C + 1e-9
                    )
        m.kpi_state = kpi_tracker.update_kpi_state(
            m.kpi_state,
            now_utc=now_utc,
            dt_s=float(DT_SIM_S),
            p_kaal_eur_kwh=weather.epex_eur_kwh,
            wp_power_el_w=self.plant.p_el_wp_w + self.plant.p_el_pump_w,
            ac_power_el_w=self.plant.p_el_ac_w,
            sonoff_power_w=self.plant.p_el_sonoff_w,
            wp_ops_counter=self.plant.wp_ops_counter,
            active_zone_in_band=in_band,
            is_heating_mode=is_heat,
        )

        m.max_t_surf_wk = max(m.max_t_surf_wk, self.plant.true_surface_wk_c())
        if (
            self.plant.wp_threeway_valve == "Room"
            and self.plant.wp_compressor_freq_hz >= 15.0
        ):
            m.max_t_flow_cv = max(m.max_t_flow_cv, self.plant.wp_outlet_temp_c)
            anchor_wk = self.opts.zone_profiles[cc.ZoneKey.WK].comfort_temp_c
            m.max_t_air_wk_over_wp = max(
                m.max_t_air_wk_over_wp, self.plant.state_wk.t_air_c - anchor_wk
            )
        m.max_t_air_wk = max(m.max_t_air_wk, self.plant.state_wk.t_air_c)
        m.min_t_air_wk = min(m.min_t_air_wk, self.plant.state_wk.t_air_c)
        m.min_t_air_kt = min(m.min_t_air_kt, self.plant.state_kt.t_air_c)

    def _build_summary(self) -> SimulationSummary:
        self.ctrl.events["final_plant_t_air_wk_c"] = self.plant.state_wk.t_air_c
        self.ctrl.events["final_plant_t_air_kt_c"] = self.plant.state_kt.t_air_c
        self.ctrl.events["final_plant_t_dhw_top_c"] = self.plant.t_dhw_top_c
        self.ctrl.events["final_plant_wp_dhw_target_c"] = (
            self.plant.wp_dhw_target_temp_c
        )
        self.ctrl.events["final_plant_ac_mode"] = self.plant.ac_hvac_mode

        m = self.metrics
        duration_days = self.scenario.duration_minutes / 1440.0
        unweighted_ct = (m.epex_sum / m.epex_count) * 100.0 if m.epex_count > 0 else 0.0
        weighted_ct = (
            (m.total_cost_eur / m.total_el_kwh) * 100.0 if m.total_el_kwh > 0.0 else 0.0
        )
        comfort_wk_pct = (
            (m.comfort_wk_ok_q / m.comfort_wk_total_q) * 100.0
            if m.comfort_wk_total_q > 0
            else 100.0
        )
        comfort_act_pct = (
            (m.comfort_act_ok_q / m.comfort_act_total_q) * 100.0
            if m.comfort_act_total_q > 0
            else 100.0
        )
        return SimulationSummary(
            strategy=f"{self.mode}:{self.opts.optimization_goal}",
            duration_days=duration_days,
            exec_ticks=m.exec_ticks,
            plan_ticks=m.plan_ticks,
            total_el_kwh=m.total_el_kwh,
            total_wp_el_kwh=m.total_wp_el_kwh,
            total_ac_el_kwh=m.total_ac_el_kwh,
            total_sonoff_el_kwh=m.total_sonoff_el_kwh,
            total_cost_eur=m.total_cost_eur,
            el_at_negative_epex_kwh=m.el_neg_epex_kwh,
            weighted_epex_ct_kwh=weighted_ct,
            unweighted_epex_ct_kwh=unweighted_ct,
            compressor_starts_total=self.plant.compressor_starts,
            compressor_starts_per_day=self.plant.compressor_starts / duration_days,
            dhw_runs_started=self.plant.dhw_runs_started,
            max_t_surface_wk_c=m.max_t_surf_wk,
            max_t_flow_cv_c=m.max_t_flow_cv,
            max_z1_target_cmd_c=m.max_z1_target_cmd,
            max_t_air_wk_c=m.max_t_air_wk,
            max_t_air_wk_overshoot_during_wp_c=m.max_t_air_wk_over_wp,
            min_t_air_wk_c=m.min_t_air_wk,
            min_t_air_kt_c=m.min_t_air_kt,
            comfort_wk_pct=comfort_wk_pct,
            comfort_active_pct=comfort_act_pct,
            kpi_snapshot=kpi_tracker.build_kpi_snapshot(
                m.kpi_state, is_heating_mode=(self.mode is cc.SystemMode.SLIM)
            ),
            defrost_events_triggered=self.plant.defrost_events_triggered,
            defrost_veto_violations=m.defrost_veto_violations,
            pvc_overheat_violations=m.pvc_overheat_violations,
            sonoff_mutex_violations=m.sonoff_mutex_violations,
            min_run_violations=m.min_run_violations,
            pump_deadhead_violations=m.pump_deadhead_violations,
            max_eeprom_writes_24h=m.max_eeprom_24h,
            min_battery_soc_pct=m.min_soc_pct,
            max_battery_soc_pct=m.max_soc_pct,
            min_battery_kwh=m.min_bat_kwh,
            max_battery_kwh=m.max_bat_kwh,
            all_battery_finite=m.all_battery_finite,
            final_runtime=self.ctrl.runtime,
            events=self.ctrl.events,
        )

    def run(self, minute_hook: HookFn | None = None) -> SimulationSummary:
        """Executes the full closed-loop simulation and returns KPI summary."""
        t_start = self.scenario.t_start_utc
        for minute_idx in range(self.scenario.duration_minutes):
            now_utc = t_start + minute_idx * DT_SIM_S
            mono_s = float(minute_idx * DT_SIM_S)
            weather = self.scenario.points_by_ts[
                forecast_bridge.align_to_quarter_utc(now_utc)
            ]

            if minute_hook is not None:
                minute_hook(
                    now_utc,
                    mono_s,
                    self.plant,
                    self.executor,
                    self.mhi_guard,
                    self.ctrl,
                )

            if minute_idx > 0 and (minute_idx % 5) == 0:
                raw_row = self.acc.close_row(
                    now_utc, self.plant, weather, self.ctrl.runtime.mode.system_mode
                )
                self.twin.process_5m_window(
                    raw_row,
                    stale_wk=(cc.ZoneKey.WK in self.plant.stale_zones),
                    stale_kt=(cc.ZoneKey.KANTOOR in self.plant.stale_zones),
                    dt_s=float(DT_TWIN_S),
                )
                self.acc = _TwinWindowAccum.started(self.plant)
                self.twin_snap = self.twin.capture_planning_snapshot()
                self._refresh_twin_views()

            if (minute_idx % 15) == 0 or self.ctrl.force_replan:
                self._run_planning_step(now_utc, weather, minute_idx)

            self._run_execution_step(weather, now_utc, mono_s)
            self.acc.add_step(self.plant, float(DT_SIM_S))
            self._record_minute_accounting(weather, now_utc)

        return self._build_summary()


def run_closed_loop_simulation(
    scenario: SimScenario,
    *,
    mode: cc.SystemMode = cc.SystemMode.SLIM,
    optimization_goal: cc.OptimizationGoal = cc.OptimizationGoal.EPEX,
    options: cc.UserPlannerOptions | None = None,
    minute_hook: HookFn | None = None,
    initial_away_started_utc: int | None = None,
    initial_vacation_return_utc: int | None = None,
) -> SimulationSummary:
    """Runs unmodified digital twin, planner, and executor in closed loop."""
    opts = (
        dataclasses.replace(options, optimization_goal=optimization_goal)
        if options is not None
        else cc.UserPlannerOptions(optimization_goal=optimization_goal)
    )
    return _ClosedLoopRunner(
        scenario,
        mode=mode,
        opts=opts,
        initial_away_started_utc=initial_away_started_utc,
        initial_vacation_return_utc=initial_vacation_return_utc,
    ).run(minute_hook=minute_hook)
