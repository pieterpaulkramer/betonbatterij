"""Offline closed-loop simulator tests for BetonBatterij Layer 1 + Layer 2a.

Drives the genuine, completely unmodified Layer 1 (`DigitalTwinEngine`) and
Layer 2a (`planning_pipeline.run_planning_pipeline`,
`planning_pipeline.step_domain_execution`,
`HpExecutionFSM`, `SonoffGuard`, `MhiAcGuard`, `BlockEvaluator`, `DhwPlanner`,
`ZoneArbiter`, `HybridOfficeController`, `ModeController`, `ForecastBridge`,
`ScheduleProjection`, `KpiTracker`) against a deterministic pure-Python
physical house and heat-pump plant (`SimulatedHousePlant`).

Non-negotiable verification invariants:
- ZERO monkeypatches on any production module, class, or function.
- ZERO skipped `HpExecutionFSM.step()` ticks: every simulated minute runs the
  real 1-minute execution pipeline (plus 5 s `PUMP_STOP_DRAIN` follow-up),
  every 5 minutes updates `DigitalTwinEngine.process_5m_window()`, and every
  15 minutes runs the full `run_planning_pipeline()`.
- Covers:
  1. Week 1 — Cold winter `EPEX` vs. `kWh` (`OptimizationGoal`) benchmark
     (`>= 12%` EPEX saving, `>= 92%` occupied comfort in `wk`, `<= 4.0`
     starts/day, `0` safety violations, finite bounded battery telemetry).
  2. Week 2 — Shoulder / negative EPEX / Solar Veto / external `65 °C` Sonoff
     boost (`skip_already_hot`), plus live 2-phase Sonoff mutex (P0-3) and
     `62 °C` thermal session-latch (P0-4).
  3. Week 3 — Faults, outages & life events: 28-hour EPEX outage (P0-6),
     stale/frozen `kantoor` sensor (P0-10), offline `verdeler_1e`, cooking
     spike during min-run, MHI IR override & 23:00 release (P1-6a/b),
     `Logees` guest mode `52 -> 56 -> 52 °C` (P0-11), `-8 °C` Away frost guard
     never deferred by Sink-Gate (P0-8), and vacation return preheating both
     `wk` and `kantoor` (`AC_PREHEAT`, P1-4d).
  4. Live MHI IR-override release (`clear_ac_override=True`): explicit override
     clear releases immediately without re-latching (P1-6a).
"""

from __future__ import annotations

import dataclasses
import datetime
import math
import time
from collections.abc import Callable, Mapping
from typing import Any, Literal

from custom_components.betonbatterij import const
from custom_components.betonbatterij.domain import (
    block_evaluator,
    contracts,
    cop_model,
    dhw_planner,
    engine,
    forecast_bridge,
    hp_execution_fsm,
    hybrid_office,
    hydraulics,
    kpi_tracker,
    mhi_ac_guard,
    mode_controller,
    planning_pipeline,
    priors,
    solar_weather,
    time_utils,
    zoh_kalman,
    zone_arbiter,
)
from custom_components.betonbatterij.domain import layer2_contracts as l2

# ---------------------------------------------------------------------------
# Canonical physical & schedule constants (100% HACS-neutral, zero PII)
# ---------------------------------------------------------------------------

SECONDS_PER_DAY: int = 86_400
DT_SIM_S: int = 60
DT_TWIN_S: int = 300
DT_PLAN_S: int = l2.DT_PLAN_S  # 900 s (15 min)
_DHW_R410A_KNEE_C: float = 51.0

_WEEKDAYS: tuple[int, ...] = (0, 1, 2, 3, 4)
_ALL_DAYS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)

CANONICAL_SCHEDULES: dict[str, l2.WeeklySchedule] = {
    "schedule.woonkamer": l2.WeeklySchedule(
        days={d: (l2.TimeBlock(420, 1350),) for d in _ALL_DAYS}
    ),
    "schedule.werkkamer_1e_werktijden": l2.WeeklySchedule(
        days={d: (l2.TimeBlock(510, 1050),) for d in _WEEKDAYS}
    ),
    "schedule.kantoor_werktijden": l2.WeeklySchedule(
        days={d: (l2.TimeBlock(510, 1050),) for d in _WEEKDAYS}
    ),
}

_ACTIVE_COMFORT_SOURCES: frozenset[l2.SetpointSource] = frozenset(
    {
        l2.SetpointSource.SCHEDULE_ACTIVE,
        l2.SetpointSource.FIXED_COMFORT,
        l2.SetpointSource.GUESTS,
        l2.SetpointSource.OVERRIDE,
        l2.SetpointSource.BOOST,
        l2.SetpointSource.VACATION_PREHEAT,
    }
)

# Physical 1-node room parameters for the 7 non-2R2C heated zones:
# (c_air_wh_k, h_loss_out_w_k, h_house_w_k).
_UPPER_ROOM_PHYSICS: dict[l2.ZoneKey, tuple[float, float, float]] = {
    l2.ZoneKey.SLAAPKAMER: (240.0, 7.0, 32.0),
    l2.ZoneKey.BADKAMER: (120.0, 4.5, 26.0),
    l2.ZoneKey.WERKKAMER_1E: (180.0, 5.5, 28.0),
    l2.ZoneKey.KAMER_1E_MIDDEN: (180.0, 4.5, 30.0),
    l2.ZoneKey.KAMER_1E_ZUID: (180.0, 5.5, 28.0),
    l2.ZoneKey.BADKAMER_BOVEN: (120.0, 4.5, 26.0),
    l2.ZoneKey.LOGEERKAMER: (210.0, 5.5, 28.0),
}

_UPPER_ROOM_SPECS: tuple[
    tuple[l2.ZoneKey, str, float, float, float, float, float, float, bool], ...
] = tuple(
    (
        zk,
        str(zk),
        c_air_z,
        h_out_z,
        h_int_z,
        priors.UNMODELED_GROUP_THERMAL_PROPS[str(zk)][0],
        1000.0 / priors.UNMODELED_GROUP_THERMAL_PROPS[str(zk)][1],
        (
            1.0 - priors.BETA_DOWN_1E_LEAK
            if zk
            in (
                l2.ZoneKey.SLAAPKAMER,
                l2.ZoneKey.WERKKAMER_1E,
                l2.ZoneKey.KAMER_1E_ZUID,
            )
            else 1.0
        ),
        zk in (l2.ZoneKey.KAMER_1E_ZUID, l2.ZoneKey.WERKKAMER_1E),
    )
    for zk, (c_air_z, h_out_z, h_int_z) in _UPPER_ROOM_PHYSICS.items()
)

_GANG_C_WH_K, _GANG_R_K_KW = priors.UNMODELED_GROUP_THERMAL_PROPS["gang"]
_GANG_H_W_K: float = 1000.0 / _GANG_R_K_KW


# ---------------------------------------------------------------------------
# Scenario Weather, Solar & EPEX Generator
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
    """Multi-day + 48 h lookahead deterministic exogenous scenario."""

    name: str
    t_start_utc: int
    duration_minutes: int
    points_by_ts: Mapping[int, WeatherPricePoint]
    epex_all: Mapping[int, float]
    weather_anchors_all: tuple[l2.WeatherAnchor, ...]
    solar_hourly_wh_all: Mapping[int, float]
    schedules: Mapping[str, l2.WeeklySchedule]
    initial_last_legionella_offset_s: int = 2 * SECONDS_PER_DAY
    initial_last_dhw_offset_s: int = 16 * 3600
    initial_t_air_wk_c: float = 19.3
    initial_t_floor_wk_c: float = 21.8
    initial_t_air_kt_c: float = 16.8
    initial_t_floor_kt_c: float = 17.5
    initial_t_dhw_top_c: float = 48.0


def _clear_sky_pv_w(ts_utc: int, cloud_cover_frac: float, local_hour: int) -> float:
    """Computes realistic PV AC output [W] from NOAA geometry & cloud cover."""
    if local_hour < 5 or local_hour >= 22:
        return 0.0
    return forecast_bridge.kasten_czeplak_pv_fallback_w(
        ts_mid_utc=ts_utc + forecast_bridge.HALF_SLOT_S,
        cloud_cover_frac=cloud_cover_frac,
        lat_deg=priors.LATITUDE_DEG,
        lon_deg=priors.LONGITUDE_DEG,
    )


def _build_scenario(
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
        start_local_date.year,
        start_local_date.month,
        start_local_date.day,
        0,
        0,
    )
    total_hours = duration_hours + 48
    total_slots = total_hours * 4
    points_by_ts: dict[int, WeatherPricePoint] = {}
    epex_all: dict[int, float] = {}
    weather_anchors: list[l2.WeatherAnchor] = []
    solar_hourly_wh: dict[int, float] = {}

    for k in range(total_slots):
        ts_k = t_start + k * DT_PLAN_S
        local_dt = time_utils.utc_to_local_dt(ts_k)
        day_float = (ts_k - t_start) / float(SECONDS_PER_DAY)
        raw_pt = point_fn(ts_k, local_dt, day_float)
        if 5 <= local_dt.hour < 22 and raw_pt.p_pv_w > 0.0:
            i_sol_wk, i_sol_kt, _, _ = solar_weather.project_solar_irradiance(
                ts_utc=ts_k + forecast_bridge.HALF_SLOT_S,
                p_pv_w=raw_pt.p_pv_w,
                p_pv_forecast_w=raw_pt.p_pv_w,
                epex_eur_kwh=0.20,
                screen_small_pos=100.0,
                screen_large_pos=100.0,
                pv_stale=False,
                lat_deg=priors.LATITUDE_DEG,
                lon_deg=priors.LONGITUDE_DEG,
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
                l2.WeatherAnchor(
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
    """Week 1: Cold winter (`-4..+3 °C`, `88-92%` RH, EPEX `0.04..0.32`)."""

    def _pt(
        ts_utc: int, local_dt: datetime.datetime, day_float: float
    ) -> WeatherPricePoint:
        hour_f = local_dt.hour + local_dt.minute / 60.0
        day_idx = math.floor(day_float)
        day_bias = -0.6 + 0.35 * math.sin(2.0 * math.pi * day_idx / 7.0)
        t_out = max(
            -4.0,
            min(
                3.0,
                day_bias - 2.9 * math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0),
            ),
        )
        rh_out = 89.0 + 3.0 * math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0)
        cloud = 0.85
        p_pv = min(350.0, _clear_sky_pv_w(ts_utc, cloud, local_dt.hour))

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

    return _build_scenario(
        name="week1_cold_winter",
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
    duration_days: int = 2, *, clear_sky_day0: bool = True
) -> SimScenario:
    """Week 2: Shoulder days with sunny Solar Veto & `-0.08 €/kWh` EPEX."""

    def _pt(
        ts_utc: int, local_dt: datetime.datetime, day_float: float
    ) -> WeatherPricePoint:
        hour_f = local_dt.hour + local_dt.minute / 60.0
        day_idx = math.floor(day_float)
        sunny_day = clear_sky_day0 and day_idx == 0
        t_mean = 9.0 if sunny_day else 7.6
        t_amp = 4.2 if sunny_day else 3.2
        t_out = t_mean - t_amp * math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0)
        rh_out = 72.0 + 6.0 * math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0)
        cloud = 0.05 if sunny_day else (0.35 if day_idx == 1 else 0.75)
        p_pv = _clear_sky_pv_w(ts_utc, cloud, local_dt.hour)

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

    return _build_scenario(
        name="week2_shoulder_neg_epex_solar",
        start_local_date=datetime.date(2025, 4, 7),  # Monday CEST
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
    """Week 3: Cold winter period for sequential faults & life events."""

    def _pt(
        ts_utc: int, local_dt: datetime.datetime, day_float: float
    ) -> WeatherPricePoint:
        del day_float
        hour_f = local_dt.hour + local_dt.minute / 60.0
        t_out = 0.2 - 2.4 * math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0)
        rh_out = 88.0 + 3.0 * math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0)
        cloud = 0.80
        p_pv = min(450.0, _clear_sky_pv_w(ts_utc, cloud, local_dt.hour))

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
            t_out_c=t_out,
            rh_out_pct=rh_out,
            v_wind_ms=3.2,
            cloud_cover_frac=cloud,
            p_pv_w=p_pv,
            epex_eur_kwh=epex,
        )

    return _build_scenario(
        name="week3_faults_and_life",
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
        ts_utc: int, local_dt: datetime.datetime, day_float: float
    ) -> WeatherPricePoint:
        del day_float
        hour_f = local_dt.hour + local_dt.minute / 60.0
        t_out = -8.0 - 0.8 * math.cos(2.0 * math.pi * (hour_f - 4.0) / 24.0)
        rh_out = 78.0
        cloud = 0.75
        p_pv = min(350.0, _clear_sky_pv_w(ts_utc, cloud, local_dt.hour))
        epex = (
            0.08 if 1.0 <= hour_f < 5.0 else (0.28 if 17.0 <= hour_f < 21.0 else 0.16)
        )
        return WeatherPricePoint(
            ts_utc=ts_utc,
            t_out_c=t_out,
            rh_out_pct=rh_out,
            v_wind_ms=3.5,
            cloud_cover_frac=cloud,
            p_pv_w=p_pv,
            epex_eur_kwh=epex,
        )

    base = _build_scenario(
        name="week3_severe_frost_away",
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


# ---------------------------------------------------------------------------
# Pure-Python Physical House, Buffer, OSO DHW, Panasonic T-CAP & MHI AC Plant
# ---------------------------------------------------------------------------


class SimulatedHousePlant:
    """Self-contained pure-Python 1-minute physical house & heat-pump plant."""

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
            t_air_c=initial_t_air_wk_c,
            t_floor_c=initial_t_floor_wk_c,
            d_est_w=0.0,
        )
        self.state_kt = contracts.ThermalState(
            t_air_c=initial_t_air_kt_c,
            t_floor_c=initial_t_floor_kt_c,
            d_est_w=0.0,
        )
        self.t_floor_gang_c: float = initial_t_floor_wk_c - 0.5

        self.upper_air_c: dict[l2.ZoneKey, float] = {
            l2.ZoneKey.SLAAPKAMER: 18.2,
            l2.ZoneKey.BADKAMER: 20.2,
            l2.ZoneKey.WERKKAMER_1E: 17.8,
            l2.ZoneKey.KAMER_1E_MIDDEN: 18.4,
            l2.ZoneKey.KAMER_1E_ZUID: 18.4,
            l2.ZoneKey.BADKAMER_BOVEN: 17.0,
            l2.ZoneKey.LOGEERKAMER: 17.0,
        }
        self.upper_floor_c: dict[l2.ZoneKey, float] = {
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

        # Panasonic 9 kW T-CAP state.
        self.heishamon_online: bool = True
        self.wp_heating_mode: str = "direct"
        self.wp_z1_hvac_mode: Literal["heat", "off"] = "off"
        self.wp_z1_target_temp_c: int = 28
        self.wp_operating_mode: str = "Heat only"
        self.wp_threeway_valve: Literal["Room", "Tank"] = "Room"
        self.wp_dhw_target_temp_c: int = 52
        self.wp_force_dhw: bool = False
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
        self.valve_cmd: dict[l2.ZoneKey, bool] = {
            zk: False for zk in l2.CANONICAL_ZONE_KEYS
        }
        self.valve_pos: dict[l2.ZoneKey, float] = {
            zk: 0.0 for zk in l2.CANONICAL_ZONE_KEYS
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
        self.offline_manifolds: set[l2.ManifoldNodeId] = set()
        self.stale_zones: dict[l2.ZoneKey, float] = {}
        self.extra_q_int_wk_w: float = 0.0

        # Latest step electrical power breakdown [W].
        self.p_el_pump_w: float = 0.0
        self.p_el_sonoff_w: float = 0.0

    def true_surface_wk_c(self) -> float:
        """Returns true PVC top-surface temperature of `wk` [°C]."""
        return zoh_kalman.estimate_zone_surface_temp(
            "wk",
            self.state_wk.t_air_c,
            self.state_wk.t_floor_c,
            self.params_wk,
        )

    def zone_air_temp_true(self, zk: l2.ZoneKey) -> float:
        """Returns true air temperature [°C] for any canonical zone."""
        if zk is l2.ZoneKey.WK:
            return self.state_wk.t_air_c
        if zk is l2.ZoneKey.KANTOOR:
            return self.state_kt.t_air_c
        return self.upper_air_c[zk]

    def zone_air_temp_measured(self, zk: l2.ZoneKey) -> float:
        """Returns measured air temp (frozen if `zk` is in `stale_zones`)."""
        if zk in self.stale_zones:
            return self.stale_zones[zk]
        return self.zone_air_temp_true(zk)

    def apply_step_plan(self, step_plan: l2.ActuatorStepPlan) -> None:
        """Applies one `ActuatorStepPlan` from `step_domain_execution`."""
        if step_plan.wp_z1_mode_cmd is not None:
            self.wp_z1_hvac_mode = step_plan.wp_z1_mode_cmd
        if step_plan.wp_z1_target_cmd is not None:
            self.wp_z1_target_temp_c = int(step_plan.wp_z1_target_cmd)
        if step_plan.wp_operating_mode_cmd is not None:
            if step_plan.wp_operating_mode_cmd == "heat_only":
                self.wp_operating_mode = "Heat only"
                self.wp_force_dhw = False
            elif step_plan.wp_operating_mode_cmd == "heat_dhw":
                self.wp_operating_mode = "Heat+DHW"
            elif step_plan.wp_operating_mode_cmd == "dhw_only":
                self.wp_operating_mode = "DHW only"
        if step_plan.wp_force_dhw_cmd:
            self.wp_force_dhw = True
        if step_plan.wp_dhw_target_cmd is not None:
            self.wp_dhw_target_temp_c = int(step_plan.wp_dhw_target_cmd)
        if step_plan.ec_pump_cmd is not None:
            self.pump_sec_on = bool(step_plan.ec_pump_cmd)

        for zk, open_cmd in step_plan.valve_cmds.items():
            if zk.manifold_node_id not in self.offline_manifolds:
                self.valve_cmd[zk] = bool(open_cmd)

        if step_plan.mhi_ac_cmd is not None and self.ac_available:
            cmd = step_plan.mhi_ac_cmd
            self.ac_hvac_mode = cmd.hvac_mode
            if cmd.hvac_mode == "off":
                self.ac_target_temp_c = None
                self.ac_fan_mode = None
            else:
                if cmd.target_temp_c is not None:
                    self.ac_target_temp_c = float(cmd.target_temp_c)
                if cmd.fan_mode is not None:
                    self.ac_fan_mode = cmd.fan_mode
                if cmd.swing_mode is not None:
                    self.ac_swing_mode = cmd.swing_mode

        if step_plan.sonoff_cmd is not None:
            self.sonoff_heater_on = bool(step_plan.sonoff_cmd)
            if not self.sonoff_heater_on:
                self.external_sonoff_active = False

    def _step_valves_and_secondary(
        self, dt_s: float
    ) -> tuple[dict[str, float], dict[str, float], float, float, float, float]:
        """Advances wax-valve ramps and computes secondary manifold conductance."""
        ramp = dt_s / priors.WAX_VALVE_OPEN_TIME_S
        for zk in l2.CANONICAL_ZONE_KEYS:
            if self.valve_cmd[zk]:
                self.valve_pos[zk] = min(1.0, self.valve_pos[zk] + ramp)
            else:
                self.valve_pos[zk] = max(0.0, self.valve_pos[zk] - ramp)

        u_group: dict[str, float] = {
            "wk": self.valve_pos[l2.ZoneKey.WK],
            "gang": self.valve_pos[l2.ZoneKey.WK],
            **{
                str(zk): self.valve_pos[zk]
                for zk in l2.CANONICAL_ZONE_KEYS
                if zk is not l2.ZoneKey.WK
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
        dhw_enabled = self.wp_operating_mode in ("Heat+DHW", "DHW only")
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
            q_prim_room_w = -2400.0
            p_el_wp_w = 1350.0
        elif self.wp_z1_hvac_mode == "heat":
            q_prim_room_w, p_el_wp_w = self._step_room_cv_inverter(
                dt_s=dt_s, t_out=t_out, rh_out=rh_out, q_sec_est_now=q_sec_est_now
            )
        else:
            self.wp_defrosting = False
            self.v_prim_l_min = 0.0
            self.wp_compressor_freq_hz = 0.0
            self.comp_off_elapsed_s += dt_s
            q_prim_room_w = 0.0
            p_el_wp_w = 0.0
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
        """Simulates Panasonic T-CAP PI modulation & frost accumulation."""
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

        # Realistic Panasonic T-CAP inverter PI control:
        # tracks target + 0.5 K tightly (~9 min 200 L buffer
        # ramp), bounded by [q_min, 9000 W] and outlet limit.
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
        a_rate = denom_k / priors.C_BUF_WH_K
        t_eq = (
            q_prim_room_w + k_sec_tot * (t_fl_bar - delta_top_eff) + h_buf_loss * 18.0
        ) / denom_k
        exp_fac = math.exp(-a_rate * dt_h)
        t_buf_end = t_eq + (self.t_buf_mean_c - t_eq) * exp_fac
        if a_rate * dt_h > 1e-9:
            t_buf_avg = t_eq + (self.t_buf_mean_c - t_eq) * (
                (1.0 - exp_fac) / (a_rate * dt_h)
            )
        else:
            t_buf_avg = self.t_buf_mean_c
        self.t_buf_mean_c = max(14.0, min(42.0, t_buf_end))

        if self.wp_threeway_valve == "Room" and self.v_prim_l_min > 1.0:
            dt_prim = q_prim_room_w / (
                priors.WATER_POWER_FACTOR_W_PER_LMIN_K * self.v_prim_l_min
            )
            half_dt = 0.5 * dt_prim
            self.t_buf_top_c = self.t_buf_mean_c + half_dt
            self.t_buf_bot_c = self.t_buf_mean_c - half_dt
            self.wp_inlet_temp_c = self.t_buf_bot_c
            self.wp_outlet_temp_c = self.t_buf_top_c
        else:
            relax = math.exp(-dt_s / 600.0)
            strat = 0.5 * (self.t_buf_top_c - self.t_buf_bot_c) * relax
            self.t_buf_top_c = self.t_buf_mean_c + strat
            self.t_buf_bot_c = self.t_buf_mean_c - strat
            if self.wp_threeway_valve == "Room":
                self.wp_inlet_temp_c = self.t_buf_bot_c
                self.wp_outlet_temp_c = self.t_buf_top_c

        t_sup_eff = t_buf_avg + delta_top_eff
        q_fh_group: dict[str, float] = {g: 0.0 for g in const.ALL_HYDRAULIC_GROUPS}
        if self.pump_sec_on and k_sec_tot > 1e-6:
            q_sec_avail = k_sec_tot * max(0.0, t_sup_eff - t_fl_bar)
            raw_sum = 0.0
            raw_q: dict[str, float] = {}
            for g in const.ALL_HYDRAULIC_GROUPS:
                ug = u_group[g]
                if ug > 1e-4:
                    val = ug * self.k_hx[g] * max(0.0, t_sup_eff - t_floor_by_group[g])
                    raw_q[g] = val
                    raw_sum += val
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
        """Propagates `wk`, `kt`, `gang`, and all 7 upper-floor zones."""
        t_out = weather.t_out_c
        v_wind = weather.v_wind_ms
        t_up_wk = (
            self.upper_air_c[l2.ZoneKey.SLAAPKAMER]
            + self.upper_air_c[l2.ZoneKey.BADKAMER]
            + self.upper_air_c[l2.ZoneKey.WERKKAMER_1E]
            + self.upper_air_c[l2.ZoneKey.KAMER_1E_MIDDEN]
            + self.upper_air_c[l2.ZoneKey.KAMER_1E_ZUID]
        ) / 5.0
        q_leak_1e = priors.BETA_DOWN_1E_LEAK * (
            q_fh_group["slaapkamer"]
            + q_fh_group["werkkamer_1e"]
            + q_fh_group["kamer_1e_zuid"]
        )

        exog_wk = contracts.ExogenousStepInput(
            t_out_c=t_out,
            v_wind_ms=v_wind,
            i_sol_wm2=weather.i_sol_wk_wm2,
            t_down_c=priors.T_GROUND_MEAN_C,
            q_int_known_w=priors.BASELOAD_WK_W + q_leak_1e + self.extra_q_int_wk_w,
            t_up_c=t_up_wk,
        )
        self.state_wk = zoh_kalman.propagate_open_loop_step(
            state=self.state_wk,
            params=self.params_wk,
            exog=exog_wk,
            q_fh_w=q_fh_group["wk"],
            q_ac_w=0.0,
            dt_s=dt_s,
        )

        exog_kt = contracts.ExogenousStepInput(
            t_out_c=t_out,
            v_wind_ms=v_wind,
            i_sol_wm2=weather.i_sol_kt_wm2,
            t_down_c=t_up_wk,
            q_int_known_w=0.0,
            t_up_c=0.0,
        )
        self.state_kt = zoh_kalman.propagate_open_loop_step(
            state=self.state_kt,
            params=self.params_kt,
            exog=exog_kt,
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
        system_mode: l2.SystemMode,
        guests_active: bool,
        q_dhw_wp_w: float,
    ) -> None:
        """Advances the 300 L OSO DHW tank thermal model."""
        if self.sonoff_heater_on and self.t_dhw_top_c < 66.5:
            q_sonoff_w = dhw_planner.SONOFF_HEATER_KW * 1000.0
            self.sonoff_power_w = q_sonoff_w
        else:
            q_sonoff_w = 0.0
            self.sonoff_power_w = 0.0
        self.p_el_sonoff_w = q_sonoff_w

        local_dt = time_utils.utc_to_local_dt(ts_utc)
        minute_of_day = local_dt.hour * 60 + local_dt.minute
        q_draw_w = 0.0
        if system_mode is not l2.SystemMode.AFWEZIG:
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
        system_mode: l2.SystemMode,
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

    def build_dhw_live(self) -> l2.DhwLiveState:
        """Builds a live `DhwLiveState` snapshot from the physical plant."""
        return l2.DhwLiveState(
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
        )

    def build_live_zones(self) -> dict[l2.ZoneKey, l2.ZoneLiveState]:
        """Builds 9-zone `ZoneLiveState` snapshots for planning & arbitration."""
        return {
            zk: l2.ZoneLiveState(
                zone_key=zk,
                t_air_c=self.zone_air_temp_measured(zk),
                sensor_stale=(zk in self.stale_zones),
                manifold_offline=(zk.manifold_node_id in self.offline_manifolds),
                valve_open=self.valve_cmd[zk],
                hvac_off=False,
            )
            for zk in l2.CANONICAL_ZONE_KEYS
        }

    def build_execution_telemetry(
        self,
        ts_utc: int,
        *,
        snap_wk: contracts.ZoneSnapshot,
        snap_kt: contracts.ZoneSnapshot,
        floor_proxies: Mapping[str, float],
    ) -> l2.ExecutionTelemetry:
        """Builds an immutable 1-minute `ExecutionTelemetry` for the FSM."""
        return l2.ExecutionTelemetry(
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
            t_buf_top_raw_c=(self.t_buf_top_c - self.buffer_offsets.buf_top_offset_c),
            t_buf_bot_raw_c=(self.t_buf_bot_c - self.buffer_offsets.buf_bot_offset_c),
            dhw=self.build_dhw_live(),
            ec_pump_on=self.pump_sec_on,
            valve_open_by_zone=dict(self.valve_cmd),
            offline_manifolds=frozenset(self.offline_manifolds),
            t_air_by_zone={
                zk: self.zone_air_temp_measured(zk) for zk in l2.CANONICAL_ZONE_KEYS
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
# 5-Minute Layer-1 Telemetry Accumulator & Closed-Loop Harness
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class _TwinWindowAccum:
    """Time-weighted 5-minute accumulator feeding `DigitalTwinEngine`."""

    weight_s: float = 0.0
    t_buf_top_start_raw: float = 24.0
    t_buf_bot_start_raw: float = 23.0
    u_pump_sum: float = 0.0
    u_valves_sum: dict[l2.ZoneKey, float] = dataclasses.field(
        default_factory=lambda: {zk: 0.0 for zk in l2.CANONICAL_ZONE_KEYS}
    )
    v_prim_sum: float = 0.0
    p_prim_sum: float = 0.0
    f_comp_sum: float = 0.0
    p_wp_el_sum: float = 0.0
    p_ac_el_sum: float = 0.0
    any_defrost: bool = False
    any_dhw_tank: bool = False
    any_internal_heater: bool = False

    def reset(self, plant: SimulatedHousePlant) -> None:
        self.weight_s = 0.0
        self.t_buf_top_start_raw = (
            plant.t_buf_top_c - plant.buffer_offsets.buf_top_offset_c
        )
        self.t_buf_bot_start_raw = (
            plant.t_buf_bot_c - plant.buffer_offsets.buf_bot_offset_c
        )
        self.u_pump_sum = 0.0
        for zk in l2.CANONICAL_ZONE_KEYS:
            self.u_valves_sum[zk] = 0.0
        self.v_prim_sum = 0.0
        self.p_prim_sum = 0.0
        self.f_comp_sum = 0.0
        self.p_wp_el_sum = 0.0
        self.p_ac_el_sum = 0.0
        self.any_defrost = False
        self.any_dhw_tank = False
        self.any_internal_heater = False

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
        for zk in l2.CANONICAL_ZONE_KEYS:
            self.u_valves_sum[zk] += plant.valve_pos[zk] * w
        self.v_prim_sum += plant.v_prim_l_min * w
        self.p_prim_sum += plant.p_prim_th_w * w
        self.f_comp_sum += plant.wp_compressor_freq_hz * w
        self.p_wp_el_sum += plant.p_el_wp_w * w
        self.p_ac_el_sum += plant.p_el_ac_w * w
        if plant.wp_defrosting:
            self.any_defrost = True
        if plant.wp_threeway_valve == "Tank":
            self.any_dhw_tank = True
        if plant.wp_internal_heater_on:
            self.any_internal_heater = True

    def close_row(
        self,
        ts_utc: int,
        plant: SimulatedHousePlant,
        weather: WeatherPricePoint,
        system_mode: l2.SystemMode,
    ) -> dict[str, float | int]:
        n = max(1.0, self.weight_s)
        flags = 0
        if l2.ZoneKey.WK not in plant.stale_zones:
            flags |= const.FLAG_VALID_WK
        if l2.ZoneKey.KANTOOR not in plant.stale_zones:
            flags |= const.FLAG_VALID_KT
        if system_mode is not l2.SystemMode.AFWEZIG:
            flags |= const.FLAG_AANWEZIG
        if self.any_dhw_tank:
            flags |= const.FLAG_DHW_TANK
        if self.any_defrost:
            flags |= const.FLAG_DEFROST_WP
        if self.any_internal_heater:
            flags |= const.FLAG_INTERNAL_HEATER
        if (self.u_pump_sum / n) > 0.5:
            flags |= const.FLAG_PUMP_SEC_ON

        return {
            "ts_utc": ts_utc,
            "flags": flags,
            "u_eff_bg": self.u_valves_sum[l2.ZoneKey.WK] / n,
            "u_eff_slaapkamer": self.u_valves_sum[l2.ZoneKey.SLAAPKAMER] / n,
            "u_eff_badkamer": self.u_valves_sum[l2.ZoneKey.BADKAMER] / n,
            "u_eff_werkkamer_1e": self.u_valves_sum[l2.ZoneKey.WERKKAMER_1E] / n,
            "u_eff_kamer_1e_midden": (
                self.u_valves_sum[l2.ZoneKey.KAMER_1E_MIDDEN] / n
            ),
            "u_eff_kamer_1e_zuid": (self.u_valves_sum[l2.ZoneKey.KAMER_1E_ZUID] / n),
            "u_eff_kantoor": self.u_valves_sum[l2.ZoneKey.KANTOOR] / n,
            "u_eff_badkamer_boven": (self.u_valves_sum[l2.ZoneKey.BADKAMER_BOVEN] / n),
            "u_eff_logeerkamer": self.u_valves_sum[l2.ZoneKey.LOGEERKAMER] / n,
            "u_pump_sec": self.u_pump_sum / n,
            "t_air_wk_c": plant.zone_air_temp_measured(l2.ZoneKey.WK),
            "t_air_slaapkamer_c": plant.zone_air_temp_measured(l2.ZoneKey.SLAAPKAMER),
            "t_air_badkamer_c": plant.zone_air_temp_measured(l2.ZoneKey.BADKAMER),
            "t_air_werkkamer_1e_c": plant.zone_air_temp_measured(
                l2.ZoneKey.WERKKAMER_1E
            ),
            "t_air_kamer_1e_midden_c": plant.zone_air_temp_measured(
                l2.ZoneKey.KAMER_1E_MIDDEN
            ),
            "t_air_kamer_1e_zuid_c": plant.zone_air_temp_measured(
                l2.ZoneKey.KAMER_1E_ZUID
            ),
            "t_air_kantoor_c": plant.zone_air_temp_measured(l2.ZoneKey.KANTOOR),
            "t_air_badkamer_boven_c": plant.zone_air_temp_measured(
                l2.ZoneKey.BADKAMER_BOVEN
            ),
            "t_air_logeerkamer_c": plant.zone_air_temp_measured(l2.ZoneKey.LOGEERKAMER),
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

    runtime: l2.RuntimePersistenceState
    epex_outage_active: bool = False
    clear_ac_override_once: bool = False
    force_replan: bool = False
    events: dict[str, Any] = dataclasses.field(default_factory=dict)


HookFn = Callable[
    [
        int,
        float,
        SimulatedHousePlant,
        hp_execution_fsm.HpExecutionFSM,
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
    kpi_snapshot: l2.KpiSnapshot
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
    final_runtime: l2.RuntimePersistenceState
    events: dict[str, Any] = dataclasses.field(default_factory=dict)


def _remaining_slots(
    *, active: bool, anchor_utc: int | None, min_s: int, now_utc: int
) -> int:
    if not active or anchor_utc is None:
        return 0
    return math.ceil(max(0, min_s - max(0, now_utc - anchor_utc)) / DT_PLAN_S)


def _prune_expired_runtime(
    state: l2.RuntimePersistenceState, now_utc: int
) -> l2.RuntimePersistenceState:
    ov, m = state.overrides, state.mode
    kept = tuple(
        x
        for x in ov.zone_overrides
        if x.expires_at_utc is None or x.expires_at_utc > now_utc
    )
    mhi_u = (
        None
        if (
            ov.mhi_override_until_utc is not None
            and now_utc >= ov.mhi_override_until_utc
        )
        else ov.mhi_override_until_utc
    )
    g_act, g_u = (
        (False, None)
        if (m.guests_until_utc is not None and now_utc >= m.guests_until_utc)
        else (m.guests_active, m.guests_until_utc)
    )
    if (
        kept == ov.zone_overrides
        and mhi_u == ov.mhi_override_until_utc
        and g_act == m.guests_active
        and g_u == m.guests_until_utc
    ):
        return state
    return dataclasses.replace(
        state,
        mode=dataclasses.replace(m, guests_active=g_act, guests_until_utc=g_u),
        overrides=dataclasses.replace(
            ov, zone_overrides=kept, mhi_override_until_utc=mhi_u
        ),
    )


def _refresh_forecast_cache(
    existing: l2.ForecastCacheSnapshot | None,
    scenario: SimScenario,
    now_utc: int,
    *,
    epex_outage: bool,
) -> l2.ForecastCacheSnapshot:
    """Merges realistic EnergyZero 14:00 day-ahead EPEX, weather & solar."""
    local_now = time_utils.utc_to_local_dt(now_utc)
    today = local_now.date()
    end_date = today + datetime.timedelta(days=2 if local_now.hour >= 14 else 1)
    epex_end_utc = time_utils.local_wall_to_utc(
        end_date.year, end_date.month, end_date.day, 0, 0
    )
    horizon_cap_utc = now_utc + 96 * DT_PLAN_S
    epex_limit_utc = min(epex_end_utc, horizon_cap_utc)

    new_epex: dict[int, float] | None = None
    if not epex_outage:
        new_epex = {}
        t = now_utc
        while t < epex_limit_utc:
            val = scenario.epex_all.get(t)
            if val is not None:
                new_epex[t] = val
            t += DT_PLAN_S

    w_lo = max(0, (now_utc - 3600 - scenario.t_start_utc) // 3600)
    w_hi = min(
        len(scenario.weather_anchors_all),
        (now_utc + 38 * 3600 - scenario.t_start_utc) // 3600,
    )
    new_weather = scenario.weather_anchors_all[w_lo:w_hi]

    new_solar: dict[int, float] = {}
    h_start = now_utc - (now_utc % 3600)
    for h_off in range(38):
        ts_h = h_start + h_off * 3600
        if (wh := scenario.solar_hourly_wh_all.get(ts_h)) is not None:
            new_solar[ts_h] = wh

    return forecast_bridge.merge_forecast_cache(
        existing,
        now_utc=now_utc,
        new_epex=new_epex,
        epex_resolution="quarter",
        epex_fetched_utc=None if epex_outage else now_utc,
        new_weather_anchors=new_weather,
        weather_fetched_utc=now_utc,
        new_solar_wh=new_solar,
        solar_period_s=3600,
        solar_fetched_utc=now_utc,
        new_schedules=scenario.schedules if existing is None else None,
    )


def _patch_1m_intent(
    base: l2.ControlIntent,
    plant: SimulatedHousePlant,
    pending_dhw_target_c: float | None,
    *,
    clear_ac_now: bool,
) -> l2.ControlIntent:
    """Applies immediate 1-min safety overrides (P0-10 stale AC, P0-11 DHW)."""
    zones_out = dict(base.zone_intents)
    for zk in l2.CANONICAL_ZONE_KEYS:
        ex = zones_out.get(zk)
        if zk in plant.stale_zones or zk.manifold_node_id in plant.offline_manifolds:
            zones_out[zk] = l2.ZoneIntent(
                zone_key=zk,
                kind=l2.ValveIntentKind.STALE_LOCKOUT,
                valve_open=False,
                t_set_display_c=ex.t_set_display_c if ex else None,
                t_set_internal_c=None,
                reason=(
                    l2.ReasonCode.SENSOR_STALE
                    if zk in plant.stale_zones
                    else l2.ReasonCode.MANIFOLD_OFFLINE
                ),
                override_active=ex.override_active if ex else False,
                override_until_utc=ex.override_until_utc if ex else None,
            )
    kt_stale = l2.ZoneKey.KANTOOR in plant.stale_zones
    ac_intent = (
        l2.OfficeAcIntent(
            l2.OfficeMode.OFF,
            "off",
            None,
            "quiet",
            request_floor_valve=False,
            send_command=True,
            override_respected=False,
            reason=l2.ReasonCode.SENSOR_STALE,
        )
        if kt_stale
        else base.office_ac_intent
    )
    return l2.ControlIntent(
        generated_utc=base.generated_utc,
        mode=base.mode,
        cv_run_requested=base.cv_run_requested,
        t_sup_target_c=base.t_sup_target_c,
        dhw_run_requested=base.dhw_run_requested,
        dhw_force_pulse=base.dhw_force_pulse,
        dhw_target_temp_c=(
            round(pending_dhw_target_c) if pending_dhw_target_c is not None else None
        ),
        legionella_heater_requested=base.legionella_heater_requested,
        buffer_harvesting_allowed=base.buffer_harvesting_allowed,
        summer_exercise_requested=base.summer_exercise_requested,
        zone_intents=zones_out,
        office_ac_intent=ac_intent,
        clear_ac_override=(clear_ac_now or kt_stale),
    )


@dataclasses.dataclass
class _LoopMetrics:
    """Mutable counters and safety trackers for `run_closed_loop`."""

    kpi_state: l2.KpiState = dataclasses.field(default_factory=l2.KpiState)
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
        "morning_cv_slots_day0": 0,
    }
    for key, val in defaults.items():
        events.setdefault(key, val)


def _check_min_run_safety(
    metrics: _LoopMetrics,
    opts: l2.UserPlannerOptions,
    step_plan: l2.ActuatorStepPlan,
    tel: l2.ExecutionTelemetry,
    mono_now: float,
    prev_state: l2.ExecutionState,
) -> None:
    """Checks non-PVC / non-external-Tank early CV stop against `min_run_s`."""
    if (
        prev_state is not l2.ExecutionState.CV_RUNNING
        and step_plan.fsm_state is l2.ExecutionState.CV_RUNNING
        and prev_state is not l2.ExecutionState.DEFROST_HOLD
    ):
        metrics.cv_started_mono = (
            mono_now - 120.0 if prev_state is l2.ExecutionState.START_KICK else mono_now
        )
        return
    if prev_state is not l2.ExecutionState.CV_RUNNING or step_plan.fsm_state in (
        l2.ExecutionState.CV_RUNNING,
        l2.ExecutionState.DEFROST_HOLD,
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
    opts: l2.UserPlannerOptions,
    step_plan: l2.ActuatorStepPlan,
    tel: l2.ExecutionTelemetry,
    mono_now: float,
    prev_state: l2.ExecutionState,
    t_surf_true: float,
) -> None:
    """Verifies all physical and FSM safety invariants for one execution step."""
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
        < hp_execution_fsm.DEFROST_RECOVERY_S - 1e-6
    )
    if in_defrost_veto and (
        step_plan.wp_z1_mode_cmd == "off"
        or any(val is False for val in step_plan.valve_cmds.values())
    ):
        metrics.defrost_veto_violations += 1

    # 2. Min-run guard check (non-PVC / non-external-Tank early stop).
    _check_min_run_safety(metrics, opts, step_plan, tel, mono_now, prev_state)

    # 3. PVC surface & CV flow temperature limits.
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
        plant.valve_pos[zk] > 0.05 for zk in l2.CANONICAL_ZONE_KEYS
    ):
        metrics.pump_deadhead_violations += 1

    # 5. Sonoff hardware mutex check (external element XOR WP Tank/Heater).
    if plant.sonoff_heater_on and (
        plant.wp_threeway_valve == "Tank" or plant.wp_internal_heater_on
    ):
        metrics.sonoff_mutex_violations += 1


def _run_planning_step(
    *,
    ctrl: SimControl,
    scenario: SimScenario,
    plant: SimulatedHousePlant,
    opts: l2.UserPlannerOptions,
    twin_snap: contracts.PlanningTwinSnapshot,
    fsm: hp_execution_fsm.HpExecutionFSM,
    evaluator: block_evaluator.BlockEvaluator,
    arbiter: zone_arbiter.ZoneArbiter,
    office_ctrl: hybrid_office.HybridOfficeController,
    last_plan_out: planning_pipeline.PlanningPipelineOutput | None,
    now_utc: int,
) -> planning_pipeline.PlanningPipelineOutput:
    """Runs the unmodified 15-minute Layer-2a planning pipeline & updates mirrors."""
    ctrl.runtime = _prune_expired_runtime(ctrl.runtime, now_utc)
    updated_cache = _refresh_forecast_cache(
        ctrl.runtime.forecast_cache,
        scenario,
        now_utc,
        epex_outage=ctrl.epex_outage_active,
    )
    ctrl.runtime = dataclasses.replace(ctrl.runtime, forecast_cache=updated_cache)

    wp_run = bool(
        fsm.state in (l2.ExecutionState.START_KICK, l2.ExecutionState.CV_RUNNING)
        or ctrl.runtime.execution.wp_currently_running
    )
    pipe_in = planning_pipeline.PlanningPipelineInput(
        now_utc=now_utc,
        twin=twin_snap,
        runtime=ctrl.runtime,
        options=opts,
        live_zones=plant.build_live_zones(),
        dhw_live=plant.build_dhw_live(),
        t_out_live_c=scenario.points_by_ts[
            forecast_bridge.align_to_quarter_utc(now_utc)
        ].t_out_c,
        t_buf_top_cal_c=plant.t_buf_top_c,
        wp_cooling_active=False,
        wp_cv_running_now=wp_run,
        active_cv_t_sup_c=(
            plant.wp_z1_target_temp_c
            if wp_run
            else ctrl.runtime.execution.last_z1_target_c
        ),
        remaining_min_run_slots=_remaining_slots(
            active=wp_run,
            anchor_utc=ctrl.runtime.execution.run_started_utc,
            min_s=opts.min_run_s,
            now_utc=now_utc,
        ),
        remaining_min_off_slots=_remaining_slots(
            active=not wp_run,
            anchor_utc=ctrl.runtime.execution.run_stopped_utc,
            min_s=opts.min_off_s,
            now_utc=now_utc,
        ),
        ac_defrosting=plant.ac_defrosting,
        was_solo_active=(
            dict(last_plan_out.solo_active_zones) if last_plan_out is not None else {}
        ),
        prev_office_intent=(
            last_plan_out.office_intent if last_plan_out is not None else None
        ),
        previous_plan=last_plan_out.day_plan if last_plan_out is not None else None,
        previous_dhw_plan=(
            last_plan_out.dhw_plan if last_plan_out is not None else None
        ),
        bypass_hysteresis=ctrl.force_replan,
        ac_available=plant.ac_available,
    )
    plan_out = planning_pipeline.run_planning_pipeline(
        pipe_in,
        evaluator,
        arbiter=arbiter,
        office_controller=office_ctrl,
    )
    ctrl.force_replan = False

    # Persist office & saved guest DHW target mirrors (matching coordinator).
    next_ov = dataclasses.replace(
        ctrl.runtime.overrides,
        hybrid_office_mode=plan_out.office_intent.mode,
        hybrid_last_fan_mode=(
            plan_out.office_intent.fan_mode
            if plan_out.office_intent.hvac_mode == "heat"
            else ctrl.runtime.overrides.hybrid_last_fan_mode
        ),
    )
    next_dhw = dataclasses.replace(
        ctrl.runtime.dhw,
        saved_dhw_target_c=plan_out.guests_dhw_resolution.saved_dhw_target_c,
    )
    ctrl.runtime = dataclasses.replace(ctrl.runtime, overrides=next_ov, dhw=next_dhw)
    return plan_out


def _record_planning_diagnostics(
    *,
    metrics: _LoopMetrics,
    ctrl: SimControl,
    plant: SimulatedHousePlant,
    weather: WeatherPricePoint,
    plan_out: planning_pipeline.PlanningPipelineOutput,
    now_utc: int,
    minute_idx: int,
) -> None:
    """Records battery bounds, fault/mode events, and 15-min comfort samples."""
    bat = plan_out.battery_charge
    if not (
        math.isfinite(bat.soc_pct)
        and math.isfinite(bat.usable_kwh)
        and math.isfinite(bat.max_usable_kwh)
    ):
        metrics.all_battery_finite = False
    metrics.min_soc_pct = min(metrics.min_soc_pct, bat.soc_pct)
    metrics.max_soc_pct = max(metrics.max_soc_pct, bat.soc_pct)
    metrics.min_bat_kwh = min(metrics.min_bat_kwh, bat.usable_kwh)
    metrics.max_bat_kwh = max(metrics.max_bat_kwh, bat.usable_kwh)

    ctrl.events["dhw_actions"].add(plan_out.dhw_plan.action)
    ctrl.events["legionella_actions"].add(plan_out.legionella_plan.action)
    if plan_out.horizon.quality is l2.ForecastQuality.FALLBACK:
        ctrl.events["fallback_horizon_ticks"] += 1
        metrics.outage_seen = True
    elif (
        metrics.outage_seen
        and not ctrl.epex_outage_active
        and plan_out.mode.effective_mode is l2.SystemMode.SLIM
        and plan_out.horizon.has_live_epex_prices
    ):
        ctrl.events["recovered_slim_after_outage"] = True
    if not plan_out.horizon.has_live_epex_prices:
        ctrl.events["flat_price_ticks"] += 1

    for zk, dem in plan_out.zone_demands.items():
        if isinstance(dem, l2.SensorLockout):
            ctrl.events["stale_lockouts"].add((zk, dem.reason))
        elif (
            zk is l2.ZoneKey.WK
            and isinstance(dem, l2.ActiveTarget)
            and dem.source is l2.SetpointSource.VACATION_PREHEAT
        ):
            ctrl.events["vacation_preheat_wk_seen"] = True
    if (
        plan_out.office_intent.mode is l2.OfficeMode.AC_PREHEAT
        and isinstance(
            kt_d := plan_out.zone_demands.get(l2.ZoneKey.KANTOOR),
            l2.ActiveTarget,
        )
        and kt_d.source is l2.SetpointSource.VACATION_PREHEAT
    ):
        ctrl.events["vacation_preheat_kt_ac_seen"] = True

    v1_zones = (
        l2.ZoneKey.SLAAPKAMER,
        l2.ZoneKey.BADKAMER,
        l2.ZoneKey.WERKKAMER_1E,
        l2.ZoneKey.KAMER_1E_MIDDEN,
        l2.ZoneKey.KAMER_1E_ZUID,
    )
    if plant.offline_manifolds == {"verdeler_1e"} and all(
        isinstance(plan_out.zone_demands[z], l2.SensorLockout)
        and plan_out.control_intent.zone_intents[z].kind
        is l2.ValveIntentKind.STALE_LOCKOUT
        and not plan_out.control_intent.zone_intents[z].valve_open
        for z in v1_zones
    ):
        ctrl.events["verdeler_1e_lockout_seen"] = True

    local_dt = time_utils.utc_to_local_dt(now_utc)
    if (
        minute_idx < 1440
        and 5 <= local_dt.hour < 12
        and plan_out.control_intent.cv_run_requested
    ):
        ctrl.events["morning_cv_slots_day0"] += 1

    if (minute_idx % 15) == 0:
        _sample_quarter_comfort(metrics, plant, weather, plan_out)


def _sample_quarter_comfort(
    metrics: _LoopMetrics,
    plant: SimulatedHousePlant,
    weather: WeatherPricePoint,
    plan_out: planning_pipeline.PlanningPipelineOutput,
) -> None:
    """Samples EPEX average and occupied-zone comfort on 15-min boundaries."""
    metrics.epex_sum += weather.epex_eur_kwh
    metrics.epex_count += 1
    wk_dem = plan_out.zone_demands.get(l2.ZoneKey.WK)
    if isinstance(wk_dem, l2.ActiveTarget) and wk_dem.source in _ACTIVE_COMFORT_SOURCES:
        metrics.comfort_wk_total_q += 1
        if plant.state_wk.t_air_c >= wk_dem.t_set_c - 0.5:
            metrics.comfort_wk_ok_q += 1
    for zk, dem in plan_out.zone_demands.items():
        if isinstance(dem, l2.ActiveTarget) and dem.source in _ACTIVE_COMFORT_SOURCES:
            metrics.comfort_act_total_q += 1
            if plant.zone_air_temp_true(zk) >= dem.t_set_c - 0.5:
                metrics.comfort_act_ok_q += 1


def _run_execution_step(
    *,
    metrics: _LoopMetrics,
    ctrl: SimControl,
    plant: SimulatedHousePlant,
    opts: l2.UserPlannerOptions,
    fsm: hp_execution_fsm.HpExecutionFSM,
    mhi_guard: mhi_ac_guard.MhiAcGuard,
    plan_out: planning_pipeline.PlanningPipelineOutput,
    snap_wk: contracts.ZoneSnapshot,
    snap_kt: contracts.ZoneSnapshot,
    floor_proxies: Mapping[str, float],
    weather: WeatherPricePoint,
    now_utc: int,
    mono_s: float,
) -> None:
    """Runs one unconditional 1-minute execution tick and advances the plant."""
    ctrl.runtime = _prune_expired_runtime(ctrl.runtime, now_utc)
    dhw_live_now = plant.build_dhw_live()
    guests_dhw = dhw_planner.resolve_guests_dhw_target(
        dhw_live_now,
        guests_active=ctrl.runtime.mode.guests_active,
        guests_until_utc=ctrl.runtime.mode.guests_until_utc,
        saved_dhw_target_c=ctrl.runtime.dhw.saved_dhw_target_c,
        options=opts,
        now_utc=now_utc,
    )
    clear_ac_now = ctrl.clear_ac_override_once
    ctrl.clear_ac_override_once = False
    eff_intent = _patch_1m_intent(
        plan_out.control_intent,
        plant,
        guests_dhw.pending_target_write_c,
        clear_ac_now=clear_ac_now,
    )

    tel = plant.build_execution_telemetry(
        now_utc,
        snap_wk=snap_wk,
        snap_kt=snap_kt,
        floor_proxies=floor_proxies,
    )
    prev_fsm_state = fsm.state
    exec_res = planning_pipeline.step_domain_execution(
        fsm,
        mhi_guard,
        dataclasses.replace(
            ctrl.runtime.dhw,
            saved_dhw_target_c=guests_dhw.saved_dhw_target_c,
        ),
        eff_intent,
        tel,
        opts,
        now_utc,
        mono_s,
        buffer_offsets=plant.buffer_offsets,
        flow_rates_l_min=plant.flow_rates,
        dhw_target_c=guests_dhw.effective_target_c,
        dt_s=float(DT_SIM_S),
    )
    metrics.exec_ticks += 1
    ctrl.runtime = dataclasses.replace(
        ctrl.runtime,
        dhw=exec_res.dhw_runtime,
        execution=exec_res.execution_state,
        overrides=dataclasses.replace(
            ctrl.runtime.overrides,
            mhi_override_until_utc=exec_res.mhi_override_until_utc,
            mhi_last_sent_cmd=exec_res.mhi_last_sent_cmd,
        ),
    )

    if exec_res.sonoff_result.defer_planned_dhw:
        ctrl.events["sonoff_deferred_dhw_ticks"] += 1
    if exec_res.dhw_runtime.legionella_session_latched:
        ctrl.events["sonoff_session_latched_seen"] = True

    if exec_res.mhi_result.override_active:
        ctrl.events["mhi_override_seen"] = True
        if exec_res.mhi_result.command is not None:
            ctrl.events["mhi_cmds_during_override"] += 1
    elif ctrl.events["mhi_override_seen"]:
        ctrl.events["mhi_override_released"] = True

    plant.apply_step_plan(exec_res.step_plan)

    if l2.ZoneKey.KANTOOR in plant.stale_zones and plant.ac_hvac_mode == "off":
        ctrl.events["kt_ac_stopped_on_stale"] = True
    if plant.wp_dhw_target_temp_c == 56:
        ctrl.events["guest_target_56_seen"] = True
    elif ctrl.events["guest_target_56_seen"] and plant.wp_dhw_target_temp_c == 52:
        ctrl.events["guest_target_restored_52_seen"] = True

    _check_step_safety(
        metrics,
        plant,
        opts,
        exec_res.step_plan,
        tel,
        mono_s,
        prev_fsm_state,
        plant.true_surface_wk_c(),
    )

    # Handle exact 5 s `PUMP_STOP_DRAIN` follow-up tick when requested.
    follow_s = exec_res.step_plan.follow_up_delay_s
    if follow_s is not None and 0.0 < follow_s < float(DT_SIM_S):
        plant.step(
            ts_utc=now_utc,
            dt_s=follow_s,
            weather=weather,
            system_mode=ctrl.runtime.mode.system_mode,
            guests_active=ctrl.runtime.mode.guests_active,
        )
        tel2 = plant.build_execution_telemetry(
            now_utc + round(follow_s),
            snap_wk=snap_wk,
            snap_kt=snap_kt,
            floor_proxies=floor_proxies,
        )
        prev_st2 = fsm.state
        exec_res2 = planning_pipeline.step_domain_execution(
            fsm,
            mhi_guard,
            ctrl.runtime.dhw,
            eff_intent,
            tel2,
            opts,
            now_utc + round(follow_s),
            mono_s + follow_s,
            buffer_offsets=plant.buffer_offsets,
            flow_rates_l_min=plant.flow_rates,
            dhw_target_c=guests_dhw.effective_target_c,
            dt_s=follow_s,
        )
        ctrl.runtime = dataclasses.replace(
            ctrl.runtime,
            dhw=exec_res2.dhw_runtime,
            execution=exec_res2.execution_state,
            overrides=dataclasses.replace(
                ctrl.runtime.overrides,
                mhi_override_until_utc=exec_res2.mhi_override_until_utc,
                mhi_last_sent_cmd=exec_res2.mhi_last_sent_cmd,
            ),
        )
        plant.apply_step_plan(exec_res2.step_plan)
        _check_step_safety(
            metrics,
            plant,
            opts,
            exec_res2.step_plan,
            tel2,
            mono_s + follow_s,
            prev_st2,
            plant.true_surface_wk_c(),
        )
        plant.step(
            ts_utc=now_utc + round(follow_s),
            dt_s=float(DT_SIM_S) - follow_s,
            weather=weather,
            system_mode=ctrl.runtime.mode.system_mode,
            guests_active=ctrl.runtime.mode.guests_active,
        )
    else:
        plant.step(
            ts_utc=now_utc,
            dt_s=float(DT_SIM_S),
            weather=weather,
            system_mode=ctrl.runtime.mode.system_mode,
            guests_active=ctrl.runtime.mode.guests_active,
        )


def _record_minute_accounting(
    *,
    metrics: _LoopMetrics,
    plant: SimulatedHousePlant,
    opts: l2.UserPlannerOptions,
    weather: WeatherPricePoint,
    plan_out: planning_pipeline.PlanningPipelineOutput,
    now_utc: int,
) -> None:
    """Updates energy/cost totals, `KpiTracker`, and thermal extrema."""
    dt_h = float(DT_SIM_S) / 3600.0
    e_wp_kwh = (plant.p_el_wp_w + plant.p_el_pump_w) * dt_h / 1000.0
    e_ac_kwh = plant.p_el_ac_w * dt_h / 1000.0
    e_son_kwh = plant.p_el_sonoff_w * dt_h / 1000.0
    e_tot_kwh = e_wp_kwh + e_ac_kwh + e_son_kwh

    metrics.total_wp_el_kwh += e_wp_kwh
    metrics.total_ac_el_kwh += e_ac_kwh
    metrics.total_sonoff_el_kwh += e_son_kwh
    metrics.total_el_kwh += e_tot_kwh
    metrics.total_cost_eur += e_tot_kwh * weather.epex_eur_kwh
    if weather.epex_eur_kwh < 0.0:
        metrics.el_neg_epex_kwh += e_wp_kwh + e_ac_kwh

    in_band: dict[l2.ZoneKey, bool] = {}
    is_heat = plan_out.mode.effective_mode is l2.SystemMode.SLIM
    if is_heat:
        for zk, dem in plan_out.zone_demands.items():
            if (
                isinstance(dem, l2.ActiveTarget)
                and dem.source in _ACTIVE_COMFORT_SOURCES
                and zk not in plant.stale_zones
            ):
                ta = plant.zone_air_temp_true(zk)
                in_band[zk] = (
                    dem.t_set_c - kpi_tracker.COMFORT_LOWER_TOL_C - 1e-9
                    <= ta
                    <= dem.t_set_c + kpi_tracker.COMFORT_UPPER_TOL_C + 1e-9
                )
    metrics.kpi_state = kpi_tracker.update_kpi_state(
        metrics.kpi_state,
        now_utc=now_utc,
        dt_s=float(DT_SIM_S),
        p_kaal_eur_kwh=weather.epex_eur_kwh,
        wp_power_el_w=plant.p_el_wp_w + plant.p_el_pump_w,
        ac_power_el_w=plant.p_el_ac_w,
        sonoff_power_w=plant.p_el_sonoff_w,
        wp_ops_counter=plant.wp_ops_counter,
        active_zone_in_band=in_band,
        is_heating_mode=is_heat,
    )

    metrics.max_t_surf_wk = max(metrics.max_t_surf_wk, plant.true_surface_wk_c())
    if plant.wp_threeway_valve == "Room" and plant.wp_compressor_freq_hz >= 15.0:
        metrics.max_t_flow_cv = max(metrics.max_t_flow_cv, plant.wp_outlet_temp_c)
        anchor_wk = opts.zone_profiles[l2.ZoneKey.WK].comfort_temp_c
        metrics.max_t_air_wk_over_wp = max(
            metrics.max_t_air_wk_over_wp, plant.state_wk.t_air_c - anchor_wk
        )
    metrics.max_t_air_wk = max(metrics.max_t_air_wk, plant.state_wk.t_air_c)
    metrics.min_t_air_wk = min(metrics.min_t_air_wk, plant.state_wk.t_air_c)
    metrics.min_t_air_kt = min(metrics.min_t_air_kt, plant.state_kt.t_air_c)


def _build_simulation_summary(
    *,
    scenario: SimScenario,
    mode: l2.SystemMode,
    optimization_goal: l2.OptimizationGoal = l2.OptimizationGoal.EPEX,
    plant: SimulatedHousePlant,
    ctrl: SimControl,
    metrics: _LoopMetrics,
) -> SimulationSummary:
    """Assembles the immutable `SimulationSummary` from loop metrics."""
    ctrl.events["final_plant_t_air_wk_c"] = plant.state_wk.t_air_c
    ctrl.events["final_plant_t_air_kt_c"] = plant.state_kt.t_air_c
    ctrl.events["final_plant_t_dhw_top_c"] = plant.t_dhw_top_c
    ctrl.events["final_plant_wp_dhw_target_c"] = plant.wp_dhw_target_temp_c
    ctrl.events["final_plant_ac_mode"] = plant.ac_hvac_mode

    duration_days = scenario.duration_minutes / 1440.0
    unweighted_ct = (
        (metrics.epex_sum / metrics.epex_count) * 100.0
        if metrics.epex_count > 0
        else 0.0
    )
    weighted_ct = (
        (metrics.total_cost_eur / metrics.total_el_kwh) * 100.0
        if metrics.total_el_kwh > 0.0
        else 0.0
    )
    comfort_wk_pct = (
        (metrics.comfort_wk_ok_q / metrics.comfort_wk_total_q) * 100.0
        if metrics.comfort_wk_total_q > 0
        else 100.0
    )
    comfort_act_pct = (
        (metrics.comfort_act_ok_q / metrics.comfort_act_total_q) * 100.0
        if metrics.comfort_act_total_q > 0
        else 100.0
    )
    return SimulationSummary(
        strategy=f"{mode}:{optimization_goal}",
        duration_days=duration_days,
        exec_ticks=metrics.exec_ticks,
        plan_ticks=metrics.plan_ticks,
        total_el_kwh=metrics.total_el_kwh,
        total_wp_el_kwh=metrics.total_wp_el_kwh,
        total_ac_el_kwh=metrics.total_ac_el_kwh,
        total_sonoff_el_kwh=metrics.total_sonoff_el_kwh,
        total_cost_eur=metrics.total_cost_eur,
        el_at_negative_epex_kwh=metrics.el_neg_epex_kwh,
        weighted_epex_ct_kwh=weighted_ct,
        unweighted_epex_ct_kwh=unweighted_ct,
        compressor_starts_total=plant.compressor_starts,
        compressor_starts_per_day=plant.compressor_starts / duration_days,
        dhw_runs_started=plant.dhw_runs_started,
        max_t_surface_wk_c=metrics.max_t_surf_wk,
        max_t_flow_cv_c=metrics.max_t_flow_cv,
        max_z1_target_cmd_c=metrics.max_z1_target_cmd,
        max_t_air_wk_c=metrics.max_t_air_wk,
        max_t_air_wk_overshoot_during_wp_c=metrics.max_t_air_wk_over_wp,
        min_t_air_wk_c=metrics.min_t_air_wk,
        min_t_air_kt_c=metrics.min_t_air_kt,
        comfort_wk_pct=comfort_wk_pct,
        comfort_active_pct=comfort_act_pct,
        kpi_snapshot=kpi_tracker.build_kpi_snapshot(
            metrics.kpi_state,
            is_heating_mode=(mode is l2.SystemMode.SLIM),
        ),
        defrost_events_triggered=plant.defrost_events_triggered,
        defrost_veto_violations=metrics.defrost_veto_violations,
        pvc_overheat_violations=metrics.pvc_overheat_violations,
        sonoff_mutex_violations=metrics.sonoff_mutex_violations,
        min_run_violations=metrics.min_run_violations,
        pump_deadhead_violations=metrics.pump_deadhead_violations,
        max_eeprom_writes_24h=metrics.max_eeprom_24h,
        min_battery_soc_pct=metrics.min_soc_pct,
        max_battery_soc_pct=metrics.max_soc_pct,
        min_battery_kwh=metrics.min_bat_kwh,
        max_battery_kwh=metrics.max_bat_kwh,
        all_battery_finite=metrics.all_battery_finite,
        final_runtime=ctrl.runtime,
        events=ctrl.events,
    )


def run_closed_loop(
    scenario: SimScenario,
    *,
    mode: l2.SystemMode = l2.SystemMode.SLIM,
    optimization_goal: l2.OptimizationGoal = l2.OptimizationGoal.EPEX,
    options: l2.UserPlannerOptions | None = None,
    minute_hook: HookFn | None = None,
    initial_away_started_utc: int | None = None,
    initial_vacation_return_utc: int | None = None,
) -> SimulationSummary:
    """Runs unmodified Layer 1 + Layer 2a in exact 1-min/5-min/15-min loop."""
    opts = (
        dataclasses.replace(options, optimization_goal=optimization_goal)
        if options is not None
        else l2.UserPlannerOptions(optimization_goal=optimization_goal)
    )
    t_start = scenario.t_start_utc

    plant = SimulatedHousePlant(
        initial_t_air_wk_c=scenario.initial_t_air_wk_c,
        initial_t_floor_wk_c=scenario.initial_t_floor_wk_c,
        initial_t_air_kt_c=scenario.initial_t_air_kt_c,
        initial_t_floor_kt_c=scenario.initial_t_floor_kt_c,
        initial_t_dhw_top_c=scenario.initial_t_dhw_top_c,
    )

    twin = engine.DigitalTwinEngine()
    w0 = scenario.points_by_ts[t_start]
    acc = _TwinWindowAccum()
    acc.reset(plant)
    acc.add_step(plant, float(DT_SIM_S))
    twin.process_5m_window(acc.close_row(t_start, plant, w0, mode), dt_s=300.0)
    twin.estimator_wk.state = contracts.ThermalState(
        t_air_c=plant.state_wk.t_air_c,
        t_floor_c=plant.state_wk.t_floor_c,
        d_est_w=0.0,
    )
    twin.estimator_kt.state = contracts.ThermalState(
        t_air_c=plant.state_kt.t_air_c,
        t_floor_c=plant.state_kt.t_floor_c,
        d_est_w=0.0,
    )
    twin.process_5m_window(acc.close_row(t_start, plant, w0, mode), dt_s=300.0)
    acc.reset(plant)

    init_cache = _refresh_forecast_cache(None, scenario, t_start, epex_outage=False)
    runtime = l2.RuntimePersistenceState(
        active_control=True,
        mode=l2.ModeState(
            system_mode=mode,
            previous_non_away_mode=(
                l2.SystemMode.SLIM if mode is l2.SystemMode.AFWEZIG else mode
            ),
            away_started_utc=initial_away_started_utc,
            vacation_return_utc=initial_vacation_return_utc,
        ),
        dhw=l2.DhwRuntimeState(
            last_legionella_60c_utc=(
                t_start - scenario.initial_last_legionella_offset_s
            ),
            last_dhw_completed_utc=(t_start - scenario.initial_last_dhw_offset_s),
        ),
        forecast_cache=init_cache,
    )

    fsm = hp_execution_fsm.HpExecutionFSM(opts)
    mhi_guard = mhi_ac_guard.MhiAcGuard()
    evaluator = block_evaluator.BlockEvaluator()
    arbiter = zone_arbiter.ZoneArbiter()
    office_ctrl = hybrid_office.HybridOfficeController()

    twin_snap = twin.capture_planning_snapshot()
    snap_wk = twin_snap.get_zone_snapshot("wk")
    snap_kt = twin_snap.get_zone_snapshot("kt")
    floor_proxies = twin_snap.get_unmodeled_floor_proxies()

    init_tel = plant.build_execution_telemetry(
        t_start, snap_wk=snap_wk, snap_kt=snap_kt, floor_proxies=floor_proxies
    )
    fsm.restore_from_persistence(
        runtime.execution, t_start, 0.0, live_telemetry=init_tel
    )

    ctrl = SimControl(runtime=runtime)
    _init_sim_events(ctrl.events)
    metrics = _LoopMetrics()
    last_plan_out: planning_pipeline.PlanningPipelineOutput | None = None

    for minute_idx in range(scenario.duration_minutes):
        now_utc = t_start + minute_idx * DT_SIM_S
        mono_s = float(minute_idx * DT_SIM_S)
        slot_ts = forecast_bridge.align_to_quarter_utc(now_utc)
        weather = scenario.points_by_ts[slot_ts]

        if minute_hook is not None:
            minute_hook(now_utc, mono_s, plant, fsm, mhi_guard, ctrl)

        if minute_idx > 0 and (minute_idx % 5) == 0:
            raw_row = acc.close_row(
                now_utc, plant, weather, ctrl.runtime.mode.system_mode
            )
            twin.process_5m_window(
                raw_row,
                stale_wk=(l2.ZoneKey.WK in plant.stale_zones),
                stale_kt=(l2.ZoneKey.KANTOOR in plant.stale_zones),
                dt_s=float(DT_TWIN_S),
            )
            acc.reset(plant)
            twin_snap = twin.capture_planning_snapshot()
            snap_wk = twin_snap.get_zone_snapshot("wk")
            snap_kt = twin_snap.get_zone_snapshot("kt")
            floor_proxies = twin_snap.get_unmodeled_floor_proxies()

        if (minute_idx % 15) == 0 or ctrl.force_replan:
            last_plan_out = _run_planning_step(
                ctrl=ctrl,
                scenario=scenario,
                plant=plant,
                opts=opts,
                twin_snap=twin_snap,
                fsm=fsm,
                evaluator=evaluator,
                arbiter=arbiter,
                office_ctrl=office_ctrl,
                last_plan_out=last_plan_out,
                now_utc=now_utc,
            )
            metrics.plan_ticks += 1
            _record_planning_diagnostics(
                metrics=metrics,
                ctrl=ctrl,
                plant=plant,
                weather=weather,
                plan_out=last_plan_out,
                now_utc=now_utc,
                minute_idx=minute_idx,
            )

        assert last_plan_out is not None
        _run_execution_step(
            metrics=metrics,
            ctrl=ctrl,
            plant=plant,
            opts=opts,
            fsm=fsm,
            mhi_guard=mhi_guard,
            plan_out=last_plan_out,
            snap_wk=snap_wk,
            snap_kt=snap_kt,
            floor_proxies=floor_proxies,
            weather=weather,
            now_utc=now_utc,
            mono_s=mono_s,
        )
        acc.add_step(plant, float(DT_SIM_S))
        _record_minute_accounting(
            metrics=metrics,
            plant=plant,
            opts=opts,
            weather=weather,
            plan_out=last_plan_out,
            now_utc=now_utc,
        )

    return _build_simulation_summary(
        scenario=scenario,
        mode=mode,
        optimization_goal=opts.optimization_goal,
        plant=plant,
        ctrl=ctrl,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Closed-Loop Acceptance Gate Tests (ZERO Monkeypatches, ZERO Skipped Ticks)
# ---------------------------------------------------------------------------


def test_week1_cold_winter_epex_vs_kwh() -> None:
    """Week 1: Cold winter `EPEX` vs `kWh` (`OptimizationGoal`) benchmark."""
    t0 = time.perf_counter()
    base = build_winter_scenario(duration_days=2)
    scenario = dataclasses.replace(base, duration_minutes=36 * 60)

    slim_epex = run_closed_loop(
        scenario,
        mode=l2.SystemMode.SLIM,
        optimization_goal=l2.OptimizationGoal.EPEX,
    )
    slim_kwh = run_closed_loop(
        scenario,
        mode=l2.SystemMode.SLIM,
        optimization_goal=l2.OptimizationGoal.KWH,
    )
    elapsed_s = time.perf_counter() - t0

    # Every single 1-minute execution tick and 15-minute planning tick ran.
    assert slim_epex.exec_ticks == scenario.duration_minutes
    assert slim_kwh.exec_ticks == scenario.duration_minutes
    assert slim_epex.plan_ticks == scenario.duration_minutes // 15
    assert slim_kwh.plan_ticks == scenario.duration_minutes // 15

    # 1. >= 12% EPEX electricity cost reduction vs kWh goal (both EUR & ct/kWh).
    assert slim_epex.total_el_kwh > 10.0
    assert slim_kwh.total_cost_eur > 0.0
    cost_saving_pct = (
        (slim_kwh.total_cost_eur - slim_epex.total_cost_eur) / slim_kwh.total_cost_eur
    ) * 100.0
    price_saving_pct = (
        (slim_kwh.weighted_epex_ct_kwh - slim_epex.weighted_epex_ct_kwh)
        / slim_kwh.weighted_epex_ct_kwh
    ) * 100.0
    assert cost_saving_pct >= 12.0, (
        f"EPEX cost saving vs kWh = {cost_saving_pct:.1f}% < 12% "
        f"(EPEX={slim_epex.total_cost_eur:.2f} EUR, "
        f"kWh={slim_kwh.total_cost_eur:.2f} EUR)"
    )
    assert price_saving_pct >= 12.0, (
        f"EPEX weighted price saving vs kWh = {price_saving_pct:.1f}% < 12% "
        f"(EPEX={slim_epex.weighted_epex_ct_kwh:.2f} ct, "
        f"kWh={slim_kwh.weighted_epex_ct_kwh:.2f} ct)"
    )
    assert slim_epex.weighted_epex_ct_kwh < slim_epex.unweighted_epex_ct_kwh

    # 2. >= 92% occupied comfort compliance in living room (`wk`).
    assert slim_epex.comfort_wk_pct >= 92.0, (
        f"EPEX wk comfort = {slim_epex.comfort_wk_pct:.1f}% < 92%"
    )
    assert slim_kwh.comfort_wk_pct >= 92.0, (
        f"kWh wk comfort = {slim_kwh.comfort_wk_pct:.1f}% < 92%"
    )

    # 3. <= 4.0 average compressor starts per day (no short-cycling).
    assert slim_epex.compressor_starts_per_day <= 4.0, (
        f"EPEX starts/day = {slim_epex.compressor_starts_per_day:.2f} > 4.0"
    )
    assert slim_kwh.compressor_starts_per_day <= 4.0, (
        f"kWh starts/day = {slim_kwh.compressor_starts_per_day:.2f} > 4.0"
    )

    # 4. Zero safety violations across all ticks (defrost, PVC, mutex, min-run).
    assert slim_epex.defrost_events_triggered >= 2
    assert slim_epex.defrost_veto_violations == 0
    assert slim_kwh.defrost_veto_violations == 0
    assert slim_epex.pvc_overheat_violations == 0
    assert slim_kwh.pvc_overheat_violations == 0
    assert slim_epex.max_t_surface_wk_c <= 27.10
    assert slim_epex.max_t_flow_cv_c <= 35.5
    assert slim_epex.max_z1_target_cmd_c <= 34
    assert slim_epex.sonoff_mutex_violations == 0
    assert slim_kwh.sonoff_mutex_violations == 0
    assert slim_epex.min_run_violations == 0
    assert slim_kwh.min_run_violations == 0
    assert slim_epex.pump_deadhead_violations == 0
    assert slim_kwh.pump_deadhead_violations == 0
    assert slim_epex.max_eeprom_writes_24h <= 30

    # 5. Battery SoC% and kWh telemetry stay finite & physically bounded.
    assert slim_epex.all_battery_finite is True
    assert (
        0.0 <= slim_epex.min_battery_soc_pct <= slim_epex.max_battery_soc_pct <= 100.0
    )
    assert 0.0 <= slim_epex.min_battery_kwh <= slim_epex.max_battery_kwh <= 30.0
    assert slim_epex.kpi_snapshot.epex_weighted_7d_ct_kwh is not None
    assert slim_epex.kpi_snapshot.comfort_wk_7d_pct is not None

    print(
        f"\n[Week 1] {elapsed_s:.2f}s | cost_save={cost_saving_pct:.1f}% "
        f"price_save={price_saving_pct:.1f}% "
        f"| comfort_wk={slim_epex.comfort_wk_pct:.1f}% "
        f"| starts/d={slim_epex.compressor_starts_per_day:.2f} "
        f"| defrosts={slim_epex.defrost_events_triggered}"
    )


def test_week2_shoulder_negative_epex_solar_veto_and_sonoff_safety() -> None:
    """Week 2: Negative EPEX, Solar Veto, external 65 °C boost & P0-3/P0-4."""
    t0_wall = time.perf_counter()
    # 1. Direct Solar Veto proof on identical outdoor temperature & flat EPEX:
    #    clear-sky sunny PV forecast suppresses morning CV vs overcast sky.
    sv_sunny = _build_scenario(
        name="solar_veto_sunny",
        start_local_date=datetime.date(2025, 4, 7),
        duration_hours=24,
        point_fn=lambda ts, dt, _df: WeatherPricePoint(
            ts_utc=ts,
            t_out_c=8.5 - 3.5 * math.cos(2.0 * math.pi * (dt.hour - 4.0) / 24.0),
            rh_out_pct=72.0,
            v_wind_ms=2.5,
            cloud_cover_frac=0.05,
            p_pv_w=_clear_sky_pv_w(ts, 0.05, dt.hour),
            epex_eur_kwh=0.10,
        ),
    )
    sv_overcast = _build_scenario(
        name="solar_veto_overcast",
        start_local_date=datetime.date(2025, 4, 7),
        duration_hours=24,
        point_fn=lambda ts, dt, _df: WeatherPricePoint(
            ts_utc=ts,
            t_out_c=8.5 - 3.5 * math.cos(2.0 * math.pi * (dt.hour - 4.0) / 24.0),
            rh_out_pct=72.0,
            v_wind_ms=2.5,
            cloud_cover_frac=0.98,
            p_pv_w=_clear_sky_pv_w(ts, 0.98, dt.hour),
            epex_eur_kwh=0.10,
        ),
    )
    sv_twin = engine.DigitalTwinEngine()
    sv_opts = l2.UserPlannerOptions()
    sv_lz = {
        zk: l2.ZoneLiveState(
            zone_key=zk,
            t_air_c=19.3,
            sensor_stale=False,
            manifold_offline=False,
            valve_open=False,
        )
        for zk in l2.CANONICAL_ZONE_KEYS
    }
    sv_dhw = l2.DhwLiveState(
        t_top_c=53.0,
        t_bot_c=50.0,
        t_ntc_c=52.0,
        top_fresh=True,
        ntc_fresh=True,
        threeway_valve="Room",
        heishamon_dhw_target_c=52.0,
        sonoff_heater_on=False,
        wp_internal_heater_on=False,
    )
    sv_ts = sv_sunny.t_start_utc + 6 * 3600  # 06:00 local before sunny day
    sv_dhw_rt = l2.DhwRuntimeState(
        last_dhw_completed_utc=sv_ts - 3600,
        last_legionella_60c_utc=sv_ts - SECONDS_PER_DAY,
        dhw_hot_streak_s=600,
    )
    plan_sun = planning_pipeline.run_planning_pipeline(
        planning_pipeline.PlanningPipelineInput(
            now_utc=sv_ts,
            twin=sv_twin.capture_planning_snapshot(),
            runtime=l2.RuntimePersistenceState(
                active_control=True,
                dhw=sv_dhw_rt,
                forecast_cache=_refresh_forecast_cache(
                    None, sv_sunny, sv_ts, epex_outage=False
                ),
            ),
            options=sv_opts,
            live_zones=sv_lz,
            dhw_live=sv_dhw,
            t_out_live_c=6.0,
            t_buf_top_cal_c=21.0,
        )
    )
    plan_cld = planning_pipeline.run_planning_pipeline(
        planning_pipeline.PlanningPipelineInput(
            now_utc=sv_ts,
            twin=sv_twin.capture_planning_snapshot(),
            runtime=l2.RuntimePersistenceState(
                active_control=True,
                dhw=sv_dhw_rt,
                forecast_cache=_refresh_forecast_cache(
                    None, sv_overcast, sv_ts, epex_outage=False
                ),
            ),
            options=sv_opts,
            live_zones=sv_lz,
            dhw_live=sv_dhw,
            t_out_live_c=6.0,
            t_buf_top_cal_c=21.0,
        )
    )
    sunny_cv_12h = sum(1 for s in plan_sun.day_plan.slots[:48] if s.wp_active)
    cloudy_cv_12h = sum(1 for s in plan_cld.day_plan.slots[:48] if s.wp_active)
    assert sunny_cv_12h < cloudy_cv_12h, (
        f"Solar Veto should reduce morning CV slots: sunny={sunny_cv_12h}, "
        f"overcast={cloudy_cv_12h}"
    )

    # 2. 24h closed-loop shoulder day: afternoon negative EPEX (-0.08 €/kWh)
    #    opportunistic charging + external 65 °C PV-excess Sonoff boost during
    #    12:00..15:30 (competing directly with cheapest DHW slot -> P0-3 mutex
    #    defers DHW, heats to 65 °C, triggers skip_already_hot + 7d skip).
    shoulder_24h = dataclasses.replace(
        build_shoulder_neg_epex_scenario(duration_days=1, clear_sky_day0=False),
        initial_t_air_wk_c=18.6,
        initial_t_floor_wk_c=20.2,
    )
    boost_start = shoulder_24h.t_start_utc + 12 * 3600  # Day 0 12:00 local
    boost_end = boost_start + 240 * 60
    boost_done = False

    def _week2_hook(
        now_utc: int,
        mono_s: float,
        plant: SimulatedHousePlant,
        fsm: hp_execution_fsm.HpExecutionFSM,
        mhi_guard: mhi_ac_guard.MhiAcGuard,
        ctrl: SimControl,
    ) -> None:
        nonlocal boost_done
        del mono_s, fsm, mhi_guard
        if not boost_done and boost_start <= now_utc < boost_end:
            if plant.t_dhw_top_c >= 65.0:
                plant.sonoff_heater_on = False
                plant.external_sonoff_active = False
                boost_done = True
                ctrl.events["external_boost_completed_utc"] = now_utc
                ctrl.force_replan = True
            elif plant.wp_threeway_valve == "Room":
                if not plant.sonoff_heater_on:
                    ctrl.events["dhw_runs_at_boost_start"] = plant.dhw_runs_started
                    ctrl.force_replan = True
                plant.sonoff_heater_on = True
                plant.external_sonoff_active = True
        elif now_utc >= boost_end and plant.external_sonoff_active:
            plant.sonoff_heater_on = False
            plant.external_sonoff_active = False
            boost_done = True
            ctrl.force_replan = True

        if boost_done and now_utc == shoulder_24h.t_start_utc + 24 * 3600 - 60:
            ctrl.events["dhw_runs_end_of_run"] = plant.dhw_runs_started

    res = run_closed_loop(
        shoulder_24h, mode=l2.SystemMode.SLIM, minute_hook=_week2_hook
    )

    assert res.el_at_negative_epex_kwh > 0.5, (
        f"Expected opportunistic negative-EPEX charging, got "
        f"{res.el_at_negative_epex_kwh:.3f} kWh"
    )
    assert res.weighted_epex_ct_kwh < res.unweighted_epex_ct_kwh
    assert res.max_t_air_wk_overshoot_during_wp_c <= 1.8
    assert res.max_t_air_wk_c <= 22.0
    assert res.max_t_surface_wk_c <= 27.10

    assert "external_boost_completed_utc" in res.events
    assert res.events["sonoff_deferred_dhw_ticks"] > 0
    assert "skip_already_hot" in res.events["dhw_actions"]
    assert res.events["dhw_runs_end_of_run"] == res.events["dhw_runs_at_boost_start"]
    assert res.final_runtime.dhw.last_legionella_60c_utc is not None
    assert res.final_runtime.dhw.last_legionella_60c_utc >= boost_start
    assert "schedule_sonoff" not in res.events["legionella_actions"]
    assert res.sonoff_mutex_violations == 0
    assert res.defrost_veto_violations == 0
    assert res.pvc_overheat_violations == 0
    assert res.min_run_violations == 0

    # 3. BB-owned Sonoff legionella run: P0-3 2-phase mutex + P0-4 62 °C latch.
    leg_scen = _build_scenario(
        name="week2_bb_sonoff_latch",
        start_local_date=datetime.date(2025, 4, 9),
        duration_hours=4,
        point_fn=lambda ts, dt, _df: WeatherPricePoint(
            ts_utc=ts,
            t_out_c=10.0,
            rh_out_pct=70.0,
            v_wind_ms=2.5,
            cloud_cover_frac=0.5,
            p_pv_w=0.0,
            epex_eur_kwh=-0.05 if dt.hour < 4 else 0.25,
        ),
        initial_last_legionella_offset_s=int(6.8 * SECONDS_PER_DAY),
        initial_last_dhw_offset_s=4 * 3600,
        initial_t_air_wk_c=19.8,
        initial_t_floor_wk_c=21.2,
        initial_t_dhw_top_c=54.5,
    )
    latch_retrigger_seen = False
    latched_utc: int | None = None

    def _bb_sonoff_hook(
        now_utc: int,
        mono_s: float,
        plant: SimulatedHousePlant,
        fsm: hp_execution_fsm.HpExecutionFSM,
        mhi_guard: mhi_ac_guard.MhiAcGuard,
        ctrl: SimControl,
    ) -> None:
        nonlocal latch_retrigger_seen, latched_utc
        del mono_s, fsm, mhi_guard
        if ctrl.runtime.dhw.legionella_session_latched and latched_utc is None:
            latched_utc = now_utc
            # Cool tank slightly to 60.8 °C (still >= cutoff - 2 K = 60.0 °C):
            # session-latch MUST keep Sonoff OFF without chattering!
            plant.t_dhw_mean_c = 59.9
            plant.t_dhw_top_c = 60.8
            plant.t_dhw_bot_c = 58.5
            plant.t_dhw_ntc_c = 60.0
        elif (
            latched_utc is not None
            and now_utc <= latched_utc + 180
            and plant.sonoff_heater_on
        ):
            latch_retrigger_seen = True

    leg_res = run_closed_loop(
        leg_scen, mode=l2.SystemMode.SLIM, minute_hook=_bb_sonoff_hook
    )
    assert "schedule_sonoff" in leg_res.events["legionella_actions"]
    assert leg_res.events["sonoff_deferred_dhw_ticks"] > 0
    assert leg_res.events["sonoff_session_latched_seen"] is True
    assert latch_retrigger_seen is False
    assert leg_res.sonoff_mutex_violations == 0
    assert leg_res.total_sonoff_el_kwh > 0.5
    print(
        f"\n[Week 2] {time.perf_counter() - t0_wall:.2f}s | "
        f"solar_veto={sunny_cv_12h} vs {cloudy_cv_12h} slots | "
        f"neg_epex={res.el_at_negative_epex_kwh:.2f} kWh"
    )


def test_week3_epex_outage_faults_and_life_events() -> None:
    """Week 3a: 28h EPEX outage (P0-6), faults, MHI IR (P1-6), guests (P0-11)."""
    t0_wall = time.perf_counter()
    base = build_faults_and_life_scenario(duration_days=2)
    scenario = dataclasses.replace(base, duration_minutes=32 * 60)
    t0 = scenario.t_start_utc  # Mon 2025-01-20 00:00 CET

    # Exact 28-hour EPEX outage: Mon 00:30 -> Tue 04:30 CET, then SLIM recovery.
    outage_start = t0 + 30 * 60
    outage_end = outage_start + 28 * 3600

    # Stale kantoor sensor during workday AC heating (Mon 09:00..10:30, P0-10).
    kt_stale_start = t0 + 9 * 3600
    kt_stale_end = t0 + 10 * 3600 + 30 * 60

    # Offline verdeler_1e manifold (Mon 14:00..15:30).
    v1_off_start = t0 + 14 * 3600
    v1_off_end = t0 + 15 * 3600 + 30 * 60

    # MHI IR manual override on Mon 20:30 -> respected until 23:00 local.
    ir_override_utc = t0 + 20 * 3600 + 30 * 60
    ir_expected_2300 = t0 + 23 * 3600

    # Guests (`Logees`): Tue 05:00 -> Tue 07:00 (52 -> 56 -> 52 °C, P0-11).
    guests_start = t0 + SECONDS_PER_DAY + 5 * 3600
    guests_end = t0 + SECONDS_PER_DAY + 7 * 3600

    cooking_start_utc: int | None = None
    cooking_run_started_mono: float | None = None

    def _week3_hook(
        now_utc: int,
        mono_s: float,
        plant: SimulatedHousePlant,
        fsm: hp_execution_fsm.HpExecutionFSM,
        mhi_guard: mhi_ac_guard.MhiAcGuard,
        ctrl: SimControl,
    ) -> None:
        nonlocal cooking_start_utc, cooking_run_started_mono
        del mhi_guard

        # (a) 28-hour EPEX outage (P0-6).
        if now_utc == outage_start:
            ctrl.epex_outage_active = True
            if ctrl.runtime.forecast_cache is not None:
                ctrl.runtime = dataclasses.replace(
                    ctrl.runtime,
                    forecast_cache=dataclasses.replace(
                        ctrl.runtime.forecast_cache, epex_prices_eur_kwh={}
                    ),
                )
            ctrl.force_replan = True
        elif now_utc == outage_end:
            ctrl.epex_outage_active = False
            ctrl.force_replan = True

        # (b) Stale/frozen kantoor sensor during workday AC heating (P0-10).
        if kt_stale_start <= now_utc < kt_stale_end:
            if l2.ZoneKey.KANTOOR not in plant.stale_zones:
                plant.stale_zones[l2.ZoneKey.KANTOOR] = plant.state_kt.t_air_c
        elif l2.ZoneKey.KANTOOR in plant.stale_zones:
            plant.stale_zones.pop(l2.ZoneKey.KANTOOR, None)
            ctrl.events["kt_stale_recovered"] = True

        # (c) Offline verdeler_1e manifold fault.
        if v1_off_start <= now_utc < v1_off_end:
            plant.offline_manifolds.add("verdeler_1e")
        elif "verdeler_1e" in plant.offline_manifolds:
            plant.offline_manifolds.discard("verdeler_1e")
            ctrl.events["verdeler_1e_recovered"] = True

        # (d) Cooking spike (+1000 W for 35 min) during active < 60 min CV run.
        if (
            cooking_start_utc is None
            and now_utc >= t0 + 2 * 3600
            and fsm.state is l2.ExecutionState.CV_RUNNING
            and ctrl.runtime.execution.run_started_utc is not None
        ):
            elapsed_run_s = now_utc - ctrl.runtime.execution.run_started_utc
            if 600 <= elapsed_run_s <= 1800:
                cooking_start_utc = now_utc
                cooking_run_started_mono = mono_s - float(elapsed_run_s)
                ctrl.events["cooking_peak_injected"] = True

        if cooking_start_utc is not None:
            if now_utc < cooking_start_utc + 35 * 60:
                plant.extra_q_int_wk_w = 1000.0
                if (
                    cooking_run_started_mono is not None
                    and (mono_s - cooking_run_started_mono) < 3540.0
                    and fsm.state
                    not in (
                        l2.ExecutionState.CV_RUNNING,
                        l2.ExecutionState.DEFROST_HOLD,
                    )
                    and plant.true_surface_wk_c() < 26.9
                ):
                    ctrl.events["cooking_aborted_min_run"] = True
            else:
                plant.extra_q_int_wk_w = 0.0

        # (e) Physical MHI IR remote override at Mon 20:30 -> held until 23:00.
        if now_utc == ir_override_utc:
            plant.ac_hvac_mode = "heat"
            plant.ac_target_temp_c = 22.5
            plant.ac_fan_mode = "low"
            ctrl.events["ir_injected"] = True
        if ir_override_utc + 60 <= now_utc < ir_expected_2300 and (
            plant.ac_target_temp_c != 22.5 or plant.ac_hvac_mode != "heat"
        ):
            ctrl.events["ir_overwritten_early"] = True
        if now_utc == ir_expected_2300 + 120:
            ctrl.events["ac_mode_after_2300"] = plant.ac_hvac_mode

        # (f) Logees guest mode (P0-11): 52 -> 56 -> 52 °C save & restore.
        if now_utc == guests_start:
            ctrl.runtime = dataclasses.replace(
                ctrl.runtime,
                mode=dataclasses.replace(
                    ctrl.runtime.mode,
                    guests_active=True,
                    guests_until_utc=guests_end,
                ),
            )
            ctrl.force_replan = True

    res = run_closed_loop(scenario, mode=l2.SystemMode.SLIM, minute_hook=_week3_hook)

    assert res.defrost_veto_violations == 0
    assert res.pvc_overheat_violations == 0
    assert res.sonoff_mutex_violations == 0
    assert res.min_run_violations == 0
    assert res.pump_deadhead_violations == 0
    assert res.max_t_surface_wk_c <= 27.10
    assert res.min_t_air_wk_c >= 16.5

    assert res.events["fallback_horizon_ticks"] >= 100
    assert res.events["flat_price_ticks"] >= 100
    assert res.events["recovered_slim_after_outage"] is True

    assert (
        l2.ZoneKey.KANTOOR,
        l2.ReasonCode.SENSOR_STALE,
    ) in res.events["stale_lockouts"]
    assert res.events["kt_ac_stopped_on_stale"] is True
    assert res.events.get("kt_stale_recovered") is True

    assert res.events["verdeler_1e_lockout_seen"] is True
    assert res.events.get("verdeler_1e_recovered") is True

    assert res.events.get("cooking_peak_injected") is True
    assert res.events.get("cooking_aborted_min_run") is not True

    assert res.events.get("ir_injected") is True
    assert res.events["mhi_override_seen"] is True
    assert res.events["mhi_cmds_during_override"] == 0
    assert res.events.get("ir_overwritten_early") is not True
    assert res.events["mhi_override_released"] is True
    assert res.events.get("ac_mode_after_2300") == "off"

    assert res.events["guest_target_56_seen"] is True
    assert res.events["guest_target_restored_52_seen"] is True
    assert res.events["final_plant_wp_dhw_target_c"] == 52
    assert res.final_runtime.dhw.saved_dhw_target_c is None
    print(
        f"\n[Week 3a] {time.perf_counter() - t0_wall:.2f}s | "
        f"outage_ticks={res.events['fallback_horizon_ticks']} | "
        f"min_wk={res.min_t_air_wk_c:.2f} C"
    )


def test_week3_away_frost_guard_sink_bypass_and_vacation_return() -> None:
    """Week 3b: `-8 °C` Away frost guard (P0-8) & vacation return (P1-4d)."""
    t0_wall = time.perf_counter()
    scenario = build_severe_frost_away_scenario(duration_hours=16)
    t0 = scenario.t_start_utc  # Sun 2025-01-26 22:00 CET
    # Return Mon 2025-01-27 12:00 CET (workday, inside kantoor schedule!).
    vac_return_utc = t0 + 14 * 3600

    min_wk_away = 99.0
    min_kt_away = 99.0
    peak_wk_preheat = -99.0
    wk_at_return: float | None = None
    kt_at_return: float | None = None
    dhw_at_return: float | None = None

    def _frost_hook(
        now_utc: int,
        mono_s: float,
        plant: SimulatedHousePlant,
        fsm: hp_execution_fsm.HpExecutionFSM,
        mhi_guard: mhi_ac_guard.MhiAcGuard,
        ctrl: SimControl,
    ) -> None:
        nonlocal min_wk_away, min_kt_away, peak_wk_preheat
        nonlocal wk_at_return, kt_at_return, dhw_at_return
        del mono_s, fsm, mhi_guard
        if now_utc < vac_return_utc:
            min_wk_away = min(min_wk_away, plant.state_wk.t_air_c)
            min_kt_away = min(min_kt_away, plant.state_kt.t_air_c)
            if now_utc >= vac_return_utc - 6 * 3600:
                peak_wk_preheat = max(peak_wk_preheat, plant.state_wk.t_air_c)
        elif now_utc == vac_return_utc:
            wk_at_return = plant.state_wk.t_air_c
            kt_at_return = plant.state_kt.t_air_c
            dhw_at_return = plant.t_dhw_top_c
            ctrl.runtime = dataclasses.replace(
                ctrl.runtime,
                mode=mode_controller.apply_manual_mode_selection(
                    ctrl.runtime.mode, l2.SystemMode.SLIM, now_utc
                )[0],
            )
            ctrl.force_replan = True

    res = run_closed_loop(
        scenario,
        mode=l2.SystemMode.AFWEZIG,
        minute_hook=_frost_hook,
        initial_away_started_utc=t0 - SECONDS_PER_DAY,
        initial_vacation_return_utc=vac_return_utc,
    )

    assert res.defrost_veto_violations == 0
    assert res.pvc_overheat_violations == 0
    assert res.sonoff_mutex_violations == 0
    assert res.min_run_violations == 0
    assert res.pump_deadhead_violations == 0

    assert min_wk_away >= 14.5, f"wk dropped to {min_wk_away:.2f} °C at -8 °C"
    assert min_kt_away >= 14.5, f"kt dropped to {min_kt_away:.2f} °C at -8 °C"

    assert res.events["vacation_preheat_wk_seen"] is True
    assert res.events["vacation_preheat_kt_ac_seen"] is True
    assert peak_wk_preheat >= 18.0
    assert wk_at_return is not None
    assert wk_at_return >= 18.0
    assert kt_at_return is not None
    assert kt_at_return >= 19.0
    assert dhw_at_return is not None
    assert dhw_at_return >= 48.0

    # Explicit P0-8 Sink-Gate bypass check: even when `wk` is ineligible as
    # anti-pendel sink and a single small upper zone drops below 15.0 °C
    # (`FROST_GUARD`), ZoneArbiter MUST still force WP run (never deferred).
    twin = engine.DigitalTwinEngine()
    twin.estimator_wk.state = contracts.ThermalState(22.5, 28.0, 0.0)
    opts = l2.UserPlannerOptions()
    live_zones = {
        zk: l2.ZoneLiveState(
            zone_key=zk,
            t_air_c=13.8 if zk is l2.ZoneKey.WERKKAMER_1E else 21.0,
            sensor_stale=False,
            manifold_offline=False,
            valve_open=False,
        )
        for zk in l2.CANONICAL_ZONE_KEYS
    }
    demands = {
        zk: l2.ActiveTarget(
            t_set_c=15.5,
            t_comfort_day_c=15.5,
            source=l2.SetpointSource.AWAY,
            reason=l2.ReasonCode.AWAY,
            bathroom_bonus_allowed=False,
        )
        for zk in l2.CANONICAL_ZONE_KEYS
    }
    arb = zone_arbiter.ZoneArbiter().arbitrate(
        demands=demands,
        live_zones=live_zones,
        twin=twin.capture_planning_snapshot(),
        options=opts,
        system_mode=l2.SystemMode.AFWEZIG,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=-8.0,
    )
    assert arb.forced_wp_run is True
    assert arb.cv_active_for_zones is True
    assert (
        arb.zone_intents[l2.ZoneKey.WERKKAMER_1E].kind is l2.ValveIntentKind.FROST_GUARD
    )
    assert arb.zone_intents[l2.ZoneKey.WERKKAMER_1E].valve_open is True
    print(
        f"\n[Week 3b] {time.perf_counter() - t0_wall:.2f}s | "
        f"min_wk={min_wk_away:.2f} C min_kt={min_kt_away:.2f} C | "
        f"return wk={wk_at_return:.2f} C kt={kt_at_return:.2f} C "
        f"dhw={dhw_at_return:.1f} C"
    )


def test_live_clear_mhi_override_releases_ir_override() -> None:
    """Fix P1-6a: explicit `clear_ac_override=True` releases a live IR override."""
    mhi_guard = mhi_ac_guard.MhiAcGuard()
    t0 = time_utils.local_wall_to_utc(2025, 1, 15, 10, 0)
    office_intent = l2.OfficeAcIntent(
        l2.OfficeMode.AC_MAINTAIN,
        "heat",
        20.0,
        "low",
        send_command=True,
        reason=l2.ReasonCode.OFFICE_AC_MAINTAIN,
    )
    tel_idle = l2.ExecutionTelemetry(
        ts_utc=t0,
        heishamon_online=True,
        wp_heating_mode="direct",
        wp_compressor_freq_hz=0.0,
        wp_outlet_temp_c=23.0,
        wp_inlet_temp_c=22.5,
        wp_z1_hvac_mode="off",
        wp_z1_target_temp_c=27,
        wp_operating_mode="Heat only",
        wp_defrosting=False,
        wp_cooling_active=False,
        t_buf_top_raw_c=23.0,
        t_buf_bot_raw_c=22.5,
        dhw=l2.DhwLiveState(
            t_top_c=48.0,
            t_bot_c=44.0,
            t_ntc_c=47.0,
            top_fresh=True,
            ntc_fresh=True,
            threeway_valve="Room",
            heishamon_dhw_target_c=52.0,
            sonoff_heater_on=False,
            wp_internal_heater_on=False,
            sonoff_power_w=0.0,
        ),
        ec_pump_on=False,
        valve_open_by_zone={zk: False for zk in l2.CANONICAL_ZONE_KEYS},
        offline_manifolds=frozenset(),
        t_air_by_zone={zk: 18.8 for zk in l2.CANONICAL_ZONE_KEYS},
        t_surface_wk_c=21.0,
        t_floor_wk_c=21.5,
        t_floor_kt_c=18.0,
        t_floor_proxies_c={},
        ac_hvac_mode="off",
        ac_target_temp_c=None,
        ac_fan_mode=None,
        ac_swing_mode="lowest",
    )

    # Verify explicit `clear_ac_override=True` releases a live IR override
    # immediately without re-latching (P1-6a).
    res1 = mhi_guard.step(office_intent, tel_idle, t0, 0.0)
    assert res1.command is not None
    assert res1.command.hvac_mode == "heat"
    tel_ir = dataclasses.replace(
        tel_idle,
        ts_utc=t0 + 60,
        ac_hvac_mode="heat",
        ac_target_temp_c=23.0,
        ac_fan_mode="medium",
    )
    res2 = mhi_guard.step(office_intent, tel_ir, t0 + 60, 60.0)
    assert res2.override_active is True
    assert res2.command is None
    res3 = mhi_guard.step(
        office_intent,
        dataclasses.replace(tel_ir, ts_utc=t0 + 120),
        t0 + 120,
        120.0,
        clear_override=True,
    )
    assert res3.override_active is False
    assert res3.override_until_utc is None
    assert res3.command is not None
    assert res3.command.target_temp_c == 20.0
