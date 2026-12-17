"""Static defensive decoders for BetonBatterij control contracts.

Imports `domain/control_contracts.py` directly (zero reflection, zero
`get_type_hints`, zero `cast()`). Pure Python (`"requirements": []`) with zero
`homeassistant.*`, `numpy`, or `scipy` imports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from enum import StrEnum
from typing import Literal

from . import (
    primitives,
    zones,
)
from .control_contracts import (
    BoostOverride,
    DhwRuntimeState,
    ExecutionPersistenceState,
    FanModeLiteral,
    ForecastCacheSnapshot,
    KpiDayRecord,
    KpiState,
    ManualOffOverride,
    ManualTempOverride,
    MhiAcCommand,
    ModeState,
    OptimizationGoal,
    OverrideState,
    PriceResolution,
    RhSource,
    RuntimePersistenceState,
    SystemMode,
    TimeBlock,
    UserPlannerOptions,
    WeatherAnchor,
    WeeklySchedule,
    ZoneOverride,
    ZoneProfile,
    default_zone_profiles,
)

_WEEKDAY_MAP: Mapping[str, int] = {
    "0": 0,
    "mon": 0,
    "monday": 0,
    "1": 1,
    "tue": 1,
    "tuesday": 1,
    "2": 2,
    "wed": 2,
    "wednesday": 2,
    "3": 3,
    "thu": 3,
    "thursday": 3,
    "4": 4,
    "fri": 4,
    "friday": 4,
    "5": 5,
    "sat": 5,
    "saturday": 5,
    "6": 6,
    "sun": 6,
    "sunday": 6,
}


def _parse_int(raw: object) -> int | None:
    """Parses a non-boolean exact integer from `int`, integral `float`, or `str`."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw) if (math.isfinite(raw) and raw.is_integer()) else None
    if isinstance(raw, str) and raw.strip():
        try:
            return int(raw.strip())
        except ValueError:
            return None
    return None


def _get_bool(raw: Mapping[str, object], key: str, *, default: bool) -> bool:
    val = raw.get(key)
    return val if isinstance(val, bool) else default


def _get_str(raw: Mapping[str, object], key: str, default: str) -> str:
    val = raw.get(key)
    return val if isinstance(val, str) else default


def _get_int(
    raw: Mapping[str, object],
    key: str,
    default: int,
    *,
    nonneg: bool = False,
) -> int:
    parsed = _parse_int(raw.get(key))
    if parsed is None:
        return default
    return max(0, parsed) if nonneg else parsed


def _get_opt_int(raw: Mapping[str, object], key: str) -> int | None:
    return _parse_int(raw.get(key))


def _get_float(raw: Mapping[str, object], key: str, default: float) -> float:
    parsed = primitives.parse_finite_float(raw.get(key))
    return default if parsed is None else parsed


def _get_opt_float(raw: Mapping[str, object], key: str) -> float | None:
    return primitives.parse_finite_float(raw.get(key))


def _parse_enum[E: StrEnum](raw: object, enum_cls: type[E], default: E) -> E:
    if isinstance(raw, enum_cls):
        return raw
    if isinstance(raw, str):
        try:
            return enum_cls(raw)
        except ValueError:
            return default
    return default


def _parse_zone_key(raw: object) -> zones.ZoneKey | None:
    if isinstance(raw, zones.ZoneKey):
        return raw
    if isinstance(raw, str):
        try:
            return zones.ZoneKey(raw)
        except ValueError:
            return None
    return None


def _parse_fan_mode(raw: object) -> FanModeLiteral | None:
    if raw == "quiet":
        return "quiet"
    if raw == "low":
        return "low"
    if raw == "medium":
        return "medium"
    return None


def _parse_rh_source(raw: object) -> RhSource:
    if raw == "forecast":
        return "forecast"
    if raw == "condition_fallback":
        return "condition_fallback"
    return "default"


def _parse_price_resolution(raw: object) -> PriceResolution:
    if raw == "hour_expanded":
        return "hour_expanded"
    return "quarter"


def _parse_weekday(raw: object) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw <= 6:
        return raw
    if isinstance(raw, str):
        return _WEEKDAY_MAP.get(raw.strip().lower())
    return None


def _parse_hhmm(raw: object, *, is_end: bool = False) -> int | None:
    """Parses minutes-since-midnight from integer minutes or `HH:MM[:SS]`."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return _parse_int(raw)
    if not isinstance(raw, str):
        return None
    parts = raw.strip().split(":")
    if len(parts) not in (2, 3):
        return None
    hour = _parse_int(parts[0])
    minute = _parse_int(parts[1])
    second = _parse_int(parts[2]) if len(parts) == 3 else 0
    if (
        hour is None
        or minute is None
        or second is None
        or not (0 <= minute <= 59 and 0 <= second <= 59)
    ):
        return None
    if hour == 24 and minute == 0 and second == 0:
        return 1440
    if not (0 <= hour <= 23):
        return None
    if is_end and hour == 23 and minute == 59 and second >= 59:
        return 1440
    return hour * 60 + minute


def _decode_time_block(raw: object) -> TimeBlock | None:
    if isinstance(raw, TimeBlock):
        start_min, end_min = int(raw.start_min), int(raw.end_min)
    else:
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            raw_start, raw_end = raw[0], raw[1]
        elif isinstance(raw, Mapping):
            raw_start = raw.get("start_min", raw.get("from"))
            raw_end = raw.get("end_min", raw.get("to"))
        else:
            return None
        start_parsed = _parse_hhmm(raw_start)
        end_parsed = _parse_hhmm(raw_end, is_end=True)
        if start_parsed is None or end_parsed is None:
            return None
        start_min, end_min = start_parsed, end_parsed
    if end_min == 0 and start_min > 0:
        end_min = 1440
    if 0 <= start_min < end_min <= 1440:
        return TimeBlock(start_min, end_min)
    return None


def decode_weekly_schedule(raw: object) -> WeeklySchedule:
    """Parses HA `schedule.get_schedule` or JSON-serialized weekly schedules."""
    if not isinstance(raw, Mapping):
        return WeeklySchedule()
    raw_days = raw.get("days")
    source = raw_days if isinstance(raw_days, Mapping) else raw
    parsed_days: dict[int, tuple[TimeBlock, ...]] = {}
    for raw_day, raw_blocks in source.items():
        weekday = _parse_weekday(raw_day)
        if weekday is None or not isinstance(raw_blocks, (list, tuple)):
            continue
        day_blocks = [
            block
            for item in raw_blocks
            if (block := _decode_time_block(item)) is not None
        ]
        day_blocks.sort(key=lambda b: (b.start_min, b.end_min))
        if day_blocks:
            parsed_days[weekday] = tuple(day_blocks)
    return WeeklySchedule(days=parsed_days)


def _decode_weather_anchor(raw: object) -> WeatherAnchor | None:
    if isinstance(raw, WeatherAnchor):
        return raw
    if not isinstance(raw, Mapping):
        return None
    ts_utc = _parse_int(raw.get("ts_utc"))
    t_out_c = primitives.parse_finite_float(raw.get("t_out_c"))
    v_wind_ms = primitives.parse_finite_float(raw.get("v_wind_ms"))
    cloud_cover_frac = primitives.parse_finite_float(raw.get("cloud_cover_frac"))
    if (
        ts_utc is None
        or t_out_c is None
        or v_wind_ms is None
        or cloud_cover_frac is None
    ):
        return None
    raw_cond = raw.get("condition")
    return WeatherAnchor(
        ts_utc=ts_utc,
        t_out_c=t_out_c,
        v_wind_ms=max(0.0, v_wind_ms),
        rh_pct=primitives.parse_finite_float(raw.get("rh_pct")),
        rh_source=_parse_rh_source(raw.get("rh_source")),
        cloud_cover_frac=min(1.0, max(0.0, cloud_cover_frac)),
        condition=raw_cond if isinstance(raw_cond, str) else "",
    )


def _decode_int_float_map(raw: object) -> dict[int, float]:
    if not isinstance(raw, Mapping):
        return {}
    result: dict[int, float] = {}
    for raw_key, raw_val in raw.items():
        int_key = _parse_int(raw_key)
        float_val = primitives.parse_finite_float(raw_val)
        if int_key is not None and float_val is not None:
            result[int_key] = float_val
    return result


def decode_forecast_cache(
    raw: Mapping[str, object] | None,
) -> ForecastCacheSnapshot | None:
    """Deserializes `ForecastCacheSnapshot` with finite-number filtering."""
    if not isinstance(raw, Mapping):
        return None
    raw_anchors = raw.get("weather_anchors")
    anchors = (
        tuple(
            anchor
            for item in raw_anchors
            if (anchor := _decode_weather_anchor(item)) is not None
        )
        if isinstance(raw_anchors, (list, tuple))
        else ()
    )
    raw_schedules = raw.get("schedules_by_entity")
    schedules = (
        {
            key: decode_weekly_schedule(val)
            for key, val in raw_schedules.items()
            if isinstance(key, str) and isinstance(val, Mapping)
        }
        if isinstance(raw_schedules, Mapping)
        else {}
    )
    solar_period_s = _get_int(raw, "solar_period_s", 3600)
    if solar_period_s <= 0:
        solar_period_s = 3600
    return ForecastCacheSnapshot(
        epex_prices_eur_kwh=_decode_int_float_map(raw.get("epex_prices_eur_kwh")),
        epex_resolution=_parse_price_resolution(raw.get("epex_resolution")),
        epex_fetched_utc=_get_opt_int(raw, "epex_fetched_utc"),
        weather_anchors=anchors,
        weather_fetched_utc=_get_opt_int(raw, "weather_fetched_utc"),
        solar_wh_by_ts=_decode_int_float_map(raw.get("solar_wh_by_ts")),
        solar_period_s=solar_period_s,
        solar_fetched_utc=_get_opt_int(raw, "solar_fetched_utc"),
        schedules_by_entity=schedules,
    )


def _decode_zone_profile(
    base: ZoneProfile,
    raw: Mapping[str, object],
) -> ZoneProfile:
    if "schedule_entity_id" in raw:
        raw_sched = raw["schedule_entity_id"]
        schedule_entity_id = (
            raw_sched.strip()
            if isinstance(raw_sched, str) and raw_sched.strip()
            else None
        )
    else:
        schedule_entity_id = base.schedule_entity_id

    preheat_rate = _get_float(raw, "preheat_rate_c_per_h", base.preheat_rate_c_per_h)
    if preheat_rate <= 0.0:
        preheat_rate = base.preheat_rate_c_per_h

    raw_weekly = raw.get("weekly_schedule")
    weekly_schedule = (
        decode_weekly_schedule(raw_weekly)
        if isinstance(raw_weekly, Mapping)
        else base.weekly_schedule
    )
    return ZoneProfile(
        zone_key=base.zone_key,
        comfort_temp_c=_get_float(raw, "comfort_temp_c", base.comfort_temp_c),
        inactive_temp_c=_get_float(raw, "inactive_temp_c", base.inactive_temp_c),
        away_temp_c=_get_float(raw, "away_temp_c", base.away_temp_c),
        schedule_entity_id=schedule_entity_id,
        use_workday=_get_bool(raw, "use_workday", default=base.use_workday),
        bathroom_bonus_enabled=_get_bool(
            raw, "bathroom_bonus_enabled", default=base.bathroom_bonus_enabled
        ),
        bathroom_bonus_delta_c=_get_float(
            raw, "bathroom_bonus_delta_c", base.bathroom_bonus_delta_c
        ),
        guests_temp_c=_get_float(raw, "guests_temp_c", base.guests_temp_c),
        preheat_rate_c_per_h=preheat_rate,
        preheat_dead_time_min=_get_int(
            raw, "preheat_dead_time_min", base.preheat_dead_time_min, nonneg=True
        ),
        weekly_schedule=weekly_schedule,
    )


def decode_planner_options(
    options: Mapping[str, object] | None,
) -> UserPlannerOptions:
    """Hydrates `UserPlannerOptions` from HA `entry.options` or serialized dict."""
    raw = options if isinstance(options, Mapping) else {}
    d = UserPlannerOptions()
    t_sup_min_c = max(20, _get_int(raw, "t_sup_min_c", d.t_sup_min_c))
    t_sup_max_c = max(t_sup_min_c, _get_int(raw, "t_sup_max_c", d.t_sup_max_c))
    eeprom_daily_cap = max(1, _get_int(raw, "eeprom_daily_cap", d.eeprom_daily_cap))
    bathroom_bonus_delta_c = _get_float(
        raw, "bathroom_bonus_delta_c", d.bathroom_bonus_delta_c
    )

    profiles: dict[zones.ZoneKey, ZoneProfile] = {}
    for zone_key, default_profile in default_zone_profiles().items():
        if zone_key.archetype is zones.ZoneArchetype.BADKAMER:
            profiles[zone_key] = replace(
                default_profile, bathroom_bonus_delta_c=bathroom_bonus_delta_c
            )
        else:
            profiles[zone_key] = default_profile

    raw_zone_overrides = raw.get("zone_profiles") or raw.get("zone_settings")
    if isinstance(raw_zone_overrides, Mapping):
        for raw_key, raw_profile in raw_zone_overrides.items():
            parsed_zone_key = _parse_zone_key(raw_key)
            if parsed_zone_key is not None and isinstance(raw_profile, Mapping):
                profiles[parsed_zone_key] = _decode_zone_profile(
                    profiles[parsed_zone_key], raw_profile
                )

    return UserPlannerOptions(
        optimization_goal=_parse_enum(
            raw.get("optimization_goal"), OptimizationGoal, d.optimization_goal
        ),
        bathroom_bonus_delta_c=bathroom_bonus_delta_c,
        solo_upper_deficit_c=_get_float(
            raw, "solo_upper_deficit_c", d.solo_upper_deficit_c
        ),
        summer_enter_72h_c=_get_float(raw, "summer_enter_72h_c", d.summer_enter_72h_c),
        summer_exit_72h_c=_get_float(raw, "summer_exit_72h_c", d.summer_exit_72h_c),
        summer_exit_wk_deficit_c=_get_float(
            raw, "summer_exit_wk_deficit_c", d.summer_exit_wk_deficit_c
        ),
        eeprom_min_interval_s=_get_int(
            raw, "eeprom_min_interval_s", d.eeprom_min_interval_s, nonneg=True
        ),
        eeprom_daily_cap=eeprom_daily_cap,
        dhw_base_target_c=_get_float(raw, "dhw_base_target_c", d.dhw_base_target_c),
        dhw_guest_target_c=_get_float(raw, "dhw_guest_target_c", d.dhw_guest_target_c),
        legionella_cutoff_c=_get_float(
            raw, "legionella_cutoff_c", d.legionella_cutoff_c
        ),
        watchdog_fallback_t_sup_c=_get_int(
            raw, "watchdog_fallback_t_sup_c", d.watchdog_fallback_t_sup_c
        ),
        t_sup_min_c=t_sup_min_c,
        t_sup_max_c=t_sup_max_c,
        max_surface_temp_c=_get_float(raw, "max_surface_temp_c", d.max_surface_temp_c),
        min_run_s=_get_int(raw, "min_run_s", d.min_run_s, nonneg=True),
        min_off_s=_get_int(raw, "min_off_s", d.min_off_s, nonneg=True),
        zone_profiles=profiles,
    )


def _decode_zone_override(raw: object) -> ZoneOverride | None:
    if isinstance(
        raw,
        (ManualTempOverride, BoostOverride, ManualOffOverride),
    ):
        return raw
    if not isinstance(raw, Mapping):
        return None
    zone_key = _parse_zone_key(raw.get("zone_key"))
    set_at_utc = _parse_int(raw.get("set_at_utc"))
    expires_at_utc = _parse_int(raw.get("expires_at_utc"))
    if zone_key is None or set_at_utc is None or expires_at_utc is None:
        return None
    kind = raw.get("kind")
    if kind == "off":
        return ManualOffOverride(zone_key, set_at_utc, expires_at_utc)
    target_temp_c = primitives.parse_finite_float(raw.get("target_temp_c"))
    if target_temp_c is None:
        return None
    if kind == "boost":
        return BoostOverride(zone_key, target_temp_c, set_at_utc, expires_at_utc)
    if kind == "temp":
        return ManualTempOverride(zone_key, target_temp_c, set_at_utc, expires_at_utc)
    return None


def _decode_mhi_ac_command(raw: object) -> MhiAcCommand | None:
    if isinstance(raw, MhiAcCommand):
        return raw
    if not isinstance(raw, Mapping):
        return None
    raw_mode = raw.get("hvac_mode")
    if raw_mode == "off":
        hvac_mode: Literal["off", "heat"] = "off"
    elif raw_mode == "heat":
        hvac_mode = "heat"
    else:
        return None
    raw_swing = raw.get("swing_mode")
    swing_mode = (
        raw_swing.strip() if isinstance(raw_swing, str) and raw_swing.strip() else None
    )
    return MhiAcCommand(
        hvac_mode=hvac_mode,
        target_temp_c=primitives.parse_finite_float(raw.get("target_temp_c")),
        fan_mode=_parse_fan_mode(raw.get("fan_mode")),
        swing_mode=swing_mode,
    )


def _decode_mode_state(raw: object) -> ModeState:
    d = ModeState()
    if not isinstance(raw, Mapping):
        return d
    raw_ring = raw.get("t_out_72h_ring")
    ring: list[tuple[int, float]] = []
    if isinstance(raw_ring, (list, tuple)):
        for pair in raw_ring:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            ts_utc = _parse_int(pair[0])
            temp_c = primitives.parse_finite_float(pair[1])
            if ts_utc is not None and temp_c is not None:
                ring.append((ts_utc, temp_c))
    return ModeState(
        system_mode=_parse_enum(raw.get("system_mode"), SystemMode, d.system_mode),
        previous_non_away_mode=_parse_enum(
            raw.get("previous_non_away_mode"),
            SystemMode,
            d.previous_non_away_mode,
        ),
        manual_summer_lock=_get_bool(
            raw, "manual_summer_lock", default=d.manual_summer_lock
        ),
        manual_summer_exit_utc=_get_opt_int(raw, "manual_summer_exit_utc"),
        comfort_value_ct_per_c2h=_get_float(
            raw, "comfort_value_ct_per_c2h", d.comfort_value_ct_per_c2h
        ),
        away_started_utc=_get_opt_int(raw, "away_started_utc"),
        vacation_return_utc=_get_opt_int(raw, "vacation_return_utc"),
        guests_active=_get_bool(raw, "guests_active", default=d.guests_active),
        guests_until_utc=_get_opt_int(raw, "guests_until_utc"),
        t_out_72h_ring=tuple(ring),
    )


def _decode_override_state(raw: object) -> OverrideState:
    if not isinstance(raw, Mapping):
        return OverrideState()
    raw_overrides = raw.get("zone_overrides")
    zone_overrides = (
        tuple(
            ov
            for item in raw_overrides
            if (ov := _decode_zone_override(item)) is not None
        )
        if isinstance(raw_overrides, (list, tuple))
        else ()
    )
    return OverrideState(
        zone_overrides=zone_overrides,
        mhi_override_until_utc=_get_opt_int(raw, "mhi_override_until_utc"),
        mhi_last_sent_cmd=_decode_mhi_ac_command(raw.get("mhi_last_sent_cmd")),
        hybrid_last_fan_mode=_parse_fan_mode(raw.get("hybrid_last_fan_mode")),
    )


def _decode_dhw_runtime_state(raw: object) -> DhwRuntimeState:
    d = DhwRuntimeState()
    if not isinstance(raw, Mapping):
        return d
    return DhwRuntimeState(
        saved_dhw_target_c=_get_opt_float(raw, "saved_dhw_target_c"),
        last_dhw_completed_utc=_get_opt_int(raw, "last_dhw_completed_utc"),
        last_legionella_60c_utc=_get_opt_int(raw, "last_legionella_60c_utc"),
        legionella_owned_by_bb=_get_bool(
            raw, "legionella_owned_by_bb", default=d.legionella_owned_by_bb
        ),
        legionella_above_60c_s=_get_int(
            raw, "legionella_above_60c_s", d.legionella_above_60c_s, nonneg=True
        ),
        legionella_session_latched=_get_bool(
            raw, "legionella_session_latched", default=d.legionella_session_latched
        ),
        dhw_hot_streak_s=_get_int(
            raw, "dhw_hot_streak_s", d.dhw_hot_streak_s, nonneg=True
        ),
    )


def _decode_execution_state(raw: object) -> ExecutionPersistenceState:
    d = ExecutionPersistenceState()
    if not isinstance(raw, Mapping):
        return d
    raw_ts = raw.get("eeprom_write_timestamps_24h")
    eeprom_ts = (
        tuple(val for item in raw_ts if (val := _parse_int(item)) is not None)
        if isinstance(raw_ts, (list, tuple))
        else ()
    )
    return ExecutionPersistenceState(
        wp_currently_running=_get_bool(
            raw, "wp_currently_running", default=d.wp_currently_running
        ),
        run_started_utc=_get_opt_int(raw, "run_started_utc"),
        run_stopped_utc=_get_opt_int(raw, "run_stopped_utc"),
        harvest_started_utc=_get_opt_int(raw, "harvest_started_utc"),
        harvest_stopped_utc=_get_opt_int(raw, "harvest_stopped_utc"),
        defrost_ended_utc=_get_opt_int(raw, "defrost_ended_utc"),
        last_z1_write_utc=_get_opt_int(raw, "last_z1_write_utc"),
        last_z1_target_c=_get_opt_int(raw, "last_z1_target_c"),
        last_summer_exercise_utc=_get_opt_int(raw, "last_summer_exercise_utc"),
        eeprom_write_timestamps_24h=eeprom_ts,
    )


def _decode_zone_count_map(raw: object) -> dict[zones.ZoneKey, int]:
    if not isinstance(raw, Mapping):
        return {}
    result: dict[zones.ZoneKey, int] = {}
    for raw_key, raw_val in raw.items():
        zone_key = _parse_zone_key(raw_key)
        int_val = _parse_int(raw_val)
        if zone_key is not None and int_val is not None and int_val >= 0:
            result[zone_key] = int_val
    return result


def _decode_kpi_day_record(raw: object) -> KpiDayRecord:
    d = KpiDayRecord()
    if not isinstance(raw, Mapping):
        return d
    return KpiDayRecord(
        day_local=_get_str(raw, "day_local", d.day_local),
        epex_weighted_num=_get_float(raw, "epex_weighted_num", d.epex_weighted_num),
        epex_weighted_den=_get_float(raw, "epex_weighted_den", d.epex_weighted_den),
        epex_price_sum_ct=_get_float(raw, "epex_price_sum_ct", d.epex_price_sum_ct),
        epex_price_count=_get_int(
            raw, "epex_price_count", d.epex_price_count, nonneg=True
        ),
        starts_today=_get_int(raw, "starts_today", d.starts_today, nonneg=True),
        comfort_hits_by_zone=_decode_zone_count_map(raw.get("comfort_hits_by_zone")),
        comfort_total_by_zone=_decode_zone_count_map(raw.get("comfort_total_by_zone")),
    )


def _decode_kpi_state(raw: object) -> KpiState:
    if not isinstance(raw, Mapping):
        return KpiState()
    raw_hist = raw.get("history_7d")
    history_7d = (
        tuple(
            _decode_kpi_day_record(item)
            for item in raw_hist[-7:]
            if isinstance(item, Mapping)
        )
        if isinstance(raw_hist, (list, tuple))
        else ()
    )
    return KpiState(
        today=_decode_kpi_day_record(raw.get("today")),
        history_7d=history_7d,
        last_valid_epex_weighted_ct_kwh=_get_opt_float(
            raw, "last_valid_epex_weighted_ct_kwh"
        ),
        last_ops_counter=_get_opt_int(raw, "last_ops_counter"),
        last_epex_quarter_utc=_get_opt_int(raw, "last_epex_quarter_utc"),
        last_comfort_quarter_utc=_get_opt_int(raw, "last_comfort_quarter_utc"),
    )


def decode_runtime_state(
    raw: Mapping[str, object] | None,
) -> RuntimePersistenceState:
    """Deserializes runtime store state with fail-safe `active_control=False`."""
    if not isinstance(raw, Mapping):
        return RuntimePersistenceState()
    raw_cache = raw.get("forecast_cache")
    return RuntimePersistenceState(
        active_control=_get_bool(raw, "active_control", default=False),
        mode=_decode_mode_state(raw.get("mode")),
        overrides=_decode_override_state(raw.get("overrides")),
        dhw=_decode_dhw_runtime_state(raw.get("dhw")),
        execution=_decode_execution_state(raw.get("execution")),
        forecast_cache=(
            decode_forecast_cache(raw_cache) if isinstance(raw_cache, Mapping) else None
        ),
        kpi=_decode_kpi_state(raw.get("kpi")),
    )
