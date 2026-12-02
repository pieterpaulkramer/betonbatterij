"""Pure-Python serialization and defensive hydration codec for Layer-2a contracts.

Owns all reflection-based dataclass hydration, strict numeric/enum parsing,
schedule parsing, override serialization/deserialization, and Store v2
round-trip helpers. Depends strictly on `domain/time_utils.py` and
`domain/zones.py` (strictly acyclic DAG with zero `layer2_contracts`,
`homeassistant.*`, `numpy`, or `scipy` imports).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import MISSING, fields, is_dataclass, replace
from enum import StrEnum
from functools import lru_cache
from types import UnionType
from typing import (
    Any,
    Literal,
    TypeAliasType,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from custom_components.betonbatterij.domain import time_utils, zones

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

_NONNEG_INT_FIELDS: frozenset[str] = frozenset(
    {
        "sonoff_run_elapsed_s",
        "legionella_above_60c_s",
        "dhw_hot_streak_s",
        "hybrid_ac_last_switch_utc",
        "epex_price_count",
        "starts_today",
        "preheat_dead_time_min",
        "eeprom_min_interval_s",
        "min_run_s",
        "min_off_s",
    }
)

_OVERRIDE_CLASS_NAMES: frozenset[str] = frozenset(
    {"ManualTempOverride", "BoostOverride", "ManualOffOverride"}
)


def to_dict(obj: Any) -> dict[str, Any]:
    """Serializes a Layer-2a dataclass or mapping to JSON-safe primitives."""
    return cast(dict[str, Any], time_utils.to_jsonable(obj))


runtime_state_to_dict = to_dict
forecast_cache_to_dict = to_dict
user_planner_options_to_dict = to_dict
zone_override_to_dict = to_dict
mhi_ac_command_to_dict = to_dict


@lru_cache(maxsize=32)
def _cached_hints(cls: Any) -> Mapping[str, Any]:
    return get_type_hints(cls)


@lru_cache(maxsize=8)
def _time_block_cls_for(schedule_cls: Any) -> Any:
    days_hint = _cached_hints(schedule_cls)["days"]
    tuple_hint = get_args(days_hint)[1]
    return get_args(tuple_hint)[0]


def parse_int(raw: Any) -> int | None:
    """Parses a non-boolean exact integer from `int`, integral `float`, or `str`."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if math.isfinite(raw) and raw.is_integer():
            return int(raw)
        return None
    if isinstance(raw, str) and raw.strip():
        try:
            return int(raw.strip())
        except ValueError:
            return None
    return None


def parse_enum[E: StrEnum](raw: Any, enum_cls: type[E], default: E) -> E:
    """Parses `raw` into `enum_cls`, falling back to `default` when invalid."""
    if isinstance(raw, enum_cls):
        return raw
    if isinstance(raw, str):
        try:
            return enum_cls(raw)
        except ValueError:
            return default
    return default


def parse_zone_key(raw: Any) -> zones.ZoneKey | None:
    """Parses a canonical `ZoneKey`, or returns `None` if unrecognized."""
    if isinstance(raw, zones.ZoneKey):
        return raw
    if isinstance(raw, str):
        try:
            return zones.ZoneKey(raw)
        except ValueError:
            return None
    return None


def parse_weekday(raw: Any) -> int | None:
    """Parses an ISO weekday (`0=Mon .. 6=Sun`) from int or name string."""
    if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw <= 6:
        return raw
    if isinstance(raw, str):
        return _WEEKDAY_MAP.get(raw.strip().lower())
    return None


def parse_hhmm(raw: Any, *, is_end: bool = False) -> int | None:
    """Parses minutes-since-midnight from integer minutes or `HH:MM[:SS]`."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return parse_int(raw)
    if not isinstance(raw, str):
        return None
    parts = raw.strip().split(":")
    if len(parts) not in (2, 3):
        return None
    hour = parse_int(parts[0])
    minute = parse_int(parts[1])
    second = parse_int(parts[2]) if len(parts) == 3 else 0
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


def parse_time_block[T](time_block_cls: type[T], raw: Any) -> T | None:
    """Parses one half-open `[start_min, end_min)` block into `time_block_cls`."""
    if isinstance(raw, time_block_cls):
        raw_block = cast(Any, raw)
        start_min = int(raw_block.start_min)
        end_min = int(raw_block.end_min)
    else:
        raw_bounds: tuple[Any, Any] | None
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            raw_bounds = (raw[0], raw[1])
        elif isinstance(raw, Mapping):
            raw_bounds = (
                raw.get("start_min", raw.get("from")),
                raw.get("end_min", raw.get("to")),
            )
        else:
            raw_bounds = None
        if raw_bounds is None:
            return None
        start_parsed = parse_hhmm(raw_bounds[0])
        end_parsed = parse_hhmm(raw_bounds[1], is_end=True)
        if start_parsed is None or end_parsed is None:
            return None
        start_min = start_parsed
        end_min = end_parsed
    if end_min == 0 and start_min > 0:
        end_min = 1440
    if 0 <= start_min < end_min <= 1440:
        return cast(T, cast(Any, time_block_cls)(start_min, end_min))
    return None


def parse_weekly_schedule[T](
    schedule_cls: type[T],
    time_block_cls: type[Any],
    raw: Mapping[Any, Any] | None,
) -> T:
    """Parses HA `schedule.get_schedule` or JSON-serialized weekly schedules."""
    if not isinstance(raw, Mapping):
        return schedule_cls()
    if isinstance(raw.get("days"), Mapping):
        raw_mapping: Mapping[Any, Any] = raw["days"]
    else:
        raw_mapping = raw
    parsed_days: dict[int, tuple[Any, ...]] = {}
    for raw_day, raw_blocks in raw_mapping.items():
        weekday = parse_weekday(raw_day)
        if weekday is None or not isinstance(raw_blocks, (list, tuple)):
            continue
        day_blocks: list[Any] = []
        for raw_item in raw_blocks:
            parsed_block = parse_time_block(time_block_cls, raw_item)
            if parsed_block is not None:
                day_blocks.append(parsed_block)
        day_blocks.sort(
            key=lambda time_block: (time_block.start_min, time_block.end_min)
        )
        if day_blocks:
            parsed_days[weekday] = tuple(day_blocks)
    return cast(T, cast(Any, schedule_cls)(days=parsed_days))


def parse_weather_anchor[T](anchor_cls: type[T], raw: Any) -> T | None:
    """Parses a single serialized `WeatherAnchor` mapping."""
    if isinstance(raw, anchor_cls):
        return raw
    if not isinstance(raw, Mapping):
        return None
    timestamp_utc = parse_int(raw.get("ts_utc"))
    outdoor_temp_c = time_utils.parse_finite_float(raw.get("t_out_c"))
    wind_speed_ms = time_utils.parse_finite_float(raw.get("v_wind_ms"))
    cloud_cover_frac = time_utils.parse_finite_float(raw.get("cloud_cover_frac"))
    if (
        timestamp_utc is None
        or outdoor_temp_c is None
        or wind_speed_ms is None
        or cloud_cover_frac is None
    ):
        return None
    raw_rh_source = raw.get("rh_source")
    if raw_rh_source in ("forecast", "condition_fallback", "default"):
        rh_source = raw_rh_source
    else:
        rh_source = "default"
    raw_condition = raw.get("condition")
    condition = raw_condition if isinstance(raw_condition, str) else ""
    return cast(
        T,
        cast(Any, anchor_cls)(
            timestamp_utc,
            outdoor_temp_c,
            max(0.0, wind_speed_ms),
            time_utils.parse_finite_float(raw.get("rh_pct")),
            rh_source,
            min(1.0, max(0.0, cloud_cover_frac)),
            condition,
        ),
    )


def parse_zone_override(
    raw: Any,
    *,
    temp_cls: type[Any],
    boost_cls: type[Any],
    off_cls: type[Any],
) -> Any | None:
    """Parses a single serialized `ZoneOverride` (`temp` | `boost` | `off`)."""
    if isinstance(raw, (temp_cls, boost_cls, off_cls)):
        return raw
    if not isinstance(raw, Mapping):
        return None
    zone_key = parse_zone_key(raw.get("zone_key"))
    set_at_utc = parse_int(raw.get("set_at_utc"))
    expires_at_utc = parse_int(raw.get("expires_at_utc"))
    if zone_key is None or set_at_utc is None or expires_at_utc is None:
        return None
    override_kind = raw.get("kind")
    if override_kind == "off":
        return off_cls(zone_key, set_at_utc, expires_at_utc)
    target_temp_c = time_utils.parse_finite_float(raw.get("target_temp_c"))
    if target_temp_c is None:
        return None
    if override_kind == "boost":
        return boost_cls(zone_key, target_temp_c, set_at_utc, expires_at_utc)
    if override_kind == "temp":
        return temp_cls(zone_key, target_temp_c, set_at_utc, expires_at_utc)
    return None


def parse_mhi_ac_command[T](cmd_cls: type[T], raw: Any) -> T | None:
    """Parses a serialized `MhiAcCommand` mapping, returning `None` if invalid."""
    if isinstance(raw, cmd_cls):
        return raw
    if not isinstance(raw, Mapping):
        return None
    hvac_mode = raw.get("hvac_mode")
    if hvac_mode not in ("off", "heat"):
        return None
    target_temp_c = time_utils.parse_finite_float(raw.get("target_temp_c"))
    raw_fan_mode = raw.get("fan_mode")
    fan_mode = raw_fan_mode if raw_fan_mode in ("quiet", "low", "medium") else None
    raw_swing_mode = raw.get("swing_mode")
    if isinstance(raw_swing_mode, str) and raw_swing_mode.strip():
        swing_mode: str | None = raw_swing_mode.strip()
    else:
        swing_mode = None
    return cast(
        T,
        cast(Any, cmd_cls)(
            hvac_mode=hvac_mode,
            target_temp_c=target_temp_c,
            fan_mode=fan_mode,
            swing_mode=swing_mode,
        ),
    )


def _hydrate_zone_profile(base: Any, raw: Mapping[str, Any]) -> Any:
    """Hydrates one `ZoneProfile` onto `base` using canonical field keys."""
    normalized_mapping = dict(raw)
    if "schedule_entity_id" in normalized_mapping:
        raw_schedule_entity = normalized_mapping["schedule_entity_id"]
        if isinstance(raw_schedule_entity, str) and raw_schedule_entity.strip():
            normalized_mapping["schedule_entity_id"] = raw_schedule_entity.strip()
        else:
            normalized_mapping["schedule_entity_id"] = None
    normalized_mapping.pop("zone_key", None)
    hydrated_profile = hydrate_dataclass(type(base), normalized_mapping, defaults=base)
    if hydrated_profile.preheat_rate_c_per_h <= 0.0:
        return replace(
            hydrated_profile,
            preheat_rate_c_per_h=base.preheat_rate_c_per_h,
        )
    return hydrated_profile


def _unwrap_type_alias(type_expr: Any) -> Any:
    while isinstance(type_expr, TypeAliasType):
        type_expr = type_expr.__value__
    return type_expr


def _coerce_tuple(
    element_type: Any,
    raw_sequence: list[Any] | tuple[Any, ...],
    default: Any,
) -> Any:
    element_type = _unwrap_type_alias(element_type)
    element_origin = get_origin(element_type)
    if element_origin in (Union, UnionType):
        arm_map = {
            getattr(type_arg, "__name__", ""): type_arg
            for type_arg in get_args(element_type)
        }
        if _OVERRIDE_CLASS_NAMES.issubset(arm_map):
            parsed_overrides: list[Any] = []
            for item in raw_sequence:
                parsed_override = parse_zone_override(
                    item,
                    temp_cls=arm_map["ManualTempOverride"],
                    boost_cls=arm_map["BoostOverride"],
                    off_cls=arm_map["ManualOffOverride"],
                )
                if parsed_override is not None:
                    parsed_overrides.append(parsed_override)
            return tuple(parsed_overrides)

    element_name = getattr(element_type, "__name__", "")
    if element_name == "WeatherAnchor":
        parsed_anchors: list[Any] = []
        for item in raw_sequence:
            parsed_anchor = parse_weather_anchor(element_type, item)
            if parsed_anchor is not None:
                parsed_anchors.append(parsed_anchor)
        return tuple(parsed_anchors)
    if element_name == "KpiDayRecord":
        return tuple(
            hydrate_dataclass(element_type, item)
            for item in raw_sequence[-7:]
            if isinstance(item, Mapping)
        )
    if element_type is int:
        parsed_ints: list[int] = []
        for item in raw_sequence:
            int_value = parse_int(item)
            if int_value is not None:
                parsed_ints.append(int_value)
        return tuple(parsed_ints)
    if element_origin is tuple and get_args(element_type) == (int, float):
        parsed_pairs: list[tuple[int, float]] = []
        for pair in raw_sequence:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            timestamp_utc = parse_int(pair[0])
            float_value = time_utils.parse_finite_float(pair[1])
            if timestamp_utc is not None and float_value is not None:
                parsed_pairs.append((timestamp_utc, float_value))
        return tuple(parsed_pairs)
    return default


def _coerce_mapping(
    key_type: Any,
    val_type: Any,
    raw_mapping: Mapping[Any, Any],
    default: Any,
) -> Any:
    if key_type is int and val_type is float:
        int_float_map: dict[int, float] = {}
        for raw_key, raw_value in raw_mapping.items():
            int_key = parse_int(raw_key)
            float_value = time_utils.parse_finite_float(raw_value)
            if int_key is not None and float_value is not None:
                int_float_map[int_key] = float_value
        return int_float_map
    if key_type is zones.ZoneKey and val_type is int:
        zone_count_map: dict[zones.ZoneKey, int] = {}
        for raw_key, raw_value in raw_mapping.items():
            zone_key = parse_zone_key(raw_key)
            int_value = parse_int(raw_value)
            if zone_key is not None and int_value is not None and int_value >= 0:
                zone_count_map[zone_key] = int_value
        return zone_count_map
    if key_type is str and getattr(val_type, "__name__", "") == "WeeklySchedule":
        time_block_cls = _time_block_cls_for(val_type)
        return {
            raw_key: parse_weekly_schedule(val_type, time_block_cls, raw_value)
            for raw_key, raw_value in raw_mapping.items()
            if isinstance(raw_key, str) and isinstance(raw_value, Mapping)
        }
    return default


def _coerce_model_or_container(
    field_type: Any,
    type_origin: Any,
    type_args: tuple[Any, ...],
    raw_value: Any,
    default: Any,
) -> Any:
    type_name = getattr(field_type, "__name__", "")
    if type_name == "WeeklySchedule":
        if isinstance(raw_value, Mapping):
            return parse_weekly_schedule(
                field_type, _time_block_cls_for(field_type), raw_value
            )
        return default
    if type_name == "ForecastCacheSnapshot":
        return hydrate_forecast_cache(field_type, raw_value)
    if type_name == "MhiAcCommand":
        parsed_cmd = parse_mhi_ac_command(field_type, raw_value)
        if parsed_cmd is not None:
            return parsed_cmd
        return default if isinstance(default, field_type) else None
    if isinstance(field_type, type) and is_dataclass(field_type):
        default_instance = default if isinstance(default, field_type) else None
        return hydrate_dataclass(field_type, raw_value, defaults=default_instance)
    if (
        type_origin is tuple
        and len(type_args) == 2
        and type_args[1] is Ellipsis
        and isinstance(raw_value, (list, tuple))
    ):
        return _coerce_tuple(type_args[0], raw_value, default)
    if (
        type_origin is Mapping
        and len(type_args) == 2
        and isinstance(raw_value, Mapping)
    ):
        return _coerce_mapping(type_args[0], type_args[1], raw_value, default)
    return default


def _coerce_value(
    field_type: Any,
    raw_value: Any,
    default: Any,
    field_name: str,
) -> Any:
    field_type = _unwrap_type_alias(field_type)
    type_origin = get_origin(field_type)
    type_args = get_args(field_type)
    if type_origin in (Union, UnionType):
        if raw_value is None and type(None) in type_args:
            return None
        non_none_types = [
            type_arg for type_arg in type_args if type_arg is not type(None)
        ]
        if len(non_none_types) == 1:
            return _coerce_value(non_none_types[0], raw_value, default, field_name)
        return default
    if type_origin is Literal:
        return raw_value if raw_value in type_args else default
    if field_type is bool:
        return raw_value if isinstance(raw_value, bool) else default
    if field_type is int:
        int_value = parse_int(raw_value)
        if int_value is None:
            return default
        return max(0, int_value) if field_name in _NONNEG_INT_FIELDS else int_value
    if field_type is float:
        float_value = time_utils.parse_finite_float(raw_value)
        return float_value if float_value is not None else default
    if field_type is str:
        return raw_value if isinstance(raw_value, str) else default
    if isinstance(field_type, type) and issubclass(field_type, StrEnum):
        return parse_enum(raw_value, field_type, default)
    return _coerce_model_or_container(
        field_type, type_origin, type_args, raw_value, default
    )


def hydrate_dataclass[T](
    cls: type[T],
    raw: Any,
    defaults: T | None = None,
) -> T:
    """Defensively hydrates dataclass `cls` from `raw`, falling back to defaults."""
    if not isinstance(raw, Mapping):
        return defaults if defaults is not None else cls()
    type_hints = _cached_hints(cast(Any, cls))
    hydrated_kwargs: dict[str, Any] = {}
    for dc_field in fields(cast(Any, cls)):
        if not dc_field.init:
            continue
        if defaults is not None:
            default_value = getattr(defaults, dc_field.name)
        elif dc_field.default is not MISSING:
            default_value = dc_field.default
        elif dc_field.default_factory is not MISSING:
            default_value = dc_field.default_factory()
        else:
            default_value = None
        if dc_field.name in raw:
            hydrated_kwargs[dc_field.name] = _coerce_value(
                type_hints[dc_field.name],
                raw[dc_field.name],
                default_value,
                dc_field.name,
            )
        else:
            hydrated_kwargs[dc_field.name] = default_value
    return cls(**hydrated_kwargs)


def hydrate_forecast_cache[T](
    cls: type[T],
    raw: Mapping[str, Any] | None,
) -> T | None:
    """Deserializes `ForecastCacheSnapshot` with finite-number filtering."""
    if not isinstance(raw, Mapping):
        return None
    snapshot = hydrate_dataclass(cls, raw)
    snapshot_any = cast(Any, snapshot)
    if snapshot_any.solar_period_s <= 0:
        return cast(T, replace(snapshot_any, solar_period_s=3600))
    return snapshot


def hydrate_user_planner_options[T](
    cls: type[T],
    options: Mapping[str, Any] | None,
    *,
    default_profiles: Mapping[zones.ZoneKey, Any],
) -> T:
    """Hydrates `UserPlannerOptions` from HA `entry.options` or serialized dict."""
    raw_options = options if isinstance(options, Mapping) else {}
    scalar_payload = {
        key: value
        for key, value in raw_options.items()
        if key not in ("zone_profiles", "zone_settings")
    }
    scalars = hydrate_dataclass(cls, scalar_payload)
    scalars_any = cast(Any, scalars)
    min_supply_c = max(20, int(scalars_any.t_sup_min_c))
    max_supply_c = max(min_supply_c, int(scalars_any.t_sup_max_c))
    eeprom_cap = max(1, int(scalars_any.eeprom_daily_cap))
    bathroom_bonus_delta_c = float(scalars_any.bathroom_bonus_delta_c)

    profiles: dict[zones.ZoneKey, Any] = {}
    for zone_key, default_profile in default_profiles.items():
        if zone_key.archetype is zones.ZoneArchetype.BADKAMER:
            profiles[zone_key] = replace(
                default_profile,
                bathroom_bonus_delta_c=bathroom_bonus_delta_c,
            )
        else:
            profiles[zone_key] = default_profile

    raw_zone_overrides = raw_options.get("zone_settings") or raw_options.get(
        "zone_profiles"
    )
    if isinstance(raw_zone_overrides, Mapping):
        for raw_zone_key, raw_override_mapping in raw_zone_overrides.items():
            parsed_zone_key = parse_zone_key(raw_zone_key)
            if parsed_zone_key is not None and isinstance(
                raw_override_mapping, Mapping
            ):
                profiles[parsed_zone_key] = _hydrate_zone_profile(
                    profiles[parsed_zone_key], raw_override_mapping
                )
    return cast(
        T,
        replace(
            scalars_any,
            t_sup_min_c=min_supply_c,
            t_sup_max_c=max_supply_c,
            eeprom_daily_cap=eeprom_cap,
            zone_profiles=profiles,
        ),
    )


def hydrate_runtime_state[T](
    cls: type[T],
    raw: Mapping[str, Any] | None,
) -> T:
    """Deserializes Store v2 state with fail-safe `active_control=False`."""
    if not isinstance(raw, Mapping):
        return cls()
    state = hydrate_dataclass(cls, raw)
    state_any = cast(Any, state)
    raw_active_control = raw.get("active_control")
    raw_legacy_dry_run = raw.get("dry_run")
    if isinstance(raw_active_control, bool):
        active_control = raw_active_control
    elif "active_control" not in raw and isinstance(raw_legacy_dry_run, bool):
        active_control = not raw_legacy_dry_run
    else:
        active_control = False
    if state_any.active_control is active_control:
        return state
    return cast(T, replace(state_any, active_control=active_control))


__all__ = [
    "forecast_cache_to_dict",
    "hydrate_dataclass",
    "hydrate_forecast_cache",
    "hydrate_runtime_state",
    "hydrate_user_planner_options",
    "mhi_ac_command_to_dict",
    "parse_enum",
    "parse_hhmm",
    "parse_int",
    "parse_mhi_ac_command",
    "parse_time_block",
    "parse_weather_anchor",
    "parse_weekday",
    "parse_weekly_schedule",
    "parse_zone_key",
    "parse_zone_override",
    "runtime_state_to_dict",
    "to_dict",
    "user_planner_options_to_dict",
    "zone_override_to_dict",
]
