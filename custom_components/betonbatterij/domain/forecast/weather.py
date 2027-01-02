"""Pure-Python hourly weather anchor parsing, interpolation, and caching.

Owns wind-unit conversion, RH/cloud fallback resolution, 15-minute midpoint
linear interpolation with ZOH head/tail guards, live outdoor start-anchoring,
and timestamp-merged weather cache persistence. Pure Python
(`"requirements": []`) with zero `homeassistant.*`, `numpy`, `scipy`, or
cross-subpackage imports.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

from .. import (
    primitives,
    time_utils,
)
from ..control_contracts import (
    ForecastCacheSnapshot,
    RhSource,
    WeatherAnchor,
)

FALLBACK_OUTDOOR_TEMP_C: float = 8.0

WEATHER_MAX_CACHE_AGE_S: int = 86_400
WEATHER_HEAD_ZOH_MAX_S: int = 2700
WEATHER_TAIL_ZOH_MAX_S: int = 2700
START_ANCHOR_MAX_DELTA_C: float = 2.5
START_ANCHOR_DECAY_SLOTS: int = 4

DEFAULT_RH_PCT: float = 80.0
DEFAULT_WIND_MS: float = 3.0
DEFAULT_CLOUD_COVER_FRAC: float = 0.50

RH_CONDITION_MAP: Final[Mapping[str, float]] = MappingProxyType(
    {
        "fog": 96.0,
        "mist": 96.0,
        "rainy": 92.0,
        "pouring": 92.0,
        "snowy-rainy": 92.0,
        "hail": 92.0,
        "snowy": 85.0,
        "cloudy": 85.0,
        "partlycloudy": 78.0,
        "sunny": 70.0,
        "clear-night": 70.0,
    }
)
CLOUD_CONDITION_MAP: Final[Mapping[str, float]] = MappingProxyType(
    {
        "sunny": 0.05,
        "clear-night": 0.05,
        "partlycloudy": 0.45,
        "cloudy": 0.85,
        "rainy": 0.95,
        "pouring": 0.95,
        "fog": 0.95,
        "mist": 0.95,
        "snowy": 0.95,
        "snowy-rainy": 0.95,
        "hail": 0.95,
    }
)
_WIND_UNIT_TO_MS_SCALE: Final[Mapping[str, float]] = MappingProxyType(
    {
        "m/s": 1.0,
        "mps": 1.0,
        "km/h": 1.0 / 3.6,
        "kmh": 1.0 / 3.6,
        "kph": 1.0 / 3.6,
        "mph": 0.44704,
        "mi/h": 0.44704,
        "kn": 0.514444,
        "kt": 0.514444,
        "kts": 0.514444,
        "knots": 0.514444,
        "ft/s": 0.3048,
    }
)


@dataclass(frozen=True, slots=True)
class InterpolatedWeather:
    """Interpolated weather sample at one 15-minute slot midpoint."""

    t_out_c: float
    rh_pct: float
    rh_source: RhSource
    v_wind_ms: float
    cloud_cover_frac: float


def convert_wind_speed_to_ms(
    value: float | None,
    unit: str | None = "m/s",
) -> float:
    """Converts wind speed into `m/s`, defaulting to `3.0 m/s` on invalid data."""
    wind_speed_raw = primitives.parse_finite_float(value)
    if wind_speed_raw is None or wind_speed_raw < 0.0 or not isinstance(unit, str):
        return DEFAULT_WIND_MS
    unit_scale = _WIND_UNIT_TO_MS_SCALE.get(unit.strip().lower())
    if unit_scale is None:
        return DEFAULT_WIND_MS
    return wind_speed_raw * unit_scale


def resolve_rh_from_weather(
    humidity_pct: float | None,
    condition: str | None,
) -> tuple[float, RhSource]:
    """Resolves outdoor RH [%] with 5-tier condition fallback (`96/92/85/78/70`)."""
    parsed_humidity_pct = primitives.parse_finite_float(humidity_pct)
    if parsed_humidity_pct is not None and 0.0 <= parsed_humidity_pct <= 100.0:
        return parsed_humidity_pct, "forecast"
    if isinstance(condition, str):
        fallback_humidity_pct = RH_CONDITION_MAP.get(condition.strip().lower())
        if fallback_humidity_pct is not None:
            return fallback_humidity_pct, "condition_fallback"
    return DEFAULT_RH_PCT, "default"


def resolve_cloud_cover_frac(
    cloud_coverage_pct: float | None,
    condition: str | None,
) -> float:
    """Resolves cloud-cover fraction `[0.0, 1.0]` from percentage or condition."""
    parsed_coverage_pct = primitives.parse_finite_float(cloud_coverage_pct)
    if parsed_coverage_pct is not None and 0.0 <= parsed_coverage_pct <= 100.0:
        return max(0.0, min(1.0, parsed_coverage_pct / 100.0))
    if isinstance(condition, str):
        fallback_cloud_frac = CLOUD_CONDITION_MAP.get(condition.strip().lower())
        if fallback_cloud_frac is not None:
            return fallback_cloud_frac
    return DEFAULT_CLOUD_COVER_FRAC


def parse_weather_anchor(
    raw: Mapping[str, Any],
    *,
    wind_unit: str | None = "m/s",
) -> WeatherAnchor | None:
    """Normalizes one raw HA hourly weather forecast row into `WeatherAnchor`."""
    anchor_ts_utc = time_utils.parse_ts_utc(raw.get("ts_utc"))
    if anchor_ts_utc is None:
        anchor_ts_utc = time_utils.parse_ts_utc(raw.get("datetime"))
    outdoor_temp_c = primitives.parse_finite_float(
        raw.get("temperature", raw.get("t_out_c"))
    )
    if anchor_ts_utc is None or outdoor_temp_c is None:
        return None

    raw_condition = raw.get("condition")
    if isinstance(raw_condition, str):
        condition_key = raw_condition.strip().lower()
    else:
        condition_key = ""

    humidity_pct, humidity_source = resolve_rh_from_weather(
        primitives.parse_finite_float(raw.get("humidity", raw.get("rh_pct"))),
        condition_key,
    )
    raw_wind_unit = raw.get("wind_speed_unit")
    if isinstance(raw_wind_unit, str) and raw_wind_unit.strip():
        effective_wind_unit: str | None = raw_wind_unit.strip()
    else:
        effective_wind_unit = wind_unit or "m/s"
    wind_speed_ms = convert_wind_speed_to_ms(
        primitives.parse_finite_float(raw.get("wind_speed", raw.get("v_wind_ms"))),
        effective_wind_unit,
    )

    direct_cloud_frac = primitives.parse_finite_float(raw.get("cloud_cover_frac"))
    if direct_cloud_frac is not None:
        cloud_cover_frac = max(0.0, min(1.0, direct_cloud_frac))
    else:
        cloud_cover_frac = resolve_cloud_cover_frac(
            primitives.parse_finite_float(raw.get("cloud_coverage")),
            condition_key,
        )

    if humidity_source == "forecast":
        forecast_rh_pct: float | None = humidity_pct
    else:
        forecast_rh_pct = None

    return WeatherAnchor(
        ts_utc=anchor_ts_utc,
        t_out_c=outdoor_temp_c,
        v_wind_ms=wind_speed_ms,
        rh_pct=forecast_rh_pct,
        rh_source=humidity_source,
        cloud_cover_frac=cloud_cover_frac,
        condition=condition_key,
    )


def _resolve_anchor_humidity(
    anchor: WeatherAnchor,
) -> tuple[float, RhSource]:
    if anchor.rh_pct is not None and 0.0 <= anchor.rh_pct <= 100.0:
        return anchor.rh_pct, anchor.rh_source
    return resolve_rh_from_weather(None, anchor.condition)


def interpolate_weather(
    anchors: Sequence[WeatherAnchor],
    slot_ts_utc: int,
) -> InterpolatedWeather | None:
    """Interpolates hourly weather anchors at a 15-minute slot midpoint."""
    if (
        not anchors
        or slot_ts_utc < anchors[0].ts_utc - WEATHER_HEAD_ZOH_MAX_S
        or slot_ts_utc > anchors[-1].ts_utc + WEATHER_TAIL_ZOH_MAX_S
    ):
        return None

    slot_mid_ts_utc = time_utils.quarter_midpoint_utc(slot_ts_utc)
    if slot_mid_ts_utc <= anchors[0].ts_utc or len(anchors) == 1:
        anchor = anchors[0]
    elif slot_mid_ts_utc >= anchors[-1].ts_utc:
        anchor = anchors[-1]
    else:
        anchor = None
    if anchor is not None:
        humidity_pct, humidity_source = _resolve_anchor_humidity(anchor)
        return InterpolatedWeather(
            t_out_c=anchor.t_out_c,
            rh_pct=humidity_pct,
            rh_source=humidity_source,
            v_wind_ms=anchor.v_wind_ms,
            cloud_cover_frac=anchor.cloud_cover_frac,
        )

    low_idx = bisect.bisect_right(anchors, slot_mid_ts_utc, key=lambda a: a.ts_utc) - 1

    start_anchor = anchors[low_idx]
    end_anchor = anchors[low_idx + 1]
    interval_s = float(end_anchor.ts_utc - start_anchor.ts_utc)
    if interval_s > 0.0:
        interp_weight = max(
            0.0,
            min(1.0, float(slot_mid_ts_utc - start_anchor.ts_utc) / interval_s),
        )
    else:
        interp_weight = 0.0

    outdoor_temp_c = start_anchor.t_out_c + interp_weight * (
        end_anchor.t_out_c - start_anchor.t_out_c
    )
    wind_speed_ms = start_anchor.v_wind_ms + interp_weight * (
        end_anchor.v_wind_ms - start_anchor.v_wind_ms
    )
    raw_cloud_cover = start_anchor.cloud_cover_frac + interp_weight * (
        end_anchor.cloud_cover_frac - start_anchor.cloud_cover_frac
    )
    cloud_cover_frac = max(0.0, min(1.0, raw_cloud_cover))

    if (
        start_anchor.rh_source == "forecast"
        and end_anchor.rh_source == "forecast"
        and start_anchor.rh_pct is not None
        and end_anchor.rh_pct is not None
    ):
        humidity_pct = start_anchor.rh_pct + interp_weight * (
            end_anchor.rh_pct - start_anchor.rh_pct
        )
        humidity_source = "forecast"
    else:
        humidity_pct, humidity_source = _resolve_anchor_humidity(start_anchor)

    return InterpolatedWeather(
        t_out_c=outdoor_temp_c,
        rh_pct=humidity_pct,
        rh_source=humidity_source,
        v_wind_ms=wind_speed_ms,
        cloud_cover_frac=cloud_cover_frac,
    )


def apply_live_start_anchor(
    outdoor_temp_series_c: list[float],
    t_out_live_c: float | None,
) -> None:
    """Blends live outdoor temperature delta across the first four slots."""
    live_temp_c = primitives.parse_finite_float(t_out_live_c)
    if live_temp_c is None or not outdoor_temp_series_c:
        return
    clamped_delta_c = max(
        -START_ANCHOR_MAX_DELTA_C,
        min(START_ANCHOR_MAX_DELTA_C, live_temp_c - outdoor_temp_series_c[0]),
    )
    decay_slots = min(START_ANCHOR_DECAY_SLOTS, len(outdoor_temp_series_c))
    for slot_index in range(decay_slots):
        decay_weight = 1.0 - slot_index / float(START_ANCHOR_DECAY_SLOTS)
        outdoor_temp_series_c[slot_index] += decay_weight * clamped_delta_c


def merge_weather_cache(
    existing: ForecastCacheSnapshot | None,
    new_weather_anchors: Sequence[WeatherAnchor] | None,
    weather_fetched_utc: int | None,
    *,
    now_ts_utc: int,
    prune_before_utc: int,
) -> tuple[tuple[WeatherAnchor, ...], int | None]:
    """Merges incoming weather anchors into the pruned timestamp-sorted cache."""
    weather_by_ts: dict[int, WeatherAnchor] = {}
    resolved_weather_fetched_utc: int | None = None
    if existing is not None:
        for anchor in existing.weather_anchors:
            if anchor.ts_utc >= prune_before_utc:
                weather_by_ts[anchor.ts_utc] = anchor
        resolved_weather_fetched_utc = existing.weather_fetched_utc

    has_new_weather = False
    for anchor in new_weather_anchors or ():
        if anchor.ts_utc >= prune_before_utc:
            weather_by_ts[anchor.ts_utc] = anchor
            has_new_weather = True
    if has_new_weather:
        resolved_weather_fetched_utc = (
            weather_fetched_utc if weather_fetched_utc is not None else now_ts_utc
        )
    sorted_weather_anchors = tuple(
        weather_by_ts[ts_key] for ts_key in sorted(weather_by_ts)
    )
    return sorted_weather_anchors, resolved_weather_fetched_utc


def resolve_fallback_outdoor_temp_c(
    anchors: Sequence[WeatherAnchor],
    *,
    weather_expired: bool,
    t_out_live_c: float | None,
) -> float:
    """Resolves fallback outdoor temperature when weather coverage is incomplete."""
    live_temp_c = primitives.parse_finite_float(t_out_live_c)
    if live_temp_c is not None:
        return live_temp_c
    if anchors and not weather_expired:
        return float(anchors[-1].t_out_c)
    return FALLBACK_OUTDOOR_TEMP_C


def resolve_horizon_weather(
    slot_grid_utc: Sequence[int],
    sorted_anchors: Sequence[WeatherAnchor],
    weather_samples: Sequence[InterpolatedWeather],
    *,
    weather_is_fallback: bool,
    weather_expired: bool,
    t_out_live_c: float | None,
) -> tuple[list[InterpolatedWeather | None], list[float], list[float]]:
    """Resolves per-slot weather, outdoor temperature, and cloud-cover series."""
    fallback_temp_c = resolve_fallback_outdoor_temp_c(
        sorted_anchors,
        weather_expired=weather_expired,
        t_out_live_c=t_out_live_c,
    )
    resolved_weather: list[InterpolatedWeather | None] = []
    outdoor_temp_series_c: list[float] = []
    cloud_cover_series: list[float] = []
    for slot_index, slot_ts_utc in enumerate(slot_grid_utc):
        if not weather_is_fallback:
            slot_weather: InterpolatedWeather | None = weather_samples[slot_index]
        elif weather_expired:
            slot_weather = None
        else:
            slot_weather = interpolate_weather(sorted_anchors, slot_ts_utc)
        resolved_weather.append(slot_weather)
        if slot_weather is not None:
            outdoor_temp_series_c.append(slot_weather.t_out_c)
            cloud_cover_series.append(slot_weather.cloud_cover_frac)
        else:
            outdoor_temp_series_c.append(fallback_temp_c)
            cloud_cover_series.append(DEFAULT_CLOUD_COVER_FRAC)
    apply_live_start_anchor(outdoor_temp_series_c, t_out_live_c)
    return resolved_weather, outdoor_temp_series_c, cloud_cover_series
