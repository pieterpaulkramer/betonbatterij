"""Pure-Python 15-minute UTC horizon forecast assembly and cache merging.

Public facade combining price resolution (`prices.py`), weather interpolation
(`weather.py`), and solar scaling (`solar.py`) into aligned `HorizonForecast`
objects and merged `ForecastCacheSnapshot` persistence. Completely decoupled
from `domain/twin/`, `domain/planner/`, and `domain/control/`
(`"requirements": []`); zero `homeassistant.*`, `numpy`, or `scipy` imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .. import time_utils
from ..control_contracts import (
    DT_PLAN_S,
    HORIZON_MAX_SLOTS,
    HORIZON_MIN_SLOTS,
    HORIZON_NOMINAL_MIN_SLOTS,
    ForecastCacheSnapshot,
    ForecastQuality,
    ForecastSlot,
    HorizonForecast,
    OptimizationGoal,
    PriceResolution,
    PriceSource,
    SolarSource,
    WeatherAnchor,
    WeeklySchedule,
)
from ..physics import solar_geometry
from . import (
    prices,
    solar,
    weather,
)

FALLBACK_HORIZON_SLOTS: int = 96  # 24 h fallback horizon when feeds lack coverage


def _build_quarter_grid_utc(
    t0_utc: int,
    n_slots: int,
    *,
    cap_max: bool = True,
) -> tuple[int, ...]:
    """Builds a monotonic 15-minute UTC slot grid starting at `t0_utc`."""
    aligned_start_utc = time_utils.align_to_quarter_utc(t0_utc)
    non_negative_slots = max(0, int(n_slots))
    if cap_max:
        slot_count = min(non_negative_slots, HORIZON_MAX_SLOTS)
    else:
        slot_count = non_negative_slots
    return tuple(
        aligned_start_utc + slot_index * DT_PLAN_S for slot_index in range(slot_count)
    )


def merge_forecast_cache(  # noqa: PLR0913
    existing: ForecastCacheSnapshot | None,
    *,
    now_utc: int,
    new_epex: Mapping[Any, Any] | None = None,
    epex_resolution: PriceResolution | None = None,
    epex_fetched_utc: int | None = None,
    new_price_forecast: Mapping[Any, Any] | None = None,
    price_forecast_fetched_utc: int | None = None,
    price_forecast_rate_limit_reset_utc: int | None = None,
    clear_price_forecast: bool = False,
    new_weather_anchors: Sequence[WeatherAnchor] | None = None,
    weather_fetched_utc: int | None = None,
    new_solar_wh: Mapping[Any, Any] | None = None,
    solar_period_s: int | None = None,
    solar_fetched_utc: int | None = None,
    new_schedules: Mapping[str, WeeklySchedule] | None = None,
) -> ForecastCacheSnapshot:
    """Merges incoming forecasts into a pruned timestamp-keyed cache."""
    now_ts_utc = int(now_utc)
    start_utc = time_utils.align_to_quarter_utc(now_ts_utc)
    prune_before_utc = start_utc - prices.CACHE_PRUNE_GRACE_S

    merged_epex_prices, resolved_epex_resolution, resolved_epex_fetched_utc = (
        prices.merge_epex_cache(
            existing,
            new_epex,
            epex_resolution,
            epex_fetched_utc,
            now_ts_utc=now_ts_utc,
            prune_before_utc=prune_before_utc,
        )
    )
    (
        merged_price_forecast,
        resolved_price_forecast_fetched_utc,
        resolved_price_forecast_reset_utc,
    ) = prices.merge_price_forecast_cache(
        existing,
        start_utc=start_utc,
        now_utc=now_ts_utc,
        new_price_forecast=new_price_forecast,
        price_forecast_fetched_utc=price_forecast_fetched_utc,
        price_forecast_rate_limit_reset_utc=price_forecast_rate_limit_reset_utc,
        clear_price_forecast=clear_price_forecast,
    )
    sorted_weather_anchors, resolved_weather_fetched_utc = weather.merge_weather_cache(
        existing,
        new_weather_anchors,
        weather_fetched_utc,
        now_ts_utc=now_ts_utc,
        prune_before_utc=prune_before_utc,
    )
    merged_solar_wh, effective_solar_period_s, resolved_solar_fetched_utc = (
        solar.merge_solar_cache(
            existing,
            new_solar_wh,
            solar_period_s,
            solar_fetched_utc,
            now_ts_utc=now_ts_utc,
            prune_before_utc=prune_before_utc,
        )
    )

    merged_schedules = (
        dict(existing.schedules_by_entity) if existing is not None else {}
    )
    if new_schedules:
        merged_schedules.update(new_schedules)

    return ForecastCacheSnapshot(
        epex_prices_eur_kwh=merged_epex_prices,
        epex_resolution=resolved_epex_resolution,
        epex_fetched_utc=resolved_epex_fetched_utc,
        price_forecast_eur_kwh=merged_price_forecast,
        price_forecast_fetched_utc=resolved_price_forecast_fetched_utc,
        price_forecast_rate_limit_reset_utc=resolved_price_forecast_reset_utc,
        weather_anchors=sorted_weather_anchors,
        weather_fetched_utc=resolved_weather_fetched_utc,
        solar_wh_by_ts=merged_solar_wh,
        solar_period_s=effective_solar_period_s,
        solar_fetched_utc=resolved_solar_fetched_utc,
        schedules_by_entity=merged_schedules,
    )


def _resolve_horizon_slot_count(
    contiguous_price_slots: int,
    weather_sample_count: int,
    *,
    use_flat_epex: bool,
    weather_is_fallback: bool,
) -> int:
    if not use_flat_epex and not weather_is_fallback:
        return min(contiguous_price_slots, weather_sample_count, HORIZON_MAX_SLOTS)
    if use_flat_epex and not weather_is_fallback:
        return min(weather_sample_count, HORIZON_MAX_SLOTS)
    if not use_flat_epex and weather_is_fallback:
        return min(contiguous_price_slots, HORIZON_MAX_SLOTS)
    return FALLBACK_HORIZON_SLOTS


def _assemble_forecast_slots(
    slot_grid_utc: Sequence[int],
    resolved_weather: Sequence[weather.InterpolatedWeather | None],
    outdoor_temp_series_c: Sequence[float],
    pv_power_series_w: Sequence[float],
    solar_source_series: Sequence[SolarSource],
    resolved_prices: prices.ResolvedHorizonPrices,
) -> tuple[ForecastSlot, ...]:
    forecast_slots: list[ForecastSlot] = []
    for slot_index, (slot_ts_utc, slot_weather) in enumerate(
        zip(slot_grid_utc, resolved_weather, strict=True)
    ):
        if slot_weather is not None:
            wind_speed_ms = slot_weather.v_wind_ms
            humidity_pct = slot_weather.rh_pct
            humidity_source = slot_weather.rh_source
            cloud_cover_frac = slot_weather.cloud_cover_frac
        else:
            wind_speed_ms = weather.DEFAULT_WIND_MS
            humidity_pct = weather.DEFAULT_RH_PCT
            humidity_source = "default"
            cloud_cover_frac = weather.DEFAULT_CLOUD_COVER_FRAC

        if resolved_prices.use_flat_epex:
            slot_price_eur_kwh = prices.FLAT_REF_PRICE_EUR_KWH
            slot_price_source: PriceSource = "flat_fallback"
        else:
            slot_price_eur_kwh = resolved_prices.prices_eur_kwh[slot_ts_utc]
            slot_price_source = resolved_prices.sources_by_ts[slot_ts_utc]

        forecast_slots.append(
            ForecastSlot(
                ts_utc=slot_ts_utc,
                p_kaal_eur_kwh=slot_price_eur_kwh,
                t_out_c=outdoor_temp_series_c[slot_index],
                v_wind_ms=wind_speed_ms,
                rh_out_pct=humidity_pct,
                rh_source=humidity_source,
                p_pv_forecast_w=pv_power_series_w[slot_index],
                solar_source=solar_source_series[slot_index],
                cloud_cover_frac=cloud_cover_frac,
                price_source=slot_price_source,
            )
        )
    return tuple(forecast_slots)


def build_horizon_forecast(
    cache: ForecastCacheSnapshot,
    *,
    now_utc: int,
    optimization_goal: OptimizationGoal = OptimizationGoal.EPEX,
    t_out_live_c: float | None = None,
    lat_deg: float = solar_geometry.LATITUDE_DEG,
    lon_deg: float = solar_geometry.LONGITUDE_DEG,
    pv_peak_kwp: float = solar_geometry.PV_PEAK_KWP,
    pv_tilt_deg: float = solar_geometry.PV_TILT_DEG,
    pv_azimuth_deg: float = solar_geometry.PV_AZIMUTH_DEG,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> HorizonForecast:
    """Builds an aligned 15-min UTC `HorizonForecast` with per-source fallbacks."""
    horizon_start_utc = time_utils.align_to_quarter_utc(now_utc)
    resolved_prices = prices.resolve_horizon_prices(
        cache,
        horizon_start_utc,
        now_utc=now_utc,
        tz_name=tz_name,
        optimization_goal=optimization_goal,
    )
    sorted_anchors = tuple(
        sorted(cache.weather_anchors, key=lambda anchor: anchor.ts_utc)
    )
    weather_expired = (
        cache.weather_fetched_utc is not None
        and (horizon_start_utc - cache.weather_fetched_utc)
        > weather.WEATHER_MAX_CACHE_AGE_S
    )

    weather_samples: list[weather.InterpolatedWeather] = []
    if not weather_expired:
        for slot_index in range(HORIZON_MAX_SLOTS):
            sample = weather.interpolate_weather(
                sorted_anchors,
                horizon_start_utc + slot_index * DT_PLAN_S,
            )
            if sample is None:
                break
            weather_samples.append(sample)
    weather_is_fallback = weather_expired or len(weather_samples) < HORIZON_MIN_SLOTS

    slot_count = _resolve_horizon_slot_count(
        resolved_prices.contiguous_slots,
        len(weather_samples),
        use_flat_epex=resolved_prices.use_flat_epex,
        weather_is_fallback=weather_is_fallback,
    )
    slot_grid_utc = _build_quarter_grid_utc(
        horizon_start_utc,
        slot_count,
        cap_max=True,
    )
    resolved_weather, outdoor_temp_series_c, cloud_cover_series = (
        weather.resolve_horizon_weather(
            slot_grid_utc,
            sorted_anchors,
            weather_samples,
            weather_is_fallback=weather_is_fallback,
            weather_expired=weather_expired,
            t_out_live_c=t_out_live_c,
        )
    )
    pv_power_series_w, solar_source_series = solar.resolve_solar_series(
        slot_grid_utc,
        cloud_cover_series,
        cache.solar_wh_by_ts,
        cache.solar_period_s,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        pv_peak_kwp=0.0 if weather_is_fallback else pv_peak_kwp,
        pv_tilt_deg=pv_tilt_deg,
        pv_azimuth_deg=pv_azimuth_deg,
    )
    forecast_slots = _assemble_forecast_slots(
        slot_grid_utc,
        resolved_weather,
        outdoor_temp_series_c,
        pv_power_series_w,
        solar_source_series,
        resolved_prices,
    )

    epex_settled_slots = sum(
        1 for slot in forecast_slots if slot.price_source == "epex_settled"
    )
    price_forecast_slots = sum(
        1 for slot in forecast_slots if slot.price_source == "jeroen_forecast"
    )

    if resolved_prices.epex_is_fallback or weather_is_fallback:
        forecast_quality = ForecastQuality.FALLBACK
    elif slot_count < HORIZON_NOMINAL_MIN_SLOTS:
        forecast_quality = ForecastQuality.SHORT_HORIZON
    else:
        forecast_quality = ForecastQuality.FULL

    return HorizonForecast(
        t0_utc=horizon_start_utc,
        slots=forecast_slots,
        quality=forecast_quality,
        epex_resolution=resolved_prices.epex_resolution,
        covers_tomorrow=resolved_prices.covers_tomorrow,
        has_live_epex_prices=not resolved_prices.use_flat_epex,
        epex_settled_slots=epex_settled_slots,
        price_forecast_slots=price_forecast_slots,
    )
