"""Pure-Python 15-minute UTC electricity price normalization and forecast overlay.

Owns EnergyZero day-ahead EPEX normalization, polling cadence, cache merging,
and optional `jeroen.nl` multi-day price forecast parsing, quota-aware polling,
cache management, and settled-first horizon price resolution. Pure Python
(`"requirements": []`) with zero `homeassistant.*`, `numpy`, `scipy`, or
cross-subpackage imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from .. import (
    primitives,
    time_utils,
)
from ..control_contracts import (
    DT_PLAN_S,
    HORIZON_MAX_SLOTS,
    HORIZON_MIN_SLOTS,
    ForecastCacheSnapshot,
    OptimizationGoal,
    PriceResolution,
    PriceSource,
)

FLAT_REF_PRICE_EUR_KWH: float = primitives.FLAT_REF_PRICE_EUR_KWH
CACHE_PRUNE_GRACE_S: int = 3600

EPEX_NORMAL_REFRESH_S: int = 43_200
EPEX_RETRY_LOCAL_TIMES: tuple[tuple[int, int], ...] = (
    (13, 5),
    (13, 30),
    (14, 5),
    (15, 5),
)

PRICE_FORECAST_MAX_CACHE_AGE_S: int = 129_600  # 36 h
PRICE_FORECAST_MIN_POLL_S: int = 14_400  # 4 h hard minimum cooldown
PRICE_FORECAST_NORMAL_REFRESH_S: int = 64_800  # 18 h fallback ceiling
PRICE_FORECAST_POLL_LOCAL_TIMES: tuple[tuple[int, int], ...] = (
    (5, 15),
    (13, 30),
)


@dataclass(frozen=True, slots=True)
class ResolvedHorizonPrices:
    """Resolved 15-minute UTC prices and source provenance for a horizon."""

    prices_eur_kwh: Mapping[int, float]
    sources_by_ts: Mapping[int, PriceSource]
    contiguous_slots: int
    epex_resolution: PriceResolution
    covers_tomorrow: bool
    use_flat_epex: bool
    epex_is_fallback: bool


def _parse_price_eur_kwh(raw_price: object) -> float | None:
    """Parses a finite EUR/kWh price (accepts dot or comma decimals, allows < 0)."""
    if isinstance(raw_price, str):
        return primitives.parse_finite_float(raw_price.strip().replace(",", "."))
    if primitives.is_finite_float(raw_price):
        return float(raw_price)
    return None


def expand_hourly_prices_to_quarters(
    hourly_prices_utc: Mapping[int, float],
) -> dict[int, float]:
    """Expands hourly EPEX prices to 15-minute UTC slots via Zero-Order Hold."""
    quarter_prices_utc: dict[int, float] = {}
    for raw_ts, raw_price in sorted(hourly_prices_utc.items()):
        parsed_price = primitives.parse_finite_float(raw_price)
        if parsed_price is not None:
            hour_start_utc = time_utils.align_to_quarter_utc(raw_ts)
            for quarter_offset in range(4):
                quarter_prices_utc[hour_start_utc + quarter_offset * DT_PLAN_S] = (
                    parsed_price
                )
    return quarter_prices_utc


def normalize_epex_prices(
    raw_prices_utc: Mapping[Any, Any],
    resolution: PriceResolution = "quarter",
) -> tuple[dict[int, float], PriceResolution]:
    """Normalizes raw EPEX prices to 15-min UTC keys, auto-expanding hourly."""
    aligned_prices_utc: dict[int, float] = {}
    for raw_ts, raw_price in raw_prices_utc.items():
        parsed_ts_utc = time_utils.parse_ts_utc(raw_ts)
        parsed_price = primitives.parse_finite_float(raw_price)
        if parsed_ts_utc is not None and parsed_price is not None:
            aligned_prices_utc[time_utils.align_to_quarter_utc(parsed_ts_utc)] = (
                parsed_price
            )

    if not aligned_prices_utc:
        return {}, resolution

    sorted_timestamps = sorted(aligned_prices_utc)
    all_on_hour_boundary = all(
        slot_ts_utc % 3600 == 0 for slot_ts_utc in sorted_timestamps
    )
    if len(sorted_timestamps) >= 2:
        min_step_s: int | None = min(
            sorted_timestamps[idx + 1] - sorted_timestamps[idx]
            for idx in range(len(sorted_timestamps) - 1)
        )
    else:
        min_step_s = None

    is_hourly = all_on_hour_boundary and (
        (min_step_s is not None and min_step_s >= 3600)
        or (len(sorted_timestamps) == 1 and resolution == "hour_expanded")
    )
    if is_hourly:
        return expand_hourly_prices_to_quarters(aligned_prices_utc), "hour_expanded"
    return aligned_prices_utc, resolution


def _epex_covers_local_date(
    epex_prices_utc: Mapping[int, float],
    target_date: date,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> bool:
    """True when at least one finite price exists at/beyond `target_date` 23:00."""
    required_ts_utc = time_utils.local_wall_to_utc(
        target_date.year,
        target_date.month,
        target_date.day,
        23,
        0,
        tz_name,
    )
    return any(
        slot_ts_utc >= required_ts_utc and primitives.is_finite_float(price_eur_kwh)
        for slot_ts_utc, price_eur_kwh in epex_prices_utc.items()
    )


def epex_covers_today(
    epex_prices_utc: Mapping[int, float],
    now_utc: int,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> bool:
    """True when at least one finite price exists at/beyond today 23:00."""
    today_date = time_utils.utc_to_local_dt(now_utc, tz_name).date()
    return _epex_covers_local_date(epex_prices_utc, today_date, tz_name)


def epex_covers_tomorrow(
    epex_prices_utc: Mapping[int, float],
    now_utc: int,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> bool:
    """True when at least one finite price exists at/beyond tomorrow 23:00."""
    tomorrow_date = time_utils.utc_to_local_dt(now_utc, tz_name).date() + timedelta(
        days=1
    )
    return _epex_covers_local_date(epex_prices_utc, tomorrow_date, tz_name)


def should_poll_epex(
    now_utc: int,
    epex_fetched_utc: int | None,
    *,
    covers_tomorrow: bool,
    covers_today: bool = False,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> bool:
    """Returns True when an EnergyZero day-ahead poll is due at `now_utc`."""
    if epex_fetched_utc is None:
        return True
    if covers_tomorrow:
        return (now_utc - epex_fetched_utc) >= EPEX_NORMAL_REFRESH_S

    today_local_date = time_utils.utc_to_local_dt(now_utc, tz_name).date()
    latest_due_trigger_utc: int | None = None
    retry_schedule = (
        *EPEX_RETRY_LOCAL_TIMES,
        *((hour, 5) for hour in range(16, 24)),
    )
    for hour, minute in retry_schedule:
        trigger_ts_utc = time_utils.local_wall_to_utc(
            today_local_date.year,
            today_local_date.month,
            today_local_date.day,
            hour,
            minute,
            tz_name,
        )
        if trigger_ts_utc <= now_utc:
            latest_due_trigger_utc = trigger_ts_utc

    if latest_due_trigger_utc is not None:
        return epex_fetched_utc < latest_due_trigger_utc
    if covers_today:
        return False
    return epex_fetched_utc < time_utils.local_midnight_utc(now_utc, tz_name)


def merge_epex_cache(
    existing: ForecastCacheSnapshot | None,
    new_epex: Mapping[Any, Any] | None,
    epex_resolution: PriceResolution | None,
    epex_fetched_utc: int | None,
    *,
    now_ts_utc: int,
    prune_before_utc: int,
) -> tuple[dict[int, float], PriceResolution, int | None]:
    """Merges incoming EnergyZero EPEX prices into the pruned cache."""
    merged_epex_prices: dict[int, float] = {}
    resolved_epex_resolution: PriceResolution = "quarter"
    resolved_epex_fetched_utc: int | None = None
    if existing is not None:
        for slot_ts_utc, price_eur_kwh in existing.epex_prices_eur_kwh.items():
            if slot_ts_utc >= prune_before_utc and primitives.is_finite_float(
                price_eur_kwh
            ):
                merged_epex_prices[int(slot_ts_utc)] = float(price_eur_kwh)
        resolved_epex_resolution = existing.epex_resolution
        resolved_epex_fetched_utc = existing.epex_fetched_utc

    if new_epex:
        normalized_epex, normalized_resolution = normalize_epex_prices(
            new_epex,
            epex_resolution or "quarter",
        )
        if normalized_epex:
            for slot_ts_utc, price_eur_kwh in normalized_epex.items():
                if slot_ts_utc >= prune_before_utc:
                    merged_epex_prices[slot_ts_utc] = price_eur_kwh
            resolved_epex_resolution = normalized_resolution
            resolved_epex_fetched_utc = (
                epex_fetched_utc if epex_fetched_utc is not None else now_ts_utc
            )
    return merged_epex_prices, resolved_epex_resolution, resolved_epex_fetched_utc


def parse_jeroen_price_forecast(raw_rows: object) -> dict[int, float]:
    """Parses `jeroen.nl` v2 forecast rows into sorted 15-min UTC EUR/kWh map."""
    if not isinstance(raw_rows, Sequence) or isinstance(
        raw_rows, (str, bytes, bytearray)
    ):
        return {}

    parsed_prices: dict[int, float] = {}
    for row in raw_rows:
        if not isinstance(row, Mapping):
            continue
        parsed_ts_utc = time_utils.parse_ts_utc(row.get("datum_utc"))
        parsed_price = _parse_price_eur_kwh(row.get("prijs_excl_belastingen"))
        if parsed_ts_utc is not None and parsed_price is not None:
            parsed_prices[time_utils.align_to_quarter_utc(parsed_ts_utc)] = parsed_price

    return dict(sorted(parsed_prices.items()))


def should_poll_price_forecast(
    now_utc: int,
    fetched_utc: int | None,
    *,
    rate_limit_reset_utc: int | None = None,
    has_future_slots: bool = False,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> bool:
    """Returns True when a `jeroen.nl` price forecast poll is due at `now_utc`."""
    now_ts = int(now_utc)
    if rate_limit_reset_utc is not None and now_ts < int(rate_limit_reset_utc):
        return False
    if fetched_utc is None:
        return True

    fetched_ts = int(fetched_utc)
    age_s = now_ts - fetched_ts
    if age_s < -300:
        return True
    if age_s < PRICE_FORECAST_MIN_POLL_S:
        return False
    if not has_future_slots or age_s >= PRICE_FORECAST_NORMAL_REFRESH_S:
        return True

    local_now = time_utils.utc_to_local_dt(now_ts, tz_name)
    for hour, minute in PRICE_FORECAST_POLL_LOCAL_TIMES:
        anchor_utc = time_utils.local_wall_to_utc(
            local_now.year,
            local_now.month,
            local_now.day,
            hour,
            minute,
            tz_name,
        )
        if now_ts >= anchor_utc and fetched_ts < anchor_utc:
            return True
    return False


def merge_price_forecast_cache(
    existing: ForecastCacheSnapshot | None,
    *,
    start_utc: int,
    now_utc: int,
    new_price_forecast: Mapping[Any, Any] | None = None,
    price_forecast_fetched_utc: int | None = None,
    price_forecast_rate_limit_reset_utc: int | None = None,
    clear_price_forecast: bool = False,
) -> tuple[dict[int, float], int | None, int | None]:
    """Merges or replaces the pruned `jeroen.nl` price forecast cache."""
    if clear_price_forecast:
        return {}, None, None

    now_ts = int(now_utc)
    prune_before_utc = time_utils.align_to_quarter_utc(start_utc) - CACHE_PRUNE_GRACE_S

    incoming_prices: dict[int, float] = {}
    if new_price_forecast:
        for raw_ts, raw_price in new_price_forecast.items():
            parsed_ts_utc = time_utils.parse_ts_utc(raw_ts)
            parsed_price = primitives.parse_finite_float(raw_price)
            if parsed_ts_utc is not None and parsed_price is not None:
                aligned_ts = time_utils.align_to_quarter_utc(parsed_ts_utc)
                if aligned_ts >= prune_before_utc:
                    incoming_prices[aligned_ts] = parsed_price

    if incoming_prices:
        resolved_fetched_utc = int(
            price_forecast_fetched_utc
            if price_forecast_fetched_utc is not None
            else now_ts
        )
        if (
            price_forecast_rate_limit_reset_utc is not None
            and int(price_forecast_rate_limit_reset_utc) > now_ts
        ):
            resolved_reset_utc: int | None = int(price_forecast_rate_limit_reset_utc)
        else:
            resolved_reset_utc = None
        return (
            dict(sorted(incoming_prices.items())),
            resolved_fetched_utc,
            resolved_reset_utc,
        )

    pruned_prices: dict[int, float] = {}
    existing_fetched_utc: int | None = None
    existing_reset_utc: int | None = None
    if existing is not None:
        for raw_ts, raw_price in existing.price_forecast_eur_kwh.items():
            parsed_ts_utc = time_utils.parse_ts_utc(raw_ts)
            parsed_price = primitives.parse_finite_float(raw_price)
            if parsed_ts_utc is not None and parsed_price is not None:
                aligned_ts = time_utils.align_to_quarter_utc(parsed_ts_utc)
                if aligned_ts >= prune_before_utc:
                    pruned_prices[aligned_ts] = parsed_price
        existing_fetched_utc = existing.price_forecast_fetched_utc
        existing_reset_utc = existing.price_forecast_rate_limit_reset_utc

    if price_forecast_rate_limit_reset_utc is not None:
        resolved_reset_utc = (
            int(price_forecast_rate_limit_reset_utc)
            if int(price_forecast_rate_limit_reset_utc) > now_ts
            else None
        )
    elif existing_reset_utc is not None and int(existing_reset_utc) > now_ts:
        resolved_reset_utc = int(existing_reset_utc)
    else:
        resolved_reset_utc = None

    return dict(sorted(pruned_prices.items())), existing_fetched_utc, resolved_reset_utc


def resolve_horizon_prices(
    cache: ForecastCacheSnapshot,
    start_utc: int,
    *,
    now_utc: int,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
    optimization_goal: OptimizationGoal = OptimizationGoal.EPEX,
) -> ResolvedHorizonPrices:
    """Resolves contiguous 15-min UTC prices (settled EPEX first, then forecast)."""
    horizon_start_utc = time_utils.align_to_quarter_utc(start_utc)
    normalized_epex_prices, effective_resolution = normalize_epex_prices(
        cache.epex_prices_eur_kwh,
        cache.epex_resolution,
    )
    covers_tomorrow = epex_covers_tomorrow(
        normalized_epex_prices,
        horizon_start_utc,
        tz_name=tz_name,
    )

    if optimization_goal is OptimizationGoal.KWH:
        # KWH goal substitutes flat 0.10 €/kWh (`FLAT_REF_PRICE_EUR_KWH`) and
        # sets `has_live_epex_prices=False` without triggering `FALLBACK`
        # quality: effective heat cost becomes `(10 + eps) / COP`, reducing cost
        # minimization strictly to electrical kWh minimization (highest COP),
        # while downstream DHW/legionella planners use afternoon anchors on flat
        # weather and suppress EPEX-charging labels.
        return ResolvedHorizonPrices(
            prices_eur_kwh={},
            sources_by_ts={},
            contiguous_slots=0,
            epex_resolution=effective_resolution,
            covers_tomorrow=covers_tomorrow,
            use_flat_epex=True,
            epex_is_fallback=False,
        )

    price_forecast_expired = (
        cache.price_forecast_fetched_utc is not None
        and (int(now_utc) - cache.price_forecast_fetched_utc)
        > PRICE_FORECAST_MAX_CACHE_AGE_S
    )
    forecast_prices: dict[int, float] = {}
    if not price_forecast_expired:
        for raw_ts, raw_price in cache.price_forecast_eur_kwh.items():
            parsed_ts_utc = time_utils.parse_ts_utc(raw_ts)
            parsed_price = primitives.parse_finite_float(raw_price)
            if parsed_ts_utc is not None and parsed_price is not None:
                forecast_prices[time_utils.align_to_quarter_utc(parsed_ts_utc)] = (
                    parsed_price
                )

    resolved_prices: dict[int, float] = {}
    sources_by_ts: dict[int, PriceSource] = {}
    for slot_index in range(HORIZON_MAX_SLOTS):
        ts_utc = horizon_start_utc + slot_index * DT_PLAN_S
        if ts_utc in normalized_epex_prices:
            resolved_prices[ts_utc] = normalized_epex_prices[ts_utc]
            sources_by_ts[ts_utc] = "epex_settled"
        elif ts_utc in forecast_prices:
            resolved_prices[ts_utc] = forecast_prices[ts_utc]
            sources_by_ts[ts_utc] = "jeroen_forecast"
        else:
            break

    contiguous_slots = len(resolved_prices)
    epex_is_fallback = contiguous_slots < HORIZON_MIN_SLOTS
    return ResolvedHorizonPrices(
        prices_eur_kwh=resolved_prices,
        sources_by_ts=sources_by_ts,
        contiguous_slots=contiguous_slots,
        epex_resolution=effective_resolution,
        covers_tomorrow=covers_tomorrow,
        use_flat_epex=epex_is_fallback,
        epex_is_fallback=epex_is_fallback,
    )
