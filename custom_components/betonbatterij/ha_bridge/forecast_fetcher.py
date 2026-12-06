"""Async Home Assistant forecast service fetcher for BetonBatterij Layer 2a.

Isolates Home Assistant service I/O (`energyzero`, `weather`, `forecast_solar`,
`schedule`) and `workday` reads from `domain/forecast_bridge.py`: enforces
`incl_vat=False`/`price_type="market"` with `quarter -> hour` fallback, emits
typed `WeatherAnchor` (`km/h -> m/s` & `m/s`) and `WeeklySchedule`, applies
unconditional `<= 1x/h` Forecast.Solar monotonic rate-limiting, detects the
true Forecast.Solar step period (`900`/`1800`/`3600` s), and fetches all four
independent sources concurrently with per-source error isolation.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from datetime import time as dt_time
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError

from ..domain import forecast_bridge, priors, time_utils
from ..domain import layer2_contracts as l2
from ..house_config import HOUSE_ENTITIES, HouseEntityConfig

_LOGGER = logging.getLogger(__name__)

FORECAST_SOLAR_MIN_POLL_S: int = 3600
WEATHER_MIN_POLL_S: int = 3000
SCHEDULES_MIN_POLL_S: int = 3600
EPEX_RETRY_BACKOFF_S: tuple[int, ...] = (30, 120, 300)
DEFAULT_SERVICE_TIMEOUT_S: float = 15.0
SOLAR_QUERY_HORIZON_HOURS: int = 48
_WIND_SCALE: Mapping[str, float] = {
    "m/s": 1.0,
    "mps": 1.0,
    "km/h": 1.0 / 3.6,
    "kmh": 1.0 / 3.6,
    "kph": 1.0 / 3.6,
}

__all__ = [
    "DEFAULT_SERVICE_TIMEOUT_S",
    "EPEX_RETRY_BACKOFF_S",
    "FORECAST_SOLAR_MIN_POLL_S",
    "SCHEDULES_MIN_POLL_S",
    "WEATHER_MIN_POLL_S",
    "ForecastFetcher",
]


def _local_day_end_utc(local_date: date, tz_name: str) -> int:
    """Return UTC epoch [s] for local `23:59:59` on `local_date` (DST-safe)."""
    next_day = local_date + timedelta(days=1)
    return (
        time_utils.local_wall_to_utc(
            next_day.year, next_day.month, next_day.day, 0, 0, tz_name
        )
        - 1
    )


def _is_missing_price_data_error(err: Exception) -> bool:
    """Return True when EnergyZero rejects a query for unpublished future dates."""
    msg = str(err).lower()
    return any(
        marker in msg
        for marker in (
            "no price data",
            "no prices",
            "no data available",
            "not available",
        )
    )


def _is_unrecoverable_epex_error(err: Exception) -> bool:
    """Return True for errors where an immediate hourly retry cannot succeed."""
    if isinstance(err, TimeoutError):
        return True
    msg = str(err).lower()
    return "not loaded" in msg or "timeout" in msg


def _is_entry_loaded(entry: Any) -> bool:
    """Return True when a HA config entry's state represents LOADED (not NOT_LOADED)."""
    entry_state = str(getattr(entry, "state", "")).strip().lower()
    return entry_state == "loaded" or entry_state.endswith(".loaded")


def _parse_ts_utc(raw_value: Any) -> int | None:
    """Parse epoch seconds, `datetime`, or ISO-8601 string into UTC epoch [s]."""
    if time_utils.is_finite_float(raw_value):
        return math.floor(float(raw_value))
    if isinstance(raw_value, datetime):
        if raw_value.tzinfo is None:
            dt_utc = raw_value.replace(tzinfo=UTC)
        else:
            dt_utc = raw_value.astimezone(UTC)
        return math.floor(dt_utc.timestamp())
    if not isinstance(raw_value, str):
        return None
    raw_text = raw_value.strip()
    if not raw_text:
        return None
    try:
        return int(raw_text)
    except ValueError:
        if raw_text.endswith(("Z", "z")):
            iso_text = raw_text[:-1] + "+00:00"
        else:
            iso_text = raw_text
        try:
            parsed_dt = datetime.fromisoformat(iso_text)
        except ValueError:
            return None
        if parsed_dt.tzinfo is None:
            dt_utc = parsed_dt.replace(tzinfo=UTC)
        else:
            dt_utc = parsed_dt.astimezone(UTC)
        return math.floor(dt_utc.timestamp())


def _convert_wind_to_ms(raw_wind: float | None, unit: str | None) -> float:
    """Convert Met.no/KNMI/Open-Meteo wind speed (`km/h` or `m/s`) to `m/s`."""
    if raw_wind is None or raw_wind < 0.0:
        return forecast_bridge.DEFAULT_WIND_MS
    if isinstance(unit, str) and unit.strip():
        normalized_unit = unit.strip().lower()
    else:
        normalized_unit = "m/s"
    scale = _WIND_SCALE.get(normalized_unit)
    if scale is None:
        return forecast_bridge.DEFAULT_WIND_MS
    return raw_wind * scale


def _detect_solar_period_s(timestamps: Sequence[int]) -> int:
    """Detect modal Forecast.Solar step period [s] (900 / 1800 / 3600)."""
    sorted_timestamps = sorted(set(timestamps))
    deltas = [
        next_ts - prev_ts
        for prev_ts, next_ts in itertools.pairwise(sorted_timestamps)
        if next_ts > prev_ts
    ]
    if not deltas:
        return 3600
    plausible_deltas = [delta_s for delta_s in deltas if 300 <= delta_s <= 7200]
    counts = Counter(plausible_deltas if plausible_deltas else deltas)
    return min(counts, key=lambda delta_s: (-counts[delta_s], delta_s))


def _is_rate_limited(
    current_mono_s: float,
    last_poll_mono_s: float | None,
    cached_utc: int | None,
    now_utc: int,
    min_poll_s: int,
) -> bool:
    """Check monotonic (and cold-restart UTC) poll rate-limit."""
    if last_poll_mono_s is not None:
        return (current_mono_s - last_poll_mono_s) < min_poll_s
    return cached_utc is not None and -300 <= (int(now_utc) - cached_utc) < min_poll_s


def _parse_epex_response(response: Any) -> dict[int, float]:
    """Extract `{ts_utc: price_eur_kwh}` from an EnergyZero service response."""
    raw_payload = response.get("prices") if isinstance(response, Mapping) else None
    pairs: Iterable[tuple[Any, Any]]
    if isinstance(raw_payload, Mapping):
        pairs = raw_payload.items()
    elif isinstance(raw_payload, Sequence) and not isinstance(
        raw_payload, (str, bytes)
    ):
        pairs = [
            (
                price_entry.get("timestamp") or price_entry.get("datetime"),
                price_entry.get("price"),
            )
            for price_entry in raw_payload
            if isinstance(price_entry, Mapping)
        ]
    else:
        return {}

    parsed_prices: dict[int, float] = {}
    for raw_timestamp, raw_price in pairs:
        parsed_ts_utc = _parse_ts_utc(raw_timestamp)
        parsed_value = time_utils.parse_finite_float(raw_price)
        if parsed_ts_utc is not None and parsed_value is not None:
            aligned_ts_utc = forecast_bridge.align_to_quarter_utc(parsed_ts_utc)
            parsed_prices[aligned_ts_utc] = parsed_value
    return parsed_prices


def _parse_weather_response(
    response: Any,
    entity_id: str,
    entity_wind_unit: str | None,
) -> tuple[l2.WeatherAnchor, ...]:
    """Parse `weather.get_forecasts(type='hourly')` into typed `WeatherAnchor`s."""
    if not isinstance(response, Mapping):
        return ()
    entity_block = response.get(entity_id)
    if isinstance(entity_block, Mapping):
        raw_payload = entity_block.get("forecast")
    else:
        raw_payload = response.get("forecast")
    if not isinstance(raw_payload, Sequence) or isinstance(raw_payload, (str, bytes)):
        return ()

    anchors: dict[int, l2.WeatherAnchor] = {}
    for forecast_item in raw_payload:
        if not isinstance(forecast_item, Mapping):
            continue
        anchor_ts_utc = _parse_ts_utc(
            forecast_item.get("datetime") or forecast_item.get("ts_utc")
        )
        t_out_c = time_utils.parse_finite_float(forecast_item.get("temperature"))
        if anchor_ts_utc is None or t_out_c is None:
            continue
        raw_condition = forecast_item.get("condition")
        if isinstance(raw_condition, str):
            condition = raw_condition.strip().lower()
        else:
            condition = ""
        rh_pct, rh_source = forecast_bridge.resolve_rh_from_weather(
            time_utils.parse_finite_float(forecast_item.get("humidity")),
            condition,
        )
        cloud_cover_frac = forecast_bridge.resolve_cloud_cover_frac(
            time_utils.parse_finite_float(forecast_item.get("cloud_coverage")),
            condition,
        )
        row_wind_unit = forecast_item.get("wind_speed_unit")
        if isinstance(row_wind_unit, str) and row_wind_unit.strip():
            effective_wind_unit: str | None = row_wind_unit.strip()
        else:
            effective_wind_unit = entity_wind_unit
        wind_speed_ms = _convert_wind_to_ms(
            time_utils.parse_finite_float(forecast_item.get("wind_speed")),
            effective_wind_unit,
        )
        forecast_rh_pct = rh_pct if rh_source == "forecast" else None
        anchors[anchor_ts_utc] = l2.WeatherAnchor(
            anchor_ts_utc,
            t_out_c,
            wind_speed_ms,
            forecast_rh_pct,
            rh_source,
            cloud_cover_frac,
            condition,
        )
    return tuple(anchors[ts_key] for ts_key in sorted(anchors))


def _parse_solar_response(
    response: Any,
    entry_id: str | None,
) -> tuple[dict[int, float], int]:
    """Parse `forecast_solar.get_forecast` into `(solar_wh_by_ts, period_s)`."""
    if not isinstance(response, Mapping):
        return {}, 3600
    if entry_id and isinstance(response.get(entry_id), Mapping):
        solar_payload: Mapping[str, Any] = response[entry_id]
    elif isinstance(response.get("result"), Mapping):
        solar_payload = response["result"]
    else:
        solar_payload = response

    if isinstance(solar_payload.get("wh_period"), Mapping):
        raw_map = solar_payload["wh_period"]
        is_watts = False
    elif isinstance(solar_payload.get("watts"), Mapping):
        raw_map = solar_payload["watts"]
        is_watts = True
    else:
        return {}, 3600

    points: dict[int, float] = {}
    for raw_timestamp, raw_value in raw_map.items():
        parsed_ts_utc = _parse_ts_utc(raw_timestamp)
        parsed_value = time_utils.parse_finite_float(raw_value)
        if parsed_ts_utc is not None and parsed_value is not None:
            points[parsed_ts_utc] = max(0.0, parsed_value)
    if not points:
        return {}, 3600
    period_s = _detect_solar_period_s(list(points))
    if is_watts:
        scale = float(period_s) / 3600.0
        points = {ts_utc: power_w * scale for ts_utc, power_w in points.items()}
    return points, period_s


def _parse_schedules_response(response: Any) -> dict[str, l2.WeeklySchedule]:
    """Parse `schedule.get_schedule` payload into typed `WeeklySchedule`s."""
    if not isinstance(response, Mapping):
        return {}
    parsed: dict[str, l2.WeeklySchedule] = {}
    for entity_id, day_map in response.items():
        if not isinstance(entity_id, str) or not isinstance(day_map, Mapping):
            continue
        normalized_days: dict[Any, Any] = {}
        for day_name, blocks in day_map.items():
            if isinstance(blocks, Sequence) and not isinstance(blocks, (str, bytes)):
                normalized_blocks: list[Any] = []
                for time_block in blocks:
                    if isinstance(time_block, Mapping):
                        normalized_block: dict[Any, Any] = {}
                        for field_name, field_value in time_block.items():
                            if isinstance(field_value, dt_time):
                                normalized_block[field_name] = field_value.strftime(
                                    "%H:%M:%S"
                                )
                            else:
                                normalized_block[field_name] = field_value
                        normalized_blocks.append(normalized_block)
                    else:
                        normalized_blocks.append(time_block)
                normalized_days[day_name] = normalized_blocks
            else:
                normalized_days[day_name] = blocks
        parsed[entity_id] = l2.WeeklySchedule.from_ha_schedule(normalized_days)
    return parsed


class ForecastFetcher:
    """Async bridge fetching EnergyZero, Weather, Forecast.Solar, and Schedules."""

    def __init__(
        self,
        hass: HomeAssistant,
        entities: HouseEntityConfig = HOUSE_ENTITIES,
        *,
        service_timeout_s: float = DEFAULT_SERVICE_TIMEOUT_S,
        tz_name: str | None = None,
        lat_deg: float | None = None,
        lon_deg: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize the forecast fetcher with HA config and monotonic clock."""
        self.hass = hass
        self.entities = entities
        self.service_timeout_s = max(1.0, float(service_timeout_s))
        self._monotonic = monotonic

        ha_config = getattr(hass, "config", None)
        config_tz = getattr(ha_config, "time_zone", None)
        if isinstance(tz_name, str) and tz_name.strip():
            self.tz_name: str = tz_name.strip()
        elif isinstance(config_tz, str) and config_tz.strip():
            self.tz_name = config_tz.strip()
        else:
            self.tz_name = priors.TIMEZONE_NAME

        config_lat = time_utils.parse_finite_float(getattr(ha_config, "latitude", None))
        config_lon = time_utils.parse_finite_float(
            getattr(ha_config, "longitude", None)
        )
        if lat_deg is not None:
            self.lat_deg: float = float(lat_deg)
        elif config_lat is not None:
            self.lat_deg = config_lat
        else:
            self.lat_deg = priors.LATITUDE_DEG

        if lon_deg is not None:
            self.lon_deg: float = float(lon_deg)
        elif config_lon is not None:
            self.lon_deg = config_lon
        else:
            self.lon_deg = priors.LONGITUDE_DEG

        self._last_solar_poll_mono: float | None = None
        self._last_weather_poll_mono: float | None = None
        self._last_schedules_poll_mono: float | None = None
        self._epex_fail_count: int = 0
        self._epex_next_retry_utc: int | None = None
        self.last_epex_newly_covered_tomorrow: bool = False

    def _discover_config_entry_id(
        self, domain: str, configured_id: str | None
    ) -> str | None:
        if isinstance(configured_id, str) and configured_id.strip():
            return configured_id.strip()
        config_entries = getattr(self.hass, "config_entries", None)
        async_entries = getattr(config_entries, "async_entries", None)
        if not callable(async_entries):
            return None
        try:
            entries = list(async_entries(domain))
        except Exception as err:
            _LOGGER.debug("Could not discover %s config entry: %s", domain, err)
            return None
        for entry in entries:
            candidate_entry_id = getattr(entry, "entry_id", None)
            if (
                isinstance(candidate_entry_id, str)
                and candidate_entry_id
                and _is_entry_loaded(entry)
            ):
                return candidate_entry_id
        if not entries:
            return None
        first_entry_id = getattr(entries[0], "entry_id", None)
        if isinstance(first_entry_id, str) and first_entry_id:
            return first_entry_id
        return None

    async def _async_call_service(
        self, domain: str, service: str, data: dict[str, Any]
    ) -> Any:
        return await asyncio.wait_for(
            self.hass.services.async_call(
                domain, service, data, blocking=True, return_response=True
            ),
            timeout=self.service_timeout_s,
        )

    def read_workday_today(self) -> bool | None:
        """Read today's workday status from `binary_sensor.workday_sensor`."""
        states = getattr(self.hass, "states", None)
        if states is None:
            return None
        ha_state = states.get(self.entities.workday_sensor)
        if ha_state is None:
            return None
        raw_state = str(getattr(ha_state, "state", "")).strip().lower()
        if raw_state == "on":
            return True
        if raw_state == "off":
            return False
        return None

    def _record_epex_failure(self, now_utc: int) -> None:
        backoff_index = min(self._epex_fail_count, len(EPEX_RETRY_BACKOFF_S) - 1)
        self._epex_fail_count += 1
        self._epex_next_retry_utc = int(now_utc) + EPEX_RETRY_BACKOFF_S[backoff_index]

    async def _async_call_epex_interval(
        self,
        entry_id: str,
        start_utc: int,
        end_candidates_utc: Sequence[int],
        *,
        interval: str,
    ) -> tuple[dict[int, float], Exception | None]:
        """Query EnergyZero for one interval with end-of-today fallback."""
        start_iso = time_utils.utc_to_local_dt(start_utc, self.tz_name).isoformat()
        last_err: Exception | None = None
        best_prices: dict[int, float] = {}
        for idx, end_utc in enumerate(end_candidates_utc):
            has_fallback = idx + 1 < len(end_candidates_utc)
            payload: dict[str, Any] = {
                "config_entry": entry_id,
                "incl_vat": False,
                "price_type": "market",
                "interval": interval,
                "start": start_iso,
                "end": time_utils.utc_to_local_dt(end_utc, self.tz_name).isoformat(),
            }
            try:
                response = await self._async_call_service(
                    "energyzero", "get_energy_prices", payload
                )
            except Exception as err:
                last_err = err
                if has_fallback and _is_missing_price_data_error(err):
                    _LOGGER.debug(
                        "EnergyZero %s prices through tomorrow not yet available (%s); "
                        "retrying through end of today",
                        interval,
                        err,
                    )
                    continue
                return best_prices, err
            parsed = _parse_epex_response(response)
            if parsed:
                best_prices = parsed
            if interval == "quarter":
                future_slots = sum(1 for ts_utc in parsed if ts_utc >= start_utc)
            else:
                expanded, _ = forecast_bridge.normalize_epex_prices(
                    parsed, resolution="hour_expanded"
                )
                future_slots = sum(1 for ts_utc in expanded if ts_utc >= start_utc)
            if future_slots >= l2.HORIZON_MIN_SLOTS or not has_fallback:
                return best_prices, None
            _LOGGER.debug(
                "EnergyZero %s response through tomorrow returned only %d future "
                "slot(s); retrying through end of today",
                interval,
                future_slots,
            )
        return best_prices, last_err

    async def async_fetch_epex(
        self,
        now_utc: int,
        *,
        force: bool = False,
        cache: l2.ForecastCacheSnapshot | None = None,
    ) -> tuple[dict[int, float], l2.PriceResolution] | None:
        """Fetch market EPEX spot prices (`incl_vat=False`) with hour fallback."""
        start_utc = forecast_bridge.align_to_quarter_utc(now_utc)
        if not force:
            if cache is not None:
                covers_tomorrow = forecast_bridge.epex_covers_tomorrow(
                    cache.epex_prices_eur_kwh, start_utc, tz_name=self.tz_name
                )
                cached_epex_fetched_utc = cache.epex_fetched_utc
            else:
                covers_tomorrow = False
                cached_epex_fetched_utc = None
            is_poll_due = forecast_bridge.should_poll_epex(
                int(now_utc),
                cached_epex_fetched_utc,
                covers_tomorrow=covers_tomorrow,
                tz_name=self.tz_name,
            )
            if not is_poll_due or (
                self._epex_next_retry_utc is not None
                and int(now_utc) < self._epex_next_retry_utc
            ):
                return None
        entry_id = self._discover_config_entry_id(
            "energyzero", self.entities.energyzero_config_entry_id
        )
        if entry_id is None:
            _LOGGER.warning("Skipping EnergyZero fetch: no config entry found")
            self._record_epex_failure(now_utc)
            return None
        local_today = time_utils.utc_to_local_dt(start_utc, self.tz_name).date()
        end_tomorrow_utc = _local_day_end_utc(
            local_today + timedelta(days=1), self.tz_name
        )
        end_today_utc = _local_day_end_utc(local_today, self.tz_name)
        end_candidates = (end_tomorrow_utc, end_today_utc)

        quarter_prices, quarter_err = await self._async_call_epex_interval(
            entry_id, start_utc, end_candidates, interval="quarter"
        )
        if (
            sum(1 for ts_utc in quarter_prices if ts_utc >= start_utc)
            >= l2.HORIZON_MIN_SLOTS
        ):
            self._epex_fail_count = 0
            self._epex_next_retry_utc = None
            return quarter_prices, "quarter"
        if quarter_err is not None:
            if _is_unrecoverable_epex_error(quarter_err):
                _LOGGER.warning("EnergyZero fetch failed: %s", quarter_err)
                self._record_epex_failure(now_utc)
                return None
            _LOGGER.warning(
                "EnergyZero quarter fetch failed (%s); falling back to hourly",
                quarter_err,
            )

        hourly_prices, hourly_err = await self._async_call_epex_interval(
            entry_id, start_utc, end_candidates, interval="hour"
        )
        if hourly_err is not None and not hourly_prices:
            _LOGGER.warning("EnergyZero hourly fallback fetch failed: %s", hourly_err)
            self._record_epex_failure(now_utc)
            return None
        expanded_prices, effective_resolution = forecast_bridge.normalize_epex_prices(
            hourly_prices, resolution="hour_expanded"
        )
        if (
            sum(1 for ts_utc in expanded_prices if ts_utc >= start_utc)
            < l2.HORIZON_MIN_SLOTS
        ):
            _LOGGER.warning("EnergyZero returned insufficient future prices")
            self._record_epex_failure(now_utc)
            return None
        self._epex_fail_count = 0
        self._epex_next_retry_utc = None
        return expanded_prices, effective_resolution

    async def async_fetch_weather(
        self,
        now_utc: int,
        *,
        force: bool = False,
        cache: l2.ForecastCacheSnapshot | None = None,
        now_mono: float | None = None,
    ) -> tuple[l2.WeatherAnchor, ...] | None:
        """Fetch hourly weather forecast and return typed `WeatherAnchor`s."""
        current_mono_s = float(now_mono) if now_mono is not None else self._monotonic()
        if (
            not force
            and cache is not None
            and cache.weather_anchors
            and _is_rate_limited(
                current_mono_s,
                self._last_weather_poll_mono,
                cache.weather_fetched_utc,
                now_utc,
                WEATHER_MIN_POLL_S,
            )
        ):
            return None
        entity_id = (
            self.entities.weather_forecast_entity or self.entities.weather_entity
        )
        if not entity_id:
            return None
        states = getattr(self.hass, "states", None)
        ha_state = states.get(entity_id) if states is not None else None
        attrs = getattr(ha_state, "attributes", None)
        raw_wind_unit = (
            attrs.get("wind_speed_unit") if isinstance(attrs, Mapping) else None
        )
        if isinstance(raw_wind_unit, str) and raw_wind_unit.strip():
            wind_unit: str | None = raw_wind_unit.strip()
        else:
            wind_unit = None
        try:
            service_response = await self._async_call_service(
                "weather",
                "get_forecasts",
                {"entity_id": entity_id, "type": "hourly"},
            )
        except Exception as err:
            _LOGGER.warning("Weather forecast fetch failed for %s: %s", entity_id, err)
            return None
        anchors = _parse_weather_response(service_response, entity_id, wind_unit)
        if not anchors:
            _LOGGER.warning(
                "Weather entity %s returned empty hourly forecast", entity_id
            )
            return None
        self._last_weather_poll_mono = current_mono_s
        return anchors

    async def async_fetch_solar(
        self,
        now_utc: int,
        *,
        force: bool = False,
        cache: l2.ForecastCacheSnapshot | None = None,
        now_mono: float | None = None,
    ) -> tuple[dict[int, float], int] | None:
        """Fetch Forecast.Solar at `<= 1x/h` returning `(solar_wh_by_ts, period_s)`.

        Records `_last_solar_poll_mono` on completion or error (not on
        `asyncio.CancelledError`) and detects the true step period `[900|1800|3600]`.
        """
        current_mono_s = float(now_mono) if now_mono is not None else self._monotonic()
        cached_solar_fetched_utc = (
            cache.solar_fetched_utc if cache is not None else None
        )
        if not force and _is_rate_limited(
            current_mono_s,
            self._last_solar_poll_mono,
            cached_solar_fetched_utc,
            now_utc,
            FORECAST_SOLAR_MIN_POLL_S,
        ):
            return None
        entry_id = self._discover_config_entry_id(
            "forecast_solar", self.entities.forecast_solar_config_entry_id
        )
        if entry_id is None:
            _LOGGER.debug("Skipping Forecast.Solar fetch: no config entry found")
            return None
        start_utc = forecast_bridge.align_to_quarter_utc(now_utc)
        end_utc = start_utc + SOLAR_QUERY_HORIZON_HOURS * 3600
        service_request: dict[str, Any] = {
            "config_entry": entry_id,
            "resolution": "raw",
            "start": time_utils.utc_to_local_dt(start_utc, self.tz_name).isoformat(),
            "end": time_utils.utc_to_local_dt(end_utc, self.tz_name).isoformat(),
        }
        try:
            try:
                service_response = await self._async_call_service(
                    "forecast_solar", "get_forecast", service_request
                )
            except ServiceValidationError:
                service_response = await self._async_call_service(
                    "forecast_solar",
                    "get_forecast",
                    {"config_entry": entry_id, "resolution": "raw"},
                )
        except Exception as err:
            self._last_solar_poll_mono = current_mono_s
            _LOGGER.warning("Forecast.Solar fetch failed: %s", err)
            return None
        self._last_solar_poll_mono = current_mono_s
        solar_wh, period_s = _parse_solar_response(service_response, entry_id)
        if not solar_wh:
            _LOGGER.debug("Forecast.Solar returned no valid energy/power points")
            return None
        return solar_wh, period_s

    async def async_fetch_schedules(
        self,
        schedule_entity_ids: Sequence[str],
        now_utc: int,
        *,
        force: bool = False,
        cache: l2.ForecastCacheSnapshot | None = None,
        now_mono: float | None = None,
    ) -> dict[str, l2.WeeklySchedule] | None:
        """Fetch weekly schedules via `schedule.get_schedule` as `WeeklySchedule`s."""
        del now_utc
        unique_ids = sorted(
            {
                entity_id.strip()
                for entity_id in schedule_entity_ids
                if isinstance(entity_id, str) and entity_id.strip()
            }
        )
        if not unique_ids:
            return {}
        current_mono_s = float(now_mono) if now_mono is not None else self._monotonic()
        all_cached = cache is not None and all(
            entity_id in cache.schedules_by_entity for entity_id in unique_ids
        )
        if (
            not force
            and all_cached
            and self._last_schedules_poll_mono is not None
            and (current_mono_s - self._last_schedules_poll_mono) < SCHEDULES_MIN_POLL_S
        ):
            return None
        try:
            service_response = await self._async_call_service(
                "schedule", "get_schedule", {"entity_id": unique_ids}
            )
        except Exception as err:
            _LOGGER.warning("Schedule fetch failed for %s: %s", unique_ids, err)
            return None
        parsed = _parse_schedules_response(service_response)
        if not parsed:
            return None
        self._last_schedules_poll_mono = current_mono_s
        return parsed

    async def async_refresh_cache(
        self,
        existing: l2.ForecastCacheSnapshot | None,
        *,
        now_utc: int,
        schedule_entity_ids: Sequence[str] = (),
        fetch_epex: bool = True,
        force_epex: bool = False,
        force_weather: bool = False,
        force_solar: bool = False,
        force_schedules: bool = False,
        now_mono: float | None = None,
    ) -> l2.ForecastCacheSnapshot:
        """Poll due forecast sources concurrently and merge into cache snapshot."""
        start_utc = forecast_bridge.align_to_quarter_utc(now_utc)
        if existing is not None:
            previously_covered_tomorrow = forecast_bridge.epex_covers_tomorrow(
                existing.epex_prices_eur_kwh, start_utc, tz_name=self.tz_name
            )
        else:
            previously_covered_tomorrow = False
        current_mono_s = float(now_mono) if now_mono is not None else self._monotonic()

        async def _no_epex() -> tuple[dict[int, float], l2.PriceResolution] | None:
            return None

        async def _no_schedules() -> dict[str, l2.WeeklySchedule] | None:
            return None

        if fetch_epex:
            epex_coro = self.async_fetch_epex(now_utc, force=force_epex, cache=existing)
        else:
            epex_coro = _no_epex()

        if schedule_entity_ids:
            schedules_coro = self.async_fetch_schedules(
                schedule_entity_ids,
                now_utc,
                force=force_schedules,
                cache=existing,
                now_mono=current_mono_s,
            )
        else:
            schedules_coro = _no_schedules()

        raw_epex, raw_weather, raw_solar, raw_schedules = await asyncio.gather(
            epex_coro,
            self.async_fetch_weather(
                now_utc, force=force_weather, cache=existing, now_mono=current_mono_s
            ),
            self.async_fetch_solar(
                now_utc, force=force_solar, cache=existing, now_mono=current_mono_s
            ),
            schedules_coro,
            return_exceptions=True,
        )
        for fetch_outcome in (raw_epex, raw_weather, raw_solar, raw_schedules):
            if isinstance(fetch_outcome, BaseException) and not isinstance(
                fetch_outcome, Exception
            ):
                raise fetch_outcome

        if isinstance(raw_epex, BaseException):
            _LOGGER.warning("EPEX forecast fetch raised unexpectedly: %s", raw_epex)
            epex_result = None
        else:
            epex_result = raw_epex

        if isinstance(raw_weather, BaseException):
            _LOGGER.warning(
                "Weather forecast fetch raised unexpectedly: %s", raw_weather
            )
            weather_result = None
        else:
            weather_result = raw_weather

        if isinstance(raw_solar, BaseException):
            _LOGGER.warning("Solar forecast fetch raised unexpectedly: %s", raw_solar)
            solar_result = None
        else:
            solar_result = raw_solar

        if isinstance(raw_schedules, BaseException):
            _LOGGER.warning("Schedule fetch raised unexpectedly: %s", raw_schedules)
            schedules_result = None
        else:
            schedules_result = raw_schedules

        now_utc_int = int(now_utc)
        if epex_result is not None:
            new_epex: dict[int, float] | None = epex_result[0]
            epex_resolution: l2.PriceResolution | None = epex_result[1]
            epex_fetched_utc: int | None = now_utc_int
        else:
            new_epex = None
            epex_resolution = None
            epex_fetched_utc = None

        weather_fetched_utc = now_utc_int if weather_result is not None else None

        if solar_result is not None:
            new_solar_wh: dict[int, float] | None = solar_result[0]
            solar_period_s: int | None = solar_result[1]
            solar_fetched_utc: int | None = now_utc_int
        else:
            new_solar_wh = None
            solar_period_s = None
            solar_fetched_utc = None

        merged = forecast_bridge.merge_forecast_cache(
            existing,
            now_utc=now_utc_int,
            new_epex=new_epex,
            epex_resolution=epex_resolution,
            epex_fetched_utc=epex_fetched_utc,
            new_weather_anchors=weather_result,
            weather_fetched_utc=weather_fetched_utc,
            new_solar_wh=new_solar_wh,
            solar_period_s=solar_period_s,
            solar_fetched_utc=solar_fetched_utc,
            new_schedules=schedules_result,
        )
        self.last_epex_newly_covered_tomorrow = (
            not previously_covered_tomorrow
            and forecast_bridge.epex_covers_tomorrow(
                merged.epex_prices_eur_kwh, start_utc, tz_name=self.tz_name
            )
        )
        return merged
