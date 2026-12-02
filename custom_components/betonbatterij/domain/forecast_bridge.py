"""Pure-Python 15-minute UTC forecast normalization and exogenous bridge (Layer 2a).

Owns EPEX normalization, hourly weather interpolation, solar Wh-to-W scaling
with Kasten-Czeplak cloud fallback, fail-safe Basis horizon synthesis,
timestamp-merged cache persistence, Dutch workday calendar, and time-based
exogenous projection. Zero `homeassistant.*`, `numpy`, `scipy`, or `engine.py`
imports (`"requirements": []`); zero setpoint projection.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any

from custom_components.betonbatterij.domain import (
    contracts,
    layer2_contracts,
    priors,
    solar_weather,
    time_utils,
)

DT_PLAN_S: int = layer2_contracts.DT_PLAN_S
HALF_SLOT_S: int = DT_PLAN_S // 2
HORIZON_MIN_SLOTS: int = layer2_contracts.HORIZON_MIN_SLOTS
HORIZON_NOMINAL_MIN_SLOTS: int = layer2_contracts.HORIZON_NOMINAL_MIN_SLOTS
HORIZON_MAX_SLOTS: int = layer2_contracts.HORIZON_MAX_SLOTS

SYNTHESIZED_BASIS_SLOTS: int = 96  # 24 h fail-safe Basis horizon
SYNTHESIZED_BASIS_PRICE_EUR_KWH: float = 0.10
SYNTHESIZED_BASIS_TEMP_C: float = 8.0

WEATHER_MAX_CACHE_AGE_S: int = 86_400
WEATHER_HEAD_ZOH_MAX_S: int = 2700
WEATHER_TAIL_ZOH_MAX_S: int = 2700
START_ANCHOR_MAX_DELTA_C: float = 2.5
START_ANCHOR_DECAY_SLOTS: int = 4
CACHE_PRUNE_GRACE_S: int = 3600

EPEX_NORMAL_REFRESH_S: int = 10_800
EPEX_RETRY_LOCAL_TIMES: tuple[tuple[int, int], ...] = (
    (13, 5),
    (13, 30),
    (14, 5),
    (15, 5),
)

DEFAULT_RH_PCT: float = 80.0
DEFAULT_WIND_MS: float = 3.0
DEFAULT_CLOUD_COVER_FRAC: float = 0.50

SCREEN_HOLD_S: float = 7200.0
SCREEN_RAMP_S: float = 3600.0
SCREEN_OPEN_SEASON_TEMP_C: float = 16.0
Q_INT_KT_FORECAST_TAU_S: float = 3600.0

RH_CONDITION_MAP: Mapping[str, float] = {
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
CLOUD_CONDITION_MAP: Mapping[str, float] = {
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
_WIND_UNIT_TO_MS_SCALE: Mapping[str, float] = {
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
}


@dataclass(frozen=True, slots=True)
class _InterpolatedWeather:
    """Interpolated weather sample at one 15-minute slot midpoint."""

    t_out_c: float
    rh_pct: float
    rh_source: layer2_contracts.RhSource
    v_wind_ms: float
    cloud_cover_frac: float


def _to_utc_datetime(raw_dt: datetime) -> datetime:
    if raw_dt.tzinfo is None:
        return raw_dt.replace(tzinfo=UTC)
    return raw_dt.astimezone(UTC)


def _parse_ts_utc(raw_timestamp: Any) -> int | None:
    if time_utils.is_finite_float(raw_timestamp):
        return math.floor(float(raw_timestamp))
    if isinstance(raw_timestamp, datetime):
        utc_dt = _to_utc_datetime(raw_timestamp)
        return math.floor(utc_dt.timestamp())
    if isinstance(raw_timestamp, str):
        text = raw_timestamp.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            pass
        iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            parsed_dt = datetime.fromisoformat(iso_text)
        except ValueError:
            return None
        utc_dt = _to_utc_datetime(parsed_dt)
        return math.floor(utc_dt.timestamp())
    return None


def _finite_or(value: float, default: float) -> float:
    parsed_value = time_utils.parse_finite_float(value)
    if parsed_value is not None:
        return parsed_value
    return default


def align_to_quarter_utc(ts_utc: int | float) -> int:
    """Floors a UTC epoch timestamp to its enclosing 15-minute boundary [s]."""
    return (math.floor(ts_utc) // DT_PLAN_S) * DT_PLAN_S


def build_quarter_grid_utc(
    t0_utc: int,
    n_slots: int,
    *,
    cap_max: bool = True,
) -> tuple[int, ...]:
    """Builds a monotonic 15-minute UTC slot grid starting at `t0_utc`."""
    aligned_start_utc = align_to_quarter_utc(t0_utc)
    non_negative_slots = max(0, int(n_slots))
    if cap_max:
        slot_count = min(non_negative_slots, HORIZON_MAX_SLOTS)
    else:
        slot_count = non_negative_slots
    return tuple(
        aligned_start_utc + slot_index * DT_PLAN_S for slot_index in range(slot_count)
    )


@lru_cache(maxsize=64)
def easter_sunday(year: int) -> date:
    """Computes Gregorian Easter Sunday via Meeus/Jones/Butcher algorithm."""
    golden_year_mod19 = year % 19
    century = year // 100
    year_in_century = year % 100
    leap_centuries = century // 4
    century_remainder = century % 4
    proemptosis = (century + 8) // 25
    metemptosis = (century - proemptosis + 1) // 3
    epact = (19 * golden_year_mod19 + century - leap_centuries - metemptosis + 15) % 30
    leap_years_in_century = year_in_century // 4
    year_remainder = year_in_century % 4
    weekday_offset = (
        32 + 2 * century_remainder + 2 * leap_years_in_century - epact - year_remainder
    ) % 7
    month_correction = (golden_year_mod19 + 11 * epact + 22 * weekday_offset) // 451
    month_day_code = epact + weekday_offset - 7 * month_correction + 114
    month = month_day_code // 31
    day_of_month = (month_day_code % 31) + 1
    return date(year, month, day_of_month)


@lru_cache(maxsize=64)
def nl_public_holidays(year: int) -> frozenset[date]:
    """Returns statutory Dutch public holidays for `year` (incl. 5-yr lustrum)."""
    easter_date = easter_sunday(year)
    if date(year, 4, 27).weekday() == 6:
        kings_day = date(year, 4, 26)
    else:
        kings_day = date(year, 4, 27)
    holidays = {
        date(year, 1, 1),
        easter_date,
        easter_date + timedelta(days=1),
        kings_day,
        easter_date + timedelta(days=39),
        easter_date + timedelta(days=49),
        easter_date + timedelta(days=50),
        date(year, 12, 25),
        date(year, 12, 26),
    }
    if year % 5 == 0:
        holidays.add(date(year, 5, 5))
    return frozenset(holidays)


def is_nl_workday(local_date: date) -> bool:
    """Returns True when `local_date` is Mon-Fri and not a Dutch holiday."""
    return local_date.weekday() < 5 and local_date not in nl_public_holidays(
        local_date.year
    )


def resolve_workday_flag(
    local_date: date,
    today_local_date: date,
    *,
    ha_workday_today: bool | None = None,
) -> bool:
    """Uses HA `workday` sensor for today and `is_nl_workday` for future days."""
    if local_date == today_local_date and ha_workday_today is not None:
        return bool(ha_workday_today)
    return is_nl_workday(local_date)


def convert_wind_speed_to_ms(
    value: float | None,
    unit: str | None = "m/s",
) -> float:
    """Converts wind speed into `m/s`, defaulting to `3.0 m/s` on invalid data."""
    wind_speed_raw = time_utils.parse_finite_float(value)
    if wind_speed_raw is None or wind_speed_raw < 0.0 or not isinstance(unit, str):
        return DEFAULT_WIND_MS
    unit_scale = _WIND_UNIT_TO_MS_SCALE.get(unit.strip().lower())
    if unit_scale is None:
        return DEFAULT_WIND_MS
    return wind_speed_raw * unit_scale


def resolve_rh_from_weather(
    humidity_pct: float | None,
    condition: str | None,
) -> tuple[float, layer2_contracts.RhSource]:
    """Resolves outdoor RH [%] with 5-tier condition fallback (`96/92/85/78/70`)."""
    parsed_humidity_pct = time_utils.parse_finite_float(humidity_pct)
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
    parsed_coverage_pct = time_utils.parse_finite_float(cloud_coverage_pct)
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
) -> layer2_contracts.WeatherAnchor | None:
    """Normalizes one raw HA hourly weather forecast row into `WeatherAnchor`."""
    anchor_ts_utc = _parse_ts_utc(raw.get("ts_utc"))
    if anchor_ts_utc is None:
        anchor_ts_utc = _parse_ts_utc(raw.get("datetime"))
    outdoor_temp_c = time_utils.parse_finite_float(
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
        time_utils.parse_finite_float(raw.get("humidity", raw.get("rh_pct"))),
        condition_key,
    )
    raw_wind_unit = raw.get("wind_speed_unit", wind_unit)
    if isinstance(raw_wind_unit, str):
        effective_wind_unit: str | None = raw_wind_unit
    else:
        effective_wind_unit = wind_unit
    wind_speed_ms = convert_wind_speed_to_ms(
        time_utils.parse_finite_float(raw.get("wind_speed", raw.get("v_wind_ms"))),
        effective_wind_unit,
    )

    direct_cloud_frac = time_utils.parse_finite_float(raw.get("cloud_cover_frac"))
    if direct_cloud_frac is not None:
        cloud_cover_frac = max(0.0, min(1.0, direct_cloud_frac))
    else:
        cloud_cover_frac = resolve_cloud_cover_frac(
            time_utils.parse_finite_float(raw.get("cloud_coverage")),
            condition_key,
        )

    if humidity_source == "forecast":
        forecast_rh_pct: float | None = humidity_pct
    else:
        forecast_rh_pct = None

    return layer2_contracts.WeatherAnchor(
        ts_utc=anchor_ts_utc,
        t_out_c=outdoor_temp_c,
        v_wind_ms=wind_speed_ms,
        rh_pct=forecast_rh_pct,
        rh_source=humidity_source,
        cloud_cover_frac=cloud_cover_frac,
        condition=condition_key,
    )


def expand_hourly_prices_to_quarters(
    hourly_prices_utc: Mapping[int, float],
) -> dict[int, float]:
    """Expands hourly EPEX prices to 15-minute UTC slots via Zero-Order Hold."""
    quarter_prices_utc: dict[int, float] = {}
    for raw_ts, raw_price in sorted(hourly_prices_utc.items()):
        parsed_price = time_utils.parse_finite_float(raw_price)
        if parsed_price is not None:
            hour_start_utc = align_to_quarter_utc(raw_ts)
            for quarter_offset in range(4):
                quarter_prices_utc[hour_start_utc + quarter_offset * DT_PLAN_S] = (
                    parsed_price
                )
    return quarter_prices_utc


def normalize_epex_prices(
    raw_prices_utc: Mapping[int, float],
    resolution: layer2_contracts.PriceResolution = "quarter",
) -> tuple[dict[int, float], layer2_contracts.PriceResolution]:
    """Normalizes raw EPEX prices to 15-min UTC keys, auto-expanding hourly."""
    aligned_prices_utc: dict[int, float] = {}
    for raw_ts, raw_price in raw_prices_utc.items():
        parsed_ts_utc = _parse_ts_utc(raw_ts)
        parsed_price = time_utils.parse_finite_float(raw_price)
        if parsed_ts_utc is not None and parsed_price is not None:
            aligned_prices_utc[align_to_quarter_utc(parsed_ts_utc)] = parsed_price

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


def epex_covers_tomorrow(
    epex_prices_utc: Mapping[int, float],
    now_utc: int,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> bool:
    """True when at least one finite price exists at/beyond tomorrow 23:00."""
    tomorrow_date = time_utils.utc_to_local_dt(now_utc, tz_name).date() + timedelta(
        days=1
    )
    required_ts_utc = time_utils.local_wall_to_utc(
        tomorrow_date.year,
        tomorrow_date.month,
        tomorrow_date.day,
        23,
        0,
        tz_name,
    )
    return any(
        slot_ts_utc >= required_ts_utc and time_utils.is_finite_float(price_eur_kwh)
        for slot_ts_utc, price_eur_kwh in epex_prices_utc.items()
    )


def should_poll_epex(
    now_utc: int,
    epex_fetched_utc: int | None,
    *,
    covers_tomorrow: bool,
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
    return epex_fetched_utc < time_utils.local_midnight_utc(now_utc, tz_name)


def _clear_sky_poa_at(
    ts_utc: int,
    lat_deg: float,
    lon_deg: float,
    pv_tilt_deg: float,
    pv_azimuth_deg: float,
) -> float:
    solar_elevation_deg, solar_azimuth_deg = solar_weather.solar_position(
        ts_utc,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
    )
    return solar_weather.clear_sky_poa_wm2(
        solar_elevation_deg,
        solar_azimuth_deg,
        tilt_deg=pv_tilt_deg,
        panel_az_deg=pv_azimuth_deg,
    )


def kasten_czeplak_pv_fallback_w(
    ts_mid_utc: int,
    cloud_cover_frac: float,
    *,
    lat_deg: float = priors.LATITUDE_DEG,
    lon_deg: float = priors.LONGITUDE_DEG,
    pv_peak_kwp: float = priors.PV_PEAK_KWP,
    pv_tilt_deg: float = priors.PV_TILT_DEG,
    pv_azimuth_deg: float = priors.PV_AZIMUTH_DEG,
) -> float:
    """Synthesizes PV roof power [W] via `P_peak * I_clear * (1 - 0.75 * c^3.4)`."""
    clear_sky_poa_wm2 = _clear_sky_poa_at(
        ts_mid_utc,
        lat_deg,
        lon_deg,
        pv_tilt_deg,
        pv_azimuth_deg,
    )
    if clear_sky_poa_wm2 <= 0.0:
        return 0.0

    if time_utils.is_finite_float(pv_peak_kwp) and pv_peak_kwp > 0:
        effective_peak_kwp = float(pv_peak_kwp)
    else:
        effective_peak_kwp = float(priors.PV_PEAK_KWP)

    parsed_cloud_frac = time_utils.parse_finite_float(cloud_cover_frac)
    if parsed_cloud_frac is None:
        clamped_cloud_frac = DEFAULT_CLOUD_COVER_FRAC
    else:
        clamped_cloud_frac = max(0.0, min(1.0, parsed_cloud_frac))

    transmittance = 1.0 - 0.75 * (clamped_cloud_frac**3.4)
    return max(0.0, effective_peak_kwp * clear_sky_poa_wm2 * transmittance)


def _resolve_solar_series(
    slot_timestamps_utc: Sequence[int],
    cloud_cover_series: Sequence[float],
    solar_wh_by_ts: Mapping[int, float],
    solar_period_s: int,
    *,
    lat_deg: float,
    lon_deg: float,
    pv_peak_kwp: float,
    pv_tilt_deg: float,
    pv_azimuth_deg: float,
) -> tuple[list[float], list[layer2_contracts.SolarSource]]:
    """Scales `solar_wh_by_ts` via `solar_period_s` with cloud fallback."""
    effective_period_s = int(solar_period_s) if solar_period_s > 0 else 3600

    parsed_solar_entries: list[tuple[int, float]] = []
    for raw_ts, raw_energy_wh in solar_wh_by_ts.items():
        entry_ts_utc = _parse_ts_utc(raw_ts)
        parsed_energy_wh = time_utils.parse_finite_float(raw_energy_wh)
        if entry_ts_utc is not None and parsed_energy_wh is not None:
            parsed_solar_entries.append((entry_ts_utc, max(0.0, parsed_energy_wh)))
    sorted_solar_entries = sorted(parsed_solar_entries)

    if sorted_solar_entries:
        min_solar_ts_utc: int | None = sorted_solar_entries[0][0]
        max_solar_ts_utc: int | None = sorted_solar_entries[-1][0] + effective_period_s
    else:
        min_solar_ts_utc = None
        max_solar_ts_utc = None

    quarter_power_by_ts: dict[int, float] = {}
    if effective_period_s < DT_PLAN_S:
        quarter_energy_wh: dict[int, float] = {}
        for entry_ts_utc, energy_wh in sorted_solar_entries:
            quarter_ts_utc = align_to_quarter_utc(entry_ts_utc)
            quarter_energy_wh[quarter_ts_utc] = (
                quarter_energy_wh.get(quarter_ts_utc, 0.0) + energy_wh
            )
        quarter_power_by_ts = {
            quarter_ts_utc: 4.0 * total_wh
            for quarter_ts_utc, total_wh in quarter_energy_wh.items()
        }
    else:
        quarters_per_period = max(1, round(effective_period_s / DT_PLAN_S))
        for entry_ts_utc, energy_wh in sorted_solar_entries:
            period_start_utc = align_to_quarter_utc(entry_ts_utc)
            if energy_wh <= 0.0:
                for quarter_index in range(quarters_per_period):
                    quarter_power_by_ts[
                        period_start_utc + quarter_index * DT_PLAN_S
                    ] = 0.0
            elif quarters_per_period == 1:
                quarter_power_by_ts[period_start_utc] = energy_wh * (
                    3600.0 / float(effective_period_s)
                )
            else:
                clear_sky_weights = [
                    _clear_sky_poa_at(
                        period_start_utc + quarter_index * DT_PLAN_S + HALF_SLOT_S,
                        lat_deg,
                        lon_deg,
                        pv_tilt_deg,
                        pv_azimuth_deg,
                    )
                    for quarter_index in range(quarters_per_period)
                ]
                weight_sum = sum(clear_sky_weights)
                power_scale = 4.0 * energy_wh / weight_sum if weight_sum > 0.0 else 0.0
                for quarter_index in range(quarters_per_period):
                    quarter_ts_utc = period_start_utc + quarter_index * DT_PLAN_S
                    quarter_power_by_ts[quarter_ts_utc] = (
                        clear_sky_weights[quarter_index] * power_scale
                    )

    pv_power_series_w: list[float] = []
    solar_source_series: list[layer2_contracts.SolarSource] = []
    for slot_index, slot_ts_utc in enumerate(slot_timestamps_utc):
        slot_mid_ts_utc = slot_ts_utc + HALF_SLOT_S
        pv_power_w = quarter_power_by_ts.get(slot_ts_utc)
        if (
            pv_power_w is None
            and min_solar_ts_utc is not None
            and max_solar_ts_utc is not None
            and (min_solar_ts_utc - 43_200) <= slot_ts_utc <= (max_solar_ts_utc + 3600)
            and _clear_sky_poa_at(
                slot_mid_ts_utc,
                lat_deg,
                lon_deg,
                pv_tilt_deg,
                pv_azimuth_deg,
            )
            <= 0.0
        ):
            pv_power_w = 0.0

        if pv_power_w is not None:
            pv_power_series_w.append(max(0.0, pv_power_w))
            solar_source_series.append("forecast_solar")
        else:
            fallback_pv_w = kasten_czeplak_pv_fallback_w(
                slot_mid_ts_utc,
                cloud_cover_series[slot_index],
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                pv_peak_kwp=pv_peak_kwp,
                pv_tilt_deg=pv_tilt_deg,
                pv_azimuth_deg=pv_azimuth_deg,
            )
            pv_power_series_w.append(fallback_pv_w)
            solar_source_series.append("clear_sky_cloud_fallback")
    return pv_power_series_w, solar_source_series


def _resolve_anchor_humidity(
    anchor: layer2_contracts.WeatherAnchor,
) -> tuple[float, layer2_contracts.RhSource]:
    if anchor.rh_pct is not None and 0.0 <= anchor.rh_pct <= 100.0:
        return anchor.rh_pct, anchor.rh_source
    return resolve_rh_from_weather(None, anchor.condition)


def _interpolate_weather(
    anchors: Sequence[layer2_contracts.WeatherAnchor],
    slot_ts_utc: int,
) -> _InterpolatedWeather | None:
    if (
        not anchors
        or slot_ts_utc < anchors[0].ts_utc - WEATHER_HEAD_ZOH_MAX_S
        or slot_ts_utc > anchors[-1].ts_utc + WEATHER_TAIL_ZOH_MAX_S
    ):
        return None

    slot_mid_ts_utc = slot_ts_utc + HALF_SLOT_S
    if slot_mid_ts_utc <= anchors[0].ts_utc or len(anchors) == 1:
        anchor = anchors[0]
        humidity_pct, humidity_source = _resolve_anchor_humidity(anchor)
        return _InterpolatedWeather(
            t_out_c=anchor.t_out_c,
            rh_pct=humidity_pct,
            rh_source=humidity_source,
            v_wind_ms=anchor.v_wind_ms,
            cloud_cover_frac=anchor.cloud_cover_frac,
        )
    if slot_mid_ts_utc >= anchors[-1].ts_utc:
        anchor = anchors[-1]
        humidity_pct, humidity_source = _resolve_anchor_humidity(anchor)
        return _InterpolatedWeather(
            t_out_c=anchor.t_out_c,
            rh_pct=humidity_pct,
            rh_source=humidity_source,
            v_wind_ms=anchor.v_wind_ms,
            cloud_cover_frac=anchor.cloud_cover_frac,
        )

    low_idx = 0
    high_idx = len(anchors) - 1
    while low_idx + 1 < high_idx:
        mid_idx = (low_idx + high_idx) // 2
        if anchors[mid_idx].ts_utc <= slot_mid_ts_utc:
            low_idx = mid_idx
        else:
            high_idx = mid_idx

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

    return _InterpolatedWeather(
        t_out_c=outdoor_temp_c,
        rh_pct=humidity_pct,
        rh_source=humidity_source,
        v_wind_ms=wind_speed_ms,
        cloud_cover_frac=cloud_cover_frac,
    )


def _apply_live_start_anchor(
    outdoor_temp_series_c: list[float],
    t_out_live_c: float | None,
) -> None:
    live_temp_c = time_utils.parse_finite_float(t_out_live_c)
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


def _merge_epex_cache(
    existing: layer2_contracts.ForecastCacheSnapshot | None,
    new_epex: Mapping[int, float] | None,
    epex_resolution: layer2_contracts.PriceResolution | None,
    epex_fetched_utc: int | None,
    *,
    now_ts_utc: int,
    prune_before_utc: int,
) -> tuple[dict[int, float], layer2_contracts.PriceResolution, int | None]:
    merged_epex_prices: dict[int, float] = {}
    resolved_epex_resolution: layer2_contracts.PriceResolution = "quarter"
    resolved_epex_fetched_utc: int | None = None
    if existing is not None:
        for slot_ts_utc, price_eur_kwh in existing.epex_prices_eur_kwh.items():
            if slot_ts_utc >= prune_before_utc and time_utils.is_finite_float(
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


def _merge_weather_cache(
    existing: layer2_contracts.ForecastCacheSnapshot | None,
    new_weather_anchors: Sequence[layer2_contracts.WeatherAnchor] | None,
    weather_fetched_utc: int | None,
    *,
    now_ts_utc: int,
    prune_before_utc: int,
) -> tuple[tuple[layer2_contracts.WeatherAnchor, ...], int | None]:
    weather_by_ts: dict[int, layer2_contracts.WeatherAnchor] = {}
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


def _merge_solar_cache(
    existing: layer2_contracts.ForecastCacheSnapshot | None,
    new_solar_wh: Mapping[int, float] | None,
    solar_period_s: int | None,
    solar_fetched_utc: int | None,
    *,
    now_ts_utc: int,
    prune_before_utc: int,
) -> tuple[dict[int, float], int, int | None]:
    if existing is not None:
        existing_solar_period_s = existing.solar_period_s
        resolved_solar_fetched_utc: int | None = existing.solar_fetched_utc
    else:
        existing_solar_period_s = 3600
        resolved_solar_fetched_utc = None

    effective_solar_period_s = (
        int(solar_period_s)
        if solar_period_s and solar_period_s > 0
        else existing_solar_period_s
    )

    incoming_solar_wh: dict[int, float] = {}
    for raw_ts, raw_energy_wh in (new_solar_wh or {}).items():
        solar_ts_utc = _parse_ts_utc(raw_ts)
        parsed_energy_wh = time_utils.parse_finite_float(raw_energy_wh)
        if (
            solar_ts_utc is not None
            and solar_ts_utc >= prune_before_utc
            and parsed_energy_wh is not None
        ):
            incoming_solar_wh[solar_ts_utc] = max(0.0, parsed_energy_wh)

    merged_solar_wh: dict[int, float] = {}
    keep_existing_solar = existing is not None and (
        not incoming_solar_wh or effective_solar_period_s == existing_solar_period_s
    )
    if keep_existing_solar and existing is not None:
        for solar_ts_utc, energy_wh in existing.solar_wh_by_ts.items():
            if solar_ts_utc >= prune_before_utc and time_utils.is_finite_float(
                energy_wh
            ):
                merged_solar_wh[int(solar_ts_utc)] = max(0.0, float(energy_wh))

    if incoming_solar_wh:
        merged_solar_wh.update(incoming_solar_wh)
        resolved_solar_fetched_utc = (
            solar_fetched_utc if solar_fetched_utc is not None else now_ts_utc
        )
    return merged_solar_wh, effective_solar_period_s, resolved_solar_fetched_utc


def merge_forecast_cache(
    existing: layer2_contracts.ForecastCacheSnapshot | None,
    *,
    now_utc: int,
    new_epex: Mapping[int, float] | None = None,
    epex_resolution: layer2_contracts.PriceResolution | None = None,
    epex_fetched_utc: int | None = None,
    new_weather_anchors: Sequence[layer2_contracts.WeatherAnchor] | None = None,
    weather_fetched_utc: int | None = None,
    new_solar_wh: Mapping[int, float] | None = None,
    solar_period_s: int | None = None,
    solar_fetched_utc: int | None = None,
    new_schedules: Mapping[str, layer2_contracts.WeeklySchedule] | None = None,
) -> layer2_contracts.ForecastCacheSnapshot:
    """Merges incoming forecasts into a pruned timestamp-keyed cache."""
    now_ts_utc = int(now_utc)
    prune_before_utc = align_to_quarter_utc(now_ts_utc) - CACHE_PRUNE_GRACE_S

    merged_epex_prices, resolved_epex_resolution, resolved_epex_fetched_utc = (
        _merge_epex_cache(
            existing,
            new_epex,
            epex_resolution,
            epex_fetched_utc,
            now_ts_utc=now_ts_utc,
            prune_before_utc=prune_before_utc,
        )
    )
    sorted_weather_anchors, resolved_weather_fetched_utc = _merge_weather_cache(
        existing,
        new_weather_anchors,
        weather_fetched_utc,
        now_ts_utc=now_ts_utc,
        prune_before_utc=prune_before_utc,
    )
    merged_solar_wh, effective_solar_period_s, resolved_solar_fetched_utc = (
        _merge_solar_cache(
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

    return layer2_contracts.ForecastCacheSnapshot(
        epex_prices_eur_kwh=merged_epex_prices,
        epex_resolution=resolved_epex_resolution,
        epex_fetched_utc=resolved_epex_fetched_utc,
        weather_anchors=sorted_weather_anchors,
        weather_fetched_utc=resolved_weather_fetched_utc,
        solar_wh_by_ts=merged_solar_wh,
        solar_period_s=effective_solar_period_s,
        solar_fetched_utc=resolved_solar_fetched_utc,
        schedules_by_entity=merged_schedules,
    )


def _synthesize_basis_horizon(
    horizon_start_utc: int,
    anchors: Sequence[layer2_contracts.WeatherAnchor],
    *,
    weather_expired: bool,
    t_out_live_c: float | None,
    epex_resolution: layer2_contracts.PriceResolution,
    covers_tomorrow: bool,
) -> layer2_contracts.HorizonForecast:
    """Synthesizes a valid 96-slot (24 h) Basis horizon during feed outages."""
    live_temp_c = time_utils.parse_finite_float(t_out_live_c)
    if anchors and not weather_expired:
        last_anchor_temp_c: float | None = anchors[-1].t_out_c
    else:
        last_anchor_temp_c = None

    if live_temp_c is not None:
        fallback_temp_c = live_temp_c
    elif last_anchor_temp_c is not None:
        fallback_temp_c = last_anchor_temp_c
    else:
        fallback_temp_c = SYNTHESIZED_BASIS_TEMP_C

    slot_grid_utc = build_quarter_grid_utc(
        horizon_start_utc,
        SYNTHESIZED_BASIS_SLOTS,
        cap_max=True,
    )
    weather_samples: list[_InterpolatedWeather | None] = []
    outdoor_temp_series_c: list[float] = []
    for slot_ts_utc in slot_grid_utc:
        if weather_expired:
            sample: _InterpolatedWeather | None = None
        else:
            sample = _interpolate_weather(anchors, slot_ts_utc)
        weather_samples.append(sample)
        if sample is not None:
            outdoor_temp_series_c.append(sample.t_out_c)
        else:
            outdoor_temp_series_c.append(fallback_temp_c)

    _apply_live_start_anchor(outdoor_temp_series_c, live_temp_c)

    forecast_slots: list[layer2_contracts.ForecastSlot] = []
    for slot_index, (slot_ts_utc, sample) in enumerate(
        zip(slot_grid_utc, weather_samples, strict=True)
    ):
        if sample is not None:
            wind_speed_ms = sample.v_wind_ms
            humidity_pct = sample.rh_pct
            humidity_source = sample.rh_source
            cloud_cover_frac = sample.cloud_cover_frac
        else:
            wind_speed_ms = DEFAULT_WIND_MS
            humidity_pct = DEFAULT_RH_PCT
            humidity_source = "default"
            cloud_cover_frac = DEFAULT_CLOUD_COVER_FRAC

        forecast_slots.append(
            layer2_contracts.ForecastSlot(
                ts_utc=slot_ts_utc,
                p_kaal_eur_kwh=SYNTHESIZED_BASIS_PRICE_EUR_KWH,
                t_out_c=outdoor_temp_series_c[slot_index],
                v_wind_ms=wind_speed_ms,
                rh_out_pct=humidity_pct,
                rh_source=humidity_source,
                p_pv_forecast_w=0.0,
                solar_source="clear_sky_cloud_fallback",
                cloud_cover_frac=cloud_cover_frac,
            )
        )

    return layer2_contracts.HorizonForecast(
        t0_utc=horizon_start_utc,
        slots=tuple(forecast_slots),
        quality=layer2_contracts.ForecastQuality.FALLBACK_BASIS,
        fallback_basis_required=True,
        epex_resolution=epex_resolution,
        covers_tomorrow=covers_tomorrow,
        synthesized_basis=True,
    )


def build_horizon_forecast(
    cache: layer2_contracts.ForecastCacheSnapshot,
    *,
    now_utc: int,
    t_out_live_c: float | None = None,
    lat_deg: float = priors.LATITUDE_DEG,
    lon_deg: float = priors.LONGITUDE_DEG,
    pv_peak_kwp: float = priors.PV_PEAK_KWP,
    pv_tilt_deg: float = priors.PV_TILT_DEG,
    pv_azimuth_deg: float = priors.PV_AZIMUTH_DEG,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> layer2_contracts.HorizonForecast:
    """Builds an aligned 15-min UTC `HorizonForecast` from `cache`."""
    horizon_start_utc = align_to_quarter_utc(now_utc)
    normalized_epex_prices, effective_resolution = normalize_epex_prices(
        cache.epex_prices_eur_kwh,
        cache.epex_resolution,
    )
    sorted_anchors = tuple(
        sorted(cache.weather_anchors, key=lambda anchor: anchor.ts_utc)
    )
    covers_tomorrow = epex_covers_tomorrow(
        normalized_epex_prices,
        horizon_start_utc,
        tz_name=tz_name,
    )
    weather_expired = (
        cache.weather_fetched_utc is not None
        and (horizon_start_utc - cache.weather_fetched_utc) > WEATHER_MAX_CACHE_AGE_S
    )

    contiguous_epex_slots = 0
    while (
        contiguous_epex_slots < HORIZON_MAX_SLOTS
        and (horizon_start_utc + contiguous_epex_slots * DT_PLAN_S)
        in normalized_epex_prices
    ):
        contiguous_epex_slots += 1

    weather_samples: list[_InterpolatedWeather] = []
    if not weather_expired:
        for slot_index in range(HORIZON_MAX_SLOTS):
            sample = _interpolate_weather(
                sorted_anchors,
                horizon_start_utc + slot_index * DT_PLAN_S,
            )
            if sample is None:
                break
            weather_samples.append(sample)

    slot_count = min(
        contiguous_epex_slots,
        len(weather_samples),
        HORIZON_MAX_SLOTS,
    )
    if weather_expired or slot_count < HORIZON_MIN_SLOTS:
        return _synthesize_basis_horizon(
            horizon_start_utc,
            sorted_anchors,
            weather_expired=weather_expired,
            t_out_live_c=t_out_live_c,
            epex_resolution=effective_resolution,
            covers_tomorrow=covers_tomorrow,
        )

    slot_grid_utc = build_quarter_grid_utc(
        horizon_start_utc,
        slot_count,
        cap_max=True,
    )
    outdoor_temp_series_c = [
        weather_samples[slot_index].t_out_c for slot_index in range(slot_count)
    ]
    _apply_live_start_anchor(outdoor_temp_series_c, t_out_live_c)
    cloud_cover_series = [
        weather_samples[slot_index].cloud_cover_frac for slot_index in range(slot_count)
    ]
    pv_power_series_w, solar_source_series = _resolve_solar_series(
        slot_grid_utc,
        cloud_cover_series,
        cache.solar_wh_by_ts,
        cache.solar_period_s,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        pv_peak_kwp=pv_peak_kwp,
        pv_tilt_deg=pv_tilt_deg,
        pv_azimuth_deg=pv_azimuth_deg,
    )
    is_degraded = effective_resolution == "hour_expanded" or any(
        weather_samples[slot_index].rh_source != "forecast"
        or solar_source_series[slot_index] != "forecast_solar"
        for slot_index in range(slot_count)
    )
    forecast_slots = tuple(
        layer2_contracts.ForecastSlot(
            ts_utc=slot_ts_utc,
            p_kaal_eur_kwh=normalized_epex_prices[slot_ts_utc],
            t_out_c=outdoor_temp_series_c[slot_index],
            v_wind_ms=weather_samples[slot_index].v_wind_ms,
            rh_out_pct=weather_samples[slot_index].rh_pct,
            rh_source=weather_samples[slot_index].rh_source,
            p_pv_forecast_w=pv_power_series_w[slot_index],
            solar_source=solar_source_series[slot_index],
            cloud_cover_frac=weather_samples[slot_index].cloud_cover_frac,
        )
        for slot_index, slot_ts_utc in enumerate(slot_grid_utc)
    )
    if slot_count < HORIZON_NOMINAL_MIN_SLOTS:
        forecast_quality = layer2_contracts.ForecastQuality.SHORT_HORIZON
    elif is_degraded:
        forecast_quality = layer2_contracts.ForecastQuality.DEGRADED_SOLAR_OR_RH
    else:
        forecast_quality = layer2_contracts.ForecastQuality.FULL

    return layer2_contracts.HorizonForecast(
        t0_utc=horizon_start_utc,
        slots=forecast_slots,
        quality=forecast_quality,
        fallback_basis_required=False,
        epex_resolution=effective_resolution,
        covers_tomorrow=covers_tomorrow,
        synthesized_basis=False,
    )


def project_screen_position(
    elapsed_s: float,
    initial_pos: float,
    t_out_c: float,
    *,
    hold_s: float = SCREEN_HOLD_S,
    ramp_s: float = SCREEN_RAMP_S,
    heating_season_temp_c: float = SCREEN_OPEN_SEASON_TEMP_C,
) -> float:
    """Projects exterior screen opening `[0..100]` using time-based decay."""
    parsed_initial_pos = time_utils.parse_finite_float(initial_pos)
    if parsed_initial_pos is None:
        initial_opening_pct = 100.0
    else:
        initial_opening_pct = max(0.0, min(100.0, parsed_initial_pos))

    parsed_outdoor_temp = time_utils.parse_finite_float(t_out_c)
    outdoor_temp_c = 10.0 if parsed_outdoor_temp is None else parsed_outdoor_temp

    if elapsed_s <= hold_s or outdoor_temp_c >= heating_season_temp_c:
        return initial_opening_pct
    ramp_fraction = min(
        1.0,
        max(0.0, (elapsed_s - hold_s) / max(1.0, float(ramp_s))),
    )
    return initial_opening_pct + ramp_fraction * (100.0 - initial_opening_pct)


def project_horizon_exogenous(
    horizon: layer2_contracts.HorizonForecast,
    twin: contracts.ThermalTwinProtocol,
    *,
    current_screen_small_pos: float = 100.0,
    current_screen_large_pos: float = 100.0,
    live_room_temps_c: Mapping[str, float | None] | None = None,
    q_int_kt_now_w: float = 0.0,
    planned_q_fh_1e_w: Sequence[float] | None = None,
) -> tuple[
    tuple[contracts.ExogenousStepInput, ...],
    tuple[contracts.ExogenousStepInput, ...],
]:
    """Projects typed `HorizonForecast` slots into `(exog_wk, exog_kt)`."""
    if not horizon.slots:
        return (), ()

    lat_deg = _finite_or(twin.latitude_deg, priors.LATITUDE_DEG)
    lon_deg = _finite_or(twin.longitude_deg, priors.LONGITUDE_DEG)
    pv_peak_kwp = _finite_or(twin.pv_peak_kwp, priors.PV_PEAK_KWP)
    pv_tilt_deg = _finite_or(twin.pv_tilt_deg, priors.PV_TILT_DEG)
    pv_azimuth_deg = _finite_or(twin.pv_azimuth_deg, priors.PV_AZIMUTH_DEG)
    wk_upper_boundary_c, kt_lower_boundary_c = (
        solar_weather.compute_interfloor_boundaries(
            room_temps_c=live_room_temps_c or {},
            last_valid_cache=twin.get_interfloor_cache(),
            ts_utc=horizon.t0_utc,
            mutate_cache=False,
        )
    )
    parsed_kt_gain_w = time_utils.parse_finite_float(q_int_kt_now_w)
    if parsed_kt_gain_w is not None and parsed_kt_gain_w > 0.0:
        initial_kt_internal_gain_w = parsed_kt_gain_w
    else:
        initial_kt_internal_gain_w = 0.0

    exog_wk: list[contracts.ExogenousStepInput] = []
    exog_kt: list[contracts.ExogenousStepInput] = []
    for slot_index, forecast_slot in enumerate(horizon.slots):
        elapsed_s = float(forecast_slot.ts_utc - horizon.t0_utc)
        screen_small = project_screen_position(
            elapsed_s,
            current_screen_small_pos,
            forecast_slot.t_out_c,
        )
        screen_large = project_screen_position(
            elapsed_s,
            current_screen_large_pos,
            forecast_slot.t_out_c,
        )
        wk_irradiance_wm2, kt_irradiance_wm2, _, _ = (
            solar_weather.project_solar_irradiance(
                ts_utc=forecast_slot.ts_utc + HALF_SLOT_S,
                p_pv_w=forecast_slot.p_pv_forecast_w,
                p_pv_forecast_w=forecast_slot.p_pv_forecast_w,
                epex_eur_kwh=0.20,
                screen_small_pos=screen_small,
                screen_large_pos=screen_large,
                pv_stale=False,
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                pv_peak_kwp=pv_peak_kwp,
                pv_tilt_deg=pv_tilt_deg,
                pv_azimuth_deg=pv_azimuth_deg,
            )
        )
        planned_1e_heat_w = 0.0
        if planned_q_fh_1e_w is not None and slot_index < len(planned_q_fh_1e_w):
            parsed_1e_heat_w = time_utils.parse_finite_float(
                planned_q_fh_1e_w[slot_index]
            )
            if parsed_1e_heat_w is not None:
                planned_1e_heat_w = max(0.0, parsed_1e_heat_w)

        if initial_kt_internal_gain_w > 0.0:
            kt_internal_gain_w = initial_kt_internal_gain_w * math.exp(
                -(elapsed_s + HALF_SLOT_S) / Q_INT_KT_FORECAST_TAU_S
            )
        else:
            kt_internal_gain_w = 0.0

        exog_wk.append(
            contracts.ExogenousStepInput(
                t_out_c=forecast_slot.t_out_c,
                v_wind_ms=forecast_slot.v_wind_ms,
                i_sol_wm2=max(0.0, wk_irradiance_wm2),
                t_down_c=priors.T_GROUND_MEAN_C,
                q_int_known_w=(
                    priors.BASELOAD_WK_W + priors.BETA_DOWN_1E_LEAK * planned_1e_heat_w
                ),
                t_up_c=wk_upper_boundary_c,
            )
        )
        exog_kt.append(
            contracts.ExogenousStepInput(
                t_out_c=forecast_slot.t_out_c,
                v_wind_ms=forecast_slot.v_wind_ms,
                i_sol_wm2=max(0.0, kt_irradiance_wm2),
                t_down_c=kt_lower_boundary_c,
                q_int_known_w=kt_internal_gain_w,
                t_up_c=0.0,
            )
        )
    return tuple(exog_wk), tuple(exog_kt)


__all__ = [
    "CACHE_PRUNE_GRACE_S",
    "CLOUD_CONDITION_MAP",
    "DEFAULT_CLOUD_COVER_FRAC",
    "DEFAULT_RH_PCT",
    "DEFAULT_WIND_MS",
    "DT_PLAN_S",
    "EPEX_NORMAL_REFRESH_S",
    "EPEX_RETRY_LOCAL_TIMES",
    "HALF_SLOT_S",
    "HORIZON_MAX_SLOTS",
    "HORIZON_MIN_SLOTS",
    "HORIZON_NOMINAL_MIN_SLOTS",
    "Q_INT_KT_FORECAST_TAU_S",
    "RH_CONDITION_MAP",
    "SCREEN_HOLD_S",
    "SCREEN_OPEN_SEASON_TEMP_C",
    "SCREEN_RAMP_S",
    "START_ANCHOR_DECAY_SLOTS",
    "START_ANCHOR_MAX_DELTA_C",
    "SYNTHESIZED_BASIS_PRICE_EUR_KWH",
    "SYNTHESIZED_BASIS_SLOTS",
    "SYNTHESIZED_BASIS_TEMP_C",
    "WEATHER_HEAD_ZOH_MAX_S",
    "WEATHER_MAX_CACHE_AGE_S",
    "WEATHER_TAIL_ZOH_MAX_S",
    "align_to_quarter_utc",
    "build_horizon_forecast",
    "build_quarter_grid_utc",
    "convert_wind_speed_to_ms",
    "easter_sunday",
    "epex_covers_tomorrow",
    "expand_hourly_prices_to_quarters",
    "is_nl_workday",
    "kasten_czeplak_pv_fallback_w",
    "merge_forecast_cache",
    "nl_public_holidays",
    "normalize_epex_prices",
    "parse_weather_anchor",
    "project_horizon_exogenous",
    "project_screen_position",
    "resolve_cloud_cover_frac",
    "resolve_rh_from_weather",
    "resolve_workday_flag",
    "should_poll_epex",
]
