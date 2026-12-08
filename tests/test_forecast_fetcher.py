"""Unit tests for `ForecastFetcher` (polling, rate limits, gather, & CancelledError)."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from datetime import time as dt_time
from types import SimpleNamespace
from typing import Any

import pytest
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError

from custom_components.betonbatterij import house_config
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain import time_utils
from custom_components.betonbatterij.domain.planner import forecast_bridge
from custom_components.betonbatterij.ha_bridge import forecast_fetcher
from tests.conftest import FakeHass


@pytest.mark.anyio
async def test_forecast_fetcher_solar_ratelimit_modal_period_and_typed_parsers() -> (
    None
):
    """Verify unconditional 3600 s solar backoff, modal period & typed parsers."""
    now_utc = 1_770_012_000  # Quarter-aligned UTC
    hass = FakeHass()
    hass.config_entries.add(
        "forecast_solar", SimpleNamespace(entry_id="fs_entry", state="loaded")
    )
    hass.config_entries.add(
        "energyzero", SimpleNamespace(entry_id="ez_entry", state="loaded")
    )
    hass.states.set(
        house_config.HOUSE_ENTITIES.weather_entity,
        "cloudy",
        {"wind_speed_unit": "km/h"},
    )

    # Forecast.Solar fails on attempt 1 -> STILL rate-limited 3600 s
    solar_attempts = 0

    def _solar_handler(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal solar_attempts
        solar_attempts += 1
        if solar_attempts == 1:
            raise RuntimeError("HTTP 429 Too Many Requests")
        return {
            "fs_entry": {
                "watts": {
                    str(now_utc): 1000.0,
                    str(now_utc + 1800): 2000.0,
                    str(now_utc + 3600): 3000.0,
                    str(now_utc + 5400): 2000.0,
                    str(now_utc + 9000): 1000.0,
                }
            }
        }

    hass.services.register("forecast_solar", "get_forecast", _solar_handler)

    # Weather (km/h -> m/s and per-row m/s override)
    hass.services.register(
        "weather",
        "get_forecasts",
        lambda _p: {
            house_config.HOUSE_ENTITIES.weather_entity: {
                "forecast": [
                    {
                        "datetime": datetime.fromtimestamp(now_utc, tz=UTC).isoformat(),
                        "temperature": 7.5,
                        "wind_speed": 18.0,  # 18 km/h = 5.0 m/s
                        "humidity": 82.0,
                        "cloud_coverage": 60.0,
                        "condition": "cloudy",
                    },
                    {
                        "datetime": datetime.fromtimestamp(
                            now_utc + 3600, tz=UTC
                        ).isoformat(),
                        "temperature": 8.0,
                        "wind_speed": 4.0,
                        "wind_speed_unit": "m/s",
                        "condition": "sunny",
                    },
                ]
            }
        },
    )

    # Schedule with both datetime.time and HH:MM:SS string
    hass.services.register(
        "schedule",
        "get_schedule",
        lambda _p: {
            "schedule.woonkamer": {
                "monday": [{"from": dt_time(7, 0, 0), "to": dt_time(22, 0, 0)}],
                "tuesday": [{"from": "08:30:00", "to": "21:00:00"}],
            }
        },
    )

    # EnergyZero: quarter fails -> falls back to hourly (`incl_vat=False`)
    ez_calls: list[dict[str, Any]] = []

    def _ez_handler(payload: dict[str, Any]) -> dict[str, Any]:
        ez_calls.append(dict(payload))
        if payload.get("interval") == "quarter":
            raise RuntimeError("quarter unsupported")
        return {"prices": {str(now_utc + h * 3600): 0.15 + 0.01 * h for h in range(6)}}

    hass.services.register("energyzero", "get_energy_prices", _ez_handler)

    mono = [1000.0]
    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        monotonic=lambda: mono[0],
    )

    # Attempt 1 fails with empty cache -> returns None, records mono=1000
    assert await fetcher.async_fetch_solar(now_utc, cache=None) is None
    assert solar_attempts == 1

    # Attempt 2 at +60 s -> blocked by unconditional 3600 s rate limit
    mono[0] = 1060.0
    assert await fetcher.async_fetch_solar(now_utc + 60, cache=None) is None
    assert solar_attempts == 1

    # Attempt 3 at +3600 s -> allowed, detects modal period_s=1800 & scales W->Wh
    mono[0] = 4600.0
    solar_res = await fetcher.async_fetch_solar(now_utc + 3600, cache=None)
    assert solar_attempts == 2
    assert solar_res is not None
    solar_wh, period_s = solar_res
    assert period_s == 1800
    assert solar_wh[now_utc + 1800] == pytest.approx(1000.0)  # 2000 W * 0.5 h

    assert forecast_fetcher._detect_solar_period_s([0, 900, 1800, 2700, 4500]) == 900
    assert forecast_fetcher._detect_solar_period_s([0, 3600, 7200]) == 3600

    # WeatherAnchor parsing
    anchors = await fetcher.async_fetch_weather(now_utc, force=True)
    assert anchors is not None
    assert len(anchors) == 2
    assert isinstance(anchors[0], cc.WeatherAnchor)
    assert anchors[0].v_wind_ms == pytest.approx(5.0)
    assert anchors[0].rh_source == "forecast"
    assert anchors[1].v_wind_ms == pytest.approx(4.0)

    # WeeklySchedule parsing
    scheds = await fetcher.async_fetch_schedules(["schedule.woonkamer"], force=True)
    assert scheds is not None
    wk_sched = scheds["schedule.woonkamer"]
    assert isinstance(wk_sched, cc.WeeklySchedule)
    assert wk_sched.is_active_at(0, 7 * 60) is True
    assert wk_sched.is_active_at(1, 8 * 60 + 30) is True
    assert wk_sched.is_active_at(1, 7 * 60) is False

    # EnergyZero market prices with quarter->hour fallback
    epex_res = await fetcher.async_fetch_epex(now_utc, force=True)
    assert epex_res is not None
    prices, res_kind = epex_res
    assert res_kind == "hour_expanded"
    assert len(prices) == 24
    assert all(c["incl_vat"] is False and c["price_type"] == "market" for c in ez_calls)


@pytest.mark.anyio
async def test_forecast_fetcher_parallel_gather_and_error_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `async_refresh_cache` runs 4 sources concurrently & isolates errors."""
    now_utc = 1_770_012_000
    hass = FakeHass()
    hass.config_entries.add(
        "energyzero", SimpleNamespace(entry_id="ez_p", state="loaded")
    )
    hass.config_entries.add(
        "forecast_solar", SimpleNamespace(entry_id="fs_p", state="loaded")
    )
    hass.states.set(
        house_config.HOUSE_ENTITIES.weather_entity,
        "cloudy",
        {"wind_speed_unit": "m/s"},
    )

    # 4-way concurrency barrier: deadlocks unless asyncio.gather runs all 4.
    all_entered = asyncio.Event()
    started: set[str] = set()
    in_flight = 0
    max_in_flight = 0

    async def _enter_barrier(source: str) -> None:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        started.add(source)
        if len(started) == 4:
            all_entered.set()
        else:
            await asyncio.wait_for(all_entered.wait(), timeout=2.0)

    async def _ez_async(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal in_flight
        await _enter_barrier("energyzero")
        try:
            return {
                "prices": {str(now_utc + i * 900): 0.15 + 0.01 * i for i in range(8)}
            }
        finally:
            in_flight -= 1

    async def _weather_fail(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal in_flight
        await _enter_barrier("weather")
        try:
            raise RuntimeError("weather API 503")
        finally:
            in_flight -= 1

    async def _solar_async(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal in_flight
        await _enter_barrier("forecast_solar")
        try:
            return {
                "fs_p": {"wh_period": {str(now_utc): 100.0, str(now_utc + 3600): 250.0}}
            }
        finally:
            in_flight -= 1

    async def _sched_async(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal in_flight
        await _enter_barrier("schedule")
        try:
            return {
                "schedule.woonkamer": {
                    "monday": [{"from": "07:00:00", "to": "22:00:00"}]
                }
            }
        finally:
            in_flight -= 1

    hass.services.register("energyzero", "get_energy_prices", _ez_async)
    hass.services.register("weather", "get_forecasts", _weather_fail)
    hass.services.register("forecast_solar", "get_forecast", _solar_async)
    hass.services.register("schedule", "get_schedule", _sched_async)

    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        monotonic=lambda: 1000.0,
    )
    merged = await fetcher.async_refresh_cache(
        None,
        now_utc=now_utc,
        schedule_entity_ids=("schedule.woonkamer",),
        force_epex=True,
        force_weather=True,
        force_solar=True,
        force_schedules=True,
        now_mono=1000.0,
    )
    assert started == {"energyzero", "weather", "forecast_solar", "schedule"}
    assert max_in_flight == 4
    assert merged.epex_fetched_utc == now_utc
    assert len(merged.epex_prices_eur_kwh) == 8
    assert merged.weather_fetched_utc is None
    assert merged.weather_anchors == ()
    assert merged.solar_fetched_utc == now_utc
    assert len(merged.solar_wh_by_ts) == 2
    assert "schedule.woonkamer" in merged.schedules_by_entity

    # Unexpected exception escaping one gather coroutine is isolated cleanly.
    hass.services.register(
        "weather",
        "get_forecasts",
        lambda _p: {
            house_config.HOUSE_ENTITIES.weather_entity: {
                "forecast": [
                    {
                        "datetime": datetime.fromtimestamp(now_utc, tz=UTC).isoformat(),
                        "temperature": 7.0,
                        "wind_speed": 3.0,
                        "humidity": 80.0,
                        "condition": "cloudy",
                    }
                ]
            }
        },
    )

    async def _boom_solar(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("unexpected solar parser crash")

    monkeypatch.setattr(fetcher, "async_fetch_solar", _boom_solar)
    merged2 = await fetcher.async_refresh_cache(
        merged,
        now_utc=now_utc + 900,
        schedule_entity_ids=("schedule.woonkamer",),
        force_epex=False,
        force_weather=True,
        force_solar=True,
        force_schedules=False,
        now_mono=5000.0,
    )
    assert merged2.weather_fetched_utc == now_utc + 900
    assert len(merged2.weather_anchors) == 1
    assert len(merged2.epex_prices_eur_kwh) == 8
    assert "schedule.woonkamer" in merged2.schedules_by_entity


@pytest.mark.anyio
async def test_forecast_fetcher_epex_end_cap_today_fallback_and_entry_state() -> None:
    """Verify EPEX end-date cap (<= tomorrow 23:59:59), today fallback & entry state."""
    hass = FakeHass()
    # "loaded" in "not_loaded" must NOT select NOT_LOADED entry!
    hass.config_entries.add(
        "energyzero", SimpleNamespace(entry_id="ez_not_loaded", state="not_loaded")
    )
    hass.config_entries.add(
        "energyzero", SimpleNamespace(entry_id="ez_loaded", state="loaded")
    )
    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        monotonic=lambda: 1000.0,
    )
    assert fetcher._discover_config_entry_id("energyzero", None) == "ez_loaded"

    # DST-safe local day end checks (spring 23h & autumn 25h).
    spring_end = forecast_fetcher._local_day_end_utc(
        datetime(2026, 3, 29, tzinfo=UTC).date(), "Europe/Amsterdam"
    )
    assert (
        time_utils.utc_to_local_dt(spring_end, "Europe/Amsterdam").isoformat()
        == "2026-03-29T23:59:59+02:00"
    )
    autumn_end = forecast_fetcher._local_day_end_utc(
        datetime(2026, 10, 25, tzinfo=UTC).date(), "Europe/Amsterdam"
    )
    assert (
        time_utils.utc_to_local_dt(autumn_end, "Europe/Amsterdam").isoformat()
        == "2026-10-25T23:59:59+01:00"
    )

    # 1. Late evening: end capped at tomorrow 23:59:59.
    t_eve = time_utils.local_wall_to_utc(2026, 12, 2, 23, 15, "Europe/Amsterdam")
    eve_calls: list[dict[str, Any]] = []

    def _ez_evening(payload: dict[str, Any]) -> dict[str, Any]:
        eve_calls.append(dict(payload))
        assert payload["config_entry"] == "ez_loaded"
        assert payload["end"] == "2026-12-03T23:59:59+01:00"
        return {"prices": {str(t_eve + i * 900): 0.08 + 0.001 * i for i in range(99)}}

    hass.services.register("energyzero", "get_energy_prices", _ez_evening)
    eve_res = await fetcher.async_fetch_epex(t_eve, force=True)
    assert eve_res is not None
    eve_prices, eve_kind = eve_res
    assert eve_kind == "quarter"
    assert len(eve_calls) == 1
    assert forecast_bridge.epex_covers_tomorrow(
        eve_prices, t_eve, tz_name="Europe/Amsterdam"
    )

    # 2. Morning before tomorrow published: retries today and keeps native quarter.
    t_morn = time_utils.local_wall_to_utc(2026, 12, 3, 6, 30, "Europe/Amsterdam")
    morn_calls: list[dict[str, Any]] = []

    def _ez_morning(payload: dict[str, Any]) -> dict[str, Any]:
        morn_calls.append(dict(payload))
        if payload["end"].startswith("2026-12-04"):
            raise ServiceValidationError("No price data available for 2026-12-04")
        assert payload["end"] == "2026-12-03T23:59:59+01:00"
        return {"prices": {str(t_morn + i * 900): 0.12 + 0.002 * i for i in range(70)}}

    hass.services.register("energyzero", "get_energy_prices", _ez_morning)
    morn_res = await fetcher.async_fetch_epex(t_morn, force=True)
    assert morn_res is not None
    morn_prices, morn_kind = morn_res
    assert morn_kind == "quarter"
    assert len(morn_prices) == 70
    assert [c["interval"] for c in morn_calls] == ["quarter", "quarter"]
    assert [c["end"] for c in morn_calls] == [
        "2026-12-04T23:59:59+01:00",
        "2026-12-03T23:59:59+01:00",
    ]

    # 3. Quarter unsupported + tomorrow unpublished -> hourly falls back to today.
    t_morn_hour = (t_morn // 3600) * 3600
    hr_calls: list[dict[str, Any]] = []

    def _ez_hourly_today(payload: dict[str, Any]) -> dict[str, Any]:
        hr_calls.append(dict(payload))
        if payload["interval"] == "quarter":
            raise RuntimeError("quarter unsupported")
        if payload["end"].startswith("2026-12-04"):
            raise HomeAssistantError("No price data available for 2026-12-04")
        return {
            "prices": {str(t_morn_hour + h * 3600): 0.14 + 0.01 * h for h in range(12)}
        }

    hass.services.register("energyzero", "get_energy_prices", _ez_hourly_today)
    hr_res = await fetcher.async_fetch_epex(t_morn, force=True)
    assert hr_res is not None
    hr_prices, hr_kind = hr_res
    assert hr_kind == "hour_expanded"
    assert len(hr_prices) == 48
    assert [c["interval"] for c in hr_calls] == ["quarter", "hour", "hour"]

    # 4. Unrecoverable "not loaded" error aborts immediately and sets backoff.
    nl_calls: list[dict[str, Any]] = []

    def _ez_not_loaded(payload: dict[str, Any]) -> dict[str, Any]:
        nl_calls.append(dict(payload))
        raise ServiceValidationError(
            "Config entry EnergyZero for integration energyzero is not loaded"
        )

    hass.services.register("energyzero", "get_energy_prices", _ez_not_loaded)
    assert await fetcher.async_fetch_epex(t_morn, force=True) is None
    assert len(nl_calls) == 1
    assert fetcher._epex_fail_count == 1
    assert fetcher._epex_next_retry_utc == t_morn + 30


@pytest.mark.anyio
@pytest.mark.concurrency
async def test_forecast_solar_cancelled_error_does_not_lock_out_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CancelledError during Forecast.Solar fetch must not set poll cooldown."""
    hass = FakeHass()
    entities = house_config.HouseEntityConfig(
        forecast_solar_config_entry_id="solar_entry_1"
    )
    fetcher = forecast_fetcher.ForecastFetcher(hass, entities=entities)

    async def _raise_cancelled(*_args: Any, **_kwargs: Any) -> Any:
        raise asyncio.CancelledError

    monkeypatch.setattr(fetcher, "_async_call_service", _raise_cancelled)
    with pytest.raises(asyncio.CancelledError):
        await fetcher.async_fetch_solar(1_770_026_400, now_mono=500.0)
    assert fetcher._last_solar_poll_mono is None


@pytest.mark.anyio
async def test_forecast_fetcher_epex_timeout_logging_and_midnight_skip(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Empty `TimeoutError` logs type name and 00:00 poll skips when covered."""
    hass = FakeHass()
    hass.config_entries.add(
        "energyzero",
        SimpleNamespace(entry_id="ez_loaded", state="loaded"),
    )
    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        monotonic=lambda: 1000.0,
    )
    calls: list[dict[str, Any]] = []

    def _ez_timeout(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(dict(payload))
        raise TimeoutError()

    hass.services.register("energyzero", "get_energy_prices", _ez_timeout)

    # 1. Midnight with yesterday's cache covering all of today -> no poll.
    t_fetched = time_utils.local_wall_to_utc(2026, 12, 5, 14, 5, "Europe/Amsterdam")
    t_midnight = time_utils.local_wall_to_utc(2026, 12, 6, 0, 0, "Europe/Amsterdam")
    today_23 = time_utils.local_wall_to_utc(2026, 12, 6, 23, 0, "Europe/Amsterdam")
    cache_today_ok = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh={today_23: 0.20},
        epex_fetched_utc=t_fetched,
    )
    assert await fetcher.async_fetch_epex(t_midnight, cache=cache_today_ok) is None
    assert len(calls) == 0

    # 2. Forced bare `TimeoutError()` logs class name, not empty string.
    with caplog.at_level(
        logging.WARNING,
        logger="custom_components.betonbatterij.ha_bridge.forecast_fetcher",
    ):
        assert await fetcher.async_fetch_epex(t_midnight, force=True) is None
    assert len(calls) == 1
    assert any(
        "EnergyZero fetch failed: TimeoutError" in rec.getMessage()
        for rec in caplog.records
    )
