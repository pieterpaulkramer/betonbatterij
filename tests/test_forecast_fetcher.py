"""Unit tests for `ForecastFetcher` (polling, rate limits, gather, & CancelledError)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from datetime import time as dt_time
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote, quote_plus

import pytest
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError

from custom_components.betonbatterij import house_config
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain import time_utils
from custom_components.betonbatterij.domain.forecast import prices as forecast_prices
from custom_components.betonbatterij.runtime import forecast_fetcher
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
    assert forecast_prices.epex_covers_tomorrow(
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
        logger="custom_components.betonbatterij.runtime.forecast_fetcher",
    ):
        assert await fetcher.async_fetch_epex(t_midnight, force=True) is None
    assert len(calls) == 1
    assert any(
        "EnergyZero fetch failed: TimeoutError" in rec.getMessage()
        for rec in caplog.records
    )


class _FakeHttpResponse:
    """Minimal aiohttp-like HTTP response supporting `resp.json(content_type=None)`."""

    def __init__(
        self,
        status: int,
        headers: Mapping[str, str] | None = None,
        payload: Any = None,
        *,
        json_error: BaseException | None = None,
        json_delay_s: float = 0.0,
    ) -> None:
        self.status = status
        self.headers = dict(headers or {})
        self._payload = payload
        self._json_error = json_error
        self._json_delay_s = json_delay_s

    async def json(self, *, content_type: str | None = None) -> Any:
        _ = content_type
        if self._json_delay_s > 0.0:
            await asyncio.sleep(self._json_delay_s)
        if self._json_error is not None:
            raise self._json_error
        return self._payload


class _FakeGetContextManager:
    """Async context manager returned by `_FakeAiohttpSession.get()`."""

    def __init__(
        self,
        handler: Callable[
            [str, dict[str, str]],
            Awaitable[_FakeHttpResponse] | _FakeHttpResponse,
        ],
        url: str,
        params: dict[str, str],
    ) -> None:
        self._handler = handler
        self._url = url
        self._params = params

    async def __aenter__(self) -> _FakeHttpResponse:
        result = self._handler(self._url, self._params)
        if asyncio.iscoroutine(result) or isinstance(result, Awaitable):
            return await result
        return result

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)


class _FakeAiohttpSession:
    """Lightweight aiohttp `ClientSession` double for `FakeHass._aiohttp_session`."""

    def __init__(
        self,
        handler: Callable[
            [str, dict[str, str]],
            Awaitable[_FakeHttpResponse] | _FakeHttpResponse,
        ],
    ) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, str]]] = []

    def get(
        self, url: str, *, params: Mapping[str, str] | None = None
    ) -> _FakeGetContextManager:
        params_copy = dict(params or {})
        self.calls.append((url, params_copy))
        return _FakeGetContextManager(self._handler, url, params_copy)


def _attach_fake_session(
    hass: FakeHass,
    handler: Callable[
        [str, dict[str, str]],
        Awaitable[_FakeHttpResponse] | _FakeHttpResponse,
    ],
) -> _FakeAiohttpSession:
    """Attach a `_FakeAiohttpSession` to `hass._aiohttp_session` and return it."""
    session = _FakeAiohttpSession(handler)
    hass_obj: Any = hass
    hass_obj._aiohttp_session = session
    return session


@pytest.mark.anyio
async def test_jeroen_fetcher_disabled_when_api_key_missing_or_blank() -> None:
    """No HTTP calls are made when `jeroen_api_key` is None or whitespace-only."""
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 10, 0, "Europe/Amsterdam")
    http_calls: list[tuple[str, dict[str, str]]] = []

    def _handler(url: str, params: dict[str, str]) -> _FakeHttpResponse:
        http_calls.append((url, dict(params)))
        return _FakeHttpResponse(200, {}, [])

    for blank_key in (None, "", "   "):
        hass = FakeHass()
        _attach_fake_session(hass, _handler)
        fetcher = forecast_fetcher.ForecastFetcher(
            hass,
            house_config.HOUSE_ENTITIES,
            tz_name="Europe/Amsterdam",
            jeroen_api_key=blank_key,
        )
        assert fetcher.has_jeroen_api_key is False
        assert (
            await fetcher.async_fetch_jeroen_price_forecast(now_utc, force=True) is None
        )
        merged = await fetcher.async_refresh_cache(
            None,
            now_utc=now_utc,
            force_price_forecast=True,
        )
        assert merged.price_forecast_eur_kwh == {}
        assert merged.price_forecast_fetched_utc is None
        assert merged.price_forecast_rate_limit_reset_utc is None
    assert http_calls == []


@pytest.mark.anyio
async def test_jeroen_fetcher_200_ok_concurrent_gather_and_key_clear() -> None:
    """200 OK parses Dutch decimals concurrently; clearing key wipes cache."""
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 10, 0, "Europe/Amsterdam")
    hass = FakeHass()
    hass.config_entries.add(
        "energyzero", SimpleNamespace(entry_id="ez_j", state="loaded")
    )
    hass.config_entries.add(
        "forecast_solar", SimpleNamespace(entry_id="fs_j", state="loaded")
    )
    hass.states.set(
        house_config.HOUSE_ENTITIES.weather_entity,
        "cloudy",
        {"wind_speed_unit": "m/s"},
    )

    # 4-way concurrency barrier: EPEX, Weather, Solar & Jeroen run in parallel.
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
            return {"prices": {str(now_utc + i * 900): 0.22 for i in range(8)}}
        finally:
            in_flight -= 1

    async def _weather_async(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal in_flight
        await _enter_barrier("weather")
        try:
            return {
                house_config.HOUSE_ENTITIES.weather_entity: {
                    "forecast": [
                        {
                            "datetime": datetime.fromtimestamp(
                                now_utc + h * 3600, tz=UTC
                            ).isoformat(),
                            "temperature": 5.0,
                            "wind_speed": 3.0,
                            "humidity": 80.0,
                            "condition": "cloudy",
                        }
                        for h in range(6)
                    ]
                }
            }
        finally:
            in_flight -= 1

    async def _solar_async(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal in_flight
        await _enter_barrier("forecast_solar")
        try:
            return {
                "fs_j": {"wh_period": {str(now_utc): 50.0, str(now_utc + 3600): 120.0}}
            }
        finally:
            in_flight -= 1

    async def _jeroen_handler(_url: str, _params: dict[str, str]) -> _FakeHttpResponse:
        nonlocal in_flight
        await _enter_barrier("jeroen")
        try:
            rows = [
                {
                    "datum_utc": datetime.fromtimestamp(
                        now_utc + i * 900, tz=UTC
                    ).strftime("%Y-%m-%d %H:%M:%S"),
                    "prijs_excl_belastingen": "-0,012500" if i == 4 else "0,073320",
                }
                for i in range(8)
            ]
            return _FakeHttpResponse(200, {"Content-Type": "application/json"}, rows)
        finally:
            in_flight -= 1

    session = _attach_fake_session(hass, _jeroen_handler)
    hass.services.register("energyzero", "get_energy_prices", _ez_async)
    hass.services.register("weather", "get_forecasts", _weather_async)
    hass.services.register("forecast_solar", "get_forecast", _solar_async)

    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        monotonic=lambda: 1000.0,
        jeroen_api_key="test-jeroen-key-123",
    )
    assert fetcher.has_jeroen_api_key is True

    merged = await fetcher.async_refresh_cache(
        None,
        now_utc=now_utc,
        force_epex=True,
        force_price_forecast=True,
        force_weather=True,
        force_solar=True,
        now_mono=1000.0,
    )
    assert started == {"energyzero", "weather", "forecast_solar", "jeroen"}
    assert max_in_flight == 4
    assert len(session.calls) == 1
    assert session.calls[0][0] == forecast_fetcher.JEROEN_PRICE_FORECAST_URL
    assert session.calls[0][1] == {
        "period": "voorspelling",
        "type": "json",
        "key": "test-jeroen-key-123",
    }
    assert merged.price_forecast_fetched_utc == now_utc
    assert merged.price_forecast_rate_limit_reset_utc is None
    assert len(merged.price_forecast_eur_kwh) == 8
    assert merged.price_forecast_eur_kwh[now_utc] == pytest.approx(0.07332)
    assert merged.price_forecast_eur_kwh[now_utc + 4 * 900] == pytest.approx(-0.0125)
    assert len(merged.epex_prices_eur_kwh) == 8
    assert len(merged.weather_anchors) == 6
    assert len(merged.solar_wh_by_ts) == 2

    # Clearing API key + refresh wipes price_forecast_* while keeping other cache.
    assert fetcher.set_jeroen_api_key(None) is True
    assert fetcher.has_jeroen_api_key is False
    cleared = await fetcher.async_refresh_cache(
        merged,
        now_utc=now_utc + 900,
        fetch_epex=False,
        now_mono=1900.0,
    )
    assert cleared.price_forecast_eur_kwh == {}
    assert cleared.price_forecast_fetched_utc is None
    assert cleared.price_forecast_rate_limit_reset_utc is None
    assert len(cleared.epex_prices_eur_kwh) == 8
    assert len(cleared.weather_anchors) == 6
    assert len(cleared.solar_wh_by_ts) == 2
    assert len(session.calls) == 1


@pytest.mark.anyio
async def test_jeroen_fetcher_403_lockout_key_reset_and_secret_redaction(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """HTTP 403 (incl. non-JSON body) locks out until key changes without leaking."""
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 10, 0, "Europe/Amsterdam")
    bad_key = "test-jeroen-bad-key-123"
    good_key = "test-jeroen-good-key-456"
    seen_keys: list[str] = []

    def _handler(_url: str, params: dict[str, str]) -> _FakeHttpResponse:
        seen_keys.append(params["key"])
        if params["key"] == bad_key:
            return _FakeHttpResponse(
                403,
                {"Content-Type": "text/html"},
                json_error=ValueError("Expecting value: line 1 column 1 (char 0)"),
            )
        return _FakeHttpResponse(
            200,
            {},
            [
                {
                    "datum_utc": datetime.fromtimestamp(
                        now_utc + 7200, tz=UTC
                    ).strftime("%Y-%m-%d %H:%M:%S"),
                    "prijs_excl_belastingen": "0,081000",
                }
            ],
        )

    hass = FakeHass()
    _attach_fake_session(hass, _handler)
    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key=bad_key,
    )

    with caplog.at_level(
        logging.WARNING,
        logger="custom_components.betonbatterij.runtime.forecast_fetcher",
    ):
        assert (
            await fetcher.async_fetch_jeroen_price_forecast(now_utc, force=True) is None
        )
        # Subsequent polls (even forced) are skipped due to auth lockout.
        assert (
            await fetcher.async_fetch_jeroen_price_forecast(now_utc + 3600, force=True)
            is None
        )
    assert seen_keys == [bad_key]
    assert bad_key not in caplog.text
    assert "HTTP 403" in caplog.text

    # Re-applying identical key does not reset lockout.
    assert fetcher.set_jeroen_api_key(bad_key) is False
    assert (
        await fetcher.async_fetch_jeroen_price_forecast(now_utc + 7200, force=True)
        is None
    )
    assert seen_keys == [bad_key]

    # Updating to a new key resets auth lockout and succeeds.
    assert fetcher.set_jeroen_api_key(good_key) is True
    outcome = await fetcher.async_fetch_jeroen_price_forecast(
        now_utc + 7200, force=True
    )
    assert seen_keys == [bad_key, good_key]
    assert outcome is not None
    assert outcome.prices_eur_kwh == {now_utc + 7200: pytest.approx(0.081)}
    assert outcome.fetched_utc == now_utc + 7200


@pytest.mark.anyio
async def test_jeroen_fetcher_429_reset_persistence_and_cache_preservation() -> None:
    """HTTP 429 handles reset_utc, Retry-After & midnight fallback, keeping cache."""
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 13, 30, "Europe/Amsterdam")
    existing_prices = {now_utc + i * 900: 0.09 for i in range(16)}
    existing_cache = cc.ForecastCacheSnapshot(
        price_forecast_eur_kwh=existing_prices,
        price_forecast_fetched_utc=now_utc - 8 * 3600,
    )

    # 1. JSON `reset_utc` -> persisted in ForecastCacheSnapshot; blocks until reset.
    json_reset_utc = now_utc + 6 * 3600
    calls_1 = 0

    def _http_429_json(_url: str, _params: dict[str, str]) -> _FakeHttpResponse:
        nonlocal calls_1
        calls_1 += 1
        if calls_1 == 1:
            return _FakeHttpResponse(
                429,
                {"Retry-After": "120"},
                {
                    "reset_utc": datetime.fromtimestamp(
                        json_reset_utc, tz=UTC
                    ).strftime("%Y-%m-%d %H:%M:%S")
                },
            )
        return _FakeHttpResponse(
            200,
            {},
            [
                {
                    "datum_utc": datetime.fromtimestamp(
                        json_reset_utc, tz=UTC
                    ).strftime("%Y-%m-%d %H:%M:%S"),
                    "prijs_excl_belastingen": "0,055000",
                }
            ],
        )

    hass_1 = FakeHass()
    _attach_fake_session(hass_1, _http_429_json)
    fetcher_1 = forecast_fetcher.ForecastFetcher(
        hass_1,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key="test-jeroen-key-123",
    )
    merged_429 = await fetcher_1.async_refresh_cache(
        existing_cache,
        now_utc=now_utc,
        fetch_epex=True,
        force_price_forecast=True,
    )
    assert calls_1 == 1
    assert merged_429.price_forecast_rate_limit_reset_utc == json_reset_utc
    assert merged_429.price_forecast_eur_kwh == existing_prices
    assert (
        merged_429.price_forecast_fetched_utc
        == existing_cache.price_forecast_fetched_utc
    )

    # Before reset_utc: non-forced poll is skipped without HTTP calls.
    assert (
        await fetcher_1.async_fetch_jeroen_price_forecast(
            json_reset_utc - 1, cache=merged_429
        )
        is None
    )
    assert calls_1 == 1

    # At reset_utc (and stale enough to poll): poll resumes and succeeds!
    resumed = await fetcher_1.async_fetch_jeroen_price_forecast(
        json_reset_utc,
        cache=replace(merged_429, price_forecast_fetched_utc=None),
    )
    assert calls_1 == 2
    assert resumed is not None
    assert resumed.prices_eur_kwh == {json_reset_utc: pytest.approx(0.055)}
    assert resumed.rate_limit_reset_utc is None

    # 2. `Retry-After` header fallback when response body is non-JSON.
    hass_2 = FakeHass()
    _attach_fake_session(
        hass_2,
        lambda _url, _params: _FakeHttpResponse(
            429,
            {"Retry-After": "3600"},
            json_error=ValueError("rate limited plain text"),
        ),
    )
    fetcher_2 = forecast_fetcher.ForecastFetcher(
        hass_2,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key="test-jeroen-key-123",
    )
    out_retry = await fetcher_2.async_fetch_jeroen_price_forecast(now_utc, force=True)
    assert out_retry is not None
    assert out_retry.prices_eur_kwh is None
    assert out_retry.rate_limit_reset_utc == now_utc + 3600

    # 3. Next-local-midnight fallback when reset_utc and Retry-After are absent.
    hass_3 = FakeHass()
    _attach_fake_session(
        hass_3,
        lambda _url, _params: _FakeHttpResponse(429, {}, {"error": "quota exceeded"}),
    )
    fetcher_3 = forecast_fetcher.ForecastFetcher(
        hass_3,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key="test-jeroen-key-123",
    )
    out_mid = await fetcher_3.async_fetch_jeroen_price_forecast(now_utc, force=True)
    expected_next_midnight = time_utils.local_wall_to_utc(
        2026, 2, 11, 0, 0, "Europe/Amsterdam"
    )
    assert out_mid is not None
    assert out_mid.prices_eur_kwh is None
    assert out_mid.rate_limit_reset_utc == expected_next_midnight


@pytest.mark.anyio
async def test_jeroen_fetcher_transient_errors_backoff_and_secret_sanitization(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Timeout/non-JSON 500/exceptions apply (1800, 3600) backoff and redact key."""
    assert forecast_fetcher.JEROEN_RETRY_BACKOFF_S == (1800, 3600)
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 10, 0, "Europe/Amsterdam")
    secret_key = "test-jeroen-secret-key+456"
    existing_prices = {now_utc + i * 900: 0.11 for i in range(24)}
    existing_cache = cc.ForecastCacheSnapshot(
        price_forecast_eur_kwh=existing_prices,
        price_forecast_fetched_utc=now_utc - 20 * 3600,
    )

    attempt = 0

    def _flaky_handler(_url: str, _params: dict[str, str]) -> _FakeHttpResponse:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            raise RuntimeError(
                f"GET {forecast_fetcher.JEROEN_PRICE_FORECAST_URL}"
                f"?period=voorspelling&key={secret_key} failed (raw={secret_key})"
            )
        if attempt == 2:
            # Non-JSON HTTP 500 body is handled cleanly without crashing.
            return _FakeHttpResponse(
                500,
                {"Content-Type": "text/html"},
                json_error=ValueError("<html>500 Internal Server Error</html>"),
            )
        if attempt == 3:
            # Slow response exceeds `asyncio.timeout(self.service_timeout_s)`.
            return _FakeHttpResponse(200, {}, [], json_delay_s=0.5)
        return _FakeHttpResponse(
            200,
            {},
            [
                {
                    "datum_utc": datetime.fromtimestamp(
                        now_utc + 9000, tz=UTC
                    ).strftime("%Y-%m-%d %H:%M:%S"),
                    "prijs_excl_belastingen": "0,064000",
                }
            ],
        )

    hass = FakeHass()
    _attach_fake_session(hass, _flaky_handler)
    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key=secret_key,
    )
    fetcher.service_timeout_s = 0.05

    with caplog.at_level(
        logging.WARNING,
        logger="custom_components.betonbatterij.runtime.forecast_fetcher",
    ):
        # Attempt 1: exception containing secret key -> 1800 s backoff, cache kept.
        merged_1 = await fetcher.async_refresh_cache(
            existing_cache,
            now_utc=now_utc,
            fetch_epex=True,
        )
        assert attempt == 1
        assert merged_1.price_forecast_eur_kwh == existing_prices
        assert (
            merged_1.price_forecast_fetched_utc
            == existing_cache.price_forecast_fetched_utc
        )

        # Blocked before +1800 s.
        assert (
            await fetcher.async_fetch_jeroen_price_forecast(
                now_utc + 1799, cache=merged_1
            )
            is None
        )
        assert attempt == 1

        # Attempt 2 at +1800 s: non-JSON HTTP 500 -> 3600 s backoff.
        assert (
            await fetcher.async_fetch_jeroen_price_forecast(
                now_utc + 1800, cache=merged_1
            )
            is None
        )
        assert attempt == 2

        # Blocked before +1800 + 3600 = +5400 s.
        assert (
            await fetcher.async_fetch_jeroen_price_forecast(
                now_utc + 5399, cache=merged_1
            )
            is None
        )
        assert attempt == 2

        # Attempt 3 at +5400 s: real TimeoutError -> capped 3600 s backoff.
        assert (
            await fetcher.async_fetch_jeroen_price_forecast(
                now_utc + 5400, cache=merged_1
            )
            is None
        )
        assert attempt == 3

        # Attempt 4 at +9000 s: succeeds and resets backoff!
        outcome = await fetcher.async_fetch_jeroen_price_forecast(
            now_utc + 9000, cache=merged_1
        )
        assert attempt == 4
        assert outcome is not None
        assert outcome.prices_eur_kwh == {now_utc + 9000: pytest.approx(0.064)}

    assert secret_key not in caplog.text
    assert "test-jeroen-secret-key" not in caplog.text
    assert "[REDACTED]" in caplog.text
    assert "HTTP 500" in caplog.text
    assert "TimeoutError" in caplog.text


@pytest.mark.anyio
async def test_jeroen_fetcher_http_200_without_future_rows_triggers_backoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """HTTP 200 empty, malformed, or expired-only rows back off and keep cache."""
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 10, 0, "Europe/Amsterdam")
    t1 = now_utc
    t2 = t1 + 1800
    t3 = t2 + 3600
    t4 = t3 + 3600
    existing_prices = {t4 + 3600 + i * 900: 0.12 for i in range(16)}
    stale_fetched_utc = now_utc - 20 * 3600
    existing_cache = cc.ForecastCacheSnapshot(
        price_forecast_eur_kwh=existing_prices,
        price_forecast_fetched_utc=stale_fetched_utc,
    )

    t3_start = time_utils.align_to_quarter_utc(t3)
    t4_start = time_utils.align_to_quarter_utc(t4)
    payloads: list[Any] = [
        # (a) empty list
        [],
        # (b) only malformed/invalid rows
        [
            {"datum_utc": "not-a-date", "prijs_excl_belastingen": "0,10"},
            {"datum_utc": "2026-02-10 12:00:00", "prijs_excl_belastingen": "nan"},
            {"datum_utc": "2026-02-10 12:15:00"},
            "bad-row",
        ],
        # (c) only expired rows inside the 1h prune grace [start_utc - 3600, start_utc)
        [
            {
                "datum_utc": datetime.fromtimestamp(t3_start - 3600, tz=UTC).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "prijs_excl_belastingen": "0,09",
            },
            {
                "datum_utc": datetime.fromtimestamp(t3_start - 900, tz=UTC).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "prijs_excl_belastingen": "0,08",
            },
        ],
        # (d) only expired rows older than 1h (< start_utc - 3600)
        [
            {
                "datum_utc": datetime.fromtimestamp(t4_start - 7200, tz=UTC).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "prijs_excl_belastingen": "0,07",
            },
        ],
    ]
    attempt = 0

    def _handler(_url: str, _params: dict[str, str]) -> _FakeHttpResponse:
        nonlocal attempt
        body = payloads[attempt]
        attempt += 1
        return _FakeHttpResponse(200, {"Content-Type": "application/json"}, body)

    hass = FakeHass()
    session = _attach_fake_session(hass, _handler)
    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key="test-jeroen-key-123",
    )

    cache = existing_cache
    with caplog.at_level(
        logging.WARNING,
        logger="custom_components.betonbatterij.runtime.forecast_fetcher",
    ):
        for expected_calls, poll_utc, expected_backoff_s in (
            (1, t1, 1800),
            (2, t2, 3600),
            (3, t3, 3600),
            (4, t4, 3600),
        ):
            cache = await fetcher.async_refresh_cache(
                cache,
                now_utc=poll_utc,
                fetch_epex=True,
            )
            assert len(session.calls) == expected_calls
            assert cache.price_forecast_fetched_utc == stale_fetched_utc
            assert cache.price_forecast_eur_kwh == existing_prices
            assert (
                await fetcher.async_fetch_jeroen_price_forecast(
                    poll_utc + expected_backoff_s - 1, cache=cache
                )
                is None
            )
            assert len(session.calls) == expected_calls

    assert "no valid future 15-minute price rows" in caplog.text


@pytest.mark.anyio
async def test_jeroen_fetcher_redacts_url_encoded_and_ampersand_keys_in_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Log sanitization redacts URL-encoded keys and keys containing `&` completely."""
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 10, 0, "Europe/Amsterdam")

    # 1. URL-encoded keys (`quote` & `quote_plus`, incl. `+`, `/`, and spaces).
    encoded_key = "abc+def/123"
    q_key = quote(encoded_key, safe="")
    qp_key = quote_plus(encoded_key)
    hass_1 = FakeHass()

    def _raise_encoded(_url: str, _params: dict[str, str]) -> _FakeHttpResponse:
        raise RuntimeError(
            f"request failed for {forecast_fetcher.JEROEN_PRICE_FORECAST_URL}"
            f"?period=voorspelling&key={q_key} (alt={qp_key})"
        )

    _attach_fake_session(hass_1, _raise_encoded)
    fetcher_1 = forecast_fetcher.ForecastFetcher(
        hass_1,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key=encoded_key,
    )

    spaced_key = "abc def+123"
    q_spaced = quote(spaced_key, safe="")
    qp_spaced = quote_plus(spaced_key)
    assert q_spaced != qp_spaced
    hass_spaced = FakeHass()

    def _raise_spaced(_url: str, _params: dict[str, str]) -> _FakeHttpResponse:
        raise RuntimeError(f"quote={q_spaced} quote_plus={qp_spaced} raw={spaced_key}")

    _attach_fake_session(hass_spaced, _raise_spaced)
    fetcher_spaced = forecast_fetcher.ForecastFetcher(
        hass_spaced,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key=spaced_key,
    )

    # 2. Key containing `&` immediately after `?key=` must not leak suffix.
    amp_key = "secret_prefix&secret_suffix"
    hass_2 = FakeHass()

    def _raise_amp(_url: str, _params: dict[str, str]) -> _FakeHttpResponse:
        raise RuntimeError(
            f"GET {forecast_fetcher.JEROEN_PRICE_FORECAST_URL}"
            f"?key={amp_key}&period=voorspelling failed"
        )

    _attach_fake_session(hass_2, _raise_amp)
    fetcher_2 = forecast_fetcher.ForecastFetcher(
        hass_2,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key=amp_key,
    )

    with caplog.at_level(
        logging.WARNING,
        logger="custom_components.betonbatterij.runtime.forecast_fetcher",
    ):
        assert (
            await fetcher_1.async_fetch_jeroen_price_forecast(now_utc, force=True)
            is None
        )
        assert (
            await fetcher_spaced.async_fetch_jeroen_price_forecast(now_utc, force=True)
            is None
        )
        assert (
            await fetcher_2.async_fetch_jeroen_price_forecast(now_utc, force=True)
            is None
        )

    for leaked in (
        encoded_key,
        q_key,
        qp_key,
        spaced_key,
        q_spaced,
        qp_spaced,
        amp_key,
        "secret_prefix",
        "secret_suffix",
    ):
        assert leaked not in caplog.text
    assert caplog.text.count("[REDACTED]") >= 6


@pytest.mark.anyio
async def test_jeroen_fetcher_fetch_epex_false_skips_http_and_preserves_cache() -> None:
    """`fetch_epex=False` (KWH goal) makes zero Jeroen HTTP calls and keeps cache."""
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 10, 0, "Europe/Amsterdam")
    existing_prices = {now_utc + i * 900: 0.085 for i in range(16)}
    existing_fetched_utc = now_utc - 20 * 3600
    existing_reset_utc = now_utc + 4 * 3600
    existing_cache = cc.ForecastCacheSnapshot(
        price_forecast_eur_kwh=existing_prices,
        price_forecast_fetched_utc=existing_fetched_utc,
        price_forecast_rate_limit_reset_utc=existing_reset_utc,
    )

    hass = FakeHass()
    session = _attach_fake_session(
        hass,
        lambda _url, _params: _FakeHttpResponse(200, {}, []),
    )
    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key="test-jeroen-key-123",
    )

    merged = await fetcher.async_refresh_cache(
        existing_cache,
        now_utc=now_utc,
        fetch_epex=False,
        force_price_forecast=True,
    )
    assert session.calls == []
    assert merged.price_forecast_eur_kwh == existing_prices
    assert merged.price_forecast_fetched_utc == existing_fetched_utc
    assert merged.price_forecast_rate_limit_reset_utc == existing_reset_utc


@pytest.mark.anyio
async def test_jeroen_fetcher_inflight_key_swap_does_not_poison_new_key() -> None:
    """An in-flight HTTP 403, error, or 200 for an old key never poisons a new key."""
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 10, 0, "Europe/Amsterdam")
    ok_rows = [
        {
            "datum_utc": datetime.fromtimestamp(now_utc, tz=UTC).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "prijs_excl_belastingen": "0,055000",
        }
    ]

    # 1. In-flight 403 on old key while swapped to new key: new key stays unblocked.
    entered_403 = asyncio.Event()
    release_403 = asyncio.Event()
    hass_403 = FakeHass()

    async def _handler_403(_url: str, params: dict[str, str]) -> _FakeHttpResponse:
        if params["key"] == "old-bad-key":
            entered_403.set()
            await release_403.wait()
            return _FakeHttpResponse(403, {}, {"error": "forbidden"})
        return _FakeHttpResponse(200, {"Content-Type": "application/json"}, ok_rows)

    _attach_fake_session(hass_403, _handler_403)
    fetcher_403 = forecast_fetcher.ForecastFetcher(
        hass_403,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key="old-bad-key",
    )
    inflight_403 = asyncio.create_task(
        fetcher_403.async_fetch_jeroen_price_forecast(now_utc)
    )
    await entered_403.wait()
    assert fetcher_403.set_jeroen_api_key("fresh-good-key") is True
    release_403.set()
    assert await inflight_403 is None

    fresh_outcome = await fetcher_403.async_fetch_jeroen_price_forecast(now_utc + 60)
    assert fresh_outcome is not None
    assert fresh_outcome.prices_eur_kwh == {now_utc: pytest.approx(0.055)}

    # 2. In-flight network error on old key while swapped: new key succeeds at once.
    entered_err = asyncio.Event()
    release_err = asyncio.Event()
    hass_err = FakeHass()

    async def _handler_err(_url: str, params: dict[str, str]) -> _FakeHttpResponse:
        if params["key"] == "old-timeout-key":
            entered_err.set()
            await release_err.wait()
            raise RuntimeError("transient network failure")
        return _FakeHttpResponse(200, {"Content-Type": "application/json"}, ok_rows)

    _attach_fake_session(hass_err, _handler_err)
    fetcher_err = forecast_fetcher.ForecastFetcher(
        hass_err,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key="old-timeout-key",
    )
    inflight_err = asyncio.create_task(
        fetcher_err.async_fetch_jeroen_price_forecast(now_utc)
    )
    await entered_err.wait()
    assert fetcher_err.set_jeroen_api_key("replacement-key") is True
    release_err.set()
    assert await inflight_err is None

    replacement_outcome = await fetcher_err.async_fetch_jeroen_price_forecast(
        now_utc + 60
    )
    assert replacement_outcome is not None
    assert replacement_outcome.prices_eur_kwh == {now_utc: pytest.approx(0.055)}

    # 3. In-flight HTTP 200 for old key while swapped: stale outcome is discarded.
    entered_200 = asyncio.Event()
    release_200 = asyncio.Event()
    hass_200 = FakeHass()

    async def _handler_200(_url: str, params: dict[str, str]) -> _FakeHttpResponse:
        if params["key"] == "old-200-key":
            entered_200.set()
            await release_200.wait()
            return _FakeHttpResponse(
                200,
                {"Content-Type": "application/json"},
                [
                    {
                        "datum_utc": datetime.fromtimestamp(now_utc, tz=UTC).strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "prijs_excl_belastingen": "0,999000",
                    }
                ],
            )
        return _FakeHttpResponse(200, {"Content-Type": "application/json"}, ok_rows)

    _attach_fake_session(hass_200, _handler_200)
    fetcher_200 = forecast_fetcher.ForecastFetcher(
        hass_200,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key="old-200-key",
    )
    inflight_200 = asyncio.create_task(
        fetcher_200.async_fetch_jeroen_price_forecast(now_utc)
    )
    await entered_200.wait()
    assert fetcher_200.set_jeroen_api_key("new-200-key") is True
    release_200.set()
    assert await inflight_200 is None


@pytest.mark.anyio
async def test_jeroen_refresh_ignores_stale_429_on_mid_gather_key_swap() -> None:
    """Mid-gather key rotation A -> B drops an already-returned 429 lockout for A."""
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 10, 0, "Europe/Amsterdam")
    weather_entered = asyncio.Event()
    release_weather = asyncio.Event()
    jeroen_done = asyncio.Event()

    hass = FakeHass()

    async def _slow_weather(_data: dict[str, Any]) -> dict[str, Any]:
        weather_entered.set()
        await release_weather.wait()
        return {house_config.HOUSE_ENTITIES.weather_entity: {"forecast": []}}

    hass.services.register("weather", "get_forecasts", _slow_weather)

    def _jeroen_429(_url: str, _params: dict[str, str]) -> _FakeHttpResponse:
        jeroen_done.set()
        return _FakeHttpResponse(
            429,
            {"Retry-After": "3600"},
            {"error": "rate_limited"},
        )

    _attach_fake_session(hass, _jeroen_429)
    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key="key-a",
    )
    existing = cc.ForecastCacheSnapshot(
        price_forecast_eur_kwh={now_utc: 0.11},
        price_forecast_fetched_utc=now_utc - 20 * 3600,
    )

    refresh_task = asyncio.create_task(
        fetcher.async_refresh_cache(
            existing,
            now_utc=now_utc,
            fetch_epex=True,
            force_weather=True,
        )
    )
    await asyncio.gather(weather_entered.wait(), jeroen_done.wait())
    # Rotate key A -> B after PriceForecast returned 429, before gather finishes.
    assert fetcher.set_jeroen_api_key("key-b") is True
    release_weather.set()
    merged = await refresh_task

    assert merged.price_forecast_rate_limit_reset_utc is None
    assert merged.price_forecast_eur_kwh == {now_utc: 0.11}


@pytest.mark.anyio
async def test_jeroen_fetcher_429_oversized_reset_falls_back_to_local_midnight(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Oversized `reset_utc` (e.g. ms epoch) or `Retry-After` falls back to midnight."""
    now_utc = time_utils.local_wall_to_utc(2026, 2, 10, 10, 0, "Europe/Amsterdam")
    expected_midnight_utc = time_utils.local_wall_to_utc(
        2026, 2, 11, 0, 0, "Europe/Amsterdam"
    )
    responses = [
        # Epoch milliseconds (would crash datetime.fromtimestamp without upper bound).
        _FakeHttpResponse(
            429,
            {"Retry-After": "999999999999"},
            {"error": "rate_limited", "reset_utc": 1766880000000},
        ),
        # Far-future ISO timestamp (> 48 h) with valid 600 s Retry-After fallback.
        _FakeHttpResponse(
            429,
            {"Retry-After": "600"},
            {"error": "rate_limited", "reset_utc": "2035-01-01 00:00:00"},
        ),
        # Oversized Retry-After (> 48 h) with no reset_utc -> falls back to midnight.
        _FakeHttpResponse(
            429,
            {"Retry-After": str(72 * 3600)},
            None,
        ),
    ]
    idx = 0

    def _handler(_url: str, _params: dict[str, str]) -> _FakeHttpResponse:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    hass = FakeHass()
    _attach_fake_session(hass, _handler)
    fetcher = forecast_fetcher.ForecastFetcher(
        hass,
        house_config.HOUSE_ENTITIES,
        tz_name="Europe/Amsterdam",
        jeroen_api_key="test-jeroen-key-123",
    )

    with caplog.at_level(
        logging.WARNING,
        logger="custom_components.betonbatterij.runtime.forecast_fetcher",
    ):
        outcome_ms = await fetcher.async_fetch_jeroen_price_forecast(
            now_utc, force=True
        )
        outcome_far_iso = await fetcher.async_fetch_jeroen_price_forecast(
            now_utc, force=True
        )
        outcome_big_retry = await fetcher.async_fetch_jeroen_price_forecast(
            now_utc, force=True
        )

    assert outcome_ms is not None
    assert outcome_ms.rate_limit_reset_utc == expected_midnight_utc
    assert outcome_far_iso is not None
    assert outcome_far_iso.rate_limit_reset_utc == now_utc + 600
    assert outcome_big_retry is not None
    assert outcome_big_retry.rate_limit_reset_utc == expected_midnight_utc
    assert "daily rate limit reached" in caplog.text
