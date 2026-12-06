"""Pytest bootstrap and shared offline test doubles/helpers.

Calls `install_ha_stubs_if_missing()` at module import time so production code
in `custom_components/betonbatterij/` can import `homeassistant.*` directly
without silent `except ImportError` fallbacks, while real Home Assistant Core
environments (e.g. Docker E2E) are never stubbed.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests._ha_stubs import install_ha_stubs_if_missing

install_ha_stubs_if_missing()

from homeassistant.config_entries import ConfigEntry  # noqa: E402
from homeassistant.core import State  # noqa: E402

from custom_components.betonbatterij import const  # noqa: E402
from custom_components.betonbatterij.domain import contracts  # noqa: E402
from custom_components.betonbatterij.domain.twin import (  # noqa: E402
    cop_model,
    priors,
)


@pytest.fixture
def anyio_backend() -> str:
    """Run `@pytest.mark.anyio` tests strictly on asyncio."""
    return "asyncio"


def utc_ts(
    year: int,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
) -> int:
    """Return a UTC epoch timestamp in seconds."""
    return int(datetime(year, month, day, hour, minute, second, tzinfo=UTC).timestamp())


def cancel_debounce(coord: Any) -> None:
    """Cancel any pending debounced planning timer on `coord`."""
    unsub = coord._named_unsubs.pop("plan_debounce", None)
    if unsub is not None:
        unsub()


class FakeStates:
    """In-memory Home Assistant state machine using `State` objects."""

    def __init__(self) -> None:
        self._states: dict[str, State] = {}

    def set(
        self,
        entity_id: str,
        state: str,
        attributes: Mapping[str, Any] | None = None,
        *,
        last_changed: datetime | None = None,
        last_updated: datetime | None = None,
        last_reported: datetime | None = None,
    ) -> State:
        st = State(
            entity_id=entity_id,
            state=str(state),
            attributes=dict(attributes or {}),
            last_changed=last_changed,
            last_updated=last_updated,
            last_reported=last_reported,
        )
        self._states[entity_id] = st
        return st

    def set_raw(self, entity_id: str, state_obj: Any) -> None:
        self._states[entity_id] = state_obj

    def remove(self, entity_id: str) -> None:
        self._states.pop(entity_id, None)

    def get(self, entity_id: str) -> Any:
        return self._states.get(entity_id)


class FakeServices:
    """Programmable Home Assistant service bus recording all `async_call`s."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
        self._handlers: dict[tuple[str, str], Callable[[dict[str, Any]], Any]] = {}
        self.registered: dict[tuple[str, str], dict[str, Any]] = {}
        self.fail_predicate: (
            Callable[[str, str, dict[str, Any]], Exception | None] | None
        ) = None

    def register(
        self,
        domain: str,
        service: str,
        handler: Callable[[dict[str, Any]], Any],
    ) -> None:
        self._handlers[(domain, service)] = handler

    def async_register(
        self,
        domain: str,
        service: str,
        handler: Callable[..., Any],
        schema: Any = None,
        supports_response: Any = None,
        **_kwargs: Any,
    ) -> None:
        self.registered[(domain, service)] = {
            "handler": handler,
            "schema": schema,
            "supports_response": supports_response,
        }

    def has_service(self, domain: str, service: str) -> bool:
        return (domain, service) in self._handlers or (
            domain,
            service,
        ) in self.registered

    async def async_call(
        self,
        domain: str,
        service: str,
        service_data: Mapping[str, Any] | None = None,
        *,
        blocking: bool = False,
        context: Any = None,
        return_response: bool = False,
    ) -> Any:
        payload = dict(service_data or {})
        meta = {
            "blocking": blocking,
            "context": context,
            "return_response": return_response,
        }
        self.calls.append((domain, service, payload, meta))
        if self.fail_predicate is not None:
            err = self.fail_predicate(domain, service, payload)
            if err is not None:
                raise err
        handler = self._handlers.get((domain, service))
        if handler is not None:
            result = handler(payload)
            if asyncio.iscoroutine(result):
                return await result
            return result
        return None


class FakeConfigEntries:
    """Minimal config-entry registry supporting discovery and platform hooks."""

    def __init__(self) -> None:
        self._by_domain: dict[str, list[Any]] = {}

    def add(self, domain: str, entry: Any) -> None:
        self._by_domain.setdefault(domain, []).append(entry)

    def async_entries(self, domain: str) -> list[Any]:
        return list(self._by_domain.get(domain, ()))

    def async_loaded_entries(self, domain: str) -> list[Any]:
        return list(self._by_domain.get(domain, ()))


class FakeBus:
    """Minimal HA event bus tracking `async_listen_once` unsubscriptions."""

    def __init__(self) -> None:
        self.listeners: list[tuple[str, Callable[..., Any]]] = []
        self.unsub_calls: int = 0

    def async_listen_once(
        self, event_type: str, listener: Callable[..., Any]
    ) -> Callable[[], None]:
        self.listeners.append((event_type, listener))

        def _unsub() -> None:
            self.unsub_calls += 1

        return _unsub


class FakeHass:
    """Offline `HomeAssistant` test double with optional thread/gated executor."""

    def __init__(
        self,
        *,
        tmp_path: Path | None = None,
        use_thread_executor: bool = False,
        gated_executor: bool = False,
        language: str = "nl",
    ) -> None:
        self.states = FakeStates()
        self.services = FakeServices()
        self.config_entries = FakeConfigEntries()
        self.bus = FakeBus()
        self.is_running: bool = True
        self._use_thread_executor = use_thread_executor
        self._gated_executor = gated_executor
        self.job_started = threading.Event()
        self.allow_job_finish = threading.Event()
        self.created_bg_tasks: list[asyncio.Task[Any]] = []
        self.config = SimpleNamespace(
            latitude=51.4,
            longitude=5.5,
            time_zone="Europe/Amsterdam",
            language=language,
            components=set(),
            path=(
                (lambda name: str(tmp_path / name))
                if tmp_path is not None
                else (lambda name: str(Path("__nonexistent__") / name))
            ),
        )

    async def async_add_executor_job(self, func: Callable[..., Any], *args: Any) -> Any:
        if self._gated_executor:

            def _wrapped() -> Any:
                self.job_started.set()
                assert self.allow_job_finish.wait(timeout=5.0)
                return func(*args)

            return await asyncio.get_running_loop().run_in_executor(None, _wrapped)
        if self._use_thread_executor:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, func, *args)
        return func(*args)

    def async_create_background_task(
        self, target: Awaitable[Any], name: str
    ) -> asyncio.Task[Any]:
        task = asyncio.create_task(target, name=name)  # type: ignore[arg-type]
        self.created_bg_tasks.append(task)
        return task


def make_entry(
    entry_id: str = "test_entry",
    options: Mapping[str, Any] | None = None,
    runtime_data: Any = None,
    domain: str = const.DOMAIN,
) -> ConfigEntry:
    """Build an offline `ConfigEntry` with optional options and runtime_data."""
    entry = ConfigEntry(entry_id=entry_id, domain=domain, options=dict(options or {}))
    entry.runtime_data = runtime_data
    return entry


class StubTwin:
    """Minimal pure-Python `ThermalTwinProtocol` stub backed by `cop_model`."""

    def __init__(
        self,
        cop_params: contracts.CopParameters = priors.DAY1_COP_PARAMS,
        *,
        fixed_cop_dhw: float | None = None,
        pv_peak_kwp: float = priors.PV_PEAK_KWP,
        interfloor_cache: Mapping[str, tuple[float, int]] | None = None,
    ) -> None:
        self._cop_params = cop_params
        self._fixed_cop_dhw = fixed_cop_dhw
        self._pv_peak_kwp = pv_peak_kwp
        self._interfloor_cache: dict[str, tuple[float, int]] = dict(
            interfloor_cache or {}
        )

    @property
    def cop_params(self) -> contracts.CopParameters:
        return self._cop_params

    @property
    def buffer_offsets(self) -> contracts.BufferSensorOffsets:
        return priors.DAY1_BUFFER_OFFSETS

    @property
    def param_epoch(self) -> int:
        return 1

    @property
    def latitude_deg(self) -> float:
        return priors.LATITUDE_DEG

    @property
    def longitude_deg(self) -> float:
        return priors.LONGITUDE_DEG

    @property
    def pv_peak_kwp(self) -> float:
        return self._pv_peak_kwp

    @property
    def pv_tilt_deg(self) -> float:
        return priors.PV_TILT_DEG

    @property
    def pv_azimuth_deg(self) -> float:
        return priors.PV_AZIMUTH_DEG

    def get_interfloor_cache(self) -> Mapping[str, tuple[float, int]]:
        return dict(self._interfloor_cache)

    def predict_cop_dhw(
        self,
        t_out_c: float,
        t_dhw_start_c: float,
        t_dhw_target_c: float,
        rh_out_pct: float = 80.0,
    ) -> float:
        if self._fixed_cop_dhw is not None:
            return self._fixed_cop_dhw
        return cop_model.predict_cop_dhw(
            self._cop_params,
            t_out_c=t_out_c,
            t_dhw_start_c=t_dhw_start_c,
            t_dhw_target_c=t_dhw_target_c,
            rh_out_pct=rh_out_pct,
        )

    def predict_cop_cv(
        self, t_out_c: float, t_sup_c: float, rh_out_pct: float = 80.0
    ) -> float:
        return cop_model.predict_cop_cv(self._cop_params, t_out_c, t_sup_c, rh_out_pct)

    def predict_cop_cv_grid(
        self,
        t_out_c: float,
        rh_out_pct: float,
        t_sup_values: Sequence[float],
    ) -> tuple[float, ...]:
        return cop_model.predict_cop_cv_grid(
            t_out_c, rh_out_pct, t_sup_values, self._cop_params
        )

    def get_zone_snapshot(self, zone: contracts.ZoneId) -> Any:
        raise NotImplementedError
