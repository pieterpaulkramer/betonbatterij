"""Pytest bootstrap and shared offline test doubles/helpers.

Calls `install_ha_stubs_if_missing()` at module import time so production code
in `custom_components/betonbatterij/` can import `homeassistant.*` directly
without silent `except ImportError` fallbacks, while real Home Assistant Core
environments (e.g. Docker E2E) are never stubbed.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import threading
from collections.abc import (
    AsyncIterator,
    Callable,
    Coroutine,
    Iterator,
    Mapping,
    Sequence,
)
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from tests._ha_stubs import _assert_ha_callback_or_coro, install_ha_stubs_if_missing

install_ha_stubs_if_missing()

_BlockBusterCls: Any
try:
    from blockbuster import BlockBuster as _BlockBusterCls
except ImportError:
    _BlockBusterCls = None

from homeassistant.config_entries import ConfigEntry  # noqa: E402
from homeassistant.core import State  # noqa: E402
from homeassistant.helpers.storage import Store  # noqa: E402

from custom_components.betonbatterij import const, house_config  # noqa: E402
from custom_components.betonbatterij.domain import (  # noqa: E402
    contracts,
    primitives,
    state_codec,
)
from custom_components.betonbatterij.domain import (  # noqa: E402
    control_contracts as cc,
)
from custom_components.betonbatterij.domain.physics import (  # noqa: E402
    building,
    cop,
)
from custom_components.betonbatterij.domain.twin import (  # noqa: E402
    priors,
)
from custom_components.betonbatterij.runtime import (  # noqa: E402
    bootstrap as bootstrap_mod,
)
from custom_components.betonbatterij.runtime import (  # noqa: E402
    coordinator as coord_mod,
)
from custom_components.betonbatterij.runtime import (  # noqa: E402
    execution_runner as execution_runner_mod,
)
from custom_components.betonbatterij.runtime import (  # noqa: E402
    maintenance as maintenance_mod,
)
from custom_components.betonbatterij.runtime import (  # noqa: E402
    persistence as persistence_mod,
)
from custom_components.betonbatterij.runtime import (  # noqa: E402
    planning_runner as planning_runner_mod,
)
from custom_components.betonbatterij.runtime import (  # noqa: E402
    snapshot as snapshot_mod,
)
from custom_components.betonbatterij.runtime import (  # noqa: E402
    twin_runtime as twin_runtime_mod,
)
from custom_components.betonbatterij.runtime import (  # noqa: E402
    watchdog as watchdog_mod,
)
from custom_components.betonbatterij.telemetry import (  # noqa: E402
    telemetry_db,
)


@pytest.fixture
def anyio_backend() -> str:
    """Run `@pytest.mark.anyio` tests strictly on asyncio."""
    return "asyncio"


class _AsyncioWarningCollector(logging.Handler):
    """Collect WARNING+ records emitted on the stdlib `asyncio` logger."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture(autouse=True)
def _fail_on_asyncio_logger_warnings() -> Iterator[None]:
    """Fail tests if the `asyncio` logger emits any WARNING or ERROR record."""
    asyncio_logger = logging.getLogger("asyncio")
    handler = _AsyncioWarningCollector()
    asyncio_logger.addHandler(handler)
    try:
        yield
    finally:
        asyncio_logger.removeHandler(handler)
    if handler.records:
        formatted = "\n".join(
            f"[{rec.levelname}] {rec.getMessage()}" for rec in handler.records
        )
        pytest.fail(
            f"Unexpected asyncio logger warnings/errors ({len(handler.records)}):\n"
            f"{formatted}"
        )


@pytest.fixture(scope="session")
def _blockbuster_instance() -> Any:
    """Build a session-scoped `BlockBuster` limited to the integration package."""
    if _BlockBusterCls is None:
        return None
    return _BlockBusterCls(scanned_modules=["custom_components.betonbatterij"])


_LOGGER = logging.getLogger(__name__)
_PENDING_FAKE_HASS_TEMP_DIRS: list[tempfile.TemporaryDirectory[str]] = []


def _cleanup_fake_hass_temp_dirs() -> None:
    """Clean up all auto-created `FakeHass` temp directories off-loop."""
    while _PENDING_FAKE_HASS_TEMP_DIRS:
        temp_dir = _PENDING_FAKE_HASS_TEMP_DIRS.pop()
        try:
            temp_dir.cleanup()
        except OSError as err:
            _LOGGER.warning(
                "Failed cleaning up FakeHass temp dir %s: %s", temp_dir.name, err
            )


@pytest.fixture(autouse=True)
def _blockbuster_guard(_blockbuster_instance: Any) -> Iterator[None]:
    """Detect blocking I/O or sleep calls from integration code on the event loop."""
    if _blockbuster_instance is None:
        try:
            yield
        finally:
            _cleanup_fake_hass_temp_dirs()
        return
    _blockbuster_instance.activate()
    try:
        yield
    finally:
        _blockbuster_instance.deactivate()
        _cleanup_fake_hass_temp_dirs()


@pytest.fixture(autouse=True)
def _tracked_coordinators(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Any]]:
    """Track all `BetonBatterijCoordinator` instances constructed during a test."""
    created: list[Any] = []
    orig_init = coord_mod.BetonBatterijCoordinator.__init__

    def _tracking_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(coord_mod.BetonBatterijCoordinator, "__init__", _tracking_init)
    try:
        yield created
    finally:
        for coord in reversed(created):
            for unsub in list(coord._named_unsubs.values()):
                unsub()
            coord._named_unsubs.clear()
            for unsub in list(coord._unsubs):
                unsub()
            coord._unsubs.clear()


@pytest.fixture
async def _auto_shutdown_coordinators_async(
    _tracked_coordinators: list[Any],
) -> AsyncIterator[None]:
    """Shut down any coordinator created in an async test before loop teardown."""
    try:
        yield
    finally:
        for coord in reversed(_tracked_coordinators):
            if isinstance(coord.hass, FakeHass):
                coord.hass.allow_job_finish.set()
            if not coord.is_shut_down():
                await coord.async_shutdown()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Attach async coordinator teardown to every `@pytest.mark.anyio` test."""
    for item in items:
        if (
            item.get_closest_marker("anyio") is not None
            and isinstance(item, pytest.Function)
            and "_auto_shutdown_coordinators_async" not in item.fixturenames
        ):
            item.fixturenames.append("_auto_shutdown_coordinators_async")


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
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread_id: int | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Record the active event loop and its owning thread when running."""
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
        self._loop = loop
        self._loop_thread_id = threading.get_ident()

    def _assert_event_loop_thread(self) -> None:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if (
            self._loop is not None
            and self._loop.is_running()
            and self._loop_thread_id is not None
        ):
            if threading.get_ident() != self._loop_thread_id:
                raise RuntimeError("FakeStates accessed from non-event-loop thread")
            return
        if running_loop is not None:
            self._loop = running_loop
            self._loop_thread_id = threading.get_ident()

    def set(
        self,
        entity_id: str,
        state: str,
        attributes: Mapping[str, Any] | None = None,
        *,
        last_reported: datetime | None = None,
    ) -> State:
        self._assert_event_loop_thread()
        st = State(
            entity_id=entity_id,
            state=str(state),
            attributes=dict(attributes or {}),
            last_reported=last_reported,
        )
        self._states[entity_id] = st
        return st

    def set_raw(self, entity_id: str, state_obj: Any) -> None:
        self._assert_event_loop_thread()
        self._states[entity_id] = state_obj

    def remove(self, entity_id: str) -> None:
        self._assert_event_loop_thread()
        self._states.pop(entity_id, None)

    def get(self, entity_id: str) -> Any:
        self._assert_event_loop_thread()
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
        self.forwarded_platforms: list[tuple[Any, tuple[Any, ...]]] = []
        self.unloaded_platforms: list[tuple[Any, tuple[Any, ...]]] = []

    def add(self, domain: str, entry: Any) -> None:
        self._by_domain.setdefault(domain, []).append(entry)

    def async_entries(self, domain: str) -> list[Any]:
        return list(self._by_domain.get(domain, ()))

    def async_loaded_entries(self, domain: str) -> list[Any]:
        return list(self._by_domain.get(domain, ()))

    async def async_forward_entry_setups(self, entry: Any, platforms: Any) -> None:
        self.forwarded_platforms.append((entry, tuple(platforms)))

    async def async_unload_platforms(self, entry: Any, platforms: Any) -> bool:
        self.unloaded_platforms.append((entry, tuple(platforms)))
        return True


class FakeBus:
    """Minimal HA event bus tracking `async_listen_once` unsubscriptions."""

    def __init__(self) -> None:
        self.listeners: list[tuple[str, Callable[..., Any]]] = []
        self.unsub_calls: int = 0

    def async_listen_once(
        self, event_type: str, listener: Callable[..., Any]
    ) -> Callable[[], None]:
        _assert_ha_callback_or_coro(listener)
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
        use_thread_executor: bool = True,
        gated_executor: bool = False,
        language: str = "nl",
    ) -> None:
        self.states = FakeStates()
        self.states.bind_loop()
        self.services = FakeServices()
        self.config_entries = FakeConfigEntries()
        self.bus = FakeBus()
        self.is_running: bool = True
        self._use_thread_executor = use_thread_executor
        self._gated_executor = gated_executor
        self.job_started = threading.Event()
        self.allow_job_finish = threading.Event()
        self.created_bg_tasks: list[asyncio.Task[Any]] = []
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if tmp_path is not None:
            config_root = tmp_path
        else:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="bb_fake_hass_")
            _PENDING_FAKE_HASS_TEMP_DIRS.append(self._temp_dir)
            config_root = Path(self._temp_dir.name)
        self.config = SimpleNamespace(
            latitude=51.4,
            longitude=5.5,
            time_zone="Europe/Amsterdam",
            language=language,
            components=set(),
            path=lambda name, _root=config_root: str(_root / name),
        )

    async def async_add_executor_job(self, func: Callable[..., Any], *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        self.states.bind_loop(loop)
        if self._gated_executor:

            def _wrapped() -> Any:
                self.job_started.set()
                assert self.allow_job_finish.wait(timeout=5.0)
                return func(*args)

            return await loop.run_in_executor(None, _wrapped)
        if self._use_thread_executor:
            fut = loop.run_in_executor(None, func, *args)
            resolved_synchronously = fut.done()
            result = await fut
            if resolved_synchronously:
                # Under PYTHONASYNCIODEBUG=1, wrap_future's stack capture can let
                # the worker finish and resolve `fut` synchronously inside
                # _chain_future; yield once so consecutive executor jobs do not
                # accumulate into a single event-loop handle step.
                await asyncio.sleep(0)
            return result
        return func(*args)

    def async_create_background_task(
        self, target: Coroutine[Any, Any, Any], name: str
    ) -> asyncio.Task[Any]:
        self.states.bind_loop()
        task: asyncio.Task[Any] = asyncio.create_task(target, name=name)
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
    """Minimal pure-Python `ThermalTwinProtocol` stub backed by `physics.cop`."""

    def __init__(
        self,
        cop_params: contracts.CopParameters = priors.DAY1_COP_PARAMS,
        *,
        fixed_cop_dhw: float | None = None,
        pv_peak_kwp: float = building.PV_PEAK_KWP,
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
        return building.LATITUDE_DEG

    @property
    def longitude_deg(self) -> float:
        return building.LONGITUDE_DEG

    @property
    def pv_peak_kwp(self) -> float:
        return self._pv_peak_kwp

    @property
    def pv_tilt_deg(self) -> float:
        return building.PV_TILT_DEG

    @property
    def pv_azimuth_deg(self) -> float:
        return building.PV_AZIMUTH_DEG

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
        return cop.predict_cop_dhw(
            self._cop_params,
            t_out_c=t_out_c,
            t_dhw_start_c=t_dhw_start_c,
            t_dhw_target_c=t_dhw_target_c,
            rh_out_pct=rh_out_pct,
        )

    def predict_cop_cv_grid(
        self,
        t_out_c: float,
        rh_out_pct: float,
        t_sup_values: Sequence[float],
    ) -> tuple[float, ...]:
        return cop.predict_cop_cv_grid(
            t_out_c, rh_out_pct, t_sup_values, self._cop_params
        )

    def get_zone_snapshot(self, zone: contracts.ZoneId) -> contracts.ZoneSnapshot:
        raise NotImplementedError

    def compile_horizon_stepper(
        self,
        zone: contracts.ZoneId,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        dt_s: float,
    ) -> contracts.CompiledHorizonStepper:
        raise NotImplementedError

    def estimate_coast_duration(
        self,
        zone: contracts.ZoneId,
        floor_temp_min_air_c: float,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        initial_state: contracts.ThermalState | None = None,
        dt_s: float = 300.0,
    ) -> contracts.CoastEstimate:
        raise NotImplementedError

    def estimate_preheat_lead_time(
        self,
        zone: contracts.ZoneId,
        target_temp_c: float,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        t_supply_sec_c: float = 30.0,
        q_fh_max_w: float | None = None,
        p_el_ac_w: float = 0.0,
        initial_state: contracts.ThermalState | None = None,
        max_surface_temp_c: float = 27.5,
        dt_s: float = 300.0,
    ) -> contracts.PreheatEstimate:
        raise NotImplementedError

    def tcap_min_thermal_power_w(self, t_out_c: float, t_sup_c: float) -> float:
        raise NotImplementedError

    def estimate_total_sink_capacity_w(
        self,
        t_supply_sec_c: float,
        open_zones: Sequence[str] | Mapping[str, float],
        v_prim_l_min: float | None = None,
    ) -> float:
        raise NotImplementedError

    def get_unmodeled_floor_proxies(self) -> dict[str, float]:
        raise NotImplementedError

    def effective_k_hx_by_group_w_k(self) -> Mapping[str, float]:
        raise NotImplementedError

    def capture_planning_snapshot(self) -> contracts.ThermalTwinProtocol:
        return self


def seed_house_states(
    hass: FakeHass,
    now_utc: int,
    *,
    entities: house_config.HouseEntityConfig = house_config.HOUSE_ENTITIES,
    room_sensors: Mapping[str, house_config.RoomSensorConfig] = (
        house_config.ROOM_SENSORS
    ),
    wk_temp: str = "20.0",
) -> None:
    """Populate `hass.states` with a complete healthy house snapshot."""
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    for zk, rcfg in room_sensors.items():
        hass.states.set(
            rcfg.temp_entity_id,
            wk_temp if zk == "wk" else "19.5",
            {"unit_of_measurement": "°C"},
            last_reported=ts_dt,
        )
        if rcfg.humidity_entity_id:
            hass.states.set(
                rcfg.humidity_entity_id,
                "50.0",
                {"unit_of_measurement": "%"},
                last_reported=ts_dt,
            )
    for valve_ids in entities.zone_valves.values():
        for eid in valve_ids:
            hass.states.set(eid, "off", last_reported=ts_dt)
    hass.states.set(entities.presence_boolean, "on", last_reported=ts_dt)
    hass.states.set(entities.pump_secondary_switch, "off", last_reported=ts_dt)
    hass.states.set(entities.wp_heating_mode, "direct", last_reported=ts_dt)
    hass.states.set(entities.wp_heatpump_state_switch, "off", last_reported=ts_dt)
    hass.states.set(entities.wp_threeway_valve, "Room", last_reported=ts_dt)
    hass.states.set(
        entities.wp_z1_climate, "off", {"temperature": 27.0}, last_reported=ts_dt
    )
    hass.states.set(
        entities.wp_operating_mode,
        "Heat only",
        {"options": ["Heat only", "Heat+DHW", "DHW only", "Cool only"]},
        last_reported=ts_dt,
    )
    hass.states.set(entities.wp_outlet_temp, "28.0", last_reported=ts_dt)
    hass.states.set(entities.wp_inlet_temp, "25.0", last_reported=ts_dt)
    hass.states.set(entities.wp_compressor_freq, "0.0", last_reported=ts_dt)
    hass.states.set(entities.wp_power_consumption, "0.0", last_reported=ts_dt)
    hass.states.set(entities.wp_operations_counter, "100", last_reported=ts_dt)
    hass.states.set(entities.wp_defrosting, "off", last_reported=ts_dt)
    hass.states.set(entities.wp_internal_heater, "off", last_reported=ts_dt)
    hass.states.set(entities.wp_z1_cooling_climate, "off", last_reported=ts_dt)
    hass.states.set(
        entities.wp_water_heater,
        "off",
        {"temperature": 52.0},
        last_reported=ts_dt,
    )
    hass.states.set(entities.wp_dhw_temp_ntc, "48.0", last_reported=ts_dt)
    hass.states.set(entities.dhw_top_temp, "49.5", last_reported=ts_dt)
    hass.states.set(entities.dhw_bot_temp, "45.0", last_reported=ts_dt)
    hass.states.set(entities.buf_top_temp, "27.5", last_reported=ts_dt)
    hass.states.set(entities.buf_bot_temp, "25.5", last_reported=ts_dt)
    hass.states.set(entities.sonoff_dhw_heater_switch, "off", last_reported=ts_dt)
    hass.states.set(
        entities.sonoff_dhw_power_w,
        "0.0",
        {"unit_of_measurement": "W"},
        last_reported=ts_dt,
    )
    hass.states.set(
        entities.ac_kantoor_climate,
        "off",
        {
            "temperature": 20.0,
            "fan_mode": "quiet",
            "fan_modes": ["quiet", "low", "medium"],
            "swing_mode": "lowest",
            "swing_modes": ["lowest", "middle", "highest"],
        },
        last_reported=ts_dt,
    )
    hass.states.set(entities.ac_kantoor_defrosting, "off", last_reported=ts_dt)
    hass.states.set(entities.ac_kantoor_power_w, "0.0", last_reported=ts_dt)
    hass.states.set(entities.outdoor_temp_dak, "6.0", last_reported=ts_dt)
    hass.states.set(entities.epex_price_eur_kwh, "0.18", last_reported=ts_dt)
    hass.states.set(entities.workday_sensor, "on", last_reported=ts_dt)


class _EmptyTelemetryStore:
    """Minimal read-only telemetry store stub for sync unit tests."""

    def __init__(self) -> None:
        self._stats = telemetry_db.TelemetryStats()

    @property
    def stats(self) -> telemetry_db.TelemetryStats:
        return self._stats

    @property
    def row_count(self) -> int:
        return 0

    @property
    def latest_ts_utc(self) -> int:
        return 0


def build_default_coordinator_deps(
    hass: FakeHass,
    entry: ConfigEntry,
) -> bootstrap_mod.CoordinatorDeps:
    """Build synchronous default dependencies without disk or network I/O.

    Uses an in-memory telemetry stub and Day-1 defaults (without reading disk
    stores). Use `async_make_coordinator()` for tests backed by SQLite or disk
    persistence, because `async_shutdown()` flushes defaults unconditionally.
    """
    ha_config = hass.config
    raw_lat = primitives.parse_finite_float(ha_config.latitude)
    raw_lon = primitives.parse_finite_float(ha_config.longitude)
    raw_tz = ha_config.time_zone
    tz_name = (
        raw_tz.strip()
        if isinstance(raw_tz, str) and raw_tz.strip()
        else building.TIMEZONE_NAME
    )
    lat_deg = raw_lat if raw_lat not in (None, 0.0) else None
    lon_deg = raw_lon if raw_lon not in (None, 0.0) else None

    options = entry.options or {}
    flow_rates = bootstrap_mod.extract_flow_rates_from_options(options)
    planner_options = state_codec.decode_planner_options(options)
    jeroen_api_key = bootstrap_mod.extract_jeroen_api_key(options)

    entities = house_config.HOUSE_ENTITIES
    room_sensors = dict(house_config.ROOM_SENSORS)
    twin_persistence = persistence_mod.BetonBatterijPersistence(
        telemetry_store=_EmptyTelemetryStore(),  # type: ignore[arg-type]
        state_store=Store(
            hass,
            const.STORAGE_VERSION,
            const.STORAGE_KEY_STATE,
            atomic_writes=True,
            serialize_in_event_loop=False,
        ),
        episode_store=Store(
            hass,
            const.STORAGE_VERSION,
            const.STORAGE_KEY_EPISODE_BANK,
            atomic_writes=True,
            serialize_in_event_loop=False,
        ),
    )
    twin = twin_runtime_mod.TwinRuntime(
        hass,
        flow_rates_l_min=flow_rates,
        latitude_deg=lat_deg,
        longitude_deg=lon_deg,
        entities=entities,
        room_sensors=room_sensors,
        deps=twin_runtime_mod.TwinRuntimeDeps(persistence=twin_persistence),
    )
    default_runtime_state = cc.RuntimePersistenceState(active_control=False)
    runtime_store = persistence_mod.RuntimeStateStore(
        Store(
            hass,
            const.RUNTIME_STORE_VERSION,
            const.RUNTIME_STORE_KEY,
            atomic_writes=True,
            serialize_in_event_loop=False,
        ),
        default_runtime_state,
    )
    return bootstrap_mod.CoordinatorDeps(
        tz_name=tz_name,
        planner_options=planner_options,
        local_config_loaded=False,
        twin=twin,
        runtime_store=runtime_store,
        runtime_state=default_runtime_state,
        planner=planning_runner_mod.PlanningRunner(
            hass,
            entities,
            tz_name=tz_name,
            lat_deg=twin.engine.latitude_deg,
            lon_deg=twin.engine.longitude_deg,
            jeroen_api_key=jeroen_api_key,
        ),
        executor=execution_runner_mod.ExecutionRunner(
            hass,
            entities,
            planner_options,
            tz_name=tz_name,
        ),
        maintenance=maintenance_mod.MaintenanceRunner(hass, twin),
        watchdog_manager=watchdog_mod.WatchdogManager(hass, entities, room_sensors),
        initial_now_utc=None,
        initial_bundle=None,
    )


def make_coordinator(
    hass: FakeHass | None = None,
    *,
    entry_id: str = "test_entry",
    options: Mapping[str, Any] | None = None,
    now_utc: int | None = None,
    seed_house: bool = False,
    wk_temp: str = "20.0",
    use_thread_executor: bool = True,
    gated_executor: bool = False,
    hub_device_id: str | None = None,
    deps: bootstrap_mod.CoordinatorDeps | None = None,
) -> tuple[FakeHass, ConfigEntry, coord_mod.BetonBatterijCoordinator]:
    """Create a `FakeHass`, `ConfigEntry`, and attached DI coordinator.

    Uses the in-memory telemetry stub and Day-1 defaults from
    `build_default_coordinator_deps()`; `async_shutdown()` will flush defaults,
    so use `async_make_coordinator()` for tests backed by SQLite or disk
    persistence.
    """
    resolved_hass = (
        hass
        if hass is not None
        else FakeHass(
            use_thread_executor=use_thread_executor,
            gated_executor=gated_executor,
        )
    )
    if seed_house:
        seed_house_states(
            resolved_hass,
            now_utc if now_utc is not None else 1_770_026_400,
            wk_temp=wk_temp,
        )
    entry = make_entry(entry_id, options=options)
    resolved_deps = (
        deps
        if deps is not None
        else build_default_coordinator_deps(resolved_hass, entry)
    )
    coord = coord_mod.BetonBatterijCoordinator(
        resolved_hass,
        entry,
        deps=resolved_deps,
        hub_device_id=hub_device_id,
    )
    entry.runtime_data = coord
    return resolved_hass, entry, coord


async def async_make_coordinator(
    hass: FakeHass | None = None,
    *,
    entry_id: str = "test_entry",
    options: Mapping[str, Any] | None = None,
    now_utc: int | None = None,
    seed_house: bool = False,
    wk_temp: str = "20.0",
    use_thread_executor: bool = True,
    gated_executor: bool = False,
    register_hub_device_cb: Callable[[], str | None] | None = None,
    start_runtime: bool = True,
) -> tuple[FakeHass, ConfigEntry, coord_mod.BetonBatterijCoordinator]:
    """Create and bootstrap a coordinator via `async_create`."""
    resolved_hass = (
        hass
        if hass is not None
        else FakeHass(
            use_thread_executor=use_thread_executor,
            gated_executor=gated_executor,
        )
    )
    if seed_house:
        seed_house_states(
            resolved_hass,
            now_utc if now_utc is not None else 1_770_026_400,
            wk_temp=wk_temp,
        )
    entry = make_entry(entry_id, options=options)
    coord = await coord_mod.BetonBatterijCoordinator.async_create(
        resolved_hass,
        entry,
        register_hub_device_cb=register_hub_device_cb,
        start_runtime=start_runtime,
    )
    entry.runtime_data = coord
    return resolved_hass, entry, coord


def make_telemetry(
    ts_utc: int = 1_770_000_000, **overrides: Any
) -> cc.ExecutionTelemetry:
    """Build a valid default `ExecutionTelemetry` with targeted overrides."""
    base: dict[str, Any] = {
        "ts_utc": ts_utc,
        "heishamon_online": True,
        "wp_heating_mode": "direct",
        "wp_compressor_freq_hz": 0.0,
        "wp_outlet_temp_c": 27.0,
        "wp_inlet_temp_c": 25.0,
        "wp_heatpump_on": False,
        "wp_z1_target_temp_c": 27,
        "wp_operating_mode": "Heat only",
        "wp_defrosting": False,
        "wp_cooling_active": False,
        "t_buf_top_raw_c": 26.5,
        "t_buf_bot_raw_c": 24.5,
        "dhw": cc.DhwLiveState(
            t_top_c=48.0,
            t_bot_c=44.0,
            t_ntc_c=47.0,
            top_fresh=True,
            ntc_fresh=True,
            threeway_valve="Room",
            heishamon_dhw_target_c=52.0,
            sonoff_heater_on=False,
            wp_internal_heater_on=False,
            sonoff_power_w=0.0,
        ),
        "ec_pump_on": False,
        "valve_open_by_zone": dict.fromkeys(cc.CANONICAL_ZONE_KEYS, False),
        "offline_manifolds": frozenset(),
        "t_air_by_zone": dict.fromkeys(cc.CANONICAL_ZONE_KEYS, 20.0),
        "t_surface_wk_c": 23.0,
        "t_floor_wk_c": 23.5,
        "t_floor_kt_c": 21.0,
        "t_floor_proxies_c": {},
        "ac_hvac_mode": "off",
        "ac_target_temp_c": 20.0,
        "ac_fan_mode": "quiet",
        "ac_swing_mode": "lowest",
        "ac_defrosting": False,
    }
    base.update(overrides)
    return cc.ExecutionTelemetry(**base)


def make_desired(**overrides: Any) -> cc.DesiredActuatorState:
    """Build a default `DesiredActuatorState` with targeted overrides."""
    base: dict[str, Any] = {
        "wp_z1_target_c": 27,
        "ec_pump_on": False,
        "sonoff_heater_on": False,
    }
    base.update(overrides)
    return cc.DesiredActuatorState(**base)


def make_idle_zone_intents() -> dict[cc.ZoneKey, cc.ZoneIntent]:
    """Return a full canonical map of idle `ZoneIntent`s at 20.0 °C."""
    return {
        zk: cc.ZoneIntent(
            zone_key=zk,
            kind=cc.ValveIntentKind.OFF,
            valve_open=False,
            t_set_display_c=20.0,
            t_set_internal_c=20.0,
            reason=cc.ReasonCode.ON_TARGET,
        )
        for zk in cc.CANONICAL_ZONE_KEYS
    }


def make_control_intent(
    now_utc: int,
    *,
    cv_run_requested: bool = False,
    t_sup_target_c: int | None = None,
    dhw_run_requested: bool = False,
    dhw_force_pulse: bool = False,
    wk_primary: bool = False,
    office_ac_intent: cc.OfficeAcIntent | None = None,
    mode: cc.EffectiveModeSnapshot | None = None,
) -> cc.ControlIntent:
    """Build a typed `ControlIntent` with sensible idle defaults."""
    eff_mode = mode or cc.EffectiveModeSnapshot(
        configured_mode=cc.SystemMode.SLIM,
        effective_mode=cc.SystemMode.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=(
            cc.ReasonCode.PRIMARY_DEMAND
            if cv_run_requested
            else cc.ReasonCode.ON_TARGET
        ),
    )
    zones = make_idle_zone_intents()
    if wk_primary:
        zones[cc.ZoneKey.WK] = cc.ZoneIntent(
            zone_key=cc.ZoneKey.WK,
            kind=cc.ValveIntentKind.PRIMARY_DEMAND,
            valve_open=True,
            t_set_display_c=20.0,
            t_set_internal_c=20.0,
            reason=cc.ReasonCode.PRIMARY_DEMAND,
        )
    resolved_ac = office_ac_intent or cc.OfficeAcIntent(
        cc.OfficeMode.OFF,
        "off",
        None,
        "quiet",
        send_command=False,
    )
    return cc.ControlIntent(
        generated_utc=now_utc,
        mode=eff_mode,
        cv_run_requested=cv_run_requested,
        t_sup_target_c=t_sup_target_c,
        dhw_run_requested=dhw_run_requested,
        dhw_force_pulse=dhw_force_pulse,
        dhw_target_temp_c=None,
        legionella_heater_requested=False,
        buffer_harvesting_allowed=True,
        summer_exercise_requested=False,
        zone_intents=zones,
        office_ac_intent=resolved_ac,
    )


def make_populated_snapshot(
    coord: coord_mod.BetonBatterijCoordinator, now_utc: int
) -> snapshot_mod.CoordinatorSnapshot:
    """Build a richly populated typed `CoordinatorSnapshot` for UI rendering."""
    eff_mode = cc.EffectiveModeSnapshot(
        configured_mode=cc.SystemMode.SLIM,
        effective_mode=cc.SystemMode.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=cc.ReasonCode.EPEX_CHARGING,
    )
    slots = tuple(
        cc.PlanSlot(
            ts_utc=now_utc + k * const.DT_PLAN_S,
            wp_active=(k < 4),
            t_sup_c=29 if k < 4 else None,
            buffer_harvest_active=False,
            dhw_reserved=(k in (8, 9, 10)),
            p_kaal_eur_kwh=0.14 + 0.01 * (k % 5),
            predicted_cop_cv=4.1,
            predicted_t_air_c=20.2,
            predicted_t_floor_c=23.4,
            predicted_t_surface_c=22.9,
            predicted_t_buf_c=28.0,
            q_fh_wk_w=1600.0 if k < 4 else 400.0,
            e_th_wp_kwh=0.9 if k < 4 else 0.0,
            slot_cost_ct=3.1 if k < 4 else 0.0,
            eff_heat_ct_kwh=3.4,
            legionella_planned=(k == 12),
        )
        for k in range(48)
    )
    day_plan = cc.DayPlan(
        created_ts_utc=now_utc,
        mode=eff_mode,
        param_epoch=1,
        hysteresis_kept_previous=False,
        compute_time_ms=12.4,
        objective=cc.ObjectiveBreakdown(
            total_ct=120.0,
            energy_ct=95.0,
            cold_ct=10.0,
            warm_ct=5.0,
            switch_ct=10.0,
            terminal_value_ct=0.0,
            lambda_term_ct_kwh_th=4.2,
        ),
        blocks=(cc.HeatingBlock(0, 4, 29),),
        slots=slots,
        eff_heat_now_ct_kwh=3.4,
        best_block_eff_heat_ct_kwh=3.4,
        best_block_start_utc=now_utc,
    )
    dhw_block = cc.ScheduledBlock(
        8, 11, now_utc + 8 * const.DT_PLAN_S, now_utc + 11 * const.DT_PLAN_S
    )
    dhw_plan = cc.DhwPlan(
        action="schedule_wp",
        reason=cc.ReasonCode.DHW_PLANNED,
        target_temp_c=52.0,
        guest_mode_active=False,
        block=dhw_block,
        estimated_start_temp_c=47.0,
        estimated_energy_th_kwh=2.4,
        estimated_cop=2.8,
        estimated_cost_eur=0.19,
    )
    leg_plan = cc.LegionellaPlan(
        action="schedule_sonoff",
        reason=cc.ReasonCode.LEGIONELLA_PLANNED,
        block=cc.ScheduledBlock(
            12,
            14,
            now_utc + 12 * const.DT_PLAN_S,
            now_utc + 14 * const.DT_PLAN_S,
        ),
        cutoff_temp_c=62.0,
        last_60c_utc=now_utc - 6 * 86_400,
        due_deadline_utc=now_utc + 86_400,
    )
    battery = cc.BatteryChargeTelemetry(
        soc_pct=62.0,
        usable_kwh=6.4,
        max_usable_kwh=10.3,
        t_floor_now_c=23.4,
        t_floor_empty_eff_c=21.0,
        t_floor_max_eff_c=25.0,
        t_floor_max_pvc_c=28.0,
        gamma_surf_wk=0.65,
        coast_hours=7.5,
        coast_horizon_capped=False,
        peak_coast_t_air_c=20.6,
    )
    zone_intents = {
        zk: cc.ZoneIntent(
            zone_key=zk,
            kind=(
                cc.ValveIntentKind.PREHEAT_EPEX
                if zk is cc.ZoneKey.WK
                else cc.ValveIntentKind.OFF
            ),
            valve_open=(zk is cc.ZoneKey.WK),
            t_set_display_c=20.0,
            t_set_internal_c=20.8 if zk is cc.ZoneKey.WK else 20.0,
            reason=(
                cc.ReasonCode.EPEX_CHARGING
                if zk is cc.ZoneKey.WK
                else cc.ReasonCode.ON_TARGET
            ),
        )
        for zk in cc.CANONICAL_ZONE_KEYS
    }
    office_intent = cc.OfficeAcIntent(
        mode=cc.OfficeMode.AC_PREHEAT,
        hvac_mode="heat",
        target_temp_c=21.0,
        fan_mode="medium",
        reason=cc.ReasonCode.OFFICE_AC_PREHEAT,
    )
    control_intent = cc.ControlIntent(
        generated_utc=now_utc,
        mode=eff_mode,
        cv_run_requested=True,
        t_sup_target_c=29,
        dhw_run_requested=False,
        dhw_force_pulse=False,
        dhw_target_temp_c=None,
        legionella_heater_requested=False,
        buffer_harvesting_allowed=True,
        summer_exercise_requested=False,
        zone_intents=zone_intents,
        office_ac_intent=office_intent,
    )
    step_plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        secondary_activity=cc.SecondaryActivity.CV_FLOW,
        desired=make_desired(wp_z1_target_c=29, ec_pump_on=True),
        eeprom_writes_24h=6,
    )
    kpi = cc.KpiSnapshot(
        day_local="2026-02-02",
        epex_weighted_ct_kwh=14.5,
        epex_day_avg_ct_kwh=19.0,
        epex_delta_ct_kwh=-4.5,
        epex_savings_pct=23.7,
        epex_weighted_7d_ct_kwh=15.2,
        epex_day_avg_7d_ct_kwh=18.8,
        epex_savings_7d_pct=19.1,
        starts_today=3,
        starts_7d_avg=3.4,
        comfort_active_pct=96.5,
        comfort_wk_pct=98.0,
        comfort_active_7d_pct=95.0,
        comfort_wk_7d_pct=97.0,
        comfort_measured_quarters=32,
        comfort_per_zone_pct={cc.ZoneKey.WK: 98.0},
    )
    live_zones = {
        zk: cc.ZoneLiveState(
            zone_key=zk,
            t_air_c=20.1,
            sensor_stale=False,
            manifold_offline=False,
            valve_open=(zk is cc.ZoneKey.WK),
        )
        for zk in cc.CANONICAL_ZONE_KEYS
    }
    return snapshot_mod.CoordinatorSnapshot(
        wk=coord.engine.get_zone_snapshot("wk"),
        kt=coord.engine.get_zone_snapshot("kantoor"),
        mode=eff_mode,
        forecast_quality=cc.ForecastQuality.FULL,
        fit_sensor_generation=1,
        auto_calibrate_enabled=True,
        ringbuffer_rows=12,
        active_control=False,
        comfort_value_ct_per_c2h=25.0,
        guests_active=False,
        guests_until_utc=None,
        vacation_return_utc=None,
        day_plan=day_plan,
        battery_charge=battery,
        dhw_plan=dhw_plan,
        legionella_plan=leg_plan,
        control_intent=control_intent,
        step_plan=step_plan,
        kpi=kpi,
        active_problem_codes=(),
        mhi_override_active=False,
        heartbeat_utc=now_utc,
        status_summary_nl="[Sturing uit] Voorverwarmen op goedkope stroom (29 °C)",
        last_legionella_60c_utc=now_utc - 6 * 86_400,
        dhw_active=False,
        legionella_active=False,
        zone_live_states=MappingProxyType(live_zones),
    )


def make_ringbuffer_row(ts_utc: int, *, idx: int = 0) -> dict[str, float | int]:
    """Build a valid 60-column RingBuffer row at `ts_utc`."""
    row: dict[str, float | int] = {col: 0.0 for col in const.RINGBUFFER_ALL_COLS}
    row["ts_utc"] = ts_utc
    row["flags"] = const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG
    row["t_air_wk_c"] = 19.5 + 0.001 * (idx % 1000)
    row["t_air_kantoor_c"] = 18.0 + 0.001 * (idx % 500)
    row["t_out_dak_c"] = 5.0
    row["rh_out_pct"] = 80.0
    row["v_wind_ms"] = 3.0
    row["screen_small_pos"] = 100.0
    row["screen_large_pos"] = 100.0
    row["t_buf_top_start_c"] = 28.0
    row["t_buf_top_end_c"] = 28.0
    row["t_buf_bot_start_c"] = 26.0
    row["t_buf_bot_end_c"] = 26.0
    row["p_prim_th_w"] = float(idx % 4000)
    row["p_desk_kt_w"] = float("nan")
    row["t_bg_sup_c"] = float("nan")
    row["t_bg_ret_c"] = float("nan")
    row["t_floor_surf_meas_wk_c"] = float("nan")
    return row
