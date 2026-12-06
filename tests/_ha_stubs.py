"""Offline Home Assistant Core & Voluptuous stubs for unit tests only.

Installed into `sys.modules` exclusively by `tests/conftest.py` when
`importlib.util.find_spec("homeassistant") is None` (and independently for
`"voluptuous"`). Never imported by production code in
`custom_components/betonbatterij/`, so real Home Assistant Core runs 100%
against real HA modules without silent `except ImportError` fallbacks.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import inspect
import json
import logging
import sys
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import IntFlag, StrEnum
from types import ModuleType, SimpleNamespace
from typing import Any

__all__ = [
    "install_ha_stubs_if_missing",
]

_UNDEFINED: Any = object()
_BACKGROUND_TASKS: set[asyncio.Future[Any]] = set()


def _track_future(future: asyncio.Future[Any]) -> None:
    """Retain a strong reference to a background future until completion."""
    _BACKGROUND_TASKS.add(future)
    future.add_done_callback(_BACKGROUND_TASKS.discard)


def _register_module(name: str, *, is_package: bool = False) -> ModuleType:
    """Create and register a stub `ModuleType` in `sys.modules`."""
    mod = ModuleType(name)
    mod.__file__ = __file__
    if is_package:
        mod.__path__ = []
        mod.__package__ = name
    elif "." in name:
        mod.__package__ = name.rpartition(".")[0]
    sys.modules[name] = mod
    if "." in name:
        parent_name, _, child_attr = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None:
            setattr(parent, child_attr, mod)
    return mod


def _get_or_attach_registry(
    hass: Any,
    attr_name: str,
    factory: Callable[[], Any],
    fallback_map: dict[int, Any],
) -> Any:
    """Return a per-`hass` offline registry without leaking across instances."""
    existing = getattr(hass, attr_name, None)
    if existing is not None:
        return existing
    reg = factory()
    try:
        setattr(hass, attr_name, reg)
        return reg
    except (AttributeError, TypeError):
        key = id(hass)
        cached = fallback_map.get(key)
        if cached is None:
            fallback_map[key] = reg
            return reg
        return cached


def _register_const_stub() -> tuple[type[StrEnum], type[StrEnum]]:
    """Register `homeassistant.const` stub enums and constants."""
    const_mod = _register_module("homeassistant.const")

    class EntityCategory(StrEnum):
        CONFIG = "config"
        DIAGNOSTIC = "diagnostic"

    class Platform(StrEnum):
        BINARY_SENSOR = "binary_sensor"
        BUTTON = "button"
        CLIMATE = "climate"
        COVER = "cover"
        DATETIME = "datetime"
        NUMBER = "number"
        SCHEDULE = "schedule"
        SELECT = "select"
        SENSOR = "sensor"
        SWITCH = "switch"
        WATER_HEATER = "water_heater"
        WEATHER = "weather"

    class UnitOfTemperature(StrEnum):
        CELSIUS = "°C"
        FAHRENHEIT = "°F"
        KELVIN = "K"

    class UnitOfPower(StrEnum):
        WATT = "W"
        KILO_WATT = "kW"

    class UnitOfEnergy(StrEnum):
        WATT_HOUR = "Wh"
        KILO_WATT_HOUR = "kWh"

    class UnitOfTime(StrEnum):
        SECONDS = "s"
        MINUTES = "min"
        HOURS = "h"
        DAYS = "d"

    const_mod.EVENT_HOMEASSISTANT_STARTED = "homeassistant_started"  # type: ignore[attr-defined]
    const_mod.EVENT_HOMEASSISTANT_STOP = "homeassistant_stop"  # type: ignore[attr-defined]
    const_mod.PERCENTAGE = "%"  # type: ignore[attr-defined]
    const_mod.STATE_ON = "on"  # type: ignore[attr-defined]
    const_mod.STATE_OFF = "off"  # type: ignore[attr-defined]
    const_mod.STATE_UNAVAILABLE = "unavailable"  # type: ignore[attr-defined]
    const_mod.STATE_UNKNOWN = "unknown"  # type: ignore[attr-defined]
    const_mod.ATTR_TEMPERATURE = "temperature"  # type: ignore[attr-defined]
    const_mod.ATTR_ENTITY_ID = "entity_id"  # type: ignore[attr-defined]
    const_mod.EntityCategory = EntityCategory  # type: ignore[attr-defined]
    const_mod.Platform = Platform  # type: ignore[attr-defined]
    const_mod.UnitOfTemperature = UnitOfTemperature  # type: ignore[attr-defined]
    const_mod.UnitOfPower = UnitOfPower  # type: ignore[attr-defined]
    const_mod.UnitOfEnergy = UnitOfEnergy  # type: ignore[attr-defined]
    const_mod.UnitOfTime = UnitOfTime  # type: ignore[attr-defined]
    return EntityCategory, UnitOfTemperature


def _register_exceptions_stub() -> type[Exception]:
    """Register `homeassistant.exceptions` stub hierarchy."""
    exc_mod = _register_module("homeassistant.exceptions")

    class HomeAssistantError(Exception):
        """Offline stub for `homeassistant.exceptions.HomeAssistantError`."""

        def __init__(
            self,
            *args: object,
            translation_domain: str | None = None,
            translation_key: str | None = None,
            translation_placeholders: dict[str, str] | None = None,
        ) -> None:
            self.translation_domain = translation_domain
            self.translation_key = translation_key
            self.translation_placeholders = translation_placeholders
            if not args and translation_key is not None:
                super().__init__(translation_key)
            else:
                super().__init__(*args)

    class ServiceValidationError(HomeAssistantError):
        """Offline stub for `ServiceValidationError`."""

    class ConfigEntryNotReady(HomeAssistantError):
        """Offline stub for `ConfigEntryNotReady`."""

    class ConfigEntryAuthFailed(HomeAssistantError):
        """Offline stub for `ConfigEntryAuthFailed`."""

    class Unauthorized(HomeAssistantError):
        """Offline stub for `homeassistant.exceptions.Unauthorized`."""

    exc_mod.HomeAssistantError = HomeAssistantError  # type: ignore[attr-defined]
    exc_mod.ServiceValidationError = ServiceValidationError  # type: ignore[attr-defined]
    exc_mod.ConfigEntryNotReady = ConfigEntryNotReady  # type: ignore[attr-defined]
    exc_mod.ConfigEntryAuthFailed = ConfigEntryAuthFailed  # type: ignore[attr-defined]
    exc_mod.Unauthorized = Unauthorized  # type: ignore[attr-defined]
    return HomeAssistantError


def _register_core_stub() -> None:
    """Register `homeassistant.core` stub primitives."""
    core_mod = _register_module("homeassistant.core")

    class Context:
        """Offline stub mirroring `homeassistant.core.Context`."""

        __slots__ = ("id", "parent_id", "user_id")

        def __init__(
            self,
            user_id: str | None = None,
            parent_id: str | None = None,
            id: str | None = None,
        ) -> None:
            self.id: str = id if id is not None else uuid.uuid4().hex
            self.user_id: str | None = user_id
            self.parent_id: str | None = parent_id

    class State:
        """Offline stub mirroring `homeassistant.core.State`."""

        def __init__(
            self,
            entity_id: str = "",
            state: str = "",
            attributes: Mapping[str, Any] | None = None,
            last_changed: datetime | None = None,
            last_updated: datetime | None = None,
            context: Context | None = None,
            last_reported: datetime | None = None,
        ) -> None:
            now = datetime.now(UTC)
            self.entity_id = entity_id
            self.state = str(state)
            self.attributes: dict[str, Any] = dict(attributes or {})
            self.last_changed = last_changed or now
            self.last_updated = last_updated or self.last_changed
            self.last_reported = last_reported or self.last_updated
            self.context = context or Context()

    class Event:
        """Offline stub mirroring `homeassistant.core.Event`."""

        def __init__(
            self,
            event_type: str = "",
            data: Mapping[str, Any] | None = None,
            context: Context | None = None,
        ) -> None:
            self.event_type = event_type
            self.data: dict[str, Any] = dict(data or {})
            self.context = context or Context()

    class SupportsResponse(StrEnum):
        """Offline stub mirroring `homeassistant.core.SupportsResponse`."""

        NONE = "none"
        OPTIONAL = "optional"
        ONLY = "only"

    class ServiceCall:
        """Offline stub mirroring `homeassistant.core.ServiceCall`."""

        def __init__(
            self,
            domain: str = "",
            service: str = "",
            data: Mapping[str, Any] | None = None,
            context: Context | None = None,
            *,
            return_response: bool = False,
        ) -> None:
            self.domain = domain
            self.service = service
            self.data: dict[str, Any] = dict(data or {})
            self.context: Context = context or Context()
            self.return_response: bool = bool(return_response)

    class HomeAssistant:
        """Lightweight offline stub class for `homeassistant.core.HomeAssistant`."""

    def callback(func: Callable[..., Any]) -> Callable[..., Any]:
        """No-op decorator stub for Home Assistant `@callback`."""
        return func

    core_mod.CALLBACK_TYPE = Callable[[], None]  # type: ignore[attr-defined]
    core_mod.Context = Context  # type: ignore[attr-defined]
    core_mod.Event = Event  # type: ignore[attr-defined]
    core_mod.HomeAssistant = HomeAssistant  # type: ignore[attr-defined]
    core_mod.ServiceCall = ServiceCall  # type: ignore[attr-defined]
    core_mod.ServiceResponse = dict[str, Any] | None  # type: ignore[attr-defined]
    core_mod.State = State  # type: ignore[attr-defined]
    core_mod.SupportsResponse = SupportsResponse  # type: ignore[attr-defined]
    core_mod.callback = callback  # type: ignore[attr-defined]


def _register_config_entries_stub() -> None:
    """Register `homeassistant.config_entries` stub classes."""
    ce_mod = _register_module("homeassistant.config_entries")

    class ConfigEntryState(StrEnum):
        LOADED = "loaded"
        NOT_LOADED = "not_loaded"
        SETUP_ERROR = "setup_error"
        SETUP_RETRY = "setup_retry"

    class ConfigEntry:
        """Offline stub mirroring `homeassistant.config_entries.ConfigEntry`."""

        def __class_getitem__(cls, item: Any) -> type:
            del item
            return cls

        def __init__(
            self,
            *,
            entry_id: str = "offline_entry",
            domain: str = "betonbatterij",
            title: str = "BetonBatterij",
            data: Mapping[str, Any] | None = None,
            options: Mapping[str, Any] | None = None,
            state: ConfigEntryState = ConfigEntryState.LOADED,
        ) -> None:
            self.entry_id = entry_id
            self.domain = domain
            self.title = title
            self.data: dict[str, Any] = dict(data or {})
            self.options: dict[str, Any] = dict(options or {})
            self.state = state
            self.runtime_data: Any = None

    class ConfigFlow:
        """Offline stub mirroring `homeassistant.config_entries.ConfigFlow`."""

        def __init_subclass__(cls, **kwargs: Any) -> None:
            del kwargs
            super().__init_subclass__()

        async def async_set_unique_id(self, unique_id: str | None = None) -> None:
            self._unique_id = unique_id

        def _abort_if_unique_id_configured(self) -> None:
            return None

        def async_abort(self, *, reason: str) -> dict[str, Any]:
            return {"type": "abort", "reason": reason}

        def async_create_entry(
            self,
            *,
            title: str,
            data: Mapping[str, Any],
            options: Mapping[str, Any] | None = None,
        ) -> dict[str, Any]:
            result: dict[str, Any] = {
                "type": "create_entry",
                "title": title,
                "data": dict(data),
            }
            if options is not None:
                result["options"] = dict(options)
            return result

        def async_show_form(
            self,
            *,
            step_id: str,
            data_schema: Any = None,
            errors: dict[str, str] | None = None,
            description_placeholders: Mapping[str, str] | None = None,
        ) -> dict[str, Any]:
            return {
                "type": "form",
                "step_id": step_id,
                "data_schema": data_schema,
                "errors": dict(errors or {}),
                "description_placeholders": dict(description_placeholders or {}),
            }

    class OptionsFlow:
        """Offline stub mirroring `homeassistant.config_entries.OptionsFlow`."""

        hass: Any = None
        config_entry: Any = None

        def async_show_menu(
            self,
            *,
            step_id: str,
            menu_options: Sequence[str] | Mapping[str, str],
            description_placeholders: Mapping[str, str] | None = None,
        ) -> dict[str, Any]:
            return {
                "type": "menu",
                "step_id": step_id,
                "menu_options": (
                    dict(menu_options)
                    if isinstance(menu_options, Mapping)
                    else list(menu_options)
                ),
                "description_placeholders": dict(description_placeholders or {}),
            }

        def async_show_form(
            self,
            *,
            step_id: str,
            data_schema: Any = None,
            errors: dict[str, str] | None = None,
            description_placeholders: Mapping[str, str] | None = None,
        ) -> dict[str, Any]:
            return {
                "type": "form",
                "step_id": step_id,
                "data_schema": data_schema,
                "errors": dict(errors or {}),
                "description_placeholders": dict(description_placeholders or {}),
            }

        def async_create_entry(
            self,
            *,
            title: str = "",
            data: Mapping[str, Any],
        ) -> dict[str, Any]:
            return {
                "type": "create_entry",
                "title": title,
                "data": dict(data),
            }

        def add_suggested_values_to_schema(
            self,
            data_schema: Any,
            suggested_values: Mapping[str, Any] | None,
        ) -> Any:
            del suggested_values
            return data_schema

    class OptionsFlowWithReload(OptionsFlow):
        """Offline stub mirroring `OptionsFlowWithReload`."""

    ce_mod.ConfigEntry = ConfigEntry  # type: ignore[attr-defined]
    ce_mod.ConfigEntryState = ConfigEntryState  # type: ignore[attr-defined]
    ce_mod.ConfigFlow = ConfigFlow  # type: ignore[attr-defined]
    ce_mod.ConfigFlowResult = dict[str, Any]  # type: ignore[attr-defined]
    ce_mod.OptionsFlow = OptionsFlow  # type: ignore[attr-defined]
    ce_mod.OptionsFlowWithReload = OptionsFlowWithReload  # type: ignore[attr-defined]


def _register_dt_stub() -> Callable[[], datetime]:
    """Register `homeassistant.util.dt` stub utilities."""
    dt_mod = _register_module("homeassistant.util.dt")

    def utcnow() -> datetime:
        return datetime.now(UTC)

    def as_local(dt_val: datetime) -> datetime:
        return dt_val

    def as_utc(dt_val: datetime) -> datetime:
        if dt_val.tzinfo is None:
            return dt_val.replace(tzinfo=UTC)
        return dt_val.astimezone(UTC)

    def parse_datetime(dt_str: str) -> datetime | None:
        text = dt_str.strip()
        if not text:
            return None
        iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            return datetime.fromisoformat(iso)
        except ValueError:
            return None

    dt_mod.utcnow = utcnow  # type: ignore[attr-defined]
    dt_mod.as_local = as_local  # type: ignore[attr-defined]
    dt_mod.as_utc = as_utc  # type: ignore[attr-defined]
    dt_mod.parse_datetime = parse_datetime  # type: ignore[attr-defined]
    return utcnow


def _register_event_stub(utcnow: Callable[[], datetime]) -> None:
    """Register `homeassistant.helpers.event` stub helpers."""
    event_mod = _register_module("homeassistant.helpers.event")

    def _noop_unsub(*args: Any, **kwargs: Any) -> Callable[[], None]:
        del args, kwargs
        return lambda: None

    def async_call_later(
        hass: Any,
        delay: float | timedelta,
        action: Callable[[datetime], Any],
    ) -> Callable[[], None]:
        """Cancellable offline stub mirroring `async_call_later`."""
        del hass
        delay_s = (
            delay.total_seconds()
            if isinstance(delay, timedelta)
            else max(0.0, float(delay))
        )
        cancelled = False
        handle: asyncio.TimerHandle | None = None

        def _fire() -> None:
            if cancelled:
                return
            result = action(utcnow())
            if inspect.iscoroutine(result):
                try:
                    task = asyncio.get_running_loop().create_task(result)
                except RuntimeError:
                    result.close()
                else:
                    _track_future(task)
            elif inspect.isawaitable(result):
                with contextlib.suppress(RuntimeError):
                    _track_future(asyncio.ensure_future(result))

        try:
            loop = asyncio.get_running_loop()
            handle = loop.call_later(delay_s, _fire)
        except RuntimeError:
            handle = None

        def _cancel() -> None:
            nonlocal cancelled
            cancelled = True
            if handle is not None:
                handle.cancel()

        return _cancel

    event_mod.async_call_later = async_call_later  # type: ignore[attr-defined]
    event_mod.async_track_state_change_event = _noop_unsub  # type: ignore[attr-defined]
    event_mod.async_track_time_change = _noop_unsub  # type: ignore[attr-defined]
    event_mod.async_track_time_interval = _noop_unsub  # type: ignore[attr-defined]
    event_mod.async_track_utc_time_change = _noop_unsub  # type: ignore[attr-defined]


def _register_storage_stub() -> None:
    """Register `homeassistant.helpers.storage` strict JSON `Store` stub."""
    storage_mod = _register_module("homeassistant.helpers.storage")

    class Store:
        """In-memory `Store` enforcing `json.dumps(..., allow_nan=False)`."""

        def __class_getitem__(cls, item: Any) -> type:
            del item
            return cls

        def __init__(
            self,
            hass: Any = None,
            version: int = 1,
            key: str = "",
            *,
            private: bool | None = None,
            atomic_writes: bool = False,
            encoder: Any = None,
            minor_version: int = 1,
            read_only: bool = False,
            serialize_in_event_loop: bool = True,
        ) -> None:
            del private, read_only
            self.hass = hass
            self.version = int(version)
            self.minor_version = int(minor_version)
            self.key = str(key)
            self.atomic_writes = bool(atomic_writes)
            self.serialize_in_event_loop = bool(serialize_in_event_loop)
            self._encoder = encoder
            self.saved_data: Any = None
            self.saved_version: int | None = None
            self.saved_minor_version: int = 1
            self._delay_handle: asyncio.TimerHandle | None = None
            self._pending_data_func: Callable[[], Any] | None = None

        def _cancel_delayed_save(self) -> None:
            if self._delay_handle is not None:
                self._delay_handle.cancel()
                self._delay_handle = None
            self._pending_data_func = None

        def _store_validated(self, data: Any) -> None:
            encoded = json.dumps(data, cls=self._encoder, allow_nan=False)
            self.saved_data = json.loads(encoded)
            self.saved_version = self.version
            self.saved_minor_version = self.minor_version

        def _execute_delayed_save(self) -> None:
            data_func = self._pending_data_func
            self._delay_handle = None
            self._pending_data_func = None
            if data_func is not None:
                self._store_validated(data_func())

        async def _async_migrate_func(
            self,
            old_major_version: int,
            old_minor_version: int,
            old_data: Any,
        ) -> Any:
            del old_major_version, old_minor_version, old_data
            raise NotImplementedError

        async def async_load(self) -> Any:
            if self.saved_data is None:
                return None
            if self.saved_version is not None and (
                self.saved_version,
                self.saved_minor_version,
            ) < (self.version, self.minor_version):
                migrated = await self._async_migrate_func(
                    self.saved_version,
                    self.saved_minor_version,
                    self.saved_data,
                )
                await self.async_save(migrated)
                return self.saved_data
            return self.saved_data

        async def async_save(self, data: Any) -> None:
            self._cancel_delayed_save()
            self._store_validated(data)

        def async_delay_save(
            self,
            data_func: Callable[[], Any],
            delay: float = 0.0,
        ) -> None:
            """Schedule a debounced in-memory save."""
            self._cancel_delayed_save()
            self._pending_data_func = data_func
            delay_s = max(0.0, float(delay))
            if delay_s <= 0.0:
                self._execute_delayed_save()
                return
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._delay_handle = loop.call_later(delay_s, self._execute_delayed_save)

        async def async_remove(self) -> None:
            self._cancel_delayed_save()
            self.saved_data = None
            self.saved_version = None

    storage_mod.Store = Store  # type: ignore[attr-defined]


def _build_data_update_coordinator_cls() -> type[Any]:
    """Build the offline `DataUpdateCoordinator` stub class."""

    class DataUpdateCoordinator:
        """Offline stub mirroring `DataUpdateCoordinator`."""

        def __class_getitem__(cls, item: Any) -> type:
            del item
            return cls

        def __init__(
            self,
            hass: Any,
            logger: logging.Logger,
            *,
            name: str,
            config_entry: Any = None,
            update_interval: Any = None,
            always_update: bool = True,
        ) -> None:
            self.hass = hass
            self.logger = logger
            self.name = name
            self.config_entry = config_entry
            self.update_interval = update_interval
            self.always_update = always_update
            self.data: Any = None
            self.last_update_success: bool = True
            self._listeners: list[Callable[[], None]] = []
            self._setup_done: bool = False

        def async_add_listener(
            self, update_callback: Callable[[], None], context: Any = None
        ) -> Callable[[], None]:
            del context
            self._listeners.append(update_callback)

            def _remove() -> None:
                if update_callback in self._listeners:
                    self._listeners.remove(update_callback)

            return _remove

        def async_set_updated_data(self, data: Any) -> None:
            if not self.always_update and data == self.data:
                return
            self.data = data
            self.last_update_success = True
            for listener in list(self._listeners):
                listener()

        async def _async_setup(self) -> None:
            return None

        async def _async_update_data(self) -> Any:
            return self.data

        async def async_config_entry_first_refresh(self) -> None:
            if not self._setup_done:
                await self._async_setup()
                self._setup_done = True
            self.data = await self._async_update_data()

        async def async_refresh(self) -> None:
            self.data = await self._async_update_data()

        async def async_request_refresh(self) -> None:
            await self.async_refresh()

    return DataUpdateCoordinator


def _register_coordinator_stub(ha_error_cls: type[Exception]) -> None:
    """Register `homeassistant.helpers.update_coordinator` stub classes."""
    coord_mod = _register_module("homeassistant.helpers.update_coordinator")

    class UpdateFailed(ha_error_cls):  # type: ignore[misc,valid-type]
        """Offline stub for `UpdateFailed`."""

    class CoordinatorEntity:
        """Offline stub mirroring `CoordinatorEntity`."""

        def __class_getitem__(cls, item: Any) -> type:
            del item
            return cls

        def __init__(self, coordinator: Any) -> None:
            self.coordinator = coordinator

        @property
        def available(self) -> bool:
            return bool(getattr(self.coordinator, "last_update_success", True))

        async def async_added_to_hass(self) -> None:
            return None

        def _handle_coordinator_update(self) -> None:
            if hasattr(self, "async_write_ha_state"):
                self.async_write_ha_state()

    coord_mod.CoordinatorEntity = CoordinatorEntity  # type: ignore[attr-defined]
    coord_mod.DataUpdateCoordinator = _build_data_update_coordinator_cls()  # type: ignore[attr-defined]
    coord_mod.UpdateFailed = UpdateFailed  # type: ignore[attr-defined]


def _register_entity_and_restore_stubs(
    entity_category_cls: type[StrEnum],
) -> tuple[type[Any], type[Any], type[Any]]:
    """Register `restore_state`, `entity`, and `entity_platform` stubs."""
    restore_mod = _register_module("homeassistant.helpers.restore_state")
    entity_mod = _register_module("homeassistant.helpers.entity")
    ep_mod = _register_module("homeassistant.helpers.entity_platform")

    class RestoreEntity:
        """Offline stub mirroring `RestoreEntity`."""

        async def async_added_to_hass(self) -> None:
            return None

        async def async_get_last_state(self) -> Any:
            return None

    restore_mod.RestoreEntity = RestoreEntity  # type: ignore[attr-defined]

    class DeviceInfo(dict[str, Any]):
        """Offline dict stub mirroring `DeviceInfo`."""

    @dataclass(frozen=True, kw_only=True)
    class EntityDescription:
        key: str
        device_class: Any = None
        entity_category: Any = None
        entity_registry_enabled_default: bool = True
        entity_registry_visible_default: bool = True
        force_update: bool = False
        icon: str | None = None
        has_entity_name: bool = False
        name: str | None = None
        translation_key: str | None = None
        translation_placeholders: Mapping[str, str] | None = None
        unit_of_measurement: str | None = None

    del entity_category_cls

    class Entity:
        """Common base class for offline platform entity stubs."""

        entity_id: str | None = None
        _attr_unique_id: str | None = None
        _attr_device_info: Any = None
        _attr_extra_state_attributes: dict[str, Any] | None = None
        _attr_has_entity_name: bool = False
        _attr_translation_key: str | None = None
        _attr_entity_category: Any = None
        _attr_icon: str | None = None
        _attr_name: str | None = None
        _unrecorded_attributes: frozenset[str] = frozenset()

        @property
        def unique_id(self) -> str | None:
            return self._attr_unique_id

        @property
        def device_info(self) -> Any:
            return self._attr_device_info

        @property
        def extra_state_attributes(self) -> dict[str, Any] | None:
            return self._attr_extra_state_attributes

        @property
        def has_entity_name(self) -> bool:
            return self._attr_has_entity_name

        @property
        def translation_key(self) -> str | None:
            if self._attr_translation_key is not None:
                return self._attr_translation_key
            desc = getattr(self, "entity_description", None)
            return getattr(desc, "translation_key", None)

        def async_write_ha_state(self) -> None:
            return None

    entity_mod.DeviceInfo = DeviceInfo  # type: ignore[attr-defined]
    entity_mod.Entity = Entity  # type: ignore[attr-defined]
    entity_mod.EntityDescription = EntityDescription  # type: ignore[attr-defined]

    ep_mod.AddEntitiesCallback = Callable[[Iterable[Any], bool], None]  # type: ignore[attr-defined]
    ep_mod.AddConfigEntryEntitiesCallback = Callable[[Iterable[Any], bool], None]  # type: ignore[attr-defined]
    return Entity, EntityDescription, DeviceInfo


def _register_registry_stubs(device_info_cls: type[Any]) -> None:
    """Register `device_registry` and `issue_registry` stub helpers."""
    devreg_mod = _register_module("homeassistant.helpers.device_registry")
    issreg_mod = _register_module("homeassistant.helpers.issue_registry")

    class DeviceEntry(SimpleNamespace):
        """Offline stub mirroring Home Assistant `DeviceEntry`."""

        id: str
        config_entry_id: str | None = None

    class DeviceRegistry:
        """In-memory stub mirroring Home Assistant `DeviceRegistry`."""

        def __init__(self) -> None:
            self.devices: dict[tuple[str, str], DeviceEntry] = {}

        def async_get_or_create(self, **kwargs: Any) -> DeviceEntry:
            identifiers = [tuple(ident) for ident in kwargs.get("identifiers", ())]
            existing_id: str | None = None
            for ident in identifiers:
                existing = self.devices.get(ident)
                if existing is not None and isinstance(existing.id, str):
                    existing_id = existing.id
                    break
            device_id = existing_id or f"dev_{len(self.devices) + 1}"
            record = DeviceEntry(id=device_id, **kwargs)
            for ident in identifiers:
                self.devices[ident] = record
            return record

        def async_get_device(
            self,
            identifiers: Iterable[tuple[str, str]] | None = None,
        ) -> DeviceEntry | None:
            if not identifiers:
                return None
            for ident in identifiers:
                found = self.devices.get(tuple(ident))
                if found is not None:
                    return found
            return None

    dev_reg_fallback: dict[int, DeviceRegistry] = {}

    def _get_device_registry(hass: Any) -> DeviceRegistry:
        return _get_or_attach_registry(
            hass, "_bb_offline_device_registry", DeviceRegistry, dev_reg_fallback
        )

    def _get_device_id_by_identifier(
        hass: Any,
        identifier: tuple[str, str],
        *,
        config_entry_id: str | None = None,
    ) -> str | None:
        registry = _get_device_registry(hass)
        entry = registry.async_get_device(identifiers={tuple(identifier)})
        if entry is None:
            return None
        if config_entry_id is not None and entry.config_entry_id not in (
            None,
            config_entry_id,
        ):
            return None
        raw_id = entry.id
        return raw_id if isinstance(raw_id, str) and raw_id else None

    devreg_mod.DeviceEntry = DeviceEntry  # type: ignore[attr-defined]
    devreg_mod.DeviceInfo = device_info_cls  # type: ignore[attr-defined]
    devreg_mod.DeviceRegistry = DeviceRegistry  # type: ignore[attr-defined]
    devreg_mod.async_get = _get_device_registry  # type: ignore[attr-defined]
    devreg_mod.async_get_device_id_by_identifier = (  # type: ignore[attr-defined]
        _get_device_id_by_identifier
    )

    class IssueSeverity(StrEnum):
        WARNING = "warning"
        ERROR = "error"
        CRITICAL = "critical"

    @dataclass(slots=True)
    class IssueEntry:
        domain: str
        issue_id: str
        severity: IssueSeverity
        translation_key: str
        translation_placeholders: dict[str, str] | None = None
        is_fixable: bool = False
        is_persistent: bool = False
        learn_more_url: str | None = None
        data: dict[str, Any] | None = None

    class IssueRegistry:
        """In-memory stub mirroring Home Assistant `IssueRegistry`."""

        def __init__(self) -> None:
            self.issues: dict[tuple[str, str], IssueEntry] = {}

    issue_reg_fallback: dict[int, IssueRegistry] = {}

    def _get_issue_registry(hass: Any) -> IssueRegistry:
        return _get_or_attach_registry(
            hass, "_bb_offline_issue_registry", IssueRegistry, issue_reg_fallback
        )

    def async_create_issue(
        hass: Any,
        domain: str,
        issue_id: str,
        *,
        breaks_in_ha_version: str | None = None,
        data: dict[str, Any] | None = None,
        is_fixable: bool = False,
        is_persistent: bool = False,
        issue_domain: str | None = None,
        learn_more_url: str | None = None,
        severity: IssueSeverity = IssueSeverity.WARNING,
        translation_key: str = "",
        translation_placeholders: dict[str, str] | None = None,
    ) -> None:
        del breaks_in_ha_version, issue_domain
        reg = _get_issue_registry(hass)
        reg.issues[(domain, issue_id)] = IssueEntry(
            domain=domain,
            issue_id=issue_id,
            severity=severity,
            translation_key=translation_key,
            translation_placeholders=(
                dict(translation_placeholders)
                if translation_placeholders is not None
                else None
            ),
            is_fixable=is_fixable,
            is_persistent=is_persistent,
            learn_more_url=learn_more_url,
            data=dict(data) if data is not None else None,
        )

    def async_delete_issue(hass: Any, domain: str, issue_id: str) -> None:
        reg = _get_issue_registry(hass)
        reg.issues.pop((domain, issue_id), None)

    issreg_mod.IssueSeverity = IssueSeverity  # type: ignore[attr-defined]
    issreg_mod.IssueEntry = IssueEntry  # type: ignore[attr-defined]
    issreg_mod.IssueRegistry = IssueRegistry  # type: ignore[attr-defined]
    issreg_mod.async_get = _get_issue_registry  # type: ignore[attr-defined]
    issreg_mod.async_create_issue = async_create_issue  # type: ignore[attr-defined]
    issreg_mod.async_delete_issue = async_delete_issue  # type: ignore[attr-defined]


def _register_selector_stub() -> None:
    """Register `homeassistant.helpers.selector` stub classes."""
    sel_mod = _register_module("homeassistant.helpers.selector")

    class SelectSelectorMode(StrEnum):
        DROPDOWN = "dropdown"
        LIST = "list"

    class NumberSelectorMode(StrEnum):
        BOX = "box"
        SLIDER = "slider"

    class TextSelectorType(StrEnum):
        TEXT = "text"

    class _SelectorConfig(dict[str, Any]):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    def _vol_invalid(msg: str) -> Exception:
        vol_mod = sys.modules.get("voluptuous")
        invalid_cls = getattr(vol_mod, "Invalid", ValueError)
        return invalid_cls(msg)

    class SelectSelector:
        def __init__(self, config: Mapping[str, Any]) -> None:
            self.config = dict(config)

        def __call__(self, val: Any) -> Any:
            opts = self.config.get("options")
            if opts is not None and val not in opts:
                raise _vol_invalid(f"Value {val!r} not in {opts!r}")
            return val

    class EntitySelector:
        def __init__(self, config: Mapping[str, Any]) -> None:
            self.config = dict(config)

        def __call__(self, val: Any) -> Any:
            if val is None or isinstance(val, str):
                return val
            raise _vol_invalid(f"Expected entity_id str or None, got {val!r}")

    class NumberSelector:
        def __init__(self, config: Mapping[str, Any]) -> None:
            self.config = dict(config)

        def __call__(self, val: Any) -> Any:
            if val is None:
                return None
            num = float(val)
            min_v = self.config.get("min")
            max_v = self.config.get("max")
            if min_v is not None and num < float(min_v):
                raise _vol_invalid(f"Value {num} < {min_v}")
            if max_v is not None and num > float(max_v):
                raise _vol_invalid(f"Value {num} > {max_v}")
            return num

    class BooleanSelector:
        def __init__(self, config: Mapping[str, Any] | None = None) -> None:
            self.config = dict(config or {})

        def __call__(self, val: Any) -> bool:
            return bool(val)

    class TextSelector:
        def __init__(self, config: Mapping[str, Any] | None = None) -> None:
            self.config = dict(config or {})

        def __call__(self, val: Any) -> str:
            return str(val)

    sel_mod.SelectSelector = SelectSelector  # type: ignore[attr-defined]
    sel_mod.SelectSelectorConfig = _SelectorConfig  # type: ignore[attr-defined]
    sel_mod.SelectSelectorMode = SelectSelectorMode  # type: ignore[attr-defined]
    sel_mod.EntitySelector = EntitySelector  # type: ignore[attr-defined]
    sel_mod.EntitySelectorConfig = _SelectorConfig  # type: ignore[attr-defined]
    sel_mod.NumberSelector = NumberSelector  # type: ignore[attr-defined]
    sel_mod.NumberSelectorConfig = _SelectorConfig  # type: ignore[attr-defined]
    sel_mod.NumberSelectorMode = NumberSelectorMode  # type: ignore[attr-defined]
    sel_mod.BooleanSelector = BooleanSelector  # type: ignore[attr-defined]
    sel_mod.BooleanSelectorConfig = _SelectorConfig  # type: ignore[attr-defined]
    sel_mod.TextSelector = TextSelector  # type: ignore[attr-defined]
    sel_mod.TextSelectorConfig = _SelectorConfig  # type: ignore[attr-defined]
    sel_mod.TextSelectorType = TextSelectorType  # type: ignore[attr-defined]


def _register_sensor_switch_button_stubs(
    entity_cls: type[Any],
    entity_desc_cls: type[Any],
) -> None:
    """Register `sensor`, `switch`, and `button` component stubs."""
    sensor_mod = _register_module("homeassistant.components.sensor")
    switch_mod = _register_module("homeassistant.components.switch")
    button_mod = _register_module("homeassistant.components.button")

    class SensorDeviceClass(StrEnum):
        BATTERY = "battery"
        DURATION = "duration"
        ENERGY = "energy"
        ENUM = "enum"
        FREQUENCY = "frequency"
        HUMIDITY = "humidity"
        MONETARY = "monetary"
        POWER = "power"
        TEMPERATURE = "temperature"
        TIMESTAMP = "timestamp"
        VOLUME_FLOW_RATE = "volume_flow_rate"

    class SensorStateClass(StrEnum):
        MEASUREMENT = "measurement"
        TOTAL = "total"
        TOTAL_INCREASING = "total_increasing"

    @dataclass(frozen=True, kw_only=True)
    class SensorEntityDescription(entity_desc_cls):  # type: ignore[misc,valid-type]
        device_class: SensorDeviceClass | None = None
        last_reset: datetime | None = None
        native_unit_of_measurement: str | None = None
        options: list[str] | None = None
        state_class: SensorStateClass | str | None = None
        suggested_display_precision: int | None = None
        suggested_unit_of_measurement: str | None = None

    class SensorEntity(entity_cls):  # type: ignore[misc,valid-type]
        entity_description: SensorEntityDescription
        _attr_native_value: Any = None
        _attr_native_unit_of_measurement: str | None = None
        _attr_state_class: SensorStateClass | str | None = None
        _attr_device_class: SensorDeviceClass | None = None

        @property
        def native_value(self) -> Any:
            return self._attr_native_value

    sensor_mod.SensorDeviceClass = SensorDeviceClass  # type: ignore[attr-defined]
    sensor_mod.SensorStateClass = SensorStateClass  # type: ignore[attr-defined]
    sensor_mod.SensorEntityDescription = SensorEntityDescription  # type: ignore[attr-defined]
    sensor_mod.SensorEntity = SensorEntity  # type: ignore[attr-defined]

    class SwitchDeviceClass(StrEnum):
        OUTLET = "outlet"
        SWITCH = "switch"

    @dataclass(frozen=True, kw_only=True)
    class SwitchEntityDescription(entity_desc_cls):  # type: ignore[misc,valid-type]
        device_class: SwitchDeviceClass | None = None

    class SwitchEntity(entity_cls):  # type: ignore[misc,valid-type]
        entity_description: SwitchEntityDescription
        _attr_is_on: bool | None = None

        @property
        def is_on(self) -> bool | None:
            return self._attr_is_on

    switch_mod.SwitchDeviceClass = SwitchDeviceClass  # type: ignore[attr-defined]
    switch_mod.SwitchEntityDescription = SwitchEntityDescription  # type: ignore[attr-defined]
    switch_mod.SwitchEntity = SwitchEntity  # type: ignore[attr-defined]

    class ButtonDeviceClass(StrEnum):
        IDENTIFY = "identify"
        RESTART = "restart"
        UPDATE = "update"

    @dataclass(frozen=True, kw_only=True)
    class ButtonEntityDescription(entity_desc_cls):  # type: ignore[misc,valid-type]
        device_class: ButtonDeviceClass | None = None

    class ButtonEntity(entity_cls):  # type: ignore[misc,valid-type]
        entity_description: ButtonEntityDescription

    button_mod.ButtonDeviceClass = ButtonDeviceClass  # type: ignore[attr-defined]
    button_mod.ButtonEntityDescription = ButtonEntityDescription  # type: ignore[attr-defined]
    button_mod.ButtonEntity = ButtonEntity  # type: ignore[attr-defined]


def _register_climate_number_select_stubs(
    entity_cls: type[Any],
    entity_desc_cls: type[Any],
    unit_temp_cls: type[StrEnum],
) -> None:
    """Register `climate`, `number`, and `select` component stubs."""
    climate_mod = _register_module("homeassistant.components.climate")
    number_mod = _register_module("homeassistant.components.number")
    select_mod = _register_module("homeassistant.components.select")

    class ClimateEntityFeature(IntFlag):
        TARGET_TEMPERATURE = 1
        TARGET_TEMPERATURE_RANGE = 2
        TARGET_HUMIDITY = 4
        FAN_MODE = 8
        PRESET_MODE = 16
        SWING_MODE = 32
        AUX_HEAT = 64
        TURN_OFF = 128
        TURN_ON = 256

    class HVACAction(StrEnum):
        OFF = "off"
        HEATING = "heating"
        PREHEATING = "preheating"
        COOLING = "cooling"
        DRYING = "drying"
        IDLE = "idle"
        FAN = "fan"

    class HVACMode(StrEnum):
        OFF = "off"
        HEAT = "heat"
        COOL = "cool"
        HEAT_COOL = "heat_cool"
        AUTO = "auto"
        DRY = "dry"
        FAN_ONLY = "fan_only"

    class ClimateEntity(entity_cls):  # type: ignore[misc,valid-type]
        _attr_hvac_mode: HVACMode | None = None
        _attr_hvac_modes: Sequence[HVACMode] = ()
        _attr_hvac_action: HVACAction | None = None
        _attr_native_current_temperature: float | None = None
        _attr_native_target_temperature: float | None = None
        _attr_preset_mode: str | None = None
        _attr_preset_modes: Sequence[str] | None = None
        _attr_supported_features: ClimateEntityFeature = ClimateEntityFeature(0)
        _attr_native_temperature_unit: str = str(unit_temp_cls["CELSIUS"])
        _attr_min_temp: float = 15.0
        _attr_max_temp: float = 24.0
        _attr_target_temperature_step: float = 0.5

        @property
        def hvac_mode(self) -> HVACMode | None:
            return self._attr_hvac_mode

        @property
        def hvac_modes(self) -> list[HVACMode]:
            if isinstance(self._attr_hvac_modes, list):
                return self._attr_hvac_modes
            return list(self._attr_hvac_modes)

        @property
        def hvac_action(self) -> HVACAction | None:
            return self._attr_hvac_action

        @property
        def native_temperature_unit(self) -> str:
            return self._attr_native_temperature_unit

        @property
        def temperature_unit(self) -> str:
            return self.native_temperature_unit

        @property
        def native_current_temperature(self) -> float | None:
            return self._attr_native_current_temperature

        @property
        def current_temperature(self) -> float | None:
            return self.native_current_temperature

        @property
        def native_target_temperature(self) -> float | None:
            return self._attr_native_target_temperature

        @property
        def target_temperature(self) -> float | None:
            return self.native_target_temperature

        @property
        def preset_mode(self) -> str | None:
            return self._attr_preset_mode

        @property
        def preset_modes(self) -> list[str] | None:
            if self._attr_preset_modes is None:
                return None
            if isinstance(self._attr_preset_modes, list):
                return self._attr_preset_modes
            return list(self._attr_preset_modes)

        @property
        def supported_features(self) -> ClimateEntityFeature:
            return self._attr_supported_features

    climate_mod.ClimateEntity = ClimateEntity  # type: ignore[attr-defined]
    climate_mod.ClimateEntityFeature = ClimateEntityFeature  # type: ignore[attr-defined]
    climate_mod.HVACAction = HVACAction  # type: ignore[attr-defined]
    climate_mod.HVACMode = HVACMode  # type: ignore[attr-defined]

    class NumberDeviceClass(StrEnum):
        TEMPERATURE = "temperature"
        MONETARY = "monetary"

    class NumberMode(StrEnum):
        AUTO = "auto"
        BOX = "box"
        SLIDER = "slider"

    @dataclass(frozen=True, kw_only=True)
    class NumberEntityDescription(entity_desc_cls):  # type: ignore[misc,valid-type]
        device_class: NumberDeviceClass | None = None
        native_max_value: float | None = None
        native_min_value: float | None = None
        native_step: float | None = None
        native_unit_of_measurement: str | None = None
        mode: NumberMode = NumberMode.AUTO

    class NumberEntity(entity_cls):  # type: ignore[misc,valid-type]
        entity_description: NumberEntityDescription
        _attr_native_value: float | None = None
        _attr_native_min_value: float = 0.0
        _attr_native_max_value: float = 100.0
        _attr_native_step: float = 1.0
        _attr_mode: NumberMode = NumberMode.AUTO

        @property
        def native_value(self) -> float | None:
            return self._attr_native_value

    number_mod.NumberDeviceClass = NumberDeviceClass  # type: ignore[attr-defined]
    number_mod.NumberMode = NumberMode  # type: ignore[attr-defined]
    number_mod.NumberEntityDescription = NumberEntityDescription  # type: ignore[attr-defined]
    number_mod.NumberEntity = NumberEntity  # type: ignore[attr-defined]

    @dataclass(frozen=True, kw_only=True)
    class SelectEntityDescription(entity_desc_cls):  # type: ignore[misc,valid-type]
        options: list[str] | None = None

    class SelectEntity(entity_cls):  # type: ignore[misc,valid-type]
        entity_description: SelectEntityDescription
        _attr_current_option: str | None = None
        _attr_options: Sequence[str] = ()

        @property
        def current_option(self) -> str | None:
            return self._attr_current_option

        @property
        def options(self) -> list[str]:
            if isinstance(self._attr_options, list):
                return self._attr_options
            return list(self._attr_options)

    select_mod.SelectEntityDescription = SelectEntityDescription  # type: ignore[attr-defined]
    select_mod.SelectEntity = SelectEntity  # type: ignore[attr-defined]


def _register_datetime_binsen_stubs(
    entity_cls: type[Any],
    entity_desc_cls: type[Any],
) -> None:
    """Register `datetime` and `binary_sensor` component stubs."""
    datetime_mod = _register_module("homeassistant.components.datetime")
    binsen_mod = _register_module("homeassistant.components.binary_sensor")

    @dataclass(frozen=True, kw_only=True)
    class DateTimeEntityDescription(entity_desc_cls):  # type: ignore[misc,valid-type]
        pass

    class DateTimeEntity(entity_cls):  # type: ignore[misc,valid-type]
        entity_description: DateTimeEntityDescription
        _attr_native_value: datetime | None = None

        @property
        def native_value(self) -> datetime | None:
            return self._attr_native_value

    datetime_mod.DateTimeEntityDescription = DateTimeEntityDescription  # type: ignore[attr-defined]
    datetime_mod.DateTimeEntity = DateTimeEntity  # type: ignore[attr-defined]

    class BinarySensorDeviceClass(StrEnum):
        COLD = "cold"
        CONNECTIVITY = "connectivity"
        HEAT = "heat"
        OCCUPANCY = "occupancy"
        POWER = "power"
        PROBLEM = "problem"
        RUNNING = "running"
        SAFETY = "safety"

    @dataclass(frozen=True, kw_only=True)
    class BinarySensorEntityDescription(entity_desc_cls):  # type: ignore[misc,valid-type]
        device_class: BinarySensorDeviceClass | None = None

    class BinarySensorEntity(entity_cls):  # type: ignore[misc,valid-type]
        entity_description: BinarySensorEntityDescription
        _attr_is_on: bool | None = None

        @property
        def is_on(self) -> bool | None:
            return self._attr_is_on

    binsen_mod.BinarySensorDeviceClass = BinarySensorDeviceClass  # type: ignore[attr-defined]
    binsen_mod.BinarySensorEntityDescription = BinarySensorEntityDescription  # type: ignore[attr-defined]
    binsen_mod.BinarySensorEntity = BinarySensorEntity  # type: ignore[attr-defined]


def _register_diagnostics_and_recorder_stubs() -> None:
    """Register `diagnostics` and `recorder` (+ history/statistics) stubs."""
    diag_mod = _register_module("homeassistant.components.diagnostics")
    rec_mod = _register_module("homeassistant.components.recorder", is_package=True)
    rec_hist_mod = _register_module("homeassistant.components.recorder.history")
    rec_stat_mod = _register_module("homeassistant.components.recorder.statistics")

    redacted_sentinel = "**REDACTED**"

    def async_redact_data(data: Any, to_redact: Iterable[Any]) -> Any:
        redact_keys = {str(k) for k in to_redact}
        if isinstance(data, Mapping):
            return {
                k: (
                    redacted_sentinel
                    if str(k) in redact_keys
                    else async_redact_data(v, redact_keys)
                )
                for k, v in data.items()
            }
        if isinstance(data, list):
            return [async_redact_data(item, redact_keys) for item in data]
        return data

    diag_mod.REDACTED = redacted_sentinel  # type: ignore[attr-defined]
    diag_mod.async_redact_data = async_redact_data  # type: ignore[attr-defined]

    class _OfflineRecorder:
        async def async_add_executor_job(
            self, func: Callable[..., Any], *args: Any
        ) -> Any:
            return func(*args)

    def get_instance(hass: Any) -> _OfflineRecorder:
        del hass
        return _OfflineRecorder()

    def state_changes_during_period(*args: Any, **kwargs: Any) -> dict[str, list[Any]]:
        del args, kwargs
        return {}

    def statistics_during_period(*args: Any, **kwargs: Any) -> dict[str, list[Any]]:
        del args, kwargs
        return {}

    rec_hist_mod.state_changes_during_period = state_changes_during_period  # type: ignore[attr-defined]
    rec_stat_mod.statistics_during_period = statistics_during_period  # type: ignore[attr-defined]
    rec_mod.get_instance = get_instance  # type: ignore[attr-defined]
    rec_mod.history = rec_hist_mod  # type: ignore[attr-defined]
    rec_mod.statistics = rec_stat_mod  # type: ignore[attr-defined]


def _register_service_cv_and_typing_stubs() -> None:
    """Register `config_validation`, `service`, and `typing` helper stubs."""
    cv_mod = _register_module("homeassistant.helpers.config_validation")
    svc_mod = _register_module("homeassistant.helpers.service")
    typing_mod = _register_module("homeassistant.helpers.typing")

    def _vol_invalid(msg: str) -> Exception:
        vol_mod = sys.modules.get("voluptuous")
        invalid_cls = getattr(vol_mod, "Invalid", ValueError)
        return invalid_cls(msg)

    def boolean(value: Any) -> bool:
        """Validate and coerce a boolean value like HA `cv.boolean`."""
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in ("1", "true", "yes", "on", "enable"):
                return True
            if norm in ("0", "false", "no", "off", "disable"):
                return False
            raise _vol_invalid(f"invalid boolean value {value!r}")
        if isinstance(value, (int, float)):
            return bool(value)
        raise _vol_invalid(f"invalid boolean value {value!r}")

    def config_entry_only_config_schema(domain: str) -> Callable[[Any], Any]:
        """Return a schema validator mirroring HA's config-entry-only schema."""

        def _validate(config: Any) -> Any:
            if isinstance(config, Mapping) and domain in config:
                raise _vol_invalid(f"{domain} only supports config entries")
            return config

        _validate.__name__ = f"config_entry_only_{domain}"
        return _validate

    def async_register_admin_service(
        hass: Any,
        domain: str,
        service: str,
        service_func: Callable[..., Any],
        schema: Any = None,
        supports_response: Any = None,
        *,
        description_placeholders: Mapping[str, str] | None = None,
    ) -> None:
        """Register an admin-only service mirroring HA's helper."""
        core_mod = sys.modules["homeassistant.core"]
        exc_mod = sys.modules["homeassistant.exceptions"]
        resolved_sr = (
            supports_response
            if supports_response is not None
            else core_mod.SupportsResponse.NONE
        )

        async def _admin_wrapper(call: Any) -> Any:
            ctx = getattr(call, "context", None)
            user_id = getattr(ctx, "user_id", None)
            auth = getattr(hass, "auth", None)
            if user_id is not None and auth is not None:
                user = await auth.async_get_user(user_id)
                if user is None or not getattr(user, "is_admin", False):
                    raise exc_mod.Unauthorized(
                        f"Admin privileges required for {domain}.{service}"
                    )
            result = service_func(call)
            if inspect.isawaitable(result):
                return await result
            return result

        hass.services.async_register(
            domain,
            service,
            _admin_wrapper,
            schema=schema,
            supports_response=resolved_sr,
            description_placeholders=description_placeholders,
        )

    def positive_int(value: Any) -> int:
        """Validate and coerce a non-negative integer like HA `cv.positive_int`."""
        try:
            ival = int(value)
        except (TypeError, ValueError) as err:
            raise _vol_invalid(f"expected int for {value!r}") from err
        if ival < 0:
            raise _vol_invalid(f"value must be at least 0, got {ival}")
        return ival

    cv_mod.boolean = boolean  # type: ignore[attr-defined]
    cv_mod.positive_int = positive_int  # type: ignore[attr-defined]
    cv_mod.config_entry_only_config_schema = (  # type: ignore[attr-defined]
        config_entry_only_config_schema
    )
    svc_mod.async_register_admin_service = async_register_admin_service  # type: ignore[attr-defined]
    typing_mod.ConfigType = dict[str, Any]  # type: ignore[attr-defined]


def _install_homeassistant_stubs() -> None:
    """Register minimal, behaviorally accurate Home Assistant stubs."""
    _register_module("homeassistant", is_package=True)
    entity_category_cls, unit_temp_cls = _register_const_stub()
    _register_core_stub()
    ha_error_cls = _register_exceptions_stub()
    _register_config_entries_stub()
    _register_module("homeassistant.util", is_package=True)
    utcnow = _register_dt_stub()
    _register_module("homeassistant.helpers", is_package=True)
    _register_event_stub(utcnow)
    _register_storage_stub()
    _register_coordinator_stub(ha_error_cls)
    entity_cls, entity_desc_cls, device_info_cls = _register_entity_and_restore_stubs(
        entity_category_cls
    )
    _register_registry_stubs(device_info_cls)
    _register_selector_stub()
    _register_service_cv_and_typing_stubs()
    _register_module("homeassistant.components", is_package=True)
    _register_sensor_switch_button_stubs(entity_cls, entity_desc_cls)
    _register_climate_number_select_stubs(entity_cls, entity_desc_cls, unit_temp_cls)
    _register_datetime_binsen_stubs(entity_cls, entity_desc_cls)
    _register_diagnostics_and_recorder_stubs()


def _register_voluptuous_value_validators(
    vol_mod: ModuleType, invalid_cls: type[Exception]
) -> None:
    """Attach `Coerce`, `Range`, and `In` validators to `vol_mod`."""

    def vol_coerce(target_type: type[Any]) -> Callable[[Any], Any]:
        def _apply(val: Any) -> Any:
            try:
                return target_type(val)
            except (TypeError, ValueError) as err:
                raise invalid_cls(f"Cannot coerce {val!r} to {target_type}") from err

        return _apply

    def vol_range(
        min: float | int | None = None,
        max: float | int | None = None,
    ) -> Callable[[Any], Any]:
        def _apply(val: Any) -> Any:
            if min is not None and val < min:
                raise invalid_cls(f"Value {val!r} < min {min!r}")
            if max is not None and val > max:
                raise invalid_cls(f"Value {val!r} > max {max!r}")
            return val

        return _apply

    def vol_in(container: Sequence[Any]) -> Callable[[Any], Any]:
        allowed = tuple(container)

        def _apply(val: Any) -> Any:
            if val not in allowed:
                raise invalid_cls(f"Value {val!r} not in {allowed!r}")
            return val

        return _apply

    vol_mod.Coerce = vol_coerce  # type: ignore[attr-defined]
    vol_mod.Range = vol_range  # type: ignore[attr-defined]
    vol_mod.In = vol_in  # type: ignore[attr-defined]


def _register_voluptuous_composite_validators(
    vol_mod: ModuleType, invalid_cls: type[Exception]
) -> None:
    """Attach `All` and `Any` composite validators to `vol_mod`."""

    def vol_all(*validators: Any) -> Callable[[Any], Any]:
        def _apply(val: Any) -> Any:
            cur = val
            for validator in validators:
                if callable(validator):
                    cur = validator(cur)
            return cur

        return _apply

    def vol_any(*validators: Any) -> Callable[[Any], Any]:
        def _apply(val: Any) -> Any:
            last_err: Exception | None = None
            for validator in validators:
                try:
                    if validator is None and val is None:
                        return None
                    if callable(validator):
                        return validator(val)
                    if val == validator:
                        return val
                except Exception as err:
                    last_err = err
            raise invalid_cls(f"No validator matched {val!r}") from last_err

        return _apply

    vol_mod.All = vol_all  # type: ignore[attr-defined]
    vol_mod.Any = vol_any  # type: ignore[attr-defined]


def _build_voluptuous_schema_cls(
    invalid_cls: type[Exception],
    marker_cls: type[Any],
    required_cls: type[Any],
) -> type[Any]:
    """Create the offline `voluptuous.Schema` stub class."""

    class Schema:
        """Offline callable schema validating markers, coercions, and ranges."""

        def __init__(self, schema: Mapping[Any, Any], extra: int = 0) -> None:
            self.schema = dict(schema)
            self.extra = extra

        def __call__(self, data: Mapping[str, Any]) -> dict[str, Any]:
            if not isinstance(data, Mapping):
                raise invalid_cls("Expected mapping input")
            out: dict[str, Any] = {}
            known_keys: set[str] = set()
            for marker, validator in self.schema.items():
                key = marker.schema if isinstance(marker, marker_cls) else str(marker)
                known_keys.add(key)
                is_req = isinstance(marker, required_cls)
                if key in data:
                    val = data[key]
                elif (
                    isinstance(marker, marker_cls) and marker.default is not _UNDEFINED
                ):
                    val = (
                        marker.default() if callable(marker.default) else marker.default
                    )
                elif is_req:
                    raise invalid_cls(f"Missing required key: {key}")
                else:
                    continue
                if callable(validator):
                    val = validator(val)
                out[key] = val
            extra_keys = [k for k in data if k not in known_keys]
            if extra_keys:
                if self.extra == 0:
                    raise invalid_cls(
                        f"extra keys not allowed @ data[{extra_keys[0]!r}]"
                    )
                if self.extra == 1:
                    for key in extra_keys:
                        out[key] = data[key]
            return out

    return Schema


def _install_voluptuous_stub() -> None:
    """Register minimal offline `voluptuous` stub when not installed."""
    vol_mod = _register_module("voluptuous")

    class Invalid(Exception):
        """Offline stub for `voluptuous.Invalid`."""

    class MultipleInvalid(Invalid):
        """Offline stub for `voluptuous.MultipleInvalid`."""

    class Marker:
        """Offline marker storing key name and optional default value."""

        def __init__(self, schema: str, default: Any = _UNDEFINED) -> None:
            self.schema = schema
            self.default = default

        def __hash__(self) -> int:
            return hash(self.schema)

        def __eq__(self, other: object) -> bool:
            if isinstance(other, Marker):
                return self.schema == other.schema
            return self.schema == other

    class Required(Marker):
        required = True

    class Optional(Marker):
        required = False

    vol_mod.ALLOW_EXTRA = 1  # type: ignore[attr-defined]
    vol_mod.PREVENT_EXTRA = 0  # type: ignore[attr-defined]
    vol_mod.REMOVE_EXTRA = 2  # type: ignore[attr-defined]
    vol_mod.UNDEFINED = _UNDEFINED  # type: ignore[attr-defined]
    vol_mod.Invalid = Invalid  # type: ignore[attr-defined]
    vol_mod.MultipleInvalid = MultipleInvalid  # type: ignore[attr-defined]
    vol_mod.Marker = Marker  # type: ignore[attr-defined]
    vol_mod.Required = Required  # type: ignore[attr-defined]
    vol_mod.Optional = Optional  # type: ignore[attr-defined]
    _register_voluptuous_value_validators(vol_mod, Invalid)
    _register_voluptuous_composite_validators(vol_mod, Invalid)
    vol_mod.Schema = _build_voluptuous_schema_cls(Invalid, Marker, Required)  # type: ignore[attr-defined]


def install_ha_stubs_if_missing() -> bool:
    """Install offline HA & Voluptuous stubs into `sys.modules` when absent.

    Uses `importlib.util.find_spec(...) is None` independently for
    `"homeassistant"` and `"voluptuous"` so real installations (e.g., Docker
    Home Assistant Core) are never overridden.

    Returns:
        True if either stub package was installed during this call.
    """
    installed = False
    if (
        "homeassistant" not in sys.modules
        and importlib.util.find_spec("homeassistant") is None
    ):
        _install_homeassistant_stubs()
        installed = True
    if (
        "voluptuous" not in sys.modules
        and importlib.util.find_spec("voluptuous") is None
    ):
        _install_voluptuous_stub()
        installed = True
    return installed
