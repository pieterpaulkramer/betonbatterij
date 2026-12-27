"""Minimal offline Home Assistant Core stubs for unit tests only.

Installed into `sys.modules` exclusively by `tests/conftest.py` when
`importlib.util.find_spec("homeassistant") is None`, leaving real Home
Assistant Core environments (e.g. Docker E2E) untouched. `voluptuous` is a
real dev dependency and is never stubbed.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import importlib.util
import inspect
import json
import logging
import sys
import uuid
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from enum import IntFlag, StrEnum
from types import ModuleType, SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import voluptuous as vol

__all__ = ["install_ha_stubs_if_missing"]

_BACKGROUND_TASKS: set[asyncio.Future[Any]] = set()
_DEV_REG_FALLBACK: weakref.WeakKeyDictionary[Any, _DeviceRegistry] = (
    weakref.WeakKeyDictionary()
)
_ISSUE_REG_FALLBACK: weakref.WeakKeyDictionary[Any, _IssueRegistry] = (
    weakref.WeakKeyDictionary()
)


def _register_module(
    name: str, attrs: Mapping[str, Any] | None = None, *, is_package: bool = False
) -> ModuleType:
    """Create and register a stub module in `sys.modules`."""
    mod = ModuleType(name)
    mod.__file__ = __file__
    if is_package:
        mod.__path__ = []
        mod.__package__ = name
    elif "." in name:
        mod.__package__ = name.rpartition(".")[0]
    if attrs:
        mod.__dict__.update(attrs)
    sys.modules[name] = mod
    if "." in name:
        parent_name, _, child_attr = name.rpartition(".")
        if (parent := sys.modules.get(parent_name)) is not None:
            setattr(parent, child_attr, mod)
    return mod


def _export(name: str, *objs: Any, **extra: Any) -> ModuleType:
    """Register `name` exporting each object by `__name__` plus `extra`."""
    attrs: dict[str, Any] = {obj.__name__: obj for obj in objs}
    attrs.update(extra)
    return _register_module(name, attrs)


def _get_or_attach_registry[T](
    hass: Any,
    attr_name: str,
    factory: Callable[[], T],
    fallback_map: weakref.WeakKeyDictionary[Any, T],
) -> T:
    """Return a per-`hass` offline registry without leaking across instances."""
    if hass is None:
        return factory()
    existing: T | None = getattr(hass, attr_name, None)
    if existing is not None:
        return existing
    reg = factory()
    try:
        setattr(hass, attr_name, reg)
    except (AttributeError, TypeError):
        try:
            if (cached := fallback_map.get(hass)) is not None:
                return cached
            fallback_map[hass] = reg
        except TypeError:
            return reg
    return reg


# --- Enums & Exceptions ---

EntityCategory = StrEnum("EntityCategory", ["CONFIG", "DIAGNOSTIC"])
Platform = StrEnum(
    "Platform",
    [
        "BINARY_SENSOR",
        "BUTTON",
        "CLIMATE",
        "DATETIME",
        "NUMBER",
        "SELECT",
        "SENSOR",
        "SWITCH",
    ],
)
UnitOfTemperature = StrEnum("UnitOfTemperature", {"CELSIUS": "°C"})
UnitOfPower = StrEnum("UnitOfPower", {"WATT": "W"})
UnitOfTime = StrEnum("UnitOfTime", {"HOURS": "h"})
SupportsResponse = StrEnum("SupportsResponse", ["NONE", "OPTIONAL", "ONLY"])
IssueSeverity = StrEnum("IssueSeverity", ["WARNING", "ERROR", "CRITICAL"])
SelectSelectorMode = StrEnum("SelectSelectorMode", ["DROPDOWN", "LIST"])
NumberSelectorMode = StrEnum("NumberSelectorMode", ["BOX", "SLIDER"])
SensorDeviceClass = StrEnum(
    "SensorDeviceClass", ["DURATION", "POWER", "TEMPERATURE", "TIMESTAMP"]
)
SensorStateClass = StrEnum("SensorStateClass", ["MEASUREMENT"])
BinarySensorDeviceClass = StrEnum("BinarySensorDeviceClass", ["PROBLEM", "RUNNING"])
HVACAction = StrEnum("HVACAction", ["OFF", "HEATING", "PREHEATING", "IDLE"])
HVACMode = StrEnum("HVACMode", ["OFF", "HEAT", "COOL"])
NumberMode = StrEnum("NumberMode", ["AUTO", "BOX", "SLIDER"])
ClimateEntityFeature = IntFlag(
    "ClimateEntityFeature",
    {"TARGET_TEMPERATURE": 1, "PRESET_MODE": 16, "TURN_OFF": 128, "TURN_ON": 256},
)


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
        msg_args = args or ((translation_key,) if translation_key is not None else ())
        super().__init__(*msg_args)


class ServiceValidationError(HomeAssistantError):
    """Offline stub for `ServiceValidationError`."""


# --- Core, ConfigEntries, dt & Event Helpers ---


@dataclass(slots=True)
class Context:
    user_id: str | None = None
    parent_id: str | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)


class State:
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


@dataclass
class Event:
    event_type: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    context: Context = field(default_factory=Context)


@dataclass
class ServiceCall:
    domain: str = ""
    service: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    context: Context = field(default_factory=Context)
    return_response: bool = False


class HomeAssistant:
    """Lightweight offline stub for `homeassistant.core.HomeAssistant`."""


def _callback[F: Callable[..., Any]](func: F) -> F:
    if inspect.iscoroutinefunction(func):
        raise TypeError(
            f"@callback cannot decorate coroutine function {func.__qualname__!r}"
        )
    setattr(func, "_hass_callback", True)  # noqa: B010
    return func


def _assert_ha_callback_or_coro(cb: Any) -> None:
    target = cb.func if isinstance(cb, functools.partial) else cb
    if inspect.iscoroutinefunction(target) or getattr(target, "_hass_callback", False):
        return
    raise TypeError(
        f"Expected coroutine function or @callback-decorated callable, got {cb!r}"
    )


@dataclass(kw_only=True)
class ConfigEntry:
    entry_id: str = "offline_entry"
    domain: str = "betonbatterij"
    title: str = "BetonBatterij"
    data: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    runtime_data: Any = None
    _on_unload: list[Callable[[], Any]] = field(
        default_factory=list, init=False, repr=False
    )
    update_listeners: list[Any] = field(default_factory=list, init=False, repr=False)

    def __class_getitem__(cls, _item: Any) -> type[ConfigEntry]:
        return cls

    def async_create_background_task(
        self,
        hass: Any,
        target: Any,
        name: str,
        eager_start: bool = True,  # noqa: ARG002, FBT001, FBT002
    ) -> asyncio.Task[Any]:
        if hass is not None and hasattr(hass, "async_create_background_task"):
            task: asyncio.Task[Any] = hass.async_create_background_task(target, name)
            return task
        return asyncio.create_task(target, name=name)

    def async_on_unload(self, func: Callable[[], Any]) -> Callable[[], Any]:
        self._on_unload.append(func)
        return func

    def add_update_listener(self, listener: Any) -> Callable[[], None]:
        self.update_listeners.append(listener)

        def _unsub() -> None:
            with contextlib.suppress(ValueError):
                self.update_listeners.remove(listener)

        return _unsub


class _FlowBase:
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
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "create_entry",
            "title": title,
            "data": dict(data),
        }
        if options is not None:
            out["options"] = dict(options)
        return out


class ConfigFlow(_FlowBase):
    def __init_subclass__(cls, **_kwargs: Any) -> None:
        super().__init_subclass__()

    async def async_set_unique_id(self, unique_id: str | None = None) -> None:
        self._unique_id = unique_id

    def _abort_if_unique_id_configured(self) -> None:
        return None


class OptionsFlow(_FlowBase):
    hass: Any = None
    config_entry: Any = None

    def async_show_menu(
        self,
        *,
        step_id: str,
        menu_options: Sequence[str] | Mapping[str, str],
        description_placeholders: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        opts = (
            dict(menu_options)
            if isinstance(menu_options, Mapping)
            else list(menu_options)
        )
        return {
            "type": "menu",
            "step_id": step_id,
            "menu_options": opts,
            "description_placeholders": dict(description_placeholders or {}),
        }

    def add_suggested_values_to_schema(
        self, data_schema: Any, _suggested_values: Mapping[str, Any] | None
    ) -> Any:
        return data_schema


try:
    _LOCAL_TZ: ZoneInfo | None = ZoneInfo("Europe/Amsterdam")
except ZoneInfoNotFoundError:
    _LOCAL_TZ = None


def _eu_dst_tz(dt_utc: datetime) -> timezone:
    year = dt_utc.year
    mar_sun = 31 - ((datetime(year, 3, 31, tzinfo=UTC).weekday() + 1) % 7)
    oct_sun = 31 - ((datetime(year, 10, 31, tzinfo=UTC).weekday() + 1) % 7)
    dst_start = datetime(year, 3, mar_sun, 1, 0, tzinfo=UTC)
    dst_end = datetime(year, 10, oct_sun, 1, 0, tzinfo=UTC)
    if dst_start <= dt_utc < dst_end:
        return timezone(timedelta(hours=2), name="CEST")
    return timezone(timedelta(hours=1), name="CET")


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _as_local(dt_val: datetime) -> datetime:
    dt_utc = _as_utc(dt_val)
    if _LOCAL_TZ is not None:
        return dt_utc.astimezone(_LOCAL_TZ)
    return dt_utc.astimezone(_eu_dst_tz(dt_utc))


def _as_utc(dt_val: datetime) -> datetime:
    return (
        dt_val.replace(tzinfo=UTC) if dt_val.tzinfo is None else dt_val.astimezone(UTC)
    )


def _on_bg_task_done(done_task: asyncio.Future[Any]) -> None:
    _BACKGROUND_TASKS.discard(done_task)
    if not done_task.cancelled() and (exc := done_task.exception()) is not None:
        done_task.get_loop().call_exception_handler(
            {
                "message": "Background stub task failed",
                "exception": exc,
                "future": done_task,
            }
        )


def _async_track_stub(
    hass: Any,  # noqa: ARG001
    action: Callable[..., Any],
) -> Callable[[], None]:
    _assert_ha_callback_or_coro(action)
    return lambda: None


def _async_track_state_change_event(
    hass: Any,
    entity_ids: Any,  # noqa: ARG001
    action: Callable[..., Any],
) -> Callable[[], None]:
    return _async_track_stub(hass, action)


def _async_track_time_change(
    hass: Any,
    action: Callable[..., Any],
    *_args: Any,
    **_kwargs: Any,
) -> Callable[[], None]:
    return _async_track_stub(hass, action)


def _async_track_utc_time_change(
    hass: Any,
    action: Callable[..., Any],
    *_args: Any,
    **_kwargs: Any,
) -> Callable[[], None]:
    return _async_track_stub(hass, action)


def _async_call_later(
    hass: Any,  # noqa: ARG001
    delay: float | timedelta,
    action: Callable[[datetime], Any],
) -> Callable[[], None]:
    _assert_ha_callback_or_coro(action)
    delay_s = (
        delay.total_seconds()
        if isinstance(delay, timedelta)
        else max(0.0, float(delay))
    )
    cancelled = False

    def _fire() -> None:
        if cancelled:
            return
        result = action(_utcnow())
        if inspect.iscoroutine(result):
            try:
                task: asyncio.Future[Any] = asyncio.get_running_loop().create_task(
                    result
                )
            except RuntimeError:
                result.close()
                return
            _BACKGROUND_TASKS.add(task)
            task.add_done_callback(_on_bg_task_done)
        elif inspect.isawaitable(result):
            try:
                fut = asyncio.ensure_future(result)
            except RuntimeError:
                return
            _BACKGROUND_TASKS.add(fut)
            fut.add_done_callback(_on_bg_task_done)

    handle = asyncio.get_running_loop().call_later(delay_s, _fire)

    def _cancel() -> None:
        nonlocal cancelled
        cancelled = True
        handle.cancel()

    return _cancel


# --- Storage, Coordinator, Registries, Selectors & Helpers ---


class Store:
    """In-memory `Store` enforcing strict JSON (`allow_nan=False`)."""

    def __class_getitem__(cls, _item: Any) -> type[Store]:
        return cls

    def __init__(
        self,
        hass: Any = None,
        version: int = 1,
        key: str = "",
        *,
        encoder: Any = None,
        **_kw: Any,
    ) -> None:
        self.hass = hass
        self.version = int(version)
        self.key = str(key)
        self._encoder = encoder
        self.saved_data: Any = None
        self._delay_handle: asyncio.TimerHandle | None = None
        self._pending_data_func: Callable[[], Any] | None = None

    def _cancel_delayed_save(self) -> None:
        if self._delay_handle is not None:
            self._delay_handle.cancel()
            self._delay_handle = None
        self._pending_data_func = None

    def _store_validated(self, data: Any) -> None:
        self.saved_data = json.loads(
            json.dumps(data, cls=self._encoder, allow_nan=False)
        )

    def _execute_delayed_save(self) -> None:
        fn = self._pending_data_func
        self._delay_handle = None
        self._pending_data_func = None
        if fn is not None:
            self._store_validated(fn())

    async def async_load(self) -> Any:
        await asyncio.sleep(0)
        return self.saved_data

    async def async_save(self, data: Any) -> None:
        self._cancel_delayed_save()
        await asyncio.sleep(0)
        self._store_validated(data)

    def async_delay_save(
        self, data_func: Callable[[], Any], delay: float = 0.0
    ) -> None:
        self._cancel_delayed_save()
        self._pending_data_func = data_func
        if (delay_s := max(0.0, float(delay))) <= 0.0:
            self._execute_delayed_save()
            return
        self._delay_handle = asyncio.get_running_loop().call_later(
            delay_s, self._execute_delayed_save
        )


class DataUpdateCoordinator:
    def __class_getitem__(cls, _item: Any) -> type[DataUpdateCoordinator]:
        return cls

    def __init__(
        self,
        hass: Any,
        logger: logging.Logger,
        *,
        name: str,
        config_entry: Any = None,
        **_kw: Any,
    ) -> None:
        self.hass = hass
        self.logger = logger
        self.name = name
        self.config_entry = config_entry
        self.data: Any = None
        self.last_update_success = True
        self._setup_done = False

    def async_set_updated_data(self, data: Any) -> None:
        self.data = data
        self.last_update_success = True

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

    async def async_shutdown(self) -> None:
        """Cancel base refresh timers, mirroring Home Assistant Core."""
        return None


class CoordinatorEntity:
    def __class_getitem__(cls, _item: Any) -> type[CoordinatorEntity]:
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


class RestoreEntity:
    async def async_added_to_hass(self) -> None:
        return None

    async def async_get_last_state(self) -> Any:
        return None


class DeviceInfo(dict[str, Any]):
    """Offline dict stub mirroring `DeviceInfo`."""


class _DeviceRegistry:
    def __init__(self) -> None:
        self.devices: dict[tuple[str, str], SimpleNamespace] = {}

    def async_get_or_create(self, **kwargs: Any) -> SimpleNamespace:
        idents = [(str(i[0]), str(i[1])) for i in kwargs.get("identifiers", ())]
        existing_id = next(
            (e.id for i in idents if (e := self.devices.get(i)) is not None), None
        )
        record = SimpleNamespace(
            id=existing_id or f"dev_{len(self.devices) + 1}", **kwargs
        )
        for ident in idents:
            self.devices[ident] = record
        return record

    def async_get_device(
        self, identifiers: Iterable[tuple[str, str]] | None = None
    ) -> SimpleNamespace | None:
        for ident in identifiers or ():
            if (found := self.devices.get((str(ident[0]), str(ident[1])))) is not None:
                return found
        return None


class _IssueRegistry:
    def __init__(self) -> None:
        self.issues: dict[tuple[str, str], SimpleNamespace] = {}


def _get_device_registry(hass: Any) -> _DeviceRegistry:
    return _get_or_attach_registry(
        hass, "_bb_offline_device_registry", _DeviceRegistry, _DEV_REG_FALLBACK
    )


def _get_issue_registry(hass: Any) -> _IssueRegistry:
    return _get_or_attach_registry(
        hass, "_bb_offline_issue_registry", _IssueRegistry, _ISSUE_REG_FALLBACK
    )


def _async_create_issue(hass: Any, domain: str, issue_id: str, **kwargs: Any) -> None:
    _get_issue_registry(hass).issues[(domain, issue_id)] = SimpleNamespace(
        domain=domain, issue_id=issue_id, **kwargs
    )


def _async_delete_issue(hass: Any, domain: str, issue_id: str) -> None:
    _get_issue_registry(hass).issues.pop((domain, issue_id), None)


class _SelectorConfig(dict[str, Any]):
    pass


class _SelectorBase:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)


class SelectSelector(_SelectorBase):
    def __call__(self, val: Any) -> Any:
        opts = self.config.get("options")
        if opts is not None and val not in opts:
            raise vol.Invalid(f"Value {val!r} not in {opts!r}")
        return val


class EntitySelector(_SelectorBase):
    def __call__(self, val: Any) -> Any:
        if val is None or isinstance(val, str):
            return val
        raise vol.Invalid(f"Expected entity_id str or None, got {val!r}")


class NumberSelector(_SelectorBase):
    def __call__(self, val: Any) -> Any:
        if val is None:
            return None
        num = float(val)
        min_v, max_v = self.config.get("min"), self.config.get("max")
        if min_v is not None and num < float(min_v):
            raise vol.Invalid(f"Value {num} < {min_v}")
        if max_v is not None and num > float(max_v):
            raise vol.Invalid(f"Value {num} > {max_v}")
        return num


class TextSelectorType(StrEnum):
    TEXT = "text"
    PASSWORD = "password"


class TextSelector(_SelectorBase):
    def __call__(self, val: Any) -> Any:
        if isinstance(val, str):
            return val
        raise vol.Invalid(f"Expected str, got {val!r}")


def _async_get_clientsession(hass: Any) -> Any:
    session = getattr(hass, "_aiohttp_session", None)
    if session is None:
        raise RuntimeError("No offline aiohttp session attached to FakeHass")
    return session


def _cv_boolean(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if (norm := value.strip().lower()) in ("1", "true", "yes", "on", "enable"):
            return True
        if norm in ("0", "false", "no", "off", "disable"):
            return False
    elif isinstance(value, (int, float)):
        return bool(value)
    raise vol.Invalid(f"invalid boolean value {value!r}")


def _cv_positive_int(value: Any) -> int:
    try:
        ival = int(value)
    except (TypeError, ValueError) as err:
        raise vol.Invalid(f"expected int for {value!r}") from err
    if ival < 0:
        raise vol.Invalid(f"value must be at least 0, got {ival}")
    return ival


def _cv_config_entry_only(domain: str) -> Callable[[Any], Any]:
    def _validate(config: Any) -> Any:
        if isinstance(config, Mapping) and domain in config:
            raise vol.Invalid(f"{domain} only supports config entries")
        return config

    return _validate


def _async_register_admin_service(
    hass: Any,
    domain: str,
    service: str,
    service_func: Callable[..., Any],
    schema: Any = None,
    supports_response: Any = None,
    *,
    description_placeholders: Mapping[str, str] | None = None,
) -> None:
    hass.services.async_register(
        domain,
        service,
        service_func,
        schema=schema,
        supports_response=(
            supports_response
            if supports_response is not None
            else SupportsResponse.NONE
        ),
        description_placeholders=description_placeholders,
    )


def _async_redact_data(data: Any, to_redact: Iterable[Any]) -> Any:
    redact_keys = {str(k) for k in to_redact}
    if isinstance(data, Mapping):
        return {
            k: "**REDACTED**"
            if str(k) in redact_keys
            else _async_redact_data(v, redact_keys)
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [_async_redact_data(item, redact_keys) for item in data]
    return data


class _OfflineRecorder:
    async def async_add_executor_job(self, func: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(None, func, *args)


def _recorder_get_instance(_hass: Any) -> _OfflineRecorder:
    return _OfflineRecorder()


def _empty_recorder_query(*_args: Any, **_kwargs: Any) -> dict[str, list[Any]]:
    return {}


# --- Platform Entities & Descriptions ---


@dataclass(frozen=True, kw_only=True)
class _EntityDescription:
    key: str
    device_class: Any = None
    entity_category: Any = None
    entity_registry_enabled_default: bool = True
    icon: str | None = None
    has_entity_name: bool = False
    name: str | None = None
    translation_key: str | None = None


class _Entity:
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
        return getattr(
            getattr(self, "entity_description", None), "translation_key", None
        )

    def async_write_ha_state(self) -> None:
        return None


@dataclass(frozen=True, kw_only=True)
class SensorEntityDescription(_EntityDescription):
    native_unit_of_measurement: str | None = None
    state_class: SensorStateClass | str | None = None
    suggested_display_precision: int | None = None


class SensorEntity(_Entity):
    entity_description: SensorEntityDescription
    _attr_native_value: Any = None
    _attr_native_unit_of_measurement: str | None = None
    _attr_state_class: SensorStateClass | str | None = None
    _attr_device_class: SensorDeviceClass | None = None

    @property
    def native_value(self) -> Any:
        return self._attr_native_value


class _ToggleEntity(_Entity):
    entity_description: _EntityDescription
    _attr_is_on: bool | None = None

    @property
    def is_on(self) -> bool | None:
        return self._attr_is_on


class SwitchEntity(_ToggleEntity):
    pass


class ButtonEntity(_Entity):
    entity_description: _EntityDescription


class BinarySensorEntity(_ToggleEntity):
    pass


class ClimateEntity(_Entity):
    _attr_hvac_modes: Sequence[HVACMode] = ()
    _attr_preset_modes: Sequence[str] | None = None
    _attr_supported_features: ClimateEntityFeature = ClimateEntityFeature(0)
    _attr_native_temperature_unit: str = UnitOfTemperature.CELSIUS
    _attr_min_temp: float = 15.0
    _attr_max_temp: float = 24.0
    _attr_target_temperature_step: float = 0.5

    @property
    def hvac_modes(self) -> list[HVACMode]:
        return list(self._attr_hvac_modes)

    @property
    def native_temperature_unit(self) -> str:
        return self._attr_native_temperature_unit

    @property
    def temperature_unit(self) -> str:
        return self.native_temperature_unit

    @property
    def current_temperature(self) -> float | None:
        return getattr(self, "native_current_temperature", None)

    @property
    def target_temperature(self) -> float | None:
        return getattr(self, "native_target_temperature", None)

    @property
    def preset_modes(self) -> list[str] | None:
        return (
            None if self._attr_preset_modes is None else list(self._attr_preset_modes)
        )

    @property
    def supported_features(self) -> ClimateEntityFeature:
        return self._attr_supported_features


class NumberEntity(_Entity):
    _attr_native_min_value: float = 0.0
    _attr_native_max_value: float = 100.0
    _attr_native_step: float = 1.0
    _attr_mode: NumberMode = NumberMode.AUTO


class SelectEntity(_Entity):
    _attr_options: Sequence[str] = ()

    @property
    def options(self) -> list[str]:
        return list(self._attr_options)


class DateTimeEntity(_Entity):
    pass


def _install_homeassistant_stubs() -> None:
    """Register minimal offline stubs for every HA symbol imported by the repo."""
    for pkg in (
        "homeassistant",
        "homeassistant.util",
        "homeassistant.helpers",
        "homeassistant.components",
        "homeassistant.components.recorder",
    ):
        _register_module(pkg, is_package=True)

    _export(
        "homeassistant.const",
        EntityCategory,
        Platform,
        UnitOfPower,
        UnitOfTemperature,
        UnitOfTime,
        EVENT_HOMEASSISTANT_STARTED="homeassistant_started",
        EVENT_HOMEASSISTANT_STOP="homeassistant_stop",
        PERCENTAGE="%",
    )
    _export("homeassistant.exceptions", HomeAssistantError, ServiceValidationError)
    _export(
        "homeassistant.core",
        Context,
        Event,
        HomeAssistant,
        ServiceCall,
        State,
        SupportsResponse,
        CALLBACK_TYPE=Callable[[], None],
        ServiceResponse=dict[str, Any] | None,
        callback=_callback,
    )
    _export(
        "homeassistant.config_entries",
        ConfigEntry,
        ConfigFlow,
        OptionsFlow,
        ConfigFlowResult=dict[str, Any],
    )
    _export("homeassistant.util.dt", utcnow=_utcnow, as_local=_as_local, as_utc=_as_utc)
    _export(
        "homeassistant.helpers.event",
        async_call_later=_async_call_later,
        async_track_state_change_event=_async_track_state_change_event,
        async_track_time_change=_async_track_time_change,
        async_track_utc_time_change=_async_track_utc_time_change,
    )
    _export("homeassistant.helpers.storage", Store)
    _export(
        "homeassistant.helpers.update_coordinator",
        CoordinatorEntity,
        DataUpdateCoordinator,
    )
    _export("homeassistant.helpers.restore_state", RestoreEntity)
    _export(
        "homeassistant.helpers.entity_platform",
        AddConfigEntryEntitiesCallback=Callable[[Iterable[Any], bool], None],
    )
    _export(
        "homeassistant.helpers.device_registry",
        DeviceInfo,
        async_get=_get_device_registry,
    )
    _export(
        "homeassistant.helpers.issue_registry",
        IssueSeverity,
        async_get=_get_issue_registry,
        async_create_issue=_async_create_issue,
        async_delete_issue=_async_delete_issue,
    )
    _export(
        "homeassistant.helpers.selector",
        EntitySelector,
        NumberSelector,
        NumberSelectorMode,
        SelectSelector,
        SelectSelectorMode,
        TextSelector,
        TextSelectorType,
        EntitySelectorConfig=_SelectorConfig,
        NumberSelectorConfig=_SelectorConfig,
        SelectSelectorConfig=_SelectorConfig,
        TextSelectorConfig=_SelectorConfig,
    )
    _export(
        "homeassistant.helpers.aiohttp_client",
        async_get_clientsession=_async_get_clientsession,
    )
    _export(
        "homeassistant.helpers.config_validation",
        boolean=_cv_boolean,
        positive_int=_cv_positive_int,
        config_entry_only_config_schema=_cv_config_entry_only,
    )
    _export(
        "homeassistant.helpers.service",
        async_register_admin_service=_async_register_admin_service,
    )
    _export("homeassistant.helpers.typing", ConfigType=dict[str, Any])
    _export(
        "homeassistant.components.sensor",
        SensorDeviceClass,
        SensorStateClass,
        SensorEntityDescription,
        SensorEntity,
    )
    _export(
        "homeassistant.components.switch",
        SwitchEntity,
        SwitchEntityDescription=_EntityDescription,
    )
    _export(
        "homeassistant.components.button",
        ButtonEntity,
        ButtonEntityDescription=_EntityDescription,
    )
    _export(
        "homeassistant.components.binary_sensor",
        BinarySensorDeviceClass,
        BinarySensorEntity,
        BinarySensorEntityDescription=_EntityDescription,
    )
    _export(
        "homeassistant.components.climate",
        ClimateEntity,
        ClimateEntityFeature,
        HVACAction,
        HVACMode,
    )
    _export("homeassistant.components.number", NumberEntity, NumberMode)
    _export("homeassistant.components.select", SelectEntity)
    _export("homeassistant.components.datetime", DateTimeEntity)
    _export(
        "homeassistant.components.diagnostics", async_redact_data=_async_redact_data
    )
    rec_hist = _export(
        "homeassistant.components.recorder.history",
        get_significant_states=_empty_recorder_query,
    )
    rec_stat = _export(
        "homeassistant.components.recorder.statistics",
        statistics_during_period=_empty_recorder_query,
    )
    sys.modules["homeassistant.components.recorder"].__dict__.update(
        {
            "get_instance": _recorder_get_instance,
            "history": rec_hist,
            "statistics": rec_stat,
        }
    )


def install_ha_stubs_if_missing() -> bool:
    """Install offline Home Assistant stubs into `sys.modules` when absent."""
    if (
        "homeassistant" not in sys.modules
        and importlib.util.find_spec("homeassistant") is None
    ):
        _install_homeassistant_stubs()
        return True
    return False
