"""Direct Home Assistant Core re-exports for `ha_bridge/` and platforms.

Zero fake in-memory stubs and zero `except ImportError` fallbacks (Fix P0-9):
production Home Assistant Core imports real `homeassistant.*` unconditionally;
offline `pytest` runs inject test stubs via `tests/conftest.py` before collection.
"""

from __future__ import annotations

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.components.button import (
    ButtonDeviceClass,
    ButtonEntity,
    ButtonEntityDescription,
)
from homeassistant.components.climate import (
    ClimateEntity,
    ClimateEntityFeature,
    HVACAction,
    HVACMode,
)
from homeassistant.components.datetime import DateTimeEntity
from homeassistant.components.number import NumberEntity, NumberMode
from homeassistant.components.select import SelectEntity
from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.components.switch import SwitchEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import (
    EVENT_HOMEASSISTANT_STARTED,
    EVENT_HOMEASSISTANT_STOP,
    PERCENTAGE,
    EntityCategory,
    UnitOfPower,
    UnitOfTemperature,
    UnitOfTime,
)
from homeassistant.core import (
    Context,
    Event,
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    State,
    SupportsResponse,
    callback,
)
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.helpers import config_validation, device_registry, issue_registry
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.event import (
    async_call_later,
    async_track_state_change_event,
    async_track_time_change,
    async_track_time_interval,
    async_track_utc_time_change,
)
from homeassistant.helpers.issue_registry import (
    IssueSeverity,
    async_create_issue,
    async_delete_issue,
)
from homeassistant.helpers.restore_state import RestoreEntity
from homeassistant.helpers.service import async_register_admin_service
from homeassistant.helpers.storage import Store
from homeassistant.helpers.typing import ConfigType
from homeassistant.helpers.update_coordinator import (
    CoordinatorEntity,
    DataUpdateCoordinator,
)
from homeassistant.util import dt as dt_util

__all__ = [
    "EVENT_HOMEASSISTANT_STARTED",
    "EVENT_HOMEASSISTANT_STOP",
    "PERCENTAGE",
    "AddConfigEntryEntitiesCallback",
    "BinarySensorDeviceClass",
    "BinarySensorEntity",
    "ButtonDeviceClass",
    "ButtonEntity",
    "ButtonEntityDescription",
    "ClimateEntity",
    "ClimateEntityFeature",
    "ConfigEntry",
    "ConfigType",
    "Context",
    "CoordinatorEntity",
    "DataUpdateCoordinator",
    "DateTimeEntity",
    "DeviceInfo",
    "EntityCategory",
    "Event",
    "HVACAction",
    "HVACMode",
    "HomeAssistant",
    "HomeAssistantError",
    "IssueSeverity",
    "NumberEntity",
    "NumberMode",
    "RestoreEntity",
    "SelectEntity",
    "SensorDeviceClass",
    "SensorEntity",
    "SensorEntityDescription",
    "SensorStateClass",
    "ServiceCall",
    "ServiceResponse",
    "ServiceValidationError",
    "State",
    "Store",
    "SupportsResponse",
    "SwitchEntity",
    "UnitOfPower",
    "UnitOfTemperature",
    "UnitOfTime",
    "async_call_later",
    "async_create_issue",
    "async_delete_issue",
    "async_register_admin_service",
    "async_track_state_change_event",
    "async_track_time_change",
    "async_track_time_interval",
    "async_track_utc_time_change",
    "callback",
    "config_validation",
    "device_registry",
    "dt_util",
    "issue_registry",
]
