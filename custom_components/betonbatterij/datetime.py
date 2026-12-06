"""DateTime platform for BetonBatterij (`logees_tot`, `vakantie_terugkeer`).

Exposes the two Hub timestamp controls for Guest mode expiry and planned
vacation-return preheating, reading exclusively from `CoordinatorSnapshot` and
converting between UTC epoch seconds and timezone-aware UTC `datetime`.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from homeassistant.components.datetime import DateTimeEntity
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity
from homeassistant.util import dt as dt_util

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .device_info import build_hub_device_info
from .domain import time_utils
from .ha_bridge.snapshot import CoordinatorSnapshot

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0


def _epoch_to_utc_datetime(ts_utc: int | None) -> datetime | None:
    """Convert UTC epoch seconds to a timezone-aware UTC `datetime`."""
    if ts_utc is None or isinstance(ts_utc, bool):
        return None
    return datetime.fromtimestamp(int(ts_utc), tz=UTC)


def _datetime_to_utc_epoch(
    value: datetime,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> int:
    """Convert a `datetime` (naive localized to `tz_name`) to UTC epoch seconds."""
    if not isinstance(value, datetime):
        raise ServiceValidationError(
            translation_domain=DOMAIN,
            translation_key="invalid_datetime",
            translation_placeholders={"type": type(value).__name__},
        )
    if value.tzinfo is None:
        tz = time_utils.get_zoneinfo(tz_name)
        if tz is not None:
            utc_datetime = value.replace(tzinfo=tz).astimezone(UTC)
        else:
            return (
                time_utils.local_wall_to_utc(
                    value.year,
                    value.month,
                    value.day,
                    value.hour,
                    value.minute,
                    tz_name=tz_name,
                    fold=value.fold,
                )
                + value.second
            )
    else:
        utc_datetime = value.astimezone(UTC)
    return int(utc_datetime.timestamp())


class BetonBatterijLogeesTotDateTime(
    CoordinatorEntity["BetonBatterijCoordinator"], DateTimeEntity
):
    """Timestamp control for automatic Guest mode (*Logees*) expiration."""

    _attr_has_entity_name = True
    _attr_translation_key = "logees_tot"
    _attr_icon = "mdi:account-multiple-check"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the guest-expiry datetime entity."""
        super().__init__(coordinator)
        self.entity_id = f"datetime.{DOMAIN}_logees_tot"
        self._attr_unique_id = f"{entry_id}_logees_tot"
        self._attr_device_info = build_hub_device_info(entry_id)

    @property
    def native_value(self) -> datetime | None:
        """Return UTC expiry timestamp for Guest mode, or `None`."""
        snapshot: CoordinatorSnapshot | None = self.coordinator.data
        if snapshot is None:
            return None
        return _epoch_to_utc_datetime(snapshot.guests_until_utc)

    async def async_set_value(self, value: datetime) -> None:
        """Enable Guest mode until a future timestamp, or clear it if in the past."""
        until_utc = _datetime_to_utc_epoch(value, self.coordinator.tz_name)
        now_utc = int(dt_util.utcnow().timestamp())
        if until_utc <= now_utc:
            await self.coordinator.async_set_guests(enabled=False, until_utc=None)
        else:
            await self.coordinator.async_set_guests(enabled=True, until_utc=until_utc)


class BetonBatterijVakantieTerugkeerDateTime(
    CoordinatorEntity["BetonBatterijCoordinator"], DateTimeEntity
):
    """Timestamp control for planned vacation-return preheating."""

    _attr_has_entity_name = True
    _attr_translation_key = "vakantie_terugkeer"
    _attr_icon = "mdi:airplane-landing"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the vacation-return datetime entity."""
        super().__init__(coordinator)
        self.entity_id = f"datetime.{DOMAIN}_vakantie_terugkeer"
        self._attr_unique_id = f"{entry_id}_vakantie_terugkeer"
        self._attr_device_info = build_hub_device_info(entry_id)

    @property
    def native_value(self) -> datetime | None:
        """Return UTC timestamp of planned vacation return, or `None`."""
        snapshot: CoordinatorSnapshot | None = self.coordinator.data
        if snapshot is None:
            return None
        return _epoch_to_utc_datetime(snapshot.vacation_return_utc)

    async def async_set_value(self, value: datetime) -> None:
        """Schedule (or clear if in the past) vacation-return preheating."""
        await self.coordinator.async_set_vacation_return(
            _datetime_to_utc_epoch(value, self.coordinator.tz_name)
        )


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register both BetonBatterij Hub datetime entities."""
    del hass
    coordinator = entry.runtime_data
    entry_id = entry.entry_id
    async_add_entities(
        [
            BetonBatterijLogeesTotDateTime(coordinator, entry_id),
            BetonBatterijVakantieTerugkeerDateTime(coordinator, entry_id),
        ]
    )
