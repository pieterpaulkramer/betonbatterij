"""DateTime platform for BetonBatterij (`logees_tot`, `vakantie_terugkeer`).

Exposes the two Hub timestamp controls for Guest mode expiry and planned
vacation-return preheating, reading exclusively from `CoordinatorSnapshot` and
converting between UTC epoch seconds and timezone-aware UTC `datetime`.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from homeassistant.components.datetime import DateTimeEntity
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import dt as dt_util

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .domain import time_utils
from .entity import BetonBatterijEntity, epoch_to_utc_datetime

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0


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
            return int(dt_util.as_utc(value.replace(tzinfo=tz)).timestamp())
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
    return int(dt_util.as_utc(value).timestamp())


class BetonBatterijLogeesTotDateTime(BetonBatterijEntity, DateTimeEntity):
    """Timestamp control for automatic Guest mode (*Logees*) expiration."""

    _attr_translation_key = "logees_tot"
    _attr_icon = "mdi:account-multiple-check"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the guest-expiry datetime entity."""
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"datetime.{DOMAIN}_logees_tot",
            unique_id=f"{entry_id}_logees_tot",
        )

    @property
    def native_value(self) -> datetime | None:
        """Return UTC expiry timestamp for Guest mode, or `None`."""
        snap = self.snapshot
        return (
            epoch_to_utc_datetime(snap.guests_until_utc) if snap is not None else None
        )

    async def async_set_value(self, value: datetime) -> None:
        """Enable Guest mode until a future timestamp, or clear it if in the past."""
        await self.coordinator.async_set_guests(
            enabled=True,
            until_utc=_datetime_to_utc_epoch(value, self.coordinator.tz_name),
        )


class BetonBatterijVakantieTerugkeerDateTime(BetonBatterijEntity, DateTimeEntity):
    """Timestamp control for planned vacation-return preheating."""

    _attr_translation_key = "vakantie_terugkeer"
    _attr_icon = "mdi:airplane-landing"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the vacation-return datetime entity."""
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"datetime.{DOMAIN}_vakantie_terugkeer",
            unique_id=f"{entry_id}_vakantie_terugkeer",
        )

    @property
    def native_value(self) -> datetime | None:
        """Return UTC timestamp of planned vacation return, or `None`."""
        snap = self.snapshot
        return (
            epoch_to_utc_datetime(snap.vacation_return_utc)
            if snap is not None
            else None
        )

    async def async_set_value(self, value: datetime) -> None:
        """Schedule (or clear if in the past) vacation-return preheating."""
        await self.coordinator.async_set_vacation_return(
            _datetime_to_utc_epoch(value, self.coordinator.tz_name)
        )


async def async_setup_entry(
    hass: HomeAssistant,  # noqa: ARG001
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register both BetonBatterij Hub datetime entities."""
    coordinator = entry.runtime_data
    entry_id = entry.entry_id
    async_add_entities(
        [
            BetonBatterijLogeesTotDateTime(coordinator, entry_id),
            BetonBatterijVakantieTerugkeerDateTime(coordinator, entry_id),
        ]
    )
