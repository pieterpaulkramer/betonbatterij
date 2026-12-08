"""Shared CoordinatorEntity base class and UTC helper for BetonBatterij."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .device_info import (
    build_dhw_device_info,
    build_hub_device_info,
    build_zone_device_info,
    resolve_coordinator_hub_device_id,
)
from .ha_bridge.snapshot import CoordinatorSnapshot

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator


def epoch_to_utc_datetime(ts_utc: int | None) -> datetime | None:
    """Convert UTC epoch seconds to a timezone-aware UTC `datetime`."""
    if ts_utc is None or isinstance(ts_utc, bool):
        return None
    return datetime.fromtimestamp(ts_utc, tz=UTC)


class BetonBatterijEntity(CoordinatorEntity["BetonBatterijCoordinator"]):
    """Shared base class for all BetonBatterij entities across 8 platforms."""

    coordinator: BetonBatterijCoordinator
    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        *,
        entity_id: str,
        unique_id: str,
        translation_key: str | None = None,
        device_scope: Literal["hub", "dhw", "zone"] = "hub",
        zone_key: str | None = None,
    ) -> None:
        """Initialize shared entity identity, device link, and coordinator."""
        super().__init__(coordinator)
        self.entity_id = entity_id
        self._attr_unique_id = unique_id
        if translation_key is not None:
            self._attr_translation_key = translation_key
        if device_scope == "dhw":
            self._attr_device_info = build_dhw_device_info(
                entry_id,
                via_device_id=resolve_coordinator_hub_device_id(coordinator, entry_id),
            )
        elif device_scope == "zone":
            if zone_key is None:
                raise ValueError("zone_key is required when device_scope='zone'")
            self._attr_device_info = build_zone_device_info(
                entry_id,
                zone_key,
                via_device_id=resolve_coordinator_hub_device_id(coordinator, entry_id),
            )
        else:
            self._attr_device_info = build_hub_device_info(entry_id)

    @property
    def snapshot(self) -> CoordinatorSnapshot | None:
        """Return the active typed `CoordinatorSnapshot`, or `None`."""
        data = self.coordinator.data
        return data if isinstance(data, CoordinatorSnapshot) else None
