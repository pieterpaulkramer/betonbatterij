"""Binary sensor platform for BetonBatterij (Hub + Warmtapwater sub-device).

Registers four binary sensors reading exclusively from `CoordinatorSnapshot`:
- Hub (`build_hub_device_info`): `probleem`, `override_actief`.
- Warmtapwater (`build_dhw_device_info`): `sww_actief`, `legionella_actief`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .device_info import (
    build_dhw_device_info,
    build_hub_device_info,
    resolve_coordinator_hub_device_id,
)
from .ha_bridge.snapshot import CoordinatorSnapshot

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0


class _BetonBatterijBinarySensorBase(
    CoordinatorEntity["BetonBatterijCoordinator"], BinarySensorEntity
):
    """Shared base for Hub and Warmtapwater binary sensors."""

    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        entity_key: str,
        *,
        is_dhw_device: bool = False,
    ) -> None:
        super().__init__(coordinator)
        self.entity_id = f"binary_sensor.{DOMAIN}_{entity_key}"
        self._attr_unique_id = f"{entry_id}_{entity_key}"
        self._attr_translation_key = entity_key
        if is_dhw_device:
            self._attr_device_info = build_dhw_device_info(
                entry_id,
                via_device_id=resolve_coordinator_hub_device_id(coordinator, entry_id),
            )
        else:
            self._attr_device_info = build_hub_device_info(entry_id)

    def _snapshot(self) -> CoordinatorSnapshot | None:
        snapshot: CoordinatorSnapshot | None = self.coordinator.data
        return snapshot


class BetonBatterijProbleemBinarySensor(_BetonBatterijBinarySensorBase):
    """Hub problem indicator backed by active Home Assistant Repair codes."""

    _attr_device_class = BinarySensorDeviceClass.PROBLEM
    _unrecorded_attributes = frozenset({"active_problem_codes", "count"})

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the Hub problem binary sensor."""
        super().__init__(coordinator, entry_id, "probleem")

    @property
    def is_on(self) -> bool:
        """Return True when at least one hard fault/repair code is active."""
        snapshot = self._snapshot()
        if snapshot is None:
            return False
        return bool(snapshot.active_problem_codes)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose active problem codes and count."""
        snapshot = self._snapshot()
        if snapshot is None:
            problem_codes: list[str] = []
        else:
            problem_codes = list(snapshot.active_problem_codes)
        return {
            "active_problem_codes": problem_codes,
            "count": len(problem_codes),
        }


class BetonBatterijOverrideActiefBinarySensor(_BetonBatterijBinarySensorBase):
    """Hub indicator reporting any active manual room/boost/MHI override."""

    _attr_icon = "mdi:hand-back-right"
    _unrecorded_attributes = frozenset({"active_zones", "mhi_override_active"})

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the Hub override-active binary sensor."""
        super().__init__(coordinator, entry_id, "override_actief")

    @property
    def is_on(self) -> bool:
        """Return True when any zone override, boost, or MHI override holds."""
        snapshot = self._snapshot()
        if snapshot is None:
            return False
        return bool(snapshot.active_override_zones or snapshot.mhi_override_active)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose active override zones and attic MHI override flag."""
        snapshot = self._snapshot()
        if snapshot is None:
            return {"active_zones": [], "mhi_override_active": False}
        return {
            "active_zones": [
                zone_key.value for zone_key in snapshot.active_override_zones
            ],
            "mhi_override_active": bool(snapshot.mhi_override_active),
        }


class BetonBatterijSwwActiefBinarySensor(_BetonBatterijBinarySensorBase):
    """Warmtapwater indicator active during heat-pump DHW tank heating."""

    _attr_device_class = BinarySensorDeviceClass.RUNNING
    _attr_icon = "mdi:water-boiler"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the DHW-active binary sensor."""
        super().__init__(coordinator, entry_id, "sww_actief", is_dhw_device=True)

    @property
    def is_on(self) -> bool:
        """Return True when heat-pump DHW heating is active."""
        snapshot = self._snapshot()
        if snapshot is None:
            return False
        return bool(snapshot.dhw_active)


class BetonBatterijLegionellaActiefBinarySensor(_BetonBatterijBinarySensorBase):
    """Warmtapwater indicator active while the external legionella heater runs."""

    _attr_device_class = BinarySensorDeviceClass.RUNNING
    _attr_icon = "mdi:water-thermometer"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the legionella-active binary sensor."""
        super().__init__(coordinator, entry_id, "legionella_actief", is_dhw_device=True)

    @property
    def is_on(self) -> bool:
        """Return True when a legionella heating cycle is active."""
        snapshot = self._snapshot()
        if snapshot is None:
            return False
        return bool(snapshot.legionella_active)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register all 4 BetonBatterij binary sensors (2 Hub + 2 Warmtapwater)."""
    del hass
    coordinator = entry.runtime_data
    entry_id = entry.entry_id
    async_add_entities(
        [
            BetonBatterijProbleemBinarySensor(coordinator, entry_id),
            BetonBatterijOverrideActiefBinarySensor(coordinator, entry_id),
            BetonBatterijSwwActiefBinarySensor(coordinator, entry_id),
            BetonBatterijLegionellaActiefBinarySensor(coordinator, entry_id),
        ]
    )
