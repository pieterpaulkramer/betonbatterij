"""Switch platform for BetonBatterij (Layer 1 & Layer 2a).

Exposes three Hub switches reading exclusively from `CoordinatorSnapshot`:
1. `switch.betonbatterij_auto_kalibratie` (Layer 1, frozen `unique_id`).
2. `switch.betonbatterij_actieve_sturing` (Layer 2a, **no `RestoreEntity`**; HA
   `Store` is sole SSOT -> fail-safe `active_control=False` on empty/corrupt
   store).
3. `switch.betonbatterij_logees` (Layer 2a; turning on preserves `until_utc`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.components.switch import SwitchEntity
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.restore_state import RestoreEntity
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .device_info import build_hub_device_info
from .ha_bridge.snapshot import CoordinatorSnapshot

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0


class BetonBatterijAutoKalibratieSwitch(
    CoordinatorEntity["BetonBatterijCoordinator"],
    RestoreEntity,
    SwitchEntity,
):
    """Configuration switch gating weekly Sunday `03:15` MAP calibration."""

    _attr_has_entity_name = True
    _attr_translation_key = "auto_kalibratie"
    _attr_entity_category = EntityCategory.CONFIG
    _attr_icon = "mdi:tune-variant"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the Layer 1 auto-calibration switch with frozen ID."""
        super().__init__(coordinator)
        object_id = "betonbatterij_auto_kalibratie"
        self.entity_id = f"switch.{object_id}"
        self._attr_unique_id = f"{DOMAIN}_{object_id}"
        self._attr_device_info = build_hub_device_info(entry_id)

    @property
    def is_on(self) -> bool:
        """Whether automatic weekly Sunday `03:15` calibration is enabled."""
        snapshot: CoordinatorSnapshot | None = self.coordinator.data
        if snapshot is None:
            return True
        return bool(snapshot.auto_calibrate_enabled)

    async def async_added_to_hass(self) -> None:
        """Restore prior switch state (defaulting to `on` on first install)."""
        await super().async_added_to_hass()
        if not self.coordinator.has_persisted_auto_cal_pref:
            previous_state = await self.async_get_last_state()
            if previous_state is not None and previous_state.state in (
                "on",
                "off",
            ):
                await self.coordinator.async_set_auto_calibrate(
                    enabled=previous_state.state == "on", persist=True
                )
            elif not self.coordinator.auto_calibrate_enabled:
                await self.coordinator.async_set_auto_calibrate(
                    enabled=True, persist=False
                )

    async def async_turn_on(self, **kwargs: Any) -> None:
        """Enable automatic weekly calibration."""
        del kwargs
        await self.coordinator.async_set_auto_calibrate(enabled=True)

    async def async_turn_off(self, **kwargs: Any) -> None:
        """Disable automatic weekly calibration."""
        del kwargs
        await self.coordinator.async_set_auto_calibrate(enabled=False)


class BetonBatterijActieveSturingSwitch(
    CoordinatorEntity["BetonBatterijCoordinator"], SwitchEntity
):
    """Fail-safe Active control (`active_control`) switch (no `RestoreEntity`)."""

    _attr_has_entity_name = True
    _attr_translation_key = "actieve_sturing"
    _attr_entity_category = EntityCategory.CONFIG
    _attr_icon = "mdi:shield-check-outline"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the fail-safe Active control switch."""
        super().__init__(coordinator)
        self.entity_id = f"switch.{DOMAIN}_actieve_sturing"
        self._attr_unique_id = f"{entry_id}_actieve_sturing"
        self._attr_device_info = build_hub_device_info(entry_id)

    @property
    def is_on(self) -> bool:
        """Whether live actuator control (`active_control=True`) is enabled."""
        snapshot: CoordinatorSnapshot | None = self.coordinator.data
        if snapshot is None:
            return False
        return bool(snapshot.active_control)

    async def async_turn_on(self, **kwargs: Any) -> None:
        """Enable live actuator control (allow physical actuator writes)."""
        del kwargs
        await self.coordinator.async_set_active_control(enabled=True)

    async def async_turn_off(self, **kwargs: Any) -> None:
        """Disable live actuator control (block all physical actuator writes)."""
        del kwargs
        await self.coordinator.async_set_active_control(enabled=False)


class BetonBatterijLogeesSwitch(
    CoordinatorEntity["BetonBatterijCoordinator"], SwitchEntity
):
    """Guest mode (`Logees`) switch on the Hub device."""

    _attr_has_entity_name = True
    _attr_translation_key = "logees"
    _attr_icon = "mdi:account-multiple-plus-outline"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the Guest mode switch."""
        super().__init__(coordinator)
        self.entity_id = f"switch.{DOMAIN}_logees"
        self._attr_unique_id = f"{entry_id}_logees"
        self._attr_device_info = build_hub_device_info(entry_id)

    @property
    def is_on(self) -> bool:
        """Whether Guest mode is currently active."""
        snapshot: CoordinatorSnapshot | None = self.coordinator.data
        if snapshot is None:
            return False
        return bool(snapshot.guests_active)

    async def async_turn_on(self, **kwargs: Any) -> None:
        """Enable Guest mode while preserving any configured `guests_until`."""
        del kwargs
        await self.coordinator.async_set_guests(enabled=True)

    async def async_turn_off(self, **kwargs: Any) -> None:
        """Disable Guest mode."""
        del kwargs
        await self.coordinator.async_set_guests(enabled=False)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register all 3 BetonBatterij switches (1 Layer 1 + 2 Layer 2a)."""
    del hass
    coordinator = entry.runtime_data
    entry_id = entry.entry_id
    async_add_entities(
        [
            BetonBatterijAutoKalibratieSwitch(coordinator, entry_id),
            BetonBatterijActieveSturingSwitch(coordinator, entry_id),
            BetonBatterijLogeesSwitch(coordinator, entry_id),
        ]
    )
