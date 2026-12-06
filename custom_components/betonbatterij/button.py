"""Button platform for BetonBatterij (Layer 1 maintenance & Layer 2a reset).

Provides 4 Layer 1 maintenance action buttons (frozen `unique_id`s: manual MAP
calibration, snapshot rollback, Day-1 prior reset, CSV export) plus 1 Layer 2a
Hub action button (`button.betonbatterij_terug_op_slim`).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from homeassistant.components.button import ButtonEntity, ButtonEntityDescription
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .device_info import build_hub_device_info

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0


@dataclass(frozen=True, kw_only=True)
class BetonBatterijButtonEntityDescription(ButtonEntityDescription):
    """Describe a BetonBatterij Layer 1 action button entity."""

    object_id: str
    press_fn: Callable[[BetonBatterijCoordinator], Awaitable[Any]]


BUTTON_DESCRIPTIONS: tuple[BetonBatterijButtonEntityDescription, ...] = (
    BetonBatterijButtonEntityDescription(
        key="herbereken_parameters",
        translation_key="herbereken_parameters",
        object_id="betonbatterij_herbereken_parameters",
        entity_category=EntityCategory.CONFIG,
        icon="mdi:calculator-variant",
        press_fn=lambda coordinator: coordinator.async_trigger_manual_calibration(),
    ),
    BetonBatterijButtonEntityDescription(
        key="rollback_parameters",
        translation_key="rollback_parameters",
        object_id="betonbatterij_rollback_parameters",
        entity_category=EntityCategory.CONFIG,
        icon="mdi:undo-variant",
        press_fn=lambda coordinator: coordinator.async_trigger_rollback(),
    ),
    BetonBatterijButtonEntityDescription(
        key="reset_parameters",
        translation_key="reset_parameters",
        object_id="betonbatterij_reset_parameters",
        entity_category=EntityCategory.CONFIG,
        icon="mdi:restore",
        press_fn=lambda coordinator: coordinator.async_trigger_reset(),
    ),
    BetonBatterijButtonEntityDescription(
        key="exporteer_csv",
        translation_key="exporteer_csv",
        object_id="betonbatterij_exporteer_csv",
        entity_category=EntityCategory.DIAGNOSTIC,
        icon="mdi:file-delimited-outline",
        press_fn=lambda coordinator: coordinator.async_trigger_export_csv(),
    ),
)


class BetonBatterijActionButton(
    CoordinatorEntity["BetonBatterijCoordinator"], ButtonEntity
):
    """Button entity invoking an executor-backed Layer 1 maintenance action."""

    _attr_has_entity_name = True
    entity_description: BetonBatterijButtonEntityDescription

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        description: BetonBatterijButtonEntityDescription,
    ) -> None:
        """Initialize the Layer 1 action button with frozen `unique_id`."""
        super().__init__(coordinator)
        self.entity_description = description
        self.entity_id = f"button.{description.object_id}"
        self._attr_unique_id = f"{DOMAIN}_{description.object_id}"
        self._attr_device_info = build_hub_device_info(entry_id)

    async def async_press(self) -> None:
        """Execute the button's coordinator action."""
        await self.entity_description.press_fn(self.coordinator)


class BetonBatterijTerugOpSlimButton(
    CoordinatorEntity["BetonBatterijCoordinator"], ButtonEntity
):
    """One-click Layer 2a button clearing all manual overrides (*Terug op Slim*)."""

    _attr_has_entity_name = True
    _attr_translation_key = "terug_op_slim"
    _attr_icon = "mdi:restore"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the clear-all-overrides button on the Hub device."""
        super().__init__(coordinator)
        self.entity_id = f"button.{DOMAIN}_terug_op_slim"
        self._attr_unique_id = f"{entry_id}_terug_op_slim"
        self._attr_device_info = build_hub_device_info(entry_id)

    async def async_press(self) -> None:
        """Atomically clear all room overrides, boosts, and attic-AC override."""
        await self.coordinator.async_clear_all_overrides()


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register all 4 Layer 1 + 1 Layer 2a BetonBatterij action buttons."""
    del hass
    coordinator = entry.runtime_data
    entry_id = entry.entry_id
    entities: list[ButtonEntity] = [
        BetonBatterijActionButton(coordinator, entry_id, description)
        for description in BUTTON_DESCRIPTIONS
    ]
    entities.append(BetonBatterijTerugOpSlimButton(coordinator, entry_id))
    async_add_entities(entities)
