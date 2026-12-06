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

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .entity import BetonBatterijEntity

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0


@dataclass(frozen=True, kw_only=True)
class BetonBatterijButtonEntityDescription(ButtonEntityDescription):
    """Describe a BetonBatterij Hub action button entity."""

    object_id: str
    press_fn: Callable[[BetonBatterijCoordinator], Awaitable[Any]]
    entry_scoped_unique_id: bool = False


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
    BetonBatterijButtonEntityDescription(
        key="terug_op_slim",
        translation_key="terug_op_slim",
        object_id=f"{DOMAIN}_terug_op_slim",
        icon="mdi:restore",
        press_fn=lambda coordinator: coordinator.async_clear_all_overrides(),
        entry_scoped_unique_id=True,
    ),
)


class BetonBatterijActionButton(BetonBatterijEntity, ButtonEntity):
    """Button entity invoking a BetonBatterij coordinator action."""

    entity_description: BetonBatterijButtonEntityDescription

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        description: BetonBatterijButtonEntityDescription,
    ) -> None:
        """Initialize the action button with its frozen `unique_id`."""
        self.entity_description = description
        unique_id = (
            f"{entry_id}_{description.key}"
            if description.entry_scoped_unique_id
            else f"{DOMAIN}_{description.object_id}"
        )
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"button.{description.object_id}",
            unique_id=unique_id,
        )

    async def async_press(self) -> None:
        """Execute the button's coordinator action."""
        await self.entity_description.press_fn(self.coordinator)


async def async_setup_entry(
    hass: HomeAssistant,  # noqa: ARG001
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register all 5 BetonBatterij Hub action buttons."""
    coordinator = entry.runtime_data
    entry_id = entry.entry_id
    async_add_entities(
        BetonBatterijActionButton(coordinator, entry_id, description)
        for description in BUTTON_DESCRIPTIONS
    )
