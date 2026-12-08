"""Number platform for BetonBatterij (`number.betonbatterij_comfort_waarde`).

Exposes the continuous comfort-vs-EPEX weighting slider (`5..100 ct/h`, step
`5`, default `25`) attached to the central Hub device, reading exclusively from
the typed `CoordinatorSnapshot`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.components.number import NumberEntity, NumberMode
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import BetonBatterijConfigEntry
from .const import (
    COMFORT_PRESETS_CT_H,
    COMFORT_VALUE_DEFAULT_CT_H,
    COMFORT_VALUE_MAX_CT_H,
    COMFORT_VALUE_MIN_CT_H,
    COMFORT_VALUE_STEP_CT_H,
    DOMAIN,
)
from .domain import primitives
from .entity import BetonBatterijEntity

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0


class BetonBatterijComfortWaardeNumber(BetonBatterijEntity, NumberEntity):
    """Comfort-vs-EPEX weighting slider (`5..100 ct/h`, default `25`)."""

    _attr_translation_key = "comfort_waarde"
    _attr_icon = "mdi:scale-balance"
    _attr_native_min_value = COMFORT_VALUE_MIN_CT_H
    _attr_native_max_value = COMFORT_VALUE_MAX_CT_H
    _attr_native_step = COMFORT_VALUE_STEP_CT_H
    _attr_native_unit_of_measurement = "ct/h"
    _attr_mode = NumberMode.SLIDER
    _attr_entity_category = EntityCategory.CONFIG
    _unrecorded_attributes = frozenset({"presets", "active_preset"})

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the Hub comfort-value number entity."""
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"number.{DOMAIN}_comfort_waarde",
            unique_id=f"{entry_id}_comfort_waarde",
        )

    @property
    def native_value(self) -> float:
        """Return the active comfort weighting [ct/h] from snapshot."""
        snap = self.snapshot
        if snap is not None and primitives.is_finite_float(
            snap.comfort_value_ct_per_c2h
        ):
            return snap.comfort_value_ct_per_c2h
        return COMFORT_VALUE_DEFAULT_CT_H

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose named comfort presets and the currently matched preset."""
        current_value = self.native_value
        active_preset: str | None = None
        for preset_name, preset_value in COMFORT_PRESETS_CT_H.items():
            if abs(current_value - preset_value) <= 1e-6:
                active_preset = preset_name
                break
        return {
            "presets": dict(COMFORT_PRESETS_CT_H),
            "active_preset": active_preset,
        }

    async def async_set_native_value(self, value: float) -> None:
        """Persist a new comfort weighting and trigger immediate replanning."""
        if not primitives.is_finite_float(value):
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="invalid_comfort_value",
                translation_placeholders={"value": repr(value)},
            )
        await self.coordinator.async_set_comfort_value(float(value))


async def async_setup_entry(
    hass: HomeAssistant,  # noqa: ARG001
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register the BetonBatterij comfort-value number entity."""
    async_add_entities(
        [BetonBatterijComfortWaardeNumber(entry.runtime_data, entry.entry_id)]
    )
