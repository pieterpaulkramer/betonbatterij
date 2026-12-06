"""Number platform for BetonBatterij (`number.betonbatterij_comfort_waarde`).

Exposes the continuous comfort-vs-EPEX weighting slider (`5..100 ct/u`, step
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
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from . import BetonBatterijConfigEntry
from .const import (
    COMFORT_PRESETS_CT_H,
    COMFORT_VALUE_DEFAULT_CT_H,
    COMFORT_VALUE_MAX_CT_H,
    COMFORT_VALUE_MIN_CT_H,
    COMFORT_VALUE_STEP_CT_H,
    DOMAIN,
)
from .device_info import build_hub_device_info
from .domain import time_utils
from .ha_bridge.snapshot import CoordinatorSnapshot

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0

_PRESETS_INT: dict[str, int] = {
    preset_name: round(preset_value)
    for preset_name, preset_value in COMFORT_PRESETS_CT_H.items()
}


class BetonBatterijComfortWaardeNumber(
    CoordinatorEntity["BetonBatterijCoordinator"], NumberEntity
):
    """Comfort-vs-EPEX weighting slider (`5..100 ct/u`, default `25`)."""

    _attr_has_entity_name = True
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
        super().__init__(coordinator)
        self.entity_id = f"number.{DOMAIN}_comfort_waarde"
        self._attr_unique_id = f"{entry_id}_comfort_waarde"
        self._attr_device_info = build_hub_device_info(entry_id)

    @property
    def native_value(self) -> float:
        """Return the active comfort weighting [ct/u] from snapshot."""
        snapshot: CoordinatorSnapshot | None = self.coordinator.data
        if snapshot is not None and time_utils.is_finite_float(
            snapshot.comfort_value_ct_per_c2h
        ):
            return float(snapshot.comfort_value_ct_per_c2h)
        return float(COMFORT_VALUE_DEFAULT_CT_H)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose named comfort presets and the currently matched preset."""
        current_value = self.native_value
        active_preset: str | None = None
        for preset_name, preset_value in _PRESETS_INT.items():
            if abs(current_value - float(preset_value)) <= 1e-6:
                active_preset = preset_name
                break
        return {"presets": dict(_PRESETS_INT), "active_preset": active_preset}

    async def async_set_native_value(self, value: float) -> None:
        """Persist a new comfort weighting and trigger immediate replanning."""
        if not time_utils.is_finite_float(value):
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="invalid_comfort_value",
                translation_placeholders={"value": repr(value)},
            )
        await self.coordinator.async_set_comfort_value(float(value))


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register the BetonBatterij comfort-value number entity."""
    del hass
    async_add_entities(
        [BetonBatterijComfortWaardeNumber(entry.runtime_data, entry.entry_id)]
    )
