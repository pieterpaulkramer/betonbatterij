"""Select platform for BetonBatterij (`select.betonbatterij_systeem_modus`).

Exposes the top-level 3-mode selector (`slim`, `afwezig`, `zomer`) on
the central Hub device, reading exclusively from `CoordinatorSnapshot` and
delegating mutations to `BetonBatterijCoordinator.async_set_system_mode`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.components.select import SelectEntity
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .domain.control_contracts import SystemMode
from .entity import BetonBatterijEntity

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0

_SYSTEM_MODE_OPTIONS: tuple[str, ...] = (
    str(SystemMode.SLIM),
    str(SystemMode.AFWEZIG),
    str(SystemMode.ZOMER),
)


class BetonBatterijSysteemModusSelect(BetonBatterijEntity, SelectEntity):
    """Top-level BetonBatterij operating-mode selector on the Hub device."""

    _attr_translation_key = "systeem_modus"
    _attr_icon = "mdi:home-thermometer"
    _unrecorded_attributes = frozenset({"effective_mode", "manual_summer_lock"})

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the system-mode select entity."""
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"select.{DOMAIN}_systeem_modus",
            unique_id=f"{entry_id}_systeem_modus",
        )
        self._attr_options = list(_SYSTEM_MODE_OPTIONS)

    @property
    def current_option(self) -> str:
        """Return the configured `SystemMode` string from snapshot."""
        snap = self.snapshot
        return (
            str(snap.mode.configured_mode) if snap is not None else str(SystemMode.SLIM)
        )

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose effective mode and summer lock status."""
        snap = self.snapshot
        if snap is None:
            return {
                "effective_mode": str(SystemMode.SLIM),
                "manual_summer_lock": False,
            }
        return {
            "effective_mode": str(snap.mode.effective_mode),
            "manual_summer_lock": snap.mode.manual_summer_lock,
        }

    async def async_select_option(self, option: str) -> None:
        """Validate and switch BetonBatterij to the selected `SystemMode`."""
        try:
            system_mode = SystemMode(option)
        except ValueError as err:
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="unsupported_system_mode",
                translation_placeholders={"option": str(option)},
            ) from err
        await self.coordinator.async_set_system_mode(system_mode)


async def async_setup_entry(
    hass: HomeAssistant,  # noqa: ARG001
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register the BetonBatterij system-mode select entity."""
    async_add_entities(
        [BetonBatterijSysteemModusSelect(entry.runtime_data, entry.entry_id)]
    )
