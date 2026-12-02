"""Select platform for BetonBatterij (`select.betonbatterij_systeem_modus`).

Exposes the top-level 4-mode selector (`slim`, `basis`, `afwezig`, `zomer`) on
the central Hub device, reading exclusively from `CoordinatorSnapshot` and
delegating mutations to `BetonBatterijCoordinator.async_set_system_mode`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .device_info import build_hub_device_info
from .domain.layer2_contracts import SystemMode
from .ha_bridge import _ha_compat as ha
from .ha_bridge.snapshot import CoordinatorSnapshot

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0

_SYSTEM_MODE_OPTIONS: tuple[str, ...] = (
    str(SystemMode.SLIM),
    str(SystemMode.BASIS),
    str(SystemMode.AFWEZIG),
    str(SystemMode.ZOMER),
)


class BetonBatterijSysteemModusSelect(
    ha.CoordinatorEntity["BetonBatterijCoordinator"], ha.SelectEntity
):
    """Top-level BetonBatterij operating-mode selector on the Hub device."""

    _attr_has_entity_name = True
    _attr_translation_key = "systeem_modus"
    _attr_icon = "mdi:home-thermometer"
    _unrecorded_attributes = frozenset(
        {
            "effective_mode",
            "fallback_basis_active",
            "manual_summer_lock",
        }
    )

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the system-mode select entity."""
        super().__init__(coordinator)
        self.entity_id = f"select.{DOMAIN}_systeem_modus"
        self._attr_unique_id = f"{entry_id}_systeem_modus"
        self._attr_device_info = build_hub_device_info(entry_id)
        self._attr_options = list(_SYSTEM_MODE_OPTIONS)

    @property
    def current_option(self) -> str:
        """Return the configured `SystemMode` string from snapshot."""
        snapshot: CoordinatorSnapshot | None = self.coordinator.data
        if snapshot is None:
            return str(SystemMode.SLIM)
        return str(snapshot.mode.configured_mode)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose effective mode, fallback-to-Basis status, and summer lock."""
        snapshot: CoordinatorSnapshot | None = self.coordinator.data
        if snapshot is None:
            return {
                "effective_mode": str(SystemMode.SLIM),
                "fallback_basis_active": False,
                "manual_summer_lock": False,
            }
        return {
            "effective_mode": str(snapshot.mode.effective_mode),
            "fallback_basis_active": bool(snapshot.mode.fallback_basis),
            "manual_summer_lock": bool(snapshot.mode.manual_summer_lock),
        }

    async def async_select_option(self, option: str) -> None:
        """Validate and switch BetonBatterij to the selected `SystemMode`."""
        try:
            system_mode = SystemMode(option)
        except ValueError as err:
            raise ha.ServiceValidationError(
                f"Unsupported BetonBatterij system mode: {option!r}"
            ) from err
        await self.coordinator.async_set_system_mode(system_mode)


async def async_setup_entry(
    hass: ha.HomeAssistant,
    entry: BetonBatterijConfigEntry,
    async_add_entities: ha.AddConfigEntryEntitiesCallback,
) -> None:
    """Register the BetonBatterij system-mode select entity."""
    del hass
    async_add_entities(
        [BetonBatterijSysteemModusSelect(entry.runtime_data, entry.entry_id)]
    )
