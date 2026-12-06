"""Switch platform for BetonBatterij (Layer 1 & Layer 2a).

Exposes three Hub switches reading exclusively from `CoordinatorSnapshot`:
1. `switch.betonbatterij_auto_kalibratie` (Layer 1, frozen `unique_id`).
2. `switch.betonbatterij_actieve_sturing` (Layer 2a, **no `RestoreEntity`**; HA
   `Store` is sole SSOT -> fail-safe `active_control=False` on empty/corrupt
   store).
3. `switch.betonbatterij_logees` (Layer 2a; turning on preserves `until_utc`).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from homeassistant.components.switch import SwitchEntity, SwitchEntityDescription
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.restore_state import RestoreEntity

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .entity import BetonBatterijEntity
from .ha_bridge.snapshot import CoordinatorSnapshot

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0


class BetonBatterijAutoKalibratieSwitch(
    BetonBatterijEntity,
    RestoreEntity,
    SwitchEntity,
):
    """Configuration switch gating weekly Sunday `03:15` MAP calibration."""

    _attr_translation_key = "auto_kalibratie"
    _attr_entity_category = EntityCategory.CONFIG
    _attr_icon = "mdi:tune-variant"

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the Layer 1 auto-calibration switch with frozen ID."""
        object_id = "betonbatterij_auto_kalibratie"
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"switch.{object_id}",
            unique_id=f"{DOMAIN}_{object_id}",
        )

    @property
    def is_on(self) -> bool:
        """Whether automatic weekly Sunday `03:15` calibration is enabled."""
        snap = self.snapshot
        return snap.auto_calibrate_enabled if snap is not None else True

    async def async_added_to_hass(self) -> None:
        """Restore prior switch state (defaulting to `on` on first install)."""
        await super().async_added_to_hass()
        if not self.coordinator.has_persisted_auto_cal_pref:
            previous_state = await self.async_get_last_state()
            if previous_state is not None and previous_state.state in ("on", "off"):
                await self.coordinator.async_set_auto_calibrate(
                    enabled=previous_state.state == "on", persist=True
                )
            elif not self.coordinator.auto_calibrate_enabled:
                await self.coordinator.async_set_auto_calibrate(
                    enabled=True, persist=False
                )

    async def async_turn_on(self, **_kwargs: Any) -> None:
        """Enable automatic weekly calibration."""
        await self.coordinator.async_set_auto_calibrate(enabled=True)

    async def async_turn_off(self, **_kwargs: Any) -> None:
        """Disable automatic weekly calibration."""
        await self.coordinator.async_set_auto_calibrate(enabled=False)


@dataclass(frozen=True, kw_only=True)
class BetonBatterijSwitchEntityDescription(SwitchEntityDescription):
    """Declarative specification for a fail-safe Layer 2a Hub switch."""

    is_on_fn: Callable[[CoordinatorSnapshot], bool]
    turn_on_fn: Callable[[BetonBatterijCoordinator], Awaitable[None]]
    turn_off_fn: Callable[[BetonBatterijCoordinator], Awaitable[None]]


L2_SWITCH_DESCRIPTIONS: tuple[BetonBatterijSwitchEntityDescription, ...] = (
    BetonBatterijSwitchEntityDescription(
        key="actieve_sturing",
        translation_key="actieve_sturing",
        entity_category=EntityCategory.CONFIG,
        icon="mdi:shield-check-outline",
        is_on_fn=lambda snap: snap.active_control,
        turn_on_fn=lambda coord: coord.async_set_active_control(enabled=True),
        turn_off_fn=lambda coord: coord.async_set_active_control(enabled=False),
    ),
    BetonBatterijSwitchEntityDescription(
        key="logees",
        translation_key="logees",
        icon="mdi:account-multiple-plus-outline",
        is_on_fn=lambda snap: snap.guests_active,
        turn_on_fn=lambda coord: coord.async_set_guests(enabled=True),
        turn_off_fn=lambda coord: coord.async_set_guests(enabled=False),
    ),
)


class BetonBatterijControlSwitch(BetonBatterijEntity, SwitchEntity):
    """Fail-safe Layer 2a Hub switch backed by HA `Store` (no `RestoreEntity`)."""

    entity_description: BetonBatterijSwitchEntityDescription

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        description: BetonBatterijSwitchEntityDescription,
    ) -> None:
        """Initialize the Layer 2a Hub switch."""
        self.entity_description = description
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"switch.{DOMAIN}_{description.key}",
            unique_id=f"{entry_id}_{description.key}",
            translation_key=description.translation_key or description.key,
        )

    @property
    def is_on(self) -> bool:
        """Return whether the control toggle is currently enabled in snapshot."""
        snap = self.snapshot
        return self.entity_description.is_on_fn(snap) if snap is not None else False

    async def async_turn_on(self, **_kwargs: Any) -> None:
        """Enable this control toggle via the coordinator."""
        await self.entity_description.turn_on_fn(self.coordinator)

    async def async_turn_off(self, **_kwargs: Any) -> None:
        """Disable this control toggle via the coordinator."""
        await self.entity_description.turn_off_fn(self.coordinator)


async def async_setup_entry(
    hass: HomeAssistant,  # noqa: ARG001
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register all 3 BetonBatterij switches (1 Layer 1 + 2 Layer 2a)."""
    coordinator = entry.runtime_data
    entry_id = entry.entry_id
    async_add_entities(
        [
            BetonBatterijAutoKalibratieSwitch(coordinator, entry_id),
            *(
                BetonBatterijControlSwitch(coordinator, entry_id, description)
                for description in L2_SWITCH_DESCRIPTIONS
            ),
        ]
    )
