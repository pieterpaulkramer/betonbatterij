"""Binary sensor platform for BetonBatterij (Hub + Warmtapwater sub-device).

Registers four binary sensors reading exclusively from `CoordinatorSnapshot`:
- Hub (`build_hub_device_info`): `probleem`, `override_actief`.
- Warmtapwater (`build_dhw_device_info`): `sww_actief`, `legionella_actief`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
    BinarySensorEntityDescription,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .entity import BetonBatterijEntity
from .ha_bridge.snapshot import CoordinatorSnapshot

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0


def _probleem_attrs(snapshot: CoordinatorSnapshot | None) -> dict[str, Any]:
    problem_codes = list(snapshot.active_problem_codes) if snapshot is not None else []
    return {
        "active_problem_codes": problem_codes,
        "count": len(problem_codes),
    }


def _override_actief_attrs(snapshot: CoordinatorSnapshot | None) -> dict[str, Any]:
    if snapshot is None:
        return {"active_zones": [], "mhi_override_active": False}
    return {
        "active_zones": [zone_key.value for zone_key in snapshot.active_override_zones],
        "mhi_override_active": snapshot.mhi_override_active,
    }


@dataclass(frozen=True, kw_only=True)
class BetonBatterijBinarySensorDescription(BinarySensorEntityDescription):
    """Declarative specification for one Hub or Warmtapwater binary sensor."""

    is_on_fn: Callable[[CoordinatorSnapshot], bool]
    attrs_fn: Callable[[CoordinatorSnapshot | None], dict[str, Any]] | None = None
    device_scope: Literal["hub", "dhw"] = "hub"


BINARY_SENSOR_DESCRIPTIONS: tuple[BetonBatterijBinarySensorDescription, ...] = (
    BetonBatterijBinarySensorDescription(
        key="probleem",
        translation_key="probleem",
        device_class=BinarySensorDeviceClass.PROBLEM,
        is_on_fn=lambda snap: bool(snap.active_problem_codes),
        attrs_fn=_probleem_attrs,
    ),
    BetonBatterijBinarySensorDescription(
        key="override_actief",
        translation_key="override_actief",
        icon="mdi:hand-back-right",
        is_on_fn=lambda snap: bool(
            snap.active_override_zones or snap.mhi_override_active
        ),
        attrs_fn=_override_actief_attrs,
    ),
    BetonBatterijBinarySensorDescription(
        key="sww_actief",
        translation_key="sww_actief",
        device_class=BinarySensorDeviceClass.RUNNING,
        icon="mdi:water-boiler",
        device_scope="dhw",
        is_on_fn=lambda snap: snap.dhw_active,
    ),
    BetonBatterijBinarySensorDescription(
        key="legionella_actief",
        translation_key="legionella_actief",
        device_class=BinarySensorDeviceClass.RUNNING,
        icon="mdi:water-thermometer",
        device_scope="dhw",
        is_on_fn=lambda snap: snap.legionella_active,
    ),
)


class BetonBatterijBinarySensor(BetonBatterijEntity, BinarySensorEntity):
    """Declarative binary sensor backed strictly by `CoordinatorSnapshot`."""

    entity_description: BetonBatterijBinarySensorDescription
    _unrecorded_attributes = frozenset(
        {"active_problem_codes", "count", "active_zones", "mhi_override_active"}
    )

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        description: BetonBatterijBinarySensorDescription,
    ) -> None:
        """Initialize the binary sensor from its declarative description."""
        self.entity_description = description
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"binary_sensor.{DOMAIN}_{description.key}",
            unique_id=f"{entry_id}_{description.key}",
            translation_key=description.translation_key or description.key,
            device_scope=description.device_scope,
        )

    @property
    def is_on(self) -> bool:
        """Return True when the binary sensor condition holds in snapshot."""
        snap = self.snapshot
        return self.entity_description.is_on_fn(snap) if snap is not None else False

    @property
    def extra_state_attributes(self) -> dict[str, Any] | None:
        """Return optional extra state attributes when defined on description."""
        attrs_fn = self.entity_description.attrs_fn
        return attrs_fn(self.snapshot) if attrs_fn is not None else None


async def async_setup_entry(
    hass: HomeAssistant,  # noqa: ARG001
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register all 4 BetonBatterij binary sensors (2 Hub + 2 Warmtapwater)."""
    coordinator = entry.runtime_data
    entry_id = entry.entry_id
    async_add_entities(
        BetonBatterijBinarySensor(coordinator, entry_id, description)
        for description in BINARY_SENSOR_DESCRIPTIONS
    )
