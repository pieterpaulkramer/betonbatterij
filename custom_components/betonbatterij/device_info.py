"""Home Assistant DeviceInfo builders and Hub pre-registration (Layer 1 + 2a).

Defines 11 structured Home Assistant devices (1 Hub + 1 Domestic Hot Water
sub-device + 9 per-room Zone sub-devices linked via `via_device_id`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import device_registry
from homeassistant.helpers.device_registry import DeviceInfo

from .const import DOMAIN, VERSION, ZONE_DISPLAY_NAMES_NL

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

_LAYER1_ZONE_ALIAS: dict[str, str] = {"kt": "kantoor"}
_HUB_NAME: str = "BetonBatterij"
_HUB_MANUFACTURER: str = "BetonBatterij"
_HUB_MODEL: str = "Digital Twin & EPEX-Regelaar (Laag 1 + 2a)"

__all__ = [
    "build_dhw_device_info",
    "build_hub_device_info",
    "build_zone_device_info",
    "canonical_zone_key",
    "register_hub_device",
    "resolve_coordinator_hub_device_id",
    "resolve_hub_device_id",
]


def resolve_hub_device_id(hass: HomeAssistant, entry_id: str) -> str | None:
    """Resolve the Home Assistant Device Registry ID for the Hub device."""
    hub_ident = (DOMAIN, entry_id)
    registry = device_registry.async_get(hass)
    device_entry = registry.async_get_device(identifiers={hub_ident})
    if device_entry is not None and device_entry.id:
        return str(device_entry.id)
    return None


def resolve_coordinator_hub_device_id(
    coordinator: BetonBatterijCoordinator, entry_id: str
) -> str | None:
    """Return the Hub Device Registry ID cached on `coordinator` or in HA."""
    if coordinator.hub_device_id:
        return coordinator.hub_device_id
    return resolve_hub_device_id(coordinator.hass, entry_id)


def canonical_zone_key(zone_key: str) -> str:
    """Normalize a Layer 1 or Layer 2a zone key to its canonical 9-zone key."""
    return _LAYER1_ZONE_ALIAS.get(zone_key, zone_key)


def build_hub_device_info(entry_id: str) -> DeviceInfo:
    """Build Home Assistant `DeviceInfo` for the central BetonBatterij Hub."""
    return DeviceInfo(
        identifiers={(DOMAIN, entry_id)},
        name=_HUB_NAME,
        manufacturer=_HUB_MANUFACTURER,
        model=_HUB_MODEL,
        sw_version=VERSION,
    )


def build_dhw_device_info(
    entry_id: str, *, via_device_id: str | None = None
) -> DeviceInfo:
    """Build Home Assistant `DeviceInfo` for the Warmtapwater (DHW) sub-device."""
    info_kwargs: dict[str, Any] = {
        "identifiers": {(DOMAIN, f"{entry_id}_dhw")},
        "name": "BetonBatterij Warmtapwater",
        "manufacturer": _HUB_MANUFACTURER,
        "model": "SWW-Boiler & Legionella-Regelaar",
        "sw_version": VERSION,
    }
    if via_device_id:
        info_kwargs["via_device_id"] = via_device_id
    return DeviceInfo(**info_kwargs)


def build_zone_device_info(
    entry_id: str, zone_key: str, *, via_device_id: str | None = None
) -> DeviceInfo:
    """Build Home Assistant `DeviceInfo` for one of the 9 heating zones."""
    canonical = canonical_zone_key(zone_key)
    label = ZONE_DISPLAY_NAMES_NL.get(canonical)
    if label is None:
        raise ValueError(f"Unknown BetonBatterij zone key: {zone_key!r}")
    info_kwargs: dict[str, Any] = {
        "identifiers": {(DOMAIN, f"{entry_id}_zone_{canonical}")},
        "name": f"BetonBatterij {label}",
        "manufacturer": _HUB_MANUFACTURER,
        "model": f"Verwarmingszone ({canonical})",
        "sw_version": VERSION,
    }
    if via_device_id:
        info_kwargs["via_device_id"] = via_device_id
    return DeviceInfo(**info_kwargs)


@callback
def register_hub_device(hass: HomeAssistant, entry: ConfigEntry) -> str | None:
    """Pre-register the Hub parent device synchronously before platform setup."""
    entry_id = entry.entry_id
    registry = device_registry.async_get(hass)
    device_entry = registry.async_get_or_create(
        config_entry_id=entry_id,
        identifiers={(DOMAIN, entry_id)},
        name=_HUB_NAME,
        manufacturer=_HUB_MANUFACTURER,
        model=_HUB_MODEL,
        sw_version=VERSION,
    )
    return str(device_entry.id) if device_entry.id else None
