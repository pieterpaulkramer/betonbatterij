"""Home Assistant DeviceInfo builders and Hub pre-registration (Layer 1 + 2a).

Implements Choice R2 (`design/laag-2a/06 §2.4`): 11 structured Home Assistant
devices (1 Hub + 1 Domestic Hot Water sub-device + 9 per-room Zone sub-devices
linked via `via_device_id`) while preserving 100% of existing Layer 1
`unique_id`s and Long-Term Statistics.

100% HACS-neutral and offline-testable via `ha_bridge._ha_compat`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from .const import DOMAIN, VERSION, ZONE_DISPLAY_NAMES_NL
from .ha_bridge._ha_compat import DeviceInfo, device_registry

_LOGGER = logging.getLogger(__name__)

_LAYER1_ZONE_ALIAS: dict[str, str] = {"kt": "kantoor"}
_HUB_NAME: str = "BetonBatterij"
_HUB_MANUFACTURER: str = "BetonBatterij"
_HUB_MODEL: str = "Digital Twin & EPEX-Regelaar (Laag 1 + 2a)"

__all__ = [
    "async_register_hub_device",
    "build_device_info",
    "build_dhw_device_info",
    "build_hub_device_info",
    "build_zone_device_info",
    "canonical_zone_key",
    "resolve_coordinator_hub_device_id",
    "resolve_hub_device_id",
]


def _extract_device_id(device_entry: Any) -> str | None:
    """Extract a non-empty string registry ID from a HA `DeviceEntry` or dict."""
    if isinstance(device_entry, Mapping):
        raw_id = device_entry.get("id")
    else:
        raw_id = getattr(device_entry, "id", None)
    if isinstance(raw_id, str) and raw_id:
        return raw_id
    return None


def resolve_hub_device_id(hass: Any, entry_id: str) -> str | None:
    """Resolve the Home Assistant Device Registry ID for the Hub device.

    Uses Home Assistant 2026.8+ `device_registry.async_get_device_id_by_identifier`
    when available, falling back to `DeviceRegistry.async_get_device`.
    """
    hub_ident = (DOMAIN, entry_id)
    try:
        helper = getattr(device_registry, "async_get_device_id_by_identifier", None)
        if callable(helper):
            resolved = helper(hass, hub_ident, config_entry_id=entry_id)
            if isinstance(resolved, str) and resolved:
                return resolved
        registry = device_registry.async_get(hass)
        if registry is not None and hasattr(registry, "async_get_device"):
            return _extract_device_id(
                registry.async_get_device(identifiers={hub_ident})
            )
    except Exception as err:
        _LOGGER.debug(
            "Unable to resolve Hub device ID for entry %s: %s",
            entry_id,
            err,
        )
    return None


def resolve_coordinator_hub_device_id(coordinator: Any, entry_id: str) -> str | None:
    """Return the Hub Device Registry ID cached on `coordinator` or in HA."""
    cached = getattr(coordinator, "hub_device_id", None)
    if isinstance(cached, str) and cached:
        return cached
    hass = getattr(coordinator, "hass", None)
    if hass is None:
        return None
    return resolve_hub_device_id(hass, entry_id)


def canonical_zone_key(zone_key: str) -> str:
    """Normalize a Layer 1 or Layer 2a zone key to its canonical 9-zone key.

    Maps Layer 1's short attic-office key `"kt"` to `"kantoor"` so Layer 1
    zone sensors and Layer 2a `climate.betonbatterij_kantoor` share the exact
    same Home Assistant sub-device.

    Args:
        zone_key: Raw zone identifier (e.g. `"wk"`, `"kt"`, `"kantoor"`).

    Returns:
        Canonical zone key present in `const.CANONICAL_ZONE_KEYS`.
    """
    return _LAYER1_ZONE_ALIAS.get(zone_key, zone_key)


def build_hub_device_info(entry_id: str) -> DeviceInfo:
    """Build Home Assistant `DeviceInfo` for the central BetonBatterij Hub.

    Intentionally omits `via_device_id` (never sets `via_device_id=None`) as
    required for top-level parent devices in Home Assistant's device registry.

    Args:
        entry_id: Active `ConfigEntry.entry_id`.

    Returns:
        Hub `DeviceInfo` with `identifiers={(DOMAIN, entry_id)}`.
    """
    return DeviceInfo(
        identifiers={(DOMAIN, entry_id)},
        name=_HUB_NAME,
        manufacturer=_HUB_MANUFACTURER,
        model=_HUB_MODEL,
        sw_version=VERSION,
    )


def build_device_info(entry_id: str) -> DeviceInfo:
    """Backward-compatible Layer 1 alias for `build_hub_device_info`."""
    return build_hub_device_info(entry_id)


def build_dhw_device_info(
    entry_id: str, *, via_device_id: str | None = None
) -> DeviceInfo:
    """Build Home Assistant `DeviceInfo` for the Warmtapwater (DHW) sub-device.

    Args:
        entry_id: Active `ConfigEntry.entry_id`.
        via_device_id: Optional Hub Device Registry ID (`DeviceEntry.id`).

    Returns:
        Sub-device `DeviceInfo` linked to the Hub via `via_device_id`.
    """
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
    """Build Home Assistant `DeviceInfo` for one of the 9 heating zones.

    Normalizes `"kt"` to `"kantoor"` and uses HACS-neutral display labels from
    `const.ZONE_DISPLAY_NAMES_NL`.

    Args:
        entry_id: Active `ConfigEntry.entry_id`.
        zone_key: Canonical 9-zone key or Layer 1 alias (`"kt"`).
        via_device_id: Optional Hub Device Registry ID (`DeviceEntry.id`).

    Returns:
        Zone sub-device `DeviceInfo` linked to the Hub via `via_device_id`.

    Raises:
        ValueError: If `zone_key` does not resolve to a canonical zone.
    """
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


async def async_register_hub_device(hass: Any, entry: Any) -> str | None:
    """Pre-register the Hub parent device before parallel platform setup.

    Prevents `via_device_id` registration races when Home Assistant loads all
    8 platforms concurrently via `async_forward_entry_setups`, and returns the
    registered Hub `DeviceEntry.id` for sub-device `DeviceInfo` links. Safely
    degrades to returning `None` when invoked with minimal offline test stubs.

    Args:
        hass: Home Assistant instance (or offline test stub).
        entry: Active `ConfigEntry` (or `entry_id` string).

    Returns:
        The Hub's Device Registry ID string, or `None` if unavailable.
    """
    entry_id = str(getattr(entry, "entry_id", entry))
    try:
        registry = device_registry.async_get(hass)
        if registry is None or not hasattr(registry, "async_get_or_create"):
            return None
        device_entry = registry.async_get_or_create(
            config_entry_id=entry_id,
            identifiers={(DOMAIN, entry_id)},
            name=_HUB_NAME,
            manufacturer=_HUB_MANUFACTURER,
            model=_HUB_MODEL,
            sw_version=VERSION,
        )
        return _extract_device_id(device_entry)
    except Exception as err:
        _LOGGER.debug(
            "Skipping Hub device pre-registration for entry %s: %s",
            entry_id,
            err,
        )
        return None
