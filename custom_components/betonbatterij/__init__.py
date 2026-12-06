"""BetonBatterij Home Assistant Custom Integration.

Runtime `homeassistant.*` imports are guarded strictly on `ModuleNotFoundError`
so offline standalone scripts (`mock_house.py`, `e2e_smoke_test.py`) and
pure-Python `domain/` imports succeed without Home Assistant while real Home
Assistant Core setups fail loudly on any renamed API symbol.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .const import DOMAIN
from .const import PLATFORMS as _CONST_PLATFORMS

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.const import Platform
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import ConfigType

    from .ha_bridge.coordinator import BetonBatterijCoordinator

    type BetonBatterijConfigEntry = ConfigEntry[BetonBatterijCoordinator]
else:
    type BetonBatterijConfigEntry = Any

try:
    from homeassistant.const import Platform as _HAPlatform
    from homeassistant.helpers import config_validation as _cv
except ModuleNotFoundError as _err:
    if _err.name != "homeassistant" and not str(_err.name or "").startswith(
        "homeassistant."
    ):
        raise
    _HAPlatform = None
    _cv = None

CONFIG_SCHEMA = _cv.config_entry_only_config_schema(DOMAIN) if _cv is not None else None
PLATFORMS: tuple[Platform, ...] = (
    tuple(_HAPlatform(platform_name) for platform_name in _CONST_PLATFORMS)
    if _HAPlatform is not None
    else _CONST_PLATFORMS
)

__all__ = [
    "CONFIG_SCHEMA",
    "PLATFORMS",
    "BetonBatterijConfigEntry",
    "async_setup",
    "async_setup_entry",
    "async_unload_entry",
]


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Set up BetonBatterij integration-level service actions."""
    del config
    from .services import async_setup_services

    async_setup_services(hass)
    return True


async def async_setup_entry(
    hass: HomeAssistant, entry: BetonBatterijConfigEntry
) -> bool:
    """Set up BetonBatterij from a config entry."""
    from .device_info import async_register_hub_device
    from .ha_bridge.coordinator import BetonBatterijCoordinator

    coordinator = BetonBatterijCoordinator(hass, entry)
    await coordinator.async_config_entry_first_refresh()

    entry.runtime_data = coordinator
    try:
        coordinator.hub_device_id = await async_register_hub_device(hass, entry)
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    except Exception:
        await coordinator.async_shutdown()
        raise

    async def _async_update_options(
        hass_instance: HomeAssistant, updated_entry: BetonBatterijConfigEntry
    ) -> None:
        del hass_instance
        await coordinator.async_reload_options(updated_entry.options)

    entry.async_on_unload(entry.add_update_listener(_async_update_options))
    return True


async def async_unload_entry(
    hass: HomeAssistant, entry: BetonBatterijConfigEntry
) -> bool:
    """Unload a BetonBatterij config entry and flush state to disk."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unload_ok:
        coordinator: BetonBatterijCoordinator | None = getattr(
            entry, "runtime_data", None
        )
        if coordinator is not None:
            await coordinator.async_shutdown()
    return unload_ok
