"""BetonBatterij Home Assistant Custom Integration.

Runtime `homeassistant.*` imports are guarded strictly on `ModuleNotFoundError`
so offline standalone scripts (`mock_house.py`) and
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

    from .runtime.coordinator import BetonBatterijCoordinator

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


async def async_setup(
    hass: HomeAssistant,
    config: ConfigType,  # noqa: ARG001
) -> bool:
    """Set up BetonBatterij integration-level service actions."""
    from .services import async_setup_services

    async_setup_services(hass)
    return True


async def async_setup_entry(
    hass: HomeAssistant, entry: BetonBatterijConfigEntry
) -> bool:
    """Set up BetonBatterij from a config entry."""
    from .device_info import register_hub_device
    from .runtime.coordinator import BetonBatterijCoordinator

    coordinator = await BetonBatterijCoordinator.async_create(
        hass,
        entry,
        register_hub_device_cb=lambda: register_hub_device(hass, entry),
    )
    try:
        await coordinator.async_config_entry_first_refresh()
        entry.runtime_data = coordinator
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    except BaseException:
        await coordinator.async_shutdown()
        raise

    async def _async_update_options(
        _hass_instance: HomeAssistant, updated_entry: BetonBatterijConfigEntry
    ) -> None:
        await coordinator.async_reload_options(updated_entry.options)

    entry.async_on_unload(entry.add_update_listener(_async_update_options))
    return True


async def async_unload_entry(
    hass: HomeAssistant, entry: BetonBatterijConfigEntry
) -> bool:
    """Unload a BetonBatterij config entry and flush state to disk."""
    unload_ok: bool = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unload_ok:
        coordinator: BetonBatterijCoordinator | None = entry.runtime_data
        if coordinator is not None:
            await coordinator.async_shutdown()
    return unload_ok
