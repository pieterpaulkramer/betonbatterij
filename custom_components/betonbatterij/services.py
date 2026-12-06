"""Home Assistant service actions for BetonBatterij.

Registers admin-only read-only diagnostic actions in `async_setup`, resolving
the loaded `BetonBatterijConfigEntry` dynamically so reloading or unloading an
entry never breaks service registration.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import voluptuous as vol
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
    callback,
)
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import config_validation
from homeassistant.helpers.service import async_register_admin_service

from .const import DOMAIN, RINGBUFFER_DAYS

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

__all__ = [
    "GET_TELEMETRY_SNAPSHOT_SCHEMA",
    "BetonBatterijService",
    "BetonBatterijServiceArgument",
    "async_setup_services",
]


class BetonBatterijService(StrEnum):
    """Service action names registered under the `betonbatterij` domain."""

    GET_TELEMETRY_SNAPSHOT = "get_telemetry_snapshot"


class BetonBatterijServiceArgument(StrEnum):
    """Schema field names accepted by BetonBatterij service actions."""

    DAYS = "days"
    INCLUDE_LTS = "include_lts"
    INCLUDE_EPISODE_BANK = "include_episode_bank"


def _validate_days(value: Any) -> int:
    """Validate optional `days` argument as a whole number in `1..RINGBUFFER_DAYS`."""
    if isinstance(value, bool):
        raise vol.Invalid("days must be an integer, not a boolean")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise vol.Invalid("days must be a whole number")
        days = int(value)
    elif isinstance(value, int):
        days = value
    elif isinstance(value, str):
        stripped = value.strip()
        try:
            parsed: int | float = float(stripped) if "." in stripped else int(stripped)
        except ValueError as err:
            raise vol.Invalid("days must be an integer") from err
        if isinstance(parsed, float):
            if not math.isfinite(parsed) or not parsed.is_integer():
                raise vol.Invalid("days must be a whole number")
            days = int(parsed)
        else:
            days = parsed
    else:
        raise vol.Invalid("days must be an integer")

    if not 1 <= days <= RINGBUFFER_DAYS:
        raise vol.Invalid(f"days must be between 1 and {RINGBUFFER_DAYS}")
    return days


GET_TELEMETRY_SNAPSHOT_SCHEMA = vol.Schema(
    {
        vol.Optional(BetonBatterijServiceArgument.DAYS.value): vol.Any(
            None, _validate_days
        ),
        vol.Optional(
            BetonBatterijServiceArgument.INCLUDE_LTS.value, default=True
        ): config_validation.boolean,
        vol.Optional(
            BetonBatterijServiceArgument.INCLUDE_EPISODE_BANK.value, default=True
        ): config_validation.boolean,
    },
    extra=vol.PREVENT_EXTRA,
)


def _resolve_loaded_coordinator(hass: HomeAssistant) -> BetonBatterijCoordinator:
    """Return the active coordinator for the loaded config entry or raise."""
    loaded = hass.config_entries.async_loaded_entries(DOMAIN)
    if not loaded:
        raise ServiceValidationError(
            translation_domain=DOMAIN,
            translation_key="entry_not_loaded",
        )
    coordinator: BetonBatterijCoordinator | None = getattr(
        loaded[0], "runtime_data", None
    )
    if coordinator is None:
        raise ServiceValidationError(
            translation_domain=DOMAIN,
            translation_key="entry_not_loaded",
        )
    return coordinator


@callback
def async_setup_services(hass: HomeAssistant) -> None:
    """Register integration-level BetonBatterij actions idempotently."""
    if hass.services.has_service(DOMAIN, BetonBatterijService.GET_TELEMETRY_SNAPSHOT):
        return

    async def async_handle_get_telemetry_snapshot(
        call: ServiceCall,
    ) -> ServiceResponse:
        """Return a PII-free, compressed RingBuffer + engine state snapshot."""
        coordinator = _resolve_loaded_coordinator(hass)
        days: int | None = call.data.get(BetonBatterijServiceArgument.DAYS)
        include_lts: bool = call.data[BetonBatterijServiceArgument.INCLUDE_LTS]
        include_episode_bank: bool = call.data[
            BetonBatterijServiceArgument.INCLUDE_EPISODE_BANK
        ]
        return await coordinator.async_get_telemetry_snapshot(
            days=days,
            include_lts=include_lts,
            include_episode_bank=include_episode_bank,
        )

    async_register_admin_service(
        hass,
        DOMAIN,
        BetonBatterijService.GET_TELEMETRY_SNAPSHOT,
        async_handle_get_telemetry_snapshot,
        schema=GET_TELEMETRY_SNAPSHOT_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
