"""Vulture exemptions strictly limited to Home Assistant Core API names.

Contains ONLY Home Assistant Core platform hooks, config-flow hooks, entity
attributes, and matching stub signatures mirrored in `tests/_ha_stubs.py`.
Never add `domain/` symbols to this file; enforced by
`tests/test_architectural_boundaries.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    _API: Any = None
    _ = (
        # Platform & config-flow hooks
        _API.PARALLEL_UPDATES,
        _API.MINOR_VERSION,
        _API.async_get_options_flow,
        _API.async_step_hydraulics,
        _API._attr_suggested_display_precision,
        _API.state_class,
        # HA Core contracts mirrored in tests/_ha_stubs.py
        _API.__class_getitem__,
        _API.hvac_modes,
        _API.current_temperature,
        _API.preset_modes,
        _API.supported_features,
        _API.device_class,
        _API.entity_category,
        _API.entity_registry_enabled_default,
        _API.icon,
        _API.native_unit_of_measurement,
        _API.suggested_display_precision,
        _API.TEXT,
        _API.eager_start,
    )
