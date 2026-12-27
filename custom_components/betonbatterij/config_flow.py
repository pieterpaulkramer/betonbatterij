"""ConfigFlow and 4-menu OptionsFlow for BetonBatterij.

Handles single-instance 1-click onboarding (`BetonBatterijConfigFlow`) seeding
manifold rotameter flow rates, and the 4-menu `BetonBatterijOptionsFlow`
(`zones`, `hydraulics`, `comfort_and_seasons`, `hardware_limits`) with
non-destructive `{**self._current_options(), **updates}` merge semantics.

Runtime UI SSOT controls (`comfort_value_ct_per_c2h` on `number.comfort_waarde`
and `auto_calibrate` on `switch.auto_kalibratie`) are omitted from OptionsFlow
to keep a single source of truth.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import voluptuous as vol
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.core import callback
from homeassistant.helpers import selector

from . import const
from .domain import (
    primitives,
    state_codec,
    zones,
)
from .domain.control_contracts import (
    MAX_FLEX_MARGIN_C,
    OptimizationGoal,
    UserPlannerOptions,
    ZoneArchetype,
    ZoneKey,
    ZoneProfile,
    default_zone_profiles,
)

ENTRY_TITLE: str = "BetonBatterij"
CONF_ZONE_KEY: str = "zone_key"
OPTIONS_MENU_STEPS: tuple[str, ...] = (
    "zones",
    "hydraulics",
    "comfort_and_seasons",
    "hardware_limits",
)


@dataclass(frozen=True, slots=True)
class _NumFieldSpec:
    """Metadata describing one numeric OptionsFlow schema field."""

    option_key: str
    attr_name: str
    min_value: float | int
    max_value: float | int
    coerce_type: type[float] | type[int] = float
    ndigits: int = 2


_COMFORT_SPECS: tuple[_NumFieldSpec, ...] = (
    _NumFieldSpec(const.CONF_SOLO_UPPER_DEFICIT_C, "solo_upper_deficit_c", 0.2, 2.0),
    _NumFieldSpec(
        const.CONF_SUMMER_ENTER_C, "summer_enter_72h_c", 12.0, 22.0, ndigits=1
    ),
    _NumFieldSpec(const.CONF_SUMMER_EXIT_C, "summer_exit_72h_c", 8.0, 20.0, ndigits=1),
    _NumFieldSpec(
        const.CONF_SUMMER_EXIT_WK_DEFICIT_C,
        "summer_exit_wk_deficit_c",
        0.3,
        2.0,
    ),
)

_HARDWARE_SPECS: tuple[_NumFieldSpec, ...] = (
    _NumFieldSpec(
        const.CONF_EEPROM_MIN_INTERVAL_S,
        "eeprom_min_interval_s",
        900,
        1800,
        int,
        0,
    ),
    _NumFieldSpec(const.CONF_EEPROM_DAILY_CAP, "eeprom_daily_cap", 10, 80, int, 0),
    _NumFieldSpec(
        const.CONF_DHW_BASE_TARGET_C, "dhw_base_target_c", 45.0, 60.0, ndigits=1
    ),
    _NumFieldSpec(
        const.CONF_DHW_GUEST_TARGET_C,
        "dhw_guest_target_c",
        48.0,
        62.0,
        ndigits=1,
    ),
    _NumFieldSpec(
        const.CONF_LEGIONELLA_CUTOFF_C,
        "legionella_cutoff_c",
        60.0,
        65.0,
        ndigits=1,
    ),
    _NumFieldSpec(
        const.CONF_WATCHDOG_FALLBACK_T_SUP_C,
        "watchdog_fallback_t_sup_c",
        24,
        34,
        int,
        0,
    ),
)


def _num_selector(
    min_value: float | int,
    max_value: float | int,
    *,
    step: float | int,
) -> Any:
    return selector.NumberSelector(
        selector.NumberSelectorConfig(
            min=min_value,
            max=max_value,
            step=step,
            mode=selector.NumberSelectorMode.BOX,
        )
    )


def _spec_step(field_spec: _NumFieldSpec) -> float | int:
    if field_spec.coerce_type is int:
        return 1
    return 0.1 if field_spec.ndigits <= 1 else 0.01


def _fields_schema(
    planner_options: UserPlannerOptions,
    field_specs: tuple[_NumFieldSpec, ...],
    *,
    leading_fields: Mapping[Any, Any] | None = None,
) -> Any:
    schema_fields: dict[Any, Any] = dict(leading_fields) if leading_fields else {}
    for field_spec in field_specs:
        default_value = field_spec.coerce_type(
            getattr(planner_options, field_spec.attr_name)
        )
        schema_fields[vol.Required(field_spec.option_key, default=default_value)] = (
            _num_selector(
                field_spec.min_value,
                field_spec.max_value,
                step=_spec_step(field_spec),
            )
        )
    return vol.Schema(schema_fields)


def _zone_supports_workday(zone_spec: zones.ZoneSpec) -> bool:
    """Return True for non-guest work-/schedule-eligible zones."""
    return not zone_spec.guests_controlled and zone_spec.archetype in (
        ZoneArchetype.HYBRIDE_KANTOOR,
        ZoneArchetype.SLAAP_KINDER,
    )


def _resolve_zone_profile(
    zone_key: str, planner_options: UserPlannerOptions
) -> tuple[ZoneKey, ZoneProfile]:
    resolved_zone_key = ZoneKey(zone_key)
    zone_profile = planner_options.zone_profiles.get(resolved_zone_key)
    if zone_profile is None:
        zone_profile = default_zone_profiles()[resolved_zone_key]
    return resolved_zone_key, zone_profile


def _clamped_flex_margin_c(value: float) -> float:
    return round(min(MAX_FLEX_MARGIN_C, max(0.0, float(value))), 1)


def _copy_zone_profiles(options: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw_zone_profiles = options.get(const.CONF_ZONE_PROFILES) or options.get(
        "zone_settings"
    )
    copied: dict[str, dict[str, Any]] = {}
    if isinstance(raw_zone_profiles, Mapping):
        for stored_zone_key, stored_zone_cfg in raw_zone_profiles.items():
            if isinstance(stored_zone_key, str) and isinstance(
                stored_zone_cfg, Mapping
            ):
                copied[stored_zone_key] = dict(stored_zone_cfg)
    return copied


def _zone_suggested(
    zone_spec: zones.ZoneSpec, zone_profile: ZoneProfile
) -> dict[str, Any]:
    suggested_values: dict[str, Any] = {
        "comfort_temp_c": float(zone_profile.comfort_temp_c),
        "inactive_temp_c": float(zone_profile.inactive_temp_c),
        "away_temp_c": float(zone_profile.away_temp_c),
    }
    if zone_profile.schedule_entity_id:
        suggested_values["schedule_entity_id"] = zone_profile.schedule_entity_id
    if _zone_supports_workday(zone_spec):
        suggested_values["use_workday"] = bool(zone_profile.use_workday)
    suggested_values["flex_margin_c"] = _clamped_flex_margin_c(
        zone_profile.flex_margin_c
    )
    if not zone_spec.has_twin_model:
        suggested_values["preheat_rate_c_per_h"] = float(
            zone_profile.preheat_rate_c_per_h
        )
    return suggested_values


def _parse_numeric_fields(
    user_input: Mapping[str, Any], field_specs: tuple[_NumFieldSpec, ...]
) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    for field_spec in field_specs:
        value = float(user_input[field_spec.option_key])
        updates[field_spec.option_key] = (
            round(value)
            if field_spec.coerce_type is int
            else round(value, field_spec.ndigits)
        )
    return updates


def _numeric_suggested(
    planner_options: UserPlannerOptions, field_specs: tuple[_NumFieldSpec, ...]
) -> dict[str, Any]:
    return {
        field_spec.option_key: field_spec.coerce_type(
            getattr(planner_options, field_spec.attr_name)
        )
        for field_spec in field_specs
    }


def build_hydraulics_options_schema(
    current_options: Mapping[str, Any] | None = None,
) -> Any:
    """Build schema for the `hydraulics` submenu (10 manifold rotameters)."""
    options_map = current_options or {}
    schema_fields: dict[Any, Any] = {}
    for hydraulic_group in const.ALL_HYDRAULIC_GROUPS:
        option_key = const.FLOW_OPTION_KEYS[hydraulic_group]
        default_flow = float(
            options_map.get(option_key, const.DEFAULT_FLOW_RATES_L_MIN[hydraulic_group])
        )
        schema_fields[vol.Required(option_key, default=default_flow)] = _num_selector(
            const.FLOW_RATE_MIN_L_MIN, const.FLOW_RATE_MAX_L_MIN, step=0.1
        )
    return vol.Schema(schema_fields)


def build_zone_select_schema() -> Any:
    """Build schema for selecting one of the 9 canonical heating zones."""
    return vol.Schema(
        {
            vol.Required(CONF_ZONE_KEY, default="wk"): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=list(const.CANONICAL_ZONE_KEYS),
                    translation_key="zone_key",
                    mode=selector.SelectSelectorMode.DROPDOWN,
                )
            )
        }
    )


def build_zone_edit_schema(
    zone_key: str,
    current_options: Mapping[str, Any] | None = None,
) -> Any:
    """Build archetype-aware schema for editing one zone's comfort profile."""
    planner_options = state_codec.decode_planner_options(current_options)
    resolved_zone_key, zone_profile = _resolve_zone_profile(zone_key, planner_options)
    zone_spec = resolved_zone_key.spec
    min_air_c = primitives.EMERGENCY_MIN_AIR_C
    schema_fields: dict[Any, Any] = {
        vol.Required(
            "comfort_temp_c",
            default=max(min_air_c, zone_profile.comfort_temp_c),
        ): _num_selector(min_air_c, 24.0, step=0.1),
        vol.Required(
            "inactive_temp_c",
            default=max(min_air_c, zone_profile.inactive_temp_c),
        ): _num_selector(min_air_c, 22.0, step=0.1),
        vol.Required(
            "away_temp_c",
            default=max(min_air_c, zone_profile.away_temp_c),
        ): _num_selector(min_air_c, 19.0, step=0.1),
        vol.Optional("schedule_entity_id"): selector.EntitySelector(
            selector.EntitySelectorConfig(domain="schedule")
        ),
    }
    if _zone_supports_workday(zone_spec):
        schema_fields[vol.Required("use_workday", default=zone_profile.use_workday)] = (
            bool
        )
    schema_fields[
        vol.Required(
            "flex_margin_c",
            default=_clamped_flex_margin_c(zone_profile.flex_margin_c),
        )
    ] = _num_selector(0.0, MAX_FLEX_MARGIN_C, step=0.1)
    if not zone_spec.has_twin_model:
        schema_fields[
            vol.Required(
                "preheat_rate_c_per_h",
                default=zone_profile.preheat_rate_c_per_h,
            )
        ] = _num_selector(0.1, 3.0, step=0.05)
    return vol.Schema(schema_fields)


def build_comfort_and_seasons_schema(
    current_options: Mapping[str, Any] | None = None,
) -> Any:
    """Build schema for the `comfort_and_seasons` submenu (6 options)."""
    planner_options = state_codec.decode_planner_options(current_options)
    return _fields_schema(
        planner_options,
        _COMFORT_SPECS,
        leading_fields={
            vol.Required(
                const.CONF_OPTIMIZATION_GOAL,
                default=str(planner_options.optimization_goal),
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=[str(OptimizationGoal.EPEX), str(OptimizationGoal.KWH)],
                    translation_key="optimization_goal",
                    mode=selector.SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Optional(const.CONF_JEROEN_API_KEY): selector.TextSelector(
                selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
            ),
        },
    )


def build_hardware_limits_schema(
    current_options: Mapping[str, Any] | None = None,
) -> Any:
    """Build schema for the `hardware_limits` submenu (6 options)."""
    return _fields_schema(
        state_codec.decode_planner_options(current_options), _HARDWARE_SPECS
    )


class BetonBatterijConfigFlow(ConfigFlow, domain=const.DOMAIN):  # type: ignore[call-arg]
    """Single-instance 1-click ConfigFlow for BetonBatterij."""

    VERSION = 1
    MINOR_VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle initial 1-click user setup."""
        await self.async_set_unique_id(const.DOMAIN)
        self._abort_if_unique_id_configured()
        if user_input is not None:
            seeded_options = {
                const.FLOW_OPTION_KEYS[hydraulic_group]: const.DEFAULT_FLOW_RATES_L_MIN[
                    hydraulic_group
                ]
                for hydraulic_group in const.ALL_HYDRAULIC_GROUPS
            }
            return self.async_create_entry(
                title=ENTRY_TITLE, data={}, options=seeded_options
            )
        return self.async_show_form(step_id="user", data_schema=vol.Schema({}))

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: ConfigEntry,  # noqa: ARG004
    ) -> BetonBatterijOptionsFlow:
        """Return the 4-menu OptionsFlow handler."""
        return BetonBatterijOptionsFlow()


class BetonBatterijOptionsFlow(OptionsFlow):
    """4-menu OptionsFlow with non-destructive `{**existing, **updates}` merge."""

    def __init__(self) -> None:
        """Initialize the options flow."""
        self._selected_zone: str = "wk"

    def _current_options(self) -> dict[str, Any]:
        return dict(self.config_entry.options)

    def _merge_and_create_entry(self, updates: Mapping[str, Any]) -> ConfigFlowResult:
        return self.async_create_entry(data={**self._current_options(), **updates})

    def _save_zone_edit(
        self,
        zone_key: str,
        user_input: Mapping[str, Any],
    ) -> ConfigFlowResult:
        current_options = self._current_options()
        planner_options = state_codec.decode_planner_options(current_options)
        resolved_zone_key, zone_profile = _resolve_zone_profile(
            zone_key, planner_options
        )
        zone_spec = resolved_zone_key.spec

        raw_schedule_entity_id = user_input.get("schedule_entity_id")
        if isinstance(raw_schedule_entity_id, str) and raw_schedule_entity_id.strip():
            schedule_entity_id: str | None = raw_schedule_entity_id.strip()
        else:
            schedule_entity_id = None

        if _zone_supports_workday(zone_spec):
            use_workday = bool(user_input.get("use_workday", zone_profile.use_workday))
        else:
            use_workday = False

        zone_update: dict[str, Any] = {
            "comfort_temp_c": round(float(user_input["comfort_temp_c"]), 1),
            "inactive_temp_c": round(float(user_input["inactive_temp_c"]), 1),
            "away_temp_c": round(float(user_input["away_temp_c"]), 1),
            "schedule_entity_id": schedule_entity_id,
            "use_workday": use_workday,
            "flex_margin_c": _clamped_flex_margin_c(
                user_input.get("flex_margin_c", zone_profile.flex_margin_c)
            ),
        }
        if not zone_spec.has_twin_model:
            preheat_rate = user_input.get(
                "preheat_rate_c_per_h", zone_profile.preheat_rate_c_per_h
            )
            zone_update["preheat_rate_c_per_h"] = round(float(preheat_rate), 2)

        merged_zone_profiles = _copy_zone_profiles(current_options)
        existing_zone_cfg = dict(merged_zone_profiles.get(zone_key, {}))
        merged_zone_profiles[zone_key] = {**existing_zone_cfg, **zone_update}
        merged_options = {
            **current_options,
            const.CONF_ZONE_PROFILES: merged_zone_profiles,
        }
        merged_options.pop("zone_settings", None)
        return self.async_create_entry(data=merged_options)

    async def async_step_init(
        self,
        user_input: dict[str, Any] | None = None,  # noqa: ARG002
    ) -> ConfigFlowResult:
        """Display the 4-category OptionsFlow menu."""
        return self.async_show_menu(
            step_id="init", menu_options=list(OPTIONS_MENU_STEPS)
        )

    async def async_step_zones(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Select one of the 9 canonical zones to configure."""
        errors: dict[str, str] = {}
        if user_input is not None:
            selected_zone = str(user_input.get(CONF_ZONE_KEY, "")).strip()
            if selected_zone not in const.CANONICAL_ZONE_KEYS:
                errors[CONF_ZONE_KEY] = "invalid_zone"
            else:
                self._selected_zone = selected_zone
                return await self.async_step_zone_edit()
        return self.async_show_form(
            step_id="zones",
            data_schema=build_zone_select_schema(),
            errors=errors,
        )

    async def async_step_zone_edit(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Edit comfort, schedule, and archetype settings for one zone."""
        zone_key = self._selected_zone
        if zone_key not in const.CANONICAL_ZONE_KEYS:
            return await self.async_step_zones()

        errors: dict[str, str] = {}
        if user_input is not None:
            comfort_temp_c = round(float(user_input["comfort_temp_c"]), 1)
            inactive_temp_c = round(float(user_input["inactive_temp_c"]), 1)
            away_temp_c = round(float(user_input["away_temp_c"]), 1)
            if not (away_temp_c <= inactive_temp_c <= comfort_temp_c):
                errors["base"] = "invalid_zone_temperatures"
            else:
                return self._save_zone_edit(zone_key, user_input)

        current_options = self._current_options()
        planner_options = state_codec.decode_planner_options(current_options)
        resolved_zone_key, zone_profile = _resolve_zone_profile(
            zone_key, planner_options
        )
        if user_input is not None:
            suggested_values: dict[str, Any] = dict(user_input)
        else:
            suggested_values = _zone_suggested(resolved_zone_key.spec, zone_profile)
        lang = self.hass.config.language if self.hass is not None else "nl"
        display_names = (
            const.ZONE_DISPLAY_NAMES_NL
            if lang.lower().startswith("nl")
            else const.ZONE_DISPLAY_NAMES_EN
        )
        return self.async_show_form(
            step_id="zone_edit",
            data_schema=self.add_suggested_values_to_schema(
                build_zone_edit_schema(zone_key, current_options),
                suggested_values,
            ),
            errors=errors,
            description_placeholders={
                "zone_name": display_names.get(zone_key, zone_key)
            },
        )

    async def async_step_hydraulics(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage the 10 manifold rotameter flow rates [L/min]."""
        if user_input is not None:
            updated_flows = {
                const.FLOW_OPTION_KEYS[hydraulic_group]: round(
                    float(user_input[const.FLOW_OPTION_KEYS[hydraulic_group]]),
                    2,
                )
                for hydraulic_group in const.ALL_HYDRAULIC_GROUPS
            }
            return self._merge_and_create_entry(updated_flows)
        current_options = self._current_options()
        return self.async_show_form(
            step_id="hydraulics",
            data_schema=self.add_suggested_values_to_schema(
                build_hydraulics_options_schema(current_options),
                current_options,
            ),
        )

    async def async_step_comfort_and_seasons(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage optimization goal, optional Jeroen.nl key, and Summer hysteresis."""
        errors: dict[str, str] = {}
        if user_input is not None:
            raw_key = user_input.get(const.CONF_JEROEN_API_KEY)
            trimmed_key = raw_key.strip() if isinstance(raw_key, str) else ""
            updates = {
                const.CONF_OPTIMIZATION_GOAL: str(
                    OptimizationGoal(str(user_input[const.CONF_OPTIMIZATION_GOAL]))
                ),
                **_parse_numeric_fields(user_input, _COMFORT_SPECS),
            }
            if updates[const.CONF_SUMMER_EXIT_C] >= updates[const.CONF_SUMMER_ENTER_C]:
                errors[const.CONF_SUMMER_EXIT_C] = "summer_exit_must_be_below_enter"
            else:
                merged = {**self._current_options(), **updates}
                if trimmed_key:
                    merged[const.CONF_JEROEN_API_KEY] = trimmed_key
                else:
                    merged.pop(const.CONF_JEROEN_API_KEY, None)
                return self.async_create_entry(data=merged)

        current_options = self._current_options()
        if user_input is not None:
            suggested_values: dict[str, Any] = dict(user_input)
        else:
            planner_options = state_codec.decode_planner_options(current_options)
            suggested_values = {
                const.CONF_OPTIMIZATION_GOAL: str(planner_options.optimization_goal),
                **_numeric_suggested(planner_options, _COMFORT_SPECS),
            }
            raw_existing_key = current_options.get(const.CONF_JEROEN_API_KEY)
            existing_key = (
                raw_existing_key.strip() if isinstance(raw_existing_key, str) else ""
            )
            if existing_key:
                suggested_values[const.CONF_JEROEN_API_KEY] = existing_key
        return self.async_show_form(
            step_id="comfort_and_seasons",
            data_schema=self.add_suggested_values_to_schema(
                build_comfort_and_seasons_schema(current_options), suggested_values
            ),
            errors=errors,
        )

    async def async_step_hardware_limits(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage EEPROM protection, DHW targets, and legionella/watchdog."""
        errors: dict[str, str] = {}
        if user_input is not None:
            updates = _parse_numeric_fields(user_input, _HARDWARE_SPECS)
            if (
                updates[const.CONF_DHW_GUEST_TARGET_C]
                < updates[const.CONF_DHW_BASE_TARGET_C]
            ):
                errors[const.CONF_DHW_GUEST_TARGET_C] = "invalid_dhw_targets"
            else:
                return self._merge_and_create_entry(updates)

        current_options = self._current_options()
        if user_input is not None:
            suggested_values: dict[str, Any] = dict(user_input)
        else:
            planner_options = state_codec.decode_planner_options(current_options)
            suggested_values = _numeric_suggested(planner_options, _HARDWARE_SPECS)
        return self.async_show_form(
            step_id="hardware_limits",
            data_schema=self.add_suggested_values_to_schema(
                build_hardware_limits_schema(current_options), suggested_values
            ),
            errors=errors,
        )
