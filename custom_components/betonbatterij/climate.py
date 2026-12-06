"""Climate platform for BetonBatterij (9 per-room zone thermostats).

Exposes one `climate.betonbatterij_<zone>` entity per canonical zone, reading
exclusively from `CoordinatorSnapshot`. Keeps `target_temperature` stable
during EPEX preheating (`HVACAction.PREHEATING`), and reports
`HVACMode.OFF` / `HVACAction.OFF` while rejecting room heating overrides during
Summer or Cooling mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from homeassistant.components.climate import (
    ClimateEntity,
    ClimateEntityFeature,
    HVACAction,
    HVACMode,
)
from homeassistant.const import UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from . import BetonBatterijConfigEntry
from .const import DOMAIN
from .device_info import build_zone_device_info, resolve_coordinator_hub_device_id
from .domain import layer2_contracts, time_utils
from .ha_bridge import status_formatting
from .ha_bridge.snapshot import CoordinatorSnapshot

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0

_INTERNAL_CHARGE_KINDS = frozenset(
    {
        layer2_contracts.ValveIntentKind.PREHEAT_EPEX,
        layer2_contracts.ValveIntentKind.PREHEAT_BUNDLED,
        layer2_contracts.ValveIntentKind.PREHEAT_URGENT,
        layer2_contracts.ValveIntentKind.BATHROOM_BONUS,
    }
)
_PRIORITY_KINDS = frozenset(
    {
        layer2_contracts.ValveIntentKind.STALE_LOCKOUT,
        layer2_contracts.ValveIntentKind.FROST_GUARD,
    }
)


@dataclass(frozen=True, slots=True)
class _ZoneReasonDisplay:
    """Paired reason code and rendered Dutch explanation for a zone."""

    code: layer2_contracts.ReasonCode
    text_nl: str


class BetonBatterijClimateEntity(
    CoordinatorEntity["BetonBatterijCoordinator"], ClimateEntity
):
    """Per-room BetonBatterij thermostat linked to a zone sub-device."""

    _attr_has_entity_name = True
    _attr_translation_key = "zone_thermostat"
    _attr_min_temp = 15.0
    _attr_max_temp = 24.0
    _attr_target_temperature_step = 0.5
    _attr_native_temperature_unit = UnitOfTemperature.CELSIUS
    _attr_hvac_modes: ClassVar[list[HVACMode]] = [HVACMode.HEAT, HVACMode.OFF]
    _attr_preset_modes: ClassVar[list[str]] = ["none", "boost"]
    _attr_supported_features = (
        ClimateEntityFeature.TARGET_TEMPERATURE
        | ClimateEntityFeature.PRESET_MODE
        | ClimateEntityFeature.TURN_ON
        | ClimateEntityFeature.TURN_OFF
    )
    _unrecorded_attributes = frozenset(
        {
            "internal_charge_target_c",
            "status_reason_nl",
            "reason_code",
            "override_until",
            "valve_intent",
            "office_mode",
        }
    )

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        zone_key: layer2_contracts.ZoneKey,
    ) -> None:
        """Initialize the zone thermostat entity."""
        super().__init__(coordinator)
        self._zone_key: layer2_contracts.ZoneKey = zone_key
        self.entity_id = f"climate.{DOMAIN}_{zone_key.value}"
        self._attr_unique_id = f"{entry_id}_climate_{zone_key.value}"
        self._attr_device_info = build_zone_device_info(
            entry_id,
            zone_key.value,
            via_device_id=resolve_coordinator_hub_device_id(coordinator, entry_id),
        )

    def _snapshot(self) -> CoordinatorSnapshot | None:
        snapshot: CoordinatorSnapshot | None = self.coordinator.data
        return snapshot

    @staticmethod
    def _is_global_stop(snapshot: CoordinatorSnapshot | None) -> bool:
        if snapshot is None:
            return False
        return (
            snapshot.mode.effective_mode == layer2_contracts.SystemMode.ZOMER
            or snapshot.mode.cooling_active
        )

    def _active_override(
        self, snapshot: CoordinatorSnapshot | None
    ) -> layer2_contracts.ZoneOverride | None:
        if snapshot is None or self._is_global_stop(snapshot):
            return None
        return snapshot.zone_overrides.get(self._zone_key)

    def _get_zone_intent(
        self, snapshot: CoordinatorSnapshot | None
    ) -> layer2_contracts.ZoneIntent | None:
        if snapshot is None or snapshot.control_intent is None:
            return None
        return snapshot.control_intent.zone_intents.get(self._zone_key)

    def _get_zone_live_state(
        self, snapshot: CoordinatorSnapshot | None
    ) -> layer2_contracts.ZoneLiveState | None:
        if snapshot is None:
            return None
        return snapshot.zone_live_states.get(self._zone_key)

    def _get_office_ac_intent(
        self, snapshot: CoordinatorSnapshot | None
    ) -> layer2_contracts.OfficeAcIntent | None:
        if (
            snapshot is None
            or snapshot.control_intent is None
            or self._zone_key != layer2_contracts.ZoneKey.KANTOOR
        ):
            return None
        return snapshot.control_intent.office_ac_intent

    def _ensure_heating_allowed(self) -> None:
        """Reject room heating commands while Summer or Cooling is active."""
        snapshot = self._snapshot()
        if snapshot is None or not self._is_global_stop(snapshot):
            return
        if snapshot.mode.cooling_active:
            stop_mode = "cooling"
        else:
            stop_mode = str(snapshot.mode.effective_mode)
        raise ServiceValidationError(
            translation_domain=DOMAIN,
            translation_key="heating_disabled",
            translation_placeholders={
                "zone": self._zone_key.value,
                "mode": stop_mode,
            },
        )

    @property
    def native_current_temperature(self) -> float | None:
        """Return live measured room air temperature rounded to 0.1 °C."""
        zone_live_state = self._get_zone_live_state(self._snapshot())
        if zone_live_state is None or not time_utils.is_finite_float(
            zone_live_state.t_air_c
        ):
            return None
        return round(float(zone_live_state.t_air_c), 1)

    @property
    def hvac_mode(self) -> HVACMode:
        """Return `OFF` during Summer/Cooling or manual OFF, else `HEAT`."""
        snapshot = self._snapshot()
        if self._is_global_stop(snapshot):
            return HVACMode.OFF
        active_override = self._active_override(snapshot)
        if isinstance(active_override, layer2_contracts.ManualOffOverride):
            return HVACMode.OFF
        if isinstance(
            active_override,
            (layer2_contracts.ManualTempOverride, layer2_contracts.BoostOverride),
        ):
            return HVACMode.HEAT
        zone_intent = self._get_zone_intent(snapshot)
        zone_live_state = self._get_zone_live_state(snapshot)
        manual_off_active = (
            zone_live_state is not None and zone_live_state.hvac_off
        ) or (
            zone_intent is not None
            and zone_intent.reason == layer2_contracts.ReasonCode.MANUAL_OFF
        )
        if manual_off_active:
            return HVACMode.OFF
        return HVACMode.HEAT

    @property
    def preset_mode(self) -> str:
        """Return `"boost"` when room boost is active, else `"none"`."""
        snapshot = self._snapshot()
        if self._is_global_stop(snapshot):
            return "none"
        active_override = self._active_override(snapshot)
        if isinstance(active_override, layer2_contracts.BoostOverride):
            return "boost"
        if active_override is not None:
            return "none"
        zone_intent = self._get_zone_intent(snapshot)
        if (
            zone_intent is not None
            and zone_intent.reason == layer2_contracts.ReasonCode.BOOST_ACTIVE
        ):
            return "boost"
        return "none"

    @property
    def native_target_temperature(self) -> float | None:
        """Return stable display target (`zone_override` or `t_set_display_c`)."""
        snapshot = self._snapshot()
        if self._is_global_stop(snapshot):
            return None
        active_override = self._active_override(snapshot)
        if isinstance(active_override, layer2_contracts.ManualOffOverride):
            return None
        if isinstance(
            active_override,
            (layer2_contracts.ManualTempOverride, layer2_contracts.BoostOverride),
        ) and time_utils.is_finite_float(active_override.target_temp_c):
            return round(float(active_override.target_temp_c), 1)
        zone_intent = self._get_zone_intent(snapshot)
        if zone_intent is not None and time_utils.is_finite_float(
            zone_intent.t_set_display_c
        ):
            return round(float(zone_intent.t_set_display_c), 1)
        return None

    @property
    def hvac_action(self) -> HVACAction:
        """Return thermal action (`preheating`/`heating`/`idle`/`off`)."""
        snapshot = self._snapshot()
        if self._is_global_stop(snapshot):
            return HVACAction.OFF
        active_override = self._active_override(snapshot)
        if isinstance(active_override, layer2_contracts.ManualOffOverride):
            return HVACAction.OFF
        zone_intent = self._get_zone_intent(snapshot)
        zone_live_state = self._get_zone_live_state(snapshot)
        office_ac_intent = self._get_office_ac_intent(snapshot)
        if zone_intent is not None:
            action = HVACAction(zone_intent.hvac_action)
            if (
                action == HVACAction.IDLE
                and office_ac_intent is not None
                and office_ac_intent.hvac_mode == "heat"
            ):
                if office_ac_intent.mode == layer2_contracts.OfficeMode.AC_PREHEAT:
                    return HVACAction.PREHEATING
                return HVACAction.HEATING
            return action
        if zone_live_state is not None and zone_live_state.hvac_off:
            return HVACAction.OFF
        return HVACAction.IDLE

    def _resolve_reason_display(
        self,
        snapshot: CoordinatorSnapshot | None,
        zone_intent: layer2_contracts.ZoneIntent | None,
        zone_live_state: layer2_contracts.ZoneLiveState | None,
        office_ac_intent: layer2_contracts.OfficeAcIntent | None,
    ) -> _ZoneReasonDisplay:
        if snapshot is not None and self._is_global_stop(snapshot):
            return _ZoneReasonDisplay(
                code=snapshot.mode.reason,
                text_nl=status_formatting.reason_to_nl(snapshot.mode.reason),
            )
        if zone_intent is not None and (
            zone_intent.kind in _PRIORITY_KINDS
            or zone_intent.reason == layer2_contracts.ReasonCode.MANUAL_OFF
        ):
            return _ZoneReasonDisplay(
                code=zone_intent.reason,
                text_nl=status_formatting.format_zone_reason_nl(zone_intent),
            )
        if (
            office_ac_intent is not None
            and (zone_intent is None or not zone_intent.valve_open)
            and (
                office_ac_intent.mode != layer2_contracts.OfficeMode.OFF
                or office_ac_intent.override_respected
                or office_ac_intent.reason
                == layer2_contracts.ReasonCode.OFFICE_AC_DEFROST
            )
        ):
            return _ZoneReasonDisplay(
                code=office_ac_intent.reason,
                text_nl=status_formatting.reason_to_nl(office_ac_intent.reason),
            )
        if zone_intent is not None:
            return _ZoneReasonDisplay(
                code=zone_intent.reason,
                text_nl=status_formatting.format_zone_reason_nl(zone_intent),
            )
        if zone_live_state is not None and zone_live_state.hvac_off:
            fallback_reason = layer2_contracts.ReasonCode.MANUAL_OFF
        elif snapshot is not None:
            fallback_reason = snapshot.mode.reason
        else:
            fallback_reason = layer2_contracts.ReasonCode.ON_TARGET
        return _ZoneReasonDisplay(
            code=fallback_reason,
            text_nl=status_formatting.reason_to_nl(fallback_reason),
        )

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return compact zone telemetry and explanation attributes."""
        snapshot = self._snapshot()
        zone_intent = self._get_zone_intent(snapshot)
        zone_live_state = self._get_zone_live_state(snapshot)
        office_ac_intent = self._get_office_ac_intent(snapshot)

        internal_charge_target_c: float | None = None
        if (
            not self._is_global_stop(snapshot)
            and zone_intent is not None
            and time_utils.is_finite_float(zone_intent.t_set_internal_c)
        ):
            internal_target_c = float(zone_intent.t_set_internal_c)
            differs_from_display = (
                time_utils.is_finite_float(zone_intent.t_set_display_c)
                and abs(internal_target_c - float(zone_intent.t_set_display_c)) > 1e-6
            )
            if zone_intent.kind in _INTERNAL_CHARGE_KINDS or differs_from_display:
                internal_charge_target_c = round(internal_target_c, 1)

        reason_display = self._resolve_reason_display(
            snapshot, zone_intent, zone_live_state, office_ac_intent
        )

        global_stop = self._is_global_stop(snapshot)
        active_override = self._active_override(snapshot)
        mhi_override_active = bool(
            not global_stop
            and self._zone_key == layer2_contracts.ZoneKey.KANTOOR
            and snapshot is not None
            and snapshot.mhi_override_active
        )
        override_active = (not global_stop) and bool(
            active_override is not None
            or (
                snapshot is not None
                and self._zone_key in snapshot.active_override_zones
            )
            or (zone_intent is not None and zone_intent.override_active)
            or mhi_override_active
        )

        override_until_utc: int | None = None
        if not global_stop:
            if active_override is not None:
                override_until_utc = active_override.expires_at_utc
            elif mhi_override_active and snapshot is not None:
                override_until_utc = snapshot.mhi_override_until_utc
            elif zone_intent is not None:
                override_until_utc = zone_intent.override_until_utc

        if override_until_utc is not None:
            override_until: str | None = time_utils.utc_to_local_dt(
                override_until_utc, self.coordinator.tz_name
            ).isoformat()
        else:
            override_until = None

        if zone_intent is not None:
            valve_intent = zone_intent.kind.value
        else:
            valve_intent = layer2_contracts.ValveIntentKind.OFF.value

        if zone_live_state is not None:
            sensor_stale = bool(zone_live_state.sensor_stale)
        else:
            sensor_stale = bool(
                zone_intent is not None
                and zone_intent.kind == layer2_contracts.ValveIntentKind.STALE_LOCKOUT
            )

        attributes: dict[str, Any] = {
            "zone_key": self._zone_key.value,
            "internal_charge_target_c": internal_charge_target_c,
            "status_reason_nl": reason_display.text_nl,
            "reason_code": reason_display.code.value,
            "override_active": override_active,
            "override_until": override_until,
            "valve_intent": valve_intent,
            "sensor_stale": sensor_stale,
        }
        if self._zone_key == layer2_contracts.ZoneKey.KANTOOR:
            if office_ac_intent is not None:
                attributes["office_mode"] = office_ac_intent.mode.value
            else:
                attributes["office_mode"] = layer2_contracts.OfficeMode.OFF.value
        return attributes

    async def async_set_temperature(self, **kwargs: Any) -> None:
        """Apply a manual room temperature override until local 23:00."""
        raw_hvac_mode = kwargs.get("hvac_mode")
        parsed_mode: HVACMode | None = None
        if raw_hvac_mode is not None:
            mode_str = str(raw_hvac_mode)
            if mode_str not in (HVACMode.HEAT, HVACMode.OFF):
                raise ServiceValidationError(
                    translation_domain=DOMAIN,
                    translation_key="unsupported_hvac_mode",
                    translation_placeholders={
                        "mode": mode_str,
                        "zone": self._zone_key.value,
                    },
                )
            parsed_mode = HVACMode(mode_str)
            if parsed_mode == HVACMode.OFF:
                await self.async_set_hvac_mode(parsed_mode)
                return

        raw_temperature = kwargs.get("temperature")
        if raw_temperature is None:
            if parsed_mode is not None:
                await self.async_set_hvac_mode(parsed_mode)
            return

        self._ensure_heating_allowed()
        target_temp_c = time_utils.parse_finite_float(raw_temperature)
        if target_temp_c is None:
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="invalid_temperature",
                translation_placeholders={
                    "temperature": repr(raw_temperature),
                    "zone": self._zone_key.value,
                },
            )
        # Single atomic mutation: ManualTempOverride also supersedes ManualOffOverride.
        await self.coordinator.async_set_zone_override(self._zone_key, target_temp_c)

    async def async_set_preset_mode(self, preset_mode: str) -> None:
        """Toggle `"boost"` (*Nu warm*, until 23:00) or `"none"`."""
        if preset_mode not in ("none", "boost"):
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="unsupported_preset_mode",
                translation_placeholders={
                    "preset": str(preset_mode),
                    "zone": self._zone_key.value,
                },
            )
        if self._is_global_stop(self._snapshot()):
            if preset_mode == "boost":
                self._ensure_heating_allowed()
            return
        await self.coordinator.async_set_zone_preset(
            self._zone_key, cast(Literal["none", "boost"], preset_mode)
        )

    async def async_set_hvac_mode(self, hvac_mode: HVACMode) -> None:
        """Switch this zone between `"heat"` and `"off"` (until local 23:00)."""
        mode_str = str(hvac_mode)
        if mode_str not in (HVACMode.HEAT, HVACMode.OFF):
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="unsupported_hvac_mode",
                translation_placeholders={
                    "mode": mode_str,
                    "zone": self._zone_key.value,
                },
            )
        if mode_str == HVACMode.HEAT:
            self._ensure_heating_allowed()
        elif self._is_global_stop(self._snapshot()):
            return
        await self.coordinator.async_set_zone_hvac_mode(
            self._zone_key, cast(Literal["heat", "off"], mode_str)
        )

    async def async_turn_on(self) -> None:
        """Turn heating on for this zone (clears manual OFF override)."""
        await self.async_set_hvac_mode(HVACMode.HEAT)

    async def async_turn_off(self) -> None:
        """Turn heating off for this zone until local 23:00 ("Uit is uit")."""
        await self.async_set_hvac_mode(HVACMode.OFF)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register all 9 BetonBatterij zone climate entities."""
    del hass
    coordinator = entry.runtime_data
    async_add_entities(
        BetonBatterijClimateEntity(coordinator, entry.entry_id, zone_key)
        for zone_key in layer2_contracts.CANONICAL_ZONE_KEYS
    )
