"""Sensor staleness, hardware availability, and HA Repairs manager (Layer 2a).

Owns resolution-aware Zigbee staleness with frozen-sensor latching,
`last_reported`-preferred timestamps, missing-entity offline detection,
explicit seasonal Repair thresholds, orphaned Repair cleanup, and monotonic
timers immune to NTP boot jumps. 72-hour summer hysteresis lives exclusively
in `domain/mode_controller.py`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..const import (
    DOMAIN,
    REPAIR_ISSUE_EEPROM_DAILY_CAP,
    REPAIR_ISSUE_FORECAST_OUTAGE_24H,
    REPAIR_ISSUE_HARDWARE_OFFLINE_PREFIX,
    REPAIR_ISSUE_HEATING_MODE_MISMATCH,
    REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX,
    REPAIR_ISSUE_SONOFF_MAX_RUNTIME,
)
from ..domain import layer2_contracts as l2
from ..domain import time_utils
from ..house_config import (
    HOUSE_ENTITIES,
    ROOM_SENSORS,
    HouseEntityConfig,
    RoomSensorConfig,
)
from ._ha_compat import HomeAssistant, IssueSeverity, issue_registry
from .ha_state_reader import parse_state_float, state_timestamp_utc

_LOGGER = logging.getLogger(__name__)
_OFFLINE_STATES = frozenset({"unavailable", "unknown", "none", ""})
_STATUS_OFFLINE_STATES = frozenset({"off", "unavailable", "unknown", "none", ""})

STALE_COMBINED_LOW_RES_S: float = 10_800.0
STALE_TEMP_ONLY_LOW_RES_S: float = 14_400.0
STALE_COMBINED_HIGH_RES_S: float = 7_200.0
STALE_TEMP_ONLY_HIGH_RES_S: float = 10_800.0
HIGH_RES_THRESHOLD_C: float = 0.1
REPAIR_SENSOR_OFFLINE_HEATING_S: float = 24 * 3600.0
REPAIR_SENSOR_OFFLINE_IDLE_S: float = 48 * 3600.0
REPAIR_HARDWARE_OFFLINE_S: float = 3600.0
REPAIR_HARDWARE_ONLINE_CLEAR_S: float = 300.0
HEISHAMON_OFFLINE_GRACE_S: float = 180.0
REPAIR_HEATING_MODE_MISMATCH_S: float = 300.0
REPAIR_FORECAST_OUTAGE_S: float = 24 * 3600.0
REPAIR_EEPROM_DAILY_CAP_DEFAULT: int = 40
REPAIR_EEPROM_CLEAR_THRESHOLD_DEFAULT: int = 35
_MAX_INIT_SENSOR_AGE_S: float = 7 * 86_400.0
_MANIFOLD_NODES: tuple[l2.ManifoldNodeId, ...] = ("verdeler_1e", "verdeler_2e")


@dataclass(frozen=True, slots=True)
class ZoneHealthStatus:
    """Staleness, offline, and frozen-latch status for one room thermometer."""

    zone_key: l2.ZoneKey
    stale: bool
    offline: bool
    latched_frozen: bool
    reason: l2.ReasonCode | None
    temp_age_s: float | None
    combined_age_s: float | None
    resolution_c: float


@dataclass(frozen=True, slots=True)
class WatchdogCheckResult:
    """Result of one 1-minute watchdog health pass."""

    zone_health: Mapping[l2.ZoneKey, ZoneHealthStatus]
    stale_zones: frozenset[l2.ZoneKey]
    offline_manifolds: frozenset[l2.ManifoldNodeId]
    unavailable_valve_zones: frozenset[l2.ZoneKey]
    heishamon_online: bool
    heating_mode_mismatch: bool


@dataclass(frozen=True, slots=True)
class RepairSignals:
    """Snapshot of fault signals evaluated by `async_reconcile_repairs`."""

    monotonic_s: float
    eeprom_writes_24h: int = 0
    eeprom_daily_cap: int = REPAIR_EEPROM_DAILY_CAP_DEFAULT
    legionella_watchdog_fault: bool = False
    wp_heating_mode: str | None = "direct"
    wp_cooling_active: bool = False
    forecast_quality: l2.ForecastQuality = l2.ForecastQuality.FULL
    is_heating_season: bool = True  # 24 h heating season, 48 h Zomer/Afwezig
    active_control: bool = True
    is_summer: bool = False
    suppress_forecast_outage: bool = False


class WatchdogManager:
    """Monitors sensor staleness, ESPHome/HeishaMon health, and 6 HA Repairs."""

    def __init__(
        self,
        hass: HomeAssistant,
        entities: HouseEntityConfig = HOUSE_ENTITIES,
        room_sensors: Mapping[str, RoomSensorConfig] = ROOM_SENSORS,
        *,
        sensor_offline_heating_s: float = REPAIR_SENSOR_OFFLINE_HEATING_S,
        sensor_offline_idle_s: float = REPAIR_SENSOR_OFFLINE_IDLE_S,
        hardware_offline_repair_s: float = REPAIR_HARDWARE_OFFLINE_S,
        hardware_online_clear_s: float = REPAIR_HARDWARE_ONLINE_CLEAR_S,
        heishamon_offline_grace_s: float = HEISHAMON_OFFLINE_GRACE_S,
        heating_mode_mismatch_s: float = REPAIR_HEATING_MODE_MISMATCH_S,
        forecast_outage_s: float = REPAIR_FORECAST_OUTAGE_S,
        eeprom_clear_threshold: int = REPAIR_EEPROM_CLEAR_THRESHOLD_DEFAULT,
    ) -> None:
        """Initialize the watchdog manager and monotonic duration trackers."""
        self.hass = hass
        self.entities = entities
        self.room_sensors = dict(room_sensors)
        self.sensor_offline_heating_s = max(3600.0, float(sensor_offline_heating_s))
        self.sensor_offline_idle_s = max(
            self.sensor_offline_heating_s, float(sensor_offline_idle_s)
        )
        self.hardware_offline_repair_s = max(60.0, float(hardware_offline_repair_s))
        self.hardware_online_clear_s = max(0.0, float(hardware_online_clear_s))
        self.heishamon_offline_grace_s = max(0.0, float(heishamon_offline_grace_s))
        self.heating_mode_mismatch_s = max(0.0, float(heating_mode_mismatch_s))
        self.forecast_outage_s = max(3600.0, float(forecast_outage_s))
        self.eeprom_clear_threshold = max(0, int(eeprom_clear_threshold))
        self._temp_sig: dict[l2.ZoneKey, tuple[float, int | None]] = {}
        self._temp_mono: dict[l2.ZoneKey, float] = {}
        self._hum_sig: dict[l2.ZoneKey, tuple[float, int | None]] = {}
        self._hum_mono: dict[l2.ZoneKey, float] = {}
        self._frozen_latch: set[l2.ZoneKey] = set()
        self._sensor_unhealthy_mono: dict[l2.ZoneKey, float] = {}
        self._hw_offline_mono: dict[str, float] = {}
        self._hw_online_mono: dict[str, float] = {}
        self._heishamon_unavail_mono: float | None = None
        self._heating_mode_mismatch_mono: float | None = None
        self._fallback_basis_mono: float | None = None
        self._active_issues: set[str] = set()
        self._registry_synced: bool = False
        self._last_check: WatchdogCheckResult | None = None

    @property
    def active_problem_codes(self) -> tuple[str, ...]:
        """Sorted active HA Repair issue codes for the problem binary sensor."""
        return tuple(sorted(self._active_issues))

    @property
    def last_check(self) -> WatchdogCheckResult | None:
        """Most recent 1-minute watchdog health result."""
        return self._last_check

    def _state_obj(self, entity_id: str) -> Any:
        if not entity_id:
            return None
        states = getattr(self.hass, "states", None)
        if states is None:
            return None
        return states.get(entity_id)

    def _is_entity_offline(self, entity_id: str) -> bool:
        """Return True when `entity_id` is missing (`None`), unavailable, or unknown."""
        ha_state = self._state_obj(entity_id)
        if ha_state is None:
            return True
        return str(getattr(ha_state, "state", "")).strip().lower() in _OFFLINE_STATES

    def _track_sensor_age(
        self,
        signatures: dict[l2.ZoneKey, tuple[float, int | None]],
        last_change_monos: dict[l2.ZoneKey, float],
        zone_key: l2.ZoneKey,
        reading_value: float,
        ts_utc: int | None,
        now_utc: int,
        monotonic_s: float,
    ) -> tuple[float, bool]:
        previous_signature = signatures.get(zone_key)
        if previous_signature is None:
            if ts_utc is not None:
                initial_age_s = min(
                    _MAX_INIT_SENSOR_AGE_S, max(0.0, float(now_utc - ts_utc))
                )
            else:
                initial_age_s = 0.0
            signatures[zone_key] = (reading_value, ts_utc)
            last_change_monos[zone_key] = monotonic_s - initial_age_s
            return initial_age_s, False
        if previous_signature[0] != reading_value or (
            ts_utc is not None and ts_utc != previous_signature[1]
        ):
            signatures[zone_key] = (reading_value, ts_utc)
            last_change_monos[zone_key] = monotonic_s
            return 0.0, True
        return max(0.0, monotonic_s - last_change_monos[zone_key]), False

    def _check_zone_sensor(
        self,
        zone_key: l2.ZoneKey,
        now_utc: int,
        monotonic_s: float,
        *,
        actively_heated: bool,
    ) -> ZoneHealthStatus:
        sensor_config = self.room_sensors.get(zone_key)
        if (
            sensor_config is not None
            and time_utils.is_finite_float(sensor_config.resolution_c)
            and sensor_config.resolution_c > 0.0
        ):
            resolution_c = float(sensor_config.resolution_c)
        else:
            resolution_c = 0.1

        if resolution_c < HIGH_RES_THRESHOLD_C:
            combined_stale_limit_s = STALE_COMBINED_HIGH_RES_S
            temp_only_stale_limit_s = STALE_TEMP_ONLY_HIGH_RES_S
        else:
            combined_stale_limit_s = STALE_COMBINED_LOW_RES_S
            temp_only_stale_limit_s = STALE_TEMP_ONLY_LOW_RES_S

        temp_state = (
            self._state_obj(sensor_config.temp_entity_id)
            if sensor_config is not None
            else None
        )
        temp_value = parse_state_float(temp_state)
        if temp_value is None:
            self._temp_sig.pop(zone_key, None)
            self._temp_mono.pop(zone_key, None)
            self._frozen_latch.discard(zone_key)
            self._sensor_unhealthy_mono.setdefault(zone_key, monotonic_s)
            return ZoneHealthStatus(
                zone_key=zone_key,
                stale=True,
                offline=True,
                latched_frozen=False,
                reason=l2.ReasonCode.SENSOR_STALE,
                temp_age_s=None,
                combined_age_s=None,
                resolution_c=resolution_c,
            )

        temp_age_s, temp_fresh = self._track_sensor_age(
            self._temp_sig,
            self._temp_mono,
            zone_key,
            temp_value,
            state_timestamp_utc(temp_state),
            now_utc,
            monotonic_s,
        )
        humidity_age_s: float | None = None
        humidity_fresh = False
        if sensor_config is not None and sensor_config.humidity_entity_id:
            humidity_state = self._state_obj(sensor_config.humidity_entity_id)
            humidity_value = parse_state_float(humidity_state)
            if humidity_value is not None:
                humidity_age_s, humidity_fresh = self._track_sensor_age(
                    self._hum_sig,
                    self._hum_mono,
                    zone_key,
                    humidity_value,
                    state_timestamp_utc(humidity_state),
                    now_utc,
                    monotonic_s,
                )

        if humidity_age_s is not None:
            combined_age_s = min(temp_age_s, humidity_age_s)
        else:
            combined_age_s = temp_age_s
        is_frozen = (
            combined_age_s > combined_stale_limit_s
            or temp_age_s > temp_only_stale_limit_s
        )
        if is_frozen:
            self._sensor_unhealthy_mono.setdefault(
                zone_key, monotonic_s - combined_age_s
            )
            if actively_heated:
                self._frozen_latch.add(
                    zone_key
                )  # Stays latched until real sensor update
        else:
            self._sensor_unhealthy_mono.pop(zone_key, None)
            if temp_fresh or humidity_fresh or zone_key not in self._frozen_latch:
                self._frozen_latch.discard(zone_key)
        latched = zone_key in self._frozen_latch
        stale = latched or (actively_heated and is_frozen)
        stale_reason = l2.ReasonCode.SENSOR_STALE if stale else None
        return ZoneHealthStatus(
            zone_key=zone_key,
            stale=stale,
            offline=False,
            latched_frozen=latched,
            reason=stale_reason,
            temp_age_s=temp_age_s,
            combined_age_s=combined_age_s,
            resolution_c=resolution_c,
        )

    def _check_manifold_offline(self, node_id: l2.ManifoldNodeId) -> bool:
        if node_id == "verdeler_1e":
            status_entity_id = self.entities.esphome_1e_status
        else:
            status_entity_id = self.entities.esphome_2e_status
        if status_entity_id:
            ha_state = self._state_obj(status_entity_id)
            if (
                ha_state is None
                or str(getattr(ha_state, "state", "")).strip().lower()
                in _STATUS_OFFLINE_STATES
            ):
                return True
        switches = list(
            dict.fromkeys(
                entity_id
                for zone_key in l2.CANONICAL_ZONE_KEYS
                if zone_key.manifold_node_id == node_id
                for entity_id in self.entities.zone_valves.get(zone_key, ())
                if entity_id
            )
        )
        offline_count = sum(
            1 for entity_id in switches if self._is_entity_offline(entity_id)
        )
        return bool(switches) and (offline_count >= 2 or offline_count == len(switches))

    def _check_heishamon_online(self, monotonic_s: float) -> bool:
        critical_entities = (
            self.entities.wp_outlet_temp,
            self.entities.wp_threeway_valve,
            self.entities.wp_z1_climate,
        )
        if not any(
            self._is_entity_offline(entity_id) for entity_id in critical_entities
        ):
            self._heishamon_unavail_mono = None
            return True
        if self._heishamon_unavail_mono is None:
            self._heishamon_unavail_mono = monotonic_s
        return (
            monotonic_s - self._heishamon_unavail_mono
        ) < self.heishamon_offline_grace_s

    def _update_hw_tracker(
        self, hw_key: str, *, is_offline: bool, monotonic_s: float
    ) -> None:
        if is_offline:
            self._hw_online_mono.pop(hw_key, None)
            self._hw_offline_mono.setdefault(hw_key, monotonic_s)
        elif hw_key in self._hw_offline_mono:
            online_since_s = self._hw_online_mono.setdefault(hw_key, monotonic_s)
            if (monotonic_s - online_since_s) >= self.hardware_online_clear_s:
                self._hw_offline_mono.pop(hw_key, None)
                self._hw_online_mono.pop(hw_key, None)
        else:
            self._hw_online_mono.pop(hw_key, None)

    def check_1m(
        self,
        now_utc: int,
        monotonic_s: float | None = None,
        *,
        heated_zones: frozenset[l2.ZoneKey] | frozenset[str] = frozenset(),
    ) -> WatchdogCheckResult:
        """Run one 1-minute sensor-staleness, manifold, and HeishaMon pass."""
        current_mono_s = (
            float(monotonic_s) if monotonic_s is not None else time.monotonic()
        )
        heated_zone_names = {str(zone_id) for zone_id in heated_zones}
        zone_health = {
            zone_key: self._check_zone_sensor(
                zone_key,
                int(now_utc),
                current_mono_s,
                actively_heated=str(zone_key) in heated_zone_names,
            )
            for zone_key in l2.CANONICAL_ZONE_KEYS
        }
        offline_manifolds: set[l2.ManifoldNodeId] = set()
        unavailable_valve_zones: set[l2.ZoneKey] = set()
        for node_id in _MANIFOLD_NODES:
            is_offline = self._check_manifold_offline(node_id)
            self._update_hw_tracker(
                node_id, is_offline=is_offline, monotonic_s=current_mono_s
            )
            if is_offline:
                offline_manifolds.add(node_id)
                unavailable_valve_zones.update(
                    zone_key
                    for zone_key in l2.CANONICAL_ZONE_KEYS
                    if zone_key.manifold_node_id == node_id
                )
        for zone_key in l2.CANONICAL_ZONE_KEYS:
            if zone_key in unavailable_valve_zones:
                continue
            valve_entity_ids = self.entities.zone_valves.get(zone_key, ())
            if valve_entity_ids and all(
                self._is_entity_offline(entity_id) for entity_id in valve_entity_ids
            ):
                unavailable_valve_zones.add(zone_key)

        self._update_hw_tracker(
            "gpio_relay_one",
            is_offline=self._is_entity_offline(self.entities.valve_bg),
            monotonic_s=current_mono_s,
        )
        self._update_hw_tracker(
            "gpio_relay_two",
            is_offline=self._is_entity_offline(self.entities.pump_secondary_switch),
            monotonic_s=current_mono_s,
        )
        heishamon_online = self._check_heishamon_online(current_mono_s)
        self._update_hw_tracker(
            "heishamon", is_offline=not heishamon_online, monotonic_s=current_mono_s
        )

        heating_mode_state = self._state_obj(self.entities.wp_heating_mode)
        if heating_mode_state is not None:
            raw_heating_mode = (
                str(getattr(heating_mode_state, "state", "")).strip().lower()
            )
        else:
            raw_heating_mode = ""
        heating_mode_mismatch = bool(
            raw_heating_mode
            and raw_heating_mode not in _OFFLINE_STATES
            and raw_heating_mode != "direct"
        )
        stale_zones = frozenset(
            zone_key
            for zone_key, health_status in zone_health.items()
            if health_status.stale
        )
        self._last_check = WatchdogCheckResult(
            zone_health,
            stale_zones,
            frozenset(offline_manifolds),
            frozenset(unavailable_valve_zones),
            heishamon_online,
            heating_mode_mismatch,
        )
        return self._last_check

    def _discover_registry_issues(self) -> set[str]:
        getter = getattr(issue_registry, "async_get", None)
        if not callable(getter):
            return set()
        issues = getattr(getter(self.hass), "issues", None)
        if not isinstance(issues, Mapping):
            return set()
        return {
            issue_id
            for domain_name, issue_id in issues
            if domain_name == DOMAIN and isinstance(issue_id, str)
        }

    async def async_clear_stale_repairs(
        self, keep_issue_ids: frozenset[str] = frozenset()
    ) -> int:
        """Delete orphaned `DOMAIN` Repairs on reload or shutdown."""
        stale_ids = sorted(
            (self._active_issues | self._discover_registry_issues()) - keep_issue_ids
        )
        for issue_id in stale_ids:
            _LOGGER.info("Clearing stale BetonBatterij repair issue '%s'", issue_id)
            issue_registry.async_delete_issue(self.hass, DOMAIN, issue_id)
            self._active_issues.discard(issue_id)
        self._registry_synced = True
        return len(stale_ids)

    async def async_reconcile_repairs(self, signals: RepairSignals) -> tuple[str, ...]:
        """Reconcile the 6 real HA Repair classes idempotently on monotonic timers."""
        if not self._registry_synced:
            self._active_issues |= self._discover_registry_issues()
            self._registry_synced = True
        monotonic_s = float(signals.monotonic_s)
        desired: dict[str, tuple[IssueSeverity, str, dict[str, str] | None]] = {}
        if signals.is_heating_season:
            sensor_offline_limit_s = self.sensor_offline_heating_s
        else:
            sensor_offline_limit_s = self.sensor_offline_idle_s

        for zone_key, unhealthy_since_mono_s in list(
            self._sensor_unhealthy_mono.items()
        ):
            if (monotonic_s - unhealthy_since_mono_s) >= sensor_offline_limit_s:
                issue_id = f"{REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}{zone_key}"
                desired[issue_id] = (
                    IssueSeverity.WARNING,
                    "sensor_offline",
                    {"zone": str(zone_key)},
                )
        for hw_key, offline_since_mono_s in list(self._hw_offline_mono.items()):
            issue_id = f"{REPAIR_ISSUE_HARDWARE_OFFLINE_PREFIX}{hw_key}"
            exceeded_offline_threshold = (
                hw_key not in self._hw_online_mono
                and (monotonic_s - offline_since_mono_s)
                >= self.hardware_offline_repair_s
            )
            if exceeded_offline_threshold or issue_id in self._active_issues:
                desired[issue_id] = (
                    IssueSeverity.ERROR,
                    "hardware_offline",
                    {"device": hw_key},
                )
        if signals.active_control and (
            signals.eeprom_writes_24h >= signals.eeprom_daily_cap
            or (
                REPAIR_ISSUE_EEPROM_DAILY_CAP in self._active_issues
                and signals.eeprom_writes_24h >= self.eeprom_clear_threshold
            )
        ):
            desired[REPAIR_ISSUE_EEPROM_DAILY_CAP] = (
                IssueSeverity.ERROR,
                REPAIR_ISSUE_EEPROM_DAILY_CAP,
                {
                    "writes": str(int(signals.eeprom_writes_24h)),
                    "cap": str(int(signals.eeprom_daily_cap)),
                },
            )
        if signals.active_control and signals.legionella_watchdog_fault:
            desired[REPAIR_ISSUE_SONOFF_MAX_RUNTIME] = (
                IssueSeverity.ERROR,
                REPAIR_ISSUE_SONOFF_MAX_RUNTIME,
                None,
            )

        if isinstance(signals.wp_heating_mode, str):
            normalized_heating_mode = signals.wp_heating_mode.strip().lower()
        else:
            normalized_heating_mode = ""
        if (
            signals.active_control
            and not signals.is_summer
            and not signals.wp_cooling_active
            and normalized_heating_mode
            and normalized_heating_mode not in _OFFLINE_STATES
            and normalized_heating_mode != "direct"
        ):
            if self._heating_mode_mismatch_mono is None:
                self._heating_mode_mismatch_mono = monotonic_s
            if (
                monotonic_s - self._heating_mode_mismatch_mono
            ) >= self.heating_mode_mismatch_s:
                desired[REPAIR_ISSUE_HEATING_MODE_MISMATCH] = (
                    IssueSeverity.ERROR,
                    REPAIR_ISSUE_HEATING_MODE_MISMATCH,
                    {"mode": signals.wp_heating_mode or "unknown"},
                )
        else:
            self._heating_mode_mismatch_mono = None

        if (
            signals.forecast_quality is l2.ForecastQuality.FALLBACK_BASIS
            and not signals.suppress_forecast_outage
        ):
            if self._fallback_basis_mono is None:
                self._fallback_basis_mono = monotonic_s
            if (monotonic_s - self._fallback_basis_mono) >= self.forecast_outage_s:
                desired[REPAIR_ISSUE_FORECAST_OUTAGE_24H] = (
                    IssueSeverity.WARNING,
                    REPAIR_ISSUE_FORECAST_OUTAGE_24H,
                    None,
                )
        else:
            self._fallback_basis_mono = None

        for issue_id, (severity, translation_key, placeholders) in desired.items():
            if issue_id not in self._active_issues:
                _LOGGER.warning(
                    "Creating BetonBatterij repair issue '%s' (severity=%s)",
                    issue_id,
                    severity,
                )
                issue_registry.async_create_issue(
                    self.hass,
                    DOMAIN,
                    issue_id,
                    is_fixable=False,
                    is_persistent=False,
                    severity=severity,
                    translation_key=translation_key,
                    translation_placeholders=placeholders,
                )
                self._active_issues.add(issue_id)
        for issue_id in sorted(self._active_issues - set(desired)):
            _LOGGER.info("Clearing BetonBatterij repair issue '%s'", issue_id)
            issue_registry.async_delete_issue(self.hass, DOMAIN, issue_id)
            self._active_issues.discard(issue_id)
        return self.active_problem_codes


__all__ = [
    "HEISHAMON_OFFLINE_GRACE_S",
    "REPAIR_EEPROM_CLEAR_THRESHOLD_DEFAULT",
    "REPAIR_EEPROM_DAILY_CAP_DEFAULT",
    "REPAIR_FORECAST_OUTAGE_S",
    "REPAIR_HARDWARE_OFFLINE_S",
    "REPAIR_HARDWARE_ONLINE_CLEAR_S",
    "REPAIR_HEATING_MODE_MISMATCH_S",
    "REPAIR_SENSOR_OFFLINE_HEATING_S",
    "REPAIR_SENSOR_OFFLINE_IDLE_S",
    "STALE_COMBINED_HIGH_RES_S",
    "STALE_COMBINED_LOW_RES_S",
    "STALE_TEMP_ONLY_HIGH_RES_S",
    "STALE_TEMP_ONLY_LOW_RES_S",
    "RepairSignals",
    "WatchdogCheckResult",
    "WatchdogManager",
    "ZoneHealthStatus",
]
