"""Layer 1 & Layer 2a sensor entities for BetonBatterij.

Preserves 100% of all 13 Layer 1 `unique_id`s and `entity_id`s on per-room Zone
sub-devices (`wk` -> Woonkamer, `kt` -> Kantoor) and the central Hub. Implements
all 11 Layer 2a Hub and Warmtapwater sensors via declarative
`BetonBatterijL2SensorDescription(SensorEntityDescription)` + `BetonBatterijL2Sensor`
plus specialized `BetonBatterijLadingSensor`, `BetonBatterijAutonomieSensor`,
and `BetonBatterijHeartbeatSensor`, reading strictly from typed
`CoordinatorSnapshot` with zero `getattr(coordinator, "last_*")` calls and full
`(native_value, attrs)` change tracking.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from . import (
    BetonBatterijConfigEntry,
    const,
)
from . import (
    device_info as device_info_builder,
)
from .domain import (
    contracts,
    cop_model,
    layer2_contracts,
    priors,
    time_utils,
)
from .ha_bridge import _ha_compat as ha
from .ha_bridge import row_utils, status_formatting
from .ha_bridge.snapshot import CoordinatorSnapshot

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0
HEARTBEAT_THROTTLE_S: float = 300.0


def _round_finite(value: Any, ndigits: int = 2) -> float | None:
    """Round finite numeric values, returning `None` for missing/non-finite."""
    if not time_utils.is_finite_float(value):
        return None
    return round(float(value), ndigits)


def _round_to_precision(value: float, precision: int) -> int | float:
    """Round a finite float to `precision` decimals (or `int` when `<= 0`)."""
    if precision <= 0:
        return round(value)
    return round(value, precision)


def _epoch_to_utc_datetime(ts_utc: int | None) -> datetime | None:
    """Convert UTC epoch seconds to a timezone-aware UTC `datetime`."""
    if ts_utc is None or isinstance(ts_utc, bool):
        return None
    return datetime.fromtimestamp(int(ts_utc), tz=UTC)


def _get_coordinator_snapshot(
    coordinator: BetonBatterijCoordinator,
) -> CoordinatorSnapshot | None:
    """Return the typed `CoordinatorSnapshot` if currently populated."""
    data = getattr(coordinator, "data", None)
    if isinstance(data, CoordinatorSnapshot):
        return data
    return None


def _forecast_quality(snapshot: CoordinatorSnapshot) -> str | None:
    """Derive the forecast quality enum value from the active day plan."""
    if snapshot.mode.fallback_basis:
        return str(layer2_contracts.ForecastQuality.FALLBACK_BASIS)
    if snapshot.day_plan is None:
        return None
    if len(snapshot.day_plan.slots) < const.HORIZON_NOMINAL_MIN_SLOTS:
        return str(layer2_contracts.ForecastQuality.SHORT_HORIZON)
    return str(layer2_contracts.ForecastQuality.FULL)


def _serialize_plan_slots(
    day_plan: layer2_contracts.DayPlan | None,
) -> list[dict[str, Any]]:
    """Serialize day-plan quarter-hour slots for frontend chart attributes."""
    if day_plan is None or not day_plan.slots:
        return []
    serialized_slots: list[dict[str, Any]] = []
    for slot in day_plan.slots:
        if time_utils.is_finite_float(slot.p_kaal_eur_kwh):
            epex_ct_kwh = _round_finite(float(slot.p_kaal_eur_kwh) * 100.0, 2)
        else:
            epex_ct_kwh = None
        if slot.t_sup_c is not None:
            supply_temp_c: int | None = int(slot.t_sup_c)
        else:
            supply_temp_c = None
        serialized_slots.append(
            {
                "ts_ms": int(slot.ts_utc) * 1000,
                "epex_ct": epex_ct_kwh,
                "eff_heat_ct": _round_finite(slot.eff_heat_ct_kwh, 2),
                "cv_active": int(bool(slot.wp_active and not slot.dhw_reserved)),
                "t_sup_c": supply_temp_c,
                "dhw_active": int(bool(slot.dhw_reserved)),
                "legionella_active": int(bool(slot.legionella_planned)),
            }
        )
    return serialized_slots


# ---------------------------------------------------------------------------
# Layer 1 Base & Zone/Fit Sensors (13 entities — frozen unique_ids!)
# ---------------------------------------------------------------------------


class SmartThrottledSensor(
    ha.CoordinatorEntity["BetonBatterijCoordinator"], ha.SensorEntity
):
    """Base sensor with deadband and heartbeat Recorder throttling."""

    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        object_id: str,
        translation_key: str,
        *,
        deadband: float,
        max_interval_s: float,
        precision: int = 1,
        idle_zero_max_interval_s: float | None = None,
        zero_clamp_threshold: float = 0.0,
        zero_transition_immediate: bool = False,
        unique_id: str | None = None,
        device_info: ha.DeviceInfo | None = None,
        unavailable_on_none: bool = True,
    ) -> None:
        """Initialize the smart-throttled sensor."""
        super().__init__(coordinator)
        self.entity_id = f"sensor.{object_id}"
        if unique_id is not None:
            self._attr_unique_id = unique_id
        else:
            self._attr_unique_id = f"{const.DOMAIN}_{object_id}"
        self._attr_translation_key = translation_key
        if device_info is not None:
            self._attr_device_info = device_info
        else:
            self._attr_device_info = device_info_builder.build_hub_device_info(entry_id)
        self._attr_suggested_display_precision = precision
        self.deadband = float(deadband)
        self.max_interval_s = float(max_interval_s)
        if idle_zero_max_interval_s is not None:
            self.idle_zero_max_interval_s: float | None = float(
                idle_zero_max_interval_s
            )
        else:
            self.idle_zero_max_interval_s = None
        self.zero_clamp_threshold = float(zero_clamp_threshold)
        self.zero_transition_immediate = bool(zero_transition_immediate)
        self.precision = int(precision)
        self._unavailable_on_none = bool(unavailable_on_none)
        self._has_published = False
        self._is_value_available = True
        self._last_published_raw: float | None = None
        self._last_publish_mono = 0.0
        self.write_count = 0

    @property
    def available(self) -> bool:
        """Whether the coordinator and underlying signal are available."""
        return bool(super().available) and self._is_value_available

    def preprocess_value(self, raw_value: float | None) -> float | None:
        """Normalize non-finite values to `None` and apply zero-clamping."""
        if raw_value is None or not time_utils.is_finite_float(raw_value):
            return None
        numeric_value = float(raw_value)
        if (
            self.zero_clamp_threshold > 0.0
            and abs(numeric_value) < self.zero_clamp_threshold
        ):
            return 0.0
        return numeric_value

    def evaluate_update(self, raw_value: float | None, t_mono: float) -> bool:
        """Apply deadband and heartbeat gate; update state if triggered."""
        candidate_value = self.preprocess_value(raw_value)
        null_state_changed = (candidate_value is None) != (
            self._last_published_raw is None
        )
        should_write = not self._has_published or null_state_changed

        if (
            not should_write
            and candidate_value is not None
            and self._last_published_raw is not None
        ):
            previous_value = self._last_published_raw
            idle_zero_max_interval_s = self.idle_zero_max_interval_s
            if (
                idle_zero_max_interval_s is not None
                and candidate_value == 0.0
                and previous_value == 0.0
            ):
                active_max_interval_s = idle_zero_max_interval_s
            else:
                active_max_interval_s = self.max_interval_s

            zero_boundary_crossed = self.zero_transition_immediate and (
                (candidate_value == 0.0) != (previous_value == 0.0)
            )
            exceeded_deadband = abs(candidate_value - previous_value) >= (
                self.deadband - 1e-9
            )
            heartbeat_due = (t_mono - self._last_publish_mono) >= (
                active_max_interval_s - 1e-6
            )
            should_write = zero_boundary_crossed or exceeded_deadband or heartbeat_due

        if not should_write:
            return False

        self._has_published = True
        self._last_published_raw = candidate_value
        self._last_publish_mono = float(t_mono)
        self.write_count += 1
        if candidate_value is None:
            self._is_value_available = not self._unavailable_on_none
            self._attr_native_value = None
        else:
            self._is_value_available = True
            self._attr_native_value = _round_to_precision(
                candidate_value, self.precision
            )
        return True

    def _read_raw_value(self) -> float | None:
        return None

    def _build_attributes(self) -> dict[str, Any] | None:
        return None

    async def async_added_to_hass(self) -> None:
        """Seed initial state immediately upon entity registration."""
        await super().async_added_to_hass()
        self._handle_coordinator_update()

    @ha.callback
    def _handle_coordinator_update(self) -> None:
        raw_value = self._read_raw_value()
        attributes = self._build_attributes()
        if attributes is not None:
            self._attr_extra_state_attributes = attributes
        if self.evaluate_update(raw_value, time.monotonic()):
            self.async_write_ha_state()


@dataclass(frozen=True, kw_only=True)
class ZoneMetricSpec:
    """Declarative specification for one throttled Layer 1 zone sensor."""

    zone: contracts.ZoneId
    object_id: str
    unit: str
    device_class: Any
    deadband: float
    max_interval_s: float
    precision: int
    extractor: Callable[[contracts.ZoneSnapshot], float | None]
    idle_zero_max_interval_s: float | None = None
    zero_clamp_threshold: float = 0.0
    zero_transition_immediate: bool = False
    attr_builder: (
        Callable[[contracts.ZoneSnapshot, BetonBatterijCoordinator], dict[str, Any]]
        | None
    ) = None


class ZoneMetricThrottledSensor(SmartThrottledSensor):
    """Zone-bound Layer 1 telemetry sensor (`wk` or `kt`) on Zone sub-device."""

    _unrecorded_attributes = frozenset(
        {"t_floor_std_c", "stored_slab_energy_wh", "sensor_stale"}
    )

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        zone: contracts.ZoneId,
        object_id: str,
        *,
        unit: str,
        device_class: Any,
        deadband: float,
        max_interval_s: float,
        precision: int,
        extractor: Callable[[contracts.ZoneSnapshot], float | None],
        idle_zero_max_interval_s: float | None = None,
        zero_clamp_threshold: float = 0.0,
        zero_transition_immediate: bool = False,
        attr_builder: (
            Callable[[contracts.ZoneSnapshot, BetonBatterijCoordinator], dict[str, Any]]
            | None
        ) = None,
    ) -> None:
        """Initialize the Layer 1 zone telemetry sensor with frozen `unique_id`."""
        hub_device_id = device_info_builder.resolve_coordinator_hub_device_id(
            coordinator, entry_id
        )
        super().__init__(
            coordinator,
            entry_id,
            object_id,
            object_id,
            deadband=deadband,
            max_interval_s=max_interval_s,
            precision=precision,
            idle_zero_max_interval_s=idle_zero_max_interval_s,
            zero_clamp_threshold=zero_clamp_threshold,
            zero_transition_immediate=zero_transition_immediate,
            unique_id=f"{const.DOMAIN}_{object_id}",
            device_info=device_info_builder.build_zone_device_info(
                entry_id, zone, via_device_id=hub_device_id
            ),
        )
        self._zone = zone
        self._extractor = extractor
        self._attr_builder = attr_builder
        self._attr_native_unit_of_measurement = unit
        self._attr_device_class = device_class
        self._attr_state_class = ha.SensorStateClass.MEASUREMENT

    @classmethod
    def from_spec(
        cls,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        spec: ZoneMetricSpec,
    ) -> ZoneMetricThrottledSensor:
        """Construct a `ZoneMetricThrottledSensor` from a `ZoneMetricSpec`."""
        return cls(
            coordinator,
            entry_id,
            spec.zone,
            spec.object_id,
            unit=spec.unit,
            device_class=spec.device_class,
            deadband=spec.deadband,
            max_interval_s=spec.max_interval_s,
            precision=spec.precision,
            extractor=spec.extractor,
            idle_zero_max_interval_s=spec.idle_zero_max_interval_s,
            zero_clamp_threshold=spec.zero_clamp_threshold,
            zero_transition_immediate=spec.zero_transition_immediate,
            attr_builder=spec.attr_builder,
        )

    def _get_snapshot(self) -> contracts.ZoneSnapshot | None:
        coordinator_snapshot = _get_coordinator_snapshot(self.coordinator)
        if coordinator_snapshot is not None:
            if self._zone == "wk":
                return coordinator_snapshot.wk
            return coordinator_snapshot.kt
        data = getattr(self.coordinator, "data", None)
        if isinstance(data, Mapping) and self._zone in data:
            return data[self._zone]
        return self.coordinator.engine.get_zone_snapshot(self._zone)

    def _read_raw_value(self) -> float | None:
        zone_snapshot = self._get_snapshot()
        if zone_snapshot is None:
            return None
        return self._extractor(zone_snapshot)

    def _build_attributes(self) -> dict[str, Any] | None:
        if self._attr_builder is None:
            return None
        zone_snapshot = self._get_snapshot()
        if zone_snapshot is None:
            return None
        return self._attr_builder(zone_snapshot, self.coordinator)


class BetonBatterijZoneFitSensor(
    ha.CoordinatorEntity["BetonBatterijCoordinator"], ha.SensorEntity
):
    """Diagnostic 14-day 6h-hindcast RMSE sensor (`4x/day` + on button)."""

    _attr_has_entity_name = True
    _attr_entity_category = ha.EntityCategory.DIAGNOSTIC
    _attr_native_unit_of_measurement = ha.UnitOfTemperature.CELSIUS
    _attr_state_class = ha.SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 2
    _DICT_KEYS = (
        "parameters_active",
        "parameters_day1_prior",
        "correlation_matrix",
        "regime_rmses",
        "overall_6h",
        "last_calibration",
    )
    _unrecorded_attributes = frozenset(
        (
            *_DICT_KEYS,
            "fisher_1sigma_std",
            "collinearity_warnings",
            "bound_warnings",
            "ringbuffer_rows",
        )
    )

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        zone: contracts.ZoneId,
        object_id: str,
        translation_key: str,
    ) -> None:
        """Initialize the diagnostic zone hindcast-fit sensor."""
        super().__init__(coordinator)
        self._zone = zone
        self.entity_id = f"sensor.{object_id}"
        self._attr_unique_id = f"{const.DOMAIN}_{object_id}"
        self._attr_translation_key = translation_key
        self._attr_device_info = device_info_builder.build_zone_device_info(
            entry_id,
            zone,
            via_device_id=device_info_builder.resolve_coordinator_hub_device_id(
                coordinator, entry_id
            ),
        )
        self._last_fit_gen: int | None = None

    async def async_added_to_hass(self) -> None:
        """Populate initial diagnostic readout on startup."""
        await super().async_added_to_hass()
        self._refresh_from_engine(force=True)

    @ha.callback
    def _handle_coordinator_update(self) -> None:
        self._refresh_from_engine(force=False)

    def _refresh_from_engine(self, *, force: bool) -> None:
        coordinator_snapshot = _get_coordinator_snapshot(self.coordinator)
        if coordinator_snapshot is not None:
            fit_generation = coordinator_snapshot.fit_sensor_generation
        else:
            fit_generation = self.coordinator.fit_sensor_generation
        if (
            not force
            and self._last_fit_gen is not None
            and fit_generation == self._last_fit_gen
        ):
            return
        self._last_fit_gen = fit_generation

        fit_summary = row_utils.to_plain_dict(
            self.coordinator.engine.get_zone_fit_summary(self._zone)
        )
        rmse = fit_summary.get("rmse_6h_c", fit_summary.get("rmse_end_c"))
        overall_6h = fit_summary.get("overall_6h")
        if rmse is None and isinstance(overall_6h, Mapping):
            rmse = overall_6h.get("rmse_end_c")

        attributes: dict[str, Any] = {
            section_key: dict(fit_summary.get(section_key) or {})
            for section_key in self._DICT_KEYS
        }
        attributes["fisher_1sigma_std"] = dict(
            fit_summary.get("fisher_1sigma_std")
            or fit_summary.get("posterior_std")
            or {}
        )
        attributes["collinearity_warnings"] = list(
            fit_summary.get("collinearity_warnings") or []
        )
        attributes["bound_warnings"] = list(fit_summary.get("bound_warnings") or [])
        if coordinator_snapshot is not None:
            attributes["ringbuffer_rows"] = coordinator_snapshot.ringbuffer_rows
        else:
            attributes["ringbuffer_rows"] = self.coordinator.ringbuffer.row_count

        self._attr_extra_state_attributes = time_utils.to_jsonable(attributes)
        self._attr_native_value = _round_finite(rmse, 2)
        self.async_write_ha_state()


class BetonBatterijCopFitSensor(
    ha.CoordinatorEntity["BetonBatterijCoordinator"], ha.SensorEntity
):
    """Diagnostic Panasonic 9 kW T-CAP COP curve sensor on the Hub device."""

    _attr_has_entity_name = True
    _attr_entity_category = ha.EntityCategory.DIAGNOSTIC
    _attr_native_unit_of_measurement = "COP"
    _attr_state_class = ha.SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 2
    _unrecorded_attributes = frozenset(
        {
            "eta_carnot_cv",
            "beta_defrost",
            "eta_carnot_dhw",
            "delta_p_wp_bias_w",
            "live_expected_cop",
            "cop_diagnostics",
            "buffer_offsets",
        }
    )

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the diagnostic heat-pump COP fit sensor."""
        super().__init__(coordinator)
        object_id = "betonbatterij_fit_warmtepomp_cop"
        self.entity_id = f"sensor.{object_id}"
        self._attr_unique_id = f"{const.DOMAIN}_{object_id}"
        self._attr_translation_key = "fit_warmtepomp_cop"
        self._attr_device_info = device_info_builder.build_hub_device_info(entry_id)
        self._last_fit_gen: int | None = None
        self._cached_cop_params: dict[str, Any] = {}
        self._cached_cop_diag: dict[str, Any] = {}
        self._cached_buf_offsets: dict[str, Any] = {}
        self._last_published_cop: float | None = None
        self._last_write_mono: float | None = None

    async def async_added_to_hass(self) -> None:
        """Populate initial COP readout on startup."""
        await super().async_added_to_hass()
        self._refresh_from_engine(force=True)

    @ha.callback
    def _handle_coordinator_update(self) -> None:
        self._refresh_from_engine(force=False)

    def _compute_live_expected_cop(
        self, cop_dict: Mapping[str, Any], diag_dict: Mapping[str, Any]
    ) -> float:
        """Delegate live space-heating COP prediction strictly to `domain/`."""
        raw_row = self.coordinator.last_raw_row
        engine = self.coordinator.engine
        if hasattr(engine, "predict_live_expected_cop"):
            try:
                predicted_cop = float(engine.predict_live_expected_cop(raw_row))
            except (TypeError, ValueError, ZeroDivisionError):
                predicted_cop = float("nan")
            if math.isfinite(predicted_cop) and predicted_cop > 0.0:
                return predicted_cop

        engine_cop_params = getattr(engine, "cop_params", None)
        if cop_dict:
            cop_params = contracts.CopParameters.from_dict(
                cop_dict, priors.DAY1_COP_PARAMS
            )
        elif isinstance(engine_cop_params, contracts.CopParameters):
            cop_params = engine_cop_params
        else:
            cop_params = priors.DAY1_COP_PARAMS

        raw_buffer_offsets = getattr(engine, "buffer_offsets", None)
        if isinstance(raw_buffer_offsets, contracts.BufferSensorOffsets):
            buffer_offsets = raw_buffer_offsets
        else:
            buffer_offsets = contracts.BufferSensorOffsets.from_dict(
                self._cached_buf_offsets, priors.DAY1_BUFFER_OFFSETS
            )
        return float(
            cop_model.predict_live_expected_cop_from_row(
                cop_params,
                raw_row,
                cop_diagnostics=diag_dict,
                buffer_offsets=buffer_offsets,
            )
        )

    def _refresh_from_engine(self, *, force: bool) -> None:
        coordinator_snapshot = _get_coordinator_snapshot(self.coordinator)
        if coordinator_snapshot is not None:
            fit_generation = coordinator_snapshot.fit_sensor_generation
        else:
            fit_generation = self.coordinator.fit_sensor_generation

        gen_changed = self._last_fit_gen is None or fit_generation != self._last_fit_gen
        if force or gen_changed:
            engine = self.coordinator.engine
            self._cached_cop_params = row_utils.to_plain_dict(
                getattr(engine, "cop_params", priors.DAY1_COP_PARAMS)
            )
            self._cached_cop_diag = row_utils.to_plain_dict(
                getattr(engine, "cop_diagnostics", None)
            )
            self._cached_buf_offsets = row_utils.to_plain_dict(
                getattr(engine, "buffer_offsets", priors.DAY1_BUFFER_OFFSETS)
            )
            self._last_fit_gen = fit_generation

        live_cop = round(
            self._compute_live_expected_cop(
                self._cached_cop_params, self._cached_cop_diag
            ),
            2,
        )
        now_mono = time.monotonic()
        exceeded_deadband = self._last_published_cop is None or abs(
            live_cop - self._last_published_cop
        ) >= (0.05 - 1e-9)
        heartbeat_due = (
            self._last_write_mono is None
            or (now_mono - self._last_write_mono) >= 3600.0
        )
        if not (force or gen_changed or exceeded_deadband or heartbeat_due):
            return

        cached_params = self._cached_cop_params
        default_params = priors.DAY1_COP_PARAMS
        self._last_published_cop = live_cop
        self._last_write_mono = now_mono
        self._attr_native_value = live_cop
        self._attr_extra_state_attributes = time_utils.to_jsonable(
            {
                "eta_carnot_cv": _round_finite(
                    cached_params.get("eta_carnot_cv", default_params.eta_carnot_cv),
                    4,
                ),
                "beta_defrost": _round_finite(
                    cached_params.get("beta_defrost", default_params.beta_defrost),
                    4,
                ),
                "eta_carnot_dhw": _round_finite(
                    cached_params.get("eta_carnot_dhw", default_params.eta_carnot_dhw),
                    4,
                ),
                "delta_p_wp_bias_w": _round_finite(
                    cached_params.get(
                        "delta_p_wp_bias_w", default_params.delta_p_wp_bias_w
                    ),
                    1,
                ),
                "live_expected_cop": _round_finite(live_cop, 2),
                "cop_diagnostics": self._cached_cop_diag,
                "buffer_offsets": self._cached_buf_offsets,
            }
        )
        self.async_write_ha_state()


# ---------------------------------------------------------------------------
# Layer 2a Declarative Descriptions & Value/Attribute Presenters
# ---------------------------------------------------------------------------


def _status_value(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> str:
    del coordinator
    summary = snapshot.status_summary_nl or "Initialiseren..."
    return summary.strip()[:255]


def _status_attrs(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> dict[str, Any]:
    step_plan = snapshot.step_plan
    if step_plan is not None:
        fsm_state = str(step_plan.fsm_state)
        eeprom_writes_24h = int(step_plan.eeprom_writes_24h)
        eeprom_budget_warning = bool(step_plan.eeprom_warning)
        eeprom_budget_exhausted = bool(step_plan.eeprom_cap_hit)
        heating_mode_mismatch = bool(step_plan.heating_mode_mismatch)
        secondary_harvest_active = (
            step_plan.fsm_state is layer2_contracts.ExecutionState.BUFFER_HARVEST
        )
        reasons = [str(reason) for reason in step_plan.reasons]
    else:
        fsm_state = str(layer2_contracts.ExecutionState.IDLE_OFF)
        eeprom_writes_24h = 0
        eeprom_budget_warning = False
        eeprom_budget_exhausted = False
        heating_mode_mismatch = False
        secondary_harvest_active = False
        reasons = []

    if snapshot.control_intent is not None:
        zone_intents = snapshot.control_intent.zone_intents
    else:
        zone_intents = {}

    zone_summary: dict[str, dict[str, Any]] = {}
    for zone_key in layer2_contracts.CANONICAL_ZONE_KEYS:
        zone_live = snapshot.zone_live_states.get(zone_key)
        zone_intent = zone_intents.get(zone_key)

        if zone_live is not None:
            t_air_c = _round_finite(zone_live.t_air_c, 2)
            sensor_stale = bool(zone_live.sensor_stale)
        else:
            t_air_c = None
            sensor_stale = False

        if zone_intent is not None:
            t_set_c = _round_finite(zone_intent.t_set_display_c, 1)
            valve_open = bool(zone_intent.valve_open)
            valve_intent = str(zone_intent.kind)
            hvac_action = str(zone_intent.hvac_action)
            reason_code = str(zone_intent.reason)
        else:
            t_set_c = None
            valve_open = bool(zone_live.valve_open) if zone_live is not None else False
            valve_intent = str(layer2_contracts.ValveIntentKind.OFF)
            hvac_action = "idle"
            reason_code = ""

        zone_summary[str(zone_key)] = {
            "t_air_c": t_air_c,
            "t_set_c": t_set_c,
            "valve_open": valve_open,
            "valve_intent": valve_intent,
            "hvac_action": hvac_action,
            "sensor_stale": sensor_stale,
            "reason_code": reason_code,
        }

    return {
        "fsm_details": {
            "fsm_state": fsm_state,
            "system_mode": str(snapshot.mode.effective_mode),
            "active_control": bool(snapshot.active_control),
            "eeprom_writes_24h": eeprom_writes_24h,
            "eeprom_daily_cap": int(coordinator.planner_options.eeprom_daily_cap),
            "eeprom_budget_warning": eeprom_budget_warning,
            "eeprom_budget_exhausted": eeprom_budget_exhausted,
            "heating_mode_mismatch": heating_mode_mismatch,
            "cooling_passthrough": bool(snapshot.mode.cooling_active),
            "secondary_harvest_active": secondary_harvest_active,
            "ac_override_active": bool(snapshot.mhi_override_active),
            "reasons": reasons,
        },
        "fsm_state": fsm_state,
        "eeprom_writes_24h": eeprom_writes_24h,
        "zone_summary": zone_summary,
        "forecast_quality": _forecast_quality(snapshot),
    }


def _dagplan_value(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> str:
    del coordinator
    return status_formatting.format_day_plan_state(snapshot.day_plan, snapshot.mode)


def _dagplan_attrs(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> dict[str, Any]:
    day_plan = snapshot.day_plan
    dhw_plan = snapshot.dhw_plan
    legionella_plan = snapshot.legionella_plan

    if snapshot.control_intent is not None:
        buffer_harvesting_allowed = bool(
            snapshot.control_intent.buffer_harvesting_allowed
        )
    else:
        buffer_harvesting_allowed = True

    if dhw_plan is not None:
        dhw_block = dhw_plan.block
        if dhw_block is not None:
            dhw_start_utc: int | None = dhw_block.start_utc
            dhw_end_utc: int | None = dhw_block.end_utc
        else:
            dhw_start_utc = None
            dhw_end_utc = None
        dhw_plan_attrs: dict[str, Any] = {
            "action": dhw_plan.action,
            "planned_start_utc": dhw_start_utc,
            "planned_end_utc": dhw_end_utc,
            "target_temp_c": _round_finite(dhw_plan.target_temp_c, 1),
            "estimated_cop": _round_finite(dhw_plan.estimated_cop, 2),
            "estimated_cost_eur": _round_finite(dhw_plan.estimated_cost_eur, 3),
            "max_interval_forced": bool(dhw_plan.max_interval_forced),
            "buffer_harvesting_allowed": buffer_harvesting_allowed,
            "reason": str(dhw_plan.reason),
        }
    else:
        dhw_plan_attrs = {}

    if legionella_plan is not None:
        legionella_block = legionella_plan.block
        if legionella_block is not None:
            legionella_start_utc: int | None = legionella_block.start_utc
            legionella_end_utc: int | None = legionella_block.end_utc
        else:
            legionella_start_utc = None
            legionella_end_utc = None
        legionella_plan_attrs: dict[str, Any] = {
            "action": legionella_plan.action,
            "planned_start_utc": legionella_start_utc,
            "planned_end_utc": legionella_end_utc,
            "cutoff_temp_c": _round_finite(legionella_plan.cutoff_temp_c, 1),
            "estimated_cost_eur": _round_finite(legionella_plan.estimated_cost_eur, 3),
            "last_60c_utc": legionella_plan.last_60c_utc,
            "due_deadline_utc": legionella_plan.due_deadline_utc,
            "reason": str(legionella_plan.reason),
        }
    else:
        legionella_plan_attrs = {}

    best_block_start_utc: int | None = None
    best_block_start_local: str | None = None
    objective_payload: Any = {}
    eff_heat_now_ct_kwh: float | None = None
    best_block_eff_heat_ct_kwh: float | None = None
    horizon_start_utc: int | None = None
    horizon_end_utc: int | None = None
    param_epoch: int | None = None
    total_est_eur: float | None = None

    if day_plan is not None:
        objective_payload = time_utils.to_jsonable(day_plan.objective)
        eff_heat_now_ct_kwh = _round_finite(day_plan.eff_heat_now_ct_kwh, 2)
        best_block_eff_heat_ct_kwh = _round_finite(
            day_plan.best_block_eff_heat_ct_kwh, 2
        )
        best_block_start_utc = day_plan.best_block_start_utc
        if best_block_start_utc is not None:
            local_start_dt = time_utils.utc_to_local_dt(
                best_block_start_utc, coordinator.tz_name
            )
            best_block_start_local = f"{local_start_dt:%H:%M}"
        if day_plan.slots:
            horizon_start_utc = int(day_plan.slots[0].ts_utc)
            horizon_end_utc = int(day_plan.slots[-1].ts_utc) + const.DT_PLAN_S
        param_epoch = int(day_plan.param_epoch)
        total_est_eur = _round_finite(day_plan.objective.energy_ct / 100.0, 2)

    return {
        "slots": _serialize_plan_slots(day_plan),
        "objective": objective_payload,
        "eff_heat_now_ct_kwh": eff_heat_now_ct_kwh,
        "best_block_eff_heat_ct_kwh": best_block_eff_heat_ct_kwh,
        "best_block_start_local": best_block_start_local,
        "best_block_start_utc": best_block_start_utc,
        "forecast_quality": _forecast_quality(snapshot),
        "dhw_plan": dhw_plan_attrs,
        "legionella_plan": legionella_plan_attrs,
        "horizon_start_utc": horizon_start_utc,
        "horizon_end_utc": horizon_end_utc,
        "param_epoch": param_epoch,
        "total_est_eur": total_est_eur,
    }


def _kpi_epex_value(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> float | None:
    del coordinator
    if snapshot.kpi is None:
        return None
    return snapshot.kpi.epex_weighted_ct_kwh


def _kpi_epex_attrs(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> dict[str, Any] | None:
    del coordinator
    kpi_snapshot = snapshot.kpi
    if kpi_snapshot is None:
        return None
    return {
        "daily_avg_ct_kwh": _round_finite(kpi_snapshot.epex_day_avg_ct_kwh, 2),
        "saving_pct": _round_finite(kpi_snapshot.epex_savings_pct, 1),
        "rolling_7d_weighted_ct_kwh": _round_finite(
            kpi_snapshot.epex_weighted_7d_ct_kwh, 2
        ),
        "delta_ct_kwh": _round_finite(kpi_snapshot.epex_delta_ct_kwh, 2),
        "rolling_7d_day_avg_ct_kwh": _round_finite(
            kpi_snapshot.epex_day_avg_7d_ct_kwh, 2
        ),
        "rolling_7d_saving_pct": _round_finite(kpi_snapshot.epex_savings_7d_pct, 1),
    }


def _kpi_starts_value(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> int:
    del coordinator
    if snapshot.kpi is None:
        return 0
    return int(snapshot.kpi.starts_today)


def _kpi_starts_attrs(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> dict[str, Any]:
    del coordinator
    if snapshot.kpi is None:
        return {"rolling_7d_avg_starts": None}
    return {"rolling_7d_avg_starts": _round_finite(snapshot.kpi.starts_7d_avg, 2)}


def _kpi_comfort_value(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> float | None:
    del coordinator
    if snapshot.kpi is None:
        return None
    return snapshot.kpi.comfort_active_pct


def _kpi_comfort_attrs(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> dict[str, Any] | None:
    del coordinator
    kpi_snapshot = snapshot.kpi
    if kpi_snapshot is None:
        return None
    per_zone_pct = {
        str(zone_key): _round_finite(comfort_pct, 1)
        for zone_key, comfort_pct in kpi_snapshot.comfort_per_zone_pct.items()
    }
    return {
        "wk_comfort_pct": _round_finite(kpi_snapshot.comfort_wk_pct, 1),
        "active_zones_comfort_pct": _round_finite(kpi_snapshot.comfort_active_pct, 1),
        "wk_comfort_7d_pct": _round_finite(kpi_snapshot.comfort_wk_7d_pct, 1),
        "active_zones_comfort_7d_pct": _round_finite(
            kpi_snapshot.comfort_active_7d_pct, 1
        ),
        "per_zone_pct": per_zone_pct,
        "measured_quarters": int(kpi_snapshot.comfort_measured_quarters),
    }


def _sww_status_value(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> str:
    dhw_plan = snapshot.dhw_plan
    legionella_plan = snapshot.legionella_plan

    is_legionella_fault = (
        snapshot.step_plan is not None and snapshot.step_plan.legionella_watchdog_fault
    ) or (legionella_plan is not None and legionella_plan.action == "fault_watchdog")
    if is_legionella_fault:
        return status_formatting.reason_to_nl(
            layer2_contracts.ReasonCode.LEGIONELLA_FAULT
        )

    is_dhw_heating = snapshot.dhw_active or (
        dhw_plan is not None and dhw_plan.action == "hold_active_wp"
    )
    if is_dhw_heating:
        if dhw_plan is not None:
            return f"Warmtapwater wordt opgewarmd ({dhw_plan.target_temp_c:.0f} °C)"
        return "Warmtapwater wordt opgewarmd"

    is_legionella_running = snapshot.legionella_active or (
        legionella_plan is not None and legionella_plan.action == "hold_active_sonoff"
    )
    if is_legionella_running:
        return "Legionellacyclus actief (extern element)"

    if dhw_plan is None:
        return "Wacht op SWW-planning"

    if dhw_plan.action == "schedule_wp":
        if dhw_plan.block is not None:
            local_start_dt = time_utils.utc_to_local_dt(
                dhw_plan.block.start_utc, coordinator.tz_name
            )
            return (
                f"Gepland om {local_start_dt:%H:%M} ({dhw_plan.target_temp_c:.0f} °C)"
            )
        return "Warmtapwater gepland"

    if legionella_plan is not None and legionella_plan.action == "schedule_sonoff":
        if legionella_plan.block is not None:
            local_leg_dt = time_utils.utc_to_local_dt(
                legionella_plan.block.start_utc, coordinator.tz_name
            )
            return f"Legionellacyclus gepland om {local_leg_dt:%H:%M}"
        return status_formatting.reason_to_nl(
            layer2_contracts.ReasonCode.LEGIONELLA_PLANNED
        )

    idle_status_labels = {
        "skip_already_hot": "Boiler op temperatuur",
        "skip_away": "Gepauzeerd (afwezig)",
        "skip_min_interval": "Recent opgewarmd — wacht op volgend venster",
    }
    return idle_status_labels.get(
        dhw_plan.action, status_formatting.reason_to_nl(dhw_plan.reason)
    )


def _sww_status_attrs(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> dict[str, Any]:
    dhw_plan = snapshot.dhw_plan
    telemetry = coordinator.last_telemetry
    last_completed_utc = coordinator.runtime_state.dhw.last_dhw_completed_utc

    if dhw_plan is not None:
        action: str | None = dhw_plan.action
        target_temp_c = _round_finite(dhw_plan.target_temp_c, 1)
    else:
        action = None
        target_temp_c = _round_finite(coordinator.planner_options.dhw_base_target_c, 1)

    if snapshot.control_intent is not None:
        buffer_harvesting_allowed = bool(
            snapshot.control_intent.buffer_harvesting_allowed
        )
    else:
        buffer_harvesting_allowed = True

    if telemetry is not None:
        raw_t_dhw_top_c: float | None = telemetry.dhw.t_top_c
        raw_t_dhw_bot_c: float | None = telemetry.dhw.t_bot_c
    elif dhw_plan is not None:
        raw_t_dhw_top_c = dhw_plan.estimated_start_temp_c
        raw_t_dhw_bot_c = None
    else:
        raw_t_dhw_top_c = None
        raw_t_dhw_bot_c = None

    if snapshot.heartbeat_utc is not None and last_completed_utc is not None:
        elapsed_hours = max(
            0.0, (int(snapshot.heartbeat_utc) - int(last_completed_utc)) / 3600.0
        )
        hours_since_last_run: float | None = round(elapsed_hours, 1)
    else:
        hours_since_last_run = None

    return {
        "action": action,
        "t_dhw_target_c": target_temp_c,
        "buffer_harvesting_allowed": buffer_harvesting_allowed,
        "t_dhw_top_c": _round_finite(raw_t_dhw_top_c, 1),
        "t_dhw_bot_c": _round_finite(raw_t_dhw_bot_c, 1),
        "hours_since_last_run": hours_since_last_run,
    }


def _sww_slot_value(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> datetime | None:
    del coordinator
    dhw_plan = snapshot.dhw_plan
    if dhw_plan is None or dhw_plan.block is None:
        return None
    return _epoch_to_utc_datetime(dhw_plan.block.start_utc)


def _sww_slot_attrs(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> dict[str, Any]:
    del coordinator
    dhw_plan = snapshot.dhw_plan
    if dhw_plan is not None and dhw_plan.block is not None:
        end_dt = _epoch_to_utc_datetime(dhw_plan.block.end_utc)
    else:
        end_dt = None

    est_epex_ct_kwh: float | None = None
    if (
        dhw_plan is not None
        and time_utils.is_finite_float(dhw_plan.estimated_energy_th_kwh)
        and time_utils.is_finite_float(dhw_plan.estimated_cop)
        and time_utils.is_finite_float(dhw_plan.estimated_cost_eur)
        and dhw_plan.estimated_energy_th_kwh > 0.0
        and dhw_plan.estimated_cop > 0.0
    ):
        estimated_el_kwh = dhw_plan.estimated_energy_th_kwh / dhw_plan.estimated_cop
        est_epex_ct_kwh = round(
            (dhw_plan.estimated_cost_eur / estimated_el_kwh) * 100.0, 2
        )

    if dhw_plan is not None:
        target_c = _round_finite(dhw_plan.target_temp_c, 1)
        reason_nl = status_formatting.reason_to_nl(dhw_plan.reason)
    else:
        target_c = None
        reason_nl = ""

    if end_dt is not None:
        end_utc_iso: str | None = end_dt.isoformat()
    else:
        end_utc_iso = None

    return {
        "end_utc": end_utc_iso,
        "est_epex_ct_kwh": est_epex_ct_kwh,
        "target_c": target_c,
        "reason_nl": reason_nl,
    }


def _legionella_last_60c_value(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> datetime | None:
    del coordinator
    return _epoch_to_utc_datetime(snapshot.last_legionella_60c_utc)


def _legionella_attrs(
    snapshot: CoordinatorSnapshot, coordinator: BetonBatterijCoordinator
) -> dict[str, Any]:
    del coordinator
    legionella_plan = snapshot.legionella_plan
    last_60c_utc = snapshot.last_legionella_60c_utc

    if snapshot.heartbeat_utc is not None:
        now_utc = snapshot.heartbeat_utc
    else:
        now_utc = int(ha.dt_util.utcnow().timestamp())

    if legionella_plan is not None and legionella_plan.block is not None:
        next_planned_utc: int | None = legionella_plan.block.start_utc
    else:
        next_planned_utc = None

    if last_60c_utc is not None:
        elapsed_days = max(0.0, (int(now_utc) - int(last_60c_utc)) / 86400.0)
        days_since_60c: float | None = round(elapsed_days, 2)
    else:
        days_since_60c = None

    if legionella_plan is not None:
        action: str | None = legionella_plan.action
    else:
        action = None

    return {
        "next_planned_utc": next_planned_utc,
        "days_since_60c": days_since_60c,
        "action": action,
    }


@dataclass(frozen=True, kw_only=True)
class BetonBatterijL2SensorDescription(ha.SensorEntityDescription):
    """Declarative specification for a Layer 2a Hub or DHW sensor."""

    object_id: str
    device_scope: Literal["hub", "dhw"] = "hub"
    value_fn: Callable[[CoordinatorSnapshot, BetonBatterijCoordinator], Any]
    attrs_fn: (
        Callable[[CoordinatorSnapshot, BetonBatterijCoordinator], dict[str, Any] | None]
        | None
    ) = None
    unrecorded_attributes: frozenset[str] = frozenset()
    deadband: float | None = None
    max_interval_s: float = 3600.0
    precision: int | None = None


L2_SENSOR_DESCRIPTIONS: tuple[BetonBatterijL2SensorDescription, ...] = (
    BetonBatterijL2SensorDescription(
        key="status",
        translation_key="status",
        object_id="betonbatterij_status",
        icon="mdi:home-thermometer-outline",
        value_fn=_status_value,
        attrs_fn=_status_attrs,
        unrecorded_attributes=frozenset(
            {
                "fsm_details",
                "fsm_state",
                "eeprom_writes_24h",
                "zone_summary",
                "forecast_quality",
            }
        ),
    ),
    BetonBatterijL2SensorDescription(
        key="dagplan",
        translation_key="dagplan",
        object_id="betonbatterij_dagplan",
        icon="mdi:calendar-clock",
        value_fn=_dagplan_value,
        attrs_fn=_dagplan_attrs,
        unrecorded_attributes=frozenset(
            {
                "slots",
                "objective",
                "eff_heat_now_ct_kwh",
                "best_block_eff_heat_ct_kwh",
                "best_block_start_local",
                "best_block_start_utc",
                "forecast_quality",
                "dhw_plan",
                "legionella_plan",
                "horizon_start_utc",
                "horizon_end_utc",
                "param_epoch",
                "total_est_eur",
            }
        ),
    ),
    BetonBatterijL2SensorDescription(
        key="kpi_epex_gewogen",
        translation_key="kpi_epex_gewogen",
        object_id="betonbatterij_kpi_epex_gewogen",
        native_unit_of_measurement="ct/kWh",
        state_class=ha.SensorStateClass.MEASUREMENT,
        suggested_display_precision=1,
        icon="mdi:currency-eur",
        deadband=0.2,
        max_interval_s=7200.0,
        precision=1,
        value_fn=_kpi_epex_value,
        attrs_fn=_kpi_epex_attrs,
        unrecorded_attributes=frozenset(
            {
                "rolling_7d_weighted_ct_kwh",
                "rolling_7d_day_avg_ct_kwh",
                "rolling_7d_saving_pct",
                "delta_ct_kwh",
            }
        ),
    ),
    BetonBatterijL2SensorDescription(
        key="kpi_starts_vandaag",
        translation_key="kpi_starts_vandaag",
        object_id="betonbatterij_kpi_starts_vandaag",
        native_unit_of_measurement="starts",
        state_class=ha.SensorStateClass.MEASUREMENT,
        suggested_display_precision=0,
        icon="mdi:counter",
        value_fn=_kpi_starts_value,
        attrs_fn=_kpi_starts_attrs,
        unrecorded_attributes=frozenset({"rolling_7d_avg_starts"}),
    ),
    BetonBatterijL2SensorDescription(
        key="kpi_comfort_pct",
        translation_key="kpi_comfort_pct",
        object_id="betonbatterij_kpi_comfort_pct",
        native_unit_of_measurement=ha.PERCENTAGE,
        state_class=ha.SensorStateClass.MEASUREMENT,
        suggested_display_precision=1,
        icon="mdi:emoticon-happy-outline",
        deadband=1.0,
        max_interval_s=7200.0,
        precision=1,
        value_fn=_kpi_comfort_value,
        attrs_fn=_kpi_comfort_attrs,
        unrecorded_attributes=frozenset(
            {
                "wk_comfort_pct",
                "active_zones_comfort_pct",
                "wk_comfort_7d_pct",
                "active_zones_comfort_7d_pct",
                "per_zone_pct",
                "measured_quarters",
            }
        ),
    ),
    BetonBatterijL2SensorDescription(
        key="sww_status",
        translation_key="sww_status",
        object_id="betonbatterij_sww_status",
        device_scope="dhw",
        icon="mdi:water-boiler",
        value_fn=_sww_status_value,
        attrs_fn=_sww_status_attrs,
        unrecorded_attributes=frozenset(
            {
                "action",
                "t_dhw_target_c",
                "buffer_harvesting_allowed",
                "t_dhw_top_c",
                "t_dhw_bot_c",
                "hours_since_last_run",
            }
        ),
    ),
    BetonBatterijL2SensorDescription(
        key="sww_gepland_slot",
        translation_key="sww_gepland_slot",
        object_id="betonbatterij_sww_gepland_slot",
        device_scope="dhw",
        device_class=ha.SensorDeviceClass.TIMESTAMP,
        icon="mdi:clock-outline",
        value_fn=_sww_slot_value,
        attrs_fn=_sww_slot_attrs,
        unrecorded_attributes=frozenset(
            {"end_utc", "est_epex_ct_kwh", "target_c", "reason_nl"}
        ),
    ),
    BetonBatterijL2SensorDescription(
        key="legionella_laatste_60c",
        translation_key="legionella_laatste_60c",
        object_id="betonbatterij_legionella_laatste_60c",
        device_scope="dhw",
        device_class=ha.SensorDeviceClass.TIMESTAMP,
        icon="mdi:shield-check-outline",
        value_fn=_legionella_last_60c_value,
        attrs_fn=_legionella_attrs,
        unrecorded_attributes=frozenset(
            {"next_planned_utc", "days_since_60c", "action"}
        ),
    ),
)

_ALL_L2_UNRECORDED: frozenset[str] = frozenset().union(
    *(description.unrecorded_attributes for description in L2_SENSOR_DESCRIPTIONS)
)


class BetonBatterijL2Sensor(
    ha.CoordinatorEntity["BetonBatterijCoordinator"], ha.SensorEntity
):
    """Declarative Layer 2a sensor backed strictly by `CoordinatorSnapshot`."""

    _attr_has_entity_name = True
    _unrecorded_attributes = _ALL_L2_UNRECORDED
    entity_description: BetonBatterijL2SensorDescription

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        description: BetonBatterijL2SensorDescription,
    ) -> None:
        """Initialize the declarative Layer 2a Hub or DHW sensor."""
        super().__init__(coordinator)
        self.entity_description = description
        self.entity_id = f"sensor.{description.object_id}"
        self._attr_unique_id = f"{entry_id}_{description.key}"
        self._attr_translation_key = description.translation_key or description.key
        if description.device_scope == "dhw":
            self._attr_device_info = device_info_builder.build_dhw_device_info(
                entry_id,
                via_device_id=device_info_builder.resolve_coordinator_hub_device_id(
                    coordinator, entry_id
                ),
            )
        else:
            self._attr_device_info = device_info_builder.build_hub_device_info(entry_id)
        self._unrecorded_attributes = description.unrecorded_attributes
        self._has_published = False
        self._last_mono = 0.0
        self._last_sig: Any = None
        self._last_raw: float | None = None

    async def async_added_to_hass(self) -> None:
        """Seed initial state immediately upon entity registration."""
        await super().async_added_to_hass()
        self._refresh_state(force=True)

    @ha.callback
    def _handle_coordinator_update(self) -> None:
        self._refresh_state(force=False)

    def _refresh_state(self, *, force: bool) -> None:
        snapshot = _get_coordinator_snapshot(self.coordinator)
        if snapshot is None:
            return
        description = self.entity_description
        raw_value = description.value_fn(snapshot, self.coordinator)
        if description.attrs_fn is not None:
            attributes = description.attrs_fn(snapshot, self.coordinator)
        else:
            attributes = None

        if description.deadband is not None:
            if raw_value is not None and time_utils.is_finite_float(raw_value):
                candidate_value: float | None = float(raw_value)
            else:
                candidate_value = None
            now_mono = time.monotonic()
            null_state_changed = (candidate_value is None) != (self._last_raw is None)
            should_write = force or not self._has_published or null_state_changed
            if not should_write:
                if candidate_value is None:
                    should_write = attributes != self._last_sig
                elif self._last_raw is not None:
                    exceeded_deadband = abs(candidate_value - self._last_raw) >= (
                        description.deadband - 1e-9
                    )
                    heartbeat_due = (now_mono - self._last_mono) >= (
                        description.max_interval_s - 1e-6
                    )
                    should_write = exceeded_deadband or heartbeat_due
            if not should_write:
                return

            self._has_published = True
            self._last_raw = candidate_value
            self._last_mono = now_mono
            self._last_sig = attributes
            precision = 1 if description.precision is None else description.precision
            if candidate_value is None:
                self._attr_native_value = None
            else:
                self._attr_native_value = _round_to_precision(
                    candidate_value, precision
                )
        else:
            state_signature = (raw_value, attributes)
            if not force and self._has_published and state_signature == self._last_sig:
                return
            self._has_published = True
            self._last_sig = state_signature
            self._attr_native_value = raw_value

        if attributes is not None:
            self._attr_extra_state_attributes = attributes
        self.async_write_ha_state()


# ---------------------------------------------------------------------------
# Specialized Layer 2a Throttled Hub Sensors (3 entities)
# ---------------------------------------------------------------------------


class BetonBatterijLadingSensor(SmartThrottledSensor):
    """BetonBatterij thermal charge readout (`%`, `1.0%` deadband)."""

    _attr_native_unit_of_measurement = ha.PERCENTAGE
    _attr_state_class = ha.SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:battery-charging-medium"
    _unrecorded_attributes = frozenset(
        {
            "usable_kwh",
            "coast_hours",
            "t_floor_c",
            "t_surface_c",
            "t_floor_empty_eff_c",
            "t_floor_max_eff_c",
            "t_floor_max_pvc_c",
        }
    )

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the throttled thermal battery SoC sensor."""
        super().__init__(
            coordinator,
            entry_id,
            "betonbatterij_lading",
            "lading",
            deadband=1.0,
            max_interval_s=3600.0,
            precision=0,
            unique_id=f"{entry_id}_lading",
            device_info=device_info_builder.build_hub_device_info(entry_id),
            unavailable_on_none=False,
        )

    def _read_raw_value(self) -> float | None:
        snapshot = _get_coordinator_snapshot(self.coordinator)
        if snapshot is None or snapshot.battery_charge is None:
            return None
        battery = snapshot.battery_charge
        if not time_utils.is_finite_float(battery.soc_pct):
            return None
        return max(0.0, min(100.0, float(battery.soc_pct)))

    def _build_attributes(self) -> dict[str, Any] | None:
        snapshot = _get_coordinator_snapshot(self.coordinator)
        if snapshot is None or snapshot.battery_charge is None:
            return None
        battery = snapshot.battery_charge
        return {
            "usable_kwh": _round_finite(battery.usable_kwh, 2),
            "coast_hours": _round_finite(battery.coast_hours, 2),
            "t_floor_c": _round_finite(battery.t_floor_now_c, 2),
            "t_surface_c": _round_finite(snapshot.wk.t_surface_est_c, 2),
            "t_floor_empty_eff_c": _round_finite(battery.t_floor_empty_eff_c, 2),
            "t_floor_max_eff_c": _round_finite(battery.t_floor_max_eff_c, 2),
            "t_floor_max_pvc_c": _round_finite(battery.t_floor_max_pvc_c, 2),
        }


class BetonBatterijAutonomieSensor(SmartThrottledSensor):
    """BetonBatterij thermal coasting autonomy sensor (`h`, `0.25 h` deadband)."""

    _attr_native_unit_of_measurement = ha.UnitOfTime.HOURS
    _attr_device_class = ha.SensorDeviceClass.DURATION
    _attr_state_class = ha.SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:timer-sand"
    _unrecorded_attributes = frozenset({"coast_horizon_capped", "peak_coast_t_air_c"})

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the throttled coasting autonomy sensor."""
        super().__init__(
            coordinator,
            entry_id,
            "betonbatterij_autonomie",
            "autonomie",
            deadband=0.25,
            max_interval_s=3600.0,
            precision=1,
            unique_id=f"{entry_id}_autonomie",
            device_info=device_info_builder.build_hub_device_info(entry_id),
            unavailable_on_none=False,
        )

    def _read_raw_value(self) -> float | None:
        snapshot = _get_coordinator_snapshot(self.coordinator)
        if snapshot is None or snapshot.battery_charge is None:
            return None
        battery = snapshot.battery_charge
        if not time_utils.is_finite_float(battery.coast_hours):
            return None
        return max(0.0, float(battery.coast_hours))

    def _build_attributes(self) -> dict[str, Any] | None:
        snapshot = _get_coordinator_snapshot(self.coordinator)
        if snapshot is None or snapshot.battery_charge is None:
            return None
        battery = snapshot.battery_charge
        return {
            "coast_horizon_capped": bool(battery.coast_horizon_capped),
            "peak_coast_t_air_c": _round_finite(battery.peak_coast_t_air_c, 2),
        }


class BetonBatterijHeartbeatSensor(
    ha.CoordinatorEntity["BetonBatterijCoordinator"], ha.SensorEntity
):
    """Diagnostic UTC heartbeat sensor (`300 s` throttle = `288` rows/day)."""

    _attr_has_entity_name = True
    _attr_translation_key = "heartbeat"
    _attr_device_class = ha.SensorDeviceClass.TIMESTAMP
    _attr_entity_category = ha.EntityCategory.DIAGNOSTIC
    _attr_icon = "mdi:heart-pulse"

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        *,
        throttle_s: float = HEARTBEAT_THROTTLE_S,
    ) -> None:
        """Initialize the 5-minute throttled heartbeat timestamp sensor."""
        super().__init__(coordinator)
        self.entity_id = "sensor.betonbatterij_heartbeat"
        self._attr_unique_id = f"{entry_id}_heartbeat"
        self._attr_device_info = device_info_builder.build_hub_device_info(entry_id)
        self.throttle_s = max(1.0, float(throttle_s))
        self.write_count = 0
        self._last_published_utc: int | None = None
        self._last_write_mono: float | None = None

    def evaluate_heartbeat(self, ts_utc: int | None, t_mono: float) -> bool:
        """Decide whether a new UTC heartbeat timestamp should be published."""
        if ts_utc is None or isinstance(ts_utc, bool):
            return False
        heartbeat_utc = int(ts_utc)
        if self._last_published_utc is None or self._last_write_mono is None:
            should_write = True
        else:
            elapsed_utc_s = heartbeat_utc - self._last_published_utc
            elapsed_mono_s = float(t_mono) - self._last_write_mono
            mono_interval_met = elapsed_mono_s >= (self.throttle_s - 1e-6)
            should_write = (
                elapsed_utc_s >= int(self.throttle_s)
                or (elapsed_utc_s < 0 and mono_interval_met)
                or (heartbeat_utc != self._last_published_utc and mono_interval_met)
            )
        if not should_write:
            return False

        self._last_published_utc = heartbeat_utc
        self._last_write_mono = float(t_mono)
        self.write_count += 1
        self._attr_native_value = _epoch_to_utc_datetime(heartbeat_utc)
        return True

    async def async_added_to_hass(self) -> None:
        """Publish initial heartbeat if already available."""
        await super().async_added_to_hass()
        self._handle_coordinator_update()

    @ha.callback
    def _handle_coordinator_update(self) -> None:
        snapshot = _get_coordinator_snapshot(self.coordinator)
        heartbeat_utc = snapshot.heartbeat_utc if snapshot is not None else None
        if self.evaluate_heartbeat(heartbeat_utc, time.monotonic()):
            self.async_write_ha_state()


# ---------------------------------------------------------------------------
# Layer 1 ZoneMetricSpec Table & Platform Registration
# ---------------------------------------------------------------------------


def _floor_temp_attrs(
    zone_snapshot: contracts.ZoneSnapshot,
    coordinator: BetonBatterijCoordinator,
) -> dict[str, Any]:
    del coordinator
    return {
        "t_surface_c": _round_finite(zone_snapshot.t_surface_est_c, 2),
        "t_floor_std_c": _round_finite(zone_snapshot.t_floor_std_c, 3),
        "stored_slab_energy_wh": _round_finite(zone_snapshot.stored_slab_energy_wh, 0),
        "sensor_stale": zone_snapshot.sensor_stale,
    }


def _unplanned_heat_load_attrs(
    zone_snapshot: contracts.ZoneSnapshot,
    coordinator: BetonBatterijCoordinator,
) -> dict[str, Any]:
    del coordinator
    return {"open_window_active": zone_snapshot.open_window_active}


def _hindcast_6h_attrs(
    zone_snapshot: contracts.ZoneSnapshot,
    coordinator: BetonBatterijCoordinator,
) -> dict[str, Any]:
    del coordinator
    if zone_snapshot.t_hindcast_6h_c is not None:
        warmup_remaining_min = 0
    else:
        warmup_remaining_min = int(getattr(zone_snapshot, "warmup_remaining_min", 0))
    return {"warmup_remaining_min": warmup_remaining_min}


def _zone_metric_specs(
    zone: contracts.ZoneId, prefix: str, power_deadband: float
) -> tuple[ZoneMetricSpec, ...]:
    temp_unit = ha.UnitOfTemperature.CELSIUS
    power_unit = ha.UnitOfPower.WATT
    temp_device_class = ha.SensorDeviceClass.TEMPERATURE
    power_device_class = ha.SensorDeviceClass.POWER
    return (
        ZoneMetricSpec(
            zone=zone,
            object_id=f"{prefix}_geschatte_vloertemperatuur",
            unit=temp_unit,
            device_class=temp_device_class,
            deadband=0.05,
            max_interval_s=3600.0,
            precision=1,
            extractor=lambda zone_snapshot: zone_snapshot.state.t_floor_c,
            attr_builder=_floor_temp_attrs,
        ),
        ZoneMetricSpec(
            zone=zone,
            object_id=f"{prefix}_geschatte_pvc_oppervlaktetemperatuur",
            unit=temp_unit,
            device_class=temp_device_class,
            deadband=0.05,
            max_interval_s=3600.0,
            precision=1,
            extractor=lambda zone_snapshot: zone_snapshot.t_surface_est_c,
        ),
        ZoneMetricSpec(
            zone=zone,
            object_id=f"{prefix}_ongeplande_warmtelast",
            unit=power_unit,
            device_class=power_device_class,
            deadband=25.0,
            max_interval_s=3600.0,
            precision=0,
            extractor=lambda zone_snapshot: zone_snapshot.state.d_est_w,
            zero_clamp_threshold=15.0,
            zero_transition_immediate=True,
            attr_builder=_unplanned_heat_load_attrs,
        ),
        ZoneMetricSpec(
            zone=zone,
            object_id=f"{prefix}_vloer_afgiftevermogen",
            unit=power_unit,
            device_class=power_device_class,
            deadband=power_deadband,
            max_interval_s=900.0,
            idle_zero_max_interval_s=21600.0,
            precision=0,
            extractor=lambda zone_snapshot: zone_snapshot.q_fh_now_w,
            zero_transition_immediate=True,
        ),
        ZoneMetricSpec(
            zone=zone,
            object_id=f"{prefix}_hindcast_6u",
            unit=temp_unit,
            device_class=temp_device_class,
            deadband=0.05,
            max_interval_s=1800.0,
            precision=1,
            extractor=lambda zone_snapshot: zone_snapshot.t_hindcast_6h_c,
            attr_builder=_hindcast_6h_attrs,
        ),
    )


ZONE_METRIC_SPECS: tuple[ZoneMetricSpec, ...] = (
    *_zone_metric_specs("wk", "woonkamer", 50.0),
    *_zone_metric_specs("kt", "kantoor", 35.0),
)


async def async_setup_entry(
    hass: ha.HomeAssistant,
    entry: BetonBatterijConfigEntry,
    async_add_entities: ha.AddConfigEntryEntitiesCallback,
) -> None:
    """Register all 13 Layer 1 + 11 Layer 2a BetonBatterij sensor entities."""
    del hass
    coordinator = entry.runtime_data
    entry_id = entry.entry_id
    async_add_entities(
        [
            *(
                ZoneMetricThrottledSensor.from_spec(coordinator, entry_id, spec)
                for spec in ZONE_METRIC_SPECS
            ),
            BetonBatterijZoneFitSensor(
                coordinator,
                entry_id,
                "wk",
                "betonbatterij_fit_woonkamer",
                "fit_woonkamer",
            ),
            BetonBatterijZoneFitSensor(
                coordinator,
                entry_id,
                "kt",
                "betonbatterij_fit_kantoor",
                "fit_kantoor",
            ),
            BetonBatterijCopFitSensor(coordinator, entry_id),
            *(
                BetonBatterijL2Sensor(coordinator, entry_id, description)
                for description in L2_SENSOR_DESCRIPTIONS
            ),
            BetonBatterijLadingSensor(coordinator, entry_id),
            BetonBatterijAutonomieSensor(coordinator, entry_id),
            BetonBatterijHeartbeatSensor(coordinator, entry_id),
        ]
    )
