"""Sensor entities for BetonBatterij (twin telemetry & control status).

Preserves all 13 twin telemetry `unique_id`s and `entity_id`s on per-room Zone
sub-devices (`wk` -> Woonkamer, `kantoor` -> Kantoor) and the central Hub, plus
all 11 control Hub and Warmtapwater sensors. Pure UI presenters and plan-slot
serialization live in `ha_bridge/status_formatting.py`, and all four throttled
sensor paths share a single `DeadbandThrottle` helper.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.const import (
    PERCENTAGE,
    EntityCategory,
    UnitOfPower,
    UnitOfTemperature,
    UnitOfTime,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import BetonBatterijConfigEntry, const
from .domain import contracts, primitives
from .domain.twin import priors
from .entity import BetonBatterijEntity, epoch_to_utc_datetime
from .ha_bridge import row_utils, status_formatting
from .ha_bridge.snapshot import CoordinatorSnapshot
from .ha_bridge.status_formatting import round_finite

if TYPE_CHECKING:
    from .ha_bridge.coordinator import BetonBatterijCoordinator

PARALLEL_UPDATES = 0
HEARTBEAT_THROTTLE_S: float = 300.0


def _round_to_precision(value: float, precision: int) -> int | float:
    """Round a finite float to `precision` decimals (or `int` when `<= 0`)."""
    return round(value) if precision <= 0 else round(value, precision)


class DeadbandThrottle:
    """Shared numeric deadband, zero-clamp, and heartbeat Recorder throttle."""

    __slots__ = (
        "deadband",
        "has_published",
        "idle_zero_max_interval_s",
        "last_mono",
        "last_raw",
        "max_interval_s",
        "zero_clamp_threshold",
        "zero_transition_immediate",
    )

    def __init__(
        self,
        *,
        deadband: float,
        max_interval_s: float,
        idle_zero_max_interval_s: float | None = None,
        zero_clamp_threshold: float = 0.0,
        zero_transition_immediate: bool = False,
    ) -> None:
        """Configure deadband, optional idle-zero heartbeat, and zero clamping."""
        self.deadband = float(deadband)
        self.max_interval_s = float(max_interval_s)
        self.idle_zero_max_interval_s = idle_zero_max_interval_s
        self.zero_clamp_threshold = float(zero_clamp_threshold)
        self.zero_transition_immediate = bool(zero_transition_immediate)
        self.has_published = False
        self.last_raw: float | None = None
        self.last_mono = 0.0

    def preprocess(self, raw_value: float | None) -> float | None:
        """Normalize non-finite values to `None` and apply zero-clamping."""
        if raw_value is None or not primitives.is_finite_float(raw_value):
            return None
        numeric_value = float(raw_value)
        if (
            self.zero_clamp_threshold > 0.0
            and abs(numeric_value) < self.zero_clamp_threshold
        ):
            return 0.0
        return numeric_value

    def evaluate(
        self, raw_value: float | None, t_mono: float, *, force: bool = False
    ) -> tuple[bool, float | None]:
        """Evaluate deadband/heartbeat gate; returns `(should_write, normalized)`."""
        candidate = self.preprocess(raw_value)
        null_changed = (candidate is None) != (self.last_raw is None)
        should_write = force or not self.has_published or null_changed

        if not should_write and candidate is not None and self.last_raw is not None:
            previous = self.last_raw
            active_max = (
                self.idle_zero_max_interval_s
                if (
                    self.idle_zero_max_interval_s is not None
                    and candidate == 0.0
                    and previous == 0.0
                )
                else self.max_interval_s
            )
            zero_crossed = self.zero_transition_immediate and (
                (candidate == 0.0) != (previous == 0.0)
            )
            exceeded_deadband = abs(candidate - previous) >= (self.deadband - 1e-9)
            heartbeat_due = (t_mono - self.last_mono) >= (active_max - 1e-6)
            should_write = zero_crossed or exceeded_deadband or heartbeat_due

        if not should_write:
            return False, candidate

        self.has_published = True
        self.last_raw = candidate
        self.last_mono = t_mono
        return True, candidate


# ---------------------------------------------------------------------------
# Twin Base & Zone/Fit Sensors (13 entities — frozen unique_ids & entity_ids)
# ---------------------------------------------------------------------------


class SmartThrottledSensor(BetonBatterijEntity, SensorEntity):
    """Base sensor with deadband and heartbeat Recorder throttling."""

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        object_id: str,
        translation_key: str,
        *,
        throttle: DeadbandThrottle,
        precision: int = 1,
        unique_id: str | None = None,
        device_scope: Literal["hub", "dhw", "zone"] = "hub",
        zone_key: str | None = None,
        unavailable_on_none: bool = True,
    ) -> None:
        """Initialize the smart-throttled sensor."""
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"sensor.{object_id}",
            unique_id=(
                unique_id if unique_id is not None else f"{const.DOMAIN}_{object_id}"
            ),
            translation_key=translation_key,
            device_scope=device_scope,
            zone_key=zone_key,
        )
        self._attr_suggested_display_precision = precision
        self.throttle = throttle
        self.precision = precision
        self._unavailable_on_none = unavailable_on_none
        self._is_value_available = True

    @property
    def available(self) -> bool:
        """Whether the coordinator and underlying signal are available."""
        return bool(super().available) and self._is_value_available

    def evaluate_update(self, raw_value: float | None, t_mono: float) -> bool:
        """Apply deadband and heartbeat gate; update state if triggered."""
        should_write, candidate = self.throttle.evaluate(raw_value, t_mono)
        if not should_write:
            return False
        if candidate is None:
            self._is_value_available = not self._unavailable_on_none
            self._attr_native_value = None
        else:
            self._is_value_available = True
            self._attr_native_value = _round_to_precision(candidate, self.precision)
        return True

    def _read_raw_value(self) -> float | None:
        return None

    def _build_attributes(self) -> dict[str, Any] | None:
        return None

    async def async_added_to_hass(self) -> None:
        """Seed initial state immediately upon entity registration."""
        await super().async_added_to_hass()
        self._sync_from_coordinator(write_state=False)

    @callback
    def _handle_coordinator_update(self) -> None:
        self._sync_from_coordinator(write_state=True)

    def _sync_from_coordinator(self, *, write_state: bool) -> None:
        if not self.evaluate_update(self._read_raw_value(), time.monotonic()):
            return
        attributes = self._build_attributes()
        if attributes is not None:
            self._attr_extra_state_attributes = attributes
        if write_state:
            self.async_write_ha_state()


@dataclass(frozen=True, kw_only=True)
class BetonBatterijZoneSensorDescription(SensorEntityDescription):
    """Declarative `SensorEntityDescription` for a throttled twin zone sensor."""

    zone: contracts.ZoneId
    deadband: float
    max_interval_s: float
    precision: int
    value_fn: Callable[[contracts.ZoneSnapshot], float | None]
    state_class: SensorStateClass | str | None = SensorStateClass.MEASUREMENT
    idle_zero_max_interval_s: float | None = None
    zero_clamp_threshold: float = 0.0
    zero_transition_immediate: bool = False
    unavailable_on_none: bool = True
    attrs_fn: Callable[[contracts.ZoneSnapshot], dict[str, Any]] | None = None


class ZoneMetricThrottledSensor(SmartThrottledSensor):
    """Zone-bound twin telemetry sensor (`wk` or `kantoor`) on Zone sub-device."""

    entity_description: BetonBatterijZoneSensorDescription
    _unrecorded_attributes = frozenset(
        {
            "t_floor_std_c",
            "stored_slab_energy_wh",
            "sensor_stale",
            "warmup_remaining_min",
        }
    )

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        description: BetonBatterijZoneSensorDescription,
    ) -> None:
        """Initialize the twin zone telemetry sensor with frozen `unique_id`."""
        self.entity_description = description
        super().__init__(
            coordinator,
            entry_id,
            description.key,
            description.translation_key or description.key,
            throttle=DeadbandThrottle(
                deadband=description.deadband,
                max_interval_s=description.max_interval_s,
                idle_zero_max_interval_s=description.idle_zero_max_interval_s,
                zero_clamp_threshold=description.zero_clamp_threshold,
                zero_transition_immediate=description.zero_transition_immediate,
            ),
            precision=description.precision,
            unique_id=f"{const.DOMAIN}_{description.key}",
            device_scope="zone",
            zone_key=description.zone,
            unavailable_on_none=description.unavailable_on_none,
        )

    def _get_snapshot(self) -> contracts.ZoneSnapshot | None:
        coordinator_snapshot = self.snapshot
        if coordinator_snapshot is not None:
            return (
                coordinator_snapshot.wk
                if self.entity_description.zone == "wk"
                else coordinator_snapshot.kt
            )
        return self.coordinator.engine.get_zone_snapshot(self.entity_description.zone)

    def _read_raw_value(self) -> float | None:
        zone_snapshot = self._get_snapshot()
        return (
            self.entity_description.value_fn(zone_snapshot)
            if zone_snapshot is not None
            else None
        )

    def _build_attributes(self) -> dict[str, Any] | None:
        if self.entity_description.attrs_fn is None:
            return None
        zone_snapshot = self._get_snapshot()
        return (
            self.entity_description.attrs_fn(zone_snapshot)
            if zone_snapshot is not None
            else None
        )


class BetonBatterijZoneFitSensor(BetonBatterijEntity, SensorEntity):
    """Diagnostic 14-day 6h-hindcast RMSE sensor (`4x/day` + on button)."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
    _attr_state_class = SensorStateClass.MEASUREMENT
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
        self._zone = zone
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"sensor.{object_id}",
            unique_id=f"{const.DOMAIN}_{object_id}",
            translation_key=translation_key,
            device_scope="zone",
            zone_key=zone,
        )
        self._last_fit_gen: int | None = None

    async def async_added_to_hass(self) -> None:
        """Populate initial diagnostic readout on startup."""
        await super().async_added_to_hass()
        self._refresh_from_engine(force=True, write_state=False)

    @callback
    def _handle_coordinator_update(self) -> None:
        self._refresh_from_engine(force=False, write_state=True)

    def _refresh_from_engine(self, *, force: bool, write_state: bool = True) -> None:
        coordinator_snapshot = self.snapshot
        fit_generation = (
            coordinator_snapshot.fit_sensor_generation
            if coordinator_snapshot is not None
            else self.coordinator.fit_sensor_generation
        )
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
        attributes: dict[str, Any] = {
            section_key: dict(fit_summary.get(section_key) or {})
            for section_key in self._DICT_KEYS
        }
        attributes["fisher_1sigma_std"] = dict(
            fit_summary.get("fisher_1sigma_std") or {}
        )
        attributes["collinearity_warnings"] = list(
            fit_summary.get("collinearity_warnings") or []
        )
        attributes["bound_warnings"] = list(fit_summary.get("bound_warnings") or [])
        attributes["ringbuffer_rows"] = (
            coordinator_snapshot.ringbuffer_rows
            if coordinator_snapshot is not None
            else self.coordinator.telemetry_store.row_count
        )

        self._attr_extra_state_attributes = primitives.to_jsonable(attributes)
        self._attr_native_value = round_finite(fit_summary.get("rmse_6h_c"), 2)
        if write_state:
            self.async_write_ha_state()


class BetonBatterijCopFitSensor(BetonBatterijEntity, SensorEntity):
    """Diagnostic Panasonic 9 kW T-CAP COP curve sensor on the Hub device."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_native_unit_of_measurement = "COP"
    _attr_state_class = SensorStateClass.MEASUREMENT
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
        object_id = "betonbatterij_fit_warmtepomp_cop"
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"sensor.{object_id}",
            unique_id=f"{const.DOMAIN}_{object_id}",
            translation_key="fit_warmtepomp_cop",
        )
        self._last_fit_gen: int | None = None
        self._cached_cop_params: dict[str, Any] = {}
        self._cached_cop_diag: dict[str, Any] = {}
        self._cached_buf_offsets: dict[str, Any] = {}
        self._throttle = DeadbandThrottle(deadband=0.05, max_interval_s=3600.0)

    async def async_added_to_hass(self) -> None:
        """Populate initial COP readout on startup."""
        await super().async_added_to_hass()
        self._refresh_from_engine(force=True, write_state=False)

    @callback
    def _handle_coordinator_update(self) -> None:
        self._refresh_from_engine(force=False, write_state=True)

    def _compute_live_expected_cop(self) -> float:
        """Delegate live space-heating COP prediction strictly to `domain/`."""
        return self.coordinator.engine.predict_live_expected_cop(
            self.coordinator.last_raw_row
        )

    def _refresh_from_engine(self, *, force: bool, write_state: bool = True) -> None:
        coordinator_snapshot = self.snapshot
        fit_generation = (
            coordinator_snapshot.fit_sensor_generation
            if coordinator_snapshot is not None
            else self.coordinator.fit_sensor_generation
        )

        gen_changed = self._last_fit_gen is None or fit_generation != self._last_fit_gen
        if force or gen_changed:
            engine = self.coordinator.engine
            self._cached_cop_params = row_utils.to_plain_dict(engine.cop_params)
            self._cached_cop_diag = row_utils.to_plain_dict(engine.cop_diagnostics)
            self._cached_buf_offsets = row_utils.to_plain_dict(engine.buffer_offsets)
            self._last_fit_gen = fit_generation

        live_cop = round(self._compute_live_expected_cop(), 2)
        should_write, _ = self._throttle.evaluate(
            live_cop, time.monotonic(), force=force or gen_changed
        )
        if not should_write:
            return

        cached_params = self._cached_cop_params
        default_params = priors.DAY1_COP_PARAMS
        self._attr_native_value = live_cop
        self._attr_extra_state_attributes = primitives.to_jsonable(
            {
                "eta_carnot_cv": round_finite(
                    cached_params.get("eta_carnot_cv", default_params.eta_carnot_cv), 4
                ),
                "beta_defrost": round_finite(
                    cached_params.get("beta_defrost", default_params.beta_defrost), 4
                ),
                "eta_carnot_dhw": round_finite(
                    cached_params.get("eta_carnot_dhw", default_params.eta_carnot_dhw),
                    4,
                ),
                "delta_p_wp_bias_w": round_finite(
                    cached_params.get(
                        "delta_p_wp_bias_w", default_params.delta_p_wp_bias_w
                    ),
                    1,
                ),
                "live_expected_cop": round_finite(live_cop, 2),
                "cop_diagnostics": self._cached_cop_diag,
                "buffer_offsets": self._cached_buf_offsets,
            }
        )
        if write_state:
            self.async_write_ha_state()


# ---------------------------------------------------------------------------
# Control Declarative Descriptions (`(CoordinatorSnapshot)`-only presenters)
# ---------------------------------------------------------------------------


def _sww_slot_value(snapshot: CoordinatorSnapshot) -> datetime | None:
    dhw_plan = snapshot.dhw_plan
    if dhw_plan is None or dhw_plan.block is None:
        return None
    return epoch_to_utc_datetime(dhw_plan.block.start_utc)


@dataclass(frozen=True, kw_only=True)
class BetonBatterijL2SensorDescription(SensorEntityDescription):
    """Declarative specification for a control Hub or DHW sensor."""

    object_id: str
    value_fn: Callable[[CoordinatorSnapshot], Any]
    device_scope: Literal["hub", "dhw"] = "hub"
    attrs_fn: Callable[[CoordinatorSnapshot], dict[str, Any] | None] | None = None
    deadband: float | None = None
    max_interval_s: float = 3600.0
    precision: int | None = None


L2_SENSOR_DESCRIPTIONS: tuple[BetonBatterijL2SensorDescription, ...] = (
    BetonBatterijL2SensorDescription(
        key="status",
        translation_key="status",
        object_id="betonbatterij_status",
        icon="mdi:home-thermometer-outline",
        value_fn=status_formatting.format_status_value,
        attrs_fn=status_formatting.build_status_attrs,
    ),
    BetonBatterijL2SensorDescription(
        key="dagplan",
        translation_key="dagplan",
        object_id="betonbatterij_dagplan",
        icon="mdi:calendar-clock",
        value_fn=status_formatting.format_dagplan_value,
        attrs_fn=status_formatting.build_dagplan_attrs,
    ),
    BetonBatterijL2SensorDescription(
        key="kpi_epex_gewogen",
        translation_key="kpi_epex_gewogen",
        object_id="betonbatterij_kpi_epex_gewogen",
        native_unit_of_measurement="ct/kWh",
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=1,
        icon="mdi:currency-eur",
        deadband=0.2,
        max_interval_s=7200.0,
        precision=1,
        value_fn=lambda s: s.kpi.epex_weighted_ct_kwh if s.kpi is not None else None,
        attrs_fn=status_formatting.build_kpi_epex_attrs,
    ),
    BetonBatterijL2SensorDescription(
        key="kpi_starts_vandaag",
        translation_key="kpi_starts_vandaag",
        object_id="betonbatterij_kpi_starts_vandaag",
        native_unit_of_measurement="starts",
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=0,
        icon="mdi:counter",
        value_fn=lambda s: s.kpi.starts_today if s.kpi is not None else 0,
        attrs_fn=status_formatting.build_kpi_starts_attrs,
    ),
    BetonBatterijL2SensorDescription(
        key="kpi_comfort_pct",
        translation_key="kpi_comfort_pct",
        object_id="betonbatterij_kpi_comfort_pct",
        native_unit_of_measurement=PERCENTAGE,
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=1,
        icon="mdi:emoticon-happy-outline",
        deadband=1.0,
        max_interval_s=7200.0,
        precision=1,
        value_fn=lambda s: s.kpi.comfort_active_pct if s.kpi is not None else None,
        attrs_fn=status_formatting.build_kpi_comfort_attrs,
    ),
    BetonBatterijL2SensorDescription(
        key="sww_status",
        translation_key="sww_status",
        object_id="betonbatterij_sww_status",
        device_scope="dhw",
        icon="mdi:water-boiler",
        value_fn=status_formatting.format_sww_status_value,
        attrs_fn=status_formatting.build_sww_status_attrs,
    ),
    BetonBatterijL2SensorDescription(
        key="sww_gepland_slot",
        translation_key="sww_gepland_slot",
        object_id="betonbatterij_sww_gepland_slot",
        device_scope="dhw",
        device_class=SensorDeviceClass.TIMESTAMP,
        icon="mdi:clock-outline",
        value_fn=_sww_slot_value,
        attrs_fn=status_formatting.build_sww_slot_attrs,
    ),
    BetonBatterijL2SensorDescription(
        key="legionella_laatste_60c",
        translation_key="legionella_laatste_60c",
        object_id="betonbatterij_legionella_laatste_60c",
        device_scope="dhw",
        device_class=SensorDeviceClass.TIMESTAMP,
        icon="mdi:shield-check-outline",
        value_fn=lambda s: epoch_to_utc_datetime(s.last_legionella_60c_utc),
        attrs_fn=status_formatting.build_legionella_attrs,
    ),
)


class BetonBatterijL2Sensor(BetonBatterijEntity, SensorEntity):
    """Declarative control sensor backed strictly by `CoordinatorSnapshot`."""

    _unrecorded_attributes = frozenset(
        {
            "action",
            "active_zones_comfort_7d_pct",
            "active_zones_comfort_pct",
            "best_block_eff_heat_ct_kwh",
            "best_block_start_local",
            "best_block_start_utc",
            "buffer_harvesting_allowed",
            "days_since_60c",
            "delta_ct_kwh",
            "dhw_plan",
            "eeprom_writes_24h",
            "eff_heat_now_ct_kwh",
            "end_utc",
            "est_epex_ct_kwh",
            "execution_details",
            "forecast_quality",
            "horizon_end_utc",
            "horizon_start_utc",
            "hours_since_last_run",
            "legionella_plan",
            "measured_quarters",
            "next_planned_utc",
            "objective",
            "param_epoch",
            "per_zone_pct",
            "primary_activity",
            "reason_nl",
            "rolling_7d_avg_starts",
            "rolling_7d_day_avg_ct_kwh",
            "rolling_7d_saving_pct",
            "rolling_7d_weighted_ct_kwh",
            "secondary_activity",
            "slots",
            "t_dhw_bot_c",
            "t_dhw_target_c",
            "t_dhw_top_c",
            "target_c",
            "total_est_eur",
            "wk_comfort_7d_pct",
            "wk_comfort_pct",
            "zone_summary",
        }
    )
    entity_description: BetonBatterijL2SensorDescription

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        description: BetonBatterijL2SensorDescription,
    ) -> None:
        """Initialize the declarative control Hub or DHW sensor."""
        self.entity_description = description
        super().__init__(
            coordinator,
            entry_id,
            entity_id=f"sensor.{description.object_id}",
            unique_id=f"{entry_id}_{description.key}",
            translation_key=description.translation_key or description.key,
            device_scope=description.device_scope,
        )
        self._throttle: DeadbandThrottle | None = (
            DeadbandThrottle(
                deadband=description.deadband,
                max_interval_s=description.max_interval_s,
            )
            if description.deadband is not None
            else None
        )
        self._has_published = False
        self._last_sig: Any = None

    async def async_added_to_hass(self) -> None:
        """Seed initial state immediately upon entity registration."""
        await super().async_added_to_hass()
        self._refresh_state(force=True, write_state=False)

    @callback
    def _handle_coordinator_update(self) -> None:
        self._refresh_state(force=False, write_state=True)

    def _refresh_state(self, *, force: bool, write_state: bool = True) -> None:
        snapshot = self.snapshot
        if snapshot is None:
            return
        description = self.entity_description
        raw_value = description.value_fn(snapshot)
        attributes = (
            description.attrs_fn(snapshot) if description.attrs_fn is not None else None
        )

        if self._throttle is not None:
            numeric_raw = (
                float(raw_value)
                if raw_value is not None and primitives.is_finite_float(raw_value)
                else None
            )
            none_attrs_changed = (
                numeric_raw is None
                and self._throttle.last_raw is None
                and attributes != self._last_sig
            )
            should_write, candidate = self._throttle.evaluate(
                numeric_raw, time.monotonic(), force=force or none_attrs_changed
            )
            if not should_write:
                return
            self._last_sig = attributes
            precision = 1 if description.precision is None else description.precision
            self._attr_native_value = (
                None if candidate is None else _round_to_precision(candidate, precision)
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
        if write_state:
            self.async_write_ha_state()


# ---------------------------------------------------------------------------
# Specialized Control Throttled Hub Sensors (3 entities)
# ---------------------------------------------------------------------------


class BetonBatterijLadingSensor(SmartThrottledSensor):
    """BetonBatterij thermal charge readout (`%`, `1.0%` deadband)."""

    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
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
            throttle=DeadbandThrottle(deadband=1.0, max_interval_s=3600.0),
            precision=0,
            unique_id=f"{entry_id}_lading",
            unavailable_on_none=False,
        )

    def _read_raw_value(self) -> float | None:
        snapshot = self.snapshot
        if snapshot is None or snapshot.battery_charge is None:
            return None
        soc = snapshot.battery_charge.soc_pct
        return max(0.0, min(100.0, soc)) if primitives.is_finite_float(soc) else None

    def _build_attributes(self) -> dict[str, Any] | None:
        snapshot = self.snapshot
        return (
            status_formatting.build_lading_attrs(snapshot)
            if snapshot is not None
            else None
        )


class BetonBatterijAutonomieSensor(SmartThrottledSensor):
    """BetonBatterij thermal coasting autonomy sensor (`h`, `0.25 h` deadband)."""

    _attr_native_unit_of_measurement = UnitOfTime.HOURS
    _attr_device_class = SensorDeviceClass.DURATION
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:timer-sand"
    _unrecorded_attributes = frozenset({"coast_horizon_capped", "peak_coast_t_air_c"})

    def __init__(self, coordinator: BetonBatterijCoordinator, entry_id: str) -> None:
        """Initialize the throttled coasting autonomy sensor."""
        super().__init__(
            coordinator,
            entry_id,
            "betonbatterij_autonomie",
            "autonomie",
            throttle=DeadbandThrottle(deadband=0.25, max_interval_s=3600.0),
            precision=1,
            unique_id=f"{entry_id}_autonomie",
            unavailable_on_none=False,
        )

    def _read_raw_value(self) -> float | None:
        snapshot = self.snapshot
        if snapshot is None or snapshot.battery_charge is None:
            return None
        hours = snapshot.battery_charge.coast_hours
        return max(0.0, hours) if primitives.is_finite_float(hours) else None

    def _build_attributes(self) -> dict[str, Any] | None:
        snapshot = self.snapshot
        return (
            status_formatting.build_autonomie_attrs(snapshot)
            if snapshot is not None
            else None
        )


class BetonBatterijHeartbeatSensor(BetonBatterijEntity, SensorEntity):
    """Diagnostic UTC heartbeat sensor (`300 s` throttle = `288` rows/day)."""

    _attr_translation_key = "heartbeat"
    _attr_device_class = SensorDeviceClass.TIMESTAMP
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_icon = "mdi:heart-pulse"

    def __init__(
        self,
        coordinator: BetonBatterijCoordinator,
        entry_id: str,
        *,
        throttle_s: float = HEARTBEAT_THROTTLE_S,
    ) -> None:
        """Initialize the 5-minute throttled heartbeat timestamp sensor."""
        super().__init__(
            coordinator,
            entry_id,
            entity_id="sensor.betonbatterij_heartbeat",
            unique_id=f"{entry_id}_heartbeat",
        )
        self.throttle_s = max(1.0, float(throttle_s))
        self._throttle = DeadbandThrottle(
            deadband=float(int(self.throttle_s)),
            max_interval_s=self.throttle_s,
        )
        self._last_published_utc: int | None = None

    def evaluate_heartbeat(self, ts_utc: int | None, t_mono: float) -> bool:
        """Decide whether a new UTC heartbeat timestamp should be published."""
        if ts_utc is None or isinstance(ts_utc, bool):
            return False
        if self._last_published_utc is not None and ts_utc == self._last_published_utc:
            return False
        should_write, _ = self._throttle.evaluate(float(ts_utc), t_mono)
        if not should_write:
            return False

        self._last_published_utc = ts_utc
        self._attr_native_value = epoch_to_utc_datetime(ts_utc)
        return True

    async def async_added_to_hass(self) -> None:
        """Seed initial heartbeat if already available."""
        await super().async_added_to_hass()
        self._sync_heartbeat(write_state=False)

    @callback
    def _handle_coordinator_update(self) -> None:
        self._sync_heartbeat(write_state=True)

    def _sync_heartbeat(self, *, write_state: bool) -> None:
        snapshot = self.snapshot
        heartbeat_utc = snapshot.heartbeat_utc if snapshot is not None else None
        if self.evaluate_heartbeat(heartbeat_utc, time.monotonic()) and write_state:
            self.async_write_ha_state()


# ---------------------------------------------------------------------------
# Twin Zone Sensor Descriptions & Platform Registration
# ---------------------------------------------------------------------------


def _floor_temp_attrs(zone_snapshot: contracts.ZoneSnapshot) -> dict[str, Any]:
    return {
        "t_surface_c": round_finite(zone_snapshot.t_surface_est_c, 2),
        "t_floor_std_c": round_finite(zone_snapshot.t_floor_std_c, 3),
        "stored_slab_energy_wh": round_finite(zone_snapshot.stored_slab_energy_wh, 0),
        "sensor_stale": zone_snapshot.sensor_stale,
    }


def _hindcast_6h_attrs(zone_snapshot: contracts.ZoneSnapshot) -> dict[str, Any]:
    return {
        "warmup_remaining_min": (
            0
            if zone_snapshot.t_hindcast_6h_c is not None
            else zone_snapshot.warmup_remaining_min
        )
    }


def _zone_sensor_descriptions(
    zone: contracts.ZoneId, prefix: str, power_deadband: float
) -> tuple[BetonBatterijZoneSensorDescription, ...]:
    return (
        BetonBatterijZoneSensorDescription(
            key=f"{prefix}_geschatte_vloertemperatuur",
            zone=zone,
            native_unit_of_measurement=UnitOfTemperature.CELSIUS,
            device_class=SensorDeviceClass.TEMPERATURE,
            deadband=0.05,
            max_interval_s=3600.0,
            precision=1,
            value_fn=lambda s: s.state.t_floor_c,
            attrs_fn=_floor_temp_attrs,
        ),
        BetonBatterijZoneSensorDescription(
            key=f"{prefix}_geschatte_pvc_oppervlaktetemperatuur",
            zone=zone,
            native_unit_of_measurement=UnitOfTemperature.CELSIUS,
            device_class=SensorDeviceClass.TEMPERATURE,
            deadband=0.05,
            max_interval_s=3600.0,
            precision=1,
            value_fn=lambda s: s.t_surface_est_c,
        ),
        BetonBatterijZoneSensorDescription(
            key=f"{prefix}_ongeplande_warmtelast",
            zone=zone,
            native_unit_of_measurement=UnitOfPower.WATT,
            device_class=SensorDeviceClass.POWER,
            deadband=25.0,
            max_interval_s=3600.0,
            precision=0,
            value_fn=lambda s: s.state.d_est_w,
            zero_clamp_threshold=15.0,
            zero_transition_immediate=True,
            attrs_fn=lambda s: {"open_window_active": s.open_window_active},
        ),
        BetonBatterijZoneSensorDescription(
            key=f"{prefix}_vloer_afgiftevermogen",
            zone=zone,
            native_unit_of_measurement=UnitOfPower.WATT,
            device_class=SensorDeviceClass.POWER,
            deadband=power_deadband,
            max_interval_s=900.0,
            idle_zero_max_interval_s=21600.0,
            precision=0,
            value_fn=lambda s: s.q_fh_now_w,
            zero_transition_immediate=True,
        ),
        BetonBatterijZoneSensorDescription(
            key=f"{prefix}_hindcast_6u",
            zone=zone,
            native_unit_of_measurement=UnitOfTemperature.CELSIUS,
            device_class=SensorDeviceClass.TEMPERATURE,
            deadband=0.05,
            max_interval_s=1800.0,
            precision=1,
            value_fn=lambda s: s.t_hindcast_6h_c,
            unavailable_on_none=False,
            attrs_fn=_hindcast_6h_attrs,
        ),
    )


ZONE_SENSOR_DESCRIPTIONS: tuple[BetonBatterijZoneSensorDescription, ...] = (
    *_zone_sensor_descriptions("wk", "woonkamer", 50.0),
    *_zone_sensor_descriptions("kantoor", "kantoor", 35.0),
)


async def async_setup_entry(
    hass: HomeAssistant,  # noqa: ARG001
    entry: BetonBatterijConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Register all 24 BetonBatterij sensor entities (13 twin + 11 control)."""
    coordinator = entry.runtime_data
    entry_id = entry.entry_id
    async_add_entities(
        [
            *(
                ZoneMetricThrottledSensor(coordinator, entry_id, description)
                for description in ZONE_SENSOR_DESCRIPTIONS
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
                "kantoor",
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
