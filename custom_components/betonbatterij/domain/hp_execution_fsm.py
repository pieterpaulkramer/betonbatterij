"""Pure-Python 12-state heat-pump, valve, and EC-pump execution FSM.

Owns Panasonic T-CAP direct flow-temperature control, wax-valve pre-open
sequencing (`228 s` lead time), EC secondary pump control, and 200 L buffer
harvesting. Pure Python (`"requirements": []`) with zero `homeassistant.*`,
`numpy`, `scipy`, `zoh_kalman`, `hydraulics`, or `domain/engine.py` imports.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Literal

from custom_components.betonbatterij.domain import (
    contracts,
    layer2_contracts,
    priors,
    time_utils,
    zones,
)

_LOGGER = logging.getLogger(__name__)

EEPROM_WINDOW_S: int = 86_400
EEPROM_WARNING_RATIO: float = 0.80
VALVE_PREOPEN_S: float = priors.WAX_VALVE_OPEN_TIME_S
PUMP_STOP_DRAIN_S: float = 5.0
PUMP_STOP_DRAIN_MAX_WAIT_S: float = 10.0
PUMP_STOP_DRAIN_RETRY_S: float = 2.0
DEFROST_RECOVERY_S: float = 300.0
BUFFER_HARVEST_MARGIN_C: float = 1.5
BUFFER_HARVEST_MAX_S: float = 1800.0
PVC_IMMEDIATE_DELTA_C: float = 0.1
SUMMER_EXERCISE_INTERVAL_S: int = 604_800

_OPERATING_MODE_MAP: dict[str, layer2_contracts.DhwOperatingModeIntent] = {
    "heat": "heat_only",
    "heatonly": "heat_only",
    "heat+dhw": "heat_dhw",
    "heatdhw": "heat_dhw",
    "heatplusdhw": "heat_dhw",
    "heatanddhw": "heat_dhw",
    "heat+tank": "heat_dhw",
    "heattank": "heat_dhw",
    "dhw": "dhw_only",
    "dhwonly": "dhw_only",
    "tank": "dhw_only",
    "tankonly": "dhw_only",
}


def normalize_operating_mode(
    raw: str | None,
) -> layer2_contracts.DhwOperatingModeIntent | None:
    """Normalizes a HeishaMon/HA operating-mode label to a canonical intent."""
    if raw is None:
        return None
    normalized = raw.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    return _OPERATING_MODE_MAP.get(normalized)


def compute_start_kick_target_c(
    t_sup_goal_c: int,
    t_inlet_c: float,
    t_min_c: int = 24,
    t_max_c: int = 34,
) -> int:
    """Computes `min(t_max, max(t_min, t_goal, ceil(t_inlet + 3.5)))` [°C]."""
    return min(t_max_c, max(t_min_c, t_sup_goal_c, math.ceil(t_inlet_c + 3.5)))


def compute_buffer_floor_ref_c(
    open_zones: Sequence[zones.ZoneKey],
    telemetry: layer2_contracts.ExecutionTelemetry,
    flow_rates_l_min: Mapping[str, float] | None = None,
) -> float | None:
    """Computes dynamic `T_floor_ref` hierarchy for 200 L buffer harvesting."""
    modeled_floor_temps = (
        (zones.ZoneKey.WK, telemetry.t_floor_wk_c),
        (zones.ZoneKey.KANTOOR, telemetry.t_floor_kt_c),
    )
    for zone_key, floor_temp_c in modeled_floor_temps:
        if zone_key in open_zones and time_utils.is_finite_float(floor_temp_c):
            return float(floor_temp_c)

    flow_map = flow_rates_l_min or {}
    weighted_floor_proxies: list[tuple[float, float]] = []
    for zone_key in open_zones:
        floor_proxy_c = telemetry.t_floor_proxies_c.get(str(zone_key))
        if not time_utils.is_finite_float(floor_proxy_c):
            continue
        raw_flow_l_min = flow_map.get(str(zone_key), 1.0)
        if time_utils.is_finite_float(raw_flow_l_min) and float(raw_flow_l_min) > 0.0:
            flow_weight = float(raw_flow_l_min)
        else:
            flow_weight = 1.0
        weighted_floor_proxies.append((flow_weight, float(floor_proxy_c)))

    if weighted_floor_proxies:
        total_flow_weight = sum(
            flow_weight for flow_weight, _ in weighted_floor_proxies
        )
        weighted_temp_sum = sum(
            flow_weight * floor_proxy_c
            for flow_weight, floor_proxy_c in weighted_floor_proxies
        )
        return weighted_temp_sum / total_flow_weight

    valid_air_temps_c: list[float] = []
    for zone_key in open_zones:
        air_temp_c = telemetry.t_air_by_zone.get(zone_key)
        if time_utils.is_finite_float(air_temp_c):
            valid_air_temps_c.append(float(air_temp_c))
    if not valid_air_temps_c:
        return None
    return max(valid_air_temps_c) + 1.0


def reconstruct_min_guard_mono(
    event_utc: int | None,
    utc_now: int,
    mono_now: float,
) -> float | None:
    """Reconstructs monotonic anchor conservatively (`-60 s`) for min-guards."""
    if event_utc is None:
        return None
    elapsed_s = max(0.0, min(86_400.0, float(utc_now - event_utc) - 60.0))
    return mono_now - elapsed_s


def reconstruct_max_guard_mono(
    event_utc: int | None,
    utc_now: int,
    mono_now: float,
) -> float | None:
    """Reconstructs monotonic anchor conservatively (`+60 s`) for max-guards."""
    if event_utc is None:
        return None
    elapsed_s = max(60.0, min(86_400.0, float(utc_now - event_utc) + 60.0))
    return mono_now - elapsed_s


def _drain_follow_up_s(elapsed_s: float) -> float:
    """Computes follow-up delay during pump-stop drain (`2.0 s` retry >= 5 s)."""
    if elapsed_s >= PUMP_STOP_DRAIN_S - 1e-9:
        remaining_wait_s = max(0.0, PUMP_STOP_DRAIN_MAX_WAIT_S - elapsed_s)
        return min(PUMP_STOP_DRAIN_RETRY_S, remaining_wait_s)
    return max(0.5, PUMP_STOP_DRAIN_S - elapsed_s)


def _eeprom_step_bucket(step_attr: str, desired_value: object) -> str:
    """Maps an FSM EEPROM command to its `ActuatorAdapter` step bucket."""
    if step_attr == "z1_hvac_mode":
        if desired_value == "off":
            return "z1_off"
        return "heat_ac"
    if step_attr == "operating_mode":
        if desired_value == "heat_only":
            return "dhw_safe"
        return "dhw_start"
    if step_attr == "dhw_target_c":
        return "dhw_safe"
    return "heat_ac"


class _StepContext:
    """Per-tick working scratchpad for `HpExecutionFSM.step`."""

    __slots__ = (
        "buffer_offsets",
        "compressor_freq_hz",
        "defer_planned_dhw",
        "dhw_target_c",
        "ec_pump_on",
        "flow_rates_l_min",
        "follow_up_s",
        "force_dhw_pulse",
        "frost_guard_active",
        "heating_mode_mismatch",
        "intent",
        "monotonic_s",
        "now_utc",
        "online_zones",
        "open_online_zones",
        "operating_mode",
        "pvc_overtemp_trip",
        "reasons",
        "requested_online_zones",
        "telemetry",
        "valve_commands",
        "z1_hvac_mode",
        "z1_target_c",
    )

    def __init__(
        self,
        intent: layer2_contracts.ControlIntent,
        telemetry: layer2_contracts.ExecutionTelemetry,
        now_utc: int,
        monotonic_s: float,
        buffer_offsets: contracts.BufferSensorOffsets,
        *,
        defer_planned_dhw: bool,
        flow_rates_l_min: Mapping[str, float] | None,
    ) -> None:
        self.intent = intent
        self.telemetry = telemetry
        self.now_utc = now_utc
        self.monotonic_s = monotonic_s
        self.buffer_offsets = buffer_offsets
        self.defer_planned_dhw = defer_planned_dhw
        self.flow_rates_l_min = flow_rates_l_min
        self.z1_hvac_mode: Literal["heat", "off"] | None = None
        self.z1_target_c: int | None = None
        self.operating_mode: layer2_contracts.DhwOperatingModeIntent | None = None
        self.dhw_target_c: int | None = None
        self.ec_pump_on: bool | None = None
        self.follow_up_s: float | None = None
        self.open_online_zones: list[zones.ZoneKey] = []
        self.requested_online_zones: list[zones.ZoneKey] = []
        self.online_zones: list[zones.ZoneKey] = []
        self.valve_commands: dict[zones.ZoneKey, bool] = {}
        self.reasons: dict[layer2_contracts.ReasonCode, None] = {}
        self.compressor_freq_hz: float = 0.0
        self.frost_guard_active: bool = False
        self.pvc_overtemp_trip: bool = False
        self.force_dhw_pulse: bool = False
        self.heating_mode_mismatch: bool = False


class HpExecutionFSM:
    """Deterministic 12-state execution FSM for Panasonic T-CAP, valves & pump."""

    def __init__(
        self,
        options: layer2_contracts.UserPlannerOptions | None = None,
        *,
        tz_name: str = time_utils.DEFAULT_TZ_NAME,
    ) -> None:
        self.options: layer2_contracts.UserPlannerOptions = (
            options or layer2_contracts.UserPlannerOptions()
        )
        self._tz_name: str = tz_name
        self._state: layer2_contracts.ExecutionState = (
            layer2_contracts.ExecutionState.IDLE_OFF
        )
        self._pre_defrost: layer2_contracts.ExecutionState | None = None
        self._pvc_ticks: int = 0
        self._kick_target_c: int | None = None
        self._kick_stepdown: bool = False
        self._last_z1_target_c: int | None = None
        self._last_exercise_utc: int | None = None
        self._exercise_phase: Literal["preopen", "pump"] | None = None
        self._last_clock: tuple[float, int] | None = None
        self._sec_harvest: bool = False
        self._dhw_comp_ran: bool = False
        self._dhw_pulse_sent: bool = False
        self._dhw_seen_tank: bool = False
        self._dhw_completed_intent_utc: int | None = None

        # Explicit monotonic timer anchors (seconds).
        self._cv_started_mono: float | None = None
        self._comp_stopped_mono: float | None = None
        self._defrost_started_mono: float | None = None
        self._defrost_ended_mono: float | None = None
        self._last_z1_write_mono: float | None = None
        self._step_down_mono: float | None = None
        self._kick_started_mono: float | None = None
        self._kick_comp_mono: float | None = None
        self._harvest_started_mono: float | None = None
        self._harvest_low_mono: float | None = None
        self._sec_drain_mono: float | None = None
        self._pump_stop_mono: float | None = None
        self._exercise_phase_mono: float | None = None

        self._valve_opened_mono: dict[zones.ZoneKey, float] = {}
        self._eeprom_ts: deque[int] = deque()

        # Per-tick rollback snapshot for failed HA service calls.
        self._rollback_eeprom_added: dict[str, int] = {}
        self._rollback_step_utc: int | None = None
        self._rollback_z1_write_mono: float | None = None
        self._rollback_z1_target_c: int | None = None
        self._rollback_step_down_mono: float | None = None
        self._rollback_kick_stepdown: bool = False
        self._rollback_z1_target_attempted: bool = False
        self._rollback_pulse_sent_before: bool = False

    @property
    def state(self) -> layer2_contracts.ExecutionState:
        """Current 12-state execution FSM state."""
        return self._state

    @property
    def secondary_harvest_active(self) -> bool:
        """True while secondary buffer harvesting runs alongside DHW."""
        return self._sec_harvest

    @property
    def dhw_seen_tank(self) -> bool:
        """True once the 3-way valve has been observed in `'Tank'` during DHW."""
        return self._dhw_seen_tank

    def update_options(self, options: layer2_contracts.UserPlannerOptions) -> None:
        """Updates active user planner options."""
        self.options = options

    def _clear_transient(self) -> None:
        self._cv_started_mono = None
        self._kick_started_mono = None
        self._kick_comp_mono = None
        self._harvest_started_mono = None
        self._harvest_low_mono = None
        self._sec_drain_mono = None
        self._pump_stop_mono = None
        self._exercise_phase_mono = None
        self._kick_target_c = None
        self._exercise_phase = None
        self._kick_stepdown = False
        self._sec_harvest = False

    def _reset_rollback(self, now_utc: int | None) -> None:
        self._rollback_eeprom_added = {}
        self._rollback_step_utc = now_utc
        self._rollback_z1_write_mono = self._last_z1_write_mono
        self._rollback_z1_target_c = self._last_z1_target_c
        self._rollback_step_down_mono = self._step_down_mono
        self._rollback_kick_stepdown = self._kick_stepdown
        self._rollback_z1_target_attempted = False
        self._rollback_pulse_sent_before = self._dhw_pulse_sent

    def rollback_failed_steps(self, failed_steps: frozenset[str]) -> None:
        """Rolls back EEPROM counts, Z1 throttle, and DHW pulse on dispatch failure."""
        if not failed_steps:
            return

        if "dhw_start" in failed_steps and not self._rollback_pulse_sent_before:
            self._dhw_pulse_sent = False

        if self._rollback_step_utc is not None:
            total_to_remove = 0
            for bucket in failed_steps:
                total_to_remove += self._rollback_eeprom_added.pop(bucket, 0)
            if total_to_remove > 0:
                self._remove_recent_eeprom_writes(
                    self._rollback_step_utc, total_to_remove
                )

        if "heat_ac" in failed_steps and self._rollback_z1_target_attempted:
            self._last_z1_write_mono = self._rollback_z1_write_mono
            self._last_z1_target_c = self._rollback_z1_target_c
            self._step_down_mono = self._rollback_step_down_mono
            self._kick_stepdown = self._rollback_kick_stepdown
            self._rollback_z1_target_attempted = False

    def _remove_recent_eeprom_writes(self, ts_utc: int, count: int) -> None:
        remaining = count
        kept_timestamps: list[int] = []
        for entry_ts in reversed(self._eeprom_ts):
            if remaining > 0 and entry_ts == ts_utc:
                remaining -= 1
            else:
                kept_timestamps.append(entry_ts)
        kept_timestamps.reverse()
        self._eeprom_ts = deque(kept_timestamps)

    def restore_from_persistence(
        self,
        persisted: layer2_contracts.ExecutionPersistenceState,
        utc_now: int,
        mono_now: float,
        live_telemetry: layer2_contracts.ExecutionTelemetry | None = None,
    ) -> None:
        """Restores FSM timers with conservative `±60 s` NTP restart margins."""
        self._clear_transient()
        self._last_clock = (mono_now, utc_now)
        self._pvc_ticks = 0
        self._pre_defrost = None
        self._defrost_started_mono = None
        self._dhw_comp_ran = False
        self._dhw_pulse_sent = False
        self._dhw_seen_tank = False
        self._dhw_completed_intent_utc = None
        self._step_down_mono = None

        self._cv_started_mono = reconstruct_min_guard_mono(
            persisted.run_started_utc, utc_now, mono_now
        )
        self._comp_stopped_mono = reconstruct_min_guard_mono(
            persisted.run_stopped_utc, utc_now, mono_now
        )
        self._defrost_ended_mono = reconstruct_min_guard_mono(
            persisted.defrost_ended_utc, utc_now, mono_now
        )
        self._last_z1_write_mono = reconstruct_min_guard_mono(
            persisted.last_z1_write_utc, utc_now, mono_now
        )
        self._harvest_started_mono = reconstruct_max_guard_mono(
            persisted.harvest_started_utc, utc_now, mono_now
        )

        self._last_z1_target_c = persisted.last_z1_target_c
        self._last_exercise_utc = persisted.last_summer_exercise_utc
        self._valve_opened_mono = {}
        self._eeprom_ts = deque(
            sorted(
                write_ts_utc
                for write_ts_utc in persisted.eeprom_write_timestamps_24h
                if write_ts_utc > utc_now - EEPROM_WINDOW_S
            )
        )
        self._reset_rollback(None)

        if live_telemetry is None:
            self._state = persisted.fsm_state
            if self._state is layer2_contracts.ExecutionState.DEFROST_HOLD:
                if persisted.wp_currently_running:
                    self._pre_defrost = layer2_contracts.ExecutionState.CV_RUNNING
                else:
                    self._pre_defrost = layer2_contracts.ExecutionState.IDLE_OFF
            elif self._state is layer2_contracts.ExecutionState.PUMP_STOP_DRAIN:
                self._pump_stop_mono = mono_now
            elif self._state is layer2_contracts.ExecutionState.START_KICK:
                self._kick_started_mono = mono_now
            elif self._state is layer2_contracts.ExecutionState.SUMMER_EXERCISE:
                self._exercise_phase_mono = mono_now
                self._exercise_phase = "preopen"
            return

        telemetry = live_telemetry
        inferred_state = self._infer_restored_state(persisted, telemetry, mono_now)

        if (
            persisted.fsm_state is layer2_contracts.ExecutionState.DEFROST_HOLD
            and not telemetry.wp_defrosting
            and self._defrost_ended_mono is None
        ):
            self._defrost_ended_mono = mono_now

        in_defrost_recovery = (
            self._defrost_ended_mono is not None
            and (mono_now - self._defrost_ended_mono) < DEFROST_RECOVERY_S - 1e-9
        )
        if telemetry.wp_defrosting or in_defrost_recovery:
            self._state = layer2_contracts.ExecutionState.DEFROST_HOLD
            self._pre_defrost = inferred_state
            self._defrost_started_mono = mono_now
            if telemetry.wp_defrosting:
                self._defrost_ended_mono = None
        else:
            self._state = inferred_state

        active_valve_states = (
            layer2_contracts.ExecutionState.CV_RUNNING,
            layer2_contracts.ExecutionState.START_KICK,
            layer2_contracts.ExecutionState.BUFFER_HARVEST,
            layer2_contracts.ExecutionState.DEFROST_HOLD,
            layer2_contracts.ExecutionState.DHW_RUNNING,
        )
        if self._state in active_valve_states:
            valve_open_anchor_mono = mono_now - VALVE_PREOPEN_S
        else:
            valve_open_anchor_mono = mono_now
        self._valve_opened_mono = {
            zone_key: valve_open_anchor_mono
            for zone_key in zones.CANONICAL_ZONE_KEYS
            if zone_key.manifold_node_id not in telemetry.offline_manifolds
            and telemetry.valve_open_by_zone.get(zone_key) is True
        }

    def _infer_restored_state(
        self,
        persisted: layer2_contracts.ExecutionPersistenceState,
        telemetry: layer2_contracts.ExecutionTelemetry,
        mono_now: float,
    ) -> layer2_contracts.ExecutionState:
        """Infers non-defrost FSM state from persisted state + live telemetry."""
        if time_utils.is_finite_float(telemetry.wp_compressor_freq_hz):
            compressor_freq_hz = float(telemetry.wp_compressor_freq_hz)
        else:
            compressor_freq_hz = 0.0

        if telemetry.wp_cooling_active:
            return layer2_contracts.ExecutionState.COOLING_PASSTHROUGH
        if not telemetry.heishamon_online or telemetry.wp_heating_mode != "direct":
            return layer2_contracts.ExecutionState.SAFE_HOLD
        if telemetry.dhw.threeway_valve == "Tank":
            self._dhw_seen_tank = True
            self._dhw_comp_ran = compressor_freq_hz >= 15.0
            self._sec_harvest = bool(
                persisted.harvest_started_utc is not None and telemetry.ec_pump_on
            )
            return layer2_contracts.ExecutionState.DHW_RUNNING
        if telemetry.wp_z1_hvac_mode == "heat" and compressor_freq_hz >= 15.0:
            if self._cv_started_mono is None:
                self._cv_started_mono = mono_now
            return layer2_contracts.ExecutionState.CV_RUNNING
        if telemetry.wp_z1_hvac_mode == "heat" and telemetry.ec_pump_on is True:
            if persisted.fsm_state is layer2_contracts.ExecutionState.START_KICK:
                self._kick_started_mono = mono_now
                return layer2_contracts.ExecutionState.START_KICK
            if persisted.fsm_state is layer2_contracts.ExecutionState.CV_RUNNING or (
                persisted.fsm_state is layer2_contracts.ExecutionState.DEFROST_HOLD
                and persisted.wp_currently_running
            ):
                if self._cv_started_mono is None:
                    self._cv_started_mono = mono_now
                return layer2_contracts.ExecutionState.CV_RUNNING
        if (
            persisted.fsm_state is layer2_contracts.ExecutionState.CV_RUNNING
            and telemetry.wp_z1_hvac_mode != "heat"
            and compressor_freq_hz < 15.0
        ):
            self._comp_stopped_mono = mono_now
            self._cv_started_mono = None
            return layer2_contracts.ExecutionState.IDLE_OFF
        if (
            persisted.fsm_state is layer2_contracts.ExecutionState.BUFFER_HARVEST
            and telemetry.ec_pump_on is True
        ):
            if self._harvest_started_mono is None:
                self._harvest_started_mono = mono_now - 60.0
            return layer2_contracts.ExecutionState.BUFFER_HARVEST
        if (
            persisted.fsm_state is layer2_contracts.ExecutionState.MIN_OFF_COOLDOWN
            and not self._cooldown_ok(mono_now, frost_active=False)
        ):
            return layer2_contracts.ExecutionState.MIN_OFF_COOLDOWN
        return layer2_contracts.ExecutionState.IDLE_OFF

    def export_persistence(
        self,
        *,
        utc_now: int | None = None,
        mono_now: float | None = None,
    ) -> layer2_contracts.ExecutionPersistenceState:
        """Exports typed `ExecutionPersistenceState` for runtime persistence."""
        if mono_now is not None and utc_now is not None:
            ref_mono_s: float | None = mono_now
            ref_utc: int | None = utc_now
        elif self._last_clock is not None:
            ref_mono_s = self._last_clock[0]
            ref_utc = self._last_clock[1]
        else:
            ref_mono_s = None
            ref_utc = None

        def _mono_to_utc(anchor_mono: float | None) -> int | None:
            if anchor_mono is None or ref_mono_s is None or ref_utc is None:
                return None
            return int(ref_utc - round(max(0.0, ref_mono_s - anchor_mono)))

        while (
            ref_utc is not None
            and self._eeprom_ts
            and self._eeprom_ts[0] <= ref_utc - EEPROM_WINDOW_S
        ):
            self._eeprom_ts.popleft()

        cv_active_states = (
            layer2_contracts.ExecutionState.START_KICK,
            layer2_contracts.ExecutionState.CV_RUNNING,
        )
        wp_running = self._state in cv_active_states or (
            self._state is layer2_contracts.ExecutionState.DEFROST_HOLD
            and self._pre_defrost in cv_active_states
        )
        harvest_active = (
            self._state is layer2_contracts.ExecutionState.BUFFER_HARVEST
            or self._sec_harvest
        )
        harvest_started_utc = (
            _mono_to_utc(self._harvest_started_mono) if harvest_active else None
        )
        return layer2_contracts.ExecutionPersistenceState(
            fsm_state=self._state,
            wp_currently_running=wp_running,
            run_started_utc=_mono_to_utc(self._cv_started_mono),
            run_stopped_utc=_mono_to_utc(self._comp_stopped_mono),
            harvest_started_utc=harvest_started_utc,
            defrost_ended_utc=_mono_to_utc(self._defrost_ended_mono),
            last_z1_write_utc=_mono_to_utc(self._last_z1_write_mono),
            last_z1_target_c=self._last_z1_target_c,
            last_summer_exercise_utc=self._last_exercise_utc,
            eeprom_write_timestamps_24h=tuple(self._eeprom_ts),
        )

    def step(
        self,
        intent: layer2_contracts.ControlIntent,
        telemetry: layer2_contracts.ExecutionTelemetry,
        now_utc: int,
        monotonic_s: float,
        *,
        buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
        defer_planned_dhw: bool = False,
        flow_rates_l_min: Mapping[str, float] | None = None,
    ) -> layer2_contracts.ActuatorStepPlan:
        """Executes one deterministic 1-minute FSM tick and emits a step plan."""
        self._last_clock = (monotonic_s, now_utc)
        self._reset_rollback(now_utc)
        if (
            self._dhw_completed_intent_utc is not None
            and intent.generated_utc != self._dhw_completed_intent_utc
        ):
            self._dhw_completed_intent_utc = None

        while self._eeprom_ts and self._eeprom_ts[0] <= now_utc - EEPROM_WINDOW_S:
            self._eeprom_ts.popleft()

        step_ctx = self._prepare_step(
            intent,
            telemetry,
            now_utc,
            monotonic_s,
            buffer_offsets,
            defer_planned_dhw=defer_planned_dhw,
            flow_rates_l_min=flow_rates_l_min,
        )

        if self._handle_defrost_veto(step_ctx):
            return self._finalize_plan(step_ctx)

        if telemetry.wp_cooling_active:
            if self._state is not layer2_contracts.ExecutionState.COOLING_PASSTHROUGH:
                self._state = layer2_contracts.ExecutionState.COOLING_PASSTHROUGH
                self._clear_transient()
            step_ctx.reasons[layer2_contracts.ReasonCode.WP_COOLING] = None
            return self._finalize_plan(step_ctx)

        if not telemetry.heishamon_online or telemetry.wp_heating_mode != "direct":
            self._state = layer2_contracts.ExecutionState.SAFE_HOLD
            step_ctx.reasons[layer2_contracts.ReasonCode.SAFE_HOLD] = None
            step_ctx.heating_mode_mismatch = telemetry.wp_heating_mode != "direct" and (
                telemetry.heishamon_online or telemetry.wp_heating_mode is not None
            )
            if telemetry.heishamon_online and step_ctx.pvc_overtemp_trip:
                self._write_eeprom(
                    step_ctx,
                    "z1_hvac_mode",
                    telemetry.wp_z1_hvac_mode,
                    "off",
                    is_stop_or_safety=True,
                )
            return self._finalize_plan(step_ctx)

        if self._state in (
            layer2_contracts.ExecutionState.COOLING_PASSTHROUGH,
            layer2_contracts.ExecutionState.SAFE_HOLD,
        ):
            self._state = layer2_contracts.ExecutionState.IDLE_OFF
            return self._finalize_plan(step_ctx)

        if self._state is layer2_contracts.ExecutionState.MIN_OFF_COOLDOWN:
            self._step_min_off(step_ctx)
            if self._state is layer2_contracts.ExecutionState.IDLE_OFF:
                self._step_idle_off(step_ctx)
        elif self._state is layer2_contracts.ExecutionState.PUMP_STOP_DRAIN:
            if self._drain_done(step_ctx, secondary=False):
                if self._comp_stopped_mono is not None and not self._cooldown_ok(
                    step_ctx.monotonic_s, frost_active=False
                ):
                    self._state = layer2_contracts.ExecutionState.MIN_OFF_COOLDOWN
                else:
                    self._state = layer2_contracts.ExecutionState.IDLE_OFF
        else:
            self._dispatch_active_state(step_ctx)

        if (
            intent.dhw_target_temp_c is not None
            and telemetry.dhw.threeway_valve != "Tank"
        ):
            if time_utils.is_finite_float(telemetry.dhw.heishamon_dhw_target_c):
                current_dhw_target_c: int | None = round(
                    telemetry.dhw.heishamon_dhw_target_c
                )
            else:
                current_dhw_target_c = None
            self._write_eeprom(
                step_ctx,
                "dhw_target_c",
                current_dhw_target_c,
                intent.dhw_target_temp_c,
            )
        return self._finalize_plan(step_ctx)

    def _dispatch_active_state(self, step_ctx: _StepContext) -> None:
        handlers = {
            layer2_contracts.ExecutionState.IDLE_OFF: self._step_idle_off,
            layer2_contracts.ExecutionState.VALVE_PREOPEN: (self._step_valve_preopen),
            layer2_contracts.ExecutionState.START_KICK: self._step_start_kick,
            layer2_contracts.ExecutionState.CV_RUNNING: self._step_cv_running,
            layer2_contracts.ExecutionState.DHW_RUNNING: self._step_dhw_running,
            layer2_contracts.ExecutionState.BUFFER_HARVEST: (self._step_buffer_harvest),
            layer2_contracts.ExecutionState.SUMMER_EXERCISE: (
                self._step_summer_exercise
            ),
        }
        handler = handlers.get(self._state)
        if handler is not None:
            handler(step_ctx)

    def _prepare_step(
        self,
        intent: layer2_contracts.ControlIntent,
        telemetry: layer2_contracts.ExecutionTelemetry,
        now_utc: int,
        monotonic_s: float,
        buffer_offsets: contracts.BufferSensorOffsets,
        *,
        defer_planned_dhw: bool,
        flow_rates_l_min: Mapping[str, float] | None,
    ) -> _StepContext:
        step_ctx = _StepContext(
            intent,
            telemetry,
            now_utc,
            monotonic_s,
            buffer_offsets,
            defer_planned_dhw=defer_planned_dhw,
            flow_rates_l_min=flow_rates_l_min,
        )

        surface_temp_wk_c = telemetry.t_surface_wk_c
        max_surface_temp_c = self.options.max_surface_temp_c
        if (
            time_utils.is_finite_float(surface_temp_wk_c)
            and surface_temp_wk_c > max_surface_temp_c
        ):
            self._pvc_ticks += 1
        else:
            self._pvc_ticks = 0
        step_ctx.pvc_overtemp_trip = time_utils.is_finite_float(surface_temp_wk_c) and (
            surface_temp_wk_c >= max_surface_temp_c + PVC_IMMEDIATE_DELTA_C - 1e-9
            or self._pvc_ticks >= 2
        )
        if step_ctx.pvc_overtemp_trip:
            step_ctx.reasons[layer2_contracts.ReasonCode.PVC_FLOOR_CAP] = None

        step_ctx.online_zones = [
            zone_key
            for zone_key in zones.CANONICAL_ZONE_KEYS
            if zone_key.manifold_node_id not in telemetry.offline_manifolds
        ]
        if len(step_ctx.online_zones) < len(zones.CANONICAL_ZONE_KEYS):
            step_ctx.reasons[layer2_contracts.ReasonCode.MANIFOLD_OFFLINE] = None

        for zone_key in zones.CANONICAL_ZONE_KEYS:
            if zone_key in step_ctx.online_zones and telemetry.valve_open_by_zone.get(
                zone_key, False
            ):
                step_ctx.open_online_zones.append(zone_key)
                self._valve_opened_mono.setdefault(zone_key, monotonic_s)
            else:
                self._valve_opened_mono.pop(zone_key, None)

        requested_zones: list[zones.ZoneKey] = []
        for zone_key in step_ctx.online_zones:
            zone_intent = intent.zone_intents.get(zone_key)
            if zone_intent is not None and zone_intent.valve_open:
                requested_zones.append(zone_key)
        step_ctx.requested_online_zones = requested_zones

        frost_detected = False
        for zone_key in step_ctx.requested_online_zones:
            air_temp_c = telemetry.t_air_by_zone.get(zone_key)
            zone_intent = intent.zone_intents.get(zone_key)
            air_below_emergency = (
                time_utils.is_finite_float(air_temp_c)
                and air_temp_c < zones.EMERGENCY_MIN_AIR_C
            )
            intent_is_frost = (
                zone_intent is not None
                and zone_intent.kind is layer2_contracts.ValveIntentKind.FROST_GUARD
            )
            if air_below_emergency or intent_is_frost:
                frost_detected = True
                break
        step_ctx.frost_guard_active = frost_detected
        if step_ctx.frost_guard_active:
            step_ctx.reasons[layer2_contracts.ReasonCode.FROST_GUARD] = None

        if time_utils.is_finite_float(telemetry.wp_compressor_freq_hz):
            step_ctx.compressor_freq_hz = float(telemetry.wp_compressor_freq_hz)
        else:
            step_ctx.compressor_freq_hz = 0.0
        return step_ctx

    def _handle_defrost_veto(self, step_ctx: _StepContext) -> bool:
        """Priority-0 defrost veto across all 12 states plus 300 s recovery."""
        if step_ctx.telemetry.wp_defrosting:
            if self._state is not layer2_contracts.ExecutionState.DEFROST_HOLD:
                self._pre_defrost = self._state
                self._defrost_started_mono = step_ctx.monotonic_s
            self._state = layer2_contracts.ExecutionState.DEFROST_HOLD
            self._defrost_ended_mono = None
            step_ctx.reasons[layer2_contracts.ReasonCode.DEFROST_ACTIVE] = None
            return True

        if self._state is not layer2_contracts.ExecutionState.DEFROST_HOLD:
            return False

        if self._defrost_ended_mono is None:
            self._defrost_ended_mono = step_ctx.monotonic_s
        elapsed_recovery_s = step_ctx.monotonic_s - self._defrost_ended_mono
        if elapsed_recovery_s < DEFROST_RECOVERY_S - 1e-9:
            step_ctx.reasons[layer2_contracts.ReasonCode.DEFROST_ACTIVE] = None
            return True

        if (
            self._pre_defrost is layer2_contracts.ExecutionState.START_KICK
            and self._kick_started_mono is not None
            and self._defrost_started_mono is not None
        ):
            defrost_duration_s = max(
                0.0, step_ctx.monotonic_s - self._defrost_started_mono
            )
            self._kick_started_mono += defrost_duration_s

        if self._pre_defrost is not None:
            self._state = self._pre_defrost
        else:
            self._state = layer2_contracts.ExecutionState.IDLE_OFF
        self._pre_defrost = None
        self._defrost_started_mono = None
        return False

    def _step_min_off(self, step_ctx: _StepContext) -> None:
        if step_ctx.telemetry.dhw.threeway_valve == "Tank":
            self._enter_dhw(step_ctx, allow_sec_harvest=False)
        elif self._cooldown_ok(
            step_ctx.monotonic_s, frost_active=step_ctx.frost_guard_active
        ):
            self._state = layer2_contracts.ExecutionState.IDLE_OFF
        else:
            if step_ctx.telemetry.ec_pump_on is not True:
                zones_to_close: Sequence[zones.ZoneKey] = step_ctx.open_online_zones
            else:
                zones_to_close = ()
            self._set_outputs(
                step_ctx,
                z1_mode="off",
                pump=False,
                close_zones=zones_to_close,
            )
            if step_ctx.intent.cv_run_requested or step_ctx.intent.dhw_run_requested:
                step_ctx.reasons[layer2_contracts.ReasonCode.MIN_OFF_COOLDOWN] = None

    def _step_idle_off(self, step_ctx: _StepContext) -> None:
        if step_ctx.telemetry.dhw.threeway_valve == "Tank" or (
            self._can_start_planned_dhw(step_ctx, check_min_off=True)
        ):
            self._enter_dhw(step_ctx, allow_sec_harvest=False)
            return

        if (
            step_ctx.intent.cv_run_requested
            and not step_ctx.pvc_overtemp_trip
            and step_ctx.requested_online_zones
        ):
            if not self._cooldown_ok(
                step_ctx.monotonic_s, frost_active=step_ctx.frost_guard_active
            ):
                step_ctx.reasons[layer2_contracts.ReasonCode.MIN_OFF_COOLDOWN] = None
                self._set_outputs(step_ctx, z1_mode="off", pump=False)
            elif self._preopen_ready(
                step_ctx.requested_online_zones, step_ctx.monotonic_s
            ):
                self._enter_start_kick_or_cv(step_ctx)
            else:
                self._state = layer2_contracts.ExecutionState.VALVE_PREOPEN
                self._set_outputs(
                    step_ctx,
                    z1_mode="off",
                    pump=False,
                    open_zones=step_ctx.requested_online_zones,
                )
            return

        exercise_due = (
            self._last_exercise_utc is None
            or (step_ctx.now_utc - self._last_exercise_utc)
            >= SUMMER_EXERCISE_INTERVAL_S
        )
        if (
            step_ctx.intent.mode.effective_mode is layer2_contracts.SystemMode.ZOMER
            and step_ctx.intent.summer_exercise_requested
            and step_ctx.online_zones
            and exercise_due
        ):
            self._state = layer2_contracts.ExecutionState.SUMMER_EXERCISE
            self._exercise_phase = "preopen"
            self._exercise_phase_mono = step_ctx.monotonic_s
            step_ctx.reasons[layer2_contracts.ReasonCode.SUMMER_EXERCISE] = None
            self._set_outputs(
                step_ctx,
                z1_mode="off",
                pump=False,
                open_zones=step_ctx.online_zones,
            )
            return

        self._dhw_pulse_sent = False
        self._write_eeprom(
            step_ctx,
            "z1_hvac_mode",
            step_ctx.telemetry.wp_z1_hvac_mode,
            "off",
            is_stop_or_safety=True,
        )
        normalized_op_mode = normalize_operating_mode(
            step_ctx.telemetry.wp_operating_mode
        )
        if normalized_op_mode is not None:
            self._write_eeprom(
                step_ctx,
                "operating_mode",
                normalized_op_mode,
                "heat_only",
                is_stop_or_safety=True,
            )
        if step_ctx.telemetry.ec_pump_on is True and step_ctx.open_online_zones:
            self._enter_pump_stop_drain(step_ctx)
        else:
            self._set_outputs(
                step_ctx,
                pump=False,
                close_zones=step_ctx.open_online_zones,
            )

    def _step_valve_preopen(self, step_ctx: _StepContext) -> None:
        if step_ctx.telemetry.dhw.threeway_valve == "Tank" or (
            self._can_start_planned_dhw(step_ctx, check_min_off=True)
        ):
            self._set_outputs(step_ctx, close_zones=step_ctx.open_online_zones)
            self._enter_dhw(step_ctx, allow_sec_harvest=False)
            return

        if (
            not step_ctx.intent.cv_run_requested
            or step_ctx.pvc_overtemp_trip
            or not step_ctx.requested_online_zones
        ):
            self._state = layer2_contracts.ExecutionState.IDLE_OFF
            self._set_outputs(
                step_ctx,
                z1_mode="off",
                pump=False,
                close_zones=step_ctx.open_online_zones,
            )
            return

        if self._preopen_ready(step_ctx.requested_online_zones, step_ctx.monotonic_s):
            self._enter_start_kick_or_cv(step_ctx)
            return

        requested_zone_set = set(step_ctx.requested_online_zones)
        unrequested_open_zones = [
            zone_key
            for zone_key in step_ctx.open_online_zones
            if zone_key not in requested_zone_set
        ]
        self._set_outputs(
            step_ctx,
            z1_mode="off",
            pump=False,
            open_zones=step_ctx.requested_online_zones,
            close_zones=unrequested_open_zones,
        )

    def _step_start_kick(self, step_ctx: _StepContext) -> None:
        if step_ctx.compressor_freq_hz >= 15.0:
            if self._kick_comp_mono is None:
                self._kick_comp_mono = step_ctx.monotonic_s
        else:
            self._kick_comp_mono = None

        timed_out = (
            self._kick_started_mono is not None
            and (step_ctx.monotonic_s - self._kick_started_mono) >= 900.0 - 1e-9
            and step_ctx.compressor_freq_hz < 15.0
        )
        if step_ctx.telemetry.dhw.threeway_valve == "Tank":
            self._enter_dhw(step_ctx, allow_sec_harvest=True)
            return

        active_candidates = list(
            dict.fromkeys(
                [*step_ctx.open_online_zones, *step_ctx.requested_online_zones]
            )
        )
        has_safe_sink = bool(
            self._filter_harvest_valves(step_ctx, active_candidates, check_pvc=False)
        )
        if (
            step_ctx.pvc_overtemp_trip
            or timed_out
            or (
                not step_ctx.intent.cv_run_requested
                and step_ctx.compressor_freq_hz < 15.0
            )
            or not has_safe_sink
        ):
            if timed_out and self._kick_started_mono is not None:
                _LOGGER.warning(
                    "Start-Kick timed out after %.0f s (f_comp=%.1f Hz)",
                    step_ctx.monotonic_s - self._kick_started_mono,
                    step_ctx.compressor_freq_hz,
                )
            self._stop_cv_to_harvest_or_drain(step_ctx)
            return

        if (
            self._kick_comp_mono is not None
            and (step_ctx.monotonic_s - self._kick_comp_mono) >= 120.0 - 1e-9
        ):
            self._state = layer2_contracts.ExecutionState.CV_RUNNING
            self._cv_started_mono = self._kick_comp_mono
            self._kick_comp_mono = None
            self._kick_started_mono = None
            self._comp_stopped_mono = None
            self._drive_cv(step_ctx)
            return

        step_ctx.reasons[layer2_contracts.ReasonCode.START_KICK] = None
        self._drive_cv(step_ctx)
        if self._kick_target_c is not None:
            self._write_z1_target(
                step_ctx,
                self._kick_target_c,
                bypass_min=True,
                is_safety=step_ctx.frost_guard_active,
            )

    def _step_cv_running(self, step_ctx: _StepContext) -> None:
        if self._cv_started_mono is None and step_ctx.compressor_freq_hz >= 15.0:
            self._cv_started_mono = step_ctx.monotonic_s
            self._comp_stopped_mono = None

        min_run_ok = (
            self._cv_started_mono is None
            or (step_ctx.monotonic_s - self._cv_started_mono)
            >= self.options.min_run_s - 1e-9
        )
        active_candidates = list(
            dict.fromkeys(
                [*step_ctx.open_online_zones, *step_ctx.requested_online_zones]
            )
        )
        has_safe_sink = bool(
            self._filter_harvest_valves(step_ctx, active_candidates, check_pvc=False)
        )
        if step_ctx.pvc_overtemp_trip or not has_safe_sink:
            self._stop_cv_to_harvest_or_drain(step_ctx)
            return

        if step_ctx.telemetry.dhw.threeway_valve == "Tank" or (
            min_run_ok and self._can_start_planned_dhw(step_ctx, check_min_off=False)
        ):
            self._enter_dhw(step_ctx, allow_sec_harvest=True)
            return

        if not step_ctx.intent.cv_run_requested and min_run_ok:
            self._stop_cv_to_harvest_or_drain(step_ctx)
            return

        self._drive_cv(step_ctx)
        if step_ctx.telemetry.wp_z1_target_temp_c is not None:
            applied_target_c: int | None = step_ctx.telemetry.wp_z1_target_temp_c
        else:
            applied_target_c = self._last_z1_target_c

        if (
            not step_ctx.intent.cv_run_requested
            and step_ctx.intent.t_sup_target_c is None
            and applied_target_c is not None
        ):
            target_supply_c = applied_target_c
        else:
            target_supply_c = self._resolve_goal_c(step_ctx.intent)

        if applied_target_c is None or target_supply_c >= applied_target_c:
            self._kick_stepdown = False
            if applied_target_c is None or target_supply_c > applied_target_c:
                self._write_z1_target(
                    step_ctx,
                    target_supply_c,
                    is_safety=step_ctx.frost_guard_active,
                )
            return

        step_down_ready = (
            self._step_down_mono is None
            or (step_ctx.monotonic_s - self._step_down_mono) >= 300.0 - 1e-9
        )
        if (
            time_utils.is_finite_float(step_ctx.telemetry.wp_outlet_temp_c)
            and step_ctx.telemetry.wp_outlet_temp_c <= applied_target_c + 0.50 + 1e-9
            and step_down_ready
        ):
            next_target_c = max(self.options.t_sup_min_c, applied_target_c - 1)
            if self._write_z1_target(
                step_ctx, next_target_c, bypass_min=self._kick_stepdown
            ):
                self._step_down_mono = step_ctx.monotonic_s
                if self._kick_stepdown and next_target_c <= target_supply_c:
                    self._kick_stepdown = False

    def _step_dhw_running(self, step_ctx: _StepContext) -> None:
        if step_ctx.telemetry.dhw.threeway_valve == "Tank":
            self._dhw_seen_tank = True
        self._dhw_comp_ran = self._dhw_comp_ran or step_ctx.compressor_freq_hz >= 15.0

        if self._sec_harvest:
            harvest_zones = self._filter_harvest_valves(
                step_ctx, step_ctx.open_online_zones
            )
            if not self._harvest_ok(step_ctx, harvest_zones, debounce=True):
                self._clear_transient()
                self._sec_drain_mono = step_ctx.monotonic_s
                step_ctx.follow_up_s = PUMP_STOP_DRAIN_S
                self._set_outputs(step_ctx, pump=False)
            else:
                step_ctx.reasons[layer2_contracts.ReasonCode.BUFFER_HARVEST] = None
                self._apply_valves_while_pump_on(step_ctx, harvest_zones)
                self._set_outputs(step_ctx, pump=True)
        elif self._sec_drain_mono is not None:
            self._drain_done(step_ctx, secondary=True)

        if step_ctx.telemetry.dhw.threeway_valve == "Room" and (
            self._dhw_seen_tank or not step_ctx.intent.dhw_run_requested
        ):
            completed_via_tank = self._dhw_seen_tank
            compressor_ran_during_dhw = self._dhw_comp_ran
            self._dhw_seen_tank = False
            self._dhw_comp_ran = False
            self._dhw_pulse_sent = False
            if completed_via_tank:
                self._dhw_completed_intent_utc = step_ctx.intent.generated_utc

            self._write_eeprom(
                step_ctx,
                "operating_mode",
                normalize_operating_mode(step_ctx.telemetry.wp_operating_mode),
                "heat_only",
                is_stop_or_safety=True,
            )
            if compressor_ran_during_dhw:
                self._comp_stopped_mono = step_ctx.monotonic_s

            if self._sec_harvest:
                self._sec_harvest = False
                self._state = layer2_contracts.ExecutionState.BUFFER_HARVEST
            elif (
                self._sec_drain_mono is not None
                or step_ctx.telemetry.ec_pump_on is True
            ):
                if self._sec_drain_mono is not None:
                    drain_start_mono_s = self._sec_drain_mono
                else:
                    drain_start_mono_s = step_ctx.monotonic_s
                self._sec_drain_mono = None
                self._state = layer2_contracts.ExecutionState.PUMP_STOP_DRAIN
                self._pump_stop_mono = drain_start_mono_s
                elapsed_drain_s = step_ctx.monotonic_s - drain_start_mono_s
                step_ctx.follow_up_s = _drain_follow_up_s(elapsed_drain_s)
                self._set_outputs(step_ctx, pump=False)
            elif compressor_ran_during_dhw and not self._cooldown_ok(
                step_ctx.monotonic_s, frost_active=False
            ):
                self._state = layer2_contracts.ExecutionState.MIN_OFF_COOLDOWN
            else:
                self._state = layer2_contracts.ExecutionState.IDLE_OFF
            return

        step_ctx.reasons[layer2_contracts.ReasonCode.DHW_ACTIVE] = None
        self._set_outputs(step_ctx, z1_mode="off")
        self._activate_dhw(step_ctx)

    def _step_buffer_harvest(self, step_ctx: _StepContext) -> None:
        cv_ready = (
            step_ctx.intent.cv_run_requested
            and not step_ctx.pvc_overtemp_trip
            and bool(step_ctx.requested_online_zones)
            and self._cooldown_ok(
                step_ctx.monotonic_s, frost_active=step_ctx.frost_guard_active
            )
        )
        if step_ctx.telemetry.dhw.threeway_valve == "Tank" or (
            self._can_start_planned_dhw(step_ctx, check_min_off=True)
        ):
            self._sec_harvest = True
            if self._harvest_started_mono is None:
                self._harvest_started_mono = step_ctx.monotonic_s
            self._enter_dhw(step_ctx, allow_sec_harvest=False, preserve_harvest=True)
            return

        if (
            cv_ready
            and self._preopen_ready(
                step_ctx.requested_online_zones, step_ctx.monotonic_s
            )
            and self._enter_start_kick_or_cv(step_ctx)
        ):
            return

        harvest_zones = self._filter_harvest_valves(
            step_ctx, step_ctx.open_online_zones
        )
        if not self._harvest_ok(step_ctx, harvest_zones, debounce=True):
            self._enter_pump_stop_drain(step_ctx)
            return

        if step_ctx.intent.cv_run_requested and not self._cooldown_ok(
            step_ctx.monotonic_s, frost_active=step_ctx.frost_guard_active
        ):
            step_ctx.reasons[layer2_contracts.ReasonCode.MIN_OFF_COOLDOWN] = None
        step_ctx.reasons[layer2_contracts.ReasonCode.BUFFER_HARVEST] = None
        if cv_ready:
            target_valves = list(
                dict.fromkeys([*harvest_zones, *step_ctx.requested_online_zones])
            )
        else:
            target_valves = harvest_zones
        self._apply_valves_while_pump_on(step_ctx, target_valves)
        self._set_outputs(step_ctx, z1_mode="off", pump=True)

    def _step_summer_exercise(self, step_ctx: _StepContext) -> None:
        if self._exercise_phase is None:
            self._exercise_phase = "preopen"
            self._exercise_phase_mono = step_ctx.monotonic_s
        if self._exercise_phase_mono is not None:
            phase_start_mono_s = self._exercise_phase_mono
        else:
            phase_start_mono_s = step_ctx.monotonic_s
        elapsed_s = step_ctx.monotonic_s - phase_start_mono_s
        in_summer_mode = (
            step_ctx.intent.mode.effective_mode is layer2_contracts.SystemMode.ZOMER
            and bool(step_ctx.online_zones)
        )
        step_ctx.reasons[layer2_contracts.ReasonCode.SUMMER_EXERCISE] = None

        if self._exercise_phase == "preopen" and not in_summer_mode:
            self._state = layer2_contracts.ExecutionState.IDLE_OFF
            self._exercise_phase = None
            self._exercise_phase_mono = None
            self._set_outputs(
                step_ctx,
                pump=False,
                close_zones=step_ctx.open_online_zones,
            )
            return

        if self._exercise_phase == "preopen":
            start_pump_now = elapsed_s >= 240.0 - 1e-9
            if start_pump_now:
                self._exercise_phase = "pump"
                self._exercise_phase_mono = step_ctx.monotonic_s
            self._set_outputs(
                step_ctx,
                z1_mode="off",
                pump=start_pump_now,
                open_zones=step_ctx.online_zones,
            )
            return

        if elapsed_s >= 300.0 - 1e-9 or not in_summer_mode:
            if elapsed_s >= 300.0 - 1e-9:
                self._last_exercise_utc = step_ctx.now_utc
            self._enter_pump_stop_drain(step_ctx)
            return

        self._set_outputs(
            step_ctx,
            z1_mode="off",
            pump=True,
            open_zones=step_ctx.online_zones,
        )

    def _stop_cv_to_harvest_or_drain(self, step_ctx: _StepContext) -> None:
        """Stops CV or Start-Kick safely into buffer harvesting or drain."""
        self._set_outputs(step_ctx, z1_mode="off", safety=True)
        self._comp_stopped_mono = step_ctx.monotonic_s
        self._clear_transient()
        harvest_zones = self._filter_harvest_valves(
            step_ctx, step_ctx.open_online_zones
        )
        if self._harvest_ok(step_ctx, harvest_zones):
            self._state = layer2_contracts.ExecutionState.BUFFER_HARVEST
            self._harvest_started_mono = step_ctx.monotonic_s
            self._apply_valves_while_pump_on(step_ctx, harvest_zones)
            self._set_outputs(step_ctx, pump=True)
        else:
            self._enter_pump_stop_drain(step_ctx)

    def _enter_dhw(
        self,
        step_ctx: _StepContext,
        *,
        allow_sec_harvest: bool,
        preserve_harvest: bool = False,
    ) -> None:
        """Enters `DHW_RUNNING` with optional parallel buffer harvesting."""
        self._state = layer2_contracts.ExecutionState.DHW_RUNNING
        self._dhw_comp_ran = step_ctx.compressor_freq_hz >= 15.0
        self._dhw_pulse_sent = False
        self._dhw_seen_tank = step_ctx.telemetry.dhw.threeway_valve == "Tank"
        step_ctx.reasons[layer2_contracts.ReasonCode.DHW_ACTIVE] = None
        if not preserve_harvest:
            self._clear_transient()
        self._set_outputs(step_ctx, z1_mode="off")
        self._activate_dhw(step_ctx)

        if allow_sec_harvest and self._harvest_ok(
            step_ctx,
            self._filter_harvest_valves(step_ctx, step_ctx.open_online_zones),
        ):
            self._sec_harvest = True
            self._harvest_started_mono = step_ctx.monotonic_s
        elif allow_sec_harvest and step_ctx.telemetry.ec_pump_on is True:
            self._sec_drain_mono = step_ctx.monotonic_s
            step_ctx.follow_up_s = PUMP_STOP_DRAIN_S
            self._set_outputs(step_ctx, pump=False)

    def _enter_start_kick_or_cv(self, step_ctx: _StepContext) -> bool:
        if not self._write_eeprom(
            step_ctx,
            "z1_hvac_mode",
            step_ctx.telemetry.wp_z1_hvac_mode,
            "heat",
            is_stop_or_safety=step_ctx.frost_guard_active,
        ):
            return False

        target_supply_c = self._resolve_goal_c(step_ctx.intent)
        if time_utils.is_finite_float(step_ctx.telemetry.wp_inlet_temp_c):
            inlet_temp_c: float | None = float(step_ctx.telemetry.wp_inlet_temp_c)
        elif time_utils.is_finite_float(
            step_ctx.telemetry.t_buf_bot_raw_c
        ) and time_utils.is_finite_float(step_ctx.buffer_offsets.buf_bot_offset_c):
            inlet_temp_c = float(step_ctx.telemetry.t_buf_bot_raw_c) + float(
                step_ctx.buffer_offsets.buf_bot_offset_c
            )
        else:
            inlet_temp_c = None

        self._apply_valves_while_pump_on(step_ctx, step_ctx.requested_online_zones)
        self._set_outputs(step_ctx, pump=True)
        self._clear_transient()

        if (
            step_ctx.compressor_freq_hz < 15.0
            and inlet_temp_c is not None
            and inlet_temp_c > target_supply_c - 3.0
        ):
            initial_target_c = compute_start_kick_target_c(
                target_supply_c,
                inlet_temp_c,
                self.options.t_sup_min_c,
                self.options.t_sup_max_c,
            )
            self._state = layer2_contracts.ExecutionState.START_KICK
            self._kick_started_mono = step_ctx.monotonic_s
            self._kick_target_c = initial_target_c
            self._kick_stepdown = initial_target_c > target_supply_c
        else:
            self._state = layer2_contracts.ExecutionState.CV_RUNNING
            initial_target_c = target_supply_c
            if step_ctx.compressor_freq_hz >= 15.0:
                self._cv_started_mono = step_ctx.monotonic_s

        self._write_z1_target(
            step_ctx,
            initial_target_c,
            bypass_min=True,
            is_safety=step_ctx.frost_guard_active,
        )
        return True

    def _enter_pump_stop_drain(self, step_ctx: _StepContext) -> None:
        self._clear_transient()
        self._state = layer2_contracts.ExecutionState.PUMP_STOP_DRAIN
        self._pump_stop_mono = step_ctx.monotonic_s
        step_ctx.follow_up_s = PUMP_STOP_DRAIN_S
        self._set_outputs(step_ctx, pump=False)

    def _drain_done(self, step_ctx: _StepContext, *, secondary: bool) -> bool:
        start_mono_s = self._sec_drain_mono if secondary else self._pump_stop_mono

        if start_mono_s is None:
            start_mono_s = step_ctx.monotonic_s
            if secondary:
                self._sec_drain_mono = start_mono_s
            else:
                self._pump_stop_mono = start_mono_s

        elapsed_s = step_ctx.monotonic_s - start_mono_s
        if elapsed_s >= PUMP_STOP_DRAIN_S - 1e-9 and (
            step_ctx.telemetry.ec_pump_on is False
            or elapsed_s >= PUMP_STOP_DRAIN_MAX_WAIT_S - 1e-9
        ):
            if secondary:
                self._sec_drain_mono = None
            else:
                self._pump_stop_mono = None
            self._set_outputs(step_ctx, close_zones=step_ctx.open_online_zones)
            return True

        self._set_outputs(step_ctx, pump=False)
        step_ctx.follow_up_s = _drain_follow_up_s(elapsed_s)
        return False

    def _drive_cv(self, step_ctx: _StepContext) -> None:
        if step_ctx.requested_online_zones:
            self._apply_valves_while_pump_on(step_ctx, step_ctx.requested_online_zones)
        self._set_outputs(
            step_ctx,
            z1_mode="heat",
            pump=True,
            safety=step_ctx.frost_guard_active,
        )

    def _activate_dhw(self, step_ctx: _StepContext) -> None:
        if not step_ctx.intent.dhw_run_requested:
            return
        if step_ctx.intent.mode.effective_mode is layer2_contracts.SystemMode.ZOMER:
            desired_mode: layer2_contracts.DhwOperatingModeIntent = "dhw_only"
        else:
            desired_mode = "heat_dhw"
        self._write_eeprom(
            step_ctx,
            "operating_mode",
            normalize_operating_mode(step_ctx.telemetry.wp_operating_mode),
            desired_mode,
        )
        if step_ctx.intent.dhw_force_pulse and not self._dhw_pulse_sent:
            step_ctx.force_dhw_pulse = True
            self._dhw_pulse_sent = True

    def _resolve_goal_c(self, intent: layer2_contracts.ControlIntent) -> int:
        if intent.t_sup_target_c is not None:
            raw_goal_c = round(intent.t_sup_target_c)
        else:
            raw_goal_c = self.options.watchdog_fallback_t_sup_c
        return max(
            self.options.t_sup_min_c,
            min(self.options.t_sup_max_c, int(raw_goal_c)),
        )

    def _write_eeprom(
        self,
        step_ctx: _StepContext,
        step_attr: str,
        current_value: object,
        desired_value: object,
        *,
        is_stop_or_safety: bool = False,
    ) -> bool:
        """Checks 40/24h EEPROM cap; stop and safety commands are exempt."""
        if getattr(step_ctx, step_attr) == desired_value:
            return True
        if current_value == desired_value:
            return True
        if (
            not is_stop_or_safety
            and len(self._eeprom_ts) >= self.options.eeprom_daily_cap
        ):
            _LOGGER.warning(
                "EEPROM 24h cap (%d) blocked write %s=%s",
                self.options.eeprom_daily_cap,
                step_attr,
                desired_value,
            )
            return False

        self._eeprom_ts.append(step_ctx.now_utc)
        bucket = _eeprom_step_bucket(step_attr, desired_value)
        self._rollback_eeprom_added[bucket] = (
            self._rollback_eeprom_added.get(bucket, 0) + 1
        )
        setattr(step_ctx, step_attr, desired_value)
        return True

    def _write_z1_target(
        self,
        step_ctx: _StepContext,
        desired_target_c: int,
        *,
        bypass_min: bool = False,
        is_safety: bool = False,
    ) -> bool:
        clamped_target_c = max(
            self.options.t_sup_min_c,
            min(self.options.t_sup_max_c, desired_target_c),
        )
        if step_ctx.telemetry.wp_z1_target_temp_c == clamped_target_c:
            return True
        throttled = (
            not bypass_min
            and not is_safety
            and self._last_z1_write_mono is not None
            and (step_ctx.monotonic_s - self._last_z1_write_mono)
            < self.options.eeprom_min_interval_s
        )
        if throttled:
            return False
        wrote = self._write_eeprom(
            step_ctx,
            "z1_target_c",
            step_ctx.telemetry.wp_z1_target_temp_c,
            clamped_target_c,
            is_stop_or_safety=is_safety,
        )
        if wrote:
            self._last_z1_write_mono = step_ctx.monotonic_s
            self._last_z1_target_c = clamped_target_c
            self._rollback_z1_target_attempted = True
        return wrote

    def _set_outputs(
        self,
        step_ctx: _StepContext,
        *,
        z1_mode: Literal["heat", "off"] | None = None,
        pump: bool | None = None,
        open_zones: Sequence[zones.ZoneKey] = (),
        close_zones: Sequence[zones.ZoneKey] = (),
        safety: bool = False,
    ) -> None:
        valve_updates = ((open_zones, True), (close_zones, False))
        for zone_list, desired_open in valve_updates:
            for zone_key in zone_list:
                if zone_key.manifold_node_id in step_ctx.telemetry.offline_manifolds:
                    continue
                is_currently_open = bool(
                    step_ctx.telemetry.valve_open_by_zone.get(zone_key, False)
                )
                if is_currently_open is not desired_open:
                    step_ctx.valve_commands[zone_key] = desired_open
                if desired_open:
                    self._valve_opened_mono.setdefault(zone_key, step_ctx.monotonic_s)
                else:
                    self._valve_opened_mono.pop(zone_key, None)

        if pump is not None and step_ctx.telemetry.ec_pump_on is not pump:
            step_ctx.ec_pump_on = pump
        if z1_mode is not None:
            self._write_eeprom(
                step_ctx,
                "z1_hvac_mode",
                step_ctx.telemetry.wp_z1_hvac_mode,
                z1_mode,
                is_stop_or_safety=(z1_mode == "off" or safety),
            )

    def _apply_valves_while_pump_on(
        self,
        step_ctx: _StepContext,
        desired_open: Sequence[zones.ZoneKey],
    ) -> None:
        """Applies valve updates while preserving `>= 228 s` wax-valve overlap."""
        self._set_outputs(step_ctx, open_zones=desired_open)
        held_open_zone: zones.ZoneKey | None = None
        if (
            not self._preopen_ready(desired_open, step_ctx.monotonic_s)
            and step_ctx.open_online_zones
        ):
            wk_eligible = (
                not step_ctx.pvc_overtemp_trip
                and zones.ZoneKey.WK in step_ctx.open_online_zones
                and self._preopen_ready((zones.ZoneKey.WK,), step_ctx.monotonic_s)
            )
            if wk_eligible:
                held_open_zone = zones.ZoneKey.WK
            else:
                eligible_open = [
                    zone_key
                    for zone_key in step_ctx.open_online_zones
                    if not (step_ctx.pvc_overtemp_trip and zone_key is zones.ZoneKey.WK)
                ]
                preopened_eligible = [
                    zone_key
                    for zone_key in eligible_open
                    if self._preopen_ready((zone_key,), step_ctx.monotonic_s)
                ]
                fallback_pool = preopened_eligible or eligible_open
                if fallback_pool:
                    held_open_zone = min(
                        fallback_pool,
                        key=lambda zone_key: self._valve_opened_mono.get(
                            zone_key, step_ctx.monotonic_s
                        ),
                    )
        desired_set = set(desired_open)
        zones_to_close = [
            zone_key
            for zone_key in step_ctx.open_online_zones
            if zone_key not in desired_set and zone_key is not held_open_zone
        ]
        self._set_outputs(step_ctx, close_zones=zones_to_close)

    def _can_start_planned_dhw(
        self, step_ctx: _StepContext, *, check_min_off: bool
    ) -> bool:
        if (
            not step_ctx.intent.dhw_run_requested
            or step_ctx.defer_planned_dhw
            or step_ctx.telemetry.dhw.sonoff_heater_on is True
            or self._dhw_completed_intent_utc == step_ctx.intent.generated_utc
        ):
            return False
        if check_min_off and not self._cooldown_ok(
            step_ctx.monotonic_s, frost_active=False
        ):
            step_ctx.reasons[layer2_contracts.ReasonCode.MIN_OFF_COOLDOWN] = None
            return False
        return True

    def _filter_harvest_valves(
        self,
        step_ctx: _StepContext,
        candidates: Sequence[zones.ZoneKey],
        *,
        check_pvc: bool = True,
    ) -> list[zones.ZoneKey]:
        def _is_safe_harvest_zone(zone_key: zones.ZoneKey) -> bool:
            if zone_key.manifold_node_id in step_ctx.telemetry.offline_manifolds:
                return False
            if (
                check_pvc
                and zone_key is zones.ZoneKey.WK
                and time_utils.is_finite_float(step_ctx.telemetry.t_surface_wk_c)
                and step_ctx.telemetry.t_surface_wk_c > self.options.max_surface_temp_c
            ):
                return False
            zone_profile = self.options.zone_profiles.get(zone_key)
            zone_intent = step_ctx.intent.zone_intents.get(zone_key)
            reference_setpoints_c: list[float] = []
            if zone_profile is not None:
                reference_setpoints_c.append(zone_profile.comfort_temp_c)
            if zone_intent is not None and zone_intent.t_set_display_c is not None:
                reference_setpoints_c.append(zone_intent.t_set_display_c)
            air_temp_c = step_ctx.telemetry.t_air_by_zone.get(zone_key)
            return not (
                time_utils.is_finite_float(air_temp_c)
                and reference_setpoints_c
                and air_temp_c >= max(reference_setpoints_c) + 1.5
            )

        return [zone_key for zone_key in candidates if _is_safe_harvest_zone(zone_key)]

    def _harvest_ok(
        self,
        step_ctx: _StepContext,
        harvest_zones: Sequence[zones.ZoneKey],
        *,
        debounce: bool = False,
    ) -> bool:
        if (
            debounce
            and self._harvest_started_mono is not None
            and (step_ctx.monotonic_s - self._harvest_started_mono)
            >= BUFFER_HARVEST_MAX_S - 1e-9
        ):
            return False
        if step_ctx.pvc_overtemp_trip and not self._preopen_ready(
            [
                zone_key
                for zone_key in harvest_zones
                if zone_key is not zones.ZoneKey.WK
            ],
            step_ctx.monotonic_s,
        ):
            return False
        if not (
            step_ctx.intent.buffer_harvesting_allowed
            and harvest_zones
            and time_utils.is_finite_float(step_ctx.telemetry.t_buf_top_raw_c)
            and time_utils.is_finite_float(step_ctx.buffer_offsets.buf_top_offset_c)
        ):
            return False
        floor_ref_temp_c = compute_buffer_floor_ref_c(
            harvest_zones, step_ctx.telemetry, step_ctx.flow_rates_l_min
        )
        if floor_ref_temp_c is None:
            return False

        calibrated_buffer_top_c = float(step_ctx.telemetry.t_buf_top_raw_c) + float(
            step_ctx.buffer_offsets.buf_top_offset_c
        )
        if calibrated_buffer_top_c > (
            floor_ref_temp_c + BUFFER_HARVEST_MARGIN_C + 1e-9
        ):
            self._harvest_low_mono = None
            return True
        if not debounce:
            return False
        if self._harvest_low_mono is None:
            self._harvest_low_mono = step_ctx.monotonic_s
        return (step_ctx.monotonic_s - self._harvest_low_mono) < 60.0 - 1e-9

    def _cooldown_ok(self, monotonic_s: float, *, frost_active: bool) -> bool:
        if frost_active or self._comp_stopped_mono is None:
            return True
        return (monotonic_s - self._comp_stopped_mono) >= self.options.min_off_s - 1e-9

    def _preopen_ready(
        self, zone_keys: Sequence[zones.ZoneKey], monotonic_s: float
    ) -> bool:
        return any(
            zone_key in self._valve_opened_mono
            and (monotonic_s - self._valve_opened_mono[zone_key])
            >= VALVE_PREOPEN_S - 1e-9
            for zone_key in zone_keys
        )

    def _finalize_plan(
        self, step_ctx: _StepContext
    ) -> layer2_contracts.ActuatorStepPlan:
        telemetry = step_ctx.telemetry
        eeprom_writes_24h = len(self._eeprom_ts)
        eeprom_daily_cap = self.options.eeprom_daily_cap
        if step_ctx.z1_hvac_mode is not None:
            desired_z1_mode: Literal["heat", "off"] | None = step_ctx.z1_hvac_mode
        elif telemetry.wp_z1_hvac_mode == "heat":
            desired_z1_mode = "heat"
        elif telemetry.wp_z1_hvac_mode == "off":
            desired_z1_mode = "off"
        else:
            desired_z1_mode = None

        if step_ctx.z1_target_c is not None:
            desired_z1_target_c: int | None = step_ctx.z1_target_c
        else:
            desired_z1_target_c = telemetry.wp_z1_target_temp_c

        if step_ctx.operating_mode is not None:
            desired_operating_mode: layer2_contracts.DhwOperatingModeIntent | None = (
                step_ctx.operating_mode
            )
        else:
            desired_operating_mode = normalize_operating_mode(
                telemetry.wp_operating_mode
            )

        if step_ctx.dhw_target_c is not None:
            desired_dhw_target_c: float | None = float(step_ctx.dhw_target_c)
        else:
            desired_dhw_target_c = telemetry.dhw.heishamon_dhw_target_c

        if step_ctx.ec_pump_on is not None:
            desired_ec_pump_on = step_ctx.ec_pump_on
        else:
            desired_ec_pump_on = bool(telemetry.ec_pump_on)

        desired = layer2_contracts.DesiredActuatorState(
            wp_z1_mode=desired_z1_mode,
            wp_z1_target_c=desired_z1_target_c,
            wp_operating_mode=desired_operating_mode,
            wp_force_dhw=step_ctx.force_dhw_pulse,
            wp_dhw_target_c=desired_dhw_target_c,
            ec_pump_on=desired_ec_pump_on,
            valve_open_by_zone={
                zone_key: step_ctx.valve_commands.get(
                    zone_key,
                    bool(telemetry.valve_open_by_zone.get(zone_key, False)),
                )
                for zone_key in zones.CANONICAL_ZONE_KEYS
            },
            sonoff_heater_on=bool(telemetry.dhw.sonoff_heater_on),
            mhi_ac=None,
        )
        warning_threshold = max(1, int(eeprom_daily_cap * EEPROM_WARNING_RATIO))
        return layer2_contracts.ActuatorStepPlan(
            fsm_state=self._state,
            desired=desired,
            wp_z1_mode_cmd=step_ctx.z1_hvac_mode,
            wp_z1_target_cmd=step_ctx.z1_target_c,
            wp_operating_mode_cmd=step_ctx.operating_mode,
            wp_force_dhw_cmd=step_ctx.force_dhw_pulse,
            wp_dhw_target_cmd=step_ctx.dhw_target_c,
            ec_pump_cmd=step_ctx.ec_pump_on,
            valve_cmds=dict(step_ctx.valve_commands),
            follow_up_delay_s=step_ctx.follow_up_s,
            eeprom_writes_24h=eeprom_writes_24h,
            eeprom_cap_hit=eeprom_writes_24h >= eeprom_daily_cap,
            eeprom_warning=eeprom_writes_24h >= warning_threshold,
            heating_mode_mismatch=step_ctx.heating_mode_mismatch,
            reasons=tuple(step_ctx.reasons),
        )


__all__ = [
    "BUFFER_HARVEST_MARGIN_C",
    "BUFFER_HARVEST_MAX_S",
    "DEFROST_RECOVERY_S",
    "EEPROM_WARNING_RATIO",
    "EEPROM_WINDOW_S",
    "PUMP_STOP_DRAIN_MAX_WAIT_S",
    "PUMP_STOP_DRAIN_S",
    "PVC_IMMEDIATE_DELTA_C",
    "SUMMER_EXERCISE_INTERVAL_S",
    "VALVE_PREOPEN_S",
    "HpExecutionFSM",
    "compute_buffer_floor_ref_c",
    "compute_start_kick_target_c",
    "normalize_operating_mode",
    "reconstruct_max_guard_mono",
    "reconstruct_min_guard_mono",
]
