"""Pure-Python 12-state heat-pump, valve, and EC-pump execution FSM.

Owns Panasonic T-CAP direct flow-temperature control, wax-valve pre-open
sequencing (`228 s` lead time), EC secondary pump control, and 200 L buffer
harvesting. Pure Python (`"requirements": []`) with zero `homeassistant.*`,
`numpy`, `scipy`, `zoh_kalman`, `hydraulics`, or `domain/twin/engine.py` imports.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Literal

from .. import contracts, primitives, zones
from ..control_contracts import (
    ActuatorStepPlan,
    ControlIntent,
    DesiredActuatorState,
    DhwOperatingModeIntent,
    ExecutionPersistenceState,
    ExecutionState,
    ExecutionTelemetry,
    ReasonCode,
    SystemMode,
    UserPlannerOptions,
    ValveIntentKind,
)
from ..twin import priors
from . import hp_guards
from .hp_guards import (
    TEMP_EPS_C,
    BufferHarvestGuard,
    EepromBudget,
    FsmRollbackSnapshot,
    elapsed_at_least,
)

_LOGGER = logging.getLogger(__name__)

VALVE_PREOPEN_S: float = priors.WAX_VALVE_OPEN_TIME_S
PUMP_STOP_DRAIN_S: float = 5.0
PUMP_STOP_DRAIN_MAX_WAIT_S: float = 10.0
PUMP_STOP_DRAIN_RETRY_S: float = 2.0
DEFROST_RECOVERY_S: float = 300.0
PVC_IMMEDIATE_DELTA_C: float = 0.1
SUMMER_EXERCISE_INTERVAL_S: int = primitives.SUMMER_EXERCISE_INTERVAL_S
COMPRESSOR_RUNNING_HZ: float = 15.0
START_KICK_TIMEOUT_S: float = 900.0
START_KICK_CONFIRM_S: float = 120.0
START_KICK_INLET_MARGIN_C: float = 3.0
STEP_DOWN_INTERVAL_S: float = 300.0
STEP_DOWN_OUTLET_MARGIN_C: float = 0.50
SUMMER_EXERCISE_PREOPEN_S: float = 240.0
SUMMER_EXERCISE_PUMP_S: float = 300.0
RESTORE_HARVEST_BACKDATE_S: float = 60.0


def _drain_follow_up_s(now_mono: float, drain_start_mono: float) -> float:
    """Computes follow-up delay during pump-stop drain (`2.0 s` retry >= 5 s)."""
    elapsed_s = now_mono - drain_start_mono
    if elapsed_at_least(now_mono, drain_start_mono, PUMP_STOP_DRAIN_S):
        return min(
            PUMP_STOP_DRAIN_RETRY_S, max(0.0, PUMP_STOP_DRAIN_MAX_WAIT_S - elapsed_s)
        )
    return max(0.5, PUMP_STOP_DRAIN_S - elapsed_s)


@dataclass(slots=True)
class _StepContext:
    """Per-tick working scratchpad for `HpExecutionFSM.step`."""

    intent: ControlIntent
    telemetry: ExecutionTelemetry
    now_utc: int
    monotonic_s: float
    buffer_offsets: contracts.BufferSensorOffsets
    defer_planned_dhw: bool
    flow_rates_l_min: Mapping[str, float] | None
    z1_hvac_mode: Literal["heat", "off"] | None = None
    z1_target_c: int | None = None
    operating_mode: DhwOperatingModeIntent | None = None
    dhw_target_c: int | None = None
    ec_pump_on: bool | None = None
    follow_up_s: float | None = None
    open_online_zones: list[zones.ZoneKey] = field(default_factory=list)
    requested_online_zones: list[zones.ZoneKey] = field(default_factory=list)
    online_zones: list[zones.ZoneKey] = field(default_factory=list)
    valve_commands: dict[zones.ZoneKey, bool] = field(default_factory=dict)
    reasons: list[ReasonCode] = field(default_factory=list)
    compressor_freq_hz: float = 0.0
    frost_guard_active: bool = False
    pvc_overtemp_trip: bool = False
    force_dhw_pulse: bool = False
    heating_mode_mismatch: bool = False

    def add_reason(self, reason: ReasonCode) -> None:
        if reason not in self.reasons:
            self.reasons.append(reason)


class HpExecutionFSM:
    """Deterministic 12-state execution FSM for Panasonic T-CAP, valves & pump."""

    def __init__(self, options: UserPlannerOptions | None = None) -> None:
        self.options: UserPlannerOptions = options or UserPlannerOptions()
        self._state: ExecutionState = ExecutionState.IDLE_OFF
        self._pre_defrost: ExecutionState | None = None
        self._pvc_ticks: int = 0
        self._kick_target_c: int | None = None
        self._kick_stepdown: bool = False
        self._last_z1_target_c: int | None = None
        self._last_exercise_utc: int | None = None
        self._exercise_phase: Literal["preopen", "pump"] | None = None
        self._last_clock: tuple[float, int] | None = None
        self._dhw_comp_ran: bool = False
        self._dhw_pulse_sent: bool = False
        self._dhw_seen_tank: bool = False
        self._dhw_just_completed: bool = False
        self._dhw_completed_intent_utc: int | None = None

        self._cv_started_mono: float | None = None
        self._comp_stopped_mono: float | None = None
        self._defrost_started_mono: float | None = None
        self._defrost_ended_mono: float | None = None
        self._last_z1_write_mono: float | None = None
        self._step_down_mono: float | None = None
        self._kick_started_mono: float | None = None
        self._kick_comp_mono: float | None = None
        self._sec_drain_mono: float | None = None
        self._pump_stop_mono: float | None = None
        self._exercise_phase_mono: float | None = None

        self._valve_opened_mono: dict[zones.ZoneKey, float] = {}
        self._eeprom: EepromBudget = EepromBudget()
        self._harvest: BufferHarvestGuard = BufferHarvestGuard()
        self._rollback: FsmRollbackSnapshot = FsmRollbackSnapshot()

    @property
    def state(self) -> ExecutionState:
        """Current 12-state execution FSM state."""
        return self._state

    @property
    def secondary_harvest_active(self) -> bool:
        """True while secondary buffer harvesting runs alongside DHW."""
        return self._harvest.secondary_active

    @property
    def dhw_seen_tank(self) -> bool:
        """True once the 3-way valve has been observed in `'Tank'` during DHW."""
        return self._dhw_seen_tank

    @property
    def dhw_just_completed(self) -> bool:
        """True iff the most recent `step()` finished DHW after seeing `'Tank'`."""
        return self._dhw_just_completed

    def update_options(self, options: UserPlannerOptions) -> None:
        """Updates active user planner options."""
        self.options = options

    def _clear_transient(self) -> None:
        self._cv_started_mono = None
        self._kick_started_mono = None
        self._kick_comp_mono = None
        self._sec_drain_mono = None
        self._pump_stop_mono = None
        self._exercise_phase_mono = None
        self._kick_target_c = None
        self._exercise_phase = None
        self._kick_stepdown = False
        self._harvest.reset()

    def _begin_tick_rollback(self, now_utc: int | None) -> None:
        self._eeprom.begin_tick(now_utc)
        self._rollback = FsmRollbackSnapshot(
            z1_write_mono=self._last_z1_write_mono,
            z1_target_c=self._last_z1_target_c,
            step_down_mono=self._step_down_mono,
            kick_stepdown=self._kick_stepdown,
            pulse_sent_before=self._dhw_pulse_sent,
        )

    def rollback_failed_steps(self, failed_steps: frozenset[str]) -> None:
        """Rolls back EEPROM counts, Z1 throttle, and DHW pulse on dispatch failure."""
        if not failed_steps:
            return
        if "dhw_start" in failed_steps and not self._rollback.pulse_sent_before:
            self._dhw_pulse_sent = False
        self._eeprom.rollback(failed_steps)
        if "z1_heat" in failed_steps and self._rollback.z1_target_attempted:
            self._last_z1_write_mono = self._rollback.z1_write_mono
            self._last_z1_target_c = self._rollback.z1_target_c
            self._step_down_mono = self._rollback.step_down_mono
            self._kick_stepdown = self._rollback.kick_stepdown
            self._rollback.z1_target_attempted = False

    def restore_from_persistence(
        self,
        persisted: ExecutionPersistenceState,
        utc_now: int,
        mono_now: float,
        live_telemetry: ExecutionTelemetry | None = None,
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
        self._dhw_just_completed = False
        self._dhw_completed_intent_utc = None
        self._step_down_mono = None

        self._cv_started_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.run_started_utc, utc_now, mono_now
        )
        self._comp_stopped_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.run_stopped_utc, utc_now, mono_now
        )
        self._defrost_ended_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.defrost_ended_utc, utc_now, mono_now
        )
        self._last_z1_write_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.last_z1_write_utc, utc_now, mono_now
        )
        self._harvest.restore(persisted.harvest_started_utc, utc_now, mono_now)
        self._last_z1_target_c = persisted.last_z1_target_c
        self._last_exercise_utc = persisted.last_summer_exercise_utc
        self._valve_opened_mono = {}
        self._eeprom.restore(persisted.eeprom_write_timestamps_24h, utc_now)
        self._begin_tick_rollback(None)

        if live_telemetry is None:
            self._state = persisted.fsm_state
            if self._state is ExecutionState.DEFROST_HOLD:
                self._pre_defrost = (
                    ExecutionState.CV_RUNNING
                    if persisted.wp_currently_running
                    else ExecutionState.IDLE_OFF
                )
            elif self._state is ExecutionState.PUMP_STOP_DRAIN:
                self._pump_stop_mono = mono_now
            elif self._state is ExecutionState.START_KICK:
                self._kick_started_mono = mono_now
            elif self._state is ExecutionState.SUMMER_EXERCISE:
                self._exercise_phase_mono = mono_now
                self._exercise_phase = "preopen"
            return

        inferred = self._infer_restored_state(persisted, live_telemetry, mono_now)
        if (
            persisted.fsm_state is ExecutionState.DEFROST_HOLD
            and not live_telemetry.wp_defrosting
            and self._defrost_ended_mono is None
        ):
            self._defrost_ended_mono = mono_now

        in_defrost_recovery = self._defrost_ended_mono is not None and not (
            elapsed_at_least(mono_now, self._defrost_ended_mono, DEFROST_RECOVERY_S)
        )
        if live_telemetry.wp_defrosting or in_defrost_recovery:
            self._state = ExecutionState.DEFROST_HOLD
            self._pre_defrost = inferred
            self._defrost_started_mono = mono_now
            if live_telemetry.wp_defrosting:
                self._defrost_ended_mono = None
        else:
            self._state = inferred

        active_states = (
            ExecutionState.CV_RUNNING,
            ExecutionState.START_KICK,
            ExecutionState.BUFFER_HARVEST,
            ExecutionState.DEFROST_HOLD,
            ExecutionState.DHW_RUNNING,
        )
        anchor = (
            mono_now - VALVE_PREOPEN_S if self._state in active_states else mono_now
        )
        self._valve_opened_mono = {
            z: anchor
            for z in zones.CANONICAL_ZONE_KEYS
            if z.manifold_node_id not in live_telemetry.offline_manifolds
            and live_telemetry.valve_open_by_zone.get(z) is True
        }

    def _infer_restored_state(
        self,
        persisted: ExecutionPersistenceState,
        telemetry: ExecutionTelemetry,
        mono_now: float,
    ) -> ExecutionState:
        f_comp = (
            float(telemetry.wp_compressor_freq_hz)
            if primitives.is_finite_float(telemetry.wp_compressor_freq_hz)
            else 0.0
        )
        if telemetry.wp_cooling_active:
            return ExecutionState.COOLING_PASSTHROUGH
        # Compensation-curve mode turns Z1 writes into curve shifts (-5..+5)
        # instead of absolute °C targets; hold safe until back in "direct".
        if not telemetry.heishamon_online or telemetry.wp_heating_mode != "direct":
            return ExecutionState.SAFE_HOLD
        if telemetry.dhw.threeway_valve == "Tank":
            self._dhw_seen_tank = True
            self._dhw_comp_ran = f_comp >= COMPRESSOR_RUNNING_HZ
            if persisted.harvest_started_utc is not None and telemetry.ec_pump_on:
                self._harvest.start(mono_now, secondary=True, preserve_start=True)
            return ExecutionState.DHW_RUNNING
        if telemetry.wp_z1_hvac_mode == "heat" and f_comp >= COMPRESSOR_RUNNING_HZ:
            if self._cv_started_mono is None:
                self._cv_started_mono = mono_now
            return ExecutionState.CV_RUNNING
        if telemetry.wp_z1_hvac_mode == "heat" and telemetry.ec_pump_on is True:
            if persisted.fsm_state is ExecutionState.START_KICK:
                self._kick_started_mono = mono_now
                return ExecutionState.START_KICK
            if persisted.fsm_state is ExecutionState.CV_RUNNING or (
                persisted.fsm_state is ExecutionState.DEFROST_HOLD
                and persisted.wp_currently_running
            ):
                if self._cv_started_mono is None:
                    self._cv_started_mono = mono_now
                return ExecutionState.CV_RUNNING
        if (
            persisted.fsm_state is ExecutionState.CV_RUNNING
            and telemetry.wp_z1_hvac_mode != "heat"
            and f_comp < COMPRESSOR_RUNNING_HZ
        ):
            self._comp_stopped_mono = mono_now
            self._cv_started_mono = None
            return ExecutionState.IDLE_OFF
        if (
            persisted.fsm_state is ExecutionState.BUFFER_HARVEST
            and telemetry.ec_pump_on is True
        ):
            self._harvest.start(
                mono_now - RESTORE_HARVEST_BACKDATE_S,
                secondary=False,
                preserve_start=True,
            )
            return ExecutionState.BUFFER_HARVEST
        if (
            persisted.fsm_state is ExecutionState.MIN_OFF_COOLDOWN
            and not self._cooldown_ok(mono_now, frost_active=False)
        ):
            return ExecutionState.MIN_OFF_COOLDOWN
        return ExecutionState.IDLE_OFF

    def export_persistence(
        self, *, utc_now: int | None = None, mono_now: float | None = None
    ) -> ExecutionPersistenceState:
        """Exports typed `ExecutionPersistenceState` for runtime persistence."""
        if mono_now is not None and utc_now is not None:
            ref_mono_s: float | None = mono_now
            ref_utc: int | None = utc_now
        elif self._last_clock is not None:
            ref_mono_s, ref_utc = self._last_clock
        else:
            ref_mono_s = ref_utc = None

        def _mono_to_utc(anchor_mono: float | None) -> int | None:
            if anchor_mono is None or ref_mono_s is None or ref_utc is None:
                return None
            return int(ref_utc - round(max(0.0, ref_mono_s - anchor_mono)))

        cv_active = (ExecutionState.START_KICK, ExecutionState.CV_RUNNING)
        wp_running = self._state in cv_active or (
            self._state is ExecutionState.DEFROST_HOLD
            and self._pre_defrost in cv_active
        )
        harvest_active = (
            self._state is ExecutionState.BUFFER_HARVEST
            or self._harvest.secondary_active
        )
        return ExecutionPersistenceState(
            fsm_state=self._state,
            wp_currently_running=wp_running,
            run_started_utc=_mono_to_utc(self._cv_started_mono),
            run_stopped_utc=_mono_to_utc(self._comp_stopped_mono),
            harvest_started_utc=(
                _mono_to_utc(self._harvest.started_mono) if harvest_active else None
            ),
            defrost_ended_utc=_mono_to_utc(self._defrost_ended_mono),
            last_z1_write_utc=_mono_to_utc(self._last_z1_write_mono),
            last_z1_target_c=self._last_z1_target_c,
            last_summer_exercise_utc=self._last_exercise_utc,
            eeprom_write_timestamps_24h=self._eeprom.export_timestamps(ref_utc),
        )

    def _handle_global_overrides(self, ctx: _StepContext) -> bool:
        tel = ctx.telemetry
        if tel.wp_cooling_active:
            if self._state is not ExecutionState.COOLING_PASSTHROUGH:
                self._state = ExecutionState.COOLING_PASSTHROUGH
                self._clear_transient()
            ctx.add_reason(ReasonCode.WP_COOLING)
            return True

        # In compensation-curve mode, Z1 writes shift the curve (-5..+5)
        # rather than setting absolute °C; refuse writes via SAFE_HOLD.
        if not tel.heishamon_online or tel.wp_heating_mode != "direct":
            self._state = ExecutionState.SAFE_HOLD
            ctx.add_reason(ReasonCode.SAFE_HOLD)
            ctx.heating_mode_mismatch = tel.wp_heating_mode != "direct" and (
                tel.heishamon_online or tel.wp_heating_mode is not None
            )
            if tel.heishamon_online and ctx.pvc_overtemp_trip:
                self._write_z1_mode(ctx, "off", is_stop_or_safety=True)
            return True

        if self._state in (
            ExecutionState.COOLING_PASSTHROUGH,
            ExecutionState.SAFE_HOLD,
        ):
            self._state = ExecutionState.IDLE_OFF
            return True
        return False

    def _apply_pending_dhw_target(self, ctx: _StepContext) -> None:
        target_c = ctx.intent.dhw_target_temp_c
        if target_c is None or ctx.telemetry.dhw.threeway_valve == "Tank":
            return
        raw = ctx.telemetry.dhw.heishamon_dhw_target_c
        cur = round(raw) if primitives.is_finite_float(raw) else None
        if ctx.dhw_target_c == target_c or cur == target_c:
            return
        if self._authorize_eeprom(ctx, "dhw_safe", f"dhw_target_c={target_c}"):
            ctx.dhw_target_c = target_c

    def step(
        self,
        intent: ControlIntent,
        telemetry: ExecutionTelemetry,
        now_utc: int,
        monotonic_s: float,
        *,
        buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
        defer_planned_dhw: bool = False,
        flow_rates_l_min: Mapping[str, float] | None = None,
    ) -> ActuatorStepPlan:
        """Executes one deterministic 1-minute FSM tick and emits a step plan."""
        self._last_clock = (monotonic_s, now_utc)
        self._dhw_just_completed = False
        self._begin_tick_rollback(now_utc)
        # Planner refreshes every 15 min while FSM ticks every 1 min: latch the
        # completed intent timestamp so stale `dhw_run_requested` cannot
        # immediately re-trigger DHW until a newer intent arrives.
        if (
            self._dhw_completed_intent_utc is not None
            and intent.generated_utc != self._dhw_completed_intent_utc
        ):
            self._dhw_completed_intent_utc = None

        ctx = self._prepare_step(
            intent,
            telemetry,
            now_utc,
            monotonic_s,
            buffer_offsets,
            defer_planned_dhw=defer_planned_dhw,
            flow_rates_l_min=flow_rates_l_min,
        )
        if self._handle_defrost_veto(ctx) or self._handle_global_overrides(ctx):
            return self._finalize_plan(ctx)

        if self._state is ExecutionState.MIN_OFF_COOLDOWN:
            if self._step_min_off(ctx):
                self._step_idle_off(ctx)
        elif self._state is ExecutionState.PUMP_STOP_DRAIN:
            if self._drain_done(ctx, secondary=False):
                self._state = (
                    ExecutionState.MIN_OFF_COOLDOWN
                    if self._comp_stopped_mono is not None
                    and not self._cooldown_ok(ctx.monotonic_s, frost_active=False)
                    else ExecutionState.IDLE_OFF
                )
        else:
            handler = self._ACTIVE_STATE_HANDLERS.get(self._state)
            if handler is not None:
                handler(self, ctx)

        self._apply_pending_dhw_target(ctx)
        return self._finalize_plan(ctx)

    def _prepare_step(
        self,
        intent: ControlIntent,
        telemetry: ExecutionTelemetry,
        now_utc: int,
        monotonic_s: float,
        buffer_offsets: contracts.BufferSensorOffsets,
        *,
        defer_planned_dhw: bool,
        flow_rates_l_min: Mapping[str, float] | None,
    ) -> _StepContext:
        ctx = _StepContext(
            intent,
            telemetry,
            now_utc,
            monotonic_s,
            buffer_offsets,
            defer_planned_dhw,
            flow_rates_l_min,
        )

        surf_wk = telemetry.t_surface_wk_c
        max_surf = self.options.max_surface_temp_c
        self._pvc_ticks = (
            self._pvc_ticks + 1
            if primitives.is_finite_float(surf_wk) and surf_wk > max_surf
            else 0
        )
        ctx.pvc_overtemp_trip = primitives.is_finite_float(surf_wk) and (
            surf_wk >= max_surf + PVC_IMMEDIATE_DELTA_C - TEMP_EPS_C
            or self._pvc_ticks >= 2
        )
        if ctx.pvc_overtemp_trip:
            ctx.add_reason(ReasonCode.PVC_FLOOR_CAP)

        ctx.online_zones = [
            z
            for z in zones.CANONICAL_ZONE_KEYS
            if z.manifold_node_id not in telemetry.offline_manifolds
        ]
        if len(ctx.online_zones) < len(zones.CANONICAL_ZONE_KEYS):
            ctx.add_reason(ReasonCode.MANIFOLD_OFFLINE)

        online_set = set(ctx.online_zones)
        for z in zones.CANONICAL_ZONE_KEYS:
            if z in online_set and telemetry.valve_open_by_zone.get(z, False):
                ctx.open_online_zones.append(z)
                self._valve_opened_mono.setdefault(z, monotonic_s)
            else:
                self._valve_opened_mono.pop(z, None)

        ctx.requested_online_zones = [
            z
            for z in ctx.online_zones
            if (zi := intent.zone_intents.get(z)) is not None and zi.valve_open
        ]
        ctx.frost_guard_active = any(
            (
                primitives.is_finite_float(air_c := telemetry.t_air_by_zone.get(z))
                and air_c < primitives.EMERGENCY_MIN_AIR_C
            )
            or (
                (zi := intent.zone_intents.get(z)) is not None
                and zi.kind is ValveIntentKind.FROST_GUARD
            )
            for z in ctx.requested_online_zones
        )
        if ctx.frost_guard_active:
            ctx.add_reason(ReasonCode.FROST_GUARD)

        ctx.compressor_freq_hz = (
            float(telemetry.wp_compressor_freq_hz)
            if primitives.is_finite_float(telemetry.wp_compressor_freq_hz)
            else 0.0
        )
        return ctx

    def _handle_defrost_veto(self, ctx: _StepContext) -> bool:
        """Priority-0 defrost veto across all 12 states plus 300 s recovery."""
        if ctx.telemetry.wp_defrosting:
            if self._state is not ExecutionState.DEFROST_HOLD:
                self._pre_defrost = self._state
                self._defrost_started_mono = ctx.monotonic_s
            self._state = ExecutionState.DEFROST_HOLD
            self._defrost_ended_mono = None
            ctx.add_reason(ReasonCode.DEFROST_ACTIVE)
            return True

        if self._state is not ExecutionState.DEFROST_HOLD:
            return False

        if self._defrost_ended_mono is None:
            self._defrost_ended_mono = ctx.monotonic_s
        if not elapsed_at_least(
            ctx.monotonic_s, self._defrost_ended_mono, DEFROST_RECOVERY_S
        ):
            ctx.add_reason(ReasonCode.DEFROST_ACTIVE)
            return True

        if (
            self._pre_defrost is ExecutionState.START_KICK
            and self._kick_started_mono is not None
            and self._defrost_started_mono is not None
        ):
            self._kick_started_mono += max(
                0.0, ctx.monotonic_s - self._defrost_started_mono
            )

        self._state = (
            self._pre_defrost
            if self._pre_defrost is not None
            else ExecutionState.IDLE_OFF
        )
        self._pre_defrost = None
        self._defrost_started_mono = None
        return False

    def _has_safe_cv_sink(self, ctx: _StepContext) -> bool:
        candidates = list(
            dict.fromkeys([*ctx.open_online_zones, *ctx.requested_online_zones])
        )
        return bool(
            self._harvest.filter_safe_valves(
                candidates, ctx.telemetry, ctx.intent, self.options, check_pvc=False
            )
        )

    def _harvest_ok(
        self,
        ctx: _StepContext,
        harvest_zones: Sequence[zones.ZoneKey],
        *,
        debounce: bool = False,
    ) -> bool:
        non_wk_ready = not ctx.pvc_overtemp_trip or self._preopen_ready(
            [z for z in harvest_zones if z is not zones.ZoneKey.WK],
            ctx.monotonic_s,
        )
        return self._harvest.is_harvest_ok(
            harvest_zones,
            ctx.telemetry,
            ctx.intent,
            ctx.buffer_offsets,
            ctx.flow_rates_l_min,
            ctx.monotonic_s,
            preopen_ready=non_wk_ready,
            debounce=debounce,
        )

    def _step_min_off(self, ctx: _StepContext) -> bool:
        if ctx.telemetry.dhw.threeway_valve == "Tank":
            self._enter_dhw(ctx, allow_sec_harvest=False)
            return False
        if self._cooldown_ok(ctx.monotonic_s, frost_active=ctx.frost_guard_active):
            self._state = ExecutionState.IDLE_OFF
            return True
        self._set_outputs(
            ctx,
            z1_mode="off",
            pump=False,
            close_zones=(
                ctx.open_online_zones if ctx.telemetry.ec_pump_on is not True else ()
            ),
        )
        if ctx.intent.cv_run_requested or ctx.intent.dhw_run_requested:
            ctx.add_reason(ReasonCode.MIN_OFF_COOLDOWN)
        return False

    def _step_idle_off(self, ctx: _StepContext) -> None:
        if ctx.telemetry.dhw.threeway_valve == "Tank" or (
            self._can_start_planned_dhw(ctx, check_min_off=True)
        ):
            self._enter_dhw(ctx, allow_sec_harvest=False)
            return

        if (
            ctx.intent.cv_run_requested
            and not ctx.pvc_overtemp_trip
            and ctx.requested_online_zones
        ):
            if not self._cooldown_ok(
                ctx.monotonic_s, frost_active=ctx.frost_guard_active
            ):
                ctx.add_reason(ReasonCode.MIN_OFF_COOLDOWN)
                self._set_outputs(ctx, z1_mode="off", pump=False)
            elif self._preopen_ready(ctx.requested_online_zones, ctx.monotonic_s):
                self._enter_start_kick_or_cv(ctx)
            else:
                self._state = ExecutionState.VALVE_PREOPEN
                self._set_outputs(
                    ctx,
                    z1_mode="off",
                    pump=False,
                    open_zones=ctx.requested_online_zones,
                )
            return

        exercise_due = (
            self._last_exercise_utc is None
            or (ctx.now_utc - self._last_exercise_utc) >= SUMMER_EXERCISE_INTERVAL_S
        )
        if (
            ctx.intent.mode.effective_mode is SystemMode.ZOMER
            and ctx.intent.summer_exercise_requested
            and ctx.online_zones
            and exercise_due
        ):
            self._state = ExecutionState.SUMMER_EXERCISE
            self._exercise_phase = "preopen"
            self._exercise_phase_mono = ctx.monotonic_s
            ctx.add_reason(ReasonCode.SUMMER_EXERCISE)
            self._set_outputs(
                ctx, z1_mode="off", pump=False, open_zones=ctx.online_zones
            )
            return

        self._dhw_pulse_sent = False
        self._write_z1_mode(ctx, "off", is_stop_or_safety=True)
        if (
            hp_guards.normalize_operating_mode(ctx.telemetry.wp_operating_mode)
            is not None
        ):
            self._write_operating_mode(ctx, "heat_only", is_stop_or_safety=True)
        if ctx.telemetry.ec_pump_on is True and ctx.open_online_zones:
            self._enter_pump_stop_drain(ctx)
        else:
            self._set_outputs(ctx, pump=False, close_zones=ctx.open_online_zones)

    def _step_valve_preopen(self, ctx: _StepContext) -> None:
        if ctx.telemetry.dhw.threeway_valve == "Tank" or (
            self._can_start_planned_dhw(ctx, check_min_off=True)
        ):
            self._set_outputs(ctx, close_zones=ctx.open_online_zones)
            self._enter_dhw(ctx, allow_sec_harvest=False)
            return

        if (
            not ctx.intent.cv_run_requested
            or ctx.pvc_overtemp_trip
            or not ctx.requested_online_zones
        ):
            self._state = ExecutionState.IDLE_OFF
            self._set_outputs(
                ctx, z1_mode="off", pump=False, close_zones=ctx.open_online_zones
            )
            return

        if self._preopen_ready(ctx.requested_online_zones, ctx.monotonic_s):
            self._enter_start_kick_or_cv(ctx)
            return

        requested_set = set(ctx.requested_online_zones)
        self._set_outputs(
            ctx,
            z1_mode="off",
            pump=False,
            open_zones=ctx.requested_online_zones,
            close_zones=[z for z in ctx.open_online_zones if z not in requested_set],
        )

    def _step_start_kick(self, ctx: _StepContext) -> None:
        if ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ:
            if self._kick_comp_mono is None:
                self._kick_comp_mono = ctx.monotonic_s
        else:
            self._kick_comp_mono = None

        timed_out = (
            elapsed_at_least(
                ctx.monotonic_s, self._kick_started_mono, START_KICK_TIMEOUT_S
            )
            and ctx.compressor_freq_hz < COMPRESSOR_RUNNING_HZ
        )
        if ctx.telemetry.dhw.threeway_valve == "Tank":
            self._enter_dhw(ctx, allow_sec_harvest=True)
            return

        if (
            ctx.pvc_overtemp_trip
            or timed_out
            or (
                not ctx.intent.cv_run_requested
                and ctx.compressor_freq_hz < COMPRESSOR_RUNNING_HZ
            )
            or not self._has_safe_cv_sink(ctx)
        ):
            if timed_out and self._kick_started_mono is not None:
                _LOGGER.warning(
                    "Start-Kick timed out after %.0f s (f_comp=%.1f Hz)",
                    ctx.monotonic_s - self._kick_started_mono,
                    ctx.compressor_freq_hz,
                )
            self._stop_cv_to_harvest_or_drain(ctx)
            return

        if elapsed_at_least(
            ctx.monotonic_s, self._kick_comp_mono, START_KICK_CONFIRM_S
        ):
            self._state = ExecutionState.CV_RUNNING
            self._cv_started_mono = self._kick_comp_mono
            self._kick_comp_mono = None
            self._kick_started_mono = None
            self._comp_stopped_mono = None
            self._drive_cv(ctx)
            return

        ctx.add_reason(ReasonCode.START_KICK)
        self._drive_cv(ctx)
        if self._kick_target_c is not None:
            self._write_z1_target(
                ctx,
                self._kick_target_c,
                bypass_min=True,
                is_safety=ctx.frost_guard_active,
            )

    def _step_cv_running(self, ctx: _StepContext) -> None:
        if (
            self._cv_started_mono is None
            and ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ
        ):
            self._cv_started_mono = ctx.monotonic_s
            self._comp_stopped_mono = None

        min_run_ok = self._cv_started_mono is None or elapsed_at_least(
            ctx.monotonic_s, self._cv_started_mono, self.options.min_run_s
        )
        if ctx.pvc_overtemp_trip or not self._has_safe_cv_sink(ctx):
            self._stop_cv_to_harvest_or_drain(ctx)
            return

        if ctx.telemetry.dhw.threeway_valve == "Tank" or (
            min_run_ok and self._can_start_planned_dhw(ctx, check_min_off=False)
        ):
            self._enter_dhw(ctx, allow_sec_harvest=True)
            return

        if not ctx.intent.cv_run_requested and min_run_ok:
            self._stop_cv_to_harvest_or_drain(ctx)
            return

        self._drive_cv(ctx)
        applied = (
            ctx.telemetry.wp_z1_target_temp_c
            if ctx.telemetry.wp_z1_target_temp_c is not None
            else self._last_z1_target_c
        )
        target_c = (
            applied
            if not ctx.intent.cv_run_requested
            and ctx.intent.t_sup_target_c is None
            and applied is not None
            else self._resolve_goal_c(ctx.intent)
        )

        if applied is None or target_c >= applied:
            self._kick_stepdown = False
            if applied is None or target_c > applied:
                self._write_z1_target(ctx, target_c, is_safety=ctx.frost_guard_active)
            return

        # Safe Step-Down: Panasonic trips its internal high-outlet cut-off
        # (~target + 2 °C for ~3 min) if Z1 target drops while outlet water is
        # still hot. Only step down 1 °C every 300 s once outlet <= applied + 0.50 °C.
        step_down_ready = self._step_down_mono is None or elapsed_at_least(
            ctx.monotonic_s, self._step_down_mono, STEP_DOWN_INTERVAL_S
        )
        if (
            primitives.is_finite_float(ctx.telemetry.wp_outlet_temp_c)
            and ctx.telemetry.wp_outlet_temp_c
            <= applied + STEP_DOWN_OUTLET_MARGIN_C + TEMP_EPS_C
            and step_down_ready
        ):
            next_t = max(self.options.t_sup_min_c, applied - 1)
            if self._write_z1_target(ctx, next_t, bypass_min=self._kick_stepdown):
                self._step_down_mono = ctx.monotonic_s
                if self._kick_stepdown and next_t <= target_c:
                    self._kick_stepdown = False

    def _step_dhw_running(self, ctx: _StepContext) -> None:
        if ctx.telemetry.dhw.threeway_valve == "Tank":
            self._dhw_seen_tank = True
        self._dhw_comp_ran = (
            self._dhw_comp_ran or ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ
        )

        # Safe during primary DHW: the parallel 200 L buffer decouples the
        # primary Tank loop from the secondary EC-pump/floor-heating loop.
        if self._harvest.secondary_active:
            harvest_zones = self._harvest.filter_safe_valves(
                ctx.open_online_zones, ctx.telemetry, ctx.intent, self.options
            )
            if not self._harvest_ok(ctx, harvest_zones, debounce=True):
                self._clear_transient()
                self._sec_drain_mono = ctx.monotonic_s
                ctx.follow_up_s = PUMP_STOP_DRAIN_S
                self._set_outputs(ctx, pump=False)
            else:
                ctx.add_reason(ReasonCode.BUFFER_HARVEST)
                self._apply_valves_while_pump_on(ctx, harvest_zones)
                self._set_outputs(ctx, pump=True)
        elif self._sec_drain_mono is not None:
            self._drain_done(ctx, secondary=True)

        if ctx.telemetry.dhw.threeway_valve == "Room" and (
            self._dhw_seen_tank or not ctx.intent.dhw_run_requested
        ):
            completed_via_tank = self._dhw_seen_tank
            comp_ran = self._dhw_comp_ran
            self._dhw_seen_tank = False
            self._dhw_comp_ran = False
            self._dhw_pulse_sent = False
            if completed_via_tank:
                self._dhw_just_completed = True
                self._dhw_completed_intent_utc = ctx.intent.generated_utc

            self._write_operating_mode(ctx, "heat_only", is_stop_or_safety=True)
            if comp_ran:
                self._comp_stopped_mono = ctx.monotonic_s

            if self._harvest.secondary_active:
                self._harvest.stop(keep_primary=True)
                self._state = ExecutionState.BUFFER_HARVEST
            elif self._sec_drain_mono is not None or ctx.telemetry.ec_pump_on is True:
                drain_start = (
                    self._sec_drain_mono
                    if self._sec_drain_mono is not None
                    else ctx.monotonic_s
                )
                self._sec_drain_mono = None
                self._state = ExecutionState.PUMP_STOP_DRAIN
                self._pump_stop_mono = drain_start
                ctx.follow_up_s = _drain_follow_up_s(ctx.monotonic_s, drain_start)
                self._set_outputs(ctx, pump=False)
            elif comp_ran and not self._cooldown_ok(
                ctx.monotonic_s, frost_active=False
            ):
                self._state = ExecutionState.MIN_OFF_COOLDOWN
            else:
                self._state = ExecutionState.IDLE_OFF
            return

        ctx.add_reason(ReasonCode.DHW_ACTIVE)
        self._set_outputs(ctx, z1_mode="off")
        self._activate_dhw(ctx)

    def _step_buffer_harvest(self, ctx: _StepContext) -> None:
        cv_ready = (
            ctx.intent.cv_run_requested
            and not ctx.pvc_overtemp_trip
            and bool(ctx.requested_online_zones)
            and self._cooldown_ok(ctx.monotonic_s, frost_active=ctx.frost_guard_active)
        )
        if ctx.telemetry.dhw.threeway_valve == "Tank" or (
            self._can_start_planned_dhw(ctx, check_min_off=True)
        ):
            self._harvest.start(ctx.monotonic_s, secondary=True, preserve_start=True)
            self._enter_dhw(ctx, allow_sec_harvest=False, preserve_harvest=True)
            return

        if (
            cv_ready
            and self._preopen_ready(ctx.requested_online_zones, ctx.monotonic_s)
            and self._enter_start_kick_or_cv(ctx)
        ):
            return

        harvest_zones = self._harvest.filter_safe_valves(
            ctx.open_online_zones, ctx.telemetry, ctx.intent, self.options
        )
        if not self._harvest_ok(ctx, harvest_zones, debounce=True):
            self._enter_pump_stop_drain(ctx)
            return

        if ctx.intent.cv_run_requested and not self._cooldown_ok(
            ctx.monotonic_s, frost_active=ctx.frost_guard_active
        ):
            ctx.add_reason(ReasonCode.MIN_OFF_COOLDOWN)
        ctx.add_reason(ReasonCode.BUFFER_HARVEST)
        target_valves = (
            list(dict.fromkeys([*harvest_zones, *ctx.requested_online_zones]))
            if cv_ready
            else harvest_zones
        )
        self._apply_valves_while_pump_on(ctx, target_valves)
        self._set_outputs(ctx, z1_mode="off", pump=True)

    def _step_summer_exercise(self, ctx: _StepContext) -> None:
        if self._exercise_phase is None:
            self._exercise_phase = "preopen"
            self._exercise_phase_mono = ctx.monotonic_s
        phase_start = (
            self._exercise_phase_mono
            if self._exercise_phase_mono is not None
            else ctx.monotonic_s
        )
        in_summer = ctx.intent.mode.effective_mode is SystemMode.ZOMER and bool(
            ctx.online_zones
        )
        ctx.add_reason(ReasonCode.SUMMER_EXERCISE)

        if self._exercise_phase == "preopen" and not in_summer:
            self._state = ExecutionState.IDLE_OFF
            self._exercise_phase = None
            self._exercise_phase_mono = None
            self._set_outputs(ctx, pump=False, close_zones=ctx.open_online_zones)
            return

        if self._exercise_phase == "preopen":
            start_pump = elapsed_at_least(
                ctx.monotonic_s, phase_start, SUMMER_EXERCISE_PREOPEN_S
            )
            if start_pump:
                self._exercise_phase = "pump"
                self._exercise_phase_mono = ctx.monotonic_s
            self._set_outputs(
                ctx, z1_mode="off", pump=start_pump, open_zones=ctx.online_zones
            )
            return

        pump_done = elapsed_at_least(
            ctx.monotonic_s, phase_start, SUMMER_EXERCISE_PUMP_S
        )
        if pump_done or not in_summer:
            if pump_done:
                self._last_exercise_utc = ctx.now_utc
            self._enter_pump_stop_drain(ctx)
            return
        self._set_outputs(ctx, z1_mode="off", pump=True, open_zones=ctx.online_zones)

    def _stop_cv_to_harvest_or_drain(self, ctx: _StepContext) -> None:
        self._set_outputs(ctx, z1_mode="off", safety=True)
        self._comp_stopped_mono = ctx.monotonic_s
        self._clear_transient()
        harvest_zones = self._harvest.filter_safe_valves(
            ctx.open_online_zones, ctx.telemetry, ctx.intent, self.options
        )
        if self._harvest_ok(ctx, harvest_zones):
            self._state = ExecutionState.BUFFER_HARVEST
            self._harvest.start(ctx.monotonic_s, secondary=False)
            self._apply_valves_while_pump_on(ctx, harvest_zones)
            self._set_outputs(ctx, pump=True)
        else:
            self._enter_pump_stop_drain(ctx)

    def _enter_dhw(
        self,
        ctx: _StepContext,
        *,
        allow_sec_harvest: bool,
        preserve_harvest: bool = False,
    ) -> None:
        self._state = ExecutionState.DHW_RUNNING
        self._dhw_comp_ran = ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ
        self._dhw_pulse_sent = False
        self._dhw_seen_tank = ctx.telemetry.dhw.threeway_valve == "Tank"
        ctx.add_reason(ReasonCode.DHW_ACTIVE)
        if not preserve_harvest:
            self._clear_transient()
        self._set_outputs(ctx, z1_mode="off")
        self._activate_dhw(ctx)

        if allow_sec_harvest and self._harvest_ok(
            ctx,
            self._harvest.filter_safe_valves(
                ctx.open_online_zones, ctx.telemetry, ctx.intent, self.options
            ),
        ):
            self._harvest.start(ctx.monotonic_s, secondary=True)
        elif allow_sec_harvest and ctx.telemetry.ec_pump_on is True:
            self._sec_drain_mono = ctx.monotonic_s
            ctx.follow_up_s = PUMP_STOP_DRAIN_S
            self._set_outputs(ctx, pump=False)

    def _enter_start_kick_or_cv(self, ctx: _StepContext) -> bool:
        if not self._write_z1_mode(
            ctx, "heat", is_stop_or_safety=ctx.frost_guard_active
        ):
            return False

        target_c = self._resolve_goal_c(ctx.intent)
        if primitives.is_finite_float(ctx.telemetry.wp_inlet_temp_c):
            inlet_c: float | None = float(ctx.telemetry.wp_inlet_temp_c)
        elif primitives.is_finite_float(
            ctx.telemetry.t_buf_bot_raw_c
        ) and primitives.is_finite_float(ctx.buffer_offsets.buf_bot_offset_c):
            inlet_c = float(ctx.telemetry.t_buf_bot_raw_c) + float(
                ctx.buffer_offsets.buf_bot_offset_c
            )
        else:
            inlet_c = None

        self._apply_valves_while_pump_on(ctx, ctx.requested_online_zones)
        self._set_outputs(ctx, pump=True)
        self._clear_transient()

        # Warm-inlet Start-Kick: Panasonic direct mode keeps the compressor off
        # when T_inlet is within ~3 °C of target; temporarily lift Z1 target to
        # ceil(inlet + 3.5) until compressor holds >= 15 Hz for 120 s (900 s cap).
        if (
            ctx.compressor_freq_hz < COMPRESSOR_RUNNING_HZ
            and inlet_c is not None
            and inlet_c > target_c - START_KICK_INLET_MARGIN_C
        ):
            init_t = hp_guards.compute_start_kick_target_c(
                target_c, inlet_c, self.options.t_sup_min_c, self.options.t_sup_max_c
            )
            self._state = ExecutionState.START_KICK
            self._kick_started_mono = ctx.monotonic_s
            self._kick_target_c = init_t
            self._kick_stepdown = init_t > target_c
        else:
            self._state = ExecutionState.CV_RUNNING
            init_t = target_c
            if ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ:
                self._cv_started_mono = ctx.monotonic_s

        self._write_z1_target(
            ctx, init_t, bypass_min=True, is_safety=ctx.frost_guard_active
        )
        return True

    def _enter_pump_stop_drain(self, ctx: _StepContext) -> None:
        self._clear_transient()
        self._state = ExecutionState.PUMP_STOP_DRAIN
        self._pump_stop_mono = ctx.monotonic_s
        ctx.follow_up_s = PUMP_STOP_DRAIN_S
        self._set_outputs(ctx, pump=False)

    def _drain_done(self, ctx: _StepContext, *, secondary: bool) -> bool:
        start = self._sec_drain_mono if secondary else self._pump_stop_mono
        if start is None:
            start = ctx.monotonic_s
            if secondary:
                self._sec_drain_mono = start
            else:
                self._pump_stop_mono = start

        if elapsed_at_least(ctx.monotonic_s, start, PUMP_STOP_DRAIN_S) and (
            ctx.telemetry.ec_pump_on is False
            or elapsed_at_least(ctx.monotonic_s, start, PUMP_STOP_DRAIN_MAX_WAIT_S)
        ):
            if secondary:
                self._sec_drain_mono = None
            else:
                self._pump_stop_mono = None
            self._set_outputs(ctx, close_zones=ctx.open_online_zones)
            return True

        self._set_outputs(ctx, pump=False)
        ctx.follow_up_s = _drain_follow_up_s(ctx.monotonic_s, start)
        return False

    def _drive_cv(self, ctx: _StepContext) -> None:
        if ctx.requested_online_zones:
            self._apply_valves_while_pump_on(ctx, ctx.requested_online_zones)
        self._set_outputs(ctx, z1_mode="heat", pump=True, safety=ctx.frost_guard_active)

    def _activate_dhw(self, ctx: _StepContext) -> None:
        if not ctx.intent.dhw_run_requested:
            return
        mode: DhwOperatingModeIntent = (
            "dhw_only"
            if ctx.intent.mode.effective_mode is SystemMode.ZOMER
            else "heat_dhw"
        )
        self._write_operating_mode(ctx, mode)
        if ctx.intent.dhw_force_pulse and not self._dhw_pulse_sent:
            ctx.force_dhw_pulse = True
            self._dhw_pulse_sent = True

    def _resolve_goal_c(self, intent: ControlIntent) -> int:
        raw = (
            round(intent.t_sup_target_c)
            if intent.t_sup_target_c is not None
            else self.options.watchdog_fallback_t_sup_c
        )
        return max(self.options.t_sup_min_c, min(self.options.t_sup_max_c, int(raw)))

    def _authorize_eeprom(
        self,
        ctx: _StepContext,
        bucket: str,
        label: str,
        *,
        is_stop_or_safety: bool = False,
    ) -> bool:
        return self._eeprom.authorize_write(
            ctx.now_utc,
            self.options.eeprom_daily_cap,
            bucket=bucket,
            label=label,
            is_stop_or_safety=is_stop_or_safety,
        )

    def _write_z1_mode(
        self,
        ctx: _StepContext,
        desired: Literal["heat", "off"],
        *,
        is_stop_or_safety: bool = False,
    ) -> bool:
        if ctx.z1_hvac_mode == desired or ctx.telemetry.wp_z1_hvac_mode == desired:
            return True
        bucket = "z1_off" if desired == "off" else "z1_heat"
        if not self._authorize_eeprom(
            ctx, bucket, f"z1_hvac_mode={desired}", is_stop_or_safety=is_stop_or_safety
        ):
            return False
        ctx.z1_hvac_mode = desired
        return True

    def _write_operating_mode(
        self,
        ctx: _StepContext,
        desired: DhwOperatingModeIntent,
        *,
        is_stop_or_safety: bool = False,
    ) -> bool:
        cur = hp_guards.normalize_operating_mode(ctx.telemetry.wp_operating_mode)
        if ctx.operating_mode == desired or cur == desired:
            return True
        bucket = "dhw_safe" if desired == "heat_only" else "dhw_start"
        if not self._authorize_eeprom(
            ctx,
            bucket,
            f"operating_mode={desired}",
            is_stop_or_safety=is_stop_or_safety,
        ):
            return False
        ctx.operating_mode = desired
        return True

    def _write_z1_target(
        self,
        ctx: _StepContext,
        desired_target_c: int,
        *,
        bypass_min: bool = False,
        is_safety: bool = False,
    ) -> bool:
        clamped = max(
            self.options.t_sup_min_c, min(self.options.t_sup_max_c, desired_target_c)
        )
        if ctx.telemetry.wp_z1_target_temp_c == clamped:
            return True
        if (
            not bypass_min
            and not is_safety
            and self._last_z1_write_mono is not None
            and (ctx.monotonic_s - self._last_z1_write_mono)
            < self.options.eeprom_min_interval_s
        ):
            return False
        if ctx.z1_target_c != clamped:
            if not self._authorize_eeprom(
                ctx, "z1_heat", f"z1_target_c={clamped}", is_stop_or_safety=is_safety
            ):
                return False
            ctx.z1_target_c = clamped
        self._last_z1_write_mono = ctx.monotonic_s
        self._last_z1_target_c = clamped
        self._rollback.z1_target_attempted = True
        return True

    def _set_outputs(
        self,
        ctx: _StepContext,
        *,
        z1_mode: Literal["heat", "off"] | None = None,
        pump: bool | None = None,
        open_zones: Sequence[zones.ZoneKey] = (),
        close_zones: Sequence[zones.ZoneKey] = (),
        safety: bool = False,
    ) -> None:
        for zone_list, desired_open in ((open_zones, True), (close_zones, False)):
            for z in zone_list:
                if z.manifold_node_id in ctx.telemetry.offline_manifolds:
                    continue
                if (
                    bool(ctx.telemetry.valve_open_by_zone.get(z, False))
                    is not desired_open
                ):
                    ctx.valve_commands[z] = desired_open
                if desired_open:
                    self._valve_opened_mono.setdefault(z, ctx.monotonic_s)
                else:
                    self._valve_opened_mono.pop(z, None)

        if pump is not None and ctx.telemetry.ec_pump_on is not pump:
            ctx.ec_pump_on = pump
        if z1_mode is not None:
            self._write_z1_mode(
                ctx, z1_mode, is_stop_or_safety=(z1_mode == "off" or safety)
            )

    def _apply_valves_while_pump_on(
        self, ctx: _StepContext, desired_open: Sequence[zones.ZoneKey]
    ) -> None:
        """Applies valve updates while preserving `>= 228 s` wax-valve overlap.

        Thermal wax actuators take ~228 s to stroke open. Closing departing
        zones before at least one newly requested zone has reached full stroke
        would deadhead the running secondary EC pump, so `wk` (or the oldest
        safe non-PVC-tripped open zone) is held open during the hand-off.
        """
        self._set_outputs(ctx, open_zones=desired_open)
        held_zone: zones.ZoneKey | None = None
        if (
            not self._preopen_ready(desired_open, ctx.monotonic_s)
            and ctx.open_online_zones
        ):
            if (
                not ctx.pvc_overtemp_trip
                and zones.ZoneKey.WK in ctx.open_online_zones
                and self._preopen_ready((zones.ZoneKey.WK,), ctx.monotonic_s)
            ):
                held_zone = zones.ZoneKey.WK
            else:
                eligible = [
                    z
                    for z in ctx.open_online_zones
                    if not (ctx.pvc_overtemp_trip and z is zones.ZoneKey.WK)
                ]
                preopened = [
                    z for z in eligible if self._preopen_ready((z,), ctx.monotonic_s)
                ]
                pool = preopened or eligible
                if pool:
                    held_zone = min(
                        pool,
                        key=lambda z: self._valve_opened_mono.get(z, ctx.monotonic_s),
                    )
        desired_set = set(desired_open)
        self._set_outputs(
            ctx,
            close_zones=[
                z
                for z in ctx.open_online_zones
                if z not in desired_set and z is not held_zone
            ],
        )

    def _can_start_planned_dhw(self, ctx: _StepContext, *, check_min_off: bool) -> bool:
        if (
            not ctx.intent.dhw_run_requested
            or ctx.defer_planned_dhw
            or ctx.telemetry.dhw.sonoff_heater_on is True
            or self._dhw_completed_intent_utc == ctx.intent.generated_utc
        ):
            return False
        if check_min_off and not self._cooldown_ok(ctx.monotonic_s, frost_active=False):
            ctx.add_reason(ReasonCode.MIN_OFF_COOLDOWN)
            return False
        return True

    def _cooldown_ok(self, monotonic_s: float, *, frost_active: bool) -> bool:
        if frost_active or self._comp_stopped_mono is None:
            return True
        return elapsed_at_least(
            monotonic_s, self._comp_stopped_mono, self.options.min_off_s
        )

    def _preopen_ready(
        self, zone_keys: Sequence[zones.ZoneKey], monotonic_s: float
    ) -> bool:
        return any(
            elapsed_at_least(
                monotonic_s, self._valve_opened_mono.get(z), VALVE_PREOPEN_S
            )
            for z in zone_keys
        )

    def _finalize_plan(self, ctx: _StepContext) -> ActuatorStepPlan:
        tel = ctx.telemetry
        cap = self.options.eeprom_daily_cap
        desired = DesiredActuatorState(
            wp_z1_target_c=(
                ctx.z1_target_c
                if ctx.z1_target_c is not None
                else tel.wp_z1_target_temp_c
            ),
            ec_pump_on=(
                ctx.ec_pump_on if ctx.ec_pump_on is not None else bool(tel.ec_pump_on)
            ),
            sonoff_heater_on=bool(tel.dhw.sonoff_heater_on),
        )
        return ActuatorStepPlan(
            fsm_state=self._state,
            desired=desired,
            wp_z1_mode_cmd=ctx.z1_hvac_mode,
            wp_z1_target_cmd=ctx.z1_target_c,
            wp_operating_mode_cmd=ctx.operating_mode,
            wp_force_dhw_cmd=ctx.force_dhw_pulse,
            wp_dhw_target_cmd=ctx.dhw_target_c,
            ec_pump_cmd=ctx.ec_pump_on,
            valve_cmds=dict(ctx.valve_commands),
            follow_up_delay_s=ctx.follow_up_s,
            eeprom_writes_24h=self._eeprom.writes_24h,
            eeprom_cap_hit=self._eeprom.is_cap_hit(cap),
            eeprom_warning=self._eeprom.is_warning(cap),
            heating_mode_mismatch=ctx.heating_mode_mismatch,
            reasons=tuple(ctx.reasons),
        )

    _ACTIVE_STATE_HANDLERS: ClassVar[
        Mapping[ExecutionState, Callable[[HpExecutionFSM, _StepContext], None]]
    ] = {
        ExecutionState.IDLE_OFF: _step_idle_off,
        ExecutionState.VALVE_PREOPEN: _step_valve_preopen,
        ExecutionState.START_KICK: _step_start_kick,
        ExecutionState.CV_RUNNING: _step_cv_running,
        ExecutionState.DHW_RUNNING: _step_dhw_running,
        ExecutionState.BUFFER_HARVEST: _step_buffer_harvest,
        ExecutionState.SUMMER_EXERCISE: _step_summer_exercise,
    }
