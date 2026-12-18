"""Pure-Python 3-layer goal- and world-driven heat-pump executor.

Reconciles Panasonic T-CAP direct flow-temperature control, 3-way DHW runs,
wax-valve pre-open sequencing (`228 s` lead time), EC secondary pump control,
200 L buffer harvesting, and weekly summer valve/pump exercise directly against
live telemetry and planner intent.

Architecture:
- Layer 1: Global hardware vetoes (defrost + 300 s recovery, cooling
  passthrough, safe hold on HeishaMon outage or non-direct heating mode).
- Layer 2A: Primary heat-pump circuit reconciliation (DHW vs. CV Start-Kick /
  CV heating vs. min-off cooldown / idle).
- Layer 2B: Secondary EC-pump and floor-valve reconciliation (CV flow, 200 L
  buffer harvesting, weekly summer exercise, or idle).
- Layer 3: Universal hydraulic invariant enforcement (228 s wax-valve preopen,
  228 s hot-swap overlap without ever holding PVC-tripped `wk`, and 5 s / 10 s
  pump-stop drain before closing valves).

Transient HA service-call failures self-heal naturally on the next 1-minute
reconciliation tick from live telemetry (no transactional rollback state).
Pure Python (`"requirements": []`) with zero `homeassistant.*`, `numpy`,
`scipy`, `asyncio`, `threading`, `concurrent`, `multiprocessing`,
`domain/planner/`, or `domain/twin/engine.py` imports.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from .. import contracts, primitives, zones
from ..control_contracts import (
    ActuatorStepPlan,
    ControlIntent,
    DesiredActuatorState,
    DhwOperatingModeIntent,
    ExecutionPersistenceState,
    ExecutionTelemetry,
    PrimaryActivity,
    ReasonCode,
    SecondaryActivity,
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
    elapsed_at_least,
)

_LOGGER = logging.getLogger(__name__)

VALVE_PREOPEN_S: float = priors.WAX_VALVE_OPEN_TIME_S
PUMP_STOP_DRAIN_S: float = 5.0
PUMP_STOP_DRAIN_MAX_WAIT_S: float = 10.0
PUMP_STOP_DRAIN_RETRY_S: float = 2.0
DEFROST_RECOVERY_S: float = 300.0
DHW_FORCE_PULSE_INTERVAL_S: float = 300.0
DHW_START_TIMEOUT_S: float = 900.0
DHW_RETRY_BACKOFF_S: float = 1800.0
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
    """Per-tick working scratchpad for `HpExecutor.step`."""

    intent: ControlIntent
    telemetry: ExecutionTelemetry
    now_utc: int
    monotonic_s: float
    buffer_offsets: contracts.BufferSensorOffsets
    defer_planned_dhw: bool
    z1_hvac_mode: Literal["heat", "off"] | None = None
    z1_target_c: int | None = None
    operating_mode: DhwOperatingModeIntent | None = None
    dhw_mode_cmd: Literal["on", "off"] | None = None
    dhw_target_c: int | None = None
    ec_pump_on: bool | None = None
    follow_up_s: float | None = None
    open_online_zones: list[zones.ZoneKey] = field(default_factory=list)
    requested_online_zones: list[zones.ZoneKey] = field(default_factory=list)
    online_zones: list[zones.ZoneKey] = field(default_factory=list)
    valve_commands: dict[zones.ZoneKey, bool] = field(default_factory=dict)
    harvest_zones: tuple[zones.ZoneKey, ...] = ()
    reasons: list[ReasonCode] = field(default_factory=list)
    compressor_freq_hz: float = 0.0
    frost_guard_active: bool = False
    pvc_overtemp_trip: bool = False
    force_dhw_pulse: bool = False
    heating_mode_mismatch: bool = False
    eeprom_blocked_demand: bool = False

    def add_reason(self, reason: ReasonCode) -> None:
        if reason not in self.reasons:
            self.reasons.append(reason)


@dataclass(frozen=True, slots=True)
class _PrimaryDecision:
    """Output of Layer 2A primary heat-pump circuit reconciliation."""

    activity: PrimaryActivity
    cv_wants_valves: bool = False
    cv_target_zones: tuple[zones.ZoneKey, ...] = ()
    cv_running_or_kicking: bool = False
    cv_just_stopped: bool = False


@dataclass(frozen=True, slots=True)
class _SecondaryDecision:
    """Output of Layer 2B secondary EC-pump and floor-valve reconciliation."""

    mode: Literal["cv", "harvest", "exercise", "idle"]
    desired_valves: tuple[zones.ZoneKey, ...] = ()
    want_pump: bool = False


@dataclass(slots=True)
class _DefrostState:
    """Active defrost or 300 s post-defrost recovery session."""

    started_mono: float
    ended_mono: float | None = None


@dataclass(slots=True)
class _StartKickState:
    """Active warm-inlet Start-Kick session (excludes post-kick `_kick_stepdown`)."""

    started_mono: float
    target_c: int
    comp_mono: float | None = None


@dataclass(slots=True)
class _ExerciseState:
    """Active weekly summer valve/pump exercise phase."""

    phase: Literal["preopen", "pump"]
    phase_mono: float


class HpExecutor:
    """Deterministic 3-layer goal- and world-driven heat-pump executor."""

    def __init__(self, options: UserPlannerOptions | None = None) -> None:
        self.options: UserPlannerOptions = (
            options if options is not None else UserPlannerOptions()
        )
        self._primary_activity: PrimaryActivity = PrimaryActivity.IDLE
        self._secondary_activity: SecondaryActivity = SecondaryActivity.IDLE
        self._last_clock: tuple[float, int] | None = None
        self._pvc_ticks: int = 0

        self._defrost: _DefrostState | None = None
        self._last_defrost_ended_mono: float | None = None

        self._cv_active: bool = False
        self._cv_started_mono: float | None = None
        self._comp_stopped_mono: float | None = None
        self._kick: _StartKickState | None = None
        self._kick_stepdown: bool = False
        self._last_z1_write_mono: float | None = None
        self._last_z1_target_c: int | None = None
        self._step_down_mono: float | None = None

        self._dhw_active: bool = False
        self._dhw_started_mono: float | None = None
        self._dhw_comp_ran: bool = False
        self._dhw_seen_tank: bool = False
        self._dhw_just_completed: bool = False
        self._dhw_completed_intent_utc: int | None = None
        self._dhw_retry_after_mono: float | None = None
        self._last_dhw_pulse_mono: float | None = None

        self._drain_started_mono: float | None = None
        self._last_exercise_utc: int | None = None
        self._exercise: _ExerciseState | None = None

        self._valve_opened_mono: dict[zones.ZoneKey, float] = {}
        self._eeprom: EepromBudget = EepromBudget()
        self._harvest: BufferHarvestGuard = BufferHarvestGuard()

    @property
    def primary_activity(self) -> PrimaryActivity:
        """Current activity of the primary heat-pump circuit."""
        return self._primary_activity

    @property
    def secondary_activity(self) -> SecondaryActivity:
        """Current activity of the secondary EC-pump and floor-valve circuit."""
        return self._secondary_activity

    @property
    def dhw_just_completed(self) -> bool:
        """True iff the most recent `step()` finished DHW after seeing `'Tank'`."""
        return self._dhw_just_completed

    def update_options(self, options: UserPlannerOptions) -> None:
        """Updates active user planner options."""
        self.options = options

    def _clear_cv_state(self) -> None:
        self._cv_active = False
        self._cv_started_mono = None
        self._kick = None
        self._kick_stepdown = False

    def _clear_dhw_state(self) -> None:
        self._dhw_active = False
        self._dhw_started_mono = None
        self._dhw_comp_ran = False
        self._dhw_seen_tank = False
        self._last_dhw_pulse_mono = None

    def _clear_exercise(self) -> None:
        self._exercise = None

    def restore_from_persistence(
        self,
        persisted: ExecutionPersistenceState,
        utc_now: int,
        mono_now: float,
        live_telemetry: ExecutionTelemetry | None = None,
    ) -> None:
        """Restores physical guard timers with conservative `±60 s` NTP margins."""
        self._clear_cv_state()
        self._clear_dhw_state()
        self._clear_exercise()
        self._last_clock = (mono_now, utc_now)
        self._pvc_ticks = 0
        self._defrost = None
        self._dhw_just_completed = False
        self._dhw_completed_intent_utc = None
        self._dhw_retry_after_mono = None
        self._step_down_mono = None
        self._drain_started_mono = None
        self._valve_opened_mono = {}

        self._cv_started_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.run_started_utc, utc_now, mono_now
        )
        self._comp_stopped_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.run_stopped_utc, utc_now, mono_now
        )
        restored_defrost_ended_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.defrost_ended_utc, utc_now, mono_now
        )
        self._last_defrost_ended_mono = restored_defrost_ended_mono
        self._last_z1_write_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.last_z1_write_utc, utc_now, mono_now
        )
        self._last_z1_target_c = persisted.last_z1_target_c
        self._last_exercise_utc = persisted.last_summer_exercise_utc
        self._eeprom.restore(persisted.eeprom_write_timestamps_24h, utc_now)

        in_defrost_recovery = restored_defrost_ended_mono is not None and not (
            elapsed_at_least(mono_now, restored_defrost_ended_mono, DEFROST_RECOVERY_S)
        )
        if live_telemetry is not None and live_telemetry.wp_defrosting:
            self._defrost = _DefrostState(started_mono=mono_now, ended_mono=None)
            self._last_defrost_ended_mono = None
        elif in_defrost_recovery:
            self._defrost = _DefrostState(
                started_mono=mono_now,
                ended_mono=restored_defrost_ended_mono,
            )

        tel = live_telemetry
        open_online: list[zones.ZoneKey] = []
        if tel is None:
            self._cv_active = persisted.wp_currently_running
            restore_harvest = persisted.harvest_started_utc is not None
        else:
            f_comp = (
                float(tel.wp_compressor_freq_hz)
                if primitives.is_finite_float(tel.wp_compressor_freq_hz)
                else 0.0
            )
            open_online = [
                z
                for z in zones.CANONICAL_ZONE_KEYS
                if z.manifold_node_id not in tel.offline_manifolds
                and tel.valve_open_by_zone.get(z) is True
            ]
            heishamon_ready = (
                tel.heishamon_online
                and tel.wp_heating_mode is not None
                and tel.wp_z1_hvac_mode is not None
                and tel.dhw.wp_dhw_on is not None
            )
            if (
                not tel.wp_cooling_active
                and heishamon_ready
                and tel.wp_heating_mode == "direct"
            ):
                if tel.dhw.threeway_valve == "Tank":
                    self._dhw_active = True
                    self._dhw_started_mono = mono_now
                    self._dhw_seen_tank = True
                    self._dhw_comp_ran = f_comp >= COMPRESSOR_RUNNING_HZ
                elif tel.dhw.wp_dhw_on is True and tel.wp_z1_hvac_mode != "heat":
                    self._dhw_active = True
                    self._dhw_started_mono = mono_now
                    self._dhw_seen_tank = False
                    self._dhw_comp_ran = f_comp >= COMPRESSOR_RUNNING_HZ
                elif self._defrost is not None:
                    self._cv_active = persisted.wp_currently_running
                elif tel.wp_z1_hvac_mode == "heat" and (
                    f_comp >= COMPRESSOR_RUNNING_HZ
                    or (tel.ec_pump_on is True and persisted.wp_currently_running)
                ):
                    self._cv_active = True
                    if (
                        f_comp >= COMPRESSOR_RUNNING_HZ
                        and self._cv_started_mono is None
                    ):
                        self._cv_started_mono = mono_now
                elif (
                    persisted.wp_currently_running
                    and tel.wp_z1_hvac_mode != "heat"
                    and f_comp < COMPRESSOR_RUNNING_HZ
                ):
                    self._comp_stopped_mono = mono_now
                    self._cv_started_mono = None
            elif (
                not tel.wp_cooling_active
                and (self._defrost is not None or not heishamon_ready)
                and persisted.wp_currently_running
            ):
                self._cv_active = True

            restore_harvest = (
                persisted.harvest_started_utc is not None
                and tel.ec_pump_on is True
                and not self._cv_active
                and not tel.wp_cooling_active
            )

        self._harvest.restore(
            persisted.harvest_started_utc,
            persisted.harvest_stopped_utc,
            utc_now,
            mono_now,
            active_on_restore=restore_harvest,
            open_zones=open_online,
        )
        if tel is not None:
            flow_active = (
                self._defrost is not None
                or self._dhw_active
                or self._cv_active
                or self._harvest.active
                or tel.ec_pump_on is True
            )
            anchor = mono_now - VALVE_PREOPEN_S if flow_active else mono_now
            self._valve_opened_mono = {z: anchor for z in open_online}

        self._primary_activity, self._secondary_activity = (
            self._derive_restored_activities(mono_now, tel)
        )

    def _derive_restored_activities(
        self, mono_now: float, tel: ExecutionTelemetry | None
    ) -> tuple[PrimaryActivity, SecondaryActivity]:
        if self._defrost is not None:
            return PrimaryActivity.DEFROST_HOLD, SecondaryActivity.HOLD
        if tel is not None:
            if tel.wp_cooling_active:
                return PrimaryActivity.COOLING_PASSTHROUGH, SecondaryActivity.HOLD
            if (
                not tel.heishamon_online
                or tel.wp_heating_mode != "direct"
                or tel.wp_z1_hvac_mode is None
                or tel.dhw.wp_dhw_on is None
            ):
                return PrimaryActivity.SAFE_HOLD, SecondaryActivity.HOLD
        if self._dhw_active:
            primary = PrimaryActivity.DHW
        elif self._cv_active:
            primary = PrimaryActivity.CV_HEATING
        elif self._comp_stopped_mono is not None and not self._cooldown_ok(
            mono_now, frost_active=False
        ):
            primary = PrimaryActivity.COOLDOWN
        else:
            primary = PrimaryActivity.IDLE
        if self._cv_active:
            secondary = SecondaryActivity.CV_FLOW
        elif self._harvest.active:
            secondary = SecondaryActivity.BUFFER_HARVEST
        else:
            secondary = SecondaryActivity.IDLE
        return primary, secondary

    def export_persistence(
        self, utc_now: int | None = None, mono_now: float | None = None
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

        return ExecutionPersistenceState(
            wp_currently_running=self._cv_active,
            run_started_utc=_mono_to_utc(self._cv_started_mono),
            run_stopped_utc=_mono_to_utc(self._comp_stopped_mono),
            harvest_started_utc=_mono_to_utc(self._harvest.started_mono),
            harvest_stopped_utc=_mono_to_utc(self._harvest.stopped_mono),
            defrost_ended_utc=(
                ref_utc
                if (self._defrost is not None and self._defrost.ended_mono is None)
                else _mono_to_utc(
                    self._defrost.ended_mono
                    if self._defrost is not None
                    else self._last_defrost_ended_mono
                )
            ),
            last_z1_write_utc=_mono_to_utc(self._last_z1_write_mono),
            last_z1_target_c=self._last_z1_target_c,
            last_summer_exercise_utc=self._last_exercise_utc,
            eeprom_write_timestamps_24h=self._eeprom.export_timestamps(ref_utc),
        )

    def step(
        self,
        intent: ControlIntent,
        telemetry: ExecutionTelemetry,
        now_utc: int,
        monotonic_s: float,
        *,
        buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
        defer_planned_dhw: bool = False,
    ) -> ActuatorStepPlan:
        """Executes one deterministic 1-minute tick and emits a step plan."""
        self._last_clock = (monotonic_s, now_utc)
        self._dhw_just_completed = False
        self._eeprom.prune(now_utc)
        # Planner refreshes every 15 min while executor ticks every 1 min: latch
        # the completed intent timestamp so stale `dhw_run_requested` cannot
        # immediately re-trigger DHW until a newer intent arrives.
        if (
            self._dhw_completed_intent_utc is not None
            and intent.generated_utc != self._dhw_completed_intent_utc
        ):
            self._dhw_completed_intent_utc = None
        if not intent.dhw_run_requested:
            self._dhw_retry_after_mono = None

        ctx = self._prepare_step(
            intent,
            telemetry,
            now_utc,
            monotonic_s,
            buffer_offsets,
            defer_planned_dhw=defer_planned_dhw,
        )

        # Layer 1: Global hardware vetoes.
        veto = self._evaluate_global_vetoes(ctx)
        if veto is not None:
            return self._finalize_plan(ctx, veto, SecondaryActivity.HOLD)

        # Layer 2A: Primary heat-pump circuit reconciliation.
        primary = self._reconcile_primary(ctx)

        # Layer 2B: Secondary EC-pump and floor-valve reconciliation.
        was_harvest_active = self._harvest.active
        secondary = self._reconcile_secondary(ctx, primary)

        # Layer 3: Universal hydraulic invariant enforcement.
        secondary_activity = self._reconcile_hydraulics(
            ctx, secondary, was_harvest_active=was_harvest_active
        )

        self._apply_pending_dhw_target(ctx)
        return self._finalize_plan(ctx, primary.activity, secondary_activity)

    def _prepare_step(
        self,
        intent: ControlIntent,
        telemetry: ExecutionTelemetry,
        now_utc: int,
        monotonic_s: float,
        buffer_offsets: contracts.BufferSensorOffsets,
        *,
        defer_planned_dhw: bool,
    ) -> _StepContext:
        ctx = _StepContext(
            intent=intent,
            telemetry=telemetry,
            now_utc=now_utc,
            monotonic_s=monotonic_s,
            buffer_offsets=buffer_offsets,
            defer_planned_dhw=defer_planned_dhw,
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

    def _evaluate_global_vetoes(self, ctx: _StepContext) -> PrimaryActivity | None:
        """Layer 1: Defrost + 300 s recovery, cooling passthrough, and safe hold."""
        tel = ctx.telemetry

        # Priority 0: Defrost and 300 s post-defrost recovery.
        if tel.wp_defrosting:
            if self._defrost is None:
                self._defrost = _DefrostState(started_mono=ctx.monotonic_s)
            else:
                self._defrost.ended_mono = None
            self._last_defrost_ended_mono = None
            if self._kick is not None:
                self._kick.comp_mono = None
            ctx.add_reason(ReasonCode.DEFROST_ACTIVE)
            return PrimaryActivity.DEFROST_HOLD

        if self._defrost is not None:
            defrost = self._defrost
            if defrost.ended_mono is None:
                defrost.ended_mono = ctx.monotonic_s
            if not elapsed_at_least(
                ctx.monotonic_s, defrost.ended_mono, DEFROST_RECOVERY_S
            ):
                ctx.add_reason(ReasonCode.DEFROST_ACTIVE)
                return PrimaryActivity.DEFROST_HOLD
            defrost_dur_s = max(0.0, ctx.monotonic_s - defrost.started_mono)
            if self._kick is not None:
                self._kick.started_mono += defrost_dur_s
            if self._dhw_started_mono is not None and not self._dhw_seen_tank:
                self._dhw_started_mono += defrost_dur_s
            self._last_defrost_ended_mono = defrost.ended_mono
            self._defrost = None

        # Cooling passthrough: hands off actuators cleanly to native cooling.
        if tel.wp_cooling_active:
            self._clear_cv_state()
            self._clear_dhw_state()
            self._clear_exercise()
            self._drain_started_mono = None
            self._harvest.clear_active()
            ctx.add_reason(ReasonCode.WP_COOLING)
            return PrimaryActivity.COOLING_PASSTHROUGH

        # Safe Hold: compensation-curve mode interprets Z1 writes as curve
        # shifts (-5..+5) instead of absolute °C targets, and unavailable Z1 or
        # DHW state cannot be reconciled safely; refuse routine writes.
        if (
            not tel.heishamon_online
            or tel.wp_heating_mode != "direct"
            or tel.wp_z1_hvac_mode is None
            or tel.dhw.wp_dhw_on is None
        ):
            ctx.heating_mode_mismatch = tel.wp_heating_mode != "direct" and (
                tel.heishamon_online or tel.wp_heating_mode is not None
            )
            ctx.add_reason(ReasonCode.SAFE_HOLD)
            if (
                tel.heishamon_online
                and tel.wp_z1_hvac_mode is not None
                and ctx.pvc_overtemp_trip
            ):
                self._write_z1_mode(ctx, "off", is_stop_or_safety=True)
                if self._cv_active:
                    self._comp_stopped_mono = ctx.monotonic_s
                self._clear_cv_state()
            return PrimaryActivity.SAFE_HOLD

        return None

    def _reconcile_primary(self, ctx: _StepContext) -> _PrimaryDecision:
        """Layer 2A: Reconciles primary heat-pump circuit (DHW vs. CV vs. idle)."""
        # Latch CV compressor start before checking min-run for planned DHW.
        if (
            self._cv_active
            and self._kick is None
            and self._cv_started_mono is None
            and ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ
        ):
            self._cv_started_mono = ctx.monotonic_s
            self._comp_stopped_mono = None

        # Priority 1: DHW (completion/timeout, live Tank, active, or planned).
        dhw_decision = self._reconcile_dhw(ctx)
        if dhw_decision is not None:
            return dhw_decision

        # Priority 2: CV (currently active or newly requested).
        cv_just_stopped = False
        if self._cv_active:
            active_decision = self._step_active_cv(ctx)
            if active_decision is not None:
                return active_decision
            cv_just_stopped = True
        elif (
            ctx.intent.cv_run_requested
            and not ctx.pvc_overtemp_trip
            and ctx.requested_online_zones
            and ctx.dhw_mode_cmd != "off"
        ):
            if not self._cooldown_ok(
                ctx.monotonic_s, frost_active=ctx.frost_guard_active
            ):
                self._write_z1_mode(ctx, "off", is_stop_or_safety=True)
                ctx.add_reason(ReasonCode.MIN_OFF_COOLDOWN)
                return _PrimaryDecision(activity=PrimaryActivity.COOLDOWN)
            cap_blocks_start = (
                ctx.telemetry.wp_z1_hvac_mode != "heat"
                and not ctx.frost_guard_active
                and self._eeprom.is_cap_hit(self.options.eeprom_daily_cap)
            )
            if cap_blocks_start:
                ctx.eeprom_blocked_demand = True
            else:
                needs_heat_only = (
                    ctx.telemetry.wp_z1_hvac_mode != "heat"
                    and hp_guards.normalize_operating_mode(
                        ctx.telemetry.wp_operating_mode
                    )
                    in ("dhw_only", "heat_dhw")
                )
                if needs_heat_only or not self._preopen_ready(
                    ctx.requested_online_zones, ctx.monotonic_s
                ):
                    self._write_z1_mode(ctx, "off", is_stop_or_safety=True)
                    self._ensure_cv_heat_only_mode(ctx)
                    return _PrimaryDecision(
                        activity=PrimaryActivity.WAITING_VALVES,
                        cv_wants_valves=True,
                        cv_target_zones=tuple(ctx.requested_online_zones),
                        cv_running_or_kicking=False,
                    )
                return self._start_cv_or_kick(ctx)

        # Priority 3: IDLE / COOLDOWN.
        self._write_z1_mode(ctx, "off", is_stop_or_safety=True)
        if self._comp_stopped_mono is not None and not self._cooldown_ok(
            ctx.monotonic_s, frost_active=False
        ):
            ctx.add_reason(ReasonCode.MIN_OFF_COOLDOWN)
            return _PrimaryDecision(
                activity=PrimaryActivity.COOLDOWN,
                cv_just_stopped=cv_just_stopped,
            )
        return _PrimaryDecision(
            activity=PrimaryActivity.IDLE,
            cv_just_stopped=cv_just_stopped,
        )

    def _reconcile_dhw(self, ctx: _StepContext) -> _PrimaryDecision | None:
        """Reconciles DHW exit/timeout, entry/hold, and outside-DHW cleanup."""
        # First detect DHW completion, cancellation, or 900 s start timeout so
        # the same tick can continue cleanly.
        dhw_start_timed_out = (
            self._dhw_active
            and not self._dhw_seen_tank
            and ctx.telemetry.dhw.threeway_valve == "Room"
            and self._dhw_started_mono is not None
            and elapsed_at_least(
                ctx.monotonic_s, self._dhw_started_mono, DHW_START_TIMEOUT_S
            )
        )
        if (
            self._dhw_active
            and ctx.telemetry.dhw.threeway_valve == "Room"
            and (
                self._dhw_seen_tank
                or not ctx.intent.dhw_run_requested
                or dhw_start_timed_out
            )
        ):
            if dhw_start_timed_out and self._dhw_started_mono is not None:
                _LOGGER.warning(
                    "DHW start timed out after %.0f s waiting for 3-way valve Tank",
                    ctx.monotonic_s - self._dhw_started_mono,
                )
            completed_via_tank = self._dhw_seen_tank
            comp_ran = self._dhw_comp_ran or (
                ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ
            )
            self._clear_dhw_state()
            if completed_via_tank:
                self._dhw_just_completed = True
                self._dhw_completed_intent_utc = ctx.intent.generated_utc
                self._dhw_retry_after_mono = None
            elif dhw_start_timed_out:
                self._dhw_completed_intent_utc = ctx.intent.generated_utc
                self._dhw_retry_after_mono = ctx.monotonic_s + DHW_RETRY_BACKOFF_S
            self._write_dhw_mode(ctx, "off", is_stop_or_safety=True)
            if comp_ran:
                self._comp_stopped_mono = ctx.monotonic_s

        live_tank = ctx.telemetry.dhw.threeway_valve == "Tank"
        enter_dhw = live_tank or self._dhw_active
        if not enter_dhw and self._can_start_planned_dhw(ctx):
            enter_dhw = self._ensure_dhw_hw_on(ctx)
            if not enter_dhw and self._eeprom.is_cap_hit(self.options.eeprom_daily_cap):
                ctx.eeprom_blocked_demand = True
        if enter_dhw:
            cv_just_stopped = False
            was_cv_running = False
            if self._cv_active:
                was_cv_running = (
                    self._cv_started_mono is not None
                    or ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ
                )
                self._clear_cv_state()
                cv_just_stopped = True
            if not self._dhw_active:
                self._clear_dhw_state()
                self._dhw_started_mono = ctx.monotonic_s
            self._dhw_active = True
            if self._dhw_started_mono is None:
                self._dhw_started_mono = ctx.monotonic_s
            if live_tank:
                self._dhw_seen_tank = True
            self._dhw_comp_ran = (
                self._dhw_comp_ran
                or was_cv_running
                or (ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ)
            )
            if (
                ctx.telemetry.dhw.wp_dhw_on is True
                and ctx.telemetry.wp_z1_hvac_mode == "heat"
            ):
                self._write_z1_mode(ctx, "off", is_stop_or_safety=True)
            self._activate_dhw(ctx)
            ctx.add_reason(ReasonCode.DHW_ACTIVE)
            return _PrimaryDecision(
                activity=PrimaryActivity.DHW,
                cv_just_stopped=cv_just_stopped,
            )

        # Outside DHW, disable active DHW hardware while leaving dormant TOP4
        # ("DHW only" with z1=off, wh_on=False) untouched to save EEPROM writes.
        if ctx.telemetry.dhw.wp_dhw_on is True:
            self._write_dhw_mode(ctx, "off", is_stop_or_safety=True)
        return None

    def _step_active_cv(self, ctx: _StepContext) -> _PrimaryDecision | None:
        """Steps an active CV Start-Kick or CV heating session; `None` if stopped."""
        if self._kick is not None:
            kick_decision = self._step_start_kick(ctx, self._kick)
            if kick_decision is not None:
                return kick_decision
            if not self._cv_active:
                return None

        min_run_ok = self._cv_started_mono is None or elapsed_at_least(
            ctx.monotonic_s, self._cv_started_mono, self.options.min_run_s
        )
        if (
            ctx.pvc_overtemp_trip
            or not self._has_safe_cv_sink(ctx)
            or (not ctx.intent.cv_run_requested and min_run_ok)
        ):
            self._comp_stopped_mono = ctx.monotonic_s
            self._clear_cv_state()
            return None

        self._retry_cv_z1_heat(ctx)
        self._apply_cv_z1_target(ctx)
        return _PrimaryDecision(
            activity=PrimaryActivity.CV_HEATING,
            cv_wants_valves=True,
            cv_target_zones=self._resolve_cv_target_zones(ctx),
            cv_running_or_kicking=True,
        )

    def _step_start_kick(
        self, ctx: _StepContext, kick: _StartKickState
    ) -> _PrimaryDecision | None:
        """Steps Start-Kick; returns decision if still kicking, else `None`."""
        if ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ:
            if kick.comp_mono is None:
                kick.comp_mono = ctx.monotonic_s
        else:
            kick.comp_mono = None

        timed_out = (
            elapsed_at_least(ctx.monotonic_s, kick.started_mono, START_KICK_TIMEOUT_S)
            and ctx.compressor_freq_hz < COMPRESSOR_RUNNING_HZ
        )
        if (
            ctx.pvc_overtemp_trip
            or timed_out
            or (
                not ctx.intent.cv_run_requested
                and ctx.compressor_freq_hz < COMPRESSOR_RUNNING_HZ
            )
            or not self._has_safe_cv_sink(ctx)
        ):
            if timed_out:
                _LOGGER.warning(
                    "Start-Kick timed out after %.0f s (f_comp=%.1f Hz)",
                    ctx.monotonic_s - kick.started_mono,
                    ctx.compressor_freq_hz,
                )
            self._comp_stopped_mono = ctx.monotonic_s
            self._clear_cv_state()
            return None

        if elapsed_at_least(ctx.monotonic_s, kick.comp_mono, START_KICK_CONFIRM_S):
            self._cv_started_mono = kick.comp_mono
            self._kick = None
            self._comp_stopped_mono = None
            return None

        self._retry_cv_z1_heat(ctx)

        ctx.add_reason(ReasonCode.START_KICK)
        self._write_z1_target(
            ctx,
            kick.target_c,
            bypass_min=True,
            is_safety=ctx.frost_guard_active,
        )
        return _PrimaryDecision(
            activity=PrimaryActivity.CV_START_KICK,
            cv_wants_valves=True,
            cv_target_zones=self._resolve_cv_target_zones(ctx),
            cv_running_or_kicking=True,
        )

    def _retry_cv_z1_heat(self, ctx: _StepContext) -> None:
        """Retries Z1 heat for active CV, separating `heat_only` by 1 tick."""
        if ctx.dhw_mode_cmd == "off" or ctx.telemetry.wp_z1_hvac_mode == "heat":
            return
        if self._ensure_cv_heat_only_mode(ctx) and ctx.operating_mode != "heat_only":
            self._write_z1_mode(ctx, "heat", is_stop_or_safety=ctx.frost_guard_active)

    def _ensure_cv_heat_only_mode(self, ctx: _StepContext) -> bool:
        """Normalizes dormant `DHW only`/`Heat+DHW` to `heat_only` before Z1 heat."""
        if ctx.dhw_mode_cmd == "off":
            return False
        if ctx.telemetry.wp_z1_hvac_mode == "heat":
            return True
        if hp_guards.normalize_operating_mode(ctx.telemetry.wp_operating_mode) in (
            "dhw_only",
            "heat_dhw",
        ):
            return self._write_operating_mode(
                ctx, "heat_only", is_stop_or_safety=ctx.frost_guard_active
            )
        return True

    def _start_cv_or_kick(self, ctx: _StepContext) -> _PrimaryDecision:
        """Starts CV heating or warm-inlet Start-Kick (preconditions checked)."""
        self._write_z1_mode(ctx, "heat", is_stop_or_safety=ctx.frost_guard_active)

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

        self._clear_cv_state()
        self._cv_active = True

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
            self._kick = _StartKickState(started_mono=ctx.monotonic_s, target_c=init_t)
            self._kick_stepdown = init_t > target_c
            activity = PrimaryActivity.CV_START_KICK
            ctx.add_reason(ReasonCode.START_KICK)
        else:
            init_t = target_c
            if ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ:
                self._cv_started_mono = ctx.monotonic_s
                self._comp_stopped_mono = None
            activity = PrimaryActivity.CV_HEATING

        self._write_z1_target(
            ctx, init_t, bypass_min=True, is_safety=ctx.frost_guard_active
        )
        return _PrimaryDecision(
            activity=activity,
            cv_wants_valves=True,
            cv_target_zones=tuple(ctx.requested_online_zones),
            cv_running_or_kicking=True,
        )

    def _apply_cv_z1_target(self, ctx: _StepContext) -> None:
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

    def _reconcile_secondary(
        self, ctx: _StepContext, primary: _PrimaryDecision
    ) -> _SecondaryDecision:
        """Layer 2B: Reconciles secondary EC pump and floor-valve demand."""
        # Priority 1: Active or preopening CV heating.
        if primary.cv_wants_valves:
            self._harvest.clear_active()
            if primary.cv_running_or_kicking:
                self._harvest.clear_cooldown()
            self._clear_exercise()
            return _SecondaryDecision(
                mode="cv",
                desired_valves=primary.cv_target_zones,
                want_pump=primary.cv_running_or_kicking,
            )

        # Priority 2: Residual 200 L buffer harvesting (decoupled secondary loop).
        harvest_zones = self._harvest.evaluate(
            ctx.telemetry,
            ctx.intent,
            self.options,
            ctx.buffer_offsets,
            ctx.open_online_zones,
            ctx.monotonic_s,
            cv_just_stopped=primary.cv_just_stopped,
        )
        if harvest_zones:
            self._clear_exercise()
            ctx.add_reason(ReasonCode.BUFFER_HARVEST)
            ctx.harvest_zones = tuple(harvest_zones)
            return _SecondaryDecision(
                mode="harvest",
                desired_valves=tuple(harvest_zones),
                want_pump=True,
            )

        # Priority 3: Weekly summer valve and pump exercise.
        exercise_decision = self._evaluate_summer_exercise(ctx, primary)
        if exercise_decision is not None:
            return exercise_decision

        # Priority 4: Idle.
        return _SecondaryDecision(mode="idle")

    def _evaluate_summer_exercise(
        self, ctx: _StepContext, primary: _PrimaryDecision
    ) -> _SecondaryDecision | None:
        in_summer = (
            ctx.intent.mode.effective_mode is SystemMode.ZOMER
            and primary.activity is not PrimaryActivity.DHW
            and bool(ctx.online_zones)
        )
        if not in_summer:
            self._clear_exercise()
            return None

        exercise_due = (
            self._last_exercise_utc is None
            or (ctx.now_utc - self._last_exercise_utc) >= SUMMER_EXERCISE_INTERVAL_S
        )
        if self._exercise is None:
            if not (ctx.intent.summer_exercise_requested and exercise_due):
                return None
            self._exercise = _ExerciseState(phase="preopen", phase_mono=ctx.monotonic_s)

        exercise = self._exercise
        if exercise.phase == "preopen":
            all_open_ready = all(
                elapsed_at_least(
                    ctx.monotonic_s,
                    self._valve_opened_mono.get(z),
                    SUMMER_EXERCISE_PREOPEN_S,
                )
                for z in ctx.online_zones
            )
            preopen_elapsed = elapsed_at_least(
                ctx.monotonic_s, exercise.phase_mono, SUMMER_EXERCISE_PREOPEN_S
            )
            ready_to_pump = all_open_ready or (
                preopen_elapsed
                and self._preopen_ready(ctx.online_zones, ctx.monotonic_s)
            )
            if preopen_elapsed and not ready_to_pump:
                self._clear_exercise()
                return None
            if ready_to_pump:
                exercise.phase = "pump"
                exercise.phase_mono = ctx.monotonic_s
            ctx.add_reason(ReasonCode.SUMMER_EXERCISE)
            return _SecondaryDecision(
                mode="exercise",
                desired_valves=tuple(ctx.online_zones),
                want_pump=ready_to_pump,
            )

        if elapsed_at_least(
            ctx.monotonic_s, exercise.phase_mono, SUMMER_EXERCISE_PUMP_S
        ):
            self._last_exercise_utc = ctx.now_utc
            self._clear_exercise()
            return None

        ctx.add_reason(ReasonCode.SUMMER_EXERCISE)
        return _SecondaryDecision(
            mode="exercise",
            desired_valves=tuple(ctx.online_zones),
            want_pump=True,
        )

    def _reconcile_hydraulics(
        self,
        ctx: _StepContext,
        secondary: _SecondaryDecision,
        *,
        was_harvest_active: bool,
    ) -> SecondaryActivity:
        """Layer 3: Enforces 228 s preopen, hot-swap overlap, and 5 s drain."""
        desired_valves = secondary.desired_valves
        desired_set = set(desired_valves)
        desired_ready = self._preopen_ready(desired_valves, ctx.monotonic_s)
        pump_is_on = ctx.telemetry.ec_pump_on is True
        active_map: dict[str, SecondaryActivity] = {
            "cv": SecondaryActivity.CV_FLOW,
            "harvest": SecondaryActivity.BUFFER_HARVEST,
            "exercise": SecondaryActivity.SUMMER_EXERCISE,
        }
        stopped_activity = (
            SecondaryActivity.SUMMER_EXERCISE
            if secondary.mode == "exercise"
            else (
                SecondaryActivity.PREOPENING
                if desired_valves
                else SecondaryActivity.IDLE
            )
        )

        # Desired flow ready: cancel any active drain and drive pump immediately.
        if secondary.want_pump and desired_ready:
            self._drain_started_mono = None
            self._set_outputs(
                ctx,
                pump=True,
                open_zones=desired_valves,
                close_zones=[z for z in ctx.open_online_zones if z not in desired_set],
            )
            return active_map[secondary.mode]

        # Hot-swap overlap while pump is running (only with a safe >= 228 s valve).
        if (
            secondary.want_pump
            and pump_is_on
            and self._drain_started_mono is None
            and (held_zone := self._select_overlap_valve(ctx)) is not None
        ):
            self._set_outputs(
                ctx,
                pump=True,
                open_zones=desired_valves,
                close_zones=[
                    z
                    for z in ctx.open_online_zones
                    if z not in desired_set and z is not held_zone
                ],
            )
            return active_map[secondary.mode]

        # Pump on (or draining) with no safe hot-swap path: 5 s / 10 s drain.
        if self._drain_started_mono is not None or (
            pump_is_on and bool(ctx.open_online_zones)
        ):
            if not self._step_drain(ctx):
                ctx.harvest_zones = ()
                if secondary.mode == "harvest":
                    if ReasonCode.BUFFER_HARVEST in ctx.reasons:
                        ctx.reasons.remove(ReasonCode.BUFFER_HARVEST)
                    if not was_harvest_active:
                        self._harvest.clear_active()
                return SecondaryActivity.DRAINING
            self._set_outputs(
                ctx,
                pump=False,
                open_zones=desired_valves,
                close_zones=[z for z in ctx.open_online_zones if z not in desired_set],
            )
            return stopped_activity

        # Pump is off (or no valves are open): apply desired valve diff directly.
        self._set_outputs(
            ctx,
            pump=False,
            open_zones=desired_valves,
            close_zones=[z for z in ctx.open_online_zones if z not in desired_set],
        )
        return stopped_activity

    def _select_overlap_valve(self, ctx: _StepContext) -> zones.ZoneKey | None:
        """Selects a safe `>= 228 s` preopened valve to hold during hot-swap."""
        if not ctx.open_online_zones:
            return None
        if (
            not ctx.pvc_overtemp_trip
            and zones.ZoneKey.WK in ctx.open_online_zones
            and self._preopen_ready((zones.ZoneKey.WK,), ctx.monotonic_s)
        ):
            return zones.ZoneKey.WK
        preopened = [
            z
            for z in ctx.open_online_zones
            if not (ctx.pvc_overtemp_trip and z is zones.ZoneKey.WK)
            and self._preopen_ready((z,), ctx.monotonic_s)
        ]
        if not preopened:
            return None
        return min(
            preopened, key=lambda z: self._valve_opened_mono.get(z, ctx.monotonic_s)
        )

    def _step_drain(self, ctx: _StepContext) -> bool:
        """Advances pump-stop coast-down drain; returns True when safe to close."""
        if self._drain_started_mono is None:
            self._drain_started_mono = ctx.monotonic_s
        start = self._drain_started_mono
        if elapsed_at_least(ctx.monotonic_s, start, PUMP_STOP_DRAIN_S) and (
            ctx.telemetry.ec_pump_on is False
            or elapsed_at_least(ctx.monotonic_s, start, PUMP_STOP_DRAIN_MAX_WAIT_S)
        ):
            self._drain_started_mono = None
            return True
        self._set_outputs(ctx, pump=False)
        ctx.follow_up_s = _drain_follow_up_s(ctx.monotonic_s, start)
        return False

    def _apply_pending_dhw_target(self, ctx: _StepContext) -> None:
        target_c = ctx.intent.dhw_target_temp_c
        if target_c is None or ctx.telemetry.dhw.threeway_valve == "Tank":
            return
        raw = ctx.telemetry.dhw.heishamon_dhw_target_c
        cur = round(raw) if primitives.is_finite_float(raw) else None
        if ctx.dhw_target_c == target_c or cur == target_c:
            return
        if self._authorize_eeprom(ctx, f"dhw_target_c={target_c}"):
            ctx.dhw_target_c = target_c

    def _ensure_dhw_hw_on(self, ctx: _StepContext) -> bool:
        """Enables DHW hardware via a single write (CV->dhw_only or IDLE->wh on)."""
        if (
            ctx.telemetry.dhw.wp_dhw_on is True
            or ctx.operating_mode == "dhw_only"
            or ctx.dhw_mode_cmd == "on"
        ):
            return True
        if (
            ctx.telemetry.wp_z1_hvac_mode == "heat"
            and hp_guards.normalize_operating_mode(ctx.telemetry.wp_operating_mode)
            != "dhw_only"
        ):
            return self._write_operating_mode(ctx, "dhw_only")
        return self._write_dhw_mode(ctx, "on")

    def _activate_dhw(self, ctx: _StepContext) -> None:
        if not ctx.intent.dhw_run_requested:
            return
        self._ensure_dhw_hw_on(ctx)
        auto_fallback_due = (
            ctx.telemetry.dhw.wp_dhw_on is True
            and ctx.telemetry.dhw.threeway_valve == "Room"
            and self._dhw_started_mono is not None
            and elapsed_at_least(
                ctx.monotonic_s, self._dhw_started_mono, DHW_FORCE_PULSE_INTERVAL_S
            )
        )
        pulse_wanted = ctx.intent.dhw_force_pulse or auto_fallback_due
        if (
            pulse_wanted
            and ctx.telemetry.dhw.threeway_valve != "Tank"
            and (
                self._last_dhw_pulse_mono is None
                or elapsed_at_least(
                    ctx.monotonic_s,
                    self._last_dhw_pulse_mono,
                    DHW_FORCE_PULSE_INTERVAL_S,
                )
            )
        ):
            ctx.force_dhw_pulse = True
            self._last_dhw_pulse_mono = ctx.monotonic_s

    def _has_safe_cv_sink(self, ctx: _StepContext) -> bool:
        candidates = list(
            dict.fromkeys([*ctx.open_online_zones, *ctx.requested_online_zones])
        )
        return bool(
            self._harvest.filter_safe_valves(
                candidates,
                ctx.telemetry,
                ctx.intent,
                self.options,
                check_pvc=False,
                min_overheat_margin_c=hp_guards.CV_EMERGENCY_OVERHEAT_MARGIN_C,
            )
        )

    def _resolve_cv_target_zones(self, ctx: _StepContext) -> tuple[zones.ZoneKey, ...]:
        if ctx.requested_online_zones:
            return tuple(ctx.requested_online_zones)
        return tuple(
            self._harvest.filter_safe_valves(
                ctx.open_online_zones,
                ctx.telemetry,
                ctx.intent,
                self.options,
                check_pvc=False,
                min_overheat_margin_c=hp_guards.CV_EMERGENCY_OVERHEAT_MARGIN_C,
            )
        )

    def _resolve_goal_c(self, intent: ControlIntent) -> int:
        raw = (
            round(intent.t_sup_target_c)
            if intent.t_sup_target_c is not None
            else self.options.watchdog_fallback_t_sup_c
        )
        return max(self.options.t_sup_min_c, min(self.options.t_sup_max_c, int(raw)))

    def _can_start_planned_dhw(self, ctx: _StepContext) -> bool:
        if (
            not ctx.intent.dhw_run_requested
            or ctx.defer_planned_dhw
            or ctx.telemetry.dhw.sonoff_heater_on is True
            or self._dhw_completed_intent_utc == ctx.intent.generated_utc
            or (
                self._dhw_retry_after_mono is not None
                and ctx.monotonic_s < self._dhw_retry_after_mono - hp_guards.MONO_EPS_S
            )
        ):
            return False
        if self._cv_active:
            if self._kick is not None:
                return False
            return self._cv_started_mono is None or elapsed_at_least(
                ctx.monotonic_s, self._cv_started_mono, self.options.min_run_s
            )
        if not self._cooldown_ok(ctx.monotonic_s, frost_active=False):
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

    def _authorize_eeprom(
        self,
        ctx: _StepContext,
        label: str,
        *,
        is_stop_or_safety: bool = False,
    ) -> bool:
        return self._eeprom.authorize_write(
            ctx.now_utc,
            self.options.eeprom_daily_cap,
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
        if not self._authorize_eeprom(
            ctx, f"z1_hvac_mode={desired}", is_stop_or_safety=is_stop_or_safety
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
        if not self._authorize_eeprom(
            ctx, f"operating_mode={desired}", is_stop_or_safety=is_stop_or_safety
        ):
            return False
        ctx.operating_mode = desired
        return True

    def _write_dhw_mode(
        self,
        ctx: _StepContext,
        desired: Literal["on", "off"],
        *,
        is_stop_or_safety: bool = False,
    ) -> bool:
        if ctx.dhw_mode_cmd == desired or (ctx.telemetry.dhw.wp_dhw_on is True) == (
            desired == "on"
        ):
            return True
        if not self._authorize_eeprom(
            ctx, f"dhw_mode={desired}", is_stop_or_safety=is_stop_or_safety
        ):
            return False
        ctx.dhw_mode_cmd = desired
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
            and not elapsed_at_least(
                ctx.monotonic_s,
                self._last_z1_write_mono,
                self.options.eeprom_min_interval_s,
            )
        ):
            return False
        if ctx.z1_target_c != clamped:
            if not self._authorize_eeprom(
                ctx, f"z1_target_c={clamped}", is_stop_or_safety=is_safety
            ):
                return False
            ctx.z1_target_c = clamped
        self._last_z1_write_mono = ctx.monotonic_s
        self._last_z1_target_c = clamped
        return True

    def _set_outputs(
        self,
        ctx: _StepContext,
        *,
        pump: bool | None = None,
        open_zones: Sequence[zones.ZoneKey] = (),
        close_zones: Sequence[zones.ZoneKey] = (),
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

    def _finalize_plan(
        self,
        ctx: _StepContext,
        primary_activity: PrimaryActivity,
        secondary_activity: SecondaryActivity,
    ) -> ActuatorStepPlan:
        self._primary_activity = primary_activity
        self._secondary_activity = secondary_activity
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
            primary_activity=primary_activity,
            secondary_activity=secondary_activity,
            desired=desired,
            wp_z1_mode_cmd=ctx.z1_hvac_mode,
            wp_z1_target_cmd=ctx.z1_target_c,
            wp_operating_mode_cmd=ctx.operating_mode,
            wp_dhw_mode_cmd=ctx.dhw_mode_cmd,
            wp_force_dhw_cmd=ctx.force_dhw_pulse,
            wp_dhw_target_cmd=ctx.dhw_target_c,
            ec_pump_cmd=ctx.ec_pump_on,
            valve_cmds=dict(ctx.valve_commands),
            harvest_zones=ctx.harvest_zones,
            follow_up_delay_s=ctx.follow_up_s,
            eeprom_writes_24h=self._eeprom.writes_24h,
            eeprom_cap_hit=self._eeprom.is_cap_hit(cap),
            eeprom_blocked_demand=ctx.eeprom_blocked_demand,
            eeprom_warning=self._eeprom.is_warning(cap),
            heating_mode_mismatch=ctx.heating_mode_mismatch,
            reasons=tuple(ctx.reasons),
        )
