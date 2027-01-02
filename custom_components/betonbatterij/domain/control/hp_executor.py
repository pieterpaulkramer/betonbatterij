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
from dataclasses import dataclass, field, replace
from typing import Final, Literal

from .. import contracts, primitives, zones
from ..control_contracts import (
    ActuatorStepPlan,
    ControlIntent,
    DesiredActuatorState,
    ExecutionPersistenceState,
    ExecutionTelemetry,
    PrimaryActivity,
    ReasonCode,
    SecondaryActivity,
    SystemMode,
    UserPlannerOptions,
    ValveIntentKind,
    WpOperatingModeCommand,
)
from ..physics import building
from . import hp_guards
from .hp_guards import (
    TEMP_EPS_C,
    BufferHarvestGuard,
    DhwSessionTracker,
    EepromBudget,
    elapsed_at_least,
)

_LOGGER = logging.getLogger(__name__)
_DEFAULT_BUFFER_OFFSETS: contracts.BufferSensorOffsets = contracts.BufferSensorOffsets()

VALVE_PREOPEN_S: float = building.WAX_VALVE_OPEN_TIME_S
PUMP_STOP_DRAIN_S: float = 5.0
PUMP_STOP_DRAIN_MAX_WAIT_S: float = 10.0
PUMP_STOP_DRAIN_RETRY_S: float = 2.0
DEFROST_RECOVERY_S: float = 300.0
PVC_IMMEDIATE_DELTA_C: float = 0.1
PVC_DEBOUNCE_TICKS: Final[int] = 2
SUMMER_EXERCISE_INTERVAL_S: int = primitives.SUMMER_EXERCISE_INTERVAL_S
COMPRESSOR_RUNNING_HZ: float = 15.0
START_KICK_TIMEOUT_S: float = 900.0
START_KICK_CONFIRM_S: float = 120.0
START_KICK_INLET_MARGIN_C: float = 3.0
STEP_DOWN_INTERVAL_S: float = 300.0
STEP_DOWN_OUTLET_MARGIN_C: float = 0.50
SUMMER_EXERCISE_PREOPEN_S: float = 240.0
SUMMER_EXERCISE_PUMP_S: float = 300.0


def _finite_compressor_freq_hz(telemetry: ExecutionTelemetry) -> float:
    """Returns finite compressor frequency in Hz, defaulting to `0.0`."""
    return (
        float(telemetry.wp_compressor_freq_hz)
        if primitives.is_finite_float(telemetry.wp_compressor_freq_hz)
        else 0.0
    )


def _is_heishamon_available(telemetry: ExecutionTelemetry) -> bool:
    """True when HeishaMon is online with heating mode, power, and op mode."""
    return (
        telemetry.heishamon_online
        and telemetry.wp_heating_mode is not None
        and telemetry.wp_heatpump_on is not None
        and telemetry.wp_operating_mode is not None
    )


def _is_heishamon_direct_ready(telemetry: ExecutionTelemetry) -> bool:
    """True when HeishaMon is available and in direct flow-temperature mode."""
    return _is_heishamon_available(telemetry) and telemetry.wp_heating_mode == "direct"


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
    heatpump_on: bool | None = None
    z1_target_c: int | None = None
    operating_mode: WpOperatingModeCommand | None = None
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


@dataclass(frozen=True, slots=True)
class _StartKickState:
    """Active warm-inlet Start-Kick session (excludes post-kick `kick_stepdown`)."""

    started_mono: float
    target_c: int
    comp_mono: float | None = None


@dataclass(frozen=True, slots=True)
class _CvSession:
    """Active CV heating or Start-Kick session state."""

    started_mono: float | None = None
    kick: _StartKickState | None = None
    kick_stepdown: bool = False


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

        self._cv: _CvSession | None = None
        self._comp_stopped_mono: float | None = None
        self._last_z1_write_mono: float | None = None
        self._last_z1_target_c: int | None = None
        self._step_down_mono: float | None = None

        self._dhw: DhwSessionTracker = DhwSessionTracker()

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
        return self._dhw.just_completed

    def update_options(self, options: UserPlannerOptions) -> None:
        """Updates active user planner options."""
        self.options = options

    def _clear_exercise(self) -> None:
        self._exercise = None

    @classmethod
    def from_persistence(
        cls,
        persisted: ExecutionPersistenceState,
        utc_now: int,
        mono_now: float,
        *,
        options: UserPlannerOptions | None = None,
        live_telemetry: ExecutionTelemetry | None = None,
    ) -> HpExecutor:
        """Constructs an executor restored with conservative `±60 s` NTP margins."""
        restored_cv_started_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.run_started_utc, utc_now, mono_now
        )
        comp_stopped_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.run_stopped_utc, utc_now, mono_now
        )
        restored_defrost_ended_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.defrost_ended_utc, utc_now, mono_now
        )
        last_defrost_ended_mono = restored_defrost_ended_mono
        last_z1_write_mono = hp_guards.reconstruct_min_guard_mono(
            persisted.last_z1_write_utc, utc_now, mono_now
        )
        eeprom = EepromBudget.from_persisted(
            persisted.eeprom_write_timestamps_24h, utc_now
        )

        in_defrost_recovery = restored_defrost_ended_mono is not None and not (
            elapsed_at_least(mono_now, restored_defrost_ended_mono, DEFROST_RECOVERY_S)
        )
        defrost: _DefrostState | None = None
        if live_telemetry is not None and live_telemetry.wp_defrosting:
            defrost = _DefrostState(started_mono=mono_now, ended_mono=None)
            last_defrost_ended_mono = None
        elif in_defrost_recovery:
            defrost = _DefrostState(
                started_mono=mono_now,
                ended_mono=restored_defrost_ended_mono,
            )

        tel = live_telemetry
        open_online: list[zones.ZoneKey] = []
        cv: _CvSession | None = None
        dhw = DhwSessionTracker()
        if tel is None:
            if persisted.wp_currently_running:
                cv = _CvSession(started_mono=restored_cv_started_mono)
            restore_harvest = persisted.harvest_started_utc is not None
        else:
            f_comp = _finite_compressor_freq_hz(tel)
            open_online = [
                z
                for z in zones.CANONICAL_ZONE_KEYS
                if z.manifold_node_id not in tel.offline_manifolds
                and tel.valve_open_by_zone.get(z) is True
            ]
            op_mode = hp_guards.normalize_operating_mode(tel.wp_operating_mode)
            if not tel.wp_cooling_active and _is_heishamon_direct_ready(tel):
                if tel.dhw.threeway_valve == "Tank":
                    dhw = DhwSessionTracker.from_restored_session(
                        started_mono=mono_now,
                        seen_tank=True,
                        comp_ran=f_comp >= COMPRESSOR_RUNNING_HZ,
                    )
                elif tel.wp_heatpump_on is True and op_mode == "dhw_only":
                    dhw = DhwSessionTracker.from_restored_session(
                        started_mono=mono_now,
                        seen_tank=False,
                        comp_ran=f_comp >= COMPRESSOR_RUNNING_HZ,
                    )
                elif defrost is not None:
                    if persisted.wp_currently_running:
                        cv = _CvSession(started_mono=restored_cv_started_mono)
                elif (
                    tel.wp_heatpump_on is True
                    and op_mode in ("heat_only", "heat_dhw")
                    and (
                        f_comp >= COMPRESSOR_RUNNING_HZ
                        or (tel.ec_pump_on is True and persisted.wp_currently_running)
                    )
                ):
                    cv_started = (
                        mono_now
                        if f_comp >= COMPRESSOR_RUNNING_HZ
                        and restored_cv_started_mono is None
                        else restored_cv_started_mono
                    )
                    cv = _CvSession(started_mono=cv_started)
                elif (
                    persisted.wp_currently_running
                    and tel.wp_heatpump_on is not True
                    and f_comp < COMPRESSOR_RUNNING_HZ
                ):
                    comp_stopped_mono = mono_now
            elif (
                not tel.wp_cooling_active
                and (defrost is not None or not _is_heishamon_available(tel))
                and persisted.wp_currently_running
            ):
                cv = _CvSession(started_mono=restored_cv_started_mono)

            restore_harvest = (
                persisted.harvest_started_utc is not None
                and tel.ec_pump_on is True
                and cv is None
                and not tel.wp_cooling_active
            )

        harvest = BufferHarvestGuard.from_persisted(
            persisted.harvest_started_utc,
            persisted.harvest_stopped_utc,
            utc_now,
            mono_now,
            active_on_restore=restore_harvest,
            open_zones=open_online,
        )

        executor = cls(options)
        executor._eeprom = eeprom
        executor._harvest = harvest
        executor._dhw = dhw
        executor._last_clock = (mono_now, utc_now)
        executor._defrost = defrost
        executor._last_defrost_ended_mono = last_defrost_ended_mono
        executor._cv = cv
        executor._comp_stopped_mono = comp_stopped_mono
        executor._last_z1_write_mono = last_z1_write_mono
        executor._last_z1_target_c = persisted.last_z1_target_c
        executor._last_exercise_utc = persisted.last_summer_exercise_utc
        if tel is not None:
            flow_active = (
                defrost is not None
                or dhw.active
                or cv is not None
                or harvest.active
                or tel.ec_pump_on is True
            )
            anchor = mono_now - VALVE_PREOPEN_S if flow_active else mono_now
            executor._valve_opened_mono = {z: anchor for z in open_online}

        executor._primary_activity, executor._secondary_activity = (
            executor._derive_restored_activities(mono_now, tel)
        )
        return executor

    def _derive_restored_activities(
        self, mono_now: float, tel: ExecutionTelemetry | None
    ) -> tuple[PrimaryActivity, SecondaryActivity]:
        if self._defrost is not None:
            return PrimaryActivity.DEFROST_HOLD, SecondaryActivity.HOLD
        if tel is not None:
            if tel.wp_cooling_active:
                return PrimaryActivity.COOLING_PASSTHROUGH, SecondaryActivity.HOLD
            if not _is_heishamon_direct_ready(tel):
                return PrimaryActivity.SAFE_HOLD, SecondaryActivity.HOLD
        if self._dhw.active:
            primary = PrimaryActivity.DHW
        elif self._cv is not None:
            primary = PrimaryActivity.CV_HEATING
        elif self._comp_stopped_mono is not None and not self._cooldown_ok(
            mono_now, frost_active=False
        ):
            primary = PrimaryActivity.COOLDOWN
        else:
            primary = PrimaryActivity.IDLE
        if self._cv is not None:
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
            wp_currently_running=self._cv is not None,
            run_started_utc=_mono_to_utc(
                self._cv.started_mono if self._cv is not None else None
            ),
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
        buffer_offsets: contracts.BufferSensorOffsets = _DEFAULT_BUFFER_OFFSETS,
        defer_planned_dhw: bool = False,
    ) -> ActuatorStepPlan:
        """Executes one deterministic 1-minute tick and emits a step plan."""
        self._last_clock = (monotonic_s, now_utc)
        self._dhw.begin_tick(intent)
        self._eeprom.prune(now_utc)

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
            or self._pvc_ticks >= PVC_DEBOUNCE_TICKS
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

        ctx.compressor_freq_hz = _finite_compressor_freq_hz(telemetry)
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
            if self._cv is not None and self._cv.kick is not None:
                self._cv = replace(
                    self._cv, kick=replace(self._cv.kick, comp_mono=None)
                )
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
            if self._cv is not None and self._cv.kick is not None:
                self._cv = replace(
                    self._cv,
                    kick=replace(
                        self._cv.kick,
                        started_mono=self._cv.kick.started_mono + defrost_dur_s,
                    ),
                )
            self._dhw.shift_for_defrost(defrost_dur_s)
            self._last_defrost_ended_mono = defrost.ended_mono
            self._defrost = None

        # Cooling passthrough: hands off actuators cleanly to native cooling.
        if tel.wp_cooling_active:
            self._cv = None
            self._dhw.clear_session()
            self._clear_exercise()
            self._drain_started_mono = None
            self._harvest.clear_active()
            ctx.add_reason(ReasonCode.WP_COOLING)
            return PrimaryActivity.COOLING_PASSTHROUGH

        # Safe Hold: compensation-curve mode interprets Z1 writes as curve
        # shifts (-5..+5) instead of absolute °C targets, and unavailable
        # heatpump_state or operating_mode cannot be reconciled safely.
        if not _is_heishamon_direct_ready(tel):
            ctx.heating_mode_mismatch = tel.wp_heating_mode != "direct" and (
                tel.heishamon_online or tel.wp_heating_mode is not None
            )
            ctx.add_reason(ReasonCode.SAFE_HOLD)
            if (
                tel.heishamon_online
                and tel.wp_heatpump_on is not None
                and ctx.pvc_overtemp_trip
            ):
                self._write_heatpump(ctx, desired=False, is_stop_or_safety=True)
                if self._cv is not None:
                    self._comp_stopped_mono = ctx.monotonic_s
                self._cv = None
            return PrimaryActivity.SAFE_HOLD

        return None

    def _reconcile_primary(self, ctx: _StepContext) -> _PrimaryDecision:
        """Layer 2A: Reconciles primary heat-pump circuit (DHW vs. CV vs. idle)."""
        # Latch CV compressor start before checking min-run for planned DHW.
        if (
            self._cv is not None
            and self._cv.kick is None
            and self._cv.started_mono is None
            and ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ
        ):
            self._cv = replace(self._cv, started_mono=ctx.monotonic_s)
            self._comp_stopped_mono = None

        # Priority 1: DHW (completion/timeout, live Tank, active, or planned).
        dhw_decision = self._reconcile_dhw(ctx)
        if dhw_decision is not None:
            return dhw_decision

        # Priority 2: CV (currently active or newly requested).
        cv_just_stopped = False
        if self._cv is not None:
            active_decision = self._step_active_cv(ctx, self._cv)
            if active_decision is not None:
                return active_decision
            cv_just_stopped = True
        elif (
            ctx.intent.cv_run_requested
            and not ctx.pvc_overtemp_trip
            and ctx.requested_online_zones
            and ctx.heatpump_on is not False
        ):
            if not self._cooldown_ok(
                ctx.monotonic_s, frost_active=ctx.frost_guard_active
            ):
                self._write_heatpump(ctx, desired=False, is_stop_or_safety=True)
                ctx.add_reason(ReasonCode.MIN_OFF_COOLDOWN)
                return _PrimaryDecision(activity=PrimaryActivity.COOLDOWN)
            cap_blocks_start = (
                ctx.telemetry.wp_heatpump_on is not True
                and not ctx.frost_guard_active
                and self._eeprom.is_cap_hit(self.options.eeprom_daily_cap)
            )
            if cap_blocks_start:
                ctx.eeprom_blocked_demand = True
            else:
                needs_heat_only = (
                    hp_guards.normalize_operating_mode(ctx.telemetry.wp_operating_mode)
                    != "heat_only"
                )
                if needs_heat_only or not self._preopen_ready(
                    ctx.requested_online_zones, ctx.monotonic_s
                ):
                    self._write_heatpump(ctx, desired=False, is_stop_or_safety=True)
                    if needs_heat_only:
                        self._write_operating_mode(
                            ctx,
                            "heat_only",
                            is_stop_or_safety=ctx.frost_guard_active,
                        )
                    return _PrimaryDecision(
                        activity=PrimaryActivity.WAITING_VALVES,
                        cv_wants_valves=True,
                        cv_target_zones=tuple(ctx.requested_online_zones),
                        cv_running_or_kicking=False,
                    )
                return self._start_cv_or_kick(ctx)

        # Priority 3: IDLE / COOLDOWN.
        self._write_heatpump(ctx, desired=False, is_stop_or_safety=True)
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
        """Reconciles DHW exit/timeout and active or planned DHW entry/hold."""
        # First detect DHW completion, cancellation, or 900 s start timeout so
        # the same tick can continue cleanly.
        comp_running = ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ
        exit_outcome = self._dhw.check_exit(
            threeway_valve=ctx.telemetry.dhw.threeway_valve,
            dhw_run_requested=ctx.intent.dhw_run_requested,
            intent_generated_utc=ctx.intent.generated_utc,
            comp_running=comp_running,
            monotonic_s=ctx.monotonic_s,
        )
        if exit_outcome is not None:
            self._write_heatpump(ctx, desired=False, is_stop_or_safety=True)
            if exit_outcome.comp_ran:
                self._comp_stopped_mono = ctx.monotonic_s

        live_tank = ctx.telemetry.dhw.threeway_valve == "Tank"
        enter_dhw = live_tank or self._dhw.active
        if not enter_dhw and self._can_start_planned_dhw(ctx):
            enter_dhw = self._ensure_dhw_hw_on(ctx)
            if not enter_dhw and self._eeprom.is_cap_hit(self.options.eeprom_daily_cap):
                ctx.eeprom_blocked_demand = True
        if not enter_dhw:
            return None

        cv_just_stopped = False
        was_cv_running = False
        if self._cv is not None:
            was_cv_running = self._cv.started_mono is not None or comp_running
            self._cv = None
            cv_just_stopped = True
        self._dhw.observe_active(
            monotonic_s=ctx.monotonic_s,
            live_tank=live_tank,
            comp_running=was_cv_running or comp_running,
        )
        self._activate_dhw(ctx)
        ctx.add_reason(ReasonCode.DHW_ACTIVE)
        return _PrimaryDecision(
            activity=PrimaryActivity.DHW,
            cv_just_stopped=cv_just_stopped,
        )

    def _step_active_cv(
        self, ctx: _StepContext, cv: _CvSession
    ) -> _PrimaryDecision | None:
        """Steps an active CV Start-Kick or CV heating session; `None` if stopped."""
        if cv.kick is not None:
            kick_decision = self._step_start_kick(ctx, cv, cv.kick)
            if kick_decision is not None:
                return kick_decision
            if self._cv is None:
                return None
            cv = self._cv

        min_run_ok = cv.started_mono is None or elapsed_at_least(
            ctx.monotonic_s, cv.started_mono, self.options.min_run_s
        )
        if (
            ctx.pvc_overtemp_trip
            or not self._has_safe_cv_sink(ctx)
            or (not ctx.intent.cv_run_requested and min_run_ok)
        ):
            self._comp_stopped_mono = ctx.monotonic_s
            self._cv = None
            return None

        self._ensure_cv_hw_on(ctx)
        self._apply_cv_z1_target(ctx, cv)
        return _PrimaryDecision(
            activity=PrimaryActivity.CV_HEATING,
            cv_wants_valves=True,
            cv_target_zones=self._resolve_cv_target_zones(ctx),
            cv_running_or_kicking=True,
        )

    def _step_start_kick(
        self, ctx: _StepContext, cv: _CvSession, kick: _StartKickState
    ) -> _PrimaryDecision | None:
        """Steps Start-Kick; returns decision if still kicking, else `None`."""
        if ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ:
            if kick.comp_mono is None:
                kick = replace(kick, comp_mono=ctx.monotonic_s)
        elif kick.comp_mono is not None:
            kick = replace(kick, comp_mono=None)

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
            self._cv = None
            return None

        if elapsed_at_least(ctx.monotonic_s, kick.comp_mono, START_KICK_CONFIRM_S):
            self._cv = replace(cv, started_mono=kick.comp_mono, kick=None)
            self._comp_stopped_mono = None
            return None

        self._cv = replace(cv, kick=kick)
        self._ensure_cv_hw_on(ctx)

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

    def _ensure_cv_hw_on(self, ctx: _StepContext) -> None:
        """Ensures `TOP4` is `heat_only` before enabling `heatpump_on` for CV."""
        if ctx.heatpump_on is False:
            return
        if (
            hp_guards.normalize_operating_mode(ctx.telemetry.wp_operating_mode)
            != "heat_only"
        ):
            self._write_operating_mode(
                ctx, "heat_only", is_stop_or_safety=ctx.frost_guard_active
            )
            return
        if ctx.telemetry.wp_heatpump_on is not True:
            self._write_heatpump(
                ctx, desired=True, is_stop_or_safety=ctx.frost_guard_active
            )

    def _start_cv_or_kick(self, ctx: _StepContext) -> _PrimaryDecision:
        """Starts CV heating or warm-inlet Start-Kick (preconditions checked)."""
        self._write_heatpump(
            ctx, desired=True, is_stop_or_safety=ctx.frost_guard_active
        )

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
            self._cv = _CvSession(
                kick=_StartKickState(started_mono=ctx.monotonic_s, target_c=init_t),
                kick_stepdown=init_t > target_c,
            )
            activity = PrimaryActivity.CV_START_KICK
            ctx.add_reason(ReasonCode.START_KICK)
        else:
            init_t = target_c
            started_mono: float | None = None
            if ctx.compressor_freq_hz >= COMPRESSOR_RUNNING_HZ:
                started_mono = ctx.monotonic_s
                self._comp_stopped_mono = None
            self._cv = _CvSession(started_mono=started_mono)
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

    def _apply_cv_z1_target(self, ctx: _StepContext, cv: _CvSession) -> None:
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
            if cv.kick_stepdown:
                self._cv = replace(cv, kick_stepdown=False)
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
            if self._write_z1_target(ctx, next_t, bypass_min=cv.kick_stepdown):
                self._step_down_mono = ctx.monotonic_s
                if cv.kick_stepdown and next_t <= target_c:
                    self._cv = replace(cv, kick_stepdown=False)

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
        if target_c in (ctx.dhw_target_c, cur):
            return
        if self._authorize_eeprom(ctx, f"dhw_target_c={target_c}"):
            ctx.dhw_target_c = target_c

    def _ensure_dhw_hw_on(self, ctx: _StepContext) -> bool:
        """Enables DHW via the two orthogonal registers (`dhw_only`, then `hp_on`)."""
        op_mode = hp_guards.normalize_operating_mode(ctx.telemetry.wp_operating_mode)
        if op_mode == "dhw_only" and ctx.telemetry.wp_heatpump_on is True:
            return True
        if op_mode != "dhw_only":
            return self._write_operating_mode(ctx, "dhw_only")
        return self._write_heatpump(ctx, desired=True)

    def _activate_dhw(self, ctx: _StepContext) -> None:
        if not ctx.intent.dhw_run_requested:
            return
        self._ensure_dhw_hw_on(ctx)
        hw_ready_for_force = (
            ctx.telemetry.wp_heatpump_on is True
            and hp_guards.normalize_operating_mode(ctx.telemetry.wp_operating_mode)
            == "dhw_only"
            and ctx.telemetry.dhw.threeway_valve != "Tank"
        )
        if hw_ready_for_force and self._dhw.should_force_pulse(
            threeway_valve=ctx.telemetry.dhw.threeway_valve,
            force_pulse_requested=ctx.intent.dhw_force_pulse,
            monotonic_s=ctx.monotonic_s,
        ):
            ctx.force_dhw_pulse = True
            self._dhw.mark_pulse(ctx.monotonic_s)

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
            or self._dhw.is_start_blocked(ctx.intent, ctx.monotonic_s)
        ):
            return False
        if self._cv is not None:
            if self._cv.kick is not None:
                return False
            return self._cv.started_mono is None or elapsed_at_least(
                ctx.monotonic_s, self._cv.started_mono, self.options.min_run_s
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

    def _write_heatpump(
        self,
        ctx: _StepContext,
        *,
        desired: bool,
        is_stop_or_safety: bool = False,
    ) -> bool:
        if ctx.heatpump_on is desired or ctx.telemetry.wp_heatpump_on is desired:
            return True
        if not self._authorize_eeprom(
            ctx, f"heatpump_on={desired}", is_stop_or_safety=is_stop_or_safety
        ):
            return False
        ctx.heatpump_on = desired
        return True

    def _write_operating_mode(
        self,
        ctx: _StepContext,
        desired: WpOperatingModeCommand,
        *,
        is_stop_or_safety: bool = False,
    ) -> bool:
        cur = hp_guards.normalize_operating_mode(ctx.telemetry.wp_operating_mode)
        if desired in (ctx.operating_mode, cur):
            return True
        if not self._authorize_eeprom(
            ctx, f"operating_mode={desired}", is_stop_or_safety=is_stop_or_safety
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
        pump: bool | None,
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
            wp_heatpump_cmd=ctx.heatpump_on,
            wp_z1_target_cmd=ctx.z1_target_c,
            wp_operating_mode_cmd=ctx.operating_mode,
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
