"""Callback-free Timescale-1 execution runner with post-apply confirmation.

Encapsulates the private execution lock, actuator adapter, heat-pump executor,
MHI split-AC guard, KPI/mode stepping, deferred boot live-restore, post-apply
dispatch confirmation, and last execution outputs behind
`async with runner.session() as exec_session:`. Timers, background-task
spawning, Home Assistant reads, Repairs reconciliation, and runtime persistence
remain on `BetonBatterijCoordinator`.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace

from homeassistant.core import HomeAssistant

from .. import const, house_config
from ..domain import contracts
from ..domain.control import (
    execution_pipeline,
    hp_executor,
    mhi_ac_guard,
    mode_controller,
    sonoff_guard,
)
from ..domain.control_contracts import (
    ActiveTarget,
    ActuatorStepPlan,
    ControlIntent,
    DispatchOutcome,
    DispatchReport,
    EffectiveModeSnapshot,
    ExecutionTelemetry,
    KpiSnapshot,
    OverrideState,
    RuntimePersistenceState,
    SystemMode,
    UserPlannerOptions,
    ZoneDemand,
    ZoneKey,
    default_zone_profiles,
)
from ..domain.physics import cop
from ..domain.planner import dhw_planner, kpi_tracker
from . import ha_actuator, ha_reader, watchdog

_SONOFF_FALLBACK_POWER_W: float = 2800.0

__all__ = [
    "ExecutionRunner",
    "ExecutionSession",
    "ExecutionTickContext",
    "PreparedExecutionTick",
]


def _reconcile_live_executor(
    runtime: RuntimePersistenceState,
    *,
    options: UserPlannerOptions,
    utc_now: int,
    t_mono: float,
    bundle: ha_reader.LiveTelemetryBundle,
) -> tuple[hp_executor.HpExecutor, RuntimePersistenceState, str | None]:
    """Build a live-reconciled `HpExecutor` and updated runtime state."""
    tel = bundle.telemetry
    restored_hp = hp_executor.HpExecutor.from_persistence(
        runtime.execution,
        utc_now,
        t_mono,
        options=options,
        live_telemetry=tel,
    )
    next_runtime = (
        replace(
            runtime,
            execution=restored_hp.export_persistence(utc_now=utc_now, mono_now=t_mono),
        )
        if runtime.active_control
        else runtime
    )
    return restored_hp, next_runtime, tel.dhw.threeway_valve


@dataclass(frozen=True, slots=True)
class ExecutionTickContext:
    """Immutable per-tick input captured inside `ExecutionRunner.session()`."""

    utc_now: int
    t_mono: float
    runtime: RuntimePersistenceState
    options: UserPlannerOptions
    watchdog_result: watchdog.WatchdogCheckResult
    bundle: ha_reader.LiveTelemetryBundle
    last_control_intent: ControlIntent | None
    last_plan_zone_demands: Mapping[ZoneKey, ZoneDemand] | None
    cop_params: contracts.CopParameters
    buffer_offsets: contracts.BufferSensorOffsets
    open_window_zones: frozenset[ZoneKey]
    live_epex_eur_kwh: float | None
    ha_is_running: bool


@dataclass(frozen=True, slots=True)
class PreparedExecutionTick:
    """Phase-1 execution output ready for coordinator commit and Phase-2 dispatch."""

    t_mono: float
    step_plan: ActuatorStepPlan | None
    next_runtime_state: RuntimePersistenceState
    effective_mode: EffectiveModeSnapshot
    mode_changed: bool
    active_control_now: bool
    critical_save: bool
    consumed_intent_clear_ac: bool
    live_telemetry: ExecutionTelemetry


class ExecutionSession:
    """Scoped handle yielded by `ExecutionRunner.session()` while lock is held.

    Every operation verifies that the enclosing `async with runner.session():`
    block is still active, preventing stale handles from mutating executor or
    MHI guard state after lock release.
    """

    __slots__ = ("_is_active", "_runner")

    def __init__(
        self,
        runner: ExecutionRunner,
        *,
        is_active: Callable[[], bool],
    ) -> None:
        """Bind a session handle to `runner` and its enclosing lock scope."""
        self._runner = runner
        self._is_active = is_active

    def _require_active(self) -> None:
        if not self._is_active():
            raise RuntimeError("Execution session is no longer active")

    def prepare_tick(self, ctx: ExecutionTickContext) -> PreparedExecutionTick:
        """Prepare Phase-1 execution outputs while the session lock is held."""
        self._require_active()
        return self._runner._prepare_tick_locked(ctx)  # noqa: SLF001

    async def async_apply(self, prepared: PreparedExecutionTick) -> DispatchReport:
        """Dispatch `prepared` and confirm the resulting actuator report."""
        self._require_active()
        return await self._runner._async_apply_locked(prepared)  # noqa: SLF001

    def project_mhi_last_sent_cmd(
        self, overrides: OverrideState, *, active_control: bool
    ) -> OverrideState:
        """Project `mhi_guard.last_sent_cmd` onto `overrides`."""
        self._require_active()
        return self._runner._project_mhi_last_sent_cmd_locked(  # noqa: SLF001
            overrides, active_control=active_control
        )

    def pause_control(
        self, runtime: RuntimePersistenceState
    ) -> RuntimePersistenceState:
        """Pause active control and reset execution tracking state."""
        self._require_active()
        return self._runner._pause_control_locked(runtime)  # noqa: SLF001

    def resume_control(
        self,
        runtime: RuntimePersistenceState,
        *,
        utc_now: int,
        t_mono: float,
        bundle: ha_reader.LiveTelemetryBundle,
    ) -> RuntimePersistenceState:
        """Resume active control from live telemetry."""
        self._require_active()
        return self._runner._resume_control_locked(  # noqa: SLF001
            runtime, utc_now=utc_now, t_mono=t_mono, bundle=bundle
        )

    def clear_mhi_override(self, overrides: OverrideState) -> OverrideState:
        """Clear MHI override state and last-sent command under the lock."""
        self._require_active()
        return self._runner._clear_mhi_override_locked(overrides)  # noqa: SLF001


class ExecutionRunner:
    """Owns Timescale-1 execution lock, executor, MHI guard, and step outputs.

    The private `_lock` serializes 1-minute / 5 s drain execution cycles,
    active-control toggles, MHI-clearing overrides, and shutdown drain without
    holding any coordinator callbacks or exposing the raw lock instance.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        entities: house_config.HouseEntityConfig,
        options: UserPlannerOptions,
        *,
        tz_name: str,
        executor: hp_executor.HpExecutor | None = None,
        mhi_guard: mhi_ac_guard.MhiAcGuard | None = None,
        last_kpi_snapshot: KpiSnapshot | None = None,
        prev_threeway_valve: str | None = None,
        needs_live_restore: bool = False,
    ) -> None:
        """Initialize execution components, private lock, and initial outputs."""
        if executor is not None and executor.options != options:
            raise ValueError(
                "Injected HpExecutor options must match ExecutionRunner options"
            )
        self._tz_name = tz_name
        self.actuator_adapter = ha_actuator.ActuatorAdapter(hass, entities)
        self.hp_executor = (
            executor if executor is not None else hp_executor.HpExecutor(options)
        )
        self.mhi_guard = (
            mhi_guard if mhi_guard is not None else mhi_ac_guard.MhiAcGuard()
        )
        self.last_step_plan: ActuatorStepPlan | None = None
        self.last_kpi_snapshot: KpiSnapshot | None = last_kpi_snapshot
        self.last_heartbeat_utc: int | None = None

        self._lock = asyncio.Lock()
        self._last_exec_mono: float | None = None
        self._prev_threeway_valve: str | None = prev_threeway_valve
        self._wk_cold_streak_s: int = 0
        self._pending_clear_ac_override: bool = False
        self._needs_live_restore: bool = needs_live_restore

    @classmethod
    def from_persistence(
        cls,
        hass: HomeAssistant,
        entities: house_config.HouseEntityConfig,
        options: UserPlannerOptions,
        loaded_runtime: RuntimePersistenceState,
        *,
        tz_name: str,
        now_utc: int,
        t_mono: float,
        live_bundle: ha_reader.LiveTelemetryBundle | None,
    ) -> tuple[ExecutionRunner, RuntimePersistenceState]:
        """Construct an `ExecutionRunner` restored from persisted runtime state."""
        last_kpi_snapshot = kpi_tracker.build_kpi_snapshot(
            loaded_runtime.kpi,
            is_heating_mode=loaded_runtime.mode.system_mode is SystemMode.SLIM,
        )
        if live_bundle is not None:
            restored_hp, runtime, prev_threeway_valve = _reconcile_live_executor(
                loaded_runtime,
                options=options,
                utc_now=now_utc,
                t_mono=t_mono,
                bundle=live_bundle,
            )
            needs_live_restore = False
        else:
            prev_threeway_valve = None
            restored_hp = hp_executor.HpExecutor.from_persistence(
                loaded_runtime.execution,
                now_utc,
                t_mono,
                options=options,
                live_telemetry=None,
            )
            needs_live_restore = True
            runtime = loaded_runtime

        restored_mhi = mhi_ac_guard.MhiAcGuard(
            override_until_utc=runtime.overrides.mhi_override_until_utc,
            last_sent_cmd=runtime.overrides.mhi_last_sent_cmd,
        )
        runner = cls(
            hass,
            entities,
            options,
            tz_name=tz_name,
            executor=restored_hp,
            mhi_guard=restored_mhi,
            last_kpi_snapshot=last_kpi_snapshot,
            prev_threeway_valve=prev_threeway_valve,
            needs_live_restore=needs_live_restore,
        )
        return runner, runtime

    @property
    def is_running(self) -> bool:
        """Return True while an execution session holds the private lock."""
        return self._lock.locked()

    def update_options(self, options: UserPlannerOptions) -> None:
        """Update planner options on the owned heat-pump executor."""
        self.hp_executor.update_options(options)

    def reset_wk_cold_streak(self) -> None:
        """Reset the living-room cold-streak counter on manual mode selection."""
        self._wk_cold_streak_s = 0

    def _restore_executor_from_live(
        self,
        runtime: RuntimePersistenceState,
        *,
        utc_now: int,
        t_mono: float,
        bundle: ha_reader.LiveTelemetryBundle,
    ) -> RuntimePersistenceState:
        """Reconcile `hp_executor` and valve edge tracker from live telemetry."""
        restored_hp, next_runtime, threeway_valve = _reconcile_live_executor(
            runtime,
            options=self.hp_executor.options,
            utc_now=utc_now,
            t_mono=t_mono,
            bundle=bundle,
        )
        self._prev_threeway_valve = threeway_valve
        self.hp_executor = restored_hp
        self._needs_live_restore = False
        return next_runtime

    def _compute_dt_exec_s(self, t_mono: float) -> int:
        dt_exec_s = (
            60
            if self._last_exec_mono is None
            else max(0, min(600, round(t_mono - self._last_exec_mono)))
        )
        self._last_exec_mono = t_mono
        return dt_exec_s

    def confirm_dispatch(
        self,
        step_plan: ActuatorStepPlan,
        report: DispatchReport,
        confirm_mono: float,
    ) -> bool:
        """Confirm post-apply MHI dispatch outcome on `mhi_guard`."""
        if step_plan.mhi_ac_cmd is None or report.mhi_ac not in (
            DispatchOutcome.SUCCEEDED,
            DispatchOutcome.UNCERTAIN,
        ):
            return False
        self.mhi_guard.confirm_dispatch(
            step_plan.mhi_ac_cmd, report.mhi_ac, confirm_mono
        )
        return True

    def _prepare_tick_locked(self, ctx: ExecutionTickContext) -> PreparedExecutionTick:
        """Run Phase 1 synchronously and update runner heartbeat and outputs."""
        dt_exec_s = self._compute_dt_exec_s(ctx.t_mono)

        # Complete deferred live restore before mode evaluation, valve-edge
        # tracking, or startup hold synthesis read executor/valve state.
        runtime = ctx.runtime
        if self._needs_live_restore and ctx.ha_is_running:
            runtime = self._restore_executor_from_live(
                runtime,
                utc_now=ctx.utc_now,
                t_mono=ctx.t_mono,
                bundle=ctx.bundle,
            )

        current_quarter_utc = (ctx.utc_now // const.DT_PLAN_S) * const.DT_PLAN_S
        updated_ring = mode_controller.update_t_out_72h_ring(
            runtime.mode.t_out_72h_ring, current_quarter_utc, ctx.bundle.t_out_live_c
        )
        current_mode = (
            replace(runtime.mode, t_out_72h_ring=updated_ring)
            if updated_ring != runtime.mode.t_out_72h_ring
            else runtime.mode
        )
        wk_demand = (
            ctx.last_plan_zone_demands.get(ZoneKey.WK)
            if ctx.last_plan_zone_demands is not None
            else None
        )
        wk_profile = ctx.options.zone_profiles.get(
            ZoneKey.WK, default_zone_profiles()[ZoneKey.WK]
        )
        t_set_wk_c = (
            wk_demand.t_set_c
            if isinstance(wk_demand, ActiveTarget)
            else wk_profile.comfort_temp_c
        )
        mode_result = mode_controller.evaluate_mode_step(
            current_mode,
            ctx.options,
            wp_cooling_active=ctx.bundle.telemetry.wp_cooling_active,
            t_air_wk_c=ctx.bundle.telemetry.t_air_by_zone.get(ZoneKey.WK),
            t_set_wk_c=t_set_wk_c,
            now_utc=ctx.utc_now,
            wk_cold_streak_s=self._wk_cold_streak_s,
            dt_s=dt_exec_s,
        )
        self._wk_cold_streak_s = mode_result.wk_cold_streak_s
        next_mode = mode_result.mode_state
        mode_changed = next_mode.system_mode is not current_mode.system_mode
        effective_mode = mode_controller.resolve_effective_mode(
            next_mode, wp_cooling_active=ctx.bundle.telemetry.wp_cooling_active
        )

        guests_dhw = dhw_planner.resolve_guests_dhw_target(
            ctx.bundle.dhw_live,
            guests_active=next_mode.guests_active,
            guests_until_utc=next_mode.guests_until_utc,
            saved_dhw_target_c=runtime.dhw.saved_dhw_target_c,
            options=ctx.options,
            now_utc=ctx.utc_now,
        )
        dhw_telemetry = ctx.bundle.telemetry.dhw
        tank_just_completed = (
            self._prev_threeway_valve == "Tank"
            and dhw_telemetry.threeway_valve == "Room"
        )
        self._prev_threeway_valve = dhw_telemetry.threeway_valve
        is_heating_mode = effective_mode.effective_mode is SystemMode.SLIM
        active_control_now = runtime.active_control

        consumed_intent_clear_ac = False
        if not active_control_now:
            step_plan: ActuatorStepPlan | None = None
            next_dhw = sonoff_guard.update_passive_dhw_streaks(
                runtime.dhw,
                dhw_telemetry,
                dhw_target_c=guests_dhw.effective_target_c,
                now_utc=ctx.utc_now,
                dt_s=float(dt_exec_s),
                tank_just_completed=tank_just_completed,
            )
            next_execution = runtime.execution
            next_overrides = runtime.overrides
            step_critical_save = False
        else:
            base_intent = (
                ctx.last_control_intent
                if ctx.last_control_intent is not None
                else execution_pipeline.build_startup_hold_intent(
                    ctx.utc_now,
                    effective_mode,
                    ctx.bundle.telemetry,
                    primary_activity=self.hp_executor.primary_activity,
                    runtime=runtime,
                    options=ctx.options,
                )
            )
            clear_ac_now = (
                self._pending_clear_ac_override or base_intent.clear_ac_override
            )
            self._pending_clear_ac_override = False
            consumed_intent_clear_ac = bool(
                ctx.last_control_intent is not None
                and ctx.last_control_intent.clear_ac_override
            )
            effective_intent = execution_pipeline.patch_1m_intent(
                base_intent,
                effective_mode,
                guests_dhw.pending_target_write_c,
                stale_zones=ctx.watchdog_result.stale_zones,
                unavailable_valve_zones=ctx.watchdog_result.unavailable_valve_zones,
                clear_ac_now=clear_ac_now,
                live_ac_mode=ctx.bundle.telemetry.ac_hvac_mode,
            )
            prev_saved_dhw = runtime.dhw.saved_dhw_target_c
            exec_res = execution_pipeline.step_domain_execution(
                self.hp_executor,
                self.mhi_guard,
                replace(runtime.dhw, saved_dhw_target_c=guests_dhw.saved_dhw_target_c),
                effective_intent,
                ctx.bundle.telemetry,
                ctx.options,
                ctx.utc_now,
                ctx.t_mono,
                buffer_offsets=ctx.buffer_offsets,
                dhw_target_c=guests_dhw.effective_target_c,
                dt_s=float(dt_exec_s),
                tank_just_completed=tank_just_completed,
            )
            step_plan = exec_res.step_plan
            has_eeprom_write = step_plan.wp_force_dhw_cmd or any(
                cmd is not None
                for cmd in (
                    step_plan.wp_heatpump_cmd,
                    step_plan.wp_z1_target_cmd,
                    step_plan.wp_operating_mode_cmd,
                    step_plan.wp_dhw_target_cmd,
                )
            )
            next_dhw = exec_res.dhw_runtime
            next_execution = exec_res.execution_state
            next_overrides = replace(
                runtime.overrides,
                mhi_override_until_utc=exec_res.mhi_override_until_utc,
                mhi_last_sent_cmd=exec_res.mhi_last_sent_cmd,
            )
            step_critical_save = (
                has_eeprom_write
                or step_plan.sonoff_cmd is not None
                or next_dhw.saved_dhw_target_c != prev_saved_dhw
            )

        wp_power_el_w = cop.corrected_wp_electrical_power_w(
            ctx.cop_params,
            float(ctx.bundle.wp_power_raw_w or 0.0),
            float(ctx.bundle.telemetry.wp_compressor_freq_hz or 0.0),
            internal_heater_on=dhw_telemetry.wp_internal_heater_on,
        )
        if dhw_telemetry.sonoff_power_w is not None:
            sonoff_power_w = float(dhw_telemetry.sonoff_power_w)
        elif dhw_telemetry.sonoff_heater_on is True:
            sonoff_power_w = _SONOFF_FALLBACK_POWER_W
        else:
            sonoff_power_w = 0.0
        in_band: dict[ZoneKey, bool] = {}
        if is_heating_mode and ctx.last_plan_zone_demands is not None:
            in_band = kpi_tracker.evaluate_active_comfort_band(
                ctx.last_plan_zone_demands,
                ctx.bundle.live_zones,
                open_window_zones=ctx.open_window_zones,
            )
        new_kpi = kpi_tracker.update_kpi_state(
            runtime.kpi,
            now_utc=ctx.utc_now,
            dt_s=float(dt_exec_s),
            p_kaal_eur_kwh=ctx.live_epex_eur_kwh,
            wp_power_el_w=wp_power_el_w,
            ac_power_el_w=float(ctx.bundle.ac_power_w or 0.0),
            sonoff_power_w=sonoff_power_w,
            wp_ops_counter=ctx.bundle.wp_ops_counter,
            active_zone_in_band=in_band,
            is_heating_mode=is_heating_mode,
            tz_name=self._tz_name,
        )
        kpi_snapshot = kpi_tracker.build_kpi_snapshot(
            new_kpi, is_heating_mode=is_heating_mode
        )

        next_runtime_state = replace(
            runtime,
            mode=next_mode,
            overrides=next_overrides,
            dhw=next_dhw,
            execution=next_execution,
            kpi=new_kpi,
        )
        self.last_step_plan = step_plan
        self.last_kpi_snapshot = kpi_snapshot
        self.last_heartbeat_utc = ctx.utc_now
        return PreparedExecutionTick(
            t_mono=ctx.t_mono,
            step_plan=step_plan,
            next_runtime_state=next_runtime_state,
            effective_mode=effective_mode,
            mode_changed=mode_changed,
            active_control_now=active_control_now,
            critical_save=step_critical_save or mode_changed,
            consumed_intent_clear_ac=consumed_intent_clear_ac,
            live_telemetry=ctx.bundle.telemetry,
        )

    async def _async_apply_locked(
        self, prepared: PreparedExecutionTick
    ) -> DispatchReport:
        """Dispatch a prepared step plan and confirm the outcome post-apply."""
        dispatch_report = DispatchReport()
        if not prepared.active_control_now or prepared.step_plan is None:
            return dispatch_report
        apply_wall_start = time.monotonic()
        try:
            await self.actuator_adapter.async_apply(
                prepared.step_plan,
                live_telemetry=prepared.live_telemetry,
                report=dispatch_report,
                active_control=True,
            )
        finally:
            apply_elapsed_s = max(0.0, time.monotonic() - apply_wall_start)
            confirm_mono = prepared.t_mono + apply_elapsed_s
            self.confirm_dispatch(prepared.step_plan, dispatch_report, confirm_mono)
        return dispatch_report

    def _project_mhi_last_sent_cmd_locked(
        self,
        overrides: OverrideState,
        *,
        active_control: bool,
    ) -> OverrideState:
        """Project `mhi_guard.last_sent_cmd` onto `overrides` without clobbering."""
        next_cmd = self.mhi_guard.last_sent_cmd if active_control else None
        if overrides.mhi_last_sent_cmd == next_cmd:
            return overrides
        return replace(overrides, mhi_last_sent_cmd=next_cmd)

    def _pause_control_locked(
        self, runtime: RuntimePersistenceState
    ) -> RuntimePersistenceState:
        """Transition `active_control` to False and clear transient execution state."""
        self.last_step_plan = None
        self._pending_clear_ac_override = False
        self._needs_live_restore = False
        clean_execution = replace(
            runtime.execution,
            wp_currently_running=False,
            run_started_utc=None,
            harvest_started_utc=None,
            harvest_stopped_utc=None,
        )
        clean_overrides = replace(runtime.overrides, mhi_last_sent_cmd=None)
        return replace(
            runtime,
            active_control=False,
            execution=clean_execution,
            overrides=clean_overrides,
        )

    def _resume_control_locked(
        self,
        runtime: RuntimePersistenceState,
        *,
        utc_now: int,
        t_mono: float,
        bundle: ha_reader.LiveTelemetryBundle,
    ) -> RuntimePersistenceState:
        """Transition `active_control` to True and reconcile from live telemetry."""
        self._pending_clear_ac_override = False
        active_runtime = replace(runtime, active_control=True)
        restored_runtime = self._restore_executor_from_live(
            active_runtime,
            utc_now=utc_now,
            t_mono=t_mono,
            bundle=bundle,
        )
        self.mhi_guard = mhi_ac_guard.MhiAcGuard(
            override_until_utc=restored_runtime.overrides.mhi_override_until_utc,
            last_sent_cmd=restored_runtime.overrides.mhi_last_sent_cmd,
        )
        return restored_runtime

    def _clear_mhi_override_locked(self, overrides: OverrideState) -> OverrideState:
        """Clear `mhi_guard` override state and mark pending AC clear."""
        self.mhi_guard.clear_override()
        self._pending_clear_ac_override = True
        return replace(
            overrides,
            mhi_override_until_utc=None,
            mhi_last_sent_cmd=None,
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[ExecutionSession]:
        """Acquire the execution lock and yield a scoped `ExecutionSession`."""
        async with self._lock:
            active = True
            try:
                yield ExecutionSession(self, is_active=lambda: active)
            finally:
                active = False
