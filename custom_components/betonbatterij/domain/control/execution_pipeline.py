"""Pure-Python 1-minute domain execution pipeline.

Combines the Sonoff legionella guard, MHI split-AC guard, and 12-state
Panasonic heat-pump execution FSM into a single pure-Python execution step
(`step_domain_execution`). Zero `homeassistant.*`, `numpy`, `scipy`,
`domain/planner/`, or `domain/twin/engine.py` imports (`"requirements": []`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from .. import contracts, primitives
from ..control_contracts import (
    ActuatorStepPlan,
    ControlIntent,
    DhwRuntimeState,
    ExecutionPersistenceState,
    ExecutionState,
    ExecutionTelemetry,
    MhiAcCommand,
    UserPlannerOptions,
)
from ..twin import priors
from . import hp_execution_fsm, mhi_ac_guard, sonoff_guard


@dataclass(frozen=True, slots=True)
class DomainExecutionResult:
    """Combined 1-minute output of Sonoff guard, MHI guard, and HP FSM."""

    step_plan: ActuatorStepPlan
    dhw_runtime: DhwRuntimeState
    execution_state: ExecutionPersistenceState
    mhi_override_until_utc: int | None
    sonoff_result: sonoff_guard.SonoffStepResult
    mhi_result: mhi_ac_guard.MhiAcStepResult
    mhi_last_sent_cmd: MhiAcCommand | None = None


def step_domain_execution(  # noqa: PLR0913
    fsm: hp_execution_fsm.HpExecutionFSM,
    mhi_guard: mhi_ac_guard.MhiAcGuard,
    dhw_rt: DhwRuntimeState,
    intent: ControlIntent,
    telemetry: ExecutionTelemetry,
    options: UserPlannerOptions,
    now_utc: int,
    monotonic_s: float,
    *,
    buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    flow_rates_l_min: Mapping[str, float] | None = None,
    dhw_target_c: float | None = None,
    dt_s: float = 60.0,
    tank_just_completed: bool = False,
) -> DomainExecutionResult:
    """Combines Sonoff guard, MHI guard, and HP FSM into one step plan."""
    fsm.update_options(options)
    dhw_telemetry = telemetry.dhw
    if primitives.is_finite_float(dhw_target_c):
        effective_dhw_target_c = float(dhw_target_c)
    elif intent.dhw_target_temp_c is not None:
        effective_dhw_target_c = float(intent.dhw_target_temp_c)
    elif primitives.is_finite_float(dhw_telemetry.heishamon_dhw_target_c):
        effective_dhw_target_c = float(dhw_telemetry.heishamon_dhw_target_c)
    else:
        effective_dhw_target_c = float(options.dhw_base_target_c)

    def _step_sonoff(*, tank_completed: bool) -> sonoff_guard.SonoffStepResult:
        return sonoff_guard.step_sonoff_guard(
            dhw_rt,
            dhw_telemetry,
            legionella_requested=intent.legionella_heater_requested,
            wp_cooling_active=telemetry.wp_cooling_active,
            dhw_target_c=effective_dhw_target_c,
            cutoff_c=options.legionella_cutoff_c,
            now_utc=now_utc,
            dt_s=dt_s,
            tank_just_completed=tank_completed,
        )

    # Evaluate Sonoff first so Phase-2 mutex (`defer_planned_dhw`) reaches the FSM,
    # then stamp DHW completion only after `fsm.step()` confirms no veto fired.
    sonoff_result = _step_sonoff(tank_completed=False)
    mhi_result = mhi_guard.step(
        intent.office_ac_intent,
        telemetry,
        now_utc,
        monotonic_s,
        clear_override=intent.clear_ac_override,
    )
    heat_pump_plan = fsm.step(
        intent,
        telemetry,
        now_utc,
        monotonic_s,
        buffer_offsets=buffer_offsets,
        defer_planned_dhw=sonoff_result.defer_planned_dhw,
        flow_rates_l_min=flow_rates_l_min,
    )
    veto_active = heat_pump_plan.fsm_state in (
        ExecutionState.DEFROST_HOLD,
        ExecutionState.SAFE_HOLD,
        ExecutionState.COOLING_PASSTHROUGH,
    )
    if fsm.dhw_just_completed or (tank_just_completed and not veto_active):
        sonoff_result = _step_sonoff(tank_completed=True)
    extra_reasons = tuple(
        reason
        for reason in (sonoff_result.reason, mhi_result.reason)
        if reason is not None
    )
    merged_reasons = tuple(dict.fromkeys((*heat_pump_plan.reasons, *extra_reasons)))
    merged_step_plan = replace(
        heat_pump_plan,
        desired=replace(
            heat_pump_plan.desired,
            sonoff_heater_on=sonoff_result.desired_sonoff_on,
        ),
        sonoff_cmd=sonoff_result.sonoff_cmd,
        mhi_ac_cmd=mhi_result.command,
        reasons=merged_reasons,
    )
    return DomainExecutionResult(
        step_plan=merged_step_plan,
        dhw_runtime=sonoff_result.dhw_runtime,
        execution_state=fsm.export_persistence(utc_now=now_utc, mono_now=monotonic_s),
        mhi_override_until_utc=mhi_guard.override_until_utc,
        sonoff_result=sonoff_result,
        mhi_result=mhi_result,
        mhi_last_sent_cmd=mhi_guard.last_sent_cmd,
    )
