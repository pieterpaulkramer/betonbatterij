"""Pure-Python 15-minute planning and 1-minute domain execution pipeline.

Single pure-Python orchestrator for the 10-step 15-minute planning tick and
the 1-minute execution tick (`step_sonoff_guard` -> `MhiAcGuard` ->
`HpExecutionFSM`). Pure Python (`"requirements": []`) with zero
`homeassistant.*`, `numpy`, `scipy`, `zoh_kalman`, `hydraulics`, or
`domain/engine.py` imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from custom_components.betonbatterij.domain import (
    block_evaluator,
    contracts,
    dhw_planner,
    forecast_bridge,
    hp_execution_fsm,
    hybrid_office,
    layer2_contracts,
    mhi_ac_guard,
    mode_controller,
    planner_objective,
    priors,
    schedule_projection,
    sonoff_guard,
    time_utils,
    zone_arbiter,
)

SUMMER_EXERCISE_HOUR_START: int = 10
SUMMER_EXERCISE_HOUR_END: int = 16


def _empty_dhw_live() -> layer2_contracts.DhwLiveState:
    return layer2_contracts.DhwLiveState(
        t_top_c=None,
        t_bot_c=None,
        t_ntc_c=None,
        top_fresh=False,
        ntc_fresh=False,
        threeway_valve="unknown",
        heishamon_dhw_target_c=None,
        sonoff_heater_on=False,
        wp_internal_heater_on=False,
    )


@dataclass(frozen=True, slots=True)
class PlanningPipelineInput:
    """Immutable snapshot of all inputs for a 15-minute planning tick."""

    now_utc: int
    twin: contracts.ThermalTwinProtocol
    runtime: layer2_contracts.RuntimePersistenceState
    options: layer2_contracts.UserPlannerOptions
    schedules: Mapping[layer2_contracts.ZoneKey, layer2_contracts.WeeklySchedule] = (
        field(default_factory=dict)
    )
    ha_workday_today: bool | None = None
    live_zones: Mapping[layer2_contracts.ZoneKey, layer2_contracts.ZoneLiveState] = (
        field(default_factory=dict)
    )
    dhw_live: layer2_contracts.DhwLiveState = field(default_factory=_empty_dhw_live)
    t_out_live_c: float | None = None
    t_buf_top_cal_c: float | None = None
    wp_cooling_active: bool = False
    wp_cv_running_now: bool = False
    active_cv_t_sup_c: int | None = None
    remaining_min_run_slots: int = 0
    remaining_min_off_slots: int = 0
    current_screen_small_pos: float = 100.0
    current_screen_large_pos: float = 100.0
    q_int_kt_now_w: float = 0.0
    ac_defrosting: bool = False
    was_solo_active: Mapping[layer2_contracts.ZoneKey, bool] = field(
        default_factory=dict
    )
    prev_office_intent: layer2_contracts.OfficeAcIntent | None = None
    previous_plan: layer2_contracts.DayPlan | None = None
    previous_dhw_plan: layer2_contracts.DhwPlan | None = None
    bypass_hysteresis: bool = False
    lat_deg: float = priors.LATITUDE_DEG
    lon_deg: float = priors.LONGITUDE_DEG
    ac_available: bool = True
    tz_name: str = time_utils.DEFAULT_TZ_NAME


@dataclass(frozen=True, slots=True)
class PlanningPipelineOutput:
    """Complete immutable output of one 15-minute pure-Python planning tick."""

    mode: layer2_contracts.EffectiveModeSnapshot
    horizon: layer2_contracts.HorizonForecast
    zone_demands: Mapping[layer2_contracts.ZoneKey, layer2_contracts.ZoneDemand]
    day_plan: layer2_contracts.DayPlan
    battery_charge: layer2_contracts.BatteryChargeTelemetry
    dhw_plan: layer2_contracts.DhwPlan
    legionella_plan: layer2_contracts.LegionellaPlan
    arbitration: zone_arbiter.ArbitrationResult
    office_intent: layer2_contracts.OfficeAcIntent
    control_intent: layer2_contracts.ControlIntent
    guests_dhw_resolution: dhw_planner.GuestsDhwResolution
    solo_active_zones: Mapping[layer2_contracts.ZoneKey, bool]
    summer_exercise_requested: bool


@dataclass(frozen=True, slots=True)
class DomainExecutionResult:
    """Combined 1-minute output of Sonoff guard, MHI guard, and HP FSM."""

    step_plan: layer2_contracts.ActuatorStepPlan
    dhw_runtime: layer2_contracts.DhwRuntimeState
    execution_state: layer2_contracts.ExecutionPersistenceState
    mhi_override_until_utc: int | None
    sonoff_result: sonoff_guard.SonoffStepResult
    mhi_result: mhi_ac_guard.MhiAcStepResult
    mhi_last_sent_cmd: layer2_contracts.MhiAcCommand | None = None


def _merge_schedules(
    options: layer2_contracts.UserPlannerOptions,
    cache: layer2_contracts.ForecastCacheSnapshot,
    schedules: Mapping[layer2_contracts.ZoneKey, layer2_contracts.WeeklySchedule],
) -> tuple[
    layer2_contracts.UserPlannerOptions,
    dict[str, layer2_contracts.WeeklySchedule],
]:
    schedules_by_entity = dict(cache.schedules_by_entity)
    updated_profiles: (
        dict[layer2_contracts.ZoneKey, layer2_contracts.ZoneProfile] | None
    ) = None
    for zone_key, weekly_schedule in schedules.items():
        zone_profile = options.zone_profiles.get(zone_key)
        if zone_profile is None:
            continue
        if zone_profile.schedule_entity_id:
            schedules_by_entity[zone_profile.schedule_entity_id] = weekly_schedule
        elif not weekly_schedule.is_empty:
            if updated_profiles is None:
                updated_profiles = dict(options.zone_profiles)
            updated_profiles[zone_key] = replace(
                zone_profile, weekly_schedule=weekly_schedule
            )
    if updated_profiles is not None:
        updated_options = replace(options, zone_profiles=updated_profiles)
    else:
        updated_options = options
    return updated_options, schedules_by_entity


def _estimate_cv_run_s(pipeline_input: PlanningPipelineInput, min_run_s: int) -> int:
    if not pipeline_input.wp_cv_running_now:
        return 0
    if pipeline_input.runtime.execution.run_started_utc is not None:
        return max(
            1,
            pipeline_input.now_utc - pipeline_input.runtime.execution.run_started_utc,
        )
    if pipeline_input.remaining_min_run_slots > 0:
        return max(
            1,
            min_run_s
            - pipeline_input.remaining_min_run_slots * layer2_contracts.DT_PLAN_S,
        )
    return 0


def run_planning_pipeline(
    inp: PlanningPipelineInput,
    evaluator: block_evaluator.BlockEvaluator | None = None,
    *,
    arbiter: zone_arbiter.ZoneArbiter | None = None,
    office_controller: hybrid_office.HybridOfficeController | None = None,
) -> PlanningPipelineOutput:
    """Executes the full 10-step pure-Python 15-minute planning pipeline."""
    forecast_cache = (
        inp.runtime.forecast_cache or layer2_contracts.ForecastCacheSnapshot()
    )

    # 1-2. Build aligned 96-slot forecast horizon and resolve effective mode.
    horizon = forecast_bridge.build_horizon_forecast(
        forecast_cache,
        now_utc=inp.now_utc,
        t_out_live_c=inp.t_out_live_c,
        lat_deg=inp.lat_deg,
        lon_deg=inp.lon_deg,
        pv_peak_kwp=inp.twin.pv_peak_kwp,
        pv_tilt_deg=inp.twin.pv_tilt_deg,
        pv_azimuth_deg=inp.twin.pv_azimuth_deg,
        tz_name=inp.tz_name,
    )
    mode = mode_controller.resolve_effective_mode(
        inp.runtime.mode,
        wp_cooling_active=inp.wp_cooling_active,
        fallback_basis_required=horizon.fallback_basis_required,
    )

    # 3. Project exogenous boundary conditions for living room and attic office.
    live_room_temps_c = {
        str(zone_key): (None if live_zone.sensor_stale else live_zone.t_air_c)
        for zone_key, live_zone in inp.live_zones.items()
    }
    exog_wk, exog_kt = forecast_bridge.project_horizon_exogenous(
        horizon,
        inp.twin,
        current_screen_small_pos=inp.current_screen_small_pos,
        current_screen_large_pos=inp.current_screen_large_pos,
        live_room_temps_c=live_room_temps_c,
        q_int_kt_now_w=inp.q_int_kt_now_w,
    )

    # 4. Resolve per-zone targets and the living-room horizon schedule.
    effective_options, schedules_by_entity = _merge_schedules(
        inp.options, forecast_cache, inp.schedules
    )
    mode_state = inp.runtime.mode
    schedule_ctx = schedule_projection.ScheduleContext(
        now_utc=inp.now_utc,
        mode=mode,
        options=effective_options,
        live_states=inp.live_zones,
        zone_overrides=inp.runtime.overrides.zone_overrides,
        schedules_by_entity=schedules_by_entity,
        ha_workday_today=inp.ha_workday_today,
        guests_active=mode_state.guests_active,
        guests_until_utc=mode_state.guests_until_utc,
        vacation_return_utc=mode_state.vacation_return_utc,
        twin=inp.twin,
        exog_wk=exog_wk,
        exog_kt=exog_kt,
        tz_name=inp.tz_name,
    )
    vacation_leads_min = schedule_projection.compute_vacation_lead_times_min(
        schedule_ctx
    )
    if layer2_contracts.ZoneKey.WK in vacation_leads_min:
        wk_lead_time_min = vacation_leads_min[layer2_contracts.ZoneKey.WK]
    else:
        wk_lead_time_min = schedule_projection.compute_wk_vacation_lead_min(
            schedule_ctx
        )
    zone_demands = schedule_projection.resolve_all_zone_demands(
        schedule_ctx, vacation_leads_min=vacation_leads_min
    )
    wk_schedule = schedule_projection.build_wk_horizon_schedule(
        schedule_ctx, horizon, wk_lead_time_min=wk_lead_time_min
    )

    # 5-6. Compile ZOH context, plan coupled CV/DHW/Legionella, compute SoC%.
    if not inp.wp_cv_running_now:
        active_cv_supply_c: int | None = None
    elif inp.active_cv_t_sup_c is not None:
        active_cv_supply_c = inp.active_cv_t_sup_c
    elif inp.runtime.execution.last_z1_target_c is not None:
        active_cv_supply_c = inp.runtime.execution.last_z1_target_c
    else:
        active_cv_supply_c = effective_options.watchdog_fallback_t_sup_c

    base_plan_request = layer2_contracts.PlanRequest(
        horizon=horizon,
        exog_wk=exog_wk,
        wk_schedule=wk_schedule,
        mode=mode,
        comfort_value_ct_per_c2h=mode_state.comfort_value_ct_per_c2h,
        options=effective_options,
        t_buf_top_cal_c=inp.t_buf_top_cal_c,
        remaining_min_run_slots=inp.remaining_min_run_slots,
        remaining_min_off_slots=inp.remaining_min_off_slots,
        dhw_reserved_slots=frozenset(),
        previous_plan=inp.previous_plan,
        bypass_hysteresis=inp.bypass_hysteresis,
        active_cv_t_sup_c=active_cv_supply_c,
    )
    compiled_context = block_evaluator.compile_plan_context(inp.twin, base_plan_request)
    block_eval = (
        evaluator if evaluator is not None else block_evaluator.BlockEvaluator()
    )

    def _evaluate_cv_with_dhw_slots(
        reserved_dhw_slots: frozenset[int],
    ) -> layer2_contracts.DayPlan:
        if not reserved_dhw_slots:
            request = base_plan_request
        else:
            request = replace(base_plan_request, dhw_reserved_slots=reserved_dhw_slots)
        return block_eval.plan(inp.twin, request, precompiled=compiled_context)

    combined_plan = dhw_planner.plan_dhw_and_cv(
        forecast=horizon,
        twin=inp.twin,
        dhw_live=inp.dhw_live,
        dhw_rt=inp.runtime.dhw,
        mode=mode,
        options=effective_options,
        evaluate_cv=_evaluate_cv_with_dhw_slots,
        now_utc=inp.now_utc,
        guests_active=mode_state.guests_active,
        guests_until_utc=mode_state.guests_until_utc,
        away_started_utc=mode_state.away_started_utc,
        vacation_return_utc=mode_state.vacation_return_utc,
        cv_active_run_s=_estimate_cv_run_s(inp, effective_options.min_run_s),
        previous_dhw_plan=inp.previous_dhw_plan,
        tz_name=inp.tz_name,
    )
    day_plan = combined_plan.day_plan
    dhw_plan = combined_plan.dhw_plan
    legionella_plan = combined_plan.legionella_plan
    battery_charge = planner_objective.compute_battery_charge_telemetry(
        inp.twin,
        exog_wk,
        wk_schedule.t_comfort_day_c,
        effective_options,
        initial_state=compiled_context.init_state,
    )

    # 7. Arbitrate 9 waterside valves before evaluating the hybrid office.
    dhw_run_requested = (
        dhw_plan.action in ("schedule_wp", "hold_active_wp")
        and dhw_plan.block is not None
        and dhw_plan.block.start_slot == 0
    )
    dhw_active_now = inp.dhw_live.threeway_valve == "Tank" or dhw_run_requested
    current_slot = day_plan.current_slot
    wp_cv_planned = bool(
        current_slot is not None and current_slot.wp_active and not dhw_active_now
    )
    if wp_cv_planned and current_slot is not None:
        planned_supply_c: int | None = current_slot.t_sup_c
    else:
        planned_supply_c = None

    if horizon.slots:
        outdoor_temp_now_c = float(horizon.slots[0].t_out_c)
    elif time_utils.is_finite_float(inp.t_out_live_c):
        outdoor_temp_now_c = float(inp.t_out_live_c)
    else:
        outdoor_temp_now_c = forecast_bridge.SYNTHESIZED_BASIS_TEMP_C

    mhi_override_until_utc = inp.runtime.overrides.mhi_override_until_utc
    mhi_override_active = (
        mhi_override_until_utc is not None and inp.now_utc < mhi_override_until_utc
    )
    active_arbiter = arbiter or zone_arbiter.ZoneArbiter()
    arbitration = active_arbiter.arbitrate(
        demands=zone_demands,
        live_zones=inp.live_zones,
        twin=inp.twin,
        options=effective_options,
        system_mode=mode.effective_mode,
        wp_cv_planned=wp_cv_planned,
        planned_t_sup_c=planned_supply_c,
        t_out_c=outdoor_temp_now_c,
        dhw_active_now=dhw_active_now,
        was_solo_active=inp.was_solo_active,
        ac_available=inp.ac_available,
        mhi_override_active=mhi_override_active,
    )

    # 8. Evaluate the hybrid attic office controller after valve arbitration.
    office_demand = zone_demands.get(
        layer2_contracts.ZoneKey.KANTOOR,
        layer2_contracts.SensorLockout(layer2_contracts.ReasonCode.SENSOR_STALE),
    )
    office_live = inp.live_zones.get(
        layer2_contracts.ZoneKey.KANTOOR,
        layer2_contracts.ZoneLiveState(
            zone_key=layer2_contracts.ZoneKey.KANTOOR,
            t_air_c=None,
            sensor_stale=True,
            manifold_offline=False,
            valve_open=False,
        ),
    )
    office_profile = effective_options.zone_profiles.get(
        layer2_contracts.ZoneKey.KANTOOR
    )
    if (
        isinstance(office_demand, layer2_contracts.ActiveTarget)
        and office_demand.source is layer2_contracts.SetpointSource.SCHEDULE_INACTIVE
        and office_profile is not None
    ):
        office_next_active_utc = schedule_projection.find_next_active_block_start_utc(
            office_profile,
            inp.now_utc,
            schedules_by_entity=schedules_by_entity,
            ref_today=time_utils.utc_to_local_dt(inp.now_utc, inp.tz_name).date(),
            ha_workday_today=inp.ha_workday_today,
            tz_name=inp.tz_name,
        )
    else:
        office_next_active_utc = None

    if inp.prev_office_intent is not None:
        fallback_last_fan_mode = None
    else:
        fallback_last_fan_mode = inp.runtime.overrides.hybrid_last_fan_mode

    active_office_controller = (
        office_controller or hybrid_office.HybridOfficeController()
    )
    office_intent = active_office_controller.evaluate(
        now_utc=inp.now_utc,
        kt_demand=office_demand,
        live_state=office_live,
        floor_heat_available=arbitration.cv_active_for_zones,
        twin=inp.twin,
        exog_kt=exog_kt,
        next_active_start_utc=office_next_active_utc,
        ac_available=inp.ac_available,
        mhi_override_active=mhi_override_active,
        ac_defrosting=inp.ac_defrosting,
        prev_intent=inp.prev_office_intent,
        last_fan_mode=fallback_last_fan_mode,
        max_surface_temp_c=effective_options.max_surface_temp_c,
    )

    # 9-10. Resolve guest DHW target and assemble Room XOR Tank ControlIntent.
    guests_dhw_resolution = dhw_planner.resolve_guests_dhw_target(
        inp.dhw_live,
        guests_active=mode_state.guests_active,
        guests_until_utc=mode_state.guests_until_utc,
        saved_dhw_target_c=inp.runtime.dhw.saved_dhw_target_c,
        options=effective_options,
        now_utc=inp.now_utc,
    )
    zone_intents = dict(arbitration.zone_intents)
    office_zone_intent = zone_intents.get(layer2_contracts.ZoneKey.KANTOOR)
    if (
        arbitration.cv_active_for_zones
        and office_intent.request_floor_valve
        and isinstance(office_demand, layer2_contracts.ActiveTarget)
        and office_zone_intent is not None
        and not office_zone_intent.valve_open
    ):
        zone_intents[layer2_contracts.ZoneKey.KANTOOR] = layer2_contracts.ZoneIntent(
            zone_key=layer2_contracts.ZoneKey.KANTOOR,
            kind=layer2_contracts.ValveIntentKind.FLOOR_PIGGYBACK,
            valve_open=True,
            t_set_display_c=office_demand.t_set_c,
            t_set_internal_c=max(office_demand.t_set_c, office_demand.t_comfort_day_c),
            reason=layer2_contracts.ReasonCode.OFFICE_FLOOR_PIGGYBACK,
            override_active=bool(office_demand.is_override or office_demand.is_boost),
            override_until_utc=office_demand.override_until_utc,
        )

    cv_run_requested = (not dhw_active_now) and arbitration.cv_active_for_zones
    if not cv_run_requested:
        target_supply_c: int | None = None
    elif arbitration.forced_wp_run:
        target_supply_c = arbitration.forced_t_sup_c
    else:
        target_supply_c = planned_supply_c

    legionella_requested = (
        legionella_plan.action in ("schedule_sonoff", "hold_active_sonoff")
        and legionella_plan.block is not None
        and legionella_plan.block.start_slot == 0
    )
    last_summer_exercise_utc = inp.runtime.execution.last_summer_exercise_utc
    local_hour = time_utils.utc_to_local_dt(inp.now_utc, inp.tz_name).hour
    summer_exercise_requested = (
        mode.effective_mode is layer2_contracts.SystemMode.ZOMER
        and not mode.cooling_active
        and SUMMER_EXERCISE_HOUR_START <= local_hour < SUMMER_EXERCISE_HOUR_END
        and (
            last_summer_exercise_utc is None
            or (inp.now_utc - last_summer_exercise_utc)
            >= hp_execution_fsm.SUMMER_EXERCISE_INTERVAL_S
        )
    )
    if guests_dhw_resolution.pending_target_write_c is not None:
        pending_dhw_target_c: int | None = round(
            guests_dhw_resolution.pending_target_write_c
        )
    else:
        pending_dhw_target_c = None

    control_intent = layer2_contracts.ControlIntent(
        generated_utc=inp.now_utc,
        mode=mode,
        cv_run_requested=cv_run_requested,
        t_sup_target_c=target_supply_c,
        dhw_run_requested=dhw_run_requested,
        dhw_force_pulse=(
            dhw_run_requested
            and dhw_planner.needs_dhw_force_pulse(inp.dhw_live, dhw_plan.target_temp_c)
        ),
        dhw_target_temp_c=pending_dhw_target_c,
        legionella_heater_requested=legionella_requested,
        buffer_harvesting_allowed=combined_plan.buffer_harvesting_allowed,
        summer_exercise_requested=summer_exercise_requested,
        zone_intents=zone_intents,
        office_ac_intent=office_intent,
    )
    return PlanningPipelineOutput(
        mode=mode,
        horizon=horizon,
        zone_demands=zone_demands,
        day_plan=day_plan,
        battery_charge=battery_charge,
        dhw_plan=dhw_plan,
        legionella_plan=legionella_plan,
        arbitration=arbitration,
        office_intent=office_intent,
        control_intent=control_intent,
        guests_dhw_resolution=guests_dhw_resolution,
        solo_active_zones=zone_arbiter.solo_active_zones_from_result(arbitration),
        summer_exercise_requested=summer_exercise_requested,
    )


def step_domain_execution(
    fsm: hp_execution_fsm.HpExecutionFSM,
    mhi_guard: mhi_ac_guard.MhiAcGuard,
    dhw_rt: layer2_contracts.DhwRuntimeState,
    intent: layer2_contracts.ControlIntent,
    telemetry: layer2_contracts.ExecutionTelemetry,
    options: layer2_contracts.UserPlannerOptions,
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
    if fsm.options != options:
        fsm.update_options(options)

    dhw_telemetry = telemetry.dhw
    if time_utils.is_finite_float(dhw_target_c):
        effective_dhw_target_c = float(dhw_target_c)
    elif intent.dhw_target_temp_c is not None:
        effective_dhw_target_c = float(intent.dhw_target_temp_c)
    elif time_utils.is_finite_float(dhw_telemetry.heishamon_dhw_target_c):
        effective_dhw_target_c = float(dhw_telemetry.heishamon_dhw_target_c)
    else:
        effective_dhw_target_c = float(options.dhw_base_target_c)

    tank_completed_now = tank_just_completed or (
        fsm.state is layer2_contracts.ExecutionState.DHW_RUNNING
        and dhw_telemetry.threeway_valve == "Room"
        and (fsm.dhw_seen_tank or not intent.dhw_run_requested)
    )
    sonoff_result = sonoff_guard.step_sonoff_guard(
        dhw_rt,
        legionella_requested=intent.legionella_heater_requested,
        wp_threeway_valve=dhw_telemetry.threeway_valve,
        wp_internal_heater_on=dhw_telemetry.wp_internal_heater_on,
        wp_cooling_active=telemetry.wp_cooling_active,
        t_dhw_top_c=dhw_telemetry.t_top_c,
        t_dhw_ntc_c=dhw_telemetry.t_ntc_c,
        top_fresh=dhw_telemetry.top_fresh,
        ntc_fresh=dhw_telemetry.ntc_fresh,
        live_sonoff_on=dhw_telemetry.sonoff_heater_on,
        owned_by_bb=dhw_rt.legionella_owned_by_bb,
        sonoff_started_utc=dhw_rt.sonoff_started_utc,
        dhw_target_c=effective_dhw_target_c,
        cutoff_c=options.legionella_cutoff_c,
        now_utc=now_utc,
        dt_s=dt_s,
        tank_just_completed=tank_completed_now,
        sonoff_power_w=dhw_telemetry.sonoff_power_w,
    )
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
            mhi_ac=mhi_result.desired,
        ),
        sonoff_cmd=sonoff_result.sonoff_cmd,
        mhi_ac_cmd=mhi_result.command,
        legionella_watchdog_fault=(sonoff_result.dhw_runtime.legionella_watchdog_fault),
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


__all__ = [
    "SUMMER_EXERCISE_HOUR_END",
    "SUMMER_EXERCISE_HOUR_START",
    "DomainExecutionResult",
    "PlanningPipelineInput",
    "PlanningPipelineOutput",
    "run_planning_pipeline",
    "step_domain_execution",
]
