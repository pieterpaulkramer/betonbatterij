"""Pure-Python 15-minute receding-horizon planning pipeline.

Single pure-Python orchestrator for the 10-step 15-minute planning tick.
Pure Python (`"requirements": []`) with zero `homeassistant.*`, `numpy`,
`scipy`, `zoh_kalman`, `hydraulics`, or `domain/twin/engine.py` imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from .. import (
    contracts,
    primitives,
    time_utils,
)
from ..control import (
    hybrid_office,
    mode_controller,
    zone_arbiter,
)
from ..control_contracts import (
    ActiveTarget,
    BatteryChargeTelemetry,
    ControlIntent,
    DayPlan,
    DhwLiveState,
    DhwPlan,
    EffectiveModeSnapshot,
    ForecastCacheSnapshot,
    HorizonForecast,
    LegionellaPlan,
    OfficeAcIntent,
    PlanRequest,
    ReasonCode,
    RuntimePersistenceState,
    SensorLockout,
    SetpointSource,
    SystemMode,
    UserPlannerOptions,
    ValveIntentKind,
    WeeklySchedule,
    WkHorizonSchedule,
    ZoneDemand,
    ZoneIntent,
    ZoneKey,
    ZoneLiveState,
    ZoneProfile,
)
from ..forecast import (
    horizon,
    weather,
)
from ..physics import building
from . import (
    block_search,
    dhw_planner,
    exogenous_projection,
    planner_objective,
    rollout_evaluator,
    schedule_projection,
)

SUMMER_EXERCISE_HOUR_START: int = 10
SUMMER_EXERCISE_HOUR_END: int = 16


def _empty_dhw_live() -> DhwLiveState:
    return DhwLiveState(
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
    runtime: RuntimePersistenceState
    options: UserPlannerOptions
    schedules: Mapping[ZoneKey, WeeklySchedule] = field(default_factory=dict)
    ha_workday_today: bool | None = None
    live_zones: Mapping[ZoneKey, ZoneLiveState] = field(default_factory=dict)
    dhw_live: DhwLiveState = field(default_factory=_empty_dhw_live)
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
    was_solo_active: Mapping[ZoneKey, bool] = field(default_factory=dict)
    prev_office_intent: OfficeAcIntent | None = None
    previous_plan: DayPlan | None = None
    previous_dhw_plan: DhwPlan | None = None
    bypass_hysteresis: bool = False
    lat_deg: float = building.LATITUDE_DEG
    lon_deg: float = building.LONGITUDE_DEG
    ac_available: bool = True
    tz_name: str = time_utils.DEFAULT_TZ_NAME


@dataclass(frozen=True, slots=True)
class PlanningPipelineOutput:
    """Complete immutable output of one 15-minute pure-Python planning tick."""

    mode: EffectiveModeSnapshot
    horizon: HorizonForecast
    zone_demands: Mapping[ZoneKey, ZoneDemand]
    day_plan: DayPlan
    battery_charge: BatteryChargeTelemetry
    dhw_plan: DhwPlan
    legionella_plan: LegionellaPlan
    arbitration: zone_arbiter.ArbitrationResult
    office_intent: OfficeAcIntent
    control_intent: ControlIntent
    guests_dhw_resolution: dhw_planner.GuestsDhwResolution
    solo_active_zones: Mapping[ZoneKey, bool]
    summer_exercise_requested: bool


def _merge_schedules(
    options: UserPlannerOptions,
    cache: ForecastCacheSnapshot,
    schedules: Mapping[ZoneKey, WeeklySchedule],
) -> tuple[
    UserPlannerOptions,
    dict[str, WeeklySchedule],
]:
    schedules_by_entity = dict(cache.schedules_by_entity)
    updated_profiles: dict[ZoneKey, ZoneProfile] | None = None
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
    updated_options = (
        replace(options, zone_profiles=updated_profiles)
        if updated_profiles is not None
        else options
    )
    return updated_options, schedules_by_entity


def _resolve_active_cv_supply_c(
    inp: PlanningPipelineInput,
    effective_options: UserPlannerOptions,
) -> int | None:
    if not inp.wp_cv_running_now:
        return None
    if inp.active_cv_t_sup_c is not None:
        return inp.active_cv_t_sup_c
    if inp.runtime.execution.last_z1_target_c is not None:
        return inp.runtime.execution.last_z1_target_c
    return effective_options.watchdog_fallback_t_sup_c


def _resolve_schedules_and_demands(
    inp: PlanningPipelineInput,
    mode: EffectiveModeSnapshot,
    horizon: HorizonForecast,
    effective_options: UserPlannerOptions,
    schedules_by_entity: Mapping[str, WeeklySchedule],
) -> tuple[
    schedule_projection.ScheduleContext,
    Mapping[ZoneKey, ZoneDemand],
    WkHorizonSchedule,
]:
    mode_state = inp.runtime.mode
    workdays_by_date = (
        {
            time_utils.utc_to_local_dt(
                inp.now_utc, inp.tz_name
            ).date(): inp.ha_workday_today
        }
        if inp.ha_workday_today is not None
        else {}
    )
    schedule_ctx = schedule_projection.ScheduleContext(
        now_utc=inp.now_utc,
        mode=mode,
        options=effective_options,
        live_states=inp.live_zones,
        zone_overrides=inp.runtime.overrides.zone_overrides,
        schedules_by_entity=schedules_by_entity,
        workdays_by_date=workdays_by_date,
        guests_active=mode_state.guests_active,
        guests_until_utc=mode_state.guests_until_utc,
        vacation_return_utc=mode_state.vacation_return_utc,
        tz_name=inp.tz_name,
    )
    zone_demands = schedule_projection.resolve_all_zone_demands(schedule_ctx)
    wk_schedule = schedule_projection.build_wk_horizon_schedule(schedule_ctx, horizon)
    return schedule_ctx, zone_demands, wk_schedule


def _evaluate_office_intent(
    inp: PlanningPipelineInput,
    office_demand: ZoneDemand,
    effective_options: UserPlannerOptions,
    schedule_ctx: schedule_projection.ScheduleContext,
    exog_kt: tuple[contracts.ExogenousStepInput, ...],
    *,
    floor_heat_available: bool,
    mhi_override_active: bool,
) -> OfficeAcIntent:
    office_live = inp.live_zones.get(
        ZoneKey.KANTOOR,
        ZoneLiveState(
            zone_key=ZoneKey.KANTOOR,
            t_air_c=None,
            sensor_stale=True,
            manifold_offline=False,
            valve_open=False,
        ),
    )
    if isinstance(office_demand, ActiveTarget) and office_demand.source in (
        SetpointSource.SCHEDULE_INACTIVE,
        SetpointSource.AWAY,
    ):
        office_next_active_utc = schedule_projection.find_next_zone_active_start_utc(
            schedule_ctx,
            ZoneKey.KANTOOR,
            ts_utc=inp.now_utc,
        )
    else:
        office_next_active_utc = None

    fallback_last_fan_mode = (
        None
        if inp.prev_office_intent is not None
        else inp.runtime.overrides.hybrid_last_fan_mode
    )
    return hybrid_office.evaluate_hybrid_office(
        now_utc=inp.now_utc,
        kt_demand=office_demand,
        live_state=office_live,
        floor_heat_available=floor_heat_available,
        twin=inp.twin,
        exog_kt=exog_kt,
        next_active_start_utc=office_next_active_utc,
        ac_status=hybrid_office.OfficeAcStatus(
            available=inp.ac_available,
            override_active=mhi_override_active,
            defrosting=inp.ac_defrosting,
        ),
        prev_intent=inp.prev_office_intent,
        last_fan_mode=fallback_last_fan_mode,
        max_surface_temp_c=effective_options.max_surface_temp_c,
    )


def _assemble_control_intent(
    inp: PlanningPipelineInput,
    mode: EffectiveModeSnapshot,
    combined_plan: dhw_planner.CombinedDhwCvPlan,
    arbitration: zone_arbiter.ArbitrationResult,
    office_demand: ZoneDemand,
    office_intent: OfficeAcIntent,
    *,
    dhw_run_requested: bool,
    dhw_active_now: bool,
    planned_supply_c: int | None,
) -> tuple[ControlIntent, bool]:
    guests_dhw_resolution = combined_plan.guests_resolution
    dhw_plan = combined_plan.dhw_plan
    legionella_plan = combined_plan.legionella_plan

    zone_intents = dict(arbitration.zone_intents)
    office_zone_intent = zone_intents.get(ZoneKey.KANTOOR)
    if (
        arbitration.cv_active_for_zones
        and office_intent.request_floor_valve
        and isinstance(office_demand, ActiveTarget)
        and office_zone_intent is not None
        and not office_zone_intent.valve_open
    ):
        office_preheating = (
            office_demand.preheat_urgent
            or office_demand.preheat_bundled_window
            or office_intent.preheat_hold
        )
        office_internal_target_c = (
            max(office_demand.t_set_c, office_demand.t_comfort_day_c)
            if office_preheating
            else office_demand.t_set_c
        )
        zone_intents[ZoneKey.KANTOOR] = ZoneIntent(
            zone_key=ZoneKey.KANTOOR,
            kind=ValveIntentKind.FLOOR_PIGGYBACK,
            valve_open=True,
            t_set_display_c=office_demand.t_set_c,
            t_set_internal_c=office_internal_target_c,
            reason=ReasonCode.OFFICE_FLOOR_PIGGYBACK,
            override_active=bool(office_demand.is_override or office_demand.is_boost),
            override_until_utc=office_demand.override_until_utc,
            flex_margin_c=max(0.0, float(office_demand.flex_margin_c)),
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
        mode.effective_mode is SystemMode.ZOMER
        and not mode.cooling_active
        and SUMMER_EXERCISE_HOUR_START <= local_hour < SUMMER_EXERCISE_HOUR_END
        and (
            last_summer_exercise_utc is None
            or (inp.now_utc - last_summer_exercise_utc)
            >= primitives.SUMMER_EXERCISE_INTERVAL_S
        )
    )
    pending_dhw_target_c = (
        round(guests_dhw_resolution.pending_target_write_c)
        if guests_dhw_resolution.pending_target_write_c is not None
        else None
    )
    control_intent = ControlIntent(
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
    return control_intent, summer_exercise_requested


def run_planning_pipeline(
    inp: PlanningPipelineInput,
) -> PlanningPipelineOutput:
    """Executes the full 10-step pure-Python 15-minute planning pipeline."""
    forecast_cache = inp.runtime.forecast_cache or ForecastCacheSnapshot()

    # 1-2. Build aligned 15-min forecast horizon (up to 144 slots) & resolve mode.
    horizon_forecast = horizon.build_horizon_forecast(
        forecast_cache,
        now_utc=inp.now_utc,
        optimization_goal=inp.options.optimization_goal,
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
    )

    # 3-4. Project exogenous conditions and resolve zone demands + wk schedule.
    live_room_temps_c = {
        str(zone_key): (None if live_zone.sensor_stale else live_zone.t_air_c)
        for zone_key, live_zone in inp.live_zones.items()
    }
    exog_wk, exog_kt = exogenous_projection.project_horizon_exogenous(
        horizon_forecast,
        inp.twin,
        current_screen_small_pos=inp.current_screen_small_pos,
        current_screen_large_pos=inp.current_screen_large_pos,
        live_room_temps_c=live_room_temps_c,
        q_int_kt_now_w=inp.q_int_kt_now_w,
    )
    effective_options, schedules_by_entity = _merge_schedules(
        inp.options, forecast_cache, inp.schedules
    )
    schedule_ctx, zone_demands, wk_schedule = _resolve_schedules_and_demands(
        inp,
        mode,
        horizon_forecast,
        effective_options,
        schedules_by_entity,
    )

    # 5-6. Compile ZOH context, plan coupled CV/DHW/Legionella, compute SoC%.
    # Do not lock the wk-only 24h optimizer into slot 0 when the running CV
    # session is a solo upper-floor run (including its min_run_s tail or after
    # an HA restart with wk's valve closed); otherwise wp_cv_planned turns True
    # at the next 15-minute replan and hijacks wk, defeating manifold-first
    # Step 2.
    wk_live = inp.live_zones.get(ZoneKey.WK)
    wk_valve_closed = wk_live is not None and wk_live.valve_open is False
    prev_slot_unplanned = inp.previous_plan is not None and not (
        inp.previous_plan.current_slot is not None
        and inp.previous_plan.current_slot.wp_active
    )
    solo_cv_in_progress = inp.wp_cv_running_now and (
        any(inp.was_solo_active.values()) or wk_valve_closed or prev_slot_unplanned
    )
    mode_state = inp.runtime.mode
    base_plan_request = PlanRequest(
        horizon=horizon_forecast,
        exog_wk=exog_wk,
        wk_schedule=wk_schedule,
        mode=mode,
        comfort_value_ct_per_c2h=mode_state.comfort_value_ct_per_c2h,
        options=effective_options,
        t_buf_top_cal_c=inp.t_buf_top_cal_c,
        remaining_min_run_slots=(
            0 if solo_cv_in_progress else inp.remaining_min_run_slots
        ),
        remaining_min_off_slots=inp.remaining_min_off_slots,
        dhw_reserved_slots=frozenset(),
        previous_plan=inp.previous_plan,
        bypass_hysteresis=inp.bypass_hysteresis,
        active_cv_t_sup_c=(
            None
            if solo_cv_in_progress
            else _resolve_active_cv_supply_c(inp, effective_options)
        ),
    )
    compiled_context = rollout_evaluator.compile_plan_context(
        inp.twin, base_plan_request
    )

    def _evaluate_cv_with_dhw_slots(reserved_dhw_slots: frozenset[int]) -> DayPlan:
        request = (
            base_plan_request
            if not reserved_dhw_slots
            else replace(base_plan_request, dhw_reserved_slots=reserved_dhw_slots)
        )
        return block_search.plan_blocks(inp.twin, request, precompiled=compiled_context)

    combined_plan = dhw_planner.plan_dhw_and_cv(
        forecast=horizon_forecast,
        twin=inp.twin,
        dhw_live=inp.dhw_live,
        dhw_rt=inp.runtime.dhw,
        mode=mode,
        options=effective_options,
        evaluate_cv=_evaluate_cv_with_dhw_slots,
        now_utc=inp.now_utc,
        mode_state=mode_state,
        remaining_min_run_slots=(
            inp.remaining_min_run_slots if inp.wp_cv_running_now else 0
        ),
        previous_dhw_plan=inp.previous_dhw_plan,
        tz_name=inp.tz_name,
    )
    day_plan = combined_plan.day_plan
    dhw_plan = combined_plan.dhw_plan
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
    planned_supply_c = (
        current_slot.t_sup_c if wp_cv_planned and current_slot is not None else None
    )

    if horizon_forecast.slots:
        outdoor_temp_now_c = float(horizon_forecast.slots[0].t_out_c)
    elif primitives.is_finite_float(inp.t_out_live_c):
        outdoor_temp_now_c = float(inp.t_out_live_c)
    else:
        outdoor_temp_now_c = weather.FALLBACK_OUTDOOR_TEMP_C

    mhi_override_until_utc = inp.runtime.overrides.mhi_override_until_utc
    mhi_override_active = (
        mhi_override_until_utc is not None and inp.now_utc < mhi_override_until_utc
    )
    arbitration = zone_arbiter.arbitrate(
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
        has_live_epex_prices=horizon_forecast.has_live_epex_prices,
        office_ac_available=(inp.ac_available and not mhi_override_active),
    )

    # 8. Evaluate the hybrid attic office controller after valve arbitration.
    office_demand = zone_demands.get(
        ZoneKey.KANTOOR,
        SensorLockout(ReasonCode.SENSOR_STALE),
    )
    office_intent = _evaluate_office_intent(
        inp,
        office_demand,
        effective_options,
        schedule_ctx,
        exog_kt,
        floor_heat_available=arbitration.cv_active_for_zones,
        mhi_override_active=mhi_override_active,
    )

    # 9-10. Assemble Room XOR Tank ControlIntent (reusing DHW guest resolution).
    control_intent, summer_exercise_requested = _assemble_control_intent(
        inp,
        mode,
        combined_plan,
        arbitration,
        office_demand,
        office_intent,
        dhw_run_requested=dhw_run_requested,
        dhw_active_now=dhw_active_now,
        planned_supply_c=planned_supply_c,
    )
    return PlanningPipelineOutput(
        mode=mode,
        horizon=horizon_forecast,
        zone_demands=zone_demands,
        day_plan=day_plan,
        battery_charge=battery_charge,
        dhw_plan=dhw_plan,
        legionella_plan=combined_plan.legionella_plan,
        arbitration=arbitration,
        office_intent=office_intent,
        control_intent=control_intent,
        guests_dhw_resolution=combined_plan.guests_resolution,
        solo_active_zones=zone_arbiter.solo_active_zones_from_result(arbitration),
        summer_exercise_requested=summer_exercise_requested,
    )
