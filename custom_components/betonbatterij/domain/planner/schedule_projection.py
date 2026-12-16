"""Deterministic zone demand resolution and Wk horizon projection.

Single source of truth for per-zone `ZoneDemand` sum-types (`GlobalStop`,
`SensorLockout`, `ManualOff`, `ActiveTarget`), unmodeled floor preheat lead
times, vacation-return preheat via `ThermalTwinProtocol`, and
`WkHorizonSchedule` projection. Zero `homeassistant.*`, `numpy`, `scipy`, or
`domain/twin/engine.py` imports (`"requirements": []`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

from .. import (
    contracts,
    primitives,
    time_utils,
    zones,
)
from ..control_contracts import (
    HORIZON_MAX_SLOTS,
    ActiveTarget,
    BoostOverride,
    EffectiveModeSnapshot,
    GlobalStop,
    HorizonForecast,
    ManualOff,
    ManualOffOverride,
    ManualTempOverride,
    ReasonCode,
    SensorLockout,
    SetpointSource,
    SystemMode,
    UserPlannerOptions,
    WeeklySchedule,
    WkHorizonSchedule,
    ZoneDemand,
    ZoneLiveState,
    ZoneOverride,
    ZoneProfile,
    estimate_office_ac_preheat_lead_time_min,
)
from . import forecast_bridge, nl_calendar

EMERGENCY_MIN_AIR_C: float = primitives.EMERGENCY_MIN_AIR_C
UNMODELED_LEAD_MIN_M: int = 30
UNMODELED_LEAD_MAX_M: int = 360
UNMODELED_BUNDLE_MAX_M: int = 540
DEFAULT_UNMODELED_HEAT_RATE_C_PER_H: float = 0.45
BUNDLE_FLEX_WINDOW_MIN: int = 120
PREHEAT_URGENT_MARGIN_C: float = 0.15
OFFICE_BUNDLE_MAX_M: int = 24 * 60

VACATION_PREHEAT_T_SUP_C: float = 32.0
VACATION_WK_MAX_SURFACE_TEMP_C: float = 27.0
VACATION_WK_LEAD_BUFFER_MIN: int = 30
VACATION_WK_LEAD_MAX_MIN: int = 72 * 60
VACATION_KT_AC_POWER_W: float = primitives.AC_PREHEAT_POWER_W


@dataclass(frozen=True, slots=True)
class ScheduleContext:
    """Immutable per-tick context for 7-priority demand and horizon projection."""

    now_utc: int
    mode: EffectiveModeSnapshot
    options: UserPlannerOptions
    live_states: Mapping[zones.ZoneKey, ZoneLiveState]
    zone_overrides: Sequence[ZoneOverride] = ()
    schedules_by_entity: Mapping[str, WeeklySchedule] = field(default_factory=dict)
    ha_workday_today: bool | None = None
    guests_active: bool = False
    guests_until_utc: int | None = None
    vacation_return_utc: int | None = None
    twin: contracts.ThermalTwinProtocol | None = None
    exog_wk: Sequence[contracts.ExogenousStepInput] = ()
    exog_kt: Sequence[contracts.ExogenousStepInput] = ()
    tz_name: str = time_utils.DEFAULT_TZ_NAME


def _ceil_to_15min(minutes: float) -> int:
    if not math.isfinite(minutes) or minutes <= 0.0:
        return 0
    return max(0, math.ceil((minutes - 1e-9) / 15.0) * 15)


def _slot_evaluation_ts_utc(ts_utc: int) -> int:
    if (ts_utc % forecast_bridge.DT_PLAN_S) == 0:
        return ts_utc + forecast_bridge.HALF_SLOT_S
    return ts_utc


def _is_schedule_active(
    zone_profile: ZoneProfile,
    schedules_by_entity: Mapping[str, WeeklySchedule],
    ts_utc: int,
    *,
    ref_today: date,
    ha_workday_today: bool | None,
    tz_name: str,
) -> bool:
    local_dt = time_utils.utc_to_local_dt(
        _slot_evaluation_ts_utc(ts_utc),
        tz_name,
    )
    is_workday = nl_calendar.resolve_workday_flag(
        local_dt.date(),
        ref_today,
        ha_workday_today=ha_workday_today,
    )
    if zone_profile.use_workday and not is_workday:
        return False

    entity_id = zone_profile.schedule_entity_id
    if entity_id and entity_id in schedules_by_entity:
        weekly_schedule = schedules_by_entity[entity_id]
    else:
        weekly_schedule = zone_profile.weekly_schedule

    return weekly_schedule.is_active_at(
        local_dt.weekday(),
        local_dt.hour * 60 + local_dt.minute,
    )


def _estimate_unmodeled_raw_preheat_min(
    t_air_c: float | None,
    t_target_c: float,
    heat_rate_c_per_h: float = DEFAULT_UNMODELED_HEAT_RATE_C_PER_H,
    dead_time_min: int = 30,
) -> float:
    parsed_rate = primitives.parse_finite_float(heat_rate_c_per_h)
    if parsed_rate is not None and parsed_rate > 0.0:
        effective_rate_c_per_h = parsed_rate
    else:
        effective_rate_c_per_h = DEFAULT_UNMODELED_HEAT_RATE_C_PER_H

    dead_time_clamped_min = max(0, int(dead_time_min))
    air_temp_c = primitives.parse_finite_float(t_air_c)
    target_temp_c = primitives.parse_finite_float(t_target_c)
    if air_temp_c is None or target_temp_c is None:
        return float(dead_time_clamped_min)
    temp_delta_c = max(0.0, target_temp_c - air_temp_c)
    return (temp_delta_c / effective_rate_c_per_h) * 60.0 + float(dead_time_clamped_min)


def compute_unmodeled_preheat_lead_slots(
    t_air_c: float | None,
    t_target_c: float,
    heat_rate_c_per_h: float = DEFAULT_UNMODELED_HEAT_RATE_C_PER_H,
    dead_time_min: int = 30,
) -> int:
    """Computes 15-min preheat lead slots in `[2, 24]` for unmodeled zones."""
    raw_lead_min = _estimate_unmodeled_raw_preheat_min(
        t_air_c,
        t_target_c,
        heat_rate_c_per_h=heat_rate_c_per_h,
        dead_time_min=dead_time_min,
    )
    clamped_lead_min = max(
        float(UNMODELED_LEAD_MIN_M),
        min(float(UNMODELED_LEAD_MAX_M), raw_lead_min),
    )
    return max(2, min(24, math.ceil((clamped_lead_min - 1e-9) / 15.0)))


def find_next_active_block_start_utc(
    profile: ZoneProfile,
    ts_utc: int,
    *,
    schedules_by_entity: Mapping[str, WeeklySchedule],
    ref_today: date,
    ha_workday_today: bool | None = None,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
    max_lookahead_slots: int = HORIZON_MAX_SLOTS,
) -> int | None:
    """Returns the UTC start of the next active 15-min slot after `ts_utc`."""
    if not profile.has_schedule or max_lookahead_slots <= 0:
        return None
    first_candidate_utc = (
        forecast_bridge.align_to_quarter_utc(ts_utc) + forecast_bridge.DT_PLAN_S
    )
    for step in range(max_lookahead_slots):
        candidate_ts_utc = first_candidate_utc + step * forecast_bridge.DT_PLAN_S
        if _is_schedule_active(
            profile,
            schedules_by_entity,
            candidate_ts_utc,
            ref_today=ref_today,
            ha_workday_today=ha_workday_today,
            tz_name=tz_name,
        ):
            return candidate_ts_utc
    return None


def _evaluate_guests_or_schedule(
    zone_profile: ZoneProfile,
    ts_utc: int,
    ctx: ScheduleContext,
    ref_today: date,
) -> tuple[float, float, bool]:
    day_comfort_c = max(EMERGENCY_MIN_AIR_C, float(zone_profile.comfort_temp_c))
    guests_active_at_slot = ctx.guests_active and (
        ctx.guests_until_utc is None or ts_utc < ctx.guests_until_utc
    )
    if guests_active_at_slot and zone_profile.zone_key.spec.guests_controlled:
        guests_target_c = max(
            EMERGENCY_MIN_AIR_C,
            float(zone_profile.guests_temp_c),
        )
        return guests_target_c, guests_target_c, True

    if not zone_profile.has_schedule:
        return day_comfort_c, day_comfort_c, True

    schedule_active = _is_schedule_active(
        zone_profile,
        ctx.schedules_by_entity,
        ts_utc,
        ref_today=ref_today,
        ha_workday_today=ctx.ha_workday_today,
        tz_name=ctx.tz_name,
    )
    if schedule_active:
        effective_target_c = day_comfort_c
    else:
        effective_target_c = max(
            EMERGENCY_MIN_AIR_C,
            float(zone_profile.inactive_temp_c),
        )
    return effective_target_c, day_comfort_c, schedule_active


def _index_latest_overrides(
    overrides: Sequence[ZoneOverride],
) -> dict[zones.ZoneKey, ZoneOverride]:
    latest_by_zone: dict[zones.ZoneKey, ZoneOverride] = {}
    for zone_override in overrides:
        existing_override = latest_by_zone.get(zone_override.zone_key)
        if (
            existing_override is None
            or zone_override.set_at_utc >= existing_override.set_at_utc
        ):
            latest_by_zone[zone_override.zone_key] = zone_override
    return latest_by_zone


def compute_wk_vacation_lead_min(ctx: ScheduleContext) -> int:
    """Computes `wk` vacation-return lead time [min] once via `ThermalTwinProtocol`."""
    if (
        ctx.mode.effective_mode is not SystemMode.AFWEZIG
        or ctx.vacation_return_utc is None
        or ctx.vacation_return_utc <= ctx.now_utc
    ):
        return 0
    zone_profile = ctx.options.zone_profiles.get(zones.ZoneKey.WK)
    if zone_profile is None:
        return 0

    wk_comfort_target_c = max(
        EMERGENCY_MIN_AIR_C,
        float(zone_profile.comfort_temp_c),
    )
    wk_live_state = ctx.live_states.get(zones.ZoneKey.WK)
    if wk_live_state is not None and primitives.is_finite_float(wk_live_state.t_air_c):
        wk_air_temp_c = float(wk_live_state.t_air_c)
    else:
        wk_air_temp_c = max(EMERGENCY_MIN_AIR_C, float(zone_profile.away_temp_c))
    unmodeled_fallback_min = 15 * compute_unmodeled_preheat_lead_slots(
        wk_air_temp_c,
        wk_comfort_target_c,
        heat_rate_c_per_h=0.30,
        dead_time_min=VACATION_WK_LEAD_BUFFER_MIN,
    )
    if ctx.twin is not None and ctx.exog_wk:
        preheat_supply_temp_c = min(
            float(ctx.options.t_sup_max_c),
            max(float(ctx.options.t_sup_min_c), VACATION_PREHEAT_T_SUP_C),
        )
        preheat_estimate = ctx.twin.estimate_preheat_lead_time(
            zone="wk",
            target_temp_c=wk_comfort_target_c,
            exog_forecast=ctx.exog_wk,
            t_supply_sec_c=preheat_supply_temp_c,
            max_surface_temp_c=min(
                VACATION_WK_MAX_SURFACE_TEMP_C,
                float(ctx.options.max_surface_temp_c),
            ),
            dt_s=float(forecast_bridge.DT_PLAN_S),
        )
        buffered_lead_min = _ceil_to_15min(
            min(
                float(VACATION_WK_LEAD_MAX_MIN),
                float(preheat_estimate.lead_time_min) + VACATION_WK_LEAD_BUFFER_MIN,
            )
        )
        if preheat_estimate.reachable:
            return buffered_lead_min
        horizon_lead_min = len(ctx.exog_wk) * 15
        return min(
            VACATION_WK_LEAD_MAX_MIN,
            max(horizon_lead_min, buffered_lead_min, unmodeled_fallback_min),
        )

    return unmodeled_fallback_min


def compute_vacation_lead_times_min(
    ctx: ScheduleContext,
) -> dict[zones.ZoneKey, int]:
    """Computes vacation-return preheat lead times [min] for all zones once/tick."""
    if (
        ctx.mode.effective_mode is not SystemMode.AFWEZIG
        or ctx.vacation_return_utc is None
        or ctx.vacation_return_utc <= ctx.now_utc
    ):
        return {zone_key: 0 for zone_key in ctx.options.zone_profiles}

    ref_today = time_utils.utc_to_local_dt(ctx.now_utc, ctx.tz_name).date()
    lead_times_by_zone: dict[zones.ZoneKey, int] = {}
    for zone_key, zone_profile in ctx.options.zone_profiles.items():
        if zone_key is zones.ZoneKey.WK:
            lead_times_by_zone[zone_key] = compute_wk_vacation_lead_min(ctx)
            continue

        away_target_c = max(EMERGENCY_MIN_AIR_C, float(zone_profile.away_temp_c))
        return_target_c, _, return_schedule_active = _evaluate_guests_or_schedule(
            zone_profile,
            ctx.vacation_return_utc,
            ctx,
            ref_today,
        )
        if return_target_c <= away_target_c + 1e-6:
            lead_times_by_zone[zone_key] = 0
            continue

        live_state = ctx.live_states.get(zone_key)
        if live_state is not None and primitives.is_finite_float(live_state.t_air_c):
            current_air_temp_c = float(live_state.t_air_c)
        else:
            current_air_temp_c = away_target_c

        if zone_key is zones.ZoneKey.KANTOOR:
            if not return_schedule_active or ctx.twin is None or not ctx.exog_kt:
                lead_times_by_zone[zone_key] = 0
            else:
                lead_times_by_zone[zone_key] = estimate_office_ac_preheat_lead_time_min(
                    twin=ctx.twin,
                    t_air_c=current_air_temp_c,
                    target_temp_c=return_target_c,
                    exog_kt=ctx.exog_kt,
                    p_el_ac_w=VACATION_KT_AC_POWER_W,
                    max_surface_temp_c=VACATION_WK_MAX_SURFACE_TEMP_C,
                )
            continue

        lead_times_by_zone[zone_key] = 15 * compute_unmodeled_preheat_lead_slots(
            current_air_temp_c,
            return_target_c,
            zone_profile.preheat_rate_c_per_h,
            zone_profile.preheat_dead_time_min,
        )
    return lead_times_by_zone


def _is_manual_off_at(
    live_state: ZoneLiveState,
    zone_override: ZoneOverride | None,
    ts_utc: int,
) -> bool:
    if isinstance(zone_override, ManualOffOverride):
        return ts_utc < zone_override.expires_at_utc
    if (
        isinstance(
            zone_override,
            (ManualTempOverride, BoostOverride),
        )
        and ts_utc < zone_override.expires_at_utc
    ):
        return False
    return live_state.hvac_off


def _resolve_away_demand(
    ctx: ScheduleContext,
    zone_key: zones.ZoneKey,
    zone_profile: ZoneProfile,
    *,
    eval_ts_utc: int,
    today_local_date: date,
    day_comfort_c: float,
    vacation_lead_time_min: int,
) -> ActiveTarget:
    away_target_c = max(EMERGENCY_MIN_AIR_C, float(zone_profile.away_temp_c))
    vacation_return_utc = ctx.vacation_return_utc
    lead_time_min = max(0, int(vacation_lead_time_min))
    in_vacation_preheat = False
    if vacation_return_utc is not None:
        preheat_start_utc = vacation_return_utc - lead_time_min * 60
        if lead_time_min > 0 and eval_ts_utc >= preheat_start_utc:
            in_vacation_preheat = True
        elif eval_ts_utc >= vacation_return_utc:
            post_return_target_c, _, _ = _evaluate_guests_or_schedule(
                zone_profile,
                eval_ts_utc,
                ctx,
                today_local_date,
            )
            in_vacation_preheat = post_return_target_c > away_target_c + 1e-6

    if not in_vacation_preheat or vacation_return_utc is None:
        return ActiveTarget(
            t_set_c=away_target_c,
            t_comfort_day_c=away_target_c,
            source=SetpointSource.AWAY,
            reason=ReasonCode.AWAY,
            bathroom_bonus_allowed=False,
        )

    preheat_eval_ts_utc = (
        vacation_return_utc if eval_ts_utc < vacation_return_utc else eval_ts_utc
    )
    vacation_target_c, vacation_day_target_c, _ = _evaluate_guests_or_schedule(
        zone_profile,
        preheat_eval_ts_utc,
        ctx,
        today_local_date,
    )
    if zone_key is zones.ZoneKey.WK and eval_ts_utc < vacation_return_utc:
        vacation_target_c = max(vacation_target_c, day_comfort_c)
        vacation_day_target_c = day_comfort_c
    return ActiveTarget(
        t_set_c=max(EMERGENCY_MIN_AIR_C, vacation_target_c),
        t_comfort_day_c=max(EMERGENCY_MIN_AIR_C, vacation_day_target_c),
        source=SetpointSource.VACATION_PREHEAT,
        reason=ReasonCode.VACATION_PREHEAT,
        bathroom_bonus_allowed=False,
    )


def _resolve_override_demand(
    zone_key: zones.ZoneKey,
    zone_profile: ZoneProfile,
    zone_override: BoostOverride | ManualTempOverride,
    day_comfort_c: float,
) -> ActiveTarget:
    override_target_c = max(
        EMERGENCY_MIN_AIR_C,
        float(zone_override.target_temp_c),
    )
    is_boost = isinstance(zone_override, BoostOverride)
    effective_comfort_day_c = (
        override_target_c if zone_key is zones.ZoneKey.WK else day_comfort_c
    )
    if is_boost:
        override_source = SetpointSource.BOOST
        override_reason = ReasonCode.BOOST_ACTIVE
    else:
        override_source = SetpointSource.OVERRIDE
        override_reason = ReasonCode.MANUAL_OVERRIDE
    return ActiveTarget(
        t_set_c=override_target_c,
        t_comfort_day_c=effective_comfort_day_c,
        source=override_source,
        reason=override_reason,
        bathroom_bonus_allowed=zone_profile.bathroom_bonus_enabled,
        override_until_utc=zone_override.expires_at_utc,
    )


def _resolve_inactive_schedule_demand(
    ctx: ScheduleContext,
    zone_key: zones.ZoneKey,
    zone_profile: ZoneProfile,
    *,
    eval_ts_utc: int,
    today_local_date: date,
    day_comfort_c: float,
    current_air_temp_c: float | None,
) -> ActiveTarget:
    inactive_target_c = max(
        EMERGENCY_MIN_AIR_C,
        float(zone_profile.inactive_temp_c),
    )
    in_bundle_window = False
    is_preheat_urgent = False
    if zone_key.archetype is zones.ZoneArchetype.HYBRIDE_KANTOOR:
        if (
            primitives.is_finite_float(current_air_temp_c)
            and float(current_air_temp_c) < day_comfort_c + PREHEAT_URGENT_MARGIN_C
        ):
            next_active_start_utc = find_next_active_block_start_utc(
                zone_profile,
                eval_ts_utc,
                schedules_by_entity=ctx.schedules_by_entity,
                ref_today=today_local_date,
                ha_workday_today=ctx.ha_workday_today,
                tz_name=ctx.tz_name,
            )
            if next_active_start_utc is not None:
                seconds_until_active = next_active_start_utc - eval_ts_utc
                in_bundle_window = 0 < seconds_until_active <= OFFICE_BUNDLE_MAX_M * 60
    elif zone_key.archetype is not zones.ZoneArchetype.BETONBATTERIJ:
        next_active_start_utc = find_next_active_block_start_utc(
            zone_profile,
            eval_ts_utc,
            schedules_by_entity=ctx.schedules_by_entity,
            ref_today=today_local_date,
            ha_workday_today=ctx.ha_workday_today,
            tz_name=ctx.tz_name,
        )
        if next_active_start_utc is not None:
            raw_lead_min = _estimate_unmodeled_raw_preheat_min(
                current_air_temp_c,
                day_comfort_c,
                zone_profile.preheat_rate_c_per_h,
                zone_profile.preheat_dead_time_min,
            )
            lead_time_min = 15 * compute_unmodeled_preheat_lead_slots(
                current_air_temp_c,
                day_comfort_c,
                zone_profile.preheat_rate_c_per_h,
                zone_profile.preheat_dead_time_min,
            )
            bundle_lead_min = _ceil_to_15min(
                max(float(UNMODELED_LEAD_MIN_M), raw_lead_min)
            )
            bundle_window_s = (
                min(UNMODELED_BUNDLE_MAX_M, bundle_lead_min + BUNDLE_FLEX_WINDOW_MIN)
                * 60
            )
            seconds_until_active = next_active_start_utc - eval_ts_utc
            if 0 < seconds_until_active <= bundle_window_s and (
                current_air_temp_c is None
                or current_air_temp_c < day_comfort_c + PREHEAT_URGENT_MARGIN_C
            ):
                in_bundle_window = True
            if (
                0 < seconds_until_active <= lead_time_min * 60
                and current_air_temp_c is not None
                and current_air_temp_c < day_comfort_c + PREHEAT_URGENT_MARGIN_C
            ):
                is_preheat_urgent = True

    inactive_reason = (
        ReasonCode.SCHEDULE_PREHEAT
        if is_preheat_urgent or in_bundle_window
        else ReasonCode.SCHEDULE_INACTIVE
    )
    return ActiveTarget(
        t_set_c=inactive_target_c,
        t_comfort_day_c=day_comfort_c,
        source=SetpointSource.SCHEDULE_INACTIVE,
        reason=inactive_reason,
        bathroom_bonus_allowed=False,
        preheat_urgent=is_preheat_urgent,
        preheat_bundled_window=in_bundle_window,
    )


def resolve_zone_demand(
    ctx: ScheduleContext,
    zone_key: zones.ZoneKey,
    *,
    ts_utc: int | None = None,
    vacation_lead_time_min: int = 0,
    override: ZoneOverride | None = None,
    ref_today: date | None = None,
) -> ZoneDemand:
    """Resolves the 7-priority `ZoneDemand` sum-type for `(zone_key, ts_utc)`."""
    eval_ts_utc = ctx.now_utc if ts_utc is None else int(ts_utc)
    today_local_date = (
        ref_today
        if ref_today is not None
        else time_utils.utc_to_local_dt(ctx.now_utc, ctx.tz_name).date()
    )

    # Priority 1: Global stop (Summer or active WP cooling).
    if ctx.mode.cooling_active or ctx.mode.effective_mode is SystemMode.ZOMER:
        stop_reason = (
            ReasonCode.WP_COOLING if ctx.mode.cooling_active else ReasonCode.SUMMER
        )
        return GlobalStop(reason=stop_reason)

    # Priority 2: Stale thermometer or offline manifold (before manual OFF).
    live_state = ctx.live_states.get(zone_key)
    if live_state is None or live_state.sensor_stale:
        if live_state is not None and live_state.manifold_offline:
            return SensorLockout(reason=ReasonCode.MANIFOLD_OFFLINE)
        return SensorLockout(reason=ReasonCode.SENSOR_STALE)
    if live_state.manifold_offline:
        return SensorLockout(reason=ReasonCode.MANIFOLD_OFFLINE)

    # Priority 3: Manual OFF (active until local 23:00; no frost guard).
    zone_override: ZoneOverride | None = (
        override
        if override is not None
        else _index_latest_overrides(ctx.zone_overrides).get(zone_key)
    )
    if _is_manual_off_at(live_state, zone_override, eval_ts_utc):
        return ManualOff()

    current_air_temp_c = primitives.parse_finite_float(live_state.t_air_c)
    zone_profile = ctx.options.zone_profiles[zone_key]
    day_comfort_c = max(EMERGENCY_MIN_AIR_C, float(zone_profile.comfort_temp_c))

    # Priority 4: Away mode and vacation-return preheat window.
    if ctx.mode.effective_mode is SystemMode.AFWEZIG:
        return _resolve_away_demand(
            ctx,
            zone_key,
            zone_profile,
            eval_ts_utc=eval_ts_utc,
            today_local_date=today_local_date,
            day_comfort_c=day_comfort_c,
            vacation_lead_time_min=vacation_lead_time_min,
        )

    # Priority 5: BoostOverride or ManualTempOverride (until local 23:00).
    if (
        isinstance(
            zone_override,
            (BoostOverride, ManualTempOverride),
        )
        and eval_ts_utc < zone_override.expires_at_utc
    ):
        return _resolve_override_demand(
            zone_key, zone_profile, zone_override, day_comfort_c
        )

    # Priority 6: Guest mode.
    guests_active_at_slot = ctx.guests_active and (
        ctx.guests_until_utc is None or eval_ts_utc < ctx.guests_until_utc
    )
    if guests_active_at_slot and zone_key.spec.guests_controlled:
        guests_target_c = max(
            EMERGENCY_MIN_AIR_C,
            float(zone_profile.guests_temp_c),
        )
        return ActiveTarget(
            t_set_c=guests_target_c,
            t_comfort_day_c=guests_target_c,
            source=SetpointSource.GUESTS,
            reason=ReasonCode.GUESTS_ACTIVE,
            bathroom_bonus_allowed=zone_profile.bathroom_bonus_enabled,
        )

    # Priority 7: Fixed comfort or weekly schedule (+ unmodeled preheat windows).
    if not zone_profile.has_schedule:
        return ActiveTarget(
            t_set_c=day_comfort_c,
            t_comfort_day_c=day_comfort_c,
            source=SetpointSource.FIXED_COMFORT,
            reason=ReasonCode.FIXED_COMFORT,
            bathroom_bonus_allowed=(
                zone_profile.bathroom_bonus_enabled
                and not zone_key.spec.guests_controlled
            ),
        )

    if _is_schedule_active(
        zone_profile,
        ctx.schedules_by_entity,
        eval_ts_utc,
        ref_today=today_local_date,
        ha_workday_today=ctx.ha_workday_today,
        tz_name=ctx.tz_name,
    ):
        return ActiveTarget(
            t_set_c=day_comfort_c,
            t_comfort_day_c=day_comfort_c,
            source=SetpointSource.SCHEDULE_ACTIVE,
            reason=ReasonCode.SCHEDULE_ACTIVE,
            bathroom_bonus_allowed=zone_profile.bathroom_bonus_enabled,
        )

    return _resolve_inactive_schedule_demand(
        ctx,
        zone_key,
        zone_profile,
        eval_ts_utc=eval_ts_utc,
        today_local_date=today_local_date,
        day_comfort_c=day_comfort_c,
        current_air_temp_c=current_air_temp_c,
    )


def resolve_all_zone_demands(
    ctx: ScheduleContext,
    *,
    vacation_leads_min: Mapping[zones.ZoneKey, int] | None = None,
) -> dict[zones.ZoneKey, ZoneDemand]:
    """Resolves `ZoneDemand` for all configured zones at `ctx.now_utc`."""
    ref_today = time_utils.utc_to_local_dt(ctx.now_utc, ctx.tz_name).date()
    latest_overrides = _index_latest_overrides(ctx.zone_overrides)
    if vacation_leads_min is not None:
        vacation_lead_map = vacation_leads_min
    else:
        vacation_lead_map = compute_vacation_lead_times_min(ctx)

    return {
        zone_key: resolve_zone_demand(
            ctx,
            zone_key,
            ts_utc=ctx.now_utc,
            vacation_lead_time_min=vacation_lead_map.get(zone_key, 0),
            override=latest_overrides.get(zone_key),
            ref_today=ref_today,
        )
        for zone_key in ctx.options.zone_profiles
    }


def build_wk_horizon_schedule(
    ctx: ScheduleContext,
    horizon: HorizonForecast,
    *,
    wk_lead_time_min: int | None = None,
) -> WkHorizonSchedule:
    """Projects the 15-minute living-room setpoint and warm-anchor horizon."""
    wk_profile = ctx.options.zone_profiles[zones.ZoneKey.WK]
    day_comfort_c = max(EMERGENCY_MIN_AIR_C, float(wk_profile.comfort_temp_c))
    if not horizon.slots:
        return WkHorizonSchedule(
            t_set_c=(),
            t_warm_anchor_c=(),
            vacation_preheat_slots=(),
            t_comfort_day_c=day_comfort_c,
            wk_boost_active=False,
            wk_heating_blocked=(),
        )

    ref_today = time_utils.utc_to_local_dt(ctx.now_utc, ctx.tz_name).date()
    wk_override = _index_latest_overrides(ctx.zone_overrides).get(zones.ZoneKey.WK)
    if wk_lead_time_min is not None:
        living_room_lead_min = max(0, int(wk_lead_time_min))
    else:
        living_room_lead_min = compute_wk_vacation_lead_min(ctx)
    away_target_c = max(EMERGENCY_MIN_AIR_C, float(wk_profile.away_temp_c))

    target_temps_c: list[float] = []
    warm_anchor_temps_c: list[float] = []
    vacation_preheat_flags: list[bool] = []
    blocked_slots: list[bool] = []
    wk_boost_active = False

    for slot_index, forecast_slot in enumerate(horizon.slots):
        zone_demand = resolve_zone_demand(
            ctx,
            zones.ZoneKey.WK,
            ts_utc=forecast_slot.ts_utc,
            vacation_lead_time_min=living_room_lead_min,
            override=wk_override,
            ref_today=ref_today,
        )
        if isinstance(zone_demand, ActiveTarget):
            slot_target_c = zone_demand.t_set_c
            is_vacation_slot = zone_demand.source is SetpointSource.VACATION_PREHEAT
            slot_blocked = False
            if slot_index == 0 and zone_demand.is_boost:
                wk_boost_active = True
            if zone_demand.is_boost or zone_demand.is_override:
                slot_warm_anchor_c = slot_target_c
            elif ctx.mode.effective_mode is SystemMode.AFWEZIG:
                if is_vacation_slot:
                    slot_warm_anchor_c = day_comfort_c
                else:
                    slot_warm_anchor_c = slot_target_c
            else:
                slot_warm_anchor_c = zone_demand.t_comfort_day_c
        else:
            slot_target_c = away_target_c
            slot_warm_anchor_c = away_target_c
            is_vacation_slot = False
            slot_blocked = True

        target_temps_c.append(slot_target_c)
        warm_anchor_temps_c.append(slot_warm_anchor_c)
        vacation_preheat_flags.append(is_vacation_slot)
        blocked_slots.append(slot_blocked)

    return WkHorizonSchedule(
        t_set_c=tuple(target_temps_c),
        t_warm_anchor_c=tuple(warm_anchor_temps_c),
        vacation_preheat_slots=tuple(vacation_preheat_flags),
        t_comfort_day_c=day_comfort_c,
        wk_boost_active=wk_boost_active,
        wk_heating_blocked=tuple(blocked_slots),
    )
