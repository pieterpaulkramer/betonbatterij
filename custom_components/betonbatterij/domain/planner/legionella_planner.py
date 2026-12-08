"""Weekly resistive Sonoff legionella planner (60-62 °C sterilization).

Plans the 2.8 kW external Sonoff immersion element over a rolling 6..7 day
window (or 2-stage vacation return) while honoring the Phase-2 WP/Sonoff
hardware mutex, WP DHW preheat ordering, and non-overlap with scheduled DHW
blocks. Real-time 1-minute Sonoff safety lives in `domain/control/sonoff_guard.py`.
Pure Python (`"requirements": []`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .. import primitives, time_utils
from ..control_contracts import (
    DT_PLAN_S,
    DhwLiveState,
    DhwPlan,
    DhwRuntimeState,
    EffectiveModeSnapshot,
    ForecastSlot,
    HorizonForecast,
    LegionellaActionKind,
    LegionellaPlan,
    ModeState,
    ReasonCode,
    ScheduledBlock,
    SystemMode,
    UserPlannerOptions,
)
from . import nl_calendar

SONOFF_HEATER_KW: float = 2.8
SONOFF_SLOT_ENERGY_KWH: float = 0.70  # 2.8 kW * 0.25 h
LEGIONELLA_WINDOW_START_S: int = 6 * 86400  # 144 h
LEGIONELLA_DEADLINE_S: int = 7 * 86400  # 168 h
LEGIONELLA_PREHEAT_THRESHOLD_C: float = 48.0
LEGIONELLA_TIME_TIEBREAKER_CT_PER_H: float = 0.05


def estimate_legionella_slots(
    t_start_c: float,
    cutoff_temp_c: float = 62.0,
) -> int:
    """Estimates resistive 2.8 kW Sonoff duration (`2..10` slots, +15 m hold)."""
    required_energy_wh = primitives.C_DHW_WH_K * max(
        0.0, float(cutoff_temp_c) - float(t_start_c)
    )
    heating_hours = required_energy_wh / (SONOFF_HEATER_KW * 1000.0)
    return max(2, min(10, math.ceil(heating_hours * 4.0) + 1))


def is_vacation_legionella_required(
    away_started_utc: int | None,
    last_legionella_60c_utc: int | None,
    vacation_return_utc: int,
) -> bool:
    """True when stagnation or last >= 60 °C age at `vacation_return_utc` > 7 d."""
    stagnation_exceeded = (
        away_started_utc is not None
        and (vacation_return_utc - away_started_utc) > LEGIONELLA_DEADLINE_S
    )
    sterilization_overdue = (
        last_legionella_60c_utc is None
        or (vacation_return_utc - last_legionella_60c_utc) > LEGIONELLA_DEADLINE_S
    )
    return stagnation_exceeded or sterilization_overdue


def _mean_block_price(
    slots: Sequence[ForecastSlot],
    scheduled_block: ScheduledBlock,
) -> float:
    total_price = sum(
        slots[slot_idx].p_kaal_eur_kwh
        for slot_idx in range(scheduled_block.start_slot, scheduled_block.end_slot)
    )
    return total_price / max(1, scheduled_block.n_slots)


def _plan_active_sonoff_legionella(
    dhw_rt: DhwRuntimeState,
    *,
    t0_utc: int,
    cutoff_temp_c: float,
    reference_tank_temp_c: float,
    base_tank_temp_c: float,
    phase2_mutex_active: bool,
) -> LegionellaPlan:
    last_60c_utc = dhw_rt.last_legionella_60c_utc
    if phase2_mutex_active:
        return LegionellaPlan(
            "blocked_mutex",
            ReasonCode.SAFE_HOLD,
            cutoff_temp_c=cutoff_temp_c,
            estimated_start_temp_c=reference_tank_temp_c,
            last_60c_utc=last_60c_utc,
        )
    if reference_tank_temp_c >= cutoff_temp_c or dhw_rt.legionella_session_latched:
        return LegionellaPlan(
            "skip_recent_60c",
            ReasonCode.ON_TARGET,
            cutoff_temp_c=cutoff_temp_c,
            estimated_start_temp_c=reference_tank_temp_c,
            last_60c_utc=last_60c_utc,
        )
    remaining_slots = estimate_legionella_slots(base_tank_temp_c, cutoff_temp_c)
    return LegionellaPlan(
        "hold_active_sonoff",
        ReasonCode.LEGIONELLA_ACTIVE,
        block=ScheduledBlock(
            0, remaining_slots, t0_utc, t0_utc + remaining_slots * DT_PLAN_S
        ),
        cutoff_temp_c=cutoff_temp_c,
        estimated_start_temp_c=base_tank_temp_c,
        estimated_energy_el_kwh=SONOFF_SLOT_ENERGY_KWH * remaining_slots,
        last_60c_utc=last_60c_utc,
    )


def _resolve_legionella_due_or_skip(
    *,
    mode: EffectiveModeSnapshot,
    mode_state: ModeState,
    t0_utc: int,
    now_utc: int,
    cutoff_temp_c: float,
    last_60c_utc: int | None,
    effective_tank_temp_c: float | None,
) -> tuple[int | None, LegionellaPlan | None]:
    if mode.cooling_active:
        return None, LegionellaPlan(
            "skip_away",
            ReasonCode.WP_COOLING,
            cutoff_temp_c=cutoff_temp_c,
            estimated_start_temp_c=effective_tank_temp_c,
            last_60c_utc=last_60c_utc,
        )
    if mode.effective_mode is SystemMode.AFWEZIG:
        vacation_return_utc = mode_state.vacation_return_utc
        if vacation_return_utc is None:
            return None, LegionellaPlan(
                "skip_away",
                ReasonCode.AWAY,
                cutoff_temp_c=cutoff_temp_c,
                estimated_start_temp_c=effective_tank_temp_c,
                last_60c_utc=last_60c_utc,
            )
        if not is_vacation_legionella_required(
            mode_state.away_started_utc, last_60c_utc, vacation_return_utc
        ):
            return None, LegionellaPlan(
                "skip_recent_60c",
                ReasonCode.LEGIONELLA_SKIPPED_7D,
                cutoff_temp_c=cutoff_temp_c,
                estimated_start_temp_c=effective_tank_temp_c,
                last_60c_utc=last_60c_utc,
            )
        return vacation_return_utc - 3600, None
    if last_60c_utc is not None:
        due_utc = last_60c_utc + LEGIONELLA_DEADLINE_S
        if (now_utc - last_60c_utc) < LEGIONELLA_WINDOW_START_S:
            return due_utc, LegionellaPlan(
                "skip_recent_60c",
                ReasonCode.LEGIONELLA_SKIPPED_7D,
                cutoff_temp_c=cutoff_temp_c,
                estimated_start_temp_c=effective_tank_temp_c,
                last_60c_utc=last_60c_utc,
                due_deadline_utc=due_utc,
            )
        return due_utc, None
    return t0_utc + 86400, None


def _collect_legionella_windows(
    forecast_slots: Sequence[ForecastSlot],
    dhw_plan: DhwPlan,
    *,
    t0_utc: int,
    earliest_start_utc: int,
    limit_utc: int | None,
    base_tank_temp_c: float,
    cutoff_temp_c: float,
    needs_wp_preheat: bool,
    phase2_mutex_active: bool,
) -> list[tuple[ScheduledBlock, float]]:
    dhw_block = (
        dhw_plan.block if dhw_plan.action in ("schedule_wp", "hold_active_wp") else None
    )
    dhw_reserved_slots = (
        frozenset(range(dhw_block.start_slot, dhw_block.end_slot))
        if dhw_block is not None
        else frozenset()
    )
    candidate_windows: list[tuple[ScheduledBlock, float]] = []
    horizon_slots = len(forecast_slots)
    for start_slot in range(horizon_slots):
        start_utc = forecast_slots[start_slot].ts_utc
        if start_utc < earliest_start_utc:
            continue
        if (
            needs_wp_preheat
            and dhw_block is not None
            and start_slot < dhw_block.end_slot
        ):
            continue
        if start_slot == 0 and phase2_mutex_active:
            continue
        lead_hours = max(0.0, (start_utc - t0_utc) / 3600.0)
        projected_start_temp_c = primitives.project_tank_temp_c(
            base_tank_temp_c, lead_hours
        )
        if dhw_block is not None and start_utc >= dhw_block.end_utc:
            post_dhw_hours = (start_utc - dhw_block.end_utc) / 3600.0
            projected_after_dhw_c = primitives.project_tank_temp_c(
                dhw_plan.target_temp_c, post_dhw_hours
            )
            projected_start_temp_c = max(projected_start_temp_c, projected_after_dhw_c)
        legionella_slots = estimate_legionella_slots(
            projected_start_temp_c, cutoff_temp_c
        )
        end_utc = start_utc + legionella_slots * DT_PLAN_S
        fits_horizon = start_slot + legionella_slots <= horizon_slots
        fits_limit = limit_utc is None or end_utc <= limit_utc
        disjoint_from_dhw = all(
            (start_slot + offset) not in dhw_reserved_slots
            for offset in range(legionella_slots)
        )
        if fits_horizon and fits_limit and disjoint_from_dhw:
            window_block = ScheduledBlock(
                start_slot,
                start_slot + legionella_slots,
                start_utc,
                end_utc,
            )
            candidate_windows.append((window_block, projected_start_temp_c))
    return candidate_windows


def _select_legionella_window(
    candidate_windows: Sequence[tuple[ScheduledBlock, float]],
    forecast_slots: Sequence[ForecastSlot],
    *,
    t0_utc: int,
    earliest_start_utc: int,
    tz_name: str,
    use_afternoon_anchor: bool,
) -> tuple[ScheduledBlock, float]:
    if use_afternoon_anchor:
        target_anchor_utc = nl_calendar.next_local_anchor_utc(
            earliest_start_utc, 14, tz_name, weekday=6
        )
        return min(
            candidate_windows,
            key=lambda window: (
                abs(window[0].start_utc - target_anchor_utc),
                window[0].start_slot,
            ),
        )
    # Anti-postponement rule under negative EPEX prices: fix the scoring energy
    # to the earliest candidate so a negative price multiplied by standby-cooled
    # extra slots cannot reward delaying sterilization (plus 0.05 ct/h tie-break).
    nominal_energy_kwh = SONOFF_SLOT_ENERGY_KWH * candidate_windows[0][0].n_slots

    def _legionella_window_key(
        window: tuple[ScheduledBlock, float],
    ) -> tuple[float, int]:
        window_block = window[0]
        price_ct_kwh = 100.0 * _mean_block_price(forecast_slots, window_block)
        lead_hours = max(0.0, (window_block.start_utc - t0_utc) / 3600.0)
        score_ct = (
            nominal_energy_kwh * price_ct_kwh
            + LEGIONELLA_TIME_TIEBREAKER_CT_PER_H * lead_hours
        )
        return (score_ct, window_block.start_slot)

    return min(candidate_windows, key=_legionella_window_key)


def plan_legionella(
    *,
    forecast: HorizonForecast,
    dhw_live: DhwLiveState,
    dhw_rt: DhwRuntimeState,
    mode: EffectiveModeSnapshot,
    dhw_plan: DhwPlan,
    options: UserPlannerOptions,
    now_utc: int,
    mode_state: ModeState | None = None,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> LegionellaPlan:
    """Plans weekly Sonoff legionella (`60-62 °C`, 7d-skip, no DHW overlap)."""
    resolved_mode_state = mode_state if mode_state is not None else ModeState()
    t0_utc = forecast.t0_utc if forecast.slots else now_utc - (now_utc % DT_PLAN_S)
    cutoff_temp_c = float(options.legionella_cutoff_c)
    last_60c_utc = dhw_rt.last_legionella_60c_utc
    effective_tank_temp_c = primitives.resolve_dhw_effective_temp_c(
        dhw_live.t_top_c,
        dhw_live.t_bot_c,
        dhw_live.t_ntc_c,
        top_fresh=dhw_live.top_fresh,
        ntc_fresh=dhw_live.ntc_fresh,
    )
    reference_tank_temp_c = primitives.resolve_dhw_ref_temp_c(
        dhw_live.t_top_c,
        dhw_live.t_ntc_c,
        top_fresh=dhw_live.top_fresh,
        ntc_fresh=dhw_live.ntc_fresh,
    )
    # Phase-2 breaker mutex: the 2.8 kW external Sonoff immersion element shares
    # Phase 2 with the heat pump's 3 kW internal backup heater, so slot-0 starts
    # and active Sonoff holds are blocked whenever the HP is in Tank/backup mode
    # (and scheduled windows remain disjoint from `dhw_plan.block`).
    phase2_mutex_active = (
        dhw_live.threeway_valve == "Tank" or dhw_live.wp_internal_heater_on
    )

    if reference_tank_temp_c is None or effective_tank_temp_c is None:
        return LegionellaPlan(
            action="blocked_mutex",
            reason=ReasonCode.SENSOR_STALE,
            block=None,
            cutoff_temp_c=cutoff_temp_c,
            last_60c_utc=last_60c_utc,
        )
    base_tank_temp_c = effective_tank_temp_c
    if dhw_live.sonoff_heater_on and dhw_rt.legionella_owned_by_bb:
        return _plan_active_sonoff_legionella(
            dhw_rt,
            t0_utc=t0_utc,
            cutoff_temp_c=cutoff_temp_c,
            reference_tank_temp_c=reference_tank_temp_c,
            base_tank_temp_c=base_tank_temp_c,
            phase2_mutex_active=phase2_mutex_active,
        )

    due_utc, early_plan = _resolve_legionella_due_or_skip(
        mode=mode,
        mode_state=resolved_mode_state,
        t0_utc=t0_utc,
        now_utc=now_utc,
        cutoff_temp_c=cutoff_temp_c,
        last_60c_utc=last_60c_utc,
        effective_tank_temp_c=effective_tank_temp_c,
    )
    if early_plan is not None:
        return early_plan

    is_vacation_mode = mode.effective_mode is SystemMode.AFWEZIG
    vacation_return_utc = resolved_mode_state.vacation_return_utc
    dhw_block = (
        dhw_plan.block if dhw_plan.action in ("schedule_wp", "hold_active_wp") else None
    )
    vacation_preheat_done = (
        is_vacation_mode
        and vacation_return_utc is not None
        and dhw_rt.last_dhw_completed_utc is not None
        and dhw_rt.last_dhw_completed_utc
        >= vacation_return_utc - primitives.DHW_MIN_INTERVAL_S
    )
    needs_wp_preheat = (
        base_tank_temp_c < LEGIONELLA_PREHEAT_THRESHOLD_C
        and reference_tank_temp_c < LEGIONELLA_PREHEAT_THRESHOLD_C
        and not vacation_preheat_done
    )
    if needs_wp_preheat and dhw_block is None:
        return LegionellaPlan(
            action="wait_preheat_wp",
            reason=ReasonCode.DHW_PLANNED,
            block=None,
            cutoff_temp_c=cutoff_temp_c,
            estimated_start_temp_c=base_tank_temp_c,
            last_60c_utc=last_60c_utc,
            due_deadline_utc=due_utc,
            requires_wp_preheat_first=True,
        )

    if needs_wp_preheat and dhw_block is not None:
        earliest_start_utc = max(t0_utc, dhw_block.end_utc)
    elif is_vacation_mode and vacation_return_utc:
        earliest_start_utc = max(t0_utc, vacation_return_utc - 8 * 3600)
    else:
        earliest_start_utc = t0_utc

    candidate_windows: list[tuple[ScheduledBlock, float]] = []
    limit_fallbacks: list[int | None] = [due_utc]
    if is_vacation_mode and vacation_return_utc:
        limit_fallbacks.append(vacation_return_utc)
    limit_fallbacks.append(None)
    for limit_utc in limit_fallbacks:
        candidate_windows = _collect_legionella_windows(
            forecast.slots,
            dhw_plan,
            t0_utc=t0_utc,
            earliest_start_utc=earliest_start_utc,
            limit_utc=limit_utc,
            base_tank_temp_c=base_tank_temp_c,
            cutoff_temp_c=cutoff_temp_c,
            needs_wp_preheat=needs_wp_preheat,
            phase2_mutex_active=phase2_mutex_active,
        )
        if candidate_windows:
            break

    if not candidate_windows:
        if is_vacation_mode:
            no_window_action: LegionellaActionKind = "skip_away"
            no_window_reason = ReasonCode.AWAY
        else:
            no_window_action = "wait_preheat_wp"
            no_window_reason = ReasonCode.LEGIONELLA_PLANNED
        return LegionellaPlan(
            action=no_window_action,
            reason=no_window_reason,
            block=None,
            cutoff_temp_c=cutoff_temp_c,
            estimated_start_temp_c=base_tank_temp_c,
            last_60c_utc=last_60c_utc,
            due_deadline_utc=due_utc,
            requires_wp_preheat_first=needs_wp_preheat,
        )

    scheduled_block, selected_start_temp_c = _select_legionella_window(
        candidate_windows,
        forecast.slots,
        t0_utc=t0_utc,
        earliest_start_utc=earliest_start_utc,
        tz_name=tz_name,
        use_afternoon_anchor=(
            not forecast.has_live_epex_prices and not is_vacation_mode
        ),
    )
    electrical_energy_kwh = SONOFF_SLOT_ENERGY_KWH * scheduled_block.n_slots
    est_cost_eur = electrical_energy_kwh * _mean_block_price(
        forecast.slots, scheduled_block
    )
    schedule_reason = (
        ReasonCode.VACATION_PREHEAT
        if is_vacation_mode
        else ReasonCode.LEGIONELLA_PLANNED
    )
    return LegionellaPlan(
        action="schedule_sonoff",
        reason=schedule_reason,
        block=scheduled_block,
        cutoff_temp_c=cutoff_temp_c,
        estimated_start_temp_c=selected_start_temp_c,
        estimated_energy_el_kwh=electrical_energy_kwh,
        estimated_cost_eur=est_cost_eur,
        last_60c_utc=last_60c_utc,
        due_deadline_utc=due_utc,
        requires_wp_preheat_first=needs_wp_preheat,
    )
