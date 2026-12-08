"""Pure-Python DHW (300 L OSO) and coupled CV planner.

Plans daily heat-pump DHW runs (`DhwPlan` + `needs_dhw_force_pulse`; operating-
mode writes are sequenced in `domain/control/hp_execution_fsm.py`) over a
rolling `12..28 h` window with COP-monotone marginal heat pricing, 1-pass
(+ max 2 overlap re-evals) CV coupling, offline-safe guest `52 <-> 56 °C`
save/restore, and 2-stage vacation return. Weekly resistive Sonoff legionella
planning lives in `legionella_planner.py`, and real-time Sonoff safety lives in
`domain/control/sonoff_guard.py`. Pure Python (`"requirements": []`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from .. import (
    contracts,
    primitives,
    time_utils,
)
from ..control_contracts import (
    DT_PLAN_S,
    DayPlan,
    DhwActionKind,
    DhwLiveState,
    DhwPlan,
    DhwRuntimeState,
    EffectiveModeSnapshot,
    ForecastSlot,
    HorizonForecast,
    LegionellaPlan,
    ModeState,
    ReasonCode,
    ScheduledBlock,
    SystemMode,
    UserPlannerOptions,
)
from . import (
    legionella_planner,
    nl_calendar,
    planner_objective,
)

C_DHW_WH_K: float = primitives.C_DHW_WH_K
DHW_STANDBY_LOSS_C_PER_H: float = primitives.DHW_STANDBY_LOSS_C_PER_H
DHW_COP_REF: float = primitives.DHW_COP_REF
DHW_HYSTERESIS_BONUS_CT: float = -2.0
DHW_MIN_INTERVAL_S: int = primitives.DHW_MIN_INTERVAL_S
DHW_MAX_INTERVAL_S: int = 28 * 3600
DHW_PANASONIC_HYSTERESIS_C: float = 8.0


@dataclass(frozen=True, slots=True)
class GuestsDhwResolution:
    """Resolved DHW target, guest flag, persisted backup, and pending write."""

    effective_target_c: float
    effective_guests_active: bool
    saved_dhw_target_c: float | None
    pending_target_write_c: float | None


@dataclass(frozen=True, slots=True)
class CombinedDhwCvPlan:
    """Coupled 15-minute CV, DHW, and weekly Legionella planning result."""

    day_plan: DayPlan
    dhw_plan: DhwPlan
    legionella_plan: LegionellaPlan
    dhw_runtime: DhwRuntimeState
    guests_resolution: GuestsDhwResolution
    buffer_harvesting_allowed: bool
    cv_eval_calls: int


@dataclass(frozen=True, slots=True)
class _DhwCandidate:
    block: ScheduledBlock
    t_start_c: float
    thermal_energy_kwh: float
    cop_dhw: float = 1.0
    score_ct: float = 0.0
    est_cost_eur: float = 0.0


def estimate_effective_tank_temp_c(dhw_live: DhwLiveState) -> float | None:
    """Estimates 1-node tank temp [°C] (`0.6*top+0.4*bot` -> `top-1.5` -> `ntc`)."""
    return primitives.resolve_dhw_effective_temp_c(
        dhw_live.t_top_c,
        dhw_live.t_bot_c,
        dhw_live.t_ntc_c,
        top_fresh=dhw_live.top_fresh,
        ntc_fresh=dhw_live.ntc_fresh,
    )


def project_tank_temp_c(t_now_c: float, lead_hours: float) -> float:
    """Projects tank temperature forward with `0.33 °C/h` standby loss."""
    return primitives.project_tank_temp_c(t_now_c, lead_hours)


def estimate_dhw_run_slots(
    t_start_c: float,
    t_target_c: float,
    tap_margin_c: float = 2.0,
) -> tuple[int, float]:
    """Estimates WP DHW duration (`3..6` slots) and thermal energy [kWh_th]."""
    start_temp_c = float(t_start_c)
    target_temp_c = float(t_target_c)
    margin_c = max(0.0, float(tap_margin_c))
    tank_heat_cap_kwh_per_k = C_DHW_WH_K / 1000.0

    thermal_energy_kwh = tank_heat_cap_kwh_per_k * max(
        0.0, target_temp_c - start_temp_c + margin_c
    )
    compressor_phase_min = (
        10.0
        * tank_heat_cap_kwh_per_k
        * max(0.0, min(target_temp_c, 51.0) - start_temp_c + margin_c)
    )
    if target_temp_c <= 51.0:
        high_temp_finish_min = 0.0
    else:
        high_temp_finish_min = 15.0 + 20.0 * tank_heat_cap_kwh_per_k * max(
            0.0, target_temp_c - max(start_temp_c, 51.0) - 1.0
        )
    estimated_slots = math.ceil((compressor_phase_min + high_temp_finish_min) / 15.0)
    return max(3, min(6, estimated_slots)), thermal_energy_kwh


def dhw_heat_price_ct_kwh(p_kaal_eur_kwh: float, cop_dhw: float) -> float:
    """COP-monotone marginal DHW heat price [ct/kWh_th]."""
    return planner_objective.effective_heat_price_ct_kwh(
        float(p_kaal_eur_kwh),
        float(cop_dhw),
        cop_ref=DHW_COP_REF,
    )


def needs_dhw_force_pulse(
    dhw_live: DhwLiveState,
    target_c: float,
) -> bool:
    """True when Panasonic's 8 K hysteresis requires `wp_force_dhw` to start."""
    if dhw_live.threeway_valve == "Tank":
        return False
    ntc_temp_c = primitives.parse_finite_float(dhw_live.t_ntc_c)
    return (
        not dhw_live.ntc_fresh
        or ntc_temp_c is None
        or ntc_temp_c > float(target_c) - DHW_PANASONIC_HYSTERESIS_C
    )


def resolve_guests_dhw_target(
    dhw_live: DhwLiveState,
    *,
    guests_active: bool,
    guests_until_utc: int | None,
    saved_dhw_target_c: float | None,
    options: UserPlannerOptions,
    now_utc: int,
) -> GuestsDhwResolution:
    """Crash-safe `52 <-> 56 °C` guest DHW resolver (offline HeishaMon safe)."""
    guests_expired = guests_until_utc is not None and now_utc >= guests_until_utc
    effective_guests_active = bool(guests_active) and not guests_expired

    raw_target_c = primitives.parse_finite_float(dhw_live.heishamon_dhw_target_c)
    if raw_target_c is not None and 35.0 <= raw_target_c <= 65.0:
        live_target_c: float | None = raw_target_c
    else:
        live_target_c = None

    guest_target_c = float(options.dhw_guest_target_c)
    base_target_c = float(options.dhw_base_target_c)
    is_tank_heating = dhw_live.threeway_valve == "Tank"

    if live_target_c is None:
        if effective_guests_active:
            effective_target_c = guest_target_c
        elif saved_dhw_target_c is not None:
            effective_target_c = float(saved_dhw_target_c)
        else:
            effective_target_c = base_target_c
        return GuestsDhwResolution(
            effective_target_c=effective_target_c,
            effective_guests_active=effective_guests_active,
            saved_dhw_target_c=saved_dhw_target_c,
            pending_target_write_c=None,
        )

    if effective_guests_active:
        if saved_dhw_target_c is not None:
            updated_saved_target_c = float(saved_dhw_target_c)
        elif 45.0 <= live_target_c <= 55.0:
            updated_saved_target_c = live_target_c
        else:
            updated_saved_target_c = base_target_c

        if abs(live_target_c - guest_target_c) >= 0.5 and not is_tank_heating:
            pending_write_c: float | None = guest_target_c
        else:
            pending_write_c = None
        return GuestsDhwResolution(
            effective_target_c=guest_target_c,
            effective_guests_active=True,
            saved_dhw_target_c=updated_saved_target_c,
            pending_target_write_c=pending_write_c,
        )

    if saved_dhw_target_c is not None:
        restore_target_c = float(saved_dhw_target_c)
        if abs(live_target_c - restore_target_c) < 0.5:
            return GuestsDhwResolution(
                effective_target_c=restore_target_c,
                effective_guests_active=False,
                saved_dhw_target_c=None,
                pending_target_write_c=None,
            )
        pending_restore_c = None if is_tank_heating else restore_target_c
        return GuestsDhwResolution(
            effective_target_c=restore_target_c,
            effective_guests_active=False,
            saved_dhw_target_c=restore_target_c,
            pending_target_write_c=pending_restore_c,
        )

    return GuestsDhwResolution(
        effective_target_c=live_target_c,
        effective_guests_active=False,
        saved_dhw_target_c=None,
        pending_target_write_c=None,
    )


def _block_slots(scheduled_block: ScheduledBlock | None) -> frozenset[int]:
    if scheduled_block is None:
        return frozenset()
    return frozenset(range(scheduled_block.start_slot, scheduled_block.end_slot))


def _mean_price(
    slots: Sequence[ForecastSlot],
    scheduled_block: ScheduledBlock,
) -> float:
    total_price = sum(
        slots[slot_idx].p_kaal_eur_kwh
        for slot_idx in range(scheduled_block.start_slot, scheduled_block.end_slot)
    )
    return total_price / max(1, scheduled_block.n_slots)


def _is_flat_outdoor_temp(slots: Sequence[ForecastSlot]) -> bool:
    if len(slots) < 2:
        return True
    temps = [float(slot.t_out_c) for slot in slots]
    return (max(temps) - min(temps)) < 0.05


def _collect_and_score_dhw(
    slots: Sequence[ForecastSlot],
    twin: contracts.ThermalTwinProtocol,
    t0_utc: int,
    earliest_start_utc: int,
    max_end_utc: int,
    model_tank_temp_c: float,
    target_c: float,
    tap_margin_c: float,
    *,
    first_only: bool = False,
) -> list[_DhwCandidate]:
    horizon_slots = len(slots)
    raw_candidates: list[_DhwCandidate] = []
    for start_slot in range(horizon_slots):
        start_utc = slots[start_slot].ts_utc
        if start_utc < earliest_start_utc:
            continue
        lead_hours = max(0.0, (start_utc - t0_utc) / 3600.0)
        projected_start_temp_c = project_tank_temp_c(model_tank_temp_c, lead_hours)
        run_slots, thermal_energy_kwh = estimate_dhw_run_slots(
            projected_start_temp_c, target_c, tap_margin_c
        )
        end_utc = start_utc + run_slots * DT_PLAN_S
        if start_slot + run_slots <= horizon_slots and end_utc <= max_end_utc:
            scheduled_block = ScheduledBlock(
                start_slot, start_slot + run_slots, start_utc, end_utc
            )
            raw_candidates.append(
                _DhwCandidate(
                    scheduled_block,
                    projected_start_temp_c,
                    thermal_energy_kwh,
                )
            )
            if first_only:
                break

    if not raw_candidates:
        return []

    # Anti-postponement rule under negative EPEX prices: freeze the scoring
    # energy to the earliest feasible slot (`nominal_energy_kwh`). Multiplying a
    # negative price by each candidate's larger standby-cooled energy would
    # otherwise reward delaying DHW solely to burn standby heat; `est_cost_eur`
    # still reports the candidate's actual projected energy cost.
    nominal_energy_kwh = raw_candidates[0].thermal_energy_kwh
    if not nominal_energy_kwh:
        max_candidate_energy_kwh = max(
            candidate.thermal_energy_kwh for candidate in raw_candidates
        )
        nominal_energy_kwh = max(max_candidate_energy_kwh, C_DHW_WH_K / 1000.0)

    scored_candidates: list[_DhwCandidate] = []
    for candidate in raw_candidates:
        block_slots = slots[candidate.block.start_slot : candidate.block.end_slot]
        slot_count = candidate.block.n_slots
        mean_t_out_c = sum(slot.t_out_c for slot in block_slots) / slot_count
        mean_rh_out_pct = sum(slot.rh_out_pct for slot in block_slots) / slot_count
        predicted_cop = max(
            1.0,
            float(
                twin.predict_cop_dhw(
                    mean_t_out_c,
                    candidate.t_start_c,
                    target_c,
                    mean_rh_out_pct,
                )
            ),
        )
        mean_heat_price_ct_kwh = (
            sum(
                dhw_heat_price_ct_kwh(slot.p_kaal_eur_kwh, predicted_cop)
                for slot in block_slots
            )
            / slot_count
        )
        est_cost_eur = (candidate.thermal_energy_kwh / predicted_cop) * _mean_price(
            slots, candidate.block
        )
        scored_candidates.append(
            replace(
                candidate,
                cop_dhw=predicted_cop,
                score_ct=nominal_energy_kwh * mean_heat_price_ct_kwh,
                est_cost_eur=est_cost_eur,
            )
        )

    scored_candidates.sort(
        key=lambda candidate: (candidate.score_ct, candidate.block.start_slot)
    )
    return scored_candidates


def _annotate_day_plan_slots(
    day_plan: DayPlan,
    dhw_plan: DhwPlan,
    legionella_plan: LegionellaPlan,
) -> DayPlan:
    if not day_plan.slots:
        return day_plan
    dhw_slot_indices = (
        _block_slots(dhw_plan.block)
        if dhw_plan.action in ("schedule_wp", "hold_active_wp")
        else frozenset()
    )
    legionella_slot_indices = (
        _block_slots(legionella_plan.block)
        if legionella_plan.action in ("schedule_sonoff", "hold_active_sonoff")
        else frozenset()
    )
    annotated_slots = tuple(
        replace(
            slot,
            dhw_reserved=(slot_idx in dhw_slot_indices),
            legionella_planned=(slot_idx in legionella_slot_indices),
        )
        for slot_idx, slot in enumerate(day_plan.slots)
    )
    return replace(day_plan, slots=annotated_slots)


def _collect_vacation_dhw_candidates(
    *,
    forecast: HorizonForecast,
    twin: contracts.ThermalTwinProtocol,
    min_start_utc: int,
    model_tank_temp_c: float,
    target_c: float,
    options: UserPlannerOptions,
    dhw_runtime: DhwRuntimeState,
    mode_state: ModeState,
    vacation_return_utc: int,
) -> tuple[list[_DhwCandidate], int, int]:
    earliest_start_utc = max(min_start_utc, vacation_return_utc - 8 * 3600)
    deadline_utc = vacation_return_utc - 3600
    if model_tank_temp_c < legionella_planner.LEGIONELLA_PREHEAT_THRESHOLD_C and (
        legionella_planner.is_vacation_legionella_required(
            mode_state.away_started_utc,
            dhw_runtime.last_legionella_60c_utc,
            vacation_return_utc,
        )
    ):
        legionella_slots = legionella_planner.estimate_legionella_slots(
            target_c, options.legionella_cutoff_c
        )
        dhw_wp_slots, _ = estimate_dhw_run_slots(model_tank_temp_c, target_c, 0.0)
        if (
            deadline_utc - legionella_slots * DT_PLAN_S
            >= earliest_start_utc + dhw_wp_slots * DT_PLAN_S
        ):
            deadline_utc -= legionella_slots * DT_PLAN_S
    if not forecast.slots:
        return [], earliest_start_utc, deadline_utc
    horizon_end_utc = forecast.slots[-1].ts_utc + DT_PLAN_S
    if earliest_start_utc >= horizon_end_utc:
        return [], earliest_start_utc, deadline_utc
    scored_candidates = _collect_and_score_dhw(
        forecast.slots,
        twin,
        forecast.t0_utc,
        earliest_start_utc,
        min(horizon_end_utc, deadline_utc),
        model_tank_temp_c,
        target_c,
        0.0,
    )
    if not scored_candidates:
        scored_candidates = _collect_and_score_dhw(
            forecast.slots,
            twin,
            forecast.t0_utc,
            earliest_start_utc,
            min(horizon_end_utc, vacation_return_utc),
            model_tank_temp_c,
            target_c,
            0.0,
        )
    return scored_candidates, earliest_start_utc, deadline_utc


def _collect_standard_dhw_candidates(
    *,
    forecast_slots: Sequence[ForecastSlot],
    twin: contracts.ThermalTwinProtocol,
    t0_utc: int,
    min_start_utc: int,
    model_tank_temp_c: float,
    target_c: float,
    last_dhw_completed_utc: int | None,
) -> tuple[list[_DhwCandidate], int, int, bool]:
    last_completed_utc = (
        last_dhw_completed_utc
        if last_dhw_completed_utc is not None
        else t0_utc - 20 * 3600
    )
    earliest_start_utc = max(min_start_utc, last_completed_utc + DHW_MIN_INTERVAL_S)
    deadline_utc = last_completed_utc + DHW_MAX_INTERVAL_S
    if not forecast_slots:
        return [], earliest_start_utc, deadline_utc, False
    horizon_end_utc = forecast_slots[-1].ts_utc + DT_PLAN_S
    if earliest_start_utc >= horizon_end_utc:
        return [], earliest_start_utc, deadline_utc, False
    scored_candidates = _collect_and_score_dhw(
        forecast_slots,
        twin,
        t0_utc,
        earliest_start_utc,
        min(horizon_end_utc, deadline_utc),
        model_tank_temp_c,
        target_c,
        2.0,
    )
    if scored_candidates:
        return scored_candidates, earliest_start_utc, deadline_utc, False
    forced_candidates = _collect_and_score_dhw(
        forecast_slots,
        twin,
        t0_utc,
        earliest_start_utc,
        horizon_end_utc,
        model_tank_temp_c,
        target_c,
        2.0,
        first_only=True,
    )
    return forced_candidates, earliest_start_utc, deadline_utc, True


def _select_dhw_and_cv_plan(
    scored_candidates: Sequence[_DhwCandidate],
    *,
    earliest_start_utc: int,
    evaluate_cv: Callable[[frozenset[int]], DayPlan],
    previous_dhw_plan: DhwPlan | None,
    tz_name: str,
    use_afternoon_anchor: bool,
) -> tuple[DayPlan, _DhwCandidate, int]:
    if use_afternoon_anchor:
        target_anchor_utc = nl_calendar.next_local_anchor_utc(
            earliest_start_utc, 13, tz_name
        )
        anchor_candidate = min(
            scored_candidates,
            key=lambda candidate: (
                abs(candidate.block.start_utc - target_anchor_utc),
                candidate.block.start_slot,
            ),
        )
        top_candidates = [anchor_candidate]
    else:
        alternate_candidate = next(
            (
                candidate
                for candidate in scored_candidates[1:]
                if abs(
                    candidate.block.start_slot - scored_candidates[0].block.start_slot
                )
                >= 4
            ),
            None,
        )
        top_candidates = (
            [scored_candidates[0], alternate_candidate]
            if alternate_candidate is not None
            else [scored_candidates[0]]
        )

    baseline_cv_plan = evaluate_cv(frozenset())
    cv_eval_calls = 1
    baseline_cv_slots = {
        slot_idx
        for cv_block in baseline_cv_plan.blocks
        for slot_idx in range(cv_block.start_slot, cv_block.end_slot)
    }
    previous_block = (
        None
        if use_afternoon_anchor or previous_dhw_plan is None
        else previous_dhw_plan.block
    )

    def _matches_previous_block(candidate: _DhwCandidate) -> bool:
        return (
            previous_block is not None
            and candidate.block.start_utc == previous_block.start_utc
            and candidate.block.n_slots == previous_block.n_slots
        )

    best_candidate = top_candidates[0]
    if _block_slots(best_candidate.block).isdisjoint(baseline_cv_slots):
        selected_candidate = next(
            (
                candidate
                for candidate in scored_candidates
                if _matches_previous_block(candidate)
                and candidate.score_ct + DHW_HYSTERESIS_BONUS_CT
                < best_candidate.score_ct
                and _block_slots(candidate.block).isdisjoint(baseline_cv_slots)
            ),
            best_candidate,
        )
        return baseline_cv_plan, selected_candidate, cv_eval_calls

    overlap_evaluations = [
        (evaluate_cv(_block_slots(candidate.block)), candidate)
        for candidate in top_candidates[:2]
    ]
    cv_eval_calls += len(overlap_evaluations)

    def _overlap_sort_key(
        pair: tuple[DayPlan, _DhwCandidate],
    ) -> tuple[float, int]:
        cv_plan, candidate = pair
        hysteresis_bonus_ct = (
            DHW_HYSTERESIS_BONUS_CT if _matches_previous_block(candidate) else 0.0
        )
        combined_score_ct = (
            cv_plan.objective.total_ct + candidate.score_ct + hysteresis_bonus_ct
        )
        return (combined_score_ct, candidate.block.start_slot)

    selected_cv_plan, selected_candidate = min(
        overlap_evaluations, key=_overlap_sort_key
    )
    return selected_cv_plan, selected_candidate, cv_eval_calls


def plan_dhw_and_cv(  # noqa: PLR0913
    *,
    forecast: HorizonForecast,
    twin: contracts.ThermalTwinProtocol,
    dhw_live: DhwLiveState,
    dhw_rt: DhwRuntimeState,
    mode: EffectiveModeSnapshot,
    options: UserPlannerOptions,
    evaluate_cv: Callable[[frozenset[int]], DayPlan],
    now_utc: int,
    mode_state: ModeState | None = None,
    remaining_min_run_slots: int = 0,
    previous_dhw_plan: DhwPlan | None = None,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> CombinedDhwCvPlan:
    """1-pass (+ max 2 overlap re-evals) coupled CV, DHW & Legionella planner."""
    resolved_mode_state = mode_state if mode_state is not None else ModeState()
    t0_utc = forecast.t0_utc if forecast.slots else now_utc - (now_utc % DT_PLAN_S)

    guests_resolution = resolve_guests_dhw_target(
        dhw_live,
        guests_active=resolved_mode_state.guests_active,
        guests_until_utc=resolved_mode_state.guests_until_utc,
        saved_dhw_target_c=dhw_rt.saved_dhw_target_c,
        options=options,
        now_utc=now_utc,
    )
    updated_dhw_runtime = (
        replace(dhw_rt, saved_dhw_target_c=guests_resolution.saved_dhw_target_c)
        if guests_resolution.saved_dhw_target_c != dhw_rt.saved_dhw_target_c
        else dhw_rt
    )

    target_c = guests_resolution.effective_target_c
    effective_tank_temp_c = estimate_effective_tank_temp_c(dhw_live)
    reference_tank_temp_c = primitives.resolve_dhw_ref_temp_c(
        dhw_live.t_top_c,
        dhw_live.t_ntc_c,
        top_fresh=dhw_live.top_fresh,
        ntc_fresh=dhw_live.ntc_fresh,
    )
    model_tank_temp_c = (
        effective_tank_temp_c if effective_tank_temp_c is not None else 42.0
    )

    def _finish(
        dhw_plan: DhwPlan,
        day_plan: DayPlan,
        cv_eval_calls: int,
    ) -> CombinedDhwCvPlan:
        legionella_plan = legionella_planner.plan_legionella(
            forecast=forecast,
            dhw_live=dhw_live,
            dhw_rt=updated_dhw_runtime,
            mode=mode,
            dhw_plan=dhw_plan,
            options=options,
            now_utc=now_utc,
            mode_state=resolved_mode_state,
            tz_name=tz_name,
        )
        return CombinedDhwCvPlan(
            day_plan=_annotate_day_plan_slots(day_plan, dhw_plan, legionella_plan),
            dhw_plan=dhw_plan,
            legionella_plan=legionella_plan,
            dhw_runtime=updated_dhw_runtime,
            guests_resolution=guests_resolution,
            buffer_harvesting_allowed=(
                mode.effective_mode is not SystemMode.ZOMER and not mode.cooling_active
            ),
            cv_eval_calls=cv_eval_calls,
        )

    def _skip(
        action: DhwActionKind,
        reason: ReasonCode,
        deadline_utc: int | None = None,
    ) -> CombinedDhwCvPlan:
        skipped_dhw_plan = DhwPlan(
            action=action,
            reason=reason,
            target_temp_c=target_c,
            guest_mode_active=guests_resolution.effective_guests_active,
            block=None,
            pending_target_write_c=guests_resolution.pending_target_write_c,
            estimated_start_temp_c=effective_tank_temp_c,
            deadline_utc=deadline_utc,
        )
        return _finish(skipped_dhw_plan, evaluate_cv(frozenset()), 1)

    if dhw_live.threeway_valve == "Tank":
        remaining_slots, thermal_energy_kwh = estimate_dhw_run_slots(
            model_tank_temp_c, target_c, 0.0
        )
        active_block = ScheduledBlock(
            0, remaining_slots, t0_utc, t0_utc + remaining_slots * DT_PLAN_S
        )
        active_dhw_plan = DhwPlan(
            action="hold_active_wp",
            reason=ReasonCode.DHW_ACTIVE,
            target_temp_c=target_c,
            guest_mode_active=guests_resolution.effective_guests_active,
            block=active_block,
            pending_target_write_c=guests_resolution.pending_target_write_c,
            estimated_start_temp_c=model_tank_temp_c,
            estimated_energy_th_kwh=thermal_energy_kwh,
        )
        return _finish(active_dhw_plan, evaluate_cv(_block_slots(active_block)), 1)
    if mode.cooling_active:
        return _skip("skip_away", ReasonCode.WP_COOLING)

    is_vacation_mode = mode.effective_mode is SystemMode.AFWEZIG
    vacation_return_utc = resolved_mode_state.vacation_return_utc
    if is_vacation_mode and vacation_return_utc is None:
        return _skip("skip_away", ReasonCode.AWAY)
    if (
        reference_tank_temp_c is not None
        and reference_tank_temp_c >= target_c - primitives.DHW_HOT_SKIP_MARGIN_C
        and updated_dhw_runtime.dhw_hot_streak_s >= primitives.DHW_HOT_SKIP_HOLD_S
    ):
        return _skip("skip_already_hot", ReasonCode.DHW_SKIPPED_HOT)

    sonoff_guard_slots = 1 if dhw_live.sonoff_heater_on else 0
    min_start_utc = (
        t0_utc + max(0, int(remaining_min_run_slots), sonoff_guard_slots) * DT_PLAN_S
    )

    max_interval_forced = False
    if is_vacation_mode and vacation_return_utc is not None:
        if (
            updated_dhw_runtime.last_dhw_completed_utc is not None
            and updated_dhw_runtime.last_dhw_completed_utc
            >= vacation_return_utc - DHW_MIN_INTERVAL_S
        ):
            return _skip("skip_min_interval", ReasonCode.DHW_SKIPPED_INTERVAL)
        scored_candidates, earliest_start_utc, deadline_utc = (
            _collect_vacation_dhw_candidates(
                forecast=forecast,
                twin=twin,
                min_start_utc=min_start_utc,
                model_tank_temp_c=model_tank_temp_c,
                target_c=target_c,
                options=options,
                dhw_runtime=updated_dhw_runtime,
                mode_state=resolved_mode_state,
                vacation_return_utc=vacation_return_utc,
            )
        )
    else:
        (
            scored_candidates,
            earliest_start_utc,
            deadline_utc,
            max_interval_forced,
        ) = _collect_standard_dhw_candidates(
            forecast_slots=forecast.slots,
            twin=twin,
            t0_utc=t0_utc,
            min_start_utc=min_start_utc,
            model_tank_temp_c=model_tank_temp_c,
            target_c=target_c,
            last_dhw_completed_utc=updated_dhw_runtime.last_dhw_completed_utc,
        )

    if not scored_candidates:
        if is_vacation_mode:
            return _skip("skip_away", ReasonCode.AWAY, deadline_utc)
        return _skip(
            "skip_min_interval",
            ReasonCode.DHW_SKIPPED_INTERVAL,
            deadline_utc,
        )

    selected_cv_plan, selected_candidate, cv_eval_calls = _select_dhw_and_cv_plan(
        scored_candidates,
        earliest_start_utc=earliest_start_utc,
        evaluate_cv=evaluate_cv,
        previous_dhw_plan=previous_dhw_plan,
        tz_name=tz_name,
        use_afternoon_anchor=(
            not forecast.has_live_epex_prices
            and _is_flat_outdoor_temp(forecast.slots)
            and not is_vacation_mode
        ),
    )
    scheduled_block = selected_candidate.block
    plan_reason = (
        ReasonCode.VACATION_PREHEAT if is_vacation_mode else ReasonCode.DHW_PLANNED
    )
    dhw_plan = DhwPlan(
        action="schedule_wp",
        reason=plan_reason,
        target_temp_c=target_c,
        guest_mode_active=guests_resolution.effective_guests_active,
        block=scheduled_block,
        pending_target_write_c=guests_resolution.pending_target_write_c,
        estimated_start_temp_c=selected_candidate.t_start_c,
        estimated_energy_th_kwh=selected_candidate.thermal_energy_kwh,
        estimated_cop=selected_candidate.cop_dhw,
        estimated_cost_eur=selected_candidate.est_cost_eur,
        deadline_utc=deadline_utc,
        max_interval_forced=max_interval_forced,
    )
    return _finish(dhw_plan, selected_cv_plan, cv_eval_calls)
