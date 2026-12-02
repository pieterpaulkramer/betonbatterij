"""Pure-Python DHW (300 L OSO) and weekly Sonoff legionella planner (Layer 2a).

Plans daily heat-pump DHW (`Heat only`/`Heat+DHW`/`DHW only` + `wp_force_dhw`)
over a rolling `12..28 h` window with COP-monotone marginal heat pricing,
1-pass (+ max 2 overlap re-evals) CV coupling, offline-safe guest
`52 <-> 56 °C` save/restore, and 2-stage vacation return. Real-time Sonoff
safety lives in `domain/sonoff_guard.py`. Pure Python (`"requirements": []`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta

from custom_components.betonbatterij.domain import (
    contracts,
    layer2_contracts,
    planner_objective,
    sonoff_guard,
    time_utils,
)

C_DHW_WH_K: float = 348.8
DHW_STANDBY_LOSS_C_PER_H: float = 0.33
SONOFF_HEATER_KW: float = 2.8
SONOFF_SLOT_ENERGY_KWH: float = 0.70  # 2.8 kW * 0.25 h
EPS_COP_CT_KWH_EL: float = 1.5
P_CAP_NEG_EUR_KWH: float = 0.15
DHW_COP_REF: float = 2.0
DHW_HYSTERESIS_BONUS_CT: float = -2.0
DHW_MIN_INTERVAL_S: int = 12 * 3600
DHW_MAX_INTERVAL_S: int = 28 * 3600
DHW_PANASONIC_HYSTERESIS_C: float = 8.0
LEGIONELLA_WINDOW_START_S: int = 6 * 86400  # 144 h
LEGIONELLA_DEADLINE_S: int = 7 * 86400  # 168 h
LEGIONELLA_PREHEAT_THRESHOLD_C: float = 48.0
LEGIONELLA_TIME_TIEBREAKER_CT_PER_H: float = 0.05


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

    day_plan: layer2_contracts.DayPlan
    dhw_plan: layer2_contracts.DhwPlan
    legionella_plan: layer2_contracts.LegionellaPlan
    dhw_runtime: layer2_contracts.DhwRuntimeState
    buffer_harvesting_allowed: bool
    cv_eval_calls: int


@dataclass(frozen=True, slots=True)
class _DhwCandidate:
    block: layer2_contracts.ScheduledBlock
    t_start_c: float
    thermal_energy_kwh: float
    cop_dhw: float = 1.0
    score_ct: float = 0.0
    est_cost_eur: float = 0.0


def estimate_effective_tank_temp_c(
    dhw_live: layer2_contracts.DhwLiveState,
) -> float | None:
    """Estimates 1-node tank temp [°C] (`0.6*top+0.4*bot` -> `top-1.5` -> `ntc`)."""
    top_temp_c: float | None = None
    bot_temp_c: float | None = None
    if dhw_live.top_fresh:
        top_temp_c = time_utils.parse_finite_float(dhw_live.t_top_c)
        bot_temp_c = time_utils.parse_finite_float(dhw_live.t_bot_c)
    if top_temp_c is not None and bot_temp_c is not None:
        return 0.60 * top_temp_c + 0.40 * bot_temp_c
    if top_temp_c is not None:
        return top_temp_c - 1.5
    if dhw_live.ntc_fresh:
        return time_utils.parse_finite_float(dhw_live.t_ntc_c)
    return None


def project_tank_temp_c(t_now_c: float, lead_hours: float) -> float:
    """Projects tank temperature forward with `0.33 °C/h` standby loss."""
    standby_drop_c = DHW_STANDBY_LOSS_C_PER_H * max(0.0, float(lead_hours))
    return max(20.0, float(t_now_c) - standby_drop_c)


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


def estimate_legionella_slots(
    t_start_c: float,
    cutoff_temp_c: float = 62.0,
) -> int:
    """Estimates resistive 2.8 kW Sonoff duration (`2..10` slots, +15 m hold)."""
    required_energy_wh = C_DHW_WH_K * max(0.0, float(cutoff_temp_c) - float(t_start_c))
    heating_hours = required_energy_wh / (SONOFF_HEATER_KW * 1000.0)
    return max(2, min(10, math.ceil(heating_hours * 4.0) + 1))


def dhw_heat_price_ct_kwh(p_kaal_eur_kwh: float, cop_dhw: float) -> float:
    """COP-monotone marginal DHW heat price [ct/kWh_th]."""
    return planner_objective.effective_heat_price_ct_kwh(
        float(p_kaal_eur_kwh),
        float(cop_dhw),
        cop_ref=DHW_COP_REF,
    )


def needs_dhw_force_pulse(
    dhw_live: layer2_contracts.DhwLiveState,
    target_c: float,
) -> bool:
    """True when Panasonic's 8 K hysteresis requires `wp_force_dhw` to start."""
    if dhw_live.threeway_valve == "Tank":
        return False
    ntc_temp_c = time_utils.parse_finite_float(dhw_live.t_ntc_c)
    return (
        not dhw_live.ntc_fresh
        or ntc_temp_c is None
        or ntc_temp_c > float(target_c) - DHW_PANASONIC_HYSTERESIS_C
    )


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


def resolve_guests_dhw_target(
    dhw_live: layer2_contracts.DhwLiveState,
    *,
    guests_active: bool,
    guests_until_utc: int | None,
    saved_dhw_target_c: float | None,
    options: layer2_contracts.UserPlannerOptions,
    now_utc: int,
) -> GuestsDhwResolution:
    """Crash-safe `52 <-> 56 °C` guest DHW resolver (offline HeishaMon safe)."""
    guests_expired = guests_until_utc is not None and now_utc >= guests_until_utc
    effective_guests_active = bool(guests_active) and not guests_expired

    raw_target_c = time_utils.parse_finite_float(dhw_live.heishamon_dhw_target_c)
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


def _next_local_anchor_utc(
    after_utc: int,
    hour: int,
    tz_name: str,
    weekday: int | None = None,
) -> int:
    local_dt = time_utils.utc_to_local_dt(after_utc, tz_name)
    day_offset = (weekday - local_dt.weekday()) % 7 if weekday is not None else 0
    target_date = local_dt.date() + timedelta(days=day_offset)
    candidate_utc = time_utils.local_wall_to_utc(
        target_date.year, target_date.month, target_date.day, hour, 0, tz_name
    )
    if candidate_utc < after_utc:
        step_days = 7 if weekday is not None else 1
        next_date = target_date + timedelta(days=step_days)
        candidate_utc = time_utils.local_wall_to_utc(
            next_date.year, next_date.month, next_date.day, hour, 0, tz_name
        )
    return candidate_utc


def _resolve_tank_temps(
    dhw_live: layer2_contracts.DhwLiveState,
    default_c: float,
) -> tuple[float | None, float | None, float]:
    effective_tank_temp_c = estimate_effective_tank_temp_c(dhw_live)
    reference_tank_temp_c = sonoff_guard.resolve_dhw_ref_temp_c(
        dhw_live.t_top_c,
        dhw_live.t_ntc_c,
        top_fresh=dhw_live.top_fresh,
        ntc_fresh=dhw_live.ntc_fresh,
    )
    if effective_tank_temp_c is not None:
        model_tank_temp_c = effective_tank_temp_c
    elif reference_tank_temp_c is not None:
        model_tank_temp_c = reference_tank_temp_c
    else:
        model_tank_temp_c = default_c
    return effective_tank_temp_c, reference_tank_temp_c, model_tank_temp_c


def _block_slots(
    scheduled_block: layer2_contracts.ScheduledBlock | None,
) -> frozenset[int]:
    if scheduled_block is None:
        return frozenset()
    return frozenset(range(scheduled_block.start_slot, scheduled_block.end_slot))


def _mean_price(
    slots: Sequence[layer2_contracts.ForecastSlot],
    scheduled_block: layer2_contracts.ScheduledBlock,
) -> float:
    total_price = sum(
        slots[slot_idx].p_kaal_eur_kwh
        for slot_idx in range(scheduled_block.start_slot, scheduled_block.end_slot)
    )
    return total_price / max(1, scheduled_block.n_slots)


def _is_basis(
    mode: layer2_contracts.EffectiveModeSnapshot,
    forecast: layer2_contracts.HorizonForecast,
) -> bool:
    return (
        mode.effective_mode is layer2_contracts.SystemMode.BASIS
        or mode.fallback_basis
        or forecast.fallback_basis_required
    )


def _collect_and_score_dhw(
    slots: Sequence[layer2_contracts.ForecastSlot],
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
    slot_dt_s = layer2_contracts.DT_PLAN_S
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
        end_utc = start_utc + run_slots * slot_dt_s
        if start_slot + run_slots <= horizon_slots and end_utc <= max_end_utc:
            scheduled_block = layer2_contracts.ScheduledBlock(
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


def _make_legionella_plan(
    action: layer2_contracts.LegionellaActionKind,
    reason: layer2_contracts.ReasonCode,
    *,
    cutoff_temp_c: float,
    last_60c_utc: int | None,
    scheduled_block: layer2_contracts.ScheduledBlock | None = None,
    start_temp_c: float | None = None,
    electrical_energy_kwh: float = 0.0,
    est_cost_eur: float = 0.0,
    due_utc: int | None = None,
    needs_wp_preheat: bool = False,
) -> layer2_contracts.LegionellaPlan:
    return layer2_contracts.LegionellaPlan(
        action=action,
        reason=reason,
        block=scheduled_block,
        cutoff_temp_c=cutoff_temp_c,
        max_run_s=layer2_contracts.LEGIONELLA_MAX_RUN_S,
        estimated_start_temp_c=start_temp_c,
        estimated_energy_el_kwh=electrical_energy_kwh,
        estimated_cost_eur=est_cost_eur,
        last_60c_utc=last_60c_utc,
        due_deadline_utc=due_utc,
        requires_wp_preheat_first=needs_wp_preheat,
    )


def _plan_active_sonoff_legionella(
    dhw_rt: layer2_contracts.DhwRuntimeState,
    *,
    t0_utc: int,
    now_utc: int,
    cutoff_temp_c: float,
    last_60c_utc: int | None,
    reference_tank_temp_c: float,
    base_tank_temp_c: float,
    phase2_mutex_active: bool,
) -> layer2_contracts.LegionellaPlan:
    if phase2_mutex_active:
        return _make_legionella_plan(
            "blocked_mutex",
            layer2_contracts.ReasonCode.SAFE_HOLD,
            cutoff_temp_c=cutoff_temp_c,
            last_60c_utc=last_60c_utc,
            start_temp_c=reference_tank_temp_c,
        )
    if reference_tank_temp_c >= cutoff_temp_c or dhw_rt.legionella_session_latched:
        return _make_legionella_plan(
            "skip_recent_60c",
            layer2_contracts.ReasonCode.ON_TARGET,
            cutoff_temp_c=cutoff_temp_c,
            last_60c_utc=last_60c_utc,
            start_temp_c=reference_tank_temp_c,
        )
    slot_dt_s = layer2_contracts.DT_PLAN_S
    remaining_slots = estimate_legionella_slots(base_tank_temp_c, cutoff_temp_c)
    if dhw_rt.sonoff_run_elapsed_s > 0:
        elapsed_s = dhw_rt.sonoff_run_elapsed_s
    elif dhw_rt.sonoff_started_utc is not None:
        elapsed_s = max(0, now_utc - dhw_rt.sonoff_started_utc)
    else:
        elapsed_s = 0
    if elapsed_s > 0:
        remaining_budget_s = max(0, layer2_contracts.LEGIONELLA_MAX_RUN_S - elapsed_s)
        max_allowed_slots = max(1, math.ceil(remaining_budget_s / slot_dt_s))
        remaining_slots = min(remaining_slots, max_allowed_slots)
    scheduled_block = layer2_contracts.ScheduledBlock(
        0, remaining_slots, t0_utc, t0_utc + remaining_slots * slot_dt_s
    )
    return _make_legionella_plan(
        "hold_active_sonoff",
        layer2_contracts.ReasonCode.LEGIONELLA_ACTIVE,
        cutoff_temp_c=cutoff_temp_c,
        last_60c_utc=last_60c_utc,
        scheduled_block=scheduled_block,
        start_temp_c=base_tank_temp_c,
        electrical_energy_kwh=SONOFF_SLOT_ENERGY_KWH * remaining_slots,
    )


def _resolve_legionella_due_or_skip(
    *,
    mode: layer2_contracts.EffectiveModeSnapshot,
    t0_utc: int,
    now_utc: int,
    cutoff_temp_c: float,
    last_60c_utc: int | None,
    effective_tank_temp_c: float | None,
    away_started_utc: int | None,
    vacation_return_utc: int | None,
) -> tuple[int | None, layer2_contracts.LegionellaPlan | None]:
    if mode.cooling_active:
        return (
            None,
            _make_legionella_plan(
                "skip_away",
                layer2_contracts.ReasonCode.WP_COOLING,
                cutoff_temp_c=cutoff_temp_c,
                last_60c_utc=last_60c_utc,
                start_temp_c=effective_tank_temp_c,
            ),
        )
    if mode.effective_mode is layer2_contracts.SystemMode.AFWEZIG:
        if vacation_return_utc is None:
            return (
                None,
                _make_legionella_plan(
                    "skip_away",
                    layer2_contracts.ReasonCode.AWAY,
                    cutoff_temp_c=cutoff_temp_c,
                    last_60c_utc=last_60c_utc,
                    start_temp_c=effective_tank_temp_c,
                ),
            )
        if not is_vacation_legionella_required(
            away_started_utc, last_60c_utc, vacation_return_utc
        ):
            return (
                None,
                _make_legionella_plan(
                    "skip_recent_60c",
                    layer2_contracts.ReasonCode.LEGIONELLA_SKIPPED_7D,
                    cutoff_temp_c=cutoff_temp_c,
                    last_60c_utc=last_60c_utc,
                    start_temp_c=effective_tank_temp_c,
                ),
            )
        return vacation_return_utc - 3600, None
    if last_60c_utc is not None:
        due_utc = last_60c_utc + LEGIONELLA_DEADLINE_S
        if (now_utc - last_60c_utc) < LEGIONELLA_WINDOW_START_S:
            return (
                due_utc,
                _make_legionella_plan(
                    "skip_recent_60c",
                    layer2_contracts.ReasonCode.LEGIONELLA_SKIPPED_7D,
                    cutoff_temp_c=cutoff_temp_c,
                    last_60c_utc=last_60c_utc,
                    start_temp_c=effective_tank_temp_c,
                    due_utc=due_utc,
                ),
            )
        return due_utc, None
    return t0_utc + 86400, None


def _collect_legionella_windows(
    forecast_slots: Sequence[layer2_contracts.ForecastSlot],
    *,
    t0_utc: int,
    earliest_start_utc: int,
    limit_utc: int | None,
    base_tank_temp_c: float,
    cutoff_temp_c: float,
    dhw_block: layer2_contracts.ScheduledBlock | None,
    dhw_target_temp_c: float,
    dhw_reserved_slots: frozenset[int],
    needs_wp_preheat: bool,
    phase2_mutex_active: bool,
) -> list[tuple[layer2_contracts.ScheduledBlock, float]]:
    slot_dt_s = layer2_contracts.DT_PLAN_S
    candidate_windows: list[tuple[layer2_contracts.ScheduledBlock, float]] = []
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
        projected_start_temp_c = project_tank_temp_c(base_tank_temp_c, lead_hours)
        if dhw_block is not None and start_utc >= dhw_block.end_utc:
            post_dhw_hours = (start_utc - dhw_block.end_utc) / 3600.0
            projected_after_dhw_c = project_tank_temp_c(
                dhw_target_temp_c, post_dhw_hours
            )
            projected_start_temp_c = max(projected_start_temp_c, projected_after_dhw_c)
        legionella_slots = estimate_legionella_slots(
            projected_start_temp_c, cutoff_temp_c
        )
        end_utc = start_utc + legionella_slots * slot_dt_s
        fits_horizon = start_slot + legionella_slots <= horizon_slots
        fits_limit = limit_utc is None or end_utc <= limit_utc
        disjoint_from_dhw = all(
            (start_slot + offset) not in dhw_reserved_slots
            for offset in range(legionella_slots)
        )
        if fits_horizon and fits_limit and disjoint_from_dhw:
            window_block = layer2_contracts.ScheduledBlock(
                start_slot,
                start_slot + legionella_slots,
                start_utc,
                end_utc,
            )
            candidate_windows.append((window_block, projected_start_temp_c))
    return candidate_windows


def _select_legionella_window(
    candidate_windows: Sequence[tuple[layer2_contracts.ScheduledBlock, float]],
    forecast_slots: Sequence[layer2_contracts.ForecastSlot],
    *,
    t0_utc: int,
    earliest_start_utc: int,
    tz_name: str,
    use_basis_anchor: bool,
) -> tuple[layer2_contracts.ScheduledBlock, float]:
    if use_basis_anchor:
        target_anchor_utc = _next_local_anchor_utc(
            earliest_start_utc, 14, tz_name, weekday=6
        )
        return min(
            candidate_windows,
            key=lambda window: (
                abs(window[0].start_utc - target_anchor_utc),
                window[0].start_slot,
            ),
        )
    nominal_energy_kwh = SONOFF_SLOT_ENERGY_KWH * candidate_windows[0][0].n_slots

    def _legionella_window_key(
        window: tuple[layer2_contracts.ScheduledBlock, float],
    ) -> tuple[float, int]:
        window_block = window[0]
        price_ct_kwh = 100.0 * _mean_price(forecast_slots, window_block)
        lead_hours = max(0.0, (window_block.start_utc - t0_utc) / 3600.0)
        score_ct = (
            nominal_energy_kwh * price_ct_kwh
            + LEGIONELLA_TIME_TIEBREAKER_CT_PER_H * lead_hours
        )
        return (score_ct, window_block.start_slot)

    return min(candidate_windows, key=_legionella_window_key)


def plan_legionella(
    *,
    forecast: layer2_contracts.HorizonForecast,
    dhw_live: layer2_contracts.DhwLiveState,
    dhw_rt: layer2_contracts.DhwRuntimeState,
    mode: layer2_contracts.EffectiveModeSnapshot,
    dhw_plan: layer2_contracts.DhwPlan,
    options: layer2_contracts.UserPlannerOptions,
    now_utc: int,
    away_started_utc: int | None = None,
    vacation_return_utc: int | None = None,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> layer2_contracts.LegionellaPlan:
    """Plans weekly Sonoff legionella (`60-62 °C`, 7d-skip, no DHW overlap)."""
    slot_dt_s = layer2_contracts.DT_PLAN_S
    t0_utc = forecast.t0_utc if forecast.slots else now_utc - (now_utc % slot_dt_s)
    cutoff_temp_c = float(options.legionella_cutoff_c)
    last_60c_utc = dhw_rt.last_legionella_60c_utc
    effective_tank_temp_c, reference_tank_temp_c, base_tank_temp_c = (
        _resolve_tank_temps(dhw_live, 45.0)
    )
    phase2_mutex_active = (
        dhw_live.threeway_valve == "Tank" or dhw_live.wp_internal_heater_on
    )

    watchdog_locked_out = dhw_rt.legionella_watchdog_fault and (
        dhw_rt.legionella_lockout_until_utc is None
        or now_utc < dhw_rt.legionella_lockout_until_utc
    )
    if watchdog_locked_out:
        return _make_legionella_plan(
            "fault_watchdog",
            layer2_contracts.ReasonCode.LEGIONELLA_FAULT,
            cutoff_temp_c=cutoff_temp_c,
            last_60c_utc=last_60c_utc,
            start_temp_c=reference_tank_temp_c,
        )
    if reference_tank_temp_c is None:
        return _make_legionella_plan(
            "blocked_mutex",
            layer2_contracts.ReasonCode.SENSOR_STALE,
            cutoff_temp_c=cutoff_temp_c,
            last_60c_utc=last_60c_utc,
        )
    if dhw_live.sonoff_heater_on and dhw_rt.legionella_owned_by_bb:
        return _plan_active_sonoff_legionella(
            dhw_rt,
            t0_utc=t0_utc,
            now_utc=now_utc,
            cutoff_temp_c=cutoff_temp_c,
            last_60c_utc=last_60c_utc,
            reference_tank_temp_c=reference_tank_temp_c,
            base_tank_temp_c=base_tank_temp_c,
            phase2_mutex_active=phase2_mutex_active,
        )

    due_utc, early_plan = _resolve_legionella_due_or_skip(
        mode=mode,
        t0_utc=t0_utc,
        now_utc=now_utc,
        cutoff_temp_c=cutoff_temp_c,
        last_60c_utc=last_60c_utc,
        effective_tank_temp_c=effective_tank_temp_c,
        away_started_utc=away_started_utc,
        vacation_return_utc=vacation_return_utc,
    )
    if early_plan is not None:
        return early_plan

    is_vacation_mode = mode.effective_mode is layer2_contracts.SystemMode.AFWEZIG
    dhw_block = (
        dhw_plan.block if dhw_plan.action in ("schedule_wp", "hold_active_wp") else None
    )
    dhw_reserved_slots = _block_slots(dhw_block)
    vacation_preheat_done = (
        is_vacation_mode
        and vacation_return_utc is not None
        and dhw_rt.last_dhw_completed_utc is not None
        and dhw_rt.last_dhw_completed_utc >= vacation_return_utc - DHW_MIN_INTERVAL_S
    )
    needs_wp_preheat = (
        base_tank_temp_c < LEGIONELLA_PREHEAT_THRESHOLD_C
        and reference_tank_temp_c < LEGIONELLA_PREHEAT_THRESHOLD_C
        and not vacation_preheat_done
    )
    if needs_wp_preheat and dhw_block is None:
        return _make_legionella_plan(
            "wait_preheat_wp",
            layer2_contracts.ReasonCode.DHW_PLANNED,
            cutoff_temp_c=cutoff_temp_c,
            last_60c_utc=last_60c_utc,
            start_temp_c=base_tank_temp_c,
            due_utc=due_utc,
            needs_wp_preheat=True,
        )

    if needs_wp_preheat and dhw_block is not None:
        earliest_start_utc = max(t0_utc, dhw_block.end_utc)
    elif is_vacation_mode and vacation_return_utc:
        earliest_start_utc = max(t0_utc, vacation_return_utc - 8 * 3600)
    else:
        earliest_start_utc = t0_utc

    candidate_windows: list[tuple[layer2_contracts.ScheduledBlock, float]] = []
    limit_fallbacks: list[int | None] = [due_utc]
    if is_vacation_mode and vacation_return_utc:
        limit_fallbacks.append(vacation_return_utc)
    limit_fallbacks.append(None)
    for limit_utc in limit_fallbacks:
        candidate_windows = _collect_legionella_windows(
            forecast.slots,
            t0_utc=t0_utc,
            earliest_start_utc=earliest_start_utc,
            limit_utc=limit_utc,
            base_tank_temp_c=base_tank_temp_c,
            cutoff_temp_c=cutoff_temp_c,
            dhw_block=dhw_block,
            dhw_target_temp_c=dhw_plan.target_temp_c,
            dhw_reserved_slots=dhw_reserved_slots,
            needs_wp_preheat=needs_wp_preheat,
            phase2_mutex_active=phase2_mutex_active,
        )
        if candidate_windows:
            break

    if not candidate_windows:
        if is_vacation_mode:
            no_window_action: layer2_contracts.LegionellaActionKind = "skip_away"
            no_window_reason = layer2_contracts.ReasonCode.AWAY
        else:
            no_window_action = "wait_preheat_wp"
            no_window_reason = layer2_contracts.ReasonCode.LEGIONELLA_PLANNED
        return _make_legionella_plan(
            no_window_action,
            no_window_reason,
            cutoff_temp_c=cutoff_temp_c,
            last_60c_utc=last_60c_utc,
            start_temp_c=base_tank_temp_c,
            due_utc=due_utc,
            needs_wp_preheat=needs_wp_preheat,
        )

    scheduled_block, selected_start_temp_c = _select_legionella_window(
        candidate_windows,
        forecast.slots,
        t0_utc=t0_utc,
        earliest_start_utc=earliest_start_utc,
        tz_name=tz_name,
        use_basis_anchor=_is_basis(mode, forecast) and not is_vacation_mode,
    )
    electrical_energy_kwh = SONOFF_SLOT_ENERGY_KWH * scheduled_block.n_slots
    est_cost_eur = electrical_energy_kwh * _mean_price(forecast.slots, scheduled_block)
    schedule_reason = (
        layer2_contracts.ReasonCode.VACATION_PREHEAT
        if is_vacation_mode
        else layer2_contracts.ReasonCode.LEGIONELLA_PLANNED
    )
    return _make_legionella_plan(
        "schedule_sonoff",
        schedule_reason,
        cutoff_temp_c=cutoff_temp_c,
        last_60c_utc=last_60c_utc,
        scheduled_block=scheduled_block,
        start_temp_c=selected_start_temp_c,
        electrical_energy_kwh=electrical_energy_kwh,
        est_cost_eur=est_cost_eur,
        due_utc=due_utc,
        needs_wp_preheat=needs_wp_preheat,
    )


def _finalize_dhw_cv_plan(
    *,
    dhw_plan: layer2_contracts.DhwPlan,
    day_plan: layer2_contracts.DayPlan,
    cv_eval_calls: int,
    forecast: layer2_contracts.HorizonForecast,
    dhw_live: layer2_contracts.DhwLiveState,
    dhw_runtime: layer2_contracts.DhwRuntimeState,
    mode: layer2_contracts.EffectiveModeSnapshot,
    options: layer2_contracts.UserPlannerOptions,
    now_utc: int,
    away_started_utc: int | None,
    vacation_return_utc: int | None,
    tz_name: str,
    buffer_harvesting_allowed: bool,
) -> CombinedDhwCvPlan:
    legionella_plan = plan_legionella(
        forecast=forecast,
        dhw_live=dhw_live,
        dhw_rt=dhw_runtime,
        mode=mode,
        dhw_plan=dhw_plan,
        options=options,
        now_utc=now_utc,
        away_started_utc=away_started_utc,
        vacation_return_utc=vacation_return_utc,
        tz_name=tz_name,
    )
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
    if day_plan.slots:
        annotated_slots = tuple(
            replace(
                slot,
                dhw_reserved=(slot_idx in dhw_slot_indices),
                legionella_planned=(slot_idx in legionella_slot_indices),
            )
            for slot_idx, slot in enumerate(day_plan.slots)
        )
        day_plan = replace(day_plan, slots=annotated_slots)
    return CombinedDhwCvPlan(
        day_plan=day_plan,
        dhw_plan=dhw_plan,
        legionella_plan=legionella_plan,
        dhw_runtime=dhw_runtime,
        buffer_harvesting_allowed=buffer_harvesting_allowed,
        cv_eval_calls=cv_eval_calls,
    )


def _collect_vacation_dhw_candidates(
    *,
    forecast_slots: Sequence[layer2_contracts.ForecastSlot],
    twin: contracts.ThermalTwinProtocol,
    t0_utc: int,
    horizon_end_utc: int,
    guard_start_slot: int,
    model_tank_temp_c: float,
    target_c: float,
    options: layer2_contracts.UserPlannerOptions,
    dhw_runtime: layer2_contracts.DhwRuntimeState,
    away_started_utc: int | None,
    vacation_return_utc: int,
) -> tuple[list[_DhwCandidate], int, int]:
    slot_dt_s = layer2_contracts.DT_PLAN_S
    earliest_start_utc = max(
        t0_utc + guard_start_slot * slot_dt_s,
        vacation_return_utc - 8 * 3600,
    )
    deadline_utc = vacation_return_utc - 3600
    if model_tank_temp_c < LEGIONELLA_PREHEAT_THRESHOLD_C and (
        is_vacation_legionella_required(
            away_started_utc,
            dhw_runtime.last_legionella_60c_utc,
            vacation_return_utc,
        )
    ):
        legionella_slots = estimate_legionella_slots(
            target_c, options.legionella_cutoff_c
        )
        dhw_wp_slots, _ = estimate_dhw_run_slots(model_tank_temp_c, target_c, 0.0)
        if (
            deadline_utc - legionella_slots * slot_dt_s
            >= earliest_start_utc + dhw_wp_slots * slot_dt_s
        ):
            deadline_utc -= legionella_slots * slot_dt_s
    scored_candidates: list[_DhwCandidate] = []
    if forecast_slots and earliest_start_utc < horizon_end_utc:
        scored_candidates = _collect_and_score_dhw(
            forecast_slots,
            twin,
            t0_utc,
            earliest_start_utc,
            min(horizon_end_utc, deadline_utc),
            model_tank_temp_c,
            target_c,
            0.0,
        )
        if not scored_candidates:
            scored_candidates = _collect_and_score_dhw(
                forecast_slots,
                twin,
                t0_utc,
                earliest_start_utc,
                min(horizon_end_utc, vacation_return_utc),
                model_tank_temp_c,
                target_c,
                0.0,
            )
    return scored_candidates, earliest_start_utc, deadline_utc


def _collect_standard_dhw_candidates(
    *,
    forecast_slots: Sequence[layer2_contracts.ForecastSlot],
    twin: contracts.ThermalTwinProtocol,
    t0_utc: int,
    horizon_end_utc: int,
    guard_start_slot: int,
    model_tank_temp_c: float,
    target_c: float,
    dhw_runtime: layer2_contracts.DhwRuntimeState,
) -> tuple[list[_DhwCandidate], int, int, bool]:
    slot_dt_s = layer2_contracts.DT_PLAN_S
    last_completed_utc = (
        dhw_runtime.last_dhw_completed_utc
        if dhw_runtime.last_dhw_completed_utc is not None
        else t0_utc - 20 * 3600
    )
    earliest_start_utc = max(
        t0_utc + guard_start_slot * slot_dt_s,
        last_completed_utc + DHW_MIN_INTERVAL_S,
    )
    deadline_utc = last_completed_utc + DHW_MAX_INTERVAL_S
    max_interval_forced = False
    scored_candidates: list[_DhwCandidate] = []
    if forecast_slots and earliest_start_utc < horizon_end_utc:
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
        if not scored_candidates:
            max_interval_forced = True
            scored_candidates = _collect_and_score_dhw(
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
    return scored_candidates, earliest_start_utc, deadline_utc, max_interval_forced


def _select_dhw_and_cv_plan(
    scored_candidates: Sequence[_DhwCandidate],
    *,
    earliest_start_utc: int,
    evaluate_cv: Callable[[frozenset[int]], layer2_contracts.DayPlan],
    previous_dhw_plan: layer2_contracts.DhwPlan | None,
    tz_name: str,
    is_basis: bool,
) -> tuple[layer2_contracts.DayPlan, _DhwCandidate, int]:
    if is_basis:
        target_anchor_utc = _next_local_anchor_utc(earliest_start_utc, 13, tz_name)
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
        None if is_basis or previous_dhw_plan is None else previous_dhw_plan.block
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
        pair: tuple[layer2_contracts.DayPlan, _DhwCandidate],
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


def plan_dhw_and_cv(
    *,
    forecast: layer2_contracts.HorizonForecast,
    twin: contracts.ThermalTwinProtocol,
    dhw_live: layer2_contracts.DhwLiveState,
    dhw_rt: layer2_contracts.DhwRuntimeState,
    mode: layer2_contracts.EffectiveModeSnapshot,
    options: layer2_contracts.UserPlannerOptions,
    evaluate_cv: Callable[[frozenset[int]], layer2_contracts.DayPlan],
    now_utc: int,
    guests_active: bool = False,
    guests_until_utc: int | None = None,
    away_started_utc: int | None = None,
    vacation_return_utc: int | None = None,
    cv_active_run_s: int = 0,
    previous_dhw_plan: layer2_contracts.DhwPlan | None = None,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> CombinedDhwCvPlan:
    """1-pass (+ max 2 overlap re-evals) coupled CV, DHW & Legionella planner."""
    slot_dt_s = layer2_contracts.DT_PLAN_S
    if forecast.slots:
        t0_utc = forecast.t0_utc
        horizon_end_utc = forecast.slots[-1].ts_utc + slot_dt_s
    else:
        t0_utc = now_utc - (now_utc % slot_dt_s)
        horizon_end_utc = t0_utc

    guests_resolution = resolve_guests_dhw_target(
        dhw_live,
        guests_active=guests_active,
        guests_until_utc=guests_until_utc,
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
    effective_tank_temp_c, reference_tank_temp_c, model_tank_temp_c = (
        _resolve_tank_temps(dhw_live, 42.0)
    )
    buffer_harvesting_allowed = (
        mode.effective_mode is not layer2_contracts.SystemMode.ZOMER
        and not mode.cooling_active
    )

    def _finish(
        dhw_plan: layer2_contracts.DhwPlan,
        day_plan: layer2_contracts.DayPlan,
        cv_eval_calls: int,
    ) -> CombinedDhwCvPlan:
        return _finalize_dhw_cv_plan(
            dhw_plan=dhw_plan,
            day_plan=day_plan,
            cv_eval_calls=cv_eval_calls,
            forecast=forecast,
            dhw_live=dhw_live,
            dhw_runtime=updated_dhw_runtime,
            mode=mode,
            options=options,
            now_utc=now_utc,
            away_started_utc=away_started_utc,
            vacation_return_utc=vacation_return_utc,
            tz_name=tz_name,
            buffer_harvesting_allowed=buffer_harvesting_allowed,
        )

    def _skip(
        action: layer2_contracts.DhwActionKind,
        reason: layer2_contracts.ReasonCode,
        deadline_utc: int | None = None,
    ) -> CombinedDhwCvPlan:
        skipped_dhw_plan = layer2_contracts.DhwPlan(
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
        active_block = layer2_contracts.ScheduledBlock(
            0, remaining_slots, t0_utc, t0_utc + remaining_slots * slot_dt_s
        )
        active_dhw_plan = layer2_contracts.DhwPlan(
            action="hold_active_wp",
            reason=layer2_contracts.ReasonCode.DHW_ACTIVE,
            target_temp_c=target_c,
            guest_mode_active=guests_resolution.effective_guests_active,
            block=active_block,
            pending_target_write_c=guests_resolution.pending_target_write_c,
            estimated_start_temp_c=model_tank_temp_c,
            estimated_energy_th_kwh=thermal_energy_kwh,
        )
        return _finish(active_dhw_plan, evaluate_cv(_block_slots(active_block)), 1)
    if mode.cooling_active:
        return _skip("skip_away", layer2_contracts.ReasonCode.WP_COOLING)

    is_vacation_mode = mode.effective_mode is layer2_contracts.SystemMode.AFWEZIG
    if is_vacation_mode and vacation_return_utc is None:
        return _skip("skip_away", layer2_contracts.ReasonCode.AWAY)
    if (
        reference_tank_temp_c is not None
        and reference_tank_temp_c >= target_c - sonoff_guard.DHW_HOT_SKIP_MARGIN_C
        and updated_dhw_runtime.dhw_hot_streak_s >= sonoff_guard.DHW_HOT_SKIP_HOLD_S
    ):
        return _skip("skip_already_hot", layer2_contracts.ReasonCode.DHW_SKIPPED_HOT)

    min_run_guard_slots = (
        math.ceil((options.min_run_s - cv_active_run_s) / slot_dt_s)
        if 0 < cv_active_run_s < options.min_run_s
        else 0
    )
    sonoff_guard_slots = 1 if dhw_live.sonoff_heater_on else 0
    guard_start_slot = max(min_run_guard_slots, sonoff_guard_slots)

    max_interval_forced = False
    if is_vacation_mode and vacation_return_utc is not None:
        if (
            updated_dhw_runtime.last_dhw_completed_utc is not None
            and updated_dhw_runtime.last_dhw_completed_utc
            >= vacation_return_utc - 12 * 3600
        ):
            return _skip(
                "skip_min_interval",
                layer2_contracts.ReasonCode.DHW_SKIPPED_INTERVAL,
            )
        scored_candidates, earliest_start_utc, deadline_utc = (
            _collect_vacation_dhw_candidates(
                forecast_slots=forecast.slots,
                twin=twin,
                t0_utc=t0_utc,
                horizon_end_utc=horizon_end_utc,
                guard_start_slot=guard_start_slot,
                model_tank_temp_c=model_tank_temp_c,
                target_c=target_c,
                options=options,
                dhw_runtime=updated_dhw_runtime,
                away_started_utc=away_started_utc,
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
            horizon_end_utc=horizon_end_utc,
            guard_start_slot=guard_start_slot,
            model_tank_temp_c=model_tank_temp_c,
            target_c=target_c,
            dhw_runtime=updated_dhw_runtime,
        )

    if not scored_candidates:
        if is_vacation_mode:
            return _skip("skip_away", layer2_contracts.ReasonCode.AWAY, deadline_utc)
        return _skip(
            "skip_min_interval",
            layer2_contracts.ReasonCode.DHW_SKIPPED_INTERVAL,
            deadline_utc,
        )

    selected_cv_plan, selected_candidate, cv_eval_calls = _select_dhw_and_cv_plan(
        scored_candidates,
        earliest_start_utc=earliest_start_utc,
        evaluate_cv=evaluate_cv,
        previous_dhw_plan=previous_dhw_plan,
        tz_name=tz_name,
        is_basis=_is_basis(mode, forecast) and not is_vacation_mode,
    )
    scheduled_block = selected_candidate.block
    plan_reason = (
        layer2_contracts.ReasonCode.VACATION_PREHEAT
        if is_vacation_mode
        else layer2_contracts.ReasonCode.DHW_PLANNED
    )
    force_pulse = scheduled_block.start_slot == 0 and needs_dhw_force_pulse(
        dhw_live, target_c
    )
    dhw_plan = layer2_contracts.DhwPlan(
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
        force_pulse_needed=force_pulse,
    )
    return _finish(dhw_plan, selected_cv_plan, cv_eval_calls)


__all__ = [
    "C_DHW_WH_K",
    "DHW_COP_REF",
    "DHW_HYSTERESIS_BONUS_CT",
    "DHW_MAX_INTERVAL_S",
    "DHW_MIN_INTERVAL_S",
    "DHW_PANASONIC_HYSTERESIS_C",
    "DHW_STANDBY_LOSS_C_PER_H",
    "EPS_COP_CT_KWH_EL",
    "LEGIONELLA_DEADLINE_S",
    "LEGIONELLA_PREHEAT_THRESHOLD_C",
    "LEGIONELLA_TIME_TIEBREAKER_CT_PER_H",
    "LEGIONELLA_WINDOW_START_S",
    "P_CAP_NEG_EUR_KWH",
    "SONOFF_HEATER_KW",
    "SONOFF_SLOT_ENERGY_KWH",
    "CombinedDhwCvPlan",
    "GuestsDhwResolution",
    "dhw_heat_price_ct_kwh",
    "estimate_dhw_run_slots",
    "estimate_effective_tank_temp_c",
    "estimate_legionella_slots",
    "is_vacation_legionella_required",
    "needs_dhw_force_pulse",
    "plan_dhw_and_cv",
    "plan_legionella",
    "project_tank_temp_c",
    "resolve_guests_dhw_target",
]
