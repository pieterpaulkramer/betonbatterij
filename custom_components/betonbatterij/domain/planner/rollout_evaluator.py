"""Pure-Python First-Law rollout evaluator and compiled planning context.

Compiles a per-tick reusable `CompiledPlanContext` (ZOH stepper, live COP grid,
passive baseline trajectory, and prefix sums) and evaluates candidate
`HeatingBlock` schedules through the 200 L buffer, harvesting, and ZOH floor
model. Zero `homeassistant.*`, `numpy`, `scipy`, `zoh_kalman`, `hydraulics`,
`priors`, `const`, or `domain/twin/engine.py` imports (`"requirements": []`).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

from .. import contracts, primitives
from ..control_contracts import (
    DT_PLAN_S,
    ForecastSlot,
    HeatingBlock,
    ObjectiveBreakdown,
    PlanRequest,
    PlanSlot,
    SystemMode,
)
from . import planner_objective

C_BUF_WH_K: float = primitives.C_BUF_WH_K
Q_BUF_LOSS_W: float = 25.0
P_WP_MAX_TH_W: float = 9000.0
C_START_CT: float = 5.0
EMERGENCY_MIN_AIR_C: float = primitives.EMERGENCY_MIN_AIR_C
TCAP_MIN_SINK_FACTOR: float = 0.85
BUFFER_HARVEST_MARGIN_C: float = primitives.BUFFER_HARVEST_MARGIN_C
BUFFER_HARVEST_MAX_SLOTS: int = 2

_DT_PLAN_S: float = float(DT_PLAN_S)
_DT_PLAN_H: float = planner_objective.DT_PLAN_H
_WARM_FREE_MARGIN_C: float = planner_objective.WARM_FREE_MARGIN_C
_MAX_AIR_OVERSHOOT_C: float = planner_objective.MAX_AIR_OVERSHOOT_C
_T_AIR_ABS_MAX_C: float = planner_objective.T_AIR_ABS_MAX_C
_P_AUX_EC_PUMP_W: float = planner_objective.P_AUX_EC_PUMP_W
_SLOT_AUX_ENERGY_KWH: float = _P_AUX_EC_PUMP_W * _DT_PLAN_H * 0.001
_BUFFER_IDLE_DECAY_ALPHA: float = math.exp(-_DT_PLAN_H / 10.0)
_SLOT_MAX_THERMAL_WH: float = P_WP_MAX_TH_W * _DT_PLAN_H
_SLOT_BUFFER_LOSS_WH: float = Q_BUF_LOSS_W * _DT_PLAN_H
_SLOT_AVAILABLE_THERMAL_WH: float = _SLOT_MAX_THERMAL_WH - _SLOT_BUFFER_LOSS_WH

ScheduleBlocks = tuple[HeatingBlock, ...]


class ThermalTrajectory(NamedTuple):
    """Per-slot `(air, floor, surface)` temperature trajectory [°C]."""

    air: tuple[float, ...] = ()
    floor: tuple[float, ...] = ()
    surface: tuple[float, ...] = ()


class _PassiveTrajectory(NamedTuple):
    air: tuple[float, ...]
    floor: tuple[float, ...]
    disturbance: tuple[float, ...]
    surface: tuple[float, ...]


class PassiveCostPrefixes(NamedTuple):
    """Cumulative passive comfort/emergency costs for O(1) prefix jumping."""

    cold_ct: tuple[float, ...]
    warm_ct: tuple[float, ...]
    emergency_deg_h: tuple[float, ...]


class _BlockBounds(NamedTuple):
    start_slot: int
    end_slot: int
    t_sup_c: int
    is_mandatory: bool


class _SlotThermalStep(NamedTuple):
    floor_heat_w: float
    next_buffer_temp_c: float
    slot_cop: float
    thermal_energy_kwh: float = 0.0
    reported_electric_kwh: float = 0.0
    slot_energy_ct: float = 0.0
    slot_switch_ct: float = 0.0
    harvest_active: bool = False
    reported_t_sup_c: int | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class CompiledPlanContext:
    """Reusable per-tick ZOH stepper, COP grid, and passive baseline context."""

    t0_utc: int
    param_epoch: int
    effective_mode: SystemMode
    has_live_epex_prices: bool
    stepper: contracts.CompiledHorizonStepper
    init_state: contracts.ThermalState
    k_hx_wk_eff: float
    k_hx_bg_eff: float
    alpha_buf_harv: float
    t_sup_min: int
    t_sup_max: int
    slots: tuple[ForecastSlot, ...]
    cop_live: tuple[tuple[float, ...], ...]
    c_th_eff: tuple[tuple[float, ...], ...]
    c_aux_eff: tuple[float, ...]
    cop_live_28: tuple[float, ...]
    lambda_term: float
    air_max_passive: tuple[float, ...]
    passive_traj: _PassiveTrajectory
    prefix_s: tuple[float, ...]
    prefix_tout: tuple[float, ...]
    _tcap_raw: Callable[[float, float], float]
    _tcap_cache: dict[tuple[float, int], float]

    def tcap_min(self, t_out_mean: float, t_sup_int: int) -> float:
        """Returns memoized T-CAP minimum thermal power [W] at 19-20 Hz."""
        cache_key = (round(t_out_mean, 3), t_sup_int)
        cached = self._tcap_cache.get(cache_key)
        if cached is None:
            cached = float(self._tcap_raw(t_out_mean, float(t_sup_int)))
            self._tcap_cache[cache_key] = cached
        return cached


@dataclasses.dataclass(frozen=True, slots=True)
class CandidateEval:
    """Evaluated candidate schedule with objective breakdown and guardrail flags."""

    blocks: ScheduleBlocks
    objective: ObjectiveBreakdown
    upper_guardrails_ok: bool
    sink_capacity_ok: bool
    pvc_violation_deg_h: float
    air_violation_deg_h: float
    plan_slots: tuple[PlanSlot, ...] = ()
    trajectory: ThermalTrajectory = dataclasses.field(default_factory=ThermalTrajectory)

    @property
    def valid(self) -> bool:
        """True when both upper guardrails and T-CAP sink capacity hold."""
        return self.upper_guardrails_ok and self.sink_capacity_ok

    def rank_key(self) -> tuple[int, float, float, float, float]:
        """Lexicographic key separating feasibility, PVC safety, air, frost, cost.

        Feasible schedules (`0`) always beat guardrail/sink breaches (`1`).
        Among infeasible fallbacks, `pvc_violation_deg_h` strictly precedes air
        overshoot, frost deficit, and monetary cost so cheap/negative EPEX
        prices can never trade off PVC floor adhesive safety.
        """
        if self.valid:
            return (
                0,
                0.0,
                0.0,
                self.objective.emergency_violation_deg_h,
                self.objective.total_ct,
            )
        return (
            1,
            self.pvc_violation_deg_h,
            self.air_violation_deg_h,
            self.objective.emergency_violation_deg_h,
            self.objective.total_ct,
        )


@dataclasses.dataclass(slots=True)
class _RolloutState:
    """Mutable working state across one candidate horizon rollout."""

    remaining_min_run_slots: int
    should_check_sink: bool
    baseline_air_c: Sequence[float] | None
    baseline_surface_c: Sequence[float] | None
    air_temp_c: float
    floor_temp_c: float
    disturbance_w: float
    buffer_temp_c: float
    surface_temp_c: float
    start_slot_idx: int = 0
    was_wp_active: bool = False
    harvest_eligible: bool = False
    harvest_slots_used: int = 0
    total_energy_ct: float = 0.0
    total_cold_ct: float = 0.0
    total_warm_ct: float = 0.0
    total_switch_ct: float = 0.0
    emergency_violation_deg_h: float = 0.0
    pvc_violation_deg_h: float = 0.0
    air_violation_deg_h: float = 0.0
    upper_guardrails_ok: bool = True
    sink_capacity_ok: bool = True
    block_sink_sum_w: float = 0.0
    block_outdoor_temp_sum_c: float = 0.0
    block_active_slots: int = 0
    air_trajectory_c: list[float] = dataclasses.field(default_factory=list)
    floor_trajectory_c: list[float] = dataclasses.field(default_factory=list)
    surface_trajectory_c: list[float] = dataclasses.field(default_factory=list)
    plan_slots: list[PlanSlot] = dataclasses.field(default_factory=list)


def compile_plan_context(
    twin: contracts.ThermalTwinProtocol,
    request: PlanRequest,
) -> CompiledPlanContext:
    """Compiles reusable ZOH stepper, COP grid (1x/slot), and passive baseline."""
    forecast_slots = request.horizon.slots
    horizon_len = len(forecast_slots)
    if horizon_len > 0 and (
        len(request.exog_wk) < horizon_len
        or len(request.wk_schedule.t_set_c) < horizon_len
        or len(request.wk_schedule.t_warm_anchor_c) < horizon_len
    ):
        raise ValueError(f"Horizon inputs must have at least {horizon_len} slots")

    initial_state = planner_objective.clip_planner_initial_state(
        twin.get_zone_snapshot("wk")
    )
    stepper = twin.compile_horizon_stepper(
        "wk", request.exog_wk[:horizon_len], dt_s=_DT_PLAN_S
    )
    params = stepper.params
    k_hx_by_group = twin.effective_k_hx_by_group_w_k()
    raw_k_hx_wk = float(k_hx_by_group.get("wk", stepper.k_hx_eff_w_k))
    k_hx_wk = (
        raw_k_hx_wk if raw_k_hx_wk > 0.0 else max(1.0, float(stepper.k_hx_eff_w_k))
    )
    # `wk` and `gang` share the single ground-floor (`bg`) relay valve: the 2R2C
    # model injects only `q_wk` into the living-room slab, while WP thermal load,
    # 9 kW First-Law cap, buffer harvest, and T-CAP sink checks scale by `k_hx_bg`.
    k_hx_bg = k_hx_wk + max(0.0, float(k_hx_by_group.get("gang", 0.0)))

    total_loss_w_k = max(1.0, params.h_loss_w_k + params.h_up_w_k + params.h_down_w_k)
    tau_passive_h = max(6.0, (params.c_air_wh_k + params.c_floor_wh_k) / total_loss_w_k)
    passive_ceiling_decay = math.exp(-_DT_PLAN_H / tau_passive_h)

    t_sup_min = int(request.options.t_sup_min_c)
    t_sup_max = max(t_sup_min, int(request.options.t_sup_max_c))
    supply_grid = tuple(float(t) for t in range(t_sup_min, t_sup_max + 1))
    has_ref_28 = t_sup_min <= 28 <= t_sup_max
    cop_query = (
        supply_grid
        if has_ref_28
        else (*supply_grid, planner_objective.LAMBDA_TERM_REF_T_SUP_C)
    )

    heat_price_fn = planner_objective.effective_heat_price_ct_kwh
    effective_mode = request.mode.effective_mode
    vacation_slots = request.wk_schedule.vacation_preheat_slots
    warm_anchors = request.wk_schedule.t_warm_anchor_c

    eff_prices: list[float] = []
    live_cops: list[tuple[float, ...]] = []
    c_th_grid: list[tuple[float, ...]] = []
    c_aux_list: list[float] = []
    cop_live_28_list: list[float] = []
    cop_eff_28_list: list[float] = []
    air_ceilings: list[float] = []
    prefix_s: list[float] = [0.0]
    prefix_tout: list[float] = [0.0]

    away_price = planner_objective.FLAT_REF_PRICE_EUR_KWH
    away_cop = planner_objective.COP_REF_CV
    flat_c_th = (heat_price_fn(away_price, away_cop),) * len(supply_grid)
    flat_c_aux = planner_objective.compute_energy_cost_ct(
        away_price, 0.0, 1.0, _DT_PLAN_H, _P_AUX_EC_PUMP_W
    )

    for idx, slot in enumerate(forecast_slots):
        is_vac = (
            effective_mode is SystemMode.AFWEZIG
            and idx < len(vacation_slots)
            and bool(vacation_slots[idx])
        )
        use_flat_away = effective_mode is SystemMode.AFWEZIG and not is_vac
        t_out_c = float(slot.t_out_c)
        raw_cops = twin.predict_cop_cv_grid(t_out_c, float(slot.rh_out_pct), cop_query)
        slot_cops = tuple(
            max(1.0, c) for c in (raw_cops if has_ref_28 else raw_cops[:-1])
        )
        cop_28 = slot_cops[28 - t_sup_min] if has_ref_28 else max(1.0, raw_cops[-1])

        if use_flat_away:
            p_eff, cop_eff_28, c_aux, c_th = away_price, away_cop, flat_c_aux, flat_c_th
        else:
            p_eff = float(slot.p_kaal_eur_kwh)
            cop_eff_28 = cop_28
            c_aux = planner_objective.compute_energy_cost_ct(
                p_eff, 0.0, 1.0, _DT_PLAN_H, _P_AUX_EC_PUMP_W
            )
            c_th = tuple(heat_price_fn(p_eff, c) for c in slot_cops)

        ceil_c = planner_objective.air_ceiling_c(warm_anchors[idx])
        if not air_ceilings or ceil_c >= air_ceilings[-1]:
            air_ceilings.append(ceil_c)
        else:
            air_ceilings.append(
                ceil_c + passive_ceiling_decay * (air_ceilings[-1] - ceil_c)
            )

        eff_prices.append(p_eff)
        live_cops.append(slot_cops)
        c_th_grid.append(c_th)
        c_aux_list.append(c_aux)
        cop_live_28_list.append(cop_28)
        cop_eff_28_list.append(cop_eff_28)
        prefix_s.append(prefix_s[-1] + heat_price_fn(p_eff, cop_eff_28))
        prefix_tout.append(prefix_tout[-1] + t_out_c)

    p_air, p_floor, p_dist = stepper.rollout_passive(initial_state)
    gamma = stepper.gamma_surface
    p_surf = tuple(a + gamma * (f - a) for a, f in zip(p_air, p_floor, strict=True))
    lambda_term = planner_objective.compute_lambda_term_ct_kwh_th(
        eff_prices, cop_eff_28_list
    )

    return CompiledPlanContext(
        t0_utc=int(request.horizon.t0_utc),
        param_epoch=twin.param_epoch,
        effective_mode=effective_mode,
        has_live_epex_prices=bool(request.horizon.has_live_epex_prices),
        stepper=stepper,
        init_state=initial_state,
        k_hx_wk_eff=k_hx_wk,
        k_hx_bg_eff=k_hx_bg,
        alpha_buf_harv=math.exp(-_DT_PLAN_H * k_hx_bg / C_BUF_WH_K),
        t_sup_min=t_sup_min,
        t_sup_max=t_sup_max,
        slots=forecast_slots,
        cop_live=tuple(live_cops),
        c_th_eff=tuple(c_th_grid),
        c_aux_eff=tuple(c_aux_list),
        cop_live_28=tuple(cop_live_28_list),
        lambda_term=lambda_term,
        air_max_passive=tuple(air_ceilings),
        passive_traj=_PassiveTrajectory(p_air, p_floor, p_dist, p_surf),
        prefix_s=tuple(prefix_s),
        prefix_tout=tuple(prefix_tout),
        _tcap_raw=twin.tcap_min_thermal_power_w,
        _tcap_cache={},
    )


def _compute_active_wp_slot_thermal(
    supply_temp_c: float,
    floor_temp_c: float,
    buffer_temp_c: float,
    k_hx_wk: float,
    bg_to_wk_ratio: float,
) -> tuple[float, float, float]:
    """Enforces First-Law 9 kW / 2250 Wh thermal cap for one active WP slot."""
    q_wk_nom = (
        k_hx_wk * (supply_temp_c - floor_temp_c)
        if supply_temp_c > floor_temp_c
        else 0.0
    )
    e_bg_wh = bg_to_wk_ratio * q_wk_nom * _DT_PLAN_H
    e_buf_wh = C_BUF_WH_K * (supply_temp_c - buffer_temp_c)
    e_total_wh = max(0.0, e_bg_wh + e_buf_wh + _SLOT_BUFFER_LOSS_WH)
    if e_total_wh <= _SLOT_MAX_THERMAL_WH:
        return q_wk_nom, e_total_wh, supply_temp_c
    if e_bg_wh > _SLOT_AVAILABLE_THERMAL_WH:
        return (
            q_wk_nom * (_SLOT_AVAILABLE_THERMAL_WH / e_bg_wh),
            _SLOT_MAX_THERMAL_WH,
            buffer_temp_c,
        )
    next_buf = buffer_temp_c + (_SLOT_AVAILABLE_THERMAL_WH - e_bg_wh) / C_BUF_WH_K
    return q_wk_nom, _SLOT_MAX_THERMAL_WH, next_buf


def _compute_harvest_slot_thermal(
    floor_temp_c: float,
    buffer_temp_c: float,
    alpha_harv: float,
    bg_to_wk_ratio: float,
) -> tuple[float, float]:
    """Computes floor power [W] and post-slot buffer temperature during harvest."""
    stop_c = floor_temp_c + BUFFER_HARVEST_MARGIN_C
    decay_c = floor_temp_c + alpha_harv * (buffer_temp_c - floor_temp_c)
    next_buf = stop_c if stop_c >= decay_c else decay_c
    q_wk = (
        C_BUF_WH_K * (buffer_temp_c - next_buf) / (bg_to_wk_ratio * _DT_PLAN_H)
        if buffer_temp_c > next_buf
        else 0.0
    )
    return q_wk, next_buf


def _accumulate_soft_violations(
    next_surf_c: float,
    surf_before_c: float,
    max_surf_c: float,
    next_air_c: float,
    passive_ceil_c: float,
    *,
    wp_active: bool,
) -> tuple[float, float]:
    """Computes per-slot PVC and air overshoot integrals [deg*h]."""
    surf_over = max(0.0, next_surf_c - max_surf_c)
    if wp_active and surf_before_c > max_surf_c:
        surf_over += surf_before_c - max_surf_c
    air_over = max(0.0, next_air_c - passive_ceil_c)
    return surf_over * _DT_PLAN_H, air_over * _DT_PLAN_H


def _is_slot_guardrail_violated(
    state: _RolloutState,
    slot_idx: int,
    surf_before_c: float,
    warm_anchor_c: float,
    passive_ceil_c: float,
    max_surf_c: float,
    *,
    wp_active: bool,
) -> bool:
    """Checks hard PVC and baseline-relaxed air ceilings for one rollout slot."""
    pvc_bad, air_bad = planner_objective.check_guardrails_step(
        state.air_temp_c,
        state.surface_temp_c,
        surf_before_c,
        warm_anchor_c,
        wp_active=wp_active,
        slot_index=slot_idx,
        remaining_min_run_slots=state.remaining_min_run_slots,
        max_surface_temp_c=max_surf_c,
        base_t_air_c=None
        if state.baseline_air_c is None
        else state.baseline_air_c[slot_idx],
        base_t_surf_c=None
        if state.baseline_surface_c is None
        else state.baseline_surface_c[slot_idx],
        air_max_passive_c=passive_ceil_c,
    )
    return pvc_bad or air_bad


def _record_slot_telemetry(
    state: _RolloutState,
    forecast_slot: ForecastSlot,
    thermal: _SlotThermalStep,
    slot_cost_ct: float,
    *,
    wp_active: bool,
    dhw_reserved: bool,
    record_traj: bool,
    record_slots: bool,
) -> None:
    """Appends optional trajectory points and `PlanSlot` record for one slot."""
    if record_traj:
        state.air_trajectory_c.append(state.air_temp_c)
        state.floor_trajectory_c.append(state.floor_temp_c)
        state.surface_trajectory_c.append(state.surface_temp_c)
    if record_slots:
        price = float(forecast_slot.p_kaal_eur_kwh)
        state.plan_slots.append(
            PlanSlot(
                ts_utc=int(forecast_slot.ts_utc),
                wp_active=wp_active,
                t_sup_c=thermal.reported_t_sup_c,
                buffer_harvest_active=thermal.harvest_active,
                dhw_reserved=dhw_reserved,
                p_kaal_eur_kwh=price,
                predicted_cop_cv=thermal.slot_cop,
                predicted_t_air_c=state.air_temp_c,
                predicted_t_floor_c=state.floor_temp_c,
                predicted_t_surface_c=state.surface_temp_c,
                predicted_t_buf_c=state.buffer_temp_c,
                q_fh_wk_w=thermal.floor_heat_w,
                e_th_wp_kwh=thermal.thermal_energy_kwh,
                e_el_total_kwh=thermal.reported_electric_kwh,
                slot_cost_ct=slot_cost_ct,
                eff_heat_ct_kwh=planner_objective.effective_heat_price_ct_kwh(
                    price, thermal.slot_cop
                ),
            )
        )


@dataclasses.dataclass(frozen=True, slots=True)
class RolloutEvaluator:
    """Immutable evaluator of candidate block schedules on a `CompiledPlanContext`."""

    ctx: CompiledPlanContext
    request: PlanRequest
    dhw: tuple[bool, ...]
    r_run: int
    init_wp_run: bool
    init_t_buf: float
    enable_v_term: bool
    check_sink: bool = True
    base_air: Sequence[float] | None = None
    base_surf: Sequence[float] | None = None
    passive_cost_prefixes: PassiveCostPrefixes | None = None

    def with_baseline(
        self,
        baseline_eval: CandidateEval,
        *,
        check_sink: bool,
        passive_cost_prefixes: PassiveCostPrefixes | None = None,
    ) -> RolloutEvaluator:
        """Returns a configured copy anchored on `baseline_eval`."""
        return dataclasses.replace(
            self,
            check_sink=check_sink,
            base_air=baseline_eval.trajectory.air,
            base_surf=baseline_eval.trajectory.surface,
            passive_cost_prefixes=passive_cost_prefixes,
        )

    def evaluate_passive_baseline(self) -> tuple[CandidateEval, PassiveCostPrefixes]:
        """Evaluates the passive (zero-WP) trajectory and its cost prefix sums."""
        ctx = self.ctx
        wk_sched = self.request.wk_schedule
        horizon_len = len(ctx.slots)
        cv_ct = self.request.comfort_value_ct_per_c2h
        max_surf_c = self.request.options.max_surface_temp_c
        passive = ctx.passive_traj

        cold_pref: list[float] = [0.0]
        warm_pref: list[float] = [0.0]
        emerg_pref: list[float] = [0.0]
        for idx in range(horizon_len):
            t_air = passive.air[idx]
            c_ct, w_ct = planner_objective.compute_comfort_costs_ct(
                t_air,
                wk_sched.t_set_c[idx],
                wk_sched.t_warm_anchor_c[idx],
                cv_ct,
                _DT_PLAN_H,
            )
            cold_pref.append(cold_pref[-1] + c_ct)
            warm_pref.append(warm_pref[-1] + w_ct)
            emerg_pref.append(
                emerg_pref[-1] + max(0.0, EMERGENCY_MIN_AIR_C - t_air) * _DT_PLAN_H
            )

        prefixes = PassiveCostPrefixes(
            tuple(cold_pref), tuple(warm_pref), tuple(emerg_pref)
        )
        pvc_viol = sum(max(0.0, s - max_surf_c) for s in passive.surface) * _DT_PLAN_H
        air_viol = (
            sum(
                max(0.0, a - c)
                for a, c in zip(passive.air, ctx.air_max_passive, strict=True)
            )
            * _DT_PLAN_H
        )
        lam = ctx.lambda_term if self.enable_v_term else 0.0
        v_term = (
            planner_objective.compute_terminal_value_ct(
                passive.floor[-1],
                wk_sched.t_comfort_day_c,
                ctx.stepper.params.c_floor_wh_k,
                lam,
            )
            if self.enable_v_term and horizon_len > 0
            else 0.0
        )
        objective = ObjectiveBreakdown(
            total_ct=cold_pref[-1] + warm_pref[-1] - v_term,
            energy_ct=0.0,
            cold_ct=cold_pref[-1],
            warm_ct=warm_pref[-1],
            switch_ct=0.0,
            terminal_value_ct=v_term,
            lambda_term_ct_kwh_th=lam,
            emergency_violation_deg_h=emerg_pref[-1],
        )
        candidate = CandidateEval(
            blocks=(),
            objective=objective,
            upper_guardrails_ok=True,
            sink_capacity_ok=True,
            pvc_violation_deg_h=pvc_viol,
            air_violation_deg_h=air_viol,
            trajectory=ThermalTrajectory(passive.air, passive.floor, passive.surface),
        )
        return candidate, prefixes

    def _jump_passive_prefix(
        self,
        block_start: int,
        initial_floor_c: float,
        initial_buffer_c: float,
    ) -> tuple[float, float, float, float, float]:
        passive = self.ctx.passive_traj
        t_buf = initial_buffer_c
        for idx in range(block_start):
            t_fl = initial_floor_c if idx == 0 else passive.floor[idx - 1]
            t_buf = t_fl + _BUFFER_IDLE_DECAY_ALPHA * (t_buf - t_fl)
        prev = block_start - 1
        return (
            passive.air[prev],
            passive.floor[prev],
            passive.disturbance[prev],
            t_buf,
            passive.surface[prev],
        )

    @staticmethod
    def _resolve_block_bounds(
        blocks: ScheduleBlocks,
        block_idx: int,
        horizon_len: int,
        remaining_min_run_slots: int,
    ) -> _BlockBounds:
        if block_idx < len(blocks):
            blk = blocks[block_idx]
            return _BlockBounds(
                blk.start_slot,
                blk.end_slot,
                blk.t_sup_c,
                is_mandatory=(
                    blk.start_slot == 0 and blk.end_slot <= remaining_min_run_slots
                ),
            )
        return _BlockBounds(horizon_len, horizon_len, 0, is_mandatory=False)

    def _is_block_sink_ok(self, state: _RolloutState, bounds: _BlockBounds) -> bool:
        if (
            not state.should_check_sink
            or state.block_active_slots <= 0
            or bounds.is_mandatory
        ):
            return True
        mean_tout = state.block_outdoor_temp_sum_c / state.block_active_slots
        min_sink_w = TCAP_MIN_SINK_FACTOR * self.ctx.tcap_min(mean_tout, bounds.t_sup_c)
        return (state.block_sink_sum_w / state.block_active_slots) >= min_sink_w

    def _init_rollout_state(
        self,
        block_start: int,
        *,
        allow_abort: bool,
        record_slots: bool,
        record_traj: bool,
        r_run_ov: int | None,
        check_sink_ov: bool | None,
        use_baseline: bool,
    ) -> _RolloutState:
        init = self.ctx.init_state
        t_air, t_fl, d_w = init.t_air_c, init.t_floor_c, init.d_est_w
        t_buf = self.init_t_buf
        t_surf = t_air + self.ctx.stepper.gamma_surface * (t_fl - t_air)
        cold_ct = warm_ct = emerg = 0.0
        start_idx = 0

        prefixes = self.passive_cost_prefixes
        # Exact skip to block_start: with WP initially off there is no harvest,
        # so slots 0..block_start-1 match the passive baseline (zero guardrail
        # breach vs baseline), and soft violations are skipped when allow_abort.
        if (
            allow_abort
            and use_baseline
            and not self.init_wp_run
            and not record_slots
            and not record_traj
            and block_start > 0
            and prefixes is not None
        ):
            t_air, t_fl, d_w, t_buf, t_surf = self._jump_passive_prefix(
                block_start, t_fl, t_buf
            )
            cold_ct = prefixes.cold_ct[block_start]
            warm_ct = prefixes.warm_ct[block_start]
            emerg = prefixes.emergency_deg_h[block_start]
            start_idx = block_start

        return _RolloutState(
            remaining_min_run_slots=self.r_run if r_run_ov is None else r_run_ov,
            should_check_sink=self.check_sink
            if check_sink_ov is None
            else check_sink_ov,
            baseline_air_c=self.base_air if use_baseline else None,
            baseline_surface_c=self.base_surf if use_baseline else None,
            air_temp_c=t_air,
            floor_temp_c=t_fl,
            disturbance_w=d_w,
            buffer_temp_c=t_buf,
            surface_temp_c=t_surf,
            start_slot_idx=start_idx,
            was_wp_active=self.init_wp_run,
            harvest_eligible=self.init_wp_run,
            total_cold_ct=cold_ct,
            total_warm_ct=warm_ct,
            emergency_violation_deg_h=emerg,
        )

    def _compute_slot_thermal(
        self,
        state: _RolloutState,
        slot_idx: int,
        block_t_sup_c: int,
        *,
        wp_active: bool,
        bg_to_wk_ratio: float,
    ) -> _SlotThermalStep:
        ctx = self.ctx
        if wp_active:
            t_sup = float(block_t_sup_c)
            q_wk, e_th_wh, next_buf = _compute_active_wp_slot_thermal(
                t_sup,
                state.floor_temp_c,
                state.buffer_temp_c,
                ctx.k_hx_wk_eff,
                bg_to_wk_ratio,
            )
            if state.should_check_sink:
                # At minimum compressor speed (19-20 Hz), Panasonic lets outlet
                # water float ~1.0 °C above Z1 target before tripping cut-off
                # (+2 °C for 3 min), so real sink uptake is evaluated at t_sup + 1.
                state.block_sink_sum_w += ctx.k_hx_bg_eff * max(
                    0.0, (t_sup + 1.0) - state.floor_temp_c
                )
                state.block_outdoor_temp_sum_c += float(ctx.slots[slot_idx].t_out_c)
            state.block_active_slots += 1
            e_th_kwh = e_th_wh * 0.001
            sup_idx = block_t_sup_c - ctx.t_sup_min
            cop = ctx.cop_live[slot_idx][sup_idx]
            switch_ct = 0.0 if state.was_wp_active else C_START_CT
            state.was_wp_active = True
            state.harvest_eligible = True
            state.harvest_slots_used = 0
            return _SlotThermalStep(
                floor_heat_w=q_wk,
                next_buffer_temp_c=next_buf,
                slot_cop=cop,
                thermal_energy_kwh=e_th_kwh,
                reported_electric_kwh=(e_th_kwh / cop) + _SLOT_AUX_ENERGY_KWH,
                slot_energy_ct=e_th_kwh * ctx.c_th_eff[slot_idx][sup_idx]
                + ctx.c_aux_eff[slot_idx],
                slot_switch_ct=switch_ct,
                reported_t_sup_c=block_t_sup_c,
            )

        if (
            state.harvest_eligible
            and state.harvest_slots_used < BUFFER_HARVEST_MAX_SLOTS
            and state.buffer_temp_c > state.floor_temp_c + BUFFER_HARVEST_MARGIN_C
        ):
            q_wk, next_buf = _compute_harvest_slot_thermal(
                state.floor_temp_c,
                state.buffer_temp_c,
                ctx.alpha_buf_harv,
                bg_to_wk_ratio,
            )
            state.was_wp_active = False
            state.harvest_slots_used += 1
            return _SlotThermalStep(
                floor_heat_w=q_wk,
                next_buffer_temp_c=next_buf,
                slot_cop=ctx.cop_live_28[slot_idx],
                reported_electric_kwh=_SLOT_AUX_ENERGY_KWH,
                slot_energy_ct=ctx.c_aux_eff[slot_idx],
                harvest_active=True,
            )

        next_buf = state.floor_temp_c + _BUFFER_IDLE_DECAY_ALPHA * (
            state.buffer_temp_c - state.floor_temp_c
        )
        state.was_wp_active = False
        state.harvest_eligible = False
        return _SlotThermalStep(0.0, next_buf, ctx.cop_live_28[slot_idx])

    def _finalize_candidate_eval(
        self,
        blocks: ScheduleBlocks,
        state: _RolloutState,
    ) -> CandidateEval:
        ctx = self.ctx
        lam = ctx.lambda_term if self.enable_v_term else 0.0
        v_term = (
            planner_objective.compute_terminal_value_ct(
                state.floor_temp_c,
                self.request.wk_schedule.t_comfort_day_c,
                ctx.stepper.params.c_floor_wh_k,
                lam,
            )
            if self.enable_v_term
            else 0.0
        )
        objective = ObjectiveBreakdown(
            total_ct=(
                state.total_energy_ct
                + state.total_cold_ct
                + state.total_warm_ct
                + state.total_switch_ct
                - v_term
            ),
            energy_ct=state.total_energy_ct,
            cold_ct=state.total_cold_ct,
            warm_ct=state.total_warm_ct,
            switch_ct=state.total_switch_ct,
            terminal_value_ct=v_term,
            lambda_term_ct_kwh_th=lam,
            emergency_violation_deg_h=state.emergency_violation_deg_h,
        )
        return CandidateEval(
            blocks=blocks,
            objective=objective,
            upper_guardrails_ok=state.upper_guardrails_ok,
            sink_capacity_ok=state.sink_capacity_ok,
            pvc_violation_deg_h=state.pvc_violation_deg_h,
            air_violation_deg_h=state.air_violation_deg_h,
            plan_slots=tuple(state.plan_slots),
            trajectory=ThermalTrajectory(
                tuple(state.air_trajectory_c),
                tuple(state.floor_trajectory_c),
                tuple(state.surface_trajectory_c),
            ),
        )

    def _run_rollout_loop(
        self,
        blocks: ScheduleBlocks,
        state: _RolloutState,
        bounds: _BlockBounds,
        *,
        allow_abort: bool,
        record_slots: bool,
        record_traj: bool,
    ) -> bool:
        """Advances `state` across the horizon; returns False iff aborted early."""
        ctx = self.ctx
        wk_sched = self.request.wk_schedule
        horizon_len = len(ctx.slots)
        bg_to_wk_ratio = ctx.k_hx_bg_eff / ctx.k_hx_wk_eff
        gamma = ctx.stepper.gamma_surface
        cv_ct = self.request.comfort_value_ct_per_c2h
        max_surf_c = self.request.options.max_surface_temp_c
        t_sets = wk_sched.t_set_c
        warm_anchors = wk_sched.t_warm_anchor_c
        passive_ceils = ctx.air_max_passive
        step_fn = ctx.stepper.step
        comfort_fn = planner_objective.compute_comfort_costs_ct

        block_idx = 0
        block_count = len(blocks)
        for slot_idx in range(state.start_slot_idx, horizon_len):
            if block_idx < block_count and slot_idx >= bounds.end_slot:
                if not self._is_block_sink_ok(state, bounds):
                    state.sink_capacity_ok = False
                    if allow_abort:
                        return False
                state.block_sink_sum_w = 0.0
                state.block_outdoor_temp_sum_c = 0.0
                state.block_active_slots = 0
                block_idx += 1
                bounds = self._resolve_block_bounds(
                    blocks, block_idx, horizon_len, state.remaining_min_run_slots
                )

            wp_active = bounds.start_slot <= slot_idx < bounds.end_slot
            surf_before_c = state.surface_temp_c
            thermal = self._compute_slot_thermal(
                state,
                slot_idx,
                bounds.t_sup_c,
                wp_active=wp_active,
                bg_to_wk_ratio=bg_to_wk_ratio,
            )

            next_air, next_fl, next_d = step_fn(
                slot_idx,
                state.air_temp_c,
                state.floor_temp_c,
                state.disturbance_w,
                thermal.floor_heat_w,
            )
            state.air_temp_c = next_air
            state.floor_temp_c = next_fl
            state.disturbance_w = next_d
            state.buffer_temp_c = thermal.next_buffer_temp_c
            state.surface_temp_c = next_air + gamma * (next_fl - next_air)

            warm_anchor_c = warm_anchors[slot_idx]
            passive_ceil_c = passive_ceils[slot_idx]
            cold_ct = warm_ct = 0.0
            if (
                next_air < t_sets[slot_idx]
                or next_air > warm_anchor_c + _WARM_FREE_MARGIN_C
            ):
                cold_ct, warm_ct = comfort_fn(
                    next_air, t_sets[slot_idx], warm_anchor_c, cv_ct, _DT_PLAN_H
                )
                state.total_cold_ct += cold_ct
                state.total_warm_ct += warm_ct
            state.total_energy_ct += thermal.slot_energy_ct
            state.total_switch_ct += thermal.slot_switch_ct

            # Abortable search drops infeasible candidates and ignores soft
            # deg-h for valid ones; full eval (allow_abort=False) needs them.
            if not allow_abort:
                pvc_v, air_v = _accumulate_soft_violations(
                    state.surface_temp_c,
                    surf_before_c,
                    max_surf_c,
                    next_air,
                    passive_ceil_c,
                    wp_active=wp_active,
                )
                state.pvc_violation_deg_h += pvc_v
                state.air_violation_deg_h += air_v

            if next_air < EMERGENCY_MIN_AIR_C:
                state.emergency_violation_deg_h += (
                    EMERGENCY_MIN_AIR_C - next_air
                ) * _DT_PLAN_H

            needs_check = (
                state.surface_temp_c > max_surf_c
                or (wp_active and surf_before_c > max_surf_c)
                or next_air > warm_anchor_c + _MAX_AIR_OVERSHOOT_C
                or next_air > _T_AIR_ABS_MAX_C
            )
            if needs_check and _is_slot_guardrail_violated(
                state,
                slot_idx,
                surf_before_c,
                warm_anchor_c,
                passive_ceil_c,
                max_surf_c,
                wp_active=wp_active,
            ):
                state.upper_guardrails_ok = False
                if allow_abort:
                    return False

            if record_traj or record_slots:
                _record_slot_telemetry(
                    state,
                    ctx.slots[slot_idx],
                    thermal,
                    thermal.slot_energy_ct + cold_ct + warm_ct + thermal.slot_switch_ct,
                    wp_active=wp_active,
                    dhw_reserved=self.dhw[slot_idx],
                    record_traj=record_traj,
                    record_slots=record_slots,
                )

        if not self._is_block_sink_ok(state, bounds):
            state.sink_capacity_ok = False
            if allow_abort:
                return False
        return True

    def evaluate(
        self,
        blocks: ScheduleBlocks,
        *,
        record_slots: bool = False,
        record_traj: bool = False,
        r_run_ov: int | None = None,
        check_sink_ov: bool | None = None,
        use_baseline: bool = True,
    ) -> CandidateEval:
        """Runs a complete non-abortable First-Law rollout for `blocks`."""
        bounds = self._resolve_block_bounds(
            blocks, 0, len(self.ctx.slots), self.r_run if r_run_ov is None else r_run_ov
        )
        state = self._init_rollout_state(
            bounds.start_slot,
            allow_abort=False,
            record_slots=record_slots,
            record_traj=record_traj,
            r_run_ov=r_run_ov,
            check_sink_ov=check_sink_ov,
            use_baseline=use_baseline,
        )
        self._run_rollout_loop(
            blocks,
            state,
            bounds,
            allow_abort=False,
            record_slots=record_slots,
            record_traj=record_traj,
        )
        return self._finalize_candidate_eval(blocks, state)

    def evaluate_if_feasible(self, blocks: ScheduleBlocks) -> CandidateEval | None:
        """Runs an abortable rollout; returns `None` on first guardrail/sink breach."""
        bounds = self._resolve_block_bounds(blocks, 0, len(self.ctx.slots), self.r_run)
        state = self._init_rollout_state(
            bounds.start_slot,
            allow_abort=True,
            record_slots=False,
            record_traj=False,
            r_run_ov=None,
            check_sink_ov=None,
            use_baseline=True,
        )
        if not self._run_rollout_loop(
            blocks,
            state,
            bounds,
            allow_abort=True,
            record_slots=False,
            record_traj=False,
        ):
            return None
        return self._finalize_candidate_eval(blocks, state)
