"""Pure-Python 2-stage 15-minute space-heating block evaluator (`BlockEvaluator`).

Pure-Python Layer 2a module (`"requirements": []`, zero `homeassistant.*`,
`numpy`, `scipy`, `zoh_kalman`, `hydraulics`, `priors`, `const`, `engine`, or
`planner_protocol` imports). Uses `contracts.ThermalTwinProtocol` exclusively.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import time
from collections.abc import Callable, Sequence

from custom_components.betonbatterij.domain import (
    contracts,
    layer2_contracts,
    planner_objective,
)

PLANNER_ID: str = "block_evaluator_v1"
C_BUF_WH_K: float = 232.44  # 200 L * 1.1622 Wh/(L*K)
Q_BUF_LOSS_W: float = 25.0
P_WP_MAX_TH_W: float = 9000.0
C_START_CT: float = 5.0
HYSTERESIS_CT: float = 1.5
EMERGENCY_MIN_AIR_C: float = layer2_contracts.EMERGENCY_MIN_AIR_C
TCAP_MIN_SINK_FACTOR: float = 0.85
BUFFER_HARVEST_MARGIN_C: float = 1.5
BUFFER_HARVEST_MAX_SLOTS: int = 2

_DT_PLAN_S: float = float(layer2_contracts.DT_PLAN_S)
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
_SINGLE_BLOCK_LENGTHS: tuple[int, ...] = (4, 8, 12, 16, 20)
_WINTER_SINGLE_BLOCK_LENGTHS: tuple[int, ...] = (24, 32, 44, 60)
_SINGLE_BLOCK_SUPPLY_TEMPS_C: tuple[int, ...] = (26, 28, 31, 34)
_LONG_BLOCK_SUPPLY_TEMPS_C: tuple[int, ...] = (28, 31, 34)
_TWO_BLOCK_LENGTH_PAIRS: tuple[tuple[int, int], ...] = (
    (4, 4),
    (4, 8),
    (8, 4),
    (8, 8),
    (8, 12),
    (12, 12),
)
_WINTER_TWO_BLOCK_LENGTH_PAIRS: tuple[tuple[int, int], ...] = (
    (16, 12),
    (16, 16),
    (20, 16),
    (24, 16),
    (24, 24),
)

ScheduleBlocks = tuple[layer2_contracts.HeatingBlock, ...]
_ThermalTrajectory = tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]


@dataclasses.dataclass(frozen=True, slots=True)
class CompiledPlanContext:
    """Reusable per-tick ZOH stepper, COP grid, and passive baseline context."""

    t0_utc: int
    param_epoch: int
    effective_mode: layer2_contracts.SystemMode
    fallback_basis: bool
    stepper: contracts.CompiledHorizonStepper
    init_state: contracts.ThermalState
    k_hx_wk_eff: float
    k_hx_bg_eff: float
    alpha_buf_harv: float
    t_sup_min: int
    t_sup_max: int
    slots: tuple[layer2_contracts.ForecastSlot, ...]
    cop_live: tuple[tuple[float, ...], ...]
    c_th_eff: tuple[tuple[float, ...], ...]
    c_aux_eff: tuple[float, ...]
    cop_live_28: tuple[float, ...]
    lambda_term: float
    air_max_passive: tuple[float, ...]
    passive_traj: tuple[
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
    ]
    prefix_s: tuple[float, ...]
    prefix_tout: tuple[float, ...]
    _tcap_raw: Callable[[float, float], float]
    _tcap_cache: dict[tuple[float, int], float]

    def tcap_min(self, t_out_mean: float, t_sup_int: int) -> float:
        """Returns memoized T-CAP minimum thermal power [W] at 19-20 Hz."""
        cache_key = (round(t_out_mean, 3), t_sup_int)
        cached_power_w = self._tcap_cache.get(cache_key)
        if cached_power_w is None:
            cached_power_w = float(self._tcap_raw(t_out_mean, float(t_sup_int)))
            self._tcap_cache[cache_key] = cached_power_w
        return cached_power_w


@dataclasses.dataclass(frozen=True, slots=True)
class _CandidateEval:
    blocks: ScheduleBlocks
    objective: layer2_contracts.ObjectiveBreakdown
    upper_guardrails_ok: bool
    sink_capacity_ok: bool
    pvc_violation_deg_h: float
    air_violation_deg_h: float
    plan_slots: tuple[layer2_contracts.PlanSlot, ...] = ()
    trajectory: _ThermalTrajectory = ((), (), ())  # (air, floor, surface)

    @property
    def valid(self) -> bool:
        return self.upper_guardrails_ok and self.sink_capacity_ok

    def rank_key(self) -> tuple[float, float, float, float]:
        if self.valid:
            pvc_rank = 0.0
            air_rank = 0.0
        else:
            pvc_rank = 1.0 + self.pvc_violation_deg_h
            air_rank = self.air_violation_deg_h
        return (
            pvc_rank,
            air_rank,
            self.objective.emergency_violation_deg_h,
            self.objective.total_ct,
        )


def compile_plan_context(
    twin: contracts.ThermalTwinProtocol,
    request: layer2_contracts.PlanRequest,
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
        "wk",
        request.exog_wk[:horizon_len],
        dt_s=_DT_PLAN_S,
    )
    params = stepper.params
    k_hx_by_group = twin.effective_k_hx_by_group_w_k()
    raw_k_hx_living_w_k = float(k_hx_by_group.get("wk", stepper.k_hx_eff_w_k))
    if raw_k_hx_living_w_k > 0.0:
        k_hx_living_w_k = raw_k_hx_living_w_k
    else:
        k_hx_living_w_k = max(1.0, float(stepper.k_hx_eff_w_k))
    k_hx_ground_floor_w_k = k_hx_living_w_k + max(
        0.0,
        float(k_hx_by_group.get("gang", 0.0)),
    )

    total_thermal_cap_wh_k = params.c_air_wh_k + params.c_floor_wh_k
    total_heat_loss_w_k = max(
        1.0,
        params.h_loss_w_k + params.h_up_w_k + params.h_down_w_k,
    )
    tau_passive_h = max(6.0, total_thermal_cap_wh_k / total_heat_loss_w_k)
    passive_ceiling_decay = math.exp(-_DT_PLAN_H / tau_passive_h)

    t_sup_min_c = int(request.options.t_sup_min_c)
    t_sup_max_c = max(t_sup_min_c, int(request.options.t_sup_max_c))
    supply_temp_grid_c = tuple(
        float(temp_c) for temp_c in range(t_sup_min_c, t_sup_max_c + 1)
    )
    grid_includes_ref_28c = t_sup_min_c <= 28 <= t_sup_max_c
    if grid_includes_ref_28c:
        cop_query_temps_c = supply_temp_grid_c
    else:
        cop_query_temps_c = (
            *supply_temp_grid_c,
            planner_objective.LAMBDA_TERM_REF_T_SUP_C,
        )

    effective_heat_price_fn = planner_objective.effective_heat_price_ct_kwh
    effective_mode = request.mode.effective_mode
    is_fallback_basis = bool(request.mode.fallback_basis)
    vacation_preheat_slots = request.wk_schedule.vacation_preheat_slots
    warm_anchor_temps_c = request.wk_schedule.t_warm_anchor_c

    effective_prices_eur_kwh: list[float] = []
    live_cop_grid: list[tuple[float, ...]] = []
    effective_thermal_cost_grid: list[tuple[float, ...]] = []
    aux_cost_by_slot: list[float] = []
    cop_live_28c_by_slot: list[float] = []
    cop_eff_28c_by_slot: list[float] = []
    passive_air_ceilings_c: list[float] = []
    heat_price_prefix: list[float] = [0.0]
    outdoor_temp_prefix: list[float] = [0.0]

    basis_ref_price_eur_kwh = planner_objective.BASIS_REF_PRICE_EUR_KWH
    basis_cop_ref = planner_objective.COP_REF_CV
    flat_thermal_cost_ct = effective_heat_price_fn(
        basis_ref_price_eur_kwh,
        basis_cop_ref,
    )
    flat_slot_thermal_costs_ct = (flat_thermal_cost_ct,) * len(supply_temp_grid_c)
    flat_aux_cost_ct = planner_objective.compute_energy_cost_ct(
        basis_ref_price_eur_kwh,
        0.0,
        1.0,
        _DT_PLAN_H,
        _P_AUX_EC_PUMP_W,
    )

    for slot_idx, slot in enumerate(forecast_slots):
        is_vacation_slot = (
            effective_mode is layer2_contracts.SystemMode.AFWEZIG
            and not is_fallback_basis
            and slot_idx < len(vacation_preheat_slots)
            and bool(vacation_preheat_slots[slot_idx])
        )
        use_flat_basis_price = (
            effective_mode is layer2_contracts.SystemMode.BASIS
            or is_fallback_basis
            or (
                effective_mode is layer2_contracts.SystemMode.AFWEZIG
                and not is_vacation_slot
            )
        )
        outdoor_temp_c = float(slot.t_out_c)
        raw_cop_values = twin.predict_cop_cv_grid(
            outdoor_temp_c,
            float(slot.rh_out_pct),
            cop_query_temps_c,
        )
        if grid_includes_ref_28c:
            grid_cop_values = raw_cop_values
        else:
            grid_cop_values = raw_cop_values[:-1]

        slot_live_cops = tuple(max(1.0, cop_val) for cop_val in grid_cop_values)
        if grid_includes_ref_28c:
            cop_live_28c = slot_live_cops[28 - t_sup_min_c]
        else:
            cop_live_28c = max(1.0, raw_cop_values[-1])

        if use_flat_basis_price:
            effective_price_eur_kwh = basis_ref_price_eur_kwh
            cop_eff_28c = basis_cop_ref
            slot_aux_cost_ct = flat_aux_cost_ct
            slot_thermal_costs_ct = flat_slot_thermal_costs_ct
        else:
            effective_price_eur_kwh = float(slot.p_kaal_eur_kwh)
            cop_eff_28c = cop_live_28c
            slot_aux_cost_ct = planner_objective.compute_energy_cost_ct(
                effective_price_eur_kwh,
                0.0,
                1.0,
                _DT_PLAN_H,
                _P_AUX_EC_PUMP_W,
            )
            slot_thermal_costs_ct = tuple(
                effective_heat_price_fn(effective_price_eur_kwh, cop_val)
                for cop_val in slot_live_cops
            )

        air_ceiling_val_c = planner_objective.air_ceiling_c(
            warm_anchor_temps_c[slot_idx]
        )
        if (
            not passive_air_ceilings_c
            or air_ceiling_val_c >= passive_air_ceilings_c[-1]
        ):
            passive_air_ceilings_c.append(air_ceiling_val_c)
        else:
            decayed_ceiling_c = air_ceiling_val_c + passive_ceiling_decay * (
                passive_air_ceilings_c[-1] - air_ceiling_val_c
            )
            passive_air_ceilings_c.append(decayed_ceiling_c)

        effective_prices_eur_kwh.append(effective_price_eur_kwh)
        live_cop_grid.append(slot_live_cops)
        effective_thermal_cost_grid.append(slot_thermal_costs_ct)
        aux_cost_by_slot.append(slot_aux_cost_ct)
        cop_live_28c_by_slot.append(cop_live_28c)
        cop_eff_28c_by_slot.append(cop_eff_28c)
        heat_price_prefix.append(
            heat_price_prefix[-1]
            + effective_heat_price_fn(effective_price_eur_kwh, cop_eff_28c)
        )
        outdoor_temp_prefix.append(outdoor_temp_prefix[-1] + outdoor_temp_c)

    passive_air_c, passive_floor_c, passive_disturbance_w = stepper.rollout_passive(
        initial_state
    )
    gamma_surface = stepper.gamma_surface
    passive_surface_c = tuple(
        air_c + gamma_surface * (floor_c - air_c)
        for air_c, floor_c in zip(passive_air_c, passive_floor_c, strict=True)
    )
    lambda_term = planner_objective.compute_lambda_term_ct_kwh_th(
        effective_prices_eur_kwh,
        cop_eff_28c_by_slot,
    )

    return CompiledPlanContext(
        t0_utc=int(request.horizon.t0_utc),
        param_epoch=twin.param_epoch,
        effective_mode=effective_mode,
        fallback_basis=is_fallback_basis,
        stepper=stepper,
        init_state=initial_state,
        k_hx_wk_eff=k_hx_living_w_k,
        k_hx_bg_eff=k_hx_ground_floor_w_k,
        alpha_buf_harv=math.exp(-_DT_PLAN_H * k_hx_ground_floor_w_k / C_BUF_WH_K),
        t_sup_min=t_sup_min_c,
        t_sup_max=t_sup_max_c,
        slots=forecast_slots,
        cop_live=tuple(live_cop_grid),
        c_th_eff=tuple(effective_thermal_cost_grid),
        c_aux_eff=tuple(aux_cost_by_slot),
        cop_live_28=tuple(cop_live_28c_by_slot),
        lambda_term=lambda_term,
        air_max_passive=tuple(passive_air_ceilings_c),
        passive_traj=(
            passive_air_c,
            passive_floor_c,
            passive_disturbance_w,
            passive_surface_c,
        ),
        prefix_s=tuple(heat_price_prefix),
        prefix_tout=tuple(outdoor_temp_prefix),
        _tcap_raw=twin.tcap_min_thermal_power_w,
        _tcap_cache={},
    )


@dataclasses.dataclass(slots=True)
class RolloutEvaluator:
    """Evaluates candidate block schedules on a `CompiledPlanContext`."""

    ctx: CompiledPlanContext
    request: layer2_contracts.PlanRequest
    dhw: tuple[bool, ...]
    r_run: int
    init_wp_run: bool
    init_t_buf: float
    enable_v_term: bool
    check_sink: bool = True
    base_air: Sequence[float] | None = None
    base_surf: Sequence[float] | None = None
    _passive_cost_prefixes: _ThermalTrajectory | None = None

    def _evaluate_passive_baseline(self) -> _CandidateEval:
        context = self.ctx
        wk_schedule = self.request.wk_schedule
        horizon_len = len(context.slots)
        comfort_value_ct_per_c2h = self.request.comfort_value_ct_per_c2h
        max_surface_temp_c = self.request.options.max_surface_temp_c
        passive_air_c, passive_floor_c, _, passive_surface_c = context.passive_traj
        setpoint_temps_c = wk_schedule.t_set_c
        warm_anchor_temps_c = wk_schedule.t_warm_anchor_c
        passive_air_ceilings_c = context.air_max_passive

        cold_cost_prefix_ct: list[float] = [0.0]
        warm_cost_prefix_ct: list[float] = [0.0]
        emergency_prefix_deg_h: list[float] = [0.0]
        for slot_idx in range(horizon_len):
            air_temp_c = passive_air_c[slot_idx]
            slot_cold_ct, slot_warm_ct = planner_objective.compute_comfort_costs_ct(
                air_temp_c,
                setpoint_temps_c[slot_idx],
                warm_anchor_temps_c[slot_idx],
                comfort_value_ct_per_c2h,
                _DT_PLAN_H,
            )
            cold_cost_prefix_ct.append(cold_cost_prefix_ct[-1] + slot_cold_ct)
            warm_cost_prefix_ct.append(warm_cost_prefix_ct[-1] + slot_warm_ct)
            if air_temp_c < EMERGENCY_MIN_AIR_C:
                emergency_step_deg_h = (EMERGENCY_MIN_AIR_C - air_temp_c) * _DT_PLAN_H
            else:
                emergency_step_deg_h = 0.0
            emergency_prefix_deg_h.append(
                emergency_prefix_deg_h[-1] + emergency_step_deg_h
            )

        self._passive_cost_prefixes = (
            tuple(cold_cost_prefix_ct),
            tuple(warm_cost_prefix_ct),
            tuple(emergency_prefix_deg_h),
        )
        pvc_violation_deg_h = (
            sum(
                surface_c - max_surface_temp_c
                for surface_c in passive_surface_c
                if surface_c > max_surface_temp_c
            )
            * _DT_PLAN_H
        )
        air_violation_deg_h = (
            sum(
                air_c - ceiling_c
                for air_c, ceiling_c in zip(
                    passive_air_c, passive_air_ceilings_c, strict=True
                )
                if air_c > ceiling_c
            )
            * _DT_PLAN_H
        )
        lambda_term_ct_kwh = context.lambda_term if self.enable_v_term else 0.0
        if self.enable_v_term and horizon_len > 0:
            terminal_value_ct = planner_objective.compute_terminal_value_ct(
                passive_floor_c[-1],
                wk_schedule.t_comfort_day_c,
                context.stepper.params.c_floor_wh_k,
                lambda_term_ct_kwh,
            )
        else:
            terminal_value_ct = 0.0

        objective = layer2_contracts.ObjectiveBreakdown(
            total_ct=(
                cold_cost_prefix_ct[-1] + warm_cost_prefix_ct[-1] - terminal_value_ct
            ),
            energy_ct=0.0,
            cold_ct=cold_cost_prefix_ct[-1],
            warm_ct=warm_cost_prefix_ct[-1],
            switch_ct=0.0,
            terminal_value_ct=terminal_value_ct,
            lambda_term_ct_kwh_th=lambda_term_ct_kwh,
            emergency_violation_deg_h=emergency_prefix_deg_h[-1],
        )
        return _CandidateEval(
            blocks=(),
            objective=objective,
            upper_guardrails_ok=True,
            sink_capacity_ok=True,
            pvc_violation_deg_h=pvc_violation_deg_h,
            air_violation_deg_h=air_violation_deg_h,
            plan_slots=(),
            trajectory=(passive_air_c, passive_floor_c, passive_surface_c),
        )

    def _jump_passive_prefix(
        self,
        block_start: int,
        initial_floor_c: float,
        initial_buffer_c: float,
    ) -> tuple[float, float, float, float, float]:
        (
            passive_air_c,
            passive_floor_c,
            passive_disturbance_w,
            passive_surface_c,
        ) = self.ctx.passive_traj
        buffer_temp_c = initial_buffer_c
        for step_idx in range(block_start):
            if step_idx == 0:
                step_floor_c = initial_floor_c
            else:
                step_floor_c = passive_floor_c[step_idx - 1]
            buffer_temp_c = step_floor_c + _BUFFER_IDLE_DECAY_ALPHA * (
                buffer_temp_c - step_floor_c
            )
        return (
            passive_air_c[block_start - 1],
            passive_floor_c[block_start - 1],
            passive_disturbance_w[block_start - 1],
            buffer_temp_c,
            passive_surface_c[block_start - 1],
        )

    def _resolve_block_bounds(
        self,
        blocks: ScheduleBlocks,
        block_idx: int,
        horizon_len: int,
        remaining_min_run_slots: int,
    ) -> tuple[int, int, int, bool]:
        if block_idx < len(blocks):
            block = blocks[block_idx]
            is_mandatory = (
                block.start_slot == 0 and block.end_slot <= remaining_min_run_slots
            )
            return block.start_slot, block.end_slot, block.t_sup_c, is_mandatory
        return horizon_len, horizon_len, 0, False

    def _is_block_sink_ok(
        self,
        *,
        should_check_sink: bool,
        block_active_slots: int,
        block_is_mandatory: bool,
        block_sink_sum_w: float,
        block_outdoor_temp_sum_c: float,
        block_t_sup_c: int,
    ) -> bool:
        if not should_check_sink or block_active_slots <= 0 or block_is_mandatory:
            return True
        mean_outdoor_c = block_outdoor_temp_sum_c / block_active_slots
        min_sink_w = TCAP_MIN_SINK_FACTOR * self.ctx.tcap_min(
            mean_outdoor_c,
            block_t_sup_c,
        )
        return (block_sink_sum_w / block_active_slots) >= min_sink_w

    def _setup_rollout_start(
        self,
        block_start: int,
        *,
        allow_abort: bool,
        record_slots: bool,
        record_traj: bool,
        r_run_ov: int | None,
        check_sink_ov: bool | None,
        use_baseline: bool,
    ) -> tuple[
        int,
        bool,
        Sequence[float] | None,
        Sequence[float] | None,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        int,
    ]:
        context = self.ctx
        gamma_surface = context.stepper.gamma_surface
        remaining_min_run_slots = self.r_run if r_run_ov is None else r_run_ov
        should_check_sink = self.check_sink if check_sink_ov is None else check_sink_ov
        baseline_air_c = self.base_air if use_baseline else None
        baseline_surface_c = self.base_surf if use_baseline else None

        air_temp_c = context.init_state.t_air_c
        floor_temp_c = context.init_state.t_floor_c
        disturbance_w = context.init_state.d_est_w
        buffer_temp_c = self.init_t_buf
        surface_temp_c = air_temp_c + gamma_surface * (floor_temp_c - air_temp_c)
        total_cold_ct = 0.0
        total_warm_ct = 0.0
        emergency_violation_deg_h = 0.0
        start_slot_idx = 0

        passive_cost_prefixes = self._passive_cost_prefixes
        if (
            allow_abort
            and use_baseline
            and not self.init_wp_run
            and not record_slots
            and not record_traj
            and block_start > 0
            and passive_cost_prefixes is not None
        ):
            (
                air_temp_c,
                floor_temp_c,
                disturbance_w,
                buffer_temp_c,
                surface_temp_c,
            ) = self._jump_passive_prefix(
                block_start,
                floor_temp_c,
                buffer_temp_c,
            )
            total_cold_ct = passive_cost_prefixes[0][block_start]
            total_warm_ct = passive_cost_prefixes[1][block_start]
            emergency_violation_deg_h = passive_cost_prefixes[2][block_start]
            start_slot_idx = block_start

        return (
            remaining_min_run_slots,
            should_check_sink,
            baseline_air_c,
            baseline_surface_c,
            air_temp_c,
            floor_temp_c,
            disturbance_w,
            buffer_temp_c,
            surface_temp_c,
            total_cold_ct,
            total_warm_ct,
            emergency_violation_deg_h,
            start_slot_idx,
        )

    def _finalize_candidate_eval(
        self,
        blocks: ScheduleBlocks,
        *,
        floor_temp_c: float,
        total_energy_ct: float,
        total_cold_ct: float,
        total_warm_ct: float,
        total_switch_ct: float,
        emergency_violation_deg_h: float,
        upper_guardrails_ok: bool,
        sink_capacity_ok: bool,
        pvc_violation_deg_h: float,
        air_violation_deg_h: float,
        plan_slots: list[layer2_contracts.PlanSlot],
        air_trajectory_c: list[float],
        floor_trajectory_c: list[float],
        surface_trajectory_c: list[float],
    ) -> _CandidateEval:
        context = self.ctx
        if self.enable_v_term:
            lambda_term_ct_kwh = context.lambda_term
            terminal_value_ct = planner_objective.compute_terminal_value_ct(
                floor_temp_c,
                self.request.wk_schedule.t_comfort_day_c,
                context.stepper.params.c_floor_wh_k,
                lambda_term_ct_kwh,
            )
        else:
            lambda_term_ct_kwh = 0.0
            terminal_value_ct = 0.0

        objective = layer2_contracts.ObjectiveBreakdown(
            total_ct=(
                total_energy_ct
                + total_cold_ct
                + total_warm_ct
                + total_switch_ct
                - terminal_value_ct
            ),
            energy_ct=total_energy_ct,
            cold_ct=total_cold_ct,
            warm_ct=total_warm_ct,
            switch_ct=total_switch_ct,
            terminal_value_ct=terminal_value_ct,
            lambda_term_ct_kwh_th=lambda_term_ct_kwh,
            emergency_violation_deg_h=emergency_violation_deg_h,
        )
        return _CandidateEval(
            blocks=blocks,
            objective=objective,
            upper_guardrails_ok=upper_guardrails_ok,
            sink_capacity_ok=sink_capacity_ok,
            pvc_violation_deg_h=pvc_violation_deg_h,
            air_violation_deg_h=air_violation_deg_h,
            plan_slots=tuple(plan_slots),
            trajectory=(
                tuple(air_trajectory_c),
                tuple(floor_trajectory_c),
                tuple(surface_trajectory_c),
            ),
        )

    def evaluate(
        self,
        blocks: ScheduleBlocks,
        *,
        allow_abort: bool = False,
        record_slots: bool = False,
        record_traj: bool = False,
        r_run_ov: int | None = None,
        check_sink_ov: bool | None = None,
        use_baseline: bool = True,
    ) -> _CandidateEval | None:
        """Runs First-Law buffer, harvest, and ZOH rollout for `blocks`."""
        if (
            not blocks
            and not self.init_wp_run
            and not record_slots
            and not use_baseline
        ):
            return self._evaluate_passive_baseline()

        context = self.ctx
        wk_schedule = self.request.wk_schedule
        horizon_len = len(context.slots)
        k_hx_living_w_k = context.k_hx_wk_eff
        k_hx_ground_floor_w_k = context.k_hx_bg_eff
        ground_floor_to_living_ratio = k_hx_ground_floor_w_k / k_hx_living_w_k
        buffer_harvest_alpha = context.alpha_buf_harv
        t_sup_min_c = context.t_sup_min
        gamma_surface = context.stepper.gamma_surface
        comfort_value_ct_per_c2h = self.request.comfort_value_ct_per_c2h
        max_surface_temp_c = self.request.options.max_surface_temp_c
        setpoint_temps_c = wk_schedule.t_set_c
        warm_anchor_temps_c = wk_schedule.t_warm_anchor_c
        passive_air_ceilings_c = context.air_max_passive
        thermal_cost_grid = context.c_th_eff
        aux_cost_by_slot = context.c_aux_eff
        live_cop_grid = context.cop_live
        cop_live_28c_by_slot = context.cop_live_28
        step_thermal_model = context.stepper.step
        compute_comfort_costs = planner_objective.compute_comfort_costs_ct

        block_idx = 0
        block_count = len(blocks)
        initial_min_run_slots = self.r_run if r_run_ov is None else r_run_ov
        block_start, block_end, block_t_sup_c, block_is_mandatory = (
            self._resolve_block_bounds(blocks, 0, horizon_len, initial_min_run_slots)
        )
        (
            remaining_min_run_slots,
            should_check_sink,
            baseline_air_c,
            baseline_surface_c,
            air_temp_c,
            floor_temp_c,
            disturbance_w,
            buffer_temp_c,
            surface_temp_c,
            total_cold_ct,
            total_warm_ct,
            emergency_violation_deg_h,
            start_slot_idx,
        ) = self._setup_rollout_start(
            block_start,
            allow_abort=allow_abort,
            record_slots=record_slots,
            record_traj=record_traj,
            r_run_ov=r_run_ov,
            check_sink_ov=check_sink_ov,
            use_baseline=use_baseline,
        )

        was_wp_active = self.init_wp_run
        harvest_eligible = self.init_wp_run
        harvest_slots_used = 0
        total_energy_ct = 0.0
        total_switch_ct = 0.0
        pvc_violation_deg_h = 0.0
        air_violation_deg_h = 0.0
        upper_guardrails_ok = True
        sink_capacity_ok = True

        block_sink_sum_w = 0.0
        block_outdoor_temp_sum_c = 0.0
        block_active_slots = 0
        air_trajectory_c: list[float] = []
        floor_trajectory_c: list[float] = []
        surface_trajectory_c: list[float] = []
        plan_slots: list[layer2_contracts.PlanSlot] = []

        for slot_idx in range(start_slot_idx, horizon_len):
            if block_idx < block_count and slot_idx >= block_end:
                if not self._is_block_sink_ok(
                    should_check_sink=should_check_sink,
                    block_active_slots=block_active_slots,
                    block_is_mandatory=block_is_mandatory,
                    block_sink_sum_w=block_sink_sum_w,
                    block_outdoor_temp_sum_c=block_outdoor_temp_sum_c,
                    block_t_sup_c=block_t_sup_c,
                ):
                    sink_capacity_ok = False
                    if allow_abort:
                        return None
                block_sink_sum_w = 0.0
                block_outdoor_temp_sum_c = 0.0
                block_active_slots = 0
                block_idx += 1
                block_start, block_end, block_t_sup_c, block_is_mandatory = (
                    self._resolve_block_bounds(
                        blocks, block_idx, horizon_len, remaining_min_run_slots
                    )
                )

            wp_active = block_start <= slot_idx < block_end
            surface_temp_before_c = surface_temp_c
            if wp_active:
                supply_temp_c = float(block_t_sup_c)
                floor_heat_w, thermal_energy_wh, next_buffer_temp_c = (
                    _compute_active_wp_slot_thermal(
                        supply_temp_c,
                        floor_temp_c,
                        buffer_temp_c,
                        k_hx_living_w_k,
                        ground_floor_to_living_ratio,
                    )
                )
                if should_check_sink:
                    block_sink_sum_w += k_hx_ground_floor_w_k * max(
                        0.0, (supply_temp_c + 1.0) - floor_temp_c
                    )
                    block_outdoor_temp_sum_c += float(context.slots[slot_idx].t_out_c)
                block_active_slots += 1
                thermal_energy_kwh = thermal_energy_wh * 0.001
                supply_temp_idx = block_t_sup_c - t_sup_min_c
                slot_energy_ct = (
                    thermal_energy_kwh * thermal_cost_grid[slot_idx][supply_temp_idx]
                    + aux_cost_by_slot[slot_idx]
                )
                slot_switch_ct = 0.0 if was_wp_active else C_START_CT
                was_wp_active = True
                harvest_eligible = True
                harvest_slots_used = 0
                harvest_active = False
                reported_t_sup_c: int | None = block_t_sup_c
                slot_cop = live_cop_grid[slot_idx][supply_temp_idx]
                reported_electric_kwh = (
                    thermal_energy_kwh / slot_cop
                ) + _SLOT_AUX_ENERGY_KWH
            elif (
                harvest_eligible
                and harvest_slots_used < BUFFER_HARVEST_MAX_SLOTS
                and buffer_temp_c > floor_temp_c + BUFFER_HARVEST_MARGIN_C
            ):
                floor_heat_w, next_buffer_temp_c = _compute_harvest_slot_thermal(
                    floor_temp_c,
                    buffer_temp_c,
                    buffer_harvest_alpha,
                    ground_floor_to_living_ratio,
                )
                thermal_energy_kwh = 0.0
                reported_electric_kwh = _SLOT_AUX_ENERGY_KWH
                slot_switch_ct = 0.0
                slot_energy_ct = aux_cost_by_slot[slot_idx]
                was_wp_active = False
                harvest_active = True
                reported_t_sup_c = None
                slot_cop = cop_live_28c_by_slot[slot_idx]
                harvest_slots_used += 1
            else:
                floor_heat_w = 0.0
                thermal_energy_kwh = 0.0
                reported_electric_kwh = 0.0
                slot_energy_ct = 0.0
                slot_switch_ct = 0.0
                next_buffer_temp_c = floor_temp_c + _BUFFER_IDLE_DECAY_ALPHA * (
                    buffer_temp_c - floor_temp_c
                )
                was_wp_active = False
                harvest_eligible = False
                harvest_active = False
                reported_t_sup_c = None
                slot_cop = cop_live_28c_by_slot[slot_idx]

            next_air_temp_c, next_floor_temp_c, next_disturbance_w = step_thermal_model(
                slot_idx,
                air_temp_c,
                floor_temp_c,
                disturbance_w,
                floor_heat_w,
            )
            next_surface_temp_c = next_air_temp_c + gamma_surface * (
                next_floor_temp_c - next_air_temp_c
            )
            slot_warm_anchor_c = warm_anchor_temps_c[slot_idx]
            slot_passive_ceiling_c = passive_air_ceilings_c[slot_idx]

            slot_cold_ct = 0.0
            slot_warm_ct = 0.0
            if (
                next_air_temp_c < setpoint_temps_c[slot_idx]
                or next_air_temp_c > slot_warm_anchor_c + _WARM_FREE_MARGIN_C
            ):
                slot_cold_ct, slot_warm_ct = compute_comfort_costs(
                    next_air_temp_c,
                    setpoint_temps_c[slot_idx],
                    slot_warm_anchor_c,
                    comfort_value_ct_per_c2h,
                    _DT_PLAN_H,
                )
                total_cold_ct += slot_cold_ct
                total_warm_ct += slot_warm_ct
            total_energy_ct += slot_energy_ct
            total_switch_ct += slot_switch_ct

            if not allow_abort:
                slot_pvc_viol_deg_h, slot_air_viol_deg_h = _accumulate_soft_violations(
                    next_surface_temp_c,
                    surface_temp_before_c,
                    max_surface_temp_c,
                    next_air_temp_c,
                    slot_passive_ceiling_c,
                    wp_active=wp_active,
                )
                pvc_violation_deg_h += slot_pvc_viol_deg_h
                air_violation_deg_h += slot_air_viol_deg_h

            if next_air_temp_c < EMERGENCY_MIN_AIR_C:
                emergency_violation_deg_h += (
                    EMERGENCY_MIN_AIR_C - next_air_temp_c
                ) * _DT_PLAN_H

            needs_guardrail_check = (
                next_surface_temp_c > max_surface_temp_c
                or (wp_active and surface_temp_before_c > max_surface_temp_c)
                or next_air_temp_c > slot_warm_anchor_c + _MAX_AIR_OVERSHOOT_C
                or next_air_temp_c > _T_AIR_ABS_MAX_C
            )
            if needs_guardrail_check and _is_slot_guardrail_violated(
                next_air_temp_c,
                next_surface_temp_c,
                surface_temp_before_c,
                slot_warm_anchor_c,
                slot_idx=slot_idx,
                remaining_min_run_slots=remaining_min_run_slots,
                max_surface_temp_c=max_surface_temp_c,
                baseline_air_c=baseline_air_c,
                baseline_surface_c=baseline_surface_c,
                slot_passive_ceiling_c=slot_passive_ceiling_c,
                wp_active=wp_active,
            ):
                upper_guardrails_ok = False
                if allow_abort:
                    return None

            if record_traj or record_slots:
                _record_slot_telemetry(
                    air_trajectory_c=air_trajectory_c,
                    floor_trajectory_c=floor_trajectory_c,
                    surface_trajectory_c=surface_trajectory_c,
                    plan_slots=plan_slots,
                    record_traj=record_traj,
                    record_slots=record_slots,
                    forecast_slot=context.slots[slot_idx],
                    wp_active=wp_active,
                    reported_t_sup_c=reported_t_sup_c,
                    harvest_active=harvest_active,
                    dhw_reserved=self.dhw[slot_idx],
                    slot_cop=slot_cop,
                    next_air_temp_c=next_air_temp_c,
                    next_floor_temp_c=next_floor_temp_c,
                    next_surface_temp_c=next_surface_temp_c,
                    next_buffer_temp_c=next_buffer_temp_c,
                    floor_heat_w=floor_heat_w,
                    thermal_energy_kwh=thermal_energy_kwh,
                    reported_electric_kwh=reported_electric_kwh,
                    slot_cost_ct=(
                        slot_energy_ct + slot_cold_ct + slot_warm_ct + slot_switch_ct
                    ),
                )

            air_temp_c = next_air_temp_c
            floor_temp_c = next_floor_temp_c
            disturbance_w = next_disturbance_w
            buffer_temp_c = next_buffer_temp_c
            surface_temp_c = next_surface_temp_c

        if not self._is_block_sink_ok(
            should_check_sink=should_check_sink,
            block_active_slots=block_active_slots,
            block_is_mandatory=block_is_mandatory,
            block_sink_sum_w=block_sink_sum_w,
            block_outdoor_temp_sum_c=block_outdoor_temp_sum_c,
            block_t_sup_c=block_t_sup_c,
        ):
            sink_capacity_ok = False
            if allow_abort:
                return None

        return self._finalize_candidate_eval(
            blocks,
            floor_temp_c=floor_temp_c,
            total_energy_ct=total_energy_ct,
            total_cold_ct=total_cold_ct,
            total_warm_ct=total_warm_ct,
            total_switch_ct=total_switch_ct,
            emergency_violation_deg_h=emergency_violation_deg_h,
            upper_guardrails_ok=upper_guardrails_ok,
            sink_capacity_ok=sink_capacity_ok,
            pvc_violation_deg_h=pvc_violation_deg_h,
            air_violation_deg_h=air_violation_deg_h,
            plan_slots=plan_slots,
            air_trajectory_c=air_trajectory_c,
            floor_trajectory_c=floor_trajectory_c,
            surface_trajectory_c=surface_trajectory_c,
        )


def _compute_active_wp_slot_thermal(
    supply_temp_c: float,
    floor_temp_c: float,
    buffer_temp_c: float,
    k_hx_living_w_k: float,
    ground_floor_to_living_ratio: float,
) -> tuple[float, float, float]:
    """Enforces First-Law 9 kW / 2250 Wh thermal cap for one active WP slot."""
    nominal_living_power_w = (
        k_hx_living_w_k * (supply_temp_c - floor_temp_c)
        if supply_temp_c > floor_temp_c
        else 0.0
    )
    ground_floor_energy_wh = (
        ground_floor_to_living_ratio * nominal_living_power_w * _DT_PLAN_H
    )
    buffer_charge_energy_wh = C_BUF_WH_K * (supply_temp_c - buffer_temp_c)
    total_unclamped_wh = max(
        0.0,
        ground_floor_energy_wh + buffer_charge_energy_wh + _SLOT_BUFFER_LOSS_WH,
    )
    if total_unclamped_wh <= _SLOT_MAX_THERMAL_WH:
        return nominal_living_power_w, total_unclamped_wh, supply_temp_c
    if ground_floor_energy_wh > _SLOT_AVAILABLE_THERMAL_WH:
        floor_heat_w = nominal_living_power_w * (
            _SLOT_AVAILABLE_THERMAL_WH / ground_floor_energy_wh
        )
        return floor_heat_w, _SLOT_MAX_THERMAL_WH, buffer_temp_c
    remaining_buffer_wh = _SLOT_AVAILABLE_THERMAL_WH - ground_floor_energy_wh
    next_buffer_temp_c = buffer_temp_c + remaining_buffer_wh / C_BUF_WH_K
    return nominal_living_power_w, _SLOT_MAX_THERMAL_WH, next_buffer_temp_c


def _compute_harvest_slot_thermal(
    floor_temp_c: float,
    buffer_temp_c: float,
    buffer_harvest_alpha: float,
    ground_floor_to_living_ratio: float,
) -> tuple[float, float]:
    """Computes floor power [W] and post-slot buffer temperature during harvest."""
    harvest_stop_temp_c = floor_temp_c + BUFFER_HARVEST_MARGIN_C
    harvest_decay_temp_c = floor_temp_c + buffer_harvest_alpha * (
        buffer_temp_c - floor_temp_c
    )
    next_buffer_temp_c = (
        harvest_stop_temp_c
        if harvest_stop_temp_c >= harvest_decay_temp_c
        else harvest_decay_temp_c
    )
    floor_heat_w = (
        C_BUF_WH_K
        * (buffer_temp_c - next_buffer_temp_c)
        / (ground_floor_to_living_ratio * _DT_PLAN_H)
        if buffer_temp_c > next_buffer_temp_c
        else 0.0
    )
    return floor_heat_w, next_buffer_temp_c


def _accumulate_soft_violations(
    next_surface_temp_c: float,
    surface_temp_before_c: float,
    max_surface_temp_c: float,
    next_air_temp_c: float,
    slot_passive_ceiling_c: float,
    *,
    wp_active: bool,
) -> tuple[float, float]:
    """Computes per-slot PVC and air overshoot integrals [deg*h]."""
    surface_overshoot_c = (
        next_surface_temp_c - max_surface_temp_c
        if next_surface_temp_c > max_surface_temp_c
        else 0.0
    )
    if wp_active and surface_temp_before_c > max_surface_temp_c:
        surface_overshoot_c += surface_temp_before_c - max_surface_temp_c
    air_overshoot_c = (
        next_air_temp_c - slot_passive_ceiling_c
        if next_air_temp_c > slot_passive_ceiling_c
        else 0.0
    )
    return surface_overshoot_c * _DT_PLAN_H, air_overshoot_c * _DT_PLAN_H


def _is_slot_guardrail_violated(
    next_air_temp_c: float,
    next_surface_temp_c: float,
    surface_temp_before_c: float,
    slot_warm_anchor_c: float,
    *,
    slot_idx: int,
    remaining_min_run_slots: int,
    max_surface_temp_c: float,
    baseline_air_c: Sequence[float] | None,
    baseline_surface_c: Sequence[float] | None,
    slot_passive_ceiling_c: float,
    wp_active: bool,
) -> bool:
    """Checks hard PVC and baseline-relaxed air ceilings for one rollout slot."""
    slot_base_air_c = None if baseline_air_c is None else baseline_air_c[slot_idx]
    slot_base_surface_c = (
        None if baseline_surface_c is None else baseline_surface_c[slot_idx]
    )
    pvc_violated, air_violated = planner_objective.check_guardrails_step(
        next_air_temp_c,
        next_surface_temp_c,
        surface_temp_before_c,
        slot_warm_anchor_c,
        wp_active=wp_active,
        slot_index=slot_idx,
        remaining_min_run_slots=remaining_min_run_slots,
        max_surface_temp_c=max_surface_temp_c,
        base_t_air_c=slot_base_air_c,
        base_t_surf_c=slot_base_surface_c,
        air_max_passive_c=slot_passive_ceiling_c,
    )
    return pvc_violated or air_violated


def _record_slot_telemetry(
    *,
    air_trajectory_c: list[float],
    floor_trajectory_c: list[float],
    surface_trajectory_c: list[float],
    plan_slots: list[layer2_contracts.PlanSlot],
    record_traj: bool,
    record_slots: bool,
    forecast_slot: layer2_contracts.ForecastSlot,
    wp_active: bool,
    reported_t_sup_c: int | None,
    harvest_active: bool,
    dhw_reserved: bool,
    slot_cop: float,
    next_air_temp_c: float,
    next_floor_temp_c: float,
    next_surface_temp_c: float,
    next_buffer_temp_c: float,
    floor_heat_w: float,
    thermal_energy_kwh: float,
    reported_electric_kwh: float,
    slot_cost_ct: float,
) -> None:
    """Appends optional trajectory points and `PlanSlot` record for one slot."""
    if record_traj:
        air_trajectory_c.append(next_air_temp_c)
        floor_trajectory_c.append(next_floor_temp_c)
        surface_trajectory_c.append(next_surface_temp_c)
    if record_slots:
        slot_price_eur_kwh = float(forecast_slot.p_kaal_eur_kwh)
        plan_slots.append(
            layer2_contracts.PlanSlot(
                ts_utc=int(forecast_slot.ts_utc),
                wp_active=wp_active,
                t_sup_c=reported_t_sup_c,
                buffer_harvest_active=harvest_active,
                dhw_reserved=dhw_reserved,
                p_kaal_eur_kwh=slot_price_eur_kwh,
                predicted_cop_cv=slot_cop,
                predicted_t_air_c=next_air_temp_c,
                predicted_t_floor_c=next_floor_temp_c,
                predicted_t_surface_c=next_surface_temp_c,
                predicted_t_buf_c=next_buffer_temp_c,
                q_fh_wk_w=floor_heat_w,
                e_th_wp_kwh=thermal_energy_kwh,
                e_el_total_kwh=reported_electric_kwh,
                slot_cost_ct=slot_cost_ct,
                eff_heat_ct_kwh=planner_objective.effective_heat_price_ct_kwh(
                    slot_price_eur_kwh,
                    slot_cop,
                ),
            )
        )


@dataclasses.dataclass(frozen=True, slots=True)
class CandidateGenerator:
    """Compact 2-stage deterministic candidate generator (~80-150 schedules)."""

    ctx: CompiledPlanContext
    request: layer2_contracts.PlanRequest
    blocked: tuple[bool, ...]
    prefix_blocked: tuple[int, ...]
    r_run: int
    r_off: int
    cur_ts: int
    min_blk: int
    min_gap: int
    base_ev: _CandidateEval
    emergency: bool
    boost_now: bool

    def normalize(
        self,
        raw: Sequence[layer2_contracts.HeatingBlock],
    ) -> ScheduleBlocks | None:
        """Enforces hardware timing, `Room XOR Tank`, `wk` block mask, and `T_sup`."""
        context = self.ctx
        horizon_len = len(context.slots)
        wp_currently_running = (
            self.r_run > 0 or self.request.active_cv_t_sup_c is not None
        )
        cleaned_blocks: list[layer2_contracts.HeatingBlock] = []
        sorted_blocks = sorted(
            raw,
            key=lambda block: (block.start_slot, block.end_slot),
        )
        for block in sorted_blocks:
            raw_start = int(block.start_slot)
            if self.r_run == 0 and raw_start < self.r_off:
                start_slot = self.r_off
            else:
                start_slot = max(0, raw_start)
            end_slot = min(horizon_len, int(block.end_slot))
            if start_slot >= end_slot or self.blocked[start_slot]:
                continue
            if self.prefix_blocked[end_slot] > self.prefix_blocked[start_slot]:
                end_slot = next(
                    slot_idx
                    for slot_idx in range(start_slot, end_slot)
                    if self.blocked[slot_idx]
                )
            if wp_currently_running and start_slot == 0:
                required_len = max(1, self.r_run)
            else:
                required_len = self.min_blk
            if (end_slot - start_slot) >= required_len:
                clamped_t_sup_c = max(
                    context.t_sup_min,
                    min(context.t_sup_max, int(block.t_sup_c)),
                )
                cleaned_blocks.append(
                    layer2_contracts.HeatingBlock(
                        start_slot=start_slot,
                        end_slot=end_slot,
                        t_sup_c=clamped_t_sup_c,
                    )
                )

        needs_mandatory = self.r_run > 0 and not (
            cleaned_blocks
            and cleaned_blocks[0].start_slot == 0
            and cleaned_blocks[0].end_slot >= self.r_run
        )
        if needs_mandatory:
            min_after_mandatory = self.r_run + self.min_gap
            cleaned_blocks = [
                layer2_contracts.HeatingBlock(
                    start_slot=0,
                    end_slot=self.r_run,
                    t_sup_c=self.cur_ts,
                ),
                *(
                    candidate
                    for candidate in cleaned_blocks
                    if candidate.start_slot >= min_after_mandatory
                ),
            ]

        merged_blocks: list[layer2_contracts.HeatingBlock] = []
        for block in cleaned_blocks:
            if (
                not merged_blocks
                or (block.start_slot - merged_blocks[-1].end_slot) >= self.min_gap
            ):
                merged_blocks.append(block)
            elif (
                block.start_slot == merged_blocks[-1].end_slot
                and block.t_sup_c == merged_blocks[-1].t_sup_c
            ):
                merged_blocks[-1] = layer2_contracts.HeatingBlock(
                    start_slot=merged_blocks[-1].start_slot,
                    end_slot=block.end_slot,
                    t_sup_c=block.t_sup_c,
                )
            else:
                return None
        return tuple(merged_blocks)

    def _min_sink_supply_temp_c(
        self,
        start_slot: int,
        end_slot: int,
    ) -> int | None:
        context = self.ctx
        if start_slot == 0:
            floor_temp_c = context.init_state.t_floor_c
        else:
            floor_temp_c = float(self.base_ev.trajectory[1][start_slot - 1])
        min_delta_supply_c = max(
            context.t_sup_min,
            math.ceil(floor_temp_c + 3.0 - 1e-9),
        )
        if self.emergency:
            return min(context.t_sup_max, min_delta_supply_c)
        mean_outdoor_temp_c = (
            context.prefix_tout[end_slot] - context.prefix_tout[start_slot]
        ) / max(1, end_slot - start_slot)
        for t_sup_c in range(min_delta_supply_c, context.t_sup_max + 1):
            sink_w = context.k_hx_bg_eff * max(0.0, float(t_sup_c) + 1.0 - floor_temp_c)
            if sink_w >= TCAP_MIN_SINK_FACTOR * context.tcap_min(
                mean_outdoor_temp_c,
                t_sup_c,
            ):
                return t_sup_c
        return None

    def _candidate_supply_temps_c(
        self,
        min_supply_c: int | None,
        supply_temp_grid: tuple[int, ...],
        extra_temp_c: int | None = None,
    ) -> tuple[int, ...]:
        if min_supply_c is None:
            return ()
        t_sup_max_c = self.ctx.t_sup_max
        supply_temps = {
            temp_c
            for temp_c in supply_temp_grid
            if min_supply_c <= temp_c <= t_sup_max_c
        }
        supply_temps.add(min_supply_c)
        supply_temps.add(t_sup_max_c)
        if extra_temp_c is not None and min_supply_c <= extra_temp_c <= t_sup_max_c:
            supply_temps.add(extra_temp_c)
        return tuple(sorted(supply_temps))

    def _trim_block_for_blocked(
        self,
        start_slot: int,
        block_len: int,
        min_len: int,
    ) -> tuple[int, int] | None:
        end_slot = min(len(self.ctx.slots), start_slot + block_len)
        if self.prefix_blocked[end_slot] > self.prefix_blocked[start_slot]:
            end_slot = next(
                slot_idx
                for slot_idx in range(start_slot, end_slot)
                if self.blocked[slot_idx]
            )
        if (end_slot - start_slot) >= min_len:
            return start_slot, end_slot
        return None

    def _advance_past_blocked(
        self,
        slot_idx: int,
        min_start_slot: int,
    ) -> int | None:
        horizon_len = len(self.ctx.slots)
        candidate = max(min_start_slot, slot_idx)
        while candidate < horizon_len and self.blocked[candidate]:
            candidate += 1
        if candidate <= horizon_len - self.min_blk:
            return candidate
        return None

    def _find_price_valleys(
        self,
        min_start_slot: int,
        max_valleys: int = 4,
        slot_mask: Sequence[bool] | None = None,
    ) -> list[int]:
        context = self.ctx
        blocked_prefix_counts = self.prefix_blocked
        scored_slots: list[tuple[float, int]] = []
        for start_slot in range(min_start_slot, len(context.slots) - 3):
            if (
                blocked_prefix_counts[start_slot + 4]
                != blocked_prefix_counts[start_slot]
            ):
                continue
            if slot_mask is not None and not all(
                slot_mask[start_slot : start_slot + 4]
            ):
                continue
            mean_heat_price_ct = (
                context.prefix_s[start_slot + 4] - context.prefix_s[start_slot]
            ) * 0.25
            scored_slots.append((mean_heat_price_ct, start_slot))

        min_separation_slots = 16 if len(context.slots) - min_start_slot >= 48 else 8
        selected_valleys: list[int] = []
        for _, valley_slot in sorted(scored_slots):
            if all(
                abs(valley_slot - prev_valley) >= min_separation_slots
                for prev_valley in selected_valleys
            ):
                selected_valleys.append(valley_slot)
                if len(selected_valleys) >= max_valleys:
                    break
        return selected_valleys

    def _best_window_start_slot(
        self,
        anchor_slot: int,
        block_len: int,
        min_start_slot: int,
    ) -> int | None:
        context = self.ctx
        blocked_prefix_counts = self.prefix_blocked
        low_start = max(min_start_slot, anchor_slot - block_len + 1)
        high_start = min(len(context.slots) - block_len, anchor_slot) + 1
        window_candidates = [
            (
                context.prefix_s[start_slot + block_len] - context.prefix_s[start_slot],
                start_slot,
            )
            for start_slot in range(low_start, high_start)
            if blocked_prefix_counts[start_slot + block_len]
            == blocked_prefix_counts[start_slot]
        ]
        if not window_candidates:
            return None
        return min(window_candidates)[1]

    def _collect_anchors(
        self,
        min_new_start_slot: int,
    ) -> tuple[list[int], list[int], list[int]]:
        context = self.ctx
        wk_schedule = self.request.wk_schedule
        horizon_len = len(context.slots)
        setpoint_temps_c = wk_schedule.t_set_c
        valleys = self._find_price_valleys(min_new_start_slot)
        is_vacation_preheat = (
            context.effective_mode is layer2_contracts.SystemMode.AFWEZIG
            and not context.fallback_basis
            and any(wk_schedule.vacation_preheat_slots[:horizon_len])
        )
        if is_vacation_preheat:
            vacation_valleys = self._find_price_valleys(
                min_new_start_slot,
                2,
                wk_schedule.vacation_preheat_slots,
            )
            for valley_slot in vacation_valleys:
                if valley_slot not in valleys:
                    valleys.append(valley_slot)

        comfort_anchors = [
            max(min_new_start_slot, slot_idx - lead_slots)
            for slot_idx in range(horizon_len)
            if not self.blocked[slot_idx]
            and self.base_ev.trajectory[0][slot_idx] < setpoint_temps_c[slot_idx] - 0.10
            for lead_slots in (8, 4)
        ][:2]
        setpoint_step_up_anchors = [
            max(min_new_start_slot, slot_idx - 8)
            for slot_idx in range(1, horizon_len)
            if not self.blocked[slot_idx]
            and setpoint_temps_c[slot_idx] > setpoint_temps_c[slot_idx - 1] + 0.50
        ][:1]
        comfort_anchors.extend(setpoint_step_up_anchors)

        raw_anchors: list[int] = []
        if self.boost_now:
            raw_anchors.append(0)
        raw_anchors.append(min_new_start_slot)
        raw_anchors.extend(valleys)
        raw_anchors.extend(comfort_anchors)

        max_anchors = 6 if is_vacation_preheat else 5
        anchors: list[int] = []
        for anchor_slot in raw_anchors:
            resolved_anchor = self._advance_past_blocked(
                anchor_slot, min_new_start_slot
            )
            if resolved_anchor is not None and resolved_anchor not in anchors:
                anchors.append(resolved_anchor)
                if len(anchors) >= max_anchors:
                    break
        return anchors, valleys, comfort_anchors

    def _build_single_block_lengths(
        self,
        max_new_block_len: int,
        *,
        is_high_load: bool,
        has_large_setpoint_gap: bool,
    ) -> list[int]:
        candidate_lengths = list(_SINGLE_BLOCK_LENGTHS)
        if is_high_load:
            for block_len in _WINTER_SINGLE_BLOCK_LENGTHS:
                if block_len <= max_new_block_len:
                    candidate_lengths.append(block_len)
        if self.emergency or has_large_setpoint_gap:
            for block_len in (48, max_new_block_len):
                if (
                    self.min_blk <= block_len <= max_new_block_len
                    and (block_len == 48 or self.emergency)
                    and block_len not in candidate_lengths
                ):
                    candidate_lengths.append(block_len)
        return candidate_lengths

    def _add_single_blocks(
        self,
        anchors: Sequence[int],
        valleys: Sequence[int],
        valley_slot_set: set[int],
        comfort_anchors: Sequence[int],
        candidate_lengths: Sequence[int],
        min_new_start_slot: int,
        max_new_block_len: int,
        add_candidate: Callable[[Sequence[layer2_contracts.HeatingBlock]], None],
        *,
        has_large_setpoint_gap: bool,
    ) -> None:
        long_block_anchors = {
            anchor_slot
            for anchor_slot in (*anchors[:1], *valleys[:1], *comfort_anchors[:1])
            if anchor_slot in anchors
        }
        for anchor_slot in anchors:
            for block_len in candidate_lengths:
                if block_len > max_new_block_len:
                    continue
                allow_long_block = (
                    block_len <= 20
                    or self.emergency
                    or has_large_setpoint_gap
                    or anchor_slot in long_block_anchors
                )
                if not allow_long_block:
                    continue
                start_slot = (
                    self._best_window_start_slot(
                        anchor_slot,
                        block_len,
                        min_new_start_slot,
                    )
                    if anchor_slot in valley_slot_set and block_len > 4
                    else anchor_slot
                )
                if start_slot is None:
                    continue
                block_span = self._trim_block_for_blocked(
                    start_slot,
                    block_len,
                    self.min_blk,
                )
                if block_span is None:
                    continue
                supply_temp_grid = (
                    _LONG_BLOCK_SUPPLY_TEMPS_C
                    if block_len > 20
                    else _SINGLE_BLOCK_SUPPLY_TEMPS_C
                )
                min_supply_c = self._min_sink_supply_temp_c(
                    block_span[0],
                    block_span[1],
                )
                for t_sup_c in self._candidate_supply_temps_c(
                    min_supply_c,
                    supply_temp_grid,
                ):
                    add_candidate(
                        (
                            layer2_contracts.HeatingBlock(
                                start_slot=block_span[0],
                                end_slot=block_span[1],
                                t_sup_c=t_sup_c,
                            ),
                        )
                    )

    def generate(self, seen: set[ScheduleBlocks]) -> list[ScheduleBlocks]:
        """Generates Stage-1 schedules across continuations, valleys, and load."""
        context = self.ctx
        horizon_len = len(context.slots)
        setpoint_temps_c = self.request.wk_schedule.t_set_c
        min_new_start_slot = self.r_run + self.min_gap if self.r_run > 0 else self.r_off
        generated_schedules: list[ScheduleBlocks] = []

        def _add_candidate(
            raw_blocks: Sequence[layer2_contracts.HeatingBlock],
        ) -> None:
            normalized = self.normalize(raw_blocks)
            if normalized is not None and normalized not in seen:
                seen.add(normalized)
                generated_schedules.append(normalized)

        anchors, valleys, comfort_anchors = self._collect_anchors(min_new_start_slot)
        mean_outdoor_temp_c = context.prefix_tout[horizon_len] / max(1, horizon_len)
        has_large_setpoint_gap = (
            max(setpoint_temps_c[:horizon_len]) - context.init_state.t_air_c
        ) >= 2.0
        is_high_load = (
            mean_outdoor_temp_c < 5.0
            or self.base_ev.objective.cold_ct > 10.0
            or self.emergency
            or has_large_setpoint_gap
            or self.boost_now
        )
        self._add_continuations(
            valleys,
            _add_candidate,
            is_high_load=is_high_load,
        )

        max_new_block_len = horizon_len - min_new_start_slot
        candidate_lengths = self._build_single_block_lengths(
            max_new_block_len,
            is_high_load=is_high_load,
            has_large_setpoint_gap=has_large_setpoint_gap,
        )
        valley_slot_set = set(valleys)
        self._add_single_blocks(
            anchors,
            valleys,
            valley_slot_set,
            comfort_anchors,
            candidate_lengths,
            min_new_start_slot,
            max_new_block_len,
            _add_candidate,
            has_large_setpoint_gap=has_large_setpoint_gap,
        )

        if self.r_run == 0 and horizon_len >= 64 and len(anchors) >= 2:
            self._add_two_block(
                anchors,
                valleys,
                valley_slot_set,
                comfort_anchors,
                min_new_start_slot,
                mean_outdoor_temp_c,
                _add_candidate,
                is_high_load=is_high_load,
                has_large_setpoint_gap=has_large_setpoint_gap,
            )
        return generated_schedules

    def _add_continuations(
        self,
        valleys: Sequence[int],
        add_candidate: Callable[[Sequence[layer2_contracts.HeatingBlock]], None],
        *,
        is_high_load: bool,
    ) -> None:
        context = self.ctx
        active_t_sup_c = self.request.active_cv_t_sup_c
        if self.r_run > 0:
            if is_high_load:
                extension_deltas: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24)
            else:
                extension_deltas = (1, 2, 4, 8, 12)
            for delta_slots in extension_deltas:
                block_span = self._trim_block_for_blocked(
                    0,
                    self.r_run + delta_slots,
                    self.r_run + 1,
                )
                if block_span is None:
                    continue
                if block_span[1] > 20:
                    supply_temp_grid = _LONG_BLOCK_SUPPLY_TEMPS_C
                else:
                    supply_temp_grid = _SINGLE_BLOCK_SUPPLY_TEMPS_C
                min_supply_c = self._min_sink_supply_temp_c(0, block_span[1])
                for t_sup_c in self._candidate_supply_temps_c(
                    min_supply_c,
                    supply_temp_grid,
                    self.cur_ts,
                ):
                    add_candidate(
                        (
                            layer2_contracts.HeatingBlock(
                                start_slot=0,
                                end_slot=block_span[1],
                                t_sup_c=t_sup_c,
                            ),
                        )
                    )
        elif active_t_sup_c is not None and not self.blocked[0]:
            # Smooth 1/2/3-quarter continuations when minimum run time is already met.
            for continuation_len in (1, 2, 3):
                block_span = self._trim_block_for_blocked(
                    0,
                    continuation_len,
                    continuation_len,
                )
                if block_span is None:
                    continue
                min_supply_c = self._min_sink_supply_temp_c(0, block_span[1])
                if min_supply_c is None:
                    continue
                for t_sup_c in self._candidate_supply_temps_c(
                    min_supply_c,
                    _SINGLE_BLOCK_SUPPLY_TEMPS_C,
                    active_t_sup_c,
                ):
                    add_candidate(
                        (
                            layer2_contracts.HeatingBlock(
                                start_slot=0,
                                end_slot=block_span[1],
                                t_sup_c=t_sup_c,
                            ),
                        )
                    )
                if len(context.slots) >= 64 and valleys:
                    if min_supply_c <= active_t_sup_c <= context.t_sup_max:
                        first_t_sup_c = active_t_sup_c
                    else:
                        first_t_sup_c = min_supply_c
                    if is_high_load:
                        followup_lengths: tuple[int, ...] = (8, 16)
                    else:
                        followup_lengths = (8,)
                    for second_len in followup_lengths:
                        second_start_slot = self._best_window_start_slot(
                            valleys[0],
                            second_len,
                            block_span[1] + self.min_gap,
                        )
                        if second_start_slot is None:
                            continue
                        second_span = self._trim_block_for_blocked(
                            second_start_slot,
                            second_len,
                            self.min_blk,
                        )
                        if second_span is None:
                            continue
                        second_min_supply_c = self._min_sink_supply_temp_c(
                            second_span[0],
                            second_span[1],
                        )
                        for second_t_sup_c in self._candidate_supply_temps_c(
                            second_min_supply_c,
                            _LONG_BLOCK_SUPPLY_TEMPS_C,
                        ):
                            add_candidate(
                                (
                                    layer2_contracts.HeatingBlock(
                                        start_slot=0,
                                        end_slot=block_span[1],
                                        t_sup_c=first_t_sup_c,
                                    ),
                                    layer2_contracts.HeatingBlock(
                                        start_slot=second_span[0],
                                        end_slot=second_span[1],
                                        t_sup_c=second_t_sup_c,
                                    ),
                                )
                            )

    def _find_winter_early_pair_spec(
        self,
        valleys: Sequence[int],
        comfort_anchors: Sequence[int],
        min_new_start_slot: int,
        pair_specs: Sequence[tuple[int, int, tuple[tuple[int, int], ...]]],
    ) -> tuple[int, int, tuple[tuple[int, int], ...]] | None:
        horizon_len = len(self.ctx.slots)
        wk_schedule = self.request.wk_schedule
        main_valley_slot = valleys[0]
        early_candidates = [
            valley_slot for valley_slot in valleys[1:] if valley_slot < main_valley_slot
        ] + [
            *comfort_anchors,
            min_new_start_slot,
        ]
        for early_anchor_slot in early_candidates:
            if not (
                min_new_start_slot <= early_anchor_slot <= horizon_len - self.min_blk
            ):
                continue
            if abs(early_anchor_slot - main_valley_slot) < 8:
                continue
            if (
                self.r_run != 0
                and self.base_ev.trajectory[0][early_anchor_slot]
                > wk_schedule.t_set_c[early_anchor_slot]
            ):
                continue
            candidate_pair = (
                (early_anchor_slot, main_valley_slot)
                if early_anchor_slot < main_valley_slot
                else (main_valley_slot, early_anchor_slot)
            )
            is_distinct = all(
                abs(candidate_pair[0] - existing_first) >= 4
                or abs(candidate_pair[1] - existing_second) >= 4
                for existing_first, existing_second, _ in pair_specs
            )
            if is_distinct:
                return (
                    candidate_pair[0],
                    candidate_pair[1],
                    _WINTER_TWO_BLOCK_LENGTH_PAIRS,
                )
        return None

    def _build_two_block_pair_specs(
        self,
        anchors: Sequence[int],
        valleys: Sequence[int],
        comfort_anchors: Sequence[int],
        min_new_start_slot: int,
        mean_outdoor_temp_c: float,
        *,
        is_high_load: bool,
        has_large_setpoint_gap: bool,
    ) -> list[tuple[int, int, tuple[tuple[int, int], ...]]]:
        context = self.ctx
        horizon_len = len(context.slots)
        pair_anchors: list[int] = []
        for anchor_slot in (*valleys, *anchors):
            if min_new_start_slot <= anchor_slot <= horizon_len - self.min_blk and all(
                abs(anchor_slot - prev_anchor) >= 16 for prev_anchor in pair_anchors
            ):
                pair_anchors.append(anchor_slot)
                if len(pair_anchors) == 3:
                    break

        pair_specs: list[tuple[int, int, tuple[tuple[int, int], ...]]] = []
        if len(pair_anchors) >= 2:
            default_length_pairs = (
                ((8, 8), (12, 12), *_WINTER_TWO_BLOCK_LENGTH_PAIRS)
                if is_high_load
                else _TWO_BLOCK_LENGTH_PAIRS
            )
            for first_idx in range(len(pair_anchors)):
                for second_idx in range(first_idx + 1, len(pair_anchors)):
                    anchor_left = pair_anchors[first_idx]
                    anchor_right = pair_anchors[second_idx]
                    first_anchor, second_anchor = (
                        (anchor_left, anchor_right)
                        if anchor_left < anchor_right
                        else (anchor_right, anchor_left)
                    )
                    pair_specs.append(
                        (first_anchor, second_anchor, default_length_pairs)
                    )

        if self.boost_now and valleys and valleys[0] >= self.min_blk + self.min_gap:
            pair_specs.append((0, valleys[0], _TWO_BLOCK_LENGTH_PAIRS[:4]))

        initial_warm_anchor_c = self.request.wk_schedule.t_warm_anchor_c[0]
        winter_trigger = (
            mean_outdoor_temp_c < 5.0
            or self.base_ev.objective.cold_ct > 60.0
            or self.emergency
            or has_large_setpoint_gap
        )
        if (
            winter_trigger
            and valleys
            and context.init_state.t_air_c
            <= planner_objective.air_ceiling_c(initial_warm_anchor_c)
            and context.init_state.t_air_c < initial_warm_anchor_c + 1.0
        ):
            winter_pair_spec = self._find_winter_early_pair_spec(
                valleys,
                comfort_anchors,
                min_new_start_slot,
                pair_specs,
            )
            if winter_pair_spec is not None:
                pair_specs.append(winter_pair_spec)
        return pair_specs

    def _add_two_block(
        self,
        anchors: Sequence[int],
        valleys: Sequence[int],
        valley_slot_set: set[int],
        comfort_anchors: Sequence[int],
        min_new_start_slot: int,
        mean_outdoor_temp_c: float,
        add_candidate: Callable[[Sequence[layer2_contracts.HeatingBlock]], None],
        *,
        is_high_load: bool,
        has_large_setpoint_gap: bool,
    ) -> None:
        pair_specs = self._build_two_block_pair_specs(
            anchors,
            valleys,
            comfort_anchors,
            min_new_start_slot,
            mean_outdoor_temp_c,
            is_high_load=is_high_load,
            has_large_setpoint_gap=has_large_setpoint_gap,
        )
        for first_anchor, second_anchor, length_pairs in pair_specs:
            for first_len, second_len in length_pairs:
                first_start_slot = (
                    self._best_window_start_slot(
                        first_anchor,
                        first_len,
                        min_new_start_slot,
                    )
                    if first_anchor in valley_slot_set
                    else first_anchor
                )
                second_start_slot = (
                    self._best_window_start_slot(
                        second_anchor,
                        second_len,
                        min_new_start_slot,
                    )
                    if second_anchor in valley_slot_set
                    else second_anchor
                )
                if first_start_slot is None or second_start_slot is None:
                    continue
                first_span = self._trim_block_for_blocked(
                    first_start_slot,
                    first_len,
                    self.min_blk,
                )
                second_span = self._trim_block_for_blocked(
                    second_start_slot,
                    second_len,
                    self.min_blk,
                )
                if first_span is None or second_span is None:
                    continue
                if (second_span[0] - first_span[1]) < self.min_gap:
                    continue
                first_min_supply_c = self._min_sink_supply_temp_c(
                    first_span[0],
                    first_span[1],
                )
                second_min_supply_c = self._min_sink_supply_temp_c(
                    second_span[0],
                    second_span[1],
                )
                if first_min_supply_c is None or second_min_supply_c is None:
                    continue
                shared_min_supply_c = max(first_min_supply_c, second_min_supply_c)
                for t_sup_c in self._candidate_supply_temps_c(
                    shared_min_supply_c,
                    _LONG_BLOCK_SUPPLY_TEMPS_C,
                ):
                    add_candidate(
                        (
                            layer2_contracts.HeatingBlock(
                                start_slot=first_span[0],
                                end_slot=first_span[1],
                                t_sup_c=t_sup_c,
                            ),
                            layer2_contracts.HeatingBlock(
                                start_slot=second_span[0],
                                end_slot=second_span[1],
                                t_sup_c=t_sup_c,
                            ),
                        )
                    )

    def refine(self, seed: ScheduleBlocks) -> list[ScheduleBlocks]:
        """Generates Stage-2 ±1 °C and ±1-quarter local neighbors."""
        context = self.ctx
        horizon_len = len(context.slots)
        neighbors: list[ScheduleBlocks] = []
        for block_idx, block in enumerate(seed):
            if block.start_slot == 0 and block.end_slot <= self.r_run:
                continue
            min_supply_c = self._min_sink_supply_temp_c(
                block.start_slot,
                block.end_slot,
            )
            local_moves: list[tuple[int, int, int]] = []
            if min_supply_c is not None:
                for temp_delta_c in (-1, 1):
                    candidate_t_sup_c = block.t_sup_c + temp_delta_c
                    if min_supply_c <= candidate_t_sup_c <= context.t_sup_max:
                        local_moves.append(
                            (block.start_slot, block.end_slot, candidate_t_sup_c)
                        )
            edge_shifts = (
                (block.start_slot - 1, block.end_slot),
                (block.start_slot + 1, block.end_slot),
                (block.start_slot, block.end_slot - 1),
                (block.start_slot, block.end_slot + 1),
            )
            for new_start_slot, new_end_slot in edge_shifts:
                if 0 <= new_start_slot < new_end_slot <= horizon_len:
                    local_moves.append((new_start_slot, new_end_slot, block.t_sup_c))
            for new_start_slot, new_end_slot, t_sup_c in local_moves:
                mutated_blocks = list(seed)
                mutated_blocks[block_idx] = layer2_contracts.HeatingBlock(
                    start_slot=new_start_slot,
                    end_slot=new_end_slot,
                    t_sup_c=t_sup_c,
                )
                normalized_schedule = self.normalize(mutated_blocks)
                if normalized_schedule is not None:
                    neighbors.append(normalized_schedule)
        return neighbors


class BlockEvaluator:
    """Pure-Python 2-stage receding-horizon CV planner (`block_evaluator_v1`)."""

    def __init__(self, *, enable_terminal_value: bool = True) -> None:
        self._enable_terminal_value: bool = bool(enable_terminal_value)

    @property
    def planner_id(self) -> str:
        """Stable identifier of this planner backend."""
        return PLANNER_ID

    def plan(
        self,
        twin: contracts.ThermalTwinProtocol,
        request: layer2_contracts.PlanRequest,
        *,
        precompiled: CompiledPlanContext | None = None,
    ) -> layer2_contracts.DayPlan:
        """Computes the optimal feasible 15-min UTC `DayPlan` for zone `'wk'`."""
        start_perf_s = time.perf_counter()
        horizon_len = len(request.horizon.slots)
        if horizon_len == 0:
            return _build_empty_day_plan(request, twin.param_epoch, start_perf_s)

        context = self._resolve_context(twin, request, precompiled)
        dhw_reserved = tuple(
            slot_idx in request.dhw_reserved_slots for slot_idx in range(horizon_len)
        )
        raw_wk_blocked = request.wk_schedule.wk_heating_blocked
        blocked_slots = tuple(
            dhw_reserved[slot_idx]
            or (
                bool(raw_wk_blocked[slot_idx])
                if slot_idx < len(raw_wk_blocked)
                else False
            )
            for slot_idx in range(horizon_len)
        )
        blocked_prefix_counts = tuple(
            itertools.accumulate(
                (int(blocked) for blocked in blocked_slots),
                initial=0,
            )
        )
        (
            remaining_min_run_slots,
            remaining_min_off_slots,
            wp_currently_running,
            initial_buffer_temp_c,
        ) = _resolve_initial_timing_and_buffer(
            request,
            context,
            blocked_slots,
            blocked_prefix_counts,
        )

        rollout_evaluator = RolloutEvaluator(
            ctx=context,
            request=request,
            dhw=dhw_reserved,
            r_run=remaining_min_run_slots,
            init_wp_run=wp_currently_running,
            init_t_buf=initial_buffer_temp_c,
            enable_v_term=self._enable_terminal_value,
        )
        if (
            context.effective_mode is layer2_contracts.SystemMode.ZOMER
            or request.mode.cooling_active
        ):
            summer_eval = rollout_evaluator.evaluate(
                (),
                r_run_ov=0,
                check_sink_ov=False,
                record_slots=True,
                use_baseline=False,
            )
            if summer_eval is None:
                raise RuntimeError("Summer baseline evaluation unexpectedly aborted")
            return _build_day_plan(
                request,
                context,
                summer_eval,
                1,
                start_perf_s,
                kept_previous_plan=False,
                is_feasible=True,
                infeasible_reason=None,
            )

        current_t_sup_c, baseline_blocks = _build_baseline_blocks(
            request,
            context,
            remaining_min_run_slots,
        )
        baseline_eval = rollout_evaluator.evaluate(
            baseline_blocks,
            check_sink_ov=False,
            record_traj=True,
            use_baseline=False,
        )
        if baseline_eval is None:
            raise RuntimeError("Baseline evaluation unexpectedly aborted")
        is_emergency = context.init_state.t_air_c < EMERGENCY_MIN_AIR_C or any(
            air_c < EMERGENCY_MIN_AIR_C for air_c in baseline_eval.trajectory[0]
        )
        is_boost_now = (
            bool(request.wk_schedule.wk_boost_active)
            and context.init_state.t_air_c < request.wk_schedule.t_set_c[0]
            and remaining_min_off_slots == 0
            and not blocked_slots[0]
        )
        rollout_evaluator.base_air = baseline_eval.trajectory[0]
        rollout_evaluator.base_surf = baseline_eval.trajectory[2]
        rollout_evaluator.check_sink = not is_emergency

        generator = CandidateGenerator(
            ctx=context,
            request=request,
            blocked=blocked_slots,
            prefix_blocked=blocked_prefix_counts,
            r_run=remaining_min_run_slots,
            r_off=remaining_min_off_slots,
            cur_ts=current_t_sup_c,
            min_blk=max(1, math.ceil(float(request.options.min_run_s) / _DT_PLAN_S)),
            min_gap=max(2, math.ceil(float(request.options.min_off_s) / _DT_PLAN_S)),
            base_ev=baseline_eval,
            emergency=is_emergency,
            boost_now=is_boost_now,
        )

        evaluated_schedules: dict[ScheduleBlocks, _CandidateEval] = {
            baseline_blocks: baseline_eval
        }
        candidates_evaluated = 1
        has_valid_candidate = baseline_eval.valid

        def _evaluate_candidate(
            candidate_blocks: ScheduleBlocks,
            *,
            full: bool = False,
        ) -> _CandidateEval | None:
            nonlocal candidates_evaluated, has_valid_candidate
            cached_eval = evaluated_schedules.get(candidate_blocks)
            if cached_eval is not None:
                return cached_eval
            candidates_evaluated += 1
            candidate_eval = rollout_evaluator.evaluate(
                candidate_blocks,
                allow_abort=has_valid_candidate and not full,
            )
            if candidate_eval is not None:
                evaluated_schedules[candidate_blocks] = candidate_eval
                has_valid_candidate = has_valid_candidate or candidate_eval.valid
            return candidate_eval

        prev_blocks_raw, prev_overlapped_blocked = _extract_shifted_previous_blocks(
            request.previous_plan,
            context.slots,
            blocked_slots,
        )
        prev_eval: _CandidateEval | None = None
        prev_plan_intact = False
        if prev_blocks_raw is not None:
            prev_blocks_norm = generator.normalize(prev_blocks_raw)
            if prev_blocks_norm is not None:
                prev_plan_intact = (not prev_overlapped_blocked) and (
                    prev_blocks_norm == prev_blocks_raw
                )
                prev_eval = _evaluate_candidate(prev_blocks_norm, full=True)

        for candidate in generator.generate(set(evaluated_schedules.keys())):
            _evaluate_candidate(candidate)

        _run_stage2_local_search(
            evaluated_schedules,
            generator,
            _evaluate_candidate,
            remaining_min_run_slots,
            is_boost_now=is_boost_now,
        )

        best_eval, is_feasible, infeasible_reason, extra_evals = _select_winner(
            evaluated_schedules,
            rollout_evaluator,
            is_boost_now=is_boost_now,
        )
        winner_eval, kept_previous_plan = _apply_hysteresis(
            best_eval,
            prev_eval,
            request,
            context,
            is_feasible=is_feasible,
            prev_plan_intact=prev_plan_intact,
            is_boost_now=is_boost_now,
        )
        final_min_run_slots = remaining_min_run_slots if is_feasible else 0
        final_eval = rollout_evaluator.evaluate(
            winner_eval.blocks,
            r_run_ov=final_min_run_slots,
            check_sink_ov=False,
            record_slots=True,
        )
        if final_eval is None:
            raise RuntimeError("Final schedule evaluation unexpectedly aborted")
        return _build_day_plan(
            request,
            context,
            final_eval,
            candidates_evaluated + extra_evals,
            start_perf_s,
            kept_previous_plan=kept_previous_plan,
            is_feasible=is_feasible,
            infeasible_reason=infeasible_reason,
        )

    plan_horizon = plan

    @staticmethod
    def _resolve_context(
        twin: contracts.ThermalTwinProtocol,
        request: layer2_contracts.PlanRequest,
        precompiled: CompiledPlanContext | None,
    ) -> CompiledPlanContext:
        t_sup_min_c = int(request.options.t_sup_min_c)
        t_sup_max_c = max(t_sup_min_c, int(request.options.t_sup_max_c))
        if (
            precompiled is not None
            and len(precompiled.slots) == len(request.horizon.slots)
            and precompiled.t0_utc == int(request.horizon.t0_utc)
            and precompiled.param_epoch == twin.param_epoch
            and precompiled.effective_mode is request.mode.effective_mode
            and precompiled.fallback_basis == bool(request.mode.fallback_basis)
            and precompiled.t_sup_min == t_sup_min_c
            and precompiled.t_sup_max == t_sup_max_c
        ):
            return precompiled
        return compile_plan_context(twin, request)


def _build_empty_day_plan(
    request: layer2_contracts.PlanRequest,
    param_epoch: int,
    start_perf_s: float,
) -> layer2_contracts.DayPlan:
    elapsed_ms = round((time.perf_counter() - start_perf_s) * 1000.0, 3)
    return layer2_contracts.DayPlan(
        created_ts_utc=int(request.horizon.t0_utc),
        mode=request.mode,
        param_epoch=param_epoch,
        hysteresis_kept_previous=False,
        candidates_evaluated=0,
        compute_time_ms=elapsed_ms,
        objective=layer2_contracts.ObjectiveBreakdown(
            total_ct=0.0,
            energy_ct=0.0,
            cold_ct=0.0,
            warm_ct=0.0,
            switch_ct=0.0,
            terminal_value_ct=0.0,
            lambda_term_ct_kwh_th=0.0,
        ),
        blocks=(),
        slots=(),
    )


def _resolve_initial_timing_and_buffer(
    request: layer2_contracts.PlanRequest,
    context: CompiledPlanContext,
    blocked_slots: tuple[bool, ...],
    blocked_prefix_counts: tuple[int, ...],
) -> tuple[int, int, bool, float]:
    horizon_len = len(context.slots)
    remaining_min_run_slots = max(
        0,
        min(horizon_len, int(request.remaining_min_run_slots)),
    )
    if blocked_prefix_counts[remaining_min_run_slots] > 0:
        remaining_min_run_slots = next(
            slot_idx
            for slot_idx in range(remaining_min_run_slots)
            if blocked_slots[slot_idx]
        )
    wp_currently_running = (
        remaining_min_run_slots > 0 or request.active_cv_t_sup_c is not None
    )
    remaining_min_off_slots = (
        0
        if wp_currently_running
        else max(0, min(horizon_len, int(request.remaining_min_off_slots)))
    )
    if request.t_buf_top_cal_c is not None and math.isfinite(request.t_buf_top_cal_c):
        initial_buffer_temp_c = float(request.t_buf_top_cal_c)
    elif request.active_cv_t_sup_c is not None:
        initial_buffer_temp_c = float(request.active_cv_t_sup_c)
    else:
        initial_buffer_temp_c = float(context.init_state.t_floor_c)
    return (
        remaining_min_run_slots,
        remaining_min_off_slots,
        wp_currently_running,
        initial_buffer_temp_c,
    )


def _build_baseline_blocks(
    request: layer2_contracts.PlanRequest,
    context: CompiledPlanContext,
    remaining_min_run_slots: int,
) -> tuple[int, ScheduleBlocks]:
    raw_current_t_sup_c = (
        int(request.active_cv_t_sup_c)
        if request.active_cv_t_sup_c is not None
        else math.ceil(context.init_state.t_floor_c + 3.0)
    )
    current_t_sup_c = max(
        context.t_sup_min,
        min(context.t_sup_max, raw_current_t_sup_c),
    )
    baseline_blocks: ScheduleBlocks = (
        (
            layer2_contracts.HeatingBlock(
                start_slot=0,
                end_slot=remaining_min_run_slots,
                t_sup_c=current_t_sup_c,
            ),
        )
        if remaining_min_run_slots > 0
        else ()
    )
    return current_t_sup_c, baseline_blocks


def _run_stage2_local_search(
    evaluated_schedules: dict[ScheduleBlocks, _CandidateEval],
    generator: CandidateGenerator,
    evaluate_candidate: Callable[[ScheduleBlocks], _CandidateEval | None],
    remaining_min_run_slots: int,
    *,
    is_boost_now: bool,
) -> None:
    stage2_seeds = _select_stage2_seeds(
        evaluated_schedules,
        remaining_min_run_slots,
        is_boost_now=is_boost_now,
    )
    for seed_eval in stage2_seeds:
        for neighbor in generator.refine(seed_eval.blocks):
            evaluate_candidate(neighbor)

    current_best = min(
        evaluated_schedules.values(),
        key=lambda candidate_eval: candidate_eval.rank_key(),
    )
    for _ in range(8):
        for neighbor in generator.refine(current_best.blocks):
            evaluate_candidate(neighbor)
        next_best = min(
            evaluated_schedules.values(),
            key=lambda candidate_eval: candidate_eval.rank_key(),
        )
        if next_best.blocks == current_best.blocks:
            break
        current_best = next_best


def _build_day_plan(
    request: layer2_contracts.PlanRequest,
    context: CompiledPlanContext,
    winner_eval: _CandidateEval,
    candidates_evaluated: int,
    start_perf_s: float,
    *,
    kept_previous_plan: bool,
    is_feasible: bool,
    infeasible_reason: layer2_contracts.ReasonCode | None,
) -> layer2_contracts.DayPlan:
    plan_slots = winner_eval.plan_slots
    best_block_eff_heat_ct_kwh: float | None = None
    best_block_start_utc: int | None = None
    for is_active, active_group in itertools.groupby(
        plan_slots,
        key=lambda slot: slot.wp_active,
    ):
        if not is_active:
            continue
        group_slots = list(active_group)
        if not group_slots:
            continue
        mean_eff_heat_ct_kwh = sum(slot.eff_heat_ct_kwh for slot in group_slots) / len(
            group_slots
        )
        if (
            best_block_eff_heat_ct_kwh is None
            or mean_eff_heat_ct_kwh < best_block_eff_heat_ct_kwh - 1e-12
        ):
            best_block_eff_heat_ct_kwh = mean_eff_heat_ct_kwh
            best_block_start_utc = group_slots[0].ts_utc

    eff_heat_now_ct_kwh = plan_slots[0].eff_heat_ct_kwh if plan_slots else 0.0

    return layer2_contracts.DayPlan(
        created_ts_utc=context.t0_utc,
        mode=request.mode,
        param_epoch=context.param_epoch,
        hysteresis_kept_previous=kept_previous_plan,
        candidates_evaluated=candidates_evaluated,
        compute_time_ms=round((time.perf_counter() - start_perf_s) * 1000.0, 3),
        objective=dataclasses.replace(
            winner_eval.objective,
            feasible=is_feasible,
            infeasible_reason=infeasible_reason,
        ),
        blocks=winner_eval.blocks,
        slots=plan_slots,
        eff_heat_now_ct_kwh=eff_heat_now_ct_kwh,
        best_block_eff_heat_ct_kwh=best_block_eff_heat_ct_kwh,
        best_block_start_utc=best_block_start_utc,
    )


def _select_stage2_seeds(
    evaluated_schedules: dict[ScheduleBlocks, _CandidateEval],
    remaining_min_run_slots: int,
    *,
    is_boost_now: bool,
) -> list[_CandidateEval]:
    ranked_evals = sorted(
        evaluated_schedules.values(),
        key=lambda candidate_eval: candidate_eval.rank_key(),
    )
    seeds: list[_CandidateEval] = []
    if is_boost_now:
        immediate_start_eval = next(
            (
                candidate_eval
                for candidate_eval in ranked_evals
                if candidate_eval.valid
                and candidate_eval.blocks
                and candidate_eval.blocks[0].start_slot == 0
            ),
            None,
        )
        if immediate_start_eval is not None:
            seeds.append(immediate_start_eval)

    seen_blocks = {seed_eval.blocks for seed_eval in seeds}
    max_seeds = 3 if is_boost_now else 2
    for target_free_blocks in (None, 1, 2):
        for candidate_eval in ranked_evals:
            if len(seeds) >= max_seeds:
                return seeds
            if candidate_eval.blocks in seen_blocks:
                continue
            free_block_count = sum(
                1
                for block in candidate_eval.blocks
                if not (
                    block.start_slot == 0 and block.end_slot <= remaining_min_run_slots
                )
            )
            if target_free_blocks is None or free_block_count == target_free_blocks:
                seeds.append(candidate_eval)
                seen_blocks.add(candidate_eval.blocks)
                break
    return seeds


def _select_winner(
    evaluated_schedules: dict[ScheduleBlocks, _CandidateEval],
    rollout_evaluator: RolloutEvaluator,
    *,
    is_boost_now: bool,
) -> tuple[_CandidateEval, bool, layer2_contracts.ReasonCode | None, int]:
    valid_evals = [
        candidate_eval
        for candidate_eval in evaluated_schedules.values()
        if candidate_eval.valid
    ]
    if valid_evals:
        if is_boost_now:
            immediate_start_evals = [
                candidate_eval
                for candidate_eval in valid_evals
                if candidate_eval.blocks and candidate_eval.blocks[0].start_slot == 0
            ]
        else:
            immediate_start_evals = []
        candidate_pool = immediate_start_evals or valid_evals
        best_valid_eval = min(
            candidate_pool,
            key=lambda candidate_eval: candidate_eval.rank_key(),
        )
        return best_valid_eval, True, None, 0

    idle_emergency_eval = rollout_evaluator.evaluate(
        (),
        r_run_ov=0,
        check_sink_ov=False,
    )
    if idle_emergency_eval is None:
        raise RuntimeError("Idle emergency evaluation unexpectedly aborted")
    best_fallback_eval = min(
        (*evaluated_schedules.values(), idle_emergency_eval),
        key=lambda candidate_eval: (
            candidate_eval.pvc_violation_deg_h,
            candidate_eval.air_violation_deg_h,
            candidate_eval.objective.emergency_violation_deg_h,
            candidate_eval.objective.total_ct,
        ),
    )
    has_upper_guardrail_violation = any(
        not candidate_eval.upper_guardrails_ok
        for candidate_eval in evaluated_schedules.values()
    )
    infeasible_reason = (
        layer2_contracts.ReasonCode.SAFE_HOLD
        if has_upper_guardrail_violation
        else layer2_contracts.ReasonCode.WAITING_FOR_SINK
    )
    return best_fallback_eval, False, infeasible_reason, 1


def _apply_hysteresis(
    best_eval: _CandidateEval,
    prev_eval: _CandidateEval | None,
    request: layer2_contracts.PlanRequest,
    context: CompiledPlanContext,
    *,
    is_feasible: bool,
    prev_plan_intact: bool,
    is_boost_now: bool,
) -> tuple[_CandidateEval, bool]:
    previous_plan = request.previous_plan
    should_keep_previous = (
        not request.bypass_hysteresis
        and not is_boost_now
        and is_feasible
        and previous_plan is not None
        and prev_eval is not None
        and prev_plan_intact
        and previous_plan.param_epoch == context.param_epoch
        and previous_plan.mode.effective_mode is context.effective_mode
        and previous_plan.mode.fallback_basis == context.fallback_basis
        and (len(context.slots) - len(previous_plan.slots)) < 48
        and prev_eval.valid
        and prev_eval.objective.emergency_violation_deg_h <= 0.0
        and best_eval.objective.emergency_violation_deg_h <= 0.0
        and best_eval.objective.total_ct >= prev_eval.objective.total_ct - HYSTERESIS_CT
    )
    if should_keep_previous and prev_eval is not None:
        return prev_eval, True
    return best_eval, False


def _extract_shifted_previous_blocks(
    previous_plan: layer2_contracts.DayPlan | None,
    forecast_slots: Sequence[layer2_contracts.ForecastSlot],
    blocked_slots: Sequence[bool],
) -> tuple[ScheduleBlocks | None, bool]:
    if previous_plan is None or not previous_plan.slots or not forecast_slots:
        return None, False
    ts_to_slot_index = {
        int(slot.ts_utc): slot_idx for slot_idx, slot in enumerate(forecast_slots)
    }
    slot_t_sup_by_idx: list[int | None] = [None] * len(forecast_slots)
    any_slot_matched = False
    overlapped_blocked = False
    for prev_slot in previous_plan.slots:
        slot_idx = ts_to_slot_index.get(int(prev_slot.ts_utc))
        if slot_idx is not None:
            any_slot_matched = True
            if prev_slot.wp_active and prev_slot.t_sup_c is not None:
                overlapped_blocked = overlapped_blocked or blocked_slots[slot_idx]
                slot_t_sup_by_idx[slot_idx] = int(prev_slot.t_sup_c)
    if not any_slot_matched:
        return None, False

    shifted_blocks: list[layer2_contracts.HeatingBlock] = []
    for t_sup_c, slot_group in itertools.groupby(
        enumerate(slot_t_sup_by_idx),
        key=lambda indexed_temp: indexed_temp[1],
    ):
        if t_sup_c is None:
            continue
        grouped_slots = list(slot_group)
        if grouped_slots:
            shifted_blocks.append(
                layer2_contracts.HeatingBlock(
                    start_slot=grouped_slots[0][0],
                    end_slot=grouped_slots[-1][0] + 1,
                    t_sup_c=t_sup_c,
                )
            )
    return tuple(shifted_blocks), overlapped_blocked


__all__ = [
    "BUFFER_HARVEST_MARGIN_C",
    "BUFFER_HARVEST_MAX_SLOTS",
    "C_BUF_WH_K",
    "C_START_CT",
    "EMERGENCY_MIN_AIR_C",
    "HYSTERESIS_CT",
    "PLANNER_ID",
    "P_WP_MAX_TH_W",
    "Q_BUF_LOSS_W",
    "TCAP_MIN_SINK_FACTOR",
    "BlockEvaluator",
    "CandidateGenerator",
    "CompiledPlanContext",
    "RolloutEvaluator",
    "compile_plan_context",
]
