"""Objective function, comfort economics, safety guardrails, and battery SoC%.

Pure-Python planner domain module (`"requirements": []`, zero `homeassistant.*`,
`numpy`, `scipy`, `zoh_kalman`, `hydraulics`, `priors`, `const`, or `engine`
imports). Single owner of marginal thermal energy pricing (shared with
`dhw_planner.py`), quadratic comfort penalties, no-arbitrage terminal value,
PVC/air guardrails, and BetonBatterij `SoC%` telemetry.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from .. import (
    contracts,
    primitives,
    zones,
)
from ..control_contracts import (
    DT_PLAN_S,
    BatteryChargeTelemetry,
    UserPlannerOptions,
)

DT_PLAN_H: float = float(DT_PLAN_S) / 3600.0
P_CAP_NEG_EUR_KWH: float = 0.15
COP_REF_CV: float = 4.0
COP_REF_DHW: float = primitives.DHW_COP_REF
EPS_COP_CT_KWH_EL: float = 1.5
P_AUX_EC_PUMP_W: float = 15.0
W_WARM_RATIO: float = 0.20
WARM_FREE_MARGIN_C: float = 0.3
MAX_AIR_OVERSHOOT_C: float = 1.5
T_AIR_ABS_MAX_C: float = 25.5
BASELINE_RELAX_TOL_C: float = 0.02
LAMBDA_TERM_ETA_OPS: float = 0.85
LAMBDA_TERM_MAX_CT_KWH: float = 12.0
LAMBDA_TERM_REF_T_SUP_C: float = 28.0
D_EST_INIT_MIN_W: float = -250.0
D_EST_INIT_MAX_W: float = 350.0
BATTERY_T_OUT_REF_C: float = 5.0
BATTERY_T_UP_REF_C: float = 18.0
BATTERY_Q_INT_REF_W: float = 50.0
BATTERY_DT_DYN_C: float = 0.5
BATTERY_EMPTY_OFFSET_C: float = 0.5
BATTERY_MIN_BAND_K: float = 0.5


def effective_heat_price_ct_kwh(
    p_kaal_eur_kwh: float,
    cop: float,
    *,
    cop_ref: float = COP_REF_CV,
    p_cap: float = P_CAP_NEG_EUR_KWH,
    eps_cop: float = EPS_COP_CT_KWH_EL,
) -> float:
    """Converts raw EPEX price [€/kWh] into effective thermal cost [ct/kWh_th].

    Maintains C0 continuity across zero and `-p_cap` while remaining strictly
    decreasing in `cop` across both positive and negative EPEX prices.
    """
    positive_price_eur_kwh = p_kaal_eur_kwh if p_kaal_eur_kwh > 0.0 else 0.0

    if p_kaal_eur_kwh < -p_cap:
        negative_price_eur_kwh = -p_cap
    elif p_kaal_eur_kwh < 0.0:
        negative_price_eur_kwh = p_kaal_eur_kwh
    else:
        negative_price_eur_kwh = 0.0

    effective_cop = max(1.0, cop)
    effective_cop_ref = max(1.0, cop_ref)
    # Divide negative EPEX by fixed cop_ref so negative prices never reward
    # low-COP waste; eps_cop / effective_cop keeps higher COP strictly cheaper.
    positive_term_ct = (100.0 * positive_price_eur_kwh + eps_cop) / effective_cop
    negative_term_ct = (100.0 * negative_price_eur_kwh) / effective_cop_ref
    return positive_term_ct + negative_term_ct


def compute_energy_cost_ct(
    p_kaal_eur_kwh: float,
    e_th_kwh: float,
    cop: float,
    dt_h: float = DT_PLAN_H,
    p_aux_w: float = P_AUX_EC_PUMP_W,
    *,
    cop_ref: float = COP_REF_CV,
    p_cap: float = P_CAP_NEG_EUR_KWH,
    eps_cop: float = EPS_COP_CT_KWH_EL,
) -> float:
    """Computes effective energy cost [ct] from thermal kWh and aux power [W]."""
    thermal_energy_kwh = max(0.0, e_th_kwh)
    aux_energy_kwh = p_aux_w * dt_h * 0.001 if p_aux_w > 0.0 and dt_h > 0.0 else 0.0

    if thermal_energy_kwh <= 0.0 and aux_energy_kwh <= 0.0:
        return 0.0

    positive_price_eur_kwh = max(0.0, p_kaal_eur_kwh)
    if thermal_energy_kwh > 0.0:
        marginal_heat_price_ct = effective_heat_price_ct_kwh(
            p_kaal_eur_kwh,
            cop,
            cop_ref=cop_ref,
            p_cap=p_cap,
            eps_cop=eps_cop,
        )
        thermal_cost_ct = thermal_energy_kwh * marginal_heat_price_ct
    else:
        thermal_cost_ct = 0.0

    if aux_energy_kwh > 0.0:
        aux_cost_ct = (100.0 * positive_price_eur_kwh + eps_cop) * aux_energy_kwh
    else:
        aux_cost_ct = 0.0

    return thermal_cost_ct + aux_cost_ct


def warm_free_margin_c(flex_margin_c: float = MAX_AIR_OVERSHOOT_C) -> float:
    """Returns warm-penalty free margin `min(0.3, max(0.0, flex_margin_c))`."""
    return min(WARM_FREE_MARGIN_C, max(0.0, float(flex_margin_c)))


def compute_comfort_costs_ct(
    t_air_c: float,
    t_set_c: float,
    t_warm_anchor_c: float,
    comfort_value_ct_per_c2h: float,
    dt_h: float = DT_PLAN_H,
    warm_free_margin_c: float = WARM_FREE_MARGIN_C,
) -> tuple[float, float]:
    """Computes quadratic cold and soft-warm comfort penalties `(cold, warm)`."""
    if comfort_value_ct_per_c2h <= 0.0 or dt_h <= 0.0:
        return 0.0, 0.0

    cold_deficit_c = t_set_c - t_air_c
    effective_free_margin_c = max(0.0, warm_free_margin_c)
    warm_excess_c = t_air_c - (t_warm_anchor_c + effective_free_margin_c)

    if cold_deficit_c > 0.0:
        cold_penalty_ct = (
            comfort_value_ct_per_c2h * cold_deficit_c * cold_deficit_c * dt_h
        )
    else:
        cold_penalty_ct = 0.0

    if warm_excess_c > 0.0:
        warm_penalty_ct = (
            W_WARM_RATIO
            * comfort_value_ct_per_c2h
            * warm_excess_c
            * warm_excess_c
            * dt_h
        )
    else:
        warm_penalty_ct = 0.0

    return cold_penalty_ct, warm_penalty_ct


def compute_lambda_term_ct_kwh_th(
    p_eff_eur_kwh: Sequence[float],
    cop_ref_28: Sequence[float],
    *,
    eps_cop: float = EPS_COP_CT_KWH_EL,
) -> float:
    """Computes no-arbitrage terminal shadow price `clip(0.85 * med, 0, 12)`."""
    positive_heat_prices_ct: list[float] = []
    for price_eur_kwh, cop_value in zip(p_eff_eur_kwh, cop_ref_28, strict=False):
        price_float = float(price_eur_kwh)
        if price_float > 0.0:
            positive_heat_prices_ct.append(
                effective_heat_price_ct_kwh(
                    price_float,
                    float(cop_value),
                    eps_cop=float(eps_cop),
                )
            )
    if not positive_heat_prices_ct:
        return 0.0
    # Discount below median heat price (0.85x, capped) so terminal slab credit
    # cannot invent artificial horizon-boundary arbitrage profit.
    raw_value = LAMBDA_TERM_ETA_OPS * statistics.median(positive_heat_prices_ct)
    return max(0.0, min(LAMBDA_TERM_MAX_CT_KWH, raw_value))


def compute_terminal_value_ct(
    t_floor_end_c: float,
    t_ref_c: float,
    c_floor_wh_k: float,
    lambda_term_ct_kwh_th: float,
) -> float:
    """Computes terminal slab storage credit `V_term(T_floor(H))` [ct]."""
    return lambda_term_ct_kwh_th * (c_floor_wh_k * 0.001) * (t_floor_end_c - t_ref_c)


def air_ceiling_c(
    t_warm_anchor_c: float,
    max_overshoot_c: float = MAX_AIR_OVERSHOOT_C,
) -> float:
    """Returns hard per-slot air ceiling `min(25.5, t_warm_anchor + max_overshoot)`."""
    unclamped_ceiling_c = t_warm_anchor_c + max(0.0, float(max_overshoot_c))
    if unclamped_ceiling_c > T_AIR_ABS_MAX_C:
        return T_AIR_ABS_MAX_C
    return unclamped_ceiling_c


def check_guardrails_step(  # noqa: PLR0913
    t_air_c: float,
    t_surf_c: float,
    t_surf_before_c: float,
    t_warm_anchor_c: float,
    *,
    wp_active: bool,
    slot_index: int,
    remaining_min_run_slots: int,
    max_surface_temp_c: float = 27.0,
    max_air_overshoot_c: float = MAX_AIR_OVERSHOOT_C,
    base_t_air_c: float | None = None,
    base_t_surf_c: float | None = None,
    air_max_passive_c: float | None = None,
) -> tuple[bool, bool]:
    """Checks hard PVC (`<= 27.0 °C`) and baseline-relaxed air ceiling.

    When the passive no-heating baseline already exceeds nominal PVC or air
    limits (e.g., strong solar gain or a warm initial slab), passive ceilings
    are relaxed to `max(nominal_limit, baseline + 0.02 °C)` so non-worsening
    schedules stay feasible within float/ZOH rounding while active heating is
    still barred from pushing temperatures any higher.
    """
    hard_air_ceiling_c = air_ceiling_c(t_warm_anchor_c, max_air_overshoot_c)
    pvc_violated = wp_active and (
        t_surf_c > max_surface_temp_c or t_surf_before_c > max_surface_temp_c
    )
    air_violated = (
        wp_active
        and slot_index >= remaining_min_run_slots
        and t_air_c > hard_air_ceiling_c
    )

    if base_t_surf_c is not None:
        relaxed_surface_ceiling_c = base_t_surf_c + BASELINE_RELAX_TOL_C
        if relaxed_surface_ceiling_c > max_surface_temp_c:
            effective_surface_limit_c = relaxed_surface_ceiling_c
        else:
            effective_surface_limit_c = max_surface_temp_c
        if t_surf_c > effective_surface_limit_c:
            pvc_violated = True

    if base_t_air_c is not None:
        if air_max_passive_c is None:
            passive_air_ceiling_c = hard_air_ceiling_c
        else:
            passive_air_ceiling_c = air_max_passive_c
        relaxed_air_ceiling_c = base_t_air_c + BASELINE_RELAX_TOL_C
        if relaxed_air_ceiling_c > passive_air_ceiling_c:
            effective_air_limit_c = relaxed_air_ceiling_c
        else:
            effective_air_limit_c = passive_air_ceiling_c
        if t_air_c > effective_air_limit_c:
            air_violated = True

    return pvc_violated, air_violated


def clip_planner_initial_state(
    snap: contracts.ZoneSnapshot,
    *,
    d_min_w: float = D_EST_INIT_MIN_W,
    d_max_w: float = D_EST_INIT_MAX_W,
) -> contracts.ThermalState:
    """Clamps `d_est_w` to `[-250, +350] W` (or `0 W` on open-window guard)."""
    thermal_state = snap.state
    if snap.open_window_active or not math.isfinite(thermal_state.d_est_w):
        clipped_disturbance_w = 0.0
    else:
        clipped_disturbance_w = max(
            float(d_min_w),
            min(float(d_max_w), float(thermal_state.d_est_w)),
        )
    if clipped_disturbance_w == thermal_state.d_est_w:
        return thermal_state
    return contracts.ThermalState(
        t_air_c=thermal_state.t_air_c,
        t_floor_c=thermal_state.t_floor_c,
        d_est_w=clipped_disturbance_w,
    )


def compute_floor_equilibrium_temp_c(
    t_air_c: float,
    params: contracts.ZoneParameters,
) -> float:
    """Computes stationary slab equilibrium `T_floor,eq(T_air)` incl. `H_up`."""
    net_heat_loss_w = (
        params.h_loss_w_k * (t_air_c - BATTERY_T_OUT_REF_C)
        + params.h_up_w_k * (t_air_c - BATTERY_T_UP_REF_C)
        - BATTERY_Q_INT_REF_W
    )
    positive_heat_loss_w = max(0.0, net_heat_loss_w)
    return t_air_c + (params.r_fh_k_kw * 0.001) * positive_heat_loss_w


def compute_battery_charge_telemetry(
    twin: contracts.ThermalTwinProtocol,
    horizon_exog: Sequence[contracts.ExogenousStepInput],
    t_comfort_day_c: float,
    options: UserPlannerOptions | None = None,
    *,
    initial_state: contracts.ThermalState | None = None,
    dt_s: float = float(DT_PLAN_S),
) -> BatteryChargeTelemetry:
    """Computes BetonBatterij slab `SoC%` telemetry (called once after winner)."""
    planner_options = options if options is not None else UserPlannerOptions()
    wk_flex_margin_c = planner_options.zone_flex_margin_c(zones.ZoneKey.WK)

    wk_snapshot = twin.get_zone_snapshot("wk")
    params = wk_snapshot.params
    thermal_state = initial_state if initial_state is not None else wk_snapshot.state

    day_comfort_temp_c = float(t_comfort_day_c)
    # Empty horizon () reads only gamma_surface without compiling forecast steps.
    gamma_surface = twin.compile_horizon_stepper("wk", (), dt_s=dt_s).gamma_surface

    floor_empty_temp_c = compute_floor_equilibrium_temp_c(
        day_comfort_temp_c - BATTERY_EMPTY_OFFSET_C,
        params,
    )
    floor_max_air_temp_c = (
        compute_floor_equilibrium_temp_c(
            air_ceiling_c(day_comfort_temp_c, wk_flex_margin_c),
            params,
        )
        + BATTERY_DT_DYN_C
    )
    floor_max_pvc_temp_c = day_comfort_temp_c + (
        planner_options.max_surface_temp_c - day_comfort_temp_c
    ) / max(1e-6, gamma_surface)
    floor_max_effective_temp_c = min(floor_max_pvc_temp_c, floor_max_air_temp_c)

    usable_temp_band_k = max(
        BATTERY_MIN_BAND_K,
        floor_max_effective_temp_c - floor_empty_temp_c,
    )
    floor_capacity_kwh_k = params.c_floor_wh_k * 0.001
    floor_temp_now_c = float(thermal_state.t_floor_c)
    coast_estimate = twin.estimate_coast_duration(
        "wk",
        day_comfort_temp_c - BATTERY_EMPTY_OFFSET_C,
        horizon_exog,
        initial_state=thermal_state,
        dt_s=dt_s,
    )
    step_duration_min = max(1, round(float(dt_s) / 60.0))
    soc_fraction = max(
        0.0,
        min(1.0, (floor_temp_now_c - floor_empty_temp_c) / usable_temp_band_k),
    )
    coast_horizon_capped = (
        bool(horizon_exog)
        and coast_estimate.coast_duration_min >= len(horizon_exog) * step_duration_min
    )
    return BatteryChargeTelemetry(
        soc_pct=soc_fraction * 100.0,
        usable_kwh=floor_capacity_kwh_k
        * max(0.0, floor_temp_now_c - floor_empty_temp_c),
        max_usable_kwh=floor_capacity_kwh_k * usable_temp_band_k,
        t_floor_now_c=floor_temp_now_c,
        t_floor_empty_eff_c=floor_empty_temp_c,
        t_floor_max_eff_c=floor_max_effective_temp_c,
        t_floor_max_pvc_c=floor_max_pvc_temp_c,
        gamma_surf_wk=gamma_surface,
        coast_hours=round(coast_estimate.coast_duration_min / 60.0, 2),
        coast_horizon_capped=coast_horizon_capped,
        peak_coast_t_air_c=coast_estimate.peak_t_air_overshoot_c,
    )
