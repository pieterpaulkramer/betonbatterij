"""Unit & regression tests for `planner_objective.py` and `block_evaluator.py`.

Covers:
1. `planner_objective.py`:
   - Choice I C0 continuity & strict COP monotonicity for BOTH CV (`cop_ref=4.0`)
     and DHW (`cop_ref=2.0`), plus exact Table §2.4 checks.
   - Fix P1-2: no `LAMBDA_TERM_MIN=2.0` arbitrage at low positive EPEX (`0.03 €/kWh`).
   - R9 `compute_battery_charge_telemetry` (`21.55..25.01 °C = 27.70 kWh`,
     open-window `T_air`-dip invariance) & `clip_planner_initial_state`.
2. `block_evaluator.py` on `PlanRequest` + `CompiledPlanContext`:
   - Fix P1-1: flat-price (`has_live_epex_prices=False`: `OptimizationGoal.KWH`
     / EPEX outage) horizons anchor `J_warm` on daytime target, not `17.5 °C`,
     with KWH price invariance and live COP optimization.
   - Fix P1-3a: exact First-Law `0.0 Wh` phantom energy at `9000 W` cap (both
     buffer-fill cap & `e_bg > e_avail` floor scaling) + max 30m buffer harvest.
   - Fix P1-3b: `r_run == 0` smooth 1/2/3-quarter continuations (`active_cv_t_sup_c`).
   - Fix P1-5b: `wk_boost_active=True` starts immediately at `k=0` with
     hysteresis bypass.
   - `22:00` coasting + `03:00` wind-surplus precharging, dry high-COP afternoon
     vs foggy defrost night, Passive Solar Veto, *Trui aan* (`10`) vs *Strak* (`50`).
   - Safety guardrails: hard PVC `<= 27.0 °C`, B5 cooking peak during min-run
     (plus `VEILIGE_HOLD` fallback), and `< 15.0 °C` lexicographic emergency recovery.
   - R8 T-CAP min-sink filter & dynamic `gang` flow scaling, hardware timing,
     `Room XOR Tank` (`dhw_reserved_slots`), hysteresis, `Zomer`, `Afwezig`
     vacation preheat, B3 per-slot warm anchors, `CompiledPlanContext` reuse,
     `< 1e-11 °C` ZOH exactness, PC speed `< 40 ms`, and AST purity.
"""

from __future__ import annotations

import ast
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from custom_components.betonbatterij.domain import (
    block_evaluator,
    contracts,
    forecast_bridge,
    planner_objective,
    priors,
    schedule_projection,
    time_utils,
    zones,
)
from custom_components.betonbatterij.domain import engine as engine_mod
from custom_components.betonbatterij.domain import layer2_contracts as l2

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_epoch(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    """Builds a UTC epoch timestamp [s]."""
    return int(datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp())


def _make_engine(
    *,
    t_air_c: float = 19.5,
    t_floor_c: float = 22.0,
    d_est_w: float = 0.0,
    open_window: bool = False,
    flow_rates_l_min: dict[str, float] | None = None,
    params_wk: contracts.ZoneParameters | None = None,
) -> engine_mod.DigitalTwinEngine:
    """Creates a clean `DigitalTwinEngine` seeded at a deterministic state."""
    eng = engine_mod.DigitalTwinEngine(
        params_wk=params_wk or priors.DAY1_PRIORS_WK,
        flow_rates_l_min=flow_rates_l_min,
    )
    eng.estimator_wk.state = contracts.ThermalState(
        t_air_c=float(t_air_c),
        t_floor_c=float(t_floor_c),
        d_est_w=float(d_est_w),
    )
    eng.estimator_wk.initialized = True
    eng.estimator_wk.open_window_active = bool(open_window)
    eng.hydraulics.t_floor_proxy_c["gang"] = float(t_floor_c)
    eng._refresh_cached_snapshots()
    return eng


def _make_mode(
    effective: l2.SystemMode = l2.SystemMode.SLIM,
    *,
    configured: l2.SystemMode | None = None,
    cooling_active: bool = False,
) -> l2.EffectiveModeSnapshot:
    """Builds an `EffectiveModeSnapshot`."""
    reason = (
        l2.ReasonCode.WP_COOLING
        if cooling_active
        else l2.ReasonCode.SUMMER
        if effective is l2.SystemMode.ZOMER
        else l2.ReasonCode.AWAY
        if effective is l2.SystemMode.AFWEZIG
        else l2.ReasonCode.EPEX_CHARGING
    )
    return l2.EffectiveModeSnapshot(
        configured_mode=configured or effective,
        effective_mode=effective,
        cooling_active=cooling_active,
        manual_summer_lock=False,
        reason=reason,
    )


def _make_request(
    twin: contracts.ThermalTwinProtocol,
    *,
    t0_utc: int,
    n_slots: int,
    epex: Sequence[float] | float = 0.10,
    t_out: Sequence[float] | float = 5.0,
    rh: Sequence[float] | float = 80.0,
    v_wind_ms: float = 3.0,
    pv: Sequence[float] | float = 0.0,
    t_set: Sequence[float] | float = 19.5,
    t_warm: Sequence[float] | float | None = None,
    t_comfort_day_c: float = 19.5,
    vacation_preheat_slots: Sequence[bool] | None = None,
    wk_boost_active: bool = False,
    wk_heating_blocked: Sequence[bool] | None = None,
    mode: l2.EffectiveModeSnapshot | None = None,
    has_live_epex_prices: bool = True,
    quality: l2.ForecastQuality = l2.ForecastQuality.FULL,
    comfort_value: float = 25.0,
    options: l2.UserPlannerOptions | None = None,
    t_buf_top_cal_c: float | None = None,
    remaining_min_run_slots: int = 0,
    remaining_min_off_slots: int = 0,
    dhw_reserved_slots: frozenset[int] = frozenset(),
    previous_plan: l2.DayPlan | None = None,
    bypass_hysteresis: bool = False,
    active_cv_t_sup_c: int | None = None,
) -> l2.PlanRequest:
    """Builds a complete typed `PlanRequest` with real `forecast_bridge` exog."""
    fslots = tuple(
        l2.ForecastSlot(
            ts_utc=t0_utc + k * l2.DT_PLAN_S,
            p_kaal_eur_kwh=float(epex[k])
            if isinstance(epex, Sequence)
            else float(epex),
            t_out_c=float(t_out[k]) if isinstance(t_out, Sequence) else float(t_out),
            v_wind_ms=v_wind_ms,
            rh_out_pct=float(rh[k]) if isinstance(rh, Sequence) else float(rh),
            rh_source="forecast",
            p_pv_forecast_w=float(pv[k]) if isinstance(pv, Sequence) else float(pv),
            solar_source="forecast_solar",
            cloud_cover_frac=0.5,
        )
        for k in range(n_slots)
    )
    horizon = l2.HorizonForecast(
        t0_utc=t0_utc,
        slots=fslots,
        quality=quality,
        epex_resolution="quarter",
        covers_tomorrow=n_slots >= 64,
        has_live_epex_prices=has_live_epex_prices,
    )
    exog_wk, _ = forecast_bridge.project_horizon_exogenous(horizon, twin)
    t_set_t = (
        tuple(float(x) for x in t_set[:n_slots])
        if isinstance(t_set, Sequence)
        else (float(t_set),) * n_slots
    )
    if t_warm is None:
        t_warm_t = (float(t_comfort_day_c),) * n_slots
    elif isinstance(t_warm, Sequence):
        t_warm_t = tuple(float(x) for x in t_warm[:n_slots])
    else:
        t_warm_t = (float(t_warm),) * n_slots
    vac_t = (
        tuple(bool(v) for v in vacation_preheat_slots[:n_slots])
        if vacation_preheat_slots is not None
        else (False,) * n_slots
    )
    wk_sched = l2.WkHorizonSchedule(
        t_set_c=t_set_t,
        t_warm_anchor_c=t_warm_t,
        vacation_preheat_slots=vac_t,
        t_comfort_day_c=float(t_comfort_day_c),
        wk_boost_active=wk_boost_active,
        wk_heating_blocked=(
            tuple(bool(v) for v in wk_heating_blocked[:n_slots])
            if wk_heating_blocked is not None
            else ()
        ),
    )
    return l2.PlanRequest(
        horizon=horizon,
        exog_wk=exog_wk,
        wk_schedule=wk_sched,
        mode=mode or _make_mode(l2.SystemMode.SLIM),
        comfort_value_ct_per_c2h=comfort_value,
        options=options or l2.UserPlannerOptions(),
        t_buf_top_cal_c=t_buf_top_cal_c,
        remaining_min_run_slots=remaining_min_run_slots,
        remaining_min_off_slots=remaining_min_off_slots,
        dhw_reserved_slots=dhw_reserved_slots,
        previous_plan=previous_plan,
        bypass_hysteresis=bypass_hysteresis,
        active_cv_t_sup_c=active_cv_t_sup_c,
    )


# ============================================================================
# 1. planner_objective.py: Choice I (CV & DHW), P1-2 & R9 Battery SoC%
# ============================================================================


def test_choice_i_c0_continuity_and_cop_monotonicity_cv_and_dhw() -> None:
    """Choice I is C0 at p=0/-0.15 and COP-monotone for CV (4.0) & DHW (2.0)."""
    cops = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0)
    prices = (-0.50, -0.30, -0.15, -0.05, 0.00, 0.05, 0.25, 0.30)

    for cop_ref in (planner_objective.COP_REF_CV, planner_objective.COP_REF_DHW):
        for p in prices:
            costs = [
                planner_objective.compute_energy_cost_ct(
                    p, e_th_kwh=1.0, cop=c, dt_h=0.25, p_aux_w=15.0, cop_ref=cop_ref
                )
                for c in cops
            ]
            effs = [
                planner_objective.effective_heat_price_ct_kwh(p, c, cop_ref=cop_ref)
                for c in cops
            ]
            assert all(costs[i + 1] < costs[i] for i in range(len(costs) - 1))
            assert all(effs[i + 1] < effs[i] for i in range(len(effs) - 1))

        # C0 continuity at p=0 and p=-p_cap (-0.15) & non-decreasing in price.
        for cop in (2.0, 3.5, 4.5):
            prev = -1e18
            for step in range(-200, 201, 5):
                val = planner_objective.compute_energy_cost_ct(
                    step * 0.001, 1.0, cop, cop_ref=cop_ref
                )
                assert val >= prev - 1e-12
                prev = val
            for knot in (0.0, -planner_objective.P_CAP_NEG_EUR_KWH):
                left = planner_objective.compute_energy_cost_ct(
                    knot - 1e-6, 1.0, cop, cop_ref=cop_ref
                )
                mid = planner_objective.compute_energy_cost_ct(
                    knot, 1.0, cop, cop_ref=cop_ref
                )
                right = planner_objective.compute_energy_cost_ct(
                    knot + 1e-6, 1.0, cop, cop_ref=cop_ref
                )
                assert abs(left - mid) < 1e-3
                assert abs(right - mid) < 1e-3
            assert planner_objective.compute_energy_cost_ct(
                0.005, 1.0, cop, cop_ref=cop_ref
            ) > planner_objective.compute_energy_cost_ct(0.0, 1.0, cop, cop_ref=cop_ref)

    # Exact verification against Table §2.4 (CV, e_th=1.0 kWh, p_aux=15 W, < 0.01 ct).
    expected_table = {
        (-0.30, 2.5): -3.14,
        (-0.30, 3.5): -3.32,
        (-0.30, 4.5): -3.41,
        (-0.05, 2.5): -0.64,
        (-0.05, 3.5): -0.82,
        (-0.05, 4.5): -0.91,
        (0.00, 2.5): 0.61,
        (0.00, 3.5): 0.43,
        (0.00, 4.5): 0.34,
        (0.05, 2.5): 2.62,
        (0.05, 3.5): 1.88,
        (0.05, 4.5): 1.47,
        (0.25, 2.5): 10.70,
        (0.25, 3.5): 7.67,
        (0.25, 4.5): 5.99,
    }
    for (p, cop), exp_ct in expected_table.items():
        got = planner_objective.compute_energy_cost_ct(
            p, e_th_kwh=1.0, cop=cop, dt_h=0.25, p_aux_w=15.0
        )
        assert got == pytest.approx(exp_ct, abs=0.01)


def test_p1_2_no_lambda_term_min_arbitrage_at_low_positive_epex() -> None:
    """P1-2: `lambda_term` stays strictly below marginal heat cost at `0.03 €/kWh`."""
    assert not hasattr(planner_objective, "LAMBDA_TERM_MIN_CT_KWH")

    # Flat low positive EPEX 0.03 €/kWh @ COP 4.5 -> marginal = 1.0 ct/kWh_th.
    # lambda_term = 0.85 * 1.0 = 0.85 ct/kWh_th (NOT floored to 2.0!).
    lam_low = planner_objective.compute_lambda_term_ct_kwh_th([0.03] * 48, [4.5] * 48)
    assert lam_low == pytest.approx(0.85, abs=1e-9)
    assert lam_low < planner_objective.effective_heat_price_ct_kwh(0.03, 4.5)

    # All non-positive prices -> 0.0; extreme high prices -> capped at 12.0.
    assert (
        planner_objective.compute_lambda_term_ct_kwh_th([-0.05, 0.0], [4.0, 4.0]) == 0.0
    )
    assert planner_objective.compute_lambda_term_ct_kwh_th(
        [0.80], [3.0]
    ) == pytest.approx(12.0)

    # End-to-end no-arbitrage check: idle night (`t_set=17.5`) on flat 0.03 €/kWh
    # plans ZERO blocks (`lambda_term < marginal`, no `LAMBDA_TERM_MIN=2.0` arbitrage!).
    t0 = _utc_epoch(2026, 1, 29, 8, 0)
    eng = _make_engine(t_air_c=19.5, t_floor_c=22.0)
    req = _make_request(eng, t0_utc=t0, n_slots=48, epex=0.03, t_out=5.0, t_set=17.5)
    plan_flat_low = block_evaluator.BlockEvaluator(enable_terminal_value=True).plan(
        eng, req
    )
    assert plan_flat_low.objective.lambda_term_ct_kwh_th < 1.0
    assert all(not s.wp_active for s in plan_flat_low.slots)

    # Midday valley (0.04 vs 0.18): J3 (terminal value ON) retains warmer end slab.
    eng_v = _make_engine(t_air_c=19.3, t_floor_c=21.8)
    req_v = _make_request(
        eng_v,
        t0_utc=t0,
        n_slots=48,
        epex=[0.18] * 16 + [0.04] * 12 + [0.18] * 20,
        t_out=4.0,
    )
    plan_j1 = block_evaluator.BlockEvaluator(enable_terminal_value=False).plan(
        eng_v, req_v
    )
    plan_j3 = block_evaluator.BlockEvaluator(enable_terminal_value=True).plan(
        eng_v, req_v
    )
    assert plan_j3.slots[-1].predicted_t_floor_c > plan_j1.slots[-1].predicted_t_floor_c


def test_r9_battery_charge_telemetry_2155_to_2501_and_open_window_invariance() -> None:
    """R9: `21.55..25.01 °C = 27.70 kWh`, 0% T_air-dip sensitivity & d_init clip."""
    t0 = _utc_epoch(2026, 2, 5, 0, 0)
    eng = _make_engine(t_air_c=19.5, t_floor_c=25.01, d_est_w=900.0)
    req = _make_request(eng, t0_utc=t0, n_slots=96, t_out=5.0)

    tel_full = planner_objective.compute_battery_charge_telemetry(
        eng, req.exog_wk, t_comfort_day_c=19.5
    )
    assert tel_full.t_floor_empty_eff_c == pytest.approx(21.55, abs=0.02)
    assert tel_full.t_floor_max_eff_c == pytest.approx(25.01, abs=0.02)
    assert tel_full.t_floor_max_pvc_c == pytest.approx(30.03, abs=0.02)
    assert tel_full.max_usable_kwh == pytest.approx(27.70, abs=0.1)
    assert tel_full.soc_pct == pytest.approx(100.0, abs=0.1)
    assert tel_full.usable_kwh == pytest.approx(27.70, abs=0.1)

    tel_mid = planner_objective.compute_battery_charge_telemetry(
        eng,
        req.exog_wk,
        t_comfort_day_c=19.5,
        initial_state=contracts.ThermalState(19.5, 23.30, 0.0),
    )
    tel_dip = planner_objective.compute_battery_charge_telemetry(
        eng,
        req.exog_wk,
        t_comfort_day_c=19.5,
        initial_state=contracts.ThermalState(16.5, 23.30, 0.0),
    )
    tel_empty = planner_objective.compute_battery_charge_telemetry(
        eng,
        req.exog_wk,
        t_comfort_day_c=19.5,
        initial_state=contracts.ThermalState(19.0, 21.548, 0.0),
    )
    assert tel_mid.soc_pct == pytest.approx(50.6, abs=0.2)
    assert tel_empty.soc_pct == pytest.approx(0.0, abs=0.05)
    # Open-window sudden T_air drop (19.5 -> 16.5 °C) changes SoC% by exact 0.0%.
    assert tel_dip.soc_pct == pytest.approx(tel_mid.soc_pct, abs=1e-12)
    assert tel_dip.usable_kwh == pytest.approx(tel_mid.usable_kwh, abs=1e-12)

    assert planner_objective.clip_planner_initial_state(
        eng.get_zone_snapshot("wk")
    ).d_est_w == pytest.approx(350.0)

    # Direct `compute_comfort_costs_ct` check using renamed `comfort_value_ct_per_c2h`.
    cold_ct, warm_ct = planner_objective.compute_comfort_costs_ct(
        t_air_c=18.5,
        t_set_c=19.5,
        t_warm_anchor_c=19.5,
        comfort_value_ct_per_c2h=25.0,
        dt_h=0.25,
    )
    assert cold_ct == pytest.approx(6.25)
    assert warm_ct == pytest.approx(0.0)
    cold_w, warm_w = planner_objective.compute_comfort_costs_ct(
        t_air_c=20.8,
        t_set_c=19.5,
        t_warm_anchor_c=19.5,
        comfort_value_ct_per_c2h=25.0,
        dt_h=0.25,
    )
    assert cold_w == pytest.approx(0.0)
    assert warm_w == pytest.approx(0.20 * 25.0 * 1.0 * 1.0 * 0.25)


# ============================================================================
# 2. Fase-2 P1 Regressions: P1-1, P1-3a, P1-3b, P1-5b
# ============================================================================


def test_p1_1_flat_price_kwh_and_epex_fallback_anchor_j_warm_on_daytime_target() -> (
    None
):
    """P1-1: Flat-price KWH / EPEX fallback anchor `J_warm` on daytime target."""
    n = 48
    t0 = _utc_epoch(2026, 2, 4, 0, 0)
    t_set = [17.5] * 24 + [19.5] * 24
    t_warm_day = [19.5] * n

    # Warm slab overnight (19.4 °C air > 17.5 + 0.3): must have ZERO warm penalty!
    eng_warm = _make_engine(t_air_c=19.4, t_floor_c=22.4)
    ev = block_evaluator.BlockEvaluator()
    req_warm = _make_request(
        eng_warm,
        t0_utc=t0,
        n_slots=n,
        epex=planner_objective.FLAT_REF_PRICE_EUR_KWH,
        t_out=4.0,
        t_set=t_set,
        t_warm=t_warm_day,
        mode=_make_mode(l2.SystemMode.SLIM),
        has_live_epex_prices=False,
        quality=l2.ForecastQuality.FALLBACK,
    )
    plan_warm = ev.plan(eng_warm, req_warm)
    assert plan_warm.objective.feasible is True
    assert plan_warm.objective.warm_ct == pytest.approx(0.0, abs=1e-9)

    # KWH & EPEX-outage price invariance via `forecast_bridge.build_horizon_forecast`:
    # opposite EPEX caches (KWH goal) and empty EPEX cache (EPEX outage) normalize
    # to flat 0.10 €/kWh with live weather and produce identical plans.
    eng_cool = _make_engine(t_air_c=18.5, t_floor_c=20.8)
    base_cache = l2.ForecastCacheSnapshot(
        weather_anchors=tuple(
            l2.WeatherAnchor(
                ts_utc=t0 + h * 3600,
                t_out_c=3.0,
                v_wind_ms=3.0,
                rh_pct=80.0,
                rh_source="forecast",
                cloud_cover_frac=0.5,
                condition="cloudy",
            )
            for h in range(12)
        ),
        weather_fetched_utc=t0,
    )
    epex_a = {t0 + k * l2.DT_PLAN_S: (-0.05 if k < 24 else 0.35) for k in range(n)}
    epex_b = {t0 + k * l2.DT_PLAN_S: (0.35 if k < 24 else -0.05) for k in range(n)}

    hf_kwh_a = forecast_bridge.build_horizon_forecast(
        replace(base_cache, epex_prices_eur_kwh=epex_a),
        now_utc=t0,
        optimization_goal=l2.OptimizationGoal.KWH,
    )
    hf_kwh_b = forecast_bridge.build_horizon_forecast(
        replace(base_cache, epex_prices_eur_kwh=epex_b),
        now_utc=t0,
        optimization_goal=l2.OptimizationGoal.KWH,
    )
    hf_epex_fb = forecast_bridge.build_horizon_forecast(
        base_cache, now_utc=t0, optimization_goal=l2.OptimizationGoal.EPEX
    )
    assert len(hf_kwh_a.slots) == len(hf_kwh_b.slots) == len(hf_epex_fb.slots) == n
    assert hf_kwh_a.has_live_epex_prices is False
    assert hf_epex_fb.quality is l2.ForecastQuality.FALLBACK
    assert hf_epex_fb.has_live_epex_prices is False

    wk_sched = l2.WkHorizonSchedule(
        t_set_c=tuple(t_set),
        t_warm_anchor_c=tuple(t_warm_day),
        vacation_preheat_slots=(False,) * n,
        t_comfort_day_c=19.5,
    )

    def _plan_for(hf: l2.HorizonForecast) -> l2.DayPlan:
        exog_wk, _ = forecast_bridge.project_horizon_exogenous(hf, eng_cool)
        return ev.plan(
            eng_cool,
            l2.PlanRequest(
                horizon=hf,
                exog_wk=exog_wk,
                wk_schedule=wk_sched,
                mode=_make_mode(l2.SystemMode.SLIM),
                comfort_value_ct_per_c2h=25.0,
                options=l2.UserPlannerOptions(),
            ),
        )

    plan_a, plan_b, plan_fb = (
        _plan_for(hf_kwh_a),
        _plan_for(hf_kwh_b),
        _plan_for(hf_epex_fb),
    )
    sig_a = [(s.wp_active, s.t_sup_c) for s in plan_a.slots]
    assert [(s.wp_active, s.t_sup_c) for s in plan_b.slots] == sig_a
    assert [(s.wp_active, s.t_sup_c) for s in plan_fb.slots] == sig_a
    assert len(plan_a.blocks) >= 1
    assert all(b.n_slots >= 4 for b in plan_a.blocks)


def test_p1_2_kwh_and_epex_fallback_nighttime_preheat_via_schedule_projection() -> None:
    """P1-2: Flat-price night preheat via `build_wk_horizon_schedule`."""
    # Start at 01:00 local CET (00:00 UTC) with wk schedule active 07:00-23:00 (19.5 °C)
    # and inactive 23:00-07:00 (17.5 °C).
    t0 = time_utils.local_wall_to_utc(2026, 2, 4, 1, 0)
    n = 48  # 01:00..12:45 local CET (slots 0..23 night, 24..47 day)
    wk_weekly = l2.WeeklySchedule(
        days={d: (l2.TimeBlock(420, 1380),) for d in range(7)}
    )
    schedules = {"schedule.woonkamer": wk_weekly}
    eng = _make_engine(t_air_c=19.0, t_floor_c=21.2)
    live_wk = {
        zones.ZoneKey.WK: l2.ZoneLiveState(
            zone_key=zones.ZoneKey.WK,
            t_air_c=19.0,
            sensor_stale=False,
            manifold_offline=False,
            valve_open=False,
        )
    }
    fslots = tuple(
        l2.ForecastSlot(
            ts_utc=t0 + k * l2.DT_PLAN_S,
            p_kaal_eur_kwh=0.10,
            t_out_c=1.0,
            v_wind_ms=3.0,
            rh_out_pct=80.0,
            rh_source="forecast",
            p_pv_forecast_w=0.0,
            solar_source="forecast_solar",
            cloud_cover_frac=0.5,
        )
        for k in range(n)
    )
    ev = block_evaluator.BlockEvaluator()
    mode = _make_mode(l2.SystemMode.SLIM)
    opts = l2.UserPlannerOptions(optimization_goal=l2.OptimizationGoal.KWH)
    horizon = l2.HorizonForecast(
        t0_utc=t0,
        slots=fslots,
        quality=l2.ForecastQuality.FULL,
        epex_resolution="quarter",
        covers_tomorrow=False,
        has_live_epex_prices=False,
    )
    exog_wk, _ = forecast_bridge.project_horizon_exogenous(horizon, eng)
    ctx = schedule_projection.ScheduleContext(
        now_utc=t0,
        mode=mode,
        options=opts,
        live_states=live_wk,
        schedules_by_entity=schedules,
    )
    wk_sched = schedule_projection.build_wk_horizon_schedule(ctx, horizon)

    # Night slots (01:00..06:45) keep t_warm_anchor_c at daytime comfort (19.5 °C).
    assert wk_sched.t_comfort_day_c == pytest.approx(19.5)
    assert all(wk_sched.t_set_c[k] == pytest.approx(17.5) for k in range(24))
    assert all(wk_sched.t_warm_anchor_c[k] == pytest.approx(19.5) for k in range(24))
    assert all(
        planner_objective.air_ceiling_c(wk_sched.t_warm_anchor_c[k])
        == pytest.approx(21.0)
        for k in range(24)
    )

    plan = ev.plan(
        eng,
        l2.PlanRequest(
            horizon=horizon,
            exog_wk=exog_wk,
            wk_schedule=wk_sched,
            mode=mode,
            comfort_value_ct_per_c2h=50.0,
            options=opts,
        ),
    )
    assert plan.objective.feasible is True
    # Morning preheat actively runs BEFORE 07:00 and climbs past the old buggy
    # `17.5 + 1.5 = 19.0 °C` ceiling without being blocked or incurring warm_ct!
    night_active = [plan.slots[k] for k in range(24) if plan.slots[k].wp_active]
    assert len(night_active) >= 4
    assert max(s.predicted_t_air_c for s in night_active) > 19.0
    assert plan.slots[24].predicted_t_air_c > 19.0
    assert plan.objective.warm_ct == pytest.approx(0.0, abs=1e-9)


def test_p1_3a_exact_first_law_9kw_cap_zero_phantom_energy_and_30m_harvest() -> None:
    """P1-3a: exact 9000 W / 2250 Wh First-Law cap (0.0 Wh phantom) + <=30m harvest."""
    t0 = _utc_epoch(2026, 2, 2, 0, 0)
    ev = block_evaluator.BlockEvaluator()

    # (a) Cold buffer start (20 °C -> 34 °C): capped at 2250 Wh, zero phantom heat.
    eng_a = _make_engine(t_air_c=18.0, t_floor_c=20.0)
    opts_34 = l2.UserPlannerOptions(t_sup_min_c=34, t_sup_max_c=34)
    req_a = _make_request(
        eng_a,
        t0_utc=t0,
        n_slots=16,
        epex=[0.01] * 8 + [0.35] * 8,
        t_out=2.0,
        options=opts_34,
        t_buf_top_cal_c=20.0,
    )
    plan_a = ev.plan(eng_a, req_a)
    s0, s1 = plan_a.slots[0], plan_a.slots[1]
    assert s0.wp_active is True
    assert s0.t_sup_c == 34
    assert s1.wp_active is True
    assert s0.e_th_wp_kwh == pytest.approx(2.250, abs=1e-9)
    assert s0.predicted_t_buf_c < 34.0
    assert s1.predicted_t_buf_c > s0.predicted_t_buf_c

    k_map = eng_a.effective_k_hx_by_group_w_k()
    one_fg = (k_map["wk"] + k_map["gang"]) / k_map["wk"]
    total_wp_wh = (s0.e_th_wp_kwh + s1.e_th_wp_kwh) * 1000.0
    accounted_wh = (
        one_fg * (s0.q_fh_wk_w + s1.q_fh_wk_w) * 0.25
        + 2.0 * block_evaluator.Q_BUF_LOSS_W * 0.25
        + block_evaluator.C_BUF_WH_K * (s1.predicted_t_buf_c - 20.0)
    )
    assert total_wp_wh == pytest.approx(accounted_wh, abs=1e-6)

    # (b) Extreme e_bg > e_avail: q_fh scales down, t_buf stays 20.0 (0.0 Wh phantom).
    eng_hi_k = _make_engine(
        t_air_c=18.0,
        t_floor_c=20.0,
        params_wk=replace(priors.DAY1_PRIORS_WK, k_hx_w_k=700.0),
    )
    req_hi = _make_request(
        eng_hi_k,
        t0_utc=t0,
        n_slots=16,
        epex=[0.01] * 8 + [0.35] * 8,
        t_out=2.0,
        options=opts_34,
        t_buf_top_cal_c=20.0,
    )
    plan_hi = ev.plan(eng_hi_k, req_hi)
    sh0 = plan_hi.slots[0]
    k_hi = eng_hi_k.effective_k_hx_by_group_w_k()
    one_fg_hi = (k_hi["wk"] + k_hi["gang"]) / k_hi["wk"]
    assert sh0.wp_active is True
    assert sh0.e_th_wp_kwh == pytest.approx(2.250, abs=1e-9)
    assert sh0.predicted_t_buf_c == pytest.approx(20.0, abs=1e-9)
    assert one_fg_hi * sh0.q_fh_wk_w * 0.25 + 6.25 == pytest.approx(2250.0, abs=1e-6)

    # (c) Post-run buffer harvesting lasts max 2 slots (30 min) and conserves energy.
    eng_c = _make_engine(t_air_c=19.0, t_floor_c=21.2)
    req_c = _make_request(
        eng_c,
        t0_utc=t0,
        n_slots=32,
        epex=[0.01] * 8 + [0.30] * 24,
        t_out=3.0,
        options=l2.UserPlannerOptions(t_sup_min_c=32, t_sup_max_c=32),
        t_buf_top_cal_c=22.0,
    )
    plan_c = ev.plan(eng_c, req_c)
    blk_end = plan_c.blocks[0].end_slot
    harv = [plan_c.slots[k].buffer_harvest_active for k in range(blk_end, blk_end + 4)]
    assert harv[0] is True
    assert sum(harv) <= 2
    assert harv[2] is False
    assert harv[3] is False
    max_stored_wh = block_evaluator.C_BUF_WH_K * max(
        0.0,
        plan_c.slots[blk_end - 1].predicted_t_buf_c
        - (plan_c.slots[blk_end - 1].predicted_t_floor_c + 1.5),
    )
    harvested_bg_wh = sum(
        one_fg * plan_c.slots[k].q_fh_wk_w * 0.25
        for k in range(blk_end, blk_end + 2)
        if plan_c.slots[k].buffer_harvest_active
    )
    assert 0.0 < harvested_bg_wh <= max_stored_wh + 1e-6


def test_p1_3b_r_run_zero_1_2_3_quarter_continuations() -> None:
    """P1-3b: running WP with `r_run == 0` smoothly extends 1/2/3 quarters."""
    t0 = _utc_epoch(2026, 2, 1, 0, 0)
    eng = _make_engine(t_air_c=19.2, t_floor_c=21.8)
    ev = block_evaluator.BlockEvaluator()

    # Two very cheap quarters (k=0, 1) followed by DHW at k=2..5 & expensive spike.
    epex = [-0.08, -0.08] + [0.35] * 30
    dhw = frozenset({2, 3, 4, 5})
    req_cont = _make_request(
        eng,
        t0_utc=t0,
        n_slots=32,
        epex=epex,
        t_out=4.0,
        t_buf_top_cal_c=30.0,
        remaining_min_run_slots=0,
        active_cv_t_sup_c=30,
        dhw_reserved_slots=dhw,
    )
    plan_cont = ev.plan(eng, req_cont)
    assert len(plan_cont.blocks) >= 1
    assert plan_cont.blocks[0].start_slot == 0
    assert plan_cont.blocks[0].n_slots in (1, 2, 3)
    assert plan_cont.blocks[0].end_slot == 2
    assert plan_cont.objective.switch_ct == pytest.approx(0.0)
    assert all(not plan_cont.slots[k].wp_active for k in dhw)

    # Without `active_cv_t_sup_c` (WP currently OFF), a 2-slot block before DHW fails!
    req_off = replace(req_cont, active_cv_t_sup_c=None)
    plan_off = ev.plan(eng, req_off)
    assert plan_off.slots[0].wp_active is False
    assert plan_off.slots[1].wp_active is False


def test_p1_5b_wk_boost_starts_at_k0_with_hysteresis_bypass() -> None:
    """P1-5b: `wk_boost_active=True` starts at `k=0` and bypasses hysteresis."""
    t0 = _utc_epoch(2026, 2, 3, 8, 0)
    eng = _make_engine(t_air_c=19.2, t_floor_c=21.6)
    ev = block_evaluator.BlockEvaluator()
    epex = [0.28] * 12 + [0.02] * 12 + [0.22] * 24

    # Normal plan waits for the cheaper valley at k=12..23 (inactive at k=0).
    req_prev = _make_request(eng, t0_utc=t0, n_slots=48, epex=epex, t_out=5.0)
    prev_plan = ev.plan(eng, req_prev)
    assert prev_plan.slots[0].wp_active is False

    # Activate `wk_boost_active=True` with `previous_plan` & `bypass_hysteresis=False`.
    req_boost = _make_request(
        eng,
        t0_utc=t0,
        n_slots=48,
        epex=epex,
        t_out=5.0,
        t_set=[21.0] * 12 + [19.5] * 36,
        t_warm=[21.0] * 12 + [19.5] * 36,
        wk_boost_active=True,
        previous_plan=prev_plan,
        bypass_hysteresis=False,
    )
    boost_plan = ev.plan(eng, req_boost)
    assert boost_plan.slots[0].wp_active is True
    assert boost_plan.blocks[0].start_slot == 0
    assert boost_plan.hysteresis_kept_previous is False


# ============================================================================
# 3. Behavioral Economics: Coasting, Wind, Defrost, Solar Veto & Comfort
# ============================================================================


def test_2200_coasting_0300_wind_precharge_and_dry_afternoon_beats_foggy_night() -> (
    None
):
    """Verifies 22:00 coasting, 03:00 wind precharge & dry high-COP afternoon."""
    ev = block_evaluator.BlockEvaluator()

    # (a) 22:00 CET (21:00 UTC) coasting + 02:00-06:00 wind surplus (-0.02 €/kWh).
    t0 = _utc_epoch(2026, 1, 20, 21, 0)
    t_set = [19.5] * 4 + [17.5] * 32 + [19.5] * 12
    epex = [0.14] * 4 + [0.12] * 12 + [-0.02] * 16 + [0.25] * 16
    eng = _make_engine(t_air_c=19.1, t_floor_c=21.2)
    plan = ev.plan(
        eng,
        _make_request(eng, t0_utc=t0, n_slots=48, epex=epex, t_out=3.0, t_set=t_set),
    )
    assert all(not plan.slots[k].wp_active for k in range(4))
    assert sum(1 for k in range(16, 32) if plan.slots[k].wp_active) >= 4
    assert 19.0 <= max(plan.slots[k].predicted_t_air_c for k in range(28, 38)) <= 19.85
    assert plan.objective.warm_ct == pytest.approx(0.0, abs=1e-9)

    # (b) Equal negative EPEX (-0.08): dry afternoon (8 °C, 70%) beats fog (0.5 °C).
    epex_f = [0.22] * 48
    t_out_f = [4.0] * 48
    rh_f = [80.0] * 48
    for k in range(4, 12):
        epex_f[k], t_out_f[k], rh_f[k] = -0.08, 0.5, 95.0
    for k in range(28, 36):
        epex_f[k], t_out_f[k], rh_f[k] = -0.08, 8.0, 70.0
    eng_f = _make_engine(t_air_c=19.6, t_floor_c=22.8)
    plan_f = ev.plan(
        eng_f,
        _make_request(
            eng_f,
            t0_utc=_utc_epoch(2026, 1, 15, 2, 0),
            n_slots=48,
            epex=epex_f,
            t_out=t_out_f,
            rh=rh_f,
            t_set=[17.5] * 36 + [19.5] * 12,
        ),
    )
    assert sum(1 for k in range(28, 36) if plan_f.slots[k].wp_active) >= 4
    assert sum(1 for k in range(4, 12) if plan_f.slots[k].wp_active) == 0


def test_passive_solar_veto_and_trui_aan_vs_strak() -> None:
    """Verifies midday Solar Veto and `Trui aan` (10) vs `Strak` (50) comfort slider."""
    ev = block_evaluator.BlockEvaluator()

    # (a) Passive Solar Veto on a cool sunny March day.
    t0_mar = _utc_epoch(2026, 3, 18, 6, 0)
    eng_s = _make_engine(t_air_c=19.2, t_floor_c=21.6)
    epex_mar = [0.06] * 16 + [0.15] * 48
    pv_sun = [4800.0 if 16 <= k < 40 else 0.0 for k in range(64)]
    plan_cloudy = ev.plan(
        eng_s,
        _make_request(
            eng_s, t0_utc=t0_mar, n_slots=64, epex=epex_mar, t_out=4.5, pv=0.0
        ),
    )
    plan_sunny = ev.plan(
        eng_s,
        _make_request(
            eng_s, t0_utc=t0_mar, n_slots=64, epex=epex_mar, t_out=4.5, pv=pv_sun
        ),
    )
    assert sum(s.e_th_wp_kwh for s in plan_sunny.slots) < sum(
        s.e_th_wp_kwh for s in plan_cloudy.slots
    )

    # (b) Trui aan (10) skips extreme 0.50 €/kWh spike while Strak (50) tracks tighter.
    t0_spk = _utc_epoch(2026, 1, 22, 17, 0)
    eng_k = _make_engine(t_air_c=18.8, t_floor_c=20.6)
    epex_spk = [0.50] * 16 + [0.06] * 32
    t_set_spk = [19.5] * 24 + [17.5] * 24
    plan_trui = ev.plan(
        eng_k,
        _make_request(
            eng_k,
            t0_utc=t0_spk,
            n_slots=48,
            epex=epex_spk,
            t_out=0.0,
            t_set=t_set_spk,
            comfort_value=10.0,
        ),
    )
    plan_strak = ev.plan(
        eng_k,
        _make_request(
            eng_k,
            t0_utc=t0_spk,
            n_slots=48,
            epex=epex_spk,
            t_out=0.0,
            t_set=t_set_spk,
            comfort_value=50.0,
        ),
    )
    assert sum(1 for k in range(16) if plan_trui.slots[k].wp_active) == 0
    assert sum(1 for k in range(16) if plan_strak.slots[k].wp_active) > 0
    assert min(plan_strak.slots[k].predicted_t_air_c for k in range(16)) > min(
        plan_trui.slots[k].predicted_t_air_c for k in range(16)
    )


# ============================================================================
# 4. Guardrails: PVC 27 °C, B5 Cooking Peak, < 15 °C Emergency, R8 T-CAP Sink
# ============================================================================


def test_pvc_ceiling_b5_cooking_peak_and_emergency_15c_recovery() -> None:
    """Verifies 27.0 °C PVC ceiling, B5 cooking peak min-run, and <15 °C recovery."""
    ev = block_evaluator.BlockEvaluator()

    # (a) Hard PVC ceiling <= 27.0 °C under extreme negative EPEX & high warm anchor.
    eng_pvc = _make_engine(t_air_c=22.5, t_floor_c=28.2)
    plan_pvc = ev.plan(
        eng_pvc,
        _make_request(
            eng_pvc,
            t0_utc=_utc_epoch(2026, 1, 25, 0, 0),
            n_slots=48,
            epex=-0.30,
            t_out=-4.0,
            t_set=23.5,
            t_warm=24.0,
            t_comfort_day_c=23.5,
        ),
    )
    assert all(
        s.predicted_t_surface_c <= 27.0 + 1e-9 for s in plan_pvc.slots if s.wp_active
    )

    # (b) B5 cooking peak during active min-run (r_run=2): keeps k=0,1 & 03:00 block.
    t0_b5 = _utc_epoch(2026, 1, 26, 17, 0)
    t_set_b5 = [19.5] * 20 + [17.5] * 32 + [19.5] * 12
    epex_b5 = [0.22] * 36 + [-0.03] * 12 + [0.24] * 16
    eng_b5 = _make_engine(t_air_c=21.2, t_floor_c=22.0, d_est_w=1000.0)
    plan_b5 = ev.plan(
        eng_b5,
        _make_request(
            eng_b5,
            t0_utc=t0_b5,
            n_slots=64,
            epex=epex_b5,
            t_out=2.0,
            t_set=t_set_b5,
            remaining_min_run_slots=2,
            active_cv_t_sup_c=30,
        ),
    )
    assert plan_b5.objective.feasible is True
    assert plan_b5.slots[0].wp_active is True
    assert plan_b5.slots[1].wp_active is True
    assert all(not plan_b5.slots[k].wp_active for k in range(2, 6))
    assert sum(1 for k in range(36, 48) if plan_b5.slots[k].wp_active) >= 4

    # (c) Extreme PVC > 27.2 °C during min-run -> infeasible SAFE_HOLD 0-block.
    eng_hot = _make_engine(t_air_c=21.0, t_floor_c=29.85)
    plan_hot = ev.plan(
        eng_hot,
        _make_request(
            eng_hot,
            t0_utc=t0_b5,
            n_slots=64,
            epex=epex_b5,
            t_out=2.0,
            t_set=t_set_b5,
            remaining_min_run_slots=2,
            active_cv_t_sup_c=30,
        ),
    )
    assert plan_hot.objective.feasible is False
    assert plan_hot.objective.infeasible_reason is l2.ReasonCode.SAFE_HOLD
    assert all(not s.wp_active for s in plan_hot.slots)

    # (d) Cold emergency < 15.0 °C heats at k=0 despite high 0.35 €/kWh EPEX.
    eng_em = _make_engine(t_air_c=12.0, t_floor_c=12.5)
    plan_em = ev.plan(
        eng_em,
        _make_request(
            eng_em,
            t0_utc=_utc_epoch(2026, 1, 28, 8, 0),
            n_slots=48,
            epex=0.35,
            t_out=0.0,
        ),
    )
    assert plan_em.objective.emergency_violation_deg_h > 0.0
    assert plan_em.slots[0].wp_active is True
    assert plan_em.slots[0].t_sup_c == 34
    assert plan_em.slots[-1].predicted_t_air_c > 15.5


def test_r8_tcap_min_sink_filter_and_gang_flow_scaling() -> None:
    """R8: T-CAP min-sink rejects low-T_sup short-cycling and scales with gang flow."""
    t0 = _utc_epoch(2026, 2, 6, 8, 0)
    ev = block_evaluator.BlockEvaluator()

    # (a) Flat 0.10, T_floor=22.0, T_out=7.0 -> selects T_sup >= 30.
    eng_a = _make_engine(t_air_c=18.8, t_floor_c=22.0)
    plan_a = ev.plan(
        eng_a, _make_request(eng_a, t0_utc=t0, n_slots=32, epex=0.10, t_out=7.0)
    )
    active_a = [s for s in plan_a.slots if s.wp_active]
    assert len(active_a) >= 4
    min_tsup_a = min(int(s.t_sup_c or 0) for s in active_a)
    assert min_tsup_a >= 30

    # (b) Mild day T_out=12.0, warm slab T_floor=26.2 -> T_sup_min_sink > 34 -> 0-block.
    eng_b = _make_engine(t_air_c=22.0, t_floor_c=26.2)
    plan_b = ev.plan(
        eng_b,
        _make_request(
            eng_b,
            t0_utc=t0,
            n_slots=16,
            epex=-0.05,
            t_out=12.0,
            t_set=22.5,
            t_warm=22.5,
            t_comfort_day_c=22.5,
        ),
    )
    assert all(not s.wp_active for s in plan_b.slots)

    # (c) Same mild day & target with emergency T_air=13.5 < 15.0 -> heating allowed!
    eng_c = _make_engine(t_air_c=13.5, t_floor_c=26.0)
    plan_c = ev.plan(
        eng_c,
        _make_request(
            eng_c,
            t0_utc=t0,
            n_slots=16,
            epex=-0.05,
            t_out=12.0,
            t_set=22.5,
            t_warm=22.5,
            t_comfort_day_c=22.5,
        ),
    )
    assert plan_c.slots[0].wp_active is True

    # (d) Lowering gang flow (2.0 -> 0.5 L/min) dynamically raises minimum T_sup.
    eng_lg = _make_engine(
        t_air_c=18.8, t_floor_c=22.0, flow_rates_l_min={"wk": 5.0, "gang": 0.5}
    )
    plan_lg = ev.plan(
        eng_lg, _make_request(eng_lg, t0_utc=t0, n_slots=32, epex=0.10, t_out=7.0)
    )
    active_lg = [s for s in plan_lg.slots if s.wp_active]
    assert len(active_lg) >= 4
    assert min(int(s.t_sup_c or 0) for s in active_lg) > min_tsup_a


# ============================================================================
# 5. Room XOR Tank, Hysteresis, Vacation/B3, CompiledPlanContext & < 40 ms
# ============================================================================


def test_hardware_timing_room_xor_tank_hysteresis_zomer_and_vacation_b3() -> None:
    """Verifies min-run/min-off, DHW exclusion, hysteresis, Zomer, B3 & Afwezig."""
    ev = block_evaluator.BlockEvaluator()
    t0 = _utc_epoch(2026, 2, 1, 0, 0)
    dhw = frozenset({10, 11, 12, 13})
    epex = [0.02] * 24 + [0.22] * 24 + [0.01] * 16 + [0.20] * 8
    eng = _make_engine(t_air_c=19.0, t_floor_c=21.2)

    # Min-run=2 & Room XOR Tank (`dhw_reserved_slots`).
    plan_run = ev.plan(
        eng,
        _make_request(
            eng,
            t0_utc=t0,
            n_slots=72,
            epex=epex,
            t_out=3.0,
            remaining_min_run_slots=2,
            active_cv_t_sup_c=30,
            dhw_reserved_slots=dhw,
        ),
    )
    assert plan_run.slots[0].wp_active is True
    assert plan_run.slots[1].wp_active is True
    for k in dhw:
        assert plan_run.slots[k].wp_active is False
        assert plan_run.slots[k].dhw_reserved is True
    for i in range(len(plan_run.blocks) - 1):
        assert plan_run.blocks[i + 1].start_slot - plan_run.blocks[i].end_slot >= 2

    # Min-off=1 blocks k=0 and enforces >= 4-slot blocks.
    plan_off = ev.plan(
        eng,
        _make_request(
            eng,
            t0_utc=t0,
            n_slots=72,
            epex=epex,
            t_out=3.0,
            remaining_min_off_slots=1,
            dhw_reserved_slots=dhw,
        ),
    )
    assert plan_off.slots[0].wp_active is False
    assert len(plan_off.blocks) >= 1
    assert all(b.n_slots >= 4 for b in plan_off.blocks)

    # Receding-horizon hysteresis (1.5 ct): holds under noise, switches on big drop.
    epex_h = [0.22] * 8 + [0.040] * 20 + [0.22] * 20
    eng_h = _make_engine(t_air_c=19.6, t_floor_c=22.4)
    p1 = ev.plan(
        eng_h, _make_request(eng_h, t0_utc=t0, n_slots=48, epex=epex_h, t_out=5.0)
    )
    assert len(p1.blocks) == 1
    s1, e1 = p1.blocks[0].start_slot, p1.blocks[0].end_slot
    epex_noise = list(epex_h)
    epex_noise[s1] += 0.004
    epex_noise[e1 if e1 < 28 else s1 - 1] = 0.036
    p_hold = ev.plan(
        eng_h,
        _make_request(
            eng_h, t0_utc=t0, n_slots=48, epex=epex_noise, t_out=5.0, previous_plan=p1
        ),
    )
    p_byp = ev.plan(
        eng_h,
        _make_request(
            eng_h,
            t0_utc=t0,
            n_slots=48,
            epex=epex_noise,
            t_out=5.0,
            previous_plan=p1,
            bypass_hysteresis=True,
        ),
    )
    assert p_hold.hysteresis_kept_previous is True
    assert p_hold.blocks == p1.blocks
    assert p_byp.hysteresis_kept_previous is False
    assert p_byp.blocks != p1.blocks

    epex_big = [0.22] * 28 + [-0.08] * 8 + [0.22] * 12
    p_switch = ev.plan(
        eng_h,
        _make_request(
            eng_h, t0_utc=t0, n_slots=48, epex=epex_big, t_out=5.0, previous_plan=p1
        ),
    )
    assert p_switch.hysteresis_kept_previous is False
    assert p_switch.blocks != p1.blocks

    # Afwezig with vacation_preheat_slots: no away charge, shifts to cheap preheat.
    eng_v = _make_engine(t_air_c=17.4, t_floor_c=19.8)
    vac_mask = [False] * 32 + [True] * 16
    req_vac = _make_request(
        eng_v,
        t0_utc=t0,
        n_slots=48,
        epex=[-0.10] * 32 + [-0.04] * 8 + [0.32] * 8,
        t_out=6.0,
        t_set=[15.5] * 44 + [19.5] * 4,
        t_warm=[15.5] * 32 + [19.5] * 16,
        vacation_preheat_slots=vac_mask,
        mode=_make_mode(l2.SystemMode.AFWEZIG),
    )
    plan_vac = ev.plan(eng_v, req_vac)
    assert all(not plan_vac.slots[k].wp_active for k in range(32))
    assert sum(1 for k in range(32, 40) if plan_vac.slots[k].wp_active) >= 4

    # B3 downward warm anchor (17.0 °C until k=36) blocks preheat on -0.05 EPEX.
    eng_b3 = _make_engine(t_air_c=18.6, t_floor_c=20.0)
    plan_b3 = ev.plan(
        eng_b3,
        _make_request(
            eng_b3,
            t0_utc=t0,
            n_slots=48,
            epex=[-0.05] * 36 + [0.22] * 12,
            t_out=5.0,
            t_set=[17.0] * 36 + [17.5] * 12,
            t_warm=[17.0] * 36 + [19.5] * 12,
        ),
    )
    assert all(
        plan_b3.slots[k].predicted_t_air_c <= 18.5 + 1e-9
        for k in range(36)
        if plan_b3.slots[k].wp_active
    )

    # Zomer mode -> pure 0-block; empty horizon -> safe empty DayPlan.
    plan_z = ev.plan(
        eng,
        _make_request(eng, t0_utc=t0, n_slots=24, mode=_make_mode(l2.SystemMode.ZOMER)),
    )
    assert all(not s.wp_active for s in plan_z.slots)
    assert plan_z.best_block_start_utc is None
    plan_empty = ev.plan(eng, _make_request(eng, t0_utc=t0, n_slots=0))
    assert plan_empty.slots == ()
    assert plan_empty.current_slot is None


def test_compiled_plan_context_zoh_exactness_pc_speed_under_40ms_and_ast_purity() -> (
    None
):
    """Verifies `CompiledPlanContext`, `<1e-11 °C` ZOH, `<40 ms` speed & AST."""
    n = 144
    t0 = _utc_epoch(2026, 2, 5, 0, 0)
    eng = _make_engine(t_air_c=19.2, t_floor_c=22.1, d_est_w=85.0)
    snap = eng.capture_planning_snapshot()
    req = _make_request(
        snap,
        t0_utc=t0,
        n_slots=n,
        epex=[0.04 if (k % 24) < 6 else 0.18 for k in range(n)],
        t_out=5.0,
    )
    ev = block_evaluator.BlockEvaluator()
    assert ev.planner_id == "block_evaluator_v1"
    assert not hasattr(block_evaluator, "BlockEvaluatorPlanner")

    # CompiledPlanContext reuse matches fresh compile bit-for-bit.
    ctx = block_evaluator.compile_plan_context(snap, req)
    plan_fresh = ev.plan(snap, req)
    plan_cached = ev.plan(snap, req, precompiled=ctx)
    assert plan_cached.blocks == plan_fresh.blocks
    assert [(s.wp_active, s.t_sup_c) for s in plan_cached.slots] == [
        (s.wp_active, s.t_sup_c) for s in plan_fresh.slots
    ]

    # Additive objective consistency with `slot_cost_ct`.
    assert sum(s.slot_cost_ct for s in plan_fresh.slots) - (
        plan_fresh.objective.terminal_value_ct
    ) == pytest.approx(plan_fresh.objective.total_ct, abs=1e-9)

    # Full 144-slot PC speed check (< 40 ms warm).
    t_start = time.perf_counter()
    plan_timed = ev.plan(snap, req)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    assert elapsed_ms < 40.0, f"144-slot plan took {elapsed_ms:.1f} ms (>= 40 ms)"
    assert plan_timed.compute_time_ms < 40.0

    # Winner PlanSlots match Layer-1 `simulate_horizon` to < 1e-11 °C!
    ref = snap.simulate_horizon(
        zone="wk",
        exog_forecast=req.exog_wk,
        actuators=[
            contracts.ActuatorStepInput(q_fh_w=s.q_fh_wk_w) for s in plan_timed.slots
        ],
        dt_s=900.0,
    )
    max_diff = max(
        max(
            abs(ps.predicted_t_air_c - rw.state.t_air_c),
            abs(ps.predicted_t_floor_c - rw.state.t_floor_c),
            abs(ps.predicted_t_surface_c - rw.t_surface_est_c),
        )
        for ps, rw in zip(plan_timed.slots, ref, strict=True)
    )
    assert max_diff < 1e-11

    # AST purity: zero HA/numpy/scipy/engine/zoh_kalman/hydraulics/priors/const imports.
    domain_dir = (
        Path(__file__).resolve().parents[1]
        / "custom_components"
        / "betonbatterij"
        / "domain"
    )
    forbidden = {
        "homeassistant",
        "numpy",
        "scipy",
        "house_config",
        "engine",
        "zoh_kalman",
        "hydraulics",
        "priors",
        "const",
    }
    for fname in ("planner_objective.py", "block_evaluator.py"):
        tree = ast.parse((domain_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (set(alias.name.split(".")) & forbidden)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    assert not (set(node.module.split(".")) & forbidden)
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden


def test_rippled_night_trough_pairs_distinct_valleys_and_dodges_morning_peak() -> None:
    """Verifies 4h valley separation finds (night, afternoon) 2-block around peak."""
    eng = _make_engine(t_air_c=19.2, t_floor_c=21.0)
    t0 = _utc_epoch(2026, 1, 13, 0, 0)
    # 96-slot winter horizon: rippled 4h night trough (01:00..05:00 = slots 4..20),
    # 32 ct/kWh morning peak (07:00..11:00 = slots 28..44), midday valley (12:00..16:00
    # = slots 48..64), and expensive evening peak (17:00..21:00 = slots 68..84).
    epex = [0.18] * 96
    for k in range(4, 20):
        epex[k] = 0.04 if k < 10 else (0.052 if k < 14 else 0.046)
    for k in range(28, 44):
        epex[k] = 0.32
    for k in range(48, 64):
        epex[k] = 0.09
    for k in range(68, 84):
        epex[k] = 0.34
    t_set = [17.5] * 28 + [19.5] * 64 + [17.5] * 4
    plan = block_evaluator.BlockEvaluator().plan(
        eng,
        _make_request(
            eng,
            t0_utc=t0,
            n_slots=96,
            epex=epex,
            t_out=2.0,
            t_set=t_set,
            t_warm=[19.5] * 96,
        ),
    )
    assert plan.objective.feasible is True
    assert len(plan.blocks) == 2
    assert plan.blocks[0].start_slot < 20
    assert plan.blocks[1].start_slot >= 44
    peak_active = sum(1 for k in range(28, 44) if plan.slots[k].wp_active)
    assert peak_active <= 4, (
        f"Expected morning peak dodge, got {peak_active}/16 active slots"
    )


def test_h8_away_flat_cop_ref_and_kwh_live_cop_optimization() -> None:
    """H8: Away uses flat `COP_REF_CV`; flat-price SLIM optimizes live COP."""
    t0 = _utc_epoch(2026, 2, 7, 0, 0)
    eng = _make_engine(t_air_c=18.6, t_floor_c=20.8)
    n = 32
    # Strong outdoor weather contrast: cold foggy start vs mild dry finish.
    t_out = [-3.0] * 16 + [12.0] * 16
    rh = [96.0] * 16 + [60.0] * 16
    expected_flat_ct = planner_objective.effective_heat_price_ct_kwh(
        planner_objective.FLAT_REF_PRICE_EUR_KWH,
        planner_objective.COP_REF_CV,
    )
    expected_flat_lambda = planner_objective.compute_lambda_term_ct_kwh_th(
        [planner_objective.FLAT_REF_PRICE_EUR_KWH],
        [planner_objective.COP_REF_CV],
    )

    # 1. Non-vacation AFWEZIG keeps flat COP_REF_CV cost (never preheats an empty
    #    house for COP arbitrage) while preserving live COP display telemetry.
    req_away = _make_request(
        eng,
        t0_utc=t0,
        n_slots=n,
        epex=0.10,
        t_out=t_out,
        rh=rh,
        mode=_make_mode(l2.SystemMode.AFWEZIG),
    )
    ctx_away = block_evaluator.compile_plan_context(eng, req_away)
    assert ctx_away.lambda_term == pytest.approx(expected_flat_lambda, abs=1e-12)
    for slot_costs in ctx_away.c_th_eff:
        assert all(c == pytest.approx(expected_flat_ct, abs=1e-12) for c in slot_costs)
    assert ctx_away.cop_live_28[0] < ctx_away.cop_live_28[-1] - 0.5
    plan_away = block_evaluator.BlockEvaluator().plan(
        eng, req_away, precompiled=ctx_away
    )
    assert (
        plan_away.slots[0].predicted_cop_cv < plan_away.slots[-1].predicted_cop_cv - 0.5
    )

    # 2. In SLIM mode with flat 0.10 €/kWh (`has_live_epex_prices=False`),
    #    `c_th_eff` STILL varies with live COP — cheaper during warmer/drier
    #    hours and strictly cheaper at lower supply temperatures.
    req_flat = _make_request(
        eng,
        t0_utc=t0,
        n_slots=n,
        epex=0.10,
        t_out=t_out,
        rh=rh,
        mode=_make_mode(l2.SystemMode.SLIM),
        has_live_epex_prices=False,
        options=l2.UserPlannerOptions(optimization_goal=l2.OptimizationGoal.KWH),
    )
    ctx_flat = block_evaluator.compile_plan_context(eng, req_flat)
    assert ctx_flat.c_th_eff[0][0] > ctx_flat.c_th_eff[-1][0]
    assert ctx_flat.c_th_eff[0][0] < ctx_flat.c_th_eff[0][-1]
    assert ctx_flat.c_th_eff[-1][0] < ctx_flat.c_th_eff[-1][-1]

    # 3. Behavioral KWH check: flat 0.10 €/kWh with cold foggy night vs warm dry
    #    daytime schedules charging in the warmer high-COP hours and avoids 34 °C!
    eng_kwh = _make_engine(t_air_c=19.6, t_floor_c=22.6)
    req_kwh = _make_request(
        eng_kwh,
        t0_utc=_utc_epoch(2026, 2, 7, 2, 0),
        n_slots=48,
        epex=0.10,
        t_out=[-2.0] * 24 + [11.0] * 16 + [4.0] * 8,
        rh=[95.0] * 24 + [65.0] * 16 + [80.0] * 8,
        t_set=[17.5] * 36 + [19.5] * 12,
        mode=_make_mode(l2.SystemMode.SLIM),
        has_live_epex_prices=False,
        options=l2.UserPlannerOptions(optimization_goal=l2.OptimizationGoal.KWH),
    )
    plan_kwh = block_evaluator.BlockEvaluator().plan(eng_kwh, req_kwh)
    assert plan_kwh.objective.feasible is True
    assert sum(1 for k in range(24) if plan_kwh.slots[k].wp_active) == 0
    assert sum(1 for k in range(24, 40) if plan_kwh.slots[k].wp_active) >= 4
    active_tsups = [
        int(s.t_sup_c) for s in plan_kwh.slots if s.wp_active and s.t_sup_c is not None
    ]
    assert active_tsups
    assert min(active_tsups) < 34


def test_first_law_buffer_temp_tracks_lower_supply_without_phantom_harvest() -> None:
    """First-Law: active `T_sup <= T_buf` sets `next_t_buf = T_sup`."""
    t0 = _utc_epoch(2026, 2, 8, 0, 0)
    eng = _make_engine(t_air_c=18.5, t_floor_c=20.0)
    # Warm buffer (34 °C) with WP forced to run at 28 °C (well under 9 kW cap).
    opts_28 = l2.UserPlannerOptions(t_sup_min_c=28, t_sup_max_c=28)
    req = _make_request(
        eng,
        t0_utc=t0,
        n_slots=16,
        epex=[0.01] * 8 + [0.30] * 8,
        t_out=2.0,
        options=opts_28,
        t_buf_top_cal_c=34.0,
    )
    plan = block_evaluator.BlockEvaluator().plan(eng, req)
    assert len(plan.blocks) >= 1
    first_blk = plan.blocks[0]
    for k in range(first_blk.start_slot, first_blk.end_slot):
        assert plan.slots[k].wp_active is True
        assert plan.slots[k].t_sup_c == 28
        # Buffer must track supply temp (28 °C), NEVER stay pinned at 34 °C!
        assert plan.slots[k].predicted_t_buf_c == pytest.approx(28.0, abs=1e-9)

    # Post-run harvest energy cannot exceed buffer energy stored at 28 °C.
    k_map = eng.effective_k_hx_by_group_w_k()
    one_fg = (k_map["wk"] + k_map["gang"]) / k_map["wk"]
    end_slot = first_blk.end_slot
    if end_slot < len(plan.slots):
        last_active = plan.slots[end_slot - 1]
        max_28c_wh = block_evaluator.C_BUF_WH_K * max(
            0.0, 28.0 - (last_active.predicted_t_floor_c + 1.5)
        )
        harvested_wh = sum(
            one_fg * plan.slots[k].q_fh_wk_w * 0.25
            for k in range(end_slot, min(end_slot + 2, len(plan.slots)))
            if plan.slots[k].buffer_harvest_active
        )
        assert harvested_wh <= max_28c_wh + 1e-6


def test_k3_wk_heating_blocked_prevents_planning_on_blocked_slots() -> None:
    """K3: `wk_heating_blocked` prevents CV blocks on ManualOff/SensorLockout slots."""
    t0 = _utc_epoch(2026, 2, 9, 20, 0)  # 21:00 CET
    ev = block_evaluator.BlockEvaluator()
    eng_cold = _make_engine(t_air_c=14.0, t_floor_c=16.0)

    # First produce a previous plan that heats immediately at k=0..7 on negative EPEX.
    epex = [-0.15] * 8 + [0.05] * 16 + [0.22] * 24
    prev_plan = ev.plan(
        eng_cold,
        _make_request(
            eng_cold,
            t0_utc=t0,
            n_slots=48,
            epex=epex,
            t_out=1.0,
            t_set=19.5,
        ),
    )
    assert prev_plan.slots[0].wp_active is True

    # 1. Partial block (ManualOff until 23:00 = slots 0..7): MUST stay off on 0..7
    #    even with negative EPEX, <15 °C cold air, wk_boost_active, active min-run,
    #    and previous_plan, while still scheduling recovery after slot 8!
    partial_blocked = (True,) * 8 + (False,) * 40
    plan_partial = ev.plan(
        eng_cold,
        _make_request(
            eng_cold,
            t0_utc=t0,
            n_slots=48,
            epex=epex,
            t_out=1.0,
            t_set=[15.5] * 8 + [19.5] * 40,
            t_warm=[15.5] * 8 + [19.5] * 40,
            wk_boost_active=True,
            wk_heating_blocked=partial_blocked,
            remaining_min_run_slots=2,
            active_cv_t_sup_c=30,
            previous_plan=prev_plan,
        ),
    )
    assert all(not plan_partial.slots[k].wp_active for k in range(8))
    assert all(not plan_partial.slots[k].dhw_reserved for k in range(8))
    assert any(plan_partial.slots[k].wp_active for k in range(8, 48))

    # 2. Full-horizon block (SensorLockout / permanent ManualOff): zero blocks.
    plan_full_blocked = ev.plan(
        eng_cold,
        _make_request(
            eng_cold,
            t0_utc=t0,
            n_slots=48,
            epex=-0.15,
            t_out=1.0,
            t_set=15.5,
            t_warm=15.5,
            wk_boost_active=True,
            wk_heating_blocked=(True,) * 48,
            remaining_min_run_slots=2,
            active_cv_t_sup_c=30,
            previous_plan=prev_plan,
        ),
    )
    assert plan_full_blocked.blocks == ()
    assert all(not s.wp_active for s in plan_full_blocked.slots)


def test_context_and_hysteresis_invalidate_on_goal_or_fallback_change() -> None:
    """Compiled context reuse and plan hysteresis break on `has_live_epex_prices`."""
    eng = _make_engine(t_air_c=19.2, t_floor_c=22.4)
    t0 = _utc_epoch(2026, 2, 7, 6, 0)
    ev = block_evaluator.BlockEvaluator()

    req_flat = _make_request(
        eng,
        t0_utc=t0,
        n_slots=48,
        epex=0.10,
        t_out=4.0,
        has_live_epex_prices=False,
        quality=l2.ForecastQuality.FALLBACK,
    )
    ctx_flat = block_evaluator.compile_plan_context(eng, req_flat)
    plan_flat = ev.plan(eng, req_flat, precompiled=ctx_flat)
    assert plan_flat.has_live_epex_prices is False

    # Same `has_live_epex_prices` reuses context and keeps previous plan via hysteresis.
    req_same = replace(req_flat, previous_plan=plan_flat)
    assert ev._resolve_context(eng, req_same, ctx_flat) is ctx_flat
    assert ev.plan(eng, req_same, precompiled=ctx_flat).hysteresis_kept_previous is True

    # Flipping False -> True MUST recompile context and drop hysteresis.
    req_live = _make_request(
        eng,
        t0_utc=t0,
        n_slots=48,
        epex=0.10,
        t_out=4.0,
        has_live_epex_prices=True,
        previous_plan=plan_flat,
    )
    ctx_live = ev._resolve_context(eng, req_live, ctx_flat)
    assert ctx_live is not ctx_flat
    assert ctx_live.has_live_epex_prices is True
    plan_live = ev.plan(eng, req_live, precompiled=ctx_flat)
    assert plan_live.hysteresis_kept_previous is False
    assert plan_live.has_live_epex_prices is True

    # Flipping True -> False MUST also recompile context and drop hysteresis.
    req_back_flat = replace(req_flat, previous_plan=plan_live)
    assert ev._resolve_context(eng, req_back_flat, ctx_live) is not ctx_live
    plan_back = ev.plan(eng, req_back_flat, precompiled=ctx_live)
    assert plan_back.hysteresis_kept_previous is False
    assert plan_back.has_live_epex_prices is False
