"""Unit tests for Layer-1 Bridge (F6/F8, TwinPlanningSnapshot, compiled ZOH
stepper, COP grid, PV geometry, `FLAG_SUMMER` filtering, and pure foundation
leaves `time_utils`, `zones`, and `house_config.zone_valves`).

Covers `T1.12`, `T1.13`, and Fase-1 foundation/regression guarantees
(`P1-10d`, `P1-10e`). Forecast exogenous projection (F7) is tested in
`tests/test_forecast_bridge.py`. Runs 100% offline in pure Python without
Home Assistant, NumPy, or SciPy.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime
import json
import math
import time
from pathlib import Path
from typing import Any

import pytest

from custom_components.betonbatterij import const, house_config
from custom_components.betonbatterij.domain import (
    calibration,
    contracts,
    cop_model,
    engine,
    hydraulics,
    preprocessing,
    priors,
    solar_weather,
    time_utils,
    zoh_kalman,
    zones,
)


def _utc_ts(
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int = 0,
) -> int:
    """Builds a UTC epoch timestamp [s]."""
    return int(
        datetime.datetime(
            year, month, day, hour, minute, tzinfo=datetime.UTC
        ).timestamp()
    )


def _make_clean_winter_columns(
    n_days: int = 6,
    *,
    t_out_c: float = 4.0,
    start_ts_utc: int | None = None,
) -> dict[str, list[float | int]]:
    """Generates deterministic multi-day winter telemetry columns."""
    ts0 = start_ts_utc if start_ts_utc is not None else _utc_ts(2026, 1, 12, 0, 0)
    n_steps = n_days * const.STEPS_PER_DAY
    cols: dict[str, list[float | int]] = {
        c: [0] * n_steps for c in const.RINGBUFFER_INT_COLS
    }
    for c in const.RINGBUFFER_FLOAT_COLS:
        cols[c] = [0.0] * n_steps

    base_flags = const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG
    st_wk = contracts.ThermalState(t_air_c=19.8, t_floor_c=21.2, d_est_w=0.0)
    st_kt = contracts.ThermalState(t_air_c=18.8, t_floor_c=19.2, d_est_w=0.0)

    for k in range(n_steps):
        ts_k = ts0 + k * const.DT_STEP_S
        hr, mn = preprocessing.local_hour_minute(ts_k)
        mins = hr * 60 + mn

        cols["ts_utc"][k] = ts_k
        cols["flags"][k] = base_flags
        cols["t_out_dak_c"][k] = t_out_c
        cols["t_out_weather_c"][k] = t_out_c
        cols["t_out_hm_c"][k] = t_out_c
        cols["v_wind_ms"][k] = 3.0
        cols["rh_out_pct"][k] = 80.0
        cols["screen_small_pos"][k] = 100.0
        cols["screen_large_pos"][k] = 100.0
        cols["t_air_wk_c"][k] = st_wk.t_air_c
        cols["t_air_kantoor_c"][k] = st_kt.t_air_c
        cols["t_air_slaapkamer_c"][k] = 18.0
        cols["t_air_badkamer_c"][k] = 18.5
        cols["t_air_werkkamer_1e_c"][k] = 18.0
        cols["t_air_kamer_1e_midden_c"][k] = 18.0
        cols["t_air_kamer_1e_zuid_c"][k] = 18.0
        cols["t_air_badkamer_boven_c"][k] = 18.0
        cols["t_air_logeerkamer_c"][k] = 17.5
        cols["t_buf_top_start_c"][k] = 24.0
        cols["t_buf_top_end_c"][k] = 24.0
        cols["t_buf_bot_start_c"][k] = 23.0
        cols["t_buf_bot_end_c"][k] = 23.0
        cols["t_wp_out_c"][k] = 24.0
        cols["t_wp_in_c"][k] = 24.0
        cols["p_desk_kt_w"][k] = math.nan
        cols["t_bg_sup_c"][k] = math.nan
        cols["t_bg_ret_c"][k] = math.nan
        cols["t_floor_surf_meas_wk_c"][k] = math.nan

        # Passive night cooling 00:30..06:30, gentle daytime heating 09:00..12:00
        q_fh_wk = 0.0
        if 540 <= mins < 720:
            cols["u_pump_sec"][k] = 1.0
            cols["u_eff_bg"][k] = 1.0
            cols["f_comp_hz"][k] = 20.0
            cols["v_prim_l_min"][k] = 15.0
            cols["t_buf_top_start_c"][k] = 31.0
            cols["t_buf_top_end_c"][k] = 31.0
            cols["t_buf_bot_start_c"][k] = 28.0
            cols["t_buf_bot_end_c"][k] = 28.0
            cols["t_wp_out_c"][k] = 31.0
            cols["t_wp_in_c"][k] = 27.5
            q_fh_wk = priors.DAY1_PRIORS_WK.k_hx_w_k * max(0.0, 31.0 - st_wk.t_floor_c)
            q_gang = priors.DAY1_K_HX_BY_GROUP_W_K["gang"] * max(
                0.0, 31.0 - (st_wk.t_floor_c - 0.5)
            )
            cols["p_prim_th_w"][k] = q_fh_wk + q_gang
            cols["flags"][k] = int(cols["flags"][k]) | const.FLAG_PUMP_SEC_ON

        ex_wk = contracts.ExogenousStepInput(
            t_out_c=t_out_c,
            v_wind_ms=3.0,
            i_sol_wm2=0.0,
            t_down_c=priors.T_GROUND_MEAN_C,
            q_int_known_w=priors.BASELOAD_WK_W,
            t_up_c=18.0,
        )
        ex_kt = contracts.ExogenousStepInput(
            t_out_c=t_out_c,
            v_wind_ms=3.0,
            i_sol_wm2=0.0,
            t_down_c=18.25,
            q_int_known_w=0.0,
            t_up_c=0.0,
        )
        st_wk = zoh_kalman.propagate_open_loop_step(
            st_wk, priors.DAY1_PRIORS_WK, ex_wk, q_fh_w=q_fh_wk, dt_s=300.0
        )
        st_kt = zoh_kalman.propagate_open_loop_step(
            st_kt, priors.DAY1_PRIORS_KT, ex_kt, q_fh_w=0.0, dt_s=300.0
        )

    return cols


# ============================================================================
# 1. Layer-1 DAG & Zero Layer-2 Import Boundary Tests
# ============================================================================
def test_layer1_modules_have_zero_layer2_or_external_imports() -> None:
    """Modified Layer-1 modules must import zero Layer-2 or forbidden libs."""
    domain_dir = (
        Path(__file__).resolve().parents[1]
        / "custom_components"
        / "betonbatterij"
        / "domain"
    )
    layer1_files = (
        "time_utils.py",
        "zones.py",
        "contracts.py",
        "cop_model.py",
        "preprocessing.py",
        "solar_weather.py",
        "hydraulics.py",
        "engine.py",
        "calibration.py",
    )
    forbidden = {
        "homeassistant",
        "numpy",
        "scipy",
        "house_config",
        "layer2_contracts",
        "mode_controller",
        "forecast_bridge",
        "schedule_projection",
        "planner_objective",
        "dhw_planner",
        "block_evaluator",
        "hybrid_office",
        "zone_arbiter",
        "planning_pipeline",
        "hp_execution_fsm",
        "mhi_ac_guard",
        "sonoff_guard",
        "kpi_tracker",
    }

    for fname in layer1_files:
        tree = ast.parse((domain_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (set(alias.name.split(".")) & forbidden), (
                        f"{fname}:{node.lineno} imports forbidden {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod_parts = set(node.module.split(".")) if node.module else set()
                assert not (mod_parts & forbidden), (
                    f"{fname}:{node.lineno} imports from forbidden {node.module}"
                )
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, (
                        f"{fname}:{node.lineno} imports forbidden {alias.name}"
                    )

    # contracts.py and time_utils.py must remain strict leaves with zero
    # intra-domain or custom_components imports.
    for leaf_name in ("contracts.py", "time_utils.py"):
        leaf_tree = ast.parse((domain_dir / leaf_name).read_text(encoding="utf-8"))
        for node in ast.walk(leaf_tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "custom_components" not in node.module
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "custom_components" not in alias.name


# ============================================================================
# 2. F6: T-CAP Min Thermal Power & Regime-2 Sink Capacity
# ============================================================================
class TestF6HydraulicsBridge:
    """Verifies T1.12 (T-CAP minimum thermal output and Regime-2 mixing)."""

    def test_tcap_min_thermal_power_w_reference_and_clamps(self) -> None:
        eng = engine.DigitalTwinEngine()
        snap = eng.capture_planning_snapshot()

        # Reference point (7 °C, 27 °C) == 3550.0 W (canonical cop_model + facade).
        assert cop_model.tcap_min_thermal_power_w(7.0, 27.0) == pytest.approx(3550.0)
        assert eng.tcap_min_thermal_power_w(7.0, 27.0) == pytest.approx(3550.0)
        assert snap.tcap_min_thermal_power_w(7.0, 27.0) == pytest.approx(3550.0)

        # Mild spring day (12 °C, 26 °C) == 3550 * 1.12 * 1.008 == 4007.808 W.
        q_mild = eng.tcap_min_thermal_power_w(12.0, 26.0)
        assert q_mild == pytest.approx(4007.808, abs=1e-6)
        assert q_mild > 3550.0

        # Reference + 1 K supply (7 °C, 28 °C) == 3521.6 W.
        assert eng.tcap_min_thermal_power_w(7.0, 28.0) == pytest.approx(
            3521.6, abs=1e-6
        )

        # Cold day clamps at 3100.0 W; very mild clamps at 4300.0 W.
        assert eng.tcap_min_thermal_power_w(0.0, 30.0) == pytest.approx(3100.0)
        assert eng.tcap_min_thermal_power_w(-50.0, 30.0) == pytest.approx(3100.0)
        assert eng.tcap_min_thermal_power_w(25.0, 24.0) == pytest.approx(4300.0)

    def test_regime2_mixing_exact_eta_reg2_and_backward_compatibility(
        self,
    ) -> None:
        # Exact design verification from 01 §5.1c:
        # v_prim = 15.0 L/min, v_sec = 24.0 L/min, K_tot = 750.0 W/K =>
        # alpha_mix = 0.625, C_sec = 69.73 * 24 = 1673.52 W/K =>
        # eta_reg2 = 1045.95 / (1045.95 + 281.25) = 0.7880877034358047 (~0.7881)
        flows_24 = {
            "wk": 10.0,
            "gang": 4.0,
            "slaapkamer": 2.0,
            "badkamer": 1.5,
            "werkkamer_1e": 1.5,
            "kamer_1e_midden": 1.0,
            "kamer_1e_zuid": 1.0,
            "kantoor": 1.0,
            "badkamer_boven": 1.0,
            "logeerkamer": 1.0,
        }
        assert sum(flows_24.values()) == pytest.approx(24.0)
        khx_750 = {
            "wk": 250.0,
            "gang": 100.0,
            "slaapkamer": 90.0,
            "badkamer": 50.0,
            "werkkamer_1e": 50.0,
            "kamer_1e_midden": 45.0,
            "kamer_1e_zuid": 45.0,
            "kantoor": 45.0,
            "badkamer_boven": 35.0,
            "logeerkamer": 40.0,
        }
        assert sum(khx_750.values()) == pytest.approx(750.0)

        hyd = hydraulics.HydraulicModel(
            flow_rates_l_min=flows_24,
            k_hx_by_group_w_k=khx_750,
        )
        # Set uniform 20.0 °C slab temperatures so Q_reg2 / Q_reg1 == eta_reg2.
        for g in hyd.t_floor_proxy_c:
            hyd.t_floor_proxy_c[g] = 20.0
        all_groups = list(const.ALL_HYDRAULIC_GROUPS)

        q_reg1 = hyd.estimate_total_sink_capacity_w(
            t_supply_sec_c=30.0,
            open_zones=all_groups,
            t_floor_wk_c=20.0,
            t_floor_kt_c=20.0,
        )
        assert q_reg1 == pytest.approx(7500.0)

        q_reg2_by_vprim = hyd.estimate_total_sink_capacity_w(
            t_supply_sec_c=30.0,
            open_zones=all_groups,
            t_floor_wk_c=20.0,
            t_floor_kt_c=20.0,
            v_prim_l_min=15.0,
        )
        q_reg2_by_flag = hyd.estimate_total_sink_capacity_w(
            t_supply_sec_c=30.0,
            open_zones=all_groups,
            t_floor_wk_c=20.0,
            t_floor_kt_c=20.0,
            apply_regime2_mixing=True,
        )
        q_reg1_forced_off = hyd.estimate_total_sink_capacity_w(
            t_supply_sec_c=30.0,
            open_zones=all_groups,
            t_floor_wk_c=20.0,
            t_floor_kt_c=20.0,
            v_prim_l_min=15.0,
            apply_regime2_mixing=False,
        )

        expected_eta = (0.625 * 69.73 * 24.0) / (0.625 * 69.73 * 24.0 + 0.375 * 750.0)
        assert expected_eta == pytest.approx(0.7881, abs=1e-4)
        assert q_reg2_by_vprim == pytest.approx(q_reg1 * expected_eta, rel=1e-9)
        assert q_reg2_by_flag == pytest.approx(q_reg2_by_vprim, rel=1e-12)
        assert q_reg1_forced_off == pytest.approx(q_reg1, rel=1e-12)

        # Regime 1 (v_sec = 14.0 <= v_prim = 15.0): bit-for-bit equal.
        q_bg_none = hyd.estimate_total_sink_capacity_w(30.0, ("bg",), 20.0, 20.0)
        q_bg_vprim = hyd.estimate_total_sink_capacity_w(
            30.0, ("bg",), 20.0, 20.0, v_prim_l_min=15.0
        )
        assert q_bg_vprim == q_bg_none

        # Engine facade forwards Regime-2 mixing cleanly and matches snapshot.
        eng = engine.DigitalTwinEngine(
            flow_rates_l_min=flows_24,
            k_hx_by_group_w_k=khx_750,
            params_wk=dataclasses.replace(priors.DAY1_PRIORS_WK, k_hx_w_k=250.0),
            params_kt=dataclasses.replace(priors.DAY1_PRIORS_KT, k_hx_w_k=45.0),
        )
        eng.estimator_wk.state = contracts.ThermalState(20.0, 20.0, 0.0)
        eng.estimator_kt.state = contracts.ThermalState(20.0, 20.0, 0.0)
        for g in eng.hydraulics.t_floor_proxy_c:
            eng.hydraulics.t_floor_proxy_c[g] = 20.0
        snap = eng.capture_planning_snapshot()

        assert eng.estimate_total_sink_capacity_w(
            30.0, all_groups, v_prim_l_min=15.0
        ) == pytest.approx(q_reg2_by_vprim, rel=1e-9)
        assert snap.estimate_total_sink_capacity_w(
            30.0, all_groups, v_prim_l_min=15.0
        ) == pytest.approx(q_reg2_by_vprim, rel=1e-9)

        # Non-negative per-loop guard when warm `wk` exceeds T_sup_sec_Reg2.
        q_mixed_warm_wk = hyd.estimate_total_sink_capacity_w(
            t_supply_sec_c=27.0,
            open_zones=all_groups,
            t_floor_wk_c=26.5,
            t_floor_kt_c=19.0,
            v_prim_l_min=15.0,
        )
        assert q_mixed_warm_wk > 0.0


# ============================================================================
# 3. PV Forecast Geometry Override in `solar_weather.project_solar_irradiance`
# ============================================================================
class TestSolarPvGeometryOverride:
    """Verifies backward-compatible PV geometry overrides in `solar_weather`."""

    def test_pv_forecast_geometry_override_backward_compatible(self) -> None:
        ts_mar = _utc_ts(2026, 3, 20, 11, 45)
        i_wk_default, i_kt_default, _, _ = solar_weather.project_solar_irradiance(
            ts_mar, p_pv_w=4000.0
        )
        i_wk_explicit_same, i_kt_explicit_same, _, _ = (
            solar_weather.project_solar_irradiance(
                ts_mar,
                p_pv_w=4000.0,
                pv_peak_kwp=priors.PV_PEAK_KWP,
                pv_tilt_deg=priors.PV_TILT_DEG,
                pv_azimuth_deg=priors.PV_AZIMUTH_DEG,
            )
        )
        assert i_wk_explicit_same == pytest.approx(i_wk_default, rel=1e-12)
        assert i_kt_explicit_same == pytest.approx(i_kt_default, rel=1e-12)

        # Different Forecast.Solar geometry (5.5 kWp / 38° / 180°) adjusts POA
        # noticeably on winter low-sun and peak-capacity scaling.
        ts_dec = _utc_ts(2026, 12, 21, 11, 36)
        i_wk_dec_default, _, _, _ = solar_weather.project_solar_irradiance(
            ts_dec, p_pv_w=2400.0
        )
        i_wk_dec_alt, _, _, _ = solar_weather.project_solar_irradiance(
            ts_dec,
            p_pv_w=2400.0,
            pv_peak_kwp=5.5,
            pv_tilt_deg=38.0,
            pv_azimuth_deg=180.0,
        )
        assert i_wk_dec_alt != pytest.approx(i_wk_dec_default, rel=0.04)

        # Scaling kWp alone (5.5 vs 5.74) increases inferred irradiance directly.
        i_wk_kwp_only, _, _, _ = solar_weather.project_solar_irradiance(
            ts_mar, p_pv_w=4000.0, pv_peak_kwp=5.5
        )
        assert i_wk_kwp_only > i_wk_default * 1.03


# ============================================================================
# 4. F8 & Thread-Safe `TwinPlanningSnapshot` Isolation
# ============================================================================
class TestF8AndPlanningSnapshot:
    """Verifies F8 defensive copies and `TwinPlanningSnapshot` isolation."""

    def test_f8_proxies_and_flow_rates_return_defensive_copies(self) -> None:
        eng = engine.DigitalTwinEngine()
        proxies = eng.get_unmodeled_floor_proxies()
        flows = eng.get_flow_rates_l_min()

        assert set(proxies.keys()) == set(priors.UNMODELED_GROUP_THERMAL_PROPS.keys())
        assert set(flows.keys()) == set(const.ALL_HYDRAULIC_GROUPS)

        orig_badkamer = proxies["badkamer"]
        orig_wk_flow = flows["wk"]

        # Mutate returned dicts aggressively.
        proxies["badkamer"] = 99.9
        proxies["bogus"] = 12.3
        flows["wk"] = 99.9
        flows.pop("gang")

        # Internal engine state must remain completely untouched.
        assert eng.get_unmodeled_floor_proxies()["badkamer"] == pytest.approx(
            orig_badkamer
        )
        assert "bogus" not in eng.get_unmodeled_floor_proxies()
        assert eng.get_flow_rates_l_min()["wk"] == pytest.approx(orig_wk_flow)
        assert "gang" in eng.get_flow_rates_l_min()

    def test_twin_planning_snapshot_full_isolation_and_speed(self) -> None:
        eng = engine.DigitalTwinEngine(
            buffer_offsets=contracts.BufferSensorOffsets(
                buf_top_offset_c=-0.15,
                buf_bot_offset_c=-0.40,
            ),
            latitude_deg=51.4,
            longitude_deg=5.5,
        )
        eng.estimator_wk.state = contracts.ThermalState(20.1, 22.4, 45.0)
        eng.estimator_kt.state = contracts.ThermalState(19.2, 20.5, -20.0)
        eng.hydraulics.gamma_cal = 1.04
        eng.hydraulics.t_floor_proxy_c["badkamer"] = 21.5
        eng._interfloor_cache["slaapkamer"] = (17.5, _utc_ts(2026, 2, 10, 7, 0))

        # Capture snapshot and verify < 0.5 ms average latency (T1.13).
        t0 = time.perf_counter()
        snap = eng.capture_planning_snapshot()
        for _ in range(99):
            _ = eng.capture_planning_snapshot()
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0
        assert avg_ms < 0.5

        assert isinstance(eng, contracts.ThermalTwinProtocol)
        assert isinstance(snap, contracts.ThermalTwinProtocol)
        assert isinstance(snap, contracts.TwinPlanningSnapshot)
        assert isinstance(snap, engine.TwinPlanningSnapshot)
        assert snap.capture_planning_snapshot() is snap

        # Record baseline outputs from snapshot BEFORE mutating live engine.
        exog_step = contracts.ExogenousStepInput(
            t_out_c=4.0, v_wind_ms=3.0, i_sol_wm2=120.0
        )

        base_wk = snap.get_zone_snapshot("wk")
        base_kt = snap.get_zone_snapshot("kt")
        base_epoch = snap.param_epoch
        base_offsets = snap.buffer_offsets
        base_cop_cv = snap.predict_cop_cv(4.0, 29.0, 85.0)
        base_cop_grid = snap.predict_cop_cv_grid(4.0, 85.0, (25.0, 28.0, 31.0, 34.0))
        base_cop_dhw = snap.predict_cop_dhw(4.0, 42.0, 52.0, 85.0)
        base_eff_khx = dict(snap.effective_k_hx_by_group_w_k())
        base_wk_flow = snap.zone_flow_l_min("wk")
        base_sink = snap.estimate_total_sink_capacity_w(
            30.0, ("bg", "badkamer", "kantoor"), v_prim_l_min=15.0
        )
        base_sim = snap.simulate_step(
            "wk",
            None,
            exog_step,
            actuator=contracts.ActuatorStepInput(t_supply_sec_c=30.0),
            dt_s=900.0,
        )
        base_horizon = snap.simulate_horizon("wk", [exog_step] * 4, dt_s=900.0)
        base_stepper = snap.compile_horizon_stepper("wk", [exog_step] * 4, dt_s=900.0)
        base_coast = snap.estimate_coast_duration(
            "wk", 19.5, [exog_step] * 4, dt_s=900.0
        )
        base_preheat = snap.estimate_preheat_lead_time(
            "wk", 21.0, [exog_step] * 8, max_surface_temp_c=27.0, dt_s=900.0
        )
        base_solver = snap.export_solver_model("wk", dt_s=900.0)
        base_interfloor = dict(snap.interfloor_cache)
        base_flows = snap.get_flow_rates_l_min()
        base_proxies = snap.get_unmodeled_floor_proxies()

        # Snapshot must match live engine at capture time!
        assert base_sink == pytest.approx(
            eng.estimate_total_sink_capacity_w(
                30.0, ("bg", "badkamer", "kantoor"), v_prim_l_min=15.0
            ),
            rel=1e-12,
        )
        assert base_sim == eng.simulate_step(
            "wk",
            None,
            exog_step,
            actuator=contracts.ActuatorStepInput(t_supply_sec_c=30.0),
            dt_s=900.0,
        )
        assert base_solver == eng.export_solver_model("wk", dt_s=900.0)
        assert base_stepper == eng.compile_horizon_stepper(
            "wk", [exog_step] * 4, dt_s=900.0
        )

        # Now heavily mutate the live DigitalTwinEngine on every axis!
        eng.update_flow_rates({"wk": 10.0, "gang": 4.0, "badkamer": 2.5})
        eng.cop_params = contracts.CopParameters(
            eta_carnot_cv=0.35,
            beta_defrost=0.45,
            eta_carnot_dhw=0.25,
            delta_p_wp_bias_w=200.0,
        )
        eng._buffer_offsets = contracts.BufferSensorOffsets(1.2, -1.2)
        eng.hydraulics.gamma_cal = 1.24
        eng.hydraulics.t_floor_proxy_c["badkamer"] = 28.5
        eng._params_kt = dataclasses.replace(priors.DAY1_PRIORS_KT, eta_ac=2.1)
        eng._interfloor_cache["slaapkamer"] = (24.0, _utc_ts(2026, 2, 10, 9, 0))
        eng.process_5m_window(
            {
                "ts_utc": _utc_ts(2026, 2, 10, 10, 5),
                "flags": const.FLAG_VALID_WK | const.FLAG_VALID_KT,
                "t_air_wk_c": 23.0,
                "t_air_kantoor_c": 22.0,
                "t_out_dak_c": 12.0,
                "u_pump_sec": 1.0,
                "u_eff_bg": 1.0,
                "t_buf_top_start_c": 34.0,
                "t_buf_top_end_c": 34.0,
            }
        )

        # Verify live engine actually changed.
        assert eng.param_epoch > base_epoch
        assert eng.get_flow_rates_l_min()["wk"] == pytest.approx(10.0)
        assert eng.predict_cop_cv(4.0, 29.0, 85.0) != pytest.approx(base_cop_cv)

        # Verify frozen TwinPlanningSnapshot is 100% isolated & bit-identical!
        assert snap.get_zone_snapshot("wk") == base_wk
        assert snap.get_zone_snapshot("kt") == base_kt
        assert snap.param_epoch == base_epoch
        assert snap.buffer_offsets == base_offsets
        assert snap.predict_cop_cv(4.0, 29.0, 85.0) == base_cop_cv
        assert (
            snap.predict_cop_cv_grid(4.0, 85.0, (25.0, 28.0, 31.0, 34.0))
            == base_cop_grid
        )
        assert snap.predict_cop_dhw(4.0, 42.0, 52.0, 85.0) == base_cop_dhw
        assert dict(snap.effective_k_hx_by_group_w_k()) == base_eff_khx
        assert snap.zone_flow_l_min("wk") == base_wk_flow
        assert (
            snap.compile_horizon_stepper("wk", [exog_step] * 4, dt_s=900.0)
            == base_stepper
        )
        assert (
            snap.estimate_total_sink_capacity_w(
                30.0, ("bg", "badkamer", "kantoor"), v_prim_l_min=15.0
            )
            == base_sink
        )
        assert (
            snap.simulate_step(
                "wk",
                None,
                exog_step,
                actuator=contracts.ActuatorStepInput(t_supply_sec_c=30.0),
                dt_s=900.0,
            )
            == base_sim
        )
        assert snap.simulate_horizon("wk", [exog_step] * 4, dt_s=900.0) == base_horizon
        assert (
            snap.estimate_coast_duration("wk", 19.5, [exog_step] * 4, dt_s=900.0)
            == base_coast
        )
        assert (
            snap.estimate_preheat_lead_time(
                "wk", 21.0, [exog_step] * 8, max_surface_temp_c=27.0, dt_s=900.0
            )
            == base_preheat
        )
        assert snap.export_solver_model("wk", dt_s=900.0) == base_solver
        assert dict(snap.interfloor_cache) == base_interfloor
        assert snap.get_flow_rates_l_min() == base_flows
        assert snap.get_unmodeled_floor_proxies() == base_proxies

        # Direct mutation attempts on TwinPlanningSnapshot must fail.
        with pytest.raises(dataclasses.FrozenInstanceError):
            snap.param_epoch = 999  # type: ignore[misc]
        with pytest.raises(TypeError):
            snap.flow_rates_l_min["wk"] = 99.0  # type: ignore[index]
        with pytest.raises(TypeError):
            snap.interfloor_cache["slaapkamer"] = (25.0, 0)  # type: ignore[index]


# ============================================================================
# 5. External Calibration Inhibit & `FLAG_SUMMER` Row-Level Filtering (`m8`)
# ============================================================================
class TestExternalInhibitAndFlagSummerFiltering:
    """Verifies `inhibit_reason` parameter and `FLAG_SUMMER` exclusion."""

    def test_external_calibration_inhibit_blocks_auto_weekly_only(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        eng = engine.DigitalTwinEngine()
        cols = _make_clean_winter_columns(n_days=5, t_out_c=3.0)
        # Confirm normal seasonal gate would be OPEN on this cold winter data.
        gate_ok, _ = calibration.check_seasonal_calibration_gate(cols)
        assert gate_ok is True

        solver_called = False

        def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
            nonlocal solver_called
            solver_called = True
            raise AssertionError("LM solver must not run when inhibited")

        monkeypatch.setattr(calibration, "solve_b2_box_huber_lm", _fail_if_called)

        ctx = eng.capture_calibration_context()
        plan = eng.compute_calibration_plan(
            cols, ctx, mode="auto_weekly", inhibit_reason="Zomer"
        )
        assert plan.get("blocked_by_seasonal_gate") is True
        assert plan.get("accepted_any") is False
        assert "External inhibit: Zomer" in str(plan.get("reason", ""))
        assert solver_called is False

        applied = eng.apply_calibration_plan(plan, cols)
        assert applied["blocked_by_seasonal_gate"] is True
        assert applied["accepted_any"] is False

    def test_flag_summer_and_cooling_excluded_from_gate_train_episodes_khx_and_holdout(
        self,
    ) -> None:
        # 1. Seasonal gate blocks FLAG_SUMMER even when mean_7d < 14 °C.
        cols_gate = _make_clean_winter_columns(n_days=5, t_out_c=4.0)
        assert calibration.check_seasonal_calibration_gate(cols_gate)[0] is True
        cols_gate["flags"][-10] = int(cols_gate["flags"][-10]) | const.FLAG_SUMMER
        gate_ok, gate_reason = calibration.check_seasonal_calibration_gate(cols_gate)
        assert gate_ok is False
        assert "summer" in gate_reason.lower()

        # 2. Training window extraction excludes FLAG_SUMMER, FLAG_FLOOR_COOL,
        #    and FLAG_AC_COOL_KT rows even outside the 48h gate window.
        cols_train = _make_clean_winter_columns(n_days=6, t_out_c=3.0)
        # Mark day 2 with FLAG_SUMMER and day 3 with FLAG_FLOOR_COOL.
        d2_start = 2 * const.STEPS_PER_DAY
        d3_start = 3 * const.STEPS_PER_DAY
        d4_start = 4 * const.STEPS_PER_DAY
        for k in range(d2_start, d3_start):
            cols_train["flags"][k] = int(cols_train["flags"][k]) | const.FLAG_SUMMER
        for k in range(d3_start, d4_start):
            cols_train["flags"][k] = int(cols_train["flags"][k]) | const.FLAG_FLOOR_COOL

        hist = preprocessing.preprocess_history_columns(cols_train)
        d_zero = [0.0] * hist.n_rows
        wins = calibration.extract_clean_regime_windows(hist, "wk", d_zero, min_k0=144)
        assert len(wins) > 0  # Clean winter days 1, 4, 5 still produce windows.
        for w in wins:
            for idx in range(w.k0, w.k0 + w.length_steps + 1):
                assert (
                    hist.flags[idx]
                    & (
                        const.FLAG_SUMMER
                        | const.FLAG_FLOOR_COOL
                        | const.FLAG_AC_COOL_KT
                    )
                ) == 0

        # 3. SeasonalEpisodeBank filters out episodes containing FLAG_SUMMER.
        ep_cols = preprocessing.slice_columns(cols_train, 0, 400)
        ep_cols["flags"][320] = int(ep_cols["flags"][320]) | const.FLAG_SUMMER
        dirty_ep = calibration.StoredEpisode(
            zone="wk",
            regime="night",
            start_ts_utc=int(ep_cols["ts_utc"][288]),
            end_ts_utc=int(ep_cols["ts_utc"][399]),
            spinup_steps=288,
            window_steps=72,
            quality_score=10.0,
            columns=ep_cols,
        )
        bank = calibration.SeasonalEpisodeBank()
        bank._buckets["wk"]["night"].append(dirty_ep)
        assert bank.get_episodes("wk", "night") == []

        # 4. calibrate_k_hx_robust ignores steady runs marked FLAG_SUMMER.
        cols_khx = _make_clean_winter_columns(n_days=2, t_out_c=3.0)
        for k in range(len(cols_khx["flags"])):
            cols_khx["flags"][k] = int(cols_khx["flags"][k]) | const.FLAG_SUMMER
        base_khx = dict(priors.DAY1_K_HX_BY_GROUP_W_K)
        out_khx = calibration.calibrate_k_hx_robust(
            cols_khx,
            const.DEFAULT_FLOW_RATES_L_MIN,
            base_khx,
        )
        assert out_khx == base_khx

        # 5. Holdout windows in `calibrate_zone_a2(..., mode="manual")` exclude
        #    FLAG_SUMMER rows completely.
        cols_full = _make_clean_winter_columns(n_days=6, t_out_c=3.0)
        train_end = preprocessing.compute_train_holdout_split(cols_full)

        # Baseline without FLAG_SUMMER in holdout produces > 0 holdout windows.
        out_clean, _ = calibration.calibrate_zone_a2(
            cols_full,
            "wk",
            priors.DAY1_PRIORS_WK,
            mode="manual",
        )
        assert out_clean.holdout_before.overall_6h.n_windows > 0
        assert out_clean.holdout_after.overall_6h.n_windows > 0

        # Mark entire holdout slice [train_end:] with FLAG_SUMMER -> 0 holdout
        # windows even in `mode="manual"`!
        cols_summer_holdout = {k: list(v) for k, v in cols_full.items()}
        for k in range(train_end, len(cols_summer_holdout["flags"])):
            cols_summer_holdout["flags"][k] = (
                int(cols_summer_holdout["flags"][k]) | const.FLAG_SUMMER
            )

        out_masked, _ = calibration.calibrate_zone_a2(
            cols_summer_holdout,
            "wk",
            priors.DAY1_PRIORS_WK,
            mode="manual",
        )
        assert out_masked.holdout_before.overall_6h.n_windows == 0
        assert out_masked.holdout_after.overall_6h.n_windows == 0


# ============================================================================
# 6. CompiledHorizonStepper, COP CV Grid, Effective K_hx/Flow & Clear-Sky POA
# ============================================================================
class TestCompiledStepperCopGridHydraulicsAndPoa:
    """Verifies Fase-1 fast Layer-1 primitives and protocol additions."""

    def test_compiled_horizon_stepper_matches_simulate_horizon_wk_and_kt(
        self,
    ) -> None:
        eng = engine.DigitalTwinEngine()
        eng.hydraulics.gamma_cal = 1.11
        snap = eng.capture_planning_snapshot()

        exog_wk = [
            contracts.ExogenousStepInput(
                t_out_c=2.0 + 0.8 * k,
                v_wind_ms=1.5 + 1.1 * k,  # Crosses 3.0 m/s wind threshold.
                i_sol_wm2=45.0 * k,
                t_down_c=priors.T_GROUND_MEAN_C,
                q_int_known_w=50.0 + 30.0 * (k % 3),
                t_up_c=17.5 + 0.2 * k,
            )
            for k in range(8)
        ]
        exog_kt = [
            contracts.ExogenousStepInput(
                t_out_c=1.0 + 0.7 * k,
                v_wind_ms=2.0 + 0.9 * k,
                i_sol_wm2=30.0 * k,
                t_down_c=18.2 + 0.1 * k,
                q_int_known_w=120.0 if k < 4 else 20.0,
                t_up_c=0.0,
            )
            for k in range(8)
        ]

        # 1. `wk` active heating (dt_s=900s & 300s) + surface_temp + passive.
        init_wk = contracts.ThermalState(19.6, 22.1, 35.0)
        q_fh_seq_wk = [2800.0, 2600.0, 0.0, 0.0, 3100.0, 1900.0, 0.0, 1200.0]
        acts_wk = [contracts.ActuatorStepInput(q_fh_w=q) for q in q_fh_seq_wk]

        for dt_s in (900.0, 300.0):
            stepper_wk = eng.compile_horizon_stepper("wk", exog_wk, dt_s=dt_s)
            assert stepper_wk == snap.compile_horizon_stepper("wk", exog_wk, dt_s=dt_s)
            assert stepper_wk.n_steps == len(exog_wk)
            assert stepper_wk.dt_s == dt_s
            assert stepper_wk.k_hx_eff_w_k == pytest.approx(
                eng.get_zone_snapshot("wk").params.k_hx_w_k * 1.11,
                abs=1e-12,
            )

            ref_active = eng.simulate_horizon(
                "wk",
                exog_wk,
                actuators=acts_wk,
                initial_state=init_wk,
                dt_s=dt_s,
            )
            t_air, t_fl, d_est = (
                init_wk.t_air_c,
                init_wk.t_floor_c,
                init_wk.d_est_w,
            )
            for k, res in enumerate(ref_active):
                t_air, t_fl, d_est = stepper_wk.step(
                    k, t_air, t_fl, d_est, q_fh_w=q_fh_seq_wk[k]
                )
                assert abs(t_air - res.state.t_air_c) < 1e-12
                assert abs(t_fl - res.state.t_floor_c) < 1e-12
                assert abs(d_est - res.state.d_est_w) < 1e-12
                assert (
                    abs(stepper_wk.surface_temp(t_air, t_fl) - res.t_surface_est_c)
                    < 1e-12
                )

            ref_passive = eng.simulate_horizon(
                "wk",
                exog_wk,
                actuators=None,
                initial_state=init_wk,
                dt_s=dt_s,
            )
            p_air, p_fl, p_d = stepper_wk.rollout_passive(init_wk)
            assert len(p_air) == len(exog_wk)
            for k, res in enumerate(ref_passive):
                assert abs(p_air[k] - res.state.t_air_c) < 1e-12
                assert abs(p_fl[k] - res.state.t_floor_c) < 1e-12
                assert abs(p_d[k] - res.state.d_est_w) < 1e-12

        # 2. `kt` hybrid heating (q_fh + q_ac) + passive rollout + surface_temp.
        init_kt = contracts.ThermalState(18.7, 19.8, -18.5)
        acts_kt = [
            contracts.ActuatorStepInput(q_fh_w=450.0, p_el_ac_w=600.0),
            contracts.ActuatorStepInput(q_fh_w=420.0, p_el_ac_w=500.0),
            contracts.ActuatorStepInput(q_fh_w=0.0, p_el_ac_w=750.0),
            contracts.ActuatorStepInput(q_fh_w=380.0, p_el_ac_w=0.0),
            contracts.ActuatorStepInput(q_fh_w=0.0, p_el_ac_w=0.0),
            contracts.ActuatorStepInput(q_fh_w=500.0, p_el_ac_w=400.0),
            contracts.ActuatorStepInput(q_fh_w=200.0, p_el_ac_w=300.0),
            contracts.ActuatorStepInput(q_fh_w=0.0, p_el_ac_w=0.0),
        ]
        stepper_kt = eng.compile_horizon_stepper("kt", exog_kt, dt_s=900.0)
        ref_kt = eng.simulate_horizon(
            "kt", exog_kt, actuators=acts_kt, initial_state=init_kt, dt_s=900.0
        )
        t_air, t_fl, d_est = (
            init_kt.t_air_c,
            init_kt.t_floor_c,
            init_kt.d_est_w,
        )
        assert any(r.q_ac_applied_w > 0.0 and r.q_fh_applied_w > 0.0 for r in ref_kt)
        for k, res in enumerate(ref_kt):
            t_air, t_fl, d_est = stepper_kt.step(
                k,
                t_air,
                t_fl,
                d_est,
                q_fh_w=res.q_fh_applied_w,
                q_ac_w=res.q_ac_applied_w,
            )
            assert abs(t_air - res.state.t_air_c) < 1e-12
            assert abs(t_fl - res.state.t_floor_c) < 1e-12
            assert abs(d_est - res.state.d_est_w) < 1e-12
            assert (
                abs(stepper_kt.surface_temp(t_air, t_fl) - res.t_surface_est_c) < 1e-12
            )
            assert (
                abs(
                    stepper_kt.surface_temp(t_air, t_fl)
                    - zoh_kalman.estimate_zone_surface_temp(
                        "kt", t_air, t_fl, stepper_kt.params
                    )
                )
                < 1e-12
            )

        ref_kt_passive = eng.simulate_horizon(
            "kt", exog_kt, actuators=None, initial_state=init_kt, dt_s=900.0
        )
        kt_p_air, kt_p_fl, kt_p_d = stepper_kt.rollout_passive(init_kt)
        for k, res in enumerate(ref_kt_passive):
            assert abs(kt_p_air[k] - res.state.t_air_c) < 1e-12
            assert abs(kt_p_fl[k] - res.state.t_floor_c) < 1e-12
            assert abs(kt_p_d[k] - res.state.d_est_w) < 1e-12

        # 3. Empty horizon compiles cleanly.
        empty_stepper = eng.compile_horizon_stepper("wk", [], dt_s=900.0)
        assert empty_stepper.n_steps == 0
        assert empty_stepper.rollout_passive(init_wk) == ((), (), ())

    def test_predict_cop_cv_grid_matches_predict_cop_cv_11_t_sup_values(
        self,
    ) -> None:
        t_sup_grid = tuple(float(t) for t in range(24, 35))  # 11 values 24..34 °C
        assert len(t_sup_grid) == 11

        eng = engine.DigitalTwinEngine()
        snap = eng.capture_planning_snapshot()

        conditions = (
            (-8.0, 85.0),
            (0.0, 95.0),  # Peak evaporator frost penalty.
            (2.5, 92.0),
            (7.0, 80.0),
            (18.0, 50.0),  # Triggers 14.0 K minimum lift clamp on low t_sup.
        )
        for t_out, rh in conditions:
            grid_direct = cop_model.predict_cop_cv_grid(
                t_out, rh, t_sup_grid, eng.cop_params
            )
            grid_eng = eng.predict_cop_cv_grid(t_out, rh, t_sup_grid)
            grid_snap = snap.predict_cop_cv_grid(t_out, rh, t_sup_grid)
            assert len(grid_direct) == 11
            assert grid_eng == grid_direct
            assert grid_snap == grid_direct
            for t_sup, cop_grid_val in zip(t_sup_grid, grid_direct, strict=True):
                ref = cop_model.predict_cop_cv(eng.cop_params, t_out, t_sup, rh)
                assert abs(cop_grid_val - ref) < 1e-12

        # Floor at 1.0 and empty grid edge cases.
        low_cop = contracts.CopParameters(
            eta_carnot_cv=0.10,
            beta_defrost=0.25,
            eta_carnot_dhw=0.20,
            delta_p_wp_bias_w=100.0,
        )
        low_grid = cop_model.predict_cop_cv_grid(0.0, 95.0, t_sup_grid, low_cop)
        for t_sup, val in zip(t_sup_grid, low_grid, strict=True):
            assert val == pytest.approx(
                cop_model.predict_cop_cv(low_cop, 0.0, t_sup, 95.0), abs=1e-12
            )
        assert eng.predict_cop_cv_grid(5.0, 80.0, ()) == ()

    def test_effective_k_hx_by_group_w_k_and_zone_flow_l_min(self) -> None:
        custom_flows = {
            "wk": 9.5,
            "gang": 3.2,
            "kantoor": 1.8,
            "badkamer": 1.4,
        }
        eng = engine.DigitalTwinEngine(flow_rates_l_min=custom_flows)
        eng.hydraulics.gamma_cal = 1.15
        snap = eng.capture_planning_snapshot()

        eff_eng = eng.effective_k_hx_by_group_w_k()
        eff_snap = snap.effective_k_hx_by_group_w_k()
        assert set(eff_eng.keys()) == set(const.ALL_HYDRAULIC_GROUPS)
        assert set(eff_snap.keys()) == set(const.ALL_HYDRAULIC_GROUPS)
        for g in const.ALL_HYDRAULIC_GROUPS:
            expected = eng.hydraulics.k_hx_by_group_w_k[g] * 1.15
            assert eff_eng[g] == pytest.approx(expected, abs=1e-12)
            assert eff_snap[g] == pytest.approx(expected, abs=1e-12)

        # Returned dict must be a defensive copy.
        eff_eng["wk"] = 9999.0
        assert eng.effective_k_hx_by_group_w_k()["wk"] != pytest.approx(9999.0)

        # Zone flow topology: wk/bg => wk + gang; kt => kantoor.
        assert eng.zone_flow_l_min("wk") == pytest.approx(9.5 + 3.2)
        assert eng.zone_flow_l_min("bg") == pytest.approx(9.5 + 3.2)
        assert eng.zone_flow_l_min("kt") == pytest.approx(1.8)
        assert eng.zone_flow_l_min("kantoor") == pytest.approx(1.8)
        assert eng.zone_flow_l_min("badkamer") == pytest.approx(1.4)
        assert eng.zone_flow_l_min("unknown_group") == 0.0

        assert snap.zone_flow_l_min("wk") == pytest.approx(9.5 + 3.2)
        assert snap.zone_flow_l_min("kt") == pytest.approx(1.8)

        # Direct hydraulics helper default & non-finite/negative clamping.
        assert hydraulics.zone_flow_l_min("wk") == pytest.approx(
            const.DEFAULT_FLOW_RATES_L_MIN["wk"]
            + const.DEFAULT_FLOW_RATES_L_MIN["gang"]
        )
        assert hydraulics.zone_flow_l_min("kt") == pytest.approx(
            const.DEFAULT_FLOW_RATES_L_MIN["kantoor"]
        )
        assert hydraulics.zone_flow_l_min("kt", {"kantoor": -2.0}) == 0.0
        assert hydraulics.zone_flow_l_min("kt", {"kantoor": math.nan}) == 0.0

    def test_clear_sky_poa_wm2_horizon_and_south_peak(self) -> None:
        # At or below horizon (and non-finite inputs) => exact 0.0 W/m².
        for bad_elev in (-25.0, -0.01, 0.0, math.nan, math.inf):
            assert solar_weather.clear_sky_poa_wm2(bad_elev, 180.0) == 0.0
        assert solar_weather.clear_sky_poa_wm2(45.0, math.nan) == 0.0

        # South solar peak produces strong positive clear-sky POA (> 700 W/m²).
        poa_south = solar_weather.clear_sky_poa_wm2(
            elev_deg=55.0,
            az_deg=180.0,
            tilt_deg=30.0,
            panel_az_deg=180.0,
        )
        poa_north = solar_weather.clear_sky_poa_wm2(
            elev_deg=55.0,
            az_deg=180.0,
            tilt_deg=30.0,
            panel_az_deg=0.0,
        )
        assert poa_south > 700.0
        assert poa_south > poa_north > 0.0

        # End-to-end with analytical NOAA solar_position: midnight vs summer noon.
        el_night, az_night = solar_weather.solar_position(_utc_ts(2026, 6, 21, 0, 0))
        el_noon, az_noon = solar_weather.solar_position(_utc_ts(2026, 6, 21, 11, 40))
        assert el_night < 0.0
        assert solar_weather.clear_sky_poa_wm2(el_night, az_night) == 0.0
        assert solar_weather.clear_sky_poa_wm2(el_noon, az_noon) > 700.0

        # Out-of-range tilt/azimuth falls back cleanly to default priors.
        assert solar_weather.clear_sky_poa_wm2(
            45.0, 180.0, tilt_deg=-5.0, panel_az_deg=400.0
        ) == pytest.approx(solar_weather.clear_sky_poa_wm2(45.0, 180.0), abs=1e-12)


# ============================================================================
# 7. Fase-1 Regressions: P1-10e (`FLAG_SUMMER`) & P1-10d (Custom PV Geometry)
# ============================================================================
class TestFase1RegressionsP110eAndP110d:
    """Regression coverage for P1-10e (`FLAG_SUMMER`) and P1-10d (PV geometry)."""

    def test_p1_10e_flag_summer_excluded_in_preprocessing_cop_fit_and_p1_bias(
        self,
    ) -> None:
        # 1. `preprocessing.py`: FLAG_SUMMER marks row + 2h tail in cooling_or_tail.
        ts0 = _utc_ts(2026, 1, 15, 0, 0)
        n_prep = 60
        cols_prep: dict[str, list[float | int]] = {
            c: [0] * n_prep for c in const.RINGBUFFER_INT_COLS
        }
        for c in const.RINGBUFFER_FLOAT_COLS:
            cols_prep[c] = [0.0] * n_prep
        base_flags = const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG
        for k in range(n_prep):
            cols_prep["ts_utc"][k] = ts0 + k * const.DT_STEP_S
            cols_prep["flags"][k] = base_flags
            cols_prep["t_out_dak_c"][k] = 5.0
            cols_prep["t_out_weather_c"][k] = 5.0
            cols_prep["t_air_wk_c"][k] = 20.0
            cols_prep["t_air_kantoor_c"][k] = 19.0
            cols_prep["v_wind_ms"][k] = 3.0
            cols_prep["rh_out_pct"][k] = 80.0
            cols_prep["screen_small_pos"][k] = 100.0
            cols_prep["screen_large_pos"][k] = 100.0

        hist_clean = preprocessing.preprocess_history_columns(cols_prep)
        assert not any(hist_clean.cooling_or_tail)

        cols_prep_summer = {k: list(v) for k, v in cols_prep.items()}
        cols_prep_summer["flags"][10] = base_flags | const.FLAG_SUMMER
        hist_summer = preprocessing.preprocess_history_columns(cols_prep_summer)
        tail_end = 10 + preprocessing.COOLING_TAIL_STEPS + 1
        assert not any(hist_summer.cooling_or_tail[:10])
        assert all(hist_summer.cooling_or_tail[10:tail_end])
        assert not any(hist_summer.cooling_or_tail[tail_end:])

        # 2. `cop_model.fit_cop_model` (both CV and DHW runs excluded on FLAG_SUMMER).
        # Layout: 18-step CV run (0..17), 4 idle (18..21), 8-step DHW (22..29).
        n_cop = 32
        cols_cop: dict[str, list[float | int]] = {
            "ts_utc": [ts0 + k * const.DT_STEP_S for k in range(n_cop)],
            "flags": [base_flags] * n_cop,
            "f_comp_hz": [0.0] * n_cop,
            "p_wp_raw_el_w": [0.0] * n_cop,
            "p_p1_net_w": [300.0] * n_cop,
            "p_prim_th_w": [0.0] * n_cop,
            "t_out_dak_c": [7.0] * n_cop,
            "t_out_weather_c": [7.0] * n_cop,
            "t_wp_out_c": [28.0] * n_cop,
            "t_dhw_top_c": [42.0] * n_cop,
            "t_dhw_bot_c": [38.0] * n_cop,
            "rh_out_pct": [80.0] * n_cop,
        }
        # Clean steady 90-min CV run (obs COP ~ 3500 / 945 = 3.70 vs prior ~4.62).
        for k in range(18):
            cols_cop["f_comp_hz"][k] = 20.0
            cols_cop["p_wp_raw_el_w"][k] = 800.0
            cols_cop["p_prim_th_w"][k] = 3500.0
            cols_cop["t_wp_out_c"][k] = 28.0
        # Clean 40-min DHW compressor run <= 50.5 °C (obs COP ~ 4200 / 1945 = 2.16).
        for idx_d, k in enumerate(range(22, 30)):
            cols_cop["flags"][k] = base_flags | const.FLAG_DHW_TANK
            cols_cop["f_comp_hz"][k] = 40.0
            cols_cop["p_wp_raw_el_w"][k] = 1800.0
            cols_cop["p_prim_th_w"][k] = 4200.0
            cols_cop["t_dhw_top_c"][k] = 41.0 + 0.8 * idx_d
            cols_cop["t_dhw_bot_c"][k] = 37.0 + 0.8 * idx_d

        fit_clean, _, diag_clean = cop_model.fit_cop_model(
            cols_cop, priors.DAY1_COP_PARAMS
        )
        assert diag_clean["n_cv_runs"] == 1
        assert diag_clean["n_dhw_runs"] == 1
        assert fit_clean.eta_carnot_cv < priors.DAY1_COP_PARAMS.eta_carnot_cv
        assert fit_clean.eta_carnot_dhw < priors.DAY1_COP_PARAMS.eta_carnot_dhw

        # Marking all rows with FLAG_SUMMER excludes both CV and DHW runs completely.
        cols_cop_summer = {k: list(v) for k, v in cols_cop.items()}
        cols_cop_summer["flags"] = [
            int(fl) | const.FLAG_SUMMER for fl in cols_cop["flags"]
        ]
        fit_summer, _, diag_summer = cop_model.fit_cop_model(
            cols_cop_summer, priors.DAY1_COP_PARAMS
        )
        assert diag_summer["n_cv_runs"] == 0
        assert diag_summer["n_dhw_runs"] == 0
        assert fit_summer == priors.DAY1_COP_PARAMS

        # 3. `cop_model.calibrate_p1_power_bias`: nocturnal flank excluded on
        #    FLAG_SUMMER.
        # 2026-01-15 01:00 UTC == 02:00 CET (strictly inside 00:30..06:00 local).
        ts_night = _utc_ts(2026, 1, 15, 1, 0)
        n_bias = 18
        cols_bias: dict[str, list[float | int]] = {
            "ts_utc": [ts_night + k * const.DT_STEP_S for k in range(n_bias)],
            "flags": [base_flags] * n_bias,
            "t_out_weather_c": [4.0] * n_bias,
            "f_comp_hz": [0.0] * 4 + [20.0] * 6 + [0.0] * 8,
            "p_wp_raw_el_w": [0.0] * 4 + [600.0] * 6 + [0.0] * 8,
            "p_p1_net_w": [250.0] * 4 + [1015.0] * 6 + [250.0] * 8,
        }
        assert cop_model.calibrate_p1_power_bias(cols_bias) == pytest.approx(165.0)

        cols_bias_summer = {k: list(v) for k, v in cols_bias.items()}
        cols_bias_summer["flags"] = [
            int(fl) | const.FLAG_SUMMER for fl in cols_bias["flags"]
        ]
        assert cop_model.calibrate_p1_power_bias(cols_bias_summer) is None

    def test_p1_10d_custom_pv_geometry_on_engine_and_planning_snapshot(
        self,
    ) -> None:
        eng_default = engine.DigitalTwinEngine()
        eng_half_kwp = engine.DigitalTwinEngine(
            pv_peak_kwp=priors.PV_PEAK_KWP * 0.5,
            pv_tilt_deg=priors.PV_TILT_DEG,
            pv_azimuth_deg=priors.PV_AZIMUTH_DEG,
        )
        eng_custom_angles = engine.DigitalTwinEngine(
            pv_peak_kwp=5.5,
            pv_tilt_deg=42.0,
            pv_azimuth_deg=180.0,
        )

        snap_default = eng_default.capture_planning_snapshot()
        snap_half = eng_half_kwp.capture_planning_snapshot()
        snap_angles = eng_custom_angles.capture_planning_snapshot()

        assert snap_default.pv_peak_kwp == pytest.approx(priors.PV_PEAK_KWP)
        assert snap_half.pv_peak_kwp == pytest.approx(priors.PV_PEAK_KWP * 0.5)
        assert snap_angles.pv_peak_kwp == pytest.approx(5.5)
        assert snap_angles.pv_kwp == pytest.approx(5.5)
        assert snap_angles.pv_tilt_deg == pytest.approx(42.0)
        assert snap_angles.pv_azimuth_deg == pytest.approx(180.0)

        # `update_pv_geometry` updates engine & new snapshots while keeping old
        # snapshots strictly isolated.
        eng_default.update_pv_geometry(
            pv_peak_kwp=priors.PV_PEAK_KWP * 0.5,
            pv_tilt_deg=38.0,
            pv_azimuth_deg=180.0,
        )
        snap_updated = eng_default.capture_planning_snapshot()
        assert snap_updated.pv_peak_kwp == pytest.approx(priors.PV_PEAK_KWP * 0.5)
        assert snap_updated.pv_tilt_deg == pytest.approx(38.0)
        assert snap_updated.pv_azimuth_deg == pytest.approx(180.0)
        assert snap_default.pv_peak_kwp == pytest.approx(priors.PV_PEAK_KWP)
        assert snap_default.pv_tilt_deg == pytest.approx(priors.PV_TILT_DEG)
        assert snap_default.pv_azimuth_deg == pytest.approx(priors.PV_AZIMUTH_DEG)

        # Scaling invariant in `solar_weather.project_solar_irradiance`:
        # (P, 0.5 * kWp) == (2 * P, 1.0 * kWp) to machine precision.
        ts_mar = _utc_ts(2026, 3, 20, 11, 45)
        wk_def, kt_def, _, _ = solar_weather.project_solar_irradiance(
            ts_mar, p_pv_w=1200.0
        )
        wk_2x, kt_2x, _, _ = solar_weather.project_solar_irradiance(
            ts_mar, p_pv_w=2400.0
        )
        wk_half, kt_half, _, _ = solar_weather.project_solar_irradiance(
            ts_mar, p_pv_w=1200.0, pv_peak_kwp=priors.PV_PEAK_KWP * 0.5
        )
        assert wk_half == pytest.approx(wk_2x, rel=1e-12)
        assert kt_half == pytest.approx(kt_2x, rel=1e-12)
        assert wk_half > 2.0 * wk_def
        assert kt_half > 1.8 * kt_def

        # Live `process_5m_window` honours engine PV geometry (stale air
        # measurement lets pure open-loop solar gain show in predicted t_air).
        eng_live_a = engine.DigitalTwinEngine(pv_peak_kwp=priors.PV_PEAK_KWP)
        eng_live_b = engine.DigitalTwinEngine(pv_peak_kwp=priors.PV_PEAK_KWP * 0.5)
        live_row: dict[str, Any] = {
            "ts_utc": ts_mar,
            "flags": const.FLAG_AANWEZIG,  # No measurement update -> pure ZOH step.
            "t_out_dak_c": 10.0,
            "v_wind_ms": 2.0,
            "p_pv_w": 1500.0,
            "screen_small_pos": 100.0,
            "screen_large_pos": 100.0,
        }
        eng_live_a.process_5m_window(live_row)
        eng_live_b.process_5m_window(live_row)
        assert (
            eng_live_b.get_zone_snapshot("wk").state.t_air_c
            > eng_live_a.get_zone_snapshot("wk").state.t_air_c + 1e-4
        )


# ============================================================================
# 8. Pure Foundation Leaves (`time_utils`, `zones`) & `house_config.zone_valves`
# ============================================================================
class TestFoundationLeavesAndHouseConfigZoneValves:
    """Covers `domain/time_utils.py`, `domain/zones.py`, and `zone_valves`."""

    def test_time_utils_eu_dst_spring_autumn_next_2300_parsing_and_jsonable(
        self,
    ) -> None:
        # 1. Exact 2026 EU DST transitions (last Sun Mar & Oct at 01:00 UTC).
        dst_start, dst_end = time_utils.eu_dst_bounds_utc(2026)
        assert dst_start == _utc_ts(2026, 3, 29, 1, 0)
        assert dst_end == _utc_ts(2026, 10, 25, 1, 0)

        # Test both ZoneInfo (when installed) and pure-Python EU-DST fallback.
        tz_names = (time_utils.DEFAULT_TZ_NAME, "NonExistent/EuFallback")
        for tz_name in tz_names:
            # Spring gap (2026-03-29): 00:59 UTC -> 01:59 CET; 01:00 UTC -> 03:00 CEST.
            before_gap = time_utils.utc_to_local_dt(
                _utc_ts(2026, 3, 29, 0, 59), tz_name
            )
            at_gap = time_utils.utc_to_local_dt(_utc_ts(2026, 3, 29, 1, 0), tz_name)
            assert (before_gap.hour, before_gap.minute) == (1, 59)
            assert before_gap.utcoffset() == datetime.timedelta(hours=1)
            assert (at_gap.hour, at_gap.minute) == (3, 0)
            assert at_gap.utcoffset() == datetime.timedelta(hours=2)

            # Spring DST calendar day is exactly 23 hours long.
            mid_mar29 = time_utils.local_midnight_utc(
                _utc_ts(2026, 3, 29, 12, 0), tz_name
            )
            mid_mar30 = time_utils.local_midnight_utc(
                _utc_ts(2026, 3, 30, 12, 0), tz_name
            )
            assert mid_mar30 - mid_mar29 == 23 * 3600

            # Autumn fold (2026-10-25 02:30 local): fold=0 (CEST) vs fold=1 (CET).
            ts_fold0 = time_utils.local_wall_to_utc(
                2026, 10, 25, 2, 30, tz_name=tz_name, fold=0
            )
            ts_fold1 = time_utils.local_wall_to_utc(
                2026, 10, 25, 2, 30, tz_name=tz_name, fold=1
            )
            assert ts_fold0 == _utc_ts(2026, 10, 25, 0, 30)
            assert ts_fold1 == _utc_ts(2026, 10, 25, 1, 30)
            assert ts_fold1 - ts_fold0 == 3600

            dt_fold0 = time_utils.utc_to_local_dt(ts_fold0, tz_name)
            dt_fold1 = time_utils.utc_to_local_dt(ts_fold1, tz_name)
            assert (dt_fold0.hour, dt_fold0.minute, dt_fold0.fold) == (2, 30, 0)
            assert dt_fold0.utcoffset() == datetime.timedelta(hours=2)
            assert (dt_fold1.hour, dt_fold1.minute, dt_fold1.fold) == (2, 30, 1)
            assert dt_fold1.utcoffset() == datetime.timedelta(hours=1)

            # Autumn DST calendar day is exactly 25 hours long.
            mid_oct25 = time_utils.local_midnight_utc(
                _utc_ts(2026, 10, 25, 12, 0), tz_name
            )
            mid_oct26 = time_utils.local_midnight_utc(
                _utc_ts(2026, 10, 26, 12, 0), tz_name
            )
            assert mid_oct26 - mid_oct25 == 25 * 3600

            # `compute_next_2300_local_utc`: before vs at/after 23:00 local + DST day.
            assert time_utils.compute_next_2300_local_utc(
                _utc_ts(2026, 1, 15, 21, 30), tz_name
            ) == _utc_ts(2026, 1, 15, 22, 0)
            assert time_utils.compute_next_2300_local_utc(
                _utc_ts(2026, 1, 15, 22, 0), tz_name
            ) == _utc_ts(2026, 1, 16, 22, 0)
            assert time_utils.compute_next_2300_local_utc(
                _utc_ts(2026, 1, 15, 22, 45), tz_name
            ) == _utc_ts(2026, 1, 16, 22, 0)
            assert time_utils.compute_next_2300_local_utc(
                _utc_ts(2026, 3, 29, 10, 0), tz_name
            ) == _utc_ts(2026, 3, 29, 21, 0)

        # 2. `is_finite_float` & `parse_finite_float`.
        assert time_utils.is_finite_float(42) is True
        assert time_utils.is_finite_float(-3.5) is True
        for invalid_float in (True, False, "3.5", math.nan, math.inf):
            assert time_utils.is_finite_float(invalid_float) is False

        assert time_utils.parse_finite_float(42) == 42.0
        assert time_utils.parse_finite_float("3.25") == 3.25
        assert time_utils.parse_finite_float("-0.5") == -0.5
        for bad_val in (
            None,
            True,
            False,
            math.nan,
            math.inf,
            -math.inf,
            "nan",
            "inf",
            "abc",
        ):
            assert time_utils.parse_finite_float(bad_val) is None

        # 3. `to_jsonable` sanitizes NaN/Inf -> None and produces strict JSON.
        payload = {
            "state": contracts.ThermalState(20.5, math.nan, math.inf),
            "zone": zones.ZoneKey.WK,
            "tags": frozenset({"beta", "alpha"}),
            "tuple_vals": (1, -math.inf, True, None),
            "ok_str": "betonbatterij",
        }
        converted = time_utils.to_jsonable(payload)
        assert converted == {
            "state": {"t_air_c": 20.5, "t_floor_c": None, "d_est_w": None},
            "zone": "wk",
            "tags": ["alpha", "beta"],
            "tuple_vals": [1, None, True, None],
            "ok_str": "betonbatterij",
        }
        serialized = json.dumps(converted, allow_nan=False)
        assert json.loads(serialized) == converted

    def test_zones_registry_twin_zone_id_and_hydraulic_sink_key(self) -> None:
        assert len(zones.CANONICAL_ZONE_KEYS) == 9
        assert tuple(zones.ZoneKey) == zones.CANONICAL_ZONE_KEYS
        assert tuple(str(z) for z in zones.CANONICAL_ZONE_KEYS) == (
            const.CANONICAL_ZONE_KEYS
        )
        assert set(zones.ZONE_REGISTRY.keys()) == set(zones.ZoneKey)

        # `twin_zone_id`: only WK -> "wk" and KANTOOR -> "kt"; all others None.
        assert zones.ZoneKey.WK.twin_zone_id == "wk"
        assert zones.ZoneKey.KANTOOR.twin_zone_id == "kt"
        for zk in zones.ZoneKey:
            if zk not in (zones.ZoneKey.WK, zones.ZoneKey.KANTOOR):
                assert zk.twin_zone_id is None

        # `hydraulic_sink_key`: WK -> "bg", all other 8 zones -> str(zk).
        assert zones.ZoneKey.WK.hydraulic_sink_key == "bg"
        for zk in zones.ZoneKey:
            if zk is not zones.ZoneKey.WK:
                assert zk.hydraulic_sink_key == str(zk)

        # Static topology properties and registry immutability.
        assert zones.ZoneKey.WK.hydraulic_groups == ("wk", "gang")
        assert zones.ZoneKey.WK.archetype is zones.ZoneArchetype.BETONBATTERIJ
        assert zones.ZoneKey.WK.manifold_node_id == "bg_heishamon"
        assert zones.ZoneKey.KANTOOR.hydraulic_groups == ("kantoor",)
        assert zones.ZoneKey.KANTOOR.archetype is zones.ZoneArchetype.HYBRIDE_KANTOOR
        assert zones.ZoneKey.KANTOOR.manifold_node_id == "verdeler_2e"
        assert zones.ZoneKey.BADKAMER.spec.default_bathroom_bonus is True
        assert zones.ZoneKey.LOGEERKAMER.spec.guests_controlled is True
        with pytest.raises(TypeError):
            zones.ZONE_REGISTRY[zones.ZoneKey.WK] = zones.ZoneKey.WK.spec  # type: ignore[index]

    def test_house_config_zone_valves_default_single_and_json_override(
        self,
        tmp_path: Path,
    ) -> None:
        # 1. Default config resolves `slaapkamer` to split voor/achter loops.
        default_valves = house_config.HOUSE_ENTITIES.zone_valves
        assert set(default_valves.keys()) == set(const.CANONICAL_ZONE_KEYS)
        assert default_valves["slaapkamer"] == (
            "switch.vloerverwarming_slaapkamer_voor",
            "switch.vloerverwarming_slaapkamer_achter",
        )
        assert default_valves["wk"] == (house_config.HOUSE_ENTITIES.valve_bg,)
        with pytest.raises(TypeError):
            default_valves["wk"] = ("switch.illegal",)  # type: ignore[index]

        # 2. Single combined `valve_slaapkamer` override switches away from split.
        single_cfg = tmp_path / "single_slaapkamer.json"
        single_cfg.write_text(
            json.dumps(
                {
                    "entities": {
                        "valve_slaapkamer": "switch.vloerverwarming_slaapkamer_enkel"
                    }
                }
            ),
            encoding="utf-8",
        )
        ent_single, _ = house_config.load_house_config(single_cfg)
        assert ent_single.zone_valves["slaapkamer"] == (
            "switch.vloerverwarming_slaapkamer_enkel",
        )

        # 3. Custom split loop entity IDs override defaults cleanly.
        split_cfg = tmp_path / "custom_split.json"
        split_cfg.write_text(
            json.dumps(
                {
                    "entities": {
                        "valve_slaapkamer_voor": "switch.slpk_lus_1",
                        "valve_slaapkamer_achter": "switch.slpk_lus_2",
                    }
                }
            ),
            encoding="utf-8",
        )
        ent_split, _ = house_config.load_house_config(split_cfg)
        assert ent_split.zone_valves["slaapkamer"] == (
            "switch.slpk_lus_1",
            "switch.slpk_lus_2",
        )

        # 4. Explicit JSON `zone_valves` overrides (entities.zone_valves +
        #    top-level zone_valves precedence, string & deduplicated list).
        override_cfg = tmp_path / "zone_valves_override.json"
        override_cfg.write_text(
            json.dumps(
                {
                    "entities": {
                        "valve_slaapkamer": "switch.ignored_by_override",
                        "zone_valves": {
                            "slaapkamer": ["switch.ent_a", "switch.ent_b"],
                            "kantoor": "switch.kantoor_ent",
                        },
                    },
                    "zone_valves": {
                        "slaapkamer": [
                            "switch.top_1",
                            "switch.top_2",
                            "switch.top_1",
                        ],
                        "badkamer": "switch.badkamer_top",
                    },
                }
            ),
            encoding="utf-8",
        )
        ent_ovr, _ = house_config.load_house_config(override_cfg)
        assert ent_ovr.zone_valves["slaapkamer"] == (
            "switch.top_1",
            "switch.top_2",
        )
        assert ent_ovr.zone_valves["badkamer"] == ("switch.badkamer_top",)
        assert ent_ovr.zone_valves["kantoor"] == ("switch.kantoor_ent",)

        # 5. Invalid `zone_valves` payloads raise ValueError.
        bad_payloads: tuple[dict[str, Any], ...] = (
            {"zone_valves": {"slaapkamer": []}},
            {"zone_valves": {"slaapkamer": ""}},
            {"zone_valves": {"slaapkamer": 123}},
            {"zone_valves": ["not", "an", "object"]},
        )
        for bad_payload in bad_payloads:
            bad_file = tmp_path / "bad_zv.json"
            bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
            with pytest.raises(ValueError, match="zone_valves"):
                house_config.load_house_config(bad_file)
