"""Unit tests for `evaluation.py` and `DigitalTwinEngine`.

Covers:
1. Bit-exact `LiveHindcastTracker` vs offline 72-step ZOH rollout, warmup
   countdown, `bridge_gap` (`<= 3h` vs `> 3h`), `reseed_from_history`, and JSON
   persistence.
2. Fair parameter-consistent `x_eval(k0)` & `x_prior(k0)` Kalman reconstruction
   (zero initial-state enthalpy jump, independent of stale `t_floor_*_c`).
3. Causal mid-window truncation (`truncate_on_unmodeled_event`, `>= 4.0h` clean)
   preserving afternoon heating runs while stripping `18:15` cooking spikes.
4. `kt` 1-hour split-AC hindcast (`H=12`, stride 2 + `>80 W` rising flank)
   sensitivity to `eta_ac`.
5. Atomic 31-column `telemetry_5m.csv` + `fit_report.json` export.
6. `DigitalTwinEngine` online pipeline, coast/preheat, sink/COP queries, and
   state persistence (`to_state_dict` / `from_state_dict`).
"""

from __future__ import annotations

import csv
import dataclasses
import datetime
import json
import math
import pathlib
from collections.abc import Sequence

import pytest

from custom_components.betonbatterij import const
from custom_components.betonbatterij.domain import contracts
from custom_components.betonbatterij.domain.calibration import (
    evaluation,
    kalman_tape,
    pipeline,
    preprocessing,
)
from custom_components.betonbatterij.domain.physics import cop
from custom_components.betonbatterij.domain.twin import (
    engine,
    hydraulics,
    live_hindcast,
    priors,
    zoh_kalman,
)
from custom_components.betonbatterij.telemetry import telemetry_export
from tests._synthetic_data import generate_synthetic_columns


def _generate_synthetic_columns(
    n_days: int,
    params_wk: contracts.ZoneParameters,
    params_kt: contracts.ZoneParameters,
    *,
    inject_evening_cooking_wk: bool = False,
    start_ts_utc: int | None = None,
) -> dict[str, list[float | int]]:
    """Generates multi-day 5-minute RingBuffer columns via shared helper."""
    return generate_synthetic_columns(
        n_days,
        params_wk,
        params_kt,
        profile="evaluation",
        inject_evening_cooking_wk=inject_evening_cooking_wk,
        start_ts_utc=start_ts_utc,
    )


def _slice_cols(
    cols: dict[str, list[float | int]], n_rows: int
) -> dict[str, list[float | int]]:
    """Returns a shallow-copied prefix slice so cached fixtures stay immutable."""
    return {k: list(v[:n_rows]) for k, v in cols.items()}


@pytest.fixture(scope="module")
def default_eval_cols_6d() -> dict[str, list[float | int]]:
    """Cached 6-day default-prior evaluation columns (treat as read-only)."""
    return _generate_synthetic_columns(
        n_days=6,
        params_wk=priors.DAY1_PRIORS_WK,
        params_kt=priors.DAY1_PRIORS_KT,
    )


def test_live_hindcast_tracker_warmup_and_bit_exact_rollout() -> None:
    """Verifies `LiveHindcastTracker` matches offline 72-step ZOH bit-for-bit."""
    params = priors.DAY1_PRIORS_WK
    tracker = live_hindcast.LiveHindcastTracker(
        horizon_steps=live_hindcast.HORIZON_6H_STEPS
    )

    n_steps = 110
    posteriors: list[contracts.ThermalState] = []
    exogs: list[contracts.ExogenousStepInput] = []
    q_fhs: list[float] = []

    st = contracts.ThermalState(t_air_c=19.5, t_floor_c=21.0, d_est_w=120.0)
    for k in range(n_steps):
        ex = contracts.ExogenousStepInput(
            t_out_c=2.0 + 3.0 * math.sin(k * 0.07),
            v_wind_ms=3.5,
            i_sol_wm2=180.0 if 30 <= k <= 65 else 0.0,
            t_down_c=10.5,
            q_int_known_w=65.0,
            t_up_c=18.0,
        )
        q_fh = 2400.0 if (10 <= k < 35) else 0.0
        if k > 0:
            st = zoh_kalman.propagate_open_loop_step(
                state=st,
                params=params,
                exog=ex,
                q_fh_w=q_fh,
                q_ac_w=0.0,
                dt_s=300.0,
            )
            st = contracts.ThermalState(
                t_air_c=st.t_air_c + 0.01 * math.cos(k),
                t_floor_c=st.t_floor_c + 0.003 * math.sin(k),
                d_est_w=st.d_est_w + 5.0 * math.sin(k * 0.3),
            )
        posteriors.append(st)
        exogs.append(ex)
        q_fhs.append(q_fh)

    for k in range(n_steps):
        pub_c, warmup_min = tracker.step(
            posteriors[k], params, exogs[k], q_fhs[k], 0.0, dt_s=300.0
        )
        if k < live_hindcast.HORIZON_6H_STEPS:
            assert pub_c is None
            assert warmup_min == (live_hindcast.HORIZON_6H_STEPS - k) * 5
        else:
            assert warmup_min == 0
            assert pub_c is not None
            assert len(tracker) == live_hindcast.HORIZON_6H_STEPS

            k0 = k - live_hindcast.HORIZON_6H_STEPS
            st_off = posteriors[k0]
            for s in range(1, live_hindcast.HORIZON_6H_STEPS + 1):
                st_off = zoh_kalman.propagate_open_loop_step(
                    state=st_off,
                    params=params,
                    exog=exogs[k0 + s],
                    q_fh_w=q_fhs[k0 + s],
                    q_ac_w=0.0,
                    dt_s=300.0,
                )

            assert pub_c == round(st_off.t_air_c, 2)


def test_live_hindcast_tracker_bridge_gap_reseed_and_persistence() -> None:
    """Verifies `to_dict`/`from_dict`, `bridge_gap`, and `reseed_from_history`."""
    params = priors.DAY1_PRIORS_WK
    tracker = live_hindcast.LiveHindcastTracker()
    ex = contracts.ExogenousStepInput(
        t_out_c=4.0,
        v_wind_ms=2.0,
        i_sol_wm2=0.0,
        t_down_c=10.5,
        q_int_known_w=50.0,
        t_up_c=18.0,
    )
    st = contracts.ThermalState(t_air_c=20.0, t_floor_c=21.5, d_est_w=0.0)

    hist_records: list[live_hindcast.HindcastReseedStep] = []
    pub: float | None = None
    rem = 0
    for _ in range(75):
        st = zoh_kalman.propagate_open_loop_step(
            state=st,
            params=params,
            exog=ex,
            q_fh_w=0.0,
            q_ac_w=0.0,
            dt_s=300.0,
        )
        pub, rem = tracker.step(st, params, ex, 0.0, 0.0, 300.0)
        hist_records.append(
            live_hindcast.HindcastReseedStep(
                posterior_state=st,
                exog=ex,
                q_fh_w=0.0,
                q_ac_w=0.0,
                dt_s=300.0,
            )
        )

    assert pub is not None
    assert rem == 0

    restored = live_hindcast.LiveHindcastTracker.from_dict(tracker.to_dict())
    assert len(restored) == live_hindcast.HORIZON_6H_STEPS
    assert restored.last_published_c == tracker.last_published_c

    # Short restart gap (15 min <= 3h) preserves the 6h comparison line
    restored.bridge_gap(900.0, params, ex, q_fh_avg_w=0.0)
    next_pub, next_rem = restored.step(st, params, ex, 0.0, 0.0, 300.0)
    assert next_pub is not None
    assert next_rem == 0

    # Long outage (> 3h = 14400s) clears the queue safely
    restored.bridge_gap(14400.0, params, ex, q_fh_avg_w=0.0)
    assert len(restored) == 0
    assert restored.last_published_c is None

    # Reseed from 75-step history under updated parameters restores output
    params_new = dataclasses.replace(params, h_loss_w_k=85.0)
    reseeded_val = restored.reseed_from_history(hist_records, params_new)
    assert reseeded_val is not None
    assert len(restored) == live_hindcast.HORIZON_6H_STEPS
    assert reseeded_val < pub


def test_fair_x_prior_reconstruction_zero_enthalpy_jump() -> None:
    """Verifies `evaluate_14d_hindcast` reconstructs `x_prior(k0)` cleanly."""
    true_wk = dataclasses.replace(
        priors.DAY1_PRIORS_WK,
        c_floor_wh_k=4600.0,
        r_fh_k_kw=2.15,
        h_loss_w_k=49.0,
        a_sol_m2=4.10,
        k_hx_w_k=218.0,
    )
    cols = _generate_synthetic_columns(
        n_days=7, params_wk=true_wk, params_kt=priors.DAY1_PRIORS_KT
    )

    rep_clean = evaluation.evaluate_14d_hindcast(
        cols, "wk", true_wk, priors.DAY1_PRIORS_WK
    )
    assert rep_clean.overall_6h.n_windows > 20
    assert rep_clean.overall_6h.rmse_end_c is not None
    assert rep_clean.overall_6h.prior_rmse_end_c is not None
    assert rep_clean.overall_6h.rmse_end_c < 0.06
    assert rep_clean.overall_6h.prior_rmse_end_c > rep_clean.overall_6h.rmse_end_c
    assert (rep_clean.overall_6h.skill_score_pct or 0.0) > 50.0

    # Poison `t_floor_wk_c` with +8.0 °C offset: evaluation must be 100% immune
    cols_poisoned = {k: list(v) for k, v in cols.items()}
    cols_poisoned["t_floor_wk_c"] = [float(v) + 8.0 for v in cols["t_floor_wk_c"]]
    rep_poisoned = evaluation.evaluate_14d_hindcast(
        cols_poisoned, "wk", true_wk, priors.DAY1_PRIORS_WK
    )

    assert math.isclose(
        rep_clean.overall_6h.rmse_end_c,
        rep_poisoned.overall_6h.rmse_end_c or 0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        rep_clean.overall_6h.prior_rmse_end_c,
        rep_poisoned.overall_6h.prior_rmse_end_c or 0.0,
        abs_tol=1e-9,
    )

    # Short history < 48h gracefully returns empty metrics without error
    short_cols = {k: v[:400] for k, v in cols.items()}
    rep_short = evaluation.evaluate_14d_hindcast(
        short_cols, "wk", true_wk, priors.DAY1_PRIORS_WK
    )
    assert rep_short.overall_6h.n_windows == 0
    assert rep_short.overall_6h.rmse_end_c is None


def test_causal_mid_window_truncation_on_evening_cooking_spike(
    default_eval_cols_6d: dict[str, list[float | int]],
) -> None:
    """Verifies afternoon heating windows truncate causally before cooking."""
    true_wk = priors.DAY1_PRIORS_WK
    cols_cook = _generate_synthetic_columns(
        n_days=6,
        params_wk=true_wk,
        params_kt=priors.DAY1_PRIORS_KT,
        inject_evening_cooking_wk=True,
    )

    rep = evaluation.evaluate_14d_hindcast(
        cols_cook,
        "wk",
        true_wk,
        dataclasses.replace(true_wk, h_loss_w_k=95.0),
    )
    heat_metrics = rep.by_regime["heating_and_coast"]

    assert heat_metrics.n_windows >= 2
    assert heat_metrics.rmse_end_c is not None
    assert heat_metrics.rmse_end_c < 0.24

    cols_win = {k: list(v) for k, v in default_eval_cols_6d.items()}
    cols_win["flags"][900] = int(cols_win["flags"][900]) | const.FLAG_OPEN_WIN_WK
    rep_win = evaluation.evaluate_14d_hindcast(
        cols_win, "wk", true_wk, priors.DAY1_PRIORS_WK
    )
    assert rep_win.overall_6h.n_windows >= 10


def test_airco_heating_1h_hindcast_sensitivity_and_flank_trigger() -> None:
    """Verifies `kt` 1h AC hindcast (`H=12`) captures `eta_ac` sensitivity."""
    true_kt = dataclasses.replace(priors.DAY1_PRIORS_KT, eta_ac=4.35)
    wrong_kt = dataclasses.replace(priors.DAY1_PRIORS_KT, eta_ac=2.40)

    cols = _generate_synthetic_columns(
        n_days=6,
        params_wk=priors.DAY1_PRIORS_WK,
        params_kt=true_kt,
    )

    rep_true = evaluation.evaluate_14d_hindcast(cols, "kantoor", true_kt, wrong_kt)
    rep_wrong = evaluation.evaluate_14d_hindcast(
        cols, "kantoor", wrong_kt, priors.DAY1_PRIORS_KT
    )

    ac_true = rep_true.by_regime["airco_heating_1h"]
    ac_wrong = rep_wrong.by_regime["airco_heating_1h"]

    assert ac_true.horizon_steps == live_hindcast.HORIZON_AC_1H_STEPS == 12
    assert ac_true.n_windows >= 2
    assert ac_true.rmse_end_c is not None
    assert ac_wrong.rmse_end_c is not None
    assert ac_true.rmse_end_c < 0.08
    assert ac_wrong.rmse_end_c > 0.25
    assert (ac_wrong.bias_end_c or 0.0) < -0.20
    assert (ac_true.skill_score_pct or 0.0) > 60.0


def test_atomic_export_csv_31_columns_and_fit_report_json(
    tmp_path: pathlib.Path,
    default_eval_cols_6d: dict[str, list[float | int]],
) -> None:
    """Verifies atomic export writes 31 CSV columns + `fit_report.json`."""
    cols = _slice_cols(default_eval_cols_6d, 3 * const.STEPS_PER_DAY)
    eng = engine.DigitalTwinEngine()
    pipeline.replay_48h_from_columns(eng, cols)
    pipeline.refresh_14d_evaluation(eng, cols)

    csv_path, json_path = telemetry_export.export_engine_diagnostics(
        eng, tmp_path, cols
    )
    assert pathlib.Path(csv_path).is_file()
    assert pathlib.Path(json_path).is_file()
    assert not (tmp_path / "telemetry_5m.csv.tmp").exists()
    assert not (tmp_path / "fit_report.json.tmp").exists()

    with open(csv_path, encoding="utf-8", newline="") as f_csv:
        rows = list(csv.reader(f_csv))

    assert len(rows[0]) == 31
    assert tuple(rows[0]) == telemetry_export.CSV_EXPORT_COLUMNS
    assert "t_surf_wk_c" in rows[0]
    assert "t_surf_kt_c" in rows[0]
    assert "p_wp_raw_el_w" in rows[0]
    assert "f_comp_hz" in rows[0]
    assert len(rows) == 1 + len(cols["ts_utc"])

    with open(json_path, encoding="utf-8") as f_js:
        report = json.load(f_js)

    assert report["ringbuffer"]["n_rows"] == len(cols["ts_utc"])
    assert "wk" in report["zones"]
    assert "kantoor" in report["zones"]
    assert report["zones"]["wk"]["evaluation_14d"] is not None

    csv2, json2 = telemetry_export.export_csv_and_report(
        tmp_path / "sub", {k: v[:20] for k, v in cols.items()}, report
    )
    assert pathlib.Path(csv2).is_file()
    assert pathlib.Path(json2).is_file()

    # Verify calibrated `gang` K_hx in `fit_report["k_hx_by_group_w_k"]` is
    # preserved during CSV export (higher gang K_hx raises `q_sec_tot_w`).
    report_high_gang = dict(report)
    report_high_gang["k_hx_by_group_w_k"] = {
        **report["k_hx_by_group_w_k"],
        "gang": 220.0,
    }
    csv3, _ = telemetry_export.export_csv_and_report(
        tmp_path / "sub_gang", cols, report_high_gang
    )
    with (
        open(csv_path, encoding="utf-8", newline="") as f1,
        open(csv3, encoding="utf-8", newline="") as f3,
    ):
        r1 = list(csv.reader(f1))
        r3 = list(csv.reader(f3))
    q_tot_idx = r1[0].index("q_sec_tot_w")
    q_tot_base = sum(float(row[q_tot_idx]) for row in r1[1:])
    q_tot_gang = sum(float(row[q_tot_idx]) for row in r3[1:])
    assert q_tot_gang > q_tot_base


def test_digital_twin_engine_online_planning_and_persistence_api() -> None:
    """Verifies `DigitalTwinEngine` online pipeline, coast/preheat, & persistence."""
    eng = engine.DigitalTwinEngine()

    base_ts = int(
        datetime.datetime(2026, 1, 15, 6, 0, 0, tzinfo=datetime.UTC).timestamp()
    )
    out: dict[str, float] = {}
    for step_i in range(80):
        out = eng.process_5m_window(
            {
                "ts_utc": base_ts + step_i * 300,
                "flags": (
                    const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG
                ),
                "t_out_dak_c": 2.0,
                "v_wind_ms": 3.0,
                "p_pv_w": 0.0,
                "t_air_wk_c": 19.6 + 0.005 * step_i,
                "t_air_kantoor_c": 18.8,
                "u_pump_sec": 1.0 if step_i < 40 else 0.0,
                "u_eff_bg": 1.0 if step_i < 40 else 0.0,
                "v_prim_l_min": 14.0 if step_i < 40 else 0.0,
                "p_prim_th_w": 3000.0 if step_i < 40 else 0.0,
                "f_comp_hz": 20.0 if step_i < 40 else 0.0,
                "t_buf_top_start_c": 31.0,
                "t_buf_top_end_c": 31.0,
                "t_buf_bot_start_c": 28.0,
                "t_buf_bot_end_c": 28.0,
            }
        )

    for key in (
        "t_floor_wk_c",
        "d_est_wk_w",
        "q_fh_wk_w",
        "t_hind6h_wk_c",
        "t_floor_kt_c",
        "d_est_kt_w",
        "q_fh_kt_w",
        "t_hind6h_kt_c",
    ):
        assert math.isfinite(out[key])

    snap_wk = eng.get_zone_snapshot("wk")
    assert snap_wk.t_hindcast_6h_c is not None

    forecast_6h = [
        contracts.ExogenousStepInput(
            t_out_c=4.0,
            v_wind_ms=2.5,
            i_sol_wm2=0.0,
            t_down_c=10.5,
            q_int_known_w=50.0,
            t_up_c=18.5,
        )
        for _ in range(72)
    ]
    coast_charged = eng.estimate_coast_duration(
        "wk",
        floor_temp_min_air_c=19.5,
        exog_forecast=forecast_6h,
        initial_state=contracts.ThermalState(t_air_c=19.8, t_floor_c=25.5, d_est_w=0.0),
    )
    assert coast_charged.peak_t_air_overshoot_c > 19.95
    assert coast_charged.coast_duration_min == 360

    coast_cooking_illusion = eng.estimate_coast_duration(
        "wk",
        floor_temp_min_air_c=19.5,
        exog_forecast=forecast_6h,
        initial_state=contracts.ThermalState(
            t_air_c=20.1, t_floor_c=19.0, d_est_w=750.0
        ),
    )
    assert coast_cooking_illusion.coast_duration_min < coast_charged.coast_duration_min

    fc_kt = [
        contracts.ExogenousStepInput(
            t_out_c=3.0,
            v_wind_ms=2.5,
            i_sol_wm2=0.0,
            t_down_c=18.0,
            q_int_known_w=0.0,
            t_up_c=0.0,
        )
        for _ in range(72)
    ]
    st_cold_kt = contracts.ThermalState(t_air_c=17.5, t_floor_c=18.0, d_est_w=0.0)
    pre_floor = eng.estimate_preheat_lead_time(
        "kantoor",
        target_temp_c=19.5,
        exog_forecast=fc_kt,
        t_supply_sec_c=35.0,
        p_el_ac_w=0.0,
        initial_state=st_cold_kt,
    )
    pre_hybrid = eng.estimate_preheat_lead_time(
        "kantoor",
        target_temp_c=19.5,
        exog_forecast=fc_kt,
        t_supply_sec_c=35.0,
        p_el_ac_w=550.0,
        initial_state=st_cold_kt,
    )
    assert pre_hybrid.reachable is True
    assert pre_hybrid.lead_time_min % 5 == 0
    assert pre_hybrid.lead_time_min < pre_floor.lead_time_min
    st_check = st_cold_kt
    for exog in fc_kt[: pre_hybrid.lead_time_min // 5]:
        st_check = eng._simulate_step(
            "kantoor",
            st_check,
            exog,
            actuator=contracts.ActuatorStepInput(
                t_supply_sec_c=35.0, u_eff=1.0, p_el_ac_w=550.0
            ),
            dt_s=300.0,
        ).state
    assert st_check.t_air_c >= 19.5

    # Side-effect-free check: snapshot must remain identical after simulations
    assert eng.get_zone_snapshot("wk") == snap_wk

    sink_w = eng.estimate_total_sink_capacity_w(32.0, ["wk", "gang", "kantoor"])
    assert sink_w > 1500.0
    assert 2.5 < cop.predict_cop_cv(eng.cop_params, 7.0, 28.0, 80.0) < 6.5
    assert 1.0 <= eng.predict_cop_dhw(5.0, 40.0, 55.0, 85.0) < 5.0

    eng.update_flow_rates({"wk": 5.5})
    saved = eng.to_state_dict()
    eng2 = engine.DigitalTwinEngine.from_state_dict(saved)
    assert math.isclose(
        eng2.get_zone_snapshot("wk").state.t_floor_c,
        snap_wk.state.t_floor_c,
        abs_tol=1e-9,
    )

    # Hardening: `None` values from JSON NaN sanitization never raise TypeError.
    sanitized_none = dict(saved)
    sanitized_none["last_q_fh_wk_w"] = None
    sanitized_none["last_q_fh_kantoor_w"] = None
    sanitized_none["posterior_std_wk"] = {"h_loss_w_k": None, "r_fh_k_kw": 0.1}
    sanitized_none["posterior_std_kantoor"] = {"h_loss_w_k": None}
    sanitized_none["corr_wk"] = {"h_loss_w_k": {"h_loss_w_k": 1.0, "a": None}}
    sanitized_none["corr_kantoor"] = {"h_loss_w_k": {"h_loss_w_k": None}}
    eng3 = engine.DigitalTwinEngine.from_state_dict(sanitized_none)
    assert eng3.get_zone_snapshot("wk").q_fh_now_w == 0.0
    assert eng3.get_zone_fit_diagnostics("wk")["posterior_std"] == {"r_fh_k_kw": 0.1}


def test_from_state_dict_zone_khx_overrides_hydraulics() -> None:
    """`params_{zone}.k_hx_w_k` overrides hydraulics while keeping other groups."""
    eng = engine.DigitalTwinEngine()
    conflict_state = eng.to_state_dict()
    conflict_state["hydraulics"]["k_hx_by_group_w_k"]["wk"] = 111.0
    conflict_state["hydraulics"]["k_hx_by_group_w_k"]["gang"] = 155.0
    conflict_state["params_wk"] = {
        **conflict_state["params_wk"],
        "k_hx_w_k": 222.0,
    }
    eng_conflict = engine.DigitalTwinEngine.from_state_dict(conflict_state)
    assert eng_conflict.hydraulics.k_hx_by_group_w_k["wk"] == pytest.approx(222.0)
    assert eng_conflict.get_zone_snapshot("wk").params.k_hx_w_k == pytest.approx(222.0)
    assert eng_conflict.hydraulics.k_hx_by_group_w_k["gang"] == pytest.approx(155.0)


def test_from_state_dict_rescales_khx_for_live_flow_override() -> None:
    """Live `flow_rates_l_min` override rescales persisted `K_hx` via eps-NTU."""
    eng = engine.DigitalTwinEngine(flow_rates_l_min={"wk": 4.0, "kantoor": 2.0})
    saved = eng.to_state_dict()
    saved_wk_khx = float(saved["hydraulics"]["k_hx_by_group_w_k"]["wk"])
    saved_kt_khx = float(saved["hydraulics"]["k_hx_by_group_w_k"]["kantoor"])
    live_flows = {"wk": 6.0, "kantoor": 2.0}

    restored = engine.DigitalTwinEngine.from_state_dict(
        saved,
        flow_rates_l_min=live_flows,
        min_param_epoch=7,
    )
    expected_wk_khx = hydraulics.scale_k_hx_eps_ntu(saved_wk_khx, 4.0, 6.0)
    assert restored.hydraulics.flow_rates_l_min["wk"] == pytest.approx(6.0)
    assert restored.hydraulics.k_hx_by_group_w_k["wk"] == pytest.approx(expected_wk_khx)
    assert restored.get_zone_snapshot("wk").params.k_hx_w_k == pytest.approx(
        expected_wk_khx
    )
    assert restored.hydraulics.k_hx_by_group_w_k["kantoor"] == pytest.approx(
        saved_kt_khx
    )
    assert restored.param_epoch > 7


def test_compute_train_holdout_split_80d_lts_plus_10d_raw() -> None:
    """Verifies raw-aware train/holdout split on LTS + raw histories."""
    n_lts = 80 * const.STEPS_PER_DAY
    n_raw = 10 * const.STEPS_PER_DAY
    n_tot = n_lts + n_raw
    t0 = 1_760_000_000
    cols: dict[str, Sequence[float | int]] = {
        "ts_utc": [t0 + k * const.DT_STEP_S for k in range(n_tot)],
        "flags": [const.FLAG_LTS_BACKFILL] * n_lts + [0] * n_raw,
    }
    train_end = preprocessing.compute_train_holdout_split(cols)
    # 65% of 10d raw (= 6.5d = 1872 rows) in train, 35% (= 3.5d = 1008) holdout
    assert train_end == n_tot - round(0.35 * n_raw)
    assert train_end == n_lts + (n_raw - 1008)
    assert sum(1 for f in cols["flags"][:train_end] if f == 0) == 1872
    assert all(f == 0 for f in cols["flags"][train_end:])

    # Case A: >= 28d raw -> standard 14-day holdout
    n_35d = 35 * const.STEPS_PER_DAY
    cols_a = {
        "ts_utc": [t0 + k * const.DT_STEP_S for k in range(n_35d)],
        "flags": [0] * n_35d,
    }
    assert (
        preprocessing.compute_train_holdout_split(cols_a)
        == n_35d - evaluation.EVAL_14D_STEPS
    )

    # Case C1: 1..4d raw (7d LTS + 3d raw = 10d) -> 65/35 raw-tail split
    n_7d = 7 * const.STEPS_PER_DAY
    n_3d = 3 * const.STEPS_PER_DAY
    cols_c1 = {
        "ts_utc": [t0 + k * const.DT_STEP_S for k in range(n_7d + n_3d)],
        "flags": [const.FLAG_LTS_BACKFILL] * n_7d + [0] * n_3d,
    }
    assert preprocessing.compute_train_holdout_split(cols_c1) == (
        (n_7d + n_3d) - round(0.35 * n_3d)
    )

    # Case C2: < 1d raw (9.5d LTS + 0.5d raw = 10d) -> 70/30 fallback
    n_95d = int(9.5 * const.STEPS_PER_DAY)
    n_05d = int(0.5 * const.STEPS_PER_DAY)
    cols_c2 = {
        "ts_utc": [t0 + k * const.DT_STEP_S for k in range(n_95d + n_05d)],
        "flags": [const.FLAG_LTS_BACKFILL] * n_95d + [0] * n_05d,
    }
    assert preprocessing.compute_train_holdout_split(cols_c2) == int(
        0.70 * (n_95d + n_05d)
    )


def test_simulate_step_gamma_cal_and_horizon_stepper_scaling(
    default_eval_cols_6d: dict[str, list[float | int]],
) -> None:
    """Verifies `gamma_cal` scaling in `_simulate_step` and pure 14d report."""
    eng = engine.DigitalTwinEngine()
    st0 = contracts.ThermalState(t_air_c=19.5, t_floor_c=21.0, d_est_w=0.0)
    ex = contracts.ExogenousStepInput(t_out_c=3.0)

    eng.hydraulics.gamma_cal = 1.0
    res_sup_1 = eng._simulate_step(
        "wk",
        st0,
        ex,
        contracts.ActuatorStepInput(t_supply_sec_c=31.0, u_eff=1.0),
    )
    res_qfh_1 = eng._simulate_step(
        "wk", st0, ex, contracts.ActuatorStepInput(q_fh_w=1500.0)
    )

    eng.hydraulics.gamma_cal = 1.20
    res_sup_12 = eng._simulate_step(
        "wk",
        st0,
        ex,
        contracts.ActuatorStepInput(t_supply_sec_c=31.0, u_eff=1.0),
    )
    res_qfh_12 = eng._simulate_step(
        "wk", st0, ex, contracts.ActuatorStepInput(q_fh_w=1500.0)
    )

    # Supply-temp heating scales by gamma_cal; explicit q_fh_w stays unchanged
    assert math.isclose(
        res_sup_12.q_fh_applied_w,
        1.20 * res_sup_1.q_fh_applied_w,
        rel_tol=1e-9,
    )
    assert res_qfh_12.q_fh_applied_w == res_qfh_1.q_fh_applied_w == 1500.0

    # Public pure wrapper compute_14d_evaluation_reports
    cols = _slice_cols(default_eval_cols_6d, 4 * const.STEPS_PER_DAY)
    ctx = eng.capture_calibration_context()
    rep_wk, rep_kt = pipeline.compute_14d_evaluation_reports(cols, ctx)
    assert rep_wk.zone == "wk"
    assert rep_kt.zone == "kantoor"
    assert rep_wk.overall_6h.n_windows > 0
    assert (
        eng.zone_runtime("wk").eval_report is None
    )  # Pure: does not mutate engine state


def test_engine_migration_48h_replay_gamma_cal_and_solver_export(
    default_eval_cols_6d: dict[str, list[float | int]],
) -> None:
    """Verifies v0.1.0 migration and 48h `gamma_cal` replay."""
    # 1. `from_state_dict` migrates `kt.h_down_w_k` (75.0 -> 40.0) and fixed
    #    non-fitted constants while preserving learned 2R2C parameters.
    eng = engine.DigitalTwinEngine()
    v010_state = eng.to_state_dict()
    v010_state["params_kantoor"] = {
        **priors.DAY1_PRIORS_KT.to_dict(),
        "h_down_w_k": 75.0,
        "c_air_wh_k": 260.0,
        "h_loss_w_k": 19.5,
        "c_floor_wh_k": 2050.0,
        "eta_ac": 4.15,
        "k_hx_w_k": 58.0,
    }
    v010_state["params_wk"] = {
        **priors.DAY1_PRIORS_WK.to_dict(),
        "h_up_w_k": 145.0,
        "h_loss_w_k": 53.5,
    }
    eng_migrated = engine.DigitalTwinEngine.from_state_dict(v010_state)
    kt_p = eng_migrated.get_zone_snapshot("kantoor").params
    wk_p = eng_migrated.get_zone_snapshot("wk").params
    assert kt_p.h_down_w_k == priors.DAY1_PRIORS_KT.h_down_w_k == 40.0
    assert kt_p.c_air_wh_k == priors.DAY1_PRIORS_KT.c_air_wh_k
    assert kt_p.h_loss_w_k == 19.5
    assert kt_p.c_floor_wh_k == 2050.0
    assert kt_p.eta_ac == 4.15
    assert kt_p.k_hx_w_k == 58.0
    assert wk_p.h_up_w_k == priors.DAY1_PRIORS_WK.h_up_w_k == 120.0
    assert wk_p.h_loss_w_k == 53.5

    # 2. `replay_48h_from_columns` preserves `gamma_cal != 1.0` and proxies
    cols = _slice_cols(default_eval_cols_6d, 2 * const.STEPS_PER_DAY)
    # Force steady 20 Hz BG-solo CV run on final 12 steps with ~1.18x power
    for k in range(len(cols["ts_utc"]) - 12, len(cols["ts_utc"])):
        cols["flags"][k] = (
            const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_PUMP_SEC_ON
        )
        cols["u_pump_sec"][k] = 1.0
        cols["u_eff_bg"][k] = 1.0
        cols["u_eff_kantoor"][k] = 0.0
        cols["f_comp_hz"][k] = 20.0
        cols["v_prim_l_min"][k] = 15.0
        cols["t_buf_top_start_c"][k] = 33.0
        cols["t_buf_top_end_c"][k] = 33.0
        cols["t_buf_bot_start_c"][k] = 30.0
        cols["t_buf_bot_end_c"][k] = 30.0
        cols["p_prim_th_w"][k] = 5600.0

    hist_ref = preprocessing.preprocess_history_columns(cols)
    assert hist_ref.final_gamma_cal > 1.05

    eng_replay = engine.DigitalTwinEngine()
    pipeline.replay_48h_from_columns(eng_replay, cols)
    assert math.isclose(
        eng_replay.hydraulics.gamma_cal,
        hist_ref.final_gamma_cal,
        rel_tol=1e-9,
    )
    assert eng_replay.hydraulics.gamma_cal > 1.05
    assert eng_replay.hydraulics.t_floor_proxy_c == hist_ref.final_t_floor_proxy_c


def test_buffer_offsets_hindcast_export_and_flow_khx_scaling(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies `buffer_offsets` in hindcast & CSV export + `K_hx` scaling."""
    true_wk = dataclasses.replace(
        priors.DAY1_PRIORS_WK,
        h_loss_w_k=48.0,
        k_hx_w_k=220.0,
    )
    cols = _generate_synthetic_columns(
        n_days=6,
        params_wk=true_wk,
        params_kt=priors.DAY1_PRIORS_KT,
    )
    # Inject passive buffer harvesting steps (`f_comp_hz=0`, `p_prim_th_w=0`)
    # during active pump windows so `Q_fh` directly depends on `t_buf_top_c`.
    for k in range(len(cols["ts_utc"])):
        if float(cols["u_pump_sec"][k]) > 0.5 and (k % 3) == 0:
            cols["f_comp_hz"][k] = 0.0
            cols["p_prim_th_w"][k] = 0.0
            cols["v_prim_l_min"][k] = 0.0
            cols["flags"][k] = int(cols["flags"][k]) | const.FLAG_Z1_OFF_HARVEST

    cal_offsets = contracts.BufferSensorOffsets(
        buf_top_offset_c=2.2,
        buf_bot_offset_c=priors.BUF_BOT_SENSOR_OFFSET_C - 0.9,
    )
    cols_shifted: dict[str, list[float | int]] = {k: list(v) for k, v in cols.items()}
    cols_shifted["t_buf_top_start_c"] = [
        float(v) - 2.2 for v in cols["t_buf_top_start_c"]
    ]
    cols_shifted["t_buf_top_end_c"] = [float(v) - 2.2 for v in cols["t_buf_top_end_c"]]
    cols_shifted["t_buf_bot_start_c"] = [
        float(v) + 0.9 for v in cols["t_buf_bot_start_c"]
    ]
    cols_shifted["t_buf_bot_end_c"] = [float(v) + 0.9 for v in cols["t_buf_bot_end_c"]]
    cols_shifted.pop("q_fh_wk_w", None)

    # 1. `evaluate_14d_hindcast(..., buffer_offsets=cal_offsets)` recovers exact
    #    eval RMSE while keeping `hist_prior` strictly on `DAY1_BUFFER_OFFSETS`.
    rep_ref = evaluation.evaluate_14d_hindcast(
        cols,
        "wk",
        true_wk,
        priors.DAY1_PRIORS_WK,
        buffer_offsets=priors.DAY1_BUFFER_OFFSETS,
    )
    rep_cal = evaluation.evaluate_14d_hindcast(
        cols_shifted,
        "wk",
        true_wk,
        priors.DAY1_PRIORS_WK,
        buffer_offsets=cal_offsets,
    )
    rep_uncal = evaluation.evaluate_14d_hindcast(
        cols_shifted,
        "wk",
        true_wk,
        priors.DAY1_PRIORS_WK,
        buffer_offsets=priors.DAY1_BUFFER_OFFSETS,
    )
    assert rep_ref.overall_6h.rmse_end_c is not None
    assert rep_cal.overall_6h.rmse_end_c is not None
    assert rep_uncal.overall_6h.rmse_end_c is not None
    assert math.isclose(
        rep_cal.overall_6h.rmse_end_c,
        rep_ref.overall_6h.rmse_end_c,
        abs_tol=1e-9,
    )
    assert rep_uncal.overall_6h.rmse_end_c > rep_cal.overall_6h.rmse_end_c
    # `hist_prior` must NOT leak `cal_offsets` (prior RMSE differs vs unshifted)
    assert rep_cal.overall_6h.prior_rmse_end_c is not None
    assert rep_ref.overall_6h.prior_rmse_end_c is not None
    assert not math.isclose(
        rep_cal.overall_6h.prior_rmse_end_c,
        rep_ref.overall_6h.prior_rmse_end_c,
        abs_tol=1e-4,
    )

    # Shared HistoryCache isolates entries by `(buffer_offsets, k_hx)` cleanly
    shared_cache = kalman_tape.HistoryCache(cols_shifted)
    # Prime cache with Day-1 offsets and calibrated offsets in reversed roles
    shared_cache.get(
        0,
        len(cols_shifted["ts_utc"]),
        k_hx_by_group={"wk": true_wk.k_hx_w_k},
        buffer_offsets=priors.DAY1_BUFFER_OFFSETS,
    )
    shared_cache.get(
        0,
        len(cols_shifted["ts_utc"]),
        k_hx_by_group=priors.DAY1_K_HX_BY_GROUP_W_K,
        buffer_offsets=cal_offsets,
    )
    rep_recomp = evaluation.evaluate_14d_hindcast(
        cols_shifted,
        "wk",
        true_wk,
        priors.DAY1_PRIORS_WK,
        buffer_offsets=cal_offsets,
        history_cache=shared_cache,
    )
    assert math.isclose(
        rep_recomp.overall_6h.rmse_end_c or 0.0,
        rep_cal.overall_6h.rmse_end_c,
        abs_tol=1e-9,
    )
    assert math.isclose(
        rep_recomp.overall_6h.prior_rmse_end_c or 0.0,
        rep_cal.overall_6h.prior_rmse_end_c,
        abs_tol=1e-9,
    )

    # 2. `export_engine_diagnostics` applies calibrated `buffer_offsets` to CSV columns
    eng_exp = engine.DigitalTwinEngine()
    eng_exp.zone_runtime("wk").set_params(true_wk)
    eng_exp.hydraulics.update_k_hx({"wk": true_wk.k_hx_w_k})
    eng_exp.hydraulics.update_buffer_offsets(cal_offsets)
    short_ref = {k: v[:48] for k, v in cols.items() if k != "q_fh_wk_w"}
    short_shf = {k: v[:48] for k, v in cols_shifted.items()}
    eng_ref = engine.DigitalTwinEngine()
    eng_ref.zone_runtime("wk").set_params(true_wk)
    eng_ref.hydraulics.update_k_hx({"wk": true_wk.k_hx_w_k})
    csv_ref, _ = telemetry_export.export_engine_diagnostics(
        eng_ref, tmp_path / "ref", short_ref
    )
    csv_cal, _ = telemetry_export.export_engine_diagnostics(
        eng_exp, tmp_path / "cal", short_shf
    )
    with (
        open(csv_ref, encoding="utf-8", newline="") as f_r,
        open(csv_cal, encoding="utf-8", newline="") as f_c,
    ):
        rows_r = list(csv.reader(f_r))
        rows_c = list(csv.reader(f_c))
    for col_name in ("t_buf_top_c", "t_buf_bot_c", "q_sec_tot_w", "q_fh_wk_w"):
        col_i = rows_r[0].index(col_name)
        assert [r[col_i] for r in rows_c[1:]] == [r[col_i] for r in rows_r[1:]]

    # 3. `DigitalTwinEngine(flow_rates_l_min={"wk": 10.0})`, `reset_parameters`,
    #    and legacy v0.1.0 rollback (`kt.h_down_w_k: 75.0 -> 40.0`)
    expected_khx_10 = hydraulics.scale_k_hx_eps_ntu(
        priors.DAY1_K_HX_BY_GROUP_W_K["wk"],
        const.DEFAULT_FLOW_RATES_L_MIN["wk"],
        10.0,
    )
    assert expected_khx_10 > priors.DAY1_K_HX_BY_GROUP_W_K["wk"]
    eng_10 = engine.DigitalTwinEngine(flow_rates_l_min={"wk": 10.0})
    assert math.isclose(
        eng_10.get_zone_snapshot("wk").params.k_hx_w_k,
        expected_khx_10,
        rel_tol=1e-9,
    )
    assert math.isclose(
        eng_10.hydraulics.k_hx_by_group_w_k["wk"],
        expected_khx_10,
        rel_tol=1e-9,
    )

    # Push a legacy v0.1.0 snapshot with `kt.h_down_w_k = 75.0` and custom K_hx
    legacy_snap_dict = eng_10._capture_snapshot(reason="legacy_v010").to_dict()
    legacy_snap_dict["params_wk"]["k_hx_w_k"] = 195.0
    legacy_snap_dict["params_kantoor"]["h_down_w_k"] = 75.0
    legacy_snap_dict["params_kantoor"]["h_loss_w_k"] = 21.0
    eng_10.snapshot_stack.append(
        engine.ParameterSnapshot.from_dict(
            legacy_snap_dict,
            default_flow_rates_l_min=eng_10.hydraulics.flow_rates_l_min,
        )
    )
    assert eng_10.rollback_parameters() is True
    assert eng_10.get_zone_snapshot("wk").params.k_hx_w_k == 195.0
    assert (
        eng_10.get_zone_snapshot("kantoor").params.h_down_w_k
        == priors.DAY1_PRIORS_KT.h_down_w_k
        == 40.0
    )
    assert eng_10.get_zone_snapshot("kantoor").params.h_loss_w_k == 21.0

    # `reset_parameters()` restores eps-NTU flow-scaled Day-1 `K_hx`
    eng_10.reset_parameters()
    assert math.isclose(
        eng_10.get_zone_snapshot("wk").params.k_hx_w_k,
        expected_khx_10,
        rel_tol=1e-9,
    )
    assert math.isclose(
        eng_10.hydraulics.k_hx_by_group_w_k["wk"],
        expected_khx_10,
        rel_tol=1e-9,
    )


def test_eval_report_from_dict_and_set_params_cache_invalidation() -> None:
    """Verifies schema-safe report parsing and `set_params` cache invalidation."""
    raw = {
        "zone": "wk",
        "ts_evaluated_utc": 1700000000,
        "future_top_level_key": "ignored",
        "overall_6h": {
            "regime": "overall_6h",
            "horizon_steps": 72,
            "n_windows": 10,
            "rmse_end_c": 0.25,
            "rmse_path_c": float("nan"),
            "mae_end_c": 0.20,
            "bias_end_c": -0.05,
            "j_eval_c": 0.23,
            "prior_rmse_end_c": 0.40,
            "skill_score_pct": 37.5,
            "unknown_metric_v2": 999.0,
        },
        "by_regime": {
            "night_cooling": {
                "regime": "night_cooling",
                "horizon_steps": 72,
                "n_windows": 4,
                "rmse_end_c": 0.18,
                "extra_nested_key": True,
            }
        },
    }
    parsed = live_hindcast.zone_eval_report_from_dict(raw)
    assert parsed is not None
    assert parsed.zone == "wk"
    assert parsed.overall_6h.rmse_end_c is not None
    assert math.isclose(parsed.overall_6h.rmse_end_c, 0.25, abs_tol=1e-9)
    assert parsed.overall_6h.rmse_path_c is None
    night_rmse = parsed.by_regime["night_cooling"].rmse_end_c
    assert night_rmse is not None
    assert math.isclose(night_rmse, 0.18, abs_tol=1e-9)

    eng = engine.DigitalTwinEngine()
    assert eng.get_zone_eval_report("wk") is None
    snap_before = eng.get_zone_snapshot("wk")
    updated_params = dataclasses.replace(snap_before.params, h_loss_w_k=61.5)
    eng.zone_runtime("wk").set_params(updated_params)
    snap_after = eng.get_zone_snapshot("wk")
    assert math.isclose(snap_after.params.h_loss_w_k, 61.5, abs_tol=1e-9)
