"""Foundation contract tests, boundary AST guards, and TDD bug regressions.

Covers:
1. Foundation contracts (`const.py` bounds, `ZoneParameters` / `CopParameters`
   `to_dict`/`from_dict`, `ZoneSnapshot.warmup_remaining_min`,
   `ThermalTwinProtocol`, `domain/priors.py` purity, and `house_config.py`
   isolation from `domain/`).
2. Deterministic, fast (`< 50 ms`) TDD regression tests for Bugs 1, 3, 4, 5a,
   6, 7, 8a, 8b, and 8c plus coordinator rollback/shutdown hardenings.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import hashlib
import json
import math
import re
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from custom_components.betonbatterij import const, house_config
from custom_components.betonbatterij import switch as switch_mod
from custom_components.betonbatterij.domain import (
    calibration,
    contracts,
    cop_model,
    engine,
    evaluation,
    layer2_contracts,
    preprocessing,
    priors,
    solar_weather,
)
from custom_components.betonbatterij.ha_bridge import (
    _ha_compat,
    accumulator,
    backfill,
    storage_ring,
)
from custom_components.betonbatterij.ha_bridge import coordinator as coord_mod
from custom_components.betonbatterij.ha_bridge import snapshot as snapshot_mod
from custom_components.betonbatterij.sensor import BetonBatterijCopFitSensor


def _minimal_row(ts_utc: int) -> dict[str, float | int]:
    """Builds a minimal valid 60-column RingBuffer row at `ts_utc`."""
    row: dict[str, float | int] = {col: 0.0 for col in const.RINGBUFFER_ALL_COLS}
    row["ts_utc"] = ts_utc
    row["flags"] = const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG
    row["t_air_wk_c"] = 20.0
    row["t_air_kantoor_c"] = 19.0
    row["t_out_dak_c"] = 5.0
    row["rh_out_pct"] = 80.0
    row["v_wind_ms"] = 3.0
    row["screen_small_pos"] = 100.0
    row["screen_large_pos"] = 100.0
    row["t_buf_top_start_c"] = 28.0
    row["t_buf_top_end_c"] = 28.0
    row["t_buf_bot_start_c"] = 26.0
    row["t_buf_bot_end_c"] = 26.0
    row["p_desk_kt_w"] = float("nan")
    row["t_bg_sup_c"] = float("nan")
    row["t_bg_ret_c"] = float("nan")
    row["t_floor_surf_meas_wk_c"] = float("nan")
    return row


def _make_eval_report(
    zone: contracts.ZoneId, j_eval_c: float, ts_utc: int
) -> contracts.ZoneEvaluationReport:
    """Builds a synthetic `ZoneEvaluationReport` with a target `j_eval_c`."""
    metrics = contracts.RegimeHindcastMetrics(
        regime="overall_6h",
        horizon_steps=preprocessing.HORIZON_6H_STEPS,
        n_windows=24,
        rmse_end_c=j_eval_c,
        rmse_path_c=j_eval_c,
        mae_end_c=j_eval_c * 0.8,
        bias_end_c=0.0,
        j_eval_c=j_eval_c,
        prior_rmse_end_c=0.60,
        skill_score_pct=20.0,
    )
    return contracts.ZoneEvaluationReport(
        zone=zone,
        ts_evaluated_utc=ts_utc,
        overall_6h=metrics,
        by_regime={"overall_6h": metrics},
    )


# ============================================================================
# Wave 1 Foundation Contract & Boundary Tests
# ============================================================================
def test_foundation_const_contracts_priors_and_protocol() -> None:
    """Verifies Wave 1 foundation symbols, serialization, and Protocol."""
    assert pytest.approx(0.1) == const.FLOW_RATE_MIN_L_MIN
    assert pytest.approx(25.0) == const.FLOW_RATE_MAX_L_MIN
    assert pytest.approx(10_800.0) == const.MAX_RESTART_BRIDGE_GAP_S

    # ZoneParameters to_dict / from_dict roundtrip + non-finite fallback
    p_dict = priors.DAY1_PRIORS_WK.to_dict()
    assert contracts.ZoneParameters.from_dict(p_dict) == priors.DAY1_PRIORS_WK
    corrupt: dict[str, Any] = dict(p_dict)
    corrupt["h_loss_w_k"] = float("nan")
    corrupt["a_sol_m2"] = "not-a-number"
    corrupt["c_floor_wh_k"] = True
    restored = contracts.ZoneParameters.from_dict(
        corrupt, defaults=priors.DAY1_PRIORS_WK
    )
    assert restored == priors.DAY1_PRIORS_WK

    with pytest.raises(ValueError, match="Missing or non-finite ZoneParameters field"):
        contracts.ZoneParameters.from_dict({"h_loss_w_k": 50.0})

    # CopParameters to_dict / from_dict roundtrip + fallback
    c_dict = priors.DAY1_COP_PARAMS.to_dict()
    assert contracts.CopParameters.from_dict(c_dict) == priors.DAY1_COP_PARAMS
    assert (
        contracts.CopParameters.from_dict({"eta_carnot_cv": float("inf")})
        == priors.DAY1_COP_PARAMS
    )

    # house_config owns ONLY HA entity defaults — zero domain/priors re-exports
    for prior_name in (
        "priors",
        "DAY1_PRIORS_WK",
        "DAY1_PRIORS_KT",
        "DAY1_COP_PARAMS",
        "PARAM_BOUNDS_WK",
        "DAY1_K_HX_BY_GROUP_W_K",
        "PV_PEAK_KWP",
        "PV_TILT_DEG",
        "PV_AZIMUTH_DEG",
    ):
        assert not hasattr(house_config, prior_name)
    assert "priors" not in house_config.__all__
    assert house_config.HOUSE_ENTITIES.presence_boolean == "input_boolean.aanwezig"

    # CoordinatorSnapshot lives in ha_bridge.snapshot with dhw_active (not sww_active)
    assert not hasattr(layer2_contracts, "CoordinatorSnapshot")
    snap_fields = {f.name for f in dataclasses.fields(snapshot_mod.CoordinatorSnapshot)}
    assert "dhw_active" in snap_fields
    assert "sww_active" not in snap_fields

    # ZoneSnapshot default warmup_remaining_min & ThermalTwinProtocol conformance
    eng = engine.DigitalTwinEngine()
    assert isinstance(eng, contracts.ThermalTwinProtocol)
    snap = eng.get_zone_snapshot("wk")
    assert snap.warmup_remaining_min == 0


def test_house_config_optional_entity_field_validation_errors(
    tmp_path: Path,
) -> None:
    """Verifies `_validate_optional_entity_field` preserves exact error paths."""
    bad_ent = tmp_path / "bad_ent.json"
    bad_ent.write_text('{"entities": {"desk_kantoor_power_w": 123}}')
    with pytest.raises(
        ValueError, match="Expected string or null for 'desk_kantoor_power_w'"
    ):
        house_config.load_house_config(bad_ent)

    bad_hum = tmp_path / "bad_hum.json"
    bad_hum.write_text('{"room_sensors": {"wk": {"humidity_entity_id": 42}}}')
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Expected string or null for room_sensors.wk.humidity_entity_id"
        ),
    ):
        house_config.load_house_config(bad_hum)

    bad_pre = tmp_path / "bad_pre.json"
    bad_pre.write_text('{"room_sensors": {"wk": {"pre_swap_temp_entity_id": false}}}')
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Expected string or null for room_sensors.wk.pre_swap_temp_entity_id"
        ),
    ):
        house_config.load_house_config(bad_pre)


# ============================================================================
# TDD Regression Tests for Bugs 1, 3, 4, 5a, 6, 7, 8a, 8b, 8c
# ============================================================================
def test_bug1_auto_weekly_khx_single_damping_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug 1: `auto_weekly` must damp `k_hx` ONCE (0.20) for wk, kt, & gang."""
    eng = engine.DigitalTwinEngine()
    ctx = eng.capture_calibration_context()
    old_khx = dict(ctx["k_hx_by_group_w_k"])
    old_wk = old_khx["wk"]
    old_kt = old_khx["kantoor"]
    old_gang = old_khx["gang"]

    # Minimal 4-day + 10-step dataset so train/holdout split activates quickly.
    n_rows = 4 * const.STEPS_PER_DAY + 10
    base_ts = 1_763_000_000
    cols: dict[str, list[float | int]] = {
        "ts_utc": [base_ts + i * const.DT_STEP_S for i in range(n_rows)],
        "flags": [const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG]
        * n_rows,
        "t_air_wk_c": [20.0] * n_rows,
        "t_air_kantoor_c": [19.0] * n_rows,
        "t_out_dak_c": [5.0] * n_rows,
        "v_wind_ms": [3.0] * n_rows,
        "p_pv_w": [0.0] * n_rows,
    }

    monkeypatch.setattr(
        calibration,
        "calibrate_k_hx_robust",
        lambda *args, **kwargs: {
            g: old_khx[g] + 100.0 for g in const.ALL_HYDRAULIC_GROUPS
        },
    )
    monkeypatch.setattr(
        calibration,
        "check_seasonal_calibration_gate",
        lambda *args, **kwargs: (True, "ok"),
    )
    monkeypatch.setattr(
        calibration,
        "extract_clean_regime_windows",
        lambda *args, **kwargs: [
            calibration.TrainingWindow(
                regime="night", k0=100, length_steps=36, quality_score=1.0
            )
        ],
    )

    def _stub_solver(
        residual_fn: Callable[[Sequence[float]], list[float]],
        theta0: Sequence[float],
        *args: Any,
        **kwargs: Any,
    ) -> calibration.SolverResult:
        del residual_fn, args, kwargs
        p = len(theta0)
        return calibration.SolverResult(
            theta=list(theta0),
            success=True,
            n_iter=1,
            n_fev=1,
            cost=0.1,
            posterior_std=[1.0] * p,
            posterior_cov=[
                [1.0 if i == j else 0.0 for j in range(p)] for i in range(p)
            ],
            fisher_diag=[1.0] * p,
            correlation_matrix=[
                [1.0 if i == j else 0.0 for j in range(p)] for i in range(p)
            ],
            collinearity_pairs=[],
            message="stubbed",
        )

    monkeypatch.setattr(calibration, "solve_b2_box_huber_lm", _stub_solver)

    def _stub_eval(
        columns: Mapping[str, Sequence[float | int]],
        zone: contracts.ZoneId,
        params_eval: contracts.ZoneParameters,
        *args: Any,
        **kwargs: Any,
    ) -> contracts.ZoneEvaluationReport:
        del columns, args, kwargs
        ref_khx = old_wk if zone == "wk" else old_kt
        is_before = abs(params_eval.k_hx_w_k - ref_khx) <= 1e-6
        return _make_eval_report(
            zone, j_eval_c=0.50 if is_before else 0.30, ts_utc=base_ts
        )

    monkeypatch.setattr(evaluation, "evaluate_14d_hindcast", _stub_eval)
    monkeypatch.setattr(
        cop_model,
        "fit_cop_parameters",
        lambda columns, current_params, memory, **kwargs: (
            current_params,
            memory or contracts.ParameterPosteriorMemory(mean={}, precision={}),
            {},
        ),
    )

    plan = eng.compute_calibration_plan(cols, ctx, mode="auto_weekly")
    assert plan["accepted_wk"] is True
    assert plan["accepted_kt"] is True
    assert plan["next_k_hx"]["wk"] == pytest.approx(old_wk + 20.0)
    assert plan["next_k_hx"]["kantoor"] == pytest.approx(old_kt + 20.0)
    assert plan["next_k_hx"]["gang"] == pytest.approx(old_gang + 20.0)


def test_bug3_p_desk_kt_w_negative_glitch_rejected_in_engine() -> None:
    """Bug 3: negative `p_desk_kt_w` glitch must trigger PIR fallback."""
    row = _minimal_row(1_763_670_300)
    row["p_desk_kt_w"] = -50.0
    row["pir_occ_kt"] = 1.0
    row["p_growlights_kt_w"] = 0.0
    row["p_el_ac_kt_w"] = 0.0

    cols = {k: [v] for k, v in row.items()}
    hist = preprocessing.preprocess_history_columns(cols)
    assert hist.q_int_kt_w[0] == pytest.approx(solar_weather.PIR_WORKPLACE_GAIN_W)

    eng = engine.DigitalTwinEngine()
    eng.process_5m_window(row)
    assert eng._desk_state_kt.get("pir_hold_s", 0.0) > 0.0


def test_bug4_preprocess_and_recompute_use_midpoint_t_sup_sec() -> None:
    """Bug 4: `t_sup_sec_c` must use midpoint `(start+end)/2` in both paths."""
    row = _minimal_row(1_763_670_300)
    row["flags"] = const.FLAG_VALID_WK
    row["t_buf_top_start_c"] = 25.0
    row["t_buf_top_end_c"] = 35.0
    row["t_buf_bot_start_c"] = 23.0
    row["t_buf_bot_end_c"] = 33.0
    row["u_pump_sec"] = 1.0
    row["u_eff_bg"] = 1.0
    row["v_prim_l_min"] = 15.0

    cols = {k: [v] for k, v in row.items()}
    hist = preprocessing.preprocess_history_columns(cols)
    assert hist.t_sup_sec_c[0] == pytest.approx(30.0)

    hist_recomp = preprocessing.recompute_history_for_khx(
        hist,
        cols,
        k_hx_by_group={"wk": priors.DAY1_K_HX_BY_GROUP_W_K["wk"] + 10.0},
    )
    assert hist_recomp.t_sup_sec_c[0] == pytest.approx(30.0)


def test_bug5a_cop_fit_sensor_fallback_matches_domain_cop_model() -> None:
    """Bug 5a: COP sensor fallback must match `cop_model.predict_cop_cv`."""
    coord_stub = SimpleNamespace(
        fit_sensor_generation=1,
        engine=SimpleNamespace(
            cop_params=priors.DAY1_COP_PARAMS,
            cop_diagnostics={},
        ),
        last_raw_row={
            "t_out_dak_c": 1.0,
            "t_wp_out_c": 28.0,
            "rh_out_pct": 95.0,
        },
    )
    sensor = BetonBatterijCopFitSensor(
        coordinator=coord_stub,  # type: ignore[arg-type]
        entry_id="test_entry",
    )
    got = sensor._compute_live_expected_cop(priors.DAY1_COP_PARAMS.to_dict(), {})
    expected = cop_model.predict_cop_cv(priors.DAY1_COP_PARAMS, 1.0, 28.0, 95.0)
    assert got == pytest.approx(expected, abs=1e-9)


def test_bug6_accumulator_preserves_raw_pv_and_defers_domain_curtailment() -> None:
    """Bug 6: accumulator preserves raw `p_pv_w` and defers curtailment."""
    # (a) Small PV during negative EPEX with forecast=200 W (< 350 W domain
    # threshold): accumulator must NOT set FLAG_PV_FALLBACK.
    core_a = accumulator.WindowAccumulatorCore(t_mono=0.0)
    core_a.ingest_state(
        house_config.HOUSE_ENTITIES.pv_power_w,
        "50.0",
        {"unit_of_measurement": "W"},
        t_mono=0.0,
        is_initial_seed=True,
    )
    core_a.ingest_state(
        house_config.HOUSE_ENTITIES.pv_forecast_now_w,
        "200.0",
        {"unit_of_measurement": "W"},
        t_mono=0.0,
        is_initial_seed=True,
    )
    core_a.ingest_state(
        house_config.HOUSE_ENTITIES.epex_price_eur_kwh,
        "-0.05",
        {},
        t_mono=0.0,
        is_initial_seed=True,
    )
    res_a = core_a.close_window(ts_utc=1_763_670_300, t_mono=300.0, window_dt=300.0)
    assert (int(res_a.raw_row["flags"]) & const.FLAG_PV_FALLBACK) == 0
    assert float(res_a.raw_row["p_pv_w"]) == pytest.approx(50.0)

    # (b) Forecast present with NO p_pv_w reading: raw p_pv_w must remain NaN.
    core_b = accumulator.WindowAccumulatorCore(t_mono=0.0)
    core_b.ingest_state(
        house_config.HOUSE_ENTITIES.pv_forecast_now_w,
        "1200.0",
        {"unit_of_measurement": "W"},
        t_mono=0.0,
        is_initial_seed=True,
    )
    res_b = core_b.close_window(ts_utc=1_763_670_300, t_mono=300.0, window_dt=300.0)
    assert math.isnan(float(res_b.raw_row["p_pv_w"]))


def test_bug7_backfill_does_not_call_hass_states_get_from_executor_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug 7: `hass.states.get` must only be called on the event-loop thread."""

    async def _run() -> list[str]:
        loop_tid = threading.get_ident()
        off_loop_calls: list[str] = []

        class _StatesStub:
            def get(self, entity_id: str) -> Any:
                if threading.get_ident() != loop_tid:
                    off_loop_calls.append(entity_id)
                return SimpleNamespace(attributes={"unit_of_measurement": "W"})

        class _RecInstanceStub:
            async def async_add_executor_job(
                self, fn: Callable[..., Any], *args: Any
            ) -> Any:
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(None, fn, *args)

        hass_stub = SimpleNamespace(
            config=SimpleNamespace(components={"recorder"}),
            states=_StatesStub(),
        )

        # Inject minimal stub `homeassistant.components.recorder` module tree.
        ha_mod = ModuleType("homeassistant")
        comp_mod = ModuleType("homeassistant.components")
        rec_mod = ModuleType("homeassistant.components.recorder")
        hist_mod = ModuleType("homeassistant.components.recorder.history")
        stat_mod = ModuleType("homeassistant.components.recorder.statistics")
        stat_mod.statistics_during_period = (  # type: ignore[attr-defined]
            lambda *args, **kwargs: {}
        )
        hist_mod.get_significant_states = (  # type: ignore[attr-defined]
            lambda *args, **kwargs: {}
        )
        rec_mod.get_instance = (  # type: ignore[attr-defined]
            lambda _hass: _RecInstanceStub()
        )
        rec_mod.history = hist_mod  # type: ignore[attr-defined]
        rec_mod.statistics = stat_mod  # type: ignore[attr-defined]
        comp_mod.recorder = rec_mod  # type: ignore[attr-defined]
        ha_mod.components = comp_mod  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "homeassistant", ha_mod)
        monkeypatch.setitem(sys.modules, "homeassistant.components", comp_mod)
        monkeypatch.setitem(sys.modules, "homeassistant.components.recorder", rec_mod)
        monkeypatch.setitem(
            sys.modules, "homeassistant.components.recorder.history", hist_mod
        )
        monkeypatch.setitem(
            sys.modules,
            "homeassistant.components.recorder.statistics",
            stat_mod,
        )

        rb = storage_ring.ColumnarRingBuffer(chunk_rows=16, num_chunks=2)
        eng = engine.DigitalTwinEngine()
        ring_store_stub = SimpleNamespace(async_save_dirty=lambda: asyncio.sleep(0))
        await backfill.async_run_cold_start_backfill(
            hass=hass_stub,  # type: ignore[arg-type]
            engine=eng,
            ringbuffer=rb,
            ring_store=ring_store_stub,  # type: ignore[arg-type]
            now_utc=1_763_670_300.0,
        )
        return off_loop_calls

    assert asyncio.run(_run()) == []


def test_bug8a_ring_store_preserves_dirty_slot_written_during_async_save() -> None:
    """Bug 8a: concurrent write to slot `s` during `async_save` stays dirty."""

    async def _run() -> None:
        rb = storage_ring.ColumnarRingBuffer(chunk_rows=16, num_chunks=2)
        slot = rb.append_row(_minimal_row(1_763_670_300))
        assert slot in rb.dirty_slots

        save_entered = asyncio.Event()
        allow_save_finish = asyncio.Event()

        class _SuspendedStore:
            async def async_save(self, payload: Mapping[str, Any]) -> None:
                del payload
                save_entered.set()
                await allow_save_finish.wait()

        ring_store = object.__new__(storage_ring.HARingBufferStore)
        ring_store.ringbuffer = rb
        ring_store._stores = [  # type: ignore[assignment]
            _SuspendedStore() for _ in range(rb.num_chunks)
        ]

        save_task = asyncio.create_task(ring_store.async_save_dirty())
        await asyncio.wait_for(save_entered.wait(), timeout=2.0)

        # Write a second row into the same slot while async_save is suspended.
        slot2 = rb.append_row(_minimal_row(1_763_670_600))
        assert slot2 == slot

        allow_save_finish.set()
        await asyncio.wait_for(save_task, timeout=2.0)
        assert slot in rb.dirty_slots

    asyncio.run(_run())


def test_bug8b_rollback_and_reset_release_processing_lock_during_executor() -> None:
    """Bug 8b: rollback and reset must not hold `_processing_lock` in executor."""

    class _GatedExecutorHassStub:
        def __init__(self) -> None:
            self.config = SimpleNamespace(latitude=51.4, longitude=5.5)
            self.job_started = threading.Event()
            self.allow_job_finish = threading.Event()

        async def async_add_executor_job(
            self, target: Callable[..., Any], *args: Any
        ) -> Any:
            def _wrapped() -> Any:
                self.job_started.set()
                assert self.allow_job_finish.wait(timeout=5.0)
                return target(*args)

            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, _wrapped)

    async def _run() -> None:
        hass_stub = _GatedExecutorHassStub()
        entry_stub = SimpleNamespace(entry_id="test_entry", options={})
        coord = coord_mod.BetonBatterijCoordinator(
            hass_stub,  # type: ignore[arg-type]
            entry_stub,  # type: ignore[arg-type]
        )
        coord.ringbuffer.append_row(_minimal_row(1_763_670_300))
        coord.ringbuffer.append_row(_minimal_row(1_763_670_600))
        replay_calls: list[int] = []
        orig_replay = coord.engine.replay_48h_from_columns

        def _tracked_replay(
            columns: Mapping[str, Sequence[float | int]],
        ) -> None:
            replay_calls.append(len(columns.get("ts_utc", ())))
            orig_replay(columns)

        coord.engine.replay_48h_from_columns = _tracked_replay  # type: ignore[method-assign]

        # 0. Empty-stack rollback must return False without flushing or bumping gen.
        flush_calls = 0
        orig_flush = coord.async_flush_storage

        async def _tracked_flush() -> None:
            nonlocal flush_calls
            flush_calls += 1
            await orig_flush()

        coord.async_flush_storage = _tracked_flush  # type: ignore[method-assign]
        empty_rb = await coord.async_trigger_rollback()
        assert empty_rb is False
        assert flush_calls == 0
        assert coord.fit_sensor_generation == 0
        assert replay_calls == []

        coord.engine.snapshot_stack.append(
            coord.engine._capture_snapshot(reason="test_snap")
        )

        # 1. Rollback runs 48h replay in Phase 1 and releases lock during executor.
        rb_task = asyncio.create_task(coord.async_trigger_rollback())
        started = await asyncio.get_running_loop().run_in_executor(
            None, hass_stub.job_started.wait, 5.0
        )
        assert started is True
        locked_during_rollback = coord._processing_lock.locked()
        replays_before_rb_exec_finish = len(replay_calls)
        hass_stub.allow_job_finish.set()
        rolled_back = await asyncio.wait_for(rb_task, timeout=5.0)
        assert rolled_back is True
        assert locked_during_rollback is False
        assert replays_before_rb_exec_finish == 1
        assert len(replay_calls) == 1

        # 2. Reset runs 48h replay in Phase 1 and releases lock during executor.
        hass_stub.job_started.clear()
        hass_stub.allow_job_finish.clear()
        reset_task = asyncio.create_task(coord.async_trigger_reset())
        started2 = await asyncio.get_running_loop().run_in_executor(
            None, hass_stub.job_started.wait, 5.0
        )
        assert started2 is True
        locked_during_reset = coord._processing_lock.locked()
        replays_before_reset_exec_finish = len(replay_calls)
        hass_stub.allow_job_finish.set()
        await asyncio.wait_for(reset_task, timeout=5.0)
        assert locked_during_reset is False
        assert replays_before_reset_exec_finish == 2
        assert len(replay_calls) == 2

    asyncio.run(_run())


def test_coordinator_shutdown_cancels_active_backfill_holding_lock() -> None:
    """Shutdown cancels `_backfill_task` holding `_processing_lock` promptly."""

    async def _run() -> None:
        hass_stub = SimpleNamespace(
            config=SimpleNamespace(latitude=51.4, longitude=5.5)
        )
        entry_stub = SimpleNamespace(entry_id="test_entry", options={})
        coord = coord_mod.BetonBatterijCoordinator(
            hass_stub,  # type: ignore[arg-type]
            entry_stub,  # type: ignore[arg-type]
        )

        backfill_locked = asyncio.Event()
        backfill_cancelled = False

        async def _stuck_backfill() -> None:
            nonlocal backfill_cancelled
            async with coord._processing_lock:
                backfill_locked.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    backfill_cancelled = True
                    raise

        coord._backfill_task = asyncio.create_task(_stuck_backfill())
        await asyncio.wait_for(backfill_locked.wait(), timeout=2.0)
        assert coord._processing_lock.locked() is True

        await asyncio.wait_for(coord.async_shutdown(), timeout=2.0)
        assert backfill_cancelled is True
        assert coord._is_shut_down is True
        assert coord._processing_lock.locked() is False

    asyncio.run(_run())


def test_bug8c_coordinator_auto_calibrate_and_shutdown_acquire_processing_lock() -> (
    None
):
    """Bug 8c: `async_set_auto_calibrate` & `async_shutdown` wait for lock."""

    async def _run() -> None:
        hass_stub = SimpleNamespace(
            config=SimpleNamespace(latitude=51.4, longitude=5.5)
        )
        entry_stub = SimpleNamespace(entry_id="test_entry", options={})
        coord = coord_mod.BetonBatterijCoordinator(
            hass_stub,  # type: ignore[arg-type]
            entry_stub,  # type: ignore[arg-type]
        )

        async with coord._processing_lock:
            t_auto = asyncio.create_task(
                coord.async_set_auto_calibrate(enabled=False, persist=True)
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            auto_bypassed_lock = t_auto.done()
        await asyncio.wait_for(t_auto, timeout=2.0)
        assert auto_bypassed_lock is False
        assert coord.auto_calibrate_enabled is False

        async with coord._processing_lock:
            t_shut = asyncio.create_task(coord.async_shutdown())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            shut_bypassed_lock = t_shut.done()
        await asyncio.wait_for(t_shut, timeout=2.0)
        assert shut_bypassed_lock is False
        assert coord._is_shut_down is True

    asyncio.run(_run())


# ============================================================================
# Architectural Boundary & Purity AST Guard Tests
# ============================================================================
def _find_forbidden_imports(
    tree: ast.Module, filename: str, forbidden_modules: set[str]
) -> list[str]:
    """Return purity violation messages for forbidden imports in `tree`."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if set(alias.name.split(".")) & forbidden_modules:
                    violations.append(
                        f"{filename}:{node.lineno} imports {alias.name!r}"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod_parts = set(node.module.split(".")) if node.module else set()
            if mod_parts & forbidden_modules:
                violations.append(
                    f"{filename}:{node.lineno} imports from {node.module!r}"
                )
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_modules:
                    violations.append(
                        f"{filename}:{node.lineno} imports "
                        f"{alias.name!r} from {node.module!r}"
                    )
    return violations


def _extract_top_level_domain_deps(
    tree: ast.Module, module_names: set[str], domain_pkg: str
) -> set[str]:
    """Extract top-level runtime intra-domain imports from `tree.body`."""
    deps: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom):
            if stmt.level == 0 and stmt.module == domain_pkg:
                deps.update(a.name for a in stmt.names if a.name in module_names)
            elif (
                stmt.level == 0
                and stmt.module is not None
                and stmt.module.startswith(f"{domain_pkg}.")
            ):
                target = stmt.module[len(domain_pkg) + 1 :].split(".")[0]
                if target in module_names:
                    deps.add(target)
            elif stmt.level == 1:
                if stmt.module is None:
                    deps.update(a.name for a in stmt.names if a.name in module_names)
                else:
                    target = stmt.module.split(".")[0]
                    if target in module_names:
                        deps.add(target)
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name.startswith(f"{domain_pkg}."):
                    target = alias.name[len(domain_pkg) + 1 :].split(".")[0]
                    if target in module_names:
                        deps.add(target)
    return deps


def _find_import_cycles(graph: Mapping[str, set[str]]) -> list[list[str]]:
    """Detect all directed cycles in `graph` via 3-color DFS."""
    color: dict[str, int] = dict.fromkeys(graph, 0)
    cycles: list[list[str]] = []

    def _dfs(node_name: str, stack: list[str]) -> None:
        color[node_name] = 1
        stack.append(node_name)
        for dep in sorted(graph[node_name]):
            if color[dep] == 1:
                idx = stack.index(dep)
                cycles.append([*stack[idx:], dep])
            elif color[dep] == 0:
                _dfs(dep, stack)
        stack.pop()
        color[node_name] = 2

    for name in sorted(graph):
        if color[name] == 0:
            _dfs(name, [])
    return cycles


def test_domain_layer_ast_purity_and_acyclic_dag() -> None:
    """Verifies `domain/` has zero forbidden imports and a strict import DAG."""
    domain_dir = (
        Path(__file__).resolve().parents[1]
        / "custom_components"
        / "betonbatterij"
        / "domain"
    )
    py_files = sorted(domain_dir.glob("*.py"))
    assert len(py_files) >= 13

    forbidden_modules = {"homeassistant", "numpy", "scipy", "house_config"}
    module_names = {p.stem for p in py_files}
    domain_pkg = "custom_components.betonbatterij.domain"
    graph: dict[str, set[str]] = {name: set() for name in module_names}
    purity_violations: list[str] = []

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        purity_violations.extend(
            _find_forbidden_imports(tree, py_file.name, forbidden_modules)
        )
        graph[py_file.stem] = _extract_top_level_domain_deps(
            tree, module_names, domain_pkg
        )

    assert purity_violations == [], f"Forbidden imports in domain/: {purity_violations}"
    cycles = _find_import_cycles(graph)
    assert cycles == [], f"Circular imports detected in domain/: {cycles}"


def _check_coordinator_private_access(tree: ast.Module) -> list[str]:
    """Check `ha_bridge/coordinator.py` for forbidden private accesses."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in ("_refresh_cached_snapshots", "_k_hx_by_group_w_k"):
                violations.append(
                    f"ha_bridge/coordinator.py:{node.lineno} accesses "
                    f"forbidden private attribute '{node.attr}'"
                )
            if node.attr == "core" and (
                (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "accumulator"
                )
                or (isinstance(node.value, ast.Name) and node.value.id == "accumulator")
            ):
                violations.append(
                    f"ha_bridge/coordinator.py:{node.lineno} accesses "
                    f"forbidden 'accumulator.core'"
                )
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value == "_k_hx_by_group_w_k"
        ):
            violations.append(
                f"ha_bridge/coordinator.py:{node.lineno} references forbidden "
                f"private attribute string '_k_hx_by_group_w_k'"
            )
    return violations


def _check_non_self_private_attrs(tree: ast.Module, rel_label: str) -> list[str]:
    """Check that `tree` makes zero non-self private attribute accesses."""
    return [
        f"{rel_label}:{node.lineno} accesses private attribute "
        f"'{node.attr}' on non-self object"
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
            and not (isinstance(node.value, ast.Name) and node.value.id == "self")
        )
    ]


def _check_evaluation_zoh_privates(tree: ast.Module) -> list[str]:
    """Check `domain/evaluation.py` for forbidden private `zoh_kalman` helpers."""
    forbidden_zoh_privates = {
        "_discretize_ab_cached",
        "_discretize_qd_basis_cached",
        "_tobit_equivalent_innovation",
        "_joseph_scalar_update",
    }
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_zoh_privates:
            violations.append(
                f"domain/evaluation.py:{node.lineno} accesses forbidden "
                f"private helper '{node.attr}'"
            )
        elif isinstance(node, ast.Name) and node.id in forbidden_zoh_privates:
            violations.append(
                f"domain/evaluation.py:{node.lineno} references forbidden "
                f"private helper '{node.id}'"
            )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in forbidden_zoh_privates:
                    violations.append(
                        f"domain/evaluation.py:{node.lineno} imports "
                        f"forbidden private helper '{alias.name}'"
                    )
    return violations


def _check_engine_forbidden_attrs(tree: ast.Module) -> list[str]:
    """Check `domain/engine.py` for forbidden `_last_meas_temp_c` accesses."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "_last_meas_temp_c":
            violations.append(
                f"domain/engine.py:{node.lineno} accesses forbidden private "
                f"attribute '_last_meas_temp_c'"
            )
        elif isinstance(node, ast.Name) and node.id == "_last_meas_temp_c":
            violations.append(
                f"domain/engine.py:{node.lineno} references forbidden private "
                f"attribute '_last_meas_temp_c'"
            )
    return violations


def _check_house_config_domain_imports(tree: ast.Module) -> list[str]:
    """Check `house_config.py` imports ONLY `domain.priors` from `domain/`."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if "domain" in parts and not alias.name.endswith(".domain.priors"):
                    violations.append(
                        f"house_config.py:{node.lineno} imports forbidden "
                        f"domain module {alias.name!r}"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod_parts = node.module.split(".") if node.module else []
            if "domain" in mod_parts:
                is_priors_from_domain = mod_parts[-1] == "domain" and all(
                    alias.name == "priors" for alias in node.names
                )
                is_from_domain_priors = (
                    len(mod_parts) >= 2
                    and mod_parts[-2] == "domain"
                    and mod_parts[-1] == "priors"
                )
                if not (is_priors_from_domain or is_from_domain_priors):
                    violations.append(
                        f"house_config.py:{node.lineno} imports from forbidden "
                        f"domain module {node.module!r}"
                    )
            elif any(alias.name.split(".")[0] == "domain" for alias in node.names):
                violations.append(
                    f"house_config.py:{node.lineno} imports forbidden "
                    f"domain package from {node.module!r}"
                )
    return violations


def test_no_forbidden_cross_module_private_calls() -> None:
    """AST-guards against forbidden cross-module private calls & accesses."""
    pkg_dir = (
        Path(__file__).resolve().parents[1] / "custom_components" / "betonbatterij"
    )

    def _parse(rel_path: str) -> ast.Module:
        path = pkg_dir / rel_path
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    violations: list[str] = [
        *_check_coordinator_private_access(_parse("ha_bridge/coordinator.py")),
        *_check_non_self_private_attrs(_parse("sensor.py"), "sensor.py"),
        *_check_evaluation_zoh_privates(_parse("domain/evaluation.py")),
        *_check_engine_forbidden_attrs(_parse("domain/engine.py")),
        *_check_house_config_domain_imports(_parse("house_config.py")),
    ]

    assert violations == [], (
        "Forbidden cross-module private accesses detected:\n" + "\n".join(violations)
    )


# ============================================================================
# Layer 2a AST-Boundary, Actuator Exclusivity & Public HACS Privacy Guards
# (design/laag-2a/07 §1.3 — T7-01 & T7-02)
# ============================================================================

_LAYER1_DOMAIN_MODULES: frozenset[str] = frozenset(
    {
        "contracts",
        "priors",
        "solar_weather",
        "hydraulics",
        "preprocessing",
        "zoh_kalman",
        "kalman_tape",
        "cop_model",
        "evaluation",
        "calibration",
        "reporting",
        "engine",
    }
)
_LAYER2A_DOMAIN_MODULES: frozenset[str] = frozenset(
    {
        "time_utils",
        "zones",
        "layer2_codec",
        "layer2_contracts",
        "forecast_bridge",
        "schedule_projection",
        "planner_objective",
        "dhw_planner",
        "block_evaluator",
        "hybrid_office",
        "zone_arbiter",
        "mode_controller",
        "sonoff_guard",
        "hp_execution_fsm",
        "mhi_ac_guard",
        "kpi_tracker",
        "planning_pipeline",
    }
)
_LAYER2A_PRIORS_CONSTANTS_ONLY_MODULES: frozenset[str] = frozenset(
    {
        "forecast_bridge",
        "hp_execution_fsm",
        "planning_pipeline",
    }
)
_ALL_HA_PLATFORM_FILES: tuple[str, ...] = (
    "climate.py",
    "sensor.py",
    "select.py",
    "number.py",
    "datetime.py",
    "binary_sensor.py",
    "switch.py",
    "button.py",
)

# Salted SHA-256 digests so ZERO personal names or real hardware IDs ever
# appear in plaintext inside tracked repository files.
_FORBIDDEN_PII_TOKEN_DIGESTS: frozenset[str] = frozenset(
    {
        "a49ff32f0e48f9cf200fed2327a414e02669c49aab76d26547e60372fa64890d",
        "4b856551f7229324fd931396527b36ee9696601cc8cc82ebae1f596c117919a5",
        "fc6114d8f24d19c710ff3f896192c294929b953330f9be767361873c330fd900",
    }
)
_FORBIDDEN_HW_TOKEN_DIGESTS: frozenset[str] = frozenset(
    {
        # Real ESPHome web node MAC suffixes
        "7dba37dde05151eb65f88297102e5b4cc44f651b79a0e7f84eff328d217b1fbd",
        "acdb1ad4874499ca9faafd6b838cbeb450d93311d28ef665f9fc00dd379e1c99",
        # Real 1-Wire DS18B20 ROM hex addresses
        "83cb51b1ef0898f15a8e03ff5cf9806af71cd00947889fb86febecd9e5e18d2e",
        "4e43d79667b3f0e7784941df0975e4010ceeb6b2ecdea7394bf34e5d285e1456",
        "396a2ac85e930c51ca83a012b7eb9d08e8bc83b5ec4dd183854df927719a6dc6",
        "052b01d10fbe7b79fe5851ea416112dce678e20ccb400229370a801157721aa5",
        # Real Sonoff device ID & private entity name
        "d4299a57ae32622fcdb54849e25612a1c7f5284eb70d616216b849e352ff9e16",
        "8d7343a6aba5543c746dbe67362208ff2d099040b64a7d60a377657ce5c71808",
    }
)


def _is_type_checking_guard(node: ast.If) -> bool:
    """Return True if `node` is an `if TYPE_CHECKING:` guard block."""
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    )


def _extract_intra_domain_deps(
    tree: ast.Module,
    module_names: set[str],
    domain_pkg: str,
    *,
    include_type_checking: bool = False,
) -> set[str]:
    """Extract intra-domain module dependencies (optionally excluding TYPE_CHECKING)."""
    deps: set[str] = set()

    def _visit(node: ast.AST) -> None:
        if (
            not include_type_checking
            and isinstance(node, ast.If)
            and _is_type_checking_guard(node)
        ):
            for stmt in node.orelse:
                _visit(stmt)
            return
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module == domain_pkg:
                for alias in node.names:
                    if alias.name in module_names:
                        deps.add(alias.name)
            elif node.level == 0 and (
                node.module is not None and node.module.startswith(f"{domain_pkg}.")
            ):
                target = node.module[len(domain_pkg) + 1 :].split(".")[0]
                if target in module_names:
                    deps.add(target)
            elif node.level == 1:
                if node.module is None:
                    for alias in node.names:
                        if alias.name in module_names:
                            deps.add(alias.name)
                else:
                    target = node.module.split(".")[0]
                    if target in module_names:
                        deps.add(target)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(f"{domain_pkg}."):
                    target = alias.name[len(domain_pkg) + 1 :].split(".")[0]
                    if target in module_names:
                        deps.add(target)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return deps


def _collect_docstring_constant_ids(tree: ast.Module) -> set[int]:
    """Return `id(node)` for all module/class/function docstring AST nodes."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(
                node,
                (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            doc_ids.add(id(node.body[0].value))
    return doc_ids


def _scan_text_for_privacy_leaks(
    text: str,
    *,
    rel_label: str,
    check_coords_and_lan_ip: bool = False,
) -> list[str]:
    """Scan a single text payload for forbidden PII, hardware IDs, or leaks."""
    findings: list[str] = []
    generic_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "1wire_rom_hex",
            re.compile(r"(?<![0-9a-f])28[0-9a-f]{14}(?![0-9a-f])", re.IGNORECASE),
        ),
        (
            "esphome_mac_node",
            re.compile(r"esphome_" + r"web_[0-9a-f]{6}", re.IGNORECASE),
        ),
        (
            "sonoff_device_id",
            re.compile(
                r"(?<![0-9a-f])(?:sonoff_)?100[0-9a-f]{7}(?![0-9a-f])",
                re.IGNORECASE,
            ),
        ),
        (
            "non_neutral_room",
            re.compile(r"(?<![a-z])" + r"studeer" + r"kamer(?![a-z])", re.IGNORECASE),
        ),
    )
    coord_pattern = re.compile(r"\b51\.\d{3,}\b")
    lan_ip_pattern = re.compile(
        r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3})\b"
    )

    for line_no, line in enumerate(text.splitlines(), start=1):
        for category, pattern in generic_patterns:
            if pattern.search(line):
                findings.append(f"{rel_label}:{line_no} matched {category}")

        if check_coords_and_lan_ip:
            if coord_pattern.search(line):
                findings.append(f"{rel_label}:{line_no} matched precise_latitude")
            if lan_ip_pattern.search(line):
                findings.append(f"{rel_label}:{line_no} matched private_lan_ip")

        lower = line.lower()
        alpha_tokens = set(re.findall(r"[a-z]+", lower))
        for tok in alpha_tokens:
            digest = hashlib.sha256(f"bb-pii:{tok}".encode()).hexdigest()
            if digest in _FORBIDDEN_PII_TOKEN_DIGESTS:
                findings.append(
                    f"{rel_label}:{line_no} matched forbidden_personal_name"
                )

        hw_tokens = set(re.findall(r"[a-z0-9]+", lower)) | set(
            re.findall(r"[a-z0-9_]+", lower)
        )
        for tok in hw_tokens:
            digest = hashlib.sha256(f"bb-hw:{tok}".encode()).hexdigest()
            if digest in _FORBIDDEN_HW_TOKEN_DIGESTS:
                findings.append(f"{rel_label}:{line_no} matched forbidden_hardware_id")

    return findings


def _check_layer_direction(
    mod_name: str, filename: str, all_deps: set[str]
) -> list[str]:
    """Check one-way L1 -/-> L2a, L2a -/-> engine, and pure leaf constraints."""
    violations: list[str] = []
    if mod_name in _LAYER1_DOMAIN_MODULES:
        bad_l2 = all_deps & _LAYER2A_DOMAIN_MODULES
        if bad_l2:
            violations.append(
                f"Layer 1 module {filename} imports Layer 2a: {sorted(bad_l2)}"
            )
    if mod_name in _LAYER2A_DOMAIN_MODULES and "engine" in all_deps:
        violations.append(
            f"Layer 2a module {filename} imports forbidden 'domain/engine.py'"
        )
    if mod_name in ("contracts", "time_utils") and all_deps:
        violations.append(
            f"Pure leaf {filename} has intra-domain imports: {sorted(all_deps)}"
        )
    if mod_name == "layer2_contracts":
        extra_l2c = all_deps - {
            "contracts",
            "layer2_codec",
            "time_utils",
            "zones",
        }
        if extra_l2c:
            violations.append(
                f"Contract hub layer2_contracts.py imports unexpected "
                f"modules: {sorted(extra_l2c)}"
            )
    if mod_name == "layer2_codec":
        extra_codec = all_deps - {"time_utils", "zones"}
        if extra_codec:
            violations.append(
                f"Codec leaf layer2_codec.py imports unexpected "
                f"modules: {sorted(extra_codec)}"
            )
    return violations


def test_t7_01_domain_purity_acyclic_dag_and_layer_direction() -> None:
    """AST Guards 1-3 (`07 §1.3`): purity, full-AST acyclic DAG & L1/L2a."""
    domain_dir = (
        Path(__file__).resolve().parents[1]
        / "custom_components"
        / "betonbatterij"
        / "domain"
    )
    py_files = sorted(domain_dir.glob("*.py"))
    assert len(py_files) >= 23

    forbidden_modules = {
        "homeassistant",
        "numpy",
        "scipy",
        "house_config",
        "aiohttp",
        "requests",
        "urllib",
        "socket",
        "subprocess",
    }
    module_names = {p.stem for p in py_files}
    non_init_modules = module_names - {"__init__"}
    assert _LAYER1_DOMAIN_MODULES.isdisjoint(_LAYER2A_DOMAIN_MODULES)
    classified = _LAYER1_DOMAIN_MODULES | _LAYER2A_DOMAIN_MODULES
    unclassified = non_init_modules - classified
    stale_entries = classified - non_init_modules
    assert unclassified == set(), (
        f"Unclassified domain/ modules (update L1/L2a boundary sets): "
        f"{sorted(unclassified)}"
    )
    assert stale_entries == set(), (
        f"Deleted domain/ modules still listed in allowlist: {sorted(stale_entries)}"
    )

    domain_pkg = "custom_components.betonbatterij.domain"
    graph: dict[str, set[str]] = {name: set() for name in module_names}
    purity_violations: list[str] = []
    direction_violations: list[str] = []

    for py_file in py_files:
        mod_name = py_file.stem
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        purity_violations.extend(
            _find_forbidden_imports(tree, py_file.name, forbidden_modules)
        )

        runtime_deps = _extract_intra_domain_deps(
            tree, module_names, domain_pkg, include_type_checking=False
        )
        runtime_deps.discard(mod_name)
        graph[mod_name] = runtime_deps

        all_deps = _extract_intra_domain_deps(
            tree, module_names, domain_pkg, include_type_checking=True
        )
        all_deps.discard(mod_name)
        direction_violations.extend(
            _check_layer_direction(mod_name, py_file.name, all_deps)
        )

    assert purity_violations == [], f"Domain purity violations: {purity_violations}"
    assert direction_violations == [], (
        f"Layer direction violations: {direction_violations}"
    )

    cycles = _find_import_cycles(graph)
    assert cycles == [], f"Circular imports in domain/: {cycles}"


def _ast_const_str(node: ast.AST | None) -> str | None:
    """Return the string value of an AST string constant node, else `None`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _has_active_control_early_return(node: ast.AsyncFunctionDef) -> bool:
    """Return True if `async_apply` defaults `active_control=False` and guards early."""
    kw_defaults = dict(
        zip(
            (a.arg for a in node.args.kwonlyargs),
            node.args.kw_defaults,
            strict=False,
        )
    )
    ac_default = kw_defaults.get("active_control")
    if not (isinstance(ac_default, ast.Constant) and ac_default.value is False):
        return False
    exec_body = [
        stmt
        for idx, stmt in enumerate(node.body)
        if not (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
    ]
    if not exec_body:
        return False
    first_stmt = exec_body[0]
    is_not_active = (
        isinstance(first_stmt, ast.If)
        and isinstance(first_stmt.test, ast.UnaryOp)
        and isinstance(first_stmt.test.op, ast.Not)
        and isinstance(first_stmt.test.operand, ast.Name)
        and first_stmt.test.operand.id == "active_control"
    )
    return is_not_active and any(
        isinstance(s, ast.Return)
        and isinstance(s.value, ast.Call)
        and isinstance(s.value.func, ast.Name)
        and s.value.func.id == "frozenset"
        and not s.value.args
        and not s.value.keywords
        for s in first_stmt.body
    )


def _inspect_actuators_module(tree: ast.Module) -> tuple[bool, bool]:
    """Return `(has_active_control_gate, has_async_call)` for `actuators.py`."""
    has_gate = False
    has_call = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AsyncFunctionDef)
            and node.name == "async_apply"
            and _has_active_control_early_return(node)
        ):
            has_gate = True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "async_call"
        ):
            has_call = True
    return has_gate, has_call


def _check_non_actuator_async_call(node: ast.Call, rel: str) -> str | None:
    """Validate a single `.async_call(...)` outside `ha_bridge/actuators.py`."""
    kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
    dom_node = node.args[0] if len(node.args) >= 1 else kw_map.get("domain")
    svc_node = node.args[1] if len(node.args) >= 2 else kw_map.get("service")
    dom_val = _ast_const_str(dom_node)
    svc_val = _ast_const_str(svc_node)

    if rel == "ha_bridge/coordinator.py":
        if dom_val not in ("input_boolean", "logbook"):
            return (
                f"{rel}:{node.lineno} disallowed async_call "
                f"domain={dom_val!r}, service={svc_val!r}"
            )
        return None
    if rel == "ha_bridge/maintenance.py":
        if (dom_val, svc_val) != ("logbook", "log"):
            return (
                f"{rel}:{node.lineno} disallowed async_call "
                f"domain={dom_val!r}, service={svc_val!r}"
            )
        return None
    if rel == "ha_bridge/forecast_fetcher.py":
        ret_resp = kw_map.get("return_response")
        if not (isinstance(ret_resp, ast.Constant) and ret_resp.value is True):
            return (
                f"{rel}:{node.lineno} async_call must be read-only "
                f"(return_response=True)"
            )
        return None
    return (
        f"{rel}:{node.lineno} forbidden services.async_call "
        f"outside ha_bridge/actuators.py "
        f"(domain={dom_val!r}, service={svc_val!r})"
    )


def _check_non_actuator_file(tree: ast.Module, rel: str) -> list[str]:
    """Check one non-actuator file for forbidden service calls or actuator tuples."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "async_call"
        ):
            err = _check_non_actuator_async_call(node, rel)
            if err is not None:
                violations.append(err)
        if isinstance(node, ast.Tuple) and len(node.elts) >= 2:
            d_str = _ast_const_str(node.elts[0])
            s_str = _ast_const_str(node.elts[1])
            if d_str is not None and s_str is not None:
                is_forbidden_actuator_pair = (
                    (d_str == "climate" and s_str.startswith("set_"))
                    or (d_str == "water_heater" and s_str.startswith("set_"))
                    or (d_str == "switch" and s_str.startswith("turn_"))
                    or (d_str == "select" and s_str == "select_option")
                )
                if is_forbidden_actuator_pair:
                    violations.append(
                        f"{rel}:{node.lineno} forbidden actuator service "
                        f"tuple ({d_str!r}, {s_str!r}) outside actuators.py"
                    )
    return violations


def test_t7_02_single_point_actuator_exclusivity() -> None:
    """AST Guard 4 (`07 §1.3`): only `actuators.py` writes heating actuators."""
    pkg_dir = (
        Path(__file__).resolve().parents[1] / "custom_components" / "betonbatterij"
    )
    violations: list[str] = []
    actuators_has_active_control_gate = False
    actuators_has_async_call = False

    for py_file in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(pkg_dir).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        if rel == "ha_bridge/actuators.py":
            actuators_has_active_control_gate, actuators_has_async_call = (
                _inspect_actuators_module(tree)
            )
            continue
        violations.extend(_check_non_actuator_file(tree, rel))

    assert actuators_has_active_control_gate is True
    assert actuators_has_async_call is True
    assert violations == [], "Actuator exclusivity violations:\n" + "\n".join(
        violations
    )


def test_t7_02_heatpump_state_unreachable_and_platform_isolation() -> None:
    """AST Guard 5 (`07 §1.3`): `heatpump_state` unreachable + platform check."""
    pkg_dir = (
        Path(__file__).resolve().parents[1] / "custom_components" / "betonbatterij"
    )
    violations: list[str] = []

    # 1. Runtime dataclass field check: heatpump_state must never exist.
    entity_fields = {f.name for f in dataclasses.fields(house_config.HouseEntityConfig)}
    step_plan_fields = {
        f.name for f in dataclasses.fields(layer2_contracts.ActuatorStepPlan)
    }
    desired_fields = {
        f.name for f in dataclasses.fields(layer2_contracts.DesiredActuatorState)
    }
    assert all("heatpump_state" not in name for name in entity_fields)
    assert all("heatpump_state" not in name for name in step_plan_fields)
    assert all("heatpump_state" not in name for name in desired_fields)

    # Active-control switch safety: never inherits RestoreEntity, fail-safe False.
    assert not issubclass(
        switch_mod.BetonBatterijActieveSturingSwitch, _ha_compat.RestoreEntity
    )
    assert layer2_contracts.RuntimePersistenceState().active_control is False
    active_sw = switch_mod.BetonBatterijActieveSturingSwitch(
        SimpleNamespace(data=None),  # type: ignore[arg-type]
        "guard_entry",
    )
    assert active_sw.is_on is False

    # 2. AST code check (ignoring docstrings) across critical Layer 2a & bridge files.
    checked_files = (
        "domain/layer2_contracts.py",
        "domain/hp_execution_fsm.py",
        "domain/sonoff_guard.py",
        "domain/mhi_ac_guard.py",
        "domain/planning_pipeline.py",
        "ha_bridge/actuators.py",
        "house_config.py",
    )
    forbidden_sub = "heatpump_" + "state"
    for rel in checked_files:
        path = pkg_dir / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        doc_ids = _collect_docstring_constant_ids(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and forbidden_sub in node.id.lower():
                violations.append(f"{rel}:{node.lineno} Name '{node.id}'")
            elif isinstance(node, ast.Attribute) and forbidden_sub in node.attr.lower():
                violations.append(f"{rel}:{node.lineno} Attribute '{node.attr}'")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_ids
                and forbidden_sub in node.value.lower()
            ):
                violations.append(
                    f"{rel}:{node.lineno} string constant references "
                    f"forbidden heat-pump state"
                )

    # 3. All 8 HA platform modules: zero non-self private `_attr` accesses.
    for platform_file in _ALL_HA_PLATFORM_FILES:
        path = pkg_dir / platform_file
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr.startswith("_")
                and not node.attr.startswith("__")
                and not (isinstance(node.value, ast.Name) and node.value.id == "self")
            ):
                violations.append(
                    f"{platform_file}:{node.lineno} accesses private attribute "
                    f"'{node.attr}' on non-self object"
                )

    assert violations == [], "Safety/isolation violations:\n" + "\n".join(violations)


def test_t7_02_tracked_pii_and_hardware_id_scanner() -> None:
    """AST/Regex Guard 6 (`07 §1.3`): zero PII, private IDs, or exact coords."""
    repo_root = Path(__file__).resolve().parents[1]
    integration_dir = repo_root / "custom_components" / "betonbatterij"
    tests_dir = repo_root / "tests"
    example_cfg = repo_root / "betonbatterij_local.example.json"

    # Self-test the scanner on synthetic in-memory leaks so patterns stay live.
    synthetic_leaks = (
        f"sensor.owfs_28{'0' * 14}_temp\n"
        f"switch.{'esphome_' + 'web_a1b2c3'}_relay\n"
        f"switch.sonoff_100{'f' * 7}\n"
        f"automation.verwarming_{'studeer' + 'kamer'}_uit\n"
    )
    self_hits = _scan_text_for_privacy_leaks(
        synthetic_leaks, rel_label="<synthetic>", check_coords_and_lan_ip=True
    )
    assert len(self_hits) >= 4

    # Scan all tracked .py & .json files in custom_components/betonbatterij,
    # tests/, and betonbatterij_local.example.json.
    scan_targets: list[tuple[Path, bool]] = []
    for path in sorted(integration_dir.rglob("*")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        if path.suffix in (".py", ".json"):
            scan_targets.append((path, True))
    for path in sorted(tests_dir.rglob("*")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        if path.suffix in (".py", ".json"):
            scan_targets.append((path, False))
    if example_cfg.is_file():
        scan_targets.append((example_cfg, True))

    assert len(scan_targets) >= 50

    findings: list[str] = []
    for file_path, strict_coords in scan_targets:
        rel_label = file_path.relative_to(repo_root).as_posix()
        content = file_path.read_text(encoding="utf-8")
        findings.extend(
            _scan_text_for_privacy_leaks(
                content,
                rel_label=rel_label,
                check_coords_and_lan_ip=strict_coords,
            )
        )

    assert findings == [], (
        "Public HACS privacy/hardware-ID violations detected:\n" + "\n".join(findings)
    )

    # Neutral canonical keys, fallback coordinates & HACS placeholders.
    assert const.CANONICAL_ZONE_KEYS == (
        "wk",
        "slaapkamer",
        "badkamer",
        "werkkamer_1e",
        "kamer_1e_midden",
        "kamer_1e_zuid",
        "kantoor",
        "badkamer_boven",
        "logeerkamer",
    )
    assert set(house_config.ROOM_SENSORS.keys()) == set(const.CANONICAL_ZONE_KEYS)
    assert house_config.HOUSE_ENTITIES.sonoff_dhw_heater_switch == (
        "switch.sww_extern_element"
    )
    assert house_config.HOUSE_ENTITIES.sonoff_dhw_power_w == (
        "sensor.sww_extern_element_vermogen"
    )
    assert house_config.HOUSE_ENTITIES.dhw_top_temp == (
        "sensor.sww_boiler_boven_temperatuur"
    )
    assert pytest.approx(51.4) == priors.LATITUDE_DEG
    assert pytest.approx(5.5) == priors.LONGITUDE_DEG


# ============================================================================
# Phase 1-3 Architectural Contract AST & Structural Guards
# ============================================================================


def _collect_json_leaf_keys(mapping: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Flatten nested JSON object keys into sorted dotted paths."""
    keys: list[str] = []
    for k, v in mapping.items():
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, Mapping):
            keys.extend(_collect_json_leaf_keys(v, path))
        else:
            keys.append(path)
    return sorted(keys)


def test_phase1_to_3_layer2a_physics_isolation_guard() -> None:
    """Guard 1: L2a modules never import `zoh_kalman`/`hydraulics`/model priors."""
    domain_dir = (
        Path(__file__).resolve().parents[1]
        / "custom_components"
        / "betonbatterij"
        / "domain"
    )
    domain_pkg = "custom_components.betonbatterij.domain"
    module_names = {p.stem for p in domain_dir.glob("*.py")}
    forbidden_model_prior_attrs = frozenset(
        {
            "DAY1_PRIORS_WK",
            "DAY1_PRIORS_KT",
            "DAY1_COP_PARAMS",
            "DAY1_K_HX_BY_GROUP_W_K",
            "PARAM_BOUNDS_WK",
            "PARAM_BOUNDS_KT",
        }
    )
    violations: list[str] = []

    for mod_name in sorted(_LAYER2A_DOMAIN_MODULES):
        py_file = domain_dir / f"{mod_name}.py"
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        deps = _extract_intra_domain_deps(
            tree, module_names, domain_pkg, include_type_checking=True
        )
        for bad_mod in ("zoh_kalman", "hydraulics"):
            if bad_mod in deps:
                violations.append(f"domain/{mod_name}.py imports forbidden '{bad_mod}'")
        if "priors" in deps:
            if mod_name not in _LAYER2A_PRIORS_CONSTANTS_ONLY_MODULES:
                violations.append(f"domain/{mod_name}.py imports forbidden 'priors'")
            else:
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Attribute)
                        and node.attr in forbidden_model_prior_attrs
                    ):
                        violations.append(
                            f"domain/{mod_name}.py:{node.lineno} references "
                            f"model prior '{node.attr}' instead of ThermalTwinProtocol"
                        )
                    elif (
                        isinstance(node, ast.Name)
                        and node.id in forbidden_model_prior_attrs
                    ):
                        violations.append(
                            f"domain/{mod_name}.py:{node.lineno} references "
                            f"model prior '{node.id}' instead of ThermalTwinProtocol"
                        )

    assert violations == [], "Layer 2a physics-isolation violations:\n" + "\n".join(
        violations
    )


def test_phase3_no_getattr_last_star_in_platforms_or_diagnostics() -> None:
    """Guard 2: zero `getattr(..., 'last_*')` in HA platforms or diagnostics."""
    pkg_dir = (
        Path(__file__).resolve().parents[1] / "custom_components" / "betonbatterij"
    )
    checked = (*_ALL_HA_PLATFORM_FILES, "diagnostics.py")
    violations: list[str] = []

    for rel in checked:
        path = pkg_dir / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and node.args[1].value.startswith("last_")
            ):
                violations.append(
                    f"{rel}:{node.lineno} uses forbidden "
                    f"getattr(..., {node.args[1].value!r})"
                )

    assert violations == [], (
        "Untyped coordinator attribute lookups detected:\n" + "\n".join(violations)
    )


def test_phase3_no_getattr_on_twin_in_domain() -> None:
    """Guard 2b: zero undocumented `getattr(twin, ...)` calls in `domain/`."""
    domain_dir = (
        Path(__file__).resolve().parents[1]
        / "custom_components"
        / "betonbatterij"
        / "domain"
    )
    py_files = sorted(domain_dir.glob("*.py"))
    assert len(py_files) >= 24
    violations: list[str] = []

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 1
            ):
                target = node.args[0]
                is_twin_target = (
                    isinstance(target, ast.Name) and "twin" in target.id.lower()
                ) or (
                    isinstance(target, ast.Attribute) and "twin" in target.attr.lower()
                )
                if is_twin_target:
                    violations.append(
                        f"domain/{py_file.name}:{node.lineno} uses forbidden "
                        f"{ast.unparse(node)}"
                    )

    assert violations == [], (
        "Undocumented getattr(twin, ...) calls in domain/ (use typed "
        "ThermalTwinProtocol properties/methods instead):\n" + "\n".join(violations)
    )


def test_phase3_no_import_error_ha_stubs_in_compat_or_config_flow() -> None:
    """Guard 3: zero `try/except ImportError` HA stubs in compat/config_flow."""
    pkg_dir = (
        Path(__file__).resolve().parents[1] / "custom_components" / "betonbatterij"
    )
    violations: list[str] = []

    def _catches_import_error(handler: ast.ExceptHandler) -> bool:
        if handler.type is None:
            return True
        if isinstance(handler.type, ast.Name):
            return handler.type.id in ("ImportError", "ModuleNotFoundError")
        if isinstance(handler.type, ast.Tuple):
            return any(
                isinstance(el, ast.Name)
                and el.id in ("ImportError", "ModuleNotFoundError")
                for el in handler.type.elts
            )
        return False

    for rel in ("ha_bridge/_ha_compat.py", "config_flow.py"):
        path = pkg_dir / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                for handler in node.handlers:
                    if _catches_import_error(handler):
                        violations.append(
                            f"{rel}:{handler.lineno} contains forbidden "
                            f"ImportError/ModuleNotFoundError fallback"
                        )

    assert violations == [], "Forbidden ImportError stubs detected:\n" + "\n".join(
        violations
    )


def test_phase3_hassfest_translations_parity_and_no_title_placeholders() -> None:
    """Guard 4: Hassfest title placeholder check + exact en/nl JSON parity."""
    pkg_dir = (
        Path(__file__).resolve().parents[1] / "custom_components" / "betonbatterij"
    )
    strings_bytes = (pkg_dir / "strings.json").read_bytes()
    en_bytes = (pkg_dir / "translations" / "en.json").read_bytes()
    nl_bytes = (pkg_dir / "translations" / "nl.json").read_bytes()

    assert strings_bytes == en_bytes, (
        "strings.json and translations/en.json must be byte-for-byte identical"
    )

    en_data = json.loads(en_bytes.decode("utf-8"))
    nl_data = json.loads(nl_bytes.decode("utf-8"))
    assert _collect_json_leaf_keys(en_data) == _collect_json_leaf_keys(nl_data)

    placeholder_re = re.compile(r"\{[^{}]+\}")
    title_violations: list[str] = []
    for label, payload in (
        ("strings.json", json.loads(strings_bytes.decode("utf-8"))),
        ("translations/en.json", en_data),
        ("translations/nl.json", nl_data),
    ):
        for section in ("config", "options"):
            steps = payload.get(section, {}).get("step", {})
            for step_id, step_body in steps.items():
                title = str(step_body.get("title", ""))
                if placeholder_re.search(title):
                    title_violations.append(
                        f"{label} {section}.step.{step_id}.title={title!r}"
                    )

    assert title_violations == [], (
        "Hassfest forbids placeholders in step.*.title:\n" + "\n".join(title_violations)
    )


def test_phase3_strategy_a_only_and_zero_dead_code_symbols() -> None:
    """Guard 5: Strategy A only and zero deleted legacy symbols in integration."""
    pkg_dir = (
        Path(__file__).resolve().parents[1] / "custom_components" / "betonbatterij"
    )
    dead_tokens: tuple[str, ...] = (
        "fixed_supply_temp_c",
        "HeatPumpProfile",
        "PlannerProtocol",
        "FLOOR_PLUS_AC",
        "include_good_friday",
        "flow_cap_",
        "build_snapshot_payload",
        "sww_active",
        "unmodeled_heat_rate_c_per_h",
    )
    hits: list[str] = []
    for path in sorted(pkg_dir.rglob("*")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        if path.suffix not in (".py", ".json"):
            continue
        rel = path.relative_to(pkg_dir).as_posix()
        text = path.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for tok in dead_tokens:
                if tok in line:
                    hits.append(f"{rel}:{line_no} references dead symbol {tok!r}")

    assert hits == [], (
        "Dead Strategy-B/legacy symbols found in custom_components/:\n"
        + "\n".join(hits)
    )
