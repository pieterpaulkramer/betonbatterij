"""Unit tests for LTS backfill, executor offloading, calibration, rollback & reset."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from homeassistant.components import recorder as rec_mod
from homeassistant.components.recorder import history as hist_mod
from homeassistant.components.recorder import statistics as stat_mod
from homeassistant.exceptions import ServiceValidationError
from homeassistant.util import dt as dt_util

from custom_components.betonbatterij import diagnostics
from custom_components.betonbatterij.const import (
    AC_MODE_COOL,
    AC_MODE_HEAT,
    AC_MODE_OFF,
    AC_MODE_OTHER,
    DOMAIN,
    DT_STEP_S,
    FLAG_AC_COOL_KT,
    FLAG_GAP_BRIDGED,
    FLAG_LTS_BACKFILL,
    TELEMETRY_DB_FILENAME,
    TELEMETRY_DB_TABLE,
    TELEMETRY_RETENTION_DAYS,
)
from custom_components.betonbatterij.domain import contracts
from custom_components.betonbatterij.domain.calibration import pipeline
from custom_components.betonbatterij.domain.twin.engine import DigitalTwinEngine
from custom_components.betonbatterij.house_config import (
    HOUSE_ENTITIES,
    ROOM_SENSORS,
    RoomSensorConfig,
)
from custom_components.betonbatterij.runtime import maintenance, twin_runtime
from custom_components.betonbatterij.telemetry import backfill
from custom_components.betonbatterij.telemetry.accumulator_core import (
    WindowCloseResult,
)
from custom_components.betonbatterij.telemetry.backfill import (
    HistoricalStateEvent,
    RecorderBackfillData,
    _build_lts_row_at,
    _LtsSeriesLookup,
    reconstruct_backfill_rows,
)
from custom_components.betonbatterij.telemetry.telemetry_db import (
    HATelemetryStore,
    TelemetryDatabase,
    TelemetryStorageError,
)
from tests.conftest import (
    FakeHass,
    async_make_coordinator,
    cancel_debounce,
    make_coordinator,
    make_ringbuffer_row,
)


class _StubEngine:
    def __init__(self) -> None:
        self.calls: int = 0

    def process_5m_window(
        self, raw_row: dict[str, Any], **_kwargs: Any
    ) -> dict[str, float]:
        self.calls += 1
        t_wk = float(raw_row["t_air_wk_c"])
        t_kt = float(raw_row["t_air_kantoor_c"])
        return {
            "t_floor_wk_c": t_wk if math.isfinite(t_wk) else float("nan"),
            "d_est_wk_w": 0.0,
            "q_fh_wk_w": 0.0,
            "t_hind6h_wk_c": float("nan"),
            "t_floor_kt_c": t_kt if math.isfinite(t_kt) else float("nan"),
            "d_est_kt_w": 0.0,
            "q_fh_kt_w": 0.0,
            "t_hind6h_kt_c": float("nan"),
        }

    def get_zone_snapshot(self, _zone: str) -> Any:
        return SimpleNamespace(open_window_active=False)


def test_backfill_swap_timestamp_utc_and_300s_alignment(tmp_path: Path) -> None:
    """Backfill respects pre/post-swap sensors and aligns rows on 300 s grid."""
    swap_ts = 1_763_000_600
    custom_rooms = dict(ROOM_SENSORS)
    custom_rooms["wk"] = RoomSensorConfig(
        temp_entity_id="sensor.new_wk_temp",
        humidity_entity_id="sensor.new_wk_hum",
        pre_swap_temp_entity_id="sensor.old_wk_temp",
        swap_timestamp_utc=swap_ts,
    )

    eng = _StubEngine()
    db, _ = TelemetryDatabase.open(tmp_path / "swap.db")

    raw_start = 1_763_000_000
    end_ts = 1_763_001_200
    events = [
        HistoricalStateEvent(
            ts_utc=raw_start,
            entity_id=HOUSE_ENTITIES.outdoor_temp_dak,
            state_str="6.5",
            attributes={},
            last_changed_utc=raw_start,
            last_reported_utc=raw_start,
        ),
        HistoricalStateEvent(
            ts_utc=raw_start,
            entity_id="sensor.old_wk_temp",
            state_str="19.2",
            attributes={},
            last_changed_utc=raw_start,
            last_reported_utc=raw_start,
        ),
        HistoricalStateEvent(
            ts_utc=raw_start + 100,
            entity_id="sensor.new_wk_temp",
            state_str="24.9",
            attributes={},
            last_changed_utc=raw_start + 100,
            last_reported_utc=raw_start + 100,
        ),
        HistoricalStateEvent(
            ts_utc=swap_ts + 50,
            entity_id="sensor.new_wk_temp",
            state_str="20.4",
            attributes={},
            last_changed_utc=swap_ts + 50,
            last_reported_utc=swap_ts + 50,
        ),
    ]

    rows = reconstruct_backfill_rows(
        engine=eng,  # type: ignore[arg-type]
        lts_series={},
        lts_units={},
        raw_events=events,
        lts_start_ts=raw_start - 3600,
        raw_start_ts=raw_start,
        end_ts=end_ts,
        room_sensors=custom_rooms,
    )
    added = db.append_rows(rows)

    assert len(rows) == 4
    assert added == 4
    assert eng.calls == 4
    cols = db.get_columns()
    assert cols["ts_utc"] == [
        raw_start + 300,
        raw_start + 600,
        raw_start + 900,
        raw_start + 1200,
    ]
    assert math.isclose(float(cols["t_air_wk_c"][0]), 19.2, abs_tol=1e-5)
    assert math.isclose(float(cols["t_air_wk_c"][1]), 19.2, abs_tol=1e-5)
    assert math.isclose(float(cols["t_air_wk_c"][2]), 20.4, abs_tol=1e-5)
    assert math.isclose(float(cols["t_air_wk_c"][3]), 20.4, abs_tol=1e-5)


def test_build_lts_row_at_flag_and_p_prim_th_nan_vs_finite(tmp_path: Path) -> None:
    """Verify LTS backfill rows carry `FLAG_LTS_BACKFILL` and honest `p_prim_th_w`."""
    ts = 1_763_000_300
    wk_eid = ROOM_SENSORS["wk"].temp_entity_id
    dak_eid = HOUSE_ENTITIES.outdoor_temp_dak

    base_lookups = {
        wk_eid: _LtsSeriesLookup([(ts - 300, 19.8), (ts, 19.8)]),
        dak_eid: _LtsSeriesLookup([(ts - 300, 6.0), (ts, 6.0)]),
    }

    # Missing WP flow / outlet / inlet -> FLAG_LTS_BACKFILL set, p_prim_th_w is NaN
    row_missing_all = _build_lts_row_at(
        ts=ts,
        lookups=base_lookups,
        lts_units={},
        entities=HOUSE_ENTITIES,
        room_sensors=ROOM_SENSORS,
        prev_buf_top=None,
        prev_buf_bot=None,
    )
    assert row_missing_all is not None
    assert bool(int(row_missing_all["flags"]) & FLAG_LTS_BACKFILL) is True
    assert math.isnan(float(row_missing_all["p_prim_th_w"]))

    # Missing wp_inlet_temp -> p_prim_th_w remains NaN
    partial_inlet_missing = dict(base_lookups)
    partial_inlet_missing[HOUSE_ENTITIES.wp_pump_flow] = _LtsSeriesLookup([(ts, 15.0)])
    partial_inlet_missing[HOUSE_ENTITIES.wp_outlet_temp] = _LtsSeriesLookup(
        [(ts, 30.5)]
    )
    row_missing_inlet = _build_lts_row_at(
        ts=ts,
        lookups=partial_inlet_missing,
        lts_units={},
        entities=HOUSE_ENTITIES,
        room_sensors=ROOM_SENSORS,
        prev_buf_top=None,
        prev_buf_bot=None,
    )
    assert row_missing_inlet is not None
    assert math.isnan(float(row_missing_inlet["p_prim_th_w"]))

    # Missing wp_pump_flow while temps present -> p_prim_th_w remains NaN
    partial_flow_missing = dict(base_lookups)
    partial_flow_missing[HOUSE_ENTITIES.wp_outlet_temp] = _LtsSeriesLookup([(ts, 30.5)])
    partial_flow_missing[HOUSE_ENTITIES.wp_inlet_temp] = _LtsSeriesLookup([(ts, 27.5)])
    row_missing_flow = _build_lts_row_at(
        ts=ts,
        lookups=partial_flow_missing,
        lts_units={},
        entities=HOUSE_ENTITIES,
        room_sensors=ROOM_SENSORS,
        prev_buf_top=None,
        prev_buf_bot=None,
    )
    assert row_missing_flow is not None
    assert math.isnan(float(row_missing_flow["p_prim_th_w"]))

    # All three primary sensors present -> finite p_prim_th_w & FLAG_LTS_BACKFILL
    complete_lookups = dict(partial_inlet_missing)
    complete_lookups[HOUSE_ENTITIES.wp_inlet_temp] = _LtsSeriesLookup([(ts, 27.5)])
    row_complete = _build_lts_row_at(
        ts=ts,
        lookups=complete_lookups,
        lts_units={},
        entities=HOUSE_ENTITIES,
        room_sensors=ROOM_SENSORS,
        prev_buf_top=28.0,
        prev_buf_bot=26.5,
    )
    assert row_complete is not None
    assert bool(int(row_complete["flags"]) & FLAG_LTS_BACKFILL) is True
    expected_w = 69.73 * 15.0 * (30.5 - 27.5)
    assert math.isclose(float(row_complete["p_prim_th_w"]), expected_w, rel_tol=1e-9)

    # End-to-end replay preserves FLAG_LTS_BACKFILL only on LTS rows
    db, _ = TelemetryDatabase.open(tmp_path / "lts.db")
    stub_eng = _StubEngine()
    lts_start = 1_763_000_100
    raw_start = 1_763_000_700
    end_ts = 1_763_001_000
    rows = reconstruct_backfill_rows(
        engine=stub_eng,  # type: ignore[arg-type]
        lts_series={
            wk_eid: [(lts_start, 19.5), (raw_start, 19.5)],
            dak_eid: [(lts_start, 6.0), (raw_start, 6.0)],
        },
        lts_units={},
        raw_events=[
            HistoricalStateEvent(
                ts_utc=raw_start,
                entity_id=dak_eid,
                state_str="6.0",
                attributes={},
                last_changed_utc=raw_start,
                last_reported_utc=raw_start,
            ),
            HistoricalStateEvent(
                ts_utc=raw_start,
                entity_id=wk_eid,
                state_str="19.6",
                attributes={},
                last_changed_utc=raw_start,
                last_reported_utc=raw_start,
            ),
        ],
        lts_start_ts=lts_start,
        raw_start_ts=raw_start,
        end_ts=end_ts,
    )
    added = db.append_rows(rows)
    assert len(rows) == 2
    assert added == 2
    cols = db.get_columns()
    assert bool(int(cols["flags"][0]) & FLAG_LTS_BACKFILL) is True
    assert math.isnan(float(cols["p_prim_th_w"][0]))
    assert bool(int(cols["flags"][1]) & FLAG_LTS_BACKFILL) is False


def test_build_lts_row_at_ac_mode_summer_winter_and_shoulder() -> None:
    """Verify LTS backfill AC mode distinguishes cooling, heating, & shoulder."""
    ts = 1_763_000_300
    kt_eid = ROOM_SENSORS["kantoor"].temp_entity_id
    dak_eid = HOUSE_ENTITIES.outdoor_temp_dak
    ac_eid = HOUSE_ENTITIES.ac_kantoor_power_w

    def _row_for(t_out: float, t_kt: float, p_ac_w: float) -> dict[str, Any]:
        lookups = {
            kt_eid: _LtsSeriesLookup([(ts - 300, t_kt), (ts, t_kt)]),
            dak_eid: _LtsSeriesLookup([(ts - 300, t_out), (ts, t_out)]),
            ac_eid: _LtsSeriesLookup([(ts - 300, p_ac_w), (ts, p_ac_w)]),
        }
        row = _build_lts_row_at(
            ts=ts,
            lookups=lookups,
            lts_units={},
            entities=HOUSE_ENTITIES,
            room_sensors=ROOM_SENSORS,
            prev_buf_top=None,
            prev_buf_bot=None,
        )
        assert row is not None
        return row

    row_summer = _row_for(26.0, 24.5, 450.0)
    assert row_summer["ac_mode_code"] == AC_MODE_COOL
    assert bool(int(row_summer["flags"]) & FLAG_AC_COOL_KT) is True

    row_winter = _row_for(5.0, 18.0, 450.0)
    assert row_winter["ac_mode_code"] == AC_MODE_HEAT
    assert bool(int(row_winter["flags"]) & FLAG_AC_COOL_KT) is False

    row_shoulder = _row_for(16.0, 21.8, 450.0)
    assert row_shoulder["ac_mode_code"] == AC_MODE_OTHER
    assert bool(int(row_shoulder["flags"]) & FLAG_AC_COOL_KT) is False

    row_idle = _row_for(26.0, 24.5, 15.0)
    assert row_idle["ac_mode_code"] == AC_MODE_OFF
    assert bool(int(row_idle["flags"]) & FLAG_AC_COOL_KT) is False


@pytest.mark.anyio
async def test_backfill_does_not_call_hass_states_get_from_executor_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`hass.states.get` must only be called on the event-loop thread."""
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

    monkeypatch.setattr(rec_mod, "get_instance", lambda _hass: _RecInstanceStub())
    monkeypatch.setattr(
        hist_mod, "get_significant_states", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(
        stat_mod, "statistics_during_period", lambda *_args, **_kwargs: {}
    )

    fetched = await backfill.async_fetch_recorder_backfill_data(
        hass=hass_stub,
        now_utc=1_763_670_300.0,
    )
    assert fetched is None
    assert off_loop_calls == []


@pytest.mark.anyio
async def test_manual_calibration_offloads_solver_and_skips_concurrent_5m_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calibration offloads solver to executor while skipping concurrent 5m ticks."""
    real_eng_for_snaps = DigitalTwinEngine()

    class _DelayedThreePhaseEngine:
        def __init__(self) -> None:
            self.param_epoch = 0
            self.cop_diagnostics: dict[str, Any] = {}
            self.solver_started = threading.Event()
            self.allow_solver_finish = threading.Event()
            self.context_calls = 0
            self.solver_input_ts: list[int] = []
            self.solver_modes: list[str] = []
            self.applied_recent_is_none: bool | None = None
            self.applied_plans: list[Mapping[str, Any]] = []

        def capture_calibration_context(self) -> dict[str, Any]:
            self.context_calls += 1
            return {"ctx_version": self.context_calls}

        def apply_calibration_plan(
            self,
            plan: Any,
            recent_columns: Mapping[str, Sequence[float | int]] | None = None,
        ) -> dict[str, Any]:
            self.applied_plans.append(vars(plan))
            self.applied_recent_is_none = recent_columns is None
            return {
                "accepted_any": True,
                "accepted_wk": True,
                "accepted_kantoor": True,
                "mode": plan.mode,
            }

        def get_zone_snapshot(self, zone: contracts.ZoneId) -> Any:
            return real_eng_for_snaps.get_zone_snapshot(zone)

        def to_state_dict(self) -> dict[str, Any]:
            return {}

    hass, _entry, coord = await async_make_coordinator(
        use_thread_executor=True, start_runtime=False
    )
    fake_engine = _DelayedThreePhaseEngine()
    coord._twin._engine = fake_engine  # type: ignore[assignment]

    def _delayed_compute(
        columns: Mapping[str, Sequence[float | int]],
        context: Mapping[str, Any],
        mode: str = "manual",
        *,
        episode_bank: Any = None,
        inhibit_reason: str | None = None,
    ) -> pipeline.CalibrationRunResult:
        _ = (episode_bank, inhibit_reason)
        fake_engine.solver_input_ts = [int(ts) for ts in columns["ts_utc"]]
        fake_engine.solver_modes.append(mode)
        fake_engine.solver_started.set()
        assert fake_engine.allow_solver_finish.wait(timeout=5.0)
        return pipeline.CalibrationRunResult(
            plan=SimpleNamespace(  # type: ignore[arg-type]
                ctx_version=context["ctx_version"],
                mode=mode,
                n_train_rows=len(fake_engine.solver_input_ts),
                accepted_any=True,
            ),
            episode_bank=None,
            episode_bank_dict=None,
        )

    monkeypatch.setattr(
        pipeline,
        "compute_calibration_plan",
        _delayed_compute,
    )

    # Sunday 03:15 auto_weekly with empty ringbuffer exits cleanly
    sunday_dt = datetime(2026, 11, 22, 3, 15, 0, tzinfo=UTC)
    assert sunday_dt.weekday() == 6
    await coord._async_on_weekly_calibration_slot(sunday_dt)
    assert fake_engine.context_calls == 0
    assert coord.fit_sensor_generation == 0

    t0 = 1_763_670_000
    await hass.async_add_executor_job(
        coord.telemetry_store.database.append_rows,
        [make_ringbuffer_row(t0 + idx * DT_STEP_S, idx=idx) for idx in range(3)],
    )

    cal_task = asyncio.create_task(coord.async_trigger_manual_calibration())
    try:
        started = await asyncio.get_running_loop().run_in_executor(
            None, fake_engine.solver_started.wait, 5.0
        )
        assert started is True
        assert coord._twin._lock.locked() is True
        assert cal_task.done() is False

        # A live 5m tick arriving while calibration holds `_twin._lock` skips.
        skipped_ts = t0 + 3 * DT_STEP_S
        await coord._async_on_5m_tick(datetime.fromtimestamp(skipped_ts, tz=UTC))
        assert coord.telemetry_store.row_count == 3
        assert cal_task.done() is False

        # Direct store append simulates an external write (no SQLite re-read on apply).
        ts_live_tick = t0 + 3 * DT_STEP_S
        await coord.telemetry_store.async_append_row(
            make_ringbuffer_row(ts_live_tick, idx=3)
        )
        assert cal_task.done() is False

        fake_engine.allow_solver_finish.set()
        outcome = await asyncio.wait_for(cal_task, timeout=5.0)
    finally:
        fake_engine.allow_solver_finish.set()
        if not cal_task.done():
            cal_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await cal_task

    assert outcome["accepted_wk"] is True
    assert outcome["accepted_kantoor"] is True
    assert fake_engine.solver_input_ts == [t0, t0 + DT_STEP_S, t0 + 2 * DT_STEP_S]
    assert fake_engine.applied_recent_is_none is True
    assert coord.fit_sensor_generation == 1
    assert coord.data is not None
    assert coord.data.ringbuffer_rows == 4


@pytest.mark.anyio
async def test_coordinator_refresh_14d_eval_preserves_gang_k_hx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 6h evaluation forwards full context including calibrated `gang`."""
    base_eng = DigitalTwinEngine()
    base_eng.hydraulics.update_k_hx({"gang": 142.5})

    class _PureEvalEngineStub:
        def __init__(self) -> None:
            self.param_epoch = 7
            self.eval_report_wk: Any = None
            self.eval_report_kt: Any = None
            self.captured_ctx: Any = None
            self.applied_expected_epoch: int | None = None
            self.refreshed_snapshots = False

        def capture_calibration_context(self) -> Any:
            return base_eng.capture_calibration_context()

        def apply_14d_evaluation_reports(
            self,
            rep_wk: Any,
            rep_kt: Any,
            *,
            expected_param_epoch: int | None = None,
        ) -> None:
            self.eval_report_wk = rep_wk
            self.eval_report_kt = rep_kt
            self.applied_expected_epoch = expected_param_epoch
            self.refreshed_snapshots = True

        def get_zone_snapshot(self, zone: contracts.ZoneId) -> Any:
            return base_eng.get_zone_snapshot(zone)

        def to_state_dict(self) -> dict[str, Any]:
            return {}

    _hass, _entry, coord = await async_make_coordinator(
        use_thread_executor=True, start_runtime=False
    )
    stub_eng = _PureEvalEngineStub()
    coord._twin._engine = stub_eng  # type: ignore[assignment]

    def _stub_eval_reports(
        _cols: Mapping[str, Sequence[float | int]],
        ctx: Any,
    ) -> tuple[Any, Any]:
        stub_eng.captured_ctx = ctx
        return ("rep_wk_stub", "rep_kt_stub")

    monkeypatch.setattr(
        pipeline,
        "compute_14d_evaluation_reports",
        _stub_eval_reports,
    )
    await coord.telemetry_store.async_append_row(
        make_ringbuffer_row(1_763_670_000, idx=0)
    )

    await coord._async_refresh_14d_eval(flush_requested=False)

    assert stub_eng.captured_ctx is not None
    assert math.isclose(
        float(stub_eng.captured_ctx.k_hx_by_group_w_k["gang"]), 142.5, abs_tol=1e-9
    )
    assert stub_eng.eval_report_wk == "rep_wk_stub"
    assert stub_eng.eval_report_kt == "rep_kt_stub"
    assert stub_eng.applied_expected_epoch == 7
    assert stub_eng.refreshed_snapshots is True
    assert coord.fit_sensor_generation == 1


@pytest.mark.anyio
async def test_coordinator_calibration_logs_activity_to_ha_logbook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify calibration summaries format cleanly and emit `logbook.log` calls."""
    wk_out = SimpleNamespace(
        accepted=False,
        reason="Regime 'heating_and_coast' |bias_end| degraded",
        holdout_before=SimpleNamespace(overall_6h=SimpleNamespace(j_eval_c=0.51)),
        holdout_after=SimpleNamespace(overall_6h=SimpleNamespace(j_eval_c=0.35)),
    )
    kt_out = SimpleNamespace(
        accepted=True,
        reason="Accepted (manual)",
        holdout_before=SimpleNamespace(overall_6h=SimpleNamespace(j_eval_c=0.58)),
        holdout_after=SimpleNamespace(overall_6h=SimpleNamespace(j_eval_c=0.37)),
    )
    msg = maintenance.format_calibration_activity_message(
        "manual",
        37.2,
        {
            "accepted_wk": False,
            "accepted_kantoor": True,
            "outcome_wk": wk_out,
            "outcome_kantoor": kt_out,
        },
        {"n_cv_runs": 10, "n_dhw_runs": 8, "rmse_cop_14d": 0.49},
    )
    assert "37s" in msg
    assert "wk: geweigerd (0.51 -> 0.35 °C" in msg
    assert "kantoor: geaccepteerd (0.58 -> 0.37 °C)" in msg
    assert "COP: 10 CV / 8 SWW (RMSE 0.49)" in msg

    events: list[str] = []

    def _record_logbook(_data: Any) -> None:
        events.append("logbook")

    hass_logbook = FakeHass()
    hass_logbook.services.register("logbook", "log", _record_logbook)

    class _CalEngineStub:
        def __init__(self) -> None:
            self.param_epoch = 0
            self.cop_diagnostics = {
                "n_cv_runs": 10,
                "n_dhw_runs": 8,
                "rmse_cop_14d": 0.49,
            }

        def capture_calibration_context(self) -> dict[str, Any]:
            return {}

        def apply_calibration_plan(
            self, _plan: Any, _recent_cols: Any = None
        ) -> dict[str, Any]:
            return {
                "accepted_any": True,
                "accepted_wk": False,
                "accepted_kantoor": True,
                "outcome_wk": wk_out,
                "outcome_kantoor": kt_out,
            }

        def get_zone_snapshot(self, zone: str) -> Any:
            return SimpleNamespace(zone=zone)

        def to_state_dict(self) -> dict[str, Any]:
            return {}

    replan_flags: list[bool] = []
    _hass, _entry, coord = await async_make_coordinator(
        hass_logbook, start_runtime=False
    )
    coord._twin._engine = _CalEngineStub()  # type: ignore[assignment]

    def _stub_compute_plan(
        _cols: Any,
        _ctx: Any,
        _mode: str = "manual",
        *,
        episode_bank: Any = None,
        inhibit_reason: str | None = None,
    ) -> pipeline.CalibrationRunResult:
        _ = (episode_bank, inhibit_reason)
        return pipeline.CalibrationRunResult(
            plan=SimpleNamespace(ok=True, accepted_any=True),  # type: ignore[arg-type]
            episode_bank=None,
            episode_bank_dict=None,
        )

    monkeypatch.setattr(
        pipeline,
        "compute_calibration_plan",
        _stub_compute_plan,
    )
    orig_publish = coord.publish_fit_update
    orig_flush = coord.async_flush_storage

    def _spy_publish(*, replan: bool = False) -> None:
        events.append("publish")
        replan_flags.append(replan)
        orig_publish(replan=replan)

    async def _spy_flush() -> None:
        events.append("flush")
        await orig_flush()

    coord.publish_fit_update = _spy_publish  # type: ignore[method-assign]
    coord.async_flush_storage = _spy_flush  # type: ignore[method-assign]
    await coord.async_trigger_manual_calibration()

    assert replan_flags == [True]
    assert events == ["publish", "flush", "logbook"]
    logged = hass_logbook.services.calls
    assert len(logged) == 1
    assert logged[0][0] == "logbook"
    assert logged[0][1] == "log"
    assert "kantoor: geaccepteerd (0.58 -> 0.37 °C)" in logged[0][2]["message"]


@pytest.mark.anyio
async def test_rollback_and_reset_offload_eval_to_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rollback and reset offload 48h replay & 14d eval to executor, apply on-loop."""
    loop_tid = threading.get_ident()
    hass_stub = FakeHass(gated_executor=True)
    hass_stub.allow_job_finish.set()
    _hass, _entry, coord = await async_make_coordinator(hass_stub, start_runtime=False)
    await hass_stub.async_add_executor_job(
        coord.telemetry_store.database.append_rows,
        [
            make_ringbuffer_row(1_763_670_300),
            make_ringbuffer_row(1_763_670_600),
        ],
    )
    hass_stub.job_started.clear()
    hass_stub.allow_job_finish.clear()
    compute_replay_calls: list[tuple[int, int]] = []
    apply_replay_threads: list[int] = []
    orig_compute = pipeline.compute_48h_replay
    orig_apply = coord.engine.apply_48h_replay

    def _tracked_compute(
        columns: Mapping[str, Sequence[float | int]],
        context: Any,
    ) -> Any:
        compute_replay_calls.append(
            (threading.get_ident(), len(columns.get("ts_utc", ())))
        )
        return orig_compute(columns, context)

    def _tracked_apply(
        replay: Any,
        *,
        catchup_columns: Mapping[str, Sequence[float | int]] | None = None,
    ) -> None:
        apply_replay_threads.append(threading.get_ident())
        orig_apply(replay, catchup_columns=catchup_columns)

    monkeypatch.setattr(pipeline, "compute_48h_replay", _tracked_compute)
    monkeypatch.setattr(coord.engine, "apply_48h_replay", _tracked_apply)

    flush_calls = 0
    orig_flush = coord.async_flush_storage

    async def _tracked_flush() -> None:
        nonlocal flush_calls
        flush_calls += 1
        await orig_flush()

    monkeypatch.setattr(coord, "async_flush_storage", _tracked_flush)

    # Empty-stack rollback returns False without flushing or bumping generation
    assert await coord.async_trigger_rollback() is False
    assert flush_calls == 0
    assert coord.fit_sensor_generation == 0
    assert compute_replay_calls == []
    assert apply_replay_threads == []

    coord.engine.snapshot_stack.append(
        coord.engine._capture_snapshot(reason="test_snap")
    )

    rb_task: asyncio.Task[bool] | None = None
    reset_task: asyncio.Task[None] | None = None
    try:
        # 1. Rollback offloads 48h replay & 14d eval off-loop and applies on-loop
        rb_task = asyncio.create_task(coord.async_trigger_rollback())
        started = await asyncio.get_running_loop().run_in_executor(
            None, hass_stub.job_started.wait, 5.0
        )
        assert started is True
        assert compute_replay_calls == []
        assert apply_replay_threads == []
        await asyncio.wait_for(coord.async_set_comfort_value(33.0), timeout=1.0)
        hass_stub.allow_job_finish.set()
        assert await asyncio.wait_for(rb_task, timeout=5.0) is True
        assert len(compute_replay_calls) == 1
        assert compute_replay_calls[0][0] != loop_tid
        assert compute_replay_calls[0][1] == 2
        assert apply_replay_threads == [loop_tid]

        # 2. Reset offloads 48h replay & 14d eval off-loop and applies on-loop
        hass_stub.job_started.clear()
        hass_stub.allow_job_finish.clear()
        reset_task = asyncio.create_task(coord.async_trigger_reset())
        started2 = await asyncio.get_running_loop().run_in_executor(
            None, hass_stub.job_started.wait, 5.0
        )
        assert started2 is True
        assert len(compute_replay_calls) == 1
        assert len(apply_replay_threads) == 1
        await asyncio.wait_for(coord.async_set_comfort_value(35.0), timeout=1.0)
        hass_stub.allow_job_finish.set()
        await asyncio.wait_for(reset_task, timeout=5.0)
        assert len(compute_replay_calls) == 2
        assert compute_replay_calls[1][0] != loop_tid
        assert compute_replay_calls[1][1] == 2
        assert apply_replay_threads == [loop_tid, loop_tid]
    finally:
        hass_stub.allow_job_finish.set()
        for pending in (rb_task, reset_task):
            if pending is not None:
                if not pending.done():
                    pending.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending


@pytest.mark.anyio
async def test_coordinator_shutdown_cancels_active_backfill_holding_lock() -> None:
    """Shutdown cancels active backfill task holding `TwinRuntime._lock` promptly."""
    _hass, _entry, coord = make_coordinator()

    backfill_locked = asyncio.Event()
    backfill_cancelled = False

    async def _stuck_backfill() -> None:
        nonlocal backfill_cancelled
        async with coord._twin._lock:
            backfill_locked.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                backfill_cancelled = True
                raise

    coord._background_tasks.add(asyncio.create_task(_stuck_backfill()))
    await asyncio.wait_for(backfill_locked.wait(), timeout=2.0)
    assert coord._twin._lock.locked() is True

    await asyncio.wait_for(coord.async_shutdown(), timeout=2.0)
    assert backfill_cancelled is True
    assert coord._is_shut_down is True
    assert coord._twin._lock.locked() is False


@pytest.mark.anyio
async def test_6h_maintenance_prunes_rows_older_than_90_days() -> None:
    """6-hour maintenance prunes rows older than 90 days while keeping newer rows."""
    hass, _entry, coord = await async_make_coordinator(
        use_thread_executor=True, start_runtime=False
    )
    latest_ts = 1_770_000_000
    cutoff_ts = latest_ts - TELEMETRY_RETENTION_DAYS * 86_400

    await hass.async_add_executor_job(
        coord.telemetry_store.database.append_rows,
        [
            make_ringbuffer_row(cutoff_ts - 600, idx=0),
            make_ringbuffer_row(cutoff_ts - 300, idx=1),
            make_ringbuffer_row(cutoff_ts, idx=2),
            make_ringbuffer_row(latest_ts - DT_STEP_S, idx=3),
            make_ringbuffer_row(latest_ts, idx=4),
        ],
    )
    assert coord.telemetry_store.row_count == 5

    # Pass `_now` 20 days after `latest_ts` to prove retention anchors on
    # `latest_ts_utc` (newest stored row) rather than wall-clock `_now`.
    await coord._async_on_6h_maintenance(
        datetime.fromtimestamp(latest_ts + 20 * 86_400, tz=UTC)
    )

    assert coord.telemetry_store.row_count == 3
    assert coord.telemetry_store.stats.oldest_ts_utc == cutoff_ts
    assert coord.telemetry_store.latest_ts_utc == latest_ts
    cols = await hass.async_add_executor_job(coord.telemetry_store.database.get_columns)
    assert cols["ts_utc"] == [cutoff_ts, latest_ts - DT_STEP_S, latest_ts]


def _make_sample_backfill_data(base_ts: int) -> tuple[int, RecorderBackfillData]:
    """Build a 3-timestamp sample backfill payload (2 reconstructed 5m rows)."""
    backfill_end_ts = base_ts + 2 * DT_STEP_S
    wk_eid = ROOM_SENSORS["wk"].temp_entity_id
    kt_eid = ROOM_SENSORS["kantoor"].temp_entity_id
    dak_eid = HOUSE_ENTITIES.outdoor_temp_dak
    events: list[HistoricalStateEvent] = []
    for ts in (base_ts, base_ts + DT_STEP_S, backfill_end_ts):
        events.extend(
            [
                HistoricalStateEvent(
                    ts_utc=float(ts),
                    entity_id=dak_eid,
                    state_str="5.5",
                    attributes={},
                    last_changed_utc=float(ts),
                    last_reported_utc=float(ts),
                ),
                HistoricalStateEvent(
                    ts_utc=float(ts),
                    entity_id=wk_eid,
                    state_str="20.4",
                    attributes={},
                    last_changed_utc=float(ts),
                    last_reported_utc=float(ts),
                ),
                HistoricalStateEvent(
                    ts_utc=float(ts),
                    entity_id=kt_eid,
                    state_str="19.1",
                    attributes={},
                    last_changed_utc=float(ts),
                    last_reported_utc=float(ts),
                ),
            ]
        )
    return (
        backfill_end_ts,
        RecorderBackfillData(
            lts_points={},
            lts_units={},
            raw_events=events,
            lts_start_ts=base_ts - 3600,
            raw_start_ts=base_ts,
            end_ts=backfill_end_ts,
        ),
    )


@pytest.mark.anyio
async def test_cold_start_maintenance_commits_backfill_and_guards_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backfill commits reconstructed rows directly and aborts safely on shutdown."""
    raw_start_ts = 1_765_000_200
    backfill_end_ts, backfill_payload = _make_sample_backfill_data(raw_start_ts)

    # Part 1: Direct commit swaps engine, updates `last_raw_row`, and updates stats.
    _hass, _entry, coord = await async_make_coordinator(
        use_thread_executor=True, start_runtime=False
    )
    orig_engine = coord.engine

    async def _fake_fetch(**_kwargs: Any) -> RecorderBackfillData:
        return backfill_payload

    monkeypatch.setattr(maintenance, "async_fetch_recorder_backfill_data", _fake_fetch)

    added = await coord._async_run_cold_start_backfill()
    assert added == 2
    assert coord.engine is not orig_engine
    assert coord.telemetry_store.row_count == 2
    assert int(coord.last_raw_row["ts_utc"]) == backfill_end_ts
    assert coord.clock_guard.last_accepted_utc == backfill_end_ts

    cols = await _hass.async_add_executor_job(
        coord.telemetry_store.database.get_columns
    )
    assert cols["ts_utc"] == [raw_start_ts + DT_STEP_S, backfill_end_ts]

    # Part 2: Shutdown mid-backfill before commit aborts with 0 rows written.
    _hass2, _entry2, coord2 = await async_make_coordinator(
        use_thread_executor=True, start_runtime=False
    )
    orig_reconstruct = backfill.reconstruct_backfill_rows
    reconstruct_started = threading.Event()
    allow_reconstruct_finish = threading.Event()

    async def _fake_fetch_shutdown(**_kwargs: Any) -> RecorderBackfillData:
        return backfill_payload

    def _reconstruct_gated(*args: Any, **kwargs: Any) -> list[dict[str, float | int]]:
        reconstruct_started.set()
        assert allow_reconstruct_finish.wait(timeout=5.0)
        return orig_reconstruct(*args, **kwargs)

    monkeypatch.setattr(
        maintenance, "async_fetch_recorder_backfill_data", _fake_fetch_shutdown
    )
    monkeypatch.setattr(maintenance, "reconstruct_backfill_rows", _reconstruct_gated)

    bf_shutdown_task = asyncio.create_task(coord2._async_run_cold_start_backfill())
    try:
        assert await asyncio.get_running_loop().run_in_executor(
            None, reconstruct_started.wait, 5.0
        )
        # Trigger real shutdown on the event loop while reconstruction runs off-loop.
        await coord2.async_shutdown()
        allow_reconstruct_finish.set()
        result_aborted = await asyncio.wait_for(bf_shutdown_task, timeout=5.0)
    finally:
        allow_reconstruct_finish.set()
        if not bf_shutdown_task.done():
            bf_shutdown_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await bf_shutdown_task

    assert result_aborted == 0
    assert coord2.is_shut_down() is True
    assert coord2._maintenance.is_closed() is True
    db_path2 = Path(_hass2.config.path(TELEMETRY_DB_FILENAME))
    with contextlib.closing(sqlite3.connect(str(db_path2))) as raw_conn2:
        row_cnt = raw_conn2.execute(
            f"SELECT COUNT(*) FROM {TELEMETRY_DB_TABLE}"
        ).fetchone()
    assert row_cnt == (0,)


@pytest.mark.anyio
async def test_cold_start_backfill_waits_for_inflight_5m_tick_and_aborts_if_populated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backfill waits on an in-flight 5m tick and aborts if populated."""
    raw_start_ts = 1_765_100_200
    _backfill_end_ts, _backfill_data = _make_sample_backfill_data(raw_start_ts)
    inflight_ts = 1_765_101_000
    skipped_ts = inflight_ts + DT_STEP_S

    _hass, _entry, coord = await async_make_coordinator(
        use_thread_executor=True, seed_house=True, start_runtime=False
    )
    coord._twin.accumulator.start()
    order: list[str] = []
    append_entered = asyncio.Event()
    allow_append = asyncio.Event()
    fetch_called = False
    replace_called = False

    orig_append_row = coord.telemetry_store.async_append_row

    async def _gated_append_row(row: Mapping[str, float | int | None]) -> Any:
        order.append(f"append_entered:{int(row['ts_utc'] or 0)}")
        append_entered.set()
        await allow_append.wait()
        stats = await orig_append_row(row)
        order.append(f"append_committed:{int(row['ts_utc'] or 0)}")
        return stats

    orig_replace_engine = coord._twin._replace_engine_locked

    def _tracked_replace_engine(new_engine: DigitalTwinEngine) -> None:
        nonlocal replace_called
        replace_called = True
        orig_replace_engine(new_engine)

    async def _unexpected_fetch(**_kwargs: Any) -> RecorderBackfillData:
        nonlocal fetch_called
        fetch_called = True
        return _backfill_data

    monkeypatch.setattr(coord.telemetry_store, "async_append_row", _gated_append_row)
    monkeypatch.setattr(coord._twin, "_replace_engine_locked", _tracked_replace_engine)
    monkeypatch.setattr(
        maintenance, "async_fetch_recorder_backfill_data", _unexpected_fetch
    )

    tick_task = asyncio.create_task(
        coord._async_on_5m_tick(datetime.fromtimestamp(inflight_ts, tz=UTC))
    )
    bf_task: asyncio.Task[int] | None = None
    try:
        await asyncio.wait_for(append_entered.wait(), timeout=5.0)
        bf_task = asyncio.create_task(coord._async_run_cold_start_backfill())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        # Backfill waits behind the active 5m tick on `TwinRuntime._lock`.
        assert bf_task.done() is False
        assert coord._twin._maintenance_waiters == 1
        assert fetch_called is False
        assert replace_called is False

        # A second 5m tick arriving while backfill is waiting skips cleanly.
        close_calls = 0
        orig_close = coord._twin.accumulator.close_window

        def _spy_close(*args: Any, **kwargs: Any) -> Any:
            nonlocal close_calls
            close_calls += 1
            return orig_close(*args, **kwargs)

        monkeypatch.setattr(coord._twin.accumulator, "close_window", _spy_close)
        coord._twin.accumulator.core.ingest_state(
            entity_id=coord._twin.room_sensors["wk"].temp_entity_id,
            state_str="22.3",
            attributes={},
            t_mono=time.monotonic(),
            last_changed_utc=float(inflight_ts + 60),
            last_reported_utc=float(inflight_ts + 60),
        )
        await coord._async_on_5m_tick(datetime.fromtimestamp(skipped_ts, tz=UTC))
        assert close_calls == 0
        assert coord.clock_guard.last_accepted_utc == inflight_ts
        assert order == [f"append_entered:{inflight_ts}"]

        allow_append.set()
        await asyncio.wait_for(tick_task, timeout=5.0)
        added = await asyncio.wait_for(bf_task, timeout=5.0)
    finally:
        allow_append.set()
        for pending in (tick_task, bf_task):
            if pending is not None and not pending.done():
                pending.cancel()
            if pending is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending

    assert added == 0
    assert fetch_called is False
    assert replace_called is False
    assert coord._twin._maintenance_waiters == 0
    assert coord.telemetry_store.row_count == 1
    assert order == [
        f"append_entered:{inflight_ts}",
        f"append_committed:{inflight_ts}",
    ]
    cols = await _hass.async_add_executor_job(
        coord.telemetry_store.database.get_columns
    )
    assert cols["ts_utc"] == [inflight_ts]
    assert int(coord.last_raw_row["ts_utc"]) == inflight_ts


@pytest.mark.anyio
async def test_sqlite_transient_errors_and_shutdown_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify transient SQLite error resilience and shutdown guards."""
    t0 = 1_770_026_700
    t1 = t0 + DT_STEP_S
    t2 = t1 + DT_STEP_S

    # 1a. Transient OperationalError on 5m tick still advances state & keeps dt=300 s.
    hass, entry, coord = await async_make_coordinator(
        FakeHass(tmp_path=tmp_path / "live", use_thread_executor=True),
        entry_id="sqlite_live",
        now_utc=t0,
        seed_house=True,
        start_runtime=False,
    )
    coord._twin.accumulator.start()
    await coord.telemetry_store.async_append_row(make_ringbuffer_row(t0, idx=0))
    assert coord.telemetry_store.latest_ts_utc == t0

    notify_calls: list[int] = []
    orig_set_updated_data = coord.async_set_updated_data

    def _spy_set_updated_data(data: Any) -> None:
        notify_calls.append(1)
        orig_set_updated_data(data)

    monkeypatch.setattr(coord, "async_set_updated_data", _spy_set_updated_data)

    step_dts: list[float] = []
    orig_apply_window = coord._twin._async_apply_closed_window

    async def _spy_apply_window(
        closed: WindowCloseResult,
        step_dt_s: float,
        *,
        is_summer_mode: bool,
    ) -> Any:
        step_dts.append(step_dt_s)
        return await orig_apply_window(closed, step_dt_s, is_summer_mode=is_summer_mode)

    append_attempts = 0
    orig_append_row = coord.telemetry_store.async_append_row

    async def _fail_first_append(row: Mapping[str, float | int | None]) -> Any:
        nonlocal append_attempts
        append_attempts += 1
        if append_attempts == 1:
            raise TelemetryStorageError("database is locked")
        return await orig_append_row(row)

    monkeypatch.setattr(coord._twin, "_async_apply_closed_window", _spy_apply_window)
    monkeypatch.setattr(coord.telemetry_store, "async_append_row", _fail_first_append)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await coord._async_on_5m_tick(datetime.fromtimestamp(t1, tz=UTC))
    assert "Failed persisting 5m telemetry row" in caplog.text
    assert int(coord.last_raw_row["ts_utc"]) == t1
    assert len(coord.runtime_state.mode.t_out_72h_ring) == 1
    assert notify_calls == [1]
    assert coord.data is not None
    assert coord.telemetry_store.latest_ts_utc == t0

    await coord._async_on_5m_tick(datetime.fromtimestamp(t2, tz=UTC))
    assert step_dts == [float(DT_STEP_S), float(DT_STEP_S)]
    assert coord.telemetry_store.latest_ts_utc == t2
    assert coord.telemetry_store.row_count == 2

    # 1b. Restart gaps are not bridged at boot; the first 5m tick handles them
    # and tolerates transient TelemetryStorageError.
    monkeypatch.setattr(dt_util, "utcnow", lambda: datetime.fromtimestamp(t2, tz=UTC))
    hass_b = FakeHass(tmp_path=tmp_path / "boot", use_thread_executor=True)
    store_b, _ = await HATelemetryStore.async_open(
        hass_b, Path(hass_b.config.path(TELEMETRY_DB_FILENAME))
    )
    await store_b.async_append_row(make_ringbuffer_row(t2 - 600, idx=0))

    async def _always_locked_append(
        _self: HATelemetryStore, _row: Mapping[str, float | int | None]
    ) -> Any:
        raise TelemetryStorageError("database is locked")

    monkeypatch.setattr(HATelemetryStore, "async_append_row", _always_locked_append)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _, _, coord_b = await async_make_coordinator(
            hass_b, entry_id="sqlite_boot", now_utc=t2, seed_house=True
        )
    cancel_debounce(coord_b)
    assert coord_b._runtime_started is True
    assert int(coord_b.last_raw_row["ts_utc"]) == t2 - 600
    assert "Failed persisting 5m telemetry row" not in caplog.text

    with caplog.at_level(logging.WARNING):
        await coord_b._async_on_5m_tick(datetime.fromtimestamp(t2, tz=UTC))
    assert int(coord_b.last_raw_row["ts_utc"]) == t2
    assert bool(int(coord_b.last_raw_row["flags"]) & FLAG_GAP_BRIDGED) is True
    assert "Failed persisting 5m telemetry row" in caplog.text
    await coord_b.async_shutdown()

    # 2. Transient TelemetryStorageError during 6h prune logs WARNING & runs 14d eval.
    async def _fail_prune(_retention_days: int = TELEMETRY_RETENTION_DAYS) -> int:
        raise TelemetryStorageError("database is locked")

    eval_flushes: list[bool] = []

    async def _spy_refresh_eval(
        *, flush_requested: bool = False
    ) -> maintenance.MaintenanceOutcome:
        eval_flushes.append(flush_requested)
        return maintenance.MaintenanceOutcome(fit_updated=False, should_flush=False)

    with monkeypatch.context() as mp_prune:
        mp_prune.setattr(coord.telemetry_store, "async_prune_old_rows", _fail_prune)
        mp_prune.setattr(
            coord._maintenance, "async_refresh_14d_eval", _spy_refresh_eval
        )
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            await coord._async_on_6h_maintenance(datetime.fromtimestamp(t2, tz=UTC))
    assert "Failed pruning old SQLite telemetry rows" in caplog.text
    assert eval_flushes == [True]

    # 3. Diagnostics reads cached stats cleanly even after shutdown (O(1), zero I/O).
    await coord.async_shutdown()
    diag_shut = await diagnostics.async_get_config_entry_diagnostics(hass, entry)
    assert diag_shut["ringbuffer"]["row_count"] == 2
    assert diag_shut["ringbuffer"]["latest_ts_utc"] == t2

    # 4. Export & telemetry snapshot reject already shut-down coordinators cleanly.
    with pytest.raises(ServiceValidationError) as exc_csv:
        await coord.async_trigger_export_csv(str(tmp_path / "export_shut"))
    assert exc_csv.value.translation_domain == DOMAIN
    assert exc_csv.value.translation_key == "entry_not_loaded"

    with pytest.raises(ServiceValidationError) as exc_snap:
        await coord.async_get_telemetry_snapshot()
    assert exc_snap.value.translation_domain == DOMAIN
    assert exc_snap.value.translation_key == "entry_not_loaded"


@pytest.mark.anyio
async def test_coordinator_restart_and_gap_bridging_on_file_backed_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restart reloads DB, restores state, & bridges 600 s gap on 5m tick."""
    now_utc = 1_770_027_000
    prev_ts = now_utc - 600
    clock_utc = [prev_ts]
    monkeypatch.setattr(
        dt_util,
        "utcnow",
        lambda: datetime.fromtimestamp(clock_utc[0], tz=UTC),
    )

    # Coordinator #1: setup, record 1 live 5m tick at prev_ts, shut down.
    hass1 = FakeHass(tmp_path=tmp_path, use_thread_executor=True)
    _, _, coord1 = await async_make_coordinator(
        hass1, entry_id="restart_1", now_utc=prev_ts, seed_house=True
    )
    cancel_debounce(coord1)
    bf_tasks = [
        t for t in coord1._background_tasks if "cold_start_backfill" in t.get_name()
    ]
    if bf_tasks:
        await asyncio.wait_for(asyncio.gather(*bf_tasks), timeout=2.0)

    await coord1._async_on_5m_tick(datetime.fromtimestamp(prev_ts, tz=UTC))
    assert coord1.telemetry_store.row_count == 1
    assert coord1.telemetry_store.latest_ts_utc == prev_ts
    assert (tmp_path / TELEMETRY_DB_FILENAME).is_file()

    await coord1.async_shutdown()

    # Coordinator #2: fresh Hass on same config dir, 600 s later -> restore only;
    # first regular 5m tick bridges the 600 s gap with FLAG_GAP_BRIDGED.
    clock_utc[0] = now_utc
    hass2 = FakeHass(tmp_path=tmp_path, use_thread_executor=True)

    restored_before_tick: list[int] = []
    window_invocations: list[float] = []
    orig_apply_window = twin_runtime.TwinRuntime._async_apply_closed_window

    async def _spy_apply_window(
        self: twin_runtime.TwinRuntime,
        closed: Any,
        step_dt_s: float,
        *,
        is_summer_mode: bool,
    ) -> Any:
        restored_before_tick.append(int(self.last_raw_row.get("ts_utc", 0) or 0))
        window_invocations.append(step_dt_s)
        return await orig_apply_window(
            self, closed, step_dt_s, is_summer_mode=is_summer_mode
        )

    monkeypatch.setattr(
        twin_runtime.TwinRuntime, "_async_apply_closed_window", _spy_apply_window
    )

    _, _, coord2 = await async_make_coordinator(
        hass2, entry_id="restart_2", now_utc=now_utc, seed_house=True
    )
    cancel_debounce(coord2)

    assert window_invocations == []
    assert int(coord2.last_raw_row["ts_utc"]) == prev_ts
    assert coord2.telemetry_store.row_count == 1

    await coord2._async_on_5m_tick(datetime.fromtimestamp(now_utc, tz=UTC))
    assert restored_before_tick == [prev_ts]
    assert window_invocations == [600.0]
    assert int(coord2.last_raw_row["ts_utc"]) == now_utc
    assert coord2.clock_guard.last_accepted_utc == now_utc
    assert coord2.telemetry_store.row_count == 2

    cols = await hass2.async_add_executor_job(
        coord2.telemetry_store.database.get_columns
    )
    assert cols["ts_utc"] == [prev_ts, now_utc]
    assert bool(int(cols["flags"][0]) & FLAG_GAP_BRIDGED) is False
    assert bool(int(cols["flags"][1]) & FLAG_GAP_BRIDGED) is True

    await coord2.async_shutdown()


@pytest.mark.anyio
@pytest.mark.parametrize("operation", ["calibration", "rollback"])
async def test_calibration_and_param_mutation_wait_for_inflight_5m_tick(
    operation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calibration & rollback wait on an in-flight 5m tick with no extra 48h read."""
    t0 = 1_765_300_200
    inflight_ts = t0 + DT_STEP_S
    _hass, _entry, coord = await async_make_coordinator(
        use_thread_executor=True, seed_house=True, start_runtime=False
    )
    coord._twin.accumulator.start()
    await coord.telemetry_store.async_append_row(make_ringbuffer_row(t0, idx=0))

    order: list[str] = []
    solver_ts: list[int] = []
    apply_extra_cols: list[Any] = []
    append_entered = asyncio.Event()
    allow_append = asyncio.Event()

    if operation == "calibration":

        def _spy_compute(
            cols: Mapping[str, Sequence[float | int]],
            _ctx: Any,
            _mode: str = "manual",
            *,
            episode_bank: Any = None,
            inhibit_reason: str | None = None,
        ) -> pipeline.CalibrationRunResult:
            _ = (episode_bank, inhibit_reason)
            order.append("compute")
            solver_ts.extend(int(ts) for ts in cols["ts_utc"])
            return pipeline.CalibrationRunResult(
                plan=SimpleNamespace(accepted_any=True),  # type: ignore[arg-type]
                episode_bank=None,
                episode_bank_dict=None,
            )

        def _spy_apply_plan(
            _plan: Any,
            recent_columns: Mapping[str, Sequence[float | int]] | None = None,
        ) -> dict[str, Any]:
            apply_extra_cols.append(recent_columns)
            return {
                "accepted_any": True,
                "accepted_wk": True,
                "accepted_kantoor": True,
            }

        monkeypatch.setattr(
            pipeline,
            "compute_calibration_plan",
            _spy_compute,
        )
        monkeypatch.setattr(coord.engine, "apply_calibration_plan", _spy_apply_plan)
    else:
        coord.engine.snapshot_stack.append(
            coord.engine._capture_snapshot(reason="lock_test")
        )
        orig_compute_replay = pipeline.compute_48h_replay

        def _spy_compute_replay(
            cols: Mapping[str, Sequence[float | int]],
            ctx: Any,
        ) -> Any:
            order.append("compute")
            solver_ts.extend(int(ts) for ts in cols["ts_utc"])
            return orig_compute_replay(cols, ctx)

        orig_apply_replay = coord.engine.apply_48h_replay

        def _spy_apply_replay(
            replay: Any,
            *,
            catchup_columns: Mapping[str, Sequence[float | int]] | None = None,
        ) -> None:
            apply_extra_cols.append(catchup_columns)
            orig_apply_replay(replay, catchup_columns=catchup_columns)

        monkeypatch.setattr(
            pipeline,
            "compute_48h_replay",
            _spy_compute_replay,
        )
        monkeypatch.setattr(coord.engine, "apply_48h_replay", _spy_apply_replay)

    orig_append_row = coord.telemetry_store.async_append_row

    async def _gated_append_row(row: Mapping[str, float | int | None]) -> Any:
        order.append("append_entered")
        append_entered.set()
        await allow_append.wait()
        stats = await orig_append_row(row)
        order.append("append_committed")
        return stats

    get_columns_calls = 0
    orig_get_columns = coord.telemetry_store.database.get_columns

    def _counting_get_columns(*args: Any, **kwargs: Any) -> Any:
        nonlocal get_columns_calls
        get_columns_calls += 1
        if get_columns_calls > 1:
            raise AssertionError("Unexpected extra 48h SQLite re-read under lock")
        return orig_get_columns(*args, **kwargs)

    monkeypatch.setattr(coord.telemetry_store, "async_append_row", _gated_append_row)
    monkeypatch.setattr(
        coord.telemetry_store.database, "get_columns", _counting_get_columns
    )

    tick_task = asyncio.create_task(
        coord._async_on_5m_tick(datetime.fromtimestamp(inflight_ts, tz=UTC))
    )
    maint_task: asyncio.Task[Any] | None = None
    try:
        await asyncio.wait_for(append_entered.wait(), timeout=5.0)
        if operation == "calibration":
            maint_task = asyncio.create_task(coord.async_trigger_manual_calibration())
        else:
            maint_task = asyncio.create_task(coord.async_trigger_rollback())

        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert maint_task.done() is False
        assert "compute" not in order

        allow_append.set()
        await asyncio.wait_for(tick_task, timeout=5.0)
        await asyncio.wait_for(maint_task, timeout=5.0)
    finally:
        allow_append.set()
        for pending in (tick_task, maint_task):
            if pending is not None and not pending.done():
                pending.cancel()
            if pending is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending

    assert order == ["append_entered", "append_committed", "compute"]
    assert solver_ts == [t0, inflight_ts]
    assert apply_extra_cols == [None]
    assert get_columns_calls == 1


@pytest.mark.anyio
async def test_shutdown_drains_inflight_5m_tick_before_flush(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`async_shutdown()` drains `async_drain_5m_tick()` before Layer-1 flush."""
    inflight_ts = 1_765_400_400
    hass = FakeHass(tmp_path=tmp_path, use_thread_executor=True)
    _hass, _entry, coord = await async_make_coordinator(
        hass, entry_id="shut_drain", seed_house=True, start_runtime=False
    )
    coord._twin.accumulator.start()

    order: list[str] = []
    append_entered = asyncio.Event()
    allow_append = asyncio.Event()
    bg_drained = asyncio.Event()

    orig_append_row = coord.telemetry_store.async_append_row

    async def _gated_append_row(row: Mapping[str, float | int | None]) -> Any:
        order.append("append_entered")
        append_entered.set()
        await allow_append.wait()
        stats = await orig_append_row(row)
        order.append("append_committed")
        return stats

    orig_drain_bg = coord._async_drain_background_tasks

    async def _tracked_drain_bg() -> None:
        await orig_drain_bg()
        bg_drained.set()

    orig_flush = coord.async_flush_storage

    async def _tracked_flush() -> None:
        order.append("flush_storage")
        await orig_flush()

    monkeypatch.setattr(coord.telemetry_store, "async_append_row", _gated_append_row)
    monkeypatch.setattr(coord, "_async_drain_background_tasks", _tracked_drain_bg)
    monkeypatch.setattr(coord, "async_flush_storage", _tracked_flush)

    caplog.clear()
    tick_task = asyncio.create_task(
        coord._async_on_5m_tick(datetime.fromtimestamp(inflight_ts, tz=UTC))
    )
    shut_task: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(append_entered.wait(), timeout=5.0)
        with caplog.at_level(logging.WARNING):
            shut_task = asyncio.create_task(coord.async_shutdown())
            await asyncio.wait_for(bg_drained.wait(), timeout=5.0)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert shut_task.done() is False
            assert "flush_storage" not in order

            allow_append.set()
            await asyncio.wait_for(tick_task, timeout=5.0)
            await asyncio.wait_for(shut_task, timeout=5.0)
    finally:
        allow_append.set()
        for pending in (tick_task, shut_task):
            if pending is not None and not pending.done():
                pending.cancel()
            if pending is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending

    assert order == ["append_entered", "append_committed", "flush_storage"]
    assert "Failed persisting 5m telemetry row" not in caplog.text
    with contextlib.closing(
        sqlite3.connect(str(Path(hass.config.path(TELEMETRY_DB_FILENAME))))
    ) as raw_conn:
        stored_ts = [
            int(row[0])
            for row in raw_conn.execute(
                f"SELECT ts_utc FROM {TELEMETRY_DB_TABLE}"
            ).fetchall()
        ]
    assert stored_ts == [inflight_ts]


@pytest.mark.anyio
async def test_5m_tick_skipped_during_cal_preserves_accum_and_shutdown(
    tmp_path: Path,
) -> None:
    """Skipped 5m ticks keep accumulator data; shutdown skips waiting on calibration."""
    t0 = 1_765_500_300
    t1 = t0 + DT_STEP_S
    t2 = t1 + DT_STEP_S

    hass = FakeHass(tmp_path=tmp_path / "skip", use_thread_executor=True)
    _hass, _entry, coord = await async_make_coordinator(
        hass, entry_id="skip_cal", seed_house=True, start_runtime=False
    )
    coord._twin.accumulator.start()

    await coord._async_on_5m_tick(datetime.fromtimestamp(t0, tz=UTC))
    assert coord.telemetry_store.row_count == 1
    assert coord.clock_guard.last_accepted_utc == t0

    wk_entity = coord._twin.room_sensors["wk"].temp_entity_id
    coord._twin.accumulator.core.ingest_state(
        entity_id=wk_entity,
        state_str="21.75",
        attributes={},
        t_mono=time.monotonic(),
        last_changed_utc=float(t0 + 60),
        last_reported_utc=float(t0 + 60),
    )

    async with coord._twin.maintenance_session():
        await coord._async_on_5m_tick(datetime.fromtimestamp(t1, tz=UTC))
        assert coord.telemetry_store.row_count == 1
        assert coord.clock_guard.last_accepted_utc == t0
        # Shutdown does not wait for an active calibration lock.
        await asyncio.wait_for(coord.async_shutdown(), timeout=1.0)
        assert coord._twin._lock.locked() is True

    # On a fresh coordinator, the next tick after skipping closes with dt=600 s
    # and preserves the sensor sample recorded before the skipped tick.
    hass2 = FakeHass(tmp_path=tmp_path / "resume", use_thread_executor=True)
    _hass2, _entry2, coord2 = await async_make_coordinator(
        hass2, entry_id="resume_cal", seed_house=True, start_runtime=False
    )
    coord2._twin.accumulator.start()
    await coord2._async_on_5m_tick(datetime.fromtimestamp(t0, tz=UTC))
    coord2._twin.accumulator.core.ingest_state(
        entity_id=coord2._twin.room_sensors["wk"].temp_entity_id,
        state_str="21.75",
        attributes={},
        t_mono=time.monotonic(),
        last_changed_utc=float(t0 + 60),
        last_reported_utc=float(t0 + 60),
    )
    async with coord2._twin.maintenance_session():
        await coord2._async_on_5m_tick(datetime.fromtimestamp(t1, tz=UTC))
    assert coord2.telemetry_store.row_count == 1

    await coord2._async_on_5m_tick(datetime.fromtimestamp(t2, tz=UTC))
    cols = await hass2.async_add_executor_job(
        coord2.telemetry_store.database.get_columns, 10
    )
    assert [int(ts) for ts in cols["ts_utc"]] == [t0, t2]
    assert bool(int(cols["flags"][1]) & FLAG_GAP_BRIDGED) is True
    assert cols["t_air_wk_c"][1] == pytest.approx(21.75)
    await coord2.async_shutdown()
