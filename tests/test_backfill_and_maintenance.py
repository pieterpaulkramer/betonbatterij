"""Unit tests for LTS backfill, executor offloading, calibration, rollback & reset."""

from __future__ import annotations

import asyncio
import contextlib
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from homeassistant.components import recorder as rec_mod
from homeassistant.components.recorder import history as hist_mod
from homeassistant.components.recorder import statistics as stat_mod

from custom_components.betonbatterij.const import (
    AC_MODE_COOL,
    AC_MODE_HEAT,
    AC_MODE_OFF,
    AC_MODE_OTHER,
    DT_STEP_S,
    FLAG_AC_COOL_KT,
    FLAG_LTS_BACKFILL,
)
from custom_components.betonbatterij.domain import contracts
from custom_components.betonbatterij.domain.twin.engine import DigitalTwinEngine
from custom_components.betonbatterij.ha_bridge import backfill, maintenance
from custom_components.betonbatterij.ha_bridge.backfill import (
    HistoricalStateEvent,
    _build_lts_row_at,
    _LtsSeriesLookup,
    replay_backfill_into_engine,
)
from custom_components.betonbatterij.ha_bridge.storage_ring import ColumnarRingBuffer
from custom_components.betonbatterij.house_config import (
    HOUSE_ENTITIES,
    ROOM_SENSORS,
    RoomSensorConfig,
)
from tests.conftest import FakeHass, make_coordinator, make_ringbuffer_row


class _StubEngine:
    def __init__(self) -> None:
        self.calls: int = 0
        self.eval_refreshed: bool = False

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

    def refresh_14d_evaluation(self, _cols: dict[str, Any]) -> dict[str, Any]:
        self.eval_refreshed = True
        return {}

    def get_zone_snapshot(self, _zone: str) -> Any:
        return SimpleNamespace(open_window_active=False)


def test_backfill_swap_timestamp_utc_and_300s_alignment() -> None:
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
    rb = ColumnarRingBuffer()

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

    added = replay_backfill_into_engine(
        engine=eng,  # type: ignore[arg-type]
        ringbuffer=rb,
        lts_series={},
        lts_units={},
        raw_events=events,
        lts_start_ts=raw_start - 3600,
        raw_start_ts=raw_start,
        end_ts=end_ts,
        room_sensors=custom_rooms,
    )

    assert added == 4
    assert eng.eval_refreshed is True
    cols = rb.get_columns()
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


def test_build_lts_row_at_flag_and_p_prim_th_nan_vs_finite() -> None:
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
    rb = ColumnarRingBuffer()
    stub_eng = _StubEngine()
    lts_start = 1_763_000_100
    raw_start = 1_763_000_700
    end_ts = 1_763_001_000
    added = replay_backfill_into_engine(
        engine=stub_eng,  # type: ignore[arg-type]
        ringbuffer=rb,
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
    assert added == 2
    cols = rb.get_columns()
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

    rb = ColumnarRingBuffer(chunk_rows=16, num_chunks=2)
    eng = DigitalTwinEngine()
    ring_store_stub = SimpleNamespace(async_save_dirty=lambda: asyncio.sleep(0))
    await backfill.async_run_cold_start_backfill(
        hass=hass_stub,
        engine=eng,
        ringbuffer=rb,
        ring_store=ring_store_stub,  # type: ignore[arg-type]
        now_utc=1_763_670_300.0,
    )
    assert off_loop_calls == []


@pytest.mark.anyio
async def test_manual_calibration_offloads_solver_and_replays_live_rows() -> None:
    """Calibration offloads solver to executor & replays concurrent live rows."""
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
            self.applied_recent_ts: list[int] = []
            self.applied_plans: list[Mapping[str, Any]] = []

        def capture_calibration_context(self) -> dict[str, Any]:
            self.context_calls += 1
            return {"ctx_version": self.context_calls}

        def compute_calibration_plan(
            self,
            columns: Mapping[str, Sequence[float | int]],
            context: Mapping[str, Any],
            mode: str = "manual",
        ) -> Any:
            self.solver_input_ts = [int(ts) for ts in columns["ts_utc"]]
            self.solver_modes.append(mode)
            self.solver_started.set()
            assert self.allow_solver_finish.wait(timeout=5.0)
            return SimpleNamespace(
                ctx_version=context["ctx_version"],
                mode=mode,
                n_train_rows=len(self.solver_input_ts),
                accepted_any=True,
            )

        def apply_calibration_plan(
            self,
            plan: Any,
            recent_columns: Mapping[str, Sequence[float | int]],
        ) -> dict[str, Any]:
            self.applied_plans.append(vars(plan))
            self.applied_recent_ts = [int(ts) for ts in recent_columns["ts_utc"]]
            return {
                "accepted_any": True,
                "accepted_wk": True,
                "accepted_kantoor": True,
                "mode": plan.mode,
            }

        def get_zone_snapshot(self, zone: contracts.ZoneId) -> Any:
            return real_eng_for_snaps.get_zone_snapshot(zone)

        def to_state_dict(self, *, include_episode_bank: bool = True) -> dict[str, Any]:
            return {"episode_bank": {}} if include_episode_bank else {}

    _hass, _entry, coord = make_coordinator(use_thread_executor=True)
    fake_engine = _DelayedThreePhaseEngine()
    coord.engine = fake_engine  # type: ignore[assignment]

    # Sunday 03:15 auto_weekly with empty ringbuffer exits cleanly
    sunday_dt = datetime(2026, 11, 22, 3, 15, 0, tzinfo=UTC)
    assert sunday_dt.weekday() == 6
    await coord._async_on_weekly_calibration_slot(sunday_dt)
    assert fake_engine.context_calls == 0
    assert coord.fit_sensor_generation == 0

    t0 = 1_763_670_000
    for idx in range(3):
        coord.ringbuffer.append_row(make_ringbuffer_row(t0 + idx * DT_STEP_S, idx=idx))

    cal_task = asyncio.create_task(coord.async_trigger_manual_calibration())
    try:
        started = await asyncio.get_running_loop().run_in_executor(
            None, fake_engine.solver_started.wait, 5.0
        )
        assert started is True
        assert coord._calibration_lock.locked() is True
        assert cal_task.done() is False

        # Simulate a live 5-minute tick appending while calibration runs off-loop
        ts_live_tick = t0 + 3 * DT_STEP_S
        coord.ringbuffer.append_row(make_ringbuffer_row(ts_live_tick, idx=3))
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
    assert fake_engine.applied_recent_ts == [
        t0,
        t0 + DT_STEP_S,
        t0 + 2 * DT_STEP_S,
        ts_live_tick,
    ]
    assert coord.fit_sensor_generation == 1
    assert coord.data is not None
    assert coord.data.ringbuffer_rows == 4


@pytest.mark.anyio
async def test_coordinator_refresh_14d_eval_preserves_gang_k_hx() -> None:
    """Verify 6h evaluation forwards full context including calibrated `gang`."""
    base_eng = DigitalTwinEngine(k_hx_by_group_w_k={"gang": 142.5})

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

        def compute_14d_evaluation_reports(
            self,
            _cols: Mapping[str, Sequence[float | int]],
            ctx: Any = None,
        ) -> tuple[Any, Any]:
            self.captured_ctx = ctx
            return ("rep_wk_stub", "rep_kt_stub")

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

        def to_state_dict(self, *, include_episode_bank: bool = True) -> dict[str, Any]:
            return {"episode_bank": {}} if include_episode_bank else {}

    _hass, _entry, coord = make_coordinator(use_thread_executor=True)
    stub_eng = _PureEvalEngineStub()
    coord.engine = stub_eng  # type: ignore[assignment]
    coord.ringbuffer.append_row(make_ringbuffer_row(1_763_670_000, idx=0))

    await maintenance.async_refresh_14d_eval(coord, flush=False)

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
async def test_coordinator_calibration_logs_activity_to_ha_logbook() -> None:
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

    hass_logbook = FakeHass()
    hass_logbook.services.register("logbook", "log", lambda _data: None)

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

        def compute_calibration_plan(self, _cols: Any, _ctx: Any, _mode: str) -> Any:
            return SimpleNamespace(ok=True, accepted_any=True)

        def apply_calibration_plan(
            self, _plan: Any, _recent_cols: Any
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

        def to_state_dict(self, *, include_episode_bank: bool = True) -> dict[str, Any]:
            return {"episode_bank": {}} if include_episode_bank else {}

    replan_flags: list[bool] = []
    _hass, _entry, coord = make_coordinator(hass_logbook)
    coord.engine = _CalEngineStub()  # type: ignore[assignment]
    orig_publish = coord.publish_fit_update

    def _spy_publish(*, replan: bool = False) -> None:
        replan_flags.append(replan)
        orig_publish(replan=replan)

    coord.publish_fit_update = _spy_publish  # type: ignore[method-assign]
    await coord.async_trigger_manual_calibration()

    assert replan_flags == [True]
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
    hass_stub, _entry, coord = make_coordinator(gated_executor=True)
    coord.ringbuffer.append_row(make_ringbuffer_row(1_763_670_300))
    coord.ringbuffer.append_row(make_ringbuffer_row(1_763_670_600))
    compute_replay_calls: list[tuple[int, int]] = []
    apply_replay_threads: list[int] = []
    orig_compute = DigitalTwinEngine.compute_48h_replay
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

    monkeypatch.setattr(
        DigitalTwinEngine, "compute_48h_replay", staticmethod(_tracked_compute)
    )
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
    """Shutdown cancels `_backfill_task` holding `_calibration_lock` promptly."""
    _hass, _entry, coord = make_coordinator()

    backfill_locked = asyncio.Event()
    backfill_cancelled = False

    async def _stuck_backfill() -> None:
        nonlocal backfill_cancelled
        async with coord._calibration_lock:
            backfill_locked.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                backfill_cancelled = True
                raise

    coord._backfill_task = asyncio.create_task(_stuck_backfill())
    await asyncio.wait_for(backfill_locked.wait(), timeout=2.0)
    assert coord._calibration_lock.locked() is True

    await asyncio.wait_for(coord.async_shutdown(), timeout=2.0)
    assert backfill_cancelled is True
    assert coord._is_shut_down is True
    assert coord._calibration_lock.locked() is False
