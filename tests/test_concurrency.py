"""Deterministic concurrency & lock-hierarchy regression suite.

Validates serialized atomic twin persistence (`_layer1_save_lock`), shutdown
draining of in-flight Phase 2->3 execution rollback, `_execution_lock`
serialization for `active_control` toggles, auto-calibrate updates, and MHI
override clears, plus non-blocking multi-rate interleaving during blocked
actuator I/O and planning.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest
from homeassistant.util import dt as dt_util

from custom_components.betonbatterij import house_config
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.planner import planning_pipeline
from custom_components.betonbatterij.ha_bridge import coordinator as coord_mod
from tests.conftest import (
    cancel_debounce,
    make_control_intent,
    make_coordinator,
)

pytestmark = pytest.mark.concurrency


def _make_cv_and_ac_intent(now_utc: int) -> cc.ControlIntent:
    """Build a `ControlIntent` requesting both CV (`wk`) and MHI AC heat."""
    return make_control_intent(
        now_utc,
        cv_run_requested=True,
        t_sup_target_c=29,
        wk_primary=True,
        office_ac_intent=cc.OfficeAcIntent(
            cc.OfficeMode.AC_PREHEAT,
            "heat",
            21.0,
            "medium",
            send_command=True,
            reason=cc.ReasonCode.OFFICE_AC_PREHEAT,
        ),
    )


async def _setup_live_coord(
    now_utc: int, *, use_thread_executor: bool = False
) -> coord_mod.BetonBatterijCoordinator:
    _hass, _entry, coord = make_coordinator(
        entry_id="conc_entry",
        now_utc=now_utc,
        seed_house=True,
        wk_temp="19.0",
        use_thread_executor=use_thread_executor,
    )
    await coord.async_config_entry_first_refresh()
    await coord.async_set_active_control(enabled=True)
    cancel_debounce(coord)
    coord.last_control_intent = _make_cv_and_ac_intent(now_utc)
    return coord


@pytest.mark.anyio
async def test_twin_saves_serialized_and_atomic_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent twin saves serialize & persist atomic snapshots."""
    now_utc = 1_770_026_400
    _hass, _entry, coord = make_coordinator(entry_id="twin_save_entry")
    ts1 = now_utc
    ts2 = now_utc + 300
    coord.clock_guard.record_bridged_utc(ts1, 100.0)
    coord.engine.update_flow_rates({**coord.flow_rates_l_min, "wk": 4.5})
    coord.auto_calibrate_enabled = True

    ring_entered = asyncio.Event()
    allow_ring_finish = asyncio.Event()
    in_flight = 0
    max_in_flight = 0
    saved_docs: list[dict[str, Any]] = []

    async def _gated_ring_save() -> int:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        ring_entered.set()
        await allow_ring_finish.wait()
        in_flight -= 1
        return 1

    async def _recorded_state_save(doc: dict[str, Any]) -> None:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0)
        saved_docs.append(dict(doc))
        in_flight -= 1

    monkeypatch.setattr(coord.ring_store, "async_save_dirty", _gated_ring_save)
    monkeypatch.setattr(
        coord.persistence.state_store, "async_save", _recorded_state_save
    )

    flush_task = asyncio.create_task(coord.async_flush_storage())
    await asyncio.wait_for(ring_entered.wait(), timeout=1.0)

    coord.clock_guard.record_bridged_utc(ts2, 400.0)
    coord.engine.update_flow_rates({**coord.flow_rates_l_min, "wk": 6.5})

    save2_task = asyncio.create_task(
        coord.async_set_auto_calibrate(enabled=False, persist=True)
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert save2_task.done() is False
    assert max_in_flight == 1

    allow_ring_finish.set()
    await asyncio.wait_for(asyncio.gather(flush_task, save2_task), timeout=1.0)

    assert max_in_flight == 1
    assert len(saved_docs) == 2
    assert saved_docs[0]["last_ts_utc"] == ts1
    assert saved_docs[0]["auto_calibrate_enabled"] is True
    assert saved_docs[0]["engine"]["flow_rates_l_min"]["wk"] == pytest.approx(4.5)
    assert saved_docs[1]["last_ts_utc"] == ts2
    assert saved_docs[1]["auto_calibrate_enabled"] is False
    assert saved_docs[1]["engine"]["flow_rates_l_min"]["wk"] == pytest.approx(6.5)
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_shutdown_waits_for_inflight_execution_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown waits for in-flight Phase 2->3 rollback before flushing."""
    now_utc = (int(dt_util.utcnow().timestamp()) // 60) * 60
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    e = house_config.HOUSE_ENTITIES
    hass, _entry, coord = make_coordinator(
        entry_id="shut_exec_entry", now_utc=now_utc, seed_house=True, wk_temp="19.0"
    )
    hass.states.set(e.valve_bg, "on", last_reported=ts_dt)
    hass.states.set(e.pump_secondary_switch, "on", last_reported=ts_dt)
    hass.states.set(e.wp_z1_climate, "heat", {"temperature": 26.0}, last_reported=ts_dt)
    hass.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)

    await coord.async_config_entry_first_refresh()
    await coord.async_set_active_control(enabled=True)
    cancel_debounce(coord)
    coord.last_control_intent = _make_cv_and_ac_intent(now_utc)

    apply_entered = asyncio.Event()
    allow_apply_finish = asyncio.Event()

    async def _suspended_apply(*_args: Any, **_kwargs: Any) -> frozenset[str]:
        apply_entered.set()
        await allow_apply_finish.wait()
        return frozenset({"z1_heat", "mhi_ac"})

    monkeypatch.setattr(coord.actuator_adapter, "async_apply", _suspended_apply)

    exec_task = asyncio.create_task(
        coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
    )
    await asyncio.wait_for(apply_entered.wait(), timeout=1.0)

    assert len(coord.runtime_state.execution.eeprom_write_timestamps_24h) > 0
    assert coord.runtime_state.execution.last_z1_target_c == 29
    assert coord.runtime_state.overrides.mhi_last_sent_cmd is not None

    shutdown_task = asyncio.create_task(coord.async_shutdown())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert coord._is_shut_down is True
    assert shutdown_task.done() is False

    allow_apply_finish.set()
    await asyncio.wait_for(asyncio.gather(exec_task, shutdown_task), timeout=1.0)

    persisted = coord.runtime_store.latest_state
    assert persisted is not None
    assert persisted.execution.eeprom_write_timestamps_24h == ()
    assert persisted.execution.last_z1_target_c is None
    assert persisted.overrides.mhi_last_sent_cmd is None


@pytest.mark.anyio
async def test_active_control_toggle_serialized_with_inflight_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent active_control False->True toggles serialize on execution lock."""
    now_utc = (int(dt_util.utcnow().timestamp()) // 60) * 60
    coord = await _setup_live_coord(now_utc)

    apply_entered = asyncio.Event()
    allow_apply_finish = asyncio.Event()
    events: list[str] = []

    orig_rollback = coord.execution_fsm.rollback_failed_steps

    def _tracked_rollback(failed: frozenset[str]) -> None:
        events.append("rollback")
        orig_rollback(failed)

    monkeypatch.setattr(coord.execution_fsm, "rollback_failed_steps", _tracked_rollback)

    async def _suspended_apply(*_args: Any, **_kwargs: Any) -> frozenset[str]:
        apply_entered.set()
        await allow_apply_finish.wait()
        return frozenset({"valves_open", "mhi_ac"})

    monkeypatch.setattr(coord.actuator_adapter, "async_apply", _suspended_apply)

    exec_task = asyncio.create_task(
        coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
    )
    await asyncio.wait_for(apply_entered.wait(), timeout=1.0)

    async def _toggle(*, enabled: bool, label: str) -> None:
        await coord.async_set_active_control(enabled=enabled)
        events.append(label)

    pause_task = asyncio.create_task(_toggle(enabled=False, label="paused"))
    await asyncio.sleep(0)
    resume_task = asyncio.create_task(_toggle(enabled=True, label="resumed"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert pause_task.done() is False
    assert resume_task.done() is False

    allow_apply_finish.set()
    await asyncio.wait_for(
        asyncio.gather(exec_task, pause_task, resume_task), timeout=1.0
    )

    assert events == ["rollback", "paused", "resumed"]
    assert coord.runtime_state.active_control is True
    assert coord.runtime_state.execution.fsm_state is cc.ExecutionState.IDLE_OFF
    assert coord.runtime_state.execution.run_started_utc is None
    assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_clear_all_overrides_serialized_with_inflight_mhi_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`async_clear_all_overrides` waits for failing Phase 2 MHI rollback."""
    now_utc = (int(dt_util.utcnow().timestamp()) // 60) * 60
    coord = await _setup_live_coord(now_utc)
    prev_cmd = cc.MhiAcCommand(hvac_mode="off", swing_mode="lowest")
    coord.mhi_guard.restore_override(None, prev_cmd)
    coord.runtime_state = replace(
        coord.runtime_state,
        overrides=replace(
            coord.runtime_state.overrides,
            zone_overrides=(
                cc.ManualTempOverride(cc.ZoneKey.WK, 21.5, now_utc, now_utc + 3600),
            ),
            mhi_last_sent_cmd=prev_cmd,
        ),
    )

    apply_entered = asyncio.Event()
    allow_apply_finish = asyncio.Event()

    async def _suspended_apply(*_args: Any, **_kwargs: Any) -> frozenset[str]:
        apply_entered.set()
        await allow_apply_finish.wait()
        return frozenset({"mhi_ac"})

    monkeypatch.setattr(coord.actuator_adapter, "async_apply", _suspended_apply)

    exec_task = asyncio.create_task(
        coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
    )
    await asyncio.wait_for(apply_entered.wait(), timeout=1.0)

    clear_task = asyncio.create_task(coord.async_clear_all_overrides())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert clear_task.done() is False

    allow_apply_finish.set()
    await asyncio.wait_for(asyncio.gather(exec_task, clear_task), timeout=1.0)

    assert coord.mhi_guard.last_sent_cmd is None
    assert coord.mhi_guard.override_until_utc is None
    assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
    assert coord.runtime_state.overrides.zone_overrides == ()
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_multi_rate_interleaving_keeps_5m_tick_and_ui_edits_responsive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5m twin tick & UI edits run promptly while 1m I/O & 15m planning block."""
    now_utc = (int(dt_util.utcnow().timestamp()) // 300) * 300
    coord = await _setup_live_coord(now_utc, use_thread_executor=True)
    assert coord.watchdog_manager.last_check is not None

    exec_entered = asyncio.Event()
    exec_release = asyncio.Event()
    plan_entered = threading.Event()
    plan_release = threading.Event()

    async def _suspended_apply(*_args: Any, **_kwargs: Any) -> frozenset[str]:
        exec_entered.set()
        await exec_release.wait()
        return frozenset()

    orig_pipeline = planning_pipeline.run_planning_pipeline

    def _suspended_pipeline(*args: Any, **kwargs: Any) -> Any:
        plan_entered.set()
        assert plan_release.wait(timeout=5.0)
        return orig_pipeline(*args, **kwargs)

    watchdog_calls_during_plan = 0
    orig_check_1m = coord.watchdog_manager.check_1m

    def _counted_check_1m(*args: Any, **kwargs: Any) -> Any:
        nonlocal watchdog_calls_during_plan
        watchdog_calls_during_plan += 1
        return orig_check_1m(*args, **kwargs)

    monkeypatch.setattr(coord.actuator_adapter, "async_apply", _suspended_apply)
    monkeypatch.setattr(planning_pipeline, "run_planning_pipeline", _suspended_pipeline)

    exec_task = asyncio.create_task(
        coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
    )
    await asyncio.wait_for(exec_entered.wait(), timeout=1.0)

    monkeypatch.setattr(coord.watchdog_manager, "check_1m", _counted_check_1m)
    plan_task = asyncio.create_task(
        coord.async_run_plan_tick(now_utc=now_utc, refresh_forecasts=False)
    )
    started = await asyncio.get_running_loop().run_in_executor(
        None, plan_entered.wait, 2.0
    )
    assert started is True
    assert watchdog_calls_during_plan == 0

    assert coord._execution_lock.locked() is True
    assert coord._planner_lock.locked() is True

    t0 = time.monotonic()
    await asyncio.wait_for(
        coord._async_on_5m_tick(datetime.fromtimestamp(now_utc + 300, tz=UTC)),
        timeout=1.0,
    )
    await asyncio.wait_for(coord.async_set_comfort_value(42.0), timeout=1.0)
    assert (time.monotonic() - t0) < 1.0
    assert coord.ringbuffer.row_count >= 1
    assert coord.runtime_state.mode.comfort_value_ct_per_c2h == pytest.approx(42.0)

    exec_release.set()
    plan_release.set()
    await asyncio.wait_for(asyncio.gather(exec_task, plan_task), timeout=2.0)
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_persist_runtime_state_retries_when_mutated_during_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent runtime_state mutation during save must not be clobbered."""
    _hass, _entry, coord = make_coordinator(entry_id="rt_race_entry")
    first_save_entered = asyncio.Event()
    allow_first_save = asyncio.Event()
    saved_values: list[float] = []

    async def _gated_save(state: cc.RuntimePersistenceState) -> None:
        saved_values.append(state.mode.comfort_value_ct_per_c2h)
        if len(saved_values) == 1:
            first_save_entered.set()
            await allow_first_save.wait()

    monkeypatch.setattr(coord.runtime_store, "async_save", _gated_save)
    coord.runtime_state = replace(
        coord.runtime_state,
        mode=replace(coord.runtime_state.mode, comfort_value_ct_per_c2h=30.0),
    )
    save_task = asyncio.create_task(coord.async_persist_runtime_state())
    await asyncio.wait_for(first_save_entered.wait(), timeout=2.0)

    coord.runtime_state = replace(
        coord.runtime_state,
        mode=replace(coord.runtime_state.mode, comfort_value_ct_per_c2h=55.0),
    )
    allow_first_save.set()
    await asyncio.wait_for(save_task, timeout=2.0)

    assert saved_values == [30.0, 55.0]
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_coordinator_auto_calibrate_and_shutdown_acquire_execution_lock() -> None:
    """`async_set_auto_calibrate` updates & shutdown drains `_execution_lock`."""
    _hass, _entry, coord = make_coordinator(entry_id="exec_drain_entry")
    await asyncio.wait_for(
        coord.async_set_auto_calibrate(enabled=False, persist=True), timeout=2.0
    )
    assert coord.auto_calibrate_enabled is False

    async with coord._execution_lock:
        t_shut = asyncio.create_task(coord.async_shutdown())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        shut_bypassed_lock = t_shut.done()
    await asyncio.wait_for(t_shut, timeout=2.0)
    assert shut_bypassed_lock is False
    assert coord._is_shut_down is True
