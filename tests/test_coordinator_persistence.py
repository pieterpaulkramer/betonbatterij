"""Unit tests for coordinator runners, pause/cutover lifecycle & `.storage`."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
from homeassistant.core import Event, State
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from custom_components.betonbatterij import const, house_config
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.control import mhi_ac_guard
from custom_components.betonbatterij.domain.forecast import prices
from custom_components.betonbatterij.domain.planner import planning_pipeline
from custom_components.betonbatterij.runtime import coordinator, persistence, snapshot
from tests.conftest import (
    FakeHass,
    async_make_coordinator,
    cancel_debounce,
    make_control_intent,
    make_coordinator,
    make_populated_snapshot,
    seed_house_states,
)


@pytest.mark.anyio
async def test_runtime_state_store_roundtrip_nan_sanitization_and_corrupt_failsafe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strict-JSON 5-part roundtrip, NaN sanitization, & corrupt fail-safe."""
    hass = FakeHass()

    # Empty store fails safe to active_control=False
    store_wrap, loaded_empty = await persistence.RuntimeStateStore.async_open(hass)
    assert loaded_empty.active_control is False

    rich = cc.RuntimePersistenceState(
        active_control=True,
        mode=cc.ModeState(
            system_mode=cc.SystemMode.SLIM,
            comfort_value_ct_per_c2h=35.0,
            guests_active=True,
            guests_until_utc=1_770_600_000,
            vacation_return_utc=1_770_700_000,
            t_out_72h_ring=((1_770_000_000, 8.5),),
        ),
        overrides=cc.OverrideState(
            zone_overrides=(
                cc.ManualTempOverride(
                    cc.ZoneKey.WK, 21.0, 1_770_000_000, 1_770_050_000
                ),
            ),
            mhi_override_until_utc=1_770_040_000,
            hybrid_last_fan_mode="medium",
        ),
        dhw=cc.DhwRuntimeState(
            saved_dhw_target_c=52.0,
            last_dhw_completed_utc=1_769_950_000,
            last_legionella_60c_utc=1_769_800_000,
        ),
        execution=cc.ExecutionPersistenceState(
            wp_currently_running=True,
            run_started_utc=1_769_999_000,
            harvest_stopped_utc=1_769_998_000,
            last_z1_target_c=30,
            eeprom_write_timestamps_24h=(1_769_999_000,),
        ),
        forecast_cache=cc.ForecastCacheSnapshot(
            epex_prices_eur_kwh={1_770_000_000: 0.17},
            epex_fetched_utc=1_770_000_000,
            weather_anchors=(
                cc.WeatherAnchor(
                    1_770_000_000, 6.0, 3.0, 80.0, "forecast", 0.5, "cloudy"
                ),
            ),
            solar_wh_by_ts={1_770_000_000: 250.0},
            solar_period_s=1800,
            schedules_by_entity={
                "schedule.woonkamer": cc.WeeklySchedule(
                    days={0: (cc.TimeBlock(420, 1320),)}
                )
            },
        ),
        kpi=cc.KpiState(
            today=cc.KpiDayRecord(
                day_local="2026-02-02",
                epex_weighted_num=10.0,
                epex_weighted_den=1.0,
                starts_today=2,
                comfort_hits_by_zone={cc.ZoneKey.WK: 10},
                comfort_total_by_zone={cc.ZoneKey.WK: 10},
            ),
            last_ops_counter=102,
        ),
    )
    await store_wrap.async_persist(rich)
    _, reloaded_rich = await persistence.RuntimeStateStore.async_open(hass)
    assert reloaded_rich == rich

    # NaN inside runtime state is sanitized via to_jsonable to strict JSON
    saved_payloads: list[dict[str, Any]] = []
    orig_save = store_wrap.store.async_save

    async def _capture_save(payload: dict[str, Any]) -> None:
        json.dumps(payload, allow_nan=False)
        saved_payloads.append(payload)
        await orig_save(payload)

    monkeypatch.setattr(store_wrap.store, "async_save", _capture_save)
    nan_state = replace(
        rich, mode=replace(rich.mode, comfort_value_ct_per_c2h=float("nan"))
    )
    await store_wrap.async_persist(nan_state)
    assert len(saved_payloads) == 1
    _, reloaded_nan = await persistence.RuntimeStateStore.async_open(hass)
    assert reloaded_nan.mode.comfort_value_ct_per_c2h == pytest.approx(25.0)

    # Staged dirty state -> is_dirty -> async_persist
    staged_state = replace(
        reloaded_nan, mode=replace(reloaded_nan.mode, comfort_value_ct_per_c2h=41.0)
    )
    assert store_wrap.stage_if_dirty(staged_state) is True
    assert store_wrap.is_dirty is True
    await store_wrap.async_persist(staged_state)
    assert store_wrap.is_dirty is False

    # Corrupt non-mapping payload & storage read error fail safe to active_control=False
    async def _return_corrupt(_self: Store[dict[str, Any]]) -> Any:
        return ["corrupt"]

    monkeypatch.setattr(Store, "async_load", _return_corrupt)
    corrupt_wrap, corrupt_loaded = await persistence.RuntimeStateStore.async_open(hass)
    assert corrupt_loaded.active_control is False
    assert corrupt_wrap._last_persisted_fp == persistence.persisted_runtime_fingerprint(
        corrupt_loaded
    )

    async def _raise_io_error(_self: Store[dict[str, Any]]) -> Any:
        raise OSError("corrupt json on disk")

    monkeypatch.setattr(Store, "async_load", _raise_io_error)
    errored_wrap, errored_loaded = await persistence.RuntimeStateStore.async_open(hass)
    assert errored_loaded.active_control is False
    assert errored_wrap._last_persisted_fp == persistence.persisted_runtime_fingerprint(
        errored_loaded
    )


@pytest.mark.anyio
async def test_runtime_store_and_coordinator_keep_dirty_flags_when_save_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save-after-await: RuntimeStateStore and coordinator keep dirty state on error."""
    _hass, _entry, coord = make_coordinator(entry_id="save_err_entry")

    async def _boom(_payload: dict[str, Any]) -> None:
        raise OSError("disk error")

    orig_store_save = coord.runtime_store.store.async_save
    monkeypatch.setattr(coord.runtime_store.store, "async_save", _boom)

    fp_before = coord.runtime_store._last_persisted_fp
    coord.runtime_state = replace(
        coord.runtime_state,
        mode=replace(coord.runtime_state.mode, comfort_value_ct_per_c2h=45.0),
    )
    with pytest.raises(OSError, match="disk error"):
        await coord.async_persist_runtime_state()
    assert coord.runtime_store.is_dirty is True
    assert coord.runtime_store._last_persisted_fp == fp_before

    monkeypatch.setattr(coord.runtime_store.store, "async_save", orig_store_save)
    await coord.async_persist_runtime_state()
    assert coord.runtime_store.is_dirty is False
    assert coord.runtime_store._last_persisted_fp != fp_before
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_runtime_store_stage_if_dirty_and_shutdown_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`stage_if_dirty` checks fingerprint; clean shutdown skips I/O & tracks errors."""
    hass = FakeHass()
    store_wrap, loaded = await persistence.RuntimeStateStore.async_open(hass)

    saves: list[dict[str, Any]] = []
    orig_store_save = store_wrap.store.async_save

    async def _spy_save(payload: dict[str, Any]) -> None:
        saves.append(payload)
        await orig_store_save(payload)

    monkeypatch.setattr(store_wrap.store, "async_save", _spy_save)

    assert store_wrap.stage_if_dirty(loaded) is False
    assert store_wrap.is_dirty is False

    # Persisting the exact clean latest object is a no-op.
    await store_wrap.async_persist(loaded)
    assert saves == []

    # Clean shutdown with equal value performs zero writes.
    await store_wrap.async_shutdown_flush(replace(loaded))
    assert saves == []

    # Clean shutdown with a changed value (is_dirty=False) still persists once.
    changed = replace(loaded, mode=replace(loaded.mode, comfort_value_ct_per_c2h=40.0))
    await store_wrap.async_shutdown_flush(changed)
    assert len(saves) == 1
    assert saves[0]["mode"]["comfort_value_ct_per_c2h"] == pytest.approx(40.0)
    assert store_wrap.is_dirty is False

    # Persisting the same state right after shutdown flush skips duplicate write.
    await store_wrap.async_persist(changed)
    assert len(saves) == 1

    # Changed fingerprint stages dirty and asks caller to schedule a timer.
    updated = replace(
        changed, mode=replace(changed.mode, comfort_value_ct_per_c2h=42.0)
    )
    assert store_wrap.stage_if_dirty(updated) is True
    assert store_wrap.is_dirty is True

    await store_wrap.async_shutdown_flush(updated)
    assert len(saves) == 2
    assert saves[1]["mode"]["comfort_value_ct_per_c2h"] == pytest.approx(42.0)
    assert store_wrap.is_dirty is False

    # Clean shutdown flush I/O error marks store dirty with latest=err_state.
    err_state = replace(
        updated, mode=replace(updated.mode, comfort_value_ct_per_c2h=44.0)
    )

    async def _boom(_payload: dict[str, Any]) -> None:
        raise OSError("shutdown disk error")

    monkeypatch.setattr(store_wrap.store, "async_save", _boom)
    with pytest.raises(OSError, match="shutdown disk error"):
        await store_wrap.async_shutdown_flush(err_state)
    assert store_wrap.is_dirty is True
    assert store_wrap.latest_state is err_state

    monkeypatch.setattr(store_wrap.store, "async_save", _spy_save)
    await store_wrap.async_shutdown_flush(err_state)
    assert len(saves) == 3
    assert saves[2]["mode"]["comfort_value_ct_per_c2h"] == pytest.approx(44.0)
    assert store_wrap.is_dirty is False


@pytest.mark.anyio
async def test_coordinator_setup_and_stale_plan_version_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real setup & `_planning_input_version` guard discarding stale plans."""
    now_utc = 1_770_026_400
    _hass, _entry, coord = await async_make_coordinator(
        entry_id="setup_entry",
        now_utc=now_utc,
        seed_house=True,
        use_thread_executor=True,
    )

    await coord.async_config_entry_first_refresh()
    assert coord._runtime_started is True
    assert isinstance(coord.data, snapshot.CoordinatorSnapshot)
    assert coord.data.active_control is False
    assert len(coord._unsubs) == 5
    assert coord._named_unsubs.get("presence") is not None
    assert coord._named_unsubs.get("stop") is not None

    intent1 = await coord.async_run_plan_tick(now_utc=now_utc)
    assert intent1 is not None
    assert coord._planner.last_day_plan is not None
    assert coord.data.day_plan == coord._planner.last_day_plan
    prev_plan = coord._planner.last_day_plan

    # Concurrent UI edit during executor planning discards stale plan
    plan_entered = threading.Event()
    allow_plan_finish = threading.Event()
    real_pipeline = planning_pipeline.run_planning_pipeline

    def _gated_pipeline(*args: Any, **kwargs: Any) -> Any:
        plan_entered.set()
        assert allow_plan_finish.wait(timeout=5.0)
        return real_pipeline(*args, **kwargs)

    monkeypatch.setattr(planning_pipeline, "run_planning_pipeline", _gated_pipeline)
    plan_task = asyncio.create_task(coord.async_run_plan_tick(now_utc=now_utc + 900))
    try:
        started = await asyncio.get_running_loop().run_in_executor(
            None, plan_entered.wait, 5.0
        )
        assert started is True

        await coord.async_set_comfort_value(65.0)
        allow_plan_finish.set()
        stale_result = await asyncio.wait_for(plan_task, timeout=5.0)
    finally:
        allow_plan_finish.set()
        if not plan_task.done():
            plan_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await plan_task

    assert stale_result is None
    assert coord._planner.last_day_plan is prev_plan
    assert coord._named_unsubs.get("plan_debounce") is not None
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_coordinator_boot_race_defers_planning_and_ticks_until_ha_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify boot-time setup defers initial plan & 1m/15m ticks until HA started."""
    hass = FakeHass()
    hass.is_running = False
    _hass, _entry, coord = await async_make_coordinator(
        hass, entry_id="boot_race_entry"
    )

    plan_calls: list[int | None] = []
    exec_calls: list[int | None] = []

    async def _spy_plan_tick(*, now_utc: int | None, **_kw: Any) -> None:
        plan_calls.append(now_utc)

    async def _spy_exec_tick(*, now_utc: int | None = None, **_kw: Any) -> None:
        exec_calls.append(now_utc)

    monkeypatch.setattr(coord, "async_run_plan_tick", _spy_plan_tick)
    monkeypatch.setattr(coord, "async_run_execution_tick", _spy_exec_tick)

    await coord.async_config_entry_first_refresh()

    assert coord._named_unsubs.get("plan_debounce") is None
    assert coord._named_unsubs.get("start") is not None
    started_listeners = [
        cb for ev, cb in hass.bus.listeners if ev == EVENT_HOMEASSISTANT_STARTED
    ]
    assert len(started_listeners) == 1

    # Scheduled 1m and 15m ticks during boot are safely skipped.
    boot_dt = datetime(2026, 12, 2, 22, 15, 0, tzinfo=UTC)
    await coord._async_on_1m_tick(boot_dt)
    await coord._async_on_15m_tick(boot_dt)
    assert exec_calls == []
    assert plan_calls == []

    # Once HA fires EVENT_HOMEASSISTANT_STARTED, initial plan timer is scheduled.
    hass.is_running = True
    started_listeners[0](Event(EVENT_HOMEASSISTANT_STARTED))
    assert coord._named_unsubs.get("start") is None
    assert coord._named_unsubs.get("plan_debounce") is not None

    await coord._async_on_1m_tick(boot_dt)
    await coord._async_on_15m_tick(boot_dt)
    assert exec_calls == [int(boot_dt.timestamp())]
    assert plan_calls == [int(boot_dt.timestamp())]
    await coord.async_shutdown()

    # Shutdown before EVENT_HOMEASSISTANT_STARTED cleanly unsubscribes start timer.
    hass2 = FakeHass()
    hass2.is_running = False
    _h2, _e2, coord2 = await async_make_coordinator(
        hass2, entry_id="boot_shutdown_entry"
    )
    await coord2.async_config_entry_first_refresh()
    assert coord2._named_unsubs.get("start") is not None
    unsubs_before = hass2.bus.unsub_calls
    await coord2.async_shutdown()
    assert coord2._named_unsubs.get("start") is None
    assert hass2.bus.unsub_calls == unsubs_before + 2  # started + stop

    # Live reload (hass.is_running=True) schedules initial plan immediately.
    hass3 = FakeHass()
    hass3.is_running = True
    _h3, _e3, coord3 = await async_make_coordinator(
        hass3, entry_id="reload_running_entry"
    )
    await coord3.async_config_entry_first_refresh()
    assert coord3._named_unsubs.get("start") is None
    assert coord3._named_unsubs.get("plan_debounce") is not None
    await coord3.async_shutdown()


@pytest.mark.anyio
async def test_paused_1m_tick_updates_streaks_and_kpi_without_executor_mutation() -> (
    None
):
    """Paused 1m tick makes 0 calls, skips executor/MHI, updates streaks/KPI/HB."""
    now_utc = 1_770_026_400
    e = house_config.HOUSE_ENTITIES
    hass = FakeHass()
    seed_house_states(hass, now_utc)
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    hass.states.set(e.dhw_top_temp, "60.5", last_reported=ts_dt)
    hass.states.set(e.wp_dhw_temp_ntc, "59.8", last_reported=ts_dt)
    hass.states.set(e.wp_power_consumption, "1000.0", last_reported=ts_dt)
    hass.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)
    hass.states.set(e.epex_price_eur_kwh, "0.15", last_reported=ts_dt)
    hass, _entry, coord = await async_make_coordinator(
        hass, entry_id="paused_1m_entry", now_utc=now_utc
    )

    await coord.async_config_entry_first_refresh()
    cancel_debounce(coord)
    assert coord.runtime_state.active_control is False

    coord._planner.last_control_intent = make_populated_snapshot(
        coord, now_utc
    ).control_intent
    coord._executor._pending_clear_ac_override = True
    executor_before = coord._executor.hp_executor.export_persistence(
        utc_now=now_utc, mono_now=1000.0
    )
    exec_before = coord.runtime_state.execution
    ov_before = coord.runtime_state.overrides

    # 15 paused 1m ticks at 60.5 °C: hot-hold stamps at 300 s, 60 °C stamps at 900 s.
    for i in range(1, 16):
        ts_i = now_utc + i * 60
        dt_i = datetime.fromtimestamp(ts_i, tz=UTC)
        hass.states.set(e.dhw_top_temp, "60.5", last_reported=dt_i)
        hass.states.set(e.wp_dhw_temp_ntc, "59.8", last_reported=dt_i)
        step = await coord.async_run_execution_tick(
            now_utc=ts_i, mono_now=1000.0 + i * 60.0
        )
        assert step is None
        assert coord._executor.last_step_plan is None
        assert coord._executor.last_heartbeat_utc == ts_i

    assert hass.services.calls == []
    assert coord._executor.hp_executor.primary_activity is cc.PrimaryActivity.IDLE
    assert coord._executor.hp_executor.secondary_activity is cc.SecondaryActivity.IDLE
    assert (
        coord._executor.hp_executor.export_persistence(utc_now=now_utc, mono_now=1000.0)
        == executor_before
    )
    assert coord.runtime_state.execution == exec_before
    assert coord.runtime_state.overrides == ov_before
    assert coord._executor.mhi_guard.last_sent_cmd is None
    assert coord._executor.mhi_guard.override_until_utc is None
    assert coord._executor._pending_clear_ac_override is True
    assert coord.data is not None
    assert coord.data.active_control is False
    assert coord.data.status_summary_nl.startswith("[Sturing uit] ")

    assert coord.runtime_state.dhw.dhw_hot_streak_s >= 300
    assert coord.runtime_state.dhw.last_dhw_completed_utc == now_utc + 300
    assert coord.runtime_state.dhw.legionella_above_60c_s >= 900
    assert coord.runtime_state.dhw.last_legionella_60c_utc == now_utc + 900
    assert coord.runtime_state.kpi.today.epex_weighted_den > 0.0
    assert coord._executor.last_kpi_snapshot is not None
    assert coord._executor.last_kpi_snapshot.epex_weighted_ct_kwh == pytest.approx(15.0)

    # Tank -> Room completion edge while paused stamps last_dhw_completed_utc.
    t_tank = now_utc + 16 * 60
    hass.states.set(
        e.wp_threeway_valve,
        "Tank",
        last_reported=datetime.fromtimestamp(t_tank, tz=UTC),
    )
    hass.states.set(
        e.dhw_top_temp, "52.0", last_reported=datetime.fromtimestamp(t_tank, tz=UTC)
    )
    assert (
        await coord.async_run_execution_tick(
            now_utc=t_tank, mono_now=1000.0 + 16 * 60.0
        )
        is None
    )
    assert coord.runtime_state.dhw.dhw_hot_streak_s == 0
    assert coord.data.dhw_active is True

    t_done = now_utc + 17 * 60
    hass.states.set(
        e.wp_threeway_valve,
        "Room",
        last_reported=datetime.fromtimestamp(t_done, tz=UTC),
    )
    hass.states.set(
        e.dhw_top_temp, "52.5", last_reported=datetime.fromtimestamp(t_done, tz=UTC)
    )
    assert (
        await coord.async_run_execution_tick(
            now_utc=t_done, mono_now=1000.0 + 17 * 60.0
        )
        is None
    )
    assert coord.runtime_state.dhw.last_dhw_completed_utc == t_done
    assert coord.data.dhw_active is False
    assert hass.services.calls == []
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_paused_15m_tick_derives_live_wp_run_and_guards_dhw_backup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Paused 15m tick derives live wp_run & guards compensation/DHW backup."""
    now_utc = 1_770_026_400
    e = house_config.HOUSE_ENTITIES
    hass, _entry, coord = await async_make_coordinator(
        entry_id="paused_15m_entry", now_utc=now_utc, seed_house=True
    )
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    await coord.async_config_entry_first_refresh()
    cancel_debounce(coord)

    coord.runtime_state = replace(
        coord.runtime_state,
        active_control=False,
        mode=replace(coord.runtime_state.mode, guests_active=True),
        dhw=replace(coord.runtime_state.dhw, saved_dhw_target_c=None),
        execution=replace(
            coord.runtime_state.execution,
            wp_currently_running=False,
            run_stopped_utc=now_utc - 60,
        ),
    )

    captured: list[planning_pipeline.PlanningPipelineInput] = []
    real_pipeline = planning_pipeline.run_planning_pipeline

    def _spy_pipeline(
        pipe_in: planning_pipeline.PlanningPipelineInput, *args: Any, **kwargs: Any
    ) -> planning_pipeline.PlanningPipelineOutput:
        captured.append(pipe_in)
        return real_pipeline(pipe_in, *args, **kwargs)

    monkeypatch.setattr(planning_pipeline, "run_planning_pipeline", _spy_pipeline)

    # Case 1: Compensation curve (z1_target=0, outlet=29.2 °C, 24 Hz, Room) -> CV active
    hass.states.set(e.wp_heating_mode, "compensation", last_reported=ts_dt)
    hass.states.set(e.wp_z1_climate, "heat", {"temperature": 0.0}, last_reported=ts_dt)
    hass.states.set(e.wp_outlet_temp, "29.2", last_reported=ts_dt)
    hass.states.set(e.wp_compressor_freq, "24.0", last_reported=ts_dt)
    hass.states.set(e.wp_threeway_valve, "Room", last_reported=ts_dt)

    intent1 = await coord.async_run_plan_tick(now_utc=now_utc)
    assert intent1 is not None
    assert captured[0].wp_cv_running_now is True
    assert captured[0].active_cv_t_sup_c == 29
    assert captured[0].remaining_min_run_slots == 0
    assert captured[0].remaining_min_off_slots == 0
    assert coord.runtime_state.dhw.saved_dhw_target_c is None

    # Case 2: Tank active at 45 Hz -> NOT a CV run
    hass.states.set(e.wp_threeway_valve, "Tank", last_reported=ts_dt)
    hass.states.set(e.wp_compressor_freq, "45.0", last_reported=ts_dt)
    await coord.async_run_plan_tick(now_utc=now_utc + 900)
    assert captured[1].wp_cv_running_now is False
    assert captured[1].active_cv_t_sup_c is None
    assert coord.runtime_state.dhw.saved_dhw_target_c is None

    # Case 3: Direct mode with z1_target=30 -> uses 30 °C directly
    hass.states.set(e.wp_heating_mode, "direct", last_reported=ts_dt)
    hass.states.set(e.wp_z1_climate, "heat", {"temperature": 30.0}, last_reported=ts_dt)
    hass.states.set(e.wp_threeway_valve, "Room", last_reported=ts_dt)
    hass.states.set(e.wp_compressor_freq, "22.0", last_reported=ts_dt)
    await coord.async_run_plan_tick(now_utc=now_utc + 1800)
    assert captured[2].wp_cv_running_now is True
    assert captured[2].active_cv_t_sup_c == 30
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_pause_and_cutover_transitions_sanitize_executor_mhi_and_honor_min_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pause sanitizes executor/MHI state; cutover & boot reconcile cleanly."""
    now_utc = (int(dt_util.utcnow().timestamp()) // 60) * 60
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    e = house_config.HOUSE_ENTITIES
    hass, _entry, coord = await async_make_coordinator(
        entry_id="pause_cutover_entry", now_utc=now_utc, seed_house=True
    )
    await coord.async_config_entry_first_refresh()
    await coord.async_set_active_control(enabled=True)
    cancel_debounce(coord)

    # 1. Seed active CV heating (old run_started_utc > min_run_s), durable history,
    #    MHI last_sent_cmd, other override fields, last_step_plan, and drain timer.
    stopped_ts = now_utc - 7200
    defrost_ts = now_utc - 5000
    z1_write_ts = now_utc - 4000
    exercise_ts = now_utc - 86_400
    eeprom_hist = (now_utc - 4000, now_utc - 3900)
    wk_ov = cc.ManualTempOverride(cc.ZoneKey.WK, 21.5, now_utc, now_utc + 7200)
    sent_ac = cc.MhiAcCommand(
        hvac_mode="heat", target_temp_c=21.0, fan_mode="medium", swing_mode="lowest"
    )
    coord._executor.mhi_guard = mhi_ac_guard.MhiAcGuard(last_sent_cmd=sent_ac)
    coord.runtime_state = replace(
        coord.runtime_state,
        execution=cc.ExecutionPersistenceState(
            wp_currently_running=True,
            run_started_utc=now_utc - 4200,
            run_stopped_utc=stopped_ts,
            harvest_started_utc=now_utc - 300,
            harvest_stopped_utc=now_utc - 120,
            defrost_ended_utc=defrost_ts,
            last_z1_write_utc=z1_write_ts,
            last_z1_target_c=29,
            last_summer_exercise_utc=exercise_ts,
            eeprom_write_timestamps_24h=eeprom_hist,
        ),
        overrides=replace(
            coord.runtime_state.overrides,
            zone_overrides=(wk_ov,),
            mhi_override_until_utc=None,
            mhi_last_sent_cmd=sent_ac,
            hybrid_last_fan_mode="medium",
        ),
    )
    coord._executor.last_step_plan = make_populated_snapshot(coord, now_utc).step_plan
    coord._executor._pending_clear_ac_override = True
    drain_cancelled = False

    def _cancel_drain() -> None:
        nonlocal drain_cancelled
        drain_cancelled = True

    coord._named_unsubs["drain_followup"] = _cancel_drain
    ver_before = coord._planner.input_version

    # 2. Pause (True -> False): cancels drain timer, bumps plan version, clears
    #    transient executor/MHI fields, preserves durable history & user overrides.
    await coord.async_set_active_control(enabled=False)
    assert drain_cancelled is True
    assert coord._named_unsubs.get("drain_followup") is None
    assert coord._planner.input_version == ver_before + 1
    assert coord._named_unsubs.get("plan_debounce") is not None
    cancel_debounce(coord)
    assert coord._executor.last_step_plan is None
    assert coord._executor._pending_clear_ac_override is False
    ex_paused = coord.runtime_state.execution
    assert ex_paused.wp_currently_running is False
    assert ex_paused.run_started_utc is None
    assert ex_paused.harvest_started_utc is None
    assert ex_paused.harvest_stopped_utc is None
    assert ex_paused.run_stopped_utc == stopped_ts
    assert ex_paused.defrost_ended_utc == defrost_ts
    assert ex_paused.last_z1_write_utc == z1_write_ts
    assert ex_paused.last_z1_target_c == 29
    assert ex_paused.last_summer_exercise_utc == exercise_ts
    assert ex_paused.eeprom_write_timestamps_24h == eeprom_hist
    assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
    assert coord.runtime_state.overrides.zone_overrides == (wk_ov,)
    assert coord.runtime_state.overrides.hybrid_last_fan_mode == "medium"
    assert coord.data is not None
    assert coord.data.status_summary_nl.startswith("[Sturing uit] ")

    # 3. Cutover (False -> True) with idle WP & AC toggled while paused:
    #    no spurious 20m cooldown and no false MHI IR override!
    hass.states.set(
        e.ac_kantoor_climate,
        "off",
        {
            "temperature": 21.0,
            "fan_mode": "quiet",
            "fan_modes": ["quiet", "low", "medium"],
            "swing_mode": "lowest",
            "swing_modes": ["lowest"],
        },
        last_reported=ts_dt,
    )
    coord._executor._pending_clear_ac_override = True
    await coord.async_set_active_control(enabled=True)
    cancel_debounce(coord)
    assert coord._executor._pending_clear_ac_override is False
    assert coord._executor.hp_executor.primary_activity is cc.PrimaryActivity.IDLE
    assert coord._executor.hp_executor.secondary_activity is cc.SecondaryActivity.IDLE
    assert coord._executor.mhi_guard.last_sent_cmd is None
    assert coord._executor.mhi_guard.override_until_utc is None

    coord._planner.last_control_intent = make_populated_snapshot(
        coord, now_utc
    ).control_intent
    step_live = await coord.async_run_execution_tick()
    assert step_live is not None
    assert step_live.primary_activity is cc.PrimaryActivity.WAITING_VALVES
    assert step_live.secondary_activity is cc.SecondaryActivity.PREOPENING
    assert cc.ReasonCode.MIN_OFF_COOLDOWN not in step_live.reasons
    assert cc.ReasonCode.OFFICE_OVERRIDE not in step_live.reasons
    assert coord._executor.mhi_guard.override_until_utc is None

    # 4. Cutover with live WP heating reconciles CV_HEATING + fresh run_started_utc
    #    immediately so planning sees remaining_min_run_slots==4 and 1m honors min_run.
    await coord.async_set_active_control(enabled=False)
    cancel_debounce(coord)
    hass.states.set(e.wp_heatpump_state_switch, "on", last_reported=ts_dt)
    hass.states.set(e.wp_z1_climate, "heat", {"temperature": 29.0}, last_reported=ts_dt)
    hass.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)
    hass.states.set(e.pump_secondary_switch, "on", last_reported=ts_dt)
    hass.states.set(e.valve_bg, "on", last_reported=ts_dt)

    captured: list[planning_pipeline.PlanningPipelineInput] = []
    real_pipeline = planning_pipeline.run_planning_pipeline

    def _spy_pipeline(
        pipe_in: planning_pipeline.PlanningPipelineInput, *args: Any, **kwargs: Any
    ) -> planning_pipeline.PlanningPipelineOutput:
        captured.append(pipe_in)
        return real_pipeline(pipe_in, *args, **kwargs)

    monkeypatch.setattr(planning_pipeline, "run_planning_pipeline", _spy_pipeline)
    await coord.async_set_active_control(enabled=True)
    cancel_debounce(coord)
    t_resume_mono = time.monotonic()
    t_resume_utc = int(dt_util.utcnow().timestamp())
    assert coord._executor.hp_executor.primary_activity is cc.PrimaryActivity.CV_HEATING
    assert (
        coord._executor.hp_executor.secondary_activity is cc.SecondaryActivity.CV_FLOW
    )
    assert coord.runtime_state.execution.wp_currently_running is True
    assert coord.runtime_state.execution.run_started_utc is not None
    assert coord.runtime_state.execution.run_started_utc >= t_resume_utc - 5

    await coord.async_run_plan_tick(
        now_utc=coord.runtime_state.execution.run_started_utc + 1,
    )
    assert captured[0].wp_cv_running_now is True
    assert captured[0].remaining_min_run_slots == 4

    coord._planner.last_control_intent = make_control_intent(t_resume_utc)
    hass.services.calls.clear()
    step_next = await coord.async_run_execution_tick(
        now_utc=t_resume_utc + 60, mono_now=t_resume_mono + 60.0
    )
    assert step_next is not None
    assert step_next.primary_activity is cc.PrimaryActivity.CV_HEATING
    assert step_next.secondary_activity is cc.SecondaryActivity.CV_FLOW
    assert step_next.wp_heatpump_cmd is None
    await coord.async_shutdown()

    # 5. Boot setup with active_control=True and live heating WP reconciles CV_HEATING.
    hass2 = FakeHass()
    seed_house_states(hass2, now_utc)
    hass2.states.set(e.wp_heatpump_state_switch, "on", last_reported=ts_dt)
    hass2.states.set(
        e.wp_z1_climate, "heat", {"temperature": 29.0}, last_reported=ts_dt
    )
    hass2.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)
    hass2.states.set(e.pump_secondary_switch, "on", last_reported=ts_dt)
    hass2.states.set(e.valve_bg, "on", last_reported=ts_dt)
    store2, _ = await persistence.RuntimeStateStore.async_open(hass2)
    await store2.async_persist(
        cc.RuntimePersistenceState(
            active_control=True,
            execution=cc.ExecutionPersistenceState(
                wp_currently_running=False,
                run_started_utc=None,
            ),
        )
    )
    hass2, _e2, coord2 = await async_make_coordinator(
        hass2, entry_id="boot_export_entry", now_utc=now_utc
    )
    await coord2.async_config_entry_first_refresh()
    assert (
        coord2._executor.hp_executor.primary_activity is cc.PrimaryActivity.CV_HEATING
    )
    assert (
        coord2._executor.hp_executor.secondary_activity is cc.SecondaryActivity.CV_FLOW
    )
    assert coord2.runtime_state.execution.wp_currently_running is True
    assert coord2.runtime_state.execution.run_started_utc is not None
    await coord2.async_shutdown()


@pytest.mark.anyio
async def test_stale_kantoor_sensor_stops_ac_and_clears_mhi_override() -> None:
    """Stale/frozen kantoor sensor stops AC even during an active MHI IR override."""
    now_utc = (int(dt_util.utcnow().timestamp()) // 60) * 60
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    e = house_config.HOUSE_ENTITIES
    hass = FakeHass()
    seed_house_states(hass, now_utc)
    hass.states.set(
        e.ac_kantoor_climate,
        "heat",
        {
            "temperature": 23.0,
            "fan_mode": "low",
            "fan_modes": ["quiet", "low", "medium"],
            "swing_mode": "lowest",
            "swing_modes": ["lowest"],
        },
        last_reported=ts_dt,
    )
    hass, _entry, coord = await async_make_coordinator(
        hass, entry_id="stale_ac_entry", now_utc=now_utc
    )
    await coord.async_config_entry_first_refresh()
    await coord.async_set_active_control(enabled=True)
    cancel_debounce(coord)

    coord._planner.last_control_intent = make_control_intent(
        now_utc,
        office_ac_intent=cc.OfficeAcIntent(
            cc.OfficeMode.AC_MAINTAIN,
            "heat",
            20.5,
            "quiet",
            send_command=True,
            reason=cc.ReasonCode.OFFICE_AC_MAINTAIN,
        ),
    )

    # Healthy tick respects active MHI IR override.
    override_until = now_utc + 7200
    coord._executor.mhi_guard = mhi_ac_guard.MhiAcGuard(
        override_until_utc=override_until
    )
    coord.runtime_state = replace(
        coord.runtime_state,
        overrides=replace(
            coord.runtime_state.overrides, mhi_override_until_utc=override_until
        ),
    )
    hass.services.calls.clear()
    await coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
    assert coord._executor.mhi_guard.is_override_active(now_utc) is True
    assert not any(
        dom == "climate" and data.get("entity_id") == e.ac_kantoor_climate
        for dom, _, data, _ in hass.services.calls
    )

    # 1. Unavailable kantoor sensor clears MHI IR override and turns AC off.
    kt_cfg = house_config.ROOM_SENSORS["kantoor"]
    hass.states.set(kt_cfg.temp_entity_id, "unavailable")
    hass.services.calls.clear()
    await coord.async_run_execution_tick(now_utc=now_utc + 60, mono_now=1060.0)
    assert any(
        dom == "climate"
        and srv in ("turn_off", "set_hvac_mode")
        and data.get("entity_id") == e.ac_kantoor_climate
        and (srv == "turn_off" or data.get("hvac_mode") == "off")
        for dom, srv, data, _ in hass.services.calls
    )
    assert coord._executor.mhi_guard.override_until_utc is None
    assert coord.runtime_state.overrides.mhi_override_until_utc is None

    # 2. Frozen timestamp on kantoor thermometer also stops active AC heating.
    hass.states.set(e.ac_kantoor_climate, "heat", {"temperature": 21.0})
    frozen_dt = datetime.fromtimestamp(now_utc - 15_000, tz=UTC)
    hass.states.set(kt_cfg.temp_entity_id, "19.5", last_reported=frozen_dt)
    if kt_cfg.humidity_entity_id:
        hass.states.set(kt_cfg.humidity_entity_id, "50.0", last_reported=frozen_dt)
    coord.watchdog_manager._temp_sig.pop(cc.ZoneKey.KANTOOR, None)
    coord.watchdog_manager._hum_sig.pop(cc.ZoneKey.KANTOOR, None)
    hass.services.calls.clear()
    await coord.async_run_execution_tick(now_utc=now_utc + 120, mono_now=1120.0)
    assert any(
        dom == "climate"
        and srv == "set_hvac_mode"
        and data.get("entity_id") == e.ac_kantoor_climate
        and data.get("hvac_mode") == "off"
        for dom, srv, data, _ in hass.services.calls
    )
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_live_1m_guests_dhw_target_save_preserve_and_restore() -> None:
    """Live 1m execution saves, preserves offline, and restores guest DHW target."""
    now_utc = 1_770_026_400
    e = house_config.HOUSE_ENTITIES
    hass, _entry, coord = await async_make_coordinator(
        entry_id="guests_dhw_entry", now_utc=now_utc, seed_house=True
    )
    await coord.async_config_entry_first_refresh()
    await coord.async_set_active_control(enabled=True)
    cancel_debounce(coord)
    coord._planner.last_control_intent = make_control_intent(now_utc)

    # Enable guests -> saves 52.0 °C and writes 56 °C
    hass.services.calls.clear()
    await coord.async_set_guests(enabled=True)
    cancel_debounce(coord)
    await coord.async_run_execution_tick(now_utc=now_utc + 60, mono_now=1060.0)
    assert coord.runtime_state.dhw.saved_dhw_target_c == pytest.approx(52.0)
    assert any(
        dom == "water_heater"
        and srv == "set_temperature"
        and data.get("temperature") == 56
        for dom, srv, data, _ in hass.services.calls
    )

    # Water heater goes offline -> saved_dhw_target_c preserved, 0 writes
    hass.services.calls.clear()
    hass.states.set(e.wp_water_heater, "unavailable")
    await coord.async_run_execution_tick(now_utc=now_utc + 120, mono_now=1120.0)
    assert coord.runtime_state.dhw.saved_dhw_target_c == pytest.approx(52.0)
    assert not any(dom == "water_heater" for dom, _, _, _ in hass.services.calls)

    # Water heater returns online (idle) at 56 °C, guests OFF -> restores 52 °C,
    # then clears backup without emitting spurious turn_off commands.
    hass.states.set(e.wp_water_heater, "off", {"temperature": 56.0})
    await coord.async_set_guests(enabled=False)
    cancel_debounce(coord)
    hass.services.calls.clear()
    await coord.async_run_execution_tick(now_utc=now_utc + 180, mono_now=1180.0)
    assert any(
        dom == "water_heater"
        and srv == "set_temperature"
        and data.get("temperature") == 52
        for dom, srv, data, _ in hass.services.calls
    )
    assert not any(
        (
            dom == "switch"
            and srv == "turn_off"
            and data.get("entity_id") == e.wp_heatpump_state_switch
        )
        or (
            dom == "select"
            and srv == "select_option"
            and data.get("entity_id") == e.wp_operating_mode
        )
        or (dom == "water_heater" and srv == "turn_off")
        for dom, srv, data, _ in hass.services.calls
    )
    hass.states.set(e.wp_water_heater, "off", {"temperature": 52.0})
    await coord.async_run_execution_tick(now_utc=now_utc + 240, mono_now=1240.0)
    assert coord.runtime_state.dhw.saved_dhw_target_c is None
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_steady_warm_dhw_boiler_does_not_amplify_runtime_disk_saves() -> None:
    """Steady warm DHW boiler dirties runtime store at threshold, then flushes once."""
    now_utc = 1_770_026_400
    e = house_config.HOUSE_ENTITIES
    hass = FakeHass()
    seed_house_states(hass, now_utc)
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    hass.states.set(e.dhw_top_temp, "52.0", last_reported=ts_dt)
    hass.states.set(e.wp_dhw_temp_ntc, "51.5", last_reported=ts_dt)
    hass, _entry, coord = await async_make_coordinator(
        hass, entry_id="warm_dhw_save_amp_entry", now_utc=now_utc
    )

    await coord.async_config_entry_first_refresh()
    cancel_debounce(coord)
    assert coord.runtime_state.active_control is False

    dirty_ticks: list[int] = []

    # 10 consecutive paused 1m ticks at steady warm boiler (52.0 °C):
    # threshold crosses on tick 5 (300 s); ticks 6..10 keep is_dirty False.
    for i in range(1, 11):
        ts_i = now_utc + i * 60
        dt_i = datetime.fromtimestamp(ts_i, tz=UTC)
        hass.states.set(e.dhw_top_temp, "52.0", last_reported=dt_i)
        hass.states.set(e.wp_dhw_temp_ntc, "51.5", last_reported=dt_i)
        step = await coord.async_run_execution_tick(
            now_utc=ts_i, mono_now=1000.0 + i * 60.0
        )
        assert step is None
        if coord.runtime_store.is_dirty:
            dirty_ticks.append(i)
            await coord._async_on_5m_tick(dt_i)

    assert coord.runtime_state.dhw.dhw_hot_streak_s == 600
    assert coord.runtime_state.dhw.last_dhw_completed_utc == now_utc + 300
    assert dirty_ticks == [5]
    assert coord.runtime_store.is_dirty is False
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_summer_cooling_mhi_ac_untouched_while_heating_stopped() -> None:
    """ZOMER leaves attic AC cool/dry/fan_only untouched, but turns off heating."""
    now_utc = (int(dt_util.utcnow().timestamp()) // 60) * 60
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    e = house_config.HOUSE_ENTITIES
    hass, _entry, coord = await async_make_coordinator(
        entry_id="summer_ac_entry", now_utc=now_utc, seed_house=True
    )
    await coord.async_config_entry_first_refresh()
    await coord.async_set_active_control(enabled=True)
    await coord.async_set_system_mode(cc.SystemMode.ZOMER)
    cancel_debounce(coord)

    pop_intent = make_populated_snapshot(coord, now_utc).control_intent
    assert pop_intent is not None
    coord._planner.last_control_intent = pop_intent

    for idx, cool_mode in enumerate(("cool", "dry", "fan_only"), start=1):
        hass.states.set(
            e.ac_kantoor_climate,
            cool_mode,
            {"temperature": 22.0, "fan_mode": "low"},
            last_reported=ts_dt,
        )
        hass.services.calls.clear()
        await coord.async_run_execution_tick(
            now_utc=now_utc + idx * 60, mono_now=1000.0 + idx * 60.0
        )
        assert not any(
            dom == "climate" and data.get("entity_id") == e.ac_kantoor_climate
            for dom, _, data, _ in hass.services.calls
        )

    hass.states.set(
        e.ac_kantoor_climate,
        "heat",
        {"temperature": 21.0, "fan_mode": "low"},
        last_reported=ts_dt,
    )
    hass.services.calls.clear()
    await coord.async_run_execution_tick(now_utc=now_utc + 300, mono_now=1300.0)
    assert any(
        dom == "climate"
        and srv == "set_hvac_mode"
        and data.get("entity_id") == e.ac_kantoor_climate
        and data.get("hvac_mode") == "off"
        for dom, srv, data, _ in hass.services.calls
    )
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_monotonic_dt_exec_wall_clock_immunity_and_boot_restore() -> None:
    """Monotonic `dt_exec_s` resists clock jumps & v2 fields restore on boot."""
    now_utc = 1_770_026_400
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    hass = FakeHass()
    seed_house_states(hass, now_utc)
    hass.states.set(
        house_config.ROOM_SENSORS["wk"].temp_entity_id,
        "18.0",
        {"unit_of_measurement": "°C"},
        last_reported=ts_dt,
    )
    hass, _entry, coord = await async_make_coordinator(
        hass, entry_id="mono_dt_entry", now_utc=now_utc
    )
    await coord.async_config_entry_first_refresh()
    cancel_debounce(coord)

    coord.runtime_state = replace(
        coord.runtime_state,
        mode=replace(
            coord.runtime_state.mode,
            system_mode=cc.SystemMode.ZOMER,
            manual_summer_lock=False,
        ),
    )
    coord._executor._wk_cold_streak_s = 0
    coord._executor._last_exec_mono = None

    await coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
    assert coord._executor._wk_cold_streak_s == 60

    await coord.async_run_execution_tick(now_utc=now_utc + 72 * 3600, mono_now=1060.0)
    assert coord._executor._wk_cold_streak_s == 120

    await coord.async_run_execution_tick(now_utc=now_utc - 24 * 3600, mono_now=1120.0)
    assert coord._executor._wk_cold_streak_s == 180
    await coord.async_shutdown()

    # Verify manual_summer_exit_utc & mhi_last_sent_cmd survive save/reload into boot.
    hass2 = FakeHass()
    seed_house_states(hass2, now_utc)
    store, _ = await persistence.RuntimeStateStore.async_open(hass2)
    sent_cmd = cc.MhiAcCommand(
        hvac_mode="heat", target_temp_c=21.5, fan_mode="low", swing_mode="lowest"
    )
    persisted = cc.RuntimePersistenceState(
        active_control=True,
        mode=cc.ModeState(
            system_mode=cc.SystemMode.SLIM, manual_summer_exit_utc=now_utc - 600
        ),
        overrides=cc.OverrideState(
            mhi_override_until_utc=None, mhi_last_sent_cmd=sent_cmd
        ),
    )
    await store.async_persist(persisted)
    _, reloaded = await persistence.RuntimeStateStore.async_open(hass2)
    assert reloaded.mode.manual_summer_exit_utc == now_utc - 600
    assert reloaded.overrides.mhi_last_sent_cmd == sent_cmd

    hass2, _e2, coord2 = await async_make_coordinator(
        hass2, entry_id="boot_restore_entry", now_utc=now_utc
    )
    await coord2.async_config_entry_first_refresh()
    assert coord2.runtime_state.mode.manual_summer_exit_utc == now_utc - 600
    assert coord2.runtime_state.overrides.mhi_last_sent_cmd == sent_cmd
    assert coord2._executor.mhi_guard.last_sent_cmd == sent_cmd
    await coord2.async_shutdown()


def test_read_live_epex_skips_flat_or_fallback_prices() -> None:
    """KPI EPEX reader uses settled EPEX slots and skips flat/fallback/forecast."""
    now_utc = 1_770_026_400
    e = house_config.HOUSE_ENTITIES
    hass, _entry, coord = make_coordinator(
        entry_id="synth_epex_entry", now_utc=now_utc, seed_house=True
    )
    hass.states.set(e.epex_price_eur_kwh, "unavailable")

    slot = cc.ForecastSlot(
        ts_utc=now_utc,
        p_kaal_eur_kwh=0.10,
        t_out_c=7.0,
        v_wind_ms=3.0,
        rh_out_pct=80.0,
        rh_source="default",
        p_pv_forecast_w=0.0,
        cloud_cover_frac=0.5,
    )
    coord._planner.last_horizon = cc.HorizonForecast(
        t0_utc=now_utc,
        slots=(slot,),
        quality=cc.ForecastQuality.FALLBACK,
        epex_resolution="quarter",
        covers_tomorrow=False,
        has_live_epex_prices=False,
    )
    assert coord._read_live_epex_eur_kwh(now_utc) is None

    hass.states.set(e.epex_price_eur_kwh, "0.24")
    assert coord._read_live_epex_eur_kwh(now_utc) == pytest.approx(0.24)

    # Settled EPEX slot overrides fallback sensor.
    coord._planner.last_horizon = replace(
        coord._planner.last_horizon,
        quality=cc.ForecastQuality.FULL,
        has_live_epex_prices=True,
        slots=(replace(slot, price_source="epex_settled"),),
    )
    assert coord._read_live_epex_eur_kwh(now_utc) == pytest.approx(0.10)

    # Forecast-sourced slot is skipped so KPI accounting never mixes forecast prices.
    coord._planner.last_horizon = replace(
        coord._planner.last_horizon,
        slots=(replace(slot, p_kaal_eur_kwh=0.05, price_source="jeroen_forecast"),),
    )
    assert coord._read_live_epex_eur_kwh(now_utc) == pytest.approx(0.24)
    hass.states.set(e.epex_price_eur_kwh, "unavailable")
    assert coord._read_live_epex_eur_kwh(now_utc) is None


@pytest.mark.anyio
async def test_jeroen_key_swap_clears_rate_limit_lockout_while_same_key_preserves() -> (
    None
):
    """Swapping Jeroen API keys clears 429 lockout; same key keeps it; clear wipes."""
    now_utc = 1_770_026_400
    fetched_utc = now_utc - prices.PRICE_FORECAST_MIN_POLL_S - 60
    lockout_a_utc = now_utc + 7200
    cached_forecast = {now_utc + 900: 0.12}

    hass = FakeHass()
    seed_house_states(hass, now_utc)
    persisted_cache = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh={now_utc: 0.14},
        epex_fetched_utc=now_utc - 600,
        price_forecast_eur_kwh=cached_forecast,
        price_forecast_fetched_utc=fetched_utc,
        price_forecast_rate_limit_reset_utc=lockout_a_utc,
    )
    store, _ = await persistence.RuntimeStateStore.async_open(hass)
    await store.async_persist(
        cc.RuntimePersistenceState(forecast_cache=persisted_cache)
    )
    _hass, entry, coord = await async_make_coordinator(
        hass,
        entry_id="jeroen_key_swap_entry",
        now_utc=now_utc,
        options={const.CONF_JEROEN_API_KEY: "dummy-key-a"},
    )
    await coord.async_config_entry_first_refresh()
    cancel_debounce(coord)

    # Key A initially loads its persisted HTTP 429 lockout.
    assert coord.runtime_state.forecast_cache is not None
    assert (
        coord.runtime_state.forecast_cache.price_forecast_rate_limit_reset_utc
        == lockout_a_utc
    )

    # Swapping Key A -> Key B clears the 429 lockout, preserves cached prices,
    # and persists the updated state.
    await coord.async_reload_options(
        {**entry.options, const.CONF_JEROEN_API_KEY: "dummy-key-b"}
    )
    cancel_debounce(coord)
    after_swap = coord.runtime_state.forecast_cache
    assert after_swap is not None
    assert after_swap.price_forecast_rate_limit_reset_utc is None
    assert after_swap.price_forecast_eur_kwh == cached_forecast
    assert after_swap.price_forecast_fetched_utc == fetched_utc

    _, reloaded_rt = await persistence.RuntimeStateStore.async_open(hass)
    assert reloaded_rt.forecast_cache is not None
    assert reloaded_rt.forecast_cache.price_forecast_rate_limit_reset_utc is None
    assert reloaded_rt.forecast_cache.price_forecast_eur_kwh == cached_forecast

    # Reloading options with the same Key B preserves a new 429 lockout on Key B.
    lockout_b_utc = now_utc + 10_800
    coord.runtime_state = replace(
        coord.runtime_state,
        forecast_cache=replace(
            after_swap, price_forecast_rate_limit_reset_utc=lockout_b_utc
        ),
    )
    await coord.async_reload_options(
        {**entry.options, const.CONF_JEROEN_API_KEY: "dummy-key-b"}
    )
    cancel_debounce(coord)
    after_same = coord.runtime_state.forecast_cache
    assert after_same is not None
    assert after_same.price_forecast_rate_limit_reset_utc == lockout_b_utc

    # Removing the API key clears persisted forecast cache while preserving EPEX.
    await coord.async_reload_options({})
    cancel_debounce(coord)
    assert coord._planner.forecast_fetcher.has_jeroen_api_key is False
    cleared_cache = coord.runtime_state.forecast_cache
    assert cleared_cache is not None
    assert cleared_cache.price_forecast_eur_kwh == {}
    assert cleared_cache.price_forecast_fetched_utc is None
    assert cleared_cache.price_forecast_rate_limit_reset_utc is None
    assert cleared_cache.epex_prices_eur_kwh == {now_utc: 0.14}

    _, reloaded_cleared = await persistence.RuntimeStateStore.async_open(hass)
    assert reloaded_cleared.forecast_cache is not None
    assert reloaded_cleared.forecast_cache.price_forecast_eur_kwh == {}
    assert reloaded_cleared.forecast_cache.price_forecast_fetched_utc is None
    assert reloaded_cleared.forecast_cache.price_forecast_rate_limit_reset_utc is None

    # Re-adding a trimmed API key re-enables the fetcher.
    await coord.async_reload_options(
        {const.CONF_JEROEN_API_KEY: "  dummy-jeroen-api-key-2  "}
    )
    assert coord._planner.forecast_fetcher.has_jeroen_api_key is True
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_stale_plan_tick_reconciles_jeroen_cache_across_reloads_and_ui_edits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale plan ticks never revive cleared/swapped Jeroen state, but keep new 429s."""
    now_utc = 1_770_026_400
    _hass, _entry, coord = await async_make_coordinator(
        entry_id="jeroen_stale_reconcile_entry",
        now_utc=now_utc,
        seed_house=True,
        options={const.CONF_JEROEN_API_KEY: "dummy-key-a"},
    )
    await coord.async_config_entry_first_refresh()
    cancel_debounce(coord)

    # 1. Clearing the API key while forecast refresh is in flight wipes Jeroen
    #    fields on the stale tick while retaining refreshed EPEX and weather data.
    coord.runtime_state = replace(
        coord.runtime_state,
        forecast_cache=cc.ForecastCacheSnapshot(
            epex_prices_eur_kwh={now_utc: 0.14},
            epex_fetched_utc=now_utc - 600,
            price_forecast_eur_kwh={now_utc + 900: 0.12},
            price_forecast_fetched_utc=now_utc - 300,
            price_forecast_rate_limit_reset_utc=now_utc + 7200,
        ),
    )
    weather_1 = (
        cc.WeatherAnchor(now_utc, 5.5, 2.5, 78.0, "forecast", 0.3, "partlycloudy"),
    )
    refreshed_1 = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh={now_utc: 0.21},
        epex_fetched_utc=now_utc,
        price_forecast_eur_kwh={now_utc + 900: 0.12},
        price_forecast_fetched_utc=now_utc - 300,
        price_forecast_rate_limit_reset_utc=now_utc + 7200,
        weather_anchors=weather_1,
        weather_fetched_utc=now_utc,
    )
    fetch_entered = asyncio.Event()
    allow_fetch_finish = asyncio.Event()

    async def _gated_refresh_1(*_args: Any, **_kwargs: Any) -> cc.ForecastCacheSnapshot:
        fetch_entered.set()
        await allow_fetch_finish.wait()
        return refreshed_1

    monkeypatch.setattr(
        coord._planner.forecast_fetcher, "async_refresh_cache", _gated_refresh_1
    )
    plan_task_1 = asyncio.create_task(coord.async_run_plan_tick(now_utc=now_utc))
    try:
        await asyncio.wait_for(fetch_entered.wait(), timeout=5.0)
        await coord.async_reload_options({})
        cancel_debounce(coord)
        allow_fetch_finish.set()
        stale_res_1 = await asyncio.wait_for(plan_task_1, timeout=5.0)
    finally:
        allow_fetch_finish.set()
        if not plan_task_1.done():
            plan_task_1.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await plan_task_1
    cancel_debounce(coord)

    assert stale_res_1 is None
    assert coord._planner.forecast_fetcher.has_jeroen_api_key is False
    cache_1 = coord.runtime_state.forecast_cache
    assert cache_1 is not None
    assert cache_1.price_forecast_eur_kwh == {}
    assert cache_1.price_forecast_fetched_utc is None
    assert cache_1.price_forecast_rate_limit_reset_utc is None
    assert cache_1.epex_prices_eur_kwh == {now_utc: 0.21}
    assert cache_1.epex_fetched_utc == now_utc
    assert cache_1.weather_anchors == weather_1
    assert cache_1.weather_fetched_utc == now_utc

    # 2. Swapping Key A -> Key B while executor planning is in flight keeps
    #    fresh data without reviving Key A's 429 lockout on stale reconciliation.
    await coord.async_reload_options({const.CONF_JEROEN_API_KEY: "dummy-key-a"})
    cancel_debounce(coord)
    weather_2 = (
        cc.WeatherAnchor(now_utc + 900, 6.2, 3.0, 75.0, "forecast", 0.2, "sunny"),
    )
    refreshed_2 = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh={now_utc + 900: 0.22},
        epex_fetched_utc=now_utc + 900,
        price_forecast_eur_kwh={now_utc + 1800: 0.11},
        price_forecast_fetched_utc=now_utc - 120,
        price_forecast_rate_limit_reset_utc=now_utc + 7200,
        weather_anchors=weather_2,
        weather_fetched_utc=now_utc + 900,
    )
    next_refreshed: list[cc.ForecastCacheSnapshot] = [refreshed_2]

    async def _instant_refresh(*_args: Any, **_kwargs: Any) -> cc.ForecastCacheSnapshot:
        return next_refreshed[0]

    monkeypatch.setattr(
        coord._planner.forecast_fetcher, "async_refresh_cache", _instant_refresh
    )

    plan_entered = asyncio.Event()
    allow_plan_finish = asyncio.Event()
    orig_add_executor_job = coord.hass.async_add_executor_job

    async def _gated_executor(func: Any, *args: Any, **kwargs: Any) -> Any:
        result = await orig_add_executor_job(func, *args, **kwargs)
        if func is planning_pipeline.run_planning_pipeline:
            plan_entered.set()
            await allow_plan_finish.wait()
        return result

    monkeypatch.setattr(coord.hass, "async_add_executor_job", _gated_executor)

    plan_task_2 = asyncio.create_task(coord.async_run_plan_tick(now_utc=now_utc + 900))
    try:
        await asyncio.wait_for(plan_entered.wait(), timeout=5.0)
        await coord.async_reload_options({const.CONF_JEROEN_API_KEY: "dummy-key-b"})
        cancel_debounce(coord)
        allow_plan_finish.set()
        stale_res_2 = await asyncio.wait_for(plan_task_2, timeout=5.0)
    finally:
        allow_plan_finish.set()
        if not plan_task_2.done():
            plan_task_2.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await plan_task_2
    cancel_debounce(coord)

    assert stale_res_2 is None
    cache_2 = coord.runtime_state.forecast_cache
    assert cache_2 is not None
    assert cache_2.price_forecast_rate_limit_reset_utc is None
    assert cache_2.price_forecast_eur_kwh == {now_utc + 1800: 0.11}
    assert cache_2.price_forecast_fetched_utc == now_utc - 120
    assert cache_2.epex_prices_eur_kwh == {now_utc + 900: 0.22}
    assert cache_2.weather_anchors == weather_2

    # 3. An unrelated UI edit (comfort value) invalidating a tick whose refresh
    #    recorded a brand-new 429 lockout for the same Key B preserves that lockout.
    new_lockout_utc = now_utc + 14_400
    next_refreshed[0] = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh={now_utc + 1800: 0.23},
        epex_fetched_utc=now_utc + 1800,
        price_forecast_eur_kwh={now_utc + 1800: 0.11},
        price_forecast_fetched_utc=now_utc - 120,
        price_forecast_rate_limit_reset_utc=new_lockout_utc,
        weather_anchors=weather_2,
        weather_fetched_utc=now_utc + 900,
    )
    plan_entered.clear()
    allow_plan_finish.clear()

    plan_task_3 = asyncio.create_task(coord.async_run_plan_tick(now_utc=now_utc + 1800))
    try:
        await asyncio.wait_for(plan_entered.wait(), timeout=5.0)
        await coord.async_set_comfort_value(65.0)
        cancel_debounce(coord)
        allow_plan_finish.set()
        stale_res_3 = await asyncio.wait_for(plan_task_3, timeout=5.0)
    finally:
        allow_plan_finish.set()
        if not plan_task_3.done():
            plan_task_3.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await plan_task_3
    cancel_debounce(coord)

    assert stale_res_3 is None
    cache_3 = coord.runtime_state.forecast_cache
    assert cache_3 is not None
    assert cache_3.price_forecast_rate_limit_reset_utc == new_lockout_utc
    assert cache_3.epex_prices_eur_kwh == {now_utc + 1800: 0.23}
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_coordinator_presence_sync_and_clean_shutdown() -> None:
    """Verify 2-way presence sync anti-loop & clean `async_shutdown()`."""
    now_utc = 1_770_026_400
    e = house_config.HOUSE_ENTITIES
    hass, _entry, coord = await async_make_coordinator(
        entry_id="shut_entry", now_utc=now_utc, seed_house=True
    )
    await coord.async_config_entry_first_refresh()

    # While paused, mode transitions leave input_boolean untouched.
    await coord.async_set_system_mode(cc.SystemMode.AFWEZIG)
    assert hass.services.calls == []
    hass.states.set(e.presence_boolean, "off")
    await coord.async_set_system_mode(cc.SystemMode.SLIM)
    assert hass.services.calls == []
    hass.states.set(e.presence_boolean, "on")
    await coord.async_set_system_mode(cc.SystemMode.AFWEZIG)
    assert hass.services.calls == []

    # In Live Mode, switching back to SLIM syncs presence ON and skips its own echo.
    await coord.async_set_active_control(enabled=True)
    hass.states.set(e.presence_boolean, "off")
    await coord.async_set_system_mode(cc.SystemMode.SLIM)
    assert any(
        d == "input_boolean" and s == "turn_on" for d, s, _, _ in hass.services.calls
    )
    own_ctx = hass.services.calls[-1][3]["context"]
    await coord._async_on_presence_change(
        Event(
            "state_changed",
            {"new_state": State(e.presence_boolean, "off")},
            context=own_ctx,
        )
    )
    assert coord.runtime_state.mode.system_mode is cc.SystemMode.SLIM

    # External presence OFF switches to AFWEZIG; ON restores previous mode.
    coord._presence_sync_suppress_until_mono = 0.0
    await coord._async_on_presence_change(
        Event("state_changed", {"new_state": State(e.presence_boolean, "off")})
    )
    assert coord.runtime_state.mode.system_mode is cc.SystemMode.AFWEZIG
    await coord._async_on_presence_change(
        Event("state_changed", {"new_state": State(e.presence_boolean, "on")})
    )
    assert coord.runtime_state.mode.system_mode is cc.SystemMode.SLIM

    # Shutdown cancels active tasks & timers cleanly without hanging.
    bg_cancelled = False

    async def _sleeper() -> None:
        nonlocal bg_cancelled
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            bg_cancelled = True
            raise

    coord._spawn_background_task(_sleeper(), "test_sleeper")
    coord._schedule_timer("drain_followup", 60.0, lambda: None)
    await asyncio.sleep(0)

    await asyncio.wait_for(coord.async_shutdown(), timeout=2.0)
    assert coord._is_shut_down is True
    assert bg_cancelled is True
    assert coord._unsubs == []
    assert coord._named_unsubs == {}
    assert hass.bus.unsub_calls == 1


def _capture_call_later(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[float, Any]]:
    """Capture `async_call_later` `(delay_s, action)` registrations."""
    timers: list[tuple[float, Any]] = []

    def _fake_call_later(_hass: Any, delay: float, action: Any) -> Any:
        timers.append((float(delay), action))
        return lambda: None

    monkeypatch.setattr(coordinator, "async_call_later", _fake_call_later)
    return timers


def _run_debounced_plan_timer(
    hass: FakeHass, timer: tuple[float, Any]
) -> asyncio.Task[Any]:
    """Invoke a captured debounced plan timer and return its background task."""
    before_count = len(hass.created_bg_tasks)
    timer[1](dt_util.utcnow())
    for task in hass.created_bg_tasks[before_count:][::-1]:
        if task.get_name().endswith("debounced_plan_tick"):
            return task
    raise StopIteration


@pytest.mark.anyio
async def test_cold_ha_boot_skips_prestart_watchdog_and_restores_on_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold HA boot ignores pre-start unavailable entities and restores once running."""
    t_boot = 1_770_026_400
    monkeypatch.setattr(
        dt_util, "utcnow", lambda: datetime.fromtimestamp(t_boot, tz=UTC)
    )
    timers = _capture_call_later(monkeypatch)
    entities = house_config.HOUSE_ENTITIES

    hass = FakeHass()
    hass.is_running = False
    wk_sensor = house_config.ROOM_SENSORS["wk"].temp_entity_id
    hass.states.set(wk_sensor, "unavailable")
    hass.states.set(entities.valve_bg, "unavailable")
    hass.states.set(entities.valve_werkkamer_1e, "unavailable")
    store, _ = await persistence.RuntimeStateStore.async_open(hass)
    await store.async_persist(
        cc.RuntimePersistenceState(
            active_control=True,
            mode=cc.ModeState(system_mode=cc.SystemMode.AFWEZIG),
            execution=cc.ExecutionPersistenceState(
                wp_currently_running=True, run_started_utc=t_boot - 600
            ),
        )
    )
    _hass, _entry, coord = await async_make_coordinator(
        hass, entry_id="cold_boot_entry"
    )
    await coord.async_config_entry_first_refresh()

    # Pre-start: watchdog untouched, CV preserved, early presence plan skipped.
    assert coord.watchdog_manager.last_check is None
    assert coord._executor.hp_executor.primary_activity is cc.PrimaryActivity.CV_HEATING
    await coord._async_on_presence_change(
        Event("state_changed", {"new_state": State(entities.presence_boolean, "on")})
    )
    await _run_debounced_plan_timer(hass, timers[-1])
    assert coord.watchdog_manager.last_check is None
    assert coord._planner.last_control_intent is None

    # HA starts with live sensors and running CV -> clean plan & live restore.
    ts_dt = datetime.fromtimestamp(t_boot + 60, tz=UTC)
    seed_house_states(hass, t_boot + 60, wk_temp="18.0")
    hass.states.set(entities.valve_bg, "on", last_reported=ts_dt)
    hass.states.set(entities.pump_secondary_switch, "on", last_reported=ts_dt)
    hass.states.set(entities.wp_heatpump_state_switch, "on", last_reported=ts_dt)
    hass.states.set(entities.wp_compressor_freq, "25.0", last_reported=ts_dt)
    hass.states.set(
        entities.wp_z1_climate, "heat", {"temperature": 29.0}, last_reported=ts_dt
    )
    hass.is_running = True
    started_cbs = [
        cb for ev, cb in hass.bus.listeners if ev == EVENT_HOMEASSISTANT_STARTED
    ]
    started_cbs[0](Event(EVENT_HOMEASSISTANT_STARTED))
    await _run_debounced_plan_timer(hass, timers[-1])
    assert coord._planner.last_control_intent is not None
    assert all(
        intent.kind is not cc.ValveIntentKind.STALE_LOCKOUT
        for intent in coord._planner.last_control_intent.zone_intents.values()
    )

    step = await coord.async_run_execution_tick(
        now_utc=t_boot + 60, mono_now=time.monotonic() + 60.0
    )
    assert step is not None
    assert step.primary_activity is cc.PrimaryActivity.CV_HEATING
    assert step.secondary_activity is cc.SecondaryActivity.CV_FLOW
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_runtime_lockout_auto_recovery_schedules_single_debounced_replan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recovered lockout zone schedules one 0.2 s replan and clears STALE_LOCKOUT."""
    now_utc = 1_770_026_400
    clock = [now_utc]
    monkeypatch.setattr(
        dt_util, "utcnow", lambda: datetime.fromtimestamp(clock[0], tz=UTC)
    )
    timers = _capture_call_later(monkeypatch)
    entities = house_config.HOUSE_ENTITIES
    hass, _entry, coord = await async_make_coordinator(
        entry_id="lockout_recover_entry", now_utc=now_utc, seed_house=True
    )
    await coord.async_config_entry_first_refresh()
    timers.clear()

    # Take 1st-floor manifold offline so werkkamer_1e enters STALE_LOCKOUT.
    manifold_valves = (
        entities.valve_werkkamer_1e,
        entities.valve_slaapkamer_voor,
        entities.valve_badkamer,
    )
    for entity_id in manifold_valves:
        hass.states.set(entity_id, "unavailable")
    await coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
    locked_intent = await coord.async_run_plan_tick(now_utc=now_utc)
    assert locked_intent is not None
    assert (
        locked_intent.zone_intents[cc.ZoneKey.WERKKAMER_1E].kind
        is cc.ValveIntentKind.STALE_LOCKOUT
    )

    # Restore manifold valves -> two 1m ticks schedule exactly one 0.2 s replan.
    recover_utc = now_utc + 60
    clock[0] = recover_utc
    recover_dt = datetime.fromtimestamp(recover_utc, tz=UTC)
    for entity_id in manifold_valves:
        hass.states.set(entity_id, "off", last_reported=recover_dt)
    await coord.async_run_execution_tick(now_utc=recover_utc, mono_now=1060.0)
    await coord.async_run_execution_tick(now_utc=recover_utc, mono_now=1120.0)
    replan_timers = [t for t in timers if t[0] == pytest.approx(0.2)]
    assert len(replan_timers) == 1

    await _run_debounced_plan_timer(hass, replan_timers[0])
    assert coord._planner.last_control_intent is not None
    assert (
        coord._planner.last_control_intent.zone_intents[cc.ZoneKey.WERKKAMER_1E].kind
        is not cc.ValveIntentKind.STALE_LOCKOUT
    )
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_wp_heatpump_cmd_triggers_immediate_critical_runtime_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`wp_heatpump_cmd` counts as an EEPROM write and persists immediately."""
    now_utc = 1_770_026_400
    entities = house_config.HOUSE_ENTITIES
    timers = _capture_call_later(monkeypatch)
    hass, _entry, coord = await async_make_coordinator(
        entry_id="hp_cmd_save_entry", now_utc=now_utc, seed_house=True
    )
    await coord.async_config_entry_first_refresh()
    await coord.async_set_active_control(enabled=True)
    cancel_debounce(coord)
    timers.clear()
    coord._planner.last_control_intent = make_control_intent(now_utc)

    hass.states.set(entities.wp_heatpump_state_switch, "on")
    hass.states.set(
        entities.wp_operating_mode,
        "DHW only",
        {"options": ["Heat only", "Heat+DHW", "DHW only", "Cool only"]},
    )
    step = await coord.async_run_execution_tick(now_utc=now_utc + 60, mono_now=1060.0)
    assert step is not None
    assert step.wp_heatpump_cmd is False
    assert not any(delay == pytest.approx(30.0) for delay, _ in timers)
    assert coord.runtime_store.is_dirty is False
    _, reloaded = await persistence.RuntimeStateStore.async_open(hass)
    assert reloaded.execution.eeprom_write_timestamps_24h == (now_utc + 60,)
    await coord.async_shutdown()
