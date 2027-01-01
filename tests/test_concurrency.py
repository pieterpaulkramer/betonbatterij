"""Deterministic concurrency, lifecycle, and lock-hierarchy regression suite.

Validates serialized atomic twin persistence (`BetonBatterijPersistence._save_lock`),
shutdown
draining of in-flight Phase 2->3 post-apply dispatch confirmation,
`ExecutionRunner._lock`
serialization for `active_control` toggles, auto-calibrate updates, and MHI
override clears, non-blocking multi-rate interleaving during blocked actuator
I/O and planning, partial-startup storage safety, bounded shutdown, off-loop
restore/caching, plan-tick coalescing, concurrent CSV exports, and full
`async_setup_entry` / `async_unload_entry` lifecycle.
"""

from __future__ import annotations

import asyncio
import contextlib
import csv
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import pytest
from homeassistant.exceptions import ConfigEntryNotReady, HomeAssistantError
from homeassistant.helpers.event import (
    async_track_time_change,
    async_track_utc_time_change,
)
from homeassistant.helpers.storage import Store
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.util import dt as dt_util

import custom_components.betonbatterij as betonbatterij
from custom_components.betonbatterij import const, device_info, house_config
from custom_components.betonbatterij.domain import contracts
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.calibration import (
    episode_bank as episode_bank_mod,
)
from custom_components.betonbatterij.domain.calibration import (
    evaluation as calibration_eval,
)
from custom_components.betonbatterij.domain.calibration import (
    pipeline as calibration_pipeline,
)
from custom_components.betonbatterij.domain.control import mhi_ac_guard
from custom_components.betonbatterij.domain.planner import planning_pipeline
from custom_components.betonbatterij.domain.twin import engine as twin_engine
from custom_components.betonbatterij.runtime import (
    bootstrap,
    maintenance,
    persistence,
    twin_runtime,
)
from custom_components.betonbatterij.runtime import (
    coordinator as coord_mod,
)
from custom_components.betonbatterij.telemetry import telemetry_export
from custom_components.betonbatterij.telemetry.telemetry_db import (
    HATelemetryStore,
    TelemetryDatabase,
    TelemetryStorageError,
)
from tests._snapshot_decoder import decode_telemetry_snapshot
from tests.conftest import (
    FakeHass,
    async_make_coordinator,
    cancel_debounce,
    make_control_intent,
    make_coordinator,
    make_entry,
    make_ringbuffer_row,
    seed_house_states,
)

pytestmark = pytest.mark.concurrency

_NOW_UTC = 1_770_026_400
_T = TypeVar("_T")


def _now_utc(step_s: int = 60) -> int:
    """Return current UTC epoch truncated to `step_s`."""
    return (int(dt_util.utcnow().timestamp()) // step_s) * step_s


async def _yield_loop(turns: int = 2) -> None:
    """Yield control to the event loop `turns` times so pending tasks advance."""
    for _ in range(turns):
        await asyncio.sleep(0)


async def _wait_thread(ev: threading.Event, wait_s: float = 2.0) -> None:
    """Await a `threading.Event` off-loop and assert it fired within `wait_s`."""
    assert await asyncio.get_running_loop().run_in_executor(None, ev.wait, wait_s)


class _TaskScope:
    """Release gate events, join blocking thread workers, and cancel tracked tasks."""

    def __init__(self) -> None:
        self._tasks: list[asyncio.Task[Any]] = []
        self._events: list[asyncio.Event] = []
        self._gates: list[tuple[threading.Event, threading.Event, threading.Event]] = []

    def event(self) -> asyncio.Event:
        ev = asyncio.Event()
        self._events.append(ev)
        return ev

    def thread_gate(
        self,
    ) -> tuple[threading.Event, threading.Event, Callable[[], None]]:
        """Return `(entered, release, block_fn)` with guaranteed join on scope exit."""
        entered, release, done = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        self._gates.append((entered, release, done))

        def _block() -> None:
            entered.set()
            try:
                assert release.wait(timeout=5.0)
            finally:
                done.set()

        return entered, release, _block

    def spawn(self, coro: Coroutine[Any, Any, _T]) -> asyncio.Task[_T]:
        task = asyncio.create_task(coro)
        self._tasks.append(task)
        return task

    def track(self, *tasks: asyncio.Task[Any] | None) -> None:
        self._tasks.extend(task for task in tasks if task is not None)

    async def __aenter__(self) -> _TaskScope:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        for ev in self._events:
            ev.set()
        for entered, release, done in self._gates:
            release.set()
            if entered.is_set():
                await asyncio.get_running_loop().run_in_executor(None, done.wait, 2.0)
        pending = [task for task in self._tasks if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for task in self._tasks:
            if task.done() and not task.cancelled():
                with contextlib.suppress(BaseException):
                    task.exception()


def _make_shared_hass(entry_id: str) -> tuple[FakeHass, Any]:
    """Create a seeded `FakeHass` and `ConfigEntry` using per-`(hass, key)` storage."""
    hass = FakeHass(use_thread_executor=True)
    seed_house_states(hass, _NOW_UTC)
    return hass, make_entry(entry_id)


async def _save_engine_snapshot(
    pers: persistence.BetonBatterijPersistence,
    engine: twin_engine.DigitalTwinEngine,
    *,
    last_ts_utc: int,
    auto_calibrate: bool = True,
    episode_bank_override: dict[str, Any] | None = None,
) -> None:
    """Persist a Layer 1 twin snapshot with optional episode bank payload."""
    await pers.async_save_twin_state(
        last_ts_utc=last_ts_utc,
        auto_calibrate_enabled=auto_calibrate,
        engine_state=engine.to_state_dict(),
    )
    if episode_bank_override is not None:
        await pers.async_save_episode_bank(episode_bank_override)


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


def _set_comfort(coord: coord_mod.BetonBatterijCoordinator, value: float) -> None:
    """Update `comfort_value_ct_per_c2h` on `coord.runtime_state`."""
    coord.runtime_state = replace(
        coord.runtime_state,
        mode=replace(coord.runtime_state.mode, comfort_value_ct_per_c2h=value),
    )


async def _first_refresh_and_settle(
    coord: coord_mod.BetonBatterijCoordinator, *, await_backfill: bool = True
) -> None:
    """Run first refresh, cancel debounce timer, and optionally await backfill."""
    await coord.async_config_entry_first_refresh()
    cancel_debounce(coord)
    if await_backfill:
        bf_tasks = [
            t for t in coord._background_tasks if "cold_start_backfill" in t.get_name()
        ]
        if bf_tasks:
            await asyncio.wait_for(asyncio.gather(*bf_tasks), timeout=2.0)


async def _setup_live_coord(
    now_utc: int,
    *,
    entry_id: str = "conc_entry",
    active_control: bool = True,
    cv_running: bool = False,
    extra_open_valves: tuple[str, ...] = (),
    await_backfill: bool = False,
) -> tuple[FakeHass, coord_mod.BetonBatterijCoordinator]:
    """Build and first-refresh a live coordinator with optional CV-running states."""
    hass = FakeHass(use_thread_executor=True)
    seed_house_states(hass, now_utc, wk_temp="19.0")
    if cv_running:
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        e = house_config.HOUSE_ENTITIES
        for entity_id in (
            e.valve_bg,
            *extra_open_valves,
            e.pump_secondary_switch,
            e.wp_heatpump_state_switch,
        ):
            hass.states.set(entity_id, "on", last_reported=ts_dt)
        hass.states.set(
            e.wp_z1_climate, "heat", {"temperature": 26.0}, last_reported=ts_dt
        )
        hass.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)

    _hass, _entry, coord = await async_make_coordinator(
        hass,
        entry_id=entry_id,
        now_utc=now_utc,
        seed_house=False,
    )
    await coord.async_config_entry_first_refresh()
    if active_control:
        await coord.async_set_active_control(enabled=True)
        coord._planner.last_control_intent = _make_cv_and_ac_intent(now_utc)
    cancel_debounce(coord)
    if await_backfill:
        bf_tasks = [
            t for t in coord._background_tasks if "cold_start_backfill" in t.get_name()
        ]
        if bf_tasks:
            await asyncio.wait_for(asyncio.gather(*bf_tasks), timeout=2.0)
    return hass, coord


def _gate_actuator_apply(
    monkeypatch: pytest.MonkeyPatch,
    coord: coord_mod.BetonBatterijCoordinator,
    scope: _TaskScope,
    *,
    failed_steps: frozenset[str] = frozenset(),
    mhi_outcome: cc.DispatchOutcome = cc.DispatchOutcome.NOT_ATTEMPTED,
) -> tuple[asyncio.Event, asyncio.Event]:
    """Suspend `coord._executor.actuator_adapter.async_apply` until released."""
    entered, release = asyncio.Event(), scope.event()

    async def _suspended(
        _plan: cc.ActuatorStepPlan,
        *,
        report: cc.DispatchReport,
        **_kwargs: Any,
    ) -> cc.DispatchReport:
        entered.set()
        await release.wait()
        report.failed_steps.update(failed_steps)
        report.mhi_ac = mhi_outcome
        return report

    monkeypatch.setattr(coord._executor.actuator_adapter, "async_apply", _suspended)
    return entered, release


def _gate_forecast_fetch(
    monkeypatch: pytest.MonkeyPatch,
    coord: coord_mod.BetonBatterijCoordinator,
    scope: _TaskScope,
    *,
    only_first: bool = False,
) -> tuple[asyncio.Event, asyncio.Event]:
    """Suspend `coord._planner.forecast_fetcher.async_refresh_cache` until released."""
    entered, release, calls = asyncio.Event(), scope.event(), 0

    async def _gated(
        prev_cache: cc.ForecastCacheSnapshot | None, **_kwargs: Any
    ) -> cc.ForecastCacheSnapshot | None:
        nonlocal calls
        calls += 1
        if not only_first or calls == 1:
            entered.set()
            await release.wait()
        return prev_cache

    monkeypatch.setattr(coord._planner.forecast_fetcher, "async_refresh_cache", _gated)
    return entered, release


def _spy_super_shutdown(
    monkeypatch: pytest.MonkeyPatch, coord: coord_mod.BetonBatterijCoordinator
) -> tuple[asyncio.Event, list[Any]]:
    """Record `DataUpdateCoordinator.async_shutdown` calls and signal `coord`."""
    entered, calls = asyncio.Event(), []
    orig = DataUpdateCoordinator.async_shutdown

    async def _wrapper(self: Any) -> None:
        calls.append(self)
        await orig(self)
        if self is coord:
            entered.set()

    monkeypatch.setattr(DataUpdateCoordinator, "async_shutdown", _wrapper)
    return entered, calls


def _spy_flush(
    monkeypatch: pytest.MonkeyPatch,
    coord: coord_mod.BetonBatterijCoordinator,
    *,
    gate_scope: _TaskScope | None = None,
    run_orig: bool = True,
) -> tuple[list[int], asyncio.Event, asyncio.Event | None]:
    """Track `coord.async_flush_storage` calls with optional suspension gate."""
    calls, entered = [0], asyncio.Event()
    release = gate_scope.event() if gate_scope is not None else None
    orig_flush = coord.async_flush_storage

    async def _wrapper() -> None:
        calls[0] += 1
        entered.set()
        if release is not None:
            await release.wait()
        if run_orig:
            await orig_flush()

    monkeypatch.setattr(coord, "async_flush_storage", _wrapper)
    return calls, entered, release


async def _spawn_pending_drain(
    coord: coord_mod.BetonBatterijCoordinator,
    scope: _TaskScope,
    *,
    fail_exc: Exception | None = None,
) -> tuple[asyncio.Task[Any], asyncio.Event, list[bool]]:
    """Spawn a gated `drain_followup_tick` background task and wait until active."""
    started, release, cancelled = asyncio.Event(), scope.event(), [False]

    async def _drain() -> None:
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled[0] = True
            raise
        if fail_exc is not None:
            raise fail_exc

    task = coord._spawn_background_task(_drain(), f"{const.DOMAIN}_drain_followup_tick")
    assert task is not None
    scope.track(task)
    await asyncio.wait_for(started.wait(), timeout=1.0)
    return task, release, cancelled


def _assert_single_warning_with_traceback(
    caplog: pytest.LogCaptureFixture, substring: str
) -> None:
    """Assert exactly one WARNING record matching `substring` includes `exc_info`."""
    matches = [
        rec
        for rec in caplog.records
        if rec.levelno == logging.WARNING and substring in rec.getMessage()
    ]
    assert len(matches) == 1
    assert matches[0].exc_info is not None


# --- Twin & Runtime Persistence Serialization ---


@pytest.mark.anyio
async def test_twin_saves_serialized_and_atomic_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent twin saves serialize & persist atomic snapshots."""
    _hass, _entry, coord = make_coordinator(entry_id="twin_save_entry")
    ts1, ts2 = _NOW_UTC, _NOW_UTC + 300
    coord.clock_guard.record_bridged_utc(ts1, 100.0)
    coord.engine.update_flow_rates({**coord.flow_rates_l_min, "wk": 4.5})
    coord._twin.set_auto_calibrate(enabled=True)

    async with _TaskScope() as scope:
        first_entered, allow_first = asyncio.Event(), scope.event()
        in_flight = max_in_flight = 0
        saved_docs: list[dict[str, Any]] = []

        async def _gated_state_save(doc: dict[str, Any]) -> None:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            if not saved_docs:
                first_entered.set()
                await allow_first.wait()
            else:
                await asyncio.sleep(0)
            saved_docs.append(dict(doc))
            in_flight -= 1

        monkeypatch.setattr(
            coord._twin.persistence.state_store, "async_save", _gated_state_save
        )

        flush_task = scope.spawn(coord.async_flush_storage())
        await asyncio.wait_for(first_entered.wait(), timeout=1.0)

        coord.clock_guard.record_bridged_utc(ts2, 400.0)
        coord.engine.update_flow_rates({**coord.flow_rates_l_min, "wk": 6.5})
        save2_task = scope.spawn(
            coord.async_set_auto_calibrate(enabled=False, persist=True)
        )
        await _yield_loop()
        assert save2_task.done() is False
        assert max_in_flight == 1

        allow_first.set()
        await asyncio.wait_for(asyncio.gather(flush_task, save2_task), timeout=1.0)

    assert max_in_flight == 1
    assert [(d["last_ts_utc"], d["auto_calibrate_enabled"]) for d in saved_docs] == [
        (ts1, True),
        (ts2, False),
    ]
    assert [
        d["engine"]["hydraulics"]["flow_rates_l_min"]["wk"] for d in saved_docs
    ] == pytest.approx([4.5, 6.5])


@pytest.mark.anyio
async def test_persist_runtime_state_retries_when_mutated_during_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent runtime_state mutation during save must not be clobbered."""
    _hass, _entry, coord = make_coordinator(entry_id="rt_race_entry")
    async with _TaskScope() as scope:
        first_entered, allow_first = asyncio.Event(), scope.event()
        saved_values: list[float] = []

        async def _gated_store_save(payload: dict[str, Any]) -> None:
            saved_values.append(float(payload["mode"]["comfort_value_ct_per_c2h"]))
            if len(saved_values) == 1:
                first_entered.set()
                await allow_first.wait()

        monkeypatch.setattr(coord.runtime_store.store, "async_save", _gated_store_save)
        _set_comfort(coord, 30.0)
        save_task = scope.spawn(coord.async_persist_runtime_state())
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)
        assert coord.runtime_store.is_dirty is False

        _set_comfort(coord, 55.0)
        coord._schedule_rt_save_if_dirty()
        assert coord.runtime_store.is_dirty is True
        assert "runtime_save" not in coord._named_unsubs

        allow_first.set()
        await asyncio.wait_for(save_task, timeout=2.0)

    assert saved_values == [30.0, 55.0]
    assert coord.runtime_store.is_dirty is False


@pytest.mark.anyio
async def test_concurrent_async_persist_same_state_waits_without_duplicate_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second `async_persist(s1)` waits for the in-flight save without rewriting."""
    hass = FakeHass()
    store_wrap, base = await persistence.RuntimeStateStore.async_open(hass)
    s1 = replace(base, mode=replace(base.mode, comfort_value_ct_per_c2h=30.0))

    async with _TaskScope() as scope:
        first_entered, allow_first = asyncio.Event(), scope.event()
        saved_values: list[float] = []
        orig_store_save = store_wrap.store.async_save

        async def _gated_store_save(payload: dict[str, Any]) -> None:
            saved_values.append(float(payload["mode"]["comfort_value_ct_per_c2h"]))
            if len(saved_values) == 1:
                first_entered.set()
                await allow_first.wait()
            await orig_store_save(payload)

        monkeypatch.setattr(store_wrap.store, "async_save", _gated_store_save)
        first_task = scope.spawn(store_wrap.async_persist(s1))
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)

        second_task = scope.spawn(store_wrap.async_persist(s1))
        await _yield_loop()
        assert second_task.done() is False

        allow_first.set()
        await asyncio.wait_for(asyncio.gather(first_task, second_task), timeout=2.0)

    assert saved_values == [30.0]
    assert store_wrap.is_dirty is False
    _, reloaded = await persistence.RuntimeStateStore.async_open(hass)
    assert reloaded.mode.comfort_value_ct_per_c2h == pytest.approx(30.0)


@pytest.mark.anyio
async def test_stage_if_dirty_revert_during_inflight_persist_is_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reverting to the previous fingerprint mid-save must still persist."""
    hass = FakeHass()
    store_wrap, base = await persistence.RuntimeStateStore.async_open(hass)
    s1 = replace(base, mode=replace(base.mode, comfort_value_ct_per_c2h=50.0))
    reverted = replace(base, mode=replace(base.mode, comfort_value_ct_per_c2h=25.0))

    async with _TaskScope() as scope:
        first_entered, allow_first = asyncio.Event(), scope.event()
        saved_values: list[float] = []
        orig_store_save = store_wrap.store.async_save

        async def _gated_store_save(payload: dict[str, Any]) -> None:
            saved_values.append(float(payload["mode"]["comfort_value_ct_per_c2h"]))
            if len(saved_values) == 1:
                first_entered.set()
                await allow_first.wait()
            await orig_store_save(payload)

        monkeypatch.setattr(store_wrap.store, "async_save", _gated_store_save)
        persist_task = scope.spawn(store_wrap.async_persist(s1))
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)

        assert store_wrap.stage_if_dirty(reverted) is True
        assert store_wrap.is_dirty is True

        allow_first.set()
        await asyncio.wait_for(persist_task, timeout=2.0)

    assert saved_values == [50.0, 25.0]
    assert store_wrap.is_dirty is False
    _, reloaded = await persistence.RuntimeStateStore.async_open(hass)
    assert reloaded.mode.comfort_value_ct_per_c2h == pytest.approx(25.0)


@pytest.mark.anyio
async def test_ui_mutators_ignored_after_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_async_ui_edit` and `async_set_active_control` are no-ops after shutdown."""
    _hass, coord = await _setup_live_coord(
        _NOW_UTC,
        entry_id="ui_after_shutdown",
        active_control=False,
        await_backfill=True,
    )
    await coord.async_shutdown()
    state_before = coord.runtime_state
    writes: list[dict[str, Any]] = []

    async def _spy_store_save(payload: dict[str, Any]) -> None:
        writes.append(payload)

    monkeypatch.setattr(coord.runtime_store.store, "async_save", _spy_store_save)
    await coord.async_set_comfort_value(42.0)
    await coord.async_set_active_control(enabled=True)

    assert coord.runtime_state is state_before
    assert writes == []


@pytest.mark.anyio
@pytest.mark.parametrize("trigger", ["shutdown", "tick_5m"])
async def test_dirty_runtime_save_flushes_under_lock(
    monkeypatch: pytest.MonkeyPatch, trigger: str
) -> None:
    """Dirty staged saves use no debounce timer and flush on 5m tick or shutdown."""
    hass, coord = await _setup_live_coord(
        _NOW_UTC,
        entry_id=f"dirty_rt_{trigger}",
        active_control=False,
        await_backfill=True,
    )
    hass.created_bg_tasks.clear()
    lock_held: list[bool] = []
    orig_store_save = coord.runtime_store.store.async_save

    async def _spy_store_save(data: dict[str, Any]) -> None:
        lock_held.append(coord.runtime_store._save_lock.locked())
        await orig_store_save(data)

    monkeypatch.setattr(coord.runtime_store.store, "async_save", _spy_store_save)

    old_fp = coord.runtime_store._last_persisted_fp
    _set_comfort(coord, 53.0 if trigger == "tick_5m" else 48.0)
    coord._schedule_rt_save_if_dirty()
    assert coord.runtime_store.is_dirty is True
    assert "runtime_save" not in coord._named_unsubs

    if trigger == "shutdown":
        _set_comfort(coord, 61.0)
        await coord.async_shutdown()
        expected = 61.0
    else:
        await coord._async_on_5m_tick(
            datetime.fromtimestamp(_NOW_UTC + const.DT_STEP_S, tz=UTC)
        )
        assert not any(
            t.get_name() == f"{const.DOMAIN}_runtime_state_save"
            for t in hass.created_bg_tasks
        )
        expected = 53.0

    assert lock_held == [True]
    assert "runtime_save" not in coord._named_unsubs
    assert coord.runtime_store.is_dirty is False
    if trigger == "tick_5m":
        assert coord.runtime_store._last_persisted_fp != old_fp
        assert (
            coord.runtime_store._last_persisted_fp
            == persistence.persisted_runtime_fingerprint(coord.runtime_state)
        )
    _, reloaded = await persistence.RuntimeStateStore.async_open(hass)
    assert reloaded.mode.comfort_value_ct_per_c2h == pytest.approx(expected)


# --- Execution Lock Serialization, Post-Apply Confirm & Cancellation ---


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["shutdown", "cancel"])
async def test_inflight_execution_confirm_on_shutdown_or_cancel(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Shutdown drains post-apply confirm before flush; cancel leaves MHI unset."""
    now_utc = _now_utc(60)
    _hass, coord = await _setup_live_coord(
        now_utc, entry_id=f"exec_rb_{mode}", cv_running=True
    )
    failed = frozenset({"z1_heat", "mhi_ac"}) if mode == "shutdown" else frozenset()
    mhi_outcome = (
        cc.DispatchOutcome.FAILED_CLEAN
        if mode == "shutdown"
        else cc.DispatchOutcome.NOT_ATTEMPTED
    )

    async with _TaskScope() as scope:
        apply_entered, allow_apply = _gate_actuator_apply(
            monkeypatch,
            coord,
            scope,
            failed_steps=failed,
            mhi_outcome=mhi_outcome,
        )
        exec_task = scope.spawn(
            coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        )
        await asyncio.wait_for(apply_entered.wait(), timeout=1.0)

        assert len(coord.runtime_state.execution.eeprom_write_timestamps_24h) > 0
        assert coord.runtime_state.execution.last_z1_target_c == 29
        # Post-apply commit: unconfirmed MHI command is NOT visible during async_apply.
        assert coord._executor.mhi_guard.last_sent_cmd is None
        assert coord.runtime_state.overrides.mhi_last_sent_cmd is None

        if mode == "shutdown":
            shutdown_task = scope.spawn(coord.async_shutdown())
            await _yield_loop()
            assert coord._is_shut_down is True
            assert shutdown_task.done() is False
            allow_apply.set()
            await asyncio.wait_for(
                asyncio.gather(exec_task, shutdown_task), timeout=1.0
            )
            checked = coord.runtime_store.latest_state
            assert checked is not None
        else:
            exec_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(exec_task, timeout=1.0)
            assert coord._executor.mhi_guard.last_sent_cmd is None
            assert coord._executor.is_running is False
            checked = coord.runtime_state

    assert checked.overrides.mhi_last_sent_cmd is None


@pytest.mark.anyio
async def test_active_control_toggle_serialized_with_inflight_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent active_control False->True toggles serialize on execution lock."""
    now_utc = _now_utc(60)
    _hass, coord = await _setup_live_coord(now_utc)
    async with _TaskScope() as scope:
        events: list[str] = []
        orig_confirm = coord._executor.confirm_dispatch

        def _tracked_confirm(
            plan: cc.ActuatorStepPlan,
            report: cc.DispatchReport,
            confirm_mono: float,
        ) -> bool:
            events.append("confirm")
            return orig_confirm(plan, report, confirm_mono)

        monkeypatch.setattr(coord._executor, "confirm_dispatch", _tracked_confirm)
        apply_entered, allow_apply = _gate_actuator_apply(
            monkeypatch,
            coord,
            scope,
            failed_steps=frozenset({"valves_open", "mhi_ac"}),
            mhi_outcome=cc.DispatchOutcome.FAILED_CLEAN,
        )
        exec_task = scope.spawn(
            coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        )
        await asyncio.wait_for(apply_entered.wait(), timeout=1.0)

        async def _toggle(*, enabled: bool, label: str) -> None:
            await coord.async_set_active_control(enabled=enabled)
            events.append(label)

        pause_task = scope.spawn(_toggle(enabled=False, label="paused"))
        await asyncio.sleep(0)
        resume_task = scope.spawn(_toggle(enabled=True, label="resumed"))
        await _yield_loop()
        assert pause_task.done() is False
        assert resume_task.done() is False

        allow_apply.set()
        await asyncio.wait_for(
            asyncio.gather(exec_task, pause_task, resume_task), timeout=1.0
        )

    assert events == ["confirm", "paused", "resumed"]
    assert coord.runtime_state.active_control is True
    assert coord._executor.hp_executor.primary_activity is cc.PrimaryActivity.IDLE
    assert coord.runtime_state.execution.wp_currently_running is False
    assert coord.runtime_state.execution.run_started_utc is None
    assert coord.runtime_state.overrides.mhi_last_sent_cmd is None


@pytest.mark.anyio
async def test_clear_all_overrides_serialized_with_inflight_mhi_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`async_clear_all_overrides` waits for failing Phase 2 MHI dispatch."""
    now_utc = _now_utc(60)
    _hass, coord = await _setup_live_coord(now_utc)
    prev_cmd = cc.MhiAcCommand(hvac_mode="off", swing_mode="lowest")
    coord._executor.mhi_guard = mhi_ac_guard.MhiAcGuard(last_sent_cmd=prev_cmd)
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

    async with _TaskScope() as scope:
        apply_entered, allow_apply = _gate_actuator_apply(
            monkeypatch,
            coord,
            scope,
            failed_steps=frozenset({"mhi_ac"}),
            mhi_outcome=cc.DispatchOutcome.FAILED_CLEAN,
        )
        exec_task = scope.spawn(
            coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        )
        await asyncio.wait_for(apply_entered.wait(), timeout=1.0)

        clear_task = scope.spawn(coord.async_clear_all_overrides())
        await _yield_loop()
        assert clear_task.done() is False

        allow_apply.set()
        await asyncio.wait_for(asyncio.gather(exec_task, clear_task), timeout=1.0)

    assert coord._executor.mhi_guard.last_sent_cmd is None
    assert coord._executor.mhi_guard.override_until_utc is None
    assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
    assert coord.runtime_state.overrides.zone_overrides == ()


@pytest.mark.anyio
async def test_cancellation_after_completed_mhi_ac_step_preserves_mhi_guard_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation in `valves_close` commits completed `mhi_ac` with confirm_mono."""
    now_utc = _now_utc(60)
    e = house_config.HOUSE_ENTITIES
    # Keep CV_HEATING active with `valve_badkamer` open so `z1_heat` (step 5)
    # and `mhi_ac` (step 6) complete before `valves_close` (step 7) suspends.
    hass, coord = await _setup_live_coord(
        now_utc,
        entry_id="partial_cancel_mhi_entry",
        cv_running=True,
        extra_open_valves=(e.valve_badkamer,),
        await_backfill=True,
    )
    tick_mono = time.monotonic() + 60.0
    async with _TaskScope() as scope:
        valves_entered, valves_release = asyncio.Event(), scope.event()
        confirm_snapshots: list[tuple[cc.DispatchOutcome, float]] = []
        orig_confirm, orig_call = (
            coord._executor.confirm_dispatch,
            hass.services.async_call,
        )

        def _spy_confirm(
            plan: cc.ActuatorStepPlan,
            report: cc.DispatchReport,
            confirm_mono: float,
        ) -> bool:
            confirm_snapshots.append((report.mhi_ac, confirm_mono))
            return orig_confirm(plan, report, confirm_mono)

        async def _gated_call(
            domain: str,
            service: str,
            service_data: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> Any:
            if (
                domain == "switch"
                and service == "turn_off"
                and e.valve_badkamer in str((service_data or {}).get("entity_id", ""))
            ):
                valves_entered.set()
                await valves_release.wait()
            return await orig_call(domain, service, service_data, **kwargs)

        monkeypatch.setattr(coord._executor, "confirm_dispatch", _spy_confirm)
        monkeypatch.setattr(hass.services, "async_call", _gated_call)

        exec_task = scope.spawn(
            coord.async_run_execution_tick(now_utc=now_utc, mono_now=tick_mono)
        )
        await asyncio.wait_for(valves_entered.wait(), timeout=2.0)

        # Still inside `async_apply` -> post-apply confirm has NOT run yet.
        assert coord._executor.mhi_guard.last_sent_cmd is None
        assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
        assert coord._executor.last_step_plan is not None
        expected_cmd = coord._executor.last_step_plan.mhi_ac_cmd
        assert expected_cmd is not None
        assert expected_cmd.hvac_mode == "heat"

        exec_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(exec_task, timeout=1.0)

    assert len(confirm_snapshots) == 1
    assert confirm_snapshots[0][0] is cc.DispatchOutcome.SUCCEEDED
    assert confirm_snapshots[0][1] >= tick_mono
    assert coord._executor.mhi_guard.last_sent_cmd == expected_cmd
    assert coord._executor.mhi_guard._sent_mono == confirm_snapshots[0][1]
    assert coord.runtime_state.overrides.mhi_last_sent_cmd == expected_cmd
    assert coord.runtime_state.execution.last_z1_target_c == 29
    assert len(coord.runtime_state.execution.eeprom_write_timestamps_24h) > 0


# --- Multi-Rate Interleaving, Plan Coalescing & Planner/Calibration Cancellation ---


@pytest.mark.anyio
async def test_multi_rate_interleaving_keeps_5m_tick_and_ui_edits_responsive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5m twin tick & UI edits run promptly while 1m I/O & 15m planning block."""
    now_utc = _now_utc(300)
    _hass, coord = await _setup_live_coord(now_utc)
    assert coord.watchdog_manager.last_check is not None

    async with _TaskScope() as scope:
        exec_entered, exec_release = _gate_actuator_apply(monkeypatch, coord, scope)
        plan_entered, plan_release, block_plan = scope.thread_gate()
        orig_pipeline = planning_pipeline.run_planning_pipeline
        orig_check_1m = coord.watchdog_manager.check_1m
        watchdog_calls = 0

        def _suspended_pipeline(*args: Any, **kwargs: Any) -> Any:
            block_plan()
            return orig_pipeline(*args, **kwargs)

        def _counted_check_1m(*args: Any, **kwargs: Any) -> Any:
            nonlocal watchdog_calls
            watchdog_calls += 1
            return orig_check_1m(*args, **kwargs)

        monkeypatch.setattr(
            planning_pipeline, "run_planning_pipeline", _suspended_pipeline
        )
        exec_task = scope.spawn(
            coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        )
        await asyncio.wait_for(exec_entered.wait(), timeout=1.0)

        monkeypatch.setattr(coord.watchdog_manager, "check_1m", _counted_check_1m)
        plan_task = scope.spawn(coord.async_run_plan_tick(now_utc=now_utc))
        await _wait_thread(plan_entered)
        assert watchdog_calls == 0
        assert coord._executor.is_running is True
        assert coord._planner.is_running is True

        t0 = time.monotonic()
        await asyncio.wait_for(
            coord._async_on_5m_tick(datetime.fromtimestamp(now_utc + 300, tz=UTC)),
            timeout=1.0,
        )
        await asyncio.wait_for(coord.async_set_comfort_value(42.0), timeout=1.0)
        assert (time.monotonic() - t0) < 1.0
        assert coord.telemetry_store.row_count >= 1
        assert coord.runtime_state.mode.comfort_value_ct_per_c2h == pytest.approx(42.0)

        exec_release.set()
        plan_release.set()
        await asyncio.wait_for(asyncio.gather(exec_task, plan_task), timeout=2.0)


@pytest.mark.anyio
async def test_debounced_plan_coalesces_waiter_preserves_flags_and_skips_timer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Debounced triggers coalesce to one waiter, preserve flags, and skip timers."""
    now_utc = _now_utc(300)
    hass, coord = await _setup_live_coord(
        now_utc,
        entry_id="debounced_waiter_entry",
        active_control=False,
        await_backfill=True,
    )
    hass.created_bg_tasks.clear()

    async with _TaskScope() as scope:
        gates = [(asyncio.Event(), scope.event()), (asyncio.Event(), scope.event())]
        fetch_idx = 0
        bypass_flags: list[bool] = []
        exit_states: list[bool] = []
        plan_cbs: list[Any] = []
        orig_execute = coord._async_execute_plan_session
        orig_debounced = coord._async_run_debounced_plan_tick
        orig_schedule = coord._schedule_timer

        async def _gated_fetch(
            prev: cc.ForecastCacheSnapshot | None, **_kw: Any
        ) -> cc.ForecastCacheSnapshot | None:
            nonlocal fetch_idx
            entered, allow = gates[min(fetch_idx, 1)]
            fetch_idx += 1
            entered.set()
            await allow.wait()
            return prev

        async def _spy_execute(session: Any, **kwargs: Any) -> cc.ControlIntent | None:
            bypass_flags.append(bool(kwargs.get("bypass_hysteresis", False)))
            return await orig_execute(session, **kwargs)

        async def _spy_debounced() -> None:
            await orig_debounced()
            exit_states.append(coord._plan_tick_queued)

        def _spy_schedule(name: str, delay_s: float, on_fire: Any) -> None:
            if name == "plan_debounce":
                plan_cbs.append(on_fire)
            orig_schedule(name, delay_s, on_fire)

        monkeypatch.setattr(
            coord._planner.forecast_fetcher, "async_refresh_cache", _gated_fetch
        )
        monkeypatch.setattr(coord, "_async_execute_plan_session", _spy_execute)
        monkeypatch.setattr(coord, "_async_run_debounced_plan_tick", _spy_debounced)
        monkeypatch.setattr(coord, "_schedule_timer", _spy_schedule)

        coord._schedule_debounced_plan_tick(delay_s=0.0)
        await asyncio.wait_for(gates[0][0].wait(), timeout=1.0)
        assert coord._planner.is_running is True
        assert coord._plan_tick_queued is False

        # Same-turn duplicate callback firing AND repeated triggers spawn one waiter.
        coord._schedule_debounced_plan_tick(delay_s=10.0)
        cancel_debounce(coord)
        plan_cbs[-1]()
        plan_cbs[-1]()
        for _ in range(3):
            coord._schedule_debounced_plan_tick(delay_s=0.0)
        await asyncio.sleep(0)

        debounced_name = f"{const.DOMAIN}_debounced_plan_tick"
        spawned = [t for t in hass.created_bg_tasks if t.get_name() == debounced_name]
        scope.track(*spawned)
        assert len(spawned) == 2
        assert coord._plan_tick_queued is True

        # UI edit & stale first-tick exit while waiter is queued skip extra timers.
        cb_count = len(plan_cbs)
        await coord.async_set_comfort_value(38.0)
        assert len(plan_cbs) == cb_count
        assert "plan_debounce" not in coord._named_unsubs

        coord._planner.invalidate_inputs()
        gates[0][1].set()
        await asyncio.wait_for(gates[1][0].wait(), timeout=2.0)
        assert len(plan_cbs) == cb_count
        assert "plan_debounce" not in coord._named_unsubs
        assert exit_states == [True]
        assert coord._plan_tick_queued is False
        assert bypass_flags == [True, True]

        gates[1][1].set()
        await asyncio.wait_for(asyncio.gather(*spawned), timeout=5.0)

    assert coord._plan_tick_queued is False
    assert coord._planner.is_running is False
    assert coord._planner.last_control_intent is not None


@pytest.mark.anyio
async def test_debounced_plan_reschedules_stale_retry_and_closes_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale edit swaps 2.0s timer to 0.2s retry; non-stale keeps 2.0s; close works."""
    now_utc = _now_utc(300)
    hass, coord = await _setup_live_coord(
        now_utc,
        entry_id="debounced_window_entry",
        active_control=False,
        await_backfill=True,
    )
    hass.created_bg_tasks.clear()

    async with _TaskScope() as scope:
        gates = [(asyncio.Event(), scope.event()), (asyncio.Event(), scope.event())]
        fetch_idx = 0
        plan_cbs: list[tuple[float, Any]] = []
        orig_schedule = coord._schedule_timer

        async def _gated_fetch(
            prev: cc.ForecastCacheSnapshot | None, **_kw: Any
        ) -> cc.ForecastCacheSnapshot | None:
            nonlocal fetch_idx
            entered, allow = gates[min(fetch_idx, 1)]
            fetch_idx += 1
            entered.set()
            await allow.wait()
            return prev

        def _spy_schedule(name: str, delay_s: float, on_fire: Any) -> None:
            if name == "plan_debounce":
                plan_cbs.append((delay_s, on_fire))
            orig_schedule(name, delay_s, on_fire)

        monkeypatch.setattr(
            coord._planner.forecast_fetcher, "async_refresh_cache", _gated_fetch
        )
        monkeypatch.setattr(coord, "_schedule_timer", _spy_schedule)

        coord._schedule_debounced_plan_tick(delay_s=0.0)
        await asyncio.wait_for(gates[0][0].wait(), timeout=1.0)
        debounced_name = f"{const.DOMAIN}_debounced_plan_tick"
        task_1 = next(
            t for t in hass.created_bg_tasks if t.get_name() == debounced_name
        )
        scope.track(task_1)

        # Invalidating edit mid-tick initially schedules a 2.0s debounce timer.
        await coord.async_set_comfort_value(41.0)
        assert coord._plan_tick_queued is False
        assert "plan_debounce" in coord._named_unsubs
        assert plan_cbs[-1][0] == pytest.approx(2.0)
        cb_count_after_edit = len(plan_cbs)

        # Stale task_1 exits and replaces the 2.0s timer with a 0.2s retry timer.
        gates[0][1].set()
        await asyncio.wait_for(task_1, timeout=5.0)
        assert coord._planner.is_running is False
        assert len(plan_cbs) == cb_count_after_edit + 1
        assert plan_cbs[-1][0] == pytest.approx(0.2)
        assert "plan_debounce" in coord._named_unsubs
        cancel_debounce(coord)
        plan_cbs[-1][1]()
        await asyncio.wait_for(gates[1][0].wait(), timeout=1.0)
        spawned = [t for t in hass.created_bg_tasks if t.get_name() == debounced_name]
        scope.track(*spawned)
        assert len(spawned) == 2

        # A non-invalidating mid-run trigger keeps its full 2.0s timer intact.
        coord._schedule_debounced_plan_tick(delay_s=2.0)
        assert coord._plan_tick_queued is False
        assert plan_cbs[-1][0] == pytest.approx(2.0)
        cb_count_non_stale = len(plan_cbs)

        # Release tick 2 and verify the 2.0s debounce timer was not replaced.
        gates[1][1].set()
        await asyncio.wait_for(spawned[1], timeout=5.0)
        assert len(plan_cbs) == cb_count_non_stale
        assert plan_cbs[-1][0] == pytest.approx(2.0)
        assert "plan_debounce" in coord._named_unsubs
        cancel_debounce(coord)

    # Expired session callable cannot be reused outside `async with runner.session()`.
    captured_run: Any = None
    async with coord._planner.session() as run_plan:
        captured_run = run_plan
    ctx = coord._capture_planning_context(now_utc, time.monotonic())
    with pytest.raises(RuntimeError, match="no longer active"):
        await captured_run(ctx)

    # Uncancelled direct plan tick skips capture/fetch/pipeline once closed.
    calls = {"capture": 0, "fetch": 0, "pipeline": 0}
    orig_capture = coord._capture_planning_context
    orig_pipeline = planning_pipeline.run_planning_pipeline

    def _spy_capture(*args: Any, **kwargs: Any) -> Any:
        calls["capture"] += 1
        return orig_capture(*args, **kwargs)

    async def _spy_fetch(
        prev: cc.ForecastCacheSnapshot | None, **_kw: Any
    ) -> cc.ForecastCacheSnapshot | None:
        calls["fetch"] += 1
        return prev

    def _spy_pipeline(*args: Any, **kwargs: Any) -> Any:
        calls["pipeline"] += 1
        return orig_pipeline(*args, **kwargs)

    monkeypatch.setattr(coord, "_capture_planning_context", _spy_capture)
    monkeypatch.setattr(
        coord._planner.forecast_fetcher, "async_refresh_cache", _spy_fetch
    )
    monkeypatch.setattr(planning_pipeline, "run_planning_pipeline", _spy_pipeline)
    runtime_before = coord.runtime_state
    bundle_before = coord._last_bundle

    coord._planner.close()
    assert coord.is_shut_down() is False
    assert coord._planner.is_closed() is True
    assert await coord.async_run_plan_tick(now_utc=now_utc) is None
    assert calls == {"capture": 0, "fetch": 0, "pipeline": 0}
    assert coord.runtime_state == runtime_before
    assert coord._last_bundle == bundle_before


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["fetch", "executor"])
async def test_planning_runner_close_mid_flight_aborts_without_commit(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Calling `close()` without shutdown mid-fetch/executor returns None cleanly."""
    now_utc = _now_utc(300)
    _hass, coord = await _setup_live_coord(
        now_utc,
        entry_id=f"close_mid_{stage}_entry",
        active_control=False,
        await_backfill=True,
    )
    await coord.async_run_plan_tick(now_utc=now_utc)
    prev_plan = coord._planner.last_plan
    prev_horizon = coord._planner.last_horizon
    prev_intent = coord._planner.last_control_intent
    assert prev_plan is not None
    assert prev_horizon is not None
    assert prev_intent is not None

    async with _TaskScope() as scope:
        pipeline_calls = 0
        orig_pipeline = planning_pipeline.run_planning_pipeline
        if stage == "fetch":
            fetch_entered, allow_fetch = _gate_forecast_fetch(monkeypatch, coord, scope)

            def _counted_pipeline(*args: Any, **kwargs: Any) -> Any:
                nonlocal pipeline_calls
                pipeline_calls += 1
                return orig_pipeline(*args, **kwargs)

            monkeypatch.setattr(
                planning_pipeline, "run_planning_pipeline", _counted_pipeline
            )
            plan_task = scope.spawn(coord.async_run_plan_tick(now_utc=now_utc))
            await asyncio.wait_for(fetch_entered.wait(), timeout=1.0)
            coord._planner.close()
            allow_fetch.set()
            result = await asyncio.wait_for(plan_task, timeout=2.0)
            assert pipeline_calls == 0
        else:
            exec_entered, exec_release, block_exec = scope.thread_gate()

            def _gated_pipeline(*args: Any, **kwargs: Any) -> Any:
                nonlocal pipeline_calls
                pipeline_calls += 1
                block_exec()
                return orig_pipeline(*args, **kwargs)

            monkeypatch.setattr(
                planning_pipeline, "run_planning_pipeline", _gated_pipeline
            )
            plan_task = scope.spawn(coord.async_run_plan_tick(now_utc=now_utc))
            await _wait_thread(exec_entered)
            coord._planner.close()
            exec_release.set()
            result = await asyncio.wait_for(plan_task, timeout=5.0)
            assert pipeline_calls == 1

    assert result is None
    assert coord.is_shut_down() is False
    assert coord._planner.is_closed() is True
    assert coord._planner.is_running is False
    assert coord._planner.last_plan is prev_plan
    assert coord._planner.last_horizon is prev_horizon
    assert coord._planner.last_control_intent is prev_intent


@pytest.mark.anyio
async def test_lockout_replan_marker_resets_on_waiter_cancel_and_early_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lockout dedup marker resets on waiter cancel and `hass.is_running=False`."""
    now_utc = _now_utc(300)
    hass, coord = await _setup_live_coord(
        now_utc,
        entry_id="lockout_reset_entry",
        active_control=False,
        await_backfill=True,
    )
    watchdog_res, bundle = coord._read_bundle(now_utc, time.monotonic())
    base_intent = make_control_intent(now_utc)
    zone_intents = dict(base_intent.zone_intents)
    zone_intents[cc.ZoneKey.WK] = replace(
        zone_intents[cc.ZoneKey.WK], kind=cc.ValveIntentKind.STALE_LOCKOUT
    )
    coord._planner.last_control_intent = replace(base_intent, zone_intents=zone_intents)

    assert coord._planner.maybe_schedule_lockout_replan(watchdog_res, bundle) is True
    assert coord._planner.maybe_schedule_lockout_replan(watchdog_res, bundle) is False

    # (a) Waiter cancelled right after task A exits stale (skipping the 0.2s timer).
    async with _TaskScope() as scope:
        fetch_entered, allow_fetch = _gate_forecast_fetch(monkeypatch, coord, scope)
        orig_commit = coord._apply_plan_commit
        plan_b: asyncio.Task[Any] | None = None

        def _spy_commit(delta: Any) -> Any:
            res = orig_commit(delta)
            assert "plan_debounce" not in coord._named_unsubs
            assert plan_b is not None
            plan_b.cancel()
            return res

        monkeypatch.setattr(coord, "_apply_plan_commit", _spy_commit)
        plan_a = scope.spawn(coord.async_run_plan_tick(now_utc=now_utc))
        await asyncio.wait_for(fetch_entered.wait(), timeout=1.0)

        coord._plan_tick_queued = True
        plan_b = scope.spawn(coord._async_run_debounced_plan_tick())
        await _yield_loop()

        coord._planner.invalidate_inputs()
        allow_fetch.set()
        assert await asyncio.wait_for(plan_a, timeout=2.0) is None
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(plan_b, timeout=1.0)
        assert coord._plan_tick_queued is False
        assert "plan_debounce" not in coord._named_unsubs
        assert (
            coord._planner.maybe_schedule_lockout_replan(watchdog_res, bundle) is True
        )

    # (b) Pre-lock early-return when `hass.is_running` is False (marker already set).
    assert coord._planner.maybe_schedule_lockout_replan(watchdog_res, bundle) is False
    hass.is_running = False
    coord._plan_tick_queued = True
    await coord._async_run_debounced_plan_tick()
    assert coord._plan_tick_queued is False
    assert coord._planner.maybe_schedule_lockout_replan(watchdog_res, bundle) is True

    # (c) In-lock early-return when `hass.is_running` turns False while waiting.
    hass.is_running = True
    async with _TaskScope() as scope:
        async with coord._planner.session():
            coord._plan_tick_queued = True
            plan_c = scope.spawn(coord._async_run_debounced_plan_tick())
            await _yield_loop()
            hass.is_running = False
        await asyncio.wait_for(plan_c, timeout=1.0)
    assert coord._plan_tick_queued is False
    assert coord._planner.maybe_schedule_lockout_replan(watchdog_res, bundle) is True


@pytest.mark.anyio
@pytest.mark.parametrize("interruption", ["stale_version", "shutdown", "cancel"])
async def test_plan_tick_interrupted_during_forecast_fetch(
    monkeypatch: pytest.MonkeyPatch, interruption: str
) -> None:
    """Stale version, shutdown, or cancel during forecast fetch skips pipeline."""
    now_utc = _now_utc(300)
    _hass, coord = await _setup_live_coord(now_utc)
    initial_intent = coord._planner.last_control_intent
    assert initial_intent is not None

    async with _TaskScope() as scope:
        pipeline_calls = 0
        orig_pipeline = planning_pipeline.run_planning_pipeline

        def _counted_pipeline(*args: Any, **kwargs: Any) -> Any:
            nonlocal pipeline_calls
            pipeline_calls += 1
            return orig_pipeline(*args, **kwargs)

        monkeypatch.setattr(
            planning_pipeline, "run_planning_pipeline", _counted_pipeline
        )
        fetch_entered, allow_fetch = _gate_forecast_fetch(
            monkeypatch, coord, scope, only_first=(interruption == "cancel")
        )
        plan_task = scope.spawn(coord.async_run_plan_tick(now_utc=now_utc))
        await asyncio.wait_for(fetch_entered.wait(), timeout=1.0)
        assert coord._planner.is_running is True

        if interruption == "cancel":
            plan_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(plan_task, timeout=1.0)
            assert coord._planner.is_running is False
            assert coord._planner.last_control_intent is initial_intent
            assert pipeline_calls == 0

            next_intent = await asyncio.wait_for(
                coord.async_run_plan_tick(now_utc=now_utc),
                timeout=5.0,
            )
            assert next_intent is not None
            assert coord._planner.last_control_intent is next_intent
            assert coord._planner.is_running is False
            return

        shutdown_task: asyncio.Task[Any] | None = None
        if interruption == "stale_version":
            coord._planner.invalidate_inputs()
        else:
            shutdown_task = scope.spawn(coord.async_shutdown())
            await asyncio.sleep(0)
            assert coord.is_shut_down() is True

        allow_fetch.set()
        if shutdown_task is not None:
            plan_res, _ = await asyncio.wait_for(
                asyncio.gather(plan_task, shutdown_task), timeout=2.0
            )
        else:
            plan_res = await asyncio.wait_for(plan_task, timeout=2.0)

    assert plan_res is None
    assert pipeline_calls == 0
    if interruption == "stale_version":
        assert "plan_debounce" in coord._named_unsubs


@pytest.mark.anyio
async def test_manual_calibration_cancellation_releases_lock_and_preserves_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling `async_trigger_manual_calibration()` releases `TwinRuntime._lock`."""
    now_utc = _now_utc(300)
    _hass, coord = await _setup_live_coord(now_utc, await_backfill=True)
    epoch_before = coord.engine.param_epoch

    async with _TaskScope() as scope:
        worker_entered, worker_release, block_worker = scope.thread_gate()

        def _gated_plan(
            _cols: Any,
            ctx: twin_engine.CalibrationContext,
            *_a: Any,
            **_kw: Any,
        ) -> calibration_pipeline.CalibrationRunResult:
            block_worker()
            return calibration_pipeline.CalibrationRunResult(
                plan=twin_engine.CalibrationPlan(
                    param_epoch=ctx.param_epoch,
                    accepted_any=False,
                    accepted_wk=False,
                    accepted_kantoor=False,
                    empty=True,
                    reason="Test stub.",
                ),
                episode_bank=None,
                episode_bank_dict=None,
            )

        monkeypatch.setattr(
            calibration_pipeline,
            "compute_calibration_plan",
            _gated_plan,
        )
        cal_task = scope.spawn(coord.async_trigger_manual_calibration())
        await _wait_thread(worker_entered)
        assert coord._twin._lock.locked() is True

        cal_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(cal_task, timeout=1.0)

        assert coord._twin._lock.locked() is False
        assert coord.engine.param_epoch == epoch_before
        async with coord._twin.maintenance_session():
            assert coord._twin._lock.locked() is True
        assert coord._twin._lock.locked() is False

        worker_release.set()
        follow_up = await asyncio.wait_for(
            coord.async_trigger_manual_calibration(), timeout=5.0
        )
        assert follow_up.get("reason") != "Kalibratie loopt al."


# --- Startup, Partial Failure & Entry Lifecycle ---


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("failure_point", "injected_exc", "expected_type"),
    [
        ("local_config", RuntimeError("local config boom"), RuntimeError),
        ("local_config", asyncio.CancelledError(), asyncio.CancelledError),
        ("runtime_load", RuntimeError("runtime store load failed"), RuntimeError),
        ("platform_setup", RuntimeError("platform setup boom"), RuntimeError),
    ],
)
async def test_partial_startup_failure_preserves_persisted_stores(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    failure_point: str,
    injected_exc: BaseException,
    expected_type: type[BaseException],
) -> None:
    """Partial startup failure or cancellation never overwrites unrestored stores."""
    hass, entry = _make_shared_hass(f"partial_startup_{failure_point}")

    seed_engine = twin_engine.DigitalTwinEngine()
    seed_engine.update_flow_rates({**const.DEFAULT_FLOW_RATES_L_MIN, "wk": 5.5})
    seed_pers, _ = await persistence.BetonBatterijPersistence.async_open_and_load(hass)
    await _save_engine_snapshot(
        seed_pers,
        seed_engine,
        last_ts_utc=_NOW_UTC - 600,
        auto_calibrate=False,
    )
    seed_rt_store, _ = await persistence.RuntimeStateStore.async_open(hass)
    await seed_rt_store.async_persist(
        cc.RuntimePersistenceState(
            active_control=True,
            mode=cc.ModeState(comfort_value_ct_per_c2h=47.0),
        )
    )

    orig_rt_open = persistence.RuntimeStateStore.async_open
    orig_register_hub = device_info.register_hub_device
    hub_calls: list[str] = []

    def _spy_register_hub(hass_arg: Any, entry_arg: Any) -> str | None:
        hub_calls.append(entry_arg.entry_id)
        result: str | None = orig_register_hub(hass_arg, entry_arg)
        return result

    monkeypatch.setattr(device_info, "register_hub_device", _spy_register_hub)

    async def _fail(*_args: Any, **_kwargs: Any) -> Any:
        raise injected_exc

    if failure_point == "local_config":
        monkeypatch.setattr(bootstrap, "_async_load_local_config", _fail)
    elif failure_point == "platform_setup":
        monkeypatch.setattr(
            hass.config_entries, "async_forward_entry_setups", _fail, raising=False
        )
    else:
        monkeypatch.setattr(
            persistence.RuntimeStateStore, "async_open", classmethod(_fail)
        )

    with pytest.raises(expected_type):
        await betonbatterij.async_setup_entry(hass, entry)

    created: list[coord_mod.BetonBatterijCoordinator] = request.getfixturevalue(
        "_tracked_coordinators"
    )

    if failure_point in {"local_config", "runtime_load"}:
        assert created == []
        assert hub_calls == []
    else:
        assert len(created) == 1
        assert hub_calls == [entry.entry_id]
        coord = created[0]
        assert entry.runtime_data is not None
        assert coord.is_shut_down() is True
        assert coord._unsubs == []
        assert coord._named_unsubs == {}
        assert coord._background_tasks == set()
        assert coord._twin.accumulator._unsub is None

    _, reloaded_data = await persistence.BetonBatterijPersistence.async_open_and_load(
        hass
    )
    reloaded_l1 = reloaded_data.state_payload
    assert reloaded_l1 is not None
    assert reloaded_l1["last_ts_utc"] == _NOW_UTC - 600
    assert reloaded_l1["auto_calibrate_enabled"] is False
    # After bootstrap succeeds on `platform_setup`, shutdown flushes the live
    # engine carrying `entry.options` default flows (`5.0`).
    expected_wk_flow = (
        5.5
        if failure_point in {"local_config", "runtime_load"}
        else const.DEFAULT_FLOW_RATES_L_MIN["wk"]
    )
    assert reloaded_l1["engine"]["hydraulics"]["flow_rates_l_min"][
        "wk"
    ] == pytest.approx(expected_wk_flow)

    _, reloaded_rt = await orig_rt_open(hass)
    assert reloaded_rt.active_control is True
    assert reloaded_rt.mode.comfort_value_ct_per_c2h == pytest.approx(47.0)


@pytest.mark.anyio
async def test_startup_restores_engine_off_loop_and_skips_episode_bank_when_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Boot skips `episode_store`; `include_episode_bank=False` never reads it."""
    hass, _entry = _make_shared_hass("offloop_restore_entry")
    seed_engine = twin_engine.DigitalTwinEngine()
    seed_bank = episode_bank_mod.SeasonalEpisodeBank()
    seed_bank._buckets["wk"]["night"].append(
        episode_bank_mod.StoredEpisode(
            zone="wk",
            regime="night",
            start_ts_utc=_NOW_UTC - 7200,
            end_ts_utc=_NOW_UTC - 3600,
            spinup_steps=2,
            window_steps=2,
            quality_score=1.5,
            columns={
                "ts_utc": [_NOW_UTC - 7800 + 300 * i for i in range(4)],
                "flags": [const.FLAG_VALID_WK] * 4,
                "t_air_wk_c": [20.0, 19.9, 19.8, 19.7],
            },
        )
    )
    seed_pers, _ = await persistence.BetonBatterijPersistence.async_open_and_load(hass)
    await _save_engine_snapshot(
        seed_pers,
        seed_engine,
        last_ts_utc=_NOW_UTC - 300,
        episode_bank_override=seed_bank.to_dict(),
    )

    loop_tid, load_tids, ep_loads = threading.get_ident(), [], []
    orig_load = twin_engine.DigitalTwinEngine.from_state_dict
    orig_store_load = Store.async_load

    def _spy_load(
        _cls: type[twin_engine.DigitalTwinEngine],
        /,
        data: Any,
        **kwargs: Any,
    ) -> twin_engine.DigitalTwinEngine:
        load_tids.append(threading.get_ident())
        return orig_load(data, **kwargs)

    async def _spy_store_load(self: Store[Any]) -> Any:
        if self.key == const.STORAGE_KEY_EPISODE_BANK:
            ep_loads.append(1)
        return await orig_store_load(self)

    monkeypatch.setattr(
        twin_engine.DigitalTwinEngine,
        "from_state_dict",
        classmethod(_spy_load),
    )
    monkeypatch.setattr(Store, "async_load", _spy_store_load)
    _hass, _entry, coord = await async_make_coordinator(
        hass,
        entry_id="offloop_restore_entry",
        now_utc=_NOW_UTC,
        seed_house=False,
    )
    await _first_refresh_and_settle(coord)

    assert load_tids
    assert all(tid != loop_tid for tid in load_tids)
    assert ep_loads == []
    assert "episode_bank" not in coord.engine.to_state_dict()

    snapshot = await coord.async_get_telemetry_snapshot(include_episode_bank=False)
    assert snapshot["episode_bank"] is None
    assert snapshot["filters"]["include_episode_bank"] is False
    assert ep_loads == []

    snapshot_full = await coord.async_get_telemetry_snapshot(include_episode_bank=True)
    assert snapshot_full["episode_bank"] is not None
    dec_full = decode_telemetry_snapshot(snapshot_full)
    assert dec_full["episode_bank"] is not None
    restored_bank = episode_bank_mod.SeasonalEpisodeBank.from_dict(
        dec_full["episode_bank"]
    )
    wk_eps = restored_bank.get_episodes("wk")
    assert len(wk_eps) == 1
    assert wk_eps[0].regime == "night"
    assert wk_eps[0].start_ts_utc == _NOW_UTC - 7200
    assert ep_loads == [1]


@pytest.mark.anyio
async def test_corrupt_episode_bank_during_calibration_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Corrupt `episode_bank` logs warning & falls back without touching engine."""
    hass, _entry = _make_shared_hass("corrupt_bank_cal_entry")
    baseline_engine = twin_engine.DigitalTwinEngine()
    baseline_wk = baseline_engine.get_zone_snapshot("wk").params
    modified_c_floor = baseline_wk.c_floor_wh_k * 1.4

    modified = twin_engine.DigitalTwinEngine(
        flow_rates_l_min=dict(baseline_engine.hydraulics.flow_rates_l_min)
    )
    modified._last_ts_utc = _NOW_UTC - 300
    modified._zones["wk"].params = replace(baseline_wk, c_floor_wh_k=modified_c_floor)
    seed_pers, _ = await persistence.BetonBatterijPersistence.async_open_and_load(hass)
    await _save_engine_snapshot(
        seed_pers,
        modified,
        last_ts_utc=_NOW_UTC - 300,
        episode_bank_override={
            "schema_version": 1,
            "max_per_regime": "not-an-int",
            "buckets": {},
        },
    )

    _hass, _entry, coord = await async_make_coordinator(
        hass,
        entry_id="corrupt_bank_cal_entry",
        now_utc=_NOW_UTC,
        seed_house=False,
    )
    await _first_refresh_and_settle(coord)

    # Boot never reads episode_store, so persisted engine parameters remain intact.
    assert coord.engine._last_ts_utc == _NOW_UTC - 300
    assert coord.engine.get_zone_snapshot("wk").params.c_floor_wh_k == pytest.approx(
        modified_c_floor
    )

    cols = _make_synthetic_columns(20)
    rows = [
        {col: cols[col][idx] for col in const.RINGBUFFER_ALL_COLS} for idx in range(20)
    ]
    await hass.async_add_executor_job(coord.telemetry_store.database.append_rows, rows)

    seen_banks: list[episode_bank_mod.SeasonalEpisodeBank | None] = []
    orig_compute = calibration_pipeline.compute_calibration_plan

    def _spy_compute(
        columns: Any,
        context: Any,
        mode: Any = "manual",
        *,
        episode_bank: episode_bank_mod.SeasonalEpisodeBank | None = None,
        inhibit_reason: str | None = None,
    ) -> calibration_pipeline.CalibrationRunResult:
        seen_banks.append(episode_bank)
        return orig_compute(
            columns,
            context,
            mode,
            episode_bank=episode_bank,
            inhibit_reason=inhibit_reason,
        )

    monkeypatch.setattr(calibration_pipeline, "compute_calibration_plan", _spy_compute)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        snap_corrupt = await coord.async_get_telemetry_snapshot(
            include_episode_bank=True
        )
    assert "Failed decoding persisted episode bank" in caplog.text
    dec_corrupt = decode_telemetry_snapshot(snap_corrupt)
    assert dec_corrupt["episode_bank"] is not None
    empty_bank = episode_bank_mod.SeasonalEpisodeBank.from_dict(
        dec_corrupt["episode_bank"]
    )
    assert empty_bank.get_episodes("wk") == []
    assert empty_bank.get_episodes("kantoor") == []

    save_calls_on_corrupt: list[int] = []
    orig_save_bank = coord._twin.persistence.async_save_episode_bank

    async def _spy_save_bank(payload: Mapping[str, Any]) -> None:
        save_calls_on_corrupt.append(1)
        await orig_save_bank(payload)

    monkeypatch.setattr(
        coord._twin.persistence, "async_save_episode_bank", _spy_save_bank
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await coord.async_trigger_manual_calibration()

    assert "Failed decoding persisted episode bank" in caplog.text
    assert save_calls_on_corrupt == []
    assert len(seen_banks) == 1
    assert isinstance(seen_banks[0], episode_bank_mod.SeasonalEpisodeBank)
    assert seen_banks[0].get_episodes("wk") == []
    assert seen_banks[0].get_episodes("kantoor") == []
    assert coord.engine.get_zone_snapshot("wk").params.c_floor_wh_k == pytest.approx(
        modified_c_floor
    )
    assert coord.engine._zones["wk"].params.c_floor_wh_k == pytest.approx(
        modified_c_floor
    )


@pytest.mark.anyio
async def test_concurrent_shutdown_during_async_setup_leaks_no_listeners_or_timers(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Cancelling `async_create()` mid-bootstrap constructs and leaks nothing."""
    hass = FakeHass(use_thread_executor=True)
    seed_house_states(hass, _NOW_UTC)
    entry = make_entry("setup_shutdown_race_entry")
    hub_calls: list[int] = []

    def _register_hub() -> str:
        hub_calls.append(1)
        return "hub_id"

    async with _TaskScope() as scope:
        load_entered, allow_load = asyncio.Event(), scope.event()
        orig_open_and_load = persistence.BetonBatterijPersistence.async_open_and_load

        async def _gated_open_and_load(
            _cls: type[persistence.BetonBatterijPersistence],
            /,
            hass_arg: Any,
            **kwargs: Any,
        ) -> tuple[
            persistence.BetonBatterijPersistence,
            persistence.Layer1LoadedData,
        ]:
            load_entered.set()
            await allow_load.wait()
            return await orig_open_and_load(hass_arg, **kwargs)

        monkeypatch.setattr(
            persistence.BetonBatterijPersistence,
            "async_open_and_load",
            classmethod(_gated_open_and_load),
        )
        create_task = scope.spawn(
            coord_mod.BetonBatterijCoordinator.async_create(
                hass, entry, register_hub_device_cb=_register_hub
            )
        )
        await asyncio.wait_for(load_entered.wait(), timeout=1.0)
        create_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(create_task, timeout=2.0)

    created: list[coord_mod.BetonBatterijCoordinator] = request.getfixturevalue(
        "_tracked_coordinators"
    )
    assert created == []
    assert hub_calls == []
    assert hass.bus.listeners == []
    assert hass.bus.unsub_calls == 0
    assert hass.created_bg_tasks == []


@pytest.mark.anyio
async def test_setup_and_unload_entry_full_lifecycle_persists_active_control() -> None:
    """Full `async_setup_entry` -> toggle `active_control` -> `async_unload_entry`."""
    hass, entry = _make_shared_hass("full_lifecycle_entry")

    assert await betonbatterij.async_setup_entry(hass, entry) is True
    assert isinstance(entry.runtime_data, coord_mod.BetonBatterijCoordinator)
    coord = entry.runtime_data
    assert hass.config_entries.forwarded_platforms == [(entry, betonbatterij.PLATFORMS)]

    await coord.async_set_active_control(enabled=True)
    assert coord.runtime_state.active_control is True

    assert await betonbatterij.async_unload_entry(hass, entry) is True
    assert hass.config_entries.unloaded_platforms == [(entry, betonbatterij.PLATFORMS)]
    assert coord.is_shut_down() is True
    _, reloaded = await persistence.RuntimeStateStore.async_open(hass)
    assert reloaded.active_control


# --- Shutdown Semantics, Draining & External Cancellation ---


@pytest.mark.anyio
@pytest.mark.parametrize("caller_mode", ["single", "concurrent"])
async def test_shutdown_external_cancellation_behavior(
    monkeypatch: pytest.MonkeyPatch, caller_mode: str
) -> None:
    """Cancelled `async_shutdown()` skips flush alone, or lets a 2nd caller flush."""
    hass, coord = await _setup_live_coord(_NOW_UTC, await_backfill=True)
    _set_comfort(coord, 41.0)

    async with _TaskScope() as scope:
        flush_calls, _, _ = _spy_flush(
            monkeypatch, coord, run_orig=(caller_mode == "concurrent")
        )
        super_entered, _ = _spy_super_shutdown(monkeypatch, coord)
        drain_task, _drain_release, _ = await _spawn_pending_drain(coord, scope)

        if caller_mode == "single":
            backfill_task = coord._spawn_background_task(
                scope.event().wait(), f"{const.DOMAIN}_cold_start_backfill"
            )
            assert backfill_task is not None
            scope.track(backfill_task)

        shutdown1 = scope.spawn(coord.async_shutdown())
        await asyncio.wait_for(super_entered.wait(), timeout=1.0)
        await asyncio.sleep(0)
        assert shutdown1.done() is False

        if caller_mode == "single":
            assert drain_task.done() is False
            assert drain_task.cancelling() == 0
            shutdown1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(shutdown1, timeout=1.0)

            assert flush_calls[0] == 0
            assert coord._shutdown_completed is False
            assert coord._background_tasks == set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(drain_task, timeout=1.0)
            assert drain_task.cancelled() is True
        else:
            shutdown2 = scope.spawn(coord.async_shutdown())
            await asyncio.sleep(0)
            assert shutdown2.done() is False

            shutdown1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(shutdown1, timeout=1.0)

            await asyncio.wait_for(shutdown2, timeout=2.0)
            assert flush_calls[0] == 1
            assert coord._shutdown_completed is True
            _, reloaded = await persistence.RuntimeStateStore.async_open(hass)
            assert reloaded.mode.comfort_value_ct_per_c2h == pytest.approx(41.0)


@pytest.mark.anyio
async def test_concurrent_shutdown_calls_wait_until_flush_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent `async_shutdown()` callers both wait for storage flush to finish."""
    _hass, coord = await _setup_live_coord(_NOW_UTC)

    async with _TaskScope() as scope:
        flush_calls, flush_entered, allow_flush = _spy_flush(
            monkeypatch, coord, gate_scope=scope
        )
        assert allow_flush is not None
        shut1 = scope.spawn(coord.async_shutdown())
        await asyncio.wait_for(flush_entered.wait(), timeout=1.0)
        shut2 = scope.spawn(coord.async_shutdown())
        await _yield_loop()
        assert shut1.done() is False
        assert shut2.done() is False

        allow_flush.set()
        await asyncio.wait_for(asyncio.gather(shut1, shut2), timeout=1.0)

    assert flush_calls[0] == 1
    assert coord.is_shut_down() is True


@pytest.mark.anyio
async def test_shutdown_bounds_wait_on_hung_executor_task(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Shutdown times out cleanly and logs a warning on a hung executor worker."""
    _hass, coord = await _setup_live_coord(_NOW_UTC)
    monkeypatch.setattr(coord_mod, "_SHUTDOWN_TASK_TIMEOUT_S", 0.01)

    async with _TaskScope() as scope:
        worker_entered, _worker_release, block_worker = scope.thread_gate()

        async def _uncancellable_wrapper() -> None:
            fut = asyncio.ensure_future(coord.async_run_in_executor(block_worker))
            while not fut.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.shield(fut)

        hung = coord._spawn_background_task(
            _uncancellable_wrapper(), f"{const.DOMAIN}_hung_worker"
        )
        assert hung is not None
        scope.track(hung)
        await _wait_thread(worker_entered)

        with caplog.at_level(logging.WARNING, logger=coord_mod.__name__):
            await asyncio.wait_for(coord.async_shutdown(), timeout=2.0)

        assert coord.is_shut_down() is True
        assert "Timed out waiting" in caplog.text


@pytest.mark.anyio
async def test_shutdown_preserves_drain_followup_and_flushes_on_drain_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Shutdown lets `drain_followup_tick` run, logs failures, and still flushes."""
    _hass, coord = await _setup_live_coord(_NOW_UTC)

    async with _TaskScope() as scope:
        flush_calls, _, _ = _spy_flush(monkeypatch, coord)
        _drain, allow_fail, drain_cancelled = await _spawn_pending_drain(
            coord, scope, fail_exc=RuntimeError("valve error")
        )

        with caplog.at_level(logging.WARNING, logger=coord_mod.__name__):
            shut_task = scope.spawn(coord.async_shutdown())
            await _yield_loop()
            assert shut_task.done() is False
            assert drain_cancelled[0] is False
            allow_fail.set()
            await asyncio.wait_for(shut_task, timeout=2.0)

    assert drain_cancelled[0] is False
    assert flush_calls[0] == 1
    assert coord.is_shut_down() is True
    _assert_single_warning_with_traceback(caplog, "valve error")


@pytest.mark.anyio
async def test_shutdown_waits_for_inflight_runtime_state_save_and_calls_super(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`async_shutdown()` calls `super().async_shutdown()` and waits on `_save_lock`."""
    hass, coord = await _setup_live_coord(_NOW_UTC)

    async with _TaskScope() as scope:
        save_entered, allow_save = asyncio.Event(), scope.event()
        save_cancelled, first_call = False, True
        orig_store_save = coord.runtime_store.store.async_save

        async def _gated_store_save(data: dict[str, Any]) -> None:
            nonlocal first_call, save_cancelled
            if first_call:
                first_call = False
                save_entered.set()
                try:
                    await allow_save.wait()
                except asyncio.CancelledError:
                    save_cancelled = True
                    raise
            await orig_store_save(data)

        monkeypatch.setattr(coord.runtime_store.store, "async_save", _gated_store_save)
        super_entered, super_calls = _spy_super_shutdown(monkeypatch, coord)

        _set_comfort(coord, 49.0)
        save_task = scope.spawn(coord.async_persist_runtime_state())
        await asyncio.wait_for(save_entered.wait(), timeout=1.0)

        shutdown_task = scope.spawn(coord.async_shutdown())
        await asyncio.wait_for(super_entered.wait(), timeout=1.0)
        await asyncio.sleep(0)
        assert shutdown_task.done() is False
        assert save_task.done() is False
        assert save_task.cancelled() is False
        assert save_cancelled is False

        allow_save.set()
        await asyncio.wait_for(asyncio.gather(save_task, shutdown_task), timeout=2.0)

    assert super_calls == [coord]
    assert save_cancelled is False
    assert save_task.cancelled() is False
    assert coord.is_shut_down() is True
    _, reloaded = await persistence.RuntimeStateStore.async_open(hass)
    assert reloaded.mode.comfort_value_ct_per_c2h == pytest.approx(49.0)


# --- Concurrent CSV Export, Epoch Monotonicity, Replay Parity & Background Tasks ---


def _tmp_files(directory: Path) -> list[Path]:
    """Return any `.tmp` leftover files inside `directory`."""
    return [p for p in directory.iterdir() if p.suffix == ".tmp" or ".tmp" in p.name]


def _verify_export_artifacts(
    csv_path: Path, json_path: Path, export_dir: Path, *, expected_rows: int
) -> None:
    """Validate exported CSV/JSON contents and ensure no `.tmp` files remain."""
    assert csv_path.is_file()
    assert json_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        assert tuple(reader.fieldnames or ()) == telemetry_export.CSV_EXPORT_COLUMNS
        assert len(list(reader)) == expected_rows
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert {"wk", "kantoor"} <= set(report.get("zones", ()))
    assert _tmp_files(export_dir) == []


@pytest.mark.anyio
async def test_concurrent_csv_exports_produce_valid_files_without_tmp_leftovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent CSV exports serialize under `export_lock` and clean `.tmp` files."""
    now_utc = _now_utc(300)
    _hass, coord = await _setup_live_coord(now_utc)
    await coord.hass.async_add_executor_job(
        coord.telemetry_store.database.append_rows,
        [make_ringbuffer_row(now_utc - (3 - idx) * 300, idx=idx) for idx in range(3)],
    )

    async with _TaskScope() as scope:
        first_entered, allow_first, block_first = scope.thread_gate()
        state_lock = threading.Lock()
        in_flight = max_in_flight = call_count = 0
        orig_export_sync = maintenance._export_from_snapshot_sync

        def _gated_export_sync(*args: Any, **kwargs: Any) -> tuple[str, str]:
            nonlocal in_flight, max_in_flight, call_count
            with state_lock:
                call_count += 1
                my_call = call_count
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                if my_call == 1:
                    block_first()
                return orig_export_sync(*args, **kwargs)
            finally:
                with state_lock:
                    in_flight -= 1

        monkeypatch.setattr(
            maintenance, "_export_from_snapshot_sync", _gated_export_sync
        )
        exp1 = scope.spawn(coord.async_trigger_export_csv(export_dir=str(tmp_path)))
        await _wait_thread(first_entered)

        exp2 = scope.spawn(coord.async_trigger_export_csv(export_dir=str(tmp_path)))
        await _yield_loop()
        assert coord._maintenance._export_lock.locked() is True
        assert exp2.done() is False
        assert max_in_flight == 1

        allow_first.set()
        res1, res2 = await asyncio.wait_for(asyncio.gather(exp1, exp2), timeout=5.0)

    assert max_in_flight == 1
    assert res1 == res2
    _verify_export_artifacts(Path(res1[0]), Path(res1[1]), tmp_path, expected_rows=3)

    # Failed os.replace unlinks temporary `.tmp` file cleanly.
    monkeypatch.setattr(maintenance, "_export_from_snapshot_sync", orig_export_sync)

    def _boom_replace(_src: Any, _dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom_replace)
    fail_dir = tmp_path / "fail_export"
    with pytest.raises(OSError, match="simulated replace failure"):
        await coord.async_trigger_export_csv(export_dir=str(fail_dir))
    assert _tmp_files(fail_dir) == []


def test_export_from_snapshot_sync_lazy_14d_eval_branches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`_export_from_snapshot_sync()` refreshes 14d eval only when due and missing."""
    empty_metric = contracts.RegimeHindcastMetrics(
        "overall_6h", 72, 0, None, None, None, None, None, None, None
    )
    rep_wk = contracts.ZoneEvaluationReport("wk", 1000, empty_metric, {})
    rep_kt = contracts.ZoneEvaluationReport("kantoor", 1000, empty_metric, {})

    refresh_calls: list[int] = []

    def _stub_refresh(
        eng: twin_engine.DigitalTwinEngine,
        _cols: Mapping[str, Any],
    ) -> dict[contracts.ZoneId, contracts.ZoneEvaluationReport]:
        refresh_calls.append(1)
        eng.apply_14d_evaluation_reports(rep_wk, rep_kt)
        return {"wk": rep_wk, "kantoor": rep_kt}

    monkeypatch.setattr(calibration_pipeline, "refresh_14d_evaluation", _stub_refresh)

    long_cols = _make_synthetic_columns(calibration_eval.SPINUP_48H_STEPS)
    short_cols = _make_synthetic_columns(calibration_eval.SPINUP_48H_STEPS - 1)
    flows = dict(const.DEFAULT_FLOW_RATES_L_MIN)

    # 1. >= SPINUP_48H_STEPS with one zone missing -> refreshes isolated copy only.
    live_partial = twin_engine.DigitalTwinEngine()
    live_partial._zones["wk"].eval_report = rep_wk
    maintenance._export_from_snapshot_sync(
        str(tmp_path / "partial"),
        long_cols,
        live_partial.to_state_dict(),
        flows,
        52.0,
        5.0,
        None,
    )
    assert len(refresh_calls) == 1
    assert live_partial.get_zone_eval_report("kantoor") is None

    # 2. >= SPINUP_48H_STEPS with both zones already present -> skips refresh.
    live_full = twin_engine.DigitalTwinEngine()
    live_full.apply_14d_evaluation_reports(rep_wk, rep_kt)
    maintenance._export_from_snapshot_sync(
        str(tmp_path / "full"),
        long_cols,
        live_full.to_state_dict(),
        flows,
        52.0,
        5.0,
        None,
    )
    assert len(refresh_calls) == 1

    # 3. < SPINUP_48H_STEPS with both zones missing -> skips refresh.
    live_empty = twin_engine.DigitalTwinEngine()
    maintenance._export_from_snapshot_sync(
        str(tmp_path / "short"),
        short_cols,
        live_empty.to_state_dict(),
        flows,
        52.0,
        5.0,
        None,
    )
    assert len(refresh_calls) == 1


@pytest.mark.anyio
async def test_replace_engine_preserves_strictly_monotonic_param_epoch() -> None:
    """`finalize_backfill_swap()` preserves strictly monotonic `param_epoch`."""
    _hass, _entry, coord = make_coordinator(entry_id="replace_epoch_entry")
    for step in range(5):
        coord.engine.update_flow_rates(
            {**coord.flow_rates_l_min, "wk": 4.5 + 0.1 * step}
        )
    old_epoch = coord.engine.param_epoch
    assert old_epoch >= 5

    fresh = twin_engine.DigitalTwinEngine.from_state_dict(
        None, min_param_epoch=old_epoch
    )
    assert fresh.param_epoch > old_epoch
    async with coord._twin.maintenance_session() as twin_session:
        twin_session.finalize_backfill_swap(
            fresh,
            backfilled_rows=1,
            latest_ts_utc=1_768_003_200,
            latest_row={"ts_utc": 1_768_003_200},
        )
    assert coord.engine is fresh
    assert coord.engine.param_epoch > old_epoch
    assert (
        coord.engine.capture_planning_snapshot().param_epoch == coord.engine.param_epoch
    )

    prev_epoch = coord.engine.param_epoch
    lower = twin_engine.DigitalTwinEngine()
    lower.update_flow_rates({**coord.flow_rates_l_min, "wk": 5.2})
    lower.update_flow_rates({**coord.flow_rates_l_min, "wk": 5.3})
    assert lower.param_epoch == 2
    async with coord._twin.maintenance_session() as twin_session:
        with pytest.raises(ValueError, match="param_epoch"):
            twin_session.finalize_backfill_swap(
                lower,
                backfilled_rows=1,
                latest_ts_utc=1_768_003_500,
                latest_row={"ts_utc": 1_768_003_500},
            )
    assert coord.engine is fresh
    assert coord.engine.param_epoch == prev_epoch


@pytest.mark.anyio
async def test_twin_maintenance_session_rejects_reuse_after_exit() -> None:
    """`TwinMaintenanceSession` rejects calls after exiting its context manager."""
    _hass, _entry, coord = make_coordinator(entry_id="twin_session_reuse")
    async with coord._twin.maintenance_session() as twin_session:
        pass

    candidate = twin_engine.DigitalTwinEngine()
    with pytest.raises(RuntimeError, match="no longer active"):
        twin_session.finalize_backfill_swap(
            candidate,
            backfilled_rows=1,
            latest_ts_utc=1_768_003_200,
            latest_row={"ts_utc": 1_768_003_200},
        )


@pytest.mark.anyio
async def test_async_shutdown_marks_twin_closing_before_lock_and_flushes_layer1(
    tmp_path: Path,
) -> None:
    """`async_shutdown()` marks closing before `_shutdown_lock` and still flushes."""
    t0 = 1_768_003_200
    hass = FakeHass(tmp_path=tmp_path, use_thread_executor=True)
    _hass, _entry, coord = await async_make_coordinator(
        hass,
        entry_id="shutdown_fix_c",
        seed_house=True,
        start_runtime=False,
    )
    coord._twin.start_accumulator()
    coord._twin.set_auto_calibrate(enabled=False)
    await coord._async_on_5m_tick(datetime.fromtimestamp(t0, tz=UTC))

    async with _TaskScope() as scope:
        async with coord._shutdown_lock:
            shutdown_task = scope.spawn(coord.async_shutdown())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert coord._twin.is_closed() is True
            assert shutdown_task.done() is False
        await asyncio.wait_for(shutdown_task, timeout=2.0)

    assert coord._twin.is_closed() is True
    assert (
        await coord._twin.async_run_5m_tick(
            datetime.fromtimestamp(t0 + const.DT_STEP_S, tz=UTC),
            is_summer_mode=False,
        )
        is None
    )
    state_payload = await coord._twin.persistence.state_store.async_load()
    assert isinstance(state_payload, dict)
    assert state_payload["auto_calibrate_enabled"] is False
    assert state_payload["last_ts_utc"] == t0
    assert isinstance(state_payload["engine"], dict)
    assert state_payload["engine"]


@pytest.mark.anyio
async def test_async_create_cancelled_mid_engine_restore_preserves_stores(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Cancelling `async_create()` mid-restore creates nothing and keeps stores."""
    t0 = 1_768_003_200
    hass, entry = _make_shared_hass("restore_cancel_entry")
    seed_engine = twin_engine.DigitalTwinEngine()
    seed_engine.update_flow_rates({**const.DEFAULT_FLOW_RATES_L_MIN, "wk": 5.5})
    seed_pers, _ = await persistence.BetonBatterijPersistence.async_open_and_load(hass)
    await _save_engine_snapshot(
        seed_pers,
        seed_engine,
        last_ts_utc=t0,
        auto_calibrate=False,
    )
    orig_restore = bootstrap._restore_engine_state_sync
    hub_calls: list[int] = []

    def _register_hub() -> str:
        hub_calls.append(1)
        return "hub_id"

    async with _TaskScope() as scope:
        worker_entered, worker_release, block_worker = scope.thread_gate()

        def _gated_restore(
            *args: Any,
            **kwargs: Any,
        ) -> twin_engine.DigitalTwinEngine:
            block_worker()
            return orig_restore(*args, **kwargs)

        monkeypatch.setattr(bootstrap, "_restore_engine_state_sync", _gated_restore)
        create_task = scope.spawn(
            coord_mod.BetonBatterijCoordinator.async_create(
                hass, entry, register_hub_device_cb=_register_hub
            )
        )
        await _wait_thread(worker_entered)
        create_task.cancel()
        worker_release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(create_task, timeout=2.0)

    created: list[coord_mod.BetonBatterijCoordinator] = request.getfixturevalue(
        "_tracked_coordinators"
    )
    assert created == []
    assert hub_calls == []
    _, reloaded_data = await persistence.BetonBatterijPersistence.async_open_and_load(
        hass
    )
    reloaded_l1 = reloaded_data.state_payload
    assert isinstance(reloaded_l1, dict)
    assert reloaded_l1["last_ts_utc"] == t0
    assert reloaded_l1["auto_calibrate_enabled"] is False
    assert reloaded_l1["engine"]["hydraulics"]["flow_rates_l_min"][
        "wk"
    ] == pytest.approx(5.5)


@pytest.mark.anyio
async def test_bootstrap_restore_override_and_reload_waits_for_maintenance() -> None:
    """Bootstrap keeps options flow override; reload waits for `maintenance_session`."""
    t0 = 1_768_003_200
    hass, _entry = _make_shared_hass("restore_reload_live")
    seed_engine = twin_engine.DigitalTwinEngine()
    seed_pers, _ = await persistence.BetonBatterijPersistence.async_open_and_load(hass)
    await _save_engine_snapshot(
        seed_pers,
        seed_engine,
        last_ts_utc=t0,
    )

    _hass, _entry, coord = await async_make_coordinator(
        hass,
        entry_id="restore_reload_live",
        options={const.FLOW_OPTION_KEYS["wk"]: 7.2},
        seed_house=False,
    )
    assert coord.engine.param_epoch > 0
    assert coord.flow_rates_l_min["wk"] == pytest.approx(7.2)
    assert coord.engine.hydraulics.flow_rates_l_min["wk"] == pytest.approx(7.2)

    epoch_before_reload = coord.engine.param_epoch
    async with _TaskScope() as scope:
        async with coord._twin.maintenance_session():
            reload_task = scope.spawn(
                coord.async_reload_options({const.FLOW_OPTION_KEYS["wk"]: 8.4})
            )
            await _yield_loop()
            assert reload_task.done() is False
        await asyncio.wait_for(reload_task, timeout=2.0)

    assert coord.engine.param_epoch > epoch_before_reload
    assert coord.flow_rates_l_min["wk"] == pytest.approx(8.4)
    assert coord.engine.hydraulics.flow_rates_l_min["wk"] == pytest.approx(8.4)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("injected_exc", "expected_type", "expect_chained_storage_err"),
    [
        (TelemetryStorageError("db corrupt"), ConfigEntryNotReady, True),
        (RuntimeError("unexpected load boom"), RuntimeError, False),
        (asyncio.CancelledError(), asyncio.CancelledError, False),
    ],
)
async def test_async_create_translates_telemetry_storage_error_only(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    injected_exc: BaseException,
    expected_type: type[BaseException],
    *,
    expect_chained_storage_err: bool,
) -> None:
    """Only `TelemetryStorageError` becomes `ConfigEntryNotReady` during bootstrap."""
    hass = FakeHass(use_thread_executor=True)
    seed_house_states(hass, _NOW_UTC)
    entry = make_entry("bootstrap_error_translation")
    hub_calls: list[int] = []

    def _register_hub() -> str:
        hub_calls.append(1)
        return "hub_id"

    async def _fail_open_and_load(
        _cls: type[persistence.BetonBatterijPersistence],
        /,
        _hass_arg: Any,
        **_kwargs: Any,
    ) -> tuple[
        persistence.BetonBatterijPersistence,
        persistence.Layer1LoadedData,
    ]:
        raise injected_exc

    monkeypatch.setattr(
        persistence.BetonBatterijPersistence,
        "async_open_and_load",
        classmethod(_fail_open_and_load),
    )
    with pytest.raises(expected_type) as exc_info:
        await coord_mod.BetonBatterijCoordinator.async_create(
            hass, entry, register_hub_device_cb=_register_hub
        )

    if expect_chained_storage_err:
        assert exc_info.value.__cause__ is injected_exc
    created: list[coord_mod.BetonBatterijCoordinator] = request.getfixturevalue(
        "_tracked_coordinators"
    )
    assert created == []
    assert hub_calls == []


@pytest.mark.anyio
async def test_async_create_start_runtime_failure_shuts_down_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """A failure midway through `_start_runtime()` shuts down without leaking."""
    hass = FakeHass(use_thread_executor=True)
    seed_house_states(hass, _NOW_UTC)
    entry = make_entry("start_runtime_fail")
    orig_register = coord_mod.BetonBatterijCoordinator._register_listeners_and_timers

    def _fail_after_register(self: coord_mod.BetonBatterijCoordinator) -> None:
        orig_register(self)
        raise RuntimeError("register failed")

    monkeypatch.setattr(
        coord_mod.BetonBatterijCoordinator,
        "_register_listeners_and_timers",
        _fail_after_register,
    )
    with pytest.raises(RuntimeError, match="register failed"):
        await coord_mod.BetonBatterijCoordinator.async_create(
            hass, entry, start_runtime=True
        )

    created: list[coord_mod.BetonBatterijCoordinator] = request.getfixturevalue(
        "_tracked_coordinators"
    )
    assert len(created) == 1
    coord = created[0]
    assert coord._runtime_started is False
    assert coord.is_shut_down() is True
    assert coord._shutdown_completed is True
    assert coord._unsubs == []
    assert coord._named_unsubs == {}
    assert coord._background_tasks == set()
    assert coord._twin.accumulator._unsub is None
    assert len(hass.bus.listeners) >= 1
    assert hass.bus.unsub_calls == len(hass.bus.listeners)
    assert all(task.done() for task in hass.created_bg_tasks)


@pytest.mark.anyio
async def test_async_create_mid_timer_registration_failure_unsubs_prior_timers(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """A failure on a later timer registration cleans up earlier timer unsubs."""
    hass = FakeHass(use_thread_executor=True)
    seed_house_states(hass, _NOW_UTC)
    entry = make_entry("mid_timer_fail")
    unsub_calls: list[str] = []
    utc_count = 0
    local_count = 0
    orig_utc = async_track_utc_time_change
    orig_local = async_track_time_change

    def _track_utc(*args: Any, **kwargs: Any) -> Any:
        nonlocal utc_count
        label = f"utc_{utc_count}"
        utc_count += 1
        real_unsub = orig_utc(*args, **kwargs)

        def _unsub() -> None:
            unsub_calls.append(label)
            real_unsub()

        return _unsub

    def _track_local_fail_second(*args: Any, **kwargs: Any) -> Any:
        nonlocal local_count
        if local_count == 1:
            raise RuntimeError("time_change failed")
        label = f"local_{local_count}"
        local_count += 1
        real_unsub = orig_local(*args, **kwargs)

        def _unsub() -> None:
            unsub_calls.append(label)
            real_unsub()

        return _unsub

    monkeypatch.setattr(coord_mod, "async_track_utc_time_change", _track_utc)
    monkeypatch.setattr(coord_mod, "async_track_time_change", _track_local_fail_second)

    with pytest.raises(RuntimeError, match="time_change failed"):
        await coord_mod.BetonBatterijCoordinator.async_create(
            hass, entry, start_runtime=True
        )

    created: list[coord_mod.BetonBatterijCoordinator] = request.getfixturevalue(
        "_tracked_coordinators"
    )
    assert len(created) == 1
    coord = created[0]
    assert unsub_calls == ["local_0", "utc_2", "utc_1", "utc_0"]
    assert coord._runtime_started is False
    assert coord.is_shut_down() is True
    assert coord._shutdown_completed is True
    assert coord._unsubs == []
    assert coord._named_unsubs == {}
    assert coord._background_tasks == set()
    assert coord._twin.accumulator._unsub is None
    assert hass.bus.unsub_calls == len(hass.bus.listeners)
    assert all(task.done() for task in hass.created_bg_tasks)


@pytest.mark.anyio
async def test_async_create_without_start_runtime_skips_live_wiring_and_replan() -> (
    None
):
    """`start_runtime=False` loads state without timers, listeners, or replans."""
    hass, _entry, coord = await async_make_coordinator(
        entry_id="no_start_runtime",
        now_utc=_NOW_UTC,
        seed_house=True,
        start_runtime=False,
    )
    assert coord._runtime_started is False
    assert coord._unsubs == []
    assert coord._named_unsubs == {}
    assert coord._background_tasks == set()
    assert coord._twin.accumulator._unsub is None
    assert hass.bus.listeners == []

    coord.publish_fit_update(replan=True)
    assert coord.fit_sensor_generation == 1
    assert "plan_debounce" not in coord._named_unsubs
    assert coord._named_unsubs == {}


def test_sync_unstarted_coordinator_skips_replan_without_event_loop() -> None:
    """Unstarted sync coordinator skips debounce scheduling with no event loop."""
    _hass, _entry, coord = make_coordinator(
        entry_id="sync_no_loop",
        now_utc=_NOW_UTC,
        seed_house=True,
        use_thread_executor=False,
    )
    assert coord._runtime_started is False

    coord.publish_fit_update(replan=True)
    coord._mark_ui_changed()
    assert coord.fit_sensor_generation == 1
    assert "plan_debounce" not in coord._named_unsubs


def test_twin_runtime_default_engine_receives_pv_geometry(tmp_path: Path) -> None:
    """`TwinRuntime` forwards entity PV geometry to its default engine."""
    hass = FakeHass(tmp_path=tmp_path, use_thread_executor=False)
    entities = replace(
        house_config.HOUSE_ENTITIES,
        pv_forecast_peak_kwp=6.4,
        pv_forecast_tilt_deg=32.0,
        pv_forecast_azimuth_deg=195.0,
    )
    db, _ = TelemetryDatabase.open(tmp_path / "telemetry.db")
    twin_persistence = persistence.BetonBatterijPersistence(
        telemetry_store=HATelemetryStore(hass, db),
        state_store=Store(
            hass,
            const.STORAGE_VERSION,
            const.STORAGE_KEY_STATE,
            atomic_writes=True,
            serialize_in_event_loop=False,
        ),
        episode_store=Store(
            hass,
            const.STORAGE_VERSION,
            const.STORAGE_KEY_EPISODE_BANK,
            atomic_writes=True,
            serialize_in_event_loop=False,
        ),
    )
    twin = twin_runtime.TwinRuntime(
        hass,
        flow_rates_l_min=const.DEFAULT_FLOW_RATES_L_MIN,
        latitude_deg=52.0,
        longitude_deg=5.0,
        entities=entities,
        deps=twin_runtime.TwinRuntimeDeps(persistence=twin_persistence),
    )
    assert twin.engine.pv_peak_kwp == pytest.approx(6.4)
    assert twin.engine.pv_tilt_deg == pytest.approx(32.0)
    assert twin.engine.pv_azimuth_deg == pytest.approx(195.0)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("system_mode", "floor_cool", "expected_summer"),
    [
        (cc.SystemMode.SLIM, False, False),
        (cc.SystemMode.ZOMER, False, True),
        (cc.SystemMode.SLIM, True, True),
    ],
)
async def test_5m_tick_sets_flag_summer_for_summer_mode_or_floor_cooling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    system_mode: cc.SystemMode,
    *,
    floor_cool: bool,
    expected_summer: bool,
) -> None:
    """`FLAG_SUMMER` is set iff `SystemMode.ZOMER` or `FLAG_FLOOR_COOL` is active."""
    t0 = 1_768_003_200
    hass = FakeHass(tmp_path=tmp_path, use_thread_executor=True)
    _hass, _entry, coord = await async_make_coordinator(
        hass,
        entry_id=f"flag_summer_{system_mode.value}_{floor_cool}",
        seed_house=True,
        start_runtime=False,
    )
    coord._twin.start_accumulator()
    coord._replace_mode(replace(coord.runtime_state.mode, system_mode=system_mode))

    if floor_cool:
        orig_close = coord._twin.accumulator.close_window

        def _close_with_floor_cool(*args: Any, **kwargs: Any) -> Any:
            closed = orig_close(*args, **kwargs)
            closed.raw_row["flags"] = (
                int(closed.raw_row["flags"]) | const.FLAG_FLOOR_COOL
            )
            return closed

        monkeypatch.setattr(
            coord._twin.accumulator, "close_window", _close_with_floor_cool
        )

    await coord._async_on_5m_tick(datetime.fromtimestamp(t0, tz=UTC))
    cols = await hass.async_add_executor_job(
        coord.telemetry_store.database.get_columns, 5
    )
    assert bool(int(cols["flags"][0]) & const.FLAG_SUMMER) is expected_summer
    await coord.async_shutdown()


def _make_synthetic_columns(
    n_rows: int, *, start_ts_utc: int = 1_768_003_200
) -> dict[str, list[float | int]]:
    """Build a short multi-step synthetic columnar dataset for replay parity tests."""
    cols: dict[str, list[float | int]] = {col: [] for col in const.RINGBUFFER_ALL_COLS}
    room_temps = {
        "t_air_slaapkamer_c": 18.0,
        "t_air_badkamer_c": 18.5,
        "t_air_werkkamer_1e_c": 18.2,
        "t_air_kamer_1e_midden_c": 18.0,
        "t_air_kamer_1e_zuid_c": 18.0,
        "t_air_badkamer_boven_c": 18.0,
        "t_air_logeerkamer_c": 17.5,
    }
    heating = {
        "u_pump_sec": 1.0,
        "u_eff_bg": 1.0,
        "u_eff_kantoor": 1.0,
        "f_comp_hz": 20.0,
        "v_prim_l_min": 14.0,
        "p_prim_th_w": 3200.0,
        "t_buf_top_start_c": 32.0,
        "t_buf_top_end_c": 32.0,
        "t_buf_bot_start_c": 29.0,
        "t_buf_bot_end_c": 29.0,
    }
    for idx in range(n_rows):
        row = make_ringbuffer_row(start_ts_utc + idx * const.DT_STEP_S, idx=idx)
        # Include a flat ZHA quantization plateau on the final catch-up row.
        temp_idx = idx - 1 if idx == n_rows - 1 else idx
        t_out = 4.5 + 0.05 * idx
        row.update(
            room_temps,
            t_air_wk_c=19.6 + 0.015 * temp_idx,
            t_air_kantoor_c=18.8 + 0.01 * temp_idx,
            t_out_dak_c=t_out,
            t_out_hm_c=t_out,
            p_prim_th_w=0.0,
        )
        if 4 <= idx < n_rows - 4:
            row["flags"] = int(row["flags"]) | const.FLAG_PUMP_SEC_ON
            row.update(heating)
        for col in const.RINGBUFFER_ALL_COLS:
            cols[col].append(row[col])
    return cols


def test_replay_48h_catchup_parity_and_calibration_episode_bank_prewarm() -> None:
    """Split 48h replay + catch-up matches full replay; calibration pre-warms bank."""
    n_rows = 20
    full_cols = _make_synthetic_columns(n_rows)
    prefix_cols = {col: seq[: n_rows - 2] for col, seq in full_cols.items()}

    engine_ref, engine_split = (
        twin_engine.DigitalTwinEngine(),
        twin_engine.DigitalTwinEngine(),
    )
    calibration_pipeline.replay_48h_from_columns(engine_ref, full_cols)
    replay = calibration_pipeline.compute_48h_replay(
        prefix_cols, engine_split.capture_calibration_context()
    )
    assert replay is not None
    engine_split.apply_48h_replay(replay, catchup_columns=full_cols)

    def _state_vec(snap: Any) -> tuple[float, float, float, float]:
        s = snap.state
        return (s.t_air_c, s.t_floor_c, s.d_est_w, snap.t_surface_est_c)

    assert engine_split._last_ts_utc == engine_ref._last_ts_utc
    for zone in ("wk", "kantoor"):
        ref = engine_ref.get_zone_snapshot(zone)
        split = engine_split.get_zone_snapshot(zone)
        assert split.ts_utc == ref.ts_utc
        assert _state_vec(split) == pytest.approx(_state_vec(ref), abs=1e-6)

    run_result = calibration_pipeline.compute_calibration_plan(
        full_cols, engine_split.capture_calibration_context(), mode="manual"
    )
    assert run_result.plan.empty is False
    assert run_result.episode_bank is not None
    assert run_result.episode_bank_dict is not None
    assert run_result.episode_bank._cached_dict is not None


@pytest.mark.anyio
async def test_calibration_offloop_bank_save_outside_lock_and_single_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bank pre-warms off-loop, saves outside lock, and skips overlapping runs."""
    hass, coord = await _setup_live_coord(
        _NOW_UTC,
        entry_id="cal_single_flight_entry",
        active_control=False,
        await_backfill=True,
    )
    cols = _make_synthetic_columns(20)
    rows = [
        {col: cols[col][idx] for col in const.RINGBUFFER_ALL_COLS} for idx in range(20)
    ]
    await hass.async_add_executor_job(coord.telemetry_store.database.append_rows, rows)

    loop_tid = threading.get_ident()
    compute_records: list[tuple[int, bool, bool]] = []
    save_lock_states: list[bool] = []
    orig_compute = calibration_pipeline.compute_calibration_plan
    orig_save_bank = coord._twin.persistence.async_save_episode_bank
    orig_store_load = coord._twin.persistence.episode_store.async_load
    episode_load_calls: list[int] = []

    async def _spy_store_load() -> Any:
        episode_load_calls.append(1)
        return await orig_store_load()

    def _spy_compute(
        columns: Any,
        context: Any,
        mode: Any = "manual",
        *,
        episode_bank: episode_bank_mod.SeasonalEpisodeBank | None = None,
        inhibit_reason: str | None = None,
    ) -> calibration_pipeline.CalibrationRunResult:
        res = orig_compute(
            columns,
            context,
            mode,
            episode_bank=episode_bank,
            inhibit_reason=inhibit_reason,
        )
        compute_records.append(
            (
                threading.get_ident(),
                res.episode_bank_dict is not None,
                res.episode_bank is not None
                and res.episode_bank._cached_dict is not None,
            )
        )
        return res

    async with _TaskScope() as scope:
        save_entered, allow_save = asyncio.Event(), scope.event()

        async def _gated_save_bank(payload: Mapping[str, Any]) -> None:
            save_lock_states.append(coord._twin._lock.locked())
            if len(save_lock_states) == 1:
                save_entered.set()
                await allow_save.wait()
            await orig_save_bank(payload)

        monkeypatch.setattr(
            calibration_pipeline, "compute_calibration_plan", _spy_compute
        )
        monkeypatch.setattr(
            coord._twin.persistence, "async_save_episode_bank", _gated_save_bank
        )
        monkeypatch.setattr(
            coord._twin.persistence.episode_store, "async_load", _spy_store_load
        )

        cal1_task = scope.spawn(coord.async_trigger_manual_calibration())
        await asyncio.wait_for(save_entered.wait(), timeout=5.0)
        assert coord._twin._lock.locked() is False
        assert len(episode_load_calls) == 1

        cal2_outcome = await coord.async_trigger_manual_calibration()
        assert cal2_outcome["accepted_wk"] is False
        assert cal2_outcome["accepted_kantoor"] is False
        assert cal2_outcome["reason"] == "Kalibratie loopt al."
        assert len(episode_load_calls) == 1

        allow_save.set()
        await asyncio.wait_for(cal1_task, timeout=5.0)

        # Single-flight flag resets after completion so a later run proceeds.
        cal3_outcome = await asyncio.wait_for(
            coord.async_trigger_manual_calibration(),
            timeout=5.0,
        )
        assert cal3_outcome.get("reason") != "Kalibratie loopt al."
        assert len(episode_load_calls) == 2

    assert len(compute_records) == 2
    assert all(tid != loop_tid for tid, _, _ in compute_records)
    assert all(has_dict and has_cache for _, has_dict, has_cache in compute_records)
    assert save_lock_states == [False, False]


@pytest.mark.anyio
async def test_episode_bank_save_failure_and_shutdown_guard(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Bank save errors keep publish/flush intact; closing skips post-commit save."""
    hass, coord = await _setup_live_coord(
        _NOW_UTC,
        entry_id="cal_save_err_entry",
        active_control=False,
        await_backfill=True,
    )
    cols = _make_synthetic_columns(20)
    rows = [
        {col: cols[col][idx] for col in const.RINGBUFFER_ALL_COLS} for idx in range(20)
    ]
    await hass.async_add_executor_job(coord.telemetry_store.database.append_rows, rows)

    publish_calls: list[bool] = []
    flush_calls: list[bool] = []
    orig_publish = coord.publish_fit_update
    orig_flush = coord.async_flush_storage

    def _spy_publish(*, replan: bool = False) -> None:
        publish_calls.append(replan)
        orig_publish(replan=replan)

    async def _spy_flush() -> None:
        flush_calls.append(True)
        await orig_flush()

    async def _boom_save(_payload: Mapping[str, Any]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(coord, "publish_fit_update", _spy_publish)
    monkeypatch.setattr(coord, "async_flush_storage", _spy_flush)
    monkeypatch.setattr(coord._twin.persistence, "async_save_episode_bank", _boom_save)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        outcome = await coord.async_trigger_manual_calibration()

    assert "Failed saving persisted episode bank" in caplog.text
    assert len(publish_calls) == 1
    assert len(flush_calls) == 1
    assert outcome["accepted_wk"] is False
    assert coord._maintenance._calibration_in_flight is False

    # Closing during calibration skips post-commit episode_bank persistence.
    save_calls: list[int] = []
    pre_close_has_bank_dict: list[bool] = []
    orig_compute = calibration_pipeline.compute_calibration_plan
    orig_apply = coord.engine.apply_calibration_plan

    def _spy_compute(
        columns: Any,
        context: Any,
        mode: Any,
        *,
        episode_bank: episode_bank_mod.SeasonalEpisodeBank | None = None,
        inhibit_reason: str | None = None,
    ) -> calibration_pipeline.CalibrationRunResult:
        res = orig_compute(
            columns,
            context,
            mode,
            episode_bank=episode_bank,
            inhibit_reason=inhibit_reason,
        )
        pre_close_has_bank_dict.append(res.episode_bank_dict is not None)
        return res

    def _apply_then_close(plan: Any, recent_columns: Any = None) -> dict[str, Any]:
        res = orig_apply(plan, recent_columns)
        coord._maintenance.close()
        return res

    async def _spy_save(_payload: Mapping[str, Any]) -> None:
        save_calls.append(1)

    monkeypatch.setattr(calibration_pipeline, "compute_calibration_plan", _spy_compute)
    monkeypatch.setattr(coord.engine, "apply_calibration_plan", _apply_then_close)
    monkeypatch.setattr(coord._twin.persistence, "async_save_episode_bank", _spy_save)

    await coord.async_trigger_manual_calibration()
    assert pre_close_has_bank_dict == [True]
    assert save_calls == []


def _ha_json_decode_error() -> HomeAssistantError:
    err = HomeAssistantError("corrupt json")
    err.__cause__ = json.JSONDecodeError("bad", "{", 0)
    return err


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("bad_payload_or_exc", "expected_status"),
    [
        (["not", "a", "mapping"], "corrupt"),
        ({"episode_bank": "not-a-mapping"}, "corrupt"),
        (_ha_json_decode_error(), "corrupt"),
        (HomeAssistantError("ha store error"), "io_error"),
        (OSError("io error"), "io_error"),
        (ValueError("bad json"), "corrupt"),
        (TypeError("bad type"), "corrupt"),
    ],
)
async def test_async_load_episode_bank_handles_corrupt_payloads_and_errors(
    bad_payload_or_exc: Any,
    expected_status: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`async_load_episode_bank()` reports distinct status and warns on failures."""
    hass = FakeHass()
    pers, _ = await persistence.BetonBatterijPersistence.async_open_and_load(hass)

    async def _fake_load() -> Any:
        if isinstance(bad_payload_or_exc, Exception):
            raise bad_payload_or_exc
        return bad_payload_or_exc

    monkeypatch.setattr(pers.episode_store, "async_load", _fake_load)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        result = await pers.async_load_episode_bank()

    assert result.status == expected_status
    assert result.data is None
    assert any(rec.levelno >= logging.WARNING for rec in caplog.records)


@pytest.mark.anyio
async def test_calibration_skips_episode_bank_save_on_io_error_and_overflow(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`io_error` always skips saving; `OverflowError` decodes as corrupt."""
    hass, coord = await _setup_live_coord(
        _NOW_UTC,
        entry_id="cal_io_err_no_overwrite",
        active_control=False,
        await_backfill=True,
    )
    cols = _make_synthetic_columns(20)
    rows = [
        {col: cols[col][idx] for col in const.RINGBUFFER_ALL_COLS} for idx in range(20)
    ]
    await hass.async_add_executor_job(coord.telemetry_store.database.append_rows, rows)

    save_calls: list[int] = []

    async def _spy_save(_payload: Mapping[str, Any]) -> None:
        save_calls.append(1)

    async def _io_error_load() -> Any:
        raise OSError("temporary read failure")

    orig_compute = calibration_pipeline.compute_calibration_plan

    def _compute_with_seeded_episode(
        columns: Any,
        context: Any,
        mode: Any,
        *,
        episode_bank: episode_bank_mod.SeasonalEpisodeBank | None = None,
        inhibit_reason: str | None = None,
    ) -> calibration_pipeline.CalibrationRunResult:
        bank = (
            episode_bank
            if episode_bank is not None
            else episode_bank_mod.SeasonalEpisodeBank()
        )
        bank._buckets["wk"]["night"].append(
            episode_bank_mod.StoredEpisode(
                zone="wk",
                regime="night",
                start_ts_utc=_NOW_UTC - 7200,
                end_ts_utc=_NOW_UTC - 3600,
                spinup_steps=2,
                window_steps=2,
                quality_score=1.5,
                columns={
                    "ts_utc": [_NOW_UTC - 7800 + 300 * i for i in range(4)],
                    "flags": [const.FLAG_VALID_WK] * 4,
                    "t_air_wk_c": [20.0, 19.9, 19.8, 19.7],
                },
            )
        )
        res = orig_compute(
            columns,
            context,
            mode,
            episode_bank=bank,
            inhibit_reason=inhibit_reason,
        )
        return res

    monkeypatch.setattr(coord._twin.persistence, "async_save_episode_bank", _spy_save)
    monkeypatch.setattr(
        coord._twin.persistence.episode_store, "async_load", _io_error_load
    )
    monkeypatch.setattr(
        calibration_pipeline, "compute_calibration_plan", _compute_with_seeded_episode
    )

    # Even when calibration produces a non-empty bank, io_error must not overwrite.
    await coord.async_trigger_manual_calibration()
    assert save_calls == []

    # OverflowError (non-strict +/-inf) is caught as corrupt and skips empty save.
    async def _inf_load() -> Any:
        return {"episode_bank": {"max_per_regime": float("inf"), "buckets": {}}}

    monkeypatch.setattr(coord._twin.persistence.episode_store, "async_load", _inf_load)
    monkeypatch.setattr(calibration_pipeline, "compute_calibration_plan", orig_compute)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await coord.async_trigger_manual_calibration()

    assert "Failed decoding persisted episode bank" in caplog.text
    assert save_calls == []

    # Corrupt HA Store JSON with a non-empty rebuilt bank recovers and saves once.
    async def _corrupt_json_load() -> Any:
        raise _ha_json_decode_error()

    monkeypatch.setattr(
        coord._twin.persistence.episode_store, "async_load", _corrupt_json_load
    )
    monkeypatch.setattr(
        calibration_pipeline, "compute_calibration_plan", _compute_with_seeded_episode
    )
    await coord.async_trigger_manual_calibration()
    assert save_calls == [1]


@pytest.mark.anyio
async def test_failed_background_task_logs_warning_once_with_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Failed `_spawn_background_task` logs exactly one warning with `exc_info`."""
    _hass, _entry, coord = make_coordinator(entry_id="bg_task_err_entry")

    async def _boom() -> None:
        raise RuntimeError("boom_bg_task")

    async with _TaskScope() as scope:
        with caplog.at_level(logging.WARNING, logger=coord_mod.__name__):
            task = coord._spawn_background_task(
                _boom(), f"{const.DOMAIN}_failing_test_task"
            )
            assert task is not None
            scope.track(task)
            with pytest.raises(RuntimeError, match="boom_bg_task"):
                await asyncio.wait_for(task, timeout=1.0)
            await asyncio.sleep(0)

    _assert_single_warning_with_traceback(caplog, "boom_bg_task")


@pytest.mark.anyio
async def test_execution_session_rejects_reuse_after_exit() -> None:
    """Reusing an expired `ExecutionSession` outside `async with` raises."""
    now_utc = _now_utc(60)
    _hass, coord = await _setup_live_coord(now_utc)
    watchdog_result, bundle = coord._read_bundle(now_utc, 1000.0)
    ctx = coord._build_execution_context(
        now_utc, 1000.0, coord.runtime_state, watchdog_result, bundle
    )
    async with coord._executor.session() as exec_session:
        prepared = exec_session.prepare_tick(ctx)

    with pytest.raises(RuntimeError, match="no longer active"):
        exec_session.prepare_tick(ctx)
    with pytest.raises(RuntimeError, match="no longer active"):
        await exec_session.async_apply(prepared)
    with pytest.raises(RuntimeError, match="no longer active"):
        exec_session.project_mhi_last_sent_cmd(
            coord.runtime_state.overrides, active_control=True
        )
    with pytest.raises(RuntimeError, match="no longer active"):
        exec_session.pause_control(coord.runtime_state)
    with pytest.raises(RuntimeError, match="no longer active"):
        exec_session.resume_control(
            coord.runtime_state, utc_now=now_utc, t_mono=1000.0, bundle=bundle
        )
    with pytest.raises(RuntimeError, match="no longer active"):
        exec_session.clear_mhi_override(coord.runtime_state.overrides)


@pytest.mark.anyio
async def test_concurrent_wk_override_survives_post_apply_mhi_confirm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-kantoor zone override during Phase 2 is kept across MHI confirm."""
    now_utc = _now_utc(60)
    _hass, coord = await _setup_live_coord(now_utc)

    async with _TaskScope() as scope:
        apply_entered, allow_apply = _gate_actuator_apply(
            monkeypatch,
            coord,
            scope,
            mhi_outcome=cc.DispatchOutcome.SUCCEEDED,
        )
        exec_task = scope.spawn(
            coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        )
        await asyncio.wait_for(apply_entered.wait(), timeout=1.0)
        assert coord._executor.mhi_guard.last_sent_cmd is None
        assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
        assert coord._executor.last_step_plan is not None
        expected_cmd = coord._executor.last_step_plan.mhi_ac_cmd
        assert expected_cmd is not None

        # Non-kantoor edit skips ExecutionRunner's lock while async_apply awaits.
        await asyncio.wait_for(
            coord.async_set_zone_override(cc.ZoneKey.WK, 22.0), timeout=1.0
        )
        allow_apply.set()
        await asyncio.wait_for(exec_task, timeout=1.0)

    assert coord._executor.mhi_guard.last_sent_cmd == expected_cmd
    assert coord.runtime_state.overrides.mhi_last_sent_cmd == expected_cmd
    wk_overrides = [
        ov
        for ov in coord.runtime_state.overrides.zone_overrides
        if ov.zone_key is cc.ZoneKey.WK
    ]
    assert len(wk_overrides) == 1
    assert isinstance(wk_overrides[0], cc.ManualTempOverride)
    assert wk_overrides[0].target_temp_c == pytest.approx(22.0)
