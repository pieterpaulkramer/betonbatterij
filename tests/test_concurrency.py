"""Deterministic concurrency & lock-hierarchy regression suite (R1, R2, T7-04).

Validates serialized atomic Layer 1 persistence (`_layer1_save_lock`), shutdown
draining of in-flight Phase 2->3 execution rollback, `_execution_lock`
serialization for `active_control` toggles and MHI override clears, and
lock-free multi-rate interleaving under `_processing_lock`.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from custom_components.betonbatterij import house_config
from custom_components.betonbatterij.domain import (
    layer2_contracts as l2,
)
from custom_components.betonbatterij.domain import (
    planning_pipeline,
)
from custom_components.betonbatterij.ha_bridge import (
    _ha_compat as ha,
)
from custom_components.betonbatterij.ha_bridge import (
    coordinator as coord_mod,
)

pytestmark = pytest.mark.concurrency


class _MiniStates:
    """Minimal in-memory HA state store for concurrency tests."""

    def __init__(self) -> None:
        self._states: dict[str, ha.State] = {}

    def set(
        self,
        entity_id: str,
        state: str,
        attributes: Mapping[str, Any] | None = None,
        *,
        last_reported: datetime | None = None,
    ) -> None:
        self._states[entity_id] = ha.State(
            entity_id=entity_id,
            state=str(state),
            attributes=dict(attributes or {}),
            last_reported=last_reported,
        )

    def get(self, entity_id: str) -> ha.State | None:
        return self._states.get(entity_id)


class _MiniHass:
    """Minimal offline Home Assistant double with optional thread executor."""

    def __init__(self, *, use_thread_executor: bool = False) -> None:
        self.states = _MiniStates()
        self.services = SimpleNamespace(
            async_call=self._noop_service,
            has_service=lambda _d, _s: False,
        )
        self.bus = SimpleNamespace(async_listen_once=lambda _ev, _cb: lambda: None)
        self.config = SimpleNamespace(
            latitude=51.4,
            longitude=5.5,
            time_zone="Europe/Amsterdam",
            components=set(),
        )
        self._use_thread_executor = use_thread_executor

    @staticmethod
    async def _noop_service(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def async_add_executor_job(self, func: Callable[..., Any], *args: Any) -> Any:
        if self._use_thread_executor:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, func, *args)
        return func(*args)


def _seed_house(hass: _MiniHass, now_utc: int) -> None:
    """Populate a minimal healthy house snapshot at `now_utc`."""
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    e = house_config.HOUSE_ENTITIES
    for zk, rcfg in house_config.ROOM_SENSORS.items():
        hass.states.set(
            rcfg.temp_entity_id,
            "19.0" if zk == "wk" else "19.5",
            {"unit_of_measurement": "°C"},
            last_reported=ts_dt,
        )
        if rcfg.humidity_entity_id:
            hass.states.set(
                rcfg.humidity_entity_id,
                "50.0",
                {"unit_of_measurement": "%"},
                last_reported=ts_dt,
            )
    for valve_ids in e.zone_valves.values():
        for eid in valve_ids:
            hass.states.set(eid, "off", last_reported=ts_dt)
    hass.states.set(e.presence_boolean, "on", last_reported=ts_dt)
    hass.states.set(e.pump_secondary_switch, "off", last_reported=ts_dt)
    hass.states.set(e.wp_heating_mode, "direct", last_reported=ts_dt)
    hass.states.set(e.wp_threeway_valve, "Room", last_reported=ts_dt)
    hass.states.set(e.wp_z1_climate, "off", {"temperature": 27.0}, last_reported=ts_dt)
    hass.states.set(
        e.wp_operating_mode,
        "Heat only",
        {"options": ["Heat only", "Heat+DHW", "DHW only", "Cool only"]},
        last_reported=ts_dt,
    )
    hass.states.set(e.wp_outlet_temp, "28.0", last_reported=ts_dt)
    hass.states.set(e.wp_inlet_temp, "25.0", last_reported=ts_dt)
    hass.states.set(e.wp_compressor_freq, "0.0", last_reported=ts_dt)
    hass.states.set(e.wp_power_consumption, "0.0", last_reported=ts_dt)
    hass.states.set(e.wp_operations_counter, "100", last_reported=ts_dt)
    hass.states.set(e.wp_defrosting, "off", last_reported=ts_dt)
    hass.states.set(e.wp_internal_heater, "off", last_reported=ts_dt)
    hass.states.set(e.wp_z1_cooling_climate, "off", last_reported=ts_dt)
    hass.states.set(
        e.wp_water_heater, "heat_pump", {"temperature": 52.0}, last_reported=ts_dt
    )
    hass.states.set(e.wp_dhw_temp_ntc, "48.0", last_reported=ts_dt)
    hass.states.set(e.dhw_top_temp, "49.5", last_reported=ts_dt)
    hass.states.set(e.dhw_bot_temp, "45.0", last_reported=ts_dt)
    hass.states.set(e.buf_top_temp, "27.5", last_reported=ts_dt)
    hass.states.set(e.buf_bot_temp, "25.5", last_reported=ts_dt)
    hass.states.set(e.sonoff_dhw_heater_switch, "off", last_reported=ts_dt)
    hass.states.set(e.sonoff_dhw_power_w, "0.0", last_reported=ts_dt)
    hass.states.set(
        e.ac_kantoor_climate,
        "off",
        {
            "temperature": 20.0,
            "fan_mode": "quiet",
            "fan_modes": ["quiet", "low", "medium"],
            "swing_mode": "lowest",
            "swing_modes": ["lowest"],
        },
        last_reported=ts_dt,
    )
    hass.states.set(e.ac_kantoor_defrosting, "off", last_reported=ts_dt)
    hass.states.set(e.ac_kantoor_power_w, "0.0", last_reported=ts_dt)
    hass.states.set(e.outdoor_temp_dak, "6.0", last_reported=ts_dt)
    hass.states.set(e.epex_price_eur_kwh, "0.18", last_reported=ts_dt)
    hass.states.set(e.workday_sensor, "on", last_reported=ts_dt)


def _make_cv_and_ac_intent(now_utc: int) -> l2.ControlIntent:
    """Build a `ControlIntent` requesting both CV (`wk`) and MHI AC heat."""
    eff_mode = l2.EffectiveModeSnapshot(
        configured_mode=l2.SystemMode.SLIM,
        effective_mode=l2.SystemMode.SLIM,
        fallback_basis=False,
        cooling_active=False,
        manual_summer_lock=False,
        reason=l2.ReasonCode.PRIMARY_DEMAND,
    )
    zones = {
        zk: l2.ZoneIntent(
            zone_key=zk,
            kind=(
                l2.ValveIntentKind.PRIMARY_DEMAND
                if zk is l2.ZoneKey.WK
                else l2.ValveIntentKind.OFF
            ),
            valve_open=(zk is l2.ZoneKey.WK),
            t_set_display_c=20.0,
            t_set_internal_c=20.0,
            reason=(
                l2.ReasonCode.PRIMARY_DEMAND
                if zk is l2.ZoneKey.WK
                else l2.ReasonCode.ON_TARGET
            ),
        )
        for zk in l2.CANONICAL_ZONE_KEYS
    }
    return l2.ControlIntent(
        generated_utc=now_utc,
        mode=eff_mode,
        cv_run_requested=True,
        t_sup_target_c=29,
        dhw_run_requested=False,
        dhw_force_pulse=False,
        dhw_target_temp_c=None,
        legionella_heater_requested=False,
        buffer_harvesting_allowed=True,
        summer_exercise_requested=False,
        zone_intents=zones,
        office_ac_intent=l2.OfficeAcIntent(
            l2.OfficeMode.AC_PREHEAT,
            "heat",
            21.0,
            "medium",
            send_command=True,
            reason=l2.ReasonCode.OFFICE_AC_PREHEAT,
        ),
    )


async def _setup_live_coord(
    now_utc: int, *, use_thread_executor: bool = False
) -> coord_mod.BetonBatterijCoordinator:
    hass = _MiniHass(use_thread_executor=use_thread_executor)
    _seed_house(hass, now_utc)
    entry = ha.ConfigEntry(entry_id="conc_entry", options={})
    coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
    await coord.async_setup()
    await coord.async_set_active_control(enabled=True)
    if coord._plan_debounce_unsub is not None:
        coord._plan_debounce_unsub()
        coord._plan_debounce_unsub = None
    coord.last_control_intent = _make_cv_and_ac_intent(now_utc)
    return coord


def test_r1_layer1_saves_serialized_and_atomic_snapshot() -> None:
    """R1: concurrent Layer 1 saves serialize & persist atomic snapshots."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        hass = _MiniHass()
        entry = ha.ConfigEntry(entry_id="r1_l1_entry", options={})
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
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

        coord.ring_store.async_save_dirty = _gated_ring_save  # type: ignore[method-assign]
        coord.persistence.state_store.async_save = _recorded_state_save  # type: ignore[method-assign]

        flush_task = asyncio.create_task(coord.async_flush_storage())
        await asyncio.wait_for(ring_entered.wait(), timeout=1.0)
        assert coord._processing_lock.locked() is False

        # Mutate Layer 1 state while first flush is awaiting ring chunks.
        async with coord._processing_lock:
            coord.clock_guard.record_bridged_utc(ts2, 400.0)
            coord.engine.update_flow_rates({**coord.flow_rates_l_min, "wk": 6.5})
            coord.auto_calibrate_enabled = False

        save2_task = asyncio.create_task(coord.async_save_state_only())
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

    asyncio.run(_run())


def test_r1_shutdown_waits_for_inflight_execution_rollback() -> None:
    """R1: shutdown waits for in-flight Phase 2->3 rollback before flushing."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 60) * 60
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        e = house_config.HOUSE_ENTITIES
        hass = _MiniHass()
        _seed_house(hass, now_utc)
        # Live CV run at Z1=26 °C so Phase 1 with target 29 °C writes `heat_ac`
        # EEPROM (`last_z1_target_c=29`, `eeprom_write_timestamps_24h`) + `mhi_ac`.
        hass.states.set(e.valve_bg, "on", last_reported=ts_dt)
        hass.states.set(e.pump_secondary_switch, "on", last_reported=ts_dt)
        hass.states.set(
            e.wp_z1_climate, "heat", {"temperature": 26.0}, last_reported=ts_dt
        )
        hass.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)

        entry = ha.ConfigEntry(entry_id="r1_shut_entry", options={})
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None
        coord.last_control_intent = _make_cv_and_ac_intent(now_utc)

        apply_entered = asyncio.Event()
        allow_apply_finish = asyncio.Event()

        async def _suspended_apply(*_args: Any, **_kwargs: Any) -> frozenset[str]:
            apply_entered.set()
            await allow_apply_finish.wait()
            return frozenset({"heat_ac", "mhi_ac"})

        coord.actuator_adapter.async_apply = _suspended_apply  # type: ignore[method-assign]

        exec_task = asyncio.create_task(
            coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        )
        await asyncio.wait_for(apply_entered.wait(), timeout=1.0)

        # Phase 1 optimistically recorded EEPROM writes, Z1 target, & MHI heat.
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

    asyncio.run(_run())


def test_r2_active_control_toggle_serialized_with_inflight_execution() -> None:
    """R2: concurrent active_control False->True toggles serialize on execution lock."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 60) * 60
        coord = await _setup_live_coord(now_utc)

        apply_entered = asyncio.Event()
        allow_apply_finish = asyncio.Event()
        events: list[str] = []

        orig_rollback = coord.execution_fsm.rollback_failed_steps

        def _tracked_rollback(failed: frozenset[str]) -> None:
            events.append("rollback")
            orig_rollback(failed)

        coord.execution_fsm.rollback_failed_steps = _tracked_rollback  # type: ignore[method-assign]

        async def _suspended_apply(*_args: Any, **_kwargs: Any) -> frozenset[str]:
            apply_entered.set()
            await allow_apply_finish.wait()
            return frozenset({"valves_open", "mhi_ac"})

        coord.actuator_adapter.async_apply = _suspended_apply  # type: ignore[method-assign]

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
        assert coord.runtime_state.execution.fsm_state is l2.ExecutionState.IDLE_OFF
        assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
        await coord.async_shutdown()

    asyncio.run(_run())


def test_r2_clear_all_overrides_serialized_with_inflight_mhi_call() -> None:
    """R2: clear_all_overrides waits for failing Phase 2 MHI rollback."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 60) * 60
        coord = await _setup_live_coord(now_utc)
        prev_cmd = l2.MhiAcCommand(hvac_mode="off", swing_mode="lowest")
        coord.mhi_guard.restore_override(None, prev_cmd)
        coord.runtime_state = replace(
            coord.runtime_state,
            overrides=replace(
                coord.runtime_state.overrides,
                zone_overrides=(
                    l2.ManualTempOverride(l2.ZoneKey.WK, 21.5, now_utc, now_utc + 3600),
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

        coord.actuator_adapter.async_apply = _suspended_apply  # type: ignore[method-assign]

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

    asyncio.run(_run())


def test_t7_04_multi_rate_interleaving_keeps_processing_lock_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T7-04: 5m twin tick & UI edit run promptly while 1m I/O & 15m plan block."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 300) * 300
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

        coord.actuator_adapter.async_apply = _suspended_apply  # type: ignore[method-assign]
        monkeypatch.setattr(
            planning_pipeline, "run_planning_pipeline", _suspended_pipeline
        )

        exec_task = asyncio.create_task(
            coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        )
        await asyncio.wait_for(exec_entered.wait(), timeout=1.0)

        # Spy on check_1m only during plan tick to verify read-only last_check reuse.
        coord.watchdog_manager.check_1m = _counted_check_1m  # type: ignore[method-assign]
        plan_task = asyncio.create_task(
            coord.async_run_plan_tick(now_utc=now_utc, refresh_forecasts=False)
        )
        started = await asyncio.get_running_loop().run_in_executor(
            None, plan_entered.wait, 2.0
        )
        assert started is True
        assert watchdog_calls_during_plan == 0

        # Both Phase 2 tasks are suspended, yet `_processing_lock` MUST be free!
        assert coord._execution_lock.locked() is True
        assert coord._planner_lock.locked() is True
        assert coord._processing_lock.locked() is False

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

    asyncio.run(_run())
