"""Unit tests for ActuatorAdapter barriers, aliases, timeouts, & rollback."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from homeassistant.exceptions import HomeAssistantError

from custom_components.betonbatterij import house_config
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.ha_bridge import actuators, ha_state_reader
from tests.conftest import (
    FakeHass,
    cancel_debounce,
    make_control_intent,
    make_coordinator,
    make_desired,
    make_telemetry,
    seed_house_states,
)


@pytest.mark.anyio
async def test_actuator_adapter_active_control_gate_and_dhw_dispatch_order() -> None:
    """Verify single-point `active_control` gate (0 HA calls) + DHW/Sonoff order."""
    hass = FakeHass()
    now_utc = 1_770_000_000
    seed_house_states(hass, now_utc)
    e = house_config.HOUSE_ENTITIES
    adapter = actuators.ActuatorAdapter(hass, e)
    assert actuators.__all__ == ["ALL_STEP_BUCKETS", "ActuatorAdapter"]

    tel = make_telemetry(
        ts_utc=now_utc,
        wp_z1_hvac_mode="off",
        wp_operating_mode="Heat only",
        sonoff_heater_on=True,
        ec_pump_on=False,
    )
    plan_dhw = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.DHW,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(sonoff_heater_on=False),
        wp_operating_mode_cmd="heat_dhw",
        wp_force_dhw_cmd=True,
        wp_dhw_target_cmd=56,
        sonoff_cmd=False,
        eeprom_writes_24h=3,
    )

    # Single-point gate: default and explicit active_control=False -> 0 HA calls
    assert await adapter.async_apply(plan_dhw, live_telemetry=tel) == frozenset()
    assert hass.services.calls == []
    assert (
        await adapter.async_apply(plan_dhw, live_telemetry=tel, active_control=False)
        == frozenset()
    )
    assert hass.services.calls == []

    # Live DHW dispatch: Sonoff off -> operating_mode_state -> force_dhw -> target
    assert (
        await adapter.async_apply(plan_dhw, live_telemetry=tel, active_control=True)
        == frozenset()
    )
    call_keys = [
        (dom, srv, data.get("entity_id")) for dom, srv, data, _ in hass.services.calls
    ]
    assert call_keys == [
        ("switch", "turn_off", e.sonoff_dhw_heater_switch),
        ("select", "select_option", e.wp_operating_mode),
        ("switch", "turn_on", e.wp_force_dhw_switch),
        ("water_heater", "set_temperature", e.wp_water_heater),
    ]
    assert hass.services.calls[1][2]["option"] == "Heat+DHW"
    assert all(
        "heatpump_state" not in str(data) for _, _, data, _ in hass.services.calls
    )

    # DHW safe (`Heat only`) dispatches BEFORE Sonoff ON
    hass.services.calls.clear()
    plan_leg = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.IDLE,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(sonoff_heater_on=True),
        wp_operating_mode_cmd="heat_only",
        sonoff_cmd=True,
    )
    assert (
        await adapter.async_apply(
            plan_leg,
            live_telemetry=make_telemetry(wp_operating_mode="Heat+DHW"),
            active_control=True,
        )
        == frozenset()
    )
    assert [
        (dom, srv, data.get("entity_id")) for dom, srv, data, _ in hass.services.calls
    ] == [
        ("select", "select_option", e.wp_operating_mode),
        ("switch", "turn_on", e.sonoff_dhw_heater_switch),
    ]


@pytest.mark.anyio
async def test_actuator_adapter_all_four_hard_dependency_barriers() -> None:
    """Barriers 1-4 abort dependent steps, avoid deadhead, & report failures."""
    now_utc = 1_770_000_000
    e = house_config.HOUSE_ENTITIES

    # Barrier 1: Sonoff turn_off fails -> abort WP DHW start (2.8+3 kW fuse mutex)
    hass1 = FakeHass()
    seed_house_states(hass1, now_utc)
    hass1.services.fail_predicate = lambda dom, srv, data: (
        HomeAssistantError("sonoff offline")
        if (
            dom == "switch"
            and srv == "turn_off"
            and data.get("entity_id") == e.sonoff_dhw_heater_switch
        )
        else None
    )
    ad1 = actuators.ActuatorAdapter(hass1, e)
    failed1 = await ad1.async_apply(
        cc.ActuatorStepPlan(
            primary_activity=cc.PrimaryActivity.DHW,
            secondary_activity=cc.SecondaryActivity.IDLE,
            desired=make_desired(),
            sonoff_cmd=False,
            wp_operating_mode_cmd="heat_dhw",
            wp_force_dhw_cmd=True,
        ),
        live_telemetry=make_telemetry(sonoff_heater_on=True),
        active_control=True,
    )
    assert failed1 == frozenset({"sonoff_off", "dhw_start"})
    assert [(d, s, p.get("entity_id")) for d, s, p, _ in hass1.services.calls] == [
        ("switch", "turn_off", e.sonoff_dhw_heater_switch)
    ]

    # Barrier 2a: EC pump turn_off fails -> abort closing valves (no deadhead)
    hass2 = FakeHass()
    seed_house_states(hass2, now_utc)
    hass2.services.fail_predicate = lambda dom, srv, data: (
        HomeAssistantError("pump relay stuck")
        if (
            dom == "switch"
            and srv == "turn_off"
            and data.get("entity_id") == e.pump_secondary_switch
        )
        else None
    )
    ad2 = actuators.ActuatorAdapter(hass2, e)
    wk_only_open = {zk: (zk is cc.ZoneKey.WK) for zk in cc.CANONICAL_ZONE_KEYS}
    failed2 = await ad2.async_apply(
        cc.ActuatorStepPlan(
            primary_activity=cc.PrimaryActivity.IDLE,
            secondary_activity=cc.SecondaryActivity.DRAINING,
            desired=make_desired(ec_pump_on=False),
            ec_pump_cmd=False,
            valve_cmds={cc.ZoneKey.WK: False},
        ),
        live_telemetry=make_telemetry(ec_pump_on=True, valve_open_by_zone=wk_only_open),
        active_control=True,
    )
    assert failed2 == frozenset({"pump_off", "valves_close"})
    assert [(d, s, p.get("entity_id")) for d, s, p, _ in hass2.services.calls] == [
        ("switch", "turn_off", e.pump_secondary_switch)
    ]

    # Barrier 2b: Stuck running pump (`ec_pump_cmd=None`) aborts closing last valve,
    # but permits closing one zone when another online valve remains open.
    hass2.services.fail_predicate = None
    hass2.services.calls.clear()
    failed2_stuck = await ad2.async_apply(
        cc.ActuatorStepPlan(
            primary_activity=cc.PrimaryActivity.IDLE,
            secondary_activity=cc.SecondaryActivity.IDLE,
            desired=make_desired(ec_pump_on=False),
            ec_pump_cmd=None,
            valve_cmds={cc.ZoneKey.WK: False},
        ),
        live_telemetry=make_telemetry(
            ts_utc=now_utc, ec_pump_on=True, valve_open_by_zone=wk_only_open
        ),
        active_control=True,
    )
    assert hass2.services.calls == []
    assert "valves_close" in failed2_stuck

    failed2_partial = await ad2.async_apply(
        cc.ActuatorStepPlan(
            primary_activity=cc.PrimaryActivity.CV_HEATING,
            secondary_activity=cc.SecondaryActivity.CV_FLOW,
            desired=make_desired(ec_pump_on=True),
            ec_pump_cmd=None,
            valve_cmds={cc.ZoneKey.BADKAMER: False},
        ),
        live_telemetry=make_telemetry(
            ts_utc=now_utc,
            ec_pump_on=True,
            valve_open_by_zone={
                zk: (zk in (cc.ZoneKey.WK, cc.ZoneKey.BADKAMER))
                for zk in cc.CANONICAL_ZONE_KEYS
            },
        ),
        active_control=True,
    )
    assert failed2_partial == frozenset()
    assert any(
        dom == "switch"
        and srv == "turn_off"
        and data.get("entity_id") == [e.valve_badkamer]
        for dom, srv, data, _ in hass2.services.calls
    )

    # Barrier 3: Valve turn_on fails & no valve open -> abort EC pump start;
    # when another valve IS already open, Barrier 3 allows EC pump start.
    hass3 = FakeHass()
    seed_house_states(hass3, now_utc)
    hass3.services.fail_predicate = lambda dom, srv, data: (
        HomeAssistantError("valve relay fail")
        if (
            dom == "switch"
            and srv == "turn_on"
            and data.get("entity_id") == [e.valve_bg]
        )
        else None
    )
    ad3 = actuators.ActuatorAdapter(hass3, e)
    plan_cv = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        secondary_activity=cc.SecondaryActivity.CV_FLOW,
        desired=make_desired(ec_pump_on=True),
        valve_cmds={cc.ZoneKey.WK: True},
        ec_pump_cmd=True,
    )
    failed3 = await ad3.async_apply(
        plan_cv, live_telemetry=make_telemetry(ec_pump_on=False), active_control=True
    )
    assert failed3 == frozenset({"valves_open", "pump_on"})
    assert [(d, s, p.get("entity_id")) for d, s, p, _ in hass3.services.calls] == [
        ("switch", "turn_on", [e.valve_bg])
    ]

    hass3.services.calls.clear()
    failed3b = await ad3.async_apply(
        plan_cv,
        live_telemetry=make_telemetry(
            ec_pump_on=False,
            valve_open_by_zone={
                zk: (zk is cc.ZoneKey.BADKAMER) for zk in cc.CANONICAL_ZONE_KEYS
            },
        ),
        active_control=True,
    )
    assert failed3b == frozenset({"valves_open"})
    assert any(
        d == "switch"
        and s == "turn_on"
        and p.get("entity_id") == e.pump_secondary_switch
        for d, s, p, _ in hass3.services.calls
    )

    # Barrier 4: WP DHW safe-mode switch fails -> abort Sonoff ON (fuse mutex)
    hass4 = FakeHass()
    seed_house_states(hass4, now_utc)
    hass4.services.fail_predicate = lambda dom, srv, data: (
        HomeAssistantError("heishamon offline")
        if (
            dom == "select"
            and srv == "select_option"
            and data.get("entity_id") == e.wp_operating_mode
        )
        else None
    )
    ad4 = actuators.ActuatorAdapter(hass4, e)
    failed4 = await ad4.async_apply(
        cc.ActuatorStepPlan(
            primary_activity=cc.PrimaryActivity.IDLE,
            secondary_activity=cc.SecondaryActivity.IDLE,
            desired=make_desired(sonoff_heater_on=True),
            wp_operating_mode_cmd="heat_only",
            sonoff_cmd=True,
        ),
        live_telemetry=make_telemetry(wp_operating_mode="Heat+DHW"),
        active_control=True,
    )
    assert failed4 == frozenset({"dhw_safe", "sonoff_on"})
    assert [(d, s, p.get("entity_id")) for d, s, p, _ in hass4.services.calls] == [
        ("select", "select_option", e.wp_operating_mode)
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("alias_label", ["Heat+Tank", "HeatTank"])
async def test_actuator_adapter_operating_mode_heattank_aliases(
    alias_label: str,
) -> None:
    """HeishaMon `Heat+Tank` / `HeatTank` operating-mode aliases resolve cleanly."""
    now_utc = 1_770_026_400
    e = house_config.HOUSE_ENTITIES
    hass = FakeHass()
    seed_house_states(hass, now_utc, entities=e)
    hass.states.set(
        e.wp_operating_mode,
        "Heat",
        {"options": ["Heat", alias_label, "Tank"]},
    )
    adapter = actuators.ActuatorAdapter(hass, e)
    plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.DHW,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(),
        wp_operating_mode_cmd="heat_dhw",
    )
    failed = await adapter.async_apply(
        plan,
        live_telemetry=make_telemetry(ts_utc=now_utc, wp_operating_mode="Heat"),
        active_control=True,
    )
    assert failed == frozenset()
    assert any(
        dom == "select" and srv == "select_option" and data.get("option") == alias_label
        for dom, srv, data, _ in hass.services.calls
    )


@pytest.mark.anyio
async def test_actuator_service_call_timeout_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hung HA service call times out cleanly and reports dependent failed steps."""
    now_utc = 1_770_000_000
    e = house_config.HOUSE_ENTITIES
    hass = FakeHass()
    seed_house_states(hass, now_utc, entities=e)

    async def _hang(_payload: dict[str, Any]) -> None:
        await asyncio.Event().wait()

    hass.services.register("switch", "turn_on", _hang)
    monkeypatch.setattr(actuators, "_ACTUATOR_CALL_TIMEOUT_S", 0.05)

    adapter = actuators.ActuatorAdapter(hass, e)
    plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        secondary_activity=cc.SecondaryActivity.CV_FLOW,
        desired=make_desired(ec_pump_on=True),
        valve_cmds={cc.ZoneKey.WK: True},
        ec_pump_cmd=True,
    )
    failed = await asyncio.wait_for(
        adapter.async_apply(
            plan,
            live_telemetry=make_telemetry(ts_utc=now_utc, ec_pump_on=False),
            active_control=True,
        ),
        timeout=1.0,
    )
    assert "valves_open" in failed
    assert "pump_on" in failed


@pytest.mark.anyio
@pytest.mark.concurrency
async def test_actuator_apply_enforces_overall_deadline_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hanging service calls abort once overall apply deadline budget expires."""
    hass = FakeHass()
    seed_house_states(hass, 1_770_026_400)
    monkeypatch.setattr(actuators, "_ACTUATOR_APPLY_BUDGET_S", 0.08)
    monkeypatch.setattr(actuators, "_ACTUATOR_CALL_TIMEOUT_S", 0.05)

    calls = 0

    async def _slow_call(*_args: Any, **_kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.2)

    monkeypatch.setattr(hass.services, "async_call", _slow_call)
    e = house_config.HOUSE_ENTITIES
    hass.states.set(e.wp_z1_climate, "heat", {"temperature": 28.0})

    adapter = actuators.ActuatorAdapter(hass, entities=e)
    plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        secondary_activity=cc.SecondaryActivity.CV_FLOW,
        desired=make_desired(wp_z1_target_c=29, ec_pump_on=True),
        wp_z1_mode_cmd="heat",
        wp_z1_target_cmd=29,
        ec_pump_cmd=True,
        valve_cmds=dict.fromkeys(cc.CANONICAL_ZONE_KEYS, True),
    )
    telemetry = make_telemetry(
        ts_utc=1_770_026_400,
        wp_compressor_freq_hz=20.0,
        wp_outlet_temp_c=28.0,
        wp_z1_hvac_mode="heat",
        wp_z1_target_temp_c=28,
        t_buf_top_raw_c=28.0,
        t_buf_bot_raw_c=26.0,
    )

    t0 = time.monotonic()
    failed = await adapter.async_apply(
        plan, live_telemetry=telemetry, active_control=True
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert len(failed) >= 1
    assert calls <= 3


@pytest.mark.anyio
async def test_coordinator_rollback_and_retry_on_failed_mhi_and_dhw_calls() -> None:
    """Failed MHI and DHW calls roll back optimistic state and retry cleanly."""
    now_utc = 1_770_026_400
    e = house_config.HOUSE_ENTITIES
    hass, _entry, coord = make_coordinator(
        entry_id="rollback_entry", now_utc=now_utc, seed_house=True
    )
    await coord.async_config_entry_first_refresh()
    await coord.async_set_active_control(enabled=True)
    cancel_debounce(coord)

    # 1. Failing MHI climate.* call rolls back `mhi_last_sent_cmd` -> no false override
    coord.last_control_intent = make_control_intent(
        now_utc,
        office_ac_intent=cc.OfficeAcIntent(
            cc.OfficeMode.AC_PREHEAT,
            "heat",
            21.0,
            "medium",
            send_command=True,
            reason=cc.ReasonCode.OFFICE_AC_PREHEAT,
        ),
    )
    hass.services.fail_predicate = lambda dom, _srv, data: (
        HomeAssistantError("MHI bridge error")
        if (dom == "climate" and data.get("entity_id") == e.ac_kantoor_climate)
        else None
    )
    await coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
    assert coord.mhi_guard.last_sent_cmd is None
    assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
    assert coord.mhi_guard.override_until_utc is None

    # Next minute (past 15 s echo grace, AC still off): retries cleanly once recovered
    hass.services.fail_predicate = None
    hass.services.calls.clear()
    await coord.async_run_execution_tick(now_utc=now_utc + 60, mono_now=1060.0)
    assert coord.mhi_guard.override_until_utc is None
    assert coord.runtime_state.overrides.mhi_override_until_utc is None
    assert coord.mhi_guard.last_sent_cmd is not None
    assert coord.mhi_guard.last_sent_cmd.hvac_mode == "heat"
    assert any(
        dom == "climate"
        and srv == "set_hvac_mode"
        and data.get("entity_id") == e.ac_kantoor_climate
        and data.get("hvac_mode") == "heat"
        for dom, srv, data, _ in hass.services.calls
    )

    # 2. Failing `dhw_start` self-heals on live telemetry (and retries Force DHW
    # pulse once the 300 s throttle elapses) without needing executor rollback.
    hass.states.set(e.ac_kantoor_climate, "off")
    coord.mhi_guard.clear_override()
    coord.last_control_intent = make_control_intent(
        now_utc + 120,
        dhw_run_requested=True,
        dhw_force_pulse=True,
    )
    hass.services.fail_predicate = lambda dom, _srv, data: (
        HomeAssistantError("HeishaMon MQTT offline")
        if (
            (dom == "water_heater" and data.get("entity_id") == e.wp_water_heater)
            or (dom == "switch" and data.get("entity_id") == e.wp_force_dhw_switch)
        )
        else None
    )
    await coord.async_run_execution_tick(now_utc=now_utc + 120, mono_now=2000.0)

    hass.services.fail_predicate = None
    hass.services.calls.clear()
    step_retry = await coord.async_run_execution_tick(
        now_utc=now_utc + 420, mono_now=2300.0
    )
    assert step_retry is not None
    assert step_retry.wp_dhw_mode_cmd == "on"
    assert step_retry.wp_operating_mode_cmd is None
    assert step_retry.wp_force_dhw_cmd is True
    retry_keys = [
        (dom, srv, data.get("entity_id")) for dom, srv, data, _ in hass.services.calls
    ]
    assert retry_keys.index(("water_heater", "turn_on", e.wp_water_heater)) < (
        retry_keys.index(("switch", "turn_on", e.wp_force_dhw_switch))
    )
    await coord.async_shutdown()


async def _apply_step(
    *,
    tel: cc.ExecutionTelemetry | None = None,
    fail_on: tuple[str, str, str] | None = None,
    **plan_kw: Any,
) -> tuple[frozenset[str], list[tuple[str, str, Any]]]:
    """Apply an `ActuatorStepPlan` against a seeded `FakeHass`."""
    now_utc = 1_770_000_000
    e = house_config.HOUSE_ENTITIES
    hass = FakeHass()
    seed_house_states(hass, now_utc, entities=e)
    if fail_on is not None:
        hass.services.fail_predicate = lambda dom, srv, data: (
            HomeAssistantError("injected failure")
            if (dom, srv, data.get("entity_id")) == fail_on
            else None
        )
    plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.IDLE,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(),
        **plan_kw,
    )
    failed = await actuators.ActuatorAdapter(hass, e).async_apply(
        plan, live_telemetry=tel or make_telemetry(ts_utc=now_utc), active_control=True
    )
    calls = [
        (dom, srv, data.get("entity_id")) for dom, srv, data, _ in hass.services.calls
    ]
    return failed, calls


@pytest.mark.anyio
async def test_wp_dhw_mode_barriers_and_nonblocking_dhw_target() -> None:
    """`wp_dhw_mode_cmd` respects Barriers 1 & 4 while `dhw_target` is non-blocking."""
    entities = house_config.HOUSE_ENTITIES

    # Barrier 1: failed Sonoff turn-off blocks `water_heater.turn_on`.
    failed_b1, calls_b1 = await _apply_step(
        tel=make_telemetry(sonoff_heater_on=True, wp_dhw_on=False),
        fail_on=("switch", "turn_off", entities.sonoff_dhw_heater_switch),
        sonoff_cmd=False,
        wp_dhw_mode_cmd="on",
        wp_force_dhw_cmd=True,
    )
    assert failed_b1 == frozenset({"sonoff_off", "dhw_start"})
    assert calls_b1 == [("switch", "turn_off", entities.sonoff_dhw_heater_switch)]

    # Barrier 4: failed `water_heater.turn_off` blocks `z1_heat` and `sonoff_on`.
    failed_b4, calls_b4 = await _apply_step(
        tel=make_telemetry(wp_operating_mode="DHW only", wp_dhw_on=True),
        fail_on=("water_heater", "turn_off", entities.wp_water_heater),
        wp_dhw_mode_cmd="off",
        wp_operating_mode_cmd="heat_only",
        wp_z1_mode_cmd="heat",
        sonoff_cmd=True,
    )
    assert failed_b4 == frozenset({"dhw_safe", "z1_heat", "sonoff_on"})
    assert calls_b4 == [("water_heater", "turn_off", entities.wp_water_heater)]

    # `dhw_target` runs in its own non-blocking bucket.
    failed_target, calls_target = await _apply_step(
        fail_on=("water_heater", "set_temperature", entities.wp_water_heater),
        wp_dhw_target_cmd=56,
        wp_z1_mode_cmd="heat",
        sonoff_cmd=True,
    )
    assert failed_target == frozenset({"dhw_target"})
    assert calls_target == [
        ("water_heater", "set_temperature", entities.wp_water_heater),
        ("climate", "set_hvac_mode", entities.wp_z1_climate),
        ("switch", "turn_on", entities.sonoff_dhw_heater_switch),
    ]


@pytest.mark.parametrize(
    ("raw_state", "expected_wp_dhw_on"),
    [
        ("off", False),
        ("heat_pump", True),
        ("unavailable", None),
    ],
)
def test_ha_state_reader_reads_wp_water_heater_into_wp_dhw_on(
    raw_state: str, *, expected_wp_dhw_on: bool | None
) -> None:
    """`read_live_bundle` maps `wp_water_heater` state into `DhwLiveState.wp_dhw_on`."""
    now_utc = 1_770_026_400
    entities = house_config.HOUSE_ENTITIES
    hass = FakeHass()
    seed_house_states(hass, now_utc, entities=entities)
    hass.states.set(entities.wp_water_heater, raw_state, {"temperature": 52.0})
    bundle = ha_state_reader.read_live_bundle(
        hass, entities, house_config.ROOM_SENSORS, None, now_utc=now_utc
    )
    assert bundle.dhw_live.wp_dhw_on is expected_wp_dhw_on
