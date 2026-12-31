"""Unit tests for ActuatorAdapter barriers, aliases, timeouts, & DispatchReport."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from homeassistant.exceptions import HomeAssistantError

from custom_components.betonbatterij import house_config
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.runtime import ha_actuator
from tests.conftest import (
    FakeHass,
    async_make_coordinator,
    cancel_debounce,
    make_control_intent,
    make_desired,
    make_telemetry,
    seed_house_states,
)

_DHW_SONOFF_ON = cc.DhwLiveState(
    t_top_c=48.0,
    t_bot_c=44.0,
    t_ntc_c=47.0,
    top_fresh=True,
    ntc_fresh=True,
    threeway_valve="Room",
    heishamon_dhw_target_c=52.0,
    sonoff_heater_on=True,
    wp_internal_heater_on=False,
    sonoff_power_w=0.0,
)


@pytest.mark.anyio
async def test_actuator_adapter_active_control_gate_and_dhw_dispatch_order() -> None:
    """Verify single-point `active_control` gate (0 HA calls) + DHW/Sonoff order."""
    hass = FakeHass()
    now_utc = 1_770_000_000
    seed_house_states(hass, now_utc)
    e = house_config.HOUSE_ENTITIES
    adapter = ha_actuator.ActuatorAdapter(hass, e)
    assert ha_actuator.__all__ == ["ActuatorAdapter"]

    tel = make_telemetry(
        ts_utc=now_utc,
        wp_heatpump_on=False,
        wp_operating_mode="Heat only",
        dhw=_DHW_SONOFF_ON,
        ec_pump_on=False,
    )
    plan_dhw = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.DHW,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(sonoff_heater_on=False),
        wp_heatpump_cmd=True,
        wp_operating_mode_cmd="dhw_only",
        wp_force_dhw_cmd=True,
        wp_dhw_target_cmd=56,
        sonoff_cmd=False,
        eeprom_writes_24h=3,
    )

    # Single-point gate: default and explicit active_control=False -> 0 HA calls
    rep_default = await adapter.async_apply(
        plan_dhw, live_telemetry=tel, report=cc.DispatchReport()
    )
    assert rep_default.failed_steps == set()
    assert rep_default.sonoff is cc.DispatchOutcome.NOT_ATTEMPTED
    assert hass.services.calls == []
    rep_off = await adapter.async_apply(
        plan_dhw,
        live_telemetry=tel,
        report=cc.DispatchReport(),
        active_control=False,
    )
    assert rep_off.failed_steps == set()
    assert hass.services.calls == []

    # Live DHW dispatch: Sonoff off -> op_mode -> heatpump_state -> force_dhw -> target
    rep_dhw = await adapter.async_apply(
        plan_dhw,
        live_telemetry=tel,
        report=cc.DispatchReport(),
        active_control=True,
    )
    assert rep_dhw.failed_steps == set()
    assert rep_dhw.sonoff is cc.DispatchOutcome.SUCCEEDED
    assert rep_dhw.wp_operating_mode is cc.DispatchOutcome.SUCCEEDED
    assert rep_dhw.wp_heatpump is cc.DispatchOutcome.SUCCEEDED
    assert rep_dhw.wp_dhw_target is cc.DispatchOutcome.SUCCEEDED
    assert rep_dhw.wp_z1_target is cc.DispatchOutcome.NOT_ATTEMPTED
    assert rep_dhw.mhi_ac is cc.DispatchOutcome.NOT_ATTEMPTED
    call_keys = [
        (dom, srv, data.get("entity_id")) for dom, srv, data, _ in hass.services.calls
    ]
    assert call_keys == [
        ("switch", "turn_off", e.sonoff_dhw_heater_switch),
        ("select", "select_option", e.wp_operating_mode),
        ("switch", "turn_on", e.wp_heatpump_state_switch),
        ("switch", "turn_on", e.wp_force_dhw_switch),
        ("water_heater", "set_temperature", e.wp_water_heater),
    ]
    assert hass.services.calls[1][2]["option"] == "DHW only"

    # DHW safe (`Heat only`) dispatches BEFORE Sonoff ON
    hass.services.calls.clear()
    plan_leg = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.IDLE,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(sonoff_heater_on=True),
        wp_operating_mode_cmd="heat_only",
        sonoff_cmd=True,
    )
    rep_leg = await adapter.async_apply(
        plan_leg,
        live_telemetry=make_telemetry(wp_operating_mode="DHW only"),
        report=cc.DispatchReport(),
        active_control=True,
    )
    assert rep_leg.failed_steps == set()
    assert rep_leg.wp_operating_mode is cc.DispatchOutcome.SUCCEEDED
    assert rep_leg.sonoff is cc.DispatchOutcome.SUCCEEDED
    assert [
        (dom, srv, data.get("entity_id")) for dom, srv, data, _ in hass.services.calls
    ] == [
        ("select", "select_option", e.wp_operating_mode),
        ("switch", "turn_on", e.sonoff_dhw_heater_switch),
    ]

    # Z1 target write reports DispatchOutcome.SUCCEEDED on wp_z1_target
    rep_z1 = await adapter.async_apply(
        cc.ActuatorStepPlan(
            primary_activity=cc.PrimaryActivity.CV_HEATING,
            secondary_activity=cc.SecondaryActivity.IDLE,
            desired=make_desired(wp_z1_target_c=29),
            wp_z1_target_cmd=29,
        ),
        live_telemetry=make_telemetry(wp_operating_mode="Heat only"),
        report=cc.DispatchReport(),
        active_control=True,
    )
    assert rep_z1.failed_steps == set()
    assert rep_z1.wp_z1_target is cc.DispatchOutcome.SUCCEEDED


async def _apply_step(
    *,
    primary_activity: cc.PrimaryActivity = cc.PrimaryActivity.IDLE,
    secondary_activity: cc.SecondaryActivity = cc.SecondaryActivity.IDLE,
    desired: cc.DesiredActuatorState | None = None,
    tel: cc.ExecutionTelemetry | None = None,
    fail_on: tuple[str, str, Any] | None = None,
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
        primary_activity=primary_activity,
        secondary_activity=secondary_activity,
        desired=desired if desired is not None else make_desired(),
        **plan_kw,
    )
    report = await ha_actuator.ActuatorAdapter(hass, e).async_apply(
        plan,
        live_telemetry=tel or make_telemetry(ts_utc=now_utc),
        report=cc.DispatchReport(),
        active_control=True,
    )
    calls = [
        (dom, srv, data.get("entity_id")) for dom, srv, data, _ in hass.services.calls
    ]
    return frozenset(report.failed_steps), calls


@pytest.mark.anyio
async def test_actuator_adapter_all_four_hard_dependency_barriers() -> None:
    """Barriers 1-4 abort dependents, avoid deadhead, and keep `dhw_target` async."""
    now_utc = 1_770_000_000
    e = house_config.HOUSE_ENTITIES

    # Barrier 1: Sonoff turn_off fails -> abort WP DHW start (2.8+3 kW fuse mutex).
    failed1, calls1 = await _apply_step(
        primary_activity=cc.PrimaryActivity.DHW,
        tel=make_telemetry(dhw=_DHW_SONOFF_ON, wp_heatpump_on=False),
        fail_on=("switch", "turn_off", e.sonoff_dhw_heater_switch),
        sonoff_cmd=False,
        wp_operating_mode_cmd="dhw_only",
        wp_heatpump_cmd=True,
        wp_force_dhw_cmd=True,
    )
    assert failed1 == frozenset({"sonoff_off", "dhw_start"})
    assert calls1 == [("switch", "turn_off", e.sonoff_dhw_heater_switch)]

    # Barrier 2a: EC pump turn_off fails -> abort closing valves (no deadhead).
    wk_only_open = {zk: (zk is cc.ZoneKey.WK) for zk in cc.CANONICAL_ZONE_KEYS}
    failed2, calls2 = await _apply_step(
        secondary_activity=cc.SecondaryActivity.DRAINING,
        desired=make_desired(ec_pump_on=False),
        tel=make_telemetry(ec_pump_on=True, valve_open_by_zone=wk_only_open),
        fail_on=("switch", "turn_off", e.pump_secondary_switch),
        ec_pump_cmd=False,
        valve_cmds={cc.ZoneKey.WK: False},
    )
    assert failed2 == frozenset({"pump_off", "valves_close"})
    assert calls2 == [("switch", "turn_off", e.pump_secondary_switch)]

    # Barrier 2b: Stuck running pump (`ec_pump_cmd=None`) aborts closing last valve,
    # but permits closing one zone when another online valve remains open.
    failed2_stuck, calls2_stuck = await _apply_step(
        desired=make_desired(ec_pump_on=False),
        tel=make_telemetry(
            ts_utc=now_utc, ec_pump_on=True, valve_open_by_zone=wk_only_open
        ),
        ec_pump_cmd=None,
        valve_cmds={cc.ZoneKey.WK: False},
    )
    assert calls2_stuck == []
    assert "valves_close" in failed2_stuck

    failed2_partial, calls2_partial = await _apply_step(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        secondary_activity=cc.SecondaryActivity.CV_FLOW,
        desired=make_desired(ec_pump_on=True),
        tel=make_telemetry(
            ts_utc=now_utc,
            ec_pump_on=True,
            valve_open_by_zone={
                zk: (zk in (cc.ZoneKey.WK, cc.ZoneKey.BADKAMER))
                for zk in cc.CANONICAL_ZONE_KEYS
            },
        ),
        ec_pump_cmd=None,
        valve_cmds={cc.ZoneKey.BADKAMER: False},
    )
    assert failed2_partial == frozenset()
    assert ("switch", "turn_off", [e.valve_badkamer]) in calls2_partial

    # Barrier 3: Valve turn_on fails & no valve open -> abort EC pump start;
    # when another valve IS already open, Barrier 3 allows EC pump start.
    failed3, calls3 = await _apply_step(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        secondary_activity=cc.SecondaryActivity.CV_FLOW,
        desired=make_desired(ec_pump_on=True),
        tel=make_telemetry(ec_pump_on=False),
        fail_on=("switch", "turn_on", [e.valve_bg]),
        valve_cmds={cc.ZoneKey.WK: True},
        ec_pump_cmd=True,
    )
    assert failed3 == frozenset({"valves_open", "pump_on"})
    assert calls3 == [("switch", "turn_on", [e.valve_bg])]

    failed3b, calls3b = await _apply_step(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        secondary_activity=cc.SecondaryActivity.CV_FLOW,
        desired=make_desired(ec_pump_on=True),
        tel=make_telemetry(
            ec_pump_on=False,
            valve_open_by_zone={
                zk: (zk is cc.ZoneKey.BADKAMER) for zk in cc.CANONICAL_ZONE_KEYS
            },
        ),
        fail_on=("switch", "turn_on", [e.valve_bg]),
        valve_cmds={cc.ZoneKey.WK: True},
        ec_pump_cmd=True,
    )
    assert failed3b == frozenset({"valves_open"})
    assert ("switch", "turn_on", e.pump_secondary_switch) in calls3b

    # Barrier 4a: failed `select_option(heat_only)` (`dhw_safe`) blocks
    # `switch.turn_on(wp_heatpump_state_switch)` for CV (`z1_heat`) and `sonoff_on`.
    failed4a, calls4a = await _apply_step(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        desired=make_desired(sonoff_heater_on=True),
        tel=make_telemetry(wp_operating_mode="DHW only", wp_heatpump_on=False),
        fail_on=("select", "select_option", e.wp_operating_mode),
        wp_operating_mode_cmd="heat_only",
        wp_heatpump_cmd=True,
        sonoff_cmd=True,
    )
    assert failed4a == frozenset({"dhw_safe", "z1_heat", "sonoff_on"})
    assert calls4a == [("select", "select_option", e.wp_operating_mode)]

    # Barrier 4b: failed `hp_off` (`switch.turn_off(wp_heatpump_state_switch)`)
    # blocks `sonoff_on` (Phase-2 fuse mutex).
    failed4b, calls4b = await _apply_step(
        tel=make_telemetry(wp_operating_mode="DHW only", wp_heatpump_on=True),
        fail_on=("switch", "turn_off", e.wp_heatpump_state_switch),
        wp_heatpump_cmd=False,
        wp_operating_mode_cmd="heat_only",
        sonoff_cmd=True,
    )
    assert failed4b == frozenset({"hp_off", "sonoff_on"})
    assert calls4b == [
        ("switch", "turn_off", e.wp_heatpump_state_switch),
        ("select", "select_option", e.wp_operating_mode),
    ]

    # `dhw_target` runs in its own non-blocking bucket.
    failed_target, calls_target = await _apply_step(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        fail_on=("water_heater", "set_temperature", e.wp_water_heater),
        wp_dhw_target_cmd=56,
        wp_heatpump_cmd=True,
        sonoff_cmd=True,
    )
    assert failed_target == frozenset({"dhw_target"})
    assert calls_target == [
        ("water_heater", "set_temperature", e.wp_water_heater),
        ("switch", "turn_on", e.wp_heatpump_state_switch),
        ("switch", "turn_on", e.sonoff_dhw_heater_switch),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("alias_label", ["DHW", "Tank", "Tank only"])
async def test_actuator_adapter_operating_mode_dhw_aliases(
    alias_label: str,
) -> None:
    """HeishaMon `DHW` / `Tank` / `Tank only` operating-mode aliases resolve cleanly."""
    now_utc = 1_770_026_400
    e = house_config.HOUSE_ENTITIES
    hass = FakeHass()
    seed_house_states(hass, now_utc, entities=e)
    hass.states.set(
        e.wp_operating_mode,
        "Heat",
        {"options": ["Heat", alias_label]},
    )
    adapter = ha_actuator.ActuatorAdapter(hass, e)
    plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.DHW,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(),
        wp_operating_mode_cmd="dhw_only",
    )
    report = await adapter.async_apply(
        plan,
        live_telemetry=make_telemetry(ts_utc=now_utc, wp_operating_mode="Heat"),
        report=cc.DispatchReport(),
        active_control=True,
    )
    assert report.failed_steps == set()
    assert report.wp_operating_mode is cc.DispatchOutcome.SUCCEEDED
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
    monkeypatch.setattr(ha_actuator, "_ACTUATOR_CALL_TIMEOUT_S", 0.015)

    adapter = ha_actuator.ActuatorAdapter(hass, e)
    plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        secondary_activity=cc.SecondaryActivity.CV_FLOW,
        desired=make_desired(ec_pump_on=True),
        valve_cmds={cc.ZoneKey.WK: True},
        ec_pump_cmd=True,
    )
    report = await asyncio.wait_for(
        adapter.async_apply(
            plan,
            live_telemetry=make_telemetry(ts_utc=now_utc, ec_pump_on=False),
            report=cc.DispatchReport(),
            active_control=True,
        ),
        timeout=1.0,
    )
    assert "valves_open" in report.failed_steps
    assert "pump_on" in report.failed_steps


@pytest.mark.anyio
@pytest.mark.concurrency
async def test_actuator_apply_enforces_overall_deadline_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hanging service calls abort once overall apply deadline budget expires."""
    hass = FakeHass()
    seed_house_states(hass, 1_770_026_400)
    monkeypatch.setattr(ha_actuator, "_ACTUATOR_APPLY_BUDGET_S", 0.025)
    monkeypatch.setattr(ha_actuator, "_ACTUATOR_CALL_TIMEOUT_S", 0.015)

    calls = 0

    async def _slow_call(*_args: Any, **_kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.2)

    monkeypatch.setattr(hass.services, "async_call", _slow_call)
    e = house_config.HOUSE_ENTITIES
    hass.states.set(e.wp_heatpump_state_switch, "on")
    hass.states.set(e.wp_z1_climate, "heat", {"temperature": 28.0})

    adapter = ha_actuator.ActuatorAdapter(hass, entities=e)
    plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        secondary_activity=cc.SecondaryActivity.CV_FLOW,
        desired=make_desired(wp_z1_target_c=29, ec_pump_on=True),
        wp_heatpump_cmd=True,
        wp_z1_target_cmd=29,
        ec_pump_cmd=True,
        valve_cmds=dict.fromkeys(cc.CANONICAL_ZONE_KEYS, True),
    )
    telemetry = make_telemetry(
        ts_utc=1_770_026_400,
        wp_compressor_freq_hz=20.0,
        wp_outlet_temp_c=28.0,
        wp_heatpump_on=True,
        wp_z1_target_temp_c=28,
        t_buf_top_raw_c=28.0,
        t_buf_bot_raw_c=26.0,
    )

    t0 = time.monotonic()
    report = await adapter.async_apply(
        plan,
        live_telemetry=telemetry,
        report=cc.DispatchReport(),
        active_control=True,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert len(report.failed_steps) >= 1
    assert calls <= 3


@pytest.mark.anyio
async def test_actuator_adapter_dispatch_report_mhi_partial_timeout_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DispatchReport outcomes for MHI empty, clean, partial, timeout, cancel."""
    now_utc = 1_770_000_000
    e = house_config.HOUSE_ENTITIES

    # 1. Empty mhi_ac step (live already matches) -> NOT_ATTEMPTED
    hass_empty = FakeHass()
    seed_house_states(hass_empty, now_utc, entities=e)
    plan_ac = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.IDLE,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(),
        mhi_ac_cmd=cc.MhiAcCommand(
            hvac_mode="heat", target_temp_c=21.0, fan_mode="medium", swing_mode="lowest"
        ),
    )
    rep_empty = await ha_actuator.ActuatorAdapter(hass_empty, e).async_apply(
        plan_ac,
        live_telemetry=make_telemetry(
            ts_utc=now_utc,
            ac_hvac_mode="heat",
            ac_target_temp_c=21.0,
            ac_fan_mode="medium",
            ac_swing_mode="lowest",
        ),
        report=cc.DispatchReport(),
        active_control=True,
    )
    assert rep_empty.mhi_ac is cc.DispatchOutcome.NOT_ATTEMPTED
    assert rep_empty.failed_steps == set()

    # 2. All MHI calls fail cleanly -> FAILED_CLEAN
    hass_clean = FakeHass()
    seed_house_states(hass_clean, now_utc, entities=e)
    hass_clean.services.fail_predicate = lambda dom, _srv, _data: (
        HomeAssistantError("bridge down") if dom == "climate" else None
    )
    rep_clean = await ha_actuator.ActuatorAdapter(hass_clean, e).async_apply(
        plan_ac,
        live_telemetry=make_telemetry(ts_utc=now_utc, ac_hvac_mode="off"),
        report=cc.DispatchReport(),
        active_control=True,
    )
    assert rep_clean.mhi_ac is cc.DispatchOutcome.FAILED_CLEAN
    assert "mhi_ac" in rep_clean.failed_steps

    # 3. Partial MHI failure (call 1 succeeds, call 2 fails) -> UNCERTAIN
    hass_partial = FakeHass()
    seed_house_states(hass_partial, now_utc, entities=e)
    hass_partial.services.fail_predicate = lambda dom, srv, _data: (
        HomeAssistantError("temp write failed")
        if dom == "climate" and srv == "set_temperature"
        else None
    )
    rep_partial = await ha_actuator.ActuatorAdapter(hass_partial, e).async_apply(
        plan_ac,
        live_telemetry=make_telemetry(ts_utc=now_utc, ac_hvac_mode="off"),
        report=cc.DispatchReport(),
        active_control=True,
    )
    assert rep_partial.mhi_ac is cc.DispatchOutcome.UNCERTAIN
    assert "mhi_ac" in rep_partial.failed_steps

    # 4. Timeout during single MHI call -> UNCERTAIN
    hass_to = FakeHass()
    seed_house_states(hass_to, now_utc, entities=e)

    async def _timeout_call(*_args: Any, **_kwargs: Any) -> None:
        raise TimeoutError("bridge timeout")

    monkeypatch.setattr(hass_to.services, "async_call", _timeout_call)
    rep_to = await ha_actuator.ActuatorAdapter(hass_to, e).async_apply(
        cc.ActuatorStepPlan(
            primary_activity=cc.PrimaryActivity.IDLE,
            secondary_activity=cc.SecondaryActivity.IDLE,
            desired=make_desired(),
            mhi_ac_cmd=cc.MhiAcCommand(hvac_mode="off"),
        ),
        live_telemetry=make_telemetry(ts_utc=now_utc, ac_hvac_mode="heat"),
        report=cc.DispatchReport(),
        active_control=True,
    )
    assert rep_to.mhi_ac is cc.DispatchOutcome.UNCERTAIN
    assert "mhi_ac" in rep_to.failed_steps

    # 5. Mid-await CancelledError on call 2 after call 1 succeeded -> UNCERTAIN
    hass_cancel = FakeHass()
    seed_house_states(hass_cancel, now_utc, entities=e)
    orig_call = hass_cancel.services.async_call
    temp_entered = asyncio.Event()

    async def _cancel_on_temp(
        domain: str,
        service: str,
        service_data: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if domain == "climate" and service == "set_temperature":
            temp_entered.set()
            await asyncio.Event().wait()
        return await orig_call(domain, service, service_data, **kwargs)

    monkeypatch.setattr(hass_cancel.services, "async_call", _cancel_on_temp)
    live_report = cc.DispatchReport()
    task = asyncio.create_task(
        ha_actuator.ActuatorAdapter(hass_cancel, e).async_apply(
            plan_ac,
            live_telemetry=make_telemetry(ts_utc=now_utc, ac_hvac_mode="off"),
            report=live_report,
            active_control=True,
        )
    )
    await asyncio.wait_for(temp_entered.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1.0)
    assert live_report.mhi_ac is cc.DispatchOutcome.UNCERTAIN
    assert "mhi_ac" in live_report.failed_steps

    # 6. Mid-await CancelledError on Sonoff relay -> UNCERTAIN + failed_steps
    hass_wp_cancel = FakeHass()
    seed_house_states(hass_wp_cancel, now_utc, entities=e)
    wp_entered = asyncio.Event()

    async def _cancel_on_sonoff(
        domain: str,
        service: str,
        service_data: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if domain == "switch" and service == "turn_off":
            wp_entered.set()
            await asyncio.Event().wait()
        return await orig_call(domain, service, service_data, **kwargs)

    monkeypatch.setattr(hass_wp_cancel.services, "async_call", _cancel_on_sonoff)
    wp_report = cc.DispatchReport()
    wp_task = asyncio.create_task(
        ha_actuator.ActuatorAdapter(hass_wp_cancel, e).async_apply(
            cc.ActuatorStepPlan(
                primary_activity=cc.PrimaryActivity.IDLE,
                secondary_activity=cc.SecondaryActivity.IDLE,
                desired=make_desired(sonoff_heater_on=False),
                sonoff_cmd=False,
            ),
            live_telemetry=make_telemetry(ts_utc=now_utc, dhw=_DHW_SONOFF_ON),
            report=wp_report,
            active_control=True,
        )
    )
    await asyncio.wait_for(wp_entered.wait(), timeout=1.0)
    wp_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(wp_task, timeout=1.0)
    assert wp_report.sonoff is cc.DispatchOutcome.UNCERTAIN
    assert "sonoff_off" in wp_report.failed_steps

    # 7. Single-entity TimeoutError -> UNCERTAIN; expired apply deadline -> FAILED_CLEAN
    plan_z1 = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.CV_HEATING,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(wp_z1_target_c=29),
        wp_z1_target_cmd=29,
    )
    hass_z1_to = FakeHass()
    seed_house_states(hass_z1_to, now_utc, entities=e)
    monkeypatch.setattr(hass_z1_to.services, "async_call", _timeout_call)
    rep_z1_to = await ha_actuator.ActuatorAdapter(hass_z1_to, e).async_apply(
        plan_z1,
        live_telemetry=make_telemetry(ts_utc=now_utc, wp_operating_mode="Heat only"),
        report=cc.DispatchReport(),
        active_control=True,
    )
    assert rep_z1_to.wp_z1_target is cc.DispatchOutcome.UNCERTAIN
    assert "z1_heat" in rep_z1_to.failed_steps

    hass_z1_dl = FakeHass()
    seed_house_states(hass_z1_dl, now_utc, entities=e)
    monkeypatch.setattr(ha_actuator, "_ACTUATOR_APPLY_BUDGET_S", 0.0)
    rep_z1_dl = await ha_actuator.ActuatorAdapter(hass_z1_dl, e).async_apply(
        plan_z1,
        live_telemetry=make_telemetry(ts_utc=now_utc, wp_operating_mode="Heat only"),
        report=cc.DispatchReport(),
        active_control=True,
    )
    assert rep_z1_dl.wp_z1_target is cc.DispatchOutcome.FAILED_CLEAN
    assert "z1_heat" in rep_z1_dl.failed_steps
    assert hass_z1_dl.services.calls == []


@pytest.mark.anyio
async def test_coordinator_post_apply_confirm_and_retry_on_failed_mhi_and_dhw() -> None:
    """Failed MHI leaves confirmed state intact and retries cleanly; DHW self-heals."""
    now_utc = 1_770_026_400
    e = house_config.HOUSE_ENTITIES
    hass, _entry, coord = await async_make_coordinator(
        entry_id="rollback_entry", now_utc=now_utc, seed_house=True
    )
    await coord.async_config_entry_first_refresh()
    await coord.async_set_active_control(enabled=True)
    cancel_debounce(coord)

    # 1. Failing MHI climate.* call leaves confirmed `mhi_last_sent_cmd` intact
    coord._planner.last_control_intent = make_control_intent(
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
    assert coord._executor.mhi_guard.last_sent_cmd is None
    assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
    assert coord._executor.mhi_guard.override_until_utc is None

    # Next minute (past 15 s echo grace, AC still off): retries cleanly once recovered
    hass.services.fail_predicate = None
    hass.services.calls.clear()
    await coord.async_run_execution_tick(now_utc=now_utc + 60, mono_now=1060.0)
    assert coord._executor.mhi_guard.override_until_utc is None
    assert coord.runtime_state.overrides.mhi_override_until_utc is None
    assert coord._executor.mhi_guard.last_sent_cmd is not None
    assert coord._executor.mhi_guard.last_sent_cmd.hvac_mode == "heat"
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
    coord._executor.mhi_guard.clear_override()
    coord._planner.last_control_intent = make_control_intent(
        now_utc + 120,
        dhw_run_requested=True,
        dhw_force_pulse=True,
    )
    hass.services.fail_predicate = lambda dom, _srv, data: (
        HomeAssistantError("HeishaMon MQTT offline")
        if (
            (dom == "select" and data.get("entity_id") == e.wp_operating_mode)
            or (
                dom == "switch"
                and data.get("entity_id")
                in (e.wp_heatpump_state_switch, e.wp_force_dhw_switch)
            )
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
    assert step_retry.wp_operating_mode_cmd == "dhw_only"
    assert step_retry.wp_heatpump_cmd is None
    assert step_retry.wp_force_dhw_cmd is False
    assert any(
        dom == "select"
        and srv == "select_option"
        and data.get("entity_id") == e.wp_operating_mode
        and data.get("option") == "DHW only"
        for dom, srv, data, _ in hass.services.calls
    )

    # Once `DHW only` is confirmed in telemetry, next tick turns on heatpump_state.
    hass.states.set(
        e.wp_operating_mode,
        "DHW only",
        {"options": ["Heat only", "Heat+DHW", "DHW only", "Cool only"]},
    )
    hass.services.calls.clear()
    step_hp_on = await coord.async_run_execution_tick(
        now_utc=now_utc + 480, mono_now=2360.0
    )
    assert step_hp_on is not None
    assert step_hp_on.wp_operating_mode_cmd is None
    assert step_hp_on.wp_heatpump_cmd is True
    assert any(
        dom == "switch"
        and srv == "turn_on"
        and data.get("entity_id") == e.wp_heatpump_state_switch
        for dom, srv, data, _ in hass.services.calls
    )

    # Once `heatpump_state` is confirmed ON, next tick emits the Force DHW pulse.
    hass.states.set(e.wp_heatpump_state_switch, "on")
    hass.services.calls.clear()
    step_force = await coord.async_run_execution_tick(
        now_utc=now_utc + 540, mono_now=2420.0
    )
    assert step_force is not None
    assert step_force.wp_force_dhw_cmd is True
    assert any(
        dom == "switch"
        and srv == "turn_on"
        and data.get("entity_id") == e.wp_force_dhw_switch
        for dom, srv, data, _ in hass.services.calls
    )
    await coord.async_shutdown()
