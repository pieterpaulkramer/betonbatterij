"""Unit, regression, and domain-pipeline tests for domain execution & KPIs.

Covers `HpExecutionFSM` (global defrost veto + restart survival, stop/safety
EEPROM cap exemption, planned DHW defer, 228 s wax-valve overlap, planned DHW
min_off_s, 2-tick PVC debounce, Start-Kick + timeout, +0.50 °C step-down guard,
calibrated buffer harvesting + parallel DHW harvest, SUMMER_EXERCISE,
COOLING_PASSTHROUGH, SAFE_HOLD, restore_from_persistence), `MhiAcGuard`
(defrost freeze, restart safety, fan case normalization, post-override
reacquire, failed-command rollback, None sensor resilience), `kpi_tracker`
(EPEX/starts/comfort KPIs, ops-reset guard, midnight rollover, backward NTP
guard), and an end-to-end `planning_pipeline` (`run_planning_pipeline`,
`step_domain_execution`) test. Runs 100% offline in pure Python
(`"requirements": []`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, Literal

import pytest

from custom_components.betonbatterij.domain import (
    contracts,
    time_utils,
    zones,
)
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.control import (
    execution_pipeline,
    hp_guards,
)
from custom_components.betonbatterij.domain.control import (
    hp_execution_fsm as fsm_mod,
)
from custom_components.betonbatterij.domain.control import (
    mhi_ac_guard as mhi_mod,
)
from custom_components.betonbatterij.domain.planner import kpi_tracker
from custom_components.betonbatterij.domain.planner import planning_pipeline as pipe
from custom_components.betonbatterij.domain.twin import (
    cop_model,
    engine,
    priors,
)
from tests.conftest import utc_ts as _utc_ts

_CET = timezone(timedelta(hours=1))
_ES = cc.ExecutionState
_RC = cc.ReasonCode
_ZK = zones.ZoneKey
_VK = cc.ValveIntentKind
_MODE = cc.SystemMode
_OM = cc.OfficeMode

BASE_UTC: int = int(datetime(2026, 1, 15, 11, 0, tzinfo=UTC).timestamp())


def _mode_snap(
    mode: cc.SystemMode = _MODE.SLIM,
    *,
    cooling_active: bool = False,
) -> cc.EffectiveModeSnapshot:
    return cc.EffectiveModeSnapshot(
        configured_mode=mode,
        effective_mode=mode,
        cooling_active=cooling_active,
        manual_summer_lock=(mode is _MODE.ZOMER),
        reason=_RC.SUMMER if mode is _MODE.ZOMER else _RC.EPEX_CHARGING,
    )


def _office_intent(
    *,
    mode: cc.OfficeMode = _OM.OFF,
    hvac_mode: Literal["heat", "off"] = "off",
    target_temp_c: float | None = None,
    fan_mode: cc.FanModeLiteral = "quiet",
    send_command: bool = False,
) -> cc.OfficeAcIntent:
    return cc.OfficeAcIntent(
        mode=mode,
        hvac_mode=hvac_mode,
        target_temp_c=target_temp_c,
        fan_mode=fan_mode,
        swing_mode="lowest",
        request_floor_valve=False,
        send_command=send_command,
        override_respected=False,
        reason=_RC.ON_TARGET,
    )


def _zone_intents(
    open_zones: tuple[zones.ZoneKey, ...] = (),
    *,
    kind_override: Mapping[zones.ZoneKey, cc.ValveIntentKind] | None = None,
) -> dict[zones.ZoneKey, cc.ZoneIntent]:
    open_set = set(open_zones)
    out: dict[zones.ZoneKey, cc.ZoneIntent] = {}
    for zk in zones.CANONICAL_ZONE_KEYS:
        is_open = zk in open_set
        kind = (
            kind_override[zk]
            if kind_override is not None and zk in kind_override
            else (_VK.PRIMARY_DEMAND if is_open else _VK.OFF)
        )
        t_disp = 19.5 if zk is _ZK.WK else 18.5
        out[zk] = cc.ZoneIntent(
            zone_key=zk,
            kind=kind,
            valve_open=is_open,
            t_set_display_c=t_disp,
            t_set_internal_c=t_disp,
            reason=_RC.PRIMARY_DEMAND if is_open else _RC.ON_TARGET,
        )
    return out


def _intent(
    *,
    ts_utc: int = BASE_UTC,
    mode: cc.SystemMode = _MODE.SLIM,
    cv_run: bool = False,
    t_sup_c: int | None = 28,
    open_zones: tuple[zones.ZoneKey, ...] = (),
    dhw_run: bool = False,
    dhw_force_pulse: bool = False,
    dhw_target_c: int | None = None,
    legionella: bool = False,
    harvest_ok: bool = True,
    summer_ex: bool = False,
    office: cc.OfficeAcIntent | None = None,
    clear_ac_override: bool = False,
    kind_override: Mapping[zones.ZoneKey, cc.ValveIntentKind] | None = None,
) -> cc.ControlIntent:
    return cc.ControlIntent(
        generated_utc=ts_utc,
        mode=_mode_snap(mode),
        cv_run_requested=cv_run,
        t_sup_target_c=t_sup_c,
        dhw_run_requested=dhw_run,
        dhw_force_pulse=dhw_force_pulse,
        dhw_target_temp_c=dhw_target_c,
        legionella_heater_requested=legionella,
        buffer_harvesting_allowed=harvest_ok,
        summer_exercise_requested=summer_ex,
        zone_intents=_zone_intents(open_zones, kind_override=kind_override),
        office_ac_intent=office if office is not None else _office_intent(),
        clear_ac_override=clear_ac_override,
    )


def _tel(
    *,
    ts_utc: int = BASE_UTC,
    heishamon_online: bool = True,
    wp_heating_mode: str | None = "direct",
    wp_threeway_valve: Literal["Room", "Tank", "unknown"] = "Room",
    f_comp: float | None = 0.0,
    t_out_c: float | None = 26.0,
    t_in_c: float | None = 22.0,
    z1_mode: str | None = "off",
    z1_target: int | None = 28,
    op_mode: str | None = "Heat only",
    defrost: bool = False,
    wp_heater: bool = False,
    cooling: bool = False,
    dhw_target: float | None = 52.0,
    buf_top_raw: float | None = 29.0,
    buf_bot_raw: float | None = 24.0,
    dhw_top: float | None = 48.0,
    dhw_bot: float | None = 42.0,
    dhw_ntc: float | None = 47.0,
    dhw_top_fresh: bool = True,
    dhw_ntc_fresh: bool = True,
    pump: bool | None = False,
    sonoff_on: bool | None = False,
    sonoff_w: float | None = 0.0,
    open_valves: tuple[zones.ZoneKey, ...] = (),
    offline_manifolds: frozenset[zones.ManifoldNodeId] = frozenset(),
    t_air_overrides: Mapping[zones.ZoneKey, float | None] | None = None,
    t_surface_wk: float | None = 22.0,
    t_floor_wk: float | None = 23.0,
    t_floor_kt: float | None = 21.5,
    proxies: Mapping[str, float] | None = None,
    ac_mode: str | None = "off",
    ac_temp: float | None = 20.0,
    ac_fan: str | None = "quiet",
    ac_swing: str | None = "lowest",
    ac_defrost: bool = False,
) -> cc.ExecutionTelemetry:
    open_set = set(open_valves)
    airs: dict[zones.ZoneKey, float | None] = {
        zk: 19.0 for zk in zones.CANONICAL_ZONE_KEYS
    }
    if t_air_overrides:
        airs.update(t_air_overrides)
    dhw_live = cc.DhwLiveState(
        t_top_c=dhw_top,
        t_bot_c=dhw_bot,
        t_ntc_c=dhw_ntc,
        top_fresh=dhw_top_fresh,
        ntc_fresh=dhw_ntc_fresh,
        threeway_valve=wp_threeway_valve,
        heishamon_dhw_target_c=dhw_target,
        sonoff_heater_on=sonoff_on,
        wp_internal_heater_on=wp_heater,
        sonoff_power_w=sonoff_w,
    )
    return cc.ExecutionTelemetry(
        ts_utc=ts_utc,
        heishamon_online=heishamon_online,
        wp_heating_mode=wp_heating_mode,
        wp_compressor_freq_hz=f_comp,
        wp_outlet_temp_c=t_out_c,
        wp_inlet_temp_c=t_in_c,
        wp_z1_hvac_mode=z1_mode,
        wp_z1_target_temp_c=z1_target,
        wp_operating_mode=op_mode,
        wp_defrosting=defrost,
        wp_cooling_active=cooling,
        t_buf_top_raw_c=buf_top_raw,
        t_buf_bot_raw_c=buf_bot_raw,
        dhw=dhw_live,
        ec_pump_on=pump,
        valve_open_by_zone={zk: (zk in open_set) for zk in zones.CANONICAL_ZONE_KEYS},
        offline_manifolds=offline_manifolds,
        t_air_by_zone=airs,
        t_surface_wk_c=t_surface_wk,
        t_floor_wk_c=t_floor_wk,
        t_floor_kt_c=t_floor_kt,
        t_floor_proxies_c=dict(proxies) if proxies is not None else {},
        ac_hvac_mode=ac_mode,
        ac_target_temp_c=ac_temp,
        ac_fan_mode=ac_fan,
        ac_swing_mode=ac_swing,
        ac_defrosting=ac_defrost,
    )


def _boot_cv(
    fsm: fsm_mod.HpExecutionFSM,
    *,
    t_sup_c: int = 28,
    t_in_c: float = 22.0,
    open_zones: tuple[zones.ZoneKey, ...] = (_ZK.WK,),
    t0_mono: float = 0.0,
    t0_utc: int = BASE_UTC,
) -> tuple[float, int]:
    """Drives `fsm` cleanly from `IDLE_OFF` through `VALVE_PREOPEN` to `CV_RUNNING`."""
    it = _intent(ts_utc=t0_utc, cv_run=True, t_sup_c=t_sup_c, open_zones=open_zones)
    p0 = fsm.step(it, _tel(z1_target=t_sup_c, t_in_c=t_in_c), t0_utc, t0_mono)
    assert p0.fsm_state is _ES.VALVE_PREOPEN
    t1_m, t1_u = t0_mono + 228.0, t0_utc + 228
    p1 = fsm.step(
        it,
        _tel(
            z1_target=t_sup_c,
            t_in_c=t_in_c,
            f_comp=20.0,
            open_valves=open_zones,
            pump=False,
        ),
        t1_u,
        t1_m,
    )
    assert p1.fsm_state is _ES.CV_RUNNING
    return t1_m, t1_u


# ============================================================================
# 1. HpExecutionFSM — Defrost Veto, EEPROM Cap, Wax Overlap & State Machine
# ============================================================================


@pytest.mark.parametrize(
    "origin_state",
    [
        _ES.IDLE_OFF,
        _ES.VALVE_PREOPEN,
        _ES.CV_RUNNING,
        _ES.BUFFER_HARVEST,
        _ES.PUMP_STOP_DRAIN,
        _ES.SAFE_HOLD,
    ],
)
def test_fsm_global_defrost_veto_all_states_and_restart_survival(
    origin_state: cc.ExecutionState,
) -> None:
    """Priority-0 defrost veto works in every state and survives restart."""
    fsm = fsm_mod.HpExecutionFSM()
    fsm.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=origin_state,
            wp_currently_running=(origin_state is _ES.CV_RUNNING),
            run_started_utc=BASE_UTC - 600 if origin_state is _ES.CV_RUNNING else None,
        ),
        BASE_UTC,
        1000.0,
    )
    assert fsm.state is origin_state

    # Active defrost immediately freezes FSM into DEFROST_HOLD with 0 writes.
    it = _intent(
        cv_run=(origin_state in (_ES.VALVE_PREOPEN, _ES.CV_RUNNING)),
        open_zones=(_ZK.WK,),
    )
    tel_def = _tel(
        heishamon_online=(origin_state is not _ES.SAFE_HOLD),
        defrost=True,
        z1_mode="heat" if origin_state is _ES.CV_RUNNING else "off",
        pump=(origin_state in (_ES.CV_RUNNING, _ES.BUFFER_HARVEST)),
        open_valves=(_ZK.WK,) if origin_state is not _ES.IDLE_OFF else (),
    )
    p_def = fsm.step(it, tel_def, BASE_UTC + 60, 1060.0)
    assert p_def.fsm_state is _ES.DEFROST_HOLD
    assert _RC.DEFROST_ACTIVE in p_def.reasons
    assert p_def.wp_z1_mode_cmd is None
    assert p_def.ec_pump_cmd is None
    assert dict(p_def.valve_cmds) == {}

    # Defrost ends at t = 1120 -> 300 s recovery hold, exports defrost_ended_utc.
    tel_rec = replace(tel_def, wp_defrosting=False)
    p_end0 = fsm.step(it, tel_rec, BASE_UTC + 120, 1120.0)
    assert p_end0.fsm_state is _ES.DEFROST_HOLD
    exp = fsm.export_persistence(utc_now=BASE_UTC + 120, mono_now=1120.0)
    assert exp.defrost_ended_utc == BASE_UTC + 120

    # Restart 120 s after defrost ended: conservative -60 s margin keeps DEFROST_HOLD!
    if origin_state is _ES.CV_RUNNING:
        fsm_re = fsm_mod.HpExecutionFSM()
        fsm_re.restore_from_persistence(
            exp,
            BASE_UTC + 240,
            2000.0,
            live_telemetry=_tel(
                z1_mode="heat", f_comp=25.0, pump=True, open_valves=(_ZK.WK,)
            ),
        )
        assert fsm_re.state is _ES.DEFROST_HOLD

    # Still held at +299 s, releases cleanly at +300 s.
    p_299 = fsm.step(it, tel_rec, BASE_UTC + 419, 1419.0)
    assert p_299.fsm_state is _ES.DEFROST_HOLD
    p_300 = fsm.step(it, tel_rec, BASE_UTC + 420, 1420.0)
    assert p_300.fsm_state is not _ES.DEFROST_HOLD


def test_fsm_stop_and_safety_commands_exempt_from_eeprom_cap() -> None:
    """Stop/safety writes (`z1='off'`, DHW-off, PVC stop) bypass the 40/24h cap."""
    opts = cc.UserPlannerOptions(eeprom_daily_cap=40, min_run_s=60)
    full_log = tuple(BASE_UTC - 100 - i for i in range(40))

    # 1. Non-safety start blocked at 40/40 cap.
    fsm_blk = fsm_mod.HpExecutionFSM(opts)
    fsm_blk.restore_from_persistence(
        cc.ExecutionPersistenceState(eeprom_write_timestamps_24h=full_log),
        BASE_UTC,
        1000.0,
    )
    fsm_blk.step(_intent(cv_run=True, open_zones=(_ZK.WK,)), _tel(), BASE_UTC, 1000.0)
    p_blk = fsm_blk.step(
        _intent(cv_run=True, open_zones=(_ZK.WK,)),
        _tel(open_valves=(_ZK.WK,), z1_mode="off", t_in_c=20.0),
        BASE_UTC + 228,
        1228.0,
    )
    assert p_blk.eeprom_cap_hit is True
    assert p_blk.eeprom_warning is True
    assert p_blk.wp_z1_mode_cmd is None  # Blocked by cap!

    # 2. CV stop (z1="off") & PVC emergency stop bypass the 40/40 cap!
    fsm_stop = fsm_mod.HpExecutionFSM(opts)
    fsm_stop.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.CV_RUNNING,
            wp_currently_running=True,
            run_started_utc=BASE_UTC - 600,
            eeprom_write_timestamps_24h=full_log,
        ),
        BASE_UTC,
        1000.0,
    )
    p_pvc = fsm_stop.step(
        _intent(cv_run=True, open_zones=(_ZK.WK,)),
        _tel(
            z1_mode="heat",
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK,),
            t_surface_wk=27.2,
        ),
        BASE_UTC + 60,
        1060.0,
    )
    assert p_pvc.wp_z1_mode_cmd == "off"
    assert p_pvc.fsm_state in (_ES.BUFFER_HARVEST, _ES.PUMP_STOP_DRAIN)

    # 3. DHW stop (op_mode="heat_only") bypasses the 40/40 cap!
    fsm_dhw = fsm_mod.HpExecutionFSM(opts)
    fsm_dhw.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.DHW_RUNNING,
            eeprom_write_timestamps_24h=full_log,
        ),
        BASE_UTC,
        1000.0,
    )
    p_dhw_off = fsm_dhw.step(
        _intent(dhw_run=False),
        _tel(wp_threeway_valve="Room", op_mode="Heat+DHW"),
        BASE_UTC + 60,
        1060.0,
    )
    assert p_dhw_off.wp_operating_mode_cmd == "heat_only"
    assert p_dhw_off.fsm_state is _ES.IDLE_OFF


def test_fsm_defer_planned_dhw_blocks_start_from_idle() -> None:
    """`defer_planned_dhw=True` blocks planned DHW start from IDLE_OFF."""
    fsm = fsm_mod.HpExecutionFSM()

    # defer_planned_dhw=True prevents planned DHW start from IDLE_OFF.
    p_def = fsm.step(
        _intent(dhw_run=True),
        _tel(wp_threeway_valve="Room", op_mode="Heat only"),
        BASE_UTC,
        0.0,
        defer_planned_dhw=True,
    )
    assert p_def.fsm_state is _ES.IDLE_OFF
    assert p_def.wp_operating_mode_cmd is None


def test_fsm_wax_overlap_dhw_min_off_and_pvc_debounce() -> None:
    """Verifies 228 s wax-valve overlap, DHW min_off_s, and 2-tick PVC debounce."""
    opts = cc.UserPlannerOptions(min_run_s=60, min_off_s=1200)
    fsm = fsm_mod.HpExecutionFSM(opts)
    t_cv, u_cv = _boot_cv(fsm, open_zones=(_ZK.WK,))

    # Live zone switch wk -> slaapkamer while pump is ON keeps wk open for
    # >= 228 s while slaapkamer opens, then closes wk cleanly at +228 s!
    it_sw = _intent(cv_run=True, t_sup_c=28, open_zones=(_ZK.SLAAPKAMER,))
    p_sw0 = fsm.step(
        it_sw,
        _tel(z1_mode="heat", f_comp=25.0, pump=True, open_valves=(_ZK.WK,)),
        u_cv + 60,
        t_cv + 60.0,
    )
    assert dict(p_sw0.valve_cmds) == {_ZK.SLAAPKAMER: True}  # wk NOT closed yet!

    p_sw227 = fsm.step(
        it_sw,
        _tel(
            z1_mode="heat",
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
        ),
        u_cv + 287,
        t_cv + 287.0,
    )
    assert _ZK.WK not in p_sw227.valve_cmds

    p_sw228 = fsm.step(
        it_sw,
        _tel(
            z1_mode="heat",
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
        ),
        u_cv + 288,
        t_cv + 288.0,
    )
    assert dict(p_sw228.valve_cmds) == {_ZK.WK: False}

    # Live 2-tick PVC debounce (> 27.0 °C & < 27.1 °C).
    # Single spike (27.05) -> stays CV_RUNNING; drop to 26.95 resets counter;
    # two consecutive 27.05 ticks -> trips stop!
    tel_base = _tel(z1_mode="heat", f_comp=25.0, pump=True, open_valves=(_ZK.WK,))
    it_wk = _intent(cv_run=True, t_sup_c=28, open_zones=(_ZK.WK,))
    assert (
        fsm.step(
            it_wk, replace(tel_base, t_surface_wk_c=27.05), u_cv + 360, t_cv + 360.0
        ).fsm_state
        is _ES.CV_RUNNING
    )
    assert (
        fsm.step(
            it_wk, replace(tel_base, t_surface_wk_c=26.95), u_cv + 420, t_cv + 420.0
        ).fsm_state
        is _ES.CV_RUNNING
    )
    assert (
        fsm.step(
            it_wk, replace(tel_base, t_surface_wk_c=27.05), u_cv + 480, t_cv + 480.0
        ).fsm_state
        is _ES.CV_RUNNING
    )
    p_pvc2 = fsm.step(
        it_wk,
        replace(tel_base, t_surface_wk_c=27.05, t_buf_top_raw_c=24.0),
        u_cv + 540,
        t_cv + 540.0,
    )
    assert p_pvc2.wp_z1_mode_cmd == "off"
    assert p_pvc2.fsm_state is _ES.PUMP_STOP_DRAIN

    # Drain finishes at +5 s -> MIN_OFF_COOLDOWN; blocks planned DHW until min_off_s!
    p_dr = fsm.step(
        _intent(dhw_run=True),
        _tel(z1_mode="off", pump=False, open_valves=(_ZK.WK,)),
        u_cv + 545,
        t_cv + 545.0,
    )
    assert p_dr.fsm_state is _ES.MIN_OFF_COOLDOWN
    p_wait = fsm.step(
        _intent(dhw_run=True),
        _tel(z1_mode="off", pump=False),
        u_cv + 1000,
        t_cv + 1000.0,
    )
    assert p_wait.fsm_state is _ES.MIN_OFF_COOLDOWN
    assert _RC.MIN_OFF_COOLDOWN in p_wait.reasons
    assert p_wait.wp_operating_mode_cmd is None

    # After min_off_s (1200 s from t_cv + 540 = t_cv + 1740): DHW starts cleanly!
    p_go = fsm.step(
        _intent(dhw_run=True, dhw_force_pulse=True, dhw_target_c=56),
        _tel(z1_mode="off", pump=False, dhw_target=52.0),
        u_cv + 1740,
        t_cv + 1740.0,
    )
    assert p_go.fsm_state is _ES.DHW_RUNNING
    assert p_go.wp_operating_mode_cmd == "heat_dhw"
    assert p_go.wp_force_dhw_cmd is True
    assert p_go.wp_dhw_target_cmd == 56

    # Also verify planned DHW min_off_s block from BUFFER_HARVEST!
    fsm_bh = fsm_mod.HpExecutionFSM(opts)
    t_bh_cv, u_bh_cv = _boot_cv(fsm_bh, open_zones=(_ZK.WK,))
    p_bh = fsm_bh.step(
        _intent(cv_run=False),
        _tel(
            z1_mode="heat",
            f_comp=20.0,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=30.0,
        ),
        u_bh_cv + 60,
        t_bh_cv + 60.0,
    )
    assert p_bh.fsm_state is _ES.BUFFER_HARVEST
    p_bh_dhw = fsm_bh.step(
        _intent(dhw_run=True),
        _tel(z1_mode="off", pump=True, open_valves=(_ZK.WK,), buf_top_raw=30.0),
        u_bh_cv + 120,
        t_bh_cv + 120.0,
    )
    assert p_bh_dhw.fsm_state is _ES.BUFFER_HARVEST
    assert _RC.MIN_OFF_COOLDOWN in p_bh_dhw.reasons
    assert p_bh_dhw.wp_operating_mode_cmd is None


def test_fsm_start_kick_timeout_stepdown_guard_and_stepup() -> None:
    """Tests Start-Kick calc/120s confirm/900s timeout (harvest/drain) & +0.5 °C."""
    assert hp_guards.compute_start_kick_target_c(26, 24.5) == 28
    assert hp_guards.compute_start_kick_target_c(26, 31.5) == 34

    # 1. Start-Kick -> 120 s confirm -> CV_RUNNING -> +0.5 °C / 300 s step-down/up.
    fsm = fsm_mod.HpExecutionFSM()
    it26 = _intent(cv_run=True, t_sup_c=26, open_zones=(_ZK.WK,))
    fsm.step(it26, _tel(z1_target=26), BASE_UTC, 0.0)
    p_k = fsm.step(
        it26,
        _tel(z1_mode="off", z1_target=26, t_in_c=26.5, open_valves=(_ZK.WK,)),
        BASE_UTC + 228,
        228.0,
    )
    assert p_k.fsm_state is _ES.START_KICK
    assert p_k.wp_z1_target_cmd == 30  # ceil(26.5 + 3.5) = 30

    # Confirm compressor >= 15 Hz for 120 s (288 -> 408 s).
    tel30 = _tel(
        z1_mode="heat", z1_target=30, f_comp=30.0, pump=True, open_valves=(_ZK.WK,)
    )
    assert fsm.step(it26, tel30, BASE_UTC + 288, 288.0).fsm_state is _ES.START_KICK
    assert fsm.step(it26, tel30, BASE_UTC + 408, 408.0).fsm_state is _ES.CV_RUNNING

    # T_out = 30.75 (> 30.50) blocks step-down; T_out = 30.50 steps -1 °C to 29;
    # +299 s blocked; +300 s steps -1 °C to 28; step-up to 33 jumps directly!
    assert (
        fsm.step(
            it26, replace(tel30, wp_outlet_temp_c=30.75), BASE_UTC + 468, 468.0
        ).wp_z1_target_cmd
        is None
    )
    assert (
        fsm.step(
            it26, replace(tel30, wp_outlet_temp_c=30.50), BASE_UTC + 500, 500.0
        ).wp_z1_target_cmd
        == 29
    )
    tel29 = replace(tel30, wp_z1_target_temp_c=29, wp_outlet_temp_c=29.40)
    assert fsm.step(it26, tel29, BASE_UTC + 799, 799.0).wp_z1_target_cmd is None
    assert fsm.step(it26, tel29, BASE_UTC + 800, 800.0).wp_z1_target_cmd == 28
    p_up = fsm.step(
        _intent(cv_run=True, t_sup_c=38, open_zones=(_ZK.WK,)),
        replace(tel29, wp_z1_target_temp_c=28),
        BASE_UTC + 1800,
        1800.0,
    )
    assert p_up.wp_z1_target_cmd == 34  # Direct step-up clamped to t_sup_max_c=34

    # 2. Start-Kick 900 s timeout: warm -> BUFFER_HARVEST; cold -> PUMP_STOP_DRAIN.
    for buf_raw, exp_state in ((32.0, _ES.BUFFER_HARVEST), (23.0, _ES.PUMP_STOP_DRAIN)):
        f_to = fsm_mod.HpExecutionFSM()
        f_to.step(it26, _tel(z1_target=26), BASE_UTC, 0.0)
        f_to.step(
            it26,
            _tel(z1_mode="off", z1_target=26, t_in_c=26.5, open_valves=(_ZK.WK,)),
            BASE_UTC + 228,
            228.0,
        )
        p_to = f_to.step(
            it26,
            _tel(
                z1_mode="heat",
                z1_target=30,
                t_in_c=26.5,
                f_comp=0.0,
                pump=True,
                open_valves=(_ZK.WK,),
                buf_top_raw=buf_raw,
                t_floor_wk=23.0,
            ),
            BASE_UTC + 228 + 900,
            228.0 + 900.0,
        )
        assert p_to.fsm_state is exp_state
        assert p_to.wp_z1_mode_cmd == "off"


def test_fsm_buffer_harvest_offsets_parallel_dhw_summer_cooling_safehold() -> None:
    """Tests calibrated buffer harvest, parallel DHW, summer, cooling & SAFE_HOLD."""
    # Buffer floor ref hierarchy: wk -> kt -> flow-weighted proxy -> max(air)+1.
    tel_ref = _tel(
        t_floor_wk=23.2,
        t_floor_kt=21.4,
        proxies={"slaapkamer": 20.0, "badkamer": 22.0},
        t_air_overrides={_ZK.LOGEERKAMER: 18.5},
    )
    assert hp_guards.compute_buffer_floor_ref_c(
        [_ZK.WK, _ZK.KANTOOR], tel_ref
    ) == pytest.approx(23.2)
    assert hp_guards.compute_buffer_floor_ref_c(
        [_ZK.KANTOOR], tel_ref
    ) == pytest.approx(21.4)
    assert hp_guards.compute_buffer_floor_ref_c(
        [_ZK.SLAAPKAMER, _ZK.BADKAMER], tel_ref, {"slaapkamer": 3.0, "badkamer": 1.0}
    ) == pytest.approx(20.5)
    assert hp_guards.compute_buffer_floor_ref_c(
        [_ZK.LOGEERKAMER], tel_ref
    ) == pytest.approx(19.5)

    # Calibrated buffer_offsets (-0.8 °C) pulls raw 25.0 -> cal 24.2 °C <= 23.0 + 1.5,
    # triggering 60 s debounce stop -> PUMP_STOP_DRAIN!
    opts = cc.UserPlannerOptions(min_run_s=60, min_off_s=1200)
    fsm = fsm_mod.HpExecutionFSM(opts)
    t_cv, u_cv = _boot_cv(fsm, open_zones=(_ZK.WK,))
    neg_off = contracts.BufferSensorOffsets(
        buf_top_offset_c=-0.8, buf_bot_offset_c=-0.3
    )

    # Enter BUFFER_HARVEST with warm calibrated buffer (raw 28.0 - 0.8 = 27.2 > 24.5).
    p_h = fsm.step(
        _intent(cv_run=False),
        _tel(
            z1_mode="heat",
            f_comp=20.0,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=28.0,
        ),
        u_cv + 60,
        t_cv + 60.0,
        buffer_offsets=neg_off,
    )
    assert p_h.fsm_state is _ES.BUFFER_HARVEST

    # Parallel secondary harvest during DHW_RUNNING!
    p_par = fsm.step(
        _intent(dhw_run=False),
        _tel(
            wp_threeway_valve="Tank",
            f_comp=30.0,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=28.0,
        ),
        u_cv + 120,
        t_cv + 120.0,
        buffer_offsets=neg_off,
    )
    assert p_par.fsm_state is _ES.DHW_RUNNING
    assert fsm.secondary_harvest_active is True

    # Buffer drops to raw 25.0 (cal 24.2 <= 24.5): holds 59 s, stops sec pump at 60 s!
    assert (
        fsm.step(
            _intent(dhw_run=False),
            _tel(
                wp_threeway_valve="Tank",
                f_comp=30.0,
                pump=True,
                open_valves=(_ZK.WK,),
                buf_top_raw=25.0,
            ),
            u_cv + 180,
            t_cv + 180.0,
            buffer_offsets=neg_off,
        ).ec_pump_cmd
        is None
    )
    p_sec_stop = fsm.step(
        _intent(dhw_run=False),
        _tel(
            wp_threeway_valve="Tank",
            f_comp=30.0,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=25.0,
        ),
        u_cv + 240,
        t_cv + 240.0,
        buffer_offsets=neg_off,
    )
    assert p_sec_stop.fsm_state is _ES.DHW_RUNNING
    assert p_sec_stop.ec_pump_cmd is False
    assert fsm.secondary_harvest_active is False

    # SUMMER_EXERCISE: 240 s preopen -> 300 s pump -> PUMP_STOP_DRAIN + 7d stamp.
    f_ex = fsm_mod.HpExecutionFSM()
    it_ex = _intent(mode=_MODE.ZOMER, summer_ex=True)
    assert f_ex.step(it_ex, _tel(), BASE_UTC, 0.0).fsm_state is _ES.SUMMER_EXERCISE
    p_p = f_ex.step(
        it_ex, _tel(open_valves=zones.CANONICAL_ZONE_KEYS), BASE_UTC + 240, 240.0
    )
    assert p_p.ec_pump_cmd is True
    p_done = f_ex.step(
        it_ex,
        _tel(pump=True, open_valves=zones.CANONICAL_ZONE_KEYS),
        BASE_UTC + 540,
        540.0,
    )
    assert p_done.fsm_state is _ES.PUMP_STOP_DRAIN
    assert (
        f_ex.export_persistence(
            utc_now=BASE_UTC + 540, mono_now=540.0
        ).last_summer_exercise_utc
        == BASE_UTC + 540
    )

    # COOLING_PASSTHROUGH & SAFE_HOLD (heating_mode_mismatch + PVC stop) + restore.
    f_sc = fsm_mod.HpExecutionFSM()
    assert (
        f_sc.step(_intent(), _tel(cooling=True), BASE_UTC, 0.0).fsm_state
        is _ES.COOLING_PASSTHROUGH
    )
    p_sh = f_sc.step(
        _intent(),
        _tel(wp_heating_mode="compensation", z1_mode="heat", t_surface_wk=27.2),
        BASE_UTC + 60,
        60.0,
    )
    assert p_sh.fsm_state is _ES.SAFE_HOLD
    assert p_sh.heating_mode_mismatch is True
    assert p_sh.wp_z1_mode_cmd == "off"  # PVC safety stop even in SAFE_HOLD!
    assert f_sc.step(_intent(), _tel(), BASE_UTC + 120, 120.0).fsm_state is _ES.IDLE_OFF

    # restore_from_persistence with live telemetry covers Tank, Harvest & Cooling.
    f_r = fsm_mod.HpExecutionFSM()
    f_r.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.DHW_RUNNING, harvest_started_utc=BASE_UTC - 60
        ),
        BASE_UTC,
        500.0,
        live_telemetry=_tel(
            wp_threeway_valve="Tank", f_comp=30.0, pump=True, open_valves=(_ZK.WK,)
        ),
    )
    assert f_r.state is _ES.DHW_RUNNING
    assert f_r.secondary_harvest_active is True
    f_r.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.BUFFER_HARVEST, harvest_started_utc=BASE_UTC - 60
        ),
        BASE_UTC,
        500.0,
        live_telemetry=_tel(pump=True, open_valves=(_ZK.WK,)),
    )
    assert f_r.state is _ES.BUFFER_HARVEST


def test_fsm_dhw_1min_exit_via_dhw_seen_tank_and_no_stale_reentry() -> None:
    """Tank -> Room exits immediately on stale 15m intent without re-entry."""
    opts = cc.UserPlannerOptions(min_off_s=1200)
    fsm = fsm_mod.HpExecutionFSM(opts)
    mhi = mhi_mod.MhiAcGuard()
    dhw_rt = cc.DhwRuntimeState()
    stale_intent = _intent(ts_utc=BASE_UTC, dhw_run=True, dhw_force_pulse=True)

    # Tick 0: enters DHW_RUNNING while 3-way valve is still Room; dhw_seen_tank=False.
    r0 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        dhw_rt,
        stale_intent,
        _tel(ts_utc=BASE_UTC, wp_threeway_valve="Room", op_mode="Heat only"),
        opts,
        BASE_UTC,
        0.0,
    )
    assert r0.step_plan.fsm_state is _ES.DHW_RUNNING
    assert fsm.dhw_seen_tank is False
    assert r0.step_plan.wp_operating_mode_cmd == "heat_dhw"
    assert r0.step_plan.wp_force_dhw_cmd is True

    # Tick 1 (+60 s): 3-way valve moves to Tank -> dhw_seen_tank latches True.
    r1 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        r0.dhw_runtime,
        stale_intent,
        _tel(
            ts_utc=BASE_UTC + 60,
            wp_threeway_valve="Tank",
            op_mode="Heat+DHW",
            f_comp=35.0,
        ),
        opts,
        BASE_UTC + 60,
        60.0,
    )
    assert r1.step_plan.fsm_state is _ES.DHW_RUNNING
    assert fsm.dhw_seen_tank is True
    assert r1.dhw_runtime.last_dhw_completed_utc is None

    # Tick 2 (+120 s): Tank -> Room while stale intent STILL has dhw_run_requested!
    # Must exit immediately, emit heat_only, and stamp last_dhw_completed_utc!
    r2 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        r1.dhw_runtime,
        stale_intent,
        _tel(
            ts_utc=BASE_UTC + 120,
            wp_threeway_valve="Room",
            op_mode="Heat+DHW",
            f_comp=0.0,
            dhw_top=52.0,
            dhw_ntc=51.5,
        ),
        opts,
        BASE_UTC + 120,
        120.0,
    )
    assert r2.step_plan.fsm_state is _ES.MIN_OFF_COOLDOWN
    assert r2.step_plan.wp_operating_mode_cmd == "heat_only"
    assert fsm.dhw_seen_tank is False
    assert r2.dhw_runtime.last_dhw_completed_utc == BASE_UTC + 120

    # Tick 3 (+180 s, next minute with same stale intent): stays out of DHW_RUNNING.
    r3 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        r2.dhw_runtime,
        stale_intent,
        _tel(ts_utc=BASE_UTC + 180, wp_threeway_valve="Room", op_mode="Heat only"),
        opts,
        BASE_UTC + 180,
        180.0,
    )
    assert r3.step_plan.fsm_state is _ES.MIN_OFF_COOLDOWN
    assert r3.step_plan.wp_operating_mode_cmd is None

    # Tick 4 (+1320 s, cooldown expired, STILL same stale intent.generated_utc):
    # transitions to IDLE_OFF and does NOT re-enter DHW_RUNNING!
    r4 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        r3.dhw_runtime,
        stale_intent,
        _tel(ts_utc=BASE_UTC + 1320, wp_threeway_valve="Room", op_mode="Heat only"),
        opts,
        BASE_UTC + 1320,
        1320.0,
    )
    assert r4.step_plan.fsm_state is _ES.IDLE_OFF
    assert r4.step_plan.wp_operating_mode_cmd is None
    assert r4.step_plan.wp_force_dhw_cmd is False

    # Tick 5 (+1380 s): a brand-new planning tick (new generated_utc) clears the guard.
    fresh_intent = _intent(ts_utc=BASE_UTC + 900, dhw_run=True, dhw_force_pulse=True)
    r5 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        r4.dhw_runtime,
        fresh_intent,
        _tel(ts_utc=BASE_UTC + 1380, wp_threeway_valve="Room", op_mode="Heat only"),
        opts,
        BASE_UTC + 1380,
        1380.0,
    )
    assert r5.step_plan.fsm_state is _ES.DHW_RUNNING
    assert r5.step_plan.wp_operating_mode_cmd == "heat_dhw"


def test_fsm_same_tick_min_off_to_dhw_single_eeprom_and_heattank_norm() -> None:
    """Same-tick MIN_OFF -> DHW uses <= 1 EEPROM write; normalizes `heat+tank`."""
    # Operating-mode normalization for HeishaMon "heat+tank" / "heattank" labels.
    assert hp_guards.normalize_operating_mode("heat+tank") == "heat_dhw"
    assert hp_guards.normalize_operating_mode("Heat+Tank") == "heat_dhw"
    assert hp_guards.normalize_operating_mode("heattank") == "heat_dhw"
    assert hp_guards.normalize_operating_mode("Heat Tank") == "heat_dhw"

    # Case 1: Same-tick cooldown expiry transitions MIN_OFF -> IDLE_OFF -> DHW_RUNNING
    # and counts strictly ONE EEPROM write for `op_mode="heat_dhw"`.
    opts = cc.UserPlannerOptions(min_off_s=1200)
    fsm1 = fsm_mod.HpExecutionFSM(opts)
    fsm1.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.MIN_OFF_COOLDOWN,
            run_stopped_utc=BASE_UTC - 1260,
        ),
        BASE_UTC,
        1260.0,
    )
    p1 = fsm1.step(
        _intent(dhw_run=True, dhw_force_pulse=True),
        _tel(z1_mode="off", op_mode="Heat only", wp_threeway_valve="Room"),
        BASE_UTC,
        1260.0,
    )
    assert p1.fsm_state is _ES.DHW_RUNNING
    assert p1.wp_operating_mode_cmd == "heat_dhw"
    assert p1.eeprom_writes_24h == 1

    # Case 2: Already in "Heat+Tank" during MIN_OFF -> DHW_RUNNING writes 0 op_mode
    # EEPROM commands (normalized == "heat_dhw") and at most 1 z1_mode="off" write!
    fsm2 = fsm_mod.HpExecutionFSM(opts)
    fsm2.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.MIN_OFF_COOLDOWN,
            run_stopped_utc=BASE_UTC - 1260,
        ),
        BASE_UTC,
        1260.0,
    )
    p2 = fsm2.step(
        _intent(dhw_run=True),
        _tel(z1_mode="heat", op_mode="Heat+Tank", wp_threeway_valve="Room"),
        BASE_UTC,
        1260.0,
    )
    assert p2.fsm_state is _ES.DHW_RUNNING
    assert p2.wp_operating_mode_cmd is None
    assert p2.wp_z1_mode_cmd == "off"
    assert p2.eeprom_writes_24h == 1

    # Case 3: External Tank activation in MIN_OFF_COOLDOWN -> DHW_RUNNING (<= 1 write).
    fsm3 = fsm_mod.HpExecutionFSM(opts)
    fsm3.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.MIN_OFF_COOLDOWN,
            run_stopped_utc=BASE_UTC - 300,
        ),
        BASE_UTC,
        300.0,
    )
    p3 = fsm3.step(
        _intent(dhw_run=False),
        _tel(z1_mode="heat", op_mode="heattank", wp_threeway_valve="Tank"),
        BASE_UTC,
        300.0,
    )
    assert p3.fsm_state is _ES.DHW_RUNNING
    assert p3.wp_z1_mode_cmd == "off"
    assert p3.eeprom_writes_24h == 1


def test_fsm_rollback_failed_steps_dhw_start_and_z1_heat() -> None:
    """`rollback_failed_steps` restores Force DHW, EEPROM budget, and Z1 throttle."""
    # 1. `"dhw_start"` dispatch failure restores EEPROM & retries Force DHW pulse!
    fsm_dhw = fsm_mod.HpExecutionFSM()
    it_dhw = _intent(ts_utc=BASE_UTC, dhw_run=True, dhw_force_pulse=True)
    p_try1 = fsm_dhw.step(
        it_dhw,
        _tel(ts_utc=BASE_UTC, op_mode="Heat only", wp_threeway_valve="Room"),
        BASE_UTC,
        0.0,
    )
    assert p_try1.fsm_state is _ES.DHW_RUNNING
    assert p_try1.wp_operating_mode_cmd == "heat_dhw"
    assert p_try1.wp_force_dhw_cmd is True
    assert p_try1.eeprom_writes_24h == 1

    fsm_dhw.rollback_failed_steps(frozenset({"dhw_start"}))
    assert len(fsm_dhw.export_persistence().eeprom_write_timestamps_24h) == 0

    p_try2 = fsm_dhw.step(
        it_dhw,
        _tel(ts_utc=BASE_UTC + 60, op_mode="Heat only", wp_threeway_valve="Room"),
        BASE_UTC + 60,
        60.0,
    )
    assert p_try2.fsm_state is _ES.DHW_RUNNING
    assert p_try2.wp_operating_mode_cmd == "heat_dhw"
    assert p_try2.wp_force_dhw_cmd is True
    assert p_try2.eeprom_writes_24h == 1

    # 2. `"z1_heat"` dispatch failure restores EEPROM & clears Z1 throttle for retry!
    opts = cc.UserPlannerOptions(eeprom_min_interval_s=900)
    fsm_cv = fsm_mod.HpExecutionFSM(opts)
    t_cv, u_cv = _boot_cv(fsm_cv, t_sup_c=28, open_zones=(_ZK.WK,))
    eeprom_before = len(fsm_cv.export_persistence().eeprom_write_timestamps_24h)

    t_up, u_up = t_cv + 1000.0, u_cv + 1000
    it_31 = _intent(ts_utc=u_up, cv_run=True, t_sup_c=31, open_zones=(_ZK.WK,))
    tel_28 = _tel(
        ts_utc=u_up,
        z1_mode="heat",
        z1_target=28,
        f_comp=25.0,
        pump=True,
        open_valves=(_ZK.WK,),
    )
    p_up1 = fsm_cv.step(it_31, tel_28, u_up, t_up)
    assert p_up1.wp_z1_target_cmd == 31
    assert p_up1.eeprom_writes_24h == eeprom_before + 1

    fsm_cv.rollback_failed_steps(frozenset({"z1_heat"}))
    assert len(fsm_cv.export_persistence().eeprom_write_timestamps_24h) == eeprom_before

    # 60 s later (< 900 s min interval): throttle rolled back, retries 31 °C now!
    p_up2 = fsm_cv.step(
        it_31,
        replace(tel_28, ts_utc=u_up + 60),
        u_up + 60,
        t_up + 60.0,
    )
    assert p_up2.wp_z1_target_cmd == 31
    assert p_up2.eeprom_writes_24h == eeprom_before + 1


def test_fsm_buffer_harvest_eeprom_cap_keeps_failsafes_active() -> None:
    """EEPROM cap blocking CV start in BUFFER_HARVEST still runs harvest failsafes."""
    opts = cc.UserPlannerOptions(eeprom_daily_cap=40, min_off_s=60)
    full_log = tuple(BASE_UTC - 100 - i for i in range(40))
    it_cv = _intent(ts_utc=BASE_UTC, cv_run=True, open_zones=(_ZK.WK,))

    # 1. 30-min max harvest duration still exits to PUMP_STOP_DRAIN under 40/40 cap.
    fsm_max = fsm_mod.HpExecutionFSM(opts)
    fsm_max.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.BUFFER_HARVEST,
            harvest_started_utc=BASE_UTC - 1740,
            eeprom_write_timestamps_24h=full_log,
        ),
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(pump=True, open_valves=(_ZK.WK,), buf_top_raw=32.0),
    )
    p_max = fsm_max.step(
        it_cv,
        _tel(z1_mode="off", pump=True, open_valves=(_ZK.WK,), buf_top_raw=32.0),
        BASE_UTC + 1,
        1001.0,
    )
    assert p_max.wp_z1_mode_cmd is None
    assert p_max.fsm_state is _ES.PUMP_STOP_DRAIN
    assert p_max.ec_pump_cmd is False

    # 2. T_buf <= T_floor + 1.5 °C (60 s debounce) exits under 40/40 cap.
    fsm_low = fsm_mod.HpExecutionFSM(opts)
    fsm_low.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.BUFFER_HARVEST,
            harvest_started_utc=BASE_UTC - 60,
            eeprom_write_timestamps_24h=full_log,
        ),
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(pump=True, open_valves=(_ZK.WK,), buf_top_raw=30.0),
    )
    tel_low = _tel(
        z1_mode="off",
        pump=True,
        open_valves=(_ZK.WK,),
        buf_top_raw=24.0,
        t_floor_wk=23.0,
    )
    assert (
        fsm_low.step(it_cv, tel_low, BASE_UTC + 1, 1001.0).fsm_state
        is _ES.BUFFER_HARVEST
    )
    p_low = fsm_low.step(it_cv, tel_low, BASE_UTC + 61, 1061.0)
    assert p_low.fsm_state is _ES.PUMP_STOP_DRAIN
    assert p_low.ec_pump_cmd is False

    # 3. Missing buffer top sensor (None) exits immediately under 40/40 cap.
    fsm_none = fsm_mod.HpExecutionFSM(opts)
    fsm_none.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.BUFFER_HARVEST,
            harvest_started_utc=BASE_UTC - 60,
            eeprom_write_timestamps_24h=full_log,
        ),
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(pump=True, open_valves=(_ZK.WK,), buf_top_raw=30.0),
    )
    p_none = fsm_none.step(
        it_cv,
        _tel(z1_mode="off", pump=True, open_valves=(_ZK.WK,), buf_top_raw=None),
        BASE_UTC + 1,
        1001.0,
    )
    assert p_none.fsm_state is _ES.PUMP_STOP_DRAIN
    assert p_none.ec_pump_cmd is False


def test_fsm_pvc_trip_valve_safety_and_reason_code() -> None:
    """PVC trip skips WK hold, drains if no preopened non-WK, and logs reason."""
    opts = cc.UserPlannerOptions(min_run_s=60)

    # 1. WK pre-opened + SLAAPKAMER newly opened (<228 s) -> PVC trip drains directly!
    fsm_dr = fsm_mod.HpExecutionFSM(opts)
    t_cv, u_cv = _boot_cv(fsm_dr, open_zones=(_ZK.WK,))
    # Open SLAAPKAMER at t_cv + 60 (only 60 s elapsed by t_cv + 120 -> not pre-opened).
    fsm_dr.step(
        _intent(cv_run=True, open_zones=(_ZK.WK, _ZK.SLAAPKAMER)),
        _tel(z1_mode="heat", f_comp=25.0, pump=True, open_valves=(_ZK.WK,)),
        u_cv + 60,
        t_cv + 60.0,
    )
    p_pvc_dr = fsm_dr.step(
        _intent(cv_run=True, open_zones=(_ZK.WK, _ZK.SLAAPKAMER)),
        _tel(
            z1_mode="heat",
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
            t_surface_wk=27.2,
            buf_top_raw=32.0,
        ),
        u_cv + 120,
        t_cv + 120.0,
    )
    assert p_pvc_dr.fsm_state is _ES.PUMP_STOP_DRAIN
    assert p_pvc_dr.ec_pump_cmd is False
    assert p_pvc_dr.wp_z1_mode_cmd == "off"
    assert _RC.PVC_FLOOR_CAP in p_pvc_dr.reasons

    # 2. Both WK & SLAAPKAMER pre-opened -> PVC harvests into SLAAPKAMER, closes WK.
    fsm_hv = fsm_mod.HpExecutionFSM(opts)
    t_hv, u_hv = _boot_cv(fsm_hv, open_zones=(_ZK.WK, _ZK.SLAAPKAMER))
    p_pvc_hv = fsm_hv.step(
        _intent(cv_run=True, open_zones=(_ZK.WK, _ZK.SLAAPKAMER)),
        _tel(
            z1_mode="heat",
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
            t_surface_wk=27.2,
            buf_top_raw=32.0,
        ),
        u_hv + 60,
        t_hv + 60.0,
    )
    assert p_pvc_hv.fsm_state is _ES.BUFFER_HARVEST
    assert p_pvc_hv.valve_cmds.get(_ZK.WK) is False
    assert _ZK.SLAAPKAMER not in p_pvc_hv.valve_cmds
    assert _RC.PVC_FLOOR_CAP in p_pvc_hv.reasons

    # 3. WK not pre-opened while SLAAPKAMER is -> holds SLAAPKAMER, closes WK!
    fsm_keep = fsm_mod.HpExecutionFSM(opts)
    t_k, u_k = _boot_cv(fsm_keep, open_zones=(_ZK.SLAAPKAMER,))
    fsm_keep.step(
        _intent(cv_run=True, open_zones=(_ZK.SLAAPKAMER, _ZK.WK)),
        _tel(z1_mode="heat", f_comp=25.0, pump=True, open_valves=(_ZK.SLAAPKAMER,)),
        u_k + 60,
        t_k + 60.0,
    )
    p_sw = fsm_keep.step(
        _intent(cv_run=True, open_zones=(_ZK.BADKAMER,)),
        _tel(
            z1_mode="heat",
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.SLAAPKAMER, _ZK.WK),
        ),
        u_k + 120,
        t_k + 120.0,
    )
    assert p_sw.valve_cmds.get(_ZK.BADKAMER) is True
    assert p_sw.valve_cmds.get(_ZK.WK) is False
    assert _ZK.SLAAPKAMER not in p_sw.valve_cmds


def test_pipeline_dhw_exit_without_seen_tank_no_false_completion() -> None:
    """Exiting DHW_RUNNING without seeing Tank must not stamp DHW completion."""
    opts = cc.UserPlannerOptions()
    fsm = fsm_mod.HpExecutionFSM(opts)
    mhi = mhi_mod.MhiAcGuard()
    dhw_rt = cc.DhwRuntimeState()

    r0 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        dhw_rt,
        _intent(ts_utc=BASE_UTC, dhw_run=True, dhw_force_pulse=True),
        _tel(ts_utc=BASE_UTC, wp_threeway_valve="Room", op_mode="Heat only"),
        opts,
        BASE_UTC,
        0.0,
    )
    assert r0.step_plan.fsm_state is _ES.DHW_RUNNING
    assert fsm.dhw_seen_tank is False

    # Request withdrawn before 3-way valve ever moved to "Tank".
    r1 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        r0.dhw_runtime,
        _intent(ts_utc=BASE_UTC + 60, dhw_run=False),
        _tel(ts_utc=BASE_UTC + 60, wp_threeway_valve="Room", op_mode="Heat+DHW"),
        opts,
        BASE_UTC + 60,
        60.0,
    )
    assert r1.step_plan.fsm_state is _ES.IDLE_OFF
    assert r1.dhw_runtime.last_dhw_completed_utc is None


@pytest.mark.parametrize(
    ("veto_kwargs", "expected_state"),
    [
        ({"defrost": True}, _ES.DEFROST_HOLD),
        ({"cooling": True}, _ES.COOLING_PASSTHROUGH),
        ({"heishamon_online": False}, _ES.SAFE_HOLD),
    ],
)
def test_pipeline_dhw_veto_does_not_stamp_completion(
    veto_kwargs: dict[str, Any],
    expected_state: _ES,
) -> None:
    """Defrost/cooling/offline veto in DHW_RUNNING must not stamp DHW completed."""
    opts = cc.UserPlannerOptions()
    fsm = fsm_mod.HpExecutionFSM(opts)
    mhi = mhi_mod.MhiAcGuard()
    dhw_intent = _intent(ts_utc=BASE_UTC, dhw_run=True, dhw_force_pulse=True)

    r0 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        cc.DhwRuntimeState(),
        dhw_intent,
        _tel(
            ts_utc=BASE_UTC,
            wp_threeway_valve="Tank",
            op_mode="Heat+DHW",
            f_comp=35.0,
        ),
        opts,
        BASE_UTC,
        0.0,
    )
    assert r0.step_plan.fsm_state is _ES.DHW_RUNNING
    assert fsm.dhw_seen_tank is True

    # Veto fires while 3-way valve reads "Room" (and even if caller passed flag).
    r1 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        r0.dhw_runtime,
        dhw_intent,
        _tel(
            ts_utc=BASE_UTC + 60,
            wp_threeway_valve="Room",
            op_mode="Heat+DHW",
            dhw_top=46.0,
            dhw_ntc=45.0,
            **veto_kwargs,
        ),
        opts,
        BASE_UTC + 60,
        60.0,
        tank_just_completed=True,
    )
    assert r1.step_plan.fsm_state is expected_state
    assert fsm.dhw_just_completed is False
    assert r1.dhw_runtime.last_dhw_completed_utc is None


def test_fsm_defrost_restart_recovery_cv_restore_and_start_kick_shift() -> None:
    """Mid-defrost restart hold, heat+pump CV/SK restore, and SK defrost shift."""
    # 1. Restart mid-defrost (defrost_ended_utc=None, defrost=False) keeps 300 s hold.
    fsm_def = fsm_mod.HpExecutionFSM()
    fsm_def.restore_from_persistence(
        cc.ExecutionPersistenceState(
            fsm_state=_ES.DEFROST_HOLD,
            wp_currently_running=True,
            run_started_utc=BASE_UTC - 600,
            defrost_ended_utc=None,
        ),
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(
            defrost=False,
            z1_mode="heat",
            f_comp=0.0,
            pump=True,
            open_valves=(_ZK.WK,),
        ),
    )
    assert fsm_def.state is _ES.DEFROST_HOLD
    it_cv = _intent(cv_run=True, open_zones=(_ZK.WK,))
    tel_post = _tel(
        defrost=False, z1_mode="heat", f_comp=20.0, pump=True, open_valves=(_ZK.WK,)
    )
    assert (
        fsm_def.step(it_cv, tel_post, BASE_UTC + 299, 1299.0).fsm_state
        is _ES.DEFROST_HOLD
    )
    assert (
        fsm_def.step(it_cv, tel_post, BASE_UTC + 300, 1300.0).fsm_state
        is _ES.CV_RUNNING
    )

    # 2. START_KICK / CV_RUNNING with z1_mode="heat" & pump=True & f_comp<15 restores!
    for persisted_state in (_ES.START_KICK, _ES.CV_RUNNING):
        fsm_re = fsm_mod.HpExecutionFSM()
        fsm_re.restore_from_persistence(
            cc.ExecutionPersistenceState(
                fsm_state=persisted_state,
                wp_currently_running=True,
                run_started_utc=BASE_UTC - 120,
            ),
            BASE_UTC,
            1000.0,
            live_telemetry=_tel(
                z1_mode="heat", f_comp=0.0, pump=True, open_valves=(_ZK.WK,)
            ),
        )
        assert fsm_re.state is persisted_state
        p_next = fsm_re.step(
            it_cv,
            _tel(z1_mode="heat", f_comp=0.0, pump=True, open_valves=(_ZK.WK,)),
            BASE_UTC + 60,
            1060.0,
        )
        assert p_next.fsm_state is persisted_state
        assert p_next.wp_z1_mode_cmd is None
        assert p_next.ec_pump_cmd is None

    # 3. Defrost during START_KICK shifts kick_started_mono forward by defrost duration.
    fsm_sk = fsm_mod.HpExecutionFSM()
    it26 = _intent(cv_run=True, t_sup_c=26, open_zones=(_ZK.WK,))
    fsm_sk.step(it26, _tel(z1_target=26), BASE_UTC, 0.0)
    p_sk0 = fsm_sk.step(
        it26,
        _tel(z1_mode="off", z1_target=26, t_in_c=26.5, open_valves=(_ZK.WK,)),
        BASE_UTC + 228,
        228.0,
    )
    assert p_sk0.fsm_state is _ES.START_KICK
    # Defrost from t=628 to t=928, recovery until t=1228 (total 600 s in DEFROST_HOLD).
    tel_sk_def = _tel(
        z1_mode="heat",
        z1_target=30,
        t_in_c=26.5,
        f_comp=0.0,
        pump=True,
        open_valves=(_ZK.WK,),
        defrost=True,
    )
    assert (
        fsm_sk.step(it26, tel_sk_def, BASE_UTC + 628, 628.0).fsm_state
        is _ES.DEFROST_HOLD
    )
    tel_sk_rec = replace(tel_sk_def, wp_defrosting=False, t_buf_top_raw_c=23.0)
    assert (
        fsm_sk.step(it26, tel_sk_rec, BASE_UTC + 928, 928.0).fsm_state
        is _ES.DEFROST_HOLD
    )
    # At t=1228 (1000 s raw wall elapsed, 400 s non-defrost): back in START_KICK!
    assert (
        fsm_sk.step(it26, tel_sk_rec, BASE_UTC + 1228, 1228.0).fsm_state
        is _ES.START_KICK
    )
    # Still START_KICK at t=1727 (899 s non-defrost), times out at t=1728 (900 s)!
    assert (
        fsm_sk.step(it26, tel_sk_rec, BASE_UTC + 1727, 1727.0).fsm_state
        is _ES.START_KICK
    )
    assert (
        fsm_sk.step(it26, tel_sk_rec, BASE_UTC + 1728, 1728.0).fsm_state
        is _ES.PUMP_STOP_DRAIN
    )


def test_fsm_idle_off_none_op_mode_and_drain_2s_retry() -> None:
    """IDLE_OFF skips heat_only write on op_mode=None; drain retries at 2.0 s."""
    fsm = fsm_mod.HpExecutionFSM()
    p_none = fsm.step(
        _intent(),
        _tel(z1_mode="off", op_mode=None),
        BASE_UTC,
        0.0,
    )
    assert p_none.fsm_state is _ES.IDLE_OFF
    assert p_none.wp_operating_mode_cmd is None
    assert p_none.eeprom_writes_24h == 0

    # PUMP_STOP_DRAIN retry delay: 2.0 s once elapsed >= 5.0 s, capped at 10.0 s.
    fsm_dr = fsm_mod.HpExecutionFSM()
    fsm_dr.restore_from_persistence(
        cc.ExecutionPersistenceState(fsm_state=_ES.PUMP_STOP_DRAIN),
        BASE_UTC,
        100.0,
    )
    tel_pump_on = _tel(pump=True, open_valves=(_ZK.WK,))
    p_5 = fsm_dr.step(_intent(), tel_pump_on, BASE_UTC + 5, 105.0)
    assert p_5.fsm_state is _ES.PUMP_STOP_DRAIN
    assert p_5.follow_up_delay_s == pytest.approx(2.0)

    p_7 = fsm_dr.step(_intent(), tel_pump_on, BASE_UTC + 7, 107.0)
    assert p_7.fsm_state is _ES.PUMP_STOP_DRAIN
    assert p_7.follow_up_delay_s == pytest.approx(2.0)

    p_9 = fsm_dr.step(_intent(), tel_pump_on, BASE_UTC + 9, 109.0)
    assert p_9.fsm_state is _ES.PUMP_STOP_DRAIN
    assert p_9.follow_up_delay_s == pytest.approx(1.0)

    p_10 = fsm_dr.step(_intent(), tel_pump_on, BASE_UTC + 10, 110.0)
    assert p_10.fsm_state is _ES.IDLE_OFF
    assert p_10.valve_cmds.get(_ZK.WK) is False


# ============================================================================
# 2. MhiAcGuard — Defrost Freeze, Restart Safety, Rollback & Reacquire
# ============================================================================


def test_mhi_ac_guard_defrost_restart_fan_case_and_reacquire() -> None:
    """Verifies MHI defrost freeze, restart safety, fan case norm, and reacquire."""
    guard = mhi_mod.MhiAcGuard()
    t0 = int(datetime(2026, 1, 15, 11, 0, tzinfo=_CET).astimezone(UTC).timestamp())
    t_2300 = int(datetime(2026, 1, 15, 23, 0, tzinfo=_CET).astimezone(UTC).timestamp())

    # First tick after HA restart sees live AC "heat" -> adopts observed_mode,
    # NO false IR override!
    it_heat = _office_intent(
        mode=_OM.AC_MAINTAIN,
        hvac_mode="heat",
        target_temp_c=20.0,
        fan_mode="low",
        send_command=True,
    )
    r_boot = guard.step(
        it_heat, _tel(ac_mode="heat", ac_temp=20.0, ac_fan="Low"), t0, 0.0
    )
    assert r_boot.override_active is False
    # "Low" normalized to "low" -> matches desired, so NO redundant command!
    assert r_boot.command is None

    # ac_defrosting=True freezes MHI without false override on live deviation!
    r_def = guard.step(
        it_heat,
        _tel(ac_mode="off", ac_temp=18.0, ac_fan="QUIET ", ac_defrost=True),
        t0 + 60,
        60.0,
    )
    assert r_def.command is None
    assert r_def.override_active is False
    assert r_def.reason is _RC.OFFICE_AC_DEFROST

    # Genuine external IR change (mode off after grace) -> latches override until 23:00!
    r_ir = guard.step(
        it_heat, _tel(ac_mode="off", ac_temp=20.0, ac_fan="low"), t0 + 120, 120.0
    )
    assert r_ir.override_active is True
    assert r_ir.override_until_utc == t_2300
    assert r_ir.command is None
    assert r_ir.reason is _RC.OFFICE_OVERRIDE

    # At 23:00 expiry with live AC still "heat" & intent "off" -> sends OFF cleanly,
    # NO self-relatch!
    it_off = _office_intent(mode=_OM.OFF, hvac_mode="off", send_command=True)
    r_exp = guard.step(
        it_off, _tel(ac_mode="heat", ac_temp=21.0, ac_fan="medium"), t_2300, 43_200.0
    )
    assert r_exp.override_active is False
    assert r_exp.command == cc.MhiAcCommand(hvac_mode="off")

    # Reacquire via explicit clear_override=True while live is "heat" & intent is "off".
    guard.restore_override(t_2300 + 86400)
    r_clr = guard.step(
        it_off,
        _tel(ac_mode="heat", ac_temp=20.5, ac_fan="low"),
        t_2300 + 60,
        43_260.0,
        clear_override=True,
    )
    assert r_clr.override_active is False
    assert r_clr.command == cc.MhiAcCommand(hvac_mode="off")

    # 15 s echo grace prevents duplicate commands & false IR override.
    r_grace = guard.step(
        it_off,
        _tel(ac_mode="heat", ac_temp=20.5, ac_fan="low"),
        t_2300 + 70,
        43_270.0,
    )
    assert r_grace.command is None
    assert r_grace.override_active is False


def test_mhi_ac_guard_rollback_failed_command_and_restart_ir_detection() -> None:
    """Failed command rollback blocks false IR override; restore detects restart IR."""
    t0 = int(datetime(2026, 1, 15, 11, 0, tzinfo=_CET).astimezone(UTC).timestamp())
    t_2300 = int(datetime(2026, 1, 15, 23, 0, tzinfo=_CET).astimezone(UTC).timestamp())
    it_heat = _office_intent(
        mode=_OM.AC_MAINTAIN,
        hvac_mode="heat",
        target_temp_c=20.0,
        fan_mode="low",
        send_command=True,
    )
    exp_cmd = cc.MhiAcCommand(
        hvac_mode="heat", target_temp_c=20.0, fan_mode="low", swing_mode="lowest"
    )

    # 1. Failed AC service call -> rollback prevents false IR-override 60 s later!
    g_rb = mhi_mod.MhiAcGuard()
    r1 = g_rb.step(it_heat, _tel(ac_mode="off"), t0, 0.0)
    assert r1.command == exp_cmd
    assert g_rb.last_sent_cmd == exp_cmd

    g_rb.rollback_failed_command()
    assert g_rb.last_sent_cmd is None

    # 60 s later (> 15 s grace), live AC is still "off" because HA service failed:
    # MUST NOT falsely latch IR-override, and cleanly retries the heat command!
    r2 = g_rb.step(it_heat, _tel(ac_mode="off"), t0 + 60, 60.0)
    assert r2.override_active is False
    assert r2.command == exp_cmd

    # 2. Cross-restart IR detection via restore_override(..., last_sent_cmd=...).
    g_re = mhi_mod.MhiAcGuard()
    g_re.restore_override(None, last_sent_cmd=exp_cmd)
    assert g_re.last_sent_cmd == exp_cmd
    # User turned AC off via IR remote during restart -> detected on first tick!
    r_ir = g_re.step(it_heat, _tel(ac_mode="off"), t0 + 120, 120.0)
    assert r_ir.override_active is True
    assert r_ir.override_until_utc == t_2300
    assert r_ir.command is None
    assert r_ir.reason is _RC.OFFICE_OVERRIDE

    # If live AC matches restored last_sent_cmd after restart -> no false override!
    g_match = mhi_mod.MhiAcGuard()
    g_match.restore_override(None, last_sent_cmd=exp_cmd)
    r_ok = g_match.step(
        it_heat,
        _tel(ac_mode="heat", ac_temp=20.0, ac_fan="LOW"),
        t0 + 120,
        120.0,
    )
    assert r_ok.override_active is False
    assert r_ok.command is None


def test_mhi_ac_guard_none_readings_clear_rollback_and_reacquire_send_command() -> None:
    """MhiAcGuard: None temp/fan, clear_override rollback, and send_command."""
    guard = mhi_mod.MhiAcGuard()
    t0 = _utc_ts(2026, 1, 15, 10, 0)
    it_heat = cc.OfficeAcIntent(
        mode=_OM.AC_MAINTAIN,
        hvac_mode="heat",
        target_temp_c=20.0,
        fan_mode="low",
        swing_mode="lowest",
        request_floor_valve=False,
        send_command=True,
        override_respected=False,
        reason=_RC.OFFICE_AC_MAINTAIN,
    )

    tel_heat = _tel(ts_utc=t0, ac_mode="heat", ac_temp=20.0, ac_fan="low")
    res_boot = guard.step(it_heat, tel_heat, t0, 0.0)
    assert res_boot.override_active is False

    # 1. Transient ESPHome reconnect (None temp or fan) must NOT latch override.
    res_none_temp = guard.step(
        it_heat,
        replace(tel_heat, ts_utc=t0 + 60, ac_target_temp_c=None),
        t0 + 60,
        60.0,
    )
    assert res_none_temp.override_active is False
    res_none_fan = guard.step(
        it_heat,
        replace(tel_heat, ts_utc=t0 + 120, ac_fan_mode=None),
        t0 + 120,
        120.0,
    )
    assert res_none_fan.override_active is False

    # 2. clear_override() drops rollback snapshot so failed rollback cannot undo it.
    g_clr = mhi_mod.MhiAcGuard()
    r_send = g_clr.step(
        it_heat,
        _tel(ts_utc=t0, ac_mode="off", ac_temp=None, ac_fan=None),
        t0,
        0.0,
    )
    assert r_send.command is not None
    g_clr.clear_override()
    g_clr.rollback_failed_command()
    assert g_clr.last_sent_cmd is None
    assert g_clr.override_until_utc is None

    # 3. _reacquire_pending respects send_command=False unless clear_override=True.
    it_off_nosend = cc.OfficeAcIntent(
        mode=_OM.OFF,
        hvac_mode="off",
        target_temp_c=None,
        fan_mode="quiet",
        swing_mode="lowest",
        request_floor_valve=False,
        send_command=False,
        override_respected=False,
        reason=_RC.OFFICE_OVERRIDE,
    )
    g_reacq = mhi_mod.MhiAcGuard()
    g_reacq.restore_override(t0 + 60)
    r_exp = g_reacq.step(
        it_off_nosend,
        replace(tel_heat, ts_utc=t0 + 60),
        t0 + 60,
        60.0,
    )
    assert r_exp.override_active is False
    assert r_exp.command is None

    # Explicit clear_override=True still emits OFF even when send_command=False.
    g_reacq.restore_override(t0 + 3600)
    r_explicit = g_reacq.step(
        it_off_nosend,
        replace(tel_heat, ts_utc=t0 + 120),
        t0 + 120,
        120.0,
        clear_override=True,
    )
    assert r_explicit.override_active is False
    assert r_explicit.command == cc.MhiAcCommand(hvac_mode="off")


# ============================================================================
# 3. kpi_tracker — EPEX/Starts/Comfort KPIs, Ops-Reset Guard & Midnight Rollover
# ============================================================================


def test_kpi_tracker_all_three_kpis_ops_reset_guard_and_midnight_rollover() -> None:
    """Verifies KPI 1/2/3, ops reset/spike guard, and 7-day midnight rollover."""
    # KPI 1 corrected electrical power (bias + 3 kW internal heater).
    assert cop_model.corrected_wp_electrical_power_w(
        priors.DAY1_COP_PARAMS, 800.0, 20.0, internal_heater_on=False
    ) == pytest.approx(945.0)
    assert cop_model.corrected_wp_electrical_power_w(
        priors.DAY1_COP_PARAMS, 800.0, 20.0, internal_heater_on=True
    ) == pytest.approx(3945.0)

    t_day1 = int(datetime(2026, 1, 15, 10, 0, tzinfo=_CET).astimezone(UTC).timestamp())
    st = cc.KpiState()

    # 4 quarters on Day 1: cheap Q0 (0.05) + expensive idle Q1..Q3 (0.25);
    # ops counter: 100 -> 102 (+2) -> 5 (reboot ignored!) -> 30 (>10 spike ignored!).
    ops_seq = (100, 102, 5, 30)
    prices = (0.05, 0.25, 0.25, 0.25)
    powers = (1200.0, 0.0, 0.0, 0.0)
    wk_temps = (19.5, 19.2, 18.5, 20.4)  # 3/4 in [19.0, 20.5] band -> 75%
    for q in range(4):
        in_band = (
            19.5 - kpi_tracker.COMFORT_LOWER_TOL_C - 1e-9
            <= wk_temps[q]
            <= 19.5 + kpi_tracker.COMFORT_UPPER_TOL_C + 1e-9
        )
        st = kpi_tracker.update_kpi_state(
            st,
            now_utc=t_day1 + q * 900,
            dt_s=900.0,
            p_kaal_eur_kwh=prices[q],
            wp_power_el_w=powers[q],
            ac_power_el_w=0.0,
            sonoff_power_w=0.0,
            wp_ops_counter=ops_seq[q],
            active_zone_in_band={cc.ZoneKey.WK: in_band},
        )
    snap1 = kpi_tracker.build_kpi_snapshot(st)
    assert snap1.day_local == "2026-01-15"
    assert snap1.epex_weighted_ct_kwh == pytest.approx(5.0)
    assert snap1.epex_day_avg_ct_kwh == pytest.approx(20.0)
    assert snap1.epex_delta_ct_kwh == pytest.approx(15.0)
    assert snap1.epex_savings_pct == pytest.approx(75.0)
    assert snap1.starts_today == 2  # Reset & >10 jump ignored!
    assert snap1.comfort_wk_pct == pytest.approx(75.0)
    assert snap1.comfort_active_pct == pytest.approx(75.0)
    assert snap1.comfort_measured_quarters == 4

    # Midnight rollover to Day 2 archives Day 1 and preserves last_valid & last_ops.
    t_day2 = int(datetime(2026, 1, 16, 0, 15, tzinfo=_CET).astimezone(UTC).timestamp())
    st2 = kpi_tracker.update_kpi_state(
        st,
        now_utc=t_day2,
        dt_s=60.0,
        p_kaal_eur_kwh=0.18,
        wp_power_el_w=0.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=31,  # +1 from last_ops=30
    )
    assert len(st2.history_7d) == 1
    assert st2.history_7d[0].day_local == "2026-01-15"
    snap2 = kpi_tracker.build_kpi_snapshot(st2)
    assert snap2.day_local == "2026-01-16"
    assert snap2.starts_today == 1
    assert snap2.starts_7d_avg == pytest.approx(1.5)
    assert snap2.epex_weighted_ct_kwh == pytest.approx(5.0)  # Fallback < 0.05 kWh


def test_kpi_tracker_ignores_backward_ntp_jump_across_midnight() -> None:
    """KPI tracker: backward NTP jump across midnight preserves `history_7d`."""
    t_day1 = time_utils.local_wall_to_utc(2026, 1, 15, 12, 0)
    t_day2_start = time_utils.local_wall_to_utc(2026, 1, 16, 0, 0) + 10
    t_ntp_back = time_utils.local_wall_to_utc(2026, 1, 15, 23, 59) + 50
    t_day2_next = t_day2_start + 40

    st = cc.KpiState()
    st = kpi_tracker.update_kpi_state(
        st,
        now_utc=t_day1,
        dt_s=900.0,
        p_kaal_eur_kwh=0.10,
        wp_power_el_w=1000.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=10,
    )
    st = kpi_tracker.update_kpi_state(
        st,
        now_utc=t_day1 + 900,
        dt_s=900.0,
        p_kaal_eur_kwh=0.10,
        wp_power_el_w=1000.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=13,  # +3 starts on Day 1
    )
    st_day2 = kpi_tracker.update_kpi_state(
        st,
        now_utc=t_day2_start,
        dt_s=60.0,
        p_kaal_eur_kwh=0.15,
        wp_power_el_w=0.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=13,
    )
    assert len(st_day2.history_7d) == 1
    assert st_day2.history_7d[0].day_local == "2026-01-15"
    assert st_day2.history_7d[0].starts_today == 3

    # Backward NTP jump (00:00:10 -> 23:59:50) followed by forward tick (00:00:50).
    st_back = kpi_tracker.update_kpi_state(
        st_day2,
        now_utc=t_ntp_back,
        dt_s=60.0,
        p_kaal_eur_kwh=0.15,
        wp_power_el_w=0.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=13,
    )
    assert st_back.today.day_local == "2026-01-16"
    assert len(st_back.history_7d) == 1
    assert st_back.history_7d[0].starts_today == 3

    st_recovered = kpi_tracker.update_kpi_state(
        st_back,
        now_utc=t_day2_next,
        dt_s=60.0,
        p_kaal_eur_kwh=0.15,
        wp_power_el_w=0.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=14,
    )
    assert st_recovered.today.day_local == "2026-01-16"
    assert st_recovered.today.starts_today == 1
    assert len(st_recovered.history_7d) == 1
    assert st_recovered.history_7d[0].day_local == "2026-01-15"
    assert st_recovered.history_7d[0].starts_today == 3
    assert st_recovered.history_7d[0].epex_weighted_den == pytest.approx(0.5)


# ============================================================================
# 4. End-to-End Pure-Python Domain Pipeline (`planning_pipeline`)
# ============================================================================


def test_planning_pipeline_end_to_end_plan_and_live_execution() -> None:
    """E2E pure-Python test: run_planning_pipeline -> step_domain_execution."""
    now_utc = int(datetime(2026, 1, 15, 11, 0, tzinfo=UTC).timestamp())
    eng = engine.DigitalTwinEngine()
    eng.zone_runtime("wk").estimator.state = contracts.ThermalState(18.8, 20.5, 0.0)
    eng.zone_runtime("kantoor").estimator.state = contracts.ThermalState(
        18.5, 19.0, 0.0
    )
    twin = eng.capture_planning_snapshot()

    epex = {now_utc + k * 900: (0.04 if k < 8 else 0.25) for k in range(96)}
    weather = tuple(
        cc.WeatherAnchor(now_utc + h * 3600, 4.0, 3.0, 80.0, "forecast", 0.6)
        for h in range(25)
    )
    cache = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh=epex,
        epex_resolution="quarter",
        epex_fetched_utc=now_utc,
        weather_anchors=weather,
        weather_fetched_utc=now_utc,
    )
    runtime = cc.RuntimePersistenceState(
        mode=cc.ModeState(system_mode=_MODE.SLIM),
        dhw=cc.DhwRuntimeState(last_dhw_completed_utc=now_utc - 2 * 3600),
        forecast_cache=cache,
    )
    opts = cc.UserPlannerOptions()
    live_zones = {
        zk: cc.ZoneLiveState(
            zone_key=zk,
            t_air_c=18.8 if zk is _ZK.WK else 19.5,
            sensor_stale=False,
            manifold_offline=False,
            valve_open=False,
        )
        for zk in zones.CANONICAL_ZONE_KEYS
    }
    dhw_live = cc.DhwLiveState(
        t_top_c=48.0,
        t_bot_c=44.0,
        t_ntc_c=46.5,
        top_fresh=True,
        ntc_fresh=True,
        threeway_valve="Room",
        heishamon_dhw_target_c=52.0,
        sonoff_heater_on=False,
        wp_internal_heater_on=False,
    )

    out = pipe.run_planning_pipeline(
        pipe.PlanningPipelineInput(
            now_utc=now_utc,
            twin=twin,
            runtime=runtime,
            options=opts,
            live_zones=live_zones,
            dhw_live=dhw_live,
            t_out_live_c=4.0,
        )
    )
    assert out.mode.effective_mode is _MODE.SLIM
    assert len(out.horizon.slots) == 96
    assert not (
        out.control_intent.cv_run_requested and out.control_intent.dhw_run_requested
    )
    assert out.control_intent.cv_run_requested is True
    assert out.control_intent.zone_intents[_ZK.WK].valve_open is True

    fsm = fsm_mod.HpExecutionFSM(opts)
    mhi = mhi_mod.MhiAcGuard()
    dhw_rt = runtime.dhw
    tel0 = _tel(ts_utc=now_utc, z1_mode="off", pump=False)

    # Live execution: tick 0 opens wk valve -> tick +228 s starts pump & WP!
    ex0 = execution_pipeline.step_domain_execution(
        fsm, mhi, dhw_rt, out.control_intent, tel0, opts, now_utc, 0.0
    )
    assert ex0.step_plan.fsm_state is _ES.VALVE_PREOPEN
    assert ex0.step_plan.valve_cmds[_ZK.WK] is True

    ex228 = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        ex0.dhw_runtime,
        out.control_intent,
        _tel(ts_utc=now_utc + 228, z1_mode="off", pump=False, open_valves=(_ZK.WK,)),
        opts,
        now_utc + 228,
        228.0,
    )
    assert ex228.step_plan.fsm_state in (_ES.CV_RUNNING, _ES.START_KICK)
    assert ex228.step_plan.wp_z1_mode_cmd == "heat"
    assert ex228.step_plan.ec_pump_cmd is True

    # Live Sonoff legionella run through planning_pipeline: ON below cutoff,
    # OFF + latched at >= 62 °C.
    leg_intent = replace(
        out.control_intent,
        cv_run_requested=False,
        t_sup_target_c=None,
        legionella_heater_requested=True,
    )
    tel_leg_heat = _tel(
        ts_utc=now_utc + 360,
        sonoff_on=False,
        dhw_top=55.0,
        dhw_ntc=54.0,
    )
    live_leg_on = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        ex228.dhw_runtime,
        leg_intent,
        tel_leg_heat,
        opts,
        now_utc + 360,
        360.0,
    )
    assert live_leg_on.step_plan.sonoff_cmd is True
    assert live_leg_on.dhw_runtime.legionella_owned_by_bb is True
    assert _RC.LEGIONELLA_ACTIVE in live_leg_on.step_plan.reasons

    tel_leg_cut = _tel(
        ts_utc=now_utc + 420,
        sonoff_on=True,
        dhw_top=62.0,
        dhw_ntc=60.5,
    )
    live_leg_off = execution_pipeline.step_domain_execution(
        fsm,
        mhi,
        live_leg_on.dhw_runtime,
        leg_intent,
        tel_leg_cut,
        opts,
        now_utc + 420,
        420.0,
    )
    assert live_leg_off.step_plan.sonoff_cmd is False
    assert live_leg_off.dhw_runtime.legionella_session_latched is True
    assert _RC.ON_TARGET in live_leg_off.step_plan.reasons
