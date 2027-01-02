"""Unit, regression, and domain-pipeline tests for `HpExecutor` and guards.

Covers the 3-layer goal- and world-driven `HpExecutor` (Layer 1 global vetoes:
defrost + 300 s recovery + Start-Kick shift, cooling passthrough, safe hold +
PVC emergency Z1 stop; Layer 2A primary circuit: CV Start-Kick, Safe Step-Down,
min-run/min-off + frost guard bypass, PVC 2-tick debounce & immediate trip,
observed/planned DHW + completion latch + pending DHW target write, EEPROM 24 h
budget/warning/exemptions; Layer 2B/3 decoupled secondary circuit:
cold-start and post-CV buffer harvesting, per-zone `resolve_zone_floor_ref_c`
and warmer-floor drop-out, Primary vs. Secondary decoupling during `COOLDOWN`
and `DHW`, Schmitt/debounce/cooldown/hysteresis/30-min anti-oscillation guards,
PVC trip drain-then-harvest, 228 s preopen/overlap, 5 s/10 s pump-stop drain,
weekly ZOMER exercise), `MhiAcGuard`, `sonoff_guard`, `kpi_tracker`, and the
pure-Python `planning_pipeline` -> `step_domain_execution` pipeline. Runs 100%
offline in pure Python (`"requirements": []`).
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
    hp_executor,
    hp_guards,
    mode_controller,
    sonoff_guard,
)
from custom_components.betonbatterij.domain.control import (
    mhi_ac_guard as mhi_mod,
)
from custom_components.betonbatterij.domain.planner import kpi_tracker
from custom_components.betonbatterij.domain.planner import planning_pipeline as pipe
from custom_components.betonbatterij.domain.twin import engine
from tests.conftest import make_telemetry
from tests.conftest import utc_ts as _utc_ts

_CET = timezone(timedelta(hours=1))
_PA = cc.PrimaryActivity
_SA = cc.SecondaryActivity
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
    reason_override: Mapping[zones.ZoneKey, cc.ReasonCode] | None = None,
    t_set_override: Mapping[zones.ZoneKey, float | None] | None = None,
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
        reason = (
            reason_override[zk]
            if reason_override is not None and zk in reason_override
            else (_RC.PRIMARY_DEMAND if is_open else _RC.ON_TARGET)
        )
        t_disp: float | None = (
            t_set_override[zk]
            if t_set_override is not None and zk in t_set_override
            else (19.5 if zk is _ZK.WK else 18.5)
        )
        out[zk] = cc.ZoneIntent(
            zone_key=zk,
            kind=kind,
            valve_open=is_open,
            t_set_display_c=t_disp,
            t_set_internal_c=t_disp,
            reason=reason,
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
    reason_override: Mapping[zones.ZoneKey, cc.ReasonCode] | None = None,
    t_set_override: Mapping[zones.ZoneKey, float | None] | None = None,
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
        zone_intents=_zone_intents(
            open_zones,
            kind_override=kind_override,
            reason_override=reason_override,
            t_set_override=t_set_override,
        ),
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
    hp_on: bool | None = False,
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
    # Default air temperatures sit comfortably at/above default setpoints
    # (wk: 20.0 >= 19.5; others: 19.0 >= 18.5) and below overheat (+1.5 °C)
    # so idle ticks do not trigger unintended cold harvest unless overridden.
    airs: dict[zones.ZoneKey, float | None] = {
        zk: (20.0 if zk is _ZK.WK else 19.0) for zk in zones.CANONICAL_ZONE_KEYS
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
        wp_heatpump_on=hp_on,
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
    executor: hp_executor.HpExecutor,
    *,
    t_sup_c: int = 28,
    t_in_c: float = 22.0,
    open_zones: tuple[zones.ZoneKey, ...] = (_ZK.WK,),
    t0_mono: float = 0.0,
    t0_utc: int = BASE_UTC,
) -> tuple[float, int]:
    """Drives `executor` from `IDLE` through 228 s preopen into `CV_HEATING`."""
    it = _intent(ts_utc=t0_utc, cv_run=True, t_sup_c=t_sup_c, open_zones=open_zones)
    p0 = executor.step(it, _tel(z1_target=t_sup_c, t_in_c=t_in_c), t0_utc, t0_mono)
    assert p0.primary_activity is _PA.WAITING_VALVES
    assert p0.secondary_activity is _SA.PREOPENING
    t1_m, t1_u = t0_mono + 228.0, t0_utc + 228
    p1 = executor.step(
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
    assert p1.primary_activity is _PA.CV_HEATING
    assert p1.secondary_activity is _SA.CV_FLOW
    return t1_m, t1_u


# ============================================================================
# 1. Layer 1 — Global Hardware Vetoes (Defrost, Cooling, Safe Hold)
# ============================================================================


@pytest.mark.parametrize(
    "origin_scenario",
    [
        "cv_heating",
        "buffer_harvest",
        "dhw",
    ],
)
def test_executor_global_defrost_veto_all_activities_and_restart_survival(
    origin_scenario: str,
) -> None:
    """Priority-0 defrost veto freezes live activities and exports recovery ts."""
    opts = cc.UserPlannerOptions(min_run_s=60)
    ex = hp_executor.HpExecutor(opts)
    t_cur, u_cur = 1000.0, BASE_UTC

    if origin_scenario == "cv_heating":
        t_cur, u_cur = _boot_cv(
            ex, open_zones=(_ZK.WK,), t0_mono=772.0, t0_utc=BASE_UTC - 228
        )
    elif origin_scenario == "buffer_harvest":
        t_cv, u_cv = _boot_cv(
            ex, open_zones=(_ZK.WK,), t0_mono=712.0, t0_utc=BASE_UTC - 288
        )
        p_init = ex.step(
            _intent(cv_run=False),
            _tel(
                hp_on=True,
                f_comp=20.0,
                pump=True,
                open_valves=(_ZK.WK,),
                buf_top_raw=30.0,
            ),
            u_cv + 60,
            t_cv + 60.0,
        )
        assert p_init.secondary_activity is _SA.BUFFER_HARVEST
    else:
        p_init = ex.step(
            _intent(dhw_run=True),
            _tel(wp_threeway_valve="Tank", op_mode="Heat+DHW", f_comp=30.0),
            u_cur,
            t_cur,
        )
        assert p_init.primary_activity is _PA.DHW

    # Active defrost immediately freezes both circuits with zero writes.
    it = _intent(
        cv_run=(origin_scenario == "cv_heating"),
        dhw_run=(origin_scenario == "dhw"),
        open_zones=(_ZK.WK,),
    )
    tel_def = _tel(
        defrost=True,
        hp_on=(origin_scenario == "cv_heating"),
        pump=(origin_scenario in ("cv_heating", "buffer_harvest")),
        open_valves=(_ZK.WK,) if origin_scenario != "dhw" else (),
        wp_threeway_valve="Tank" if origin_scenario == "dhw" else "Room",
    )
    p_def = ex.step(it, tel_def, u_cur + 60, t_cur + 60.0)
    assert p_def.primary_activity is _PA.DEFROST_HOLD
    assert p_def.secondary_activity is _SA.HOLD
    assert _RC.DEFROST_ACTIVE in p_def.reasons
    assert p_def.wp_heatpump_cmd is None
    assert p_def.ec_pump_cmd is None
    assert dict(p_def.valve_cmds) == {}

    # Defrost ends at +120 s -> 300 s recovery hold, exports defrost_ended_utc.
    tel_rec = replace(tel_def, wp_defrosting=False)
    p_end0 = ex.step(it, tel_rec, u_cur + 120, t_cur + 120.0)
    assert p_end0.primary_activity is _PA.DEFROST_HOLD
    assert p_end0.secondary_activity is _SA.HOLD
    exp = ex.export_persistence(utc_now=u_cur + 120, mono_now=t_cur + 120.0)
    assert exp.defrost_ended_utc == u_cur + 120

    # Still held at +299 s after defrost ended, releases cleanly at +300 s.
    p_299 = ex.step(it, tel_rec, u_cur + 419, t_cur + 419.0)
    assert p_299.primary_activity is _PA.DEFROST_HOLD
    p_300 = ex.step(it, tel_rec, u_cur + 420, t_cur + 420.0)
    assert p_300.primary_activity is not _PA.DEFROST_HOLD


def test_executor_defrost_restart_recovery_cv_restore_and_start_kick_shift() -> None:
    """Post-defrost restart hold, heat+pump CV restore, and Start-Kick defrost shift."""
    # 1. Restart 60 s after defrost ended: conservative -60 s skew holds full 300 s!
    ex_def = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(
            wp_currently_running=True,
            run_started_utc=BASE_UTC - 600,
            defrost_ended_utc=BASE_UTC - 60,
        ),
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(
            defrost=False,
            hp_on=True,
            f_comp=0.0,
            pump=True,
            open_valves=(_ZK.WK,),
        ),
    )
    assert ex_def.primary_activity is _PA.DEFROST_HOLD
    assert ex_def.secondary_activity is _SA.HOLD
    it_cv = _intent(cv_run=True, open_zones=(_ZK.WK,))
    tel_post = _tel(
        defrost=False, hp_on=True, f_comp=20.0, pump=True, open_valves=(_ZK.WK,)
    )
    assert (
        ex_def.step(it_cv, tel_post, BASE_UTC + 299, 1299.0).primary_activity
        is _PA.DEFROST_HOLD
    )
    p_rel = ex_def.step(it_cv, tel_post, BASE_UTC + 300, 1300.0)
    assert p_rel.primary_activity is _PA.CV_HEATING
    assert p_rel.secondary_activity is _SA.CV_FLOW

    # 2. Restart with wp_currently_running=True, hp_on=True, pump=True, f_comp=0 Hz
    # restores CV_HEATING / CV_FLOW without emitting redundant mode or pump writes.
    ex_re = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(
            wp_currently_running=True,
            run_started_utc=BASE_UTC - 120,
        ),
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(hp_on=True, f_comp=0.0, pump=True, open_valves=(_ZK.WK,)),
    )
    assert ex_re.primary_activity is _PA.CV_HEATING
    assert ex_re.secondary_activity is _SA.CV_FLOW
    p_next = ex_re.step(
        it_cv,
        _tel(hp_on=True, f_comp=0.0, pump=True, open_valves=(_ZK.WK,)),
        BASE_UTC + 60,
        1060.0,
    )
    assert p_next.primary_activity is _PA.CV_HEATING
    assert p_next.secondary_activity is _SA.CV_FLOW
    assert p_next.wp_heatpump_cmd is None
    assert p_next.ec_pump_cmd is None

    # 3. Defrost during CV_START_KICK shifts kick clock forward by defrost+recovery.
    ex_sk = hp_executor.HpExecutor()
    it26 = _intent(cv_run=True, t_sup_c=26, open_zones=(_ZK.WK,))
    ex_sk.step(it26, _tel(z1_target=26), BASE_UTC, 0.0)
    p_sk0 = ex_sk.step(
        it26,
        _tel(hp_on=False, z1_target=26, t_in_c=26.5, open_valves=(_ZK.WK,)),
        BASE_UTC + 228,
        228.0,
    )
    assert p_sk0.primary_activity is _PA.CV_START_KICK

    # Defrost from t=628 to t=928, recovery until t=1228 (total 600 s in DEFROST_HOLD).
    tel_sk_def = _tel(
        hp_on=True,
        z1_target=30,
        t_in_c=26.5,
        f_comp=0.0,
        pump=True,
        open_valves=(_ZK.WK,),
        defrost=True,
    )
    assert (
        ex_sk.step(it26, tel_sk_def, BASE_UTC + 628, 628.0).primary_activity
        is _PA.DEFROST_HOLD
    )
    tel_sk_rec = replace(tel_sk_def, wp_defrosting=False, t_buf_top_raw_c=23.0)
    assert (
        ex_sk.step(it26, tel_sk_rec, BASE_UTC + 928, 928.0).primary_activity
        is _PA.DEFROST_HOLD
    )
    # At t=1228 (1000 s raw elapsed, 400 s non-defrost): resumes CV_START_KICK!
    assert (
        ex_sk.step(it26, tel_sk_rec, BASE_UTC + 1228, 1228.0).primary_activity
        is _PA.CV_START_KICK
    )
    # Still CV_START_KICK at t=1727 (899 s non-defrost), times out at t=1728 (900 s)!
    assert (
        ex_sk.step(it26, tel_sk_rec, BASE_UTC + 1727, 1727.0).primary_activity
        is _PA.CV_START_KICK
    )
    p_timeout = ex_sk.step(it26, tel_sk_rec, BASE_UTC + 1728, 1728.0)
    assert p_timeout.primary_activity is _PA.COOLDOWN
    assert p_timeout.secondary_activity is _SA.DRAINING
    assert p_timeout.harvest_zones == ()
    assert p_timeout.wp_heatpump_cmd is False

    # 4. Defrost during CV_START_KICK clears partial compressor confirmation so
    # post-recovery requires a fresh 120 s hold and does not backdate run start.
    ex_sk2 = hp_executor.HpExecutor()
    ex_sk2.step(it26, _tel(z1_target=26), BASE_UTC, 0.0)
    assert (
        ex_sk2.step(
            it26,
            _tel(hp_on=False, z1_target=26, t_in_c=26.5, open_valves=(_ZK.WK,)),
            BASE_UTC + 228,
            228.0,
        ).primary_activity
        is _PA.CV_START_KICK
    )
    tel_sk_run = _tel(
        hp_on=True,
        z1_target=30,
        t_in_c=26.5,
        f_comp=25.0,
        pump=True,
        open_valves=(_ZK.WK,),
    )
    assert (
        ex_sk2.step(it26, tel_sk_run, BASE_UTC + 288, 288.0).primary_activity
        is _PA.CV_START_KICK
    )
    assert (
        ex_sk2.step(it26, tel_sk_run, BASE_UTC + 348, 348.0).primary_activity
        is _PA.CV_START_KICK
    )
    assert (
        ex_sk2.step(
            it26, replace(tel_sk_run, wp_defrosting=True), BASE_UTC + 400, 400.0
        ).primary_activity
        is _PA.DEFROST_HOLD
    )
    assert (
        ex_sk2.step(it26, tel_sk_run, BASE_UTC + 500, 500.0).primary_activity
        is _PA.DEFROST_HOLD
    )
    # Recovery finishes at +300 s (t=800): must NOT immediately confirm CV_HEATING!
    assert (
        ex_sk2.step(it26, tel_sk_run, BASE_UTC + 800, 800.0).primary_activity
        is _PA.CV_START_KICK
    )
    assert (
        ex_sk2.step(it26, tel_sk_run, BASE_UTC + 919, 919.0).primary_activity
        is _PA.CV_START_KICK
    )
    p_conf = ex_sk2.step(it26, tel_sk_run, BASE_UTC + 920, 920.0)
    assert p_conf.primary_activity is _PA.CV_HEATING
    assert (
        ex_sk2.export_persistence(
            utc_now=BASE_UTC + 920, mono_now=920.0
        ).run_started_utc
        == BASE_UTC + 800
    )


def test_executor_mid_defrost_export_and_restart_recovery() -> None:
    """Mid-defrost persistence export enforces full 300 s recovery across restart."""
    ex = hp_executor.HpExecutor()
    it_cv = _intent(cv_run=True, open_zones=(_ZK.WK,))
    tel_def = _tel(
        defrost=True, hp_on=True, f_comp=20.0, pump=True, open_valves=(_ZK.WK,)
    )
    p_def = ex.step(it_cv, tel_def, BASE_UTC, 1000.0)
    assert p_def.primary_activity is _PA.DEFROST_HOLD
    assert p_def.secondary_activity is _SA.HOLD

    export_utc = BASE_UTC + 30
    exp = ex.export_persistence(utc_now=export_utc, mono_now=1030.0)
    assert exp.defrost_ended_utc == export_utc

    boot_utc = export_utc + 45
    boot_mono = 2000.0
    tel_post = replace(tel_def, wp_defrosting=False)

    # Defrost ended during HA reboot: enforces full 300 s recovery hold.
    ex_done = hp_executor.HpExecutor.from_persistence(
        exp, boot_utc, boot_mono, live_telemetry=tel_post
    )
    assert ex_done.primary_activity is _PA.DEFROST_HOLD
    assert ex_done.secondary_activity is _SA.HOLD
    assert (
        ex_done.step(
            it_cv, tel_post, boot_utc + 299, boot_mono + 299.0
        ).primary_activity
        is _PA.DEFROST_HOLD
    )
    assert (
        ex_done.step(
            it_cv, tel_post, boot_utc + 300, boot_mono + 300.0
        ).primary_activity
        is not _PA.DEFROST_HOLD
    )

    # Still defrosting on boot: clears recovery timer until defrost actually ends.
    ex_still = hp_executor.HpExecutor.from_persistence(
        exp, boot_utc, boot_mono, live_telemetry=tel_def
    )
    assert ex_still.primary_activity is _PA.DEFROST_HOLD
    assert ex_still.secondary_activity is _SA.HOLD

    # Remains in active DEFROST_HOLD past 300 s while defrosting continues.
    assert (
        ex_still.step(
            it_cv, tel_def, boot_utc + 400, boot_mono + 400.0
        ).primary_activity
        is _PA.DEFROST_HOLD
    )

    # Recovery countdown starts only once wp_defrosting turns False.
    p_end = ex_still.step(it_cv, tel_post, boot_utc + 420, boot_mono + 420.0)
    assert p_end.primary_activity is _PA.DEFROST_HOLD
    assert (
        ex_still.export_persistence(
            utc_now=boot_utc + 420, mono_now=boot_mono + 420.0
        ).defrost_ended_utc
        == boot_utc + 420
    )
    assert (
        ex_still.step(
            it_cv, tel_post, boot_utc + 719, boot_mono + 719.0
        ).primary_activity
        is _PA.DEFROST_HOLD
    )
    assert (
        ex_still.step(
            it_cv, tel_post, boot_utc + 720, boot_mono + 720.0
        ).primary_activity
        is not _PA.DEFROST_HOLD
    )


def test_executor_cooling_passthrough_safe_hold_and_pvc_emergency_stop() -> None:
    """Verifies COOLING_PASSTHROUGH, SAFE_HOLD, PVC stop in SAFE_HOLD, and restore."""
    ex = hp_executor.HpExecutor()

    p_cool = ex.step(_intent(), _tel(cooling=True), BASE_UTC, 0.0)
    assert p_cool.primary_activity is _PA.COOLING_PASSTHROUGH
    assert p_cool.secondary_activity is _SA.HOLD
    assert _RC.WP_COOLING in p_cool.reasons

    # Non-direct heating mode enters SAFE_HOLD with mismatch flag, yet STILL
    # dispatches emergency z1="off" on PVC overtemp while HeishaMon is online.
    p_sh = ex.step(
        _intent(),
        _tel(wp_heating_mode="compensation", hp_on=True, t_surface_wk=27.2),
        BASE_UTC + 60,
        60.0,
    )
    assert p_sh.primary_activity is _PA.SAFE_HOLD
    assert p_sh.secondary_activity is _SA.HOLD
    assert p_sh.heating_mode_mismatch is True
    assert p_sh.wp_heatpump_cmd is False
    assert _RC.SAFE_HOLD in p_sh.reasons
    assert _RC.PVC_FLOOR_CAP in p_sh.reasons

    # HeishaMon offline enters SAFE_HOLD without emitting any commands.
    p_off = ex.step(
        _intent(),
        _tel(heishamon_online=False, hp_on=True, t_surface_wk=27.2),
        BASE_UTC + 90,
        90.0,
    )
    assert p_off.primary_activity is _PA.SAFE_HOLD
    assert p_off.wp_heatpump_cmd is None

    # Returning to online direct mode recovers cleanly to IDLE / IDLE.
    p_ok = ex.step(_intent(), _tel(), BASE_UTC + 120, 120.0)
    assert p_ok.primary_activity is _PA.IDLE
    assert p_ok.secondary_activity is _SA.IDLE

    # from_persistence with live telemetry: Tank+Harvest, Harvest, Cooling.
    ex_r = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(harvest_started_utc=BASE_UTC - 60),
        BASE_UTC,
        500.0,
        live_telemetry=_tel(
            wp_threeway_valve="Tank", f_comp=30.0, pump=True, open_valves=(_ZK.WK,)
        ),
    )
    assert ex_r.primary_activity is _PA.DHW
    assert ex_r.secondary_activity is _SA.BUFFER_HARVEST

    ex_r = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(harvest_started_utc=BASE_UTC - 60),
        BASE_UTC,
        500.0,
        live_telemetry=_tel(pump=True, open_valves=(_ZK.WK,)),
    )
    assert ex_r.primary_activity is _PA.IDLE
    assert ex_r.secondary_activity is _SA.BUFFER_HARVEST

    ex_r = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(),
        BASE_UTC,
        500.0,
        live_telemetry=_tel(cooling=True),
    )
    assert ex_r.primary_activity is _PA.COOLING_PASSTHROUGH
    assert ex_r.secondary_activity is _SA.HOLD


def test_executor_restore_wp_stopped_during_downtime_enforces_cooldown() -> None:
    """Restoring a previously running WP now stopped enters COOLDOWN for min_off_s."""
    opts = cc.UserPlannerOptions(min_off_s=1200)
    ex = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(
            wp_currently_running=True,
            run_started_utc=BASE_UTC - 600,
        ),
        BASE_UTC,
        1000.0,
        options=opts,
        live_telemetry=_tel(hp_on=False, f_comp=0.0, pump=False, open_valves=(_ZK.WK,)),
    )
    assert ex.primary_activity is _PA.COOLDOWN
    assert ex.secondary_activity is _SA.IDLE

    exp = ex.export_persistence(utc_now=BASE_UTC, mono_now=1000.0)
    assert exp.wp_currently_running is False
    assert exp.run_stopped_utc == BASE_UTC
    assert exp.run_started_utc is None

    it_cv = _intent(cv_run=True, open_zones=(_ZK.WK,))
    p_blk = ex.step(
        it_cv,
        _tel(hp_on=False, f_comp=0.0, pump=False, open_valves=(_ZK.WK,)),
        BASE_UTC + 60,
        1060.0,
    )
    assert p_blk.primary_activity is _PA.COOLDOWN
    assert _RC.MIN_OFF_COOLDOWN in p_blk.reasons
    assert p_blk.wp_heatpump_cmd is None


def test_executor_unavailable_heatpump_or_op_mode_enters_safe_hold() -> None:
    """Unavailable heatpump_on or op_mode enters SAFE_HOLD; PVC stop still works."""
    cv_intent = _intent(cv_run=True, open_zones=(_ZK.WK,))
    for hp_on, op_mode, t_surface, expected_hp_cmd in (
        (None, "Heat only", 27.5, None),
        (False, None, 22.0, None),
        (True, None, 27.5, False),
    ):
        tel = _tel(
            hp_on=hp_on,
            op_mode=op_mode,
            t_surface_wk=t_surface,
            open_valves=(_ZK.WK,),
        )
        plan = hp_executor.HpExecutor().step(cv_intent, tel, BASE_UTC, 0.0)
        assert plan.primary_activity is _PA.SAFE_HOLD
        assert plan.heating_mode_mismatch is False
        assert plan.wp_heatpump_cmd is expected_hp_cmd
        assert plan.wp_operating_mode_cmd is None


# ============================================================================
# 2. Layer 2A / 3 — Primary CV, Start-Kick, Step-Down, Guards & Hydraulics
# ============================================================================


def test_executor_start_kick_timeout_stepdown_guard_and_stepup() -> None:
    """Tests Start-Kick calc/120 s confirm/900 s timeout & Safe Step-Down/Up."""
    assert hp_guards.compute_start_kick_target_c(26, 24.5) == 28
    assert hp_guards.compute_start_kick_target_c(26, 31.5) == 34

    # 1. Start-Kick -> 120 s confirm -> CV_HEATING -> +0.50 °C / 300 s step-down & up.
    ex = hp_executor.HpExecutor()
    it26 = _intent(cv_run=True, t_sup_c=26, open_zones=(_ZK.WK,))
    ex.step(it26, _tel(z1_target=26), BASE_UTC, 0.0)
    p_k = ex.step(
        it26,
        _tel(hp_on=False, z1_target=26, t_in_c=26.5, open_valves=(_ZK.WK,)),
        BASE_UTC + 228,
        228.0,
    )
    assert p_k.primary_activity is _PA.CV_START_KICK
    assert p_k.secondary_activity is _SA.CV_FLOW
    assert p_k.wp_z1_target_cmd == 30  # ceil(26.5 + 3.5) = 30
    assert _RC.START_KICK in p_k.reasons

    # Confirm compressor >= 15 Hz for 120 s (288 -> 408 s) while outlet is still hot.
    tel30 = _tel(
        hp_on=True,
        z1_target=30,
        t_out_c=31.0,
        f_comp=30.0,
        pump=True,
        open_valves=(_ZK.WK,),
    )
    assert (
        ex.step(it26, tel30, BASE_UTC + 288, 288.0).primary_activity
        is _PA.CV_START_KICK
    )
    assert (
        ex.step(it26, tel30, BASE_UTC + 408, 408.0).primary_activity is _PA.CV_HEATING
    )

    # T_out = 30.75 (> 30.50) blocks step-down; T_out = 30.50 steps -1 °C to 29;
    # +299 s blocked; +300 s steps -1 °C to 28; step-up to 38 jumps clamped to 34!
    assert (
        ex.step(
            it26, replace(tel30, wp_outlet_temp_c=30.75), BASE_UTC + 468, 468.0
        ).wp_z1_target_cmd
        is None
    )
    assert (
        ex.step(
            it26, replace(tel30, wp_outlet_temp_c=30.50), BASE_UTC + 500, 500.0
        ).wp_z1_target_cmd
        == 29
    )
    tel29 = replace(tel30, wp_z1_target_temp_c=29, wp_outlet_temp_c=29.40)
    assert ex.step(it26, tel29, BASE_UTC + 799, 799.0).wp_z1_target_cmd is None
    assert ex.step(it26, tel29, BASE_UTC + 800, 800.0).wp_z1_target_cmd == 28
    p_up = ex.step(
        _intent(cv_run=True, t_sup_c=38, open_zones=(_ZK.WK,)),
        replace(tel29, wp_z1_target_temp_c=28),
        BASE_UTC + 1800,
        1800.0,
    )
    assert p_up.wp_z1_target_cmd == 34  # Direct step-up clamped to t_sup_max_c=34

    # 2. Start-Kick 900 s timeout: warm -> BUFFER_HARVEST; cold -> DRAINING.
    for buf_raw, exp_secondary in (
        (32.0, _SA.BUFFER_HARVEST),
        (23.0, _SA.DRAINING),
    ):
        ex_to = hp_executor.HpExecutor()
        ex_to.step(it26, _tel(z1_target=26), BASE_UTC, 0.0)
        ex_to.step(
            it26,
            _tel(hp_on=False, z1_target=26, t_in_c=26.5, open_valves=(_ZK.WK,)),
            BASE_UTC + 228,
            228.0,
        )
        p_to = ex_to.step(
            it26,
            _tel(
                hp_on=True,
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
        assert p_to.primary_activity is _PA.COOLDOWN
        assert p_to.secondary_activity is exp_secondary
        assert p_to.wp_heatpump_cmd is False


def test_executor_wax_overlap_pvc_debounce_and_dhw_min_off() -> None:
    """Verifies 228 s wax-valve overlap, 2-tick PVC debounce, and DHW min_off_s."""
    opts = cc.UserPlannerOptions(min_run_s=60, min_off_s=1200)
    ex = hp_executor.HpExecutor(opts)
    t_cv, u_cv = _boot_cv(ex, open_zones=(_ZK.WK,))

    # Live zone switch wk -> slaapkamer while pump is ON keeps wk open for
    # >= 228 s while slaapkamer opens, then closes wk cleanly at +228 s.
    it_sw = _intent(cv_run=True, t_sup_c=28, open_zones=(_ZK.SLAAPKAMER,))
    p_sw0 = ex.step(
        it_sw,
        _tel(hp_on=True, f_comp=25.0, pump=True, open_valves=(_ZK.WK,)),
        u_cv + 60,
        t_cv + 60.0,
    )
    assert dict(p_sw0.valve_cmds) == {_ZK.SLAAPKAMER: True}  # wk NOT closed yet!

    p_sw227 = ex.step(
        it_sw,
        _tel(
            hp_on=True,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
        ),
        u_cv + 287,
        t_cv + 287.0,
    )
    assert _ZK.WK not in p_sw227.valve_cmds

    p_sw228 = ex.step(
        it_sw,
        _tel(
            hp_on=True,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
        ),
        u_cv + 288,
        t_cv + 288.0,
    )
    assert dict(p_sw228.valve_cmds) == {_ZK.WK: False}

    # Live 2-tick PVC debounce (> 27.0 °C & < 27.1 °C):
    # single spike -> stays CV_HEATING; drop to 26.95 resets counter;
    # two consecutive 27.05 ticks -> trips stop!
    ex_pvc = hp_executor.HpExecutor(opts)
    t_pvc, u_pvc = _boot_cv(ex_pvc, open_zones=(_ZK.WK,))
    tel_base = _tel(hp_on=True, f_comp=25.0, pump=True, open_valves=(_ZK.WK,))
    it_wk = _intent(cv_run=True, t_sup_c=28, open_zones=(_ZK.WK,))
    assert (
        ex_pvc.step(
            it_wk, replace(tel_base, t_surface_wk_c=27.05), u_pvc + 60, t_pvc + 60.0
        ).primary_activity
        is _PA.CV_HEATING
    )
    assert (
        ex_pvc.step(
            it_wk, replace(tel_base, t_surface_wk_c=26.95), u_pvc + 120, t_pvc + 120.0
        ).primary_activity
        is _PA.CV_HEATING
    )
    assert (
        ex_pvc.step(
            it_wk, replace(tel_base, t_surface_wk_c=27.05), u_pvc + 180, t_pvc + 180.0
        ).primary_activity
        is _PA.CV_HEATING
    )
    p_pvc2 = ex_pvc.step(
        it_wk,
        replace(tel_base, t_surface_wk_c=27.05, t_buf_top_raw_c=24.0),
        u_pvc + 240,
        t_pvc + 240.0,
    )
    assert p_pvc2.wp_heatpump_cmd is False
    assert p_pvc2.primary_activity is _PA.COOLDOWN
    assert p_pvc2.secondary_activity is _SA.DRAINING
    assert p_pvc2.harvest_zones == ()
    assert _RC.PVC_FLOOR_CAP in p_pvc2.reasons

    # Drain finishes at +5 s -> IDLE secondary, COOLDOWN primary blocks planned DHW!
    p_dr = ex_pvc.step(
        _intent(dhw_run=True),
        _tel(hp_on=False, pump=False, open_valves=(_ZK.WK,), buf_top_raw=20.0),
        u_pvc + 245,
        t_pvc + 245.0,
    )
    assert p_dr.primary_activity is _PA.COOLDOWN
    assert p_dr.secondary_activity is _SA.IDLE
    assert p_dr.valve_cmds.get(_ZK.WK) is False

    p_wait = ex_pvc.step(
        _intent(dhw_run=True),
        _tel(hp_on=False, pump=False, buf_top_raw=20.0),
        u_pvc + 700,
        t_pvc + 700.0,
    )
    assert p_wait.primary_activity is _PA.COOLDOWN
    assert _RC.MIN_OFF_COOLDOWN in p_wait.reasons
    assert p_wait.wp_operating_mode_cmd is None
    assert p_wait.wp_heatpump_cmd is None

    # After min_off_s (1200 s from t_pvc + 240 = t_pvc + 1440): DHW starts cleanly
    # in 2 steps from Rust (Heat only -> dhw_only, then hp_on=True, then force_dhw).
    it_dhw_go = _intent(dhw_run=True, dhw_force_pulse=True, dhw_target_c=56)
    p_go = ex_pvc.step(
        it_dhw_go,
        _tel(hp_on=False, pump=False, dhw_target=52.0, buf_top_raw=20.0),
        u_pvc + 1440,
        t_pvc + 1440.0,
    )
    assert p_go.primary_activity is _PA.DHW
    assert p_go.wp_operating_mode_cmd == "dhw_only"
    assert p_go.wp_heatpump_cmd is None
    assert p_go.wp_force_dhw_cmd is False
    assert p_go.wp_dhw_target_cmd == 56

    p_go2 = ex_pvc.step(
        it_dhw_go,
        _tel(
            hp_on=False,
            op_mode="DHW only",
            pump=False,
            dhw_target=56.0,
            buf_top_raw=20.0,
        ),
        u_pvc + 1500,
        t_pvc + 1500.0,
    )
    assert p_go2.primary_activity is _PA.DHW
    assert p_go2.wp_heatpump_cmd is True
    assert p_go2.wp_operating_mode_cmd is None
    assert p_go2.wp_force_dhw_cmd is False

    p_go3 = ex_pvc.step(
        it_dhw_go,
        _tel(
            hp_on=True,
            op_mode="DHW only",
            pump=False,
            dhw_target=56.0,
            buf_top_raw=20.0,
        ),
        u_pvc + 1560,
        t_pvc + 1560.0,
    )
    assert p_go3.primary_activity is _PA.DHW
    assert p_go3.wp_heatpump_cmd is None
    assert p_go3.wp_operating_mode_cmd is None
    assert p_go3.wp_force_dhw_cmd is True

    # Also verify planned DHW min_off_s block while BUFFER_HARVEST is running!
    ex_bh = hp_executor.HpExecutor(opts)
    t_bh_cv, u_bh_cv = _boot_cv(ex_bh, open_zones=(_ZK.WK,))
    p_bh = ex_bh.step(
        _intent(cv_run=False),
        _tel(
            hp_on=True,
            f_comp=20.0,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=30.0,
        ),
        u_bh_cv + 60,
        t_bh_cv + 60.0,
    )
    assert p_bh.primary_activity is _PA.COOLDOWN
    assert p_bh.secondary_activity is _SA.BUFFER_HARVEST
    p_bh_dhw = ex_bh.step(
        _intent(dhw_run=True),
        _tel(hp_on=False, pump=True, open_valves=(_ZK.WK,), buf_top_raw=30.0),
        u_bh_cv + 120,
        t_bh_cv + 120.0,
    )
    assert p_bh_dhw.primary_activity is _PA.COOLDOWN
    assert p_bh_dhw.secondary_activity is _SA.BUFFER_HARVEST
    assert _RC.MIN_OFF_COOLDOWN in p_bh_dhw.reasons
    assert p_bh_dhw.wp_operating_mode_cmd is None
    assert p_bh_dhw.wp_heatpump_cmd is None


def test_executor_min_run_min_off_and_frost_guard_bypass() -> None:
    """Enforces min_run_s/min_off_s while letting FROST_GUARD bypass cooldown & cap."""
    opts = cc.UserPlannerOptions(min_run_s=600, min_off_s=1200, eeprom_daily_cap=40)
    ex = hp_executor.HpExecutor(opts)
    t_cv, u_cv = _boot_cv(ex, open_zones=(_ZK.WK,))

    # Before min_run_s (600 s): CV keeps heating even if cv_run_requested=False.
    p_hold = ex.step(
        _intent(cv_run=False),
        _tel(hp_on=True, f_comp=25.0, pump=True, open_valves=(_ZK.WK,)),
        u_cv + 599,
        t_cv + 599.0,
    )
    assert p_hold.primary_activity is _PA.CV_HEATING
    assert p_hold.wp_heatpump_cmd is None

    # At min_run_s (600 s): CV stops cleanly into COOLDOWN + DRAINING (cold buffer).
    p_stop = ex.step(
        _intent(cv_run=False),
        _tel(
            hp_on=True,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=20.0,
        ),
        u_cv + 600,
        t_cv + 600.0,
    )
    assert p_stop.primary_activity is _PA.COOLDOWN
    assert p_stop.secondary_activity is _SA.DRAINING
    assert p_stop.wp_heatpump_cmd is False

    # Normal CV demand during min_off_s is blocked in COOLDOWN.
    p_blk = ex.step(
        _intent(cv_run=True, open_zones=(_ZK.WK,)),
        _tel(hp_on=False, pump=False, open_valves=(_ZK.WK,), buf_top_raw=20.0),
        u_cv + 605,
        t_cv + 605.0,
    )
    assert p_blk.primary_activity is _PA.COOLDOWN
    assert _RC.MIN_OFF_COOLDOWN in p_blk.reasons
    assert p_blk.wp_heatpump_cmd is None

    # FROST_GUARD bypasses both min_off_s cooldown AND the 40/40 EEPROM cap!
    full_log = tuple(BASE_UTC - 100 - i for i in range(40))
    ex_fr = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(
            run_stopped_utc=BASE_UTC - 60,
            eeprom_write_timestamps_24h=full_log,
        ),
        BASE_UTC,
        1000.0,
        options=opts,
        live_telemetry=_tel(open_valves=(_ZK.WK,), pump=True),
    )
    it_frost = _intent(
        cv_run=True,
        open_zones=(_ZK.WK,),
        kind_override={_ZK.WK: _VK.FROST_GUARD},
    )
    p_frost = ex_fr.step(
        it_frost,
        _tel(
            hp_on=False,
            t_in_c=20.0,
            pump=False,
            open_valves=(_ZK.WK,),
            t_air_overrides={_ZK.WK: 13.5},
        ),
        BASE_UTC + 10,
        1010.0,
    )
    assert p_frost.primary_activity is _PA.CV_HEATING
    assert p_frost.wp_heatpump_cmd is True
    assert _RC.FROST_GUARD in p_frost.reasons


def test_executor_pvc_trip_overlap_safety_and_drain_2s_retry() -> None:
    """Checks PVC immediate trip valve isolation, overlap selection, and drain."""
    opts = cc.UserPlannerOptions(min_run_s=60)

    # 1a. WK open >= 228 s, SLAAPKAMER open only 60 s (< 228 s), warm buffer:
    # PVC trip on WK MUST drain (never close WK with pump ON without a safe >= 228 s
    # open valve)!
    ex_unready = hp_executor.HpExecutor(opts)
    t_ur, u_ur = _boot_cv(ex_unready, open_zones=(_ZK.WK,))
    ex_unready.step(
        _intent(cv_run=True, open_zones=(_ZK.WK, _ZK.SLAAPKAMER)),
        _tel(hp_on=True, f_comp=25.0, pump=True, open_valves=(_ZK.WK,)),
        u_ur + 60,
        t_ur + 60.0,
    )
    p_pvc_dr = ex_unready.step(
        _intent(cv_run=True, open_zones=(_ZK.WK, _ZK.SLAAPKAMER)),
        _tel(
            hp_on=True,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
            t_surface_wk=27.2,
            buf_top_raw=32.0,
        ),
        u_ur + 120,
        t_ur + 120.0,
    )
    assert p_pvc_dr.primary_activity is _PA.COOLDOWN
    assert p_pvc_dr.secondary_activity is _SA.DRAINING
    assert p_pvc_dr.wp_heatpump_cmd is False
    assert p_pvc_dr.ec_pump_cmd is False
    assert dict(p_pvc_dr.valve_cmds) == {}
    assert p_pvc_dr.harvest_zones == ()
    assert _RC.PVC_FLOOR_CAP in p_pvc_dr.reasons

    # 1b. Both WK & SLAAPKAMER pre-opened >= 228 s -> PVC immediate trip (27.2 °C)
    # harvests into SLAAPKAMER and closes WK immediately!
    ex_hv = hp_executor.HpExecutor(opts)
    t_hv, u_hv = _boot_cv(ex_hv, open_zones=(_ZK.WK, _ZK.SLAAPKAMER))
    p_pvc_hv = ex_hv.step(
        _intent(cv_run=True, open_zones=(_ZK.WK, _ZK.SLAAPKAMER)),
        _tel(
            hp_on=True,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
            t_surface_wk=27.2,
            buf_top_raw=32.0,
        ),
        u_hv + 60,
        t_hv + 60.0,
    )
    assert p_pvc_hv.primary_activity is _PA.COOLDOWN
    assert p_pvc_hv.secondary_activity is _SA.BUFFER_HARVEST
    assert p_pvc_hv.wp_heatpump_cmd is False
    assert p_pvc_hv.valve_cmds.get(_ZK.WK) is False
    assert _ZK.SLAAPKAMER not in p_pvc_hv.valve_cmds
    assert _RC.PVC_FLOOR_CAP in p_pvc_hv.reasons

    # 2. WK not pre-opened while SLAAPKAMER is -> hot-swap holds SLAAPKAMER, closes WK!
    ex_keep = hp_executor.HpExecutor(opts)
    t_k, u_k = _boot_cv(ex_keep, open_zones=(_ZK.SLAAPKAMER,))
    ex_keep.step(
        _intent(cv_run=True, open_zones=(_ZK.SLAAPKAMER, _ZK.WK)),
        _tel(hp_on=True, f_comp=25.0, pump=True, open_valves=(_ZK.SLAAPKAMER,)),
        u_k + 60,
        t_k + 60.0,
    )
    p_sw = ex_keep.step(
        _intent(cv_run=True, open_zones=(_ZK.BADKAMER,)),
        _tel(
            hp_on=True,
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

    # 3. Drain retry delay: 2.0 s once elapsed >= 5.0 s, forces close at 10.0 s!
    ex_dr = hp_executor.HpExecutor(opts)
    t_d, u_d = _boot_cv(ex_dr, open_zones=(_ZK.WK,))
    tel_pump_on = _tel(hp_on=False, pump=True, open_valves=(_ZK.WK,), buf_top_raw=20.0)
    p_dr0 = ex_dr.step(
        _intent(cv_run=False),
        replace(tel_pump_on, wp_heatpump_on=True, wp_compressor_freq_hz=20.0),
        u_d + 60,
        t_d + 60.0,
    )
    assert p_dr0.secondary_activity is _SA.DRAINING
    assert p_dr0.harvest_zones == ()
    assert p_dr0.follow_up_delay_s == pytest.approx(5.0)

    p_5 = ex_dr.step(_intent(), tel_pump_on, u_d + 65, t_d + 65.0)
    assert p_5.secondary_activity is _SA.DRAINING
    assert p_5.harvest_zones == ()
    assert p_5.follow_up_delay_s == pytest.approx(2.0)

    p_7 = ex_dr.step(_intent(), tel_pump_on, u_d + 67, t_d + 67.0)
    assert p_7.secondary_activity is _SA.DRAINING
    assert p_7.follow_up_delay_s == pytest.approx(2.0)

    p_9 = ex_dr.step(_intent(), tel_pump_on, u_d + 69, t_d + 69.0)
    assert p_9.secondary_activity is _SA.DRAINING
    assert p_9.follow_up_delay_s == pytest.approx(1.0)

    p_10 = ex_dr.step(_intent(), tel_pump_on, u_d + 70, t_d + 70.0)
    assert p_10.secondary_activity is _SA.IDLE
    assert p_10.valve_cmds.get(_ZK.WK) is False


# ============================================================================
# 3. Primary DHW, EEPROM Budget & Weekly ZOMER Exercise
# ============================================================================


def test_executor_stop_safety_exemptions_warning_and_harvest_failsafes_under_cap() -> (
    None
):
    """EEPROM 80% warning, 40/40 block, stop/safety exemptions & harvest failsafes."""
    opts = cc.UserPlannerOptions(eeprom_daily_cap=40, min_run_s=60, min_off_s=60)

    # 1. Warning triggers at 80% (32/40) while cap_hit stays False.
    warn_log = tuple(BASE_UTC - 100 - i for i in range(32))
    ex_warn = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(eeprom_write_timestamps_24h=warn_log),
        BASE_UTC,
        1000.0,
        options=opts,
    )
    p_warn = ex_warn.step(_intent(), _tel(), BASE_UTC, 1000.0)
    assert p_warn.eeprom_warning is True
    assert p_warn.eeprom_cap_hit is False

    full_log = tuple(BASE_UTC - 100 - i for i in range(40))

    # 2. CV stop (z1="off") & PVC emergency stop bypass the 40/40 cap!
    ex_stop = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(
            wp_currently_running=True,
            run_started_utc=BASE_UTC - 600,
            eeprom_write_timestamps_24h=full_log,
        ),
        BASE_UTC,
        1000.0,
        options=opts,
    )
    p_pvc = ex_stop.step(
        _intent(cv_run=True, open_zones=(_ZK.WK,)),
        _tel(
            hp_on=True,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK,),
            t_surface_wk=27.2,
        ),
        BASE_UTC + 60,
        1060.0,
    )
    assert p_pvc.wp_heatpump_cmd is False
    assert p_pvc.secondary_activity is _SA.DRAINING

    # 4. DHW stop (wp_heatpump_cmd=False) bypasses the 40/40 cap without heat_only!
    ex_dhw = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(eeprom_write_timestamps_24h=full_log),
        BASE_UTC,
        1000.0,
        options=opts,
        live_telemetry=_tel(wp_threeway_valve="Tank", op_mode="DHW only", hp_on=True),
    )
    assert ex_dhw.primary_activity is _PA.DHW
    p_dhw_off = ex_dhw.step(
        _intent(dhw_run=False),
        _tel(wp_threeway_valve="Room", op_mode="DHW only", hp_on=True),
        BASE_UTC + 60,
        1060.0,
    )
    assert p_dhw_off.wp_heatpump_cmd is False
    assert p_dhw_off.wp_operating_mode_cmd is None
    assert p_dhw_off.primary_activity is _PA.IDLE
    assert p_dhw_off.eeprom_writes_24h == 41

    # 4. Missing buffer top sensor (None) exits harvest immediately under 40/40 cap.
    it_cv = _intent(ts_utc=BASE_UTC, cv_run=True, open_zones=(_ZK.WK,))
    ex_none = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(
            harvest_started_utc=BASE_UTC - 60,
            eeprom_write_timestamps_24h=full_log,
        ),
        BASE_UTC,
        1000.0,
        options=opts,
        live_telemetry=_tel(
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=30.0,
            t_air_overrides={_ZK.WK: 19.0},
        ),
    )
    p_none = ex_none.step(
        it_cv,
        _tel(
            hp_on=False,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=None,
            t_air_overrides={_ZK.WK: 19.0},
        ),
        BASE_UTC + 1,
        1001.0,
    )
    assert p_none.secondary_activity is _SA.DRAINING
    assert p_none.harvest_zones == ()
    assert p_none.ec_pump_cmd is False


def test_eeprom_budget_from_persisted_filters_and_sorts_for_prune() -> None:
    """Filters expired entries (`<= cutoff`), sorts ascending, and prunes oldest."""
    cutoff_utc = BASE_UTC - hp_guards.EEPROM_WINDOW_S
    edge_valid = cutoff_utc + 1
    raw = (
        BASE_UTC - 10,
        cutoff_utc,
        BASE_UTC - 300,
        cutoff_utc - 10,
        edge_valid,
        BASE_UTC - 100,
    )

    budget = hp_guards.EepromBudget.from_persisted(raw, BASE_UTC)
    expected = (edge_valid, BASE_UTC - 300, BASE_UTC - 100, BASE_UTC - 10)
    assert budget.writes_24h == len(expected)
    assert budget.export_timestamps(BASE_UTC) == expected

    budget.prune(BASE_UTC + 1)
    assert budget.writes_24h == 3
    assert budget.export_timestamps(None) == (
        BASE_UTC - 300,
        BASE_UTC - 100,
        BASE_UTC - 10,
    )


def test_executor_eeprom_cap_prevents_waiting_valves_oscillation_allows_harvest() -> (
    None
):
    """EEPROM 24h cap avoids WAITING_VALVES valve cycling yet allows cold harvest."""
    opts = cc.UserPlannerOptions(eeprom_daily_cap=40)
    full_log = tuple(BASE_UTC - 100 - i for i in range(40))
    ex = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(eeprom_write_timestamps_24h=full_log),
        BASE_UTC,
        1000.0,
        options=opts,
    )

    # With cap hit, frost guard off, Z1 off, CV requested, and WK closed:
    # executor stays IDLE and never opens WK across 0..360 s.
    it_cv = _intent(ts_utc=BASE_UTC, cv_run=True, open_zones=(_ZK.WK,))
    for offset_s in range(0, 361, 60):
        p = ex.step(
            it_cv,
            _tel(hp_on=False, buf_top_raw=22.0, open_valves=()),
            BASE_UTC + offset_s,
            1000.0 + float(offset_s),
        )
        assert p.eeprom_cap_hit is True
        assert p.primary_activity is _PA.IDLE
        assert p.secondary_activity is _SA.IDLE
        assert dict(p.valve_cmds) == {}
        assert p.wp_heatpump_cmd is None

    # Warm buffer + demanding zone still allows cold buffer harvesting under cap.
    tel_warm_closed = _tel(
        hp_on=False,
        buf_top_raw=30.0,
        t_floor_wk=23.0,
        open_valves=(),
        t_air_overrides={_ZK.WK: 18.0},
    )
    p_pre = ex.step(it_cv, tel_warm_closed, BASE_UTC + 420, 1420.0)
    assert p_pre.primary_activity is _PA.IDLE
    assert p_pre.secondary_activity is _SA.PREOPENING
    assert p_pre.harvest_zones == (_ZK.WK,)
    assert dict(p_pre.valve_cmds) == {_ZK.WK: True}
    assert p_pre.wp_heatpump_cmd is None

    p_harv = ex.step(
        it_cv,
        replace(
            tel_warm_closed,
            valve_open_by_zone={zk: (zk is _ZK.WK) for zk in zones.CANONICAL_ZONE_KEYS},
        ),
        BASE_UTC + 648,
        1648.0,
    )
    assert p_harv.primary_activity is _PA.IDLE
    assert p_harv.secondary_activity is _SA.BUFFER_HARVEST
    assert p_harv.harvest_zones == (_ZK.WK,)
    assert p_harv.ec_pump_cmd is True
    assert p_harv.wp_heatpump_cmd is None


def test_executor_dhw_defer_pending_target_op_mode_norm_and_none_op_mode() -> None:
    """Checks defer_planned_dhw, Sonoff mutex, pending DHW target, and op_mode norm."""
    assert hp_guards.normalize_operating_mode("heat+tank") == "heat_dhw"
    assert hp_guards.normalize_operating_mode("Heat+Tank") == "heat_dhw"
    assert hp_guards.normalize_operating_mode("heattank") == "heat_dhw"
    assert hp_guards.normalize_operating_mode("Heat Tank") == "heat_dhw"

    ex = hp_executor.HpExecutor()
    # defer_planned_dhw=True blocks planned DHW start from IDLE.
    p_def = ex.step(
        _intent(dhw_run=True),
        _tel(wp_threeway_valve="Room", op_mode="Heat only"),
        BASE_UTC,
        0.0,
        defer_planned_dhw=True,
    )
    assert p_def.primary_activity is _PA.IDLE
    assert p_def.wp_operating_mode_cmd is None
    assert p_def.wp_heatpump_cmd is None

    # Live sonoff_heater_on=True also blocks planned DHW start.
    p_son = ex.step(
        _intent(dhw_run=True),
        _tel(wp_threeway_valve="Room", op_mode="Heat only", sonoff_on=True),
        BASE_UTC + 60,
        60.0,
    )
    assert p_son.primary_activity is _PA.IDLE
    assert p_son.wp_operating_mode_cmd is None
    assert p_son.wp_heatpump_cmd is None

    # Pending DHW target write: writes when 3-way valve is Room and target differs,
    # skips when 3-way valve is Tank or target already matches.
    p_tgt = ex.step(
        _intent(dhw_target_c=56),
        _tel(wp_threeway_valve="Room", dhw_target=52.0),
        BASE_UTC + 180,
        180.0,
    )
    assert p_tgt.wp_dhw_target_cmd == 56
    p_tgt_tank = ex.step(
        _intent(dhw_target_c=56),
        _tel(wp_threeway_valve="Tank", dhw_target=52.0),
        BASE_UTC + 240,
        240.0,
    )
    assert p_tgt_tank.wp_dhw_target_cmd is None

    opts = cc.UserPlannerOptions(min_off_s=1200)
    # Already running in "Heat+Tank" -> single dhw_only write, hp_on unchanged.
    ex2 = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(run_stopped_utc=BASE_UTC - 1260),
        BASE_UTC,
        1260.0,
        options=opts,
    )
    p2 = ex2.step(
        _intent(dhw_run=True),
        _tel(
            hp_on=True,
            op_mode="Heat+Tank",
            wp_threeway_valve="Room",
        ),
        BASE_UTC,
        1260.0,
    )
    assert p2.primary_activity is _PA.DHW
    assert p2.wp_operating_mode_cmd == "dhw_only"
    assert p2.wp_heatpump_cmd is None
    assert p2.eeprom_writes_24h == 1

    # External Tank activation during COOLDOWN (dhw_run=False) enters DHW with 0 writes.
    ex3 = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(run_stopped_utc=BASE_UTC - 300),
        BASE_UTC,
        300.0,
        options=opts,
    )
    p3 = ex3.step(
        _intent(dhw_run=False),
        _tel(
            hp_on=True,
            op_mode="heattank",
            wp_threeway_valve="Tank",
        ),
        BASE_UTC,
        300.0,
    )
    assert p3.primary_activity is _PA.DHW
    assert p3.wp_heatpump_cmd is None
    assert p3.wp_operating_mode_cmd is None
    assert p3.eeprom_writes_24h == 0


def test_executor_dhw_1min_exit_via_dhw_seen_tank_and_no_stale_reentry() -> None:
    """Tank -> Room exits immediately on stale 15 m intent without re-entry."""
    opts = cc.UserPlannerOptions(min_off_s=1200)
    ex = hp_executor.HpExecutor(opts)
    mhi = mhi_mod.MhiAcGuard()
    dhw_rt = cc.DhwRuntimeState()
    stale_intent = _intent(ts_utc=BASE_UTC, dhw_run=True, dhw_force_pulse=True)

    # Tick 0: enters DHW from Rust while 3-way valve is still Room; dhw_seen_tank=False.
    r0 = execution_pipeline.step_domain_execution(
        ex,
        mhi,
        dhw_rt,
        stale_intent,
        _tel(ts_utc=BASE_UTC, wp_threeway_valve="Room", op_mode="Heat only"),
        opts,
        BASE_UTC,
        0.0,
    )
    assert r0.step_plan.primary_activity is _PA.DHW
    assert r0.step_plan.wp_operating_mode_cmd == "dhw_only"
    assert r0.step_plan.wp_heatpump_cmd is None
    assert r0.step_plan.wp_force_dhw_cmd is False

    # Tick 1 (+60 s): 3-way valve moves to Tank -> dhw_seen_tank latches True.
    r1 = execution_pipeline.step_domain_execution(
        ex,
        mhi,
        r0.dhw_runtime,
        stale_intent,
        _tel(
            ts_utc=BASE_UTC + 60,
            wp_threeway_valve="Tank",
            op_mode="DHW only",
            hp_on=True,
            f_comp=35.0,
        ),
        opts,
        BASE_UTC + 60,
        60.0,
    )
    assert r1.step_plan.primary_activity is _PA.DHW
    assert r1.step_plan.wp_heatpump_cmd is None
    assert r1.step_plan.wp_operating_mode_cmd is None
    assert r1.dhw_runtime.last_dhw_completed_utc is None

    # Tick 2 (+120 s): Tank -> Room while stale intent STILL has dhw_run_requested!
    r2 = execution_pipeline.step_domain_execution(
        ex,
        mhi,
        r1.dhw_runtime,
        stale_intent,
        _tel(
            ts_utc=BASE_UTC + 120,
            wp_threeway_valve="Room",
            op_mode="DHW only",
            hp_on=True,
            f_comp=0.0,
            dhw_top=52.0,
            dhw_ntc=51.5,
        ),
        opts,
        BASE_UTC + 120,
        120.0,
    )
    assert r2.step_plan.primary_activity is _PA.COOLDOWN
    assert r2.step_plan.wp_heatpump_cmd is False
    assert r2.step_plan.wp_operating_mode_cmd is None
    assert r2.dhw_runtime.last_dhw_completed_utc == BASE_UTC + 120

    # Tick 3 (+180 s, same stale intent): dormant DHW only stays in COOLDOWN (0 writes).
    r3 = execution_pipeline.step_domain_execution(
        ex,
        mhi,
        r2.dhw_runtime,
        stale_intent,
        _tel(ts_utc=BASE_UTC + 180, wp_threeway_valve="Room", op_mode="DHW only"),
        opts,
        BASE_UTC + 180,
        180.0,
    )
    assert r3.step_plan.primary_activity is _PA.COOLDOWN
    assert r3.step_plan.wp_heatpump_cmd is None
    assert r3.step_plan.wp_operating_mode_cmd is None

    # Tick 4 (+1320 s, cooldown expired, STILL same generated_utc): stays IDLE!
    r4 = execution_pipeline.step_domain_execution(
        ex,
        mhi,
        r3.dhw_runtime,
        stale_intent,
        _tel(ts_utc=BASE_UTC + 1320, wp_threeway_valve="Room", op_mode="DHW only"),
        opts,
        BASE_UTC + 1320,
        1320.0,
    )
    assert r4.step_plan.primary_activity is _PA.IDLE
    assert r4.step_plan.wp_heatpump_cmd is None
    assert r4.step_plan.wp_operating_mode_cmd is None
    assert r4.step_plan.wp_force_dhw_cmd is False

    # Tick 5 (+1380 s): a brand-new planning tick (new generated_utc) clears latch.
    fresh_intent = _intent(ts_utc=BASE_UTC + 900, dhw_run=True, dhw_force_pulse=True)
    r5 = execution_pipeline.step_domain_execution(
        ex,
        mhi,
        r4.dhw_runtime,
        fresh_intent,
        _tel(ts_utc=BASE_UTC + 1380, wp_threeway_valve="Room", op_mode="DHW only"),
        opts,
        BASE_UTC + 1380,
        1380.0,
    )
    assert r5.step_plan.primary_activity is _PA.DHW
    assert r5.step_plan.wp_heatpump_cmd is True
    assert r5.step_plan.wp_operating_mode_cmd is None
    assert r5.step_plan.wp_force_dhw_cmd is False


def test_executor_dhw_completion_latches_compressor_freq_on_completion_tick() -> None:
    """DHW completion latches f_comp >= 15 Hz on the completion tick into COOLDOWN."""
    opts = cc.UserPlannerOptions(min_off_s=1200)
    ex = hp_executor.HpExecutor(opts)
    it_dhw = _intent(ts_utc=BASE_UTC, dhw_run=True)

    # Enter DHW with 3-way valve on Tank while compressor is still at 0 Hz.
    p0 = ex.step(
        it_dhw,
        _tel(
            wp_threeway_valve="Tank",
            op_mode="DHW only",
            hp_on=True,
            f_comp=0.0,
            open_valves=(_ZK.WK,),
        ),
        BASE_UTC,
        0.0,
    )
    assert p0.primary_activity is _PA.DHW
    assert ex.dhw_just_completed is False

    # Completion tick reports 3-way back on Room while f_comp is still >= 15 Hz.
    p1 = ex.step(
        it_dhw,
        _tel(
            wp_threeway_valve="Room",
            op_mode="DHW only",
            hp_on=True,
            f_comp=22.0,
            open_valves=(_ZK.WK,),
        ),
        BASE_UTC + 240,
        240.0,
    )
    assert ex.dhw_just_completed is True
    assert p1.primary_activity is _PA.COOLDOWN
    assert p1.wp_heatpump_cmd is False
    assert p1.wp_operating_mode_cmd is None
    assert ex.export_persistence().run_stopped_utc == BASE_UTC + 240

    # Next tick within min_off_s blocks CV start even with WK already preopened.
    p2 = ex.step(
        _intent(ts_utc=BASE_UTC + 300, cv_run=True, open_zones=(_ZK.WK,)),
        _tel(
            hp_on=False,
            wp_threeway_valve="Room",
            op_mode="DHW only",
            f_comp=0.0,
            open_valves=(_ZK.WK,),
        ),
        BASE_UTC + 300,
        300.0,
    )
    assert p2.primary_activity is _PA.COOLDOWN
    assert _RC.MIN_OFF_COOLDOWN in p2.reasons
    assert p2.wp_operating_mode_cmd is None
    assert p2.wp_heatpump_cmd is None
    assert p2.wp_z1_target_cmd is None


def test_pipeline_dhw_exit_without_seen_tank_no_false_completion() -> None:
    """Exiting DHW without ever seeing Tank must not stamp DHW completion."""
    opts = cc.UserPlannerOptions()
    ex = hp_executor.HpExecutor(opts)
    mhi = mhi_mod.MhiAcGuard()

    r0 = execution_pipeline.step_domain_execution(
        ex,
        mhi,
        cc.DhwRuntimeState(),
        _intent(ts_utc=BASE_UTC, dhw_run=True, dhw_force_pulse=True),
        _tel(ts_utc=BASE_UTC, wp_threeway_valve="Room", op_mode="Heat only"),
        opts,
        BASE_UTC,
        0.0,
    )
    assert r0.step_plan.primary_activity is _PA.DHW
    assert r0.step_plan.wp_operating_mode_cmd == "dhw_only"
    assert r0.step_plan.wp_heatpump_cmd is None

    r1 = execution_pipeline.step_domain_execution(
        ex,
        mhi,
        r0.dhw_runtime,
        _intent(ts_utc=BASE_UTC + 60, dhw_run=False),
        _tel(
            ts_utc=BASE_UTC + 60,
            wp_threeway_valve="Room",
            op_mode="DHW only",
            hp_on=True,
        ),
        opts,
        BASE_UTC + 60,
        60.0,
    )
    assert r1.step_plan.primary_activity is _PA.IDLE
    assert r1.step_plan.wp_heatpump_cmd is False
    assert r1.step_plan.wp_operating_mode_cmd is None
    assert r1.dhw_runtime.last_dhw_completed_utc is None


@pytest.mark.parametrize(
    ("veto_kwargs", "expected_primary"),
    [
        ({"defrost": True}, _PA.DEFROST_HOLD),
        ({"cooling": True}, _PA.COOLING_PASSTHROUGH),
        ({"heishamon_online": False}, _PA.SAFE_HOLD),
    ],
)
def test_pipeline_dhw_veto_does_not_stamp_completion(
    veto_kwargs: dict[str, Any],
    expected_primary: cc.PrimaryActivity,
) -> None:
    """Defrost/cooling/offline veto in DHW must not stamp DHW completion."""
    opts = cc.UserPlannerOptions()
    ex = hp_executor.HpExecutor(opts)
    mhi = mhi_mod.MhiAcGuard()
    dhw_intent = _intent(ts_utc=BASE_UTC, dhw_run=True, dhw_force_pulse=True)

    r0 = execution_pipeline.step_domain_execution(
        ex,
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
    assert r0.step_plan.primary_activity is _PA.DHW

    r1 = execution_pipeline.step_domain_execution(
        ex,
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
    assert r1.step_plan.primary_activity is expected_primary
    assert ex.dhw_just_completed is False
    assert r1.dhw_runtime.last_dhw_completed_utc is None


def test_executor_dhw_pulse_throttle_cap_guard_and_cv_takeover_min_off() -> None:
    """DHW 300 s force-pulse throttle, EEPROM cap guard, and CV->DHW min_off."""
    opts = cc.UserPlannerOptions(eeprom_daily_cap=2, min_run_s=600, min_off_s=1200)
    ex = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(
            wp_currently_running=True,
            run_started_utc=BASE_UTC - 720,
            eeprom_write_timestamps_24h=(BASE_UTC - 60, BASE_UTC - 30),
        ),
        BASE_UTC,
        1000.0,
        options=opts,
        live_telemetry=_tel(
            ts_utc=BASE_UTC,
            hp_on=True,
            z1_target=28,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK,),
        ),
    )
    # 1. Full EEPROM cap blocks planned DHW without entering DHW.
    p_cap = ex.step(
        _intent(ts_utc=BASE_UTC + 60, dhw_run=True, dhw_force_pulse=True),
        _tel(
            ts_utc=BASE_UTC + 60,
            hp_on=True,
            z1_target=28,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK,),
            op_mode="Heat only",
            wp_threeway_valve="Room",
        ),
        BASE_UTC + 60,
        1060.0,
    )
    assert p_cap.primary_activity is not _PA.DHW
    assert p_cap.wp_operating_mode_cmd is None
    assert p_cap.wp_heatpump_cmd is False
    assert p_cap.wp_force_dhw_cmd is False
    assert p_cap.eeprom_blocked_demand is True

    # 2. DHW force pulse fires only once live hp_on=True & dhw_only, throttles 300 s.
    ex2 = hp_executor.HpExecutor(cc.UserPlannerOptions(min_run_s=600, min_off_s=1200))
    it_dhw = _intent(ts_utc=BASE_UTC, dhw_run=True, dhw_force_pulse=True)
    p1 = ex2.step(it_dhw, _tel(ts_utc=BASE_UTC, op_mode="Heat only"), BASE_UTC, 100.0)
    assert p1.primary_activity is _PA.DHW
    assert p1.wp_operating_mode_cmd == "dhw_only"
    assert p1.wp_heatpump_cmd is None
    assert p1.wp_force_dhw_cmd is False
    p2 = ex2.step(
        it_dhw,
        _tel(ts_utc=BASE_UTC + 60, op_mode="DHW only", hp_on=False),
        BASE_UTC + 60,
        160.0,
    )
    assert p2.wp_heatpump_cmd is True
    assert p2.wp_operating_mode_cmd is None
    assert p2.wp_force_dhw_cmd is False
    p3 = ex2.step(
        it_dhw,
        _tel(ts_utc=BASE_UTC + 120, op_mode="DHW only", hp_on=True),
        BASE_UTC + 120,
        220.0,
    )
    assert p3.wp_heatpump_cmd is None
    assert p3.wp_operating_mode_cmd is None
    assert p3.wp_force_dhw_cmd is True
    p4 = ex2.step(
        it_dhw,
        _tel(ts_utc=BASE_UTC + 180, op_mode="DHW only", hp_on=True),
        BASE_UTC + 180,
        280.0,
    )
    assert p4.wp_force_dhw_cmd is False
    p5 = ex2.step(
        it_dhw,
        _tel(ts_utc=BASE_UTC + 420, op_mode="DHW only", hp_on=True),
        BASE_UTC + 420,
        520.0,
    )
    assert p5.wp_heatpump_cmd is None
    assert p5.wp_operating_mode_cmd is None
    assert p5.wp_force_dhw_cmd is True

    # 3. CV -> planned DHW takeover (single dhw_only write) cancelled early
    # still enforces min_off_s and exits via wp_heatpump_cmd=False (no heat_only).
    ex3 = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(
            wp_currently_running=True, run_started_utc=BASE_UTC - 720
        ),
        BASE_UTC,
        1000.0,
        options=cc.UserPlannerOptions(min_run_s=600, min_off_s=1200),
        live_telemetry=_tel(
            ts_utc=BASE_UTC,
            hp_on=True,
            z1_target=28,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK,),
        ),
    )
    p_take = ex3.step(
        _intent(ts_utc=BASE_UTC + 60, dhw_run=True),
        _tel(
            ts_utc=BASE_UTC + 60,
            hp_on=True,
            z1_target=28,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK,),
            op_mode="Heat only",
            wp_threeway_valve="Room",
        ),
        BASE_UTC + 60,
        1060.0,
    )
    assert p_take.primary_activity is _PA.DHW
    assert p_take.wp_operating_mode_cmd == "dhw_only"
    assert p_take.wp_heatpump_cmd is None
    p_cancel = ex3.step(
        _intent(ts_utc=BASE_UTC + 120, cv_run=True, t_sup_c=28, open_zones=(_ZK.WK,)),
        _tel(
            ts_utc=BASE_UTC + 120,
            hp_on=True,
            f_comp=0.0,
            pump=False,
            op_mode="DHW only",
            wp_threeway_valve="Room",
            open_valves=(_ZK.WK,),
        ),
        BASE_UTC + 120,
        1120.0,
    )
    assert p_cancel.primary_activity is _PA.COOLDOWN
    assert p_cancel.wp_heatpump_cmd is False
    assert p_cancel.wp_operating_mode_cmd is None

    # 4. Dormant `DHW only` emits 1 `hp_on` write, retries on `hp_on=False`, and
    # gates `force_dhw` until live `hp_on=True`.
    ex_dorm = hp_executor.HpExecutor()
    p_d0 = ex_dorm.step(
        it_dhw,
        _tel(ts_utc=BASE_UTC, hp_on=False, op_mode="DHW only", buf_top_raw=20.0),
        BASE_UTC,
        0.0,
    )
    assert p_d0.primary_activity is _PA.DHW
    assert p_d0.wp_heatpump_cmd is True
    assert p_d0.wp_operating_mode_cmd is None
    assert p_d0.wp_force_dhw_cmd is False
    assert p_d0.eeprom_writes_24h == 1

    p_d1 = ex_dorm.step(
        it_dhw,
        _tel(ts_utc=BASE_UTC + 60, hp_on=False, op_mode="DHW only", buf_top_raw=20.0),
        BASE_UTC + 60,
        60.0,
    )
    assert p_d1.primary_activity is _PA.DHW
    assert p_d1.wp_heatpump_cmd is True
    assert p_d1.wp_operating_mode_cmd is None
    assert p_d1.wp_force_dhw_cmd is False
    assert p_d1.eeprom_writes_24h == 2

    p_d2 = ex_dorm.step(
        it_dhw,
        _tel(ts_utc=BASE_UTC + 120, hp_on=True, op_mode="DHW only", buf_top_raw=20.0),
        BASE_UTC + 120,
        120.0,
    )
    assert p_d2.primary_activity is _PA.DHW
    assert p_d2.wp_heatpump_cmd is None
    assert p_d2.wp_operating_mode_cmd is None
    assert p_d2.wp_force_dhw_cmd is True
    assert p_d2.eeprom_writes_24h == 2


def test_executor_dhw_force_pulse_fallback_and_start_timeout_backoff() -> None:
    """Auto-fallback `force_dhw` fires at 300 s; 900 s timeout adds 1800 s backoff."""
    dhw_intent = _intent(ts_utc=BASE_UTC, dhw_run=True, dhw_force_pulse=False)
    ex = hp_executor.HpExecutor()
    ex.step(dhw_intent, _tel(buf_top_raw=20.0), BASE_UTC, 0.0)

    waiting_tel = _tel(hp_on=True, op_mode="DHW only", buf_top_raw=20.0)
    assert (
        ex.step(
            dhw_intent,
            replace(waiting_tel, ts_utc=BASE_UTC + 299),
            BASE_UTC + 299,
            299.0,
        ).wp_force_dhw_cmd
        is False
    )
    assert (
        ex.step(
            dhw_intent,
            replace(waiting_tel, ts_utc=BASE_UTC + 300),
            BASE_UTC + 300,
            300.0,
        ).wp_force_dhw_cmd
        is True
    )

    p_timeout = ex.step(
        dhw_intent, replace(waiting_tel, ts_utc=BASE_UTC + 900), BASE_UTC + 900, 900.0
    )
    assert p_timeout.primary_activity is _PA.IDLE
    assert p_timeout.wp_heatpump_cmd is False
    assert ex.dhw_just_completed is False

    fresh_intent = _intent(ts_utc=BASE_UTC + 900, dhw_run=True, dhw_force_pulse=False)
    dormant_tel = _tel(op_mode="DHW only", buf_top_raw=20.0)
    assert (
        ex.step(
            fresh_intent,
            replace(dormant_tel, ts_utc=BASE_UTC + 2699),
            BASE_UTC + 2699,
            2699.0,
        ).primary_activity
        is _PA.IDLE
    )
    p_retry = ex.step(
        fresh_intent,
        replace(dormant_tel, ts_utc=BASE_UTC + 2700),
        BASE_UTC + 2700,
        2700.0,
    )
    assert p_retry.primary_activity is _PA.DHW
    assert p_retry.wp_heatpump_cmd is True
    assert p_retry.wp_operating_mode_cmd is None


def test_executor_cv_from_dormant_dhw_only_separates_heat_only_and_z1_heat() -> None:
    """Preopened CV start from dormant `DHW only` sends `heat_only` 1 tick before Z1."""
    dormant_tel = _tel(
        op_mode="DHW only",
        t_in_c=22.0,
        pump=True,
        open_valves=(_ZK.WK,),
        buf_top_raw=30.0,
    )
    ex = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(harvest_started_utc=BASE_UTC - 300),
        BASE_UTC,
        1000.0,
        live_telemetry=dormant_tel,
    )
    cv_intent = _intent(
        ts_utc=BASE_UTC + 60, cv_run=True, t_sup_c=28, open_zones=(_ZK.WK,)
    )

    p_normalize = ex.step(
        cv_intent, replace(dormant_tel, ts_utc=BASE_UTC + 60), BASE_UTC + 60, 1060.0
    )
    assert p_normalize.primary_activity is _PA.WAITING_VALVES
    assert p_normalize.wp_operating_mode_cmd == "heat_only"
    assert p_normalize.wp_heatpump_cmd is None

    p_heat = ex.step(
        cv_intent,
        replace(dormant_tel, ts_utc=BASE_UTC + 120, wp_operating_mode="Heat only"),
        BASE_UTC + 120,
        1120.0,
    )
    assert p_heat.primary_activity is _PA.CV_HEATING
    assert p_heat.wp_operating_mode_cmd is None
    assert p_heat.wp_heatpump_cmd is True


def test_executor_eeprom_blocked_demand_signal() -> None:
    """`eeprom_blocked_demand` is True on IDLE cap block, False on PVC/cooldown."""
    options = cc.UserPlannerOptions(
        eeprom_daily_cap=2, max_surface_temp_c=27.0, min_off_s=1200
    )
    capped_state = cc.ExecutionPersistenceState(
        eeprom_write_timestamps_24h=(BASE_UTC - 60, BASE_UTC - 30)
    )
    cv_intent = _intent(ts_utc=BASE_UTC, cv_run=True, open_zones=(_ZK.WK,))

    ex_cv = hp_executor.HpExecutor.from_persistence(
        capped_state, BASE_UTC, 1000.0, options=options
    )
    p_cv = ex_cv.step(cv_intent, _tel(buf_top_raw=20.0), BASE_UTC, 1000.0)
    assert p_cv.eeprom_cap_hit is True
    assert p_cv.eeprom_blocked_demand is True

    ex_dhw = hp_executor.HpExecutor.from_persistence(
        capped_state, BASE_UTC, 1000.0, options=options
    )
    p_dhw = ex_dhw.step(_intent(dhw_run=True), _tel(), BASE_UTC, 1000.0)
    assert p_dhw.eeprom_blocked_demand is True

    ex_pvc = hp_executor.HpExecutor.from_persistence(
        capped_state, BASE_UTC, 1000.0, options=options
    )
    p_pvc = ex_pvc.step(cv_intent, _tel(t_surface_wk=27.2), BASE_UTC, 1000.0)
    assert p_pvc.eeprom_blocked_demand is False

    ex_cooldown = hp_executor.HpExecutor.from_persistence(
        replace(capped_state, run_stopped_utc=BASE_UTC - 300),
        BASE_UTC,
        1000.0,
        options=options,
    )
    p_cooldown = ex_cooldown.step(cv_intent, _tel(), BASE_UTC, 1000.0)
    assert p_cooldown.primary_activity is _PA.COOLDOWN
    assert p_cooldown.eeprom_blocked_demand is False


def test_executor_weekly_summer_exercise() -> None:
    """Weekly ZOMER exercise: full, partial-open pump start, and zero-open abort."""
    ex = hp_executor.HpExecutor()
    it_ex = _intent(mode=_MODE.ZOMER, summer_ex=True, harvest_ok=False)

    p_open = ex.step(it_ex, _tel(), BASE_UTC, 0.0)
    assert p_open.primary_activity is _PA.IDLE
    assert p_open.secondary_activity is _SA.SUMMER_EXERCISE
    assert _RC.SUMMER_EXERCISE in p_open.reasons
    assert p_open.ec_pump_cmd is None
    assert set(p_open.valve_cmds) == set(zones.CANONICAL_ZONE_KEYS)

    p_pump = ex.step(
        it_ex,
        _tel(open_valves=zones.CANONICAL_ZONE_KEYS),
        BASE_UTC + 240,
        240.0,
    )
    assert p_pump.secondary_activity is _SA.SUMMER_EXERCISE
    assert p_pump.ec_pump_cmd is True

    p_done = ex.step(
        it_ex,
        _tel(pump=True, open_valves=zones.CANONICAL_ZONE_KEYS),
        BASE_UTC + 540,
        540.0,
    )
    assert p_done.secondary_activity is _SA.DRAINING
    assert p_done.ec_pump_cmd is False
    assert (
        ex.export_persistence(
            utc_now=BASE_UTC + 540, mono_now=540.0
        ).last_summer_exercise_utc
        == BASE_UTC + 540
    )

    # Drain completes -> does not re-trigger within 7 days!
    p_after = ex.step(
        it_ex,
        _tel(pump=False, open_valves=zones.CANONICAL_ZONE_KEYS),
        BASE_UTC + 545,
        545.0,
    )
    assert p_after.secondary_activity is _SA.IDLE
    assert all(v is False for v in p_after.valve_cmds.values())

    # Partial open (one valve stays False): starts pump at 240 s and completes.
    ex_partial = hp_executor.HpExecutor()
    online_open = tuple(
        zk for zk in zones.CANONICAL_ZONE_KEYS if zk is not _ZK.SLAAPKAMER
    )
    assert (
        ex_partial.step(it_ex, _tel(), BASE_UTC, 0.0).secondary_activity
        is _SA.SUMMER_EXERCISE
    )
    assert (
        ex_partial.step(
            it_ex, _tel(open_valves=online_open), BASE_UTC + 120, 120.0
        ).ec_pump_cmd
        is None
    )
    p_p_pump = ex_partial.step(
        it_ex, _tel(open_valves=online_open), BASE_UTC + 240, 240.0
    )
    assert p_p_pump.secondary_activity is _SA.SUMMER_EXERCISE
    assert p_p_pump.ec_pump_cmd is True
    p_p_done = ex_partial.step(
        it_ex, _tel(pump=True, open_valves=online_open), BASE_UTC + 540, 540.0
    )
    assert p_p_done.secondary_activity is _SA.DRAINING
    assert p_p_done.ec_pump_cmd is False
    p_p_idle = ex_partial.step(
        it_ex, _tel(pump=False, open_valves=online_open), BASE_UTC + 545, 545.0
    )
    assert p_p_idle.secondary_activity is _SA.IDLE
    assert set(p_p_idle.valve_cmds) == set(online_open)
    assert all(v is False for v in p_p_idle.valve_cmds.values())

    # Zero valves open at 240 s -> aborts cleanly without stamping completion.
    ex_none = hp_executor.HpExecutor()
    assert (
        ex_none.step(it_ex, _tel(), BASE_UTC, 0.0).secondary_activity
        is _SA.SUMMER_EXERCISE
    )
    p_abort = ex_none.step(it_ex, _tel(open_valves=()), BASE_UTC + 240, 240.0)
    assert p_abort.secondary_activity is _SA.IDLE
    assert p_abort.ec_pump_cmd is None
    assert _RC.SUMMER_EXERCISE not in p_abort.reasons
    assert ex_none.export_persistence().last_summer_exercise_utc is None


# ============================================================================
# 4. Decoupled Secondary Buffer Harvesting & Anti-Oscillation Guards
# ============================================================================


def test_executor_cold_start_buffer_harvest_from_idle() -> None:
    """Cold-start harvest from IDLE opens ONLY demanding upper room, 228 s -> pump."""
    ex = hp_executor.HpExecutor()
    it = _intent(
        cv_run=False,
        kind_override={_ZK.SLAAPKAMER: _VK.WAITING_FOR_PRIMARY},
        reason_override={_ZK.SLAAPKAMER: _RC.WAITING_FOR_LIVING_ROOM},
    )
    tel_base = _tel(
        buf_top_raw=22.0,  # 19.5 + 2.5 = 22.0 °C exact cold-start threshold
        t_floor_wk=23.0,
        proxies={"slaapkamer": 19.5},
        t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
    )

    # Tick 0: ONLY slaapkamer opens (wk stays closed!), PREOPENING, pump stays OFF.
    p0 = ex.step(it, tel_base, BASE_UTC, 0.0)
    assert p0.primary_activity is _PA.IDLE
    assert p0.secondary_activity is _SA.PREOPENING
    assert p0.harvest_zones == (_ZK.SLAAPKAMER,)
    assert dict(p0.valve_cmds) == {_ZK.SLAAPKAMER: True}
    assert _ZK.WK not in p0.valve_cmds
    assert p0.ec_pump_cmd is None
    assert _RC.BUFFER_HARVEST in p0.reasons

    # Tick +227 s: still PREOPENING, pump stays OFF.
    tel_open = replace(
        tel_base,
        valve_open_by_zone={
            zk: (zk is _ZK.SLAAPKAMER) for zk in zones.CANONICAL_ZONE_KEYS
        },
    )
    p227 = ex.step(it, tel_open, BASE_UTC + 227, 227.0)
    assert p227.primary_activity is _PA.IDLE
    assert p227.secondary_activity is _SA.PREOPENING
    assert p227.ec_pump_cmd is None

    # Tick +228 s: wax valve ready -> BUFFER_HARVEST with ec_pump_cmd=True!
    p228 = ex.step(it, tel_open, BASE_UTC + 228, 228.0)
    assert p228.primary_activity is _PA.IDLE
    assert p228.secondary_activity is _SA.BUFFER_HARVEST
    assert p228.harvest_zones == (_ZK.SLAAPKAMER,)
    assert p228.ec_pump_cmd is True


def test_executor_no_cold_harvest_when_all_rooms_warm() -> None:
    """Warm buffer + all rooms at/above target stays IDLE / IDLE with pump OFF."""
    ex = hp_executor.HpExecutor()
    p = ex.step(
        _intent(cv_run=False),
        _tel(
            buf_top_raw=32.0,
            t_floor_wk=23.0,
            t_floor_kt=21.0,
            proxies={"slaapkamer": 19.5, "badkamer": 20.0},
        ),
        BASE_UTC,
        0.0,
    )
    assert p.primary_activity is _PA.IDLE
    assert p.secondary_activity is _SA.IDLE
    assert p.harvest_zones == ()
    assert dict(p.valve_cmds) == {}
    assert p.ec_pump_cmd is None
    assert _RC.BUFFER_HARVEST not in p.reasons


def test_executor_cold_harvest_skips_locked_out_and_blocked_zones() -> None:
    """MANUAL_OFF, STALE_LOCKOUT, SUMMER, WP_COOLING & offline zones never harvest."""
    ex = hp_executor.HpExecutor()
    it_all_blocked = _intent(
        cv_run=False,
        kind_override={
            _ZK.BADKAMER: _VK.STALE_LOCKOUT,
        },
        reason_override={
            _ZK.SLAAPKAMER: _RC.MANUAL_OFF,
            _ZK.BADKAMER: _RC.SENSOR_STALE,
            _ZK.WERKKAMER_1E: _RC.SUMMER,
            _ZK.KAMER_1E_MIDDEN: _RC.WP_COOLING,
            _ZK.KAMER_1E_ZUID: _RC.SENSOR_STALE,
        },
    )
    # Every blocked zone plus offline manifold verdeler_2e is very cold (15.0 °C)
    # while buffer is hot (35.0 °C); WK is warm (20.0 >= 19.5).
    tel_hot = _tel(
        buf_top_raw=35.0,
        offline_manifolds=frozenset({"verdeler_2e"}),
        t_air_overrides={
            _ZK.WK: 20.0,
            _ZK.SLAAPKAMER: 15.0,
            _ZK.BADKAMER: 15.0,
            _ZK.WERKKAMER_1E: 15.0,
            _ZK.KAMER_1E_MIDDEN: 15.0,
            _ZK.KAMER_1E_ZUID: 15.0,
            _ZK.KANTOOR: 15.0,
            _ZK.BADKAMER_BOVEN: 15.0,
            _ZK.LOGEERKAMER: 15.0,
        },
    )
    p = ex.step(it_all_blocked, tel_hot, BASE_UTC, 0.0)
    assert p.primary_activity is _PA.IDLE
    assert p.secondary_activity is _SA.IDLE
    assert p.harvest_zones == ()
    assert dict(p.valve_cmds) == {}
    assert p.ec_pump_cmd is None


def test_executor_per_zone_floor_ref_and_warmer_floor_dropout() -> None:
    """Tests `resolve_zone_floor_ref_c` hierarchy, offsets & warmer-floor drop-out."""
    tel_ref = _tel(
        t_floor_wk=24.0,
        t_floor_kt=21.4,
        proxies={"slaapkamer": 19.5, "badkamer": 22.0, "wk": 18.0},
        t_air_overrides={_ZK.LOGEERKAMER: 18.5, _ZK.BADKAMER_BOVEN: None},
    )
    # Hierarchy: WK -> t_floor_wk_c, KANTOOR -> t_floor_kt_c, other 7 -> proxy,
    # fallback -> t_air + 1.0, missing air -> None.
    assert hp_guards.resolve_zone_floor_ref_c(_ZK.WK, tel_ref) == pytest.approx(24.0)
    assert hp_guards.resolve_zone_floor_ref_c(_ZK.KANTOOR, tel_ref) == pytest.approx(
        21.4
    )
    assert hp_guards.resolve_zone_floor_ref_c(_ZK.SLAAPKAMER, tel_ref) == pytest.approx(
        19.5
    )
    assert hp_guards.resolve_zone_floor_ref_c(_ZK.BADKAMER, tel_ref) == pytest.approx(
        22.0
    )
    assert hp_guards.resolve_zone_floor_ref_c(
        _ZK.LOGEERKAMER, tel_ref
    ) == pytest.approx(19.5)
    assert hp_guards.resolve_zone_floor_ref_c(_ZK.BADKAMER_BOVEN, tel_ref) is None

    # Post-CV harvest: WK (floor 24.0 -> stop <= 25.5) & SLAAPKAMER (proxy 19.5 ->
    # stop <= 21.0) both harvest at T_buf_cal = 26.5; at 25.0 WK drops out & closes
    # while SLAAPKAMER keeps harvesting down to 21.0!
    opts = cc.UserPlannerOptions(min_run_s=60, min_off_s=1200)
    ex = hp_executor.HpExecutor(opts)
    t_cv, u_cv = _boot_cv(ex, open_zones=(_ZK.WK, _ZK.SLAAPKAMER))
    neg_off = contracts.BufferSensorOffsets(buf_top_offset_c=-0.5, buf_bot_offset_c=0.0)

    # Stop CV with raw 27.0 -> cal 26.5 (> 25.5 and > 21.0): both harvest!
    p_both = ex.step(
        _intent(cv_run=False),
        _tel(
            hp_on=True,
            f_comp=20.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
            buf_top_raw=27.0,
            t_floor_wk=24.0,
            proxies={"slaapkamer": 19.5},
        ),
        u_cv + 60,
        t_cv + 60.0,
        buffer_offsets=neg_off,
    )
    assert p_both.primary_activity is _PA.COOLDOWN
    assert p_both.secondary_activity is _SA.BUFFER_HARVEST
    assert p_both.harvest_zones == (_ZK.WK, _ZK.SLAAPKAMER)
    assert dict(p_both.valve_cmds) == {}

    # Buffer cools to raw 25.5 -> cal 25.0 (<= 25.5 for WK, > 21.0 for SLAAPKAMER):
    # per-zone 60 s debounce holds WK at t+0 and t+30, and recovers cleanly on rebound!
    tel_dip = _tel(
        hp_on=False,
        pump=True,
        open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
        buf_top_raw=25.5,
        t_floor_wk=24.0,
        proxies={"slaapkamer": 19.5},
    )
    p_dip0 = ex.step(
        _intent(cv_run=False),
        tel_dip,
        u_cv + 120,
        t_cv + 120.0,
        buffer_offsets=neg_off,
    )
    assert p_dip0.secondary_activity is _SA.BUFFER_HARVEST
    assert p_dip0.harvest_zones == (_ZK.WK, _ZK.SLAAPKAMER)
    assert dict(p_dip0.valve_cmds) == {}

    p_dip30 = ex.step(
        _intent(cv_run=False),
        tel_dip,
        u_cv + 150,
        t_cv + 150.0,
        buffer_offsets=neg_off,
    )
    assert p_dip30.secondary_activity is _SA.BUFFER_HARVEST
    assert p_dip30.harvest_zones == (_ZK.WK, _ZK.SLAAPKAMER)

    # Rebound to raw 26.3 -> cal 25.8 (> 25.5) within 60 s resets WK debounce!
    p_rec = ex.step(
        _intent(cv_run=False),
        replace(tel_dip, t_buf_top_raw_c=26.3),
        u_cv + 170,
        t_cv + 170.0,
        buffer_offsets=neg_off,
    )
    assert p_rec.secondary_activity is _SA.BUFFER_HARVEST
    assert p_rec.harvest_zones == (_ZK.WK, _ZK.SLAAPKAMER)

    # Sustained dip at cal 25.0 for >= 60 s drops WK out and closes it while
    # SLAAPKAMER continues harvesting down to 21.0!
    assert ex.step(
        _intent(cv_run=False),
        tel_dip,
        u_cv + 200,
        t_cv + 200.0,
        buffer_offsets=neg_off,
    ).harvest_zones == (_ZK.WK, _ZK.SLAAPKAMER)
    assert ex.step(
        _intent(cv_run=False),
        tel_dip,
        u_cv + 259,
        t_cv + 259.0,
        buffer_offsets=neg_off,
    ).harvest_zones == (_ZK.WK, _ZK.SLAAPKAMER)
    p_drop = ex.step(
        _intent(cv_run=False),
        tel_dip,
        u_cv + 260,
        t_cv + 260.0,
        buffer_offsets=neg_off,
    )
    assert p_drop.secondary_activity is _SA.BUFFER_HARVEST
    assert p_drop.harvest_zones == (_ZK.SLAAPKAMER,)
    assert dict(p_drop.valve_cmds) == {_ZK.WK: False}
    assert p_drop.ec_pump_cmd is None

    # Buffer cools to raw 21.6 -> cal 21.1 (> 21.0): SLAAPKAMER still harvesting!
    p_still = ex.step(
        _intent(cv_run=False),
        _tel(
            hp_on=False,
            pump=True,
            open_valves=(_ZK.SLAAPKAMER,),
            buf_top_raw=21.6,
            t_floor_wk=24.0,
            proxies={"slaapkamer": 19.5},
        ),
        u_cv + 320,
        t_cv + 320.0,
        buffer_offsets=neg_off,
    )
    assert p_still.secondary_activity is _SA.BUFFER_HARVEST
    assert p_still.harvest_zones == (_ZK.SLAAPKAMER,)

    # Buffer hits raw 21.5 -> cal 21.0 (<= 21.0): holds 60 s debounce, then stops!
    tel_end = _tel(
        hp_on=False,
        pump=True,
        open_valves=(_ZK.SLAAPKAMER,),
        buf_top_raw=21.5,
        t_floor_wk=24.0,
        proxies={"slaapkamer": 19.5},
    )
    assert (
        ex.step(
            _intent(cv_run=False),
            tel_end,
            u_cv + 380,
            t_cv + 380.0,
            buffer_offsets=neg_off,
        ).secondary_activity
        is _SA.BUFFER_HARVEST
    )
    p_stop = ex.step(
        _intent(cv_run=False),
        tel_end,
        u_cv + 440,
        t_cv + 440.0,
        buffer_offsets=neg_off,
    )
    assert p_stop.secondary_activity is _SA.DRAINING
    assert p_stop.harvest_zones == ()
    assert p_stop.ec_pump_cmd is False

    # Closed demanding zone on cv_just_stopped still requires strict +2.5 °C start
    # margin while already-open WK harvests on the +1.5 °C stop margin.
    ex_closed = hp_executor.HpExecutor(opts)
    t_cl, u_cl = _boot_cv(ex_closed, open_zones=(_ZK.WK,))
    p_post = ex_closed.step(
        _intent(cv_run=False),
        _tel(
            hp_on=True,
            f_comp=20.0,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=24.8,  # +1.8 °C above both 23.0 floors (> +1.5, < +2.5)
            t_floor_wk=23.0,
            t_floor_kt=23.0,
            t_air_overrides={_ZK.KANTOOR: 17.5},
        ),
        u_cl + 60,
        t_cl + 60.0,
    )
    assert p_post.primary_activity is _PA.COOLDOWN
    assert p_post.secondary_activity is _SA.BUFFER_HARVEST
    assert p_post.harvest_zones == (_ZK.WK,)
    assert dict(p_post.valve_cmds) == {}
    assert _ZK.KANTOOR not in p_post.valve_cmds


def test_executor_primary_secondary_decoupling_during_cooldown_and_dhw() -> None:
    """Verifies cold-start/ongoing harvest & 5 s drain during COOLDOWN and DHW."""
    opts = cc.UserPlannerOptions(min_run_s=60, min_off_s=1200)

    # 1. Cold-start AND ongoing harvest during PrimaryActivity.COOLDOWN.
    ex_cd = hp_executor.HpExecutor(opts)
    t_cv, u_cv = _boot_cv(ex_cd, open_zones=(_ZK.WK,))
    # Stop CV with cold buffer -> COOLDOWN + DRAINING -> IDLE.
    p_s = ex_cd.step(
        _intent(cv_run=False),
        _tel(
            hp_on=True,
            f_comp=20.0,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=20.0,
        ),
        u_cv + 60,
        t_cv + 60.0,
    )
    assert p_s.primary_activity is _PA.COOLDOWN
    assert p_s.secondary_activity is _SA.DRAINING
    p_dr = ex_cd.step(
        _intent(cv_run=False),
        _tel(hp_on=False, pump=False, open_valves=(_ZK.WK,), buf_top_raw=20.0),
        u_cv + 65,
        t_cv + 65.0,
    )
    assert p_dr.primary_activity is _PA.COOLDOWN
    assert p_dr.secondary_activity is _SA.IDLE

    # While still inside min_off COOLDOWN, warm buffer + demanding slaapkamer starts!
    tel_cd_warm = _tel(
        hp_on=False,
        pump=False,
        buf_top_raw=24.0,
        proxies={"slaapkamer": 19.5},
        t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
    )
    p_cd_open = ex_cd.step(_intent(cv_run=False), tel_cd_warm, u_cv + 120, t_cv + 120.0)
    assert p_cd_open.primary_activity is _PA.COOLDOWN
    assert p_cd_open.secondary_activity is _SA.PREOPENING
    assert dict(p_cd_open.valve_cmds) == {_ZK.SLAAPKAMER: True}

    p_cd_hv = ex_cd.step(
        _intent(cv_run=False),
        replace(
            tel_cd_warm,
            valve_open_by_zone={
                zk: (zk is _ZK.SLAAPKAMER) for zk in zones.CANONICAL_ZONE_KEYS
            },
        ),
        u_cv + 348,
        t_cv + 348.0,
    )
    assert p_cd_hv.primary_activity is _PA.COOLDOWN
    assert p_cd_hv.secondary_activity is _SA.BUFFER_HARVEST
    assert p_cd_hv.ec_pump_cmd is True

    # 2. Cold-start AND ongoing harvest concurrently with DHW starting from IDLE,
    # plus independent 5 s DRAINING -> IDLE while DHW continues uninterrupted!
    ex_dhw = hp_executor.HpExecutor(opts)
    it_dhw = _intent(dhw_run=True, dhw_force_pulse=True)
    tel_dhw_warm = _tel(
        wp_threeway_valve="Room",
        op_mode="Heat only",
        buf_top_raw=25.0,
        proxies={"slaapkamer": 19.5},
        t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
    )
    p0 = ex_dhw.step(it_dhw, tel_dhw_warm, BASE_UTC, 0.0)
    assert p0.primary_activity is _PA.DHW
    assert p0.secondary_activity is _SA.PREOPENING
    assert p0.wp_operating_mode_cmd == "dhw_only"
    assert p0.wp_heatpump_cmd is None
    assert dict(p0.valve_cmds) == {_ZK.SLAAPKAMER: True}
    assert p0.harvest_zones == (_ZK.SLAAPKAMER,)

    # +228 s: DHW active on Tank while secondary transitions to BUFFER_HARVEST!
    tel_dhw_tank = _tel(
        wp_threeway_valve="Tank",
        op_mode="DHW only",
        hp_on=True,
        f_comp=35.0,
        pump=False,
        open_valves=(_ZK.SLAAPKAMER,),
        buf_top_raw=25.0,
        proxies={"slaapkamer": 19.5},
        t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
    )
    p228 = ex_dhw.step(it_dhw, tel_dhw_tank, BASE_UTC + 228, 228.0)
    assert p228.primary_activity is _PA.DHW
    assert p228.secondary_activity is _SA.BUFFER_HARVEST
    assert p228.ec_pump_cmd is True

    # Buffer cools below stop margin (20.5 <= 21.0): 60 s debounce -> DRAINING
    # while PrimaryActivity.DHW stays uninterrupted!
    tel_dhw_cold = replace(tel_dhw_tank, ec_pump_on=True, t_buf_top_raw_c=20.5)
    assert (
        ex_dhw.step(it_dhw, tel_dhw_cold, BASE_UTC + 300, 300.0).secondary_activity
        is _SA.BUFFER_HARVEST
    )
    p_drain = ex_dhw.step(it_dhw, tel_dhw_cold, BASE_UTC + 360, 360.0)
    assert p_drain.primary_activity is _PA.DHW
    assert p_drain.secondary_activity is _SA.DRAINING
    assert p_drain.harvest_zones == ()
    assert p_drain.ec_pump_cmd is False
    assert p_drain.wp_operating_mode_cmd is None
    assert p_drain.wp_heatpump_cmd is None

    # +5 s later: drain finishes -> secondary IDLE (closes slaapkamer) while DHW runs!
    p_idle = ex_dhw.step(
        it_dhw,
        replace(tel_dhw_cold, ec_pump_on=False),
        BASE_UTC + 365,
        365.0,
    )
    assert p_idle.primary_activity is _PA.DHW
    assert p_idle.secondary_activity is _SA.IDLE
    assert dict(p_idle.valve_cmds) == {_ZK.SLAAPKAMER: False}

    # 3. Uninterrupted buffer harvest across DHW ("Tank") -> "Room" completion:
    # primary transitions DHW -> COOLDOWN while secondary keeps BUFFER_HARVEST.
    ex_cross = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(harvest_started_utc=BASE_UTC - 60),
        BASE_UTC,
        1000.0,
        options=opts,
        live_telemetry=_tel(
            wp_threeway_valve="Tank",
            op_mode="DHW only",
            hp_on=True,
            f_comp=35.0,
            pump=True,
            open_valves=(_ZK.SLAAPKAMER,),
            buf_top_raw=25.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.SLAAPKAMER: 17.5},
        ),
    )
    p_tank = ex_cross.step(
        it_dhw,
        _tel(
            wp_threeway_valve="Tank",
            op_mode="DHW only",
            hp_on=True,
            f_comp=35.0,
            pump=True,
            open_valves=(_ZK.SLAAPKAMER,),
            buf_top_raw=25.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.SLAAPKAMER: 17.5},
        ),
        BASE_UTC + 60,
        1060.0,
    )
    assert p_tank.primary_activity is _PA.DHW
    assert p_tank.secondary_activity is _SA.BUFFER_HARVEST
    assert p_tank.harvest_zones == (_ZK.SLAAPKAMER,)

    p_room = ex_cross.step(
        it_dhw,
        _tel(
            wp_threeway_valve="Room",
            op_mode="DHW only",
            hp_on=True,
            f_comp=0.0,
            pump=True,
            open_valves=(_ZK.SLAAPKAMER,),
            buf_top_raw=25.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.SLAAPKAMER: 17.5},
        ),
        BASE_UTC + 120,
        1120.0,
    )
    assert p_room.primary_activity is _PA.COOLDOWN
    assert p_room.wp_heatpump_cmd is False
    assert p_room.wp_operating_mode_cmd is None
    assert p_room.secondary_activity is _SA.BUFFER_HARVEST
    assert p_room.harvest_zones == (_ZK.SLAAPKAMER,)
    assert p_room.ec_pump_cmd is None
    assert dict(p_room.valve_cmds) == {}


def test_executor_harvest_anti_oscillation_schmitt_cooldown_hysteresis_and_max() -> (
    None
):
    """Tests Schmitt ΔT, 60 s debounce, 25 min cooldown + persistence/CV clear,
    +0.2 °C room hysteresis, and 30 min max harvest cap.
    """
    it = _intent(cv_run=False)

    # 1. Schmitt ΔT (+2.5 start vs +1.5 stop) + 60 s debounce + brief dip recovery.
    ex = hp_executor.HpExecutor()
    tel_sl = _tel(
        buf_top_raw=22.4,  # 20.0 + 2.4 < 2.5 -> does NOT start!
        proxies={"slaapkamer": 20.0},
        t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
    )
    assert ex.step(it, tel_sl, BASE_UTC, 0.0).secondary_activity is _SA.IDLE

    # +2.5 °C (22.5) starts PREOPENING -> +228 s BUFFER_HARVEST.
    p_st = ex.step(it, replace(tel_sl, t_buf_top_raw_c=22.5), BASE_UTC + 10, 10.0)
    assert p_st.secondary_activity is _SA.PREOPENING
    tel_open = replace(
        tel_sl,
        t_buf_top_raw_c=22.5,
        valve_open_by_zone={
            zk: (zk is _ZK.SLAAPKAMER) for zk in zones.CANONICAL_ZONE_KEYS
        },
    )
    p_run = ex.step(it, tel_open, BASE_UTC + 238, 238.0)
    assert p_run.secondary_activity is _SA.BUFFER_HARVEST
    assert p_run.ec_pump_cmd is True

    # +1.6 °C (21.6 > 21.5) continues harvesting.
    tel_pump = replace(tel_open, ec_pump_on=True, t_buf_top_raw_c=21.6)
    assert (
        ex.step(it, tel_pump, BASE_UTC + 300, 300.0).secondary_activity
        is _SA.BUFFER_HARVEST
    )

    # Brief 1-tick dip to 21.4 (<= 21.5) holds during 60 s debounce; rebound resets!
    assert (
        ex.step(
            it, replace(tel_pump, t_buf_top_raw_c=21.4), BASE_UTC + 360, 360.0
        ).secondary_activity
        is _SA.BUFFER_HARVEST
    )
    assert (
        ex.step(
            it, replace(tel_pump, t_buf_top_raw_c=21.6), BASE_UTC + 390, 390.0
        ).secondary_activity
        is _SA.BUFFER_HARVEST
    )

    # Sustained dip to 21.4 for 60 s stops harvest and starts 25-min cooldown.
    assert (
        ex.step(
            it, replace(tel_pump, t_buf_top_raw_c=21.4), BASE_UTC + 400, 400.0
        ).secondary_activity
        is _SA.BUFFER_HARVEST
    )
    assert (
        ex.step(
            it, replace(tel_pump, t_buf_top_raw_c=21.4), BASE_UTC + 459, 459.0
        ).secondary_activity
        is _SA.BUFFER_HARVEST
    )
    p_stop = ex.step(it, replace(tel_pump, t_buf_top_raw_c=21.4), BASE_UTC + 460, 460.0)
    assert p_stop.secondary_activity is _SA.DRAINING
    assert p_stop.ec_pump_cmd is False
    # Finish 5 s drain -> IDLE.
    assert (
        ex.step(
            it,
            replace(tel_pump, ec_pump_on=False, t_buf_top_raw_c=21.4),
            BASE_UTC + 465,
            465.0,
        ).secondary_activity
        is _SA.IDLE
    )

    # 2. 25-min (1500 s) cooldown blocks +3.5 °C rebound at +1499 s; persists with
    # conservative -60 s skew; and after cooldown, +2.0 °C does NOT restart!
    tel_rebound = replace(tel_sl, t_buf_top_raw_c=23.5)  # +3.5 °C
    assert (
        ex.step(
            it, tel_rebound, BASE_UTC + 460 + 1499, 460.0 + 1499.0
        ).secondary_activity
        is _SA.IDLE
    )

    # Persistence round-trip of harvest_stopped_utc with conservative -60 s skew!
    exp = ex.export_persistence(utc_now=BASE_UTC + 1000, mono_now=1000.0)
    assert exp.harvest_stopped_utc == BASE_UTC + 460
    ex_re = hp_executor.HpExecutor.from_persistence(exp, BASE_UTC + 460 + 1500, 5000.0)
    # Conservative -60 s skew gives 1440 s < 1500 s: blocked at +1500 & +1559!
    assert (
        ex_re.step(it, tel_rebound, BASE_UTC + 460 + 1500, 5000.0).secondary_activity
        is _SA.IDLE
    )
    assert (
        ex_re.step(it, tel_rebound, BASE_UTC + 460 + 1559, 5059.0).secondary_activity
        is _SA.IDLE
    )
    # At +1560 s (1500 s conservative elapsed): +2.0 °C (22.0) does NOT restart,
    # while +2.5 °C (22.5) DOES restart!
    assert (
        ex_re.step(
            it, replace(tel_sl, t_buf_top_raw_c=22.0), BASE_UTC + 460 + 1560, 5060.0
        ).secondary_activity
        is _SA.IDLE
    )
    assert (
        ex_re.step(
            it, replace(tel_sl, t_buf_top_raw_c=22.5), BASE_UTC + 460 + 1560, 5060.0
        ).secondary_activity
        is _SA.PREOPENING
    )

    # 3. A new CV run clears the 25-min harvest cooldown immediately!
    ex_clr = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(harvest_stopped_utc=BASE_UTC - 60),
        BASE_UTC,
        1000.0,
        options=cc.UserPlannerOptions(min_run_s=60, min_off_s=60),
    )
    # Confirm cooldown is active before CV runs.
    assert ex_clr.step(it, tel_rebound, BASE_UTC, 1000.0).secondary_activity is _SA.IDLE
    # Run CV briefly and stop with cold buffer (so harvest doesn't run post-CV).
    t_cv, u_cv = _boot_cv(ex_clr, open_zones=(_ZK.WK,), t0_mono=1000.0, t0_utc=BASE_UTC)
    ex_clr.step(
        it,
        _tel(
            hp_on=True,
            f_comp=20.0,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=20.0,
        ),
        u_cv + 60,
        t_cv + 60.0,
    )
    ex_clr.step(
        it,
        _tel(hp_on=False, pump=False, open_valves=(_ZK.WK,), buf_top_raw=20.0),
        u_cv + 65,
        t_cv + 65.0,
    )
    # Now well within the original 1500 s window, cold harvest starts immediately!
    assert (
        ex_clr.step(it, tel_rebound, u_cv + 70, t_cv + 70.0).secondary_activity
        is _SA.PREOPENING
    )

    # 4. Room hysteresis (`BUFFER_HARVEST_ROOM_HYST_C = 0.20 °C`): starts at
    # 18.4 < 18.5, holds at 18.5 & 18.65, stops cleanly at >= 18.70 (18.5 + 0.20)!
    ex_hyst = hp_executor.HpExecutor()
    tel_h = _tel(
        buf_top_raw=25.0,
        proxies={"slaapkamer": 19.5},
        t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 18.4},
    )
    assert ex_hyst.step(it, tel_h, BASE_UTC, 0.0).secondary_activity is _SA.PREOPENING
    tel_h_open = replace(
        tel_h,
        valve_open_by_zone={
            zk: (zk is _ZK.SLAAPKAMER) for zk in zones.CANONICAL_ZONE_KEYS
        },
    )
    assert (
        ex_hyst.step(it, tel_h_open, BASE_UTC + 228, 228.0).secondary_activity
        is _SA.BUFFER_HARVEST
    )
    for air_c in (18.5, 18.65):
        p_hold = ex_hyst.step(
            it,
            replace(
                tel_h_open,
                ec_pump_on=True,
                t_air_by_zone={**tel_h_open.t_air_by_zone, _ZK.SLAAPKAMER: air_c},
            ),
            BASE_UTC + 300,
            300.0,
        )
        assert p_hold.secondary_activity is _SA.BUFFER_HARVEST

    p_hyst_stop = ex_hyst.step(
        it,
        replace(
            tel_h_open,
            ec_pump_on=True,
            t_air_by_zone={**tel_h_open.t_air_by_zone, _ZK.SLAAPKAMER: 18.70},
        ),
        BASE_UTC + 360,
        360.0,
    )
    assert p_hyst_stop.secondary_activity is _SA.DRAINING
    assert p_hyst_stop.ec_pump_cmd is False

    # 5. 30-min (1800 s) max harvest duration stops harvest and starts cooldown!
    ex_max = hp_executor.HpExecutor()
    tel_hot = _tel(
        buf_top_raw=30.0,
        proxies={"slaapkamer": 19.5},
        t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
    )
    assert ex_max.step(it, tel_hot, BASE_UTC, 0.0).secondary_activity is _SA.PREOPENING
    tel_hot_run = replace(
        tel_hot,
        ec_pump_on=True,
        valve_open_by_zone={
            zk: (zk is _ZK.SLAAPKAMER) for zk in zones.CANONICAL_ZONE_KEYS
        },
    )
    assert (
        ex_max.step(it, tel_hot_run, BASE_UTC + 1799, 1799.0).secondary_activity
        is _SA.BUFFER_HARVEST
    )
    p_cap = ex_max.step(it, tel_hot_run, BASE_UTC + 1800, 1800.0)
    assert p_cap.secondary_activity is _SA.DRAINING
    assert p_cap.ec_pump_cmd is False
    # After 5 s drain completes, 25-min cooldown keeps it IDLE despite 30 °C buffer!
    p_cool_after = ex_max.step(
        it, replace(tel_hot_run, ec_pump_on=False), BASE_UTC + 1805, 1805.0
    )
    assert p_cool_after.secondary_activity is _SA.IDLE
    assert (
        ex_max.export_persistence(
            utc_now=BASE_UTC + 1805, mono_now=1805.0
        ).harvest_stopped_utc
        == BASE_UTC + 1800
    )


def test_executor_pvc_overtemp_during_cv_drains_wk_then_harvests_upper_room() -> None:
    """PVC trip with only WK open: stop CV+pump -> 5 s drain -> close WK ->
    preopen demanding slaapkamer 228 s -> BUFFER_HARVEST.
    """
    opts = cc.UserPlannerOptions(min_run_s=60, min_off_s=1200)
    ex = hp_executor.HpExecutor(opts)
    t_cv, u_cv = _boot_cv(ex, open_zones=(_ZK.WK,))

    # CV is running with ONLY WK open; slaapkamer is demanding; buffer is warm.
    # WK floor surface trips PVC (27.2 °C): CV stops, pump stops, WK stays open
    # ONLY for 5 s DRAINING (pump OFF, never held open with pump ON!).
    p_trip = ex.step(
        _intent(cv_run=True, open_zones=(_ZK.WK,)),
        _tel(
            hp_on=True,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK,),
            t_surface_wk=27.2,
            buf_top_raw=29.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
        ),
        u_cv + 60,
        t_cv + 60.0,
    )
    assert p_trip.primary_activity is _PA.COOLDOWN
    assert p_trip.secondary_activity is _SA.DRAINING
    assert p_trip.harvest_zones == ()
    assert p_trip.wp_heatpump_cmd is False
    assert p_trip.ec_pump_cmd is False
    assert dict(p_trip.valve_cmds) == {}
    assert p_trip.follow_up_delay_s == pytest.approx(5.0)
    assert _RC.PVC_FLOOR_CAP in p_trip.reasons
    assert _RC.BUFFER_HARVEST not in p_trip.reasons
    pers_trip = ex.export_persistence()
    assert pers_trip.harvest_started_utc is None
    assert pers_trip.harvest_stopped_utc is None

    # +5 s: drain finishes -> WK closes, slaapkamer opens (PREOPENING 228 s), pump OFF.
    p_pre = ex.step(
        _intent(cv_run=False),
        _tel(
            hp_on=False,
            pump=False,
            open_valves=(_ZK.WK,),
            t_surface_wk=27.2,
            buf_top_raw=29.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
        ),
        u_cv + 65,
        t_cv + 65.0,
    )
    assert p_pre.primary_activity is _PA.COOLDOWN
    assert p_pre.secondary_activity is _SA.PREOPENING
    assert dict(p_pre.valve_cmds) == {_ZK.WK: False, _ZK.SLAAPKAMER: True}
    assert p_pre.ec_pump_cmd is None
    assert p_pre.harvest_zones == (_ZK.SLAAPKAMER,)

    # +228 s: slaapkamer wax valve ready -> BUFFER_HARVEST with pump ON!
    p_hv = ex.step(
        _intent(cv_run=False),
        _tel(
            hp_on=False,
            pump=False,
            open_valves=(_ZK.SLAAPKAMER,),
            t_surface_wk=27.2,
            buf_top_raw=29.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
        ),
        u_cv + 65 + 228,
        t_cv + 65.0 + 228.0,
    )
    assert p_hv.primary_activity is _PA.COOLDOWN
    assert p_hv.secondary_activity is _SA.BUFFER_HARVEST
    assert p_hv.ec_pump_cmd is True
    assert p_hv.harvest_zones == (_ZK.SLAAPKAMER,)

    # Cooled-buffer post-drain branch: cooling to 21.5 °C during 5 s drain exits
    # to IDLE without latching harvest/cooldown, so 22.5 °C cold-starts immediately.
    ex_cool = hp_executor.HpExecutor(opts)
    t_c, u_c = _boot_cv(ex_cool, open_zones=(_ZK.WK,))
    p_pvc = ex_cool.step(
        _intent(cv_run=True, open_zones=(_ZK.WK,)),
        _tel(
            hp_on=True,
            f_comp=25.0,
            pump=True,
            open_valves=(_ZK.WK,),
            t_surface_wk=27.2,
            buf_top_raw=29.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
        ),
        u_c + 60,
        t_c + 60.0,
    )
    assert p_pvc.secondary_activity is _SA.DRAINING
    assert p_pvc.harvest_zones == ()
    assert _RC.PVC_FLOOR_CAP in p_pvc.reasons
    assert _RC.BUFFER_HARVEST not in p_pvc.reasons
    assert ex_cool.export_persistence().harvest_started_utc is None
    assert ex_cool.export_persistence().harvest_stopped_utc is None

    p_drained = ex_cool.step(
        _intent(cv_run=False),
        _tel(
            hp_on=False,
            pump=False,
            open_valves=(_ZK.WK,),
            t_surface_wk=27.2,
            buf_top_raw=21.5,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
        ),
        u_c + 65,
        t_c + 65.0,
    )
    assert p_drained.secondary_activity is _SA.IDLE
    assert dict(p_drained.valve_cmds) == {_ZK.WK: False}
    assert p_drained.harvest_zones == ()
    assert _RC.BUFFER_HARVEST not in p_drained.reasons
    assert ex_cool.export_persistence().harvest_started_utc is None
    assert ex_cool.export_persistence().harvest_stopped_utc is None

    p_cold = ex_cool.step(
        _intent(cv_run=False),
        _tel(
            hp_on=False,
            pump=False,
            open_valves=(),
            t_surface_wk=27.2,
            buf_top_raw=22.5,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
        ),
        u_c + 125,
        t_c + 125.0,
    )
    assert p_cold.secondary_activity is _SA.PREOPENING
    assert dict(p_cold.valve_cmds) == {_ZK.SLAAPKAMER: True}
    assert p_cold.harvest_zones == (_ZK.SLAAPKAMER,)
    assert _RC.BUFFER_HARVEST in p_cold.reasons
    assert ex_cool.export_persistence().harvest_started_utc == u_c + 125


def test_executor_pvc_trip_during_active_buffer_harvest() -> None:
    """PVC trip during active BUFFER_HARVEST drains lone WK or keeps safe zone."""
    opts = cc.UserPlannerOptions(min_run_s=60, min_off_s=1200)

    # 1. WK alone open and harvesting while slaapkamer demands heat: PVC trip
    # (>= 27.1 °C) immediately drains without ever holding WK in overlap.
    ex_lone = hp_executor.HpExecutor(opts)
    t_l, u_l = _boot_cv(ex_lone, open_zones=(_ZK.WK,))
    p_hv_l = ex_lone.step(
        _intent(cv_run=False),
        _tel(
            hp_on=True,
            f_comp=20.0,
            pump=True,
            open_valves=(_ZK.WK,),
            buf_top_raw=30.0,
            t_floor_wk=23.0,
        ),
        u_l + 60,
        t_l + 60.0,
    )
    assert p_hv_l.secondary_activity is _SA.BUFFER_HARVEST
    assert p_hv_l.harvest_zones == (_ZK.WK,)

    p_trip_l = ex_lone.step(
        _intent(cv_run=False),
        _tel(
            hp_on=False,
            f_comp=0.0,
            pump=True,
            open_valves=(_ZK.WK,),
            t_surface_wk=27.1,
            buf_top_raw=30.0,
            t_floor_wk=23.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.5},
        ),
        u_l + 120,
        t_l + 120.0,
    )
    assert p_trip_l.secondary_activity is _SA.DRAINING
    assert p_trip_l.ec_pump_cmd is False
    assert dict(p_trip_l.valve_cmds) == {}
    assert p_trip_l.harvest_zones == ()
    assert _RC.PVC_FLOOR_CAP in p_trip_l.reasons

    # 2. WK + preopened slaapkamer (>= 228 s) both harvesting: PVC trip closes
    # WK immediately and keeps slaapkamer harvesting with pump ON.
    ex_dual = hp_executor.HpExecutor(opts)
    t_d, u_d = _boot_cv(ex_dual, open_zones=(_ZK.WK, _ZK.SLAAPKAMER))
    p_hv_d = ex_dual.step(
        _intent(cv_run=False),
        _tel(
            hp_on=True,
            f_comp=20.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
            buf_top_raw=30.0,
            t_floor_wk=23.0,
            proxies={"slaapkamer": 19.5},
        ),
        u_d + 60,
        t_d + 60.0,
    )
    assert p_hv_d.secondary_activity is _SA.BUFFER_HARVEST
    assert p_hv_d.harvest_zones == (_ZK.WK, _ZK.SLAAPKAMER)

    p_trip_d = ex_dual.step(
        _intent(cv_run=False),
        _tel(
            hp_on=False,
            f_comp=0.0,
            pump=True,
            open_valves=(_ZK.WK, _ZK.SLAAPKAMER),
            t_surface_wk=27.1,
            buf_top_raw=30.0,
            t_floor_wk=23.0,
            proxies={"slaapkamer": 19.5},
        ),
        u_d + 120,
        t_d + 120.0,
    )
    assert p_trip_d.secondary_activity is _SA.BUFFER_HARVEST
    assert p_trip_d.ec_pump_cmd is None
    assert p_trip_d.desired.ec_pump_on is True
    assert dict(p_trip_d.valve_cmds) == {_ZK.WK: False}
    assert p_trip_d.harvest_zones == (_ZK.SLAAPKAMER,)
    assert _RC.PVC_FLOOR_CAP in p_trip_d.reasons


def test_executor_harvest_restore_demand_gate_and_edge_guards() -> None:
    """Checks demand-gated restore, harvest_ok gate, +1.5 °C overheat & WK PVC."""
    # 1. Restored active cold harvest is demand-gated: >= t_set + 0.20 °C stops
    # to DRAINING; < t_set + 0.20 °C continues on the +1.5 °C stop margin.
    ex_warm = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(harvest_started_utc=BASE_UTC - 60),
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(
            pump=True,
            open_valves=(_ZK.SLAAPKAMER,),
            buf_top_raw=25.0,
            proxies={"slaapkamer": 19.5},
        ),
    )
    p_stop = ex_warm.step(
        _intent(cv_run=False),
        _tel(
            pump=True,
            open_valves=(_ZK.SLAAPKAMER,),
            buf_top_raw=25.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.SLAAPKAMER: 18.75},  # 18.5 + 0.25 >= +0.20
        ),
        BASE_UTC + 10,
        1010.0,
    )
    assert p_stop.secondary_activity is _SA.DRAINING
    assert p_stop.ec_pump_cmd is False
    assert p_stop.harvest_zones == ()

    ex_dem = hp_executor.HpExecutor.from_persistence(
        cc.ExecutionPersistenceState(harvest_started_utc=BASE_UTC - 60),
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(
            pump=True,
            open_valves=(_ZK.SLAAPKAMER,),
            buf_top_raw=21.2,
            proxies={"slaapkamer": 19.5},
        ),
    )
    p_cont = ex_dem.step(
        _intent(cv_run=False),
        _tel(
            pump=True,
            open_valves=(_ZK.SLAAPKAMER,),
            buf_top_raw=21.2,  # +1.7 °C (> +1.5 stop margin, < +2.5 start margin)
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.SLAAPKAMER: 18.60},  # < 18.5 + 0.20
        ),
        BASE_UTC + 10,
        1010.0,
    )
    assert p_cont.secondary_activity is _SA.BUFFER_HARVEST
    assert p_cont.harvest_zones == (_ZK.SLAAPKAMER,)

    # 2. buffer_harvesting_allowed=False blocks cold harvest AND aborts active.
    ex_gate = hp_executor.HpExecutor()
    tel_cold_dem = _tel(
        buf_top_raw=28.0,
        proxies={"slaapkamer": 19.5},
        t_air_overrides={_ZK.SLAAPKAMER: 17.5},
    )
    p_blk = ex_gate.step(
        _intent(cv_run=False, harvest_ok=False), tel_cold_dem, BASE_UTC, 0.0
    )
    assert p_blk.secondary_activity is _SA.IDLE
    assert p_blk.harvest_zones == ()
    assert dict(p_blk.valve_cmds) == {}

    p_ab = ex_dem.step(
        _intent(cv_run=False, harvest_ok=False),
        _tel(
            pump=True,
            open_valves=(_ZK.SLAAPKAMER,),
            buf_top_raw=25.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.SLAAPKAMER: 17.5},
        ),
        BASE_UTC + 20,
        1020.0,
    )
    assert p_ab.secondary_activity is _SA.DRAINING
    assert p_ab.ec_pump_cmd is False
    assert p_ab.harvest_zones == ()

    # 3. +1.5 °C air overheat cap (t_air >= max(comfort, display) + 1.5 °C)
    # excludes an open zone from post-CV harvest.
    opts = cc.UserPlannerOptions(min_run_s=60)
    for wk_air_c, expected_sec in ((21.4, _SA.BUFFER_HARVEST), (21.5, _SA.DRAINING)):
        ex_ov = hp_executor.HpExecutor(opts)
        t_ov, u_ov = _boot_cv(ex_ov, open_zones=(_ZK.WK,))
        p_ov = ex_ov.step(
            _intent(cv_run=False, t_set_override={_ZK.WK: 20.0}),
            _tel(
                hp_on=True,
                f_comp=20.0,
                pump=True,
                open_valves=(_ZK.WK,),
                buf_top_raw=30.0,
                t_floor_wk=23.0,
                t_air_overrides={_ZK.WK: wk_air_c},
            ),
            u_ov + 60,
            t_ov + 60.0,
        )
        assert p_ov.secondary_activity is expected_sec
        if expected_sec is _SA.DRAINING:
            assert p_ov.harvest_zones == ()

    # 4. Cold-start WK PVC exclusion: t_surface_wk > max_surface_temp_c excludes
    # WK even when demanding and buffer is hot, while SLAAPKAMER can harvest.
    ex_pvc_cold = hp_executor.HpExecutor()
    p_pvc_cold = ex_pvc_cold.step(
        _intent(cv_run=False),
        _tel(
            buf_top_raw=32.0,
            t_surface_wk=27.05,
            t_floor_wk=23.0,
            proxies={"slaapkamer": 19.5},
            t_air_overrides={_ZK.WK: 18.0, _ZK.SLAAPKAMER: 17.5},
        ),
        BASE_UTC,
        0.0,
    )
    assert p_pvc_cold.secondary_activity is _SA.PREOPENING
    assert p_pvc_cold.harvest_zones == (_ZK.SLAAPKAMER,)
    assert dict(p_pvc_cold.valve_cmds) == {_ZK.SLAAPKAMER: True}
    assert _ZK.WK not in p_pvc_cold.valve_cmds


def test_buffer_harvest_guard_uses_per_zone_flex_margin_not_fixed_overheat_const() -> (
    None
):
    """Buffer harvest guard enforces per-zone `flex_margin_c` caps."""
    base_opts = cc.UserPlannerOptions()
    opts = replace(
        base_opts,
        zone_profiles={
            **base_opts.zone_profiles,
            _ZK.WK: replace(base_opts.zone_profiles[_ZK.WK], flex_margin_c=0.0),
            _ZK.SLAAPKAMER: replace(
                base_opts.zone_profiles[_ZK.SLAAPKAMER], flex_margin_c=1.0
            ),
        },
    )

    # 1. BufferHarvestGuard.evaluate post-CV continuation (cv_just_stopped=True):
    # - WK (flex=0.0, comfort=19.5, display=20.0 -> cap=20.0):
    #   19.95 harvests, 20.0 stops.
    # - SLAAPKAMER (flex=1.0, comfort=18.0, display=18.5 -> cap=19.5):
    #   19.45 harvests, 19.5 stops.
    it_hi_disp = _intent(
        cv_run=False,
        t_set_override={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 18.5},
    )
    tel_below = _tel(
        buf_top_raw=30.0,
        t_floor_wk=23.0,
        proxies={"slaapkamer": 19.0},
        t_air_overrides={_ZK.WK: 19.95, _ZK.SLAAPKAMER: 19.45},
    )
    tel_at_cap = _tel(
        buf_top_raw=30.0,
        t_floor_wk=23.0,
        proxies={"slaapkamer": 19.0},
        t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 19.5},
    )
    offsets = contracts.BufferSensorOffsets(buf_top_offset_c=0.0, buf_bot_offset_c=0.0)
    guard_ok = hp_guards.BufferHarvestGuard()
    assert guard_ok.evaluate(
        tel_below,
        it_hi_disp,
        opts,
        offsets,
        (_ZK.WK, _ZK.SLAAPKAMER),
        monotonic_s=100.0,
        cv_just_stopped=True,
    ) == [_ZK.WK, _ZK.SLAAPKAMER]

    guard_cap = hp_guards.BufferHarvestGuard()
    assert (
        guard_cap.evaluate(
            tel_at_cap,
            it_hi_disp,
            opts,
            offsets,
            (_ZK.WK, _ZK.SLAAPKAMER),
            monotonic_s=100.0,
            cv_just_stopped=True,
        )
        == []
    )

    # Mixed tick: WK hits its 0.0 cap (20.0) and drops out; SLAAPKAMER continues.
    tel_mixed = _tel(
        buf_top_raw=30.0,
        t_floor_wk=23.0,
        proxies={"slaapkamer": 19.0},
        t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 19.45},
    )
    assert guard_ok.evaluate(
        tel_mixed,
        it_hi_disp,
        opts,
        offsets,
        (_ZK.WK, _ZK.SLAAPKAMER),
        monotonic_s=160.0,
        cv_just_stopped=False,
    ) == [_ZK.SLAAPKAMER]

    # 2. Comfort > display (WK display=17.5 -> cap = max(19.5, 17.5) = 19.5).
    it_lo_disp = _intent(cv_run=False, t_set_override={_ZK.WK: 17.5})
    assert hp_guards.BufferHarvestGuard.filter_safe_valves(
        (_ZK.WK,),
        _tel(t_air_overrides={_ZK.WK: 19.45}),
        it_lo_disp,
        opts,
    ) == [_ZK.WK]
    assert (
        hp_guards.BufferHarvestGuard.filter_safe_valves(
            (_ZK.WK,),
            _tel(t_air_overrides={_ZK.WK: 19.5}),
            it_lo_disp,
            opts,
        )
        == []
    )

    # 3. Guest-controlled zone (`badkamer_boven`) respects ZoneIntent.flex_margin_c.
    it_bb_no_guests = replace(
        it_hi_disp,
        zone_intents={
            **it_hi_disp.zone_intents,
            _ZK.BADKAMER_BOVEN: cc.ZoneIntent(
                zone_key=_ZK.BADKAMER_BOVEN,
                kind=_VK.OFF,
                valve_open=False,
                t_set_display_c=15.5,
                t_set_internal_c=15.5,
                reason=_RC.ON_TARGET,
                flex_margin_c=0.0,
            ),
        },
    )
    tel_bb_warm = _tel(
        buf_top_raw=30.0,
        proxies={"badkamer_boven": 17.0},
        t_air_overrides={_ZK.BADKAMER_BOVEN: 16.0},
    )
    assert (
        hp_guards.BufferHarvestGuard().evaluate(
            tel_bb_warm,
            it_bb_no_guests,
            base_opts,
            offsets,
            (_ZK.BADKAMER_BOVEN,),
            monotonic_s=200.0,
            cv_just_stopped=True,
        )
        == []
    )
    it_bb_guests = replace(
        it_hi_disp,
        zone_intents={
            **it_hi_disp.zone_intents,
            _ZK.BADKAMER_BOVEN: cc.ZoneIntent(
                zone_key=_ZK.BADKAMER_BOVEN,
                kind=_VK.OFF,
                valve_open=False,
                t_set_display_c=20.0,
                t_set_internal_c=20.0,
                reason=_RC.ON_TARGET,
                flex_margin_c=1.5,
            ),
        },
    )
    assert hp_guards.BufferHarvestGuard.filter_safe_valves(
        (_ZK.BADKAMER_BOVEN,),
        _tel(buf_top_raw=30.0, t_air_overrides={_ZK.BADKAMER_BOVEN: 20.8}),
        it_bb_guests,
        base_opts,
    ) == [_ZK.BADKAMER_BOVEN]


def test_executor_active_cv_min_run_not_aborted_when_flex_margin_is_zero() -> None:
    """Active CV & Start-Kick keep `min_run_s` safe even when `flex_margin_c == 0.0`."""
    base_opts = cc.UserPlannerOptions()
    opts_zero = replace(
        base_opts,
        zone_profiles={
            **base_opts.zone_profiles,
            _ZK.WK: replace(base_opts.zone_profiles[_ZK.WK], flex_margin_c=0.0),
        },
    )
    ex = hp_executor.HpExecutor(opts_zero)
    it_run = _intent(cv_run=True, t_sup_c=28, open_zones=(_ZK.WK,))

    # Preopen -> Start-Kick (high inlet temp triggers kick) -> CV_HEATING with WK
    # already at 19.6 °C (>= comfort 19.5 + flex_margin_c 0.0).
    p0 = ex.step(
        it_run, _tel(t_in_c=27.0, t_air_overrides={_ZK.WK: 19.6}), BASE_UTC, 0.0
    )
    assert p0.primary_activity is _PA.WAITING_VALVES
    p228 = ex.step(
        it_run,
        _tel(
            open_valves=(_ZK.WK,),
            f_comp=0.0,
            t_in_c=27.0,
            t_air_overrides={_ZK.WK: 19.6},
        ),
        BASE_UTC + 228,
        228.0,
    )
    assert p228.primary_activity is _PA.CV_START_KICK
    p260 = ex.step(
        it_run,
        _tel(
            open_valves=(_ZK.WK,),
            pump=True,
            hp_on=True,
            f_comp=24.0,
            t_in_c=27.0,
            t_air_overrides={_ZK.WK: 19.8},
        ),
        BASE_UTC + 260,
        260.0,
    )
    assert p260.primary_activity is _PA.CV_START_KICK
    p385 = ex.step(
        it_run,
        _tel(
            open_valves=(_ZK.WK,),
            pump=True,
            hp_on=True,
            f_comp=24.0,
            t_in_c=27.0,
            t_air_overrides={_ZK.WK: 20.2},
        ),
        BASE_UTC + 385,
        385.0,
    )
    assert p385.primary_activity is _PA.CV_HEATING

    # Inside min_run_s: even if cv_run_requested drops to False and t_air_wk (20.4 °C)
    # exceeds comfort (19.5 °C) + flex_margin_c (0.0 °C), CV_EMERGENCY_OVERHEAT_MARGIN_C
    # (1.5 °C -> 21.0 °C) keeps the compressor and wk valve active until min_run_ok!
    it_stop = _intent(cv_run=False, t_sup_c=None, open_zones=())
    p900 = ex.step(
        it_stop,
        _tel(
            open_valves=(_ZK.WK,),
            pump=True,
            hp_on=True,
            f_comp=24.0,
            t_air_overrides={_ZK.WK: 20.4},
        ),
        BASE_UTC + 900,
        900.0,
    )
    assert p900.primary_activity is _PA.CV_HEATING
    assert p900.secondary_activity is _SA.CV_FLOW
    assert p900.valve_cmds.get(_ZK.WK) is not False

    # Once t_air_wk reaches comfort + CV_EMERGENCY_OVERHEAT_MARGIN_C (21.0 °C),
    # the emergency safety cutoff still aborts CV even inside min_run_s.
    p960 = ex.step(
        it_stop,
        _tel(
            open_valves=(_ZK.WK,),
            pump=True,
            hp_on=True,
            f_comp=24.0,
            t_air_overrides={_ZK.WK: 21.0},
        ),
        BASE_UTC + 960,
        960.0,
    )
    assert p960.primary_activity is _PA.COOLDOWN


def test_executor_restored_harvest_preserved_across_startup_hold_intent() -> None:
    """Restored active BUFFER_HARVEST survives startup hold until real plan lands."""
    opts = cc.UserPlannerOptions()
    persisted_exec = cc.ExecutionPersistenceState(harvest_started_utc=BASE_UTC - 120)
    tel_live = _tel(
        pump=True,
        open_valves=(_ZK.WK,),
        buf_top_raw=27.0,
        t_floor_wk=23.0,
        proxies={"slaapkamer": 19.0, "badkamer": 19.0},
        t_air_overrides={_ZK.WK: 20.0, _ZK.SLAAPKAMER: 17.0, _ZK.BADKAMER: 17.0},
    )
    ex = hp_executor.HpExecutor.from_persistence(
        persisted_exec, BASE_UTC, 1000.0, options=opts, live_telemetry=tel_live
    )
    assert ex.primary_activity is _PA.IDLE
    assert ex.secondary_activity is _SA.BUFFER_HARVEST

    runtime = cc.RuntimePersistenceState(
        execution=persisted_exec,
        overrides=cc.OverrideState(
            zone_overrides=(
                cc.ManualOffOverride(
                    zone_key=_ZK.SLAAPKAMER,
                    set_at_utc=BASE_UTC - 300,
                    expires_at_utc=BASE_UTC + 3600,
                ),
            )
        ),
    )
    hold_intent = execution_pipeline.build_startup_hold_intent(
        BASE_UTC + 10,
        _mode_snap(),
        tel_live,
        primary_activity=ex.primary_activity,
        runtime=runtime,
        options=opts,
    )
    assert all(zi.t_set_internal_c is None for zi in hold_intent.zone_intents.values())
    assert hold_intent.zone_intents[_ZK.SLAAPKAMER].reason is _RC.MANUAL_OFF
    assert hold_intent.zone_intents[_ZK.SLAAPKAMER].valve_open is False

    # Startup hold continues active WK harvest without draining, stamping
    # cooldown, or opening closed zones (even cold ones).
    p_hold = ex.step(hold_intent, tel_live, BASE_UTC + 10, 1010.0)
    assert p_hold.primary_activity is _PA.IDLE
    assert p_hold.secondary_activity is _SA.BUFFER_HARVEST
    assert p_hold.harvest_zones == (_ZK.WK,)
    assert dict(p_hold.valve_cmds) == {}
    assert p_hold.ec_pump_cmd is None
    pers_hold = ex.export_persistence()
    assert pers_hold.harvest_started_utc is not None
    assert pers_hold.harvest_stopped_utc is None

    # Once a real 15-minute intent arrives with finite t_set_internal_c where WK
    # is above t_set + 0.20 °C (20.0 >= 19.5 + 0.20), normal demand-gated stop
    # drains and stamps harvest_stopped_utc cleanly.
    real_intent = _intent(
        ts_utc=BASE_UTC + 60,
        cv_run=False,
        reason_override={_ZK.SLAAPKAMER: _RC.MANUAL_OFF},
        t_set_override={_ZK.WK: 19.5, _ZK.BADKAMER: 16.0},
    )
    p_real = ex.step(real_intent, tel_live, BASE_UTC + 60, 1060.0)
    assert p_real.secondary_activity is _SA.DRAINING
    assert p_real.harvest_zones == ()
    assert p_real.ec_pump_cmd is False
    assert ex.export_persistence().harvest_stopped_utc == BASE_UTC + 60


def test_executor_buffer_harvest_min_start_temp_and_effective_air_ref() -> None:
    """Rejects < 22.0 °C ambient cold starts and uses max(floor_ref_c, air_c)."""
    ex_cold = hp_executor.HpExecutor()
    intent_cold = _intent(cv_run=False, t_set_override={_ZK.KANTOOR: 18.5})
    assert (
        ex_cold.step(
            intent_cold,
            _tel(
                t_floor_kt=17.5, t_air_overrides={_ZK.KANTOOR: 17.0}, buf_top_raw=21.9
            ),
            BASE_UTC,
            0.0,
        ).secondary_activity
        is _SA.IDLE
    )
    assert (
        ex_cold.step(
            intent_cold,
            _tel(
                t_floor_kt=17.5, t_air_overrides={_ZK.KANTOOR: 17.0}, buf_top_raw=22.0
            ),
            BASE_UTC + 60,
            60.0,
        ).secondary_activity
        is _SA.PREOPENING
    )

    # AC-warmed office (air=20.5 °C > floor=17.5 °C) requires >= 23.0 °C to start.
    ex_warm_air = hp_executor.HpExecutor()
    intent_warm = _intent(cv_run=False, t_set_override={_ZK.KANTOOR: 21.0})
    assert (
        ex_warm_air.step(
            intent_warm,
            _tel(
                t_floor_kt=17.5, t_air_overrides={_ZK.KANTOOR: 20.5}, buf_top_raw=22.9
            ),
            BASE_UTC,
            0.0,
        ).secondary_activity
        is _SA.IDLE
    )
    assert (
        ex_warm_air.step(
            intent_warm,
            _tel(
                t_floor_kt=17.5, t_air_overrides={_ZK.KANTOOR: 20.5}, buf_top_raw=23.0
            ),
            BASE_UTC + 60,
            60.0,
        ).secondary_activity
        is _SA.PREOPENING
    )

    # Post-CV continuation still allows < 22.0 °C down to effective_ref_c + 1.5 °C.
    ex_post = hp_executor.HpExecutor(cc.UserPlannerOptions(min_run_s=60))
    t_cv, u_cv = _boot_cv(ex_post, open_zones=(_ZK.KANTOOR,))
    plan_post = ex_post.step(
        _intent(cv_run=False),
        _tel(
            hp_on=True,
            f_comp=20.0,
            pump=True,
            open_valves=(_ZK.KANTOOR,),
            buf_top_raw=20.4,
            t_floor_kt=17.5,
            t_air_overrides={_ZK.KANTOOR: 17.5},
        ),
        u_cv + 60,
        t_cv + 60.0,
    )
    assert plan_post.secondary_activity is _SA.BUFFER_HARVEST
    assert plan_post.harvest_zones == (_ZK.KANTOOR,)


# ============================================================================
# 5. MhiAcGuard — Defrost Freeze, Restart Safety, Confirm & Reacquire
# ============================================================================


def test_mhi_ac_guard_defrost_restart_fan_case_and_reacquire() -> None:
    """Verifies MHI defrost freeze, restart safety, fan case norm, and reacquire."""
    guard = mhi_mod.MhiAcGuard()
    t0 = int(datetime(2026, 1, 15, 11, 0, tzinfo=_CET).astimezone(UTC).timestamp())
    t_exp = t0 + 120 + cc.HARDWARE_OVERRIDE_DURATION_S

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

    # Genuine external IR change (mode off after grace) -> latches 3 h override!
    r_ir = guard.step(
        it_heat, _tel(ac_mode="off", ac_temp=20.0, ac_fan="low"), t0 + 120, 120.0
    )
    assert r_ir.override_active is True
    assert r_ir.override_until_utc == t_exp
    assert r_ir.command is None
    assert r_ir.reason is _RC.OFFICE_OVERRIDE

    # At 3 h expiry with live AC still "heat" & intent "off" -> sends OFF cleanly,
    # NO self-relatch!
    it_off = _office_intent(mode=_OM.OFF, hvac_mode="off", send_command=True)
    r_exp = guard.step(
        it_off,
        _tel(ac_mode="heat", ac_temp=21.0, ac_fan="medium"),
        t_exp,
        float(120 + cc.HARDWARE_OVERRIDE_DURATION_S),
    )
    assert r_exp.override_active is False
    assert r_exp.command == cc.MhiAcCommand(hvac_mode="off")

    # Reacquire via explicit clear_override=True while live is "heat" & intent is "off".
    guard = mhi_mod.MhiAcGuard(override_until_utc=t_exp + 86400)
    r_clr = guard.step(
        it_off,
        _tel(ac_mode="heat", ac_temp=20.5, ac_fan="low"),
        t_exp + 60,
        float(180 + cc.HARDWARE_OVERRIDE_DURATION_S),
        clear_override=True,
    )
    assert r_clr.override_active is False
    assert r_clr.command == cc.MhiAcCommand(hvac_mode="off")
    guard.confirm_dispatch(
        r_clr.command,
        cc.DispatchOutcome.SUCCEEDED,
        float(180 + cc.HARDWARE_OVERRIDE_DURATION_S),
    )

    # 15 s echo grace prevents duplicate commands & false IR override.
    r_grace = guard.step(
        it_off,
        _tel(ac_mode="heat", ac_temp=20.5, ac_fan="low"),
        t_exp + 70,
        float(190 + cc.HARDWARE_OVERRIDE_DURATION_S),
    )
    assert r_grace.command is None
    assert r_grace.override_active is False


def test_mhi_ac_guard_post_apply_confirm_uncertain_and_restart_ir_detection() -> None:
    """Post-apply confirm handles FAILED_CLEAN, UNCERTAIN, and restart IR detection."""
    t0 = int(datetime(2026, 1, 15, 11, 0, tzinfo=_CET).astimezone(UTC).timestamp())
    t_exp = t0 + 120 + cc.HARDWARE_OVERRIDE_DURATION_S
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

    # 1. step() does NOT mutate last_sent_cmd before confirm_dispatch;
    # FAILED_CLEAN leaves it None and retries without false IR-override.
    g_rb = mhi_mod.MhiAcGuard()
    r1 = g_rb.step(it_heat, _tel(ac_mode="off"), t0, 0.0)
    assert r1.command == exp_cmd
    assert g_rb.last_sent_cmd is None

    g_rb.confirm_dispatch(r1.command, cc.DispatchOutcome.FAILED_CLEAN, 1.0)
    assert g_rb.last_sent_cmd is None

    r2 = g_rb.step(it_heat, _tel(ac_mode="off"), t0 + 60, 60.0)
    assert r2.override_active is False
    assert r2.command == exp_cmd

    # 2. Confirm a prior command first (heat 20.0 low), verify NOT_ATTEMPTED
    # leaves it intact, then deliver UNCERTAIN on a delta command (heat 21.0):
    # clears prior confirmed state, suppresses false IR-override and 5 s re-send
    # during the 15 s echo grace, then retries cleanly once echo grace elapses.
    g_unc = mhi_mod.MhiAcGuard()
    r_init = g_unc.step(it_heat, _tel(ac_mode="off"), t0, 0.0)
    assert r_init.command == exp_cmd
    g_unc.confirm_dispatch(r_init.command, cc.DispatchOutcome.SUCCEEDED, 1.0)
    assert g_unc.last_sent_cmd == exp_cmd

    g_unc.confirm_dispatch(r_init.command, cc.DispatchOutcome.NOT_ATTEMPTED, 2.0)
    assert g_unc.last_sent_cmd == exp_cmd

    it_heat_21 = _office_intent(
        mode=_OM.AC_MAINTAIN,
        hvac_mode="heat",
        target_temp_c=21.0,
        fan_mode="low",
        send_command=True,
    )
    exp_cmd_21 = cc.MhiAcCommand(
        hvac_mode="heat", target_temp_c=21.0, fan_mode="low", swing_mode="lowest"
    )
    r_unc1 = g_unc.step(
        it_heat_21, _tel(ac_mode="heat", ac_temp=20.0, ac_fan="low"), t0 + 60, 60.0
    )
    assert r_unc1.command == exp_cmd_21
    g_unc.confirm_dispatch(r_unc1.command, cc.DispatchOutcome.UNCERTAIN, 62.0)
    assert g_unc.last_sent_cmd is None

    r_unc_5s = g_unc.step(
        it_heat_21, _tel(ac_mode="heat", ac_temp=19.0, ac_fan="quiet"), t0 + 65, 67.0
    )
    assert r_unc_5s.command is None
    assert r_unc_5s.override_active is False

    r_unc_retry = g_unc.step(
        it_heat_21, _tel(ac_mode="heat", ac_temp=20.0, ac_fan="low"), t0 + 80, 82.0
    )
    assert r_unc_retry.override_active is False
    assert r_unc_retry.command == exp_cmd_21

    # Stale "off" echo during UNCERTAIN echo-grace must NOT clear
    # `_reacquire_pending` early and trigger a 5 s re-send of a `heat` command.
    g_unc.confirm_dispatch(r_unc_retry.command, cc.DispatchOutcome.UNCERTAIN, 83.0)
    r_unc_off_5s = g_unc.step(it_heat_21, _tel(ac_mode="off"), t0 + 88, 88.0)
    assert r_unc_off_5s.command is None
    assert r_unc_off_5s.override_active is False
    r_unc_off_retry = g_unc.step(it_heat_21, _tel(ac_mode="off"), t0 + 100, 100.0)
    assert r_unc_off_retry.override_active is False
    assert r_unc_off_retry.command == exp_cmd_21

    # 3. Cross-restart IR detection via MhiAcGuard(last_sent_cmd=...).
    g_re = mhi_mod.MhiAcGuard(last_sent_cmd=exp_cmd)
    assert g_re.last_sent_cmd == exp_cmd
    r_ir = g_re.step(it_heat, _tel(ac_mode="off"), t0 + 120, 120.0)
    assert r_ir.override_active is True
    assert r_ir.override_until_utc == t_exp
    assert r_ir.command is None
    assert r_ir.reason is _RC.OFFICE_OVERRIDE

    g_match = mhi_mod.MhiAcGuard(last_sent_cmd=exp_cmd)
    r_ok = g_match.step(
        it_heat,
        _tel(ac_mode="heat", ac_temp=20.0, ac_fan="LOW"),
        t0 + 120,
        120.0,
    )
    assert r_ok.override_active is False
    assert r_ok.command is None


def test_mhi_ac_guard_none_readings_clear_and_reacquire_send_command() -> None:
    """MhiAcGuard: None temp/fan, clear_override post-apply, and send_command."""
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

    # 2. clear_override() drops unconfirmed state; late FAILED_CLEAN cannot undo it.
    g_clr = mhi_mod.MhiAcGuard()
    r_send = g_clr.step(
        it_heat,
        _tel(ts_utc=t0, ac_mode="off", ac_temp=None, ac_fan=None),
        t0,
        0.0,
    )
    assert r_send.command is not None
    g_clr.clear_override()
    g_clr.confirm_dispatch(r_send.command, cc.DispatchOutcome.FAILED_CLEAN, 1.0)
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
    g_reacq = mhi_mod.MhiAcGuard(override_until_utc=t0 + 60)
    r_exp = g_reacq.step(
        it_off_nosend,
        replace(tel_heat, ts_utc=t0 + 60),
        t0 + 60,
        60.0,
    )
    assert r_exp.override_active is False
    assert r_exp.command is None

    g_reacq = mhi_mod.MhiAcGuard(override_until_utc=t0 + 3600)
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
# 6. kpi_tracker — EPEX/Starts/Comfort KPIs, Ops-Reset Guard & Midnight Rollover
# ============================================================================


def test_kpi_tracker_all_three_kpis_ops_reset_guard_and_midnight_rollover() -> None:
    """Verifies KPI 1/2/3, ops reset/spike guard, and 7-day midnight rollover."""
    t_day1 = int(datetime(2026, 1, 15, 10, 0, tzinfo=_CET).astimezone(UTC).timestamp())
    st = cc.KpiState()

    ops_seq = (100, 102, 5, 30)
    prices = (0.05, 0.25, 0.25, 0.25)
    powers = (1200.0, 0.0, 0.0, 0.0)
    wk_temps = (19.5, 19.2, 18.5, 20.4)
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
    assert snap1.starts_today == 2
    assert snap1.comfort_wk_pct == pytest.approx(75.0)
    assert snap1.comfort_active_pct == pytest.approx(75.0)
    assert snap1.comfort_measured_quarters == 4

    t_day2 = int(datetime(2026, 1, 16, 0, 15, tzinfo=_CET).astimezone(UTC).timestamp())
    st2 = kpi_tracker.update_kpi_state(
        st,
        now_utc=t_day2,
        dt_s=60.0,
        p_kaal_eur_kwh=0.18,
        wp_power_el_w=0.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=31,
    )
    assert len(st2.history_7d) == 1
    assert st2.history_7d[0].day_local == "2026-01-15"
    snap2 = kpi_tracker.build_kpi_snapshot(st2)
    assert snap2.day_local == "2026-01-16"
    assert snap2.starts_today == 1
    assert snap2.starts_7d_avg == pytest.approx(1.5)
    assert snap2.epex_weighted_ct_kwh == pytest.approx(5.0)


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
        wp_ops_counter=13,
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


def test_kpi_tracker_evaluate_active_comfort_band() -> None:
    """Verify comfort-band filtering, open-window/stale exclusions, & exact bounds."""

    def _live(
        zone: cc.ZoneKey,
        t_air_c: float | None,
        *,
        stale: bool = False,
    ) -> cc.ZoneLiveState:
        return cc.ZoneLiveState(
            zone_key=zone,
            t_air_c=t_air_c,
            sensor_stale=stale,
            manifold_offline=False,
            valve_open=False,
        )

    def _target(
        source: cc.SetpointSource,
        t_set_c: float = 20.0,
        reason: cc.ReasonCode = _RC.SCHEDULE_ACTIVE,
    ) -> cc.ActiveTarget:
        return cc.ActiveTarget(
            t_set_c=t_set_c,
            t_comfort_day_c=t_set_c,
            source=source,
            reason=reason,
        )

    # 1. All 5 active comfort sources are included; non-comfort sources and
    #    non-ActiveTarget demands (GlobalStop, ManualOff, SensorLockout) are excluded.
    demands_sources: dict[cc.ZoneKey, cc.ZoneDemand] = {
        _ZK.WK: _target(cc.SetpointSource.SCHEDULE_ACTIVE, 20.0),
        _ZK.SLAAPKAMER: _target(cc.SetpointSource.FIXED_COMFORT, 18.0),
        _ZK.LOGEERKAMER: _target(cc.SetpointSource.GUESTS, 19.0),
        _ZK.BADKAMER: _target(cc.SetpointSource.OVERRIDE, 21.0),
        _ZK.KANTOOR: _target(cc.SetpointSource.BOOST, 20.5),
        _ZK.WERKKAMER_1E: _target(
            cc.SetpointSource.SCHEDULE_INACTIVE, 16.0, reason=_RC.FROST_GUARD
        ),
        _ZK.KAMER_1E_MIDDEN: _target(cc.SetpointSource.AWAY, 15.5, reason=_RC.AWAY),
        _ZK.KAMER_1E_ZUID: cc.GlobalStop(reason=_RC.SUMMER),
        _ZK.BADKAMER_BOVEN: cc.ManualOff(),
    }
    live_all_ok = {
        _ZK.WK: _live(_ZK.WK, 20.0),
        _ZK.SLAAPKAMER: _live(_ZK.SLAAPKAMER, 18.0),
        _ZK.LOGEERKAMER: _live(_ZK.LOGEERKAMER, 19.0),
        _ZK.BADKAMER: _live(_ZK.BADKAMER, 21.0),
        _ZK.KANTOOR: _live(_ZK.KANTOOR, 20.5),
        _ZK.WERKKAMER_1E: _live(_ZK.WERKKAMER_1E, 16.0),
        _ZK.KAMER_1E_MIDDEN: _live(_ZK.KAMER_1E_MIDDEN, 15.5),
        _ZK.KAMER_1E_ZUID: _live(_ZK.KAMER_1E_ZUID, 20.0),
        _ZK.BADKAMER_BOVEN: _live(_ZK.BADKAMER_BOVEN, 20.0),
    }
    res_sources = kpi_tracker.evaluate_active_comfort_band(demands_sources, live_all_ok)
    assert res_sources == {
        _ZK.WK: True,
        _ZK.SLAAPKAMER: True,
        _ZK.LOGEERKAMER: True,
        _ZK.BADKAMER: True,
        _ZK.KANTOOR: True,
    }
    assert (
        kpi_tracker.evaluate_active_comfort_band(
            {_ZK.WK: cc.SensorLockout(reason=_RC.SENSOR_STALE)},
            {_ZK.WK: _live(_ZK.WK, 20.0)},
        )
        == {}
    )

    # 2. Excludes open_window_zones and stale / missing / None / NaN / inf sensors.
    demands_excl: dict[cc.ZoneKey, cc.ZoneDemand] = {
        _ZK.WK: _target(cc.SetpointSource.SCHEDULE_ACTIVE, 20.0),
        _ZK.KANTOOR: _target(cc.SetpointSource.SCHEDULE_ACTIVE, 20.0),
        _ZK.BADKAMER: _target(cc.SetpointSource.FIXED_COMFORT, 20.0),
        _ZK.SLAAPKAMER: _target(cc.SetpointSource.FIXED_COMFORT, 20.0),
        _ZK.WERKKAMER_1E: _target(cc.SetpointSource.OVERRIDE, 20.0),
        _ZK.KAMER_1E_MIDDEN: _target(cc.SetpointSource.BOOST, 20.0),
        _ZK.LOGEERKAMER: _target(cc.SetpointSource.GUESTS, 20.0),
    }
    live_excl = {
        _ZK.WK: _live(_ZK.WK, 20.0),  # excluded by open_window_zones
        _ZK.KANTOOR: _live(_ZK.KANTOOR, 20.0, stale=True),
        # BADKAMER missing from live_zones
        _ZK.SLAAPKAMER: _live(_ZK.SLAAPKAMER, None),
        _ZK.WERKKAMER_1E: _live(_ZK.WERKKAMER_1E, float("nan")),
        _ZK.KAMER_1E_MIDDEN: _live(_ZK.KAMER_1E_MIDDEN, float("inf")),
        _ZK.LOGEERKAMER: _live(_ZK.LOGEERKAMER, 20.0),  # only valid zone
    }
    assert kpi_tracker.evaluate_active_comfort_band(
        demands_excl,
        live_excl,
        open_window_zones=frozenset({_ZK.WK}),
    ) == {_ZK.LOGEERKAMER: True}

    # 3. Exact tolerance boundaries: -0.5 °C lower, +1.0 °C upper.
    demands_bounds: dict[cc.ZoneKey, cc.ZoneDemand] = {
        _ZK.WK: _target(cc.SetpointSource.SCHEDULE_ACTIVE, 20.0),
        _ZK.KANTOOR: _target(cc.SetpointSource.SCHEDULE_ACTIVE, 20.0),
        _ZK.BADKAMER: _target(cc.SetpointSource.FIXED_COMFORT, 20.0),
        _ZK.SLAAPKAMER: _target(cc.SetpointSource.FIXED_COMFORT, 20.0),
    }
    live_bounds = {
        _ZK.WK: _live(_ZK.WK, 19.5),  # exact lower bound (-0.5 °C) -> True
        _ZK.KANTOOR: _live(_ZK.KANTOOR, 19.5 - 1e-4),  # just below lower -> False
        _ZK.BADKAMER: _live(_ZK.BADKAMER, 21.0),  # exact upper bound (+1.0 °C) -> True
        _ZK.SLAAPKAMER: _live(_ZK.SLAAPKAMER, 21.0 + 1e-4),  # just above upper -> False
    }
    assert kpi_tracker.evaluate_active_comfort_band(demands_bounds, live_bounds) == {
        _ZK.WK: True,
        _ZK.KANTOOR: False,
        _ZK.BADKAMER: True,
        _ZK.SLAAPKAMER: False,
    }


# ============================================================================
# 7. End-to-End Pure-Python Domain Pipeline & Sonoff Phase-2 Mutex
# ============================================================================


def test_sonoff_guard_and_pipeline_phase2_mutex() -> None:
    """Sonoff guard enforces Phase-2 mutex (`defer_planned_dhw`) inside pipeline."""
    opts = cc.UserPlannerOptions()
    dhw_live_mutex = _tel(sonoff_on=True, dhw_top=56.0, dhw_ntc=55.0).dhw
    direct = sonoff_guard.step_sonoff_guard(
        cc.DhwRuntimeState(legionella_owned_by_bb=True),
        dhw_live_mutex,
        legionella_requested=True,
        wp_cooling_active=False,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=BASE_UTC,
        dt_s=60.0,
    )
    assert direct.defer_planned_dhw is True
    assert direct.desired_sonoff_on is True

    # Through step_domain_execution: Sonoff running defers planned DHW cleanly!
    ex = hp_executor.HpExecutor(opts)
    mhi = mhi_mod.MhiAcGuard()
    res = execution_pipeline.step_domain_execution(
        ex,
        mhi,
        cc.DhwRuntimeState(legionella_owned_by_bb=True),
        _intent(dhw_run=True, legionella=False),
        _tel(sonoff_on=True, dhw_top=56.0, dhw_ntc=55.0),
        opts,
        BASE_UTC,
        0.0,
    )
    assert res.sonoff_result.defer_planned_dhw is True
    assert res.step_plan.sonoff_cmd is False
    assert res.step_plan.primary_activity is _PA.IDLE
    assert res.step_plan.wp_operating_mode_cmd is None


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
    assert out.control_intent.mode.effective_mode is _MODE.SLIM
    assert len(out.horizon.slots) == 96
    assert not (
        out.control_intent.cv_run_requested and out.control_intent.dhw_run_requested
    )
    assert out.control_intent.cv_run_requested is True
    assert out.control_intent.zone_intents[_ZK.WK].valve_open is True

    ex = hp_executor.HpExecutor(opts)
    mhi = mhi_mod.MhiAcGuard()
    dhw_rt = runtime.dhw
    tel0 = _tel(ts_utc=now_utc, hp_on=False, pump=False)

    # Live execution: tick 0 opens wk valve -> tick +228 s starts pump & WP!
    ex0 = execution_pipeline.step_domain_execution(
        ex, mhi, dhw_rt, out.control_intent, tel0, opts, now_utc, 0.0
    )
    assert ex0.step_plan.primary_activity is _PA.WAITING_VALVES
    assert ex0.step_plan.secondary_activity is _SA.PREOPENING
    assert ex0.step_plan.valve_cmds[_ZK.WK] is True

    ex228 = execution_pipeline.step_domain_execution(
        ex,
        mhi,
        ex0.dhw_runtime,
        out.control_intent,
        _tel(ts_utc=now_utc + 228, hp_on=False, pump=False, open_valves=(_ZK.WK,)),
        opts,
        now_utc + 228,
        228.0,
    )
    assert ex228.step_plan.primary_activity in (_PA.CV_HEATING, _PA.CV_START_KICK)
    assert ex228.step_plan.secondary_activity is _SA.CV_FLOW
    assert ex228.step_plan.wp_heatpump_cmd is True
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
        ex,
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
        ex,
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


def test_planning_pipeline_solo_cv_in_progress_decoupling() -> None:
    """Solo upper runs never hijack `wk` via `remaining_min_run_slots` on replan."""
    now_utc = int(datetime(2026, 1, 13, 8, 0, tzinfo=UTC).timestamp())  # Tue 09:00 CET
    eng = engine.DigitalTwinEngine()
    eng.zone_runtime("wk").estimator.state = contracts.ThermalState(20.4, 22.4, 0.0)
    eng.zone_runtime("kantoor").estimator.state = contracts.ThermalState(
        20.6, 20.8, 0.0
    )
    twin = eng.capture_planning_snapshot()

    # Expensive morning EPEX (slots 0..11) vs cheap afternoon so wk optimizer never
    # wants to run slot 0 on its own unless forced by `remaining_min_run_slots`.
    epex = {now_utc + k * 900: (0.35 if k < 12 else 0.04) for k in range(96)}
    weather = tuple(
        cc.WeatherAnchor(now_utc + h * 3600, 0.0, 2.0, 75.0, "forecast", 0.7)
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
        dhw=cc.DhwRuntimeState(last_dhw_completed_utc=now_utc - 26 * 3600),
        forecast_cache=cache,
    )
    base_opts = cc.UserPlannerOptions()
    # Give werkkamer_1e constant daytime comfort (20.0 °C) so 17.8 °C is urgent.
    opts = replace(
        base_opts,
        zone_profiles={
            **base_opts.zone_profiles,
            _ZK.WERKKAMER_1E: replace(
                base_opts.zone_profiles[_ZK.WERKKAMER_1E],
                schedule_entity_id=None,
            ),
        },
    )
    dhw_live = cc.DhwLiveState(
        t_top_c=40.0,
        t_bot_c=35.0,
        t_ntc_c=38.0,
        top_fresh=True,
        ntc_fresh=True,
        threeway_valve="Room",
        heishamon_dhw_target_c=52.0,
        sonoff_heater_on=False,
        wp_internal_heater_on=False,
    )

    def _live_map(
        *, wk_open: bool, w1_temp: float, v1_open: bool = True
    ) -> dict[zones.ZoneKey, cc.ZoneLiveState]:
        temps: dict[zones.ZoneKey, float] = {
            _ZK.WK: 20.4,
            _ZK.SLAAPKAMER: 18.2,
            _ZK.BADKAMER: 20.2,
            _ZK.WERKKAMER_1E: w1_temp,
            _ZK.KAMER_1E_MIDDEN: 18.4,
            _ZK.KAMER_1E_ZUID: 18.4,
            _ZK.KANTOOR: 20.6,
            _ZK.BADKAMER_BOVEN: 17.0,
            _ZK.LOGEERKAMER: 17.0,
        }
        return {
            zk: cc.ZoneLiveState(
                zone_key=zk,
                t_air_c=temps[zk],
                sensor_stale=False,
                manifold_offline=False,
                valve_open=(
                    wk_open
                    if zk is _ZK.WK
                    else (v1_open and zk.manifold_node_id == "verdeler_1e")
                ),
            )
            for zk in zones.CANONICAL_ZONE_KEYS
        }

    # (a) Active Step-2 solo run: wk optimizer stays unplanned in slot 0 (wk valve
    #     remains closed), while dhw_planner still respects `remaining_min_run_slots=3`
    #     so DHW does not interrupt the running solo CV session at slot 0..2.
    out_active = pipe.run_planning_pipeline(
        pipe.PlanningPipelineInput(
            now_utc=now_utc,
            twin=twin,
            runtime=runtime,
            options=opts,
            live_zones=_live_map(wk_open=False, w1_temp=17.8),
            dhw_live=dhw_live,
            t_out_live_c=0.0,
            wp_cv_running_now=True,
            remaining_min_run_slots=3,
            was_solo_active={_ZK.WERKKAMER_1E: True},
        )
    )
    assert out_active.day_plan.current_slot is not None
    assert out_active.day_plan.current_slot.wp_active is False
    assert out_active.control_intent.cv_run_requested is True
    assert out_active.control_intent.zone_intents[_ZK.WK].valve_open is False
    assert out_active.control_intent.zone_intents[_ZK.WERKKAMER_1E].valve_open is True
    assert out_active.control_intent.dhw_run_requested is False
    if out_active.dhw_plan.block is not None:
        assert out_active.dhw_plan.block.start_slot >= 3

    # (b) min_run_s tail: upper demand just satisfied (`was_solo_active` all False)
    #     even with Step-3 `wk` valve open, while `previous_plan` had slot 0 unplanned.
    #     Must NOT hijack wk into a planned CV block!
    out_tail = pipe.run_planning_pipeline(
        pipe.PlanningPipelineInput(
            now_utc=now_utc,
            twin=twin,
            runtime=runtime,
            options=opts,
            live_zones=_live_map(wk_open=True, w1_temp=20.2),
            dhw_live=dhw_live,
            t_out_live_c=0.0,
            wp_cv_running_now=True,
            remaining_min_run_slots=2,
            was_solo_active={},
            previous_plan=out_active.day_plan,
        )
    )
    assert out_tail.day_plan.current_slot is not None
    assert out_tail.day_plan.current_slot.wp_active is False

    # (c) Post-HA-restart during Step-2 solo run (`previous_plan=None`,
    #     `was_solo_active={}`, `wk` valve closed): must NOT hijack wk!
    out_restart = pipe.run_planning_pipeline(
        pipe.PlanningPipelineInput(
            now_utc=now_utc,
            twin=twin,
            runtime=runtime,
            options=opts,
            live_zones=_live_map(wk_open=False, w1_temp=20.2),
            dhw_live=dhw_live,
            t_out_live_c=0.0,
            wp_cv_running_now=True,
            remaining_min_run_slots=2,
            was_solo_active={},
            previous_plan=None,
        )
    )
    assert out_restart.day_plan.current_slot is not None
    assert out_restart.day_plan.current_slot.wp_active is False

    # (d) Genuine planned `wk` CV run (`wk` valve open and previous slot planned):
    #     slot 0 MUST remain locked on `wk` for `remaining_min_run_slots`.
    prev_planned_slot = replace(
        out_active.day_plan.slots[0], wp_active=True, t_sup_c=28
    )
    prev_planned = replace(
        out_active.day_plan,
        slots=(prev_planned_slot, *out_active.day_plan.slots[1:]),
    )
    out_planned = pipe.run_planning_pipeline(
        pipe.PlanningPipelineInput(
            now_utc=now_utc,
            twin=twin,
            runtime=runtime,
            options=opts,
            live_zones=_live_map(wk_open=True, w1_temp=20.2),
            dhw_live=dhw_live,
            t_out_live_c=0.0,
            wp_cv_running_now=True,
            remaining_min_run_slots=2,
            was_solo_active={},
            previous_plan=prev_planned,
        )
    )
    assert out_planned.day_plan.current_slot is not None
    assert out_planned.day_plan.current_slot.wp_active is True
    assert out_planned.control_intent.zone_intents[_ZK.WK].valve_open is True


def test_domain_patch_1m_intent_and_prune_expired_runtime() -> None:
    """Direct domain regression for `patch_1m_intent` and `prune_expired_runtime`."""
    base_intent = _intent(
        ts_utc=BASE_UTC,
        cv_run=True,
        t_sup_c=29,
        open_zones=(_ZK.WK, _ZK.BADKAMER, _ZK.KANTOOR),
        office=_office_intent(
            mode=_OM.AC_MAINTAIN,
            hvac_mode="heat",
            target_temp_c=20.0,
            fan_mode="quiet",
            send_command=True,
        ),
    )
    patched = execution_pipeline.patch_1m_intent(
        base_intent,
        _mode_snap(),
        pending_dhw_target_c=56.4,
        stale_zones={_ZK.KANTOOR},
        unavailable_valve_zones={_ZK.BADKAMER},
        clear_ac_now=False,
        live_ac_mode="heat",
    )
    assert patched.dhw_target_temp_c == 56
    assert patched.zone_intents[_ZK.WK].valve_open is True
    assert patched.zone_intents[_ZK.KANTOOR].valve_open is False
    assert patched.zone_intents[_ZK.KANTOOR].kind is _VK.STALE_LOCKOUT
    assert patched.zone_intents[_ZK.KANTOOR].reason is _RC.SENSOR_STALE
    assert patched.zone_intents[_ZK.BADKAMER].valve_open is False
    assert patched.zone_intents[_ZK.BADKAMER].kind is _VK.STALE_LOCKOUT
    assert patched.zone_intents[_ZK.BADKAMER].reason is _RC.MANIFOLD_OFFLINE
    assert patched.office_ac_intent.hvac_mode == "off"
    assert patched.office_ac_intent.send_command is True
    assert patched.clear_ac_override is True

    expired_ov = cc.ManualOffOverride(
        zone_key=_ZK.SLAAPKAMER,
        set_at_utc=BASE_UTC - 600,
        expires_at_utc=BASE_UTC,
    )
    active_ov = cc.ManualTempOverride(
        zone_key=_ZK.WK,
        target_temp_c=21.0,
        set_at_utc=BASE_UTC - 300,
        expires_at_utc=BASE_UTC + 600,
    )
    rt = cc.RuntimePersistenceState(
        mode=cc.ModeState(guests_active=True, guests_until_utc=BASE_UTC),
        overrides=cc.OverrideState(
            zone_overrides=(expired_ov, active_ov),
            mhi_override_until_utc=BASE_UTC,
        ),
    )
    pruned = mode_controller.prune_expired_runtime(rt, BASE_UTC)
    assert pruned.mode.guests_active is False
    assert pruned.mode.guests_until_utc is None
    assert pruned.overrides.zone_overrides == (active_ov,)
    assert pruned.overrides.mhi_override_until_utc is None
    assert mode_controller.prune_expired_runtime(pruned, BASE_UTC) is pruned


def test_build_startup_hold_intent_maps_primary_activities() -> None:
    """`build_startup_hold_intent` maps primary activity & running state cleanly."""
    now_utc = 1_770_026_400
    mode = cc.EffectiveModeSnapshot(
        configured_mode=cc.SystemMode.SLIM,
        effective_mode=cc.SystemMode.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=cc.ReasonCode.EPEX_CHARGING,
    )
    options = cc.UserPlannerOptions()
    valves = {
        **dict.fromkeys(cc.CANONICAL_ZONE_KEYS, False),
        cc.ZoneKey.WK: True,
        cc.ZoneKey.BADKAMER: True,
        cc.ZoneKey.KANTOOR: True,
    }
    telemetry = make_telemetry(
        now_utc,
        wp_z1_target_temp_c=29,
        valve_open_by_zone=valves,
        offline_manifolds=frozenset({cc.ZoneKey.KANTOOR.manifold_node_id}),
    )
    idle_runtime = cc.RuntimePersistenceState()
    running_runtime = replace(
        idle_runtime,
        execution=replace(idle_runtime.execution, wp_currently_running=True),
    )

    # CV_HEATING and DEFROST_HOLD while WP was running hold CV & open online valves.
    for primary, runtime in (
        (cc.PrimaryActivity.CV_HEATING, idle_runtime),
        (cc.PrimaryActivity.DEFROST_HOLD, running_runtime),
    ):
        intent = execution_pipeline.build_startup_hold_intent(
            now_utc,
            mode,
            telemetry,
            primary_activity=primary,
            runtime=runtime,
            options=options,
        )
        assert intent.cv_run_requested is True
        assert intent.dhw_run_requested is False
        assert intent.t_sup_target_c == 29
        wk_zi = intent.zone_intents[cc.ZoneKey.WK]
        assert wk_zi.valve_open is True
        assert wk_zi.kind is cc.ValveIntentKind.PRIMARY_DEMAND
        assert wk_zi.reason is cc.ReasonCode.PRIMARY_DEMAND
        bad_zi = intent.zone_intents[cc.ZoneKey.BADKAMER]
        assert bad_zi.valve_open is True
        assert bad_zi.kind is cc.ValveIntentKind.PIGGYBACK
        assert bad_zi.reason is cc.ReasonCode.UPPER_PIGGYBACK
        assert intent.zone_intents[cc.ZoneKey.KANTOOR].valve_open is False
        assert intent.zone_intents[cc.ZoneKey.KANTOOR].kind is cc.ValveIntentKind.OFF
        assert intent.zone_intents[cc.ZoneKey.SLAAPKAMER].valve_open is False
        assert intent.zone_intents[cc.ZoneKey.SLAAPKAMER].kind is cc.ValveIntentKind.OFF

    # DEFROST_HOLD with wp_currently_running=False, DHW, and IDLE do not request CV.
    for primary, expected_dhw in (
        (cc.PrimaryActivity.DEFROST_HOLD, False),
        (cc.PrimaryActivity.DHW, True),
        (cc.PrimaryActivity.IDLE, False),
    ):
        intent = execution_pipeline.build_startup_hold_intent(
            now_utc,
            mode,
            telemetry,
            primary_activity=primary,
            runtime=idle_runtime,
            options=options,
        )
        assert intent.cv_run_requested is False
        assert intent.dhw_run_requested is expected_dhw
        assert intent.t_sup_target_c is None
        assert all(
            not zi.valve_open
            and zi.kind is cc.ValveIntentKind.OFF
            and zi.reason is cc.ReasonCode.ON_TARGET
            for zi in intent.zone_intents.values()
        )


def test_dhw_session_tracker_lifecycle_latches_timeout_and_defrost_shift() -> None:
    """`DhwSessionTracker` manages session state, pulse pacing, timeout, and latches."""
    tracker = hp_guards.DhwSessionTracker()
    dhw_intent_1 = _intent(ts_utc=BASE_UTC, dhw_run=True)
    dhw_intent_2 = _intent(ts_utc=BASE_UTC + 900, dhw_run=True)
    idle_intent = _intent(ts_utc=BASE_UTC + 900, dhw_run=False)

    # Idle tracker does not exit or emit pulses.
    assert tracker.active is False
    assert tracker.just_completed is False
    assert (
        tracker.should_force_pulse(
            threeway_valve="Room", force_pulse_requested=True, monotonic_s=0.0
        )
        is False
    )
    assert (
        tracker.check_exit(
            threeway_valve="Room",
            dhw_run_requested=True,
            intent_generated_utc=BASE_UTC,
            comp_running=False,
            monotonic_s=0.0,
        )
        is None
    )

    # Planned start before Tank: explicit pulse pacing and auto-fallback after 300 s.
    tracker.begin_tick(dhw_intent_1)
    tracker.observe_active(monotonic_s=100.0, live_tank=False, comp_running=False)
    assert tracker.active is True
    assert (
        tracker.should_force_pulse(
            threeway_valve="Room", force_pulse_requested=False, monotonic_s=100.0
        )
        is False
    )
    assert (
        tracker.should_force_pulse(
            threeway_valve="Room", force_pulse_requested=True, monotonic_s=100.0
        )
        is True
    )
    tracker.mark_pulse(100.0)
    assert (
        tracker.should_force_pulse(
            threeway_valve="Room", force_pulse_requested=True, monotonic_s=399.0
        )
        is False
    )
    assert (
        tracker.should_force_pulse(
            threeway_valve="Room", force_pulse_requested=False, monotonic_s=400.0
        )
        is True
    )

    # Defrost shift delays the 900 s pre-Tank start timeout by defrost duration.
    tracker.shift_for_defrost(240.0)
    assert (
        tracker.check_exit(
            threeway_valve="Room",
            dhw_run_requested=True,
            intent_generated_utc=BASE_UTC,
            comp_running=False,
            monotonic_s=1239.0,
        )
        is None
    )

    # Seeing Tank disables force pulses; Room then exits with completion latch.
    tracker.observe_active(monotonic_s=1240.0, live_tank=True, comp_running=True)
    assert (
        tracker.should_force_pulse(
            threeway_valve="Tank", force_pulse_requested=True, monotonic_s=1240.0
        )
        is False
    )
    exit_done = tracker.check_exit(
        threeway_valve="Room",
        dhw_run_requested=True,
        intent_generated_utc=BASE_UTC,
        comp_running=False,
        monotonic_s=1300.0,
    )
    assert exit_done == hp_guards.DhwExitOutcome(comp_ran=True)
    assert tracker.active is False
    assert tracker.just_completed is True
    assert tracker.is_start_blocked(dhw_intent_1, 1300.0) is True

    # Same stale intent stays blocked on next tick; newer intent clears the latch.
    tracker.begin_tick(dhw_intent_1)
    assert tracker.just_completed is False
    assert tracker.is_start_blocked(dhw_intent_1, 1360.0) is True
    tracker.begin_tick(dhw_intent_2)
    assert tracker.is_start_blocked(dhw_intent_2, 1360.0) is False

    # Pre-Tank timeout (900 s) sets 1800 s backoff blocking even newer intents.
    tracker.observe_active(monotonic_s=2000.0, live_tank=False, comp_running=False)
    exit_to = tracker.check_exit(
        threeway_valve="Room",
        dhw_run_requested=True,
        intent_generated_utc=dhw_intent_2.generated_utc,
        comp_running=False,
        monotonic_s=2900.0,
    )
    assert exit_to == hp_guards.DhwExitOutcome(comp_ran=False)
    assert tracker.just_completed is False
    dhw_intent_3 = _intent(ts_utc=BASE_UTC + 1800, dhw_run=True)
    tracker.begin_tick(dhw_intent_3)
    assert tracker.is_start_blocked(dhw_intent_3, 4699.0) is True
    assert tracker.is_start_blocked(dhw_intent_3, 4700.0) is False

    # Dropping dhw_run_requested clears backoff immediately; clear_session drops active.
    tracker.begin_tick(idle_intent)
    assert tracker.is_start_blocked(dhw_intent_3, 3000.0) is False
    restored = hp_guards.DhwSessionTracker.from_restored_session(
        started_mono=5000.0, seen_tank=False, comp_ran=False
    )
    assert restored.active is True
    exit_cancel = restored.check_exit(
        threeway_valve="Room",
        dhw_run_requested=False,
        intent_generated_utc=BASE_UTC,
        comp_running=False,
        monotonic_s=5060.0,
    )
    assert exit_cancel == hp_guards.DhwExitOutcome(comp_ran=False)
    assert restored.active is False
    assert restored.just_completed is False
    restored.observe_active(monotonic_s=5100.0, live_tank=True, comp_running=True)
    restored.clear_session()
    assert restored.active is False


def test_executor_from_persistence_live_tank_clears_stale_cv_run_started_utc() -> None:
    """Restoring into live DHW drops stale persisted `run_started_utc`."""
    persisted_cv = cc.ExecutionPersistenceState(
        wp_currently_running=True,
        run_started_utc=BASE_UTC - 600,
    )

    ex_tank = hp_executor.HpExecutor.from_persistence(
        persisted_cv,
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(
            wp_threeway_valve="Tank",
            f_comp=30.0,
            hp_on=True,
            op_mode="Heat+DHW",
        ),
    )
    assert ex_tank.primary_activity is _PA.DHW
    assert ex_tank.secondary_activity is _SA.IDLE
    exp_tank = ex_tank.export_persistence(utc_now=BASE_UTC, mono_now=1000.0)
    assert exp_tank.wp_currently_running is False
    assert exp_tank.run_started_utc is None

    ex_dhw_only = hp_executor.HpExecutor.from_persistence(
        persisted_cv,
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(
            wp_threeway_valve="Room",
            f_comp=0.0,
            hp_on=True,
            op_mode="DHW only",
        ),
    )
    assert ex_dhw_only.primary_activity is _PA.DHW
    exp_dhw_only = ex_dhw_only.export_persistence(utc_now=BASE_UTC, mono_now=1000.0)
    assert exp_dhw_only.wp_currently_running is False
    assert exp_dhw_only.run_started_utc is None


def test_executor_from_persistence_compensation_mode_stays_non_cv() -> None:
    """Online compensation-mode restore does not activate CV, unlike offline outage."""
    persisted_cv = cc.ExecutionPersistenceState(
        wp_currently_running=True,
        run_started_utc=BASE_UTC - 600,
    )

    ex_comp = hp_executor.HpExecutor.from_persistence(
        persisted_cv,
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(
            heishamon_online=True,
            wp_heating_mode="compensation",
            hp_on=True,
            f_comp=25.0,
            op_mode="Heat only",
        ),
    )
    assert ex_comp.primary_activity is _PA.SAFE_HOLD
    assert ex_comp.secondary_activity is _SA.HOLD
    exp_comp = ex_comp.export_persistence(utc_now=BASE_UTC, mono_now=1000.0)
    assert exp_comp.wp_currently_running is False
    assert exp_comp.run_started_utc is None

    ex_offline = hp_executor.HpExecutor.from_persistence(
        persisted_cv,
        BASE_UTC,
        1000.0,
        live_telemetry=_tel(
            heishamon_online=False,
            wp_heating_mode="direct",
            hp_on=None,
            op_mode=None,
        ),
    )
    assert ex_offline.primary_activity is _PA.SAFE_HOLD
    assert ex_offline.secondary_activity is _SA.HOLD
    exp_offline = ex_offline.export_persistence(utc_now=BASE_UTC, mono_now=1000.0)
    assert exp_offline.wp_currently_running is True
    assert exp_offline.run_started_utc is not None
