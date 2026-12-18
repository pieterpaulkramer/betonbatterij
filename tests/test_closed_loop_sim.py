"""Offline closed-loop simulation tests for BetonBatterij.

Drives the genuine, unmodified digital twin (`DigitalTwinEngine`), 15-minute
planning pipeline (`planning_pipeline.run_planning_pipeline`), 1-minute intent
patcher (`execution_helpers.patch_1m_intent`), and 1-minute execution pipeline
(`execution_pipeline.step_domain_execution`, `HpExecutor`, `MhiAcGuard`,
`sonoff_guard`) against `SimulatedHousePlant`.

Non-negotiable verification invariants:
- Zero monkeypatches on any production module, class, or function.
- Zero skipped `HpExecutor.step()` ticks: every simulated minute runs the
  real 1-minute execution pipeline (plus 5 s pump-stop drain follow-up),
  every 5 minutes updates `DigitalTwinEngine.process_5m_window()`, and every
  15 minutes runs the full `planning_pipeline.run_planning_pipeline()`.
- Covers:
  1. Cold winter `EPEX` vs. `kWh` optimization benchmark (`>= 12%` EPEX
     saving, `>= 92%` occupied comfort in `wk`, `<= 4.0` starts/day, `0`
     safety violations, finite bounded battery telemetry).
  2. Clear-sky Solar Veto suppression of morning CV heating.
  3. Shoulder-season negative EPEX opportunistic charging and external `65 °C`
     Sonoff PV-excess boost (`skip_already_hot` + 7-day legionella skip).
  4. Managed Sonoff legionella run: two-phase WP/Sonoff mutex and `62 °C`
     thermal session-latch preventing chattering.
  5. Sequential faults, outages & life events: 28-hour EPEX outage with
     automatic recovery, stale/frozen `kantoor` sensor stopping AC, offline
     `verdeler_1e` manifold lockout, cooking spike during minimum run, MHI IR
     override respected until 23:00 release, and `Logees` guest mode
     `52 -> 56 -> 52 °C` target save/restore.
  6. `-8 °C` Away frost guard bypassing Sink-Gate deferral and vacation return
     preheating both `wk` (hydronic) and `kantoor` (`AC_PREHEAT`).
  7. Explicit `clear_ac_override=True` releasing a live MHI IR override
     immediately without re-latching.
"""

from __future__ import annotations

import dataclasses
import datetime
import math

from custom_components.betonbatterij.domain import (
    contracts,
    time_utils,
)
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.control import (
    hp_executor,
    mhi_ac_guard,
    mode_controller,
)
from custom_components.betonbatterij.domain.planner import planning_pipeline
from custom_components.betonbatterij.domain.twin import engine
from tests.sim_harness import (
    SECONDS_PER_DAY,
    SimControl,
    SimScenario,
    SimulatedHousePlant,
    WeatherPricePoint,
    build_faults_and_life_scenario,
    build_scenario,
    build_severe_frost_away_scenario,
    build_shoulder_neg_epex_scenario,
    build_winter_scenario,
    clear_sky_pv_w,
    refresh_forecast_cache,
    run_closed_loop_simulation,
)


def _idle_dhw_live(
    t_top_c: float = 52.0, t_bot_c: float = 50.0, t_ntc_c: float = 52.0
) -> cc.DhwLiveState:
    return cc.DhwLiveState(
        t_top_c,
        t_bot_c,
        t_ntc_c,
        top_fresh=True,
        ntc_fresh=True,
        threeway_valve="Room",
        heishamon_dhw_target_c=52.0,
        sonoff_heater_on=False,
        wp_internal_heater_on=False,
        wp_dhw_on=False,
    )


def test_cold_winter_epex_goal_saves_cost_and_preserves_comfort() -> None:
    """Cold winter `EPEX` vs `kWh` optimization goal benchmark."""
    base = build_winter_scenario(duration_days=2)
    scenario = dataclasses.replace(base, duration_minutes=36 * 60)

    slim_epex = run_closed_loop_simulation(
        scenario,
        mode=cc.SystemMode.SLIM,
        optimization_goal=cc.OptimizationGoal.EPEX,
    )
    slim_kwh = run_closed_loop_simulation(
        scenario,
        mode=cc.SystemMode.SLIM,
        optimization_goal=cc.OptimizationGoal.KWH,
    )

    # Every single 1-minute execution tick and 15-minute planning tick ran.
    assert slim_epex.exec_ticks == scenario.duration_minutes
    assert slim_kwh.exec_ticks == scenario.duration_minutes
    assert slim_epex.plan_ticks == scenario.duration_minutes // 15
    assert slim_kwh.plan_ticks == scenario.duration_minutes // 15

    # 1. >= 12% EPEX electricity cost reduction vs kWh goal (both EUR & ct/kWh).
    assert slim_epex.total_el_kwh > 10.0
    assert slim_kwh.total_cost_eur > 0.0
    cost_saving_pct = (
        (slim_kwh.total_cost_eur - slim_epex.total_cost_eur) / slim_kwh.total_cost_eur
    ) * 100.0
    price_saving_pct = (
        (slim_kwh.weighted_epex_ct_kwh - slim_epex.weighted_epex_ct_kwh)
        / slim_kwh.weighted_epex_ct_kwh
    ) * 100.0
    assert cost_saving_pct >= 12.0, (
        f"EPEX cost saving vs kWh = {cost_saving_pct:.1f}% < 12% "
        f"(EPEX={slim_epex.total_cost_eur:.2f} EUR, "
        f"kWh={slim_kwh.total_cost_eur:.2f} EUR)"
    )
    assert price_saving_pct >= 12.0, (
        f"EPEX weighted price saving vs kWh = {price_saving_pct:.1f}% < 12% "
        f"(EPEX={slim_epex.weighted_epex_ct_kwh:.2f} ct, "
        f"kWh={slim_kwh.weighted_epex_ct_kwh:.2f} ct)"
    )
    assert slim_epex.weighted_epex_ct_kwh < slim_epex.unweighted_epex_ct_kwh

    # 2. >= 92% occupied comfort compliance in living room (`wk`).
    assert slim_epex.comfort_wk_pct >= 92.0, (
        f"EPEX wk comfort = {slim_epex.comfort_wk_pct:.1f}% < 92%"
    )
    assert slim_kwh.comfort_wk_pct >= 92.0, (
        f"kWh wk comfort = {slim_kwh.comfort_wk_pct:.1f}% < 92%"
    )

    # 3. <= 4.0 average compressor starts per day (no short-cycling).
    assert slim_epex.compressor_starts_per_day <= 4.0, (
        f"EPEX starts/day = {slim_epex.compressor_starts_per_day:.2f} > 4.0"
    )
    assert slim_kwh.compressor_starts_per_day <= 4.0, (
        f"kWh starts/day = {slim_kwh.compressor_starts_per_day:.2f} > 4.0"
    )

    # 4. Zero safety violations across all ticks (defrost, PVC, mutex, min-run).
    assert slim_epex.defrost_events_triggered >= 2
    assert slim_epex.defrost_veto_violations == 0
    assert slim_kwh.defrost_veto_violations == 0
    assert slim_epex.pvc_overheat_violations == 0
    assert slim_kwh.pvc_overheat_violations == 0
    assert slim_epex.max_t_surface_wk_c <= 27.10
    assert slim_epex.max_t_flow_cv_c <= 35.5
    assert slim_epex.max_z1_target_cmd_c <= 34
    assert slim_epex.sonoff_mutex_violations == 0
    assert slim_kwh.sonoff_mutex_violations == 0
    assert slim_epex.min_run_violations == 0
    assert slim_kwh.min_run_violations == 0
    assert slim_epex.pump_deadhead_violations == 0
    assert slim_kwh.pump_deadhead_violations == 0
    assert slim_epex.max_eeprom_writes_24h <= 30

    # 5. Battery SoC% and kWh telemetry stay finite and physically bounded.
    assert slim_epex.all_battery_finite is True
    assert (
        0.0 <= slim_epex.min_battery_soc_pct <= slim_epex.max_battery_soc_pct <= 100.0
    )
    assert 0.0 <= slim_epex.min_battery_kwh <= slim_epex.max_battery_kwh <= 30.0
    assert slim_epex.kpi_snapshot.epex_weighted_7d_ct_kwh is not None
    assert slim_epex.kpi_snapshot.comfort_wk_7d_pct is not None


def test_solar_veto_suppresses_morning_heating_before_sunny_day() -> None:
    """Clear-sky PV forecast reduces planned morning CV slots vs overcast sky."""

    def _sky_scenario(name: str, cloud_cover: float) -> SimScenario:
        return build_scenario(
            name=name,
            start_local_date=datetime.date(2025, 4, 7),
            duration_hours=24,
            point_fn=lambda ts, dt, _df: WeatherPricePoint(
                ts_utc=ts,
                t_out_c=8.5 - 3.5 * math.cos(2.0 * math.pi * (dt.hour - 4.0) / 24.0),
                rh_out_pct=72.0,
                v_wind_ms=2.5,
                cloud_cover_frac=cloud_cover,
                p_pv_w=clear_sky_pv_w(ts, cloud_cover, dt.hour),
                epex_eur_kwh=0.10,
            ),
        )

    sv_sunny = _sky_scenario("solar_veto_sunny", 0.05)
    sv_overcast = _sky_scenario("solar_veto_overcast", 0.98)
    sv_twin = engine.DigitalTwinEngine()
    sv_opts = cc.UserPlannerOptions()
    sv_lz = {
        zk: cc.ZoneLiveState(
            zone_key=zk,
            t_air_c=19.3,
            sensor_stale=False,
            manifold_offline=False,
            valve_open=False,
        )
        for zk in cc.CANONICAL_ZONE_KEYS
    }
    sv_ts = sv_sunny.t_start_utc + 6 * 3600  # 06:00 local before sunny day
    sv_dhw_rt = cc.DhwRuntimeState(
        last_dhw_completed_utc=sv_ts - 3600,
        last_legionella_60c_utc=sv_ts - SECONDS_PER_DAY,
        dhw_hot_streak_s=600,
    )

    def _plan_at_0600(scen: SimScenario) -> planning_pipeline.PlanningPipelineOutput:
        return planning_pipeline.run_planning_pipeline(
            planning_pipeline.PlanningPipelineInput(
                now_utc=sv_ts,
                twin=sv_twin.capture_planning_snapshot(),
                runtime=cc.RuntimePersistenceState(
                    active_control=True,
                    dhw=sv_dhw_rt,
                    forecast_cache=refresh_forecast_cache(
                        None, scen, sv_ts, epex_outage=False
                    ),
                ),
                options=sv_opts,
                live_zones=sv_lz,
                dhw_live=_idle_dhw_live(t_top_c=53.0),
                t_out_live_c=6.0,
                t_buf_top_cal_c=21.0,
            )
        )

    plan_sun = _plan_at_0600(sv_sunny)
    plan_cld = _plan_at_0600(sv_overcast)
    sunny_cv_12h = sum(1 for s in plan_sun.day_plan.slots[:48] if s.wp_active)
    cloudy_cv_12h = sum(1 for s in plan_cld.day_plan.slots[:48] if s.wp_active)
    assert sunny_cv_12h < cloudy_cv_12h, (
        f"Solar Veto should reduce morning CV slots: sunny={sunny_cv_12h}, "
        f"overcast={cloudy_cv_12h}"
    )


def test_shoulder_negative_epex_charging_and_external_sonoff_boost() -> None:
    """Negative EPEX charging and external 65 °C PV-excess Sonoff boost."""
    shoulder_24h = dataclasses.replace(
        build_shoulder_neg_epex_scenario(
            duration_days=1,
            clear_sky_day0=False,
            start_local_date=datetime.date(2025, 4, 6),  # Sunday CEST
        ),
        initial_t_air_wk_c=18.6,
        initial_t_floor_wk_c=20.2,
    )
    boost_start = shoulder_24h.t_start_utc + 12 * 3600  # Day 0 12:00 local
    boost_end = boost_start + 240 * 60
    boost_done = False

    def _shoulder_hook(
        now_utc: int,
        _mono_s: float,
        plant: SimulatedHousePlant,
        _executor: hp_executor.HpExecutor,
        _mhi_guard: mhi_ac_guard.MhiAcGuard,
        ctrl: SimControl,
    ) -> None:
        nonlocal boost_done
        if not boost_done and boost_start <= now_utc < boost_end:
            if plant.t_dhw_top_c >= 65.0:
                plant.sonoff_heater_on = False
                plant.external_sonoff_active = False
                boost_done = True
                ctrl.events["external_boost_completed_utc"] = now_utc
                ctrl.force_replan = True
            elif plant.wp_threeway_valve == "Room":
                if not plant.sonoff_heater_on:
                    ctrl.events["dhw_runs_at_boost_start"] = plant.dhw_runs_started
                    ctrl.force_replan = True
                plant.sonoff_heater_on = True
                plant.external_sonoff_active = True
        elif now_utc >= boost_end and plant.external_sonoff_active:
            plant.sonoff_heater_on = False
            plant.external_sonoff_active = False
            boost_done = True
            ctrl.force_replan = True

        if boost_done and now_utc == shoulder_24h.t_start_utc + 24 * 3600 - 60:
            ctrl.events["dhw_runs_end_of_run"] = plant.dhw_runs_started

    res = run_closed_loop_simulation(
        shoulder_24h, mode=cc.SystemMode.SLIM, minute_hook=_shoulder_hook
    )

    assert res.el_at_negative_epex_kwh > 0.5, (
        f"Expected opportunistic negative-EPEX charging, got "
        f"{res.el_at_negative_epex_kwh:.3f} kWh"
    )
    assert res.weighted_epex_ct_kwh < res.unweighted_epex_ct_kwh
    assert res.max_t_air_wk_overshoot_during_wp_c <= 1.8
    assert res.max_t_air_wk_c <= 22.0
    assert res.max_t_surface_wk_c <= 27.10

    assert "external_boost_completed_utc" in res.events
    assert res.events["sonoff_deferred_dhw_ticks"] > 0
    assert "skip_already_hot" in res.events["dhw_actions"]
    assert res.events["dhw_runs_end_of_run"] == res.events["dhw_runs_at_boost_start"]
    assert res.final_runtime.dhw.last_legionella_60c_utc is not None
    assert res.final_runtime.dhw.last_legionella_60c_utc >= boost_start
    assert "schedule_sonoff" not in res.events["legionella_actions"]
    assert res.sonoff_mutex_violations == 0
    assert res.defrost_veto_violations == 0
    assert res.pvc_overheat_violations == 0
    assert res.min_run_violations == 0


def test_sonoff_legionella_mutex_and_thermal_session_latch() -> None:
    """Managed Sonoff legionella honors WP/Sonoff mutex and 62 °C session latch."""
    leg_scen = build_scenario(
        name="sonoff_legionella_latch",
        start_local_date=datetime.date(2025, 4, 9),
        duration_hours=4,
        point_fn=lambda ts, dt, _df: WeatherPricePoint(
            ts_utc=ts,
            t_out_c=10.0,
            rh_out_pct=70.0,
            v_wind_ms=2.5,
            cloud_cover_frac=0.5,
            p_pv_w=0.0,
            epex_eur_kwh=-0.05 if dt.hour < 4 else 0.25,
        ),
        initial_last_legionella_offset_s=int(6.8 * SECONDS_PER_DAY),
        initial_last_dhw_offset_s=4 * 3600,
        initial_t_air_wk_c=19.8,
        initial_t_floor_wk_c=21.2,
        initial_t_dhw_top_c=54.5,
    )
    latch_retrigger_seen = False
    latched_utc: int | None = None

    def _sonoff_latch_hook(
        now_utc: int,
        _mono_s: float,
        plant: SimulatedHousePlant,
        _executor: hp_executor.HpExecutor,
        _mhi_guard: mhi_ac_guard.MhiAcGuard,
        ctrl: SimControl,
    ) -> None:
        nonlocal latch_retrigger_seen, latched_utc
        if ctrl.runtime.dhw.legionella_session_latched and latched_utc is None:
            latched_utc = now_utc
            # Cool tank slightly to 60.8 °C (still >= cutoff - 2 K = 60.0 °C):
            # session-latch must keep Sonoff OFF without chattering.
            plant.t_dhw_mean_c = 59.9
            plant.t_dhw_top_c = 60.8
            plant.t_dhw_bot_c = 58.5
            plant.t_dhw_ntc_c = 60.0
        elif (
            latched_utc is not None
            and now_utc <= latched_utc + 180
            and plant.sonoff_heater_on
        ):
            latch_retrigger_seen = True

    leg_res = run_closed_loop_simulation(
        leg_scen, mode=cc.SystemMode.SLIM, minute_hook=_sonoff_latch_hook
    )
    assert "schedule_sonoff" in leg_res.events["legionella_actions"]
    assert leg_res.events["sonoff_deferred_dhw_ticks"] > 0
    assert leg_res.events["sonoff_session_latched_seen"] is True
    assert latch_retrigger_seen is False
    assert leg_res.sonoff_mutex_violations == 0
    assert leg_res.total_sonoff_el_kwh > 0.5


def test_epex_outage_sensor_faults_ir_override_and_guest_mode() -> None:
    """28 h EPEX outage, faults, cooking spike, IR override, and guest DHW mode."""
    base = build_faults_and_life_scenario(duration_days=2)
    scenario = dataclasses.replace(base, duration_minutes=32 * 60)
    t0 = scenario.t_start_utc  # Mon 2025-01-20 00:00 CET

    # Exact 28-hour EPEX outage: Mon 00:30 -> Tue 04:30 CET, then SLIM recovery.
    outage_start = t0 + 30 * 60
    outage_end = outage_start + 28 * 3600

    # Stale kantoor sensor during workday AC heating (Mon 09:00..10:30).
    kt_stale_start = t0 + 9 * 3600
    kt_stale_end = t0 + 10 * 3600 + 30 * 60

    # Offline verdeler_1e manifold (Mon 14:00..15:30).
    v1_off_start = t0 + 14 * 3600
    v1_off_end = t0 + 15 * 3600 + 30 * 60

    # MHI IR manual override on Mon 20:30 -> respected until 23:00 local.
    ir_override_utc = t0 + 20 * 3600 + 30 * 60
    ir_expected_2300 = t0 + 23 * 3600

    # Guests (`Logees`): Tue 05:00 -> Tue 07:00 (52 -> 56 -> 52 °C).
    guests_start = t0 + SECONDS_PER_DAY + 5 * 3600
    guests_end = t0 + SECONDS_PER_DAY + 7 * 3600

    cooking_start_utc: int | None = None
    cooking_run_started_mono: float | None = None

    def _faults_hook(
        now_utc: int,
        mono_s: float,
        plant: SimulatedHousePlant,
        executor: hp_executor.HpExecutor,
        _mhi_guard: mhi_ac_guard.MhiAcGuard,
        ctrl: SimControl,
    ) -> None:
        nonlocal cooking_start_utc, cooking_run_started_mono

        # (a) 28-hour EPEX outage.
        if now_utc == outage_start:
            ctrl.epex_outage_active = True
            if ctrl.runtime.forecast_cache is not None:
                ctrl.runtime = dataclasses.replace(
                    ctrl.runtime,
                    forecast_cache=dataclasses.replace(
                        ctrl.runtime.forecast_cache, epex_prices_eur_kwh={}
                    ),
                )
            ctrl.force_replan = True
        elif now_utc == outage_end:
            ctrl.epex_outage_active = False
            ctrl.force_replan = True

        # (b) Stale/frozen kantoor sensor during workday AC heating.
        if kt_stale_start <= now_utc < kt_stale_end:
            if cc.ZoneKey.KANTOOR not in plant.stale_zones:
                plant.stale_zones[cc.ZoneKey.KANTOOR] = plant.state_kt.t_air_c
        elif cc.ZoneKey.KANTOOR in plant.stale_zones:
            plant.stale_zones.pop(cc.ZoneKey.KANTOOR, None)
            ctrl.events["kt_stale_recovered"] = True

        # (c) Offline verdeler_1e manifold fault.
        if v1_off_start <= now_utc < v1_off_end:
            plant.offline_manifolds.add("verdeler_1e")
        elif "verdeler_1e" in plant.offline_manifolds:
            plant.offline_manifolds.discard("verdeler_1e")
            ctrl.events["verdeler_1e_recovered"] = True

        # (d) Cooking spike (+1000 W for 35 min) during active < 60 min CV run.
        if (
            cooking_start_utc is None
            and now_utc >= t0 + 2 * 3600
            and executor.primary_activity is cc.PrimaryActivity.CV_HEATING
            and ctrl.runtime.execution.run_started_utc is not None
        ):
            elapsed_run_s = now_utc - ctrl.runtime.execution.run_started_utc
            if 600 <= elapsed_run_s <= 1800:
                cooking_start_utc = now_utc
                cooking_run_started_mono = mono_s - float(elapsed_run_s)
                ctrl.events["cooking_peak_injected"] = True

        if cooking_start_utc is not None:
            if now_utc < cooking_start_utc + 35 * 60:
                plant.extra_q_int_wk_w = 1000.0
                if (
                    cooking_run_started_mono is not None
                    and (mono_s - cooking_run_started_mono) < 3540.0
                    and executor.primary_activity
                    not in (
                        cc.PrimaryActivity.CV_HEATING,
                        cc.PrimaryActivity.DEFROST_HOLD,
                    )
                    and plant.true_surface_wk_c() < 26.9
                ):
                    ctrl.events["cooking_aborted_min_run"] = True
            else:
                plant.extra_q_int_wk_w = 0.0

        # (e) Physical MHI IR remote override at Mon 20:30 -> held until 23:00.
        if now_utc == ir_override_utc:
            plant.ac_hvac_mode = "heat"
            plant.ac_target_temp_c = 22.5
            plant.ac_fan_mode = "low"
            ctrl.events["ir_injected"] = True
        if ir_override_utc + 60 <= now_utc < ir_expected_2300 and (
            plant.ac_target_temp_c != 22.5 or plant.ac_hvac_mode != "heat"
        ):
            ctrl.events["ir_overwritten_early"] = True
        if now_utc == ir_expected_2300 + 120:
            ctrl.events["ac_mode_after_2300"] = plant.ac_hvac_mode

        # (f) Logees guest mode: 52 -> 56 -> 52 °C target save and restore.
        if now_utc == guests_start:
            ctrl.runtime = dataclasses.replace(
                ctrl.runtime,
                mode=dataclasses.replace(
                    ctrl.runtime.mode,
                    guests_active=True,
                    guests_until_utc=guests_end,
                ),
            )
            ctrl.force_replan = True

    res = run_closed_loop_simulation(
        scenario, mode=cc.SystemMode.SLIM, minute_hook=_faults_hook
    )

    assert res.defrost_veto_violations == 0
    assert res.pvc_overheat_violations == 0
    assert res.sonoff_mutex_violations == 0
    assert res.min_run_violations == 0
    assert res.pump_deadhead_violations == 0
    assert res.max_t_surface_wk_c <= 27.10
    assert res.min_t_air_wk_c >= 16.5

    assert res.events["fallback_horizon_ticks"] >= 100
    assert res.events["flat_price_ticks"] >= 100
    assert res.events["recovered_slim_after_outage"] is True

    assert (
        cc.ZoneKey.KANTOOR,
        cc.ReasonCode.SENSOR_STALE,
    ) in res.events["stale_lockouts"]
    assert res.events["kt_ac_stopped_on_stale"] is True
    assert res.events.get("kt_stale_recovered") is True

    assert res.events["verdeler_1e_lockout_seen"] is True
    assert res.events.get("verdeler_1e_recovered") is True

    assert res.events.get("cooking_peak_injected") is True
    assert res.events.get("cooking_aborted_min_run") is not True

    assert res.events.get("ir_injected") is True
    assert res.events["mhi_override_seen"] is True
    assert res.events["mhi_cmds_during_override"] == 0
    assert res.events.get("ir_overwritten_early") is not True
    assert res.events["mhi_override_released"] is True
    assert res.events.get("ac_mode_after_2300") == "off"

    assert res.events["guest_target_56_seen"] is True
    assert res.events["guest_target_restored_52_seen"] is True
    assert res.events["final_plant_wp_dhw_target_c"] == 52
    assert res.final_runtime.dhw.saved_dhw_target_c is None


def test_away_frost_guard_sink_bypass_and_vacation_return_preheat() -> None:
    """`-8 °C` Away frost guard bypasses Sink-Gate and vacation return preheats."""
    scenario = build_severe_frost_away_scenario(duration_hours=16)
    t0 = scenario.t_start_utc  # Sun 2025-01-26 22:00 CET
    # Return Mon 2025-01-27 12:00 CET (workday, inside kantoor schedule).
    vac_return_utc = t0 + 14 * 3600

    min_wk_away = 99.0
    min_kt_away = 99.0
    peak_wk_preheat = -99.0
    wk_at_return: float | None = None
    kt_at_return: float | None = None
    dhw_at_return: float | None = None

    def _frost_hook(
        now_utc: int,
        _mono_s: float,
        plant: SimulatedHousePlant,
        _executor: hp_executor.HpExecutor,
        _mhi_guard: mhi_ac_guard.MhiAcGuard,
        ctrl: SimControl,
    ) -> None:
        nonlocal min_wk_away, min_kt_away, peak_wk_preheat
        nonlocal wk_at_return, kt_at_return, dhw_at_return
        if now_utc < vac_return_utc:
            min_wk_away = min(min_wk_away, plant.state_wk.t_air_c)
            min_kt_away = min(min_kt_away, plant.state_kt.t_air_c)
            if now_utc >= vac_return_utc - 6 * 3600:
                peak_wk_preheat = max(peak_wk_preheat, plant.state_wk.t_air_c)
        elif now_utc == vac_return_utc:
            wk_at_return = plant.state_wk.t_air_c
            kt_at_return = plant.state_kt.t_air_c
            dhw_at_return = plant.t_dhw_top_c
            ctrl.runtime = dataclasses.replace(
                ctrl.runtime,
                mode=mode_controller.apply_manual_mode_selection(
                    ctrl.runtime.mode, cc.SystemMode.SLIM, now_utc
                ),
            )
            ctrl.force_replan = True

    res = run_closed_loop_simulation(
        scenario,
        mode=cc.SystemMode.AFWEZIG,
        minute_hook=_frost_hook,
        initial_away_started_utc=t0 - SECONDS_PER_DAY,
        initial_vacation_return_utc=vac_return_utc,
    )

    assert res.defrost_veto_violations == 0
    assert res.pvc_overheat_violations == 0
    assert res.sonoff_mutex_violations == 0
    assert res.min_run_violations == 0
    assert res.pump_deadhead_violations == 0

    assert min_wk_away >= 14.5, f"wk dropped to {min_wk_away:.2f} °C at -8 °C"
    assert min_kt_away >= 14.5, f"kt dropped to {min_kt_away:.2f} °C at -8 °C"

    assert res.events["vacation_preheat_wk_seen"] is True
    assert res.events["vacation_preheat_kt_ac_seen"] is True
    assert peak_wk_preheat >= 18.0
    assert wk_at_return is not None
    assert wk_at_return >= 18.0
    assert kt_at_return is not None
    assert kt_at_return >= 19.0
    assert dhw_at_return is not None
    assert dhw_at_return >= 48.0

    # Explicit Sink-Gate bypass + office-piggyback internal target gate via the real
    # pipeline: when `wk` is ineligible as sink and one upper zone drops < 15.0 °C
    # (`FROST_GUARD`), WP still runs; indefinite AFWEZIG keeps `kantoor` internal target
    # at 15.5 °C while an in-window return lifts it to 20.0 °C.
    twin = engine.DigitalTwinEngine()
    twin.zone_runtime("wk").estimator.state = contracts.ThermalState(22.5, 28.0, 0.0)
    base_opts = cc.UserPlannerOptions()
    opts = dataclasses.replace(
        base_opts,
        zone_profiles={
            **base_opts.zone_profiles,
            cc.ZoneKey.KANTOOR: dataclasses.replace(
                base_opts.zone_profiles[cc.ZoneKey.KANTOOR], flex_margin_c=0.0
            ),
        },
    )
    live_zones = {
        zk: cc.ZoneLiveState(
            zone_key=zk,
            t_air_c=13.8 if zk is cc.ZoneKey.WERKKAMER_1E else 21.0,
            sensor_stale=False,
            manifold_offline=False,
            valve_open=False,
        )
        for zk in cc.CANONICAL_ZONE_KEYS
    }
    prev_floor = cc.OfficeAcIntent(
        cc.OfficeMode.FLOOR_PIGGYBACK, "off", None, "quiet", request_floor_valve=True
    )
    fc_cache = refresh_forecast_cache(None, scenario, t0, epex_outage=False)
    twin_snap = twin.capture_planning_snapshot()
    kt_zone = live_zones[cc.ZoneKey.KANTOOR]
    for ret_utc, kt_air_c, exp_internal_c in (
        (None, 15.55, 15.5),
        (vac_return_utc, 20.05, 20.0),
    ):
        live_zones[cc.ZoneKey.KANTOOR] = dataclasses.replace(kt_zone, t_air_c=kt_air_c)
        mode_state = cc.ModeState(cc.SystemMode.AFWEZIG, vacation_return_utc=ret_utc)
        runtime = cc.RuntimePersistenceState(
            active_control=True, mode=mode_state, forecast_cache=fc_cache
        )
        out = planning_pipeline.run_planning_pipeline(
            planning_pipeline.PlanningPipelineInput(
                now_utc=t0,
                twin=twin_snap,
                runtime=runtime,
                options=opts,
                live_zones=live_zones,
                dhw_live=_idle_dhw_live(),
                t_out_live_c=-8.0,
                t_buf_top_cal_c=24.0,
                prev_office_intent=prev_floor,
            )
        )
        arb = out.arbitration
        assert arb.forced_wp_run is True
        assert arb.cv_active_for_zones is True
        assert (
            arb.zone_intents[cc.ZoneKey.WERKKAMER_1E].kind
            is cc.ValveIntentKind.FROST_GUARD
        )
        assert arb.zone_intents[cc.ZoneKey.WERKKAMER_1E].valve_open is True
        assert arb.zone_intents[cc.ZoneKey.KANTOOR].valve_open is False
        kt_intent = out.control_intent.zone_intents[cc.ZoneKey.KANTOOR]
        assert kt_intent.valve_open is True
        assert kt_intent.t_set_internal_c == exp_internal_c


def test_explicit_clear_releases_live_mhi_ir_override() -> None:
    """Explicit `clear_ac_override=True` releases a live IR override immediately."""
    mhi_guard = mhi_ac_guard.MhiAcGuard()
    t0 = time_utils.local_wall_to_utc(2025, 1, 15, 10, 0)
    office_intent = cc.OfficeAcIntent(
        cc.OfficeMode.AC_MAINTAIN,
        "heat",
        20.0,
        "low",
        send_command=True,
        reason=cc.ReasonCode.OFFICE_AC_MAINTAIN,
    )
    tel_idle = cc.ExecutionTelemetry(
        ts_utc=t0,
        heishamon_online=True,
        wp_heating_mode="direct",
        wp_compressor_freq_hz=0.0,
        wp_outlet_temp_c=23.0,
        wp_inlet_temp_c=22.5,
        wp_z1_hvac_mode="off",
        wp_z1_target_temp_c=27,
        wp_operating_mode="Heat only",
        wp_defrosting=False,
        wp_cooling_active=False,
        t_buf_top_raw_c=23.0,
        t_buf_bot_raw_c=22.5,
        dhw=dataclasses.replace(_idle_dhw_live(48.0, 44.0, 47.0), sonoff_power_w=0.0),
        ec_pump_on=False,
        valve_open_by_zone={zk: False for zk in cc.CANONICAL_ZONE_KEYS},
        offline_manifolds=frozenset(),
        t_air_by_zone={zk: 18.8 for zk in cc.CANONICAL_ZONE_KEYS},
        t_surface_wk_c=21.0,
        t_floor_wk_c=21.5,
        t_floor_kt_c=18.0,
        t_floor_proxies_c={},
        ac_hvac_mode="off",
        ac_target_temp_c=None,
        ac_fan_mode=None,
        ac_swing_mode="lowest",
    )

    res1 = mhi_guard.step(office_intent, tel_idle, t0, 0.0)
    assert res1.command is not None
    assert res1.command.hvac_mode == "heat"

    tel_ir = dataclasses.replace(
        tel_idle,
        ts_utc=t0 + 60,
        ac_hvac_mode="heat",
        ac_target_temp_c=23.0,
        ac_fan_mode="medium",
    )
    res2 = mhi_guard.step(office_intent, tel_ir, t0 + 60, 60.0)
    assert res2.override_active is True
    assert res2.command is None

    res3 = mhi_guard.step(
        office_intent,
        dataclasses.replace(tel_ir, ts_utc=t0 + 120),
        t0 + 120,
        120.0,
        clear_override=True,
    )
    assert res3.override_active is False
    assert res3.override_until_utc is None
    assert res3.command is not None
    assert res3.command.target_temp_c == 20.0


def test_closed_loop_buffer_harvesting_progression_and_safety() -> None:
    """Post-CV harvesting progresses PREOPENING -> CV_FLOW -> BUFFER_HARVEST -> IDLE."""
    base = build_scenario(
        name="buffer_harvest_progression",
        start_local_date=datetime.date(2025, 4, 6),  # Sunday CEST
        duration_hours=14,
        point_fn=lambda ts, dt, _df: WeatherPricePoint(
            ts_utc=ts,
            t_out_c=11.0,
            rh_out_pct=70.0,
            v_wind_ms=2.0,
            cloud_cover_frac=0.6,
            p_pv_w=0.0,
            epex_eur_kwh=0.04 if dt.hour == 10 else 0.35,
        ),
        initial_last_legionella_offset_s=SECONDS_PER_DAY,
        initial_last_dhw_offset_s=4 * 3600,
        initial_t_air_wk_c=19.2,
        initial_t_floor_wk_c=20.8,
        initial_t_dhw_top_c=54.0,
    )
    t0 = base.t_start_utc + 10 * 3600  # Sun 10:00 CEST (cheap 1 h CV, then high EPEX)
    scenario = dataclasses.replace(base, t_start_utc=t0, duration_minutes=140)

    transitions: list[cc.SecondaryActivity] = []
    harvest_ticks = 0
    cooldown_with_harvest_seen = False
    pump_on_during_preopen = False
    pump_on_during_harvest = False
    min_buf_top_c = 99.0

    def _harvest_hook(
        now_utc: int,
        _mono_s: float,
        plant: SimulatedHousePlant,
        executor: hp_executor.HpExecutor,
        _mhi_guard: mhi_ac_guard.MhiAcGuard,
        _ctrl: SimControl,
    ) -> None:
        nonlocal harvest_ticks, cooldown_with_harvest_seen
        nonlocal pump_on_during_preopen, pump_on_during_harvest, min_buf_top_c
        if now_utc == t0:
            plant.upper_air_c[cc.ZoneKey.SLAAPKAMER] = 17.4
            plant.upper_floor_c[cc.ZoneKey.SLAAPKAMER] = 18.0
            plant.t_buf_mean_c = 30.0
            plant.t_buf_top_c = 30.5
            plant.t_buf_bot_c = 29.5
            return

        act = executor.secondary_activity
        if not transitions or transitions[-1] is not act:
            transitions.append(act)
        if act is cc.SecondaryActivity.PREOPENING and plant.pump_sec_on:
            pump_on_during_preopen = True
        if act is cc.SecondaryActivity.BUFFER_HARVEST:
            harvest_ticks += 1
            if executor.primary_activity is cc.PrimaryActivity.COOLDOWN:
                cooldown_with_harvest_seen = True
            if plant.pump_sec_on:
                pump_on_during_harvest = True
            min_buf_top_c = min(min_buf_top_c, plant.t_buf_top_c)

    res = run_closed_loop_simulation(
        scenario, mode=cc.SystemMode.SLIM, minute_hook=_harvest_hook
    )

    assert res.exec_ticks == scenario.duration_minutes
    assert transitions == [
        cc.SecondaryActivity.PREOPENING,
        cc.SecondaryActivity.CV_FLOW,
        cc.SecondaryActivity.BUFFER_HARVEST,
        cc.SecondaryActivity.IDLE,
    ]
    assert harvest_ticks >= 10
    assert cooldown_with_harvest_seen is True
    assert pump_on_during_preopen is False
    assert pump_on_during_harvest is True
    assert min_buf_top_c < 26.0
    assert res.pump_deadhead_violations == 0
    assert res.pvc_overheat_violations == 0
    assert res.defrost_veto_violations == 0
    assert res.min_run_violations == 0
    assert res.sonoff_mutex_violations == 0


def test_closed_loop_cold_start_and_dhw_concurrent_buffer_harvest() -> None:
    """Cold-start harvest runs from IDLE and runs concurrently with DHW safely."""
    base = build_scenario(
        name="cold_start_and_dhw_buffer_harvest",
        start_local_date=datetime.date(2025, 4, 6),  # Sunday CEST
        duration_hours=14,
        point_fn=lambda ts, dt, _df: WeatherPricePoint(
            ts_utc=ts,
            t_out_c=13.0,
            rh_out_pct=70.0,
            v_wind_ms=2.0,
            cloud_cover_frac=0.6,
            p_pv_w=0.0,
            epex_eur_kwh=0.02 if dt.hour == 12 else 0.35,
        ),
        initial_last_legionella_offset_s=SECONDS_PER_DAY,
        initial_last_dhw_offset_s=16 * 3600,
        initial_t_air_wk_c=20.8,
        initial_t_floor_wk_c=21.8,
        initial_t_air_kt_c=21.0,
        initial_t_floor_kt_c=21.0,
        initial_t_dhw_top_c=45.0,
    )
    t0 = base.t_start_utc + 10 * 3600  # Sun 10:00 CEST
    t_phase2 = t0 + 115 * 60  # Sun 11:55 CEST (5 min before cheap 12:00 DHW slot)
    scenario = dataclasses.replace(base, t_start_utc=t0, duration_minutes=150)

    phase1_transitions: list[cc.SecondaryActivity] = []
    phase1_primary_non_idle = False
    phase1_wk_valve_opened = False
    phase1_harvest_ticks = 0
    dhw_with_harvest_ticks = 0
    dhw_with_harvest_pump_on = False

    def _hook(
        now_utc: int,
        _mono_s: float,
        plant: SimulatedHousePlant,
        executor: hp_executor.HpExecutor,
        _mhi_guard: mhi_ac_guard.MhiAcGuard,
        _ctrl: SimControl,
    ) -> None:
        nonlocal phase1_primary_non_idle, phase1_wk_valve_opened
        nonlocal phase1_harvest_ticks, dhw_with_harvest_ticks, dhw_with_harvest_pump_on
        if now_utc == t0:
            plant.upper_air_c[cc.ZoneKey.SLAAPKAMER] = 17.6
            plant.upper_floor_c[cc.ZoneKey.SLAAPKAMER] = 18.2
            plant.upper_air_c[cc.ZoneKey.BADKAMER] = 21.0
            plant.upper_air_c[cc.ZoneKey.WERKKAMER_1E] = 20.5
            plant.upper_air_c[cc.ZoneKey.KAMER_1E_MIDDEN] = 19.2
            plant.upper_air_c[cc.ZoneKey.KAMER_1E_ZUID] = 19.2
            plant.t_buf_mean_c = 20.0
            plant.t_buf_top_c = 20.2
            plant.t_buf_bot_c = 19.8
            return
        if now_utc == t0 + 120:
            plant.t_buf_mean_c = 26.0
            plant.t_buf_top_c = 26.5
            plant.t_buf_bot_c = 25.5
        elif now_utc == t_phase2:
            plant.upper_air_c[cc.ZoneKey.SLAAPKAMER] = 17.5
            plant.t_buf_mean_c = 28.0
            plant.t_buf_top_c = 28.5
            plant.t_buf_bot_c = 27.5

        sec = executor.secondary_activity
        pri = executor.primary_activity
        if now_utc < t_phase2:
            if not phase1_transitions or phase1_transitions[-1] is not sec:
                phase1_transitions.append(sec)
            if pri is not cc.PrimaryActivity.IDLE:
                phase1_primary_non_idle = True
            if plant.valve_cmd[cc.ZoneKey.WK] or plant.valve_pos[cc.ZoneKey.WK] > 0.0:
                phase1_wk_valve_opened = True
            if sec is cc.SecondaryActivity.BUFFER_HARVEST:
                assert plant.valve_cmd[cc.ZoneKey.SLAAPKAMER] is True
                assert plant.valve_cmd[cc.ZoneKey.WK] is False
                phase1_harvest_ticks += 1
        elif (
            pri is cc.PrimaryActivity.DHW and sec is cc.SecondaryActivity.BUFFER_HARVEST
        ):
            assert plant.valve_cmd[cc.ZoneKey.SLAAPKAMER] is True
            dhw_with_harvest_ticks += 1
            if plant.pump_sec_on:
                dhw_with_harvest_pump_on = True

    res = run_closed_loop_simulation(
        scenario, mode=cc.SystemMode.SLIM, minute_hook=_hook
    )

    assert res.exec_ticks == scenario.duration_minutes
    assert phase1_transitions == [
        cc.SecondaryActivity.IDLE,
        cc.SecondaryActivity.PREOPENING,
        cc.SecondaryActivity.BUFFER_HARVEST,
        cc.SecondaryActivity.IDLE,
    ]
    assert phase1_primary_non_idle is False
    assert phase1_wk_valve_opened is False
    assert phase1_harvest_ticks >= 5
    assert res.dhw_runs_started >= 1
    assert dhw_with_harvest_ticks >= 10
    assert dhw_with_harvest_pump_on is True
    assert res.pump_deadhead_violations == 0
    assert res.pvc_overheat_violations == 0
    assert res.defrost_veto_violations == 0
    assert res.min_run_violations == 0
    assert res.sonoff_mutex_violations == 0


def test_manifold_first_step2_solo_upper_run_keeps_wk_closed() -> None:
    """Manifold-first Step 2 runs solo `verdeler_1e` heating without opening `wk`."""
    base = build_scenario(
        name="manifold_first_step2_solo",
        start_local_date=datetime.date(2025, 1, 13),  # Monday CET
        duration_hours=14,
        point_fn=lambda ts, dt, _df: WeatherPricePoint(
            ts_utc=ts,
            t_out_c=0.0,
            rh_out_pct=70.0,
            v_wind_ms=2.0,
            cloud_cover_frac=0.7,
            p_pv_w=0.0,
            epex_eur_kwh=0.35 if 9 <= dt.hour < 12 else 0.04,
        ),
        initial_last_legionella_offset_s=SECONDS_PER_DAY,
        initial_last_dhw_offset_s=4 * 3600,
        initial_t_air_wk_c=20.4,
        initial_t_floor_wk_c=22.4,
        initial_t_air_kt_c=20.6,
        initial_t_floor_kt_c=20.8,
        initial_t_dhw_top_c=54.0,
    )
    t0 = base.t_start_utc + 9 * 3600  # Mon 09:00 CET (workday, expensive EPEX)
    scenario = dataclasses.replace(base, t_start_utc=t0, duration_minutes=75)

    cv_ticks = 0
    wk_valve_opened = False
    v1_flex_sink_opened = False

    def _step2_hook(
        _now_utc: int,
        _mono_s: float,
        plant: SimulatedHousePlant,
        executor: hp_executor.HpExecutor,
        _mhi_guard: mhi_ac_guard.MhiAcGuard,
        _ctrl: SimControl,
    ) -> None:
        nonlocal cv_ticks, wk_valve_opened, v1_flex_sink_opened
        if plant.valve_cmd[cc.ZoneKey.WK] or plant.valve_pos[cc.ZoneKey.WK] > 0.0:
            wk_valve_opened = True
        if executor.primary_activity is cc.PrimaryActivity.CV_HEATING:
            cv_ticks += 1
            if (
                plant.valve_cmd[cc.ZoneKey.WERKKAMER_1E]
                and plant.valve_cmd[cc.ZoneKey.SLAAPKAMER]
                and not plant.valve_cmd[cc.ZoneKey.WK]
            ):
                v1_flex_sink_opened = True

    res = run_closed_loop_simulation(
        scenario, mode=cc.SystemMode.SLIM, minute_hook=_step2_hook
    )

    assert res.exec_ticks == scenario.duration_minutes
    assert cv_ticks >= 55
    assert v1_flex_sink_opened is True
    assert wk_valve_opened is False
    assert res.pump_deadhead_violations == 0
    assert res.pvc_overheat_violations == 0
    assert res.defrost_veto_violations == 0
    assert res.min_run_violations == 0
    assert res.sonoff_mutex_violations == 0
