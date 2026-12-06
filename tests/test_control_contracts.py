"""Unit tests for Layer 2a domain contracts, options, persistence & safety.

Covers:
1. All 8 `StrEnum`s defined in `domain/control_contracts.py` (+ re-exported
   `ZoneKey` / `ZoneArchetype`).
2. All 43 `@dataclass(frozen=True, slots=True)` contracts (immutability,
   `__slots__`, and `allow_nan=False` JSON serialization).
3. `ZoneDemand` (`GlobalStop`, `SensorLockout`, `ManualOff`, `ActiveTarget`)
   and `ZoneOverride` (`ManualTempOverride`, `BoostOverride`,
   `ManualOffOverride`) sum-types.
4. `WeeklySchedule.from_ha_schedule` and `WeatherAnchor` /
   `ForecastCacheSnapshot` hydration and clamping.
5. `ControlIntent` Room XOR Tank `ValueError` and `ZoneIntent.hvac_action`.
6. `UserPlannerOptions.from_options` (M6 bathroom delta propagation,
   `optimization_goal` hydration & fallback, + dual-SoT
   `comfort_value_ct_per_c2h`/`auto_calibrate` ignored).
7. 5-part `RuntimePersistenceState` `to_dict -> json.dumps(allow_nan=False)
   -> from_dict` round-trip (incl. `manual_summer_exit_utc`,
   `mhi_last_sent_cmd`), `NaN`/`Inf` sanitization, legacy watchdog-key
   ignoring, legacy `"basis"` system_mode migration to `SLIM`, and fail-safe
   `active_control=False` on empty or corrupt payloads.
8. `CoordinatorSnapshot` (`ha_bridge.snapshot`), `manifest.json`/`const.py`/
   `house_config.py` backward-compatibility, freeze-protection safety, and AST
   purity.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import MISSING, FrozenInstanceError, fields, is_dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, get_args

import pytest

from custom_components.betonbatterij import const, house_config
from custom_components.betonbatterij.domain import (
    contracts,
    state_codec,
    time_utils,
)
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.twin import priors
from custom_components.betonbatterij.ha_bridge import snapshot as bridge_snapshot


def _make_zone_snapshot(zone: contracts.ZoneId, ts_utc: int) -> contracts.ZoneSnapshot:
    """Builds a minimal valid Layer-1 `ZoneSnapshot` for `CoordinatorSnapshot`."""
    params = priors.DAY1_PRIORS_WK if zone == "wk" else priors.DAY1_PRIORS_KT
    return contracts.ZoneSnapshot(
        zone=zone,
        ts_utc=ts_utc,
        state=contracts.ThermalState(t_air_c=19.5, t_floor_c=22.4, d_est_w=12.0),
        t_surface_est_c=21.6,
        t_air_meas_c=19.5,
        t_floor_std_c=0.25,
        q_fh_now_w=1800.0 if zone == "wk" else 0.0,
        t_hindcast_6h_c=19.4,
        sensor_stale=False,
        open_window_active=False,
        stored_slab_energy_wh=14_500.0,
        params=params,
        rmse_6h_c=0.31,
    )


def _sample_all_dataclasses() -> list[Any]:
    """Constructs one realistic instance for every unique dataclass in `l2`."""
    t0 = 1_764_288_000
    t_exp = t0 + 36_000

    global_stop = cc.GlobalStop(reason=cc.ReasonCode.SUMMER)
    sensor_lockout = cc.SensorLockout(reason=cc.ReasonCode.SENSOR_STALE)
    manual_off = cc.ManualOff()
    active_target = cc.ActiveTarget(
        t_set_c=19.5,
        t_comfort_day_c=19.5,
        source=cc.SetpointSource.SCHEDULE_ACTIVE,
        reason=cc.ReasonCode.SCHEDULE_ACTIVE,
        bathroom_bonus_allowed=True,
    )
    ov_temp = cc.ManualTempOverride(cc.ZoneKey.WK, 21.0, t0, t_exp)
    ov_boost = cc.BoostOverride(cc.ZoneKey.WERKKAMER_1E, 20.5, t0 + 60, t_exp)
    ov_off = cc.ManualOffOverride(cc.ZoneKey.LOGEERKAMER, t0 + 120, t_exp)

    tb = cc.TimeBlock(420, 1380)
    weekly_sched = cc.WeeklySchedule(days={0: (tb,), 6: (cc.TimeBlock(480, 1380),)})
    anchor = cc.WeatherAnchor(
        ts_utc=t0,
        t_out_c=5.4,
        v_wind_ms=3.2,
        rh_pct=82.0,
        rh_source="forecast",
        cloud_cover_frac=0.4,
        condition="partlycloudy",
    )
    hblock = cc.HeatingBlock(start_slot=0, end_slot=8, t_sup_c=30)
    sblock = cc.ScheduledBlock(
        start_slot=12, end_slot=16, start_utc=t0 + 10_800, end_utc=t0 + 14_400
    )
    eff_mode = cc.EffectiveModeSnapshot(
        configured_mode=cc.SystemMode.SLIM,
        effective_mode=cc.SystemMode.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=cc.ReasonCode.EPEX_CHARGING,
    )
    kpi_day = cc.KpiDayRecord(
        day_local="2026-11-28",
        epex_weighted_num=14.8,
        epex_weighted_den=2.0,
        epex_price_sum_ct=44.8,
        epex_price_count=4,
        starts_today=2,
        comfort_hits_by_zone={cc.ZoneKey.WK: 47, cc.ZoneKey.KANTOOR: 16},
        comfort_total_by_zone={cc.ZoneKey.WK: 48, cc.ZoneKey.KANTOOR: 16},
    )
    kpi_state = cc.KpiState(
        today=kpi_day,
        history_7d=(cc.KpiDayRecord(day_local="2026-11-27", starts_today=1),),
        last_valid_epex_weighted_ct_kwh=7.4,
        last_ops_counter=1024,
        last_epex_quarter_utc=t0,
        last_comfort_quarter_utc=t0,
    )
    kpi_snap = cc.KpiSnapshot(
        day_local="2026-11-28",
        epex_weighted_ct_kwh=7.4,
        epex_day_avg_ct_kwh=11.2,
        epex_delta_ct_kwh=3.8,
        epex_savings_pct=33.9,
        epex_weighted_7d_ct_kwh=8.1,
        epex_day_avg_7d_ct_kwh=11.5,
        epex_savings_7d_pct=29.6,
        starts_today=2,
        starts_7d_avg=1.5,
        comfort_active_pct=96.5,
        comfort_wk_pct=97.9,
        comfort_active_7d_pct=95.8,
        comfort_wk_7d_pct=97.1,
        comfort_measured_quarters=48,
        comfort_per_zone_pct={cc.ZoneKey.WK: 97.9, cc.ZoneKey.KANTOOR: 100.0},
    )
    fslot = cc.ForecastSlot(
        ts_utc=t0,
        p_kaal_eur_kwh=0.0642,
        t_out_c=5.4,
        v_wind_ms=3.2,
        rh_out_pct=82.0,
        rh_source="forecast",
        p_pv_forecast_w=1200.0,
        solar_source="forecast_solar",
        cloud_cover_frac=0.4,
    )
    cache = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh={t0: 0.0642, t0 + 900: 0.0590},
        epex_resolution="quarter",
        epex_fetched_utc=t0 - 600,
        weather_anchors=(anchor,),
        weather_fetched_utc=t0 - 300,
        solar_wh_by_ts={t0: 300.0},
        solar_period_s=900,
        solar_fetched_utc=t0 - 300,
        schedules_by_entity={"schedule.woonkamer": weekly_sched},
    )
    horizon = cc.HorizonForecast(
        t0_utc=t0,
        slots=(fslot,),
        quality=cc.ForecastQuality.FULL,
        epex_resolution="quarter",
        covers_tomorrow=True,
        has_live_epex_prices=True,
    )
    profile = cc.ZoneProfile(
        zone_key=cc.ZoneKey.WK,
        comfort_temp_c=19.5,
        inactive_temp_c=17.5,
        away_temp_c=15.5,
        schedule_entity_id="schedule.woonkamer",
        weekly_schedule=weekly_sched,
    )
    live_zone = cc.ZoneLiveState(
        zone_key=cc.ZoneKey.WK,
        t_air_c=19.4,
        sensor_stale=False,
        manifold_offline=False,
        valve_open=True,
    )
    wk_sched = cc.WkHorizonSchedule(
        t_set_c=(19.5,),
        t_warm_anchor_c=(19.5,),
        vacation_preheat_slots=(False,),
        t_comfort_day_c=19.5,
        wk_boost_active=False,
    )
    options = cc.UserPlannerOptions()
    obj = cc.ObjectiveBreakdown(
        total_ct=12.5,
        energy_ct=15.0,
        cold_ct=1.0,
        warm_ct=0.5,
        switch_ct=5.0,
        terminal_value_ct=9.0,
        lambda_term_ct_kwh_th=3.8,
    )
    battery = cc.BatteryChargeTelemetry(
        soc_pct=52.0,
        usable_kwh=14.4,
        max_usable_kwh=27.7,
        t_floor_now_c=23.35,
        t_floor_empty_eff_c=21.55,
        t_floor_max_eff_c=25.01,
        t_floor_max_pvc_c=30.03,
        gamma_surf_wk=0.71225,
        coast_hours=11.5,
        coast_horizon_capped=False,
        peak_coast_t_air_c=19.8,
    )
    pslot = cc.PlanSlot(
        ts_utc=t0,
        wp_active=True,
        t_sup_c=30,
        buffer_harvest_active=False,
        dhw_reserved=False,
        p_kaal_eur_kwh=0.05,
        predicted_cop_cv=4.2,
        predicted_t_air_c=19.6,
        predicted_t_floor_c=23.1,
        predicted_t_surface_c=22.1,
        predicted_t_buf_c=30.0,
        q_fh_wk_w=2400.0,
        e_th_wp_kwh=0.95,
        e_el_total_kwh=0.23,
        slot_cost_ct=1.5,
        eff_heat_ct_kwh=1.55,
    )
    day_plan = cc.DayPlan(
        created_ts_utc=t0,
        mode=eff_mode,
        param_epoch=1,
        hysteresis_kept_previous=False,
        candidates_evaluated=120,
        compute_time_ms=14.2,
        objective=obj,
        blocks=(hblock,),
        slots=(pslot,),
        eff_heat_now_ct_kwh=1.55,
        best_block_eff_heat_ct_kwh=1.55,
        best_block_start_utc=t0,
    )
    plan_req = cc.PlanRequest(
        horizon=horizon,
        exog_wk=(contracts.ExogenousStepInput(t_out_c=5.4),),
        wk_schedule=wk_sched,
        mode=eff_mode,
        comfort_value_ct_per_c2h=25.0,
        options=options,
        t_buf_top_cal_c=26.0,
        previous_plan=day_plan,
    )
    dhw_live = cc.DhwLiveState(
        t_top_c=48.5,
        t_bot_c=41.0,
        t_ntc_c=45.0,
        top_fresh=True,
        ntc_fresh=True,
        threeway_valve="Room",
        heishamon_dhw_target_c=52.0,
        sonoff_heater_on=False,
        wp_internal_heater_on=False,
        sonoff_power_w=0.0,
    )
    dhw_plan = cc.DhwPlan(
        action="schedule_wp",
        reason=cc.ReasonCode.DHW_PLANNED,
        target_temp_c=52.0,
        guest_mode_active=False,
        block=sblock,
        estimated_start_temp_c=44.5,
        estimated_energy_th_kwh=4.2,
        estimated_cop=2.9,
        estimated_cost_eur=0.13,
        deadline_utc=t0 + 43_200,
    )
    leg_plan = cc.LegionellaPlan(
        action="skip_recent_60c",
        reason=cc.ReasonCode.LEGIONELLA_SKIPPED_7D,
        last_60c_utc=t0 - 86_400,
    )
    z_intent = cc.ZoneIntent(
        zone_key=cc.ZoneKey.WK,
        kind=cc.ValveIntentKind.PREHEAT_EPEX,
        valve_open=True,
        t_set_display_c=19.5,
        t_set_internal_c=20.2,
        reason=cc.ReasonCode.EPEX_CHARGING,
    )
    ac_intent = cc.OfficeAcIntent(
        mode=cc.OfficeMode.AC_MAINTAIN,
        hvac_mode="heat",
        target_temp_c=20.0,
        fan_mode="quiet",
        reason=cc.ReasonCode.OFFICE_AC_MAINTAIN,
    )
    ctrl_intent = cc.ControlIntent(
        generated_utc=t0,
        mode=eff_mode,
        cv_run_requested=True,
        t_sup_target_c=30,
        dhw_run_requested=False,
        dhw_force_pulse=False,
        dhw_target_temp_c=None,
        legionella_heater_requested=False,
        buffer_harvesting_allowed=True,
        summer_exercise_requested=False,
        zone_intents={cc.ZoneKey.WK: z_intent},
        office_ac_intent=ac_intent,
    )
    telemetry = cc.ExecutionTelemetry(
        ts_utc=t0,
        heishamon_online=True,
        wp_heating_mode="direct",
        wp_compressor_freq_hz=20.0,
        wp_outlet_temp_c=30.5,
        wp_inlet_temp_c=27.0,
        wp_z1_hvac_mode="heat",
        wp_z1_target_temp_c=30,
        wp_operating_mode="Heat only",
        wp_defrosting=False,
        wp_cooling_active=False,
        t_buf_top_raw_c=30.0,
        t_buf_bot_raw_c=27.5,
        dhw=dhw_live,
        ec_pump_on=True,
        valve_open_by_zone={cc.ZoneKey.WK: True},
        offline_manifolds=frozenset(),
        t_air_by_zone={cc.ZoneKey.WK: 19.5},
        t_surface_wk_c=21.9,
        t_floor_wk_c=22.8,
        t_floor_kt_c=19.2,
        t_floor_proxies_c={"slaapkamer": 18.5},
        ac_hvac_mode="off",
        ac_target_temp_c=20.0,
        ac_fan_mode="quiet",
        ac_swing_mode="lowest",
    )
    mhi_cmd = cc.MhiAcCommand(
        hvac_mode="heat", target_temp_c=20.0, fan_mode="quiet", swing_mode="lowest"
    )
    desired = cc.DesiredActuatorState(
        wp_z1_target_c=30,
        ec_pump_on=True,
        sonoff_heater_on=False,
    )
    step_plan = cc.ActuatorStepPlan(
        fsm_state=cc.ExecutionState.CV_RUNNING,
        desired=desired,
        wp_z1_mode_cmd="heat",
        wp_z1_target_cmd=30,
        wp_operating_mode_cmd="heat_only",
        ec_pump_cmd=True,
        valve_cmds={cc.ZoneKey.WK: True},
        mhi_ac_cmd=mhi_cmd,
        reasons=(cc.ReasonCode.EPEX_CHARGING,),
    )
    mode_state = cc.ModeState(
        system_mode=cc.SystemMode.SLIM,
        previous_non_away_mode=cc.SystemMode.SLIM,
        manual_summer_exit_utc=t0 - 1200,
        comfort_value_ct_per_c2h=30.0,
        away_started_utc=t0 - 86_400,
        t_out_72h_ring=((t0 - 900, 7.4), (t0, 7.3)),
    )
    override_state = cc.OverrideState(
        zone_overrides=(ov_temp, ov_boost, ov_off),
        mhi_override_until_utc=t_exp,
        mhi_last_sent_cmd=mhi_cmd,
        hybrid_last_fan_mode="quiet",
    )
    dhw_state = cc.DhwRuntimeState(
        saved_dhw_target_c=52.0,
        last_dhw_completed_utc=t0 - 43_200,
        last_legionella_60c_utc=t0 - 172_800,
        dhw_hot_streak_s=300,
    )
    exec_state = cc.ExecutionPersistenceState(
        fsm_state=cc.ExecutionState.CV_RUNNING,
        wp_currently_running=True,
        run_started_utc=t0 - 1800,
        last_z1_write_utc=t0 - 1800,
        last_z1_target_c=30,
        eeprom_write_timestamps_24h=(t0 - 14_400, t0 - 1800),
    )
    runtime_state = cc.RuntimePersistenceState(
        active_control=True,
        mode=mode_state,
        overrides=override_state,
        dhw=dhw_state,
        execution=exec_state,
        forecast_cache=cache,
        kpi=kpi_state,
    )
    return [
        global_stop,
        sensor_lockout,
        manual_off,
        active_target,
        ov_temp,
        ov_boost,
        ov_off,
        tb,
        weekly_sched,
        anchor,
        hblock,
        sblock,
        eff_mode,
        kpi_day,
        kpi_state,
        kpi_snap,
        fslot,
        cache,
        horizon,
        profile,
        live_zone,
        wk_sched,
        options,
        plan_req,
        obj,
        battery,
        pslot,
        day_plan,
        dhw_live,
        dhw_plan,
        leg_plan,
        z_intent,
        ac_intent,
        ctrl_intent,
        telemetry,
        mhi_cmd,
        desired,
        step_plan,
        mode_state,
        override_state,
        dhw_state,
        exec_state,
        runtime_state,
    ]


# ============================================================================
# 1. All 8 StrEnums & All 43 Dataclasses
# ============================================================================


def test_all_eight_strenums_exact_values_and_json_roundtrip() -> None:
    """Verifies all 8 `StrEnum`s in `control_contracts` and JSON round-trip."""
    discovered = {
        obj
        for _, obj in inspect.getmembers(cc, inspect.isclass)
        if issubclass(obj, StrEnum) and obj.__module__ == cc.__name__
    }
    expected_enums = {
        cc.SystemMode,
        cc.OptimizationGoal,
        cc.ForecastQuality,
        cc.ReasonCode,
        cc.ValveIntentKind,
        cc.OfficeMode,
        cc.ExecutionState,
        cc.SetpointSource,
    }
    assert discovered == expected_enums

    assert [m.value for m in cc.SystemMode] == ["slim", "afwezig", "zomer"]
    assert [m.value for m in cc.OptimizationGoal] == ["epex", "kwh"]
    assert [m.value for m in cc.ForecastQuality] == [
        "full",
        "short_horizon",
        "fallback",
    ]
    assert [m.value for m in cc.ValveIntentKind] == [
        "off",
        "primary_demand",
        "preheat_epex",
        "preheat_bundled",
        "preheat_urgent",
        "piggyback",
        "bathroom_bonus",
        "anti_short_cycle_sink",
        "floor_piggyback",
        "frost_guard",
        "stale_lockout",
        "waiting_for_primary",
        "deferred_no_sink",
    ]
    assert [m.value for m in cc.OfficeMode] == [
        "off",
        "ac_preheat",
        "ac_maintain",
        "floor_piggyback",
    ]
    assert [m.value for m in cc.ExecutionState] == [
        "idle_off",
        "valve_preopen",
        "start_kick",
        "cv_running",
        "defrost_hold",
        "buffer_harvest",
        "pump_stop_drain",
        "min_off_cooldown",
        "dhw_running",
        "summer_exercise",
        "cooling_passthrough",
        "safe_hold",
    ]
    assert [m.value for m in cc.SetpointSource] == [
        "schedule_active",
        "schedule_inactive",
        "fixed_comfort",
        "guests",
        "override",
        "boost",
        "away",
        "vacation_preheat",
    ]
    assert [m.value for m in cc.ReasonCode] == [
        "summer",
        "wp_cooling",
        "sensor_stale",
        "manifold_offline",
        "manual_off",
        "frost_guard",
        "away",
        "vacation_preheat",
        "boost_active",
        "manual_override",
        "guests_active",
        "schedule_active",
        "schedule_inactive",
        "schedule_preheat",
        "fixed_comfort",
        "epex_charging",
        "primary_demand",
        "upper_piggyback",
        "bathroom_bonus",
        "anti_short_cycle_sink",
        "waiting_for_living_room",
        "waiting_for_sink",
        "buffer_harvest",
        "summer_exercise",
        "office_ac_preheat",
        "office_ac_maintain",
        "office_floor_piggyback",
        "office_override",
        "office_ac_defrost",
        "dhw_active",
        "dhw_planned",
        "dhw_skipped_hot",
        "dhw_skipped_interval",
        "legionella_active",
        "legionella_planned",
        "legionella_skipped_7d",
        "on_target",
        "safe_hold",
        "defrost_active",
        "start_kick",
        "min_off_cooldown",
        "pvc_floor_cap",
    ]
    assert len(cc.ReasonCode) == 42
    assert len(cc.ZoneKey) == 9
    assert len(cc.ZoneArchetype) == 4

    for enum_cls in (*expected_enums, cc.ZoneKey, cc.ZoneArchetype):
        for member in enum_cls:
            assert isinstance(member, str)
            assert enum_cls(json.loads(json.dumps(member))) is member


def test_all_dataclasses_frozen_slotted_and_jsonable() -> None:
    """Verifies every unique dataclass in `control_contracts` is frozen & JSON-safe."""
    discovered = {
        obj
        for _, obj in inspect.getmembers(cc, inspect.isclass)
        if is_dataclass(obj) and obj.__module__ == cc.__name__
    }
    samples = _sample_all_dataclasses()
    assert len(discovered) == 43
    assert {type(inst) for inst in samples} == discovered

    for inst in samples:
        cls = type(inst)
        assert cls.__dataclass_params__.frozen is True, f"{cls.__name__} not frozen"
        assert hasattr(cls, "__slots__"), f"{cls.__name__} missing slots=True"
        assert not hasattr(inst, "__dict__"), f"{cls.__name__} has __dict__"

        cls_fields = fields(cls)
        if cls_fields:
            first_field = cls_fields[0].name
            with pytest.raises(FrozenInstanceError):
                setattr(inst, first_field, getattr(inst, first_field))
        else:
            with pytest.raises((FrozenInstanceError, AttributeError)):
                inst._dummy = 1
            with pytest.raises((FrozenInstanceError, AttributeError)):
                delattr(inst, "_dummy")

        payload = cc.to_jsonable(inst)
        decoded = json.loads(json.dumps(payload, allow_nan=False))
        assert isinstance(decoded, dict)
        assert set(decoded.keys()) == {f.name for f in cls_fields}


# ============================================================================
# 2. Sum-Types: ZoneDemand & ZoneOverride
# ============================================================================


def test_zone_demand_and_zone_override_sum_types() -> None:
    """Verifies `ZoneDemand` and `ZoneOverride` sum-types and discriminators."""
    assert set(get_args(cc.ZoneDemand)) == {
        cc.GlobalStop,
        cc.SensorLockout,
        cc.ManualOff,
        cc.ActiveTarget,
    }
    assert set(get_args(cc.ZoneOverride)) == {
        cc.ManualTempOverride,
        cc.BoostOverride,
        cc.ManualOffOverride,
    }

    off_d = cc.ManualOff()
    assert fields(cc.ManualOff) == ()
    assert off_d == cc.ManualOff()
    tgt = cc.ActiveTarget(
        t_set_c=19.5,
        t_comfort_day_c=19.5,
        source=cc.SetpointSource.SCHEDULE_ACTIVE,
        reason=cc.ReasonCode.SCHEDULE_ACTIVE,
        bathroom_bonus_allowed=False,
    )
    assert tgt.preheat_urgent is False
    assert tgt.preheat_bundled_window is False
    assert tgt.is_boost is False
    assert tgt.is_override is False
    assert tgt.override_until_utc is None

    # `is_boost` and `is_override` are derived `@property`s, not init fields.
    tgt_field_names = {f.name for f in fields(cc.ActiveTarget)}
    assert "is_boost" not in tgt_field_names
    assert "is_override" not in tgt_field_names
    tgt_boost = cc.ActiveTarget(
        t_set_c=21.0,
        t_comfort_day_c=21.0,
        source=cc.SetpointSource.BOOST,
        reason=cc.ReasonCode.BOOST_ACTIVE,
        bathroom_bonus_allowed=False,
    )
    tgt_ovr = cc.ActiveTarget(
        t_set_c=20.5,
        t_comfort_day_c=20.5,
        source=cc.SetpointSource.OVERRIDE,
        reason=cc.ReasonCode.MANUAL_OVERRIDE,
        bathroom_bonus_allowed=False,
    )
    assert tgt_boost.is_boost is True
    assert tgt_boost.is_override is False
    assert tgt_ovr.is_override is True
    assert tgt_ovr.is_boost is False

    t0, t_exp = 1_764_288_000, 1_764_324_000
    ov_temp = cc.ManualTempOverride(cc.ZoneKey.WK, 21.5, t0, t_exp)
    ov_boost = cc.BoostOverride(cc.ZoneKey.WERKKAMER_1E, 20.0, t0 + 10, t_exp)
    ov_off = cc.ManualOffOverride(cc.ZoneKey.LOGEERKAMER, t0 + 20, t_exp)
    assert ov_temp.kind == "temp"
    assert ov_boost.kind == "boost"
    assert ov_off.kind == "off"
    assert ov_off.expires_at_utc == t_exp

    # Hydrates all 3 canonical kinds while dropping malformed items (missing expiry).
    restored = state_codec.decode_runtime_state(
        {
            "overrides": {
                "zone_overrides": [
                    cc.to_jsonable(ov_temp),
                    cc.to_jsonable(ov_boost),
                    cc.to_jsonable(ov_off),
                    {
                        "zone_key": "badkamer",
                        "kind": "off",
                        "set_at_utc": t0,
                    },
                    {
                        "zone_key": "unknown_room",
                        "kind": "off",
                        "set_at_utc": t0,
                        "expires_at_utc": t_exp,
                    },
                    {
                        "zone_key": "wk",
                        "kind": "temp",
                        "set_at_utc": t0,
                        "expires_at_utc": t_exp,
                    },
                ]
            }
        }
    )
    assert restored.overrides.zone_overrides == (
        ov_temp,
        ov_boost,
        ov_off,
    )


# ============================================================================
# 3. WeeklySchedule.from_ha_schedule & WeatherAnchor / ForecastCacheSnapshot
# ============================================================================


def test_weekly_schedule_from_ha_schedule_and_weather_anchor() -> None:
    """Verifies HA schedule parsing, half-open intervals, and WeatherAnchor."""
    assert state_codec.decode_weekly_schedule(None).is_empty is True
    assert state_codec.decode_weekly_schedule({}).is_empty is True

    ha_raw = {
        "monday": [
            {"from": "18:00:00", "to": "23:59:59"},
            {"from": "07:00:00", "to": "09:30:00"},
            {"from": "10:00:00", "to": "09:00:00"},  # inverted -> dropped
        ],
        "tue": [(540, 1020), (420, 480)],
        "sunday": [{"from": "20:00:00", "to": "00:00:00"}],
        "sat": [{"from": "08:00", "to": "24:00:00"}],
        "bogus_day": [{"from": "07:00:00", "to": "08:00:00"}],
    }
    ws = state_codec.decode_weekly_schedule(ha_raw)
    assert ws.is_empty is False
    assert ws.days[0] == (cc.TimeBlock(420, 570), cc.TimeBlock(1080, 1440))
    assert ws.days[1] == (cc.TimeBlock(420, 480), cc.TimeBlock(540, 1020))
    assert ws.days[5] == (cc.TimeBlock(480, 1440),)
    assert ws.days[6] == (cc.TimeBlock(1200, 1440),)
    assert 3 not in ws.days

    # Half-open `[start_min, end_min)` interval semantics.
    assert ws.is_active_at(0, 419) is False
    assert ws.is_active_at(0, 420) is True
    assert ws.is_active_at(0, 569) is True
    assert ws.is_active_at(0, 570) is False
    assert ws.is_active_at(0, 1439) is True

    # JSON round-trip via `{"days": ...}` wrapper.
    encoded = json.loads(json.dumps(cc.to_jsonable(ws), allow_nan=False))
    assert state_codec.decode_weekly_schedule(encoded) == ws

    # WeatherAnchor + ForecastCacheSnapshot hydration & clamping.
    t0 = 1_764_288_000
    cache = state_codec.decode_forecast_cache(
        {
            "epex_prices_eur_kwh": {str(t0): 0.08, str(t0 + 900): float("nan")},
            "weather_anchors": [
                {
                    "ts_utc": t0,
                    "t_out_c": 6.5,
                    "v_wind_ms": -2.0,
                    "rh_pct": 84.0,
                    "rh_source": "forecast",
                    "cloud_cover_frac": 1.4,
                    "condition": "cloudy",
                },
                {
                    "ts_utc": t0 + 3600,
                    "t_out_c": float("inf"),
                    "v_wind_ms": 3.0,
                    "cloud_cover_frac": 0.5,
                },
            ],
            "solar_wh_by_ts": {str(t0): 250.0},
            "solar_period_s": 0,
            "schedules_by_entity": {"schedule.woonkamer": encoded},
        }
    )
    assert cache is not None
    assert cache.epex_prices_eur_kwh == {t0: 0.08}
    assert cache.solar_period_s == 3600
    assert len(cache.weather_anchors) == 1
    assert cache.weather_anchors[0] == cc.WeatherAnchor(
        ts_utc=t0,
        t_out_c=6.5,
        v_wind_ms=0.0,
        rh_pct=84.0,
        rh_source="forecast",
        cloud_cover_frac=1.0,
        condition="cloudy",
    )
    assert cache.schedules_by_entity["schedule.woonkamer"] == ws


# ============================================================================
# 4. ControlIntent Room XOR Tank & ZoneIntent.hvac_action
# ============================================================================


def test_control_intent_room_xor_tank_and_zone_intent_hvac_action() -> None:
    """Verifies Room XOR Tank `ValueError` and `ZoneIntent.hvac_action`."""
    t0 = 1_764_288_000
    mode = cc.EffectiveModeSnapshot(
        configured_mode=cc.SystemMode.SLIM,
        effective_mode=cc.SystemMode.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=cc.ReasonCode.EPEX_CHARGING,
    )
    ac = cc.OfficeAcIntent(cc.OfficeMode.OFF, "off", None, "quiet")

    def _make_intent(*, cv: bool, dhw: bool) -> cc.ControlIntent:
        return cc.ControlIntent(
            generated_utc=t0,
            mode=mode,
            cv_run_requested=cv,
            t_sup_target_c=30 if cv else None,
            dhw_run_requested=dhw,
            dhw_force_pulse=False,
            dhw_target_temp_c=52 if dhw else None,
            legionella_heater_requested=False,
            buffer_harvesting_allowed=not dhw,
            summer_exercise_requested=False,
            zone_intents={},
            office_ac_intent=ac,
        )

    assert _make_intent(cv=True, dhw=False).cv_run_requested is True
    assert _make_intent(cv=False, dhw=True).dhw_run_requested is True
    assert _make_intent(cv=False, dhw=False).cv_run_requested is False
    with pytest.raises(ValueError, match="Room XOR Tank"):
        _make_intent(cv=True, dhw=True)

    # ZoneIntent.hvac_action covers off / idle / preheating / heating.
    z_off = cc.ZoneIntent(
        zone_key=cc.ZoneKey.WK,
        kind=cc.ValveIntentKind.OFF,
        valve_open=False,
        t_set_display_c=None,
        t_set_internal_c=None,
        reason=cc.ReasonCode.SUMMER,
    )
    z_idle = cc.ZoneIntent(
        zone_key=cc.ZoneKey.WK,
        kind=cc.ValveIntentKind.OFF,
        valve_open=False,
        t_set_display_c=19.5,
        t_set_internal_c=19.5,
        reason=cc.ReasonCode.ON_TARGET,
    )
    z_pre = cc.ZoneIntent(
        zone_key=cc.ZoneKey.WK,
        kind=cc.ValveIntentKind.PREHEAT_EPEX,
        valve_open=True,
        t_set_display_c=19.5,
        t_set_internal_c=20.0,
        reason=cc.ReasonCode.EPEX_CHARGING,
    )
    z_heat = cc.ZoneIntent(
        zone_key=cc.ZoneKey.WK,
        kind=cc.ValveIntentKind.PRIMARY_DEMAND,
        valve_open=True,
        t_set_display_c=19.5,
        t_set_internal_c=19.5,
        reason=cc.ReasonCode.PRIMARY_DEMAND,
    )
    assert z_off.hvac_action == "off"
    assert z_idle.hvac_action == "idle"
    assert z_pre.hvac_action == "preheating"
    assert z_heat.hvac_action == "heating"


# ============================================================================
# 5. UserPlannerOptions.from_options (M6 Bathroom Propagation & No Dual-SoT)
# ============================================================================


def test_user_planner_options_from_options_m6_and_ignores_dual_sot() -> None:
    """Verifies M6 bathroom delta propagation and absence of dual-SoT fields."""
    opt_fields = {f.name for f in fields(cc.UserPlannerOptions)}
    assert "comfort_value_ct_per_c2h" not in opt_fields
    assert "auto_calibrate" not in opt_fields
    assert "dhw_control_strategy" not in opt_fields
    assert "flow_cap_enabled" not in opt_fields

    defaults = state_codec.decode_planner_options(None)
    assert defaults.optimization_goal is cc.OptimizationGoal.EPEX
    assert set(defaults.zone_profiles.keys()) == set(cc.CANONICAL_ZONE_KEYS)
    assert defaults.zone_profiles[cc.ZoneKey.WK].use_workday is False
    assert defaults.zone_profiles[cc.ZoneKey.KANTOOR].use_workday is True
    assert defaults.zone_profiles[cc.ZoneKey.WERKKAMER_1E].use_workday is True
    assert defaults.zone_profiles[cc.ZoneKey.BADKAMER].bathroom_bonus_enabled is True
    assert defaults.zone_profiles[
        cc.ZoneKey.BADKAMER
    ].bathroom_bonus_delta_c == pytest.approx(1.5)
    assert defaults.zone_profiles[
        cc.ZoneKey.BADKAMER_BOVEN
    ].bathroom_bonus_delta_c == pytest.approx(1.5)
    assert defaults.zone_profiles[cc.ZoneKey.SLAAPKAMER].has_schedule is False
    assert defaults.zone_profiles[cc.ZoneKey.WK].has_schedule is True

    # M6: bathroom_bonus_delta_c propagates to BOTH bathrooms; dual-SoT keys ignored.
    custom = state_codec.decode_planner_options(
        {
            "comfort_value_ct_per_c2h": 85.0,
            "auto_calibrate": False,
            const.CONF_BATHROOM_BONUS_DELTA_C: 2.2,
            const.CONF_SUMMER_ENTER_C: 16.5,
            "t_sup_min_c": 18,  # clamped to >= 20
            "t_sup_max_c": 19,  # clamped to >= t_sup_min_c (20)
            "eeprom_daily_cap": 0,  # clamped to >= 1
            "zone_settings": {
                "wk": {"comfort_temp_c": 20.0},
                "badkamer": {"bathroom_bonus_enabled": False},
                "badkamer_boven": {"bathroom_bonus_delta_c": 2.6},
                "werkkamer_1e": {
                    "preheat_rate_c_per_h": 0.55,
                    "preheat_dead_time_min": 45,
                },
                "slaapkamer": {"preheat_rate_c_per_h": -1.0},  # falls back to 0.45
            },
        }
    )
    assert custom.bathroom_bonus_delta_c == pytest.approx(2.2)
    assert custom.zone_profiles[
        cc.ZoneKey.BADKAMER
    ].bathroom_bonus_delta_c == pytest.approx(2.2)
    assert custom.zone_profiles[cc.ZoneKey.BADKAMER].bathroom_bonus_enabled is False
    assert custom.zone_profiles[
        cc.ZoneKey.BADKAMER_BOVEN
    ].bathroom_bonus_delta_c == pytest.approx(2.6)
    assert custom.zone_profiles[cc.ZoneKey.WK].bathroom_bonus_delta_c == pytest.approx(
        1.5
    )
    assert custom.zone_profiles[cc.ZoneKey.WK].comfort_temp_c == pytest.approx(20.0)
    assert custom.zone_profiles[
        cc.ZoneKey.WERKKAMER_1E
    ].preheat_rate_c_per_h == pytest.approx(0.55)
    assert custom.zone_profiles[cc.ZoneKey.WERKKAMER_1E].preheat_dead_time_min == 45
    assert custom.zone_profiles[
        cc.ZoneKey.SLAAPKAMER
    ].preheat_rate_c_per_h == pytest.approx(0.45)
    assert custom.t_sup_min_c == 20
    assert custom.t_sup_max_c == 20
    assert custom.eeprom_daily_cap == 1
    assert custom.summer_enter_72h_c == pytest.approx(16.5)

    # Strict JSON export works cleanly without NaN.
    json.dumps(custom.to_dict(), allow_nan=False)

    # `optimization_goal` hydration: valid `"kwh"` -> KWH, invalid -> EPEX fallback.
    kwh_opts = state_codec.decode_planner_options({"optimization_goal": "kwh"})
    assert kwh_opts.optimization_goal is cc.OptimizationGoal.KWH
    epex_opts = state_codec.decode_planner_options({"optimization_goal": "epex"})
    assert epex_opts.optimization_goal is cc.OptimizationGoal.EPEX
    invalid_opts = state_codec.decode_planner_options(
        {"optimization_goal": "unknown_goal"}
    )
    assert invalid_opts.optimization_goal is cc.OptimizationGoal.EPEX


# ============================================================================
# 6. 5-Part RuntimePersistenceState Round-Trip, NaN/Inf & Fail-Safe active_control
# ============================================================================


def test_runtime_persistence_5part_roundtrip_nan_sanitization_and_failsafe() -> None:
    """Verify atomic runtime store round-trip, NaN/Inf guards, & fail-safe off."""
    rt_default = cc.RuntimePersistenceState()
    assert rt_default.active_control is False
    assert rt_default.mode.system_mode is cc.SystemMode.SLIM
    assert rt_default.execution.fsm_state is cc.ExecutionState.IDLE_OFF

    samples = _sample_all_dataclasses()
    rt_orig = next(s for s in samples if isinstance(s, cc.RuntimePersistenceState))
    raw_json = json.dumps(rt_orig.to_dict(), allow_nan=False)
    rt_restored = state_codec.decode_runtime_state(json.loads(raw_json))
    assert rt_restored == rt_orig
    assert rt_restored.active_control is True
    assert len(rt_restored.overrides.zone_overrides) == 3
    assert (
        rt_restored.mode.manual_summer_exit_utc == rt_orig.mode.manual_summer_exit_utc
    )
    assert rt_restored.mode.manual_summer_exit_utc is not None
    assert (
        rt_restored.overrides.mhi_last_sent_cmd == rt_orig.overrides.mhi_last_sent_cmd
    )
    assert rt_restored.overrides.mhi_last_sent_cmd is not None
    assert rt_restored.forecast_cache is not None
    assert len(rt_restored.forecast_cache.weather_anchors) == 1

    # Legacy `"basis"` mode & removed `previous_heating_mode` hydrate safely.
    legacy_basis = state_codec.decode_runtime_state(
        {
            "active_control": True,
            "mode": {
                "system_mode": "basis",
                "previous_non_away_mode": "basis",
                "previous_heating_mode": "basis",
            },
        }
    )
    assert legacy_basis.active_control is True
    assert legacy_basis.mode.system_mode is cc.SystemMode.SLIM
    assert legacy_basis.mode.previous_non_away_mode is cc.SystemMode.SLIM

    # Removed DHW watchdog keys are gracefully ignored on hydration.
    legacy_dhw = state_codec.decode_runtime_state(
        {
            "active_control": True,
            "dhw": {
                "saved_dhw_target_c": 52.0,
                "last_dhw_completed_utc": 1_764_200_000,
                "last_legionella_60c_utc": 1_764_100_000,
                "legionella_owned_by_bb": True,
                "legionella_above_60c_s": 180,
                "legionella_session_latched": True,
                "dhw_hot_streak_s": 240,
                "sonoff_started_utc": 1_764_280_000,
                "sonoff_run_elapsed_s": 5400,
                "legionella_watchdog_fault": True,
                "legionella_lockout_until_utc": 1_764_323_200,
            },
        }
    )
    assert legacy_dhw.active_control is True
    assert legacy_dhw.dhw == cc.DhwRuntimeState(
        saved_dhw_target_c=52.0,
        last_dhw_completed_utc=1_764_200_000,
        last_legionella_60c_utc=1_764_100_000,
        legionella_owned_by_bb=True,
        legionella_above_60c_s=180,
        legionella_session_latched=True,
        dhw_hot_streak_s=240,
    )

    # NaN / Inf in memory sanitizes to strict JSON (`None`) and hydrates cleanly.
    rt_nonfinite = cc.RuntimePersistenceState(
        active_control=True,
        mode=cc.ModeState(
            comfort_value_ct_per_c2h=float("nan"),
            t_out_72h_ring=((1000, 6.5), (1900, float("inf")), (2800, float("-inf"))),
        ),
        kpi=cc.KpiState(
            today=cc.KpiDayRecord(
                day_local="2026-11-28",
                epex_weighted_num=float("nan"),
                starts_today=3,
            ),
            last_valid_epex_weighted_ct_kwh=float("inf"),
        ),
    )
    sanitized_dict = rt_nonfinite.to_dict()
    sanitized_json = json.dumps(sanitized_dict, allow_nan=False)
    rt_clean = state_codec.decode_runtime_state(json.loads(sanitized_json))
    assert rt_clean.active_control is True
    assert rt_clean.mode.comfort_value_ct_per_c2h == pytest.approx(25.0)
    assert rt_clean.mode.t_out_72h_ring == ((1000, 6.5),)
    assert rt_clean.kpi.today.epex_weighted_num == pytest.approx(0.0)
    assert rt_clean.kpi.today.starts_today == 3
    assert rt_clean.kpi.last_valid_epex_weighted_ct_kwh is None

    # Fail-safe invariant: empty, None, or non-bool active_control ALWAYS becomes False.
    for bad_raw in (
        None,
        {},
        {"active_control": "true"},
        {"active_control": 1},
        {"active_control": None},
    ):
        assert state_codec.decode_runtime_state(bad_raw).active_control is False

    corrupt = state_codec.decode_runtime_state(
        {
            "active_control": "not_a_bool",
            "mode": {
                "system_mode": "invalid_mode",
                "comfort_value_ct_per_c2h": float("nan"),
                "t_out_72h_ring": [["bad", 5.0], [100, float("inf")], [200, 8.5]],
            },
            "overrides": {
                "zone_overrides": [{"bad": "entry"}],
                "mhi_last_sent_cmd": {"hvac_mode": "cool"},
            },
            "dhw": {"dhw_hot_streak_s": -99},
            "execution": {
                "fsm_state": "invalid_state",
                "eeprom_write_timestamps_24h": ["bad", 1234, True],
            },
            "kpi": {
                "today": {"starts_today": -4},
                "history_7d": [{"day_local": f"2026-11-{d:02d}"} for d in range(1, 12)],
            },
        }
    )
    assert corrupt.active_control is False
    assert corrupt.mode.system_mode is cc.SystemMode.SLIM
    assert corrupt.mode.comfort_value_ct_per_c2h == pytest.approx(25.0)
    assert corrupt.mode.t_out_72h_ring == ((200, 8.5),)
    assert corrupt.overrides.zone_overrides == ()
    assert corrupt.overrides.mhi_last_sent_cmd is None
    assert corrupt.dhw.dhw_hot_streak_s == 0
    assert corrupt.execution.fsm_state is cc.ExecutionState.IDLE_OFF
    assert corrupt.execution.eeprom_write_timestamps_24h == (1234,)
    assert corrupt.kpi.today.starts_today == 0
    assert len(corrupt.kpi.history_7d) == 7
    assert corrupt.kpi.history_7d[0].day_local == "2026-11-05"


def _assert_field_parity(
    orig: Any, decoded: Any, *, baseline: Any | None = None
) -> None:
    """Assert every dataclass field is non-default on `orig` and matches `decoded`."""
    cls = type(orig)
    assert type(decoded) is cls
    for f in fields(cls):
        orig_val, dec_val = getattr(orig, f.name), getattr(decoded, f.name)
        assert dec_val == orig_val, (
            f"{cls.__name__}.{f.name}: {dec_val!r} != {orig_val!r}"
        )
        if not f.init:
            continue
        if baseline is not None and f.name != "zone_key":
            assert orig_val != getattr(baseline, f.name), (
                f"{cls.__name__}.{f.name} equals baseline"
            )
        if f.default is not MISSING:
            assert orig_val != f.default, f"{cls.__name__}.{f.name} equals default"
        elif f.default_factory is not MISSING:
            assert orig_val != f.default_factory(), (
                f"{cls.__name__}.{f.name} equals default_factory"
            )


def test_state_codec_field_parity_roundtrip() -> None:
    """Ensure every persisted/decoded dataclass field survives JSON round-trip."""
    t0 = 1_764_288_000
    weekly = cc.WeeklySchedule(days={0: (cc.TimeBlock(420, 1320),)})
    anchor = cc.WeatherAnchor(t0, 5.4, 3.2, 82.0, "forecast", 0.4, "partlycloudy")
    cache = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh={t0: 0.0642, t0 + 900: 0.059},
        epex_resolution="hour_expanded",
        epex_fetched_utc=t0 - 600,
        weather_anchors=(anchor,),
        weather_fetched_utc=t0 - 300,
        solar_wh_by_ts={t0: 325.0},
        solar_period_s=900,
        solar_fetched_utc=t0 - 240,
        schedules_by_entity={"schedule.woonkamer": weekly},
    )
    mhi_cmd = cc.MhiAcCommand("heat", 20.5, "low", "lowest")
    overrides = (
        cc.ManualTempOverride(cc.ZoneKey.WK, 21.0, t0, t0 + 3600),
        cc.BoostOverride(cc.ZoneKey.WERKKAMER_1E, 20.5, t0 + 60, t0 + 7200),
        cc.ManualOffOverride(cc.ZoneKey.LOGEERKAMER, t0 + 120, t0 + 10_800),
    )
    kpi_day = cc.KpiDayRecord(
        day_local="2026-11-28",
        epex_weighted_num=14.8,
        epex_weighted_den=2.0,
        epex_price_sum_ct=44.8,
        epex_price_count=4,
        starts_today=2,
        comfort_hits_by_zone={cc.ZoneKey.WK: 47, cc.ZoneKey.KANTOOR: 15},
        comfort_total_by_zone={cc.ZoneKey.WK: 48, cc.ZoneKey.KANTOOR: 16},
    )
    kpi_prev = replace(kpi_day, day_local="2026-11-27", starts_today=1)
    rt = cc.RuntimePersistenceState(
        active_control=True,
        mode=cc.ModeState(
            system_mode=cc.SystemMode.AFWEZIG,
            previous_non_away_mode=cc.SystemMode.ZOMER,
            manual_summer_lock=True,
            manual_summer_exit_utc=t0 - 1200,
            comfort_value_ct_per_c2h=42.5,
            away_started_utc=t0 - 86_400,
            vacation_return_utc=t0 + 172_800,
            guests_active=True,
            guests_until_utc=t0 + 86_400,
            t_out_72h_ring=((t0 - 900, 7.4), (t0, 6.8)),
        ),
        overrides=cc.OverrideState(overrides, t0 + 7200, mhi_cmd, "medium"),
        dhw=cc.DhwRuntimeState(
            saved_dhw_target_c=53.5,
            last_dhw_completed_utc=t0 - 43_200,
            last_legionella_60c_utc=t0 - 172_800,
            legionella_owned_by_bb=True,
            legionella_above_60c_s=420,
            legionella_session_latched=True,
            dhw_hot_streak_s=360,
        ),
        execution=cc.ExecutionPersistenceState(
            fsm_state=cc.ExecutionState.CV_RUNNING,
            wp_currently_running=True,
            run_started_utc=t0 - 1800,
            run_stopped_utc=t0 - 7200,
            harvest_started_utc=t0 - 5400,
            defrost_ended_utc=t0 - 3600,
            last_z1_write_utc=t0 - 900,
            last_z1_target_c=31,
            last_summer_exercise_utc=t0 - 604_800,
            eeprom_write_timestamps_24h=(t0 - 14_400, t0 - 900),
        ),
        forecast_cache=cache,
        kpi=cc.KpiState(kpi_day, (kpi_prev,), 7.4, 1024, t0 - 900, t0),
    )
    rt_dec = state_codec.decode_runtime_state(
        json.loads(json.dumps(cc.to_jsonable(rt), allow_nan=False))
    )
    cache_dec = state_codec.decode_forecast_cache(
        json.loads(json.dumps(cc.to_jsonable(cache), allow_nan=False))
    )
    assert cache_dec is not None
    assert rt_dec.forecast_cache is not None
    for orig_obj, dec_obj in (
        (rt, rt_dec),
        (rt.mode, rt_dec.mode),
        (rt.overrides, rt_dec.overrides),
        (mhi_cmd, rt_dec.overrides.mhi_last_sent_cmd),
        (rt.dhw, rt_dec.dhw),
        (rt.execution, rt_dec.execution),
        (cache, cache_dec),
        (cache, rt_dec.forecast_cache),
        (anchor, cache_dec.weather_anchors[0]),
        (rt.kpi, rt_dec.kpi),
        (kpi_day, rt_dec.kpi.today),
        (kpi_prev, rt_dec.kpi.history_7d[0]),
        *zip(overrides, rt_dec.overrides.zone_overrides, strict=True),
    ):
        _assert_field_parity(orig_obj, dec_obj)

    wk_base = cc.default_zone_profiles()[cc.ZoneKey.WK]
    profiles = {
        **cc.default_zone_profiles(),
        cc.ZoneKey.WK: cc.ZoneProfile(
            zone_key=cc.ZoneKey.WK,
            comfort_temp_c=20.5,
            inactive_temp_c=18.0,
            away_temp_c=16.0,
            schedule_entity_id="schedule.custom_wk",
            use_workday=True,
            bathroom_bonus_enabled=True,
            bathroom_bonus_delta_c=2.4,
            guests_temp_c=20.2,
            preheat_rate_c_per_h=0.65,
            preheat_dead_time_min=45,
            weekly_schedule=weekly,
        ),
    }
    opts = cc.UserPlannerOptions(
        optimization_goal=cc.OptimizationGoal.KWH,
        bathroom_bonus_delta_c=2.1,
        solo_upper_deficit_c=0.9,
        summer_enter_72h_c=17.5,
        summer_exit_72h_c=12.5,
        summer_exit_wk_deficit_c=1.1,
        eeprom_min_interval_s=1200,
        eeprom_daily_cap=55,
        dhw_base_target_c=50.5,
        dhw_guest_target_c=58.0,
        legionella_cutoff_c=63.5,
        watchdog_fallback_t_sup_c=29,
        t_sup_min_c=25,
        t_sup_max_c=36,
        max_surface_temp_c=26.5,
        min_run_s=4500,
        min_off_s=1500,
        zone_profiles=profiles,
    )
    opts_dec = state_codec.decode_planner_options(
        json.loads(json.dumps(cc.to_jsonable(opts), allow_nan=False))
    )
    _assert_field_parity(opts, opts_dec)
    _assert_field_parity(
        profiles[cc.ZoneKey.WK], opts_dec.zone_profiles[cc.ZoneKey.WK], baseline=wk_base
    )


# ============================================================================
# 7. CoordinatorSnapshot, Manifest/Const, HouseConfig & Architectural Safety
# ============================================================================


def test_coordinator_snapshot_defaults_and_immutability() -> None:
    """Verifies `ha_bridge.snapshot.CoordinatorSnapshot` defaults & immutability."""
    t0 = 1_764_288_000
    mode = cc.EffectiveModeSnapshot(
        configured_mode=cc.SystemMode.SLIM,
        effective_mode=cc.SystemMode.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=cc.ReasonCode.EPEX_CHARGING,
    )
    minimal = bridge_snapshot.CoordinatorSnapshot(
        wk=_make_zone_snapshot("wk", t0),
        kt=_make_zone_snapshot("kantoor", t0),
        mode=mode,
    )
    assert minimal.active_control is False
    assert minimal.forecast_quality is None
    assert minimal.auto_calibrate_enabled is True
    assert minimal.comfort_value_ct_per_c2h == pytest.approx(25.0)
    assert minimal.day_plan is None
    assert minimal.dhw_active is False
    assert minimal.legionella_active is False
    assert minimal.zone_live_states == {}

    samples = _sample_all_dataclasses()
    day_plan = next(s for s in samples if isinstance(s, cc.DayPlan))
    battery = next(s for s in samples if isinstance(s, cc.BatteryChargeTelemetry))
    dhw_plan = next(s for s in samples if isinstance(s, cc.DhwPlan))
    leg_plan = next(s for s in samples if isinstance(s, cc.LegionellaPlan))
    ctrl_intent = next(s for s in samples if isinstance(s, cc.ControlIntent))
    step_plan = next(s for s in samples if isinstance(s, cc.ActuatorStepPlan))
    kpi_snap = next(s for s in samples if isinstance(s, cc.KpiSnapshot))
    live_zone = next(s for s in samples if isinstance(s, cc.ZoneLiveState))

    full = bridge_snapshot.CoordinatorSnapshot(
        wk=_make_zone_snapshot("wk", t0),
        kt=_make_zone_snapshot("kantoor", t0),
        mode=mode,
        day_plan=day_plan,
        battery_charge=battery,
        dhw_plan=dhw_plan,
        legionella_plan=leg_plan,
        control_intent=ctrl_intent,
        step_plan=step_plan,
        kpi=kpi_snap,
        active_override_zones=(cc.ZoneKey.WK,),
        heartbeat_utc=t0,
        status_summary_nl="Slim laden",
        dhw_active=True,
        legionella_active=False,
        zone_live_states={cc.ZoneKey.WK: live_zone},
    )
    assert hasattr(bridge_snapshot.CoordinatorSnapshot, "__slots__")
    assert not hasattr(full, "__dict__")
    assert full.day_plan is not None
    assert full.day_plan.current_slot is not None
    assert full.control_intent is not None
    assert full.step_plan is not None
    assert full.dhw_active is True
    assert cc.ZoneKey.WK in full.zone_live_states
    json.dumps(cc.to_jsonable(full), allow_nan=False)

    with pytest.raises(FrozenInstanceError):
        minimal.active_control = True  # type: ignore[misc]


def test_const_manifest_house_config_and_architectural_safety(tmp_path: Path) -> None:
    """Verifies v0.3.0 manifest, v0.1.4 house_config compat, safety & AST."""
    repo_root = Path(__file__).resolve().parents[1]
    manifest = json.loads(
        (repo_root / "custom_components" / "betonbatterij" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert const.VERSION == "0.3.0"
    assert manifest["version"] == "0.3.0"
    assert manifest["requirements"] == []
    assert manifest["domain"] == const.DOMAIN
    assert const.RUNTIME_STORE_KEY == "betonbatterij.runtime_state"
    assert const.RUNTIME_STORE_VERSION == 2
    assert tuple(str(z) for z in cc.CANONICAL_ZONE_KEYS) == const.CANONICAL_ZONE_KEYS
    assert cc.compute_next_2300_local_utc is time_utils.compute_next_2300_local_utc

    # v0.1.4 house_config backward-compatibility & bounds validation.
    v014_path = tmp_path / "v014.json"
    v014_path.write_text(
        json.dumps(
            {
                "entities": {"buf_top_temp": "sensor.custom_buf_top"},
                "room_sensors": {"werkkamer_1e": "sensor.custom_wk1e_temp"},
            }
        ),
        encoding="utf-8",
    )
    entities, rooms = house_config.load_house_config(v014_path)
    assert entities.buf_top_temp == "sensor.custom_buf_top"
    assert entities.sonoff_dhw_heater_switch == "switch.sww_extern_element"
    assert entities.sonoff_dhw_power_w == "sensor.sww_extern_element_vermogen"
    assert entities.dhw_top_temp == "sensor.sww_boiler_boven_temperatuur"
    assert rooms["werkkamer_1e"].resolution_c == pytest.approx(0.1)

    for bad_payload in (
        {"entities": {"pv_forecast_peak_kwp": 0.0}},
        {"entities": {"pv_forecast_tilt_deg": 95.0}},
        {"room_sensors": {"wk": {"resolution_c": 0.0}}},
    ):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError, match=r"Expected .* got "):
            house_config.load_house_config(bad_file)

    # Freeze-protection invariant: heatpump_state must NEVER exist on config/actuators.
    entity_fields = {f.name for f in fields(house_config.HouseEntityConfig)}
    desired_fields = {f.name for f in fields(cc.DesiredActuatorState)}
    step_fields = {f.name for f in fields(cc.ActuatorStepPlan)}
    assert all(
        "heatpump_state" not in n for n in entity_fields | desired_fields | step_fields
    )
    assert all(not n.startswith("schedule_") for n in entity_fields)
