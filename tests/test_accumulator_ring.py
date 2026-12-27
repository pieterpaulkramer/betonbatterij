"""Unit tests for WindowAccumulatorCore, cooling parity, ClockJumpGuard & SQLite DB."""

from __future__ import annotations

import contextlib
import logging
import math
import sqlite3
from pathlib import Path

import pytest

from custom_components.betonbatterij.const import (
    DEFAULT_FLOW_RATES_L_MIN,
    DT_STEP_S,
    FLAG_FLOOR_COOL,
    FLAG_PV_FALLBACK,
    FLAG_SUMMER,
    FLAG_VALID_KT,
    FLAG_VALID_WK,
    FLAG_Z1_OFF_HARVEST,
    RINGBUFFER_ALL_COLS,
    RINGBUFFER_FLOAT_COLS,
    RINGBUFFER_ROWS,
    TELEMETRY_DB_FILENAME,
    TELEMETRY_DB_TABLE,
    TELEMETRY_RETENTION_DAYS,
)
from custom_components.betonbatterij.domain.planner.forecast_bridge import (
    convert_wind_speed_to_ms,
)
from custom_components.betonbatterij.domain.twin.engine import DigitalTwinEngine
from custom_components.betonbatterij.ha_bridge.clock import ClockJumpGuard
from custom_components.betonbatterij.house_config import (
    HOUSE_ENTITIES,
    ROOM_SENSORS,
    HouseEntityConfig,
)
from custom_components.betonbatterij.telemetry import telemetry_db as telemetry_db_mod
from custom_components.betonbatterij.telemetry.accumulator_core import (
    HydraulicPowerAccumulator,
    StepSignalAccumulator,
    WaxValveTracker,
    WindowAccumulatorCore,
    convert_power_to_w,
    is_wp_floor_cooling_active,
    is_wp_summer_mode,
)
from custom_components.betonbatterij.telemetry.telemetry_db import (
    HATelemetryStore,
    TelemetryDatabase,
    TelemetryStats,
    TelemetryStorageError,
)
from tests.conftest import FakeHass, make_ringbuffer_row


def test_ac_power_step_exact_600w() -> None:
    """Attic AC modulates from 1200 W to 200 W at t=120 s -> exact 600 W mean."""
    acc = StepSignalAccumulator(initial_value=1200.0, t_mono=0.0, is_valid=True)
    acc.update(200.0, t_mono=120.0, is_valid=True)
    mean_w, coverage = acc.close_window(t_mono=300.0, window_dt=300.0)

    assert mean_w is not None
    assert math.isclose(mean_w, 600.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(coverage, 1.0, rel_tol=0.0, abs_tol=1e-12)

    mean_w_next, cov_next = acc.close_window(t_mono=600.0, window_dt=300.0)
    assert mean_w_next is not None
    assert math.isclose(mean_w_next, 200.0, abs_tol=1e-12)
    assert math.isclose(cov_next, 1.0, abs_tol=1e-12)


def test_step_accumulator_unavailable_gap_pauses_valid_dt() -> None:
    """Unavailable intervals reduce valid coverage without corrupting mean."""
    acc = StepSignalAccumulator(initial_value=1000.0, t_mono=0.0, is_valid=True)
    acc.update(None, t_mono=90.0, is_valid=False)
    acc.update(500.0, t_mono=240.0, is_valid=True)
    mean_val, coverage = acc.close_window(t_mono=300.0, window_dt=300.0)

    assert mean_val is not None
    assert math.isclose(mean_val, 800.0, abs_tol=1e-12)
    assert math.isclose(coverage, 0.50, abs_tol=1e-12)


def test_heishamon_late_spike_immunized() -> None:
    """HeishaMon outlet jump +0.25 °C at t=295 s integrates true time-weighted power."""
    hyd = HydraulicPowerAccumulator(t_mono=0.0)
    hyd.update_threeway_valve("Room", t_mono=0.0)
    hyd.update_flow(15.2, t_mono=0.0)
    hyd.update_inlet_temp(27.00, t_mono=0.0)
    hyd.update_outlet_temp(30.00, t_mono=0.0)
    hyd.update_buffer_top(29.40)
    hyd.update_buffer_bot(27.80)

    hyd.update_outlet_temp(30.25, t_mono=295.0)
    hyd.update_buffer_top(29.85)
    hyd.update_buffer_bot(28.10)

    res = hyd.close_window(t_mono=300.0, window_dt=300.0)

    naive_snapshot_w = 69.73 * 15.2 * (30.25 - 27.00)
    expected_true_w = (295.0 * (69.73 * 15.2 * 3.00) + 5.0 * naive_snapshot_w) / 300.0

    assert math.isclose(res.p_prim_th_w, expected_true_w, abs_tol=1e-9)
    assert math.isclose(res.p_prim_th_w, 3184.1, abs_tol=0.05)
    assert math.isclose(naive_snapshot_w - res.p_prim_th_w, 260.6, abs_tol=0.1)
    assert math.isclose(res.coverage, 1.0, abs_tol=1e-12)

    assert math.isclose(res.t_buf_top_start_c, 29.40, abs_tol=1e-9)
    assert math.isclose(res.t_buf_top_end_c, 29.85, abs_tol=1e-9)
    assert math.isclose(res.t_buf_bot_start_c, 27.80, abs_tol=1e-9)
    assert math.isclose(res.t_buf_bot_end_c, 28.10, abs_tol=1e-9)

    hyd.update_buffer_top(30.10)
    res2 = hyd.close_window(t_mono=600.0, window_dt=300.0)
    assert math.isclose(res2.t_buf_top_start_c, 29.85, abs_tol=1e-9)
    assert math.isclose(res2.t_buf_top_end_c, 30.10, abs_tol=1e-9)


def test_hydraulic_accumulator_defrost_negative_and_dhw_tank_gate() -> None:
    """Negative defrost thermal flow integrates cleanly; Tank mode gates Room heat."""
    hyd = HydraulicPowerAccumulator(t_mono=0.0)
    hyd.update_threeway_valve("Room", t_mono=0.0)
    hyd.update_flow(20.0, t_mono=0.0)
    hyd.update_inlet_temp(28.0, t_mono=0.0)
    hyd.update_outlet_temp(24.0, t_mono=0.0)

    hyd.update_threeway_valve("Tank", t_mono=150.0)
    hyd.update_outlet_temp(48.0, t_mono=150.0)
    hyd.update_inlet_temp(43.0, t_mono=150.0)

    res = hyd.close_window(t_mono=300.0, window_dt=300.0)
    expected_room_w = (150.0 * (69.73 * 20.0 * -4.0) + 150.0 * 0.0) / 300.0
    assert res.p_prim_th_w < 0.0
    assert math.isclose(res.p_prim_th_w, expected_room_w, abs_tol=1e-9)
    assert math.isclose(res.dhw_duty, 0.5, abs_tol=1e-9)


def test_wax_valve_close_and_mid_stroke_reversals() -> None:
    """Wax valve (228 s) close & mid-stroke reversals match continuous integration."""
    valve = WaxValveTracker(
        initial_on=True,
        t_mono=0.0,
        open_time_s=228.0,
        close_time_s=228.0,
        has_state=True,
    )
    valve.set_switch(is_on=False, t_mono=60.0)
    u_eff = valve.close_window(t_mono=300.0, window_dt=300.0)

    assert math.isclose(u_eff, 0.580, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(valve.position, 0.0, abs_tol=1e-12)

    valve2 = WaxValveTracker(
        initial_on=False,
        t_mono=0.0,
        open_time_s=228.0,
        close_time_s=228.0,
        has_state=True,
    )
    valve2.set_switch(is_on=True, t_mono=0.0)
    valve2.set_switch(is_on=False, t_mono=114.0)
    assert math.isclose(valve2.position, 0.5, abs_tol=1e-12)
    valve2.set_switch(is_on=True, t_mono=171.0)
    assert math.isclose(valve2.position, 0.25, abs_tol=1e-12)
    u_eff_rev = valve2.close_window(t_mono=300.0, window_dt=300.0)

    dt_ref = 0.001
    pos_ref = 0.0
    area_ref = 0.0
    for i in range(int(300.0 / dt_ref)):
        t = i * dt_ref
        target_on = (t < 114.0) or (t >= 171.0)
        pos_next = (
            min(1.0, pos_ref + dt_ref / 228.0)
            if target_on
            else max(0.0, pos_ref - dt_ref / 228.0)
        )
        area_ref += 0.5 * (pos_ref + pos_next) * dt_ref
        pos_ref = pos_next

    assert math.isclose(u_eff_rev, area_ref / 300.0, abs_tol=1e-6)


@pytest.mark.parametrize(
    ("raw_val", "unit", "default_unit", "expected_w"),
    [
        pytest.param(1.5, None, "kW", 1500.0, id="smart_meter_default_kw"),
        pytest.param(1.5, "kW", "W", 1500.0, id="explicit_kw"),
        pytest.param(450.0, "W", "kW", 450.0, id="explicit_w_override"),
    ],
)
def test_power_unit_conversions(
    raw_val: float, unit: str | None, default_unit: str, expected_w: float
) -> None:
    """Power unit conversion normalizes kW/W into watts."""
    assert math.isclose(
        convert_power_to_w(raw_val, unit, default_unit), expected_w, abs_tol=1e-9
    )


@pytest.mark.parametrize(
    ("raw_speed", "unit", "expected_ms"),
    [
        pytest.param(18.0, "km/h", 5.0, id="kmh"),
        pytest.param(10.0, "mph", 4.4704, id="mph"),
        pytest.param(10.0, "kn", 5.14444, id="knots"),
        pytest.param(4.2, "m/s", 4.2, id="ms"),
    ],
)
def test_wind_speed_unit_conversions(
    raw_speed: float, unit: str, expected_ms: float
) -> None:
    """Wind speed unit conversion normalizes km/h, mph, knots, & m/s."""
    assert math.isclose(
        convert_wind_speed_to_ms(raw_speed, unit), expected_ms, abs_tol=1e-9
    )


def test_window_accumulator_core_schema_smart_meter_valves_and_zha_staleness() -> None:
    """WindowAccumulatorCore emits 60-col row, smart-meter net W, valves & staleness."""
    core = WindowAccumulatorCore(t_mono=0.0)
    t0_utc = 1_763_670_000.0

    core.ingest_state(
        HOUSE_ENTITIES.p1_power_consumed_kw,
        "1.85",
        {"unit_of_measurement": "kW"},
        t_mono=0.0,
        is_initial_seed=True,
    )
    core.ingest_state(
        HOUSE_ENTITIES.p1_power_produced_kw,
        "0.35",
        {"unit_of_measurement": "kW"},
        t_mono=0.0,
        is_initial_seed=True,
    )
    core.ingest_state(
        HOUSE_ENTITIES.weather_entity,
        "cloudy",
        {
            "temperature": 7.2,
            "humidity": None,
            "wind_speed": 18.0,
            "wind_speed_unit": "km/h",
        },
        t_mono=0.0,
        is_initial_seed=True,
    )
    core.ingest_state(
        HOUSE_ENTITIES.outdoor_humidity_dak,
        "84.5",
        {"unit_of_measurement": "%"},
        t_mono=0.0,
        is_initial_seed=True,
    )
    core.ingest_state(
        HOUSE_ENTITIES.valve_slaapkamer_voor,
        "on",
        {},
        t_mono=0.0,
        is_initial_seed=True,
    )
    core.ingest_state(
        HOUSE_ENTITIES.valve_slaapkamer_achter,
        "off",
        {},
        t_mono=0.0,
        is_initial_seed=True,
    )

    wk_cfg = ROOM_SENSORS["wk"]
    core.ingest_state(
        wk_cfg.temp_entity_id,
        "20.15",
        {},
        t_mono=0.0,
        last_changed_utc=t0_utc - 10_000.0,
        last_reported_utc=t0_utc - 10_000.0,
        is_initial_seed=True,
    )
    assert wk_cfg.humidity_entity_id is not None
    core.ingest_state(
        wk_cfg.humidity_entity_id,
        "49.2",
        {},
        t_mono=100.0,
        last_changed_utc=t0_utc + 100.0,
        last_reported_utc=t0_utc + 100.0,
        is_initial_seed=False,
    )

    kt_cfg = ROOM_SENSORS["kantoor"]
    core.ingest_state(
        kt_cfg.temp_entity_id,
        "18.40",
        {},
        t_mono=0.0,
        last_changed_utc=t0_utc - 9000.0,
        last_reported_utc=t0_utc - 9000.0,
        is_initial_seed=True,
    )
    assert kt_cfg.humidity_entity_id is not None
    core.ingest_state(
        kt_cfg.humidity_entity_id,
        "52.0",
        {},
        t_mono=0.0,
        last_changed_utc=t0_utc - 8000.0,
        last_reported_utc=t0_utc - 8000.0,
        is_initial_seed=True,
    )

    res = core.close_window(ts_utc=int(t0_utc + 300), t_mono=300.0, window_dt=300.0)
    row = res.raw_row

    assert set(row.keys()) == set(RINGBUFFER_ALL_COLS)
    assert math.isclose(float(row["p_p1_net_w"]), 1500.0, abs_tol=1e-6)
    assert math.isclose(float(row["v_wind_ms"]), 5.0, abs_tol=1e-6)
    assert math.isclose(float(row["rh_out_pct"]), 84.5, abs_tol=1e-6)
    assert math.isclose(float(row["u_eff_slaapkamer"]), 0.5, abs_tol=1e-6)
    assert len(DEFAULT_FLOW_RATES_L_MIN) == 10

    assert res.stale_wk is False
    assert res.temp_changed_wk is False
    assert res.hum_changed_wk is True
    assert bool(int(row["flags"]) & FLAG_VALID_WK) is True

    assert res.stale_kt is True
    assert bool(int(row["flags"]) & FLAG_VALID_KT) is False


def test_accumulator_preserves_raw_pv_and_defers_domain_curtailment() -> None:
    """Accumulator preserves raw `p_pv_w` and defers curtailment fallback to domain."""
    # Small PV during negative EPEX with forecast=200 W (< 350 W threshold)
    core_a = WindowAccumulatorCore(t_mono=0.0)
    core_a.ingest_state(
        HOUSE_ENTITIES.pv_power_w,
        "50.0",
        {"unit_of_measurement": "W"},
        t_mono=0.0,
        is_initial_seed=True,
    )
    core_a.ingest_state(
        HOUSE_ENTITIES.pv_forecast_now_w,
        "200.0",
        {"unit_of_measurement": "W"},
        t_mono=0.0,
        is_initial_seed=True,
    )
    core_a.ingest_state(
        HOUSE_ENTITIES.epex_price_eur_kwh,
        "-0.05",
        {},
        t_mono=0.0,
        is_initial_seed=True,
    )
    res_a = core_a.close_window(ts_utc=1_763_670_300, t_mono=300.0, window_dt=300.0)
    assert (int(res_a.raw_row["flags"]) & FLAG_PV_FALLBACK) == 0
    assert float(res_a.raw_row["p_pv_w"]) == pytest.approx(50.0)

    # Forecast present with NO p_pv_w reading: raw p_pv_w remains NaN.
    core_b = WindowAccumulatorCore(t_mono=0.0)
    core_b.ingest_state(
        HOUSE_ENTITIES.pv_forecast_now_w,
        "1200.0",
        {"unit_of_measurement": "W"},
        t_mono=0.0,
        is_initial_seed=True,
    )
    res_b = core_b.close_window(ts_utc=1_763_670_300, t_mono=300.0, window_dt=300.0)
    assert math.isnan(float(res_b.raw_row["p_pv_w"]))


def test_accumulator_valve_overrides_auto_heat_cool_and_glitch_immunity() -> None:
    """Verifies zone_valves_overrides, Auto(Heat+Cool)/summer parity, & glitch guard."""
    assert is_wp_floor_cooling_active("Auto(Heat+Cool)", "heat", "off") is False
    assert is_wp_floor_cooling_active("Auto(Heat+Cool)", "cool", "off") is True
    assert is_wp_floor_cooling_active("Auto(Heat+Cool)", "heat", "cool") is True
    assert is_wp_floor_cooling_active("Cool", "heat", "off") is True

    # Only cool-only modes set FLAG_SUMMER; winter/dormant DHW modes never do.
    assert is_wp_summer_mode("Cool") is True
    assert is_wp_summer_mode("Cool only") is True
    assert is_wp_summer_mode("Cool+DHW") is True
    assert is_wp_summer_mode("Auto(Heat+Cool)") is False
    assert is_wp_summer_mode("Heat+DHW") is False
    assert is_wp_summer_mode("DHW only") is False
    assert is_wp_summer_mode("DHW") is False

    custom_valve = "switch.custom_slaapkamer_override_valve"
    custom_entities = HouseEntityConfig(
        zone_valves_overrides=(("slaapkamer", (custom_valve,)),)
    )
    core = WindowAccumulatorCore(
        t_mono=0.0, entities=custom_entities, room_sensors=ROOM_SENSORS
    )
    core.ingest_state(custom_valve, "on", None, t_mono=0.0)
    core.ingest_state(custom_entities.wp_operating_mode, "Auto(Heat+Cool)", None, 0.0)
    core.ingest_state(custom_entities.wp_z1_climate, "heat", None, 0.0)
    core.ingest_state(custom_entities.wp_z1_cooling_climate, "off", None, 0.0)

    # 1-second glitches right at end of window must NOT flip 5m mode flags.
    core.ingest_state(custom_entities.wp_operating_mode, "Cool", None, 299.0)
    core.ingest_state(custom_entities.wp_z1_climate, "off", None, 299.0)
    row_glitch = core.close_window(ts_utc=1_765_000_300, t_mono=300.0).raw_row
    assert row_glitch["u_eff_slaapkamer"] > 0.5
    flags_glitch = int(row_glitch["flags"])
    assert (flags_glitch & FLAG_FLOOR_COOL) == 0
    assert (flags_glitch & FLAG_Z1_OFF_HARVEST) == 0
    assert (flags_glitch & FLAG_SUMMER) == 0

    # Sustained harvest + "DHW only" sets FLAG_Z1_OFF_HARVEST but NOT FLAG_SUMMER.
    core.ingest_state(custom_entities.pump_secondary_switch, "on", None, 300.0)
    core.ingest_state(custom_entities.wp_operating_mode, "Auto(Heat+Cool)", None, 300.0)
    core.ingest_state(custom_entities.wp_z1_climate, "off", None, 300.0)
    core.ingest_state(custom_entities.wp_operating_mode, "DHW only", None, 350.0)
    row_dhw_only = core.close_window(ts_utc=1_765_000_600, t_mono=600.0).raw_row
    flags_dhw_only = int(row_dhw_only["flags"])
    assert (flags_dhw_only & FLAG_Z1_OFF_HARVEST) != 0
    assert (flags_dhw_only & FLAG_SUMMER) == 0

    # Sustained "DHW" mode must also NEVER set FLAG_SUMMER.
    core.ingest_state(custom_entities.wp_operating_mode, "DHW", None, 600.0)
    row_dhw = core.close_window(ts_utc=1_765_000_900, t_mono=900.0).raw_row
    assert (int(row_dhw["flags"]) & FLAG_SUMMER) == 0

    # Sustained majority-window cool-only ("Cool only" / "Cool") DOES set FLAG_SUMMER.
    core.ingest_state(custom_entities.wp_operating_mode, "Auto(Heat+Cool)", None, 900.0)
    core.ingest_state(custom_entities.wp_operating_mode, "Cool only", None, 950.0)
    row_cool_only = core.close_window(ts_utc=1_765_001_200, t_mono=1200.0).raw_row
    flags_cool_only = int(row_cool_only["flags"])
    assert (flags_cool_only & FLAG_Z1_OFF_HARVEST) != 0
    assert (flags_cool_only & FLAG_SUMMER) != 0
    assert (flags_cool_only & FLAG_FLOOR_COOL) != 0

    core.ingest_state(custom_entities.wp_operating_mode, "Cool", None, 1200.0)
    row_cool_mode = core.close_window(ts_utc=1_765_001_500, t_mono=1500.0).raw_row
    assert (int(row_cool_mode["flags"]) & FLAG_SUMMER) != 0

    # Full window Auto(Heat+Cool) + cooling climate "cool" sets FLAG_FLOOR_COOL
    # without setting FLAG_SUMMER.
    core.ingest_state(
        custom_entities.wp_operating_mode, "Auto(Heat+Cool)", None, 1500.0
    )
    core.ingest_state(custom_entities.wp_z1_climate, "heat", None, 1500.0)
    core.ingest_state(custom_entities.wp_z1_cooling_climate, "cool", None, 1500.0)
    row_cool = core.close_window(ts_utc=1_765_001_800, t_mono=1800.0).raw_row
    flags_cool = int(row_cool["flags"])
    assert (flags_cool & FLAG_FLOOR_COOL) != 0
    assert (flags_cool & FLAG_SUMMER) == 0


def test_accumulator_to_engine_pir_fallback_and_sink_mapping() -> None:
    """Verify accumulator -> engine PIR occupancy gain fallback & sink weights."""
    core_occ = WindowAccumulatorCore(t_mono=0.0)
    core_empty = WindowAccumulatorCore(t_mono=0.0)
    t0 = 1_763_670_000.0

    for acc in (core_occ, core_empty):
        acc.ingest_state(
            HOUSE_ENTITIES.outdoor_temp_dak, "5.0", {}, t_mono=0.0, is_initial_seed=True
        )
        acc.ingest_state(
            ROOM_SENSORS["kantoor"].temp_entity_id,
            "19.0",
            {},
            t_mono=0.0,
            last_changed_utc=t0,
            last_reported_utc=t0,
            is_initial_seed=True,
        )
    core_occ.ingest_state(
        HOUSE_ENTITIES.ac_kantoor_occupancy, "on", {}, t_mono=0.0, is_initial_seed=True
    )

    row_occ = core_occ.close_window(
        ts_utc=int(t0 + 300), t_mono=300.0, window_dt=300.0
    ).raw_row
    row_empty = core_empty.close_window(
        ts_utc=int(t0 + 300), t_mono=300.0, window_dt=300.0
    ).raw_row
    assert math.isnan(float(row_occ["p_desk_kt_w"]))

    eng_occ = DigitalTwinEngine()
    eng_empty = DigitalTwinEngine()
    seed_row = dict(row_empty)
    seed_row["ts_utc"] = int(t0)
    eng_occ.process_5m_window(seed_row, stale_kt=True)
    eng_empty.process_5m_window(seed_row, stale_kt=True)
    eng_occ.process_5m_window(row_occ, stale_kt=True)
    eng_empty.process_5m_window(row_empty, stale_kt=True)
    assert (
        eng_occ.get_zone_snapshot("kantoor").state.t_air_c
        > eng_empty.get_zone_snapshot("kantoor").state.t_air_c
    )

    cap_bg_only = eng_occ.estimate_total_sink_capacity_w(
        32.0, {"bg": 1.0, "kantoor": 0.0}
    )
    cap_bg_list = eng_occ.estimate_total_sink_capacity_w(32.0, ["bg"])
    cap_half_bg = eng_occ.estimate_total_sink_capacity_w(32.0, {"bg": 0.5})
    assert math.isclose(cap_bg_only, cap_bg_list, rel_tol=1e-9)
    assert math.isclose(cap_half_bg, 0.5 * cap_bg_list, rel_tol=1e-9)


def test_clock_jump_guard_ntp_immunity() -> None:
    """ClockJumpGuard rejects backward/duplicate ticks and accepts NTP forward jump."""
    saved_utc = 1_763_670_000
    guard = ClockJumpGuard(saved_wall_utc=saved_utc, t_mono_start=1000.0)

    ok1, _, dt1 = guard.check_and_advance(saved_utc - 600, t_mono=1300.0)
    assert ok1 is False
    assert math.isclose(dt1, 300.0, abs_tol=1e-9)
    assert guard.rejected_ticks == 1

    ok2, _, dt2 = guard.check_and_advance(saved_utc, t_mono=1600.0)
    assert ok2 is False
    assert math.isclose(dt2, 300.0, abs_tol=1e-9)

    ntp_synced_utc = saved_utc + 86_400
    ok3, ts3, dt3 = guard.check_and_advance(ntp_synced_utc, t_mono=1900.0)
    assert ok3 is True
    assert ts3 == ntp_synced_utc
    assert math.isclose(dt3, 300.0, abs_tol=1e-9)

    ok4, _, _ = guard.check_and_advance(ntp_synced_utc, t_mono=2200.0)
    assert ok4 is False


def test_telemetry_db_schema_null_nan_coercion_and_slicing(tmp_path: Path) -> None:
    """SQLite DB enforces 60-col schema, NULL<->NaN coercion, & chronological slices."""
    empty_db = TelemetryDatabase(tmp_path / "empty_init.db")
    assert empty_db.db_path == tmp_path / "empty_init.db"
    init_stats, init_latest = empty_db.initialize()
    assert init_stats == TelemetryStats(row_count=0, oldest_ts_utc=0, latest_ts_utc=0)
    assert init_latest is None
    assert empty_db.get_columns(max_rows=0) == {col: [] for col in RINGBUFFER_ALL_COLS}
    assert empty_db.prune_old_rows() == 0

    # Invalid and out-of-range uint32 ts_utc values are ignored without wrap-around.
    for bad_ts in (
        0,
        -300,
        None,
        float("nan"),
        float("inf"),
        True,
        0xFFFFFFFF + 1,
        1_760_000_000_000,
    ):
        bad_row = make_ringbuffer_row(1_760_000_100, idx=0)
        bad_row["ts_utc"] = bad_ts  # type: ignore[assignment]
        assert empty_db.append_row(bad_row) == TelemetryStats()
    assert (
        empty_db.append_rows(
            [{**make_ringbuffer_row(1_760_000_100, idx=0), "ts_utc": 1_760_000_000_000}]
        )
        == 0
    )
    assert empty_db.row_count == 0
    assert empty_db.latest_ts_utc == 0

    # File-backed DB verifies WAL journal mode, empty prune, & raw SQL NULL storage.
    db_path = tmp_path / TELEMETRY_DB_FILENAME
    db = TelemetryDatabase(db_path)
    assert db.db_path == db_path
    db.initialize()
    assert db.prune_old_rows() == 0
    with contextlib.closing(sqlite3.connect(str(db_path))) as mode_conn:
        journal_mode = mode_conn.execute("PRAGMA journal_mode").fetchone()
    assert journal_mode is not None
    assert str(journal_mode[0]).lower() == "wal"

    base_ts = 1_760_000_100
    special_row = make_ringbuffer_row(base_ts, idx=0)
    special_row["t_air_wk_c"] = float("nan")
    special_row["t_air_kantoor_c"] = float("inf")
    special_row["t_out_dak_c"] = float("-inf")
    special_row["p_prim_th_w"] = None  # type: ignore[assignment]
    special_row["q_fh_wk_w"] = True
    special_row["t_floor_wk_c"] = False
    special_row["t_wp_out_c"] = 31.25
    db.append_row(special_row)

    with contextlib.closing(sqlite3.connect(str(db_path))) as raw_conn:
        cols_meta = raw_conn.execute(
            f"PRAGMA table_info({TELEMETRY_DB_TABLE})"
        ).fetchall()
        assert [str(c[1]) for c in cols_meta] == list(RINGBUFFER_ALL_COLS)
        assert len(cols_meta) == 60
        raw_vals = raw_conn.execute(
            f"SELECT t_air_wk_c, t_air_kantoor_c, t_out_dak_c, p_prim_th_w, "
            f"q_fh_wk_w, t_floor_wk_c, t_wp_out_c FROM {TELEMETRY_DB_TABLE} "
            "WHERE ts_utc = ?",
            (base_ts,),
        ).fetchone()
        assert raw_vals == (None, None, None, None, None, None, 31.25)

    for i in range(1, 10):
        row = make_ringbuffer_row(base_ts + i * DT_STEP_S, idx=i)
        row["t_floor_wk_c"] = 20.0 + i
        db.append_row(row)

    assert db.row_count == 10
    assert db.oldest_ts_utc == base_ts
    assert db.latest_ts_utc == base_ts + 9 * DT_STEP_S

    all_cols = db.get_columns(max_rows=RINGBUFFER_ROWS)
    assert set(all_cols.keys()) == set(RINGBUFFER_ALL_COLS)
    assert len(all_cols["ts_utc"]) == 10
    assert all_cols["ts_utc"] == [base_ts + i * DT_STEP_S for i in range(10)]
    for null_col in (
        "t_air_wk_c",
        "t_air_kantoor_c",
        "t_out_dak_c",
        "p_prim_th_w",
        "q_fh_wk_w",
        "t_floor_wk_c",
    ):
        assert math.isnan(float(all_cols[null_col][0]))
    assert math.isclose(float(all_cols["t_wp_out_c"][0]), 31.25, abs_tol=1e-9)

    # Chronological slicing with max_rows, min_ts_utc, max_ts_utc, & max_rows=1.
    tail1 = db.get_columns(max_rows=1)
    assert tail1["ts_utc"] == [base_ts + 9 * DT_STEP_S]
    assert tail1["t_floor_wk_c"] == pytest.approx([29.0])
    assert math.isnan(float(tail1["t_bg_sup_c"][0]))

    bounded = db.get_columns(
        max_rows=3,
        min_ts_utc=base_ts + 2 * DT_STEP_S,
        max_ts_utc=base_ts + 6 * DT_STEP_S,
    )
    assert bounded["ts_utc"] == [
        base_ts + 4 * DT_STEP_S,
        base_ts + 5 * DT_STEP_S,
        base_ts + 6 * DT_STEP_S,
    ]


def test_telemetry_db_bulk_append_upserts_cleanly(tmp_path: Path) -> None:
    """`append_rows` bulk-upserts rows atomically and ignores invalid `ts_utc`."""
    db = TelemetryDatabase(tmp_path / "bulk.db")
    base_ts = 1_762_000_200

    live_rows = [
        {**make_ringbuffer_row(base_ts + i * DT_STEP_S, idx=i), "t_air_wk_c": 21.5}
        for i in range(3)
    ]
    assert db.append_rows(live_rows) == 3
    assert db.row_count == 3

    batch = [
        {**make_ringbuffer_row(base_ts - DT_STEP_S, idx=0), "t_air_wk_c": 18.0},
        {**make_ringbuffer_row(base_ts, idx=1), "t_air_wk_c": 22.75},
        {**make_ringbuffer_row(base_ts + 3 * DT_STEP_S, idx=2), "t_air_wk_c": 18.5},
        {**make_ringbuffer_row(0, idx=3), "t_air_wk_c": 18.0},
    ]
    assert db.append_rows(batch) == 3
    assert db.row_count == 5
    cols = db.get_columns()
    assert cols["ts_utc"] == [
        base_ts - DT_STEP_S,
        base_ts,
        base_ts + DT_STEP_S,
        base_ts + 2 * DT_STEP_S,
        base_ts + 3 * DT_STEP_S,
    ]
    assert math.isclose(float(cols["t_air_wk_c"][0]), 18.0, abs_tol=1e-9)
    assert math.isclose(float(cols["t_air_wk_c"][1]), 22.75, abs_tol=1e-9)


def test_telemetry_db_retention_pruning_and_reload(tmp_path: Path) -> None:
    """Pruning enforces 90-day retention and reload picks up external SQLite edits."""
    db_path = tmp_path / TELEMETRY_DB_FILENAME
    db = TelemetryDatabase(db_path)
    db.initialize()
    assert db.prune_old_rows(TELEMETRY_RETENTION_DAYS) == 0
    latest_ts = 1_770_000_000
    cutoff_90d = latest_ts - TELEMETRY_RETENTION_DAYS * 86_400

    rows = [
        make_ringbuffer_row(cutoff_90d - 1200, idx=0),
        make_ringbuffer_row(cutoff_90d - 300, idx=1),
        make_ringbuffer_row(cutoff_90d, idx=2),
        make_ringbuffer_row(latest_ts - 300, idx=3),
        make_ringbuffer_row(latest_ts, idx=4),
    ]
    db.append_rows(rows)
    assert db.row_count == 5

    # 90-day retention pruning removes strictly older rows and keeps cutoff_90d+.
    assert db.prune_old_rows(TELEMETRY_RETENTION_DAYS) == 2
    assert db.row_count == 3
    assert db.oldest_ts_utc == cutoff_90d
    assert db.latest_ts_utc == latest_ts

    with pytest.raises(ValueError, match="retention_days must be positive"):
        db.prune_old_rows(0)

    # External SQLite Web UPDATE + DELETE is visible after reload / initialize().
    with contextlib.closing(sqlite3.connect(str(db_path))) as ext_conn, ext_conn:
        ext_conn.execute(
            f"UPDATE {TELEMETRY_DB_TABLE} SET t_air_wk_c = 23.45 WHERE ts_utc = ?",
            (latest_ts,),
        )
        ext_conn.execute(
            f"DELETE FROM {TELEMETRY_DB_TABLE} WHERE ts_utc = ?",
            (cutoff_90d,),
        )

    db_reloaded = TelemetryDatabase(db_path)
    reloaded_stats, latest_row = db_reloaded.initialize()
    assert reloaded_stats == TelemetryStats(
        row_count=2,
        oldest_ts_utc=latest_ts - 300,
        latest_ts_utc=latest_ts,
    )
    assert latest_row is not None
    assert math.isclose(float(latest_row["t_air_wk_c"]), 23.45, abs_tol=1e-9)


def test_telemetry_db_additive_schema_evolution(tmp_path: Path) -> None:
    """`initialize()` evolves older tables via `ALTER TABLE ADD COLUMN`."""
    db_path = tmp_path / TELEMETRY_DB_FILENAME
    omitted_cols = RINGBUFFER_FLOAT_COLS[-3:]
    legacy_float_cols = RINGBUFFER_FLOAT_COLS[:-3]
    legacy_ts = 1_765_000_300

    with contextlib.closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute(
            f"CREATE TABLE {TELEMETRY_DB_TABLE} ("
            "ts_utc INTEGER PRIMARY KEY, "
            "flags INTEGER NOT NULL DEFAULT 0, "
            + ", ".join(f"{col} REAL" for col in legacy_float_cols)
            + ")"
        )
        conn.execute(
            f"INSERT INTO {TELEMETRY_DB_TABLE} (ts_utc, flags, t_air_wk_c) "
            "VALUES (?, ?, ?)",
            (legacy_ts, FLAG_VALID_WK, 19.75),
        )

    db = TelemetryDatabase(db_path)
    stats, latest = db.initialize()
    assert stats == TelemetryStats(
        row_count=1, oldest_ts_utc=legacy_ts, latest_ts_utc=legacy_ts
    )
    assert latest is not None
    assert math.isclose(float(latest["t_air_wk_c"]), 19.75, abs_tol=1e-9)
    for added_col in omitted_cols:
        assert math.isnan(float(latest[added_col]))

    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        col_names = {
            str(info[1])
            for info in conn.execute(
                f"PRAGMA table_info({TELEMETRY_DB_TABLE})"
            ).fetchall()
        }
    assert col_names == set(RINGBUFFER_ALL_COLS)


def test_telemetry_db_corrupt_file_quarantine_and_recovery(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Corrupt SQLite file is quarantined to `*.corrupt.*` and recreated cleanly."""
    db_path = tmp_path / TELEMETRY_DB_FILENAME
    garbage = b"not-a-valid-sqlite-database-header-1234567890" * 4
    db_path.write_bytes(garbage)

    db = TelemetryDatabase(db_path)
    with caplog.at_level(logging.WARNING):
        stats, latest = db.initialize()

    assert stats == TelemetryStats(row_count=0, oldest_ts_utc=0, latest_ts_utc=0)
    assert latest is None
    assert "Corrupt BetonBatterij telemetry database" in caplog.text

    quarantined = list(tmp_path.glob(f"{TELEMETRY_DB_FILENAME}.corrupt.*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == garbage

    # Fresh database works cleanly after recovery.
    ts_new = 1_768_000_300
    db.append_row(make_ringbuffer_row(ts_new, idx=1))
    assert db.row_count == 1
    assert db.get_columns()["ts_utc"] == [ts_new]


@pytest.mark.anyio
async def test_ha_telemetry_store_async_lifecycle_off_loop(tmp_path: Path) -> None:
    """`HATelemetryStore` runs all SQLite I/O off the event loop (BlockBuster-safe)."""
    hass = FakeHass(tmp_path=tmp_path, use_thread_executor=True)
    db_path = tmp_path / TELEMETRY_DB_FILENAME
    store = HATelemetryStore(hass, db_path)

    assert store.db_path == db_path
    stats0, latest0 = await store.async_initialize()
    assert stats0 == TelemetryStats()
    assert latest0 is None

    latest_ts = 1_770_000_000
    stale_ts = latest_ts - (TELEMETRY_RETENTION_DAYS + 2) * 86_400

    await store.async_append_row(make_ringbuffer_row(latest_ts, idx=0))
    assert store.row_count == 1
    assert store.latest_ts_utc == latest_ts

    inserted = await hass.async_add_executor_job(
        store.database.append_rows,
        [
            make_ringbuffer_row(stale_ts, idx=1),
            make_ringbuffer_row(latest_ts - DT_STEP_S, idx=2),
            make_ringbuffer_row(latest_ts, idx=3),
        ],
    )
    assert inserted == 3
    assert store.row_count == 3
    assert store.oldest_ts_utc == stale_ts

    cols = await store.async_get_columns(
        max_rows=10, min_ts_utc=latest_ts - DT_STEP_S, max_ts_utc=latest_ts
    )
    assert cols["ts_utc"] == [latest_ts - DT_STEP_S, latest_ts]

    pruned = await store.async_prune_old_rows(TELEMETRY_RETENTION_DAYS)
    assert pruned == 1
    assert store.row_count == 2
    assert store.oldest_ts_utc == latest_ts - DT_STEP_S


def test_telemetry_db_busy_and_readonly_errors_never_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`SQLITE_BUSY` / `SQLITE_READONLY` raise TelemetryStorageError, no quarantine."""
    db_path = tmp_path / TELEMETRY_DB_FILENAME
    seed_ts = 1_769_000_300
    db = TelemetryDatabase(db_path)
    db.initialize()
    db.append_row(make_ringbuffer_row(seed_ts, idx=1))

    # 1. Real EXCLUSIVE lock on another connection -> SQLITE_BUSY, no quarantine.
    monkeypatch.setattr(telemetry_db_mod, "_BUSY_TIMEOUT_MS", 10)
    monkeypatch.setattr(telemetry_db_mod, "_SQLITE_CONNECT_TIMEOUT_S", 0.01)
    lock_conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        # Rollback journal mode ensures BEGIN EXCLUSIVE blocks WAL upgrade & reads.
        lock_conn.execute("PRAGMA journal_mode = DELETE")
        lock_conn.execute("BEGIN EXCLUSIVE")
        db_locked = TelemetryDatabase(db_path)
        with pytest.raises(TelemetryStorageError) as exc_busy:
            db_locked.initialize()
        assert isinstance(exc_busy.value.__cause__, sqlite3.OperationalError)

        # Public write/read/prune boundaries all wrap sqlite3.Error consistently.
        with pytest.raises(TelemetryStorageError) as exc_append:
            db.append_row(make_ringbuffer_row(seed_ts + DT_STEP_S, idx=2))
        assert isinstance(exc_append.value.__cause__, sqlite3.OperationalError)

        with pytest.raises(TelemetryStorageError) as exc_bulk:
            db.append_rows([make_ringbuffer_row(seed_ts + DT_STEP_S, idx=2)])
        assert isinstance(exc_bulk.value.__cause__, sqlite3.OperationalError)

        with pytest.raises(TelemetryStorageError) as exc_read:
            db.get_columns(10)
        assert isinstance(exc_read.value.__cause__, sqlite3.OperationalError)

        with pytest.raises(TelemetryStorageError) as exc_prune:
            db.prune_old_rows(TELEMETRY_RETENTION_DAYS)
        assert isinstance(exc_prune.value.__cause__, sqlite3.OperationalError)
    finally:
        with contextlib.suppress(sqlite3.Error):
            lock_conn.execute("ROLLBACK")
        lock_conn.close()

    assert list(tmp_path.glob(f"{TELEMETRY_DB_FILENAME}*.corrupt.*")) == []

    # 2. SQLITE_READONLY -> TelemetryStorageError propagates, no quarantine.
    class _ReadOnlyError(sqlite3.OperationalError):
        sqlite_errorcode = sqlite3.SQLITE_READONLY

    db_ro = TelemetryDatabase(db_path)

    def _raise_readonly() -> tuple[TelemetryStats, dict[str, float | int] | None]:
        raise _ReadOnlyError("attempt to write a readonly database")

    monkeypatch.setattr(db_ro, "_init_schema_locked", _raise_readonly)
    with pytest.raises(TelemetryStorageError, match="readonly") as exc_ro:
        db_ro.initialize()
    assert isinstance(exc_ro.value.__cause__, sqlite3.OperationalError)

    assert list(tmp_path.glob(f"{TELEMETRY_DB_FILENAME}*.corrupt.*")) == []

    # Original data remains completely intact once lock is gone.
    db_verify = TelemetryDatabase(db_path)
    stats, latest = db_verify.initialize()
    assert stats.row_count == 1
    assert latest is not None
    assert latest["ts_utc"] == seed_ts


def test_telemetry_db_corrupt_quarantine_moves_sidecars_and_guards_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Quarantine moves `-wal`/`-shm`/`-journal`/`.db` and aborts on sidecar OSError."""
    # Part 1: Corrupt DB + all three SQLite sidecars are moved to `*.corrupt.*`.
    ok_dir = tmp_path / "quarantine_ok"
    ok_dir.mkdir()
    db_path = ok_dir / TELEMETRY_DB_FILENAME
    payloads = {
        db_path: b"corrupt-main-db-bytes" * 4,
        db_path.with_name(f"{db_path.name}-wal"): b"corrupt-wal-bytes",
        db_path.with_name(f"{db_path.name}-shm"): b"corrupt-shm-bytes",
        db_path.with_name(f"{db_path.name}-journal"): b"corrupt-journal-bytes",
    }
    for path, content in payloads.items():
        path.write_bytes(content)

    db = TelemetryDatabase(db_path)
    orig_init_schema = db._init_schema_locked
    init_calls = 0

    def _corrupt_once() -> tuple[TelemetryStats, dict[str, float | int] | None]:
        nonlocal init_calls
        init_calls += 1
        if init_calls == 1:
            raise telemetry_db_mod._DatabaseCorruptError(
                "simulated quick_check failure"
            )
        return orig_init_schema()

    monkeypatch.setattr(db, "_init_schema_locked", _corrupt_once)
    stats, latest = db.initialize()
    assert stats == TelemetryStats()
    assert latest is None
    assert init_calls == 2

    for path, expected_bytes in payloads.items():
        moved = list(ok_dir.glob(f"{path.name}.corrupt.*"))
        assert len(moved) == 1, f"Expected quarantined file for {path.name}"
        assert moved[0].read_bytes() == expected_bytes
    assert not db_path.with_name(f"{db_path.name}-journal").exists()

    # Part 2: OSError while moving `-wal` propagates and never creates a fresh `.db`.
    fail_dir = tmp_path / "quarantine_fail"
    fail_dir.mkdir()
    db_path2 = fail_dir / TELEMETRY_DB_FILENAME
    wal_path2 = db_path2.with_name(f"{db_path2.name}-wal")
    corrupt_bytes = b"corrupt-main-db-locked-wal" * 4
    db_path2.write_bytes(corrupt_bytes)
    wal_path2.write_bytes(b"locked-wal-bytes")

    orig_replace = Path.replace

    def _fail_wal_replace(self: Path, target: Path) -> Path:
        if self.name.endswith("-wal"):
            raise OSError("simulated locked sidecar")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", _fail_wal_replace)
    db2 = TelemetryDatabase(db_path2)
    fail_init_calls = 0

    def _always_corrupt() -> tuple[TelemetryStats, dict[str, float | int] | None]:
        nonlocal fail_init_calls
        fail_init_calls += 1
        raise telemetry_db_mod._DatabaseCorruptError("simulated quick_check failure")

    monkeypatch.setattr(db2, "_init_schema_locked", _always_corrupt)
    with pytest.raises(OSError, match="simulated locked sidecar"):
        db2.initialize()
    assert fail_init_calls == 1

    # Original corrupt `.db` and `-wal` stay untouched (no fresh DB next to orphan WAL).
    assert db_path2.read_bytes() == corrupt_bytes
    assert wal_path2.read_bytes() == b"locked-wal-bytes"
    assert list(fail_dir.glob("*.corrupt.*")) == []


def test_telemetry_db_repeated_quick_check_failure_raises_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Second quick_check failure after quarantine surfaces as TelemetryStorageError."""
    db_path = tmp_path / TELEMETRY_DB_FILENAME
    db_path.write_bytes(b"corrupt-db-bytes")
    db = TelemetryDatabase(db_path)
    calls = 0

    def _always_corrupt() -> tuple[TelemetryStats, dict[str, float | int] | None]:
        nonlocal calls
        calls += 1
        raise telemetry_db_mod._DatabaseCorruptError("repeated quick_check failure")

    monkeypatch.setattr(db, "_init_schema_locked", _always_corrupt)
    with pytest.raises(TelemetryStorageError, match="repeated quick_check failure"):
        db.initialize()
    assert calls == 2
    assert len(list(tmp_path.glob(f"{TELEMETRY_DB_FILENAME}.corrupt.*"))) == 1


def test_telemetry_db_empty_string_cells_and_case_insensitive_schema(
    tmp_path: Path,
) -> None:
    """Empty strings from SQLite Web decode cleanly; schema evolution ignores case."""
    # Part 1: SQLite Web clearing cells to `""` must not raise ValueError.
    db_path = tmp_path / "empty_cells.db"
    ts_val = 1_769_500_300
    db = TelemetryDatabase(db_path)
    db.initialize()
    db.append_row(make_ringbuffer_row(ts_val, idx=0))

    with contextlib.closing(sqlite3.connect(str(db_path))) as raw_conn, raw_conn:
        raw_conn.execute(
            f"UPDATE {TELEMETRY_DB_TABLE} SET t_air_wk_c = '', flags = '' "
            "WHERE ts_utc = ?",
            (ts_val,),
        )

    db_reopen = TelemetryDatabase(db_path)
    stats, init_latest = db_reopen.initialize()
    assert stats.row_count == 1
    assert init_latest is not None
    assert init_latest["flags"] == 0
    assert math.isnan(float(init_latest["t_air_wk_c"]))

    cols = db_reopen.get_columns()
    assert cols["flags"] == [0]
    assert math.isnan(float(cols["t_air_wk_c"][0]))

    # Part 2: Mixed-case column `T_AIR_WK_C` + missing `t_hind6h_kt_c` evolves cleanly.
    mixed_path = tmp_path / "mixed_case.db"
    missing_col = "t_hind6h_kt_c"
    col_defs: list[str] = [
        "ts_utc INTEGER PRIMARY KEY",
        "flags INTEGER NOT NULL DEFAULT 0",
    ]
    for col in RINGBUFFER_FLOAT_COLS:
        if col == missing_col:
            continue
        col_name = "T_AIR_WK_C" if col == "t_air_wk_c" else col
        col_defs.append(f"{col_name} REAL")

    with contextlib.closing(sqlite3.connect(str(mixed_path))) as raw_conn, raw_conn:
        raw_conn.execute(f"CREATE TABLE {TELEMETRY_DB_TABLE} ({', '.join(col_defs)})")
        raw_conn.execute(
            f"INSERT INTO {TELEMETRY_DB_TABLE} (ts_utc, flags, T_AIR_WK_C) "
            "VALUES (?, ?, ?)",
            (ts_val, FLAG_VALID_WK, 20.75),
        )

    db_mixed = TelemetryDatabase(mixed_path)
    stats_m, latest_m = db_mixed.initialize()
    assert stats_m.row_count == 1
    assert latest_m is not None
    assert math.isclose(float(latest_m["t_air_wk_c"]), 20.75, abs_tol=1e-9)
    assert math.isnan(float(latest_m[missing_col]))

    with contextlib.closing(sqlite3.connect(str(mixed_path))) as raw_conn:
        lower_cols = {
            str(info[1]).lower()
            for info in raw_conn.execute(
                f"PRAGMA table_info({TELEMETRY_DB_TABLE})"
            ).fetchall()
        }
    assert lower_cols == {c.lower() for c in RINGBUFFER_ALL_COLS}
