"""Unit tests for WindowAccumulatorCore, cooling parity, ClockJumpGuard & RingBuffer."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import math
from collections.abc import Mapping
from typing import Any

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
    RINGBUFFER_CHUNK_ROWS,
    RINGBUFFER_NUM_CHUNKS,
    RINGBUFFER_ROWS,
)
from custom_components.betonbatterij.domain.planner.forecast_bridge import (
    convert_wind_speed_to_ms,
)
from custom_components.betonbatterij.domain.twin.engine import DigitalTwinEngine
from custom_components.betonbatterij.ha_bridge.accumulator_core import (
    HydraulicPowerAccumulator,
    StepSignalAccumulator,
    WaxValveTracker,
    WindowAccumulatorCore,
    convert_power_to_w,
)
from custom_components.betonbatterij.ha_bridge.clock import ClockJumpGuard
from custom_components.betonbatterij.ha_bridge.ha_state_reader import (
    is_wp_floor_cooling_active,
)
from custom_components.betonbatterij.ha_bridge.storage_ring import (
    ColumnarRingBuffer,
    HARingBufferStore,
)
from custom_components.betonbatterij.house_config import (
    HOUSE_ENTITIES,
    ROOM_SENSORS,
    HouseEntityConfig,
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
    """Verifies zone_valves_overrides, Auto(Heat+Cool) parity, & 1s glitch guard."""
    assert is_wp_floor_cooling_active("Auto(Heat+Cool)", "heat", "off") is False
    assert is_wp_floor_cooling_active("Auto(Heat+Cool)", "cool", "off") is True
    assert is_wp_floor_cooling_active("Auto(Heat+Cool)", "heat", "cool") is True
    assert is_wp_floor_cooling_active("Cool", "heat", "off") is True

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

    # Sustained majority-window harvest + summer flags DO set in next 5m window.
    core.ingest_state(custom_entities.pump_secondary_switch, "on", None, 300.0)
    core.ingest_state(custom_entities.wp_operating_mode, "Auto(Heat+Cool)", None, 300.0)
    core.ingest_state(custom_entities.wp_z1_climate, "off", None, 300.0)
    core.ingest_state(custom_entities.wp_operating_mode, "DHW only", None, 350.0)
    row_sustained = core.close_window(ts_utc=1_765_000_600, t_mono=600.0).raw_row
    flags_sustained = int(row_sustained["flags"])
    assert (flags_sustained & FLAG_Z1_OFF_HARVEST) != 0
    assert (flags_sustained & FLAG_SUMMER) != 0

    # Full window Auto(Heat+Cool) + cooling climate "cool" sets FLAG_FLOOR_COOL.
    core.ingest_state(custom_entities.wp_operating_mode, "Auto(Heat+Cool)", None, 600.0)
    core.ingest_state(custom_entities.wp_z1_climate, "heat", None, 600.0)
    core.ingest_state(custom_entities.wp_z1_cooling_climate, "cool", None, 600.0)
    row_cool = core.close_window(ts_utc=1_765_000_900, t_mono=900.0).raw_row
    assert (int(row_cool["flags"]) & FLAG_FLOOR_COOL) != 0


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


def test_ringbuffer_14_week_rotation_and_90d_chronological_slice() -> None:
    """14-week ringbuffer rotates cleanly and slices chronological 90-day windows."""
    rb = ColumnarRingBuffer()
    assert rb.capacity == RINGBUFFER_CHUNK_ROWS * RINGBUFFER_NUM_CHUNKS == 28_224
    assert rb.row_count == 0
    assert rb.latest_ts_utc == 0

    base_ts = 1_760_000_100
    total_rows = 15 * RINGBUFFER_CHUNK_ROWS
    for i in range(total_rows):
        row = make_ringbuffer_row(base_ts + i * DT_STEP_S, idx=i)
        if i == total_rows - 1:
            row["t_floor_wk_c"] = 21.25
            row["q_fh_wk_w"] = 1850.0
        slot = rb.append_row(row)
        assert 0 <= slot < RINGBUFFER_NUM_CHUNKS

    assert rb.row_count == rb.capacity
    expected_latest_ts = base_ts + (total_rows - 1) * DT_STEP_S
    assert rb.latest_ts_utc == expected_latest_ts

    cols_90d = rb.get_columns(max_rows=RINGBUFFER_ROWS)
    ts_col = cols_90d["ts_utc"]
    assert len(ts_col) == RINGBUFFER_ROWS == 25_920
    assert ts_col[-1] == expected_latest_ts
    assert ts_col[0] == expected_latest_ts - (RINGBUFFER_ROWS - 1) * DT_STEP_S
    assert {ts_col[k + 1] - ts_col[k] for k in range(len(ts_col) - 1)} == {DT_STEP_S}

    assert math.isclose(float(cols_90d["t_floor_wk_c"][-1]), 21.25, rel_tol=1e-6)
    assert math.isclose(float(cols_90d["q_fh_wk_w"][-1]), 1850.0, rel_tol=1e-6)
    assert math.isnan(float(cols_90d["t_bg_sup_c"][-1]))


def test_ringbuffer_zlib_crc32_roundtrip_and_1byte_corruption_recovery() -> None:
    """Chunk encode/decode roundtrips cleanly and recovers from 1-byte corruption."""
    rb_src = ColumnarRingBuffer(chunk_rows=64, num_chunks=14)
    base_ts = 1_762_000_200
    for i in range(14 * 64 + 20):
        rb_src.append_row(make_ringbuffer_row(base_ts + i * DT_STEP_S, idx=i))

    encoded_chunks = [rb_src.encode_chunk(slot) for slot in range(rb_src.num_chunks)]

    rb_restored = ColumnarRingBuffer(chunk_rows=64, num_chunks=14)
    for slot, payload in enumerate(encoded_chunks):
        assert rb_restored.decode_chunk(slot, payload) is True

    assert rb_restored.corrupt_chunks_recovered == 0
    assert rb_restored.row_count == rb_src.row_count
    assert rb_restored.latest_ts_utc == rb_src.latest_ts_utc
    assert rb_restored.get_columns(500)["ts_utc"] == rb_src.get_columns(500)["ts_utc"]

    rb_corrupt = ColumnarRingBuffer(chunk_rows=64, num_chunks=14)
    for slot, payload in enumerate(encoded_chunks):
        if slot == 5:
            raw_comp = bytearray(base64.b64decode(payload["data_b64"]))
            raw_comp[len(raw_comp) // 2] ^= 0xFF
            bad_payload = dict(payload)
            bad_payload["data_b64"] = base64.b64encode(bytes(raw_comp)).decode("ascii")
            assert rb_corrupt.decode_chunk(slot, bad_payload) is False
        else:
            assert rb_corrupt.decode_chunk(slot, payload) is True

    assert rb_corrupt.corrupt_chunks_recovered == 1
    assert rb_corrupt.row_count == (13 * 64)
    cols_after = rb_corrupt.get_columns(1000)["ts_utc"]
    assert len(cols_after) == 13 * 64
    assert all(cols_after[k] < cols_after[k + 1] for k in range(len(cols_after) - 1))


def test_ringbuffer_get_columns_max_rows_1_reads_last_written_directly() -> None:
    """`get_columns` handles `max_rows=1` in O(1) and small tails with wraparound."""
    rb = ColumnarRingBuffer(chunk_rows=4, num_chunks=2)
    for i in range(10):
        rb.append_row(
            {"ts_utc": 1_765_000_000 + i * 300, "flags": i, "t_air_wk_c": 20.0 + i}
        )
    latest = rb.get_columns(max_rows=1)
    assert latest["ts_utc"] == [1_765_002_700]
    assert latest["flags"] == [9]
    assert latest["t_air_wk_c"] == pytest.approx([29.0])

    tail3 = rb.get_columns(max_rows=3)
    assert tail3["ts_utc"] == [1_765_002_100, 1_765_002_400, 1_765_002_700]
    assert tail3["flags"] == [7, 8, 9]


@pytest.mark.anyio
async def test_ringbuffer_store_keeps_slot_dirty_on_error_or_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HARingBufferStore removes a slot from dirty_slots only after save succeeds."""
    rb = ColumnarRingBuffer(chunk_rows=4, num_chunks=2)
    slot = rb.append_row(make_ringbuffer_row(1_763_670_000, idx=0))
    assert slot in rb.dirty_slots

    ring_store = HARingBufferStore(FakeHass(), rb)

    async def _fail_os(_payload: dict[str, Any]) -> None:
        raise OSError("disk full")

    async def _fail_cancel(_payload: dict[str, Any]) -> None:
        raise asyncio.CancelledError

    saved_payloads: list[dict[str, Any]] = []

    async def _ok_save(payload: dict[str, Any]) -> None:
        saved_payloads.append(payload)

    monkeypatch.setattr(ring_store._stores[slot], "async_save", _fail_os)
    with pytest.raises(OSError, match="disk full"):
        await ring_store.async_save_dirty()
    assert slot in rb.dirty_slots

    monkeypatch.setattr(ring_store._stores[slot], "async_save", _fail_cancel)
    with pytest.raises(asyncio.CancelledError):
        await ring_store.async_save_dirty()
    assert slot in rb.dirty_slots

    monkeypatch.setattr(ring_store._stores[slot], "async_save", _ok_save)
    saved_count = await ring_store.async_save_dirty()
    assert saved_count == 1
    assert len(saved_payloads) == 1
    assert slot not in rb.dirty_slots


@pytest.mark.anyio
async def test_ring_store_preserves_dirty_slot_written_during_async_save() -> None:
    """Concurrent write to slot `s` during `async_save` keeps `s` marked dirty."""
    rb = ColumnarRingBuffer(chunk_rows=16, num_chunks=2)
    slot = rb.append_row(make_ringbuffer_row(1_763_670_300))
    assert slot in rb.dirty_slots

    save_entered = asyncio.Event()
    allow_save_finish = asyncio.Event()

    class _SuspendedStore:
        async def async_save(self, _payload: Mapping[str, Any]) -> None:
            save_entered.set()
            await allow_save_finish.wait()

    ring_store = HARingBufferStore(FakeHass(), rb)
    ring_store._stores = [_SuspendedStore() for _ in range(rb.num_chunks)]

    save_task = asyncio.create_task(ring_store.async_save_dirty())
    try:
        await asyncio.wait_for(save_entered.wait(), timeout=2.0)

        slot2 = rb.append_row(make_ringbuffer_row(1_763_670_600))
        assert slot2 == slot

        allow_save_finish.set()
        await asyncio.wait_for(save_task, timeout=2.0)
        assert slot in rb.dirty_slots
    finally:
        allow_save_finish.set()
        if not save_task.done():
            save_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await save_task
