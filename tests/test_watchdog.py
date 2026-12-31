"""Unit tests for `ha_reader` and `WatchdogManager` (staleness & Repairs)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from homeassistant.helpers import issue_registry
from homeassistant.helpers.issue_registry import IssueSeverity

from custom_components.betonbatterij import const, house_config
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.runtime import ha_reader, watchdog
from tests.conftest import (
    FakeHass,
    async_make_coordinator,
    cancel_debounce,
    seed_house_states,
)


def test_ha_reader_valves_dhw_freshness_ac_defrost_and_timestamps() -> None:
    """Verify `zone_valves`, 600 s DHW freshness, AC defrost, offline DHW & ts."""
    now_utc = 1_770_000_000
    hass = FakeHass()
    e = replace(
        house_config.HOUSE_ENTITIES,
        zone_valves_overrides=(("badkamer", ("switch.custom_badkamer_valve",)),),
    )
    seed_house_states(hass, now_utc, entities=e)

    # Multi-loop slaapkamer + custom zone_valves override
    hass.states.set(e.valve_slaapkamer_achter, "on")
    hass.states.set("switch.custom_badkamer_valve", "on")
    valves = ha_reader.read_valve_states(hass, e)
    assert valves[cc.ZoneKey.SLAAPKAMER] is True
    assert valves[cc.ZoneKey.BADKAMER] is True
    assert valves[cc.ZoneKey.WK] is False

    # ac_kantoor_defrosting + heated zone detection
    hass.states.set(e.ac_kantoor_defrosting, "on")
    hass.states.set(e.ac_kantoor_climate, "heat", {"temperature": 21.0})
    assert cc.ZoneKey.KANTOOR in ha_reader.read_heated_zones(hass, e)

    # 600 s DHW sensor freshness check
    hass.states.set(
        e.dhw_top_temp,
        "51.0",
        last_reported=datetime.fromtimestamp(now_utc - 599, tz=UTC),
    )
    hass.states.set(
        e.wp_dhw_temp_ntc,
        "49.0",
        last_reported=datetime.fromtimestamp(now_utc - 601, tz=UTC),
    )

    # Offline water_heater -> strictly None (never 52.0)
    hass.states.set(e.wp_water_heater, "unavailable", {"temperature": 52.0})

    # last_reported preferred over last_updated, with fallback
    ts_rep = datetime.fromtimestamp(now_utc - 30, tz=UTC)
    ts_upd = datetime.fromtimestamp(now_utc - 900, tz=UTC)
    st_both = SimpleNamespace(
        state="20.0", last_reported=ts_rep, last_updated=ts_upd, last_changed=ts_upd
    )
    st_fallback = SimpleNamespace(
        state="20.0", last_reported=None, last_updated=ts_upd, last_changed=None
    )
    assert ha_reader.state_timestamp_utc(st_both) == now_utc - 30
    assert ha_reader.state_timestamp_utc(st_fallback) == now_utc - 900

    # Power kW -> W conversion
    hass.states.set(e.sonoff_dhw_power_w, "2.8", {"unit_of_measurement": "kW"})

    bundle = ha_reader.read_live_bundle(
        hass,
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=now_utc,
    )
    assert bundle.telemetry.ac_defrosting is True
    assert bundle.telemetry.dhw.top_fresh is True
    assert bundle.telemetry.dhw.ntc_fresh is False
    assert bundle.telemetry.dhw.heishamon_dhw_target_c is None
    assert bundle.dhw_live.heishamon_dhw_target_c is None
    assert bundle.telemetry.dhw.sonoff_power_w == pytest.approx(2800.0)

    # `wp_heatpump_state_switch` maps "off"/"on"/"unavailable" -> False/True/None.
    for raw_state, expected_hp_on in (
        ("off", False),
        ("on", True),
        ("unavailable", None),
    ):
        hass.states.set(e.wp_heatpump_state_switch, raw_state)
        hp_bundle = ha_reader.read_live_bundle(
            hass, e, house_config.ROOM_SENSORS, None, now_utc=now_utc
        )
        assert hp_bundle.telemetry.wp_heatpump_on is expected_hp_on


def test_ha_reader_freshness_fail_closed_and_timestamp_fallback() -> None:
    """Missing/invalid timestamps fail closed; malformed last_reported falls back."""
    now_utc = 1_770_000_000
    hass = FakeHass()
    e = house_config.HOUSE_ENTITIES
    seed_house_states(hass, now_utc, entities=e)

    # Undated states must fail closed (`False`), never fail open (`True`).
    undated = SimpleNamespace(
        state="52.0",
        last_reported=None,
        last_updated=None,
        last_changed=None,
    )
    hass.states.set_raw(e.dhw_top_temp, undated)
    hass.states.set_raw(e.wp_dhw_temp_ntc, SimpleNamespace(state="49.0"))
    assert ha_reader.is_sensor_fresh(hass, e.dhw_top_temp, now_utc) is False
    assert ha_reader.is_sensor_fresh(hass, e.wp_dhw_temp_ntc, now_utc) is False

    bundle = ha_reader.read_live_bundle(
        hass,
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=now_utc,
    )
    assert bundle.dhw_live.top_fresh is False
    assert bundle.dhw_live.ntc_fresh is False

    # Malformed `last_reported` falls through to valid `last_updated`.
    ts_recent = datetime.fromtimestamp(now_utc - 120, tz=UTC)
    st_bad_rep = SimpleNamespace(
        state="51.0",
        last_reported="not-a-timestamp",
        last_updated=ts_recent,
        last_changed=None,
    )
    assert ha_reader.state_timestamp_utc(st_bad_rep) == now_utc - 120
    hass.states.set_raw(e.dhw_top_temp, st_bad_rep)
    assert ha_reader.is_sensor_fresh(hass, e.dhw_top_temp, now_utc) is True

    # All three timestamp attributes malformed -> None -> fail closed.
    st_all_bad = SimpleNamespace(
        state="51.0",
        last_reported="bad",
        last_updated=float("nan"),
        last_changed="also-bad",
    )
    assert ha_reader.state_timestamp_utc(st_all_bad) is None
    hass.states.set_raw(e.dhw_top_temp, st_all_bad)
    assert ha_reader.is_sensor_fresh(hass, e.dhw_top_temp, now_utc) is False


@pytest.mark.anyio
async def test_ha_reader_and_5m_tick_apply_outdoor_sun_guard() -> None:
    """Live bundle, last_raw_row fallback, and 5m ring apply morning sun-guard."""
    dt_morning = datetime(2026, 6, 21, 5, 15, tzinfo=UTC)
    ts_morning = int(dt_morning.timestamp())
    dt_noon = datetime(2026, 6, 21, 11, 39, tzinfo=UTC)
    ts_noon = int(dt_noon.timestamp())

    hass = FakeHass()
    e = house_config.HOUSE_ENTITIES
    seed_house_states(hass, ts_morning, entities=e)
    hass.states.set(e.outdoor_temp_dak, "24.0", last_reported=dt_morning)
    hass.states.set(e.wp_outside_temp, "14.0", last_reported=dt_morning)
    hass.states.set(
        e.weather_entity, "sunny", {"temperature": 15.0}, last_reported=dt_morning
    )

    # 1. Morning sun clamps roof sensor to `t_hm + 1.0 = 15.0 °C`.
    bundle_morning = ha_reader.read_live_bundle(
        hass,
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=ts_morning,
    )
    assert bundle_morning.t_out_live_c == pytest.approx(15.0)

    # 2. With WP sensor offline, sun-guard clamps against `t_weather + 1.0 = 16.0 °C`.
    hass.states.set(e.wp_outside_temp, "unavailable", last_reported=dt_morning)
    bundle_weather_clamp = ha_reader.read_live_bundle(
        hass,
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=ts_morning,
    )
    assert bundle_weather_clamp.t_out_live_c == pytest.approx(16.0)

    # 3. Outside the morning solar window (noon), roof sensor is kept unclamped.
    hass.states.set(e.wp_outside_temp, "14.0", last_reported=dt_noon)
    bundle_noon = ha_reader.read_live_bundle(
        hass,
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=ts_noon,
    )
    assert bundle_noon.t_out_live_c == pytest.approx(24.0)

    # 4. Offline live outdoor sensors fall back to sun-guarded `last_raw_row`,
    #    and return `None` when all sources are absent.
    hass.states.set(e.outdoor_temp_dak, "unavailable", last_reported=dt_morning)
    hass.states.set(e.weather_entity, "unavailable", last_reported=dt_morning)
    hass.states.set(e.wp_outside_temp, "unavailable", last_reported=dt_morning)
    bundle_row_fb = ha_reader.read_live_bundle(
        hass,
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=ts_morning + 60,
        last_raw_row={
            "ts_utc": ts_morning,
            "t_out_dak_c": 24.0,
            "t_out_weather_c": 15.0,
            "t_out_hm_c": 14.0,
        },
    )
    assert bundle_row_fb.t_out_live_c == pytest.approx(15.0)
    bundle_none = ha_reader.read_live_bundle(
        hass,
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=ts_morning + 60,
        last_raw_row=None,
    )
    assert bundle_none.t_out_live_c is None

    # 5. 5-minute coordinator tick also writes the sun-guarded temp into 72h ring.
    hass_5m = FakeHass(use_thread_executor=True)
    seed_house_states(hass_5m, ts_morning)
    hass_5m.states.set(e.outdoor_temp_dak, "24.0", last_reported=dt_morning)
    hass_5m.states.set(e.wp_outside_temp, "14.0", last_reported=dt_morning)
    hass_5m.states.set(
        e.weather_entity, "sunny", {"temperature": 15.0}, last_reported=dt_morning
    )
    hass_5m, _entry, coord = await async_make_coordinator(
        hass_5m, entry_id="sun_guard_5m", now_utc=ts_morning
    )
    await coord.async_config_entry_first_refresh()
    await coord._async_on_5m_tick(dt_morning)
    assert coord.runtime_state.mode.t_out_72h_ring
    assert coord.runtime_state.mode.t_out_72h_ring[-1][1] == pytest.approx(15.0)
    await coord.async_shutdown()


def test_ha_reader_read_live_bundle_honors_explicit_watchdog_kwargs() -> None:
    """`read_live_bundle` maps explicit staleness, manifold, valve & HeishaMon flags."""
    now_utc = 1_770_000_000
    hass = FakeHass()
    e = house_config.HOUSE_ENTITIES
    seed_house_states(hass, now_utc, entities=e)

    default_bundle = ha_reader.read_live_bundle(
        hass,
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=now_utc,
    )
    assert default_bundle.telemetry.heishamon_online is True
    assert default_bundle.telemetry.offline_manifolds == frozenset()
    assert all(not z.sensor_stale for z in default_bundle.live_zones.values())
    assert all(not z.manifold_offline for z in default_bundle.live_zones.values())

    bundle = ha_reader.read_live_bundle(
        hass,
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=now_utc,
        stale_zones=frozenset({cc.ZoneKey.WK}),
        offline_manifolds=frozenset({"verdeler_2e"}),
        unavailable_valve_zones=frozenset({cc.ZoneKey.BADKAMER}),
        heishamon_online=False,
    )
    assert bundle.telemetry.heishamon_online is False
    assert bundle.telemetry.offline_manifolds == frozenset({"verdeler_2e"})
    for zone_key, live_zone in bundle.live_zones.items():
        assert live_zone.sensor_stale is (zone_key is cc.ZoneKey.WK)
        expected_offline = (
            zone_key.manifold_node_id == "verdeler_2e"
            or zone_key is cc.ZoneKey.BADKAMER
        )
        assert live_zone.manifold_offline is expected_offline


def test_watchdog_frozen_sensor_latch_recovery_and_missing_entity_offline() -> None:
    """Verify frozen-sensor latch/recovery & missing (`None`) entity offline checks."""
    now_utc = 1_770_000_000
    hass = FakeHass()
    esphome_1e_id = "binary_sensor.esphome_1e_status"
    e = replace(
        house_config.HOUSE_ENTITIES,
        esphome_1e_status=esphome_1e_id,
    )
    rooms = dict(house_config.ROOM_SENSORS)
    rooms["wk"] = replace(rooms["wk"], resolution_c=0.01)  # High-res: 7200 s
    seed_house_states(hass, now_utc, entities=e, room_sensors=rooms)
    hass.states.set(esphome_1e_id, "on")

    wd = watchdog.WatchdogManager(hass, e, rooms)

    r0 = wd.check_1m(now_utc, 1000.0, heated_zones=frozenset({cc.ZoneKey.WK}))
    assert cc.ZoneKey.WK not in r0.stale_zones

    # Advance > 7200 s with unchanged temp/humidity while actively heated -> latch!
    r1 = wd.check_1m(now_utc + 7300, 8300.0, heated_zones=frozenset({cc.ZoneKey.WK}))
    assert cc.ZoneKey.WK in r1.stale_zones
    assert r1.zone_health[cc.ZoneKey.WK].latched_frozen is True

    # Heating stops -> MUST remain latched (no open/close oscillation)
    r2 = wd.check_1m(now_utc + 7360, 8360.0, heated_zones=frozenset())
    assert cc.ZoneKey.WK in r2.stale_zones
    assert r2.zone_health[cc.ZoneKey.WK].latched_frozen is True

    # Genuine new reading arrives -> clears latch cleanly
    hass.states.set(
        rooms["wk"].temp_entity_id,
        "20.02",
        last_reported=datetime.fromtimestamp(now_utc + 7420, tz=UTC),
    )
    r3 = wd.check_1m(now_utc + 7420, 8420.0, heated_zones=frozenset())
    assert cc.ZoneKey.WK not in r3.stale_zones
    assert r3.zone_health[cc.ZoneKey.WK].latched_frozen is False

    # Missing (`None`) entities count as OFFLINE
    hass.states.remove(rooms["badkamer"].temp_entity_id)
    hass.states.remove(esphome_1e_id)
    hass.states.remove(e.wp_outlet_temp)
    r4 = wd.check_1m(now_utc + 7500, 8500.0)
    assert r4.zone_health[cc.ZoneKey.BADKAMER].offline is True
    assert cc.ZoneKey.BADKAMER in r4.stale_zones
    assert "verdeler_1e" in r4.offline_manifolds
    assert r4.heishamon_online is True  # Inside 180 s grace
    r5 = wd.check_1m(now_utc + 7700, 8700.0)
    assert r5.heishamon_online is False

    # Restore outlet temp, then verify missing `wp_heatpump_state_switch` also
    # triggers `heishamon_online is False` after the 180 s grace window.
    hass.states.set(e.wp_outlet_temp, "28.0")
    r6 = wd.check_1m(now_utc + 7760, 8760.0)
    assert r6.heishamon_online is True
    hass.states.set(e.wp_heatpump_state_switch, "unavailable")
    r7 = wd.check_1m(now_utc + 7820, 8820.0)
    assert r7.heishamon_online is True  # Inside 180 s grace
    r8 = wd.check_1m(now_utc + 8020, 9020.0)
    assert r8.heishamon_online is False


def test_watchdog_seasonal_thresholds_monotonic_clock_cleanup_and_five_repairs() -> (
    None
):
    """Verify 24h/48h seasonal thresholds, cleanup, monotonic clock & 5 Repairs."""
    now_utc = 1_770_000_000
    hass = FakeHass()
    e = house_config.HOUSE_ENTITIES
    seed_house_states(hass, now_utc, entities=e)

    # Seed an orphaned Repair from a previous run + a foreign domain issue
    issue_registry.async_create_issue(
        hass,
        const.DOMAIN,
        "orphaned_old_issue",
        severity=IssueSeverity.WARNING,
        translation_key="sensor_offline",
    )
    issue_registry.async_create_issue(
        hass,
        "other_domain",
        "keep_me",
        severity=IssueSeverity.WARNING,
        translation_key="other",
    )

    wd = watchdog.WatchdogManager(hass, e, house_config.ROOM_SENSORS)

    # Wall-clock jump +72 h with only +60 s monotonic must NOT trip repairs
    hass.states.set(house_config.ROOM_SENSORS["wk"].temp_entity_id, "unavailable")
    wd.check_1m(now_utc, 1000.0)
    wd.check_1m(now_utc + 72 * 3600, 1060.0)
    codes_jump = wd.reconcile_repairs(
        watchdog.RepairSignals(monotonic_s=1060.0, is_heating_season=True)
    )
    assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}wk" not in codes_jump
    reg = issue_registry.async_get(hass)
    assert (const.DOMAIN, "orphaned_old_issue") not in reg.issues
    assert ("other_domain", "keep_me") in reg.issues

    # 25 h offline -> not raised off-season; raised at 48 h off-season / 24 h heating
    codes_idle_25h = wd.reconcile_repairs(
        watchdog.RepairSignals(
            monotonic_s=1000.0 + 25 * 3600.0, is_heating_season=False
        )
    )
    assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}wk" not in codes_idle_25h

    codes_idle_48h = wd.reconcile_repairs(
        watchdog.RepairSignals(
            monotonic_s=1000.0 + 48 * 3600.0, is_heating_season=False
        )
    )
    assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}wk" in codes_idle_48h

    hass.states.set(house_config.ROOM_SENSORS["badkamer"].temp_entity_id, "unavailable")
    wd.check_1m(now_utc + 100, 200_000.0)
    codes_heat_24h = wd.reconcile_repairs(
        watchdog.RepairSignals(
            monotonic_s=200_000.0 + 24 * 3600.0, is_heating_season=True
        )
    )
    assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}badkamer" in codes_heat_24h

    # Trigger all 5 Repair classes on monotonic timers
    hass.states.set(e.wp_outlet_temp, "unavailable")
    wd.check_1m(now_utc + 100, 300_000.0)
    wd.check_1m(now_utc + 300, 300_200.0)
    wd.reconcile_repairs(
        watchdog.RepairSignals(
            monotonic_s=300_200.0,
            wp_heating_mode="compensation",
            forecast_quality=cc.ForecastQuality.FALLBACK,
        )
    )
    codes_all = wd.reconcile_repairs(
        watchdog.RepairSignals(
            monotonic_s=300_200.0 + 24 * 3600.0,
            eeprom_writes_24h=40,
            eeprom_daily_cap=40,
            wp_heating_mode="compensation",
            forecast_quality=cc.ForecastQuality.FALLBACK,
            is_heating_season=True,
        )
    )
    assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}wk" in codes_all
    assert f"{const.REPAIR_ISSUE_HARDWARE_OFFLINE_PREFIX}heishamon" in codes_all
    assert const.REPAIR_ISSUE_EEPROM_DAILY_CAP in codes_all
    assert const.REPAIR_ISSUE_HEATING_MODE_MISMATCH in codes_all
    assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H in codes_all

    # Paused control suppresses eeprom_daily_cap & heating_mode_mismatch only
    codes_paused = wd.reconcile_repairs(
        watchdog.RepairSignals(
            monotonic_s=300_200.0 + 24 * 3600.0 + 60.0,
            eeprom_writes_24h=40,
            eeprom_daily_cap=40,
            wp_heating_mode="compensation",
            forecast_quality=cc.ForecastQuality.FALLBACK,
            is_heating_season=True,
            active_control=False,
        )
    )
    assert const.REPAIR_ISSUE_EEPROM_DAILY_CAP not in codes_paused
    assert const.REPAIR_ISSUE_HEATING_MODE_MISMATCH not in codes_paused
    assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}wk" in codes_paused
    assert f"{const.REPAIR_ISSUE_HARDWARE_OFFLINE_PREFIX}heishamon" in codes_paused
    assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H in codes_paused

    # Zomer mode suppresses heating_mode_mismatch in live mode; live Afwezig still fires
    t_zomer = 300_200.0 + 25 * 3600.0
    for mono_s in (t_zomer, t_zomer + 600.0):
        codes_zomer = wd.reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=mono_s,
                wp_heating_mode="compensation",
                is_heating_season=False,
                active_control=True,
                is_summer=True,
            )
        )
    assert const.REPAIR_ISSUE_HEATING_MODE_MISMATCH not in codes_zomer

    t_away = t_zomer + 1000.0
    for mono_s in (t_away, t_away + 300.0):
        codes_away = wd.reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=mono_s,
                wp_heating_mode="compensation",
                is_heating_season=False,
                active_control=True,
                is_summer=False,
            )
        )
    assert const.REPAIR_ISSUE_HEATING_MODE_MISMATCH in codes_away

    cleared = wd.clear_stale_repairs()
    assert cleared >= 3
    assert wd.active_problem_codes == ()
    assert ("other_domain", "keep_me") in reg.issues


@pytest.mark.anyio
async def test_forecast_outage_24h_zomer_and_kwh_optimization_goal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ZOMER & KWH+live-weather suppress outage; EPEX-goal or weather outage fires."""
    now_utc = 1_770_026_400
    t_kwh = now_utc + 100 * 3600
    hass = FakeHass(use_thread_executor=True)
    seed_house_states(hass, now_utc)
    hass.config_entries.add(
        "energyzero", SimpleNamespace(entry_id="ez_kwh_entry", state="loaded")
    )
    ez_calls: list[dict[str, Any]] = []

    def _record_ez_call(payload: dict[str, Any]) -> dict[str, Any]:
        ez_calls.append(dict(payload))
        return {"prices": {}}

    hass.services.register("energyzero", "get_energy_prices", _record_ez_call)
    hass.states.set(
        house_config.HOUSE_ENTITIES.weather_entity,
        "cloudy",
        {"wind_speed_unit": "m/s"},
    )
    hass.services.register(
        "weather",
        "get_forecasts",
        lambda _p: {
            house_config.HOUSE_ENTITIES.weather_entity: {
                "forecast": [
                    {
                        "datetime": datetime.fromtimestamp(
                            t_kwh + h * 3600, tz=UTC
                        ).isoformat(),
                        "temperature": 6.5,
                        "wind_speed": 3.0,
                        "humidity": 80.0,
                        "cloud_coverage": 60.0,
                        "condition": "cloudy",
                    }
                    for h in range(25)
                ]
            }
        },
    )

    hass, entry, coord = await async_make_coordinator(
        hass, entry_id="forecast_outage_entry", now_utc=now_utc
    )
    await coord.async_config_entry_first_refresh()
    cancel_debounce(coord)
    coord._planner.last_horizon = cc.HorizonForecast(
        t0_utc=now_utc,
        slots=(),
        quality=cc.ForecastQuality.FALLBACK,
        epex_resolution="quarter",
        covers_tomorrow=False,
        has_live_epex_prices=False,
    )

    # Manual ZOMER suppresses forecast_outage_24h even after > 24 h.
    await coord.async_set_system_mode(cc.SystemMode.ZOMER)
    cancel_debounce(coord)
    await coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
    await coord.async_run_execution_tick(
        now_utc=now_utc + 25 * 3600, mono_now=1000.0 + 25 * 3600.0
    )
    assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H not in coord.active_problem_codes

    # In SLIM (EPEX goal), forecast_outage_24h fires once FALLBACK lasts >= 24 h.
    await coord.async_set_system_mode(cc.SystemMode.SLIM)
    cancel_debounce(coord)
    await coord.async_run_execution_tick(
        now_utc=now_utc + 30 * 3600, mono_now=200_000.0
    )
    assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H not in coord.active_problem_codes
    await coord.async_run_execution_tick(
        now_utc=now_utc + 54 * 3600, mono_now=200_000.0 + 24 * 3600.0
    )
    assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H in coord.active_problem_codes

    # KWH goal skips EnergyZero & stays FULL with live weather -> no warning.
    await coord.async_reload_options(
        {**entry.options, const.CONF_OPTIMIZATION_GOAL: "kwh"}
    )
    cancel_debounce(coord)
    coord.runtime_state = replace(
        coord.runtime_state, forecast_cache=cc.ForecastCacheSnapshot()
    )
    await coord.async_run_plan_tick(now_utc=t_kwh)
    assert ez_calls == []
    assert coord._planner.last_horizon is not None
    assert coord._planner.last_horizon.has_live_epex_prices is False
    assert coord._planner.last_horizon.quality is cc.ForecastQuality.FULL

    await coord.async_run_execution_tick(now_utc=t_kwh, mono_now=500_000.0)
    await coord.async_run_execution_tick(
        now_utc=t_kwh + 25 * 3600, mono_now=500_000.0 + 25 * 3600.0
    )
    assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H not in coord.active_problem_codes

    # KWH goal with missing weather STILL falls back and raises 24 h warning.
    t_no_weather = t_kwh + 26 * 3600
    coord.runtime_state = replace(
        coord.runtime_state, forecast_cache=cc.ForecastCacheSnapshot()
    )

    async def _no_refresh(
        existing: cc.ForecastCacheSnapshot | None, **_kwargs: Any
    ) -> cc.ForecastCacheSnapshot:
        return existing or cc.ForecastCacheSnapshot()

    monkeypatch.setattr(
        coord._planner.forecast_fetcher, "async_refresh_cache", _no_refresh
    )
    await coord.async_run_plan_tick(now_utc=t_no_weather)
    assert coord._planner.last_horizon is not None
    assert coord._planner.last_horizon.has_live_epex_prices is False
    assert coord._planner.last_horizon.quality is cc.ForecastQuality.FALLBACK

    await coord.async_run_execution_tick(now_utc=t_no_weather, mono_now=700_000.0)
    assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H not in coord.active_problem_codes
    await coord.async_run_execution_tick(
        now_utc=t_no_weather + 24 * 3600, mono_now=700_000.0 + 24 * 3600.0
    )
    assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H in coord.active_problem_codes
    await coord.async_shutdown()
