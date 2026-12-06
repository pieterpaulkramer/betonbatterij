"""Phase-3 offline HA UI, actuators, state reader, watchdog, forecast,
persistence, coordinator, diagnostics, and translation test suite.

Runs 100% offline against `tests/_ha_stubs.py` (injected by `tests/conftest.py`)
with zero real Home Assistant dependencies, covering every Phase-3 component and
P0/P1 regression fix.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest
import voluptuous as vol

from custom_components.betonbatterij import (
    PLATFORMS,
    async_register_hub_device,
    binary_sensor,
    button,
    climate,
    config_flow,
    const,
    diagnostics,
    house_config,
    number,
    select,
    sensor,
    switch,
)
from custom_components.betonbatterij import (
    datetime as dt_platform,
)
from custom_components.betonbatterij.domain import (
    forecast_bridge,
    planning_pipeline,
    time_utils,
)
from custom_components.betonbatterij.domain import (
    layer2_contracts as l2,
)
from custom_components.betonbatterij.ha_bridge import (
    _ha_compat as ha,
)
from custom_components.betonbatterij.ha_bridge import (
    actuators,
    forecast_fetcher,
    ha_state_reader,
    persistence,
    snapshot,
    status_formatting,
    watchdog,
)
from custom_components.betonbatterij.ha_bridge import (
    coordinator as coord_mod,
)

# ============================================================================
# Compact Offline Home Assistant Test Doubles
# ============================================================================

FROZEN_LAYER1_UNIQUE_IDS: frozenset[str] = frozenset(
    {
        "betonbatterij_woonkamer_geschatte_vloertemperatuur",
        "betonbatterij_woonkamer_geschatte_pvc_oppervlaktetemperatuur",
        "betonbatterij_woonkamer_ongeplande_warmtelast",
        "betonbatterij_woonkamer_vloer_afgiftevermogen",
        "betonbatterij_woonkamer_hindcast_6u",
        "betonbatterij_kantoor_geschatte_vloertemperatuur",
        "betonbatterij_kantoor_geschatte_pvc_oppervlaktetemperatuur",
        "betonbatterij_kantoor_ongeplande_warmtelast",
        "betonbatterij_kantoor_vloer_afgiftevermogen",
        "betonbatterij_kantoor_hindcast_6u",
        "betonbatterij_betonbatterij_fit_woonkamer",
        "betonbatterij_betonbatterij_fit_kantoor",
        "betonbatterij_betonbatterij_fit_warmtepomp_cop",
        "betonbatterij_betonbatterij_auto_kalibratie",
        "betonbatterij_betonbatterij_herbereken_parameters",
        "betonbatterij_betonbatterij_rollback_parameters",
        "betonbatterij_betonbatterij_reset_parameters",
        "betonbatterij_betonbatterij_exporteer_csv",
    }
)


class _FakeStates:
    """In-memory Home Assistant state machine using stub `ha.State` objects."""

    def __init__(self) -> None:
        self._states: dict[str, ha.State] = {}

    def set(
        self,
        entity_id: str,
        state: str,
        attributes: Mapping[str, Any] | None = None,
        *,
        last_changed: datetime | None = None,
        last_updated: datetime | None = None,
        last_reported: datetime | None = None,
    ) -> ha.State:
        st = ha.State(
            entity_id=entity_id,
            state=str(state),
            attributes=dict(attributes or {}),
            last_changed=last_changed,
            last_updated=last_updated,
            last_reported=last_reported,
        )
        self._states[entity_id] = st
        return st

    def set_raw(self, entity_id: str, state_obj: Any) -> None:
        self._states[entity_id] = state_obj

    def remove(self, entity_id: str) -> None:
        self._states.pop(entity_id, None)

    def get(self, entity_id: str) -> Any:
        return self._states.get(entity_id)


class _FakeServices:
    """Programmable Home Assistant service bus recording all `async_call`s."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
        self._handlers: dict[tuple[str, str], Callable[[dict[str, Any]], Any]] = {}
        self.fail_predicate: (
            Callable[[str, str, dict[str, Any]], Exception | None] | None
        ) = None

    def register(
        self,
        domain: str,
        service: str,
        handler: Callable[[dict[str, Any]], Any],
    ) -> None:
        self._handlers[(domain, service)] = handler

    def has_service(self, domain: str, service: str) -> bool:
        return (domain, service) in self._handlers

    async def async_call(
        self,
        domain: str,
        service: str,
        service_data: Mapping[str, Any] | None = None,
        *,
        blocking: bool = False,
        context: Any = None,
        return_response: bool = False,
    ) -> Any:
        payload = dict(service_data or {})
        meta = {
            "blocking": blocking,
            "context": context,
            "return_response": return_response,
        }
        self.calls.append((domain, service, payload, meta))
        if self.fail_predicate is not None:
            err = self.fail_predicate(domain, service, payload)
            if err is not None:
                raise err
        handler = self._handlers.get((domain, service))
        if handler is not None:
            result = handler(payload)
            if asyncio.iscoroutine(result):
                return await result
            return result
        return None


class _FakeConfigEntries:
    """Minimal config-entry registry supporting discovery and platform hooks."""

    def __init__(self) -> None:
        self._by_domain: dict[str, list[Any]] = {}

    def add(self, domain: str, entry: Any) -> None:
        self._by_domain.setdefault(domain, []).append(entry)

    def async_entries(self, domain: str) -> list[Any]:
        return list(self._by_domain.get(domain, ()))

    def async_loaded_entries(self, domain: str) -> list[Any]:
        return list(self._by_domain.get(domain, ()))


class _FakeBus:
    """Minimal HA event bus tracking `async_listen_once` unsubscriptions."""

    def __init__(self) -> None:
        self.listeners: list[tuple[str, Callable[..., Any]]] = []
        self.unsub_calls: int = 0

    def async_listen_once(
        self, event_type: str, listener: Callable[..., Any]
    ) -> Callable[[], None]:
        self.listeners.append((event_type, listener))

        def _unsub() -> None:
            self.unsub_calls += 1

        return _unsub


class _FakeHass:
    """Offline `HomeAssistant` double compatible with `_ha_compat.py`."""

    def __init__(
        self,
        *,
        tmp_path: Path | None = None,
        use_thread_executor: bool = False,
    ) -> None:
        self.states = _FakeStates()
        self.services = _FakeServices()
        self.config_entries = _FakeConfigEntries()
        self.bus = _FakeBus()
        self._use_thread_executor = use_thread_executor
        self.created_bg_tasks: list[asyncio.Task[Any]] = []
        self.config = SimpleNamespace(
            latitude=51.4,
            longitude=5.5,
            time_zone="Europe/Amsterdam",
            components=set(),
            path=(
                (lambda name: str(tmp_path / name))
                if tmp_path is not None
                else (lambda name: str(Path("__nonexistent__") / name))
            ),
        )

    async def async_add_executor_job(self, func: Callable[..., Any], *args: Any) -> Any:
        if self._use_thread_executor:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, func, *args)
        return func(*args)

    def async_create_background_task(
        self, target: Awaitable[Any], name: str
    ) -> asyncio.Task[Any]:
        task = asyncio.create_task(target, name=name)  # type: ignore[arg-type]
        self.created_bg_tasks.append(task)
        return task


def _make_entry(
    entry_id: str = "test_entry",
    options: Mapping[str, Any] | None = None,
    runtime_data: Any = None,
) -> ha.ConfigEntry:
    entry = ha.ConfigEntry(entry_id=entry_id, options=dict(options or {}))
    entry.runtime_data = runtime_data
    return entry


def _seed_healthy_house(
    hass: _FakeHass,
    now_utc: int,
    *,
    entities: house_config.HouseEntityConfig = house_config.HOUSE_ENTITIES,
    room_sensors: Mapping[str, house_config.RoomSensorConfig] = (
        house_config.ROOM_SENSORS
    ),
) -> None:
    """Populate `hass.states` with a complete healthy house snapshot."""
    ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
    for zk, rcfg in room_sensors.items():
        hass.states.set(
            rcfg.temp_entity_id,
            "20.0" if zk == "wk" else "19.5",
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
    for valve_ids in entities.zone_valves.values():
        for eid in valve_ids:
            hass.states.set(eid, "off", last_reported=ts_dt)
    hass.states.set(entities.presence_boolean, "on", last_reported=ts_dt)
    hass.states.set(entities.pump_secondary_switch, "off", last_reported=ts_dt)
    hass.states.set(entities.wp_heating_mode, "direct", last_reported=ts_dt)
    hass.states.set(entities.wp_threeway_valve, "Room", last_reported=ts_dt)
    hass.states.set(
        entities.wp_z1_climate, "off", {"temperature": 27.0}, last_reported=ts_dt
    )
    hass.states.set(
        entities.wp_operating_mode,
        "Heat only",
        {"options": ["Heat only", "Heat+DHW", "DHW only", "Cool only"]},
        last_reported=ts_dt,
    )
    hass.states.set(entities.wp_outlet_temp, "28.0", last_reported=ts_dt)
    hass.states.set(entities.wp_inlet_temp, "25.0", last_reported=ts_dt)
    hass.states.set(entities.wp_compressor_freq, "0.0", last_reported=ts_dt)
    hass.states.set(entities.wp_power_consumption, "0.0", last_reported=ts_dt)
    hass.states.set(entities.wp_operations_counter, "100", last_reported=ts_dt)
    hass.states.set(entities.wp_defrosting, "off", last_reported=ts_dt)
    hass.states.set(entities.wp_internal_heater, "off", last_reported=ts_dt)
    hass.states.set(entities.wp_z1_cooling_climate, "off", last_reported=ts_dt)
    hass.states.set(
        entities.wp_water_heater,
        "heat_pump",
        {"temperature": 52.0},
        last_reported=ts_dt,
    )
    hass.states.set(entities.wp_dhw_temp_ntc, "48.0", last_reported=ts_dt)
    hass.states.set(entities.dhw_top_temp, "49.5", last_reported=ts_dt)
    hass.states.set(entities.dhw_bot_temp, "45.0", last_reported=ts_dt)
    hass.states.set(entities.buf_top_temp, "27.5", last_reported=ts_dt)
    hass.states.set(entities.buf_bot_temp, "25.5", last_reported=ts_dt)
    hass.states.set(entities.sonoff_dhw_heater_switch, "off", last_reported=ts_dt)
    hass.states.set(
        entities.sonoff_dhw_power_w,
        "0.0",
        {"unit_of_measurement": "W"},
        last_reported=ts_dt,
    )
    hass.states.set(
        entities.ac_kantoor_climate,
        "off",
        {
            "temperature": 20.0,
            "fan_mode": "quiet",
            "fan_modes": ["quiet", "low", "medium"],
            "swing_mode": "lowest",
            "swing_modes": ["lowest", "middle", "highest"],
        },
        last_reported=ts_dt,
    )
    hass.states.set(entities.ac_kantoor_defrosting, "off", last_reported=ts_dt)
    hass.states.set(entities.ac_kantoor_power_w, "0.0", last_reported=ts_dt)
    hass.states.set(entities.outdoor_temp_dak, "6.0", last_reported=ts_dt)
    hass.states.set(entities.epex_price_eur_kwh, "0.18", last_reported=ts_dt)
    hass.states.set(entities.workday_sensor, "on", last_reported=ts_dt)


def _make_telemetry(
    ts_utc: int = 1_770_000_000, **overrides: Any
) -> l2.ExecutionTelemetry:
    """Build a valid default `ExecutionTelemetry` with targeted overrides."""
    dhw_map: dict[str, str] = {
        "wp_threeway_valve": "threeway_valve",
        "wp_internal_heater_on": "wp_internal_heater_on",
        "heishamon_dhw_target_c": "heishamon_dhw_target_c",
        "t_dhw_top_c": "t_top_c",
        "t_dhw_bot_c": "t_bot_c",
        "t_dhw_ntc_c": "t_ntc_c",
        "dhw_top_fresh": "top_fresh",
        "dhw_ntc_fresh": "ntc_fresh",
        "sonoff_heater_on": "sonoff_heater_on",
        "sonoff_power_w": "sonoff_power_w",
    }
    dhw_fields: dict[str, Any] = {
        "t_top_c": 48.0,
        "t_bot_c": 44.0,
        "t_ntc_c": 47.0,
        "top_fresh": True,
        "ntc_fresh": True,
        "threeway_valve": "Room",
        "heishamon_dhw_target_c": 52.0,
        "sonoff_heater_on": False,
        "wp_internal_heater_on": False,
        "sonoff_power_w": 0.0,
    }
    remaining = dict(overrides)
    explicit_dhw = remaining.pop("dhw", None)
    for flat_k, dhw_k in dhw_map.items():
        if flat_k in remaining:
            dhw_fields[dhw_k] = remaining.pop(flat_k)
    dhw_state = (
        explicit_dhw
        if isinstance(explicit_dhw, l2.DhwLiveState)
        else l2.DhwLiveState(**dhw_fields)
    )
    base: dict[str, Any] = {
        "ts_utc": ts_utc,
        "heishamon_online": True,
        "wp_heating_mode": "direct",
        "wp_compressor_freq_hz": 0.0,
        "wp_outlet_temp_c": 27.0,
        "wp_inlet_temp_c": 25.0,
        "wp_z1_hvac_mode": "off",
        "wp_z1_target_temp_c": 27,
        "wp_operating_mode": "Heat only",
        "wp_defrosting": False,
        "wp_cooling_active": False,
        "t_buf_top_raw_c": 26.5,
        "t_buf_bot_raw_c": 24.5,
        "dhw": dhw_state,
        "ec_pump_on": False,
        "valve_open_by_zone": {zk: False for zk in l2.CANONICAL_ZONE_KEYS},
        "offline_manifolds": frozenset(),
        "t_air_by_zone": {zk: 20.0 for zk in l2.CANONICAL_ZONE_KEYS},
        "t_surface_wk_c": 23.0,
        "t_floor_wk_c": 23.5,
        "t_floor_kt_c": 21.0,
        "t_floor_proxies_c": {},
        "ac_hvac_mode": "off",
        "ac_target_temp_c": 20.0,
        "ac_fan_mode": "quiet",
        "ac_swing_mode": "lowest",
        "ac_defrosting": False,
    }
    base.update(remaining)
    return l2.ExecutionTelemetry(**base)


def _make_desired(**overrides: Any) -> l2.DesiredActuatorState:
    """Build a default `DesiredActuatorState` with targeted overrides."""
    base: dict[str, Any] = {
        "wp_z1_mode": "off",
        "wp_z1_target_c": 27,
        "wp_operating_mode": "heat_only",
        "wp_force_dhw": False,
        "wp_dhw_target_c": 52.0,
        "ec_pump_on": False,
        "valve_open_by_zone": {zk: False for zk in l2.CANONICAL_ZONE_KEYS},
        "sonoff_heater_on": False,
        "mhi_ac": l2.MhiAcCommand(hvac_mode="off"),
    }
    base.update(overrides)
    return l2.DesiredActuatorState(**base)


def _make_populated_snapshot(
    coord: coord_mod.BetonBatterijCoordinator, now_utc: int
) -> snapshot.CoordinatorSnapshot:
    """Build a richly populated typed `CoordinatorSnapshot` for UI rendering."""
    eff_mode = l2.EffectiveModeSnapshot(
        configured_mode=l2.SystemMode.SLIM,
        effective_mode=l2.SystemMode.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=l2.ReasonCode.EPEX_CHARGING,
    )
    slots = tuple(
        l2.PlanSlot(
            ts_utc=now_utc + k * const.DT_PLAN_S,
            wp_active=(k < 4),
            t_sup_c=29 if k < 4 else None,
            buffer_harvest_active=False,
            dhw_reserved=(k in (8, 9, 10)),
            p_kaal_eur_kwh=0.14 + 0.01 * (k % 5),
            predicted_cop_cv=4.1,
            predicted_t_air_c=20.2,
            predicted_t_floor_c=23.4,
            predicted_t_surface_c=22.9,
            predicted_t_buf_c=28.0,
            q_fh_wk_w=1600.0 if k < 4 else 400.0,
            e_th_wp_kwh=0.9 if k < 4 else 0.0,
            e_el_total_kwh=0.22 if k < 4 else 0.0,
            slot_cost_ct=3.1 if k < 4 else 0.0,
            eff_heat_ct_kwh=3.4,
            legionella_planned=(k == 12),
        )
        for k in range(48)
    )
    day_plan = l2.DayPlan(
        created_ts_utc=now_utc,
        mode=eff_mode,
        param_epoch=1,
        hysteresis_kept_previous=False,
        candidates_evaluated=18,
        compute_time_ms=12.4,
        objective=l2.ObjectiveBreakdown(
            total_ct=120.0,
            energy_ct=95.0,
            cold_ct=10.0,
            warm_ct=5.0,
            switch_ct=10.0,
            terminal_value_ct=0.0,
            lambda_term_ct_kwh_th=4.2,
        ),
        blocks=(l2.HeatingBlock(0, 4, 29),),
        slots=slots,
        eff_heat_now_ct_kwh=3.4,
        best_block_eff_heat_ct_kwh=3.4,
        best_block_start_utc=now_utc,
    )
    dhw_block = l2.ScheduledBlock(
        8, 11, now_utc + 8 * const.DT_PLAN_S, now_utc + 11 * const.DT_PLAN_S
    )
    dhw_plan = l2.DhwPlan(
        action="schedule_wp",
        reason=l2.ReasonCode.DHW_PLANNED,
        target_temp_c=52.0,
        guest_mode_active=False,
        block=dhw_block,
        estimated_start_temp_c=47.0,
        estimated_energy_th_kwh=2.4,
        estimated_cop=2.8,
        estimated_cost_eur=0.19,
    )
    leg_plan = l2.LegionellaPlan(
        action="schedule_sonoff",
        reason=l2.ReasonCode.LEGIONELLA_PLANNED,
        block=l2.ScheduledBlock(
            12,
            14,
            now_utc + 12 * const.DT_PLAN_S,
            now_utc + 14 * const.DT_PLAN_S,
        ),
        cutoff_temp_c=62.0,
        last_60c_utc=now_utc - 6 * 86_400,
        due_deadline_utc=now_utc + 86_400,
    )
    battery = l2.BatteryChargeTelemetry(
        soc_pct=62.0,
        usable_kwh=6.4,
        max_usable_kwh=10.3,
        t_floor_now_c=23.4,
        t_floor_empty_eff_c=21.0,
        t_floor_max_eff_c=25.0,
        t_floor_max_pvc_c=28.0,
        gamma_surf_wk=0.65,
        coast_hours=7.5,
        coast_horizon_capped=False,
        peak_coast_t_air_c=20.6,
    )
    zone_intents = {
        zk: l2.ZoneIntent(
            zone_key=zk,
            kind=(
                l2.ValveIntentKind.PREHEAT_EPEX
                if zk is l2.ZoneKey.WK
                else l2.ValveIntentKind.OFF
            ),
            valve_open=(zk is l2.ZoneKey.WK),
            t_set_display_c=20.0,
            t_set_internal_c=20.8 if zk is l2.ZoneKey.WK else 20.0,
            reason=(
                l2.ReasonCode.EPEX_CHARGING
                if zk is l2.ZoneKey.WK
                else l2.ReasonCode.ON_TARGET
            ),
        )
        for zk in l2.CANONICAL_ZONE_KEYS
    }
    office_intent = l2.OfficeAcIntent(
        mode=l2.OfficeMode.AC_PREHEAT,
        hvac_mode="heat",
        target_temp_c=21.0,
        fan_mode="medium",
        reason=l2.ReasonCode.OFFICE_AC_PREHEAT,
    )
    control_intent = l2.ControlIntent(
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
        zone_intents=zone_intents,
        office_ac_intent=office_intent,
    )
    step_plan = l2.ActuatorStepPlan(
        fsm_state=l2.ExecutionState.CV_RUNNING,
        desired=_make_desired(
            wp_z1_mode="heat",
            wp_z1_target_c=29,
            ec_pump_on=True,
            valve_open_by_zone={
                zk: (zk is l2.ZoneKey.WK) for zk in l2.CANONICAL_ZONE_KEYS
            },
        ),
        eeprom_writes_24h=6,
    )
    kpi = l2.KpiSnapshot(
        day_local="2026-02-02",
        epex_weighted_ct_kwh=14.5,
        epex_day_avg_ct_kwh=19.0,
        epex_delta_ct_kwh=-4.5,
        epex_savings_pct=23.7,
        epex_weighted_7d_ct_kwh=15.2,
        epex_day_avg_7d_ct_kwh=18.8,
        epex_savings_7d_pct=19.1,
        starts_today=3,
        starts_7d_avg=3.4,
        comfort_active_pct=96.5,
        comfort_wk_pct=98.0,
        comfort_active_7d_pct=95.0,
        comfort_wk_7d_pct=97.0,
        comfort_measured_quarters=32,
        comfort_per_zone_pct={l2.ZoneKey.WK: 98.0},
    )
    live_zones = {
        zk: l2.ZoneLiveState(
            zone_key=zk,
            t_air_c=20.1,
            sensor_stale=False,
            manifold_offline=False,
            valve_open=(zk is l2.ZoneKey.WK),
        )
        for zk in l2.CANONICAL_ZONE_KEYS
    }
    return snapshot.CoordinatorSnapshot(
        wk=coord.engine.get_zone_snapshot("wk"),
        kt=coord.engine.get_zone_snapshot("kt"),
        mode=eff_mode,
        forecast_quality=l2.ForecastQuality.FULL,
        fit_sensor_generation=1,
        auto_calibrate_enabled=True,
        ringbuffer_rows=12,
        active_control=False,
        comfort_value_ct_per_c2h=25.0,
        guests_active=False,
        guests_until_utc=None,
        vacation_return_utc=None,
        day_plan=day_plan,
        battery_charge=battery,
        dhw_plan=dhw_plan,
        legionella_plan=leg_plan,
        control_intent=control_intent,
        step_plan=step_plan,
        kpi=kpi,
        active_problem_codes=(),
        active_override_zones=(),
        mhi_override_active=False,
        heartbeat_utc=now_utc,
        status_summary_nl="[Sturing uit] Voorverwarmen op goedkope stroom (29 °C)",
        last_legionella_60c_utc=now_utc - 6 * 86_400,
        dhw_active=False,
        legionella_active=False,
        zone_live_states=MappingProxyType(live_zones),
    )


async def _collect_all_entities(
    hass: _FakeHass, entry: ha.ConfigEntry
) -> tuple[dict[str, list[Any]], list[Any]]:
    """Invoke `async_setup_entry` on all 8 BetonBatterij platforms."""
    platform_mods: tuple[tuple[str, Any], ...] = (
        ("sensor", sensor),
        ("switch", switch),
        ("button", button),
        ("climate", climate),
        ("number", number),
        ("select", select),
        ("datetime", dt_platform),
        ("binary_sensor", binary_sensor),
    )
    by_platform: dict[str, list[Any]] = {}
    all_entities: list[Any] = []
    for plat_name, mod in platform_mods:
        bucket: list[Any] = []

        def _add(
            entities: Any,
            *,
            update_before_add: bool = False,
            _bucket: list[Any] = bucket,
        ) -> None:
            del update_before_add
            _bucket.extend(list(entities))

        await mod.async_setup_entry(hass, entry, _add)
        by_platform[plat_name] = bucket
        all_entities.extend(bucket)
    return by_platform, all_entities


def _exercise_entity(ent: Any) -> None:
    """Read all public HA properties on `ent` to ensure snapshot-safe render."""
    for attr in (
        "unique_id",
        "entity_id",
        "device_info",
        "available",
        "native_value",
        "is_on",
        "current_option",
        "options",
        "hvac_mode",
        "hvac_action",
        "native_temperature_unit",
        "native_current_temperature",
        "native_target_temperature",
        "current_temperature",
        "target_temperature",
        "preset_mode",
        "extra_state_attributes",
    ):
        if hasattr(ent, attr):
            getattr(ent, attr)


# ============================================================================
# 1. Entity Inventory, 18 Frozen L1 IDs, 11 Devices & Snapshot Rendering
# ============================================================================


def test_entity_inventory_frozen_l1_ids_11_devices_and_snapshot_rendering() -> None:
    """Verify 49 entities, 8 platforms, 11 devices, 18 L1 IDs & clean render."""

    async def _run() -> None:
        now_utc = 1_770_000_000
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc)
        entry = _make_entry("inv_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        entry.runtime_data = coord
        coord.async_set_updated_data(coord._build_snapshot())
        hub_device_id = await async_register_hub_device(hass, entry)
        assert isinstance(hub_device_id, str)
        assert hub_device_id
        coord.hub_device_id = hub_device_id

        assert len(PLATFORMS) == 8
        by_plat, all_ents = await _collect_all_entities(hass, entry)

        assert {k: len(v) for k, v in by_plat.items()} == {
            "sensor": 24,
            "switch": 3,
            "button": 5,
            "climate": 9,
            "number": 1,
            "select": 1,
            "datetime": 2,
            "binary_sensor": 4,
        }
        assert len(all_ents) == 49

        uids = [ent.unique_id for ent in all_ents]
        eids = [ent.entity_id for ent in all_ents]
        assert len(set(uids)) == 49
        assert len(set(eids)) == 49
        assert FROZEN_LAYER1_UNIQUE_IDS.issubset(set(uids))

        # Verify exactly 11 HA devices: 1 Hub + 1 DHW + 9 Zones
        devices: dict[tuple[str, str], Mapping[str, Any]] = {}
        for ent in all_ents:
            dinfo = ent.device_info
            assert dinfo is not None
            idents = tuple(dinfo["identifiers"])
            assert len(idents) == 1
            devices[idents[0]] = dinfo

        hub_id = (const.DOMAIN, "inv_entry")
        dhw_id = (const.DOMAIN, "inv_entry_dhw")
        assert len(devices) == 11
        assert all("via_device" not in dinfo for dinfo in devices.values())
        assert hub_id in devices
        assert "via_device_id" not in devices[hub_id]
        assert dhw_id in devices
        assert devices[dhw_id]["via_device_id"] == hub_device_id
        for zk in const.CANONICAL_ZONE_KEYS:
            z_id = (const.DOMAIN, f"inv_entry_zone_{zk}")
            assert z_id in devices
            assert devices[z_id]["via_device_id"] == hub_device_id

        # L1 wk/kt sensors share exact same zone sub-devices as climate entities
        by_eid = {ent.entity_id: ent for ent in all_ents}
        assert (
            by_eid["sensor.kantoor_geschatte_vloertemperatuur"].device_info[
                "identifiers"
            ]
            == by_eid["climate.betonbatterij_kantoor"].device_info["identifiers"]
        )
        assert (
            by_eid["sensor.woonkamer_geschatte_vloertemperatuur"].device_info[
                "identifiers"
            ]
            == by_eid["climate.betonbatterij_wk"].device_info["identifiers"]
        )

        # Render all 49 entities against minimal AND richly populated snapshots
        for ent in all_ents:
            await ent.async_added_to_hass()
            _exercise_entity(ent)

        coord.async_set_updated_data(_make_populated_snapshot(coord, now_utc))
        for ent in all_ents:
            ent._handle_coordinator_update()
            _exercise_entity(ent)

        # Status sensor exposes Option A keys with `fsm_details["active_control"]`.
        status_ent = by_eid["sensor.betonbatterij_status"]
        assert set(status_ent.extra_state_attributes.keys()) == {
            "fsm_details",
            "fsm_state",
            "eeprom_writes_24h",
            "zone_summary",
            "forecast_quality",
        }
        assert (
            status_ent.extra_state_attributes["fsm_details"]["active_control"] is False
        )
        assert "switch.betonbatterij_actieve_sturing" in by_eid

        # `format_hub_status_nl` uses `"[Sturing uit] "` prefix iff not active_control.
        pop = coord.data
        msg_off = status_formatting.format_hub_status_nl(
            pop.mode,
            pop.day_plan,
            pop.dhw_plan,
            pop.legionella_plan,
            pop.step_plan,
            active_control=False,
        )
        msg_on = status_formatting.format_hub_status_nl(
            pop.mode,
            pop.day_plan,
            pop.dhw_plan,
            pop.legionella_plan,
            pop.step_plan,
            active_control=True,
        )
        assert msg_off.startswith("[Sturing uit] ")
        assert not msg_on.startswith("[Sturing uit] ")
        assert msg_off == f"[Sturing uit] {msg_on}"

        # Verify Recorder hygiene & 300 s heartbeat throttling
        hb: sensor.BetonBatterijHeartbeatSensor = by_eid[
            "sensor.betonbatterij_heartbeat"
        ]
        hb_fresh = sensor.BetonBatterijHeartbeatSensor(coord, "inv_entry")
        assert hb_fresh.evaluate_heartbeat(now_utc, 1000.0) is True
        assert hb_fresh.evaluate_heartbeat(now_utc + 60, 1060.0) is False
        assert hb_fresh.evaluate_heartbeat(now_utc + 300, 1300.0) is True
        assert hb_fresh.write_count == 2
        assert "slots" in by_eid["sensor.betonbatterij_dagplan"]._unrecorded_attributes
        assert hb.native_value == datetime.fromtimestamp(now_utc, tz=UTC)

    asyncio.run(_run())


# ============================================================================
# 2. Climate Platform (`climate.py`) — EPEX Preheating, P1-7d, m3 Validation
# ============================================================================


def test_climate_epex_preheating_ux_kantoor_hybrid_and_overrides() -> None:
    """Verify 9 shared translation keys, stable EPEX target, & 23:00 overrides."""

    async def _run() -> None:
        now_utc = 1_770_026_400  # 2026-02-02 10:00 UTC (11:00 local)
        hass = _FakeHass()
        entry = _make_entry("clim_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        entry.runtime_data = coord
        coord.async_set_updated_data(_make_populated_snapshot(coord, now_utc))

        entities: list[climate.BetonBatterijClimateEntity] = []
        await climate.async_setup_entry(hass, entry, entities.extend)
        assert len(entities) == 9
        assert all(
            e.has_entity_name and e.translation_key == "zone_thermostat"
            for e in entities
        )
        by_zone = {e.extra_state_attributes["zone_key"]: e for e in entities}

        # HA 2026.11+ ClimateEntity native_* properties (no deprecated overrides)
        own_climate_attrs = set(climate.BetonBatterijClimateEntity.__dict__)
        for deprecated_attr in (
            "_enable_turn_on_off_backwards_compatibility",
            "_attr_temperature_unit",
            "current_temperature",
            "target_temperature",
        ):
            assert deprecated_attr not in own_climate_attrs

        # EPEX preheating UX: display target stays 20.0 while internal is 20.8
        wk_ent = by_zone["wk"]
        assert wk_ent.native_temperature_unit == ha.UnitOfTemperature.CELSIUS
        assert wk_ent.hvac_mode == ha.HVACMode.HEAT
        assert wk_ent.native_target_temperature == pytest.approx(20.0)
        assert wk_ent.target_temperature == pytest.approx(20.0)
        assert wk_ent.hvac_action == ha.HVACAction.PREHEATING
        assert wk_ent.extra_state_attributes[
            "internal_charge_target_c"
        ] == pytest.approx(20.8)
        assert "office_mode" not in wk_ent.extra_state_attributes

        # Kantoor AC_PREHEAT with closed floor valve -> PREHEATING + office_mode
        kt_ent = by_zone["kantoor"]
        assert kt_ent.hvac_action == ha.HVACAction.PREHEATING
        assert kt_ent.extra_state_attributes["office_mode"] == "ac_preheat"

        # Manual temperature override -> ManualTempOverride expiring at 23:00
        await wk_ent.async_set_temperature(temperature=21.5)
        ovs = coord.runtime_state.overrides.zone_overrides
        assert len(ovs) == 1
        assert isinstance(ovs[0], l2.ManualTempOverride)
        assert ovs[0].target_temp_c == pytest.approx(21.5)

        # Boost preset -> BoostOverride; turn_off -> ManualOffOverride
        await kt_ent.async_set_preset_mode("boost")
        assert any(
            isinstance(o, l2.BoostOverride) and o.zone_key is l2.ZoneKey.KANTOOR
            for o in coord.runtime_state.overrides.zone_overrides
        )
        await wk_ent.async_turn_off()
        off_ovs = [
            o
            for o in coord.runtime_state.overrides.zone_overrides
            if isinstance(o, l2.ManualOffOverride) and o.zone_key is l2.ZoneKey.WK
        ]
        assert len(off_ovs) == 1
        assert isinstance(off_ovs[0].expires_at_utc, int)
        assert off_ovs[0].expires_at_utc > off_ovs[0].set_at_utc
        await coord.async_shutdown()

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("eff_mode", "cooling_active", "reason"),
    [
        (l2.SystemMode.ZOMER, False, l2.ReasonCode.SUMMER),
        (l2.SystemMode.SLIM, True, l2.ReasonCode.WP_COOLING),
    ],
)
def test_climate_p1_7d_summer_and_cool_off_rejects_ghost_overrides(
    eff_mode: l2.SystemMode,
    *,
    cooling_active: bool,
    reason: l2.ReasonCode,
) -> None:
    """Fix P1-7d: Summer/Cool exposes HVACMode.OFF & blocks ghost overrides."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        hass = _FakeHass()
        entry = _make_entry("p1_7d_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        snap = replace(
            _make_populated_snapshot(coord, now_utc),
            mode=l2.EffectiveModeSnapshot(
                configured_mode=eff_mode,
                effective_mode=eff_mode,
                cooling_active=cooling_active,
                manual_summer_lock=(eff_mode is l2.SystemMode.ZOMER),
                reason=reason,
            ),
        )
        coord.async_set_updated_data(snap)
        ent = climate.BetonBatterijClimateEntity(coord, "p1_7d_entry", l2.ZoneKey.WK)

        assert ent.hvac_mode == ha.HVACMode.OFF
        assert ent.hvac_action == ha.HVACAction.OFF
        assert ent.target_temperature is None
        assert ent.preset_mode == "none"

        with pytest.raises(ha.ServiceValidationError):
            await ent.async_set_temperature(temperature=21.0)
        with pytest.raises(ha.ServiceValidationError):
            await ent.async_set_hvac_mode(ha.HVACMode.HEAT)
        with pytest.raises(ha.ServiceValidationError):
            await ent.async_turn_on()
        with pytest.raises(ha.ServiceValidationError):
            await ent.async_set_preset_mode("boost")

        # Safe no-ops during global stop must not create ghost overrides
        await ent.async_set_hvac_mode(ha.HVACMode.OFF)
        await ent.async_set_preset_mode("none")
        assert coord.runtime_state.overrides.zone_overrides == ()
        await coord.async_shutdown()

    asyncio.run(_run())


def test_climate_m3_validation_raises_service_validation_error() -> None:
    """Verify m3 validation rejects non-finite temps and invalid modes/presets."""

    async def _run() -> None:
        hass = _FakeHass()
        entry = _make_entry("m3_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        coord.async_set_updated_data(coord._build_snapshot())
        ent = climate.BetonBatterijClimateEntity(coord, "m3_entry", l2.ZoneKey.WK)

        with pytest.raises(ha.ServiceValidationError):
            await ent.async_set_temperature(temperature=float("nan"))
        with pytest.raises(ha.ServiceValidationError):
            await ent.async_set_temperature(temperature="warm")
        with pytest.raises(ha.ServiceValidationError):
            await ent.async_set_temperature(hvac_mode="cool")
        with pytest.raises(ha.ServiceValidationError):
            await ent.async_set_hvac_mode(ha.HVACMode.COOL)
        with pytest.raises(ha.ServiceValidationError):
            await ent.async_set_preset_mode("eco")

    asyncio.run(_run())


# ============================================================================
# 3. Controls & Switches (`switch`, `select`, `number`, `datetime`, `button`)
# ============================================================================


def test_controls_actieve_sturing_logees_p1_7b_vakantie_p1_7c_and_buttons() -> None:
    """Verify fail-safe Active Control, P1-7b guests, P1-7c vacation, & Hub UI."""

    async def _run() -> None:
        hass = _FakeHass()
        entry = _make_entry("ctrl_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        coord.async_set_updated_data(coord._build_snapshot())

        # Active Control switch: never RestoreEntity, defaults fail-safe OFF
        assert not issubclass(
            switch.BetonBatterijActieveSturingSwitch, ha.RestoreEntity
        )
        sw_none = switch.BetonBatterijActieveSturingSwitch(
            SimpleNamespace(data=None),  # type: ignore[arg-type]
            "ctrl_entry",
        )
        assert sw_none.is_on is False
        sw_active = switch.BetonBatterijActieveSturingSwitch(coord, "ctrl_entry")
        assert sw_active.entity_id == "switch.betonbatterij_actieve_sturing"
        assert sw_active.unique_id == "ctrl_entry_actieve_sturing"
        assert sw_active.is_on is False
        await sw_active.async_turn_on()
        assert sw_active.is_on is True
        assert coord.runtime_state.active_control is True
        await sw_active.async_turn_off()
        assert sw_active.is_on is False
        assert coord.runtime_state.active_control is False

        # P1-7b: switch.logees preserves guests_until_utc when turning ON
        sw_guests = switch.BetonBatterijLogeesSwitch(coord, "ctrl_entry")
        dt_guests = dt_platform.BetonBatterijLogeesTotDateTime(coord, "ctrl_entry")
        future_dt = datetime.now(UTC).replace(microsecond=0) + timedelta(days=3)
        await dt_guests.async_set_value(future_dt)
        assert sw_guests.is_on is True
        assert dt_guests.native_value == future_dt

        # Calling turn_on on switch.logees must preserve guests_until_utc
        await sw_guests.async_turn_on()
        assert sw_guests.is_on is True
        assert dt_guests.native_value == future_dt

        # Turning off disables guests; pre-existing until_utc is preserved on ON
        await sw_guests.async_turn_off()
        assert sw_guests.is_on is False
        assert dt_guests.native_value is None

        coord.runtime_state = replace(
            coord.runtime_state,
            mode=replace(
                coord.runtime_state.mode,
                guests_active=False,
                guests_until_utc=int(future_dt.timestamp()),
            ),
        )
        coord.async_set_updated_data(coord._build_snapshot())
        await sw_guests.async_turn_on()
        assert sw_guests.is_on is True
        assert dt_guests.native_value == future_dt

        # P1-7c: datetime.vakantie_terugkeer sets future and clears via past/None
        dt_vac = dt_platform.BetonBatterijVakantieTerugkeerDateTime(coord, "ctrl_entry")
        ret_dt = datetime.now(UTC).replace(microsecond=0) + timedelta(days=5)
        await dt_vac.async_set_value(ret_dt)
        assert dt_vac.native_value == ret_dt

        past_dt = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
        await dt_vac.async_set_value(past_dt)
        assert dt_vac.native_value is None

        await dt_vac.async_set_value(ret_dt)
        await coord.async_set_vacation_return(None)
        assert dt_vac.native_value is None

        with pytest.raises(ha.ServiceValidationError):
            await dt_vac.async_set_value("not-a-dt")  # type: ignore[arg-type]

        # Select (systeem_modus), Number (comfort_waarde), Button (terug_op_slim)
        sel_mode = select.BetonBatterijSysteemModusSelect(coord, "ctrl_entry")
        assert sel_mode.options == ["slim", "afwezig", "zomer"]
        assert set(sel_mode.extra_state_attributes.keys()) == {
            "effective_mode",
            "manual_summer_lock",
        }
        await sel_mode.async_select_option("afwezig")
        assert sel_mode.current_option == "afwezig"
        await sel_mode.async_select_option("slim")
        assert sel_mode.current_option == "slim"
        with pytest.raises(ha.ServiceValidationError):
            await sel_mode.async_select_option("basis")
        with pytest.raises(ha.ServiceValidationError):
            await sel_mode.async_select_option("invalid_mode")

        num_comfort = number.BetonBatterijComfortWaardeNumber(coord, "ctrl_entry")
        await num_comfort.async_set_native_value(50.0)
        assert num_comfort.native_value == pytest.approx(50.0)
        assert num_comfort.extra_state_attributes["active_preset"] == "strak"
        with pytest.raises(ha.ServiceValidationError):
            await num_comfort.async_set_native_value(float("nan"))

        await coord.async_set_zone_override(l2.ZoneKey.WK, 21.5)
        assert len(coord.runtime_state.overrides.zone_overrides) == 1
        btn_reset = button.BetonBatterijTerugOpSlimButton(coord, "ctrl_entry")
        await btn_reset.async_press()
        assert coord.runtime_state.overrides.zone_overrides == ()
        await coord.async_shutdown()

    asyncio.run(_run())


# ============================================================================
# 4. ConfigFlow & 4-Menu OptionsFlow (`config_flow.py`) — Merge & P1-7a
# ============================================================================


def test_config_and_options_flow_merge_archetypes_validation_and_p1_7a() -> None:
    """Verify 4-menu OptionsFlow, partial merge, P1-7a SSOT, and validation."""

    async def _run() -> None:
        # 1-click ConfigFlow seeds all 10 rotameter flow rates
        cflow = config_flow.BetonBatterijConfigFlow()
        res_form = await cflow.async_step_user(None)
        assert res_form["type"] == "form"
        assert res_form["step_id"] == "user"
        res_created = await cflow.async_step_user({})
        assert res_created["type"] == "create_entry"
        for g in const.ALL_HYDRAULIC_GROUPS:
            assert const.FLOW_OPTION_KEYS[g] in res_created["options"]

        # 4-menu OptionsFlow init
        entry = _make_entry("opt_entry", options=res_created["options"])
        oflow = config_flow.BetonBatterijOptionsFlow(entry)
        menu = await oflow.async_step_init()
        assert menu["type"] == "menu"
        assert menu["menu_options"] == [
            "zones",
            "hydraulics",
            "comfort_and_seasons",
            "hardware_limits",
        ]

        # Archetype field visibility + P1-7a/Strategy-B absence across schemas
        def _schema_keys(schema: Any) -> set[str]:
            return {
                (k.schema if hasattr(k, "schema") else str(k)) for k in schema.schema
            }

        wk_schema = config_flow.build_zone_edit_schema("wk")
        wk_keys = _schema_keys(wk_schema)
        bad_keys = _schema_keys(config_flow.build_zone_edit_schema("badkamer"))
        kt_keys = _schema_keys(config_flow.build_zone_edit_schema("kantoor"))
        w1_keys = _schema_keys(config_flow.build_zone_edit_schema("werkkamer_1e"))
        log_keys = _schema_keys(config_flow.build_zone_edit_schema("logeerkamer"))
        assert "use_workday" not in wk_keys
        assert "bathroom_bonus_enabled" not in wk_keys
        assert "preheat_rate_c_per_h" not in wk_keys
        assert "unmodeled_heat_rate_c_per_h" not in wk_keys
        assert "bathroom_bonus_enabled" in bad_keys
        assert "preheat_rate_c_per_h" in bad_keys
        assert "use_workday" not in bad_keys
        assert "use_workday" in kt_keys
        assert "preheat_rate_c_per_h" not in kt_keys
        assert {"use_workday", "preheat_rate_c_per_h"}.issubset(w1_keys)
        assert "preheat_rate_c_per_h" in log_keys
        assert "use_workday" not in log_keys

        # 15.0 °C lower bound enforced on comfort/inactive/away temperatures
        valid_min = wk_schema(
            {
                "comfort_temp_c": 15.0,
                "inactive_temp_c": 15.0,
                "away_temp_c": 15.0,
            }
        )
        assert valid_min["away_temp_c"] == pytest.approx(15.0)
        for field_name in ("comfort_temp_c", "inactive_temp_c", "away_temp_c"):
            below_min = {
                "comfort_temp_c": 18.0,
                "inactive_temp_c": 17.0,
                "away_temp_c": 15.5,
                field_name: 14.9,
            }
            with pytest.raises(vol.Invalid):
                wk_schema(below_min)

        comfort_keys = _schema_keys(config_flow.build_comfort_and_seasons_schema())
        assert const.CONF_OPTIMIZATION_GOAL in comfort_keys
        all_opt_keys = (
            _schema_keys(config_flow.build_hydraulics_options_schema())
            | comfort_keys
            | _schema_keys(config_flow.build_hardware_limits_schema())
            | wk_keys
            | bad_keys
            | w1_keys
        )
        # Fix P1-7a + Strategy A only: no dual-SoT or dead Strategy-B fields
        for forbidden in (
            const.CONF_COMFORT_VALUE_CT_H,
            "comfort_waarde",
            "auto_calibrate",
            "auto_calibrate_enabled",
            "fixed_supply_temp_c",
        ):
            assert forbidden not in all_opt_keys
        assert not any(k.startswith("flow_cap_") for k in all_opt_keys)

        # Validation: away <= inactive <= comfort
        await oflow.async_step_zones({"zone_key": "wk"})
        bad_temp = await oflow.async_step_zone_edit(
            {
                "comfort_temp_c": 19.0,
                "inactive_temp_c": 20.5,
                "away_temp_c": 16.0,
            }
        )
        assert bad_temp["type"] == "form"
        assert bad_temp["errors"]["base"] == "invalid_zone_temperatures"

        # Save valid zone edit, then save hardware_limits -> preserves zone edit
        ok_zone = await oflow.async_step_zone_edit(
            {
                "comfort_temp_c": 21.0,
                "inactive_temp_c": 18.0,
                "away_temp_c": 15.5,
                "schedule_entity_id": "schedule.woonkamer",
            }
        )
        assert ok_zone["type"] == "create_entry"
        entry.options = dict(ok_zone["data"])

        # Hardware limits validation (dhw_guest < dhw_base rejected)
        bad_hw = await oflow.async_step_hardware_limits(
            {
                const.CONF_EEPROM_MIN_INTERVAL_S: 900,
                const.CONF_EEPROM_DAILY_CAP: 40,
                const.CONF_DHW_BASE_TARGET_C: 55.0,
                const.CONF_DHW_GUEST_TARGET_C: 52.0,
                const.CONF_LEGIONELLA_CUTOFF_C: 62.0,
                const.CONF_WATCHDOG_FALLBACK_T_SUP_C: 27,
            }
        )
        assert bad_hw["errors"][const.CONF_DHW_GUEST_TARGET_C] == (
            "invalid_dhw_targets"
        )

        # Comfort & seasons validation (summer_exit >= summer_enter rejected)
        bad_sum = await oflow.async_step_comfort_and_seasons(
            {
                const.CONF_OPTIMIZATION_GOAL: "epex",
                const.CONF_BATHROOM_BONUS_DELTA_C: 1.5,
                const.CONF_SOLO_UPPER_DEFICIT_C: 0.6,
                const.CONF_SUMMER_ENTER_C: 15.0,
                const.CONF_SUMMER_EXIT_C: 15.0,
                const.CONF_SUMMER_EXIT_WK_DEFICIT_C: 0.8,
            }
        )
        assert bad_sum["errors"][const.CONF_SUMMER_EXIT_C] == (
            "summer_exit_must_be_below_enter"
        )

        # Save comfort_and_seasons with optimization_goal="kwh" and verify persistence
        ok_cs = await oflow.async_step_comfort_and_seasons(
            {
                const.CONF_OPTIMIZATION_GOAL: "kwh",
                const.CONF_BATHROOM_BONUS_DELTA_C: 1.5,
                const.CONF_SOLO_UPPER_DEFICIT_C: 0.6,
                const.CONF_SUMMER_ENTER_C: 16.0,
                const.CONF_SUMMER_EXIT_C: 14.0,
                const.CONF_SUMMER_EXIT_WK_DEFICIT_C: 0.8,
            }
        )
        assert ok_cs["type"] == "create_entry"
        assert ok_cs["data"][const.CONF_OPTIMIZATION_GOAL] == "kwh"
        entry.options = dict(ok_cs["data"])

        ok_hw = await oflow.async_step_hardware_limits(
            {
                const.CONF_EEPROM_MIN_INTERVAL_S: 1200,
                const.CONF_EEPROM_DAILY_CAP: 35,
                const.CONF_DHW_BASE_TARGET_C: 52.0,
                const.CONF_DHW_GUEST_TARGET_C: 58.0,
                const.CONF_LEGIONELLA_CUTOFF_C: 62.5,
                const.CONF_WATCHDOG_FALLBACK_T_SUP_C: 28,
            }
        )
        assert ok_hw["type"] == "create_entry"
        merged = ok_hw["data"]
        # Sibling options from hydraulics, zones & comfort_and_seasons preserved intact
        assert merged[const.CONF_ZONE_SETTINGS]["wk"]["comfort_temp_c"] == 21.0
        assert merged[const.OPT_FLOW_WK_L_MIN] == pytest.approx(5.0)
        assert merged[const.CONF_OPTIMIZATION_GOAL] == "kwh"
        assert merged[const.CONF_DHW_GUEST_TARGET_C] == pytest.approx(58.0)

        # P1-7a: async_reload_options preserves UI SSOT
        # (comfort, auto_cal, active_control) and loads optimization_goal="kwh"
        hass = _FakeHass()
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_set_comfort_value(75.0)
        await coord.async_set_auto_calibrate(enabled=False, persist=False)
        await coord.async_set_active_control(enabled=True)
        await coord.async_reload_options(merged)
        assert coord.runtime_state.mode.comfort_value_ct_per_c2h == pytest.approx(75.0)
        assert coord.auto_calibrate_enabled is False
        assert coord.runtime_state.active_control is True
        assert coord.planner_options.optimization_goal is l2.OptimizationGoal.KWH
        assert coord.planner_options.dhw_guest_target_c == pytest.approx(58.0)
        await coord.async_shutdown()

    asyncio.run(_run())


# ============================================================================
# 5. ActuatorAdapter (`ha_bridge/actuators.py`) — Strategy A & Single-Point Gate
# ============================================================================


def test_actuator_adapter_active_control_gate_and_strategy_a_dispatch() -> None:
    """Verify single-point `active_control` gate (0 HA calls) + Strategy A order."""

    async def _run() -> None:
        hass = _FakeHass()
        now_utc = 1_770_000_000
        _seed_healthy_house(hass, now_utc)
        adapter = actuators.ActuatorAdapter(hass, house_config.HOUSE_ENTITIES)  # type: ignore[arg-type]
        assert actuators.__all__ == ["ActuatorAdapter"]
        tel = _make_telemetry(
            ts_utc=now_utc,
            wp_z1_hvac_mode="off",
            wp_operating_mode="Heat only",
            sonoff_heater_on=True,
            ec_pump_on=False,
        )
        plan_dhw = l2.ActuatorStepPlan(
            fsm_state=l2.ExecutionState.DHW_RUNNING,
            desired=_make_desired(
                wp_operating_mode="heat_dhw",
                wp_force_dhw=True,
                wp_dhw_target_c=56.0,
                sonoff_heater_on=False,
            ),
            wp_operating_mode_cmd="heat_dhw",
            wp_force_dhw_cmd=True,
            wp_dhw_target_cmd=56,
            sonoff_cmd=False,
            eeprom_writes_24h=3,
        )

        # Single-point gate: default and explicit active_control=False -> 0 HA calls!
        failed_default = await adapter.async_apply(plan_dhw, live_telemetry=tel)
        assert failed_default == frozenset()
        assert hass.services.calls == []
        failed_off = await adapter.async_apply(
            plan_dhw, live_telemetry=tel, active_control=False
        )
        assert failed_off == frozenset()
        assert hass.services.calls == []

        # Live Strategy A dispatch: Sonoff off -> operating_mode_state -> force_dhw
        failed_live = await adapter.async_apply(
            plan_dhw, live_telemetry=tel, active_control=True
        )
        assert failed_live == frozenset()
        call_keys = [
            (dom, srv, data.get("entity_id"))
            for dom, srv, data, _ in hass.services.calls
        ]
        assert call_keys == [
            (
                "switch",
                "turn_off",
                house_config.HOUSE_ENTITIES.sonoff_dhw_heater_switch,
            ),
            ("select", "select_option", house_config.HOUSE_ENTITIES.wp_operating_mode),
            ("switch", "turn_on", house_config.HOUSE_ENTITIES.wp_force_dhw_switch),
            (
                "water_heater",
                "set_temperature",
                house_config.HOUSE_ENTITIES.wp_water_heater,
            ),
        ]
        # Verify heatpump_state is never called and Strategy A option resolved
        assert hass.services.calls[1][2]["option"] == "Heat+DHW"
        assert all(
            "heatpump_state" not in str(data) for _, _, data, _ in hass.services.calls
        )

        # Verify DHW safe (`Heat only`) dispatches BEFORE Sonoff ON
        hass.services.calls.clear()
        plan_leg = l2.ActuatorStepPlan(
            fsm_state=l2.ExecutionState.IDLE_OFF,
            desired=_make_desired(wp_operating_mode="heat_only", sonoff_heater_on=True),
            wp_operating_mode_cmd="heat_only",
            sonoff_cmd=True,
        )
        failed_leg = await adapter.async_apply(
            plan_leg,
            live_telemetry=_make_telemetry(wp_operating_mode="Heat+DHW"),
            active_control=True,
        )
        assert failed_leg == frozenset()
        leg_order = [
            (dom, srv, data.get("entity_id"))
            for dom, srv, data, _ in hass.services.calls
        ]
        assert leg_order == [
            ("select", "select_option", house_config.HOUSE_ENTITIES.wp_operating_mode),
            ("switch", "turn_on", house_config.HOUSE_ENTITIES.sonoff_dhw_heater_switch),
        ]

    asyncio.run(_run())


def test_actuator_adapter_p0_3_all_four_hard_dependency_barriers() -> None:
    """Fix P0-3: verify Barriers 1-4 abort dependent steps and report `failed_steps`."""

    async def _run() -> None:
        now_utc = 1_770_000_000
        e = house_config.HOUSE_ENTITIES

        # Barrier 1: Sonoff turn_off fails -> abort WP DHW start (2.8+3 kW mutex)
        hass1 = _FakeHass()
        _seed_healthy_house(hass1, now_utc)
        hass1.services.fail_predicate = lambda dom, srv, data: (
            ha.HomeAssistantError("sonoff offline")
            if (
                dom == "switch"
                and srv == "turn_off"
                and data.get("entity_id") == e.sonoff_dhw_heater_switch
            )
            else None
        )
        ad1 = actuators.ActuatorAdapter(hass1, e)  # type: ignore[arg-type]
        failed1 = await ad1.async_apply(
            l2.ActuatorStepPlan(
                fsm_state=l2.ExecutionState.DHW_RUNNING,
                desired=_make_desired(wp_operating_mode="heat_dhw", wp_force_dhw=True),
                sonoff_cmd=False,
                wp_operating_mode_cmd="heat_dhw",
                wp_force_dhw_cmd=True,
            ),
            live_telemetry=_make_telemetry(sonoff_heater_on=True),
            active_control=True,
        )
        assert failed1 == frozenset({"sonoff_off", "dhw_start"})
        called1 = [(d, s, p.get("entity_id")) for d, s, p, _ in hass1.services.calls]
        assert called1 == [("switch", "turn_off", e.sonoff_dhw_heater_switch)]

        # Barrier 2: EC pump turn_off fails -> abort valve closures (no deadhead)
        hass2 = _FakeHass()
        _seed_healthy_house(hass2, now_utc)
        hass2.services.fail_predicate = lambda dom, srv, data: (
            ha.HomeAssistantError("pump relay stuck")
            if (
                dom == "switch"
                and srv == "turn_off"
                and data.get("entity_id") == e.pump_secondary_switch
            )
            else None
        )
        ad2 = actuators.ActuatorAdapter(hass2, e)  # type: ignore[arg-type]
        failed2 = await ad2.async_apply(
            l2.ActuatorStepPlan(
                fsm_state=l2.ExecutionState.IDLE_OFF,
                desired=_make_desired(ec_pump_on=False),
                ec_pump_cmd=False,
                valve_cmds={l2.ZoneKey.WK: False},
            ),
            live_telemetry=_make_telemetry(
                ec_pump_on=True,
                valve_open_by_zone={
                    zk: (zk is l2.ZoneKey.WK) for zk in l2.CANONICAL_ZONE_KEYS
                },
            ),
            active_control=True,
        )
        assert failed2 == frozenset({"pump_off", "valves_close"})
        called2 = [(d, s, p.get("entity_id")) for d, s, p, _ in hass2.services.calls]
        assert called2 == [("switch", "turn_off", e.pump_secondary_switch)]

        # Barrier 3: Valve turn_on fails & no valve open -> abort EC pump start
        hass3 = _FakeHass()
        _seed_healthy_house(hass3, now_utc)
        hass3.services.fail_predicate = lambda dom, srv, data: (
            ha.HomeAssistantError("valve relay fail")
            if (
                dom == "switch"
                and srv == "turn_on"
                and data.get("entity_id") == [e.valve_bg]
            )
            else None
        )
        ad3 = actuators.ActuatorAdapter(hass3, e)  # type: ignore[arg-type]
        plan_cv = l2.ActuatorStepPlan(
            fsm_state=l2.ExecutionState.CV_RUNNING,
            desired=_make_desired(
                ec_pump_on=True,
                valve_open_by_zone={
                    zk: (zk is l2.ZoneKey.WK) for zk in l2.CANONICAL_ZONE_KEYS
                },
            ),
            valve_cmds={l2.ZoneKey.WK: True},
            ec_pump_cmd=True,
        )
        failed3 = await ad3.async_apply(
            plan_cv,
            live_telemetry=_make_telemetry(ec_pump_on=False),
            active_control=True,
        )
        assert failed3 == frozenset({"valves_open", "pump_on"})
        called3 = [(d, s, p.get("entity_id")) for d, s, p, _ in hass3.services.calls]
        assert called3 == [("switch", "turn_on", [e.valve_bg])]

        # When another valve IS already open, Barrier 3 allows EC pump start
        hass3.services.calls.clear()
        failed3b = await ad3.async_apply(
            plan_cv,
            live_telemetry=_make_telemetry(
                ec_pump_on=False,
                valve_open_by_zone={
                    zk: (zk is l2.ZoneKey.BADKAMER) for zk in l2.CANONICAL_ZONE_KEYS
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

        # Barrier 4: WP DHW safe-mode switch fails -> abort Sonoff ON (mutex)
        hass4 = _FakeHass()
        _seed_healthy_house(hass4, now_utc)
        hass4.services.fail_predicate = lambda dom, srv, data: (
            ha.HomeAssistantError("heishamon offline")
            if (
                dom == "select"
                and srv == "select_option"
                and data.get("entity_id") == e.wp_operating_mode
            )
            else None
        )
        ad4 = actuators.ActuatorAdapter(hass4, e)  # type: ignore[arg-type]
        failed4 = await ad4.async_apply(
            l2.ActuatorStepPlan(
                fsm_state=l2.ExecutionState.IDLE_OFF,
                desired=_make_desired(
                    wp_operating_mode="heat_only", sonoff_heater_on=True
                ),
                wp_operating_mode_cmd="heat_only",
                sonoff_cmd=True,
            ),
            live_telemetry=_make_telemetry(wp_operating_mode="Heat+DHW"),
            active_control=True,
        )
        assert failed4 == frozenset({"dhw_safe", "sonoff_on"})
        called4 = [(d, s, p.get("entity_id")) for d, s, p, _ in hass4.services.calls]
        assert called4 == [("select", "select_option", e.wp_operating_mode)]

    asyncio.run(_run())


# ============================================================================
# 6. State Reader (`ha_bridge/ha_state_reader.py`) — P0-1, P0-4, P0-11, P1-8a
# ============================================================================


def test_ha_state_reader_zone_valves_p0_1_p0_4_p0_11_and_p1_8a() -> None:
    """Verify `zone_valves`, 600 s DHW freshness, AC defrost, None DHW, & ts."""
    now_utc = 1_770_000_000
    hass = _FakeHass()
    e = replace(
        house_config.HOUSE_ENTITIES,
        zone_valves_overrides=(("badkamer", ("switch.custom_badkamer_valve",)),),
    )
    _seed_healthy_house(hass, now_utc, entities=e)

    # Multi-loop slaapkamer + custom zone_valves override
    hass.states.set(e.valve_slaapkamer_achter, "on")
    hass.states.set("switch.custom_badkamer_valve", "on")
    valves = ha_state_reader.read_valve_states(hass, e)  # type: ignore[arg-type]
    assert valves[l2.ZoneKey.SLAAPKAMER] is True
    assert valves[l2.ZoneKey.BADKAMER] is True
    assert valves[l2.ZoneKey.WK] is False

    # P0-1: ac_kantoor_defrosting
    hass.states.set(e.ac_kantoor_defrosting, "on")
    hass.states.set(e.ac_kantoor_climate, "heat", {"temperature": 21.0})
    assert l2.ZoneKey.KANTOOR in ha_state_reader.read_heated_zones(hass, e)  # type: ignore[arg-type]

    # P0-4: 600 s DHW sensor freshness check
    assert ha_state_reader.DHW_SENSOR_FRESH_MAX_AGE_S == 600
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

    # P0-11: offline water_heater -> strictly None (never 52.0)
    hass.states.set(e.wp_water_heater, "unavailable", {"temperature": 52.0})

    # P1-8a: last_reported preferred over last_updated, with fallback
    ts_rep = datetime.fromtimestamp(now_utc - 30, tz=UTC)
    ts_upd = datetime.fromtimestamp(now_utc - 900, tz=UTC)
    st_both = SimpleNamespace(
        state="20.0", last_reported=ts_rep, last_updated=ts_upd, last_changed=ts_upd
    )
    st_fallback = SimpleNamespace(
        state="20.0", last_reported=None, last_updated=ts_upd, last_changed=None
    )
    assert ha_state_reader.state_timestamp_utc(st_both) == now_utc - 30
    assert ha_state_reader.state_timestamp_utc(st_fallback) == now_utc - 900

    # Power kW -> W conversion
    hass.states.set(e.sonoff_dhw_power_w, "2.8", {"unit_of_measurement": "kW"})

    bundle = ha_state_reader.read_live_bundle(
        hass,  # type: ignore[arg-type]
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=now_utc,
        mono_now=100.0,
    )
    assert bundle.telemetry.ac_defrosting is True
    assert bundle.telemetry.dhw.top_fresh is True
    assert bundle.telemetry.dhw.ntc_fresh is False
    assert bundle.telemetry.dhw.heishamon_dhw_target_c is None
    assert bundle.dhw_live.heishamon_dhw_target_c is None
    assert bundle.telemetry.dhw.sonoff_power_w == pytest.approx(2800.0)


def test_ha_state_reader_freshness_fail_closed_and_timestamp_fallback() -> None:
    """Missing/invalid timestamps fail closed; malformed last_reported falls back."""
    now_utc = 1_770_000_000
    hass = _FakeHass()
    e = house_config.HOUSE_ENTITIES
    _seed_healthy_house(hass, now_utc, entities=e)

    # Undated states must fail closed (`False`), never fail open (`True`).
    undated = SimpleNamespace(
        state="52.0",
        last_reported=None,
        last_updated=None,
        last_changed=None,
    )
    hass.states.set_raw(e.dhw_top_temp, undated)
    hass.states.set_raw(e.wp_dhw_temp_ntc, SimpleNamespace(state="49.0"))
    assert ha_state_reader.is_sensor_fresh(hass, e.dhw_top_temp, now_utc) is False  # type: ignore[arg-type]
    assert ha_state_reader.is_sensor_fresh(hass, e.wp_dhw_temp_ntc, now_utc) is False  # type: ignore[arg-type]

    bundle = ha_state_reader.read_live_bundle(
        hass,  # type: ignore[arg-type]
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=now_utc,
        mono_now=100.0,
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
    assert ha_state_reader.state_timestamp_utc(st_bad_rep) == now_utc - 120
    hass.states.set_raw(e.dhw_top_temp, st_bad_rep)
    assert ha_state_reader.is_sensor_fresh(hass, e.dhw_top_temp, now_utc) is True  # type: ignore[arg-type]

    # All three timestamp attributes malformed -> None -> fail closed.
    st_all_bad = SimpleNamespace(
        state="51.0",
        last_reported="bad",
        last_updated=float("nan"),
        last_changed="also-bad",
    )
    assert ha_state_reader.state_timestamp_utc(st_all_bad) is None
    hass.states.set_raw(e.dhw_top_temp, st_all_bad)
    assert ha_state_reader.is_sensor_fresh(hass, e.dhw_top_temp, now_utc) is False  # type: ignore[arg-type]


def test_ha_state_reader_and_5m_tick_apply_outdoor_sun_guard() -> None:
    """Live bundle, last_raw_row fallback, and 5m ring apply morning sun-guard."""
    dt_morning = datetime(2026, 6, 21, 5, 15, tzinfo=UTC)
    ts_morning = int(dt_morning.timestamp())
    dt_noon = datetime(2026, 6, 21, 11, 39, tzinfo=UTC)
    ts_noon = int(dt_noon.timestamp())

    hass = _FakeHass()
    e = house_config.HOUSE_ENTITIES
    _seed_healthy_house(hass, ts_morning, entities=e)
    hass.states.set(e.outdoor_temp_dak, "24.0", last_reported=dt_morning)
    hass.states.set(e.wp_outside_temp, "14.0", last_reported=dt_morning)
    hass.states.set(
        e.weather_entity, "sunny", {"temperature": 15.0}, last_reported=dt_morning
    )

    # 1. Morning sun clamps roof sensor to `t_hm + 1.0 = 15.0 °C`.
    bundle_morning = ha_state_reader.read_live_bundle(
        hass,  # type: ignore[arg-type]
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=ts_morning,
        mono_now=100.0,
    )
    assert bundle_morning.t_out_live_c == pytest.approx(15.0)

    # 2. With WP sensor offline, sun-guard clamps against `t_weather + 1.0 = 16.0 °C`.
    hass.states.set(e.wp_outside_temp, "unavailable", last_reported=dt_morning)
    bundle_weather_clamp = ha_state_reader.read_live_bundle(
        hass,  # type: ignore[arg-type]
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=ts_morning,
        mono_now=101.0,
    )
    assert bundle_weather_clamp.t_out_live_c == pytest.approx(16.0)

    # 3. Outside the morning solar window (noon), roof sensor is kept unclamped.
    hass.states.set(e.wp_outside_temp, "14.0", last_reported=dt_noon)
    bundle_noon = ha_state_reader.read_live_bundle(
        hass,  # type: ignore[arg-type]
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=ts_noon,
        mono_now=102.0,
    )
    assert bundle_noon.t_out_live_c == pytest.approx(24.0)

    # 4. Offline live outdoor sensors fall back to sun-guarded `last_raw_row`,
    #    and return `None` (never fabricated 10.0) when all sources are absent.
    hass.states.set(e.outdoor_temp_dak, "unavailable", last_reported=dt_morning)
    hass.states.set(e.weather_entity, "unavailable", last_reported=dt_morning)
    hass.states.set(e.wp_outside_temp, "unavailable", last_reported=dt_morning)
    bundle_row_fb = ha_state_reader.read_live_bundle(
        hass,  # type: ignore[arg-type]
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=ts_morning + 60,
        mono_now=103.0,
        last_raw_row={
            "ts_utc": ts_morning,
            "t_out_dak_c": 24.0,
            "t_out_weather_c": 15.0,
            "t_out_hm_c": 14.0,
        },
    )
    assert bundle_row_fb.t_out_live_c == pytest.approx(15.0)
    bundle_none = ha_state_reader.read_live_bundle(
        hass,  # type: ignore[arg-type]
        e,
        house_config.ROOM_SENSORS,
        None,
        now_utc=ts_morning + 60,
        mono_now=104.0,
        last_raw_row=None,
    )
    assert bundle_none.t_out_live_c is None

    # 5. 5-minute coordinator tick also writes the sun-guarded temp into 72h ring.
    async def _run_5m() -> None:
        hass_5m = _FakeHass()
        _seed_healthy_house(hass_5m, ts_morning, entities=e)
        hass_5m.states.set(e.outdoor_temp_dak, "24.0", last_reported=dt_morning)
        hass_5m.states.set(e.wp_outside_temp, "14.0", last_reported=dt_morning)
        hass_5m.states.set(
            e.weather_entity, "sunny", {"temperature": 15.0}, last_reported=dt_morning
        )
        entry = _make_entry("sun_guard_5m")
        coord = coord_mod.BetonBatterijCoordinator(hass_5m, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        await coord._async_on_5m_tick(dt_morning)
        assert coord.runtime_state.mode.t_out_72h_ring
        assert coord.runtime_state.mode.t_out_72h_ring[-1][1] == pytest.approx(15.0)
        await coord.async_shutdown()

    asyncio.run(_run_5m())


# ============================================================================
# 7. WatchdogManager (`ha_bridge/watchdog.py`) — P0-10 & P1-8b/d/e/f
# ============================================================================


def test_watchdog_p0_10_frozen_latch_and_p1_8b_missing_entity_offline() -> None:
    """Verify P0-10 frozen-sensor latch/recovery & P1-8b None-entity offline."""
    now_utc = 1_770_000_000
    hass = _FakeHass()
    e = replace(
        house_config.HOUSE_ENTITIES,
        esphome_1e_status="binary_sensor.esphome_1e_status",
    )
    rooms = dict(house_config.ROOM_SENSORS)
    rooms["wk"] = replace(rooms["wk"], resolution_c=0.01)  # High-res: 7200 s
    _seed_healthy_house(hass, now_utc, entities=e, room_sensors=rooms)
    hass.states.set(e.esphome_1e_status, "on")

    wd = watchdog.WatchdogManager(hass, e, rooms)  # type: ignore[arg-type]

    # Initial reading at mono=1000.0 (healthy)
    r0 = wd.check_1m(now_utc, 1000.0, heated_zones=frozenset({l2.ZoneKey.WK}))
    assert l2.ZoneKey.WK not in r0.stale_zones

    # Advance > 7200 s with unchanged temp/humidity while actively heated -> latch!
    r1 = wd.check_1m(now_utc + 7300, 8300.0, heated_zones=frozenset({l2.ZoneKey.WK}))
    assert l2.ZoneKey.WK in r1.stale_zones
    assert r1.zone_health[l2.ZoneKey.WK].latched_frozen is True

    # Heating stops (valve closes) -> MUST remain latched (no open/close oscillation)
    r2 = wd.check_1m(now_utc + 7360, 8360.0, heated_zones=frozenset())
    assert l2.ZoneKey.WK in r2.stale_zones
    assert r2.zone_health[l2.ZoneKey.WK].latched_frozen is True

    # Genuine new sensor reading arrives -> clears latch cleanly
    hass.states.set(
        rooms["wk"].temp_entity_id,
        "20.02",
        last_reported=datetime.fromtimestamp(now_utc + 7420, tz=UTC),
    )
    r3 = wd.check_1m(now_utc + 7420, 8420.0, heated_zones=frozenset())
    assert l2.ZoneKey.WK not in r3.stale_zones
    assert r3.zone_health[l2.ZoneKey.WK].latched_frozen is False

    # P1-8b: missing (None) entities count as OFFLINE
    hass.states.remove(rooms["badkamer"].temp_entity_id)
    hass.states.remove(e.esphome_1e_status)
    hass.states.remove(e.wp_outlet_temp)
    r4 = wd.check_1m(now_utc + 7500, 8500.0)
    assert r4.zone_health[l2.ZoneKey.BADKAMER].offline is True
    assert l2.ZoneKey.BADKAMER in r4.stale_zones
    assert "verdeler_1e" in r4.offline_manifolds
    assert r4.heishamon_online is True  # Inside 180 s grace
    r5 = wd.check_1m(now_utc + 7700, 8700.0)
    assert r5.heishamon_online is False


def test_watchdog_p1_8d_season_p1_8e_cleanup_p1_8f_monotonic_and_5_repairs() -> None:
    """Verify P1-8d 24h/48h, P1-8e stale cleanup, P1-8f wall-clock & 5 Repairs."""

    async def _run() -> None:
        now_utc = 1_770_000_000
        hass = _FakeHass()
        e = house_config.HOUSE_ENTITIES
        _seed_healthy_house(hass, now_utc, entities=e)

        # Seed a stale orphaned Repair from a previous run + a foreign domain issue
        ha.issue_registry.async_create_issue(
            hass,
            const.DOMAIN,
            "orphaned_old_issue",
            severity=ha.IssueSeverity.WARNING,
            translation_key="sensor_offline",
        )
        ha.issue_registry.async_create_issue(
            hass,
            "other_domain",
            "keep_me",
            severity=ha.IssueSeverity.WARNING,
            translation_key="other",
        )

        wd = watchdog.WatchdogManager(hass, e, house_config.ROOM_SENSORS)  # type: ignore[arg-type]

        # P1-8f: Wall-clock jump +72 h with only +60 s monotonic must NOT trip repairs
        hass.states.set(house_config.ROOM_SENSORS["wk"].temp_entity_id, "unavailable")
        wd.check_1m(now_utc, 1000.0)
        wd.check_1m(now_utc + 72 * 3600, 1060.0)
        codes_jump = await wd.async_reconcile_repairs(
            watchdog.RepairSignals(monotonic_s=1060.0, is_heating_season=True)
        )
        assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}wk" not in codes_jump
        # P1-8e: reconcile also auto-cleaned the orphaned DOMAIN issue
        reg = ha.issue_registry.async_get(hass)
        assert (const.DOMAIN, "orphaned_old_issue") not in reg.issues
        assert ("other_domain", "keep_me") in reg.issues

        # P1-8d: 25 h offline -> NOT raised in Zomer/idle, IS raised in heating season
        codes_idle_25h = await wd.async_reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=1000.0 + 25 * 3600.0, is_heating_season=False
            )
        )
        assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}wk" not in codes_idle_25h

        codes_idle_48h = await wd.async_reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=1000.0 + 48 * 3600.0, is_heating_season=False
            )
        )
        assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}wk" in codes_idle_48h

        # Also test 24 h in heating season triggers directly
        hass.states.set(
            house_config.ROOM_SENSORS["badkamer"].temp_entity_id, "unavailable"
        )
        wd.check_1m(now_utc + 100, 200_000.0)
        codes_heat_24h = await wd.async_reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=200_000.0 + 24 * 3600.0, is_heating_season=True
            )
        )
        assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}badkamer" in codes_heat_24h

        # Trigger remaining 4 Repair classes on monotonic timers
        hass.states.set(e.wp_outlet_temp, "unavailable")
        wd.check_1m(now_utc + 100, 300_000.0)
        wd.check_1m(now_utc + 300, 300_200.0)  # HeishaMon past 180 s grace
        await wd.async_reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=300_200.0,
                wp_heating_mode="compensation",
                forecast_quality=l2.ForecastQuality.FALLBACK,
            )
        )
        codes_all = await wd.async_reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=300_200.0 + 24 * 3600.0,
                eeprom_writes_24h=40,
                eeprom_daily_cap=40,
                wp_heating_mode="compensation",
                forecast_quality=l2.ForecastQuality.FALLBACK,
                is_heating_season=True,
            )
        )
        assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}wk" in codes_all
        assert f"{const.REPAIR_ISSUE_HARDWARE_OFFLINE_PREFIX}heishamon" in codes_all
        assert const.REPAIR_ISSUE_EEPROM_DAILY_CAP in codes_all
        assert const.REPAIR_ISSUE_HEATING_MODE_MISMATCH in codes_all
        assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H in codes_all

        # Paused control (active_control=False) suppresses eeprom_daily_cap
        # and heating_mode_mismatch (resetting mismatch timer),
        # while the 3 passive Repairs stay active!
        codes_paused = await wd.async_reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=300_200.0 + 24 * 3600.0 + 60.0,
                eeprom_writes_24h=40,
                eeprom_daily_cap=40,
                wp_heating_mode="compensation",
                forecast_quality=l2.ForecastQuality.FALLBACK,
                is_heating_season=True,
                active_control=False,
            )
        )
        assert const.REPAIR_ISSUE_EEPROM_DAILY_CAP not in codes_paused
        assert const.REPAIR_ISSUE_HEATING_MODE_MISMATCH not in codes_paused
        assert f"{const.REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX}wk" in codes_paused
        assert f"{const.REPAIR_ISSUE_HARDWARE_OFFLINE_PREFIX}heishamon" in codes_paused
        assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H in codes_paused

        # Zomer mode (is_summer=True) suppresses heating_mode_mismatch in live mode.
        t_zomer = 300_200.0 + 25 * 3600.0
        await wd.async_reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=t_zomer,
                wp_heating_mode="compensation",
                is_heating_season=False,
                active_control=True,
                is_summer=True,
            )
        )
        codes_zomer = await wd.async_reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=t_zomer + 600.0,
                wp_heating_mode="compensation",
                is_heating_season=False,
                active_control=True,
                is_summer=True,
            )
        )
        assert const.REPAIR_ISSUE_HEATING_MODE_MISMATCH not in codes_zomer

        # Live Afwezig mode (is_heating_season=False, is_summer=False,
        # active_control=True) still raises heating_mode_mismatch after 300 s hold.
        t_away = t_zomer + 1000.0
        await wd.async_reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=t_away,
                wp_heating_mode="compensation",
                is_heating_season=False,
                active_control=True,
                is_summer=False,
            )
        )
        codes_away = await wd.async_reconcile_repairs(
            watchdog.RepairSignals(
                monotonic_s=t_away + 300.0,
                wp_heating_mode="compensation",
                is_heating_season=False,
                active_control=True,
                is_summer=False,
            )
        )
        assert const.REPAIR_ISSUE_HEATING_MODE_MISMATCH in codes_away

        # P1-8e explicit stale repair cleanup clears all DOMAIN issues
        cleared = await wd.async_clear_stale_repairs()
        assert cleared >= 3
        assert wd.active_problem_codes == ()
        assert ("other_domain", "keep_me") in reg.issues

    asyncio.run(_run())


# ============================================================================
# 8. ForecastFetcher (`ha_bridge/forecast_fetcher.py`) — P1-10a, P1-10b
# ============================================================================


def test_forecast_fetcher_p1_10a_solar_ratelimit_p1_10b_period_and_parsers() -> None:
    """Verify unconditional 3600 s solar backoff, modal period & typed parsers."""

    async def _run() -> None:
        now_utc = 1_770_012_000  # Quarter-aligned UTC
        hass = _FakeHass()
        hass.config_entries.add(
            "forecast_solar",
            SimpleNamespace(entry_id="fs_entry", state="loaded"),
        )
        hass.config_entries.add(
            "energyzero",
            SimpleNamespace(entry_id="ez_entry", state="loaded"),
        )
        hass.states.set(
            house_config.HOUSE_ENTITIES.weather_entity,
            "cloudy",
            {"wind_speed_unit": "km/h"},
        )

        # P1-10a: Forecast.Solar fails on attempt 1 -> STILL rate-limited 3600 s
        solar_attempts = 0

        def _solar_handler(_payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal solar_attempts
            solar_attempts += 1
            if solar_attempts == 1:
                raise RuntimeError("HTTP 429 Too Many Requests")
            # P1-10b: 1800 s half-hourly `watts` payload (plus 1 irregular gap)
            return {
                "fs_entry": {
                    "watts": {
                        str(now_utc): 1000.0,
                        str(now_utc + 1800): 2000.0,
                        str(now_utc + 3600): 3000.0,
                        str(now_utc + 5400): 2000.0,
                        str(now_utc + 9000): 1000.0,
                    }
                }
            }

        hass.services.register("forecast_solar", "get_forecast", _solar_handler)

        # Weather (km/h -> m/s and per-row m/s override)
        hass.services.register(
            "weather",
            "get_forecasts",
            lambda _p: {
                house_config.HOUSE_ENTITIES.weather_entity: {
                    "forecast": [
                        {
                            "datetime": datetime.fromtimestamp(
                                now_utc, tz=UTC
                            ).isoformat(),
                            "temperature": 7.5,
                            "wind_speed": 18.0,  # 18 km/h = 5.0 m/s
                            "humidity": 82.0,
                            "cloud_coverage": 60.0,
                            "condition": "cloudy",
                        },
                        {
                            "datetime": datetime.fromtimestamp(
                                now_utc + 3600, tz=UTC
                            ).isoformat(),
                            "temperature": 8.0,
                            "wind_speed": 4.0,
                            "wind_speed_unit": "m/s",
                            "condition": "sunny",
                        },
                    ]
                }
            },
        )

        # Schedule with both datetime.time and HH:MM:SS string
        hass.services.register(
            "schedule",
            "get_schedule",
            lambda _p: {
                "schedule.woonkamer": {
                    "monday": [{"from": dt_time(7, 0, 0), "to": dt_time(22, 0, 0)}],
                    "tuesday": [{"from": "08:30:00", "to": "21:00:00"}],
                }
            },
        )

        # EnergyZero: quarter fails -> falls back to hourly (`incl_vat=False`)
        ez_calls: list[dict[str, Any]] = []

        def _ez_handler(payload: dict[str, Any]) -> dict[str, Any]:
            ez_calls.append(dict(payload))
            if payload.get("interval") == "quarter":
                raise RuntimeError("quarter unsupported")
            return {
                "prices": {str(now_utc + h * 3600): 0.15 + 0.01 * h for h in range(6)}
            }

        hass.services.register("energyzero", "get_energy_prices", _ez_handler)

        mono = [1000.0]
        fetcher = forecast_fetcher.ForecastFetcher(
            hass,  # type: ignore[arg-type]
            house_config.HOUSE_ENTITIES,
            monotonic=lambda: mono[0],
        )

        # Attempt 1 fails with empty cache -> returns None, records mono=1000
        assert await fetcher.async_fetch_solar(now_utc, cache=None) is None
        assert solar_attempts == 1

        # Attempt 2 at +60 s -> blocked by unconditional 3600 s rate limit!
        mono[0] = 1060.0
        assert await fetcher.async_fetch_solar(now_utc + 60, cache=None) is None
        assert solar_attempts == 1

        # Attempt 3 at +3600 s -> allowed, detects modal period_s=1800 & scales W->Wh
        mono[0] = 4600.0
        solar_res = await fetcher.async_fetch_solar(now_utc + 3600, cache=None)
        assert solar_attempts == 2
        assert solar_res is not None
        solar_wh, period_s = solar_res
        assert period_s == 1800
        assert solar_wh[now_utc + 1800] == pytest.approx(1000.0)  # 2000 W * 0.5 h

        # Direct modal period checks for 900 s and 3600 s
        assert (
            forecast_fetcher._detect_solar_period_s([0, 900, 1800, 2700, 4500]) == 900
        )
        assert forecast_fetcher._detect_solar_period_s([0, 3600, 7200]) == 3600

        # WeatherAnchor parsing
        anchors = await fetcher.async_fetch_weather(now_utc, force=True)
        assert anchors is not None
        assert len(anchors) == 2
        assert isinstance(anchors[0], l2.WeatherAnchor)
        assert anchors[0].v_wind_ms == pytest.approx(5.0)
        assert anchors[0].rh_source == "forecast"
        assert anchors[1].v_wind_ms == pytest.approx(4.0)

        # WeeklySchedule parsing
        scheds = await fetcher.async_fetch_schedules(
            ["schedule.woonkamer"], now_utc, force=True
        )
        assert scheds is not None
        wk_sched = scheds["schedule.woonkamer"]
        assert isinstance(wk_sched, l2.WeeklySchedule)
        assert wk_sched.is_active_at(0, 7 * 60) is True
        assert wk_sched.is_active_at(1, 8 * 60 + 30) is True
        assert wk_sched.is_active_at(1, 7 * 60) is False

        # EnergyZero market prices with quarter->hour fallback
        epex_res = await fetcher.async_fetch_epex(now_utc, force=True)
        assert epex_res is not None
        prices, res_kind = epex_res
        assert res_kind == "hour_expanded"
        assert len(prices) == 24
        assert all(
            c["incl_vat"] is False and c["price_type"] == "market" for c in ez_calls
        )

    asyncio.run(_run())


# ============================================================================
# 9. RuntimeStateStore (`ha_bridge/persistence.py`) — P1-9d, allow_nan, 5-part
# ============================================================================


def test_runtime_state_store_allow_nan_roundtrip_and_failsafe() -> None:
    """Verify allow_nan=False, 5-part roundtrip, & fail-safe `active_control=False`."""

    async def _run() -> None:
        assert not hasattr(persistence, "build_snapshot_payload")
        hass = _FakeHass()
        store_wrap = persistence.RuntimeStateStore(hass)  # type: ignore[arg-type]

        # Empty store fails safe to active_control=False
        loaded_empty = await store_wrap.async_load()
        assert loaded_empty.active_control is False

        # Underlying Store enforces strict allow_nan=False
        with pytest.raises(ValueError, match="Out of range float values"):
            await store_wrap.store.async_save({"bad": float("nan")})

        # Full 5-part round-trip (plus NaN sanitized cleanly via to_jsonable)
        rich = l2.RuntimePersistenceState(
            active_control=True,
            mode=l2.ModeState(
                system_mode=l2.SystemMode.SLIM,
                comfort_value_ct_per_c2h=35.0,
                guests_active=True,
                guests_until_utc=1_770_600_000,
                vacation_return_utc=1_770_700_000,
                t_out_72h_ring=((1_770_000_000, 8.5),),
            ),
            overrides=l2.OverrideState(
                zone_overrides=(
                    l2.ManualTempOverride(
                        l2.ZoneKey.WK, 21.0, 1_770_000_000, 1_770_050_000
                    ),
                ),
                mhi_override_until_utc=1_770_040_000,
                hybrid_office_mode=l2.OfficeMode.AC_PREHEAT,
                hybrid_last_fan_mode="medium",
            ),
            dhw=l2.DhwRuntimeState(
                saved_dhw_target_c=52.0,
                last_dhw_completed_utc=1_769_950_000,
                last_legionella_60c_utc=1_769_800_000,
            ),
            execution=l2.ExecutionPersistenceState(
                fsm_state=l2.ExecutionState.CV_RUNNING,
                wp_currently_running=True,
                run_started_utc=1_769_999_000,
                last_z1_target_c=30,
                eeprom_write_timestamps_24h=(1_769_999_000,),
            ),
            forecast_cache=l2.ForecastCacheSnapshot(
                epex_prices_eur_kwh={1_770_000_000: 0.17},
                epex_fetched_utc=1_770_000_000,
                weather_anchors=(
                    l2.WeatherAnchor(
                        1_770_000_000, 6.0, 3.0, 80.0, "forecast", 0.5, "cloudy"
                    ),
                ),
                solar_wh_by_ts={1_770_000_000: 250.0},
                solar_period_s=1800,
                schedules_by_entity={
                    "schedule.woonkamer": l2.WeeklySchedule(
                        days={0: (l2.TimeBlock(420, 1320),)}
                    )
                },
            ),
            kpi=l2.KpiState(
                today=l2.KpiDayRecord(
                    day_local="2026-02-02",
                    epex_weighted_num=10.0,
                    epex_weighted_den=1.0,
                    starts_today=2,
                    comfort_hits_by_zone={l2.ZoneKey.WK: 10},
                    comfort_total_by_zone={l2.ZoneKey.WK: 10},
                ),
                last_ops_counter=102,
            ),
        )
        await store_wrap.async_save(rich)
        assert await store_wrap.async_load() == rich

        # NaN inside runtime state is sanitized via to_jsonable (no crash)
        nan_state = replace(
            rich,
            mode=replace(rich.mode, comfort_value_ct_per_c2h=float("nan")),
        )
        await store_wrap.async_save(nan_state)
        reloaded_nan = await store_wrap.async_load()
        assert reloaded_nan.mode.comfort_value_ct_per_c2h == pytest.approx(25.0)

        # Debounced schedule_save -> is_dirty -> async_flush
        store_wrap.schedule_save(rich, delay_s=60.0)
        assert store_wrap.is_dirty is True
        await store_wrap.async_flush()
        assert store_wrap.is_dirty is False

        # Corrupt non-mapping payload fails safe to active_control=False
        store_wrap.store.saved_data = ["corrupt"]
        corrupt_loaded = await store_wrap.async_load()
        assert corrupt_loaded.active_control is False

    asyncio.run(_run())


# ============================================================================
# 10. Coordinator Integration (`ha_bridge/coordinator.py`)
# ============================================================================


def test_coordinator_setup_and_p1_9a_stale_plan_version_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real `async_setup()` & P1-9a `_planning_input_version` guard."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        hass = _FakeHass(use_thread_executor=True)
        _seed_healthy_house(hass, now_utc)
        entry = _make_entry("setup_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]

        await coord.async_config_entry_first_refresh()
        assert coord._is_setup_done is True
        assert isinstance(coord.data, snapshot.CoordinatorSnapshot)
        assert coord.data.active_control is False
        assert len(coord._unsubs) == 5
        assert coord._presence_unsub is not None
        assert coord._stop_unsub is not None

        # Run one clean plan tick first
        intent1 = await coord.async_run_plan_tick(
            now_utc=now_utc, refresh_forecasts=False
        )
        assert intent1 is not None
        assert coord.last_day_plan is not None
        assert coord.data.day_plan == coord.last_day_plan
        prev_plan = coord.last_day_plan

        # Fix P1-9a: concurrent UI edit during executor planning discards stale plan
        plan_entered = threading.Event()
        allow_plan_finish = threading.Event()
        real_pipeline = planning_pipeline.run_planning_pipeline

        def _gated_pipeline(*args: Any, **kwargs: Any) -> Any:
            plan_entered.set()
            assert allow_plan_finish.wait(timeout=5.0)
            return real_pipeline(*args, **kwargs)

        monkeypatch.setattr(planning_pipeline, "run_planning_pipeline", _gated_pipeline)
        plan_task = asyncio.create_task(
            coord.async_run_plan_tick(now_utc=now_utc + 900, refresh_forecasts=False)
        )
        started = await asyncio.get_running_loop().run_in_executor(
            None, plan_entered.wait, 5.0
        )
        assert started is True

        # Concurrent UI edit bumps _planning_input_version while solver runs
        await coord.async_set_comfort_value(65.0)
        allow_plan_finish.set()
        stale_result = await asyncio.wait_for(plan_task, timeout=5.0)

        assert stale_result is None
        assert coord.last_day_plan is prev_plan
        assert coord._plan_debounce_unsub is not None
        await coord.async_shutdown()

    asyncio.run(_run())


def test_coordinator_execution_p0_10_ac_stop_p0_11_guests_dhw_paused_and_p2() -> None:
    """Verify 1m tick: paused isolation, P0-10 AC stop, P0-11 guests DHW, P2 save."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        entry = _make_entry("exec_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        # Cancel initial boot plan timer for deterministic execution ticks
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        # --- Paused mode (active_control=False): 0 live calls, returns None ---
        snap_active = _make_populated_snapshot(coord, now_utc)
        coord.last_control_intent = snap_active.control_intent
        rt_before = coord.runtime_state
        step_paused = await coord.async_run_execution_tick(
            now_utc=now_utc, mono_now=1000.0
        )
        assert step_paused is None
        assert coord.last_step_plan is None
        assert hass.services.calls == []
        assert coord.runtime_state.execution == rt_before.execution
        assert coord.runtime_state.overrides == rt_before.overrides
        assert coord.last_heartbeat_utc == now_utc
        assert coord.data.active_control is False
        assert coord.data.status_summary_nl.startswith("[Sturing uit] ")

        # --- Switch to live mode (active_control=True) ---
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None
        hass.services.calls.clear()

        # --- P0-10: 1m kantoor AC emergency stop on frozen thermometer ---
        hass.states.set(
            e.ac_kantoor_climate,
            "heat",
            {
                "temperature": 21.0,
                "fan_mode": "medium",
                "fan_modes": ["quiet", "low", "medium"],
                "swing_mode": "lowest",
                "swing_modes": ["lowest"],
            },
            last_reported=datetime.fromtimestamp(now_utc, tz=UTC),
        )
        kt_cfg = house_config.ROOM_SENSORS["kantoor"]
        frozen_dt = datetime.fromtimestamp(now_utc - 15_000, tz=UTC)
        hass.states.set(kt_cfg.temp_entity_id, "19.5", last_reported=frozen_dt)
        if kt_cfg.humidity_entity_id:
            hass.states.set(kt_cfg.humidity_entity_id, "50.0", last_reported=frozen_dt)
        # Keep fresh intent (without CV/DHW noise) requesting AC heat
        coord.last_control_intent = replace(
            snap_active.control_intent,  # type: ignore[arg-type]
            cv_run_requested=False,
            t_sup_target_c=None,
            zone_intents={
                zk: l2.ZoneIntent(
                    zone_key=zk,
                    kind=l2.ValveIntentKind.OFF,
                    valve_open=False,
                    t_set_display_c=20.0,
                    t_set_internal_c=20.0,
                    reason=l2.ReasonCode.ON_TARGET,
                )
                for zk in l2.CANONICAL_ZONE_KEYS
            },
        )
        # Reset watchdog tracker for kantoor so frozen timestamp is evaluated fresh
        coord.watchdog_manager._temp_sig.pop(l2.ZoneKey.KANTOOR, None)
        coord.watchdog_manager._hum_sig.pop(l2.ZoneKey.KANTOOR, None)

        await coord.async_run_execution_tick(now_utc=now_utc + 60, mono_now=1060.0)
        assert any(
            dom == "climate"
            and srv == "set_hvac_mode"
            and data.get("entity_id") == e.ac_kantoor_climate
            and data.get("hvac_mode") == "off"
            for dom, srv, data, _ in hass.services.calls
        )
        # Reflect AC now off and restore kantoor sensor
        hass.states.set(e.ac_kantoor_climate, "off")
        hass.states.set(
            kt_cfg.temp_entity_id,
            "20.0",
            last_reported=datetime.fromtimestamp(now_utc + 120, tz=UTC),
        )

        # --- P0-11: Live 1m resolve_guests_dhw_target save/preserve/restore ---
        hass.services.calls.clear()
        await coord.async_set_guests(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None
        await coord.async_run_execution_tick(now_utc=now_utc + 120, mono_now=1120.0)
        assert coord.runtime_state.dhw.saved_dhw_target_c == pytest.approx(52.0)
        assert any(
            dom == "water_heater"
            and srv == "set_temperature"
            and data.get("temperature") == 56
            for dom, srv, data, _ in hass.services.calls
        )

        # Water heater goes offline -> saved_dhw_target_c preserved, 0 writes
        hass.services.calls.clear()
        hass.states.set(e.wp_water_heater, "unavailable")
        await coord.async_run_execution_tick(now_utc=now_utc + 180, mono_now=1180.0)
        assert coord.runtime_state.dhw.saved_dhw_target_c == pytest.approx(52.0)
        assert not any(dom == "water_heater" for dom, _, _, _ in hass.services.calls)

        # Water heater returns at 56 °C, guests turned OFF -> restores 52 °C
        hass.states.set(e.wp_water_heater, "heat_pump", {"temperature": 56.0})
        await coord.async_set_guests(enabled=False)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None
        hass.services.calls.clear()
        await coord.async_run_execution_tick(now_utc=now_utc + 240, mono_now=1240.0)
        assert any(
            dom == "water_heater"
            and srv == "set_temperature"
            and data.get("temperature") == 52
            for dom, srv, data, _ in hass.services.calls
        )
        # Once hardware reports 52 °C, saved_dhw_target_c clears to None
        hass.states.set(e.wp_water_heater, "heat_pump", {"temperature": 52.0})
        await coord.async_run_execution_tick(now_utc=now_utc + 300, mono_now=1300.0)
        assert coord.runtime_state.dhw.saved_dhw_target_c is None

        # --- P2: Dirty-gated schedule_save skips unchanged steady ticks ---
        save_calls: list[l2.RuntimePersistenceState] = []
        orig_sched = coord.runtime_store.schedule_save

        def _spy_sched(
            state: l2.RuntimePersistenceState, delay_s: float = 30.0
        ) -> None:
            save_calls.append(state)
            orig_sched(state, delay_s=delay_s)

        coord.runtime_store.schedule_save = _spy_sched  # type: ignore[method-assign]
        await coord.async_run_execution_tick(now_utc=now_utc + 360, mono_now=1360.0)
        save_calls.clear()
        await coord.async_run_execution_tick(now_utc=now_utc + 420, mono_now=1420.0)
        assert save_calls == []

        await coord.async_shutdown()

    asyncio.run(_run())


def test_coordinator_presence_sync_and_p1_9b_clean_shutdown() -> None:
    """Verify 2-way presence sync anti-loop & P1-9b clean `async_shutdown()`."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        entry = _make_entry("shut_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()

        # While active_control=False, switching AFWEZIG <-> SLIM leaves
        # input_boolean untouched.
        await coord.async_set_system_mode(l2.SystemMode.AFWEZIG)
        assert hass.services.calls == []
        hass.states.set(e.presence_boolean, "off")
        await coord.async_set_system_mode(l2.SystemMode.SLIM)
        assert hass.services.calls == []
        hass.states.set(e.presence_boolean, "on")
        await coord.async_set_system_mode(l2.SystemMode.AFWEZIG)
        assert hass.services.calls == []

        # In Live Mode (active_control=True), switching back to SLIM syncs
        # presence ON and skips its own echo.
        await coord.async_set_active_control(enabled=True)
        hass.states.set(e.presence_boolean, "off")
        await coord.async_set_system_mode(l2.SystemMode.SLIM)
        assert any(
            d == "input_boolean" and s == "turn_on"
            for d, s, _, _ in hass.services.calls
        )
        own_ctx = hass.services.calls[-1][3]["context"]
        # Own echoed state_changed event is ignored
        await coord._async_on_presence_change(
            ha.Event(
                "state_changed",
                {"new_state": ha.State(e.presence_boolean, "off")},
                context=own_ctx,
            )
        )
        assert coord.runtime_state.mode.system_mode is l2.SystemMode.SLIM

        # External presence OFF switches to AFWEZIG; ON restores previous mode
        coord._presence_sync_suppress_until_mono = 0.0
        await coord._async_on_presence_change(
            ha.Event(
                "state_changed",
                {"new_state": ha.State(e.presence_boolean, "off")},
            )
        )
        assert coord.runtime_state.mode.system_mode is l2.SystemMode.AFWEZIG
        await coord._async_on_presence_change(
            ha.Event(
                "state_changed",
                {"new_state": ha.State(e.presence_boolean, "on")},
            )
        )
        assert coord.runtime_state.mode.system_mode is l2.SystemMode.SLIM

        # P1-9b: Shutdown cancels active tasks & timers cleanly without hanging
        bg_cancelled = False

        async def _sleeper() -> None:
            nonlocal bg_cancelled
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                bg_cancelled = True
                raise

        coord._spawn_background_task(_sleeper(), "test_sleeper")
        coord._schedule_timer("_drain_followup_unsub", 60.0, lambda: None)
        await asyncio.sleep(0)

        await asyncio.wait_for(coord.async_shutdown(), timeout=2.0)
        assert coord._is_shut_down is True
        assert bg_cancelled is True
        assert coord._unsubs == []
        assert coord._drain_followup_unsub is None
        assert coord._plan_debounce_unsub is None
        assert coord._stop_unsub is None
        assert hass.bus.unsub_calls == 1

    asyncio.run(_run())


# ============================================================================
# 11. Diagnostics (`diagnostics.py`) & Translations (`strings.json`, `nl.json`)
# ============================================================================


def test_diagnostics_p0_12_redaction_and_json_strictness() -> None:
    """Fix P0-12: redact `schedule_entity_id`, entities, coords & enforce JSON."""

    async def _run() -> None:
        now_utc = 1_770_000_000
        hass = _FakeHass()
        entry = _make_entry(
            "diag_entry",
            options={
                "latitude": 51.4,
                "longitude": 5.5,
                "entity_id": "sensor.private_room",
                "unique_id": "secret_uid_123",
                const.CONF_ZONE_SETTINGS: {
                    "kantoor": {
                        "comfort_temp_c": 20.5,
                        "schedule_entity_id": "schedule.private_work_hours",
                    }
                },
            },
        )
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        entry.runtime_data = coord
        coord.async_set_updated_data(_make_populated_snapshot(coord, now_utc))

        diag = await diagnostics.async_get_config_entry_diagnostics(
            hass,
            entry,  # type: ignore[arg-type]
        )
        # Strict JSON serialization without NaN/Inf
        serialized = json.dumps(diag, allow_nan=False)
        assert "schedule.private_work_hours" not in serialized
        assert "sensor.private_room" not in serialized
        assert "secret_uid_123" not in serialized

        assert (
            diag["entry_options"][const.CONF_ZONE_SETTINGS]["kantoor"][
                "schedule_entity_id"
            ]
            == "**REDACTED**"
        )
        assert diag["entry_options"]["latitude"] == "**REDACTED**"
        assert diag["entry_options"]["longitude"] == "**REDACTED**"
        assert diag["entry_options"]["entity_id"] == "**REDACTED**"
        assert diag["entry_options"]["unique_id"] == "**REDACTED**"
        assert diag["layer2a"]["active_control"] is False
        assert diag["layer2a"]["forecast_quality"] == "full"
        assert diag["layer2a"]["day_plan_summary"]["has_live_epex_prices"] is True
        assert set(diag["layer2a"].keys()) == {
            "system_mode",
            "effective_mode",
            "forecast_quality",
            "cooling_active",
            "active_control",
            "dhw_active",
            "legionella_active",
            "fsm_state",
            "eeprom_writes_24h",
            "active_problem_codes",
            "active_override_zones",
            "mhi_override_active",
            "last_heartbeat_utc",
            "status_summary_nl",
            "kpi",
            "battery_charge",
            "day_plan_summary",
            "dhw_plan",
            "legionella_plan",
        }

        # Fallback when coordinator.data is None preserves fail-safe active_control.
        coord.data = None
        diag_none = await diagnostics.async_get_config_entry_diagnostics(
            hass,
            entry,  # type: ignore[arg-type]
        )
        assert diag_none["layer2a"]["active_control"] is False
        assert "dry_run" not in diag_none["layer2a"]

    asyncio.run(_run())


def test_translations_p1_7e_no_stuttering_prefixes_and_full_coverage() -> None:
    """Fix P1-7e: zero stuttering prefixes + 100% parity across strings/en/nl."""
    pkg_dir = (
        Path(__file__).resolve().parents[1] / "custom_components" / "betonbatterij"
    )
    strings_en = json.loads((pkg_dir / "strings.json").read_text(encoding="utf-8"))
    en = json.loads((pkg_dir / "translations" / "en.json").read_text(encoding="utf-8"))
    nl = json.loads((pkg_dir / "translations" / "nl.json").read_text(encoding="utf-8"))

    # Full structural key parity across strings.json, translations/en.json & nl.json
    assert strings_en == en

    def _assert_same_key_tree(
        left: Mapping[str, Any], right: Mapping[str, Any], path: str = ""
    ) -> None:
        assert set(left.keys()) == set(right.keys()), (
            f"Translation key mismatch at {path or '<root>'}: "
            f"{sorted(set(left.keys()) ^ set(right.keys()))}"
        )
        for key, left_val in left.items():
            right_val = right[key]
            sub_path = f"{path}.{key}" if path else key
            if isinstance(left_val, Mapping) and isinstance(right_val, Mapping):
                _assert_same_key_tree(left_val, right_val, sub_path)
            else:
                assert isinstance(left_val, str), f"Type mismatch at {sub_path}"
                assert isinstance(right_val, str), f"Type mismatch at {sub_path}"

    _assert_same_key_tree(en, nl)

    async def _run() -> None:
        # Every platform entity's translation_key exists in both en and nl
        hass = _FakeHass()
        entry = _make_entry("tr_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        entry.runtime_data = coord
        coord.async_set_updated_data(coord._build_snapshot())
        by_plat, _ = await _collect_all_entities(hass, entry)

        for plat_name, entities in by_plat.items():
            for ent in entities:
                desc = getattr(ent, "entity_description", None)
                tkey = ent.translation_key or getattr(desc, "translation_key", None)
                assert tkey is not None
                assert tkey in en["entity"][plat_name], (
                    f"Missing EN translation for {plat_name}.{tkey}"
                )
                assert tkey in nl["entity"][plat_name], (
                    f"Missing NL translation for {plat_name}.{tkey}"
                )

        # 3-mode select options & optimization_goal selector (parity already verified)
        assert set(en["entity"]["select"]["systeem_modus"]["state"].keys()) == {
            "slim",
            "afwezig",
            "zomer",
        }
        assert set(en["selector"]["optimization_goal"]["options"].keys()) == {
            "epex",
            "kwh",
        }
        cs_step = en["options"]["step"]["comfort_and_seasons"]
        assert const.CONF_OPTIMIZATION_GOAL in cs_step["data"]
        assert const.CONF_OPTIMIZATION_GOAL in cs_step["data_description"]

        # All 5 Repair issue keys exist in both en and nl
        expected_issue_keys = {
            "sensor_offline",
            "hardware_offline",
            const.REPAIR_ISSUE_EEPROM_DAILY_CAP,
            const.REPAIR_ISSUE_HEATING_MODE_MISMATCH,
            const.REPAIR_ISSUE_FORECAST_OUTAGE_24H,
        }
        assert set(en["issues"].keys()) == expected_issue_keys
        assert set(nl["issues"].keys()) == expected_issue_keys

        # Fix P1-7e: zero stuttering sub-device prefixes on Zone & DHW entities
        for lang_name, payload in (("en", en), ("nl", nl)):
            sens = payload["entity"]["sensor"]
            bsens = payload["entity"]["binary_sensor"]
            for wk_key in (
                "woonkamer_geschatte_vloertemperatuur",
                "woonkamer_geschatte_pvc_oppervlaktetemperatuur",
                "woonkamer_ongeplande_warmtelast",
                "woonkamer_vloer_afgiftevermogen",
                "woonkamer_hindcast_6u",
                "fit_woonkamer",
            ):
                name = sens[wk_key]["name"].lower()
                assert not name.startswith(("woonkamer", "living room")), (
                    f"{lang_name} sensor.{wk_key} stutters: {name!r}"
                )
            for kt_key in (
                "kantoor_geschatte_vloertemperatuur",
                "kantoor_geschatte_pvc_oppervlaktetemperatuur",
                "kantoor_ongeplande_warmtelast",
                "kantoor_vloer_afgiftevermogen",
                "kantoor_hindcast_6u",
                "fit_kantoor",
            ):
                name = sens[kt_key]["name"].lower()
                assert not name.startswith(("kantoor", "attic office")), (
                    f"{lang_name} sensor.{kt_key} stutters: {name!r}"
                )
            for dhw_key, bucket in (
                ("sww_status", sens),
                ("sww_gepland_slot", sens),
                ("legionella_laatste_60c", sens),
                ("sww_actief", bsens),
                ("legionella_actief", bsens),
            ):
                name = bucket[dhw_key]["name"].lower()
                assert not name.startswith(
                    ("warmtapwater", "sww", "hot water", "dhw")
                ), f"{lang_name} {dhw_key} stutters: {name!r}"

    asyncio.run(_run())


# ============================================================================
# 12. Wave 3 Targeted Regressions (P0-1, P1-1c, P1-4b, P1-5, P1-6, Gather)
# ============================================================================


def test_option_a_paused_1m_tick_passive_streaks_kpi_and_no_fsm_mutation() -> None:
    """Option A: paused 1m tick makes 0 calls, skips FSM/MHI, updates streaks/KPI/HB."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        hass.states.set(e.dhw_top_temp, "60.5", last_reported=ts_dt)
        hass.states.set(e.wp_dhw_temp_ntc, "59.8", last_reported=ts_dt)
        hass.states.set(e.wp_power_consumption, "1000.0", last_reported=ts_dt)
        hass.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)
        hass.states.set(e.epex_price_eur_kwh, "0.15", last_reported=ts_dt)

        entry = _make_entry("opt_a_paused_1m")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_config_entry_first_refresh()
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        assert coord.runtime_state.active_control is False
        coord.last_control_intent = _make_populated_snapshot(
            coord, now_utc
        ).control_intent
        coord._pending_clear_ac_override = True
        fsm_before = coord.execution_fsm.export_persistence(
            utc_now=now_utc, mono_now=1000.0
        )
        exec_before = coord.runtime_state.execution
        ov_before = coord.runtime_state.overrides

        # 15 paused 1m ticks at 60.5 °C -> hot-hold stamps at tick 5 (300 s),
        # 60 °C legionella stamps at tick 15 (900 s), KPI & heartbeat advance,
        # while FSM, MHI, _pending_clear_ac_override & HA services stay untouched!
        for i in range(1, 16):
            ts_i = now_utc + i * 60
            dt_i = datetime.fromtimestamp(ts_i, tz=UTC)
            hass.states.set(e.dhw_top_temp, "60.5", last_reported=dt_i)
            hass.states.set(e.wp_dhw_temp_ntc, "59.8", last_reported=dt_i)
            step = await coord.async_run_execution_tick(
                now_utc=ts_i, mono_now=1000.0 + i * 60.0
            )
            assert step is None
            assert coord.last_step_plan is None
            assert coord.last_heartbeat_utc == ts_i

        assert hass.services.calls == []
        assert coord.execution_fsm.state is l2.ExecutionState.IDLE_OFF
        assert (
            coord.execution_fsm.export_persistence(utc_now=now_utc, mono_now=1000.0)
            == fsm_before
        )
        assert coord.runtime_state.execution == exec_before
        assert coord.runtime_state.overrides == ov_before
        assert coord.mhi_guard.last_sent_cmd is None
        assert coord.mhi_guard.override_until_utc is None
        assert coord._pending_clear_ac_override is True

        assert coord.runtime_state.dhw.dhw_hot_streak_s >= 300
        assert coord.runtime_state.dhw.last_dhw_completed_utc == now_utc + 300
        assert coord.runtime_state.dhw.legionella_above_60c_s >= 900
        assert coord.runtime_state.dhw.last_legionella_60c_utc == now_utc + 900
        assert coord.runtime_state.kpi.today.epex_weighted_den > 0.0
        assert coord.last_kpi_snapshot is not None
        assert coord.last_kpi_snapshot.epex_weighted_ct_kwh == pytest.approx(15.0)

        # Tank -> Room completion edge while paused stamps last_dhw_completed_utc.
        t_tank = now_utc + 16 * 60
        hass.states.set(
            e.wp_threeway_valve,
            "Tank",
            last_reported=datetime.fromtimestamp(t_tank, tz=UTC),
        )
        hass.states.set(
            e.dhw_top_temp,
            "52.0",
            last_reported=datetime.fromtimestamp(t_tank, tz=UTC),
        )
        assert (
            await coord.async_run_execution_tick(
                now_utc=t_tank, mono_now=1000.0 + 16 * 60.0
            )
            is None
        )
        assert coord.runtime_state.dhw.dhw_hot_streak_s == 0
        assert coord.data.dhw_active is True

        t_done = now_utc + 17 * 60
        hass.states.set(
            e.wp_threeway_valve,
            "Room",
            last_reported=datetime.fromtimestamp(t_done, tz=UTC),
        )
        hass.states.set(
            e.dhw_top_temp,
            "52.5",
            last_reported=datetime.fromtimestamp(t_done, tz=UTC),
        )
        assert (
            await coord.async_run_execution_tick(
                now_utc=t_done, mono_now=1000.0 + 17 * 60.0
            )
            is None
        )
        assert coord.runtime_state.dhw.last_dhw_completed_utc == t_done
        assert coord.data.dhw_active is False
        assert hass.services.calls == []
        await coord.async_shutdown()

    asyncio.run(_run())


def test_option_a_paused_15m_tick_live_wp_run_compensation_guard_and_dhw_backup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Option A: paused 15m tick derives live wp_run & guards comp/DHW backup."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)

        entry = _make_entry("opt_a_paused_15m")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        # Seed paused state with guests_active=True (would save 52 °C if active)
        # and recent run_stopped_utc (would yield rem_off_slots > 0 if active).
        coord.runtime_state = replace(
            coord.runtime_state,
            active_control=False,
            mode=replace(coord.runtime_state.mode, guests_active=True),
            dhw=replace(coord.runtime_state.dhw, saved_dhw_target_c=None),
            execution=replace(
                coord.runtime_state.execution,
                wp_currently_running=False,
                run_stopped_utc=now_utc - 60,
            ),
        )

        captured: list[planning_pipeline.PlanningPipelineInput] = []
        real_pipeline = planning_pipeline.run_planning_pipeline

        def _spy_pipeline(
            pipe_in: planning_pipeline.PlanningPipelineInput,
            *args: Any,
            **kwargs: Any,
        ) -> planning_pipeline.PlanningPipelineOutput:
            captured.append(pipe_in)
            return real_pipeline(pipe_in, *args, **kwargs)

        monkeypatch.setattr(planning_pipeline, "run_planning_pipeline", _spy_pipeline)

        # Case 1: Legacy compensation curve shift (z1_target=0, outlet=29.2 °C,
        # f_comp=24 Hz >= 15 Hz, threeway=Room) -> wp_run=True, active_cv_t_sup_c=29!
        hass.states.set(e.wp_heating_mode, "compensation", last_reported=ts_dt)
        hass.states.set(
            e.wp_z1_climate, "heat", {"temperature": 0.0}, last_reported=ts_dt
        )
        hass.states.set(e.wp_outlet_temp, "29.2", last_reported=ts_dt)
        hass.states.set(e.wp_compressor_freq, "24.0", last_reported=ts_dt)
        hass.states.set(e.wp_threeway_valve, "Room", last_reported=ts_dt)

        intent1 = await coord.async_run_plan_tick(
            now_utc=now_utc, refresh_forecasts=False
        )
        assert intent1 is not None
        assert len(captured) == 1
        assert captured[0].wp_cv_running_now is True
        assert captured[0].active_cv_t_sup_c == 29
        assert captured[0].remaining_min_run_slots == 0
        assert captured[0].remaining_min_off_slots == 0
        # Paused 15m tick MUST NOT mutate saved_dhw_target_c!
        assert coord.runtime_state.dhw.saved_dhw_target_c is None

        # Case 2: Tank active with f_comp=45 Hz -> NOT a CV run!
        hass.states.set(e.wp_threeway_valve, "Tank", last_reported=ts_dt)
        hass.states.set(e.wp_compressor_freq, "45.0", last_reported=ts_dt)
        await coord.async_run_plan_tick(now_utc=now_utc + 900, refresh_forecasts=False)
        assert captured[1].wp_cv_running_now is False
        assert captured[1].active_cv_t_sup_c is None
        assert captured[1].remaining_min_run_slots == 0
        assert captured[1].remaining_min_off_slots == 0
        assert coord.runtime_state.dhw.saved_dhw_target_c is None

        # Case 3: Direct mode with valid z1_target=30 -> uses 30 °C directly.
        hass.states.set(e.wp_heating_mode, "direct", last_reported=ts_dt)
        hass.states.set(
            e.wp_z1_climate, "heat", {"temperature": 30.0}, last_reported=ts_dt
        )
        hass.states.set(e.wp_threeway_valve, "Room", last_reported=ts_dt)
        hass.states.set(e.wp_compressor_freq, "22.0", last_reported=ts_dt)
        await coord.async_run_plan_tick(now_utc=now_utc + 1800, refresh_forecasts=False)
        assert captured[2].wp_cv_running_now is True
        assert captured[2].active_cv_t_sup_c == 30
        await coord.async_shutdown()

    asyncio.run(_run())


def test_option_a_pause_and_cutover_transitions_sanitize_and_reconcile() -> None:
    """Option A: pause sanitizes/preserves history; cutover reconciles FSM & MHI."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 60) * 60
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        entry = _make_entry("opt_a_transitions")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        # Put coordinator in active control with CV_RUNNING, EEPROM history,
        # run_stopped_utc, last_step_plan, _pending_clear_ac_override, & drain timer.
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        eeprom_hist = (now_utc - 1200, now_utc - 600)
        stopped_ts = now_utc - 3600
        coord.runtime_state = replace(
            coord.runtime_state,
            execution=l2.ExecutionPersistenceState(
                fsm_state=l2.ExecutionState.CV_RUNNING,
                wp_currently_running=True,
                run_started_utc=now_utc - 600,
                run_stopped_utc=stopped_ts,
                harvest_started_utc=now_utc - 120,
                last_z1_target_c=29,
                eeprom_write_timestamps_24h=eeprom_hist,
            ),
            overrides=replace(
                coord.runtime_state.overrides,
                mhi_override_until_utc=None,
                mhi_last_sent_cmd=None,
            ),
        )
        coord.last_step_plan = _make_populated_snapshot(coord, now_utc).step_plan
        coord._pending_clear_ac_override = True
        drain_cancelled = False

        def _cancel_drain() -> None:
            nonlocal drain_cancelled
            drain_cancelled = True

        coord._drain_followup_unsub = _cancel_drain

        # 1. Pause transition (True -> False): cancels drain timer, clears transient
        #    fields, sanitizes CV_RUNNING -> IDLE_OFF while preserving EEPROM & stop ts!
        await coord.async_set_active_control(enabled=False)
        assert drain_cancelled is True
        assert coord._drain_followup_unsub is None
        assert coord.last_step_plan is None
        assert coord._pending_clear_ac_override is False
        assert coord.runtime_state.active_control is False
        assert coord.runtime_state.execution.fsm_state is l2.ExecutionState.IDLE_OFF
        assert coord.runtime_state.execution.wp_currently_running is False
        assert coord.runtime_state.execution.harvest_started_utc is None
        assert coord.runtime_state.execution.eeprom_write_timestamps_24h == eeprom_hist
        assert coord.runtime_state.execution.run_stopped_utc == stopped_ts
        assert coord.data.status_summary_nl.startswith("[Sturing uit] ")

        # 2. Cutover transition (False -> True) with idle WP & live AC already heating:
        #    reconciles FSM to IDLE_OFF (NO spurious 20m cooldown!) and MHI adopts
        #    live AC without false IR-override.
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        hass.states.set(
            e.ac_kantoor_climate,
            "heat",
            {
                "temperature": 21.0,
                "fan_mode": "medium",
                "fan_modes": ["quiet", "low", "medium"],
                "swing_mode": "lowest",
                "swing_modes": ["lowest"],
            },
            last_reported=ts_dt,
        )
        coord._pending_clear_ac_override = True
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        assert coord.runtime_state.active_control is True
        assert coord._pending_clear_ac_override is False
        assert coord.execution_fsm.state is l2.ExecutionState.IDLE_OFF
        assert coord.mhi_guard.override_until_utc is None

        # Next live tick with CV + AC demand starts VALVE_PREOPEN immediately
        # (no spurious 20m MIN_OFF_COOLDOWN) and adopts live AC with 0 false override!
        coord.last_control_intent = _make_populated_snapshot(
            coord, now_utc
        ).control_intent
        step_live = await coord.async_run_execution_tick()
        assert step_live is not None
        assert step_live.fsm_state is l2.ExecutionState.VALVE_PREOPEN
        assert l2.ReasonCode.MIN_OFF_COOLDOWN not in step_live.reasons
        assert coord.mhi_guard.override_until_utc is None
        assert coord.runtime_state.overrides.mhi_override_until_utc is None

        # 3. Cutover while live hardware IS actively heating reconciles to CV_RUNNING!
        await coord.async_set_active_control(enabled=False)
        hass.states.set(
            e.wp_z1_climate, "heat", {"temperature": 29.0}, last_reported=ts_dt
        )
        hass.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)
        hass.states.set(e.pump_secondary_switch, "on", last_reported=ts_dt)
        hass.states.set(e.valve_bg, "on", last_reported=ts_dt)
        await coord.async_set_active_control(enabled=True)
        assert coord.execution_fsm.state is l2.ExecutionState.CV_RUNNING
        await coord.async_shutdown()

    asyncio.run(_run())


def test_wave3_p1_4b_forecast_outage_24h_zomer_and_kwh_optimization_goal() -> None:
    """P1-4b: ZOMER & KWH+no-EPEX suppress outage; EPEX-goal or weather outage fires."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        t_kwh = now_utc + 100 * 3600
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc)
        hass.config_entries.add(
            "energyzero",
            SimpleNamespace(entry_id="ez_kwh_entry", state="loaded"),
        )
        ez_calls: list[dict[str, Any]] = []
        hass.services.register(
            "energyzero",
            "get_energy_prices",
            lambda payload: (ez_calls.append(dict(payload)), {"prices": {}})[1],
        )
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

        entry = _make_entry("w3_p1_4b_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]

        def _cancel_debounce() -> None:
            if coord._plan_debounce_unsub is not None:
                coord._plan_debounce_unsub()
                coord._plan_debounce_unsub = None

        await coord.async_setup()
        _cancel_debounce()
        coord.last_horizon = l2.HorizonForecast(
            t0_utc=now_utc,
            slots=(),
            quality=l2.ForecastQuality.FALLBACK,
            epex_resolution="quarter",
            covers_tomorrow=False,
            has_live_epex_prices=False,
        )

        # Manual ZOMER suppresses forecast_outage_24h even after > 24 h.
        await coord.async_set_system_mode(l2.SystemMode.ZOMER)
        _cancel_debounce()
        await coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        await coord.async_run_execution_tick(
            now_utc=now_utc + 25 * 3600, mono_now=1000.0 + 25 * 3600.0
        )
        assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H not in coord.active_problem_codes

        # In SLIM (EPEX goal), forecast_outage_24h fires once FALLBACK lasts >= 24 h.
        await coord.async_set_system_mode(l2.SystemMode.SLIM)
        _cancel_debounce()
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
        _cancel_debounce()
        coord.runtime_state = replace(
            coord.runtime_state,
            forecast_cache=l2.ForecastCacheSnapshot(),
        )
        await coord.async_run_plan_tick(now_utc=t_kwh, refresh_forecasts=True)
        assert ez_calls == []
        assert coord.last_horizon is not None
        assert coord.last_horizon.has_live_epex_prices is False
        assert coord.last_horizon.quality is l2.ForecastQuality.FULL

        await coord.async_run_execution_tick(now_utc=t_kwh, mono_now=500_000.0)
        await coord.async_run_execution_tick(
            now_utc=t_kwh + 25 * 3600, mono_now=500_000.0 + 25 * 3600.0
        )
        assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H not in coord.active_problem_codes

        # KWH goal with missing weather STILL falls back and raises 24 h warning.
        t_no_weather = t_kwh + 26 * 3600
        coord.runtime_state = replace(
            coord.runtime_state,
            forecast_cache=l2.ForecastCacheSnapshot(),
        )
        await coord.async_run_plan_tick(now_utc=t_no_weather, refresh_forecasts=False)
        assert coord.last_horizon is not None
        assert coord.last_horizon.has_live_epex_prices is False
        assert coord.last_horizon.quality is l2.ForecastQuality.FALLBACK

        await coord.async_run_execution_tick(now_utc=t_no_weather, mono_now=700_000.0)
        assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H not in coord.active_problem_codes
        await coord.async_run_execution_tick(
            now_utc=t_no_weather + 24 * 3600, mono_now=700_000.0 + 24 * 3600.0
        )
        assert const.REPAIR_ISSUE_FORECAST_OUTAGE_24H in coord.active_problem_codes
        await coord.async_shutdown()

    asyncio.run(_run())


def test_wave3_p1_5_kantoor_stale_ac_stop_overrides_active_mhi_ir_override() -> None:
    """P1-5: 1m kantoor stale AC emergency stop overrides active MHI IR override."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 60) * 60
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        hass.states.set(
            e.ac_kantoor_climate,
            "heat",
            {
                "temperature": 23.0,
                "fan_mode": "low",
                "fan_modes": ["quiet", "low", "medium"],
                "swing_mode": "lowest",
                "swing_modes": ["lowest"],
            },
            last_reported=ts_dt,
        )

        entry = _make_entry("w3_p1_5_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        eff_mode = l2.EffectiveModeSnapshot(
            configured_mode=l2.SystemMode.SLIM,
            effective_mode=l2.SystemMode.SLIM,
            cooling_active=False,
            manual_summer_lock=False,
            reason=l2.ReasonCode.ON_TARGET,
        )
        coord.last_control_intent = l2.ControlIntent(
            generated_utc=now_utc,
            mode=eff_mode,
            cv_run_requested=False,
            t_sup_target_c=None,
            dhw_run_requested=False,
            dhw_force_pulse=False,
            dhw_target_temp_c=None,
            legionella_heater_requested=False,
            buffer_harvesting_allowed=True,
            summer_exercise_requested=False,
            zone_intents={
                zk: l2.ZoneIntent(
                    zone_key=zk,
                    kind=l2.ValveIntentKind.OFF,
                    valve_open=False,
                    t_set_display_c=20.0,
                    t_set_internal_c=20.0,
                    reason=l2.ReasonCode.ON_TARGET,
                )
                for zk in l2.CANONICAL_ZONE_KEYS
            },
            office_ac_intent=l2.OfficeAcIntent(
                l2.OfficeMode.AC_MAINTAIN,
                "heat",
                20.5,
                "quiet",
                send_command=True,
                reason=l2.ReasonCode.OFFICE_AC_MAINTAIN,
            ),
        )

        # Activate MHI IR override until +2 h and verify healthy tick respects it.
        override_until = now_utc + 7200
        coord.mhi_guard.restore_override(override_until)
        coord.runtime_state = replace(
            coord.runtime_state,
            overrides=replace(
                coord.runtime_state.overrides,
                mhi_override_until_utc=override_until,
            ),
        )
        hass.services.calls.clear()
        await coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        assert coord.mhi_guard.is_override_active(now_utc) is True
        assert not any(
            dom == "climate" and data.get("entity_id") == e.ac_kantoor_climate
            for dom, _, data, _ in hass.services.calls
        )

        # Kantoor thermometer goes stale/unavailable -> 1m emergency stop MUST
        # clear the MHI IR override and dispatch AC off!
        hass.states.set(
            house_config.ROOM_SENSORS["kantoor"].temp_entity_id, "unavailable"
        )
        hass.services.calls.clear()
        await coord.async_run_execution_tick(now_utc=now_utc + 60, mono_now=1060.0)
        assert any(
            dom == "climate"
            and srv in ("turn_off", "set_hvac_mode")
            and data.get("entity_id") == e.ac_kantoor_climate
            and (srv == "turn_off" or data.get("hvac_mode") == "off")
            for dom, srv, data, _ in hass.services.calls
        )
        assert coord.mhi_guard.override_until_utc is None
        assert coord.runtime_state.overrides.mhi_override_until_utc is None
        await coord.async_shutdown()

    asyncio.run(_run())


def test_wave3_p1_6_barrier2_stuck_pump_heattank_and_coordinator_rollback() -> None:
    """P1-6: Barrier 2 stuck-pump abort, Heat+Tank aliases & failure rollback."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        e = house_config.HOUSE_ENTITIES

        # 1. Barrier 2: stuck EC pump (`ec_pump_on=True`, `ec_pump_cmd=None`)
        #    aborts closing the last open valve and reports `"valves_close"`.
        hass_b2 = _FakeHass()
        _seed_healthy_house(hass_b2, now_utc, entities=e)
        ad_b2 = actuators.ActuatorAdapter(hass_b2, e)  # type: ignore[arg-type]
        failed_abort = await ad_b2.async_apply(
            l2.ActuatorStepPlan(
                fsm_state=l2.ExecutionState.IDLE_OFF,
                desired=_make_desired(ec_pump_on=False),
                ec_pump_cmd=None,
                valve_cmds={l2.ZoneKey.WK: False},
            ),
            live_telemetry=_make_telemetry(
                ts_utc=now_utc,
                ec_pump_on=True,
                valve_open_by_zone={
                    zk: (zk is l2.ZoneKey.WK) for zk in l2.CANONICAL_ZONE_KEYS
                },
            ),
            active_control=True,
        )
        assert hass_b2.services.calls == []
        assert "valves_close" in failed_abort

        # Barrier 2 still allows closing one zone when another online valve stays open.
        failed_ok = await ad_b2.async_apply(
            l2.ActuatorStepPlan(
                fsm_state=l2.ExecutionState.CV_RUNNING,
                desired=_make_desired(
                    ec_pump_on=True,
                    valve_open_by_zone={
                        zk: (zk is l2.ZoneKey.WK) for zk in l2.CANONICAL_ZONE_KEYS
                    },
                ),
                ec_pump_cmd=None,
                valve_cmds={l2.ZoneKey.BADKAMER: False},
            ),
            live_telemetry=_make_telemetry(
                ts_utc=now_utc,
                ec_pump_on=True,
                valve_open_by_zone={
                    zk: (zk in (l2.ZoneKey.WK, l2.ZoneKey.BADKAMER))
                    for zk in l2.CANONICAL_ZONE_KEYS
                },
            ),
            active_control=True,
        )
        assert failed_ok == frozenset()
        assert any(
            dom == "switch"
            and srv == "turn_off"
            and data.get("entity_id") == [e.valve_badkamer]
            for dom, srv, data, _ in hass_b2.services.calls
        )

        # 2. Heat+Tank / HeatTank operating-mode aliases resolve cleanly.
        for alias_label in ("Heat+Tank", "HeatTank"):
            hass_ht = _FakeHass()
            _seed_healthy_house(hass_ht, now_utc, entities=e)
            hass_ht.states.set(
                e.wp_operating_mode,
                "Heat",
                {"options": ["Heat", alias_label, "Tank"]},
            )
            ad_ht = actuators.ActuatorAdapter(hass_ht, e)  # type: ignore[arg-type]
            plan_ht = l2.ActuatorStepPlan(
                fsm_state=l2.ExecutionState.DHW_RUNNING,
                desired=_make_desired(wp_operating_mode="heat_dhw"),
                wp_operating_mode_cmd="heat_dhw",
            )
            failed_ht = await ad_ht.async_apply(
                plan_ht,
                live_telemetry=_make_telemetry(
                    ts_utc=now_utc, wp_operating_mode="Heat"
                ),
                active_control=True,
            )
            assert failed_ht == frozenset()
            assert any(
                dom == "select"
                and srv == "select_option"
                and data.get("option") == alias_label
                for dom, srv, data, _ in hass_ht.services.calls
            )

        # 3. Coordinator rollback on failing MHI climate.* call -> next tick
        #    does NOT trigger a false IR-override and retries cleanly.
        hass_c = _FakeHass()
        _seed_healthy_house(hass_c, now_utc, entities=e)
        entry_c = _make_entry("w3_rollback_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass_c, entry_c)  # type: ignore[arg-type]
        await coord.async_setup()
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        eff_mode = l2.EffectiveModeSnapshot(
            configured_mode=l2.SystemMode.SLIM,
            effective_mode=l2.SystemMode.SLIM,
            cooling_active=False,
            manual_summer_lock=False,
            reason=l2.ReasonCode.ON_TARGET,
        )
        idle_zones = {
            zk: l2.ZoneIntent(
                zone_key=zk,
                kind=l2.ValveIntentKind.OFF,
                valve_open=False,
                t_set_display_c=20.0,
                t_set_internal_c=20.0,
                reason=l2.ReasonCode.ON_TARGET,
            )
            for zk in l2.CANONICAL_ZONE_KEYS
        }
        coord.last_control_intent = l2.ControlIntent(
            generated_utc=now_utc,
            mode=eff_mode,
            cv_run_requested=False,
            t_sup_target_c=None,
            dhw_run_requested=False,
            dhw_force_pulse=False,
            dhw_target_temp_c=None,
            legionella_heater_requested=False,
            buffer_harvesting_allowed=True,
            summer_exercise_requested=False,
            zone_intents=idle_zones,
            office_ac_intent=l2.OfficeAcIntent(
                l2.OfficeMode.AC_PREHEAT,
                "heat",
                21.0,
                "medium",
                send_command=True,
                reason=l2.ReasonCode.OFFICE_AC_PREHEAT,
            ),
        )
        hass_c.services.fail_predicate = lambda dom, _srv, data: (
            ha.HomeAssistantError("MHI bridge error")
            if (dom == "climate" and data.get("entity_id") == e.ac_kantoor_climate)
            else None
        )
        await coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        assert coord.mhi_guard.last_sent_cmd is None
        assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
        assert coord.mhi_guard.override_until_utc is None

        # Next minute (past 15 s echo grace, AC still physically off): NO false
        # IR-override, retries heat command cleanly once service recovers.
        hass_c.services.fail_predicate = None
        hass_c.services.calls.clear()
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
            for dom, srv, data, _ in hass_c.services.calls
        )

        # 4. Coordinator rollback on failing `"dhw_start"` call -> rolls back
        #    Force DHW pulse & EEPROM write, then retries cleanly on next tick.
        hass_c.states.set(e.ac_kantoor_climate, "off")
        coord.mhi_guard.clear_override()
        coord.last_control_intent = l2.ControlIntent(
            generated_utc=now_utc + 120,
            mode=eff_mode,
            cv_run_requested=False,
            t_sup_target_c=None,
            dhw_run_requested=True,
            dhw_force_pulse=True,
            dhw_target_temp_c=None,
            legionella_heater_requested=False,
            buffer_harvesting_allowed=True,
            summer_exercise_requested=False,
            zone_intents=idle_zones,
            office_ac_intent=l2.OfficeAcIntent(
                l2.OfficeMode.OFF,
                "off",
                None,
                "quiet",
                send_command=False,
            ),
        )
        hass_c.services.fail_predicate = lambda dom, _srv, data: (
            ha.HomeAssistantError("HeishaMon MQTT offline")
            if (
                (dom == "select" and data.get("entity_id") == e.wp_operating_mode)
                or (dom == "switch" and data.get("entity_id") == e.wp_force_dhw_switch)
            )
            else None
        )
        await coord.async_run_execution_tick(now_utc=now_utc + 120, mono_now=2000.0)
        assert coord.runtime_state.execution.eeprom_write_timestamps_24h == ()
        assert coord.execution_fsm._dhw_pulse_sent is False

        # Service recovers -> next tick retries both operating mode & Force DHW.
        hass_c.services.fail_predicate = None
        hass_c.services.calls.clear()
        step_retry = await coord.async_run_execution_tick(
            now_utc=now_utc + 180, mono_now=2060.0
        )
        assert step_retry is not None
        assert step_retry.wp_operating_mode_cmd == "heat_dhw"
        assert step_retry.wp_force_dhw_cmd is True
        assert len(coord.runtime_state.execution.eeprom_write_timestamps_24h) == 1
        await coord.async_shutdown()

    asyncio.run(_run())


def test_wave3_forecast_fetcher_parallel_gather_and_error_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `async_refresh_cache` runs 4 sources concurrently & isolates errors."""

    async def _run() -> None:
        now_utc = 1_770_012_000
        hass = _FakeHass()
        hass.config_entries.add(
            "energyzero", SimpleNamespace(entry_id="ez_p", state="loaded")
        )
        hass.config_entries.add(
            "forecast_solar", SimpleNamespace(entry_id="fs_p", state="loaded")
        )
        hass.states.set(
            house_config.HOUSE_ENTITIES.weather_entity,
            "cloudy",
            {"wind_speed_unit": "m/s"},
        )

        # 4-way concurrency barrier: deadlocks unless asyncio.gather runs all 4.
        all_entered = asyncio.Event()
        started: set[str] = set()
        in_flight = 0
        max_in_flight = 0

        async def _enter_barrier(source: str) -> None:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            started.add(source)
            if len(started) == 4:
                all_entered.set()
            else:
                await asyncio.wait_for(all_entered.wait(), timeout=2.0)

        async def _ez_async(_payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal in_flight
            await _enter_barrier("energyzero")
            try:
                return {
                    "prices": {
                        str(now_utc + i * 900): 0.15 + 0.01 * i for i in range(8)
                    }
                }
            finally:
                in_flight -= 1

        async def _weather_fail(_payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal in_flight
            await _enter_barrier("weather")
            try:
                raise RuntimeError("weather API 503")
            finally:
                in_flight -= 1

        async def _solar_async(_payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal in_flight
            await _enter_barrier("forecast_solar")
            try:
                return {
                    "fs_p": {
                        "wh_period": {
                            str(now_utc): 100.0,
                            str(now_utc + 3600): 250.0,
                        }
                    }
                }
            finally:
                in_flight -= 1

        async def _sched_async(_payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal in_flight
            await _enter_barrier("schedule")
            try:
                return {
                    "schedule.woonkamer": {
                        "monday": [{"from": "07:00:00", "to": "22:00:00"}]
                    }
                }
            finally:
                in_flight -= 1

        hass.services.register("energyzero", "get_energy_prices", _ez_async)
        hass.services.register("weather", "get_forecasts", _weather_fail)
        hass.services.register("forecast_solar", "get_forecast", _solar_async)
        hass.services.register("schedule", "get_schedule", _sched_async)

        fetcher = forecast_fetcher.ForecastFetcher(
            hass,  # type: ignore[arg-type]
            house_config.HOUSE_ENTITIES,
            monotonic=lambda: 1000.0,
        )
        merged = await fetcher.async_refresh_cache(
            None,
            now_utc=now_utc,
            schedule_entity_ids=("schedule.woonkamer",),
            force_epex=True,
            force_weather=True,
            force_solar=True,
            force_schedules=True,
            now_mono=1000.0,
        )
        assert started == {
            "energyzero",
            "weather",
            "forecast_solar",
            "schedule",
        }
        assert max_in_flight == 4
        assert merged.epex_fetched_utc == now_utc
        assert len(merged.epex_prices_eur_kwh) == 8
        assert merged.weather_fetched_utc is None
        assert merged.weather_anchors == ()
        assert merged.solar_fetched_utc == now_utc
        assert len(merged.solar_wh_by_ts) == 2
        assert "schedule.woonkamer" in merged.schedules_by_entity

        # Unexpected exception escaping one gather coroutine is isolated cleanly.
        hass.services.register(
            "weather",
            "get_forecasts",
            lambda _p: {
                house_config.HOUSE_ENTITIES.weather_entity: {
                    "forecast": [
                        {
                            "datetime": datetime.fromtimestamp(
                                now_utc, tz=UTC
                            ).isoformat(),
                            "temperature": 7.0,
                            "wind_speed": 3.0,
                            "humidity": 80.0,
                            "condition": "cloudy",
                        }
                    ]
                }
            },
        )

        async def _boom_solar(*_args: Any, **_kwargs: Any) -> Any:
            raise ValueError("unexpected solar parser crash")

        monkeypatch.setattr(fetcher, "async_fetch_solar", _boom_solar)
        merged2 = await fetcher.async_refresh_cache(
            merged,
            now_utc=now_utc + 900,
            schedule_entity_ids=("schedule.woonkamer",),
            force_epex=False,
            force_weather=True,
            force_solar=True,
            force_schedules=False,
            now_mono=5000.0,
        )
        assert merged2.weather_fetched_utc == now_utc + 900
        assert len(merged2.weather_anchors) == 1
        assert len(merged2.epex_prices_eur_kwh) == 8
        assert "schedule.woonkamer" in merged2.schedules_by_entity

    asyncio.run(_run())


def test_wave3_p1_1c_monotonic_dt_exec_and_persisted_summer_exit_mhi_cmd() -> None:
    """P1-1c: monotonic `dt_exec_s` immune to wall-clock jump & v2 persistence."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        # Cool wk (18.0 °C < 20.0 - 0.8 = 19.2 °C) during auto ZOMER so each
        # execution tick increments `_wk_cold_streak_s` by exact `dt_exec_s`.
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        hass.states.set(
            house_config.ROOM_SENSORS["wk"].temp_entity_id,
            "18.0",
            {"unit_of_measurement": "°C"},
            last_reported=ts_dt,
        )

        entry = _make_entry("w3_p1_1c_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        coord.runtime_state = replace(
            coord.runtime_state,
            mode=replace(
                coord.runtime_state.mode,
                system_mode=l2.SystemMode.ZOMER,
                manual_summer_lock=False,
            ),
        )
        coord._wk_cold_streak_s = 0
        coord._last_exec_mono = None

        await coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        assert coord._wk_cold_streak_s == 60

        # +72 h forward wall-clock jump with +60 s monotonic -> dt_exec_s == 60.
        await coord.async_run_execution_tick(
            now_utc=now_utc + 72 * 3600, mono_now=1060.0
        )
        assert coord._wk_cold_streak_s == 120

        # -24 h backward wall-clock jump with +60 s monotonic -> dt_exec_s == 60.
        await coord.async_run_execution_tick(
            now_utc=now_utc - 24 * 3600, mono_now=1120.0
        )
        assert coord._wk_cold_streak_s == 180
        await coord.async_shutdown()

        # Verify manual_summer_exit_utc & mhi_last_sent_cmd survive Store save/reload
        # and are restored into BetonBatterijCoordinator on boot.
        hass2 = _FakeHass()
        _seed_healthy_house(hass2, now_utc, entities=e)
        store = persistence.RuntimeStateStore(hass2)  # type: ignore[arg-type]
        sent_cmd = l2.MhiAcCommand(
            hvac_mode="heat",
            target_temp_c=21.5,
            fan_mode="low",
            swing_mode="lowest",
        )
        persisted = l2.RuntimePersistenceState(
            active_control=True,
            mode=l2.ModeState(
                system_mode=l2.SystemMode.SLIM,
                manual_summer_exit_utc=now_utc - 600,
            ),
            overrides=l2.OverrideState(
                mhi_override_until_utc=None,
                mhi_last_sent_cmd=sent_cmd,
            ),
        )
        await store.async_save(persisted)
        reloaded = await store.async_load()
        assert reloaded.mode.manual_summer_exit_utc == now_utc - 600
        assert reloaded.overrides.mhi_last_sent_cmd == sent_cmd

        entry2 = _make_entry("w3_p1_1c_boot")
        coord2 = coord_mod.BetonBatterijCoordinator(hass2, entry2)  # type: ignore[arg-type]
        coord2.runtime_store = store
        await coord2.async_config_entry_first_refresh()
        assert coord2.runtime_state.mode.manual_summer_exit_utc == now_utc - 600
        assert coord2.runtime_state.overrides.mhi_last_sent_cmd == sent_cmd
        assert coord2.mhi_guard.last_sent_cmd == sent_cmd
        await coord2.async_shutdown()

    asyncio.run(_run())


def test_pause_clears_mhi_last_sent_cmd_no_false_override_and_mid_tick_race() -> None:
    """Pause clears `mhi_last_sent_cmd` so paused AC edits don't latch override."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 60) * 60
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        entry = _make_entry("pause_mhi_clear_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        eff_mode = l2.EffectiveModeSnapshot(
            configured_mode=l2.SystemMode.SLIM,
            effective_mode=l2.SystemMode.SLIM,
            cooling_active=False,
            manual_summer_lock=False,
            reason=l2.ReasonCode.ON_TARGET,
        )
        idle_zones = {
            zk: l2.ZoneIntent(
                zone_key=zk,
                kind=l2.ValveIntentKind.OFF,
                valve_open=False,
                t_set_display_c=20.0,
                t_set_internal_c=20.0,
                reason=l2.ReasonCode.ON_TARGET,
            )
            for zk in l2.CANONICAL_ZONE_KEYS
        }
        ac_heat_intent = l2.ControlIntent(
            generated_utc=now_utc,
            mode=eff_mode,
            cv_run_requested=False,
            t_sup_target_c=None,
            dhw_run_requested=False,
            dhw_force_pulse=False,
            dhw_target_temp_c=None,
            legionella_heater_requested=False,
            buffer_harvesting_allowed=True,
            summer_exercise_requested=False,
            zone_intents=idle_zones,
            office_ac_intent=l2.OfficeAcIntent(
                l2.OfficeMode.AC_PREHEAT,
                "heat",
                21.0,
                "medium",
                send_command=True,
                reason=l2.ReasonCode.OFFICE_AC_PREHEAT,
            ),
        )
        coord.last_control_intent = ac_heat_intent

        # 1. Live tick sends MHI AC `"heat"` and records `mhi_last_sent_cmd`.
        step1 = await coord.async_run_execution_tick(now_utc=now_utc, mono_now=1000.0)
        assert step1 is not None
        assert step1.mhi_ac_cmd is not None
        assert step1.mhi_ac_cmd.hvac_mode == "heat"
        assert coord.runtime_state.overrides.mhi_last_sent_cmd is not None
        assert coord.runtime_state.overrides.mhi_last_sent_cmd.hvac_mode == "heat"

        # Seed other override fields to verify pause preserves them.
        wk_ov = l2.ManualTempOverride(l2.ZoneKey.WK, 21.5, now_utc, now_utc + 7200)
        coord.runtime_state = replace(
            coord.runtime_state,
            overrides=replace(
                coord.runtime_state.overrides,
                zone_overrides=(wk_ov,),
                hybrid_office_mode=l2.OfficeMode.AC_PREHEAT,
                hybrid_last_fan_mode="medium",
            ),
        )

        # 2. User pauses -> `mhi_last_sent_cmd` cleared, other override fields intact.
        await coord.async_set_active_control(enabled=False)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None
        assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
        assert coord.runtime_state.overrides.zone_overrides == (wk_ov,)
        assert (
            coord.runtime_state.overrides.hybrid_office_mode is l2.OfficeMode.AC_PREHEAT
        )
        assert coord.runtime_state.overrides.hybrid_last_fan_mode == "medium"

        # 3. Live AC turns `"off"` while paused; user resumes -> first live tick
        #    must NOT latch `OFFICE_OVERRIDE` / `mhi_override_until_utc`.
        hass.states.set(
            e.ac_kantoor_climate,
            "off",
            {
                "temperature": 21.0,
                "fan_mode": "quiet",
                "fan_modes": ["quiet", "low", "medium"],
                "swing_mode": "lowest",
                "swing_modes": ["lowest"],
            },
            last_reported=ts_dt,
        )
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None
        assert coord.mhi_guard.last_sent_cmd is None

        hass.services.calls.clear()
        step_resume = await coord.async_run_execution_tick(
            now_utc=now_utc + 120, mono_now=1120.0
        )
        assert step_resume is not None
        assert l2.ReasonCode.OFFICE_OVERRIDE not in step_resume.reasons
        assert coord.mhi_guard.override_until_utc is None
        assert coord.runtime_state.overrides.mhi_override_until_utc is None
        assert step_resume.mhi_ac_cmd is not None
        assert step_resume.mhi_ac_cmd.hvac_mode == "heat"

        # 4. Concurrent mid-tick pause during a failing Phase-2 actuator call:
        #    `_execution_lock` serializes rollback & pause cleanly, preserving
        #    `mhi_last_sent_cmd=None` and `run_started_utc=None`.
        hass.states.set(e.ac_kantoor_climate, "off", last_reported=ts_dt)
        coord.mhi_guard.restore_override(
            None,
            l2.MhiAcCommand(
                hvac_mode="off",
                target_temp_c=None,
                fan_mode=None,
                swing_mode="lowest",
            ),
        )
        coord.runtime_state = replace(
            coord.runtime_state,
            execution=replace(
                coord.runtime_state.execution,
                run_started_utc=now_utc - 600,
            ),
            overrides=replace(
                coord.runtime_state.overrides,
                mhi_last_sent_cmd=coord.mhi_guard.last_sent_cmd,
            ),
        )

        pause_tasks: list[asyncio.Task[None]] = []

        async def _pause_and_fail_mhi(payload: dict[str, Any]) -> None:
            if payload.get("entity_id") == e.ac_kantoor_climate:
                pause_tasks.append(
                    asyncio.create_task(coord.async_set_active_control(enabled=False))
                )
                await asyncio.sleep(0)
                raise ha.HomeAssistantError("MHI bridge error mid-pause")

        hass.services.register("climate", "set_hvac_mode", _pause_and_fail_mhi)
        await coord.async_run_execution_tick(now_utc=now_utc + 180, mono_now=1180.0)
        assert len(pause_tasks) == 1
        await asyncio.wait_for(pause_tasks[0], timeout=2.0)
        assert coord.runtime_state.active_control is False
        assert coord.runtime_state.overrides.mhi_last_sent_cmd is None
        assert coord.runtime_state.execution.run_started_utc is None
        assert coord.runtime_state.execution.fsm_state is l2.ExecutionState.IDLE_OFF
        await coord.async_shutdown()

    asyncio.run(_run())


def test_pause_clears_run_started_utc_so_fresh_wp_run_honors_min_run_on_resume() -> (
    None
):
    """Pause clears `run_started_utc` so a fresh WP run gets a fresh `min_run_s`."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 60) * 60
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        entry = _make_entry("pause_run_started_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        # Seed a live WP run whose `run_started_utc` is > 60 min ago (`min_run_s`),
        # plus durable fields that MUST survive pause.
        old_start = now_utc - 4200
        stopped_ts = now_utc - 7200
        defrost_ts = now_utc - 5000
        z1_write_ts = now_utc - 4000
        exercise_ts = now_utc - 86_400
        eeprom_hist = (now_utc - 4000, now_utc - 3900)
        coord.runtime_state = replace(
            coord.runtime_state,
            execution=l2.ExecutionPersistenceState(
                fsm_state=l2.ExecutionState.CV_RUNNING,
                wp_currently_running=True,
                run_started_utc=old_start,
                run_stopped_utc=stopped_ts,
                harvest_started_utc=now_utc - 300,
                defrost_ended_utc=defrost_ts,
                last_z1_write_utc=z1_write_ts,
                last_z1_target_c=29,
                last_summer_exercise_utc=exercise_ts,
                eeprom_write_timestamps_24h=eeprom_hist,
            ),
        )

        # User pauses -> `run_started_utc` is cleared while durable fields stay.
        await coord.async_set_active_control(enabled=False)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None
        ex_paused = coord.runtime_state.execution
        assert ex_paused.fsm_state is l2.ExecutionState.IDLE_OFF
        assert ex_paused.wp_currently_running is False
        assert ex_paused.run_started_utc is None
        assert ex_paused.harvest_started_utc is None
        assert ex_paused.run_stopped_utc == stopped_ts
        assert ex_paused.defrost_ended_utc == defrost_ts
        assert ex_paused.last_z1_write_utc == z1_write_ts
        assert ex_paused.last_z1_target_c == 29
        assert ex_paused.last_summer_exercise_utc == exercise_ts
        assert ex_paused.eeprom_write_timestamps_24h == eeprom_hist

        # While paused, WP stops and later starts a fresh CV run (`f_comp=25 Hz`).
        hass.states.set(
            e.wp_z1_climate, "heat", {"temperature": 29.0}, last_reported=ts_dt
        )
        hass.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)
        hass.states.set(e.pump_secondary_switch, "on", last_reported=ts_dt)
        hass.states.set(e.valve_bg, "on", last_reported=ts_dt)

        # User resumes -> FSM reconciles to CV_RUNNING with a fresh `min_run_s` anchor.
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None
        t_resume_mono = time.monotonic()
        t_resume_utc = int(ha.dt_util.utcnow().timestamp())
        assert coord.execution_fsm.state is l2.ExecutionState.CV_RUNNING
        assert coord.runtime_state.execution.run_started_utc is not None
        assert coord.runtime_state.execution.run_started_utc >= t_resume_utc - 5

        # Next 1m tick with `cv_run_requested=False` MUST keep compressor running
        # under `min_run_s` (no immediate short-cycle shutdown).
        eff_mode = l2.EffectiveModeSnapshot(
            configured_mode=l2.SystemMode.SLIM,
            effective_mode=l2.SystemMode.SLIM,
            cooling_active=False,
            manual_summer_lock=False,
            reason=l2.ReasonCode.ON_TARGET,
        )
        coord.last_control_intent = l2.ControlIntent(
            generated_utc=t_resume_utc,
            mode=eff_mode,
            cv_run_requested=False,
            t_sup_target_c=None,
            dhw_run_requested=False,
            dhw_force_pulse=False,
            dhw_target_temp_c=None,
            legionella_heater_requested=False,
            buffer_harvesting_allowed=True,
            summer_exercise_requested=False,
            zone_intents={
                zk: l2.ZoneIntent(
                    zone_key=zk,
                    kind=l2.ValveIntentKind.OFF,
                    valve_open=False,
                    t_set_display_c=20.0,
                    t_set_internal_c=20.0,
                    reason=l2.ReasonCode.ON_TARGET,
                )
                for zk in l2.CANONICAL_ZONE_KEYS
            },
            office_ac_intent=l2.OfficeAcIntent(
                l2.OfficeMode.OFF,
                "off",
                None,
                "quiet",
                send_command=False,
            ),
        )
        hass.services.calls.clear()
        step_next = await coord.async_run_execution_tick(
            now_utc=t_resume_utc + 60, mono_now=t_resume_mono + 60.0
        )
        assert step_next is not None
        assert step_next.fsm_state is l2.ExecutionState.CV_RUNNING
        assert step_next.desired.wp_z1_mode == "heat"
        assert step_next.wp_z1_mode_cmd is None
        assert not any(
            dom == "climate"
            and data.get("entity_id") == e.wp_z1_climate
            and (srv == "turn_off" or data.get("hvac_mode") == "off")
            for dom, srv, data, _ in hass.services.calls
        )
        await coord.async_shutdown()

    asyncio.run(_run())


def test_cutover_and_boot_export_reconciled_fsm_and_pause_bumps_plan_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cutover/boot export reconciled FSM persistence; pause bumps plan version."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 60) * 60
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        hass.states.set(
            e.wp_z1_climate, "heat", {"temperature": 29.0}, last_reported=ts_dt
        )
        hass.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)
        hass.states.set(e.pump_secondary_switch, "on", last_reported=ts_dt)
        hass.states.set(e.valve_bg, "on", last_reported=ts_dt)

        entry = _make_entry("cutover_export_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        captured: list[planning_pipeline.PlanningPipelineInput] = []
        real_pipeline = planning_pipeline.run_planning_pipeline

        def _spy_pipeline(
            pipe_in: planning_pipeline.PlanningPipelineInput,
            *args: Any,
            **kwargs: Any,
        ) -> planning_pipeline.PlanningPipelineOutput:
            captured.append(pipe_in)
            return real_pipeline(pipe_in, *args, **kwargs)

        monkeypatch.setattr(planning_pipeline, "run_planning_pipeline", _spy_pipeline)

        # 1. False -> True while live WP is actively heating exports CV_RUNNING
        #    and `run_started_utc` immediately (before any 1m tick).
        await coord.async_set_active_control(enabled=True)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        assert coord.runtime_state.execution.fsm_state is l2.ExecutionState.CV_RUNNING
        assert coord.runtime_state.execution.wp_currently_running is True
        assert coord.runtime_state.execution.run_started_utc is not None

        # A 0.5 s post-cutover plan tick immediately sees
        # `remaining_min_run_slots == 4`.
        plan_ts = coord.runtime_state.execution.run_started_utc + 1
        intent = await coord.async_run_plan_tick(
            now_utc=plan_ts, refresh_forecasts=False
        )
        assert intent is not None
        assert len(captured) == 1
        assert captured[0].wp_cv_running_now is True
        assert captured[0].remaining_min_run_slots == 4

        # 2. True -> False increments `_planning_input_version` and schedules replan.
        ver_before = coord._planning_input_version
        await coord.async_set_active_control(enabled=False)
        assert coord._planning_input_version == ver_before + 1
        assert coord._plan_debounce_unsub is not None
        await coord.async_shutdown()

        # 3. Boot `_async_setup()` with `active_control=True` and live heating WP
        #    exports reconciled CV_RUNNING persistence immediately on startup.
        hass2 = _FakeHass()
        _seed_healthy_house(hass2, now_utc, entities=e)
        hass2.states.set(
            e.wp_z1_climate, "heat", {"temperature": 29.0}, last_reported=ts_dt
        )
        hass2.states.set(e.wp_compressor_freq, "25.0", last_reported=ts_dt)
        hass2.states.set(e.pump_secondary_switch, "on", last_reported=ts_dt)
        hass2.states.set(e.valve_bg, "on", last_reported=ts_dt)
        store2 = persistence.RuntimeStateStore(hass2)  # type: ignore[arg-type]
        await store2.async_save(
            l2.RuntimePersistenceState(
                active_control=True,
                execution=l2.ExecutionPersistenceState(
                    fsm_state=l2.ExecutionState.IDLE_OFF,
                    wp_currently_running=False,
                    run_started_utc=None,
                ),
            )
        )
        coord2 = coord_mod.BetonBatterijCoordinator(
            hass2,  # type: ignore[arg-type]
            _make_entry("boot_export_entry"),
        )
        coord2.runtime_store = store2
        await coord2.async_setup()
        assert coord2.runtime_state.execution.fsm_state is l2.ExecutionState.CV_RUNNING
        assert coord2.runtime_state.execution.wp_currently_running is True
        assert coord2.runtime_state.execution.run_started_utc is not None
        await coord2.async_shutdown()

    asyncio.run(_run())


def test_steady_warm_dhw_boiler_does_not_amplify_runtime_disk_saves() -> None:
    """Steady warm DHW boiler triggers at most 1 save at threshold, then 0."""

    async def _run() -> None:
        now_utc = 1_770_026_400
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        hass.states.set(e.dhw_top_temp, "52.0", last_reported=ts_dt)
        hass.states.set(e.wp_dhw_temp_ntc, "51.5", last_reported=ts_dt)

        entry = _make_entry("warm_dhw_save_amp_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None
        assert coord.runtime_state.active_control is False

        save_ticks: list[int] = []
        orig_sched = coord.runtime_store.schedule_save
        current_tick = 0

        def _spy_sched(
            state: l2.RuntimePersistenceState, delay_s: float = 30.0
        ) -> None:
            save_ticks.append(current_tick)
            orig_sched(state, delay_s=delay_s)

        coord.runtime_store.schedule_save = _spy_sched  # type: ignore[method-assign]

        # 10 consecutive paused 1m ticks at steady warm boiler (52.0 °C):
        # threshold crosses on tick 5 (300 s); ticks 6..10 trigger 0 saves.
        for i in range(1, 11):
            current_tick = i
            ts_i = now_utc + i * 60
            dt_i = datetime.fromtimestamp(ts_i, tz=UTC)
            hass.states.set(e.dhw_top_temp, "52.0", last_reported=dt_i)
            hass.states.set(e.wp_dhw_temp_ntc, "51.5", last_reported=dt_i)
            step = await coord.async_run_execution_tick(
                now_utc=ts_i, mono_now=1000.0 + i * 60.0
            )
            assert step is None

        assert coord.runtime_state.dhw.dhw_hot_streak_s == 600
        assert coord.runtime_state.dhw.last_dhw_completed_utc == now_utc + 300
        assert len(save_ticks) <= 1
        assert save_ticks == [5]
        assert [t for t in save_ticks if t > 5] == []
        await coord.async_shutdown()

    asyncio.run(_run())


def test_h1_summer_cooling_mhi_ac_untouched_while_heating_stopped() -> None:
    """H1: ZOMER / cooling leaves attic AC cool/dry/fan_only untouched, stops heat."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 60) * 60
        ts_dt = datetime.fromtimestamp(now_utc, tz=UTC)
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)
        entry = _make_entry("h1_summer_ac_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        await coord.async_setup()
        await coord.async_set_active_control(enabled=True)
        await coord.async_set_system_mode(l2.SystemMode.ZOMER)
        if coord._plan_debounce_unsub is not None:
            coord._plan_debounce_unsub()
            coord._plan_debounce_unsub = None

        # Even if stale 15m base intent still wanted AC heat, cooling modes stay on.
        pop_intent = _make_populated_snapshot(coord, now_utc).control_intent
        assert pop_intent is not None
        coord.last_control_intent = pop_intent

        for idx, cool_mode in enumerate(("cool", "dry", "fan_only"), start=1):
            hass.states.set(
                e.ac_kantoor_climate,
                cool_mode,
                {"temperature": 22.0, "fan_mode": "low"},
                last_reported=ts_dt,
            )
            hass.services.calls.clear()
            await coord.async_run_execution_tick(
                now_utc=now_utc + idx * 60, mono_now=1000.0 + idx * 60.0
            )
            assert not any(
                dom == "climate" and data.get("entity_id") == e.ac_kantoor_climate
                for dom, _, data, _ in hass.services.calls
            )

        # If attic AC is actively heating during ZOMER, it MUST be turned off!
        hass.states.set(
            e.ac_kantoor_climate,
            "heat",
            {"temperature": 21.0, "fan_mode": "low"},
            last_reported=ts_dt,
        )
        hass.services.calls.clear()
        await coord.async_run_execution_tick(now_utc=now_utc + 300, mono_now=1300.0)
        assert any(
            dom == "climate"
            and srv == "set_hvac_mode"
            and data.get("entity_id") == e.ac_kantoor_climate
            and data.get("hvac_mode") == "off"
            for dom, srv, data, _ in hass.services.calls
        )
        await coord.async_shutdown()

    asyncio.run(_run())


def test_h2_actuator_service_call_timeout_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H2/R3: Hung HA service call times out cleanly and reports failed step."""

    async def _run() -> None:
        now_utc = 1_770_000_000
        e = house_config.HOUSE_ENTITIES
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc, entities=e)

        async def _hang(_payload: dict[str, Any]) -> None:
            await asyncio.Event().wait()

        hass.services.register("switch", "turn_on", _hang)
        monkeypatch.setattr(actuators, "_ACTUATOR_CALL_TIMEOUT_S", 0.05)

        adapter = actuators.ActuatorAdapter(hass, e)  # type: ignore[arg-type]
        plan = l2.ActuatorStepPlan(
            fsm_state=l2.ExecutionState.CV_RUNNING,
            desired=_make_desired(
                ec_pump_on=True,
                valve_open_by_zone={
                    zk: (zk is l2.ZoneKey.WK) for zk in l2.CANONICAL_ZONE_KEYS
                },
            ),
            valve_cmds={l2.ZoneKey.WK: True},
            ec_pump_cmd=True,
        )
        failed = await asyncio.wait_for(
            adapter.async_apply(
                plan,
                live_telemetry=_make_telemetry(ts_utc=now_utc, ec_pump_on=False),
                active_control=True,
            ),
            timeout=1.0,
        )
        assert "valves_open" in failed
        assert "pump_on" in failed

    asyncio.run(_run())


def test_read_live_epex_skips_flat_or_fallback_prices() -> None:
    """KPI 1 EPEX reader skips flat/fallback horizon prices and reads live slots."""
    now_utc = 1_770_026_400
    hass = _FakeHass()
    e = house_config.HOUSE_ENTITIES
    _seed_healthy_house(hass, now_utc, entities=e)
    hass.states.set(e.epex_price_eur_kwh, "unavailable")
    entry = _make_entry("synth_epex_entry")
    coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]

    slot = l2.ForecastSlot(
        ts_utc=now_utc,
        p_kaal_eur_kwh=0.10,
        t_out_c=7.0,
        v_wind_ms=3.0,
        rh_out_pct=80.0,
        rh_source="default",
        p_pv_forecast_w=0.0,
        solar_source="clear_sky_cloud_fallback",
        cloud_cover_frac=0.5,
    )
    # Without live EPEX prices (kWh goal or EPEX fallback), flat 0.10 is skipped.
    coord.last_horizon = l2.HorizonForecast(
        t0_utc=now_utc,
        slots=(slot,),
        quality=l2.ForecastQuality.FALLBACK,
        epex_resolution="quarter",
        covers_tomorrow=False,
        has_live_epex_prices=False,
    )
    assert coord._read_live_epex_eur_kwh(now_utc) is None

    # Live HA EPEX sensor is still used as fallback when available.
    hass.states.set(e.epex_price_eur_kwh, "0.24")
    assert coord._read_live_epex_eur_kwh(now_utc) == pytest.approx(0.24)

    # Horizon with live EPEX prices reads directly from the horizon slot.
    coord.last_horizon = replace(
        coord.last_horizon,
        quality=l2.ForecastQuality.FULL,
        has_live_epex_prices=True,
    )
    assert coord._read_live_epex_eur_kwh(now_utc) == pytest.approx(0.10)


def test_runtime_store_and_coordinator_keep_dirty_flags_when_save_fails() -> None:
    """Save-after-await: RuntimeStateStore and coordinator keep dirty state on error."""

    async def _run() -> None:
        hass = _FakeHass()
        entry = _make_entry("save_err_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]

        async def _boom(_payload: dict[str, Any]) -> None:
            raise OSError("disk error")

        orig_store_save = coord.runtime_store.store.async_save
        coord.runtime_store.store.async_save = _boom  # type: ignore[method-assign]

        # Mutate state and attempt direct persist -> must fail and preserve dirty/fp.
        fp_before = coord._last_persisted_rt_fp
        coord.runtime_state = replace(
            coord.runtime_state,
            mode=replace(coord.runtime_state.mode, comfort_value_ct_per_c2h=45.0),
        )
        with pytest.raises(OSError, match="disk error"):
            await coord._async_persist_runtime_state_unlocked()
        assert coord.runtime_store.is_dirty is True
        assert coord._last_persisted_rt_fp == fp_before

        # Once disk recovers, save succeeds and clears dirty + updates fp.
        coord.runtime_store.store.async_save = orig_store_save  # type: ignore[method-assign]
        await coord._async_persist_runtime_state_unlocked()
        assert coord.runtime_store.is_dirty is False
        assert coord._last_persisted_rt_fp != fp_before
        await coord.async_shutdown()

    asyncio.run(_run())


def test_async_setup_entry_shuts_down_coordinator_on_platform_setup_error() -> None:
    """__init__.async_setup_entry calls coordinator.async_shutdown() on setup error."""
    from custom_components.betonbatterij import async_setup_entry

    async def _run() -> None:
        now_utc = 1_770_026_400
        hass = _FakeHass()
        _seed_healthy_house(hass, now_utc)
        entry = _make_entry("setup_err_entry")

        async def _fail_forward(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("platform setup boom")

        hass.config_entries.async_forward_entry_setups = _fail_forward  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="platform setup boom"):
            await async_setup_entry(hass, entry)  # type: ignore[arg-type]

        coord = entry.runtime_data
        assert coord is not None
        assert coord._is_shut_down is True
        assert coord._unsubs == []
        assert coord._stop_unsub is None

    asyncio.run(_run())


def test_h23_datetime_localizes_naive_and_past_logees_clears_guests() -> None:
    """H23: naive datetimes use coordinator local tz; past logees_tot clears guests."""

    async def _run() -> None:
        hass = _FakeHass()
        entry = _make_entry("h23_dt_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        coord.async_set_updated_data(coord._build_snapshot())

        # Naive winter (CET = UTC+1) & summer (CEST = UTC+2) localized to Amsterdam.
        naive_winter = datetime(2099, 1, 15, 18, 0, 0)
        expected_winter_utc = datetime(2099, 1, 15, 17, 0, 0, tzinfo=UTC)
        dt_vac = dt_platform.BetonBatterijVakantieTerugkeerDateTime(
            coord, "h23_dt_entry"
        )
        await dt_vac.async_set_value(naive_winter)
        assert dt_vac.native_value == expected_winter_utc

        naive_summer = datetime(2099, 7, 15, 18, 0, 0)
        expected_summer_utc = datetime(2099, 7, 15, 16, 0, 0, tzinfo=UTC)
        await dt_vac.async_set_value(naive_summer)
        assert dt_vac.native_value == expected_summer_utc

        # Past timestamp on logees_tot must NOT force guests_active=True!
        dt_guests = dt_platform.BetonBatterijLogeesTotDateTime(coord, "h23_dt_entry")
        sw_guests = switch.BetonBatterijLogeesSwitch(coord, "h23_dt_entry")
        future_dt = datetime.now(UTC).replace(microsecond=0) + timedelta(days=2)
        await dt_guests.async_set_value(future_dt)
        assert sw_guests.is_on is True
        assert dt_guests.native_value == future_dt

        past_dt = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=2)
        await dt_guests.async_set_value(past_dt)
        assert sw_guests.is_on is False
        assert coord.runtime_state.mode.guests_active is False
        assert dt_guests.native_value is None

        # Direct coordinator call with past until_utc also clears guests.
        await coord.async_set_guests(enabled=True, until_utc=int(past_dt.timestamp()))
        assert coord.runtime_state.mode.guests_active is False
        assert coord.runtime_state.mode.guests_until_utc is None
        await coord.async_shutdown()

    asyncio.run(_run())


def test_sww_status_prioritizes_legionella_schedule_over_hot_skip() -> None:
    """SWW status surfaces legionella schedule_sonoff over hot skip."""
    now_utc = 1_770_026_400
    hass = _FakeHass()
    entry = _make_entry("sww_prio_entry")
    coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
    base_snap = _make_populated_snapshot(coord, now_utc)
    hot_dhw_plan = replace(
        base_snap.dhw_plan,  # type: ignore[arg-type]
        action="skip_already_hot",
        reason=l2.ReasonCode.DHW_SKIPPED_HOT,
        block=None,
    )
    sched_leg_plan = replace(
        base_snap.legionella_plan,  # type: ignore[arg-type]
        action="schedule_sonoff",
        reason=l2.ReasonCode.LEGIONELLA_PLANNED,
    )
    snap_sched = replace(
        base_snap,
        dhw_active=False,
        legionella_active=False,
        dhw_plan=hot_dhw_plan,
        legionella_plan=sched_leg_plan,
    )
    assert sensor._sww_status_value(snap_sched, coord).startswith(
        "Legionellacyclus gepland om "
    )


def test_h21_climate_immediate_overrides_boost_and_zomer_suppression() -> None:
    """H21: zero 2 s UI snap-back, persistent boost (incl. kantoor), Zomer gating."""

    async def _run() -> None:
        now_utc = (int(ha.dt_util.utcnow().timestamp()) // 60) * 60
        hass = _FakeHass()
        entry = _make_entry("h21_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
        entry.runtime_data = coord
        base_snap = _make_populated_snapshot(coord, now_utc)
        coord.last_control_intent = base_snap.control_intent
        coord.last_live_zones = dict(base_snap.zone_live_states)
        coord.async_set_updated_data(coord._build_snapshot())

        wk_ent = climate.BetonBatterijClimateEntity(coord, "h21_entry", l2.ZoneKey.WK)
        kt_ent = climate.BetonBatterijClimateEntity(
            coord, "h21_entry", l2.ZoneKey.KANTOOR
        )

        # 1. Manual temp override updates target & override_until IMMEDIATELY.
        await wk_ent.async_set_temperature(temperature=22.5)
        assert wk_ent.hvac_mode == ha.HVACMode.HEAT
        assert wk_ent.native_target_temperature == pytest.approx(22.5)
        assert wk_ent.preset_mode == "none"
        assert wk_ent.extra_state_attributes["override_active"] is True
        assert wk_ent.extra_state_attributes["override_until"] is not None

        # 2. Manual OFF updates hvac_mode & target IMMEDIATELY (no 2 s snap-back).
        await wk_ent.async_turn_off()
        assert wk_ent.hvac_mode == ha.HVACMode.OFF
        assert wk_ent.native_target_temperature is None
        assert wk_ent.extra_state_attributes["override_active"] is True
        assert wk_ent.extra_state_attributes["override_until"] is not None

        # 3. Boost preset shows "boost" immediately on kantoor AND stays "boost"
        #    on wk even when zone_intent.reason is ON_TARGET or DHW_ACTIVE.
        await kt_ent.async_set_preset_mode("boost")
        assert kt_ent.preset_mode == "boost"
        kt_comfort = coord.planner_options.zone_profiles[
            l2.ZoneKey.KANTOOR
        ].comfort_temp_c
        assert kt_ent.native_target_temperature == pytest.approx(round(kt_comfort, 1))
        assert kt_ent.extra_state_attributes["override_active"] is True
        assert kt_ent.extra_state_attributes["override_until"] is not None

        await wk_ent.async_set_preset_mode("boost")
        assert wk_ent.preset_mode == "boost"
        for non_boost_reason in (
            l2.ReasonCode.ON_TARGET,
            l2.ReasonCode.DHW_ACTIVE,
            l2.ReasonCode.WAITING_FOR_SINK,
        ):
            assert coord.last_control_intent is not None
            updated_zones = dict(coord.last_control_intent.zone_intents)
            updated_zones[l2.ZoneKey.WK] = replace(
                updated_zones[l2.ZoneKey.WK], reason=non_boost_reason
            )
            coord.last_control_intent = replace(
                coord.last_control_intent, zone_intents=updated_zones
            )
            coord.async_set_updated_data(coord._build_snapshot())
            assert wk_ent.preset_mode == "boost"

        # 4. Kantoor MHI override exposes mhi_override_until_utc when active.
        mhi_until = now_utc + 3600
        coord.runtime_state = replace(
            coord.runtime_state,
            overrides=replace(
                coord.runtime_state.overrides,
                zone_overrides=(),
                mhi_override_until_utc=mhi_until,
            ),
        )
        coord._last_now_utc = now_utc
        coord.async_set_updated_data(coord._build_snapshot())
        assert kt_ent.extra_state_attributes["override_active"] is True
        assert kt_ent.extra_state_attributes["override_until"] is not None

        # 5. Global stop (Zomer) suppresses override_active/until & boost.
        await coord.async_set_zone_preset(l2.ZoneKey.WK, "boost")
        zomer_snap = replace(
            coord._build_snapshot(),
            mode=l2.EffectiveModeSnapshot(
                configured_mode=l2.SystemMode.ZOMER,
                effective_mode=l2.SystemMode.ZOMER,
                cooling_active=False,
                manual_summer_lock=True,
                reason=l2.ReasonCode.SUMMER,
            ),
        )
        coord.async_set_updated_data(zomer_snap)
        assert wk_ent.hvac_mode == ha.HVACMode.OFF
        assert wk_ent.preset_mode == "none"
        assert wk_ent.native_target_temperature is None
        assert wk_ent.extra_state_attributes["override_active"] is False
        assert wk_ent.extra_state_attributes["override_until"] is None
        assert kt_ent.extra_state_attributes["override_active"] is False
        assert kt_ent.extra_state_attributes["override_until"] is None

        await coord.async_shutdown()

    asyncio.run(_run())


def test_forecast_fetcher_epex_end_date_capping_today_fallback_and_entry_state() -> (
    None
):
    """Verify EPEX end-date cap (<= tomorrow 23:59:59), today fallback & entry state."""

    async def _run() -> None:
        hass = _FakeHass()
        # Regression check: "loaded" in "not_loaded" must NOT select NOT_LOADED entry!
        hass.config_entries.add(
            "energyzero",
            SimpleNamespace(entry_id="ez_not_loaded", state="not_loaded"),
        )
        hass.config_entries.add(
            "energyzero",
            SimpleNamespace(entry_id="ez_loaded", state="loaded"),
        )
        fetcher = forecast_fetcher.ForecastFetcher(
            hass,  # type: ignore[arg-type]
            house_config.HOUSE_ENTITIES,
            tz_name="Europe/Amsterdam",
            monotonic=lambda: 1000.0,
        )
        assert fetcher._discover_config_entry_id("energyzero", None) == "ez_loaded"

        # DST-safe local day end checks (spring 23h & autumn 25h).
        spring_end = forecast_fetcher._local_day_end_utc(
            datetime(2026, 3, 29, tzinfo=UTC).date(), "Europe/Amsterdam"
        )
        assert (
            time_utils.utc_to_local_dt(spring_end, "Europe/Amsterdam").isoformat()
            == "2026-03-29T23:59:59+02:00"
        )
        autumn_end = forecast_fetcher._local_day_end_utc(
            datetime(2026, 10, 25, tzinfo=UTC).date(), "Europe/Amsterdam"
        )
        assert (
            time_utils.utc_to_local_dt(autumn_end, "Europe/Amsterdam").isoformat()
            == "2026-10-25T23:59:59+01:00"
        )

        # 1. Late evening (2026-12-02 23:15 CET): end capped at 2026-12-03 23:59:59
        #    (NEVER spills into 2026-12-04 like now + 40h did).
        t_eve = time_utils.local_wall_to_utc(2026, 12, 2, 23, 15, "Europe/Amsterdam")
        eve_calls: list[dict[str, Any]] = []

        def _ez_evening(payload: dict[str, Any]) -> dict[str, Any]:
            eve_calls.append(dict(payload))
            assert payload["config_entry"] == "ez_loaded"
            assert payload["end"] == "2026-12-03T23:59:59+01:00"
            return {
                "prices": {str(t_eve + i * 900): 0.08 + 0.001 * i for i in range(99)}
            }

        hass.services.register("energyzero", "get_energy_prices", _ez_evening)
        eve_res = await fetcher.async_fetch_epex(t_eve, force=True)
        assert eve_res is not None
        eve_prices, eve_kind = eve_res
        assert eve_kind == "quarter"
        assert len(eve_calls) == 1
        assert forecast_bridge.epex_covers_tomorrow(
            eve_prices, t_eve, tz_name="Europe/Amsterdam"
        )

        # 2. Morning (2026-12-03 06:30 CET) before tomorrow's prices are published:
        #    end=2026-12-04 raises ServiceValidationError -> retries end=2026-12-03
        #    and preserves native quarter resolution!
        t_morn = time_utils.local_wall_to_utc(2026, 12, 3, 6, 30, "Europe/Amsterdam")
        morn_calls: list[dict[str, Any]] = []

        def _ez_morning(payload: dict[str, Any]) -> dict[str, Any]:
            morn_calls.append(dict(payload))
            if payload["end"].startswith("2026-12-04"):
                raise ha.ServiceValidationError(
                    "No price data available for 2026-12-04"
                )
            assert payload["end"] == "2026-12-03T23:59:59+01:00"
            return {
                "prices": {str(t_morn + i * 900): 0.12 + 0.002 * i for i in range(70)}
            }

        hass.services.register("energyzero", "get_energy_prices", _ez_morning)
        morn_res = await fetcher.async_fetch_epex(t_morn, force=True)
        assert morn_res is not None
        morn_prices, morn_kind = morn_res
        assert morn_kind == "quarter"
        assert len(morn_prices) == 70
        assert [c["interval"] for c in morn_calls] == ["quarter", "quarter"]
        assert [c["end"] for c in morn_calls] == [
            "2026-12-04T23:59:59+01:00",
            "2026-12-03T23:59:59+01:00",
        ]

        # 3. Quarter unsupported + tomorrow unpublished -> hourly falls back to today.
        t_morn_hour = (t_morn // 3600) * 3600
        hr_calls: list[dict[str, Any]] = []

        def _ez_hourly_today(payload: dict[str, Any]) -> dict[str, Any]:
            hr_calls.append(dict(payload))
            if payload["interval"] == "quarter":
                raise RuntimeError("quarter unsupported")
            if payload["end"].startswith("2026-12-04"):
                raise ha.HomeAssistantError("No price data available for 2026-12-04")
            return {
                "prices": {
                    str(t_morn_hour + h * 3600): 0.14 + 0.01 * h for h in range(12)
                }
            }

        hass.services.register("energyzero", "get_energy_prices", _ez_hourly_today)
        hr_res = await fetcher.async_fetch_epex(t_morn, force=True)
        assert hr_res is not None
        hr_prices, hr_kind = hr_res
        assert hr_kind == "hour_expanded"
        assert len(hr_prices) == 48
        assert [c["interval"] for c in hr_calls] == ["quarter", "hour", "hour"]

        # 4. Unrecoverable "not loaded" error aborts immediately (1 call, sets backoff).
        nl_calls: list[dict[str, Any]] = []

        def _ez_not_loaded(payload: dict[str, Any]) -> dict[str, Any]:
            nl_calls.append(dict(payload))
            raise ha.ServiceValidationError(
                "Config entry EnergyZero for integration energyzero is not loaded"
            )

        hass.services.register("energyzero", "get_energy_prices", _ez_not_loaded)
        assert await fetcher.async_fetch_epex(t_morn, force=True) is None
        assert len(nl_calls) == 1
        assert fetcher._epex_fail_count == 1
        assert fetcher._epex_next_retry_utc == t_morn + 30

    asyncio.run(_run())


def test_coordinator_boot_race_defers_planning_and_ticks_until_ha_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify boot-time setup defers initial plan & 1m/15m ticks until HA started."""

    async def _run() -> None:
        hass = _FakeHass()
        hass.is_running = False  # type: ignore[attr-defined]
        entry = _make_entry("boot_race_entry")
        coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]

        plan_calls: list[int | None] = []
        exec_calls: list[int | None] = []

        async def _spy_plan_tick(*, now_utc: int | None = None, **_kw: Any) -> None:
            plan_calls.append(now_utc)

        async def _spy_exec_tick(*, now_utc: int | None = None, **_kw: Any) -> None:
            exec_calls.append(now_utc)

        monkeypatch.setattr(coord, "async_run_plan_tick", _spy_plan_tick)
        monkeypatch.setattr(coord, "async_run_execution_tick", _spy_exec_tick)

        await coord.async_setup()

        # During HA startup: NO initial plan debounce timer yet; listening for STARTED.
        assert coord._plan_debounce_unsub is None
        assert coord._start_unsub is not None
        started_listeners = [
            cb for ev, cb in hass.bus.listeners if ev == ha.EVENT_HOMEASSISTANT_STARTED
        ]
        assert len(started_listeners) == 1

        # Scheduled 1m and 15m ticks during boot are safely skipped.
        boot_dt = datetime(2026, 12, 2, 22, 15, 0, tzinfo=UTC)
        await coord._async_on_1m_tick(boot_dt)
        await coord._async_on_15m_tick(boot_dt)
        assert exec_calls == []
        assert plan_calls == []

        # Once HA fires EVENT_HOMEASSISTANT_STARTED, initial plan timer is scheduled
        # and regular ticks run normally.
        hass.is_running = True  # type: ignore[attr-defined]
        started_listeners[0](ha.Event(ha.EVENT_HOMEASSISTANT_STARTED))
        assert coord._start_unsub is None
        assert coord._plan_debounce_unsub is not None

        await coord._async_on_1m_tick(boot_dt)
        await coord._async_on_15m_tick(boot_dt)
        assert exec_calls == [int(boot_dt.timestamp())]
        assert plan_calls == [int(boot_dt.timestamp())]
        await coord.async_shutdown()

        # Shutdown before EVENT_HOMEASSISTANT_STARTED cleanly unsubscribes _start_unsub.
        hass2 = _FakeHass()
        hass2.is_running = False  # type: ignore[attr-defined]
        coord2 = coord_mod.BetonBatterijCoordinator(
            hass2,  # type: ignore[arg-type]
            _make_entry("boot_shutdown_entry"),
        )
        await coord2.async_setup()
        assert coord2._start_unsub is not None
        unsubs_before = hass2.bus.unsub_calls
        await coord2.async_shutdown()
        assert coord2._start_unsub is None
        assert hass2.bus.unsub_calls == unsubs_before + 2  # started + stop

        # Live reload (hass.is_running=True) schedules initial plan immediately.
        hass3 = _FakeHass()
        hass3.is_running = True  # type: ignore[attr-defined]
        coord3 = coord_mod.BetonBatterijCoordinator(
            hass3,  # type: ignore[arg-type]
            _make_entry("reload_running_entry"),
        )
        await coord3.async_setup()
        assert coord3._start_unsub is None
        assert coord3._plan_debounce_unsub is not None
        await coord3.async_shutdown()

    asyncio.run(_run())


def test_status_formatting_live_epex_vs_non_epex_labels() -> None:
    """Verify dayplan & hub status labels with live vs non-live EPEX prices."""
    now_utc = 1_770_026_400
    coord = coord_mod.BetonBatterijCoordinator(
        _FakeHass(),
        _make_entry("fmt_entry"),  # type: ignore[arg-type]
    )
    pop = _make_populated_snapshot(coord, now_utc)
    assert pop.day_plan is not None
    assert pop.step_plan is not None
    epex_plan = pop.day_plan
    flat_plan = replace(pop.day_plan, has_live_epex_prices=False)

    assert (
        status_formatting.format_day_plan_state(epex_plan, pop.mode)
        == "1 blok · 15,5 ct/kWh"
    )
    assert status_formatting.format_day_plan_state(flat_plan, pop.mode) == "1 blok"

    assert (
        status_formatting.format_hub_status_nl(
            pop.mode, epex_plan, None, None, pop.step_plan, active_control=True
        )
        == "Voorverwarmen op goedkope stroom (29 °C)"
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode, flat_plan, None, None, pop.step_plan, active_control=True
        )
        == "Verwarmt vloer op 29 °C"
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode, epex_plan, None, None, None, active_control=True
        )
        == "Op temperatuur — gepland dalblok om 11:00"
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode, flat_plan, None, None, None, active_control=True
        )
        == "Op temperatuur — gepland blok om 11:00"
    )
