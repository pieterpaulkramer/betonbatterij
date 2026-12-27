"""Unit tests for all 8 Home Assistant platforms, throttling, status, & diagnostics."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest
from homeassistant.components.climate import HVACAction, HVACMode
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import UnitOfTemperature
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers.restore_state import RestoreEntity
from homeassistant.util import dt as dt_util

from custom_components.betonbatterij import (
    PLATFORMS,
    binary_sensor,
    button,
    climate,
    const,
    diagnostics,
    number,
    select,
    sensor,
    switch,
)
from custom_components.betonbatterij import (
    datetime as dt_platform,
)
from custom_components.betonbatterij.device_info import register_hub_device
from custom_components.betonbatterij.domain import (
    contracts,
)
from custom_components.betonbatterij.domain import (
    control_contracts as cc,
)
from custom_components.betonbatterij.domain.control import execution_pipeline
from custom_components.betonbatterij.domain.twin import cop_model
from custom_components.betonbatterij.domain.twin.engine import DigitalTwinEngine
from custom_components.betonbatterij.runtime import status_formatting
from tests.conftest import (
    FakeHass,
    make_control_intent,
    make_coordinator,
    make_desired,
    make_populated_snapshot,
    make_telemetry,
)

FROZEN_TWIN_UNIQUE_IDS: frozenset[str] = frozenset(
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


async def _collect_all_entities(
    hass: FakeHass, entry: ConfigEntry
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
            _update_before_add: bool = False,
            _bucket: list[Any] = bucket,
        ) -> None:
            _bucket.extend(list(entities))

        await mod.async_setup_entry(hass, entry, _add)
        by_platform[plat_name] = bucket
        all_entities.extend(bucket)
    return by_platform, all_entities


def _exercise_entity(ent: Any) -> None:
    """Read all public HA properties on `ent` to ensure snapshot-safe rendering."""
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


@pytest.mark.anyio
async def test_entity_inventory_frozen_ids_11_devices_and_snapshot_rendering() -> None:
    """Verify 49 entities, 8 platforms, 11 devices, 18 frozen IDs & clean render."""
    now_utc = 1_770_000_000
    hass, entry, coord = make_coordinator(
        entry_id="inv_entry", now_utc=now_utc, seed_house=True
    )
    coord.async_set_updated_data(coord._build_snapshot())
    hub_device_id = register_hub_device(hass, entry)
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
    assert len({ent.unique_id for ent in all_ents}) == 49
    assert len({ent.entity_id for ent in all_ents}) == 49
    assert FROZEN_TWIN_UNIQUE_IDS.issubset({ent.unique_id for ent in all_ents})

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

    # Twin wk/kantoor sensors share exact same zone sub-devices as climate entities
    by_eid = {ent.entity_id: ent for ent in all_ents}
    assert (
        by_eid["sensor.kantoor_geschatte_vloertemperatuur"].device_info["identifiers"]
        == by_eid["climate.betonbatterij_kantoor"].device_info["identifiers"]
    )
    assert (
        by_eid["sensor.woonkamer_geschatte_vloertemperatuur"].device_info["identifiers"]
        == by_eid["climate.betonbatterij_wk"].device_info["identifiers"]
    )

    # Render all 49 entities against minimal AND richly populated snapshots
    for ent in all_ents:
        await ent.async_added_to_hass()
        _exercise_entity(ent)

    populated = replace(
        make_populated_snapshot(coord, now_utc),
        horizon_epex_settled_slots=32,
        horizon_price_forecast_slots=64,
    )
    coord.async_set_updated_data(populated)
    for ent in all_ents:
        ent._handle_coordinator_update()
        _exercise_entity(ent)

    status_ent = by_eid["sensor.betonbatterij_status"]
    assert set(status_ent.extra_state_attributes.keys()) == {
        "execution_details",
        "primary_activity",
        "secondary_activity",
        "eeprom_writes_24h",
        "zone_summary",
        "forecast_quality",
    }
    assert status_ent.extra_state_attributes["primary_activity"] == "cv_heating"
    assert status_ent.extra_state_attributes["secondary_activity"] == "cv_flow"
    assert (
        status_ent.extra_state_attributes["execution_details"]["active_control"]
        is False
    )
    assert "switch.betonbatterij_actieve_sturing" in by_eid

    dagplan_ent = by_eid["sensor.betonbatterij_dagplan"]
    dagplan_attrs = status_formatting.build_dagplan_attrs(populated)
    assert dagplan_attrs["epex_settled_slots"] == 32
    assert dagplan_attrs["price_forecast_slots"] == 64
    assert dagplan_ent.extra_state_attributes["epex_settled_slots"] == 32
    assert dagplan_ent.extra_state_attributes["price_forecast_slots"] == 64

    # Verify Recorder hygiene & 300 s heartbeat throttling
    hb = by_eid["sensor.betonbatterij_heartbeat"]
    hb_fresh = sensor.BetonBatterijHeartbeatSensor(coord, "inv_entry")
    assert hb_fresh.evaluate_heartbeat(now_utc, 1000.0) is True
    assert hb_fresh.evaluate_heartbeat(now_utc + 60, 1060.0) is False
    assert hb_fresh.evaluate_heartbeat(now_utc + 300, 1300.0) is True
    assert hb_fresh.native_value == datetime.fromtimestamp(now_utc + 300, tz=UTC)
    assert {
        "slots",
        "epex_settled_slots",
        "price_forecast_slots",
    } <= sensor.BetonBatterijL2Sensor._unrecorded_attributes
    assert {
        "slots",
        "epex_settled_slots",
        "price_forecast_slots",
    } <= dagplan_ent._unrecorded_attributes
    assert hb.native_value == datetime.fromtimestamp(now_utc, tz=UTC)


@pytest.mark.anyio
async def test_sensors_and_switch_skip_startup_write_and_preserve_throttle_attrs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Entities skip startup writes, keep class unrecorded attrs, & throttle safely."""
    now_utc = 1_770_026_400
    hass, entry, coord = make_coordinator(entry_id="sensor_throttle_entry")
    pop_snap = make_populated_snapshot(coord, now_utc)
    coord.async_set_updated_data(pop_snap)

    by_plat, all_ents = await _collect_all_entities(hass, entry)
    by_eid = {e.entity_id: e for e in all_ents}
    write_counts: dict[str, int] = {}
    for ent in by_plat["sensor"] + by_plat["switch"]:
        eid = ent.entity_id
        write_counts[eid] = 0

        def _make_counter(key: str) -> Any:
            def _count() -> None:
                write_counts[key] += 1

            return _count

        monkeypatch.setattr(ent, "async_write_ha_state", _make_counter(eid))
        await ent.async_added_to_hass()
    assert all(cnt == 0 for cnt in write_counts.values()), write_counts

    dagplan = by_eid["sensor.betonbatterij_dagplan"]
    assert "_unrecorded_attributes" not in dagplan.__dict__
    assert "slots" in type(dagplan)._unrecorded_attributes

    for hind_eid in ("sensor.woonkamer_hindcast_6u", "sensor.kantoor_hindcast_6u"):
        hind = by_eid[hind_eid]
        assert hind.available is True
        assert hind.native_value is None

    lading = by_eid["sensor.betonbatterij_lading"]
    lading._handle_coordinator_update()
    prev_attrs = dict(lading.extra_state_attributes or {})
    assert prev_attrs
    assert pop_snap.battery_charge is not None
    tiny_nudge = replace(
        pop_snap,
        battery_charge=replace(
            pop_snap.battery_charge,
            soc_pct=pop_snap.battery_charge.soc_pct + 0.1,
            usable_kwh=pop_snap.battery_charge.usable_kwh + 0.42,
        ),
    )
    coord.async_set_updated_data(tiny_nudge)
    lading._handle_coordinator_update()
    assert lading.extra_state_attributes == prev_attrs
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_climate_epex_preheating_ux_kantoor_hybrid_and_overrides() -> None:
    """Verify 9 shared translation keys, stable EPEX target, & 23:00 overrides."""
    now_utc = 1_770_026_400  # 2026-02-02 10:00 UTC (11:00 local)
    hass, entry, coord = make_coordinator(entry_id="clim_entry")
    coord.async_set_updated_data(make_populated_snapshot(coord, now_utc))

    entities: list[climate.BetonBatterijClimateEntity] = []
    await climate.async_setup_entry(hass, entry, entities.extend)
    assert len(entities) == 9
    assert all(
        e.has_entity_name and e.translation_key == "zone_thermostat" for e in entities
    )
    by_zone = {e.extra_state_attributes["zone_key"]: e for e in entities}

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
    assert wk_ent.native_temperature_unit == UnitOfTemperature.CELSIUS
    assert wk_ent.hvac_mode == HVACMode.HEAT
    assert wk_ent.native_target_temperature == pytest.approx(20.0)
    assert wk_ent.target_temperature == pytest.approx(20.0)
    assert wk_ent.hvac_action == HVACAction.PREHEATING
    assert wk_ent.extra_state_attributes["internal_charge_target_c"] == pytest.approx(
        20.8
    )
    assert "office_mode" not in wk_ent.extra_state_attributes

    # ANTI_SHORT_CYCLE_SINK UX: display target stays 18.0 while internal flex
    # ceiling (19.0) is exposed as `internal_charge_target_c`.
    base_snap = coord.data
    assert base_snap is not None
    assert base_snap.control_intent is not None
    sink_snap = replace(
        base_snap,
        control_intent=replace(
            base_snap.control_intent,
            zone_intents={
                **base_snap.control_intent.zone_intents,
                cc.ZoneKey.SLAAPKAMER: cc.ZoneIntent(
                    zone_key=cc.ZoneKey.SLAAPKAMER,
                    kind=cc.ValveIntentKind.ANTI_SHORT_CYCLE_SINK,
                    valve_open=True,
                    t_set_display_c=18.0,
                    t_set_internal_c=19.0,
                    reason=cc.ReasonCode.ANTI_SHORT_CYCLE_SINK,
                    flex_margin_c=1.0,
                ),
            },
        ),
    )
    coord.async_set_updated_data(sink_snap)
    sl_ent = by_zone["slaapkamer"]
    assert sl_ent.native_target_temperature == pytest.approx(18.0)
    assert sl_ent.hvac_action == HVACAction.HEATING
    assert sl_ent.extra_state_attributes["internal_charge_target_c"] == pytest.approx(
        19.0
    )
    coord.async_set_updated_data(base_snap)

    # Kantoor AC_PREHEAT with closed floor valve -> PREHEATING + office_mode
    kt_ent = by_zone["kantoor"]
    assert kt_ent.hvac_action == HVACAction.PREHEATING
    assert kt_ent.extra_state_attributes["office_mode"] == "ac_preheat"

    # Manual temperature override -> ManualTempOverride expiring at 23:00
    await wk_ent.async_set_temperature(temperature=21.5)
    ovs = coord.runtime_state.overrides.zone_overrides
    assert len(ovs) == 1
    assert isinstance(ovs[0], cc.ManualTempOverride)
    assert ovs[0].target_temp_c == pytest.approx(21.5)

    # Boost preset -> BoostOverride; turn_off -> ManualOffOverride
    await kt_ent.async_set_preset_mode("boost")
    assert any(
        isinstance(o, cc.BoostOverride) and o.zone_key is cc.ZoneKey.KANTOOR
        for o in coord.runtime_state.overrides.zone_overrides
    )
    await wk_ent.async_turn_off()
    off_ovs = [
        o
        for o in coord.runtime_state.overrides.zone_overrides
        if isinstance(o, cc.ManualOffOverride) and o.zone_key is cc.ZoneKey.WK
    ]
    assert len(off_ovs) == 1
    assert isinstance(off_ovs[0].expires_at_utc, int)
    assert off_ovs[0].expires_at_utc > off_ovs[0].set_at_utc
    await coord.async_shutdown()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("eff_mode", "cooling_active", "reason"),
    [
        (cc.SystemMode.ZOMER, False, cc.ReasonCode.SUMMER),
        (cc.SystemMode.SLIM, True, cc.ReasonCode.WP_COOLING),
    ],
)
async def test_climate_summer_and_cool_off_rejects_ghost_overrides(
    eff_mode: cc.SystemMode,
    *,
    cooling_active: bool,
    reason: cc.ReasonCode,
) -> None:
    """Summer/Cooling exposes HVACMode.OFF & rejects ghost overrides."""
    now_utc = 1_770_026_400
    _hass, _entry, coord = make_coordinator(entry_id="summer_off_entry")
    snap = replace(
        make_populated_snapshot(coord, now_utc),
        mode=cc.EffectiveModeSnapshot(
            configured_mode=eff_mode,
            effective_mode=eff_mode,
            cooling_active=cooling_active,
            manual_summer_lock=(eff_mode is cc.SystemMode.ZOMER),
            reason=reason,
        ),
    )
    coord.async_set_updated_data(snap)
    ent = climate.BetonBatterijClimateEntity(coord, "summer_off_entry", cc.ZoneKey.WK)

    assert ent.hvac_mode == HVACMode.OFF
    assert ent.hvac_action == HVACAction.OFF
    assert ent.target_temperature is None
    assert ent.preset_mode == "none"

    with pytest.raises(ServiceValidationError):
        await ent.async_set_temperature(temperature=21.0)
    with pytest.raises(ServiceValidationError):
        await ent.async_set_hvac_mode(HVACMode.HEAT)
    with pytest.raises(ServiceValidationError):
        await ent.async_turn_on()
    with pytest.raises(ServiceValidationError):
        await ent.async_set_preset_mode("boost")

    await ent.async_set_hvac_mode(HVACMode.OFF)
    await ent.async_set_preset_mode("none")
    assert coord.runtime_state.overrides.zone_overrides == ()
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_climate_immediate_overrides_boost_and_zomer_suppression() -> None:
    """Zero UI snap-back on overrides, persistent boost (incl. kantoor), Zomer gate."""
    now_utc = (int(dt_util.utcnow().timestamp()) // 60) * 60
    _hass, _entry, coord = make_coordinator(entry_id="imm_ov_entry")
    base_snap = make_populated_snapshot(coord, now_utc)
    coord.last_control_intent = base_snap.control_intent
    coord.last_live_zones = dict(base_snap.zone_live_states)
    coord.async_set_updated_data(coord._build_snapshot())

    wk_ent = climate.BetonBatterijClimateEntity(coord, "imm_ov_entry", cc.ZoneKey.WK)
    kt_ent = climate.BetonBatterijClimateEntity(
        coord, "imm_ov_entry", cc.ZoneKey.KANTOOR
    )

    # 1. Manual temp override updates target & override_until immediately.
    await wk_ent.async_set_temperature(temperature=22.5)
    assert wk_ent.hvac_mode == HVACMode.HEAT
    assert wk_ent.native_target_temperature == pytest.approx(22.5)
    assert wk_ent.preset_mode == "none"
    assert wk_ent.extra_state_attributes["override_active"] is True
    assert wk_ent.extra_state_attributes["override_until"] is not None

    # 2. Manual OFF updates hvac_mode & target immediately.
    await wk_ent.async_turn_off()
    assert wk_ent.hvac_mode == HVACMode.OFF
    assert wk_ent.native_target_temperature is None
    assert wk_ent.extra_state_attributes["override_active"] is True
    assert wk_ent.extra_state_attributes["override_until"] is not None

    # 3. Boost preset shows "boost" immediately on kantoor AND stays "boost" on wk.
    await kt_ent.async_set_preset_mode("boost")
    assert kt_ent.preset_mode == "boost"
    kt_comfort = coord.planner_options.zone_profiles[cc.ZoneKey.KANTOOR].comfort_temp_c
    assert kt_ent.native_target_temperature == pytest.approx(round(kt_comfort, 1))
    assert kt_ent.extra_state_attributes["override_active"] is True
    assert kt_ent.extra_state_attributes["override_until"] is not None

    await wk_ent.async_set_preset_mode("boost")
    assert wk_ent.preset_mode == "boost"
    for non_boost_reason in (
        cc.ReasonCode.ON_TARGET,
        cc.ReasonCode.DHW_ACTIVE,
        cc.ReasonCode.WAITING_FOR_SINK,
    ):
        assert coord.last_control_intent is not None
        updated_zones = dict(coord.last_control_intent.zone_intents)
        updated_zones[cc.ZoneKey.WK] = replace(
            updated_zones[cc.ZoneKey.WK], reason=non_boost_reason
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
    await coord.async_set_zone_preset(cc.ZoneKey.WK, "boost")
    zomer_snap = replace(
        coord._build_snapshot(),
        mode=cc.EffectiveModeSnapshot(
            configured_mode=cc.SystemMode.ZOMER,
            effective_mode=cc.SystemMode.ZOMER,
            cooling_active=False,
            manual_summer_lock=True,
            reason=cc.ReasonCode.SUMMER,
        ),
    )
    coord.async_set_updated_data(zomer_snap)
    assert wk_ent.hvac_mode == HVACMode.OFF
    assert wk_ent.preset_mode == "none"
    assert wk_ent.native_target_temperature is None
    assert wk_ent.extra_state_attributes["override_active"] is False
    assert wk_ent.extra_state_attributes["override_until"] is None
    assert kt_ent.extra_state_attributes["override_active"] is False
    assert kt_ent.extra_state_attributes["override_until"] is None
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_climate_manual_off_atomic_set_temp_and_translated_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ManualOff reports HVACAction.OFF, set_temperature is atomic, errors translate."""
    now_utc = 1_770_026_400
    _hass, entry, coord = make_coordinator(entry_id="clim_atomic_entry")
    pop_snap = make_populated_snapshot(coord, now_utc)
    manual_off = cc.ManualOffOverride(cc.ZoneKey.WK, now_utc, now_utc + 3600)
    coord.async_set_updated_data(
        replace(
            pop_snap,
            zone_overrides=MappingProxyType({cc.ZoneKey.WK: manual_off}),
        )
    )

    wk_clim = climate.BetonBatterijClimateEntity(coord, entry.entry_id, cc.ZoneKey.WK)
    assert wk_clim.hvac_mode == HVACMode.OFF
    assert wk_clim.hvac_action == HVACAction.OFF

    calls: list[str] = []
    orig_override = coord.async_set_zone_override
    orig_hvac = coord.async_set_zone_hvac_mode

    async def _spy_override(zk: cc.ZoneKey | str, temp_c: float) -> None:
        calls.append(f"override:{temp_c}")
        await orig_override(zk, temp_c)

    async def _spy_hvac(zk: cc.ZoneKey | str, mode: Any) -> None:
        calls.append(f"hvac:{mode}")
        await orig_hvac(zk, mode)

    monkeypatch.setattr(coord, "async_set_zone_override", _spy_override)
    monkeypatch.setattr(coord, "async_set_zone_hvac_mode", _spy_hvac)

    # Validation rejects non-finite temps, invalid hvac_modes, and invalid presets.
    with pytest.raises(ServiceValidationError) as exc_info:
        await wk_clim.async_set_temperature(hvac_mode="heat", temperature="bad")
    assert exc_info.value.translation_domain == const.DOMAIN
    assert exc_info.value.translation_key == "invalid_temperature"
    assert calls == []

    for bad_call in (
        wk_clim.async_set_temperature(temperature=float("nan")),
        wk_clim.async_set_temperature(temperature="warm"),
        wk_clim.async_set_temperature(hvac_mode="cool"),
        wk_clim.async_set_hvac_mode(HVACMode.COOL),
        wk_clim.async_set_preset_mode("eco"),
    ):
        with pytest.raises(ServiceValidationError):
            await bad_call

    await wk_clim.async_set_temperature(hvac_mode="heat", temperature=21.5)
    assert calls == ["override:21.5"]

    num_ent = number.BetonBatterijComfortWaardeNumber(coord, entry.entry_id)
    assert num_ent._attr_native_unit_of_measurement == "ct/h"
    with pytest.raises(ServiceValidationError) as num_err:
        await num_ent.async_set_native_value(float("nan"))
    assert num_err.value.translation_key == "invalid_comfort_value"

    sel_ent = select.BetonBatterijSysteemModusSelect(coord, entry.entry_id)
    with pytest.raises(ServiceValidationError) as sel_err:
        await sel_ent.async_select_option("invalid_mode")
    assert sel_err.value.translation_key == "unsupported_system_mode"

    dt_ent = dt_platform.BetonBatterijVakantieTerugkeerDateTime(coord, entry.entry_id)
    bad_dt: Any = "not-a-dt"
    with pytest.raises(ServiceValidationError) as dt_err:
        await dt_ent.async_set_value(bad_dt)
    assert dt_err.value.translation_domain == const.DOMAIN
    assert dt_err.value.translation_key == "invalid_datetime"

    await coord.async_shutdown()


@pytest.mark.anyio
async def test_controls_active_control_guests_vacation_and_hub_entities() -> None:
    """Verify fail-safe Active Control, guests/vacation controls, & Hub UI entities."""
    _hass, _entry, coord = make_coordinator(entry_id="ctrl_entry")
    coord.async_set_updated_data(coord._build_snapshot())

    # Active Control switch: never RestoreEntity, defaults fail-safe OFF
    assert not issubclass(switch.BetonBatterijControlSwitch, RestoreEntity)
    active_desc = next(
        d for d in switch.L2_SWITCH_DESCRIPTIONS if d.key == "actieve_sturing"
    )
    guests_desc = next(d for d in switch.L2_SWITCH_DESCRIPTIONS if d.key == "logees")
    sw_none = switch.BetonBatterijControlSwitch(
        SimpleNamespace(data=None),  # type: ignore[arg-type]
        "ctrl_entry",
        active_desc,
    )
    assert sw_none.is_on is False
    sw_active = switch.BetonBatterijControlSwitch(coord, "ctrl_entry", active_desc)
    assert sw_active.entity_id == "switch.betonbatterij_actieve_sturing"
    assert sw_active.unique_id == "ctrl_entry_actieve_sturing"
    assert sw_active.is_on is False
    await sw_active.async_turn_on()
    assert sw_active.is_on is True
    assert coord.runtime_state.active_control is True
    await sw_active.async_turn_off()
    assert sw_active.is_on is False
    assert coord.runtime_state.active_control is False

    # switch.logees preserves guests_until_utc when turning ON
    sw_guests = switch.BetonBatterijControlSwitch(coord, "ctrl_entry", guests_desc)
    dt_guests = dt_platform.BetonBatterijLogeesTotDateTime(coord, "ctrl_entry")
    future_dt = datetime.now(UTC).replace(microsecond=0) + timedelta(days=3)
    await dt_guests.async_set_value(future_dt)
    assert sw_guests.is_on is True
    assert dt_guests.native_value == future_dt

    await sw_guests.async_turn_on()
    assert sw_guests.is_on is True
    assert dt_guests.native_value == future_dt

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

    # datetime.vakantie_terugkeer sets future and clears via past/None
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

    # Verify select, number, and button control entities.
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
    with pytest.raises(ServiceValidationError):
        await sel_mode.async_select_option("basis")

    num_comfort = number.BetonBatterijComfortWaardeNumber(coord, "ctrl_entry")
    await num_comfort.async_set_native_value(50.0)
    assert num_comfort.native_value == pytest.approx(50.0)
    assert num_comfort.extra_state_attributes["active_preset"] == "strak"

    await coord.async_set_zone_override(cc.ZoneKey.WK, 21.5)
    assert len(coord.runtime_state.overrides.zone_overrides) == 1
    terug_desc = next(d for d in button.BUTTON_DESCRIPTIONS if d.key == "terug_op_slim")
    btn_reset = button.BetonBatterijActionButton(coord, "ctrl_entry", terug_desc)
    await btn_reset.async_press()
    assert coord.runtime_state.overrides.zone_overrides == ()
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_datetime_localizes_naive_and_past_guests_clears_mode() -> None:
    """Naive datetimes use coordinator local tz; past logees_tot clears guests."""
    _hass, _entry, coord = make_coordinator(entry_id="dt_tz_entry")
    coord.async_set_updated_data(coord._build_snapshot())

    # Naive winter (CET = UTC+1) & summer (CEST = UTC+2) localized to Amsterdam.
    naive_winter = datetime(2099, 1, 15, 18, 0, 0)  # noqa: DTZ001
    expected_winter_utc = datetime(2099, 1, 15, 17, 0, 0, tzinfo=UTC)
    dt_vac = dt_platform.BetonBatterijVakantieTerugkeerDateTime(coord, "dt_tz_entry")
    await dt_vac.async_set_value(naive_winter)
    assert dt_vac.native_value == expected_winter_utc

    naive_summer = datetime(2099, 7, 15, 18, 0, 0)  # noqa: DTZ001
    expected_summer_utc = datetime(2099, 7, 15, 16, 0, 0, tzinfo=UTC)
    await dt_vac.async_set_value(naive_summer)
    assert dt_vac.native_value == expected_summer_utc

    # Past timestamp on logees_tot clears guests_active rather than enabling it.
    dt_guests = dt_platform.BetonBatterijLogeesTotDateTime(coord, "dt_tz_entry")
    guests_desc = next(d for d in switch.L2_SWITCH_DESCRIPTIONS if d.key == "logees")
    sw_guests = switch.BetonBatterijControlSwitch(coord, "dt_tz_entry", guests_desc)
    future_dt = datetime.now(UTC).replace(microsecond=0) + timedelta(days=2)
    await dt_guests.async_set_value(future_dt)
    assert sw_guests.is_on is True
    assert dt_guests.native_value == future_dt

    past_dt = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=2)
    await dt_guests.async_set_value(past_dt)
    assert sw_guests.is_on is False
    assert coord.runtime_state.mode.guests_active is False
    assert dt_guests.native_value is None

    await coord.async_set_guests(enabled=True, until_utc=int(past_dt.timestamp()))
    assert coord.runtime_state.mode.guests_active is False
    assert coord.runtime_state.mode.guests_until_utc is None
    await coord.async_shutdown()


def test_status_formatting_live_epex_non_epex_and_sww_legionella_priority() -> None:
    """Verify dayplan, hub status, paused prefix, & legionella SWW priority labels."""
    now_utc = 1_770_026_400
    _hass, _entry, coord = make_coordinator(entry_id="fmt_entry")
    pop = make_populated_snapshot(coord, now_utc)
    assert pop.day_plan is not None
    assert pop.step_plan is not None
    epex_plan = pop.day_plan
    flat_plan = replace(pop.day_plan, has_live_epex_prices=False)

    # Paused prefix iff active_control=False.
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

    assert (
        status_formatting.format_day_plan_state(epex_plan, pop.mode)
        == "1 blok · 15,5 ct/kWh"
    )
    assert status_formatting.format_day_plan_state(flat_plan, pop.mode) == "1 blok"
    assert pop.control_intent is not None

    def _hub(
        mode: cc.EffectiveModeSnapshot,
        plan: cc.DayPlan,
        step: cc.ActuatorStepPlan | None = None,
        intent: cc.ControlIntent | None = None,
    ) -> str:
        return status_formatting.format_hub_status_nl(
            mode, plan, None, None, step, active_control=True, control_intent=intent
        )

    assert _hub(pop.mode, epex_plan, pop.step_plan) == (
        "Voorverwarmen op goedkope stroom (29 °C)"
    )
    away_mode = replace(pop.mode, effective_mode=cc.SystemMode.AFWEZIG)
    wk_base = pop.control_intent.zone_intents[cc.ZoneKey.WK]
    for wk_kind, wk_reason, expected_status in (
        (
            cc.ValveIntentKind.PREHEAT_EPEX,
            cc.ReasonCode.EPEX_CHARGING,
            "Voorverwarmen op goedkope stroom (29 °C)",
        ),
        (
            cc.ValveIntentKind.PRIMARY_DEMAND,
            cc.ReasonCode.AWAY,
            "Verwarmt vloer op 29 °C",
        ),
    ):
        wk_intent = replace(wk_base, kind=wk_kind, reason=wk_reason)
        away_intent = replace(
            pop.control_intent,
            zone_intents={**pop.control_intent.zone_intents, cc.ZoneKey.WK: wk_intent},
        )
        assert _hub(away_mode, epex_plan, pop.step_plan, away_intent) == expected_status
    assert _hub(pop.mode, flat_plan, pop.step_plan) == "Verwarmt vloer op 29 °C"
    assert _hub(pop.mode, epex_plan) == "Op temperatuur — gepland dalblok om 11:00"
    assert _hub(pop.mode, flat_plan) == "Op temperatuur — gepland blok om 11:00"
    assert "27" not in status_formatting.reason_to_nl(cc.ReasonCode.PVC_FLOOR_CAP)

    # SWW status surfaces legionella schedule_sonoff over hot skip.
    assert pop.dhw_plan is not None
    assert pop.legionella_plan is not None
    snap_sched = replace(
        pop,
        dhw_active=False,
        legionella_active=False,
        dhw_plan=replace(
            pop.dhw_plan,
            action="skip_already_hot",
            reason=cc.ReasonCode.DHW_SKIPPED_HOT,
            block=None,
        ),
        legionella_plan=replace(
            pop.legionella_plan,
            action="schedule_sonoff",
            reason=cc.ReasonCode.LEGIONELLA_PLANNED,
        ),
    )
    assert status_formatting.format_sww_status_value(snap_sched).startswith(
        "Legionellacyclus gepland om "
    )


@pytest.mark.anyio
async def test_diagnostics_schema_parity_redaction_and_json_strictness() -> None:
    """Diagnostics redact schedules, serialize strict JSON, & keep 20-key parity."""
    assert {
        "latitude",
        "longitude",
        "unique_id",
        "entity_id",
        "schedule_entity_id",
        const.CONF_JEROEN_API_KEY,
    }.issubset(diagnostics.TO_REDACT)

    now_utc = 1_770_000_000
    hass, entry, coord = make_coordinator(
        entry_id="diag_entry",
        options={
            const.CONF_JEROEN_API_KEY: "dummy-secret-key",
            const.CONF_ZONE_PROFILES: {
                "kantoor": {
                    "comfort_temp_c": 20.5,
                    "schedule_entity_id": "schedule.private_work_hours",
                }
            },
        },
    )
    coord.async_set_updated_data(
        replace(
            make_populated_snapshot(coord, now_utc),
            horizon_epex_settled_slots=28,
            horizon_price_forecast_slots=68,
        )
    )

    diag_pop = await diagnostics.async_get_config_entry_diagnostics(
        hass,
        entry,
    )
    serialized = json.dumps(diag_pop, allow_nan=False)
    assert "schedule.private_work_hours" not in serialized
    assert "dummy-secret-key" not in serialized
    assert diag_pop["entry_options"][const.CONF_JEROEN_API_KEY] == "**REDACTED**"
    rb_diag = diag_pop["ringbuffer"]
    assert set(rb_diag.keys()) == {
        "storage_backend",
        "db_filename",
        "row_count",
        "retention_days",
        "oldest_ts_utc",
        "latest_ts_utc",
    }
    assert rb_diag["storage_backend"] == "sqlite"
    assert rb_diag["db_filename"] == const.TELEMETRY_DB_FILENAME
    assert rb_diag["retention_days"] == const.RINGBUFFER_DAYS
    assert rb_diag["row_count"] == 0
    assert rb_diag["oldest_ts_utc"] == 0
    assert rb_diag["latest_ts_utc"] == 0
    db_path = coord.telemetry_store.db_path
    assert db_path is not None
    assert str(db_path) not in serialized
    assert db_path.parent.name not in serialized
    assert diag_pop["layer2a"]["active_control"] is False
    assert diag_pop["layer2a"]["forecast_quality"] == "full"
    assert diag_pop["layer2a"]["day_plan_summary"]["has_live_epex_prices"] is True
    assert diag_pop["layer2a"]["day_plan_summary"]["epex_settled_slots"] == 28
    assert diag_pop["layer2a"]["day_plan_summary"]["price_forecast_slots"] == 68
    assert diag_pop["layer2a"]["primary_activity"] == "cv_heating"
    assert diag_pop["layer2a"]["secondary_activity"] == "cv_flow"
    assert ("fsm_" + "state") not in diag_pop["layer2a"]
    assert len(diag_pop["layer2a"]) == 20

    # None-snapshot diagnostics must retain exact 20-key parity and fail-safe defaults.
    coord.data = None
    diag_none = await diagnostics.async_get_config_entry_diagnostics(
        hass,
        entry,
    )
    json.dumps(diag_none, allow_nan=False)
    assert set(diag_none["layer2a"]) == set(diag_pop["layer2a"])
    assert diag_none["layer2a"]["active_control"] is False
    assert diag_none["layer2a"]["forecast_quality"] is None
    assert diag_none["layer2a"]["cooling_active"] is False
    assert diag_none["layer2a"]["primary_activity"] is None
    assert diag_none["layer2a"]["secondary_activity"] is None
    assert ("fsm_" + "state") not in diag_none["layer2a"]
    assert "dry_run" not in diag_none["layer2a"]
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_diagnostics_snapshot_without_step_plan_defaults_to_idle() -> None:
    """Populated snapshot with `step_plan=None` reports idle activities."""
    now_utc = 1_770_000_000
    hass, entry, coord = make_coordinator(entry_id="diag_no_step_entry")
    coord.async_set_updated_data(
        replace(make_populated_snapshot(coord, now_utc), step_plan=None)
    )

    diag = await diagnostics.async_get_config_entry_diagnostics(hass, entry)
    json.dumps(diag, allow_nan=False)
    assert diag["layer2a"]["primary_activity"] == "idle"
    assert diag["layer2a"]["secondary_activity"] == "idle"
    assert diag["layer2a"]["eeprom_writes_24h"] == 0
    await coord.async_shutdown()


def _load_translations() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load `en.json` and `nl.json` translation dictionaries."""
    pkg_dir = (
        Path(__file__).resolve().parents[1] / "custom_components" / "betonbatterij"
    )
    en = json.loads((pkg_dir / "translations" / "en.json").read_text(encoding="utf-8"))
    nl = json.loads((pkg_dir / "translations" / "nl.json").read_text(encoding="utf-8"))
    return en, nl


@pytest.mark.anyio
async def test_entity_and_issue_translations_coverage_and_no_stuttering() -> None:
    """Verify entity & issue en/nl translations without stuttering prefixes."""
    en, nl = _load_translations()

    hass, entry, coord = make_coordinator(entry_id="tr_entry")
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

    assert set(en["entity"]["select"]["systeem_modus"]["state"].keys()) == {
        "slim",
        "afwezig",
        "zomer",
    }
    assert set(en["selector"]["optimization_goal"]["options"].keys()) == {"epex", "kwh"}
    cs_step = en["options"]["step"]["comfort_and_seasons"]
    assert const.CONF_OPTIMIZATION_GOAL in cs_step["data"]
    assert const.CONF_OPTIMIZATION_GOAL in cs_step["data_description"]
    assert const.CONF_JEROEN_API_KEY in cs_step["data"]
    assert const.CONF_JEROEN_API_KEY in cs_step["data_description"]
    cs_step_nl = nl["options"]["step"]["comfort_and_seasons"]
    assert const.CONF_JEROEN_API_KEY in cs_step_nl["data"]
    assert const.CONF_JEROEN_API_KEY in cs_step_nl["data_description"]

    expected_issue_keys = {
        "sensor_offline",
        "hardware_offline",
        const.REPAIR_ISSUE_EEPROM_DAILY_CAP,
        const.REPAIR_ISSUE_HEATING_MODE_MISMATCH,
        const.REPAIR_ISSUE_FORECAST_OUTAGE_24H,
    }
    assert set(en["issues"].keys()) == expected_issue_keys
    assert set(nl["issues"].keys()) == expected_issue_keys

    _assert_no_stuttering_prefixes("en", en)
    _assert_no_stuttering_prefixes("nl", nl)


def _assert_no_stuttering_prefixes(lang_name: str, payload: Mapping[str, Any]) -> None:
    """Assert Zone and DHW sub-device entity names omit redundant device prefixes."""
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
        assert not name.startswith(("warmtapwater", "sww", "hot water", "dhw")), (
            f"{lang_name} {dhw_key} stutters: {name!r}"
        )


def test_smart_throttled_sensor_deadband_and_heartbeats() -> None:
    """Verify deadband, zero-clamp, idle heartbeat, and availability transitions."""
    _hass, _entry, coord = make_coordinator(entry_id="test_entry")
    temp_sensor = sensor.SmartThrottledSensor(
        coordinator=coord,
        entry_id="test_entry",
        object_id="woonkamer_geschatte_vloertemperatuur",
        translation_key="woonkamer_geschatte_vloertemperatuur",
        throttle=sensor.DeadbandThrottle(deadband=0.05, max_interval_s=3600.0),
        precision=1,
    )
    assert temp_sensor.entity_id == "sensor.woonkamer_geschatte_vloertemperatuur"
    assert temp_sensor.evaluate_update(20.00, t_mono=0.0) is True
    assert temp_sensor.native_value == pytest.approx(20.0)
    assert temp_sensor.available is True

    assert temp_sensor.evaluate_update(20.03, t_mono=300.0) is False
    assert temp_sensor.evaluate_update(19.97, t_mono=1800.0) is False
    assert temp_sensor.evaluate_update(20.02, t_mono=3600.0) is True
    assert temp_sensor.evaluate_update(20.08, t_mono=3900.0) is True
    assert temp_sensor.native_value == pytest.approx(20.1)

    assert temp_sensor.evaluate_update(None, t_mono=4000.0) is True
    assert temp_sensor.available is False
    assert temp_sensor.evaluate_update(None, t_mono=4300.0) is False
    assert temp_sensor.evaluate_update(20.08, t_mono=4600.0) is True
    assert temp_sensor.available is True

    dist_sensor = sensor.SmartThrottledSensor(
        coordinator=coord,
        entry_id="test_entry",
        object_id="woonkamer_ongeplande_warmtelast",
        translation_key="woonkamer_ongeplande_warmtelast",
        throttle=sensor.DeadbandThrottle(
            deadband=25.0,
            max_interval_s=3600.0,
            zero_clamp_threshold=15.0,
            zero_transition_immediate=True,
        ),
        precision=0,
    )
    assert dist_sensor.evaluate_update(12.0, t_mono=0.0) is True
    assert dist_sensor.native_value == 0
    assert dist_sensor.evaluate_update(-14.5, t_mono=300.0) is False
    assert dist_sensor.evaluate_update(18.0, t_mono=600.0) is True
    assert dist_sensor.native_value == 18

    q_sensor = sensor.SmartThrottledSensor(
        coordinator=coord,
        entry_id="test_entry",
        object_id="woonkamer_vloer_afgiftevermogen",
        translation_key="woonkamer_vloer_afgiftevermogen",
        throttle=sensor.DeadbandThrottle(
            deadband=50.0,
            max_interval_s=900.0,
            idle_zero_max_interval_s=21600.0,
            zero_transition_immediate=True,
        ),
        precision=0,
    )
    assert q_sensor.evaluate_update(0.0, t_mono=0.0) is True
    assert q_sensor.evaluate_update(0.0, t_mono=900.0) is False
    assert q_sensor.evaluate_update(0.0, t_mono=10_800.0) is False
    assert q_sensor.evaluate_update(0.0, t_mono=21_600.0) is True
    assert q_sensor.evaluate_update(35.0, t_mono=21_900.0) is True
    assert q_sensor.native_value == 35
    assert q_sensor.evaluate_update(40.0, t_mono=22_200.0) is False
    assert q_sensor.evaluate_update(40.0, t_mono=22_800.0) is True
    assert q_sensor.evaluate_update(0.0, t_mono=23_100.0) is True
    assert q_sensor.native_value == 0


def test_cop_fit_sensor_dhw_tank_and_post_dhw_idle_supply_temp() -> None:
    """Verify CV-COP supply temperature selection during & right after DHW runs."""
    eng = DigitalTwinEngine()

    def _eval_cop(raw_row: dict[str, float | int]) -> float:
        coord = SimpleNamespace(
            fit_sensor_generation=1,
            engine=eng,
            last_raw_row=raw_row,
            hub_device_id=None,
            hass=None,
            data=None,
        )
        cop_sensor = sensor.BetonBatterijCopFitSensor(
            coordinator=coord,  # type: ignore[arg-type]
            entry_id="test_entry",
        )
        cop_sensor._refresh_from_engine(force=True)
        live = cop_sensor._compute_live_expected_cop()
        assert cop_sensor.native_value == round(live, 2)
        return live

    # 1. Normal CV-run: uses t_wp_out_c (29.0 °C) over t_buf_top_end_c (28.0 °C).
    cop_cv = _eval_cop(
        {
            "flags": const.FLAG_VALID_WK,
            "t_out_dak_c": 7.0,
            "rh_out_pct": 80.0,
            "f_comp_hz": 24.0,
            "t_wp_out_c": 29.0,
            "t_buf_top_end_c": 28.0,
        }
    )
    assert math.isclose(
        cop_cv, cop_model.predict_cop_cv(eng.cop_params, 7.0, 29.0, 80.0), rel_tol=1e-9
    )

    # 2. Active DHW/Tank-run: ignores 58.5 °C boiler water, uses 28.5 °C buffer.
    cop_dhw_buf = _eval_cop(
        {
            "flags": const.FLAG_VALID_WK | const.FLAG_DHW_TANK,
            "t_out_dak_c": 7.0,
            "rh_out_pct": 80.0,
            "f_comp_hz": 48.0,
            "t_wp_out_c": 58.5,
            "t_buf_top_end_c": 28.5,
        }
    )
    cop_at_boiler = cop_model.predict_cop_cv(eng.cop_params, 7.0, 58.5, 80.0)
    assert math.isclose(
        cop_dhw_buf,
        cop_model.predict_cop_cv(eng.cop_params, 7.0, 28.5, 80.0),
        rel_tol=1e-9,
    )
    assert cop_dhw_buf > cop_at_boiler + 1.5

    # 3. Active DHW/Tank-run with NaN buffer sensors: falls back to 30.0 °C.
    cop_dhw_nan = _eval_cop(
        {
            "flags": const.FLAG_VALID_WK | const.FLAG_DHW_TANK,
            "t_out_dak_c": 7.0,
            "rh_out_pct": 80.0,
            "f_comp_hz": 48.0,
            "t_wp_out_c": 58.5,
            "t_buf_top_end_c": float("nan"),
            "t_buf_top_start_c": float("nan"),
        }
    )
    assert math.isclose(
        cop_dhw_nan,
        cop_model.predict_cop_cv(eng.cop_params, 7.0, 30.0, 80.0),
        rel_tol=1e-9,
    )

    # 4. Post-DHW stationary WP (f_comp_hz <= 0.5, hot t_wp_out_c > 40.0): buffer top.
    cop_post_dhw = _eval_cop(
        {
            "flags": const.FLAG_VALID_WK,
            "t_out_dak_c": 7.0,
            "rh_out_pct": 80.0,
            "f_comp_hz": 0.0,
            "t_wp_out_c": 52.0,
            "t_buf_top_end_c": 28.0,
        }
    )
    assert math.isclose(
        cop_post_dhw,
        cop_model.predict_cop_cv(eng.cop_params, 7.0, 28.0, 80.0),
        rel_tol=1e-9,
    )

    # 5. Post-DHW stationary WP with NaN buffer sensors: falls back to 30.0 °C.
    cop_post_dhw_nan = _eval_cop(
        {
            "flags": const.FLAG_VALID_WK,
            "t_out_dak_c": 7.0,
            "rh_out_pct": 80.0,
            "f_comp_hz": 0.0,
            "t_wp_out_c": 52.0,
            "t_buf_top_end_c": float("nan"),
            "t_buf_top_start_c": float("nan"),
        }
    )
    assert math.isclose(
        cop_post_dhw_nan,
        cop_model.predict_cop_cv(eng.cop_params, 7.0, 30.0, 80.0),
        rel_tol=1e-9,
    )

    # 6. Running compressor right after DHW with hot residual outlet -> buffer or 30 °C.
    cop_hot_buf = _eval_cop(
        {
            "flags": const.FLAG_VALID_WK,
            "t_out_dak_c": 7.0,
            "rh_out_pct": 80.0,
            "f_comp_hz": 22.0,
            "t_wp_out_c": 45.0,
            "t_buf_top_end_c": 29.0,
        }
    )
    assert math.isclose(
        cop_hot_buf,
        cop_model.predict_cop_cv(eng.cop_params, 7.0, 29.0, 80.0),
        rel_tol=1e-9,
    )
    cop_hot_nan = _eval_cop(
        {
            "flags": const.FLAG_VALID_WK,
            "t_out_dak_c": 7.0,
            "rh_out_pct": 80.0,
            "f_comp_hz": 22.0,
            "t_wp_out_c": 45.0,
            "t_buf_top_end_c": float("nan"),
            "t_buf_top_start_c": float("nan"),
        }
    )
    assert math.isclose(
        cop_hot_nan,
        cop_model.predict_cop_cv(eng.cop_params, 7.0, 30.0, 80.0),
        rel_tol=1e-9,
    )


def test_cop_fit_sensor_live_5m_deadband_heartbeat_and_gen_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live 5m COP recomputation, 0.05 deadband, 60m heartbeat, & gen."""
    eng = DigitalTwinEngine()
    eng.cop_diagnostics = {"n_cv_samples": 12}
    mono_now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: mono_now)

    coord = SimpleNamespace(
        fit_sensor_generation=1,
        engine=eng,
        hub_device_id=None,
        hass=None,
        data=None,
        last_raw_row={
            "flags": const.FLAG_VALID_WK,
            "t_out_dak_c": 7.0,
            "rh_out_pct": 80.0,
            "f_comp_hz": 24.0,
            "t_wp_out_c": 29.0,
        },
    )
    writes: list[float] = []

    class _TrackedCopSensor(sensor.BetonBatterijCopFitSensor):
        def async_write_ha_state(self) -> None:
            assert self._attr_native_value is not None
            writes.append(float(self._attr_native_value))

    cop_ent = _TrackedCopSensor(
        coordinator=coord,  # type: ignore[arg-type]
        entry_id="test_entry",
    )

    cop_ent._refresh_from_engine(force=True)
    assert len(writes) == 1
    initial_cop = float(cop_ent.native_value)
    assert cop_ent._attr_extra_state_attributes is not None
    assert cop_ent._attr_extra_state_attributes["cop_diagnostics"] == {
        "n_cv_samples": 12
    }

    # Tiny outdoor-temp nudge (< 0.05 COP delta), same generation -> suppressed
    mono_now = 1300.0
    coord.last_raw_row = {**coord.last_raw_row, "t_out_dak_c": 7.1}
    small_cop = round(cop_model.predict_cop_cv(eng.cop_params, 7.1, 29.0, 80.0), 2)
    assert abs(small_cop - initial_cop) < 0.05
    cop_ent._refresh_from_engine(force=False)
    assert len(writes) == 1

    # Significant outdoor-temp drop (>= 0.05 COP delta), same gen -> writes now
    mono_now = 1600.0
    coord.last_raw_row = {**coord.last_raw_row, "t_out_dak_c": 4.0}
    expected_drop_cop = round(
        cop_model.predict_cop_cv(eng.cop_params, 4.0, 29.0, 80.0), 2
    )
    assert abs(expected_drop_cop - initial_cop) >= 0.05
    cop_ent._refresh_from_engine(force=False)
    assert len(writes) == 2
    assert cop_ent.native_value == expected_drop_cop
    assert (
        cop_ent._attr_extra_state_attributes["live_expected_cop"] == expected_drop_cop
    )

    # Unchanged COP before 3600 s -> suppressed; at >= 3600 s -> heartbeat
    mono_now = 5199.0
    cop_ent._refresh_from_engine(force=False)
    assert len(writes) == 2

    mono_now = 5200.0
    cop_ent._refresh_from_engine(force=False)
    assert len(writes) == 3

    # Diagnostics mutated without generation increment stay cached until gen++
    eng.cop_diagnostics = {"n_cv_samples": 48, "cop_cv_7c_27c": 3.82}
    mono_now = 5500.0
    cop_ent._refresh_from_engine(force=False)
    assert len(writes) == 3
    assert cop_ent._attr_extra_state_attributes["cop_diagnostics"] == {
        "n_cv_samples": 12
    }

    coord.fit_sensor_generation = 2
    cop_ent._refresh_from_engine(force=False)
    assert len(writes) == 4
    assert cop_ent._attr_extra_state_attributes["cop_diagnostics"] == {
        "n_cv_samples": 48,
        "cop_cv_7c_27c": 3.82,
    }


def test_zone_fit_sensor_exposes_diagnostics_and_bound_warnings() -> None:
    """Verify `BetonBatterijZoneFitSensor` forwards diagnostics & `bound_warnings`."""
    eng = DigitalTwinEngine()
    eng.zone_runtime("wk").posterior_std = {"h_loss_w_k": 3.25}
    eng.zone_runtime("wk").corr = {"h_loss_w_k": {"h_loss_w_k": 1.0}}
    eng.zone_runtime("kantoor").bound_warnings = [
        "h_loss_w_k at lower bound (25.0 W/K)"
    ]
    eng.calibration_history.append(
        {
            "ts_utc": 1_763_670_300,
            "event": "calibration_manual",
            "mode": "manual",
            "accepted_wk": True,
            "reason_wk": "Accepted (manual)",
            "holdout_j_wk_before": 0.22,
            "holdout_j_wk_after": 0.14,
            "accepted_kantoor": False,
            "reason_kantoor": "Skipped",
        }
    )

    stub_coord = SimpleNamespace(
        fit_sensor_generation=1,
        engine=eng,
        telemetry_store=SimpleNamespace(row_count=0),
        hub_device_id=None,
        hass=None,
        data=None,
    )

    wk_fit = sensor.BetonBatterijZoneFitSensor(
        coordinator=stub_coord,  # type: ignore[arg-type]
        entry_id="test_entry",
        zone="wk",
        object_id="betonbatterij_fit_woonkamer",
        translation_key="fit_woonkamer",
    )
    wk_fit._refresh_from_engine(force=True)
    wk_attrs = wk_fit._attr_extra_state_attributes
    assert wk_attrs is not None
    json.dumps(wk_attrs, allow_nan=False)
    assert wk_attrs["fisher_1sigma_std"] == {"h_loss_w_k": 3.25}
    assert wk_attrs["last_calibration"]["accepted"] is True
    assert wk_attrs["last_calibration"]["mode"] == "manual"

    kt_fit = sensor.BetonBatterijZoneFitSensor(
        coordinator=stub_coord,  # type: ignore[arg-type]
        entry_id="test_entry",
        zone="kantoor",
        object_id="betonbatterij_fit_kantoor",
        translation_key="fit_kantoor",
    )
    kt_fit._refresh_from_engine(force=True)
    kt_attrs = kt_fit._attr_extra_state_attributes
    assert kt_attrs is not None
    assert "bound_warnings" in sensor.BetonBatterijZoneFitSensor._unrecorded_attributes
    assert kt_attrs["bound_warnings"] == ["h_loss_w_k at lower bound (25.0 W/K)"]
    json.dumps(kt_attrs, allow_nan=False)


def test_fit_sensors_sanitize_nan_and_inf_attributes_for_strict_json() -> None:
    """ZoneFitSensor & CopFitSensor sanitize NaN/Inf via to_jsonable."""
    base_eng = DigitalTwinEngine()

    class _NanFitEngine:
        def __init__(self) -> None:
            self.cop_params: contracts.CopParameters = contracts.CopParameters(
                eta_carnot_cv=float("nan"),
                beta_defrost=0.08,
                eta_carnot_dhw=float("inf"),
                delta_p_wp_bias_w=50.0,
            )
            self.cop_diagnostics: dict[str, Any] = {
                "rmse_cop_14d": float("nan"),
                "nested": [1.0, float("-inf")],
            }
            self.buffer_offsets: dict[str, Any] = {
                "buf_top_offset_c": float("nan"),
                "buf_bot_offset_c": 0.1,
            }

        def get_zone_fit_summary(self, zone: contracts.ZoneId) -> dict[str, Any]:
            summary = base_eng.get_zone_fit_summary(zone)
            summary["fisher_1sigma_std"] = {"h_loss_w_k": float("nan")}
            summary["correlation_matrix"] = {"h_loss_w_k": {"c_air_j_k": float("inf")}}
            summary["overall_6h"] = {"rmse_end_c": float("nan")}
            return summary

        def predict_live_expected_cop(self, _raw_row: Any) -> float:
            return 4.2

    stub_coord = SimpleNamespace(
        fit_sensor_generation=1,
        engine=_NanFitEngine(),
        telemetry_store=SimpleNamespace(row_count=0),
        last_raw_row={},
        hub_device_id=None,
        hass=None,
        data=None,
    )
    zone_fit = sensor.BetonBatterijZoneFitSensor(
        coordinator=stub_coord,  # type: ignore[arg-type]
        entry_id="nan_entry",
        zone="wk",
        object_id="betonbatterij_fit_woonkamer",
        translation_key="fit_woonkamer",
    )
    zone_fit._refresh_from_engine(force=True)
    assert zone_fit._attr_extra_state_attributes is not None
    json.dumps(zone_fit._attr_extra_state_attributes, allow_nan=False)
    assert zone_fit._attr_extra_state_attributes["fisher_1sigma_std"] == {
        "h_loss_w_k": None
    }
    assert zone_fit._attr_extra_state_attributes["correlation_matrix"] == {
        "h_loss_w_k": {"c_air_j_k": None}
    }

    cop_fit = sensor.BetonBatterijCopFitSensor(
        coordinator=stub_coord,  # type: ignore[arg-type]
        entry_id="nan_entry",
    )
    cop_fit._refresh_from_engine(force=True)
    assert cop_fit._attr_extra_state_attributes is not None
    json.dumps(cop_fit._attr_extra_state_attributes, allow_nan=False)
    assert cop_fit._attr_extra_state_attributes["eta_carnot_cv"] is None
    assert cop_fit._attr_extra_state_attributes["eta_carnot_dhw"] is None
    assert cop_fit._attr_extra_state_attributes["cop_diagnostics"] == {
        "rmse_cop_14d": None,
        "nested": [1.0, None],
    }
    assert (
        cop_fit._attr_extra_state_attributes["buffer_offsets"]["buf_top_offset_c"]
        is None
    )


def test_format_hub_status_nl_uses_control_intent_in_shadow_mode() -> None:
    """In shadow mode (`step_plan=None`), hub status reflects `ControlIntent`."""
    now_utc = 1_770_026_400
    _hass, _entry, coord = make_coordinator(entry_id="fmt_shadow_entry")
    pop = make_populated_snapshot(coord, now_utc)
    assert pop.day_plan is not None
    assert pop.step_plan is not None
    assert pop.control_intent is not None

    epex_plan = pop.day_plan
    flat_plan = replace(pop.day_plan, has_live_epex_prices=False)
    idle_intent = replace(
        pop.control_intent,
        cv_run_requested=False,
        t_sup_target_c=None,
        dhw_run_requested=False,
        legionella_heater_requested=False,
        summer_exercise_requested=False,
    )

    assert (
        status_formatting.format_hub_status_nl(
            pop.mode,
            epex_plan,
            None,
            None,
            None,
            active_control=False,
            control_intent=replace(
                idle_intent, cv_run_requested=True, t_sup_target_c=30
            ),
        )
        == "[Sturing uit] Voorverwarmen op goedkope stroom (30 °C)"
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode,
            flat_plan,
            None,
            None,
            None,
            active_control=False,
            control_intent=replace(
                idle_intent, cv_run_requested=True, t_sup_target_c=28
            ),
        )
        == "[Sturing uit] Verwarmt vloer op 28 °C"
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode,
            epex_plan,
            None,
            None,
            None,
            active_control=False,
            control_intent=replace(idle_intent, dhw_run_requested=True),
        )
        == "[Sturing uit] Warmtapwater wordt opgewarmd"
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode,
            epex_plan,
            None,
            None,
            None,
            active_control=False,
            control_intent=replace(idle_intent, legionella_heater_requested=True),
        )
        == "[Sturing uit] Legionellacyclus actief (element)"
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode,
            epex_plan,
            None,
            None,
            None,
            active_control=False,
            control_intent=replace(idle_intent, summer_exercise_requested=True),
        )
        == "[Sturing uit] Zomerstand — klepgymnastiek actief"
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode,
            epex_plan,
            None,
            None,
            None,
            active_control=False,
            control_intent=idle_intent,
        )
        == "[Sturing uit] Op temperatuur — gepland dalblok om 11:00"
    )
    # Active `step_plan` remains authoritative over `control_intent`.
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode,
            epex_plan,
            None,
            None,
            pop.step_plan,
            active_control=True,
            control_intent=idle_intent,
        )
        == "Voorverwarmen op goedkope stroom (29 °C)"
    )


def test_status_sensor_and_hub_formatting_for_decoupled_harvest_and_cooldown() -> None:
    """Verify decoupled primary/secondary activities, harvest attrs, and NL status."""
    now_utc = 1_770_026_400
    _hass, _entry, coord = make_coordinator(entry_id="harvest_status_entry")
    pop = make_populated_snapshot(coord, now_utc)
    idle_intent = make_control_intent(now_utc)
    idle_live = {
        zk: cc.ZoneLiveState(
            zone_key=zk,
            t_air_c=20.0,
            sensor_stale=False,
            manifold_offline=False,
            valve_open=False,
        )
        for zk in cc.CANONICAL_ZONE_KEYS
    }

    dhw_harvest_plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.DHW,
        secondary_activity=cc.SecondaryActivity.BUFFER_HARVEST,
        desired=make_desired(ec_pump_on=True),
        harvest_zones=(cc.ZoneKey.WK, cc.ZoneKey.BADKAMER),
        reasons=(cc.ReasonCode.DHW_ACTIVE, cc.ReasonCode.BUFFER_HARVEST),
    )
    snap_dhw_harvest = replace(
        pop,
        active_control=True,
        control_intent=idle_intent,
        step_plan=dhw_harvest_plan,
        zone_live_states=MappingProxyType(idle_live),
    )
    status_desc = next(d for d in sensor.L2_SENSOR_DESCRIPTIONS if d.key == "status")
    coord.async_set_updated_data(snap_dhw_harvest)
    status_ent = sensor.BetonBatterijL2Sensor(
        coord, "harvest_status_entry", status_desc
    )
    status_ent._handle_coordinator_update()

    assert {
        "execution_details",
        "primary_activity",
        "secondary_activity",
    } <= sensor.BetonBatterijL2Sensor._unrecorded_attributes
    assert not any(
        "fsm" in attr for attr in sensor.BetonBatterijL2Sensor._unrecorded_attributes
    )

    attrs = status_ent.extra_state_attributes
    assert attrs is not None
    assert attrs["primary_activity"] == "dhw"
    assert attrs["secondary_activity"] == "buffer_harvest"
    assert attrs["execution_details"]["primary_activity"] == "dhw"
    assert attrs["execution_details"]["secondary_activity"] == "buffer_harvest"
    assert attrs["execution_details"]["harvest_zones"] == ["wk", "badkamer"]
    for z_name in ("wk", "badkamer"):
        assert attrs["zone_summary"][z_name]["valve_open"] is True
        assert attrs["zone_summary"][z_name]["hvac_action"] == "heating"
        assert attrs["zone_summary"][z_name]["reason_code"] == "buffer_harvest"
    assert attrs["zone_summary"]["slaapkamer"]["valve_open"] is False
    assert attrs["zone_summary"]["slaapkamer"]["hvac_action"] == "idle"
    assert attrs["zone_summary"]["slaapkamer"]["reason_code"] == "on_target"

    # Concurrent DHW + buffer harvest (active or preopening harvest).
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode, pop.day_plan, None, None, dhw_harvest_plan, active_control=True
        )
        == "Warmtapwater wordt opgewarmd · restwarmte naar vloer"
    )
    dhw_preopen_harvest = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.DHW,
        secondary_activity=cc.SecondaryActivity.PREOPENING,
        desired=make_desired(ec_pump_on=False),
        harvest_zones=(cc.ZoneKey.WK,),
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode,
            pop.day_plan,
            None,
            None,
            dhw_preopen_harvest,
            active_control=True,
        )
        == "Warmtapwater wordt opgewarmd · restwarmte naar vloer"
    )

    # Standalone buffer harvest (active and preopening).
    for standalone_plan in (
        cc.ActuatorStepPlan(
            primary_activity=cc.PrimaryActivity.IDLE,
            secondary_activity=cc.SecondaryActivity.BUFFER_HARVEST,
            desired=make_desired(ec_pump_on=True),
            harvest_zones=(cc.ZoneKey.WK,),
        ),
        cc.ActuatorStepPlan(
            primary_activity=cc.PrimaryActivity.IDLE,
            secondary_activity=cc.SecondaryActivity.PREOPENING,
            desired=make_desired(ec_pump_on=False),
            harvest_zones=(cc.ZoneKey.WK,),
        ),
        cc.ActuatorStepPlan(
            primary_activity=cc.PrimaryActivity.COOLDOWN,
            secondary_activity=cc.SecondaryActivity.BUFFER_HARVEST,
            desired=make_desired(ec_pump_on=True),
            harvest_zones=(cc.ZoneKey.WK,),
        ),
    ):
        assert (
            status_formatting.format_hub_status_nl(
                pop.mode,
                pop.day_plan,
                None,
                None,
                standalone_plan,
                active_control=True,
            )
            == "Benut restwarmte uit het buffervat"
        )

    # Cooldown without harvest.
    cooldown_plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.COOLDOWN,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(ec_pump_on=False),
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode, pop.day_plan, None, None, cooldown_plan, active_control=True
        )
        == "Minimale rusttijd warmtepomp actief"
    )


def test_format_hub_status_nl_safety_veto_and_summer_dhw_branches() -> None:
    """Verify safe-hold, cooling passthrough, defrost, and summer DHW status text."""
    now_utc = 1_770_026_400
    _hass, _entry, coord = make_coordinator(entry_id="fmt_branches_entry")
    pop = make_populated_snapshot(coord, now_utc)
    base_desired = make_desired(ec_pump_on=False)

    safe_mismatch = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.SAFE_HOLD,
        secondary_activity=cc.SecondaryActivity.HOLD,
        desired=base_desired,
        heating_mode_mismatch=True,
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode, pop.day_plan, None, None, safe_mismatch, active_control=True
        )
        == "Veilige pauze: warmtepomp niet in directe modus"
    )

    safe_offline = replace(safe_mismatch, heating_mode_mismatch=False)
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode, pop.day_plan, None, None, safe_offline, active_control=True
        )
        == "Veilige pauze: warmtepomp-uitlezing onderbroken"
    )

    cooling_plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.COOLING_PASSTHROUGH,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=base_desired,
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode, pop.day_plan, None, None, cooling_plan, active_control=True
        )
        == "Koelstand actief — verwarming gepauzeerd"
    )

    defrost_plan = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.DEFROST_HOLD,
        secondary_activity=cc.SecondaryActivity.HOLD,
        desired=base_desired,
    )
    assert (
        status_formatting.format_hub_status_nl(
            pop.mode, pop.day_plan, None, None, defrost_plan, active_control=True
        )
        == status_formatting.REASON_CODE_NL[cc.ReasonCode.DEFROST_ACTIVE]
    )

    summer_mode = cc.EffectiveModeSnapshot(
        configured_mode=cc.SystemMode.ZOMER,
        effective_mode=cc.SystemMode.ZOMER,
        cooling_active=False,
        manual_summer_lock=True,
        reason=cc.ReasonCode.SUMMER,
    )
    summer_dhw_harvest = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.DHW,
        secondary_activity=cc.SecondaryActivity.BUFFER_HARVEST,
        desired=make_desired(ec_pump_on=True),
        harvest_zones=(cc.ZoneKey.WK,),
    )
    summer_dhw_text = status_formatting.format_hub_status_nl(
        summer_mode, pop.day_plan, None, None, summer_dhw_harvest, active_control=True
    )
    assert summer_dhw_text == "Zomerstand — warmtapwater wordt opgewarmd"
    assert "restwarmte naar vloer" not in summer_dhw_text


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


def test_buffer_harvest_ui_display_and_manual_off_precedence() -> None:
    """Climate & status summary show BUFFER_HARVEST unless ZOMER/cooling/ManualOff."""
    now_utc = 1_770_026_400
    _hass, _entry, coord = make_coordinator(entry_id="clim_harvest_entry")
    pop = make_populated_snapshot(coord, now_utc)
    idle_intent = make_control_intent(now_utc)
    harvest_step = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.IDLE,
        secondary_activity=cc.SecondaryActivity.BUFFER_HARVEST,
        desired=make_desired(ec_pump_on=True),
        harvest_zones=(cc.ZoneKey.SLAAPKAMER,),
    )
    base_snap = replace(
        pop,
        active_control=True,
        control_intent=idle_intent,
        step_plan=harvest_step,
        zone_overrides=MappingProxyType({}),
    )
    coord.async_set_updated_data(base_snap)

    sl_ent = climate.BetonBatterijClimateEntity(
        coord, "clim_harvest_entry", cc.ZoneKey.SLAAPKAMER
    )
    wk_ent = climate.BetonBatterijClimateEntity(
        coord, "clim_harvest_entry", cc.ZoneKey.WK
    )

    # Harvesting zone shows HEATING + BUFFER_HARVEST; non-harvesting stays IDLE.
    assert sl_ent.hvac_action == HVACAction.HEATING
    assert sl_ent.extra_state_attributes["reason_code"] == (
        cc.ReasonCode.BUFFER_HARVEST.value
    )
    assert wk_ent.hvac_action == HVACAction.IDLE
    attrs = status_formatting.build_status_attrs(base_snap)
    assert attrs["zone_summary"]["slaapkamer"]["valve_open"] is True
    assert attrs["zone_summary"]["slaapkamer"]["hvac_action"] == "heating"
    assert (
        attrs["zone_summary"]["slaapkamer"]["reason_code"]
        == cc.ReasonCode.BUFFER_HARVEST.value
    )

    # ManualOffOverride and ZOMER/cooling suppress harvest display immediately.
    manual_off = cc.ManualOffOverride(cc.ZoneKey.SLAAPKAMER, now_utc, now_utc + 3600)
    manual_snap = replace(
        base_snap,
        zone_overrides=MappingProxyType({cc.ZoneKey.SLAAPKAMER: manual_off}),
    )
    coord.async_set_updated_data(manual_snap)
    assert sl_ent.hvac_action == HVACAction.OFF
    manual_sl_summary = status_formatting.build_status_attrs(manual_snap)[
        "zone_summary"
    ]["slaapkamer"]
    assert manual_sl_summary["hvac_action"] == "off"
    assert manual_sl_summary["reason_code"] == cc.ReasonCode.MANUAL_OFF.value

    summer_snap = replace(
        base_snap,
        mode=replace(base_snap.mode, effective_mode=cc.SystemMode.ZOMER),
    )
    coord.async_set_updated_data(summer_snap)
    assert sl_ent.hvac_action == HVACAction.OFF
    summer_sl_summary = status_formatting.build_status_attrs(summer_snap)[
        "zone_summary"
    ]["slaapkamer"]
    assert summer_sl_summary["hvac_action"] == "off"
    assert summer_sl_summary["valve_open"] is False


def test_honest_ui_status_when_cv_is_blocked_and_shadow_mode_preserved() -> None:
    """Blocked CV reports `IDLE` for water zones while keeping harvest, AC & shadow."""
    entry_id = "honest_cv_blocked_entry"
    _hass, _entry, coord = make_coordinator(entry_id=entry_id)
    base_snapshot = make_populated_snapshot(coord, 1_770_026_400)
    assert base_snapshot.control_intent is not None

    open_intents = {
        **base_snapshot.control_intent.zone_intents,
        cc.ZoneKey.WK: cc.ZoneIntent(
            zone_key=cc.ZoneKey.WK,
            kind=cc.ValveIntentKind.PREHEAT_EPEX,
            valve_open=True,
            t_set_display_c=19.5,
            t_set_internal_c=19.5,
            reason=cc.ReasonCode.EPEX_CHARGING,
        ),
        cc.ZoneKey.SLAAPKAMER: cc.ZoneIntent(
            zone_key=cc.ZoneKey.SLAAPKAMER,
            kind=cc.ValveIntentKind.PIGGYBACK,
            valve_open=True,
            t_set_display_c=19.5,
            t_set_internal_c=19.5,
            reason=cc.ReasonCode.UPPER_PIGGYBACK,
        ),
        cc.ZoneKey.KANTOOR: cc.ZoneIntent(
            zone_key=cc.ZoneKey.KANTOOR,
            kind=cc.ValveIntentKind.FLOOR_PIGGYBACK,
            valve_open=True,
            t_set_display_c=19.5,
            t_set_internal_c=19.5,
            reason=cc.ReasonCode.OFFICE_FLOOR_PIGGYBACK,
        ),
    }
    cv_intent = replace(
        base_snapshot.control_intent,
        cv_run_requested=True,
        dhw_run_requested=False,
        t_sup_target_c=29,
        zone_intents=open_intents,
        office_ac_intent=cc.OfficeAcIntent(
            mode=cc.OfficeMode.AC_PREHEAT,
            hvac_mode="heat",
            target_temp_c=20.0,
            fan_mode="medium",
            reason=cc.ReasonCode.OFFICE_AC_PREHEAT,
        ),
    )
    live_zones = MappingProxyType(
        {
            zone: replace(state, valve_open=(zone is cc.ZoneKey.WK))
            for zone, state in base_snapshot.zone_live_states.items()
        }
    )

    def _make_snapshot(
        primary: cc.PrimaryActivity,
        secondary: cc.SecondaryActivity = cc.SecondaryActivity.IDLE,
        *,
        active_control: bool = True,
        harvest_zones: tuple[cc.ZoneKey, ...] = (),
    ) -> Any:
        step = cc.ActuatorStepPlan(
            primary_activity=primary,
            secondary_activity=secondary,
            desired=make_desired(
                ec_pump_on=primary is cc.PrimaryActivity.CV_HEATING
                or bool(harvest_zones)
            ),
            harvest_zones=harvest_zones,
            eeprom_cap_hit=primary is cc.PrimaryActivity.IDLE,
        )
        return replace(
            base_snapshot,
            active_control=active_control,
            control_intent=cv_intent,
            step_plan=step,
            zone_live_states=live_zones,
            zone_overrides=MappingProxyType({}),
        )

    wk_climate = climate.BetonBatterijClimateEntity(coord, entry_id, cc.ZoneKey.WK)
    sl_climate = climate.BetonBatterijClimateEntity(
        coord, entry_id, cc.ZoneKey.SLAAPKAMER
    )
    kt_climate = climate.BetonBatterijClimateEntity(coord, entry_id, cc.ZoneKey.KANTOOR)

    # Blocked CV (active control on): water zones report IDLE, office keeps AC action.
    blocked_snapshot = _make_snapshot(cc.PrimaryActivity.IDLE)
    coord.async_set_updated_data(blocked_snapshot)
    summary = status_formatting.build_status_attrs(blocked_snapshot)["zone_summary"]
    assert wk_climate.hvac_action == HVACAction.IDLE
    assert summary["wk"]["hvac_action"] == "idle"
    assert summary["wk"]["valve_open"] is True
    assert kt_climate.hvac_action == HVACAction.PREHEATING
    assert summary["kantoor"]["reason_code"] == cc.ReasonCode.OFFICE_AC_PREHEAT.value

    # Buffer harvest during DHW shows HEATING only for harvesting zone.
    harvest_snapshot = _make_snapshot(
        cc.PrimaryActivity.DHW,
        cc.SecondaryActivity.BUFFER_HARVEST,
        harvest_zones=(cc.ZoneKey.SLAAPKAMER,),
    )
    coord.async_set_updated_data(harvest_snapshot)
    assert wk_climate.hvac_action == HVACAction.IDLE
    assert sl_climate.hvac_action == HVACAction.HEATING
    assert (
        sl_climate.extra_state_attributes["reason_code"]
        == cc.ReasonCode.BUFFER_HARVEST.value
    )

    # Shadow mode (active_control=False) still displays planned preheating/heating.
    shadow_snapshot = _make_snapshot(cc.PrimaryActivity.IDLE, active_control=False)
    coord.async_set_updated_data(shadow_snapshot)
    assert wk_climate.hvac_action == HVACAction.PREHEATING
    assert kt_climate.hvac_action == HVACAction.HEATING


def test_format_hub_status_nl_eeprom_cap_paused() -> None:
    """Hub status reports EEPROM pause only when `eeprom_blocked_demand` is set."""
    _hass, _entry, coord = make_coordinator(entry_id="eeprom_cap_fmt_entry")
    snapshot = make_populated_snapshot(coord, 1_770_026_400)
    assert snapshot.day_plan is not None

    cap_blocked = cc.ActuatorStepPlan(
        primary_activity=cc.PrimaryActivity.IDLE,
        secondary_activity=cc.SecondaryActivity.IDLE,
        desired=make_desired(ec_pump_on=False),
        eeprom_cap_hit=True,
        eeprom_blocked_demand=True,
    )
    assert (
        status_formatting.format_hub_status_nl(
            snapshot.mode,
            snapshot.day_plan,
            None,
            None,
            cap_blocked,
            active_control=True,
        )
        == "Gepauzeerd — EEPROM-daglimiet bereikt"
    )
    cap_unblocked = replace(cap_blocked, eeprom_blocked_demand=False)
    assert (
        status_formatting.format_hub_status_nl(
            snapshot.mode,
            snapshot.day_plan,
            None,
            None,
            cap_unblocked,
            active_control=True,
        )
        == "Op temperatuur — gepland dalblok om 11:00"
    )
    cap_during_dhw = replace(cap_blocked, primary_activity=cc.PrimaryActivity.DHW)
    assert status_formatting.format_hub_status_nl(
        snapshot.mode,
        snapshot.day_plan,
        None,
        None,
        cap_during_dhw,
        active_control=True,
    ) == status_formatting.reason_to_nl(cc.ReasonCode.DHW_ACTIVE)
