"""Unit tests for ConfigFlow, 4-menu OptionsFlow, and `house_config` loading."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
import voluptuous as vol
from homeassistant.helpers import selector

from custom_components.betonbatterij import config_flow, const, house_config
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.physics.building import (
    LATITUDE_DEG,
    LONGITUDE_DEG,
)
from custom_components.betonbatterij.domain.twin.engine import DigitalTwinEngine
from custom_components.betonbatterij.telemetry.accumulator_core import (
    WindowAccumulatorCore,
)
from tests.conftest import FakeHass, make_coordinator, make_entry


def _schema_keys(schema: Any) -> set[str]:
    """Return all top-level key names from a Voluptuous schema."""
    return {(k.schema if hasattr(k, "schema") else str(k)) for k in schema.schema}


@pytest.mark.anyio
async def test_config_flow_and_options_flow_archetypes_and_validation() -> None:
    """Verify 1-click ConfigFlow, 4-menu OptionsFlow, archetypes, and bounds checks."""
    cflow = config_flow.BetonBatterijConfigFlow()
    res_form = await cflow.async_step_user(None)
    assert res_form["type"] == "form"
    assert res_form["step_id"] == "user"
    res_created = await cflow.async_step_user({})
    assert res_created["type"] == "create_entry"
    for g in const.ALL_HYDRAULIC_GROUPS:
        assert const.FLOW_OPTION_KEYS[g] in res_created["options"]

    entry = make_entry("opt_entry", options=res_created["options"])
    oflow = config_flow.BetonBatterijOptionsFlow()
    oflow.config_entry = entry
    menu = await oflow.async_step_init()
    assert menu["type"] == "menu"
    assert menu["menu_options"] == [
        "zones",
        "hydraulics",
        "comfort_and_seasons",
        "hardware_limits",
    ]

    # Archetype field visibility & flex_margin_c (0.0..2.5) across all 9 zone schemas
    all_zone_keys: set[str] = set()
    for zk in const.CANONICAL_ZONE_KEYS:
        z_schema = config_flow.build_zone_edit_schema(zk)
        z_keys = _schema_keys(z_schema)
        all_zone_keys |= z_keys
        assert "flex_margin_c" in z_keys
        assert "bathroom_bonus_enabled" not in z_keys
        assert "bathroom_bonus_delta_c" not in z_keys
        flex_validator = next(
            validator
            for k, validator in z_schema.schema.items()
            if getattr(k, "schema", k) == "flex_margin_c"
        )
        assert flex_validator(0.0) == pytest.approx(0.0)
        assert flex_validator(2.5) == pytest.approx(2.5)
        for bad_flex in (-0.1, 2.6):
            with pytest.raises(vol.Invalid):
                flex_validator(bad_flex)

    wk_schema = config_flow.build_zone_edit_schema("wk")
    wk_keys = _schema_keys(wk_schema)
    bad_keys = _schema_keys(config_flow.build_zone_edit_schema("badkamer"))
    kt_keys = _schema_keys(config_flow.build_zone_edit_schema("kantoor"))
    w1_keys = _schema_keys(config_flow.build_zone_edit_schema("werkkamer_1e"))
    log_keys = _schema_keys(config_flow.build_zone_edit_schema("logeerkamer"))
    assert "use_workday" not in wk_keys
    assert "preheat_rate_c_per_h" not in wk_keys
    assert "unmodeled_heat_rate_c_per_h" not in wk_keys
    assert "preheat_rate_c_per_h" in bad_keys
    assert "use_workday" not in bad_keys
    assert "use_workday" in kt_keys
    assert "preheat_rate_c_per_h" not in kt_keys
    assert {"use_workday", "preheat_rate_c_per_h"}.issubset(w1_keys)
    assert "preheat_rate_c_per_h" in log_keys
    assert "use_workday" not in log_keys

    # 15.0 °C lower bound enforced on comfort/inactive/away & 0.0..2.5 on flex_margin_c
    valid_min = wk_schema(
        {
            "comfort_temp_c": 15.0,
            "inactive_temp_c": 15.0,
            "away_temp_c": 15.0,
            "flex_margin_c": 0.0,
        }
    )
    assert valid_min["away_temp_c"] == pytest.approx(15.0)
    assert valid_min["flex_margin_c"] == pytest.approx(0.0)
    valid_max_flex = wk_schema(
        {
            "comfort_temp_c": 19.5,
            "inactive_temp_c": 17.5,
            "away_temp_c": 15.5,
            "flex_margin_c": 2.5,
        }
    )
    assert valid_max_flex["flex_margin_c"] == pytest.approx(2.5)
    for bad_flex in (-0.1, 2.6):
        with pytest.raises(vol.Invalid):
            wk_schema(
                {
                    "comfort_temp_c": 19.5,
                    "inactive_temp_c": 17.5,
                    "away_temp_c": 15.5,
                    "flex_margin_c": bad_flex,
                }
            )
    for field_name in ("comfort_temp_c", "inactive_temp_c", "away_temp_c"):
        below_min = {
            "comfort_temp_c": 18.0,
            "inactive_temp_c": 17.0,
            "away_temp_c": 15.5,
            "flex_margin_c": 1.0,
            field_name: 14.9,
        }
        with pytest.raises(vol.Invalid):
            wk_schema(below_min)

    # Single source of truth: 6-field comfort_and_seasons & no obsolete options
    comfort_schema = config_flow.build_comfort_and_seasons_schema()
    comfort_keys = _schema_keys(comfort_schema)
    assert comfort_keys == {
        const.CONF_OPTIMIZATION_GOAL,
        const.CONF_JEROEN_API_KEY,
        const.CONF_SOLO_UPPER_DEFICIT_C,
        const.CONF_SUMMER_ENTER_C,
        const.CONF_SUMMER_EXIT_C,
        const.CONF_SUMMER_EXIT_WK_DEFICIT_C,
    }
    jeroen_validator = next(
        validator
        for k, validator in comfort_schema.schema.items()
        if getattr(k, "schema", k) == const.CONF_JEROEN_API_KEY
    )
    assert isinstance(jeroen_validator, selector.TextSelector)
    assert jeroen_validator.config["type"] == selector.TextSelectorType.PASSWORD
    assert not hasattr(const, "CONF_BATHROOM_BONUS_DELTA_C")
    all_opt_keys = (
        _schema_keys(config_flow.build_hydraulics_options_schema())
        | comfort_keys
        | _schema_keys(config_flow.build_hardware_limits_schema())
        | all_zone_keys
    )
    for forbidden in (
        "comfort_value_ct_per_c2h",
        "comfort_waarde",
        "auto_calibrate",
        "auto_calibrate_enabled",
        "fixed_supply_temp_c",
        "bathroom_bonus_delta_c",
        "bathroom_bonus_enabled",
    ):
        assert forbidden not in all_opt_keys
    assert not any(k.startswith("flow_cap_") for k in all_opt_keys)

    # Cross-field validation rejections
    await oflow.async_step_zones({"zone_key": "wk"})
    bad_temp = await oflow.async_step_zone_edit(
        {"comfort_temp_c": 19.0, "inactive_temp_c": 20.5, "away_temp_c": 16.0}
    )
    assert bad_temp["type"] == "form"
    assert bad_temp["errors"]["base"] == "invalid_zone_temperatures"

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
    assert bad_hw["errors"][const.CONF_DHW_GUEST_TARGET_C] == "invalid_dhw_targets"

    bad_sum = await oflow.async_step_comfort_and_seasons(
        {
            const.CONF_OPTIMIZATION_GOAL: "epex",
            const.CONF_SOLO_UPPER_DEFICIT_C: 0.6,
            const.CONF_SUMMER_ENTER_C: 15.0,
            const.CONF_SUMMER_EXIT_C: 15.0,
            const.CONF_SUMMER_EXIT_WK_DEFICIT_C: 0.8,
        }
    )
    assert bad_sum["errors"][const.CONF_SUMMER_EXIT_C] == (
        "summer_exit_must_be_below_enter"
    )


@pytest.mark.anyio
async def test_options_flow_partial_merge_and_reload_preserves_ui() -> None:
    """Verify partial menu merges, `zone_settings`->`zone_profiles`, & UI reload."""
    initial_opts: dict[str, Any] = {
        **{
            const.FLOW_OPTION_KEYS[g]: const.DEFAULT_FLOW_RATES_L_MIN[g]
            for g in const.ALL_HYDRAULIC_GROUPS
        },
        "zone_settings": {"slaapkamer": {"comfort_temp_c": 18.5}},
    }
    entry = make_entry("merge_entry", options=initial_opts)
    oflow = config_flow.BetonBatterijOptionsFlow()
    oflow.config_entry = entry

    await oflow.async_step_zones({"zone_key": "wk"})
    ok_zone = await oflow.async_step_zone_edit(
        {
            "comfort_temp_c": 21.0,
            "inactive_temp_c": 18.0,
            "away_temp_c": 15.5,
            "flex_margin_c": 2.0,
            "schedule_entity_id": "schedule.woonkamer",
        }
    )
    assert ok_zone["type"] == "create_entry"
    assert "zone_settings" not in ok_zone["data"]
    assert ok_zone["data"][const.CONF_ZONE_PROFILES]["wk"][
        "flex_margin_c"
    ] == pytest.approx(2.0)
    assert ok_zone["data"][const.CONF_ZONE_PROFILES]["slaapkamer"][
        "comfort_temp_c"
    ] == pytest.approx(18.5)
    entry.options = dict(ok_zone["data"])

    ok_cs = await oflow.async_step_comfort_and_seasons(
        {
            const.CONF_OPTIMIZATION_GOAL: "kwh",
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
    assert merged[const.CONF_ZONE_PROFILES]["wk"]["comfort_temp_c"] == 21.0
    assert merged[const.CONF_ZONE_PROFILES]["wk"]["flex_margin_c"] == pytest.approx(2.0)
    assert "zone_settings" not in merged
    assert merged[const.FLOW_OPTION_KEYS["wk"]] == pytest.approx(5.0)
    assert merged[const.CONF_OPTIMIZATION_GOAL] == "kwh"
    assert merged[const.CONF_DHW_GUEST_TARGET_C] == pytest.approx(58.0)

    # Reloading options preserves UI-owned state (comfort, auto_cal, active_control)
    _hass, _ent, coord = make_coordinator(
        entry_id="reload_entry", options=entry.options
    )
    await coord.async_set_comfort_value(75.0)
    await coord.async_set_auto_calibrate(enabled=False, persist=False)
    await coord.async_set_active_control(enabled=True)
    await coord.async_reload_options(merged)
    assert coord.runtime_state.mode.comfort_value_ct_per_c2h == pytest.approx(75.0)
    assert coord.auto_calibrate_enabled is False
    assert coord.runtime_state.active_control is True
    assert coord.planner_options.optimization_goal is cc.OptimizationGoal.KWH
    assert coord.planner_options.dhw_guest_target_c == pytest.approx(58.0)
    assert coord.planner_options.zone_flex_margin_c(cc.ZoneKey.WK) == pytest.approx(2.0)
    await coord.async_shutdown()


@pytest.mark.anyio
async def test_options_flow_jeroen_api_key_save_preserve_and_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify trimmed save, suggested_values & submenu preservation, and clean clear."""
    entry = make_entry("jeroen_opt_entry", options={})
    oflow = config_flow.BetonBatterijOptionsFlow()
    oflow.config_entry = entry

    captured_suggested: list[dict[str, Any]] = []
    orig_add_suggested = oflow.add_suggested_values_to_schema

    def _spy_suggested(schema: Any, suggested: Any) -> Any:
        captured_suggested.append(dict(suggested or {}))
        return orig_add_suggested(schema, suggested)

    monkeypatch.setattr(oflow, "add_suggested_values_to_schema", _spy_suggested)

    base_cs_input: dict[str, Any] = {
        const.CONF_OPTIMIZATION_GOAL: "epex",
        const.CONF_SOLO_UPPER_DEFICIT_C: 0.6,
        const.CONF_SUMMER_ENTER_C: 16.0,
        const.CONF_SUMMER_EXIT_C: 14.0,
        const.CONF_SUMMER_EXIT_WK_DEFICIT_C: 0.8,
    }

    # Initial form without a configured key omits CONF_JEROEN_API_KEY from suggested.
    initial_form = await oflow.async_step_comfort_and_seasons()
    assert initial_form["type"] == "form"
    assert const.CONF_JEROEN_API_KEY not in captured_suggested[-1]

    # Saving trims leading/trailing whitespace on the optional API key.
    saved = await oflow.async_step_comfort_and_seasons(
        {
            **base_cs_input,
            const.CONF_JEROEN_API_KEY: "  dummy-jeroen-api-key  ",
        }
    )
    assert saved["type"] == "create_entry"
    assert saved["data"][const.CONF_JEROEN_API_KEY] == "dummy-jeroen-api-key"
    entry.options = dict(saved["data"])

    # Re-opening comfort_and_seasons populates suggested_values with the saved key.
    reopened = await oflow.async_step_comfort_and_seasons()
    assert reopened["type"] == "form"
    assert captured_suggested[-1][const.CONF_JEROEN_API_KEY] == "dummy-jeroen-api-key"

    # Saving another submenu (hardware_limits) preserves the stored API key.
    hw_saved = await oflow.async_step_hardware_limits(
        {
            const.CONF_EEPROM_MIN_INTERVAL_S: 900,
            const.CONF_EEPROM_DAILY_CAP: 40,
            const.CONF_DHW_BASE_TARGET_C: 52.0,
            const.CONF_DHW_GUEST_TARGET_C: 56.0,
            const.CONF_LEGIONELLA_CUTOFF_C: 62.0,
            const.CONF_WATCHDOG_FALLBACK_T_SUP_C: 27,
        }
    )
    assert hw_saved["type"] == "create_entry"
    assert hw_saved["data"][const.CONF_JEROEN_API_KEY] == "dummy-jeroen-api-key"
    entry.options = dict(hw_saved["data"])

    # Clearing via empty or whitespace-only string removes the key cleanly.
    for blank_val in ("", "   \t  "):
        entry.options = {
            **entry.options,
            const.CONF_JEROEN_API_KEY: "dummy-jeroen-api-key",
        }
        cleared = await oflow.async_step_comfort_and_seasons(
            {
                **base_cs_input,
                const.CONF_JEROEN_API_KEY: blank_val,
            }
        )
        assert cleared["type"] == "create_entry"
        assert const.CONF_JEROEN_API_KEY not in cleared["data"]
        entry.options = dict(cleared["data"])

    # Omitting the optional key (real HA frontend behavior when cleared)
    # validates cleanly against the schema and removes the saved API key.
    entry.options = {
        **entry.options,
        const.CONF_JEROEN_API_KEY: "dummy-jeroen-api-key",
    }
    comfort_schema = config_flow.build_comfort_and_seasons_schema(entry.options)
    omitted_validated = comfort_schema(dict(base_cs_input))
    assert const.CONF_JEROEN_API_KEY not in omitted_validated
    cleared_omitted = await oflow.async_step_comfort_and_seasons(omitted_validated)
    assert cleared_omitted["type"] == "create_entry"
    assert const.CONF_JEROEN_API_KEY not in cleared_omitted["data"]
    entry.options = dict(cleared_omitted["data"])

    # Explicitly passing None to the TextSelector schema raises vol.Invalid.
    with pytest.raises(vol.Invalid):
        config_flow.build_comfort_and_seasons_schema()(
            {**base_cs_input, const.CONF_JEROEN_API_KEY: None}
        )

    after_clear = await oflow.async_step_comfort_and_seasons()
    assert after_clear["type"] == "form"
    assert const.CONF_JEROEN_API_KEY not in captured_suggested[-1]


@pytest.mark.anyio
async def test_options_flow_zone_edit_placeholder_respects_hass_language() -> None:
    """Zone edit placeholder follows `hass.config.language` (`en` vs `nl`)."""
    hass = FakeHass(language="en")
    entry = make_entry("i18n_opt_entry")
    flow = config_flow.BetonBatterijOptionsFlow()
    flow.config_entry = entry
    flow.hass = hass
    flow._selected_zone = "wk"

    form_en = await flow.async_step_zone_edit()
    assert form_en["description_placeholders"]["zone_name"] == "Living room"

    hass.config.language = "nl"
    form_nl = await flow.async_step_zone_edit()
    assert form_nl["description_placeholders"]["zone_name"] == "Woonkamer"


def test_load_house_config_defaults_example_and_override(tmp_path: Path) -> None:
    """Verify `load_house_config()` on None, missing, example, & partial overrides."""
    repo_root = Path(__file__).resolve().parents[1]

    ent_none, rooms_none = house_config.load_house_config(None)
    assert ent_none == house_config.HOUSE_ENTITIES
    assert rooms_none == house_config.ROOM_SENSORS

    ent_missing, rooms_missing = house_config.load_house_config(
        tmp_path / "does_not_exist.json"
    )
    assert ent_missing == house_config.HOUSE_ENTITIES
    assert rooms_missing == house_config.ROOM_SENSORS

    example_path = repo_root / "betonbatterij_local.example.json"
    assert example_path.is_file()
    ent_ex, rooms_ex = house_config.load_house_config(example_path)
    assert ent_ex == house_config.HOUSE_ENTITIES
    assert rooms_ex == house_config.ROOM_SENSORS

    override_path = tmp_path / house_config.LOCAL_CONFIG_FILENAME
    override_payload = {
        "_comment": "Partial local override test",
        "entities": {
            "buf_top_temp": "sensor.custom_buffer_top",
            "valve_werkkamer_1e": "switch.custom_valve_werkkamer",
            "desk_kantoor_power_w": "sensor.custom_desk_power",
            "bg_manifold_return_offset_c": -0.15,
        },
        "room_sensors": {
            "werkkamer_1e": {
                "temp_entity_id": "sensor.custom_werkkamer_temp",
                "humidity_entity_id": None,
                "pre_swap_temp_entity_id": "sensor.old_werkkamer_temp",
                "swap_timestamp_utc": 1_760_000_000,
            },
            "kamer_1e_zuid": "sensor.shorthand_zuid_temp",
        },
    }
    override_path.write_text(json.dumps(override_payload), encoding="utf-8")

    ent_ov, rooms_ov = house_config.load_house_config(override_path)
    assert ent_ov.buf_top_temp == "sensor.custom_buffer_top"
    assert ent_ov.valve_werkkamer_1e == "switch.custom_valve_werkkamer"
    assert ent_ov.desk_kantoor_power_w == "sensor.custom_desk_power"
    assert math.isclose(ent_ov.bg_manifold_return_offset_c, -0.15, abs_tol=1e-9)
    assert ent_ov.wp_pump_flow == house_config.HOUSE_ENTITIES.wp_pump_flow

    assert rooms_ov["werkkamer_1e"] == house_config.RoomSensorConfig(
        temp_entity_id="sensor.custom_werkkamer_temp",
        humidity_entity_id=None,
        pre_swap_temp_entity_id="sensor.old_werkkamer_temp",
        swap_timestamp_utc=1_760_000_000,
    )
    assert rooms_ov["kamer_1e_zuid"].temp_entity_id == "sensor.shorthand_zuid_temp"
    assert (
        rooms_ov["kamer_1e_zuid"].humidity_entity_id
        == house_config.ROOM_SENSORS["kamer_1e_zuid"].humidity_entity_id
    )
    assert rooms_ov["wk"] == house_config.ROOM_SENSORS["wk"]

    core_ov = WindowAccumulatorCore(t_mono=0.0, entities=ent_ov, room_sensors=rooms_ov)
    watched_ov = core_ov.watched_entity_ids()
    assert "sensor.custom_buffer_top" in watched_ov
    assert "switch.custom_valve_werkkamer" in watched_ov
    assert "sensor.custom_desk_power" in watched_ov
    assert "sensor.custom_werkkamer_temp" in watched_ov
    assert "sensor.old_werkkamer_temp" in watched_ov

    eng_default = DigitalTwinEngine(latitude_deg=0.0, longitude_deg=0.0)
    assert eng_default.latitude_deg == LATITUDE_DEG
    assert eng_default.longitude_deg == LONGITUDE_DEG

    eng_custom = DigitalTwinEngine(latitude_deg=52.37, longitude_deg=4.89)
    assert math.isclose(eng_custom.latitude_deg, 52.37, abs_tol=1e-9)
    assert math.isclose(eng_custom.longitude_deg, 4.89, abs_tol=1e-9)


def test_house_config_optional_entity_field_validation_errors(tmp_path: Path) -> None:
    """Verifies optional entity field validation preserves exact error paths."""
    bad_ent = tmp_path / "bad_ent.json"
    bad_ent.write_text('{"entities": {"desk_kantoor_power_w": 123}}', encoding="utf-8")
    with pytest.raises(
        ValueError, match="Expected string or null for 'desk_kantoor_power_w'"
    ):
        house_config.load_house_config(bad_ent)

    bad_hum = tmp_path / "bad_hum.json"
    bad_hum.write_text(
        '{"room_sensors": {"wk": {"humidity_entity_id": 42}}}', encoding="utf-8"
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Expected string or null for room_sensors.wk.humidity_entity_id"
        ),
    ):
        house_config.load_house_config(bad_hum)

    bad_pre = tmp_path / "bad_pre.json"
    bad_pre.write_text(
        '{"room_sensors": {"wk": {"pre_swap_temp_entity_id": false}}}',
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Expected string or null for room_sensors.wk.pre_swap_temp_entity_id"
        ),
    ):
        house_config.load_house_config(bad_pre)
