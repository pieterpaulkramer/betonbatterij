"""End-to-end smoke & integration test suite against live Docker Home Assistant.

Exercises the official Docker Hassfest validator and the real Home Assistant
Core runtime (ConfigFlow, 4-menu OptionsFlow, all 49 registered entities across
8 platforms — 18 Layer 1 + 31 Layer 2a, Layer 2a Active Control, climate
overrides & UI controls, switch/button services, CSV/JSON export to `/share`,
redacted diagnostics, `get_telemetry_snapshot` action, multi-scenario event
ingestion, config-entry reload, `.storage` persistence, and HA log inspection
for errors or blocking calls).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import math
import pathlib
import re
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_LOCAL_HA_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(_LOCAL_HA_DIR) not in sys.path:
    sys.path.insert(0, str(_LOCAL_HA_DIR))

from custom_components.betonbatterij import const  # noqa: E402
from custom_components.betonbatterij.ha_bridge import telemetry_export  # noqa: E402  # noqa: E402
from scripts import ha_client, mock_house  # noqa: E402

_LOGGER = logging.getLogger(__name__)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_HASSFEST_ISSUE_RE = re.compile(r"\[(WARNING|ERROR)\]")
_HASSFEST_ZERO_INVALID_RE = re.compile(r"Invalid integrations:\s*0\b")

# Layer 1 frozen entities (18 total: 13 sensors + 1 switch + 4 buttons).
EXPECTED_SENSORS: tuple[str, ...] = (
    "sensor.woonkamer_geschatte_vloertemperatuur",
    "sensor.woonkamer_geschatte_pvc_oppervlaktetemperatuur",
    "sensor.woonkamer_ongeplande_warmtelast",
    "sensor.woonkamer_vloer_afgiftevermogen",
    "sensor.woonkamer_hindcast_6u",
    "sensor.kantoor_geschatte_vloertemperatuur",
    "sensor.kantoor_geschatte_pvc_oppervlaktetemperatuur",
    "sensor.kantoor_ongeplande_warmtelast",
    "sensor.kantoor_vloer_afgiftevermogen",
    "sensor.kantoor_hindcast_6u",
    "sensor.betonbatterij_fit_woonkamer",
    "sensor.betonbatterij_fit_kantoor",
    "sensor.betonbatterij_fit_warmtepomp_cop",
)

EXPECTED_SWITCHES: tuple[str, ...] = ("switch.betonbatterij_auto_kalibratie",)

EXPECTED_BUTTONS: tuple[str, ...] = (
    "button.betonbatterij_herbereken_parameters",
    "button.betonbatterij_rollback_parameters",
    "button.betonbatterij_reset_parameters",
    "button.betonbatterij_exporteer_csv",
)

# Layer 2a entities (31 total across all 8 HA platforms).
EXPECTED_L2_SENSORS: tuple[str, ...] = (
    "sensor.betonbatterij_status",
    "sensor.betonbatterij_dagplan",
    "sensor.betonbatterij_lading",
    "sensor.betonbatterij_autonomie",
    "sensor.betonbatterij_kpi_epex_gewogen",
    "sensor.betonbatterij_kpi_starts_vandaag",
    "sensor.betonbatterij_kpi_comfort_pct",
    "sensor.betonbatterij_heartbeat",
    "sensor.betonbatterij_sww_status",
    "sensor.betonbatterij_sww_gepland_slot",
    "sensor.betonbatterij_legionella_laatste_60c",
)

EXPECTED_L2_SWITCHES: tuple[str, ...] = (
    "switch.betonbatterij_actieve_sturing",
    "switch.betonbatterij_logees",
)

EXPECTED_L2_BUTTONS: tuple[str, ...] = ("button.betonbatterij_terug_op_slim",)

EXPECTED_CLIMATES: tuple[str, ...] = (
    "climate.betonbatterij_wk",
    "climate.betonbatterij_slaapkamer",
    "climate.betonbatterij_badkamer",
    "climate.betonbatterij_werkkamer_1e",
    "climate.betonbatterij_kamer_1e_midden",
    "climate.betonbatterij_kamer_1e_zuid",
    "climate.betonbatterij_kantoor",
    "climate.betonbatterij_badkamer_boven",
    "climate.betonbatterij_logeerkamer",
)

EXPECTED_NUMBERS: tuple[str, ...] = ("number.betonbatterij_comfort_waarde",)

EXPECTED_SELECTS: tuple[str, ...] = ("select.betonbatterij_systeem_modus",)

EXPECTED_DATETIMES: tuple[str, ...] = (
    "datetime.betonbatterij_logees_tot",
    "datetime.betonbatterij_vakantie_terugkeer",
)

EXPECTED_BINARY_SENSORS: tuple[str, ...] = (
    "binary_sensor.betonbatterij_probleem",
    "binary_sensor.betonbatterij_override_actief",
    "binary_sensor.betonbatterij_sww_actief",
    "binary_sensor.betonbatterij_legionella_actief",
)

ALL_EXPECTED_ENTITIES: tuple[str, ...] = (
    EXPECTED_SENSORS
    + EXPECTED_SWITCHES
    + EXPECTED_BUTTONS
    + EXPECTED_L2_SENSORS
    + EXPECTED_L2_SWITCHES
    + EXPECTED_L2_BUTTONS
    + EXPECTED_CLIMATES
    + EXPECTED_NUMBERS
    + EXPECTED_SELECTS
    + EXPECTED_DATETIMES
    + EXPECTED_BINARY_SENSORS
)

EXPECTED_OPTIONS_MENU_STEPS: frozenset[str] = frozenset(
    {"zones", "hydraulics", "comfort_and_seasons", "hardware_limits"}
)

EXPECTED_PLATFORM_COUNTS: dict[str, int] = {
    "sensor": len(EXPECTED_SENSORS) + len(EXPECTED_L2_SENSORS),
    "switch": len(EXPECTED_SWITCHES) + len(EXPECTED_L2_SWITCHES),
    "button": len(EXPECTED_BUTTONS) + len(EXPECTED_L2_BUTTONS),
    "climate": len(EXPECTED_CLIMATES),
    "number": len(EXPECTED_NUMBERS),
    "select": len(EXPECTED_SELECTS),
    "datetime": len(EXPECTED_DATETIMES),
    "binary_sensor": len(EXPECTED_BINARY_SENSORS),
}

EXPECTED_DEVICE_COUNT: int = 11  # 1 Hub + 1 Warmtapwater + 9 Zones


class E2EAssertionError(AssertionError):
    """Raised when an end-to-end Home Assistant assertion fails."""


def _assert(*, condition: bool, message: str) -> None:
    if not condition:
        raise E2EAssertionError(message)


def _wait_for_entities(
    client: ha_client.LocalHomeAssistantClient,
    entity_ids: tuple[str, ...],
    *,
    timeout_s: float = 30.0,
) -> dict[str, dict[str, Any]]:
    """Wait until every entity in `entity_ids` is registered in HA."""
    deadline = time.monotonic() + timeout_s
    missing: list[str] = list(entity_ids)
    last_err: str | None = None
    while time.monotonic() < deadline:
        try:
            by_id = {str(item["entity_id"]): item for item in client.get_states()}
        except ha_client.HomeAssistantAPIError as err:
            last_err = str(err)
            time.sleep(1.0)
            continue
        last_err = None
        missing = [eid for eid in entity_ids if eid not in by_id]
        if not missing:
            return {eid: by_id[eid] for eid in entity_ids}
        time.sleep(1.0)
    err_detail = f" (last API error: {last_err})" if last_err else ""
    raise E2EAssertionError(
        f"Timed out waiting for BetonBatterij entities: {', '.join(missing)}"
        f"{err_detail}"
    )


def _ensure_betonbatterij_entry(
    client: ha_client.LocalHomeAssistantClient,
) -> str:
    """Create the BetonBatterij config entry via ConfigFlow if not present."""
    existing = client.list_config_entries(domain=const.DOMAIN)
    if existing:
        entry_id = str(existing[0]["entry_id"])
        _LOGGER.info("[STEP] Reusing existing BetonBatterij entry_id=%s", entry_id)
        return entry_id

    _LOGGER.info("[STEP] Running 1-click BetonBatterij ConfigFlow...")
    step1 = client.start_config_flow(const.DOMAIN)
    _assert(
        condition=step1.get("type") == "form" and step1.get("step_id") == "user",
        message=f"Unexpected ConfigFlow step 1 response: {step1}",
    )
    flow_id = str(step1["flow_id"])
    step2 = client.submit_config_flow(flow_id, {})
    _assert(
        condition=step2.get("type") == "create_entry",
        message=f"ConfigFlow failed to create entry: {step2}",
    )
    result = step2.get("result") or {}
    entry_id = str(result.get("entry_id") or "")
    _assert(
        condition=bool(entry_id),
        message=f"Missing entry_id in ConfigFlow result: {step2}",
    )
    _LOGGER.info("  PASS: Created config entry %s", entry_id)

    # Verify single_config_entry abort guard.
    dup = client.start_config_flow(const.DOMAIN)
    _assert(
        condition=dup.get("type") == "abort",
        message=f"Expected duplicate ConfigFlow to abort, got: {dup}",
    )
    _LOGGER.info("  PASS: Duplicate ConfigFlow aborted cleanly (%s)", dup.get("reason"))
    return entry_id


def _is_valid_iso_timestamp(state_val: Any) -> bool:
    """Return True if `state_val` is a timezone-aware ISO-8601 timestamp."""
    if not isinstance(state_val, str) or state_val in (
        "",
        "unknown",
        "unavailable",
    ):
        return False
    try:
        parsed = datetime.datetime.fromisoformat(state_val)
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _wait_for_state(
    client: ha_client.LocalHomeAssistantClient,
    entity_id: str,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    timeout_s: float = 10.0,
    poll_interval_s: float = 0.25,
    description: str = "",
) -> dict[str, Any]:
    """Poll `entity_id` until `predicate(state_dict)` succeeds or times out."""
    deadline = time.monotonic() + timeout_s
    last_state: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        last_state = client.get_state(entity_id)
        if last_state is not None and predicate(last_state):
            return last_state
        time.sleep(poll_interval_s)
    detail = f" ({description})" if description else ""
    raise E2EAssertionError(
        f"Timed out waiting for {entity_id}{detail}; last state={last_state}"
    )


def _wait_for_diagnostics(
    client: ha_client.LocalHomeAssistantClient,
    entry_id: str,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    timeout_s: float = 10.0,
    poll_interval_s: float = 0.25,
    description: str = "",
) -> dict[str, Any]:
    """Poll diagnostics payload until `predicate(data)` succeeds or times out."""
    deadline = time.monotonic() + timeout_s
    last_data: dict[str, Any] = {}
    last_err: str | None = None
    while time.monotonic() < deadline:
        try:
            diag = client.get_diagnostics(entry_id)
        except ha_client.HomeAssistantAPIError as err:
            last_err = str(err)
            time.sleep(poll_interval_s)
            continue
        last_err = None
        data = diag.get("data", diag)
        if isinstance(data, dict):
            last_data = data
            if predicate(data):
                return data
        time.sleep(poll_interval_s)
    detail = f" ({description})" if description else ""
    err_detail = f"; last API error={last_err}" if last_err else ""
    raise E2EAssertionError(
        f"Timed out waiting for diagnostics{detail}; last keys="
        f"{sorted(last_data.keys())}{err_detail}"
    )


def _build_hydraulics_payload(*, wk_flow: float | None = None) -> dict[str, Any]:
    """Build a complete valid payload for the `hydraulics` OptionsFlow form."""
    payload: dict[str, Any] = {
        opt_key: float(const.DEFAULT_FLOW_RATES_L_MIN[group])
        for group, opt_key in const.FLOW_OPTION_KEYS.items()
    }
    if wk_flow is not None:
        payload[const.FLOW_OPTION_KEYS["wk"]] = float(wk_flow)
    return payload


def _build_comfort_and_seasons_payload(
    *,
    optimization_goal: str = "epex",
    bathroom_bonus_delta_c: float = 1.5,
    solo_upper_deficit_c: float = 0.6,
    summer_enter_c: float = 16.0,
    summer_exit_c: float = 14.0,
    summer_exit_wk_deficit_c: float = 0.8,
) -> dict[str, Any]:
    """Build a complete valid payload for the `comfort_and_seasons` form."""
    return {
        const.CONF_OPTIMIZATION_GOAL: str(optimization_goal),
        const.CONF_BATHROOM_BONUS_DELTA_C: float(bathroom_bonus_delta_c),
        const.CONF_SOLO_UPPER_DEFICIT_C: float(solo_upper_deficit_c),
        const.CONF_SUMMER_ENTER_C: float(summer_enter_c),
        const.CONF_SUMMER_EXIT_C: float(summer_exit_c),
        const.CONF_SUMMER_EXIT_WK_DEFICIT_C: float(summer_exit_wk_deficit_c),
    }


def _open_options_submenu(
    client: ha_client.LocalHomeAssistantClient,
    entry_id: str,
    submenu_step_id: str,
) -> str:
    """Start the 4-menu OptionsFlow, validate menu options, and enter submenu."""
    init = client.start_options_flow(entry_id)
    _assert(
        condition=init.get("type") == "menu",
        message=f"Expected OptionsFlow init type='menu', got: {init}",
    )
    menu_options = init.get("menu_options") or ()
    _assert(
        condition=set(menu_options) == EXPECTED_OPTIONS_MENU_STEPS,
        message=f"Unexpected OptionsFlow menu_options: {menu_options}",
    )
    flow_id = str(init["flow_id"])
    form_resp = client.submit_options_flow(flow_id, {"next_step_id": submenu_step_id})
    _assert(
        condition=form_resp.get("type") == "form"
        and form_resp.get("step_id") == submenu_step_id,
        message=(
            f"Expected OptionsFlow form step_id='{submenu_step_id}', got: {form_resp}"
        ),
    )
    return flow_id


def _verify_entities(
    client: ha_client.LocalHomeAssistantClient,
) -> dict[str, dict[str, Any]]:
    _assert(
        condition=len(ALL_EXPECTED_ENTITIES) == 49,
        message=f"Expected 49 entity IDs in ALL_EXPECTED_ENTITIES, got "
        f"{len(ALL_EXPECTED_ENTITIES)}",
    )
    _assert(
        condition=set(EXPECTED_PLATFORM_COUNTS) == set(const.PLATFORMS)
        and len(const.PLATFORMS) == 8,
        message=f"Expected 8 platforms matching const.PLATFORMS, got "
        f"{sorted(EXPECTED_PLATFORM_COUNTS)} vs {sorted(const.PLATFORMS)}",
    )
    _assert(
        condition=len(EXPECTED_CLIMATES) == len(const.CANONICAL_ZONE_KEYS)
        and 2 + len(const.CANONICAL_ZONE_KEYS) == EXPECTED_DEVICE_COUNT,
        message=f"Expected 9 zone climates and 11 devices, got "
        f"{len(EXPECTED_CLIMATES)} climates",
    )
    _LOGGER.info(
        "[STEP] Verifying all %d BetonBatterij entities across %d platforms "
        "(%d devices: 18 L1 + 31 L2a)...",
        len(ALL_EXPECTED_ENTITIES),
        len(EXPECTED_PLATFORM_COUNTS),
        EXPECTED_DEVICE_COUNT,
    )
    states = _wait_for_entities(client, ALL_EXPECTED_ENTITIES, timeout_s=30.0)

    observed_by_platform: dict[str, int] = {}
    for eid in states:
        domain = eid.split(".", 1)[0]
        observed_by_platform[domain] = observed_by_platform.get(domain, 0) + 1
    _assert(
        condition=observed_by_platform == EXPECTED_PLATFORM_COUNTS,
        message=f"Entity platform count mismatch: observed={observed_by_platform}, "
        f"expected={EXPECTED_PLATFORM_COUNTS}",
    )

    # Layer 1 core sensors.
    cop_state = states["sensor.betonbatterij_fit_warmtepomp_cop"]
    _assert(
        condition=cop_state["attributes"].get("unit_of_measurement") == "COP",
        message=f"Unexpected COP sensor attributes: {cop_state}",
    )
    _assert(
        condition=cop_state["state"] not in ("unavailable", "unknown"),
        message=f"COP sensor has invalid state: {cop_state}",
    )

    wk_floor = states["sensor.woonkamer_geschatte_vloertemperatuur"]
    _assert(
        condition=wk_floor["attributes"].get("unit_of_measurement") == "°C",
        message=f"Unexpected WK floor sensor attributes: {wk_floor}",
    )

    # Layer 2a safety & UX defaults.
    active_ctrl_state = states["switch.betonbatterij_actieve_sturing"]
    _assert(
        condition=active_ctrl_state.get("state") == "off",
        message=f"Active control must start fail-safe 'off', got: {active_ctrl_state}",
    )

    guests_state = states["switch.betonbatterij_logees"]
    _assert(
        condition=guests_state.get("state") == "off",
        message=f"Guests switch must default to 'off', got: {guests_state}",
    )

    mode_state = states["select.betonbatterij_systeem_modus"]
    _assert(
        condition=mode_state.get("state") == "slim",
        message=f"Expected system mode 'slim', got: {mode_state}",
    )

    comfort_state = states["number.betonbatterij_comfort_waarde"]
    try:
        comfort_val = float(comfort_state.get("state", "nan"))
    except (TypeError, ValueError) as err:
        raise E2EAssertionError(
            f"Non-numeric comfort_waarde state: {comfort_state}"
        ) from err
    _assert(
        condition=abs(comfort_val - 25.0) < 1e-6,
        message=f"Expected default comfort_waarde=25.0, got: {comfort_state}",
    )

    # Heartbeat populates on the first 1-minute UTC execution tick (<= 60s).
    hb_initial = states["sensor.betonbatterij_heartbeat"]
    _assert(
        condition=hb_initial["attributes"].get("device_class") == "timestamp",
        message=f"Unexpected heartbeat sensor attributes: {hb_initial}",
    )
    if not _is_valid_iso_timestamp(hb_initial.get("state")):
        _LOGGER.info(
            "  Waiting for first 1-minute execution tick to publish "
            "sensor.betonbatterij_heartbeat..."
        )
    hb_state = _wait_for_state(
        client,
        "sensor.betonbatterij_heartbeat",
        lambda st: _is_valid_iso_timestamp(st.get("state")),
        timeout_s=75.0,
        poll_interval_s=1.0,
        description="valid ISO-8601 UTC heartbeat timestamp",
    )
    states["sensor.betonbatterij_heartbeat"] = hb_state

    # Battery SoC (%) & Day-plan summary sensors (allow startup 2s plan tick).
    dagplan_state = _wait_for_state(
        client,
        "sensor.betonbatterij_dagplan",
        lambda st: st.get("state") not in ("unavailable", "unknown", "", None),
        timeout_s=10.0,
        description="valid dagplan summary state",
    )
    states["sensor.betonbatterij_dagplan"] = dagplan_state

    lading_state = client.get_state("sensor.betonbatterij_lading")
    if lading_state is None:
        raise AssertionError("Missing state for sensor.betonbatterij_lading")
    _assert(
        condition=lading_state["attributes"].get("unit_of_measurement") == "%",
        message=f"Unexpected lading sensor attributes: {lading_state}",
    )
    _assert(
        condition=lading_state.get("state") != "unavailable",
        message=f"Lading sensor is unavailable: {lading_state}",
    )
    if lading_state.get("state") != "unknown":
        lading_val = float(lading_state["state"])
        _assert(
            condition=0.0 <= lading_val <= 100.0,
            message=f"Out-of-range lading percentage: {lading_state}",
        )
    states["sensor.betonbatterij_lading"] = lading_state

    # Primary zone thermostat (`climate.betonbatterij_wk`): HA exposes
    # `hvac_mode` as `state` and `target_temperature` as `attributes["temperature"]`.
    def _wk_climate_ready(st: dict[str, Any]) -> bool:
        target = st.get("attributes", {}).get("temperature")
        return (
            st.get("state") == "heat"
            and isinstance(target, (int, float))
            and not isinstance(target, bool)
            and 15.0 <= float(target) <= 24.0
        )

    wk_climate = _wait_for_state(
        client,
        "climate.betonbatterij_wk",
        _wk_climate_ready,
        timeout_s=10.0,
        description="climate.betonbatterij_wk heat mode with valid target",
    )
    wk_target = wk_climate["attributes"].get("temperature")
    states["climate.betonbatterij_wk"] = wk_climate

    _LOGGER.info(
        "  PASS: All %d entities online (live COP=%s, wk_floor=%s °C, "
        "active_control=%s, mode=%s, comfort=%s, wk_target=%s °C, heartbeat=%s)",
        len(ALL_EXPECTED_ENTITIES),
        cop_state["state"],
        wk_floor["state"],
        active_ctrl_state["state"],
        mode_state["state"],
        comfort_state["state"],
        wk_target,
        hb_state["state"],
    )
    return states


def _verify_options_flow(
    client: ha_client.LocalHomeAssistantClient, entry_id: str
) -> None:
    _LOGGER.info("[STEP] Testing 4-menu OptionsFlow & non-destructive merge...")
    flow_id = _open_options_submenu(client, entry_id, "hydraulics")

    # Out-of-range value must be rejected by Voluptuous validation.
    invalid_payload = _build_hydraulics_payload(wk_flow=99.0)
    try:
        bad_resp = client.submit_options_flow(flow_id, invalid_payload)
        _assert(
            condition=bad_resp.get("type") == "form" and bool(bad_resp.get("errors")),
            message=f"Expected validation error for flow=99.0, got: {bad_resp}",
        )
    except ha_client.HomeAssistantAPIError as err:
        # HA returns HTTP 400 with schema errors for out-of-range values.
        _assert(
            condition=err.status_code == 400,
            message=f"Expected HTTP 400 on invalid OptionsFlow, got {err}",
        )
    _LOGGER.info("  PASS: Out-of-range flow rate (99.0 L/min) rejected.")

    # Submit valid update on `hydraulics` (wk: 5.0 -> 6.5 L/min).
    ok_resp = client.submit_options_flow(
        flow_id, _build_hydraulics_payload(wk_flow=6.5)
    )
    _assert(
        condition=ok_resp.get("type") == "create_entry",
        message=f"Valid hydraulics OptionsFlow submit failed: {ok_resp}",
    )

    _wait_for_diagnostics(
        client,
        entry_id,
        lambda d: (
            abs(float((d.get("flow_rates_l_min") or {}).get("wk", 0.0)) - 6.5) < 1e-6
        ),
        timeout_s=10.0,
        description="wk flow_rate updated to 6.5 L/min",
    )

    # Open second submenu `comfort_and_seasons`: verify summer validation
    # (`summer_exit >= summer_enter` rejected), then save
    # `bathroom_bonus_delta_c = 2.0` and verify `hydraulics` (wk = 6.5 L/min)
    # is preserved without wiping.
    cs_flow_id = _open_options_submenu(client, entry_id, "comfort_and_seasons")
    bad_cs_resp = client.submit_options_flow(
        cs_flow_id,
        _build_comfort_and_seasons_payload(summer_enter_c=15.0, summer_exit_c=16.0),
    )
    _assert(
        condition=bad_cs_resp.get("type") == "form" and bool(bad_cs_resp.get("errors")),
        message=f"Expected validation error when summer_exit >= summer_enter, "
        f"got: {bad_cs_resp}",
    )

    cs_resp = client.submit_options_flow(
        cs_flow_id,
        _build_comfort_and_seasons_payload(bathroom_bonus_delta_c=2.0),
    )
    _assert(
        condition=cs_resp.get("type") == "create_entry",
        message=f"Valid comfort_and_seasons OptionsFlow submit failed: {cs_resp}",
    )

    merged_diag = _wait_for_diagnostics(
        client,
        entry_id,
        lambda d: (
            abs(
                float(
                    (d.get("entry_options") or {}).get(
                        const.CONF_BATHROOM_BONUS_DELTA_C, 0.0
                    )
                )
                - 2.0
            )
            < 1e-6
        ),
        timeout_s=10.0,
        description="bathroom_bonus_delta_c updated to 2.0",
    )
    merged_flows = merged_diag.get("flow_rates_l_min", {})
    _assert(
        condition=abs(float(merged_flows.get("wk", 0.0)) - 6.5) < 1e-6,
        message="Saving comfort_and_seasons wiped earlier hydraulics flow rate "
        f"(expected wk=6.5, got {merged_flows})",
    )
    _LOGGER.info(
        "  PASS: 4-menu merge verified (bathroom_bonus_delta_c=2.0 preserved wk=6.5)."
    )

    # Restore default hydraulics (`wk = 5.0`) and comfort_and_seasons (`1.5`).
    restore_hyd_id = _open_options_submenu(client, entry_id, "hydraulics")
    restore_hyd = client.submit_options_flow(
        restore_hyd_id,
        _build_hydraulics_payload(wk_flow=const.DEFAULT_FLOW_RATES_L_MIN["wk"]),
    )
    _assert(
        condition=restore_hyd.get("type") == "create_entry",
        message=f"Restoring default hydraulics OptionsFlow failed: {restore_hyd}",
    )

    restore_cs_id = _open_options_submenu(client, entry_id, "comfort_and_seasons")
    restore_cs = client.submit_options_flow(
        restore_cs_id,
        _build_comfort_and_seasons_payload(bathroom_bonus_delta_c=1.5),
    )
    _assert(
        condition=restore_cs.get("type") == "create_entry",
        message=(
            f"Restoring default comfort_and_seasons OptionsFlow failed: {restore_cs}"
        ),
    )

    _wait_for_diagnostics(
        client,
        entry_id,
        lambda d: (
            abs(
                float((d.get("flow_rates_l_min") or {}).get("wk", 0.0))
                - const.DEFAULT_FLOW_RATES_L_MIN["wk"]
            )
            < 1e-6
            and abs(
                float(
                    (d.get("entry_options") or {}).get(
                        const.CONF_BATHROOM_BONUS_DELTA_C, 0.0
                    )
                )
                - 1.5
            )
            < 1e-6
        ),
        timeout_s=10.0,
        description="wk flow_rate=5.0 & bathroom_bonus_delta_c=1.5 restored",
    )
    _LOGGER.info("  PASS: 4-menu OptionsFlow update, merge & restore verified.")


def _verify_switch_and_buttons(
    client: ha_client.LocalHomeAssistantClient,
    share_dir: pathlib.Path,
) -> None:
    _LOGGER.info("[STEP] Testing auto-calibration switch & action buttons...")
    switch_id = "switch.betonbatterij_auto_kalibratie"
    client.call_service("switch", "turn_off", {"entity_id": switch_id})
    time.sleep(0.5)
    st_off = client.get_state(switch_id)
    _assert(
        condition=st_off is not None and st_off.get("state") == "off",
        message=f"Switch failed to turn off: {st_off}",
    )

    client.call_service("switch", "turn_on", {"entity_id": switch_id})
    time.sleep(0.5)
    st_on = client.get_state(switch_id)
    _assert(
        condition=st_on is not None and st_on.get("state") == "on",
        message=f"Switch failed to turn on: {st_on}",
    )
    _LOGGER.info("  PASS: Auto-kalibratie switch toggled off -> on.")

    # Export CSV/JSON to /share/betonbatterij_export (bind-mounted to ./share).
    export_dir = share_dir / "betonbatterij_export"
    csv_file = export_dir / "telemetry_5m.csv"
    json_file = export_dir / "fit_report.json"
    for old_file in (csv_file, json_file):
        if old_file.is_file():
            old_file.unlink()

    client.call_service(
        "button",
        "press",
        {"entity_id": "button.betonbatterij_exporteer_csv"},
    )
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if csv_file.is_file() and json_file.is_file():
            break
        time.sleep(0.5)

    _assert(
        condition=csv_file.is_file() and json_file.is_file(),
        message=f"Expected CSV/JSON exports in {export_dir}, files not created.",
    )
    with csv_file.open("r", encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh), [])
    _assert(
        condition="ts_utc" in header and "flags" in header,
        message=f"Unexpected CSV header: {header[:10]}",
    )
    report_data = json.loads(json_file.read_text(encoding="utf-8"))
    _assert(
        condition=isinstance(report_data, dict) and bool(report_data),
        message="fit_report.json is empty or invalid JSON.",
    )
    _LOGGER.info(
        "  PASS: Export button created valid telemetry_5m.csv (%d cols) & "
        "fit_report.json.",
        len(header),
    )

    # Safe rollback (no-op on empty history) & reset buttons.
    client.call_service(
        "button",
        "press",
        {"entity_id": "button.betonbatterij_rollback_parameters"},
    )
    client.call_service(
        "button",
        "press",
        {"entity_id": "button.betonbatterij_reset_parameters"},
    )
    time.sleep(1.0)
    _LOGGER.info("  PASS: Rollback and reset buttons executed cleanly.")


def _verify_layer2a_controls(
    client: ha_client.LocalHomeAssistantClient,
) -> None:
    """Verify Layer 2a Active Control, climate overrides, reset, select & slider."""
    _LOGGER.info(
        "[STEP] Testing Layer 2a Active Control, overrides, select & slider..."
    )

    # 1. Fail-safe Active Control starts OFF, toggles ON -> OFF cleanly,
    #    updating sensor.betonbatterij_status prefix and fsm_details.
    active_ctrl_id = "switch.betonbatterij_actieve_sturing"
    status_id = "sensor.betonbatterij_status"

    def _status_matches(st: dict[str, Any], *, expected_active: bool) -> bool:
        state_txt = str(st.get("state", ""))
        fsm_details = st.get("attributes", {}).get("fsm_details")
        if not isinstance(fsm_details, dict):
            return False
        if fsm_details.get("active_control") is not expected_active:
            return False
        if expected_active:
            return (
                bool(state_txt)
                and state_txt not in ("unknown", "unavailable")
                and not state_txt.startswith("[Sturing uit] ")
            )
        return state_txt.startswith("[Sturing uit] ")

    active_ctrl = client.get_state(active_ctrl_id)
    _assert(
        condition=active_ctrl is not None and active_ctrl.get("state") == "off",
        message=f"Expected {active_ctrl_id}=='off', got: {active_ctrl}",
    )
    _wait_for_state(
        client,
        status_id,
        lambda st: _status_matches(st, expected_active=False),
        timeout_s=5.0,
        description=(
            "status starts with '[Sturing uit] ' & "
            "fsm_details['active_control'] is False while paused"
        ),
    )
    client.call_service("switch", "turn_on", {"entity_id": active_ctrl_id})
    _wait_for_state(
        client,
        active_ctrl_id,
        lambda st: st.get("state") == "on",
        timeout_s=5.0,
        description="actieve_sturing=='on' after switch.turn_on",
    )
    _wait_for_state(
        client,
        status_id,
        lambda st: _status_matches(st, expected_active=True),
        timeout_s=5.0,
        description=(
            "status drops '[Sturing uit] ' prefix & "
            "fsm_details['active_control'] is True when active"
        ),
    )
    client.call_service("switch", "turn_off", {"entity_id": active_ctrl_id})
    _wait_for_state(
        client,
        active_ctrl_id,
        lambda st: st.get("state") == "off",
        timeout_s=5.0,
        description="actieve_sturing restored to 'off' after switch.turn_off",
    )
    _wait_for_state(
        client,
        status_id,
        lambda st: _status_matches(st, expected_active=False),
        timeout_s=5.0,
        description=(
            "status restores '[Sturing uit] ' prefix & "
            "fsm_details['active_control'] is False after switch.turn_off"
        ),
    )
    _LOGGER.info(
        "  PASS: Active control switch & status prefix/fsm_details toggled "
        "off -> on -> off."
    )

    # 2. Manual climate temperature override -> override_actief turns ON.
    wk_climate_id = "climate.betonbatterij_wk"
    override_bin_id = "binary_sensor.betonbatterij_override_actief"
    client.call_service(
        "climate",
        "set_temperature",
        {"entity_id": wk_climate_id, "temperature": 21.5},
    )
    _wait_for_state(
        client,
        override_bin_id,
        lambda st: st.get("state") == "on",
        timeout_s=5.0,
        description="override_actief=='on' after climate.set_temperature",
    )
    wk_overridden = _wait_for_state(
        client,
        wk_climate_id,
        lambda st: (
            st.get("attributes", {}).get("override_active") is True
            and abs(float(st.get("attributes", {}).get("temperature", -1.0)) - 21.5)
            < 1e-6
        ),
        timeout_s=8.0,
        description="wk climate override_active=True & temperature=21.5",
    )
    _LOGGER.info(
        "  PASS: climate.set_temperature override active (wk=%s °C, "
        "override_until=%s).",
        wk_overridden["attributes"].get("temperature"),
        wk_overridden["attributes"].get("override_until"),
    )

    # 3. Press button.betonbatterij_terug_op_slim -> clears all overrides.
    client.call_service(
        "button",
        "press",
        {"entity_id": "button.betonbatterij_terug_op_slim"},
    )
    _wait_for_state(
        client,
        override_bin_id,
        lambda st: st.get("state") == "off",
        timeout_s=5.0,
        description="override_actief=='off' after terug_op_slim",
    )
    _wait_for_state(
        client,
        wk_climate_id,
        lambda st: st.get("attributes", {}).get("override_active") is False,
        timeout_s=5.0,
        description="wk climate override_active=False after terug_op_slim",
    )
    _LOGGER.info("  PASS: Terug op Slim button cleared active override.")

    # 4. System mode select (`slim` -> `afwezig` -> `slim`).
    mode_id = "select.betonbatterij_systeem_modus"
    client.call_service(
        "select",
        "select_option",
        {"entity_id": mode_id, "option": "afwezig"},
    )
    _wait_for_state(
        client,
        mode_id,
        lambda st: st.get("state") == "afwezig",
        timeout_s=5.0,
        description="systeem_modus=='afwezig'",
    )
    client.call_service(
        "select",
        "select_option",
        {"entity_id": mode_id, "option": "slim"},
    )
    _wait_for_state(
        client,
        mode_id,
        lambda st: st.get("state") == "slim",
        timeout_s=5.0,
        description="systeem_modus restored to 'slim'",
    )
    _LOGGER.info("  PASS: System mode select toggled slim -> afwezig -> slim.")

    # 5. Comfort-value slider (`25` -> `35` -> `25`).
    comfort_id = "number.betonbatterij_comfort_waarde"
    client.call_service(
        "number",
        "set_value",
        {"entity_id": comfort_id, "value": 35},
    )
    _wait_for_state(
        client,
        comfort_id,
        lambda st: abs(float(st.get("state", "nan")) - 35.0) < 1e-6,
        timeout_s=5.0,
        description="comfort_waarde==35.0",
    )
    client.call_service(
        "number",
        "set_value",
        {"entity_id": comfort_id, "value": 25},
    )
    _wait_for_state(
        client,
        comfort_id,
        lambda st: abs(float(st.get("state", "nan")) - 25.0) < 1e-6,
        timeout_s=5.0,
        description="comfort_waarde restored to 25.0",
    )
    _LOGGER.info("  PASS: Comfort-value slider updated 25 -> 35 -> 25.")


def _verify_diagnostics(
    client: ha_client.LocalHomeAssistantClient, entry_id: str
) -> None:
    _LOGGER.info("[STEP] Verifying redacted diagnostics payload...")
    diag = client.get_diagnostics(entry_id)
    data = diag.get("data", diag)
    for key in (
        "flow_rates_l_min",
        "clock_guard",
        "ringbuffer",
        "zones",
        "cop_params",
        "evaluation_14d",
        "layer2a",
    ):
        _assert(
            condition=key in data, message=f"Missing '{key}' in diagnostics payload."
        )
    _assert(
        condition="wk" in data["zones"] and "kantoor" in data["zones"],
        message=f"Missing wk/kt in diagnostics zones: {data['zones'].keys()}",
    )

    l2_diag = data["layer2a"]
    _assert(
        condition=isinstance(l2_diag, dict),
        message=f"Expected dict for diagnostics['layer2a'], got: {l2_diag}",
    )
    _assert(
        condition=l2_diag.get("active_control") is False,
        message=f"Expected layer2a.active_control=False in diagnostics: {l2_diag}",
    )
    _assert(
        condition="dry_run" not in l2_diag,
        message=f"Unexpected legacy dry_run key in diagnostics['layer2a']: {l2_diag}",
    )
    _assert(
        condition=l2_diag.get("system_mode") in ("slim", "afwezig", "zomer"),
        message=f"Unexpected layer2a.system_mode in diagnostics: {l2_diag}",
    )
    _assert(
        condition="fsm_state" in l2_diag and l2_diag.get("fsm_state") is None,
        message=(
            f"Expected layer2a.fsm_state=None when paused in diagnostics: {l2_diag}"
        ),
    )
    _assert(
        condition=isinstance(l2_diag.get("kpi"), dict),
        message=f"Missing or invalid layer2a.kpi in diagnostics: {l2_diag}",
    )
    _LOGGER.info(
        "  PASS: Diagnostics OK (ringbuffer rows=%s, local_config_loaded=%s, "
        "l2_mode=%s, l2_fsm=%s, active_control=%s).",
        data["ringbuffer"].get("row_count"),
        data.get("local_config_loaded"),
        l2_diag.get("system_mode"),
        l2_diag.get("fsm_state"),
        l2_diag.get("active_control"),
    )


def _verify_telemetry_snapshot_action(
    client: ha_client.LocalHomeAssistantClient,
) -> None:
    """Verify `betonbatterij.get_telemetry_snapshot` in live Home Assistant Core."""
    _LOGGER.info("[STEP] Verifying betonbatterij.get_telemetry_snapshot action...")
    all_services = client.list_services()
    domain_entry = next(
        (item for item in all_services if item.get("domain") == const.DOMAIN), None
    )
    _assert(
        condition=domain_entry is not None,
        message="Domain 'betonbatterij' missing from /api/services.",
    )
    svc_map = (domain_entry or {}).get("services", {})
    action_meta = svc_map.get("get_telemetry_snapshot")
    _assert(
        condition=isinstance(action_meta, dict),
        message=f"Service 'get_telemetry_snapshot' not registered: {svc_map}",
    )
    _assert(
        condition=(action_meta or {}).get("response") == {"optional": False},
        message=(
            "Expected SupportsResponse.ONLY (response.optional=False), got: "
            f"{(action_meta or {}).get('response')}"
        ),
    )
    fields = (action_meta or {}).get("fields", {})
    for field_name in ("days", "include_lts", "include_episode_bank"):
        _assert(
            condition=field_name in fields,
            message=f"Missing field '{field_name}' in /api/services metadata: {fields}",
        )

    # 1. SupportsResponse.ONLY must reject calls without ?return_response (HTTP 400).
    rejected_no_resp = False
    try:
        client.call_service(
            const.DOMAIN, "get_telemetry_snapshot", {}, return_response=False
        )
    except ha_client.HomeAssistantAPIError as err:
        rejected_no_resp = err.status_code == 400
    _assert(
        condition=rejected_no_resp,
        message=(
            "Expected HTTP 400 when calling get_telemetry_snapshot "
            "without return_response."
        ),
    )

    # 2. Voluptuous schema must reject out-of-range `days` (HTTP 400).
    rejected_bad_days = False
    try:
        client.call_service(
            const.DOMAIN,
            "get_telemetry_snapshot",
            {"days": 999},
            return_response=True,
        )
    except ha_client.HomeAssistantAPIError as err:
        rejected_bad_days = err.status_code == 400
    _assert(
        condition=rejected_bad_days,
        message="Expected HTTP 400 when calling get_telemetry_snapshot with days=999.",
    )

    # 3. Default call returns a strict-JSON, decodable 60-column snapshot.
    raw_resp = client.call_service(
        const.DOMAIN, "get_telemetry_snapshot", {}, return_response=True
    )
    payload = (
        raw_resp.get("service_response", raw_resp)
        if isinstance(raw_resp, dict)
        else raw_resp
    )
    _assert(
        condition=isinstance(payload, dict),
        message=f"Expected dict service_response, got: {type(payload).__name__}",
    )
    decoded = telemetry_export.decode_telemetry_snapshot(payload)
    _assert(
        condition=decoded["integration_version"] == const.VERSION,
        message=f"Unexpected integration_version: {decoded['integration_version']!r}",
    )
    _assert(
        condition=set(decoded["columns"].keys()) == set(const.RINGBUFFER_ALL_COLS),
        message="Decoded snapshot missing RingBuffer columns.",
    )
    _assert(
        condition="wk" in decoded["flow_rates_l_min"]
        and "params_wk" in decoded["engine_state"]
        and isinstance(decoded["episode_bank"], dict),
        message=(
            "Decoded snapshot missing flow_rates_l_min, engine_state, or episode_bank."
        ),
    )

    # 4. Filtered call omits episode_bank and propagates filters accurately.
    raw_filtered = client.call_service(
        const.DOMAIN,
        "get_telemetry_snapshot",
        {"days": 7, "include_lts": False, "include_episode_bank": False},
        return_response=True,
    )
    filtered_payload = (
        raw_filtered.get("service_response", raw_filtered)
        if isinstance(raw_filtered, dict)
        else raw_filtered
    )
    dec_filtered = telemetry_export.decode_telemetry_snapshot(filtered_payload)
    _assert(
        condition=dec_filtered["episode_bank"] is None
        and dec_filtered["filters"]
        == {"days": 7, "include_lts": False, "include_episode_bank": False},
        message=f"Unexpected filtered snapshot metadata: {dec_filtered['filters']}",
    )
    _LOGGER.info(
        "  PASS: get_telemetry_snapshot action OK (rows=%d, compressed=%d B).",
        decoded["ringbuffer_meta"]["row_count"],
        decoded["ringbuffer_meta"]["compressed_nbytes"],
    )


def _exercise_scenarios(
    client: ha_client.LocalHomeAssistantClient, config_dir: pathlib.Path
) -> None:
    _LOGGER.info("[STEP] Cycling virtual house scenarios through event bus...")
    sequence = (
        "cv_heating",
        "dhw_tank",
        "defrost",
        "buffer_harvest",
        "ac_kantoor_heat",
        "solar_day",
        "summer_cooling",
        "sensor_stale",
        "cv_heating",
    )
    for name in sequence:
        mock_house.apply_scenario(client, name, config_dir=config_dir)
        time.sleep(0.4)
    _LOGGER.info("  PASS: All %d scenarios ingested without errors.", len(sequence))


def _verify_reload_and_storage(
    client: ha_client.LocalHomeAssistantClient,
    entry_id: str,
    config_dir: pathlib.Path,
) -> None:
    _LOGGER.info("[STEP] Reloading config entry & verifying .storage files...")
    storage_dir = config_dir / ".storage"
    runtime_file = storage_dir / const.RUNTIME_STORE_KEY
    if not runtime_file.is_file():
        # Allow the initial 2s debounced startup plan tick to stage runtime
        # persistence when this check is invoked in isolation (`-k reload`).
        time.sleep(2.5)

    client.reload_config_entry(entry_id)
    time.sleep(2.0)
    reloaded = _wait_for_entities(client, ALL_EXPECTED_ENTITIES, timeout_s=30.0)

    active_after = reloaded["switch.betonbatterij_actieve_sturing"]
    _assert(
        condition=active_after.get("state") == "off",
        message=(
            f"Active control must remain fail-safe 'off' after reload: {active_after}"
        ),
    )

    state_file = storage_dir / const.STORAGE_KEY_STATE
    _assert(
        condition=state_file.is_file(),
        message=f"Expected persisted state file {state_file} after reload/flush.",
    )
    _assert(
        condition=runtime_file.is_file(),
        message=f"Expected persisted runtime store {runtime_file} after reload/flush.",
    )
    persisted_rt = json.loads(runtime_file.read_text(encoding="utf-8"))
    _assert(
        condition=(persisted_rt.get("data") or {}).get("active_control") is False,
        message=(
            f"Expected active_control=False in persisted runtime store: {persisted_rt}"
        ),
    )
    _LOGGER.info(
        "  PASS: Clean reload & persisted %s + %s (active_control=off).",
        state_file.name,
        runtime_file.name,
    )


def _setup_temp_local_json(
    client: ha_client.LocalHomeAssistantClient,
    entry_id: str,
    config_dir: pathlib.Path,
) -> bool:
    """Temporarily write a synthetic `betonbatterij_local.json` and verify load.

    Returns:
        `True` if a temporary file was created and should be cleaned up later,
        or `False` if a user-provided `betonbatterij_local.json` already existed.
    """
    local_json = config_dir / "betonbatterij_local.json"
    created_temp = False
    if not local_json.is_file():
        _LOGGER.info("[STEP] Testing betonbatterij_local.json override loading...")
        payload = {
            "entities": {
                "desk_kantoor_power_w": "sensor.bureau_kantoor_vermogen_test",
                "bg_manifold_supply_temp": "sensor.bg_verdeler_aanvoer_test",
                "bg_manifold_return_temp": "sensor.bg_verdeler_retour_test",
                "bg_manifold_return_offset_c": -0.15,
                "floor_surface_sensor_wk": "sensor.vloer_oppervlak_wk_test",
            }
        }
        local_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        created_temp = True
        client.reload_config_entry(entry_id)
        time.sleep(2.0)
        _wait_for_entities(client, ALL_EXPECTED_ENTITIES, timeout_s=30.0)
    else:
        _LOGGER.info(
            "[STEP] Existing betonbatterij_local.json detected; verifying it "
            "is loaded..."
        )

    diag = client.get_diagnostics(entry_id)
    data = diag.get("data", diag)
    _assert(
        condition=bool(data.get("local_config_loaded")),
        message=f"Expected local_config_loaded=True in diagnostics: {data}",
    )
    _LOGGER.info("  PASS: local_config_loaded=True verified in diagnostics.")
    return created_temp


def _verify_real_5m_tick_and_csv(
    client: ha_client.LocalHomeAssistantClient,
    entry_id: str,
    config_dir: pathlib.Path,
    share_dir: pathlib.Path,
) -> tuple[int, int]:
    """Wait for 1 real 5-minute UTC tick and validate ringbuffer + CSV output.

    Returns:
        Tuple `(row_count, latest_ts_utc)` observed after the tick.
    """
    diag_before = client.get_diagnostics(entry_id).get("data", {})
    rb_before = diag_before.get("ringbuffer", {})
    before_ts = int(rb_before.get("latest_ts_utc") or 0)
    before_rows = int(rb_before.get("row_count") or 0)

    # Seed steady cv_heating (including optional sensors from local JSON).
    mock_house.apply_scenario(client, "cv_heating", config_dir=config_dir)
    remaining_s = 300 - (int(time.time()) % 300)
    timeout_s = remaining_s + 45.0
    _LOGGER.info(
        "[STEP] Waiting ~%ds for next real 5-minute UTC tick (before_rows=%d, "
        "before_ts=%d)...",
        remaining_s,
        before_rows,
        before_ts,
    )

    deadline = time.monotonic() + timeout_s
    post_rows = before_rows
    post_ts = before_ts
    while time.monotonic() < deadline:
        diag = client.get_diagnostics(entry_id).get("data", {})
        rb = diag.get("ringbuffer", {})
        post_rows = int(rb.get("row_count") or 0)
        post_ts = int(rb.get("latest_ts_utc") or 0)
        if post_ts > before_ts and post_rows >= 1:
            break
        time.sleep(3.0)

    _assert(
        condition=post_ts > before_ts and post_rows >= 1,
        message=(
            f"Timed out waiting for 5-minute tick (rows={post_rows}, ts={post_ts})."
        ),
    )
    _LOGGER.info(
        "  PASS: 5-minute tick recorded (row_count=%d, latest_ts_utc=%d).",
        post_rows,
        post_ts,
    )

    # Export CSV and inspect the populated telemetry row.
    export_dir = share_dir / "betonbatterij_export"
    csv_file = export_dir / "telemetry_5m.csv"
    if csv_file.is_file():
        csv_file.unlink()

    client.call_service(
        "button",
        "press",
        {"entity_id": "button.betonbatterij_exporteer_csv"},
    )
    csv_deadline = time.monotonic() + 15.0
    while time.monotonic() < csv_deadline and not csv_file.is_file():
        time.sleep(0.5)
    _assert(
        condition=csv_file.is_file(), message=f"Exported CSV missing at {csv_file}."
    )

    with csv_file.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    _assert(
        condition=len(rows) >= 1, message="Expected >= 1 data row in telemetry_5m.csv."
    )
    latest = rows[-1]

    ts_val = int(float(latest["ts_utc"]))
    flags_val = int(float(latest["flags"]))
    wind_ms = float(latest["v_wind_ms"])
    t_air_wk = float(latest["t_air_wk_c"])
    t_floor_wk = float(latest["t_floor_wk_c"])
    f_comp_hz = float(latest["f_comp_hz"])
    p_wp_w = float(latest["p_wp_raw_el_w"])

    _assert(
        condition=ts_val == post_ts,
        message=f"CSV ts_utc {ts_val} != ringbuffer {post_ts}.",
    )
    _assert(
        condition=bool(flags_val & const.FLAG_VALID_WK),
        message=f"Expected FLAG_VALID_WK in flags={flags_val}.",
    )
    _assert(
        condition=bool(flags_val & const.FLAG_PUMP_SEC_ON),
        message=f"Expected FLAG_PUMP_SEC_ON in flags={flags_val}.",
    )
    _assert(
        condition=abs(wind_ms - 4.0) < 0.05,
        message=f"Expected wind_speed 14.4 km/h -> 4.0 m/s, got {wind_ms}.",
    )
    _assert(
        condition=abs(t_air_wk - 20.4) < 0.15,
        message=f"Expected t_air_wk_c ~20.4 C, got {t_air_wk}.",
    )
    _assert(
        condition=math.isfinite(t_floor_wk) and 15.0 < t_floor_wk < 35.0,
        message=f"Implausible t_floor_wk_c: {t_floor_wk}.",
    )
    _assert(
        condition=abs(f_comp_hz - 24.0) < 1.0,
        message=f"Expected f_comp_hz ~24 Hz, got {f_comp_hz}.",
    )
    _assert(
        condition=abs(p_wp_w - 800.0) < 50.0,
        message=f"Expected p_wp_raw_el_w ~800 W, got {p_wp_w}.",
    )
    _LOGGER.info(
        "  PASS: Populated CSV row verified (t_wk=%.2f C, t_floor=%.2f C, "
        "wind=%.2f m/s, comp=%.0f Hz, wp=%.0f W, flags=0x%x).",
        t_air_wk,
        t_floor_wk,
        wind_ms,
        f_comp_hz,
        p_wp_w,
        flags_val,
    )
    return post_rows, post_ts


_BOOT_DEFER_LOG_MARKER: str = (
    "deferring initial planning until home assistant has started"
)
_BOOT_START_LOG_MARKER: str = "home assistant started; scheduling initial planning tick"


def _restart_ha_container(compose_service: str) -> None:
    """Restart the configured local Docker Compose Home Assistant service."""
    compose_file = _LOCAL_HA_DIR / "docker-compose.yml"
    cmd = [
        "docker",
        "compose",
        "-f",
        str(compose_file),
    ]
    if compose_service == "homeassistant-rpi4":
        cmd.extend(["--profile", "rpi4"])
    cmd.extend(["restart", compose_service])

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    _assert(
        condition=result.returncode == 0,
        message=f"Docker restart failed (rc={result.returncode}): {result.stderr}",
    )


def _wait_for_reauthenticated(
    client: ha_client.LocalHomeAssistantClient,
    *,
    timeout_s: float = 30.0,
) -> None:
    """Retry `ensure_authenticated(auto_onboard=False)` across post-restart boot."""
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            client.ensure_authenticated(auto_onboard=False)
            return
        except ha_client.HomeAssistantAPIError as err:
            if err.status_code in (401, 403):
                raise
            last_err = err
            time.sleep(1.0)
    raise E2EAssertionError(
        f"Home Assistant API did not accept auth after restart: {last_err}"
    )


def _read_combined_ha_log(
    client: ha_client.LocalHomeAssistantClient, config_dir: pathlib.Path
) -> str:
    """Return current Home Assistant log text from API and bind-mounted file."""
    log_text = client.get_error_log()
    log_file = config_dir / "home-assistant.log"
    if log_file.is_file():
        try:
            file_log = log_file.read_text(encoding="utf-8", errors="replace")
            log_text = f"{log_text}\n{file_log}"
        except OSError as err:
            _LOGGER.debug("Skipping direct log file read (%s): %s", log_file, err)
    return log_text


def _ensure_energyzero_entry(
    client: ha_client.LocalHomeAssistantClient,
) -> tuple[str | None, bool]:
    """Ensure HA's built-in `energyzero` config entry exists."""
    existing = client.list_config_entries(domain="energyzero")
    if existing:
        return str(existing[0]["entry_id"]), False

    step1 = client.start_config_flow("energyzero")
    step_type = step1.get("type")
    if step_type == "form":
        step2 = client.submit_config_flow(str(step1["flow_id"]), {})
    elif step_type == "create_entry":
        step2 = step1
    elif step_type == "abort":
        existing = client.list_config_entries(domain="energyzero")
        return (str(existing[0]["entry_id"]), False) if existing else (None, False)
    else:
        raise E2EAssertionError(f"Unexpected EnergyZero ConfigFlow step 1: {step1}")

    _assert(
        condition=step2.get("type") == "create_entry",
        message=f"EnergyZero ConfigFlow failed to create entry: {step2}",
    )
    entry_id = str((step2.get("result") or {}).get("entry_id") or "")
    if not entry_id:
        existing = client.list_config_entries(domain="energyzero")
        entry_id = str(existing[0]["entry_id"]) if existing else ""
    return (entry_id or None), True


def _verify_energyzero_live_fetch(
    client: ha_client.LocalHomeAssistantClient,
    entry_id: str,
    config_dir: pathlib.Path,
    *,
    require_online: bool = False,
) -> bool:
    """Verify real HA Core EnergyZero price fetch populates BetonBatterij cache.

    Returns:
        `True` when EnergyZero was online and valid future EPEX slots were
        verified in `.storage/betonbatterij.runtime_state`; `False` when the
        upstream EnergyZero API was unreachable and `require_online=False`.
    """
    _LOGGER.info(
        "[STEP] Verifying live EnergyZero fetch via built-in HA integration..."
    )
    ez_entry_id, created_ez = _ensure_energyzero_entry(client)
    _assert(
        condition=bool(ez_entry_id),
        message="Failed to obtain built-in EnergyZero config entry_id.",
    )

    deadline = time.monotonic() + 15.0
    ez_state = ""
    while time.monotonic() < deadline:
        entries = client.list_config_entries(domain="energyzero")
        match = next(
            (item for item in entries if item.get("entry_id") == ez_entry_id), None
        )
        ez_state = str((match or {}).get("state", "")).lower()
        if ez_state == "loaded":
            break
        time.sleep(0.5)

    if ez_state != "loaded":
        if created_ez and ez_entry_id is not None:
            try:
                client.delete_config_entry(ez_entry_id)
            except ha_client.HomeAssistantAPIError as cleanup_err:
                _LOGGER.warning(
                    "Failed cleaning up unreachable EnergyZero entry: %s",
                    cleanup_err,
                )
        msg = (
            "Built-in EnergyZero config entry did not reach 'loaded' "
            f"(state={ez_state!r}); upstream api.energyzero.nl may be unreachable."
        )
        if require_online:
            raise E2EAssertionError(msg)
        _LOGGER.warning("  SKIP: %s", msg)
        return False

    # Reload BetonBatterij so its startup plan tick executes with EnergyZero loaded.
    client.reload_config_entry(entry_id)
    _wait_for_entities(client, ALL_EXPECTED_ENTITIES, timeout_s=30.0)
    _wait_for_diagnostics(
        client,
        entry_id,
        lambda d: (d.get("layer2a") or {}).get("day_plan_summary") is not None,
        timeout_s=30.0,
        description="plan tick completed after EnergyZero loaded",
    )

    # Flush runtime_state atomically to disk via reload and inspect forecast_cache.
    client.reload_config_entry(entry_id)
    _wait_for_entities(client, ALL_EXPECTED_ENTITIES, timeout_s=30.0)
    runtime_file = config_dir / ".storage" / const.RUNTIME_STORE_KEY
    _assert(
        condition=runtime_file.is_file(),
        message=f"Expected persisted runtime store at {runtime_file}.",
    )
    persisted_rt = json.loads(runtime_file.read_text(encoding="utf-8"))
    forecast_cache = (persisted_rt.get("data") or {}).get("forecast_cache") or {}
    epex_fetched_utc = forecast_cache.get("epex_fetched_utc")
    epex_resolution = forecast_cache.get("epex_resolution")
    epex_prices = forecast_cache.get("epex_prices_eur_kwh") or {}

    _assert(
        condition=isinstance(epex_fetched_utc, int) and epex_fetched_utc > 0,
        message=f"Expected valid epex_fetched_utc in runtime store: {forecast_cache}",
    )
    _assert(
        condition=epex_resolution in ("quarter", "hour_expanded"),
        message=f"Unexpected epex_resolution in runtime store: {epex_resolution!r}",
    )
    now_utc = int(time.time())
    future_valid = [
        float(val)
        for ts_str, val in epex_prices.items()
        if str(ts_str).isdigit()
        and int(ts_str) >= now_utc - 900
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    ]
    _assert(
        condition=len(future_valid) >= 8,
        message=(
            "Expected >= 8 valid future EPEX slots from EnergyZero, got "
            f"{len(future_valid)} (total={len(epex_prices)}, "
            f"resolution={epex_resolution!r})."
        ),
    )
    _check_ha_logs(client, config_dir)
    _LOGGER.info(
        "  PASS: Live EnergyZero fetch stored %d future EPEX slots "
        "(resolution=%s, fetched_utc=%d).",
        len(future_valid),
        epex_resolution,
        epex_fetched_utc,
    )
    return True


def _verify_cold_boot_startup_deferral(
    client: ha_client.LocalHomeAssistantClient,
    entry_id: str,
    config_dir: pathlib.Path,
    *,
    compose_service: str,
) -> None:
    """Restart Docker HA and verify cold-boot deferral until HA has started."""
    # Check pre-restart logs first because HA rotates home-assistant.log on boot.
    _check_ha_logs(client, config_dir)
    _LOGGER.info(
        "[STEP] Restarting Docker service '%s' to verify cold-boot startup "
        "deferral (EVENT_HOMEASSISTANT_STARTED)...",
        compose_service,
    )
    _restart_ha_container(compose_service)

    client.wait_until_ready(timeout_s=120.0)
    _wait_for_reauthenticated(client, timeout_s=30.0)
    _wait_for_entities(client, ALL_EXPECTED_ENTITIES, timeout_s=45.0)
    mock_house.apply_scenario(client, "cv_heating", config_dir=config_dir)

    _wait_for_diagnostics(
        client,
        entry_id,
        lambda d: (d.get("layer2a") or {}).get("day_plan_summary") is not None,
        timeout_s=45.0,
        description="post-boot initial planning tick after EVENT_HOMEASSISTANT_STARTED",
    )

    deadline = time.monotonic() + 15.0
    defer_seen = False
    started_seen = False
    while time.monotonic() < deadline:
        boot_log_lower = _read_combined_ha_log(client, config_dir).lower()
        defer_seen = _BOOT_DEFER_LOG_MARKER in boot_log_lower
        started_seen = _BOOT_START_LOG_MARKER in boot_log_lower
        if defer_seen and started_seen:
            break
        time.sleep(0.5)

    _assert(
        condition=defer_seen and started_seen,
        message=(
            "Expected cold-boot deferral debug markers in post-restart HA log "
            f"(defer_seen={defer_seen}, started_seen={started_seen})."
        ),
    )
    _check_ha_logs(client, config_dir)
    _LOGGER.info(
        "  PASS: Cold boot deferred initial planning until "
        "EVENT_HOMEASSISTANT_STARTED with zero 'is not loaded' warnings."
    )


def _verify_container_restart_persistence(
    client: ha_client.LocalHomeAssistantClient,
    entry_id: str,
    config_dir: pathlib.Path,
    *,
    expected_rows: int,
    expected_ts: int,
    compose_service: str,
) -> None:
    """Restart the Docker HA container and verify cold-boot state restoration."""
    _LOGGER.info(
        "[STEP] Restarting Docker service '%s' to verify cold-boot storage "
        "restoration...",
        compose_service,
    )
    _restart_ha_container(compose_service)

    storage_dir = config_dir / ".storage"
    ring_chunks = list(storage_dir.glob(f"{const.STORAGE_KEY_RING_PREFIX}*"))
    _assert(
        condition=bool(ring_chunks),
        message=f"Expected persisted weekly ringbuffer chunk in {storage_dir}.",
    )

    client.wait_until_ready(timeout_s=120.0)
    _wait_for_reauthenticated(client, timeout_s=30.0)
    _wait_for_entities(client, ALL_EXPECTED_ENTITIES, timeout_s=45.0)

    diag_after = client.get_diagnostics(entry_id).get("data", {})
    rb_after = diag_after.get("ringbuffer", {})
    restored_rows = int(rb_after.get("row_count") or 0)
    restored_ts = int(rb_after.get("latest_ts_utc") or 0)
    _assert(
        condition=restored_rows >= expected_rows and restored_ts >= expected_ts,
        message=f"Ringbuffer lost data across restart: before=({expected_rows}, "
        f"{expected_ts}), after=({restored_rows}, {restored_ts}).",
    )

    sw_state = client.get_state("switch.betonbatterij_auto_kalibratie")
    _assert(
        condition=sw_state is not None and sw_state.get("state") == "on",
        message=f"Auto-kalibratie switch did not restore 'on': {sw_state}",
    )
    active_state = client.get_state("switch.betonbatterij_actieve_sturing")
    _assert(
        condition=active_state is not None and active_state.get("state") == "off",
        message=(
            f"Active control switch did not restore fail-safe 'off': {active_state}"
        ),
    )
    _LOGGER.info(
        "  PASS: Cold-boot restart restored %d ringbuffer rows (ts=%d, "
        "%d chunk file(s)), auto-kalibratie, and fail-safe active_control=off.",
        restored_rows,
        restored_ts,
        len(ring_chunks),
    )


def _check_ha_logs(
    client: ha_client.LocalHomeAssistantClient, config_dir: pathlib.Path
) -> None:
    _LOGGER.info("[STEP] Scanning Home Assistant logs for BetonBatterij issues...")
    log_text = _read_combined_ha_log(client, config_dir)

    suspicious: list[str] = []
    for line in log_text.splitlines():
        lower = line.lower()
        if "betonbatterij" not in lower:
            continue
        is_hard_marker = any(
            marker in lower
            for marker in (
                " error ",
                "traceback",
                "detected blocking call",
                "exception",
                "deprecated",
            )
        )
        is_regression_warning = " warning " in lower and any(
            marker in lower
            for marker in (
                "is not loaded",
                "no price data available",
            )
        )
        if is_hard_marker or is_regression_warning:
            suspicious.append(line.strip())

    _assert(
        condition=not suspicious,
        message="Found BetonBatterij errors/warnings in HA logs:\n"
        + "\n".join(suspicious[:20]),
    )
    _LOGGER.info("  PASS: Zero BetonBatterij errors, tracebacks, or blocking calls.")


def _verify_hassfest() -> None:
    """Run official Home Assistant Hassfest in Docker; fail on errors or warnings."""
    _LOGGER.info("[STEP] Running official Home Assistant Hassfest in Docker...")
    compose_file = _LOCAL_HA_DIR / "docker-compose.yml"
    cmd = [
        "docker",
        "compose",
        "-f",
        str(compose_file),
        "--profile",
        "lint",
        "run",
        "--rm",
        "-T",
        "hassfest",
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    combined = "\n".join(
        part.strip() for part in (result.stdout, result.stderr) if part.strip()
    )
    clean = _ANSI_ESCAPE_RE.sub("", combined)
    _assert(
        condition=result.returncode == 0,
        message=f"Hassfest failed (rc={result.returncode}):\n{clean}",
    )
    issue_lines = [
        line.strip() for line in clean.splitlines() if _HASSFEST_ISSUE_RE.search(line)
    ]
    _assert(
        condition=not issue_lines,
        message="Hassfest reported warnings/errors:\n" + "\n".join(issue_lines),
    )
    _assert(
        condition=bool(_HASSFEST_ZERO_INVALID_RE.search(clean)),
        message=(
            f"Hassfest output did not confirm 'Invalid integrations: 0':\n{clean}"
        ),
    )
    _LOGGER.info("  PASS: Hassfest OK (0 errors, 0 warnings).")


def run_smoke_suite(
    base_url: str,
    *,
    config_dir: pathlib.Path,
    share_dir: pathlib.Path,
    full: bool = False,
    skip_restart: bool = False,
    skip_energyzero: bool = False,
    require_energyzero: bool = False,
    skip_hassfest: bool = False,
    compose_service: str = "homeassistant",
) -> None:
    """Run the end-to-end Docker Home Assistant test suite."""
    if not skip_hassfest:
        _verify_hassfest()
    client = ha_client.LocalHomeAssistantClient(base_url)
    _LOGGER.info("[STEP] Waiting for Home Assistant at %s...", base_url)
    client.wait_until_ready(timeout_s=120.0)
    client.ensure_authenticated(auto_onboard=True)

    _LOGGER.info("[STEP] Seeding baseline virtual house (cv_heating)...")
    mock_house.apply_scenario(client, "cv_heating", config_dir=config_dir)

    entry_id = _ensure_betonbatterij_entry(client)
    _verify_entities(client)
    _verify_options_flow(client, entry_id)
    _verify_switch_and_buttons(client, share_dir)
    _verify_layer2a_controls(client)
    _verify_diagnostics(client, entry_id)
    _verify_telemetry_snapshot_action(client)
    _exercise_scenarios(client, config_dir)
    _verify_reload_and_storage(client, entry_id, config_dir)
    if not skip_energyzero:
        _verify_energyzero_live_fetch(
            client, entry_id, config_dir, require_online=require_energyzero
        )
    if not skip_restart:
        _verify_cold_boot_startup_deferral(
            client, entry_id, config_dir, compose_service=compose_service
        )

    if full:
        created_temp_local = False
        try:
            created_temp_local = _setup_temp_local_json(client, entry_id, config_dir)
            post_rows, post_ts = _verify_real_5m_tick_and_csv(
                client, entry_id, config_dir, share_dir
            )
            if not skip_restart:
                _verify_container_restart_persistence(
                    client,
                    entry_id,
                    config_dir,
                    expected_rows=post_rows,
                    expected_ts=post_ts,
                    compose_service=compose_service,
                )
        finally:
            if created_temp_local:
                temp_file = config_dir / "betonbatterij_local.json"
                if temp_file.is_file():
                    temp_file.unlink()
                try:
                    client.wait_until_ready(timeout_s=30.0)
                    client.ensure_authenticated(auto_onboard=False)
                    client.reload_config_entry(entry_id)
                    time.sleep(1.5)
                except ha_client.HomeAssistantAPIError as cleanup_err:
                    _LOGGER.warning(
                        "Post-test reload after removing temp local JSON failed: %s",
                        cleanup_err,
                    )

    _check_ha_logs(client, config_dir)

    mode = "FULL E2E" if full else "E2E SMOKE"
    _LOGGER.info("ALL %s CHECKS PASSED!", mode)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BetonBatterij E2E smoke tests against local Docker HA."
    )
    parser.add_argument(
        "--url",
        default=ha_client.DEFAULT_BASE_URL,
        help="Local Home Assistant base URL (default: http://127.0.0.1:8123).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Also test betonbatterij_local.json loading, wait for 1 real "
            "5-minute UTC tick + populated CSV validation, and verify "
            "cold-boot ringbuffer persistence across a Docker container restart."
        ),
    )
    parser.add_argument(
        "--skip-restart",
        action="store_true",
        help=(
            "Skip Docker container restart checks (both cold-boot startup "
            "deferral and --full ringbuffer persistence)."
        ),
    )
    parser.add_argument(
        "--skip-energyzero",
        action="store_true",
        help="Skip the live built-in EnergyZero fetch check (for offline runs).",
    )
    parser.add_argument(
        "--require-energyzero",
        action="store_true",
        help="Fail instead of skipping if upstream EnergyZero API is unreachable.",
    )
    parser.add_argument(
        "--skip-hassfest",
        action="store_true",
        help="Skip the official Docker Hassfest validation check.",
    )
    parser.add_argument(
        "--compose-service",
        default="homeassistant",
        choices=("homeassistant", "homeassistant-rpi4"),
        help="Docker Compose service name to restart for cold-boot/--full checks.",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = _parse_args()
    try:
        run_smoke_suite(
            args.url,
            config_dir=_LOCAL_HA_DIR / "config",
            share_dir=_LOCAL_HA_DIR / "share",
            full=args.full,
            skip_restart=args.skip_restart,
            skip_energyzero=args.skip_energyzero,
            require_energyzero=args.require_energyzero,
            skip_hassfest=args.skip_hassfest,
            compose_service=args.compose_service,
        )
    except (E2EAssertionError, ha_client.HomeAssistantAPIError) as err:
        _LOGGER.error("E2E TEST FAILED: %s", err)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
