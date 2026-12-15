"""End-to-end pytest suite against a live Docker Home Assistant Core instance.

Excluded by default from `python -m pytest` (see `pyproject.toml`) so offline
unit tests run in seconds without Docker. Run explicitly with:

  - Official Hassfest validation only (~10-15s, no running HA container required):
      `python -m pytest -m hassfest -v`
  - Fast smoke suite (~15s, includes Hassfest unless `HA_SKIP_HASSFEST=1`):
      `python -m pytest -m e2e -v`
  - Full suite incl. 5-minute UTC tick, CSV telemetry & container restart:
      `python -m pytest -m "e2e or e2e_full" -v`
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import pathlib
import re
import subprocess
import time
from typing import Any

import pytest

from custom_components.betonbatterij import const
from custom_components.betonbatterij.ha_bridge import telemetry_export
from local_ha_test.scripts import ha_client, mock_house
from tests.e2e import conftest

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_HASSFEST_ISSUE_RE = re.compile(r"\[(WARNING|ERROR)\]")
_HASSFEST_ZERO_INVALID_RE = re.compile(r"Invalid integrations:\s*0\b")
_BOOT_DEFER_LOG_MARKER: str = (
    "deferring initial planning until home assistant has started"
)
_BOOT_START_LOG_MARKER: str = "home assistant started; scheduling initial planning tick"

# Twin telemetry & calibration entities (18 total: 13 sensors + 1 switch + 4 buttons).
EXPECTED_TWIN_SENSORS: tuple[str, ...] = (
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
EXPECTED_TWIN_SWITCHES: tuple[str, ...] = ("switch.betonbatterij_auto_kalibratie",)
EXPECTED_TWIN_BUTTONS: tuple[str, ...] = (
    "button.betonbatterij_herbereken_parameters",
    "button.betonbatterij_rollback_parameters",
    "button.betonbatterij_reset_parameters",
    "button.betonbatterij_exporteer_csv",
)

# Planning & control entities (31 total across all 8 HA platforms).
EXPECTED_CONTROL_SENSORS: tuple[str, ...] = (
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
EXPECTED_CONTROL_SWITCHES: tuple[str, ...] = (
    "switch.betonbatterij_actieve_sturing",
    "switch.betonbatterij_logees",
)
EXPECTED_CONTROL_BUTTONS: tuple[str, ...] = ("button.betonbatterij_terug_op_slim",)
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
    EXPECTED_TWIN_SENSORS
    + EXPECTED_TWIN_SWITCHES
    + EXPECTED_TWIN_BUTTONS
    + EXPECTED_CONTROL_SENSORS
    + EXPECTED_CONTROL_SWITCHES
    + EXPECTED_CONTROL_BUTTONS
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
    "sensor": len(EXPECTED_TWIN_SENSORS) + len(EXPECTED_CONTROL_SENSORS),
    "switch": len(EXPECTED_TWIN_SWITCHES) + len(EXPECTED_CONTROL_SWITCHES),
    "button": len(EXPECTED_TWIN_BUTTONS) + len(EXPECTED_CONTROL_BUTTONS),
    "climate": len(EXPECTED_CLIMATES),
    "number": len(EXPECTED_NUMBERS),
    "select": len(EXPECTED_SELECTS),
    "datetime": len(EXPECTED_DATETIMES),
    "binary_sensor": len(EXPECTED_BINARY_SENSORS),
}
EXPECTED_DEVICE_COUNT: int = 11  # 1 Hub + 1 Warmtapwater + 9 Zones


def _build_hydraulics_payload(*, wk_flow: float | None = None) -> dict[str, Any]:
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
    return {
        const.CONF_OPTIMIZATION_GOAL: str(optimization_goal),
        const.CONF_BATHROOM_BONUS_DELTA_C: float(bathroom_bonus_delta_c),
        const.CONF_SOLO_UPPER_DEFICIT_C: float(solo_upper_deficit_c),
        const.CONF_SUMMER_ENTER_C: float(summer_enter_c),
        const.CONF_SUMMER_EXIT_C: float(summer_exit_c),
        const.CONF_SUMMER_EXIT_WK_DEFICIT_C: float(summer_exit_wk_deficit_c),
    }


def _open_options_submenu(
    client: ha_client.LocalHomeAssistantClient, entry_id: str, submenu_step_id: str
) -> str:
    init = client.start_options_flow(entry_id)
    assert init.get("type") == "menu", f"Expected menu init, got: {init}"
    assert set(init.get("menu_options") or ()) == EXPECTED_OPTIONS_MENU_STEPS
    flow_id = str(init["flow_id"])
    form_resp = client.submit_options_flow(flow_id, {"next_step_id": submenu_step_id})
    assert form_resp.get("type") == "form"
    assert form_resp.get("step_id") == submenu_step_id
    return flow_id


def _ensure_energyzero_entry(
    client: ha_client.LocalHomeAssistantClient,
) -> tuple[str | None, bool]:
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
        raise AssertionError(f"Unexpected EnergyZero ConfigFlow step 1: {step1}")

    assert step2.get("type") == "create_entry", f"EnergyZero ConfigFlow failed: {step2}"
    entry_id = str((step2.get("result") or {}).get("entry_id") or "")
    if not entry_id:
        existing = client.list_config_entries(domain="energyzero")
        entry_id = str(existing[0]["entry_id"]) if existing else ""
    return (entry_id or None), True


@pytest.mark.e2e
@pytest.mark.hassfest
def test_hassfest_validation(ha_env: conftest.DockerHAEnv) -> None:
    """Official HA Hassfest reports 0 errors and 0 warnings for the integration."""
    if ha_env.skip_hassfest:
        pytest.skip("HA_SKIP_HASSFEST is set")
    cmd = [
        "docker",
        "compose",
        "-f",
        str(ha_env.compose_file),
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
    assert result.returncode == 0, f"Hassfest failed (rc={result.returncode}):\n{clean}"
    issue_lines = [
        line.strip() for line in clean.splitlines() if _HASSFEST_ISSUE_RE.search(line)
    ]
    assert not issue_lines, "Hassfest warnings/errors:\n" + "\n".join(issue_lines)
    assert _HASSFEST_ZERO_INVALID_RE.search(clean), (
        f"Hassfest output did not confirm 'Invalid integrations: 0':\n{clean}"
    )


@pytest.mark.e2e
def test_all_49_entities_registered_and_valid(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    betonbatterij_entry_id: str,
) -> None:
    """All 49 entities across 8 platforms (11 devices) register with valid defaults."""
    assert betonbatterij_entry_id
    assert len(ALL_EXPECTED_ENTITIES) == 49
    assert set(EXPECTED_PLATFORM_COUNTS) == set(const.PLATFORMS)
    assert len(const.PLATFORMS) == 8
    assert len(EXPECTED_CLIMATES) == len(const.CANONICAL_ZONE_KEYS)
    assert 2 + len(const.CANONICAL_ZONE_KEYS) == EXPECTED_DEVICE_COUNT

    states = conftest.wait_for_entities(
        ha_client_session, ALL_EXPECTED_ENTITIES, timeout_s=30.0
    )
    observed_by_platform: dict[str, int] = {}
    for eid in states:
        domain = eid.split(".", 1)[0]
        observed_by_platform[domain] = observed_by_platform.get(domain, 0) + 1
    assert observed_by_platform == EXPECTED_PLATFORM_COUNTS

    # Core twin sensors.
    cop_state = states["sensor.betonbatterij_fit_warmtepomp_cop"]
    assert cop_state["attributes"].get("unit_of_measurement") == "COP"
    assert cop_state["state"] not in ("unavailable", "unknown")

    wk_floor = states["sensor.woonkamer_geschatte_vloertemperatuur"]
    assert wk_floor["attributes"].get("unit_of_measurement") == "°C"

    # Fail-safe control & UX defaults.
    assert states["switch.betonbatterij_actieve_sturing"].get("state") == "off"
    assert states["switch.betonbatterij_logees"].get("state") == "off"
    assert states["select.betonbatterij_systeem_modus"].get("state") == "slim"
    comfort_val = float(states["number.betonbatterij_comfort_waarde"]["state"])
    assert comfort_val == pytest.approx(25.0, abs=1e-6)

    # Heartbeat populates on the first 1-minute UTC execution tick (<= 60s).
    hb_initial = states["sensor.betonbatterij_heartbeat"]
    assert hb_initial["attributes"].get("device_class") == "timestamp"
    conftest.wait_for_state(
        ha_client_session,
        "sensor.betonbatterij_heartbeat",
        lambda st: conftest.is_valid_iso_timestamp(st.get("state")),
        timeout_s=75.0,
        poll_interval_s=1.0,
        description="valid ISO-8601 UTC heartbeat timestamp",
    )

    # Day-plan summary & battery charge sensors.
    conftest.wait_for_state(
        ha_client_session,
        "sensor.betonbatterij_dagplan",
        lambda st: st.get("state") not in ("unavailable", "unknown", "", None),
        timeout_s=10.0,
        description="valid dagplan summary state",
    )
    lading_state = ha_client_session.get_state("sensor.betonbatterij_lading")
    assert lading_state is not None
    assert lading_state["attributes"].get("unit_of_measurement") == "%"
    assert lading_state.get("state") != "unavailable"
    if lading_state.get("state") != "unknown":
        assert 0.0 <= float(lading_state["state"]) <= 100.0

    # Primary zone thermostat (`climate.betonbatterij_wk`).
    def _wk_climate_ready(st: dict[str, Any]) -> bool:
        target = st.get("attributes", {}).get("temperature")
        return (
            st.get("state") == "heat"
            and isinstance(target, (int, float))
            and not isinstance(target, bool)
            and 15.0 <= float(target) <= 24.0
        )

    conftest.wait_for_state(
        ha_client_session,
        "climate.betonbatterij_wk",
        _wk_climate_ready,
        timeout_s=10.0,
        description="climate.betonbatterij_wk heat mode with valid target",
    )


@pytest.mark.e2e
def test_options_flow_validation_and_update(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    betonbatterij_entry_id: str,
) -> None:
    """4-menu OptionsFlow validates bounds, merges non-destructively, and restores."""
    try:
        flow_id = _open_options_submenu(
            ha_client_session, betonbatterij_entry_id, "hydraulics"
        )
        bad_status: int | None = None
        bad_resp: dict[str, Any] | None = None
        try:
            bad_resp = ha_client_session.submit_options_flow(
                flow_id, _build_hydraulics_payload(wk_flow=99.0)
            )
        except ha_client.HomeAssistantAPIError as err:
            bad_status = err.status_code
        if bad_status is not None:
            assert bad_status == 400
        else:
            assert bad_resp is not None
            assert bad_resp.get("type") == "form"
            assert bool(bad_resp.get("errors"))

        ok_resp = ha_client_session.submit_options_flow(
            flow_id, _build_hydraulics_payload(wk_flow=6.5)
        )
        assert ok_resp.get("type") == "create_entry"
        conftest.wait_for_diagnostics(
            ha_client_session,
            betonbatterij_entry_id,
            lambda d: (
                abs(float((d.get("flow_rates_l_min") or {}).get("wk", 0.0)) - 6.5)
                < 1e-6
            ),
            timeout_s=10.0,
            description="wk flow_rate updated to 6.5 L/min",
        )

        # Second submenu rejects inverted summer thresholds and preserves hydraulics.
        cs_flow_id = _open_options_submenu(
            ha_client_session, betonbatterij_entry_id, "comfort_and_seasons"
        )
        bad_cs = ha_client_session.submit_options_flow(
            cs_flow_id,
            _build_comfort_and_seasons_payload(summer_enter_c=15.0, summer_exit_c=16.0),
        )
        assert bad_cs.get("type") == "form"
        assert bool(bad_cs.get("errors"))

        cs_resp = ha_client_session.submit_options_flow(
            cs_flow_id, _build_comfort_and_seasons_payload(bathroom_bonus_delta_c=2.0)
        )
        assert cs_resp.get("type") == "create_entry"

        merged_diag = conftest.wait_for_diagnostics(
            ha_client_session,
            betonbatterij_entry_id,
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
        assert float(merged_diag["flow_rates_l_min"]["wk"]) == pytest.approx(
            6.5, abs=1e-6
        )
    finally:
        # Always restore defaults so a mid-test failure never poisons later tests.
        with contextlib.suppress(ha_client.HomeAssistantAPIError, AssertionError):
            restore_hyd = _open_options_submenu(
                ha_client_session, betonbatterij_entry_id, "hydraulics"
            )
            ha_client_session.submit_options_flow(
                restore_hyd,
                _build_hydraulics_payload(wk_flow=const.DEFAULT_FLOW_RATES_L_MIN["wk"]),
            )
        with contextlib.suppress(ha_client.HomeAssistantAPIError, AssertionError):
            restore_cs = _open_options_submenu(
                ha_client_session, betonbatterij_entry_id, "comfort_and_seasons"
            )
            ha_client_session.submit_options_flow(
                restore_cs,
                _build_comfort_and_seasons_payload(bathroom_bonus_delta_c=1.5),
            )

    conftest.wait_for_diagnostics(
        ha_client_session,
        betonbatterij_entry_id,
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
        description="default hydraulics and comfort_and_seasons restored",
    )


@pytest.mark.e2e
def test_auto_calibrate_switch_and_action_buttons(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    betonbatterij_entry_id: str,
    ha_env: conftest.DockerHAEnv,
) -> None:
    """Auto-calibration switch and CSV export/rollback/reset buttons work."""
    switch_id = "switch.betonbatterij_auto_kalibratie"
    try:
        ha_client_session.call_service("switch", "turn_off", {"entity_id": switch_id})
        conftest.wait_for_state(
            ha_client_session,
            switch_id,
            lambda st: st.get("state") == "off",
            timeout_s=5.0,
        )
    finally:
        with contextlib.suppress(ha_client.HomeAssistantAPIError):
            ha_client_session.call_service(
                "switch", "turn_on", {"entity_id": switch_id}
            )
    conftest.wait_for_state(
        ha_client_session, switch_id, lambda st: st.get("state") == "on", timeout_s=5.0
    )

    export_dir = ha_env.share_dir / "betonbatterij_export"
    csv_file = export_dir / "telemetry_5m.csv"
    json_file = export_dir / "fit_report.json"
    for old_file in (csv_file, json_file):
        if old_file.is_file():
            old_file.unlink()

    ha_client_session.call_service(
        "button", "press", {"entity_id": "button.betonbatterij_exporteer_csv"}
    )
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline and not (
        csv_file.is_file() and json_file.is_file()
    ):
        time.sleep(0.25)
    assert csv_file.is_file(), f"Expected CSV export in {export_dir}"
    assert json_file.is_file(), f"Expected JSON export in {export_dir}"
    with csv_file.open("r", encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh), [])
    assert "ts_utc" in header
    assert "flags" in header
    report_data = json.loads(json_file.read_text(encoding="utf-8"))
    assert isinstance(report_data, dict)
    assert bool(report_data)

    # Verify rollback & reset buttons record press timestamps and log reset history.
    diag_before = ha_client_session.get_diagnostics(betonbatterij_entry_id)
    history_before = int(
        diag_before.get("data", diag_before).get("calibration_history_count", 0)
    )
    for btn_id in (
        "button.betonbatterij_rollback_parameters",
        "button.betonbatterij_reset_parameters",
    ):
        ha_client_session.call_service("button", "press", {"entity_id": btn_id})
        conftest.wait_for_state(
            ha_client_session,
            btn_id,
            lambda st: conftest.is_valid_iso_timestamp(st.get("state")),
            timeout_s=5.0,
            description=f"{btn_id} press timestamp recorded",
        )
    diag = ha_client_session.get_diagnostics(betonbatterij_entry_id)
    assert (
        int(diag.get("data", diag).get("calibration_history_count", 0))
        >= history_before + 1
    )


@pytest.mark.e2e
@pytest.mark.usefixtures("betonbatterij_entry_id")
def test_control_switches_overrides_select_and_slider(
    ha_client_session: ha_client.LocalHomeAssistantClient,
) -> None:
    """Active Control switch, climate overrides, reset button, select & slider work."""
    active_ctrl_id = "switch.betonbatterij_actieve_sturing"
    status_id = "sensor.betonbatterij_status"

    def _status_matches(st: dict[str, Any], *, expected_active: bool) -> bool:
        state_txt = str(st.get("state", ""))
        exec_details = st.get("attributes", {}).get("execution_details")
        if not isinstance(exec_details, dict):
            return False
        if exec_details.get("active_control") is not expected_active:
            return False
        if expected_active:
            return (
                bool(state_txt)
                and state_txt not in ("unknown", "unavailable")
                and not state_txt.startswith("[Sturing uit] ")
            )
        return state_txt.startswith("[Sturing uit] ")

    active_ctrl = ha_client_session.get_state(active_ctrl_id)
    assert active_ctrl is not None
    assert active_ctrl.get("state") == "off"
    conftest.wait_for_state(
        ha_client_session,
        status_id,
        lambda st: _status_matches(st, expected_active=False),
        timeout_s=5.0,
        description="status paused prefix & active_control=False",
    )

    wk_climate_id = "climate.betonbatterij_wk"
    override_bin_id = "binary_sensor.betonbatterij_override_actief"
    mode_id = "select.betonbatterij_systeem_modus"
    comfort_id = "number.betonbatterij_comfort_waarde"
    completed = False
    try:
        ha_client_session.call_service(
            "switch", "turn_on", {"entity_id": active_ctrl_id}
        )
        conftest.wait_for_state(
            ha_client_session, active_ctrl_id, lambda st: st.get("state") == "on"
        )
        conftest.wait_for_state(
            ha_client_session,
            status_id,
            lambda st: _status_matches(st, expected_active=True),
            timeout_s=5.0,
            description="status drops paused prefix & active_control=True",
        )

        ha_client_session.call_service(
            "switch", "turn_off", {"entity_id": active_ctrl_id}
        )
        conftest.wait_for_state(
            ha_client_session, active_ctrl_id, lambda st: st.get("state") == "off"
        )
        conftest.wait_for_state(
            ha_client_session,
            status_id,
            lambda st: _status_matches(st, expected_active=False),
            timeout_s=5.0,
            description="status restores paused prefix & active_control=False",
        )

        # Manual climate override -> override_actief turns ON, button clears it.
        ha_client_session.call_service(
            "climate",
            "set_temperature",
            {"entity_id": wk_climate_id, "temperature": 21.5},
        )
        conftest.wait_for_state(
            ha_client_session, override_bin_id, lambda st: st.get("state") == "on"
        )
        conftest.wait_for_state(
            ha_client_session,
            wk_climate_id,
            lambda st: (
                st.get("attributes", {}).get("override_active") is True
                and abs(float(st.get("attributes", {}).get("temperature", -1.0)) - 21.5)
                < 1e-6
            ),
            timeout_s=8.0,
            description="wk climate override_active=True & temperature=21.5",
        )

        ha_client_session.call_service(
            "button", "press", {"entity_id": "button.betonbatterij_terug_op_slim"}
        )
        conftest.wait_for_state(
            ha_client_session, override_bin_id, lambda st: st.get("state") == "off"
        )
        conftest.wait_for_state(
            ha_client_session,
            wk_climate_id,
            lambda st: st.get("attributes", {}).get("override_active") is False,
        )

        # System mode select (`slim` -> `afwezig` -> `slim`).
        for target_mode in ("afwezig", "slim"):
            ha_client_session.call_service(
                "select",
                "select_option",
                {"entity_id": mode_id, "option": target_mode},
            )

            def _matches_mode(st: dict[str, Any], expected: str = target_mode) -> bool:
                return st.get("state") == expected

            conftest.wait_for_state(ha_client_session, mode_id, _matches_mode)

        # Comfort-value slider (`25` -> `35` -> `25`).
        for target_val in (35.0, 25.0):
            ha_client_session.call_service(
                "number",
                "set_value",
                {"entity_id": comfort_id, "value": int(target_val)},
            )

            def _matches_val(st: dict[str, Any], expected: float = target_val) -> bool:
                return abs(float(st.get("state", "nan")) - expected) < 1e-6

            conftest.wait_for_state(ha_client_session, comfort_id, _matches_val)
        completed = True
    finally:
        if not completed:
            for domain, service, payload in (
                ("switch", "turn_off", {"entity_id": active_ctrl_id}),
                (
                    "button",
                    "press",
                    {"entity_id": "button.betonbatterij_terug_op_slim"},
                ),
                ("select", "select_option", {"entity_id": mode_id, "option": "slim"}),
                ("number", "set_value", {"entity_id": comfort_id, "value": 25}),
            ):
                with contextlib.suppress(ha_client.HomeAssistantAPIError):
                    ha_client_session.call_service(domain, service, payload)


@pytest.mark.e2e
def test_diagnostics_payload_structure(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    betonbatterij_entry_id: str,
) -> None:
    """Diagnostics endpoint returns complete, redacted twin and control state."""
    diag = ha_client_session.get_diagnostics(betonbatterij_entry_id)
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
        assert key in data, f"Missing '{key}' in diagnostics payload"
    assert "wk" in data["zones"]
    assert "kantoor" in data["zones"]
    assert data["ringbuffer"].get("storage_backend") == "sqlite"
    assert data["ringbuffer"].get("db_filename") == const.TELEMETRY_DB_FILENAME

    ctrl_diag = data["layer2a"]
    assert isinstance(ctrl_diag, dict)
    assert ctrl_diag.get("active_control") is False
    assert "dry_run" not in ctrl_diag
    assert ctrl_diag.get("system_mode") in ("slim", "afwezig", "zomer")
    assert ctrl_diag.get("primary_activity") == "idle"
    assert ctrl_diag.get("secondary_activity") == "idle"
    assert isinstance(ctrl_diag.get("kpi"), dict)


@pytest.mark.e2e
@pytest.mark.usefixtures("betonbatterij_entry_id")
def test_telemetry_snapshot_action(
    ha_client_session: ha_client.LocalHomeAssistantClient,
) -> None:
    """`get_telemetry_snapshot` returns decodable SupportsResponse.ONLY data."""
    all_services = ha_client_session.list_services()
    domain_entry = next(
        (item for item in all_services if item.get("domain") == const.DOMAIN), None
    )
    assert domain_entry is not None
    action_meta = domain_entry.get("services", {}).get("get_telemetry_snapshot")
    assert isinstance(action_meta, dict)
    assert action_meta.get("response") == {"optional": False}
    fields = action_meta.get("fields", {})
    for field_name in ("days", "include_lts", "include_episode_bank"):
        assert field_name in fields

    # SupportsResponse.ONLY rejects calls without `?return_response` (HTTP 400).
    with pytest.raises(ha_client.HomeAssistantAPIError) as exc_no_resp:
        ha_client_session.call_service(
            const.DOMAIN, "get_telemetry_snapshot", {}, return_response=False
        )
    assert exc_no_resp.value.status_code == 400

    # Out-of-range `days` rejected by schema (HTTP 400).
    with pytest.raises(ha_client.HomeAssistantAPIError) as exc_bad_days:
        ha_client_session.call_service(
            const.DOMAIN,
            "get_telemetry_snapshot",
            {"days": 999},
            return_response=True,
        )
    assert exc_bad_days.value.status_code == 400

    # Default call returns a decodable 60-column snapshot.
    raw_resp = ha_client_session.call_service(
        const.DOMAIN, "get_telemetry_snapshot", {}, return_response=True
    )
    payload = (
        raw_resp.get("service_response", raw_resp)
        if isinstance(raw_resp, dict)
        else raw_resp
    )
    assert isinstance(payload, dict)
    decoded = telemetry_export.decode_telemetry_snapshot(payload)
    assert decoded["integration_version"] == const.VERSION
    assert set(decoded["columns"].keys()) == set(const.RINGBUFFER_ALL_COLS)
    assert "wk" in decoded["flow_rates_l_min"]
    assert "params_wk" in decoded["engine_state"]
    assert isinstance(decoded["episode_bank"], dict)

    # Filtered call omits episode_bank and propagates filters accurately.
    raw_filtered = ha_client_session.call_service(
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
    assert dec_filtered["episode_bank"] is None
    assert dec_filtered["filters"] == {
        "days": 7,
        "include_lts": False,
        "include_episode_bank": False,
    }


@pytest.mark.e2e
@pytest.mark.usefixtures("betonbatterij_entry_id")
def test_all_virtual_house_scenarios_ingested(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    ha_env: conftest.DockerHAEnv,
) -> None:
    """All 9 virtual house scenarios apply cleanly with zero BetonBatterij errors."""
    entities, room_sensors = mock_house.load_effective_house_config(ha_env.config_dir)
    # Ordered so every unique scenario runs once and ends on steady `cv_heating`.
    scenario_checks: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
        (
            "idle",
            (
                (entities.wp_z1_climate, "off"),
                (entities.pump_secondary_switch, "off"),
            ),
        ),
        (
            "dhw_tank",
            (
                (entities.wp_threeway_valve, "Tank"),
                (entities.wp_force_dhw_switch, "on"),
            ),
        ),
        (
            "defrost",
            (
                (entities.wp_defrosting, "on"),
                (entities.wp_threeway_valve, "Room"),
            ),
        ),
        (
            "buffer_harvest",
            (
                (entities.wp_z1_climate, "off"),
                (entities.pump_secondary_switch, "on"),
                (entities.valve_bg, "on"),
            ),
        ),
        (
            "ac_kantoor_heat",
            (
                (entities.ac_kantoor_climate, "heat"),
                (entities.ac_kantoor_occupancy, "on"),
            ),
        ),
        (
            "solar_day",
            (
                (entities.weather_entity, "sunny"),
                (entities.pv_power_w, "3600.0"),
            ),
        ),
        (
            "summer_cooling",
            (
                (entities.wp_operating_mode, "Cool"),
                (entities.wp_z1_cooling_climate, "cool"),
                (entities.screen_small_cover, "closed"),
            ),
        ),
        (
            "sensor_stale",
            (
                (room_sensors["wk"].temp_entity_id, "unavailable"),
                (entities.epex_price_eur_kwh, "unavailable"),
                (entities.weather_entity, "unavailable"),
            ),
        ),
        (
            "cv_heating",
            (
                (entities.wp_z1_climate, "heat"),
                (entities.pump_secondary_switch, "on"),
                (entities.valve_bg, "on"),
            ),
        ),
    )
    scenario_order = tuple(name for name, _ in scenario_checks)
    assert len(scenario_order) == len(mock_house.SCENARIO_NAMES)
    assert set(scenario_order) == set(mock_house.SCENARIO_NAMES)

    restored_cv = False
    try:
        for scenario, checks in scenario_checks:
            updated = mock_house.apply_scenario(
                ha_client_session, scenario, config_dir=ha_env.config_dir
            )
            assert updated > 0
            for entity_id, expected_state in checks:
                state = ha_client_session.get_state(entity_id)
                assert state is not None, f"{scenario}: missing state for {entity_id}"
                assert state.get("state") == expected_state, (
                    f"{scenario}: expected {entity_id}={expected_state!r}, "
                    f"got {state.get('state')!r}"
                )
            time.sleep(0.25)
        restored_cv = True
    finally:
        if not restored_cv:
            with contextlib.suppress(ha_client.HomeAssistantAPIError):
                mock_house.apply_scenario(
                    ha_client_session, "cv_heating", config_dir=ha_env.config_dir
                )

    conftest.assert_clean_ha_logs(ha_client_session, ha_env.config_dir)


@pytest.mark.e2e
def test_config_entry_reload_and_storage_persistence(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    betonbatterij_entry_id: str,
    ha_env: conftest.DockerHAEnv,
) -> None:
    """In-place reload flushes twin state and control runtime_state stores cleanly."""
    conftest.wait_for_diagnostics(
        ha_client_session,
        betonbatterij_entry_id,
        lambda d: (d.get("layer2a") or {}).get("day_plan_summary") is not None,
        timeout_s=15.0,
        description="initial plan tick staged runtime persistence",
    )
    ha_client_session.reload_config_entry(betonbatterij_entry_id)
    reloaded = conftest.wait_for_entities(
        ha_client_session, ALL_EXPECTED_ENTITIES, timeout_s=30.0
    )
    assert reloaded["switch.betonbatterij_actieve_sturing"].get("state") == "off"

    storage_dir = ha_env.config_dir / ".storage"
    state_file = storage_dir / const.STORAGE_KEY_STATE
    runtime_file = storage_dir / const.RUNTIME_STORE_KEY
    db_file = ha_env.config_dir / const.TELEMETRY_DB_FILENAME
    assert state_file.is_file(), f"Missing persisted state file {state_file}"
    assert runtime_file.is_file(), f"Missing persisted runtime store {runtime_file}"
    assert db_file.is_file(), f"Missing persisted SQLite telemetry DB {db_file}"

    persisted_rt = json.loads(runtime_file.read_text(encoding="utf-8"))
    assert (persisted_rt.get("data") or {}).get("active_control") is False


@pytest.mark.e2e
def test_energyzero_live_fetch_populates_epex_cache(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    betonbatterij_entry_id: str,
    ha_env: conftest.DockerHAEnv,
) -> None:
    """Built-in EnergyZero integration feeds valid future EPEX prices into cache."""
    if ha_env.skip_energyzero:
        pytest.skip("HA_SKIP_ENERGYZERO_E2E is set")

    ez_entry_id, created_ez = _ensure_energyzero_entry(ha_client_session)
    assert ez_entry_id, "Failed to obtain built-in EnergyZero config entry_id"

    try:
        deadline = time.monotonic() + 15.0
        ez_state = ""
        while time.monotonic() < deadline:
            entries = ha_client_session.list_config_entries(domain="energyzero")
            match = next(
                (item for item in entries if item.get("entry_id") == ez_entry_id), None
            )
            ez_state = str((match or {}).get("state", "")).lower()
            if ez_state == "loaded":
                break
            time.sleep(0.5)

        if ez_state != "loaded":
            msg = (
                "Built-in EnergyZero config entry did not reach 'loaded' "
                f"(state={ez_state!r}); upstream api.energyzero.nl may be unreachable."
            )
            if ha_env.require_energyzero:
                pytest.fail(msg)
            pytest.skip(msg)

        ha_client_session.reload_config_entry(betonbatterij_entry_id)
        conftest.wait_for_entities(
            ha_client_session, ALL_EXPECTED_ENTITIES, timeout_s=30.0
        )
        conftest.wait_for_diagnostics(
            ha_client_session,
            betonbatterij_entry_id,
            lambda d: (d.get("layer2a") or {}).get("day_plan_summary") is not None,
            timeout_s=30.0,
            description="plan tick completed after EnergyZero loaded",
        )

        # Flush runtime_state atomically to disk via reload and inspect forecast_cache.
        ha_client_session.reload_config_entry(betonbatterij_entry_id)
        conftest.wait_for_entities(
            ha_client_session, ALL_EXPECTED_ENTITIES, timeout_s=30.0
        )
        runtime_file = ha_env.config_dir / ".storage" / const.RUNTIME_STORE_KEY
        assert runtime_file.is_file()
        persisted_rt = json.loads(runtime_file.read_text(encoding="utf-8"))
        forecast_cache = (persisted_rt.get("data") or {}).get("forecast_cache") or {}
        epex_fetched_utc = forecast_cache.get("epex_fetched_utc")
        epex_resolution = forecast_cache.get("epex_resolution")
        epex_prices = forecast_cache.get("epex_prices_eur_kwh") or {}

        assert isinstance(epex_fetched_utc, int)
        assert epex_fetched_utc > 0
        assert epex_resolution in ("quarter", "hour_expanded")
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
        assert len(future_valid) >= 8, (
            f"Expected >= 8 valid future EPEX slots, got {len(future_valid)} "
            f"(total={len(epex_prices)}, resolution={epex_resolution!r})"
        )
        conftest.assert_clean_ha_logs(ha_client_session, ha_env.config_dir)
    finally:
        if created_ez:
            with contextlib.suppress(ha_client.HomeAssistantAPIError):
                ha_client_session.delete_config_entry(ez_entry_id)


@pytest.mark.e2e
def test_cold_boot_defers_planning_until_ha_started(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    betonbatterij_entry_id: str,
    ha_env: conftest.DockerHAEnv,
) -> None:
    """Cold container restart defers initial planning until HA startup completes."""
    if ha_env.skip_restart:
        pytest.skip("HA_SKIP_RESTART is set")

    conftest.assert_clean_ha_logs(ha_client_session, ha_env.config_dir)
    conftest.restart_ha_container(ha_env.compose_file, ha_env.compose_service)

    ha_client_session.wait_until_ready(timeout_s=120.0)
    conftest.wait_for_reauthenticated(ha_client_session, timeout_s=30.0)
    conftest.wait_for_entities(ha_client_session, ALL_EXPECTED_ENTITIES, timeout_s=45.0)
    mock_house.apply_scenario(
        ha_client_session, "cv_heating", config_dir=ha_env.config_dir
    )
    conftest.wait_for_diagnostics(
        ha_client_session,
        betonbatterij_entry_id,
        lambda d: (d.get("layer2a") or {}).get("day_plan_summary") is not None,
        timeout_s=45.0,
        description="post-boot initial planning tick completed",
    )
    conftest.wait_for_state(
        ha_client_session,
        "sensor.betonbatterij_dagplan",
        lambda st: st.get("state") not in ("unavailable", "unknown", "", None),
        timeout_s=15.0,
        description="post-boot dagplan summary published",
    )

    deadline = time.monotonic() + 15.0
    defer_idx = -1
    started_idx = -1
    while time.monotonic() < deadline:
        boot_log_lower = conftest.read_combined_ha_log(
            ha_client_session, ha_env.config_dir
        ).lower()
        defer_idx = boot_log_lower.find(_BOOT_DEFER_LOG_MARKER)
        started_idx = boot_log_lower.find(_BOOT_START_LOG_MARKER)
        if defer_idx >= 0 and started_idx > defer_idx:
            break
        time.sleep(0.5)

    assert defer_idx >= 0, (
        "Expected cold-boot deferral log marker in post-restart HA log: "
        f"{_BOOT_DEFER_LOG_MARKER!r}"
    )
    assert started_idx > defer_idx, (
        "Expected startup scheduling marker after deferral marker in post-restart "
        f"HA log (defer_idx={defer_idx}, started_idx={started_idx})."
    )
    conftest.assert_clean_ha_logs(ha_client_session, ha_env.config_dir)


@pytest.mark.e2e
@pytest.mark.usefixtures("betonbatterij_entry_id")
def test_zero_errors_or_blocking_calls_in_ha_logs(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    ha_env: conftest.DockerHAEnv,
) -> None:
    """HA logs contain zero BetonBatterij errors, tracebacks, or blocking calls."""
    conftest.assert_clean_ha_logs(ha_client_session, ha_env.config_dir)


@pytest.mark.e2e_full
def test_full_local_json_real_5m_tick_csv_and_restart_persistence(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    betonbatterij_entry_id: str,
    ha_env: conftest.DockerHAEnv,
    temp_local_json: pathlib.Path,
) -> None:
    """Verify local JSON override, 1 real 5m tick + CSV row, and cold restart."""
    assert temp_local_json.is_file()
    diag_before = ha_client_session.get_diagnostics(betonbatterij_entry_id).get(
        "data", {}
    )
    assert bool(diag_before.get("local_config_loaded"))
    rb_before = diag_before.get("ringbuffer", {})
    before_ts = int(rb_before.get("latest_ts_utc") or 0)

    mock_house.apply_scenario(
        ha_client_session, "cv_heating", config_dir=ha_env.config_dir
    )
    remaining_s = 300 - (int(time.time()) % 300)
    post_diag = conftest.wait_for_diagnostics(
        ha_client_session,
        betonbatterij_entry_id,
        lambda d: (
            int((d.get("ringbuffer") or {}).get("latest_ts_utc") or 0) > before_ts
            and int((d.get("ringbuffer") or {}).get("row_count") or 0) >= 1
        ),
        timeout_s=remaining_s + 45.0,
        poll_interval_s=3.0,
        description="5-minute UTC tick recorded in ringbuffer",
    )
    post_rows = int(post_diag["ringbuffer"]["row_count"])
    post_ts = int(post_diag["ringbuffer"]["latest_ts_utc"])

    export_dir = ha_env.share_dir / "betonbatterij_export"
    csv_file = export_dir / "telemetry_5m.csv"
    if csv_file.is_file():
        csv_file.unlink()
    ha_client_session.call_service(
        "button", "press", {"entity_id": "button.betonbatterij_exporteer_csv"}
    )
    csv_deadline = time.monotonic() + 15.0
    while time.monotonic() < csv_deadline and not csv_file.is_file():
        time.sleep(0.25)
    assert csv_file.is_file(), f"Exported CSV missing at {csv_file}"

    with csv_file.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 1
    latest = rows[-1]
    flags_val = int(float(latest["flags"]))
    assert int(float(latest["ts_utc"])) == post_ts
    assert bool(flags_val & const.FLAG_VALID_WK)
    assert bool(flags_val & const.FLAG_PUMP_SEC_ON)
    assert float(latest["v_wind_ms"]) == pytest.approx(4.0, abs=0.05)
    assert float(latest["t_air_wk_c"]) == pytest.approx(20.4, abs=0.15)
    t_floor_wk = float(latest["t_floor_wk_c"])
    assert math.isfinite(t_floor_wk)
    assert 15.0 < t_floor_wk < 35.0
    assert float(latest["f_comp_hz"]) == pytest.approx(24.0, abs=1.0)
    assert float(latest["p_wp_raw_el_w"]) == pytest.approx(800.0, abs=50.0)

    if not ha_env.skip_restart:
        conftest.restart_ha_container(ha_env.compose_file, ha_env.compose_service)
        db_file = ha_env.config_dir / const.TELEMETRY_DB_FILENAME
        assert db_file.is_file(), f"Missing persisted SQLite telemetry DB at {db_file}"

        ha_client_session.wait_until_ready(timeout_s=120.0)
        conftest.wait_for_reauthenticated(ha_client_session, timeout_s=30.0)
        conftest.wait_for_entities(
            ha_client_session, ALL_EXPECTED_ENTITIES, timeout_s=45.0
        )

        rb_after = (
            ha_client_session.get_diagnostics(betonbatterij_entry_id)
            .get("data", {})
            .get("ringbuffer", {})
        )
        assert rb_after.get("storage_backend") == "sqlite"
        assert int(rb_after.get("row_count") or 0) >= post_rows
        assert int(rb_after.get("latest_ts_utc") or 0) >= post_ts

        sw_state = ha_client_session.get_state("switch.betonbatterij_auto_kalibratie")
        assert sw_state is not None
        assert sw_state.get("state") == "on"
        active_state = ha_client_session.get_state(
            "switch.betonbatterij_actieve_sturing"
        )
        assert active_state is not None
        assert active_state.get("state") == "off"

    conftest.assert_clean_ha_logs(ha_client_session, ha_env.config_dir)
