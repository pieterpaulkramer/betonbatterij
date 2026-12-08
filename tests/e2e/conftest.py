"""Shared pytest fixtures and polling helpers for Docker Home Assistant E2E tests.

Environment overrides (all optional):
  - `HA_BASE_URL`: Base URL of the local Docker HA instance
    (default: `http://127.0.0.1:8123`).
  - `HA_CONFIG_DIR`: Path to the bind-mounted HA `/config` directory
    (default: `local_ha_test/config`).
  - `HA_SHARE_DIR`: Path to the bind-mounted HA `/share` directory
    (default: `local_ha_test/share`).
  - `HA_COMPOSE_SERVICE`: Docker Compose service name for restart checks
    (default: `homeassistant`).
  - `HA_SKIP_RESTART`: Set to `1` to skip Docker container restart checks in
    `e2e` (cold-boot startup) and `e2e_full` (persistence) tests.
  - `HA_SKIP_ENERGYZERO_E2E`: Set to `1` to skip the live built-in EnergyZero
    fetch check (e.g. when running completely offline).
  - `HA_REQUIRE_ENERGYZERO_E2E`: Set to `1` to fail (instead of skip) if the
    upstream EnergyZero API is unreachable during the live EnergyZero check.
  - `HA_SKIP_HASSFEST`: Set to `1` to skip the Docker Hassfest validation check
    (used in CI `e2e-docker-ha` because the dedicated `hassfest` job runs it).
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import os
import pathlib
import subprocess
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from custom_components.betonbatterij import const
from local_ha_test.scripts import ha_client, mock_house

_LOGGER = logging.getLogger(__name__)
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_LOCAL_HA_DIR = _REPO_ROOT / "local_ha_test"


@dataclasses.dataclass(frozen=True)
class DockerHAEnv:
    """Resolved paths and connection settings for the local Docker HA instance."""

    base_url: str
    config_dir: pathlib.Path
    share_dir: pathlib.Path
    compose_file: pathlib.Path
    compose_service: str
    skip_restart: bool
    skip_energyzero: bool
    require_energyzero: bool
    skip_hassfest: bool


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def is_valid_iso_timestamp(state_val: Any) -> bool:
    """Return True if `state_val` is a timezone-aware ISO-8601 timestamp."""
    if not isinstance(state_val, str) or state_val in ("", "unknown", "unavailable"):
        return False
    try:
        parsed = datetime.datetime.fromisoformat(state_val)
    except ValueError:
        return False
    return parsed.tzinfo is not None


def wait_for_entities(
    client: ha_client.LocalHomeAssistantClient,
    entity_ids: tuple[str, ...],
    *,
    timeout_s: float = 30.0,
) -> dict[str, dict[str, Any]]:
    """Poll HA until every entity in `entity_ids` is registered."""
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
    raise AssertionError(
        f"Timed out waiting for BetonBatterij entities: {', '.join(missing)}"
        f"{err_detail}"
    )


def wait_for_state(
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
    raise AssertionError(
        f"Timed out waiting for {entity_id}{detail}; last state={last_state}"
    )


def wait_for_diagnostics(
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
    raise AssertionError(
        f"Timed out waiting for diagnostics{detail}; last keys="
        f"{sorted(last_data.keys())}{err_detail}"
    )


def restart_ha_container(compose_file: pathlib.Path, compose_service: str) -> None:
    """Restart the configured local Docker Compose Home Assistant service."""
    cmd = ["docker", "compose", "-f", str(compose_file)]
    if compose_service == "homeassistant-rpi4":
        cmd.extend(["--profile", "rpi4"])
    cmd.extend(["restart", compose_service])

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, (
        f"Docker restart failed (rc={result.returncode}): {result.stderr}"
    )


def wait_for_reauthenticated(
    client: ha_client.LocalHomeAssistantClient, *, timeout_s: float = 30.0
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
    raise AssertionError(
        f"Home Assistant API did not accept auth after restart: {last_err}"
    )


def read_combined_ha_log(
    client: ha_client.LocalHomeAssistantClient, config_dir: pathlib.Path
) -> str:
    """Read HA logs from both `/api/error_log` and `home-assistant.log`."""
    log_text = client.get_error_log()
    log_file = config_dir / "home-assistant.log"
    if log_file.is_file():
        try:
            file_log = log_file.read_text(encoding="utf-8", errors="replace")
            log_text = f"{log_text}\n{file_log}"
        except OSError as err:
            _LOGGER.debug("Skipping direct log file read (%s): %s", log_file, err)
    return log_text


def assert_clean_ha_logs(
    client: ha_client.LocalHomeAssistantClient, config_dir: pathlib.Path
) -> None:
    """Assert HA logs contain zero BetonBatterij errors, tracebacks, or blocks."""
    log_text = read_combined_ha_log(client, config_dir)

    suspicious: list[str] = []
    for line in log_text.splitlines():
        lower = line.lower()
        if "betonbatterij" not in lower:
            continue
        is_hard = any(
            marker in lower
            for marker in (
                " error ",
                "traceback",
                "detected blocking call",
                "exception",
                "deprecated",
            )
        )
        is_regression_warn = " warning " in lower and any(
            marker in lower for marker in ("is not loaded", "no price data available")
        )
        if is_hard or is_regression_warn:
            suspicious.append(line.strip())

    assert not suspicious, "Found BetonBatterij errors/warnings in HA logs:\n" + (
        "\n".join(suspicious[:20])
    )


@pytest.fixture(scope="session")
def ha_env() -> DockerHAEnv:
    """Return resolved paths and URL for the running Docker HA test target."""
    return DockerHAEnv(
        base_url=os.environ.get("HA_BASE_URL", ha_client.DEFAULT_BASE_URL),
        config_dir=pathlib.Path(
            os.environ.get("HA_CONFIG_DIR", str(_LOCAL_HA_DIR / "config"))
        ),
        share_dir=pathlib.Path(
            os.environ.get("HA_SHARE_DIR", str(_LOCAL_HA_DIR / "share"))
        ),
        compose_file=_LOCAL_HA_DIR / "docker-compose.yml",
        compose_service=os.environ.get("HA_COMPOSE_SERVICE", "homeassistant"),
        skip_restart=_env_flag("HA_SKIP_RESTART"),
        skip_energyzero=_env_flag("HA_SKIP_ENERGYZERO_E2E"),
        require_energyzero=_env_flag("HA_REQUIRE_ENERGYZERO_E2E"),
        skip_hassfest=_env_flag("HA_SKIP_HASSFEST"),
    )


@pytest.fixture(scope="session")
def ha_client_session(ha_env: DockerHAEnv) -> ha_client.LocalHomeAssistantClient:
    """Connect to local Docker HA, auto-onboard if fresh, and seed baseline."""
    client = ha_client.LocalHomeAssistantClient(ha_env.base_url)
    client.wait_until_ready(timeout_s=120.0)
    client.ensure_authenticated(auto_onboard=True)
    mock_house.apply_scenario(client, "cv_heating", config_dir=ha_env.config_dir)
    return client


@pytest.fixture(scope="session")
def betonbatterij_entry_id(
    ha_client_session: ha_client.LocalHomeAssistantClient,
) -> str:
    """Ensure the BetonBatterij config entry exists (testing 1-click ConfigFlow)."""
    existing = ha_client_session.list_config_entries(domain=const.DOMAIN)
    if existing:
        entry_id = str(existing[0]["entry_id"])
        ha_client_session.reload_config_entry(entry_id)
        return entry_id

    step1 = ha_client_session.start_config_flow(const.DOMAIN)
    assert step1.get("type") == "form", f"Unexpected ConfigFlow step 1: {step1}"
    assert step1.get("step_id") == "user", f"Unexpected ConfigFlow step 1: {step1}"
    step2 = ha_client_session.submit_config_flow(str(step1["flow_id"]), {})
    assert step2.get("type") == "create_entry", (
        f"ConfigFlow failed to create entry: {step2}"
    )
    result = step2.get("result") or {}
    entry_id = str(result.get("entry_id") or "")
    assert entry_id, f"Missing entry_id in ConfigFlow result: {step2}"

    dup = ha_client_session.start_config_flow(const.DOMAIN)
    assert dup.get("type") == "abort", f"Expected duplicate ConfigFlow abort: {dup}"
    return entry_id


@pytest.fixture
def temp_local_json(
    ha_client_session: ha_client.LocalHomeAssistantClient,
    betonbatterij_entry_id: str,
    ha_env: DockerHAEnv,
) -> Iterator[pathlib.Path]:
    """Ensure a temporary `betonbatterij_local.json` is loaded and cleaned up."""
    local_json = ha_env.config_dir / "betonbatterij_local.json"
    created_temp = False
    if not local_json.is_file():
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
        ha_client_session.reload_config_entry(betonbatterij_entry_id)
        wait_for_diagnostics(
            ha_client_session,
            betonbatterij_entry_id,
            lambda d: bool(d.get("local_config_loaded")),
            timeout_s=30.0,
            description="local_config_loaded=True after reload",
        )
    try:
        yield local_json
    finally:
        if created_temp:
            if local_json.is_file():
                local_json.unlink()
            ha_client_session.wait_until_ready(timeout_s=30.0)
            wait_for_reauthenticated(ha_client_session, timeout_s=30.0)
            ha_client_session.reload_config_entry(betonbatterij_entry_id)
            wait_for_diagnostics(
                ha_client_session,
                betonbatterij_entry_id,
                lambda d: not bool(d.get("local_config_loaded")),
                timeout_s=30.0,
                description="local_config_loaded=False after cleanup reload",
            )
