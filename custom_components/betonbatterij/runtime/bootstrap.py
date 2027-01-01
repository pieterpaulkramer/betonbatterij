"""Async composition root for `BetonBatterijCoordinator`.

Runs all fallible startup I/O (ZoneInfo warmup, local JSON config, Layer-1
stores + off-loop `DigitalTwinEngine.from_state_dict`, runtime control store,
and warm-boot live telemetry bundle) before registering the hub device,
constructing `BetonBatterijCoordinator`, or starting any accumulator, timers,
listeners, or background tasks.

Strictly excludes `coordinator.py` (and `snapshot`/`status_formatting`) from
its imports so `runtime/` remains an acyclic DAG.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.util import dt as dt_util

from .. import const, house_config
from ..domain import primitives, state_codec, time_utils
from ..domain.control_contracts import RuntimePersistenceState, UserPlannerOptions
from ..domain.physics import building
from ..domain.twin import engine as twin_engine
from ..telemetry.telemetry_db import TelemetryStorageError
from . import (
    clock,
    execution_runner,
    ha_reader,
    maintenance,
    persistence,
    planning_runner,
    twin_runtime,
    watchdog,
)

_LOGGER = logging.getLogger(__name__)

__all__ = [
    "CoordinatorDeps",
    "async_build_coordinator_deps",
    "extract_flow_rates_from_options",
    "extract_jeroen_api_key",
]


@dataclass(frozen=True, slots=True)
class CoordinatorDeps:
    """Pre-built dependencies injected into `BetonBatterijCoordinator`."""

    tz_name: str
    planner_options: UserPlannerOptions
    local_config_loaded: bool
    twin: twin_runtime.TwinRuntime
    runtime_store: persistence.RuntimeStateStore
    runtime_state: RuntimePersistenceState
    planner: planning_runner.PlanningRunner
    executor: execution_runner.ExecutionRunner
    maintenance: maintenance.MaintenanceRunner
    watchdog_manager: watchdog.WatchdogManager
    initial_now_utc: int | None
    initial_bundle: ha_reader.LiveTelemetryBundle | None


def extract_flow_rates_from_options(
    options: Mapping[str, object] | None,
) -> dict[str, float]:
    """Read and clamp the 10 manifold rotameter flow rates from an options mapping."""
    flows: dict[str, float] = {}
    opts = options or {}
    for group in const.ALL_HYDRAULIC_GROUPS:
        opt_key = const.FLOW_OPTION_KEYS[group]
        raw = opts.get(opt_key, const.DEFAULT_FLOW_RATES_L_MIN[group])
        val = primitives.parse_finite_float(raw)
        if val is None:
            flows[group] = const.DEFAULT_FLOW_RATES_L_MIN[group]
        else:
            flows[group] = max(
                const.FLOW_RATE_MIN_L_MIN, min(const.FLOW_RATE_MAX_L_MIN, val)
            )
    return flows


def extract_jeroen_api_key(options: Mapping[str, Any]) -> str | None:
    """Return trimmed non-empty Jeroen.nl API key from config entry options."""
    raw_key = options.get(const.CONF_JEROEN_API_KEY)
    if isinstance(raw_key, str):
        trimmed = raw_key.strip()
        if trimmed:
            return trimmed
    return None


def _resolve_ha_location(
    hass: HomeAssistant,
) -> tuple[str, float | None, float | None]:
    ha_config = hass.config
    raw_lat = primitives.parse_finite_float(ha_config.latitude)
    raw_lon = primitives.parse_finite_float(ha_config.longitude)
    raw_tz = ha_config.time_zone
    tz_name = (
        raw_tz.strip()
        if isinstance(raw_tz, str) and raw_tz.strip()
        else building.TIMEZONE_NAME
    )
    lat_deg = raw_lat if raw_lat not in (None, 0.0) else None
    lon_deg = raw_lon if raw_lon not in (None, 0.0) else None
    return tz_name, lat_deg, lon_deg


def _load_local_house_config(
    config_path: Path,
) -> tuple[
    house_config.HouseEntityConfig, dict[str, house_config.RoomSensorConfig], bool
]:
    """Load local house entity overrides when `config_path` exists on disk."""
    if config_path.is_file():
        loaded_entities, loaded_room_sensors = house_config.load_house_config(
            config_path
        )
        return loaded_entities, loaded_room_sensors, True
    return house_config.HOUSE_ENTITIES, dict(house_config.ROOM_SENSORS), False


async def _async_load_local_config(
    hass: HomeAssistant,
) -> tuple[
    house_config.HouseEntityConfig, dict[str, house_config.RoomSensorConfig], bool
]:
    config_path = Path(hass.config.path(house_config.LOCAL_CONFIG_FILENAME))
    try:
        (
            loaded_entities,
            loaded_room_sensors,
            loaded_ok,
        ) = await hass.async_add_executor_job(_load_local_house_config, config_path)
    except (OSError, ValueError) as err:
        _LOGGER.warning(
            "Failed loading local config %s (%s); using defaults",
            config_path,
            err,
        )
        return house_config.HOUSE_ENTITIES, dict(house_config.ROOM_SENSORS), False

    if loaded_ok:
        _LOGGER.info("Loaded local config from %s", config_path)
    else:
        _LOGGER.warning(
            "Local config %s not found; placeholder IDs active",
            config_path,
        )
    return loaded_entities, loaded_room_sensors, loaded_ok


def _restore_engine_state_sync(
    engine_dict: Mapping[str, Any],
    flow_rates_l_min: Mapping[str, float],
    latitude_deg: float | None,
    longitude_deg: float | None,
    pv_peak_kwp: float | None,
    pv_tilt_deg: float | None,
    pv_azimuth_deg: float | None,
) -> twin_engine.DigitalTwinEngine:
    return twin_engine.DigitalTwinEngine.from_state_dict(
        engine_dict,
        flow_rates_l_min=flow_rates_l_min,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        pv_peak_kwp=pv_peak_kwp,
        pv_tilt_deg=pv_tilt_deg,
        pv_azimuth_deg=pv_azimuth_deg,
        min_param_epoch=0,
        warm_episode_cache=True,
    )


def _build_default_engine(
    flow_rates_l_min: Mapping[str, float],
    *,
    latitude_deg: float | None,
    longitude_deg: float | None,
    entities: house_config.HouseEntityConfig,
) -> twin_engine.DigitalTwinEngine:
    return twin_engine.DigitalTwinEngine(
        flow_rates_l_min=flow_rates_l_min,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        pv_peak_kwp=entities.pv_forecast_peak_kwp,
        pv_tilt_deg=entities.pv_forecast_tilt_deg,
        pv_azimuth_deg=entities.pv_forecast_azimuth_deg,
    )


async def async_build_coordinator_deps(
    hass: HomeAssistant,
    entry: ConfigEntry,
) -> CoordinatorDeps:
    """Load persisted state and assemble all dependencies without live side effects."""
    tz_name, lat_deg, lon_deg = _resolve_ha_location(hass)
    options = entry.options or {}
    flow_rates = extract_flow_rates_from_options(options)
    planner_options = state_codec.decode_planner_options(options)
    jeroen_api_key = extract_jeroen_api_key(options)

    await hass.async_add_executor_job(time_utils.get_zoneinfo, tz_name)
    entities, room_sensors, local_config_loaded = await _async_load_local_config(hass)

    try:
        (
            twin_persistence,
            loaded_layer1,
        ) = await persistence.BetonBatterijPersistence.async_open_and_load(hass)
    except TelemetryStorageError as err:
        raise ConfigEntryNotReady(
            f"Telemetry storage unavailable during startup: {err}"
        ) from err

    state_payload = loaded_layer1.state_payload
    episodes_payload = loaded_layer1.episode_payload
    latest_row = loaded_layer1.latest_row

    if isinstance(state_payload, Mapping):
        saved_ts_utc = int(state_payload.get("last_ts_utc", 0) or 0)
        engine_dict: dict[str, Any] = dict(state_payload.get("engine") or {})
        has_persisted_auto_cal_pref = "auto_calibrate_enabled" in state_payload
        auto_calibrate_enabled = (
            bool(state_payload["auto_calibrate_enabled"])
            if has_persisted_auto_cal_pref
            else True
        )
    else:
        saved_ts_utc = 0
        engine_dict = {}
        has_persisted_auto_cal_pref = False
        auto_calibrate_enabled = True

    if (
        isinstance(episodes_payload, Mapping)
        and episodes_payload.get("episode_bank") is not None
    ):
        engine_dict["episode_bank"] = episodes_payload["episode_bank"]

    if engine_dict:
        try:
            engine = await hass.async_add_executor_job(
                _restore_engine_state_sync,
                engine_dict,
                dict(flow_rates),
                lat_deg,
                lon_deg,
                entities.pv_forecast_peak_kwp,
                entities.pv_forecast_tilt_deg,
                entities.pv_forecast_azimuth_deg,
            )
        except Exception as err:
            _LOGGER.warning(
                "Failed restoring engine state; continuing with priors: %s", err
            )
            engine = _build_default_engine(
                flow_rates,
                latitude_deg=lat_deg,
                longitude_deg=lon_deg,
                entities=entities,
            )
    else:
        engine = _build_default_engine(
            flow_rates,
            latitude_deg=lat_deg,
            longitude_deg=lon_deg,
            entities=entities,
        )

    runtime_store, loaded_runtime = await persistence.RuntimeStateStore.async_open(hass)

    t_mono = time.monotonic()
    now_utc = int(dt_util.utcnow().timestamp())
    clock_guard = clock.ClockJumpGuard(
        saved_wall_utc=max(
            saved_ts_utc, twin_persistence.telemetry_store.latest_ts_utc
        ),
        t_mono_start=t_mono,
    )
    last_raw_row = dict(latest_row) if latest_row is not None else {}

    twin = twin_runtime.TwinRuntime(
        hass,
        flow_rates_l_min=flow_rates,
        latitude_deg=lat_deg,
        longitude_deg=lon_deg,
        entities=entities,
        room_sensors=room_sensors,
        deps=twin_runtime.TwinRuntimeDeps(
            persistence=twin_persistence,
            engine=engine,
            clock_guard=clock_guard,
            last_raw_row=last_raw_row,
            auto_calibrate_enabled=auto_calibrate_enabled,
            has_persisted_auto_cal_pref=has_persisted_auto_cal_pref,
        ),
    )
    watchdog_manager = watchdog.WatchdogManager(hass, entities, room_sensors)
    planner = planning_runner.PlanningRunner(
        hass,
        entities,
        tz_name=tz_name,
        lat_deg=engine.latitude_deg,
        lon_deg=engine.longitude_deg,
        jeroen_api_key=jeroen_api_key,
    )
    maintenance_runner = maintenance.MaintenanceRunner(hass, twin)

    initial_bundle: ha_reader.LiveTelemetryBundle | None = None
    if hass.is_running:
        heated_zones = ha_reader.read_heated_zones(hass, entities)
        wd_result = watchdog_manager.check_1m(
            now_utc, t_mono, heated_zones=heated_zones
        )
        initial_bundle = ha_reader.read_live_bundle(
            hass,
            entities,
            room_sensors,
            engine,
            now_utc=now_utc,
            stale_zones=wd_result.stale_zones,
            offline_manifolds=wd_result.offline_manifolds,
            unavailable_valve_zones=wd_result.unavailable_valve_zones,
            heishamon_online=wd_result.heishamon_online,
            override_state=loaded_runtime.overrides,
            last_raw_row=last_raw_row,
        )

    executor, runtime_state = execution_runner.ExecutionRunner.from_persistence(
        hass,
        entities,
        planner_options,
        loaded_runtime,
        tz_name=tz_name,
        now_utc=now_utc,
        t_mono=t_mono,
        live_bundle=initial_bundle,
    )

    return CoordinatorDeps(
        tz_name=tz_name,
        planner_options=planner_options,
        local_config_loaded=local_config_loaded,
        twin=twin,
        runtime_store=runtime_store,
        runtime_state=runtime_state,
        planner=planner,
        executor=executor,
        maintenance=maintenance_runner,
        watchdog_manager=watchdog_manager,
        initial_now_utc=now_utc,
        initial_bundle=initial_bundle,
    )
