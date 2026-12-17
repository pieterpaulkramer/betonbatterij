"""Non-blocking Home Assistant state reader for BetonBatterij.

Reads all live Home Assistant entities in one O(1) event-loop pass (zero I/O)
using `entities.zone_valves` and `primitives.parse_finite_float`. Populates
nested `DhwLiveState` (`600 s` freshness, unfabricated `heishamon_dhw_target_c`,
Sonoff power), `ac_kantoor_defrosting`, and `last_reported`-preferred timestamps.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from homeassistant.core import HomeAssistant, State

from ..domain import (
    contracts,
    primitives,
)
from ..domain.control_contracts import (
    CANONICAL_ZONE_KEYS,
    DhwLiveState,
    ExecutionTelemetry,
    ManualOffOverride,
    OverrideState,
    ZoneKey,
    ZoneLiveState,
    ZoneOverride,
)
from ..domain.twin import (
    priors,
    solar_weather,
)
from ..house_config import HouseEntityConfig, RoomSensorConfig
from .accumulator_core import convert_power_to_w, is_wp_floor_cooling_active
from .row_utils import OFFLINE_HA_STATES, parse_threeway_valve

if TYPE_CHECKING:
    from .watchdog import WatchdogCheckResult

DHW_SENSOR_FRESH_MAX_AGE_S: int = 600  # 10 min max age for DHW tank temp sensors


@dataclass(frozen=True, slots=True)
class LiveTelemetryBundle:
    """Complete typed live Home Assistant snapshot collected in one pass."""

    telemetry: ExecutionTelemetry
    live_zones: dict[ZoneKey, ZoneLiveState]
    dhw_live: DhwLiveState
    t_out_live_c: float | None
    wp_ops_counter: int | None
    wp_power_raw_w: float | None
    ac_power_w: float | None
    screen_small_pos: float
    screen_large_pos: float
    q_int_kt_w: float


def get_state(hass: HomeAssistant, entity_id: str | None) -> State | None:
    """Return Home Assistant `State` for `entity_id`, or `None`."""
    if not entity_id:
        return None
    return hass.states.get(entity_id)


def _get_online_state(hass: HomeAssistant, entity_id: str | None) -> State | None:
    """Return `State` for `entity_id` only when online (not offline/empty)."""
    ha_state = get_state(hass, entity_id)
    if ha_state is None:
        return None
    if str(ha_state.state).strip().lower() in OFFLINE_HA_STATES:
        return None
    return ha_state


def parse_state_float(state_obj: State | None) -> float | None:
    """Parse finite float from an HA `State`, or `None` when unavailable."""
    if state_obj is None:
        return None
    raw_state = state_obj.state
    if isinstance(raw_state, str) and raw_state.strip().lower() in OFFLINE_HA_STATES:
        return None
    return primitives.parse_finite_float(raw_state)


def state_timestamp_utc(state_obj: State | None) -> int | None:
    """Extract UTC epoch [s] (`last_reported` -> `last_updated` -> `last_changed`)."""
    if state_obj is None:
        return None
    for attr_name in ("last_reported", "last_updated", "last_changed"):
        timestamp_value = getattr(state_obj, attr_name, None)
        if timestamp_value is None:
            continue
        if isinstance(timestamp_value, datetime):
            if timestamp_value.tzinfo is None:
                dt_utc = timestamp_value.replace(tzinfo=UTC)
            else:
                dt_utc = timestamp_value.astimezone(UTC)
            return math.floor(dt_utc.timestamp())
        parsed_value = primitives.parse_finite_float(timestamp_value)
        if parsed_value is None:
            continue
        return math.floor(parsed_value)
    return None


def read_str_state(hass: HomeAssistant, entity_id: str | None) -> str | None:
    """Return valid non-offline state string for `entity_id`, or `None`."""
    ha_state = _get_online_state(hass, entity_id)
    if ha_state is None:
        return None
    return str(ha_state.state).strip()


def read_float_state(hass: HomeAssistant, entity_id: str | None) -> float | None:
    """Return finite float state for `entity_id`, or `None`."""
    return parse_state_float(get_state(hass, entity_id))


def read_bool_state(hass: HomeAssistant, entity_id: str | None) -> bool | None:
    """Return boolean (`'on'`/`'off'`) state for `entity_id`, or `None`."""
    raw_state = read_str_state(hass, entity_id)
    if raw_state is None:
        return None
    normalized_state = raw_state.lower()
    if normalized_state == "on":
        return True
    if normalized_state == "off":
        return False
    return None


def read_attr_float(
    hass: HomeAssistant, entity_id: str | None, attr_name: str
) -> float | None:
    """Return finite float attribute from an online entity, or `None`."""
    ha_state = _get_online_state(hass, entity_id)
    if ha_state is None or not isinstance(ha_state.attributes, Mapping):
        return None
    return primitives.parse_finite_float(ha_state.attributes.get(attr_name))


def read_attr_str(
    hass: HomeAssistant, entity_id: str | None, attr_name: str
) -> str | None:
    """Return non-empty string attribute from an online entity, or `None`."""
    ha_state = _get_online_state(hass, entity_id)
    if ha_state is None or not isinstance(ha_state.attributes, Mapping):
        return None
    parsed_value = ha_state.attributes.get(attr_name)
    if isinstance(parsed_value, str) and parsed_value.strip():
        return parsed_value.strip()
    return None


def read_power_w(hass: HomeAssistant, entity_id: str | None) -> float | None:
    """Read electrical power sensor and normalize units (W/kW) to Watts [W]."""
    ha_state = get_state(hass, entity_id)
    parsed_value = parse_state_float(ha_state)
    if ha_state is None or parsed_value is None:
        return None
    attrs = ha_state.attributes
    raw_unit = attrs.get("unit_of_measurement") if isinstance(attrs, Mapping) else None
    unit_str = raw_unit if isinstance(raw_unit, str) else None
    return convert_power_to_w(parsed_value, unit_str, default_unit="W")


def is_sensor_fresh(
    hass: HomeAssistant,
    entity_id: str | None,
    now_utc: int,
    max_age_s: int = DHW_SENSOR_FRESH_MAX_AGE_S,
) -> bool:
    """Return True if `entity_id` holds a finite reading dated within `max_age_s`.

    Fail-closed: returns `False` when no valid state timestamp is present.
    """
    ha_state = get_state(hass, entity_id)
    if parse_state_float(ha_state) is None:
        return False
    ts_utc = state_timestamp_utc(ha_state)
    if ts_utc is None:
        return False
    return (now_utc - ts_utc) <= max_age_s


def read_valve_states(
    hass: HomeAssistant, entities: HouseEntityConfig
) -> dict[ZoneKey, bool]:
    """Read live physical valve open/closed states from `entities.zone_valves`."""
    zone_valves = entities.zone_valves
    return {
        zone_key: any(
            read_bool_state(hass, entity_id) is True
            for entity_id in zone_valves.get(zone_key, ())
        )
        for zone_key in CANONICAL_ZONE_KEYS
    }


def read_heated_zones(
    hass: HomeAssistant, entities: HouseEntityConfig
) -> frozenset[ZoneKey]:
    """Return zones currently actively heated (open valve or MHI AC in `heat`)."""
    heated = {
        zone_key
        for zone_key, is_open in read_valve_states(hass, entities).items()
        if is_open
    }
    ac_mode = read_str_state(hass, entities.ac_kantoor_climate)
    if ac_mode is not None and ac_mode.lower() == "heat":
        heated.add(ZoneKey.KANTOOR)
    return frozenset(heated)


def _read_screen_pos(
    hass: HomeAssistant,
    entity_id: str | None,
    last_raw_row: Mapping[str, float | int] | None,
    column_name: str,
) -> float:
    position_pct = read_attr_float(hass, entity_id, "current_position")
    if position_pct is None:
        raw_state = read_str_state(hass, entity_id)
        if raw_state is not None:
            normalized_state = raw_state.lower()
            if normalized_state == "closed":
                position_pct = 0.0
            elif normalized_state == "open":
                position_pct = 100.0
    if position_pct is None and last_raw_row is not None:
        position_pct = primitives.parse_finite_float(last_raw_row.get(column_name))
    if position_pct is None:
        return 100.0
    return min(100.0, max(0.0, position_pct))


def _read_t_out_live_c(
    hass: HomeAssistant,
    entities: HouseEntityConfig,
    last_raw_row: Mapping[str, float | int] | None,
    *,
    now_utc: int,
    lat_deg: float = priors.LATITUDE_DEG,
    lon_deg: float = priors.LONGITUDE_DEG,
) -> float | None:
    t_dak_c = read_float_state(hass, entities.outdoor_temp_dak)
    t_weather_c = read_attr_float(hass, entities.weather_entity, "temperature")
    t_hm_c = read_float_state(hass, entities.wp_outside_temp)
    ts_utc = now_utc
    if t_dak_c is None and t_weather_c is None and t_hm_c is None:
        if last_raw_row is None:
            return None
        t_dak_c = primitives.parse_finite_float(last_raw_row.get("t_out_dak_c"))
        t_weather_c = primitives.parse_finite_float(last_raw_row.get("t_out_weather_c"))
        t_hm_c = primitives.parse_finite_float(last_raw_row.get("t_out_hm_c"))
        if t_dak_c is None and t_weather_c is None and t_hm_c is None:
            return None
        row_ts = primitives.parse_finite_float(last_raw_row.get("ts_utc"))
        if row_ts is not None and row_ts > 0.0:
            ts_utc = int(row_ts)
    return solar_weather.select_outdoor_temp(
        ts_utc=ts_utc,
        t_dak_c=t_dak_c,
        t_weather_c=t_weather_c,
        t_hm_ema_c=t_hm_c,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
    )


def _active_off_zones(
    override_state: OverrideState | None, now_utc: int
) -> frozenset[ZoneKey]:
    if override_state is None:
        return frozenset()
    latest_by_zone: dict[ZoneKey, ZoneOverride] = {}
    for override in override_state.zone_overrides:
        is_active = override.expires_at_utc is None or override.expires_at_utc > now_utc
        if not is_active:
            continue
        existing_override = latest_by_zone.get(override.zone_key)
        if (
            existing_override is None
            or override.set_at_utc >= existing_override.set_at_utc
        ):
            latest_by_zone[override.zone_key] = override
    return frozenset(
        zone_key
        for zone_key, override in latest_by_zone.items()
        if isinstance(override, ManualOffOverride)
    )


def read_live_bundle(
    hass: HomeAssistant,
    entities: HouseEntityConfig,
    room_sensors: Mapping[str, RoomSensorConfig],
    twin_snapshot: contracts.ThermalTwinProtocol | None,
    *,
    now_utc: int,
    watchdog_result: WatchdogCheckResult | None = None,
    override_state: OverrideState | None = None,
    last_raw_row: Mapping[str, float | int] | None = None,
) -> LiveTelemetryBundle:
    """Collect all live HA states in one non-blocking event-loop pass."""
    valves = read_valve_states(hass, entities)

    wp_heating_mode_raw = read_str_state(hass, entities.wp_heating_mode)
    wp_z1_mode_raw = read_str_state(hass, entities.wp_z1_climate)
    wp_operating_mode = read_str_state(hass, entities.wp_operating_mode)
    wp_z1_mode = wp_z1_mode_raw.lower() if wp_z1_mode_raw is not None else None
    wp_z1_target_float_c = read_attr_float(hass, entities.wp_z1_climate, "temperature")
    wp_cooling_climate_raw = read_str_state(hass, entities.wp_z1_cooling_climate)
    wp_cooling_active = is_wp_floor_cooling_active(
        wp_operating_mode,
        wp_z1_mode,
        wp_cooling_climate_raw,
    )
    wp_threeway_valve = parse_threeway_valve(
        read_str_state(hass, entities.wp_threeway_valve)
    )

    # Strictly None when offline/unavailable — never fabricates a default target.
    dhw_target_c = read_attr_float(hass, entities.wp_water_heater, "temperature")
    wp_water_heater_state = read_str_state(hass, entities.wp_water_heater)
    wp_dhw_on: bool | None = (
        None
        if wp_water_heater_state is None
        else wp_water_heater_state.strip().lower() != "off"
    )
    wp_internal_heater_on = read_bool_state(hass, entities.wp_internal_heater) is True
    t_dhw_top_c = read_float_state(hass, entities.dhw_top_temp)
    t_dhw_bot_c = read_float_state(hass, entities.dhw_bot_temp)
    t_dhw_ntc_c = read_float_state(hass, entities.wp_dhw_temp_ntc)
    dhw_top_fresh = is_sensor_fresh(hass, entities.dhw_top_temp, now_utc)
    dhw_ntc_fresh = is_sensor_fresh(hass, entities.wp_dhw_temp_ntc, now_utc)
    sonoff_on = read_bool_state(hass, entities.sonoff_dhw_heater_switch)
    sonoff_power_w = read_power_w(hass, entities.sonoff_dhw_power_w)
    ac_hvac_mode_raw = read_str_state(hass, entities.ac_kantoor_climate)
    ac_fan_mode_raw = read_attr_str(hass, entities.ac_kantoor_climate, "fan_mode")

    t_air_by_zone: dict[ZoneKey, float | None] = {}
    for zone_key in CANONICAL_ZONE_KEYS:
        room_sensor_cfg = room_sensors.get(zone_key)
        if room_sensor_cfg is not None:
            t_air_by_zone[zone_key] = read_float_state(
                hass, room_sensor_cfg.temp_entity_id
            )
        else:
            t_air_by_zone[zone_key] = None

    if watchdog_result is not None:
        stale_zones = watchdog_result.stale_zones
        offline_manifolds = watchdog_result.offline_manifolds
        unavailable_valve_zones = watchdog_result.unavailable_valve_zones
        heishamon_online = watchdog_result.heishamon_online
    else:
        stale_zones = frozenset()
        offline_manifolds = frozenset()
        unavailable_valve_zones = frozenset()
        heishamon_online = True

    manual_off_zones = _active_off_zones(override_state, now_utc)
    live_zones = {
        zone_key: ZoneLiveState(
            zone_key,
            t_air_by_zone[zone_key],
            zone_key in stale_zones,
            zone_key.manifold_node_id in offline_manifolds
            or zone_key in unavailable_valve_zones,
            valves[zone_key],
            zone_key in manual_off_zones,
        )
        for zone_key in CANONICAL_ZONE_KEYS
    }

    t_floor_wk_c: float | None = None
    t_surface_wk_c: float | None = None
    t_floor_kt_c: float | None = None
    t_floor_proxies_c: dict[str, float] = {}
    if twin_snapshot is not None:
        wk_snapshot = twin_snapshot.get_zone_snapshot("wk")
        kt_snapshot = twin_snapshot.get_zone_snapshot("kantoor")
        t_floor_wk_c = primitives.parse_finite_float(wk_snapshot.state.t_floor_c)
        t_surface_wk_c = primitives.parse_finite_float(wk_snapshot.t_surface_est_c)
        t_floor_kt_c = primitives.parse_finite_float(kt_snapshot.state.t_floor_c)
        t_floor_proxies_c = dict(twin_snapshot.get_unmodeled_floor_proxies())

    dhw_live = DhwLiveState(
        t_top_c=t_dhw_top_c,
        t_bot_c=t_dhw_bot_c,
        t_ntc_c=t_dhw_ntc_c,
        top_fresh=dhw_top_fresh,
        ntc_fresh=dhw_ntc_fresh,
        threeway_valve=wp_threeway_valve,
        heishamon_dhw_target_c=dhw_target_c,
        sonoff_heater_on=sonoff_on,
        wp_internal_heater_on=wp_internal_heater_on,
        sonoff_power_w=sonoff_power_w,
        wp_dhw_on=wp_dhw_on,
    )
    wp_heating_mode = (
        wp_heating_mode_raw.lower() if wp_heating_mode_raw is not None else None
    )
    wp_z1_target_temp_c = (
        round(wp_z1_target_float_c) if wp_z1_target_float_c is not None else None
    )
    ac_hvac_mode = ac_hvac_mode_raw.lower() if ac_hvac_mode_raw is not None else None
    ac_fan_mode = ac_fan_mode_raw.lower() if ac_fan_mode_raw is not None else None

    telemetry = ExecutionTelemetry(
        ts_utc=now_utc,
        heishamon_online=heishamon_online,
        wp_heating_mode=wp_heating_mode,
        wp_compressor_freq_hz=read_float_state(hass, entities.wp_compressor_freq),
        wp_outlet_temp_c=read_float_state(hass, entities.wp_outlet_temp),
        wp_inlet_temp_c=read_float_state(hass, entities.wp_inlet_temp),
        wp_z1_hvac_mode=wp_z1_mode,
        wp_z1_target_temp_c=wp_z1_target_temp_c,
        wp_operating_mode=wp_operating_mode,
        wp_defrosting=read_bool_state(hass, entities.wp_defrosting) is True,
        wp_cooling_active=wp_cooling_active,
        t_buf_top_raw_c=read_float_state(hass, entities.buf_top_temp),
        t_buf_bot_raw_c=read_float_state(hass, entities.buf_bot_temp),
        dhw=dhw_live,
        ec_pump_on=read_bool_state(hass, entities.pump_secondary_switch),
        valve_open_by_zone=valves,
        offline_manifolds=offline_manifolds,
        t_air_by_zone=t_air_by_zone,
        t_surface_wk_c=t_surface_wk_c,
        t_floor_wk_c=t_floor_wk_c,
        t_floor_kt_c=t_floor_kt_c,
        t_floor_proxies_c=t_floor_proxies_c,
        ac_hvac_mode=ac_hvac_mode,
        ac_target_temp_c=read_attr_float(
            hass, entities.ac_kantoor_climate, "temperature"
        ),
        ac_fan_mode=ac_fan_mode,
        ac_swing_mode=read_attr_str(hass, entities.ac_kantoor_climate, "swing_mode"),
        ac_defrosting=read_bool_state(hass, entities.ac_kantoor_defrosting) is True,
    )

    wp_ops_float = read_float_state(hass, entities.wp_operations_counter)
    wp_ops_counter = round(wp_ops_float) if wp_ops_float is not None else None
    growlights_power_w = read_power_w(hass, entities.growlights_kantoor_power_w)
    if growlights_power_w is None and last_raw_row is not None:
        growlights_power_w = primitives.parse_finite_float(
            last_raw_row.get("p_growlights_kt_w")
        )
    desk_power_w = read_power_w(hass, entities.desk_kantoor_power_w)
    if desk_power_w is None and last_raw_row is not None:
        desk_power_w = primitives.parse_finite_float(last_raw_row.get("p_desk_kt_w"))
    q_int_kt_w = max(
        0.0,
        (growlights_power_w if growlights_power_w is not None else 0.0)
        + (desk_power_w if desk_power_w is not None else 0.0),
    )

    lat_deg = (
        primitives.parse_finite_float(twin_snapshot.latitude_deg)
        if twin_snapshot is not None
        else None
    ) or priors.LATITUDE_DEG
    lon_deg = (
        primitives.parse_finite_float(twin_snapshot.longitude_deg)
        if twin_snapshot is not None
        else None
    ) or priors.LONGITUDE_DEG

    return LiveTelemetryBundle(
        telemetry=telemetry,
        live_zones=live_zones,
        dhw_live=dhw_live,
        t_out_live_c=_read_t_out_live_c(
            hass,
            entities,
            last_raw_row,
            now_utc=now_utc,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
        ),
        wp_ops_counter=wp_ops_counter,
        wp_power_raw_w=read_power_w(hass, entities.wp_power_consumption),
        ac_power_w=read_power_w(hass, entities.ac_kantoor_power_w),
        screen_small_pos=_read_screen_pos(
            hass, entities.screen_small_cover, last_raw_row, "screen_small_pos"
        ),
        screen_large_pos=_read_screen_pos(
            hass, entities.screen_large_cover, last_raw_row, "screen_large_pos"
        ),
        q_int_kt_w=q_int_kt_w,
    )


__all__ = [
    "DHW_SENSOR_FRESH_MAX_AGE_S",
    "LiveTelemetryBundle",
    "get_state",
    "is_sensor_fresh",
    "parse_state_float",
    "read_attr_float",
    "read_attr_str",
    "read_bool_state",
    "read_float_state",
    "read_heated_zones",
    "read_live_bundle",
    "read_power_w",
    "read_str_state",
    "read_valve_states",
    "state_timestamp_utc",
]
