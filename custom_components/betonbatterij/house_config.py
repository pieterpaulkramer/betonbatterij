"""Home Assistant entity ID defaults and local JSON override loading.

Owns generic placeholder `HouseEntityConfig` / `ROOM_SENSORS` mappings and
`load_house_config()` for optional `/homeassistant/betonbatterij_local.json`
overrides. Fixed physical building constants live in
`domain/physics/building.py`, and Bayesian Day-1 priors and calibration bounds
live in `domain/twin/priors.py`.

Pure Python stdlib only — zero `homeassistant.*`, zero `voluptuous`, and zero
`domain/` imports so offline scripts (`mock_house.py`) and bridge/config tests
run without external dependencies.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

__all__ = [
    "HOUSE_ENTITIES",
    "LOCAL_CONFIG_FILENAME",
    "ROOM_SENSORS",
    "HouseEntityConfig",
    "RoomSensorConfig",
    "load_house_config",
]

_LOGGER = logging.getLogger(__name__)

LOCAL_CONFIG_FILENAME: str = "betonbatterij_local.json"


@dataclass(frozen=True, slots=True)
class RoomSensorConfig:
    """Room temperature and humidity ZHA sensor pair with optional swap history.

    Attributes:
        temp_entity_id: Current Home Assistant temperature entity ID.
        humidity_entity_id: Companion ZHA humidity entity ID on the same device.
        pre_swap_temp_entity_id: Previous temperature entity ID prior to swap.
        swap_timestamp_utc: UTC epoch timestamp when sensors were swapped.
        resolution_c: Sensor reporting resolution [°C] (`0.01` for high-res
            ZHA sensors; `0.1` for standard sensors), used by staleness guard.
    """

    temp_entity_id: str
    humidity_entity_id: str | None = None
    pre_swap_temp_entity_id: str | None = None
    swap_timestamp_utc: int | None = None
    resolution_c: float = 0.1


@dataclass(frozen=True, slots=True)
class HouseEntityConfig:
    """Home Assistant entity IDs consumed by BetonBatterij.

    Note:
        - `wp_heatpump_state_switch` maps directly to Panasonic `SetHeatpump`
          (soft-standby; live-verified on 1 Dec 2026 to keep `anti_freeze_mode`
          enabled on the Bi-bloc indoor unit).
        - Per-zone `schedule.*` entity IDs live in `ConfigEntry.options`
          (OptionsFlow), not in `HouseEntityConfig`.
    """

    presence_boolean: str = "input_boolean.aanwezig"
    wp_heatpump_state_switch: str = "switch.panasonic_heat_pump_main_heatpump_state"
    wp_z1_climate: str = "climate.panasonic_heat_pump_main_z1_temp"
    wp_z1_cooling_climate: str = "climate.panasonic_heat_pump_main_z1_temp_cooling"
    wp_operating_mode: str = "select.panasonic_heat_pump_main_operating_mode_state"
    wp_threeway_valve: str = "sensor.panasonic_heat_pump_main_threeway_valve_state"
    wp_defrosting: str = "binary_sensor.panasonic_heat_pump_main_defrosting_state"
    wp_internal_heater: str = (
        "binary_sensor.panasonic_heat_pump_main_internal_heater_state"
    )

    wp_pump_flow: str = "sensor.panasonic_heat_pump_main_pump_flow"
    wp_outlet_temp: str = "sensor.panasonic_heat_pump_main_main_outlet_temp"
    wp_inlet_temp: str = "sensor.panasonic_heat_pump_main_main_inlet_temp"
    wp_compressor_freq: str = "sensor.panasonic_heat_pump_main_compressor_freq"
    wp_power_consumption: str = (
        "sensor.panasonic_heat_pump_consumption"  # 200 W quantized [W]
    )
    wp_outside_temp: str = "sensor.panasonic_heat_pump_main_outside_temp"

    buf_top_temp: str = "sensor.buffer_vat_boven_temperatuur"
    buf_bot_temp: str = "sensor.buffer_vat_onder_temperatuur"
    dhw_top_temp: str = "sensor.sww_boiler_boven_temperatuur"
    dhw_bot_temp: str = "sensor.sww_boiler_onder_temperatuur"

    pump_secondary_switch: str = "switch.panasonic_heat_pump_gpio_relay_two"
    valve_bg: str = "switch.panasonic_heat_pump_gpio_relay_one"
    valve_slaapkamer_voor: str = "switch.vloerverwarming_slaapkamer_voor"
    valve_slaapkamer_achter: str = "switch.vloerverwarming_slaapkamer_achter"
    valve_badkamer: str = "switch.vloerverwarming_badkamer"
    valve_werkkamer_1e: str = "switch.vloerverwarming_werkkamer_1e"
    valve_kamer_1e_midden: str = "switch.vloerverwarming_kamer_1e_midden"
    valve_kamer_1e_zuid: str = "switch.vloerverwarming_kamer_1e_zuid"
    valve_kantoor: str = "switch.vloerverwarming_kantoor"
    valve_badkamer_boven: str = "switch.vloerverwarming_badkamer_boven"
    valve_logeerkamer: str = "switch.vloerverwarming_logeerkamer"

    outdoor_temp_dak: str = "sensor.buitenthermometer_temperatuur"
    outdoor_humidity_dak: str = "sensor.buitenthermometer_luchtvochtigheid"
    weather_entity: str = "weather.home"
    pv_power_w: str = "sensor.pv_omvormer_vermogen"
    pv_forecast_now_w: str = "sensor.power_production_now"
    epex_price_eur_kwh: str = "sensor.epex_huidige_uurprijs"
    screen_small_cover: str = "cover.zonwering_woonkamer_klein"
    screen_large_cover: str = "cover.zonwering_woonkamer_groot"
    p1_power_consumed_kw: str = "sensor.p1_meter_power_consumed"  # [kW]
    p1_power_produced_kw: str = "sensor.p1_meter_power_produced"  # [kW]

    ac_kantoor_climate: str = "climate.airco_kantoor"
    ac_kantoor_power_w: str = "sensor.airco_kantoor_power"
    ac_kantoor_defrosting: str = "binary_sensor.airco_kantoor_defrosting"
    ac_kantoor_occupancy: str = "binary_sensor.airco_kantoor_occupancy"
    growlights_kantoor_power_w: str = "sensor.groeilampen_kantoor_power"

    desk_kantoor_power_w: str | None = None
    bg_manifold_supply_temp: str | None = None
    bg_manifold_return_temp: str | None = None
    bg_manifold_return_offset_c: float = 0.0
    floor_surface_sensor_wk: str | None = None

    # Forecast sources & optional PV-forecast geometry alignment
    energyzero_config_entry_id: str | None = None
    forecast_solar_config_entry_id: str | None = None
    weather_forecast_entity: str | None = None
    workday_sensor: str = "binary_sensor.workday_sensor"
    pv_forecast_peak_kwp: float | None = None
    pv_forecast_tilt_deg: float | None = None
    pv_forecast_azimuth_deg: float | None = None

    # Control hardware entities (DHW, WP diagnostics & ESPHome status)
    sonoff_dhw_heater_switch: str = "switch.sww_extern_element"
    sonoff_dhw_power_w: str = "sensor.sww_extern_element_vermogen"
    wp_water_heater: str = "water_heater.panasonic_heat_pump_main_dhw_target_temp"
    wp_force_dhw_switch: str = "switch.panasonic_heat_pump_main_force_dhw_state"
    wp_heating_mode: str = "sensor.panasonic_heat_pump_main_heating_mode"
    wp_operations_counter: str = "sensor.panasonic_heat_pump_main_operations_counter"
    wp_dhw_temp_ntc: str = "sensor.panasonic_heat_pump_main_dhw_temp"
    esphome_1e_status: str | None = None
    esphome_2e_status: str | None = None
    zone_valves_overrides: tuple[tuple[str, tuple[str, ...]], ...] = ()
    _zone_valves: Mapping[str, tuple[str, ...]] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        """Precompute immutable `zone_valves` mapping once on construction."""
        slaapkamer_valves = tuple(
            dict.fromkeys(
                eid
                for eid in (self.valve_slaapkamer_voor, self.valve_slaapkamer_achter)
                if eid
            )
        )
        resolved: dict[str, tuple[str, ...]] = {
            "wk": (self.valve_bg,) if self.valve_bg else (),
            "slaapkamer": slaapkamer_valves,
            "badkamer": (self.valve_badkamer,) if self.valve_badkamer else (),
            "werkkamer_1e": (
                (self.valve_werkkamer_1e,) if self.valve_werkkamer_1e else ()
            ),
            "kamer_1e_midden": (
                (self.valve_kamer_1e_midden,) if self.valve_kamer_1e_midden else ()
            ),
            "kamer_1e_zuid": (
                (self.valve_kamer_1e_zuid,) if self.valve_kamer_1e_zuid else ()
            ),
            "kantoor": (self.valve_kantoor,) if self.valve_kantoor else (),
            "badkamer_boven": (
                (self.valve_badkamer_boven,) if self.valve_badkamer_boven else ()
            ),
            "logeerkamer": (
                (self.valve_logeerkamer,) if self.valve_logeerkamer else ()
            ),
        }
        for zone_key, valve_ids in self.zone_valves_overrides:
            resolved[zone_key] = valve_ids
        object.__setattr__(self, "_zone_valves", MappingProxyType(resolved))

    @property
    def zone_valves(self) -> Mapping[str, tuple[str, ...]]:
        """Authoritative cached mapping from canonical zone key to valve IDs."""
        return self._zone_valves


ROOM_SENSORS: dict[str, RoomSensorConfig] = {
    "wk": RoomSensorConfig(
        temp_entity_id="sensor.thermostaat_woonkamer_temperatuur",
        humidity_entity_id="sensor.thermostaat_woonkamer_luchtvochtigheid",
    ),
    "slaapkamer": RoomSensorConfig(
        temp_entity_id="sensor.thermostaat_slaapkamer_temperatuur",
        humidity_entity_id="sensor.thermostaat_slaapkamer_luchtvochtigheid",
    ),
    "badkamer": RoomSensorConfig(
        temp_entity_id="sensor.thermometer_badkamer_temperatuur",
        humidity_entity_id="sensor.thermometer_badkamer_luchtvochtigheid",
    ),
    "werkkamer_1e": RoomSensorConfig(
        temp_entity_id="sensor.thermometer_werkkamer_1e_temperatuur",
        humidity_entity_id="sensor.thermometer_werkkamer_1e_luchtvochtigheid",
    ),
    "kamer_1e_midden": RoomSensorConfig(
        temp_entity_id="sensor.thermometer_kamer_1e_midden_temperatuur",
        humidity_entity_id="sensor.thermometer_kamer_1e_midden_luchtvochtigheid",
    ),
    "kamer_1e_zuid": RoomSensorConfig(
        temp_entity_id="sensor.thermometer_kamer_1e_zuid_temperatuur",
        humidity_entity_id="sensor.thermometer_kamer_1e_zuid_luchtvochtigheid",
    ),
    "kantoor": RoomSensorConfig(
        temp_entity_id="sensor.thermometer_kantoor_temperatuur",
        humidity_entity_id="sensor.thermometer_kantoor_luchtvochtigheid",
    ),
    "badkamer_boven": RoomSensorConfig(
        temp_entity_id="sensor.thermometer_badkamer_boven_temperatuur",
        humidity_entity_id="sensor.thermometer_badkamer_boven_luchtvochtigheid",
    ),
    "logeerkamer": RoomSensorConfig(
        temp_entity_id="sensor.thermometer_logeerkamer_temperatuur",
        humidity_entity_id="sensor.thermometer_logeerkamer_luchtvochtigheid",
    ),
}

HOUSE_ENTITIES: HouseEntityConfig = HouseEntityConfig()

_OPTIONAL_ENTITY_FIELDS: frozenset[str] = frozenset(
    {
        "desk_kantoor_power_w",
        "bg_manifold_supply_temp",
        "bg_manifold_return_temp",
        "floor_surface_sensor_wk",
        "energyzero_config_entry_id",
        "forecast_solar_config_entry_id",
        "weather_forecast_entity",
        "esphome_1e_status",
        "esphome_2e_status",
    }
)
_OPTIONAL_FLOAT_BOUNDS: dict[str, tuple[float, float | None, bool]] = {
    "pv_forecast_peak_kwp": (0.0, None, True),
    "pv_forecast_tilt_deg": (0.0, 90.0, False),
    "pv_forecast_azimuth_deg": (0.0, 360.0, False),
}
_VALID_ENTITY_FIELDS: frozenset[str] = frozenset(
    f.name
    for f in fields(HouseEntityConfig)
    if f.init and f.name != "zone_valves_overrides"
)
_CANONICAL_ZONE_KEYS: frozenset[str] = frozenset(ROOM_SENSORS.keys())


def _parse_zone_valves_overrides(
    raw_val: object, context_label: str
) -> dict[str, tuple[str, ...]]:
    """Validate and normalize an explicit `zone_valves` JSON mapping."""
    if not isinstance(raw_val, Mapping):
        raise ValueError(f"{context_label} must be a JSON object")
    parsed: dict[str, tuple[str, ...]] = {}
    for key, val in raw_val.items():
        zone_key = str(key)
        if zone_key.startswith("_") or val is None:
            continue
        if zone_key not in _CANONICAL_ZONE_KEYS:
            _LOGGER.warning(
                "Ignoring unknown zone_valves key '%s' in %s",
                zone_key,
                context_label,
            )
            continue
        if isinstance(val, str):
            cleaned = val.strip()
            if not cleaned:
                raise ValueError(
                    f"Expected non-empty entity_id for {context_label}.{zone_key}"
                )
            parsed[zone_key] = (cleaned,)
        elif isinstance(val, (list, tuple)):
            items: list[str] = []
            for item in val:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(
                        f"Expected non-empty entity_id string in "
                        f"{context_label}.{zone_key}"
                    )
                items.append(item.strip())
            if not items:
                raise ValueError(
                    f"Expected non-empty entity_id list for {context_label}.{zone_key}"
                )
            parsed[zone_key] = tuple(dict.fromkeys(items))
        else:
            raise ValueError(
                f"Expected string or list of entity_ids for {context_label}.{zone_key}"
            )
    return parsed


def _validate_optional_entity_field(raw_val: object, context_label: str) -> str | None:
    """Validate and normalize an optional string-or-null entity ID field."""
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        return raw_val.strip() or None
    raise ValueError(f"Expected string or null for {context_label}")


def _validate_bounded_float(
    raw_val: object,
    *,
    context_label: str,
    lower: float | None = None,
    upper: float | None = None,
    strict_lower: bool = False,
) -> float:
    """Validate a finite non-boolean float against optional numeric bounds."""
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float, str)):
        raise ValueError(f"Expected finite number for {context_label}")
    try:
        fval = float(raw_val)
    except (TypeError, ValueError) as err:
        raise ValueError(f"Expected finite number for {context_label}") from err
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite number for {context_label}")
    if lower is not None and (fval <= lower if strict_lower else fval < lower):
        op = ">" if strict_lower else ">="
        raise ValueError(f"Expected {context_label} {op} {lower}, got {fval}")
    if upper is not None and fval > upper:
        raise ValueError(f"Expected {context_label} <= {upper}, got {fval}")
    return fval


def _parse_single_entity_override(
    field_name: str, raw_val: object, cfg_path: Path
) -> tuple[bool, str | float | None]:
    """Validate and coerce one entity field override; return `(should_set, value)`."""
    if field_name == "bg_manifold_return_offset_c":
        if raw_val is None:
            return True, 0.0
        return True, _validate_bounded_float(
            raw_val, context_label=f"'{field_name}' in {cfg_path}"
        )
    if field_name in _OPTIONAL_FLOAT_BOUNDS:
        if raw_val is None:
            return True, None
        low, high, strict_low = _OPTIONAL_FLOAT_BOUNDS[field_name]
        return True, _validate_bounded_float(
            raw_val,
            context_label=f"'{field_name}' in {cfg_path}",
            lower=low,
            upper=high,
            strict_lower=strict_low,
        )
    if field_name in _OPTIONAL_ENTITY_FIELDS:
        return True, _validate_optional_entity_field(
            raw_val, f"'{field_name}' in {cfg_path}"
        )
    if raw_val is None:
        return False, None
    if not isinstance(raw_val, str) or not raw_val.strip():
        raise ValueError(f"Expected non-empty entity_id string for '{field_name}'")
    return True, raw_val.strip()


def _parse_entity_overrides(
    payload: Mapping[str, object], cfg_path: Path
) -> dict[str, Any]:
    """Parse `entities` and `zone_valves` override sections from JSON payload."""
    entity_overrides: dict[str, Any] = {}
    merged_zone_valves: dict[str, tuple[str, ...]] = {}
    raw_entities = payload.get("entities")
    if raw_entities is not None:
        if not isinstance(raw_entities, Mapping):
            raise ValueError(f"'entities' in {cfg_path} must be a JSON object")
        for key, raw_val in raw_entities.items():
            field_name = str(key)
            if field_name.startswith("_"):
                continue
            if field_name == "zone_valves":
                if raw_val is not None:
                    merged_zone_valves.update(
                        _parse_zone_valves_overrides(
                            raw_val, f"'entities.zone_valves' in {cfg_path}"
                        )
                    )
                continue
            if field_name not in _VALID_ENTITY_FIELDS:
                _LOGGER.warning(
                    "Ignoring unknown entity key '%s' in %s",
                    field_name,
                    cfg_path,
                )
                continue
            should_set, parsed_val = _parse_single_entity_override(
                field_name, raw_val, cfg_path
            )
            if should_set:
                entity_overrides[field_name] = parsed_val

    raw_zone_valves = payload.get("zone_valves")
    if raw_zone_valves is not None:
        merged_zone_valves.update(
            _parse_zone_valves_overrides(
                raw_zone_valves, f"'zone_valves' in {cfg_path}"
            )
        )
    if merged_zone_valves:
        entity_overrides["zone_valves_overrides"] = tuple(merged_zone_valves.items())
    return entity_overrides


def _parse_room_sensor_override(
    room_key: str,
    room_val: object,
    base_cfg: RoomSensorConfig | None,
    cfg_path: Path,
) -> RoomSensorConfig:
    """Validate and merge one `room_sensors` override entry."""
    if isinstance(room_val, str) and room_val.strip():
        return (
            replace(base_cfg, temp_entity_id=room_val.strip())
            if base_cfg is not None
            else RoomSensorConfig(temp_entity_id=room_val.strip())
        )
    if not isinstance(room_val, Mapping):
        raise ValueError(f"Invalid room_sensors entry for '{room_key}' in {cfg_path}")

    temp_raw = room_val.get(
        "temp_entity_id",
        base_cfg.temp_entity_id if base_cfg else None,
    )
    if not isinstance(temp_raw, str) or not temp_raw.strip():
        raise ValueError(
            f"Room '{room_key}' in {cfg_path} requires a non-empty 'temp_entity_id'"
        )
    hum_id = (
        _validate_optional_entity_field(
            room_val["humidity_entity_id"],
            f"room_sensors.{room_key}.humidity_entity_id",
        )
        if "humidity_entity_id" in room_val
        else (base_cfg.humidity_entity_id if base_cfg else None)
    )
    pre_id = (
        _validate_optional_entity_field(
            room_val["pre_swap_temp_entity_id"],
            f"room_sensors.{room_key}.pre_swap_temp_entity_id",
        )
        if "pre_swap_temp_entity_id" in room_val
        else (base_cfg.pre_swap_temp_entity_id if base_cfg else None)
    )

    if "swap_timestamp_utc" in room_val:
        swap_raw = room_val["swap_timestamp_utc"]
        if swap_raw is None:
            swap_ts: int | None = None
        elif isinstance(swap_raw, bool) or not isinstance(swap_raw, (int, float, str)):
            raise ValueError(
                f"Expected integer or null for "
                f"room_sensors.{room_key}.swap_timestamp_utc"
            )
        else:
            try:
                swap_ts = int(swap_raw)
            except (TypeError, ValueError) as err:
                raise ValueError(
                    f"Expected integer or null for "
                    f"room_sensors.{room_key}.swap_timestamp_utc"
                ) from err
    else:
        swap_ts = base_cfg.swap_timestamp_utc if base_cfg else None

    if "resolution_c" in room_val and room_val["resolution_c"] is not None:
        res_c = _validate_bounded_float(
            room_val["resolution_c"],
            context_label=f"room_sensors.{room_key}.resolution_c",
            lower=0.0,
            upper=None,
            strict_lower=True,
        )
    else:
        res_c = base_cfg.resolution_c if base_cfg else 0.1

    return RoomSensorConfig(
        temp_entity_id=temp_raw.strip(),
        humidity_entity_id=hum_id,
        pre_swap_temp_entity_id=pre_id,
        swap_timestamp_utc=swap_ts,
        resolution_c=res_c,
    )


def _parse_room_sensor_overrides(
    payload: Mapping[str, object], cfg_path: Path
) -> dict[str, RoomSensorConfig]:
    """Merge optional `room_sensors` JSON overrides onto `ROOM_SENSORS`."""
    merged_rooms: dict[str, RoomSensorConfig] = dict(ROOM_SENSORS)
    raw_rooms = payload.get("room_sensors")
    if raw_rooms is None:
        return merged_rooms
    if not isinstance(raw_rooms, Mapping):
        raise ValueError(f"'room_sensors' in {cfg_path} must be a JSON object")
    for key, room_val in raw_rooms.items():
        room_key = str(key)
        if room_key.startswith("_"):
            continue
        merged_rooms[room_key] = _parse_room_sensor_override(
            room_key, room_val, merged_rooms.get(room_key), cfg_path
        )
    return merged_rooms


def load_house_config(
    path: str | Path | None = None,
) -> tuple[HouseEntityConfig, dict[str, RoomSensorConfig]]:
    """Load optional JSON entity overrides onto `HOUSE_ENTITIES` & `ROOM_SENSORS`.

    Args:
        path: Path to `/config/betonbatterij_local.json` (or `None`). When
            `path` is `None` or does not exist on disk, generic placeholder
            defaults are returned without error.

    Returns:
        A tuple `(entities, room_sensors)` with any overrides merged cleanly.

    Raises:
        ValueError: If `path` exists and contains non-object JSON or invalid
            override field types.
    """
    if path is None:
        return HOUSE_ENTITIES, dict(ROOM_SENSORS)

    cfg_path = Path(path)
    if not cfg_path.is_file():
        return HOUSE_ENTITIES, dict(ROOM_SENSORS)

    with cfg_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Expected JSON object in {cfg_path}, got {type(payload).__name__}"
        )

    entity_overrides = _parse_entity_overrides(payload, cfg_path)
    entities = (
        replace(HOUSE_ENTITIES, **entity_overrides)
        if entity_overrides
        else HOUSE_ENTITIES
    )
    merged_rooms = _parse_room_sensor_overrides(payload, cfg_path)
    return entities, merged_rooms
