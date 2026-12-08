# BetonBatterij Custom Integration (`custom_components/betonbatterij/`)

Home Assistant custom integration (**`v0.3.2`**, minimum Home Assistant
**`2026.11.0`**) implementing the **BetonBatterij Digital Twin & EPEX
Controller** for 9-zone hydronic underfloor heating, Panasonic T-CAP direct-mode
control, 300 L DHW/legionella scheduling, and hybrid attic-office split-AC
management.

The integration ships with `"requirements": []` in `manifest.json` (100% Python
standard library — zero `numpy` or `scipy` dependencies) and clean architectural
boundaries verified by AST tests in
[`tests/test_architectural_boundaries.py`](../../tests/test_architectural_boundaries.py).

## 1. Layered Architecture & Dependency Rules

BetonBatterij is structured as a strict acyclic DAG across four layers:

```mermaid
flowchart TD
    ha_ui["HA Root & 8 Platforms (16 modules incl. entity.py)"]
    bridge["ha_bridge/ (17 modules: coordinator, execution_helpers, maintenance, accumulator, storage, actuators)"]
    domain["domain/ (36 modules: 6 leafs + twin/ 12 + planner/ 10 + control/ 8)"]
    root_cfg["Root Config Leaf (const.py, house_config.py — 0 domain imports)"]

    ha_ui --> bridge
    ha_ui --> domain
    ha_ui --> root_cfg
    bridge --> domain
    bridge --> root_cfg
    domain --> root_cfg
```

*(Note: within `domain/`, only `domain/twin/` modules import `const.py`;
`house_config.py` is pure Python stdlib with zero `domain/` imports.)*

### AST-Enforced Invariants (`tests/test_architectural_boundaries.py`)

- **Pure `domain/`:** Zero `homeassistant.*`, `ha_bridge`, `house_config`,
  `numpy`, `scipy`, `aiohttp`, `requests`, `urllib`, `socket`, `subprocess`,
  `pathlib`, `os`, `csv`, or `gzip` imports anywhere in `domain/`, zero barrel
  imports in any `domain/**/__init__.py`, and a strictly acyclic DAG. See
  [`domain/README.md`](domain/README.md).
- **Isolated `house_config.py`:** Pure Python stdlib module with AST-enforced
  zero `domain/` imports. Owns only placeholder entity IDs, room-sensor
  definitions, and local JSON override loading; all physical building constants
  live in `domain/twin/priors.py`.
- **Single-point actuator exclusivity:** Only `ha_bridge/actuators.py` is
  allowed to invoke heating, valve, EC-pump, DHW operating-mode, split-AC, or
  Sonoff service calls, gated behind `active_control=True` and four physical
  failure barriers. The heat pump's main power switch (`heatpump_state`) is
  architecturally unreachable so built-in freeze protection remains intact. See
  [`ha_bridge/README.md`](ha_bridge/README.md).
- **Translation parity & privacy:** `strings.json` equals `translations/en.json`
  byte-for-byte with full key parity against `translations/nl.json`, and tracked
  `.py`/`.json`/`.md` files are scanned for PII, hardware IDs, LAN IPs, and
  precise coordinates.

## 2. Root & Platform Modules (16 Files)

### Core Integration Modules (8)

| Module            | Owns                                                                                                                                                                                                                                                                              | Does NOT Own                                                                                             |
| :---------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------- |
| `__init__.py`     | `BetonBatterijConfigEntry`, `PLATFORMS` (8 platforms), `async_setup_entry`, `async_unload_entry`, options-update listener, and standalone import guard for offline scripts.                                                                                                       | Coordinator scheduling, entity definitions, persistence I/O, or domain math.                             |
| `const.py`        | Pure leaf constants: `DOMAIN`, `VERSION`, canonical zone keys & NL labels, 300 s / 900 s grid timings, 10 hydraulic groups & rotameter bounds, 17 `FLAG_*` bits, 60-col ringbuffer schema, and storage keys.                                                                      | `homeassistant.*` imports, entity IDs (`house_config.py`), or physical priors (`domain/twin/priors.py`). |
| `house_config.py` | Pure stdlib `RoomSensorConfig`, `HouseEntityConfig` (cached `zone_valves` mapping), neutral placeholder `HOUSE_ENTITIES` / `ROOM_SENSORS`, and `load_house_config()`.                                                                                                             | `homeassistant.*` imports, `domain/` imports, or real site-specific entity IDs.                          |
| `device_info.py`  | Synchronous `register_hub_device()` plus `DeviceInfo` builders for all **11 devices** (1 Hub, 1 DHW sub-device, 9 Zone sub-devices linked via `via_device_id`).                                                                                                                   | Entity registration or coordinator state mutation.                                                       |
| `entity.py`       | Shared `BetonBatterijEntity(CoordinatorEntity[BetonBatterijCoordinator])` base class setting deterministic `entity_id`, `unique_id`, `has_entity_name=True`, and `DeviceInfo`.                                                                                                    | Platform-specific state publishing or domain formatting.                                                 |
| `config_flow.py`  | 1-click single-instance `BetonBatterijConfigFlow` and 4-menu `BetonBatterijOptionsFlow` (`zones`, `hydraulics`, `comfort_and_seasons`, `hardware_limits`) with `NumberSelector` UI and non-destructive merge writing canonical `zone_profiles` (cleaning legacy `zone_settings`). | Runtime SSOT entities (`comfort_waarde`, `auto_kalibratie`) or entity ID overrides.                      |
| `services.py`     | Registers `betonbatterij.get_telemetry_snapshot` (`SupportsResponse.ONLY`) with `vol.All(cv.positive_int, vol.Range(1, RINGBUFFER_DAYS))` validation.                                                                                                                             | Binary gzip+base64 wire encoding (`ha_bridge/telemetry_export.py`).                                      |
| `diagnostics.py`  | `async_get_config_entry_diagnostics()` returning a JSON-sanitized, redacted (`TO_REDACT = {"latitude", "longitude", "unique_id", "entity_id", "schedule_entity_id"}`) snapshot with 19-key control section parity.                                                                | Raw `HOUSE_ENTITIES` / `ROOM_SENSORS` maps or raw 90-day ringbuffer rows.                                |

### Home Assistant Platform Modules (8 Platforms · 49 Entities)

Every platform declares `PARALLEL_UPDATES = 0` and uses explicit deterministic
`self.entity_id` slugs for stable dashboards and Docker E2E runs:

| Platform           | Entities | Details                                                                                                                                                                                                                                                                                                                                                                                                                           |
| :----------------- | -------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `climate.py`       |        9 | One `BetonBatterijZoneClimate` per canonical zone (`wk`, `slaapkamer`, `badkamer`, `werkkamer_1e`, `kamer_1e_midden`, `kamer_1e_zuid`, `kantoor`, `badkamer_boven`, `logeerkamer`), attached to its zone device; supports `HEAT`/`OFF`, atomic `set_temperature`, boost/auto presets, and translated `ServiceValidationError`.                                                                                                    |
| `sensor.py`        |       24 | Unified `DeadbandThrottle` + class-level `_unrecorded_attributes`: 10 zone telemetry sensors (`wk` & `kantoor`: floor temp, PVC surface, `d_est`, `Q_fh`, 6h hindcast), 2 zone fit diagnostic sensors, 1 live CV-COP diagnostic sensor, 8 control/KPI/DHW sensors (`status`, `dagplan`, 3 KPIs, `sww_status`, `sww_gepland_slot`, `legionella_laatste_60c`), `lading` (`SoC%`), `autonomie` (coast hours), and 5-min `heartbeat`. |
| `binary_sensor.py` |        4 | Table-driven `BetonBatterijBinarySensor`: `probleem` (`PROBLEM`), `override_actief`, `sww_actief`, and `legionella_actief` (DHW sub-device).                                                                                                                                                                                                                                                                                      |
| `button.py`        |        5 | Uniform `BetonBatterijActionButton`: `herbereken_parameters`, `rollback_parameters`, `reset_parameters`, `exporteer_csv` (diagnostic), and `terug_op_slim` (clears overrides / resets to `slim`).                                                                                                                                                                                                                                 |
| `switch.py`        |        3 | `auto_kalibratie` (`CONFIG`, `RestoreEntity`, weekly Sunday 03:15 calibration), `actieve_sturing` (non-`RestoreEntity`, fails safe `False` until runtime store confirms), and `logees`.                                                                                                                                                                                                                                           |
| `datetime.py`      |        2 | `logees_tot` (guest mode auto-expiry) and `vakantie_terugkeer` (2-stage vacation preheat target) normalized via `dt_util.as_utc`.                                                                                                                                                                                                                                                                                                 |
| `select.py`        |        1 | `systeem_modus` selecting `slim`, `afwezig`, or `zomer` (`SystemMode`).                                                                                                                                                                                                                                                                                                                                                           |
| `number.py`        |        1 | `comfort_waarde` (`ct/(°C²·u)` comfort vs. EPEX trade-off slider).                                                                                                                                                                                                                                                                                                                                                                |

## 3. Local Entity Override Contract (`betonbatterij_local.json`)

Tracked repository files contain zero real site entity IDs or personal room
names:

- At startup, `BetonBatterijCoordinator` reads
  `hass.config.path("betonbatterij_local.json")` (outside `custom_components/`)
  via `house_config.load_house_config()`.
- Top-level `"entities"` overrides fields on `HouseEntityConfig` (including
  optional nullable sensors such as `desk_kantoor_power_w`,
  `bg_manifold_supply_temp`, `bg_manifold_return_temp`,
  `floor_surface_sensor_wk`, `esphome_1e_status`, `esphome_2e_status`,
  `energyzero_config_entry_id`, `forecast_solar_config_entry_id`, and PV
  geometry `pv_forecast_peak_kwp`/`tilt_deg`/`azimuth_deg`). Keys prefixed with
  `_` are ignored as comments.
- Top-level `"room_sensors"` accepts either a temperature `entity_id` string or
  an object with `temp_entity_id`, optional `humidity_entity_id`, `resolution_c`
  (`0.01` or `0.1`), and optional historical sensor-swap fields
  (`pre_swap_temp_entity_id`, `swap_timestamp_utc`) for seamless 90-day backfill
  continuity.
- `diagnostics.py` exposes only `"local_config_loaded": bool(...)` alongside
  redacted telemetry — never raw entity-ID tables.
