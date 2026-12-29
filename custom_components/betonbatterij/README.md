# BetonBatterij Custom Integration (`custom_components/betonbatterij/`)

Home Assistant custom integration (**`v0.3.14`**, minimum Home Assistant
**`2026.11.0`**) implementing the **BetonBatterij Digital Twin & EPEX
Controller** for 9-zone hydronic underfloor heating, Panasonic T-CAP direct-mode
control, 300 L DHW/legionella scheduling, and hybrid attic-office split-AC
management.

The integration ships with `"requirements": []` in `manifest.json` (100% Python
standard library — zero `numpy` or `scipy` dependencies) and clean architectural
boundaries verified by AST tests in
[`tests/test_architectural_boundaries.py`](../../tests/test_architectural_boundaries.py).

## 1. Layered Architecture & Dependency Rules

BetonBatterij is structured as a strict acyclic DAG across five layers:

```mermaid
flowchart TD
    ha_ui["HA Root & 8 Platforms (16 modules incl. entity.py — 0 telemetry & 0 domain/twin imports; runtime allowlist: coordinator, snapshot, status_formatting)"]
    runtime["runtime/ (13 modules: coordinator, twin_runtime, execution_runner, planning_runner, ha_reader, ha_actuator, forecast_fetcher, watchdog, maintenance, persistence, clock, snapshot, status_formatting)"]
    telemetry["telemetry/ (6 modules: row_utils, accumulator_core, accumulator, backfill, telemetry_db, telemetry_export)"]
    domain["domain/ (42 modules: 6 leafs + physics/ 4 + forecast/ 4 + control/ 8 + planner/ 9 + twin/ 11)"]
    root_cfg["Root Config Leaf (const.py, house_config.py — 0 domain imports)"]

    ha_ui --> runtime
    ha_ui --> domain
    ha_ui --> root_cfg
    runtime --> telemetry
    runtime --> domain
    runtime --> root_cfg
    telemetry --> domain
    telemetry --> root_cfg
    domain --> root_cfg
```

*(Note: within `domain/`, only `domain/physics/solar_weather.py` and
`domain/twin/` modules import `const.py`; `house_config.py` is pure Python
stdlib with zero `domain/` imports.)*

### AST-Enforced Invariants (`tests/test_architectural_boundaries.py`)

- **Pure `domain/` & package-wide stdlib purity:** Zero `numpy` or `scipy`
  imports anywhere across `custom_components/betonbatterij/`. Zero
  `homeassistant.*`, `runtime`, `telemetry`, `house_config`, `aiohttp`,
  `requests`, `urllib`, `socket`, `subprocess`, `pathlib`, `os`, `csv`, `gzip`,
  or `sqlite3` imports anywhere in `domain/`, zero barrel imports in any
  `domain/**/__init__.py`, and a strictly acyclic DAG. See
  [`domain/README.md`](domain/README.md).
- **One-way `telemetry/` & single-point `sqlite3`:** Zero barrel imports in
  `telemetry/__init__.py` and `runtime/__init__.py`, zero `runtime` imports from
  `telemetry/` (even under `TYPE_CHECKING`), zero `telemetry` and zero
  `domain/twin` imports from top-level `custom_components/betonbatterij/*.py`
  modules, acyclic intra-package `telemetry/` DAG, and `sqlite3` is imported
  exclusively inside `telemetry/telemetry_db.py` (wrapped behind
  `TelemetryStorageError`). See [`telemetry/README.md`](telemetry/README.md).
- **Acyclic `runtime/` DAG, pure leaf `ha_reader.py`, & root/platform
  allowlist:** Intra-package imports inside `runtime/` (13 modules) form a
  strictly acyclic DAG, `runtime/ha_reader.py` is a pure leaf with zero
  intra-`runtime/` imports (even under `TYPE_CHECKING`),
  `runtime/maintenance.py` has zero `coordinator` imports (even under
  `TYPE_CHECKING`), `runtime/twin_runtime.py` is isolated from `coordinator`,
  `maintenance`, `planning_runner`, and `execution_runner`, and top-level
  `custom_components/betonbatterij/*.py` root/platform modules may import from
  `runtime/` exclusively from `{"coordinator", "snapshot", "status_formatting"}`
  (never directly from `twin_runtime`, `execution_runner`, `planning_runner`,
  `ha_reader`, `ha_actuator`, `watchdog`, `persistence`, `maintenance`,
  `forecast_fetcher`, or `clock`). See [`runtime/README.md`](runtime/README.md).
- **Isolated `house_config.py`:** Pure Python stdlib module with AST-enforced
  zero `domain/` imports. Owns only placeholder entity IDs, room-sensor
  definitions, and local JSON override loading; fixed physical building
  constants live in `domain/physics/building.py`, while Bayesian Day-1 priors
  and calibration bounds live in `domain/twin/priors.py`.
- **Symmetrical HA I/O gates (`runtime/ha_reader.py` &
  `runtime/ha_actuator.py`):**
  - **Single-point `.states` reader (`runtime/ha_reader.py`):** Only
    `runtime/ha_reader.py` may access `.states` across `runtime/` and top-level
    `custom_components/betonbatterij/*.py` modules (outside `runtime/`, only the
    two lower-layer historian modules `telemetry/accumulator.py` and
    `telemetry/backfill.py` access `.states`).
  - **Single-point physical actuator writer (`runtime/ha_actuator.py`):** Only
    `runtime/ha_actuator.py` is allowed to invoke heating, valve, EC-pump, DHW
    operating-mode, split-AC, or Sonoff `hass.services.async_call` calls, gated
    behind `active_control=True` and four physical failure barriers.
    Panasonic/HeishaMon on/off and mode are driven directly via the two
    orthogonal registers `wp_heatpump_state_switch` (soft-standby, live-verified
    to keep Bi-bloc `anti_freeze_mode` enabled) and `wp_operating_mode`
    (`Heat only` / `DHW only`, never `Heat+DHW`), while Z1 `climate` and DHW
    `water_heater` are used only for `set_temperature` and state reads. See
    [`runtime/README.md`](runtime/README.md).
- **Translation parity & privacy:** `strings.json` equals `translations/en.json`
  byte-for-byte with full key parity against `translations/nl.json`, and tracked
  `.py`/`.json`/`.md` files are scanned for PII, hardware IDs, LAN IPs, and
  precise coordinates.

## 2. Main Integration Units

- **Setup, config & schema (`__init__.py`, `const.py`, `house_config.py`,
  `config_flow.py`):** Single-instance config entry + 4-menu `OptionsFlow`
  (non-destructive merge writing canonical `zone_profiles` and
  `optimization_goal`), pure leaf constants and 60-column SQLite telemetry
  schema (`const.py`, including `RINGBUFFER_DAYS`/`RINGBUFFER_ROWS` and
  `TELEMETRY_DB_*`), and neutral placeholder entity bindings
  (`house_config.py`).
- **Devices & HA platforms (`device_info.py`, `entity.py`, plus 8 platforms):**
  11 HA devices (1 Hub, 1 DHW sub-device, 9 Zone sub-devices linked via
  `via_device_id`) exposing **49 entities** across `climate`, `sensor`,
  `binary_sensor`, `button`, `switch`, `datetime`, `select`, and `number`. UI
  data flows one way (`OptionsFlow` / entity mutators -> `coordinator.py` ->
  frozen `CoordinatorSnapshot` -> 8 platforms + `status_formatting.py`). The Hub
  status sensor exposes `HpExecutor`'s `primary_activity`, `secondary_activity`,
  and `execution_details` (including `harvest_zones`), while zone `climate`
  entities surface active `BUFFER_HARVEST` (`HVACAction.HEATING` +
  `ReasonCode.BUFFER_HARVEST`). All platforms set `PARALLEL_UPDATES = 0`, assign
  deterministic `entity_id` slugs, and fail safe on startup (`actieve_sturing`
  is non-`RestoreEntity` and stays `False` until the runtime store confirms).
- **Services & diagnostics (`services.py`, `diagnostics.py`):**
  `betonbatterij.get_telemetry_snapshot` (`SupportsResponse.ONLY`, encoding a
  gzip+base64 columnar binary snapshot from `/config/betonbatterij.db`) and
  redacted config-entry diagnostics (`TO_REDACT` strips coordinates,
  unique/entity IDs, schedule IDs, and optional API keys).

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
