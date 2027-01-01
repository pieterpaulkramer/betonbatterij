# BetonBatterij Custom Integration (`custom_components/betonbatterij/`)

This Home Assistant custom integration implements the **BetonBatterij Digital
Twin & EPEX Controller** (version and minimum Home Assistant requirement live in
[`manifest.json`](manifest.json) and [`../../hacs.json`](../../hacs.json)). It
coordinates 9-zone hydronic underfloor heating, Panasonic Aquarea T-CAP
direct-mode control, 300 L DHW/legionella scheduling, and hybrid attic-office
split-AC management.

The integration uses Python's standard library only (`"requirements": []` in
`manifest.json`, with zero `numpy` or `scipy` dependencies) and runs as a
single-instance hub (`single_config_entry: true`). Architectural tests in
[`tests/test_architectural_boundaries.py`](../../tests/test_architectural_boundaries.py)
enforce its layered structure via AST inspection.

## 1. Layered Architecture & Dependency Rules

BetonBatterij is organized as a strict acyclic DAG across five layers:

```mermaid
flowchart TD
    ha_ui["HA Root & Platforms (UI, config flow, services, diagnostics — no telemetry or twin imports; runtime allowlist only)"]
    runtime["runtime/ (multi-rate scheduling, HA I/O gates, persistence, maintenance, snapshots)"]
    telemetry["telemetry/ (sub-5m aggregation, Recorder/LTS backfill, SQLite store, exports)"]
    domain["domain/ (pure-Python physics, forecasts, control, planner, digital twin)"]
    root_cfg["Root Config Leaf (const.py, house_config.py — zero domain imports)"]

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

Inside `domain/`, only `domain/physics/solar_weather.py`, `domain/twin/`, and
`domain/calibration/` modules may import `const.py`. Meanwhile,
`house_config.py` uses pure Python stdlib with zero `domain/`,
`homeassistant.*`, or `voluptuous` imports.

### AST-Enforced Invariants (`tests/test_architectural_boundaries.py`)

- **Pure `domain/` & stdlib-only package:** No file in
  `custom_components/betonbatterij/` may import `numpy` or `scipy`. Within that
  boundary, `domain/` also forbids `homeassistant.*`, `runtime`, `telemetry`,
  `house_config`, network/process/OS modules, `sqlite3`, `csv`, `gzip`,
  concurrency libraries, API-key tokens, and barrel imports in any
  `domain/**/__init__.py`. See [`domain/README.md`](domain/README.md).
- **One-way `telemetry/` & single-point `sqlite3`:** Both
  `telemetry/__init__.py` and `runtime/__init__.py` forbid barrel imports.
  `telemetry/` forms an acyclic intra-package DAG and never imports `runtime/`
  (even under `TYPE_CHECKING`), while top-level integration and platform files
  never import `telemetry` or `twin`. Database access is isolated to
  `telemetry/telemetry_db.py`, the sole module allowed to import `sqlite3`
  (which wraps `sqlite3.Error` into `TelemetryStorageError`). See
  [`telemetry/README.md`](telemetry/README.md).
- **Acyclic `runtime/` DAG & root/platform allowlist:** Intra-package imports
  inside `runtime/` form a strictly acyclic DAG (including `TYPE_CHECKING`
  imports). Within `runtime/`, `runtime/ha_reader.py` is a pure leaf (zero
  intra-`runtime/` imports), `runtime/maintenance.py` never imports
  `coordinator`, and `runtime/twin_runtime.py` is isolated from `coordinator`,
  `maintenance`, `planning_runner`, and `execution_runner`. Outside `runtime/`,
  top-level `custom_components/betonbatterij/*.py` files may import only
  `{"coordinator", "snapshot", "status_formatting"}` from `runtime/`. See
  [`runtime/README.md`](runtime/README.md).
- **Isolated `house_config.py`:** Holds only neutral placeholder entity IDs,
  room-sensor definitions, and local JSON override loading. Fixed building
  constants live in `domain/physics/building.py`; Bayesian Day-1 priors and
  calibration bounds live in `domain/twin/priors.py`.
- **Symmetrical HA I/O gates (`runtime/ha_reader.py` &
  `runtime/ha_actuator.py`):**
  - **Single-point `.states` reader:** Across `runtime/` and top-level
    integration/platform files, only `runtime/ha_reader.py` accesses `.states`.
    Outside `runtime/`, only the historian modules `telemetry/accumulator.py`
    and `telemetry/backfill.py` read `.states`.
  - **Single-point physical actuator writer:** Only `runtime/ha_actuator.py` may
    issue heating, valve, EC-pump, DHW operating-mode, split-AC, or Sonoff
    `hass.services.async_call` calls, all gated behind `active_control=True` and
    four physical failure barriers. Outside `ha_actuator.py`, only
    `input_boolean`/`logbook` calls in `runtime/coordinator.py` and read-only
    (`return_response=True`) calls in `runtime/forecast_fetcher.py` may invoke
    `async_call`.
  - **Heat-pump & mode safety:** Panasonic/HeishaMon on/off and operating mode
    are driven directly via `wp_heatpump_state_switch` (soft-standby, keeping
    Bi-bloc `anti_freeze_mode` enabled) and `wp_operating_mode` (`Heat only` /
    `DHW only`, never `Heat+DHW`). Z1 `climate` and DHW `water_heater` are used
    strictly for `set_temperature` and state reads. See
    [`runtime/README.md`](runtime/README.md).
- **Single-point `domain/calibration/` isolation
  (`test_single_point_calibration_isolation`):** Outside `domain/calibration/`
  (the isolated offline batch package), only `runtime/maintenance.py` and
  `telemetry/telemetry_export.py` (strictly `calibration.preprocessing` only,
  100% read-only) may import `domain/calibration/`. `domain/twin/` (the 6-module
  online 5m estimator package) and `runtime/bootstrap.py` carry zero
  `episode_bank` / `SeasonalEpisodeBank` references. See
  [`domain/calibration/README.md`](domain/calibration/README.md) and
  [`domain/twin/README.md`](domain/twin/README.md).
- **Task, typing & translation hygiene:** Background tasks must use Home
  Assistant's config-entry task API (no raw `create_task` or `ensure_future`).
  `tests/check_flake8_async.py` enforces bare and qualified `ASYNC200` guards
  for all 6 heavy `domain/calibration/pipeline.py` functions
  (`compute_calibration_plan`, `compute_48h_replay`, `replay_48h_from_columns`,
  `compute_14d_evaluation_reports`, `refresh_14d_evaluation`, `run_calibration`)
  plus `*.from_state_dict`. To enforce clean contracts, platforms and
  diagnostics forbid untyped `getattr(..., 'last_*')`, `domain/` forbids
  `getattr(twin, ...)`, and `config_flow.py` forbids `except ImportError`
  fallback stubs.
- **Localization & privacy hygiene:** `strings.json` matches
  `translations/en.json` byte-for-byte with full key parity against
  `translations/nl.json`, and tracked files are scanned to prevent PII, hardware
  IDs, LAN IPs, and exact coordinates.

## 2. Main Integration Units

- **Setup, config & schema (`__init__.py`, `const.py`, `house_config.py`,
  `config_flow.py`):** In `__init__.py`, `async_setup` registers
  integration-level services and `async_setup_entry` starts the coordinator plus
  an option-update listener (shutting down cleanly if setup fails).
  `config_flow.py` handles single-instance onboarding and a 4-menu `OptionsFlow`
  (`zones`, `hydraulics`, `comfort_and_seasons`, `hardware_limits`) with
  non-destructive merge semantics. Beneath them, `const.py` serves as the
  zero-HA shared leaf defining identifiers, status bitmask flags, retention/flow
  bounds, and the canonical SQLite telemetry schema.
- **Devices & platforms (`device_info.py`, `entity.py`, and the HA platforms):**
  The device tree models 1 Hub, 1 DHW sub-device, and 9 Zone sub-devices linked
  via `via_device_id`, exposing entities across `climate`, `sensor`,
  `binary_sensor`, `button`, `switch`, `datetime`, `select`, and `number`. UI
  state flows one way: `OptionsFlow` and entity mutators update
  `coordinator.py`, which publishes a frozen `CoordinatorSnapshot` consumed by
  the platforms and `status_formatting.py`. Through this snapshot, the Hub
  status sensor exposes `primary_activity`, `secondary_activity`, and
  `execution_details` (including `harvest_zones`), while zone `climate` entities
  surface active `BUFFER_HARVEST`. For safety and determinism, all platforms set
  `PARALLEL_UPDATES = 0` and assign deterministic `entity_id` slugs, while
  `actieve_sturing` intentionally avoids `RestoreEntity` and fails safe to
  `False` until confirmed.
- **Services & diagnostics (`services.py`, `diagnostics.py`):**
  `betonbatterij.get_telemetry_snapshot` is an admin-only
  `SupportsResponse.ONLY` service registered in `async_setup`. Because it
  resolves the loaded config entry dynamically, integration reloads never break
  its registration. It returns a gzip+base64 columnar snapshot from SQLite
  (`include_episode_bank=True` encodes a valid empty
  `SeasonalEpisodeBank().to_dict()` in `json_gzip_b64` on fresh install;
  `include_episode_bank=False` sets `episode_bank` to `null` and skips loading
  `episode_store`). Separately, `diagnostics.py` emits a JSON-sanitized,
  redacted snapshot where `TO_REDACT` strips coordinates, unique and entity IDs,
  schedule entity IDs, and optional API keys.

## 3. Local Entity Override Contract (`betonbatterij_local.json`)

Tracked repository files contain zero real site entity IDs or personal room
names; instead, site-specific bindings live outside `custom_components/` in
`betonbatterij_local.json`:

- At startup, `BetonBatterijCoordinator` reads
  `hass.config.path("betonbatterij_local.json")` via
  `house_config.load_house_config()`, falling back cleanly to generic
  placeholder defaults if the file is absent.
- Top-level `"entities"` overrides fields on `HouseEntityConfig` (including
  optional nullable sensors, forecast config-entry/entity bindings,
  `bg_manifold_return_offset_c`, and PV geometry fields); keys prefixed with `_`
  are ignored as comments.
- `"entities.zone_valves"` overrides per-zone valve entity lists using canonical
  zone keys.
- Top-level `"room_sensors"` accepts an object containing `temp_entity_id`,
  optional `humidity_entity_id`, positive `resolution_c` (commonly `0.01` or
  `0.1`), and optional sensor-swap history (`pre_swap_temp_entity_id`,
  `swap_timestamp_utc`) for backfill continuity.
- `diagnostics.py` exposes only `"local_config_loaded": bool(...)` alongside
  redacted telemetry, never raw entity-ID mappings.
