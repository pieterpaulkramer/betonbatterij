# Home Assistant Bridge (`custom_components/betonbatterij/ha_bridge/`)

## 1. Purpose & Layer Boundary

`ha_bridge/` connects Home Assistant event streams, forecast services,
`.storage` JSON persistence, and physical actuator services to the `telemetry/`
historian layer and the pure-Python `domain/` layer.

- **Owns (11 modules):** Multi-rate coordinator scheduling (`1 min` execution,
  `5 min` twin tick, `15 min` planning, `6 h` evaluation & SQLite retention
  pruning, weekly calibration), wall-clock jump guarding, live O(1) HA state
  reads, 4-store persistence orchestration (3 `.storage` JSON stores +
  `/config/betonbatterij.db` via `telemetry/`), forecast service fetching,
  staleness/Repairs watchdog, off-loop maintenance jobs, frozen UI snapshots &
  status formatting, and single-point physical actuator dispatch.
- **Does NOT own:** Sub-5-minute telemetry aggregation, Recorder/LTS backfill,
  SQLite storage, or CSV/JSON/snapshot wire codecs — those live in
  [`../telemetry/README.md`](../telemetry/README.md). Thermal RC discretization,
  Kalman/LM math, Carnot COP curves, block search, and heat-pump executor logic
  live in `domain/`.

`ha_bridge/__init__.py` has zero eager barrel exports, and legacy
`_ha_compat.py` has been removed (HA modules import `homeassistant.*` directly;
offline unit tests supply lightweight stubs via `tests/_ha_stubs.py`).

______________________________________________________________________

## 2. Subsystems Overview (11 Modules)

- **Live state, forecasts & watchdog (`ha_state_reader.py`,
  `forecast_fetcher.py`, `watchdog.py`, `clock.py`):** Single-pass O(1) live
  telemetry reads, concurrent rate-limited service fetching (`energyzero`,
  `weather`, `forecast_solar` \<= 1x/h, `schedule`, `workday`), NTP jump
  guarding, and resolution-aware sensor staleness/Repairs detection.
- **Orchestration & persistence (`coordinator.py`, `execution_helpers.py`,
  `persistence.py`, `snapshot.py`, `status_formatting.py`):** Multi-rate
  scheduling (`1 min` / `5 s` drain / `5 min` / `15 min`), stateless 1-min
  intent patching and runtime pruning (`execution_helpers.py`, reused by
  `tests/sim_harness.py`), optimistic planning versioning (re-runs planning if
  inputs or `param_epoch` changed mid-tick), frozen `CoordinatorSnapshot`
  publishing to HA platforms (exposing `primary_activity`, `secondary_activity`,
  and `execution_details` with `harvest_zones` on the Hub status sensor, plus
  `BUFFER_HARVEST` display on harvesting zone `climate` entities), and 4-store
  persistence (`.storage` JSON stores `betonbatterij.state`,
  `betonbatterij.episode_bank`, `betonbatterij.runtime_state`, plus delegation
  to `HATelemetryStore` in `telemetry/telemetry_db.py`).
- **Actuation & maintenance (`actuators.py`, `maintenance.py`):** Single-point
  `ActuatorAdapter` with four physical barriers, and off-loop calibration,
  backfill orchestration, 14-day hindcast refresh, and diagnostic
  export/snapshot job coordination (delegating storage and wire codecs to
  `telemetry/`).

______________________________________________________________________

## 3. Concurrency & Executor Discipline

- **Lock hierarchy:** Documented directly on `BetonBatterijCoordinator` in
  `coordinator.py` (`_calibration_lock` R1 -> `{_planner_lock, _execution_lock}`
  R2 -> leaf locks `_window_apply_lock`, `_runtime_save_lock`,
  `_layer1_save_lock`, `_export_lock`).
- **Executor-offloaded CPU & SQLite I/O (`persistence.py`, `maintenance.py`,
  `coordinator.py`, plus `telemetry/telemetry_db.py`):**
  - `BetonBatterijPersistence.async_load_all()` loads `state`, `episode_bank`,
    and `HATelemetryStore.async_initialize()` concurrently via
    `asyncio.gather()`, validating/evolving the SQLite schema and reading
    startup `TelemetryStats` + latest row off the event loop.
  - Live 5-minute ticks persist via `HATelemetryStore.async_append_row()` and
    6-hour maintenance prunes via `HATelemetryStore.async_prune_old_rows()`,
    catching `TelemetryStorageError` so transient SQLite lock contention never
    aborts the live control loop. See
    [`../telemetry/README.md`](../telemetry/README.md) for SQLite connection,
    WAL, schema-evolution, and corruption-quarantine invariants.
  - Heavy domain work (`get_columns(RINGBUFFER_ROWS)`, 48 h replay,
    `compute_calibration_plan()`, 14-day hindcast, export/snapshot encoding, and
    `run_planning_pipeline()`) runs off the event loop.
- **Prompt shutdown:** `async_shutdown()` sets `_is_shut_down = True`, cancels
  registered timers and background startup tasks (allowing any in-flight `5 s`
  pump-drain follow-up to finish), drains `_execution_lock` and
  `_window_apply_lock` before snapshotting runtime state, and flushes dirty
  `.storage` JSON stores.

______________________________________________________________________

## 4. Key Operational Invariants

- **Single-point actuator gate & 4 physical barriers (`actuators.py`):**
  `ActuatorAdapter.async_apply(..., active_control=False)` performs strictly 0
  HA service calls. Under `active_control=True`, Panasonic/HeishaMon on/off and
  operating mode are driven directly via `wp_heatpump_state_switch`
  (soft-standby, keeping Bi-bloc `anti_freeze_mode` enabled) and
  `wp_operating_mode` (`Heat only` / `DHW only`, never `Heat+DHW`), while Z1
  `climate` and DHW `water_heater` are used only for `set_temperature`.
  `wp_z1_target_cmd` is hard clamped to `[24, 34] °C`, `hp_off` executes in the
  initial safety-shutdown step (`sonoff_off` -> `hp_off` -> `pump_off`), ordered
  heat-pump buckets (`dhw_start`, `dhw_safe`, `z1_heat`) dispatch fail-fast on
  the first failed call, and four sequential barriers protect the hardware:
  1. **Barrier 1 (`sonoff_off` -> `dhw_start`):** Aborts WP DHW start if turning
     off the 2.8 kW Sonoff failed (Phase-2 breaker mutex).
  1. **Barrier 2 (`pump_off` -> `valves_close`):** Aborts valve closures if the
     EC pump failed to stop or still runs with no remaining open flow path.
  1. **Barrier 3 (`valves_open` -> `pump_on`):** Aborts EC pump start if opening
     valves failed and no online valve is already open.
  1. **Barrier 4 (`dhw_safe` -> `z1_heat`, `dhw_safe`/`hp_off` ->
     `sonoff_on`):** `dhw_safe` contains `select_option("Heat only")`
     (dispatched fail-fast) and blocks `z1_heat` (preventing unintended
     `DHW only` / `Heat+DHW`) if normalizing the operating mode fails, while
     `sonoff_on` (Phase-2 mutex) is blocked if either `dhw_safe` or `hp_off`
     failed. `dhw_target` (`water_heater.set_temperature`) runs in its own
     non-blocking bucket right after `dhw_safe` so a failed target write never
     blocks `z1_heat` or `sonoff_on`.
- **SQLite & raw column parity:** Documented in
  [`../telemetry/README.md`](../telemetry/README.md).
