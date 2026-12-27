# Home Assistant Bridge (`custom_components/betonbatterij/ha_bridge/`)

## 1. Purpose & Layer Boundary

`ha_bridge/` connects Home Assistant event streams, Recorder/Long-Term
Statistics (LTS) history, forecast services, `.storage` + SQLite
(`/config/betonbatterij.db`) persistence, and physical actuator services to the
pure-Python `domain/` layer.

- **Owns:** Multi-rate coordinator scheduling (`1 min` execution, `5 min` twin
  tick, `15 min` planning, `6 h` evaluation & SQLite retention pruning, weekly
  calibration), sub-5-minute signal aggregation, wall-clock jump guarding,
  4-store persistence (3 `.storage` JSON stores + `/config/betonbatterij.db`),
  cold-start Recorder/LTS backfill, forecast service fetching, staleness/Repairs
  watchdog, executor-offloaded I/O, CSV/JSON/snapshot export, and single-point
  physical actuator dispatch.
- **Does NOT own:** Thermal RC discretization, Kalman/LM math, Carnot COP
  curves, block search, or heat-pump executor logic — all domain math lives in
  `domain/`.

`ha_bridge/__init__.py` has zero eager barrel exports, and legacy
`_ha_compat.py` has been removed (HA modules import `homeassistant.*` directly;
offline unit tests supply lightweight stubs via `tests/_ha_stubs.py`).

______________________________________________________________________

## 2. Subsystems Overview

- **Ingestion, backfill & SQLite telemetry (`accumulator.py`,
  `accumulator_core.py`, `backfill.py`, `telemetry_db.py`, `row_utils.py`):**
  Sub-5-minute integration and 10-day raw Recorder + 90-day LTS backfill both
  share the pure-Python `WindowAccumulatorCore`, writing 60-column rows directly
  to a dedicated stdlib `sqlite3` database at `/config/betonbatterij.db` (table
  `telemetry`, `ts_utc INTEGER PRIMARY KEY`, `NaN` ↔ SQL `NULL`, zero extra
  dependencies — `"requirements": []`) via `TelemetryDatabase`,
  `HATelemetryStore`, and `TelemetryStats`. SQLite on disk is the single source
  of truth (no duplicate in-memory row buffer; only lightweight `TelemetryStats`
  are cached on the event loop).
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
  `betonbatterij.episode_bank`, `betonbatterij.runtime_state`, plus the
  dedicated SQLite database `/config/betonbatterij.db` via `HATelemetryStore`).
- **Actuation, maintenance & export (`actuators.py`, `maintenance.py`,
  `telemetry_export.py`):** Single-point `ActuatorAdapter`, off-loop
  calibration/backfill/hindcast jobs, atomic CSV/JSON export, and PII-redacted
  `get_telemetry_snapshot` encoding (gzip+base64 columnar binary wire format
  read on demand from SQLite).

______________________________________________________________________

## 3. Concurrency & Executor Discipline

- **Lock hierarchy:** Documented directly on `BetonBatterijCoordinator` in
  `coordinator.py` (`_calibration_lock` R1 -> `{_planner_lock, _execution_lock}`
  R2 -> leaf locks `_window_apply_lock`, `_runtime_save_lock`,
  `_layer1_save_lock`, `_export_lock`).
- **Executor-offloaded CPU & SQLite I/O (`telemetry_db.py`, `persistence.py`,
  `maintenance.py`, `coordinator.py`):**
  - `BetonBatterijPersistence.async_load_all()` loads `state`, `episode_bank`,
    and `HATelemetryStore.async_initialize()` concurrently via
    `asyncio.gather()`, validating/evolving the SQLite schema and reading
    startup `TelemetryStats` + latest row off the event loop.
  - File-backed `TelemetryDatabase` opens short-lived `sqlite3` connections per
    executor operation (`WAL`, `synchronous=NORMAL`, `busy_timeout=5000`,
    `temp_store=MEMORY`). Writes serialize under an internal `threading.Lock`,
    while file-backed WAL reads execute without holding the write lock so
    external SQLite Web edits, `VACUUM`, and Home Assistant backups work cleanly
    without stale handles or lock contention.
  - Each 5-minute tick persists directly via
    `HATelemetryStore.async_append_row()` (`INSERT OR REPLACE`), while backfill
    reconstructs rows in staging and writes in one transaction via
    `TelemetryDatabase.append_rows()`. Event-loop code reads cached
    `TelemetryStats` (`row_count`, `oldest_ts_utc`, `latest_ts_utc`) in O(1)
    with zero disk I/O.
  - Heavy domain work (`get_columns(RINGBUFFER_ROWS)`, 48 h replay,
    `compute_calibration_plan()`, 14-day hindcast, export/snapshot encoding, and
    `run_planning_pipeline()`) runs off the event loop. `get_columns()` queries
    `ORDER BY ts_utc DESC LIMIT ?` via the `ts_utc` primary key and returns
    chronological columns (`oldest -> newest`) with SQL `NULL` (or empty text)
    decoded to `math.nan`.
- **Prompt shutdown:** `async_shutdown()` sets `_is_shut_down = True`, cancels
  registered timers and background startup tasks (allowing any in-flight `5 s`
  pump-drain follow-up to finish), drains `_execution_lock` and
  `_window_apply_lock` before snapshotting runtime state, and flushes dirty
  `.storage` JSON stores.

______________________________________________________________________

## 4. Key Operational Invariants

- **SQLite retention, schema evolution & corruption recovery
  (`telemetry_db.py`):** Table `telemetry` in `/config/betonbatterij.db` stores
  60 columns (`ts_utc INTEGER PRIMARY KEY`, `flags INTEGER`, 58 `REAL` columns
  mapping `NaN` ↔ SQL `NULL`) with direct per-5m-tick persistence. Explicit
  90-day retention pruning (`DELETE FROM telemetry WHERE ts_utc < ?`, governed
  by `TELEMETRY_RETENTION_DAYS` / `RINGBUFFER_DAYS = 90`,
  `RINGBUFFER_ROWS = 25,920`) runs during 6-hour maintenance via
  `HATelemetryStore.async_prune_old_rows()`. Startup runs `PRAGMA quick_check`,
  performs case-insensitive additive schema evolution
  (`ALTER TABLE telemetry ADD COLUMN`) for any missing columns, and quarantines
  a corrupt `.db` (along with `-wal`/`-shm`/`-journal` sidecars) to
  `.corrupt.<ts>` only on genuine SQLite corruption (`SQLITE_CORRUPT`,
  `SQLITE_NOTADB`, or failed `quick_check`) before recreating a fresh database.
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
- **Topology & raw column parity (`accumulator_core.py`, `accumulator.py`,
  `backfill.py`):** Both live aggregation (`HAWindowAccumulator`) and 10-day raw
  Recorder backfill run through `WindowAccumulatorCore` in
  `accumulator_core.py`. Buffer top/bottom boundary columns
  (`t_buf_top_start/end_c`, `t_buf_bot_start/end_c`) remain raw in the SQLite
  `telemetry` table so dynamic `BufferSensorOffsets` apply cleanly once
  downstream in `domain/twin/`; `t_bg_ret_c` pre-applies
  `bg_manifold_return_offset_c` on ingestion; `p_prim_th_w` records
  `hyd.p_prim_raw_w` under `FLAG_DHW_TANK` so DHW COP fitting retains thermal
  output while `domain/twin/hydraulics.py` zeroes CV buffer injection.
