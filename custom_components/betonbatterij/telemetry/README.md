# Telemetry, Backfill & SQLite Storage (`custom_components/betonbatterij/telemetry/`)

## 1. Purpose & Layer Boundary

`telemetry/` owns BetonBatterij's self-contained 5-minute historian pipeline:
sub-5-minute signal aggregation, 10-day raw Recorder + 90-day Long-Term
Statistics (LTS) cold-start backfill, dedicated SQLite storage
(`/config/betonbatterij.db`), and diagnostic CSV/JSON/snapshot export.

- **Strict one-way layer (`ha_bridge -> telemetry -> domain`):** Modules in
  `telemetry/` may import only `domain/`, `const.py`, `house_config.py`, Python
  stdlib, and Home Assistant event/Recorder helpers — **never** `ha_bridge/`
  (not even under `TYPE_CHECKING`), and top-level root/platform modules
  (`custom_components/betonbatterij/*.py`) never import `telemetry/` directly.
- **Zero barrel imports & acyclic DAG:** `telemetry/__init__.py` contains zero
  imports, and intra-package runtime imports form a strict DAG, enforced by AST
  guards in `tests/test_architectural_boundaries.py`.
- **Single-point `sqlite3` exclusivity:** `telemetry/telemetry_db.py` is the
  only production module in `custom_components/betonbatterij/` permitted to
  import `sqlite3` (`"requirements": []`, 100% Python stdlib).

______________________________________________________________________

## 2. Modules Overview (6 Modules)

- **`row_utils.py`:** Pure-Python canonical 60-column row construction
  (`make_empty_raw_row`), estimator output merging
  (`apply_engine_outputs_to_row`), and HeishaMon 3-way valve normalization
  (`parse_threeway_valve`). Zero `homeassistant.*` imports.
- **`accumulator_core.py`:** Pure-Python sub-5-minute time-weighted integrators
  (`StepSignalAccumulator`, `WaxValveTracker`, `HydraulicPowerAccumulator`),
  `WindowAccumulatorCore`, `WindowCloseResult`, `collect_watched_entity_ids`,
  and unit/mode conversion helpers shared by live ingestion and Recorder
  backfill. Zero `homeassistant.*` imports.
- **`accumulator.py`:** Thin Home Assistant event-bus adapter
  (`HAWindowAccumulator`) subscribing to watched entity state changes and
  delegating integration and window closing to `WindowAccumulatorCore`.
- **`backfill.py`:** Cold-start Recorder & LTS backfill
  (`async_fetch_recorder_backfill_data`, `reconstruct_backfill_rows`), replaying
  up to 90 days of hourly/5-min LTS statistics and 10 days of raw state events
  onto a strict 300 s UTC grid without blocking HA startup.
- **`telemetry_db.py`:** Dedicated stdlib `sqlite3` storage
  (`TelemetryDatabase`, `HATelemetryStore`, `TelemetryStats`,
  `TelemetryStorageError`) serving as the single source of truth on disk with no
  duplicate in-memory row buffer.
- **`telemetry_export.py`:** Atomic Syncthing-safe disk export of 31-column
  `telemetry_5m.csv` + `fit_report.json` (`export_csv_and_report`,
  `export_engine_diagnostics`) and PII-redacted gzip+base64 columnar binary
  snapshot encoding/decoding (`encode_telemetry_snapshot`,
  `decode_telemetry_snapshot`).

______________________________________________________________________

## 3. SQLite Storage & Operational Invariants

- **Short-lived executor connections (`telemetry_db.py`):** File-backed
  `TelemetryDatabase` opens short-lived `sqlite3` connections per executor
  operation (`journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=5000`,
  `temp_store=MEMORY`). Writes serialize under an internal `threading.Lock`,
  while WAL reads run without holding the write lock so external SQLite Web
  edits (followed by reload), `VACUUM`, and Home Assistant backups never hit
  stale handles or lock contention. Event-loop code reads cached
  `TelemetryStats` (`row_count`, `oldest_ts_utc`, `latest_ts_utc`) in O(1).
- **60-column schema, evolution & 90-day retention:** Table `telemetry` in
  `/config/betonbatterij.db` stores 60 columns (`ts_utc INTEGER PRIMARY KEY`,
  `flags INTEGER`, 58 `REAL` columns mapping `NaN` ↔ SQL `NULL`). Startup runs
  `PRAGMA quick_check` and case-insensitive additive schema evolution
  (`ALTER TABLE telemetry ADD COLUMN`) for missing columns. Explicit 90-day
  retention pruning (`DELETE FROM telemetry WHERE ts_utc < ?`, governed by
  `TELEMETRY_RETENTION_DAYS` / `RINGBUFFER_DAYS = 90`,
  `RINGBUFFER_ROWS = 25,920`) runs via `HATelemetryStore.async_prune_old_rows()`
  during 6-hour maintenance.
- **Corruption quarantine & `TelemetryStorageError` boundary:** Corrupt
  databases (`SQLITE_CORRUPT`, `SQLITE_NOTADB`, or failed `PRAGMA quick_check`)
  are quarantined together with `-wal`/`-shm`/`-journal` sidecars to
  `.corrupt.<ts>` before recreating a fresh database. All public
  `TelemetryDatabase` methods (`initialize`, `append_row`, `append_rows`,
  `get_columns`, `prune_old_rows`) wrap `sqlite3.Error` into
  `TelemetryStorageError` (preserving `__cause__`), keeping SQLite internals
  strictly encapsulated while letting callers like `ha_bridge/coordinator.py`
  handle transient lock errors explicitly.
- **Topology & raw column parity (`accumulator_core.py`, `accumulator.py`,
  `backfill.py`):** Both live aggregation (`HAWindowAccumulator`) and 10-day raw
  Recorder backfill run through `WindowAccumulatorCore`. Buffer top/bottom
  boundary columns (`t_buf_top_start/end_c`, `t_buf_bot_start/end_c`) remain raw
  in SQLite so dynamic `BufferSensorOffsets` apply cleanly once downstream in
  `domain/twin/`; `t_bg_ret_c` pre-applies `bg_manifold_return_offset_c` on
  ingestion; `p_prim_th_w` records `hyd.p_prim_raw_w` under `FLAG_DHW_TANK` so
  DHW COP fitting retains thermal output while `domain/twin/hydraulics.py`
  zeroes CV buffer injection.
