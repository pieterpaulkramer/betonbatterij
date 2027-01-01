# Telemetry, Backfill & SQLite Storage (`custom_components/betonbatterij/telemetry/`)

## 1. Purpose & Layer Boundary

`telemetry/` owns BetonBatterij's self-contained 5-minute historian pipeline:
sub-5-minute signal integration, cold-start Recorder and Long-Term Statistics
(LTS) backfill, dedicated SQLite persistence (`/config/betonbatterij.db`), and
diagnostic CSV/JSON/snapshot exports.

- **Strict one-way layer (`runtime -> telemetry -> domain`):** Modules here may
  import only `domain/`, `const.py`, `house_config.py`, Python stdlib, and Home
  Assistant event/Recorder helpers. They never import `runtime/` (even under
  `TYPE_CHECKING`), and top-level `custom_components/betonbatterij/*.py` files
  never import `telemetry/` directly.
- **Zero barrel imports & acyclic DAG:** `telemetry/__init__.py` has zero
  imports and intra-package imports form a strict DAG, enforced by
  [`tests/test_architectural_boundaries.py`](../../../tests/test_architectural_boundaries.py).
- **Single-point `sqlite3` exclusivity:** `telemetry/telemetry_db.py` is the
  only production module permitted to import `sqlite3` (`"requirements": []`,
  100% Python stdlib).

______________________________________________________________________

## 2. Pipeline & Key Entrypoints

Live event streams and cold-start history both flow through the same core
integrator into SQLite, which feeds diagnostic exports and telemetry snapshots:

- **Shared integration core (`accumulator_core.py`, `row_utils.py`,
  `accumulator.py`):** `accumulator_core.py` and `row_utils.py` are pure Python
  (zero `homeassistant.*` imports) defining canonical row construction,
  HeishaMon 3-way valve normalization, unit/mode conversions, and sub-5-minute
  time-weighted integrators behind `WindowAccumulatorCore`. On top of them,
  `accumulator.py` (`HAWindowAccumulator`) acts as a thin HA event-bus adapter
  that subscribes to watched entities and delegates window closing to
  `WindowAccumulatorCore`.
- **Cold-start backfill (`backfill.py`):** On an empty database,
  `async_fetch_recorder_backfill_data()` and `reconstruct_backfill_rows()`
  replay up to `90` days of LTS (`RINGBUFFER_DAYS`) and `10` days of raw
  Recorder state events (`RAW_HISTORY_DAYS`) onto a strict `300 s` UTC grid off
  the event loop. Raw-history reconstruction reuses `WindowAccumulatorCore` for
  live-tick parity.
- **SQLite storage (`telemetry_db.py`):** `TelemetryDatabase` (wrapped for HA
  executor dispatch by `HATelemetryStore`) serves as the single source of truth
  on disk with no duplicate in-memory row buffer.
- **Exports & snapshot encoder (`telemetry_export.py`):** Exports write
  Syncthing-safe `telemetry_5m.csv` and `fit_report.json` atomically (`.tmp` →
  `flush()` → `fsync()` → `os.replace()`). `export_engine_diagnostics()` is 100%
  read-only; lazy 14-day evaluation refresh lives solely in
  `runtime/maintenance.py::_export_from_snapshot_sync()`. Outside `runtime/`,
  `telemetry_export.py` is the sole module permitted to import
  `domain/calibration/`, restricted strictly to read-only
  `calibration.preprocessing`. It also encodes redacted gzip+base64 columnar
  snapshots (`columnar_le_u32_f32_gzip_b64` plus `json_gzip_b64` episode bank)
  for `betonbatterij.get_telemetry_snapshot`: `encode_telemetry_snapshot()`
  encodes the supplied mapping to `json_gzip_b64` (or emits `null` when
  `episode_bank` is `None` or `include_episode_bank=False`). Lazy loading of
  `episode_store` and the empty `SeasonalEpisodeBank().to_dict()` fallback live
  solely in `runtime/maintenance.py::async_build_telemetry_snapshot()`.

______________________________________________________________________

## 3. SQLite Storage & Operational Invariants

- **Short-lived executor connections:** File-backed `TelemetryDatabase` opens a
  short-lived `sqlite3` connection per executor operation (`journal_mode=WAL`,
  `synchronous=NORMAL`, `busy_timeout=5000`, `temp_store=MEMORY`). Writes
  serialize under an internal `threading.Lock`, whereas WAL reads run without
  holding that lock so external SQLite tools, `VACUUM`, and Home Assistant
  backups avoid stale handles and lock contention. Event-loop code reads cached
  `TelemetryStats` (`row_count`, `oldest_ts_utc`, `latest_ts_utc`) in O(1).
- **Schema & 90-day retention:** Table `telemetry` stores the canonical schema
  from `const.py` (`ts_utc INTEGER PRIMARY KEY`, `flags INTEGER`, and float
  columns mapping `NaN` ↔ SQL `NULL`). At startup, `TelemetryDatabase` runs
  `PRAGMA quick_check` and `CREATE TABLE IF NOT EXISTS` (column changes require
  a manual reset or migration). During 6-hour maintenance,
  `HATelemetryStore.async_prune_old_rows()` calls `prune_old_rows()` to delete
  rows older than `TELEMETRY_RETENTION_DAYS` (`90` days) relative to the
  **newest stored row** (`stats.latest_ts_utc`).
- **Corruption quarantine & error boundary:** On `SQLITE_CORRUPT`,
  `SQLITE_NOTADB`, or a failed `PRAGMA quick_check`, sidecars (`-wal`, `-shm`,
  `-journal`) are quarantined to `.corrupt.<ts>` before the main database file
  so a fresh database never sits next to stale WALs. Across the public API, all
  `TelemetryDatabase` methods wrap `sqlite3.Error` into `TelemetryStorageError`
  (preserving `__cause__`), allowing callers such as `runtime/twin_runtime.py`
  to survive transient lock contention without aborting the live control loop.
- **Raw column & DHW power parity:**
  - *Buffer boundary temperatures:* `t_buf_top_start/end_c` and
    `t_buf_bot_start/end_c` remain raw in SQLite so dynamic
    `BufferSensorOffsets` apply once downstream in `domain/twin/hydraulics.py`
    and `domain/calibration/preprocessing.py`.
  - *Manifold return offset:* By contrast, `t_bg_ret_c` pre-applies
    `bg_manifold_return_offset_c` on ingestion.
  - *DHW primary power:* Under `FLAG_DHW_TANK`, `p_prim_th_w` keeps raw primary
    thermal power (`hyd.p_prim_raw_w`) so DHW COP fitting retains output;
    downstream, `domain/calibration/preprocessing.py` sets
    `threeway_room = (flags & FLAG_DHW_TANK) == 0` and
    `domain/twin/hydraulics.py` zeroes CV buffer injection when `threeway_room`
    is false.
