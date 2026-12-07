# Home Assistant Bridge (`custom_components/betonbatterij/ha_bridge/`)

## 1. Purpose & Layer Boundary

`ha_bridge/` connects Home Assistant event streams, Recorder/Long-Term
Statistics (LTS) history, forecast services, `.storage` persistence, and
physical actuator services to the pure-Python `domain/` layer.

- **Owns:** Multi-rate coordinator scheduling (`1 min` execution, `5 min` twin
  tick, `15 min` planning, `6 h` evaluation, weekly calibration), sub-5-minute
  signal aggregation, wall-clock jump guarding, 4-store persistence, cold-start
  Recorder/LTS backfill, forecast service fetching, staleness/Repairs watchdog,
  executor-offloaded I/O, CSV/JSON/snapshot export, and single-point physical
  actuator dispatch.
- **Does NOT own:** Thermal RC discretization, Kalman/LM math, Carnot COP
  curves, block search, or hardware FSM logic — all domain math lives in
  `domain/`.

`ha_bridge/__init__.py` has zero eager barrel exports, and legacy
`_ha_compat.py` has been removed (HA modules import `homeassistant.*` directly;
offline unit tests supply lightweight stubs via `tests/_ha_stubs.py`).

______________________________________________________________________

## 2. Module Map (17 Modules)

### Pure-Python / HA-Light Core Modules (8)

| Module                 | Owns                                                                                                                                                                                                                                                                                                    |
| :--------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `row_utils.py`         | Canonical 60-column row factory (`make_empty_raw_row`: `2` uint32 + `58` float32), `OFFLINE_HA_STATES`, `parse_threeway_valve`, `apply_engine_outputs_to_row`, and rotameter flow clamping.                                                                                                             |
| `clock.py`             | Pure-Python wall-clock jump guard (zero HA imports): `ClockJumpGuard` (`MIN_PLAUSIBLE_UTC_EPOCH`, NTP jump protection and `time.monotonic()` step durations), used by `coordinator.py`.                                                                                                                 |
| `accumulator_core.py`  | Zero-HA-import sub-5-minute integrators and window core: `StepSignalAccumulator`, `WaxValveTracker` (`228 s` stroke), `HydraulicPowerAccumulator`, `WindowAccumulatorCore` (`entities.zone_valves`, glitch-resistant 5m mode flags), `collect_watched_entity_ids`, and unit/mode converters.            |
| `execution_helpers.py` | Pure stateless 1-minute & planning helpers (zero HA imports, reused by `tests/sim_harness.py`): `prune_expired_runtime`, `patch_1m_intent`, `build_startup_hold_intent`, and `resolve_active_cv_state`.                                                                                                 |
| `storage_ring.py`      | `ColumnarRingBuffer` (`array('I')`/`array('f')`, `~6.46 MiB` RAM for `28,224 × 60 × 4 bytes`, O(1) `get_columns(max_rows=1)` via `_last_written_idx`, `zlib` + dual `crc32` + `base64` chunks) and `HARingBufferStore` (14 rotating weekly `Store` files with executor-offloaded compression/decoding). |
| `snapshot.py`          | Frozen `CoordinatorSnapshot` DTO read by all 8 HA platforms (including `MappingProxyType` on `zone_live_states` and `@property active_override_zones`).                                                                                                                                                 |
| `status_formatting.py` | Dutch UI status summaries, plan-slot presentation, active-problem formatting, and dynamic `watchdog_fallback_t_sup_c` messaging extracted from `sensor.py`.                                                                                                                                             |
| `telemetry_export.py`  | Atomic `.tmp -> flush -> fsync -> os.replace` export of 31-column `telemetry_5m.csv` + `fit_report.json` and PII-redacted gzip+base64 wire codec (`encode_telemetry_snapshot` / `decode_telemetry_snapshot`).                                                                                           |

### Async Home Assistant Adapters & Orchestration (9)

| Module                | Owns                                                                                                                                                                                                                                                                                                                                       |
| :-------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `accumulator.py`      | Thin (~138-LOC) HA event-bus adapter (`HAWindowAccumulator`) subscribing to watched entity state-change events and delegating pure sub-5-minute integration and 60-column row assembly to `WindowAccumulatorCore` in `accumulator_core.py`.                                                                                                |
| `ha_state_reader.py`  | Single-pass O(1) event-loop reader (`read_live_bundle`) populating `ExecutionTelemetry`, `ZoneLiveState`, and `DhwLiveState` (`600 s` DHW sensor freshness).                                                                                                                                                                               |
| `forecast_fetcher.py` | Concurrent HA service fetcher (`energyzero`, `weather`, `forecast_solar`, `schedule`, `workday`) with unconditional `<= 1x/h` Forecast.Solar rate-limiting (`CancelledError`-safe) and per-source error isolation.                                                                                                                         |
| `persistence.py`      | `BetonBatterijPersistence` (parallel `asyncio.gather` load across `betonbatterij.state`, `betonbatterij.episode_bank`, and 14 weekly ringbuffer chunks) + `RuntimeStateStore` (`betonbatterij.runtime_state`, fail-safe `active_control=False`).                                                                                           |
| `backfill.py`         | Non-blocking cold-start Recorder (10 d raw via `WindowAccumulatorCore`) and LTS (10..90 d statistics) backfill; snapshots `hass.states` units on the event loop before querying Recorder off-loop.                                                                                                                                         |
| `watchdog.py`         | Resolution-aware Zigbee staleness & frozen-sensor latching, missing-entity offline detection, seasonal HA Repairs management, and NTP-safe monotonic timers.                                                                                                                                                                               |
| `actuators.py`        | Single-point `ActuatorAdapter` gated on `active_control`, hard `[24, 34] °C` Z1 clamp, 20 s apply budget, 4 physical failure barriers, and failed-bucket rollback signals.                                                                                                                                                                 |
| `maintenance.py`      | Off-loop twin maintenance jobs: cold-start backfill, 3-phase MAP calibration, 14-day hindcast refresh, parameter rollback/reset, isolated CSV/JSON export, and telemetry snapshot assembly.                                                                                                                                                |
| `coordinator.py`      | `DataUpdateCoordinator[CoordinatorSnapshot]` orchestrator owning lifecycle, timer registry, 1-minute execution (plus 5 s pump-drain follow-up), 5-minute twin ticks, 15-minute receding-horizon planning (`2.0 s` debounce, optimistic concurrency versioning), UI mutators, presence sync, snapshot publishing, and the 5-lock hierarchy. |

______________________________________________________________________

## 3. Five-Lock Hierarchy & Executor Discipline

`BetonBatterijCoordinator` enforces a strict **5-lock hierarchy** (zero
`_processing_lock`!) to avoid deadlocks while keeping the HA event loop
responsive and allowing non-conflicting UI edits to run without waiting on
in-flight actuator I/O:

| Rank     | Lock                 | Protects / Serializes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| :------- | :------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **R1**   | `_calibration_lock`  | Outermost batch lock serializing cold-start backfill, 3-phase MAP calibration, 14-day evaluation refresh, parameter rollback, and Day-1 reset (`maintenance.py`).                                                                                                                                                                                                                                                                                                                                                                                                    |
| **R2**   | `_planner_lock`      | Serializes 15-minute receding-horizon planning ticks (`coordinator.py`). Independent of `_execution_lock` — never nested with it.                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| **R2**   | `_execution_lock`    | Serializes 1-minute / 5 s drain execution ticks, active-control pause/cutover (`async_set_active_control`), MHI-clearing overrides (`serialize_execution=True`), and shutdown drain (`coordinator.py`). **Stays held** during `ActuatorAdapter.async_apply` (bounded by the 20 s total deadline budget) and failed-step rollback so overlapping ticks and active-control transitions serialize safely; non-conflicting UI edits run with `serialize_execution=False`, and `reconcile_repairs()` + `async_persist_runtime_state()` run **outside** `_execution_lock`. |
| **Leaf** | `_runtime_save_lock` | Serializes coalesced atomic writes to `betonbatterij.runtime_state` (`async_persist_runtime_state()`, always acquired outside `_execution_lock` so disk I/O never blocks execution or UI edits).                                                                                                                                                                                                                                                                                                                                                                     |
| **Leaf** | `_layer1_save_lock`  | Captures engine/episode snapshot inside the lock and serializes writes to `betonbatterij.state`, `betonbatterij.episode_bank`, and dirty weekly ringbuffer chunks.                                                                                                                                                                                                                                                                                                                                                                                                   |

### Executor-Offloaded CPU & RingBuffer I/O

- **RingBuffer load & save (`storage_ring.py`, `persistence.py`):**
  `BetonBatterijPersistence.async_load_all()` loads `state`, `episode_bank`, and
  all 14 weekly chunk stores concurrently via `asyncio.gather()`, then decodes
  all chunks and runs `recompute_cursors()` off the event loop in
  `hass.async_add_executor_job()`. `HARingBufferStore.async_save_dirty()` copies
  raw chunk bytes and clears `dirty_slots` synchronously before offloading
  `zlib`/`base64` compression to the executor and awaiting `Store.async_save`
  (restoring `dirty_slots` on error or `CancelledError`).
- **Maintenance & planning (`maintenance.py`, `coordinator.py`):**
  `get_columns(RINGBUFFER_ROWS)` (25,920 rows), 48-hour Kalman replay,
  `DigitalTwinEngine.compute_calibration_plan()`, 14-day hindcast evaluation,
  `export_engine_diagnostics()`, `encode_telemetry_snapshot()`, and
  `planning_pipeline.run_planning_pipeline()` all execute off the event loop.
  `get_columns(max_rows=1)` reads `_last_written_idx` in O(1) without scanning
  the 28,224-row physical ring.
- **Prompt shutdown:** `async_shutdown()` sets `_is_shut_down = True`, cancels
  registered timers and background startup tasks (allowing any in-flight drain
  follow-up to finish), drains `_execution_lock` before snapshotting runtime
  state, and then flushes dirty storage.

______________________________________________________________________

## 4. Key Operational Invariants

- **Physical capacity vs. logical lookback (`storage_ring.py`):** 14 rotating
  weekly chunks (`14 × 2,016 = 28,224` rows = 98 days) guarantee that the active
  write week never overwrites the oldest rows of the 90-day (`25,920`-row)
  logical query window. Corrupt chunks are zero-recovered per slot without
  blocking startup.
- **Single-point actuator gate & 4 physical barriers (`actuators.py`):**
  `ActuatorAdapter.async_apply(..., active_control=False)` performs strictly 0
  HA service calls. Under `active_control=True`, `wp_z1_target_cmd` is hard
  clamped to `[24, 34] °C` and four sequential barriers protect the hardware:
  1. **Barrier 1 (`sonoff_off` -> `dhw_start`):** Aborts WP DHW start if turning
     off the 2.8 kW Sonoff failed (Phase-2 breaker mutex).
  1. **Barrier 2 (`pump_off` -> `valves_close`):** Aborts valve closures if the
     EC pump failed to stop or still runs with no remaining open flow path.
  1. **Barrier 3 (`valves_open` -> `pump_on`):** Aborts EC pump start if opening
     valves failed and no online valve is already open.
  1. **Barrier 4 (`dhw_safe` -> `sonoff_on`):** Aborts energizing the Sonoff
     element if switching the WP away from DHW (`heat_only`) failed.
- **Topology & raw column parity (`accumulator_core.py`, `accumulator.py`,
  `backfill.py`):** Both live aggregation (`HAWindowAccumulator`) and 10-day raw
  Recorder backfill run through `WindowAccumulatorCore` in
  `accumulator_core.py`. Buffer top/bottom boundary columns
  (`t_buf_top_start/end_c`, `t_buf_bot_start/end_c`) remain raw in the
  ringbuffer so dynamic `BufferSensorOffsets` apply cleanly once downstream in
  `domain/twin/`; `t_bg_ret_c` pre-applies `bg_manifold_return_offset_c` on
  ingestion; `p_prim_th_w` records `hyd.p_prim_raw_w` under `FLAG_DHW_TANK` so
  DHW COP fitting retains thermal output while `domain/twin/hydraulics.py`
  zeroes CV buffer injection.
