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
  curves, block search, or heat-pump executor logic — all domain math lives in
  `domain/`.

`ha_bridge/__init__.py` has zero eager barrel exports, and legacy
`_ha_compat.py` has been removed (HA modules import `homeassistant.*` directly;
offline unit tests supply lightweight stubs via `tests/_ha_stubs.py`).

______________________________________________________________________

## 2. Subsystems Overview

- **Ingestion, backfill & ringbuffer (`accumulator.py`, `accumulator_core.py`,
  `backfill.py`, `storage_ring.py`, `row_utils.py`):** Sub-5-minute integration
  and 10-day raw Recorder + 90-day LTS backfill both share the pure-Python
  `WindowAccumulatorCore`, writing 60-column rows into a `~6.46 MiB`
  `ColumnarRingBuffer` backed by 14 rotating weekly `Store` chunks.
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
  `.storage` persistence (`betonbatterij.state`, `betonbatterij.episode_bank`,
  14 weekly ringbuffer chunks, and `betonbatterij.runtime_state`).
- **Actuation, maintenance & export (`actuators.py`, `maintenance.py`,
  `telemetry_export.py`):** Single-point `ActuatorAdapter`, off-loop
  calibration/backfill/hindcast jobs, atomic CSV/JSON export, and PII-redacted
  telemetry snapshot encoding.

______________________________________________________________________

## 3. Concurrency & Executor Discipline

- **5-lock hierarchy:** Documented directly on `BetonBatterijCoordinator` in
  `coordinator.py` (`_calibration_lock` R1 -> `{_planner_lock, _execution_lock}`
  R2 -> leaf save locks `_runtime_save_lock` / `_layer1_save_lock`).
- **Executor-offloaded CPU & RingBuffer I/O (`storage_ring.py`,
  `persistence.py`, `maintenance.py`, `coordinator.py`):**
  - `BetonBatterijPersistence.async_load_all()` loads `state`, `episode_bank`,
    and all 14 weekly chunk stores concurrently via `asyncio.gather()`, then
    decodes chunks and recomputes cursors off the event loop.
  - `HARingBufferStore.async_save_dirty()` copies raw chunk bytes and clears
    `dirty_slots` synchronously before offloading `zlib`/`base64` compression to
    the executor (restoring `dirty_slots` on error or `CancelledError`).
  - Heavy domain work (`get_columns(RINGBUFFER_ROWS)`, 48 h replay,
    `compute_calibration_plan()`, 14-day hindcast, export/snapshot encoding, and
    `run_planning_pipeline()`) runs off the event loop.
    `get_columns(max_rows=1)` walks backward from `(_write_idx - 1) % capacity`
    in O(1) when timestamps are monotonic (falling back to a full sort only
    after non-monotonic inserts).
- **Prompt shutdown:** `async_shutdown()` sets `_is_shut_down = True`, cancels
  registered timers and background startup tasks (allowing any in-flight `5 s`
  pump-drain follow-up to finish), drains `_execution_lock` before snapshotting
  runtime state, and then flushes dirty storage.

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
