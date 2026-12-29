# Home Assistant Runtime (`custom_components/betonbatterij/runtime/`)

## 1. Purpose & Layer Boundary

`runtime/` connects Home Assistant event streams, forecast services, `.storage`
JSON persistence, and physical actuator services to the `telemetry/` historian
layer and the pure-Python `domain/` layer.

- **Owns (13 modules):** Multi-rate coordinator scheduling (`1 min` execution,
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

`runtime/__init__.py` has zero eager barrel exports, intra-package imports form
a strictly acyclic DAG with `ha_reader.py` as a pure leaf (zero intra-`runtime/`
imports, even under `TYPE_CHECKING`), and top-level root/platform modules
(`custom_components/betonbatterij/*.py`) may import from `runtime/` exclusively
from `{"coordinator", "snapshot", "status_formatting"}`. Legacy `_ha_compat.py`
has been removed (HA modules import `homeassistant.*` directly; offline unit
tests supply lightweight stubs via `tests/_ha_stubs.py`).

______________________________________________________________________

## 2. Subsystems Overview (13 Modules)

- **Live state, forecasts & watchdog (`ha_reader.py`, `forecast_fetcher.py`,
  `watchdog.py`, `clock.py`):** `ha_reader.py` is a pure leaf module (zero
  intra-`runtime/` imports) and the single-point `.states` reader for `runtime/`
  and root/platform modules (single-pass O(1) live telemetry reads); paired with
  concurrent rate-limited service fetching (`energyzero`, optional `jeroen.nl`
  15-minute bare-EPEX forecast overlay with HTTP `403`/`429` handling and key
  redaction, `weather`, `forecast_solar` \<= 1x/h, `schedule`, `workday`), NTP
  jump guarding, and resolution-aware sensor staleness/Repairs detection.
- **Orchestration & persistence (`coordinator.py`, `twin_runtime.py`,
  `execution_runner.py`, `planning_runner.py`, `persistence.py`, `snapshot.py`,
  `status_formatting.py`):** Multi-rate scheduling (`1 min` / `5 s` drain /
  `5 min` / `15 min`), callback-free Layer-1 digital-twin runtime
  (`twin_runtime.py` owning `engine`, `persistence`, `telemetry_store`,
  `accumulator`, `clock_guard`, `last_raw_row`, `flow_rates_l_min`, `entities`,
  `room_sensors`, `_lock` + `_maintenance_waiters` behind
  `maintenance_session()` and scoped `TwinMaintenanceSession`, `_5m_tick_done`
  managed by `async_run_5m_tick()` / awaited by `async_drain_5m_tick()`, and
  `TwinRestoreResult` returned by `async_restore_layer1()`), callback-free
  Timescale-1 execution runner (`execution_runner.py` with
  `ExecutionRunner.session()`, scoped `ExecutionSession`, deferred live restore,
  post-apply dispatch confirmation, KPI/mode stepping, and MHI-override
  clearing), callback-free Timescale-3 receding-horizon planning runner
  (`planning_runner.py` with `PlanningRunner.session()`, optimistic input
  versioning, stale forecast-cache reconciliation, lockout recovery replan
  detection, and last-plan outputs while debounce timers and task spawning stay
  on `coordinator.py`), frozen `CoordinatorSnapshot` publishing to HA platforms
  (exposing `primary_activity`, `secondary_activity`, and `execution_details`
  with `harvest_zones` on the Hub status sensor, plus `BUFFER_HARVEST` display
  on harvesting zone `climate` entities), and 4-store persistence (`.storage`
  JSON stores `betonbatterij.state`, `betonbatterij.episode_bank`,
  `betonbatterij.runtime_state`, plus delegation to `HATelemetryStore` in
  `telemetry/telemetry_db.py`).
- **Actuation & maintenance (`ha_actuator.py`, `maintenance.py`):** Single-point
  physical `hass.services.async_call` writer (`ActuatorAdapter` with four
  physical barriers), and `MaintenanceRunner` (owning `_export_lock` and
  `_closed`, speaking strictly to `TwinRuntime` + `HomeAssistant` with zero
  `coordinator` imports and zero `hass.services.async_call` calls) for off-loop
  calibration, backfill orchestration, 14-day hindcast refresh, and diagnostic
  export/snapshot job coordination (returning frozen outcome dataclasses while
  `coordinator.py` runs publish -> flush -> logbook, and delegating storage and
  wire codecs to `telemetry/`).

______________________________________________________________________

## 3. Concurrency & Executor Discipline

- **Lock hierarchy:** Documented directly on `BetonBatterijCoordinator` in
  `coordinator.py`: `BetonBatterijCoordinator` owns zero domain locks (only
  `_shutdown_lock`, which guards idempotent teardown while `async_shutdown()`
  runs component drains and flushes beneath it). All 6 component-owned locks are
  strictly flat and never nested with one another: `TwinRuntime._lock` (acquired
  by `MaintenanceRunner` via `maintenance_session()` with waiter priority; live
  5-minute ticks skip without clearing the accumulator while it is held or
  requested), `MaintenanceRunner._export_lock` (leaf), `ExecutionRunner._lock`
  in `execution_runner.py`, `PlanningRunner._lock` in `planning_runner.py`,
  `RuntimeStateStore._save_lock`, and `BetonBatterijPersistence._save_lock` in
  `persistence.py`.
- **Executor-offloaded CPU & SQLite I/O (`persistence.py`, `twin_runtime.py`,
  `planning_runner.py`, `maintenance.py`, `coordinator.py`, plus
  `telemetry/telemetry_db.py`):**
  - `BetonBatterijPersistence.async_load_all()` loads `state`, `episode_bank`,
    and `HATelemetryStore.async_initialize()` concurrently via
    `asyncio.gather()`, validating/evolving the SQLite schema and reading
    startup `TelemetryStats` + latest row off the event loop.
  - Live 5-minute ticks persist via `HATelemetryStore.async_append_row()`, flush
    non-critical dirty `runtime_state` (critical/UI saves remain immediate), and
    flag elapsed intervals > `330 s` with `FLAG_GAP_BRIDGED` (bridging restart
    gaps without a boot-time synthetic write). 6-hour maintenance prunes via
    `HATelemetryStore.async_prune_old_rows()`, catching `TelemetryStorageError`
    so transient SQLite lock contention never aborts the live control loop. See
    [`../telemetry/README.md`](../telemetry/README.md) for SQLite connection,
    WAL, schema-evolution, and corruption-quarantine invariants.
  - Heavy domain work (`get_columns(RINGBUFFER_ROWS)`, 48 h replay,
    `compute_calibration_plan()`, 14-day hindcast, export/snapshot encoding, and
    `run_planning_pipeline()`) runs off the event loop.
- **Prompt shutdown:** `async_shutdown()` sets `_is_shut_down = True` and calls
  `self._planner.close()`, `self._twin.mark_closing()`, and
  `self._maintenance.close()` before acquiring `_shutdown_lock`, cancels
  registered timers and background startup tasks (allowing any in-flight `5 s`
  pump-drain follow-up to finish), drains `ExecutionRunner._lock` (via
  `self._executor.session()`) and awaits `self._twin.async_drain_5m_tick()`
  (draining any in-flight 5-minute commit without waiting for maintenance)
  before snapshotting runtime state, and flushes dirty `.storage` JSON stores
  (`TwinRuntime.async_flush()` intentionally runs even after `mark_closing()`).

______________________________________________________________________

## 4. Key Operational Invariants

- **Single-point `.states` reader (`ha_reader.py`):** AST-enforced pure leaf
  inside `runtime/` (zero intra-`runtime/` imports, even under `TYPE_CHECKING`)
  and the exclusive `.states` reader across `runtime/` and top-level
  `custom_components/betonbatterij/*.py` root/platform modules (outside
  `runtime/`, only the two lower-layer historian modules
  `telemetry/accumulator.py` and `telemetry/backfill.py` read `.states`).
- **Single-point physical `hass.services.async_call` writer & 4 physical
  barriers (`ha_actuator.py`):**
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
