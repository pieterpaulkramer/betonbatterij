# Home Assistant Runtime (`custom_components/betonbatterij/runtime/`)

## 1. Purpose & Layer Boundary

`runtime/` bridges Home Assistant event streams, forecast services, `.storage`
JSON persistence, and physical actuator services to the `telemetry/` historian
layer and the pure-Python `domain/` layer.

- **Owns:**
  - **Multi-rate scheduling:** `1 min` execution (with dynamic follow-up drain
    ticks when `step_plan.follow_up_delay_s > 0`), `5 min` twin tick, `15 min`
    planning, `6 h` retention pruning & 14-day evaluation refresh, and a Sunday
    `03:15` local calibration slot.
  - **HA I/O & health:** Live O(1) HA state reads, forecast fetching, wall-clock
    jump guarding, staleness/Repairs watchdog, and single-point physical
    actuator dispatch.
  - **State & UI:** Persistence orchestration across 3 `.storage` JSON stores
    plus SQLite (via `telemetry/`), off-loop maintenance jobs, frozen UI
    snapshots, and Dutch status formatting.
- **Does NOT own:** Sub-5-minute telemetry aggregation, Recorder/LTS backfill,
  SQLite storage, or CSV/JSON/snapshot wire codecs — those live in
  [`../telemetry/README.md`](../telemetry/README.md). Thermal physics, Kalman/LM
  math, COP curves, block search, and executor logic live in
  [`../domain/README.md`](../domain/README.md).

`runtime/__init__.py` has zero barrel exports. Intra-package imports form a
strictly acyclic DAG (including `TYPE_CHECKING` imports), with `ha_reader.py` as
a pure leaf (zero intra-`runtime/` imports). Top-level
`custom_components/betonbatterij/*.py` modules may import from `runtime/` only
from `{"coordinator", "snapshot", "status_formatting"}`.

______________________________________________________________________

## 2. Core Entrypoints & Data Flow

```mermaid
flowchart LR
    ha_in["HA States & Services"] --> reader["ha_reader.py & forecast_fetcher.py"]
    reader --> coord["coordinator.py"]
    coord --> twin["twin_runtime.py (5m tick & Digital Twin stores)"]
    coord --> exec_r["execution_runner.py (1m / drain loop)"]
    coord --> plan_r["planning_runner.py (15m horizon)"]
    coord --> maint["maintenance.py (backfill, calibration, exports)"]
    maint --> twin
    exec_r --> act["ha_actuator.py (single write gate)"]
    coord --> snap["snapshot.py & status_formatting.py"]
    snap --> ui["HA Platforms"]
```

- **Orchestration (`coordinator.py`):** A thin
  `DataUpdateCoordinator[CoordinatorSnapshot]` manages lifecycle, timers,
  presence sync, UI mutators, debounced replans, logbook entries, and Repairs
  reconciliation. It registers UTC `1 min`, `5 min`, and `15 min` ticks
  alongside local `00:15`/`06:15`/`12:15`/`18:15` maintenance callbacks. A daily
  local `03:15` callback checks the calibration slot, running calibration only
  on Sundays when `auto_calibrate_enabled` is true and the system is not in
  summer/cooling.
- **Isolated runners (`twin_runtime.py`, `execution_runner.py`,
  `planning_runner.py`, `maintenance.py`):**
  - `TwinRuntime` owns Digital Twin state (`DigitalTwinEngine`,
    `BetonBatterijPersistence`, `HATelemetryStore`, `HAWindowAccumulator`,
    `ClockJumpGuard`, and entity/flow config) and skips live 5-minute ticks
    cleanly whenever maintenance holds or awaits its lock.
  - `ExecutionRunner` serializes 1-minute and follow-up drain cycles,
    active-control toggles, and MHI-override clears behind a scoped `session()`,
    including deferred boot live-restore and post-apply dispatch confirmation.
  - `PlanningRunner` serializes receding-horizon planning behind a scoped
    `session()` with optimistic input versioning (discarding stale in-flight
    plans), stale forecast-cache reconciliation, and one-shot lockout-recovery
    replan detection.
  - `MaintenanceRunner` talks strictly to `TwinRuntime` and `HomeAssistant`
    (zero `coordinator` imports, zero `hass.services.async_call` calls) and is
    the sole `runtime/` module permitted to import `domain/calibration/` (the
    isolated offline batch package, enforced by
    `tests/test_architectural_boundaries.py::test_single_point_calibration_isolation`).
    It runs heavy jobs off the event loop: cold-start backfill, 3-phase MAP
    calibration (`pipeline.py`, returning
    `CalibrationRunResult(plan, episode_bank, episode_bank_dict)` with
    `episode_bank_dict` pre-warmed off-loop), lazy 14-day hindcast refresh in
    `_export_from_snapshot_sync()`, parameter rollback/reset, read-only
    diagnostic export, and snapshot encoding.
    `MaintenanceRunner.async_run_calibration()` guards against overlapping
    calibration runs with a single-flight `_calibration_in_flight` flag and
    returns frozen outcomes so the coordinator can sequence UI publish, store
    flush, and logbook writes.
- **HA I/O & health (`ha_reader.py`, `forecast_fetcher.py`, `watchdog.py`,
  `clock.py`):**
  - `ha_reader.py` performs single-pass O(1) live state reads.
  - `forecast_fetcher.py` runs concurrent rate-limited polling: `energyzero`
    (with `incl_vat=False`, `price_type="market"`, and quarter→hour fallback),
    optional `jeroen.nl` 15-minute bare-EPEX forecast overlay (with HTTP
    `403`/`429` handling and API-key redaction), `weather` (`<= 1x/50m`),
    `forecast_solar` (`<= 1x/h`), `schedule` (`<= 1x/h`), and `workday`.
  - `watchdog.py` tracks resolution-aware sensor staleness with frozen-sensor
    latching and 5 HA Repairs fault classes.
  - `clock.py` guards against NTP and pre-NTP wall-clock jumps using monotonic
    elapsed time.
- **Persistence & UI projection (`persistence.py`, `snapshot.py`,
  `status_formatting.py`):**
  - *Store layout & boot:* Persistence coordinates SQLite (via
    `HATelemetryStore`) alongside 3 atomic `.storage` JSON stores:
    `betonbatterij.state`, `betonbatterij.episode_bank`, and
    `betonbatterij.runtime_state` (v2).
    `BetonBatterijPersistence.async_open_and_load()` loads `state_store` only at
    boot (skipping `episode_store`), returning
    `Layer1LoadedData(state_payload, latest_row)`, and `runtime/bootstrap.py`
    contains zero `episode_bank` / `SeasonalEpisodeBank` references.
    `async_save_twin_state()` writes `state_store` only.
  - *Lazy episode bank:* `async_load_episode_bank()` and
    `async_save_episode_bank()` serve `MaintenanceRunner` exclusively.
    `async_load_episode_bank()` returns
    `EpisodeBankLoadResult(status="loaded" | "missing" | "io_error" | "corrupt", data=...)`,
    classifying a `HomeAssistantError` with a `ValueError` `__cause__` as
    `"corrupt"` and other read errors as `"io_error"`.
    `MaintenanceRunner._decode_episode_bank_or_empty()` logs a warning and falls
    back to an empty `SeasonalEpisodeBank()` without affecting boot, while
    `skip_save_for_load_error` prevents overwriting `betonbatterij.episode_bank`
    on `io_error` or on `corrupt` with no episodes.
    `get_telemetry_snapshot(include_episode_bank=True)` encodes a valid empty
    `SeasonalEpisodeBank().to_dict()` in `json_gzip_b64` on fresh install, while
    `include_episode_bank=False` sets `episode_bank` to `null` and skips loading
    `episode_store`.
  - *Fail-safe runtime state:* `RuntimeStateStore` fails safe to
    `active_control=False` whenever `betonbatterij.runtime_state` is missing,
    corrupt, or version-mismatched. To avoid unnecessary disk writes on routine
    1-minute ticks, it fingerprints persisted fields with quantized DHW streaks
    and omits `t_out_72h_ring`.
  - *UI projection:* `CoordinatorSnapshot` exposes frozen state to the platforms
    while `status_formatting.py` owns all Dutch status strings and
    `BUFFER_HARVEST` display rules.

______________________________________________________________________

## 3. Concurrency, Off-Loop Work & Shutdown

- **Flat lock hierarchy:** `BetonBatterijCoordinator` owns zero domain locks
  (only `_shutdown_lock` for idempotent teardown). Component-owned locks are
  strictly flat and never nested with one another:
  - `TwinRuntime._lock` — acquired by `MaintenanceRunner` with waiter priority;
    live 5-minute ticks skip without closing the accumulator when held or
    awaited.
  - `MaintenanceRunner._export_lock` — leaf lock serializing diagnostic disk
    exports. `MaintenanceRunner.async_run_calibration()` uses a single-flight
    `_calibration_in_flight` guard (no nested locks; skips overlapping runs
    cleanly), and `async_load_episode_bank()` / `async_save_episode_bank()` run
    strictly outside `TwinRuntime._lock`.
  - `ExecutionRunner._lock` — held across `ActuatorAdapter.async_apply` (bounded
    by its 20 s apply budget) and post-apply confirmation; Repairs
    reconciliation and runtime persistence run outside it.
  - `PlanningRunner._lock` — independent of `ExecutionRunner._lock`.
  - `RuntimeStateStore._save_lock` & `BetonBatterijPersistence._save_lock` —
    pure leaf locks in `persistence.py`, always acquired outside runner/twin
    locks (including `TwinRuntime._lock`).
- **Executor-offloaded I/O & CPU:**
  - *Startup:* Loads `state` and initializes SQLite concurrently via
    `asyncio.gather()` (skipping lazy `episode_bank` at boot).
  - *Live ticks & pruning:* Live 5-minute ticks append rows off-loop, mark
    elapsed intervals `> 330 s` with `FLAG_GAP_BRIDGED` (bridging restart gaps
    without synthetic boot writes), and log-and-continue on
    `TelemetryStorageError`. Six-hour pruning similarly tolerates transient
    SQLite lock contention.
  - *Heavy domain jobs:* History reads, 48 h replay, calibration (with off-loop
    `local_bank.to_dict()` pre-warming), 14-day hindcast, planning pipeline,
    exports, and snapshot encoding all run in HA's executor.
    `export_engine_diagnostics()` is 100% read-only; lazy 14-day evaluation
    refresh lives solely in
    `runtime/maintenance.py::_export_from_snapshot_sync()`.
- **Prompt shutdown:** `async_shutdown()` executes in order:
  1. Marks the coordinator, planner, twin, and maintenance runner closing before
     acquiring `_shutdown_lock`.
  1. Cancels timers and background tasks (allowing an active drain follow-up
     task to finish within the timeout).
  1. Drains any in-flight execution session and 5-minute commit without waiting
     for maintenance.
  1. Snapshots runtime state and flushes dirty stores
     (`TwinRuntime.async_flush()` intentionally remains allowed after closing).
  1. Clears stale Repairs issues.

______________________________________________________________________

## 4. Key Operational Invariants

- **Single-point `.states` reader (`ha_reader.py`):** AST-enforced pure leaf
  inside `runtime/` and the sole `.states` reader across `runtime/` and
  top-level integration/platform modules. Outside `runtime/`, only
  `telemetry/accumulator.py` and `telemetry/backfill.py` read `.states`.

- **Single-point actuator writer & 4 physical barriers (`ha_actuator.py`):**
  When `active_control=False`, `ActuatorAdapter.async_apply()` performs zero HA
  service calls. When `active_control=True`, calls obey a `15 s` per-call
  timeout within a `20 s` overall apply budget, `wp_z1_target_cmd` is
  hard-clamped to `[24, 34] °C`, and Panasonic/HeishaMon on/off and operating
  mode use `wp_heatpump_state_switch` and `wp_operating_mode` (`Heat only` /
  `DHW only`, never `Heat+DHW`). Ordered heat-pump buckets (`dhw_start`,
  `dhw_safe`, `z1_heat`) dispatch fail-fast. After initial safety shutdowns
  (`sonoff_off` → `hp_off` → `pump_off`), four barriers protect hardware:

  1. **Barrier 1 (`sonoff_off` → `dhw_start`):** Blocks WP DHW start if the 2.8
     kW Sonoff failed to turn off (Phase-2 breaker mutex with the 3 kW WP backup
     heater).
  1. **Barrier 2 (`pump_off` → `valves_close`):** Blocks closing valves if the
     EC pump failed to stop, or is still running with either no remaining open
     flow path or `desired.ec_pump_on` false (prevents deadheading).
  1. **Barrier 3 (`valves_open` → `pump_on`):** Blocks starting the EC pump if
     opening valves failed and no online valve is already open.
  1. **Barrier 4 (`dhw_safe` → `z1_heat`, `dhw_safe`/`hp_off` → `sonoff_on`):**
     Blocks Z1 heating (preventing unintended `DHW only` / `Heat+DHW`) if
     switching back to `Heat only` failed, and blocks energizing the Sonoff
     (Phase-2 mutex) if either `dhw_safe` or `hp_off` failed.

  Right after `dhw_safe`, `dhw_target` (`water_heater.set_temperature`) runs in
  its own non-blocking bucket so a failed target write never blocks `z1_heat` or
  `sonoff_on`.

- **SQLite & raw column parity:** Documented in
  [`../telemetry/README.md`](../telemetry/README.md).
