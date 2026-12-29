# Domain Control Layer (`custom_components/betonbatterij/domain/control/`)

*Scope: User-facing behavior (modes, comfort rules, hardware safety limits,
hybrid office, legionella) lives in local `features/`. This guide covers only
the **code-level architecture, reconciliation layers, and non-obvious
invariants** not described there.*

## 1. Two Call Contexts & Strict Execution Ordering

The 8 modules in `domain/control/` have **zero `domain/twin/` imports** (fixed
physical constants come from `domain/physics/building.py` and default buffer
sensor offsets from `contracts.BufferSensorOffsets()`), and serve two distinct
cadences:

1. **Planning-time arbitration** (called by
   `domain/planner/planning_pipeline.py` every 15 min): `mode_controller` (also
   owning `prune_expired_runtime()` across both the 1-minute and 15-minute
   cadences) -> `zone_arbiter.arbitrate()` ->
   `hybrid_office.evaluate_hybrid_office()`
   - **Strict ordering invariant:** `zone_arbiter` is strictly waterside and
     never mutates AC state. `hybrid_office` **must** run after `zone_arbiter`
     because it reads `ZoneArbitrationResult` to decide whether ground-floor CV
     makes `FLOOR_PIGGYBACK` available for the attic office.
1. **Real-time 1-minute execution** (`execution_pipeline.py` — also owning
   `build_startup_hold_intent()`, `patch_1m_intent()`, and
   `resolve_active_cv_state()` alongside `step_domain_execution()`):
   - Evaluates `sonoff_guard` **first** (`tank_completed=False`) so its Phase-2
     mutex output (`defer_planned_dhw`) reaches `HpExecutor.step()`.
   - Runs `mhi_ac_guard.step()` and `hp_executor.step()` on the same
     `ControlIntent` and `ExecutionTelemetry`.
   - Re-evaluates `sonoff_guard` with `tank_completed=True` **only after**
     `executor.step()` confirms DHW finished (`executor.dhw_just_completed`, or
     `tank_just_completed` without a `PrimaryActivity` veto: `DEFROST_HOLD`,
     `SAFE_HOLD`, or `COOLING_PASSTHROUGH`).

## 2. `ActuatorStepPlan` Contract (`None`-Semantics)

`step_domain_execution()` returns a single idempotent `ActuatorStepPlan` to
`runtime/ha_actuator.py`:

- **`None` means "do not write / no-op"** (zero HA service call) on every
  optional command field (`wp_heatpump_cmd`, `wp_z1_target_cmd`,
  `wp_operating_mode_cmd`, `wp_dhw_target_cmd`, `ec_pump_cmd`, `sonoff_cmd`,
  `mhi_ac_cmd`); **`wp_force_dhw_cmd`** is a `bool` where `False` is a no-op.
- **`valve_cmds` is a sparse diff map:** only valves whose state must change
  appear in the dict.
- **`follow_up_delay_s`:** When non-`None` (e.g. `<= 5 s`, then `2 s` retries
  during `SecondaryActivity.DRAINING`), tells `coordinator.py` to schedule a
  one-shot follow-up execution tick rather than waiting a full minute before
  closing valves.
- **`primary_activity`, `secondary_activity`, and `harvest_zones`:** Carry the
  decoupled primary/secondary loop status and active buffer-harvesting zones to
  `runtime/status_formatting.py` (`execution_details`) and zone `climate`
  entities (`ReasonCode.BUFFER_HARVEST`).
- **`desired` vs. `*_cmd`:** `desired` captures the logical target state for
  telemetry/diagnostics; `*_cmd` holds only the deltas that must actually be
  dispatched this tick.
- **`eeprom_blocked_demand`:** `True` only when the rolling 24 h EEPROM cap
  genuinely blocks a requested CV or planned DHW start (never set when demand is
  already blocked by PVC, offline manifolds, cooldown, or a post-DHW latch /
  retry backoff).

## 3. Hydraulic Decoupling & 3-Layer `HpExecutor` (`hp_executor.py`, `hp_guards.py`)

### Why Secondary Buffer Harvesting Coexists with `Room XOR Tank`

The 200 L parallel buffer physically decouples the **primary loop** (heat pump
and 3-way valve switching between `Room` and `Tank`) from the **secondary loop**
(15 W EC pump and floor manifolds). `Room XOR Tank` applies to the primary heat
pump; while the primary loop heats the DHW tank (`PrimaryActivity.DHW`), is in
`PrimaryActivity.COOLDOWN`, or sits `PrimaryActivity.IDLE`, the secondary loop
may still harvest residual buffer heat (`SecondaryActivity.BUFFER_HARVEST`) into
safe floor loops without violating `Room XOR Tank`.

### 3-Layer Goal- and World-Driven Reconciliation

Instead of a coupled monolithic transition table, `HpExecutor.step()` reconciles
live `ExecutionTelemetry` against `ControlIntent` across three strictly ordered
layers every tick:

```mermaid
flowchart TD
    in["ControlIntent + ExecutionTelemetry"] --> l1{"Layer 1: Global Safety Vetoes"}
    l1 -->|"Defrost / 300 s recovery"| v1["DEFROST_HOLD + HOLD"]
    l1 -->|"WP cooling active"| v2["COOLING_PASSTHROUGH + HOLD"]
    l1 -->|"HeishaMon offline or non-direct"| v3["SAFE_HOLD + HOLD (PVC: HP off)"]
    l1 -->|"Clear"| l2a["Layer 2A: Primary Heat-Pump Reconciler (DHW / CV / Cooldown / Idle)"]
    l2a --> l2b["Layer 2B: Secondary Delivery Reconciler (CV Flow / 200 L Buffer Harvest / Summer Exercise / Idle)"]
    l2b --> l3["Layer 3: Universal Hydraulic Sequencer (228 s preopen / 228 s hot-swap / 5 s-10 s drain)"]
    l3 --> out["ActuatorStepPlan (PrimaryActivity + SecondaryActivity + harvest_zones)"]
```

1. **Layer 1 — Global Safety Vetoes (`_evaluate_global_vetoes`):** Evaluated
   every tick before Layers 2A/2B/3; any active veto exits immediately with
   `SecondaryActivity.HOLD`:
   - **Priority-0 Defrost (`PrimaryActivity.DEFROST_HOLD`):** Freezes Z1 writes,
     holds current valves/pump safe, and enforces a `300 s`
     (`DEFROST_RECOVERY_S`) recovery window after defrost ends (shifting any
     active Start-Kick or pre-Tank DHW start-timeout clock forward across the
     pause).
   - **Cooling Passthrough (`PrimaryActivity.COOLING_PASSTHROUGH`):** When WP
     `Cool` mode is active, clears CV, DHW, exercise, drain, and active harvest
     state so native cooling runs unimpeded.
   - **Safe Hold (`PrimaryActivity.SAFE_HOLD`):** Triggered on HeishaMon outage,
     unavailable heat-pump or operating-mode state (`wp_heatpump_on is None` or
     `wp_operating_mode is None`), or `wp_heating_mode != "direct"` (in
     compensation-curve mode, Z1 writes shift the curve `-5..+5` instead of
     setting `°C`). Refuses routine writes, **except** when HeishaMon is online,
     `wp_heatpump_on` is known, and `wk` trips the PVC surface cap
     (`>= max_surface_temp_c + 0.1 °C` immediately or `> max_surface_temp_c` for
     2 consecutive ticks), in which case it issues an emergency
     `wp_heatpump_cmd=False` stop (`is_stop_or_safety=True`).
1. **Layer 2A — Primary Heat-Pump Reconciler (`_reconcile_primary`):** Drives
   the primary circuit directly from intent and telemetry via the two orthogonal
   Panasonic/HeishaMon registers (`wp_heatpump_state_switch` soft-standby,
   keeping Bi-bloc `anti_freeze_mode` enabled, and `wp_operating_mode`
   `Heat only` / `DHW only`; `climate` and `water_heater` are used only for
   `set_temperature` and state reads), emitting `PrimaryActivity`:
   - **DHW (`DHW`):** Enforces universal `DHW only` (`Room XOR Tank` inside the
     heat pump itself; BetonBatterij never writes `Heat+DHW`). Starts planned
     DHW (respecting Phase-2 Sonoff mutex `defer_planned_dhw`, CV `min_run_s`,
     and `min_off_s`) in two ordered steps: first
     `wp_operating_mode_cmd="dhw_only"`, then `wp_heatpump_cmd=True` once
     `TOP4 == "DHW only"` is confirmed. Dispatches `wp_force_dhw_cmd` only once
     live `wp_heatpump_on is True` and `TOP4 == "DHW only"` — immediately when
     `ControlIntent.dhw_force_pulse=True`, or automatically as a fallback after
     `300 s` (`DHW_FORCE_PULSE_INTERVAL_S`) waiting on `"Room"` (retried every
     `300 s`). Exits DHW via `wp_heatpump_cmd=False` when the 3-way valve
     returns to `"Room"` after seeing `"Tank"` (stamping
     `_dhw_completed_intent_utc` and `dhw_just_completed`), when intent cancels,
     or after `900 s` (`DHW_START_TIMEOUT_S`) without seeing `"Tank"` (stamping
     `_dhw_completed_intent_utc` and `1800 s` `DHW_RETRY_BACKOFF_S` without
     false completion). Whenever `wp_heatpump_cmd=False` is emitted on a tick,
     `HpExecutor` does not start CV on that same tick.
   - **CV Start-Kick & Safe Step-Down (`WAITING_VALVES` / `CV_START_KICK` /
     `CV_HEATING`):** Enforces `min_off_s` (bypassed by frost guard) and waits
     until at least one requested online valve is open `>= 228 s`
     (`WAITING_VALVES`). Whenever `TOP4` is not `"Heat only"`, `WAITING_VALVES`
     (even when valves are already preopened `>= 228 s`) and active CV retries
     (`_step_start_kick`, `_step_active_cv`) emit
     `wp_operating_mode_cmd="heat_only"` and wait 1 tick for MQTT `Heat only`
     confirmation before emitting `wp_heatpump_cmd=True` (never combining mode
     switch and heat-pump start on the same tick). In `runtime/ha_actuator.py`,
     ordered heat-pump buckets (`dhw_start`, `dhw_safe`, `z1_heat`) dispatch
     fail-fast on the first failed call, `hp_off` turns off
     `wp_heatpump_state_switch`, and `dhw_safe` contains
     `select_option("Heat only")` behind Barrier 4 (`dhw_safe -> z1_heat`
     preventing unintended `DHW only` / `Heat+DHW`, and `dhw_safe` or `hp_off`
     -> `sonoff_on`), while `wp_dhw_target_cmd` dispatches right after in its
     own non-blocking `dhw_target` bucket. On warm-inlet starts
     (`f_comp < 15 Hz` and `T_inlet > target - 3.0 °C`), **Start-Kick** lifts Z1
     to `min(t_max, max(t_min, t_goal, ceil(T_inlet + 3.5)))` until
     `f_comp >= 15 Hz` holds for `120 s` (`900 s` timeout). During `CV_HEATING`,
     **Safe Step-Down** reduces Z1 by `1 °C` at most every `300 s` only when
     `T_outlet <= applied + 0.50 °C`.
   - **Cooldown / Idle (`COOLDOWN` / `IDLE`):** Sets `wp_heatpump_cmd=False`
     (soft-standby), leaving the dormant operating mode (`TOP4`) untouched to
     avoid unnecessary EEPROM writes; reports `COOLDOWN` until `min_off_s`
     expires.
1. **Layer 2B — Secondary Delivery Reconciler (`_reconcile_secondary`,
   `BufferHarvestGuard`):**
   - **CV Flow:** Whenever Layer 2A wants CV valves (`WAITING_VALVES`,
     `CV_START_KICK`, `CV_HEATING`), clears active buffer harvesting (and clears
     harvest cooldown once CV runs/kicks) and targets the CV zones.
   - **200 L Buffer Harvesting (`BUFFER_HARVEST`):** Supports both **post-CV
     continuation** (draining into demanding and already-open safe zones) and
     **cold-start harvesting** (from `IDLE`, during `COOLDOWN`, or concurrently
     during primary `DHW` — strictly into demanding safe zones). Uses per-zone
     effective reference `max(T_floor_ref, T_air)` where `T_floor_ref` comes
     from `resolve_zone_floor_ref_c()` (`t_floor_wk_c` / `t_floor_kt_c` ->
     `t_floor_proxies_c` -> `T_air + 1.0 °C`), filters out offline,
     stale/locked-out, PVC-capped `wk`, and overheated
     (`>= max(comfort, display) + effective_flex_margin_c`, using
     `ZoneIntent.flex_margin_c` when present so guest rooms without active
     guests stay at `0.0 °C`, falling back to
     `options.zone_flex_margin_c(zone_key)`), while active-CV / Start-Kick
     emergency sink checks enforce a `1.5 °C` minimum floor
     (`CV_EMERGENCY_OVERHEAT_MARGIN_C`) so `min_run_s` is never aborted on
     `flex_margin_c = 0.0` zones, and evaluates calibrated `T_buf_top` with a
     Schmitt trigger: **`22.0 °C` cold-start floor**
     (`BUFFER_HARVEST_MIN_START_TEMP_C`) plus **`+2.5 °C` start margin** on cold
     starts, **`+1.5 °C` stop margin** (without cold-start floor cutoff) with
     **`60 s` low-ΔT debounce**, **`+0.2 °C` room demand hysteresis**
     (`BUFFER_HARVEST_ROOM_HYST_C`), **`30 min` (`1800 s`) max duration**, and
     **`25 min` (`1500 s`) anti-oscillation cooldown** on cold-start that is
     **cleared whenever CV runs**.
   - **Weekly Summer Exercise (`SUMMER_EXERCISE`):** In `ZOMER` (outside `DHW`)
     every 7 days (`604,800 s`), preopens all online valves (`240 s`) then runs
     the EC pump (`300 s`).
   - **Idle (`IDLE`):** Requests pump off and all valves closed.
1. **Layer 3 — Universal Hydraulic Sequencer (`_reconcile_hydraulics`):** Single
   enforcement point shared by CV, buffer harvesting, and summer exercise so the
   EC pump never deadheads against closed wax valves:
   - **`228 s` wax-valve preopen (`VALVE_PREOPEN_S`):** Holds the EC pump off
     (`SecondaryActivity.PREOPENING`, or `SUMMER_EXERCISE` during exercise
     preopen) until at least one desired valve has been open `>= 228 s`.
   - **`228 s` hot-swap overlap (`_select_overlap_valve`):** When flow targets
     switch while the EC pump is already running and no new target valve is
     preopened yet, holds one safe already-open valve open during preopen —
     **never holding PVC-tripped `wk`** (forces a pump-stop drain instead so
     over-temperature water is isolated).
   - **`5 s` / `10 s` pump-stop drain (`_step_drain`):** Stops the EC pump
     (`SecondaryActivity.DRAINING`), schedules rapid `follow_up_delay_s`
     (`<= 5 s`, then `2 s` retries), and waits `>= 5 s` with
     `ec_pump_on is False` confirmed (or `10 s` max wait) before closing
     departing valves.

### Non-Obvious Executor & Guard Mechanics (`hp_executor.py`, `hp_guards.py`)

- **DHW re-trigger latch & timeout backoff (`_dhw_completed_intent_utc`,
  `DHW_RETRY_BACKOFF_S`):** Because the planner runs every 15 min while the
  executor runs every 1 min, a finished DHW cycle stamps `intent.generated_utc`
  so the executor does not immediately re-trigger DHW before a fresh intent
  arrives. A `900 s` (`DHW_START_TIMEOUT_S`) start timeout additionally imposes
  an `1800 s` (`DHW_RETRY_BACKOFF_S`) monotonic retry backoff (cleared when
  `dhw_run_requested` drops or a `"Tank"` cycle completes) so consecutive
  15-minute intents cannot immediately burn EEPROM writes or starve CV.
- **Self-healing reconciliation & EEPROM cap (`EepromBudget`,
  `DHW_FORCE_PULSE_INTERVAL_S`, `eeprom_blocked_demand`):** Because `HpExecutor`
  reconciles directly against live telemetry every 1 minute, transient HA
  valve/pump/HP/DHW service failures self-heal on the next tick without
  transactional rollback state. `wp_force_dhw_cmd` is only sent once live
  `wp_heatpump_on is True` and `TOP4 == "DHW only"`, using a `300 s`
  (`DHW_FORCE_PULSE_INTERVAL_S`) auto-fallback and retry throttle while the
  3-way valve remains `"Room"`. Routine EEPROM writes are capped at
  `eeprom_daily_cap` per rolling 24 h; safety and shutoff commands bypass the
  cap, and `eeprom_blocked_demand=True` signals when the cap blocks a requested
  CV or planned DHW start from idle.
- **Conservative `±60 s` NTP restart anchors (`hp_guards.py`):** Persisted
  timestamps are UTC epochs, while runtime guards use `time.monotonic()`. On
  restart, minimum-duration guards (`min_run`, `min_off`, defrost recovery,
  harvest cooldown) **subtract** `60 s` from reconstructed elapsed time (never
  ending a guard prematurely), while maximum-duration guards (harvest `30 min`
  cap) **add** `60 s` (never overshooting a limit) to absorb NTP clock skew.

## 4. Waterside Arbitration & Solo Sink-Gate (`zone_arbiter.py`)

- **Unified per-zone `flex_margin_c`:** Every zone carries a single configurable
  flex margin (`ZoneProfile.flex_margin_c` / `ZoneSpec.default_flex_margin_c`,
  with `0.0 °C` disabling flex participation). The same margin governs both solo
  Sink-Gate headroom (`ANTI_SHORT_CYCLE_SINK`, Schmitt hysteresis
  `min(0.20, 0.5 * flex_margin_c)`) and `BufferHarvestGuard` overheat caps
  (`ZoneIntent.flex_margin_c`, falling back to
  `options.zone_flex_margin_c(zone_key)`). For `wk`, the flex anchor is
  `t_comfort_day_c` (falling back to `t_set_c` in `AFWEZIG` outside
  `VACATION_PREHEAT`); all other zones anchor on `t_set_c`.
- **Planned CV path (strict setpoint semantics):** When the planner schedules CV
  (`wp_cv_planned` with active `wk`), `zone_arbiter` opens `wk` plus only
  actively demanding, preheating, or hybrid-office floor-piggyback zones; no
  unconditional bathroom overheat bonus opens during planned CV runs.
- **Manifold-first 3-step Sink-Gate:** When no CV is planned, `zone_arbiter`
  classifies upper zones into urgent, waiting, and office-piggyback buckets and
  escalates thermal sink capacity across three steps before allowing the 9 kW
  compressor (`>= tcap_min_thermal_power_w`, ~3.5 kW) to start:
  1. **Demand bundle:** Urgent + waiting upper zones + office floor piggyback at
     `initial_supply_c`.
  1. **Same-manifold flex:** Eligible `ANTI_SHORT_CYCLE_SINK` zones on already
     active manifolds (`active_manifolds`), sweeping candidate `T_sup`
     (`26..28 °C`, or up to `t_sup_max_c` when `wk` is urgent).
  1. **Other-manifold flex:** Remaining eligible `ANTI_SHORT_CYCLE_SINK` zones
     on other manifolds (including `wk`, additionally guarded by
     `t_surface_est_c < max_surface_temp_c - 0.40 °C`), sweeping candidate
     `T_sup` from the lowest candidate upward.
- **Frost bypass & deferral:** Any zone below `15.0 °C` (`FROST_GUARD`) bypasses
  Sink-Gate deferral with the Step-3 valve set at the highest candidate `T_sup`;
  otherwise insufficient sink defers urgent zones (`DEFERRED_NO_SINK`) and
  waiting zones (`WAITING_FOR_PRIMARY`).

## 5. `MhiAcGuard` & `sonoff_guard` Internals

### `MhiAcGuard` (`mhi_ac_guard.py`)

- **`sent_mono: float | None`:** `None` indicates an adopted/restored state with
  **no active echo-grace window**; a monotonic timestamp starts the `15 s`
  `MHI_ECHO_GRACE_S` window during which stale ESPHome/HA state echoes are
  ignored instead of being misclassified as a manual IR remote override.
- **`_reacquire_pending` anti-relatch:** When a user override expires or is
  cleared (`clear_override=True`), this flag suppresses IR-override detection
  until the AC confirms the new BetonBatterij command — preventing the previous
  IR state still sitting on the bus from immediately re-latching an override.
- **Post-apply confirmation (`confirm_dispatch()`):** `step()` never mutates
  `_last_sent_cmd` or `_sent_mono` before dispatch; `confirm_dispatch()` commits
  the command on `DispatchOutcome.SUCCEEDED`, leaves prior confirmed state
  untouched on `NOT_ATTEMPTED`/`FAILED_CLEAN`, and clears `_last_sent_cmd` /
  `_observed_mode` with a `15 s` echo-grace hold (`_reacquire_pending=True`) on
  `UNCERTAIN`.

### `sonoff_guard` (`sonoff_guard.py`)

- **Phase-1 vs. Phase-2 mutex:** Phase-1 lives in `domain/planner/` (schedules
  legionella and WP DHW into disjoint slots). Phase-2 lives here in the 1-minute
  loop: active WP `Tank`/backup-heater immediately forces Sonoff OFF, while an
  active Sonoff sets `defer_planned_dhw=True` so the executor waits at least one
  tick for relay off-confirmation before starting WP DHW.
- **Ownership (`owned_by_bb`) & session latch:** Manual/external Sonoff runs
  (e.g. negative-price boost) are preserved unless WP `Tank` safety forces a
  cutoff. Once a managed run hits `cutoff_c`, `legionella_session_latched` holds
  it OFF across the hysteresis band so the relay cannot chatter.
- **Deadband freeze `[59.5, 60.0) °C`:** The `>= 60 °C` streak counter
  increments at `>= 60.0 °C`, resets strictly below `59.5 °C`, and **freezes**
  inside `[59.5, 60.0) °C` to prevent single-bit sensor noise near `60 °C` from
  wiping out an almost-complete 15-minute sterilization streak.
