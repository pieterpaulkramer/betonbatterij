# Domain Control Layer (`custom_components/betonbatterij/domain/control/`)

*Scope: User-facing control behavior (modes, comfort rules, hardware safety
limits, hybrid office, legionella) lives in local `features/`. This guide covers
the **code-level architecture, reconciliation layers, guards, and non-obvious
invariants**.*

`domain/control/` turns planned targets and live telemetry into safe hardware
actions across two cadences — 15-minute waterside/hybrid arbitration and
1-minute actuator reconciliation — without touching `domain/twin/`,
`domain/forecast/`, or `domain/planner/`.

## 1. Two Call Contexts & Layer Boundaries

Modules in `domain/control/` have **zero `domain/twin/`, `domain/forecast/`, or
`domain/planner/` imports**, enforced by AST checks in
[`tests/test_architectural_boundaries.py`](../../../../tests/test_architectural_boundaries.py).
Fixed physical constants come from `domain/physics/building.py` (such as
`WAX_VALVE_OPEN_TIME_S = 228.0`), and default buffer sensor offsets come from
`contracts.BufferSensorOffsets()`. Two distinct cadences call into this package:

1. **Planning-time arbitration** (invoked by
   `domain/planner/planning_pipeline.py` every 15 min): runs `mode_controller`
   (which also owns `prune_expired_runtime()` across both cadences), then
   `zone_arbiter.arbitrate()`, and finally
   `hybrid_office.evaluate_hybrid_office()`.
   - **Strict ordering invariant:** `zone_arbiter` handles only waterside valves
     and never mutates AC state. `hybrid_office` **must** run after
     `zone_arbiter` because it reads `cv_active_for_zones` to decide whether
     ground-floor CV enables `FLOOR_PIGGYBACK`.
1. **Real-time 1-minute execution** (`execution_pipeline.py`, which also owns
   `build_startup_hold_intent()`, `patch_1m_intent()`, and
   `resolve_active_cv_state()`):
   - Evaluates `sonoff_guard` **first** (`tank_completed=False`) so its Phase-2
     mutex output (`defer_planned_dhw`) reaches `HpExecutor.step()`.
   - Runs `mhi_ac_guard.step()` (for the `MHI` Mitsubishi Heavy Industries
     split-AC) and `hp_executor.step()` against the same `ControlIntent` and
     `ExecutionTelemetry`.
   - Re-evaluates `sonoff_guard` with `tank_completed=True` **only after**
     `executor.step()` confirms completion (`executor.dhw_just_completed`, or
     `tank_just_completed` without a Layer-1 veto: `DEFROST_HOLD`, `SAFE_HOLD`,
     or `COOLING_PASSTHROUGH`).
   - Calls `patch_1m_intent()` to apply watchdog lockouts and summer/cooling
     stops immediately while preserving user-initiated AC non-heating modes
     (`"cool"`, `"dry"`, `"fan_only"`).

## 2. `ActuatorStepPlan` Contract (`None`-Semantics)

`step_domain_execution()` returns a single idempotent `ActuatorStepPlan` to
[`runtime/ha_actuator.py`](../../runtime/README.md), separating desired
diagnostic targets from actual per-tick dispatch deltas:

- **`None` means "do not write / no-op"** (zero Home Assistant service call) on
  optional command fields (`wp_heatpump_cmd`, `wp_z1_target_cmd`,
  `wp_operating_mode_cmd`, `wp_dhw_target_cmd`, `ec_pump_cmd`, `sonoff_cmd`,
  `mhi_ac_cmd`); **`wp_force_dhw_cmd`** is a `bool` where `False` is a no-op.
- **`valve_cmds` is a sparse diff map:** Only valves whose state must change
  appear.
- **`follow_up_delay_s`:** During `SecondaryActivity.DRAINING`, schedules a
  short one-shot execution tick (`max(0.5, 5.0 - elapsed)` before `5 s`, then
  `2.0 s` retries up to `10 s`) instead of waiting a full minute before closing
  departing valves.
- **`primary_activity`, `secondary_activity`, and `harvest_zones`:** Report
  decoupled primary/secondary loop status and active harvesting zones to
  UI/status formatters (`harvest_zones` clears while draining).
- **`desired` vs. `*_cmd`:** `desired` holds the logical target state for
  telemetry and diagnostics, whereas `*_cmd` holds only the deltas to dispatch
  this tick.
- **`eeprom_blocked_demand`:** Is `True` only when the rolling 24 h EEPROM cap
  blocks a requested CV start (outside frost-guard, PVC-trip, or cooldown) or a
  planned `DHW` start.

## 3. Hydraulic Decoupling & 3-Layer `HpExecutor` (`hp_executor.py`, `hp_guards.py`, `hydraulic_sequencer.py`)

The 200 L parallel buffer physically decouples the **primary loop** (the
`Panasonic Aquarea T-CAP` heat pump plus 3-way valve enforcing `Room XOR Tank`)
from the **secondary loop** (15 W EC pump plus floor manifolds). While the
primary loop heats `DHW` (`PrimaryActivity.DHW`), cools down (`COOLDOWN`), or
sits `IDLE`, the secondary loop can run `Buffer-Harvesting`
(`SecondaryActivity.BUFFER_HARVEST`) into safe floor loops without violating
`Room XOR Tank`.

Every tick, `HpExecutor.step()` reconciles live `ExecutionTelemetry` against
`ControlIntent` across three strictly ordered stages — Layer 1 and Layer 2A/2B
inside `HpExecutor` (delegating single-owner guards to `EepromBudget`,
`DhwSessionTracker`, and `BufferHarvestGuard` in `hp_guards.py`) and Layer 3 in
`HydraulicSequencer` (`hydraulic_sequencer.py`):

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

### Layer 1: Global Safety Vetoes (`_evaluate_global_vetoes`)

Any active Layer-1 veto exits immediately with `SecondaryActivity.HOLD`:

- **Defrost (`DEFROST_HOLD`):** Freezes Z1 writes, keeps valves and pump safe,
  and enforces a `300 s` (`DEFROST_RECOVERY_S`) post-defrost recovery window.
  During defrost plus recovery, it shifts any active `Start-Kick` or pre-Tank
  `DHW` start-timeout clock forward so defrost time does not trigger false
  timeouts.
- **Cooling Passthrough (`COOLING_PASSTHROUGH`):** Clears CV, `DHW`, exercise,
  drain, and active harvest state so native heat-pump cooling runs unimpeded.
- **Safe Hold (`SAFE_HOLD`):** Activates when `HeishaMon` is offline,
  `wp_heatpump_on is None`, `wp_operating_mode is None`, or
  `wp_heating_mode != "direct"` (in compensation-curve mode, Z1 writes shift the
  curve instead of setting `°C`). It refuses routine writes, **except** an
  emergency PVC shutoff (`wp_heatpump_cmd=False`, `is_stop_or_safety=True`) when
  `HeishaMon` is online, `wp_heatpump_on` is known, and `wk` trips
  `>= max_surface_temp_c + 0.1 °C` immediately or `> max_surface_temp_c` for 2
  consecutive ticks.

### Layer 2A: Primary Heat-Pump Reconciler (`_reconcile_primary`, `DhwSessionTracker`)

Layer 2A drives two orthogonal `Panasonic Aquarea T-CAP` / `HeishaMon`
registers: `wp_heatpump_state_switch` (soft-standby, keeping anti-freeze active)
and `wp_operating_mode` (`"heat_only"` or `"dhw_only"` — never `"Heat+DHW"`).
`DhwSessionTracker` (`hp_guards.py`) owns the active `DHW` session, completion
latch, start-timeout retry backoff, and Force-DHW pulse pacing, while
`HpExecutor` retains register writes and `_comp_stopped_mono`:

- **`DHW` (`DHW`):** Starts planned `DHW` (respecting `defer_planned_dhw`,
  `sonoff_heater_on is not True`, retry backoff/latch, CV `min_run_s` outside
  `Start-Kick`, and `min_off_s`) across two separate ticks: first
  `wp_operating_mode_cmd="dhw_only"`, then `wp_heatpump_cmd=True` once
  `TOP4 == "DHW only"` is confirmed. Once `wp_heatpump_on is True`,
  `TOP4 == "DHW only"`, and `threeway_valve != "Tank"`, it emits
  `wp_force_dhw_cmd` — immediately if `dhw_force_pulse=True`, or as an
  auto-fallback after `300 s` (`DHW_FORCE_PULSE_INTERVAL_S`) on `"Room"`
  (throttled to every `300 s`).
  - *Exit & target writes:* `DHW` exits on `"Room"` after seeing `"Tank"`
    (setting `dhw_just_completed` and latching `intent.generated_utc`), on
    cancellation, or after `900 s` (`DHW_START_TIMEOUT_S`) without `"Tank"`
    (latching intent and setting `1800 s` `DHW_RETRY_BACKOFF_S` without false
    completion). Pending `wp_dhw_target_cmd` writes run only when
    `threeway_valve != "Tank"`, and CV cannot start on any tick that emits
    `wp_heatpump_cmd=False`.
- **CV (`WAITING_VALVES` / `CV_START_KICK` / `CV_HEATING`):** Enforces
  `min_off_s` (bypassed by frost guard) and waits until at least one requested
  online valve is preopened `>= 228 s`. Whenever `TOP4 != "Heat only"`, it emits
  `wp_operating_mode_cmd="heat_only"` and waits 1 tick for confirmation before
  `wp_heatpump_cmd=True` (never combining mode switch and start on one tick; see
  [`runtime/README.md`](../../runtime/README.md) for `ha_actuator.py`'s dispatch
  barriers including Barrier 4 `dhw_safe -> z1_heat` / `sonoff_on`).
  - *`Start-Kick` & `Safe Step-Down`:* On warm-inlet starts (`f_comp < 15 Hz`
    and `T_inlet > target - 3.0 °C`, falling back to calibrated `t_buf_bot` if
    `wp_inlet_temp_c` is missing), `Start-Kick` lifts Z1 to
    `min(t_max, max(t_min, t_goal, ceil(T_inlet + 3.5)))` until
    `f_comp >= 15 Hz` holds for `120 s` (`900 s` timeout). During `CV_HEATING`,
    `Safe Step-Down` lowers Z1 by `1 °C` at most every `300 s` only when
    `T_outlet <= applied + 0.50 °C` (bypassing `eeprom_min_interval_s` during
    post-kick step-down). Active CV exits on PVC trip, loss of any safe CV sink
    (`min_overheat_margin_c = 1.5 °C`), or `not cv_run_requested` once
    `min_run_s` has elapsed.
- **Cooldown / Idle (`COOLDOWN` / `IDLE`):** Sets `wp_heatpump_cmd=False`
  without rewriting dormant `TOP4`, saving EEPROM write cycles.

### Layer 2B: Secondary Delivery Reconciler (`_reconcile_secondary`, `BufferHarvestGuard`)

- **CV Flow:** Clears active harvesting and resets harvest cooldown once CV runs
  or kicks.
- **200 L `Buffer-Harvesting` (`BUFFER_HARVEST`):** Supports **post-CV
  continuation** (demanding plus already-open safe zones) and **cold-start
  harvesting** (from `IDLE`, `COOLDOWN`, or concurrent primary `DHW` — demanding
  safe zones only). It evaluates calibrated `T_buf_top` against
  `max(T_floor_ref, T_air)`, where `T_floor_ref` resolves `t_floor_wk_c` /
  `t_floor_kt_c` -> `t_floor_proxies_c` -> `T_air + 1.0 °C`, and filters out
  offline manifolds, `STALE_LOCKOUT`/blocked reasons, PVC-capped `wk`, and
  overheated rooms (`>= max(comfort, display) + effective_flex_margin_c`, taking
  `ZoneIntent.flex_margin_c` when finite or else
  `options.zone_flex_margin_c(zone_key)`).
  - *Thresholds & limits:* Cold-start requires `>= 22.0 °C` floor and
    `>= ref + 2.5 °C`; stop and post-CV hold down to `> ref + 1.5 °C` (with no
    `22.0 °C` floor) using `60 s` per-zone low-ΔT debounce. Room demand
    hysteresis is `+0.20 °C`, maximum duration is `30 min` (`1800 s`), and
    cold-start cooldown is `25 min` (`1500 s`, cleared when CV runs/kicks).
- **Weekly Summer Exercise (`SUMMER_EXERCISE`):** In `ZOMER` (outside `DHW`),
  every 7 days (`604,800 s`), preopens all online valves (`240 s`) and then runs
  the EC pump (`300 s`).
- **Idle (`IDLE`):** Turns the pump off and closes all valves.

### Layer 3: Universal Hydraulic Sequencer (`HydraulicSequencer` in `hydraulic_sequencer.py`)

CV, `Buffer-Harvesting`, and summer exercise share the single-owner
`HydraulicSequencer` (`hydraulic_sequencer.py`) so the EC pump never deadheads
against closed wax valves. `HydraulicSequencer` owns `_valve_opened_mono` and
`_drain_started_mono`, returning a frozen `HydraulicStepOutcome` (`activity`,
`ec_pump_cmd`, `valve_cmds`, `follow_up_s`) without mutating `HpExecutor` or
`BufferHarvestGuard` state; `HpExecutor` commits `ReasonCode.BUFFER_HARVEST` /
`harvest_zones` (or clears newly activated harvest state) from
`outcome.activity`:

- **`228 s` wax-valve preopen (`VALVE_PREOPEN_S`):** Holds the pump off until at
  least one desired valve has been open `>= 228 s`.
- **`228 s` hot-swap overlap (`_select_overlap_valve`):** When flow targets
  switch while the pump is running and no new valve is preopened yet, holds one
  safe already-open valve open (preferring `wk` if safe, else oldest preopened;
  **never holds PVC-tripped `wk`**).
- **`5 s` / `10 s` pump-stop drain (`_step_drain`):** Stops the pump
  (`DRAINING`), emits short `follow_up_s` (`follow_up_delay_s` on the plan), and
  waits `>= 5 s` with `ec_pump_on is False` confirmed (or `10 s` max wait)
  before closing departing valves (while `HpExecutor` withholds `harvest_zones`
  and `ReasonCode.BUFFER_HARVEST` during `DRAINING`).

### Non-Obvious Executor & Guard Mechanics

- **DHW re-trigger latch & timeout backoff (`DhwSessionTracker` in
  `hp_guards.py`):** Because the planner ticks every 15 min while the executor
  ticks every 1 min, finishing or timing out `DHW` latches
  `intent.generated_utc` so stale intents cannot immediately re-trigger `DHW`. A
  `900 s` pre-Tank timeout also adds an `1800 s` monotonic retry backoff
  (`DHW_RETRY_BACKOFF_S`).
- **EEPROM budget (`EepromBudget`):** Caps routine mainboard writes at
  `eeprom_daily_cap` per rolling 24 h (warning at `80 %`); stop/safety commands
  bypass the cap.
- **Conservative `±60 s` NTP restart anchors (`hp_guards.py`):** On restart,
  minimum-duration guards (`min_run`, `min_off`, defrost recovery, harvest
  cooldown) **subtract `60 s`** from elapsed time so they never end early, while
  maximum-duration guards (harvest `30 min` cap) **add `60 s`** so they never
  overshoot.
- **Self-healing reconciliation:** Transient Home Assistant service failures
  self-heal on the next 1-minute tick directly from live telemetry without
  transactional rollback state.

## 4. Mode Controller & Waterside Arbitration (`mode_controller.py`, `zone_arbiter.py`)

- **72-hour summer hysteresis (`mode_controller.py`):** Maintains a rolling ring
  (`192..288` samples, i.e., `48..72 h` minimum history for auto-summer). Active
  `wp_cooling_active` forces effective mode `ZOMER`. Leaving `ZOMER` manually
  (or via `30 min` living-room deficit / `< 15.0 °C` emergency unlock on
  `manual_summer_lock`) stamps `manual_summer_exit_utc` to block auto-reentry
  for `24 h` (cleared earlier if the 72 h mean drops below `summer_exit_72h_c`).
- **Unified per-zone `flex_margin_c`:** One configurable margin per zone
  (`0.0 °C` disables flex participation) governs both solo `Sink-Gate` headroom
  (`ANTI_SHORT_CYCLE_SINK`, Schmitt hysteresis `min(0.20, 0.5 * flex_margin_c)`)
  and `BufferHarvestGuard` overheat caps. For `wk`, the flex anchor is always
  `zone_demand.t_comfort_day_c` (which `schedule_projection` sets to daytime or
  return comfort); all other zones anchor on `t_set_c`.
- **During active `DHW` (`dhw_active_now`):** Closes all CV valves
  (`WAITING_FOR_PRIMARY` + `DHW_ACTIVE` when below effective target, else `OFF`
  \+ `ON_TARGET`) and never forces the heat pump (`Room XOR Tank`).
- **Planned CV path:** When `wp_cv_planned` is active with `wk`, opens `wk` plus
  only actively demanding, preheating, or hybrid-office floor-piggyback zones
  (no unconditional bathroom overheat bonus).
- **Manifold-first 3-step `Sink-Gate`:** When no CV run is planned, `Sink-Gate`
  protects the 9 kW compressor (`>= tcap_min_thermal_power_w`) from
  short-cycling into a single small room:
  1. **Demand bundle:** Bundles urgent plus waiting upper zones and office floor
     piggyback at
     `initial_supply_c = clamp(round(max_urgent_floor + 7 + min(3, max(0, (max_urgent_deficit - 0.6) * 3))), min_sup, max_sup)`.
  1. **Same-manifold flex:** Adds eligible `ANTI_SHORT_CYCLE_SINK` zones on
     `active_manifolds` and sweeps candidate `T_sup` (`26..30 °C`, or up to
     `t_sup_max_c` when `wk` is urgent).
  1. **Other-manifold flex:** Adds remaining eligible flex zones on other
     manifolds (including `wk`, additionally guarded by
     `t_surface_est_c < max_surface_temp_c - 0.40 °C`) and sweeps `T_sup`
     upward.
- **Frost bypass & deferral:** Any zone `< 15.0 °C` (`FROST_GUARD`) bypasses
  `Sink-Gate` deferral by running Step 3 at the highest candidate `T_sup` (for
  `HYBRIDE_KANTOOR`, hydronic frost guard is suppressed while
  `office_ac_available` is `True`). Otherwise, insufficient sink emits
  `DEFERRED_NO_SINK` for urgent zones and `WAITING_FOR_PRIMARY` for waiting
  zones.

## 5. `hybrid_office`, `MhiAcGuard` & `sonoff_guard`

### Hybrid Attic Office (`hybrid_office.py`)

`hybrid_office.py` coordinates the attic `MHI` split-AC and floor loop across 4
`OfficeMode` states (`OFF`, `FLOOR_PIGGYBACK`, `AC_PREHEAT`, `AC_MAINTAIN`).
When ground-floor CV makes `floor_heat_available=True`, it prefers floor-only
`FLOOR_PIGGYBACK` and keeps the AC off. Otherwise, it runs twin-driven
`AC_PREHEAT` (`estimate_office_ac_preheat_lead_time_min()`, `[15, 60] min`,
`"medium"` fan) before active blocks/returns or on cold boosts, and
`AC_MAINTAIN` (`"quiet"`/`"low"` fan hysteresis over `[0.3, 0.5] °C`). It
protects the `15.0 -> 15.5 °C` frost floor via quiet `AC_MAINTAIN` when AC is
available, while respecting active defrost vetoes and `MHI` manual overrides
(which still allow floor piggyback).

### `MhiAcGuard` (`mhi_ac_guard.py`)

- **`sent_mono: float | None`:** `None` marks adopted or restored state with no
  active echo-grace window. A monotonic timestamp starts the `15 s`
  `MHI_ECHO_GRACE_S` window so stale ESPHome/HA echoes are not misclassified as
  manual IR remote overrides (`3 h` / `HARDWARE_OVERRIDE_DURATION_S`, `0.25 °C`
  temp tolerance, case-normalized `fan_mode`).
- **`_reacquire_pending` anti-relatch:** Set when an override expires or is
  cleared so live IR state sitting on the bus does not immediately re-latch a
  new override. It clears when live state reports `"off"`, matches desired
  state, `send_command` is `False`, or `confirm_dispatch(SUCCEEDED)` records a
  new command.
- **Post-apply confirmation (`confirm_dispatch()`):** `step()` never mutates
  `_last_sent_cmd` or `_sent_mono` before dispatch. `SUCCEEDED` commits the
  command, `NOT_ATTEMPTED`/`FAILED_CLEAN` leave confirmed state untouched, and
  `UNCERTAIN` clears `_last_sent_cmd` / `_observed_mode` with a `15 s` grace
  hold (`_reacquire_pending=True`).

### `sonoff_guard` (`sonoff_guard.py`)

- **Phase-1 vs. Phase-2 mutex:** Phase-1 scheduling lives in `domain/planner/`
  (disjoint slots), whereas Phase-2 enforcement runs every minute here. An
  active heat pump on `Tank` or internal backup heater immediately forces
  `Sonoff` OFF, while an active `Sonoff` sets `defer_planned_dhw=True` so
  heat-pump `DHW` waits at least one tick for relay off-confirmation.
- **Ownership (`owned_by_bb`) & session latch:** External or manual `Sonoff`
  runs stay untouched unless `Tank` or backup-heater safety cuts them off. Once
  a managed run hits `cutoff_c` (default `62.0 °C`),
  `legionella_session_latched` holds it OFF across the `2.0 K` hysteresis band.
  Stale or missing tank temperature turns off managed runs and defers planned
  `DHW` if an external run is live.
- **Streaks & deadband freeze `[59.5, 60.0) °C`:** The `>= 60.0 °C`
  sterilization streak (`900 s` / 15 min) increments at `>= 60.0 °C`, resets
  strictly below `59.5 °C`, and **freezes** inside `[59.5, 60.0) °C` so sensor
  jitter near `60 °C` does not wipe out progress. Hot-skip streak requires
  `300 s` within `1.0 °C` of target (`DHW_HOT_SKIP_MARGIN_C`).
