# Domain Control Layer (`custom_components/betonbatterij/domain/control/`)

*Scope: User-facing behavior (modes, comfort rules, hardware safety limits,
hybrid office, legionella) lives in local `features/`. This guide covers only
the **code-level architecture, state transitions, and non-obvious invariants**
not described there.*

## 1. Two Call Contexts & Strict Execution Ordering

The 8 modules in `domain/control/` serve two distinct cadences:

1. **Planning-time arbitration** (called by
   `domain/planner/planning_pipeline.py` every 15 min): `mode_controller` ->
   `zone_arbiter.arbitrate()` -> `hybrid_office.evaluate_hybrid_office()`
   - **Strict ordering invariant:** `zone_arbiter` is strictly waterside and
     never mutates AC state. `hybrid_office` **must** run after `zone_arbiter`
     because it reads `ZoneArbitrationResult` to decide whether ground-floor CV
     makes `FLOOR_PIGGYBACK` available for the attic office.
1. **Real-time 1-minute execution**
   (`execution_pipeline.step_domain_execution()`):
   - Evaluates `sonoff_guard` **first** (`tank_completed=False`) so its Phase-2
     mutex output (`defer_planned_dhw`) reaches `HpExecutionFSM.step()`.
   - Runs `mhi_ac_guard.step()` and `hp_execution_fsm.step()` on the same
     `ControlIntent` and `ExecutionTelemetry`.
   - Re-evaluates `sonoff_guard` with `tank_completed=True` **only after**
     `fsm.step()` confirms DHW finished without a `DEFROST_HOLD`, `SAFE_HOLD`,
     or `COOLING_PASSTHROUGH` veto.

## 2. `ActuatorStepPlan` Contract (`None`-Semantics)

`step_domain_execution()` returns a single idempotent `ActuatorStepPlan` to
`ha_bridge/actuators.py`:

- **`None` means "do not write / no-op"** (zero HA service call) on every
  command field (`wp_z1_mode_cmd`, `wp_z1_target_cmd`, `wp_operating_mode_cmd`,
  `wp_force_dhw_cmd`, `wp_dhw_target_cmd`, `ec_pump_cmd`, `sonoff_cmd`,
  `mhi_ac_cmd`).
- **`valve_cmds` is a sparse diff map:** only valves whose state must change
  appear in the dict.
- **`follow_up_delay_s`:** When non-`None` (e.g. `5 s` during
  `PUMP_STOP_DRAIN`), tells `coordinator.py` to schedule a one-shot follow-up
  execution tick rather than waiting a full minute before closing valves.
- **`desired` vs. `*_cmd`:** `desired` captures the logical target state for
  telemetry/diagnostics; `*_cmd` holds only the deltas that must actually be
  dispatched this tick.

## 3. Hydraulic Decoupling & 12-State `HpExecutionFSM`

### Why Secondary Buffer Harvesting Coexists with `Room XOR Tank`

The 200 L parallel buffer physically decouples the **primary loop** (heat pump
and 3-way valve switching between `Room` and `Tank`) from the **secondary loop**
(15 W EC pump and floor manifolds). `Room XOR Tank` applies to the primary heat
pump; while the primary loop heats the DHW tank (`DHW_RUNNING`), the secondary
loop may still harvest residual buffer heat into open floor loops without
violating `Room XOR Tank`.

### Dispatch Split & Override Precedence

`HpExecutionFSM.step()` evaluates overrides before active state handlers:

1. **Global interceptors** (evaluated every tick before state dispatch):
   - **Priority-0 defrost veto** -> `DEFROST_HOLD` (freezes Z1 writes, holds
     current valves/pump safe, waits `300 s` recovery after defrost clears).
   - **Global overrides** -> `COOLING_PASSTHROUGH` (WP `Cool` mode active) or
     `SAFE_HOLD` (e.g., `wp_heating_mode != "direct"` — in compensation-curve
     mode Z1 writes would shift the curve `-5..+5` instead of setting °C).
1. **Inline transition states** handled directly in `step()`:
   - `MIN_OFF_COOLDOWN` -> falls through immediately into `IDLE_OFF` on the same
     tick once cooldown expires.
   - `PUMP_STOP_DRAIN` -> waits for the EC pump to spin down / relay to confirm
     before closing valves, then transitions to `MIN_OFF_COOLDOWN` or
     `IDLE_OFF`.
1. **Handler-table states** (`_ACTIVE_STATE_HANDLERS`):

```mermaid
stateDiagram-v2
    [*] --> IDLE_OFF
    IDLE_OFF --> VALVE_PREOPEN : CV / solo / frost demand
    IDLE_OFF --> DHW_RUNNING : DHW intent (not deferred or already completed)
    IDLE_OFF --> SUMMER_EXERCISE : weekly anti-seize window
    VALVE_PREOPEN --> START_KICK : valve pre-open >= 228 s (cold start)
    VALVE_PREOPEN --> CV_RUNNING : compressor already running
    START_KICK --> CV_RUNNING : compressor confirmed running
    START_KICK --> BUFFER_HARVEST : timeout / demand cleared
    CV_RUNNING --> BUFFER_HARVEST : demand cleared (buffer warm)
    CV_RUNNING --> PUMP_STOP_DRAIN : stop without harvest
    DHW_RUNNING --> BUFFER_HARVEST : 3-way Tank -> Room & secondary warm
    DHW_RUNNING --> PUMP_STOP_DRAIN : 3-way Tank -> Room & sec pump on
    DHW_RUNNING --> MIN_OFF_COOLDOWN : 3-way Tank -> Room & sec pump off
    BUFFER_HARVEST --> PUMP_STOP_DRAIN : harvest exhausted / 30 min cap
    SUMMER_EXERCISE --> PUMP_STOP_DRAIN : exercise complete
    PUMP_STOP_DRAIN --> MIN_OFF_COOLDOWN : drain done & cooldown active
    PUMP_STOP_DRAIN --> IDLE_OFF : drain done & cooldown clear
    MIN_OFF_COOLDOWN --> IDLE_OFF : cooldown elapsed
```

### Non-Obvious FSM & Guard Mechanics (`hp_execution_fsm.py`, `hp_guards.py`)

- **DHW re-trigger latch (`_dhw_completed_intent_utc`):** Because the planner
  runs every 15 min while the FSM runs every 1 min, a finished DHW cycle stamps
  `intent.generated_utc` so the FSM does not immediately re-trigger DHW on the
  next 1-minute tick before the planner publishes a fresh intent.
- **Per-tick rollback & EEPROM buckets (`EepromBudget`,
  `FsmRollbackSnapshot`):** Every tick snapshots FSM state and writes tagged by
  bucket (`"z1_heat"`, `"z1_off"`, `"dhw_start"`, `"dhw_safe"`). If
  `ha_bridge/actuators.py` reports failed buckets, the coordinator rolls back
  the corresponding FSM/budget mutations so in-memory state stays aligned with
  physical hardware. Safety and shutoff commands bypass the 24 h EEPROM write
  cap.
- **Conservative `±60 s` NTP restart anchors (`hp_guards.py`):** Persisted
  timestamps are UTC epochs, while runtime guards use `time.monotonic()`. On
  restart, minimum-duration guards (min-run, min-off) **subtract** `60 s` from
  reconstructed elapsed time (never ending a guard prematurely), while
  maximum-duration guards (harvest cap) **add** `60 s` (never overshooting a
  limit) to absorb NTP clock skew.

## 4. Waterside Arbitration & Solo Sink-Gate (`zone_arbiter.py`)

- **Two distinct paths:** When the planner schedules CV (`planned_cv_active`),
  `zone_arbiter` opens `wk` plus eligible piggyback zones (checking PVC limits
  and zone schedules/overrides). When no CV is planned, it classifies upper
  zones into solo buckets (`frost`, `boost`, `preheat`, `comfort_deficit`,
  `office`) and applies the **3-step Sink-Gate** (`>= 3.5 kW` estimated sink
  capacity) before allowing the 9 kW compressor to start.
- **Frost bypass:** Any zone below `15.0 °C` bypasses Sink-Gate immediately so
  frost protection is never blocked by short-cycling guards.
- **Ground-floor co-run assistance:** If solo upper zones fall short of the sink
  threshold, `wk` may temporarily co-open up to its anti-short-cycling air and
  surface ceilings to provide thermal sink mass.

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
- **Atomic rollback (`_MhiRollbackSnapshot`):** Mirrors the FSM rollback pattern
  if the HA climate service call fails.

### `sonoff_guard` (`sonoff_guard.py`)

- **Phase-1 vs. Phase-2 mutex:** Phase-1 lives in `domain/planner/` (schedules
  legionella and WP DHW into disjoint slots). Phase-2 lives here in the 1-minute
  loop: active WP `Tank`/backup-heater immediately forces Sonoff OFF, while an
  active Sonoff sets `defer_planned_dhw=True` so the FSM waits at least one tick
  for relay off-confirmation before starting WP DHW.
- **Ownership (`owned_by_bb`) & session latch:** Manual/external Sonoff runs
  (e.g. negative-price boost) are preserved unless WP `Tank` safety forces a
  cutoff. Once a managed run hits `cutoff_c`, `legionella_session_latched` holds
  it OFF across the hysteresis band so the relay cannot chatter.
- **Deadband freeze `[59.5, 60.0) °C`:** The `>= 60 °C` streak counter
  increments at `>= 60.0 °C`, resets strictly below `59.5 °C`, and **freezes**
  inside `[59.5, 60.0) °C` to prevent single-bit sensor noise near `60 °C` from
  wiping out an almost-complete 15-minute sterilization streak.
