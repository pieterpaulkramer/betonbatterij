# BetonBatterij Domain Layer (`custom_components/betonbatterij/domain/`)

Pure-Python thermal physics, Kalman state estimation, 15-minute receding-horizon
planning, and 1-minute hardware-safe control logic for **BetonBatterij
`v0.3.2`**.

## 1. Purity Contract & Acyclic Subpackage DAG

All **36 modules** in `domain/` use **only the Python standard library**
(`"requirements": []` in `manifest.json`). Every `__init__.py` inside `domain/`
is intentionally empty (zero barrel imports).

Enforced by AST tests in
[`tests/test_architectural_boundaries.py`](../../../tests/test_architectural_boundaries.py):

- **Zero forbidden imports:** No `homeassistant`, `ha_bridge`, `house_config`,
  `numpy`, `scipy`, `aiohttp`, `requests`, `urllib`, `socket`, `subprocess`,
  `pathlib`, `os`, `csv`, or `gzip` anywhere in `domain/` (including function
  bodies and `TYPE_CHECKING` blocks). All disk export and snapshot wire I/O
  lives in `ha_bridge/telemetry_export.py`.
- **Strict subpackage direction & zero cycles:**
  - **Leafs (`domain/`):** Allowed only intra-leaf dependencies (`primitives`,
    `time_utils`, `zones` -> none; `contracts` -> `primitives`;
    `control_contracts` -> `contracts`, `primitives`, `time_utils`, `zones`;
    `state_codec` -> `control_contracts`, `primitives`, `zones`).
  - **`domain/twin/` (12 modules):** May import leafs, sibling `twin/` modules,
    and root `const.py`; never imports `planner/` or `control/`.
  - **`domain/control/` (8 modules):** May import leafs, sibling `control/`
    modules, and physical constants only from `twin/priors.py` (never model
    priors `DAY1_*` / `PARAM_BOUNDS_*`); never imports `planner/`.
  - **`domain/planner/` (10 modules):** May import leafs, sibling `planner/`
    modules, and `twin/solar_weather.py` + `twin/priors.py` constants only
    (never model priors); `planning_pipeline.py` additionally orchestrates
    `control/{mode_controller,zone_arbiter,hybrid_office}`.

```mermaid
flowchart TD
    planner["domain/planner/ (10 modules)"]
    control["domain/control/ (8 modules)"]
    twin["domain/twin/ (12 modules)"]
    leafs["domain/ leafs (6 modules: primitives, time_utils, zones, contracts, control_contracts, state_codec)"]

    planner --> twin
    planner --> control
    planner --> leafs
    control --> twin
    control --> leafs
    twin --> leafs
```

## 2. Module Inventory (36 Modules)

### Shared Domain Leafs (`domain/`, 6 Modules)

| Module                 | Owns                                                                                                                                                                                                                                                                                     |
| :--------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `primitives.py`        | Finite-float parsing (`is_finite_float`, `parse_finite_float`, `opt_float`), `to_jsonable`, shared safety/DHW constants (`EMERGENCY_MIN_AIR_C = 15.0`, `C_BUF_WH_K`, `FLAT_REF_PRICE_EUR_KWH`, DHW helpers), and frost-guard hysteresis.                                                 |
| `time_utils.py`        | Pure-Python UTC/local timezone helpers (`Europe/Amsterdam` with DST fallback) and `compute_next_2300_local_utc`.                                                                                                                                                                         |
| `zones.py`             | Canonical 9-zone `ZoneKey` enum, `ZoneArchetype`, `ManifoldNodeId`, `ZONE_REGISTRY`, and canonical zone-alias normalization (`"wk"`, `"kantoor"`, ...).                                                                                                                                  |
| `contracts.py`         | Immutable (`frozen=True, slots=True`) twin dataclasses (`ThermalState`, `ZoneParameters`, `CopParameters`, `BufferSensorOffsets`, `SiteGeometry`, `ZoneSnapshot`, `CompiledHorizonStepper`, `ZoneEvaluationReport`, `CalibrationZoneOutcome`) and read-only `ThermalTwinProtocol`.       |
| `control_contracts.py` | Immutable planning/control/runtime contracts (`SystemMode`, `OptimizationGoal`, `ReasonCode`, `ValveIntentKind`, `ExecutionState`, `ZoneDemand` sum-types, `DayPlan`, `DhwPlan`, `LegionellaPlan`, `ControlIntent` with `Room XOR Tank`, `ActuatorStepPlan`, `RuntimePersistenceState`). |
| `state_codec.py`       | Statically typed JSON decoders (zero `get_type_hints` reflection) for `WeeklySchedule`, `UserPlannerOptions`, `RuntimePersistenceState`, and `ForecastCacheSnapshot`.                                                                                                                    |

### Thermal Twin (`domain/twin/`, 12 Modules)

| Module                | Owns                                                                                                                                                                                                                                                                                        |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `priors.py`           | Single source of truth for building geometry, fallback coordinates (`51.4, 5.5`), water/buffer constants, Day-1 `ZoneParameters`/`CopParameters`, box bounds, `DAY1_K_HX_BY_GROUP_W_K`, and unmodeled 1-node slab properties.                                                               |
| `solar_weather.py`    | NOAA solar position, multi-pane Fresnel IAM, PV-to-facade/roof irradiance projection with screen attenuation & curtailment fallback, sun-guarded outdoor temperature, 1st-floor interfloor boundaries, and `kantoor` split-AC/internal load physics.                                        |
| `hydraulics.py`       | 10-group epsilon-NTU `HydraulicModel`, dynamic `0 Hz` sniffing `BufferSensorOffsets` calibration, 200 L buffer bypass mixing, 30-min telescoped calorimetric scaling (`gamma_cal` in `[0.75, 1.25]`), 8 unmodeled slab proxies, 25% downward 1e ceiling leak, and sink-capacity estimation. |
| `preprocessing.py`    | Shared telemetry ETL (`parse_raw_step`, `PreprocessedHistory`, `HistoryCache`, `detect_lts_and_missing_prim_rows`, raw-aware `compute_train_holdout_split`, single-source `compute_step_q_fh_w`).                                                                                           |
| `zoh_kalman.py`       | Exact 3×3 ZOH discretization (`S = diag(1, 1, 1e-3)` balancing, 12-term Taylor scaling-and-squaring, unit-basis Lyapunov-Taylor `Q_d`), PVC surface divider, `ResolutionDetector`, Tobit deadband updates, Joseph-form scalar updates, and `ZoneKalmanEstimator`.                           |
| `kalman_tape.py`      | Parameter-independent 1D `PrecomputedZoneTape` and algebraically equivalent unrolled scalar Kalman/ZOH fast paths for multi-second 90-day LM calibration.                                                                                                                                   |
| `huber_lm.py`         | Shared pure-Python Box-Projected Huber Levenberg-Marquardt MAP solver (`solve_box_huber_lm`) with Fisher covariance and collinearity diagnostics.                                                                                                                                           |
| `cop_model.py`        | Carnot CV & 2-stage DHW (`51.0 °C` compressor ceiling) COP curves, evaporator frost penalty, live CV-COP readout, P1 flank bias identification, and Huber-LM COP fitting.                                                                                                                   |
| `evaluation.py`       | 14-day multi-regime open-loop hindcast evaluation (dual parameter-consistent reconstruction against Day-1 priors) and live 6-hour FIFO `LiveHindcastTracker`.                                                                                                                               |
| `episode_bank.py`     | Clean excitation window mining (`night`, `heat`, `solar`, `ac`) with conditional passive LTS exemption and 365-day stratified `SeasonalEpisodeBank`.                                                                                                                                        |
| `zone_calibration.py` | Steady-state `K_hx` calibration (`calibrate_k_hx_robust`), seasonal/cooling gate (`mean_7d < 14 °C`), and joint trajectory MAP calibration with tiered `heating_and_coast` holdout acceptance gating.                                                                                       |
| `engine.py`           | Stateful `DigitalTwinEngine` facade: 5-min online estimation, 48 h replay, 3-phase lock-free calibration (`capture` -> `@staticmethod compute` -> `apply`), 8-deep rollback stack, thread-safe `TwinPlanningSnapshot`, and full state serialization.                                        |

### 15-Minute Planner (`domain/planner/`, 10 Modules)

| Module                   | Owns                                                                                                                                                                                                                       |
| :----------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nl_calendar.py`         | Pure-Python Dutch public holidays, workday resolution (`resolve_workday_flag`), and local wall-clock afternoon anchor computation.                                                                                         |
| `forecast_bridge.py`     | 15-min UTC `HorizonForecast` builder (`EPEX` vs. `KWH` flat `0.10 €/kWh`), hourly weather interpolation, clear-sky POA solar disaggregation, Kasten-Czeplak cloud fallback, and exogenous projection.                      |
| `schedule_projection.py` | 7-priority `ZoneDemand` resolver, unmodeled preheat lead times, twin-backed vacation-return preheat, and `WkHorizonSchedule` projection.                                                                                   |
| `planner_objective.py`   | COP-monotone marginal thermal pricing (C0 continuous across negative EPEX), quadratic comfort penalties, no-arbitrage terminal value `V_term`, baseline-relaxed `+0.02 °C` guardrails, and BetonBatterij `SoC%` telemetry. |
| `rollout_evaluator.py`   | Per-tick `CompiledPlanContext` and First-Law 9 kW / 200 L buffer rollout evaluator accounting for the `wk`/`gang` manifold split, `+1.0 °C` Panasonic min-load float, and lexicographic safety ranking.                    |
| `block_search.py`        | 2-stage deterministic heating-block search (`CandidateGenerator` + Stage-2 local refinement) and receding-horizon hysteresis (`1.5 ct`).                                                                                   |
| `legionella_planner.py`  | Weekly 2.8 kW Sonoff sterilization planner (`60–62 °C`, 6–7 d window, Phase-2 breaker mutex, WP preheat ordering, negative-EPEX anti-postponement).                                                                        |
| `dhw_planner.py`         | Coupled 1-pass (+ max 2 overlap re-evals) daily WP DHW & CV planner (`12..28 h` window, fixed-energy anti-postponement rule, crash-safe guest `52 <-> 56 °C`).                                                             |
| `kpi_tracker.py`         | Daily + rolling 7-day KPI tracking (weighted EPEX price & savings %, compressor starts, active comfort %).                                                                                                                 |
| `planning_pipeline.py`   | Single 10-step pure-Python orchestrator turning `PlanningPipelineInput` into `PlanningPipelineOutput` + `Room XOR Tank` `ControlIntent`.                                                                                   |

### 1-Minute Control & Hardware Guards (`domain/control/`, 8 Modules)

| Module                  | Owns                                                                                                                                                                                                       |
| :---------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mode_controller.py`    | Effective mode resolution (`SLIM` / `AFWEZIG` / `ZOMER`), 72-hour rolling summer hysteresis (`>= 16 °C` enter / `<= 14 °C` or `wk` deficit exit), and WP cooling passthrough.                              |
| `zone_arbiter.py`       | 9-zone waterside valve arbiter (runs strictly before `hybrid_office`): planned-CV piggybacking, solo upper-floor 3-step Sink-Gate, and `< 15 °C` frost bypass.                                             |
| `hybrid_office.py`      | 4-state attic office controller (`OFF`, `AC_PREHEAT`, `AC_MAINTAIN`, `FLOOR_PIGGYBACK`) coordinating MHI split-AC and floor piggyback.                                                                     |
| `hp_guards.py`          | Panasonic Start-Kick target calculation (`ceil(inlet + 3.5)`), rolling 24 h `EepromBudget` with per-tick rollback, `BufferHarvestGuard`, and conservative `±60 s` NTP restart anchors.                     |
| `hp_execution_fsm.py`   | Deterministic 12-state heat-pump, wax-valve (`>= 228 s` overlap), and EC-pump execution FSM with Priority-0 defrost veto, Safe Step-Down (`outlet <= applied + 0.50 °C`), and secondary buffer harvesting. |
| `mhi_ac_guard.py`       | MHI attic split-AC defrost veto, `15 s` echo-grace tracker, IR-override latching until local `23:00`, `_reacquire_pending` anti-relatch flag, and failure rollback.                                        |
| `sonoff_guard.py`       | Real-time 1-minute Phase-2 WP/Sonoff hardware mutex, `62 °C` cutoff + `2 K` hysteresis, stale-sensor stop/deferral, and rising-edge `>= 60 °C` (15 min) / hot-hold (5 min) streaks.                        |
| `execution_pipeline.py` | 1-minute execution orchestrator coupling `sonoff_guard`, `hp_execution_fsm`, and `mhi_ac_guard` into one idempotent `ActuatorStepPlan`.                                                                    |

## 3. Core Physics & Control Invariants

- **Canonical zone keys:** Both thermal twin and hydraulic dictionaries use
  `"wk"` and `"kantoor"` consistently (no legacy `"kt"` zone IDs).
- **3×3 ZOH state & asymmetric vent decay:** State
  `x = [T_air, T_floor, d_est]^T` is balanced via `S = diag(1, 1, 1e-3)` and
  discretized with all 7 columns of `B_d = Psi(dt) @ B_c`. During open-window
  drafts or `d_est < -150 W`, air (row 0), disturbance (row 2), and `P`
  accelerate to `20 min` decay while the slab row (row 1) keeps nominal
  `tau_d_h`. `kalman_tape.py` unrolls the algebraically equivalent scalar Joseph
  update for `H = [1, 0, 0]` to keep 90-day LM fits fast without allocation
  overhead.
- **Dynamic buffer offsets & single application:** `BufferSensorOffsets`
  (`buf_top_offset_c`, `buf_bot_offset_c`) are calibrated from stationary `0 Hz`
  sniffing periods and applied **once** inside `HydraulicModel` /
  `preprocessing` from raw boundary readings.
- **Immutable `ZoneParameters`:** `@dataclass(frozen=True, slots=True)` is
  functionally required because `zoh_kalman` keys `@lru_cache(maxsize=512)`
  tables directly on `ZoneParameters`.
- **Safe MAP calibration:** Training starts open-loop rollouts with `d_est = 0`
  (preventing bias hiding), while 14-day evaluation starts from the full
  posterior. `episode_bank.py` exempts passive `night`/`solar` windows from LTS
  rejection only when all active heat sources stay verified OFF across the 2 h
  pre-window and rollout; `zone_calibration.py` enforces tighter
  `heating_and_coast` holdout bounds and a 2-tier `|bias_end|` veto before any
  parameter commit.
- **Safety-first planning & negative EPEX:** `CandidateEval.rank_key()` places
  feasibility and `pvc_violation_deg_h` strictly ahead of air overshoot, frost
  deficit, and cost; `check_guardrails_step` relaxes passive ceilings by
  `+0.02 °C` above the passive baseline so already-warm solar trajectories do
  not falsely mark every schedule infeasible. Under negative EPEX prices, DHW
  and legionella scoring freezes `nominal_energy_kwh` to the earliest feasible
  slot so standby cooling cannot reward delaying a run.
