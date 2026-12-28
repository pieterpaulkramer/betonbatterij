# Domain Thermal Twin Layer (`custom_components/betonbatterij/domain/twin/`)

*Scope: User-facing twin capabilities (which zones are modeled, PV proxy,
manual/weekly calibration, rollback, CSV/snapshot export) live in local
`features/`. This guide covers only the **mathematical formulation, numerical
optimizations, hydraulic/calorimetric mechanics, and anti-overfitting
calibration pipeline** not described there.*

## 1. Data & Estimation Pipeline (11 Modules)

`domain/twin/` contains **11 modules** and depends strictly on
[`domain/physics/`](../physics/README.md) (`building.py`, `solar_weather.py`,
`cop.py`), `domain/` leaf modules, and root `const.py` (never `forecast/`,
`planner/`, or `control/`).

```mermaid
flowchart LR
    raw["60-col telemetry rows"] --> prep["preprocessing.py<br/>ETL, HistoryCache, Q_fh SSOT"]
    prep --> sol["physics/solar_weather.py<br/>NOAA POA, IAM, interfloor"]
    prep --> hyd["hydraulics.py<br/>epsilon-NTU, buffer offsets, gamma_cal"]
    sol --> kf["zoh_kalman.py<br/>online 3x3 ZOH + Tobit/Joseph KF"]
    hyd --> kf
    prep --> tape["kalman_tape.py<br/>PrecomputedZoneTape (fast_300)"]
    prep --> bank["episode_bank.py<br/>365d stratified clean windows"]
    tape --> cal["zone_calibration.py + huber_lm.py<br/>K_hx + Box Huber-LM MAP"]
    bank --> cal
    prep --> cop["cop_calibration.py<br/>P1 bias + Huber MAP COP fit"]
    cal --> eval["evaluation.py<br/>14d holdout + 6h live FIFO"]
    kf --> eng["engine.py<br/>DigitalTwinEngine facade"]
    cal --> eng
    cop --> eng
    eval --> eng
```

## 2. 3×3 ZOH Discretization & Kalman Filter (`zoh_kalman.py`)

### Continuous State-Space Model & Conditioning

Each modeled zone (`wk`, `kantoor`) tracks a 3-element state vector and 7-input
exogenous/actuator vector:

- **State:** `x = [T_air, T_floor, d_est]^T` (`[°C, °C, W]`), where `d_est` is
  an Ornstein-Uhlenbeck (OU) unmodeled thermal disturbance (cooking, occupancy,
  drafts) with time constant `tau_d_h`.
- **Inputs:** `u = [T_out, T_up, T_down, I_sol, Q_fh, Q_int, Q_ac]^T`.
- **Similarity balancing `S = diag(1, 1, 1e-3)`:** Because `T_*` is O(10 °C)
  while `d_est` is O(100–1000 W), the continuous matrix `A_c` is
  ill-conditioned. Discretization transforms `A_tilde = S A_c S^-1` (scaling
  `d_est` to kW), applies 12-term Taylor scaling-and-squaring to obtain exact
  `(A_d, B_d = Psi(dt) @ B_c)` across all 7 input columns, computes `Q_d` via a
  12-term unit-basis Lyapunov-Taylor integral, and unscales (`1e3` / `1e6`) back
  to W.
- **Caching invariant:** Discretization matrices are `@lru_cache(maxsize=512)`
  keyed directly on `frozen=True` `ZoneParameters` and `dt_s`.

### Asymmetric Open-Window Decay & Quantized Sensors

- **Asymmetric vent decay:** When an open-window draft is detected or
  `d_est < -150 W`, air (row 0), disturbance (row 2), and covariance `P` switch
  to a fast `20 min` decay (`TAU_D_VENT_S`) so air recovers quickly after
  closing a window, while the concrete slab row (row 1) keeps nominal `tau_d_h`
  so short drafts do not corrupt estimated slab temperature.
- **Quantized Zigbee sensors (`ResolutionDetector` + Tobit update):** Coarse
  `0.1 °C` sensors produce flat plateaus. `tobit_equivalent_innovation()`
  computes truncated-Gaussian moment-matched `(e_eff, r_eff)` during deadband
  plateaus, and `joseph_scalar_update()` applies a numerically positive-definite
  scalar Joseph update for `H = [1, 0, 0]`.
- **Cold-start equilibrium:** Initial `T_floor` uses a quasi-steady-state
  slow-manifold estimate (blended with pipe equilibrium when the pump is active)
  rather than setting `T_floor = T_air`.

## 3. Calibration Fast-Path Tape (`kalman_tape.py`)

Running 90-day nonlinear MAP optimization in pure Python on a Raspberry Pi 4
cannot allocate objects or re-run hydraulics per residual evaluation:

- **`PrecomputedZoneTape`** precomputes parameter-independent 1D arrays
  (`MeasMode`, `WindowSpec`, slopes, process-noise base terms, and a `fast_300`
  boolean mask identifying nominal `300 s` steps that reuse cached
  `(A_d, B_d, Q_d)` without re-discretization).
- **Unrolled scalar Joseph path:** `run_kalman_on_tape()` unrolls the 3×3
  algebra into scalar locals — algebraically identical to `ZoneKalmanEstimator`
  but with zero per-step allocations.
- **`khx_ratio` vs. `khx_scale_act` (`preprocessing.py`):** During calibration,
  active heating heat transfer `Q_fh` scales with candidate `K_hx` via
  `compute_khx_scaling()` / `compute_step_q_fh_w()` without re-running the full
  10-group hydraulic pass inside the LM loop, while passive buffer-harvesting
  steps preserve their measured buffer drop.

## 4. Hydraulics, Buffer Offsets & Calorimetry (`hydraulics.py`, `preprocessing.py`)

- **10-group epsilon-NTU `HydraulicModel`:** Allocates buffer outflow across all
  10 manifold groups using rotameter flow shares and group `K_hx`, models 8
  unmodeled zones via lightweight 1-node slab proxies, and routes 25% of
  first-floor downward slab loss (`q_leak_1e_to_wk_w`) into `wk`'s known
  internal gains.
- **Single-application `BufferSensorOffsets`:** Stationary `0 Hz` sniffing
  windows calibrate `buf_top_offset_c` and `buf_bot_offset_c`. Telemetry rows
  always store **raw** buffer temperatures; offsets are applied strictly
  **once** inside `hydraulics.py` / `preprocessing.py` (whereas `t_bg_ret_c` is
  pre-offset at ingestion in `telemetry/accumulator_core.py`).
- **Telescoped calorimetric scaling (`gamma_cal`):** Compares primary heat
  delivery against secondary manifold sum over 30-minute windows to adjust
  calorimetric scale within `[0.75, 1.25]`.
- **Single-source ETL (`preprocessing.py`):** `HistoryCache` caches parsed
  columns; `compute_train_holdout_split()` partitions chronology into train and
  14-day holdout slices while tracking raw vs. LTS row coverage.

## 5. Optimization & Anti-Overfitting Calibration (`huber_lm.py`, `episode_bank.py`, `zone_calibration.py`, `evaluation.py`)

- **Box-Projected Huber Levenberg-Marquardt (`huber_lm.py`):** Pure-Python MAP
  solver combining Huber IRLS weights (robust to outliers via MAD scaling),
  Gaussian Day-1 priors, and active-set box-KKT ray-clamping to enforce physical
  parameter bounds. Also computes posterior covariance, Fisher information, and
  collinearity warnings.
- **Two-stage `K_hx` + trajectory MAP (`zone_calibration.py`):**
  1. **Seasonal gate:** Blocks calibration unless 7-day mean outdoor temp is
     `< 14 °C` and recent cooling contamination is absent.
  1. **Steady-state `K_hx` pass (`calibrate_k_hx_robust`):** Fits ground-floor
     `wk` first, then subtracts `wk` to isolate `kantoor`, capped at physical
     heat-exchanger effectiveness `epsilon <= 0.85`.
  1. **Joint trajectory MAP (`_fit_zone_map_parameters`):** Balances window
     weights across regimes (`1 / sqrt(max(1, count / 6))`) and applies **Fisher
     gating** — unexcited parameters (`info_j < 0.05 * prior_precision`) revert
     to `current_params` rather than drifting toward Day-1 priors.
  1. **Anti-overfitting training vs. holdout split:** Training rollouts force
     `d_est = 0` at window start so the optimizer cannot hide parameter bias in
     the disturbance state. Holdout evaluation (`evaluate_14d_hindcast`) starts
     from the full posterior and compares candidate vs. current and Day-1 priors
     using consistent state reconstruction.
  1. **Tiered holdout veto:** Rejects updates that degrade overall `J_eval`,
     exceed per-regime caps on `heating_and_coast`, or fail the 2-tier
     `|bias_end|` veto (unconditional reject above `0.35 °C`, conditional above
     `0.15 °C`).
  1. **EMA damping (`auto_weekly`):** Blends 20% new / 80% old (while avoiding
     double-damping `K_hx` via `keep_new_khx`).
- **Stratified `SeasonalEpisodeBank` (`episode_bank.py`):** Retains clean
  `night`, `heat`, `solar`, and `ac` windows for 365 days across seasons.
  **Conditional passive LTS exemption:** LTS backfill rows are normally excluded
  from active heat calibration, but passive `night`/`solar` windows are exempted
  if all active heat sources stayed verified OFF across the 2 h pre-window and
  rollout.

## 6. COP Calibration & `DigitalTwinEngine` Concurrency (`cop_calibration.py`, `engine.py`)

- **COP calibration (`cop_calibration.py`):** Evaluates live expected CV-COP
  from raw telemetry rows and fits Carnot efficiency for CV, a 2-stage DHW curve
  (compressor up to `51.0 °C`, backup/auxiliary slope above), an asymmetric
  Gaussian evaporator frost penalty around `0 °C`, and nocturnal P1 flank bias
  correction via inline 1D/2D Huber IRLS/LM fitters. Deterministic forward COP,
  frost penalty, T-CAP minimum thermal output, and electrical power correction
  live in `domain/physics/cop.py`.
- **3-phase lock-free calibration (`engine.py`):**
  1. `capture_calibration_context()` (fast snapshot on coordinator loop, stamps
     `param_epoch`).
  1. `@staticmethod compute_calibration_plan()` (CPU-heavy pure function run in
     executor thread with zero mutation of live engine state).
  1. `apply_calibration_plan()` (checks `param_epoch` to abort stale runs,
     pushes previous state onto the 8-deep rollback stack, replays 48 h, and
     bumps `param_epoch` so the planner detects updated parameters).
- **Thread-safe planner handoff:** `build_planning_snapshot()` returns an
  immutable `TwinPlanningSnapshot` + `CompiledHorizonStepper` so
  `domain/planner/` never touches mutable `DigitalTwinEngine` state.
- **Bayesian priors & live evaluation:** `priors.py` holds Bayesian Day-1
  thermal/COP/hydraulic priors, buffer sensor offset priors, and calibration box
  bounds (fixed physical building, glazing, water, and valve constants live in
  `domain/physics/building.py`); `evaluation.py` also maintains a rolling 6-hour
  FIFO `LiveHindcastTracker` for online error monitoring.

## 7. Glossary

| Term / Shorthand              | Meaning in `domain/twin/`                                                                                                                       |
| :---------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------- |
| `ZOH`                         | Zero-Order Hold — exact discrete-time integration of piecewise-constant inputs over a 5-min step.                                               |
| `POA` / `IAM`                 | Plane-Of-Array solar irradiance (`W/m²`) and multi-pane Fresnel Incidence Angle Modifier.                                                       |
| `K_hx`                        | Effective floor-loop heat-exchange conductance (`W/K`) between supply water and the slab.                                                       |
| `epsilon-NTU`                 | Heat-exchanger effectiveness–NTU method allocating buffer heat across the 10 manifold groups.                                                   |
| `khx_ratio` / `khx_scale_act` | Ratio of candidate vs. baseline `K_hx` and the resulting active-heating `Q_fh` multiplier used inside calibration loops.                        |
| `gamma_cal`                   | Telescoped 30-min calorimetric scale factor (`[0.75, 1.25]`) reconciling primary and secondary heat meters.                                     |
| `P1 flank bias`               | Systematic electric-power offset observed on the smart-meter P1 flank vs. internal heat-pump power readings.                                    |
| `MAP` / `IRLS` / `MAD`        | Maximum A Posteriori fit (data + Gaussian Day-1 prior), Iteratively Reweighted Least Squares (Huber), Median Absolute Deviation residual scale. |
| `J_eval` / `bias_end`         | Holdout open-loop hindcast objective (`°C`) and end-of-window signed temperature bias (`°C`) used by the acceptance veto.                       |
