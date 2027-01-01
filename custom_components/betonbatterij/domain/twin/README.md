# Domain Thermal Twin Layer (`custom_components/betonbatterij/domain/twin/`)

*Scope: User-facing Digital Twin capabilities (modeled zones, PV proxy,
manual/weekly calibration, rollback, CSV/snapshot export) live in local
`features/`. This guide covers the **mathematical formulation, numerical
optimizations, hydraulic/calorimetric mechanics, and anti-overfitting
calibration pipeline**.*

`domain/twin/` maintains a live state estimate of indoor air, concrete slab
temperature, and unmodeled heat disturbances for the modeled zones (`wk`,
`kantoor`), and self-calibrates thermal, hydraulic, and `COP` parameters without
overfitting sparse field data.

## 1. Data & Estimation Pipeline

Raw 5-minute `RingBuffer` telemetry flows through preprocessing and
solar/hydraulic models into two consumers: an online `ZOH Kalman` filter that
tracks live zone state, and an offline calibration pipeline that validates
updated parameters before committing them to `DigitalTwinEngine`.

`domain/twin/` depends strictly on [`domain/physics/`](../physics/README.md)
(`building.py`, `solar_weather.py`, `cop.py`), `domain/` leaf modules, and root
`const.py`. It never imports `forecast/`, `planner/`, or `control/`.

```mermaid
flowchart LR
    raw["RingBuffer telemetry rows"] --> rawstep["raw_step.py<br/>single-row parse + live COP"]
    raw --> prep["preprocessing.py<br/>batch ETL, HistoryCache, Q_fh SSOT"]
    rawstep --> kf["zoh_kalman.py<br/>online 3x3 ZOH + Tobit/Joseph KF"]
    prep --> sol["physics/solar_weather.py<br/>NOAA POA, IAM, interfloor"]
    prep --> hyd["hydraulics.py<br/>epsilon-NTU, buffer offsets, gamma_cal"]
    sol --> kf
    hyd --> kf
    kf --> lh["live_hindcast.py<br/>6h live FIFO + report codec"]
    prep --> tape["kalman_tape.py<br/>PrecomputedZoneTape (fast_300)"]
    prep --> bank["episode_bank.py<br/>365d stratified clean windows"]
    tape --> cal["zone_calibration.py + huber_lm.py<br/>K_hx + Box Huber-LM MAP"]
    bank --> cal
    prep --> cop["cop_calibration.py<br/>P1 bias + Huber COP fit"]
    cal --> eval["evaluation.py<br/>14d holdout"]
    kf --> eng["engine.py<br/>DigitalTwinEngine facade"]
    lh --> eng
    rawstep --> eng
    cal --> eng
    cop --> eng
    eval --> eng
```

## 2. 3×3 `ZOH Kalman` Filter (`zoh_kalman.py`)

### Continuous State-Space Model & Conditioning

Each modeled zone (`wk`, `kantoor`) tracks a 3-element state vector driven by a
7-input exogenous and actuator vector:

- **State:** `x = [T_air, T_floor, d_est]^T` (`[°C, °C, W]`), where `d_est` is
  an Ornstein-Uhlenbeck (OU) unmodeled thermal disturbance (cooking, occupancy,
  drafts) with time constant `tau_d_h`.
- **Inputs:** `u = [T_out, T_up, T_down, I_sol, Q_fh, Q_int, Q_ac]^T`.
- **Similarity balancing (`S = diag(1, 1, 1e-3)`):** Because `T_*` is O(10 °C)
  while `d_est` is O(100–1000 W), the continuous matrix `A_c` is
  ill-conditioned. To stabilize discretization, `zoh_kalman.py` transforms
  `A_tilde = S A_c S^-1` (scaling `d_est` to kW) and applies 12-term Taylor
  scaling-and-squaring to obtain exact `(A_d, B_d = Psi(dt) @ B_c)` across all 7
  input columns. It then computes `Q_d` via a 12-term unit-basis Lyapunov-Taylor
  integral and unscales (`1e3` / `1e6`) back to `W`.
- **Caching invariant:** Discretization matrices are `@lru_cache(maxsize=512)`
  keyed directly on `frozen=True` `ZoneParameters` and `dt_s`.

### Asymmetric Open-Window Decay & Quantized Sensors

- **Open-window hold & asymmetric vent decay:** A negative air innovation below
  `-max(0.20, 2.5 * sqrt(S_k))` paired with a 15-min cooling rate `< -0.8 K/h`
  triggers a `35 min` (`OPEN_WINDOW_HOLD_S`) hold with `K_floor = 0`. When
  `d_est < -1.0 W` and either `open_window_active` or `d_est < -150.0 W` holds,
  air (row 0), disturbance (row 2), and covariance `P` switch to a fast `20 min`
  decay (`TAU_D_VENT_S`) so air rebounds quickly after closing a window.
  Meanwhile, the concrete slab row (row 1) keeps nominal `tau_d_h` so short
  drafts do not corrupt estimated slab temperature.
- **Quantized Zigbee sensors (`ResolutionDetector` + Tobit update):** Coarse
  `0.1 °C` sensors produce flat measurement plateaus. During those deadband
  plateaus, `tobit_equivalent_innovation()` computes truncated-Gaussian
  moment-matched `(e_eff, r_eff)`, and `joseph_scalar_update()` applies a
  numerically positive-definite scalar Joseph update for `H = [1, 0, 0]`.
- **Cold-start equilibrium:** Initial `T_floor` uses a quasi-steady-state
  slow-manifold estimate (blended 50/50 with pipe equilibrium when the pump is
  active) instead of naively setting `T_floor = T_air`.

## 3. Calibration Fast-Path Tape (`kalman_tape.py`)

Running 90-day nonlinear MAP optimization in pure Python on a Raspberry Pi 4
cannot afford per-step object allocations or repeated hydraulic passes inside
each residual evaluation. `kalman_tape.py` removes both bottlenecks:

- **`PrecomputedZoneTape`:** Precomputes parameter-independent 1D arrays
  (`MeasMode`, `WindowSpec`, slopes, and process-noise base terms). It also
  builds a `fast_300` boolean mask marking nominal `300 s`, non-harvest,
  direct-measurement steps (without surface readings, cold-start caps, or draft
  slopes) so those steps reuse cached `(A_d, B_d, Q_d)` without
  re-discretization.
- **Unrolled scalar Joseph path:** `run_kalman_on_tape()` unrolls the 3×3
  algebra into scalar locals — algebraically identical to `ZoneKalmanEstimator`,
  but with zero per-step allocations.
- **`khx_ratio` vs. `khx_scale_act` (`preprocessing.py`):** During calibration,
  `compute_step_q_fh_w()` scales non-harvest active heating power `q_fh_hyd_w`
  by `khx_scale_act` rather than re-running the full 10-group hydraulic pass
  inside the LM loop. On passive `Buffer-Harvesting` steps, however, it
  recomputes
  `max(0.0, gamma_cal * u_prod * k_hx_w_k * (t_buf_top_c - t_floor_prev_c))`
  directly against the evolving latent slab temperature.

## 4. Hydraulics, Buffer Offsets & Calorimetry (`hydraulics.py`, `preprocessing.py`)

- **10-group `epsilon-NTU` `HydraulicModel`:** Allocates buffer outflow across
  all 10 manifold groups using rotameter flow shares and group `K_hx`. It models
  the 8 unmodeled zones via lightweight 1-node slab proxies and routes 25% of
  first-floor downward slab loss (`q_leak_1e_to_wk_w` from `slaapkamer`,
  `kamer_1e_zuid`, and `werkkamer_1e`) into `wk`'s known internal gains.
- **Single-application `BufferSensorOffsets`:** Stationary `0 Hz` sniffing
  windows (`>= 4` consecutive 5-min steps, `u_pump <= 0.02`,
  `v_prim >= 12 L/min`, `|t_wp_out - t_wp_in| <= 0.50 °C`) calibrate
  `buf_top_offset_c` and `buf_bot_offset_c` once at least 6 clean samples exist.
  Because telemetry rows always store **raw** buffer temperatures, those offsets
  are applied strictly **once** inside `hydraulics.py` / `preprocessing.py`. By
  contrast, `t_bg_ret_c` is pre-offset at ingestion in
  `telemetry/accumulator_core.py`, so `preprocessing.py` and `engine.py` pass
  `bg_ret_offset_c=0.0`.
- **Telescoped calorimetric scaling (`gamma_cal`):** Reconciles primary heat
  delivery against the secondary manifold sum over 30-minute (`6`-step) windows
  to adjust calorimetric scale within `[0.75, 1.25]`.
- **Single-source ETL (`preprocessing.py`):** `HistoryCache` caches parsed
  columns and recomputes hydraulics only when `K_hx` or buffer offsets change.
  `compute_train_holdout_split()` partitions chronology into train and holdout
  slices (creating a 14-day holdout once `>= 28 d` of raw Recorder data exist)
  while keeping raw non-LTS rows in both slices.

## 5. Optimization & Anti-Overfitting Calibration (`huber_lm.py`, `episode_bank.py`, `zone_calibration.py`, `evaluation.py`)

To keep weekly self-calibration from fitting noise or hiding parameter errors in
unmodeled disturbances, `domain/twin/` pairs bounded Huber-LM fitting with a
two-stage pipeline, Fisher gating, and strict holdout vetoes:

- **Box-Projected Huber Levenberg-Marquardt (`huber_lm.py`):** A pure-Python MAP
  solver combining Huber IRLS weights, Gaussian Day-1 priors, and active-set
  box-KKT ray-clamping to enforce physical parameter bounds. It outputs
  posterior covariance (with MAD-scaled residual variance), Fisher information
  diagonal, and collinearity pairs (`|rho| > 0.90`).
- **Two-stage `K_hx` + trajectory MAP (`zone_calibration.py`):**
  1. **Seasonal gate (`auto_weekly`):** Blocks calibration unless the 7-day mean
     outdoor temperature is `< 14.0 °C` and no cooling/summer/AC cool or dry
     contamination occurred in the last 48 h (unless overridden or blocked by an
     external `inhibit_reason`).
  1. **Steady-state `K_hx` pass (`calibrate_k_hx_robust`):** Fits steady
     `18..25 Hz` room-heating runs (`>= 40 min`, `u_pump >= 0.99`,
     `|ΔT_top| <= 0.25 °C`, `dT >= 2.0 K`, `q_cal > 400 W`). It fits
     ground-floor `wk` (+ `gang`) first while preferring BG-solo steps, then
     subtracts ground-floor delivery to isolate `kantoor`, capped at
     `min(1.65 * day1_scaled, 0.85 * flow * 69.73)` (`epsilon <= 0.85`).
  1. **Joint trajectory MAP (`_fit_zone_map_parameters`):** Balances window
     weights across regimes (`1 / sqrt(max(1.0, count / 6.0))`), freezes
     `eta_ac` (`< 4` AC windows) and `a_sol_m2` (`< 2` solar windows), and
     applies **Fisher gating** so unexcited parameters
     (`info_j < 0.05 * prior_precision`) revert to `current_params` instead of
     drifting toward Day-1 priors.
  1. **Anti-overfitting training vs. holdout split:** Training rollouts force
     `d_est = 0` at window start (`kalman_tape.evaluate_windows_on_tape`) so the
     optimizer cannot hide parameter bias inside the disturbance state. Holdout
     evaluation (`evaluate_14d_hindcast`) starts from the full posterior using
     dual parameter-consistent Kalman reconstruction against Day-1 priors.
  1. **Tiered holdout veto:** Rejects candidate updates that degrade overall
     `J_eval`, degrade passive regimes (`>= 5` windows) by `> +0.03 °C`, or
     exceed tighter `heating_and_coast` caps (`J_eval > +0.010 °C`,
     `RMSE_end > +0.015 °C`). It also rejects `|bias_end|` drift `> +0.03 °C`
     unconditionally above `0.35 °C`, and above `0.15 °C` unless
     `heating_and_coast` or overall `J_eval` improved by at least `0.05 °C`.
  1. **EMA damping (`auto_weekly`):** Blends 20% new / 80% old parameters while
     avoiding double-damping `K_hx` via `keep_new_khx`.
- **Stratified `SeasonalEpisodeBank` (`episode_bank.py`):** Retains the top-8
  clean `24 h` spin-up + `6 h` window episodes per `(zone, regime)` (`night`,
  `heat`, `solar`, `ac`) for 365 days across seasons. Under a **conditional
  passive LTS exemption**, LTS backfill rows are excluded from `heat`/`ac`
  calibration, whereas passive `night`/`solar` windows stay eligible if all
  active heat sources remained verified OFF across the 2 h pre-window and
  rollout.

## 6. Online Row Parsing, `COP` Calibration & `DigitalTwinEngine` Concurrency (`raw_step.py`, `cop_calibration.py`, `live_hindcast.py`, `engine.py`)

- **Online single-row interpreters (`raw_step.py`):** Holds `row_float()`,
  `RawStepParsed` / `parse_raw_step()`, and authoritative live expected CV-`COP`
  evaluation (`predict_live_expected_cop_from_row`, using offset-calibrated
  buffer top during `DHW`/idle/hot-boiler states). Extracting these out of
  `preprocessing.py` and `cop_calibration.py` keeps the live 5-minute path
  decoupled from batch ETL and keeps `domain/physics/cop.py` free of `const` and
  `solar_weather` imports.
- **`COP` calibration (`cop_calibration.py`):** Calibrates all 4 `CopParameters`
  with Fisher gating (`>= 5%` of Day-1 prior precision):
  - `delta_p_wp_bias_w` comes from clean nocturnal (`00:30–06:00`) compressor
    start/stop P1 flanks (`calibrate_p1_power_bias`), fused with the Day-1 prior
    (`sigma_obs = 10 W`).
  - `(eta_carnot_cv, beta_defrost)` uses 2D Box-Projected Huber LM on CV runs
    (`>= 60 min`); the asymmetric Gaussian frost shape itself stays fixed in
    `domain/physics/cop.py`.
  - `eta_carnot_dhw` uses 1D Box-Projected Huber IRLS on compressor-only `DHW`
    runs up to `50.5 °C` (`DHW_FIT_MAX_TEMP_C`). Above `51.0 °C`,
    `domain/physics/cop.py::predict_cop_dhw()` switches to a fixed `COP = 1.0`
    backup heater, so no auxiliary slope is fitted.
- **3-phase lock-free calibration (`engine.py`):** To keep slow optimization off
  the Home Assistant event loop, calibration runs in three steps:
  1. `capture_calibration_context()` takes a fast snapshot on the coordinator
     loop and stamps `param_epoch`.
  1. `@staticmethod compute_calibration_plan()` executes the CPU-heavy fit in an
     executor thread without mutating live engine state, including the off-loop
     48 h replay when any update is accepted.
  1. `apply_calibration_plan()` checks `param_epoch` to abort stale runs, pushes
     the previous state onto the 8-deep rollback stack, applies the 48 h replay
     plus optional catch-up rows, and bumps `param_epoch` so the planner detects
     updated parameters.
- **Thread-safe planner handoff:** `capture_planning_snapshot()` returns an
  immutable `TwinPlanningSnapshot` sharing read-only `ThermalTwinProtocol`
  methods with `DigitalTwinEngine` via `_ThermalTwinBase` (including
  `compile_horizon_stepper()`), ensuring `domain/planner/` never touches mutable
  engine state.
- **Bayesian priors & live evaluation:** `priors.py` holds Bayesian Day-1
  thermal/`COP`/hydraulic priors, buffer sensor offset priors, and calibration
  box bounds (while fixed physical building, glazing, water, and valve constants
  live in `domain/physics/building.py`). `live_hindcast.py` owns the canonical
  horizon constants (`HORIZON_6H_STEPS`, `HORIZON_AC_1H_STEPS`), the rolling
  6-hour (`72`-step) FIFO `LiveHindcastTracker` for online error monitoring, and
  `ZoneEvaluationReport` dictionary serialization (`zone_eval_report_to_dict`,
  `zone_eval_report_from_dict`). `episode_bank.py` imports `HORIZON_6H_STEPS`
  from `live_hindcast.py` rather than `evaluation.py`.

## 7. Glossary

| Term / Shorthand              | Meaning in `domain/twin/`                                                                                                                       |
| :---------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------- |
| `ZOH Kalman`                  | Zero-Order Hold Kalman filter — exact discrete-time integration of piecewise-constant inputs over a 5-min step.                                 |
| `POA` / `IAM`                 | Plane-Of-Array solar irradiance (`W/m²`) and multi-pane Fresnel Incidence Angle Modifier.                                                       |
| `K_hx`                        | Effective floor-loop heat-exchange conductance (`W/K`) between supply water and the slab.                                                       |
| `epsilon-NTU`                 | Heat-exchanger effectiveness–NTU method allocating buffer heat across the 10 manifold groups.                                                   |
| `khx_ratio` / `khx_scale_act` | Ratio of candidate vs. baseline `K_hx` and the resulting active-heating `Q_fh` multiplier used inside calibration loops.                        |
| `gamma_cal`                   | Telescoped 30-min calorimetric scale factor (`[0.75, 1.25]`) reconciling primary and secondary heat meters.                                     |
| `P1 flank bias`               | Systematic electric-power offset observed on the smart-meter P1 flank vs. internal heat-pump power readings.                                    |
| `MAP` / `IRLS` / `MAD`        | Maximum A Posteriori fit (data + Gaussian Day-1 prior), Iteratively Reweighted Least Squares (Huber), Median Absolute Deviation residual scale. |
| `J_eval` / `bias_end`         | Holdout open-loop hindcast objective (`0.65 * RMSE_end + 0.35 * RMSE_path`, `°C`) and end-of-window signed temperature bias (`°C`).             |
