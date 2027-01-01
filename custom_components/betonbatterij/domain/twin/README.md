# Domain Thermal Twin Layer (`custom_components/betonbatterij/domain/twin/`)

*Scope: User-facing Digital Twin capabilities (modeled zones, PV proxy,
manual/weekly calibration, rollback, CSV/snapshot export) live in local
`features/`. This guide covers the **online 3×3 ZOH Kalman filter,
hydraulic/calorimetric model, single-row parsing, live 6h hindcast tracker, and
`DigitalTwinEngine` facade**. Offline ETL, `SeasonalEpisodeBank`, Huber-LM MAP,
`COP`/zone calibration, 14-day holdout evaluation, and `pipeline.py` live in
[`domain/calibration/README.md`](../calibration/README.md).*

`domain/twin/` maintains a live state estimate of indoor air, concrete slab
temperature, and unmodeled heat disturbances for the modeled zones (`wk`,
`kantoor`). It contains **6 online modules** (`priors.py`, `hydraulics.py`,
`zoh_kalman.py`, `raw_step.py`, `live_hindcast.py`, `engine.py`) plus an empty
`__init__.py` — with **zero `calibration` imports** and **zero `episode_bank` /
`SeasonalEpisodeBank` ownership**.

## 1. Online Data & Estimation Pipeline

Live 5-minute `RingBuffer` rows flow through single-row parsing, solar and
hydraulic models, and the online `ZOH Kalman` filter inside `DigitalTwinEngine`.
`priors.py` serves as the shared single source of truth (SSOT) for both
`domain/twin/` and `domain/calibration/`.

`domain/twin/` depends strictly on [`domain/physics/`](../physics/README.md)
(`building.py`, `solar_weather.py`, `cop.py`), `domain/` leaf modules, and root
`const.py`. It never imports `calibration/`, `forecast/`, `planner/`, or
`control/`.

```mermaid
flowchart LR
    raw["Live 5m telemetry row"] --> rawstep["raw_step.py (single-row parse + live COP)"]
    priors["priors.py (shared Day-1 SSOT)"] --> hyd["hydraulics.py (epsilon-NTU, gamma_cal)"]
    priors --> kf["zoh_kalman.py (online 3x3 ZOH + Tobit/Joseph KF)"]
    sol["physics/solar_weather.py (NOAA POA, IAM, interfloor)"] --> kf
    rawstep --> kf
    hyd --> kf
    kf --> lh["live_hindcast.py (6h live FIFO + report codec)"]
    kf --> eng["engine.py (DigitalTwinEngine facade)"]
    lh --> eng
    rawstep --> eng
    hyd --> eng
    priors --> eng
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
- **Caching invariant:** `@lru_cache(maxsize=512)` caches discretization
  matrices directly by `frozen=True` `ZoneParameters` and `dt_s`.

### Asymmetric Open-Window Decay & Quantized Sensors

- **Open-window hold & asymmetric vent decay:** When air innovation drops below
  `-max(0.20, 2.5 * sqrt(S_k))` and the 15-min cooling rate is `< -0.8 K/h`, the
  filter triggers a `35 min` (`OPEN_WINDOW_HOLD_S`) hold with `K_floor = 0`.
  Similarly, when `d_est < -1.0 W` and either `open_window_active` or
  `d_est < -150.0 W` holds, air (row 0), disturbance (row 2), and covariance `P`
  switch to a fast `20 min` decay (`TAU_D_VENT_S`) so air rebounds quickly once
  the window closes. Meanwhile, the concrete slab row (row 1) keeps nominal
  `tau_d_h` so short drafts do not corrupt the estimated slab temperature.
- **Quantized Zigbee sensors (`ResolutionDetector` + Tobit update):** Coarse
  `0.1 °C` sensors produce flat measurement plateaus. During those deadband
  plateaus, `tobit_equivalent_innovation()` computes truncated-Gaussian
  moment-matched `(e_eff, r_eff)`, and `joseph_scalar_update()` applies a
  numerically positive-definite scalar Joseph update for `H = [1, 0, 0]`.
- **Cold-start equilibrium:** Initial `T_floor` uses a quasi-steady-state
  slow-manifold estimate (blended 50/50 with pipe equilibrium when the pump is
  active) instead of naively setting `T_floor = T_air`.

## 3. Hydraulics & Calorimetry (`hydraulics.py`)

- **10-group `epsilon-NTU` `HydraulicModel`:** Allocates buffer outflow across
  all 10 manifold groups using rotameter flow shares and group `K_hx`. It models
  the 8 unmodeled zones via lightweight 1-node slab proxies and routes 25% of
  first-floor downward slab loss (`q_leak_1e_to_wk_w` from `slaapkamer`,
  `kamer_1e_zuid`, and `werkkamer_1e`) into `wk`'s known internal gains.
  `domain/calibration/preprocessing.py` maintains exact batch ETL parity with
  `HydraulicModel`.
- **Single-application `BufferSensorOffsets`:** Telemetry rows always store
  **raw** buffer temperatures, so calibrated `buf_top_offset_c` and
  `buf_bot_offset_c` are applied strictly **once** inside `hydraulics.py` (and
  batch ETL in `domain/calibration/preprocessing.py`). By contrast, `t_bg_ret_c`
  is pre-offset at ingestion in `telemetry/accumulator_core.py` via
  `bg_manifold_return_offset_c`, so it is not offset again in `hydraulics.py` or
  `preprocessing.py`. The stationary `0 Hz` sniffing logic itself
  (`_SNIFFING_*`, `_trimmed_mean`, and `calibrate_buffer_sensor_offsets`) lives
  in [`domain/calibration/buffer_calibration.py`](../calibration/README.md).
- **Telescoped calorimetric scaling (`gamma_cal`):** Reconciles primary heat
  delivery against the secondary manifold sum over 30-minute (`6`-step) windows,
  adjusting the calorimetric scale within `[0.75, 1.25]`. The window buffer
  `_CalWindowEntry` remains in `hydraulics.py`.

## 4. Online Row Parsing, Shared Priors & `DigitalTwinEngine` (`raw_step.py`, `priors.py`, `live_hindcast.py`, `engine.py`)

- **Online single-row interpreters (`raw_step.py`):** Provides `row_float()`,
  `RawStepParsed` / `parse_raw_step()`, and authoritative live expected CV-`COP`
  evaluation (`predict_live_expected_cop_from_row`, using offset-calibrated
  buffer top during `DHW`/idle/hot-boiler states). This module keeps the live
  5-minute path decoupled from batch ETL (`domain/calibration/preprocessing.py`)
  and keeps `domain/physics/cop.py` free of `const` and `solar_weather` imports.
- **Exact Kalman parity:** The offline fast-path tape
  `domain/calibration/kalman_tape.py::run_kalman_on_tape()` is algebraically
  identical to `zoh_kalman.py::ZoneKalmanEstimator`.
- **3-phase lock-free calibration handoff (`engine.py`):** `DigitalTwinEngine`
  keeps zero `calibration` imports and zero `episode_bank` /
  `SeasonalEpisodeBank` ownership. Offline optimization runs in
  [`domain/calibration/pipeline.py`](../calibration/README.md) across three
  phases:
  1. `capture_calibration_context()` takes a fast snapshot on the coordinator
     loop and stamps `param_epoch`.
  1. `domain/calibration/pipeline.py::compute_calibration_plan()` executes the
     CPU-heavy fit and 48 h replay off-loop, returning
     `CalibrationRunResult(plan, episode_bank, episode_bank_dict)` with an
     off-loop pre-warmed `episode_bank_dict` (`None` on empty/seasonal-gate
     skip).
  1. `apply_calibration_plan()` checks `param_epoch` to abort stale runs. When
     `accepted_any` is true, it pushes the previous state onto the 8-deep
     rollback stack, applies the 48 h replay plus optional catch-up rows, and
     bumps `param_epoch` so the planner detects updated parameters (rejected
     runs update diagnostics, `eval_report`, `calibration_history`, and cached
     snapshots only).
- **Pure `build_fit_report(columns)` (`engine.py`):** Generates diagnostics
  directly from the current engine state and supplied columns, with no
  `episode_bank` coupling or calibration mutation.
- **Thread-safe planner handoff (`engine.py`):** `capture_planning_snapshot()`
  returns an immutable `TwinPlanningSnapshot` sharing read-only
  `ThermalTwinProtocol` methods with `DigitalTwinEngine` via `_ThermalTwinBase`
  (including `compile_horizon_stepper()`), ensuring `domain/planner/` never
  touches mutable engine state.
- **Shared Bayesian priors (`priors.py`):** Holds Bayesian Day-1
  thermal/`COP`/hydraulic priors, buffer sensor offset priors, and calibration
  box bounds as the shared SSOT for `domain/twin/` and `domain/calibration/`.
  Fixed physical building, glazing, water, and valve constants remain in
  `domain/physics/building.py`.
- **Live evaluation & report codec (`live_hindcast.py`):** Owns the canonical
  horizon constants (`HORIZON_6H_STEPS`, `HORIZON_AC_1H_STEPS`), the rolling
  6-hour (`72`-step) FIFO `LiveHindcastTracker` for online error monitoring, and
  `ZoneEvaluationReport` dictionary serialization (`zone_eval_report_to_dict`,
  `zone_eval_report_from_dict`).

## 5. Glossary

| Term / Shorthand | Meaning in `domain/twin/`                                                                                                         |
| :--------------- | :-------------------------------------------------------------------------------------------------------------------------------- |
| `ZOH Kalman`     | Zero-Order Hold Kalman filter — exact discrete-time integration of piecewise-constant inputs over a 5-min step.                   |
| `POA` / `IAM`    | Plane-Of-Array solar irradiance (`W/m²`) and multi-pane Fresnel Incidence Angle Modifier.                                         |
| `K_hx`           | Effective floor-loop heat-exchange conductance (`W/K`) between supply water and the slab.                                         |
| `epsilon-NTU`    | Heat-exchanger effectiveness–NTU method allocating buffer heat across the 10 manifold groups.                                     |
| `gamma_cal`      | Telescoped 30-min calorimetric scale factor (`[0.75, 1.25]`) reconciling primary and secondary heat meters.                       |
| `param_epoch`    | Monotonic version stamp checked by `apply_calibration_plan()` to abort stale off-loop calibration results and notify the planner. |
