# Domain Calibration Layer (`custom_components/betonbatterij/domain/calibration/`)

*Scope: User-facing calibration controls (manual/weekly runs, rollback, reset,
CSV/snapshot export) live in local `features/`. This guide covers the **offline
telemetry ETL, fast-path Kalman tape, stratified episode bank, Huber-LM MAP and
COP fitting, 14-day holdout evaluation, and batch orchestration**.*

`domain/calibration/` owns every offline and batch identification workflow for
the BetonBatterij Digital Twin, keeping the online filter layer
([`domain/twin/`](../twin/README.md)) free of batch optimization code and
`SeasonalEpisodeBank` state.

## 1. Purity Contract, Acyclic DAG & Single-Point Isolation

Every module in `domain/calibration/` uses **only the Python standard library**
(`"requirements": []` in `manifest.json`) with an intentionally empty
`__init__.py` (zero barrel imports). Runtime and type-checking imports form a
strictly acyclic DAG; the diagram below gives a primary overview:

- **Shared SSOT:** `domain/twin/priors.py` serves as the single source of truth
  (SSOT) for Bayesian Day-1 thermal/`COP`/hydraulic priors, buffer sensor offset
  priors, and calibration box bounds consumed by both `domain/twin/` and
  `domain/calibration/`.
- **Exact online/offline parity:** `kalman_tape.py` mirrors
  `domain/twin/zoh_kalman.py::ZoneKalmanEstimator` step-for-step, and
  `preprocessing.py` reuses `domain/twin/hydraulics.py::HydraulicModel` directly
  rather than duplicating it (with `_CalWindowEntry` staying in
  `domain/twin/hydraulics.py`).
- **Single-point isolation
  (`tests/test_architectural_boundaries.py::test_single_point_calibration_isolation`):**
  Outside `domain/calibration/`, only `runtime/maintenance.py` and
  `telemetry/telemetry_export.py` (strictly `calibration.preprocessing` only,
  100% read-only) may import `domain/calibration/`. `domain/twin/` and
  `runtime/bootstrap.py` carry zero `domain.calibration` imports and zero
  `episode_bank` or `SeasonalEpisodeBank` references.

```mermaid
flowchart TD
    raw["RingBuffer columns"] --> prep["preprocessing.py (batch ETL, Q_fh SSOT)"]
    raw --> buf["buffer_calibration.py (0 Hz sniffing offsets)"]
    priors["domain/twin/priors.py (shared SSOT)"] --> prep
    priors --> buf
    hyd["domain/twin/hydraulics.py (HydraulicModel)"] --> prep
    lh["domain/twin/live_hindcast.py (horizons & report codec)"] --> prep
    lh --> eval["evaluation.py (14d holdout)"]
    lh --> bank["episode_bank.py (365d stratified episodes)"]
    zoh["domain/twin/zoh_kalman.py (3x3 ZOH reference)"] --> tape["kalman_tape.py (PrecomputedZoneTape, HistoryCache)"]
    prep --> tape
    tape --> eval
    tape --> bank
    prep --> cop["cop_calibration.py (P1 bias + Huber COP fit)"]
    prep --> eval
    prep --> bank
    huber["huber_lm.py (Box Huber-LM solver)"] --> zcal["zone_calibration.py (K_hx + trajectory MAP)"]
    bank --> zcal
    eval --> zcal
    tape --> zcal
    prep --> zcal
    buf --> pipe["pipeline.py (orchestration & CalibrationRunResult)"]
    cop --> pipe
    zcal --> pipe
    eval --> pipe
    bank --> pipe
    tape --> pipe
    prep --> pipe
    eng["domain/twin/engine.py (online facade)"] --> pipe
```

## 2. Buffer Offsets & Single-Source Batch ETL (`buffer_calibration.py`, `preprocessing.py`)

- **Stationary `0 Hz` buffer offset calibration (`buffer_calibration.py`):**
  `buffer_calibration.py` houses `_SNIFFING_*`, `_trimmed_mean`, and
  `calibrate_buffer_sensor_offsets`, while `_CalWindowEntry` lives in
  `domain/twin/hydraulics.py`. Using stationary `0 Hz` sniffing windows (`>= 4`
  consecutive 5-min steps, `u_pump <= 0.02`, `v_prim >= 12 L/min`,
  `|t_wp_out - t_wp_in| <= 0.50 °C`), it calibrates `buf_top_offset_c` and
  `buf_bot_offset_c` once at least 6 clean samples exist.
- **Single-application offset invariant:** Because telemetry rows always store
  **raw** buffer temperatures, `BufferSensorOffsets` are applied strictly
  **once** inside `domain/twin/hydraulics.py` and `preprocessing.py`. By
  contrast, `t_bg_ret_c` is pre-offset at ingestion in
  `telemetry/accumulator_core.py` via `bg_manifold_return_offset_c`, so it is
  not offset again in `hydraulics.py` or `preprocessing.py`.
- **Single-source ETL (`preprocessing.py`):** `preprocess_history_columns()` and
  `recompute_history_for_khx()` produce frozen `PreprocessedHistory` snapshots
  in exact parity with `HydraulicModel`, recomputing hydraulics only when `K_hx`
  or buffer offsets change. `compute_train_holdout_split()` partitions
  chronology into train and holdout slices (creating a 14-day holdout once
  `>= 28 d` of raw Recorder data exist) while keeping raw non-LTS rows in both
  slices.

## 3. Calibration Fast-Path Tape (`kalman_tape.py`)

Running 90-day nonlinear MAP optimization in pure Python on a Raspberry Pi 4
cannot afford per-step object allocations or repeated hydraulic passes inside
each residual evaluation. `kalman_tape.py` removes both bottlenecks while
preserving exact algebraic parity with `domain/twin/zoh_kalman.py`:

- **`PrecomputedZoneTape` & `HistoryCache`:** `PrecomputedZoneTape` precomputes
  parameter-independent 1D arrays (`MeasMode`, `WindowSpec`, slopes, and
  process-noise base terms) plus a `fast_300` boolean mask marking nominal
  `300 s`, non-harvest, direct-measurement steps (without surface readings,
  cold-start caps, or draft slopes) so those steps reuse cached
  `(A_d, B_d, Q_d)` without re-discretization. `HistoryCache` owns both cached
  `PreprocessedHistory` slices and `(history, zone)` tapes, using
  `clone_zone_tape_for_history()` to refresh hydraulic series in O(1) across
  `K_hx` and buffer-offset sweeps.
- **Unrolled scalar Joseph path:** `run_kalman_on_tape()` unrolls the 3×3
  algebra into scalar locals—algebraically identical to `ZoneKalmanEstimator`,
  with zero per-step allocations.
- **`khx_ratio` vs. `khx_scale_act` (`preprocessing.py`):** During calibration,
  `compute_step_q_fh_w()` scales non-harvest active heating power `q_fh_hyd_w`
  by `khx_scale_act` instead of re-running the full 10-group hydraulic pass
  inside the LM loop. On passive `Buffer-Harvesting` steps, it recomputes
  `max(0.0, gamma_cal * u_prod * k_hx_w_k * (t_buf_top_c - t_floor_prev_c))`
  directly against the evolving latent slab temperature.

## 4. Optimization & Anti-Overfitting Calibration (`huber_lm.py`, `episode_bank.py`, `zone_calibration.py`, `evaluation.py`)

To keep weekly self-calibration from fitting noise or hiding parameter errors in
unmodeled disturbances, `domain/calibration/` pairs bounded Huber-LM fitting
with a two-stage pipeline, Fisher gating, and strict holdout vetoes:

- **Box-Projected Huber Levenberg-Marquardt (`huber_lm.py`):** This pure-Python
  MAP solver leaf combines Huber IRLS weights, Gaussian Day-1 priors, and
  active-set box-KKT ray-clamping to enforce physical parameter bounds. It
  outputs posterior covariance (MAD-scaled residual variance), the Fisher
  information diagonal, and collinearity pairs (`|rho| > 0.90`).
- **Two-stage `K_hx` + trajectory MAP (`zone_calibration.py`):**
  1. **Seasonal gate (`auto_weekly`):** Blocks calibration unless the 7-day mean
     outdoor temperature is `< 14.0 °C` and no cooling/summer/AC cool or dry
     contamination occurred in the last 48 h when `mode="auto_weekly"` (requires
     `>= 24 h` history; an external `inhibit_reason` also blocks it, while
     `mode="manual"` bypasses the gate).
  1. **Steady-state `K_hx` pass (`calibrate_k_hx_robust`):** Fits steady
     `18..25 Hz` room-heating runs (`>= 40 min`, `u_pump >= 0.99`,
     `|ΔT_top| <= 0.25 °C`, `dT >= 2.0 K`, `q_cal > 400 W`). The solver fits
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
     optimizer cannot hide parameter bias inside the disturbance state. By
     contrast, holdout evaluation (`evaluation.evaluate_14d_hindcast`) starts
     from the full posterior using dual parameter-consistent Kalman
     reconstruction against Day-1 priors.
  1. **Tiered holdout veto:** Holdout evaluation rejects candidate updates that
     degrade overall `J_eval`, degrade non-`heating_and_coast` sub-regimes
     (including `airco_heating_1h`, `>= 5` windows) by `> +0.03 °C`, or exceed
     tighter `heating_and_coast` caps (`J_eval > +0.010 °C`,
     `RMSE_end > +0.015 °C`). It also rejects `|bias_end|` drift `> +0.03 °C`
     unconditionally above `0.35 °C`, and above `0.15 °C` unless
     `heating_and_coast` or overall `J_eval` improved by at least `0.05 °C`.
  1. **EMA damping (`auto_weekly`):** Blends 20% new / 80% old parameters while
     avoiding double-damping `K_hx` via `keep_new_khx`.
- **Stratified `SeasonalEpisodeBank` (`episode_bank.py`):**
  `SeasonalEpisodeBank` retains the top-8 clean `24 h` spin-up + `6 h` window
  episodes per `(zone, regime)` (`night`, `heat`, `solar`, `ac`) for 365 days
  across seasons, importing `HORIZON_6H_STEPS` from
  `domain/twin/live_hindcast.py`. Under a **conditional passive LTS exemption**,
  LTS backfill rows are excluded from `heat`/`ac` calibration, whereas passive
  `night`/`solar` windows stay eligible if all active heat sources remained
  verified OFF across the 2 h pre-window and rollout.

## 5. `COP` Calibration (`cop_calibration.py`)

`cop_calibration.py` calibrates all 4 `CopParameters` with Fisher gating
(`>= 5%` of Day-1 prior precision):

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

## 6. Batch Pipeline Orchestration (`pipeline.py`)

`pipeline.py` keeps all CPU-heavy calibration, replay, and 14-day evaluation
work out of `domain/twin/engine.py` and off the Home Assistant event loop. Its
six heavy entrypoints are guarded by bare and qualified `ASYNC200` rules in
[`tests/check_flake8_async.py`](../../../../tests/check_flake8_async.py):

- `compute_calibration_plan` — pure off-loop calibration computation returning
  `CalibrationRunResult(plan, episode_bank, episode_bank_dict)`. It pre-warms
  `episode_bank_dict` off-loop via `local_bank.to_dict()` (leaving it `None` on
  empty input or seasonal-gate skip) so the event loop never serializes the bank
  while holding a lock.
- `run_calibration` — convenience end-to-end calibration entrypoint used by
  offline diagnostics (`diagnose_calibration.py`) and tests.
- `compute_48h_replay` / `replay_48h_from_columns` — off-loop 48-hour replay
  after accepted calibration or rollback/reset, applied atomically on
  `DigitalTwinEngine`.
- `compute_14d_evaluation_reports` / `refresh_14d_evaluation` — off-loop 14-day
  multi-regime hindcast scoring. Lazy refresh on export happens solely in
  `runtime/maintenance.py::_export_from_snapshot_sync()`, never inside
  `telemetry/telemetry_export.py::export_engine_diagnostics()`.

On the runtime side, `MaintenanceRunner` loads and saves
`betonbatterij.episode_bank` strictly outside `TwinRuntime._lock` and guards
overlapping calibration runs with a single-flight `_calibration_in_flight` flag
(no nested locks). Corrupt `betonbatterij.episode_bank` payloads trigger a
warning and fall back to an empty `SeasonalEpisodeBank()`, isolating bank
corruption from boot.

## 7. Glossary

| Term / Shorthand              | Meaning in `domain/calibration/`                                                                                                                |
| :---------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------- |
| `K_hx`                        | Effective floor-loop heat-exchange conductance (`W/K`) between supply water and the slab.                                                       |
| `khx_ratio` / `khx_scale_act` | Ratio of candidate vs. baseline `K_hx` and the resulting active-heating `Q_fh` multiplier used inside calibration loops.                        |
| `P1 flank bias`               | Systematic electric-power offset observed on the smart-meter P1 flank vs. internal heat-pump power readings.                                    |
| `MAP` / `IRLS` / `MAD`        | Maximum A Posteriori fit (data + Gaussian Day-1 prior), Iteratively Reweighted Least Squares (Huber), Median Absolute Deviation residual scale. |
| `J_eval` / `bias_end`         | Holdout open-loop hindcast objective (`0.65 * RMSE_end + 0.35 * RMSE_path`, `°C`) and end-of-window signed temperature bias (`°C`).             |
| `CalibrationRunResult`        | Frozen return bundle `(plan, episode_bank, episode_bank_dict)` with off-loop pre-warmed bank JSON (`None` on empty/seasonal-gate skip).         |
