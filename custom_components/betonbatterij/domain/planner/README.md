# Domain Planner Layer (`custom_components/betonbatterij/domain/planner/`)

*Scope: User-facing planning behavior (bare `EPEX` philosophy, comfort slider,
`DHW`/legionella rules, KPIs) lives in local `features/`. This guide covers the
**code-level pipeline, objective math, search mechanics, and contract
invariants**.*

Every 15 minutes, `domain/planner/` turns weather/price forecasts, zone
schedules, and an immutable Digital Twin snapshot into a `ControlIntent` that
minimizes `EPEX` cost (or electric kWh) while respecting comfort and hardware
constraints.

## 1. Pipeline Orchestration & Layer Boundaries (`planning_pipeline.py`)

`run_planning_pipeline()` is a pure-Python single-entry orchestrator that maps
an immutable `PlanningPipelineInput` snapshot to a `PlanningPipelineOutput`.
Inside that output, `ControlIntent.__post_init__` enforces `Room XOR Tank` on
the primary heat pump by raising `ValueError` if both `cv_run_requested` and
`dhw_run_requested` are `True`.

```mermaid
flowchart LR
    fc["domain/forecast/<br/>15-min UTC HorizonForecast"] --> mode["control/mode_controller<br/>SLIM / AFWEZIG / ZOMER"]
    fc --> exog["exogenous_projection<br/>(exog_wk, exog_kt)"]
    mode --> sched["schedule_projection<br/>7-priority ZoneDemand & WkHorizonSchedule"]
    sched --> dhw["dhw_planner + block_search<br/>coupled DHW & CV DayPlan"]
    dhw --> leg["legionella_planner<br/>weekly Sonoff slot (disjoint from DHW)"]
    leg --> arb["control/zone_arbiter<br/>waterside valve arbitration"]
    arb --> off["control/hybrid_office<br/>attic AC / floor piggyback"]
    off --> out["ControlIntent (Room XOR Tank)"]
```

- **Zero `domain/twin/` imports:** Enforced by AST checks in
  [`tests/test_architectural_boundaries.py`](../../../../tests/test_architectural_boundaries.py).
  Shared physical constants and solar/weather projections come from
  `domain/physics/`; live Digital Twin state, horizon steppers, and `COP`
  queries arrive exclusively through `contracts.ThermalTwinProtocol` (captured
  via `capture_planning_snapshot()`) and `contracts.CompiledHorizonStepper`.
- **Restricted `domain/control/` dependency:** `planning_pipeline.py` is the
  only module in `domain/planner/` permitted to import `domain/control/`, and
  even then only `mode_controller`, `zone_arbiter`, and `hybrid_office`.
- **Where KPI tracking runs:** `kpi_tracker.py` lives in this subpackage for
  pure-domain isolation, but `run_planning_pipeline()` does **not** call it.
  Instead, runtime calls `update_kpi_state()` / `build_kpi_snapshot()` on the
  execution cadence.

## 2. Forecast Bridge & Exogenous Projection

- **Aligned horizon (`domain/forecast/`):** Price normalization, settled-first
  EnergyZero > optional `jeroen.nl` overlay, hourly weather interpolation, and
  POA solar disaggregation (with Kasten-Czeplak cloud fallback) live in
  [`../forecast/README.md`](../forecast/README.md). Under
  `OptimizationGoal.KWH`, `domain/forecast/` substitutes
  `FLAT_REF_PRICE_EUR_KWH = 0.10 €/kWh` so the same optimizer minimizes electric
  kWh (maximizing `COP`) instead of Euros.
- **Digital Twin exogenous inputs (`exogenous_projection.py`):**
  `project_horizon_exogenous()` maps `HorizonForecast` slots onto
  `(exog_wk, exog_kt)` using `domain/physics/` (`building.py`,
  `solar_weather.py`). When outdoor temperature is below `16.0 °C`, exterior
  screen opening decays toward `100 %` after a `7200 s` hold with a `3600 s`
  ramp; attic-office internal gains decay exponentially (`tau = 3600 s`).
- **Workdays & wall-clock anchors:** `planning_pipeline.py` passes Home
  Assistant's workday flag for today into `schedule_projection.py` via
  `workdays_by_date`, falling back to Mon–Fri (`weekday() < 5`) for future days
  or when unavailable. Local flat-price afternoon anchors (`13:00` for `DHW`
  when prices and outdoor temps are flat; Sunday `14:00` for legionella when
  prices are flat) use `domain/time_utils.py`.

## 3. `ZoneDemand` Sum-Type & `t_warm_anchor_c` (`schedule_projection.py`)

`schedule_projection.py` resolves each zone's effective target per slot before
the optimizer runs, keeping user comfort targets separate from thermal
pre-charging headroom:

- **7-priority discriminated union (`resolve_zone_demand()`):** Evaluates rules
  in strict precedence: (1) global stops (`ZOMER` / `cooling_active`), (2)
  sensor lockouts (stale thermometer or offline manifold), (3) manual `OFF`
  (until local `23:00`, no frost guard), (4) away mode (`AFWEZIG` until
  `vacation_return_utc` if set), (5) boosts or manual temperature overrides
  (until local `23:00`), (6) guest mode (`guests_controlled` zones:
  `badkamer_boven`, `logeerkamer`), and (7) fixed comfort or weekly schedules.
  The output is `GlobalStop | SensorLockout | ManualOff | ActiveTarget`, with
  active target temperatures floored at `EMERGENCY_MIN_AIR_C = 15.0 °C`.
- **Why `WkHorizonSchedule` splits `t_set_c` and `t_warm_anchor_c`:** During
  night setback and `AFWEZIG` before `vacation_return_utc` (when `t_set_c` is
  low), the slab should still pre-charge on cheap `EPEX` hours up to daytime or
  return comfort without incurring warm-overshoot penalties. Therefore,
  `t_set_c` drives the cold-deficit floor, whereas `t_warm_anchor_c` anchors the
  warm brake and hard air ceiling (`t_comfort_day_c` during setback/away,
  `t_set_c` during boost/override). When the horizon ends inside `AFWEZIG`
  (before `vacation_return_utc`, or with no return date),
  `enable_terminal_value=False` suppresses speculative end-of-horizon charging.
- **Per-zone `flex_margin_c` propagation:** Each `ActiveTarget` carries a
  non-negative `flex_margin_c` (zeroed on `guests_controlled` zones when away or
  when guests are inactive) so planning and downstream waterside arbitration
  share one buffer-flexibility contract.
- **Preheat lead times (shared across night setback and `AFWEZIG` via
  `find_next_zone_active_start_utc()`):**
  - *Unmodeled floor zones:* Slope-based lead time (minimum `30 min`,
    `PREHEAT_URGENT_MARGIN_C = 0.15 °C` window condition). `preheat_urgent` is
    capped at `6 h` (`UNMODELED_LEAD_MAX_M = 360`), while the uncapped raw lead
    (floored at `30 min`, rounded up to 15 min) plus
    `BUNDLE_FLEX_WINDOW_MIN = 120` opens `preheat_bundled_window` up to `9 h`
    (`UNMODELED_BUNDLE_MAX_M = 540`) for piggybacking on earlier `EPEX` blocks.
  - *`HYBRIDE_KANTOOR` floor piggybacking:* Opens `preheat_bundled_window`
    within `24 h` (`OFFICE_BUNDLE_MAX_M = 1440`) whenever air is below
    daytime/return comfort (`+0.15 °C` margin). Because `preheat_urgent` is
    always `False`, the office floor never forces a solo heat-pump run.
  - *`kantoor` AC preheat:* Owned by
    `estimate_office_ac_preheat_lead_time_min()` in
    `domain/control_contracts.py` and invoked by
    `domain/control/hybrid_office.py` (not `schedule_projection.py`). It
    simulates AC-only preheat on the Digital Twin at `dt_s=300 s` and `600 W`
    electrical input, adds `+10 min`, and rounds up to 15 min clamped to
    `[15, 60] min` (returning `0` if already at/above target, `60` if
    unreachable, or raising `ValueError` if `exog_kt` is empty).

## 4. Objective Math & Baseline-Relaxed Guardrails (`planner_objective.py`)

- **C0-continuous marginal thermal price (`effective_heat_price_ct_kwh`):**
  - Negative prices are clamped at `-P_CAP_NEG_EUR_KWH = -0.15 €/kWh`.
  - Formula:
    `(100 * max(0, p_kaal) + eps_cop) / max(1, cop) + (100 * clamp(p_kaal, -0.15, 0)) / max(1, cop_ref)`,
    with `eps_cop = 1.5 ct/kWh_el` and `cop_ref = 4.0` (CV) or `2.0` (`DHW`).
  - Dividing negative prices by a fixed `cop_ref` prevents the optimizer from
    rewarding lower `COP` (burning extra kWh to collect negative-price credit),
    while `eps_cop / cop` preserves strict preference for higher `COP` and C0
    continuity at `0` and `-0.15 €/kWh`.
- **Comfort penalties & no-arbitrage terminal value `V_term`:** Warm overshoot
  costs `W_WARM_RATIO = 0.20` of the cold penalty rate. Stored end-of-horizon
  slab energy above `t_comfort_day_c` is credited at
  `lambda_term = clip(0.85 * median(positive_heat_prices_ct), 0, 12.0)`
  ct/kWh_th so the optimizer cannot invent boundary arbitrage profit. By sign
  convention on `ObjectiveBreakdown`, `terminal_value_ct` is positive for stored
  value and **subtracted** in `total_ct`.
- **Unified `wk` `flex_margin_c` coupling:** The living-room margin
  `flex_margin_wk = options.zone_flex_margin_c(ZoneKey.WK)` (default `1.5 °C`)
  couples three limits:
  - Hard per-slot air ceiling:
    `air_ceiling_c(t_warm_anchor_c, flex_margin_wk) = min(25.5, t_warm_anchor_c + max(0.0, flex_margin_wk))`.
  - Soft warm-penalty free margin:
    `warm_free_margin_c(flex_margin_wk) = min(0.3, max(0.0, flex_margin_wk))`.
  - BetonBatterij `SoC%`: `compute_battery_charge_telemetry()` spans equilibrium
    slab temperature at `t_comfort_day_c - 0.5 °C` up to
    `min(floor_max_pvc_temp_c, equilibrium(air_ceiling_c(t_comfort_day_c, flex_margin_wk)) + 0.5 °C)`
    (`BATTERY_DT_DYN_C = 0.5`).
- **`+0.02 °C` passive-baseline guardrail relaxation
  (`check_guardrails_step`):** Hard PVC (`max_surface_temp_c`) and air
  (`air_max_passive_c` / `hard_air_ceiling_c`) ceilings relax to
  `max(limit, passive_baseline + 0.02 °C)` per slot so already-warm sunny
  afternoons do not make every schedule infeasible. Active heating, however,
  remains barred from exceeding `max_surface_temp_c` (on `t_surf` or
  `t_surf_before`) or `hard_air_ceiling_c` (after `remaining_min_run_slots`).
- **Initial disturbance clamp (`clip_planner_initial_state`):** `d_est_w` is
  clamped to `[-250, +350] W` (or `0 W` when `open_window_active` is `True` or
  non-finite).

## 5. First-Law Rollout & `allow_abort` (`rollout_evaluator.py`)

- **Per-tick `CompiledPlanContext`:** Precomputes the ZOH stepper, per-slot
  `COP` grid, passive baseline rollout, decaying passive air ceiling
  (`tau_passive_h = max(6.0, (c_air + c_floor) / (h_loss + h_up + h_down))` when
  the ceiling drops between slots), `wk_flex_margin_c` /
  `wk_warm_free_margin_c`, `k_hx_wk_eff` / `k_hx_bg_eff` (`wk + gang`), and
  prefix sums. Context reuse and invalidation live in
  `block_search._resolve_context()`, which invalidates on horizon,
  `param_epoch`, mode, price-liveness, supply-temp bounds, or `wk_flex_margin_c`
  changes.
- **First-Law buffer balance:** Each active heat-pump slot enforces the `9 kW`
  (`2250 Wh`/slot) cap across the `200 L` buffer (`C_BUF_WH_K = 232.44 Wh/K`,
  `25 W` loss) and the shared `wk + gang` ground-floor valve
  (`bg_to_wk_ratio = k_hx_bg_eff / k_hx_wk_eff`), while injecting only `q_wk`
  into the 2R2C living-room slab. Sink uptake uses the `Panasonic Aquarea T-CAP`
  `+1.0 °C` min-load float against `0.85 * tcap_min`. Post-run
  `Buffer-Harvesting` runs up to `2` slots while `T_buf > T_floor + 1.5 °C`, and
  start transitions incur `C_START_CT = 5.0 ct`.
- **O(1) passive-prefix jump:** When `allow_abort=True`, `use_baseline=True`,
  the heat pump starts off, and neither slots nor trajectories are recorded,
  `_init_rollout_state()` jumps directly to `block_start` using passive baseline
  arrays and precomputed comfort/emergency prefix sums.
- **`allow_abort=True` vs. `False`:** Candidate search calls
  `evaluate_if_feasible()` (`allow_abort=True`) to short-circuit on the first
  guardrail or sink breach. By contrast, final replay and diagnostic evaluations
  call `evaluate()` (`allow_abort=False`) to populate full trajectories, soft
  violations, and `PlanSlot` records.
- **Lexicographic safety ranking (`CandidateEval.rank_key()`):** Ranks
  candidates by
  `(0 if valid else 1, pvc_violation_deg_h, air_violation_deg_h, emergency_violation_deg_h, total_ct)`.
  Valid schedules therefore always beat invalid ones, and PVC/air violations
  strictly precede `< 15.0 °C` emergency deficit and Euros (`pvc` and `air`
  terms are `0.0` for valid candidates).

## 6. 2-Stage Block Search & Hysteresis (`block_search.py`)

- **Stage 1 (`CandidateGenerator`):** Builds deterministic continuations (when
  `r_run > 0` or `active_cv_t_sup_c` is set), plus 0-, 1-, and 2-block profiles
  anchored at price valleys, comfort gaps, and setpoint step-ups. High-load
  extensions trigger when `mean_tout < 5.0 °C`, `cold_ct > 10.0`, emergency,
  `>= 2.0 °C` setpoint gap, or `boost_now`; winter 2-block pairing uses
  `cold_ct > 60.0` (with the same outdoor/emergency/gap triggers). Minimum block
  length is `max(1, ceil(min_run_s / 900))`, and minimum off-gap is
  `max(2, ceil(min_off_s / 900))`.
- **Stage 2 (`_run_stage2_local_search`):** Seeds from the top `2` candidates
  (`3` when `is_boost_now`, prioritizing an immediate block starting at slot 0);
  `_select_stage2_seeds()` diversifies by `free_cnt` (blocks not locked by
  `r_run`) over `None, 1, 2`. Local search explores `±1 °C` supply temperature
  and `±1`-slot start/end shifts, then runs up to `8` greedy iterations on the
  current winner.
- **Solo upper-floor CV decoupling (`planning_pipeline.py`):** When CV is
  already running due to a solo upper-floor run (`was_solo_active`, closed `wk`
  valve after restart, or an unplanned previous slot during the `min_run_s`
  tail), `planning_pipeline.py` passes `remaining_min_run_slots=0` and
  `active_cv_t_sup_c=None` into the `wk`-only CV optimizer so it does not hijack
  slot 0 onto `wk`. Meanwhile, it still forwards the real
  `remaining_min_run_slots` to `dhw_planner`.
- **Receding-horizon hysteresis (`_apply_hysteresis`):** Retains the shifted
  previous plan whenever `best_total_ct >= prev_total_ct - 1.5 ct`
  (`HYSTERESIS_CT = 1.5`). Hysteresis is bypassed when `bypass_hysteresis` or
  `is_boost_now` is set, the new plan is infeasible, the previous plan is
  broken/overlapped, `param_epoch` / `effective_mode` / `has_live_epex_prices`
  changed, any emergency `< 15.0 °C` violation exists, or the horizon grew by
  **`>= 48` slots (`12 h`)** (such as day-ahead `EPEX` publication).

## 7. Coupled `DHW` + CV, Legionella & Anti-Postponement (`dhw_planner.py`, `legionella_planner.py`)

Because `DHW` and space heating share the primary heat pump under
`Room XOR Tank`, `plan_dhw_and_cv()` couples both schedules and prevents
negative `EPEX` prices from distorting start timing:

- **1-pass + max-2 overlap coupling (`plan_dhw_and_cv`):** Runs the baseline CV
  search first. If the top `DHW` candidate overlaps planned CV blocks, it
  re-runs CV search at most twice (for the top 2 `DHW` candidates spaced `>= 4`
  slots apart) and picks the minimum combined
  `cv_total_ct + dhw_score_ct + hysteresis_bonus`
  (`DHW_HYSTERESIS_BONUS_CT = -2.0 ct`). The standard window is `12..28 h`; if
  no block fits before `deadline_utc`, it forces the first feasible block
  (`max_interval_forced=True`).
- **2-stage `DHW` duration:** Models compressor heating up to `51.0 °C` plus
  high-temperature finishing above `51.0 °C`, clamped to `3..6` slots.
- **Anti-postponement energy freeze:** Standby tank cooling slightly increases
  required kWh for later `DHW` or legionella starts, which under negative `EPEX`
  prices would falsely reward postponement. To prevent this, `dhw_planner`
  freezes scoring energy to the earliest feasible candidate
  (`nominal_energy_kwh`, while `est_cost_eur` still reports actual projected
  energy cost). Likewise, `legionella_planner` freezes scoring energy to
  `SONOFF_SLOT_ENERGY_KWH * earliest.n_slots` (`0.70 kWh/slot` for the `2.8 kW`
  element) plus a `0.05 ct/h` lead-time tiebreaker.
- **Legionella sequencing (`legionella_planner.py`):** Called inside
  `plan_dhw_and_cv()` after `dhw_plan` is selected. It schedules `2..10`
  `Sonoff` slots within a `6..7 d` window, strictly disjoint from
  `dhw_plan.block`, and waits for heat-pump `DHW` preheat first whenever tank
  temperature is `< 48.0 °C`.
- **Guest `DHW` hysteresis (`GuestsDhwResolution`):** Performs crash-safe
  save/restore between `dhw_base_target_c` (`52 °C`) and `dhw_guest_target_c`
  (`56 °C`), deferring writes while `threeway_valve == "Tank"` or the live
  `HeishaMon` target is unavailable.

## 8. Contract Conventions (`domain/control_contracts.py` & `kpi_tracker.py`)

- **`ObjectiveBreakdown.terminal_value_ct`:** Positive stored energy credit —
  subtracted from energy + comfort + switch costs to compute `total_ct`.
- **`ZoneIntent.t_set_display_c` vs. `t_set_internal_c`:** `display` is the
  user-visible thermostat target; `internal` carries the effective arbiter
  target (e.g., `Sink-Gate` flex ceiling or preheat lift).
- **KPI accumulation (`kpi_tracker.py`):** Pure functions `update_kpi_state()`
  and `build_kpi_snapshot()` (called from runtime, not `planning_pipeline.py`)
  track `EPEX`-weighted cost, compressor starts, and active-hour comfort %,
  guarding `wp_ops_counter` deltas to `0 <= delta <= KPI_MAX_OPS_STEP (10)`
  against `HeishaMon` counter resets or glitches.
