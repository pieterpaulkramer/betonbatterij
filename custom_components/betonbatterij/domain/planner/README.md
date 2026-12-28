# Domain Planner Layer (`custom_components/betonbatterij/domain/planner/`)

*Scope: User-facing rules (bare EPEX philosophy, comfort slider, DHW/legionella
behavior, KPIs) live in local `features/`. This guide covers only the
**code-level pipeline, mathematical formulations, search mechanics, and contract
invariants** not described there.*

## 1. Pipeline Orchestration (`planning_pipeline.py`)

`run_planning_pipeline()` is a pure-Python, single-entry orchestrator turning a
`PlanningPipelineInput` snapshot into a `PlanningPipelineOutput` + immutable
`ControlIntent` enforcing `Room XOR Tank` on the primary heat pump:

```mermaid
flowchart LR
    fc["domain/forecast/<br/>15-min UTC HorizonForecast"] --> mode["control/mode_controller<br/>SLIM / AFWEZIG / ZOMER"]
    mode --> sched["schedule_projection<br/>7-priority ZoneDemand & WkHorizonSchedule"]
    sched --> leg["legionella_planner<br/>Phase-1 weekly Sonoff slot"]
    leg --> dhw["dhw_planner + block_search<br/>coupled DHW & CV DayPlan"]
    dhw --> arb["control/zone_arbiter<br/>waterside valve arbitration"]
    arb --> off["control/hybrid_office<br/>attic AC / piggyback"]
    off --> kpi["kpi_tracker + ControlIntent"]
```

*(Note: `domain/planner/` contains 9 modules with **zero `domain/twin/`
imports** — shared physical constants and solar/weather projection come from
`domain/physics/` (`building.py`, `solar_weather.py`), while live twin state and
COP queries arrive via immutable `TwinPlanningSnapshot`, `ThermalTwinProtocol`,
and `CompiledHorizonStepper` contracts. `run_planning_pipeline()` groups the
logical 10 stages into 6 inline blocks in code, and `planning_pipeline.py` is
the only module in `domain/planner/` permitted by AST rules to import
`domain/control/`.)*

## 2. Forecast Normalization & Fallback Waterfall (`domain/forecast/`)

- **Grid alignment & price overlay (`domain/forecast/`):** Forecast
  normalization, settled-first EnergyZero > optional `jeroen.nl` price overlay,
  weather interpolation, and solar POA disaggregation live in the dedicated
  [`domain/forecast/`](../forecast/README.md) subpackage (`prices.py`,
  `weather.py`, `solar.py`, `horizon.py`), emitting an aligned 15-minute UTC
  `HorizonForecast` without depending on `domain/twin/`. Exogenous horizon
  projection (`project_horizon_exogenous()`) lives in
  `domain/planner/exogenous_projection.py` and calls `domain/physics/`
  (`building.py`, `solar_weather.py`) with zero `domain/twin/` imports.
- **`OptimizationGoal` price substitution:** `EPEX` uses bare spot prices
  `p_kaal` (`€/kWh`); `KWH` replaces the price vector with
  `FLAT_REF_PRICE_EUR_KWH = 0.10 €/kWh` so the exact same optimizer minimizes
  electric kWh (maximizing COP) instead of Euro cost.
- **Weather & solar degradation (`ForecastQuality`):** Hourly weather is
  linearly interpolated and anchored to live outdoor temperature with a short
  initial decay. PV/solar forecasts are disaggregated to plane-of-array (POA)
  irradiance via `domain/physics/solar_geometry.py`; if the solar service is
  missing or stale, `domain/forecast/solar.py` falls back to a Kasten-Czeplak
  cloud-cover model and tracks degradation per source.
- **Workdays & wall-clock anchors:** `schedule_projection.py` uses Home
  Assistant's `binary_sensor.workday_sensor` for today (passed via
  `workdays_by_date`) and falls back to plain Mon–Fri for future days or when
  unavailable. Local wall-clock afternoon anchors (`13:00` / Sunday `14:00` when
  prices are flat) live in `domain/time_utils.py`.

## 3. `ZoneDemand` Sum-Type & `t_warm_anchor_c` (`schedule_projection.py`)

- **7-priority discriminated union:** `resolve_zone_demand()` evaluates global
  stops, sensor lockouts, manual `OFF`, away mode (`AFWEZIG` until
  `vacation_return_utc`, falling through to regular targets and schedules at
  return), boosts, overrides, guests, and weekly schedules in strict precedence,
  emitting a typed `ZoneDemand`
  (`GlobalStop | SensorLockout | ManualOff | ActiveTarget`).
- **Why `WkHorizonSchedule` splits `t_set_c` and `t_warm_anchor_c`:** During
  night setback and `AFWEZIG` until `vacation_return_utc` (`t_set_c` low), the
  house should still be allowed to pre-charge the slab on cheap EPEX hours up to
  the daytime/return comfort level without paying warm-overshoot penalties.
  `t_set_c` drives the under-temperature floor, while `t_warm_anchor_c` anchors
  the warm-brake and ceiling checks. When the horizon ends in
  `SetpointSource.AWAY`, `WkHorizonSchedule.enable_terminal_value` is `False` so
  speculative end-of-horizon charging is suppressed.
- **Per-zone `flex_margin_c` propagation:** Each `ActiveTarget` carries its
  resolved non-negative `flex_margin_c` (zeroed on `guests_controlled` zones
  when away or when guests are inactive) so both the living-room planner and
  downstream zone arbitration share one unified buffer-flexibility contract.
- **Lead times (shared across night setback and `AFWEZIG` before
  `vacation_return_utc` via `find_next_zone_active_start_utc()`):**
  - *Unmodeled floor zones:* Static slope-based lead-time estimate;
    `preheat_urgent` remains capped at `6 h` (`UNMODELED_LEAD_MAX_M = 360` min),
    while the uncapped raw lead plus `BUNDLE_FLEX_WINDOW_MIN` (`120` min) opens
    `preheat_bundled_window` up to `9 h` (`UNMODELED_BUNDLE_MAX_M = 540` min) so
    slower rooms can piggyback on earlier EPEX blocks.
  - *`HYBRIDE_KANTOOR` floor piggybacking:* Opens `preheat_bundled_window`
    whenever the office is below daytime/return comfort within `24 h`
    (`OFFICE_BUNDLE_MAX_M = 1440` min) of the next active comfort block so the
    price optimizer picks the cheapest EPEX slots; `preheat_urgent` is always
    `False`, so the office floor never forces a solo heat-pump run or early AC
    preheat.
  - *`kantoor` AC preheat:* Twin-only
    (`estimate_office_ac_preheat_lead_time_min` at `dt_s=300` s, `600 W`
    electrical input, `+10` min margin, 15-min alignment clamped to `[15, 60]`
    min; no static fallback when the twin or `exog_kt` is missing).

## 4. Objective Math & Baseline-Relaxed Guardrails (`planner_objective.py`)

- **C0-continuous marginal thermal price across `p_kaal <= 0`:**
  - When `p_kaal > 0`, effective thermal cost is `p_kaal / cop`.
  - When `p_kaal <= 0`, dividing by `cop` directly would reward *lower* COP
    (burning more kWh to collect more negative-price credit). Instead, the
    formula divides `p_kaal` by a fixed reference `cop_ref` and adds a small
    monotone COP tie-breaker (`eps_cop`) so negative-price slots still prefer
    higher COP and fewer defrosts while remaining continuous at `p_kaal = 0`.
- **No-arbitrage terminal value `V_term`:** Stored slab thermal energy at the
  end of the horizon is credited using a conservative fraction (`0.85 * median`
  clamped) of horizon thermal prices so the optimizer never invents artificial
  profit by over-charging at the horizon boundary. Note the sign convention on
  `ObjectiveBreakdown`: `terminal_value_ct` is positive for stored value and
  **subtracted** when computing `total_ct`.
- **Unified `wk` `flex_margin_c` coupling (`air_ceiling_c`,
  `warm_free_margin_c`, `compute_battery_charge_telemetry`):** The living-room
  buffer margin `flex_margin_wk = options.zone_flex_margin_c(ZoneKey.WK)`
  (default `1.5 °C`) drives three coupled limits simultaneously:
  - Hard per-slot air ceiling:
    `air_ceiling_c(t_warm_anchor_c, flex_margin_wk) = min(25.5, t_warm_anchor_c + flex_margin_wk)`.
  - Soft warm-penalty free margin:
    `warm_free_margin_c(flex_margin_wk) = min(0.3, flex_margin_wk)`, so lowering
    `flex_margin_wk` below `0.3 °C` tightens the warm brake all the way to
    `0.0 °C`.
  - BetonBatterij `SoC%` band: `compute_battery_charge_telemetry()` computes the
    air-limited upper equilibrium slab temperature at
    `air_ceiling_c(t_comfort_day_c, flex_margin_wk)` (respecting
    `T_AIR_ABS_MAX_C = 25.5 °C`) so reported `SoC%` stays consistent with the
    planner's active ceiling.
- **`+0.02 °C` passive-baseline guardrail relaxation
  (`check_guardrails_step`):** Hard air/PVC ceilings are relaxed to
  `max(limit, passive_baseline + 0.02 °C)` at each slot. Without this, an
  already-warm sunny afternoon where even the zero-heating passive trajectory
  exceeds the nominal ceiling would mark every candidate schedule infeasible.

## 5. First-Law Rollout & `allow_abort` (`rollout_evaluator.py`)

- **Per-tick `CompiledPlanContext`:** Pre-computes exogenous vectors, passive
  baseline trajectories (including exponential decay `tau_passive_h` of any
  initial warm overshoot), `wk_flex_margin_c` / `wk_warm_free_margin_c`, and
  hydraulic sink parameters once per 15-min tick so evaluating 50–150 candidates
  stays fast in pure Python (`_resolve_context` invalidates cached contexts when
  `wk`'s `flex_margin_c` changes).
- **First-Law buffer balance:** Each active WP slot solves the coupled 9 kW /
  200 L buffer heat balance across the `wk` + `gang` ground-floor manifold
  split, accounting for the Panasonic `+1.0 °C` min-load float when thermal
  output exceeds slab uptake.
- **O(1) passive-prefix jump:** When a candidate starts with idle slots and no
  prior block state differs from passive, `_init_rollout_state()` jumps directly
  to the first active slot using precomputed passive baseline arrays.
- **`allow_abort=True` vs. `False`:** During candidate search,
  `allow_abort=True` short-circuits infeasible trajectories early (skipping
  soft-penalty scoring once a hard violation is certain). Full diagnostic/final
  evaluations pass `allow_abort=False` so complete cost breakdowns and
  trajectories are populated.
- **Lexicographic safety ranking (`CandidateEval.rank_key()`):** Candidates sort
  strictly by
  `(not feasible, pvc_violation_deg_h, air_overshoot, frost_deficit, total_ct)`
  — safety always beats Euros.

## 6. 2-Stage Block Search & Hysteresis (`block_search.py`)

- **Stage 1 (`CandidateGenerator`):** Builds a structured set of 0-, 1-, and
  2-block heating profiles anchored to cheap EPEX troughs and upcoming comfort
  transitions (including a winter/high-load 2-block trigger when single blocks
  leave high cold-deficit cost).
- **Stage 2 (local refinement):** Takes the top Stage-1 winners and runs bounded
  coordinate hill-climbing on start slot, duration, and supply temperature (with
  `target_free` selecting whether flow temperature is free or fixed).
- **Solo upper-floor CV decoupling (`planning_pipeline.py`):** When CV is
  already running due to a solo upper-floor run (`was_solo_active`, closed `wk`
  valve after restart, or an unplanned previous slot during the `min_run_s`
  tail), `planning_pipeline` passes `remaining_min_run_slots=0` and
  `active_cv_t_sup_c=None` into the `wk`-only 24-hour CV optimizer so it does
  not hijack slot 0 onto `wk`, while still forwarding the real
  `remaining_min_run_slots` to `dhw_planner` for DHW coupling.
- **Receding-horizon hysteresis (`_apply_hysteresis`):** Keeps the previous
  shifted plan unless the new winner beats it by `>= 1.5 ct`, **except** when
  safety/feasibility changes, mode/targets shift, or the horizon jumps sharply
  (e.g. `< 48` slot delta check detecting day-ahead EPEX publication around
  13:00–15:00 local time).

## 7. Coupled DHW + CV & Anti-Postponement (`dhw_planner.py`, `legionella_planner.py`)

- **1-pass + max-2 overlap coupling (`plan_dhw_and_cv`):** Because primary WP
  DHW (`Tank`) blocks CV (`Room`), `dhw_planner` first runs CV block search,
  scores candidate DHW slots (accounting for the 2-stage duration model above
  the `51.0 °C` compressor ceiling), and re-runs CV search at most twice when
  top DHW candidates overlap planned CV blocks.
- **`nominal_energy_kwh` freeze under negative EPEX:** Standby tank cooling
  increases required kWh slightly the later a DHW or legionella run starts. When
  prices are negative, more kWh would look "cheaper" (more negative cost). Both
  planners freeze the energy multiplier to the earliest feasible slot whenever
  `p_kaal <= 0` so cooling never rewards postponement.
- **Guest DHW hysteresis (`GuestsDhwResolution`):** Crash-safe target selection
  between `52 °C` and `56 °C` driven from persisted runtime state.

## 8. Contract Conventions Worth Knowing (`domain/control_contracts.py`)

- **`ObjectiveBreakdown.terminal_value_ct`:** Stored energy credit — subtracted
  from energy + comfort penalties to obtain `total_ct`.
- **`ZoneIntent.t_set_display_c` vs. `t_set_internal_c`:** `display` reflects
  the user-visible climate entity target; `internal` carries the effective
  arbiter target (e.g. anti-short-cycle sink lift (`flex_margin_c`) or preheat
  lift).
- **`KpiTracker` (`kpi_tracker.py`):** Guards compressor `operations_counter`
  deltas (`KPI_MAX_OPS_STEP`) against HeishaMon reboot resets/glitches.
