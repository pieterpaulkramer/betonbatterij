# BetonBatterij Domain Layer (`custom_components/betonbatterij/domain/`)

Pure-Python thermal physics, Kalman state estimation, 15-minute receding-horizon
planning, and 1-minute hardware-safe control logic for **BetonBatterij
`v0.3.10`**.

## 1. Purity Contract & Acyclic Subpackage DAG

All **41 modules** in `domain/` use **only the Python standard library**
(`"requirements": []` in `manifest.json`). Every `__init__.py` inside `domain/`
is intentionally empty (zero barrel imports).

Enforced by AST tests in
[`tests/test_architectural_boundaries.py`](../../../tests/test_architectural_boundaries.py):

- **Zero forbidden imports:** No `homeassistant`, `runtime`, `telemetry`,
  `house_config`, `numpy`, `scipy`, `aiohttp`, `requests`, `urllib`, `socket`,
  `subprocess`, `pathlib`, `os`, `csv`, `gzip`, or `sqlite3` anywhere in
  `domain/` (including function bodies and `TYPE_CHECKING` blocks). All disk
  export and snapshot wire I/O lives in `telemetry/telemetry_export.py`.
- **Strict subpackage direction & zero cycles:**
  - **Leafs (`domain/`):** Allowed only intra-leaf dependencies (`primitives`,
    `solar_geometry`, `time_utils`, `zones` -> none; `contracts` ->
    `primitives`; `control_contracts` -> `contracts`, `primitives`,
    `time_utils`, `zones`; `state_codec` -> `control_contracts`, `primitives`,
    `zones`).
  - **`domain/twin/` (12 modules):** May import leafs, sibling `twin/` modules,
    and root `const.py`; never imports `forecast/`, `planner/`, or `control/`.
  - **`domain/forecast/` (4 modules):** `prices.py`, `weather.py`, and
    `solar.py` import only leafs; only `horizon.py` imports sibling `forecast/`
    modules; never imports `twin/`, `planner/`, or `control/`.
  - **`domain/control/` (8 modules):** May import leafs and sibling `control/`
    modules; only `execution_pipeline.py` and `hp_executor.py` may import
    physical constants from `twin/priors.py` (never model priors `DAY1_*` /
    `PARAM_BOUNDS_*`); never imports `forecast/` or `planner/`.
  - **`domain/planner/` (10 modules):** May import leafs, sibling `planner/`
    modules, `forecast/`, and `twin/solar_weather.py`; only
    `exogenous_projection.py` and `planning_pipeline.py` may import physical
    constants from `twin/priors.py` (never model priors); only
    `planning_pipeline.py` orchestrates
    `control/{mode_controller,zone_arbiter,hybrid_office}`.

```mermaid
flowchart TD
    planner["domain/planner/ (10 modules)"]
    forecast["domain/forecast/ (4 modules)"]
    control["domain/control/ (8 modules)"]
    twin["domain/twin/ (12 modules)"]
    leafs["domain/ leafs (7 modules: primitives, solar_geometry, time_utils, zones, contracts, control_contracts, state_codec)"]

    planner --> forecast
    planner --> twin
    planner --> control
    planner --> leafs
    forecast --> leafs
    control --> twin
    control --> leafs
    twin --> leafs
```

## 2. Subpackage Guides

User-facing functional specifications live in the local `features/` folder. The
subpackage READMEs below skip those functional rules and focus on the
**code-level architecture, math, control reconciliation, and non-obvious
invariants** needed when reading or modifying the implementation:

- [`domain/twin/README.md`](twin/README.md) — 3×3 ZOH/Kalman formulation,
  `PrecomputedZoneTape` fast path, epsilon-NTU hydraulics, Huber-LM MAP
  calibration, and 3-phase lock-free updates.
- [`domain/forecast/README.md`](forecast/README.md) — 4-module forecast
  normalization subpackage (`prices`, `weather`, `solar`, `horizon`), internal
  DAG, EnergyZero > Jeroen.nl overlay precedence, and zero-secret boundary.
- [`domain/planner/README.md`](planner/README.md) — 10-step planning pipeline,
  `ZoneDemand` sum-types & `t_warm_anchor_c`, objective/guardrail math,
  First-Law rollout (`allow_abort`), 2-stage search, and coupled DHW+CV.
- [`domain/control/README.md`](control/README.md) — 1-minute execution ordering,
  `ActuatorStepPlan` `None`-semantics, 3-layer `HpExecutor` (`PrimaryActivity` /
  `SecondaryActivity`, buffer harvesting, and universal hydraulic sequencer),
  Sink-Gate internals, `MhiAcGuard` anti-relatch, and Phase-2 Sonoff mutex.

Shared leaf modules at the root of `domain/` hold only stateless primitives,
pure-math solar position/POA geometry (`solar_geometry.py`), timezone and
15-minute UTC grid helpers (`time_utils.py`: `QUARTER_S`, `HALF_QUARTER_S`,
`parse_ts_utc`, `align_to_quarter_utc`, `quarter_midpoint_utc`, plus EU-DST
wall-clock conversions), the canonical 9-zone registry (`zones.py`), immutable
twin/control contracts (`contracts.py`, `control_contracts.py`), and static JSON
decoders (`state_codec.py`).

## 3. Codebase Glossary & Cross-Cutting Conventions

- **Canonical zone keys vs. `kt` shorthand:** Zone dictionaries use canonical
  `ZoneKey` strings (`"wk"`, `"kantoor"`, etc.) — never `"kt"` as a zone key —
  while `kt` remains common shorthand in internal/contract field names
  (`t_floor_kt_c`, `exog_kt`, `kt_demand`).
- **Immutable contracts (`frozen=True, slots=True`):** Required functionally,
  not just stylistically — `zoh_kalman` keys `@lru_cache(maxsize=512)` directly
  on `ZoneParameters`, and `coordinator.py` relies on frozen
  `RuntimePersistenceState` identity for save coalescing.

| Term / Shorthand              | Meaning in Codebase                                                                                                                                                                            |
| :---------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `wk` / `bg` / `gang`          | *Woonkamer* (living room), *begane grond* (ground floor manifold), hallway sharing the `bg` relay valve.                                                                                       |
| `1e` / `2e`                   | First floor (`verdeler_1e`) and second/attic floor (`verdeler_2e`) manifolds.                                                                                                                  |
| `kt`                          | Shorthand for `kantoor` (hybrid attic office with floor heating + split-AC).                                                                                                                   |
| `WP` / `CV` / `DHW` (`SWW`)   | *Warmtepomp* (Panasonic T-CAP 9 kW), *centrale verwarming* (space heating), Domestic Hot Water (300 L tank).                                                                                   |
| `Z1`                          | Panasonic HeishaMon Zone 1 water-temperature target (`direct` mode `24..34 °C`).                                                                                                               |
| `p_kaal`                      | Bare EPEX spot price (`€/kWh`, excluding taxes/levies); `KWH` goal replaces it with flat `0.10 €/kWh`.                                                                                         |
| `LTS`                         | Home Assistant Long-Term Statistics (hourly/5-min history used for 10..90 day backfill).                                                                                                       |
| `MHI` / `Sonoff`              | Attic split-AC (Mitsubishi Heavy Industries via ESPHome) and 2.8 kW tank immersion relay.                                                                                                      |
| `Layer 1` / `Layer 2A` (`L2`) | Internal architecture shorthand: Layer 1 = thermal twin & 90-day SQLite telemetry (`/config/betonbatterij.db`); Layer 2A / L2 = pure-Python planner, 1-min execution, and HA control entities. |
