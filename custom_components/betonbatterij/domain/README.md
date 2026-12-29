# BetonBatterij Domain Layer (`custom_components/betonbatterij/domain/`)

Pure-Python thermal physics, Kalman state estimation, 15-minute receding-horizon
planning, and 1-minute hardware-safe control logic for **BetonBatterij
`v0.3.13`**.

## 1. Purity Contract & Acyclic Subpackage DAG

All **42 modules** in `domain/` use **only the Python standard library**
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
  - **Leafs (`domain/`, 6 modules):** Allowed only intra-leaf dependencies
    (`primitives`, `time_utils`, `zones` -> none; `contracts` -> `primitives`;
    `control_contracts` -> `contracts`, `primitives`, `time_utils`, `zones`;
    `state_codec` -> `control_contracts`, `primitives`, `zones`).
  - **`domain/physics/` (4 modules):** Stateless building constants, NOAA solar
    geometry, PV/weather/load projection, and forward Carnot COP physics
    (`building`, `solar_geometry`, `solar_weather`, `cop`). May import leafs,
    sibling `physics/` modules, and root `const.py` (`solar_weather.py` only);
    never imports `twin/`, `forecast/`, `planner/`, or `control/`.
  - **`domain/twin/` (11 modules):** May import leafs, `physics/`, sibling
    `twin/` modules, and root `const.py`; never imports `forecast/`, `planner/`,
    or `control/`.
  - **`domain/forecast/` (4 modules):** `prices.py` and `weather.py` import only
    leafs; `solar.py` and `horizon.py` additionally import
    `physics/solar_geometry.py`; only `horizon.py` imports sibling `forecast/`
    modules; never imports `twin/`, `planner/`, `control/`, or any other
    `physics/` module.
  - **`domain/control/` (8 modules):** May import leafs, `physics/`, and sibling
    `control/` modules; zero `twin/`, `forecast/`, or `planner/` imports.
  - **`domain/planner/` (9 modules):** May import leafs, `physics/`,
    `forecast/`, and sibling `planner/` modules; only `planning_pipeline.py`
    orchestrates `control/{mode_controller,zone_arbiter,hybrid_office}`; zero
    `twin/` imports.

```mermaid
flowchart TD
    planner["domain/planner/ (9 modules — 0 twin imports)"]
    forecast["domain/forecast/ (4 modules — 0 twin imports)"]
    control["domain/control/ (8 modules — 0 twin imports)"]
    twin["domain/twin/ (11 modules)"]
    physics["domain/physics/ (4 modules: building, solar_geometry, solar_weather, cop)"]
    leafs["domain/ leafs (6 modules: primitives, time_utils, zones, contracts, control_contracts, state_codec)"]

    planner --> forecast
    planner --> control
    planner --> physics
    planner --> leafs
    forecast -->|"solar_geometry only"| physics
    forecast --> leafs
    control --> physics
    control --> leafs
    twin --> physics
    twin --> leafs
    physics --> leafs
```

## 2. Subpackage Guides

User-facing functional specifications live in the local `features/` folder. The
subpackage READMEs below skip those functional rules and focus on the
**code-level architecture, math, control reconciliation, and non-obvious
invariants** needed when reading or modifying the implementation:

- [`domain/physics/README.md`](physics/README.md) — 4-module stateless physics
  foundation (`building`, `solar_geometry`, `solar_weather`, `cop`) shared by
  `twin/`, `planner/`, `control/`, and (`solar_geometry` only) `forecast/`.
- [`domain/twin/README.md`](twin/README.md) — 11-module online thermal twin: 3×3
  ZOH/Kalman formulation, `PrecomputedZoneTape` fast path, epsilon-NTU
  hydraulics, Huber-LM MAP + COP calibration (`cop_calibration.py`), and 3-phase
  lock-free updates.
- [`domain/forecast/README.md`](forecast/README.md) — 4-module forecast
  normalization subpackage (`prices`, `weather`, `solar`, `horizon`), internal
  DAG, EnergyZero > Jeroen.nl overlay precedence, and zero-secret boundary.
- [`domain/planner/README.md`](planner/README.md) — 9-module planning pipeline,
  `ZoneDemand` sum-types & `t_warm_anchor_c`, objective/guardrail math,
  First-Law rollout (`allow_abort`), 2-stage search, and coupled DHW+CV.
- [`domain/control/README.md`](control/README.md) — 8-module 1-minute execution
  & arbitration layer: `ActuatorStepPlan` `None`-semantics, 3-layer `HpExecutor`
  (`PrimaryActivity` / `SecondaryActivity`, buffer harvesting, and universal
  hydraulic sequencer), Sink-Gate internals, `MhiAcGuard` anti-relatch, and
  Phase-2 Sonoff mutex.

Shared leaf modules at the root of `domain/` (6 modules) hold only stateless
primitives (`primitives.py`), timezone and 15-minute UTC grid helpers
(`time_utils.py`: `QUARTER_S`, `HALF_QUARTER_S`, `parse_ts_utc`,
`align_to_quarter_utc`, `quarter_midpoint_utc`, plus EU-DST wall-clock
conversions), the canonical 9-zone registry (`zones.py`), immutable twin/control
contracts (`contracts.py`, `control_contracts.py`), and static JSON decoders
(`state_codec.py`).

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
