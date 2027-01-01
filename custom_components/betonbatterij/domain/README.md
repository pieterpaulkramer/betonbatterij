# BetonBatterij Domain Layer (`custom_components/betonbatterij/domain/`)

The `domain/` layer isolates pure-Python thermal physics, Kalman state
estimation, 15-minute receding-horizon planning, and 1-minute hardware-safe
control logic from Home Assistant I/O for **BetonBatterij**.

## 1. Purity Contract & Acyclic Subpackage DAG

Every module in `domain/` runs on **only the Python standard library**
(`"requirements": []` in `manifest.json`) so models and controllers stay
deterministic and unit-testable without Home Assistant. Every `__init__.py`
inside `domain/` is intentionally empty (zero barrel imports).

AST tests in
[`tests/test_architectural_boundaries.py`](../../../tests/test_architectural_boundaries.py)
enforce two structural invariants:

- **Zero forbidden imports & secrets:** Modules in `domain/` may not import
  `homeassistant`, `runtime`, `telemetry`, `house_config`, `numpy`, `scipy`,
  `aiohttp`, `requests`, `urllib`, `socket`, `subprocess`, `pathlib`, `os`,
  `csv`, `gzip`, `sqlite3`, `asyncio`, `threading`, `concurrent`, or
  `multiprocessing`—even inside function bodies or `TYPE_CHECKING` blocks. They
  may not reference `api_key` or `CONF_JEROEN_API_KEY` either. Because of this
  boundary, all disk export and snapshot wire I/O lives in
  `telemetry/telemetry_export.py`, and `house_config.py` never imports `domain`.
- **Strict subpackage direction & zero cycles:** Dependencies flow strictly
  downward through the DAG below:
  - **Leafs (`domain/`):** Stateless primitives, UTC/EU-DST time helpers, zone
    registry, immutable contracts, and static JSON codecs. Intra-leaf imports
    point strictly upward in layer order (`primitives`, `time_utils`, and
    `zones` have none; `contracts`, `control_contracts`, and `state_codec`
    depend strictly on lower leafs).
  - **`domain/physics/`:** Stateless building constants, NOAA solar geometry,
    PV/weather/load projection, and forward Carnot COP physics. Modules import
    only leafs, sibling `physics/` modules, and root `const.py`
    (`solar_weather.py` only); they never import `twin/`, `calibration/`,
    `forecast/`, `planner/`, or `control/`.
  - **`domain/twin/`:** 6 online modules (`priors`, `hydraulics`, `zoh_kalman`,
    `raw_step`, `live_hindcast`, `engine`) plus an empty `__init__.py`. Modules
    import leafs, `physics/`, sibling `twin/` modules, and root `const.py`, with
    zero `domain.calibration`, `forecast/`, `planner/`, or `control/` imports
    and zero `episode_bank` or `SeasonalEpisodeBank` references.
  - **`domain/calibration/`:** 9 offline modules (`huber_lm`,
    `buffer_calibration`, `preprocessing`, `kalman_tape`, `evaluation`,
    `episode_bank`, `cop_calibration`, `zone_calibration`, `pipeline`) plus an
    empty `__init__.py`. Modules import leafs, `physics/`, `twin/`, sibling
    `calibration/` modules, and root `const.py`, and never import `forecast/`,
    `planner/`, or `control/`. Outside `domain/calibration/`,
    `tests/test_architectural_boundaries.py::test_single_point_calibration_isolation`
    permits only `runtime/maintenance.py` and `telemetry/telemetry_export.py`
    (strictly `calibration.preprocessing` only, read-only) to import from this
    package.
  - **`domain/forecast/`:** `prices.py` and `weather.py` import only leafs,
    whereas `solar.py` and `horizon.py` also import `physics/solar_geometry.py`.
    Only `horizon.py` imports sibling `forecast/` modules, and no `forecast/`
    module imports `twin/`, `calibration/`, `planner/`, `control/`, or any other
    `physics/` module.
  - **`domain/control/`:** Modules import leafs, `physics/`, and sibling
    `control/` modules, with zero `twin/`, `calibration/`, `forecast/`, or
    `planner/` imports.
  - **`domain/planner/`:** Modules import leafs, `physics/`, `forecast/`, and
    sibling `planner/` modules. Only `planning_pipeline.py` orchestrates
    `control/{mode_controller,zone_arbiter,hybrid_office}`, and no `planner/`
    module imports `twin/` or `calibration/`.

```mermaid
flowchart TD
    planner["domain/planner/ (0 twin imports)"]
    forecast["domain/forecast/ (0 twin imports)"]
    control["domain/control/ (0 twin imports)"]
    calibration["domain/calibration/ (offline ETL, MAP, bank)"]
    twin["domain/twin/ (6 online modules)"]
    physics["domain/physics/"]
    leafs["domain/ leafs"]

    planner --> forecast
    planner --> control
    planner --> physics
    planner --> leafs
    forecast -->|"solar_geometry only"| physics
    forecast --> leafs
    control --> physics
    control --> leafs
    calibration --> twin
    calibration --> physics
    calibration --> leafs
    twin --> physics
    twin --> leafs
    physics --> leafs
```

## 2. Subpackage Guides & Root Leaf Modules

User-facing functional specifications live in the local `features/` folder. By
contrast, the subpackage guides below explain the **code-level architecture,
math, control reconciliation, and non-obvious invariants** needed when reading
or modifying the implementation:

- [`domain/physics/README.md`](physics/README.md) — Stateless physics foundation
  (`building`, `solar_geometry`, `solar_weather`, `cop`) shared by `twin/`,
  `planner/`, `control/`, and (`solar_geometry` only) `forecast/`.
- [`domain/twin/README.md`](twin/README.md) — Online Digital Twin (6 modules):
  3×3 ZOH Kalman formulation, epsilon-NTU hydraulics, single-row parsing, live
  6h hindcast tracker, shared `priors.py` SSOT, and `DigitalTwinEngine` facade
  (zero `calibration` or `episode_bank` references).
- [`domain/calibration/README.md`](calibration/README.md) — Offline Calibration
  (9 modules): `0 Hz` buffer offsets, batch ETL, `PrecomputedZoneTape` fast
  path, `SeasonalEpisodeBank`, Huber-LM MAP + COP calibration, 14-day holdout
  evaluation, and `pipeline.py` (`CalibrationRunResult`).
- [`domain/forecast/README.md`](forecast/README.md) — 15-minute UTC forecast
  normalization subpackage, internal DAG, EnergyZero > `jeroen.nl` overlay
  precedence, and zero-secret boundary.
- [`domain/planner/README.md`](planner/README.md) — Planning pipeline,
  `ZoneDemand` sum-types & `t_warm_anchor_c`, objective/guardrail math,
  First-Law rollout, 2-stage search, and coupled DHW+CV.
- [`domain/control/README.md`](control/README.md) — 1-minute execution &
  arbitration layer: `ActuatorStepPlan` `None`-semantics, 3-layer `HpExecutor`
  (`PrimaryActivity` / `SecondaryActivity`, Buffer-Harvesting, and universal
  hydraulic sequencer), Sink-Gate internals, `MhiAcGuard` anti-relatch, and
  Phase-2 Sonoff mutex.

At the root of `domain/`, shared leaf modules supply six foundational pieces:
stateless primitives (`primitives.py`), timezone and 15-minute UTC grid helpers
(`time_utils.py`, including EU-DST wall-clock conversions), the canonical 9-zone
registry (`zones.py`), immutable twin/control contracts (`contracts.py`,
`control_contracts.py`), and static JSON decoders (`state_codec.py`).

## 3. Codebase Glossary & Cross-Cutting Conventions

- **Canonical zone keys vs. `kt` shorthand:** Zone dictionaries always use
  canonical `ZoneKey` strings (`"wk"`, `"kantoor"`, etc.) rather than `"kt"`,
  whereas `kt` remains standard shorthand inside internal and contract field
  names (`t_floor_kt_c`, `exog_kt`, `kt_demand`).
- **Immutable contracts (`frozen=True, slots=True`):** Immutability is a
  functional requirement rather than a style preference. `zoh_kalman` keys
  `@lru_cache(maxsize=512)` directly on `ZoneParameters`, and `coordinator.py`
  relies on frozen `RuntimePersistenceState` identity for save coalescing.

| Term / Shorthand            | Meaning in Codebase                                                                                                  |
| :-------------------------- | :------------------------------------------------------------------------------------------------------------------- |
| `wk` / `bg` / `gang`        | *Woonkamer* (living room), *begane grond* (ground floor manifold), hallway sharing the `bg` relay valve.             |
| `1e` / `2e`                 | First floor (`verdeler_1e`) and second/attic floor (`verdeler_2e`) manifolds.                                        |
| `kt`                        | Shorthand for `kantoor` (hybrid attic office with floor heating + MHI split-AC).                                     |
| `WP` / `CV` / `DHW` (`SWW`) | *Warmtepomp* (Panasonic Aquarea T-CAP 9 kW), *centrale verwarming* (space heating), Domestic Hot Water (300 L tank). |
| `Z1`                        | Panasonic HeishaMon Zone 1 water-temperature target (`direct` mode `24..34 °C`).                                     |
| `p_kaal`                    | Bare EPEX spot price (`€/kWh`, excluding taxes/levies); `KWH` goal replaces it with flat `0.10 €/kWh`.               |
| `LTS`                       | Home Assistant Long-Term Statistics (hourly/5-min history used for 10..90 day backfill).                             |
| `MHI` / `Sonoff`            | Attic split-AC (Mitsubishi Heavy Industries via ESPHome) and 2.8 kW tank immersion relay.                            |
