# Domain Physics Layer (`custom_components/betonbatterij/domain/physics/`)

`domain/physics/` provides the stateless physical foundation—building constants,
NOAA solar geometry, weather/load projection, and Panasonic Aquarea T-CAP 9 kW
forward COP models—shared by `twin/`, `planner/`, `control/`, and (for solar
geometry only) `forecast/`. Every module is pure Python (`"requirements": []`)
with zero framework, numerical-library, or upper-layer imports.

## 1. Module Responsibilities

### `building.py` — Fixed Building & Hydraulic Constants

`building.py` defines physical constants shared across `domain/`, `runtime/`,
and `telemetry/`, leaving Bayesian calibration priors and parameter bounds in
`domain/twin/priors.py`:

- **Site & solar geometry defaults:** Rounded fallback coordinates (`51.4, 5.5`;
  runtime uses `hass.config`), default PV geometry, glazing/roof tilt and
  azimuth angles, and exterior screen weights (`0.35` / `0.65`).
- **Envelope & thermal zones:** Floor areas (`wk` `50 m²`, `kantoor` `23 m²`),
  EN 1264 upward surface heat-transfer coefficient (`10.8 W/(m²·K)`), ground
  temperature (`10.5 °C`), 1st-floor downward leak fraction (`0.25`), and `wk`
  baseload (`50 W`).
- **Hydraulics:** Water power factor, 200 L buffer thermal capacity, and `228 s`
  wax-valve open/close timings.

### `solar_geometry.py` — Clear-Sky & Solar Angles

`solar_geometry.py` calculates zero-dependency NOAA solar position (cached via
`@lru_cache`), multi-pane Fresnel Incidence Angle Modifier (IAM), and clear-sky
Plane-Of-Array (POA) irradiance using Kasten-Young air mass, Meinel DNI, and
isotropic sky-view-factor diffuse radiation. It also defines the default rounded
coordinates (`51.4, 5.5`) and default PV panel constants that `building.py`
re-exports.

### `solar_weather.py` — Boundary & Exogenous Projections

`solar_weather.py` converts raw weather, PV, and room telemetry into clean
thermal inputs for the Digital Twin and planner:

- **Irradiance projection (`project_solar_irradiance`):** Projects PV power onto
  facade and roof apertures using clear-sky index direct/diffuse splitting, the
  HR++ vs. PV IAM ratio, a `< 5°` horizon taper, and `0.35` / `0.65` exterior
  screen attenuation. When PV data is stale, missing, or curtailed at
  near-zero/negative EPEX prices (`epex <= 0.015 €/kWh` with actual `< 80 W` vs.
  forecast `> 350 W`), it falls back to forecast or clear-sky estimates.
- **Outdoor temperature (`select_outdoor_temp`):** Selects outdoor temperature
  along the fallback chain `t_dak -> t_weather -> t_hm_ema + bias -> 10.0 °C`,
  while clamping low eastern sunlight bias (`0° < elev < 18°`, `az < 130°`).
- **Interfloor boundaries (`compute_interfloor_boundaries`):** Computes soft
  1st-floor interfloor boundaries with `12 h` sensor holds and North/South peer
  group fallbacks.
- **Attic-office loads (`ac_heating_cop_scale`, `compute_ac_heating_power_w`,
  `compute_internal_and_ac_loads_kt`):** Models internal gains and MHI split-AC
  thermal power using desk-plug Schmitt hysteresis, PIR fallback, and
  stuck-sensor guarding (`>= 20 h` continuous ON).

### `cop.py` — Panasonic Aquarea T-CAP 9 kW Forward Physics

`cop.py` implements deterministic heat-pump performance curves, whereas P1
flank-bias identification and Huber MAP calibration live in
`domain/calibration/cop_calibration.py`:

- **Evaporator frost penalty (`frost_penalty_factor`):** Applies an asymmetric
  Gaussian penalty peaking at `0.0 °C` in humid air (`RH` ramped `70..92%`). The
  penalty decays steeply above freezing (`sigma = 1.8 °C`, zero above `+4.5 °C`)
  and slowly below (`sigma = 6.0 °C`, zero below `-10.0 °C`).
- **Space-heating COP (`predict_cop_cv`, `predict_cop_cv_grid`):** Evaluates
  Carnot COP (with shared per-slot frost evaluation across grids) from
  `t_evap = t_out - 4.0`, `t_cond = t_sup + 3.0`, and a `14.0 K` minimum lift.
- **Two-stage DHW COP (`predict_cop_dhw`):** Models compressor heating up to
  `51.0 °C` (`+8.5 K` coil pinch), switching to the `3000 W` internal backup
  heater at `COP = 1.0` above `51.0 °C`.
- **Minimum steady output & power correction (`tcap_min_thermal_power_w`,
  `corrected_wp_electrical_power_w`):** Computes the 19–20 Hz minimum steady
  thermal output (`3550 W` ref at `7 °C / 27 °C`, clamped `[3100, 4300] W`) and
  applies floor-quantized electrical power correction.

## 2. Internal Acyclic DAG & Dependency Rules

AST tests in
[`tests/test_architectural_boundaries.py`](../../../../tests/test_architectural_boundaries.py)
enforce the module boundaries below:

- **Forbidden imports:** No module in `domain/physics/` may import `twin/`,
  `calibration/`, `forecast/`, `planner/`, `control/`, `runtime/`, `telemetry/`,
  `house_config`, `homeassistant.*`, `numpy`, or `scipy`.
- **Minimal actual footprint:** Modules import only the Python standard library,
  the `contracts` and `primitives` leafs, sibling `physics/` modules, and root
  `const.py` (`solar_weather.py` only, for `AC_MODE_*` / `DT_STEP_S`).
- **Why `solar_geometry.py` has zero intra-`domain/` imports:** Keeping
  `solar_geometry.py` completely standalone lets `domain/forecast/` reuse NOAA
  solar geometry and default site/PV constants without pulling in building or
  HVAC physics. As a result, `twin/`, `planner/`, and `control/` share the full
  `domain/physics/` layer while `planner/`, `control/`, `forecast/`, and
  top-level HA UI modules remain 100% free of `domain/twin/` imports.

```mermaid
flowchart TD
    sw["physics/solar_weather.py"]
    bld["physics/building.py"]
    sg["physics/solar_geometry.py"]
    cop["physics/cop.py"]
    leafs["domain/ leafs (contracts, primitives) + const.py (solar_weather only)"]

    sw --> bld
    sw --> sg
    sw --> leafs
    bld --> sg
    bld --> leafs
    cop --> leafs
```
