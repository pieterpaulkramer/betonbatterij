# Domain Physics Layer (`custom_components/betonbatterij/domain/physics/`)

Pure-Python stateless physical building constants, NOAA solar geometry,
PV/weather/load projection, and Panasonic 9 kW T-CAP forward COP physics
(`"requirements": []`, zero `homeassistant.*`, `numpy`, `scipy`, `domain/twin/`,
`domain/forecast/`, `domain/planner/`, or `domain/control/` imports).

## 1. Module Responsibilities

- **`building.py`:** Fixed physical building, glazing, surface-area, water, and
  hydraulic valve constants (`LATITUDE_DEG`, `LONGITUDE_DEG`, `TIMEZONE_NAME`,
  `PV_PEAK_KWP`, `PV_TILT_DEG`, `PV_AZIMUTH_DEG`, `DEFAULT_SITE_GEOMETRY`,
  `WINDOW_WK_TILT_DEG`, `WINDOW_WK_AZIMUTH_DEG`, `ROOF_KT_TILT_DEG`,
  `SCREEN_SMALL_WEIGHT`, `SCREEN_LARGE_WEIGHT`, `AREA_WK_M2`, `AREA_KT_M2`,
  `H_SURF_UPWARD_W_M2K`, `T_GROUND_MEAN_C`, `BETA_DOWN_1E_LEAK`,
  `BASELOAD_WK_W`, `WATER_POWER_FACTOR_W_PER_LMIN_K`, `BUFFER_VOLUME_L`,
  `C_BUF_J_K`, `WAX_VALVE_OPEN_TIME_S`, `WAX_VALVE_CLOSE_TIME_S`). Holds zero
  Bayesian calibration priors or parameter bounds (those live in
  `domain/twin/priors.py`).
- **`solar_geometry.py`:** Zero-dependency NOAA solar position, multi-pane
  Fresnel Incidence Angle Modifier (IAM), and clear-sky Plane-Of-Array (POA)
  irradiance (`solar_position`, `fresnel_iam`, `clear_sky_poa_wm2`,
  `clear_sky_poa_components`, `angular_diff_deg`) using only Python `math` and
  `functools`.
- **`solar_weather.py`:** PV-to-facade/roof irradiance projection
  (`project_solar_irradiance`) with exterior screen attenuation (`0.35` / `0.65`
  weights) and negative-EPEX curtailment or stale-PV fallback, sun-guarded
  outdoor temperature selection (`select_outdoor_temp`), soft 1st-floor
  interfloor boundaries (`compute_interfloor_boundaries`), and attic-office
  internal/split-AC thermal power models (`ac_heating_cop_scale`,
  `compute_ac_heating_power_w`, `compute_internal_and_ac_loads_kt`).
- **`cop.py`:** Deterministic Panasonic 9 kW T-CAP heat-pump forward physics:
  asymmetric Gaussian evaporator frost penalty (`frost_penalty_factor`),
  space-heating Carnot COP (`predict_cop_cv`, `predict_cop_cv_grid`), two-stage
  DHW COP (`predict_cop_dhw` with `51.0 °C` compressor ceiling and `3000 W`
  backup heater), 19–20 Hz minimum steady thermal output
  (`tcap_min_thermal_power_w`), and floor-quantized electrical power correction
  (`corrected_wp_electrical_power_w`). P1 flank-bias identification and Huber
  MAP calibration live in `domain/twin/cop_calibration.py`.

## 2. Internal Acyclic DAG & Dependency Rules

AST boundaries enforced in
[`tests/test_architectural_boundaries.py`](../../../../tests/test_architectural_boundaries.py):

- **Direction & zero upward/external imports:** `physics/solar_geometry.py` has
  zero intra-`domain/` imports; other `domain/physics/` modules may import only
  `domain/` leaf modules and sibling `physics/` modules (zero imports from
  `twin/`, `forecast/`, `planner/`, `control/`, `runtime/`, `telemetry/`,
  `house_config`, `homeassistant.*`, `numpy`, or `scipy`).
- **Actual minimal footprint:** Today the four modules import only Python
  stdlib, the `contracts` and `primitives` leafs, sibling `physics/` modules,
  and root `const.py` (used by `solar_weather.py` for `AC_MODE_*` /
  `DT_STEP_S`).
- **Shared foundation keeping callers `twin/`-free:** `solar_geometry.py` has
  zero intra-`domain/` imports so `domain/forecast/solar.py` and
  `domain/forecast/horizon.py` can use NOAA solar geometry and default site/PV
  constants without depending on building or HVAC physics; `planner/`,
  `control/`, and `twin/` all share `domain/physics/` while `planner/`,
  `control/`, `forecast/`, and top-level HA UI modules remain 100% free of
  `domain/twin/` imports.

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
