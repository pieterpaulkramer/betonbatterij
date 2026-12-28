# Domain Forecast Layer (`custom_components/betonbatterij/domain/forecast/`)

Pure-Python 15-minute UTC forecast normalization, cache merging, and horizon
assembly (`"requirements": []`, zero `homeassistant.*`, `aiohttp`, `numpy`,
`scipy`, or `domain/twin/` imports).

## 1. Module Responsibilities

- **`prices.py`:** EnergyZero day-ahead EPEX normalization (15-minute UTC grid
  with hourly Zero-Order Hold expansion), day-ahead polling cadence
  (`EPEX_RETRY_LOCAL_TIMES` + hourly retries until tomorrow publishes), optional
  `jeroen.nl` v2 forecast row parsing (`datum_utc` + `prijs_excl_belastingen`,
  dot/comma decimals, negative prices allowed), quota-aware forecast polling
  (`05:15` / `13:30` local anchors, `4 h` minimum cooldown, `18 h` fallback
  ceiling, HTTP `429` reset gate), cache merging/clearing, and settled-first
  horizon price resolution (`resolve_horizon_prices()`).
- **`weather.py`:** Hourly weather anchor normalization (`WeatherAnchor`), wind
  unit conversion to `m/s`, 5-tier RH condition fallback (`96/92/85/78/70`),
  cloud-cover fallback, 15-minute midpoint linear interpolation with `±45 min`
  (`2700 s`) head/tail ZOH guards, 4-slot live outdoor start-anchoring
  (`±2.5 °C` clamp), and `24 h` cache expiry.
- **`solar.py`:** Energy-conserving clear-sky POA disaggregation of
  multi-quarter (e.g. hourly) `Wh` buckets onto 15-minute UTC power slots via
  `domain/physics/solar_geometry.py`, Kasten-Czeplak cloud-cover PV synthesis
  (`P_peak * I_clear * (1 - 0.75 * c^3.4)`), and solar cache merging.
- **`horizon.py`:** Public facade assembling aligned 15-minute UTC
  `HorizonForecast` objects (tracking per-slot `price_source`,
  `epex_settled_slots`, `price_forecast_slots`, and `ForecastQuality`) and
  unified `merge_forecast_cache()`. (Twin exogenous projection lives in
  `domain/planner/exogenous_projection.py`.)

## 2. Internal Acyclic DAG

Enforced by AST rules in
[`tests/test_architectural_boundaries.py`](../../../../tests/test_architectural_boundaries.py):

- `prices.py`, `weather.py`, and `solar.py` are mutually isolated siblings (they
  never import each other). `prices.py` and `weather.py` depend only on
  `domain/` leaf modules (`primitives`, `time_utils`, `control_contracts`);
  `solar.py` and `horizon.py` additionally import
  `domain/physics/solar_geometry.py` (strictly no other `domain/physics/` module
  is allowed anywhere in `domain/forecast/`, keeping `forecast/` decoupled from
  building, weather-load, and HVAC/COP physics).
- `horizon.py` is the only module in `domain/forecast/` that imports its three
  sibling modules. No module in `domain/forecast/` imports `domain/twin/`,
  `domain/planner/`, or `domain/control/`.

```mermaid
flowchart TD
    horizon["forecast/horizon.py"]
    prices["forecast/prices.py"]
    weather["forecast/weather.py"]
    solar["forecast/solar.py"]
    sg["physics/solar_geometry.py"]
    leafs["domain/ leafs (primitives, time_utils, control_contracts)"]

    horizon --> prices
    horizon --> weather
    horizon --> solar
    horizon --> sg
    horizon --> leafs
    solar --> sg
    solar --> leafs
    prices --> leafs
    weather --> leafs
```

## 3. EnergyZero > Jeroen.nl Overlay Precedence

`resolve_horizon_prices()` walks the 15-minute UTC slot grid up to
`HORIZON_MAX_SLOTS` (`144` slots / `36 h`):

1. **Settled EnergyZero EPEX wins unconditionally:** If a slot exists in the
   normalized EnergyZero cache, it is emitted with
   `price_source="epex_settled"`, regardless of whether a `jeroen.nl` forecast
   exists for the same timestamp.
1. **Optional `jeroen.nl` forecast extension:** Once settled coverage ends (for
   example, before tomorrow's ~13:00–15:00 day-ahead auction publishes),
   contiguous future slots from `price_forecast_eur_kwh` extend the horizon with
   `price_source="jeroen_forecast"` while the forecast cache is within
   `PRICE_FORECAST_MAX_CACHE_AGE_S` (`36 h`).
1. **`KWH` goal & fallback:** `OptimizationGoal.KWH` substitutes flat
   `0.10 €/kWh` (`price_source="flat_fallback"`) for all slots without
   triggering `ForecastQuality.FALLBACK`. Under `EPEX`, fewer than
   `HORIZON_MIN_SLOTS` contiguous priced slots falls back to flat `0.10 €/kWh`
   and `ForecastQuality.FALLBACK`.
1. **KPI isolation:** `HorizonForecast` exposes `epex_settled_slots` and
   `price_forecast_slots` for visibility, while actual KPI cost accounting in
   `runtime/coordinator.py` accepts only `price_source == "epex_settled"` and
   falls back to the live HA EPEX sensor instead of mixing forecast prices into
   realized cost metrics.

## 4. Zero-Secret & Pure-Logic Boundary

`domain/forecast/` never handles API keys, endpoint URLs, HTTP sessions, or Home
Assistant config options. All HTTP transport, password-masked option storage,
`diagnostics.TO_REDACT` redaction, log sanitization, and HTTP `403`/`429`
handling live exclusively in `runtime/forecast_fetcher.py`, `config_flow.py`,
and `diagnostics.py`.
