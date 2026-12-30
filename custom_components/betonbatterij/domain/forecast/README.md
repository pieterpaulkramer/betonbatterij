# Domain Forecast Layer (`custom_components/betonbatterij/domain/forecast/`)

`domain/forecast/` normalizes raw price, weather, and solar feeds into aligned
15-minute UTC `HorizonForecast` inputs for the planner. Every module is pure
Python (`"requirements": []`) with zero `homeassistant.*`, `aiohttp`, `numpy`,
`scipy`, or `domain/twin/` imports.

## 1. Module Responsibilities

### `prices.py` — EPEX & Price-Forecast Normalization

`prices.py` handles day-ahead EPEX price normalization, polling schedules, and
horizon price resolution:

- **EnergyZero day-ahead normalization:** Maps settled EPEX prices onto the
  15-minute UTC grid using hourly Zero-Order Hold expansion. Day-ahead polling
  follows `EPEX_RETRY_LOCAL_TIMES` (`13:05/13:30/14:05/15:05`) plus hourly
  `16:05..23:05` retries until tomorrow publishes, then switches to a `12 h`
  refresh once covered.
- **Optional `jeroen.nl` v2 forecasts:** Parses forecast rows (`datum_utc` +
  `prijs_excl_belastingen`, supporting dot/comma decimals and negative prices).
  Quota-aware polling uses `05:15` / `13:30` local anchors with a `4 h` minimum
  cooldown, an `18 h` fallback ceiling, and an HTTP `429` reset gate.
- **Cache & resolution:** Merges or clears price caches and runs settled-first
  horizon resolution via `resolve_horizon_prices()`.

### `weather.py` — Weather Anchors & 15-Minute Interpolation

`weather.py` normalizes hourly weather anchors (`WeatherAnchor`) and maps them
onto 15-minute slots:

- **Unit & condition fallbacks:** Converts wind speeds to `m/s` (default
  `3.0 m/s`), resolves missing humidity via a 5-tier RH condition fallback
  (`96/92/85/78/70`, default `80.0%`), and resolves cloud cover via
  `0.05/0.45/0.85/0.95` (default `0.50`).
- **Grid alignment & anchoring:** Performs 15-minute midpoint linear
  interpolation with `±45 min` (`2700 s`) head/tail ZOH guards, anchors the
  first 4 slots to live outdoor temperature (clamped within `±2.5 °C`), and
  expires cached weather after `24 h` (`86_400 s`).

### `solar.py` — PV Disaggregation & Cloud-Cover Synthesis

`solar.py` merges solar caches and translates PV energy forecasts into 15-minute
UTC power slots:

- **Bucket scaling & clear-sky disaggregation:** Sums sub-15-min `Wh` buckets
  (`4 * Wh`), scales single-quarter buckets linearly, and disaggregates
  multi-quarter (e.g. hourly) `Wh` buckets onto 15-minute UTC power slots in an
  energy-conserving way via `domain/physics/solar_geometry.py`.
- **Nighttime & cloud-cover fallback:** Zero-fills nighttime slots within
  `[min - 12 h, max + 1 h]`, and synthesizes PV from cloud cover using the
  Kasten-Czeplak formula (`P_peak * I_clear * (1 - 0.75 * c^3.4)`).

### `horizon.py` — Public Horizon Facade

`horizon.py` is the public facade that merges caches (`merge_forecast_cache()`)
and assembles aligned 15-minute UTC `HorizonForecast` objects. (Twin exogenous
projection lives separately in `domain/planner/exogenous_projection.py`.)

- **Quality tracking:** Tracks per-slot `price_source`, `epex_settled_slots`,
  `price_forecast_slots`, and `ForecastQuality` (`FULL`, `SHORT_HORIZON` below
  `HORIZON_NOMINAL_MIN_SLOTS = 48`, or `FALLBACK`).
- **Fallback behavior:** Produces a `96`-slot (`24 h`) fallback horizon when
  both prices and weather fall back. When weather itself is in fallback,
  `horizon.py` passes `pv_peak_kwp=0.0` so synthetic cloud-cover PV is
  suppressed while cached `forecast_solar` entries still pass through.

## 2. Internal Acyclic DAG

AST rules in
[`tests/test_architectural_boundaries.py`](../../../../tests/test_architectural_boundaries.py)
enforce strict separation inside `domain/forecast/`:

- **Isolated leaf siblings:** `prices.py`, `weather.py`, and `solar.py` never
  import each other. `prices.py` and `weather.py` depend only on `domain/` leaf
  modules (`primitives`, `time_utils`, `control_contracts`).
- **Minimal physics dependency:** `solar.py` and `horizon.py` additionally
  import `domain/physics/solar_geometry.py`. No other `domain/physics/` module
  is allowed anywhere in `domain/forecast/`, keeping `forecast/` decoupled from
  building, weather-load, and HVAC/COP physics.
- **Single orchestrator & zero upper-layer imports:** `horizon.py` is the only
  module in `domain/forecast/` that imports its three sibling modules, and no
  module in `domain/forecast/` imports `domain/twin/`, `domain/planner/`, or
  `domain/control/`.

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
`HORIZON_MAX_SLOTS` (`144` slots / `36 h`) in strict precedence order:

1. **Settled EnergyZero EPEX wins unconditionally:** Whenever a slot exists in
   the normalized EnergyZero cache, `resolve_horizon_prices()` emits it with
   `price_source="epex_settled"`, even if a `jeroen.nl` forecast exists for the
   same timestamp.
1. **Optional `jeroen.nl` forecast extension:** Once settled coverage ends (for
   example, before tomorrow's ~13:00–15:00 day-ahead auction publishes),
   contiguous future slots from `price_forecast_eur_kwh` extend the horizon with
   `price_source="jeroen_forecast"` while the forecast cache stays within
   `PRICE_FORECAST_MAX_CACHE_AGE_S` (`36 h`).
1. **`KWH` goal & fallback:** `OptimizationGoal.KWH` substitutes flat
   `0.10 €/kWh` (`price_source="flat_fallback"`) for all slots without
   triggering `ForecastQuality.FALLBACK`. Under `EPEX`, fewer than
   `HORIZON_MIN_SLOTS` (`4`) contiguous priced slots triggers a fallback to flat
   `0.10 €/kWh` and `ForecastQuality.FALLBACK`.
1. **KPI isolation:** `HorizonForecast` exposes `epex_settled_slots` and
   `price_forecast_slots` for visibility. However, actual KPI cost accounting in
   `runtime/coordinator.py` accepts only `price_source == "epex_settled"` and
   falls back to the live HA EPEX sensor instead of mixing forecast prices into
   realized cost metrics.

## 4. Zero-Secret & Pure-Logic Boundary

`domain/forecast/` never handles API keys, endpoint URLs, HTTP sessions, or Home
Assistant config options (enforced by an AST ban on `api_key` and
`CONF_JEROEN_API_KEY` tokens anywhere in `domain/`). Instead, all HTTP
transport, password-masked option storage, `diagnostics.TO_REDACT` redaction,
log sanitization, and HTTP `403`/`429` handling live exclusively in
`runtime/forecast_fetcher.py`, `config_flow.py`, and `diagnostics.py`.
