# Architecture Boundaries

## Pure-Python Domain Separation (`"requirements": []`)

- `custom_components/betonbatterij/domain/` (`physics/`, `twin/`, `forecast/`,
  `planner/`, `control/`) must remain 100% pure Python stdlib with no
  `homeassistant.*` imports, so `python -m pytest` runs offline in seconds.
- `numpy` and `scipy` are banned package-wide across
  `custom_components/betonbatterij/` (`"requirements": []`).
- Shared stateless building constants, NOAA solar geometry, PV/weather/load
  projection, and deterministic Carnot COP forward physics live in
  `domain/physics/`. Top-level HA UI/root modules
  (`custom_components/betonbatterij/*.py`), `domain/planner/`,
  `domain/control/`, and `domain/forecast/` must have zero `domain/twin/`
  imports (`domain/forecast/` may import only `domain/physics/solar_geometry.py`
  from `domain/physics/`).
- Keep cross-layer data exchange typed through `DigitalTwinEngine` and the
  frozen contracts in `domain/contracts.py` and `domain/control_contracts.py`;
  all Home Assistant I/O, entity polling, storage, and actuator calls belong
  exclusively in `runtime/`, `telemetry/`, and the top-level platform modules.
- Enforce the strict one-way layer direction `runtime -> telemetry -> domain`:
  `telemetry/` never imports `runtime/` (not even under `TYPE_CHECKING`),
  `runtime/` is an acyclic DAG whose pure leaf `runtime/ha_reader.py` has zero
  intra-`runtime/` imports, top-level `custom_components/betonbatterij/*.py`
  modules never import `telemetry/` or `domain/twin/` and may import from
  `runtime/` only `{coordinator, snapshot, status_formatting}`, `sqlite3` is
  imported exclusively inside `telemetry/telemetry_db.py` behind
  `TelemetryStorageError`, and symmetrical HA I/O gates are AST-enforced
  (`runtime/ha_reader.py` for `.states` reads outside
  `telemetry/{accumulator,backfill}.py`; `runtime/ha_actuator.py` for physical
  `hass.services.async_call` actuation).
