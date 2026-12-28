# Architecture Boundaries

## Pure-Python Domain Separation (`"requirements": []`)

- `custom_components/betonbatterij/domain/` (`twin/`, `planner/`, `control/`)
  must remain 100% pure Python stdlib — no `homeassistant.*`, `numpy`, or
  `scipy` imports, so `python -m pytest` runs offline in seconds.
- Keep cross-layer data exchange typed through `DigitalTwinEngine` and the
  frozen contracts in `domain/contracts.py` and `domain/control_contracts.py`;
  all Home Assistant I/O, entity polling, storage, and actuator calls belong
  exclusively in `runtime/`, `telemetry/`, and the top-level platform modules.
- Enforce the strict one-way layer direction `runtime -> telemetry -> domain`:
  `telemetry/` never imports `runtime/` (not even under `TYPE_CHECKING`),
  `runtime/` is an acyclic DAG whose pure leaf `runtime/ha_reader.py` has zero
  intra-`runtime/` imports, top-level `custom_components/betonbatterij/*.py`
  modules never import `telemetry/` and may import from `runtime/` only
  `{coordinator, snapshot, status_formatting}`, `sqlite3` is imported
  exclusively inside `telemetry/telemetry_db.py` behind `TelemetryStorageError`,
  and symmetrical HA I/O gates are AST-enforced (`runtime/ha_reader.py` for
  `.states` reads outside `telemetry/{accumulator,backfill}.py`;
  `runtime/ha_actuator.py` for physical `hass.services.async_call` actuation).
