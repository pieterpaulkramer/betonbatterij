# Architecture Boundaries

## Pure-Python Domain Separation (`"requirements": []`)

- `custom_components/betonbatterij/domain/` (`twin/`, `planner/`, `control/`)
  must remain 100% pure Python stdlib — no `homeassistant.*`, `numpy`, or
  `scipy` imports, so `python -m pytest` runs offline in seconds.
- Keep cross-layer data exchange typed through `DigitalTwinEngine` and the
  frozen contracts in `domain/contracts.py` and `domain/control_contracts.py`;
  all Home Assistant I/O, entity polling, storage, and actuator calls belong
  exclusively in `ha_bridge/`, `telemetry/`, and the top-level platform modules.
- Enforce the strict one-way layer direction `ha_bridge -> telemetry -> domain`:
  `telemetry/` never imports `ha_bridge/` (not even under `TYPE_CHECKING`),
  top-level `custom_components/betonbatterij/*.py` modules never import
  `telemetry/`, and `sqlite3` is imported exclusively inside
  `telemetry/telemetry_db.py` behind `TelemetryStorageError`.
