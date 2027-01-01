# Architecture Boundaries

BetonBatterij separates pure-Python physics (`domain/`), 5-minute SQLite
telemetry (`telemetry/`), and Home Assistant I/O (`runtime/` and top-level
platform modules) along strict, AST-enforced import boundaries.

## Pure-Python Domain Separation (`"requirements": []`)

- `custom_components/betonbatterij/domain/` (`physics/`, `twin/`,
  `calibration/`, `forecast/`, `planner/`, `control/`) must remain 100% pure
  Python stdlib with no `homeassistant.*` imports, so `python -m pytest` runs
  offline in seconds.
- `numpy` and `scipy` are banned package-wide across
  `custom_components/betonbatterij/` (`"requirements": []`).
- `domain/physics/` holds shared stateless building constants, NOAA solar
  geometry, PV/weather/load projection, and deterministic Carnot COP forward
  physics.
- `domain/planner/`, `domain/control/`, `domain/forecast/`, and top-level HA
  UI/root modules (`custom_components/betonbatterij/*.py`) must have zero
  `domain/twin/` or `domain/calibration/` imports. In addition,
  `domain/forecast/` may import only `domain/physics/solar_geometry.py` from
  `domain/physics/`.

## Cross-Layer Contracts & One-Way Dependencies

Dependencies flow strictly one way (`runtime -> telemetry -> domain`), and
cross-layer data exchange stays typed through `DigitalTwinEngine` and the frozen
contracts in `domain/contracts.py` and `domain/control_contracts.py`:

- `telemetry/` never imports `runtime/`, not even under `TYPE_CHECKING`.
- `runtime/` is an acyclic DAG whose pure leaf `runtime/ha_reader.py` has zero
  intra-`runtime/` imports.
- Top-level `custom_components/betonbatterij/*.py` modules never import
  `telemetry/`, `domain/twin/`, or `domain/calibration/`. From `runtime/`, they
  may import only `{coordinator, snapshot, status_formatting}`.

## Single-Point Calibration Isolation

`tests/test_architectural_boundaries.py::test_single_point_calibration_isolation`
enforces single-point isolation around `domain/calibration/` (9 offline
stdlib-only modules) and `SeasonalEpisodeBank`:

- Outside `domain/calibration/`, only `runtime/maintenance.py` and
  `telemetry/telemetry_export.py` may import `domain/calibration/`.
  Specifically, `telemetry/telemetry_export.py` is restricted to
  `calibration.preprocessing` only and remains 100% read-only.
- `domain/twin/` (6 online modules) and `runtime/bootstrap.py` must contain zero
  `domain.calibration` imports and zero `episode_bank` or `SeasonalEpisodeBank`
  references.
- `MaintenanceRunner` is the sole runtime owner of lazy
  `betonbatterij.episode_bank` load/save, executing outside `TwinRuntime._lock`.
  Therefore, `BetonBatterijPersistence.async_open_and_load()` skips
  `betonbatterij.episode_bank` at boot, and `export_engine_diagnostics()` stays
  100% read-only.

## Storage & Home Assistant I/O Gates

All Home Assistant I/O, entity polling, storage, and actuator calls belong
exclusively in `runtime/`, `telemetry/`, and the top-level platform modules:

- `sqlite3` is imported exclusively inside `telemetry/telemetry_db.py` behind
  `TelemetryStorageError`.
- Symmetrical HA I/O gates are AST-enforced: `runtime/ha_reader.py` gates
  `.states` reads (outside `telemetry/{accumulator,backfill}.py`), and
  `runtime/ha_actuator.py` gates physical `hass.services.async_call` actuation.
