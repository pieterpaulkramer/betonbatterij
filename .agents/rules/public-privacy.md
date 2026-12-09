# Public Repository Privacy Boundary

- Never commit personal Home Assistant `entity_id`s, exact coordinates, personal
  room or person names, site-specific calibration readings, or exported
  telemetry snapshots into tracked code, tests, docs, or commit messages.
- Use neutral room keys (`werkkamer_1e`, `kamer_1e_midden`, `kamer_1e_zuid`),
  rounded fallback coordinates (`51.4, 5.5`; runtime uses
  `hass.config.latitude`/`longitude`), and generic placeholder `entity_id`s.
- Real local entity mappings live outside version control in
  `betonbatterij_local.json` (on HA OS:
  `/homeassistant/betonbatterij_local.json`).
