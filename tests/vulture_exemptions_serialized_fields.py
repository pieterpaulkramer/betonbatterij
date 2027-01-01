"""Vulture exemptions for intentionally serialized `domain/` dataclass fields.

Contains ONLY `domain/` dataclass fields exported externally via
`dataclasses.asdict()` / `primitives.to_jsonable()` without a direct Python
attribute reader; enforced by `tests/test_architectural_boundaries.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    _API: Any = None
    _ = (
        # RegimeHindcastMetrics.mae_end_c: exported via
        # engine.get_zone_fit_summary(), sensor.py BetonBatterijZoneFitSensor,
        # diagnostics.py, and live_hindcast.zone_eval_report_to_dict().
        _API.mae_end_c,
    )
