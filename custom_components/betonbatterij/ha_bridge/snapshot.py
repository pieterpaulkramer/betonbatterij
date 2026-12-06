"""Typed DataUpdateCoordinator snapshot payload for BetonBatterij.

Lives in `ha_bridge/` (outside `domain/`) because it aggregates Layer-1 and
Layer-2a state specifically for Home Assistant entity platforms. Zero
`homeassistant.*` imports (`"requirements": []`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from custom_components.betonbatterij.domain import contracts
from custom_components.betonbatterij.domain import layer2_contracts as l2


@dataclass(frozen=True, slots=True)
class CoordinatorSnapshot:
    """Typed `DataUpdateCoordinator[CoordinatorSnapshot]` payload (L1 + L2a)."""

    wk: contracts.ZoneSnapshot
    kt: contracts.ZoneSnapshot
    mode: l2.EffectiveModeSnapshot
    forecast_quality: l2.ForecastQuality | None = None
    fit_sensor_generation: int = 0
    auto_calibrate_enabled: bool = True
    ringbuffer_rows: int = 0
    active_control: bool = False
    comfort_value_ct_per_c2h: float = 25.0
    guests_active: bool = False
    guests_until_utc: int | None = None
    vacation_return_utc: int | None = None
    day_plan: l2.DayPlan | None = None
    battery_charge: l2.BatteryChargeTelemetry | None = None
    dhw_plan: l2.DhwPlan | None = None
    legionella_plan: l2.LegionellaPlan | None = None
    control_intent: l2.ControlIntent | None = None
    step_plan: l2.ActuatorStepPlan | None = None
    kpi: l2.KpiSnapshot | None = None
    active_problem_codes: tuple[str, ...] = ()
    active_override_zones: tuple[l2.ZoneKey, ...] = ()
    zone_overrides: Mapping[l2.ZoneKey, l2.ZoneOverride] = field(
        default_factory=lambda: MappingProxyType({})
    )
    mhi_override_active: bool = False
    mhi_override_until_utc: int | None = None
    heartbeat_utc: int | None = None
    status_summary_nl: str = ""
    last_legionella_60c_utc: int | None = None
    dhw_active: bool = False
    legionella_active: bool = False
    zone_live_states: Mapping[l2.ZoneKey, l2.ZoneLiveState] = field(
        default_factory=dict
    )


__all__ = ["CoordinatorSnapshot"]
