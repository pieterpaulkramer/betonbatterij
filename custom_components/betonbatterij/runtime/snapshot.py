"""Typed DataUpdateCoordinator snapshot payload for BetonBatterij.

Lives in `runtime/` (outside `domain/`) because it aggregates twin and
control state specifically for Home Assistant entity platforms. Zero
`homeassistant.*` imports (`"requirements": []`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ..domain import contracts, time_utils
from ..domain.control_contracts import (
    CANONICAL_ZONE_KEYS,
    ActuatorStepPlan,
    BatteryChargeTelemetry,
    ControlIntent,
    DayPlan,
    DhwPlan,
    EffectiveModeSnapshot,
    ForecastQuality,
    KpiSnapshot,
    LegionellaPlan,
    ZoneKey,
    ZoneLiveState,
    ZoneOverride,
)


@dataclass(frozen=True, slots=True)
class CoordinatorSnapshot:
    """Typed `DataUpdateCoordinator[CoordinatorSnapshot]` payload (twin + control)."""

    wk: contracts.ZoneSnapshot
    kt: contracts.ZoneSnapshot
    mode: EffectiveModeSnapshot
    forecast_quality: ForecastQuality | None = None
    fit_sensor_generation: int = 0
    auto_calibrate_enabled: bool = True
    ringbuffer_rows: int = 0
    active_control: bool = False
    comfort_value_ct_per_c2h: float = 25.0
    guests_active: bool = False
    guests_until_utc: int | None = None
    vacation_return_utc: int | None = None
    day_plan: DayPlan | None = None
    battery_charge: BatteryChargeTelemetry | None = None
    dhw_plan: DhwPlan | None = None
    legionella_plan: LegionellaPlan | None = None
    control_intent: ControlIntent | None = None
    step_plan: ActuatorStepPlan | None = None
    kpi: KpiSnapshot | None = None
    active_problem_codes: tuple[str, ...] = ()
    zone_overrides: Mapping[ZoneKey, ZoneOverride] = field(
        default_factory=lambda: MappingProxyType({})
    )
    mhi_override_active: bool = False
    mhi_override_until_utc: int | None = None
    heartbeat_utc: int | None = None
    status_summary_nl: str = ""
    last_legionella_60c_utc: int | None = None
    dhw_active: bool = False
    legionella_active: bool = False
    zone_live_states: Mapping[ZoneKey, ZoneLiveState] = field(
        default_factory=lambda: MappingProxyType({})
    )
    tz_name: str = time_utils.DEFAULT_TZ_NAME
    eeprom_daily_cap: int = 40
    dhw_base_target_c: float = 52.0
    last_dhw_completed_utc: int | None = None
    t_dhw_top_c: float | None = None
    t_dhw_bot_c: float | None = None
    horizon_epex_settled_slots: int = 0
    horizon_price_forecast_slots: int = 0

    def __post_init__(self) -> None:
        """Freeze mapping fields into immutable `MappingProxyType` views."""
        if not isinstance(self.zone_overrides, MappingProxyType):
            object.__setattr__(
                self, "zone_overrides", MappingProxyType(dict(self.zone_overrides))
            )
        if not isinstance(self.zone_live_states, MappingProxyType):
            object.__setattr__(
                self,
                "zone_live_states",
                MappingProxyType(dict(self.zone_live_states)),
            )

    @property
    def active_override_zones(self) -> tuple[ZoneKey, ...]:
        """Return canonical-ordered zone keys that currently have an active override."""
        return tuple(
            zone_key
            for zone_key in CANONICAL_ZONE_KEYS
            if zone_key in self.zone_overrides
        )


__all__ = ["CoordinatorSnapshot"]
