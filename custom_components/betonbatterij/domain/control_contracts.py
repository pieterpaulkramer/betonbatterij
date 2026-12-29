"""Pure-Python planning, control, and runtime contracts for BetonBatterij.

Defines immutable state, planning, telemetry, and persistence dataclasses plus
canonical enums. Serialization and defensive hydration live in
`domain/state_codec.py`. Zero `homeassistant.*`, `numpy`, `scipy`, or
`domain/twin/engine.py` imports (`"requirements": []`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from . import (
    contracts,
    primitives,
    time_utils,
    zones,
)

ZoneKey = zones.ZoneKey
ZoneArchetype = zones.ZoneArchetype
ManifoldNodeId = zones.ManifoldNodeId
ZONE_REGISTRY = zones.ZONE_REGISTRY
CANONICAL_ZONE_KEYS = zones.CANONICAL_ZONE_KEYS
EMERGENCY_MIN_AIR_C: float = primitives.EMERGENCY_MIN_AIR_C
compute_next_2300_local_utc = time_utils.compute_next_2300_local_utc
to_jsonable = primitives.to_jsonable

DT_PLAN_S: int = time_utils.QUARTER_S
HARDWARE_OVERRIDE_DURATION_S: int = 3 * 3600  # 10_800 s (3 hours)
MAX_FLEX_MARGIN_C: float = 2.5
HORIZON_MIN_SLOTS: int = 4
HORIZON_NOMINAL_MIN_SLOTS: int = 48
HORIZON_MAX_SLOTS: int = 144

# Heat-pump operating modes ("Heat only" / "Heat+DHW" / "DHW only").
DhwOperatingModeIntent = Literal["heat_only", "heat_dhw", "dhw_only"]
# Direct write commands never select "Heat+DHW" (strict Room XOR Tank).
WpOperatingModeCommand = Literal["heat_only", "dhw_only"]
PriceResolution = Literal["quarter", "hour_expanded"]
PriceSource = Literal["epex_settled", "jeroen_forecast", "flat_fallback"]
RhSource = Literal["forecast", "condition_fallback", "default"]
SolarSource = Literal["forecast_solar", "clear_sky_cloud_fallback"]
FanModeLiteral = Literal["quiet", "low", "medium"]
HvacActionLiteral = Literal["off", "idle", "heating", "preheating"]
DhwActionKind = Literal[
    "schedule_wp",
    "hold_active_wp",
    "skip_already_hot",
    "skip_away",
    "skip_min_interval",
]
LegionellaActionKind = Literal[
    "schedule_sonoff",
    "hold_active_sonoff",
    "skip_recent_60c",
    "skip_away",
    "wait_preheat_wp",
    "blocked_mutex",
]


class SystemMode(StrEnum):
    """Top-level BetonBatterij operating modes (HA select translation keys)."""

    SLIM = "slim"
    AFWEZIG = "afwezig"
    ZOMER = "zomer"


class OptimizationGoal(StrEnum):
    """Primary planner optimization objective (EPEX price vs. electrical kWh)."""

    EPEX = "epex"
    KWH = "kwh"


class ForecastQuality(StrEnum):
    """Quality classification of the aligned 15-minute forecast horizon."""

    FULL = "full"
    SHORT_HORIZON = "short_horizon"
    FALLBACK = "fallback"


class ReasonCode(StrEnum):
    """Canonical machine-readable English status and decision reason codes."""

    SUMMER = "summer"
    WP_COOLING = "wp_cooling"
    SENSOR_STALE = "sensor_stale"
    MANIFOLD_OFFLINE = "manifold_offline"
    MANUAL_OFF = "manual_off"
    FROST_GUARD = "frost_guard"
    AWAY = "away"
    VACATION_PREHEAT = "vacation_preheat"
    BOOST_ACTIVE = "boost_active"
    MANUAL_OVERRIDE = "manual_override"
    GUESTS_ACTIVE = "guests_active"
    SCHEDULE_ACTIVE = "schedule_active"
    SCHEDULE_INACTIVE = "schedule_inactive"
    SCHEDULE_PREHEAT = "schedule_preheat"
    FIXED_COMFORT = "fixed_comfort"
    EPEX_CHARGING = "epex_charging"
    PRIMARY_DEMAND = "primary_demand"
    UPPER_PIGGYBACK = "upper_piggyback"
    ANTI_SHORT_CYCLE_SINK = "anti_short_cycle_sink"
    WAITING_FOR_LIVING_ROOM = "waiting_for_living_room"
    WAITING_FOR_SINK = "waiting_for_sink"
    BUFFER_HARVEST = "buffer_harvest"
    SUMMER_EXERCISE = "summer_exercise"
    OFFICE_AC_PREHEAT = "office_ac_preheat"
    OFFICE_AC_MAINTAIN = "office_ac_maintain"
    OFFICE_FLOOR_PIGGYBACK = "office_floor_piggyback"
    OFFICE_OVERRIDE = "office_override"
    OFFICE_AC_DEFROST = "office_ac_defrost"
    DHW_ACTIVE = "dhw_active"
    DHW_PLANNED = "dhw_planned"
    DHW_SKIPPED_HOT = "dhw_skipped_hot"
    DHW_SKIPPED_INTERVAL = "dhw_skipped_interval"
    LEGIONELLA_ACTIVE = "legionella_active"
    LEGIONELLA_PLANNED = "legionella_planned"
    LEGIONELLA_SKIPPED_7D = "legionella_skipped_7d"
    ON_TARGET = "on_target"
    SAFE_HOLD = "safe_hold"
    DEFROST_ACTIVE = "defrost_active"
    START_KICK = "start_kick"
    MIN_OFF_COOLDOWN = "min_off_cooldown"
    PVC_FLOOR_CAP = "pvc_floor_cap"


class ValveIntentKind(StrEnum):
    """Definitive per-zone valve intent (12 non-overlapping values)."""

    OFF = "off"
    PRIMARY_DEMAND = "primary_demand"
    PREHEAT_EPEX = "preheat_epex"
    PREHEAT_BUNDLED = "preheat_bundled"
    PREHEAT_URGENT = "preheat_urgent"
    PIGGYBACK = "piggyback"
    ANTI_SHORT_CYCLE_SINK = "anti_short_cycle_sink"
    FLOOR_PIGGYBACK = "floor_piggyback"
    FROST_GUARD = "frost_guard"
    STALE_LOCKOUT = "stale_lockout"
    WAITING_FOR_PRIMARY = "waiting_for_primary"
    DEFERRED_NO_SINK = "deferred_no_sink"


class OfficeMode(StrEnum):
    """Four states of the hybrid attic office controller."""

    OFF = "off"
    AC_PREHEAT = "ac_preheat"
    AC_MAINTAIN = "ac_maintain"
    FLOOR_PIGGYBACK = "floor_piggyback"


class PrimaryActivity(StrEnum):
    """Live activity of the primary heat-pump circuit."""

    IDLE = "idle"
    COOLDOWN = "cooldown"
    WAITING_VALVES = "waiting_valves"
    CV_START_KICK = "cv_start_kick"
    CV_HEATING = "cv_heating"
    DHW = "dhw"
    DEFROST_HOLD = "defrost_hold"
    COOLING_PASSTHROUGH = "cooling_passthrough"
    SAFE_HOLD = "safe_hold"


class SecondaryActivity(StrEnum):
    """Live activity of the secondary EC-pump and floor-valve circuit."""

    IDLE = "idle"
    PREOPENING = "preopening"
    CV_FLOW = "cv_flow"
    BUFFER_HARVEST = "buffer_harvest"
    DRAINING = "draining"
    SUMMER_EXERCISE = "summer_exercise"
    HOLD = "hold"


class SetpointSource(StrEnum):
    """Origin of an active zone target temperature."""

    SCHEDULE_ACTIVE = "schedule_active"
    SCHEDULE_INACTIVE = "schedule_inactive"
    FIXED_COMFORT = "fixed_comfort"
    GUESTS = "guests"
    OVERRIDE = "override"
    BOOST = "boost"
    AWAY = "away"


@dataclass(frozen=True, slots=True)
class GlobalStop:
    """Zone heating suppressed by a building-wide stop (summer or cooling)."""

    reason: ReasonCode


@dataclass(frozen=True, slots=True)
class SensorLockout:
    """Zone heating locked out by a stale thermometer or offline manifold."""

    reason: ReasonCode


@dataclass(frozen=True)
class ManualOff:
    """Zone manually switched off until local 23:00 (no frost guard applied)."""

    # Explicit empty slots avoids CPython 3.12 gh-105936 TypeError on setattr/delattr.
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class ActiveTarget:
    """Resolved active temperature target and preheat metadata for a zone."""

    t_set_c: float
    t_comfort_day_c: float
    source: SetpointSource
    reason: ReasonCode
    flex_margin_c: float = 0.0
    preheat_urgent: bool = False
    preheat_bundled_window: bool = False
    override_until_utc: int | None = None

    @property
    def is_boost(self) -> bool:
        """True when this target originates from a manual boost override."""
        return self.source is SetpointSource.BOOST

    @property
    def is_override(self) -> bool:
        """True when this target originates from a manual temperature override."""
        return self.source is SetpointSource.OVERRIDE


ZoneDemand = GlobalStop | SensorLockout | ManualOff | ActiveTarget


@dataclass(frozen=True, slots=True)
class ManualTempOverride:
    """Manual room temperature override expiring at local 23:00."""

    zone_key: ZoneKey
    target_temp_c: float
    set_at_utc: int
    expires_at_utc: int
    kind: Literal["temp"] = field(default="temp", init=False)


@dataclass(frozen=True, slots=True)
class BoostOverride:
    """Manual comfort boost override expiring at local 23:00."""

    zone_key: ZoneKey
    target_temp_c: float
    set_at_utc: int
    expires_at_utc: int
    kind: Literal["boost"] = field(default="boost", init=False)


@dataclass(frozen=True, slots=True)
class ManualOffOverride:
    """Manual `HVACMode.OFF` override expiring at local 23:00."""

    zone_key: ZoneKey
    set_at_utc: int
    expires_at_utc: int
    kind: Literal["off"] = field(default="off", init=False)


ZoneOverride = ManualTempOverride | BoostOverride | ManualOffOverride


@dataclass(frozen=True, slots=True)
class TimeBlock:
    """Half-open local time interval `[start_min, end_min)` in minutes."""

    start_min: int
    end_min: int


@dataclass(frozen=True, slots=True)
class WeeklySchedule:
    """Typed weekly schedule keyed by ISO weekday (`0=Mon .. 6=Sun`)."""

    days: Mapping[int, tuple[TimeBlock, ...]] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """True when no weekday contains any time block."""
        return not any(self.days.values())

    def is_active_at(self, weekday: int, minute_of_day: int) -> bool:
        """True when `minute_of_day` falls inside a block on `weekday`."""
        return any(
            b.start_min <= minute_of_day < b.end_min for b in self.days.get(weekday, ())
        )


@dataclass(frozen=True, slots=True)
class WeatherAnchor:
    """Typed hourly weather forecast anchor (SI units: °C, m/s, %, 0..1)."""

    ts_utc: int
    t_out_c: float
    v_wind_ms: float
    rh_pct: float | None
    rh_source: RhSource
    cloud_cover_frac: float
    condition: str = ""


@dataclass(frozen=True, slots=True)
class HeatingBlock:
    """Contiguous space-heating block `[start_slot, end_slot)` at `t_sup_c`."""

    start_slot: int
    end_slot: int
    t_sup_c: int

    @property
    def n_slots(self) -> int:
        """Number of 15-minute slots in the block."""
        return max(0, self.end_slot - self.start_slot)


@dataclass(frozen=True, slots=True)
class ScheduledBlock:
    """Contiguous scheduled window shared by `DhwPlan` and `LegionellaPlan`."""

    start_slot: int
    end_slot: int
    start_utc: int
    end_utc: int

    @property
    def n_slots(self) -> int:
        """Number of 15-minute slots in the scheduled window."""
        return max(0, self.end_slot - self.start_slot)


@dataclass(frozen=True, slots=True)
class EffectiveModeSnapshot:
    """Single source of truth for configured vs. effective operating mode."""

    configured_mode: SystemMode
    effective_mode: SystemMode
    cooling_active: bool
    manual_summer_lock: bool
    reason: ReasonCode


@dataclass(frozen=True, slots=True)
class KpiDayRecord:
    """Typed single-day accumulator for EPEX price, starts, and comfort KPIs."""

    day_local: str = ""
    epex_weighted_num: float = 0.0
    epex_weighted_den: float = 0.0
    epex_price_sum_ct: float = 0.0
    epex_price_count: int = 0
    starts_today: int = 0
    comfort_hits_by_zone: Mapping[ZoneKey, int] = field(default_factory=dict)
    comfort_total_by_zone: Mapping[ZoneKey, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class KpiState:
    """Persistent typed KPI state (today + rolling 7-day history)."""

    today: KpiDayRecord = field(default_factory=KpiDayRecord)
    history_7d: tuple[KpiDayRecord, ...] = ()
    last_valid_epex_weighted_ct_kwh: float | None = None
    last_ops_counter: int | None = None
    last_epex_quarter_utc: int | None = None
    last_comfort_quarter_utc: int | None = None


@dataclass(frozen=True, slots=True)
class KpiSnapshot:
    """Immutable UI/sensor readout for the three control success KPIs."""

    day_local: str
    epex_weighted_ct_kwh: float | None
    epex_day_avg_ct_kwh: float | None
    epex_delta_ct_kwh: float | None
    epex_savings_pct: float | None
    epex_weighted_7d_ct_kwh: float | None
    epex_day_avg_7d_ct_kwh: float | None
    epex_savings_7d_pct: float | None
    starts_today: int
    starts_7d_avg: float | None
    comfort_active_pct: float | None
    comfort_wk_pct: float | None
    comfort_active_7d_pct: float | None
    comfort_wk_7d_pct: float | None
    comfort_measured_quarters: int
    comfort_per_zone_pct: Mapping[ZoneKey, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ForecastSlot:
    """Single 15-minute UTC slot in the exogenous planning horizon."""

    ts_utc: int
    p_kaal_eur_kwh: float
    t_out_c: float
    v_wind_ms: float
    rh_out_pct: float
    rh_source: RhSource
    p_pv_forecast_w: float
    solar_source: SolarSource
    cloud_cover_frac: float
    price_source: PriceSource = "epex_settled"


@dataclass(frozen=True, slots=True)
class ForecastCacheSnapshot:
    """Persistent raw forecast cache keyed by UTC epoch seconds."""

    epex_prices_eur_kwh: Mapping[int, float] = field(default_factory=dict)
    epex_resolution: PriceResolution = "quarter"
    epex_fetched_utc: int | None = None
    price_forecast_eur_kwh: Mapping[int, float] = field(default_factory=dict)
    price_forecast_fetched_utc: int | None = None
    price_forecast_rate_limit_reset_utc: int | None = None
    weather_anchors: tuple[WeatherAnchor, ...] = ()
    weather_fetched_utc: int | None = None
    solar_wh_by_ts: Mapping[int, float] = field(default_factory=dict)
    solar_period_s: int = 3600
    solar_fetched_utc: int | None = None
    schedules_by_entity: Mapping[str, WeeklySchedule] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serializes the forecast cache to JSON-safe primitives."""
        payload: dict[str, Any] = primitives.to_jsonable(self)
        return payload


@dataclass(frozen=True, slots=True)
class HorizonForecast:
    """Aligned 15-minute UTC exogenous planning horizon."""

    t0_utc: int
    slots: tuple[ForecastSlot, ...]
    quality: ForecastQuality
    epex_resolution: PriceResolution
    covers_tomorrow: bool
    has_live_epex_prices: bool
    epex_settled_slots: int = 0
    price_forecast_slots: int = 0


@dataclass(frozen=True, slots=True)
class ZoneProfile:
    """User-configurable comfort and schedule profile for one canonical zone."""

    zone_key: ZoneKey
    comfort_temp_c: float
    inactive_temp_c: float
    away_temp_c: float
    schedule_entity_id: str | None = None
    use_workday: bool = False
    flex_margin_c: float = 0.0
    guests_temp_c: float = 19.5
    preheat_rate_c_per_h: float = 0.45
    preheat_dead_time_min: int = 30
    weekly_schedule: WeeklySchedule = field(default_factory=WeeklySchedule)

    @property
    def has_schedule(self) -> bool:
        """True when a schedule entity or inline weekly schedule is set."""
        return self.schedule_entity_id is not None or not self.weekly_schedule.is_empty


_DEFAULT_SCHEDULES: Mapping[ZoneKey, tuple[str, bool]] = {
    ZoneKey.WK: ("schedule.woonkamer", False),
    ZoneKey.WERKKAMER_1E: ("schedule.werkkamer_1e_werktijden", True),
    ZoneKey.KANTOOR: ("schedule.kantoor_werktijden", True),
}


def default_zone_profiles() -> dict[ZoneKey, ZoneProfile]:
    """Builds Day-1 `ZoneProfile` defaults directly from `ZONE_REGISTRY`."""
    profiles: dict[ZoneKey, ZoneProfile] = {}
    for zk in CANONICAL_ZONE_KEYS:
        spec = ZONE_REGISTRY[zk]
        sched_id, use_wd = _DEFAULT_SCHEDULES.get(zk, (None, False))
        profiles[zk] = ZoneProfile(
            zone_key=zk,
            comfort_temp_c=spec.default_comfort_c,
            inactive_temp_c=spec.default_inactive_c,
            away_temp_c=spec.default_away_c,
            schedule_entity_id=sched_id,
            use_workday=use_wd,
            flex_margin_c=spec.default_flex_margin_c,
            guests_temp_c=20.0 if zk is ZoneKey.BADKAMER_BOVEN else 19.5,
        )
    return profiles


@dataclass(frozen=True, slots=True)
class ZoneLiveState:
    """Live per-room telemetry snapshot at planning or execution time."""

    zone_key: ZoneKey
    t_air_c: float | None
    sensor_stale: bool
    manifold_offline: bool
    valve_open: bool
    hvac_off: bool = False


@dataclass(frozen=True, slots=True)
class WkHorizonSchedule:
    """Projected 15-minute living-room setpoint and warm-anchor horizon."""

    t_set_c: tuple[float, ...]
    # Anchors the warm-brake/ceiling to daytime comfort so overnight setback
    # and away periods still permit clean pre-charging.
    t_warm_anchor_c: tuple[float, ...]
    t_comfort_day_c: float
    wk_boost_active: bool = False
    wk_heating_blocked: tuple[bool, ...] = ()
    enable_terminal_value: bool = True


@dataclass(frozen=True, slots=True)
class UserPlannerOptions:
    """User-configurable planner/control options (excludes runtime SSOT entities)."""

    optimization_goal: OptimizationGoal = OptimizationGoal.EPEX
    solo_upper_deficit_c: float = 0.6
    summer_enter_72h_c: float = 16.0
    summer_exit_72h_c: float = 14.0
    summer_exit_wk_deficit_c: float = 0.8
    eeprom_min_interval_s: int = 900
    eeprom_daily_cap: int = 40
    dhw_base_target_c: float = 52.0
    dhw_guest_target_c: float = 56.0
    legionella_cutoff_c: float = 62.0
    watchdog_fallback_t_sup_c: int = 27
    t_sup_min_c: int = 24
    t_sup_max_c: int = 34
    max_surface_temp_c: float = 27.0
    min_run_s: int = 3600
    min_off_s: int = 1200
    zone_profiles: Mapping[ZoneKey, ZoneProfile] = field(
        default_factory=default_zone_profiles
    )

    def zone_flex_margin_c(self, zone_key: ZoneKey) -> float:
        """Returns non-negative buffer flex margin [°C] for `zone_key`."""
        profile = self.zone_profiles.get(zone_key)
        if profile is not None:
            return max(0.0, float(profile.flex_margin_c))
        return float(ZONE_REGISTRY[zone_key].default_flex_margin_c)

    def to_dict(self) -> dict[str, Any]:
        """Serializes options to JSON-safe primitives."""
        payload: dict[str, Any] = primitives.to_jsonable(self)
        return payload


@dataclass(frozen=True, slots=True)
class PlanRequest:
    """Complete typed input for `block_search.plan_blocks`."""

    horizon: HorizonForecast
    exog_wk: tuple[contracts.ExogenousStepInput, ...]
    wk_schedule: WkHorizonSchedule
    mode: EffectiveModeSnapshot
    comfort_value_ct_per_c2h: float
    options: UserPlannerOptions
    t_buf_top_cal_c: float | None = None
    remaining_min_run_slots: int = 0
    remaining_min_off_slots: int = 0
    dhw_reserved_slots: frozenset[int] = frozenset()
    previous_plan: DayPlan | None = None
    bypass_hysteresis: bool = False
    active_cv_t_sup_c: int | None = None


@dataclass(frozen=True, slots=True)
class ObjectiveBreakdown:
    """Decomposed additive objective costs [eurocent] for one candidate plan."""

    total_ct: float
    energy_ct: float
    cold_ct: float
    warm_ct: float
    switch_ct: float
    # Positive stored thermal value, subtracted from `total_ct`.
    terminal_value_ct: float
    lambda_term_ct_kwh_th: float
    emergency_violation_deg_h: float = 0.0
    feasible: bool = True
    infeasible_reason: ReasonCode | None = None


@dataclass(frozen=True, slots=True)
class BatteryChargeTelemetry:
    """BetonBatterij slab thermal storage readout on the usable comfort band."""

    soc_pct: float
    usable_kwh: float
    max_usable_kwh: float
    t_floor_now_c: float
    t_floor_empty_eff_c: float
    t_floor_max_eff_c: float
    t_floor_max_pvc_c: float
    gamma_surf_wk: float
    coast_hours: float
    coast_horizon_capped: bool
    peak_coast_t_air_c: float


@dataclass(frozen=True, slots=True)
class PlanSlot:
    """Single 15-minute UTC planning slot inside an immutable `DayPlan`."""

    ts_utc: int
    wp_active: bool
    t_sup_c: int | None
    buffer_harvest_active: bool
    dhw_reserved: bool
    p_kaal_eur_kwh: float
    predicted_cop_cv: float
    predicted_t_air_c: float
    predicted_t_floor_c: float
    predicted_t_surface_c: float
    predicted_t_buf_c: float
    q_fh_wk_w: float
    e_th_wp_kwh: float
    e_el_total_kwh: float
    slot_cost_ct: float
    eff_heat_ct_kwh: float = 0.0
    legionella_planned: bool = False


@dataclass(frozen=True, slots=True)
class DayPlan:
    """Immutable 15-minute space-heating plan for the living-room battery."""

    created_ts_utc: int
    mode: EffectiveModeSnapshot
    param_epoch: int
    hysteresis_kept_previous: bool
    candidates_evaluated: int
    compute_time_ms: float
    objective: ObjectiveBreakdown
    blocks: tuple[HeatingBlock, ...]
    slots: tuple[PlanSlot, ...]
    eff_heat_now_ct_kwh: float = 0.0
    best_block_eff_heat_ct_kwh: float | None = None
    best_block_start_utc: int | None = None
    has_live_epex_prices: bool = True

    @property
    def current_slot(self) -> PlanSlot | None:
        """Returns the active slot `k = 0`, or `None` if empty."""
        return self.slots[0] if self.slots else None


@dataclass(frozen=True, slots=True)
class DhwLiveState:
    """Live telemetry of the 300 L DHW boiler, 3-way valve, and Sonoff."""

    t_top_c: float | None
    t_bot_c: float | None
    t_ntc_c: float | None
    top_fresh: bool
    ntc_fresh: bool
    threeway_valve: Literal["Room", "Tank", "unknown"]
    heishamon_dhw_target_c: float | None
    sonoff_heater_on: bool | None
    wp_internal_heater_on: bool
    sonoff_power_w: float | None = None


@dataclass(frozen=True, slots=True)
class DhwPlan:
    """Immutable daily heat-pump DHW plan."""

    action: DhwActionKind
    reason: ReasonCode
    target_temp_c: float
    guest_mode_active: bool
    block: ScheduledBlock | None = None
    pending_target_write_c: float | None = None
    estimated_start_temp_c: float | None = None
    estimated_energy_th_kwh: float = 0.0
    estimated_cop: float = 0.0
    estimated_cost_eur: float = 0.0
    deadline_utc: int | None = None
    max_interval_forced: bool = False


@dataclass(frozen=True, slots=True)
class LegionellaPlan:
    """Immutable weekly external-element legionella plan (60-62 °C)."""

    action: LegionellaActionKind
    reason: ReasonCode
    block: ScheduledBlock | None = None
    cutoff_temp_c: float = 62.0
    estimated_start_temp_c: float | None = None
    estimated_energy_el_kwh: float = 0.0
    estimated_cost_eur: float = 0.0
    last_60c_utc: int | None = None
    due_deadline_utc: int | None = None
    requires_wp_preheat_first: bool = False


@dataclass(frozen=True, slots=True)
class ZoneIntent:
    """Definitive per-zone valve and thermostat display intent."""

    zone_key: ZoneKey
    kind: ValveIntentKind
    valve_open: bool
    # HA UI target vs. effective arbiter target (e.g. sink or preheat lift).
    t_set_display_c: float | None
    t_set_internal_c: float | None
    reason: ReasonCode
    override_active: bool = False
    override_until_utc: int | None = None
    flex_margin_c: float | None = None

    @property
    def hvac_action(self) -> HvacActionLiteral:
        """Derived HA climate `HVACAction` consistent with `kind` and valve."""
        if not self.valve_open:
            off_reasons = (
                ReasonCode.MANUAL_OFF,
                ReasonCode.SUMMER,
                ReasonCode.WP_COOLING,
            )
            return "off" if self.reason in off_reasons else "idle"
        preheat_kinds = (
            ValveIntentKind.PREHEAT_EPEX,
            ValveIntentKind.PREHEAT_BUNDLED,
            ValveIntentKind.PREHEAT_URGENT,
        )
        return "preheating" if self.kind in preheat_kinds else "heating"


@dataclass(frozen=True, slots=True)
class OfficeAcIntent:
    """Definitive control intent for the attic split-AC (`OfficeMode` 4 states)."""

    mode: OfficeMode
    hvac_mode: Literal["heat", "off"]
    target_temp_c: float | None
    fan_mode: FanModeLiteral
    swing_mode: str = "lowest"
    request_floor_valve: bool = False
    send_command: bool = True
    override_respected: bool = False
    reason: ReasonCode = ReasonCode.ON_TARGET
    preheat_hold: bool = False


@dataclass(frozen=True, slots=True)
class ControlIntent:
    """Hardware-independent intent from Planning to Execution (Room XOR Tank)."""

    generated_utc: int
    mode: EffectiveModeSnapshot
    cv_run_requested: bool
    t_sup_target_c: int | None
    dhw_run_requested: bool
    dhw_force_pulse: bool
    dhw_target_temp_c: int | None
    legionella_heater_requested: bool
    buffer_harvesting_allowed: bool
    summer_exercise_requested: bool
    zone_intents: Mapping[ZoneKey, ZoneIntent]
    office_ac_intent: OfficeAcIntent
    clear_ac_override: bool = False

    def __post_init__(self) -> None:
        """Enforces strict `Room XOR Tank` invariant at construction time."""
        if self.cv_run_requested and self.dhw_run_requested:
            raise ValueError("ControlIntent violates Room XOR Tank invariant")


@dataclass(frozen=True, slots=True)
class ExecutionTelemetry:
    """Live 1-minute hardware telemetry snapshot for the execution layer."""

    ts_utc: int
    heishamon_online: bool
    wp_heating_mode: str | None
    wp_compressor_freq_hz: float | None
    wp_outlet_temp_c: float | None
    wp_inlet_temp_c: float | None
    wp_heatpump_on: bool | None
    wp_z1_target_temp_c: int | None
    wp_operating_mode: str | None
    wp_defrosting: bool
    wp_cooling_active: bool
    t_buf_top_raw_c: float | None
    t_buf_bot_raw_c: float | None
    dhw: DhwLiveState
    ec_pump_on: bool | None
    valve_open_by_zone: Mapping[ZoneKey, bool]
    offline_manifolds: frozenset[ManifoldNodeId]
    t_air_by_zone: Mapping[ZoneKey, float | None]
    t_surface_wk_c: float | None
    t_floor_wk_c: float | None
    t_floor_kt_c: float | None
    t_floor_proxies_c: Mapping[str, float]
    ac_hvac_mode: str | None
    ac_target_temp_c: float | None
    ac_fan_mode: str | None
    ac_swing_mode: str | None
    ac_defrosting: bool = False


@dataclass(frozen=True, slots=True)
class MhiAcCommand:
    """Actuator command for the attic split-AC."""

    hvac_mode: Literal["off", "heat"]
    target_temp_c: float | None = None
    fan_mode: FanModeLiteral | None = None
    swing_mode: str | None = None


@dataclass(frozen=True, slots=True)
class DesiredActuatorState:
    """Target actuator state read by execution guards and status formatters."""

    wp_z1_target_c: int | None
    ec_pump_on: bool
    sonoff_heater_on: bool


@dataclass(frozen=True, slots=True)
class ActuatorStepPlan:
    """Idempotent output of a single 1-minute execution tick."""

    primary_activity: PrimaryActivity
    secondary_activity: SecondaryActivity
    desired: DesiredActuatorState
    # `None` on any `*_cmd` field means no-op (skip service dispatch);
    # `valve_cmds` is a sparse diff map of zones that must change state.
    wp_heatpump_cmd: bool | None = None
    wp_z1_target_cmd: int | None = None
    wp_operating_mode_cmd: WpOperatingModeCommand | None = None
    wp_force_dhw_cmd: bool = False
    wp_dhw_target_cmd: int | None = None
    ec_pump_cmd: bool | None = None
    valve_cmds: Mapping[ZoneKey, bool] = field(default_factory=dict)
    harvest_zones: tuple[ZoneKey, ...] = ()
    sonoff_cmd: bool | None = None
    mhi_ac_cmd: MhiAcCommand | None = None
    follow_up_delay_s: float | None = None
    eeprom_writes_24h: int = 0
    eeprom_cap_hit: bool = False
    eeprom_blocked_demand: bool = False
    eeprom_warning: bool = False
    heating_mode_mismatch: bool = False
    reasons: tuple[ReasonCode, ...] = ()


class DispatchOutcome(StrEnum):
    """Per-command physical HA service dispatch outcome."""

    NOT_ATTEMPTED = "not_attempted"
    SUCCEEDED = "succeeded"
    FAILED_CLEAN = "failed_clean"
    UNCERTAIN = "uncertain"


@dataclass(slots=True)
class DispatchReport:
    """Mutable per-tick dispatch outcome ledger populated live by `ActuatorAdapter`."""

    mhi_ac: DispatchOutcome = DispatchOutcome.NOT_ATTEMPTED
    wp_heatpump: DispatchOutcome = DispatchOutcome.NOT_ATTEMPTED
    wp_operating_mode: DispatchOutcome = DispatchOutcome.NOT_ATTEMPTED
    wp_z1_target: DispatchOutcome = DispatchOutcome.NOT_ATTEMPTED
    wp_dhw_target: DispatchOutcome = DispatchOutcome.NOT_ATTEMPTED
    sonoff: DispatchOutcome = DispatchOutcome.NOT_ATTEMPTED
    failed_steps: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class ModeState:
    """Persisted top-level mode, comfort value, guests, and vacation anchors."""

    system_mode: SystemMode = SystemMode.SLIM
    previous_non_away_mode: SystemMode = SystemMode.SLIM
    manual_summer_lock: bool = False
    manual_summer_exit_utc: int | None = None
    comfort_value_ct_per_c2h: float = 25.0
    away_started_utc: int | None = None
    vacation_return_utc: int | None = None
    guests_active: bool = False
    guests_until_utc: int | None = None
    t_out_72h_ring: tuple[tuple[int, float], ...] = ()


@dataclass(frozen=True, slots=True)
class OverrideState:
    """Persisted room overrides and attic hybrid-office state."""

    zone_overrides: tuple[ZoneOverride, ...] = ()
    mhi_override_until_utc: int | None = None
    mhi_last_sent_cmd: MhiAcCommand | None = None
    hybrid_last_fan_mode: FanModeLiteral | None = None


@dataclass(frozen=True, slots=True)
class DhwRuntimeState:
    """Persisted DHW target backup, completion anchors, and Sonoff ownership."""

    saved_dhw_target_c: float | None = None
    last_dhw_completed_utc: int | None = None
    last_legionella_60c_utc: int | None = None
    legionella_owned_by_bb: bool = False
    legionella_above_60c_s: int = 0
    legionella_session_latched: bool = False
    dhw_hot_streak_s: int = 0


@dataclass(frozen=True, slots=True)
class ExecutionPersistenceState:
    """Persisted 1-minute execution anchors and rolling 24-hour EEPROM write log."""

    wp_currently_running: bool = False
    run_started_utc: int | None = None
    run_stopped_utc: int | None = None
    harvest_started_utc: int | None = None
    harvest_stopped_utc: int | None = None
    defrost_ended_utc: int | None = None
    last_z1_write_utc: int | None = None
    last_z1_target_c: int | None = None
    last_summer_exercise_utc: int | None = None
    eeprom_write_timestamps_24h: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class RuntimePersistenceState:
    """Atomic runtime store contract (`active_control=False` fail-safe + 6 sub-states).

    Persists `active_control` alongside `mode`, `overrides`, `dhw`,
    `execution`, `forecast_cache`, and `kpi` in `betonbatterij.runtime_state`.
    """

    active_control: bool = False
    mode: ModeState = field(default_factory=ModeState)
    overrides: OverrideState = field(default_factory=OverrideState)
    dhw: DhwRuntimeState = field(default_factory=DhwRuntimeState)
    execution: ExecutionPersistenceState = field(
        default_factory=ExecutionPersistenceState
    )
    forecast_cache: ForecastCacheSnapshot | None = None
    kpi: KpiState = field(default_factory=KpiState)

    def to_dict(self) -> dict[str, Any]:
        """Serializes runtime state to `allow_nan=False`-safe JSON."""
        payload: dict[str, Any] = primitives.to_jsonable(self)
        return payload


AC_PREHEAT_SIM_DT_S: float = 300.0
AC_PREHEAT_MARGIN_MIN: int = 10
AC_PREHEAT_MIN_LEAD_MIN: int = 15
AC_PREHEAT_MAX_LEAD_MIN: int = 60


def estimate_office_ac_preheat_lead_time_min(
    *,
    twin: contracts.ThermalTwinProtocol,
    t_air_c: float,
    target_temp_c: float,
    exog_kt: Sequence[contracts.ExogenousStepInput],
    p_el_ac_w: float = primitives.AC_PREHEAT_POWER_W,
    max_surface_temp_c: float = 27.0,
    dt_s: float = AC_PREHEAT_SIM_DT_S,
) -> int:
    """Estimates attic split-AC preheat lead time [min] using the thermal twin.

    Expands the first `ceil(60 / 15) = 4` 15-minute slots of `exog_kt` to
    `dt_s` substeps (default 5 min), simulates AC-only preheat via
    `twin.estimate_preheat_lead_time("kantoor", ..., q_fh_max_w=0.0)`, adds
    `AC_PREHEAT_MARGIN_MIN` (10 min), and rounds up to a 15-minute boundary
    clamped to `[15, 60] min`.

    Raises:
        ValueError: If `dt_s <= 0.0`, or if preheat is needed
            (`t_air_c < target_temp_c`) with an empty `exog_kt`.
    """
    if not primitives.is_finite_float(dt_s) or float(dt_s) <= 0.0:
        raise ValueError("dt_s must be positive")
    if float(t_air_c) >= float(target_temp_c):
        return 0
    if not exog_kt:
        raise ValueError("exog_kt must not be empty")
    substeps_per_slot = max(1, round(float(DT_PLAN_S) / float(dt_s)))
    max_plan_slots = max(
        1, math.ceil((AC_PREHEAT_MAX_LEAD_MIN * 60.0) / float(DT_PLAN_S))
    )
    sim_exog = [
        slot for slot in exog_kt[:max_plan_slots] for _ in range(substeps_per_slot)
    ]
    preheat_estimate = twin.estimate_preheat_lead_time(
        zone="kantoor",
        target_temp_c=float(target_temp_c),
        exog_forecast=sim_exog,
        q_fh_max_w=0.0,
        p_el_ac_w=float(p_el_ac_w),
        max_surface_temp_c=float(max_surface_temp_c),
        dt_s=float(dt_s),
    )
    if not preheat_estimate.reachable:
        return AC_PREHEAT_MAX_LEAD_MIN
    raw_lead_min = int(preheat_estimate.lead_time_min) + AC_PREHEAT_MARGIN_MIN
    aligned_lead_min = ((raw_lead_min + 14) // 15) * 15
    return max(
        AC_PREHEAT_MIN_LEAD_MIN,
        min(AC_PREHEAT_MAX_LEAD_MIN, aligned_lead_min),
    )
