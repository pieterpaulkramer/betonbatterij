"""Nine-zone waterside valve arbiter, bundling, and 3-step Sink-Gate.

Runs strictly BEFORE `hybrid_office.evaluate_hybrid_office` and decides
exclusively waterside valves and heat-pump CV demand (never mutates
`OfficeAcIntent`). Pure Python (`"requirements": []`) with zero HA, NumPy,
SciPy, `engine`, `priors`, or NL UI-string dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from .. import (
    contracts,
    primitives,
    zones,
)
from ..control_contracts import (
    ActiveTarget,
    GlobalStop,
    ManualOff,
    ReasonCode,
    SensorLockout,
    SetpointSource,
    SystemMode,
    UserPlannerOptions,
    ValveIntentKind,
    ZoneDemand,
    ZoneIntent,
    ZoneLiveState,
)

PIGGYBACK_HYST_C: float = primitives.PIGGYBACK_HYST_C
BATHROOM_BONUS_HYST_C: float = 0.20
EMERGENCY_MIN_AIR_C: float = primitives.EMERGENCY_MIN_AIR_C
WK_ANTI_PENDEL_AIR_CEILING_C: float = 1.30
WK_ANTI_PENDEL_SURF_MARGIN_C: float = 0.40
ANTI_PENDEL_T_SUP_MIN_C: int = 26
ANTI_PENDEL_T_SUP_MAX_C: int = 30
DEFAULT_V_PRIM_L_MIN: float = 15.0

_WK_DIRECT_REASONS = frozenset(
    {
        ReasonCode.BOOST_ACTIVE,
        ReasonCode.MANUAL_OVERRIDE,
        ReasonCode.VACATION_PREHEAT,
        ReasonCode.AWAY,
    }
)


class _SoloBucket(Enum):
    """Typed classification bucket for solo upper-floor demand arbitration."""

    URGENT = "urgent"
    OFFICE = "office"
    WAITING = "waiting"


@dataclass(frozen=True, slots=True)
class _ClassifiedSoloZone:
    """Single active zone's solo-arbitration bucket, intent, and frost flag."""

    bucket: _SoloBucket
    intent: ZoneIntent
    is_frost: bool = False


@dataclass(frozen=True, slots=True)
class ArbitrationResult:
    """Definitive 9-zone waterside valve arbitration and Sink-Gate outcome."""

    zone_intents: Mapping[zones.ZoneKey, ZoneIntent]
    forced_wp_run: bool
    forced_t_sup_c: int | None
    cv_active_for_zones: bool
    estimated_sink_w: float


def solo_active_zones_from_result(
    result: ArbitrationResult,
) -> dict[zones.ZoneKey, bool]:
    """Extracts zones actively driving a solo upper-floor run for next-tick hysteresis.

    Planned-CV piggybacking, `BATHROOM_BONUS`, `ANTI_SHORT_CYCLE_SINK`, and
    `FLOOR_PIGGYBACK` return `False` so helper or piggybacking zones cannot
    carry over into solo or frost-guard hysteresis.
    """
    if not result.forced_wp_run:
        return {zone_key: False for zone_key in zones.CANONICAL_ZONE_KEYS}
    helper_kinds = (
        ValveIntentKind.BATHROOM_BONUS,
        ValveIntentKind.ANTI_SHORT_CYCLE_SINK,
        ValveIntentKind.FLOOR_PIGGYBACK,
    )
    solo_flags: dict[zones.ZoneKey, bool] = {}
    for zone_key in zones.CANONICAL_ZONE_KEYS:
        zone_intent = result.zone_intents.get(zone_key)
        solo_flags[zone_key] = bool(
            zone_intent is not None
            and zone_intent.valve_open
            and zone_intent.kind not in helper_kinds
        )
    return solo_flags


def _build_zone_intent(
    zone_key: zones.ZoneKey,
    kind: ValveIntentKind,
    *,
    valve_open: bool,
    display_target_c: float | None,
    internal_target_c: float | None,
    reason: ReasonCode,
    zone_demand: ActiveTarget | None = None,
) -> ZoneIntent:
    """Builds a `ZoneIntent`, forwarding `ActiveTarget` override metadata."""
    if zone_demand is not None:
        override_active = bool(zone_demand.is_override or zone_demand.is_boost)
        override_until_utc = zone_demand.override_until_utc
    else:
        override_active = False
        override_until_utc = None
    return ZoneIntent(
        zone_key=zone_key,
        kind=kind,
        valve_open=valve_open,
        t_set_display_c=display_target_c,
        t_set_internal_c=internal_target_c,
        reason=reason,
        override_active=override_active,
        override_until_utc=override_until_utc,
    )


def _build_closed_intent(
    zone_key: zones.ZoneKey,
    zone_demand: ActiveTarget,
    kind: ValveIntentKind = ValveIntentKind.OFF,
    reason: ReasonCode = ReasonCode.ON_TARGET,
    internal_target_c: float | None = None,
) -> ZoneIntent:
    """Builds a closed `ZoneIntent` for an `ActiveTarget` zone."""
    resolved_internal_c = (
        zone_demand.t_set_c if internal_target_c is None else internal_target_c
    )
    return _build_zone_intent(
        zone_key,
        kind,
        valve_open=False,
        display_target_c=zone_demand.t_set_c,
        internal_target_c=resolved_internal_c,
        reason=reason,
        zone_demand=zone_demand,
    )


def _schmitt_active(
    air_temp_c: float,
    turn_on_c: float,
    *,
    was_active: bool,
    turn_off_c: float,
) -> bool:
    """Schmitt comparator: activates below `turn_on_c`, holds below `turn_off_c`."""
    return air_temp_c < turn_on_c or (was_active and air_temp_c < turn_off_c)


def _piggyback_reason(
    zone_demand: ActiveTarget,
    air_temp_c: float,
) -> ReasonCode:
    """Selects reason code for standard upper-floor piggyback heating."""
    if zone_demand.is_boost:
        return ReasonCode.BOOST_ACTIVE
    if zone_demand.source is SetpointSource.VACATION_PREHEAT:
        return ReasonCode.VACATION_PREHEAT
    if air_temp_c < EMERGENCY_MIN_AIR_C:
        return ReasonCode.FROST_GUARD
    return ReasonCode.UPPER_PIGGYBACK


def _bathroom_bonus_intent(
    zone_key: zones.ZoneKey,
    zone_demand: ActiveTarget,
    air_temp_c: float,
    *,
    was_open: bool,
    options: UserPlannerOptions,
) -> ZoneIntent | None:
    """Returns `BATHROOM_BONUS` intent when allowed and inside Schmitt band."""
    if not zone_demand.bathroom_bonus_allowed:
        return None
    zone_profile = options.zone_profiles.get(zone_key)
    if zone_profile is not None:
        raw_bonus_delta_c = zone_profile.bathroom_bonus_delta_c
    else:
        raw_bonus_delta_c = options.bathroom_bonus_delta_c
    bonus_delta_c = max(0.0, float(raw_bonus_delta_c))
    bonus_off_c = zone_demand.t_set_c + bonus_delta_c
    bonus_on_c = zone_demand.t_set_c + max(0.0, bonus_delta_c - BATHROOM_BONUS_HYST_C)
    if not _schmitt_active(
        air_temp_c, bonus_on_c, was_active=was_open, turn_off_c=bonus_off_c
    ):
        return None
    return _build_zone_intent(
        zone_key,
        ValveIntentKind.BATHROOM_BONUS,
        valve_open=True,
        display_target_c=zone_demand.t_set_c,
        internal_target_c=bonus_off_c,
        reason=ReasonCode.BATHROOM_BONUS,
        zone_demand=zone_demand,
    )


def _eval_sink_w(
    twin: contracts.ThermalTwinProtocol,
    open_zone_intents: Mapping[zones.ZoneKey, ZoneIntent],
    supply_temp_c: float,
) -> float:
    """Evaluates total secondary floor sink capacity [W] at 15 L/min primary."""
    if not open_zone_intents:
        return 0.0
    hydraulic_groups = [zone_key.hydraulic_sink_key for zone_key in open_zone_intents]
    return float(
        twin.estimate_total_sink_capacity_w(
            supply_temp_c,
            hydraulic_groups,
            v_prim_l_min=DEFAULT_V_PRIM_L_MIN,
        )
    )


@dataclass(frozen=True, slots=True)
class _SoloZoneClassification:
    """Classified solo upper-floor demand buckets before Sink-Gate evaluation."""

    urgent_zones: dict[zones.ZoneKey, ZoneIntent]
    waiting_zones: dict[zones.ZoneKey, ZoneIntent]
    office_piggyback_zones: dict[zones.ZoneKey, ZoneIntent]
    frost_override: bool


def _classify_single_solo_zone(
    zone_key: zones.ZoneKey,
    zone_demand: ActiveTarget,
    air_temp_c: float,
    *,
    was_open: bool,
    was_solo_prev: bool,
    options: UserPlannerOptions,
    office_ac_available: bool,
) -> _ClassifiedSoloZone | None:
    """Classifies one active zone into urgent, waiting, or office piggyback."""
    setpoint_c = zone_demand.t_set_c
    preheat_target_c = max(zone_demand.t_set_c, zone_demand.t_comfort_day_c)
    below_emergency_floor = primitives.is_frost_guard_active(
        air_temp_c, was_active=was_solo_prev
    )
    hydronic_frost_allowed = (
        zone_key.archetype is not zones.ZoneArchetype.HYBRIDE_KANTOOR
        or not office_ac_available
    )

    if below_emergency_floor and hydronic_frost_allowed:
        return _ClassifiedSoloZone(
            bucket=_SoloBucket.URGENT,
            intent=_build_zone_intent(
                zone_key,
                ValveIntentKind.FROST_GUARD,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=max(EMERGENCY_MIN_AIR_C, setpoint_c),
                reason=ReasonCode.FROST_GUARD,
                zone_demand=zone_demand,
            ),
            is_frost=True,
        )
    if zone_key is zones.ZoneKey.WK:
        return None
    if zone_key.archetype is zones.ZoneArchetype.HYBRIDE_KANTOOR:
        effective_target_c = (
            preheat_target_c
            if (zone_demand.preheat_urgent or zone_demand.preheat_bundled_window)
            else setpoint_c
        )
        if _schmitt_active(
            air_temp_c,
            effective_target_c,
            was_active=was_open,
            turn_off_c=effective_target_c + PIGGYBACK_HYST_C,
        ):
            return _ClassifiedSoloZone(
                bucket=_SoloBucket.OFFICE,
                intent=_build_zone_intent(
                    zone_key,
                    ValveIntentKind.FLOOR_PIGGYBACK,
                    valve_open=True,
                    display_target_c=setpoint_c,
                    internal_target_c=effective_target_c,
                    reason=ReasonCode.OFFICE_FLOOR_PIGGYBACK,
                    zone_demand=zone_demand,
                ),
            )
        return None
    if zone_demand.is_boost and _schmitt_active(
        air_temp_c,
        setpoint_c,
        was_active=was_solo_prev,
        turn_off_c=setpoint_c + PIGGYBACK_HYST_C,
    ):
        return _ClassifiedSoloZone(
            bucket=_SoloBucket.URGENT,
            intent=_build_zone_intent(
                zone_key,
                ValveIntentKind.PIGGYBACK,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=setpoint_c,
                reason=ReasonCode.BOOST_ACTIVE,
                zone_demand=zone_demand,
            ),
        )
    if zone_demand.preheat_urgent and _schmitt_active(
        air_temp_c,
        preheat_target_c - PIGGYBACK_HYST_C,
        was_active=was_solo_prev,
        turn_off_c=preheat_target_c + PIGGYBACK_HYST_C,
    ):
        return _ClassifiedSoloZone(
            bucket=_SoloBucket.URGENT,
            intent=_build_zone_intent(
                zone_key,
                ValveIntentKind.PREHEAT_URGENT,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=preheat_target_c,
                reason=ReasonCode.SCHEDULE_PREHEAT,
                zone_demand=zone_demand,
            ),
        )
    if (setpoint_c - air_temp_c) > options.solo_upper_deficit_c or (
        was_solo_prev and air_temp_c < setpoint_c
    ):
        return _ClassifiedSoloZone(
            bucket=_SoloBucket.URGENT,
            intent=_build_zone_intent(
                zone_key,
                ValveIntentKind.PIGGYBACK,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=setpoint_c,
                reason=ReasonCode.UPPER_PIGGYBACK,
                zone_demand=zone_demand,
            ),
        )
    if zone_demand.preheat_bundled_window and air_temp_c < preheat_target_c:
        return _ClassifiedSoloZone(
            bucket=_SoloBucket.WAITING,
            intent=_build_zone_intent(
                zone_key,
                ValveIntentKind.PREHEAT_BUNDLED,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=preheat_target_c,
                reason=ReasonCode.SCHEDULE_PREHEAT,
                zone_demand=zone_demand,
            ),
        )
    if air_temp_c < setpoint_c:
        return _ClassifiedSoloZone(
            bucket=_SoloBucket.WAITING,
            intent=_build_zone_intent(
                zone_key,
                ValveIntentKind.PIGGYBACK,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=setpoint_c,
                reason=ReasonCode.UPPER_PIGGYBACK,
                zone_demand=zone_demand,
            ),
        )
    return None


def _classify_solo_zone_demands(
    active_targets: Mapping[zones.ZoneKey, tuple[ActiveTarget, float]],
    was_open_by_zone: Mapping[zones.ZoneKey, bool],
    was_solo_by_zone: Mapping[zones.ZoneKey, bool],
    options: UserPlannerOptions,
    *,
    office_ac_available: bool,
) -> _SoloZoneClassification:
    """Partitions active zones into urgent, waiting, and office piggyback."""
    urgent_zones: dict[zones.ZoneKey, ZoneIntent] = {}
    waiting_zones: dict[zones.ZoneKey, ZoneIntent] = {}
    office_piggyback_zones: dict[zones.ZoneKey, ZoneIntent] = {}
    frost_override = False

    for zone_key, (zone_demand, air_temp_c) in active_targets.items():
        classified = _classify_single_solo_zone(
            zone_key,
            zone_demand,
            air_temp_c,
            was_open=was_open_by_zone[zone_key],
            was_solo_prev=bool(was_solo_by_zone.get(zone_key, False)),
            options=options,
            office_ac_available=office_ac_available,
        )
        if classified is None:
            continue
        if classified.bucket is _SoloBucket.URGENT:
            urgent_zones[zone_key] = classified.intent
        elif classified.bucket is _SoloBucket.OFFICE:
            office_piggyback_zones[zone_key] = classified.intent
        else:
            waiting_zones[zone_key] = classified.intent
        if classified.is_frost:
            frost_override = True

    return _SoloZoneClassification(
        urgent_zones=urgent_zones,
        waiting_zones=waiting_zones,
        office_piggyback_zones=office_piggyback_zones,
        frost_override=frost_override,
    )


def _compute_solo_candidate_supply_temps_c(
    urgent_zones: Mapping[zones.ZoneKey, ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[ActiveTarget, float]],
    wk_snapshot: contracts.ZoneSnapshot,
    kt_snapshot: contracts.ZoneSnapshot,
    floor_proxies: Mapping[str, float],
    options: UserPlannerOptions,
) -> tuple[int, ...]:
    """Computes ascending candidate supply temperatures for the Sink-Gate."""
    urgent_floor_temps_c: list[float] = []
    max_urgent_deficit_c = 0.0
    for zone_key, intent in urgent_zones.items():
        if zone_key is zones.ZoneKey.WK:
            urgent_floor_temps_c.append(float(wk_snapshot.state.t_floor_c))
        elif zone_key is zones.ZoneKey.KANTOOR:
            urgent_floor_temps_c.append(float(kt_snapshot.state.t_floor_c))
        else:
            urgent_floor_temps_c.append(float(floor_proxies.get(str(zone_key), 19.0)))
        target_c = intent.t_set_internal_c
        active_entry = active_targets.get(zone_key)
        if active_entry is not None and primitives.is_finite_float(target_c):
            _, air_c = active_entry
            max_urgent_deficit_c = max(
                max_urgent_deficit_c, float(target_c) - float(air_c)
            )
    max_urgent_floor_c = max(urgent_floor_temps_c)

    min_supply_c = min(
        options.t_sup_max_c,
        max(options.t_sup_min_c, ANTI_PENDEL_T_SUP_MIN_C),
    )
    if zones.ZoneKey.WK in urgent_zones:
        upper_supply_cap_c = options.t_sup_max_c
    else:
        upper_supply_cap_c = min(options.t_sup_max_c, ANTI_PENDEL_T_SUP_MAX_C)
    max_supply_c = max(min_supply_c, upper_supply_cap_c)
    deficit_boost_c = min(3.0, max(0.0, (max_urgent_deficit_c - 0.6) * 3.0))
    initial_supply_c = max(
        min_supply_c,
        min(max_supply_c, round(max_urgent_floor_c + 7.0 + deficit_boost_c)),
    )
    return tuple(range(initial_supply_c, max_supply_c + 1))


def _build_deferred_solo_result(
    fixed_intents: Mapping[zones.ZoneKey, ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[ActiveTarget, float]],
    urgent_zones: Mapping[zones.ZoneKey, ZoneIntent],
    waiting_zones: Mapping[zones.ZoneKey, ZoneIntent],
    office_piggyback_zones: Mapping[zones.ZoneKey, ZoneIntent],
    sink_w: float,
) -> ArbitrationResult:
    """Builds a closed `ArbitrationResult` when no solo run is launched."""
    closed_intents = dict(fixed_intents)
    for zone_key, (zone_demand, _) in active_targets.items():
        if zone_key in urgent_zones:
            closed_intents[zone_key] = _build_closed_intent(
                zone_key,
                zone_demand,
                ValveIntentKind.DEFERRED_NO_SINK,
                ReasonCode.WAITING_FOR_SINK,
                urgent_zones[zone_key].t_set_internal_c,
            )
        elif zone_key in waiting_zones:
            closed_intents[zone_key] = _build_closed_intent(
                zone_key,
                zone_demand,
                ValveIntentKind.WAITING_FOR_PRIMARY,
                ReasonCode.WAITING_FOR_LIVING_ROOM,
                waiting_zones[zone_key].t_set_internal_c,
            )
        elif zone_key in office_piggyback_zones:
            closed_intents[zone_key] = _build_closed_intent(
                zone_key,
                zone_demand,
                ValveIntentKind.OFF,
                ReasonCode.ON_TARGET,
                office_piggyback_zones[zone_key].t_set_internal_c,
            )
        else:
            closed_intents[zone_key] = _build_closed_intent(zone_key, zone_demand)
    return ArbitrationResult(
        zone_intents=closed_intents,
        forced_wp_run=False,
        forced_t_sup_c=None,
        cv_active_for_zones=False,
        estimated_sink_w=sink_w,
    )


def _build_forced_solo_result(
    fixed_intents: Mapping[zones.ZoneKey, ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[ActiveTarget, float]],
    open_zone_intents: Mapping[zones.ZoneKey, ZoneIntent],
    supply_temp_c: int,
    sink_capacity_w: float,
) -> ArbitrationResult:
    """Builds a forced-CV `ArbitrationResult` merging closed and open zones."""
    merged_intents: dict[zones.ZoneKey, ZoneIntent] = {
        zone_key: _build_closed_intent(zone_key, zone_demand)
        for zone_key, (zone_demand, _) in active_targets.items()
    }
    merged_intents.update(fixed_intents)
    merged_intents.update(open_zone_intents)
    return ArbitrationResult(
        zone_intents=merged_intents,
        forced_wp_run=True,
        forced_t_sup_c=supply_temp_c,
        cv_active_for_zones=True,
        estimated_sink_w=sink_capacity_w,
    )


def _add_bathroom_bonus_zones(
    base_open_zones: Mapping[zones.ZoneKey, ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[ActiveTarget, float]],
    was_open_by_zone: Mapping[zones.ZoneKey, bool],
    options: UserPlannerOptions,
) -> dict[zones.ZoneKey, ZoneIntent]:
    """Step 2 helper: appends eligible bonus bathrooms to the candidate set."""
    with_bathroom_bonus_zones = dict(base_open_zones)
    for zone_key, (zone_demand, air_temp_c) in active_targets.items():
        if zone_key in with_bathroom_bonus_zones:
            continue
        bonus_intent = _bathroom_bonus_intent(
            zone_key,
            zone_demand,
            air_temp_c,
            was_open=was_open_by_zone[zone_key],
            options=options,
        )
        if bonus_intent is not None:
            with_bathroom_bonus_zones[zone_key] = bonus_intent
    return with_bathroom_bonus_zones


def _maybe_add_wk_sink(
    base_open_zones: Mapping[zones.ZoneKey, ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[ActiveTarget, float]],
    wk_snapshot: contracts.ZoneSnapshot,
    options: UserPlannerOptions,
    system_mode: SystemMode,
) -> tuple[dict[zones.ZoneKey, ZoneIntent], bool]:
    """Step 3 helper: adds `wk` as anti-short-cycle sink within ceilings."""
    with_living_room_sink_zones = dict(base_open_zones)
    if (
        zones.ZoneKey.WK not in active_targets
        or zones.ZoneKey.WK in with_living_room_sink_zones
    ):
        return with_living_room_sink_zones, False

    wk_demand, wk_air_temp_c = active_targets[zones.ZoneKey.WK]
    if (
        system_mode is SystemMode.AFWEZIG
        and wk_demand.source is not SetpointSource.VACATION_PREHEAT
    ):
        wk_anchor_c = wk_demand.t_set_c
    else:
        wk_anchor_c = wk_demand.t_comfort_day_c
    within_air_ceiling = wk_air_temp_c < (wk_anchor_c + WK_ANTI_PENDEL_AIR_CEILING_C)
    within_pvc_margin = wk_snapshot.t_surface_est_c < (
        options.max_surface_temp_c - WK_ANTI_PENDEL_SURF_MARGIN_C
    )
    if not (within_air_ceiling and within_pvc_margin):
        return with_living_room_sink_zones, False

    with_living_room_sink_zones[zones.ZoneKey.WK] = _build_zone_intent(
        zones.ZoneKey.WK,
        ValveIntentKind.ANTI_SHORT_CYCLE_SINK,
        valve_open=True,
        display_target_c=wk_demand.t_set_c,
        internal_target_c=wk_anchor_c,
        reason=ReasonCode.ANTI_SHORT_CYCLE_SINK,
        zone_demand=wk_demand,
    )
    return with_living_room_sink_zones, True


def _arbitrate_with_planned_cv(
    fixed_intents: Mapping[zones.ZoneKey, ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[ActiveTarget, float]],
    was_open_by_zone: Mapping[zones.ZoneKey, bool],
    twin: contracts.ThermalTwinProtocol,
    options: UserPlannerOptions,
    system_mode: SystemMode,
    planned_t_sup_c: int | None,
    *,
    has_live_epex_prices: bool,
) -> ArbitrationResult:
    """Arbitrates valves when space-heating CV is planned (`wk` + piggyback)."""
    intents = dict(fixed_intents)
    for zone_key, (zone_demand, air_temp_c) in active_targets.items():
        setpoint_c = zone_demand.t_set_c
        preheat_target_c = max(zone_demand.t_set_c, zone_demand.t_comfort_day_c)
        archetype = zone_key.archetype
        was_open = was_open_by_zone[zone_key]

        if zone_key is zones.ZoneKey.WK:
            is_epex = (
                has_live_epex_prices
                and system_mode is SystemMode.SLIM
                and air_temp_c >= (setpoint_c - 0.05)
                and not zone_demand.is_boost
                and not zone_demand.is_override
                and zone_demand.source is not SetpointSource.VACATION_PREHEAT
            )
            if is_epex:
                wk_reason = ReasonCode.EPEX_CHARGING
                wk_kind = ValveIntentKind.PREHEAT_EPEX
            else:
                wk_reason = (
                    zone_demand.reason
                    if zone_demand.reason in _WK_DIRECT_REASONS
                    else ReasonCode.PRIMARY_DEMAND
                )
                wk_kind = ValveIntentKind.PRIMARY_DEMAND
            intents[zone_key] = _build_zone_intent(
                zone_key,
                wk_kind,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=setpoint_c,
                reason=wk_reason,
                zone_demand=zone_demand,
            )
        elif archetype is zones.ZoneArchetype.HYBRIDE_KANTOOR:
            effective_target_c = (
                preheat_target_c
                if (zone_demand.preheat_urgent or zone_demand.preheat_bundled_window)
                else setpoint_c
            )
            if _schmitt_active(
                air_temp_c,
                effective_target_c,
                was_active=was_open,
                turn_off_c=effective_target_c + PIGGYBACK_HYST_C,
            ):
                intents[zone_key] = _build_zone_intent(
                    zone_key,
                    ValveIntentKind.FLOOR_PIGGYBACK,
                    valve_open=True,
                    display_target_c=setpoint_c,
                    internal_target_c=effective_target_c,
                    reason=ReasonCode.OFFICE_FLOOR_PIGGYBACK,
                    zone_demand=zone_demand,
                )
            else:
                intents[zone_key] = _build_closed_intent(zone_key, zone_demand)
        elif (
            zone_demand.preheat_urgent or zone_demand.preheat_bundled_window
        ) and _schmitt_active(
            air_temp_c,
            preheat_target_c,
            was_active=was_open,
            turn_off_c=preheat_target_c + PIGGYBACK_HYST_C,
        ):
            preheat_kind = (
                ValveIntentKind.PREHEAT_URGENT
                if zone_demand.preheat_urgent
                else ValveIntentKind.PREHEAT_BUNDLED
            )
            intents[zone_key] = _build_zone_intent(
                zone_key,
                preheat_kind,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=preheat_target_c,
                reason=ReasonCode.SCHEDULE_PREHEAT,
                zone_demand=zone_demand,
            )
        elif _schmitt_active(
            air_temp_c,
            setpoint_c,
            was_active=was_open,
            turn_off_c=setpoint_c + PIGGYBACK_HYST_C,
        ):
            intents[zone_key] = _build_zone_intent(
                zone_key,
                ValveIntentKind.PIGGYBACK,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=setpoint_c,
                reason=_piggyback_reason(zone_demand, air_temp_c),
                zone_demand=zone_demand,
            )
        elif archetype is zones.ZoneArchetype.BADKAMER:
            bonus_intent = _bathroom_bonus_intent(
                zone_key,
                zone_demand,
                air_temp_c,
                was_open=was_open,
                options=options,
            )
            intents[zone_key] = (
                bonus_intent
                if bonus_intent is not None
                else _build_closed_intent(zone_key, zone_demand)
            )
        else:
            intents[zone_key] = _build_closed_intent(zone_key, zone_demand)

    open_zone_intents = {
        zone_key: zone_intent
        for zone_key, zone_intent in intents.items()
        if zone_intent.valve_open
    }
    supply_temp_c = (
        float(planned_t_sup_c)
        if planned_t_sup_c is not None
        else float(options.watchdog_fallback_t_sup_c)
    )
    return ArbitrationResult(
        zone_intents=intents,
        forced_wp_run=False,
        forced_t_sup_c=None,
        cv_active_for_zones=bool(open_zone_intents),
        estimated_sink_w=_eval_sink_w(twin, open_zone_intents, supply_temp_c),
    )


def _arbitrate_solo_upper_demand(
    fixed_intents: Mapping[zones.ZoneKey, ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[ActiveTarget, float]],
    was_open_by_zone: Mapping[zones.ZoneKey, bool],
    was_solo_by_zone: Mapping[zones.ZoneKey, bool],
    twin: contracts.ThermalTwinProtocol,
    options: UserPlannerOptions,
    system_mode: SystemMode,
    t_out_c: float,
    *,
    office_ac_available: bool,
) -> ArbitrationResult:
    """Arbitrates solo upper-floor demand via 3-step Sink-Gate & frost bypass.

    Running the 9 kW T-CAP (~3.5 kW minimum at 19-20 Hz) into a single small
    upper room causes destructive short-cycling, so solo launches escalate sink
    capacity across three steps before deferring (`DEFERRED_NO_SINK`):
    1. Bundle urgent + waiting upper zones + office floor piggyback.
    2. Add eligible `BATHROOM_BONUS` rooms as extra sink.
    3. Add `wk` as `ANTI_SHORT_CYCLE_SINK` (within air/PVC margins) and step
       `T_sup` upward (`26..30 °C`, or up to `t_sup_max_c` if `wk` is urgent).
    Any `< 15.0 °C` `FROST_GUARD` zone bypasses Sink-Gate deferral for safety.
    """
    classified = _classify_solo_zone_demands(
        active_targets,
        was_open_by_zone,
        was_solo_by_zone,
        options,
        office_ac_available=office_ac_available,
    )
    urgent_zones = classified.urgent_zones
    waiting_zones = classified.waiting_zones

    if not urgent_zones:
        return _build_deferred_solo_result(
            fixed_intents,
            active_targets,
            urgent_zones,
            waiting_zones,
            classified.office_piggyback_zones,
            0.0,
        )

    wk_snapshot = twin.get_zone_snapshot("wk")
    kt_snapshot = twin.get_zone_snapshot("kantoor")
    floor_proxies = twin.get_unmodeled_floor_proxies()
    candidate_supply_temps_c = _compute_solo_candidate_supply_temps_c(
        urgent_zones, active_targets, wk_snapshot, kt_snapshot, floor_proxies, options
    )
    initial_supply_c = candidate_supply_temps_c[0]

    def _try_sink_gate(
        open_zone_intents: Mapping[zones.ZoneKey, ZoneIntent],
        supply_temp_c: int,
    ) -> tuple[ArbitrationResult | None, float]:
        sink_capacity_w = _eval_sink_w(twin, open_zone_intents, float(supply_temp_c))
        min_thermal_power_w = float(
            twin.tcap_min_thermal_power_w(t_out_c, float(supply_temp_c))
        )
        if sink_capacity_w >= min_thermal_power_w:
            return (
                _build_forced_solo_result(
                    fixed_intents,
                    active_targets,
                    open_zone_intents,
                    supply_temp_c,
                    sink_capacity_w,
                ),
                sink_capacity_w,
            )
        return None, sink_capacity_w

    # Step 1: Urgent + waiting upper + office piggyback.
    urgent_and_waiting_zones = {
        **waiting_zones,
        **classified.office_piggyback_zones,
        **urgent_zones,
    }
    arbitration_result, best_sink_w = _try_sink_gate(
        urgent_and_waiting_zones, initial_supply_c
    )
    if arbitration_result is not None:
        return arbitration_result

    # Step 2: Add available bonus bathrooms.
    with_bathroom_bonus_zones = _add_bathroom_bonus_zones(
        urgent_and_waiting_zones, active_targets, was_open_by_zone, options
    )
    latest_sink_w = best_sink_w
    if len(with_bathroom_bonus_zones) > len(urgent_and_waiting_zones):
        arbitration_result, latest_sink_w = _try_sink_gate(
            with_bathroom_bonus_zones, initial_supply_c
        )
        if arbitration_result is not None:
            return arbitration_result
        best_sink_w = max(best_sink_w, latest_sink_w)

    # Step 3: Add `wk` as ANTI_SHORT_CYCLE_SINK (within air/PVC ceiling)
    # and escalate t_sup.
    with_living_room_sink_zones, wk_sink_added = _maybe_add_wk_sink(
        with_bathroom_bonus_zones,
        active_targets,
        wk_snapshot,
        options,
        system_mode,
    )
    last_evaluated_sink_w = latest_sink_w
    for supply_temp_c in candidate_supply_temps_c:
        if not wk_sink_added and supply_temp_c == initial_supply_c:
            continue
        arbitration_result, last_evaluated_sink_w = _try_sink_gate(
            with_living_room_sink_zones, supply_temp_c
        )
        if arbitration_result is not None:
            return arbitration_result
        best_sink_w = max(best_sink_w, last_evaluated_sink_w)

    # FROST_GUARD (< 15.0 °C) is never deferred by the Sink-Gate.
    if classified.frost_override:
        return _build_forced_solo_result(
            fixed_intents,
            active_targets,
            with_living_room_sink_zones,
            candidate_supply_temps_c[-1],
            last_evaluated_sink_w,
        )
    return _build_deferred_solo_result(
        fixed_intents,
        active_targets,
        urgent_zones,
        waiting_zones,
        classified.office_piggyback_zones,
        best_sink_w,
    )


def _build_off_or_lockout_intent(
    zone_key: zones.ZoneKey,
    kind: ValveIntentKind,
    reason: ReasonCode,
) -> ZoneIntent:
    return ZoneIntent(
        zone_key=zone_key,
        kind=kind,
        valve_open=False,
        t_set_display_c=None,
        t_set_internal_c=None,
        reason=reason,
    )


def arbitrate(  # noqa: PLR0913
    *,
    demands: Mapping[zones.ZoneKey, ZoneDemand],
    live_zones: Mapping[zones.ZoneKey, ZoneLiveState],
    twin: contracts.ThermalTwinProtocol,
    options: UserPlannerOptions,
    system_mode: SystemMode,
    wp_cv_planned: bool,
    planned_t_sup_c: int | None,
    t_out_c: float,
    dhw_active_now: bool = False,
    was_solo_active: Mapping[zones.ZoneKey, bool] | None = None,
    has_live_epex_prices: bool = True,
    office_ac_available: bool = True,
) -> ArbitrationResult:
    """Computes definitive waterside valve intents and Sink-Gate outcome."""
    fixed_intents: dict[zones.ZoneKey, ZoneIntent] = {}
    active_targets: dict[zones.ZoneKey, tuple[ActiveTarget, float]] = {}
    was_open_by_zone: dict[zones.ZoneKey, bool] = {}

    for zone_key in zones.CANONICAL_ZONE_KEYS:
        live_zone = live_zones.get(zone_key)
        was_open_by_zone[zone_key] = bool(
            live_zone is not None and live_zone.valve_open
        )
        match demands.get(zone_key):
            case GlobalStop(reason=stop_reason):
                fixed_intents[zone_key] = _build_off_or_lockout_intent(
                    zone_key, ValveIntentKind.OFF, stop_reason
                )
            case SensorLockout(reason=lockout_reason):
                fixed_intents[zone_key] = _build_off_or_lockout_intent(
                    zone_key, ValveIntentKind.STALE_LOCKOUT, lockout_reason
                )
            case ManualOff():
                fixed_intents[zone_key] = _build_off_or_lockout_intent(
                    zone_key, ValveIntentKind.OFF, ReasonCode.MANUAL_OFF
                )
            case ActiveTarget() as zone_demand:
                air_temp_c = (
                    primitives.parse_finite_float(live_zone.t_air_c)
                    if live_zone is not None
                    else None
                )
                if air_temp_c is None:
                    fixed_intents[zone_key] = _build_off_or_lockout_intent(
                        zone_key, ValveIntentKind.STALE_LOCKOUT, ReasonCode.SENSOR_STALE
                    )
                else:
                    active_targets[zone_key] = (zone_demand, air_temp_c)
            case None:
                fixed_intents[zone_key] = _build_off_or_lockout_intent(
                    zone_key, ValveIntentKind.OFF, ReasonCode.ON_TARGET
                )

    if not active_targets:
        return ArbitrationResult(
            zone_intents=fixed_intents,
            forced_wp_run=False,
            forced_t_sup_c=None,
            cv_active_for_zones=False,
            estimated_sink_w=0.0,
        )

    # Enforce Room XOR Tank: never open CV valves or force the heat pump during DHW.
    if dhw_active_now:
        intents = dict(fixed_intents)
        for zone_key, (zone_demand, air_temp_c) in active_targets.items():
            effective_target_c = (
                max(zone_demand.t_set_c, zone_demand.t_comfort_day_c)
                if (zone_demand.preheat_urgent or zone_demand.preheat_bundled_window)
                else zone_demand.t_set_c
            )
            if air_temp_c < effective_target_c:
                idle_kind = ValveIntentKind.WAITING_FOR_PRIMARY
                idle_reason = ReasonCode.DHW_ACTIVE
            else:
                idle_kind = ValveIntentKind.OFF
                idle_reason = ReasonCode.ON_TARGET
            intents[zone_key] = _build_closed_intent(
                zone_key,
                zone_demand,
                idle_kind,
                idle_reason,
                effective_target_c,
            )
        return ArbitrationResult(
            zone_intents=intents,
            forced_wp_run=False,
            forced_t_sup_c=None,
            cv_active_for_zones=False,
            estimated_sink_w=0.0,
        )

    if wp_cv_planned and zones.ZoneKey.WK in active_targets:
        return _arbitrate_with_planned_cv(
            fixed_intents,
            active_targets,
            was_open_by_zone,
            twin,
            options,
            system_mode,
            planned_t_sup_c,
            has_live_epex_prices=has_live_epex_prices,
        )
    return _arbitrate_solo_upper_demand(
        fixed_intents,
        active_targets,
        was_open_by_zone,
        was_solo_active or {},
        twin,
        options,
        system_mode,
        t_out_c,
        office_ac_available=office_ac_available,
    )
