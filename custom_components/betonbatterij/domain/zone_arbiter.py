"""Nine-zone waterside valve arbiter, bundling, and 3-step Sink-Gate (Layer 2a).

Runs strictly BEFORE `HybridOfficeController` and decides exclusively waterside
valves and heat-pump CV demand (never mutates `OfficeAcIntent`). Pure Python
(`"requirements": []`) with zero HA, NumPy, SciPy, `engine`, `priors`, or NL
UI-string dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from custom_components.betonbatterij.domain import (
    contracts,
    layer2_contracts,
    time_utils,
    zones,
)

PIGGYBACK_HYST_C: float = 0.15
BATHROOM_BONUS_HYST_C: float = 0.20
EMERGENCY_MIN_AIR_C: float = zones.EMERGENCY_MIN_AIR_C
EMERGENCY_EXIT_MARGIN_C: float = 0.50
WK_ANTI_PENDEL_AIR_CEILING_C: float = 1.30
WK_ANTI_PENDEL_SURF_MARGIN_C: float = 0.40
ANTI_PENDEL_T_SUP_MIN_C: int = 26
ANTI_PENDEL_T_SUP_MAX_C: int = 28
DEFAULT_V_PRIM_L_MIN: float = 15.0

_WK_DIRECT_REASONS = frozenset(
    {
        layer2_contracts.ReasonCode.BOOST_ACTIVE,
        layer2_contracts.ReasonCode.MANUAL_OVERRIDE,
        layer2_contracts.ReasonCode.VACATION_PREHEAT,
        layer2_contracts.ReasonCode.AWAY,
    }
)


@dataclass(frozen=True, slots=True)
class ArbitrationResult:
    """Definitive 9-zone waterside valve arbitration and Sink-Gate outcome."""

    zone_intents: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent]
    forced_wp_run: bool
    forced_t_sup_c: int | None
    cv_active_for_zones: bool
    estimated_sink_w: float


def solo_active_zones_from_result(
    result: ArbitrationResult,
) -> dict[zones.ZoneKey, bool]:
    """Extracts zones actively driving a solo upper-floor run for next-tick hysteresis.

    Planned-CV piggybacking, `BATHROOM_BONUS`, and `ANTI_SHORT_CYCLE_SINK`
    return `False` so planned-CV runs cannot carry over into solo hysteresis.
    """
    if not result.forced_wp_run:
        return {zone_key: False for zone_key in zones.CANONICAL_ZONE_KEYS}
    helper_kinds = (
        layer2_contracts.ValveIntentKind.BATHROOM_BONUS,
        layer2_contracts.ValveIntentKind.ANTI_SHORT_CYCLE_SINK,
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
    kind: layer2_contracts.ValveIntentKind,
    *,
    valve_open: bool,
    display_target_c: float | None,
    internal_target_c: float | None,
    reason: layer2_contracts.ReasonCode,
    zone_demand: layer2_contracts.ActiveTarget | None = None,
) -> layer2_contracts.ZoneIntent:
    """Builds a `ZoneIntent`, forwarding `ActiveTarget` override metadata."""
    if zone_demand is not None:
        override_active = bool(zone_demand.is_override or zone_demand.is_boost)
        override_until_utc = zone_demand.override_until_utc
    else:
        override_active = False
        override_until_utc = None
    return layer2_contracts.ZoneIntent(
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
    zone_demand: layer2_contracts.ActiveTarget,
    kind: layer2_contracts.ValveIntentKind = layer2_contracts.ValveIntentKind.OFF,
    reason: layer2_contracts.ReasonCode = layer2_contracts.ReasonCode.ON_TARGET,
    internal_target_c: float | None = None,
) -> layer2_contracts.ZoneIntent:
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
    zone_demand: layer2_contracts.ActiveTarget,
    air_temp_c: float,
) -> layer2_contracts.ReasonCode:
    """Selects reason code for standard upper-floor piggyback heating."""
    if zone_demand.is_boost:
        return layer2_contracts.ReasonCode.BOOST_ACTIVE
    if zone_demand.source is layer2_contracts.SetpointSource.VACATION_PREHEAT:
        return layer2_contracts.ReasonCode.VACATION_PREHEAT
    if air_temp_c < EMERGENCY_MIN_AIR_C:
        return layer2_contracts.ReasonCode.FROST_GUARD
    return layer2_contracts.ReasonCode.UPPER_PIGGYBACK


def _bathroom_bonus_intent(
    zone_key: zones.ZoneKey,
    zone_demand: layer2_contracts.ActiveTarget,
    air_temp_c: float,
    *,
    was_open: bool,
    options: layer2_contracts.UserPlannerOptions,
) -> layer2_contracts.ZoneIntent | None:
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
        layer2_contracts.ValveIntentKind.BATHROOM_BONUS,
        valve_open=True,
        display_target_c=zone_demand.t_set_c,
        internal_target_c=bonus_off_c,
        reason=layer2_contracts.ReasonCode.BATHROOM_BONUS,
        zone_demand=zone_demand,
    )


def _eval_sink_w(
    twin: contracts.ThermalTwinProtocol,
    open_zone_intents: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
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

    urgent_zones: dict[zones.ZoneKey, layer2_contracts.ZoneIntent]
    waiting_zones: dict[zones.ZoneKey, layer2_contracts.ZoneIntent]
    office_piggyback_zones: dict[zones.ZoneKey, layer2_contracts.ZoneIntent]
    frost_override: bool


def _classify_single_solo_zone(
    zone_key: zones.ZoneKey,
    zone_demand: layer2_contracts.ActiveTarget,
    air_temp_c: float,
    *,
    was_open: bool,
    was_solo_prev: bool,
    options: layer2_contracts.UserPlannerOptions,
    ac_available: bool,
    mhi_override_active: bool,
) -> tuple[str, layer2_contracts.ZoneIntent, bool] | None:
    """Classifies one active zone into urgent, waiting, or office piggyback."""
    setpoint_c = zone_demand.t_set_c
    preheat_target_c = max(zone_demand.t_set_c, zone_demand.t_comfort_day_c)
    below_emergency_floor = _schmitt_active(
        air_temp_c,
        EMERGENCY_MIN_AIR_C,
        was_active=was_solo_prev,
        turn_off_c=EMERGENCY_MIN_AIR_C + EMERGENCY_EXIT_MARGIN_C,
    )
    hydronic_frost_allowed = (
        zone_key.archetype is not zones.ZoneArchetype.HYBRIDE_KANTOOR
        or not ac_available
        or mhi_override_active
    )

    if below_emergency_floor and hydronic_frost_allowed:
        return (
            "urgent",
            _build_zone_intent(
                zone_key,
                layer2_contracts.ValveIntentKind.FROST_GUARD,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=max(EMERGENCY_MIN_AIR_C, setpoint_c),
                reason=layer2_contracts.ReasonCode.FROST_GUARD,
                zone_demand=zone_demand,
            ),
            True,
        )
    if zone_key is zones.ZoneKey.WK:
        if zone_demand.is_boost and _schmitt_active(
            air_temp_c,
            setpoint_c,
            was_active=was_solo_prev,
            turn_off_c=setpoint_c + PIGGYBACK_HYST_C,
        ):
            return (
                "urgent",
                _build_zone_intent(
                    zone_key,
                    layer2_contracts.ValveIntentKind.PRIMARY_DEMAND,
                    valve_open=True,
                    display_target_c=setpoint_c,
                    internal_target_c=setpoint_c,
                    reason=layer2_contracts.ReasonCode.BOOST_ACTIVE,
                    zone_demand=zone_demand,
                ),
                False,
            )
        return None
    if zone_key.archetype is zones.ZoneArchetype.HYBRIDE_KANTOOR:
        if _schmitt_active(
            air_temp_c,
            setpoint_c,
            was_active=was_open,
            turn_off_c=setpoint_c + PIGGYBACK_HYST_C,
        ):
            return (
                "office",
                _build_zone_intent(
                    zone_key,
                    layer2_contracts.ValveIntentKind.FLOOR_PIGGYBACK,
                    valve_open=True,
                    display_target_c=setpoint_c,
                    internal_target_c=setpoint_c,
                    reason=layer2_contracts.ReasonCode.OFFICE_FLOOR_PIGGYBACK,
                    zone_demand=zone_demand,
                ),
                False,
            )
        return None
    if zone_demand.is_boost and _schmitt_active(
        air_temp_c,
        setpoint_c,
        was_active=was_solo_prev,
        turn_off_c=setpoint_c + PIGGYBACK_HYST_C,
    ):
        return (
            "urgent",
            _build_zone_intent(
                zone_key,
                layer2_contracts.ValveIntentKind.PIGGYBACK,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=setpoint_c,
                reason=layer2_contracts.ReasonCode.BOOST_ACTIVE,
                zone_demand=zone_demand,
            ),
            False,
        )
    if zone_demand.preheat_urgent and _schmitt_active(
        air_temp_c,
        preheat_target_c - PIGGYBACK_HYST_C,
        was_active=was_solo_prev,
        turn_off_c=preheat_target_c + PIGGYBACK_HYST_C,
    ):
        return (
            "urgent",
            _build_zone_intent(
                zone_key,
                layer2_contracts.ValveIntentKind.PREHEAT_URGENT,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=preheat_target_c,
                reason=layer2_contracts.ReasonCode.SCHEDULE_PREHEAT,
                zone_demand=zone_demand,
            ),
            False,
        )
    if (setpoint_c - air_temp_c) > options.solo_upper_deficit_c or (
        was_solo_prev and air_temp_c < setpoint_c
    ):
        return (
            "urgent",
            _build_zone_intent(
                zone_key,
                layer2_contracts.ValveIntentKind.PIGGYBACK,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=setpoint_c,
                reason=layer2_contracts.ReasonCode.UPPER_PIGGYBACK,
                zone_demand=zone_demand,
            ),
            False,
        )
    if zone_demand.preheat_bundled_window and air_temp_c < preheat_target_c:
        return (
            "waiting",
            _build_zone_intent(
                zone_key,
                layer2_contracts.ValveIntentKind.PREHEAT_BUNDLED,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=preheat_target_c,
                reason=layer2_contracts.ReasonCode.SCHEDULE_PREHEAT,
                zone_demand=zone_demand,
            ),
            False,
        )
    if air_temp_c < setpoint_c:
        return (
            "waiting",
            _build_zone_intent(
                zone_key,
                layer2_contracts.ValveIntentKind.PIGGYBACK,
                valve_open=True,
                display_target_c=setpoint_c,
                internal_target_c=setpoint_c,
                reason=layer2_contracts.ReasonCode.UPPER_PIGGYBACK,
                zone_demand=zone_demand,
            ),
            False,
        )
    return None


def _classify_solo_zone_demands(
    active_targets: Mapping[zones.ZoneKey, tuple[layer2_contracts.ActiveTarget, float]],
    was_open_by_zone: Mapping[zones.ZoneKey, bool],
    was_solo_by_zone: Mapping[zones.ZoneKey, bool],
    options: layer2_contracts.UserPlannerOptions,
    *,
    ac_available: bool,
    mhi_override_active: bool,
) -> _SoloZoneClassification:
    """Partitions active zones into urgent, waiting, and office piggyback."""
    urgent_zones: dict[zones.ZoneKey, layer2_contracts.ZoneIntent] = {}
    waiting_zones: dict[zones.ZoneKey, layer2_contracts.ZoneIntent] = {}
    office_piggyback_zones: dict[zones.ZoneKey, layer2_contracts.ZoneIntent] = {}
    frost_override = False

    for zone_key, (zone_demand, air_temp_c) in active_targets.items():
        classified = _classify_single_solo_zone(
            zone_key,
            zone_demand,
            air_temp_c,
            was_open=was_open_by_zone[zone_key],
            was_solo_prev=bool(was_solo_by_zone.get(zone_key, False)),
            options=options,
            ac_available=ac_available,
            mhi_override_active=mhi_override_active,
        )
        if classified is None:
            continue
        bucket, intent, is_frost = classified
        if bucket == "urgent":
            urgent_zones[zone_key] = intent
        elif bucket == "office":
            office_piggyback_zones[zone_key] = intent
        else:
            waiting_zones[zone_key] = intent
        if is_frost:
            frost_override = True

    return _SoloZoneClassification(
        urgent_zones=urgent_zones,
        waiting_zones=waiting_zones,
        office_piggyback_zones=office_piggyback_zones,
        frost_override=frost_override,
    )


def _compute_solo_candidate_supply_temps_c(
    urgent_zones: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
    wk_snapshot: contracts.ZoneSnapshot,
    kt_snapshot: contracts.ZoneSnapshot,
    floor_proxies: Mapping[str, float],
    options: layer2_contracts.UserPlannerOptions,
) -> tuple[int, ...]:
    """Computes ascending candidate supply temperatures for the Sink-Gate."""
    urgent_floor_temps_c: list[float] = []
    for zone_key in urgent_zones:
        if zone_key is zones.ZoneKey.WK:
            urgent_floor_temps_c.append(float(wk_snapshot.state.t_floor_c))
        elif zone_key is zones.ZoneKey.KANTOOR:
            urgent_floor_temps_c.append(float(kt_snapshot.state.t_floor_c))
        else:
            urgent_floor_temps_c.append(float(floor_proxies.get(str(zone_key), 19.0)))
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
    initial_supply_c = max(
        min_supply_c, min(max_supply_c, round(max_urgent_floor_c + 7.0))
    )
    return tuple(range(initial_supply_c, max_supply_c + 1))


def _build_deferred_solo_result(
    fixed_intents: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[layer2_contracts.ActiveTarget, float]],
    urgent_zones: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
    waiting_zones: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
    sink_w: float,
) -> ArbitrationResult:
    """Builds a closed `ArbitrationResult` when no solo run is launched."""
    closed_intents = dict(fixed_intents)
    for zone_key, (zone_demand, _) in active_targets.items():
        if zone_key in urgent_zones:
            closed_intents[zone_key] = _build_closed_intent(
                zone_key,
                zone_demand,
                layer2_contracts.ValveIntentKind.DEFERRED_NO_SINK,
                layer2_contracts.ReasonCode.WAITING_FOR_SINK,
                urgent_zones[zone_key].t_set_internal_c,
            )
        elif zone_key in waiting_zones:
            closed_intents[zone_key] = _build_closed_intent(
                zone_key,
                zone_demand,
                layer2_contracts.ValveIntentKind.WAITING_FOR_PRIMARY,
                layer2_contracts.ReasonCode.WAITING_FOR_LIVING_ROOM,
                waiting_zones[zone_key].t_set_internal_c,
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
    fixed_intents: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[layer2_contracts.ActiveTarget, float]],
    open_zone_intents: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
    supply_temp_c: int,
    sink_capacity_w: float,
) -> ArbitrationResult:
    """Builds a forced-CV `ArbitrationResult` merging closed and open zones."""
    merged_intents: dict[zones.ZoneKey, layer2_contracts.ZoneIntent] = {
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
    base_open_zones: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[layer2_contracts.ActiveTarget, float]],
    was_open_by_zone: Mapping[zones.ZoneKey, bool],
    options: layer2_contracts.UserPlannerOptions,
) -> dict[zones.ZoneKey, layer2_contracts.ZoneIntent]:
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
    base_open_zones: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
    active_targets: Mapping[zones.ZoneKey, tuple[layer2_contracts.ActiveTarget, float]],
    wk_snapshot: contracts.ZoneSnapshot,
    options: layer2_contracts.UserPlannerOptions,
    system_mode: layer2_contracts.SystemMode,
) -> tuple[dict[zones.ZoneKey, layer2_contracts.ZoneIntent], bool]:
    """Step 3 helper: adds `wk` as anti-short-cycle sink within ceilings."""
    with_living_room_sink_zones = dict(base_open_zones)
    if (
        zones.ZoneKey.WK not in active_targets
        or zones.ZoneKey.WK in with_living_room_sink_zones
    ):
        return with_living_room_sink_zones, False

    wk_demand, wk_air_temp_c = active_targets[zones.ZoneKey.WK]
    if (
        system_mode is layer2_contracts.SystemMode.AFWEZIG
        and wk_demand.source is not layer2_contracts.SetpointSource.VACATION_PREHEAT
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
        layer2_contracts.ValveIntentKind.ANTI_SHORT_CYCLE_SINK,
        valve_open=True,
        display_target_c=wk_demand.t_set_c,
        internal_target_c=wk_anchor_c,
        reason=layer2_contracts.ReasonCode.ANTI_SHORT_CYCLE_SINK,
        zone_demand=wk_demand,
    )
    return with_living_room_sink_zones, True


class ZoneArbiter:
    """Stateless 9-zone valve arbiter consuming typed `ZoneDemand` sum-types."""

    def arbitrate(
        self,
        *,
        demands: Mapping[zones.ZoneKey, layer2_contracts.ZoneDemand],
        live_zones: Mapping[zones.ZoneKey, layer2_contracts.ZoneLiveState],
        twin: contracts.ThermalTwinProtocol,
        options: layer2_contracts.UserPlannerOptions,
        system_mode: layer2_contracts.SystemMode,
        wp_cv_planned: bool,
        planned_t_sup_c: int | None,
        t_out_c: float,
        dhw_active_now: bool = False,
        prev_valve_open: Mapping[zones.ZoneKey, bool] | None = None,
        was_solo_active: Mapping[zones.ZoneKey, bool] | None = None,
        wk_is_epex_preheat: bool = False,
        ac_available: bool = True,
        mhi_override_active: bool = False,
    ) -> ArbitrationResult:
        """Computes definitive waterside valve intents and Sink-Gate outcome."""
        fixed_intents: dict[zones.ZoneKey, layer2_contracts.ZoneIntent] = {}
        active_targets: dict[
            zones.ZoneKey, tuple[layer2_contracts.ActiveTarget, float]
        ] = {}
        was_open_by_zone: dict[zones.ZoneKey, bool] = {}

        for zone_key in zones.CANONICAL_ZONE_KEYS:
            live_zone = live_zones.get(zone_key)
            if prev_valve_open is not None and zone_key in prev_valve_open:
                was_open_by_zone[zone_key] = bool(prev_valve_open[zone_key])
            elif live_zone is not None:
                was_open_by_zone[zone_key] = bool(live_zone.valve_open)
            else:
                was_open_by_zone[zone_key] = False

            zone_demand = demands.get(zone_key)
            match zone_demand:
                case layer2_contracts.GlobalStop(reason=stop_reason):
                    fixed_intents[zone_key] = _build_zone_intent(
                        zone_key,
                        layer2_contracts.ValveIntentKind.OFF,
                        valve_open=False,
                        display_target_c=None,
                        internal_target_c=None,
                        reason=stop_reason,
                    )
                case layer2_contracts.SensorLockout(reason=lockout_reason):
                    fixed_intents[zone_key] = _build_zone_intent(
                        zone_key,
                        layer2_contracts.ValveIntentKind.STALE_LOCKOUT,
                        valve_open=False,
                        display_target_c=None,
                        internal_target_c=None,
                        reason=lockout_reason,
                    )
                case layer2_contracts.ManualOff():
                    fixed_intents[zone_key] = _build_zone_intent(
                        zone_key,
                        layer2_contracts.ValveIntentKind.OFF,
                        valve_open=False,
                        display_target_c=None,
                        internal_target_c=None,
                        reason=layer2_contracts.ReasonCode.MANUAL_OFF,
                    )
                case layer2_contracts.ActiveTarget():
                    air_temp_c = (
                        time_utils.parse_finite_float(live_zone.t_air_c)
                        if live_zone is not None
                        else None
                    )
                    if air_temp_c is None:
                        fixed_intents[zone_key] = _build_zone_intent(
                            zone_key,
                            layer2_contracts.ValveIntentKind.STALE_LOCKOUT,
                            valve_open=False,
                            display_target_c=None,
                            internal_target_c=None,
                            reason=layer2_contracts.ReasonCode.SENSOR_STALE,
                        )
                    else:
                        active_targets[zone_key] = (zone_demand, air_temp_c)
                case None:
                    fixed_intents[zone_key] = _build_zone_intent(
                        zone_key,
                        layer2_contracts.ValveIntentKind.OFF,
                        valve_open=False,
                        display_target_c=None,
                        internal_target_c=None,
                        reason=layer2_contracts.ReasonCode.ON_TARGET,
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
                if zone_demand.preheat_urgent or zone_demand.preheat_bundled_window:
                    effective_target_c = max(
                        zone_demand.t_set_c, zone_demand.t_comfort_day_c
                    )
                else:
                    effective_target_c = zone_demand.t_set_c
                if air_temp_c < effective_target_c:
                    idle_kind = layer2_contracts.ValveIntentKind.WAITING_FOR_PRIMARY
                    idle_reason = layer2_contracts.ReasonCode.DHW_ACTIVE
                else:
                    idle_kind = layer2_contracts.ValveIntentKind.OFF
                    idle_reason = layer2_contracts.ReasonCode.ON_TARGET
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

        if wp_cv_planned:
            return self._arbitrate_with_planned_cv(
                fixed_intents,
                active_targets,
                was_open_by_zone,
                twin,
                options,
                system_mode,
                planned_t_sup_c,
                wk_is_epex_preheat=wk_is_epex_preheat,
            )
        return self._arbitrate_solo_upper_demand(
            fixed_intents,
            active_targets,
            was_open_by_zone,
            was_solo_active or {},
            twin,
            options,
            system_mode,
            t_out_c,
            ac_available=ac_available,
            mhi_override_active=mhi_override_active,
        )

    @staticmethod
    def _arbitrate_with_planned_cv(
        fixed_intents: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
        active_targets: Mapping[
            zones.ZoneKey, tuple[layer2_contracts.ActiveTarget, float]
        ],
        was_open_by_zone: Mapping[zones.ZoneKey, bool],
        twin: contracts.ThermalTwinProtocol,
        options: layer2_contracts.UserPlannerOptions,
        system_mode: layer2_contracts.SystemMode,
        planned_t_sup_c: int | None,
        *,
        wk_is_epex_preheat: bool,
    ) -> ArbitrationResult:
        """Arbitrates valves when space-heating CV is planned (`wk` + piggyback)."""
        intents = dict(fixed_intents)
        for zone_key, (zone_demand, air_temp_c) in active_targets.items():
            setpoint_c = zone_demand.t_set_c
            preheat_target_c = max(zone_demand.t_set_c, zone_demand.t_comfort_day_c)
            archetype = zone_key.archetype
            was_open = was_open_by_zone[zone_key]

            if zone_key is zones.ZoneKey.WK:
                is_epex = wk_is_epex_preheat or (
                    system_mode is layer2_contracts.SystemMode.SLIM
                    and air_temp_c >= (setpoint_c - 0.05)
                    and not zone_demand.is_boost
                    and not zone_demand.is_override
                    and zone_demand.source
                    is not layer2_contracts.SetpointSource.VACATION_PREHEAT
                )
                if is_epex:
                    wk_reason = layer2_contracts.ReasonCode.EPEX_CHARGING
                    wk_kind = layer2_contracts.ValveIntentKind.PREHEAT_EPEX
                else:
                    if zone_demand.reason in _WK_DIRECT_REASONS:
                        wk_reason = zone_demand.reason
                    else:
                        wk_reason = layer2_contracts.ReasonCode.PRIMARY_DEMAND
                    wk_kind = layer2_contracts.ValveIntentKind.PRIMARY_DEMAND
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
                if zone_demand.preheat_urgent or zone_demand.preheat_bundled_window:
                    effective_target_c = preheat_target_c
                else:
                    effective_target_c = setpoint_c
                if _schmitt_active(
                    air_temp_c,
                    effective_target_c,
                    was_active=was_open,
                    turn_off_c=effective_target_c + PIGGYBACK_HYST_C,
                ):
                    intents[zone_key] = _build_zone_intent(
                        zone_key,
                        layer2_contracts.ValveIntentKind.FLOOR_PIGGYBACK,
                        valve_open=True,
                        display_target_c=setpoint_c,
                        internal_target_c=effective_target_c,
                        reason=layer2_contracts.ReasonCode.OFFICE_FLOOR_PIGGYBACK,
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
                if zone_demand.preheat_urgent:
                    preheat_kind = layer2_contracts.ValveIntentKind.PREHEAT_URGENT
                else:
                    preheat_kind = layer2_contracts.ValveIntentKind.PREHEAT_BUNDLED
                intents[zone_key] = _build_zone_intent(
                    zone_key,
                    preheat_kind,
                    valve_open=True,
                    display_target_c=setpoint_c,
                    internal_target_c=preheat_target_c,
                    reason=layer2_contracts.ReasonCode.SCHEDULE_PREHEAT,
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
                    layer2_contracts.ValveIntentKind.PIGGYBACK,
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
                if bonus_intent is not None:
                    intents[zone_key] = bonus_intent
                else:
                    intents[zone_key] = _build_closed_intent(zone_key, zone_demand)
            else:
                intents[zone_key] = _build_closed_intent(zone_key, zone_demand)

        open_zone_intents = {
            zone_key: zone_intent
            for zone_key, zone_intent in intents.items()
            if zone_intent.valve_open
        }
        if planned_t_sup_c is not None:
            supply_temp_c = float(planned_t_sup_c)
        else:
            supply_temp_c = float(options.watchdog_fallback_t_sup_c)
        return ArbitrationResult(
            zone_intents=intents,
            forced_wp_run=False,
            forced_t_sup_c=None,
            cv_active_for_zones=bool(open_zone_intents),
            estimated_sink_w=_eval_sink_w(twin, open_zone_intents, supply_temp_c),
        )

    @staticmethod
    def _arbitrate_solo_upper_demand(
        fixed_intents: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
        active_targets: Mapping[
            zones.ZoneKey, tuple[layer2_contracts.ActiveTarget, float]
        ],
        was_open_by_zone: Mapping[zones.ZoneKey, bool],
        was_solo_by_zone: Mapping[zones.ZoneKey, bool],
        twin: contracts.ThermalTwinProtocol,
        options: layer2_contracts.UserPlannerOptions,
        system_mode: layer2_contracts.SystemMode,
        t_out_c: float,
        *,
        ac_available: bool,
        mhi_override_active: bool,
    ) -> ArbitrationResult:
        """Arbitrates solo upper-floor demand exceptions and 3-step Sink-Gate."""
        classified = _classify_solo_zone_demands(
            active_targets,
            was_open_by_zone,
            was_solo_by_zone,
            options,
            ac_available=ac_available,
            mhi_override_active=mhi_override_active,
        )
        urgent_zones = classified.urgent_zones
        waiting_zones = classified.waiting_zones

        if not urgent_zones:
            return _build_deferred_solo_result(
                fixed_intents, active_targets, urgent_zones, waiting_zones, 0.0
            )

        wk_snapshot = twin.get_zone_snapshot("wk")
        kt_snapshot = twin.get_zone_snapshot("kt")
        floor_proxies = twin.get_unmodeled_floor_proxies()
        candidate_supply_temps_c = _compute_solo_candidate_supply_temps_c(
            urgent_zones, wk_snapshot, kt_snapshot, floor_proxies, options
        )
        initial_supply_c = candidate_supply_temps_c[0]

        def _try_sink_gate(
            open_zone_intents: Mapping[zones.ZoneKey, layer2_contracts.ZoneIntent],
            supply_temp_c: int,
        ) -> tuple[ArbitrationResult | None, float]:
            sink_capacity_w = _eval_sink_w(
                twin, open_zone_intents, float(supply_temp_c)
            )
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
            fixed_intents, active_targets, urgent_zones, waiting_zones, best_sink_w
        )


__all__ = ["ArbitrationResult", "ZoneArbiter", "solo_active_zones_from_result"]
