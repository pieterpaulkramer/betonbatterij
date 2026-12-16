"""Four-state hybrid attic office controller.

Runs strictly AFTER `zone_arbiter.arbitrate` and coordinates the attic split-AC
with the attic floor loop across `OFF`, `AC_PREHEAT` (may piggyback active
floor heat), `AC_MAINTAIN` (AC-only), and `FLOOR_PIGGYBACK` (floor-only, AC
off). Pure Python (`"requirements": []`) with zero HA, NumPy, SciPy, `engine`,
`priors`, or NL UI-string dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .. import (
    contracts,
    primitives,
)
from ..control_contracts import (
    AC_PREHEAT_MAX_LEAD_MIN,
    ActiveTarget,
    FanModeLiteral,
    GlobalStop,
    ManualOff,
    OfficeAcIntent,
    OfficeMode,
    ReasonCode,
    SensorLockout,
    SetpointSource,
    ZoneDemand,
    ZoneLiveState,
    estimate_office_ac_preheat_lead_time_min,
)

AC_PREHEAT_POWER_W: float = primitives.AC_PREHEAT_POWER_W
DEFAULT_SWING_MODE: Literal["lowest", "normal"] = "lowest"
MAX_SURFACE_TEMP_C: float = 27.0
FLOOR_PIGGYBACK_HYST_C: float = primitives.PIGGYBACK_HYST_C
EMERGENCY_MIN_AIR_C: float = primitives.EMERGENCY_MIN_AIR_C

_ACTIVE_SOURCES = frozenset(
    {
        SetpointSource.SCHEDULE_ACTIVE,
        SetpointSource.FIXED_COMFORT,
        SetpointSource.BOOST,
        SetpointSource.OVERRIDE,
        SetpointSource.VACATION_PREHEAT,
        SetpointSource.GUESTS,
    }
)


@dataclass(frozen=True, slots=True)
class OfficeAcStatus:
    """Live availability, manual override, and defrost flags for the attic AC."""

    available: bool = True
    override_active: bool = False
    defrosting: bool = False


def _select_maintain_fan_mode(
    deficit_c: float,
    previous_fan_mode: FanModeLiteral | None,
) -> FanModeLiteral:
    """Selects `'quiet'` or `'low'` fan speed with `[0.3, 0.5] °C` hysteresis."""
    if deficit_c > 0.50:
        return "low"
    if deficit_c <= 0.30:
        return "quiet"
    if previous_fan_mode == "low":
        return "low"
    return "quiet"


def _build_intent(
    mode: OfficeMode,
    *,
    hvac_mode: Literal["heat", "off"] = "off",
    target_temp_c: float | None = None,
    fan_mode: FanModeLiteral = "quiet",
    request_floor_valve: bool = False,
    send_command: bool = True,
    override_active: bool = False,
    reason: ReasonCode = ReasonCode.ON_TARGET,
    preheat_hold: bool = False,
) -> OfficeAcIntent:
    """Constructs an immutable `OfficeAcIntent`."""
    return OfficeAcIntent(
        mode=mode,
        hvac_mode=hvac_mode,
        target_temp_c=target_temp_c,
        fan_mode=fan_mode,
        swing_mode=DEFAULT_SWING_MODE,
        request_floor_valve=request_floor_valve,
        send_command=send_command,
        override_respected=override_active,
        reason=reason,
        preheat_hold=preheat_hold,
    )


def _floor_piggyback(
    air_temp_c: float,
    setpoint_c: float,
    *,
    was_floor_open: bool,
    ac_available: bool,
    idle_reason: ReasonCode,
) -> OfficeAcIntent:
    """Floor-only `FLOOR_PIGGYBACK` mode (keeps split-AC off while floor runs)."""
    needs_floor_heat = air_temp_c < setpoint_c or (
        was_floor_open and air_temp_c < (setpoint_c + FLOOR_PIGGYBACK_HYST_C)
    )
    if not needs_floor_heat:
        return _build_intent(
            OfficeMode.OFF,
            send_command=ac_available,
            reason=idle_reason,
        )
    return _build_intent(
        OfficeMode.FLOOR_PIGGYBACK,
        hvac_mode="off",
        target_temp_c=None,
        request_floor_valve=True,
        send_command=ac_available,
        reason=ReasonCode.OFFICE_FLOOR_PIGGYBACK,
    )


def _evaluate_non_active_demand(
    kt_demand: GlobalStop | SensorLockout | ManualOff,
    *,
    can_send: bool,
    mhi_override_active: bool,
) -> OfficeAcIntent:
    """Handles `GlobalStop`, `SensorLockout`, and `ManualOff` demands."""
    match kt_demand:
        case GlobalStop(reason=stop_reason) | SensorLockout(reason=stop_reason):
            return _build_intent(
                OfficeMode.OFF,
                send_command=can_send,
                override_active=mhi_override_active,
                reason=stop_reason,
            )
        case ManualOff():
            stop_reason = (
                ReasonCode.OFFICE_OVERRIDE
                if mhi_override_active
                else ReasonCode.MANUAL_OFF
            )
            return _build_intent(
                OfficeMode.OFF,
                send_command=can_send,
                override_active=mhi_override_active,
                reason=stop_reason,
            )


def _evaluate_defrost(
    *,
    setpoint_c: float,
    previous_mode: OfficeMode,
    prev_ac_heating: bool,
    previous_fan_mode: FanModeLiteral | None,
    floor_heat_available: bool,
    want_floor: bool,
    mhi_override_active: bool,
    prev_preheat_hold: bool = False,
) -> OfficeAcIntent:
    """Handles MHI outdoor-unit defrost veto with optional floor piggyback."""
    floor_piggyback_ok = bool(floor_heat_available and want_floor)
    defrost_mode = OfficeMode.FLOOR_PIGGYBACK if floor_piggyback_ok else previous_mode
    defrost_hvac: Literal["heat", "off"] = "heat" if prev_ac_heating else "off"
    defrost_target_c = setpoint_c if prev_ac_heating else None
    defrost_fan: FanModeLiteral = (
        previous_fan_mode if previous_fan_mode is not None else "quiet"
    )
    return _build_intent(
        defrost_mode,
        hvac_mode=defrost_hvac,
        target_temp_c=defrost_target_c,
        fan_mode=defrost_fan,
        request_floor_valve=floor_piggyback_ok,
        send_command=False,
        override_active=mhi_override_active,
        reason=ReasonCode.OFFICE_AC_DEFROST,
        preheat_hold=(
            prev_preheat_hold
            and defrost_mode in (OfficeMode.AC_PREHEAT, OfficeMode.AC_MAINTAIN)
        ),
    )


def _evaluate_mhi_override(
    *,
    floor_heat_available: bool,
    want_floor: bool,
    frost_floor_needed: bool,
) -> OfficeAcIntent:
    """Respects active MHI IR/UI override while permitting floor piggyback."""
    if floor_heat_available and want_floor:
        return _build_intent(
            OfficeMode.FLOOR_PIGGYBACK,
            request_floor_valve=True,
            send_command=False,
            override_active=True,
            reason=ReasonCode.OFFICE_OVERRIDE,
        )
    needs_frost_floor = not floor_heat_available and frost_floor_needed
    override_reason = (
        ReasonCode.FROST_GUARD if needs_frost_floor else ReasonCode.OFFICE_OVERRIDE
    )
    return _build_intent(
        OfficeMode.OFF,
        request_floor_valve=needs_frost_floor,
        send_command=False,
        override_active=True,
        reason=override_reason,
    )


def _is_in_schedule_preheat_window(
    *,
    now_utc: int,
    office_demand: ActiveTarget,
    air_temp_c: float,
    preheat_target_c: float,
    next_active_start_utc: int | None,
    twin: contracts.ThermalTwinProtocol | None,
    exog_kt: Sequence[contracts.ExogenousStepInput],
    max_surface_temp_c: float,
) -> bool:
    """True when `SCHEDULE_INACTIVE` is inside the pre-workday AC preheat window."""
    if office_demand.source is not SetpointSource.SCHEDULE_INACTIVE:
        return False
    if office_demand.preheat_urgent:
        return True
    if next_active_start_utc is None or next_active_start_utc <= now_utc:
        return False
    if twin is None or not exog_kt:
        return False
    lead_min = estimate_office_ac_preheat_lead_time_min(
        twin=twin,
        t_air_c=air_temp_c,
        target_temp_c=preheat_target_c,
        exog_kt=exog_kt,
        p_el_ac_w=AC_PREHEAT_POWER_W,
        max_surface_temp_c=min(MAX_SURFACE_TEMP_C, float(max_surface_temp_c)),
    )
    return lead_min > 0 and now_utc >= (next_active_start_utc - lead_min * 60)


def _build_preheat_intent(
    target_temp_c: float,
    *,
    ac_available: bool,
    floor_heat_available: bool,
) -> OfficeAcIntent:
    """Builds `AC_PREHEAT` intent or floor-piggyback/off fallback if AC offline."""
    if ac_available:
        return _build_intent(
            OfficeMode.AC_PREHEAT,
            hvac_mode="heat",
            target_temp_c=target_temp_c,
            fan_mode="medium",
            request_floor_valve=floor_heat_available,
            send_command=True,
            reason=ReasonCode.OFFICE_AC_PREHEAT,
            preheat_hold=True,
        )
    return _build_intent(
        OfficeMode.FLOOR_PIGGYBACK if floor_heat_available else OfficeMode.OFF,
        request_floor_valve=floor_heat_available,
        send_command=False,
        reason=(
            ReasonCode.OFFICE_FLOOR_PIGGYBACK
            if floor_heat_available
            else ReasonCode.ON_TARGET
        ),
    )


def _evaluate_active_comfort_ac(
    *,
    office_demand: ActiveTarget,
    air_temp_c: float,
    setpoint_c: float,
    previous_mode: OfficeMode,
    prev_ac_heating: bool,
    previous_fan_mode: FanModeLiteral | None,
    preheat_hold: bool = False,
) -> OfficeAcIntent:
    """Evaluates BOOST preheat and `AC_MAINTAIN` hysteresis during comfort."""
    # Cold BOOST triggers AC_PREHEAT on "medium".
    needs_boost_preheat = office_demand.is_boost and (
        (previous_mode is OfficeMode.OFF and air_temp_c < (setpoint_c - 0.50))
        or (previous_mode is OfficeMode.AC_PREHEAT and air_temp_c < (setpoint_c - 0.20))
    )
    if needs_boost_preheat:
        return _build_intent(
            OfficeMode.AC_PREHEAT,
            hvac_mode="heat",
            target_temp_c=setpoint_c,
            fan_mode="medium",
            send_command=True,
            reason=ReasonCode.OFFICE_AC_PREHEAT,
        )

    if prev_ac_heating:
        should_heat_ac = air_temp_c < (setpoint_c + 0.50)
    elif previous_mode is OfficeMode.AC_MAINTAIN:
        should_heat_ac = air_temp_c < (setpoint_c - 0.30)
    else:
        should_heat_ac = air_temp_c < setpoint_c

    if should_heat_ac:
        selected_fan_mode = _select_maintain_fan_mode(
            setpoint_c - air_temp_c, previous_fan_mode
        )
        return _build_intent(
            OfficeMode.AC_MAINTAIN,
            hvac_mode="heat",
            target_temp_c=setpoint_c,
            fan_mode=selected_fan_mode,
            send_command=True,
            reason=ReasonCode.OFFICE_AC_MAINTAIN,
            preheat_hold=preheat_hold,
        )
    return _build_intent(
        OfficeMode.AC_MAINTAIN,
        hvac_mode="off",
        target_temp_c=None,
        fan_mode="quiet",
        send_command=True,
        reason=ReasonCode.ON_TARGET,
        preheat_hold=preheat_hold,
    )


def evaluate_hybrid_office(  # noqa: PLR0913
    *,
    now_utc: int,
    kt_demand: ZoneDemand,
    live_state: ZoneLiveState,
    floor_heat_available: bool,
    twin: contracts.ThermalTwinProtocol | None = None,
    exog_kt: Sequence[contracts.ExogenousStepInput] = (),
    next_active_start_utc: int | None = None,
    ac_status: OfficeAcStatus = OfficeAcStatus(),
    prev_intent: OfficeAcIntent | None = None,
    last_fan_mode: FanModeLiteral | None = None,
    max_surface_temp_c: float = MAX_SURFACE_TEMP_C,
) -> OfficeAcIntent:
    """Evaluates the 4-state attic office mode and split-AC intent."""
    can_send = bool(
        ac_status.available
        and not ac_status.override_active
        and not ac_status.defrosting
    )
    if not isinstance(kt_demand, ActiveTarget):
        return _evaluate_non_active_demand(
            kt_demand,
            can_send=can_send,
            mhi_override_active=ac_status.override_active,
        )
    office_demand = kt_demand

    air_temp_c = primitives.parse_finite_float(live_state.t_air_c)
    if air_temp_c is None:
        return _build_intent(
            OfficeMode.OFF,
            send_command=can_send,
            override_active=ac_status.override_active,
            reason=ReasonCode.SENSOR_STALE,
        )

    setpoint_c = office_demand.t_set_c
    preheat_target_c = max(office_demand.t_comfort_day_c, setpoint_c)
    floor_target_c = (
        preheat_target_c
        if (office_demand.preheat_urgent or office_demand.preheat_bundled_window)
        else setpoint_c
    )
    previous_mode = prev_intent.mode if prev_intent is not None else OfficeMode.OFF
    prev_ac_heating = bool(prev_intent is not None and prev_intent.hvac_mode == "heat")
    prev_preheat_hold = bool(prev_intent is not None and prev_intent.preheat_hold)
    if last_fan_mode is not None:
        previous_fan_mode: FanModeLiteral | None = last_fan_mode
    elif prev_ac_heating and prev_intent is not None:
        previous_fan_mode = prev_intent.fan_mode
    else:
        previous_fan_mode = None

    was_floor_open = bool(
        live_state.valve_open or previous_mode is OfficeMode.FLOOR_PIGGYBACK
    )
    want_floor = air_temp_c < floor_target_c or (
        was_floor_open and air_temp_c < (floor_target_c + FLOOR_PIGGYBACK_HYST_C)
    )
    frost_floor_needed = primitives.is_frost_guard_active(
        air_temp_c, was_active=was_floor_open
    )

    if ac_status.defrosting:
        return _evaluate_defrost(
            setpoint_c=(
                preheat_target_c
                if prev_preheat_hold
                and office_demand.source is SetpointSource.SCHEDULE_INACTIVE
                else setpoint_c
            ),
            previous_mode=previous_mode,
            prev_ac_heating=prev_ac_heating,
            previous_fan_mode=previous_fan_mode,
            floor_heat_available=floor_heat_available,
            want_floor=want_floor,
            mhi_override_active=ac_status.override_active,
            prev_preheat_hold=prev_preheat_hold,
        )

    if ac_status.override_active:
        return _evaluate_mhi_override(
            floor_heat_available=floor_heat_available,
            want_floor=want_floor,
            frost_floor_needed=frost_floor_needed,
        )

    # Pre-workday AC_PREHEAT via twin-driven lead time (5-min substeps).
    active_comfort = office_demand.source in _ACTIVE_SOURCES
    from_schedule_preheat = prev_preheat_hold and previous_mode in (
        OfficeMode.AC_PREHEAT,
        OfficeMode.AC_MAINTAIN,
    )
    in_schedule_preheat_hold = (
        office_demand.source is SetpointSource.SCHEDULE_INACTIVE
        and from_schedule_preheat
        and next_active_start_utc is not None
        and 0 < (next_active_start_utc - now_utc) <= AC_PREHEAT_MAX_LEAD_MIN * 60
    )
    schedule_preheat_hold_active = False
    if _is_in_schedule_preheat_window(
        now_utc=now_utc,
        office_demand=office_demand,
        air_temp_c=air_temp_c,
        preheat_target_c=preheat_target_c,
        next_active_start_utc=next_active_start_utc,
        twin=twin,
        exog_kt=exog_kt,
        max_surface_temp_c=max_surface_temp_c,
    ):
        if air_temp_c < (preheat_target_c - 0.20) and not (
            from_schedule_preheat and previous_mode is OfficeMode.AC_MAINTAIN
        ):
            return _build_preheat_intent(
                preheat_target_c,
                ac_available=ac_status.available,
                floor_heat_available=floor_heat_available,
            )
        if from_schedule_preheat:
            active_comfort = True
            setpoint_c = preheat_target_c
            floor_target_c = preheat_target_c
            schedule_preheat_hold_active = True
    elif in_schedule_preheat_hold:
        active_comfort = True
        setpoint_c = preheat_target_c
        floor_target_c = preheat_target_c
        schedule_preheat_hold_active = True

    # VACATION_PREHEAT runs AC_PREHEAT ("medium") plus optional floor
    # piggyback while the slab preheats, with Schmitt hysteresis so the
    # room does not immediately cool below target before return.
    vac_stop_c = (
        setpoint_c + 0.20
        if previous_mode is OfficeMode.AC_PREHEAT
        else setpoint_c - 0.20
    )
    if (
        office_demand.source is SetpointSource.VACATION_PREHEAT
        and previous_mode is not OfficeMode.AC_MAINTAIN
        and air_temp_c < vac_stop_c
        and ac_status.available
    ):
        return _build_intent(
            OfficeMode.AC_PREHEAT,
            hvac_mode="heat",
            target_temp_c=setpoint_c,
            fan_mode="medium",
            request_floor_valve=floor_heat_available,
            send_command=True,
            reason=ReasonCode.OFFICE_AC_PREHEAT,
        )

    # Hard 15.0 °C minimum/frost protection: when attic air drops below
    # 15.0 °C outside active comfort (or while piggybacking during severe
    # frost), quiet AC_MAINTAIN protects the 15.0 °C floor until 15.5 °C.
    in_ac_frost_band = primitives.is_frost_guard_active(
        air_temp_c,
        was_active=(previous_mode is OfficeMode.AC_MAINTAIN and prev_ac_heating),
    )
    if (
        ac_status.available
        and (not active_comfort or floor_heat_available)
        and in_ac_frost_band
    ):
        return _build_intent(
            OfficeMode.AC_MAINTAIN,
            hvac_mode="heat",
            target_temp_c=max(EMERGENCY_MIN_AIR_C, setpoint_c),
            fan_mode="quiet",
            send_command=True,
            reason=ReasonCode.OFFICE_AC_MAINTAIN,
        )

    idle_reason = (
        ReasonCode.AWAY
        if office_demand.source is SetpointSource.AWAY
        else ReasonCode.ON_TARGET
    )
    if floor_heat_available:
        return _floor_piggyback(
            air_temp_c,
            floor_target_c,
            was_floor_open=was_floor_open,
            ac_available=ac_status.available,
            idle_reason=idle_reason,
        )

    if not ac_status.available:
        no_ac_reason = (
            ReasonCode.FROST_GUARD if frost_floor_needed else ReasonCode.ON_TARGET
        )
        return _build_intent(
            OfficeMode.OFF,
            request_floor_valve=frost_floor_needed,
            send_command=False,
            reason=no_ac_reason,
        )

    if not active_comfort:
        return _build_intent(
            OfficeMode.OFF,
            send_command=True,
            reason=idle_reason,
        )

    return _evaluate_active_comfort_ac(
        office_demand=office_demand,
        air_temp_c=air_temp_c,
        setpoint_c=setpoint_c,
        previous_mode=previous_mode,
        prev_ac_heating=prev_ac_heating,
        previous_fan_mode=previous_fan_mode,
        preheat_hold=schedule_preheat_hold_active,
    )
