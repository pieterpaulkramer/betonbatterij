"""Four-state hybrid attic office controller (Layer 2a).

Runs strictly AFTER `ZoneArbiter` and coordinates the attic split-AC with the
attic floor loop across `OFF`, `AC_PREHEAT`, `AC_MAINTAIN`, and strict
floor-only `FLOOR_PIGGYBACK`. Pure Python (`"requirements": []`) with zero HA,
NumPy, SciPy, `engine`, `priors`, or NL UI-string dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from custom_components.betonbatterij.domain import (
    contracts,
    layer2_contracts,
    time_utils,
    zones,
)

AC_PREHEAT_POWER_W: float = 900.0
AC_PREHEAT_DT_S: float = float(layer2_contracts.DT_PLAN_S)
MAX_SURFACE_TEMP_C: float = 27.0
FLOOR_PIGGYBACK_HYST_C: float = 0.15
EMERGENCY_MIN_AIR_C: float = zones.EMERGENCY_MIN_AIR_C
FROST_EXIT_MARGIN_C: float = 0.50

_ACTIVE_SOURCES = frozenset(
    {
        layer2_contracts.SetpointSource.SCHEDULE_ACTIVE,
        layer2_contracts.SetpointSource.FIXED_COMFORT,
        layer2_contracts.SetpointSource.BOOST,
        layer2_contracts.SetpointSource.OVERRIDE,
        layer2_contracts.SetpointSource.VACATION_PREHEAT,
        layer2_contracts.SetpointSource.GUESTS,
    }
)


def estimate_office_ac_preheat_lead_time_min(
    *,
    twin: contracts.ThermalTwinProtocol | None,
    t_air_c: float,
    target_temp_c: float,
    exog_kt: Sequence[contracts.ExogenousStepInput] = (),
    p_el_ac_w: float = AC_PREHEAT_POWER_W,
    max_surface_temp_c: float = MAX_SURFACE_TEMP_C,
    dt_s: float = AC_PREHEAT_DT_S,
) -> int:
    """Estimates split-AC preheat lead time [min] on 15-min `exog_kt`.

    Calls `twin.estimate_preheat_lead_time("kt", ..., q_fh_max_w=0.0,
    p_el_ac_w=900.0, max_surface_temp_c=27.0, dt_s=900.0)` when available,
    falling back to `4.0 °C/h + 5 min` clamped to `[10, 45] min`.
    """
    if float(t_air_c) >= float(target_temp_c):
        return 0
    if twin is not None and exog_kt:
        preheat_estimate = twin.estimate_preheat_lead_time(
            zone="kt",
            target_temp_c=float(target_temp_c),
            exog_forecast=exog_kt,
            q_fh_max_w=0.0,
            p_el_ac_w=float(p_el_ac_w),
            max_surface_temp_c=float(max_surface_temp_c),
            dt_s=float(dt_s),
        )
        return max(10, min(60, int(preheat_estimate.lead_time_min) + 5))
    deficit_c = max(0.0, float(target_temp_c) - float(t_air_c))
    raw_lead_min = math.ceil((deficit_c / 4.0) * 60.0 + 5.0)
    return max(10, min(45, int(raw_lead_min)))


def _select_maintain_fan_mode(
    deficit_c: float,
    previous_fan_mode: layer2_contracts.FanModeLiteral | None,
) -> layer2_contracts.FanModeLiteral:
    """Selects `'quiet'` or `'low'` fan speed with `[0.3, 0.5] °C` hysteresis."""
    if deficit_c > 0.50:
        return "low"
    if deficit_c <= 0.30:
        return "quiet"
    if previous_fan_mode == "low":
        return "low"
    return "quiet"


class HybridOfficeController:
    """Stateless 4-state hybrid attic office controller consuming `ZoneDemand`."""

    def __init__(
        self,
        *,
        p_el_ac_preheat_w: float = AC_PREHEAT_POWER_W,
        default_swing_mode: Literal["lowest", "normal"] = "lowest",
    ) -> None:
        """Initializes split-AC preheat power [W] and vertical louver preset."""
        self._p_el_ac_preheat_w = max(100.0, float(p_el_ac_preheat_w))
        self._swing_mode: Literal["lowest", "normal"] = default_swing_mode

    def _build_intent(
        self,
        mode: layer2_contracts.OfficeMode,
        *,
        hvac_mode: Literal["heat", "off"] = "off",
        target_temp_c: float | None = None,
        fan_mode: layer2_contracts.FanModeLiteral = "quiet",
        request_floor_valve: bool = False,
        send_command: bool = True,
        override_active: bool = False,
        reason: layer2_contracts.ReasonCode = (layer2_contracts.ReasonCode.ON_TARGET),
    ) -> layer2_contracts.OfficeAcIntent:
        """Constructs an immutable `OfficeAcIntent`."""
        return layer2_contracts.OfficeAcIntent(
            mode=mode,
            hvac_mode=hvac_mode,
            target_temp_c=target_temp_c,
            fan_mode=fan_mode,
            swing_mode=self._swing_mode,
            request_floor_valve=request_floor_valve,
            send_command=send_command,
            override_respected=override_active,
            reason=reason,
        )

    def _floor_piggyback(
        self,
        air_temp_c: float,
        setpoint_c: float,
        *,
        was_floor_open: bool,
        ac_available: bool,
        idle_reason: layer2_contracts.ReasonCode,
    ) -> layer2_contracts.OfficeAcIntent:
        """Strict floor-only `FLOOR_PIGGYBACK` (zero combined floor + AC)."""
        needs_floor_heat = air_temp_c < setpoint_c or (
            was_floor_open and air_temp_c < (setpoint_c + FLOOR_PIGGYBACK_HYST_C)
        )
        if not needs_floor_heat:
            return self._build_intent(
                layer2_contracts.OfficeMode.OFF,
                send_command=ac_available,
                reason=idle_reason,
            )
        return self._build_intent(
            layer2_contracts.OfficeMode.FLOOR_PIGGYBACK,
            hvac_mode="off",
            target_temp_c=None,
            request_floor_valve=True,
            send_command=ac_available,
            reason=layer2_contracts.ReasonCode.OFFICE_FLOOR_PIGGYBACK,
        )

    def _evaluate_non_active_demand(
        self,
        kt_demand: (
            layer2_contracts.GlobalStop
            | layer2_contracts.SensorLockout
            | layer2_contracts.ManualOff
        ),
        *,
        can_send: bool,
        mhi_override_active: bool,
    ) -> layer2_contracts.OfficeAcIntent:
        """Handles `GlobalStop`, `SensorLockout`, and `ManualOff` demands."""
        match kt_demand:
            case (
                layer2_contracts.GlobalStop(reason=stop_reason)
                | layer2_contracts.SensorLockout(reason=stop_reason)
            ):
                return self._build_intent(
                    layer2_contracts.OfficeMode.OFF,
                    send_command=can_send,
                    override_active=mhi_override_active,
                    reason=stop_reason,
                )
            case layer2_contracts.ManualOff():
                stop_reason = (
                    layer2_contracts.ReasonCode.OFFICE_OVERRIDE
                    if mhi_override_active
                    else layer2_contracts.ReasonCode.MANUAL_OFF
                )
                return self._build_intent(
                    layer2_contracts.OfficeMode.OFF,
                    send_command=can_send,
                    override_active=mhi_override_active,
                    reason=stop_reason,
                )

    def _evaluate_defrost(
        self,
        *,
        setpoint_c: float,
        previous_mode: layer2_contracts.OfficeMode,
        prev_ac_heating: bool,
        previous_fan_mode: layer2_contracts.FanModeLiteral | None,
        floor_heat_available: bool,
        want_floor: bool,
        mhi_override_active: bool,
    ) -> layer2_contracts.OfficeAcIntent:
        """Handles MHI outdoor-unit defrost veto with optional floor piggyback."""
        floor_piggyback_ok = bool(floor_heat_available and want_floor)
        defrost_mode = (
            layer2_contracts.OfficeMode.FLOOR_PIGGYBACK
            if floor_piggyback_ok
            else previous_mode
        )
        defrost_hvac: Literal["heat", "off"] = "heat" if prev_ac_heating else "off"
        defrost_target_c = setpoint_c if prev_ac_heating else None
        defrost_fan: layer2_contracts.FanModeLiteral = (
            previous_fan_mode if previous_fan_mode is not None else "quiet"
        )
        return self._build_intent(
            defrost_mode,
            hvac_mode=defrost_hvac,
            target_temp_c=defrost_target_c,
            fan_mode=defrost_fan,
            request_floor_valve=floor_piggyback_ok,
            send_command=False,
            override_active=mhi_override_active,
            reason=layer2_contracts.ReasonCode.OFFICE_AC_DEFROST,
        )

    def _evaluate_mhi_override(
        self,
        *,
        floor_heat_available: bool,
        want_floor: bool,
        frost_floor_needed: bool,
    ) -> layer2_contracts.OfficeAcIntent:
        """Respects active MHI IR/UI override while permitting floor piggyback."""
        if floor_heat_available and want_floor:
            return self._build_intent(
                layer2_contracts.OfficeMode.FLOOR_PIGGYBACK,
                request_floor_valve=True,
                send_command=False,
                override_active=True,
                reason=layer2_contracts.ReasonCode.OFFICE_OVERRIDE,
            )
        needs_frost_floor = not floor_heat_available and frost_floor_needed
        override_reason = (
            layer2_contracts.ReasonCode.FROST_GUARD
            if needs_frost_floor
            else layer2_contracts.ReasonCode.OFFICE_OVERRIDE
        )
        return self._build_intent(
            layer2_contracts.OfficeMode.OFF,
            request_floor_valve=needs_frost_floor,
            send_command=False,
            override_active=True,
            reason=override_reason,
        )

    def _evaluate_schedule_preheat(
        self,
        *,
        now_utc: int,
        office_demand: layer2_contracts.ActiveTarget,
        air_temp_c: float,
        setpoint_c: float,
        active_comfort: bool,
        previous_mode: layer2_contracts.OfficeMode,
        floor_heat_available: bool,
        ac_available: bool,
        twin: contracts.ThermalTwinProtocol | None,
        exog_kt: Sequence[contracts.ExogenousStepInput],
        next_active_start_utc: int | None,
        max_surface_temp_c: float,
    ) -> tuple[layer2_contracts.OfficeAcIntent | None, bool, float]:
        """Evaluates pre-workday `AC_PREHEAT` on 15-min `exog_kt`."""
        if (
            office_demand.source
            is not layer2_contracts.SetpointSource.SCHEDULE_INACTIVE
        ):
            return None, active_comfort, setpoint_c
        if not (
            office_demand.preheat_urgent
            or (next_active_start_utc is not None and next_active_start_utc > now_utc)
        ):
            return None, active_comfort, setpoint_c

        preheat_target_c = max(office_demand.t_comfort_day_c, setpoint_c)
        lead_min = estimate_office_ac_preheat_lead_time_min(
            twin=twin,
            t_air_c=air_temp_c,
            target_temp_c=preheat_target_c,
            exog_kt=exog_kt,
            p_el_ac_w=self._p_el_ac_preheat_w,
            max_surface_temp_c=min(MAX_SURFACE_TEMP_C, float(max_surface_temp_c)),
            dt_s=AC_PREHEAT_DT_S,
        )
        in_preheat_window = office_demand.preheat_urgent or (
            lead_min > 0
            and next_active_start_utc is not None
            and now_utc >= (next_active_start_utc - lead_min * 60)
        )
        if not in_preheat_window:
            return None, active_comfort, setpoint_c
        if air_temp_c < (preheat_target_c - 0.20):
            if ac_available:
                return (
                    self._build_intent(
                        layer2_contracts.OfficeMode.AC_PREHEAT,
                        hvac_mode="heat",
                        target_temp_c=preheat_target_c,
                        fan_mode="medium",
                        request_floor_valve=floor_heat_available,
                        send_command=True,
                        reason=layer2_contracts.ReasonCode.OFFICE_AC_PREHEAT,
                    ),
                    active_comfort,
                    setpoint_c,
                )
            if floor_heat_available:
                fallback_mode = layer2_contracts.OfficeMode.FLOOR_PIGGYBACK
                fallback_reason = layer2_contracts.ReasonCode.OFFICE_FLOOR_PIGGYBACK
            else:
                fallback_mode = layer2_contracts.OfficeMode.OFF
                fallback_reason = layer2_contracts.ReasonCode.ON_TARGET
            return (
                self._build_intent(
                    fallback_mode,
                    request_floor_valve=floor_heat_available,
                    send_command=False,
                    reason=fallback_reason,
                ),
                active_comfort,
                setpoint_c,
            )
        if previous_mode is layer2_contracts.OfficeMode.AC_PREHEAT:
            return None, True, preheat_target_c
        return None, active_comfort, setpoint_c

    def _evaluate_active_comfort_ac(
        self,
        *,
        office_demand: layer2_contracts.ActiveTarget,
        air_temp_c: float,
        setpoint_c: float,
        previous_mode: layer2_contracts.OfficeMode,
        prev_ac_heating: bool,
        previous_fan_mode: layer2_contracts.FanModeLiteral | None,
    ) -> layer2_contracts.OfficeAcIntent:
        """Evaluates BOOST preheat and `AC_MAINTAIN` hysteresis during comfort."""
        # Cold BOOST triggers AC_PREHEAT on "medium".
        needs_boost_preheat = (
            office_demand.is_boost
            or office_demand.source is layer2_contracts.SetpointSource.BOOST
        ) and (
            (
                previous_mode is layer2_contracts.OfficeMode.OFF
                and air_temp_c < (setpoint_c - 0.50)
            )
            or (
                previous_mode is layer2_contracts.OfficeMode.AC_PREHEAT
                and air_temp_c < (setpoint_c - 0.20)
            )
        )
        if needs_boost_preheat:
            return self._build_intent(
                layer2_contracts.OfficeMode.AC_PREHEAT,
                hvac_mode="heat",
                target_temp_c=setpoint_c,
                fan_mode="medium",
                send_command=True,
                reason=layer2_contracts.ReasonCode.OFFICE_AC_PREHEAT,
            )

        if prev_ac_heating:
            should_heat_ac = air_temp_c < (setpoint_c + 0.50)
        elif previous_mode is layer2_contracts.OfficeMode.AC_MAINTAIN:
            should_heat_ac = air_temp_c < (setpoint_c - 0.30)
        else:
            should_heat_ac = air_temp_c < setpoint_c

        if should_heat_ac:
            selected_fan_mode = _select_maintain_fan_mode(
                setpoint_c - air_temp_c, previous_fan_mode
            )
            return self._build_intent(
                layer2_contracts.OfficeMode.AC_MAINTAIN,
                hvac_mode="heat",
                target_temp_c=setpoint_c,
                fan_mode=selected_fan_mode,
                send_command=True,
                reason=layer2_contracts.ReasonCode.OFFICE_AC_MAINTAIN,
            )
        return self._build_intent(
            layer2_contracts.OfficeMode.AC_MAINTAIN,
            hvac_mode="off",
            target_temp_c=None,
            fan_mode="quiet",
            send_command=True,
            reason=layer2_contracts.ReasonCode.ON_TARGET,
        )

    def evaluate(
        self,
        *,
        now_utc: int,
        kt_demand: layer2_contracts.ZoneDemand,
        live_state: layer2_contracts.ZoneLiveState,
        floor_heat_available: bool,
        twin: contracts.ThermalTwinProtocol | None = None,
        exog_kt: Sequence[contracts.ExogenousStepInput] = (),
        next_active_start_utc: int | None = None,
        ac_available: bool = True,
        mhi_override_active: bool = False,
        ac_defrosting: bool = False,
        prev_intent: layer2_contracts.OfficeAcIntent | None = None,
        last_fan_mode: layer2_contracts.FanModeLiteral | None = None,
        max_surface_temp_c: float = MAX_SURFACE_TEMP_C,
    ) -> layer2_contracts.OfficeAcIntent:
        """Evaluates the 4-state attic office mode and split-AC intent."""
        can_send = bool(ac_available and not mhi_override_active and not ac_defrosting)
        if not isinstance(kt_demand, layer2_contracts.ActiveTarget):
            return self._evaluate_non_active_demand(
                kt_demand,
                can_send=can_send,
                mhi_override_active=mhi_override_active,
            )
        office_demand = kt_demand

        air_temp_c = time_utils.parse_finite_float(live_state.t_air_c)
        if air_temp_c is None:
            return self._build_intent(
                layer2_contracts.OfficeMode.OFF,
                send_command=can_send,
                override_active=mhi_override_active,
                reason=layer2_contracts.ReasonCode.SENSOR_STALE,
            )

        setpoint_c = office_demand.t_set_c
        previous_mode = (
            prev_intent.mode
            if prev_intent is not None
            else layer2_contracts.OfficeMode.OFF
        )
        prev_ac_heating = bool(
            prev_intent is not None and prev_intent.hvac_mode == "heat"
        )
        if last_fan_mode is not None:
            previous_fan_mode: layer2_contracts.FanModeLiteral | None = last_fan_mode
        elif prev_ac_heating and prev_intent is not None:
            previous_fan_mode = prev_intent.fan_mode
        else:
            previous_fan_mode = None

        was_floor_open = bool(
            live_state.valve_open
            or previous_mode is layer2_contracts.OfficeMode.FLOOR_PIGGYBACK
        )
        want_floor = air_temp_c < setpoint_c or (
            was_floor_open and air_temp_c < (setpoint_c + FLOOR_PIGGYBACK_HYST_C)
        )
        frost_floor_needed = air_temp_c < EMERGENCY_MIN_AIR_C or (
            was_floor_open and air_temp_c < (EMERGENCY_MIN_AIR_C + FROST_EXIT_MARGIN_C)
        )

        if ac_defrosting:
            return self._evaluate_defrost(
                setpoint_c=setpoint_c,
                previous_mode=previous_mode,
                prev_ac_heating=prev_ac_heating,
                previous_fan_mode=previous_fan_mode,
                floor_heat_available=floor_heat_available,
                want_floor=want_floor,
                mhi_override_active=mhi_override_active,
            )

        if mhi_override_active:
            return self._evaluate_mhi_override(
                floor_heat_available=floor_heat_available,
                want_floor=want_floor,
                frost_floor_needed=frost_floor_needed,
            )

        # Pre-workday AC_PREHEAT on 15-min exog_kt (dt_s=900 s).
        active_comfort = office_demand.source in _ACTIVE_SOURCES
        preheat_intent, active_comfort, setpoint_c = self._evaluate_schedule_preheat(
            now_utc=now_utc,
            office_demand=office_demand,
            air_temp_c=air_temp_c,
            setpoint_c=setpoint_c,
            active_comfort=active_comfort,
            previous_mode=previous_mode,
            floor_heat_available=floor_heat_available,
            ac_available=ac_available,
            twin=twin,
            exog_kt=exog_kt,
            next_active_start_utc=next_active_start_utc,
            max_surface_temp_c=max_surface_temp_c,
        )
        if preheat_intent is not None:
            return preheat_intent

        # VACATION_PREHEAT runs AC_PREHEAT ("medium") plus optional floor
        # piggyback while the slab preheats.
        if (
            office_demand.source is layer2_contracts.SetpointSource.VACATION_PREHEAT
            and air_temp_c < (setpoint_c - 0.20)
            and ac_available
        ):
            return self._build_intent(
                layer2_contracts.OfficeMode.AC_PREHEAT,
                hvac_mode="heat",
                target_temp_c=setpoint_c,
                fan_mode="medium",
                request_floor_valve=floor_heat_available,
                send_command=True,
                reason=layer2_contracts.ReasonCode.OFFICE_AC_PREHEAT,
            )

        # Hard 15.0 °C minimum/frost protection: when attic air drops below
        # 15.0 °C outside active comfort (or while piggybacking during severe
        # frost), quiet AC_MAINTAIN protects the 15.0 °C floor until 15.5 °C.
        in_ac_frost_band = air_temp_c < EMERGENCY_MIN_AIR_C or (
            previous_mode is layer2_contracts.OfficeMode.AC_MAINTAIN
            and prev_ac_heating
            and air_temp_c < (EMERGENCY_MIN_AIR_C + FROST_EXIT_MARGIN_C)
        )
        if (
            ac_available
            and (not active_comfort or floor_heat_available)
            and in_ac_frost_band
        ):
            return self._build_intent(
                layer2_contracts.OfficeMode.AC_MAINTAIN,
                hvac_mode="heat",
                target_temp_c=max(EMERGENCY_MIN_AIR_C, setpoint_c),
                fan_mode="quiet",
                send_command=True,
                reason=layer2_contracts.ReasonCode.OFFICE_AC_MAINTAIN,
            )

        if floor_heat_available:
            idle_reason = (
                layer2_contracts.ReasonCode.AWAY
                if office_demand.source is layer2_contracts.SetpointSource.AWAY
                else layer2_contracts.ReasonCode.ON_TARGET
            )
            return self._floor_piggyback(
                air_temp_c,
                setpoint_c,
                was_floor_open=was_floor_open,
                ac_available=ac_available,
                idle_reason=idle_reason,
            )

        if not ac_available:
            no_ac_reason = (
                layer2_contracts.ReasonCode.FROST_GUARD
                if frost_floor_needed
                else layer2_contracts.ReasonCode.ON_TARGET
            )
            return self._build_intent(
                layer2_contracts.OfficeMode.OFF,
                request_floor_valve=frost_floor_needed,
                send_command=False,
                reason=no_ac_reason,
            )

        if not active_comfort:
            inactive_reason = (
                layer2_contracts.ReasonCode.AWAY
                if office_demand.source is layer2_contracts.SetpointSource.AWAY
                else layer2_contracts.ReasonCode.ON_TARGET
            )
            return self._build_intent(
                layer2_contracts.OfficeMode.OFF,
                send_command=True,
                reason=inactive_reason,
            )

        return self._evaluate_active_comfort_ac(
            office_demand=office_demand,
            air_temp_c=air_temp_c,
            setpoint_c=setpoint_c,
            previous_mode=previous_mode,
            prev_ac_heating=prev_ac_heating,
            previous_fan_mode=previous_fan_mode,
        )


__all__ = [
    "AC_PREHEAT_DT_S",
    "AC_PREHEAT_POWER_W",
    "HybridOfficeController",
    "estimate_office_ac_preheat_lead_time_min",
]
