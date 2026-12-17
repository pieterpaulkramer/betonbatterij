"""Real-time 1-minute Sonoff 2.8 kW mutex, target cutoff & DHW streak tracker.

Single owner of 2-phase WP/Sonoff hardware mutex (preventing concurrent WP
Tank/backup heater and Sonoff operation), `62 °C` legionella target cutoff +
`2 K` hysteresis, stale-sensor stop/deferral (gated on `DhwLiveState` sensor
freshness from `ha_state_reader.py`), and rising-edge `>= 60 °C` (15 min) /
hot-hold (5 min) streaks. Overheating protection is handled natively by the
immersion element's built-in ~70 °C hardware thermostat, not by this module.
Pure Python (`"requirements": []`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from .. import primitives
from ..control_contracts import (
    DhwLiveState,
    DhwRuntimeState,
    ReasonCode,
)

LEGIONELLA_STERILIZE_C: float = 60.0
LEGIONELLA_STREAK_RESET_C: float = 59.5
LEGIONELLA_HOLD_S: int = 900
LEGIONELLA_HYSTERESIS_C: float = 2.0


@dataclass(frozen=True, slots=True)
class SonoffStepResult:
    """Immutable 1-minute output of `step_sonoff_guard`."""

    sonoff_cmd: bool | None
    desired_sonoff_on: bool
    owned_by_bb: bool
    defer_planned_dhw: bool
    dhw_runtime: DhwRuntimeState
    reason: ReasonCode | None = None


def _resolve_ref_temp_c(dhw_live: DhwLiveState) -> float | None:
    return primitives.resolve_dhw_ref_temp_c(
        dhw_live.t_top_c,
        dhw_live.t_ntc_c,
        top_fresh=dhw_live.top_fresh,
        ntc_fresh=dhw_live.ntc_fresh,
    )


def _update_streaks(
    dhw_rt: DhwRuntimeState,
    reference_tank_temp_c: float | None,
    threeway_valve: Literal["Room", "Tank", "unknown"],
    target_c: float,
    now_utc: int,
    step_s: int,
    *,
    tank_just_completed: bool,
) -> DhwRuntimeState:
    """Updates edge-triggered 60 °C (900 s) and hot-hold (300 s) streaks."""
    prev_above_60c_s = dhw_rt.legionella_above_60c_s
    last_legionella_utc = dhw_rt.last_legionella_60c_utc
    if (
        reference_tank_temp_c is None
        or reference_tank_temp_c < LEGIONELLA_STREAK_RESET_C
    ):
        next_above_60c_s = 0
    elif reference_tank_temp_c >= LEGIONELLA_STERILIZE_C:
        next_above_60c_s = prev_above_60c_s + step_s
        if prev_above_60c_s < LEGIONELLA_HOLD_S <= next_above_60c_s:
            last_legionella_utc = now_utc
    else:
        # [59.5, 60.0) °C hysteresis deadband: freeze the streak counter
        # (neither increment nor reset) to absorb sensor jitter near 60 °C.
        next_above_60c_s = prev_above_60c_s

    prev_hot_streak_s = dhw_rt.dhw_hot_streak_s
    last_dhw_utc = dhw_rt.last_dhw_completed_utc
    tank_is_hot = (
        reference_tank_temp_c is not None
        and reference_tank_temp_c >= target_c - primitives.DHW_HOT_SKIP_MARGIN_C
    )
    if threeway_valve == "Tank":
        next_hot_streak_s = 0
    elif tank_just_completed:
        last_dhw_utc = now_utc
        if tank_is_hot:
            next_hot_streak_s = max(
                prev_hot_streak_s + step_s, primitives.DHW_HOT_SKIP_HOLD_S
            )
        else:
            next_hot_streak_s = 0
    elif tank_is_hot:
        next_hot_streak_s = prev_hot_streak_s + step_s
        if prev_hot_streak_s < primitives.DHW_HOT_SKIP_HOLD_S <= next_hot_streak_s:
            last_dhw_utc = now_utc
    else:
        next_hot_streak_s = 0

    return replace(
        dhw_rt,
        legionella_above_60c_s=next_above_60c_s,
        last_legionella_60c_utc=last_legionella_utc,
        dhw_hot_streak_s=next_hot_streak_s,
        last_dhw_completed_utc=last_dhw_utc,
    )


def update_passive_dhw_streaks(
    dhw_rt: DhwRuntimeState,
    dhw_live: DhwLiveState,
    *,
    dhw_target_c: float,
    now_utc: int,
    dt_s: float = 60.0,
    tank_just_completed: bool = False,
) -> DhwRuntimeState:
    """Updates DHW and legionella temperature streaks passively (read-only)."""
    step_s = max(0, round(dt_s))
    return _update_streaks(
        dhw_rt,
        _resolve_ref_temp_c(dhw_live),
        dhw_live.threeway_valve,
        dhw_target_c,
        now_utc,
        step_s,
        tank_just_completed=tank_just_completed,
    )


def _build_result(
    base_rt: DhwRuntimeState,
    *,
    sonoff_command: bool | None,
    desired_on: bool,
    owned: bool,
    defer_dhw: bool,
    reason: ReasonCode | None,
    session_latched: bool | None = None,
) -> SonoffStepResult:
    """Constructs an immutable `SonoffStepResult` and updated `DhwRuntimeState`."""
    next_latched = (
        base_rt.legionella_session_latched
        if session_latched is None
        else session_latched
    )
    updated_runtime = replace(
        base_rt,
        legionella_owned_by_bb=owned,
        legionella_session_latched=next_latched,
    )
    return SonoffStepResult(
        sonoff_cmd=sonoff_command,
        desired_sonoff_on=desired_on,
        owned_by_bb=owned,
        defer_planned_dhw=defer_dhw,
        dhw_runtime=updated_runtime,
        reason=reason,
    )


def step_sonoff_guard(
    dhw_rt: DhwRuntimeState,
    dhw_live: DhwLiveState,
    *,
    legionella_requested: bool,
    wp_cooling_active: bool,
    dhw_target_c: float,
    cutoff_c: float,
    now_utc: int,
    dt_s: float = 60.0,
    tank_just_completed: bool = False,
) -> SonoffStepResult:
    """Executes one deterministic 1-minute Sonoff mutex, target-cutoff & streak tick."""
    step_s = max(0, round(dt_s))
    live_on = dhw_live.sonoff_heater_on is True
    owned_by_bb = dhw_rt.legionella_owned_by_bb
    reference_tank_temp_c = _resolve_ref_temp_c(dhw_live)

    next_rt = _update_streaks(
        dhw_rt,
        reference_tank_temp_c,
        dhw_live.threeway_valve,
        dhw_target_c,
        now_utc,
        step_s,
        tank_just_completed=tank_just_completed,
    )
    session_latched = next_rt.legionella_session_latched
    if not legionella_requested or (
        reference_tank_temp_c is not None
        and reference_tank_temp_c < cutoff_c - LEGIONELLA_HYSTERESIS_C
    ):
        session_latched = False
    base_rt = replace(next_rt, legionella_session_latched=session_latched)

    if dhw_live.wp_internal_heater_on or dhw_live.threeway_valve == "Tank":
        if live_on or owned_by_bb:
            return _build_result(
                base_rt,
                sonoff_command=False,
                desired_on=False,
                owned=False,
                defer_dhw=False,
                reason=ReasonCode.SAFE_HOLD,
                session_latched=False,
            )
        return _build_result(
            base_rt,
            sonoff_command=None,
            desired_on=False,
            owned=False,
            defer_dhw=False,
            reason=None,
        )

    if reference_tank_temp_c is None:
        if owned_by_bb:
            return _build_result(
                base_rt,
                sonoff_command=False,
                desired_on=False,
                owned=False,
                defer_dhw=False,
                reason=ReasonCode.SENSOR_STALE,
                session_latched=False,
            )
        stale_reason = (
            ReasonCode.SENSOR_STALE if legionella_requested or live_on else None
        )
        return _build_result(
            base_rt,
            sonoff_command=None,
            desired_on=False,
            owned=False,
            defer_dhw=live_on,
            reason=stale_reason,
        )

    if wp_cooling_active:
        is_external_sonoff_active = live_on and not owned_by_bb
        stop_command = False if owned_by_bb else None
        return _build_result(
            base_rt,
            sonoff_command=stop_command,
            desired_on=False,
            owned=False,
            defer_dhw=is_external_sonoff_active,
            reason=ReasonCode.WP_COOLING,
            session_latched=False,
        )

    # Preserve manual/external Sonoff runs (`not owned_by_bb`) rather than
    # turning them off; only WP Tank/backup-heater safety overrides them above.
    if live_on and not owned_by_bb:
        return _build_result(
            base_rt,
            sonoff_command=None,
            desired_on=False,
            owned=False,
            defer_dhw=True,
            reason=ReasonCode.LEGIONELLA_ACTIVE,
        )

    if legionella_requested:
        if reference_tank_temp_c >= cutoff_c or base_rt.legionella_session_latched:
            stop_command = False if owned_by_bb else None
            # Hold planned WP DHW while `live_on` is still True so the Sonoff
            # stop command propagates before the 3-way valve switches to Tank.
            return _build_result(
                base_rt,
                sonoff_command=stop_command,
                desired_on=False,
                owned=False,
                defer_dhw=live_on,
                reason=ReasonCode.ON_TARGET,
                session_latched=True,
            )
        start_command = True if not live_on else None
        return _build_result(
            base_rt,
            sonoff_command=start_command,
            desired_on=True,
            owned=True,
            defer_dhw=True,
            reason=ReasonCode.LEGIONELLA_ACTIVE,
        )

    if owned_by_bb:
        # Hold planned WP DHW for a tick while the stop command propagates.
        return _build_result(
            base_rt,
            sonoff_command=False,
            desired_on=False,
            owned=False,
            defer_dhw=live_on,
            reason=None,
        )
    return _build_result(
        base_rt,
        sonoff_command=None,
        desired_on=False,
        owned=False,
        defer_dhw=False,
        reason=None,
    )
