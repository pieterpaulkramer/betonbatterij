"""Real-time 1-minute Sonoff 2.8 kW mutex, target cutoff & DHW streak tracker.

Single owner of 2-phase WP/Sonoff hardware mutex (preventing concurrent WP
Tank/backup heater and Sonoff operation), `62 °C` legionella target cutoff +
`2 K` hysteresis, `600 s` stale-sensor deferral, and rising-edge `>= 60 °C`
(15 min) / hot-hold (5 min) streaks. Overheating protection is handled natively
by the immersion element's built-in ~70 °C hardware thermostat, not by this
module. Pure Python (`"requirements": []`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from custom_components.betonbatterij.domain import layer2_contracts, time_utils

DHW_SENSOR_FRESH_MAX_AGE_S: int = 600
LEGIONELLA_STERILIZE_C: float = 60.0
LEGIONELLA_STREAK_RESET_C: float = 59.5
LEGIONELLA_HOLD_S: int = 900
DHW_HOT_SKIP_MARGIN_C: float = 1.0
DHW_HOT_SKIP_HOLD_S: int = 300
LEGIONELLA_HYSTERESIS_C: float = 2.0


@dataclass(frozen=True, slots=True)
class SonoffStepResult:
    """Immutable 1-minute output of `step_sonoff_guard`."""

    sonoff_cmd: bool | None
    desired_sonoff_on: bool
    owned_by_bb: bool
    defer_planned_dhw: bool
    dhw_runtime: layer2_contracts.DhwRuntimeState
    reason: layer2_contracts.ReasonCode | None = None


@dataclass(frozen=True, slots=True)
class _SonoffTickState:
    """Intermediate per-tick streak and session state for `step_sonoff_guard`."""

    dhw_rt: layer2_contracts.DhwRuntimeState
    next_above_60c_s: int
    last_legionella_utc: int | None
    next_hot_streak_s: int
    last_dhw_utc: int | None
    session_latched: bool


def resolve_dhw_ref_temp_c(
    t_dhw_top_c: float | None,
    t_dhw_ntc_c: float | None,
    *,
    top_fresh: bool,
    ntc_fresh: bool,
) -> float | None:
    """Returns fresh upper-tank temperature (`t_top` primary, `t_ntc` fallback)."""
    if top_fresh:
        parsed_top_c = time_utils.parse_finite_float(t_dhw_top_c)
        if parsed_top_c is not None:
            return parsed_top_c
    if ntc_fresh:
        parsed_ntc_c = time_utils.parse_finite_float(t_dhw_ntc_c)
        if parsed_ntc_c is not None:
            return parsed_ntc_c
    return None


def _update_streaks(
    dhw_rt: layer2_contracts.DhwRuntimeState,
    reference_tank_temp_c: float | None,
    threeway_valve: str | None,
    target_c: float,
    now_utc: int,
    step_s: int,
    *,
    tank_just_completed: bool,
) -> tuple[int, int | None, int, int | None]:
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
        next_above_60c_s = prev_above_60c_s

    prev_hot_streak_s = dhw_rt.dhw_hot_streak_s
    last_dhw_utc = dhw_rt.last_dhw_completed_utc
    tank_is_hot = (
        reference_tank_temp_c is not None
        and reference_tank_temp_c >= target_c - DHW_HOT_SKIP_MARGIN_C
    )
    if threeway_valve == "Tank":
        next_hot_streak_s = 0
    elif tank_just_completed:
        last_dhw_utc = now_utc
        if tank_is_hot:
            next_hot_streak_s = max(prev_hot_streak_s + step_s, DHW_HOT_SKIP_HOLD_S)
        else:
            next_hot_streak_s = 0
    elif tank_is_hot:
        next_hot_streak_s = prev_hot_streak_s + step_s
        if prev_hot_streak_s < DHW_HOT_SKIP_HOLD_S <= next_hot_streak_s:
            last_dhw_utc = now_utc
    else:
        next_hot_streak_s = 0

    return (
        next_above_60c_s,
        last_legionella_utc,
        next_hot_streak_s,
        last_dhw_utc,
    )


def update_passive_dhw_streaks(
    dhw_rt: layer2_contracts.DhwRuntimeState,
    *,
    wp_threeway_valve: str | None,
    t_dhw_top_c: float | None,
    t_dhw_ntc_c: float | None,
    top_fresh: bool,
    ntc_fresh: bool,
    dhw_target_c: float,
    now_utc: int,
    dt_s: float = 60.0,
    tank_just_completed: bool = False,
) -> layer2_contracts.DhwRuntimeState:
    """Updates DHW and legionella temperature streaks passively (read-only)."""
    step_s = max(0, round(dt_s))
    reference_tank_temp_c = resolve_dhw_ref_temp_c(
        t_dhw_top_c,
        t_dhw_ntc_c,
        top_fresh=top_fresh,
        ntc_fresh=ntc_fresh,
    )
    (
        next_above_60c_s,
        last_legionella_utc,
        next_hot_streak_s,
        last_dhw_utc,
    ) = _update_streaks(
        dhw_rt,
        reference_tank_temp_c,
        wp_threeway_valve,
        dhw_target_c,
        now_utc,
        step_s,
        tank_just_completed=tank_just_completed,
    )
    return replace(
        dhw_rt,
        legionella_above_60c_s=next_above_60c_s,
        last_legionella_60c_utc=last_legionella_utc,
        dhw_hot_streak_s=next_hot_streak_s,
        last_dhw_completed_utc=last_dhw_utc,
    )


def _build_result(
    state: _SonoffTickState,
    *,
    sonoff_command: bool | None,
    desired_on: bool,
    owned: bool,
    defer_dhw: bool,
    reason: layer2_contracts.ReasonCode | None,
) -> SonoffStepResult:
    """Constructs an immutable `SonoffStepResult` and updated `DhwRuntimeState`."""
    updated_runtime = replace(
        state.dhw_rt,
        last_dhw_completed_utc=state.last_dhw_utc,
        last_legionella_60c_utc=state.last_legionella_utc,
        legionella_owned_by_bb=owned,
        legionella_above_60c_s=state.next_above_60c_s,
        legionella_session_latched=state.session_latched,
        dhw_hot_streak_s=state.next_hot_streak_s,
    )
    return SonoffStepResult(
        sonoff_cmd=sonoff_command,
        desired_sonoff_on=desired_on,
        owned_by_bb=owned,
        defer_planned_dhw=defer_dhw,
        dhw_runtime=updated_runtime,
        reason=reason,
    )


def _init_tick_state(
    dhw_rt: layer2_contracts.DhwRuntimeState,
    *,
    legionella_requested: bool,
    wp_threeway_valve: str | None,
    reference_tank_temp_c: float | None,
    dhw_target_c: float,
    cutoff_c: float,
    now_utc: int,
    step_s: int,
    tank_just_completed: bool,
) -> _SonoffTickState:
    """Computes streaks and session latch state for the current tick."""
    (
        next_above_60c_s,
        last_legionella_utc,
        next_hot_streak_s,
        last_dhw_utc,
    ) = _update_streaks(
        dhw_rt,
        reference_tank_temp_c,
        wp_threeway_valve,
        dhw_target_c,
        now_utc,
        step_s,
        tank_just_completed=tank_just_completed,
    )

    session_latched = dhw_rt.legionella_session_latched
    if not legionella_requested or (
        reference_tank_temp_c is not None
        and reference_tank_temp_c < cutoff_c - LEGIONELLA_HYSTERESIS_C
    ):
        session_latched = False

    return _SonoffTickState(
        dhw_rt=dhw_rt,
        next_above_60c_s=next_above_60c_s,
        last_legionella_utc=last_legionella_utc,
        next_hot_streak_s=next_hot_streak_s,
        last_dhw_utc=last_dhw_utc,
        session_latched=session_latched,
    )


def step_sonoff_guard(
    dhw_rt: layer2_contracts.DhwRuntimeState,
    *,
    legionella_requested: bool,
    wp_threeway_valve: str | None,
    wp_internal_heater_on: bool,
    wp_cooling_active: bool,
    t_dhw_top_c: float | None,
    t_dhw_ntc_c: float | None,
    top_fresh: bool,
    ntc_fresh: bool,
    live_sonoff_on: bool | None,
    owned_by_bb: bool,
    dhw_target_c: float,
    cutoff_c: float,
    now_utc: int,
    dt_s: float = 60.0,
    tank_just_completed: bool = False,
) -> SonoffStepResult:
    """Executes one deterministic 1-minute Sonoff mutex, target-cutoff & streak tick."""
    step_s = max(0, round(dt_s))
    live_on = live_sonoff_on is True
    reference_tank_temp_c = resolve_dhw_ref_temp_c(
        t_dhw_top_c,
        t_dhw_ntc_c,
        top_fresh=top_fresh,
        ntc_fresh=ntc_fresh,
    )
    state = _init_tick_state(
        dhw_rt,
        legionella_requested=legionella_requested,
        wp_threeway_valve=wp_threeway_valve,
        reference_tank_temp_c=reference_tank_temp_c,
        dhw_target_c=dhw_target_c,
        cutoff_c=cutoff_c,
        now_utc=now_utc,
        step_s=step_s,
        tank_just_completed=tank_just_completed,
    )

    if wp_internal_heater_on or wp_threeway_valve == "Tank":
        if live_on or owned_by_bb:
            return _build_result(
                replace(state, session_latched=False),
                sonoff_command=False,
                desired_on=False,
                owned=False,
                defer_dhw=False,
                reason=layer2_contracts.ReasonCode.SAFE_HOLD,
            )
        return _build_result(
            state,
            sonoff_command=None,
            desired_on=False,
            owned=False,
            defer_dhw=False,
            reason=None,
        )

    if reference_tank_temp_c is None:
        if owned_by_bb:
            return _build_result(
                replace(state, session_latched=False),
                sonoff_command=False,
                desired_on=False,
                owned=False,
                defer_dhw=False,
                reason=layer2_contracts.ReasonCode.SENSOR_STALE,
            )
        stale_reason = (
            layer2_contracts.ReasonCode.SENSOR_STALE
            if legionella_requested or live_on
            else None
        )
        return _build_result(
            state,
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
            replace(state, session_latched=False),
            sonoff_command=stop_command,
            desired_on=False,
            owned=False,
            defer_dhw=is_external_sonoff_active,
            reason=layer2_contracts.ReasonCode.WP_COOLING,
        )

    if live_on and not owned_by_bb:
        return _build_result(
            state,
            sonoff_command=None,
            desired_on=False,
            owned=False,
            defer_dhw=True,
            reason=layer2_contracts.ReasonCode.LEGIONELLA_ACTIVE,
        )

    if legionella_requested:
        if reference_tank_temp_c >= cutoff_c or state.session_latched:
            stop_command = False if owned_by_bb else None
            return _build_result(
                replace(state, session_latched=True),
                sonoff_command=stop_command,
                desired_on=False,
                owned=False,
                defer_dhw=live_on,
                reason=layer2_contracts.ReasonCode.ON_TARGET,
            )
        start_command = True if not live_on else None
        return _build_result(
            state,
            sonoff_command=start_command,
            desired_on=True,
            owned=True,
            defer_dhw=True,
            reason=layer2_contracts.ReasonCode.LEGIONELLA_ACTIVE,
        )

    if owned_by_bb:
        return _build_result(
            state,
            sonoff_command=False,
            desired_on=False,
            owned=False,
            defer_dhw=live_on,
            reason=None,
        )
    return _build_result(
        state,
        sonoff_command=None,
        desired_on=False,
        owned=False,
        defer_dhw=False,
        reason=None,
    )


__all__ = [
    "DHW_HOT_SKIP_HOLD_S",
    "DHW_HOT_SKIP_MARGIN_C",
    "DHW_SENSOR_FRESH_MAX_AGE_S",
    "LEGIONELLA_HOLD_S",
    "LEGIONELLA_HYSTERESIS_C",
    "LEGIONELLA_STERILIZE_C",
    "LEGIONELLA_STREAK_RESET_C",
    "SonoffStepResult",
    "resolve_dhw_ref_temp_c",
    "step_sonoff_guard",
    "update_passive_dhw_streaks",
]
