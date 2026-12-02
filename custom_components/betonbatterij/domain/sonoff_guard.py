"""Real-time 1-minute Sonoff 2.8 kW safety guard, hardware mutex & DHW streaks.

Single owner of 2-phase hardware mutex, `62 °C` session-latch + `2 K` hysteresis,
`150 min` monotonic runtime / `< 100 W` (after 5 min grace) defect watchdog +
`12 h` lockout, `600 s` sensor fail-safe, and rising-edge `>= 60 °C` (15 min) /
hot-hold (5 min) streaks. Pure Python (`"requirements": []`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from custom_components.betonbatterij.domain import layer2_contracts, time_utils

_LOGGER = logging.getLogger(__name__)

DHW_SENSOR_FRESH_MAX_AGE_S: int = 600
LEGIONELLA_STERILIZE_C: float = 60.0
LEGIONELLA_STREAK_RESET_C: float = 59.5
LEGIONELLA_HOLD_S: int = 900
DHW_HOT_SKIP_MARGIN_C: float = 1.0
DHW_HOT_SKIP_HOLD_S: int = 300
LEGIONELLA_MAX_RUN_S: int = layer2_contracts.LEGIONELLA_MAX_RUN_S
LEGIONELLA_LOCKOUT_S: int = 43200
LEGIONELLA_HYSTERESIS_C: float = 2.0
LEGIONELLA_POWER_MIN_W: float = 100.0
LEGIONELLA_POWER_GRACE_S: int = 300


@dataclass(frozen=True, slots=True)
class SonoffStepResult:
    """Immutable 1-minute output of `step_sonoff_guard`."""

    sonoff_cmd: bool | None
    desired_sonoff_on: bool
    owned_by_bb: bool
    defer_planned_dhw: bool
    dhw_runtime: layer2_contracts.DhwRuntimeState
    sonoff_started_utc: int | None
    reason: layer2_contracts.ReasonCode | None = None


@dataclass(frozen=True, slots=True)
class _SonoffTickState:
    """Intermediate per-tick streak and session state for `step_sonoff_guard`."""

    dhw_rt: layer2_contracts.DhwRuntimeState
    next_above_60c_s: int
    last_legionella_utc: int | None
    next_hot_streak_s: int
    last_dhw_utc: int | None
    watchdog_fault: bool
    lockout_until_utc: int | None
    session_latched: bool
    session_started_utc: int | None
    run_elapsed_s: int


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
    start_ts_utc: int | None,
    elapsed_s: int,
    reason: layer2_contracts.ReasonCode | None,
) -> SonoffStepResult:
    """Constructs an immutable `SonoffStepResult` and updated `DhwRuntimeState`."""
    updated_runtime = replace(
        state.dhw_rt,
        last_dhw_completed_utc=state.last_dhw_utc,
        last_legionella_60c_utc=state.last_legionella_utc,
        sonoff_started_utc=start_ts_utc,
        sonoff_run_elapsed_s=elapsed_s,
        legionella_owned_by_bb=owned,
        legionella_above_60c_s=state.next_above_60c_s,
        legionella_session_latched=state.session_latched,
        legionella_watchdog_fault=state.watchdog_fault,
        legionella_lockout_until_utc=state.lockout_until_utc,
        dhw_hot_streak_s=state.next_hot_streak_s,
    )
    return SonoffStepResult(
        sonoff_cmd=sonoff_command,
        desired_sonoff_on=desired_on,
        owned_by_bb=owned,
        defer_planned_dhw=defer_dhw,
        dhw_runtime=updated_runtime,
        sonoff_started_utc=start_ts_utc,
        reason=reason,
    )


def _init_tick_state(
    dhw_rt: layer2_contracts.DhwRuntimeState,
    *,
    legionella_requested: bool,
    wp_threeway_valve: str | None,
    reference_tank_temp_c: float | None,
    live_on: bool,
    owned_by_bb: bool,
    sonoff_started_utc: int | None,
    dhw_target_c: float,
    cutoff_c: float,
    now_utc: int,
    step_s: int,
    tank_just_completed: bool,
) -> _SonoffTickState:
    """Computes streaks, lockout expiry, session latch, and elapsed runtime."""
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
    watchdog_fault = dhw_rt.legionella_watchdog_fault
    lockout_until_utc = dhw_rt.legionella_lockout_until_utc
    if lockout_until_utc is not None and now_utc >= lockout_until_utc:
        watchdog_fault = False
        lockout_until_utc = None

    session_latched = dhw_rt.legionella_session_latched
    if not legionella_requested:
        session_latched = False
        session_started_utc: int | None = None
        run_elapsed_s = 0
    else:
        if (
            reference_tank_temp_c is not None
            and reference_tank_temp_c < cutoff_c - LEGIONELLA_HYSTERESIS_C
        ):
            session_latched = False
        if sonoff_started_utc is not None:
            base_started_utc: int | None = sonoff_started_utc
        else:
            base_started_utc = dhw_rt.sonoff_started_utc

        if base_started_utc is not None:
            session_started_utc = base_started_utc
        elif owned_by_bb and live_on:
            session_started_utc = now_utc
        else:
            session_started_utc = None

        elapsed_increment_s = step_s if (owned_by_bb and live_on) else 0
        run_elapsed_s = max(0, dhw_rt.sonoff_run_elapsed_s) + elapsed_increment_s

    return _SonoffTickState(
        dhw_rt=dhw_rt,
        next_above_60c_s=next_above_60c_s,
        last_legionella_utc=last_legionella_utc,
        next_hot_streak_s=next_hot_streak_s,
        last_dhw_utc=last_dhw_utc,
        watchdog_fault=watchdog_fault,
        lockout_until_utc=lockout_until_utc,
        session_latched=session_latched,
        session_started_utc=session_started_utc,
        run_elapsed_s=run_elapsed_s,
    )


def _check_watchdog_and_lockout(
    state: _SonoffTickState,
    *,
    owned_by_bb: bool,
    live_on: bool,
    reference_tank_temp_c: float,
    cutoff_c: float,
    sonoff_power_w: float | None,
    now_utc: int,
) -> SonoffStepResult | None:
    """Checks 150-min runtime watchdog, <100 W power fault, and 12 h lockout."""
    if owned_by_bb and state.run_elapsed_s >= LEGIONELLA_MAX_RUN_S:
        fault_state = replace(
            state,
            watchdog_fault=True,
            lockout_until_utc=now_utc + LEGIONELLA_LOCKOUT_S,
            session_latched=False,
        )
        _LOGGER.warning(
            "Sonoff watchdog hit after %ds; 12h lockout", state.run_elapsed_s
        )
        return _build_result(
            fault_state,
            sonoff_command=False,
            desired_on=False,
            owned=False,
            defer_dhw=False,
            start_ts_utc=None,
            elapsed_s=0,
            reason=layer2_contracts.ReasonCode.LEGIONELLA_FAULT,
        )

    measured_power_w = time_utils.parse_finite_float(sonoff_power_w)
    if (
        owned_by_bb
        and live_on
        and reference_tank_temp_c < cutoff_c
        and state.run_elapsed_s >= LEGIONELLA_POWER_GRACE_S
        and measured_power_w is not None
        and measured_power_w < LEGIONELLA_POWER_MIN_W
    ):
        fault_state = replace(
            state,
            watchdog_fault=True,
            lockout_until_utc=now_utc + LEGIONELLA_LOCKOUT_S,
            session_latched=False,
        )
        _LOGGER.warning(
            "Sonoff power fault (%.1f W < %.0f W after %ds); 12h lockout",
            measured_power_w,
            LEGIONELLA_POWER_MIN_W,
            state.run_elapsed_s,
        )
        return _build_result(
            fault_state,
            sonoff_command=False,
            desired_on=False,
            owned=False,
            defer_dhw=False,
            start_ts_utc=None,
            elapsed_s=0,
            reason=layer2_contracts.ReasonCode.LEGIONELLA_FAULT,
        )

    if state.watchdog_fault or (
        state.lockout_until_utc is not None and now_utc < state.lockout_until_utc
    ):
        is_external_sonoff_active = live_on and not owned_by_bb
        stop_command = False if owned_by_bb else None
        return _build_result(
            replace(state, session_latched=False),
            sonoff_command=stop_command,
            desired_on=False,
            owned=False,
            defer_dhw=is_external_sonoff_active,
            start_ts_utc=None,
            elapsed_s=0,
            reason=layer2_contracts.ReasonCode.LEGIONELLA_FAULT,
        )
    return None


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
    sonoff_started_utc: int | None,
    dhw_target_c: float,
    cutoff_c: float,
    now_utc: int,
    dt_s: float = 60.0,
    tank_just_completed: bool = False,
    sonoff_power_w: float | None = None,
) -> SonoffStepResult:
    """Executes one deterministic 1-minute Sonoff safety, mutex & streak tick."""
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
        live_on=live_on,
        owned_by_bb=owned_by_bb,
        sonoff_started_utc=sonoff_started_utc,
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
                start_ts_utc=None,
                elapsed_s=0,
                reason=layer2_contracts.ReasonCode.SAFE_HOLD,
            )
        return _build_result(
            state,
            sonoff_command=None,
            desired_on=False,
            owned=False,
            defer_dhw=False,
            start_ts_utc=None,
            elapsed_s=0,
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
                start_ts_utc=None,
                elapsed_s=0,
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
            start_ts_utc=None,
            elapsed_s=0,
            reason=stale_reason,
        )

    fault_result = _check_watchdog_and_lockout(
        state,
        owned_by_bb=owned_by_bb,
        live_on=live_on,
        reference_tank_temp_c=reference_tank_temp_c,
        cutoff_c=cutoff_c,
        sonoff_power_w=sonoff_power_w,
        now_utc=now_utc,
    )
    if fault_result is not None:
        return fault_result

    if wp_cooling_active:
        is_external_sonoff_active = live_on and not owned_by_bb
        stop_command = False if owned_by_bb else None
        return _build_result(
            replace(state, session_latched=False),
            sonoff_command=stop_command,
            desired_on=False,
            owned=False,
            defer_dhw=is_external_sonoff_active,
            start_ts_utc=None,
            elapsed_s=0,
            reason=layer2_contracts.ReasonCode.WP_COOLING,
        )

    if live_on and not owned_by_bb:
        return _build_result(
            state,
            sonoff_command=None,
            desired_on=False,
            owned=False,
            defer_dhw=True,
            start_ts_utc=None,
            elapsed_s=0,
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
                start_ts_utc=state.session_started_utc,
                elapsed_s=state.run_elapsed_s,
                reason=layer2_contracts.ReasonCode.ON_TARGET,
            )
        session_start_utc = (
            state.session_started_utc
            if state.session_started_utc is not None
            else now_utc
        )
        start_command = True if not live_on else None
        return _build_result(
            state,
            sonoff_command=start_command,
            desired_on=True,
            owned=True,
            defer_dhw=True,
            start_ts_utc=session_start_utc,
            elapsed_s=state.run_elapsed_s,
            reason=layer2_contracts.ReasonCode.LEGIONELLA_ACTIVE,
        )

    if owned_by_bb:
        return _build_result(
            state,
            sonoff_command=False,
            desired_on=False,
            owned=False,
            defer_dhw=live_on,
            start_ts_utc=None,
            elapsed_s=0,
            reason=None,
        )
    return _build_result(
        state,
        sonoff_command=None,
        desired_on=False,
        owned=False,
        defer_dhw=False,
        start_ts_utc=None,
        elapsed_s=0,
        reason=None,
    )


__all__ = [
    "DHW_HOT_SKIP_HOLD_S",
    "DHW_HOT_SKIP_MARGIN_C",
    "DHW_SENSOR_FRESH_MAX_AGE_S",
    "LEGIONELLA_HOLD_S",
    "LEGIONELLA_HYSTERESIS_C",
    "LEGIONELLA_LOCKOUT_S",
    "LEGIONELLA_MAX_RUN_S",
    "LEGIONELLA_POWER_GRACE_S",
    "LEGIONELLA_POWER_MIN_W",
    "LEGIONELLA_STERILIZE_C",
    "LEGIONELLA_STREAK_RESET_C",
    "SonoffStepResult",
    "resolve_dhw_ref_temp_c",
    "step_sonoff_guard",
    "update_passive_dhw_streaks",
]
