"""Top-level mode state machine and 72-hour summer hysteresis (Layer 2a).

Single source of truth for `EffectiveModeSnapshot` resolution and automatic
72-hour outdoor-temperature summer transitions. Zero `homeassistant.*`,
`numpy`, `scipy`, or `domain/engine.py` imports (`"requirements": []`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from custom_components.betonbatterij.domain import layer2_contracts, time_utils

SUMMER_RING_WINDOW_S: int = 72 * 3600
SUMMER_RING_MAX_SAMPLES: int = 288  # 72 h * 4 quarters/h
SUMMER_RING_MIN_SAMPLES: int = 192  # 48 h minimum history for auto-summer
SUMMER_EXIT_WK_DEFICIT_DURATION_S: int = 1800  # 30 min continuous deficit
SUMMER_EMERGENCY_UNLOCK_WK_C: float = layer2_contracts.EMERGENCY_MIN_AIR_C
MANUAL_SUMMER_EXIT_COOLDOWN_S: int = 24 * 3600  # 24 h manual exit guard

_HEATING_MODES: frozenset[layer2_contracts.SystemMode] = frozenset(
    {layer2_contracts.SystemMode.SLIM, layer2_contracts.SystemMode.BASIS}
)


@dataclass(frozen=True, slots=True)
class ModeTransitionResult:
    """Outcome of a single summer-hysteresis mode evaluation tick."""

    mode_state: layer2_contracts.ModeState
    wk_cold_streak_s: int
    manual_summer_exit_utc: int | None
    t_out_72h_avg_c: float | None
    t_out_72h_samples: int
    reason: str


def _normalize_heating_mode(
    mode: layer2_contracts.SystemMode,
) -> layer2_contracts.SystemMode:
    if mode in _HEATING_MODES:
        return mode
    return layer2_contracts.SystemMode.SLIM


def _build_summer_exit_state(
    mode_state: layer2_contracts.ModeState,
    target_mode: layer2_contracts.SystemMode,
    *,
    manual_exit_utc: int | None = None,
) -> layer2_contracts.ModeState:
    return replace(
        mode_state,
        system_mode=target_mode,
        previous_non_away_mode=target_mode,
        previous_heating_mode=target_mode,
        manual_summer_lock=False,
        manual_summer_exit_utc=manual_exit_utc,
    )


def _with_manual_exit_guard(
    mode_state: layer2_contracts.ModeState,
    manual_exit_guard_utc: int | None,
) -> layer2_contracts.ModeState:
    if mode_state.manual_summer_exit_utc == manual_exit_guard_utc:
        return mode_state
    return replace(mode_state, manual_summer_exit_utc=manual_exit_guard_utc)


def update_t_out_72h_ring(
    ring: Sequence[tuple[int, float]],
    now_utc: int,
    t_out_c: float | None,
    *,
    window_s: int = SUMMER_RING_WINDOW_S,
    max_samples: int = SUMMER_RING_MAX_SAMPLES,
) -> tuple[tuple[int, float], ...]:
    """Appends a finite outdoor reading and prunes samples older than 72 h."""
    now_ts_utc = int(now_utc)
    window_cutoff_utc = now_ts_utc - max(0, int(window_s))
    samples_by_ts: dict[int, float] = {}
    for sample_ts, sample_temp in ring:
        sample_ts_utc = int(sample_ts)
        if not (window_cutoff_utc <= sample_ts_utc <= now_ts_utc):
            continue
        parsed_temp_c = time_utils.parse_finite_float(sample_temp)
        if parsed_temp_c is not None:
            samples_by_ts[sample_ts_utc] = parsed_temp_c

    current_temp_c = time_utils.parse_finite_float(t_out_c)
    if current_temp_c is not None:
        samples_by_ts[now_ts_utc] = current_temp_c

    limit = max(1, int(max_samples))
    return tuple(sorted(samples_by_ts.items())[-limit:])


def compute_t_out_72h_average(
    ring: Sequence[tuple[int, float]],
    now_utc: int,
    *,
    window_s: int = SUMMER_RING_WINDOW_S,
    min_samples: int = SUMMER_RING_MIN_SAMPLES,
) -> tuple[float | None, int]:
    """Computes the 72-hour rolling mean outdoor temperature [°C] and count."""
    now_ts_utc = int(now_utc)
    window_cutoff_utc = now_ts_utc - max(0, int(window_s))
    valid_temps_c: list[float] = []
    for sample_ts, sample_temp in ring:
        sample_ts_utc = int(sample_ts)
        if not (window_cutoff_utc <= sample_ts_utc <= now_ts_utc):
            continue
        parsed_temp_c = time_utils.parse_finite_float(sample_temp)
        if parsed_temp_c is not None:
            valid_temps_c.append(parsed_temp_c)

    sample_count = len(valid_temps_c)
    required_samples = max(1, int(min_samples))
    if sample_count >= required_samples:
        avg_outdoor_temp_c: float | None = sum(valid_temps_c) / float(sample_count)
    else:
        avg_outdoor_temp_c = None
    return avg_outdoor_temp_c, sample_count


def apply_manual_mode_selection(
    mode_state: layer2_contracts.ModeState,
    selected_mode: layer2_contracts.SystemMode,
    now_utc: int,
) -> tuple[layer2_contracts.ModeState, int | None]:
    """Applies a user mode selection and returns `(new_state, summer_exit_utc)`.

    Persists `manual_summer_exit_utc` directly inside the returned `ModeState`
    so the 24-hour summer re-entry guard survives restarts.
    """
    now_ts_utc = int(now_utc)
    current_mode = mode_state.system_mode
    if current_mode in _HEATING_MODES:
        previous_heating_mode = _normalize_heating_mode(current_mode)
    else:
        previous_heating_mode = _normalize_heating_mode(
            mode_state.previous_heating_mode
        )

    if selected_mode is layer2_contracts.SystemMode.ZOMER:
        next_mode_state = replace(
            mode_state,
            system_mode=layer2_contracts.SystemMode.ZOMER,
            previous_non_away_mode=layer2_contracts.SystemMode.ZOMER,
            previous_heating_mode=previous_heating_mode,
            manual_summer_lock=True,
            manual_summer_exit_utc=None,
            away_started_utc=None,
            vacation_return_utc=None,
        )
        return next_mode_state, None

    if selected_mode is layer2_contracts.SystemMode.AFWEZIG:
        if current_mode is layer2_contracts.SystemMode.AFWEZIG:
            previous_non_away_mode = mode_state.previous_non_away_mode
        else:
            previous_non_away_mode = current_mode
        next_mode_state = replace(
            mode_state,
            system_mode=layer2_contracts.SystemMode.AFWEZIG,
            previous_non_away_mode=previous_non_away_mode,
            previous_heating_mode=previous_heating_mode,
            manual_summer_exit_utc=None,
            away_started_utc=mode_state.away_started_utc or now_ts_utc,
        )
        return next_mode_state, None

    # Record manual summer exit timestamp so auto-summer cannot bounce back.
    if current_mode is layer2_contracts.SystemMode.ZOMER:
        manual_exit_utc: int | None = now_ts_utc
    elif current_mode in _HEATING_MODES:
        manual_exit_utc = mode_state.manual_summer_exit_utc
    else:
        manual_exit_utc = None

    next_mode_state = replace(
        mode_state,
        system_mode=selected_mode,
        previous_non_away_mode=selected_mode,
        previous_heating_mode=selected_mode,
        manual_summer_lock=False,
        manual_summer_exit_utc=manual_exit_utc,
        away_started_utc=None,
        vacation_return_utc=None,
    )
    return next_mode_state, next_mode_state.manual_summer_exit_utc


def evaluate_mode_step(
    mode_state: layer2_contracts.ModeState,
    options: layer2_contracts.UserPlannerOptions,
    *,
    wp_cooling_active: bool,
    t_air_wk_c: float | None,
    t_set_wk_c: float | None,
    now_utc: int,
    wk_cold_streak_s: int = 0,
    dt_s: int = 60,
    manual_summer_exit_utc: int | None = None,
    min_samples: int = SUMMER_RING_MIN_SAMPLES,
) -> ModeTransitionResult:
    """Evaluates automatic 72-hour summer transitions with exit cooldown guard."""
    now_ts_utc = int(now_utc)
    current_mode = mode_state.system_mode
    avg_outdoor_temp_c, sample_count = compute_t_out_72h_average(
        mode_state.t_out_72h_ring,
        now_ts_utc,
        min_samples=min_samples,
    )
    previous_heating_mode = _normalize_heating_mode(mode_state.previous_heating_mode)
    living_room_temp_c = time_utils.parse_finite_float(t_air_wk_c)
    living_room_target_c = time_utils.parse_finite_float(t_set_wk_c)
    if manual_summer_exit_utc is not None:
        incoming_exit_guard_utc: int | None = manual_summer_exit_utc
    else:
        incoming_exit_guard_utc = mode_state.manual_summer_exit_utc

    if current_mode is layer2_contracts.SystemMode.AFWEZIG:
        next_mode_state = _with_manual_exit_guard(mode_state, incoming_exit_guard_utc)
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=0,
            manual_summer_exit_utc=incoming_exit_guard_utc,
            t_out_72h_avg_c=avg_outdoor_temp_c,
            t_out_72h_samples=sample_count,
            reason="away",
        )

    if wp_cooling_active:
        if current_mode in _HEATING_MODES:
            saved_heating_mode: layer2_contracts.SystemMode = current_mode
        else:
            saved_heating_mode = previous_heating_mode
        next_mode_state = replace(
            mode_state,
            system_mode=layer2_contracts.SystemMode.ZOMER,
            previous_heating_mode=saved_heating_mode,
            previous_non_away_mode=layer2_contracts.SystemMode.ZOMER,
            manual_summer_exit_utc=None,
        )
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=0,
            manual_summer_exit_utc=None,
            t_out_72h_avg_c=avg_outdoor_temp_c,
            t_out_72h_samples=sample_count,
            reason="wp_cooling",
        )

    if current_mode in _HEATING_MODES:
        manual_exit_guard_utc = incoming_exit_guard_utc
        if manual_exit_guard_utc is not None:
            cooldown_expired = (
                now_ts_utc - manual_exit_guard_utc
            ) >= MANUAL_SUMMER_EXIT_COOLDOWN_S
            cooled_below_exit = (
                avg_outdoor_temp_c is not None
                and avg_outdoor_temp_c < options.summer_exit_72h_c
            )
            if cooled_below_exit or cooldown_expired:
                manual_exit_guard_utc = None

        if (
            manual_exit_guard_utc is None
            and avg_outdoor_temp_c is not None
            and avg_outdoor_temp_c > options.summer_enter_72h_c
        ):
            next_mode_state = replace(
                mode_state,
                system_mode=layer2_contracts.SystemMode.ZOMER,
                previous_heating_mode=current_mode,
                previous_non_away_mode=layer2_contracts.SystemMode.ZOMER,
                manual_summer_lock=False,
                manual_summer_exit_utc=None,
            )
            return ModeTransitionResult(
                mode_state=next_mode_state,
                wk_cold_streak_s=0,
                manual_summer_exit_utc=None,
                t_out_72h_avg_c=avg_outdoor_temp_c,
                t_out_72h_samples=sample_count,
                reason="t_out_72h_above_enter",
            )

        next_mode_state = _with_manual_exit_guard(mode_state, manual_exit_guard_utc)
        if manual_exit_guard_utc is not None:
            transition_reason = "manual_exit_cooldown"
        else:
            transition_reason = "heating_season"
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=0,
            manual_summer_exit_utc=manual_exit_guard_utc,
            t_out_72h_avg_c=avg_outdoor_temp_c,
            t_out_72h_samples=sample_count,
            reason=transition_reason,
        )

    has_living_room_deficit = (
        living_room_temp_c is not None
        and living_room_target_c is not None
        and living_room_temp_c < living_room_target_c - options.summer_exit_wk_deficit_c
    )
    if has_living_room_deficit:
        updated_cold_streak_s = max(0, int(wk_cold_streak_s)) + max(0, int(dt_s))
    else:
        updated_cold_streak_s = 0

    if mode_state.manual_summer_lock:
        if (
            living_room_temp_c is not None
            and living_room_temp_c < SUMMER_EMERGENCY_UNLOCK_WK_C
        ):
            next_mode_state = _build_summer_exit_state(
                mode_state,
                previous_heating_mode,
                manual_exit_utc=now_ts_utc,
            )
            return ModeTransitionResult(
                mode_state=next_mode_state,
                wk_cold_streak_s=0,
                manual_summer_exit_utc=now_ts_utc,
                t_out_72h_avg_c=avg_outdoor_temp_c,
                t_out_72h_samples=sample_count,
                reason="wk_emergency_unlock",
            )
        next_mode_state = _with_manual_exit_guard(mode_state, None)
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=updated_cold_streak_s,
            manual_summer_exit_utc=None,
            t_out_72h_avg_c=avg_outdoor_temp_c,
            t_out_72h_samples=sample_count,
            reason="manual_summer_lock",
        )

    if (
        avg_outdoor_temp_c is not None
        and avg_outdoor_temp_c < options.summer_exit_72h_c
    ):
        next_mode_state = _build_summer_exit_state(
            mode_state,
            previous_heating_mode,
            manual_exit_utc=None,
        )
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=0,
            manual_summer_exit_utc=None,
            t_out_72h_avg_c=avg_outdoor_temp_c,
            t_out_72h_samples=sample_count,
            reason="t_out_72h_below_exit",
        )

    if updated_cold_streak_s >= SUMMER_EXIT_WK_DEFICIT_DURATION_S:
        next_mode_state = _build_summer_exit_state(
            mode_state,
            previous_heating_mode,
            manual_exit_utc=now_ts_utc,
        )
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=0,
            manual_summer_exit_utc=now_ts_utc,
            t_out_72h_avg_c=avg_outdoor_temp_c,
            t_out_72h_samples=sample_count,
            reason="wk_deficit_30m",
        )

    next_mode_state = _with_manual_exit_guard(mode_state, None)
    return ModeTransitionResult(
        mode_state=next_mode_state,
        wk_cold_streak_s=updated_cold_streak_s,
        manual_summer_exit_utc=None,
        t_out_72h_avg_c=avg_outdoor_temp_c,
        t_out_72h_samples=sample_count,
        reason="summer_hold",
    )


def evaluate_mode_transition(
    mode_state: layer2_contracts.ModeState,
    options: layer2_contracts.UserPlannerOptions,
    *,
    wp_cooling_active: bool,
    t_air_wk_c: float | None,
    t_set_wk_c: float,
    now_utc: int,
    wk_cold_streak_s: int = 0,
    dt_s: int = 60,
    manual_summer_exit_utc: int | None = None,
    min_samples: int = SUMMER_RING_MIN_SAMPLES,
) -> layer2_contracts.ModeState:
    """Returns the next persisted `ModeState` after evaluating summer rules."""
    return evaluate_mode_step(
        mode_state,
        options,
        wp_cooling_active=wp_cooling_active,
        t_air_wk_c=t_air_wk_c,
        t_set_wk_c=t_set_wk_c,
        now_utc=now_utc,
        wk_cold_streak_s=wk_cold_streak_s,
        dt_s=dt_s,
        manual_summer_exit_utc=manual_summer_exit_utc,
        min_samples=min_samples,
    ).mode_state


def resolve_effective_mode(
    mode_state: layer2_contracts.ModeState,
    *,
    wp_cooling_active: bool = False,
    fallback_basis_required: bool = False,
) -> layer2_contracts.EffectiveModeSnapshot:
    """Resolves the single authoritative `EffectiveModeSnapshot`."""
    configured_mode = mode_state.system_mode
    manual_summer_lock = mode_state.manual_summer_lock
    if wp_cooling_active:
        return layer2_contracts.EffectiveModeSnapshot(
            configured_mode=configured_mode,
            effective_mode=layer2_contracts.SystemMode.ZOMER,
            fallback_basis=False,
            cooling_active=True,
            manual_summer_lock=manual_summer_lock,
            reason=layer2_contracts.ReasonCode.WP_COOLING,
        )
    if configured_mode is layer2_contracts.SystemMode.ZOMER:
        return layer2_contracts.EffectiveModeSnapshot(
            configured_mode=configured_mode,
            effective_mode=layer2_contracts.SystemMode.ZOMER,
            fallback_basis=False,
            cooling_active=False,
            manual_summer_lock=manual_summer_lock,
            reason=layer2_contracts.ReasonCode.SUMMER,
        )
    if configured_mode is layer2_contracts.SystemMode.AFWEZIG:
        return layer2_contracts.EffectiveModeSnapshot(
            configured_mode=configured_mode,
            effective_mode=layer2_contracts.SystemMode.AFWEZIG,
            fallback_basis=bool(fallback_basis_required),
            cooling_active=False,
            manual_summer_lock=manual_summer_lock,
            reason=layer2_contracts.ReasonCode.AWAY,
        )
    if configured_mode is layer2_contracts.SystemMode.BASIS:
        return layer2_contracts.EffectiveModeSnapshot(
            configured_mode=configured_mode,
            effective_mode=layer2_contracts.SystemMode.BASIS,
            fallback_basis=False,
            cooling_active=False,
            manual_summer_lock=manual_summer_lock,
            reason=layer2_contracts.ReasonCode.BASIC_MODE,
        )
    if fallback_basis_required:
        return layer2_contracts.EffectiveModeSnapshot(
            configured_mode=configured_mode,
            effective_mode=layer2_contracts.SystemMode.BASIS,
            fallback_basis=True,
            cooling_active=False,
            manual_summer_lock=manual_summer_lock,
            reason=layer2_contracts.ReasonCode.BASIC_MODE,
        )
    return layer2_contracts.EffectiveModeSnapshot(
        configured_mode=configured_mode,
        effective_mode=layer2_contracts.SystemMode.SLIM,
        fallback_basis=False,
        cooling_active=False,
        manual_summer_lock=manual_summer_lock,
        reason=layer2_contracts.ReasonCode.EPEX_CHARGING,
    )


__all__ = [
    "MANUAL_SUMMER_EXIT_COOLDOWN_S",
    "SUMMER_EMERGENCY_UNLOCK_WK_C",
    "SUMMER_EXIT_WK_DEFICIT_DURATION_S",
    "SUMMER_RING_MAX_SAMPLES",
    "SUMMER_RING_MIN_SAMPLES",
    "SUMMER_RING_WINDOW_S",
    "ModeTransitionResult",
    "apply_manual_mode_selection",
    "compute_t_out_72h_average",
    "evaluate_mode_step",
    "evaluate_mode_transition",
    "resolve_effective_mode",
    "update_t_out_72h_ring",
]
