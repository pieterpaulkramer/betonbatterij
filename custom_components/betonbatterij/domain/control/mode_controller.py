"""Top-level operating mode controller and 72-hour summer hysteresis.

Single source of truth for `EffectiveModeSnapshot` resolution and automatic
72-hour outdoor-temperature summer transitions. Zero `homeassistant.*`,
`numpy`, `scipy`, or `domain/twin/engine.py` imports (`"requirements": []`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from .. import primitives
from ..control_contracts import (
    EffectiveModeSnapshot,
    ModeState,
    ReasonCode,
    RuntimePersistenceState,
    SystemMode,
    UserPlannerOptions,
)

SUMMER_RING_WINDOW_S: int = 72 * 3600
SUMMER_RING_MAX_SAMPLES: int = 288  # 72 h * 4 quarters/h
SUMMER_RING_MIN_SAMPLES: int = 192  # 48 h minimum history for auto-summer
SUMMER_EXIT_WK_DEFICIT_DURATION_S: int = 1800  # 30 min continuous deficit
SUMMER_EMERGENCY_UNLOCK_WK_C: float = primitives.EMERGENCY_MIN_AIR_C
MANUAL_SUMMER_EXIT_COOLDOWN_S: int = 24 * 3600  # 24 h manual exit guard


type ModeTransitionReason = Literal[
    "away",
    "wp_cooling",
    "t_out_72h_above_enter",
    "manual_exit_cooldown",
    "heating_season",
    "wk_emergency_unlock",
    "manual_summer_lock",
    "t_out_72h_below_exit",
    "wk_deficit_30m",
    "summer_hold",
]


@dataclass(frozen=True, slots=True)
class ModeTransitionResult:
    """Outcome of a single summer-hysteresis mode evaluation tick."""

    mode_state: ModeState
    wk_cold_streak_s: int
    reason: ModeTransitionReason


def _build_summer_exit_state(
    mode_state: ModeState,
    *,
    manual_exit_utc: int | None = None,
) -> ModeState:
    return replace(
        mode_state,
        system_mode=SystemMode.SLIM,
        previous_non_away_mode=SystemMode.SLIM,
        manual_summer_lock=False,
        manual_summer_exit_utc=manual_exit_utc,
    )


def _with_manual_exit_guard(
    mode_state: ModeState,
    manual_exit_guard_utc: int | None,
) -> ModeState:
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
        parsed_temp_c = primitives.parse_finite_float(sample_temp)
        if parsed_temp_c is not None:
            samples_by_ts[sample_ts_utc] = parsed_temp_c

    current_temp_c = primitives.parse_finite_float(t_out_c)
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
        parsed_temp_c = primitives.parse_finite_float(sample_temp)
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
    mode_state: ModeState,
    selected_mode: SystemMode,
    now_utc: int,
) -> ModeState:
    """Applies a user mode selection and returns the updated `ModeState`.

    Persists `manual_summer_exit_utc` directly inside the returned `ModeState`
    so the 24-hour summer re-entry guard survives restarts.
    """
    now_ts_utc = int(now_utc)
    current_mode = mode_state.system_mode

    if selected_mode is SystemMode.ZOMER:
        return replace(
            mode_state,
            system_mode=SystemMode.ZOMER,
            previous_non_away_mode=SystemMode.ZOMER,
            manual_summer_lock=True,
            manual_summer_exit_utc=None,
            away_started_utc=None,
            vacation_return_utc=None,
        )

    if selected_mode is SystemMode.AFWEZIG:
        if current_mode is SystemMode.AFWEZIG:
            previous_non_away_mode = mode_state.previous_non_away_mode
        else:
            previous_non_away_mode = current_mode
        return replace(
            mode_state,
            system_mode=SystemMode.AFWEZIG,
            previous_non_away_mode=previous_non_away_mode,
            away_started_utc=mode_state.away_started_utc or now_ts_utc,
        )

    # Record manual summer exit timestamp so auto-summer cannot bounce back.
    if current_mode is SystemMode.ZOMER:
        manual_exit_utc: int | None = now_ts_utc
    else:
        manual_exit_utc = mode_state.manual_summer_exit_utc

    return replace(
        mode_state,
        system_mode=SystemMode.SLIM,
        previous_non_away_mode=SystemMode.SLIM,
        manual_summer_lock=False,
        manual_summer_exit_utc=manual_exit_utc,
        away_started_utc=None,
        vacation_return_utc=None,
    )


def evaluate_mode_step(
    mode_state: ModeState,
    options: UserPlannerOptions,
    *,
    wp_cooling_active: bool,
    t_air_wk_c: float | None,
    t_set_wk_c: float | None,
    now_utc: int,
    wk_cold_streak_s: int = 0,
    dt_s: int = 60,
    min_samples: int = SUMMER_RING_MIN_SAMPLES,
) -> ModeTransitionResult:
    """Evaluates automatic 72-hour summer transitions with exit cooldown guard."""
    now_ts_utc = int(now_utc)
    current_mode = mode_state.system_mode
    avg_outdoor_temp_c, _ = compute_t_out_72h_average(
        mode_state.t_out_72h_ring,
        now_ts_utc,
        min_samples=min_samples,
    )
    living_room_temp_c = primitives.parse_finite_float(t_air_wk_c)
    living_room_target_c = primitives.parse_finite_float(t_set_wk_c)

    if current_mode is SystemMode.AFWEZIG:
        return ModeTransitionResult(
            mode_state=mode_state,
            wk_cold_streak_s=0,
            reason="away",
        )

    if wp_cooling_active:
        next_mode_state = replace(
            mode_state,
            system_mode=SystemMode.ZOMER,
            previous_non_away_mode=SystemMode.ZOMER,
            manual_summer_exit_utc=None,
        )
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=0,
            reason="wp_cooling",
        )

    if current_mode is SystemMode.SLIM:
        manual_exit_guard_utc = mode_state.manual_summer_exit_utc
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
                system_mode=SystemMode.ZOMER,
                previous_non_away_mode=SystemMode.ZOMER,
                manual_summer_lock=False,
                manual_summer_exit_utc=None,
            )
            return ModeTransitionResult(
                mode_state=next_mode_state,
                wk_cold_streak_s=0,
                reason="t_out_72h_above_enter",
            )

        next_mode_state = _with_manual_exit_guard(mode_state, manual_exit_guard_utc)
        transition_reason: ModeTransitionReason = (
            "manual_exit_cooldown"
            if manual_exit_guard_utc is not None
            else "heating_season"
        )
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=0,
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
            # Stamp `manual_summer_exit_utc` to enforce the 24 h cooldown
            # against immediate auto-reentry while 72 h outdoor mean stays warm.
            next_mode_state = _build_summer_exit_state(
                mode_state,
                manual_exit_utc=now_ts_utc,
            )
            return ModeTransitionResult(
                mode_state=next_mode_state,
                wk_cold_streak_s=0,
                reason="wk_emergency_unlock",
            )
        next_mode_state = _with_manual_exit_guard(mode_state, None)
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=updated_cold_streak_s,
            reason="manual_summer_lock",
        )

    if (
        avg_outdoor_temp_c is not None
        and avg_outdoor_temp_c < options.summer_exit_72h_c
    ):
        next_mode_state = _build_summer_exit_state(
            mode_state,
            manual_exit_utc=None,
        )
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=0,
            reason="t_out_72h_below_exit",
        )

    if updated_cold_streak_s >= SUMMER_EXIT_WK_DEFICIT_DURATION_S:
        # Reuse `manual_summer_exit_utc` for the 24 h cooldown so a still-warm
        # 72 h outdoor mean does not bounce straight back into ZOMER.
        next_mode_state = _build_summer_exit_state(
            mode_state,
            manual_exit_utc=now_ts_utc,
        )
        return ModeTransitionResult(
            mode_state=next_mode_state,
            wk_cold_streak_s=0,
            reason="wk_deficit_30m",
        )

    next_mode_state = _with_manual_exit_guard(mode_state, None)
    return ModeTransitionResult(
        mode_state=next_mode_state,
        wk_cold_streak_s=updated_cold_streak_s,
        reason="summer_hold",
    )


def resolve_effective_mode(
    mode_state: ModeState,
    *,
    wp_cooling_active: bool = False,
) -> EffectiveModeSnapshot:
    """Resolves the single authoritative `EffectiveModeSnapshot`."""
    configured_mode = mode_state.system_mode
    manual_summer_lock = mode_state.manual_summer_lock
    if wp_cooling_active:
        return EffectiveModeSnapshot(
            configured_mode=configured_mode,
            effective_mode=SystemMode.ZOMER,
            cooling_active=True,
            manual_summer_lock=manual_summer_lock,
            reason=ReasonCode.WP_COOLING,
        )
    if configured_mode is SystemMode.ZOMER:
        return EffectiveModeSnapshot(
            configured_mode=configured_mode,
            effective_mode=SystemMode.ZOMER,
            cooling_active=False,
            manual_summer_lock=manual_summer_lock,
            reason=ReasonCode.SUMMER,
        )
    if configured_mode is SystemMode.AFWEZIG:
        return EffectiveModeSnapshot(
            configured_mode=configured_mode,
            effective_mode=SystemMode.AFWEZIG,
            cooling_active=False,
            manual_summer_lock=manual_summer_lock,
            reason=ReasonCode.AWAY,
        )
    return EffectiveModeSnapshot(
        configured_mode=configured_mode,
        effective_mode=SystemMode.SLIM,
        cooling_active=False,
        manual_summer_lock=manual_summer_lock,
        reason=ReasonCode.EPEX_CHARGING,
    )


def prune_expired_runtime(
    state: RuntimePersistenceState, now_utc: int
) -> RuntimePersistenceState:
    """Drop expired zone overrides, MHI override, and guest timer entries."""
    overrides = state.overrides
    mode_state = state.mode
    kept_overrides = tuple(
        ov
        for ov in overrides.zone_overrides
        if ov.expires_at_utc is None or ov.expires_at_utc > now_utc
    )
    mhi_until = (
        None
        if overrides.mhi_override_until_utc is not None
        and now_utc >= overrides.mhi_override_until_utc
        else overrides.mhi_override_until_utc
    )
    guests_expired = (
        mode_state.guests_until_utc is not None
        and now_utc >= mode_state.guests_until_utc
    )
    guests_active = False if guests_expired else mode_state.guests_active
    guests_until = None if guests_expired else mode_state.guests_until_utc

    if (
        kept_overrides == overrides.zone_overrides
        and mhi_until == overrides.mhi_override_until_utc
        and guests_active == mode_state.guests_active
        and guests_until == mode_state.guests_until_utc
    ):
        return state
    return replace(
        state,
        mode=replace(
            mode_state, guests_active=guests_active, guests_until_utc=guests_until
        ),
        overrides=replace(
            overrides,
            zone_overrides=kept_overrides,
            mhi_override_until_utc=mhi_until,
        ),
    )
