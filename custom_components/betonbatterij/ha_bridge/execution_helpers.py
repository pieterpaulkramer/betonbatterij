"""Pure stateless execution & planning helpers shared by coordinator and sim harness.

Contains zero `homeassistant.*` runtime imports and zero coordinator references.
Owns runtime expiry pruning (`prune_expired_runtime`), 1-minute intent patching
(`patch_1m_intent`), startup bumpless hold synthesis (`build_startup_hold_intent`),
and active CV state resolution (`resolve_active_cv_state`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .. import const
from ..domain import primitives
from ..domain.control_contracts import (
    CANONICAL_ZONE_KEYS,
    ControlIntent,
    EffectiveModeSnapshot,
    ExecutionTelemetry,
    ManualOffOverride,
    OfficeAcIntent,
    OfficeMode,
    PrimaryActivity,
    ReasonCode,
    RuntimePersistenceState,
    SystemMode,
    UserPlannerOptions,
    ValveIntentKind,
    ZoneIntent,
    ZoneKey,
)

if TYPE_CHECKING:
    from .watchdog import WatchdogCheckResult

__all__ = [
    "ActiveCvState",
    "build_startup_hold_intent",
    "patch_1m_intent",
    "prune_expired_runtime",
    "resolve_active_cv_state",
]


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


def _patch_zone_intents(
    base_zones: Mapping[ZoneKey, ZoneIntent],
    effective_mode: EffectiveModeSnapshot,
    watchdog_result: WatchdogCheckResult,
    *,
    is_summer_or_cooling: bool,
) -> dict[ZoneKey, ZoneIntent]:
    zones = dict(base_zones)
    for zone_key in CANONICAL_ZONE_KEYS:
        existing = zones.get(zone_key)
        is_stale = zone_key in watchdog_result.stale_zones
        if is_stale or zone_key in watchdog_result.unavailable_valve_zones:
            zones[zone_key] = ZoneIntent(
                zone_key=zone_key,
                kind=ValveIntentKind.STALE_LOCKOUT,
                valve_open=False,
                t_set_display_c=existing.t_set_display_c if existing else None,
                t_set_internal_c=None,
                reason=(
                    ReasonCode.SENSOR_STALE if is_stale else ReasonCode.MANIFOLD_OFFLINE
                ),
                override_active=existing.override_active if existing else False,
                override_until_utc=existing.override_until_utc if existing else None,
            )
        elif is_summer_or_cooling and existing is not None and existing.valve_open:
            zones[zone_key] = ZoneIntent(
                zone_key=zone_key,
                kind=ValveIntentKind.OFF,
                valve_open=False,
                t_set_display_c=None,
                t_set_internal_c=None,
                reason=effective_mode.reason,
            )
    return zones


def _patch_office_ac_intent(
    base_ac: OfficeAcIntent,
    effective_mode: EffectiveModeSnapshot,
    *,
    office_sensor_stale: bool,
    is_summer_or_cooling: bool,
    live_ac_mode: str | None,
) -> tuple[OfficeAcIntent, bool]:
    """Stop attic AC heating immediately on stale sensor or summer/cooling stop.

    Preserves user-initiated cooling modes (`"cool"`, `"dry"`, `"fan_only"`).
    """
    norm_mode = (
        live_ac_mode.strip().lower()
        if isinstance(live_ac_mode, str) and live_ac_mode.strip()
        else None
    )
    is_non_heating = norm_mode in ("cool", "dry", "fan_only")
    if office_sensor_stale:
        stop_ac = not is_non_heating
        reason = ReasonCode.SENSOR_STALE
    elif is_summer_or_cooling:
        stop_ac = norm_mode == "heat" or (
            not is_non_heating and base_ac.hvac_mode == "heat"
        )
        reason = effective_mode.reason
    else:
        return base_ac, False

    return (
        OfficeAcIntent(
            OfficeMode.OFF,
            "off",
            None,
            "quiet",
            request_floor_valve=False,
            send_command=stop_ac,
            override_respected=False,
            reason=reason,
        ),
        stop_ac,
    )


def patch_1m_intent(
    base: ControlIntent,
    effective_mode: EffectiveModeSnapshot,
    watchdog_result: WatchdogCheckResult,
    pending_dhw_target_c: float | None,
    *,
    clear_ac_now: bool,
    live_ac_mode: str | None = None,
) -> ControlIntent:
    """Apply 1-minute watchdog lockouts, mode stops, and AC override clearing."""
    is_summer_or_cooling = (
        effective_mode.effective_mode is SystemMode.ZOMER
        or effective_mode.cooling_active
    )
    zones = _patch_zone_intents(
        base.zone_intents,
        effective_mode,
        watchdog_result,
        is_summer_or_cooling=is_summer_or_cooling,
    )
    ac_intent, force_clear_ac = _patch_office_ac_intent(
        base.office_ac_intent,
        effective_mode,
        office_sensor_stale=(ZoneKey.KANTOOR in watchdog_result.stale_zones),
        is_summer_or_cooling=is_summer_or_cooling,
        live_ac_mode=live_ac_mode,
    )

    dhw_requested = False if effective_mode.cooling_active else base.dhw_run_requested
    legionella_requested = (
        False if effective_mode.cooling_active else base.legionella_heater_requested
    )
    cv_requested = (
        (not is_summer_or_cooling) and (not dhw_requested) and base.cv_run_requested
    )
    return ControlIntent(
        base.generated_utc,
        effective_mode,
        cv_requested,
        base.t_sup_target_c if cv_requested else None,
        dhw_requested,
        base.dhw_force_pulse if dhw_requested else False,
        round(pending_dhw_target_c) if pending_dhw_target_c is not None else None,
        legionella_requested,
        False if is_summer_or_cooling else base.buffer_harvesting_allowed,
        base.summer_exercise_requested,
        zones,
        ac_intent,
        clear_ac_override=(clear_ac_now or force_clear_ac),
    )


def build_startup_hold_intent(
    now_utc: int,
    mode: EffectiveModeSnapshot,
    live_telemetry: ExecutionTelemetry,
    *,
    primary_activity: PrimaryActivity,
    runtime: RuntimePersistenceState,
    options: UserPlannerOptions,
) -> ControlIntent:
    """Synthesize a bumpless hold intent before the first 15-minute plan lands."""
    is_summer_or_cooling = (
        mode.effective_mode is SystemMode.ZOMER or mode.cooling_active
    )
    dhw_active = (not mode.cooling_active) and (
        live_telemetry.dhw.threeway_valve == "Tank"
        or primary_activity is PrimaryActivity.DHW
    )
    cv_active = (
        (not is_summer_or_cooling)
        and (not dhw_active)
        and (
            primary_activity
            in (
                PrimaryActivity.CV_HEATING,
                PrimaryActivity.CV_START_KICK,
                PrimaryActivity.WAITING_VALVES,
            )
            or (
                primary_activity is PrimaryActivity.DEFROST_HOLD
                and runtime.execution.wp_currently_running
            )
        )
    )
    if live_telemetry.wp_z1_target_temp_c is not None:
        fallback_target_c: float | int = live_telemetry.wp_z1_target_temp_c
    elif runtime.execution.last_z1_target_c is not None:
        fallback_target_c = runtime.execution.last_z1_target_c
    else:
        fallback_target_c = options.watchdog_fallback_t_sup_c

    supply_target_c: int | None = (
        max(options.t_sup_min_c, min(options.t_sup_max_c, int(fallback_target_c)))
        if cv_active
        else None
    )

    manual_off_zones = {
        ov.zone_key
        for ov in runtime.overrides.zone_overrides
        if isinstance(ov, ManualOffOverride)
    }
    zones: dict[ZoneKey, ZoneIntent] = {}
    for zone_key in CANONICAL_ZONE_KEYS:
        is_manual_off = (not is_summer_or_cooling) and (zone_key in manual_off_zones)
        is_open_online = (
            cv_active
            and (not is_manual_off)
            and live_telemetry.valve_open_by_zone.get(zone_key) is True
            and zone_key.manifold_node_id not in live_telemetry.offline_manifolds
        )
        is_wk = zone_key is ZoneKey.WK
        if is_open_online:
            zone_reason = (
                ReasonCode.PRIMARY_DEMAND if is_wk else ReasonCode.UPPER_PIGGYBACK
            )
        elif is_summer_or_cooling:
            zone_reason = mode.reason
        elif is_manual_off:
            zone_reason = ReasonCode.MANUAL_OFF
        else:
            zone_reason = ReasonCode.ON_TARGET
        zones[zone_key] = ZoneIntent(
            zone_key=zone_key,
            kind=(
                (ValveIntentKind.PRIMARY_DEMAND if is_wk else ValveIntentKind.PIGGYBACK)
                if is_open_online
                else ValveIntentKind.OFF
            ),
            valve_open=is_open_online,
            t_set_display_c=None,
            t_set_internal_c=None,
            reason=zone_reason,
        )

    legionella_requested = (not mode.cooling_active) and bool(
        runtime.dhw.legionella_owned_by_bb
        and live_telemetry.dhw.sonoff_heater_on is True
    )
    return ControlIntent(
        generated_utc=now_utc,
        mode=mode,
        cv_run_requested=cv_active,
        t_sup_target_c=supply_target_c,
        dhw_run_requested=dhw_active,
        dhw_force_pulse=False,
        dhw_target_temp_c=None,
        legionella_heater_requested=legionella_requested,
        buffer_harvesting_allowed=not is_summer_or_cooling,
        summer_exercise_requested=False,
        zone_intents=zones,
        office_ac_intent=OfficeAcIntent(
            OfficeMode.OFF, "off", None, "quiet", send_command=False
        ),
    )


@dataclass(frozen=True, slots=True)
class ActiveCvState:
    """Resolved live heat-pump CV state and remaining min-run/off slot counts."""

    wp_cv_running_now: bool
    active_cv_t_sup_c: int | None
    remaining_min_run_slots: int
    remaining_min_off_slots: int


def _remaining_slots(
    *, active: bool, anchor_utc: int | None, min_s: int, now_utc: int
) -> int:
    if not active or anchor_utc is None:
        return 0
    elapsed_s = max(0, now_utc - anchor_utc)
    remaining_s = max(0, min_s - elapsed_s)
    return math.ceil(remaining_s / const.DT_PLAN_S)


def resolve_active_cv_state(
    runtime_snapshot: RuntimePersistenceState,
    live_telemetry: ExecutionTelemetry,
    options_snapshot: UserPlannerOptions,
    primary_activity: PrimaryActivity,
    utc_now: int,
) -> ActiveCvState:
    """Determine live CV run state, supply target, and min-run/off slots."""
    if runtime_snapshot.active_control:
        wp_cv_running_now = bool(
            primary_activity
            in (PrimaryActivity.CV_START_KICK, PrimaryActivity.CV_HEATING)
            or runtime_snapshot.execution.wp_currently_running
        )
        active_cv_t_sup = (
            live_telemetry.wp_z1_target_temp_c
            if live_telemetry.wp_z1_target_temp_c is not None
            else runtime_snapshot.execution.last_z1_target_c
        )
        return ActiveCvState(
            wp_cv_running_now=wp_cv_running_now,
            active_cv_t_sup_c=active_cv_t_sup,
            remaining_min_run_slots=_remaining_slots(
                active=wp_cv_running_now,
                anchor_utc=runtime_snapshot.execution.run_started_utc,
                min_s=options_snapshot.min_run_s,
                now_utc=utc_now,
            ),
            remaining_min_off_slots=_remaining_slots(
                active=not wp_cv_running_now,
                anchor_utc=runtime_snapshot.execution.run_stopped_utc,
                min_s=options_snapshot.min_off_s,
                now_utc=utc_now,
            ),
        )

    wp_cv_running_now = bool(
        not live_telemetry.wp_cooling_active
        and live_telemetry.dhw.threeway_valve != "Tank"
        and primitives.is_finite_float(live_telemetry.wp_compressor_freq_hz)
        and float(live_telemetry.wp_compressor_freq_hz) >= 15.0
    )
    z1_target_c = live_telemetry.wp_z1_target_temp_c
    if (
        live_telemetry.wp_heating_mode == "direct"
        and primitives.is_finite_float(z1_target_c)
        and options_snapshot.t_sup_min_c <= z1_target_c <= options_snapshot.t_sup_max_c
    ):
        active_cv_t_sup = int(z1_target_c)
    elif wp_cv_running_now and primitives.is_finite_float(
        live_telemetry.wp_outlet_temp_c
    ):
        active_cv_t_sup = round(float(live_telemetry.wp_outlet_temp_c))
    else:
        active_cv_t_sup = None
    return ActiveCvState(
        wp_cv_running_now=wp_cv_running_now,
        active_cv_t_sup_c=active_cv_t_sup,
        remaining_min_run_slots=0,
        remaining_min_off_slots=0,
    )
