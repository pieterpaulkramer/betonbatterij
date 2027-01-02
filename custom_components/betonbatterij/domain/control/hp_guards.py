"""Typed hardware guards, EEPROM budget, DHW tracker, buffer-harvest guard, and helpers.

Supports `hp_executor.py` with cohesive typed guards and helpers for:
- Rolling 24-hour Panasonic EEPROM write-cap tracking
- DHW session lifecycle tracking (completion latch, start timeout, retry
  backoff, defrost-duration shift, and Force-DHW pulse pacing)
- 200 L buffer-harvesting valve filtering, per-zone `T_floor_ref`, Schmitt
  trigger, room hysteresis, per-zone 60 s debounce, and 25-minute cooldown
- Conservative NTP restart anchor reconstruction and operating-mode parsing

Pure Python (`"requirements": []`), zero `homeassistant.*`, `numpy`, `scipy`,
`domain/planner/`, or `domain/twin/` imports.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

from .. import contracts, primitives, zones
from ..control_contracts import (
    ControlIntent,
    DhwOperatingModeIntent,
    ExecutionTelemetry,
    ReasonCode,
    UserPlannerOptions,
    ValveIntentKind,
)

_LOGGER = logging.getLogger(__name__)

EEPROM_WINDOW_S: int = 86_400
EEPROM_WARNING_RATIO: float = 0.80
DHW_FORCE_PULSE_INTERVAL_S: float = 300.0
DHW_START_TIMEOUT_S: float = 900.0
DHW_RETRY_BACKOFF_S: float = 1800.0
BUFFER_HARVEST_START_MARGIN_C: float = 2.5
BUFFER_HARVEST_STOP_MARGIN_C: float = primitives.BUFFER_HARVEST_MARGIN_C
BUFFER_HARVEST_MIN_START_TEMP_C: float = 22.0
BUFFER_HARVEST_ROOM_HYST_C: float = 0.20
BUFFER_HARVEST_COOLDOWN_S: float = 1500.0
BUFFER_HARVEST_MAX_S: float = 1800.0
BUFFER_HARVEST_LOW_DEBOUNCE_S: float = 60.0
CV_EMERGENCY_OVERHEAT_MARGIN_C: float = 1.5
START_KICK_INLET_BOOST_C: float = 3.5
MONO_EPS_S: float = 1e-9
TEMP_EPS_C: float = 1e-9

_BLOCKED_HARVEST_REASONS: frozenset[ReasonCode] = frozenset(
    {
        ReasonCode.MANUAL_OFF,
        ReasonCode.SUMMER,
        ReasonCode.WP_COOLING,
        ReasonCode.SENSOR_STALE,
        ReasonCode.MANIFOLD_OFFLINE,
    }
)

_OPERATING_MODE_MAP: Final[Mapping[str, DhwOperatingModeIntent]] = MappingProxyType(
    {
        "heat": "heat_only",
        "heatonly": "heat_only",
        "heat+dhw": "heat_dhw",
        "heatdhw": "heat_dhw",
        "heatplusdhw": "heat_dhw",
        "heatanddhw": "heat_dhw",
        "heat+tank": "heat_dhw",
        "heattank": "heat_dhw",
        "dhw": "dhw_only",
        "dhwonly": "dhw_only",
        "tank": "dhw_only",
        "tankonly": "dhw_only",
    }
)


def elapsed_at_least(
    now_mono: float,
    start_mono: float | None,
    threshold_s: float,
) -> bool:
    """True when `start_mono` is set and elapsed monotonic time >= `threshold_s`."""
    return start_mono is not None and (now_mono - start_mono) >= (
        threshold_s - MONO_EPS_S
    )


def normalize_operating_mode(raw: str | None) -> DhwOperatingModeIntent | None:
    """Normalizes a HeishaMon/HA operating-mode label to a canonical intent."""
    if raw is None:
        return None
    normalized = raw.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    return _OPERATING_MODE_MAP.get(normalized)


def compute_start_kick_target_c(
    t_sup_goal_c: int,
    t_inlet_c: float,
    t_min_c: int = 24,
    t_max_c: int = 34,
) -> int:
    """Computes Start-Kick target `min(t_max, max(t_min, t_goal, ceil(t_inlet + 3.5)))`.

    Panasonic Aquarea T-CAP direct mode ignores start requests when `T_inlet` is
    within ~3 °C of the Z1 target; the `+3.5 °C` ceiling lift creates enough
    deadband headroom to reliably ignite the compressor on warm restarts.
    """
    return min(
        t_max_c,
        max(t_min_c, t_sup_goal_c, math.ceil(t_inlet_c + START_KICK_INLET_BOOST_C)),
    )


def resolve_zone_floor_ref_c(
    zone_key: zones.ZoneKey,
    telemetry: ExecutionTelemetry,
) -> float | None:
    """Resolves per-zone slab/floor reference temperature for buffer harvesting."""
    if zone_key is zones.ZoneKey.WK and primitives.is_finite_float(
        telemetry.t_floor_wk_c
    ):
        return float(telemetry.t_floor_wk_c)
    if zone_key is zones.ZoneKey.KANTOOR and primitives.is_finite_float(
        telemetry.t_floor_kt_c
    ):
        return float(telemetry.t_floor_kt_c)
    proxy_c = telemetry.t_floor_proxies_c.get(str(zone_key))
    if primitives.is_finite_float(proxy_c):
        return float(proxy_c)
    air_c = telemetry.t_air_by_zone.get(zone_key)
    if primitives.is_finite_float(air_c):
        return float(air_c) + 1.0
    return None


def reconstruct_min_guard_mono(
    event_utc: int | None, utc_now: int, mono_now: float
) -> float | None:
    """Reconstructs monotonic anchor conservatively (`-60 s`) for min-guards."""
    if event_utc is None:
        return None
    # Subtract 60 s for NTP clock skew so min-run/min-off guards never end early.
    return mono_now - max(0.0, min(86_400.0, float(utc_now - event_utc) - 60.0))


def reconstruct_max_guard_mono(
    event_utc: int | None, utc_now: int, mono_now: float
) -> float | None:
    """Reconstructs monotonic anchor conservatively (`+60 s`) for max-guards."""
    if event_utc is None:
        return None
    # Add 60 s for NTP clock skew so max-duration guards never overshoot.
    return mono_now - max(60.0, min(86_400.0, float(utc_now - event_utc) + 60.0))


class EepromBudget:
    """Rolling 24-hour Panasonic EEPROM write-cap tracker.

    Every Z1 setpoint/mode and operating-mode write hits finite-endurance
    Panasonic mainboard EEPROM (~100k cycles). Routine writes are capped at
    `daily_cap` per rolling 24 h; stop/safety writes bypass the cap so shutdown
    and frost actions never stall.
    """

    __slots__ = ("_timestamps",)

    def __init__(self, timestamps: Sequence[int] = ()) -> None:
        """Initializes the budget with pre-sorted, in-window timestamps.

        Args:
            timestamps: UTC epoch seconds sorted ascending and already pruned to
                the rolling 24 h window. Use `from_persisted()` for raw persisted
                data so `prune()` remains exact.
        """
        self._timestamps: deque[int] = deque(timestamps)

    @classmethod
    def from_persisted(cls, timestamps: Sequence[int], utc_now: int) -> EepromBudget:
        """Constructs a budget from persisted timestamps within the 24 h window."""
        cutoff_utc = utc_now - EEPROM_WINDOW_S
        return cls(sorted(ts for ts in timestamps if ts > cutoff_utc))

    @property
    def writes_24h(self) -> int:
        return len(self._timestamps)

    def prune(self, now_utc: int) -> None:
        cutoff_utc = now_utc - EEPROM_WINDOW_S
        while self._timestamps and self._timestamps[0] <= cutoff_utc:
            self._timestamps.popleft()

    def export_timestamps(self, ref_utc: int | None) -> tuple[int, ...]:
        if ref_utc is not None:
            self.prune(ref_utc)
        return tuple(self._timestamps)

    def authorize_write(
        self,
        now_utc: int,
        daily_cap: int,
        *,
        label: str,
        is_stop_or_safety: bool = False,
    ) -> bool:
        """Consumes one EEPROM write slot unless blocked by `daily_cap`."""
        self.prune(now_utc)
        if not is_stop_or_safety and len(self._timestamps) >= daily_cap:
            _LOGGER.warning("EEPROM 24h cap (%d) blocked write %s", daily_cap, label)
            return False
        self._timestamps.append(now_utc)
        return True

    def is_cap_hit(self, daily_cap: int) -> bool:
        return len(self._timestamps) >= daily_cap

    def is_warning(self, daily_cap: int) -> bool:
        return len(self._timestamps) >= max(1, int(daily_cap * EEPROM_WARNING_RATIO))


@dataclass(frozen=True, slots=True)
class _DhwSession:
    """Active DHW session state (guarantees non-None `started_mono`)."""

    started_mono: float
    comp_ran: bool = False
    seen_tank: bool = False
    last_pulse_mono: float | None = None


@dataclass(frozen=True, slots=True)
class DhwExitOutcome:
    """Result of a completed, cancelled, or timed-out DHW session."""

    comp_ran: bool


class DhwSessionTracker:
    """Tracks active DHW sessions, completion latches, and timeout backoff."""

    __slots__ = (
        "_completed_intent_utc",
        "_just_completed",
        "_retry_after_mono",
        "_session",
    )

    def __init__(self) -> None:
        self._session: _DhwSession | None = None
        self._just_completed: bool = False
        self._completed_intent_utc: int | None = None
        self._retry_after_mono: float | None = None

    @classmethod
    def from_restored_session(
        cls,
        *,
        started_mono: float,
        seen_tank: bool,
        comp_ran: bool,
    ) -> DhwSessionTracker:
        """Constructs a tracker restored into an active live DHW session."""
        tracker = cls()
        tracker._session = _DhwSession(
            started_mono=started_mono,
            comp_ran=comp_ran,
            seen_tank=seen_tank,
        )
        return tracker

    @property
    def active(self) -> bool:
        """True while a DHW session is active."""
        return self._session is not None

    @property
    def just_completed(self) -> bool:
        """True iff the most recent tick finished DHW after seeing `'Tank'`."""
        return self._just_completed

    def begin_tick(self, intent: ControlIntent) -> None:
        """Resets per-tick completion flag and clears stale latches for `intent`."""
        self._just_completed = False
        # Planner refreshes every 15 min while executor ticks every 1 min: latch
        # the completed intent timestamp so stale `dhw_run_requested` cannot
        # immediately re-trigger DHW until a newer intent arrives.
        if (
            self._completed_intent_utc is not None
            and intent.generated_utc != self._completed_intent_utc
        ):
            self._completed_intent_utc = None
        if not intent.dhw_run_requested:
            self._retry_after_mono = None

    def shift_for_defrost(self, dur_s: float) -> None:
        """Shifts pre-Tank start anchor forward by defrost duration."""
        if self._session is not None and not self._session.seen_tank:
            self._session = replace(
                self._session, started_mono=self._session.started_mono + dur_s
            )

    def clear_session(self) -> None:
        """Clears active DHW session state while preserving cross-tick latches."""
        self._session = None

    def is_start_blocked(self, intent: ControlIntent, monotonic_s: float) -> bool:
        """True when completion latch or timeout backoff blocks a planned start."""
        return self._completed_intent_utc == intent.generated_utc or (
            self._retry_after_mono is not None
            and monotonic_s < self._retry_after_mono - MONO_EPS_S
        )

    def check_exit(
        self,
        *,
        threeway_valve: str,
        dhw_run_requested: bool,
        intent_generated_utc: int,
        comp_running: bool,
        monotonic_s: float,
    ) -> DhwExitOutcome | None:
        """Exits an active DHW session on completion, cancellation, or timeout."""
        session = self._session
        if session is None or threeway_valve != "Room":
            return None
        timed_out = not session.seen_tank and elapsed_at_least(
            monotonic_s, session.started_mono, DHW_START_TIMEOUT_S
        )
        if not (session.seen_tank or not dhw_run_requested or timed_out):
            return None
        if timed_out:
            _LOGGER.warning(
                "DHW start timed out after %.0f s waiting for 3-way valve Tank",
                monotonic_s - session.started_mono,
            )
        comp_ran = session.comp_ran or comp_running
        self._session = None
        if session.seen_tank:
            self._just_completed = True
            self._completed_intent_utc = intent_generated_utc
            self._retry_after_mono = None
        elif timed_out:
            self._completed_intent_utc = intent_generated_utc
            self._retry_after_mono = monotonic_s + DHW_RETRY_BACKOFF_S
        return DhwExitOutcome(comp_ran=comp_ran)

    def observe_active(
        self,
        *,
        monotonic_s: float,
        live_tank: bool,
        comp_running: bool,
    ) -> None:
        """Starts or updates the active DHW session from live telemetry."""
        session = self._session
        if session is None:
            self._session = _DhwSession(
                started_mono=monotonic_s,
                comp_ran=comp_running,
                seen_tank=live_tank,
            )
        else:
            self._session = replace(
                session,
                seen_tank=session.seen_tank or live_tank,
                comp_ran=session.comp_ran or comp_running,
            )

    def should_force_pulse(
        self,
        *,
        threeway_valve: str,
        force_pulse_requested: bool,
        monotonic_s: float,
    ) -> bool:
        """True when a Force-DHW pulse should be emitted on this tick."""
        session = self._session
        if session is None or threeway_valve == "Tank":
            return False
        auto_fallback_due = threeway_valve == "Room" and elapsed_at_least(
            monotonic_s, session.started_mono, DHW_FORCE_PULSE_INTERVAL_S
        )
        if not (force_pulse_requested or auto_fallback_due):
            return False
        return session.last_pulse_mono is None or elapsed_at_least(
            monotonic_s, session.last_pulse_mono, DHW_FORCE_PULSE_INTERVAL_S
        )

    def mark_pulse(self, monotonic_s: float) -> None:
        """Records the monotonic timestamp of an emitted Force-DHW pulse."""
        if self._session is not None:
            self._session = replace(self._session, last_pulse_mono=monotonic_s)


class BufferHarvestGuard:
    """Manages 200 L buffer-harvest selection, per-zone ΔT, and anti-oscillation."""

    __slots__ = (
        "_active_zones",
        "_low_mono_by_zone",
        "_post_cv_zones",
        "_started_mono",
        "_stopped_mono",
    )

    def __init__(
        self,
        *,
        started_mono: float | None = None,
        stopped_mono: float | None = None,
        active_zones: Iterable[zones.ZoneKey] = (),
    ) -> None:
        self._started_mono: float | None = started_mono
        self._stopped_mono: float | None = stopped_mono
        self._active_zones: set[zones.ZoneKey] = set(active_zones)
        self._post_cv_zones: set[zones.ZoneKey] = set()
        self._low_mono_by_zone: dict[zones.ZoneKey, float] = {}

    @property
    def active(self) -> bool:
        """True while a buffer-harvesting session is active."""
        return self._started_mono is not None

    @property
    def started_mono(self) -> float | None:
        """Monotonic timestamp when active buffer harvesting began, if any."""
        return self._started_mono

    @property
    def stopped_mono(self) -> float | None:
        """Monotonic timestamp when the last harvest ended (cooldown anchor)."""
        return self._stopped_mono

    def clear_active(self) -> None:
        """Clears active harvest state without setting cooldown (e.g. CV/cooling)."""
        self._started_mono = None
        self._active_zones.clear()
        self._post_cv_zones.clear()
        self._low_mono_by_zone.clear()

    def clear_cooldown(self) -> None:
        """Clears harvest anti-oscillation cooldown (called when CV runs)."""
        self._stopped_mono = None

    def stop(self, mono_s: float, *, start_cooldown: bool = True) -> None:
        """Stops an active harvest session, optionally starting cooldown."""
        if start_cooldown:
            self._stopped_mono = mono_s
        self.clear_active()

    @classmethod
    def from_persisted(
        cls,
        harvest_started_utc: int | None,
        harvest_stopped_utc: int | None,
        utc_now: int,
        mono_now: float,
        *,
        active_on_restore: bool = False,
        open_zones: Sequence[zones.ZoneKey] = (),
    ) -> BufferHarvestGuard:
        """Constructs a guard with conservative NTP margins (`+60 s` / `-60 s`)."""
        stopped_mono = reconstruct_min_guard_mono(
            harvest_stopped_utc, utc_now, mono_now
        )
        if harvest_started_utc is not None and active_on_restore:
            started_mono = reconstruct_max_guard_mono(
                harvest_started_utc, utc_now, mono_now
            )
            active_zones: tuple[zones.ZoneKey, ...] = tuple(open_zones)
        else:
            started_mono = None
            active_zones = ()
        return cls(
            started_mono=started_mono,
            stopped_mono=stopped_mono,
            active_zones=active_zones,
        )

    @staticmethod
    def filter_safe_valves(
        candidates: Sequence[zones.ZoneKey],
        telemetry: ExecutionTelemetry,
        intent: ControlIntent,
        options: UserPlannerOptions,
        *,
        check_pvc: bool = True,
        min_overheat_margin_c: float = 0.0,
    ) -> list[zones.ZoneKey]:
        """Filters online zones safe to receive heat (lockout, PVC, overheat)."""
        safe: list[zones.ZoneKey] = []
        for zone_key in candidates:
            if zone_key.manifold_node_id in telemetry.offline_manifolds:
                continue
            z_intent = intent.zone_intents.get(zone_key)
            if z_intent is not None and (
                z_intent.kind is ValveIntentKind.STALE_LOCKOUT
                or z_intent.reason in _BLOCKED_HARVEST_REASONS
            ):
                continue
            if (
                check_pvc
                and zone_key is zones.ZoneKey.WK
                and primitives.is_finite_float(telemetry.t_surface_wk_c)
                and telemetry.t_surface_wk_c > options.max_surface_temp_c
            ):
                continue
            profile = options.zone_profiles.get(zone_key)
            ref_temps = [
                *([] if profile is None else [profile.comfort_temp_c]),
                *(
                    [float(z_intent.t_set_display_c)]
                    if z_intent is not None
                    and primitives.is_finite_float(z_intent.t_set_display_c)
                    else []
                ),
            ]
            effective_flex_c = (
                max(0.0, float(z_intent.flex_margin_c))
                if z_intent is not None
                and z_intent.flex_margin_c is not None
                and primitives.is_finite_float(z_intent.flex_margin_c)
                else options.zone_flex_margin_c(zone_key)
            )
            overheat_margin_c = max(min_overheat_margin_c, effective_flex_c)
            air_c = telemetry.t_air_by_zone.get(zone_key)
            if (
                primitives.is_finite_float(air_c)
                and ref_temps
                and air_c >= max(ref_temps) + overheat_margin_c
            ):
                continue
            safe.append(zone_key)
        return safe

    def _is_zone_demanding(
        self,
        zone_key: zones.ZoneKey,
        telemetry: ExecutionTelemetry,
        intent: ControlIntent,
    ) -> bool:
        """True when room air is below the zone's internal target (+ active hyst)."""
        z_intent = intent.zone_intents.get(zone_key)
        air_c = telemetry.t_air_by_zone.get(zone_key)
        if (
            z_intent is None
            or not primitives.is_finite_float(z_intent.t_set_internal_c)
            or not primitives.is_finite_float(air_c)
        ):
            return False
        hyst = BUFFER_HARVEST_ROOM_HYST_C if zone_key in self._active_zones else 0.0
        return float(air_c) < (float(z_intent.t_set_internal_c) + hyst) - TEMP_EPS_C

    @staticmethod
    def _passes_delta_t(
        zone_key: zones.ZoneKey,
        telemetry: ExecutionTelemetry,
        cal_buf_top_c: float,
        *,
        use_stop_margin: bool,
    ) -> bool:
        """True when calibrated buffer top exceeds the zone's Schmitt ΔT threshold."""
        floor_ref_c = resolve_zone_floor_ref_c(zone_key, telemetry)
        if floor_ref_c is None:
            return False
        air_c = telemetry.t_air_by_zone.get(zone_key)
        effective_ref_c = (
            max(floor_ref_c, float(air_c))
            if primitives.is_finite_float(air_c)
            else floor_ref_c
        )
        if use_stop_margin:
            return cal_buf_top_c > (
                effective_ref_c + BUFFER_HARVEST_STOP_MARGIN_C + TEMP_EPS_C
            )
        return cal_buf_top_c >= (
            BUFFER_HARVEST_MIN_START_TEMP_C - TEMP_EPS_C
        ) and cal_buf_top_c >= (
            effective_ref_c + BUFFER_HARVEST_START_MARGIN_C - TEMP_EPS_C
        )

    def evaluate(
        self,
        telemetry: ExecutionTelemetry,
        intent: ControlIntent,
        options: UserPlannerOptions,
        buffer_offsets: contracts.BufferSensorOffsets,
        open_online_zones: Sequence[zones.ZoneKey],
        monotonic_s: float,
        *,
        cv_just_stopped: bool = False,
    ) -> list[zones.ZoneKey]:
        """Evaluates which zones should harvest residual 200 L buffer heat.

        Supports both cold-start harvesting (from idle, during `min_off`, or
        during DHW — strictly into demanding safe zones with `>= 22.0 °C`
        cold-start floor, `+2.5 °C` start margin above `max(T_floor_ref, T_air)`,
        and `25 min` cooldown) and post-CV continuation (draining into
        already-open safe zones down to `+1.5 °C` with per-zone `60 s`
        debounce and `30 min` max duration).
        """
        if not (
            intent.buffer_harvesting_allowed
            and primitives.is_finite_float(telemetry.t_buf_top_raw_c)
            and primitives.is_finite_float(buffer_offsets.buf_top_offset_c)
        ):
            if self.active:
                self.stop(monotonic_s, start_cooldown=True)
            return []

        if self.active and elapsed_at_least(
            monotonic_s, self._started_mono, BUFFER_HARVEST_MAX_S
        ):
            self.stop(monotonic_s, start_cooldown=True)
            return []

        if (
            not self.active
            and not cv_just_stopped
            and self._stopped_mono is not None
            and not elapsed_at_least(
                monotonic_s, self._stopped_mono, BUFFER_HARVEST_COOLDOWN_S
            )
        ):
            return []

        safe_all = self.filter_safe_valves(
            zones.CANONICAL_ZONE_KEYS, telemetry, intent, options, check_pvc=True
        )
        safe_set = set(safe_all)
        post_cv_pool = (
            {z for z in open_online_zones if z in safe_set}
            if cv_just_stopped
            else {z for z in self._post_cv_zones if z in safe_set}
        )
        has_any_target = any(
            primitives.is_finite_float(zi.t_set_internal_c)
            for zi in intent.zone_intents.values()
        )
        # Preserve an already-active restored harvest during startup hold
        # before the first 15-minute plan populates per-zone targets.
        carry_pool = (
            post_cv_pool | ({z for z in self._active_zones if z in safe_set})
            if self.active and not has_any_target
            else post_cv_pool
        )

        candidates = [
            z
            for z in safe_all
            if z in carry_pool or self._is_zone_demanding(z, telemetry, intent)
        ]
        if not candidates:
            if self.active:
                self.stop(monotonic_s, start_cooldown=True)
            return []

        cal_buf_top_c = float(telemetry.t_buf_top_raw_c) + float(
            buffer_offsets.buf_top_offset_c
        )
        selected: list[zones.ZoneKey] = []
        for zone_key in candidates:
            use_stop_margin = (cv_just_stopped and zone_key in post_cv_pool) or (
                zone_key in self._active_zones
            )
            if self._passes_delta_t(
                zone_key, telemetry, cal_buf_top_c, use_stop_margin=use_stop_margin
            ):
                selected.append(zone_key)
                self._low_mono_by_zone.pop(zone_key, None)
            elif self.active and zone_key in self._active_zones:
                low_start = self._low_mono_by_zone.setdefault(zone_key, monotonic_s)
                if not elapsed_at_least(
                    monotonic_s, low_start, BUFFER_HARVEST_LOW_DEBOUNCE_S
                ):
                    selected.append(zone_key)
                else:
                    self._low_mono_by_zone.pop(zone_key, None)

        if selected:
            selected_set = set(selected)
            if self._started_mono is None:
                self._started_mono = monotonic_s
            self._post_cv_zones = selected_set & post_cv_pool
            self._active_zones = selected_set
            self._low_mono_by_zone = {
                z: ts for z, ts in self._low_mono_by_zone.items() if z in selected_set
            }
            return selected

        if self.active:
            self.stop(monotonic_s, start_cooldown=True)
        return []
