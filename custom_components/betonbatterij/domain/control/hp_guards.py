"""Typed hardware guards, EEPROM budget, buffer-harvest guard, and helpers.

Supports `hp_execution_fsm.py` with cohesive typed state machines/helpers for:
- Rolling 24-hour Panasonic EEPROM write-cap tracking and per-tick rollback
- 200 L buffer-harvesting valve filtering, dynamic `T_floor_ref`, and debounce
- Typed per-tick rollback snapshots for Z1/DHW command dispatch failures
- Conservative NTP restart anchor reconstruction and operating-mode parsing

Pure Python (`"requirements": []`), zero `homeassistant.*`, `numpy`, `scipy`,
`domain/planner/`, or `domain/twin/` imports.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .. import contracts, primitives, zones
from ..control_contracts import (
    ControlIntent,
    DhwOperatingModeIntent,
    ExecutionTelemetry,
    UserPlannerOptions,
)

_LOGGER = logging.getLogger(__name__)

EEPROM_WINDOW_S: int = 86_400
EEPROM_WARNING_RATIO: float = 0.80
BUFFER_HARVEST_MARGIN_C: float = primitives.BUFFER_HARVEST_MARGIN_C
BUFFER_HARVEST_MAX_S: float = 1800.0
BUFFER_HARVEST_LOW_DEBOUNCE_S: float = 60.0
BUFFER_HARVEST_OVERHEAT_MARGIN_C: float = 1.5
START_KICK_INLET_BOOST_C: float = 3.5
MONO_EPS_S: float = 1e-9
TEMP_EPS_C: float = 1e-9

_OPERATING_MODE_MAP: dict[str, DhwOperatingModeIntent] = {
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


def compute_buffer_floor_ref_c(
    open_zones: Sequence[zones.ZoneKey],
    telemetry: ExecutionTelemetry,
    flow_rates_l_min: Mapping[str, float] | None = None,
) -> float | None:
    """Computes dynamic `T_floor_ref` hierarchy for 200 L buffer harvesting."""
    for zone_key, floor_c in (
        (zones.ZoneKey.WK, telemetry.t_floor_wk_c),
        (zones.ZoneKey.KANTOOR, telemetry.t_floor_kt_c),
    ):
        if zone_key in open_zones and primitives.is_finite_float(floor_c):
            return float(floor_c)

    flow_map = flow_rates_l_min or {}
    weighted_proxies: list[tuple[float, float]] = []
    for zone_key in open_zones:
        proxy_c = telemetry.t_floor_proxies_c.get(str(zone_key))
        if not primitives.is_finite_float(proxy_c):
            continue
        raw_flow = flow_map.get(str(zone_key), 1.0)
        weight = (
            float(raw_flow)
            if primitives.is_finite_float(raw_flow) and float(raw_flow) > 0.0
            else 1.0
        )
        weighted_proxies.append((weight, float(proxy_c)))

    if weighted_proxies:
        total_w = sum(w for w, _ in weighted_proxies)
        return sum(w * t for w, t in weighted_proxies) / total_w

    air_temps = [
        float(air_c)
        for z in open_zones
        if primitives.is_finite_float(air_c := telemetry.t_air_by_zone.get(z))
    ]
    return (max(air_temps) + 1.0) if air_temps else None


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


@dataclass(slots=True)
class FsmRollbackSnapshot:
    """Per-tick rollback snapshot for Z1 throttle and DHW pulse state."""

    z1_write_mono: float | None = None
    z1_target_c: int | None = None
    step_down_mono: float | None = None
    kick_stepdown: bool = False
    z1_target_attempted: bool = False
    pulse_sent_before: bool = False


class EepromBudget:
    """Rolling 24-hour Panasonic EEPROM write-cap tracker with per-tick rollback.

    Every Z1 setpoint/mode and operating-mode write hits finite-endurance
    Panasonic mainboard EEPROM (~100k cycles). Routine writes are capped at
    `daily_cap` per rolling 24 h; stop/safety writes bypass the cap so shutdown
    and frost actions never stall, and failed HA dispatches roll back their
    consumed slots so transient bus errors do not burn budget.
    """

    __slots__ = ("_tick_added", "_tick_utc", "_timestamps")

    def __init__(self) -> None:
        self._timestamps: deque[int] = deque()
        self._tick_utc: int | None = None
        self._tick_added: dict[str, int] = {}

    @property
    def writes_24h(self) -> int:
        return len(self._timestamps)

    def prune(self, now_utc: int) -> None:
        cutoff_utc = now_utc - EEPROM_WINDOW_S
        while self._timestamps and self._timestamps[0] <= cutoff_utc:
            self._timestamps.popleft()

    def begin_tick(self, now_utc: int | None) -> None:
        self._tick_utc = now_utc
        self._tick_added = {}
        if now_utc is not None:
            self.prune(now_utc)

    def restore(self, timestamps: Sequence[int], utc_now: int) -> None:
        cutoff_utc = utc_now - EEPROM_WINDOW_S
        self._timestamps = deque(sorted(ts for ts in timestamps if ts > cutoff_utc))
        self._tick_utc = None
        self._tick_added = {}

    def export_timestamps(self, ref_utc: int | None) -> tuple[int, ...]:
        if ref_utc is not None:
            self.prune(ref_utc)
        return tuple(self._timestamps)

    def authorize_write(
        self,
        now_utc: int,
        daily_cap: int,
        *,
        bucket: str,
        label: str,
        is_stop_or_safety: bool = False,
    ) -> bool:
        """Consumes one EEPROM write slot unless blocked by `daily_cap`."""
        if not is_stop_or_safety and len(self._timestamps) >= daily_cap:
            _LOGGER.warning("EEPROM 24h cap (%d) blocked write %s", daily_cap, label)
            return False
        self._timestamps.append(now_utc)
        self._tick_added[bucket] = self._tick_added.get(bucket, 0) + 1
        return True

    def rollback(self, failed_steps: frozenset[str]) -> None:
        """Removes EEPROM write counts from the current tick for failed buckets."""
        if self._tick_utc is None or not failed_steps:
            return
        remaining = sum(self._tick_added.pop(b, 0) for b in failed_steps)
        if remaining <= 0:
            return
        kept: list[int] = []
        for entry_ts in reversed(self._timestamps):
            if remaining > 0 and entry_ts == self._tick_utc:
                remaining -= 1
            else:
                kept.append(entry_ts)
        kept.reverse()
        self._timestamps = deque(kept)

    def is_cap_hit(self, daily_cap: int) -> bool:
        return len(self._timestamps) >= daily_cap

    def is_warning(self, daily_cap: int) -> bool:
        return len(self._timestamps) >= max(1, int(daily_cap * EEPROM_WARNING_RATIO))


class BufferHarvestGuard:
    """Tracks 200 L buffer-harvest timers, secondary harvest, and safety filters."""

    __slots__ = ("_low_mono", "_secondary_active", "_started_mono")

    def __init__(self) -> None:
        self._started_mono: float | None = None
        self._low_mono: float | None = None
        self._secondary_active: bool = False

    @property
    def started_mono(self) -> float | None:
        """Monotonic timestamp when active buffer harvesting began, if any."""
        return self._started_mono

    @property
    def secondary_active(self) -> bool:
        """True while secondary buffer harvesting runs alongside DHW."""
        return self._secondary_active

    def reset(self) -> None:
        """Clears all buffer-harvest timer and secondary-harvest state."""
        self._started_mono = None
        self._low_mono = None
        self._secondary_active = False

    def start(
        self,
        mono_s: float,
        *,
        secondary: bool = False,
        preserve_start: bool = False,
    ) -> None:
        """Starts (or promotes) buffer harvesting from `mono_s`."""
        if not preserve_start or self._started_mono is None:
            self._started_mono = mono_s
        if not preserve_start:
            self._low_mono = None
        self._secondary_active = secondary

    def stop(self, *, keep_primary: bool = False) -> None:
        """Stops secondary harvesting (keeping primary timer) or full harvesting."""
        if keep_primary:
            self._secondary_active = False
        else:
            self.reset()

    def restore(
        self,
        harvest_started_utc: int | None,
        utc_now: int,
        mono_now: float,
    ) -> None:
        """Restores harvest timer conservatively (`+60 s`) from persistence."""
        self._started_mono = reconstruct_max_guard_mono(
            harvest_started_utc, utc_now, mono_now
        )
        self._low_mono = None
        self._secondary_active = False

    @staticmethod
    def filter_safe_valves(
        candidates: Sequence[zones.ZoneKey],
        telemetry: ExecutionTelemetry,
        intent: ControlIntent,
        options: UserPlannerOptions,
        *,
        check_pvc: bool = True,
    ) -> list[zones.ZoneKey]:
        """Filters online zones safe to receive buffer heat (PVC & air overheat cap)."""
        safe: list[zones.ZoneKey] = []
        for zone_key in candidates:
            if zone_key.manifold_node_id in telemetry.offline_manifolds:
                continue
            if (
                check_pvc
                and zone_key is zones.ZoneKey.WK
                and primitives.is_finite_float(telemetry.t_surface_wk_c)
                and telemetry.t_surface_wk_c > options.max_surface_temp_c
            ):
                continue
            profile = options.zone_profiles.get(zone_key)
            z_intent = intent.zone_intents.get(zone_key)
            ref_temps = [
                *([] if profile is None else [profile.comfort_temp_c]),
                *(
                    [z_intent.t_set_display_c]
                    if z_intent is not None and z_intent.t_set_display_c is not None
                    else []
                ),
            ]
            air_c = telemetry.t_air_by_zone.get(zone_key)
            if (
                primitives.is_finite_float(air_c)
                and ref_temps
                and air_c >= max(ref_temps) + BUFFER_HARVEST_OVERHEAT_MARGIN_C
            ):
                continue
            safe.append(zone_key)
        return safe

    def is_harvest_ok(
        self,
        harvest_zones: Sequence[zones.ZoneKey],
        telemetry: ExecutionTelemetry,
        intent: ControlIntent,
        buffer_offsets: contracts.BufferSensorOffsets,
        flow_rates_l_min: Mapping[str, float] | None,
        monotonic_s: float,
        *,
        preopen_ready: bool = True,
        debounce: bool = False,
    ) -> bool:
        """True when 200 L buffer heat exceeds `T_floor_ref + 1.5 °C` within limits.

        Running only the 15 W EC pump after CV stop or alongside DHW drains
        residual buffer energy into safe open slabs without re-firing the
        compressor. The `+1.5 °C` margin prevents chilling the slab with lukewarm
        water; `BUFFER_HARVEST_MAX_S` (30 min) and `60 s` low-temp debounce avoid
        indefinite pumping or chatter on sensor noise.
        """
        if debounce and elapsed_at_least(
            monotonic_s, self._started_mono, BUFFER_HARVEST_MAX_S
        ):
            return False
        if not preopen_ready:
            return False
        if not (
            intent.buffer_harvesting_allowed
            and harvest_zones
            and primitives.is_finite_float(telemetry.t_buf_top_raw_c)
            and primitives.is_finite_float(buffer_offsets.buf_top_offset_c)
        ):
            return False
        floor_ref_c = compute_buffer_floor_ref_c(
            harvest_zones, telemetry, flow_rates_l_min
        )
        if floor_ref_c is None:
            return False

        cal_buf_top_c = float(telemetry.t_buf_top_raw_c) + float(
            buffer_offsets.buf_top_offset_c
        )
        if cal_buf_top_c > (floor_ref_c + BUFFER_HARVEST_MARGIN_C + TEMP_EPS_C):
            self._low_mono = None
            return True
        if not debounce:
            return False
        if self._low_mono is None:
            self._low_mono = monotonic_s
        return not elapsed_at_least(
            monotonic_s, self._low_mono, BUFFER_HARVEST_LOW_DEBOUNCE_S
        )
