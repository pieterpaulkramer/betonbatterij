"""Pure-Python Layer 3 universal hydraulic sequencer for wax valves and EC pump.

Enforces the secondary-circuit hydraulic invariants shared by CV heating, 200 L
buffer harvesting, and weekly summer exercise so the EC pump never deadheads
against closed wax valves:
- `228 s` wax-valve preopen (`VALVE_PREOPEN_S`) before enabling the EC pump
- `228 s` hot-swap overlap holding one safe already-open valve open when target
  zones switch while the pump is running (preferring `wk` if safe, else oldest
  preopened; never holding PVC-tripped `wk`)
- `5 s` / `10 s` pump-stop coast-down drain with short follow-up retries before
  closing departing valves

Pure Python (`"requirements": []`), zero `homeassistant.*`, `numpy`, `scipy`,
`domain/planner/`, or `domain/twin/` imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from .. import primitives, zones
from ..control_contracts import ExecutionTelemetry, SecondaryActivity
from ..physics import building
from .hp_guards import elapsed_at_least

VALVE_PREOPEN_S: Final[float] = building.WAX_VALVE_OPEN_TIME_S
PUMP_STOP_DRAIN_S: Final[float] = 5.0
PUMP_STOP_DRAIN_MAX_WAIT_S: Final[float] = 10.0
PUMP_STOP_DRAIN_RETRY_S: Final[float] = 2.0

SecondaryMode = Literal["cv", "harvest", "exercise", "idle"]

_ACTIVE_ACTIVITY_BY_MODE: Final[Mapping[str, SecondaryActivity]] = MappingProxyType(
    {
        "cv": SecondaryActivity.CV_FLOW,
        "harvest": SecondaryActivity.BUFFER_HARVEST,
        "exercise": SecondaryActivity.SUMMER_EXERCISE,
    }
)


def _drain_follow_up_s(now_mono: float, drain_start_mono: float) -> float:
    """Computes follow-up delay during pump-stop drain (`2.0 s` retry >= 5 s)."""
    elapsed_s = now_mono - drain_start_mono
    if elapsed_at_least(now_mono, drain_start_mono, PUMP_STOP_DRAIN_S):
        return min(
            PUMP_STOP_DRAIN_RETRY_S, max(0.0, PUMP_STOP_DRAIN_MAX_WAIT_S - elapsed_s)
        )
    return max(0.5, PUMP_STOP_DRAIN_S - elapsed_s)


@dataclass(frozen=True, slots=True)
class HydraulicStepOutcome:
    """Immutable Layer 3 hydraulic reconciliation outcome for one tick."""

    activity: SecondaryActivity
    ec_pump_cmd: bool | None = None
    valve_cmds: Mapping[zones.ZoneKey, bool] = primitives.EMPTY_MAPPING
    follow_up_s: float | None = None


class HydraulicSequencer:
    """Single-owner Layer 3 sequencer for wax-valve preopen, overlap, and drain."""

    __slots__ = ("_drain_started_mono", "_valve_opened_mono")

    def __init__(self) -> None:
        self._valve_opened_mono: dict[zones.ZoneKey, float] = {}
        self._drain_started_mono: float | None = None

    def seed_open_valves(
        self,
        open_zones: Sequence[zones.ZoneKey],
        monotonic_s: float,
        *,
        preopened: bool,
    ) -> None:
        """Seeds open-valve monotonic anchors after persistence restoration."""
        anchor = monotonic_s - VALVE_PREOPEN_S if preopened else monotonic_s
        self._valve_opened_mono = dict.fromkeys(open_zones, anchor)

    def sync_open_valves(
        self,
        open_online_zones: Sequence[zones.ZoneKey],
        monotonic_s: float,
    ) -> None:
        """Synchronizes open-valve timestamps against live online telemetry."""
        open_set = frozenset(open_online_zones)
        for z in list(self._valve_opened_mono):
            if z not in open_set:
                del self._valve_opened_mono[z]
        for z in open_online_zones:
            self._valve_opened_mono.setdefault(z, monotonic_s)

    def clear_drain(self) -> None:
        """Clears any active pump-stop drain timer (e.g. cooling passthrough)."""
        self._drain_started_mono = None

    def is_preopen_ready(
        self, zone_keys: Sequence[zones.ZoneKey], monotonic_s: float
    ) -> bool:
        """True when at least one valve in `zone_keys` has been open >= 228 s."""
        return any(
            elapsed_at_least(
                monotonic_s, self._valve_opened_mono.get(z), VALVE_PREOPEN_S
            )
            for z in zone_keys
        )

    def all_open_for(
        self,
        zone_keys: Sequence[zones.ZoneKey],
        monotonic_s: float,
        min_open_s: float,
    ) -> bool:
        """True when non-empty `zone_keys` are all open >= `min_open_s`."""
        return bool(zone_keys) and all(
            elapsed_at_least(monotonic_s, self._valve_opened_mono.get(z), min_open_s)
            for z in zone_keys
        )

    def reconcile(
        self,
        *,
        mode: SecondaryMode,
        desired_valves: Sequence[zones.ZoneKey],
        want_pump: bool,
        open_online_zones: Sequence[zones.ZoneKey],
        telemetry: ExecutionTelemetry,
        pvc_overtemp_trip: bool,
        monotonic_s: float,
    ) -> HydraulicStepOutcome:
        """Enforces 228 s preopen, hot-swap overlap, and 5 s / 10 s drain."""
        if want_pump and mode not in _ACTIVE_ACTIVITY_BY_MODE:
            raise ValueError(f"Cannot request pump while secondary mode is {mode!r}")

        desired_set = frozenset(desired_valves)
        close_zones = tuple(z for z in open_online_zones if z not in desired_set)
        desired_ready = self.is_preopen_ready(desired_valves, monotonic_s)
        pump_is_on = telemetry.ec_pump_on is True

        # Desired flow ready: cancel any active drain and drive pump immediately.
        if want_pump and desired_ready:
            self._drain_started_mono = None
            return self._build_outcome(
                activity=_ACTIVE_ACTIVITY_BY_MODE[mode],
                telemetry=telemetry,
                monotonic_s=monotonic_s,
                pump=True,
                open_zones=desired_valves,
                close_zones=close_zones,
            )

        # Hot-swap overlap while pump is running (only with a safe >= 228 s valve).
        if (
            want_pump
            and pump_is_on
            and self._drain_started_mono is None
            and (
                held_zone := self._select_overlap_valve(
                    open_online_zones,
                    monotonic_s=monotonic_s,
                    pvc_overtemp_trip=pvc_overtemp_trip,
                )
            )
            is not None
        ):
            return self._build_outcome(
                activity=_ACTIVE_ACTIVITY_BY_MODE[mode],
                telemetry=telemetry,
                monotonic_s=monotonic_s,
                pump=True,
                open_zones=desired_valves,
                close_zones=tuple(z for z in close_zones if z is not held_zone),
            )

        # Pump on (or draining) with no safe hot-swap path: 5 s / 10 s drain.
        if self._drain_started_mono is not None or (
            pump_is_on and bool(open_online_zones)
        ):
            drain_follow_up_s = self._step_drain(telemetry, monotonic_s)
            if drain_follow_up_s is not None:
                return self._build_outcome(
                    activity=SecondaryActivity.DRAINING,
                    telemetry=telemetry,
                    monotonic_s=monotonic_s,
                    pump=False,
                    follow_up_s=drain_follow_up_s,
                )

        # Pump is off (or drain completed / no valves open): apply desired valve diff.
        stopped_activity = (
            SecondaryActivity.SUMMER_EXERCISE
            if mode == "exercise"
            else (
                SecondaryActivity.PREOPENING
                if desired_valves
                else SecondaryActivity.IDLE
            )
        )
        return self._build_outcome(
            activity=stopped_activity,
            telemetry=telemetry,
            monotonic_s=monotonic_s,
            pump=False,
            open_zones=desired_valves,
            close_zones=close_zones,
        )

    def _select_overlap_valve(
        self,
        open_online_zones: Sequence[zones.ZoneKey],
        *,
        monotonic_s: float,
        pvc_overtemp_trip: bool,
    ) -> zones.ZoneKey | None:
        """Selects a safe `>= 228 s` preopened valve to hold during hot-swap."""
        if not open_online_zones:
            return None
        if (
            not pvc_overtemp_trip
            and zones.ZoneKey.WK in open_online_zones
            and self.is_preopen_ready((zones.ZoneKey.WK,), monotonic_s)
        ):
            return zones.ZoneKey.WK
        preopened = [
            z
            for z in open_online_zones
            if not (pvc_overtemp_trip and z is zones.ZoneKey.WK)
            and self.is_preopen_ready((z,), monotonic_s)
        ]
        if not preopened:
            return None
        return min(preopened, key=lambda z: self._valve_opened_mono.get(z, monotonic_s))

    def _step_drain(
        self, telemetry: ExecutionTelemetry, monotonic_s: float
    ) -> float | None:
        """Advances pump-stop drain; returns follow-up delay or `None` when done."""
        if self._drain_started_mono is None:
            self._drain_started_mono = monotonic_s
        start = self._drain_started_mono
        if elapsed_at_least(monotonic_s, start, PUMP_STOP_DRAIN_S) and (
            telemetry.ec_pump_on is False
            or elapsed_at_least(monotonic_s, start, PUMP_STOP_DRAIN_MAX_WAIT_S)
        ):
            self._drain_started_mono = None
            return None
        return _drain_follow_up_s(monotonic_s, start)

    def _build_outcome(
        self,
        *,
        activity: SecondaryActivity,
        telemetry: ExecutionTelemetry,
        monotonic_s: float,
        pump: bool,
        open_zones: Sequence[zones.ZoneKey] = (),
        close_zones: Sequence[zones.ZoneKey] = (),
        follow_up_s: float | None = None,
    ) -> HydraulicStepOutcome:
        valve_cmds: dict[zones.ZoneKey, bool] = {}
        for zone_list, desired_open in ((open_zones, True), (close_zones, False)):
            for z in zone_list:
                if z.manifold_node_id in telemetry.offline_manifolds:
                    continue
                if bool(telemetry.valve_open_by_zone.get(z, False)) is not desired_open:
                    valve_cmds[z] = desired_open
                if desired_open:
                    self._valve_opened_mono.setdefault(z, monotonic_s)
                else:
                    self._valve_opened_mono.pop(z, None)

        ec_pump_cmd = pump if telemetry.ec_pump_on is not pump else None
        return HydraulicStepOutcome(
            activity=activity,
            ec_pump_cmd=ec_pump_cmd,
            valve_cmds=(
                MappingProxyType(valve_cmds) if valve_cmds else primitives.EMPTY_MAPPING
            ),
            follow_up_s=follow_up_s,
        )
