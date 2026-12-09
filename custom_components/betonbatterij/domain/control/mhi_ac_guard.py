"""Pure-Python MHI attic split-AC echo-tracker, IR-override & defrost guard.

Single owner of MHI defrost veto (`OFFICE_AC_DEFROST`), restart-safe IR-remote
override detection until local `23:00`, case-normalized `fan_mode` comparison,
and clean post-override reacquisition. Pure Python (`"requirements": []`) with
zero `homeassistant.*`, `numpy`, `scipy`, `zoh_kalman`, `hydraulics`, or
`domain/twin/engine.py` imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

from .. import time_utils
from ..control_contracts import (
    ExecutionTelemetry,
    FanModeLiteral,
    MhiAcCommand,
    OfficeAcIntent,
    ReasonCode,
)

MHI_ECHO_GRACE_S: float = 15.0
MHI_TEMP_TOLERANCE_C: float = 0.25
_OFFLINE_MODES: frozenset[str] = frozenset({"unavailable", "unknown"})


@dataclass(frozen=True, slots=True)
class MhiAcStepResult:
    """Immutable output of one 1-minute MHI split-AC guard step."""

    command: MhiAcCommand | None
    desired: MhiAcCommand | None
    override_active: bool
    override_until_utc: int | None
    reason: ReasonCode | None = None


@dataclass(frozen=True, slots=True)
class _MhiRollbackSnapshot:
    """Per-tick echo-tracker state snapshot for service-call failure rollback."""

    last_sent_cmd: MhiAcCommand | None
    sent_mono: float | None
    observed_mode: str | None
    reacquire_pending: bool


def _normalize_label(raw: str | None) -> str | None:
    if raw is None:
        return None
    normalized = raw.strip().lower()
    return normalized if normalized else None


def _temps_close(actual: float | None, expected: float | None) -> bool:
    if expected is None:
        return True
    return (
        actual is not None
        and math.isfinite(actual)
        and abs(actual - expected) <= MHI_TEMP_TOLERANCE_C
    )


def _live_as_command(
    hvac_mode: str | None,
    target_temp_c: float | None,
    fan_mode: str | None,
) -> MhiAcCommand | None:
    if hvac_mode == "off":
        return MhiAcCommand(hvac_mode="off")
    if hvac_mode == "heat":
        if fan_mode in ("quiet", "low", "medium"):
            valid_fan_mode: FanModeLiteral | None = cast(FanModeLiteral, fan_mode)
        else:
            valid_fan_mode = None
        if target_temp_c is not None and math.isfinite(target_temp_c):
            valid_target_temp_c: float | None = target_temp_c
        else:
            valid_target_temp_c = None
        return MhiAcCommand(
            hvac_mode="heat",
            target_temp_c=valid_target_temp_c,
            fan_mode=valid_fan_mode,
        )
    return None


class MhiAcGuard:
    """Stateful MHI attic split-AC echo tracker, IR-override & defrost guard."""

    def __init__(self, *, tz_name: str = time_utils.DEFAULT_TZ_NAME) -> None:
        self._tz_name: str = tz_name
        self._last_sent_cmd: MhiAcCommand | None = None
        self._sent_mono: float | None = None
        self._observed_mode: str | None = None
        self._reacquire_pending: bool = False
        self._override_until_utc: int | None = None
        self._rollback_snapshot: _MhiRollbackSnapshot | None = None

    @property
    def override_until_utc(self) -> int | None:
        """Active IR/manual override expiry UTC epoch [s], or `None`."""
        return self._override_until_utc

    @property
    def last_sent_cmd(self) -> MhiAcCommand | None:
        """Most recently sent (or adopted) MHI split-AC command, or `None`."""
        return self._last_sent_cmd

    def is_override_active(self, now_utc: int) -> bool:
        """Returns True when an MHI IR/manual override is active at `now_utc`."""
        return (
            self._override_until_utc is not None and now_utc < self._override_until_utc
        )

    def restore_override(
        self,
        override_until_utc: int | None,
        last_sent_cmd: MhiAcCommand | None = None,
    ) -> None:
        """Restores persisted MHI override expiry and last command after restart."""
        self._override_until_utc = override_until_utc
        self._last_sent_cmd = last_sent_cmd
        if last_sent_cmd is not None:
            self._observed_mode = last_sent_cmd.hvac_mode
        else:
            self._observed_mode = None
        self._sent_mono = None
        self._reacquire_pending = False
        self._rollback_snapshot = None

    def clear_override(self) -> None:
        """Explicitly releases an active MHI override without self-relatching.

        Sets `_reacquire_pending=True` because live AC telemetry still reflects
        the user's IR setting right after release (at 23:00 or UI reset); the
        flag suppresses override re-detection until BB issues a clean command
        or observes `"off"` / matching state.
        """
        self._override_until_utc = None
        self._last_sent_cmd = None
        self._sent_mono = None
        self._observed_mode = None
        self._reacquire_pending = True
        self._rollback_snapshot = None

    def rollback_failed_command(self) -> None:
        """Restores echo-tracker state when an HA AC service call fails."""
        snapshot = self._rollback_snapshot
        if snapshot is None:
            return
        self._last_sent_cmd = snapshot.last_sent_cmd
        self._sent_mono = snapshot.sent_mono
        self._observed_mode = snapshot.observed_mode
        self._reacquire_pending = snapshot.reacquire_pending
        self._rollback_snapshot = None

    def _hold(
        self,
        now_utc: int,
        desired: MhiAcCommand | None,
        reason: ReasonCode | None = None,
    ) -> MhiAcStepResult:
        override_active = self.is_override_active(now_utc)
        if reason is not None:
            effective_reason: ReasonCode | None = reason
        elif override_active:
            effective_reason = ReasonCode.OFFICE_OVERRIDE
        else:
            effective_reason = None
        override_until_utc = self._override_until_utc if override_active else None
        return MhiAcStepResult(
            command=None,
            desired=desired,
            override_active=override_active,
            override_until_utc=override_until_utc,
            reason=effective_reason,
        )

    def step(
        self,
        ac_intent: OfficeAcIntent,
        telemetry: ExecutionTelemetry,
        now_utc: int,
        monotonic_s: float,
        *,
        clear_override: bool = False,
    ) -> MhiAcStepResult:
        """Evaluates MHI defrost veto, IR-override detection, and delta command."""
        self._rollback_snapshot = None
        live_hvac_mode = _normalize_label(telemetry.ac_hvac_mode)
        live_target_temp_c = telemetry.ac_target_temp_c
        live_fan_mode = _normalize_label(telemetry.ac_fan_mode)
        live_command = _live_as_command(
            live_hvac_mode, live_target_temp_c, live_fan_mode
        )

        if telemetry.ac_defrosting:
            return self._hold(
                now_utc,
                live_command,
                ReasonCode.OFFICE_AC_DEFROST,
            )
        if live_hvac_mode is None or live_hvac_mode in _OFFLINE_MODES:
            return self._hold(now_utc, None)

        if clear_override or (
            self._override_until_utc is not None and now_utc >= self._override_until_utc
        ):
            self.clear_override()
        elif self._override_until_utc is not None:
            return self._hold(
                now_utc,
                live_command,
                ReasonCode.OFFICE_OVERRIDE,
            )

        if self._reacquire_pending and live_hvac_mode == "off":
            self._reacquire_pending = False

        # 15 s echo-grace: the ESPHome/MQTT MHI bridge takes several seconds to
        # echo back written mode/temp/fan changes; suppress IR-override triggers
        # and duplicate re-sends during this window so BB never trips on itself.
        in_echo_grace = (
            self._sent_mono is not None
            and (monotonic_s - self._sent_mono) <= MHI_ECHO_GRACE_S + 1e-9
        )
        if not self._reacquire_pending and self._detect_ir_override(
            live_hvac_mode,
            live_target_temp_c,
            live_fan_mode,
            in_echo_grace=in_echo_grace,
        ):
            self._override_until_utc = time_utils.compute_next_2300_local_utc(
                now_utc, self._tz_name
            )
            return self._hold(
                now_utc,
                live_command,
                ReasonCode.OFFICE_OVERRIDE,
            )

        self._observed_mode = live_hvac_mode
        return self._build_command(
            ac_intent,
            live_hvac_mode,
            live_target_temp_c,
            live_fan_mode,
            live_command,
            monotonic_s,
            in_echo_grace=in_echo_grace,
            clear_override=clear_override,
        )

    def _detect_ir_override(
        self,
        live_hvac_mode: str,
        live_target_temp_c: float | None,
        live_fan_mode: str | None,
        *,
        in_echo_grace: bool,
    ) -> bool:
        """Detects external IR/UI changes without false post-restart triggers."""
        last_command = self._last_sent_cmd
        if last_command is None:
            return (
                self._observed_mode is not None
                and live_hvac_mode != self._observed_mode
            )
        if in_echo_grace:
            return False
        if live_hvac_mode != last_command.hvac_mode:
            return True
        if last_command.hvac_mode != "heat":
            return False
        expected_fan_mode = _normalize_label(last_command.fan_mode)
        temp_mismatch = (
            live_target_temp_c is not None
            and math.isfinite(live_target_temp_c)
            and not _temps_close(live_target_temp_c, last_command.target_temp_c)
        )
        fan_mismatch = (
            expected_fan_mode is not None
            and live_fan_mode is not None
            and live_fan_mode not in _OFFLINE_MODES
            and live_fan_mode != expected_fan_mode
        )
        return temp_mismatch or fan_mismatch

    def _build_command(
        self,
        ac_intent: OfficeAcIntent,
        live_hvac_mode: str,
        live_target_temp_c: float | None,
        live_fan_mode: str | None,
        live_command: MhiAcCommand | None,
        monotonic_s: float,
        *,
        in_echo_grace: bool,
        clear_override: bool = False,
    ) -> MhiAcStepResult:
        if (
            self._reacquire_pending
            and (ac_intent.send_command or clear_override)
            and ac_intent.hvac_mode == "off"
            and live_hvac_mode != "off"
        ):
            off_command = MhiAcCommand(hvac_mode="off")
            self._snapshot_for_rollback()
            self._record_sent(off_command, monotonic_s)
            return MhiAcStepResult(
                command=off_command,
                desired=off_command,
                override_active=False,
                override_until_utc=None,
            )

        if not ac_intent.send_command:
            self._reacquire_pending = False
            return MhiAcStepResult(
                command=None,
                desired=live_command,
                override_active=False,
                override_until_utc=None,
            )

        desired_hvac_mode: Literal["off", "heat"] = ac_intent.hvac_mode
        if desired_hvac_mode == "heat":
            desired_target_temp_c: float | None = ac_intent.target_temp_c
            desired_fan_mode: FanModeLiteral | None = ac_intent.fan_mode
            desired_swing_mode: str | None = ac_intent.swing_mode
        else:
            desired_target_temp_c = None
            desired_fan_mode = None
            desired_swing_mode = None

        desired_command = MhiAcCommand(
            hvac_mode=desired_hvac_mode,
            target_temp_c=desired_target_temp_c,
            fan_mode=desired_fan_mode,
            swing_mode=desired_swing_mode,
        )

        normalized_desired_fan = _normalize_label(desired_fan_mode)
        last_command = self._last_sent_cmd
        if (
            in_echo_grace
            and last_command is not None
            and last_command.hvac_mode == desired_hvac_mode
            and (
                desired_hvac_mode == "off"
                or (
                    _temps_close(last_command.target_temp_c, desired_target_temp_c)
                    and (
                        normalized_desired_fan is None
                        or _normalize_label(last_command.fan_mode)
                        == normalized_desired_fan
                    )
                )
            )
        ):
            return MhiAcStepResult(
                command=None,
                desired=desired_command,
                override_active=False,
                override_until_utc=None,
            )

        if desired_hvac_mode == "off":
            differs_from_live = live_hvac_mode != "off"
        else:
            differs_from_live = (
                live_hvac_mode != "heat"
                or not _temps_close(live_target_temp_c, desired_target_temp_c)
                or (
                    normalized_desired_fan is not None
                    and live_fan_mode != normalized_desired_fan
                )
            )

        if not differs_from_live:
            if self._reacquire_pending or self._last_sent_cmd is None:
                # `sent_mono=None` silently adopts live AC state without
                # starting a fake 15 s echo-grace window.
                self._record_sent(desired_command, None)
            return MhiAcStepResult(
                command=None,
                desired=desired_command,
                override_active=False,
                override_until_utc=None,
            )

        self._snapshot_for_rollback()
        self._record_sent(desired_command, monotonic_s)
        return MhiAcStepResult(
            command=desired_command,
            desired=desired_command,
            override_active=False,
            override_until_utc=None,
        )

    def _snapshot_for_rollback(self) -> None:
        self._rollback_snapshot = _MhiRollbackSnapshot(
            last_sent_cmd=self._last_sent_cmd,
            sent_mono=self._sent_mono,
            observed_mode=self._observed_mode,
            reacquire_pending=self._reacquire_pending,
        )

    def _record_sent(
        self,
        command: MhiAcCommand,
        sent_mono: float | None,
    ) -> None:
        self._last_sent_cmd = command
        self._sent_mono = sent_mono
        self._observed_mode = command.hvac_mode
        self._reacquire_pending = False
