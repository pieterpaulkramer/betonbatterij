"""Online 6-hour FIFO hindcast tracker and evaluation report JSON codec.

Owns the online 72-step (6-hour) open-loop FIFO hindcast tracker
(`LiveHindcastTracker`, `HindcastReseedStep`), canonical rollout horizon
constants (`HORIZON_6H_STEPS`, `HORIZON_AC_1H_STEPS`), and JSON-safe
serialization/deserialization for `ZoneEvaluationReport`
(`zone_eval_report_to_dict`, `zone_eval_report_from_dict`).

Does not own offline 14-day multi-regime evaluation
(`domain/calibration/evaluation.py`) or RingBuffer ETL
(`domain/calibration/preprocessing.py`).

Units: temperatures in °C, thermal powers in W, time in s (or 5-minute steps).
"""

from __future__ import annotations

import collections
import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from custom_components.betonbatterij import const

from .. import (
    contracts,
    primitives,
)
from . import zoh_kalman

HORIZON_6H_STEPS: int = 72  # 6.0 hours
HORIZON_AC_1H_STEPS: int = 12  # 1.0 hour


@dataclasses.dataclass(slots=True)
class _HindcastEntry:
    """In-flight open-loop hindcast trajectory entry in the FIFO queue."""

    age_steps: int
    t_air_c: float
    t_floor_c: float
    d_est_w: float


class HindcastReseedStep(NamedTuple):
    """Typed historical step for reseeding `LiveHindcastTracker`."""

    posterior_state: contracts.ThermalState
    exog: contracts.ExogenousStepInput
    q_fh_w: float = 0.0
    q_ac_w: float = 0.0
    dt_s: float = float(const.DT_STEP_S)


class LiveHindcastTracker:
    """FIFO tracker of in-flight 72-step (6-hour) open-loop predictions."""

    def __init__(self, horizon_steps: int = HORIZON_6H_STEPS) -> None:
        """Initializes the tracker with a target rollout horizon.

        Args:
            horizon_steps: Number of 5-minute ZOH steps to track (`72` = 6h).
        """
        self._horizon_steps: int = int(horizon_steps)
        self._queue: collections.deque[_HindcastEntry] = collections.deque()
        self._last_published_c: float | None = None
        self._warmup_remaining_min: int = self._horizon_steps * 5

    @property
    def horizon_steps(self) -> int:
        """Number of 5-minute steps in the hindcast horizon."""
        return self._horizon_steps

    def __len__(self) -> int:
        """Number of in-flight hindcast trajectories currently queued."""
        return len(self._queue)

    @property
    def last_published_c(self) -> float | None:
        """Most recently published 6h hindcast temperature rounded to 0.01 °C."""
        return self._last_published_c

    @property
    def warmup_remaining_min(self) -> int:
        """Minutes remaining before the oldest seed reaches `horizon_steps`."""
        return self._warmup_remaining_min

    def clear(self) -> None:
        """Clears the FIFO queue on cold start or outages exceeding 3 hours."""
        self._queue.clear()
        self._last_published_c = None
        self._warmup_remaining_min = self._horizon_steps * 5

    def step(
        self,
        posterior_state: contracts.ThermalState,
        params: contracts.ZoneParameters,
        exog_realized: contracts.ExogenousStepInput,
        q_fh_realized_w: float,
        q_ac_realized_w: float = 0.0,
        dt_s: float = 300.0,
    ) -> tuple[float | None, int]:
        """Advances queued states 1 ZOH step, pops at age 72, and seeds posterior."""
        for entry in self._queue:
            st_prev = contracts.ThermalState(
                t_air_c=entry.t_air_c,
                t_floor_c=entry.t_floor_c,
                d_est_w=entry.d_est_w,
            )
            st_next = zoh_kalman.propagate_open_loop_step(
                state=st_prev,
                params=params,
                exog=exog_realized,
                q_fh_w=q_fh_realized_w,
                q_ac_w=q_ac_realized_w,
                dt_s=dt_s,
            )
            entry.age_steps += 1
            entry.t_air_c = st_next.t_air_c
            entry.t_floor_c = st_next.t_floor_c
            entry.d_est_w = st_next.d_est_w

        published_c: float | None = None
        while self._queue and self._queue[0].age_steps >= self._horizon_steps:
            oldest = self._queue.popleft()
            if oldest.age_steps == self._horizon_steps or published_c is None:
                published_c = round(oldest.t_air_c, 2)

        self._queue.append(
            _HindcastEntry(
                age_steps=0,
                t_air_c=posterior_state.t_air_c,
                t_floor_c=posterior_state.t_floor_c,
                d_est_w=posterior_state.d_est_w,
            )
        )

        if published_c is not None:
            self._last_published_c = published_c
            self._warmup_remaining_min = 0
            return published_c, 0

        oldest_age = self._queue[0].age_steps if self._queue else 0
        rem_min = max(5, (self._horizon_steps - oldest_age) * 5)
        self._warmup_remaining_min = rem_min
        return None, rem_min

    def bridge_gap(
        self,
        dt_gap_s: float,
        params: contracts.ZoneParameters,
        exog_avg: contracts.ExogenousStepInput,
        q_fh_avg_w: float,
        q_ac_avg_w: float = 0.0,
    ) -> None:
        """Bridges a Home Assistant restart gap (`<= 3h`) via variable-`dt` ZOH."""
        if dt_gap_s <= 0.0:
            return
        if dt_gap_s > const.MAX_RESTART_BRIDGE_GAP_S:
            self.clear()
            return

        gap_steps = max(1, round(dt_gap_s / float(const.DT_STEP_S)))
        for entry in self._queue:
            st_prev = contracts.ThermalState(
                t_air_c=entry.t_air_c,
                t_floor_c=entry.t_floor_c,
                d_est_w=entry.d_est_w,
            )
            st_next = zoh_kalman.propagate_open_loop_step(
                state=st_prev,
                params=params,
                exog=exog_avg,
                q_fh_w=q_fh_avg_w,
                q_ac_w=q_ac_avg_w,
                dt_s=dt_gap_s,
            )
            entry.age_steps += gap_steps
            entry.t_air_c = st_next.t_air_c
            entry.t_floor_c = st_next.t_floor_c
            entry.d_est_w = st_next.d_est_w

        while self._queue and self._queue[0].age_steps >= self._horizon_steps:
            popped = self._queue.popleft()
            if popped.age_steps == self._horizon_steps:
                self._last_published_c = round(popped.t_air_c, 2)
                self._warmup_remaining_min = 0

        if self._queue and self._last_published_c is None:
            oldest_age = self._queue[0].age_steps
            self._warmup_remaining_min = max(5, (self._horizon_steps - oldest_age) * 5)

    def reseed_from_history(
        self,
        steps_data: Sequence[HindcastReseedStep],
        params: contracts.ZoneParameters,
    ) -> float | None:
        """Rebuilds the 72-step FIFO queue after a parameter update or rollback."""
        self.clear()
        if not steps_data:
            return None

        tail = steps_data[-(self._horizon_steps + 1) :]

        last_pub: float | None = None
        for item in tail:
            last_pub, _ = self.step(
                item.posterior_state,
                params,
                item.exog,
                float(item.q_fh_w),
                float(item.q_ac_w),
                float(item.dt_s),
            )

        return last_pub

    def to_dict(self) -> dict[str, Any]:
        """Serializes tracker state for Home Assistant Store persistence."""
        return {
            "horizon_steps": self._horizon_steps,
            "queue": [
                [it.age_steps, it.t_air_c, it.t_floor_c, it.d_est_w]
                for it in self._queue
            ],
            "last_published_c": self._last_published_c,
            "warmup_remaining_min": self._warmup_remaining_min,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LiveHindcastTracker:
        """Restores a `LiveHindcastTracker` from a persisted dictionary."""
        horizon = int(data.get("horizon_steps", HORIZON_6H_STEPS))
        tracker = cls(horizon_steps=horizon)
        for row in data.get("queue", ()):
            if len(row) >= 4:
                tracker._queue.append(
                    _HindcastEntry(
                        age_steps=int(row[0]),
                        t_air_c=float(row[1]),
                        t_floor_c=float(row[2]),
                        d_est_w=float(row[3]),
                    )
                )
        last_pub = data.get("last_published_c")
        tracker._last_published_c = float(last_pub) if last_pub is not None else None
        tracker._warmup_remaining_min = int(
            data.get(
                "warmup_remaining_min",
                horizon * 5 if not tracker._queue else 0,
            )
        )
        return tracker


def zone_eval_report_to_dict(
    report: contracts.ZoneEvaluationReport | None,
) -> dict[str, Any] | None:
    """Converts a `ZoneEvaluationReport` into a JSON-serializable dictionary."""
    if report is None:
        return None
    return {
        "zone": report.zone,
        "ts_evaluated_utc": report.ts_evaluated_utc,
        "overall_6h": dataclasses.asdict(report.overall_6h),
        "by_regime": {k: dataclasses.asdict(v) for k, v in report.by_regime.items()},
    }


def _regime_metrics_from_dict(
    raw: Mapping[str, Any],
    default_regime: str,
) -> contracts.RegimeHindcastMetrics:
    """Deserializes `RegimeHindcastMetrics` ignoring unknown keys safely."""
    regime_raw = raw.get("regime")
    regime = str(regime_raw) if regime_raw is not None else default_regime
    horizon_parsed = primitives.parse_finite_float(raw.get("horizon_steps"))
    horizon_steps = (
        int(horizon_parsed)
        if horizon_parsed is not None
        else (HORIZON_AC_1H_STEPS if regime == "airco_heating_1h" else HORIZON_6H_STEPS)
    )
    n_win_parsed = primitives.parse_finite_float(raw.get("n_windows"))
    n_windows = max(0, int(n_win_parsed)) if n_win_parsed is not None else 0
    return contracts.RegimeHindcastMetrics(
        regime=regime,
        horizon_steps=horizon_steps,
        n_windows=n_windows,
        rmse_end_c=primitives.parse_finite_float(raw.get("rmse_end_c")),
        rmse_path_c=primitives.parse_finite_float(raw.get("rmse_path_c")),
        mae_end_c=primitives.parse_finite_float(raw.get("mae_end_c")),
        bias_end_c=primitives.parse_finite_float(raw.get("bias_end_c")),
        j_eval_c=primitives.parse_finite_float(raw.get("j_eval_c")),
        prior_rmse_end_c=primitives.parse_finite_float(raw.get("prior_rmse_end_c")),
        skill_score_pct=primitives.parse_finite_float(raw.get("skill_score_pct")),
    )


def zone_eval_report_from_dict(
    data: Mapping[str, Any] | None,
) -> contracts.ZoneEvaluationReport | None:
    """Reconstructs a `ZoneEvaluationReport` from a dictionary safely."""
    if not isinstance(data, Mapping) or not data:
        return None
    overall_raw = data.get("overall_6h")
    if not isinstance(overall_raw, Mapping):
        return None
    overall = _regime_metrics_from_dict(overall_raw, "overall_6h")
    by_reg_raw = data.get("by_regime")
    by_reg: dict[str, contracts.RegimeHindcastMetrics] = {}
    if isinstance(by_reg_raw, Mapping):
        for k, v in by_reg_raw.items():
            if isinstance(v, Mapping):
                reg_key = str(k)
                by_reg[reg_key] = _regime_metrics_from_dict(v, reg_key)
    ts_parsed = primitives.parse_finite_float(data.get("ts_evaluated_utc"))
    ts_evaluated_utc = int(ts_parsed) if ts_parsed is not None else 0
    zone_val: contracts.ZoneId = "wk" if data.get("zone") == "wk" else "kantoor"
    return contracts.ZoneEvaluationReport(
        zone=zone_val,
        ts_evaluated_utc=ts_evaluated_utc,
        overall_6h=overall,
        by_regime=by_reg,
    )
