"""Multi-regime 14-day open-loop hindcast evaluation and live 6h FIFO tracker.

Owns deterministic 14-day multi-regime open-loop hindcast evaluation
(`evaluate_14d_hindcast`), reference object-level Kalman state reconstruction
(`reconstruct_kalman_states`), live 72-step (6-hour) open-loop FIFO hindcast
tracking (`LiveHindcastTracker`), and `ZoneEvaluationReport` dictionary
serialization (`zone_eval_report_to_dict`, `zone_eval_report_from_dict`).

Does not own RingBuffer ETL (`preprocessing.py`), unrolled calibration tapes
(`kalman_tape.py`), or CSV/JSON file export (`telemetry/telemetry_export.py`).

Units: temperatures in °C, thermal powers in W, errors/RMSE in °C, skill score
in %, time in s (or 5-minute steps).
"""

from __future__ import annotations

import collections
import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from custom_components.betonbatterij import const

from .. import (
    contracts,
    primitives,
    time_utils,
)
from ..physics import building
from . import (
    kalman_tape,
    preprocessing,
    priors,
    zoh_kalman,
)

# Evaluation horizon, spin-up, and stride constants.
SPINUP_48H_STEPS: int = 576  # 48h * 12 steps/h
EVAL_14D_STEPS: int = preprocessing.EVAL_14D_STEPS  # 4,032 steps
MAX_EVAL_SLICE_STEPS: int = SPINUP_48H_STEPS + EVAL_14D_STEPS  # 4,608 steps
HORIZON_6H_STEPS: int = preprocessing.HORIZON_6H_STEPS  # 6.0 hours
HORIZON_AC_1H_STEPS: int = 12  # 1.0 hour
MIN_CLEAN_6H_STEPS: int = 48  # >= 4.0 hours clean before mid-window truncation
STRIDE_6H_STEPS: int = 6  # 30 minutes
STRIDE_AC_1H_STEPS: int = 2  # 10 minutes
COOLING_TAIL_STEPS: int = preprocessing.COOLING_TAIL_STEPS  # 2.0 hours


def reconstruct_kalman_states(
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
    params: contracts.ZoneParameters,
    exog_list: Sequence[contracts.ExogenousStepInput] | None = None,
) -> tuple[
    list[contracts.ThermalState],
    list[float],
    list[float],
    zoh_kalman.ZoneKalmanEstimator,
]:
    """Runs a deterministic forward Kalman reconstruction pass under `params`.

    Args:
        hist: Preprocessed telemetry slice.
        zone: Zone identifier (`"wk"` or `"kantoor"`).
        params: Candidate `ZoneParameters` to evaluate.
        exog_list: Optional pre-built exogenous step inputs for `zone`.

    Returns:
        A tuple `(states, q_fh_series, q_ac_series, estimator)` containing the
        posterior `ThermalState` per step, realized `Q_fh` and `Q_ac` series,
        and the final `ZoneKalmanEstimator` instance.
    """
    n = hist.n_rows
    exogs = (
        exog_list
        if exog_list is not None
        else preprocessing.build_zone_exog_list(hist, zone)
    )
    est = zoh_kalman.ZoneKalmanEstimator(zone, params)
    if n == 0:
        return [], [], [], est

    valid_flag = const.FLAG_VALID_WK if zone == "wk" else const.FLAG_VALID_KT
    t_meas_arr = hist.t_air_wk_c if zone == "wk" else hist.t_air_kt_c

    states: list[contracts.ThermalState] = []
    q_fh_series: list[float] = [0.0] * n
    q_ac_series: list[float] = [0.0] * n

    q_ac_0 = preprocessing.step_q_ac_for_params(hist, zone, 0, params)
    q_fh_0 = hist.q_fh_wk_hyd_w[0] if zone == "wk" else hist.q_fh_kt_hyd_w[0]
    est.cold_start(
        t_air_c=t_meas_arr[0],
        exog=exogs[0],
        q_fh_w=q_fh_0,
        q_ac_w=q_ac_0,
        u_pump=hist.u_pump_sec[0],
        t_buf_top_c=hist.t_buf_top_c[0],
    )
    states.append(est.state)
    q_fh_series[0] = q_fh_0
    q_ac_series[0] = q_ac_0

    for k in range(1, n):
        fl_k = hist.flags[k]
        valid_k = bool(fl_k & valid_flag)
        aanwezig_k = bool(fl_k & const.FLAG_AANWEZIG)
        dt_k = hist.dt_s[k]

        q_fh_k = preprocessing.step_q_fh_for_params(
            hist, zone, k, est.state.t_floor_c, params
        )
        q_ac_k = preprocessing.step_q_ac_for_params(hist, zone, k, params)
        q_fh_series[k] = q_fh_k
        q_ac_series[k] = q_ac_k

        if dt_k > const.MAX_RESTART_BRIDGE_GAP_S:
            est.cold_start(
                t_air_c=t_meas_arr[k],
                exog=exogs[k],
                q_fh_w=q_fh_k,
                q_ac_w=q_ac_k,
                u_pump=hist.u_pump_sec[k],
                t_buf_top_c=hist.t_buf_top_c[k],
            )
            states.append(est.state)
            continue

        temp_changed = abs(t_meas_arr[k] - t_meas_arr[k - 1]) >= 1e-4
        hum_changed = valid_k and (not temp_changed) and (k % 6 == 0)
        t_surf = hist.t_surf_meas_wk_c[k] if zone == "wk" else None

        st = est.step(
            ts_utc=hist.ts_utc[k],
            dt_s=dt_k,
            exog=exogs[k],
            q_fh_w=q_fh_k,
            q_ac_w=q_ac_k,
            u_pump=hist.u_pump_sec[k],
            t_air_meas_c=t_meas_arr[k] if valid_k else None,
            temp_changed=temp_changed,
            hum_changed=hum_changed,
            sensor_stale=not valid_k,
            aanwezig=aanwezig_k,
            t_surf_meas_c=t_surf,
        )
        states.append(st)

    return states, q_fh_series, q_ac_series, est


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


def _empty_regime_metrics(
    regime: str,
    horizon_steps: int,
) -> contracts.RegimeHindcastMetrics:
    """Returns an empty `RegimeHindcastMetrics` record when `n_windows == 0`."""
    return contracts.RegimeHindcastMetrics(
        regime=regime,
        horizon_steps=horizon_steps,
        n_windows=0,
        rmse_end_c=None,
        rmse_path_c=None,
        mae_end_c=None,
        bias_end_c=None,
        j_eval_c=None,
        prior_rmse_end_c=None,
        skill_score_pct=None,
    )


def _compute_regime_metrics(
    regime: str,
    horizon_steps: int,
    eval_err_paths: Sequence[Sequence[float]],
    prior_err_paths: Sequence[Sequence[float]],
) -> contracts.RegimeHindcastMetrics:
    """Computes `RMSE_end`, `RMSE_path`, `MAE`, `Bias`, `J_eval`, and Skill."""
    w_cnt = len(eval_err_paths)
    if w_cnt == 0:
        return _empty_regime_metrics(regime, horizon_steps)

    sum_sq_end = 0.0
    sum_abs_end = 0.0
    sum_bias_end = 0.0
    sum_path_mse = 0.0
    sum_sq_prior_end = 0.0

    for e_eval, e_prior in zip(eval_err_paths, prior_err_paths, strict=True):
        lw = len(e_eval)
        end_err = e_eval[-1]
        prior_end_err = e_prior[-1]
        sum_sq_end += end_err * end_err
        sum_abs_end += abs(end_err)
        sum_bias_end += end_err
        sum_path_mse += sum(x * x for x in e_eval) / float(lw)
        sum_sq_prior_end += prior_end_err * prior_end_err

    rmse_end = math.sqrt(sum_sq_end / float(w_cnt))
    rmse_path = math.sqrt(sum_path_mse / float(w_cnt))
    mae_end = sum_abs_end / float(w_cnt)
    bias_end = sum_bias_end / float(w_cnt)
    j_eval = 0.65 * rmse_end + 0.35 * rmse_path
    prior_rmse_end = math.sqrt(sum_sq_prior_end / float(w_cnt))
    skill_score_pct = 100.0 * (1.0 - rmse_end / max(prior_rmse_end, 0.02))

    return contracts.RegimeHindcastMetrics(
        regime=regime,
        horizon_steps=horizon_steps,
        n_windows=w_cnt,
        rmse_end_c=rmse_end,
        rmse_path_c=rmse_path,
        mae_end_c=mae_end,
        bias_end_c=bias_end,
        j_eval_c=j_eval,
        prior_rmse_end_c=prior_rmse_end,
        skill_score_pct=skill_score_pct,
    )


def _is_valid_eval_start(
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
    k0: int,
    t_meas_arr: Sequence[float],
    d_act: Sequence[float],
    d_act_alt: Sequence[float] | None = None,
) -> bool:
    """Checks causal evaluation start-point validity at step `k0`."""
    valid_flag = const.FLAG_VALID_WK if zone == "wk" else const.FLAG_VALID_KT
    open_win_flag = const.FLAG_OPEN_WIN_WK if zone == "wk" else const.FLAG_OPEN_WIN_KT
    fl0 = hist.flags[k0]
    if not (fl0 & valid_flag) or hist.cooling_or_tail[k0]:
        return False
    if fl0 & open_win_flag:
        return False
    if k0 >= 3 and (t_meas_arr[k0] - t_meas_arr[k0 - 3]) / 0.25 < -0.8:
        return False
    if d_act_alt is not None:
        return abs(d_act[k0]) <= 200.0 or abs(d_act_alt[k0]) <= 200.0
    return abs(d_act[k0]) <= 200.0


def _truncate_on_unmodeled_event(
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
    k0: int,
    horizon_steps: int,
    d_act: Sequence[float],
    tau_d_s: float,
    t_meas_arr: Sequence[float],
    *,
    is_ac_window: bool = False,
    d_act_alt: Sequence[float] | None = None,
) -> int:
    """Returns clean causal rollout length `L_w <= horizon_steps`."""
    valid_flag = const.FLAG_VALID_WK if zone == "wk" else const.FLAG_VALID_KT
    open_win_flag = const.FLAG_OPEN_WIN_WK if zone == "wk" else const.FLAG_OPEN_WIN_KT
    d0 = d_act[k0]
    d0_alt = d_act_alt[k0] if d_act_alt is not None else 0.0

    for s in range(1, horizon_steps + 1):
        idx = k0 + s
        fl = hist.flags[idx]
        if (
            not (fl & valid_flag)
            or (fl & const.FLAG_GAP_BRIDGED)
            or hist.dt_s[idx] > 600.0
        ):
            return s - 1
        if hist.cooling_or_tail[idx]:
            return s - 1
        if fl & open_win_flag:
            return s - 1
        if idx >= 3 and (t_meas_arr[idx] - t_meas_arr[idx - 3]) / 0.25 < -0.8:
            return s - 1

        active_ac_step = (
            is_ac_window
            and round(hist.ac_mode_code[idx]) == int(const.AC_MODE_HEAT)
            and hist.p_el_ac_kt_w[idx] > 80.0
        )
        if not active_ac_step:
            decay = math.exp(-(s * float(const.DT_STEP_S)) / tau_d_s)
            jump_main = abs(d_act[idx] - d0 * decay) > 250.0
            if d_act_alt is None:
                if jump_main:
                    return s - 1
            elif jump_main and abs(d_act_alt[idx] - d0_alt * decay) > 250.0:
                return s - 1

    return horizon_steps


@dataclasses.dataclass(frozen=True, slots=True)
class _RolloutContext:
    """Bundled precomputed tapes, states, and ZOH matrices for hindcast loops."""

    hist_eval: preprocessing.PreprocessedHistory
    zone: contracts.ZoneId
    tape_eval: kalman_tape.PrecomputedZoneTape
    tape_prior: kalman_tape.PrecomputedZoneTape
    states_eval: Sequence[tuple[float, float, float]]
    states_prior: Sequence[tuple[float, float, float]]
    params_eval: contracts.ZoneParameters
    params_prior: contracts.ZoneParameters
    ad_eval: zoh_kalman.Mat3
    bd_eval: zoh_kalman.Mat3x7
    ad_prior: zoh_kalman.Mat3
    bd_prior: zoh_kalman.Mat3x7
    eval_khx_ratio: float
    eval_khx_act: float
    prior_khx_ratio: float
    prior_khx_act: float
    d_act: Sequence[float]
    d_act_alt: Sequence[float] | None
    t_meas: Sequence[float]
    i_sol_arr: Sequence[float]
    tau_d_s: float


def _collect_6h_regime_errors(
    ctx: _RolloutContext,
    spinup_steps: int,
    n_slice: int,
    reg_eval: dict[str, list[list[float]]],
    reg_prior: dict[str, list[list[float]]],
) -> tuple[list[list[float]], list[list[float]]]:
    """Runs 6h open-loop rollouts and populates per-regime error lists."""
    overall_eval: list[list[float]] = []
    overall_prior: list[list[float]] = []
    hist_eval = ctx.hist_eval
    zone = ctx.zone
    min_heat_wh = 3000.0 if zone == "wk" else 800.0
    max_k0_6h = n_slice - 1 - HORIZON_6H_STEPS

    for k0 in range(spinup_steps, max_k0_6h + 1, STRIDE_6H_STEPS):
        if not _is_valid_eval_start(
            hist_eval, zone, k0, ctx.t_meas, ctx.d_act, ctx.d_act_alt
        ):
            continue
        lw = _truncate_on_unmodeled_event(
            hist_eval,
            zone,
            k0,
            HORIZON_6H_STEPS,
            ctx.d_act,
            ctx.tau_d_s,
            ctx.t_meas,
            is_ac_window=False,
            d_act_alt=ctx.d_act_alt,
        )
        if lw < MIN_CLEAN_6H_STEPS:
            continue

        e_eval, q_fh_ol = kalman_tape.rollout_open_loop_window_fast(
            ctx.tape_eval,
            k0,
            lw,
            ctx.states_eval[k0],
            ctx.params_eval,
            ctx.ad_eval,
            ctx.bd_eval,
            ctx.eval_khx_ratio,
            ctx.eval_khx_act,
        )
        e_prior, _ = kalman_tape.rollout_open_loop_window_fast(
            ctx.tape_prior,
            k0,
            lw,
            ctx.states_prior[k0],
            ctx.params_prior,
            ctx.ad_prior,
            ctx.bd_prior,
            ctx.prior_khx_ratio,
            ctx.prior_khx_act,
        )
        overall_eval.append(e_eval)
        overall_prior.append(e_prior)

        hr0, min0 = time_utils.local_hour_minute(hist_eval.ts_utc[k0])
        mins_of_day = hr0 * 60 + min0
        e_fh_wh = sum(
            q_fh_ol[s - 1] * (hist_eval.dt_s[k0 + s] / 3600.0) for s in range(1, lw + 1)
        )
        sol_slice = [ctx.i_sol_arr[k0 + s] for s in range(1, lw + 1)]
        max_sol = max(sol_slice)
        mean_sol = sum(sol_slice) / float(lw)
        max_ac = max(hist_eval.p_el_ac_kt_w[k0 + s] for s in range(1, lw + 1))
        max_desk = max(hist_eval.p_desk_kt_w[k0 + s] for s in range(1, lw + 1))

        if (
            30 <= mins_of_day <= 120
            and e_fh_wh < 100.0
            and max_sol < 10.0
            and (zone != "kantoor" or (max_ac <= 25.0 and max_desk <= 30.0))
        ):
            reg_eval["night_cooling"].append(e_eval)
            reg_prior["night_cooling"].append(e_prior)

        if (
            e_fh_wh >= min_heat_wh
            and mean_sol < 150.0
            and (zone != "kantoor" or max_ac <= 25.0)
        ):
            reg_eval["heating_and_coast"].append(e_eval)
            reg_prior["heating_and_coast"].append(e_prior)

        if 570 <= mins_of_day <= 810 and (mean_sol >= 120.0 or max_sol >= 250.0):
            reg_eval["sunny_afternoon"].append(e_eval)
            reg_prior["sunny_afternoon"].append(e_prior)

    return overall_eval, overall_prior


def _collect_kt_1h_ac_errors(
    ctx: _RolloutContext,
    spinup_steps: int,
    n_slice: int,
    reg_eval: dict[str, list[list[float]]],
    reg_prior: dict[str, list[list[float]]],
) -> None:
    """Runs 1h split-AC heating rollouts for `kantoor` (`airco_heating_1h`)."""
    hist_eval = ctx.hist_eval
    max_k0_ac = n_slice - 1 - HORIZON_AC_1H_STEPS
    cand_k0_set: set[int] = set(range(spinup_steps, max_k0_ac + 1, STRIDE_AC_1H_STEPS))
    for k in range(spinup_steps, max_k0_ac + 1):
        if hist_eval.p_el_ac_kt_w[k] <= 80.0 and hist_eval.p_el_ac_kt_w[k + 1] > 80.0:
            cand_k0_set.add(k)

    for k0 in sorted(cand_k0_set):
        if not _is_valid_eval_start(
            hist_eval, ctx.zone, k0, ctx.t_meas, ctx.d_act, ctx.d_act_alt
        ):
            continue
        first_9_high = sum(
            1
            for s in range(1, 10)
            if round(hist_eval.ac_mode_code[k0 + s]) == int(const.AC_MODE_HEAT)
            and hist_eval.p_el_ac_kt_w[k0 + s] > 80.0
        )
        if first_9_high < 3:
            continue
        ac_wh_9 = sum(
            hist_eval.p_el_ac_kt_w[k0 + s] * (hist_eval.dt_s[k0 + s] / 3600.0)
            for s in range(1, 10)
            if round(hist_eval.ac_mode_code[k0 + s]) == int(const.AC_MODE_HEAT)
        )
        if ac_wh_9 < 40.0:
            continue
        lw_ac = _truncate_on_unmodeled_event(
            hist_eval,
            ctx.zone,
            k0,
            HORIZON_AC_1H_STEPS,
            ctx.d_act,
            ctx.tau_d_s,
            ctx.t_meas,
            is_ac_window=True,
            d_act_alt=ctx.d_act_alt,
        )
        if lw_ac < HORIZON_AC_1H_STEPS:
            continue

        e_eval_ac, q_fh_ac = kalman_tape.rollout_open_loop_window_fast(
            ctx.tape_eval,
            k0,
            HORIZON_AC_1H_STEPS,
            ctx.states_eval[k0],
            ctx.params_eval,
            ctx.ad_eval,
            ctx.bd_eval,
            ctx.eval_khx_ratio,
            ctx.eval_khx_act,
        )
        if max(q_fh_ac) >= 300.0:
            continue
        e_prior_ac, _ = kalman_tape.rollout_open_loop_window_fast(
            ctx.tape_prior,
            k0,
            HORIZON_AC_1H_STEPS,
            ctx.states_prior[k0],
            ctx.params_prior,
            ctx.ad_prior,
            ctx.bd_prior,
            ctx.prior_khx_ratio,
            ctx.prior_khx_act,
        )
        reg_eval["airco_heating_1h"].append(e_eval_ac)
        reg_prior["airco_heating_1h"].append(e_prior_ac)


def evaluate_14d_hindcast(  # noqa: PLR0913
    columns: Mapping[str, Sequence[float | int]],
    zone: contracts.ZoneId,
    params_eval: contracts.ZoneParameters,
    params_prior: contracts.ZoneParameters,
    flow_rates_l_min: Mapping[str, float] | None = None,
    k_hx_by_group: Mapping[str, float] | None = None,
    *,
    site_geometry: contracts.SiteGeometry = building.DEFAULT_SITE_GEOMETRY,
    buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    ref_d_pair: tuple[Sequence[float], Sequence[float] | None] | None = None,
    history_cache: preprocessing.HistoryCache | None = None,
    eval_steps: int = EVAL_14D_STEPS,
) -> contracts.ZoneEvaluationReport:
    """Evaluates 14-day (or custom tail) 6h & `kantoor` 1h AC open-loop hindcast.

    Runs dual parameter-consistent forward Kalman reconstructions under
    `params_eval` and `params_prior` over up to `48h` spin-up + `eval_steps`
    evaluation so comparisons against Day-1 priors suffer zero initial-state
    enthalpy jump.
    """
    ts_all = columns.get("ts_utc", ())
    n_total = len(ts_all)

    regime_names = (
        ("night_cooling", "heating_and_coast", "sunny_afternoon")
        if zone == "wk"
        else (
            "night_cooling",
            "heating_and_coast",
            "sunny_afternoon",
            "airco_heating_1h",
        )
    )

    if n_total < SPINUP_48H_STEPS:
        ts_eval = int(ts_all[-1]) if n_total > 0 else 0
        by_reg = {
            r: _empty_regime_metrics(
                r,
                HORIZON_AC_1H_STEPS if r == "airco_heating_1h" else HORIZON_6H_STEPS,
            )
            for r in regime_names
        }
        return contracts.ZoneEvaluationReport(
            zone=zone,
            ts_evaluated_utc=ts_eval,
            overall_6h=_empty_regime_metrics("overall_6h", HORIZON_6H_STEPS),
            by_regime=by_reg,
        )

    eff_eval_steps = max(HORIZON_6H_STEPS + 1, int(eval_steps))
    max_slice_steps = SPINUP_48H_STEPS + eff_eval_steps
    start_slice = max(0, n_total - max_slice_steps)
    n_slice = n_total - start_slice
    spinup_steps = (
        SPINUP_48H_STEPS
        if n_slice >= SPINUP_48H_STEPS + HORIZON_6H_STEPS
        else max(288, n_slice - 2 * HORIZON_6H_STEPS)
    )

    cache = (
        history_cache
        if history_cache is not None
        else preprocessing.HistoryCache(
            columns,
            flow_rates_l_min=flow_rates_l_min,
            site_geometry=site_geometry,
        )
    )
    k_hx_eval_map = dict(priors.DAY1_K_HX_BY_GROUP_W_K)
    if k_hx_by_group is not None:
        for group_name, val in k_hx_by_group.items():
            k_hx_eval_map[group_name] = float(val)
    k_hx_eval_map[zone] = params_eval.k_hx_w_k

    k_hx_prior_map = dict(priors.DAY1_K_HX_BY_GROUP_W_K)
    k_hx_prior_map[zone] = params_prior.k_hx_w_k

    hist_eval = cache.get(
        start_slice,
        n_total,
        k_hx_by_group=k_hx_eval_map,
        buffer_offsets=buffer_offsets,
    )
    hist_prior = cache.get(
        start_slice,
        n_total,
        k_hx_by_group=k_hx_prior_map,
        buffer_offsets=priors.DAY1_BUFFER_OFFSETS,
    )

    tape_eval = kalman_tape.get_zone_tape(hist_eval, zone)
    tape_prior = (
        tape_eval
        if hist_prior is hist_eval
        else kalman_tape.get_zone_tape(hist_prior, zone)
    )
    states_eval = kalman_tape.reconstruct_states_on_tape(tape_eval, params_eval)
    states_prior = kalman_tape.reconstruct_states_on_tape(tape_prior, params_prior)
    ad_eval, bd_eval, _, _, _ = zoh_kalman.discretize_ab_cached(params_eval, 300.0)
    ad_prior, bd_prior, _, _, _ = zoh_kalman.discretize_ab_cached(params_prior, 300.0)
    eval_khx_ratio, eval_khx_act = preprocessing.compute_khx_scaling(
        params_eval.k_hx_w_k, tape_eval.hyd_k_hx
    )
    prior_khx_ratio, prior_khx_act = preprocessing.compute_khx_scaling(
        params_prior.k_hx_w_k, tape_prior.hyd_k_hx
    )

    ref_main = ref_d_pair[0] if ref_d_pair is not None else None
    ref_alt = ref_d_pair[1] if ref_d_pair is not None else None
    d_act = (
        list(ref_main)
        if (ref_main is not None and len(ref_main) == n_slice)
        else [st[2] for st in states_eval]
    )
    d_act_alt = (
        list(ref_alt) if (ref_alt is not None and len(ref_alt) == n_slice) else None
    )
    ctx = _RolloutContext(
        hist_eval=hist_eval,
        zone=zone,
        tape_eval=tape_eval,
        tape_prior=tape_prior,
        states_eval=states_eval,
        states_prior=states_prior,
        params_eval=params_eval,
        params_prior=params_prior,
        ad_eval=ad_eval,
        bd_eval=bd_eval,
        ad_prior=ad_prior,
        bd_prior=bd_prior,
        eval_khx_ratio=eval_khx_ratio,
        eval_khx_act=eval_khx_act,
        prior_khx_ratio=prior_khx_ratio,
        prior_khx_act=prior_khx_act,
        d_act=d_act,
        d_act_alt=d_act_alt,
        t_meas=hist_eval.t_air_wk_c if zone == "wk" else hist_eval.t_air_kt_c,
        i_sol_arr=hist_eval.i_sol_wk_wm2 if zone == "wk" else hist_eval.i_sol_kt_wm2,
        tau_d_s=max(300.0, params_eval.tau_d_h * 3600.0),
    )

    reg_eval: dict[str, list[list[float]]] = {r: [] for r in regime_names}
    reg_prior: dict[str, list[list[float]]] = {r: [] for r in regime_names}
    overall_eval, overall_prior = _collect_6h_regime_errors(
        ctx, spinup_steps, n_slice, reg_eval, reg_prior
    )
    if zone == "kantoor":
        _collect_kt_1h_ac_errors(ctx, spinup_steps, n_slice, reg_eval, reg_prior)

    overall_metrics = _compute_regime_metrics(
        "overall_6h", HORIZON_6H_STEPS, overall_eval, overall_prior
    )
    by_regime_metrics = {
        r: _compute_regime_metrics(
            r,
            HORIZON_AC_1H_STEPS if r == "airco_heating_1h" else HORIZON_6H_STEPS,
            reg_eval[r],
            reg_prior[r],
        )
        for r in regime_names
    }

    return contracts.ZoneEvaluationReport(
        zone=zone,
        ts_evaluated_utc=int(hist_eval.ts_utc[-1]),
        overall_6h=overall_metrics,
        by_regime=by_regime_metrics,
    )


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
