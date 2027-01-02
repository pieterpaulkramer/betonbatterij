"""Lock-free batch calibration, 48h replay, and 14d evaluation orchestration.

Owns the pure-Python batch pipelines extracted from `DigitalTwinEngine`:
- 48-hour Kalman + hindcast replay (`compute_48h_replay`,
  `replay_48h_from_columns`),
- 3-phase lock-free batch calibration (`CalibrationRunResult`,
  `compute_calibration_plan`, `run_calibration`), and
- 14-day multi-regime evaluation (`compute_14d_evaluation_reports`,
  `refresh_14d_evaluation`).

Zero private-attribute access on `DigitalTwinEngine`; interacts solely through
its public capture/apply methods and immutable context/plan dataclasses.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from custom_components.betonbatterij import const

from .. import contracts
from ..physics import cop
from ..twin import (
    engine as twin_engine,
)
from ..twin import (
    hydraulics,
    live_hindcast,
    priors,
)
from . import (
    buffer_calibration,
    cop_calibration,
    evaluation,
    kalman_tape,
    preprocessing,
    zone_calibration,
)
from . import (
    episode_bank as episode_bank_mod,
)

_ZONE_IDS: tuple[contracts.ZoneId, contracts.ZoneId] = ("wk", "kantoor")


@dataclasses.dataclass(frozen=True, slots=True)
class CalibrationRunResult:
    """Output of `compute_calibration_plan` including off-loop episode bank."""

    plan: twin_engine.CalibrationPlan
    episode_bank: episode_bank_mod.SeasonalEpisodeBank | None = None
    episode_bank_dict: dict[str, Any] | None = None


def _sync_khx_for_zones(
    k_hx_by_group: Mapping[str, float],
    params_wk: contracts.ZoneParameters,
    params_kt: contracts.ZoneParameters,
) -> dict[str, float]:
    """Returns a full group `K_hx` map synced with `params_wk` and `params_kt`."""
    khx = dict(priors.DAY1_K_HX_BY_GROUP_W_K)
    for g_name, val in k_hx_by_group.items():
        khx[g_name] = float(val)
    khx["wk"] = params_wk.k_hx_w_k
    khx["kantoor"] = params_kt.k_hx_w_k
    return khx


def _evaluate_both_zones_14d(
    columns: Mapping[str, Sequence[float | int]],
    params_wk: contracts.ZoneParameters,
    params_kt: contracts.ZoneParameters,
    flow_rates_l_min: Mapping[str, float],
    k_hx_by_group: Mapping[str, float],
    *,
    site_geometry: contracts.SiteGeometry,
    buffer_offsets: contracts.BufferSensorOffsets,
    history_cache: kalman_tape.HistoryCache | None = None,
) -> tuple[contracts.ZoneEvaluationReport, contracts.ZoneEvaluationReport]:
    """Computes 14d `ZoneEvaluationReport`s for `wk` and `kantoor` purely."""
    cache = (
        history_cache
        if history_cache is not None
        else kalman_tape.HistoryCache(
            columns,
            flow_rates_l_min=flow_rates_l_min,
            site_geometry=site_geometry,
        )
    )
    khx_eval = _sync_khx_for_zones(k_hx_by_group, params_wk, params_kt)
    eval_wk = evaluation.evaluate_14d_hindcast(
        columns,
        "wk",
        params_wk,
        priors.DAY1_PRIORS_WK,
        flow_rates_l_min=flow_rates_l_min,
        k_hx_by_group=khx_eval,
        site_geometry=site_geometry,
        buffer_offsets=buffer_offsets,
        history_cache=cache,
    )
    eval_kt = evaluation.evaluate_14d_hindcast(
        columns,
        "kantoor",
        params_kt,
        priors.DAY1_PRIORS_KT,
        flow_rates_l_min=flow_rates_l_min,
        k_hx_by_group=khx_eval,
        site_geometry=site_geometry,
        buffer_offsets=buffer_offsets,
        history_cache=cache,
    )
    return eval_wk, eval_kt


def _fit_cop_with_mode(
    columns: Mapping[str, Sequence[float | int]],
    current_cop: contracts.CopParameters,
    mode: Literal["manual", "auto_weekly"],
    lat_deg: float,
    lon_deg: float,
    eval_columns: Mapping[str, Sequence[float | int]] | None,
) -> tuple[contracts.CopParameters, dict[str, Any]]:
    """Fits `CopParameters` and applies `0.80 / 0.20` damping in `auto_weekly`."""
    fitted_cop, diag_raw = cop_calibration.fit_cop_parameters(
        columns=columns,
        current_params=current_cop,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        eval_columns=eval_columns,
    )
    diag = dict(diag_raw)

    if mode == "auto_weekly" and fitted_cop != current_cop:
        bnds = priors.COP_PARAM_BOUNDS
        final_cop = contracts.CopParameters(
            eta_carnot_cv=min(
                bnds["eta_carnot_cv"].upper,
                max(
                    bnds["eta_carnot_cv"].lower,
                    0.80 * current_cop.eta_carnot_cv + 0.20 * fitted_cop.eta_carnot_cv,
                ),
            ),
            beta_defrost=min(
                bnds["beta_defrost"].upper,
                max(
                    bnds["beta_defrost"].lower,
                    0.80 * current_cop.beta_defrost + 0.20 * fitted_cop.beta_defrost,
                ),
            ),
            eta_carnot_dhw=min(
                bnds["eta_carnot_dhw"].upper,
                max(
                    bnds["eta_carnot_dhw"].lower,
                    0.80 * current_cop.eta_carnot_dhw
                    + 0.20 * fitted_cop.eta_carnot_dhw,
                ),
            ),
            delta_p_wp_bias_w=min(
                bnds["delta_p_wp_bias_w"].upper,
                max(
                    bnds["delta_p_wp_bias_w"].lower,
                    0.80 * current_cop.delta_p_wp_bias_w
                    + 0.20 * fitted_cop.delta_p_wp_bias_w,
                ),
            ),
        )
    else:
        final_cop = fitted_cop

    diag["sample_20hz_corr_el_w"] = round(
        cop.corrected_wp_electrical_power_w(
            final_cop, 600.0, 20.0, internal_heater_on=False
        ),
        1,
    )
    diag["cop_cv_7c_27c"] = round(cop.predict_cop_cv(final_cop, 7.0, 27.0, 80.0), 3)
    diag["cop_dhw_7c_42_50c"] = round(
        cop.predict_cop_dhw(final_cop, 7.0, 42.0, 50.0, 80.0), 3
    )
    return final_cop, diag


def _damp_buffer_offsets(
    buf_offsets_in: contracts.BufferSensorOffsets,
    raw_buf_offsets: contracts.BufferSensorOffsets,
    mode: Literal["manual", "auto_weekly"],
) -> contracts.BufferSensorOffsets:
    """Applies `0.80 / 0.20` damping to buffer sensor offsets in `auto_weekly`."""
    if mode != "auto_weekly" or raw_buf_offsets == buf_offsets_in:
        return raw_buf_offsets
    return contracts.BufferSensorOffsets(
        buf_top_offset_c=min(
            priors.BUF_SENSOR_OFFSET_MAX_C,
            max(
                priors.BUF_SENSOR_OFFSET_MIN_C,
                0.80 * buf_offsets_in.buf_top_offset_c
                + 0.20 * raw_buf_offsets.buf_top_offset_c,
            ),
        ),
        buf_bot_offset_c=min(
            priors.BUF_SENSOR_OFFSET_MAX_C,
            max(
                priors.BUF_SENSOR_OFFSET_MIN_C,
                0.80 * buf_offsets_in.buf_bot_offset_c
                + 0.20 * raw_buf_offsets.buf_bot_offset_c,
            ),
        ),
    )


def _damp_k_hx(
    k_hx_in: Mapping[str, float],
    raw_khx: Mapping[str, float],
    mode: Literal["manual", "auto_weekly"],
) -> dict[str, float]:
    """Applies `0.80 / 0.20` damping to group `K_hx` in `auto_weekly`."""
    if mode != "auto_weekly":
        return dict(raw_khx)
    return {
        g: 0.80 * k_hx_in.get(g, priors.DAY1_K_HX_BY_GROUP_W_K[g])
        + 0.20 * raw_khx.get(g, priors.DAY1_K_HX_BY_GROUP_W_K[g])
        for g in const.ALL_HYDRAULIC_GROUPS
    }


def _next_k_hx_after_calibration(
    k_hx_in: Mapping[str, float],
    cand_khx: Mapping[str, float],
    out_wk: contracts.CalibrationZoneOutcome,
    out_kt: contracts.CalibrationZoneOutcome,
) -> dict[str, float]:
    """Builds the post-calibration group `K_hx` map respecting zone vetoes."""
    next_khx = dict(k_hx_in)
    if out_wk.accepted:
        next_khx["wk"] = out_wk.params_applied.k_hx_w_k
        next_khx["gang"] = cand_khx.get("gang", next_khx["gang"])
    if out_kt.accepted:
        next_khx["kantoor"] = out_kt.params_applied.k_hx_w_k
    return next_khx


def _resolve_post_calibration_eval_14d(
    cache: kalman_tape.HistoryCache,
    train_end: int,
    *,
    out_wk: contracts.CalibrationZoneOutcome,
    out_kt: contracts.CalibrationZoneOutcome,
    next_params_wk: contracts.ZoneParameters,
    next_params_kt: contracts.ZoneParameters,
    cand_khx: Mapping[str, float],
    next_khx: Mapping[str, float],
    cand_buf_offsets: contracts.BufferSensorOffsets,
    next_buf_offsets: contracts.BufferSensorOffsets,
) -> tuple[contracts.ZoneEvaluationReport, contracts.ZoneEvaluationReport]:
    """Reuses qualifying holdout reports or evaluates 14d hindcasts via `cache`."""
    can_reuse_14d = (
        cache.n_total >= evaluation.SPINUP_48H_STEPS
        and (cache.n_total - train_end) == evaluation.EVAL_14D_STEPS
        and next_khx == cand_khx
        and next_buf_offsets == cand_buf_offsets
    )
    reuse_wk = (
        can_reuse_14d
        and out_wk.accepted
        and out_wk.params_applied == out_wk.params_candidate
    )
    reuse_kt = (
        can_reuse_14d
        and out_kt.accepted
        and out_kt.params_applied == out_kt.params_candidate
    )
    if reuse_wk and reuse_kt:
        return out_wk.holdout_after, out_kt.holdout_after

    khx_eval = _sync_khx_for_zones(next_khx, next_params_wk, next_params_kt)
    eval_wk = (
        out_wk.holdout_after
        if reuse_wk
        else evaluation.evaluate_14d_hindcast(
            cache.columns,
            "wk",
            next_params_wk,
            priors.DAY1_PRIORS_WK,
            flow_rates_l_min=cache.flow_rates_l_min,
            k_hx_by_group=khx_eval,
            site_geometry=cache.site_geometry,
            buffer_offsets=next_buf_offsets,
            history_cache=cache,
        )
    )
    eval_kt = (
        out_kt.holdout_after
        if reuse_kt
        else evaluation.evaluate_14d_hindcast(
            cache.columns,
            "kantoor",
            next_params_kt,
            priors.DAY1_PRIORS_KT,
            flow_rates_l_min=cache.flow_rates_l_min,
            k_hx_by_group=khx_eval,
            site_geometry=cache.site_geometry,
            buffer_offsets=next_buf_offsets,
            history_cache=cache,
        )
    )
    return eval_wk, eval_kt


def compute_48h_replay(
    columns: Mapping[str, Sequence[float | int]],
    context: twin_engine.CalibrationContext,
) -> twin_engine.Replay48hResult | None:
    """Computes a pure 48h (`576`-step) Kalman + Hindcast replay off-loop."""
    ts_seq = columns.get("ts_utc", ())
    n_total = len(ts_seq)
    if n_total == 0:
        return None

    start_idx = max(0, n_total - evaluation.SPINUP_48H_STEPS)
    sub_cols = preprocessing.slice_columns(columns, start_idx, n_total)
    flow_rates = dict(context.flow_rates_l_min)
    k_hx_by_group = _sync_khx_for_zones(
        context.k_hx_by_group_w_k,
        context.params_wk,
        context.params_kantoor,
    )
    geom = context.site_geometry
    hist = preprocessing.preprocess_history_columns(
        sub_cols,
        flow_rates_l_min=flow_rates,
        k_hx_by_group=k_hx_by_group,
        eta_ac_ref=context.params_kantoor.eta_ac,
        lat_deg=geom.latitude_deg,
        lon_deg=geom.longitude_deg,
        buffer_offsets=context.buffer_offsets,
        pv_geometry=geom.pv_geometry,
    )
    hyd_model = hydraulics.HydraulicModel(
        flow_rates_l_min=flow_rates,
        k_hx_by_group_w_k=k_hx_by_group,
        buffer_offsets=context.buffer_offsets,
        t_floor_proxy_c=hist.final_t_floor_proxy_c,
        proxy_initialized=hist.final_proxy_initialized,
        gamma_cal=float(hist.final_gamma_cal),
    )

    params_by_zone: dict[contracts.ZoneId, contracts.ZoneParameters] = {
        "wk": context.params_wk,
        "kantoor": context.params_kantoor,
    }
    tail_start = max(0, hist.n_rows - (live_hindcast.HORIZON_6H_STEPS + 1))
    zone_results: dict[contracts.ZoneId, twin_engine.ZoneReplayResult] = {}
    for zone in _ZONE_IDS:
        params = params_by_zone[zone]
        exog_list = preprocessing.build_zone_exog_list(hist, zone)
        states, q_fh_arr, q_ac_arr, est = evaluation.reconstruct_kalman_states(
            hist, zone, params, exog_list
        )
        hindcast = live_hindcast.LiveHindcastTracker(
            horizon_steps=live_hindcast.HORIZON_6H_STEPS
        )
        steps = [
            live_hindcast.HindcastReseedStep(
                posterior_state=states[k],
                exog=exog_list[k],
                q_fh_w=q_fh_arr[k],
                q_ac_w=q_ac_arr[k] if zone == "kantoor" else 0.0,
                dt_s=hist.dt_s[k],
            )
            for k in range(tail_start, hist.n_rows)
        ]
        hindcast.reseed_from_history(steps, params)
        valid_flag = const.FLAG_VALID_WK if zone == "wk" else const.FLAG_VALID_KT
        t_air_arr = hist.t_air_wk_c if zone == "wk" else hist.t_air_kt_c
        zone_results[zone] = twin_engine.ZoneReplayResult(
            estimator=est,
            hindcast=hindcast,
            last_q_fh_w=q_fh_arr[-1] if q_fh_arr else 0.0,
            last_t_air_meas_c=(
                t_air_arr[-1] if (hist.flags[-1] & valid_flag) else None
            ),
        )

    return twin_engine.Replay48hResult(
        k_hx_by_group_w_k=k_hx_by_group,
        hydraulics_model=hyd_model,
        zone_results=zone_results,
        last_ts_utc=int(hist.ts_utc[-1]),
    )


def replay_48h_from_columns(
    engine: twin_engine.DigitalTwinEngine,
    columns: Mapping[str, Sequence[float | int]],
) -> None:
    """Runs 48h (`576`-step) Kalman + Hindcast replay after parameter updates."""
    if not columns.get("ts_utc"):
        return
    context = engine.capture_calibration_context()
    engine.apply_48h_replay(compute_48h_replay(columns, context))


def compute_calibration_plan(
    columns: Mapping[str, Sequence[float | int]],
    context: twin_engine.CalibrationContext,
    mode: Literal["manual", "auto_weekly"],
    *,
    episode_bank: episode_bank_mod.SeasonalEpisodeBank | None = None,
    inhibit_reason: str | None = None,
) -> CalibrationRunResult:
    """Computes a lock-free `CalibrationPlan` and updated episode bank."""
    ts_seq = columns.get("ts_utc", ())
    n_total = len(ts_seq)
    if n_total == 0:
        return CalibrationRunResult(
            plan=twin_engine.CalibrationPlan(
                param_epoch=context.param_epoch,
                accepted_any=False,
                accepted_wk=False,
                accepted_kantoor=False,
                empty=True,
                reason="Empty telemetry history.",
                new_cop=context.cop_params,
                next_buffer_offsets=context.buffer_offsets,
            ),
            episode_bank=None,
            episode_bank_dict=None,
        )

    ts_now = int(ts_seq[-1])
    geom = context.site_geometry
    flow_rates = dict(context.flow_rates_l_min)
    k_hx_in = dict(context.k_hx_by_group_w_k)
    buf_in = context.buffer_offsets
    cache = kalman_tape.HistoryCache(
        columns,
        flow_rates_l_min=flow_rates,
        site_geometry=geom,
    )

    if mode == "auto_weekly":
        gate_ok, gate_reason = zone_calibration.check_seasonal_calibration_gate(
            columns,
            lat_deg=geom.latitude_deg,
            lon_deg=geom.longitude_deg,
            inhibit_reason=inhibit_reason,
        )
        if not gate_ok:
            eval_wk_blk, eval_kt_blk = _evaluate_both_zones_14d(
                columns,
                context.params_wk,
                context.params_kantoor,
                flow_rates,
                k_hx_in,
                site_geometry=geom,
                buffer_offsets=buf_in,
                history_cache=cache,
            )
            return CalibrationRunResult(
                plan=twin_engine.CalibrationPlan(
                    param_epoch=context.param_epoch,
                    accepted_any=False,
                    accepted_wk=False,
                    accepted_kantoor=False,
                    blocked_by_seasonal_gate=True,
                    reason=gate_reason,
                    eval_wk=eval_wk_blk,
                    eval_kantoor=eval_kt_blk,
                ),
                episode_bank=None,
                episode_bank_dict=None,
            )

    pre_snap = (
        dataclasses.replace(
            context.pre_snap,
            ts_utc=ts_now,
            reason=f"{mode}_calibration",
        )
        if context.pre_snap is not None
        else None
    )
    local_bank = (
        episode_bank.clone()
        if episode_bank is not None
        else episode_bank_mod.SeasonalEpisodeBank()
    )

    is_lts_all = cache.is_lts_row
    train_end = preprocessing.compute_train_holdout_split(
        columns, is_lts_row=is_lts_all
    )
    has_split = n_total >= 4 * const.STEPS_PER_DAY and train_end < n_total
    train_slice = cache.get_slice(0, train_end) if has_split else columns
    is_lts_train: Sequence[bool] = is_lts_all[:train_end] if has_split else is_lts_all

    raw_buf_offsets = buffer_calibration.calibrate_buffer_sensor_offsets(
        train_slice,
        current_offsets=buf_in,
        is_lts_row=is_lts_train,
    )
    cand_buf_offsets = _damp_buffer_offsets(buf_in, raw_buf_offsets, mode)

    if has_split:
        local_bank.update_from_columns(
            train_slice,
            flow_rates_l_min=flow_rates,
            k_hx_by_group=k_hx_in,
            site_geometry=geom,
            buffer_offsets=cand_buf_offsets,
            history_cache=cache,
        )

    raw_khx = zone_calibration.calibrate_k_hx_robust(
        train_slice,
        flow_rates,
        k_hx_in,
        site_geometry=geom,
        buffer_offsets=cand_buf_offsets,
        history_cache=cache,
    )
    cand_khx = _damp_k_hx(k_hx_in, raw_khx, mode)
    baseline = zone_calibration.CalibrationBaseline(
        old_k_hx_by_group=k_hx_in,
        old_buffer_offsets=buf_in,
        khx_already_damped=(mode == "auto_weekly"),
    )

    out_wk = zone_calibration.calibrate_zone(
        columns,
        "wk",
        context.params_wk,
        mode=mode,
        episode_bank=local_bank,
        flow_rates_l_min=flow_rates,
        k_hx_by_group=cand_khx,
        site_geometry=geom,
        buffer_offsets=cand_buf_offsets,
        baseline=baseline,
        history_cache=cache,
    )
    out_kt = zone_calibration.calibrate_zone(
        columns,
        "kantoor",
        context.params_kantoor,
        mode=mode,
        episode_bank=local_bank,
        flow_rates_l_min=flow_rates,
        k_hx_by_group=cand_khx,
        site_geometry=geom,
        buffer_offsets=cand_buf_offsets,
        baseline=baseline,
        history_cache=cache,
    )

    n_non_lts_train = sum(
        1 for idx in range(min(train_end, len(is_lts_all))) if not is_lts_all[idx]
    )
    cop_cols = train_slice if n_non_lts_train >= 4 * const.STEPS_PER_DAY else columns
    new_cop, cop_diag = _fit_cop_with_mode(
        cop_cols,
        context.cop_params,
        mode,
        lat_deg=geom.latitude_deg,
        lon_deg=geom.longitude_deg,
        eval_columns=columns,
    )

    zones_accepted = out_wk.accepted or out_kt.accepted
    cop_changed = new_cop != context.cop_params
    accepted_any = zones_accepted or cop_changed
    next_buf_offsets = cand_buf_offsets if zones_accepted else buf_in
    next_params_wk = out_wk.params_applied if out_wk.accepted else context.params_wk
    next_params_kt = (
        out_kt.params_applied if out_kt.accepted else context.params_kantoor
    )
    next_khx = _next_k_hx_after_calibration(k_hx_in, cand_khx, out_wk, out_kt)

    eval_wk, eval_kt = _resolve_post_calibration_eval_14d(
        cache,
        train_end,
        out_wk=out_wk,
        out_kt=out_kt,
        next_params_wk=next_params_wk,
        next_params_kt=next_params_kt,
        cand_khx=cand_khx,
        next_khx=next_khx,
        cand_buf_offsets=cand_buf_offsets,
        next_buf_offsets=next_buf_offsets,
    )

    buf_offsets_changed = next_buf_offsets != buf_in
    hist_entry = {
        "ts_utc": ts_now,
        "event": f"calibration_{mode}",
        "mode": mode,
        "accepted_wk": out_wk.accepted,
        "reason_wk": out_wk.reason,
        "holdout_j_wk_before": out_wk.holdout_before.overall_6h.j_eval_c,
        "holdout_j_wk_after": out_wk.holdout_after.overall_6h.j_eval_c,
        "accepted_kantoor": out_kt.accepted,
        "reason_kantoor": out_kt.reason,
        "holdout_j_kantoor_before": out_kt.holdout_before.overall_6h.j_eval_c,
        "holdout_j_kantoor_after": out_kt.holdout_after.overall_6h.j_eval_c,
        "cop_updated": cop_changed,
        "buffer_offsets_updated": buf_offsets_changed,
        "buffer_offsets": next_buf_offsets.to_dict(),
    }

    replay_48h: twin_engine.Replay48hResult | None = None
    if accepted_any:
        post_accept_context = twin_engine.CalibrationContext(
            param_epoch=context.param_epoch,
            params_wk=next_params_wk,
            params_kantoor=next_params_kt,
            flow_rates_l_min=flow_rates,
            k_hx_by_group_w_k=next_khx,
            buffer_offsets=next_buf_offsets,
            cop_params=new_cop,
            site_geometry=geom,
        )
        replay_48h = compute_48h_replay(columns, post_accept_context)

    episode_bank_dict = local_bank.to_dict()
    plan = twin_engine.CalibrationPlan(
        param_epoch=context.param_epoch,
        accepted_any=accepted_any,
        accepted_wk=out_wk.accepted,
        accepted_kantoor=out_kt.accepted,
        cop_changed=cop_changed,
        pre_snap=pre_snap,
        outcome_wk=out_wk,
        outcome_kantoor=out_kt,
        new_cop=new_cop,
        cop_diagnostics=cop_diag,
        next_k_hx=next_khx,
        next_buffer_offsets=next_buf_offsets,
        eval_wk=eval_wk,
        eval_kantoor=eval_kt,
        history_entry=hist_entry,
        replay_48h=replay_48h,
    )
    return CalibrationRunResult(
        plan=plan,
        episode_bank=local_bank,
        episode_bank_dict=episode_bank_dict,
    )


def run_calibration(
    engine: twin_engine.DigitalTwinEngine,
    columns: Mapping[str, Sequence[float | int]],
    mode: Literal["manual", "auto_weekly"],
    *,
    episode_bank: episode_bank_mod.SeasonalEpisodeBank | None = None,
    inhibit_reason: str | None = None,
) -> dict[str, Any]:
    """Runs synchronous 3-phase batch calibration (`ctx -> plan -> apply`)."""
    ctx = engine.capture_calibration_context()
    run_result = compute_calibration_plan(
        columns,
        ctx,
        mode=mode,
        episode_bank=episode_bank,
        inhibit_reason=inhibit_reason,
    )
    outcome = engine.apply_calibration_plan(run_result.plan, columns)
    return {**outcome, "episode_bank": run_result.episode_bank}


def compute_14d_evaluation_reports(
    columns: Mapping[str, Sequence[float | int]],
    context: twin_engine.CalibrationContext,
) -> tuple[contracts.ZoneEvaluationReport, contracts.ZoneEvaluationReport]:
    """Computes 14d `ZoneEvaluationReport`s for `wk` and `kantoor` purely."""
    return _evaluate_both_zones_14d(
        columns,
        context.params_wk,
        context.params_kantoor,
        context.flow_rates_l_min,
        context.k_hx_by_group_w_k,
        site_geometry=context.site_geometry,
        buffer_offsets=context.buffer_offsets,
    )


def refresh_14d_evaluation(
    engine: twin_engine.DigitalTwinEngine,
    columns: Mapping[str, Sequence[float | int]],
) -> dict[contracts.ZoneId, contracts.ZoneEvaluationReport]:
    """Re-evaluates 14-day multi-regime open-loop hindcast for `wk` & `kantoor`."""
    context = engine.capture_calibration_context()
    rep_wk, rep_kt = compute_14d_evaluation_reports(columns, context)
    engine.apply_14d_evaluation_reports(rep_wk, rep_kt)
    return {
        "wk": rep_wk,
        "kantoor": rep_kt,
    }
