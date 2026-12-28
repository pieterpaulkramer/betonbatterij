"""DigitalTwinEngine facade for Home Assistant (`runtime`) and planners.

Owns the stateful pure-Python Digital Twin orchestration:
- Real-time 5-minute online estimation (`process_5m_window`) and 48-hour
  post-calibration replay (`replay_48h_from_columns`),
- Lock-free 3-phase batch calibration (`capture_calibration_context`, static
  `compute_calibration_plan`, `apply_calibration_plan`), 8-deep rollback stack,
  and Day-1 reset,
- Read-only `ThermalTwinProtocol` query, rollout, preheat, coasting, COP, and
  horizon stepper API for planner/control consumers, and
- Complete JSON-safe state serialization for `betonbatterij.state`.

Does not own Home Assistant entities, recorder/backfill queries, or disk
storage (`runtime/`). Zero `homeassistant.*`, `numpy`, or `scipy` imports.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import types
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from custom_components.betonbatterij import const

from .. import (
    contracts,
    primitives,
)
from ..physics import (
    building,
    solar_weather,
)
from . import (
    cop_model,
    evaluation,
    hydraulics,
    preprocessing,
    priors,
    zoh_kalman,
    zone_calibration,
)
from . import (
    episode_bank as episode_bank_mod,
)

SNAPSHOT_STACK_MAX_DEPTH: int = 8
MAX_CALIBRATION_HISTORY: int = 32
_ZONE_IDS: tuple[contracts.ZoneId, contracts.ZoneId] = ("wk", "kantoor")


def _day1_priors_for_zone(zone: contracts.ZoneId) -> contracts.ZoneParameters:
    """Returns Day-1 prior `ZoneParameters` for `zone`."""
    return priors.DAY1_PRIORS_WK if zone == "wk" else priors.DAY1_PRIORS_KT


def _sync_fixed_zone_params(
    zone: contracts.ZoneId,
    params: contracts.ZoneParameters,
) -> contracts.ZoneParameters:
    """Clamps non-fitted structural constants to current Day-1 priors."""
    day1 = _day1_priors_for_zone(zone)
    return dataclasses.replace(
        params,
        c_air_wh_k=day1.c_air_wh_k,
        h_up_w_k=day1.h_up_w_k,
        h_down_w_k=day1.h_down_w_k,
        alpha_sol=day1.alpha_sol,
        tau_d_h=day1.tau_d_h,
    )


def _scaled_day1_k_hx_by_group(
    flow_rates_l_min: Mapping[str, float],
) -> dict[str, float]:
    """Returns Day-1 `K_hx` [W/K] scaled to `flow_rates_l_min` via eps-NTU."""
    return {
        g: max(
            1.0,
            hydraulics.scale_k_hx_eps_ntu(
                priors.DAY1_K_HX_BY_GROUP_W_K[g],
                const.DEFAULT_FLOW_RATES_L_MIN[g],
                max(
                    0.05,
                    float(flow_rates_l_min.get(g, const.DEFAULT_FLOW_RATES_L_MIN[g])),
                ),
            ),
        )
        for g in const.ALL_HYDRAULIC_GROUPS
    }


def _parse_finite_float_map(raw: object) -> dict[str, float] | None:
    if not isinstance(raw, Mapping):
        return None
    return {str(k): float(v) for k, v in raw.items() if primitives.is_finite_float(v)}


def _parse_nested_float_map(raw: object) -> dict[str, dict[str, float]] | None:
    if not isinstance(raw, Mapping):
        return None
    return {
        str(k): {
            str(m): float(val)
            for m, val in row.items()
            if primitives.is_finite_float(val)
        }
        for k, row in raw.items()
        if isinstance(row, Mapping)
    }


def _parse_str_list(raw: object) -> list[str] | None:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return None
    return [str(x) for x in raw]


@dataclasses.dataclass(slots=True)
class ZoneRuntime:
    """Consolidated mutable runtime state for one thermal zone (`wk` or `kantoor`)."""

    zone: contracts.ZoneId
    params: contracts.ZoneParameters
    estimator: zoh_kalman.ZoneKalmanEstimator
    hindcast: evaluation.LiveHindcastTracker
    eval_report: contracts.ZoneEvaluationReport | None = None
    last_q_fh_w: float = 0.0
    last_t_air_meas_c: float | None = None
    posterior_std: dict[str, float] = dataclasses.field(default_factory=dict)
    corr: dict[str, dict[str, float]] = dataclasses.field(default_factory=dict)
    collinear: list[str] = dataclasses.field(default_factory=list)
    bound_warnings: list[str] = dataclasses.field(default_factory=list)
    cached_snapshot: contracts.ZoneSnapshot | None = None

    def set_params(self, params: contracts.ZoneParameters) -> None:
        """Updates active parameters on both runtime and Kalman estimator."""
        self.params = params
        self.estimator.params = params
        self.cached_snapshot = None

    def reset_fit_diagnostics(self) -> None:
        """Clears Fisher uncertainties and calibration warning lists."""
        self.posterior_std = {}
        self.corr = {}
        self.collinear = []
        self.bound_warnings = []

    def apply_outcome_diagnostics(
        self, outcome: contracts.CalibrationZoneOutcome
    ) -> None:
        """Records Fisher uncertainties and warnings from an accepted calibration."""
        self.posterior_std = dict(outcome.posterior_std)
        self.corr = {k: dict(row) for k, row in outcome.correlation_matrix.items()}
        self.collinear = list(outcome.collinearity_warnings)
        self.bound_warnings = list(outcome.bound_warnings)

    def copy_fit_diagnostics(self) -> dict[str, Any]:
        """Returns a defensive copy of latest fit uncertainty diagnostics."""
        return {
            "posterior_std": dict(self.posterior_std),
            "correlation_matrix": {k: dict(row) for k, row in self.corr.items()},
            "collinearity_warnings": list(self.collinear),
            "bound_warnings": list(self.bound_warnings),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class ZoneParameterSnapshot:
    """Immutable per-zone parameter and fit-diagnostics snapshot for rollback."""

    params: contracts.ZoneParameters
    posterior_std: Mapping[str, float] = dataclasses.field(default_factory=dict)
    corr: Mapping[str, Mapping[str, float]] = dataclasses.field(default_factory=dict)
    collinear: tuple[str, ...] = ()
    bound_warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "posterior_std",
            types.MappingProxyType(
                {str(k): float(v) for k, v in self.posterior_std.items()}
            ),
        )
        object.__setattr__(
            self,
            "corr",
            types.MappingProxyType(
                {
                    str(k): types.MappingProxyType(
                        {str(m): float(val) for m, val in row.items()}
                    )
                    for k, row in self.corr.items()
                }
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class ParameterSnapshot:
    """Immutable parameter snapshot stored on the 8-deep rollback stack."""

    ts_utc: int
    reason: str
    k_hx_by_group_w_k: Mapping[str, float]
    buffer_offsets: contracts.BufferSensorOffsets
    cop_params: contracts.CopParameters
    wk: ZoneParameterSnapshot
    kantoor: ZoneParameterSnapshot

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "k_hx_by_group_w_k",
            types.MappingProxyType(
                {str(k): float(v) for k, v in self.k_hx_by_group_w_k.items()}
            ),
        )

    def zone(self, zone: contracts.ZoneId) -> ZoneParameterSnapshot:
        """Returns the immutable zone snapshot for `'wk'` or `'kantoor'`."""
        return self.wk if zone == "wk" else self.kantoor

    def to_dict(self) -> dict[str, Any]:
        """Serializes snapshot into the legacy flat `betonbatterij.state` format."""
        snap: dict[str, Any] = {
            "ts_utc": int(self.ts_utc),
            "reason": self.reason,
            "k_hx_by_group_w_k": dict(self.k_hx_by_group_w_k),
            "buffer_offsets": self.buffer_offsets.to_dict(),
            "cop_params": self.cop_params.to_dict(),
        }
        for zone in _ZONE_IDS:
            z_snap = self.zone(zone)
            snap[f"params_{zone}"] = z_snap.params.to_dict()
            snap[f"posterior_std_{zone}"] = dict(z_snap.posterior_std)
            snap[f"corr_{zone}"] = {k: dict(v) for k, v in z_snap.corr.items()}
            snap[f"collinear_{zone}"] = list(z_snap.collinear)
            snap[f"bound_warnings_{zone}"] = list(z_snap.bound_warnings)
        return snap

    @classmethod
    def from_dict(
        cls,
        snap: Mapping[str, object],
        *,
        default_flow_rates_l_min: Mapping[str, float] | None = None,
    ) -> ParameterSnapshot:
        """Deserializes a persisted snapshot mapping, normalizing fixed priors."""
        flows = (
            default_flow_rates_l_min
            if default_flow_rates_l_min is not None
            else const.DEFAULT_FLOW_RATES_L_MIN
        )
        k_hx_map = _scaled_day1_k_hx_by_group(flows)
        khx_parsed = _parse_finite_float_map(snap.get("k_hx_by_group_w_k"))
        if khx_parsed is not None:
            k_hx_map.update(khx_parsed)

        zone_snaps: dict[contracts.ZoneId, ZoneParameterSnapshot] = {}
        for zone in _ZONE_IDS:
            raw_params = snap.get(f"params_{zone}")
            params = _sync_fixed_zone_params(
                zone,
                contracts.ZoneParameters.from_dict(
                    raw_params if isinstance(raw_params, Mapping) else None,
                    defaults=_day1_priors_for_zone(zone),
                ),
            )
            k_hx_map[zone] = params.k_hx_w_k
            zone_snaps[zone] = ZoneParameterSnapshot(
                params=params,
                posterior_std=(
                    _parse_finite_float_map(snap.get(f"posterior_std_{zone}")) or {}
                ),
                corr=_parse_nested_float_map(snap.get(f"corr_{zone}")) or {},
                collinear=tuple(_parse_str_list(snap.get(f"collinear_{zone}")) or ()),
                bound_warnings=tuple(
                    _parse_str_list(snap.get(f"bound_warnings_{zone}")) or ()
                ),
            )

        ts_raw = snap.get("ts_utc")
        ts_utc = int(ts_raw) if primitives.is_finite_float(ts_raw) else 0
        raw_reason = snap.get("reason")
        reason = str(raw_reason) if raw_reason is not None else ""
        raw_buf = snap.get("buffer_offsets")
        raw_cop = snap.get("cop_params")
        return cls(
            ts_utc=ts_utc,
            reason=reason,
            k_hx_by_group_w_k=k_hx_map,
            buffer_offsets=contracts.BufferSensorOffsets.from_dict(
                raw_buf if isinstance(raw_buf, Mapping) else None,
                defaults=priors.DAY1_BUFFER_OFFSETS,
            ),
            cop_params=contracts.CopParameters.from_dict(
                raw_cop if isinstance(raw_cop, Mapping) else None,
                defaults=priors.DAY1_COP_PARAMS,
            ),
            wk=zone_snaps["wk"],
            kantoor=zone_snaps["kantoor"],
        )


@dataclasses.dataclass(frozen=True, slots=True)
class CalibrationContext:
    """Immutable `< 1 ms` calibration context captured under lock."""

    param_epoch: int
    params_wk: contracts.ZoneParameters
    params_kantoor: contracts.ZoneParameters
    flow_rates_l_min: Mapping[str, float]
    k_hx_by_group_w_k: Mapping[str, float]
    buffer_offsets: contracts.BufferSensorOffsets
    cop_params: contracts.CopParameters
    episode_bank: episode_bank_mod.SeasonalEpisodeBank
    site_geometry: contracts.SiteGeometry
    pre_snap: ParameterSnapshot | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "flow_rates_l_min",
            types.MappingProxyType(
                {str(k): float(v) for k, v in self.flow_rates_l_min.items()}
            ),
        )
        object.__setattr__(
            self,
            "k_hx_by_group_w_k",
            types.MappingProxyType(
                {str(k): float(v) for k, v in self.k_hx_by_group_w_k.items()}
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class ZoneReplayResult:
    """Off-loop 48h Kalman and hindcast replay output for one thermal zone."""

    estimator: zoh_kalman.ZoneKalmanEstimator
    hindcast: evaluation.LiveHindcastTracker
    last_q_fh_w: float
    last_t_air_meas_c: float | None


@dataclasses.dataclass(frozen=True, slots=True)
class Replay48hResult:
    """Pure 48h replay result ready for O(1) commit on the event loop."""

    k_hx_by_group_w_k: Mapping[str, float]
    hydraulics_model: hydraulics.HydraulicModel
    zone_results: Mapping[contracts.ZoneId, ZoneReplayResult]
    last_ts_utc: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "k_hx_by_group_w_k",
            types.MappingProxyType(
                {str(k): float(v) for k, v in self.k_hx_by_group_w_k.items()}
            ),
        )
        object.__setattr__(
            self,
            "zone_results",
            types.MappingProxyType(dict(self.zone_results)),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class CalibrationPlan:
    """Pure lock-free calibration plan ready for `apply_calibration_plan`."""

    param_epoch: int
    accepted_any: bool
    accepted_wk: bool
    accepted_kantoor: bool
    empty: bool = False
    blocked_by_seasonal_gate: bool = False
    reason: str = ""
    cop_changed: bool = False
    pre_snap: ParameterSnapshot | None = None
    episode_bank: episode_bank_mod.SeasonalEpisodeBank | None = None
    outcome_wk: contracts.CalibrationZoneOutcome | None = None
    outcome_kantoor: contracts.CalibrationZoneOutcome | None = None
    new_cop: contracts.CopParameters | None = None
    cop_diagnostics: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    next_k_hx: Mapping[str, float] = dataclasses.field(default_factory=dict)
    next_buffer_offsets: contracts.BufferSensorOffsets | None = None
    eval_wk: contracts.ZoneEvaluationReport | None = None
    eval_kantoor: contracts.ZoneEvaluationReport | None = None
    history_entry: Mapping[str, Any] | None = None
    replay_48h: Replay48hResult | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _OnlineZoneStepInput:
    """Per-zone inputs for one 5-minute online Kalman + hindcast update."""

    zone: contracts.ZoneId
    ts_utc: int
    dt_s: float
    cold: bool
    exog: contracts.ExogenousStepInput
    q_fh_w: float
    q_ac_w: float
    u_pump: float
    meas_c: float | None
    temp_changed: bool
    hum_changed: bool
    stale: bool
    aanwezig: bool
    t_surf_meas_c: float | None = None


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
    site_geometry: contracts.SiteGeometry = building.DEFAULT_SITE_GEOMETRY,
    buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    history_cache: preprocessing.HistoryCache | None = None,
) -> tuple[contracts.ZoneEvaluationReport, contracts.ZoneEvaluationReport]:
    """Computes 14d `ZoneEvaluationReport`s for `wk` and `kantoor` purely."""
    cache = (
        history_cache
        if history_cache is not None
        else preprocessing.HistoryCache(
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
    lat_deg: float = building.LATITUDE_DEG,
    lon_deg: float = building.LONGITUDE_DEG,
    eval_columns: Mapping[str, Sequence[float | int]] | None = None,
) -> tuple[contracts.CopParameters, dict[str, Any]]:
    """Fits `CopParameters` and applies `0.80 / 0.20` damping in `auto_weekly`."""
    fitted_cop, diag_raw = cop_model.fit_cop_parameters(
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
        cop_model.corrected_wp_electrical_power_w(
            final_cop, 600.0, 20.0, internal_heater_on=False
        ),
        1,
    )
    diag["cop_cv_7c_27c"] = round(
        cop_model.predict_cop_cv(final_cop, 7.0, 27.0, 80.0), 3
    )
    diag["cop_dhw_7c_42_50c"] = round(
        cop_model.predict_cop_dhw(final_cop, 7.0, 42.0, 50.0, 80.0), 3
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
    cache: preprocessing.HistoryCache,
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


def _latest_zone_calibration_summary(
    history: Sequence[Mapping[str, Any]],
    zone: contracts.ZoneId,
) -> dict[str, Any]:
    """Extracts the most recent calibration outcome entry for `zone`."""
    acc_key = f"accepted_{zone}"
    reason_key = f"reason_{zone}"
    jb_key = f"holdout_j_{zone}_before"
    ja_key = f"holdout_j_{zone}_after"
    for item in reversed(history):
        if acc_key not in item:
            continue
        ev_str = str(item.get("event") or "")
        mode_val = item.get("mode") or (
            ev_str.removeprefix("calibration_")
            if ev_str.startswith("calibration_")
            else ev_str
        )
        summary: dict[str, Any] = primitives.to_jsonable(
            {
                "accepted": item.get(acc_key),
                "reason": item.get(reason_key),
                "mode": mode_val,
                "ts_utc": item.get("ts_utc"),
                "holdout_j_before": item.get(jb_key),
                "holdout_j_after": item.get(ja_key),
            }
        )
        return summary
    return {}


class _ThermalTwinBase:
    """Shared read-only `ThermalTwinProtocol` implementation.

    Both `TwinPlanningSnapshot` (`_planning_snapshot() -> self`) and
    `DigitalTwinEngine` (`_planning_snapshot() -> cached frozen snapshot`)
    inherit from this stateless mixin so every read-only twin query,
    rollout, stepper, COP, and hydraulic method has a single source of truth.
    """

    __slots__ = ()

    def _planning_snapshot(self) -> TwinPlanningSnapshot:
        """Returns the immutable `TwinPlanningSnapshot` backing queries."""
        raise NotImplementedError

    def capture_planning_snapshot(self) -> TwinPlanningSnapshot:
        """Captures an immutable, thread-safe `TwinPlanningSnapshot`."""
        return self._planning_snapshot()

    def get_zone_snapshot(
        self,
        zone: contracts.ZoneId,
    ) -> contracts.ZoneSnapshot:
        """Returns the immutable `ZoneSnapshot` for `zone`."""
        snap = self._planning_snapshot()
        return snap.snap_wk if zone == "wk" else snap.snap_kt

    def _simulate_step(
        self,
        zone: contracts.ZoneId,
        state: contracts.ThermalState | None,
        exog: contracts.ExogenousStepInput,
        actuator: contracts.ActuatorStepInput | None = None,
        dt_s: float = 300.0,
        step_index: int = 0,
    ) -> contracts.SimulationStepResult:
        """Executes one side-effect-free forward ZOH step from `state`."""
        ps = self._planning_snapshot()
        zsnap = ps.snap_wk if zone == "wk" else ps.snap_kt
        st = state if state is not None else zsnap.state
        params = zsnap.params

        q_fh = 0.0
        q_ac = 0.0
        if actuator is not None:
            if actuator.q_fh_w is not None:
                q_fh = float(actuator.q_fh_w)
            elif actuator.t_supply_sec_c is not None:
                q_fh = (
                    max(0.0, float(actuator.u_eff))
                    * params.k_hx_w_k
                    * float(ps.gamma_cal)
                    * max(0.0, float(actuator.t_supply_sec_c) - st.t_floor_c)
                )
            if (
                zone == "kantoor"
                and actuator.p_el_ac_w > solar_weather.AC_ACTIVE_POWER_MIN_W
            ):
                q_ac = solar_weather.compute_ac_heating_power_w(
                    p_el_ac_w=float(actuator.p_el_ac_w),
                    ac_mode_code=1.0,
                    ac_defrost=False,
                    t_out_c=exog.t_out_c,
                    eta_ac=params.eta_ac,
                )

        st_next = zoh_kalman.propagate_open_loop_step(
            state=st,
            params=params,
            exog=exog,
            q_fh_w=q_fh,
            q_ac_w=q_ac,
            dt_s=dt_s,
        )
        t_surf = zoh_kalman.estimate_zone_surface_temp(
            zone, st_next.t_air_c, st_next.t_floor_c, params
        )
        q_fl_to_air = (st_next.t_floor_c - st_next.t_air_c) * (
            1000.0 / params.r_fh_k_kw
        )
        return contracts.SimulationStepResult(
            step_index=step_index,
            state=st_next,
            t_surface_est_c=t_surf,
            q_fh_applied_w=q_fh,
            q_ac_applied_w=q_ac,
            q_floor_to_air_w=q_fl_to_air,
            q_shell_loss_w=params.h_loss_w_k * (st_next.t_air_c - exog.t_out_c),
        )

    def compile_horizon_stepper(
        self,
        zone: contracts.ZoneId,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        dt_s: float = 900.0,
    ) -> contracts.CompiledHorizonStepper:
        """Compiles a zero-allocation ZOH stepper over `exog_forecast`."""
        ps = self._planning_snapshot()
        params = (ps.snap_wk if zone == "wk" else ps.snap_kt).params
        step_s = float(dt_s)
        a_d, b_d, _, _, _ = zoh_kalman.discretize_ab_cached(params, step_s)
        b0, b1 = b_d[0], b_d[1]
        rows: list[contracts.CompiledZohRow] = []
        for exog in exog_forecast:
            ex_air = (
                b0[0] * exog.t_out_c
                + b0[1] * exog.t_up_c
                + b0[2] * exog.t_down_c
                + b0[3] * exog.i_sol_wm2
                + b0[5] * exog.q_int_known_w
            )
            ex_fl = (
                b1[0] * exog.t_out_c
                + b1[1] * exog.t_up_c
                + b1[2] * exog.t_down_c
                + b1[3] * exog.i_sol_wm2
                + b1[5] * exog.q_int_known_w
            )
            rows.append(
                contracts.CompiledZohRow(
                    a00=a_d[0][0],
                    a01=a_d[0][1],
                    a02=a_d[0][2],
                    a10=a_d[1][0],
                    a11=a_d[1][1],
                    a12=a_d[1][2],
                    a22=a_d[2][2],
                    b0_qfh=b0[4],
                    b1_qfh=b1[4],
                    b0_qac=b0[6],
                    b1_qac=b1[6],
                    ex_air=ex_air,
                    ex_fl=ex_fl,
                )
            )
        return contracts.CompiledHorizonStepper(
            n_steps=len(rows),
            dt_s=step_s,
            params=params,
            k_hx_eff_w_k=float(params.k_hx_w_k) * float(ps.gamma_cal),
            gamma_surface=zoh_kalman.surface_temp_divider_gamma(zone, params.r_fh_k_kw),
            _rows=tuple(rows),
        )

    def estimate_coast_duration(
        self,
        zone: contracts.ZoneId,
        floor_temp_min_air_c: float,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        initial_state: contracts.ThermalState | None = None,
        dt_s: float = 300.0,
    ) -> contracts.CoastEstimate:
        """Estimates passive coasting duration (`Q_fh=0, P_ac=0`) & overshoot."""
        ps = self._planning_snapshot()
        zsnap = ps.snap_wk if zone == "wk" else ps.snap_kt
        st0 = initial_state if initial_state is not None else zsnap.state
        if not exog_forecast:
            return contracts.CoastEstimate(0, st0.t_air_c, st0.t_air_c)

        t_air_seq, _, _ = ps.compile_horizon_stepper(
            zone, exog_forecast, dt_s=dt_s
        ).rollout_passive(st0)
        step_min = max(1, round(dt_s / 60.0))
        peak_air = st0.t_air_c
        min_air = st0.t_air_c
        coast_min: int | None = 0 if st0.t_air_c < floor_temp_min_air_c else None
        for idx, t_air in enumerate(t_air_seq):
            if t_air > peak_air:
                peak_air = t_air
            if t_air < min_air:
                min_air = t_air
            if coast_min is None and t_air < floor_temp_min_air_c:
                coast_min = idx * step_min
        return contracts.CoastEstimate(
            coast_duration_min=(
                coast_min if coast_min is not None else len(exog_forecast) * step_min
            ),
            min_t_air_horizon_c=min_air,
            peak_t_air_overshoot_c=peak_air,
        )

    def estimate_preheat_lead_time(
        self,
        zone: contracts.ZoneId,
        target_temp_c: float,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        t_supply_sec_c: float = 30.0,
        q_fh_max_w: float | None = None,
        p_el_ac_w: float = 0.0,
        initial_state: contracts.ThermalState | None = None,
        max_surface_temp_c: float = 27.5,
        dt_s: float = 300.0,
    ) -> contracts.PreheatEstimate:
        """Estimates preheat lead time (multiples of `dt_s`) to `target_temp_c`."""
        ps = self._planning_snapshot()
        zsnap = ps.snap_wk if zone == "wk" else ps.snap_kt
        st = initial_state if initial_state is not None else zsnap.state
        params = zsnap.params
        if st.t_air_c >= target_temp_c:
            return contracts.PreheatEstimate(
                reachable=True,
                lead_time_min=0,
                predicted_t_air_end_c=st.t_air_c,
                predicted_t_floor_end_c=st.t_floor_c,
                total_thermal_energy_kwh=0.0,
            )
        if not exog_forecast:
            return contracts.PreheatEstimate(
                reachable=False,
                lead_time_min=0,
                predicted_t_air_end_c=st.t_air_c,
                predicted_t_floor_end_c=st.t_floor_c,
                total_thermal_energy_kwh=0.0,
            )

        step_min = max(1, round(dt_s / 60.0))
        dt_h = dt_s / 3600.0
        energy_kwh = 0.0
        for idx, exog in enumerate(exog_forecast):
            t_surf_now = zoh_kalman.estimate_zone_surface_temp(
                zone, st.t_air_c, st.t_floor_c, params
            )
            u_eff = 0.0 if t_surf_now >= max_surface_temp_c else 1.0
            act = contracts.ActuatorStepInput(
                q_fh_w=(q_fh_max_w * u_eff) if q_fh_max_w is not None else None,
                t_supply_sec_c=t_supply_sec_c if q_fh_max_w is None else None,
                u_eff=u_eff,
                p_el_ac_w=p_el_ac_w if zone == "kantoor" else 0.0,
            )
            res = self._simulate_step(
                zone, st, exog, actuator=act, dt_s=dt_s, step_index=idx + 1
            )
            st = res.state
            energy_kwh += (res.q_fh_applied_w + res.q_ac_applied_w) * dt_h / 1000.0
            if st.t_air_c >= target_temp_c:
                return contracts.PreheatEstimate(
                    reachable=True,
                    lead_time_min=(idx + 1) * step_min,
                    predicted_t_air_end_c=st.t_air_c,
                    predicted_t_floor_end_c=st.t_floor_c,
                    total_thermal_energy_kwh=energy_kwh,
                )
        return contracts.PreheatEstimate(
            reachable=False,
            lead_time_min=len(exog_forecast) * step_min,
            predicted_t_air_end_c=st.t_air_c,
            predicted_t_floor_end_c=st.t_floor_c,
            total_thermal_energy_kwh=energy_kwh,
        )

    def tcap_min_thermal_power_w(self, t_out_c: float, t_sup_c: float) -> float:
        """Estimates steady 19-20 Hz minimum thermal output [W] of T-CAP."""
        return cop_model.tcap_min_thermal_power_w(t_out_c, t_sup_c)

    def estimate_total_sink_capacity_w(
        self,
        t_supply_sec_c: float,
        open_zones: Sequence[str] | Mapping[str, float],
        v_prim_l_min: float | None = None,
        *,
        apply_regime2_mixing: bool | None = None,
    ) -> float:
        """Estimates secondary floor sink uptake [W] across `open_zones`."""
        ps = self._planning_snapshot()
        return hydraulics.estimate_sink_capacity_w(
            t_supply_sec_c=t_supply_sec_c,
            open_zones=open_zones,
            t_floor_wk_c=ps.snap_wk.state.t_floor_c,
            t_floor_kt_c=ps.snap_kt.state.t_floor_c,
            k_hx_by_group_w_k=ps.k_hx_by_group_w_k,
            t_floor_proxy_c=ps.t_floor_proxy_c,
            gamma_cal=ps.gamma_cal,
            flow_rates_l_min=ps.flow_rates_l_min,
            v_prim_l_min=v_prim_l_min,
            apply_regime2_mixing=apply_regime2_mixing,
        )

    def predict_cop_cv_grid(
        self,
        t_out_c: float,
        rh_out_pct: float,
        t_sup_values: Sequence[float],
    ) -> tuple[float, ...]:
        """Predicts calibrated space-heating COP across `t_sup_values`."""
        return cop_model.predict_cop_cv_grid(
            t_out_c, rh_out_pct, t_sup_values, self._planning_snapshot().cop_params
        )

    def predict_cop_dhw(
        self,
        t_out_c: float,
        t_dhw_start_c: float,
        t_dhw_target_c: float,
        rh_out_pct: float = 80.0,
    ) -> float:
        """Predicts calibrated 2-stage DHW COP across `[start_c -> target_c]`."""
        return cop_model.predict_cop_dhw(
            self._planning_snapshot().cop_params,
            t_out_c,
            t_dhw_start_c,
            t_dhw_target_c,
            rh_out_pct,
        )

    def get_unmodeled_floor_proxies(self) -> dict[str, float]:
        """Returns a defensive copy of 1-node slab proxies [°C] for 8 groups."""
        return dict(self._planning_snapshot().t_floor_proxy_c)

    def get_interfloor_cache(self) -> Mapping[str, tuple[float, int]]:
        """Returns a read-only view of the 1st-floor interfloor temp cache."""
        return self._planning_snapshot().interfloor_cache

    def effective_k_hx_by_group_w_k(self) -> dict[str, float]:
        """Returns gamma-calibrated effective pipe conductances [W/K]."""
        ps = self._planning_snapshot()
        gamma = float(ps.gamma_cal)
        return {g: float(k) * gamma for g, k in ps.k_hx_by_group_w_k.items()}


@dataclasses.dataclass(frozen=True, slots=True)
class TwinPlanningSnapshot(_ThermalTwinBase):
    """Frozen, 100% thread-safe `ThermalTwinProtocol` snapshot for planners."""

    snap_wk: contracts.ZoneSnapshot
    snap_kt: contracts.ZoneSnapshot
    cop_params: contracts.CopParameters
    buffer_offsets: contracts.BufferSensorOffsets
    param_epoch: int
    gamma_cal: float
    flow_rates_l_min: Mapping[str, float]
    k_hx_by_group_w_k: Mapping[str, float]
    t_floor_proxy_c: Mapping[str, float]
    interfloor_cache: Mapping[str, tuple[float, int]]
    lat_deg: float = building.LATITUDE_DEG
    lon_deg: float = building.LONGITUDE_DEG
    pv_peak_kwp: float = building.PV_PEAK_KWP
    pv_tilt_deg: float = building.PV_TILT_DEG
    pv_azimuth_deg: float = building.PV_AZIMUTH_DEG

    def __post_init__(self) -> None:
        """Freezes defensive copies of all mapping fields into read-only views."""
        for attr in ("flow_rates_l_min", "k_hx_by_group_w_k", "t_floor_proxy_c"):
            raw = getattr(self, attr)
            object.__setattr__(
                self,
                attr,
                types.MappingProxyType({str(k): float(v) for k, v in raw.items()}),
            )
        object.__setattr__(
            self,
            "interfloor_cache",
            types.MappingProxyType(
                {
                    str(k): (float(v[0]), int(v[1]))
                    for k, v in self.interfloor_cache.items()
                }
            ),
        )

    @property
    def latitude_deg(self) -> float:
        """Site latitude in degrees North."""
        return self.lat_deg

    @property
    def longitude_deg(self) -> float:
        """Site longitude in degrees East."""
        return self.lon_deg

    def _planning_snapshot(self) -> TwinPlanningSnapshot:
        return self


class DigitalTwinEngine(_ThermalTwinBase):
    """Complete pure-Python Digital Twin facade for `runtime` & planners."""

    def __init__(  # noqa: PLR0913
        self,
        params_wk: contracts.ZoneParameters | None = None,
        params_kt: contracts.ZoneParameters | None = None,
        flow_rates_l_min: Mapping[str, float] | None = None,
        k_hx_by_group_w_k: Mapping[str, float] | None = None,
        cop_params: contracts.CopParameters | None = None,
        latitude_deg: float | None = None,
        longitude_deg: float | None = None,
        buffer_offsets: contracts.BufferSensorOffsets | None = None,
        pv_peak_kwp: float | None = None,
        pv_tilt_deg: float | None = None,
        pv_azimuth_deg: float | None = None,
    ) -> None:
        """Initializes `DigitalTwinEngine` with Day-1 priors or custom overrides."""
        self.latitude_deg: float = (
            float(latitude_deg)
            if latitude_deg is not None
            and math.isfinite(latitude_deg)
            and float(latitude_deg) != 0.0
            else building.LATITUDE_DEG
        )
        self.longitude_deg: float = (
            float(longitude_deg)
            if longitude_deg is not None
            and math.isfinite(longitude_deg)
            and float(longitude_deg) != 0.0
            else building.LONGITUDE_DEG
        )
        self.pv_peak_kwp: float = (
            float(pv_peak_kwp)
            if primitives.is_finite_float(pv_peak_kwp) and float(pv_peak_kwp) > 0.0
            else building.PV_PEAK_KWP
        )
        self.pv_tilt_deg: float = (
            float(pv_tilt_deg)
            if primitives.is_finite_float(pv_tilt_deg)
            and 0.0 <= float(pv_tilt_deg) <= 90.0
            else building.PV_TILT_DEG
        )
        self.pv_azimuth_deg: float = (
            float(pv_azimuth_deg)
            if primitives.is_finite_float(pv_azimuth_deg)
            and 0.0 <= float(pv_azimuth_deg) <= 360.0
            else building.PV_AZIMUTH_DEG
        )
        self._flow_rates_l_min: dict[str, float] = dict(const.DEFAULT_FLOW_RATES_L_MIN)
        if flow_rates_l_min:
            for k, v in flow_rates_l_min.items():
                self._flow_rates_l_min[str(k)] = float(v)

        self._k_hx_by_group_w_k: dict[str, float] = _scaled_day1_k_hx_by_group(
            self._flow_rates_l_min
        )
        if k_hx_by_group_w_k:
            for g, v in k_hx_by_group_w_k.items():
                self._k_hx_by_group_w_k[g] = float(v)

        p_wk = (
            params_wk
            if params_wk is not None
            else dataclasses.replace(
                priors.DAY1_PRIORS_WK,
                k_hx_w_k=self._k_hx_by_group_w_k["wk"],
            )
        )
        p_kt = (
            params_kt
            if params_kt is not None
            else dataclasses.replace(
                priors.DAY1_PRIORS_KT,
                k_hx_w_k=self._k_hx_by_group_w_k["kantoor"],
            )
        )
        self._k_hx_by_group_w_k["wk"] = p_wk.k_hx_w_k
        self._k_hx_by_group_w_k["kantoor"] = p_kt.k_hx_w_k
        self._buffer_offsets: contracts.BufferSensorOffsets = (
            buffer_offsets if buffer_offsets is not None else priors.DAY1_BUFFER_OFFSETS
        )

        self._zones: dict[contracts.ZoneId, ZoneRuntime] = {
            "wk": ZoneRuntime(
                zone="wk",
                params=p_wk,
                estimator=zoh_kalman.ZoneKalmanEstimator("wk", p_wk),
                hindcast=evaluation.LiveHindcastTracker(
                    horizon_steps=evaluation.HORIZON_6H_STEPS
                ),
            ),
            "kantoor": ZoneRuntime(
                zone="kantoor",
                params=p_kt,
                estimator=zoh_kalman.ZoneKalmanEstimator("kantoor", p_kt),
                hindcast=evaluation.LiveHindcastTracker(
                    horizon_steps=evaluation.HORIZON_6H_STEPS
                ),
            ),
        }

        self.hydraulics: hydraulics.HydraulicModel = hydraulics.HydraulicModel(
            flow_rates_l_min=self._flow_rates_l_min,
            k_hx_by_group_w_k=self._k_hx_by_group_w_k,
            buffer_offsets=self._buffer_offsets,
        )
        self.cop_params: contracts.CopParameters = cop_params or priors.DAY1_COP_PARAMS
        self.episode_bank: episode_bank_mod.SeasonalEpisodeBank = (
            episode_bank_mod.SeasonalEpisodeBank()
        )
        self.cop_diagnostics: dict[str, Any] = {}
        self.calibration_history: list[dict[str, Any]] = []
        self.snapshot_stack: collections.deque[ParameterSnapshot] = collections.deque(
            maxlen=SNAPSHOT_STACK_MAX_DEPTH
        )

        self._hm_ema_c: float | None = None
        self._interfloor_cache: dict[str, tuple[float, int]] = {}
        self._desk_state_kantoor: dict[str, Any] = {}
        self._last_ts_utc: int = 0
        self._param_epoch: int = 0
        self._cached_planning_snapshot: TwinPlanningSnapshot | None = None
        self._planning_snapshot_guard: tuple[Any, ...] | None = None

    def zone_runtime(self, zone: contracts.ZoneId) -> ZoneRuntime:
        """Returns consolidated runtime container for `zone` (`wk` or `kantoor`)."""
        return self._zones[zone]

    def get_zone_eval_report(
        self,
        zone: contracts.ZoneId,
    ) -> contracts.ZoneEvaluationReport | None:
        """Returns the latest 14-day `ZoneEvaluationReport` for `zone`, if any."""
        return self._zones[zone].eval_report

    @property
    def param_epoch(self) -> int:
        """Monotonic counter incremented on every parameter mutation."""
        return self._param_epoch

    def ensure_param_epoch_gt(self, previous_epoch: int) -> None:
        """Ensure `param_epoch` strictly exceeds `previous_epoch` after swap."""
        self._param_epoch = max(self._param_epoch, previous_epoch) + 1
        self._refresh_cached_snapshots()

    @property
    def buffer_offsets(self) -> contracts.BufferSensorOffsets:
        """Active calibrated 1-Wire buffer tank sensor offsets [°C]."""
        return self._buffer_offsets

    @property
    def pv_geometry(self) -> contracts.PvGeometry:
        """Active reference PV array geometry (peak kWp, tilt, azimuth)."""
        return contracts.PvGeometry(
            peak_kwp=self.pv_peak_kwp,
            tilt_deg=self.pv_tilt_deg,
            azimuth_deg=self.pv_azimuth_deg,
        )

    @property
    def site_geometry(self) -> contracts.SiteGeometry:
        """Active site coordinates and reference PV geometry."""
        return contracts.SiteGeometry(
            latitude_deg=self.latitude_deg,
            longitude_deg=self.longitude_deg,
            pv_geometry=self.pv_geometry,
        )

    def get_interfloor_cache(self) -> Mapping[str, tuple[float, int]]:
        """Returns a shallow-safe read-only view of the interfloor temp cache."""
        return types.MappingProxyType(dict(self._interfloor_cache))

    def _build_snapshot(
        self,
        zone: contracts.ZoneId,
    ) -> contracts.ZoneSnapshot:
        """Constructs an immutable `ZoneSnapshot` for `zone`."""
        rt = self._zones[zone]
        st = rt.estimator.state
        t_surf = zoh_kalman.estimate_zone_surface_temp(
            zone, st.t_air_c, st.t_floor_c, rt.params
        )
        stored_wh = rt.params.c_floor_wh_k * (st.t_floor_c - st.t_air_c)
        rmse_6h = (
            rt.eval_report.overall_6h.rmse_end_c if rt.eval_report is not None else None
        )
        warmup_rem = (
            int(rt.hindcast.warmup_remaining_min)
            if (rt.estimator.initialized or len(rt.hindcast) > 0)
            else 0
        )

        return contracts.ZoneSnapshot(
            zone=zone,
            ts_utc=self._last_ts_utc,
            state=st,
            t_surface_est_c=t_surf,
            t_air_meas_c=rt.last_t_air_meas_c,
            t_floor_std_c=float(rt.estimator.t_floor_std_c),
            q_fh_now_w=rt.last_q_fh_w,
            t_hindcast_6h_c=rt.hindcast.last_published_c,
            sensor_stale=bool(rt.estimator.sensor_stale),
            open_window_active=bool(rt.estimator.open_window_active),
            stored_slab_energy_wh=stored_wh,
            params=rt.params,
            rmse_6h_c=rmse_6h,
            warmup_remaining_min=warmup_rem,
        )

    def _refresh_cached_snapshots(self) -> None:
        """Refreshes cached O(1) snapshots and invalidates planning cache."""
        for zone in _ZONE_IDS:
            self._zones[zone].cached_snapshot = self._build_snapshot(zone)
        self._cached_planning_snapshot = None
        self._planning_snapshot_guard = None

    def _append_calibration_history(self, entry: Mapping[str, Any]) -> None:
        self.calibration_history.append(dict(entry))
        if len(self.calibration_history) > MAX_CALIBRATION_HISTORY:
            self.calibration_history = self.calibration_history[
                -MAX_CALIBRATION_HISTORY:
            ]

    # ========================================================================
    # Real-Time 5-Minute Pipeline & 48-Hour Parameter Replay
    # ========================================================================
    def _maybe_cold_start_zone(
        self,
        zone: contracts.ZoneId,
        *,
        dt_s: float,
        t_air_c: float,
        exog_init: contracts.ExogenousStepInput,
        q_ac_w: float,
        u_pump: float,
        t_buf_top_cal_c: float,
    ) -> bool:
        """Cold-starts `zone` estimator on first tick or `> 3 h` outage."""
        rt = self._zones[zone]
        max_gap = const.MAX_RESTART_BRIDGE_GAP_S
        cold = not rt.estimator.initialized or dt_s > max_gap
        if not cold:
            return False
        rt.estimator.cold_start(
            t_air_c=t_air_c,
            exog=exog_init,
            q_fh_w=0.0,
            q_ac_w=q_ac_w,
            u_pump=u_pump,
            t_buf_top_c=t_buf_top_cal_c,
        )
        if dt_s > max_gap:
            rt.hindcast.clear()
        return True

    def _advance_zone_online(
        self,
        step_in: _OnlineZoneStepInput,
    ) -> tuple[contracts.ThermalState, float | None]:
        """Advances one zone's Kalman filter and 6h hindcast tracker by one step."""
        rt = self._zones[step_in.zone]
        max_gap = const.MAX_RESTART_BRIDGE_GAP_S
        temp_changed = step_in.temp_changed
        if (
            not temp_changed
            and step_in.meas_c is not None
            and rt.estimator.last_meas_temp_c is not None
            and abs(step_in.meas_c - rt.estimator.last_meas_temp_c) >= 1e-4
        ):
            temp_changed = True

        if 450.0 < step_in.dt_s <= max_gap:
            if not step_in.cold:
                rt.hindcast.bridge_gap(
                    step_in.dt_s - float(const.DT_STEP_S),
                    rt.params,
                    step_in.exog,
                    step_in.q_fh_w,
                    step_in.q_ac_w,
                )
            step_hind_dt = float(const.DT_STEP_S)
        else:
            step_hind_dt = (
                step_in.dt_s if step_in.dt_s <= max_gap else float(const.DT_STEP_S)
            )

        if step_in.cold and (step_in.dt_s > max_gap or not step_in.stale):
            rt.estimator.sensor_stale = bool(step_in.stale)
            state = rt.estimator.state
        else:
            step_dt = (
                float(const.DT_STEP_S) if step_in.cold else min(step_in.dt_s, max_gap)
            )
            state = rt.estimator.step(
                ts_utc=step_in.ts_utc,
                dt_s=step_dt,
                exog=step_in.exog,
                q_fh_w=step_in.q_fh_w,
                q_ac_w=step_in.q_ac_w,
                u_pump=step_in.u_pump,
                t_air_meas_c=step_in.meas_c,
                temp_changed=temp_changed,
                hum_changed=step_in.hum_changed,
                sensor_stale=step_in.stale,
                aanwezig=step_in.aanwezig,
                t_surf_meas_c=step_in.t_surf_meas_c,
            )

        t_hind, _ = rt.hindcast.step(
            state,
            rt.params,
            step_in.exog,
            step_in.q_fh_w,
            step_in.q_ac_w,
            float(const.DT_STEP_S) if step_in.cold else step_hind_dt,
        )
        rt.last_q_fh_w = step_in.q_fh_w
        rt.last_t_air_meas_c = step_in.meas_c
        return state, t_hind

    def process_5m_window(
        self,
        raw_row: Mapping[str, float | int],
        *,
        temp_changed_wk: bool = True,
        hum_changed_wk: bool = False,
        stale_wk: bool = False,
        temp_changed_kt: bool = True,
        hum_changed_kt: bool = False,
        stale_kt: bool = False,
        dt_s: float = 300.0,
    ) -> dict[str, float]:
        """Processes one 5-minute telemetry window and updates online estimators."""
        rt_wk = self._zones["wk"]
        rt_kt = self._zones["kantoor"]
        parsed = preprocessing.parse_raw_step(
            raw_row,
            default_ts_utc=self._last_ts_utc + round(dt_s),
            default_t_wk=(
                rt_wk.estimator.state.t_air_c if rt_wk.estimator.initialized else 19.5
            ),
            default_t_kt=(
                rt_kt.estimator.state.t_air_c if rt_kt.estimator.initialized else 19.0
            ),
        )
        ts_utc = parsed.ts_utc
        fl = parsed.flags
        eff_stale_wk = stale_wk or (parsed.has_flags and not (fl & const.FLAG_VALID_WK))
        eff_stale_kt = stale_kt or (parsed.has_flags and not (fl & const.FLAG_VALID_KT))

        self._hm_ema_c = primitives.update_hm_ema(self._hm_ema_c, parsed.t_hm_c)
        t_out_c = solar_weather.select_outdoor_temp(
            ts_utc=ts_utc,
            t_dak_c=parsed.t_dak_c,
            t_weather_c=parsed.t_weather_c,
            t_hm_ema_c=self._hm_ema_c,
            lat_deg=self.latitude_deg,
            lon_deg=self.longitude_deg,
        )
        if parsed.has_preproj_solar:
            i_sol_wk = parsed.i_sol_wk_preproj_wm2
            i_sol_kt = parsed.i_sol_kt_preproj_wm2
        else:
            i_wk_raw, i_kt_raw, _, _ = solar_weather.project_solar_irradiance(
                ts_utc=ts_utc,
                p_pv_w=parsed.p_pv_w,
                p_pv_forecast_w=parsed.p_pv_forecast_w,
                epex_eur_kwh=parsed.epex_eur_kwh,
                screen_small_pos=parsed.screen_small_pos,
                screen_large_pos=parsed.screen_large_pos,
                pv_stale=bool(fl & const.FLAG_PV_FALLBACK),
                site_geometry=self.site_geometry,
            )
            i_sol_wk = max(0.0, i_wk_raw)
            i_sol_kt = max(0.0, i_kt_raw)

        max_gap = const.MAX_RESTART_BRIDGE_GAP_S
        q_int_kt, q_ac_kt = solar_weather.compute_internal_and_ac_loads_kt(
            p_desk_w=parsed.p_desk_kt_w,
            pir_occ=parsed.pir_occ_kt,
            p_growlights_w=parsed.p_growlights_kt_w,
            p_el_ac_w=parsed.p_el_ac_kt_w,
            ac_mode_code=parsed.ac_mode_code,
            ac_defrost=parsed.ac_defrost,
            t_out_c=t_out_c,
            eta_ac=rt_kt.params.eta_ac,
            desk_state=self._desk_state_kantoor,
            dt_s=min(dt_s, max_gap),
        )
        t_up_wk, t_dn_kt = solar_weather.compute_interfloor_boundaries(
            room_temps_c=parsed.room_temps,
            last_valid_cache=self._interfloor_cache,
            ts_utc=ts_utc,
        )
        t_dn_wk = building.T_GROUND_MEAN_C
        t_top_cal = parsed.t_buf_top_end_c + self._buffer_offsets.buf_top_offset_c

        # Build ex_base_wk before hydraulics.step so cold-start can initialize
        # t_floor first, then add hyd_res.q_leak_1e_to_wk_w afterwards.
        ex_base_wk = contracts.ExogenousStepInput(
            t_out_c=t_out_c,
            v_wind_ms=parsed.v_wind_ms,
            i_sol_wm2=i_sol_wk,
            t_down_c=t_dn_wk,
            q_int_known_w=building.BASELOAD_WK_W,
            t_up_c=t_up_wk,
        )
        exog_kt = contracts.ExogenousStepInput(
            t_out_c=t_out_c,
            v_wind_ms=parsed.v_wind_ms,
            i_sol_wm2=i_sol_kt,
            t_down_c=t_dn_kt,
            q_int_known_w=q_int_kt,
            t_up_c=0.0,
        )
        cold_wk = self._maybe_cold_start_zone(
            "wk",
            dt_s=dt_s,
            t_air_c=parsed.t_air_wk_c,
            exog_init=ex_base_wk,
            q_ac_w=0.0,
            u_pump=parsed.u_pump_sec,
            t_buf_top_cal_c=t_top_cal,
        )
        cold_kt = self._maybe_cold_start_zone(
            "kantoor",
            dt_s=dt_s,
            t_air_c=parsed.t_air_kt_c,
            exog_init=exog_kt,
            q_ac_w=q_ac_kt,
            u_pump=parsed.u_pump_sec,
            t_buf_top_cal_c=t_top_cal,
        )

        hyd_dt_s = (
            float(const.DT_STEP_S)
            if (cold_wk or cold_kt or dt_s > max_gap)
            else min(dt_s, max_gap)
        )
        hyd_res = self.hydraulics.step(
            hydraulics.HydraulicStepInput(
                dt_s=hyd_dt_s,
                u_pump_sec=parsed.u_pump_sec,
                u_valves=parsed.u_valves,
                threeway_room=parsed.threeway_room,
                wp_defrost=parsed.wp_defrost,
                v_prim_l_min=parsed.v_prim_l_min,
                p_prim_th_w=parsed.p_prim_th_w,
                f_comp_hz=parsed.f_comp_hz,
                t_buf_top_start_c=parsed.t_buf_top_start_c,
                t_buf_top_end_c=parsed.t_buf_top_end_c,
                t_buf_bot_start_c=parsed.t_buf_bot_start_c,
                t_buf_bot_end_c=parsed.t_buf_bot_end_c,
                t_floor_wk_c=rt_wk.estimator.state.t_floor_c,
                t_floor_kt_c=rt_kt.estimator.state.t_floor_c,
                room_temps_c=parsed.room_temps,
                t_bg_sup_c=parsed.t_bg_sup_c,
                t_bg_ret_c=parsed.t_bg_ret_c,
                bg_ret_offset_c=0.0,
            )
        )
        exog_wk = dataclasses.replace(
            ex_base_wk,
            q_int_known_w=building.BASELOAD_WK_W + max(0.0, hyd_res.q_leak_1e_to_wk_w),
        )

        state_wk, t_hind_wk = self._advance_zone_online(
            _OnlineZoneStepInput(
                zone="wk",
                ts_utc=ts_utc,
                dt_s=dt_s,
                cold=cold_wk,
                exog=exog_wk,
                q_fh_w=hyd_res.q_fh_wk_w,
                q_ac_w=0.0,
                u_pump=parsed.u_pump_sec,
                meas_c=None if eff_stale_wk else parsed.t_air_wk_c,
                temp_changed=temp_changed_wk,
                hum_changed=hum_changed_wk,
                stale=eff_stale_wk,
                aanwezig=parsed.aanwezig,
                t_surf_meas_c=parsed.t_surf_meas_wk_c,
            )
        )
        state_kt, t_hind_kt = self._advance_zone_online(
            _OnlineZoneStepInput(
                zone="kantoor",
                ts_utc=ts_utc,
                dt_s=dt_s,
                cold=cold_kt,
                exog=exog_kt,
                q_fh_w=hyd_res.q_fh_kt_w,
                q_ac_w=q_ac_kt,
                u_pump=parsed.u_pump_sec,
                meas_c=None if eff_stale_kt else parsed.t_air_kt_c,
                temp_changed=temp_changed_kt,
                hum_changed=hum_changed_kt,
                stale=eff_stale_kt,
                aanwezig=parsed.aanwezig,
                t_surf_meas_c=None,
            )
        )

        self._last_ts_utc = ts_utc
        self._refresh_cached_snapshots()
        return {
            "t_floor_wk_c": float(state_wk.t_floor_c),
            "d_est_wk_w": float(state_wk.d_est_w),
            "q_fh_wk_w": float(hyd_res.q_fh_wk_w),
            "t_hind6h_wk_c": (math.nan if t_hind_wk is None else float(t_hind_wk)),
            "t_floor_kt_c": float(state_kt.t_floor_c),
            "d_est_kt_w": float(state_kt.d_est_w),
            "q_fh_kt_w": float(hyd_res.q_fh_kt_w),
            "t_hind6h_kt_c": (math.nan if t_hind_kt is None else float(t_hind_kt)),
        }

    @staticmethod
    def compute_48h_replay(
        columns: Mapping[str, Sequence[float | int]],
        context: CalibrationContext,
    ) -> Replay48hResult | None:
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
        hyd_model = hydraulics.HydraulicModel(
            flow_rates_l_min=flow_rates,
            k_hx_by_group_w_k=k_hx_by_group,
            buffer_offsets=context.buffer_offsets,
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
        hyd_model.gamma_cal = float(hist.final_gamma_cal)
        for g_name, val in hist.final_t_floor_proxy_c.items():
            if g_name in hyd_model.t_floor_proxy_c and primitives.is_finite_float(val):
                hyd_model.t_floor_proxy_c[g_name] = float(val)
                if g_name in hist.final_proxy_initialized:
                    hyd_model.mark_proxy_initialized(g_name)

        params_by_zone: dict[contracts.ZoneId, contracts.ZoneParameters] = {
            "wk": context.params_wk,
            "kantoor": context.params_kantoor,
        }
        tail_start = max(0, hist.n_rows - (evaluation.HORIZON_6H_STEPS + 1))
        zone_results: dict[contracts.ZoneId, ZoneReplayResult] = {}
        for zone in _ZONE_IDS:
            params = params_by_zone[zone]
            exog_list = preprocessing.build_zone_exog_list(hist, zone)
            states, q_fh_arr, q_ac_arr, est = evaluation.reconstruct_kalman_states(
                hist, zone, params, exog_list
            )
            hindcast = evaluation.LiveHindcastTracker(
                horizon_steps=evaluation.HORIZON_6H_STEPS
            )
            steps = [
                evaluation.HindcastReseedStep(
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
            zone_results[zone] = ZoneReplayResult(
                estimator=est,
                hindcast=hindcast,
                last_q_fh_w=q_fh_arr[-1] if q_fh_arr else 0.0,
                last_t_air_meas_c=(
                    t_air_arr[-1] if (hist.flags[-1] & valid_flag) else None
                ),
            )

        return Replay48hResult(
            k_hx_by_group_w_k=k_hx_by_group,
            hydraulics_model=hyd_model,
            zone_results=zone_results,
            last_ts_utc=int(hist.ts_utc[-1]),
        )

    def apply_48h_replay(
        self,
        replay: Replay48hResult | None,
        *,
        catchup_columns: Mapping[str, Sequence[float | int]] | None = None,
    ) -> None:
        """Commits a precomputed 48h replay in O(1) and catches up newer rows."""
        if replay is None:
            return

        self._k_hx_by_group_w_k = dict(replay.k_hx_by_group_w_k)
        self.hydraulics = replay.hydraulics_model
        for zone in _ZONE_IDS:
            z_res = replay.zone_results.get(zone)
            if z_res is None:
                continue
            rt = self._zones[zone]
            rt.estimator = z_res.estimator
            rt.hindcast = z_res.hindcast
            rt.last_q_fh_w = z_res.last_q_fh_w
            rt.last_t_air_meas_c = z_res.last_t_air_meas_c
        self._last_ts_utc = int(replay.last_ts_utc)

        if catchup_columns is not None:
            ts_seq = catchup_columns.get("ts_utc", ())
            n_rows = len(ts_seq)
            if n_rows > 0 and int(ts_seq[-1]) > self._last_ts_utc:
                start_idx = n_rows - 1
                while start_idx > 0 and int(ts_seq[start_idx - 1]) > self._last_ts_utc:
                    start_idx -= 1
                for row_idx in range(start_idx, n_rows):
                    row_ts = int(ts_seq[row_idx])
                    if row_ts <= self._last_ts_utc:
                        continue
                    dt_step = (
                        float(row_ts - self._last_ts_utc)
                        if self._last_ts_utc > 0
                        else float(const.DT_STEP_S)
                    )
                    row = {
                        col_name: col_seq[row_idx]
                        for col_name, col_seq in catchup_columns.items()
                        if row_idx < len(col_seq)
                    }
                    self.process_5m_window(
                        row,
                        dt_s=dt_step,
                        temp_changed_wk=False,
                        temp_changed_kt=False,
                    )

        self._refresh_cached_snapshots()

    def replay_48h_from_columns(
        self,
        columns: Mapping[str, Sequence[float | int]],
    ) -> None:
        """Runs 48h (`576`-step) Kalman + Hindcast replay after parameter updates."""
        if not columns.get("ts_utc"):
            return
        context = self.capture_calibration_context()
        self.apply_48h_replay(self.compute_48h_replay(columns, context))

    # ========================================================================
    # Calibration, Snapshot Stack (8-deep), Rollback, Reset & Diagnostics
    # ========================================================================
    def _capture_snapshot(
        self,
        reason: str,
        ts_utc: int | None = None,
    ) -> ParameterSnapshot:
        """Captures an immutable parameter snapshot for the rollback stack."""
        zone_snaps: dict[contracts.ZoneId, ZoneParameterSnapshot] = {
            zone: ZoneParameterSnapshot(
                params=rt.params,
                posterior_std=rt.posterior_std,
                corr=rt.corr,
                collinear=tuple(rt.collinear),
                bound_warnings=tuple(rt.bound_warnings),
            )
            for zone, rt in self._zones.items()
        }
        return ParameterSnapshot(
            ts_utc=int(ts_utc if ts_utc is not None else self._last_ts_utc),
            reason=reason,
            k_hx_by_group_w_k=self._k_hx_by_group_w_k,
            buffer_offsets=self._buffer_offsets,
            cop_params=self.cop_params,
            wk=zone_snaps["wk"],
            kantoor=zone_snaps["kantoor"],
        )

    def _apply_snapshot(self, snap: ParameterSnapshot) -> None:
        """Restores active parameters and fit diagnostics from `snap`."""
        k_hx_map = _scaled_day1_k_hx_by_group(self._flow_rates_l_min)
        k_hx_map.update(snap.k_hx_by_group_w_k)

        for zone in _ZONE_IDS:
            rt = self._zones[zone]
            z_snap = snap.zone(zone)
            params = _sync_fixed_zone_params(zone, z_snap.params)
            rt.set_params(params)
            rt.posterior_std = dict(z_snap.posterior_std)
            rt.corr = {k: dict(row) for k, row in z_snap.corr.items()}
            rt.collinear = list(z_snap.collinear)
            rt.bound_warnings = list(z_snap.bound_warnings)
            k_hx_map[zone] = params.k_hx_w_k

        self._k_hx_by_group_w_k = k_hx_map
        self._buffer_offsets = snap.buffer_offsets
        self.cop_params = snap.cop_params
        self.hydraulics.update_k_hx(self._k_hx_by_group_w_k)
        self.hydraulics.update_buffer_offsets(self._buffer_offsets)

    def capture_calibration_context(self) -> CalibrationContext:
        """Captures an isolated `< 1 ms` `CalibrationContext` under lock."""
        return CalibrationContext(
            param_epoch=int(self._param_epoch),
            params_wk=self._zones["wk"].params,
            params_kantoor=self._zones["kantoor"].params,
            flow_rates_l_min=self._flow_rates_l_min,
            k_hx_by_group_w_k=self._k_hx_by_group_w_k,
            buffer_offsets=self._buffer_offsets,
            cop_params=self.cop_params,
            episode_bank=self.episode_bank.clone(),
            site_geometry=self.site_geometry,
            pre_snap=self._capture_snapshot(reason="calibration"),
        )

    @staticmethod
    def compute_calibration_plan(
        columns: Mapping[str, Sequence[float | int]],
        context: CalibrationContext,
        mode: Literal["manual", "auto_weekly"] = "manual",
        *,
        inhibit_reason: str | None = None,
    ) -> CalibrationPlan:
        """Computes a lock-free `CalibrationPlan` with zero state mutation.

        Implemented as a `@staticmethod` to structurally guarantee that
        background executor calibration cannot read or mutate engine state.
        """
        ts_seq = columns.get("ts_utc", ())
        n_total = len(ts_seq)
        if n_total == 0:
            return CalibrationPlan(
                param_epoch=context.param_epoch,
                accepted_any=False,
                accepted_wk=False,
                accepted_kantoor=False,
                empty=True,
                reason="Empty telemetry history.",
                new_cop=context.cop_params,
                next_buffer_offsets=context.buffer_offsets,
            )

        ts_now = int(ts_seq[-1])
        geom = context.site_geometry
        flow_rates = dict(context.flow_rates_l_min)
        k_hx_in = dict(context.k_hx_by_group_w_k)
        buf_in = context.buffer_offsets
        cache = preprocessing.HistoryCache(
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
                return CalibrationPlan(
                    param_epoch=context.param_epoch,
                    accepted_any=False,
                    accepted_wk=False,
                    accepted_kantoor=False,
                    blocked_by_seasonal_gate=True,
                    reason=gate_reason,
                    eval_wk=eval_wk_blk,
                    eval_kantoor=eval_kt_blk,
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
        local_bank = context.episode_bank.clone()

        is_lts_all = cache.is_lts_row
        train_end = preprocessing.compute_train_holdout_split(
            columns, is_lts_row=is_lts_all
        )
        has_split = n_total >= 4 * const.STEPS_PER_DAY and train_end < n_total
        train_slice = cache.get_slice(0, train_end) if has_split else columns
        is_lts_train: Sequence[bool] = (
            is_lts_all[:train_end] if has_split else is_lts_all
        )

        raw_buf_offsets = hydraulics.calibrate_buffer_sensor_offsets(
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
        cop_cols = (
            train_slice if n_non_lts_train >= 4 * const.STEPS_PER_DAY else columns
        )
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

        replay_48h: Replay48hResult | None = None
        if accepted_any:
            post_accept_context = CalibrationContext(
                param_epoch=context.param_epoch,
                params_wk=next_params_wk,
                params_kantoor=next_params_kt,
                flow_rates_l_min=flow_rates,
                k_hx_by_group_w_k=next_khx,
                buffer_offsets=next_buf_offsets,
                cop_params=new_cop,
                episode_bank=local_bank,
                site_geometry=geom,
            )
            replay_48h = DigitalTwinEngine.compute_48h_replay(
                columns, post_accept_context
            )

        local_bank.to_dict()
        return CalibrationPlan(
            param_epoch=context.param_epoch,
            accepted_any=accepted_any,
            accepted_wk=out_wk.accepted,
            accepted_kantoor=out_kt.accepted,
            cop_changed=cop_changed,
            pre_snap=pre_snap,
            episode_bank=local_bank,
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

    def _commit_accepted_plan(
        self,
        plan: CalibrationPlan,
        out_wk: contracts.CalibrationZoneOutcome,
        out_kt: contracts.CalibrationZoneOutcome,
    ) -> None:
        """Applies accepted parameter updates and increments `param_epoch`."""
        if plan.pre_snap is not None:
            self.snapshot_stack.append(plan.pre_snap)

        outcomes: dict[contracts.ZoneId, contracts.CalibrationZoneOutcome] = {
            "wk": out_wk,
            "kantoor": out_kt,
        }
        for zone, outcome in outcomes.items():
            if not outcome.accepted:
                continue
            rt = self._zones[zone]
            rt.set_params(outcome.params_applied)
            rt.apply_outcome_diagnostics(outcome)
            self._k_hx_by_group_w_k[zone] = outcome.params_applied.k_hx_w_k
            if zone == "wk" and "gang" in plan.next_k_hx:
                self._k_hx_by_group_w_k["gang"] = float(plan.next_k_hx["gang"])

        if plan.cop_changed and plan.new_cop is not None:
            self.cop_params = plan.new_cop
        if (
            out_wk.accepted or out_kt.accepted
        ) and plan.next_buffer_offsets is not None:
            self._buffer_offsets = plan.next_buffer_offsets

        self.hydraulics.update_k_hx(self._k_hx_by_group_w_k)
        self.hydraulics.update_buffer_offsets(self._buffer_offsets)
        self._param_epoch += 1

    def apply_calibration_plan(
        self,
        plan: CalibrationPlan,
        recent_columns: Mapping[str, Sequence[float | int]] | None = None,
    ) -> dict[str, Any]:
        """Applies a computed `CalibrationPlan` in `< 20 ms` under lock."""
        if plan.empty:
            return {
                "empty": True,
                "accepted_any": False,
                "accepted_wk": False,
                "accepted_kantoor": False,
                "reason": plan.reason or "Empty telemetry history.",
                "cop_params": self.cop_params,
                "buffer_offsets": self._buffer_offsets,
                "snapshot_depth": len(self.snapshot_stack),
            }

        if plan.param_epoch != self._param_epoch:
            return {
                "accepted_any": False,
                "accepted_wk": False,
                "accepted_kantoor": False,
                "aborted_stale_epoch": True,
                "reason": (
                    "Aborted: parameters changed concurrently during calibration."
                ),
                "snapshot_depth": len(self.snapshot_stack),
            }

        if plan.blocked_by_seasonal_gate:
            if plan.eval_wk is not None:
                self._zones["wk"].eval_report = plan.eval_wk
            if plan.eval_kantoor is not None:
                self._zones["kantoor"].eval_report = plan.eval_kantoor
            self._refresh_cached_snapshots()
            return {
                "accepted_any": False,
                "accepted_wk": False,
                "accepted_kantoor": False,
                "blocked_by_seasonal_gate": True,
                "reason": plan.reason,
                "snapshot_depth": len(self.snapshot_stack),
            }

        if plan.episode_bank is not None:
            self.episode_bank = plan.episode_bank

        if plan.outcome_wk is None or plan.outcome_kantoor is None:
            raise ValueError("Non-empty CalibrationPlan requires zone outcomes.")
        out_wk = plan.outcome_wk
        out_kt = plan.outcome_kantoor
        accepted_any = out_wk.accepted or out_kt.accepted or plan.cop_changed

        self.cop_diagnostics = dict(plan.cop_diagnostics)
        self._zones["wk"].eval_report = plan.eval_wk
        self._zones["kantoor"].eval_report = plan.eval_kantoor

        if accepted_any:
            self._commit_accepted_plan(plan, out_wk, out_kt)
            if plan.replay_48h is not None:
                self.apply_48h_replay(plan.replay_48h, catchup_columns=recent_columns)
            elif (
                recent_columns is not None and len(recent_columns.get("ts_utc", ())) > 0
            ):
                self.replay_48h_from_columns(recent_columns)
            else:
                self._refresh_cached_snapshots()
        else:
            self._refresh_cached_snapshots()

        if plan.history_entry is not None:
            self._append_calibration_history(plan.history_entry)

        return {
            "accepted_any": accepted_any,
            "accepted_wk": out_wk.accepted,
            "accepted_kantoor": out_kt.accepted,
            "outcome_wk": out_wk,
            "outcome_kantoor": out_kt,
            "cop_params": self.cop_params,
            "buffer_offsets": self._buffer_offsets,
            "snapshot_depth": len(self.snapshot_stack),
        }

    def run_calibration(
        self,
        columns: Mapping[str, Sequence[float | int]],
        mode: Literal["manual", "auto_weekly"] = "manual",
        *,
        inhibit_reason: str | None = None,
    ) -> dict[str, Any]:
        """Runs synchronous 3-phase batch calibration (`ctx -> plan -> apply`)."""
        ctx = self.capture_calibration_context()
        plan = self.compute_calibration_plan(
            columns, ctx, mode=mode, inhibit_reason=inhibit_reason
        )
        return self.apply_calibration_plan(plan, columns)

    def rollback_parameters(
        self,
        columns: Mapping[str, Sequence[float | int]] | None = None,
    ) -> bool:
        """Pops most recent parameter snapshot from 8-deep stack + 48h replay."""
        if not self.snapshot_stack:
            return False

        snap = self.snapshot_stack.pop()
        self._apply_snapshot(snap)
        self._param_epoch += 1

        if columns is not None and len(columns.get("ts_utc", ())) > 0:
            self.replay_48h_from_columns(columns)
            self.refresh_14d_evaluation(columns)
        else:
            self._refresh_cached_snapshots()

        self._append_calibration_history(
            {
                "ts_utc": self._last_ts_utc,
                "event": "rollback",
                "restored_snapshot_ts_utc": snap.ts_utc,
                "snapshot_depth": len(self.snapshot_stack),
            }
        )
        return True

    def reset_parameters(
        self,
        columns: Mapping[str, Sequence[float | int]] | None = None,
    ) -> None:
        """Pushes active set onto stack, restores Day-1 priors, + 48h replay."""
        self.snapshot_stack.append(self._capture_snapshot(reason="pre_reset"))

        self._k_hx_by_group_w_k = _scaled_day1_k_hx_by_group(self._flow_rates_l_min)
        for zone in _ZONE_IDS:
            rt = self._zones[zone]
            rt.set_params(
                dataclasses.replace(
                    _day1_priors_for_zone(zone),
                    k_hx_w_k=self._k_hx_by_group_w_k[zone],
                )
            )
            rt.reset_fit_diagnostics()
        self._buffer_offsets = priors.DAY1_BUFFER_OFFSETS
        self.cop_params = priors.DAY1_COP_PARAMS
        self.hydraulics.update_k_hx(self._k_hx_by_group_w_k)
        self.hydraulics.update_buffer_offsets(self._buffer_offsets)
        self._param_epoch += 1

        if columns is not None and len(columns.get("ts_utc", ())) > 0:
            self.replay_48h_from_columns(columns)
            self.refresh_14d_evaluation(columns)
        else:
            self._refresh_cached_snapshots()

        self._append_calibration_history(
            {
                "ts_utc": self._last_ts_utc,
                "event": "reset_to_day1_priors",
                "snapshot_depth": len(self.snapshot_stack),
            }
        )

    def compute_14d_evaluation_reports(
        self,
        columns: Mapping[str, Sequence[float | int]],
        context: CalibrationContext | None = None,
    ) -> tuple[contracts.ZoneEvaluationReport, contracts.ZoneEvaluationReport]:
        """Computes 14d `ZoneEvaluationReport`s for `wk` & `kantoor` purely."""
        if context is not None:
            return _evaluate_both_zones_14d(
                columns,
                context.params_wk,
                context.params_kantoor,
                context.flow_rates_l_min,
                context.k_hx_by_group_w_k,
                site_geometry=context.site_geometry,
                buffer_offsets=context.buffer_offsets,
            )
        return _evaluate_both_zones_14d(
            columns,
            self._zones["wk"].params,
            self._zones["kantoor"].params,
            self._flow_rates_l_min,
            self._k_hx_by_group_w_k,
            site_geometry=self.site_geometry,
            buffer_offsets=self._buffer_offsets,
        )

    def apply_14d_evaluation_reports(
        self,
        rep_wk: contracts.ZoneEvaluationReport,
        rep_kt: contracts.ZoneEvaluationReport,
        *,
        expected_param_epoch: int | None = None,
    ) -> bool:
        """Applies newly computed 14-day evaluation reports and refreshes cache."""
        if (
            expected_param_epoch is not None
            and expected_param_epoch != self._param_epoch
        ):
            return False
        self._zones["wk"].eval_report = rep_wk
        self._zones["kantoor"].eval_report = rep_kt
        self._refresh_cached_snapshots()
        return True

    def refresh_14d_evaluation(
        self,
        columns: Mapping[str, Sequence[float | int]],
    ) -> dict[contracts.ZoneId, contracts.ZoneEvaluationReport]:
        """Re-evaluates 14-day multi-regime open-loop hindcast for `wk` & `kantoor`."""
        rep_wk, rep_kt = self.compute_14d_evaluation_reports(columns)
        self.apply_14d_evaluation_reports(rep_wk, rep_kt)
        return {
            "wk": rep_wk,
            "kantoor": rep_kt,
        }

    def build_fit_report(
        self,
        columns: Mapping[str, Sequence[float | int]],
    ) -> dict[str, Any]:
        """Builds the in-memory `fit_report` dictionary for diagnostic export."""
        ts_seq = columns.get("ts_utc", ())
        n_rows = len(ts_seq)
        if n_rows >= evaluation.SPINUP_48H_STEPS and any(
            self._zones[z].eval_report is None for z in _ZONE_IDS
        ):
            self.refresh_14d_evaluation(columns)

        prev_snap = self.snapshot_stack[-1] if self.snapshot_stack else None
        zones_payload = {
            zone: {
                "parameters_active": self._zones[zone].params.to_dict(),
                "posterior_std": dict(self._zones[zone].posterior_std),
                "correlation_matrix": dict(self._zones[zone].corr),
                "collinearity_warnings": list(self._zones[zone].collinear),
                "bound_warnings": list(self._zones[zone].bound_warnings),
                "parameters_previous_snapshot": (
                    prev_snap.zone(zone).params.to_dict() if prev_snap else None
                ),
                "parameters_day1_prior": _day1_priors_for_zone(zone).to_dict(),
                "evaluation_14d": evaluation.zone_eval_report_to_dict(
                    self._zones[zone].eval_report
                ),
            }
            for zone in _ZONE_IDS
        }
        return {
            "ringbuffer": {
                "n_rows": n_rows,
                "ts_start_utc": int(ts_seq[0]) if n_rows > 0 else None,
                "ts_end_utc": int(ts_seq[-1]) if n_rows > 0 else None,
                "corrupt_chunks_recovered": 0,
            },
            "flow_weights_l_min": dict(self._flow_rates_l_min),
            "k_hx_by_group_w_k": dict(self._k_hx_by_group_w_k),
            "buffer_offsets": self._buffer_offsets.to_dict(),
            "zones": zones_payload,
            "cop_model": {
                "parameters_active": self.cop_params.to_dict(),
                "parameters_day1_prior": priors.DAY1_COP_PARAMS.to_dict(),
                "diagnostics": dict(self.cop_diagnostics),
            },
            "snapshot_stack_depth": len(self.snapshot_stack),
            "calibration_history": list(self.calibration_history),
        }

    # ========================================================================
    # Pure-Python Prediction, Rollout & Horizon-Stepper API
    # ========================================================================
    def predict_live_expected_cop(self, raw_row: Mapping[str, Any]) -> float:
        """Predicts authoritative live expected space-heating COP from `raw_row`."""
        return cop_model.predict_live_expected_cop_from_row(
            self.cop_params,
            raw_row,
            buffer_offsets=self._buffer_offsets,
            lat_deg=self.latitude_deg,
            lon_deg=self.longitude_deg,
        )

    def get_zone_fit_diagnostics(
        self,
        zone: contracts.ZoneId,
    ) -> dict[str, Any]:
        """Returns latest Fisher `1-sigma` std, correlations, and warnings."""
        return self._zones[zone].copy_fit_diagnostics()

    def get_zone_fit_summary(
        self,
        zone: contracts.ZoneId,
    ) -> dict[str, Any]:
        """Returns a complete JSON-safe diagnostic fit summary for `zone`."""
        rt = self._zones[zone]
        snap = self.get_zone_snapshot(zone)
        report = rt.eval_report
        day1_priors = _day1_priors_for_zone(zone)

        rmse_val: float | None = None
        overall_dict: dict[str, Any] = {}
        regime_dict: dict[str, Any] = {}
        if report is not None:
            if primitives.is_finite_float(report.overall_6h.rmse_end_c):
                rmse_val = float(report.overall_6h.rmse_end_c)
            overall_dict = primitives.to_jsonable(dataclasses.asdict(report.overall_6h))
            regime_dict = {
                name: primitives.to_jsonable(dataclasses.asdict(metrics))
                for name, metrics in report.by_regime.items()
            }
        if rmse_val is None and primitives.is_finite_float(snap.rmse_6h_c):
            rmse_val = float(snap.rmse_6h_c)

        return {
            "rmse_6h_c": rmse_val,
            "params": snap.params,
            "parameters_active": primitives.to_jsonable(snap.params.to_dict()),
            "parameters_day1_prior": primitives.to_jsonable(day1_priors.to_dict()),
            "eval_report": report,
            "overall_6h": overall_dict,
            "regime_rmses": regime_dict,
            "fisher_1sigma_std": primitives.to_jsonable(dict(rt.posterior_std)),
            "correlation_matrix": primitives.to_jsonable(
                {k: dict(v) for k, v in rt.corr.items()}
            ),
            "collinearity_warnings": list(rt.collinear),
            "bound_warnings": list(rt.bound_warnings),
            "last_calibration": _latest_zone_calibration_summary(
                self.calibration_history, zone
            ),
            "recent_calibration_history": primitives.to_jsonable(
                list(self.calibration_history[-8:])
            ),
        }

    def get_zone_snapshot(
        self,
        zone: contracts.ZoneId,
    ) -> contracts.ZoneSnapshot:
        """Returns O(1) immutable `ZoneSnapshot` for `zone`."""
        rt = self._zones[zone]
        if rt.cached_snapshot is not None:
            return rt.cached_snapshot
        snap = self._build_snapshot(zone)
        rt.cached_snapshot = snap
        return snap

    def _planning_snapshot(self) -> TwinPlanningSnapshot:
        """Returns cached frozen `TwinPlanningSnapshot`, rebuilding if stale."""
        wk = self._zones["wk"]
        kt = self._zones["kantoor"]
        guard = (
            self._param_epoch,
            self._last_ts_utc,
            wk.estimator.state,
            kt.estimator.state,
            wk.params,
            kt.params,
            self.cop_params,
            self._buffer_offsets,
            self.hydraulics.gamma_cal,
        )
        snap = self._cached_planning_snapshot
        if snap is not None and self._planning_snapshot_guard == guard:
            return snap
        snap = TwinPlanningSnapshot(
            snap_wk=self._build_snapshot("wk"),
            snap_kt=self._build_snapshot("kantoor"),
            cop_params=self.cop_params,
            buffer_offsets=self._buffer_offsets,
            param_epoch=int(self._param_epoch),
            gamma_cal=float(self.hydraulics.gamma_cal),
            flow_rates_l_min=self._flow_rates_l_min,
            k_hx_by_group_w_k=self.hydraulics.k_hx_by_group_w_k,
            t_floor_proxy_c=self.hydraulics.t_floor_proxy_c,
            interfloor_cache=self._interfloor_cache,
            lat_deg=float(self.latitude_deg),
            lon_deg=float(self.longitude_deg),
            pv_peak_kwp=float(self.pv_peak_kwp),
            pv_tilt_deg=float(self.pv_tilt_deg),
            pv_azimuth_deg=float(self.pv_azimuth_deg),
        )
        self._cached_planning_snapshot = snap
        self._planning_snapshot_guard = guard
        return snap

    def update_pv_geometry(
        self,
        pv_peak_kwp: float | None = None,
        pv_tilt_deg: float | None = None,
        pv_azimuth_deg: float | None = None,
    ) -> None:
        """Updates PV array geometry and invalidates cached planning snapshot."""
        if primitives.is_finite_float(pv_peak_kwp) and float(pv_peak_kwp) > 0.0:
            self.pv_peak_kwp = float(pv_peak_kwp)
        if (
            primitives.is_finite_float(pv_tilt_deg)
            and 0.0 <= float(pv_tilt_deg) <= 90.0
        ):
            self.pv_tilt_deg = float(pv_tilt_deg)
        if (
            primitives.is_finite_float(pv_azimuth_deg)
            and 0.0 <= float(pv_azimuth_deg) <= 360.0
        ):
            self.pv_azimuth_deg = float(pv_azimuth_deg)
        self._cached_planning_snapshot = None
        self._planning_snapshot_guard = None

    def update_flow_rates(self, flow_rates_l_min: Mapping[str, float]) -> None:
        """Updates manifold rotameter flow rates [L/min] from HA OptionsFlow."""
        for k, v in flow_rates_l_min.items():
            self._flow_rates_l_min[str(k)] = float(v)
        self.hydraulics.update_flow_rates(self._flow_rates_l_min)
        self._k_hx_by_group_w_k = dict(self.hydraulics.k_hx_by_group_w_k)
        for zone in _ZONE_IDS:
            rt = self._zones[zone]
            rt.set_params(
                dataclasses.replace(rt.params, k_hx_w_k=self._k_hx_by_group_w_k[zone])
            )
        self._param_epoch += 1
        self._refresh_cached_snapshots()

    # ========================================================================
    # Persistence (`betonbatterij.state`)
    # ========================================================================
    def to_state_dict(self, *, include_episode_bank: bool = True) -> dict[str, Any]:
        """Serializes complete engine state for `betonbatterij.state` Store."""
        raw_state: dict[str, Any] = {
            "last_ts_utc": self._last_ts_utc,
            "hm_ema_c": self._hm_ema_c,
            "interfloor_cache": {
                k: [float(v[0]), int(v[1])] for k, v in self._interfloor_cache.items()
            },
            "desk_state_kantoor": dict(self._desk_state_kantoor),
            "flow_rates_l_min": dict(self._flow_rates_l_min),
            "k_hx_by_group_w_k": dict(self._k_hx_by_group_w_k),
            "buffer_offsets": self._buffer_offsets.to_dict(),
            "hydraulics": self.hydraulics.to_dict(),
            "cop_params": self.cop_params.to_dict(),
            "cop_diagnostics": dict(self.cop_diagnostics),
            "calibration_history": [dict(entry) for entry in self.calibration_history],
            "snapshot_stack": [snap.to_dict() for snap in self.snapshot_stack],
        }
        for zone in _ZONE_IDS:
            rt = self._zones[zone]
            raw_state[f"params_{zone}"] = rt.params.to_dict()
            raw_state[f"estimator_{zone}"] = rt.estimator.to_dict()
            raw_state[f"hindcast_{zone}"] = rt.hindcast.to_dict()
            raw_state[f"eval_report_{zone}"] = evaluation.zone_eval_report_to_dict(
                rt.eval_report
            )
            raw_state[f"last_q_fh_{zone}_w"] = rt.last_q_fh_w
            raw_state[f"last_t_air_meas_{zone}_c"] = rt.last_t_air_meas_c
            raw_state[f"posterior_std_{zone}"] = dict(rt.posterior_std)
            raw_state[f"corr_{zone}"] = {k: dict(v) for k, v in rt.corr.items()}
            raw_state[f"collinear_{zone}"] = list(rt.collinear)
            raw_state[f"bound_warnings_{zone}"] = list(rt.bound_warnings)

        sanitized: dict[str, Any] = primitives.to_jsonable(raw_state)
        if include_episode_bank:
            sanitized["episode_bank"] = self.episode_bank.to_dict()
        return sanitized

    def _load_telemetry(self, data: Mapping[str, Any]) -> None:
        """Restores scalar telemetry caches, rotameter flows, and group `K_hx`."""
        ts_raw = data.get("last_ts_utc")
        if primitives.is_finite_float(ts_raw):
            self._last_ts_utc = int(ts_raw)
        if "hm_ema_c" in data:
            hm_raw = data["hm_ema_c"]
            self._hm_ema_c = (
                float(hm_raw) if primitives.is_finite_float(hm_raw) else None
            )

        raw_ic = data.get("interfloor_cache")
        if isinstance(raw_ic, Mapping):
            self._interfloor_cache = {
                str(k): (float(pair[0]), int(pair[1]))
                for k, pair in raw_ic.items()
                if isinstance(pair, Sequence)
                and not isinstance(pair, (str, bytes, bytearray))
                and len(pair) == 2
                and primitives.is_finite_float(pair[0])
                and primitives.is_finite_float(pair[1])
            }

        raw_desk = data.get("desk_state_kantoor")
        if isinstance(raw_desk, Mapping):
            self._desk_state_kantoor = dict(raw_desk)

        flow_map = _parse_finite_float_map(data.get("flow_rates_l_min"))
        if flow_map is not None:
            self._flow_rates_l_min.update(flow_map)

        khx_map = _parse_finite_float_map(data.get("k_hx_by_group_w_k"))
        if khx_map is not None:
            self._k_hx_by_group_w_k.update(khx_map)

    def _load_zones(self, data: Mapping[str, Any]) -> None:
        """Restores per-zone parameters, estimators, hindcasts, and diagnostics."""
        for zone in _ZONE_IDS:
            rt = self._zones[zone]
            raw_params = data.get(f"params_{zone}")
            if isinstance(raw_params, Mapping):
                params = _sync_fixed_zone_params(
                    zone,
                    contracts.ZoneParameters.from_dict(
                        raw_params, defaults=_day1_priors_for_zone(zone)
                    ),
                )
                rt.params = params
                self._k_hx_by_group_w_k[zone] = params.k_hx_w_k

            raw_est = data.get(f"estimator_{zone}")
            if isinstance(raw_est, Mapping):
                rt.estimator = zoh_kalman.ZoneKalmanEstimator.from_dict(raw_est)
            rt.estimator.params = rt.params

            raw_hind = data.get(f"hindcast_{zone}")
            if isinstance(raw_hind, Mapping):
                rt.hindcast = evaluation.LiveHindcastTracker.from_dict(raw_hind)

            if f"eval_report_{zone}" in data:
                rt.eval_report = evaluation.zone_eval_report_from_dict(
                    data[f"eval_report_{zone}"]
                )
            if f"last_q_fh_{zone}_w" in data:
                rt.last_q_fh_w = (
                    primitives.parse_finite_float(data[f"last_q_fh_{zone}_w"]) or 0.0
                )
            if f"last_t_air_meas_{zone}_c" in data:
                m_raw = data[f"last_t_air_meas_{zone}_c"]
                rt.last_t_air_meas_c = (
                    float(m_raw) if primitives.is_finite_float(m_raw) else None
                )

            std_map = _parse_finite_float_map(data.get(f"posterior_std_{zone}"))
            if std_map is not None:
                rt.posterior_std = std_map
            corr_map = _parse_nested_float_map(data.get(f"corr_{zone}"))
            if corr_map is not None:
                rt.corr = corr_map
            col_list = _parse_str_list(data.get(f"collinear_{zone}"))
            if col_list is not None:
                rt.collinear = col_list
            bw_list = _parse_str_list(data.get(f"bound_warnings_{zone}"))
            if bw_list is not None:
                rt.bound_warnings = bw_list

    def load_state_dict(self, data: Mapping[str, Any]) -> None:
        """Restores complete engine state from `betonbatterij.state` dict."""
        if not data:
            return
        self._load_telemetry(data)
        self._load_zones(data)

        raw_hyd = data.get("hydraulics")
        if "buffer_offsets" in data:
            self._buffer_offsets = contracts.BufferSensorOffsets.from_dict(
                data.get("buffer_offsets"), defaults=priors.DAY1_BUFFER_OFFSETS
            )
        elif isinstance(raw_hyd, Mapping) and isinstance(
            raw_hyd.get("buffer_offsets"), Mapping
        ):
            self._buffer_offsets = contracts.BufferSensorOffsets.from_dict(
                raw_hyd.get("buffer_offsets"), defaults=priors.DAY1_BUFFER_OFFSETS
            )

        if isinstance(raw_hyd, Mapping):
            self.hydraulics = hydraulics.HydraulicModel.from_dict(
                raw_hyd,
                flow_rates_l_min=self._flow_rates_l_min,
                k_hx_by_group_w_k=self._k_hx_by_group_w_k,
                buffer_offsets=self._buffer_offsets,
            )
        else:
            self.hydraulics.update_flow_rates(self._flow_rates_l_min)
            self.hydraulics.update_k_hx(self._k_hx_by_group_w_k)
            self.hydraulics.update_buffer_offsets(self._buffer_offsets)

        if "cop_params" in data:
            self.cop_params = contracts.CopParameters.from_dict(
                data.get("cop_params"), defaults=priors.DAY1_COP_PARAMS
            )
        raw_bank = data.get("episode_bank")
        if isinstance(raw_bank, Mapping):
            self.episode_bank = episode_bank_mod.SeasonalEpisodeBank.from_dict(raw_bank)
        raw_cop_diag = data.get("cop_diagnostics")
        if isinstance(raw_cop_diag, Mapping):
            self.cop_diagnostics = dict(raw_cop_diag)
        raw_cal_history = data.get("calibration_history")
        if isinstance(raw_cal_history, Sequence) and not isinstance(
            raw_cal_history, (str, bytes, bytearray)
        ):
            self.calibration_history = list(raw_cal_history)[-MAX_CALIBRATION_HISTORY:]
        raw_stack = data.get("snapshot_stack")
        if isinstance(raw_stack, Sequence) and not isinstance(
            raw_stack, (str, bytes, bytearray)
        ):
            self.snapshot_stack = collections.deque(
                (
                    ParameterSnapshot.from_dict(
                        snap, default_flow_rates_l_min=self._flow_rates_l_min
                    )
                    for snap in raw_stack[-SNAPSHOT_STACK_MAX_DEPTH:]
                    if isinstance(snap, Mapping)
                ),
                maxlen=SNAPSHOT_STACK_MAX_DEPTH,
            )

        self._param_epoch += 1
        self._refresh_cached_snapshots()
