"""Zone thermal MAP calibration, steady-state `K_hx` fitting, and holdout gate.

Owns:
- Steady-state floor pipe conductance calibration (`calibrate_k_hx_robust`),
- Autonomous seasonal & cooling gate (`check_seasonal_calibration_gate`), and
- Joint multi-horizon trajectory MAP calibration with out-of-sample holdout
  acceptance gating (`calibrate_zone`).

Uses `huber_lm.py` for Box-Projected Huber-LM optimization, `episode_bank.py`
for regime window mining and 365-day seasonal replay, `preprocessing.HistoryCache`
for shared history reuse, and `evaluation.py` for holdout hindcast scoring.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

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
    episode_bank as episode_bank_mod,
)
from . import (
    evaluation,
    huber_lm,
    hydraulics,
    kalman_tape,
    preprocessing,
    priors,
)

FISHER_GATE_REL_THRESHOLD: float = 0.05  # Min Fisher info vs Day-1 precision
RESIDUAL_SIGMA_C: float = 0.08  # Trajectory measurement noise scale [K]
MIN_REGIME_VETO_WINDOWS: int = 5  # Min windows before sub-regime can veto


@dataclasses.dataclass(frozen=True, slots=True)
class CalibrationBaseline:
    """Pre-calibration baseline hydraulics/offsets for holdout comparison."""

    old_k_hx_by_group: Mapping[str, float] | None = None
    old_buffer_offsets: contracts.BufferSensorOffsets | None = None
    khx_already_damped: bool = False


# ============================================================================
# 1. Robust Pipe Heat Transfer (`K_hx`) Calibration & Seasonal Gate
# ============================================================================
def _weighted_median_and_trimmed_mean(
    values: Sequence[float],
    weights: Sequence[float],
    trim_lo: float = 0.15,
    trim_hi: float = 0.85,
) -> float:
    """Returns `0.5 * weighted_median + 0.5 * trimmed_mean_[15%, 85%]`."""
    pairs = sorted(
        ((float(v), max(1e-9, float(w))) for v, w in zip(values, weights, strict=True)),
        key=lambda x: x[0],
    )
    tot_w = sum(w for _, w in pairs)
    if tot_w <= 0.0:
        return float(values[0])

    half_w = 0.5 * tot_w
    cum = 0.0
    w_med = pairs[-1][0]
    for val, w in pairs:
        cum += w
        if cum >= half_w:
            w_med = val
            break

    lo_w = trim_lo * tot_w
    hi_w = trim_hi * tot_w
    trim_num = 0.0
    trim_den = 0.0
    c0 = 0.0
    for val, w in pairs:
        c1 = c0 + w
        ov = min(c1, hi_w) - max(c0, lo_w)
        if ov > 0.0:
            trim_num += val * ov
            trim_den += ov
        c0 = c1

    w_trim = (trim_num / trim_den) if trim_den > 1e-12 else w_med
    return 0.5 * w_med + 0.5 * w_trim


def _finite_col_val(
    columns: Mapping[str, Sequence[float | int]],
    key: str,
    idx: int,
    default: float,
) -> float:
    """Reads a finite float from `columns[key][idx]`, falling back cleanly."""
    seq = columns.get(key)
    if seq is None or idx >= len(seq):
        return default
    return float(seq[idx]) if primitives.is_finite_float(seq[idx]) else default


def _opt_col_temp(
    columns: Mapping[str, Sequence[float | int]],
    key: str,
    idx: int,
) -> float | None:
    """Reads an optional finite temperature from `columns[key][idx]`."""
    seq = columns.get(key)
    if seq is None or idx >= len(seq):
        return None
    return primitives.opt_float(seq[idx])


def _extract_group_valves(
    hist: preprocessing.PreprocessedHistory,
    columns: Mapping[str, Sequence[float | int]],
    idx: int,
) -> dict[str, float]:
    """Returns effective valve openings `u_eff` across all 10 hydraulic groups."""
    return {
        "wk": hist.u_eff_wk[idx],
        "gang": hist.u_eff_wk[idx],
        "slaapkamer": min(
            1.0, max(0.0, _finite_col_val(columns, "u_eff_slaapkamer", idx, 0.0))
        ),
        "badkamer": min(
            1.0, max(0.0, _finite_col_val(columns, "u_eff_badkamer", idx, 0.0))
        ),
        "werkkamer_1e": min(
            1.0,
            max(0.0, _finite_col_val(columns, "u_eff_werkkamer_1e", idx, 0.0)),
        ),
        "kamer_1e_midden": min(
            1.0,
            max(
                0.0,
                _finite_col_val(columns, "u_eff_kamer_1e_midden", idx, 0.0),
            ),
        ),
        "kamer_1e_zuid": min(
            1.0,
            max(0.0, _finite_col_val(columns, "u_eff_kamer_1e_zuid", idx, 0.0)),
        ),
        "kantoor": hist.u_eff_kt[idx],
        "badkamer_boven": min(
            1.0,
            max(0.0, _finite_col_val(columns, "u_eff_badkamer_boven", idx, 0.0)),
        ),
        "logeerkamer": min(
            1.0,
            max(0.0, _finite_col_val(columns, "u_eff_logeerkamer", idx, 0.0)),
        ),
    }


def _estimate_group_floor_temp(
    group_name: str,
    idx: int,
    tf_wk: Sequence[float],
    tf_kt: Sequence[float],
    columns: Mapping[str, Sequence[float | int]],
) -> float:
    """Returns slab temperature estimate [°C] for hydraulic group `group_name`."""
    if group_name == "wk":
        return tf_wk[idx]
    if group_name == "gang":
        return tf_wk[idx] - 0.5
    if group_name == "kantoor":
        return tf_kt[idx]
    col_name = f"t_air_{group_name}_c"
    t_room = _finite_col_val(columns, col_name, idx, 18.0)
    return t_room + 0.5


def _collect_steady_khx_steps(
    hist: preprocessing.PreprocessedHistory,
    columns: Mapping[str, Sequence[float | int]],
    buffer_offsets: contracts.BufferSensorOffsets,
) -> tuple[list[int], dict[int, float]]:
    """Collects steady `18..25 Hz` room-heating steps and calorimetric powers."""
    n = hist.n_rows
    steady_indices: list[int] = []
    q_sec_cal_map: dict[int, float] = {}
    run_len = 0
    is_lts = hist.is_lts_row if len(hist.is_lts_row) == n else [False] * n
    missing_prim = (
        hist.missing_prim_th if len(hist.missing_prim_th) == n else [False] * n
    )
    top_off = float(buffer_offsets.buf_top_offset_c)
    bot_off = float(buffer_offsets.buf_bot_offset_c)

    for k in range(n):
        if is_lts[k] or missing_prim[k]:
            run_len = 0
            continue
        fl = hist.flags[k]
        room_active = (
            (fl & const.FLAG_DHW_TANK) == 0
            and (fl & const.FLAG_Z1_OFF_HARVEST) == 0
            and (fl & const.FLAG_DEFROST_WP) == 0
            and (fl & episode_bank_mod.SUMMER_OR_COOLING_FLAGS) == 0
            and not hist.cooling_or_tail[k]
            and hist.f_comp_hz[k] >= 10.0
        )
        if not room_active:
            run_len = 0
            continue
        run_len += 1

        if (
            run_len < 8
            or not (18.0 <= hist.f_comp_hz[k] <= 25.0)
            or hist.u_pump_sec[k] < 0.99
        ):
            continue

        top_s_raw = _opt_col_temp(columns, "t_buf_top_start_c", k)
        top_e_raw = _opt_col_temp(columns, "t_buf_top_end_c", k)
        top_s = top_s_raw + top_off if top_s_raw is not None else hist.t_buf_top_c[k]
        top_e = top_e_raw + top_off if top_e_raw is not None else hist.t_buf_top_c[k]
        if abs(top_e - top_s) > 0.25:
            continue

        bot_s_raw = _opt_col_temp(columns, "t_buf_bot_start_c", k)
        bot_e_raw = _opt_col_temp(columns, "t_buf_bot_end_c", k)
        bot_s = (
            bot_s_raw + bot_off if bot_s_raw is not None else hist.t_buf_bot_cal_c[k]
        )
        bot_e = (
            bot_e_raw + bot_off if bot_e_raw is not None else hist.t_buf_bot_cal_c[k]
        )
        t_mean_s = 0.5 * (top_s + bot_s)
        t_mean_e = 0.5 * (top_e + bot_e)
        q_cal = hist.p_prim_th_w[k] - building.C_BUF_J_K * (t_mean_e - t_mean_s) / max(
            60.0, hist.dt_s[k]
        )
        if not math.isfinite(q_cal) or q_cal <= 400.0:
            continue

        steady_indices.append(k)
        q_sec_cal_map[k] = q_cal

    return steady_indices, q_sec_cal_map


def _calibrate_wk_khx_pass(
    hist: preprocessing.PreprocessedHistory,
    columns: Mapping[str, Sequence[float | int]],
    steady_indices: Sequence[int],
    q_sec_cal_map: Mapping[int, float],
    tf_wk: Sequence[float],
    tf_kt: Sequence[float],
    out_khx: dict[str, float],
    scaled_day1_wk: float,
    gang_to_wk_ratio: float,
    clamp_fn: Callable[[str, float], float],
) -> None:
    """Pass 1: Calibrates `wk` (+ `gang`) preferring BG-solo steady 20 Hz steps."""
    wk_solo_vals: list[float] = []
    wk_solo_wts: list[float] = []
    wk_mix_vals: list[float] = []
    wk_mix_wts: list[float] = []

    for k in steady_indices:
        if hist.u_eff_wk[k] < 0.98:
            continue
        dt_wk = hist.t_sup_sec_c[k] - tf_wk[k]
        if dt_wk < 2.0:
            continue
        uv = _extract_group_valves(hist, columns, k)
        other_u = sum(
            uv[g] for g in const.ALL_HYDRAULIC_GROUPS if g not in ("wk", "gang")
        )
        t_fl_gang = _estimate_group_floor_temp("gang", k, tf_wk, tf_kt, columns)
        dt_gang = max(0.5, hist.t_sup_sec_c[k] - t_fl_gang)
        q_cal = q_sec_cal_map[k]

        if other_u < 0.05:
            denom = (
                hist.u_pump_sec[k]
                * hist.u_eff_wk[k]
                * (dt_wk + gang_to_wk_ratio * dt_gang)
            )
            cand = q_cal / max(0.1, denom)
            if 0.35 * scaled_day1_wk <= cand <= 2.3 * scaled_day1_wk:
                wk_solo_vals.append(cand)
                wk_solo_wts.append(dt_wk * dt_wk)
        elif other_u <= 1.5:
            q_mod_tot = sum(
                hist.u_pump_sec[k]
                * uv[g]
                * out_khx[g]
                * max(
                    0.0,
                    hist.t_sup_sec_c[k]
                    - _estimate_group_floor_temp(g, k, tf_wk, tf_kt, columns),
                )
                for g in const.ALL_HYDRAULIC_GROUPS
            )
            if q_mod_tot > 200.0:
                cand = out_khx["wk"] * (q_cal / q_mod_tot)
                if 0.35 * scaled_day1_wk <= cand <= 2.3 * scaled_day1_wk:
                    wk_mix_vals.append(cand)
                    wk_mix_wts.append(dt_wk * dt_wk)

    if len(wk_solo_vals) >= 6:
        est_wk = _weighted_median_and_trimmed_mean(wk_solo_vals, wk_solo_wts)
        out_khx["wk"] = clamp_fn("wk", est_wk)
        out_khx["gang"] = clamp_fn("gang", out_khx["wk"] * gang_to_wk_ratio)
    elif len(wk_solo_vals) + len(wk_mix_vals) >= 6:
        est_wk = _weighted_median_and_trimmed_mean(
            wk_solo_vals + wk_mix_vals, wk_solo_wts + wk_mix_wts
        )
        out_khx["wk"] = clamp_fn("wk", est_wk)
        out_khx["gang"] = clamp_fn("gang", out_khx["wk"] * gang_to_wk_ratio)


def _calibrate_kt_khx_pass(
    hist: preprocessing.PreprocessedHistory,
    columns: Mapping[str, Sequence[float | int]],
    steady_indices: Sequence[int],
    q_sec_cal_map: Mapping[int, float],
    tf_wk: Sequence[float],
    tf_kt: Sequence[float],
    out_khx: dict[str, float],
    scaled_day1_kt: float,
    clamp_fn: Callable[[str, float], float],
) -> None:
    """Pass 2: Calibrates `kantoor` using updated BG `K_hx`."""
    kt_vals: list[float] = []
    kt_wts: list[float] = []

    for k in steady_indices:
        if hist.u_eff_kt[k] < 0.98:
            continue
        dt_kt = hist.t_sup_sec_c[k] - tf_kt[k]
        if dt_kt < 2.0:
            continue
        uv = _extract_group_valves(hist, columns, k)
        q_cal = q_sec_cal_map[k]
        q_others = sum(
            hist.u_pump_sec[k]
            * uv[g]
            * out_khx[g]
            * max(
                0.0,
                hist.t_sup_sec_c[k]
                - _estimate_group_floor_temp(g, k, tf_wk, tf_kt, columns),
            )
            for g in const.ALL_HYDRAULIC_GROUPS
            if g != "kantoor"
        )
        q_rem = q_cal - q_others
        denom_kt = hist.u_pump_sec[k] * hist.u_eff_kt[k] * dt_kt
        cand_sub = q_rem / max(0.1, denom_kt)

        if 0.35 * scaled_day1_kt <= cand_sub <= 2.3 * scaled_day1_kt:
            kt_vals.append(cand_sub)
            kt_wts.append(dt_kt * dt_kt)
        else:
            q_mod_tot = q_others + denom_kt * out_khx["kantoor"]
            if q_mod_tot > 200.0:
                cand_rat = out_khx["kantoor"] * (q_cal / q_mod_tot)
                if 0.35 * scaled_day1_kt <= cand_rat <= 2.3 * scaled_day1_kt:
                    kt_vals.append(cand_rat)
                    kt_wts.append(dt_kt * dt_kt)

    if len(kt_vals) >= 6:
        est_kt = _weighted_median_and_trimmed_mean(kt_vals, kt_wts)
        out_khx["kantoor"] = clamp_fn("kantoor", est_kt)


def calibrate_k_hx_robust(
    columns: Mapping[str, Sequence[float | int]],
    flow_rates_l_min: Mapping[str, float],
    current_k_hx: Mapping[str, float],
    *,
    site_geometry: contracts.SiteGeometry = building.DEFAULT_SITE_GEOMETRY,
    buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    history_cache: preprocessing.HistoryCache | None = None,
) -> dict[str, float]:
    """Calibrates `K_hx` [W/K] on steady `18..25 Hz` runs (`>= 40 min`, `dT >= 2 K`)."""
    flows = dict(const.DEFAULT_FLOW_RATES_L_MIN)
    flows.update({k: float(v) for k, v in flow_rates_l_min.items()})

    out_khx: dict[str, float] = {
        g: hydraulics.scale_k_hx_eps_ntu(
            priors.DAY1_K_HX_BY_GROUP_W_K[g],
            const.DEFAULT_FLOW_RATES_L_MIN[g],
            flows[g],
        )
        for g in const.ALL_HYDRAULIC_GROUPS
    }
    for g, v in current_k_hx.items():
        out_khx[g] = float(v)

    n = len(columns.get("ts_utc", ()))
    if n < 16:
        return out_khx

    cache = (
        history_cache
        if history_cache is not None
        else preprocessing.HistoryCache(
            columns, flow_rates_l_min=flows, site_geometry=site_geometry
        )
    )
    hist = cache.get(0, n, k_hx_by_group=out_khx, buffer_offsets=buffer_offsets)

    st_wk = kalman_tape.reconstruct_states_tuples(
        hist,
        "wk",
        dataclasses.replace(priors.DAY1_PRIORS_WK, k_hx_w_k=out_khx["wk"]),
    )
    tf_wk = [s[1] for s in st_wk]
    st_kt = kalman_tape.reconstruct_states_tuples(
        hist,
        "kantoor",
        dataclasses.replace(priors.DAY1_PRIORS_KT, k_hx_w_k=out_khx["kantoor"]),
    )
    tf_kt = [s[1] for s in st_kt]

    steady_indices, q_sec_cal_map = _collect_steady_khx_steps(
        hist, columns, buffer_offsets
    )
    if len(steady_indices) < 6:
        return out_khx

    def _scaled_day1_khx(group_name: str) -> float:
        return hydraulics.scale_k_hx_eps_ntu(
            priors.DAY1_K_HX_BY_GROUP_W_K[group_name],
            const.DEFAULT_FLOW_RATES_L_MIN[group_name],
            flows[group_name],
        )

    def _clamp_khx(group_name: str, raw_val: float) -> float:
        scaled_day1_g = _scaled_day1_khx(group_name)
        # Cap by physical heat-exchanger effectiveness (epsilon <= 0.85).
        cap_g = min(
            1.65 * scaled_day1_g,
            0.85 * flows[group_name] * building.WATER_POWER_FACTOR_W_PER_LMIN_K,
        )
        return max(1.0, min(cap_g, max(0.4 * scaled_day1_g, raw_val)))

    gang_to_wk_ratio = flows["gang"] / max(0.2, flows["wk"])
    _calibrate_wk_khx_pass(
        hist,
        columns,
        steady_indices,
        q_sec_cal_map,
        tf_wk,
        tf_kt,
        out_khx,
        _scaled_day1_khx("wk"),
        gang_to_wk_ratio,
        _clamp_khx,
    )
    _calibrate_kt_khx_pass(
        hist,
        columns,
        steady_indices,
        q_sec_cal_map,
        tf_wk,
        tf_kt,
        out_khx,
        _scaled_day1_khx("kantoor"),
        _clamp_khx,
    )
    return out_khx


def check_seasonal_calibration_gate(
    columns: Mapping[str, Sequence[float | int]],
    lat_deg: float = building.LATITUDE_DEG,
    lon_deg: float = building.LONGITUDE_DEG,
    *,
    inhibit_reason: str | None = None,
) -> tuple[bool, str]:
    """Evaluates autonomous seasonal & cooling calibration gate (`mean_7d < 14 °C`)."""
    cleaned_inhibit = str(inhibit_reason).strip() if inhibit_reason is not None else ""
    if cleaned_inhibit:
        return False, f"External inhibit: {cleaned_inhibit}"

    ts_seq = columns.get("ts_utc", ())
    n = len(ts_seq)
    if n < const.STEPS_PER_DAY:
        return False, "Insufficient history (< 24h) for seasonal gate check"

    flags_seq = columns.get("flags")
    ac_mode_seq = columns.get("ac_mode_code")

    start_48h = max(0, n - evaluation.SPINUP_48H_STEPS)
    for k in range(start_48h, n):
        fl = int(flags_seq[k]) if flags_seq is not None and k < len(flags_seq) else 0
        if fl & episode_bank_mod.SUMMER_OR_COOLING_FLAGS:
            return False, "Cooling or summer mode active within the last 48 hours"
        if (
            ac_mode_seq is not None
            and k < len(ac_mode_seq)
            and ac_mode_seq[k] is not None
        ):
            ac_m = float(ac_mode_seq[k])
            if math.isfinite(ac_m) and round(ac_m) in (
                int(const.AC_MODE_COOL),
                int(const.AC_MODE_DRY),
            ):
                return (
                    False,
                    "Split-AC cooling/dry mode active within the last 48 hours",
                )

    start_7d = max(0, n - 7 * const.STEPS_PER_DAY)
    hm_ema: float | None = None
    t_sum = 0.0
    cnt = 0
    for k in range(start_7d, n):
        ts_k = int(ts_seq[k])
        t_dak = _opt_col_temp(columns, "t_out_dak_c", k)
        t_wea = _opt_col_temp(columns, "t_out_weather_c", k)
        t_hm = _opt_col_temp(columns, "t_out_hm_c", k)
        if t_dak is None and t_wea is None and t_hm is None:
            t_dak = _opt_col_temp(columns, "t_out_c", k)
        hm_ema = primitives.update_hm_ema(hm_ema, t_hm)
        t_sum += solar_weather.select_outdoor_temp(
            ts_utc=ts_k,
            t_dak_c=t_dak,
            t_weather_c=t_wea,
            t_hm_ema_c=hm_ema,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
        )
        cnt += 1

    mean_t_out_7d = t_sum / max(1, cnt)
    if mean_t_out_7d >= 14.0:
        return (
            False,
            f"7-day mean outdoor temperature {mean_t_out_7d:.2f} °C "
            f">= 14.0 °C threshold",
        )
    return (
        True,
        f"Seasonal gate open (mean_t_out_7d={mean_t_out_7d:.2f} °C, no cooling in 48h)",
    )


# ============================================================================
# 2. Joint Multi-Horizon Trajectory MAP Calibration + Out-of-Sample Gate
# ============================================================================
def _active_bounds_for_zone(
    zone: contracts.ZoneId,
) -> dict[str, contracts.ParameterBounds]:
    """Returns active parameter box bounds and priors for `zone`."""
    raw = priors.PARAM_BOUNDS_WK if zone == "wk" else priors.PARAM_BOUNDS_KT
    skip = "h_up_w_k" if zone == "wk" else "h_down_w_k"
    return {k: v for k, v in raw.items() if k != skip}


def _apply_theta_to_params(
    base: contracts.ZoneParameters,
    param_names: Sequence[str],
    theta_vals: Sequence[float],
    k_hx_val: float,
) -> contracts.ZoneParameters:
    """Applies optimization vector `theta_vals` and `k_hx_val` onto `base`."""
    updates: dict[str, float] = {
        name: float(val) for name, val in zip(param_names, theta_vals, strict=True)
    }
    updates["k_hx_w_k"] = float(k_hx_val)
    return dataclasses.replace(base, **updates)


def _blend_zone_parameters(
    old_p: contracts.ZoneParameters,
    new_p: contracts.ZoneParameters,
    alpha_new: float,
    *,
    keep_new_khx: bool = False,
) -> contracts.ZoneParameters:
    """Linearly blends `old_p` and `new_p` with weight `alpha_new`."""
    a = min(1.0, max(0.0, alpha_new))
    b = 1.0 - a
    k_hx_blended = (
        new_p.k_hx_w_k if keep_new_khx else (b * old_p.k_hx_w_k + a * new_p.k_hx_w_k)
    )
    return contracts.ZoneParameters(
        c_air_wh_k=old_p.c_air_wh_k,
        c_floor_wh_k=b * old_p.c_floor_wh_k + a * new_p.c_floor_wh_k,
        r_fh_k_kw=b * old_p.r_fh_k_kw + a * new_p.r_fh_k_kw,
        h_loss_w_k=b * old_p.h_loss_w_k + a * new_p.h_loss_w_k,
        h_down_w_k=b * old_p.h_down_w_k + a * new_p.h_down_w_k,
        alpha_sol=old_p.alpha_sol,
        a_sol_m2=b * old_p.a_sol_m2 + a * new_p.a_sol_m2,
        tau_d_h=old_p.tau_d_h,
        eta_ac=b * old_p.eta_ac + a * new_p.eta_ac,
        k_hx_w_k=k_hx_blended,
        h_up_w_k=b * old_p.h_up_w_k + a * new_p.h_up_w_k,
    )


def _sample_rollout_steps(regime: str, length_steps: int) -> list[int]:
    """Returns subsampled trajectory evaluation steps within a window."""
    stride = 2 if regime == "ac" else 6
    pts = list(range(stride, length_steps + 1, stride))
    if not pts or pts[-1] != length_steps:
        pts.append(length_steps)
    return pts


def _make_rejected_outcome(
    zone: contracts.ZoneId,
    reason: str,
    mode: Literal["manual", "auto_weekly"],
    ts_now: int,
    current_params: contracts.ZoneParameters,
    active_bounds: Mapping[str, contracts.ParameterBounds],
    param_names: Sequence[str],
    rep: contracts.ZoneEvaluationReport,
) -> contracts.CalibrationZoneOutcome:
    """Builds a no-op rejected `CalibrationZoneOutcome` preserving `current_params`."""
    return contracts.CalibrationZoneOutcome(
        zone=zone,
        accepted=False,
        reason=reason,
        mode=mode,
        ts_utc=ts_now,
        params_old=current_params,
        params_map_raw=current_params,
        params_candidate=current_params,
        params_applied=current_params,
        posterior_std={k: active_bounds[k].prior_std for k in param_names},
        correlation_matrix={
            k: {m: (1.0 if k == m else 0.0) for m in param_names} for k in param_names
        },
        collinearity_warnings=[],
        holdout_before=rep,
        holdout_after=rep,
    )


def _load_external_episode_tapes(
    episode_bank: episode_bank_mod.SeasonalEpisodeBank | None,
    zone: contracts.ZoneId,
    train_start_ts: int,
    holdout_start_ts: int,
    current_params: contracts.ZoneParameters,
    flow_rates_l_min: Mapping[str, float] | None,
    k_hx_by_group: Mapping[str, float] | None,
    site_geometry: contracts.SiteGeometry,
    buffer_offsets: contracts.BufferSensorOffsets,
) -> list[tuple[episode_bank_mod.StoredEpisode, kalman_tape.PrecomputedZoneTape]]:
    """Loads non-overlapping seasonal episode tapes with zero holdout leakage."""
    ext_episodes: list[
        tuple[episode_bank_mod.StoredEpisode, kalman_tape.PrecomputedZoneTape]
    ] = []
    if episode_bank is None:
        return ext_episodes
    for ep in episode_bank.get_episodes(zone):
        if ep.end_ts_utc >= holdout_start_ts:
            continue
        if ep.end_ts_utc >= train_start_ts and ep.start_ts_utc < holdout_start_ts:
            continue
        ep_hist = preprocessing.preprocess_history_columns(
            ep.columns,
            flow_rates_l_min=flow_rates_l_min,
            k_hx_by_group=k_hx_by_group,
            eta_ac_ref=current_params.eta_ac,
            lat_deg=site_geometry.latitude_deg,
            lon_deg=site_geometry.longitude_deg,
            buffer_offsets=buffer_offsets,
            pv_geometry=site_geometry.pv_geometry,
        )
        if ep_hist.n_rows > ep.spinup_steps + 12:
            ext_episodes.append((ep, kalman_tape.get_zone_tape(ep_hist, zone)))
    return ext_episodes


def _check_heating_regime_veto(
    m_before: contracts.RegimeHindcastMetrics,
    m_after: contracts.RegimeHindcastMetrics,
    j_before: float | None,
    j_after: float | None,
) -> str | None:
    """Returns rejection reason if `heating_and_coast` degraded, else `None`.

    Active heating/coasting errors directly mis-time EPEX charging, so this
    regime enforces tighter `J_eval` (`+0.010 °C`) and `RMSE_end` (`+0.015 °C`)
    caps than passive regimes (`+0.030 °C`), plus a 2-tier `|bias_end|` veto:
    drift > +0.03 °C is rejected unconditionally above `0.35 °C`, and rejected
    above `0.15 °C` unless `heating_and_coast` or overall `J_eval` improved by
    at least `0.05 °C`.
    """
    if (
        m_before.j_eval_c is not None
        and m_after.j_eval_c is not None
        and m_after.j_eval_c > m_before.j_eval_c + 0.010
    ):
        diff_j = m_after.j_eval_c - m_before.j_eval_c
        return (
            f"Regime 'heating_and_coast' J_eval degraded by "
            f"+{diff_j:.4f} °C (> +0.010 °C)"
        )
    if (
        m_before.rmse_end_c is not None
        and m_after.rmse_end_c is not None
        and m_after.rmse_end_c > m_before.rmse_end_c + 0.015
    ):
        diff_r = m_after.rmse_end_c - m_before.rmse_end_c
        return (
            f"Regime 'heating_and_coast' RMSE_end degraded by "
            f"+{diff_r:.4f} °C (> +0.015 °C)"
        )
    if (
        m_before.bias_end_c is not None
        and m_after.bias_end_c is not None
        and abs(m_after.bias_end_c) > abs(m_before.bias_end_c) + 0.03
    ):
        abs_b_before = abs(m_before.bias_end_c)
        abs_b_after = abs(m_after.bias_end_c)
        hc_j_gain = (
            (m_before.j_eval_c - m_after.j_eval_c)
            if (m_before.j_eval_c is not None and m_after.j_eval_c is not None)
            else 0.0
        )
        ov_j_gain = (
            (j_before - j_after)
            if (j_before is not None and j_after is not None)
            else 0.0
        )
        if abs_b_after > 0.35 or (
            abs_b_after > 0.15 and hc_j_gain < 0.05 and ov_j_gain < 0.05
        ):
            return (
                f"Regime 'heating_and_coast' |bias_end| degraded "
                f"({abs_b_before:.4f} -> {abs_b_after:.4f} °C)"
            )
    return None


def _evaluate_holdout_acceptance(
    holdout_before: contracts.ZoneEvaluationReport,
    holdout_after: contracts.ZoneEvaluationReport,
) -> tuple[bool, list[str]]:
    """Checks overall holdout `J_eval` and per-regime degradation vetoes."""
    reject_reasons: list[str] = []
    j_before = holdout_before.overall_6h.j_eval_c
    j_after = holdout_after.overall_6h.j_eval_c
    if j_before is None or j_after is None:
        reject_reasons.append(
            "Insufficient clean holdout windows to verify candidate parameters"
        )
        return False, reject_reasons
    if j_after > j_before + 1e-6:
        reject_reasons.append(
            f"Holdout J_eval degraded ({j_after:.4f} °C > {j_before:.4f} °C)"
        )

    for reg_key, m_before in holdout_before.by_regime.items():
        m_after = holdout_after.by_regime.get(reg_key)
        if (
            m_after is None
            or m_before.n_windows < MIN_REGIME_VETO_WINDOWS
            or m_after.n_windows < MIN_REGIME_VETO_WINDOWS
        ):
            continue
        if reg_key == "heating_and_coast":
            veto = _check_heating_regime_veto(m_before, m_after, j_before, j_after)
            if veto is not None:
                reject_reasons.append(veto)
            continue
        if (
            m_before.rmse_end_c is not None
            and m_after.rmse_end_c is not None
            and (m_after.rmse_end_c - m_before.rmse_end_c) > 0.03
        ):
            diff_r = m_after.rmse_end_c - m_before.rmse_end_c
            reject_reasons.append(
                f"Regime '{reg_key}' RMSE_end degraded by +{diff_r:.4f} °C (> +0.03 °C)"
            )
        elif (
            m_before.j_eval_c is not None
            and m_after.j_eval_c is not None
            and (m_after.j_eval_c - m_before.j_eval_c) > 0.03
        ):
            diff_j = m_after.j_eval_c - m_before.j_eval_c
            reject_reasons.append(
                f"Regime '{reg_key}' J_eval degraded by +{diff_j:.4f} °C (> +0.03 °C)"
            )

    return not reject_reasons, reject_reasons


def _build_calibration_diagnostics(
    param_names: Sequence[str],
    fit_param_names: Sequence[str],
    active_bounds: Mapping[str, contracts.ParameterBounds],
    sol: huber_lm.SolverResult,
    params_applied: contracts.ZoneParameters,
) -> tuple[
    dict[str, float],
    dict[str, dict[str, float]],
    list[str],
    list[str],
]:
    """Formats posterior std, correlation matrix, collinearity, and bound warnings."""
    fit_idx_map = {name: i for i, name in enumerate(fit_param_names)}
    post_std_dict: dict[str, float] = {
        name: round(
            sol.posterior_std[fit_idx_map[name]]
            if name in fit_idx_map
            else active_bounds[name].prior_std,
            6,
        )
        for name in param_names
    }

    corr_dict: dict[str, dict[str, float]] = {}
    for name_i in param_names:
        row_corr: dict[str, float] = {}
        for name_j in param_names:
            if name_i == name_j:
                row_corr[name_j] = 1.0
            elif name_i in fit_idx_map and name_j in fit_idx_map:
                row_corr[name_j] = round(
                    sol.correlation_matrix[fit_idx_map[name_i]][fit_idx_map[name_j]],
                    4,
                )
            else:
                row_corr[name_j] = 0.0
        corr_dict[name_i] = row_corr

    collin_warns = [
        f"High collinearity between {fit_param_names[i]} and "
        f"{fit_param_names[j]}: rho={rho:.3f}"
        for i, j, rho in sol.collinearity_pairs
    ]

    bound_warns: list[str] = []
    for name in param_names:
        b = active_bounds[name]
        val_applied = float(getattr(params_applied, name))
        tol_b = 1e-3 * (b.upper - b.lower)
        if val_applied <= b.lower + tol_b:
            bound_warns.append(
                f"{name} at lower bound ({val_applied:.4g} <= {b.lower:.4g})"
            )
        elif val_applied >= b.upper - tol_b:
            bound_warns.append(
                f"{name} at upper bound ({val_applied:.4g} >= {b.upper:.4g})"
            )

    return post_std_dict, corr_dict, collin_warns, bound_warns


def _partition_excited_params(
    param_names: Sequence[str],
    reg_counts: Mapping[str, int],
    current_params: contracts.ZoneParameters,
    active_bounds: Mapping[str, contracts.ParameterBounds],
) -> tuple[list[str], dict[str, float]]:
    """Splits parameters into excited ones to fit and unexcited ones to freeze."""
    min_windows_by_param = {"eta_ac": ("ac", 4), "a_sol_m2": ("solar", 2)}
    fit_names: list[str] = []
    frozen: dict[str, float] = {}
    for name in param_names:
        gate = min_windows_by_param.get(name)
        if gate is not None and reg_counts.get(gate[0], 0) < gate[1]:
            bnd = active_bounds[name]
            frozen[name] = min(
                bnd.upper, max(bnd.lower, float(getattr(current_params, name)))
            )
        else:
            fit_names.append(name)
    return fit_names, frozen


def _fit_zone_map_parameters(
    hist_train: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
    current_params: contracts.ZoneParameters,
    cand_khx: float,
    train_windows: Sequence[episode_bank_mod.TrainingWindow],
    ext_episodes: Sequence[
        tuple[episode_bank_mod.StoredEpisode, kalman_tape.PrecomputedZoneTape]
    ],
    active_bounds: Mapping[str, contracts.ParameterBounds],
    param_names: Sequence[str],
) -> tuple[contracts.ZoneParameters, list[str], huber_lm.SolverResult]:
    """Runs Box-Projected Huber-LM trajectory MAP fit with Fisher gating."""
    reg_counts: dict[str, int] = {"night": 0, "heat": 0, "solar": 0, "ac": 0}
    for w in train_windows:
        reg_counts[w.regime] = reg_counts.get(w.regime, 0) + 1
    for ep, _ in ext_episodes:
        reg_counts[ep.regime] = reg_counts.get(ep.regime, 0) + 1

    fit_param_names, frozen_params = _partition_excited_params(
        param_names, reg_counts, current_params, active_bounds
    )
    reg_scale: dict[str, float] = {
        reg: (1.0 / math.sqrt(max(1.0, cnt / 6.0))) if cnt > 0 else 1.0
        for reg, cnt in reg_counts.items()
    }

    train_tape = kalman_tape.get_zone_tape(hist_train, zone) if train_windows else None
    train_specs: list[kalman_tape.WindowSpec] = [
        kalman_tape.WindowSpec(
            k0=w.k0,
            length_steps=w.length_steps,
            sample_pts=_sample_rollout_steps(w.regime, w.length_steps),
            w_factor=reg_scale[w.regime] / RESIDUAL_SIGMA_C,
        )
        for w in train_windows
    ]
    ext_specs: list[
        tuple[kalman_tape.PrecomputedZoneTape, list[kalman_tape.WindowSpec]]
    ] = []
    for ep, ep_tape in ext_episodes:
        k0_ep = ep.spinup_steps
        max_s = min(ep.window_steps, ep_tape.n_rows - 1 - k0_ep)
        s_pts = [
            pt
            for pt in _sample_rollout_steps(ep.regime, ep.window_steps)
            if pt <= max_s
        ]
        ext_specs.append(
            (
                ep_tape,
                [
                    kalman_tape.WindowSpec(
                        k0=k0_ep,
                        length_steps=max_s,
                        sample_pts=s_pts,
                        w_factor=reg_scale[ep.regime] / RESIDUAL_SIGMA_C,
                    )
                ],
            )
        )

    base_for_lm = (
        dataclasses.replace(current_params, **frozen_params)
        if frozen_params
        else current_params
    )

    def _residual_fn(theta_vec: Sequence[float]) -> list[float]:
        cand_p = _apply_theta_to_params(
            base_for_lm, fit_param_names, theta_vec, cand_khx
        )
        residuals: list[float] = []
        if train_tape is not None and train_specs:
            residuals.extend(
                kalman_tape.evaluate_windows_on_tape(train_tape, cand_p, train_specs)
            )
        for ep_tape, ep_spec in ext_specs:
            residuals.extend(
                kalman_tape.evaluate_windows_on_tape(ep_tape, cand_p, ep_spec)
            )
        return residuals

    sol = huber_lm.solve_box_huber_lm(
        residual_fn=_residual_fn,
        theta0=[float(getattr(current_params, k)) for k in fit_param_names],
        lower=[active_bounds[k].lower for k in fit_param_names],
        upper=[active_bounds[k].upper for k in fit_param_names],
        prior_mean=[active_bounds[k].prior_mean for k in fit_param_names],
        prior_prec_diag=[
            1.0 / max(1e-12, active_bounds[k].prior_std * active_bounds[k].prior_std)
            for k in fit_param_names
        ],
        huber_delta=2.5,
        max_iter=18,
        tol=1e-4,
    )

    raw_fitted: dict[str, float] = dict(frozen_params)
    fisher_map: dict[str, float] = {name: 0.0 for name in frozen_params}
    for i, name in enumerate(fit_param_names):
        raw_fitted[name] = sol.theta[i]
        fisher_map[name] = sol.fisher_diag[i]

    gated_mean: dict[str, float] = {}
    for name, bnd in active_bounds.items():
        tau_0 = 1.0 / max(1e-12, bnd.prior_std * bnd.prior_std)
        info_j = max(0.0, float(fisher_map.get(name, 0.0)))
        # Keep current_params when Fisher info is below 5% of prior precision so
        # unexcited parameters do not drift back toward Day-1 priors.
        raw_val = (
            float(getattr(current_params, name))
            if info_j < FISHER_GATE_REL_THRESHOLD * tau_0
            else float(raw_fitted[name])
        )
        gated_mean[name] = min(bnd.upper, max(bnd.lower, raw_val))

    params_map_raw = _apply_theta_to_params(
        current_params,
        param_names,
        [gated_mean[name] for name in param_names],
        cand_khx,
    )
    return params_map_raw, fit_param_names, sol


def _score_holdout_before_and_after(
    cache: preprocessing.HistoryCache,
    zone: contracts.ZoneId,
    holdout_slice_start: int,
    holdout_steps: int,
    current_params: contracts.ZoneParameters,
    params_candidate: contracts.ZoneParameters,
    k_hx_by_group: Mapping[str, float] | None,
    buffer_offsets: contracts.BufferSensorOffsets,
    baseline: CalibrationBaseline,
) -> tuple[contracts.ZoneEvaluationReport, contracts.ZoneEvaluationReport]:
    """Runs paired holdout hindcasts with symmetric disturbance filtering."""
    n_total = cache.n_total
    day1_prior = priors.DAY1_PRIORS_WK if zone == "wk" else priors.DAY1_PRIORS_KT
    eff_old_khx = (
        baseline.old_k_hx_by_group
        if baseline.old_k_hx_by_group is not None
        else k_hx_by_group
    )
    eff_old_buf_offsets = (
        baseline.old_buffer_offsets
        if baseline.old_buffer_offsets is not None
        else buffer_offsets
    )
    old_khx_map = dict(priors.DAY1_K_HX_BY_GROUP_W_K)
    if eff_old_khx is not None:
        for g_name, val in eff_old_khx.items():
            old_khx_map[g_name] = float(val)
    old_khx_map[zone] = current_params.k_hx_w_k

    cand_khx_map = dict(priors.DAY1_K_HX_BY_GROUP_W_K)
    if k_hx_by_group is not None:
        for g_name, val in k_hx_by_group.items():
            cand_khx_map[g_name] = float(val)
    cand_khx_map[zone] = params_candidate.k_hx_w_k

    hist_hold_before = cache.get(
        holdout_slice_start,
        n_total,
        k_hx_by_group=old_khx_map,
        buffer_offsets=eff_old_buf_offsets,
    )
    hist_hold_after = cache.get(
        holdout_slice_start,
        n_total,
        k_hx_by_group=cand_khx_map,
        buffer_offsets=buffer_offsets,
    )
    ref_d_before = [
        s[2]
        for s in kalman_tape.reconstruct_states_tuples(
            hist_hold_before, zone, current_params
        )
    ]
    ref_d_after = [
        s[2]
        for s in kalman_tape.reconstruct_states_tuples(
            hist_hold_after, zone, params_candidate
        )
    ]
    ref_pair = (ref_d_before, ref_d_after)

    holdout_before = evaluation.evaluate_14d_hindcast(
        cache.columns,
        zone,
        current_params,
        day1_prior,
        flow_rates_l_min=cache.flow_rates_l_min,
        k_hx_by_group=eff_old_khx,
        site_geometry=cache.site_geometry,
        buffer_offsets=eff_old_buf_offsets,
        ref_d_pair=ref_pair,
        history_cache=cache,
        eval_steps=holdout_steps,
    )
    holdout_after = evaluation.evaluate_14d_hindcast(
        cache.columns,
        zone,
        params_candidate,
        day1_prior,
        flow_rates_l_min=cache.flow_rates_l_min,
        k_hx_by_group=k_hx_by_group,
        site_geometry=cache.site_geometry,
        buffer_offsets=buffer_offsets,
        ref_d_pair=ref_pair,
        history_cache=cache,
        eval_steps=holdout_steps,
    )
    return holdout_before, holdout_after


def calibrate_zone(  # noqa: PLR0913
    columns: Mapping[str, Sequence[float | int]],
    zone: contracts.ZoneId,
    current_params: contracts.ZoneParameters,
    mode: Literal["manual", "auto_weekly"],
    episode_bank: episode_bank_mod.SeasonalEpisodeBank | None = None,
    flow_rates_l_min: Mapping[str, float] | None = None,
    k_hx_by_group: Mapping[str, float] | None = None,
    *,
    site_geometry: contracts.SiteGeometry = building.DEFAULT_SITE_GEOMETRY,
    buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    baseline: CalibrationBaseline | None = None,
    history_cache: preprocessing.HistoryCache | None = None,
    inhibit_reason: str | None = None,
) -> contracts.CalibrationZoneOutcome:
    """Runs Joint Multi-Horizon Trajectory MAP + Out-of-Sample Holdout Gate."""
    ts_all = columns.get("ts_utc", ())
    n_total = len(ts_all)
    ts_now = int(ts_all[-1]) if n_total > 0 else 0
    day1_prior = priors.DAY1_PRIORS_WK if zone == "wk" else priors.DAY1_PRIORS_KT
    base = baseline if baseline is not None else CalibrationBaseline()
    eff_old_khx = (
        base.old_k_hx_by_group if base.old_k_hx_by_group is not None else k_hx_by_group
    )
    eff_old_buf_offsets = (
        base.old_buffer_offsets
        if base.old_buffer_offsets is not None
        else buffer_offsets
    )
    active_bounds = _active_bounds_for_zone(zone)
    param_names = list(active_bounds.keys())
    cache = (
        history_cache
        if history_cache is not None
        else preprocessing.HistoryCache(
            columns,
            flow_rates_l_min=flow_rates_l_min,
            site_geometry=site_geometry,
        )
    )

    def _eval_fallback(
        eval_steps_arg: int = evaluation.EVAL_14D_STEPS,
    ) -> contracts.ZoneEvaluationReport:
        return evaluation.evaluate_14d_hindcast(
            columns,
            zone,
            current_params,
            day1_prior,
            flow_rates_l_min=flow_rates_l_min,
            k_hx_by_group=eff_old_khx,
            site_geometry=site_geometry,
            buffer_offsets=eff_old_buf_offsets,
            history_cache=cache,
            eval_steps=eval_steps_arg,
        )

    if n_total < 4 * const.STEPS_PER_DAY:
        return _make_rejected_outcome(
            zone,
            "Insufficient telemetry history (< 4 days) for train/holdout split",
            mode,
            ts_now,
            current_params,
            active_bounds,
            param_names,
            _eval_fallback(),
        )

    if mode == "auto_weekly":
        gate_ok, gate_reason = check_seasonal_calibration_gate(
            columns,
            lat_deg=site_geometry.latitude_deg,
            lon_deg=site_geometry.longitude_deg,
            inhibit_reason=inhibit_reason,
        )
        if not gate_ok:
            return _make_rejected_outcome(
                zone,
                f"Seasonal gate blocked: {gate_reason}",
                mode,
                ts_now,
                current_params,
                active_bounds,
                param_names,
                _eval_fallback(),
            )

    train_end = preprocessing.compute_train_holdout_split(
        columns, is_lts_row=cache.is_lts_row
    )
    holdout_steps = n_total - train_end
    holdout_slice_start = max(0, train_end - evaluation.SPINUP_48H_STEPS)
    cand_khx = (
        float(k_hx_by_group[zone])
        if k_hx_by_group and zone in k_hx_by_group
        else current_params.k_hx_w_k
    )

    hist_train = cache.get(
        0,
        train_end,
        k_hx_by_group=k_hx_by_group,
        buffer_offsets=buffer_offsets,
    )
    d_init = [
        st[2]
        for st in kalman_tape.reconstruct_states_tuples(
            hist_train, zone, current_params
        )
    ]
    min_spin_train = min(
        episode_bank_mod.EPISODE_SPINUP_STEPS, max(96, hist_train.n_rows // 5)
    )
    train_windows = episode_bank_mod.extract_clean_regime_windows(
        hist_train, zone, d_init, min_k0=min_spin_train, max_per_regime=20
    )
    ext_episodes = _load_external_episode_tapes(
        episode_bank,
        zone,
        int(ts_all[0]),
        int(ts_all[train_end]),
        current_params,
        flow_rates_l_min,
        k_hx_by_group,
        site_geometry,
        buffer_offsets,
    )

    if not train_windows and not ext_episodes:
        return _make_rejected_outcome(
            zone,
            "No clean excitation windows found in training history",
            mode,
            ts_now,
            current_params,
            active_bounds,
            param_names,
            _eval_fallback(eval_steps_arg=holdout_steps),
        )

    params_map_raw, fit_param_names, sol = _fit_zone_map_parameters(
        hist_train,
        zone,
        current_params,
        cand_khx,
        train_windows,
        ext_episodes,
        active_bounds,
        param_names,
    )
    # Avoid double EMA damping when K_hx was already damped upstream.
    params_candidate = (
        params_map_raw
        if mode == "manual"
        else _blend_zone_parameters(
            current_params,
            params_map_raw,
            alpha_new=0.20,
            keep_new_khx=base.khx_already_damped,
        )
    )

    holdout_before, holdout_after = _score_holdout_before_and_after(
        cache,
        zone,
        holdout_slice_start,
        holdout_steps,
        current_params,
        params_candidate,
        k_hx_by_group,
        buffer_offsets,
        base,
    )
    accepted, reject_reasons = _evaluate_holdout_acceptance(
        holdout_before, holdout_after
    )
    j_before = holdout_before.overall_6h.j_eval_c
    j_after = holdout_after.overall_6h.j_eval_c
    if accepted:
        params_applied = params_candidate
        if j_before is not None and j_after is not None:
            reason = (
                f"Accepted ({mode}): holdout J_eval {j_before:.3f} -> {j_after:.3f} °C"
            )
        else:
            reason = f"Accepted ({mode}): MAP converged in {sol.n_iter} steps"
    else:
        params_applied = current_params
        reason = "; ".join(reject_reasons)

    post_std_dict, corr_dict, collin_warns, bound_warns = (
        _build_calibration_diagnostics(
            param_names,
            fit_param_names,
            active_bounds,
            sol,
            params_applied,
        )
    )

    return contracts.CalibrationZoneOutcome(
        zone=zone,
        accepted=accepted,
        reason=reason,
        mode=mode,
        ts_utc=ts_now,
        params_old=current_params,
        params_map_raw=params_map_raw,
        params_candidate=params_candidate,
        params_applied=params_applied,
        posterior_std=post_std_dict,
        correlation_matrix=corr_dict,
        collinearity_warnings=collin_warns,
        holdout_before=holdout_before,
        holdout_after=holdout_after,
        bound_warnings=bound_warns,
    )
