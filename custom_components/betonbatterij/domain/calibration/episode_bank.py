"""Clean regime window extraction and 365-day stratified `SeasonalEpisodeBank`.

Mines high-excitation training windows (`night`, `heat`, `solar`, `ac`) from
preprocessed telemetry histories while rejecting sensor dropouts, defrost
cycles, open-window cooling spikes, summer/cooling rows, and LTS backfill rows
where active primary heating power is unavailable. Retains top-K episodes per
regime across the full annual cycle.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from custom_components.betonbatterij import const

from .. import (
    contracts,
    primitives,
    time_utils,
)
from ..physics import building
from ..twin import (
    live_hindcast,
    priors,
)
from . import (
    kalman_tape,
    preprocessing,
)

EPISODE_SPINUP_STEPS: int = 288  # 24h Kalman spin-up per stored episode
EPISODE_WINDOW_STEPS: int = 72  # 6h rollout window per stored episode
EPISODE_MAX_PER_REGIME: int = 8
EPISODE_RETENTION_S: int = 365 * 86400
DEFROST_PAD_STEPS: int = 3  # +-15 min around defrost cycles
SUMMER_OR_COOLING_FLAGS: int = (
    const.FLAG_SUMMER | const.FLAG_FLOOR_COOL | const.FLAG_AC_COOL_KT
)


@dataclasses.dataclass(frozen=True, slots=True)
class TrainingWindow:
    """Clean excitation window `[k0, k0 + length_steps]` in a history slice.

    Attributes:
        regime: Regime key (`"night"`, `"heat"`, `"solar"`, or `"ac"`).
        k0: Start step index in `PreprocessedHistory`.
        length_steps: Number of 5-minute rollout steps in the window.
        quality_score: Regime-specific signal-to-noise quality metric.
    """

    regime: str
    k0: int
    length_steps: int
    quality_score: float


@dataclasses.dataclass(frozen=True, slots=True)
class StoredEpisode:
    """Curated `24h` spin-up + `6h` window seasonal episode in `SeasonalEpisodeBank`.

    Attributes:
        zone: Zone identifier (`"wk"` or `"kantoor"`).
        regime: Regime key (`"night"`, `"heat"`, `"solar"`, or `"ac"`).
        start_ts_utc: Rollout start timestamp `ts_utc[k0]` [s].
        end_ts_utc: Rollout end timestamp [s].
        spinup_steps: Preceding Kalman spin-up steps stored in `columns`.
        window_steps: Open-loop evaluation steps stored after `spinup_steps`.
        quality_score: Excitation quality score used for top-K ranking.
        columns: Sliced RingBuffer column dictionary covering spin-up + window.
        clean_verified: Cached cleanliness flag avoiding redundant LTS scans.
    """

    zone: contracts.ZoneId
    regime: str
    start_ts_utc: int
    end_ts_utc: int
    spinup_steps: int
    window_steps: int
    quality_score: float
    columns: Mapping[str, Sequence[float | int]]
    clean_verified: bool = False


def _build_step_hard_mask(
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
) -> list[bool]:
    """Returns per-step exclusion mask (`True` = dropout/cooling/defrost)."""
    n = hist.n_rows
    valid_flag = const.FLAG_VALID_WK if zone == "wk" else const.FLAG_VALID_KT
    open_win_flag = const.FLAG_OPEN_WIN_WK if zone == "wk" else const.FLAG_OPEN_WIN_KT
    t_meas = hist.t_air_wk_c if zone == "wk" else hist.t_air_kt_c
    i_sol = hist.i_sol_wk_wm2 if zone == "wk" else hist.i_sol_kt_wm2

    masked = [False] * n
    defrost_mask = const.FLAG_DEFROST_WP | const.FLAG_DEFROST_AC
    defrost_padded = [False] * n
    for k in range(n):
        if hist.flags[k] & defrost_mask:
            lo = max(0, k - DEFROST_PAD_STEPS)
            hi = min(n, k + DEFROST_PAD_STEPS + 1)
            for m in range(lo, hi):
                defrost_padded[m] = True

    is_kt = zone == "kantoor"
    p_ac_arr = hist.p_el_ac_kt_w
    for k in range(n):
        fl = hist.flags[k]
        if (
            not (fl & valid_flag)
            or (fl & const.FLAG_GAP_BRIDGED)
            or (fl & SUMMER_OR_COOLING_FLAGS)
            or hist.dt_s[k] > 600.0
            or hist.cooling_or_tail[k]
            or (fl & open_win_flag)
            or defrost_padded[k]
        ):
            masked[k] = True
            continue
        if k >= 3:
            slope_k_h = (t_meas[k] - t_meas[k - 3]) * 4.0
            if slope_k_h < -0.8:
                lo_in = max(0, k - 6)
                recent_high = any(
                    i_sol[m] > 250.0 or (is_kt and p_ac_arr[m] > 80.0)
                    for m in range(lo_in, k + 1)
                )
                if slope_k_h < (-2.5 if recent_high else -0.8):
                    masked[k] = True

    return masked


@dataclasses.dataclass(frozen=True, slots=True)
class _RegimeExtractContext:
    """Precomputed arrays shared across regime window extractors."""

    hist: preprocessing.PreprocessedHistory
    zone: contracts.ZoneId
    is_wk: bool
    n: int
    min_k0: int
    masked: Sequence[bool]
    t_meas: Sequence[float]
    i_sol: Sequence[float]
    q_fh: Sequence[float]
    is_lts: Sequence[bool]
    missing_prim: Sequence[bool]
    lts_or_missing: Sequence[bool]
    active_off_ok: Sequence[bool]
    hrs_arr: Sequence[int]
    mins_arr: Sequence[int]
    cook_slot_wk: Sequence[bool]
    is_calm_fn: Callable[[int], bool]


def _compute_local_time_and_cook_masks(
    hist: preprocessing.PreprocessedHistory,
    *,
    is_wk: bool,
) -> tuple[list[int], list[int], list[bool]]:
    """Precomputes local hour, minutes-of-day, and `wk` cooking-slot masks."""
    n = hist.n_rows
    hrs_arr: list[int] = [0] * n
    mins_arr: list[int] = [0] * n
    cook_slot_wk: list[bool] = [False] * n
    aanwezig_mask = const.FLAG_AANWEZIG
    ts_arr = hist.ts_utc
    fl_arr = hist.flags
    last_hr_key = -1
    cached_hr_base = 0
    for m in range(n):
        ts_m = ts_arr[m]
        hr_key = ts_m // 3600
        if hr_key != last_hr_key:
            cached_hr_base, _ = time_utils.local_hour_minute(hr_key * 3600)
            last_hr_key = hr_key
        hr_m = cached_hr_base
        mn_m = (ts_m % 3600) // 60
        mins_m = hr_m * 60 + mn_m
        hrs_arr[m] = hr_m
        mins_arr[m] = mins_m
        if is_wk and (fl_arr[m] & aanwezig_mask) and (1050 <= mins_m <= 1230):
            cook_slot_wk[m] = True
    return hrs_arr, mins_arr, cook_slot_wk


def _extract_night_windows(ctx: _RegimeExtractContext) -> list[TrainingWindow]:
    """Extracts passive cold night windows (`00:30-06:30`, Q_fh == 0, I_sol == 0).

    Conditional LTS exemption: 10..90 d LTS rows lack primary WP thermal power
    and are banned in `heat`/`ac` windows, but remain valid here whenever all
    active heat sources stay verified OFF (`active_off_ok`) for the 2 h (24-step)
    pre-window and full rollout — where missing primary power is physically 0 W.
    """
    out: list[TrainingWindow] = []
    hist = ctx.hist
    for k0 in range(ctx.min_k0, ctx.n - 30, 6):
        if ctx.masked[k0] or not (30 <= ctx.mins_arr[k0] <= 240):
            continue
        if not ctx.is_calm_fn(k0):
            continue

        pre_off_ok = all(ctx.active_off_ok[m] for m in range(max(0, k0 - 24), k0 + 1))
        touches_lts = ctx.lts_or_missing[k0]
        if touches_lts and not pre_off_ok:
            continue
        all_off = pre_off_ok

        lw = 0
        max_lw = min(live_hindcast.HORIZON_6H_STEPS, ctx.n - 1 - k0)
        for s in range(1, max_lw + 1):
            idx = k0 + s
            if ctx.mins_arr[idx] > 390 and ctx.hrs_arr[idx] < 12:
                break
            if ctx.masked[idx] or ctx.q_fh[idx] > 1.0 or ctx.i_sol[idx] > 2.0:
                break
            if not ctx.is_wk and (
                hist.p_el_ac_kt_w[idx] > 15.0
                or hist.p_desk_kt_w[idx] > 25.0
                or hist.pir_occ_kt[idx] >= 0.5
            ):
                break
            next_touches = touches_lts or ctx.lts_or_missing[idx]
            next_off = all_off and ctx.active_off_ok[idx]
            if next_touches and not next_off:
                break
            touches_lts = next_touches
            all_off = next_off
            lw = s

        if lw >= 30:
            mean_dt = sum(
                ctx.t_meas[k0 + s] - hist.t_out_c[k0 + s] for s in range(1, lw + 1)
            ) / float(lw)
            if mean_dt >= 5.0:
                score = mean_dt * math.sqrt(float(lw) / 72.0)
                out.append(TrainingWindow("night", k0, lw, score))
    return out


def _extract_heat_windows(ctx: _RegimeExtractContext) -> list[TrainingWindow]:
    """Extracts active floor heating + coast windows (up to 6.0h)."""
    heat_strict: list[TrainingWindow] = []
    heat_relaxed: list[TrainingWindow] = []
    strict_wh = 3800.0 if ctx.is_wk else 950.0
    relaxed_wh = 2000.0 if ctx.is_wk else 550.0
    hist = ctx.hist

    for k0 in range(ctx.min_k0, ctx.n - 36, 6):
        if (
            ctx.masked[k0]
            or ctx.is_lts[k0]
            or ctx.missing_prim[k0]
            or ctx.cook_slot_wk[k0]
        ):
            continue
        k_pre_h = k0
        while k_pre_h > max(ctx.min_k0, k0 - 12) and ctx.q_fh[k_pre_h] > 50.0:
            k_pre_h -= 1
        if not ctx.is_calm_fn(k_pre_h):
            continue

        lw = 0
        max_lw = min(live_hindcast.HORIZON_6H_STEPS, ctx.n - 1 - k0)
        for s in range(1, max_lw + 1):
            idx = k0 + s
            if (
                ctx.masked[idx]
                or ctx.is_lts[idx]
                or ctx.missing_prim[idx]
                or ctx.cook_slot_wk[idx]
            ):
                break
            if not ctx.is_wk and hist.p_el_ac_kt_w[idx] > 25.0:
                break
            lw = s

        if lw < 36:
            continue
        active_steps = sum(1 for s in range(1, lw + 1) if ctx.q_fh[k0 + s] > 50.0)
        e_wh = sum(
            ctx.q_fh[k0 + s] * (hist.dt_s[k0 + s] / 3600.0) for s in range(1, lw + 1)
        )
        if active_steps >= 24 and e_wh >= strict_wh:
            heat_strict.append(TrainingWindow("heat", k0, lw, e_wh))
        elif active_steps >= 16 and e_wh >= relaxed_wh:
            heat_relaxed.append(TrainingWindow("heat", k0, lw, e_wh))

    return heat_strict if len(heat_strict) >= 2 else (heat_strict + heat_relaxed)


def _extract_solar_windows(ctx: _RegimeExtractContext) -> list[TrainingWindow]:
    """Extracts sunny daytime windows (`08:00-12:00` start, zero pv_fallback).

    Uses the same conditional LTS exemption as `_extract_night_windows`: LTS
    rows are allowed only if all active heat sources remain verified OFF across
    the 2 h pre-window and full rollout, unlocking seasonal solar episodes for
    `a_sol_m2` identification without active-heating bias.
    """
    out: list[TrainingWindow] = []
    min_sol_wh = 550.0 if ctx.is_wk else 350.0
    hist = ctx.hist
    fl_arr = hist.flags

    for k0 in range(ctx.min_k0, ctx.n - 36, 6):
        if ctx.masked[k0] or not (480 <= ctx.mins_arr[k0] <= 720):
            continue
        k_pre_s = k0
        while k_pre_s > max(ctx.min_k0, k0 - 48) and ctx.i_sol[k_pre_s] > 25.0:
            k_pre_s -= 1
        if not ctx.is_calm_fn(k_pre_s):
            continue

        pre_off_s = all(ctx.active_off_ok[m] for m in range(max(0, k0 - 24), k0 + 1))
        touches_lts_s = ctx.lts_or_missing[k0]
        if touches_lts_s and not pre_off_s:
            continue
        all_off_s = pre_off_s

        lw = 0
        max_lw = min(live_hindcast.HORIZON_6H_STEPS, ctx.n - 1 - k0)
        for s in range(1, max_lw + 1):
            idx = k0 + s
            if (
                ctx.masked[idx]
                or hist.pv_fallback[idx]
                or bool(fl_arr[idx] & const.FLAG_PV_FALLBACK)
                or ctx.cook_slot_wk[idx]
            ):
                break
            next_touches_s = touches_lts_s or ctx.lts_or_missing[idx]
            next_off_s = all_off_s and ctx.active_off_ok[idx]
            if next_touches_s and not next_off_s:
                break
            touches_lts_s = next_touches_s
            all_off_s = next_off_s
            lw = s

        if lw < 36:
            continue
        sol_wh_m2 = sum(
            ctx.i_sol[k0 + s] * (hist.dt_s[k0 + s] / 3600.0) for s in range(1, lw + 1)
        )
        if sol_wh_m2 >= min_sol_wh:
            out.append(TrainingWindow("solar", k0, lw, sol_wh_m2))
    return out


def _extract_ac_windows(ctx: _RegimeExtractContext) -> list[TrainingWindow]:
    """Extracts split-AC heating windows on `kantoor` (1.5h..2.0h = 18..24 steps)."""
    out: list[TrainingWindow] = []
    hist = ctx.hist
    for k0 in range(ctx.min_k0, ctx.n - 18, 2):
        if ctx.masked[k0] or ctx.is_lts[k0]:
            continue
        k_pre_ac = k0
        while (
            k_pre_ac > max(ctx.min_k0, k0 - 12) and hist.p_el_ac_kt_w[k_pre_ac] > 25.0
        ):
            k_pre_ac -= 1
        if not ctx.is_calm_fn(k_pre_ac):
            continue
        lw = 0
        max_lw = min(24, ctx.n - 1 - k0)
        for s in range(1, max_lw + 1):
            idx = k0 + s
            if ctx.masked[idx] or ctx.is_lts[idx] or ctx.q_fh[idx] > 250.0:
                break
            if hist.p_el_ac_kt_w[idx] > 25.0 and round(hist.ac_mode_code[idx]) != int(
                const.AC_MODE_HEAT
            ):
                break
            lw = s
        if lw < 18:
            continue
        high_steps = sum(
            1
            for s in range(1, lw + 1)
            if round(hist.ac_mode_code[k0 + s]) == int(const.AC_MODE_HEAT)
            and hist.p_el_ac_kt_w[k0 + s] > 120.0
        )
        if high_steps >= 3:
            ac_wh = sum(
                hist.p_el_ac_kt_w[k0 + s] * (hist.dt_s[k0 + s] / 3600.0)
                for s in range(1, lw + 1)
            )
            out.append(TrainingWindow("ac", k0, lw, ac_wh))
    return out


def _select_non_overlapping_windows(
    candidates_by_reg: Mapping[str, Sequence[TrainingWindow]],
    max_per_regime: int,
) -> list[TrainingWindow]:
    """Selects greedy non-overlapping top-K training windows per regime."""
    selected: list[TrainingWindow] = []
    for reg_name, cands in candidates_by_reg.items():
        if not cands:
            continue
        cands_sorted = sorted(cands, key=lambda w: w.quality_score, reverse=True)
        picked: list[TrainingWindow] = []
        min_sep = 12 if reg_name == "ac" else 36
        for w in cands_sorted:
            if all(abs(w.k0 - p.k0) >= min_sep for p in picked):
                picked.append(w)
                if len(picked) >= max_per_regime:
                    break
        selected.extend(picked)
    return selected


def extract_clean_regime_windows(
    hist: preprocessing.PreprocessedHistory,
    zone: contracts.ZoneId,
    d_init: Sequence[float],
    min_k0: int,
    max_per_regime: int = 24,
) -> list[TrainingWindow]:
    """Extracts clean high-excitation windows for `night`, `heat`, `solar`, `ac`.

    Args:
        hist: Preprocessed telemetry slice.
        zone: Zone identifier (`"wk"` or `"kantoor"`).
        d_init: Reconstructed disturbance sequence `d_est_w` [W] used to guard
            against starting rollouts during active unmodeled disturbances.
        min_k0: Minimum Kalman spin-up index before the first candidate `k0`.
        max_per_regime: Maximum non-overlapping windows retained per regime.

    Returns:
        List of non-overlapping `TrainingWindow` instances across all regimes.
    """
    n = hist.n_rows
    if n <= min_k0 + 24:
        return []

    masked = _build_step_hard_mask(hist, zone)
    is_wk = zone == "wk"
    t_meas = hist.t_air_wk_c if is_wk else hist.t_air_kt_c
    i_sol = hist.i_sol_wk_wm2 if is_wk else hist.i_sol_kt_wm2
    q_fh = hist.q_fh_wk_hyd_w if is_wk else hist.q_fh_kt_hyd_w

    is_lts = hist.is_lts_row if len(hist.is_lts_row) == n else [False] * n
    missing_prim = (
        hist.missing_prim_th if len(hist.missing_prim_th) == n else [False] * n
    )
    lts_or_missing = [is_lts[m] or missing_prim[m] for m in range(n)]
    has_p_wp_raw = len(hist.p_wp_raw_el_w) == n
    active_off_ok = [
        hist.f_comp_hz[m] <= 0.5
        and (hist.p_wp_raw_el_w[m] <= 50.0 if has_p_wp_raw else True)
        and hist.p_prim_th_w[m] <= 50.0
        and hist.p_el_ac_kt_w[m] <= 40.0
        for m in range(n)
    ]
    hrs_arr, mins_arr, cook_slot_wk = _compute_local_time_and_cook_masks(
        hist, is_wk=is_wk
    )

    baseline_cache: dict[int, float] = {}

    def _local_d_baseline(center_idx: int) -> float:
        bucket = center_idx // 6
        cached = baseline_cache.get(bucket)
        if cached is not None:
            return cached
        center_aligned = bucket * 6
        lo_b = max(min_k0, center_aligned - 144)
        hi_b = min(n, center_aligned + 144)
        vals = sorted(float(d_init[m]) for m in range(lo_b, hi_b, 6) if not masked[m])
        res = 0.0 if not vals else min(220.0, max(-220.0, vals[len(vals) // 2]))
        baseline_cache[bucket] = res
        return res

    def _is_calm_pre_excitation(pre_idx: int) -> bool:
        d_val = float(d_init[pre_idx])
        if abs(d_val) > 360.0:
            return False
        return abs(d_val - _local_d_baseline(pre_idx)) <= 140.0

    ctx = _RegimeExtractContext(
        hist=hist,
        zone=zone,
        is_wk=is_wk,
        n=n,
        min_k0=min_k0,
        masked=masked,
        t_meas=t_meas,
        i_sol=i_sol,
        q_fh=q_fh,
        is_lts=is_lts,
        missing_prim=missing_prim,
        lts_or_missing=lts_or_missing,
        active_off_ok=active_off_ok,
        hrs_arr=hrs_arr,
        mins_arr=mins_arr,
        cook_slot_wk=cook_slot_wk,
        is_calm_fn=_is_calm_pre_excitation,
    )

    candidates_by_reg: dict[str, list[TrainingWindow]] = {
        "night": _extract_night_windows(ctx),
        "heat": _extract_heat_windows(ctx),
        "solar": _extract_solar_windows(ctx),
        "ac": _extract_ac_windows(ctx) if zone == "kantoor" else [],
    }
    return _select_non_overlapping_windows(candidates_by_reg, max_per_regime)


class SeasonalEpisodeBank:
    """Stratified 365-day reservoir of top-8 cleanest episodes per regime.

    Retains high-excitation seasonal windows (sunny afternoons, cold winter
    nights, active floor heating runs, and split-AC boosts) across the full
    annual cycle even after aging out of the 90-day live RingBuffer.
    """

    def __init__(self, max_per_regime: int = EPISODE_MAX_PER_REGIME) -> None:
        """Initializes an empty `SeasonalEpisodeBank`.

        Args:
            max_per_regime: Maximum retained episodes per `(zone, regime)` slot.
        """
        self._max_per_regime: int = int(max_per_regime)
        self._buckets: dict[contracts.ZoneId, dict[str, list[StoredEpisode]]] = {
            "wk": {"night": [], "heat": [], "solar": []},
            "kantoor": {"night": [], "heat": [], "solar": [], "ac": []},
        }
        self._cached_dict: dict[str, Any] | None = None

    def clone(self) -> SeasonalEpisodeBank:
        """Returns an isolated copy of all regime episode buckets."""
        copy_bank = SeasonalEpisodeBank(max_per_regime=self._max_per_regime)
        for z_id in ("wk", "kantoor"):
            zone: contracts.ZoneId = "wk" if z_id == "wk" else "kantoor"
            copy_bank._buckets[zone] = {
                reg: list(ep_list) for reg, ep_list in self._buckets[zone].items()
            }
        if self._cached_dict is not None:
            copy_bank._cached_dict = self._cached_dict
        return copy_bank

    @staticmethod
    def _verify_episode_clean(ep: StoredEpisode) -> StoredEpisode | None:
        """Returns clean verified episode or `None` if contaminated."""
        if ep.clean_verified:
            return ep
        flags_seq = ep.columns.get("flags")
        if flags_seq is not None:
            eval_start = max(0, min(len(flags_seq), int(ep.spinup_steps)))
            for raw_fl in flags_seq[eval_start:]:
                if raw_fl is not None and (int(raw_fl) & SUMMER_OR_COOLING_FLAGS) != 0:
                    return None
        if ep.regime not in ("heat", "ac"):
            return dataclasses.replace(ep, clean_verified=True)
        is_lts, missing_prim = preprocessing.detect_lts_and_missing_prim_rows(
            ep.columns
        )
        if any(is_lts):
            return None
        if ep.regime == "heat" and any(missing_prim):
            return None
        return dataclasses.replace(ep, clean_verified=True)

    def get_episodes(self, zone: contracts.ZoneId) -> list[StoredEpisode]:
        """Returns all clean stored episodes for `zone`."""
        z_map = self._buckets[zone]
        out: list[StoredEpisode] = []
        for ep_list in z_map.values():
            for idx, ep in enumerate(ep_list):
                verified = self._verify_episode_clean(ep)
                if verified is not None:
                    if verified is not ep:
                        ep_list[idx] = verified
                    out.append(verified)
        return out

    def _prune_zone_buckets(
        self, zone: contracts.ZoneId, cutoff_ts: int
    ) -> dict[str, list[StoredEpisode]]:
        """Removes expired (>365d) or LTS-contaminated episodes for `zone`."""
        by_reg = self._buckets[zone]
        for reg_key in list(by_reg.keys()):
            old_list = by_reg[reg_key]
            pruned: list[StoredEpisode] = []
            for ep in old_list:
                if ep.start_ts_utc < cutoff_ts:
                    continue
                verified = self._verify_episode_clean(ep)
                if verified is not None:
                    pruned.append(verified)
            if len(pruned) != len(old_list):
                self._cached_dict = None
            by_reg[reg_key] = pruned
        return by_reg

    def _build_candidate_episode(
        self,
        columns: Mapping[str, Sequence[float | int]],
        hist: preprocessing.PreprocessedHistory,
        zone: contracts.ZoneId,
        window: TrainingWindow,
    ) -> StoredEpisode | None:
        """Builds a clean `StoredEpisode` slice around `window`, or `None`."""
        n = hist.n_rows
        spin = min(EPISODE_SPINUP_STEPS, window.k0)
        s_idx = window.k0 - spin
        has_hist_lts = len(hist.is_lts_row) == n
        has_hist_miss = len(hist.missing_prim_th) == n

        if window.regime in ("heat", "ac"):
            for m in range(window.k0 - 1, s_idx - 1, -1):
                if hist.is_lts_row[m] or (
                    window.regime == "heat" and hist.missing_prim_th[m]
                ):
                    s_idx = m + 1
                    spin = window.k0 - s_idx
                    break
            if spin < 96:
                return None

        w_len = min(EPISODE_WINDOW_STEPS, window.length_steps, n - 1 - window.k0)
        e_idx = min(n, window.k0 + w_len + 1)
        if (
            window.regime in ("heat", "ac")
            and has_hist_lts
            and has_hist_miss
            and (
                any(hist.is_lts_row[s_idx:e_idx])
                or (window.regime == "heat" and any(hist.missing_prim_th[s_idx:e_idx]))
            )
        ):
            return None

        ep = StoredEpisode(
            zone=zone,
            regime=window.regime,
            start_ts_utc=int(hist.ts_utc[window.k0]),
            end_ts_utc=int(hist.ts_utc[e_idx - 1]),
            spinup_steps=spin,
            window_steps=e_idx - 1 - window.k0,
            quality_score=window.quality_score,
            columns=preprocessing.slice_columns(columns, s_idx, e_idx),
            clean_verified=(has_hist_lts and has_hist_miss),
        )
        if not (has_hist_lts and has_hist_miss):
            return self._verify_episode_clean(ep)
        return ep

    def _merge_episode(
        self, by_reg: dict[str, list[StoredEpisode]], ep: StoredEpisode
    ) -> None:
        """Merges `ep` into its regime bucket keeping non-overlapping top-K."""
        merged = [*by_reg[ep.regime], ep]
        merged.sort(key=lambda item: item.quality_score, reverse=True)
        deduped: list[StoredEpisode] = []
        for cand in merged:
            if all(abs(cand.start_ts_utc - ex.start_ts_utc) >= 43200 for ex in deduped):
                deduped.append(cand)
                if len(deduped) >= self._max_per_regime:
                    break
        by_reg[ep.regime] = deduped
        self._cached_dict = None

    def update_from_columns(
        self,
        columns: Mapping[str, Sequence[float | int]],
        flow_rates_l_min: Mapping[str, float] | None = None,
        k_hx_by_group: Mapping[str, float] | None = None,
        *,
        site_geometry: contracts.SiteGeometry = building.DEFAULT_SITE_GEOMETRY,
        buffer_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
        history_cache: kalman_tape.HistoryCache | None = None,
    ) -> int:
        """Scans `columns` and retains top-K cleanest episodes over 365 days."""
        ts_seq = columns.get("ts_utc", ())
        n = len(ts_seq)
        if n < 180:
            return 0

        cutoff_ts = int(ts_seq[-1]) - EPISODE_RETENTION_S
        cache = (
            history_cache
            if history_cache is not None
            else kalman_tape.HistoryCache(
                columns,
                flow_rates_l_min=flow_rates_l_min,
                site_geometry=site_geometry,
            )
        )
        hist = cache.get(
            0,
            n,
            k_hx_by_group=k_hx_by_group,
            buffer_offsets=buffer_offsets,
        )
        min_spinup = (
            EPISODE_SPINUP_STEPS if n >= EPISODE_SPINUP_STEPS + 72 else max(96, n - 96)
        )

        added_or_kept = 0
        for z_id in ("wk", "kantoor"):
            zone: contracts.ZoneId = "wk" if z_id == "wk" else "kantoor"
            day1 = priors.DAY1_PRIORS_WK if zone == "wk" else priors.DAY1_PRIORS_KT
            d_init = [
                st[2]
                for st in kalman_tape.reconstruct_states_tuples(
                    hist, zone, day1, history_cache=cache
                )
            ]
            wins = extract_clean_regime_windows(
                hist,
                zone,
                d_init,
                min_k0=min_spinup,
                max_per_regime=self._max_per_regime,
            )
            by_reg = self._prune_zone_buckets(zone, cutoff_ts)
            for w in wins:
                if w.regime not in by_reg:
                    continue
                ep = self._build_candidate_episode(columns, hist, zone, w)
                if ep is not None:
                    self._merge_episode(by_reg, ep)
                    added_or_kept += 1

        return added_or_kept

    @staticmethod
    def _serialize_episode_columns(
        columns: Mapping[str, Sequence[float | int | None]],
    ) -> dict[str, list[float | int | None]]:
        """Sanitizes `NaN`/`Inf` floats to `None` for strict `orjson` Store."""
        out: dict[str, list[float | int | None]] = {}
        pos_inf = math.inf
        neg_inf = -math.inf
        for col_name, seq in columns.items():
            if col_name in const.RINGBUFFER_INT_COLS:
                out[col_name] = [0 if v is None else int(v) for v in seq]
            else:
                out[col_name] = [
                    None
                    if (v is None or v != v or v in (pos_inf, neg_inf))
                    else float(v)
                    for v in seq
                ]
        return out

    @staticmethod
    def _deserialize_episode_columns(
        raw_columns: Mapping[str, Any],
    ) -> dict[str, list[float | int]]:
        """Restores `None` float sentinels back to `math.nan` for replay."""
        out: dict[str, list[float | int]] = {}
        nan_val = math.nan
        pos_inf = math.inf
        neg_inf = -math.inf
        for col_name, seq in raw_columns.items():
            if not isinstance(seq, Sequence) or isinstance(
                seq, (str, bytes, bytearray)
            ):
                continue
            if col_name in const.RINGBUFFER_INT_COLS:
                out[col_name] = [0 if v is None else int(v) for v in seq]
            else:
                out[col_name] = [
                    nan_val
                    if (v is None or v != v or v in (pos_inf, neg_inf))
                    else float(v)
                    for v in seq
                ]
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serializes episode bank for `betonbatterij.episode_bank` HA Store."""
        if self._cached_dict is None:
            self._cached_dict = {
                "max_per_regime": self._max_per_regime,
                "buckets": {
                    zone: {
                        reg: [
                            {
                                "zone": ep.zone,
                                "regime": ep.regime,
                                "start_ts_utc": int(ep.start_ts_utc),
                                "end_ts_utc": int(ep.end_ts_utc),
                                "spinup_steps": int(ep.spinup_steps),
                                "window_steps": int(ep.window_steps),
                                "quality_score": (
                                    float(ep.quality_score)
                                    if math.isfinite(ep.quality_score)
                                    else 0.0
                                ),
                                "columns": self._serialize_episode_columns(ep.columns),
                            }
                            for ep in ep_list
                        ]
                        for reg, ep_list in reg_map.items()
                    }
                    for zone, reg_map in self._buckets.items()
                },
            }
        return {
            "max_per_regime": self._cached_dict["max_per_regime"],
            "buckets": {
                zone: {reg: list(ep_list) for reg, ep_list in reg_map.items()}
                for zone, reg_map in self._cached_dict["buckets"].items()
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SeasonalEpisodeBank:
        """Restores `SeasonalEpisodeBank` from persisted dictionary."""
        bank = cls(
            max_per_regime=int(data.get("max_per_regime", EPISODE_MAX_PER_REGIME))
        )
        raw_buckets = data.get("buckets", {})
        if not isinstance(raw_buckets, Mapping):
            raise ValueError("Episode bank 'buckets' must be a mapping.")
        for zone in ("wk", "kantoor"):
            z_id: contracts.ZoneId = "wk" if zone == "wk" else "kantoor"
            z_raw = raw_buckets.get(z_id, {})
            if not isinstance(z_raw, Mapping):
                continue
            for reg, ep_list in z_raw.items():
                if (
                    reg not in bank._buckets[z_id]
                    or not isinstance(ep_list, Sequence)
                    or isinstance(ep_list, (str, bytes, bytearray))
                ):
                    continue
                restored: list[StoredEpisode] = []
                for item in ep_list:
                    if not isinstance(item, Mapping) or not isinstance(
                        item.get("columns"), Mapping
                    ):
                        continue
                    raw_qs = item.get("quality_score", 0.0)
                    qs_val = (
                        float(raw_qs) if primitives.is_finite_float(raw_qs) else 0.0
                    )
                    cand_ep = StoredEpisode(
                        zone=z_id,
                        regime=reg,
                        start_ts_utc=int(item["start_ts_utc"]),
                        end_ts_utc=int(item["end_ts_utc"]),
                        spinup_steps=int(item["spinup_steps"]),
                        window_steps=int(item["window_steps"]),
                        quality_score=qs_val,
                        columns=cls._deserialize_episode_columns(item["columns"]),
                    )
                    verified = cls._verify_episode_clean(cand_ep)
                    if verified is not None:
                        restored.append(verified)
                bank._buckets[z_id][reg] = (list(bank._buckets[z_id][reg]) + restored)[
                    : bank._max_per_regime
                ]
        return bank
