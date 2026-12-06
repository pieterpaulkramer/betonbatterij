"""Waterside hydraulic energy balance and epsilon-NTU floor heat distribution.

Owns the secondary manifold model (`HydraulicModel`), 200 L buffer return-water
bypass mixing, 30-minute telescoped calorimetric scaling (`gamma_cal`), 1-node
slab proxies for unmodeled hydraulic loops, downward 1st-floor ceiling heat
leakage into `wk`, and optional ground-floor clamp-on supply/return overrides.

Does not own room air/slab Kalman state estimation (`zoh_kalman.py`) or raw
telemetry ingestion (`preprocessing.py`).

Units: temperatures in °C, thermal powers in W, conductances in W/K, flow rates
in L/min, time in s.
"""

from __future__ import annotations

import collections
import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypeGuard

from custom_components.betonbatterij import const
from custom_components.betonbatterij.domain import contracts, priors

GAMMA_CAL_MIN: float = 0.75
GAMMA_CAL_MAX: float = 1.25
TELESCOPE_STEPS: int = 6  # 6 * 5 min = 30 min telescoped energy window.
DEFAULT_V_PRIM_20HZ_L_MIN: float = 15.0
_SNIFFING_CONSEC_STEPS: int = 4  # 4 * 5 min = 20 min mixed 0 Hz equilibration.
_SNIFFING_MIN_SAMPLES: int = 6

_SNIFFING_EXCLUDE_FLAGS: int = (
    const.FLAG_LTS_BACKFILL
    | const.FLAG_GAP_BRIDGED
    | const.FLAG_DHW_TANK
    | const.FLAG_DEFROST_WP
    | const.FLAG_Z1_OFF_HARVEST
)

_LEAKING_1E_GROUPS: tuple[str, ...] = (
    "slaapkamer",
    "kamer_1e_zuid",
    "werkkamer_1e",
)

_ZERO_GROUP_POWERS: dict[str, float] = {g: 0.0 for g in const.ALL_HYDRAULIC_GROUPS}


def _build_proxy_specs() -> tuple[tuple[str, float, float, float, float, str], ...]:
    """Precomputes 300 s ZOH decay factors for the 8 unmodeled slab proxies."""
    specs: list[tuple[str, float, float, float, float, str]] = []
    for g, (
        c_floor_wh_k,
        r_fh_k_kw,
    ) in priors.UNMODELED_GROUP_THERMAL_PROPS.items():
        h_fh_w_k = 1000.0 / r_fh_k_kw
        tau_s = (c_floor_wh_k * 3600.0) / h_fh_w_k
        alpha_300 = math.exp(-300.0 / tau_s)
        upward_share = (
            1.0 - priors.BETA_DOWN_1E_LEAK if g in _LEAKING_1E_GROUPS else 1.0
        )
        specs.append(
            (
                g,
                tau_s,
                alpha_300,
                1.0 - alpha_300,
                upward_share / h_fh_w_k,
                f"t_air_{g}_c",
            )
        )
    return tuple(specs)


_PROXY_SPECS: tuple[tuple[str, float, float, float, float, str], ...] = (
    _build_proxy_specs()
)
_NUM_PROXY_GROUPS: int = len(_PROXY_SPECS)


def scale_k_hx_eps_ntu(
    k_hx_old: float,
    flow_old_l_min: float,
    flow_new_l_min: float,
) -> float:
    """Scales floor pipe conductance `K_hx` via the epsilon-NTU law.

    Args:
        k_hx_old: Existing effective pipe conductance [W/K].
        flow_old_l_min: Previous group rotameter flow rate [L/min].
        flow_new_l_min: New group rotameter flow rate [L/min].

    Returns:
        Physically scaled pipe conductance `K_hx` [W/K].
    """
    if (
        flow_old_l_min <= 0.0
        or flow_new_l_min <= 0.0
        or abs(flow_new_l_min - flow_old_l_min) < 1e-6
    ):
        return float(k_hx_old)
    c_old = flow_old_l_min * priors.WATER_POWER_FACTOR_W_PER_LMIN_K
    c_new = flow_new_l_min * priors.WATER_POWER_FACTOR_W_PER_LMIN_K
    eps_old = min(0.95, max(1e-4, k_hx_old / max(1e-3, c_old)))
    ua_pipe = -c_old * math.log(1.0 - eps_old)
    return c_new * (1.0 - math.exp(-ua_pipe / max(1e-3, c_new)))


def _is_valid_num(val: float | int | None) -> TypeGuard[float | int]:
    """Checks whether `val` is a finite non-boolean `float` or `int`."""
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
    )


def _trimmed_mean(
    samples: Sequence[float],
    trim_fraction: float = 0.20,
) -> float:
    """Computes a symmetric two-sided trimmed mean over `samples`."""
    ordered = sorted(float(v) for v in samples)
    n_vals = len(ordered)
    k_trim = min((n_vals - 1) // 2, int(n_vals * trim_fraction))
    core = ordered[k_trim : n_vals - k_trim]
    return sum(core) / float(len(core))


def calibrate_buffer_sensor_offsets(
    columns: Mapping[str, Sequence[float | int]],
    current_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    is_lts_row: Sequence[bool] | None = None,
) -> contracts.BufferSensorOffsets:
    """Calibrates 1-Wire buffer sensor offsets on stationary `0 Hz` sniffing.

    Identifies steps `k` preceded by at least 20 minutes (`4` consecutive 5-min
    windows) of stationary `0 Hz` primary-pump sniffing (`v_prim >= 12 L/min`,
    secondary floor pump off, `|t_wp_out - t_wp_in| <= 0.50 °C`) where the 200 L
    buffer tank is thoroughly mixed to `0.5 * (t_wp_out + t_wp_in)`.

    Args:
        columns: RingBuffer column sequences.
        current_offsets: Fallback `BufferSensorOffsets` returned when fewer than
            6 clean stationary sniffing steps are available.
        is_lts_row: Optional boolean mask identifying LTS backfill rows.

    Returns:
        Calibrated `BufferSensorOffsets` clamped to
        `[BUF_SENSOR_OFFSET_MIN_C, BUF_SENSOR_OFFSET_MAX_C]`.
    """
    f_comp_seq = columns.get("f_comp_hz")
    u_pump_seq = columns.get("u_pump_sec")
    v_prim_seq = columns.get("v_prim_l_min")
    wp_out_seq = columns.get("t_wp_out_c")
    wp_in_seq = columns.get("t_wp_in_c")
    top_e_seq = (
        columns["t_buf_top_end_c"]
        if "t_buf_top_end_c" in columns
        else columns.get("t_buf_top_c")
    )
    top_s_seq = columns.get("t_buf_top_start_c", top_e_seq)
    bot_e_seq = (
        columns["t_buf_bot_end_c"]
        if "t_buf_bot_end_c" in columns
        else columns.get("t_buf_bot_c")
    )
    bot_s_seq = columns.get("t_buf_bot_start_c", bot_e_seq)

    if (
        f_comp_seq is None
        or u_pump_seq is None
        or v_prim_seq is None
        or wp_out_seq is None
        or wp_in_seq is None
        or top_e_seq is None
        or top_s_seq is None
        or bot_e_seq is None
        or bot_s_seq is None
    ):
        return current_offsets

    flags_seq = columns.get("flags")
    lengths = [
        len(f_comp_seq),
        len(u_pump_seq),
        len(v_prim_seq),
        len(wp_out_seq),
        len(wp_in_seq),
        len(top_e_seq),
        len(top_s_seq),
        len(bot_e_seq),
        len(bot_s_seq),
    ]
    if flags_seq is not None:
        lengths.append(len(flags_seq))
    if "ts_utc" in columns:
        lengths.append(len(columns["ts_utc"]))
    n = min(lengths)
    if n < _SNIFFING_CONSEC_STEPS:
        return current_offsets

    top_samples: list[float] = []
    bot_samples: list[float] = []
    consec_ok = 0

    for k in range(n):
        if is_lts_row is not None and k < len(is_lts_row) and is_lts_row[k]:
            consec_ok = 0
            continue
        if flags_seq is not None:
            raw_fl = flags_seq[k]
            if (
                not _is_valid_num(raw_fl)
                or (int(raw_fl) & _SNIFFING_EXCLUDE_FLAGS) != 0
            ):
                consec_ok = 0
                continue

        raw_hz = f_comp_seq[k]
        raw_up = u_pump_seq[k]
        raw_vp = v_prim_seq[k]
        raw_wpo = wp_out_seq[k]
        raw_wpi = wp_in_seq[k]
        if not (
            _is_valid_num(raw_hz)
            and _is_valid_num(raw_up)
            and _is_valid_num(raw_vp)
            and _is_valid_num(raw_wpo)
            and _is_valid_num(raw_wpi)
        ):
            consec_ok = 0
            continue

        f_hz = float(raw_hz)
        u_pump = float(raw_up)
        v_prim = float(raw_vp)
        t_wpo = float(raw_wpo)
        t_wpi = float(raw_wpi)
        if not (
            0.0 <= f_hz <= 0.5
            and 0.0 <= u_pump <= 0.02
            and v_prim >= 12.0
            and 15.0 <= t_wpo <= 40.0
            and 15.0 <= t_wpi <= 40.0
            and abs(t_wpo - t_wpi) <= 0.50
        ):
            consec_ok = 0
            continue

        consec_ok += 1
        if consec_ok < _SNIFFING_CONSEC_STEPS:
            continue

        raw_ts = top_s_seq[k]
        raw_te = top_e_seq[k]
        raw_bs = bot_s_seq[k]
        raw_be = bot_e_seq[k]
        if not (
            _is_valid_num(raw_ts)
            and _is_valid_num(raw_te)
            and _is_valid_num(raw_bs)
            and _is_valid_num(raw_be)
        ):
            continue

        top_start = float(raw_ts)
        top_end = float(raw_te)
        bot_start = float(raw_bs)
        bot_end = float(raw_be)
        if not (
            12.0 <= top_start <= 45.0
            and 12.0 <= top_end <= 45.0
            and 12.0 <= bot_start <= 45.0
            and 12.0 <= bot_end <= 45.0
            and abs(top_end - top_start) <= 0.25
            and abs(bot_end - bot_start) <= 0.25
        ):
            continue

        t_ref = 0.5 * (t_wpo + t_wpi)
        top_samples.append(t_ref - 0.5 * (top_start + top_end))
        bot_samples.append(t_ref - 0.5 * (bot_start + bot_end))

    if len(top_samples) < _SNIFFING_MIN_SAMPLES:
        return current_offsets

    top_off = max(
        priors.BUF_SENSOR_OFFSET_MIN_C,
        min(priors.BUF_SENSOR_OFFSET_MAX_C, _trimmed_mean(top_samples)),
    )
    bot_off = max(
        priors.BUF_SENSOR_OFFSET_MIN_C,
        min(priors.BUF_SENSOR_OFFSET_MAX_C, _trimmed_mean(bot_samples)),
    )
    return contracts.BufferSensorOffsets(
        buf_top_offset_c=top_off,
        buf_bot_offset_c=bot_off,
    )


def zone_flow_l_min(
    zone_key: str,
    flow_rates_l_min: Mapping[str, float] | None = None,
) -> float:
    """Returns total secondary manifold flow [L/min] for a zone or group key.

    Encapsulates Layer-1 hydraulic plumbing topology: `"wk"` and `"bg"` map to
    `flow["wk"] + flow["gang"]` (shared ground-floor valve relay), and `"kt"`
    maps to `flow["kantoor"]`.

    Args:
        zone_key: Canonical zone or hydraulic group identifier.
        flow_rates_l_min: Optional active rotameter flow rates [L/min]
            (defaults to `const.DEFAULT_FLOW_RATES_L_MIN`).

    Returns:
        Non-negative secondary manifold flow rate [L/min].
    """
    flows = (
        flow_rates_l_min
        if flow_rates_l_min is not None
        else const.DEFAULT_FLOW_RATES_L_MIN
    )

    def _group_flow(group: str) -> float:
        raw = flows.get(group, const.DEFAULT_FLOW_RATES_L_MIN.get(group, 0.0))
        return max(0.0, float(raw)) if _is_valid_num(raw) else 0.0

    if zone_key in ("wk", "bg"):
        return _group_flow("wk") + _group_flow("gang")
    if zone_key == "kt":
        return _group_flow("kantoor")
    return _group_flow(zone_key)


def _normalize_open_zone_weights(
    open_zones: Iterable[str] | Mapping[str, float],
) -> dict[str, float]:
    """Expands zone/group aliases (`bg`, `kt`) into `[0..1]` group weights."""
    weights: dict[str, float] = {}
    if isinstance(open_zones, Mapping):
        for z, raw_u in open_zones.items():
            if not _is_valid_num(raw_u):
                continue
            u_val = max(0.0, min(1.0, float(raw_u)))
            if u_val <= 0.0:
                continue
            if z == "bg":
                weights["wk"] = max(weights.get("wk", 0.0), u_val)
                weights["gang"] = max(weights.get("gang", 0.0), u_val)
            elif z == "kt":
                weights["kantoor"] = max(weights.get("kantoor", 0.0), u_val)
            elif z in const.ALL_HYDRAULIC_GROUPS:
                weights[z] = max(weights.get(z, 0.0), u_val)
        return weights

    for z in open_zones:
        if z == "bg":
            weights["wk"] = 1.0
            weights["gang"] = 1.0
        elif z == "kt":
            weights["kantoor"] = 1.0
        elif z in const.ALL_HYDRAULIC_GROUPS:
            weights[z] = 1.0
    return weights


def _group_floor_temp(
    group: str,
    t_floor_wk_c: float,
    t_floor_kt_c: float,
    t_floor_proxy_c: Mapping[str, float],
) -> float:
    """Returns slab core temperature [°C] for hydraulic group `group`."""
    if group == "wk":
        return float(t_floor_wk_c)
    if group == "kantoor":
        return float(t_floor_kt_c)
    return float(t_floor_proxy_c[group])


def _resolve_regime2_supply_temp(
    t_sup: float,
    weights: Mapping[str, float],
    t_floor_wk_c: float,
    t_floor_kt_c: float,
    k_hx_by_group_w_k: Mapping[str, float],
    t_floor_proxy_c: Mapping[str, float],
    gamma: float,
    flow_rates_l_min: Mapping[str, float] | None,
    v_prim_l_min: float | None,
) -> float:
    """Computes effective secondary supply temp [°C] under Regime-2 bypass mixing."""
    eff_v_prim = (
        max(0.0, float(v_prim_l_min))
        if (v_prim_l_min is not None and _is_valid_num(v_prim_l_min))
        else DEFAULT_V_PRIM_20HZ_L_MIN
    )
    flows = (
        flow_rates_l_min
        if flow_rates_l_min is not None
        else const.DEFAULT_FLOW_RATES_L_MIN
    )
    v_sec_l_min = sum(
        u_val * max(0.0, float(flows.get(g, const.DEFAULT_FLOW_RATES_L_MIN[g])))
        for g, u_val in weights.items()
    )
    if v_sec_l_min <= eff_v_prim or v_sec_l_min <= 1e-9:
        return t_sup

    alpha_mix = max(0.0, min(1.0, eff_v_prim / v_sec_l_min))
    c_sec_w_k = priors.WATER_POWER_FACTOR_W_PER_LMIN_K * v_sec_l_min
    sum_uk = 0.0
    sum_uk_tfl = 0.0
    for g, u_val in weights.items():
        uk_g = u_val * float(k_hx_by_group_w_k[g])
        sum_uk += uk_g
        sum_uk_tfl += uk_g * _group_floor_temp(
            g, t_floor_wk_c, t_floor_kt_c, t_floor_proxy_c
        )
    if sum_uk <= 1e-9:
        return t_sup

    k_tot_w_k = gamma * sum_uk
    t_fl_bar = sum_uk_tfl / sum_uk
    denom = alpha_mix * c_sec_w_k + (1.0 - alpha_mix) * k_tot_w_k
    eta_reg2 = (alpha_mix * c_sec_w_k) / denom if denom > 1e-12 else 0.0
    return t_fl_bar + eta_reg2 * (t_sup - t_fl_bar)


def estimate_sink_capacity_w(
    t_supply_sec_c: float,
    open_zones: Iterable[str] | Mapping[str, float],
    t_floor_wk_c: float,
    t_floor_kt_c: float,
    k_hx_by_group_w_k: Mapping[str, float],
    t_floor_proxy_c: Mapping[str, float],
    gamma_cal: float = 1.0,
    flow_rates_l_min: Mapping[str, float] | None = None,
    v_prim_l_min: float | None = None,
    *,
    apply_regime2_mixing: bool | None = None,
) -> float:
    """Pure waterside sink uptake [W] across open loops with optional Regime 2.

    When Regime-2 mixing is enabled (either via `v_prim_l_min` being provided
    while `apply_regime2_mixing is None`, or via `apply_regime2_mixing=True`)
    and total open secondary flow `v_sec` exceeds `v_prim`, solves the exact
    closed-form 200 L buffer return-bypass mixing equilibrium (`eta_reg2`).

    Args:
        t_supply_sec_c: Candidate primary/secondary supply temperature [°C].
        open_zones: Iterable of open zone/group keys or `{group: u_eff}` map.
        t_floor_wk_c: Current `wk` slab core temperature [°C].
        t_floor_kt_c: Current `kt` slab core temperature [°C].
        k_hx_by_group_w_k: Effective pipe conductances [W/K] per group.
        t_floor_proxy_c: 1-node slab proxies [°C] for unmodeled groups.
        gamma_cal: Active 30-min telescoped calorimetric scaling factor [-].
        flow_rates_l_min: Active rotameter flow rates [L/min] per group.
        v_prim_l_min: Optional primary heat-pump flow [L/min] enabling Regime-2
            bypass mixing when `apply_regime2_mixing` is not explicitly `False`.
        apply_regime2_mixing: Optional explicit Regime-2 switch (`None` enables
            Regime 2 iff `v_prim_l_min is not None`; `True` defaults `v_prim`
            to `15.0` L/min; `False` forces Regime 1).

    Returns:
        Estimated total instantaneous secondary sink uptake [W] (`>= 0.0`).
    """
    if not _is_valid_num(t_supply_sec_c):
        return 0.0

    weights = _normalize_open_zone_weights(open_zones)
    if not weights:
        return 0.0

    t_sup = float(t_supply_sec_c)
    gamma = float(gamma_cal)
    use_regime2 = (
        bool(apply_regime2_mixing)
        if apply_regime2_mixing is not None
        else (v_prim_l_min is not None)
    )
    t_sup_eff = (
        _resolve_regime2_supply_temp(
            t_sup,
            weights,
            t_floor_wk_c,
            t_floor_kt_c,
            k_hx_by_group_w_k,
            t_floor_proxy_c,
            gamma,
            flow_rates_l_min,
            v_prim_l_min,
        )
        if use_regime2
        else t_sup
    )

    total_w = 0.0
    for g, u_val in weights.items():
        t_fl = _group_floor_temp(g, t_floor_wk_c, t_floor_kt_c, t_floor_proxy_c)
        total_w += (
            u_val * gamma * float(k_hx_by_group_w_k[g]) * max(0.0, t_sup_eff - t_fl)
        )
    return total_w


@dataclasses.dataclass(frozen=True, slots=True)
class HydraulicStepResult:
    """Outputs of a single waterside hydraulic energy-balance step.

    Attributes:
        q_fh_by_group_w: Thermal power delivered to each of the 10 groups [W].
        q_fh_wk_w: Thermal power delivered to the living-room loop (`wk`) [W].
        q_fh_kt_w: Thermal power delivered to the attic office (`kantoor`) [W].
        q_leak_1e_to_wk_w: Downward ceiling heat leak into `wk` from active
            1st-floor loops (`slaapkamer`, `kamer_1e_zuid`, `werkkamer_1e`) [W].
        t_sup_sec_c: Effective secondary manifold supply temperature [°C].
        q_sec_calorimetric_w: Single-step 200 L buffer calorimetric power [W].
        gamma_cal: Active 30-min telescoped calorimetric scale factor [-].
        f_flow_wk: Rotameter flow fraction of `wk` among open loops [-].
        f_flow_kt: Rotameter flow fraction of `kantoor` among open loops [-].
    """

    q_fh_by_group_w: dict[str, float]
    q_fh_wk_w: float
    q_fh_kt_w: float
    q_leak_1e_to_wk_w: float
    t_sup_sec_c: float
    q_sec_calorimetric_w: float
    gamma_cal: float
    f_flow_wk: float
    f_flow_kt: float


class HydraulicModel:
    """Uniform epsilon-NTU (`K_hx`) floor distribution with 30-min watcher.

    Attributes:
        flow_rates_l_min: Configured rotameter flow rates per group [L/min].
        k_hx_by_group_w_k: Effective pipe heat-transfer conductance [W/K] per
            hydraulic group.
        t_floor_proxy_c: Lightweight 1-node slab temperature estimates [°C] for
            the 8 unmodeled hydraulic groups.
        gamma_cal: Telescoped 30-minute calorimetric energy ratio clamped to
            `[0.75, 1.25]`.
    """

    @staticmethod
    def _lookup_group_val(
        mapping: Mapping[str, float] | None,
        group: str,
    ) -> float | None:
        """Resolves a group value from `mapping`, accepting `kt` for `kantoor`."""
        if mapping is None:
            return None
        if group in mapping and _is_valid_num(mapping[group]):
            return float(mapping[group])
        if group == "kantoor" and "kt" in mapping and _is_valid_num(mapping["kt"]):
            return float(mapping["kt"])
        return None

    def __init__(
        self,
        flow_rates_l_min: Mapping[str, float] | None = None,
        k_hx_by_group_w_k: Mapping[str, float] | None = None,
        buffer_offsets: contracts.BufferSensorOffsets = (priors.DAY1_BUFFER_OFFSETS),
    ) -> None:
        """Initializes the hydraulic model from rotameter flows and `K_hx` priors.

        Args:
            flow_rates_l_min: Optional mapping of group rotameter flows [L/min].
            k_hx_by_group_w_k: Optional mapping of group `K_hx` values [W/K].
            buffer_offsets: Additive 1-Wire buffer sensor corrections [°C].
        """
        self.buffer_offsets: contracts.BufferSensorOffsets = buffer_offsets
        self.flow_rates_l_min: dict[str, float] = {
            g: max(
                0.05,
                v
                if (v := self._lookup_group_val(flow_rates_l_min, g)) is not None
                else const.DEFAULT_FLOW_RATES_L_MIN[g],
            )
            for g in const.ALL_HYDRAULIC_GROUPS
        }
        if k_hx_by_group_w_k is not None:
            self.k_hx_by_group_w_k: dict[str, float] = {
                g: max(
                    1.0,
                    v
                    if (v := self._lookup_group_val(k_hx_by_group_w_k, g)) is not None
                    else scale_k_hx_eps_ntu(
                        priors.DAY1_K_HX_BY_GROUP_W_K[g],
                        const.DEFAULT_FLOW_RATES_L_MIN[g],
                        self.flow_rates_l_min[g],
                    ),
                )
                for g in const.ALL_HYDRAULIC_GROUPS
            }
        else:
            self.k_hx_by_group_w_k = {
                g: max(
                    1.0,
                    scale_k_hx_eps_ntu(
                        priors.DAY1_K_HX_BY_GROUP_W_K[g],
                        const.DEFAULT_FLOW_RATES_L_MIN[g],
                        self.flow_rates_l_min[g],
                    ),
                )
                for g in const.ALL_HYDRAULIC_GROUPS
            }

        self._proxy_specs = _PROXY_SPECS
        self.t_floor_proxy_c: dict[str, float] = {
            g: 19.0 for g in priors.UNMODELED_GROUP_THERMAL_PROPS
        }
        self._proxy_initialized: set[str] = set()
        self.gamma_cal: float = 1.0
        # Window entries: (e_prim_j, t_buf_mean_start_c, t_buf_mean_end_c, e_c2_j).
        self._cal_window: collections.deque[tuple[float, float, float, float]] = (
            collections.deque(maxlen=TELESCOPE_STEPS)
        )

    def update_flow_rates(self, flow_rates_l_min: Mapping[str, float]) -> None:
        """Updates rotameter flow rates [L/min] and scales `k_hx` via eps-NTU.

        Args:
            flow_rates_l_min: Mapping from hydraulic group name to new [L/min].
        """
        for g in const.ALL_HYDRAULIC_GROUPS:
            val = self._lookup_group_val(flow_rates_l_min, g)
            if val is not None:
                old_flow = max(0.05, self.flow_rates_l_min[g])
                new_flow = max(0.05, val)
                self.k_hx_by_group_w_k[g] = max(
                    1.0,
                    scale_k_hx_eps_ntu(self.k_hx_by_group_w_k[g], old_flow, new_flow),
                )
                self.flow_rates_l_min[g] = new_flow
        self._cal_window.clear()

    def update_k_hx(self, k_hx_by_group_w_k: Mapping[str, float]) -> None:
        """Applies calibrated `K_hx` [W/K] conductances per hydraulic group.

        Args:
            k_hx_by_group_w_k: Mapping from hydraulic group name to `K_hx` [W/K].
        """
        for g in const.ALL_HYDRAULIC_GROUPS:
            val = self._lookup_group_val(k_hx_by_group_w_k, g)
            if val is not None:
                self.k_hx_by_group_w_k[g] = max(1.0, val)
        self._cal_window.clear()

    def update_buffer_offsets(
        self,
        buffer_offsets: contracts.BufferSensorOffsets,
    ) -> None:
        """Applies calibrated 1-Wire buffer sensor offsets [°C].

        Args:
            buffer_offsets: Calibrated `BufferSensorOffsets` instance.
        """
        self.buffer_offsets = buffer_offsets
        self._cal_window.clear()

    def compute_effective_supply_temp(
        self,
        *,
        threeway_room: bool,
        v_prim_l_min: float,
        v_sec_total_l_min: float,
        t_buf_top_c: float,
        t_buf_bot_raw_c: float,
    ) -> float:
        """Computes secondary manifold supply temperature across hydraulic regimes.

        Applies `self.buffer_offsets` once to raw top and bottom 1-Wire sensors.
        Accounts for bottom return-water bypass mixing when `threeway_room` is
        True and `v_sec_total_l_min > v_prim_l_min > 1.0`, and uses calibrated
        `t_buf_top_c` directly during passive buffer harvesting.

        Args:
            threeway_room: True when the primary 3-way valve is set to `Room`.
            v_prim_l_min: Primary heat-pump water flow rate [L/min].
            v_sec_total_l_min: Total active secondary manifold flow [L/min].
            t_buf_top_c: Raw 200 L buffer tank top sensor temperature [°C].
            t_buf_bot_raw_c: Raw 200 L buffer bottom sensor temperature [°C].

        Returns:
            Effective secondary supply water temperature [°C].
        """
        t_top_cal_c = float(t_buf_top_c) + self.buffer_offsets.buf_top_offset_c
        t_bot_cal_c = float(t_buf_bot_raw_c) + self.buffer_offsets.buf_bot_offset_c
        v_prim = (
            0.0 if not _is_valid_num(v_prim_l_min) else max(0.0, float(v_prim_l_min))
        )
        v_sec = (
            0.0
            if not _is_valid_num(v_sec_total_l_min)
            else max(0.0, float(v_sec_total_l_min))
        )

        if threeway_room and v_prim > 1.0:
            alpha_mix = min(1.0, v_prim / max(v_sec, 0.1))
            return alpha_mix * t_top_cal_c + (1.0 - alpha_mix) * t_bot_cal_c
        return t_top_cal_c

    @staticmethod
    def _resolve_valve_openings(
        u_valves: Mapping[str, float],
    ) -> dict[str, float]:
        """Resolves effective valve openings `[0..1]` for all 10 groups."""
        bg_fallback = u_valves.get("bg", u_valves.get("u_eff_bg", 0.0))
        bg_val = (
            0.0
            if not _is_valid_num(bg_fallback)
            else max(0.0, min(1.0, float(bg_fallback)))
        )

        u_eff: dict[str, float] = {}
        for g in const.ALL_HYDRAULIC_GROUPS:
            raw = u_valves.get(g)
            if raw is None and g == "kantoor":
                raw = u_valves.get("kt")
            if raw is None:
                raw = u_valves.get(f"u_eff_{g}")
            if _is_valid_num(raw):
                u_eff[g] = max(0.0, min(1.0, float(raw)))
            elif g in ("wk", "gang"):
                u_eff[g] = bg_val
            else:
                u_eff[g] = 0.0
        return u_eff

    def _step_pump_off(
        self,
        step_s: float,
        t_buf_top_start_c: float,
        t_buf_top_end_c: float,
        room_temps_c: Mapping[str, float | None],
    ) -> HydraulicStepResult:
        """Fast path when secondary circulation pump is off (`u_pump == 0.0`)."""
        if self._cal_window:
            self._cal_window.clear()
        proxies = self.t_floor_proxy_c
        inited = self._proxy_initialized
        need_seed = len(inited) < _NUM_PROXY_GROUPS
        is_300 = step_s == 300.0
        for g, tau_s, a300, oma300, _, alt_key in self._proxy_specs:
            r_air = room_temps_c.get(g)
            if r_air is None:
                r_air = room_temps_c.get(alt_key)
            if r_air is not None and math.isfinite(r_air):
                t_air_g = float(r_air)
                if need_seed and g not in inited:
                    proxies[g] = t_air_g
                    inited.add(g)
                elif is_300:
                    proxies[g] = a300 * proxies[g] + oma300 * t_air_g
                else:
                    alpha = math.exp(-step_s / tau_s)
                    proxies[g] = alpha * proxies[g] + (1.0 - alpha) * t_air_g

        return HydraulicStepResult(
            q_fh_by_group_w=_ZERO_GROUP_POWERS.copy(),
            q_fh_wk_w=0.0,
            q_fh_kt_w=0.0,
            q_leak_1e_to_wk_w=0.0,
            t_sup_sec_c=(
                0.5 * (float(t_buf_top_start_c) + float(t_buf_top_end_c))
                + self.buffer_offsets.buf_top_offset_c
            ),
            q_sec_calorimetric_w=0.0,
            gamma_cal=self.gamma_cal,
            f_flow_wk=0.0,
            f_flow_kt=0.0,
        )

    def _seed_uninitialized_proxies(
        self,
        room_temps_c: Mapping[str, float | None],
    ) -> None:
        """Seeds unmodeled slab proxies from first valid room air measurement."""
        proxies = self.t_floor_proxy_c
        inited = self._proxy_initialized
        if len(inited) >= _NUM_PROXY_GROUPS:
            return
        for g, _, _, _, _, alt_key in self._proxy_specs:
            if g not in inited:
                r_val = room_temps_c.get(g)
                if r_val is None:
                    r_val = room_temps_c.get(alt_key)
                if _is_valid_num(r_val):
                    proxies[g] = float(r_val)
                    inited.add(g)

    def _update_telescoped_gamma_cal(
        self,
        *,
        threeway_room: bool,
        wp_defrost: bool,
        f_hz: float,
        u_pump: float,
        sum_q_c2_w: float,
        p_prim_into_buf_w: float,
        t_buf_mean_start: float,
        t_buf_mean_end: float,
        step_s: float,
    ) -> None:
        """Updates 30-min telescoped calorimetric watcher during steady CV runs."""
        steady_cv_step = (
            threeway_room
            and not wp_defrost
            and f_hz >= 15.0
            and u_pump >= 0.90
            and sum_q_c2_w >= 300.0
        )
        if not steady_cv_step:
            # Hold gamma_cal during buffer harvesting, DHW runs, or defrosts.
            self._cal_window.clear()
            return

        self._cal_window.append(
            (
                p_prim_into_buf_w * step_s,
                t_buf_mean_start,
                t_buf_mean_end,
                sum_q_c2_w * step_s,
            )
        )
        if len(self._cal_window) == TELESCOPE_STEPS:
            e_prim_j = sum(item[0] for item in self._cal_window)
            d_e_buf_telescoped_j = priors.C_BUF_J_K * (
                self._cal_window[-1][2] - self._cal_window[0][1]
            )
            e_sec_cal_j = e_prim_j - d_e_buf_telescoped_j
            e_c2_j = sum(item[3] for item in self._cal_window)
            if e_c2_j > 1.0e5:
                raw_gamma = e_sec_cal_j / e_c2_j
                self.gamma_cal = max(GAMMA_CAL_MIN, min(GAMMA_CAL_MAX, raw_gamma))

    def _apply_bg_clamp_override(
        self,
        u_pump: float,
        u_eff: Mapping[str, float],
        q_fh_by_group_w: dict[str, float],
        t_bg_sup_c: float | None,
        t_bg_ret_c: float | None,
        bg_ret_offset_c: float,
    ) -> None:
        """Applies optional direct BG manifold clamp-on 1-Wire override (wk + gang)."""
        if not (
            u_pump > 0.01 and _is_valid_num(t_bg_sup_c) and _is_valid_num(t_bg_ret_c)
        ):
            return
        ret_off = 0.0 if not _is_valid_num(bg_ret_offset_c) else float(bg_ret_offset_c)
        t_bg_ret_cal = float(t_bg_ret_c) + ret_off
        v_wk = u_pump * u_eff["wk"] * self.flow_rates_l_min["wk"]
        v_gang = u_pump * u_eff["gang"] * self.flow_rates_l_min["gang"]
        v_bg = v_wk + v_gang
        if v_bg > 1e-6:
            q_bg_total_w = (
                priors.WATER_POWER_FACTOR_W_PER_LMIN_K
                * v_bg
                * (float(t_bg_sup_c) - t_bg_ret_cal)
            )
            q_fh_by_group_w["wk"] = q_bg_total_w * (v_wk / v_bg)
            q_fh_by_group_w["gang"] = q_bg_total_w * (v_gang / v_bg)
        else:
            q_fh_by_group_w["wk"] = 0.0
            q_fh_by_group_w["gang"] = 0.0

    def _advance_slab_proxies(
        self,
        step_s: float,
        room_temps_c: Mapping[str, float | None],
        q_fh_by_group_w: Mapping[str, float],
    ) -> None:
        """Advances 1-node slab proxies for the 8 unmodeled groups via exact ZOH."""
        proxies = self.t_floor_proxy_c
        is_300 = step_s == 300.0
        for g, tau_s, a300, oma300, share_over_h, alt_key in self._proxy_specs:
            r_air = room_temps_c.get(g)
            if r_air is None:
                r_air = room_temps_c.get(alt_key)
            t_cur = proxies[g]
            t_air_g = float(r_air) if _is_valid_num(r_air) else t_cur
            t_eq_g = t_air_g + share_over_h * q_fh_by_group_w[g]
            if is_300:
                proxies[g] = a300 * t_cur + oma300 * t_eq_g
            else:
                alpha = math.exp(-step_s / tau_s)
                proxies[g] = alpha * t_cur + (1.0 - alpha) * t_eq_g

    def step(
        self,
        dt_s: float,
        u_pump_sec: float,
        u_valves: Mapping[str, float],
        *,
        threeway_room: bool,
        wp_defrost: bool,
        v_prim_l_min: float,
        p_prim_th_w: float,
        f_comp_hz: float,
        t_buf_top_start_c: float,
        t_buf_top_end_c: float,
        t_buf_bot_start_c: float,
        t_buf_bot_end_c: float,
        t_floor_wk_c: float,
        t_floor_kt_c: float,
        room_temps_c: Mapping[str, float | None],
        t_bg_sup_c: float | None = None,
        t_bg_ret_c: float | None = None,
        bg_ret_offset_c: float = 0.0,
    ) -> HydraulicStepResult:
        """Advances the waterside energy balance by one ZOH step (`dt_s`).

        Args:
            dt_s: Step duration in seconds.
            u_pump_sec: Time-averaged secondary circulation pump duty `[0..1]`.
            u_valves: Effective valve openings `[0..1]` (`bg` maps to both
                `wk` and `gang`).
            threeway_room: True when the primary 3-way valve is on `Room`.
            wp_defrost: True when the primary heat pump is defrosting.
            v_prim_l_min: Time-averaged primary flow rate [L/min].
            p_prim_th_w: Sub-5m integrated primary thermal power [W].
            f_comp_hz: Time-averaged compressor frequency [Hz].
            t_buf_top_start_c: 200 L buffer top temp at step start [°C].
            t_buf_top_end_c: 200 L buffer top temp at step end [°C].
            t_buf_bot_start_c: Raw 200 L buffer bottom temp at step start [°C].
            t_buf_bot_end_c: Raw 200 L buffer bottom temp at step end [°C].
            t_floor_wk_c: Current estimated `wk` slab core temperature [°C].
            t_floor_kt_c: Current estimated `kt` slab core temperature [°C].
            room_temps_c: Measured air temperatures per room [°C].
            t_bg_sup_c: Optional clamp-on BG manifold supply sensor [°C].
            t_bg_ret_c: Optional clamp-on BG manifold return sensor [°C].
            bg_ret_offset_c: Isothermal calibration offset for `t_bg_ret_c` [K].

        Returns:
            A `HydraulicStepResult` with per-group powers, ceiling leak, and
            calorimetric diagnostics.
        """
        step_s = max(1.0, float(dt_s))
        u_pump = (
            0.0
            if not _is_valid_num(u_pump_sec)
            else max(0.0, min(1.0, float(u_pump_sec)))
        )

        if u_pump == 0.0:
            return self._step_pump_off(
                step_s, t_buf_top_start_c, t_buf_top_end_c, room_temps_c
            )

        u_eff = self._resolve_valve_openings(u_valves)
        self._seed_uninitialized_proxies(room_temps_c)

        weighted_flows = {
            g: u_eff[g] * self.flow_rates_l_min[g] for g in const.ALL_HYDRAULIC_GROUPS
        }
        sum_weighted_flow = sum(weighted_flows.values())
        v_sec_total_l_min = u_pump * sum_weighted_flow

        if u_pump > 1e-3 and sum_weighted_flow > 1e-6:
            f_flow_wk = weighted_flows["wk"] / sum_weighted_flow
            f_flow_kt = weighted_flows["kantoor"] / sum_weighted_flow
        else:
            f_flow_wk = 0.0
            f_flow_kt = 0.0

        t_buf_top_mid_c = 0.5 * (float(t_buf_top_start_c) + float(t_buf_top_end_c))
        t_buf_bot_raw_mid_c = 0.5 * (float(t_buf_bot_start_c) + float(t_buf_bot_end_c))
        t_sup_sec_c = self.compute_effective_supply_temp(
            threeway_room=threeway_room,
            v_prim_l_min=v_prim_l_min,
            v_sec_total_l_min=v_sec_total_l_min,
            t_buf_top_c=t_buf_top_mid_c,
            t_buf_bot_raw_c=t_buf_bot_raw_mid_c,
        )

        # 200 L buffer tank calorimetric balance from window boundary values.
        top_off = self.buffer_offsets.buf_top_offset_c
        bot_off = self.buffer_offsets.buf_bot_offset_c
        t_buf_mean_start = 0.5 * (
            (float(t_buf_top_start_c) + top_off) + (float(t_buf_bot_start_c) + bot_off)
        )
        t_buf_mean_end = 0.5 * (
            (float(t_buf_top_end_c) + top_off) + (float(t_buf_bot_end_c) + bot_off)
        )
        d_e_buf_w = priors.C_BUF_J_K * (t_buf_mean_end - t_buf_mean_start) / step_s
        p_prim_clean = 0.0 if not _is_valid_num(p_prim_th_w) else float(p_prim_th_w)
        p_prim_into_buf_w = p_prim_clean if threeway_room else 0.0
        q_sec_calorimetric_w = (p_prim_into_buf_w - d_e_buf_w) if u_pump > 0.01 else 0.0

        # Unscaled epsilon-NTU group heat transfers.
        q_c2_by_group: dict[str, float] = {
            g: u_pump
            * u_eff[g]
            * self.k_hx_by_group_w_k[g]
            * (
                t_sup_sec_c
                - _group_floor_temp(g, t_floor_wk_c, t_floor_kt_c, self.t_floor_proxy_c)
            )
            for g in const.ALL_HYDRAULIC_GROUPS
        }

        sum_q_c2_w = sum(q_c2_by_group.values())
        f_hz = 0.0 if not _is_valid_num(f_comp_hz) else float(f_comp_hz)
        self._update_telescoped_gamma_cal(
            threeway_room=threeway_room,
            wp_defrost=wp_defrost,
            f_hz=f_hz,
            u_pump=u_pump,
            sum_q_c2_w=sum_q_c2_w,
            p_prim_into_buf_w=p_prim_into_buf_w,
            t_buf_mean_start=t_buf_mean_start,
            t_buf_mean_end=t_buf_mean_end,
            step_s=step_s,
        )

        q_fh_by_group_w: dict[str, float] = {
            g: self.gamma_cal * q_c2_by_group[g] for g in const.ALL_HYDRAULIC_GROUPS
        }
        self._apply_bg_clamp_override(
            u_pump, u_eff, q_fh_by_group_w, t_bg_sup_c, t_bg_ret_c, bg_ret_offset_c
        )

        # Downward thermal leak from active 1st-floor loops above living room.
        q_leak_1e_to_wk_w = priors.BETA_DOWN_1E_LEAK * (
            q_fh_by_group_w["slaapkamer"]
            + q_fh_by_group_w["kamer_1e_zuid"]
            + q_fh_by_group_w["werkkamer_1e"]
        )

        self._advance_slab_proxies(step_s, room_temps_c, q_fh_by_group_w)

        return HydraulicStepResult(
            q_fh_by_group_w=q_fh_by_group_w,
            q_fh_wk_w=q_fh_by_group_w["wk"],
            q_fh_kt_w=q_fh_by_group_w["kantoor"],
            q_leak_1e_to_wk_w=q_leak_1e_to_wk_w,
            t_sup_sec_c=t_sup_sec_c,
            q_sec_calorimetric_w=q_sec_calorimetric_w,
            gamma_cal=self.gamma_cal,
            f_flow_wk=f_flow_wk,
            f_flow_kt=f_flow_kt,
        )

    def effective_k_hx_by_group_w_k(self) -> dict[str, float]:
        """Returns gamma-calibrated effective pipe conductances [W/K]."""
        gamma = float(self.gamma_cal)
        return {g: float(k) * gamma for g, k in self.k_hx_by_group_w_k.items()}

    def zone_flow_l_min(self, zone_key: str) -> float:
        """Returns total secondary manifold flow [L/min] for `zone_key`."""
        return zone_flow_l_min(zone_key, self.flow_rates_l_min)

    def estimate_total_sink_capacity_w(
        self,
        t_supply_sec_c: float,
        open_zones: Iterable[str] | Mapping[str, float],
        t_floor_wk_c: float,
        t_floor_kt_c: float,
        v_prim_l_min: float | None = None,
        *,
        apply_regime2_mixing: bool | None = None,
    ) -> float:
        """Estimates waterside sink absorption [W] for anti-short-cycling checks.

        Args:
            t_supply_sec_c: Candidate secondary supply water temperature [°C].
            open_zones: Iterable of open zone/group identifiers or mapping of
                `{zone_or_group: u_eff}` (`bg` expands to `wk` and `gang`;
                `kt` maps to `kantoor`).
            t_floor_wk_c: Current `wk` slab core temperature [°C].
            t_floor_kt_c: Current `kt` slab core temperature [°C].
            v_prim_l_min: Optional primary heat-pump water flow [L/min] to
                enable closed-form Regime-2 buffer bypass mixing.
            apply_regime2_mixing: Optional explicit Regime-2 toggle (`None`
                enables Regime 2 iff `v_prim_l_min is not None`).

        Returns:
            Total instantaneous heat absorption capacity [W] across open loops.
        """
        return estimate_sink_capacity_w(
            t_supply_sec_c=t_supply_sec_c,
            open_zones=open_zones,
            t_floor_wk_c=t_floor_wk_c,
            t_floor_kt_c=t_floor_kt_c,
            k_hx_by_group_w_k=self.k_hx_by_group_w_k,
            t_floor_proxy_c=self.t_floor_proxy_c,
            gamma_cal=self.gamma_cal,
            flow_rates_l_min=self.flow_rates_l_min,
            v_prim_l_min=v_prim_l_min,
            apply_regime2_mixing=apply_regime2_mixing,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serializes hydraulic model state to a JSON-compatible dictionary.

        Returns:
            Dictionary suitable for Home Assistant `Store` persistence.
        """
        return {
            "flow_rates_l_min": dict(self.flow_rates_l_min),
            "k_hx_by_group_w_k": dict(self.k_hx_by_group_w_k),
            "buffer_offsets": self.buffer_offsets.to_dict(),
            "t_floor_proxy_c": dict(self.t_floor_proxy_c),
            "gamma_cal": float(self.gamma_cal),
            "proxy_initialized": sorted(self._proxy_initialized),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        flow_rates_l_min: Mapping[str, float] | None = None,
        k_hx_by_group_w_k: Mapping[str, float] | None = None,
        buffer_offsets: contracts.BufferSensorOffsets | None = None,
    ) -> HydraulicModel:
        """Restores a `HydraulicModel` from a persisted dictionary.

        Args:
            data: Persisted dictionary produced by `to_dict()`.
            flow_rates_l_min: Optional override for rotameter flows [L/min].
            k_hx_by_group_w_k: Optional override for `K_hx` conductances [W/K].
            buffer_offsets: Optional override for 1-Wire buffer offsets [°C].

        Returns:
            Restored `HydraulicModel` instance.
        """
        saved_flows = data.get("flow_rates_l_min")
        saved_khx = data.get("k_hx_by_group_w_k")
        eff_flows = flow_rates_l_min if flow_rates_l_min is not None else saved_flows
        eff_khx = k_hx_by_group_w_k if k_hx_by_group_w_k is not None else saved_khx
        eff_offsets = (
            buffer_offsets
            if buffer_offsets is not None
            else contracts.BufferSensorOffsets.from_dict(
                data.get("buffer_offsets"),
                defaults=priors.DAY1_BUFFER_OFFSETS,
            )
        )

        model = cls(
            flow_rates_l_min=eff_flows,
            k_hx_by_group_w_k=eff_khx,
            buffer_offsets=eff_offsets,
        )

        raw_init = data.get("proxy_initialized")
        init_list: Sequence[Any] | None = (
            raw_init
            if isinstance(raw_init, Sequence)
            and not isinstance(raw_init, (str, bytes, bytearray))
            else None
        )

        saved_proxies = data.get("t_floor_proxy_c")
        if isinstance(saved_proxies, Mapping):
            for g in priors.UNMODELED_GROUP_THERMAL_PROPS:
                if g in saved_proxies and _is_valid_num(saved_proxies[g]):
                    model.t_floor_proxy_c[g] = float(saved_proxies[g])
                    if init_list is None:
                        model._proxy_initialized.add(g)

        if init_list is not None:
            for g in init_list:
                if g in priors.UNMODELED_GROUP_THERMAL_PROPS:
                    model._proxy_initialized.add(str(g))

        gamma = data.get("gamma_cal")
        if _is_valid_num(gamma):
            model.gamma_cal = max(GAMMA_CAL_MIN, min(GAMMA_CAL_MAX, float(gamma)))

        return model
