"""Deterministic heat-pump Carnot COP, frost penalty, and power physics.

Owns the pure forward physics of the Panasonic 9 kW T-CAP heat pump:
evaporator frost penalty (`frost_penalty_factor`), space-heating Carnot COP
(`predict_cop_cv`, `predict_cop_cv_grid`), two-stage domestic hot water COP
(`predict_cop_dhw`), 19-20 Hz minimum steady thermal output
(`tcap_min_thermal_power_w`), and floor-quantized electrical power correction
(`corrected_wp_electrical_power_w`).

Does not own P1 flank-bias identification, Huber MAP calibration, or live
telemetry row extraction (`domain/calibration/cop_calibration.py`).

Units: temperatures in °C, relative humidity in %, electrical/thermal powers in
W, compressor frequency in Hz, COP dimensionless (`>= 1.0`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .. import contracts, primitives

DHW_COMP_MAX_TEMP_C: float = 51.0
BACKUP_HEATER_POWER_W: float = 3000.0
TCAP_MIN_TH_REF_W: float = 3550.0  # 19-20 Hz ref output @ (7 °C, 27 °C).
TCAP_MIN_TH_MIN_W: float = 3100.0
TCAP_MIN_TH_MAX_W: float = 4300.0


def frost_penalty_factor(t_out_c: float, rh_out_pct: float = 80.0) -> float:
    """Computes the asymmetric evaporator frost penalty factor `phi_frost`.

    Peaks at `T_out = 0.0 °C` in humid outdoor air (`RH > 70%`): above `0.0 °C`
    it decays steeply (`sigma = 1.8 °C`, zero above `+4.5 °C`) as the
    evaporator coil rises above freezing; below `0.0 °C` it decays slowly
    (`sigma = 6.0 °C`, zero below `-10.0 °C`) as air moisture content drops
    while sub-zero ambient air still impedes defrost melt.

    Args:
        t_out_c: Outdoor air temperature [°C].
        rh_out_pct: Outdoor relative humidity [%].

    Returns:
        Dimensionless frost penalty intensity in `[0.0, 1.0]`.
    """
    if not primitives.is_finite_float(t_out_c):
        return 0.0
    t_out = float(t_out_c)
    if t_out < -10.0 or t_out > 4.5:
        return 0.0

    rh = 80.0 if not primitives.is_finite_float(rh_out_pct) else float(rh_out_pct)
    rh_factor = max(0.0, min(1.0, (rh - 70.0) / 22.0))
    if rh_factor <= 0.0:
        return 0.0

    sigma_c = 1.8 if t_out >= 0.0 else 6.0
    temp_bell = math.exp(-(t_out * t_out) / (2.0 * sigma_c * sigma_c))
    return rh_factor * temp_bell


def predict_cop_cv(
    params: contracts.CopParameters,
    t_out_c: float,
    t_sup_c: float,
    rh_out_pct: float = 80.0,
) -> float:
    """Predicts net space-heating COP including primary pump and defrost loss.

    Args:
        params: Calibrated Carnot and defrost `CopParameters`.
        t_out_c: Outdoor air temperature [°C].
        t_sup_c: Heat-pump outlet / supply water temperature [°C].
        rh_out_pct: Outdoor relative humidity [%].

    Returns:
        Expected net space-heating COP (`>= 1.0`).
    """
    if not primitives.is_finite_float(t_out_c) or not primitives.is_finite_float(
        t_sup_c
    ):
        return 1.0
    t_out = float(t_out_c)
    t_sup = float(t_sup_c)
    t_evap_c = t_out - 4.0
    lift_k = max(14.0, (t_sup + 3.0) - t_evap_c)
    # Algebraically identical to `t_sup + 276.15` for all lift_k >= 14.0 while
    # preserving thermodynamic monotonicity at small lifts (< 14 K).
    t_cond_k = (t_evap_c + 273.15) + lift_k
    frost = frost_penalty_factor(t_out, rh_out_pct)
    cop = (
        params.eta_carnot_cv * (t_cond_k / lift_k) * (1.0 - params.beta_defrost * frost)
    )
    return 1.0 if not math.isfinite(cop) or cop < 1.0 else cop


def predict_cop_cv_grid(
    t_out_c: float,
    rh_out_pct: float,
    t_sup_values: Sequence[float],
    params: contracts.CopParameters,
) -> tuple[float, ...]:
    """Predicts net space-heating COP across a grid of supply temperatures.

    Evaluates `frost_penalty_factor(t_out_c, rh_out_pct)` exactly once per slot
    and applies it across all candidate supply temperatures (~6x faster on RPi 4
    than calling `predict_cop_cv` repeatedly for the same outdoor conditions).

    Args:
        t_out_c: Outdoor air temperature [°C].
        rh_out_pct: Outdoor relative humidity [%].
        t_sup_values: Sequence of candidate supply water temperatures [°C].
        params: Calibrated Carnot and defrost `CopParameters`.

    Returns:
        Tuple of expected net space-heating COPs (`>= 1.0`), aligned with
        `t_sup_values`.
    """
    if not t_sup_values:
        return ()
    if not primitives.is_finite_float(t_out_c):
        return tuple(1.0 for _ in t_sup_values)
    t_out = float(t_out_c)
    t_evap_c = t_out - 4.0
    t_evap_k = t_evap_c + 273.15
    frost = frost_penalty_factor(t_out, rh_out_pct)
    eff_eta = params.eta_carnot_cv * (1.0 - params.beta_defrost * frost)
    out: list[float] = []
    for raw_sup in t_sup_values:
        if not primitives.is_finite_float(raw_sup):
            out.append(1.0)
            continue
        lift_k = (float(raw_sup) + 3.0) - t_evap_c
        if lift_k < 14.0:
            lift_k = 14.0
        cop = eff_eta * ((t_evap_k + lift_k) / lift_k)
        out.append(1.0 if not math.isfinite(cop) or cop < 1.0 else cop)
    return tuple(out)


def tcap_min_thermal_power_w(
    t_out_c: float,
    t_sup_c: float,
) -> float:
    """Estimates steady 19-20 Hz minimum thermal output [W] of the 9 kW T-CAP.

    Models the suction-gas-pressure increase of minimum compressor thermal
    output with outdoor temperature and slight decrease with supply water
    temperature, clamped to `[3100.0, 4300.0]` W.

    Args:
        t_out_c: Outdoor dry-bulb air temperature [°C].
        t_sup_c: Heat-pump target supply water temperature [°C].

    Returns:
        Minimum steady 19-20 Hz thermal power [W] in `[3100.0, 4300.0]`.
    """
    t_out = 7.0 if not primitives.is_finite_float(t_out_c) else float(t_out_c)
    t_sup = 27.0 if not primitives.is_finite_float(t_sup_c) else float(t_sup_c)
    out_factor = max(0.0, 1.0 + 0.024 * (t_out - 7.0))
    sup_factor = max(0.0, 1.0 - 0.008 * (t_sup - 27.0))
    raw_w = TCAP_MIN_TH_REF_W * out_factor * sup_factor
    return max(TCAP_MIN_TH_MIN_W, min(TCAP_MIN_TH_MAX_W, raw_w))


def predict_cop_dhw(
    params: contracts.CopParameters,
    t_out_c: float,
    t_dhw_start_c: float,
    t_dhw_target_c: float,
    rh_out_pct: float = 80.0,
) -> float:
    """Predicts two-stage DHW run COP across the `51.0 °C` compressor ceiling.

    Below `51.0 °C`, the R410A compressor heats the tank (`+8.5 K` coil pinch);
    above `51.0 °C`, the 3 kW internal electric backup element completes the
    heating cycle at `COP = 1.0`.

    Args:
        params: Calibrated Carnot and defrost `CopParameters`.
        t_out_c: Outdoor air temperature [°C].
        t_dhw_start_c: Initial DHW tank temperature [°C].
        t_dhw_target_c: Target DHW tank setpoint [°C].
        rh_out_pct: Outdoor relative humidity [%].

    Returns:
        Harmonic energy-weighted DHW cycle COP (`>= 1.0`).
    """
    t_out = float(t_out_c)
    t_start = float(t_dhw_start_c)
    t_target = float(t_dhw_target_c)
    t_evap_c = t_out - 4.0
    frost_mult = 1.0 - params.beta_defrost * frost_penalty_factor(t_out, rh_out_pct)

    if t_target <= t_start:
        if t_target >= DHW_COMP_MAX_TEMP_C:
            return 1.0
        t_cond_c = t_target + 8.5
        lift_k = max(14.0, t_cond_c - t_evap_c)
        t_cond_k = (t_evap_c + 273.15) + lift_k
        return max(1.0, params.eta_carnot_dhw * (t_cond_k / lift_k) * frost_mult)

    dt_total = t_target - t_start
    t_comp_end = min(t_target, DHW_COMP_MAX_TEMP_C)
    dt_comp = max(0.0, t_comp_end - t_start)
    dt_heater = max(0.0, t_target - max(t_start, DHW_COMP_MAX_TEMP_C))

    if dt_comp > 0.0:
        t_cond_mean_c = 0.5 * (t_start + t_comp_end) + 8.5
        lift_k = max(14.0, t_cond_mean_c - t_evap_c)
        t_cond_k = (t_evap_c + 273.15) + lift_k
        cop_comp = max(1.0, params.eta_carnot_dhw * (t_cond_k / lift_k) * frost_mult)
    else:
        cop_comp = 1.0

    denom = (dt_comp / cop_comp) + (dt_heater / 1.0)
    if denom <= 1e-12:
        return 1.0
    return max(1.0, dt_total / denom)


def corrected_wp_electrical_power_w(
    params: contracts.CopParameters,
    p_wp_raw_el_w: float,
    f_comp_hz: float,
    *,
    internal_heater_on: bool = False,
) -> float:
    """Corrects 200 W floor-quantized Panasonic electrical power during runs.

    Args:
        params: Calibrated `CopParameters` containing `delta_p_wp_bias_w`.
        p_wp_raw_el_w: Raw Panasonic reported electrical power [W].
        f_comp_hz: Compressor operating frequency [Hz].
        internal_heater_on: True when the 3 kW internal backup heater is active.

    Returns:
        Bias- and heater-corrected heat-pump electrical power [W].
    """
    p_raw = (
        0.0
        if not primitives.is_finite_float(p_wp_raw_el_w)
        else max(0.0, float(p_wp_raw_el_w))
    )
    f_hz = 0.0 if not primitives.is_finite_float(f_comp_hz) else float(f_comp_hz)
    p_heater = BACKUP_HEATER_POWER_W if internal_heater_on else 0.0

    if f_hz > 0.0:
        return p_raw + params.delta_p_wp_bias_w + p_heater
    if internal_heater_on:
        return p_raw + p_heater
    return p_raw
