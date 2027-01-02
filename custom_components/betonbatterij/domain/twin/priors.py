"""Bayesian Day-1 priors, hydraulic group priors, and calibration box bounds.

Single source of truth for all Day-1 thermal/COP/hydraulic priors and Bayesian
calibration box bounds shared by `domain/twin/` and `domain/calibration/`.
Fixed physical building, water, and valve constants live in
`domain/physics/building.py`. Contains zero Home Assistant entity IDs, zero
disk/JSON loading, and zero external dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, NamedTuple

from .. import contracts

BUF_TOP_SENSOR_OFFSET_C: float = 0.0  # Day-1 prior before 0 Hz sniffing cal
BUF_BOT_SENSOR_OFFSET_C: float = -0.33  # Raw bottom reads +0.33 deg C high
BUF_SENSOR_OFFSET_MIN_C: float = -3.0
BUF_SENSOR_OFFSET_MAX_C: float = 3.0
DAY1_BUFFER_OFFSETS: contracts.BufferSensorOffsets = contracts.BufferSensorOffsets(
    buf_top_offset_c=BUF_TOP_SENSOR_OFFSET_C,
    buf_bot_offset_c=BUF_BOT_SENSOR_OFFSET_C,
)

DAY1_PRIORS_WK: contracts.ZoneParameters = contracts.ZoneParameters(
    c_air_wh_k=450.0,
    c_floor_wh_k=8000.0,
    r_fh_k_kw=2.60,
    h_loss_w_k=65.0,
    h_up_w_k=120.0,
    h_down_w_k=9.0,
    alpha_sol=0.35,
    a_sol_m2=3.20,
    tau_d_h=1.8,
    eta_ac=0.0,
    k_hx_w_k=245.0,
)

DAY1_PRIORS_KT: contracts.ZoneParameters = contracts.ZoneParameters(
    c_air_wh_k=220.0,
    c_floor_wh_k=2400.0,
    r_fh_k_kw=5.00,
    h_loss_w_k=25.0,
    h_up_w_k=0.0,
    h_down_w_k=40.0,
    alpha_sol=0.80,
    a_sol_m2=0.40,
    tau_d_h=1.8,
    eta_ac=3.60,
    k_hx_w_k=65.0,
)

PARAM_BOUNDS_WK: Final[Mapping[str, contracts.ParameterBounds]] = MappingProxyType(
    {
        "c_floor_wh_k": contracts.ParameterBounds(
            lower=3500.0, upper=28000.0, prior_mean=8000.0, prior_std=5000.0
        ),
        "r_fh_k_kw": contracts.ParameterBounds(
            lower=1.00, upper=4.50, prior_mean=2.60, prior_std=0.70
        ),
        "h_loss_w_k": contracts.ParameterBounds(
            lower=25.0, upper=120.0, prior_mean=65.0, prior_std=18.0
        ),
        "a_sol_m2": contracts.ParameterBounds(
            lower=0.20, upper=8.00, prior_mean=3.20, prior_std=1.50
        ),
        "h_up_w_k": contracts.ParameterBounds(
            lower=80.0, upper=170.0, prior_mean=120.0, prior_std=20.0
        ),
    }
)

PARAM_BOUNDS_KT: Final[Mapping[str, contracts.ParameterBounds]] = MappingProxyType(
    {
        "c_floor_wh_k": contracts.ParameterBounds(
            lower=1500.0, upper=9000.0, prior_mean=2400.0, prior_std=1500.0
        ),
        "r_fh_k_kw": contracts.ParameterBounds(
            lower=1.80, upper=8.50, prior_mean=5.00, prior_std=1.20
        ),
        "h_loss_w_k": contracts.ParameterBounds(
            lower=12.0, upper=75.0, prior_mean=25.0, prior_std=10.0
        ),
        "a_sol_m2": contracts.ParameterBounds(
            lower=0.05, upper=3.00, prior_mean=0.40, prior_std=0.40
        ),
        "eta_ac": contracts.ParameterBounds(
            lower=1.80, upper=6.00, prior_mean=3.60, prior_std=0.70
        ),
        "h_down_w_k": contracts.ParameterBounds(
            lower=20.0, upper=75.0, prior_mean=40.0, prior_std=12.0
        ),
    }
)

DAY1_K_HX_BY_GROUP_W_K: Final[Mapping[str, float]] = MappingProxyType(
    {
        "wk": 245.0,
        "gang": 98.0,
        "slaapkamer": 110.0,
        "badkamer": 55.0,
        "werkkamer_1e": 60.0,
        "kamer_1e_midden": 60.0,
        "kamer_1e_zuid": 60.0,
        "kantoor": 65.0,
        "badkamer_boven": 55.0,
        "logeerkamer": 60.0,
    }
)


class UnmodeledGroupThermalProps(NamedTuple):
    """Thermal 1-node slab properties for an unmodeled hydraulic group."""

    c_floor_wh_k: float
    r_fh_k_kw: float


UNMODELED_GROUP_THERMAL_PROPS: Final[Mapping[str, UnmodeledGroupThermalProps]] = (
    MappingProxyType(
        {
            "gang": UnmodeledGroupThermalProps(1500.0, 2.80),
            "slaapkamer": UnmodeledGroupThermalProps(2600.0, 4.80),
            "badkamer": UnmodeledGroupThermalProps(900.0, 4.50),
            "werkkamer_1e": UnmodeledGroupThermalProps(1300.0, 5.00),
            "kamer_1e_midden": UnmodeledGroupThermalProps(1300.0, 5.00),
            "kamer_1e_zuid": UnmodeledGroupThermalProps(1300.0, 5.00),
            "badkamer_boven": UnmodeledGroupThermalProps(900.0, 4.80),
            "logeerkamer": UnmodeledGroupThermalProps(1800.0, 5.00),
        }
    )
)

DAY1_COP_PARAMS: contracts.CopParameters = contracts.CopParameters(
    eta_carnot_cv=0.48,
    beta_defrost=0.18,
    eta_carnot_dhw=0.34,
    delta_p_wp_bias_w=145.0,
)

COP_PARAM_BOUNDS: Final[Mapping[str, contracts.ParameterBounds]] = MappingProxyType(
    {
        "eta_carnot_cv": contracts.ParameterBounds(
            lower=0.34, upper=0.62, prior_mean=0.48, prior_std=0.06
        ),
        "beta_defrost": contracts.ParameterBounds(
            lower=0.05, upper=0.70, prior_mean=0.18, prior_std=0.15
        ),
        "eta_carnot_dhw": contracts.ParameterBounds(
            lower=0.22, upper=0.48, prior_mean=0.34, prior_std=0.06
        ),
        "delta_p_wp_bias_w": contracts.ParameterBounds(
            lower=50.0, upper=260.0, prior_mean=145.0, prior_std=40.0
        ),
    }
)
