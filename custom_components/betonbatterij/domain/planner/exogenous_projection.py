"""Pure-Python projection of `HorizonForecast` into twin exogenous inputs.

Bridges generic 15-minute `HorizonForecast` slots from `domain/forecast/` to
zone-specific thermal twin `ExogenousStepInput` sequences (`exog_wk`, `exog_kt`)
for rollout evaluation, including time-based exterior screen decay and decaying
attic-office internal gains. Zero `homeassistant.*`, `numpy`, or `scipy`
imports (`"requirements": []`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .. import (
    contracts,
    primitives,
    time_utils,
)
from ..control_contracts import HorizonForecast
from ..physics import (
    building,
    solar_weather,
)

SCREEN_HOLD_S: float = 7200.0
SCREEN_RAMP_S: float = 3600.0
SCREEN_OPEN_SEASON_TEMP_C: float = 16.0
Q_INT_KT_FORECAST_TAU_S: float = 3600.0


def _finite_or(value: float, default: float) -> float:
    parsed_value = primitives.parse_finite_float(value)
    if parsed_value is not None:
        return parsed_value
    return default


def project_screen_position(
    elapsed_s: float,
    initial_pos: float,
    t_out_c: float,
    *,
    hold_s: float = SCREEN_HOLD_S,
    ramp_s: float = SCREEN_RAMP_S,
    heating_season_temp_c: float = SCREEN_OPEN_SEASON_TEMP_C,
) -> float:
    """Projects exterior screen opening `[0..100]` using time-based decay."""
    parsed_initial_pos = primitives.parse_finite_float(initial_pos)
    if parsed_initial_pos is None:
        initial_opening_pct = 100.0
    else:
        initial_opening_pct = max(0.0, min(100.0, parsed_initial_pos))

    parsed_outdoor_temp = primitives.parse_finite_float(t_out_c)
    outdoor_temp_c = 10.0 if parsed_outdoor_temp is None else parsed_outdoor_temp

    if elapsed_s <= hold_s or outdoor_temp_c >= heating_season_temp_c:
        return initial_opening_pct
    ramp_fraction = min(
        1.0,
        max(0.0, (elapsed_s - hold_s) / max(1.0, float(ramp_s))),
    )
    return initial_opening_pct + ramp_fraction * (100.0 - initial_opening_pct)


def project_horizon_exogenous(
    horizon: HorizonForecast,
    twin: contracts.ThermalTwinProtocol,
    *,
    current_screen_small_pos: float = 100.0,
    current_screen_large_pos: float = 100.0,
    live_room_temps_c: Mapping[str, float | None] | None = None,
    q_int_kt_now_w: float = 0.0,
    planned_q_fh_1e_w: Sequence[float] | None = None,
) -> tuple[
    tuple[contracts.ExogenousStepInput, ...],
    tuple[contracts.ExogenousStepInput, ...],
]:
    """Projects typed `HorizonForecast` slots into `(exog_wk, exog_kt)`."""
    if not horizon.slots:
        return (), ()

    site_geometry = contracts.SiteGeometry(
        latitude_deg=_finite_or(twin.latitude_deg, building.LATITUDE_DEG),
        longitude_deg=_finite_or(twin.longitude_deg, building.LONGITUDE_DEG),
        pv_geometry=contracts.PvGeometry(
            peak_kwp=_finite_or(twin.pv_peak_kwp, building.PV_PEAK_KWP),
            tilt_deg=_finite_or(twin.pv_tilt_deg, building.PV_TILT_DEG),
            azimuth_deg=_finite_or(twin.pv_azimuth_deg, building.PV_AZIMUTH_DEG),
        ),
    )
    wk_upper_boundary_c, kt_lower_boundary_c = (
        solar_weather.compute_interfloor_boundaries(
            room_temps_c=live_room_temps_c or {},
            last_valid_cache=twin.get_interfloor_cache(),
            ts_utc=horizon.t0_utc,
            mutate_cache=False,
        )
    )
    parsed_kt_gain_w = primitives.parse_finite_float(q_int_kt_now_w)
    if parsed_kt_gain_w is not None and parsed_kt_gain_w > 0.0:
        initial_kt_internal_gain_w = parsed_kt_gain_w
    else:
        initial_kt_internal_gain_w = 0.0

    exog_wk: list[contracts.ExogenousStepInput] = []
    exog_kt: list[contracts.ExogenousStepInput] = []
    for slot_index, forecast_slot in enumerate(horizon.slots):
        elapsed_s = float(forecast_slot.ts_utc - horizon.t0_utc)
        screen_small = project_screen_position(
            elapsed_s,
            current_screen_small_pos,
            forecast_slot.t_out_c,
        )
        screen_large = project_screen_position(
            elapsed_s,
            current_screen_large_pos,
            forecast_slot.t_out_c,
        )
        wk_irradiance_wm2, kt_irradiance_wm2, _, _ = (
            solar_weather.project_solar_irradiance(
                ts_utc=time_utils.quarter_midpoint_utc(forecast_slot.ts_utc),
                p_pv_w=forecast_slot.p_pv_forecast_w,
                p_pv_forecast_w=forecast_slot.p_pv_forecast_w,
                epex_eur_kwh=None,
                screen_small_pos=screen_small,
                screen_large_pos=screen_large,
                pv_stale=False,
                site_geometry=site_geometry,
            )
        )
        planned_1e_heat_w = 0.0
        if planned_q_fh_1e_w is not None and slot_index < len(planned_q_fh_1e_w):
            parsed_1e_heat_w = primitives.parse_finite_float(
                planned_q_fh_1e_w[slot_index]
            )
            if parsed_1e_heat_w is not None:
                planned_1e_heat_w = max(0.0, parsed_1e_heat_w)

        if initial_kt_internal_gain_w > 0.0:
            kt_internal_gain_w = initial_kt_internal_gain_w * math.exp(
                -(elapsed_s + time_utils.HALF_QUARTER_S) / Q_INT_KT_FORECAST_TAU_S
            )
        else:
            kt_internal_gain_w = 0.0

        exog_wk.append(
            contracts.ExogenousStepInput(
                t_out_c=forecast_slot.t_out_c,
                v_wind_ms=forecast_slot.v_wind_ms,
                i_sol_wm2=max(0.0, wk_irradiance_wm2),
                t_down_c=building.T_GROUND_MEAN_C,
                q_int_known_w=(
                    building.BASELOAD_WK_W
                    + building.BETA_DOWN_1E_LEAK * planned_1e_heat_w
                ),
                t_up_c=wk_upper_boundary_c,
            )
        )
        exog_kt.append(
            contracts.ExogenousStepInput(
                t_out_c=forecast_slot.t_out_c,
                v_wind_ms=forecast_slot.v_wind_ms,
                i_sol_wm2=max(0.0, kt_irradiance_wm2),
                t_down_c=kt_lower_boundary_c,
                q_int_known_w=kt_internal_gain_w,
                t_up_c=0.0,
            )
        )
    return tuple(exog_wk), tuple(exog_kt)
