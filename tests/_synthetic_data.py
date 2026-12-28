"""Shared deterministic synthetic 5-minute RingBuffer data generator.

Unifies the near-identical physics loops previously duplicated across
`tests/test_evaluation.py` and `tests/test_calibration.py` while keeping each
profile bit-exact.
"""

from __future__ import annotations

import datetime
import math
from typing import Any, Literal

from custom_components.betonbatterij import const
from custom_components.betonbatterij.domain import contracts, time_utils
from custom_components.betonbatterij.domain.physics import (
    building,
    solar_geometry,
    solar_weather,
)
from custom_components.betonbatterij.domain.twin import (
    hydraulics,
    priors,
    zoh_kalman,
)

DatasetProfile = Literal["evaluation", "calibration"]


def _step_control_evaluation(
    *,
    day_idx: int,
    mins_loc: int,
    is_sunny_day: bool,
    inject_evening_cooking_wk: bool,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Return actuator/supply tuple for the `evaluation` profile."""
    u_pump = u_bg = u_kt = f_hz = v_prim = p_ac = 0.0
    t_top, t_bot_cal = 24.0, 23.0
    ac_mode = float(const.AC_MODE_OFF)

    if inject_evening_cooking_wk:
        if 780 <= mins_loc < 990 and not is_sunny_day:
            u_pump = u_bg = 1.0
            f_hz, v_prim, t_top, t_bot_cal = 21.0, 14.5, 33.0, 29.0
    elif not is_sunny_day and (day_idx % 2 == 0) and 450 <= mins_loc < 720:
        u_pump = u_bg = u_kt = 1.0
        f_hz, v_prim, t_top, t_bot_cal = 21.0, 15.0, 33.5, 29.5
    elif not is_sunny_day and (day_idx % 2 == 1):
        if 450 <= mins_loc < 495:
            ac_mode = float(const.AC_MODE_HEAT)
            p_ac = 420.0
        elif 750 <= mins_loc < 990:
            u_pump = u_bg = 1.0
            f_hz, v_prim, t_top, t_bot_cal = 20.0, 14.0, 32.5, 28.5
    return u_pump, u_bg, u_kt, f_hz, v_prim, t_top, t_bot_cal, p_ac, ac_mode


def _step_control_calibration(
    *,
    day_idx: int,
    mins_loc: int,
    is_sunny_day: bool,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Return actuator/supply tuple for the `calibration` profile."""
    u_pump = u_bg = u_kt = f_hz = v_prim = p_ac = 0.0
    t_top, t_bot_cal = 23.5, 22.5
    ac_mode = float(const.AC_MODE_OFF)

    if is_sunny_day:
        return u_pump, u_bg, u_kt, f_hz, v_prim, t_top, t_bot_cal, p_ac, ac_mode

    if day_idx in (1, 5, 7):
        if 420 <= mins_loc < 690:
            u_pump = u_bg = 1.0
            f_hz, v_prim, t_top, t_bot_cal = 21.0, 14.5, 33.5, 29.5
        elif day_idx in (1, 5) and 810 <= mins_loc < 855:
            ac_mode = float(const.AC_MODE_HEAT)
            p_ac = 460.0
    elif 450 <= mins_loc < 495:
        ac_mode = float(const.AC_MODE_HEAT)
        p_ac = 460.0
    elif 690 <= mins_loc < 960:
        u_pump = u_bg = u_kt = 1.0
        f_hz, v_prim, t_top, t_bot_cal = 22.0, 15.5, 34.5, 30.5
    return u_pump, u_bg, u_kt, f_hz, v_prim, t_top, t_bot_cal, p_ac, ac_mode


def generate_synthetic_columns(
    n_days: int,
    params_wk: contracts.ZoneParameters,
    params_kt: contracts.ZoneParameters,
    *,
    profile: DatasetProfile = "evaluation",
    solar_enabled: bool = True,
    base_t_out_c: float | None = None,
    inject_evening_cooking_wk: bool = False,
    start_ts_utc: int | None = None,
) -> dict[str, list[float | int]]:
    """Generate physically exact multi-day 5-minute synthetic RingBuffer columns."""
    is_eval = profile == "evaluation"
    if start_ts_utc is None:
        start_ts_utc = int(
            datetime.datetime(2026, 1, 10, 0, 0, 0, tzinfo=datetime.UTC).timestamp()
        )
    if base_t_out_c is None:
        base_t_out_c = 3.0 if is_eval else 2.5

    t_out_amp = 2.2 if is_eval else 2.3
    holiday_days = (3,) if is_eval else (3, 6)
    rh_out = 82.0 if is_eval else 80.0
    p1_running_w = 750.0 if is_eval else 745.0

    n_steps = n_days * const.STEPS_PER_DAY
    cols: dict[str, list[float | int]] = {
        c: [0] * n_steps for c in const.RINGBUFFER_INT_COLS
    }
    for c in const.RINGBUFFER_FLOAT_COLS:
        cols[c] = [0.0] * n_steps

    flows = const.DEFAULT_FLOW_RATES_L_MIN
    k_hx_map = dict(priors.DAY1_K_HX_BY_GROUP_W_K)
    k_hx_map["wk"] = params_wk.k_hx_w_k
    k_hx_map["gang"] = params_wk.k_hx_w_k * (flows["gang"] / flows["wk"])
    k_hx_map["kantoor"] = params_kt.k_hx_w_k

    hyd = hydraulics.HydraulicModel(flow_rates_l_min=flows, k_hx_by_group_w_k=k_hx_map)
    st_wk = contracts.ThermalState(
        t_air_c=19.8, t_floor_c=21.2 if is_eval else 21.0, d_est_w=0.0
    )
    st_kt = contracts.ThermalState(
        t_air_c=18.8, t_floor_c=19.4 if is_eval else 19.3, d_est_w=0.0
    )
    hm_ema: float | None = None
    interfloor_cache: dict[str, tuple[float, int]] = {}
    desk_state: dict[str, Any] = {}

    for k in range(n_steps):
        ts_k = start_ts_utc + k * const.DT_STEP_S
        day_idx = k // const.STEPS_PER_DAY
        hr_loc, mn_loc = time_utils.local_hour_minute(ts_k)
        mins_loc = hr_loc * 60 + mn_loc

        fl = const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG
        if day_idx in holiday_days:
            fl &= ~const.FLAG_AANWEZIG

        t_out_raw = base_t_out_c - t_out_amp * math.cos(
            2.0 * math.pi * (mins_loc - 210.0) / 1440.0
        )
        alpha_s, _ = solar_geometry.solar_position(ts_k)

        if is_eval:
            is_sunny_day = (day_idx % 3) == 2
            peak_pv = 3900.0 if is_sunny_day else 180.0
            sin_gain = 2.2
            pv_active = alpha_s > 2.0
        else:
            is_sunny_day = solar_enabled and (day_idx in (2, 4, 8))
            peak_pv = 4100.0 if is_sunny_day else 140.0
            sin_gain = 2.25
            pv_active = alpha_s > 2.0 and solar_enabled

        p_pv = (
            min(peak_pv, peak_pv * max(0.0, math.sin(math.radians(alpha_s)) * sin_gain))
            if pv_active
            else 0.0
        )

        if is_eval:
            u_pump, u_bg, u_kt, f_hz, v_prim, t_top, t_bot_cal, p_ac, ac_mode = (
                _step_control_evaluation(
                    day_idx=day_idx,
                    mins_loc=mins_loc,
                    is_sunny_day=is_sunny_day,
                    inject_evening_cooking_wk=inject_evening_cooking_wk,
                )
            )
        else:
            u_pump, u_bg, u_kt, f_hz, v_prim, t_top, t_bot_cal, p_ac, ac_mode = (
                _step_control_calibration(
                    day_idx=day_idx,
                    mins_loc=mins_loc,
                    is_sunny_day=is_sunny_day,
                )
            )

        if u_pump > 0.5:
            fl |= const.FLAG_PUMP_SEC_ON

        u_valves: dict[str, float] = {
            "wk": u_bg,
            "gang": u_bg,
            "slaapkamer": 0.0,
            "badkamer": 0.0,
            "werkkamer_1e": 0.0,
            "kamer_1e_midden": 0.0,
            "kamer_1e_zuid": 0.0,
            "kantoor": u_kt,
            "badkamer_boven": 0.0,
            "logeerkamer": 0.0,
        }
        room_temps: dict[str, float | None] = {
            "wk": st_wk.t_air_c,
            "gang": st_wk.t_air_c - 0.8,
            "slaapkamer": 18.0,
            "badkamer": 18.5,
            "werkkamer_1e": 18.0,
            "kamer_1e_midden": 18.0,
            "kamer_1e_zuid": 18.0,
            "kantoor": st_kt.t_air_c,
            "badkamer_boven": 18.0,
            "logeerkamer": 17.5,
        }

        q_exp_wk = u_pump * u_bg * k_hx_map["wk"] * max(0.0, t_top - st_wk.t_floor_c)
        q_exp_gang = (
            u_pump * u_bg * k_hx_map["gang"] * max(0.0, t_top - (st_wk.t_floor_c - 0.5))
        )
        q_exp_kt = (
            u_pump * u_kt * k_hx_map["kantoor"] * max(0.0, t_top - st_kt.t_floor_c)
        )
        p_prim = (q_exp_wk + q_exp_gang + q_exp_kt) if f_hz > 0.0 else 0.0
        t_bot_raw = t_bot_cal - priors.BUF_BOT_SENSOR_OFFSET_C

        hyd_res = hyd.step(
            hydraulics.HydraulicStepInput(
                dt_s=float(const.DT_STEP_S),
                u_pump_sec=u_pump,
                u_valves=u_valves,
                threeway_room=True,
                wp_defrost=False,
                v_prim_l_min=v_prim,
                p_prim_th_w=p_prim,
                f_comp_hz=f_hz,
                t_buf_top_start_c=t_top,
                t_buf_top_end_c=t_top,
                t_buf_bot_start_c=t_bot_raw,
                t_buf_bot_end_c=t_bot_raw,
                t_floor_wk_c=st_wk.t_floor_c,
                t_floor_kt_c=st_kt.t_floor_c,
                room_temps_c=room_temps,
            )
        )
        q_wk = hyd_res.q_fh_wk_w
        q_kt = hyd_res.q_fh_kt_w

        hm_ema = (
            t_out_raw if hm_ema is None else (t_out_raw / 6.0) + (5.0 / 6.0) * hm_ema
        )
        t_out_k = solar_weather.select_outdoor_temp(
            ts_utc=ts_k,
            t_dak_c=t_out_raw,
            t_weather_c=t_out_raw,
            t_hm_ema_c=hm_ema,
        )
        i_wk, i_kt, _, _ = solar_weather.project_solar_irradiance(
            ts_utc=ts_k,
            p_pv_w=p_pv,
            p_pv_forecast_w=p_pv,
            epex_eur_kwh=0.18,
            screen_small_pos=100.0,
            screen_large_pos=100.0,
            pv_stale=False,
        )
        t_up_wk, t_dn_kt = solar_weather.compute_interfloor_boundaries(
            room_temps_c=room_temps,
            last_valid_cache=interfloor_cache,
            ts_utc=ts_k,
        )
        q_int_wk = building.BASELOAD_WK_W + max(0.0, hyd_res.q_leak_1e_to_wk_w)
        q_int_kt, q_ac_base = solar_weather.compute_internal_and_ac_loads_kt(
            p_desk_w=None,
            pir_occ=0.0,
            p_growlights_w=0.0,
            p_el_ac_w=p_ac,
            ac_mode_code=ac_mode,
            ac_defrost=False,
            t_out_c=t_out_k,
            eta_ac=params_kt.eta_ac,
            desk_state=desk_state,
            dt_s=float(const.DT_STEP_S),
        )
        q_ac_kt = solar_weather.compute_ac_heating_power_w(
            p_el_ac_w=p_ac,
            ac_mode_code=ac_mode,
            ac_defrost=False,
            t_out_c=t_out_k,
            eta_ac=params_kt.eta_ac,
            base_q_ac_w=q_ac_base,
        )

        q_unmodeled_wk = (
            950.0
            if (
                is_eval
                and inject_evening_cooking_wk
                and (fl & const.FLAG_AANWEZIG)
                and 1095 <= mins_loc < 1140
            )
            else 0.0
        )

        if k > 0:
            st_wk = zoh_kalman.propagate_open_loop_step(
                state=st_wk,
                params=params_wk,
                exog=contracts.ExogenousStepInput(
                    t_out_c=t_out_k,
                    v_wind_ms=2.5,
                    i_sol_wm2=i_wk,
                    t_down_c=building.T_GROUND_MEAN_C,
                    q_int_known_w=q_int_wk + q_unmodeled_wk,
                    t_up_c=t_up_wk,
                ),
                q_fh_w=q_wk,
                q_ac_w=0.0,
                dt_s=float(const.DT_STEP_S),
            )
            st_kt = zoh_kalman.propagate_open_loop_step(
                state=st_kt,
                params=params_kt,
                exog=contracts.ExogenousStepInput(
                    t_out_c=t_out_k,
                    v_wind_ms=2.5,
                    i_sol_wm2=i_kt,
                    t_down_c=t_dn_kt,
                    q_int_known_w=q_int_kt,
                    t_up_c=0.0,
                ),
                q_fh_w=q_kt,
                q_ac_w=q_ac_kt,
                dt_s=float(const.DT_STEP_S),
            )

        cols["ts_utc"][k] = ts_k
        cols["flags"][k] = fl
        cols["u_eff_bg"][k] = u_bg
        cols["u_eff_kantoor"][k] = u_kt
        cols["u_pump_sec"][k] = u_pump
        cols["t_air_wk_c"][k] = st_wk.t_air_c
        cols["t_air_slaapkamer_c"][k] = 18.0
        cols["t_air_badkamer_c"][k] = 18.5
        cols["t_air_werkkamer_1e_c"][k] = 18.0
        cols["t_air_kamer_1e_midden_c"][k] = 18.0
        cols["t_air_kamer_1e_zuid_c"][k] = 18.0
        cols["t_air_kantoor_c"][k] = st_kt.t_air_c
        cols["t_air_badkamer_boven_c"][k] = 18.0
        cols["t_air_logeerkamer_c"][k] = 17.5
        cols["v_prim_l_min"][k] = v_prim
        cols["t_wp_out_c"][k] = t_top + 2.5 if f_hz > 0.0 else t_top
        cols["t_wp_in_c"][k] = t_top - 0.5 if f_hz > 0.0 else t_top
        cols["p_prim_th_w"][k] = p_prim
        cols["f_comp_hz"][k] = f_hz
        cols["p_wp_raw_el_w"][k] = 600.0 if f_hz > 0.0 else 0.0
        cols["t_buf_top_start_c"][k] = t_top
        cols["t_buf_top_end_c"][k] = t_top
        cols["t_buf_bot_start_c"][k] = t_bot_raw
        cols["t_buf_bot_end_c"][k] = t_bot_raw
        cols["t_dhw_top_c"][k] = 48.0
        cols["t_dhw_bot_c"][k] = 42.0
        cols["p_p1_net_w"][k] = (p1_running_w if f_hz > 0.0 else 250.0) - p_pv
        cols["t_out_dak_c"][k] = t_out_raw
        cols["t_out_weather_c"][k] = t_out_raw
        cols["t_out_hm_c"][k] = t_out_raw
        cols["rh_out_pct"][k] = rh_out
        cols["v_wind_ms"][k] = 2.5
        cols["p_pv_w"][k] = p_pv
        cols["p_pv_forecast_w"][k] = p_pv
        cols["epex_eur_kwh"][k] = 0.18
        cols["screen_small_pos"][k] = 100.0
        cols["screen_large_pos"][k] = 100.0
        cols["p_el_ac_kt_w"][k] = p_ac
        cols["ac_mode_code"][k] = ac_mode
        cols["p_desk_kt_w"][k] = math.nan
        cols["t_bg_sup_c"][k] = math.nan
        cols["t_bg_ret_c"][k] = math.nan
        cols["t_floor_surf_meas_wk_c"][k] = math.nan
        if is_eval:
            cols["t_floor_wk_c"][k] = st_wk.t_floor_c
            cols["q_fh_wk_w"][k] = q_wk
            cols["t_floor_kt_c"][k] = st_kt.t_floor_c
            cols["q_fh_kt_w"][k] = q_kt

    return cols
