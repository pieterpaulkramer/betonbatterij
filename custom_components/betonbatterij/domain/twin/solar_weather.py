"""Solar geometry, glazing optics, outdoor selection, and zone load models.

Owns pure-Python NOAA solar position geometry, multi-pane Fresnel incidence
angle modifier (IAM), PV-to-facade/roof irradiance projection with exterior
screen attenuation and negative-EPEX curtailment detection, sun-guarded outdoor
temperature selection, soft 1st-floor interfloor boundaries, and attic-office
internal/split-AC thermal power modeling (`compute_ac_heating_power_w`,
`compute_internal_and_ac_loads_kt`).

Does not own timezone conversions (`preprocessing.py`), PVC floor surface
temperature estimation (`zoh_kalman.py`), or RingBuffer ETL (`preprocessing.py`).

Units: angles in degrees, irradiance in W/m², temperatures in °C, thermal and
electrical powers in W, time in s.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from custom_components.betonbatterij import const

from .. import contracts, primitives
from ..solar_geometry import (
    angular_diff_deg as _angular_diff_deg,
)
from ..solar_geometry import (
    clear_sky_poa_components as _clear_sky_poa_components,
)
from ..solar_geometry import (
    clear_sky_poa_wm2 as clear_sky_poa_wm2,
)
from ..solar_geometry import (
    fresnel_iam as fresnel_iam,
)
from ..solar_geometry import (
    solar_position as solar_position,
)
from . import priors

INTERFLOOR_HOLD_MAX_S: int = 43_200  # 12 h soft hold for 1st-floor ZHA sensors.
DESK_ON_THRESHOLD_W: float = 35.0
DESK_OFF_THRESHOLD_W: float = 22.0
DESK_HOLD_S: float = 600.0  # 10 min coffee-break hold.
DESK_METABOLIC_GAIN_W: float = 85.0
PIR_OCC_THRESHOLD: float = 0.05
PIR_HOLD_S: float = 900.0  # 15 min occupancy hold.
PIR_STUCK_MAX_S: float = 72_000.0  # 20 h continuous ON => stuck sensor guard.
PIR_WORKPLACE_GAIN_W: float = 140.0

_SOUTH_1E_GROUP: tuple[str, ...] = (
    "kamer_1e_midden",
    "kamer_1e_zuid",
    "werkkamer_1e",
)
_NORTH_1E_GROUP: tuple[str, ...] = ("slaapkamer", "badkamer")
_ALL_1E_ROOMS: tuple[str, ...] = (
    "slaapkamer",
    "kamer_1e_zuid",
    "werkkamer_1e",
    "kamer_1e_midden",
    "badkamer",
)


AC_STANDBY_POWER_W: float = 3.0
AC_ACTIVE_POWER_MIN_W: float = 25.0


def ac_heating_cop_scale(t_out_c: float) -> float:
    """Temperature-dependent split-AC heating COP multiplier (ref 1.0 @ 7 °C)."""
    return max(0.60, min(1.35, 1.0 + 0.025 * (t_out_c - 7.0)))


def project_solar_irradiance(
    ts_utc: int,
    p_pv_w: float,
    p_pv_forecast_w: float = 0.0,
    epex_eur_kwh: float | None = None,
    screen_small_pos: float = 100.0,
    screen_large_pos: float = 100.0,
    *,
    pv_stale: bool = False,
    site_geometry: contracts.SiteGeometry = priors.DEFAULT_SITE_GEOMETRY,
) -> tuple[float, float, float, bool]:
    """Projects roof PV output onto living-room glazing and attic roof planes.

    Decomposes roof plane-of-array irradiance via clear-sky index `k_c` into
    direct beam and diffuse sky components, projects onto the `90°/175°`
    vertical South facade (with HR++ vs PV IAM ratio, horizon taper `< 5°`,
    and `0.35/0.65` exterior screen attenuation) and `38°` attic roof, and
    detects negative-EPEX curtailment or stale inverter telemetry.

    Args:
        ts_utc: Unix timestamp in seconds (UTC).
        p_pv_w: Measured PV inverter AC power [W].
        p_pv_forecast_w: Forecast.Solar clear/cloud power estimate [W].
        epex_eur_kwh: Optional day-ahead electricity price [EUR/kWh] (`None`
            disables negative-EPEX curtailment detection).
        screen_small_pos: Small exterior screen opening (`0..100`, `100 = open`).
        screen_large_pos: Large exterior screen opening (`0..100`, `100 = open`).
        pv_stale: True when PV telemetry has been stale for more than 20 min.
        site_geometry: Site latitude/longitude and optional PV panel geometry
            (defaults to `priors.DEFAULT_SITE_GEOMETRY`).

    Returns:
        A tuple `(i_sol_wk_wm2, i_sol_kt_wm2, tau_screen_wk, pv_fallback_used)`,
        where `i_sol_wk_wm2` is screen-attenuated vertical South window
        irradiance [W/m²], `i_sol_kt_wm2` is `38°` attic roof irradiance [W/m²],
        `tau_screen_wk` is effective screen transmittance in `[0.10, 1.0]`, and
        `pv_fallback_used` indicates `p_pv_forecast_w` substitution.
    """
    pos_small = (
        100.0
        if not primitives.is_finite_float(screen_small_pos)
        else max(0.0, min(100.0, float(screen_small_pos)))
    )
    pos_large = (
        100.0
        if not primitives.is_finite_float(screen_large_pos)
        else max(0.0, min(100.0, float(screen_large_pos)))
    )
    open_frac = (
        priors.SCREEN_SMALL_WEIGHT * pos_small + priors.SCREEN_LARGE_WEIGHT * pos_large
    ) / 100.0

    # Closed screens transmit 10% of direct beam and 45% of diffuse daylight.
    eta_scr_dir = 0.10 + 0.90 * open_frac
    eta_scr_diff = 0.45 + 0.55 * open_frac

    pv_missing = not primitives.is_finite_float(p_pv_w)
    p_fc_clean = (
        0.0
        if not primitives.is_finite_float(p_pv_forecast_w)
        else max(0.0, float(p_pv_forecast_w))
    )
    epex_clean = primitives.parse_finite_float(epex_eur_kwh)

    curtailment_detected = (
        not pv_missing
        and epex_clean is not None
        and epex_clean <= 0.015
        and float(p_pv_w) < 80.0
        and p_fc_clean > 350.0
    )
    if pv_stale or pv_missing or curtailment_detected:
        p_eff_w = p_fc_clean
        pv_fallback_used = True
    else:
        p_eff_w = max(0.0, float(p_pv_w))
        pv_fallback_used = False

    if p_eff_w <= 0.0:
        return 0.0, 0.0, eta_scr_dir, pv_fallback_used

    elev_deg, az_deg = solar_position(
        ts_utc,
        lat_deg=site_geometry.latitude_deg,
        lon_deg=site_geometry.longitude_deg,
    )
    if elev_deg <= 0.0:
        return 0.0, 0.0, eta_scr_dir, pv_fallback_used

    pv = site_geometry.pv_geometry
    pv_peak_kwp = pv.peak_kwp if pv is not None else None
    pv_tilt_deg = pv.tilt_deg if pv is not None else None
    pv_azimuth_deg = pv.azimuth_deg if pv is not None else None
    eff_pv_kwp = (
        float(pv_peak_kwp)
        if primitives.is_finite_float(pv_peak_kwp) and float(pv_peak_kwp) > 0.0
        else priors.PV_PEAK_KWP
    )
    eff_pv_tilt_deg = (
        float(pv_tilt_deg)
        if primitives.is_finite_float(pv_tilt_deg) and 0.0 <= float(pv_tilt_deg) <= 90.0
        else priors.PV_TILT_DEG
    )
    eff_pv_az_deg = (
        float(pv_azimuth_deg)
        if primitives.is_finite_float(pv_azimuth_deg)
        and 0.0 <= float(pv_azimuth_deg) <= 360.0
        else priors.PV_AZIMUTH_DEG
    )

    i_dak_wm2 = p_eff_w / eff_pv_kwp

    alpha_rad = math.radians(elev_deg)
    sin_alpha = math.sin(alpha_rad)
    cos_alpha = math.cos(alpha_rad)
    beta_pv_rad = math.radians(eff_pv_tilt_deg)

    i_poa_clear, dni_clear, cos_dak_pos = _clear_sky_poa_components(
        elev_deg, az_deg, eff_pv_tilt_deg, eff_pv_az_deg
    )
    i_dak_clear = max(25.0, i_poa_clear)

    d_az_wk_deg = _angular_diff_deg(az_deg, priors.WINDOW_WK_AZIMUTH_DEG)
    if abs(d_az_wk_deg) >= 90.0:
        cos_wk_pos = 0.0
    else:
        cos_wk_pos = max(0.0, cos_alpha * math.cos(math.radians(d_az_wk_deg)))

    beta_kt_rad = math.radians(priors.ROOF_KT_TILT_DEG)
    d_az_kt_deg = _angular_diff_deg(az_deg, priors.PV_AZIMUTH_DEG)
    cos_d_az_kt = math.cos(math.radians(d_az_kt_deg))
    cos_kt_pos = max(
        0.0,
        sin_alpha * math.cos(beta_kt_rad)
        + cos_alpha * math.sin(beta_kt_rad) * cos_d_az_kt,
    )

    # Smooth clear-sky index decomposition into direct and diffuse irradiance.
    k_c = max(0.0, min(1.15, i_dak_wm2 / i_dak_clear))
    if cos_dak_pos <= 0.0 or k_c <= 0.25:
        f_dir = 0.0
    else:
        f_dir_clear = min(0.90, (dni_clear * cos_dak_pos) / i_dak_clear)
        ramp = min(1.0, (k_c - 0.25) / 0.55)
        smooth_ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        f_dir = f_dir_clear * smooth_ramp

    i_dir_dak = f_dir * i_dak_wm2
    i_diff_dak = (1.0 - f_dir) * i_dak_wm2

    # Horizon taper below 5° solar elevation and low-sun denominator clamp.
    w_hor = 1.0 if elev_deg >= 5.0 else max(0.0, elev_deg / 5.0)
    denom_dak = max(0.15, cos_dak_pos)

    if cos_wk_pos > 0.0 and i_dir_dak > 0.0:
        iam_hrpp = fresnel_iam(cos_wk_pos, glazing_panes=2)
        iam_pv = max(0.05, fresnel_iam(cos_dak_pos, glazing_panes=1))
        geom_wk = w_hor * (cos_wk_pos / denom_dak) * (iam_hrpp / iam_pv)
    else:
        geom_wk = 0.0

    if eff_pv_tilt_deg == priors.PV_TILT_DEG:
        wk_diff_factor = 0.54
    else:
        ref_svf = 1.0 + math.cos(math.radians(priors.PV_TILT_DEG))
        wk_diff_factor = 0.54 * ref_svf / max(1e-6, 1.0 + math.cos(beta_pv_rad))

    i_wk_dir_open = geom_wk * i_dir_dak
    i_wk_diff_open = wk_diff_factor * i_diff_dak
    i_wk_open = i_wk_dir_open + i_wk_diff_open

    i_sol_wk_wm2 = eta_scr_dir * i_wk_dir_open + eta_scr_diff * i_wk_diff_open
    tau_screen_wk = (i_sol_wk_wm2 / i_wk_open) if i_wk_open > 1e-6 else eta_scr_dir

    svf_kt_ratio = (1.0 + math.cos(beta_kt_rad)) / (1.0 + math.cos(beta_pv_rad))
    i_sol_kt_wm2 = (
        w_hor * (cos_kt_pos / denom_dak) * i_dir_dak + svf_kt_ratio * i_diff_dak
    )

    return i_sol_wk_wm2, i_sol_kt_wm2, tau_screen_wk, pv_fallback_used


def select_outdoor_temp(
    ts_utc: int,
    t_dak_c: float | None,
    t_weather_c: float | None,
    t_hm_ema_c: float | None,
    hm_bias_c: float = 0.0,
    lat_deg: float = priors.LATITUDE_DEG,
    lon_deg: float = priors.LONGITUDE_DEG,
) -> float:
    """Selects outdoor air temperature with summer sun-guard and fallbacks.

    When `0 < alpha_s < 18°` and `gamma_s < 130°`, direct low eastern sunlight
    can bias `t_dak_c` upward, so it is clamped against `t_hm_ema_c + hm_bias_c + 1.0`.
    Falls back along `t_dak_c -> t_weather_c -> t_hm_ema_c + hm_bias_c -> 10.0`.

    Args:
        ts_utc: Unix timestamp in seconds (UTC).
        t_dak_c: Primary `0.01 °C` roof/garden thermometer reading [°C].
        t_weather_c: Meteorological forecast outdoor temperature [°C].
        t_hm_ema_c: 30-min EMA-filtered HeishaMon outdoor sensor [°C].
        hm_bias_c: Calibrated offset added to `t_hm_ema_c` [°C].
        lat_deg: Observer latitude in degrees North.
        lon_deg: Observer longitude in degrees East.

    Returns:
        Best available outdoor dry-bulb temperature [°C].
    """
    bias = 0.0 if not primitives.is_finite_float(hm_bias_c) else float(hm_bias_c)

    if primitives.is_finite_float(t_dak_c):
        t_dak = float(t_dak_c)
        if primitives.is_finite_float(t_hm_ema_c):
            clamp_ref: float | None = float(t_hm_ema_c) + bias + 1.0
        elif primitives.is_finite_float(t_weather_c):
            clamp_ref = float(t_weather_c) + 1.0
        else:
            clamp_ref = None
        if clamp_ref is not None and t_dak > clamp_ref:
            elev_deg, az_deg = solar_position(ts_utc, lat_deg=lat_deg, lon_deg=lon_deg)
            if 0.0 < elev_deg < 18.0 and az_deg < 130.0:
                return clamp_ref
        return t_dak

    if primitives.is_finite_float(t_weather_c):
        return float(t_weather_c)
    if primitives.is_finite_float(t_hm_ema_c):
        return float(t_hm_ema_c) + bias
    return 10.0


def compute_interfloor_boundaries(
    room_temps_c: Mapping[str, float | None],
    last_valid_cache: Mapping[str, tuple[float, int]] | None = None,
    ts_utc: int = 0,
    *,
    mutate_cache: bool = True,
) -> tuple[float, float]:
    """Computes soft 1st-floor boundary temperatures `(t_up_wk_c, t_down_kt_c)`.

    Holds each 1st-floor ZHA sensor value for up to 12 hours (`43200 s`) in
    `last_valid_cache` (updated in place only when `mutate_cache=True` and
    `last_valid_cache` is a mutable `dict`) and falls back to North/South
    1st-floor peer averages during longer dropouts.

    Args:
        room_temps_c: Mapping from room name (or `t_air_<room>_c`) to [°C].
        last_valid_cache: Optional cache mapping room name to
            `(last_temp_c, last_ts_utc)`.
        ts_utc: Current Unix timestamp in seconds (UTC).
        mutate_cache: When `False`, performs a read-only cache lookup without
            mutating `last_valid_cache`.

    Returns:
        A tuple `(t_up_wk_c, t_down_kt_c)`, where `t_up_wk_c` is the weighted
        ceiling boundary above `wk`
        (`(2*slaapkamer + kamer_1e_zuid + werkkamer_1e)/4`) and `t_down_kt_c`
        is the floor boundary below `kt` (`0.5*(kamer_1e_midden + badkamer)`).
    """
    resolved: dict[str, float] = {}

    for room in _ALL_1E_ROOMS:
        raw_val = room_temps_c.get(room)
        if not primitives.is_finite_float(raw_val):
            raw_val = room_temps_c.get(f"t_air_{room}_c")

        if primitives.is_finite_float(raw_val):
            val = float(raw_val)
            resolved[room] = val
            if mutate_cache and isinstance(last_valid_cache, dict):
                last_valid_cache[room] = (val, ts_utc)
        elif last_valid_cache is not None and room in last_valid_cache:
            cached_temp, cached_ts = last_valid_cache[room]
            age_s = ts_utc - cached_ts
            if 0 <= age_s <= INTERFLOOR_HOLD_MAX_S and primitives.is_finite_float(
                cached_temp
            ):
                resolved[room] = float(cached_temp)

    # Group fallback for any room still missing after the 12-hour hold.
    for room in _ALL_1E_ROOMS:
        if room in resolved:
            continue
        own_group = _SOUTH_1E_GROUP if room in _SOUTH_1E_GROUP else _NORTH_1E_GROUP
        group_vals = [resolved[r] for r in own_group if r in resolved]
        if group_vals:
            resolved[room] = sum(group_vals) / len(group_vals)
        elif resolved:
            resolved[room] = sum(resolved.values()) / len(resolved)
        else:
            resolved[room] = 18.0

    t_up_wk_c = 0.25 * (
        2.0 * resolved["slaapkamer"]
        + resolved["kamer_1e_zuid"]
        + resolved["werkkamer_1e"]
    )
    t_down_kt_c = 0.5 * (resolved["kamer_1e_midden"] + resolved["badkamer"])
    return t_up_wk_c, t_down_kt_c


def compute_ac_heating_power_w(
    p_el_ac_w: float,
    ac_mode_code: float,
    *,
    ac_defrost: bool,
    t_out_c: float,
    eta_ac: float,
    base_q_ac_w: float | None = None,
) -> float:
    """Computes net split-AC thermal power delivered to `kantoor` air node [W].

    Single source of truth for split-AC heating, defrost heat extraction, and
    cooling/dry thermal loads across real-time processing, history replay,
    trajectory calibration, and forward simulation.

    Args:
        p_el_ac_w: Measured split-AC electrical power [W].
        ac_mode_code: Numeric AC mode (`const.AC_MODE_*`).
        ac_defrost: True when split-AC outdoor unit defrost is active.
        t_out_c: Outdoor air temperature [°C].
        eta_ac: Net split-AC heating efficiency at desk height @ 7 °C [-].
        base_q_ac_w: Optional precomputed baseline AC load for non-heating
            modes [W]. When `None`, cooling (`-3.5 * P_net`) and dry
            (`-2.5 * P_net`) modes are computed directly.

    Returns:
        Net convective thermal power delivered to `kantoor` air node [W] (negative
        during defrost or cooling/dry modes).
    """
    p_ac = (
        0.0 if not primitives.is_finite_float(p_el_ac_w) else max(0.0, float(p_el_ac_w))
    )
    mode = (
        0
        if not primitives.is_finite_float(ac_mode_code)
        else round(float(ac_mode_code))
    )
    t_out = 7.0 if not primitives.is_finite_float(t_out_c) else float(t_out_c)

    if ac_defrost:
        if base_q_ac_w is not None and base_q_ac_w < 0.0:
            return float(base_q_ac_w)
        return -min(200.0, 50.0 + 0.15 * max(0.0, p_ac - AC_STANDBY_POWER_W))
    if mode == int(const.AC_MODE_HEAT) and p_ac > AC_ACTIVE_POWER_MIN_W:
        return (p_ac - AC_STANDBY_POWER_W) * float(eta_ac) * ac_heating_cop_scale(t_out)
    if base_q_ac_w is not None:
        return float(base_q_ac_w)
    if mode == int(const.AC_MODE_COOL) and p_ac > AC_ACTIVE_POWER_MIN_W:
        return -3.5 * (p_ac - AC_STANDBY_POWER_W)
    if mode == int(const.AC_MODE_DRY) and p_ac > AC_ACTIVE_POWER_MIN_W:
        return -2.5 * (p_ac - AC_STANDBY_POWER_W)
    return 0.0


def compute_internal_and_ac_loads_kt(
    p_desk_w: float | None,
    pir_occ: float,
    p_growlights_w: float,
    p_el_ac_w: float,
    ac_mode_code: float,
    *,
    ac_defrost: bool,
    t_out_c: float,
    eta_ac: float,
    desk_state: dict[str, Any] | None = None,
    dt_s: float = float(const.DT_STEP_S),
) -> tuple[float, float]:
    """Computes internal gains and split-AC thermal load for attic `kantoor`.

    Mutates `desk_state` in place when provided to track Schmitt-trigger
    hysteresis and 10-min / 15-min occupancy hold timers.

    Args:
        p_desk_w: Optional smart-plug power on the office desk [W], or `None`
            until installed (activating automatic PIR fallback).
        pir_occ: Time-averaged split-AC occupancy radar fraction in `[0, 1]`.
        p_growlights_w: Measured grow-light electrical power [W].
        p_el_ac_w: Measured MHI split-AC electrical power [W].
        ac_mode_code: Numeric AC mode (`const.AC_MODE_*`).
        ac_defrost: True when split-AC outdoor unit is in defrost.
        t_out_c: Outdoor air temperature [°C].
        eta_ac: Calibrated net heating efficiency at desk height @ 7 °C [-].
        desk_state: Optional mutable dictionary storing hysteresis/hold timers.
        dt_s: Step duration in seconds.

    Returns:
        A tuple `(q_int_kt_w, q_ac_kt_w)` in Watts, representing known internal
        heat gains and net split-AC thermal power (negative during defrost or
        cooling/dry modes).
    """
    state = desk_state if desk_state is not None else {}
    step_s = max(0.0, float(dt_s))

    q_grow_w = (
        0.0
        if not primitives.is_finite_float(p_growlights_w)
        else max(0.0, float(p_growlights_w))
    )

    if primitives.is_finite_float(p_desk_w) and float(p_desk_w) >= 0.0:
        p_desk = float(p_desk_w)
        prev_active = bool(state.get("desk_active", False))
        if p_desk >= DESK_ON_THRESHOLD_W:
            active_now = True
        elif p_desk <= DESK_OFF_THRESHOLD_W:
            active_now = False
        else:
            active_now = prev_active

        if active_now:
            person_present = True
            new_hold_s = DESK_HOLD_S
        else:
            prev_hold_s = float(state.get("desk_hold_s", 0.0))
            if prev_hold_s > 0.0:
                person_present = True
                new_hold_s = max(0.0, prev_hold_s - step_s)
            else:
                person_present = False
                new_hold_s = 0.0

        state["desk_active"] = active_now
        state["desk_hold_s"] = new_hold_s
        q_workplace_w = p_desk + (DESK_METABOLIC_GAIN_W if person_present else 0.0)
    else:
        pir_val = 0.0 if not primitives.is_finite_float(pir_occ) else float(pir_occ)
        if pir_val > PIR_OCC_THRESHOLD:
            consec_on_s = float(state.get("pir_consec_on_s", 0.0)) + step_s
            state["pir_consec_on_s"] = consec_on_s
            if consec_on_s >= PIR_STUCK_MAX_S:
                pir_present = False
                new_pir_hold_s = 0.0
            else:
                pir_present = True
                new_pir_hold_s = PIR_HOLD_S
        else:
            state["pir_consec_on_s"] = 0.0
            prev_pir_hold_s = float(state.get("pir_hold_s", 0.0))
            if prev_pir_hold_s > 0.0:
                pir_present = True
                new_pir_hold_s = max(0.0, prev_pir_hold_s - step_s)
            else:
                pir_present = False
                new_pir_hold_s = 0.0

        state["pir_hold_s"] = new_pir_hold_s
        q_workplace_w = PIR_WORKPLACE_GAIN_W if pir_present else 0.0

    q_int_kt_w = q_grow_w + q_workplace_w
    q_ac_kt_w = compute_ac_heating_power_w(
        p_el_ac_w=p_el_ac_w,
        ac_mode_code=ac_mode_code,
        ac_defrost=ac_defrost,
        t_out_c=t_out_c,
        eta_ac=eta_ac,
        base_q_ac_w=None,
    )
    return q_int_kt_w, q_ac_kt_w
