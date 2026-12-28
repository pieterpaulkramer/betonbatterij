"""Pure-Python NOAA solar position geometry, Fresnel IAM, and clear-sky POA.

Shared zero-dependency physics module used by `domain/physics/solar_weather.py`,
`domain/physics/building.py`, `domain/forecast/solar.py`, and
`domain/forecast/horizon.py` so `domain/forecast/` stays completely decoupled
from building/HVAC physics and `domain/twin/`. Pure Python stdlib (`math`,
`functools`) with zero intra-domain imports and zero external dependencies
(`"requirements": []`).

Units: angles in degrees, irradiance in W/m², PV peak power in kWp, time in s.
"""

from __future__ import annotations

import functools
import math

LATITUDE_DEG: float = 51.4
LONGITUDE_DEG: float = 5.5

PV_PEAK_KWP: float = 5.74
PV_TILT_DEG: float = 30.0
PV_AZIMUTH_DEG: float = 175.0  # 180 deg = South, 175 deg = 5 deg East of South


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@functools.lru_cache(maxsize=4096)
def solar_position(
    ts_utc: int,
    lat_deg: float = LATITUDE_DEG,
    lon_deg: float = LONGITUDE_DEG,
) -> tuple[float, float]:
    """Computes solar elevation and azimuth via NOAA solar geometry.

    Uses standard NOAA equation-of-time, apparent ecliptic longitude, and
    atmospheric refraction formulas in pure `math`.

    Args:
        ts_utc: Unix timestamp in seconds (UTC).
        lat_deg: Observer latitude in degrees North.
        lon_deg: Observer longitude in degrees East.

    Returns:
        A tuple `(elevation_deg, azimuth_deg)` in degrees, where `azimuth_deg`
        is measured clockwise from North (`90.0 = East`, `180.0 = South`,
        `270.0 = West`).
    """
    jd = ts_utc / 86400.0 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0

    # Geometric mean longitude and anomaly [deg].
    l0_deg = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    m_deg = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    m_rad = math.radians(m_deg)
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)

    # Equation of center and apparent solar longitude [deg].
    c_deg = (
        math.sin(m_rad) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + math.sin(2.0 * m_rad) * (0.019993 - 0.000101 * jc)
        + math.sin(3.0 * m_rad) * 0.000289
    )
    true_lon_deg = l0_deg + c_deg
    omega_rad = math.radians(125.04 - 1934.136 * jc)
    app_lon_rad = math.radians(true_lon_deg - 0.00569 - 0.00478 * math.sin(omega_rad))

    # Obliquity of the ecliptic [rad].
    eps0_arcsec = 21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))
    eps0_deg = 23.0 + (26.0 + eps0_arcsec / 60.0) / 60.0
    eps_rad = math.radians(eps0_deg + 0.00256 * math.cos(omega_rad))

    # Solar declination [rad].
    sin_delta = max(-1.0, min(1.0, math.sin(eps_rad) * math.sin(app_lon_rad)))
    delta_rad = math.asin(sin_delta)
    cos_delta = math.cos(delta_rad)

    # Equation of time [minutes].
    y_var = math.tan(0.5 * eps_rad) ** 2
    l0_rad = math.radians(l0_deg)
    eq_time_min = 4.0 * math.degrees(
        y_var * math.sin(2.0 * l0_rad)
        - 2.0 * ecc * math.sin(m_rad)
        + 4.0 * ecc * y_var * math.sin(m_rad) * math.cos(2.0 * l0_rad)
        - 0.5 * y_var * y_var * math.sin(4.0 * l0_rad)
        - 1.25 * ecc * ecc * math.sin(2.0 * m_rad)
    )

    utc_minutes = (((ts_utc % 86400) + 86400) % 86400) / 60.0
    true_solar_min = (utc_minutes + eq_time_min + 4.0 * lon_deg) % 1440.0
    ha_deg = true_solar_min / 4.0 - 180.0
    ha_rad = math.radians(ha_deg)

    # Local East-North-Up (ENU) unit vector toward the Sun.
    lat_rad = math.radians(lat_deg)
    sin_lat = math.sin(lat_rad)
    cos_lat = math.cos(lat_rad)
    cos_ha = math.cos(ha_rad)

    s_up = max(-1.0, min(1.0, sin_lat * sin_delta + cos_lat * cos_delta * cos_ha))
    s_east = -cos_delta * math.sin(ha_rad)
    s_north = cos_lat * sin_delta - sin_lat * cos_delta * cos_ha

    elev_geom_deg = math.degrees(math.asin(s_up))

    # NOAA atmospheric refraction [deg].
    if elev_geom_deg > 85.0:
        refrac_deg = 0.0
    elif elev_geom_deg > 5.0:
        tan_e = math.tan(math.radians(elev_geom_deg))
        refrac_deg = (58.1 / tan_e - 0.07 / (tan_e**3) + 0.000086 / (tan_e**5)) / 3600.0
    elif elev_geom_deg > -0.575:
        poly = -518.2 + elev_geom_deg * (
            103.4 + elev_geom_deg * (-12.79 + elev_geom_deg * 0.711)
        )
        refrac_deg = (1735.0 + elev_geom_deg * poly) / 3600.0
    else:
        tan_e = math.tan(math.radians(elev_geom_deg))
        refrac_deg = (-20.774 / tan_e) / 3600.0 if abs(tan_e) > 1e-9 else 0.0

    elevation_deg = elev_geom_deg + refrac_deg
    azimuth_deg = math.degrees(math.atan2(s_east, s_north)) % 360.0
    return elevation_deg, azimuth_deg


def fresnel_iam(
    cos_theta: float,
    n_refr: float = 1.526,
    glazing_panes: int = 2,
) -> float:
    """Computes the multi-pane Fresnel incidence angle modifier (IAM).

    Args:
        cos_theta: Cosine of the solar angle of incidence on the surface.
        n_refr: Glass refractive index (`1.526` for soda-lime float glass).
        glazing_panes: Number of glass panes (`2` for HR++ double glazing,
            `1` for a single PV module glass cover).

    Returns:
        Dimensionless transmittance ratio `tau(theta) / tau(0)` in `[0.0, 1.0]`.
    """
    if not math.isfinite(cos_theta) or cos_theta <= 0.0:
        return 0.0
    c1 = min(1.0, float(cos_theta))
    if c1 >= 1.0 - 1e-12:
        return 1.0

    panes = max(1, int(glazing_panes))
    n = max(1.001, float(n_refr))

    sin2_t1 = max(0.0, 1.0 - c1 * c1)
    sin2_t2 = sin2_t1 / (n * n)
    c2 = math.sqrt(max(0.0, 1.0 - sin2_t2))

    # Unpolarized s- and p-interface reflectances.
    r_perp = ((c1 - n * c2) / (c1 + n * c2)) ** 2
    r_par = ((n * c1 - c2) / (n * c1 + c2)) ** 2

    mult = 2 * panes - 1
    tau_perp = (1.0 - r_perp) / (1.0 + mult * r_perp)
    tau_par = (1.0 - r_par) / (1.0 + mult * r_par)
    tau_theta = 0.5 * (tau_perp + tau_par)

    # Normal incidence reference (c1 = c2 = 1).
    r0 = ((1.0 - n) / (1.0 + n)) ** 2
    tau_0 = (1.0 - r0) / (1.0 + mult * r0)
    if tau_0 <= 0.0:
        return 0.0
    return max(0.0, min(1.0, tau_theta / tau_0))


def angular_diff_deg(az1_deg: float, az2_deg: float) -> float:
    """Computes the shortest signed angular difference in `[-180, 180]` deg."""
    return ((az1_deg - az2_deg + 180.0) % 360.0) - 180.0


def clear_sky_poa_components(
    elev_deg: float,
    az_deg: float,
    tilt_deg: float,
    panel_az_deg: float,
) -> tuple[float, float, float]:
    """Returns `(i_poa_clear_wm2, dni_clear_wm2, cos_inc_pos)` for `elev > 0`."""
    alpha_rad = math.radians(elev_deg)
    sin_alpha = math.sin(alpha_rad)
    cos_alpha = math.cos(alpha_rad)
    beta_rad = math.radians(tilt_deg)
    d_az_deg = angular_diff_deg(az_deg, panel_az_deg)
    cos_poa_pos = max(
        0.0,
        sin_alpha * math.cos(beta_rad)
        + cos_alpha * math.sin(beta_rad) * math.cos(math.radians(d_az_deg)),
    )
    # Kasten-Young air mass + Meinel direct normal irradiance + isotropic SVF.
    air_mass = 1.0 / (sin_alpha + 0.50572 * ((elev_deg + 6.07995) ** -1.6364))
    dni_clear = 1361.0 * (0.7 ** (air_mass**0.678))
    dhi_clear = 0.12 * 1361.0 * sin_alpha
    svf = 0.5 * (1.0 + math.cos(beta_rad))
    i_poa_clear = max(0.0, dni_clear * cos_poa_pos + dhi_clear * svf)
    return i_poa_clear, dni_clear, cos_poa_pos


def clear_sky_poa_wm2(
    elev_deg: float,
    az_deg: float,
    tilt_deg: float = PV_TILT_DEG,
    panel_az_deg: float = PV_AZIMUTH_DEG,
) -> float:
    """Computes analytical clear-sky plane-of-array irradiance [W/m²].

    Single pure-physics implementation shared by irradiance projection and
    forecast PV disaggregation (Kasten-Young air mass, Meinel DNI, and
    isotropic sky-view-factor diffuse term).

    Args:
        elev_deg: Solar elevation angle above horizon [deg].
        az_deg: Solar azimuth clockwise from true North [deg].
        tilt_deg: Plane tilt from horizontal [deg] in `[0, 90]`.
        panel_az_deg: Plane azimuth clockwise from true North [deg] in
            `[0, 360]`.

    Returns:
        Clear-sky plane-of-array irradiance [W/m²] (`0.0` at/below horizon).
    """
    if not (_is_finite_number(elev_deg) and _is_finite_number(az_deg)):
        return 0.0
    elev = float(elev_deg)
    if elev <= 0.0:
        return 0.0
    eff_tilt = (
        float(tilt_deg)
        if _is_finite_number(tilt_deg) and 0.0 <= float(tilt_deg) <= 90.0
        else PV_TILT_DEG
    )
    eff_az = (
        float(panel_az_deg)
        if _is_finite_number(panel_az_deg) and 0.0 <= float(panel_az_deg) <= 360.0
        else PV_AZIMUTH_DEG
    )
    i_poa_clear, _, _ = clear_sky_poa_components(elev, float(az_deg), eff_tilt, eff_az)
    return i_poa_clear
