"""Fixed physical building geometry, water, and hydraulic valve constants.

Single source of truth for static building geometry, surface-area, floor heat
transfer, water thermal capacity, and wax-valve timing constants used across
`domain/`, `runtime/`, and `telemetry/`. Contains zero Bayesian calibration
priors or bounds (`domain/twin/priors.py`), zero Home Assistant entity IDs, and
zero external dependencies.
"""

from __future__ import annotations

from .. import contracts, primitives
from . import solar_geometry

LATITUDE_DEG: float = solar_geometry.LATITUDE_DEG
LONGITUDE_DEG: float = solar_geometry.LONGITUDE_DEG
TIMEZONE_NAME: str = "Europe/Amsterdam"

PV_PEAK_KWP: float = solar_geometry.PV_PEAK_KWP
PV_TILT_DEG: float = solar_geometry.PV_TILT_DEG
PV_AZIMUTH_DEG: float = solar_geometry.PV_AZIMUTH_DEG
DEFAULT_SITE_GEOMETRY: contracts.SiteGeometry = contracts.SiteGeometry(
    latitude_deg=LATITUDE_DEG,
    longitude_deg=LONGITUDE_DEG,
    pv_geometry=None,
)
WINDOW_WK_TILT_DEG: float = 90.0
WINDOW_WK_AZIMUTH_DEG: float = 175.0
ROOF_KT_TILT_DEG: float = 38.0

SCREEN_SMALL_WEIGHT: float = 0.35
SCREEN_LARGE_WEIGHT: float = 0.65

AREA_WK_M2: float = 50.0
AREA_KT_M2: float = 23.0
H_SURF_UPWARD_W_M2K: float = 10.8  # EN 1264 upward heat transfer floor -> air

T_GROUND_MEAN_C: float = 10.5
BETA_DOWN_1E_LEAK: float = 0.25  # 25% downward leak from active 1st-floor loops
BASELOAD_WK_W: float = 50.0

WATER_POWER_FACTOR_W_PER_LMIN_K: float = 69.73  # rho * c_p / 60 [W/(L/min*K)]
BUFFER_VOLUME_L: float = 200.0
C_BUF_J_K: float = primitives.C_BUF_WH_K * 3600.0  # 836,784 J/K
WAX_VALVE_OPEN_TIME_S: float = 228.0
WAX_VALVE_CLOSE_TIME_S: float = 228.0
