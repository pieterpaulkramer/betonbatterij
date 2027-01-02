"""Shared constants for the BetonBatterij integration.

Owns shared domain identifiers, storage keys, manifold rotameter option keys,
status bitmask flags, the canonical 60-column telemetry schema (2 uint32 +
58 float columns stored in `/config/betonbatterij.db`), shared physical/runtime
bounds (`FLOW_RATE_*`, `MAX_RESTART_BRIDGE_GAP_S`), and platform, zone, runtime
store, HA Repairs, and OptionsFlow constants.

Contains zero `homeassistant.*` imports so both `domain/` and offline tests can
import it directly without Home Assistant installed.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

DOMAIN: str = "betonbatterij"
VERSION: str = "0.3.16"

PLATFORMS: tuple[str, ...] = (
    "sensor",
    "switch",
    "button",
    "climate",
    "number",
    "select",
    "datetime",
    "binary_sensor",
)

OFFLINE_HA_STATES: frozenset[str] = frozenset({"unavailable", "unknown", "none", ""})

DT_STEP_S: int = 300
STEPS_PER_DAY: int = 288
MAX_RESTART_BRIDGE_GAP_S: float = 10_800.0  # 3.0 h max restart gap bridge
FLOW_RATE_MIN_L_MIN: float = 0.1
FLOW_RATE_MAX_L_MIN: float = 25.0
RINGBUFFER_DAYS: int = 90
RINGBUFFER_ROWS: int = RINGBUFFER_DAYS * STEPS_PER_DAY  # 25,920 rows

TELEMETRY_DB_FILENAME: str = "betonbatterij.db"
TELEMETRY_DB_TABLE: str = "telemetry"
TELEMETRY_RETENTION_DAYS: int = RINGBUFFER_DAYS

STORAGE_VERSION: int = 1
STORAGE_KEY_STATE: str = "betonbatterij.state"
STORAGE_KEY_EPISODE_BANK: str = "betonbatterij.episode_bank"
EXPORT_DIR_DEFAULT: str = "/share/betonbatterij_export"

ALL_HYDRAULIC_GROUPS: tuple[str, ...] = (
    "wk",
    "gang",
    "slaapkamer",
    "badkamer",
    "werkkamer_1e",
    "kamer_1e_midden",
    "kamer_1e_zuid",
    "kantoor",
    "badkamer_boven",
    "logeerkamer",
)

FLOW_OPTION_KEYS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "wk": "flow_wk_l_min",
        "gang": "flow_gang_l_min",
        "slaapkamer": "flow_slaapkamer_l_min",
        "badkamer": "flow_badkamer_l_min",
        "werkkamer_1e": "flow_werkkamer_1e_l_min",
        "kamer_1e_midden": "flow_kamer_1e_midden_l_min",
        "kamer_1e_zuid": "flow_kamer_1e_zuid_l_min",
        "kantoor": "flow_kantoor_l_min",
        "badkamer_boven": "flow_badkamer_boven_l_min",
        "logeerkamer": "flow_logeerkamer_l_min",
    }
)

DEFAULT_FLOW_RATES_L_MIN: Final[Mapping[str, float]] = MappingProxyType(
    {
        "wk": 5.0,
        "gang": 2.0,
        "slaapkamer": 2.0,
        "badkamer": 1.0,
        "werkkamer_1e": 1.0,
        "kamer_1e_midden": 1.0,
        "kamer_1e_zuid": 1.0,
        "kantoor": 1.0,
        "badkamer_boven": 1.0,
        "logeerkamer": 1.0,
    }
)

FLAG_VALID_WK: int = 1 << 0
FLAG_VALID_KT: int = 1 << 1
FLAG_AANWEZIG: int = 1 << 2
FLAG_SUMMER: int = 1 << 3
FLAG_FLOOR_COOL: int = 1 << 4
FLAG_AC_COOL_KT: int = 1 << 5
FLAG_DHW_TANK: int = 1 << 6
FLAG_Z1_OFF_HARVEST: int = 1 << 7
FLAG_PUMP_SEC_ON: int = 1 << 8
FLAG_OPEN_WIN_WK: int = 1 << 9
FLAG_OPEN_WIN_KT: int = 1 << 10
FLAG_GAP_BRIDGED: int = 1 << 11
FLAG_PV_FALLBACK: int = 1 << 12
FLAG_DEFROST_WP: int = 1 << 13
FLAG_DEFROST_AC: int = 1 << 14
FLAG_INTERNAL_HEATER: int = 1 << 15
FLAG_LTS_BACKFILL: int = 1 << 16

AC_MODE_OFF: float = 0.0
AC_MODE_HEAT: float = 1.0
AC_MODE_COOL: float = 2.0
AC_MODE_DRY: float = 3.0
AC_MODE_OTHER: float = 4.0

RINGBUFFER_INT_COLS: tuple[str, ...] = ("ts_utc", "flags")

RINGBUFFER_FLOAT_COLS: tuple[str, ...] = (
    "u_eff_bg",
    "u_eff_slaapkamer",
    "u_eff_badkamer",
    "u_eff_werkkamer_1e",
    "u_eff_kamer_1e_midden",
    "u_eff_kamer_1e_zuid",
    "u_eff_kantoor",
    "u_eff_badkamer_boven",
    "u_eff_logeerkamer",
    "u_pump_sec",
    "t_air_wk_c",
    "t_air_slaapkamer_c",
    "t_air_badkamer_c",
    "t_air_werkkamer_1e_c",
    "t_air_kamer_1e_midden_c",
    "t_air_kamer_1e_zuid_c",
    "t_air_kantoor_c",
    "t_air_badkamer_boven_c",
    "t_air_logeerkamer_c",
    "v_prim_l_min",
    "t_wp_out_c",
    "t_wp_in_c",
    "p_prim_th_w",  # Sub-5m integrated 69.73 * V_prim * (T_out - T_in) [W]
    "f_comp_hz",
    "p_wp_raw_el_w",
    # Raw uncalibrated buffer temps (dynamic BufferSensorOffsets applied later)
    "t_buf_top_start_c",
    "t_buf_top_end_c",
    "t_buf_bot_start_c",  # Raw uncalibrated bottom sensor at t0 [°C]
    "t_buf_bot_end_c",  # Raw uncalibrated bottom sensor at t1 [°C]
    "t_dhw_top_c",
    "t_dhw_bot_c",
    "p_p1_net_w",
    "t_out_dak_c",
    "t_out_weather_c",
    "t_out_hm_c",
    "rh_out_pct",
    "v_wind_ms",
    "p_pv_w",
    "p_pv_forecast_w",
    "epex_eur_kwh",
    "screen_small_pos",
    "screen_large_pos",
    "p_el_ac_kt_w",
    "ac_mode_code",
    "p_desk_kt_w",
    "pir_occ_kt",
    "p_growlights_kt_w",
    "t_bg_sup_c",
    # Pre-offset at ingestion by bg_manifold_return_offset_c (unlike buffers)
    "t_bg_ret_c",
    "t_floor_surf_meas_wk_c",
    # Downstream DigitalTwinEngine outputs populated after raw ingestion
    "t_floor_wk_c",
    "d_est_wk_w",
    "q_fh_wk_w",
    "t_hind6h_wk_c",
    "t_floor_kt_c",
    "d_est_kt_w",
    "q_fh_kt_w",
    "t_hind6h_kt_c",
)

RINGBUFFER_ALL_COLS: tuple[str, ...] = RINGBUFFER_INT_COLS + RINGBUFFER_FLOAT_COLS

# ---------------------------------------------------------------------------
# Control constants: zones, timing, atomic runtime store, Repairs & OptionsFlow
# ---------------------------------------------------------------------------

CANONICAL_ZONE_KEYS: tuple[str, ...] = (
    "wk",
    "slaapkamer",
    "badkamer",
    "werkkamer_1e",
    "kamer_1e_midden",
    "kamer_1e_zuid",
    "kantoor",
    "badkamer_boven",
    "logeerkamer",
)

ZONE_DISPLAY_NAMES_NL: Final[Mapping[str, str]] = MappingProxyType(
    {
        "wk": "Woonkamer",
        "slaapkamer": "Slaapkamer",
        "badkamer": "Badkamer",
        "werkkamer_1e": "Werkkamer 1e",
        "kamer_1e_midden": "Kamer 1e midden",
        "kamer_1e_zuid": "Kamer 1e zuid",
        "kantoor": "Kantoor",
        "badkamer_boven": "Badkamer boven",
        "logeerkamer": "Logeerkamer",
    }
)

ZONE_DISPLAY_NAMES_EN: Final[Mapping[str, str]] = MappingProxyType(
    {
        "wk": "Living room",
        "slaapkamer": "Master bedroom",
        "badkamer": "Bathroom",
        "werkkamer_1e": "1st-floor study",
        "kamer_1e_midden": "1st-floor middle room",
        "kamer_1e_zuid": "1st-floor south room",
        "kantoor": "Attic office",
        "badkamer_boven": "Upper bathroom",
        "logeerkamer": "Guest room",
    }
)

DT_PLAN_S: int = 900
HORIZON_MIN_SLOTS: int = 4
HORIZON_NOMINAL_MIN_SLOTS: int = 48
HORIZON_MAX_SLOTS: int = 144

RUNTIME_STORE_KEY: str = "betonbatterij.runtime_state"
# Version mismatch fails safe to paused (active_control=False) on load.
RUNTIME_STORE_VERSION: int = 2

# Home Assistant Repairs issue IDs / prefixes (5 hard fault classes)
REPAIR_ISSUE_SENSOR_OFFLINE_PREFIX: str = "sensor_offline_"
REPAIR_ISSUE_HARDWARE_OFFLINE_PREFIX: str = "hardware_offline_"
REPAIR_ISSUE_EEPROM_DAILY_CAP: str = "eeprom_daily_cap"
REPAIR_ISSUE_HEATING_MODE_MISMATCH: str = "heating_mode_mismatch"
REPAIR_ISSUE_FORECAST_OUTAGE_24H: str = "forecast_outage_24h"

# OptionsFlow keys (4-menu OptionsFlow in config_flow.py)
CONF_ZONE_PROFILES: str = "zone_profiles"
CONF_OPTIMIZATION_GOAL: str = "optimization_goal"
CONF_JEROEN_API_KEY: str = "jeroen_api_key"
CONF_SOLO_UPPER_DEFICIT_C: str = "solo_upper_deficit_c"
CONF_SUMMER_ENTER_C: str = "summer_enter_72h_c"
CONF_SUMMER_EXIT_C: str = "summer_exit_72h_c"
CONF_SUMMER_EXIT_WK_DEFICIT_C: str = "summer_exit_wk_deficit_c"
CONF_EEPROM_MIN_INTERVAL_S: str = "eeprom_min_interval_s"
CONF_EEPROM_DAILY_CAP: str = "eeprom_daily_cap"
CONF_DHW_BASE_TARGET_C: str = "dhw_base_target_c"
CONF_DHW_GUEST_TARGET_C: str = "dhw_guest_target_c"
CONF_LEGIONELLA_CUTOFF_C: str = "legionella_cutoff_c"
CONF_WATCHDOG_FALLBACK_T_SUP_C: str = "watchdog_fallback_t_sup_c"

# Comfort value slider bounds and presets [ct / (°C²·h)]
COMFORT_VALUE_MIN_CT_H: float = 5.0
COMFORT_VALUE_MAX_CT_H: float = 100.0
COMFORT_VALUE_STEP_CT_H: float = 5.0
COMFORT_VALUE_DEFAULT_CT_H: float = 25.0
COMFORT_PRESETS_CT_H: Final[Mapping[str, float]] = MappingProxyType(
    {
        "trui_aan": 10.0,
        "gebalanceerd": 25.0,
        "strak": 50.0,
    }
)
