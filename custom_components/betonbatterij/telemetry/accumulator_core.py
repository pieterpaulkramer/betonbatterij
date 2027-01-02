"""Pure-Python sub-5-minute time-weighted integrators and window accumulator.

Contains zero `homeassistant.*` imports. Owns `StepSignalAccumulator`,
`WaxValveTracker`, `HydraulicPowerAccumulator`, `HydraulicWindowSummary`,
`WindowCloseResult`, `WindowAccumulatorCore`, `collect_watched_entity_ids`, and
unit/mode conversion helpers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ..const import (
    AC_MODE_COOL,
    AC_MODE_DRY,
    AC_MODE_HEAT,
    AC_MODE_OFF,
    AC_MODE_OTHER,
    CANONICAL_ZONE_KEYS,
    FLAG_AANWEZIG,
    FLAG_AC_COOL_KT,
    FLAG_DEFROST_AC,
    FLAG_DEFROST_WP,
    FLAG_DHW_TANK,
    FLAG_FLOOR_COOL,
    FLAG_INTERNAL_HEATER,
    FLAG_PUMP_SEC_ON,
    FLAG_PV_FALLBACK,
    FLAG_SUMMER,
    FLAG_VALID_KT,
    FLAG_VALID_WK,
    FLAG_Z1_OFF_HARVEST,
    OFFLINE_HA_STATES,
)
from ..domain.forecast.weather import convert_wind_speed_to_ms
from ..domain.physics.building import (
    WATER_POWER_FACTOR_W_PER_LMIN_K,
    WAX_VALVE_CLOSE_TIME_S,
    WAX_VALVE_OPEN_TIME_S,
)
from ..domain.primitives import parse_finite_float
from ..house_config import (
    HOUSE_ENTITIES,
    ROOM_SENSORS,
    HouseEntityConfig,
    RoomSensorConfig,
)
from .row_utils import make_empty_raw_row, parse_threeway_valve

ZHA_STALE_THRESHOLD_S: float = 7200.0

_ZONE_TO_U_EFF_COL: tuple[tuple[str, str], ...] = (
    ("wk", "u_eff_bg"),
    ("slaapkamer", "u_eff_slaapkamer"),
    ("badkamer", "u_eff_badkamer"),
    ("werkkamer_1e", "u_eff_werkkamer_1e"),
    ("kamer_1e_midden", "u_eff_kamer_1e_midden"),
    ("kamer_1e_zuid", "u_eff_kamer_1e_zuid"),
    ("kantoor", "u_eff_kantoor"),
    ("badkamer_boven", "u_eff_badkamer_boven"),
    ("logeerkamer", "u_eff_logeerkamer"),
)

_DERIVED_SIGNAL_NAMES: tuple[str, ...] = (
    "v_prim_l_min",
    "t_wp_out_c",
    "t_wp_in_c",
    "t_out_weather_c",
    "rh_weather_pct",
    "v_wind_ms",
    "t_bg_ret_c",
    "t_bg_sup_c",
    "t_floor_surf_meas_wk_c",
    "p_desk_kt_w",
    "ac_mode_heat",
    "ac_mode_cool",
    "ac_mode_dry",
    "ac_mode_other",
    "wp_summer_mode",
    "wp_floor_cool_mode",
    "wp_z1_off",
)

__all__ = [
    "ZHA_STALE_THRESHOLD_S",
    "HydraulicPowerAccumulator",
    "HydraulicWindowSummary",
    "StepSignalAccumulator",
    "WaxValveTracker",
    "WindowAccumulatorCore",
    "WindowCloseResult",
    "collect_watched_entity_ids",
    "convert_power_to_w",
    "encode_ac_mode",
    "is_wp_floor_cooling_active",
    "is_wp_summer_mode",
]


def convert_power_to_w(value: float, unit: str | None, default_unit: str) -> float:
    """Convert an electrical power reading into Watts [W]."""
    effective_unit = (unit or default_unit).strip().lower()
    if effective_unit == "kw":
        return value * 1000.0
    if effective_unit == "mw":
        return value * 1_000_000.0
    if effective_unit == "w":
        return value
    return value * 1000.0 if default_unit.lower() == "kw" else value


def encode_ac_mode(state_str: str | None) -> float:
    """Map a Home Assistant climate state string to RingBuffer `ac_mode_code`."""
    if state_str is None:
        return AC_MODE_OFF
    norm = state_str.strip().lower()
    if norm == "off" or norm in OFFLINE_HA_STATES:
        return AC_MODE_OFF
    if norm == "heat":
        return AC_MODE_HEAT
    if norm == "cool":
        return AC_MODE_COOL
    if norm == "dry":
        return AC_MODE_DRY
    return AC_MODE_OTHER


def is_wp_summer_mode(wp_operating_mode: str | None) -> bool:
    """Return True when the heat pump operating mode is cool-only.

    `"DHW only"` is used year-round for Panasonic DHW runs and remains dormant
    on `TOP4` after `water_heater.turn_off`, so it must not set `FLAG_SUMMER`.
    Summer mode is flagged explicitly via `SystemMode.ZOMER` in
    `coordinator.py`.
    """
    op_lower = (wp_operating_mode or "").strip().lower()
    return "cool" in op_lower and "heat" not in op_lower


def is_wp_floor_cooling_active(
    wp_operating_mode: str | None,
    wp_z1_mode: str | None,
    wp_z1_cool_mode: str | None,
) -> bool:
    """Return True when the heat pump is actively in floor-cooling mode.

    Excludes dual-capable Panasonic `"Auto(Heat+Cool)"` unless Zone 1 cooling
    is explicitly active on `wp_z1_climate` or `wp_z1_cooling_climate`.
    """
    op_lower = (wp_operating_mode or "").strip().lower()
    z1_lower = (wp_z1_mode or "").strip().lower()
    z1_cool_lower = (wp_z1_cool_mode or "").strip().lower()
    op_is_cool_only = "cool" in op_lower and "heat" not in op_lower
    return bool(
        op_is_cool_only
        or z1_lower == "cool"
        or z1_cool_lower in ("cool", "heat_cool", "auto")
    )


class StepSignalAccumulator:
    """Piecewise-constant ZOH time integrator clocked on `time.monotonic()`."""

    __slots__ = (
        "integral",
        "is_valid",
        "last_t",
        "valid_dt",
        "value",
        "window_start_t",
    )

    def __init__(
        self,
        initial_value: float = 0.0,
        t_mono: float = 0.0,
        *,
        is_valid: bool = False,
    ) -> None:
        """Initialize the ZOH step accumulator."""
        self.value: float = (
            float(initial_value) if math.isfinite(initial_value) else 0.0
        )
        self.last_t: float = float(t_mono)
        self.window_start_t: float = float(t_mono)
        self.integral: float = 0.0
        self.valid_dt: float = 0.0
        self.is_valid: bool = bool(is_valid and math.isfinite(initial_value))

    def update(
        self,
        new_value: float | None,
        t_mono: float,
        *,
        is_valid: bool = True,
    ) -> None:
        """Advance integral to `t_mono` under previous value, then update state."""
        dt = max(0.0, t_mono - self.last_t)
        if self.is_valid and dt > 0.0:
            self.integral += self.value * dt
            self.valid_dt += dt
        self.last_t = t_mono

        if is_valid and new_value is not None and math.isfinite(new_value):
            self.value = float(new_value)
            self.is_valid = True
        else:
            self.is_valid = False

    def close_window(
        self,
        t_mono: float,
        window_dt: float | None = None,
    ) -> tuple[float | None, float]:
        """Close the current window and return `(time_weighted_mean, coverage)`."""
        dt = max(0.0, t_mono - self.last_t)
        if self.is_valid and dt > 0.0:
            self.integral += self.value * dt
            self.valid_dt += dt

        elapsed = (
            float(window_dt)
            if window_dt is not None and window_dt > 0.0
            else max(0.0, t_mono - self.window_start_t)
        )
        if self.valid_dt > 0.0:
            mean_val: float | None = self.integral / self.valid_dt
            coverage = (
                min(1.0, max(0.0, self.valid_dt / elapsed)) if elapsed > 0.0 else 1.0
            )
        elif self.is_valid:
            mean_val = self.value
            coverage = 1.0 if elapsed <= 0.0 else 0.0
        else:
            mean_val = None
            coverage = 0.0

        self.last_t = t_mono
        self.window_start_t = t_mono
        self.integral = 0.0
        self.valid_dt = 0.0
        return mean_val, coverage


class WaxValveTracker:
    """Analytical trapezoid integrator for thermal wax actuators (`228 s` stroke).

    Handles saturation at `0.0` and `1.0` as well as exact mid-stroke direction
    reversals when a valve relay switches before finishing its previous ramp.
    """

    __slots__ = (
        "close_time_s",
        "has_state",
        "integral",
        "last_t",
        "open_time_s",
        "position",
        "target_on",
        "window_start_t",
    )

    def __init__(
        self,
        t_mono: float,
        open_time_s: float = WAX_VALVE_OPEN_TIME_S,
        close_time_s: float = WAX_VALVE_CLOSE_TIME_S,
        initial_position: float | None = None,
        *,
        initial_on: bool = False,
        has_state: bool = False,
    ) -> None:
        """Initialize the wax-actuator stroke tracker."""
        self.open_time_s: float = max(1e-6, float(open_time_s))
        self.close_time_s: float = max(1e-6, float(close_time_s))
        self.target_on: bool = bool(initial_on)
        if initial_position is not None:
            self.position: float = min(1.0, max(0.0, float(initial_position)))
        else:
            self.position = 1.0 if self.target_on else 0.0
        self.last_t: float = float(t_mono)
        self.window_start_t: float = float(t_mono)
        self.integral: float = 0.0
        self.has_state: bool = bool(has_state)

    def _advance_to(self, t_mono: float) -> None:
        dt = max(0.0, t_mono - self.last_t)
        if dt <= 0.0:
            self.last_t = max(self.last_t, t_mono)
            return

        u0 = self.position
        if self.target_on:
            t_rem = (1.0 - u0) * self.open_time_s
            if dt <= t_rem:
                u1 = min(1.0, u0 + dt / self.open_time_s)
                area = 0.5 * (u0 + u1) * dt
            else:
                u1 = 1.0
                area = 0.5 * (u0 + 1.0) * t_rem + (dt - t_rem)
        else:
            t_rem = u0 * self.close_time_s
            if dt <= t_rem:
                u1 = max(0.0, u0 - dt / self.close_time_s)
                area = 0.5 * (u0 + u1) * dt
            else:
                u1 = 0.0
                area = 0.5 * u0 * t_rem

        self.integral += area
        self.position = u1
        self.last_t = t_mono

    def set_switch(
        self,
        t_mono: float,
        *,
        is_on: bool | None,
        snap: bool = False,
    ) -> None:
        """Advance stroke to `t_mono` and apply a new binary relay state."""
        self._advance_to(t_mono)
        if is_on is None:
            self.has_state = False
            return
        self.has_state = True
        self.target_on = bool(is_on)
        if snap:
            self.position = 1.0 if self.target_on else 0.0

    def close_window(
        self,
        t_mono: float,
        window_dt: float | None = None,
    ) -> float:
        """Close `[window_start_t, t_mono]` and return mean opening `u_eff`."""
        self._advance_to(t_mono)
        denom = (
            float(window_dt)
            if window_dt is not None and window_dt > 0.0
            else (t_mono - self.window_start_t)
        )
        u_eff = (self.integral / denom) if denom > 0.0 else self.position
        u_eff = min(1.0, max(0.0, u_eff))

        self.integral = 0.0
        self.window_start_t = t_mono
        self.last_t = t_mono
        return u_eff


@dataclass(frozen=True, slots=True)
class HydraulicWindowSummary:
    """Closed-window summary returned by `HydraulicPowerAccumulator`."""

    p_prim_th_w: float
    p_prim_raw_w: float
    coverage: float
    dhw_duty: float
    t_buf_top_start_c: float
    t_buf_top_end_c: float
    t_buf_bot_start_c: float
    t_buf_bot_end_c: float


class HydraulicPowerAccumulator:
    """Coupled sub-5m primary thermal power and buffer boundary tracker.

    Integrates instantaneous `69.73 * V_prim(t) * (T_out(t) - T_in(t))` so
    correlated flow/temperature transients do not alias, while capturing exact
    start (`t_0`) and end (`t_1`) temperatures on the 200 L buffer tank.
    """

    __slots__ = (
        "dhw_dt",
        "integral_raw_w_s",
        "integral_room_w_s",
        "is_room_mode",
        "last_t",
        "power_factor",
        "t_buf_bot_end_c",
        "t_buf_bot_start_c",
        "t_buf_top_end_c",
        "t_buf_top_start_c",
        "t_in_c",
        "t_in_valid",
        "t_out_c",
        "t_out_valid",
        "total_dt",
        "v_prim_l_min",
        "v_valid",
        "valid_dt",
        "window_start_t",
    )

    def __init__(
        self,
        t_mono: float,
        power_factor: float = WATER_POWER_FACTOR_W_PER_LMIN_K,
    ) -> None:
        """Initialize the coupled hydraulic power accumulator."""
        self.power_factor: float = float(power_factor)
        self.v_prim_l_min: float = 0.0
        self.v_valid: bool = False
        self.t_out_c: float = 0.0
        self.t_out_valid: bool = False
        self.t_in_c: float = 0.0
        self.t_in_valid: bool = False
        self.is_room_mode: bool = True

        self.last_t: float = float(t_mono)
        self.window_start_t: float = float(t_mono)
        self.integral_room_w_s: float = 0.0
        self.integral_raw_w_s: float = 0.0
        self.valid_dt: float = 0.0
        self.dhw_dt: float = 0.0
        self.total_dt: float = 0.0

        self.t_buf_top_start_c: float | None = None
        self.t_buf_top_end_c: float | None = None
        self.t_buf_bot_start_c: float | None = None
        self.t_buf_bot_end_c: float | None = None

    def _advance_to(self, t_mono: float) -> None:
        dt = max(0.0, t_mono - self.last_t)
        if dt <= 0.0:
            self.last_t = max(self.last_t, t_mono)
            return

        self.total_dt += dt
        if not self.is_room_mode:
            self.dhw_dt += dt

        if self.v_valid and self.t_out_valid and self.t_in_valid:
            inst_power_w = (
                self.power_factor * self.v_prim_l_min * (self.t_out_c - self.t_in_c)
            )
            self.integral_raw_w_s += inst_power_w * dt
            if self.is_room_mode:
                self.integral_room_w_s += inst_power_w * dt
            self.valid_dt += dt

        self.last_t = t_mono

    def update_flow(
        self, v_prim_l_min: float | None, t_mono: float, *, is_valid: bool = True
    ) -> None:
        """Update primary heat pump water flow [L/min] at `t_mono`."""
        self._advance_to(t_mono)
        if is_valid and v_prim_l_min is not None and math.isfinite(v_prim_l_min):
            self.v_prim_l_min = max(0.0, float(v_prim_l_min))
            self.v_valid = True
        else:
            self.v_valid = False

    def update_outlet_temp(
        self, t_out_c: float | None, t_mono: float, *, is_valid: bool = True
    ) -> None:
        """Update primary heat pump outlet temperature [°C] at `t_mono`."""
        self._advance_to(t_mono)
        if is_valid and t_out_c is not None and math.isfinite(t_out_c):
            self.t_out_c = float(t_out_c)
            self.t_out_valid = True
        else:
            self.t_out_valid = False

    def update_inlet_temp(
        self, t_in_c: float | None, t_mono: float, *, is_valid: bool = True
    ) -> None:
        """Update primary heat pump inlet temperature [°C] at `t_mono`."""
        self._advance_to(t_mono)
        if is_valid and t_in_c is not None and math.isfinite(t_in_c):
            self.t_in_c = float(t_in_c)
            self.t_in_valid = True
        else:
            self.t_in_valid = False

    def update_threeway_valve(self, valve_state: str | None, t_mono: float) -> None:
        """Update 3-way valve routing (`"Room"` vs `"Tank"`) at `t_mono`."""
        self._advance_to(t_mono)
        parsed = parse_threeway_valve(valve_state)
        if parsed == "Tank":
            self.is_room_mode = False
        elif parsed == "Room":
            self.is_room_mode = True

    def update_buffer_top(self, temp_c: float | None, *, is_valid: bool = True) -> None:
        """Record 200 L buffer top sensor reading (capturing `t_0` and `t_1`)."""
        if is_valid and temp_c is not None and math.isfinite(temp_c):
            val = float(temp_c)
            if self.t_buf_top_start_c is None:
                self.t_buf_top_start_c = val
            self.t_buf_top_end_c = val

    def update_buffer_bot(self, temp_c: float | None, *, is_valid: bool = True) -> None:
        """Record raw uncalibrated 200 L buffer bottom reading (`t_0`, `t_1`)."""
        if is_valid and temp_c is not None and math.isfinite(temp_c):
            val = float(temp_c)
            if self.t_buf_bot_start_c is None:
                self.t_buf_bot_start_c = val
            self.t_buf_bot_end_c = val

    def close_window(
        self,
        t_mono: float,
        window_dt: float | None = None,
    ) -> HydraulicWindowSummary:
        """Close window at `t_mono` and roll boundary buffer temps `t_1 -> t_0`."""
        self._advance_to(t_mono)
        elapsed = (
            float(window_dt)
            if window_dt is not None and window_dt > 0.0
            else max(0.0, t_mono - self.window_start_t)
        )
        if self.valid_dt > 0.0:
            p_room = self.integral_room_w_s / self.valid_dt
            p_raw = self.integral_raw_w_s / self.valid_dt
            coverage = (
                min(1.0, max(0.0, self.valid_dt / elapsed)) if elapsed > 0.0 else 1.0
            )
        elif self.v_valid and self.t_out_valid and self.t_in_valid:
            inst = self.power_factor * self.v_prim_l_min * (self.t_out_c - self.t_in_c)
            p_raw = inst
            p_room = inst if self.is_room_mode else 0.0
            coverage = 1.0 if elapsed <= 0.0 else 0.0
        else:
            p_room = 0.0
            p_raw = 0.0
            coverage = 0.0

        dhw_duty = (
            min(1.0, max(0.0, self.dhw_dt / self.total_dt))
            if self.total_dt > 0.0
            else (0.0 if self.is_room_mode else 1.0)
        )

        top_start = (
            self.t_buf_top_start_c
            if self.t_buf_top_start_c is not None
            else float("nan")
        )
        top_end = (
            self.t_buf_top_end_c if self.t_buf_top_end_c is not None else top_start
        )
        bot_start = (
            self.t_buf_bot_start_c
            if self.t_buf_bot_start_c is not None
            else float("nan")
        )
        bot_end = (
            self.t_buf_bot_end_c if self.t_buf_bot_end_c is not None else bot_start
        )

        # Carry t_1 boundary readings forward as t_0 of the next window.
        if math.isfinite(top_end):
            self.t_buf_top_start_c = top_end
            self.t_buf_top_end_c = top_end
        if math.isfinite(bot_end):
            self.t_buf_bot_start_c = bot_end
            self.t_buf_bot_end_c = bot_end

        self.integral_room_w_s = 0.0
        self.integral_raw_w_s = 0.0
        self.valid_dt = 0.0
        self.dhw_dt = 0.0
        self.total_dt = 0.0
        self.window_start_t = t_mono
        self.last_t = t_mono

        return HydraulicWindowSummary(
            p_prim_th_w=p_room,
            p_prim_raw_w=p_raw,
            coverage=coverage,
            dhw_duty=dhw_duty,
            t_buf_top_start_c=top_start,
            t_buf_top_end_c=top_end,
            t_buf_bot_start_c=bot_start,
            t_buf_bot_end_c=bot_end,
        )


@dataclass(frozen=True, slots=True)
class WindowCloseResult:
    """Closed 5-minute raw row and ZHA change/staleness flags for the engine."""

    raw_row: dict[str, float | int]
    temp_changed_wk: bool
    hum_changed_wk: bool
    stale_wk: bool
    temp_changed_kt: bool
    hum_changed_kt: bool
    stale_kt: bool
    dt_s: float


@dataclass(frozen=True, slots=True)
class _EntityBindings:
    zone_valves: Mapping[str, tuple[str, ...]]
    binary_signals: Mapping[str, str]
    float_signals: Mapping[str, str]
    power_signals: Mapping[str, tuple[str, str]]
    screen_signals: Mapping[str, str]
    extra_entity_ids: tuple[str, ...]


def _build_entity_bindings(entities: HouseEntityConfig) -> _EntityBindings:
    """Build declarative entity-to-signal routing tables from `HouseEntityConfig`."""
    e = entities
    zone_valves = {
        zone_key: tuple(eid for eid in e.zone_valves.get(zone_key, ()) if eid)
        for zone_key, _ in _ZONE_TO_U_EFF_COL
    }
    binary_signals = {
        e.pump_secondary_switch: "u_pump_sec",
        e.presence_boolean: "presence",
        e.wp_defrosting: "defrost_wp",
        e.wp_internal_heater: "internal_heater",
        e.ac_kantoor_defrosting: "defrost_ac",
        e.ac_kantoor_occupancy: "pir_occ_kt",
    }
    float_candidates: tuple[tuple[str | None, str], ...] = (
        (e.wp_compressor_freq, "f_comp_hz"),
        (e.dhw_top_temp, "t_dhw_top_c"),
        (e.dhw_bot_temp, "t_dhw_bot_c"),
        (e.outdoor_temp_dak, "t_out_dak_c"),
        (e.outdoor_humidity_dak, "rh_dak_pct"),
        (e.wp_outside_temp, "t_out_hm_c"),
        (e.epex_price_eur_kwh, "epex_eur_kwh"),
        (e.bg_manifold_supply_temp, "t_bg_sup_c"),
        (e.floor_surface_sensor_wk, "t_floor_surf_meas_wk_c"),
    )
    power_candidates: tuple[tuple[str | None, str, str], ...] = (
        (e.wp_power_consumption, "p_wp_raw_el_w", "W"),
        (e.p1_power_consumed_kw, "p1_consumed_w", "kW"),
        (e.p1_power_produced_kw, "p1_produced_w", "kW"),
        (e.pv_power_w, "p_pv_w", "W"),
        (e.pv_forecast_now_w, "p_pv_forecast_w", "W"),
        (e.ac_kantoor_power_w, "p_el_ac_kt_w", "W"),
        (e.growlights_kantoor_power_w, "p_growlights_kt_w", "W"),
        (e.desk_kantoor_power_w, "p_desk_kt_w", "W"),
    )
    extra_candidates: tuple[str | None, ...] = (
        e.wp_z1_climate,
        e.wp_z1_cooling_climate,
        e.wp_operating_mode,
        e.wp_threeway_valve,
        e.wp_pump_flow,
        e.wp_outlet_temp,
        e.wp_inlet_temp,
        e.buf_top_temp,
        e.buf_bot_temp,
        e.weather_entity,
        e.ac_kantoor_climate,
        e.bg_manifold_return_temp,
    )
    return _EntityBindings(
        zone_valves=MappingProxyType(zone_valves),
        binary_signals=MappingProxyType(
            {eid: sig for eid, sig in binary_signals.items() if eid}
        ),
        float_signals=MappingProxyType(
            {eid: sig for eid, sig in float_candidates if eid}
        ),
        power_signals=MappingProxyType(
            {eid: (sig, unit) for eid, sig, unit in power_candidates if eid}
        ),
        screen_signals=MappingProxyType(
            {
                eid: sig
                for eid, sig in (
                    (e.screen_small_cover, "screen_small_pos"),
                    (e.screen_large_cover, "screen_large_pos"),
                )
                if eid
            }
        ),
        extra_entity_ids=tuple(eid for eid in extra_candidates if eid),
    )


def collect_watched_entity_ids(
    entities: HouseEntityConfig,
    room_sensors: Mapping[str, RoomSensorConfig],
) -> list[str]:
    """Return deduplicated list of all Home Assistant entity IDs tracked."""
    bindings = _build_entity_bindings(entities)
    candidates: list[str] = [
        *bindings.binary_signals,
        *bindings.float_signals,
        *bindings.power_signals,
        *bindings.screen_signals,
        *bindings.extra_entity_ids,
        *(eid for eids in bindings.zone_valves.values() for eid in eids),
    ]
    for cfg in room_sensors.values():
        for room_eid in (
            cfg.temp_entity_id,
            cfg.humidity_entity_id,
            cfg.pre_swap_temp_entity_id,
        ):
            if room_eid:
                candidates.append(room_eid)
    return list(dict.fromkeys(candidates))


@dataclass(slots=True)
class _RoomTracker:
    temp_c: float | None = None
    temp_valid: bool = False
    last_temp_changed_utc: float | None = None
    last_hum_changed_utc: float | None = None
    last_heard_utc: float | None = None
    temp_changed_in_window: bool = False
    hum_changed_in_window: bool = False


@dataclass(frozen=True, slots=True)
class _OutdoorWeatherSummary:
    t_out_dak_c: float
    t_out_weather_c: float
    t_out_hm_c: float
    any_outdoor_valid: bool
    rh_out_pct: float
    v_wind_ms: float


@dataclass(frozen=True, slots=True)
class _PvEpexSummary:
    p_pv_w: float
    p_pv_forecast_w: float
    epex_eur_kwh: float
    pv_fallback_used: bool


@dataclass(frozen=True, slots=True)
class _WindowSummary:
    ts_utc: int
    valves: Mapping[str, float]
    hyd: HydraulicWindowSummary
    closed: Mapping[str, tuple[float | None, float]]
    weather: _OutdoorWeatherSummary
    pv: _PvEpexSummary
    u_pump_sec: float
    f_comp_hz: float
    ac_mode_code: float
    t_air_wk_c: float
    t_air_kt_c: float
    stale_wk: bool
    stale_kt: bool


class WindowAccumulatorCore:
    """Pure-Python sub-5m event accumulator for all BetonBatterij input signals."""

    def __init__(
        self,
        t_mono: float,
        entities: HouseEntityConfig = HOUSE_ENTITIES,
        room_sensors: Mapping[str, RoomSensorConfig] = ROOM_SENSORS,
    ) -> None:
        """Initialize signal accumulators, wax trackers, and dispatch maps."""
        self.entities = entities
        self.room_sensors = dict(room_sensors)
        self.window_start_t: float = float(t_mono)

        bindings = _build_entity_bindings(entities)
        self._zone_valve_entities = bindings.zone_valves
        self._binary_signal_by_entity = bindings.binary_signals
        self._float_signal_by_entity = bindings.float_signals
        self._power_signal_by_entity = bindings.power_signals
        self._screen_signal_by_entity = bindings.screen_signals

        self._valves: dict[str, WaxValveTracker] = {
            eid: WaxValveTracker(t_mono=t_mono)
            for valve_eids in self._zone_valve_entities.values()
            for eid in valve_eids
        }
        self.hydraulics = HydraulicPowerAccumulator(t_mono=t_mono)
        all_signal_names = (
            *bindings.binary_signals.values(),
            *bindings.float_signals.values(),
            *(sig for sig, _ in bindings.power_signals.values()),
            *bindings.screen_signals.values(),
            *_DERIVED_SIGNAL_NAMES,
        )
        self._signals: dict[str, StepSignalAccumulator] = {
            name: StepSignalAccumulator(t_mono=t_mono) for name in all_signal_names
        }
        self._rooms: dict[str, _RoomTracker] = {
            room: _RoomTracker() for room in self.room_sensors
        }

        self._wp_z1_state: str = "heat"
        self._wp_z1_cool_state: str = "off"
        self._wp_op_mode_state: str = "Heat+DHW"
        self._ac_mode_latest: float = AC_MODE_OFF

        self._temp_room_by_entity: dict[str, str] = {}
        self._preswap_room_by_entity: dict[str, tuple[str, int]] = {}
        self._hum_room_by_entity: dict[str, str] = {}
        for room_key, cfg in self.room_sensors.items():
            self._temp_room_by_entity[cfg.temp_entity_id] = room_key
            if cfg.humidity_entity_id:
                self._hum_room_by_entity[cfg.humidity_entity_id] = room_key
            if cfg.pre_swap_temp_entity_id and cfg.swap_timestamp_utc is not None:
                self._preswap_room_by_entity[cfg.pre_swap_temp_entity_id] = (
                    room_key,
                    cfg.swap_timestamp_utc,
                )

    def watched_entity_ids(self) -> list[str]:
        """Return deduplicated list of all Home Assistant entity IDs tracked."""
        return collect_watched_entity_ids(self.entities, self.room_sensors)

    def ingest_state(
        self,
        entity_id: str,
        state_str: str | None,
        attributes: Mapping[str, Any] | None,
        t_mono: float,
        last_changed_utc: float | None = None,
        last_reported_utc: float | None = None,
        *,
        is_initial_seed: bool = False,
        event_wall_utc: float | None = None,
    ) -> None:
        """Process a single entity state change at monotonic timestamp `t_mono`."""
        attrs = attributes or {}
        norm_state = (state_str or "").strip().lower()
        is_avail = norm_state not in OFFLINE_HA_STATES

        if self._ingest_room_signal(
            entity_id,
            state_str,
            last_changed_utc,
            last_reported_utc,
            is_initial_seed=is_initial_seed,
            event_wall_utc=event_wall_utc,
        ):
            return

        if entity_id in self._valves:
            is_on = (norm_state == "on") if is_avail else None
            self._valves[entity_id].set_switch(
                t_mono=t_mono, is_on=is_on, snap=is_initial_seed
            )
            return

        if self._ingest_mapped_signal(
            entity_id, state_str, norm_state, attrs, t_mono, is_avail=is_avail
        ):
            return

        if self._ingest_hydraulic_signal(entity_id, state_str, t_mono):
            return

        self._ingest_special_signal(
            entity_id,
            state_str,
            norm_state,
            attrs,
            t_mono,
            is_avail=is_avail,
            is_initial_seed=is_initial_seed,
        )

    def _ingest_mapped_signal(
        self,
        entity_id: str,
        state_str: str | None,
        norm_state: str,
        attrs: Mapping[str, Any],
        t_mono: float,
        *,
        is_avail: bool,
    ) -> bool:
        """Route entity IDs belonging to the flat binary/float/power/screen maps."""
        if (sig_key := self._binary_signal_by_entity.get(entity_id)) is not None:
            self._signals[sig_key].update(
                1.0 if norm_state == "on" else 0.0, t_mono, is_valid=is_avail
            )
            return True

        if (sig_key := self._float_signal_by_entity.get(entity_id)) is not None:
            val = parse_finite_float(state_str)
            self._signals[sig_key].update(val, t_mono, is_valid=val is not None)
            return True

        if (power_spec := self._power_signal_by_entity.get(entity_id)) is not None:
            sig_key, default_unit = power_spec
            val = parse_finite_float(state_str)
            unit = attrs.get("unit_of_measurement")
            val_w = (
                convert_power_to_w(val, unit, default_unit) if val is not None else None
            )
            self._signals[sig_key].update(val_w, t_mono, is_valid=val_w is not None)
            return True

        if (sig_key := self._screen_signal_by_entity.get(entity_id)) is not None:
            self._ingest_screen(sig_key, norm_state, attrs, t_mono, is_avail=is_avail)
            return True

        return False

    def _ingest_special_signal(
        self,
        entity_id: str,
        state_str: str | None,
        norm_state: str,
        attrs: Mapping[str, Any],
        t_mono: float,
        *,
        is_avail: bool,
        is_initial_seed: bool,
    ) -> None:
        """Route weather, AC climate, heat-pump mode, and offset manifold signals."""
        e = self.entities
        if entity_id == e.weather_entity:
            self._ingest_weather(attrs, t_mono, is_avail=is_avail)
        elif entity_id == e.ac_kantoor_climate:
            self._ingest_ac_mode(state_str, t_mono)
        elif entity_id == e.wp_z1_climate and is_avail:
            self._wp_z1_state = norm_state
            self._sync_wp_mode_signals(t_mono, is_initial_seed=is_initial_seed)
        elif entity_id == e.wp_z1_cooling_climate and is_avail:
            self._wp_z1_cool_state = norm_state
            self._sync_wp_mode_signals(t_mono, is_initial_seed=is_initial_seed)
        elif entity_id == e.wp_operating_mode and is_avail:
            self._wp_op_mode_state = (state_str or "").strip()
            self._sync_wp_mode_signals(t_mono, is_initial_seed=is_initial_seed)
        elif e.bg_manifold_return_temp and entity_id == e.bg_manifold_return_temp:
            # Pre-offset t_bg_ret_c here; t_buf_top/bot_* stay raw in storage so
            # dynamic BufferSensorOffsets calibration remains reversible.
            val = parse_finite_float(state_str)
            adj = val + e.bg_manifold_return_offset_c if val is not None else None
            self._signals["t_bg_ret_c"].update(adj, t_mono, is_valid=adj is not None)

    def _ingest_room_signal(
        self,
        entity_id: str,
        state_str: str | None,
        last_changed_utc: float | None,
        last_reported_utc: float | None,
        *,
        is_initial_seed: bool,
        event_wall_utc: float | None,
    ) -> bool:
        """Handle ZHA room temperature, pre-swap, and humidity entities."""
        temp_room = self._temp_room_by_entity.get(entity_id)
        if temp_room is not None:
            cfg = self.room_sensors[temp_room]
            if (
                cfg.swap_timestamp_utc is None
                or event_wall_utc is None
                or event_wall_utc >= cfg.swap_timestamp_utc
            ):
                self._update_room_temp(
                    temp_room,
                    state_str,
                    last_changed_utc,
                    last_reported_utc,
                    is_initial_seed=is_initial_seed,
                )
            return True

        preswap = self._preswap_room_by_entity.get(entity_id)
        if preswap is not None:
            room_key, swap_ts = preswap
            if event_wall_utc is not None and event_wall_utc < swap_ts:
                self._update_room_temp(
                    room_key,
                    state_str,
                    last_changed_utc,
                    last_reported_utc,
                    is_initial_seed=is_initial_seed,
                )
            return True

        hum_room = self._hum_room_by_entity.get(entity_id)
        if hum_room is not None:
            self._update_room_humidity(
                hum_room,
                state_str,
                last_changed_utc,
                last_reported_utc,
                is_initial_seed=is_initial_seed,
            )
            return True
        return False

    def _ingest_hydraulic_signal(
        self, entity_id: str, state_str: str | None, t_mono: float
    ) -> bool:
        """Handle coupled primary heat-pump hydraulic and buffer entities."""
        e = self.entities
        if entity_id == e.wp_threeway_valve:
            self.hydraulics.update_threeway_valve(state_str, t_mono)
            return True
        if entity_id not in (
            e.wp_pump_flow,
            e.wp_outlet_temp,
            e.wp_inlet_temp,
            e.buf_top_temp,
            e.buf_bot_temp,
        ):
            return False
        val = parse_finite_float(state_str)
        ok = val is not None
        if entity_id == e.wp_pump_flow:
            self._signals["v_prim_l_min"].update(val, t_mono, is_valid=ok)
            self.hydraulics.update_flow(val, t_mono, is_valid=ok)
        elif entity_id == e.wp_outlet_temp:
            self._signals["t_wp_out_c"].update(val, t_mono, is_valid=ok)
            self.hydraulics.update_outlet_temp(val, t_mono, is_valid=ok)
        elif entity_id == e.wp_inlet_temp:
            self._signals["t_wp_in_c"].update(val, t_mono, is_valid=ok)
            self.hydraulics.update_inlet_temp(val, t_mono, is_valid=ok)
        elif entity_id == e.buf_top_temp:
            self.hydraulics.update_buffer_top(val, is_valid=ok)
        else:
            self.hydraulics.update_buffer_bot(val, is_valid=ok)
        return True

    def _ingest_weather(
        self,
        attrs: Mapping[str, Any],
        t_mono: float,
        *,
        is_avail: bool,
    ) -> None:
        """Extract temperature, humidity, and SI wind speed from `weather.*`."""
        w_temp = parse_finite_float(attrs.get("temperature"))
        w_hum = parse_finite_float(attrs.get("humidity"))
        w_wind_raw = parse_finite_float(attrs.get("wind_speed"))
        w_wind_unit = attrs.get("wind_speed_unit")
        w_wind_ms = (
            convert_wind_speed_to_ms(
                w_wind_raw,
                w_wind_unit
                if isinstance(w_wind_unit, str) and w_wind_unit.strip()
                else "km/h",
            )
            if w_wind_raw is not None
            else None
        )
        self._signals["t_out_weather_c"].update(
            w_temp, t_mono, is_valid=is_avail and w_temp is not None
        )
        self._signals["rh_weather_pct"].update(
            w_hum, t_mono, is_valid=is_avail and w_hum is not None
        )
        self._signals["v_wind_ms"].update(
            w_wind_ms, t_mono, is_valid=is_avail and w_wind_ms is not None
        )

    def _ingest_screen(
        self,
        sig_key: str,
        norm_state: str,
        attrs: Mapping[str, Any],
        t_mono: float,
        *,
        is_avail: bool,
    ) -> None:
        """Ingest exterior screen cover opening percentage (`0..100`)."""
        pos = parse_finite_float(attrs.get("current_position"))
        if pos is None and is_avail:
            if norm_state == "open":
                pos = 100.0
            elif norm_state == "closed":
                pos = 0.0
        if pos is not None:
            pos = min(100.0, max(0.0, pos))
        self._signals[sig_key].update(pos, t_mono, is_valid=pos is not None)

    def _ingest_ac_mode(self, state_str: str | None, t_mono: float) -> None:
        """Ingest attic split-AC climate mode into per-mode duty integrators."""
        code = encode_ac_mode(state_str)
        self._ac_mode_latest = code
        for sig_key, target_code in (
            ("ac_mode_heat", AC_MODE_HEAT),
            ("ac_mode_cool", AC_MODE_COOL),
            ("ac_mode_dry", AC_MODE_DRY),
            ("ac_mode_other", AC_MODE_OTHER),
        ):
            self._signals[sig_key].update(
                1.0 if code == target_code else 0.0, t_mono, is_valid=True
            )

    @staticmethod
    def _record_room_timestamps(
        rt: _RoomTracker,
        prev_changed_ts: float | None,
        last_changed_utc: float | None,
        last_reported_utc: float | None,
        *,
        is_initial_seed: bool,
        fallback_changed: bool,
    ) -> tuple[bool, float | None]:
        """Update `last_heard_utc` and compute change-in-window + timestamp."""
        changed = False
        next_changed_ts = prev_changed_ts
        if last_changed_utc is not None:
            if not is_initial_seed and (
                prev_changed_ts is None or last_changed_utc > prev_changed_ts + 1e-6
            ):
                changed = True
            next_changed_ts = max(prev_changed_ts or 0.0, float(last_changed_utc))
        elif not is_initial_seed and fallback_changed:
            changed = True

        heard_candidates = [
            ts
            for ts in (rt.last_heard_utc, last_changed_utc, last_reported_utc)
            if ts is not None
        ]
        if heard_candidates:
            rt.last_heard_utc = max(heard_candidates)
        return changed, next_changed_ts

    def _update_room_temp(
        self,
        room_key: str,
        state_str: str | None,
        last_changed_utc: float | None,
        last_reported_utc: float | None,
        *,
        is_initial_seed: bool,
    ) -> None:
        rt = self._rooms[room_key]
        val = parse_finite_float(state_str)
        if val is None:
            rt.temp_valid = False
            return

        prev_val = rt.temp_c
        rt.temp_c = val
        rt.temp_valid = True
        changed, next_ts = self._record_room_timestamps(
            rt,
            rt.last_temp_changed_utc,
            last_changed_utc,
            last_reported_utc,
            is_initial_seed=is_initial_seed,
            fallback_changed=prev_val is None or abs(val - prev_val) > 1e-6,
        )
        if changed:
            rt.temp_changed_in_window = True
        rt.last_temp_changed_utc = next_ts

    def _update_room_humidity(
        self,
        room_key: str,
        state_str: str | None,
        last_changed_utc: float | None,
        last_reported_utc: float | None,
        *,
        is_initial_seed: bool,
    ) -> None:
        rt = self._rooms[room_key]
        if parse_finite_float(state_str) is None:
            return

        changed, next_ts = self._record_room_timestamps(
            rt,
            rt.last_hum_changed_utc,
            last_changed_utc,
            last_reported_utc,
            is_initial_seed=is_initial_seed,
            fallback_changed=True,
        )
        if changed:
            rt.hum_changed_in_window = True
        rt.last_hum_changed_utc = next_ts

    def _is_room_stale(self, room_key: str, ts_utc: int) -> bool:
        rt = self._rooms[room_key]
        if not rt.temp_valid or rt.temp_c is None:
            return True
        if rt.last_heard_utc is not None:
            return (float(ts_utc) - rt.last_heard_utc) > ZHA_STALE_THRESHOLD_S
        return False

    @staticmethod
    def _signal_val_or(
        closed: Mapping[str, tuple[float | None, float]],
        key: str,
        default: float,
        min_cov: float = 0.0,
    ) -> float:
        mean_v, cov = closed[key]
        if mean_v is not None and (cov >= min_cov or min_cov == 0.0):
            return mean_v
        return default

    def _sync_wp_mode_signals(self, t_mono: float, *, is_initial_seed: bool) -> None:
        """Update time-weighted WP mode duty accumulators for 5m flag stability."""
        summer = 1.0 if is_wp_summer_mode(self._wp_op_mode_state) else 0.0
        floor_cool = (
            1.0
            if is_wp_floor_cooling_active(
                self._wp_op_mode_state,
                self._wp_z1_state,
                self._wp_z1_cool_state,
            )
            else 0.0
        )
        z1_off = 1.0 if self._wp_z1_state == "off" else 0.0
        for key, val in (
            ("wp_summer_mode", summer),
            ("wp_floor_cool_mode", floor_cool),
            ("wp_z1_off", z1_off),
        ):
            acc = self._signals[key]
            # Backfill 0.0 from window_start_t so a brief late-window glitch
            # cannot claim 100% coverage and trip >= 0.5 mode flags.
            if not is_initial_seed and not acc.is_valid and t_mono > acc.window_start_t:
                acc.update(0.0, acc.window_start_t, is_valid=True)
            acc.update(val, t_mono, is_valid=True)

    def _close_valves(self, t_mono: float, dt_s: float) -> dict[str, float]:
        """Close all wax-valve trackers and compute effective group openings."""
        closed_by_entity: dict[str, tuple[float, bool]] = {
            eid: (tracker.close_window(t_mono, dt_s), tracker.has_state)
            for eid, tracker in self._valves.items()
        }
        out: dict[str, float] = {}
        for zone_key, u_col in _ZONE_TO_U_EFF_COL:
            vals = [
                u_val
                for eid in self._zone_valve_entities.get(zone_key, ())
                for u_val, has_state in (closed_by_entity[eid],)
                if has_state
            ]
            out[u_col] = (sum(vals) / len(vals)) if vals else 0.0
        return out

    def _resolve_outdoor_and_weather(
        self, closed: Mapping[str, tuple[float | None, float]]
    ) -> _OutdoorWeatherSummary:
        """Resolve outdoor temperature trio, humidity, and wind speed."""
        t_dak_mean, t_dak_cov = closed["t_out_dak_c"]
        t_wea_mean, t_wea_cov = closed["t_out_weather_c"]
        t_hm_mean, t_hm_cov = closed["t_out_hm_c"]

        has_fallback_out = (t_wea_mean is not None and t_wea_cov >= 0.50) or (
            t_hm_mean is not None and t_hm_cov >= 0.50
        )
        t_out_dak_c = (
            t_dak_mean
            if t_dak_mean is not None and (t_dak_cov >= 0.50 or not has_fallback_out)
            else float("nan")
        )
        t_out_weather_c = (
            t_wea_mean
            if t_wea_mean is not None and (t_wea_cov >= 0.50 or t_hm_mean is None)
            else float("nan")
        )
        t_out_hm_c = t_hm_mean if t_hm_mean is not None else float("nan")
        any_outdoor_valid = any(
            math.isfinite(x) for x in (t_out_dak_c, t_out_weather_c, t_out_hm_c)
        )

        rh_wea, rh_wea_cov = closed["rh_weather_pct"]
        rh_dak, rh_dak_cov = closed["rh_dak_pct"]
        if rh_wea is not None and rh_wea_cov >= 0.50:
            rh_out_pct = rh_wea
        elif rh_dak is not None and (rh_dak_cov >= 0.50 or rh_wea is None):
            rh_out_pct = rh_dak
        elif rh_wea is not None:
            rh_out_pct = rh_wea
        else:
            rh_out_pct = 80.0

        v_wind_ms = max(
            0.0, self._signal_val_or(closed, "v_wind_ms", 3.0, min_cov=0.50)
        )
        return _OutdoorWeatherSummary(
            t_out_dak_c=t_out_dak_c,
            t_out_weather_c=t_out_weather_c,
            t_out_hm_c=t_out_hm_c,
            any_outdoor_valid=any_outdoor_valid,
            rh_out_pct=rh_out_pct,
            v_wind_ms=v_wind_ms,
        )

    def _resolve_pv_and_epex(
        self, closed: Mapping[str, tuple[float | None, float]]
    ) -> _PvEpexSummary:
        """Resolve raw PV telemetry, Forecast.Solar estimate, and EPEX price."""
        p_pv_forecast_w = max(0.0, self._signal_val_or(closed, "p_pv_forecast_w", 0.0))
        p_pv_mean, p_pv_cov = closed["p_pv_w"]
        epex_eur_kwh = self._signal_val_or(closed, "epex_eur_kwh", float("nan"))

        if p_pv_mean is None:
            return _PvEpexSummary(
                p_pv_w=float("nan"),
                p_pv_forecast_w=p_pv_forecast_w,
                epex_eur_kwh=epex_eur_kwh,
                pv_fallback_used=p_pv_forecast_w > 0.0,
            )

        return _PvEpexSummary(
            p_pv_w=max(0.0, p_pv_mean),
            p_pv_forecast_w=p_pv_forecast_w,
            epex_eur_kwh=epex_eur_kwh,
            pv_fallback_used=p_pv_cov < 0.50 and p_pv_forecast_w > 0.0,
        )

    def _resolve_ac_mode(
        self, closed: Mapping[str, tuple[float | None, float]]
    ) -> float:
        """Select dominant attic split-AC mode code for the closed window."""
        ac_heat_duty = self._signal_val_or(closed, "ac_mode_heat", 0.0)
        ac_cool_duty = self._signal_val_or(closed, "ac_mode_cool", 0.0)
        ac_dry_duty = self._signal_val_or(closed, "ac_mode_dry", 0.0)
        ac_other_duty = self._signal_val_or(closed, "ac_mode_other", 0.0)
        if ac_heat_duty > 0.0 and ac_heat_duty >= max(ac_cool_duty, ac_dry_duty):
            return AC_MODE_HEAT
        if ac_cool_duty > 0.0 and ac_cool_duty >= ac_dry_duty:
            return AC_MODE_COOL
        if ac_dry_duty > 0.0:
            return AC_MODE_DRY
        if ac_other_duty >= 0.5:
            return AC_MODE_OTHER
        return self._ac_mode_latest

    def _compute_flags(self, summary: _WindowSummary) -> int:
        """Compute the uint32 RingBuffer status bitmask for the closed window."""
        closed = summary.closed
        flags = 0
        if (
            math.isfinite(summary.t_air_wk_c)
            and not summary.stale_wk
            and summary.weather.any_outdoor_valid
        ):
            flags |= FLAG_VALID_WK
        if (
            math.isfinite(summary.t_air_kt_c)
            and not summary.stale_kt
            and summary.weather.any_outdoor_valid
        ):
            flags |= FLAG_VALID_KT

        flag_conditions: tuple[tuple[bool, int], ...] = (
            (self._signal_val_or(closed, "presence", 1.0) >= 0.5, FLAG_AANWEZIG),
            (self._signal_val_or(closed, "wp_summer_mode", 0.0) >= 0.5, FLAG_SUMMER),
            (
                self._signal_val_or(closed, "wp_floor_cool_mode", 0.0) >= 0.5,
                FLAG_FLOOR_COOL,
            ),
            (summary.ac_mode_code in (AC_MODE_COOL, AC_MODE_DRY), FLAG_AC_COOL_KT),
            (summary.hyd.dhw_duty >= 0.5, FLAG_DHW_TANK),
            (summary.u_pump_sec > 0.01, FLAG_PUMP_SEC_ON),
            (summary.pv.pv_fallback_used, FLAG_PV_FALLBACK),
            (self._signal_val_or(closed, "defrost_wp", 0.0) > 0.0, FLAG_DEFROST_WP),
            (self._signal_val_or(closed, "defrost_ac", 0.0) > 0.0, FLAG_DEFROST_AC),
            (
                self._signal_val_or(closed, "internal_heater", 0.0) > 0.0,
                FLAG_INTERNAL_HEATER,
            ),
        )
        for active, bit in flag_conditions:
            if active:
                flags |= bit

        if (
            summary.u_pump_sec > 0.01
            and not (flags & FLAG_DHW_TANK)
            and (
                self._signal_val_or(closed, "wp_z1_off", 0.0) >= 0.5
                or summary.f_comp_hz < 0.5
            )
        ):
            flags |= FLAG_Z1_OFF_HARVEST
        return flags

    def _room_temp(self, key: str) -> float:
        tracker = self._rooms.get(key)
        if tracker is None or not tracker.temp_valid or tracker.temp_c is None:
            return float("nan")
        return tracker.temp_c

    def _latest_or_closed(
        self, closed: Mapping[str, tuple[float | None, float]], key: str
    ) -> float:
        acc = self._signals[key]
        if acc.is_valid:
            return acc.value
        return self._signal_val_or(closed, key, float("nan"))

    def _assemble_raw_row(
        self, summary: _WindowSummary, flags: int
    ) -> dict[str, float | int]:
        """Populate a canonical 60-column RingBuffer row dictionary."""
        closed = summary.closed
        hyd = summary.hyd
        sig = self._signal_val_or
        p1_cons, _ = closed["p1_consumed_w"]
        p1_prod, _ = closed["p1_produced_w"]
        p_p1_net_w = (
            (p1_cons or 0.0) - (p1_prod or 0.0)
            if p1_cons is not None or p1_prod is not None
            else float("nan")
        )
        p_desk, _ = closed["p_desk_kt_w"]
        nan = float("nan")

        row = make_empty_raw_row(int(summary.ts_utc), int(flags))
        row.update(summary.valves)
        for zone_key in CANONICAL_ZONE_KEYS:
            row[f"t_air_{zone_key}_c"] = self._room_temp(zone_key)

        row.update(
            {
                "u_pump_sec": summary.u_pump_sec,
                "v_prim_l_min": max(0.0, sig(closed, "v_prim_l_min", 0.0)),
                "t_wp_out_c": sig(closed, "t_wp_out_c", nan),
                "t_wp_in_c": sig(closed, "t_wp_in_c", nan),
                # Keep raw primary heat during DHW so COP fitting sees thermal
                # output while CV hydraulics zeroes buffer injection.
                "p_prim_th_w": (
                    hyd.p_prim_raw_w if (flags & FLAG_DHW_TANK) else hyd.p_prim_th_w
                ),
                "f_comp_hz": summary.f_comp_hz,
                "p_wp_raw_el_w": max(0.0, sig(closed, "p_wp_raw_el_w", 0.0)),
                "t_buf_top_start_c": hyd.t_buf_top_start_c,
                "t_buf_top_end_c": hyd.t_buf_top_end_c,
                "t_buf_bot_start_c": hyd.t_buf_bot_start_c,
                "t_buf_bot_end_c": hyd.t_buf_bot_end_c,
                "t_dhw_top_c": self._latest_or_closed(closed, "t_dhw_top_c"),
                "t_dhw_bot_c": self._latest_or_closed(closed, "t_dhw_bot_c"),
                "p_p1_net_w": p_p1_net_w,
                "t_out_dak_c": summary.weather.t_out_dak_c,
                "t_out_weather_c": summary.weather.t_out_weather_c,
                "t_out_hm_c": summary.weather.t_out_hm_c,
                "rh_out_pct": summary.weather.rh_out_pct,
                "v_wind_ms": summary.weather.v_wind_ms,
                "p_pv_w": summary.pv.p_pv_w,
                "p_pv_forecast_w": summary.pv.p_pv_forecast_w,
                "epex_eur_kwh": summary.pv.epex_eur_kwh,
                "screen_small_pos": sig(closed, "screen_small_pos", 100.0),
                "screen_large_pos": sig(closed, "screen_large_pos", 100.0),
                "p_el_ac_kt_w": max(0.0, sig(closed, "p_el_ac_kt_w", 0.0)),
                "ac_mode_code": summary.ac_mode_code,
                "p_desk_kt_w": max(0.0, p_desk) if p_desk is not None else nan,
                "pir_occ_kt": min(1.0, max(0.0, sig(closed, "pir_occ_kt", 0.0))),
                "p_growlights_kt_w": max(0.0, sig(closed, "p_growlights_kt_w", 0.0)),
                "t_bg_sup_c": sig(closed, "t_bg_sup_c", nan),
                "t_bg_ret_c": sig(closed, "t_bg_ret_c", nan),
                "t_floor_surf_meas_wk_c": sig(closed, "t_floor_surf_meas_wk_c", nan),
            }
        )
        return row

    def close_window(
        self,
        ts_utc: int,
        t_mono: float,
        window_dt: float | None = None,
    ) -> WindowCloseResult:
        """Close the sub-5m window at `(ts_utc, t_mono)` and assemble `raw_row`."""
        dt_s = (
            float(window_dt)
            if window_dt is not None and window_dt > 0.0
            else max(1e-3, t_mono - self.window_start_t)
        )
        self.window_start_t = t_mono

        valves = self._close_valves(t_mono, dt_s)
        hyd = self.hydraulics.close_window(t_mono, dt_s)
        closed: dict[str, tuple[float | None, float]] = {
            key: acc.close_window(t_mono, dt_s) for key, acc in self._signals.items()
        }

        rt_wk = self._rooms["wk"]
        rt_kt = self._rooms["kantoor"]
        temp_changed_wk = rt_wk.temp_changed_in_window
        hum_changed_wk = rt_wk.hum_changed_in_window
        temp_changed_kt = rt_kt.temp_changed_in_window
        hum_changed_kt = rt_kt.hum_changed_in_window
        for rt in self._rooms.values():
            rt.temp_changed_in_window = False
            rt.hum_changed_in_window = False

        u_pump_sec = min(1.0, max(0.0, self._signal_val_or(closed, "u_pump_sec", 0.0)))
        summary = _WindowSummary(
            ts_utc=ts_utc,
            valves=valves,
            hyd=hyd,
            closed=closed,
            weather=self._resolve_outdoor_and_weather(closed),
            pv=self._resolve_pv_and_epex(closed),
            u_pump_sec=u_pump_sec,
            f_comp_hz=max(0.0, self._signal_val_or(closed, "f_comp_hz", 0.0)),
            ac_mode_code=self._resolve_ac_mode(closed),
            t_air_wk_c=self._room_temp("wk"),
            t_air_kt_c=self._room_temp("kantoor"),
            stale_wk=self._is_room_stale("wk", ts_utc),
            stale_kt=self._is_room_stale("kantoor", ts_utc),
        )
        flags = self._compute_flags(summary)
        raw_row = self._assemble_raw_row(summary, flags)

        return WindowCloseResult(
            raw_row=raw_row,
            temp_changed_wk=temp_changed_wk,
            hum_changed_wk=hum_changed_wk,
            stale_wk=summary.stale_wk,
            temp_changed_kt=temp_changed_kt,
            hum_changed_kt=hum_changed_kt,
            stale_kt=summary.stale_kt,
            dt_s=dt_s,
        )
