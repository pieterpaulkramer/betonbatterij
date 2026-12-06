"""Pure-Python leaf primitives and shared domain constants for BetonBatterij.

Zero intra-domain imports and zero external dependencies (`"requirements": []`,
zero `homeassistant.*`, `numpy`, or `scipy` imports). Single source of truth
for strict finite-float parsing, JSON sanitization, shared safety/DHW/thermal
constants, frost-guard hysteresis, DHW reference temperature selection, 6-step
HeishaMon EMA filtering, and zone/group alias normalization.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import StrEnum
from typing import Any, TypeGuard

# House-wide minimum / frost-guard air floor [°C] (active, inactive, Away;
# never applied to ManualOff) and release margin (15.0 -> 15.5 °C).
EMERGENCY_MIN_AIR_C: float = 15.0
FROST_EXIT_MARGIN_C: float = 0.50

# Shared buffer tank thermal capacity and harvest margin.
C_BUF_WH_K: float = 232.44  # 200 L * 1.1622 Wh/(L*K)
BUFFER_HARVEST_MARGIN_C: float = 1.5

# Shared planner / control constants.
FLAT_REF_PRICE_EUR_KWH: float = 0.10
DHW_COP_REF: float = 2.0
AC_PREHEAT_POWER_W: float = 900.0
PIGGYBACK_HYST_C: float = 0.15
DHW_MIN_INTERVAL_S: int = 12 * 3600

# Shared DHW hot-skip constants (breaks planner -> control dependency).
DHW_HOT_SKIP_MARGIN_C: float = 1.0
DHW_HOT_SKIP_HOLD_S: int = 300


def is_finite_float(val: Any) -> TypeGuard[int | float]:
    """Returns True when `val` is a finite, non-boolean `int` or `float`."""
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
    )


def parse_finite_float(val: Any) -> float | None:
    """Parses `val` into a finite non-boolean `float`, or returns `None`."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def opt_float(val: Any, min_valid: float = -100.0) -> float | None:
    """Returns `float(val)` if finite, non-boolean, and `>= min_valid`."""
    if not is_finite_float(val):
        return None
    fval = float(val)
    return fval if fval >= min_valid else None


def to_jsonable(obj: Any) -> Any:
    """Recursively converts dataclasses, enums, and containers to JSON primitives.

    Sanitizes `NaN`/`±Inf` to `None`, `StrEnum` to plain `str`, `tuple`/`set`/
    `frozenset` to `list`, and `Mapping`/`@dataclass` to `dict`.
    """
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, int):
        return obj
    if isinstance(obj, StrEnum):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [to_jsonable(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        return [to_jsonable(item) for item in sorted(obj, key=str)]
    return obj


def resolve_dhw_ref_temp_c(
    t_dhw_top_c: float | None,
    t_dhw_ntc_c: float | None,
    *,
    top_fresh: bool,
    ntc_fresh: bool,
) -> float | None:
    """Returns fresh upper-tank temperature (`t_top` primary, `t_ntc` fallback)."""
    if top_fresh:
        parsed_top_c = parse_finite_float(t_dhw_top_c)
        if parsed_top_c is not None:
            return parsed_top_c
    if ntc_fresh:
        parsed_ntc_c = parse_finite_float(t_dhw_ntc_c)
        if parsed_ntc_c is not None:
            return parsed_ntc_c
    return None


def is_frost_guard_active(t_air_c: float, *, was_active: bool) -> bool:
    """Schmitt frost-guard hysteresis: activates `< 15.0 °C`, releases `>= 15.5 °C`."""
    return t_air_c < EMERGENCY_MIN_AIR_C or (
        was_active and t_air_c < (EMERGENCY_MIN_AIR_C + FROST_EXIT_MARGIN_C)
    )


def zone_to_hydraulic_group(zone: str) -> str:
    """Maps a zone or group identifier to its canonical hydraulic group key."""
    return "kantoor" if zone == "kt" else zone


def update_hm_ema(
    prev_ema_c: float | None,
    t_hm_c: float | None,
) -> float | None:
    """Updates 6-step (30-min) HeishaMon outdoor sensor EMA filter."""
    if not is_finite_float(t_hm_c):
        return prev_ema_c
    t_val = float(t_hm_c)
    return t_val if prev_ema_c is None else (t_val / 6.0) + (5.0 / 6.0) * prev_ema_c


__all__ = [
    "AC_PREHEAT_POWER_W",
    "BUFFER_HARVEST_MARGIN_C",
    "C_BUF_WH_K",
    "DHW_COP_REF",
    "DHW_HOT_SKIP_HOLD_S",
    "DHW_HOT_SKIP_MARGIN_C",
    "DHW_MIN_INTERVAL_S",
    "EMERGENCY_MIN_AIR_C",
    "FLAT_REF_PRICE_EUR_KWH",
    "FROST_EXIT_MARGIN_C",
    "PIGGYBACK_HYST_C",
    "is_finite_float",
    "is_frost_guard_active",
    "opt_float",
    "parse_finite_float",
    "resolve_dhw_ref_temp_c",
    "to_jsonable",
    "update_hm_ema",
    "zone_to_hydraulic_group",
]
