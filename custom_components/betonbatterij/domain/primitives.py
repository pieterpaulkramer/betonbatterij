"""Pure-Python leaf primitives and shared domain constants for BetonBatterij.

Zero intra-domain imports and zero external dependencies (`"requirements": []`,
zero `homeassistant.*`, `numpy`, or `scipy` imports). Single source of truth
for strict finite-float parsing, JSON sanitization, shared safety/DHW/thermal
constants, frost-guard hysteresis, DHW reference temperature selection, and
6-step HeishaMon EMA filtering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, TypeGuard

# Shared read-only empty mapping for frozen dataclass defaults.
# Do NOT pass into structs serialized with `dataclasses.asdict()` (which
# attempts `copy.deepcopy()` on `mappingproxy`).
EMPTY_MAPPING: Final[Mapping[Any, Any]] = MappingProxyType({})

# House-wide minimum / frost-guard air floor [°C] (active, inactive, Away;
# never applied to ManualOff) and release margin (15.0 -> 15.5 °C).
EMERGENCY_MIN_AIR_C: float = 15.0
FROST_EXIT_MARGIN_C: float = 0.50

# Shared buffer and DHW tank thermal constants.
C_BUF_WH_K: float = 232.44  # 200 L * 1.1622 Wh/(L*K)
BUFFER_HARVEST_MARGIN_C: float = 1.5
C_DHW_WH_K: float = 348.8  # 300 L OSO tank * 1.1622 Wh/(L*K)
DHW_STANDBY_LOSS_C_PER_H: float = 0.33

# Shared planner / control constants.
FLAT_REF_PRICE_EUR_KWH: float = 0.10
DHW_COP_REF: float = 2.0
AC_PREHEAT_POWER_W: float = 600.0
PIGGYBACK_HYST_C: float = 0.15
DHW_MIN_INTERVAL_S: int = 12 * 3600

# Shared DHW hot-skip & summer pump-exercise constants.
DHW_HOT_SKIP_MARGIN_C: float = 1.0
DHW_HOT_SKIP_HOLD_S: int = 300
SUMMER_EXERCISE_INTERVAL_S: int = 604_800


def is_finite_float(val: object) -> TypeGuard[int | float]:
    """Returns True when `val` is a finite, non-boolean `int` or `float`."""
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
    )


def parse_finite_float(val: object) -> float | None:
    """Parses `val` into a finite non-boolean `float`, or returns `None`."""
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def opt_float(val: object, min_valid: float = -100.0) -> float | None:
    """Returns `float(val)` if finite, non-boolean, and `>= min_valid`."""
    if not is_finite_float(val):
        return None
    fval = float(val)
    return fval if fval >= min_valid else None


def to_jsonable(obj: object) -> Any:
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


def resolve_dhw_effective_temp_c(
    t_top_c: float | None,
    t_bot_c: float | None,
    t_ntc_c: float | None,
    *,
    top_fresh: bool,
    ntc_fresh: bool,
) -> float | None:
    """Estimates 1-node tank temp [°C] (`0.6*top+0.4*bot` -> `top-1.5` -> `ntc`)."""
    parsed_top_c: float | None = None
    parsed_bot_c: float | None = None
    if top_fresh:
        parsed_top_c = parse_finite_float(t_top_c)
        parsed_bot_c = parse_finite_float(t_bot_c)
    if parsed_top_c is not None and parsed_bot_c is not None:
        return 0.60 * parsed_top_c + 0.40 * parsed_bot_c
    if parsed_top_c is not None:
        return parsed_top_c - 1.5
    if ntc_fresh:
        return parse_finite_float(t_ntc_c)
    return None


def project_tank_temp_c(t_now_c: float, lead_hours: float) -> float:
    """Projects DHW tank temperature forward with `0.33 °C/h` standby loss."""
    standby_drop_c = DHW_STANDBY_LOSS_C_PER_H * max(0.0, float(lead_hours))
    return max(20.0, float(t_now_c) - standby_drop_c)


def is_frost_guard_active(t_air_c: float, *, was_active: bool) -> bool:
    """Schmitt frost-guard hysteresis: activates `< 15.0 °C`, releases `>= 15.5 °C`."""
    return t_air_c < EMERGENCY_MIN_AIR_C or (
        was_active and t_air_c < (EMERGENCY_MIN_AIR_C + FROST_EXIT_MARGIN_C)
    )


def update_hm_ema(
    prev_ema_c: float | None,
    t_hm_c: float | None,
) -> float | None:
    """Updates 6-step (30-min) HeishaMon outdoor sensor EMA filter."""
    if not is_finite_float(t_hm_c):
        return prev_ema_c
    t_val = float(t_hm_c)
    return t_val if prev_ema_c is None else (t_val / 6.0) + (5.0 / 6.0) * prev_ema_c
