"""Shared timezone/EU-DST, numeric parsing, and JSON codec utilities.

Pure leaf module with zero intra-domain imports and zero external dependencies
(`"requirements": []`, zero `homeassistant.*`, `numpy`, or `scipy` imports).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime, timedelta, timezone
from enum import StrEnum
from functools import lru_cache
from typing import Any, TypeGuard
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TZ_NAME: str = "Europe/Amsterdam"

__all__ = [
    "DEFAULT_TZ_NAME",
    "compute_next_2300_local_utc",
    "eu_dst_bounds_utc",
    "get_zoneinfo",
    "is_finite_float",
    "local_midnight_utc",
    "local_wall_to_utc",
    "parse_finite_float",
    "to_jsonable",
    "utc_to_local_dt",
]


@lru_cache(maxsize=8)
def get_zoneinfo(tz_name: str = DEFAULT_TZ_NAME) -> ZoneInfo | None:
    """Returns a cached `ZoneInfo` for `tz_name`, or `None` if unavailable."""
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        return None


@lru_cache(maxsize=32)
def eu_dst_bounds_utc(year: int) -> tuple[int, int]:
    """Computes EU CEST start/end UTC epochs (last Sun Mar/Oct 01:00 UTC)."""
    mar_sun = 31 - ((datetime(year, 3, 31, tzinfo=UTC).weekday() + 1) % 7)
    oct_sun = 31 - ((datetime(year, 10, 31, tzinfo=UTC).weekday() + 1) % 7)
    return (
        int(datetime(year, 3, mar_sun, 1, 0, tzinfo=UTC).timestamp()),
        int(datetime(year, 10, oct_sun, 1, 0, tzinfo=UTC).timestamp()),
    )


def utc_to_local_dt(ts_utc: int, tz_name: str = DEFAULT_TZ_NAME) -> datetime:
    """Converts a UTC epoch [s] to a timezone-aware local `datetime`."""
    ts_int = int(ts_utc)
    dt_utc = datetime.fromtimestamp(ts_int, tz=UTC)
    tz = get_zoneinfo(tz_name)
    if tz is not None:
        return dt_utc.astimezone(tz)
    dst_start, dst_end = eu_dst_bounds_utc(dt_utc.year)
    if dst_start <= ts_int < dst_end:
        return dt_utc.astimezone(timezone(timedelta(hours=2), name="CEST"))
    local_dt = dt_utc.astimezone(timezone(timedelta(hours=1), name="CET"))
    return local_dt.replace(fold=1) if dst_end <= ts_int < dst_end + 3600 else local_dt


def local_wall_to_utc(
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int = 0,
    tz_name: str = DEFAULT_TZ_NAME,
    fold: int = 0,
) -> int:
    """Converts local wall-clock date/time to UTC epoch [s] (EU-DST fallback)."""
    tz = get_zoneinfo(tz_name)
    if tz is not None:
        dt_local = datetime(year, month, day, hour, minute, tzinfo=tz, fold=fold)
        return int(dt_local.astimezone(UTC).timestamp())
    dst_start, dst_end = eu_dst_bounds_utc(year)
    naive = int(datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp())
    cand_cest, cand_cet = naive - 7200, naive - 3600
    in_cest = dst_start <= cand_cest < dst_end
    in_cet = not (dst_start <= cand_cet < dst_end)
    if in_cest and in_cet:
        return cand_cet if fold == 1 else cand_cest
    return cand_cest if in_cest else cand_cet


def local_midnight_utc(ts_utc: int, tz_name: str = DEFAULT_TZ_NAME) -> int:
    """Returns the UTC epoch [s] of local `00:00` on `ts_utc`'s calendar day."""
    local_dt = utc_to_local_dt(ts_utc, tz_name)
    return local_wall_to_utc(local_dt.year, local_dt.month, local_dt.day, 0, 0, tz_name)


def compute_next_2300_local_utc(now_utc: int, tz_name: str = DEFAULT_TZ_NAME) -> int:
    """Computes the next local `23:00` (today or tomorrow) as UTC epoch [s]."""
    local_now = utc_to_local_dt(now_utc, tz_name)
    target = local_now.date() + timedelta(days=1 if local_now.hour >= 23 else 0)
    return local_wall_to_utc(target.year, target.month, target.day, 23, 0, tz_name)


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
