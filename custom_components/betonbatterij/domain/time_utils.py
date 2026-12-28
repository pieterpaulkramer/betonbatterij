"""Shared timezone, UTC, and EU-DST utilities.

Pure leaf module with zero intra-domain imports and zero external dependencies
(`"requirements": []`, zero `homeassistant.*`, `numpy`, or `scipy` imports).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TZ_NAME: str = "Europe/Amsterdam"
QUARTER_S: int = 900
HALF_QUARTER_S: int = QUARTER_S // 2


def _to_utc_datetime(raw_dt: datetime) -> datetime:
    if raw_dt.tzinfo is None:
        return raw_dt.replace(tzinfo=UTC)
    return raw_dt.astimezone(UTC)


def parse_ts_utc(raw_timestamp: object) -> int | None:
    """Parses epoch seconds, `datetime`, or ISO-8601 string into UTC epoch [s]."""
    if (
        isinstance(raw_timestamp, (int, float))
        and not isinstance(raw_timestamp, bool)
        and math.isfinite(raw_timestamp)
    ):
        return math.floor(float(raw_timestamp))
    if isinstance(raw_timestamp, datetime):
        return math.floor(_to_utc_datetime(raw_timestamp).timestamp())
    if isinstance(raw_timestamp, str):
        text = raw_timestamp.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            pass
        iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            parsed_dt = datetime.fromisoformat(iso_text)
        except ValueError:
            return None
        return math.floor(_to_utc_datetime(parsed_dt).timestamp())
    return None


def align_to_quarter_utc(ts_utc: int | float) -> int:
    """Floors a UTC epoch timestamp to its enclosing 15-minute boundary [s]."""
    return (math.floor(ts_utc) // QUARTER_S) * QUARTER_S


def quarter_midpoint_utc(ts_utc: int) -> int:
    """Returns the midpoint UTC epoch [s] of a 15-minute slot starting at `ts_utc`."""
    return ts_utc + HALF_QUARTER_S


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


def local_hour_minute(ts_utc: int, tz_name: str = DEFAULT_TZ_NAME) -> tuple[int, int]:
    """Converts a UTC epoch [s] to local wall-clock `(hour, minute)`."""
    local_dt = utc_to_local_dt(ts_utc, tz_name)
    return local_dt.hour, local_dt.minute


def local_midnight_utc(ts_utc: int, tz_name: str = DEFAULT_TZ_NAME) -> int:
    """Returns the UTC epoch [s] of local `00:00` on `ts_utc`'s calendar day."""
    local_dt = utc_to_local_dt(ts_utc, tz_name)
    return local_wall_to_utc(local_dt.year, local_dt.month, local_dt.day, 0, 0, tz_name)


def compute_next_2300_local_utc(now_utc: int, tz_name: str = DEFAULT_TZ_NAME) -> int:
    """Computes the next local `23:00` (today or tomorrow) as UTC epoch [s]."""
    local_now = utc_to_local_dt(now_utc, tz_name)
    target = local_now.date() + timedelta(days=1 if local_now.hour >= 23 else 0)
    return local_wall_to_utc(target.year, target.month, target.day, 23, 0, tz_name)


def next_local_anchor_utc(
    after_utc: int,
    hour: int,
    tz_name: str,
    weekday: int | None = None,
) -> int:
    """Returns earliest UTC epoch at local `hour:00` >= `after_utc`."""
    local_dt = utc_to_local_dt(after_utc, tz_name)
    day_offset = (weekday - local_dt.weekday()) % 7 if weekday is not None else 0
    target_date = local_dt.date() + timedelta(days=day_offset)
    candidate_utc = local_wall_to_utc(
        target_date.year, target_date.month, target_date.day, hour, 0, tz_name
    )
    if candidate_utc < after_utc:
        step_days = 7 if weekday is not None else 1
        next_date = target_date + timedelta(days=step_days)
        candidate_utc = local_wall_to_utc(
            next_date.year, next_date.month, next_date.day, hour, 0, tz_name
        )
    return candidate_utc
