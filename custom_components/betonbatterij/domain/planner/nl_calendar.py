"""Dutch statutory holiday calendar, workday resolver, and local wall anchors.

Pure-Python planner calendar utilities (`"requirements": []`, zero
`homeassistant.*`, `numpy`, or `scipy` imports).
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

from .. import time_utils


@lru_cache(maxsize=64)
def easter_sunday(year: int) -> date:
    """Computes Gregorian Easter Sunday via Meeus/Jones/Butcher algorithm."""
    golden_year_mod19 = year % 19
    century = year // 100
    year_in_century = year % 100
    leap_centuries = century // 4
    century_remainder = century % 4
    proemptosis = (century + 8) // 25
    metemptosis = (century - proemptosis + 1) // 3
    epact = (19 * golden_year_mod19 + century - leap_centuries - metemptosis + 15) % 30
    leap_years_in_century = year_in_century // 4
    year_remainder = year_in_century % 4
    weekday_offset = (
        32 + 2 * century_remainder + 2 * leap_years_in_century - epact - year_remainder
    ) % 7
    month_correction = (golden_year_mod19 + 11 * epact + 22 * weekday_offset) // 451
    month_day_code = epact + weekday_offset - 7 * month_correction + 114
    month = month_day_code // 31
    day_of_month = (month_day_code % 31) + 1
    return date(year, month, day_of_month)


@lru_cache(maxsize=64)
def nl_public_holidays(year: int) -> frozenset[date]:
    """Returns statutory Dutch public holidays for `year` (incl. 5-yr lustrum)."""
    easter_date = easter_sunday(year)
    if date(year, 4, 27).weekday() == 6:
        kings_day = date(year, 4, 26)
    else:
        kings_day = date(year, 4, 27)
    holidays = {
        date(year, 1, 1),
        easter_date,
        easter_date + timedelta(days=1),
        kings_day,
        easter_date + timedelta(days=39),
        easter_date + timedelta(days=49),
        easter_date + timedelta(days=50),
        date(year, 12, 25),
        date(year, 12, 26),
    }
    if year % 5 == 0:
        holidays.add(date(year, 5, 5))
    return frozenset(holidays)


def is_nl_workday(local_date: date) -> bool:
    """Returns True when `local_date` is Mon-Fri and not a Dutch holiday."""
    return local_date.weekday() < 5 and local_date not in nl_public_holidays(
        local_date.year
    )


def resolve_workday_flag(
    local_date: date,
    today_local_date: date,
    *,
    ha_workday_today: bool | None = None,
) -> bool:
    """Uses HA `workday` sensor for today and `is_nl_workday` for future days."""
    if local_date == today_local_date and ha_workday_today is not None:
        return bool(ha_workday_today)
    return is_nl_workday(local_date)


def next_local_anchor_utc(
    after_utc: int,
    hour: int,
    tz_name: str,
    weekday: int | None = None,
) -> int:
    """Returns earliest UTC epoch at local `hour:00` >= `after_utc`."""
    local_dt = time_utils.utc_to_local_dt(after_utc, tz_name)
    day_offset = (weekday - local_dt.weekday()) % 7 if weekday is not None else 0
    target_date = local_dt.date() + timedelta(days=day_offset)
    candidate_utc = time_utils.local_wall_to_utc(
        target_date.year, target_date.month, target_date.day, hour, 0, tz_name
    )
    if candidate_utc < after_utc:
        step_days = 7 if weekday is not None else 1
        next_date = target_date + timedelta(days=step_days)
        candidate_utc = time_utils.local_wall_to_utc(
            next_date.year, next_date.month, next_date.day, hour, 0, tz_name
        )
    return candidate_utc
