"""Minimal NYSE full-day-closure calendar (2021-2030) for missing-session diagnostics.

Only *full-day* closures are modelled (early 13:00 closes are still sessions).
This is a diagnostic aid, not an authoritative exchange calendar: Alpaca's bars are the
ground truth for which sessions traded; this module is only used to flag discrepancies.
"""

from __future__ import annotations

import datetime as dt
from typing import List, Set

# One-off full-day closures outside the regular holiday rules.
_SPECIAL_CLOSURES = {
    dt.date(2025, 1, 9),  # National Day of Mourning (President Carter)
}


def _easter(year: int) -> dt.date:
    """Gregorian Easter Sunday (anonymous / Meeus-Jones-Butcher algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day: dt.date, *, saturday_to_friday: bool = True) -> dt.date | None:
    if day.weekday() == 5:  # Saturday
        return day - dt.timedelta(days=1) if saturday_to_friday else None
    if day.weekday() == 6:  # Sunday
        return day + dt.timedelta(days=1)
    return day


def nyse_holidays(year: int) -> Set[dt.date]:
    """Full-day NYSE closures falling in ``year``."""
    days: Set[dt.date] = set()
    # New Year's Day: Saturday holidays are NOT observed on the prior Friday.
    ny = _observed(dt.date(year, 1, 1), saturday_to_friday=False)
    if ny is not None:
        days.add(ny)
    days.add(_nth_weekday(year, 1, 0, 3))  # Martin Luther King Jr. Day
    days.add(_nth_weekday(year, 2, 0, 3))  # Washington's Birthday
    days.add(_easter(year) - dt.timedelta(days=2))  # Good Friday
    days.add(_last_weekday(year, 5, 0))  # Memorial Day
    if year >= 2022:
        jt = _observed(dt.date(year, 6, 19))
        if jt is not None:
            days.add(jt)  # Juneteenth
    days.add(_observed(dt.date(year, 7, 4)))  # Independence Day
    days.add(_nth_weekday(year, 9, 0, 1))  # Labor Day
    days.add(_nth_weekday(year, 11, 3, 4))  # Thanksgiving
    days.add(_observed(dt.date(year, 12, 25)))  # Christmas
    days |= {d for d in _SPECIAL_CLOSURES if d.year == year}
    # Only keep days actually inside the requested year (e.g. observed shifts).
    return {d for d in days if d.year == year}


def expected_sessions(start: dt.date, end: dt.date) -> List[dt.date]:
    """Expected NYSE trading sessions in ``[start, end]`` (weekdays minus full-day holidays)."""
    holidays: Set[dt.date] = set()
    for year in range(start.year, end.year + 1):
        holidays |= nyse_holidays(year)
    out: List[dt.date] = []
    day = start
    while day <= end:
        if day.weekday() < 5 and day not in holidays:
            out.append(day)
        day += dt.timedelta(days=1)
    return out
