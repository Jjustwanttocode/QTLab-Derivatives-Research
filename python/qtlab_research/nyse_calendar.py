"""Minimal NYSE full-day-closure calendar (2021-2030) for missing-session diagnostics.

Full-day closures are modelled by ``nyse_holidays``; scheduled 13:00 ET early closes are still sessions\r\n(``expected_sessions`` includes them) and are exposed separately via ``nyse_early_closes``.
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


# --------------------------------------------------------------------------------------
# Scheduled 13:00 ET early closes and month-end helpers (2021-2030)
# --------------------------------------------------------------------------------------
def nyse_early_closes(year: int) -> Set[dt.date]:
    """Scheduled NYSE 13:00 ET early closes in ``year``.

    Rules: July 3 (a weekday that is not itself a full closure, so 2026-07-03 - the observed
    Independence Day holiday because July 4 is a Saturday - is excluded), the Friday after
    Thanksgiving, and December 24 (a weekday that is not a full closure).
    """
    holidays = nyse_holidays(year)
    days: Set[dt.date] = set()
    jul3 = dt.date(year, 7, 3)
    if jul3.weekday() < 5 and jul3 not in holidays:
        days.add(jul3)
    days.add(_nth_weekday(year, 11, 3, 4) + dt.timedelta(days=1))  # Friday after Thanksgiving
    dec24 = dt.date(year, 12, 24)
    if dec24.weekday() < 5 and dec24 not in holidays:
        days.add(dec24)
    return days - holidays


def is_session(day: dt.date) -> bool:
    """True if ``day`` is an expected NYSE trading session (full or early close)."""
    return day.weekday() < 5 and day not in nyse_holidays(day.year)


def is_early_close(day: dt.date) -> bool:
    """True if ``day`` is a scheduled 13:00 ET early-close session."""
    return day in nyse_early_closes(day.year)


def is_full_regular_session(day: dt.date) -> bool:
    """True if ``day`` is a full 16:00 ET regular session (a session that is not an early close)."""
    return is_session(day) and not is_early_close(day)


def last_expected_session_of_month(year: int, month: int) -> dt.date:
    """Last expected NYSE trading session (full or early close) of the calendar month."""
    day = dt.date(year + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1)
    while not is_session(day):
        day -= dt.timedelta(days=1)
    return day


def preceding_full_regular_session(day: dt.date, *, same_iso_week: bool = False) -> dt.date | None:
    """Latest full 16:00 ET session on or before ``day`` (``None`` if none within the ISO week
    when ``same_iso_week`` is set)."""
    cur = day
    for _ in range(14):
        if same_iso_week and cur.isocalendar()[:2] != day.isocalendar()[:2]:
            return None
        if is_full_regular_session(cur):
            return cur
        cur -= dt.timedelta(days=1)
    return None
