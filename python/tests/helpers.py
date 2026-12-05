"""Plain helper functions shared by tests."""

from __future__ import annotations

import datetime as dt
import math
import random
from pathlib import Path

from qtlab_research.nyse_calendar import expected_sessions

STUB = Path(__file__).resolve().parent / "stub_pricer.py"


class InProcessBridge:
    """Drop-in for ``PricerBridge`` that calls the pure-Python reference BSM in-process (fast; no subprocess)."""

    def price(self, option_type, spot, strike, expiry, rate, dividend, vol):
        from stub_pricer import price

        return price(option_type, float(spot), float(strike), float(expiry), float(rate), float(dividend), float(vol))


def synthetic_series(n_days: int = 1400, seed: int = 7, start_price: float = 100.0):
    """Deterministic random-walk closes on real expected sessions starting 2021-09-01."""
    sessions = expected_sessions(dt.date(2021, 9, 1), dt.date(2026, 12, 31))[:n_days]
    rnd = random.Random(seed)
    closes, c = [], start_price
    for _ in sessions:
        c *= math.exp(rnd.gauss(0.0003, 0.01))
        closes.append(c)
    return sessions, closes
