"""Generate the deterministic SYNTHETIC SPY-like offline fixture (not real market data).

    python python/scripts/make_offline_fixture.py

Writes python/qtlab_research/fixtures/spy_offline_fixture.csv covering every expected NYSE session
2021-09-01..2026-02-28 with Alpaca-style UTC bar timestamps (00:00 US/Eastern).
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qtlab_research.nyse_calendar import expected_sessions  # noqa: E402

SEED = 20260101
OUT = ROOT / "qtlab_research" / "fixtures" / "spy_offline_fixture.csv"


def main() -> None:
    sessions = expected_sessions(dt.date(2021, 9, 1), dt.date(2026, 2, 28))
    rng = np.random.default_rng(SEED)
    omega, alpha, beta = 2.0e-6, 0.10, 0.86  # GARCH(1,1) daily variance, unconditional ~ 5e-5 (~11% annual)
    var = 1.0e-4
    close = 450.0
    ny = ZoneInfo("America/New_York")
    lines = ["timestamp,open,high,low,close,volume"]
    for d in sessions:
        z = float(rng.standard_normal())
        ret = 0.0004 + math.sqrt(var) * z
        open_ = close * math.exp(0.3 * ret)
        new_close = close * math.exp(ret)
        hi = max(open_, new_close) * (1 + abs(float(rng.standard_normal())) * 0.003)
        lo = min(open_, new_close) * (1 - abs(float(rng.standard_normal())) * 0.003)
        vol = int(8e7 * math.exp(float(rng.standard_normal()) * 0.25))
        ts = dt.datetime(d.year, d.month, d.day, tzinfo=ny).astimezone(dt.timezone.utc)
        lines.append(f"{ts:%Y-%m-%dT%H:%M:%SZ},{open_:.4f},{hi:.4f},{lo:.4f},{new_close:.4f},{vol}")
        var = omega + alpha * (ret - 0.0004) ** 2 + beta * var
        close = round(new_close, 4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(sessions)} rows to {OUT}")


if __name__ == "__main__":
    main()
