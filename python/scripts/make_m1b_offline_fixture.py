"""Generate the deterministic SYNTHETIC M1B offline fixtures (not real market data).

    python python/scripts/make_m1b_offline_fixture.py

Writes (under python/qtlab_research/fixtures/):
  * spy_m1b_offline_fixture.csv                 - synthetic SPY option chain on the frozen weekly schedule
  * cboe_2023_08_25_spy_441_fixture.json        - synthetic 15:45 ET call/put pair (separate intraday example)

Deliberate edge cases (so the offline run exercises the exclusion paths):
  * schedule index 20: put quote far too wide (single-leg date)
  * schedule index 40: no archive rows at all (``archive_date_missing``)
  * schedule index 60: call bid = 0 (single-leg date)
  * every date also carries adjusted-root ``1SPY`` rows at a *nearer-to-30-DTE* expiry that must be ignored
"""

from __future__ import annotations

import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qtlab_research.alpaca_client import load_offline_fixture  # noqa: E402
from qtlab_research.m1b_quotes_study import weekly_schedule  # noqa: E402

SEED = 20260301
FIXTURES = ROOT / "qtlab_research" / "fixtures"
OUT_CSV = FIXTURES / "spy_m1b_offline_fixture.csv"
OUT_CBOE = FIXTURES / "cboe_2023_08_25_spy_441_fixture.json"


def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bsm(cp: str, s: float, k: float, t: float, r: float, q: float, sig: float) -> float:
    sq = math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sig * sig) * t) / (sig * sq)
    d2 = d1 - sq * sig
    if cp == "C":
        return s * math.exp(-q * t) * _ncdf(d1) - k * math.exp(-r * t) * _ncdf(d2)
    return k * math.exp(-r * t) * _ncdf(-d2) - s * math.exp(-q * t) * _ncdf(-d1)


def osi(root: str, expiry: dt.date, cp: str, strike: float) -> str:
    return f"{root}{expiry:%y%m%d}{cp}{int(round(strike * 1000)):08d}"


def main() -> None:
    bars = load_offline_fixture().bars
    close = {r.session_date: float(r.close) for r in bars.itertuples(index=False)}
    rng = np.random.default_rng(SEED)
    sched = [r["scheduled_date"] for r in weekly_schedule()]
    lines = ["date,symbol,contract_id,expiry,type,strike,bid,ask,bid_size,ask_size"]
    for idx, d in enumerate(sched):
        if idx == 40:
            continue  # archive gap
        s = close[d]
        centre = round(s)
        fridays = [d + dt.timedelta(days=i) for i in range(15, 51) if (d + dt.timedelta(days=i)).weekday() == 4]
        for expiry in fridays:
            t = (expiry - d).days / 365.0
            for k in range(centre - 3, centre + 4):
                for cp in ("C", "P"):
                    sig = 0.115 + 0.015 * float(rng.standard_normal()) + (0.00015 * (centre - k) if cp == "P" else 0.0)
                    mid = max(bsm(cp, s, float(k), t, 0.045, 0.013, max(sig, 0.08)), 0.02)
                    half = 0.01 + 0.012 * mid
                    bid, ask = round(mid - half, 2), round(mid + half, 2)
                    if idx == 20 and cp == "P":
                        ask = round(ask * 1.8, 2)
                    if idx == 60 and cp == "C":
                        bid = 0.0
                    lines.append(f"{d},SPY,{osi('SPY', expiry, cp, k)},{expiry},{'call' if cp == 'C' else 'put'},{k:.1f},"
                                 f"{bid:.2f},{ask:.2f},{int(rng.integers(5, 500))},{int(rng.integers(5, 500))}")
        # adjusted-root decoys at a 30-DTE expiry with the ATM strike: must never be selected
        decoy = d + dt.timedelta(days=30)
        for cp in ("C", "P"):
            lines.append(f"{d},SPY,{osi('1SPY', decoy, cp, centre)},{decoy},{'call' if cp == 'C' else 'put'},{centre:.1f},"
                         f"1.00,1.10,10,10")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_CSV.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(lines) - 1} rows to {OUT_CSV}")

    d = dt.date(2023, 8, 25)
    s_1545, k, expiry = 440.5, 441.0, dt.date(2023, 9, 22)
    t = ((dt.datetime(2023, 9, 22, 20, 0) - dt.datetime(2023, 8, 25, 19, 45)).total_seconds()) / (365 * 86400)
    import json
    payload = {"provenance": {"source_product": "SYNTHETIC fixture mimicking the Cboe DataShop 15:45 ET SPY 441 pair (not market data)"},
               "contract_spec": {"underlying_symbol": "SPY", "quote_date": d.isoformat(), "expiration": expiry.isoformat(),
                                 "strike": k, "dte_calendar": 28},
               "snapshot_1545_et": {}, "snapshot_eod_separate": {"note": "must never be merged with the 15:45 ET block"}}
    for name, cp in (("call", "C"), ("put", "P")):
        mid = bsm(cp, s_1545, k, t, 0.0535, 0.0145, 0.14)
        payload["snapshot_1545_et"][name] = {
            "snapshot_time_et": "15:45:00", "active_underlying_price_1545": s_1545, "bid_1545": round(mid - 0.04, 2),
            "ask_1545": round(mid + 0.04, 2), "bid_size_1545": 40, "ask_size_1545": 50}
    OUT_CBOE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT_CBOE}")


if __name__ == "__main__":
    main()
