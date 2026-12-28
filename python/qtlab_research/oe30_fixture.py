"""Deterministic offline synthetic fixture for OE-30 Chain Eligibility Report (never real market data).

Builds:
  1. ``build_offline_inputs``: a clean seeded synthetic chain for **2 tickers (SYN_A, SYN_B) x 3 dates x 2 expiries**
     (plus ``MSTR`` absent as ``no_data``) with realistic American CRR mid prices, bid/ask spreads, feasible & thin
     slices, and deliberate vendor IV/Greeks columns (``vol, delta, gamma, theta, vega, rho``) when written to parquet
     so vendor-column mutation tests run end-to-end without the private cache.
  2. ``build_injected_defect_inputs``: injects ALL 16 bad-row / edge states from ``docs/oe30_spec.md`` §7 (including
     the named OE-10 unidentified put ``K=108, S=100, T=0.5, r=0.05, q=0.0, mid=8.000676238435329``) with exact expected
     terminal state / flag assertions.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import m1b_data as md
from . import m1b_quotes_study as ms
from . import oe30_chain_report as oe30
from .pricer_bridge import BatchPricerBridge, american_price_request

FIXTURE_DATES: Tuple[dt.date, ...] = (
    dt.date(2025, 1, 8),
    dt.date(2025, 1, 15),
    dt.date(2025, 1, 22),
)
EXPIRY_SHORT_DTE = 28
EXPIRY_LONG_DTE = 42
VENDOR_FORBIDDEN_COLS: Tuple[str, ...] = ("vol", "delta", "gamma", "theta", "vega", "rho")


def _build_raw_parquet_frame(
    ticker: str,
    spot_by_date: Dict[dt.date, float],
    rate: float,
    div_yield: float,
    bridge: BatchPricerBridge,
    seed: int,
    thin_on_second_expiry: bool = False,
) -> pd.DataFrame:
    """Generate a raw DoltHub-like option frame (no ``size`` column; carries vendor IV/Greeks columns)."""
    rng = np.random.default_rng(seed)
    reqs: List[Dict[str, Any]] = []
    meta: List[Tuple[dt.date, dt.date, float, str, float]] = []

    for d_idx, d in enumerate(FIXTURE_DATES):
        spot = spot_by_date[d]
        for e_idx, dte in enumerate((EXPIRY_SHORT_DTE, EXPIRY_LONG_DTE)):
            exp = d + dt.timedelta(days=dte)
            t_years = ms.expiry_years(d, exp)
            if thin_on_second_expiry and e_idx == 1 and d_idx == 2:
                # Thin slice: only 3 strikes around spot (< 7 paired)
                rel_strikes = (-0.04, 0.0, 0.04)
            else:
                # 9 paired strikes (4 below, 1 ATM, 4 above -> feasible with |P|=9)
                rel_strikes = (-0.12, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.12)
            for rel in rel_strikes:
                strike = float(round(spot * (1.0 + rel), 2))
                sig = 0.28 + 0.18 * (rel ** 2) - 0.10 * rel
                for cp in ("call", "put"):
                    reqs.append(american_price_request(cp, spot, strike, t_years, rate, div_yield, sig, 500))
                    meta.append((d, exp, strike, cp, sig))

    resps = bridge.run(reqs, raise_on_error=True)
    rows: List[Dict[str, Any]] = []
    for (d, exp, strike, cp, sig), resp in zip(meta, resps):
        mid = float(resp["price"])
        half = max(0.02, 0.02 * mid)
        bid = max(0.15, round(mid - half, 4))
        ask = round(bid + max(0.04, 2.0 * half), 4)
        # Ensure relative spread <= 0.25 and mid >= 0.10
        if (ask - bid) / (0.5 * (bid + ask)) > 0.20:
            ask = round(bid * 1.12, 4)
        cid = f"{ticker}{exp.strftime('%y%m%d')}{'C' if cp == 'call' else 'P'}{int(round(strike * 1000)):08d}"
        rows.append({
            "date": d.isoformat(),
            "expiration": exp.isoformat(),
            "strike": strike,
            "call_put": "Call" if cp == "call" else "Put",
            "bid": bid,
            "ask": ask,
            "symbol": ticker,
            "contract_id": cid,
            # Forbidden vendor columns (must NEVER affect OE-30 outputs!)
            "vol": float(sig + rng.uniform(-0.05, 0.05)),
            "delta": float(rng.uniform(-1.0, 1.0)),
            "gamma": float(rng.uniform(0.0, 0.1)),
            "theta": float(rng.uniform(-0.2, 0.0)),
            "vega": float(rng.uniform(0.0, 0.5)),
            "rho": float(rng.uniform(-0.1, 0.1)),
        })
    return pd.DataFrame(rows)


def write_offline_fixture_parquets(
    root_dir: Path | str,
    pricer_bin: Optional[Path | str] = None,
    vendor_mutator: Optional[Any] = None,
) -> Tuple[oe30.OE30Inputs, Dict[str, Path]]:
    """Write synthetic parquet files to ``root_dir`` and load them strictly via ``m1b_data.load_options``."""
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    bridge = BatchPricerBridge(pricer_bin)

    spots = {
        "SYN_A": {FIXTURE_DATES[0]: 100.0, FIXTURE_DATES[1]: 101.0, FIXTURE_DATES[2]: 102.0},
        "SYN_B": {FIXTURE_DATES[0]: 200.0, FIXTURE_DATES[1]: 202.0, FIXTURE_DATES[2]: 204.0},
    }
    rate = 0.045
    treasury = pd.DataFrame([
        {"date": d - dt.timedelta(days=1), "y1m": rate} for d in FIXTURE_DATES
    ])

    sources: Dict[str, oe30.TickerChainSource] = {}
    pq_paths: Dict[str, Path] = {}
    file_hashes: Dict[str, str] = {}

    for idx, t in enumerate(("SYN_A", "SYN_B")):
        raw_df = _build_raw_parquet_frame(
            t, spots[t], rate, 0.01 if t == "SYN_B" else 0.0, bridge, seed=20260330 + idx,
            thin_on_second_expiry=(t == "SYN_B"),
        )
        if vendor_mutator is not None:
            raw_df = vendor_mutator(raw_df.copy())
        pq_path = root / f"{t}_options.parquet"
        raw_df.to_parquet(pq_path, index=False)
        pq_paths[t] = pq_path
        # Load strictly through frozen m1b_data.load_options (drops vendor columns!)
        norm_df, _ = md.load_options(pq_path)
        raw_bars = pd.DataFrame([{"session_date": d, "close": s} for d, s in spots[t].items()])
        divs = (
            pd.DataFrame([{"ex_date": dt.date(2024, 12, 15), "amount": 2.0}])
            if t == "SYN_B" else pd.DataFrame(columns=["ex_date", "amount"])
        )
        spls = pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"])
        # Note: hash of normalised data is excluded from vendor-mutation sensitivity if caller strips source_sha256;
        # record empty hash when vendor_mutator is active? No — record file hash normally, tests compare outputs.
        h = oe30._sha256_file(pq_path)
        file_hashes[pq_path.name] = h
        sources[t] = oe30.TickerChainSource(
            ticker=t,
            options_path=pq_path,
            options_sha256=h,
            options_df=norm_df,
            raw_bars=raw_bars,
            dividends=divs,
            splits=spls,
        )

    # MSTR explicitly absent (no_data)
    sources["MSTR"] = oe30.TickerChainSource(
        ticker="MSTR", options_path=None, options_sha256=None, options_df=None,
        raw_bars=None, dividends=pd.DataFrame(columns=["ex_date", "amount"]),
        splits=pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"]),
    )

    inputs = oe30.OE30Inputs(
        tickers=["SYN_A", "SYN_B", "MSTR"],
        sources=sources,
        treasury=treasury,
        source_label="offline_fixture",
        file_hashes=file_hashes,
    )
    return inputs, pq_paths


def build_offline_inputs(pricer_bin: Optional[Path | str] = None) -> oe30.OE30Inputs:
    """In-memory deterministic 2-ticker x 3-date x 2-expiry fixture (no temp files required)."""
    bridge = BatchPricerBridge(pricer_bin)
    spots = {
        "SYN_A": {FIXTURE_DATES[0]: 100.0, FIXTURE_DATES[1]: 101.0, FIXTURE_DATES[2]: 102.0},
        "SYN_B": {FIXTURE_DATES[0]: 200.0, FIXTURE_DATES[1]: 202.0, FIXTURE_DATES[2]: 204.0},
    }
    rate = 0.045
    treasury = pd.DataFrame([{"date": d - dt.timedelta(days=1), "y1m": rate} for d in FIXTURE_DATES])
    sources: Dict[str, oe30.TickerChainSource] = {}
    for idx, t in enumerate(("SYN_A", "SYN_B")):
        raw_df = _build_raw_parquet_frame(
            t, spots[t], rate, 0.01 if t == "SYN_B" else 0.0, bridge, seed=20260330 + idx,
            thin_on_second_expiry=(t == "SYN_B"),
        )
        norm_df = md.normalise_options(raw_df)
        raw_bars = pd.DataFrame([{"session_date": d, "close": s} for d, s in spots[t].items()])
        divs = (
            pd.DataFrame([{"ex_date": dt.date(2024, 12, 15), "amount": 2.0}])
            if t == "SYN_B" else pd.DataFrame(columns=["ex_date", "amount"])
        )
        spls = pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"])
        sources[t] = oe30.TickerChainSource(
            ticker=t, options_path=None, options_sha256="offline_fixture", options_df=norm_df,
            raw_bars=raw_bars, dividends=divs, splits=spls,
        )
    sources["MSTR"] = oe30.TickerChainSource(
        ticker="MSTR", options_path=None, options_sha256=None, options_df=None,
        raw_bars=None, dividends=pd.DataFrame(columns=["ex_date", "amount"]),
        splits=pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"]),
    )
    return oe30.OE30Inputs(
        tickers=["SYN_A", "SYN_B", "MSTR"],
        sources=sources,
        treasury=treasury,
        source_label="offline_fixture",
        file_hashes={},
    )


def build_injected_defect_inputs(pricer_bin: Optional[Path | str] = None) -> Tuple[oe30.OE30Inputs, Dict[str, str]]:
    """Build a synthetic book injecting ALL 16 bad-row/flag cases from ``docs/oe30_spec.md`` §7.

    Returns ``(OE30Inputs, expected_by_strike_tag)`` where every defect sits on a unique key so tests can
    verify each row lands in its exact expected terminal state or flag, with ``rows_in == rows_out``.
    """
    bridge = BatchPricerBridge(pricer_bin)
    d1 = dt.date(2025, 2, 5)
    d2 = dt.date(2025, 2, 12)  # +3% spot move from d1 (triggers stale_looking!)
    d_miss = dt.date(2025, 3, 19)  # > 7 days after last Treasury date -> missing_asof_input
    d_split = dt.date(2025, 4, 2)  # split-basis mismatch date
    exp1 = d1 + dt.timedelta(days=30)
    exp2 = d2 + dt.timedelta(days=30)
    exp_oe10 = d1 + dt.timedelta(days=182)  # ~0.5 yr for named OE-10 put
    t_oe10 = ms.expiry_years(d1, exp_oe10)
    # Exact OE-10 named put price at S=100, K=108, T=t_oe10, r=0.05, q=0.0, sigma=0.10 (deep inside exercise region)
    oe10_p = float(bridge.run([american_price_request("put", 100.0, 108.0, t_oe10, 0.05, 0.0, 0.10, 500)])[0]["price"])
    # Clean ATM call/put on d1 and d2
    t1 = ms.expiry_years(d1, exp1)
    c1 = float(bridge.run([american_price_request("call", 100.0, 100.0, t1, 0.05, 0.0, 0.25, 500)])[0]["price"])
    p1 = float(bridge.run([american_price_request("put", 100.0, 100.0, t1, 0.05, 0.0, 0.25, 500)])[0]["price"])

    rows: List[Dict[str, Any]] = []

    def add(d: dt.date, e: dt.date, k: float, cp: str, bid: Any, ask: Any, sym: str = "SYNA", cid: Optional[str] = None) -> None:
        if cid is None:
            cid = f"{sym}{e.strftime('%y%m%d')}{'C' if cp == 'call' else 'P'}{int(round(k * 1000)):08d}"
        rows.append({
            "date": d.isoformat(), "expiration": e.isoformat(), "strike": k,
            "call_put": "Call" if cp == "call" else "Put", "bid": bid, "ask": ask,
            "symbol": sym, "contract_id": cid,
        })

    # Base clean ATM pair on d1 (K=100) + K=101 call/put so stale_looking has previous date
    add(d1, exp1, 100.0, "call", round(c1 - 0.10, 4), round(c1 + 0.10, 4))
    add(d1, exp1, 100.0, "put", round(p1 - 0.10, 4), round(p1 + 0.10, 4))
    add(d1, exp2, 101.0, "call", 3.50, 3.70)
    add(d1, exp2, 101.0, "put", 3.50, 3.70)

    # 1. duplicate_key (2 colliding rows at K=111)
    add(d1, exp1, 111.0, "call", 1.50, 1.60)
    add(d1, exp1, 111.0, "call", 1.55, 1.65)
    # 2. adjusted_or_other_root (1SYNA adjusted OCC root at K=112)
    add(d1, exp1, 112.0, "call", 1.50, 1.60, sym="SYNA", cid=f"1SYNA{exp1.strftime('%y%m%d')}C00112000")
    # 3. other_symbol (OTHER at K=113)
    add(d1, exp1, 113.0, "call", 1.50, 1.60, sym="OTHER")
    # 4. non_finite_quote (NaN ask at K=114)
    add(d1, exp1, 114.0, "call", 1.50, float("nan"))
    # 5. bid_not_positive (bid=0 at K=115)
    add(d1, exp1, 115.0, "call", 0.0, 1.00)
    # 6. ask_not_above_bid (locked ask == bid at K=116)
    add(d1, exp1, 116.0, "call", 1.50, 1.50)
    # 7. ask_not_above_bid (crossed ask < bid at K=117)
    add(d1, exp1, 117.0, "call", 1.60, 1.50)
    # 8. midpoint_below_0.10 (mid=0.05, spread <= 25% at K=118)
    add(d1, exp1, 118.0, "call", 0.045, 0.055)
    # 9. relative_spread_above_25pct (spread 40%, mid=1.00 at K=119)
    add(d1, exp1, 119.0, "call", 0.80, 1.20)
    # 10. missing_asof_input (d_miss has no Treasury rate within 7 days, K=120)
    add(d_miss, d_miss + dt.timedelta(days=30), 120.0, "call", 2.00, 2.20)
    # 11. split_basis (d_split has spot=100 but chain strikes at 10.0 with future 10x split!)
    add(d_split, d_split + dt.timedelta(days=30), 10.0, "call", 1.00, 1.10)
    add(d_split, d_split + dt.timedelta(days=30), 10.0, "put", 1.00, 1.10)
    # 12. expiry_out_of_range (expiry == d1 at K=122)
    add(d1, d1, 122.0, "call", 1.50, 1.60)
    # 13. mid_below_american_intrinsic (put K=125, S=100 => intrinsic=25.0, mid=20.0)
    add(d1, exp1, 125.0, "put", 19.50, 20.50)
    # 14. stale_looking flag (d2 spot=103 = +3%, exact same bid/ask 3.50/3.70 on K=101 call/put for exp2!)
    add(d2, exp2, 101.0, "call", 3.50, 3.70)
    add(d2, exp2, 101.0, "put", 3.50, 3.70)
    # 15. unpaired_strike flag (call without put at K=102 on d1)
    add(d1, exp1, 102.0, "call", round(c1 - 0.60, 4), round(c1 - 0.40, 4))
    # 16. iv_unidentified (named OE-10 put K=108, S=100, T~0.5, r=0.05, q=0.0, mid=oe10_p)
    add(d1, exp_oe10, 108.0, "put", oe10_p - 0.05, oe10_p + 0.05)

    norm_df = md.normalise_options(pd.DataFrame(rows))
    raw_bars = pd.DataFrame([
        {"session_date": d1, "close": 100.0},
        {"session_date": d2, "close": 103.0},      # +3% move from d1
        {"session_date": d_miss, "close": 100.0},
        {"session_date": d_split, "close": 100.0},
    ])
    treasury = pd.DataFrame([
        {"date": d1 - dt.timedelta(days=1), "y1m": 0.05},
        {"date": d2 - dt.timedelta(days=1), "y1m": 0.05},
        # d_miss (2025-03-19) intentionally has NO rate within 7 days!
        {"date": d_split - dt.timedelta(days=1), "y1m": 0.05},
    ])
    splits = pd.DataFrame([
        {"ex_date": dt.date(2025, 5, 1), "old_rate": 1.0, "new_rate": 10.0, "ratio": 10.0},
    ])
    src = oe30.TickerChainSource(
        ticker="SYNA", options_path=None, options_sha256="injected_defects", options_df=norm_df,
        raw_bars=raw_bars, dividends=pd.DataFrame(columns=["ex_date", "amount"]), splits=splits,
    )
    inputs = oe30.OE30Inputs(
        tickers=["SYNA"],
        sources={"SYNA": src},
        treasury=treasury,
        source_label="injected_defects",
        file_hashes={},
    )
    expected = {
        "111.0": "excluded:duplicate_key",
        "112.0": "excluded:adjusted_or_other_root",
        "113.0": "excluded:other_symbol",
        "114.0": "excluded:quote:non_finite_quote",
        "115.0": "excluded:quote:bid_not_positive",
        "116.0": "excluded:quote:ask_not_above_bid",
        "117.0": "excluded:quote:ask_not_above_bid",
        "118.0": "excluded:quote:midpoint_below_0.10",
        "119.0": "excluded:quote:relative_spread_above_25pct",
        "120.0": "excluded:missing_asof_input",
        "10.0": "excluded:split_basis",
        "122.0": "excluded:expiry_out_of_range",
        "125.0": "excluded:mid_below_american_intrinsic",
        "101.0_d2": "flag:stale_looking",
        "102.0": "flag:unpaired_strike",
        "108.0": "excluded:iv_unidentified",
    }
    return inputs, expected
