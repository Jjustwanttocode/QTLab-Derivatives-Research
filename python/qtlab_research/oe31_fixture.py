"""Deterministic offline synthetic fixtures for OE-31 smile fitting and no-arbitrage tests (S1-S9).

Generates noise-free and band-noisy American CRR N=500 option ledgers directly from the compiled
``bsm_pricer_cli --batch-stdin`` binary without touching any private cache:
  * S1: Flat smile (sigma=0.25, T=30/365, 11 strikes, noise-free)
  * S2: Skewed arbitrage-free SVI truth (a=0.02, b=0.10, rho=-0.5, m=0.0, sigma=0.15, T=0.25)
  * S3: S2 with deterministic bid/ask band noise (+-0.5 vol pt, seeded +-0.2 vol pt mid shift)
  * S4: Verified Gatheral-Jacquier / Vogt Example 3.1 butterfly-arbitrage parameters
  * S5: Two-maturity synthetic slices with crossing total variance (calendar arbitrage)
  * S6: Thin chain (|P| = 5)
  * Multi-slice offline ledger for end-to-end determinism (S9) & OE-40 §7 smile-mark hook tests.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import m1b_quotes_study as ms
from . import oe31_smile as oe31
from .pricer_bridge import BatchPricerBridge, american_price_request, iv_outcome, iv_request

# Verified Gatheral & Jacquier (2014) Example 3.1 / Vogt counterexample (docs/oe31_spec.md §1, §7 S4)
VOGT_EXAMPLE_3_1: Dict[str, float] = {
    "a": -0.0410,
    "b": 0.1331,
    "m": 0.3586,
    "rho": 0.3060,
    "sigma": 0.4153,
    "T": 1.0,
}

# Frozen S2 skewed arbitrage-free SVI truth (docs/oe31_spec.md §7 S2)
S2_SVI_TRUTH: Dict[str, float] = {
    "a": 0.02,
    "b": 0.10,
    "rho": -0.5,
    "m": 0.0,
    "sigma": 0.15,
    "T": 0.25,
}


def build_synthetic_slice_ledger(
    pricer_bin: Path | str,
    ticker: str,
    date_str: str,
    expiry_str: str,
    spot: float,
    rate: float,
    dividend: float,
    T_years: float,
    strikes: Sequence[float],
    sigma_fn: Callable[[float], float],
    band_half_vol: float = 0.002,
    mid_noise_vol: Optional[Sequence[float]] = None,
    invert_with_engine: bool = False,
) -> pd.DataFrame:
    """Build an OE-30-shaped row ledger for one synthetic slice using real C++ CRR N=500 prices."""
    bridge = BatchPricerBridge(pricer_bin)
    F = spot * math.exp((rate - dividend) * T_years)
    dte_days = max(1, int(round(T_years * 365.0)))

    reqs: List[Dict[str, Any]] = []
    meta: List[Dict[str, Any]] = []
    for idx, k_val in enumerate(strikes):
        log_k = math.log(float(k_val) / F)
        sig_true = float(sigma_fn(log_k))
        shift = float(mid_noise_vol[idx]) if mid_noise_vol is not None else 0.0
        sig_mid = max(0.02, sig_true + shift)
        sig_bid = max(0.01, sig_mid - band_half_vol)
        sig_ask = sig_mid + band_half_vol
        for cp in ("call", "put"):
            reqs.append(american_price_request(cp, spot, float(k_val), T_years, rate, dividend, sig_bid, 500))
            reqs.append(american_price_request(cp, spot, float(k_val), T_years, rate, dividend, sig_mid, 500))
            reqs.append(american_price_request(cp, spot, float(k_val), T_years, rate, dividend, sig_ask, 500))
            meta.append({
                "strike": float(k_val), "cp": cp,
                "sig_bid": sig_bid, "sig_mid": sig_mid, "sig_ask": sig_ask,
            })

    resps = bridge.run(reqs, raise_on_error=True)
    rows: List[Dict[str, Any]] = []
    iv_reqs: List[Dict[str, Any]] = []
    for i, m in enumerate(meta):
        p_bid = float(resps[3 * i + 0]["price"])
        p_mid = float(resps[3 * i + 1]["price"])
        p_ask = float(resps[3 * i + 2]["price"])
        # Keep bid/ask symmetric around p_mid so 0.5*(bid+ask)==p_mid
        half_p = max(1e-4, 0.5 * (p_ask - p_bid))
        bid = max(1e-4, p_mid - half_p)
        ask = p_mid + half_p
        row = {
            "ticker": ticker, "source_file": "oe31_fixture", "source_sha256": "oe31_fixture",
            "date": date_str, "expiry": expiry_str, "strike": m["strike"], "cp": m["cp"],
            "bid": bid, "ask": ask, "mid": 0.5 * (bid + ask),
            "quote_size": "unknown", "last_quote_time": "unknown", "quote_age_seconds": None,
            "quote_freshness_status": "unknown", "dte_days": dte_days, "T_years": T_years,
            "spot": spot, "rate_r": rate, "div_yield_q": dividend, "split_basis_status": "verified_raw_basis",
            "passed_frozen_quote_filter": True, "terminal_state": "retained",
            "full_reasons": "", "quote_reasons_all": "",
            "flag_stale_looking": False, "flag_unpaired_strike": False, "flags": "",
            "iv_mid": m["sig_mid"], "iv_mid_reason": "OK", "iv_mid_identifiability": "reliable", "iv_mid_flags": "",
            "iv_bid": m["sig_bid"], "iv_bid_reason": "OK",
            "iv_ask": m["sig_ask"], "iv_ask_reason": "OK",
            "iv_band_width_volpts": 100.0 * (m["sig_ask"] - m["sig_bid"]),
        }
        rows.append(row)
        if invert_with_engine:
            iv_reqs.append(iv_request("american", m["cp"], spot, m["strike"], T_years, rate, dividend, row["mid"], steps=500, diagnostics=True))

    if invert_with_engine and iv_reqs:
        iv_resps = bridge.run(iv_reqs, raise_on_error=False)
        for row, resp in zip(rows, iv_resps):
            out = iv_outcome(resp)
            diag = out.get("diagnostics") or {}
            row["iv_mid_reason"] = out["reason_code"]
            row["iv_mid_identifiability"] = str(diag.get("identifiability", "not_applicable"))
            row["iv_mid"] = float(out["iv"]) if out["ok"] else None

    return pd.DataFrame(rows)


def build_offline_ledger(pricer_bin: Path | str) -> pd.DataFrame:
    """Multi-ticker, multi-date offline ledger (feasible + thin slices) for OE-31 end-to-end & determinism tests."""
    sched = ms.weekly_schedule()
    dates = [sched[i]["scheduled_date"] for i in (4, 12, 20)]
    rng = np.random.default_rng(20260331)
    parts: List[pd.DataFrame] = []

    p = S2_SVI_TRUTH
    def _svi_sig(log_k: float) -> float:
        w, _, _ = oe31.svi_eval(log_k, p["a"], p["b"], p["rho"], p["m"], p["sigma"])
        return math.sqrt(float(w) / p["T"])

    for t_idx, (ticker, spot0, q) in enumerate((("SYN_A", 100.0, 0.0), ("SYN_B", 200.0, 0.015))):
        for d_idx, d in enumerate(dates):
            spot = spot0 * (1.0 + 0.02 * (d_idx - 1))
            exp = d + dt.timedelta(days=91)
            T = p["T"]
            # Feasible slice (11 strikes) on dates 0, 1; thin slice (5 strikes) on SYN_B date 2
            if ticker == "SYN_B" and d_idx == 2:
                rel = np.linspace(-0.08, 0.08, 5)
            else:
                rel = np.linspace(-0.20, 0.20, 11)
            strikes = [float(round(spot * math.exp(r_k), 2)) for r_k in rel]
            noise = rng.uniform(-0.002, 0.002, size=len(strikes))
            parts.append(build_synthetic_slice_ledger(
                pricer_bin, ticker, d.isoformat(), exp.isoformat(), spot, 0.045, q, T,
                strikes, _svi_sig, band_half_vol=0.005, mid_noise_vol=noise, invert_with_engine=False,
            ))

    return pd.concat(parts, ignore_index=True)
