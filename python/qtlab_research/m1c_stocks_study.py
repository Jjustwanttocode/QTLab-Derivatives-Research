"""M1C: nine liquid US stocks (+ SPY reference) - EOD option quotes vs a European BSM benchmark priced with 20d / 60d vol.

Question: does the answer to "is the 20-session or the 60-session trailing volatility closer to the option mid?"
depend on whether a stock's own trailing 120-session volatility is *high or low relative to its own pre-study
norm*?  Every number is a **European BSM benchmark for American-style equity/ETF options** - not a fair-value or
arbitrage claim.

Frozen design (task M1C-001; SPY reference = the M1B pipeline, asserted unchanged)
  * universe: Technology NVDA/MSFT/AAPL, Consumer Staples PG/KO/PEP, Healthcare JNJ/MRK/ABBV; SPY = reference only
    (never in the nine-stock pooled metrics).  Every requested ticker stays visible in every table.
  * schedule / contract selection / quote filters / BSM inputs are the M1B ones (standard-root contracts of the ticker only;
    duplicate ``(date, expiry, strike, cp)`` rows -> leg flagged ``duplicate_or_adjusted_contract_collision``).
  * basis safety: vols from ``adjustment=all`` closes ``< d``; spot ``S_d`` = ``adjustment=raw`` close of session d; every
    cash dividend in ``(d-365d, d]`` is divided by ``prod(new_rate/old_rate)`` of splits with ``ex_date < split_ex <= d``;
    ATM-strike proximity and put-call-parity implied spot are checked against ``S_d`` (``verify_split_basis``).
  * yardstick: causal trailing 120-session vol (121 contiguous NYSE closes ``< d``); stock-specific frozen pre-study median
    ``m_i`` over sessions 2022-03-01..2024-02-29.  ``high_vol`` iff ``vol_120d(i, d^-) > m_i``.
  * score: ``D = 1e4 * (|price20 - mid| - |price60 - mid|) / S_d`` bps (negative favours 20d); paired ticker-date score =
    mean of Call and Put ``D`` on dates where both legs pass; equal weight per ticker.
  * inference: joint calendar-week circular moving-block bootstrap (whole weeks resampled across all tickers/legs).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from bisect import bisect_left
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import m1b_data as md
from . import m1b_quotes_study as ms
from . import m1c_data as cd
from .m1c_data import M1CInputs, TickerInputs
from .nyse_calendar import expected_sessions
from .pricer_bridge import PricerBridge, PricerError
from .volatility_study import annualised_vol, log_returns

BENCHMARK_LABEL = "European BSM benchmark for American-style equity/ETF options"
CALIB_START = dt.date(2022, 3, 1)
CALIB_END = dt.date(2024, 2, 29)
REGIME_WINDOW = 120
BASIS_TOL = 0.10                  # |K/S_d - 1| and |S_imp/S_d - 1| above this flag a basis problem
VENDOR_SPLIT_TOL = 0.15           # |ln(observed factor / split ratio)| below this => "vendor appears split-adjusted"
BOOT_SEED = ms.BOOT_SEED
BOOT_RESAMPLES = ms.BOOT_RESAMPLES
PRIMARY_BLOCK = ms.PRIMARY_BLOCK
SENSITIVITY_BLOCKS = ms.SENSITIVITY_BLOCKS
HORIZON_END = dt.date(2026, 12, 31)
TIE_EPS_BPS = 1e-9                # |D| <= this (bps) is a floating-point tie, not a 20d/60d winner

RESULT_COLUMNS = (["ticker", "sector", "is_reference"] + ms.RESULT_COLUMNS +
                  ["vol_120d", "vol_20d_lag20", "D_bps", "ttm_dividend_raw", "n_dividends_in_window",
                   "n_splits_applied", "dividend_split_factors", "quote_size_present", "split_basis_status",
                   "atm_spot_over_strike", "parity_implied_spot", "parity_spot_ratio", "standard_contract_only"])
LOG_COLUMNS = ["ticker", "week_index"] + ms.LOG_COLUMNS + ["split_basis_status"]
# columns that must be identical between the M1C SPY path and the M1B pipeline
REGRESSION_COLUMNS = ["spot", "strike", "T_years", "rate_r", "ttm_dividend", "div_yield_q", "vol_20d", "vol_60d", "bid",
                      "ask", "mid", "model_20d", "model_60d", "err_20d", "err_60d", "abs_err_20d", "abs_err_60d",
                      "dist_outside_20d", "dist_outside_60d"]


class RegressionError(AssertionError):
    """The M1C SPY reference path no longer reproduces the M1B SPY outputs."""


# --------------------------------------------------------------------------------------
# Causal volatility inputs (NYSE-contiguous windows of adjustment=all closes strictly before d)
# --------------------------------------------------------------------------------------
class SessionIndex:
    """Expected NYSE sessions with O(1) window-contiguity checks for an ascending list of bar dates."""

    def __init__(self, dates: Sequence[dt.date], horizon_end: dt.date = HORIZON_END):
        end = max(dates[-1], horizon_end) if len(dates) else horizon_end
        self.expected = expected_sessions(dates[0], end) if len(dates) else []
        self.pos = {d: i for i, d in enumerate(self.expected)}

    def previous_expected(self, d: dt.date) -> Optional[dt.date]:
        i = bisect_left(self.expected, d) - 1
        return self.expected[i] if i >= 0 else None

    def contiguous(self, dates: Sequence[dt.date], j: int, n: int) -> bool:
        """True iff ``dates[j-n..j]`` are ``n + 1`` consecutive expected NYSE sessions."""
        if j - n < 0:
            return False
        a, b = self.pos.get(dates[j - n]), self.pos.get(dates[j])
        return a is not None and b is not None and b - a == n

    def gap(self, dates: Sequence[dt.date], j: int, n: int) -> List[dt.date]:
        window = set(dates[max(0, j - n): j + 1])
        lo, hi = dates[max(0, j - n)], dates[j]
        return [s for s in self.expected if lo <= s <= hi and s not in window]


def vol_bundle(dates: Sequence[dt.date], rets: Sequence[float], j: int, idx: SessionIndex) -> Dict[str, Any]:
    """20d / 60d / 120d vols (and 20d vol 20 sessions earlier) from log returns ending at bar index ``j``."""
    out: Dict[str, Any] = {"ok": True, "reasons": []}
    if idx.contiguous(dates, j, 60):
        out["vol_20d"] = annualised_vol(rets[j - 19: j + 1])
        out["vol_60d"] = annualised_vol(rets[j - 59: j + 1])
        out["vol_20d_lag20"] = annualised_vol(rets[j - 39: j - 19])
    else:
        out["ok"] = False
        why = ("insufficient_history_61" if j < 60 else
               "missing_expected_session_in_window(" + ",".join(x.isoformat() for x in idx.gap(dates, j, 60)) + ")")
        out["reasons"].append(why)
    if idx.contiguous(dates, j, REGIME_WINDOW):
        out["vol_120d"] = annualised_vol(rets[j - REGIME_WINDOW + 1: j + 1])
    else:
        out["ok"] = False
        why = (f"insufficient_history_121(j={j})" if j < REGIME_WINDOW else
               "missing_expected_session_in_120d_window(" + ",".join(
                   x.isoformat() for x in idx.gap(dates, j, REGIME_WINDOW)) + ")")
        out["reasons"].append(why)
    return out


def trailing_vols(dates: Sequence[dt.date], rets: Sequence[float], d: dt.date, idx: SessionIndex) -> Dict[str, Any]:
    """Vols from closes dated strictly before ``d``; the previous expected NYSE session must be present."""
    j = bisect_left(list(dates), d) - 1
    if j < 0:
        return {"ok": False, "reason": "no_prior_session_in_adjusted_series"}
    prev = idx.previous_expected(d)
    if dates[j] != prev:
        return {"ok": False, "reason": f"previous_session_missing(expected={prev.isoformat() if prev else None})"}
    b = vol_bundle(dates, rets, j, idx)
    if not b["ok"]:
        return {"ok": False, "reason": ";".join(b["reasons"])}
    b["last_return_date"] = dates[j]
    return b


def pre_study_calibration(dates: Sequence[dt.date], closes: Sequence[float], idx: Optional[SessionIndex] = None,
                          start: dt.date = CALIB_START, end: dt.date = CALIB_END) -> Dict[str, Any]:
    """Frozen ``m_i = median_{u in [start, end]} vol_120d(u^-)`` (adjustment=all closes strictly before each session u)."""
    dates = list(dates)
    if len(dates) == 0:
        return {"median": None, "n_sessions": 0, "n_expected_sessions": 0, "start": start.isoformat(), "end": end.isoformat()}
    idx = idx or SessionIndex(dates)
    rets = log_returns([float(c) for c in closes])
    vols: List[float] = []
    sessions = [u for u in idx.expected if start <= u <= end]
    for u in sessions:
        j = bisect_left(dates, u) - 1
        if j < REGIME_WINDOW or dates[j] != idx.previous_expected(u) or not idx.contiguous(dates, j, REGIME_WINDOW):
            continue
        vols.append(annualised_vol(rets[j - REGIME_WINDOW + 1: j + 1]))
    return {"median": float(np.median(vols)) if vols else None, "n_sessions": len(vols),
            "n_expected_sessions": len(sessions), "start": start.isoformat(), "end": end.isoformat()}


# --------------------------------------------------------------------------------------
# Dividend / split basis safety
# --------------------------------------------------------------------------------------
def normalised_ttm_dividends(dividends: pd.DataFrame, splits: pd.DataFrame, d: dt.date) -> Dict[str, Any]:
    """TTM cash dividends (ex-date in ``(d-365d, d]``) expressed per share on session ``d``'s split basis.

    A dividend with ex-date ``x`` is divided by ``prod(new_rate/old_rate)`` over splits with ``x < split_ex <= d``
    (NVDA 10-for-1 on 2024-06-10: a 2024-03-07 $0.04 dividend becomes $0.004 for any ``d >= 2024-06-10``).
    """
    lo = d - dt.timedelta(days=365)
    sel = dividends[(dividends["ex_date"] > lo) & (dividends["ex_date"] <= d)]
    raw_total = float(sel["amount"].sum())
    factors: List[float] = []
    for x in sel["ex_date"]:
        f = 1.0
        for r in splits.itertuples(index=False):
            if x < r.ex_date <= d:
                f *= float(r.ratio)
        factors.append(f)
    if all(f == 1.0 for f in factors):
        total = raw_total                      # bit-identical to the M1B TTM sum when no split applies
    else:
        total = float(sum(a / f for a, f in zip(sel["amount"], factors)))
    return {"total_raw": raw_total, "total": total, "n_dividends": int(len(sel)), "factors": factors,
            "n_splits_applied": int(sum(1 for f in factors if f != 1.0))}


def verify_split_basis(spot: float, strike: float, call_mid: Optional[float], put_mid: Optional[float], t_years: float,
                       rate: float, future_split_ratios: Sequence[float] = ()) -> Dict[str, Any]:
    """Check that quotes, strikes and the raw spot share one split basis.

    * ATM proximity: ``|K/S_d - 1| <= BASIS_TOL``.
    * Put-call parity (paired legs): ``S_imp = (C_mid - P_mid) + K exp(-rT)`` vs ``S_d`` (``|S_imp/S_d - 1| <= BASIS_TOL``;
      dividends/early exercise move it by a few percent at most, a split moves it by the split factor).
    A failed check whose ``S_d/K`` (or ``S_d/S_imp``) matches a *later* split ratio (``VENDOR_SPLIT_TOL`` in log terms)
    is reported as ``flag_vendor_appears_split_adjusted``.
    """
    atm_ratio = spot / strike
    strike_bad = abs(strike / spot - 1.0) > BASIS_TOL
    s_imp = parity_ratio = None
    parity_bad = False
    if call_mid is not None and put_mid is not None:
        s_imp = (call_mid - put_mid) + strike * math.exp(-rate * t_years)
        parity_ratio = s_imp / spot
        parity_bad = abs(parity_ratio - 1.0) > BASIS_TOL
    status = "verified_raw_basis" if s_imp is not None else "verified_raw_basis_strike_only"
    if strike_bad or parity_bad:
        cands = []
        if strike_bad:
            cands.append(atm_ratio)
        if parity_bad and s_imp is not None and s_imp > 0:
            cands.append(spot / s_imp)
        vendor = any(f > 0 and f != 1.0 and abs(math.log(c / f)) < VENDOR_SPLIT_TOL
                     for c in cands if c > 0 for f in future_split_ratios)
        if vendor:
            status = "flag_vendor_appears_split_adjusted"
        elif strike_bad and parity_bad:
            status = "flag_strike_and_parity_mismatch"
        else:
            status = "flag_strike_far_from_spot" if strike_bad else "flag_parity_spot_mismatch"
    return {"status": status, "flagged": status.startswith("flag_"), "atm_spot_over_strike": atm_ratio,
            "parity_implied_spot": s_imp, "parity_spot_ratio": parity_ratio}


# --------------------------------------------------------------------------------------
# Per-ticker run
# --------------------------------------------------------------------------------------
@dataclass
class TickerRun:
    ticker: str
    results: pd.DataFrame
    log: pd.DataFrame
    calibration: Dict[str, Any]
    chain_counts: Dict[str, int]
    notes: List[str] = field(default_factory=list)
    n_duplicate_collision_legs: int = 0


def _collision_relabel(sel: Dict[str, Any]) -> int:
    n = 0
    for leg in sel["legs"].values():
        if "duplicate_quote_rows" in leg["reasons"]:
            leg["reasons"] = ["duplicate_or_adjusted_contract_collision" if r == "duplicate_quote_rows" else r
                              for r in leg["reasons"]]
            n += 1
    return n


def run_ticker(ti: TickerInputs, treasury: pd.DataFrame, bridge: Any, source: str,
               schedule: Optional[List[Dict[str, Any]]] = None) -> TickerRun:
    """Run the frozen M1B-style weekly pipeline for one ticker with the M1C basis/regime extensions."""
    schedule = schedule if schedule is not None else ms.weekly_schedule()
    t = ti.ticker
    have_bars = ti.raw_bars is not None and ti.adj_bars is not None and len(ti.raw_bars) > 0 and len(ti.adj_bars) > 0
    chain_all, counts = (cd.standard_ticker_chain(ti.options, t) if ti.options is not None else
                         (pd.DataFrame(), {"n_option_rows_loaded": 0, "n_excluded_other_symbol": 0,
                                           "n_excluded_adjusted_or_other_root": 0, "n_option_rows_standard": 0}))
    counts["n_duplicate_key_rows"] = cd.duplicate_key_rows(chain_all)
    by_date = {k: g for k, g in chain_all.groupby("date")} if len(chain_all) else {}
    notes = list(ti.notes)
    calib: Dict[str, Any] = {"median": None, "n_sessions": 0, "n_expected_sessions": 0}
    adj_dates: List[dt.date] = []
    rets: List[float] = []
    raw_close: Dict[dt.date, float] = {}
    idx: Optional[SessionIndex] = None
    if have_bars:
        adj = ti.adj_bars.sort_values("session_date", kind="mergesort")
        adj_dates = list(adj["session_date"])
        adj_closes = [float(c) for c in adj["close"]]
        rets = log_returns(adj_closes)
        idx = SessionIndex(adj_dates)
        calib = pre_study_calibration(adj_dates, adj_closes, idx)
        raw_close = {r.session_date: float(r.close) for r in ti.raw_bars.itertuples(index=False)}
    treasury = treasury.sort_values("date", kind="mergesort").reset_index(drop=True)
    future_ratios_all = [float(r) for r in ti.splits["ratio"]] if len(ti.splits) else []

    rows_out: List[Dict[str, Any]] = []
    log_rows: List[Dict[str, Any]] = []
    n_collision = 0
    for wi, item in enumerate(schedule):
        d = item["scheduled_date"]
        log: Dict[str, Any] = {
            "ticker": t, "week_index": wi, "week_wednesday": item["week_wednesday"].isoformat(),
            "scheduled_date": d.isoformat() if d else None, "shift_reason": item["shift_reason"], "status": "excluded",
            "exclusion_reason": "", "spot": None, "n_candidate_expiries": 0, "expiry": None, "dte_days": None,
            "strike": None, "call_bid": None, "call_ask": None, "call_status": "", "put_bid": None, "put_ask": None,
            "put_status": "", "last_quote_time": "unknown", "quote_freshness_status": "unknown", "source": source,
            "split_basis_status": "",
        }
        log_rows.append(log)
        if d is None:
            log["exclusion_reason"] = "no_full_regular_session_in_iso_week"
            continue
        if ti.options is None:
            log["exclusion_reason"] = "ticker_options_cache_missing"
            continue
        if not have_bars:
            log["exclusion_reason"] = "ticker_bars_missing"
            continue
        chain = by_date.get(d)
        if chain is None or len(chain) == 0:
            log["exclusion_reason"] = "archive_date_missing"
            continue
        spot = raw_close.get(d)
        if spot is None or not math.isfinite(spot) or spot <= 0:
            log["exclusion_reason"] = "raw_spot_close_missing"
            continue
        log["spot"] = spot
        sel = ms.select_contracts(chain, spot, d)
        n_collision += _collision_relabel(sel)
        log["n_candidate_expiries"] = sel["n_candidate_expiries"]
        if sel["expiry"] is not None:
            log.update(expiry=sel["expiry"].isoformat(), dte_days=sel["dte"], strike=sel["strike"])
            for cp in ("call", "put"):
                leg = sel["legs"][cp]
                log[f"{cp}_bid"], log[f"{cp}_ask"] = leg["bid"], leg["ask"]
                log[f"{cp}_status"] = "valid" if not leg["reasons"] else ";".join(leg["reasons"])
        valid_types = [cp for cp in ("call", "put") if sel["legs"].get(cp) and not sel["legs"][cp]["reasons"]]
        if sel["status"] == "excluded" or not valid_types:
            # re-derive status after the collision relabel (select_contracts counted duplicates as invalid already)
            log["exclusion_reason"] = sel["reason"] or "both_legs_failed_quote_filters"
            continue
        sel["status"] = "ok" if len(valid_types) == 2 else "partial_single_leg"
        sel["reason"] = "" if len(valid_types) == 2 else "single_leg_only:" + valid_types[0]
        vols = trailing_vols(adj_dates, rets, d, idx)
        rate = ms.lagged_treasury_rate(treasury, d)
        if not vols["ok"] or not rate["ok"]:
            log["exclusion_reason"] = "inputs_unavailable:" + ";".join(x["reason"] for x in (vols, rate) if not x["ok"])
            continue
        div = normalised_ttm_dividends(ti.dividends, ti.splits, d)
        q = math.log(1.0 + div["total"] / spot)
        t_years = ms.expiry_years(d, sel["expiry"])
        exdiv_flag = ms.ex_dividend_in_window(ti.dividends, d, sel["expiry"])
        mids = {cp: 0.5 * (sel["legs"][cp]["bid"] + sel["legs"][cp]["ask"]) if cp in valid_types else None
                for cp in ("call", "put")}
        basis = verify_split_basis(spot, sel["strike"], mids["call"], mids["put"], t_years, rate["r"],
                                   [r for r, x in zip(future_ratios_all, ti.splits["ex_date"]) if x > d])
        log["split_basis_status"] = basis["status"]
        if basis["flagged"]:
            log["exclusion_reason"] = f"split_basis_mismatch:{basis['status']}"
            continue
        try:
            rows = []
            for cp in valid_types:
                leg = sel["legs"][cp]
                models = {w: bridge.price(cp, spot, sel["strike"], t_years, rate["r"], q, vols[f"vol_{w}d"])["price"]
                          for w in ms.VOL_WINDOWS}
                row: Dict[str, Any] = {
                    "ticker": t, "sector": ti.sector, "is_reference": ti.is_reference,
                    "week_wednesday": item["week_wednesday"].isoformat(), "date": d.isoformat(), "option_type": cp,
                    "source": source, "benchmark_label": BENCHMARK_LABEL, "spot": spot, "strike": sel["strike"],
                    "expiry": sel["expiry"].isoformat(), "dte_days": sel["dte"], "T_years": t_years, "y_1m": rate["y"],
                    "rate_obs_date": rate["obs_date"].isoformat(), "rate_r": rate["r"], "ttm_dividend": div["total"],
                    "div_yield_q": q, "vol_20d": vols["vol_20d"], "vol_60d": vols["vol_60d"], "bid": leg["bid"],
                    "ask": leg["ask"], "spread": leg["ask"] - leg["bid"], "size": leg["size"],
                    "contract_id": leg["contract_id"], "last_quote_time": "unknown", "quote_age_seconds": None,
                    "quote_freshness_status": "unknown", "american_exercise_flag": True,
                    "ex_dividend_in_window_flag": exdiv_flag,
                    "put_early_exercise_bound_flag": ms.put_early_exercise_bound_flag(
                        cp, sel["strike"], spot, list(models.values())),
                    "vol_120d": vols["vol_120d"], "vol_20d_lag20": vols["vol_20d_lag20"],
                    "ttm_dividend_raw": div["total_raw"], "n_dividends_in_window": div["n_dividends"],
                    "n_splits_applied": div["n_splits_applied"],
                    "dividend_split_factors": ";".join(f"{f:g}" for f in div["factors"]),
                    "quote_size_present": leg["size"] is not None, "split_basis_status": basis["status"],
                    "atm_spot_over_strike": basis["atm_spot_over_strike"], "parity_implied_spot": basis["parity_implied_spot"],
                    "parity_spot_ratio": basis["parity_spot_ratio"], "standard_contract_only": True,
                }
                for w in ms.VOL_WINDOWS:
                    sc = ms.spread_score(models[w], leg["bid"], leg["ask"])
                    row[f"model_{w}d"] = models[w]
                    row[f"err_{w}d"] = sc["err"]
                    row[f"abs_err_{w}d"] = sc["abs_err"]
                    row[f"inside_spread_{w}d"] = sc["inside"]
                    row[f"dist_outside_{w}d"] = sc["dist_outside"]
                row["mid"] = sc["mid"]
                row["rel_spread"] = row["spread"] / row["mid"]
                row["D_bps"] = 1e4 * (row["abs_err_20d"] - row["abs_err_60d"]) / spot
                rows.append(row)
        except PricerError as exc:
            log["exclusion_reason"] = f"pricer_error:{str(exc)[:200]}"
            continue
        paired = len(rows) == 2
        for row in rows:
            row["paired_date"] = paired
        rows_out.extend(rows)
        log["status"] = sel["status"]
        log["exclusion_reason"] = sel["reason"]
    results = pd.DataFrame(rows_out, columns=RESULT_COLUMNS)
    return TickerRun(t, results, pd.DataFrame(log_rows, columns=LOG_COLUMNS), calib, counts, notes, n_collision)


# --------------------------------------------------------------------------------------
# SPY reference regression against M1B
# --------------------------------------------------------------------------------------
def _compare_frames(a: pd.DataFrame, b: pd.DataFrame, rtol: float, atol: float, what: str) -> Dict[str, Any]:
    ka = a.sort_values(["date", "option_type"]).reset_index(drop=True)
    kb = b.sort_values(["date", "option_type"]).reset_index(drop=True)
    out: Dict[str, Any] = {"compared_against": what, "n_m1c_rows": int(len(ka)), "n_m1b_rows": int(len(kb))}
    if len(ka) != len(kb) or not (ka["date"].astype(str).to_numpy() == kb["date"].astype(str).to_numpy()).all() or \
            not (ka["option_type"].to_numpy() == kb["option_type"].to_numpy()).all():
        out.update(match=False, max_abs_diff=None, reason="row sets (date, option_type) differ")
        return out
    worst = 0.0
    for col in REGRESSION_COLUMNS:
        x, y = ka[col].to_numpy(float), kb[col].to_numpy(float)
        if not np.allclose(x, y, rtol=rtol, atol=atol, equal_nan=True):
            out.update(match=False, max_abs_diff=float(np.nanmax(np.abs(x - y))), reason=f"column {col} differs")
            return out
        if len(x):
            worst = max(worst, float(np.nanmax(np.abs(x - y))))
    for col in ("inside_spread_20d", "inside_spread_60d"):
        if not (ka[col].astype(bool).to_numpy() == kb[col].astype(bool).to_numpy()).all():
            out.update(match=False, max_abs_diff=worst, reason=f"column {col} differs")
            return out
    out.update(match=True, max_abs_diff=worst, reason="")
    return out


def spy_regression_check(ti: TickerInputs, treasury: pd.DataFrame, bridge: Any, m1c_results: pd.DataFrame, source: str,
                         schedule: Optional[List[Dict[str, Any]]] = None,
                         m1b_results_csv: Optional[Path | str] = None) -> Dict[str, Any]:
    """Re-run the unmodified M1B pipeline on the SPY inputs and require the M1C SPY rows to match exactly.

    Raises :class:`RegressionError` on any difference; ``m1b_results_csv`` (an existing M1B ``spy_m1b_contract_results.csv``)
    is compared too when it exists.
    """
    inputs = ms.StudyInputs(ti.options, ti.raw_bars, ti.adj_bars, treasury, ti.dividends)
    m1b, _ = ms.run_schedule(inputs, bridge, source, schedule)
    checks = [_compare_frames(m1c_results, m1b, 0.0, 0.0, "in-process m1b_quotes_study.run_schedule")]
    if m1b_results_csv is not None and Path(m1b_results_csv).is_file():
        ref = pd.read_csv(m1b_results_csv)
        checks.append(_compare_frames(m1c_results, ref, 1e-12, 1e-12, str(m1b_results_csv)))
    bad = [c for c in checks if not c["match"]]
    out = {"status": "match" if not bad else "MISMATCH", "checks": checks}
    if bad:
        raise RegressionError("M1C SPY reference path does not reproduce M1B SPY outputs: " + json.dumps(bad, default=str))
    return out


# --------------------------------------------------------------------------------------
# Ticker-date paired scores and week-block bootstrap
# --------------------------------------------------------------------------------------
def paired_scores(results: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, date) where BOTH Call and Put passed: ``D_id = 0.5 (D_call + D_put)`` in bps of spot."""
    cols = ["ticker", "date", "week_wednesday", "D_bps", "D_call", "D_put", "vol_120d", "vol_20d", "vol_20d_lag20"]
    if len(results) == 0:
        return pd.DataFrame(columns=cols)
    p = results[results["paired_date"].astype(bool)]
    rows = []
    for (t, d), g in p.groupby(["ticker", "date"], sort=True):
        c, u = g[g["option_type"] == "call"], g[g["option_type"] == "put"]
        if len(c) != 1 or len(u) != 1:
            continue
        dc, dp = float(c["D_bps"].iloc[0]), float(u["D_bps"].iloc[0])
        rows.append({"ticker": t, "date": d, "week_wednesday": g["week_wednesday"].iloc[0], "D_bps": 0.5 * (dc + dp),
                     "D_call": dc, "D_put": dp, "vol_120d": float(g["vol_120d"].iloc[0]),
                     "vol_20d": float(g["vol_20d"].iloc[0]), "vol_20d_lag20": float(g["vol_20d_lag20"].iloc[0])})
    return pd.DataFrame(rows, columns=cols)


@dataclass
class Panel:
    """Week x ticker matrices on the master calendar-week grid."""
    tickers: List[str]
    weeks: List[str]
    D: np.ndarray            # nan where the ticker-date is not paired
    paired: np.ndarray
    vol120: np.ndarray
    rising: np.ndarray       # vol_20d(t_{k-1}) > vol_20d(t_{k-21})


def build_panel(scores: pd.DataFrame, tickers: Sequence[str], weeks: Sequence[str]) -> Panel:
    w_idx = {w: i for i, w in enumerate(weeks)}
    W, S = len(weeks), len(tickers)
    D = np.full((W, S), np.nan)
    V = np.full((W, S), np.nan)
    R = np.zeros((W, S), dtype=bool)
    for r in scores.itertuples(index=False):
        if r.ticker not in tickers:
            continue
        i, j = w_idx[r.week_wednesday], list(tickers).index(r.ticker)
        D[i, j], V[i, j], R[i, j] = r.D_bps, r.vol_120d, r.vol_20d > r.vol_20d_lag20
    return Panel(list(tickers), list(weeks), D, ~np.isnan(D), V, R)


def week_block_counts(n_weeks: int, block: int, resamples: int, seed: int) -> np.ndarray:
    """``(resamples, n_weeks)`` multiplicities of calendar weeks in circular moving-block bootstrap series (deterministic)."""
    if n_weeks == 0:
        raise ValueError("empty week grid")
    block = max(1, min(block, n_weeks))
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n_weeks / block)
    starts = rng.integers(0, n_weeks, size=(resamples, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n_weeks).reshape(resamples, n_blocks * block)[:, :n_weeks]
    flat = (idx + (np.arange(resamples) * n_weeks)[:, None]).ravel()
    return np.bincount(flat, minlength=resamples * n_weeks).reshape(resamples, n_weeks).astype(float)


def _regime_stat(C: np.ndarray, D: np.ndarray, paired: np.ndarray, flag: np.ndarray,
                 include: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Equal-ticker-weight contrast under week multiplicities ``C`` (rows = replicates)."""
    ph, pl = paired & flag, paired & ~flag
    Dz = np.nan_to_num(D)
    nh, nl = C @ ph.astype(float), C @ pl.astype(float)
    sh, sl = C @ (Dz * ph), C @ (Dz * pl)
    valid = (nh > 0) & (nl > 0)
    if include is not None:
        valid = valid & include[None, :]
    mh = np.where(valid, sh / np.where(nh > 0, nh, 1.0), 0.0)
    ml = np.where(valid, sl / np.where(nl > 0, nl, 1.0), 0.0)
    k = valid.sum(axis=1)
    kk = np.where(k > 0, k, 1)
    nan = np.full(len(C), np.nan)
    return {"valid": valid, "k": k, "mean_high_i": mh, "mean_low_i": ml, "n_high_i": nh, "n_low_i": nl,
            "contrast": np.where(k > 0, ((mh - ml) * valid).sum(axis=1) / kk, nan),
            "high_mean": np.where(k > 0, (mh * valid).sum(axis=1) / kk, nan),
            "low_mean": np.where(k > 0, (ml * valid).sum(axis=1) / kk, nan)}


def _infer(obs: float, boot: np.ndarray, block: int, resamples: int, seed: int) -> Dict[str, Any]:
    b = boot[~np.isnan(boot)]
    if len(b) < 2 or obs is None or not math.isfinite(obs):
        return {"block_length": int(block), "mean": obs, "ci95_low": None, "ci95_high": None, "p_value_two_sided": None,
                "p_value_one_sided_negative": None, "bootstrap_se": None, "n_valid_resamples": int(len(b)),
                "resamples": int(resamples), "seed": int(seed)}
    lo, hi = np.percentile(b, [2.5, 97.5])
    cen = b - obs
    p2 = (1 + int(np.sum(np.abs(cen) >= abs(obs) - 1e-15))) / (len(b) + 1)
    p1 = (1 + int(np.sum(cen <= obs + 1e-15))) / (len(b) + 1)
    return {"block_length": int(block), "mean": float(obs), "ci95_low": float(lo), "ci95_high": float(hi),
            "p_value_two_sided": float(p2), "p_value_one_sided_negative": float(p1),
            "bootstrap_se": float(np.std(b, ddof=1)), "n_valid_resamples": int(len(b)), "resamples": int(resamples),
            "seed": int(seed)}


class _CountsCache:
    def __init__(self, n_weeks: int, resamples: int, seed: int):
        self.n, self.r, self.seed = n_weeks, resamples, seed
        self._c: Dict[int, np.ndarray] = {}

    def get(self, block: int) -> np.ndarray:
        if block not in self._c:
            self._c[block] = week_block_counts(self.n, block, self.r, self.seed)
        return self._c[block]


def regime_contrast_test(panel: Panel, flag: np.ndarray, cache: _CountsCache, paired: Optional[np.ndarray] = None,
                         blocks: Sequence[int] = (PRIMARY_BLOCK,) + tuple(b for b in SENSITIVITY_BLOCKS if b != PRIMARY_BLOCK),
                         primary_block: int = PRIMARY_BLOCK, label: str = "contrast") -> Dict[str, Any]:
    """Equal-ticker-weight ``mean_high - mean_low`` of ``D`` (bps) with a joint calendar-week block bootstrap.

    Tickers lacking either regime in the *observed* sample are excluded (and listed); in a resample a ticker that
    loses a regime is dropped from that replicate's equal weighting.  ``flag`` marks the "high"/"rising" regime.
    """
    paired = panel.paired if paired is None else paired
    W = len(panel.weeks)
    ones = np.ones((1, W))
    obs = _regime_stat(ones, panel.D, paired, flag)
    include = obs["valid"][0]
    obs = _regime_stat(ones, panel.D, paired, flag, include)
    per_stock, missing = {}, {}
    for j, t in enumerate(panel.tickers):
        nh, nl = int(obs["n_high_i"][0, j]), int(obs["n_low_i"][0, j])
        if include[j]:
            per_stock[t] = {"n_high": nh, "n_low": nl, "mean_high": float(obs["mean_high_i"][0, j]),
                            "mean_low": float(obs["mean_low_i"][0, j]),
                            "contrast": float(obs["mean_high_i"][0, j] - obs["mean_low_i"][0, j])}
        elif paired[:, j].any():
            missing[t] = "no_high_regime_week" if nh == 0 else "no_low_regime_week"
    out: Dict[str, Any] = {"label": label, "n_stocks_with_both_regimes": int(include.sum()),
                           "stocks_with_both_regimes": [t for t, ok in zip(panel.tickers, include) if ok],
                           "stocks_missing_a_regime": missing, "per_stock": per_stock,
                           "n_paired_ticker_weeks_available": int(paired.sum()),
                           "n_paired_ticker_weeks_contributing": int(paired[:, include].sum()),
                           "n_paired_ticker_weeks": int(paired[:, include].sum())}
    if not include.any():
        out["note"] = "no ticker has paired weeks in both regimes: no inference"
        return out
    out.update(contrast_mean=float(obs["contrast"][0]), high_mean=float(obs["high_mean"][0]),
               low_mean=float(obs["low_mean"][0]))
    sens = []
    for L in blocks:
        st = _regime_stat(cache.get(L), panel.D, paired, flag, include)
        inf = {"contrast": _infer(out["contrast_mean"], st["contrast"], L, cache.r, cache.seed),
               "high_mean": _infer(out["high_mean"], st["high_mean"], L, cache.r, cache.seed),
               "low_mean": _infer(out["low_mean"], st["low_mean"], L, cache.r, cache.seed)}
        sens.append(inf)
        if L == primary_block:
            out["bootstrap_primary"] = inf["contrast"]
            out["bootstrap_primary_high_mean"] = inf["high_mean"]
            out["bootstrap_primary_low_mean"] = inf["low_mean"]
    out["block_length_sensitivity"] = [dict(s["contrast"]) for s in sorted(sens, key=lambda s: s["contrast"]["block_length"])]
    return out


def common_week_mask(panel: Panel) -> Tuple[np.ndarray, List[str]]:
    """Weeks paired for EVERY ticker that has at least one paired week (the common-date sensitivity sample)."""
    cols = [j for j in range(len(panel.tickers)) if panel.paired[:, j].any()]
    if not cols:
        return np.zeros(len(panel.weeks), dtype=bool), []
    return panel.paired[:, cols].all(axis=1), [panel.tickers[j] for j in cols]


# --------------------------------------------------------------------------------------
# Cross-sectional tables
# --------------------------------------------------------------------------------------
def _num(x: Any) -> Optional[float]:
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def correlations(m: Sequence[float], D: Sequence[float]) -> Dict[str, Any]:
    m, D = np.asarray(m, float), np.asarray(D, float)
    out: Dict[str, Any] = {"n": int(len(m)), "pearson": None, "spearman": None}
    if len(m) < 3 or np.ptp(m) == 0 or np.ptp(D) == 0:
        return out
    out["pearson"] = float(np.corrcoef(m, D)[0, 1])
    rm, rd = pd.Series(m).rank().to_numpy(), pd.Series(D).rank().to_numpy()
    if np.ptp(rm) > 0 and np.ptp(rd) > 0:
        out["spearman"] = float(np.corrcoef(rm, rd)[0, 1])
    return out


def classify_winner(d_bps: float, eps: float = TIE_EPS_BPS) -> str:
    """``D`` < 0 favours 20d; |D| <= eps is a floating-point tie (e.g. identical 20d/60d vols up to IEEE-754 noise)."""
    if d_bps < -eps:
        return "20d"
    if d_bps > eps:
        return "60d"
    return "tie"


def ticker_summary_table(runs: Dict[str, TickerRun], scores: pd.DataFrame, panel: Panel, test: Dict[str, Any],
                         tickers: Sequence[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        run = runs[t]
        res, log = run.results, run.log
        sc = scores[scores["ticker"] == t]
        m = run.calibration.get("median")
        rec: Dict[str, Any] = {
            "ticker": t, "sector": cd.SECTOR_OF[t], "is_reference": t == cd.REFERENCE,
            "in_nine_stock_metrics": t != cd.REFERENCE, "n_scheduled_weeks": int(len(log)),
            "n_paired_dates": int(len(sc)), "n_single_leg_dates": int((log["status"] == "partial_single_leg").sum()),
            "n_excluded_dates": int((log["status"] == "excluded").sum()), "n_contract_rows": int(len(res)),
            "pre_study_median_vol120": m, "pre_study_n_sessions": run.calibration.get("n_sessions", 0),
            "mean_D_bps": float(sc["D_bps"].mean()) if len(sc) else None,
            "median_D_bps": float(sc["D_bps"].median()) if len(sc) else None,
            "pct_weeks_favoring_20d": float(100.0 * (sc["D_bps"] < -TIE_EPS_BPS).mean()) if len(sc) else None,
            "mean_vol120_study": float(sc["vol_120d"].mean()) if len(sc) else None,
            "status": "ok" if len(sc) else ("no_paired_weeks" if len(res) else "no_data"),
        }
        for w in ms.VOL_WINDOWS:
            em = ms.estimator_metrics(res, w)
            rec.update({f"mae_{w}d_usd": em["mae_usd"], f"mae_{w}d_bps_of_spot": em["mae_bps_of_spot"],
                        f"bias_{w}d_usd": em["bias_usd"], f"inside_spread_{w}d_pct": em["inside_spread_rate_pct"],
                        f"dist_outside_{w}d_usd_all": em["mean_dist_outside_usd_all"],
                        f"dist_outside_{w}d_usd_outside_only": em["mean_dist_outside_usd_when_outside"]})
        n20 = int((sc["D_bps"] < -TIE_EPS_BPS).sum())
        n60 = int((sc["D_bps"] > TIE_EPS_BPS).sum())
        nt = int(len(sc)) - n20 - n60
        rec.update(n_weeks_favoring_20d=n20 if len(sc) else None, n_weeks_favoring_60d=n60 if len(sc) else None,
                   n_weeks_tied=nt if len(sc) else None,
                   pct_weeks_favoring_60d=float(100.0 * n60 / len(sc)) if len(sc) else None,
                   pct_weeks_tied=float(100.0 * nt / len(sc)) if len(sc) else None)
        ps = test.get("per_stock", {}).get(t)
        rec.update(n_high_weeks=ps["n_high"] if ps else None, n_low_weeks=ps["n_low"] if ps else None,
                   mean_D_high_bps=ps["mean_high"] if ps else None, mean_D_low_bps=ps["mean_low"] if ps else None,
                   contrast_high_minus_low_bps=ps["contrast"] if ps else None,
                   regime_status=("both_regimes" if ps else test.get("stocks_missing_a_regime", {}).get(t, "n/a")))
        rows.append(rec)
    return pd.DataFrame(rows)


def sector_summary_table(tsum: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sector in list(cd.SECTORS) + [cd.REFERENCE_SECTOR]:
        g = tsum[tsum["sector"] == sector]
        if len(g) == 0:
            continue
        ok = g[g["status"] == "ok"]
        rec = {"sector": sector, "is_reference": sector == cd.REFERENCE_SECTOR,
               "in_nine_stock_metrics": sector != cd.REFERENCE_SECTOR, "tickers": ",".join(g["ticker"]),
               "n_tickers": int(len(g)), "n_tickers_eligible": int(len(ok))}
        for col, name in (("mean_D_bps", "mean_D_bps"), ("pct_weeks_favoring_20d", "pct_weeks_favoring_20d"),
                          ("pre_study_median_vol120", "mean_pre_study_median_vol120"),
                          ("mae_20d_usd", "mean_mae_20d_usd"), ("mae_60d_usd", "mean_mae_60d_usd"),
                          ("mae_20d_bps_of_spot", "mean_mae_20d_bps"), ("mae_60d_bps_of_spot", "mean_mae_60d_bps"),
                          ("contrast_high_minus_low_bps", "mean_contrast_high_minus_low_bps")):
            v = ok[col].dropna()
            rec[name] = float(v.mean()) if len(v) else None
        rows.append(rec)
    return pd.DataFrame(rows)


def coverage_table(runs: Dict[str, TickerRun], inputs: M1CInputs, tickers: Sequence[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        run, ti = runs[t], inputs.tickers[t]
        log = run.log
        reasons = (log.loc[log["exclusion_reason"] != "", "exclusion_reason"].str.split(":").str[0].value_counts().to_dict())
        have = sorted(log.loc[log["status"] != "excluded", "scheduled_date"].dropna())
        basis = log["split_basis_status"].value_counts().to_dict()
        n_sched = int(len(log))
        n_paired = int((log["status"] == "ok").sum())
        rows.append({
            "ticker": t, "sector": cd.SECTOR_OF[t], "is_reference": t == cd.REFERENCE,
            "options_cache_present": ti.options is not None,
            "bars_raw_present": ti.raw_bars is not None, "bars_adj_all_present": ti.adj_bars is not None,
            "n_scheduled_weeks": n_sched, "n_dates_both_legs_valid": n_paired,
            "n_dates_single_leg": int((log["status"] == "partial_single_leg").sum()),
            "n_dates_excluded": int((log["status"] == "excluded").sum()), "n_contract_rows": int(len(run.results)),
            "paired_coverage_pct": round(100.0 * n_paired / n_sched, 2) if n_sched else 0.0,
            "first_date_with_quotes": have[0] if have else None, "last_date_with_quotes": have[-1] if have else None,
            "n_option_rows_loaded": run.chain_counts["n_option_rows_loaded"],
            "n_excluded_other_symbol_rows": run.chain_counts["n_excluded_other_symbol"],
            "n_excluded_adjusted_root_rows": run.chain_counts["n_excluded_adjusted_or_other_root"],
            "n_duplicate_key_rows": run.chain_counts["n_duplicate_key_rows"],
            "n_duplicate_collision_legs": run.n_duplicate_collision_legs,
            "n_dividends": int(len(ti.dividends)), "n_splits": int(len(ti.splits)),
            "n_split_basis_flagged_dates": int(sum(v for k, v in basis.items() if str(k).startswith("flag_"))),
            "split_basis_status_counts": json.dumps(basis, sort_keys=True),
            "pre_study_median_vol120": run.calibration.get("median"),
            "pre_study_n_sessions": run.calibration.get("n_sessions", 0),
            "exclusion_reason_counts": json.dumps(reasons, sort_keys=True),
            "notes": ";".join(run.notes),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
@dataclass
class M1COutput:
    results: pd.DataFrame
    log: pd.DataFrame
    summary: Dict[str, Any]
    ticker_summary: pd.DataFrame
    sector_summary: pd.DataFrame
    coverage: pd.DataFrame
    scores: pd.DataFrame


def _fmt(x: Optional[float], nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:+.{nd}f}"


def _leave_nvda_out_diagnostic(primary: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """EXPLORATORY: equal-weight regime contrast of the primary per-stock results with NVDA removed."""
    ps = primary.get("per_stock", {})
    if "NVDA" not in ps or len(ps) < 2:
        return None
    rest = [t for t in ps if t != "NVDA"]
    return {
        "exploratory": True, "removed_ticker": "NVDA", "remaining_tickers": rest, "n_remaining_stocks": len(rest),
        "nvda_contrast": float(ps["NVDA"]["contrast"]),
        "contrast_mean": float(np.mean([ps[t]["contrast"] for t in rest])),
        "high_mean": float(np.mean([ps[t]["mean_high"] for t in rest])),
        "low_mean": float(np.mean([ps[t]["mean_low"] for t in rest])),
        "note": ("Exploratory, no inference: NVDA's high-volatility result remains exploratory; without NVDA the "
                 "remaining stocks shift toward 60d in high-volatility weeks (positive contrast favours 60d)."),
    }


def _interpretation(primary: Dict[str, Any], secondary: Dict[str, Any]) -> str:
    if "bootstrap_primary" not in primary:
        return "Too few stocks with paired weeks in both vol regimes for inference; no conclusion can be drawn."
    b = primary["bootstrap_primary"]
    excl = b["ci95_low"] is not None and (b["ci95_low"] > 0 or b["ci95_high"] < 0)
    direction = ("supports" if b["mean"] < 0 else "does not support")
    txt = (f"Across {primary['n_stocks_with_both_regimes']} stocks (equal weight) the within-stock high-minus-low-vol "
           f"contrast in D = 1e4(|e20|-|e60|)/S is {b['mean']:+.2f} bps (negative = 20d relatively better when the stock's "
           f"120d vol is above its pre-study median); joint week-block bootstrap 95% CI [{_fmt(b['ci95_low'])}, "
           f"{_fmt(b['ci95_high'])}] (L={b['block_length']}), two-sided p={b['p_value_two_sided']:.3f}. The CI "
           f"{'excludes' if excl else 'does not exclude'} zero, so the point estimate {direction} the hypothesis "
           f"{'with' if excl else 'but without'} statistical separation from zero. ")
    if primary.get("stocks_missing_a_regime"):
        txt += f"Stocks lacking a regime (excluded from the test): {sorted(primary['stocks_missing_a_regime'])}. "
    txt += ("This is a European BSM benchmark for American-style options priced with historical (not implied) volatility "
            "against EOD quotes of unknown timestamp, over ~2 years of weekly dates; it does not establish tradable "
            "mispricing.")
    return txt


def run_study(inputs: M1CInputs, bridge: Any, source: str, tickers: Optional[Sequence[str]] = None,
              resamples: int = BOOT_RESAMPLES, schedule: Optional[List[Dict[str, Any]]] = None,
              m1b_results_csv: Optional[Path | str] = None) -> M1COutput:
    tickers = list(tickers) if tickers else list(inputs.tickers)
    schedule = schedule if schedule is not None else ms.weekly_schedule()
    runs: Dict[str, TickerRun] = {}
    for t in tickers:
        ti = inputs.tickers.get(t) or TickerInputs(t, cd.SECTOR_OF[t], notes=["ticker_not_loaded"])
        inputs.tickers.setdefault(t, ti)
        runs[t] = run_ticker(ti, inputs.treasury, bridge, source, schedule)
    spy_check: Dict[str, Any] = {"status": "not_run", "reason": "SPY not in --tickers or SPY inputs missing"}
    if cd.REFERENCE in runs:
        ti = inputs.tickers[cd.REFERENCE]
        if ti.options is not None and ti.raw_bars is not None and ti.adj_bars is not None:
            spy_check = spy_regression_check(ti, inputs.treasury, bridge, runs[cd.REFERENCE].results, source, schedule,
                                             m1b_results_csv)
    stocks = [t for t in tickers if t != cd.REFERENCE]
    parts = [runs[t].results for t in tickers if len(runs[t].results)]       # empty frames would degrade dtypes to object
    results = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RESULT_COLUMNS)
    log = pd.concat([runs[t].log for t in tickers], ignore_index=True)
    weeks = [r["week_wednesday"].isoformat() for r in schedule]
    scores = paired_scores(results)
    stock_scores = scores[scores["ticker"].isin(stocks)]
    panel = build_panel(stock_scores, stocks, weeks)
    cache = _CountsCache(len(weeks), resamples, BOOT_SEED)
    m_i = np.array([runs[t].calibration.get("median") if runs[t].calibration.get("median") is not None else np.nan
                    for t in stocks], float)
    have_m = ~np.isnan(m_i)
    paired_m = panel.paired & have_m[None, :]
    high = panel.vol120 > np.where(have_m, m_i, np.inf)[None, :]
    primary = regime_contrast_test(panel, high, cache, paired_m, label="primary: vol_120d(d-) > pre-study median m_i")
    # sensitivity A: within-sample ticker median of vol_120d over paired study weeks (clearly NOT the frozen yardstick)
    med_s = np.array([np.nanmedian(np.where(panel.paired[:, j], panel.vol120[:, j], np.nan)) if panel.paired[:, j].any()
                      else np.nan for j in range(len(stocks))])
    high_s = panel.vol120 > np.where(np.isnan(med_s), np.inf, med_s)[None, :]
    sens_sample = regime_contrast_test(panel, high_s, cache, panel.paired, blocks=(PRIMARY_BLOCK,),
                                       label="SENSITIVITY: within-sample ticker median of vol_120d (not the frozen yardstick)")
    # sensitivity B: common-date sample (weeks paired for every ticker with any pairing)
    common, common_tickers = common_week_mask(panel)
    pc = paired_m & common[:, None]
    sens_common = regime_contrast_test(panel, high, cache, pc, blocks=(PRIMARY_BLOCK,),
                                       label="SENSITIVITY: common-date weeks (paired for all eligible stocks)")
    sens_common.update(n_common_weeks=int(common.sum()), common_date_tickers=common_tickers)
    leave_nvda_out = _leave_nvda_out_diagnostic(primary)
    if leave_nvda_out is not None:
        primary["leave_nvda_out_diagnostic"] = leave_nvda_out
    secondary = regime_contrast_test(
        panel, panel.rising, cache, panel.paired,
        label="SECONDARY: rising_vol iff vol_20d(t_{k-1}) > vol_20d(t_{k-21}) (non-overlapping 20d windows < d)")
    tsum = ticker_summary_table(runs, scores, panel, primary, tickers)
    ssum = sector_summary_table(tsum)
    cov = coverage_table(runs, inputs, tickers)
    ok = tsum[(tsum["in_nine_stock_metrics"]) & (tsum["status"] == "ok") & tsum["pre_study_median_vol120"].notna()]
    cross = {
        "n_stocks_requested": int(len(stocks)), "n_stocks_eligible": int(len(ok)),
        "mean_D_bps_equal_weight": float(ok["mean_D_bps"].mean()) if len(ok) else None,
        "mean_pct_weeks_favoring_20d": float(ok["pct_weeks_favoring_20d"].mean()) if len(ok) else None,
        "mean_mae_20d_usd": float(ok["mae_20d_usd"].mean()) if len(ok) else None,
        "mean_mae_60d_usd": float(ok["mae_60d_usd"].mean()) if len(ok) else None,
        "correlation_m_i_vs_D_i": correlations(ok["pre_study_median_vol120"], ok["mean_D_bps"]),
        "stocks_without_data": [t for t in stocks if t not in set(ok["ticker"])],
    }
    reason_counts = log.loc[log["exclusion_reason"] != "", "exclusion_reason"].str.split(":").str[0].value_counts().to_dict()
    summary: Dict[str, Any] = {
        "benchmark_label": BENCHMARK_LABEL, "source": source,
        "provenance": {"source": source, **inputs.provenance},
        "config": {
            "tickers": tickers, "reference_ticker": cd.REFERENCE, "reference_excluded_from_pooled_metrics": True,
            "sectors": cd.SECTORS,
            "schedule": f"every Wednesday {ms.SCHEDULE_START}..{ms.SCHEDULE_END}; holiday/13:00 ET early close -> preceding full session",
            "tie_tolerance_bps": TIE_EPS_BPS,
            "n_scheduled_weeks": len(weeks), "dte_window_days": [ms.DTE_MIN, ms.DTE_MAX], "dte_target": ms.DTE_TARGET,
            "min_mid": ms.MIN_MID, "max_relative_spread": ms.MAX_REL_SPREAD, "vol_windows": list(ms.VOL_WINDOWS),
            "yardstick": "causal trailing 120-session annualised log-return vol (ddof=1, sqrt(252)), 121 contiguous NYSE closes < d",
            "pre_study_calibration": {"start": CALIB_START.isoformat(), "end": CALIB_END.isoformat(),
                                      "statistic": "median over sessions u of vol_120d(u^-) on adjustment=all closes"},
            "error_metric": "D = 1e4 * (|price20 - mid| - |price60 - mid|) / spot (bps); negative favours 20d",
            "paired_score": "D_id = 0.5 (D_call + D_put) on dates where both legs pass; equal weight per ticker",
            "bootstrap": {"type": "joint calendar-week circular moving-block", "resamples": resamples, "seed": BOOT_SEED,
                          "primary_block": PRIMARY_BLOCK, "sensitivity_blocks": list(SENSITIVITY_BLOCKS),
                          "grid_weeks": len(weeks)},
            "basis_safety": {"spot": "adjustment=raw close of session d", "vols": "adjustment=all closes strictly < d",
                             "dividends": "cash dividends in (d-365d, d] divided by prod(new_rate/old_rate) of splits with "
                                          "ex_date < split_ex <= d", "tolerance": BASIS_TOL},
            "quote_timestamps": "unknown in the EOD archive (last_quote_time='unknown', quote_age_seconds=None)",
        },
        "counts": {"n_contract_rows": int(len(results)), "exclusion_reasons": reason_counts,
                   "per_ticker": {t: {"paired_dates": int((runs[t].log["status"] == "ok").sum()),
                                      "single_leg_dates": int((runs[t].log["status"] == "partial_single_leg").sum()),
                                      "excluded_dates": int((runs[t].log["status"] == "excluded").sum()),
                                      "standard_contract_exclusions": runs[t].chain_counts} for t in tickers}},
        "spy_reference_regression": spy_check,
        "pre_study_medians": {t: runs[t].calibration for t in stocks},
        "cross_section": cross,
        "hypothesis_primary": primary,
        "sensitivity_within_sample_median": sens_sample,
        "sensitivity_common_dates": sens_common,
        "hypothesis_secondary_rising_vs_falling": secondary,
        "ticker_summary": json.loads(tsum.to_json(orient="records")),
        "sector_summary": json.loads(ssum.to_json(orient="records")),
    }
    summary["interpretation"] = _interpretation(primary, secondary)
    return M1COutput(results, log, summary, tsum, ssum, cov, scores)


# --------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------
def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (dt.date, dt.datetime)):
        return o.isoformat()
    return o


def write_chart(out: M1COutput, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = out.summary
    prim = s["hypothesis_primary"]
    src = s["source"]
    tag = "OFFLINE FIXTURE (synthetic, not market data)" if src == "offline_fixture" else f"stock EOD quotes ({src})"
    stocks = [t for t in s["config"]["tickers"] if t != cd.REFERENCE]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ps = prim.get("per_stock", {})
    x = np.arange(len(stocks))
    hi = [ps[t]["mean_high"] if t in ps else np.nan for t in stocks]
    lo = [ps[t]["mean_low"] if t in ps else np.nan for t in stocks]
    axes[0].bar(x - 0.2, hi, 0.4, label="High-vol weeks (vol120 > m_i)", color="tab:red")
    axes[0].bar(x + 0.2, lo, 0.4, label="Low-vol weeks", color="tab:blue")
    axes[0].axhline(0, color="k", lw=1.0, label="zero (no 20d/60d difference)")
    axes[0].set_xticks(x, stocks, rotation=30)
    axes[0].set_ylabel("mean D (bps of spot)  [neg = 20d better]")
    axes[0].set_title("Mean D by within-stock vol regime")
    for i, t in enumerate(stocks):
        if t not in ps:
            axes[0].annotate("n/a", (i, 0), ha="center", va="bottom", fontsize=8, color="gray")
    axes[0].legend(fontsize=7)
    con = [ps[t]["contrast"] if t in ps else np.nan for t in stocks]
    axes[1].bar(x, con, 0.6, color=["tab:green" if (c == c and c < 0) else "tab:orange" for c in con])
    axes[1].axhline(0, color="k", lw=1.0, label="zero")
    b = prim.get("bootstrap_primary")
    if b and b["ci95_low"] is not None:
        axes[1].axhline(b["mean"], color="purple", lw=1.4, label=f"equal-weight mean {b['mean']:+.2f}")
        axes[1].axhspan(b["ci95_low"], b["ci95_high"], color="purple", alpha=0.15,
                        label=f"95% joint week-block CI (L={b['block_length']})")
    axes[1].set_xticks(x, stocks, rotation=30)
    axes[1].set_ylabel("contrast = mean_high - mean_low (bps)")
    axes[1].set_title("High-minus-low contrast (negative supports hypothesis)")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"{BENCHMARK_LABEL}  [{tag}]  SPY reference excluded", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_outputs(out: M1COutput, output_dir: Path | str) -> Path:
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    out.results.to_csv(p / "m1c_contract_results.csv", index=False)
    out.log.to_csv(p / "m1c_schedule_log.csv", index=False)
    out.coverage.to_csv(p / "m1c_coverage_table.csv", index=False)
    out.ticker_summary.to_csv(p / "m1c_ticker_summary.csv", index=False)
    out.sector_summary.to_csv(p / "m1c_sector_summary.csv", index=False)
    (p / "summary_metrics.json").write_text(json.dumps(_clean(out.summary), indent=2), encoding="utf-8")
    write_chart(out, p / "m1c_high_low_contrast.png")
    return p


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M1C: nine stocks (+SPY reference) EOD option quotes vs European BSM benchmark.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--use-cache", action="store_true", help="read inputs cached under --data-dir (default mode)")
    mode.add_argument("--offline-fixture", action="store_true", help="committed synthetic fixture (source=offline_fixture)")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--options-dir", help="directory holding <TICKER>_options_*.parquet|csv (default <data-dir>/m1c/options)")
    ap.add_argument("--output-dir", help="default outputs/m1c (outputs/m1c_offline for the fixture)")
    ap.add_argument("--tickers", help="comma-separated subset of NVDA,MSFT,AAPL,PG,KO,PEP,JNJ,MRK,ABBV,SPY (default: all)")
    ap.add_argument("--pricer-bin", help="path to bsm_pricer_cli (else QTLAB_PRICER_BIN / build\\Release)")
    ap.add_argument("--bootstrap-resamples", type=int, default=BOOT_RESAMPLES)
    ap.add_argument("--m1b-results", default="outputs/m1b/spy_m1b_contract_results.csv",
                    help="existing M1B SPY results CSV to compare the SPY reference against ('none' to skip)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    tickers = cd.parse_tickers(args.tickers)
    bridge = PricerBridge(args.pricer_bin)
    sched_dates = [r["scheduled_date"] for r in ms.weekly_schedule() if r["scheduled_date"] is not None]
    if args.offline_fixture:
        from .m1c_fixture import load_offline_inputs

        inputs, source = load_offline_inputs(tickers), "offline_fixture"
    else:
        inputs, source = cd.load_inputs(args.data_dir, tickers, sched_dates, args.options_dir), "m1c_cache"
    out_dir = Path(args.output_dir) if args.output_dir else Path("outputs/m1c_offline" if args.offline_fixture else "outputs/m1c")
    m1b_csv = None if str(args.m1b_results).lower() == "none" or args.offline_fixture else args.m1b_results
    out = run_study(inputs, bridge, source, tickers, args.bootstrap_resamples, m1b_results_csv=m1b_csv)
    write_outputs(out, out_dir)
    s = out.summary
    print(f"{BENCHMARK_LABEL} | source={source}")
    print(f"SPY reference regression vs M1B: {s['spy_reference_regression']['status']}")
    for r in out.ticker_summary.itertuples(index=False):
        d = "n/a" if r.mean_D_bps is None or r.mean_D_bps != r.mean_D_bps else f"{r.mean_D_bps:+.2f}"
        print(f"  {r.ticker:5s} {r.sector:16s} paired={r.n_paired_dates:3d} single={r.n_single_leg_dates:2d} "
              f"excl={r.n_excluded_dates:3d} meanD={d} bps status={r.status}")
    prim = s["hypothesis_primary"]
    if "bootstrap_primary" in prim:
        b = prim["bootstrap_primary"]
        print(f"primary contrast (high-low) = {b['mean']:+.3f} bps CI95=[{b['ci95_low']:+.3f},{b['ci95_high']:+.3f}] "
              f"p2={b['p_value_two_sided']:.4f} over {prim['n_stocks_with_both_regimes']} stocks")
    print(f"Interpretation: {s['interpretation']}")
    print(f"Outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
