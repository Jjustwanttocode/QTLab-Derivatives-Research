"""M1B: SPY end-of-day option quotes vs. a European BSM benchmark priced with 20d / 60d historical volatility.

Question: holding every other pricing input fixed, does the 20-session or the 60-session trailing realised
volatility give a European BSM price closer to the observed SPY option mid quote?  SPY options are
*American-style*, so every number here is a **European BSM benchmark for American-style SPY options**, not a
fair-value or arbitrage claim.

Frozen design (see ``docs/m1b_study_report.md`` / task M1B-001)
  * schedule: every Wednesday 2024-03-01..2025-12-31 (96 weeks); a Wednesday that is a full holiday or a 13:00 ET
    early close is moved to the immediately preceding *full 16:00 ET* session of the same ISO week
  * contract: standard-root SPY; expiry with 21 <= calendar DTE <= 45 (both a call and a put share a strike)
    minimising |DTE - 30| (ties: longer DTE, then standard monthly); strike minimising |K - S_d| (ties: lower K)
  * quote filters (per leg): bid > 0, ask > bid, finite, mid >= 0.10, (ask - bid)/mid <= 0.25, size >= 1 if present;
    a contract that fails is excluded - the study NEVER switches contracts afterwards
  * fixed inputs: S_d = unadjusted close of session d; K*; T = (UTC(E,16:00 ET) - UTC(d,16:00 ET))/(365*86400);
    r = ln(1 + y_1M) with y_1M the latest Treasury par yield dated <= d - 1 business day;
    q = ln(1 + D_TTM/S_d) with D_TTM the cash dividends having ex-date in (d-365d, d]
  * only variable: sigma = ddof=1 std of the last 20 (or 60) log returns of ``adjustment=all`` closes ending at
    the previous completed session (< d), x sqrt(252); 61-session NYSE continuity is enforced
  * the 2023-08-25 15:45 ET Cboe pair is an *intraday example* saved separately and never pooled with EOD rows
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from bisect import bisect_left
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import m1b_data as md
from .nyse_calendar import (expected_sessions, is_early_close, is_full_regular_session, is_session,
                            preceding_full_regular_session)
from .pricer_bridge import PricerBridge, PricerError
from .volatility_study import SQRT_ANNUAL, annualised_vol, log_returns

BENCHMARK_LABEL = "European BSM benchmark for American-style SPY options"
SCHEDULE_START = dt.date(2024, 3, 1)
SCHEDULE_END = dt.date(2025, 12, 31)
DTE_MIN, DTE_MAX, DTE_TARGET = 21, 45, 30
MIN_MID = 0.10
MAX_REL_SPREAD = 0.25
EPS = 1e-12
VOL_WINDOWS = (20, 60)
BOOT_SEED = 20260301
BOOT_RESAMPLES = 10_000
PRIMARY_BLOCK = 6
SENSITIVITY_BLOCKS = (2, 4, 6, 8, 12)
TREASURY_MAX_STALENESS_DAYS = 7
NY = ZoneInfo("America/New_York")

RESULT_COLUMNS = [
    "week_wednesday", "date", "option_type", "source", "benchmark_label", "spot", "strike", "expiry", "dte_days",
    "T_years", "y_1m", "rate_obs_date", "rate_r", "ttm_dividend", "div_yield_q", "vol_20d", "vol_60d",
    "bid", "ask", "mid", "spread", "rel_spread", "size", "contract_id",
    "last_quote_time", "quote_age_seconds", "quote_freshness_status",
    "model_20d", "model_60d", "err_20d", "err_60d", "abs_err_20d", "abs_err_60d",
    "inside_spread_20d", "inside_spread_60d", "dist_outside_20d", "dist_outside_60d",
    "american_exercise_flag", "ex_dividend_in_window_flag", "put_early_exercise_bound_flag", "paired_date",
]
LOG_COLUMNS = [
    "week_wednesday", "scheduled_date", "shift_reason", "status", "exclusion_reason", "spot", "n_candidate_expiries",
    "expiry", "dte_days", "strike", "call_bid", "call_ask", "call_status", "put_bid", "put_ask", "put_status",
    "last_quote_time", "quote_freshness_status", "source",
]


# --------------------------------------------------------------------------------------
# Calendar / schedule
# --------------------------------------------------------------------------------------
def weekly_schedule(start: dt.date = SCHEDULE_START, end: dt.date = SCHEDULE_END) -> List[Dict[str, Any]]:
    """Every Wednesday in ``[start, end]``; non-full-session Wednesdays move to the preceding full 16:00 ET session
    in the same ISO week (``scheduled_date=None`` if there is none)."""
    day = start + dt.timedelta(days=(2 - start.weekday()) % 7)
    out: List[Dict[str, Any]] = []
    while day <= end:
        if is_full_regular_session(day):
            d, reason = day, ""
        else:
            d = preceding_full_regular_session(day, same_iso_week=True)
            reason = "holiday" if not is_session(day) else "early_close_1300_ET"
        out.append({"week_wednesday": day, "scheduled_date": d, "shift_reason": reason})
        day += dt.timedelta(days=7)
    return out


def close_utc(day: dt.date) -> dt.datetime:
    """16:00 America/New_York on ``day`` as an aware UTC datetime."""
    return dt.datetime(day.year, day.month, day.day, 16, 0, tzinfo=NY).astimezone(dt.timezone.utc)


def expiry_years(d: dt.date, expiry: dt.date) -> float:
    """Year fraction ``(UTC(E, 16:00 ET) - UTC(d, 16:00 ET)) / (365 * 86400)``."""
    return (close_utc(expiry) - close_utc(d)).total_seconds() / (365.0 * 86400.0)


def previous_weekday(day: dt.date) -> dt.date:
    p = day - dt.timedelta(days=1)
    while p.weekday() >= 5:
        p -= dt.timedelta(days=1)
    return p


def is_standard_monthly(expiry: dt.date) -> bool:
    return expiry.weekday() == 4 and 15 <= expiry.day <= 21


# --------------------------------------------------------------------------------------
# Quote quality + deterministic contract selection (never looks at model prices)
# --------------------------------------------------------------------------------------
def quote_reasons(bid: Any, ask: Any, size: Any = None) -> List[str]:
    """Reasons why a quote fails the frozen quality filters (empty list = valid)."""
    try:
        b, a = float(bid), float(ask)
    except (TypeError, ValueError):
        return ["non_finite_quote"]
    if not (math.isfinite(b) and math.isfinite(a)):
        return ["non_finite_quote"]
    reasons: List[str] = []
    if not b > 0:
        reasons.append("bid_not_positive")
    if not a > b:
        reasons.append("ask_not_above_bid")
    if reasons:
        return reasons
    mid = 0.5 * (a + b)
    if mid < MIN_MID - EPS:
        reasons.append("midpoint_below_0.10")
    if (a - b) / mid > MAX_REL_SPREAD + EPS:
        reasons.append("relative_spread_above_25pct")
    if size is not None:
        try:
            s = float(size)
        except (TypeError, ValueError):
            s = float("nan")
        if math.isfinite(s) and s < 1:
            reasons.append("size_below_1")
    return reasons


def _leg_info(rows: pd.DataFrame) -> Dict[str, Any]:
    if len(rows) == 0:
        return {"present": False, "reasons": ["contract_not_in_archive"], "bid": None, "ask": None, "size": None,
                "contract_id": None}
    if len(rows) > 1:
        return {"present": True, "reasons": ["duplicate_quote_rows"], "bid": None, "ask": None, "size": None,
                "contract_id": None}
    r = rows.iloc[0]
    size = float(r["size"]) if "size" in rows.columns and pd.notna(r["size"]) else None
    return {"present": True, "reasons": quote_reasons(r["bid"], r["ask"], size), "bid": float(r["bid"]),
            "ask": float(r["ask"]), "size": size,
            "contract_id": str(r["contract_id"]) if "contract_id" in rows.columns and pd.notna(r["contract_id"]) else None}


def select_contracts(chain: pd.DataFrame, spot: float, d: dt.date) -> Dict[str, Any]:
    """Frozen selection on the standard-SPY chain of session ``d`` (inputs: ``chain`` and ``spot`` only).

    Returns ``{status, reason, expiry, dte, strike, n_candidate_expiries, legs: {call, put}}``.  Quote quality is
    evaluated on the selected contracts but never influences which contracts are selected.
    """
    res: Dict[str, Any] = {"status": "excluded", "reason": "", "expiry": None, "dte": None, "strike": None,
                           "n_candidate_expiries": 0, "legs": {}}
    work = chain[(chain["date"] == d) & chain["strike"].notna()].copy()
    work["dte"] = [(e - d).days for e in work["expiry"]]
    work = work[(work["dte"] >= DTE_MIN) & (work["dte"] <= DTE_MAX)]
    work["k"] = work["strike"].round(6)
    cands = []
    for expiry, g in work.groupby("expiry"):
        common = set(g.loc[g["cp"] == "call", "k"]) & set(g.loc[g["cp"] == "put", "k"])
        if common:
            dte = (expiry - d).days
            cands.append(((abs(dte - DTE_TARGET), -dte, 0 if is_standard_monthly(expiry) else 1, expiry), expiry, common))
    res["n_candidate_expiries"] = len(cands)
    if not cands:
        res["reason"] = "no_eligible_expiry_21_45dte_with_common_call_put_strike"
        return res
    cands.sort(key=lambda t: t[0])
    _, expiry, common = cands[0]
    strike = min(common, key=lambda k: (abs(k - spot), k))
    sub = work[(work["expiry"] == expiry) & (work["k"] == strike)]
    res.update(expiry=expiry, dte=(expiry - d).days, strike=float(strike))
    for cp in ("call", "put"):
        res["legs"][cp] = _leg_info(sub[sub["cp"] == cp])
    valid = [cp for cp in ("call", "put") if not res["legs"][cp]["reasons"]]
    if not valid:
        res["reason"] = "both_legs_failed_quote_filters"
    else:
        res["status"] = "ok" if len(valid) == 2 else "partial_single_leg"
        res["reason"] = "" if len(valid) == 2 else "single_leg_only:" + valid[0]
    return res


# --------------------------------------------------------------------------------------
# Causal pricing inputs (every function only reads data dated < d, or <= d for dividends)
# --------------------------------------------------------------------------------------
def lagged_treasury_rate(treasury: pd.DataFrame, d: dt.date) -> Dict[str, Any]:
    """Continuous 1M rate ``ln(1 + y)`` from the latest observation dated ``<= d - 1 business day``."""
    cutoff = previous_weekday(d)
    dates = list(treasury["date"])
    i = bisect_left(dates, cutoff + dt.timedelta(days=1)) - 1
    if i < 0:
        return {"ok": False, "reason": "treasury_no_observation_on_or_before_cutoff"}
    obs = dates[i]
    if (cutoff - obs).days > TREASURY_MAX_STALENESS_DAYS:
        return {"ok": False, "reason": f"treasury_stale({obs.isoformat()})"}
    y = float(treasury["y1m"].iloc[i])
    return {"ok": True, "y": y, "obs_date": obs, "r": math.log(1.0 + y)}


def ttm_dividend_yield(dividends: pd.DataFrame, d: dt.date, spot: float) -> Dict[str, Any]:
    """``q = ln(1 + D_TTM / S_d)`` with D_TTM the sum of cash dividends with ex-date in ``(d-365d, d]``."""
    lo = d - dt.timedelta(days=365)
    sel = dividends[(dividends["ex_date"] > lo) & (dividends["ex_date"] <= d)]
    total = float(sel["amount"].sum())
    return {"ttm": total, "q": math.log(1.0 + total / spot), "n": int(len(sel))}


def ex_dividend_in_window(dividends: pd.DataFrame, d: dt.date, expiry: dt.date) -> bool:
    """Flag only (uses data after ``d``; never an input to pricing)."""
    return bool(((dividends["ex_date"] > d) & (dividends["ex_date"] <= expiry)).any())


def previous_session_vols(adj_dates: Sequence[dt.date], adj_closes: Sequence[float], d: dt.date) -> Dict[str, Any]:
    """20/60-session annualised vols from ``adjustment=all`` closes ending at the last session strictly before ``d``.

    Requires the previous expected NYSE session to be present and the 61-close window to be NYSE-contiguous.
    """
    j = bisect_left(list(adj_dates), d) - 1
    if j < 0:
        return {"ok": False, "reason": "no_prior_session_in_adjusted_series"}
    prev_expected = [s for s in expected_sessions(d - dt.timedelta(days=10), d - dt.timedelta(days=1))][-1]
    if adj_dates[j] != prev_expected:
        return {"ok": False, "reason": f"previous_session_missing(expected={prev_expected.isoformat()})"}
    if j < 60:
        return {"ok": False, "reason": f"insufficient_history(j={j}<60)"}
    window = list(adj_dates[j - 60: j + 1])
    exp = expected_sessions(window[0], window[-1])
    if window != exp:
        gap = sorted(set(exp) - set(window))
        return {"ok": False, "reason": "missing_expected_session_in_window(" + ",".join(x.isoformat() for x in gap) + ")"}
    rets = log_returns([float(c) for c in adj_closes[j - 60: j + 1]])[1:]
    return {"ok": True, "vol_20d": annualised_vol(rets[-20:]), "vol_60d": annualised_vol(rets),
            "last_return_date": window[-1]}


# --------------------------------------------------------------------------------------
# Spread scoring
# --------------------------------------------------------------------------------------
def spread_score(model: float, bid: float, ask: float) -> Dict[str, float]:
    """Signed error vs the mid, spread-inside indicator and distance outside the ``[bid, ask]`` band."""
    mid = 0.5 * (bid + ask)
    dist = max(bid - model, model - ask, 0.0)
    return {"mid": mid, "err": model - mid, "abs_err": abs(model - mid), "inside": dist == 0.0, "dist_outside": dist}


def put_early_exercise_bound_flag(option_type: str, strike: float, spot: float, model_prices: Sequence[float]) -> bool:
    """Puts only: True when the European BSM value is below intrinsic ``K - S`` (an American put cannot be, so the
    European benchmark necessarily understates the American value there)."""
    return option_type == "put" and any(m < (strike - spot) - EPS for m in model_prices)


# --------------------------------------------------------------------------------------
# Inputs bundle
# --------------------------------------------------------------------------------------
@dataclass
class StudyInputs:
    options: pd.DataFrame           # normalised chain (all dates present in the archive; standard root applied later)
    raw_bars: pd.DataFrame          # Alpaca adjustment=raw daily bars (session_date, close, ...)
    adj_bars: pd.DataFrame          # Alpaca adjustment=all daily bars
    treasury: pd.DataFrame          # date, y1m (decimal)
    dividends: pd.DataFrame         # ex_date, amount
    cboe: Optional[Dict[str, Any]] = None
    provenance: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StudyOutput:
    results: pd.DataFrame
    log: pd.DataFrame
    summary: Dict[str, Any]
    cboe_example: Optional[Dict[str, Any]] = None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Main per-date loop
# --------------------------------------------------------------------------------------
def run_schedule(inputs: StudyInputs, bridge: PricerBridge, source: str,
                 schedule: Optional[List[Dict[str, Any]]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    schedule = schedule if schedule is not None else weekly_schedule()
    chain_all = inputs.options[md.standard_spy_mask(inputs.options)]
    by_date = {k: g for k, g in chain_all.groupby("date")}
    raw_close = {r.session_date: float(r.close) for r in inputs.raw_bars.itertuples(index=False)}
    adj_dates = list(inputs.adj_bars["session_date"])
    adj_closes = [float(c) for c in inputs.adj_bars["close"]]
    treasury = inputs.treasury.sort_values("date", kind="mergesort").reset_index(drop=True)
    dividends = inputs.dividends

    result_rows: List[Dict[str, Any]] = []
    log_rows: List[Dict[str, Any]] = []
    for item in schedule:
        d = item["scheduled_date"]
        log: Dict[str, Any] = {
            "week_wednesday": item["week_wednesday"].isoformat(), "scheduled_date": d.isoformat() if d else None,
            "shift_reason": item["shift_reason"], "status": "excluded", "exclusion_reason": "", "spot": None,
            "n_candidate_expiries": 0, "expiry": None, "dte_days": None, "strike": None,
            "call_bid": None, "call_ask": None, "call_status": "", "put_bid": None, "put_ask": None, "put_status": "",
            "last_quote_time": "unknown", "quote_freshness_status": "unknown", "source": source,
        }
        log_rows.append(log)
        if d is None:
            log["exclusion_reason"] = "no_full_regular_session_in_iso_week"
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
        sel = select_contracts(chain, spot, d)
        log.update(n_candidate_expiries=sel["n_candidate_expiries"])
        if sel["expiry"] is not None:
            log.update(expiry=sel["expiry"].isoformat(), dte_days=sel["dte"], strike=sel["strike"])
            for cp in ("call", "put"):
                leg = sel["legs"][cp]
                log[f"{cp}_bid"], log[f"{cp}_ask"] = leg["bid"], leg["ask"]
                log[f"{cp}_status"] = "valid" if not leg["reasons"] else ";".join(leg["reasons"])
        if sel["status"] == "excluded":
            log["exclusion_reason"] = sel["reason"]
            continue
        vols = previous_session_vols(adj_dates, adj_closes, d)
        rate = lagged_treasury_rate(treasury, d)
        if not vols["ok"] or not rate["ok"]:
            log["exclusion_reason"] = "inputs_unavailable:" + ";".join(
                x["reason"] for x in (vols, rate) if not x["ok"])
            continue
        div = ttm_dividend_yield(dividends, d, spot)
        t_years = expiry_years(d, sel["expiry"])
        exdiv_flag = ex_dividend_in_window(dividends, d, sel["expiry"])
        valid_types = [cp for cp in ("call", "put") if not sel["legs"][cp]["reasons"]]
        try:
            rows = []
            for cp in valid_types:
                leg = sel["legs"][cp]
                models = {w: bridge.price(cp, spot, sel["strike"], t_years, rate["r"], div["q"], vols[f"vol_{w}d"])["price"]
                          for w in VOL_WINDOWS}
                row: Dict[str, Any] = {
                    "week_wednesday": item["week_wednesday"].isoformat(), "date": d.isoformat(), "option_type": cp,
                    "source": source, "benchmark_label": BENCHMARK_LABEL, "spot": spot, "strike": sel["strike"],
                    "expiry": sel["expiry"].isoformat(), "dte_days": sel["dte"], "T_years": t_years,
                    "y_1m": rate["y"], "rate_obs_date": rate["obs_date"].isoformat(), "rate_r": rate["r"],
                    "ttm_dividend": div["ttm"], "div_yield_q": div["q"], "vol_20d": vols["vol_20d"],
                    "vol_60d": vols["vol_60d"], "bid": leg["bid"], "ask": leg["ask"],
                    "spread": leg["ask"] - leg["bid"], "size": leg["size"], "contract_id": leg["contract_id"],
                    "last_quote_time": "unknown", "quote_age_seconds": None, "quote_freshness_status": "unknown",
                    "american_exercise_flag": True, "ex_dividend_in_window_flag": exdiv_flag,
                    "put_early_exercise_bound_flag": put_early_exercise_bound_flag(
                        cp, sel["strike"], spot, list(models.values())),
                }
                for w in VOL_WINDOWS:
                    sc = spread_score(models[w], leg["bid"], leg["ask"])
                    row[f"model_{w}d"] = models[w]
                    row[f"err_{w}d"] = sc["err"]
                    row[f"abs_err_{w}d"] = sc["abs_err"]
                    row[f"inside_spread_{w}d"] = sc["inside"]
                    row[f"dist_outside_{w}d"] = sc["dist_outside"]
                row["mid"] = sc["mid"]
                row["rel_spread"] = row["spread"] / row["mid"]
                rows.append(row)
        except PricerError as exc:
            log["exclusion_reason"] = f"pricer_error:{str(exc)[:200]}"
            continue
        paired = len(rows) == 2
        for row in rows:
            row["paired_date"] = paired
        result_rows.extend(rows)
        log["status"] = sel["status"]
        log["exclusion_reason"] = sel["reason"]
    results = pd.DataFrame(result_rows, columns=RESULT_COLUMNS)
    return results, pd.DataFrame(log_rows, columns=LOG_COLUMNS)


# --------------------------------------------------------------------------------------
# Metrics and inference
# --------------------------------------------------------------------------------------
def estimator_metrics(df: pd.DataFrame, w: int) -> Dict[str, Any]:
    n = len(df)
    if n == 0:
        return {"n": 0, "bias_usd": None, "mae_usd": None, "mae_bps_of_spot": None, "inside_spread_rate_pct": None,
                "mean_dist_outside_usd_all": None, "mean_dist_outside_usd_when_outside": None, "n_outside": 0}
    err, dist = df[f"err_{w}d"].to_numpy(float), df[f"dist_outside_{w}d"].to_numpy(float)
    outside = dist > 0
    return {
        "n": int(n),
        "bias_usd": float(np.mean(err)),
        "mae_usd": float(np.mean(np.abs(err))),
        "mae_bps_of_spot": float(np.mean(np.abs(err) / df["spot"].to_numpy(float)) * 1e4),
        "inside_spread_rate_pct": float(100.0 * np.mean(~outside)),
        "mean_dist_outside_usd_all": float(np.mean(dist)),
        "mean_dist_outside_usd_when_outside": float(np.mean(dist[outside])) if outside.any() else 0.0,
        "n_outside": int(outside.sum()),
    }


def date_level_differences(results: pd.DataFrame) -> pd.DataFrame:
    """``D_d = mean_j(|e20| - |e60|)`` per date (equal weight per date); columns date, D, n_legs, paired."""
    if len(results) == 0:
        return pd.DataFrame(columns=["date", "D", "n_legs", "paired"])
    r = results.assign(diff=results["abs_err_20d"] - results["abs_err_60d"])
    g = r.groupby("date", sort=True)["diff"].agg(["mean", "count"]).reset_index()
    out = pd.DataFrame({"date": g["date"], "D": g["mean"], "n_legs": g["count"], "paired": g["count"] == 2})
    return out


def circular_block_bootstrap_means(x: np.ndarray, block: int, resamples: int, seed: int) -> np.ndarray:
    """Means of ``resamples`` circular moving-block bootstrap series of length ``len(x)`` (deterministic in ``seed``)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        raise ValueError("empty series")
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n, size=(resamples, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return x[idx.reshape(resamples, n_blocks * block)[:, :n]].mean(axis=1)


def bootstrap_inference(x: Sequence[float], block: int, resamples: int = BOOT_RESAMPLES, seed: int = BOOT_SEED) -> Dict[str, Any]:
    """Mean, 95% percentile CI and two-sided centred-bootstrap p-value for ``E[x] = 0``."""
    arr = np.asarray(x, dtype=float)
    mean = float(arr.mean())
    means = circular_block_bootstrap_means(arr, block, resamples, seed)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = (1 + int(np.sum(np.abs(means - mean) >= abs(mean) - 1e-15))) / (resamples + 1)
    return {"block_length": int(block), "mean": mean, "ci95_low": float(lo), "ci95_high": float(hi),
            "p_value_two_sided": float(p), "bootstrap_se": float(np.std(means, ddof=1)), "resamples": int(resamples),
            "seed": int(seed)}


def newey_west(x: Sequence[float], lags: int) -> Dict[str, Any]:
    """Bartlett-kernel HAC standard error of the mean, normal two-sided p-value, and effective sample size."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    e = arr - arr.mean()
    lags = max(0, min(lags, n - 1))
    gamma0 = float(np.sum(e * e) / n)
    omega = gamma0
    for k in range(1, lags + 1):
        omega += 2.0 * (1.0 - k / (lags + 1.0)) * float(np.sum(e[k:] * e[:-k]) / n)
    if not omega > 0:
        return {"lags": lags, "se": None, "t_stat": None, "p_value_normal": None, "n_eff": None}
    se = math.sqrt(omega / n)
    t = float(arr.mean() / se) if se > 0 else None
    return {"lags": lags, "se": se, "t_stat": t,
            "p_value_normal": math.erfc(abs(t) / math.sqrt(2.0)) if t is not None else None,
            "n_eff": float(n * gamma0 / omega) if gamma0 > 0 else None}


def primary_comparison(results: pd.DataFrame, resamples: int = BOOT_RESAMPLES) -> Dict[str, Any]:
    dd = date_level_differences(results)
    paired = dd[dd["paired"]].sort_values("date")
    single = dd[~dd["paired"]]
    out: Dict[str, Any] = {
        "definition": ("D_d = (1/m_d) sum_j (|e20_dj| - |e60_dj|), e = BSM model - market mid, m_d = valid legs; paired "
                       "dates (both call and put valid) weighted equally; negative D favours the 20d window"),
        "n_paired_dates": int(len(paired)), "n_single_leg_dates": int(len(single)),
        "single_leg_mean_D": float(single["D"].mean()) if len(single) else None,
    }
    if len(paired) < 3:
        out["note"] = "fewer than 3 paired dates: no inference"
        return out
    x = paired["D"].to_numpy(float)
    primary = bootstrap_inference(x, PRIMARY_BLOCK, resamples)
    out.update({
        "mean_D_usd": primary["mean"], "bootstrap_primary": primary,
        "n_20d_better_dates": int(np.sum(x < 0)), "n_60d_better_dates": int(np.sum(x > 0)),
        "newey_west_primary": newey_west(x, PRIMARY_BLOCK - 1),
        "block_length_sensitivity": [
            {**bootstrap_inference(x, L, resamples), "newey_west_lags": L - 1,
             "newey_west": newey_west(x, L - 1)} for L in SENSITIVITY_BLOCKS],
        "N_eff": newey_west(x, PRIMARY_BLOCK - 1)["n_eff"],
        "N_eff_note": "N_eff = N * gamma0 / omega_NW (Bartlett, 5 lags); a variance-inflation measure, not a count of independent weeks",
    })
    return out


def worked_example(results: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """First paired date, one concrete contract with every dollar figure (deterministic)."""
    paired = results[results["paired_date"]]
    if len(paired) == 0:
        return None
    first = paired.sort_values(["date", "option_type"]).iloc[0]
    rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in first.to_dict().items()}
    rec["narrative"] = (
        f"On {rec['date']} SPY closed at ${rec['spot']:.2f}; the {rec['option_type']} struck at ${rec['strike']:.2f} "
        f"expiring {rec['expiry']} quoted ${rec['bid']:.2f}/${rec['ask']:.2f} (mid ${rec['mid']:.4f}). BSM with 20d vol "
        f"{rec['vol_20d']:.4f} gives ${rec['model_20d']:.4f} (error {rec['err_20d']:+.4f}); with 60d vol {rec['vol_60d']:.4f} "
        f"gives ${rec['model_60d']:.4f} (error {rec['err_60d']:+.4f}).")
    return rec


def build_metrics(results: pd.DataFrame, resamples: int = BOOT_RESAMPLES) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for label, sub in (("overall", results), ("calls", results[results["option_type"] == "call"]),
                       ("puts", results[results["option_type"] == "put"])):
        out[label] = {f"{w}d": estimator_metrics(sub, w) for w in VOL_WINDOWS}
    out["paired_dates_only"] = {f"{w}d": estimator_metrics(results[results["paired_date"]], w) for w in VOL_WINDOWS} \
        if len(results) else {}
    return out


# --------------------------------------------------------------------------------------
# Cboe 15:45 ET example (kept strictly separate from the EOD sample)
# --------------------------------------------------------------------------------------
def build_cboe_example(cboe: Dict[str, Any], inputs: StudyInputs, bridge: PricerBridge) -> Dict[str, Any]:
    """Price the saved Cboe SPY call/put pair quoted at 15:45 ET on 2023-08-25 with the same frozen conventions.

    Expected (normalised) keys: ``quote_date``, ``quote_time_et``, ``underlying_price``, ``expiry``, ``strike``,
    ``call`` / ``put`` -> ``{bid, ask, (size)}``.  The expiry year fraction is measured from the 15:45 ET quote time.
    """
    cboe = md.normalise_cboe(cboe)
    d = dt.date.fromisoformat(cboe["quote_date"])
    expiry = dt.date.fromisoformat(cboe["expiry"])
    spot = float(cboe["underlying_price"])
    strike = float(cboe["strike"])
    hh, mm = map(int, str(cboe.get("quote_time_et", "15:45")).split(":")[:2])
    quote_utc = dt.datetime(d.year, d.month, d.day, hh, mm, tzinfo=NY).astimezone(dt.timezone.utc)
    t_years = (close_utc(expiry) - quote_utc).total_seconds() / (365.0 * 86400.0)
    adj_dates = list(inputs.adj_bars["session_date"])
    adj_closes = [float(c) for c in inputs.adj_bars["close"]]
    vols = previous_session_vols(adj_dates, adj_closes, d)
    rate = lagged_treasury_rate(inputs.treasury.sort_values("date", kind="mergesort").reset_index(drop=True), d)
    out: Dict[str, Any] = {
        "label": "Cboe 15:45 ET intraday example - NOT pooled with EOD rows or metrics",
        "benchmark_label": BENCHMARK_LABEL, "quote_date": d.isoformat(), "quote_time_et": f"{hh:02d}:{mm:02d}",
        "expiry": expiry.isoformat(), "strike": strike, "underlying_price_1545": spot, "T_years": t_years,
        "pooled_with_eod": False, "last_quote_time": cboe.get("last_quote_time", "unknown"),
        "quote_freshness_status": cboe.get("quote_freshness_status", "unknown"),
        "source_note": cboe.get("source_note"),
    }
    if not vols["ok"] or not rate["ok"]:
        out["status"] = "inputs_unavailable"
        out["reason"] = ";".join(x["reason"] for x in (vols, rate) if not x["ok"])
        return out
    div = ttm_dividend_yield(inputs.dividends, d, spot)
    out.update(status="ok", y_1m=rate["y"], rate_r=rate["r"], div_yield_q=div["q"], ttm_dividend=div["ttm"],
               vol_20d=vols["vol_20d"], vol_60d=vols["vol_60d"], legs={})
    for cp in ("call", "put"):
        leg = cboe.get(cp)
        if not leg:
            continue
        reasons = quote_reasons(leg.get("bid"), leg.get("ask"), leg.get("size"))
        rec: Dict[str, Any] = {"bid": leg.get("bid"), "ask": leg.get("ask"), "quote_filter_reasons": reasons}
        if not reasons:
            rec["mid"] = 0.5 * (leg["bid"] + leg["ask"])
            for w in VOL_WINDOWS:
                m = bridge.price(cp, spot, strike, t_years, rate["r"], div["q"], vols[f"vol_{w}d"])["price"]
                sc = spread_score(m, leg["bid"], leg["ask"])
                rec[f"model_{w}d"], rec[f"err_{w}d"] = m, sc["err"]
                rec[f"inside_spread_{w}d"], rec[f"dist_outside_{w}d"] = sc["inside"], sc["dist_outside"]
        out["legs"][cp] = rec
    return out


# --------------------------------------------------------------------------------------
# Orchestration, outputs
# --------------------------------------------------------------------------------------
def _interpretation(summary: Dict[str, Any]) -> str:
    comp = summary["primary_comparison"]
    n = comp.get("n_paired_dates", 0)
    if "mean_D_usd" not in comp:
        return "Too few paired dates for inference; no conclusion can be drawn."
    b = comp["bootstrap_primary"]
    m = summary["metrics"]["overall"]
    lower = "20d" if m["20d"]["mae_usd"] < m["60d"]["mae_usd"] else "60d"
    sig = b["ci95_low"] > 0 or b["ci95_high"] < 0
    return (
        f"Over {n} paired weekly dates the {lower} volatility gives the lower pooled MAE "
        f"(20d ${m['20d']['mae_usd']:.4f} vs 60d ${m['60d']['mae_usd']:.4f} per share). The date-level mean difference "
        f"D = |e20| - |e60| is {b['mean']:+.4f} $/share (95% block-bootstrap CI [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}], "
        f"p={b['p_value_two_sided']:.3f}, L={b['block_length']} weeks), which "
        f"{'excludes' if sig else 'does not exclude'} zero. This is a European BSM benchmark for American-style SPY options "
        f"using historical (not implied) volatility and EOD quotes of unknown timestamp; it does not establish tradable mispricing."
    )


def run_study(inputs: StudyInputs, bridge: PricerBridge, source: str, resamples: int = BOOT_RESAMPLES,
              schedule: Optional[List[Dict[str, Any]]] = None) -> StudyOutput:
    results, log = run_schedule(inputs, bridge, source, schedule)
    metrics = build_metrics(results, resamples)
    comparison = primary_comparison(results, resamples)
    cboe_example = build_cboe_example(inputs.cboe, inputs, bridge) if inputs.cboe else None
    reason_counts = (log.loc[log["exclusion_reason"] != "", "exclusion_reason"]
                     .str.split(":").str[0].value_counts().to_dict())
    summary: Dict[str, Any] = {
        "benchmark_label": BENCHMARK_LABEL,
        "provenance": {"source": source, **inputs.provenance},
        "config": {
            "schedule": f"every Wednesday {SCHEDULE_START}..{SCHEDULE_END}; holiday/13:00 ET early close -> preceding full session",
            "dte_window_days": [DTE_MIN, DTE_MAX], "dte_target": DTE_TARGET, "min_mid": MIN_MID,
            "max_relative_spread": MAX_REL_SPREAD, "vol_windows": list(VOL_WINDOWS), "annualisation_days": 252,
            "bootstrap": {"type": "circular moving-block", "resamples": resamples, "seed": BOOT_SEED,
                          "primary_block": PRIMARY_BLOCK, "sensitivity_blocks": list(SENSITIVITY_BLOCKS)},
            "time_to_expiry": "(UTC(E,16:00 ET) - UTC(d,16:00 ET)) / (365*86400)",
            "rate": "ln(1 + y_1M), latest Treasury par yield dated <= d - 1 business day",
            "dividend_yield": "ln(1 + D_TTM/S_d), cash dividends with ex_date in (d-365d, d]",
            "quote_timestamps": "unknown in the EOD archive (last_quote_time='unknown', quote_age_seconds=None)",
            "put_early_exercise_bound_flag": "put and European BSM value < intrinsic (K - S) for either vol",
        },
        "counts": {
            "n_scheduled_weeks": int(len(log)),
            "n_dates_both_legs_valid": int((log["status"] == "ok").sum()),
            "n_dates_single_leg": int((log["status"] == "partial_single_leg").sum()),
            "n_dates_excluded": int((log["status"] == "excluded").sum()),
            "n_contract_rows": int(len(results)),
            "exclusion_reasons": reason_counts,
            "shifted_dates": [{"wednesday": r["week_wednesday"], "scheduled_date": r["scheduled_date"],
                               "reason": r["shift_reason"]} for r in log.to_dict("records") if r["shift_reason"]],
        },
        "metrics": metrics,
        "primary_comparison": comparison,
        "worked_example": worked_example(results),
        "cboe_example_file": "cboe_2023_08_25_1545_example.json" if cboe_example else None,
    }
    summary["interpretation"] = _interpretation(summary)
    return StudyOutput(results, log, summary, cboe_example)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (dt.date, dt.datetime)):
        return o.isoformat()
    return str(o)


def write_chart(out: StudyOutput, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res, summary = out.results, out.summary
    src = summary["provenance"]["source"]
    tag = "OFFLINE FIXTURE (synthetic, not market data)" if src == "offline_fixture" else f"SPY EOD quotes ({src})"
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for cp, mk in (("call", "o"), ("put", "s")):
        sub = res[res["option_type"] == cp]
        x = pd.to_datetime(sub["date"])
        axes[0].plot(x, sub["err_20d"], mk, ms=3, label=f"{cp} 20d")
        axes[0].plot(x, sub["err_60d"], mk, ms=3, mfc="none", label=f"{cp} 60d")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_title("Signed error: BSM - mid ($/share)")
    axes[0].legend(fontsize=7)
    axes[0].tick_params(axis="x", rotation=30)
    m = summary["metrics"]
    labels, w20, w60 = ["overall", "calls", "puts"], [], []
    for lab in labels:
        w20.append(m[lab]["20d"]["mae_usd"] or 0.0)
        w60.append(m[lab]["60d"]["mae_usd"] or 0.0)
    xs = np.arange(len(labels))
    axes[1].bar(xs - 0.2, w20, 0.4, label="20d vol")
    axes[1].bar(xs + 0.2, w60, 0.4, label="60d vol")
    axes[1].set_xticks(xs, labels)
    axes[1].set_title("MAE vs mid ($/share)")
    axes[1].legend()
    dd = date_level_differences(res)
    dd = dd[dd["paired"]]
    axes[2].bar(pd.to_datetime(dd["date"]), dd["D"], width=5, color=["tab:green" if v < 0 else "tab:red" for v in dd["D"]])
    comp = summary["primary_comparison"]
    if "bootstrap_primary" in comp:
        b = comp["bootstrap_primary"]
        axes[2].axhline(b["mean"], color="k", lw=1.2, label=f"mean {b['mean']:+.3f}")
        axes[2].axhspan(b["ci95_low"], b["ci95_high"], color="gray", alpha=0.25, label="95% block-bootstrap CI")
        axes[2].legend(fontsize=7)
    axes[2].set_title("Date-level D = |e20| - |e60| (green: 20d better)")
    axes[2].tick_params(axis="x", rotation=30)
    fig.suptitle(f"{BENCHMARK_LABEL}  [{tag}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_outputs(out: StudyOutput, output_dir: Path | str) -> Path:
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    out.results.to_csv(p / "spy_m1b_contract_results.csv", index=False)
    out.log.to_csv(p / "spy_m1b_schedule_log.csv", index=False)
    (p / "summary_metrics.json").write_text(json.dumps(out.summary, indent=2, default=_json_default), encoding="utf-8")
    if out.cboe_example is not None:
        (p / "cboe_2023_08_25_1545_example.json").write_text(
            json.dumps(out.cboe_example, indent=2, default=_json_default), encoding="utf-8")
    write_chart(out, p / "spy_m1b_comparison.png")
    return p


# --------------------------------------------------------------------------------------
# Input assembly + CLI
# --------------------------------------------------------------------------------------
def _schedule_dates() -> List[dt.date]:
    return [r["scheduled_date"] for r in weekly_schedule() if r["scheduled_date"] is not None]


def load_inputs_from_cache(data_dir: Path | str, options_path: Optional[Path | str] = None) -> StudyInputs:
    data_dir = Path(data_dir)
    opt_path = Path(options_path) if options_path else data_dir / md.OPTIONS_SUBDIR
    options, opt_files = md.load_options(opt_path, _schedule_dates())
    raw_path, adj_path = md.pick_cached_bars(data_dir, "raw"), md.pick_cached_bars(data_dir, "all")
    raw_bars, raw_meta = md.load_bars_json(raw_path)
    adj_bars, adj_meta = md.load_bars_json(adj_path)
    treasury = md.load_treasury_csv(data_dir / md.TREASURY_NAME)
    dividends = md.load_dividends_json(data_dir / md.DIVIDENDS_NAME)
    cboe_path = data_dir / md.CBOE_NAME
    cboe = md.load_json(cboe_path) if cboe_path.is_file() else None
    files = opt_files + [str(raw_path), str(adj_path), str(data_dir / md.TREASURY_NAME), str(data_dir / md.DIVIDENDS_NAME)]
    if cboe_path.is_file():
        files.append(str(cboe_path))
    prov = {"input_files": {f: _sha256(Path(f)) for f in files}, "raw_bars_meta": raw_meta, "adj_bars_meta": adj_meta,
            "options_rows_on_schedule_dates": int(len(options)),
            "archive_dates_present": int(options["date"].nunique())}
    return StudyInputs(options, raw_bars, adj_bars, treasury, dividends, cboe, prov)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M1B: SPY EOD option quotes vs European BSM benchmark (20d vs 60d vol).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--use-cache", action="store_true", help="read inputs cached under --data-dir (default mode)")
    mode.add_argument("--fetch", action="store_true", help="download the public archive, Treasury and Alpaca data first")
    mode.add_argument("--offline-fixture", action="store_true", help="use the committed synthetic fixture (no network)")
    ap.add_argument("--options-path", help="local .parquet/.csv options file (or directory) overriding the cached archive")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--output-dir", help="default outputs/m1b (outputs/m1b_offline for the fixture)")
    ap.add_argument("--pricer-bin", help="path to bsm_pricer_cli (else QTLAB_PRICER_BIN / build\\Release)")
    ap.add_argument("--env-file", help="Alpaca .env (only used by --fetch)")
    ap.add_argument("--bootstrap-resamples", type=int, default=BOOT_RESAMPLES)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    bridge = PricerBridge(args.pricer_bin)
    if args.offline_fixture:
        from .m1b_fixture import load_offline_inputs

        inputs, source = load_offline_inputs(), "offline_fixture"
    elif args.fetch:
        from .m1b_fetch import fetch_all

        fetch_all(args.data_dir, args.env_file)
        inputs, source = load_inputs_from_cache(args.data_dir, args.options_path), "options_dataset_hist"
    else:
        inputs, source = load_inputs_from_cache(args.data_dir, args.options_path), (
            "local_options_file" if args.options_path else "options_dataset_hist")
    out_dir = Path(args.output_dir) if args.output_dir else Path("outputs/m1b_offline" if args.offline_fixture else "outputs/m1b")
    out = run_study(inputs, bridge, source, args.bootstrap_resamples)
    write_outputs(out, out_dir)
    c, comp = out.summary["counts"], out.summary["primary_comparison"]
    print(f"{BENCHMARK_LABEL} | source={source}")
    print(f"weeks={c['n_scheduled_weeks']} both_legs={c['n_dates_both_legs_valid']} single_leg={c['n_dates_single_leg']} "
          f"excluded={c['n_dates_excluded']} {c['exclusion_reasons']}")
    for lab in ("overall", "calls", "puts"):
        for w in ("20d", "60d"):
            m = out.summary["metrics"][lab][w]
            if m["n"]:
                print(f"  {lab:7s} {w}: n={m['n']:3d} bias={m['bias_usd']:+.4f} MAE=${m['mae_usd']:.4f} "
                      f"({m['mae_bps_of_spot']:.1f} bps) inside={m['inside_spread_rate_pct']:.1f}% "
                      f"dist_out={m['mean_dist_outside_usd_all']:.4f}")
    if "bootstrap_primary" in comp:
        b = comp["bootstrap_primary"]
        print(f"paired dates N={comp['n_paired_dates']}: mean D={b['mean']:+.4f} CI95=[{b['ci95_low']:+.4f},{b['ci95_high']:+.4f}] "
              f"p={b['p_value_two_sided']:.4f} N_eff={comp['N_eff']}")
    print(f"Interpretation: {out.summary['interpretation']}")
    print(f"Outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
