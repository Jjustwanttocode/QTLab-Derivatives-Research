"""M1D: extreme-volatility extension of M1C - fifteen single-name equities (+ SPY reference) vs a European BSM benchmark.

Question: when a stock's own causal trailing 120-session volatility is *extreme* (>= 60%), is the 20-session trailing
volatility still closer to the option mid than the 60-session one?  Every number is a **European BSM benchmark for
American-style equity/ETF options** - not a fair-value or arbitrage claim.

Frozen design (``docs/m1d_spec.md``; M1B/M1C pipeline reused unchanged)
  * cohorts: ``original_9`` (M1C), ``additional_6`` (AMD TSLA COIN PLTR MSTR MARA, group "Extension"), ``combined_15``;
    SPY is a reference only (regression anchor; never in a cohort / bucket).  Every requested ticker stays visible.
  * contract selection, quote filters, C++ ``bsm_pricer_cli`` pricing (only ``--vol`` differs), causal vols, split/dividend
    basis safety (``verify_split_basis`` also checks cumulative future split products) = M1B/M1C.
  * ``D = 1e4 (|P20 - mid| - |P60 - mid|) / S_d`` bps (negative favours 20d); paired ticker-date = mean of call and put;
    ties: ``|D| <= TIE_EPS_BPS``.
  * fixed buckets on causal ``vol_120d(i, d^-)``: ``< 0.20``, ``[0.20, 0.40)``, ``[0.40, 0.60)``, ``>= 0.60``.
  * cohort x bucket estimate = equal-ticker-weighted mean of per-stock mean ``D`` (stocks with >= 1 paired week); inference
    = joint calendar-week circular moving-block bootstrap (10,000 resamples, seed 20260301, L = 6, sensitivity 2/4/6/8/12).
  * regressions that must hold to 0.0 max difference: SPY vs M1B outputs, SPY + original_9 vs M1C outputs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import m1b_data as md
from . import m1b_quotes_study as ms
from . import m1c_data as cd
from . import m1c_stocks_study as st
from . import m1d_data as dd
from .m1c_data import M1CInputs, TickerInputs
from .pricer_bridge import PricerBridge, PricerError

BENCHMARK_LABEL = st.BENCHMARK_LABEL
TIE_EPS_BPS = st.TIE_EPS_BPS
BASIS_TOL = st.BASIS_TOL
BOOT_SEED = st.BOOT_SEED
BOOT_RESAMPLES = st.BOOT_RESAMPLES
PRIMARY_BLOCK = st.PRIMARY_BLOCK
SENSITIVITY_BLOCKS = tuple(sorted(st.SENSITIVITY_BLOCKS))
RegressionError = st.RegressionError
RESULT_COLUMNS = st.RESULT_COLUMNS
LOG_COLUMNS = st.LOG_COLUMNS

BUCKET_NAMES = ("below_20pct", "20_to_40pct", "40_to_60pct", "at_least_60pct")
BUCKET_EDGES = (0.20, 0.40, 0.60)
TOP_BUCKET = "at_least_60pct"
STEP_FROM, STEP_TO = "40_to_60pct", "at_least_60pct"
FLAG_MIN_STOCKS, FLAG_MIN_TICKER_WEEKS, FLAG_MIN_CAL_WEEKS = 3, 15, 10
FLAG_MAX_SHARE, FLAG_MIN_PER_TICKER = 0.50, 5
M1D_REGRESSION_TOL = 0.0


# --------------------------------------------------------------------------------------
# Volatility buckets
# --------------------------------------------------------------------------------------
def classify_bucket(vol: Optional[float]) -> Optional[str]:
    """Fixed bucket of a causal ``vol_120d``; ``None`` for a missing/non-finite value."""
    if vol is None or not math.isfinite(float(vol)):
        return None
    v = float(vol)
    if v < BUCKET_EDGES[0]:
        return BUCKET_NAMES[0]
    if v < BUCKET_EDGES[1]:
        return BUCKET_NAMES[1]
    if v < BUCKET_EDGES[2]:
        return BUCKET_NAMES[2]
    return BUCKET_NAMES[3]


def bucket_matrix(vol: np.ndarray) -> np.ndarray:
    """Integer bucket index (0..3) of every element of ``vol``; ``-1`` where ``vol`` is NaN."""
    v = np.asarray(vol, float)
    idx = np.where(v < BUCKET_EDGES[0], 0, np.where(v < BUCKET_EDGES[1], 1, np.where(v < BUCKET_EDGES[2], 2, 3)))
    return np.where(np.isnan(v), -1, idx).astype(int)


# --------------------------------------------------------------------------------------
# Split basis safety (individual AND cumulative future split products)
# --------------------------------------------------------------------------------------
def cumulative_future_products(future_split_ratios: Sequence[float]) -> List[float]:
    """Running products of the future split ratios in ex-date order (``r1, r1*r2, ...``)."""
    out, acc = [], 1.0
    for r in future_split_ratios:
        acc *= float(r)
        out.append(acc)
    return out


def verify_split_basis(spot: float, strike: float, call_mid: Optional[float], put_mid: Optional[float], t_years: float,
                       rate: float, future_split_ratios: Sequence[float] = ()) -> Dict[str, Any]:
    """M1C basis check (ATM proximity + put-call parity, ``BASIS_TOL``) with vendor-adjustment detection against every
    individual later split ratio **and** the cumulative product of the later splits (two splits both missing from a chain)."""
    ratios = [float(r) for r in future_split_ratios]
    cands: List[float] = []
    for r in ratios + cumulative_future_products(ratios):
        if not any(math.isclose(r, c, rel_tol=1e-12) for c in cands):
            cands.append(r)
    return st.verify_split_basis(spot, strike, call_mid, put_mid, t_years, rate, cands)


# --------------------------------------------------------------------------------------
# Per-ticker run (M1C pipeline; only the basis check differs)
# --------------------------------------------------------------------------------------
def run_ticker(ti: TickerInputs, treasury: pd.DataFrame, bridge: Any, source: str,
               schedule: Optional[List[Dict[str, Any]]] = None) -> st.TickerRun:
    """Frozen M1B/M1C weekly pipeline for one ticker (spot raw, vols from ``adjustment=all`` closes ``< d``)."""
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
    idx: Optional[st.SessionIndex] = None
    if have_bars:
        adj = ti.adj_bars.sort_values("session_date", kind="mergesort")
        adj_dates = list(adj["session_date"])
        adj_closes = [float(c) for c in adj["close"]]
        rets = st.log_returns(adj_closes)
        idx = st.SessionIndex(adj_dates)
        calib = st.pre_study_calibration(adj_dates, adj_closes, idx)
        raw_close = {r.session_date: float(r.close) for r in ti.raw_bars.itertuples(index=False)}
    treasury = treasury.sort_values("date", kind="mergesort").reset_index(drop=True)
    splits_sorted = ti.splits.sort_values("ex_date", kind="mergesort") if len(ti.splits) else ti.splits
    future_ratios_all = [float(r) for r in splits_sorted["ratio"]] if len(splits_sorted) else []
    split_dates = list(splits_sorted["ex_date"]) if len(splits_sorted) else []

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
        n_collision += st._collision_relabel(sel)
        log["n_candidate_expiries"] = sel["n_candidate_expiries"]
        if sel["expiry"] is not None:
            log.update(expiry=sel["expiry"].isoformat(), dte_days=sel["dte"], strike=sel["strike"])
            for cp in ("call", "put"):
                leg = sel["legs"][cp]
                log[f"{cp}_bid"], log[f"{cp}_ask"] = leg["bid"], leg["ask"]
                log[f"{cp}_status"] = "valid" if not leg["reasons"] else ";".join(leg["reasons"])
        valid_types = [cp for cp in ("call", "put") if sel["legs"].get(cp) and not sel["legs"][cp]["reasons"]]
        if sel["status"] == "excluded" or not valid_types:
            log["exclusion_reason"] = sel["reason"] or "both_legs_failed_quote_filters"
            continue
        sel["status"] = "ok" if len(valid_types) == 2 else "partial_single_leg"
        sel["reason"] = "" if len(valid_types) == 2 else "single_leg_only:" + valid_types[0]
        vols = st.trailing_vols(adj_dates, rets, d, idx)
        rate = ms.lagged_treasury_rate(treasury, d)
        if not vols["ok"] or not rate["ok"]:
            log["exclusion_reason"] = "inputs_unavailable:" + ";".join(x["reason"] for x in (vols, rate) if not x["ok"])
            continue
        div = st.normalised_ttm_dividends(ti.dividends, ti.splits, d)
        q = math.log(1.0 + div["total"] / spot)
        t_years = ms.expiry_years(d, sel["expiry"])
        exdiv_flag = ms.ex_dividend_in_window(ti.dividends, d, sel["expiry"])
        mids = {cp: 0.5 * (sel["legs"][cp]["bid"] + sel["legs"][cp]["ask"]) if cp in valid_types else None
                for cp in ("call", "put")}
        basis = verify_split_basis(spot, sel["strike"], mids["call"], mids["put"], t_years, rate["r"],
                                   [r for r, x in zip(future_ratios_all, split_dates) if x > d])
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
    return st.TickerRun(t, results, pd.DataFrame(log_rows, columns=LOG_COLUMNS), calib, counts, notes, n_collision)


# --------------------------------------------------------------------------------------
# Regression guards (M1B SPY, M1C original_9 + SPY): fail loudly
# --------------------------------------------------------------------------------------
def m1c_regression_check(runs: Dict[str, st.TickerRun], m1c_results_csv: Optional[Path | str],
                         tol: float = M1D_REGRESSION_TOL) -> Dict[str, Any]:
    """Require the M1D rows of every retained M1C ticker (``original_9`` + SPY, when present in ``runs``) to equal the
    rows of ``outputs/m1c/m1c_contract_results.csv`` (max abs difference ``tol`` = 0.0).  ``RegressionError`` on drift."""
    if m1c_results_csv is None or not Path(m1c_results_csv).is_file():
        return {"status": "not_run", "reason": "M1C results CSV not provided or not found",
                "path": str(m1c_results_csv) if m1c_results_csv else None, "checks": []}
    with warnings.catch_warnings():     # newer pandas deprecate the argument (their default is already round-trip exact)
        warnings.simplefilter("ignore")
        ref = pd.read_csv(m1c_results_csv, float_precision="round_trip")
    checks = []
    for t in dd.ORIGINAL_9 + [dd.REFERENCE]:
        run = runs.get(t)
        if run is None:
            continue
        mine = run.results
        theirs = ref[ref["ticker"] == t]
        if len(mine) == 0 and len(theirs) == 0:
            continue
        c = st._compare_frames(mine, theirs, tol, tol, f"{m1c_results_csv}:{t}")
        c["ticker"] = t
        checks.append(c)
    bad = [c for c in checks if not c["match"] or (c.get("max_abs_diff") or 0.0) > tol]
    out = {"status": "match" if not bad else "MISMATCH", "path": str(m1c_results_csv), "tolerance": tol,
           "tickers_checked": [c["ticker"] for c in checks],
           "max_abs_diff": max([c.get("max_abs_diff") or 0.0 for c in checks], default=0.0), "checks": checks}
    if bad:
        raise RegressionError("M1D original_9/SPY rows do not reproduce M1C outputs: " + json.dumps(bad, default=str))
    return out


# --------------------------------------------------------------------------------------
# Bootstrap helpers (joint calendar-week circular moving-block; M1C machinery)
# --------------------------------------------------------------------------------------
def eq_weight_stats(C: np.ndarray, Dz: np.ndarray, M: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-ticker-weight mean, pooled mean and #valid stocks per replicate for week multiplicities ``C`` (R x W).

    ``Dz`` (W x S) holds ``D`` (NaN -> 0); ``M`` (W x S) marks the usable ticker-weeks.  A stock with no resampled usable week
    drops out of that replicate's equal weighting."""
    Mf = M.astype(float)
    n = C @ Mf
    s = C @ (Dz * Mf)
    valid = n > 0
    mean_i = np.where(valid, s / np.where(valid, n, 1.0), 0.0)
    k = valid.sum(axis=1)
    tot = n.sum(axis=1)
    nan = np.full(len(C), np.nan)
    eq = np.where(k > 0, (mean_i * valid).sum(axis=1) / np.maximum(k, 1), nan)
    pooled = np.where(tot > 0, s.sum(axis=1) / np.maximum(tot, 1.0), nan)
    return eq, pooled, k


def boot_summary(obs: Optional[float], stat_fn: Callable[[np.ndarray], np.ndarray], cache: st._CountsCache,
                 blocks: Sequence[int] = SENSITIVITY_BLOCKS, primary: int = PRIMARY_BLOCK
                 ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[float]]:
    """``(primary_inference, sensitivity_list, P(boot >= 0))`` for statistic ``stat_fn(C)`` at point estimate ``obs``."""
    obs = None if obs is None or not math.isfinite(obs) else float(obs)
    prim: Dict[str, Any] = {}
    sens: List[Dict[str, Any]] = []
    pge: Optional[float] = None
    for L in sorted(set(blocks) | {primary}):
        if L not in blocks and L != primary:
            continue
        b = np.asarray(stat_fn(cache.get(L)), float)
        inf = st._infer(obs, b, L, cache.r, cache.seed)
        if L in blocks:
            sens.append(inf)
        if L == primary:
            prim = inf
            bb = b[~np.isnan(b)]
            pge = float(np.mean(bb >= 0.0)) if len(bb) and obs is not None else None
    return prim, sens, pge


def _slim(inf: Dict[str, Any]) -> Dict[str, Any]:
    return {"block_length": inf["block_length"], "ci95_low": inf["ci95_low"], "ci95_high": inf["ci95_high"],
            "bootstrap_se": inf["bootstrap_se"], "p_two_sided": inf["p_value_two_sided"],
            "p_directional_lt_zero": inf["p_value_one_sided_negative"], "n_valid_resamples": inf["n_valid_resamples"]}


def sparsity_flags(n_stocks: int, ticker_weeks: int, cal_weeks: int, max_share: Optional[float],
                   min_ticker_weeks: Optional[int]) -> List[str]:
    flags: List[str] = []
    if ticker_weeks == 0:
        flags.append("no_observations")
    if n_stocks < FLAG_MIN_STOCKS:
        flags.append(f"sparse_stocks(<{FLAG_MIN_STOCKS})")
    if ticker_weeks < FLAG_MIN_TICKER_WEEKS:
        flags.append(f"sparse_ticker_weeks(<{FLAG_MIN_TICKER_WEEKS})")
    if cal_weeks < FLAG_MIN_CAL_WEEKS:
        flags.append(f"sparse_calendar_weeks(<{FLAG_MIN_CAL_WEEKS})")
    if max_share is not None and max_share > FLAG_MAX_SHARE:
        flags.append("concentrated_single_ticker(>50pct)")
    if min_ticker_weeks is not None and min_ticker_weeks < FLAG_MIN_PER_TICKER:
        flags.append("min_ticker_weeks_below_5")
    return flags


# --------------------------------------------------------------------------------------
# Cohort x bucket cells
# --------------------------------------------------------------------------------------
@dataclass
class Frame:
    """Everything the inference needs, on the 96-week master grid."""
    panel: st.Panel
    bmat: np.ndarray
    Dz: np.ndarray
    scores: pd.DataFrame
    results: pd.DataFrame
    cache: st._CountsCache
    blocks: Tuple[int, ...] = SENSITIVITY_BLOCKS

    @property
    def ones(self) -> np.ndarray:
        return np.ones((1, len(self.panel.weeks)))

    def cols(self, tickers: Sequence[str]) -> np.ndarray:
        s = set(tickers)
        return np.array([t in s for t in self.panel.tickers], dtype=bool)


def bucket_cell(fr: Frame, cohort: str, bucket: str) -> Dict[str, Any]:
    """All pre-registered statistics of one ``(cohort, bucket)`` cell."""
    tickers = dd.COHORTS[cohort]
    panel, bi = fr.panel, BUCKET_NAMES.index(bucket)
    M = panel.paired & (fr.bmat == bi) & fr.cols(tickers)[None, :]
    n_j = M.sum(axis=0)
    contrib = [panel.tickers[j] for j in range(len(panel.tickers)) if n_j[j] > 0]
    tw = int(n_j.sum())
    cal = int(M.any(axis=1).sum())
    max_share = float(n_j.max() / tw) if tw else None
    min_tw = int(n_j[n_j > 0].min()) if tw else None
    obs_eq, obs_pool, k = eq_weight_stats(fr.ones, fr.Dz, M)
    eq = float(obs_eq[0]) if k[0] > 0 else None
    cell: Dict[str, Any] = {
        "cohort": cohort, "bucket": bucket, "n_contributing_stocks": len(contrib),
        "contributing_tickers": contrib, "n_paired_ticker_weeks": tw, "n_calendar_weeks": cal,
        "max_single_ticker_share": max_share, "min_ticker_weeks": min_tw, "mean_D_eq_wt_bps": eq,
        "mean_D_pooled_bps": float(obs_pool[0]) if tw else None,
        "per_stock_ticker_weeks": {panel.tickers[j]: int(n_j[j]) for j in range(len(panel.tickers)) if n_j[j] > 0},
        "per_stock_mean_D_bps": {}, "primary_block": PRIMARY_BLOCK, "exploratory": False}
    sc = fr.scores
    sel = sc[sc["ticker"].isin(contrib) & (sc["bucket"] == bucket)] if tw else sc.iloc[0:0]
    for t, g in sel.groupby("ticker"):
        cell["per_stock_mean_D_bps"][t] = float(g["D_bps"].mean())
    wins = sum(1 for x in sel["D_bps"] if st.classify_winner(float(x)) == "20d")
    losses = sum(1 for x in sel["D_bps"] if st.classify_winner(float(x)) == "60d")
    cell.update(wins_20d=wins, losses_20d=losses, ties=int(len(sel)) - wins - losses,
                pct_wins_20d=float(100.0 * wins / len(sel)) if len(sel) else None)
    legs = fr.results.merge(sel[["ticker", "date"]], on=["ticker", "date"]) if len(sel) else fr.results.iloc[0:0]
    for w in ms.VOL_WINDOWS:
        a = legs[f"abs_err_{w}d"].to_numpy(float)
        cell[f"mae_{w}d_usd"] = float(a.mean()) if len(a) else None
        cell[f"mae_{w}d_bps"] = float(np.mean(a / legs["spot"].to_numpy(float)) * 1e4) if len(a) else None
    prim, sens, pge = boot_summary(eq, lambda C: eq_weight_stats(C, fr.Dz, M)[0], fr.cache, fr.blocks)
    cell.update(ci95_low=prim.get("ci95_low"), ci95_high=prim.get("ci95_high"), bootstrap_se=prim.get("bootstrap_se"),
                p_two_sided=prim.get("p_value_two_sided"), p_directional_lt_zero=prim.get("p_value_one_sided_negative"),
                p_boot_ge_zero=pge, n_valid_resamples=prim.get("n_valid_resamples"),
                block_length_sensitivity=[_slim(s) for s in sens],
                flags=sparsity_flags(len(contrib), tw, cal, max_share, min_tw))
    return cell


def bucket_summary(fr: Frame) -> List[Dict[str, Any]]:
    return [bucket_cell(fr, c, b) for c in dd.COHORT_ORDER for b in BUCKET_NAMES]


def _band(inf: Dict[str, Any]) -> Dict[str, Any]:
    lo, hi = inf.get("ci95_low"), inf.get("ci95_high")
    return {"ci95_low": lo, "ci95_high": hi, "ci_width": (hi - lo) if lo is not None and hi is not None else None,
            "bootstrap_se": inf.get("bootstrap_se"), "p_two_sided": inf.get("p_value_two_sided"),
            "p_directional_lt_zero": inf.get("p_value_one_sided_negative")}


# --------------------------------------------------------------------------------------
# Secondary: within-stock 40-60% -> 60%+ step contrast
# --------------------------------------------------------------------------------------
def step_contrast(fr: Frame, cohort: str) -> Dict[str, Any]:
    """``contrast_i = mean_60plus - mean_40_60`` for stocks observed in both buckets, equal-weighted (M1C machinery)."""
    panel = fr.panel
    lo, hi = BUCKET_NAMES.index(STEP_FROM), BUCKET_NAMES.index(STEP_TO)
    in_pair = (fr.bmat == lo) | (fr.bmat == hi)
    paired = panel.paired & in_pair & fr.cols(dd.COHORTS[cohort])[None, :]
    test = st.regime_contrast_test(panel, fr.bmat == hi, fr.cache, paired, blocks=fr.blocks, primary_block=PRIMARY_BLOCK,
                                   label=f"SECONDARY step contrast {STEP_FROM} -> {STEP_TO} ({cohort})")
    out: Dict[str, Any] = {"cohort": cohort, "from_bucket": STEP_FROM, "to_bucket": STEP_TO,
                           "n_qualifying_stocks": test["n_stocks_with_both_regimes"],
                           "qualifying_tickers": test["stocks_with_both_regimes"],
                           "stocks_missing_a_bucket": test["stocks_missing_a_regime"],
                           "n_paired_ticker_weeks": test["n_paired_ticker_weeks"], "per_stock": {}, "exploratory": False}
    for t, ps in test["per_stock"].items():
        out["per_stock"][t] = {"n_weeks_from": ps["n_low"], "n_weeks_to": ps["n_high"], "mean_D_from_bps": ps["mean_low"],
                               "mean_D_to_bps": ps["mean_high"], "contrast_bps": ps["contrast"]}
    if "bootstrap_primary" not in test:
        out.update(contrast_mean_bps=None, ci95_low=None, ci95_high=None, bootstrap_se=None, p_two_sided=None,
                   p_directional_lt_zero=None, block_length_sensitivity=[],
                   note=test.get("note", "no qualifying stocks"))
        return out
    b = test["bootstrap_primary"]
    out.update(contrast_mean_bps=test["contrast_mean"], mean_D_to_bps=test["high_mean"], mean_D_from_bps=test["low_mean"],
               ci95_low=b["ci95_low"], ci95_high=b["ci95_high"], bootstrap_se=b["bootstrap_se"],
               p_two_sided=b["p_value_two_sided"], p_directional_lt_zero=b["p_value_one_sided_negative"],
               block_length_sensitivity=[_slim({**s, "block_length": s["block_length"]}) for s in
                                         test["block_length_sensitivity"]])
    return out


# --------------------------------------------------------------------------------------
# Leave-one-stock-out influence
# --------------------------------------------------------------------------------------
def _loo_row(analysis: str, cohort: str, omitted: str, remaining: Sequence[str], est: Optional[float],
             inf: Dict[str, Any], full: Optional[float]) -> Dict[str, Any]:
    row = {"analysis": analysis, "cohort": cohort, "omitted_ticker": omitted, "n_stocks": len(remaining),
           "remaining_tickers": list(remaining), "estimate_bps": est,
           "delta_vs_full_bps": (est - full) if est is not None and full is not None else None}
    row.update(_band(inf))
    return row


def leave_one_out_m1c(fr: Frame, medians: Dict[str, Optional[float]]) -> List[Dict[str, Any]]:
    """Leave each ``original_9`` stock out of (a) the M1C primary within-stock high-vs-low contrast
    (``vol_120d > 2022-03-01..2024-02-29`` median) and (b) the M1C across-stock overall equal-weight mean ``D``."""
    panel = fr.panel
    o9 = [t for t in dd.ORIGINAL_9 if t in panel.tickers]
    have_m = np.array([medians.get(t) is not None for t in panel.tickers], dtype=bool)
    m_i = np.array([medians[t] if medians.get(t) is not None else np.nan for t in panel.tickers], float)
    high = panel.vol120 > np.where(have_m, m_i, np.inf)[None, :]
    base_cols = fr.cols(o9)
    rows: List[Dict[str, Any]] = []
    full_a = full_b = None
    for omitted in ["none"] + o9:
        cols = base_cols & ~fr.cols([omitted]) if omitted != "none" else base_cols
        remaining = [t for t in o9 if t != omitted]
        # (a) primary within-stock high-vs-low contrast
        pa = panel.paired & have_m[None, :] & cols[None, :]
        test = st.regime_contrast_test(panel, high, fr.cache, pa, blocks=(PRIMARY_BLOCK,), primary_block=PRIMARY_BLOCK)
        est_a = test.get("contrast_mean")
        inf_a = test.get("bootstrap_primary", {}) if est_a is not None else {}
        if omitted == "none":
            full_a = est_a
        rows.append(_loo_row("m1c_primary_high_minus_low_contrast", "original_9", omitted,
                             test["stocks_with_both_regimes"], est_a, inf_a, full_a))
        # (b) across-stock overall mean D
        Mb = panel.paired & have_m[None, :] & cols[None, :]
        o, _, k = eq_weight_stats(fr.ones, fr.Dz, Mb)
        est_b = float(o[0]) if k[0] > 0 else None
        pr, _, _ = boot_summary(est_b, lambda C: eq_weight_stats(C, fr.Dz, Mb)[0], fr.cache, (PRIMARY_BLOCK,))
        if omitted == "none":
            full_b = est_b
        rows.append(_loo_row("m1c_overall_mean_D", "original_9", omitted,
                             [panel.tickers[j] for j in range(len(panel.tickers)) if Mb[:, j].any()], est_b, pr, full_b))
    return rows


def leave_one_out_60plus(fr: Frame, cohorts: Sequence[str] = ("additional_6", "combined_15")) -> List[Dict[str, Any]]:
    """M1D ``60%+`` equal-weight mean ``D`` leaving each contributing stock out (needs >= 2 contributing stocks)."""
    panel, bi = fr.panel, BUCKET_NAMES.index(TOP_BUCKET)
    rows: List[Dict[str, Any]] = []
    for cohort in cohorts:
        cols = fr.cols(dd.COHORTS[cohort])
        M = panel.paired & (fr.bmat == bi) & cols[None, :]
        contrib = [panel.tickers[j] for j in range(len(panel.tickers)) if M[:, j].any()]
        if len(contrib) < 2:
            continue
        full = None
        for omitted in ["none"] + contrib:
            Mo = M & ~fr.cols([omitted])[None, :] if omitted != "none" else M
            o, _, k = eq_weight_stats(fr.ones, fr.Dz, Mo)
            est = float(o[0]) if k[0] > 0 else None
            pr, _, _ = boot_summary(est, lambda C, Mo=Mo: eq_weight_stats(C, fr.Dz, Mo)[0], fr.cache, (PRIMARY_BLOCK,))
            if omitted == "none":
                full = est
            rows.append(_loo_row("at_least_60pct_mean_D", cohort, omitted, [t for t in contrib if t != omitted], est, pr, full))
    return rows


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------
def ticker_summary_table(runs: Dict[str, st.TickerRun], scores: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        run = runs[t]
        res, log = run.results, run.log
        sc = scores[scores["ticker"] == t]
        in_cohort = t != dd.REFERENCE
        rec: Dict[str, Any] = {
            "ticker": t, "cohort": dd.COHORT_OF[t], "group": dd.GROUP_OF[t], "is_reference": t == dd.REFERENCE,
            "in_equity_cohorts": in_cohort, "n_scheduled_weeks": int(len(log)), "n_paired_dates": int(len(sc)),
            "n_single_leg_dates": int((log["status"] == "partial_single_leg").sum()),
            "n_excluded_dates": int((log["status"] == "excluded").sum()), "n_contract_rows": int(len(res)),
            "pre_study_median_vol120": run.calibration.get("median"),
            "mean_D_bps": float(sc["D_bps"].mean()) if len(sc) else None,
            "median_D_bps": float(sc["D_bps"].median()) if len(sc) else None,
            "mean_vol120_study": float(sc["vol_120d"].mean()) if len(sc) else None,
            "max_vol120_study": float(sc["vol_120d"].max()) if len(sc) else None,
            "status": "ok" if len(sc) else ("no_paired_weeks" if len(res) else "no_data"),
        }
        n20 = int((sc["D_bps"] < -TIE_EPS_BPS).sum())
        n60 = int((sc["D_bps"] > TIE_EPS_BPS).sum())
        rec.update(n_weeks_favoring_20d=n20 if len(sc) else None, n_weeks_favoring_60d=n60 if len(sc) else None,
                   n_weeks_tied=int(len(sc)) - n20 - n60 if len(sc) else None,
                   pct_weeks_favoring_20d=float(100.0 * n20 / len(sc)) if len(sc) else None)
        for w in ms.VOL_WINDOWS:
            em = ms.estimator_metrics(res, w)
            rec.update({f"mae_{w}d_usd": em["mae_usd"], f"mae_{w}d_bps_of_spot": em["mae_bps_of_spot"]})
        for b in BUCKET_NAMES:
            g = sc[sc["bucket"] == b] if in_cohort else sc.iloc[0:0]
            rec[f"n_weeks_{b}"] = int(len(g)) if in_cohort else None
            rec[f"mean_D_{b}_bps"] = float(g["D_bps"].mean()) if len(g) else None
        rows.append(rec)
    return pd.DataFrame(rows)


def coverage_table(runs: Dict[str, st.TickerRun], inputs: M1CInputs, tickers: Sequence[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        run, ti = runs[t], inputs.tickers[t]
        log = run.log
        reasons = log.loc[log["exclusion_reason"] != "", "exclusion_reason"].str.split(":").str[0].value_counts().to_dict()
        have = sorted(log.loc[log["status"] != "excluded", "scheduled_date"].dropna())
        basis = log["split_basis_status"].value_counts().to_dict()
        n_sched = int(len(log))
        n_paired = int((log["status"] == "ok").sum())
        rows.append({
            "ticker": t, "cohort": dd.COHORT_OF[t], "group": dd.GROUP_OF[t], "is_reference": t == dd.REFERENCE,
            "options_cache_present": ti.options is not None, "bars_raw_present": ti.raw_bars is not None,
            "bars_adj_all_present": ti.adj_bars is not None, "n_scheduled_weeks": n_sched,
            "n_dates_both_legs_valid": n_paired, "n_dates_single_leg": int((log["status"] == "partial_single_leg").sum()),
            "n_dates_excluded": int((log["status"] == "excluded").sum()), "n_contract_rows": int(len(run.results)),
            "paired_coverage_pct": round(100.0 * n_paired / n_sched, 2) if n_sched else 0.0,
            "first_date_with_quotes": have[0] if have else None, "last_date_with_quotes": have[-1] if have else None,
            "n_option_rows_loaded": run.chain_counts["n_option_rows_loaded"],
            "n_excluded_other_symbol_rows": run.chain_counts["n_excluded_other_symbol"],
            "n_excluded_adjusted_root_rows": run.chain_counts["n_excluded_adjusted_or_other_root"],
            "n_duplicate_key_rows": run.chain_counts["n_duplicate_key_rows"],
            "n_duplicate_collision_legs": run.n_duplicate_collision_legs,
            "n_dividends": int(len(ti.dividends)), "n_splits": int(len(ti.splits)),
            "splits": ";".join(f"{r.ex_date.isoformat()}:x{r.ratio:g}" for r in ti.splits.itertuples(index=False)),
            "n_split_basis_flagged_dates": int(sum(v for k, v in basis.items() if str(k).startswith("flag_"))),
            "split_basis_status_counts": json.dumps(basis, sort_keys=True),
            "pre_study_median_vol120": run.calibration.get("median"),
            "pre_study_n_sessions": run.calibration.get("n_sessions", 0),
            "exclusion_reason_counts": json.dumps(reasons, sort_keys=True), "notes": ";".join(run.notes)})
    return pd.DataFrame(rows)


def _flat_cells(cells: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for c in cells:
        r = dict(c)
        r["contributing_tickers"] = ",".join(c["contributing_tickers"])
        r["flags"] = ";".join(c["flags"])
        r["block_length_sensitivity"] = json.dumps(c["block_length_sensitivity"])
        r["per_stock_ticker_weeks"] = json.dumps(c["per_stock_ticker_weeks"], sort_keys=True)
        r["per_stock_mean_D_bps"] = json.dumps(c["per_stock_mean_D_bps"], sort_keys=True)
        rows.append(r)
    cols = ["cohort", "bucket", "n_contributing_stocks", "contributing_tickers", "n_paired_ticker_weeks", "n_calendar_weeks",
            "max_single_ticker_share", "min_ticker_weeks", "mean_D_eq_wt_bps", "mean_D_pooled_bps", "mae_20d_usd",
            "mae_60d_usd", "mae_20d_bps", "mae_60d_bps", "wins_20d", "losses_20d", "ties", "pct_wins_20d", "ci95_low",
            "ci95_high", "bootstrap_se", "p_two_sided", "p_directional_lt_zero", "p_boot_ge_zero",
            "block_length_sensitivity", "flags", "primary_block", "exploratory", "per_stock_ticker_weeks",
            "per_stock_mean_D_bps"]
    return pd.DataFrame(rows, columns=cols)


def _flat_steps(steps: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for s in steps:
        rows.append({"level": "cohort", "cohort": s["cohort"], "ticker": "", "n_qualifying_stocks": s["n_qualifying_stocks"],
                     "qualifying_tickers": ",".join(s["qualifying_tickers"]), "n_weeks_from": None, "n_weeks_to": None,
                     "mean_D_from_bps": s.get("mean_D_from_bps"), "mean_D_to_bps": s.get("mean_D_to_bps"),
                     "contrast_bps": s["contrast_mean_bps"], "ci95_low": s["ci95_low"], "ci95_high": s["ci95_high"],
                     "bootstrap_se": s["bootstrap_se"], "p_two_sided": s["p_two_sided"],
                     "p_directional_lt_zero": s["p_directional_lt_zero"],
                     "block_length_sensitivity": json.dumps(s["block_length_sensitivity"]),
                     "stocks_missing_a_bucket": json.dumps(s["stocks_missing_a_bucket"], sort_keys=True)})
        for t, ps in s["per_stock"].items():
            rows.append({"level": "stock", "cohort": s["cohort"], "ticker": t, "n_weeks_from": ps["n_weeks_from"],
                         "n_weeks_to": ps["n_weeks_to"], "mean_D_from_bps": ps["mean_D_from_bps"],
                         "mean_D_to_bps": ps["mean_D_to_bps"], "contrast_bps": ps["contrast_bps"]})
    return pd.DataFrame(rows, columns=[
        "level", "cohort", "ticker", "n_qualifying_stocks", "qualifying_tickers", "n_weeks_from", "n_weeks_to",
        "mean_D_from_bps", "mean_D_to_bps", "contrast_bps", "ci95_low", "ci95_high", "bootstrap_se", "p_two_sided",
        "p_directional_lt_zero", "block_length_sensitivity", "stocks_missing_a_bucket"])


LOO_COLUMNS = ["analysis", "cohort", "omitted_ticker", "n_stocks", "remaining_tickers", "estimate_bps", "delta_vs_full_bps",
               "ci95_low", "ci95_high", "ci_width", "bootstrap_se", "p_two_sided", "p_directional_lt_zero"]


def _flat_loo(rows: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    out = [{**r, "remaining_tickers": ",".join(r["remaining_tickers"])} for r in rows]
    return pd.DataFrame(out, columns=LOO_COLUMNS)


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
@dataclass
class M1DOutput:
    results: pd.DataFrame
    log: pd.DataFrame
    summary: Dict[str, Any]
    ticker_summary: pd.DataFrame
    coverage: pd.DataFrame
    bucket_summary: pd.DataFrame
    step_contrast: pd.DataFrame
    loo_m1c: pd.DataFrame
    loo_60plus: pd.DataFrame
    scores: pd.DataFrame
    cells: List[Dict[str, Any]] = field(default_factory=list)


def _fmt(x: Optional[float], nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:+.{nd}f}"


def _cell(cells: Sequence[Dict[str, Any]], cohort: str, bucket: str) -> Dict[str, Any]:
    return next(c for c in cells if c["cohort"] == cohort and c["bucket"] == bucket)


def _interpretation(primary: Dict[str, Any]) -> str:
    r = primary["result"]
    if r["mean_D_eq_wt_bps"] is None:
        return ("No additional_6 stock has a paired week with trailing 120d volatility >= 60%: the primary question cannot be "
                "answered from this sample.")
    excl = r["ci95_low"] is not None and (r["ci95_low"] > 0 or r["ci95_high"] < 0)
    txt = (f"additional_6 in the >=60% bucket (equal weight over {r['n_contributing_stocks']} stocks "
           f"{r['contributing_tickers']}, {r['n_paired_ticker_weeks']} paired ticker-weeks over {r['n_calendar_weeks']} "
           f"calendar weeks): mean D = {r['mean_D_eq_wt_bps']:+.2f} bps (negative = 20d closer to the mid), joint week-block "
           f"bootstrap 95% CI [{_fmt(r['ci95_low'])}, {_fmt(r['ci95_high'])}] (L={r['primary_block']}), two-sided "
           f"p={_fmt(r['p_two_sided'], 3).lstrip('+')}, directional p(mu<0)={_fmt(r['p_directional_lt_zero'], 3).lstrip('+')}. "
           f"The CI {'excludes' if excl else 'does not exclude'} zero. ")
    if r["flags"]:
        txt += f"Sample flags: {', '.join(r['flags'])}. "
    txt += ("This is a European BSM benchmark for American-style options priced with historical (not implied) volatility "
            "against EOD quotes of unknown timestamp over ~2 years of weekly dates; it is not a mispricing or tradability "
            "claim. Any subgroup or threshold chosen after viewing these outputs is exploratory (post-hoc).")
    return txt


def run_study(inputs: M1CInputs, bridge: Any, source: str, tickers: Optional[Sequence[str]] = None,
              resamples: int = BOOT_RESAMPLES, schedule: Optional[List[Dict[str, Any]]] = None,
              m1b_results_csv: Optional[Path | str] = None, m1c_results_csv: Optional[Path | str] = None) -> M1DOutput:
    tickers = list(tickers) if tickers else list(inputs.tickers)
    schedule = schedule if schedule is not None else ms.weekly_schedule()
    runs: Dict[str, st.TickerRun] = {}
    for t in tickers:
        ti = inputs.tickers.get(t) or TickerInputs(t, dd.GROUP_OF[t], notes=["ticker_not_loaded"])
        inputs.tickers.setdefault(t, ti)
        runs[t] = run_ticker(ti, inputs.treasury, bridge, source, schedule)
    # --- regression guards (raise RegressionError on any drift)
    spy_check: Dict[str, Any] = {"status": "not_run", "reason": "SPY not in --tickers or SPY inputs missing"}
    if dd.REFERENCE in runs:
        spy = inputs.tickers[dd.REFERENCE]
        if spy.options is not None and spy.raw_bars is not None and spy.adj_bars is not None:
            spy_check = st.spy_regression_check(spy, inputs.treasury, bridge, runs[dd.REFERENCE].results, source, schedule,
                                                m1b_results_csv)
    m1c_check = m1c_regression_check(runs, m1c_results_csv)
    # --- panel
    stocks = [t for t in tickers if t != dd.REFERENCE]
    parts = [runs[t].results for t in tickers if len(runs[t].results)]
    results = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RESULT_COLUMNS)
    log = pd.concat([runs[t].log for t in tickers], ignore_index=True)
    weeks = [r["week_wednesday"].isoformat() for r in schedule]
    scores = st.paired_scores(results)
    scores = scores.assign(bucket=[classify_bucket(v) for v in scores["vol_120d"]])
    stock_scores = scores[scores["ticker"].isin(stocks)]
    panel = st.build_panel(stock_scores, stocks, weeks)
    cache = st._CountsCache(len(weeks), resamples, BOOT_SEED)
    fr = Frame(panel, bucket_matrix(panel.vol120), np.nan_to_num(panel.D), stock_scores, results[results["ticker"].isin(stocks)]
               if len(results) else results, cache)
    cells = bucket_summary(fr)
    steps = [step_contrast(fr, c) for c in dd.COHORT_ORDER]
    medians = {t: runs[t].calibration.get("median") for t in stocks}
    loo_a = leave_one_out_m1c(fr, medians)
    loo_b = leave_one_out_60plus(fr)
    tsum = ticker_summary_table(runs, scores, tickers)
    cov = coverage_table(runs, inputs, tickers)
    bdf, sdf, ldf_a, ldf_b = _flat_cells(cells), _flat_steps(steps), _flat_loo(loo_a), _flat_loo(loo_b)
    primary = {
        "pre_registered": True, "hypothesis": "H1: equal-ticker-weight mean D < 0 (20d closer to the mid) for additional_6 "
                                              "when trailing 120d vol >= 60%",
        "cohort": "additional_6", "bucket": TOP_BUCKET, "result": _cell(cells, "additional_6", TOP_BUCKET),
        "comparison": {c: _cell(cells, c, TOP_BUCKET) for c in ("original_9", "combined_15")}}
    r = primary["result"]
    primary["point_estimate_supports_h1"] = r["mean_D_eq_wt_bps"] is not None and r["mean_D_eq_wt_bps"] < 0
    primary["ci_excludes_zero"] = (r["ci95_low"] is not None and (r["ci95_low"] > 0 or r["ci95_high"] < 0))
    reason_counts = log.loc[log["exclusion_reason"] != "", "exclusion_reason"].str.split(":").str[0].value_counts().to_dict()
    summary: Dict[str, Any] = {
        "benchmark_label": BENCHMARK_LABEL, "source": source, "provenance": {"source": source, **inputs.provenance},
        "config": {
            "tickers": tickers, "cohorts": {k: list(v) for k, v in dd.COHORTS.items()}, "reference_ticker": dd.REFERENCE,
            "reference_excluded_from_cohorts": True, "groups": {t: dd.GROUP_OF[t] for t in tickers},
            "schedule": f"every Wednesday {ms.SCHEDULE_START}..{ms.SCHEDULE_END}; holiday/13:00 ET early close -> preceding full session",
            "tie_tolerance_bps": TIE_EPS_BPS, "n_scheduled_weeks": len(weeks), "dte_window_days": [ms.DTE_MIN, ms.DTE_MAX],
            "dte_target": ms.DTE_TARGET, "min_mid": ms.MIN_MID, "max_relative_spread": ms.MAX_REL_SPREAD,
            "vol_windows": list(ms.VOL_WINDOWS),
            "yardstick": "causal trailing 120-session annualised log-return vol (ddof=1, sqrt(252)), 121 contiguous NYSE closes < d",
            "buckets": {"below_20pct": "< 0.20", "20_to_40pct": "[0.20, 0.40)", "40_to_60pct": "[0.40, 0.60)",
                        "at_least_60pct": ">= 0.60"},
            "error_metric": "D = 1e4 * (|price20 - mid| - |price60 - mid|) / spot (bps); negative favours 20d",
            "weighting": "equal weight per contributing stock (>= 1 paired week in the cohort x bucket)",
            "bootstrap": {"type": "joint calendar-week circular moving-block", "resamples": resamples, "seed": BOOT_SEED,
                          "primary_block": PRIMARY_BLOCK, "sensitivity_blocks": list(SENSITIVITY_BLOCKS),
                          "grid_weeks": len(weeks)},
            "basis_safety": {"spot": "adjustment=raw close of session d", "vols": "adjustment=all closes strictly < d",
                             "splits": "split kinds + stock_dividends (new/old or 1+rate), de-duplicated; basis check vs "
                                       "individual and cumulative future split products",
                             "tolerance": BASIS_TOL},
            "exploratory_guardrail": "post-hoc thresholds/subgroups must be tagged exploratory=true; none are computed here",
            "quote_timestamps": "unknown in the EOD archive (last_quote_time='unknown', quote_age_seconds=None)"},
        "counts": {"n_contract_rows": int(len(results)), "exclusion_reasons": reason_counts,
                   "per_ticker": {t: {"paired_dates": int((runs[t].log["status"] == "ok").sum()),
                                      "single_leg_dates": int((runs[t].log["status"] == "partial_single_leg").sum()),
                                      "excluded_dates": int((runs[t].log["status"] == "excluded").sum()),
                                      "standard_contract_exclusions": runs[t].chain_counts} for t in tickers}},
        "regression": {"m1b_spy": spy_check, "m1c_original_9_and_spy": m1c_check},
        "pre_study_medians": {t: runs[t].calibration for t in stocks},
        "bucket_summary": cells, "primary_question": primary, "secondary_step_contrast": steps,
        "leave_one_out_m1c": loo_a, "leave_one_out_60plus": loo_b,
        "ticker_summary": json.loads(tsum.to_json(orient="records")),
        "stocks_without_data": [t for t in stocks if runs[t].results.empty],
    }
    summary["interpretation"] = _interpretation(primary)
    return M1DOutput(results, log, summary, tsum, cov, bdf, sdf, ldf_a, ldf_b, scores, cells)


# --------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------
def _tag(source: str) -> str:
    return "OFFLINE FIXTURE (synthetic, not market data)" if source == "offline_fixture" else f"stock EOD quotes ({source})"


def _bar_ci(ax, x: float, y: Optional[float], lo: Optional[float], hi: Optional[float], width: float, color: str,
            label: Optional[str] = None) -> None:
    if y is None:
        ax.annotate("n/a", (x, 0), ha="center", va="bottom", fontsize=7, color="gray")
        return
    ax.bar(x, y, width, color=color, label=label, alpha=0.85)
    if lo is not None and hi is not None:
        ax.errorbar(x, y, yerr=[[max(y - lo, 0.0)], [max(hi - y, 0.0)]], color="k", capsize=2.5, lw=1.0)


def _opt_float(v: Any) -> Optional[float]:
    """``None`` for ``None`` / NaN / NA (object-dtype safe), else ``float(v)``."""
    return None if v is None or pd.isna(v) else float(v)


def _legend(ax) -> None:
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=7)


def write_charts(out: M1DOutput, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    s = out.summary
    tag = _tag(s["source"])
    colors = {"additional_6": "tab:red", "original_9": "tab:blue", "combined_15": "tab:gray"}
    # ---- chart 1: cohort x bucket mean D with CIs + per-stock 60%+ and step contrast
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    ax = axes[0]
    w = 0.26
    for ci, c in enumerate(dd.COHORT_ORDER):
        for bi, b in enumerate(BUCKET_NAMES):
            cell = _cell(out.cells, c, b)
            _bar_ci(ax, bi + (ci - 1) * w, cell["mean_D_eq_wt_bps"], cell["ci95_low"], cell["ci95_high"], w, colors[c])
            if cell["flags"] and cell["mean_D_eq_wt_bps"] is not None:
                ax.annotate("!", (bi + (ci - 1) * w, cell["ci95_high"] if cell["ci95_high"] is not None else 0), ha="center",
                            va="bottom", fontsize=8, color="darkorange")
    ax.axhline(0, color="k", lw=1.0)
    ax.legend(handles=[Patch(color=colors[c], label=c) for c in dd.COHORT_ORDER] +
                      [Line2D([0], [0], color="k", lw=1.0, label="zero (no 20d/60d difference)")], fontsize=7)
    ax.set_xticks(range(len(BUCKET_NAMES)), ["<20%", "20-40%", "40-60%", ">=60%"])
    ax.set_xlabel("trailing 120d volatility bucket (causal)")
    ax.set_ylabel("equal-stock-weight mean D (bps of spot)  [neg = 20d better]")
    ax.set_title("Mean D by cohort and volatility bucket (95% joint week-block CI; ! = sparsity flag; n/a = no stock)",
                 fontsize=9)
    ax = axes[1]
    stocks = [t for t in s["config"]["tickers"] if t != dd.REFERENCE]
    top = _cell(out.cells, "combined_15", TOP_BUCKET)["per_stock_mean_D_bps"]
    step = out.step_contrast
    step = step[(step["level"] == "stock") & (step["cohort"] == "combined_15")].set_index("ticker")["contrast_bps"].to_dict() \
        if len(step) else {}
    stocks = [t for t in stocks if t in top or (t in step and _opt_float(step[t]) is not None)]      # stocks with any >=60% evidence
    x = np.arange(len(stocks))
    for i, t in enumerate(stocks):
        _bar_ci(ax, i - 0.2, top.get(t), None, None, 0.38, "tab:red")
        v = step.get(t)
        _bar_ci(ax, i + 0.2, _opt_float(v), None, None, 0.38, "tab:green")
    ax.axhline(0, color="k", lw=1.0)
    ax.set_xticks(x, stocks, rotation=45, fontsize=8)
    ax.set_ylabel("bps of spot")
    ax.set_title("Per stock with >=60% weeks: mean D and within-stock 40-60% -> >=60% step (n/a = not in both)", fontsize=9)
    ax.legend(handles=[Patch(color="tab:red", label="mean D in >=60% bucket"),
                       Patch(color="tab:green", label="step: mean(>=60%) - mean(40-60%)")], fontsize=7)
    if not stocks:
        ax.text(0.5, 0.5, "no stock has a week with trailing 120d vol >= 60%", ha="center", transform=ax.transAxes, fontsize=8)
    fig.suptitle(f"{BENCHMARK_LABEL}  [{tag}]  SPY reference excluded", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / "m1d_bucket_comparison.png", dpi=130)
    plt.close(fig)
    # ---- chart 2: leave-one-stock-out
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    ax = axes[0]
    a = out.loo_m1c[out.loo_m1c["analysis"] == "m1c_primary_high_minus_low_contrast"].reset_index(drop=True)
    for i, r in a.iterrows():
        est, lo, hi = _opt_float(r["estimate_bps"]), _opt_float(r["ci95_low"]), _opt_float(r["ci95_high"])
        _bar_ci(ax, i, est, lo, hi, 0.6, "tab:purple" if r["omitted_ticker"] == "none" else "tab:blue")
    ax.axhline(0, color="k", lw=1.0, label="zero")
    ax.set_xticks(range(len(a)), ["all 9" if o == "none" else f"-{o}" for o in a["omitted_ticker"]], rotation=45, fontsize=8)
    ax.set_ylabel("M1C high-minus-low contrast (bps)")
    ax.set_title("M1C within-stock contrast, leave-one-stock-out (95% CI, L=6)", fontsize=9)
    _legend(ax)
    ax = axes[1]
    b = out.loo_60plus
    labels = []
    for ci, c in enumerate(("additional_6", "combined_15")):
        g = b[b["cohort"] == c].reset_index(drop=True)
        for i, r in g.iterrows():
            pos = len(labels) + 0
            _bar_ci(ax, pos, _opt_float(r["estimate_bps"]), _opt_float(r["ci95_low"]),
                    _opt_float(r["ci95_high"]), 0.7, colors[c])
            labels.append(f"{c[:3]}:" + ("all" if r["omitted_ticker"] == "none" else f"-{r['omitted_ticker']}"))
        labels.append("")
    ax.axhline(0, color="k", lw=1.0, label="zero")
    if not len(b):
        ax.text(0.5, 0.5, "no cohort has >= 2 stocks in the >=60% bucket", ha="center", transform=ax.transAxes, fontsize=8)
    ax.set_xticks(range(len(labels)), labels, rotation=60, fontsize=7)
    ax.set_ylabel(">=60% bucket mean D (bps)")
    ax.set_title("M1D >=60% mean D, leave-one-stock-out (red: additional_6, gray: combined_15; 95% CI, L=6)", fontsize=9)
    _legend(ax)
    fig.suptitle(f"{BENCHMARK_LABEL}  [{tag}]  SPY reference excluded", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / "m1d_leave_one_out.png", dpi=130)
    plt.close(fig)


def write_outputs(out: M1DOutput, output_dir: Path | str) -> Path:
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    out.results.to_csv(p / "m1d_contract_results.csv", index=False)
    out.log.to_csv(p / "m1d_schedule_log.csv", index=False)
    out.coverage.to_csv(p / "m1d_coverage_table.csv", index=False)
    out.ticker_summary.to_csv(p / "m1d_ticker_summary.csv", index=False)
    out.bucket_summary.to_csv(p / "m1d_bucket_summary.csv", index=False)
    out.step_contrast.to_csv(p / "m1d_step_contrast.csv", index=False)
    out.loo_m1c.to_csv(p / "m1d_leave_one_out_m1c.csv", index=False)
    out.loo_60plus.to_csv(p / "m1d_leave_one_out_60plus.csv", index=False)
    (p / "summary_metrics.json").write_text(json.dumps(st._clean(out.summary), indent=2), encoding="utf-8")
    write_charts(out, p)
    return p


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M1D: extreme-volatility extension (15 equities + SPY reference) vs European BSM.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--use-cache", action="store_true", help="read inputs cached under --data-dir (default mode)")
    mode.add_argument("--offline-fixture", action="store_true", help="committed synthetic fixture (source=offline_fixture)")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--options-dir", help="directory holding <TICKER>_options_*.parquet|csv for every ticker "
                                          "(default <data-dir>/m1c/options for original_9, <data-dir>/m1d/options for additional_6)")
    ap.add_argument("--output-dir", help="default outputs/m1d (outputs/m1d_offline for the fixture)")
    ap.add_argument("--tickers", help="comma-separated subset of the 15 equities + SPY (default: all 16)")
    ap.add_argument("--pricer-bin", help="path to bsm_pricer_cli (else QTLAB_PRICER_BIN / build\\Release)")
    ap.add_argument("--bootstrap-resamples", type=int, default=BOOT_RESAMPLES)
    ap.add_argument("--m1b-results", default="outputs/m1b/spy_m1b_contract_results.csv",
                    help="existing M1B SPY results CSV the SPY reference must reproduce ('none' to skip)")
    ap.add_argument("--m1c-results", default="outputs/m1c/m1c_contract_results.csv",
                    help="existing M1C results CSV that original_9 + SPY must reproduce ('none' to skip)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    tickers = dd.parse_tickers(args.tickers)
    bridge = PricerBridge(args.pricer_bin)
    sched_dates = [r["scheduled_date"] for r in ms.weekly_schedule() if r["scheduled_date"] is not None]
    if args.offline_fixture:
        from .m1d_fixture import load_offline_inputs

        inputs, source = load_offline_inputs(tickers), "offline_fixture"
    else:
        inputs, source = dd.load_inputs(args.data_dir, tickers, sched_dates, args.options_dir), "m1d_cache"
    out_dir = Path(args.output_dir) if args.output_dir else Path("outputs/m1d_offline" if args.offline_fixture else "outputs/m1d")
    skip = args.offline_fixture

    def _csv(v: str) -> Optional[str]:
        return None if skip or str(v).lower() == "none" else v

    out = run_study(inputs, bridge, source, tickers, args.bootstrap_resamples, m1b_results_csv=_csv(args.m1b_results),
                    m1c_results_csv=_csv(args.m1c_results))
    write_outputs(out, out_dir)
    s = out.summary
    print(f"{BENCHMARK_LABEL} | source={source}")
    print(f"regression vs M1B (SPY): {s['regression']['m1b_spy']['status']} | "
          f"vs M1C (original_9 + SPY): {s['regression']['m1c_original_9_and_spy']['status']}")
    for r in out.ticker_summary.itertuples(index=False):
        d = "n/a" if r.mean_D_bps is None or r.mean_D_bps != r.mean_D_bps else f"{r.mean_D_bps:+.2f}"
        print(f"  {r.ticker:5s} {r.group:16s} paired={r.n_paired_dates:3d} single={r.n_single_leg_dates:2d} "
              f"excl={r.n_excluded_dates:3d} meanD={d} bps status={r.status}")
    for c in out.cells:
        if c["bucket"] == TOP_BUCKET:
            print(f"  {c['cohort']:12s} >=60%: n_stocks={c['n_contributing_stocks']} weeks={c['n_paired_ticker_weeks']} "
                  f"meanD={_fmt(c['mean_D_eq_wt_bps'])} CI=[{_fmt(c['ci95_low'])},{_fmt(c['ci95_high'])}] "
                  f"p2={c['p_two_sided']} flags={';'.join(c['flags'])}")
    print(f"Interpretation: {s['interpretation']}")
    print(f"Outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
