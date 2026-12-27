"""M2A: American CRR early-exercise premium, implied volatility and the IV - RV60 spread on the cached M1B-M1D option legs.

Pre-registered in ``docs/m2a_spec.md`` (§3).  Every number is **descriptive of EOD option mids** and uses a continuous-``q``
CRR American tree and Brent implied volatility from the compiled ``bsm_pricer_cli --batch-stdin`` (C++); nothing here is a
mispricing, tradability or forward variance-risk-premium claim.  The "VRP" quantity is the backward-looking
**"IV - RV60 spread (VRP proxy)"** (implied volatility of the mid minus the causal trailing 60-session realised volatility).

Pipeline (``--use-cache``; zero network calls, no credentials)
  1. load the cached M1B/M1C/M1D inputs with the M1D loader and regenerate **all 16 tickers** with
     ``m1d_extreme_vol_study.run_ticker`` verbatim (European prices at sigma20/sigma60 come from ONE batch process);
  2. mandatory §3.8 regression checks (M1A SPY vol study, M1B, M1C, M1D tables, legacy-CLI == batch bitwise) at
     ``max_abs_diff = 0.0``; any drift raises :class:`RegressionError` BEFORE any M2A estimate is written;
  3. batch American prices (N = 100/200/500/1000 at sigma60), European and American IV of the mid, American price at the
     American IV; leg metrics of §3.3;
  4. cell summaries (§3.4/§3.5), joint calendar-week circular moving-block bootstrap (``_CountsCache(96, 10000, 20260301)``,
     L = 6 primary, L in {2,4,6,8,12} sensitivity), Holm-Bonferroni (m = 3) for H1-H3, IV exclusion table, charts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import subprocess
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import alpaca_client as ac
from . import m1b_data as md
from . import m1b_quotes_study as ms
from . import m1c_stocks_study as st
from . import m1d_data as dd
from . import m1d_extreme_vol_study as m1d
from . import volatility_study as vs
from .m1b_data import DataError
from .m1c_data import M1CInputs, TickerInputs
from .pricer_bridge import (IV_REASON_CODES, BatchPricerBridge, PricerBridge, PricerError, american_price_request,
                            european_price_request, iv_outcome, iv_request)

RegressionError = st.RegressionError

LABEL_VRP = "IV - RV60 spread (VRP proxy)"
BENCHMARK_LABEL = "American CRR tree + implied volatility vs EOD option mids (continuous-q, cached M1B-M1D legs)"
STEPS_PRIMARY = 500
CONV_STEPS = (100, 200, 500, 1000)
CONV_WARN_BPS = 0.05
BOOT_SEED, BOOT_RESAMPLES = st.BOOT_SEED, st.BOOT_RESAMPLES
PRIMARY_BLOCK, SENSITIVITY_BLOCKS = m1d.PRIMARY_BLOCK, m1d.SENSITIVITY_BLOCKS
ALPHA = 0.05
SPY_BARS_NAME = "SPY_1Day_sip_adj-all_2021-09-01_2026-02-28.json"
M1D_KEYS = ["ticker", "week_wednesday", "option_type"]

COHORT_ORDER = ("original_9", "additional_6", "combined_15", "SPY")
COHORT_TICKERS: Dict[str, List[str]] = {"original_9": list(dd.ORIGINAL_9), "additional_6": list(dd.ADDITIONAL_6),
                                        "combined_15": list(dd.COMBINED_15), "SPY": [dd.REFERENCE]}
BUCKETS = tuple(m1d.BUCKET_NAMES) + ("all",)
OPTION_TYPES = ("call", "put", "both")
DIVIDEND_CLASSES = ("dividend_staples_healthcare", "modest_dividend_tech", "zero_dividend_extension", "etf_reference")
DIVIDEND_CLASS_OF: Dict[str, str] = {
    **{t: "dividend_staples_healthcare" for t in ("PG", "KO", "PEP", "JNJ", "MRK", "ABBV")},
    **{t: "modest_dividend_tech" for t in ("NVDA", "MSFT", "AAPL")},
    **{t: "zero_dividend_extension" for t in ("AMD", "TSLA", "COIN", "PLTR", "MSTR", "MARA")},
    dd.REFERENCE: "etf_reference"}

# (metric, sample): sample in all | iv_amer_sample | iv_euro_sample | iv_common_sample
CELL_METRICS: Tuple[Tuple[str, str], ...] = (
    ("eep_60_usd", "all"), ("eep_60_bps", "all"), ("delta_abs_err_bps", "all"), ("abs_err_euro_bps", "all"),
    ("abs_err_amer_bps", "all"), ("signed_err_euro_bps", "all"), ("signed_err_amer_bps", "all"),
    ("mid_minus_euro_bps", "all"), ("eep_floor_binding", "all"), ("conv_absdiff_500_1000_bps", "all"),
    ("convergence_warning", "all"),
    ("vrp_amer_volpts", "iv_amer_sample"), ("vrp_amer_rel_pct", "iv_amer_sample"),
    ("eep_at_iv_amer_bps", "iv_amer_sample"), ("eep_at_iv_amer_usd", "iv_amer_sample"),
    ("vrp_euro_volpts", "iv_euro_sample"), ("vrp_euro_rel_pct", "iv_euro_sample"),
    ("euro_iv_bias_volpts", "iv_common_sample"), ("vrp_amer_volpts", "iv_common_sample"),
    ("vrp_euro_volpts", "iv_common_sample"))

LEG_COLUMNS = [
    "ticker", "cohort", "sector", "dividend_class", "week_wednesday", "date", "week_index", "option_type", "expiry",
    "dte_days", "paired_date", "ex_dividend_in_window_flag", "spot", "strike", "T_years", "rate_r", "div_yield_q",
    "vol_20d", "vol_60d", "vol_120d", "vol_bucket", "bid", "ask", "mid", "rel_spread", "euro_bsm_60", "amer_60",
    "amer_crr_raw_60", "euro_crr_60", "amer_steps_effective", "eep_60_usd", "eep_60_bps", "eep_floor_binding",
    "abs_err_euro_bps", "abs_err_amer_bps", "delta_abs_err_bps", "signed_err_euro_bps", "signed_err_amer_bps",
    "amer_60_N100", "amer_60_N200", "amer_60_N500", "amer_60_N1000", "conv_absdiff_500_1000_bps",
    "convergence_warning", "iv_euro", "iv_euro_reason", "iv_euro_iterations", "iv_amer", "iv_amer_reason",
    "iv_amer_iterations", "iv_amer_sigma_lo", "vrp_amer_volpts", "vrp_amer_rel_pct", "vrp_euro_volpts",
    "vrp_euro_rel_pct", "euro_iv_bias_volpts", "iv_amer_sample", "iv_common_sample", "eep_at_iv_amer_usd",
    "eep_at_iv_amer_bps", "dividend_class_mismatch"]
BASE_REQUIRED = ["ticker", "week_wednesday", "date", "option_type", "expiry", "dte_days", "spot", "strike", "T_years",
                 "rate_r", "div_yield_q", "vol_20d", "vol_60d", "vol_120d", "bid", "ask", "mid", "rel_spread",
                 "model_20d", "model_60d", "ex_dividend_in_window_flag", "paired_date"]

# Spec §1.10 same-algorithm regression vectors (N = 500) and N = 20000 convergence anchors (prototype values).
SPEC_VECTORS: Tuple[Tuple[str, str, float, float, float, float, float, float, float, float], ...] = (
    ("V1", "put", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2, 6.091294261529497, 6.090395354790001),
    ("V2", "call", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2, 10.450583572185565, 10.450583572185565),
    ("V3", "call", 100.0, 100.0, 1.0, 0.03, 0.07, 0.3, 10.04177550467673, 10.040535776033568),
    ("V4", "put", 100.0, 100.0, 30 / 365, 0.05, 0.03, 0.25, 2.779347539179352, 2.7791780318191055),
    ("V5", "call", 100.0, 95.0, 30 / 365, 0.05, 0.04, 0.2, 5.61137401508138, 5.611374040399637),
    ("V6", "put", 100.0, 110.0, 0.5, 0.05, 0.0, 0.3, 13.389433817936427, 13.388296834744203),
    ("V7", "put", 40.0, 40.0, 0.5, 0.0, 0.0, 0.3, 3.3788010649291254, 3.378801064929121))

LIMITATIONS = [
    "Continuous-q vs discrete dividends: q is the trailing-12-month continuous yield; real early exercise of calls clusters "
    "just before discrete ex-dates, so the model UNDER-states call EEP for legs with an ex-date inside the option life and "
    "OVER-states it otherwise (mitigated only descriptively by the ex-dividend split).",
    f"'{LABEL_VRP}' is backward-looking (implied minus trailing realised); it is NOT the forward-looking variance risk premium.",
    "EOD option quotes have unknown freshness; mids may be stale relative to the close used as spot.",
    "No borrow / hard-to-borrow cost (relevant for TSLA, COIN, MARA, MSTR); flat 1M Treasury rate; one ATM strike per leg "
    "(no smile).",
    "American lattice IV is weakly identified deep in the exercise region; lattice error ~0.02 bps of spot per leg at N = 500.",
    "Small cross-sections in high-volatility buckets (see sparsity flags); additional_6 is exposed to shared 2024-2025 events.",
    "Any threshold, subgroup, alternative sigma, N or estimator chosen after viewing these outputs must be tagged "
    "exploratory = true (none is computed here)."]


# ======================================================================================
# Helpers
# ======================================================================================
def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv_exact(path: Path | str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.read_csv(path, float_precision="round_trip")


def _opt(v: Any) -> Optional[float]:
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) or pd.isna(v) else float(v)


def exact_frame_compare(mine: pd.DataFrame, ref: pd.DataFrame, keys: Sequence[str]) -> Dict[str, Any]:
    """Row-and-column exact comparison of ``mine`` (as it would be written to CSV) against a baseline CSV frame."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mine_rt = pd.read_csv(io.StringIO(mine.to_csv(index=False)), float_precision="round_trip")
    out: Dict[str, Any] = {"n_rows_regenerated": int(len(mine_rt)), "n_rows_baseline": int(len(ref)), "match": False,
                           "max_abs_diff": None, "reason": ""}
    if list(mine_rt.columns) != list(ref.columns):
        out["reason"] = "column sets/order differ: " + str(sorted(set(mine_rt.columns) ^ set(ref.columns)))
        return out
    if len(mine_rt) != len(ref):
        out["reason"] = "row counts differ"
        return out
    a = mine_rt.sort_values(list(keys), kind="mergesort").reset_index(drop=True)
    b = ref.sort_values(list(keys), kind="mergesort").reset_index(drop=True)
    for k in keys:
        if not (a[k].astype(str).to_numpy() == b[k].astype(str).to_numpy()).all():
            out["reason"] = f"key column {k} differs (row/key sets differ)"
            return out
    worst, col_diff, bad = 0.0, {}, []
    for col in a.columns:
        x, y = a[col], b[col]
        x_num = pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)
        y_num = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
        if x_num and y_num:
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            same = (xv == yv) | (np.isnan(xv) & np.isnan(yv))
            d = np.abs(xv - yv)
            d = d[~np.isnan(d)]
            cd = float(d.max()) if len(d) else 0.0
            col_diff[col] = cd
            worst = max(worst, cd)
            if not same.all():
                bad.append(col)
        else:
            na_x, na_y = pd.isna(x).to_numpy(), pd.isna(y).to_numpy()
            if not (na_x == na_y).all():
                bad.append(col)
            else:
                m = ~na_x
                if m.any():
                    sx = [str(v) for v in x.to_numpy(dtype=object)[m]]
                    sy = [str(v) for v in y.to_numpy(dtype=object)[m]]
                    if sx != sy:
                        bad.append(col)
    out["max_abs_diff"] = worst
    out["column_max_abs_diff"] = col_diff
    if bad:
        out["reason"] = f"columns differ: {bad[:8]}"
        return out
    out["match"] = True
    return out


# ======================================================================================
# Step 1: regenerate the M1D tables through ONE batch process (M1D pipeline reused verbatim)
# ======================================================================================
class PriceMemoBridge:
    """``PricerBridge`` look-alike used to run ``m1d.run_ticker`` unchanged on top of a batch process.

    Pass 1 (``recording``) returns a placeholder and records every distinct European price request (the requests never
    depend on prices, so the request set is exact); the caller prices them in one ``--batch-stdin`` process; pass 2 serves
    the exact C++ results.  A request the binary rejects is re-raised as :class:`PricerError` (same control flow as M1D).
    """

    def __init__(self) -> None:
        self.recording = True
        self.requested: Dict[Tuple[Any, ...], None] = {}
        self.table: Dict[Tuple[Any, ...], Any] = {}

    def price(self, option_type: str, spot: float, strike: float, expiry: float, rate: float, dividend: float,
              vol: float) -> Dict[str, Any]:
        key = (str(option_type), float(spot), float(strike), float(expiry), float(rate), float(dividend), float(vol))
        if self.recording:
            self.requested.setdefault(key, None)
            return {"price": 1.0}
        if key not in self.table:
            raise PricerError(f"internal error: price request {key} was not pre-computed")
        v = self.table[key]
        if isinstance(v, Exception):
            raise v
        return {"price": v}


def regenerate_m1d(inputs: M1CInputs, tickers: Sequence[str], batch: BatchPricerBridge, source: str,
                   schedule: Optional[List[Dict[str, Any]]] = None) -> Tuple[Dict[str, st.TickerRun], Dict[str, Any]]:
    schedule = schedule if schedule is not None else ms.weekly_schedule()
    memo = PriceMemoBridge()

    def run_all() -> Dict[str, st.TickerRun]:
        out: Dict[str, st.TickerRun] = {}
        for t in tickers:
            ti = inputs.tickers.get(t) or TickerInputs(t, dd.GROUP_OF[t], notes=["ticker_not_loaded"])
            inputs.tickers.setdefault(t, ti)
            out[t] = m1d.run_ticker(ti, inputs.treasury, memo, source, schedule)
        return out

    run_all()                                           # pass 1: collect the exact request set
    keys = list(memo.requested)
    resp = batch.run([european_price_request(*k) for k in keys], raise_on_error=False)
    n_err = 0
    for k, r in zip(keys, resp):
        if r["ok"]:
            memo.table[k] = float(r["price"])
        else:
            n_err += 1
            memo.table[k] = PricerError(f"pricer reported failure: {r.get('error_code')}: {r.get('error')}")
    memo.recording = False
    runs = run_all()                                    # pass 2: verbatim M1D pipeline on exact C++ prices
    return runs, {"n_unique_european_price_requests": len(keys), "n_rejected_requests": n_err}


def results_frame(runs: Dict[str, st.TickerRun], tickers: Sequence[str]) -> pd.DataFrame:
    parts = [runs[t].results for t in tickers if t in runs and len(runs[t].results)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=m1d.RESULT_COLUMNS)


# ======================================================================================
# Step 2: mandatory §3.8 regression checks (fail loudly)
# ======================================================================================
def _require_files(*paths: Path) -> None:
    missing = [str(p) for p in paths if not Path(p).is_file()]
    if missing:
        raise RegressionError("required regression baseline / cache file(s) missing: " + ", ".join(missing))


def m1a_check(data_dir: Path | str, m1a_dir: Path | str) -> Dict[str, Any]:
    """Regenerate the SPY 20d/60d month-end vol study from the cached bars; must equal ``outputs/m1`` exactly."""
    bars_p, csv_p, js_p = Path(data_dir) / SPY_BARS_NAME, Path(m1a_dir) / "spy_vol_forecasts.csv", \
        Path(m1a_dir) / "summary_metrics.json"
    _require_files(bars_p, csv_p, js_p)
    cached = json.loads(bars_p.read_text(encoding="utf-8"))
    df = ac.bars_to_frame(cached["bars"])
    res = vs.compute_study(list(df["session_date"]), [float(c) for c in df["close"]], {"source": "m2a_m1a_regression"})
    cmp = exact_frame_compare(res.table.drop(columns=["source"]), _read_csv_exact(csv_p).drop(columns=["source"]),
                              ["forecast_date"])
    base = json.loads(js_p.read_text(encoding="utf-8"))
    summ = {k: (res.summary[k], base.get(k)) for k in ("N_eligible", "MAE_20d_pct_pts", "MAE_60d_pct_pts",
                                                         "MAE_diff_20d_minus_60d")}
    summ_ok = all(a == b for a, b in summ.values())
    out = {"status": "match" if cmp["match"] and summ_ok else "MISMATCH", "rows_compared": cmp["n_rows_regenerated"],
           "n_rows_baseline": cmp["n_rows_baseline"], "max_abs_diff": cmp["max_abs_diff"],
           "summary_metrics": {k: {"regenerated": a, "baseline": b} for k, (a, b) in summ.items()},
           "reason": cmp["reason"], "baseline_files": {str(csv_p): sha256_file(csv_p), str(js_p): sha256_file(js_p)},
           "cache_file": {str(bars_p): sha256_file(bars_p)}}
    if out["status"] != "match":
        raise RegressionError("M1A SPY vol study does not reproduce outputs/m1: " + json.dumps(out, default=str))
    return out


def m1b_check(runs: Dict[str, st.TickerRun], csv_path: Path | str) -> Dict[str, Any]:
    if dd.REFERENCE not in runs:
        return {"status": "not_applicable", "reason": "SPY not in the run universe"}
    _require_files(Path(csv_path))
    c = st._compare_frames(runs[dd.REFERENCE].results, _read_csv_exact(csv_path), 0.0, 0.0, str(csv_path))
    out = {"status": "match" if c["match"] and (c.get("max_abs_diff") or 0.0) == 0.0 else "MISMATCH",
           "rows_compared": c["n_m1c_rows"], "n_rows_baseline": c["n_m1b_rows"], "max_abs_diff": c.get("max_abs_diff"),
           "columns": list(st.REGRESSION_COLUMNS), "reason": c.get("reason", ""),
           "baseline_files": {str(csv_path): sha256_file(csv_path)}}
    if out["status"] != "match":
        raise RegressionError("M2A SPY legs do not reproduce M1B outputs: " + json.dumps(out, default=str))
    return out


def m1c_check(runs: Dict[str, st.TickerRun], csv_path: Path | str) -> Dict[str, Any]:
    _require_files(Path(csv_path))
    chk = m1d.m1c_regression_check(runs, csv_path, 0.0)         # raises RegressionError on any drift
    rows = int(sum(c["n_m1c_rows"] for c in chk["checks"]))
    return {"status": chk["status"], "rows_compared": rows, "tickers_checked": chk["tickers_checked"],
            "max_abs_diff": chk["max_abs_diff"], "columns": list(st.REGRESSION_COLUMNS),
            "baseline_files": {str(csv_path): sha256_file(csv_path)}}


def m1d_check(results: pd.DataFrame, csv_path: Path | str, tickers: Sequence[str]) -> Dict[str, Any]:
    """Regenerated ``combined_15 + SPY`` table == ``outputs/m1d/m1d_contract_results.csv`` (keys, numerics, strings)."""
    _require_files(Path(csv_path))
    ref = _read_csv_exact(csv_path)
    ref = ref[ref["ticker"].isin(list(tickers))]
    cmp = exact_frame_compare(results, ref, M1D_KEYS)
    out = {"status": "match" if cmp["match"] and cmp["max_abs_diff"] == 0.0 else "MISMATCH",
           "rows_compared": cmp["n_rows_regenerated"], "n_rows_baseline": cmp["n_rows_baseline"],
           "max_abs_diff": cmp["max_abs_diff"], "keys": M1D_KEYS, "reason": cmp["reason"],
           "column_max_abs_diff": cmp.get("column_max_abs_diff", {}),
           "baseline_files": {str(csv_path): sha256_file(csv_path)}}
    if out["status"] != "match":
        raise RegressionError("regenerated M1D table does not reproduce outputs/m1d: " + json.dumps(out, default=str))
    return out


def legacy_cli_sample(batch_keys: Sequence[Tuple[Any, ...]], batch_prices: Dict[Tuple[Any, ...], float],
                      bridge: Any, n: int = 25) -> Dict[str, Any]:
    """Spot-check legacy single-process ``PricerBridge`` prices against the batch prices with exact equality."""
    if getattr(bridge, "binary", None) is None:
        return {"status": "not_applicable", "reason": "no native binary (stub bridge)"}
    keys = [k for k in batch_keys if k in batch_prices]
    if not keys:
        return {"status": "not_applicable", "reason": "no keys"}
    step = max(1, len(keys) // n)
    sample = keys[::step][:n]
    legacy = PricerBridge(bridge.binary)
    worst = 0.0
    for k in sample:
        p = legacy.price(*k)["price"]
        worst = max(worst, abs(p - batch_prices[k]))
    return {"status": "match" if worst == 0.0 else "MISMATCH", "n_compared": len(sample), "max_abs_diff": worst}


# ======================================================================================
# Step 3: leg metrics (§3.3)
# ======================================================================================
def prepare_base(base: pd.DataFrame, weeks: Sequence[str]) -> pd.DataFrame:
    """Validate the M1D-style leg table and add ``cohort``, ``dividend_class``, ``week_index``, ``vol_bucket``."""
    miss = [c for c in BASE_REQUIRED if c not in base.columns]
    if miss:
        raise DataError(f"leg table is missing required columns: {miss}")
    b = base.reset_index(drop=True).copy()
    if "sector" not in b.columns:
        b["sector"] = [dd.GROUP_OF.get(t, "") for t in b["ticker"]]
    w_idx = {w: i for i, w in enumerate(weeks)}
    unknown = sorted(set(b["week_wednesday"]) - set(w_idx))
    if unknown:
        raise DataError(f"week_wednesday values outside the master 96-week grid: {unknown[:3]}")
    bad_t = sorted(set(b["ticker"]) - set(DIVIDEND_CLASS_OF))
    if bad_t:
        raise DataError(f"tickers without a pre-registered dividend class: {bad_t}")
    b["week_index"] = [w_idx[w] for w in b["week_wednesday"]]
    b["cohort"] = [dd.COHORT_OF[t] if t != dd.REFERENCE else "SPY" for t in b["ticker"]]
    b["dividend_class"] = [DIVIDEND_CLASS_OF[t] for t in b["ticker"]]
    b["vol_bucket"] = [m1d.classify_bucket(v) for v in b["vol_120d"]]
    return b


def dividend_class_mismatch(ticker: str, q: float) -> bool:
    """Frozen §3.4 runtime check: zero_dividend_extension needs q == 0, every other class needs q > 0 (never reassigned)."""
    if DIVIDEND_CLASS_OF[ticker] == "zero_dividend_extension":
        return q > 0
    return not q > 0


def compute_leg_metrics(base: pd.DataFrame, bridge: BatchPricerBridge, steps: int = STEPS_PRIMARY,
                        conv_steps: Sequence[int] = CONV_STEPS) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """§3.3 leg table via three batch processes (American prices at sigma60; European + American IV; American at IV)."""
    n = len(base)
    diag: Dict[str, Any] = {"n_legs": n, "american_bsm_vs_model_60d_max_abs_diff": 0.0, "n_batches": 0}
    if n == 0:
        return pd.DataFrame(columns=LEG_COLUMNS), diag
    g = {c: base[c].to_numpy() for c in ("option_type", "spot", "strike", "T_years", "rate_r", "div_yield_q", "vol_60d",
                                          "mid", "model_60d", "ticker")}
    conv = sorted(set(conv_steps) | {steps})
    req_a = [american_price_request(g["option_type"][i], g["spot"][i], g["strike"][i], g["T_years"][i], g["rate_r"][i],
                                    g["div_yield_q"][i], g["vol_60d"][i], k) for i in range(n) for k in conv]
    resp_a = bridge.run(req_a)
    ra = {(i, k): resp_a[i * len(conv) + j] for i in range(n) for j, k in enumerate(conv)}
    req_iv: List[Dict[str, Any]] = []
    for i in range(n):
        args = (g["option_type"][i], g["spot"][i], g["strike"][i], g["T_years"][i], g["rate_r"][i], g["div_yield_q"][i],
                g["mid"][i])
        req_iv.append(iv_request("european", *args))
        req_iv.append(iv_request("american", *args, steps=steps))
    resp_iv = bridge.run(req_iv)
    ivs_e = [iv_outcome(resp_iv[2 * i]) for i in range(n)]
    ivs_a = [iv_outcome(resp_iv[2 * i + 1]) for i in range(n)]
    ok_a = [i for i in range(n) if ivs_a[i]["ok"]]
    req_e = [american_price_request(g["option_type"][i], g["spot"][i], g["strike"][i], g["T_years"][i], g["rate_r"][i],
                                    g["div_yield_q"][i], ivs_a[i]["iv"], steps) for i in ok_a]
    resp_e = dict(zip(ok_a, bridge.run(req_e)))
    diag["n_batches"] = 3

    nan = float("nan")
    rows: List[Dict[str, Any]] = []
    worst_bsm = 0.0
    for i in range(n):
        r = base.iloc[i]
        spot, mid, p_e = float(g["spot"][i]), float(g["mid"][i]), float(g["model_60d"][i])
        r500 = ra[(i, steps)]
        p_a = float(r500["price"])
        worst_bsm = max(worst_bsm, abs(float(r500["bsm_european_price"]) - p_e))
        bps = 1e4 / spot
        eep = p_a - p_e
        ae_e, ae_a = abs(p_e - mid), abs(p_a - mid)
        pn = {k: float(ra[(i, k)]["price"]) for k in conv}
        conv_bps = abs(pn[500] - pn[1000]) * bps
        s60 = float(g["vol_60d"][i])
        e, a = ivs_e[i], ivs_a[i]
        iv_e = float(e["iv"]) if e["ok"] else nan
        iv_a = float(a["iv"]) if a["ok"] else nan
        eep_iv_usd = nan
        if i in resp_e:
            re_ = resp_e[i]
            eep_iv_usd = float(re_["price"]) - float(re_["bsm_european_price"])
        both = e["ok"] and a["ok"]
        q = float(g["div_yield_q"][i])
        rows.append({
            "ticker": g["ticker"][i], "cohort": r["cohort"], "sector": r["sector"], "dividend_class": r["dividend_class"],
            "week_wednesday": r["week_wednesday"], "date": r["date"], "week_index": int(r["week_index"]),
            "option_type": g["option_type"][i], "expiry": r["expiry"], "dte_days": r["dte_days"],
            "paired_date": bool(r["paired_date"]), "ex_dividend_in_window_flag": bool(r["ex_dividend_in_window_flag"]),
            "spot": spot, "strike": float(g["strike"][i]), "T_years": float(g["T_years"][i]),
            "rate_r": float(g["rate_r"][i]), "div_yield_q": q, "vol_20d": float(r["vol_20d"]), "vol_60d": s60,
            "vol_120d": float(r["vol_120d"]), "vol_bucket": r["vol_bucket"], "bid": float(r["bid"]), "ask": float(r["ask"]),
            "mid": mid, "rel_spread": float(r["rel_spread"]), "euro_bsm_60": p_e, "amer_60": p_a,
            "amer_crr_raw_60": r500["crr_american_price"] if r500["crr_american_price"] is not None else nan,
            "euro_crr_60": r500["crr_european_price"] if r500["crr_european_price"] is not None else nan,
            "amer_steps_effective": int(r500["steps_effective"]), "eep_60_usd": eep, "eep_60_bps": eep * bps,
            "eep_floor_binding": bool(r500["intrinsic_floor_applied"]), "abs_err_euro_bps": ae_e * bps,
            "abs_err_amer_bps": ae_a * bps, "delta_abs_err_bps": (ae_a - ae_e) * bps,
            "signed_err_euro_bps": (p_e - mid) * bps, "signed_err_amer_bps": (p_a - mid) * bps,
            "amer_60_N100": pn.get(100, nan), "amer_60_N200": pn.get(200, nan), "amer_60_N500": pn[500],
            "amer_60_N1000": pn[1000], "conv_absdiff_500_1000_bps": conv_bps,
            "convergence_warning": bool(conv_bps > CONV_WARN_BPS),
            "iv_euro": iv_e, "iv_euro_reason": e["reason_code"], "iv_euro_iterations": e["iterations"],
            "iv_amer": iv_a, "iv_amer_reason": a["reason_code"], "iv_amer_iterations": a["iterations"],
            "iv_amer_sigma_lo": a["sigma_lo"] if a["sigma_lo"] is not None else nan,
            "vrp_amer_volpts": 100.0 * (iv_a - s60) if a["ok"] else nan,
            "vrp_amer_rel_pct": 100.0 * (iv_a / s60 - 1.0) if a["ok"] else nan,
            "vrp_euro_volpts": 100.0 * (iv_e - s60) if e["ok"] else nan,
            "vrp_euro_rel_pct": 100.0 * (iv_e / s60 - 1.0) if e["ok"] else nan,
            "euro_iv_bias_volpts": 100.0 * (iv_e - iv_a) if both else nan,
            "iv_amer_sample": bool(a["ok"]), "iv_common_sample": bool(both), "eep_at_iv_amer_usd": eep_iv_usd,
            "eep_at_iv_amer_bps": eep_iv_usd * bps if a["ok"] else nan,
            "dividend_class_mismatch": dividend_class_mismatch(g["ticker"][i], q)})
    diag["american_bsm_vs_model_60d_max_abs_diff"] = worst_bsm
    return pd.DataFrame(rows, columns=LEG_COLUMNS), diag


# ======================================================================================
# Step 4: cells, inference, tests (§3.4 - §3.6)
# ======================================================================================
@dataclass
class Grid:
    """Leg-level arrays on the 96-week master grid (every cohort / bucket / type is a boolean mask)."""
    legs: pd.DataFrame
    tickers: List[str]
    weeks: List[str]
    cache: st._CountsCache
    t: np.ndarray
    w: np.ndarray
    opt: np.ndarray
    bucket: np.ndarray
    divcls: np.ndarray
    exdiv: np.ndarray
    values: Dict[str, np.ndarray] = field(default_factory=dict)
    samples: Dict[str, np.ndarray] = field(default_factory=dict)

    def cohort_mask(self, cohort: str) -> np.ndarray:
        idx = [self.tickers.index(x) for x in COHORT_TICKERS[cohort] if x in self.tickers]
        return np.isin(self.t, idx)

    def cols(self, tickers: Sequence[str]) -> np.ndarray:
        return np.array([x in set(tickers) for x in self.tickers], dtype=bool)


def build_grid(legs: pd.DataFrame, tickers: Sequence[str], weeks: Sequence[str], resamples: int) -> Grid:
    tickers = list(tickers)
    t_idx = {x: i for i, x in enumerate(tickers)}
    n = len(legs)
    g = Grid(legs=legs, tickers=tickers, weeks=list(weeks), cache=st._CountsCache(len(weeks), resamples, BOOT_SEED),
             t=np.array([t_idx[x] for x in legs["ticker"]], dtype=int) if n else np.zeros(0, int),
             w=legs["week_index"].to_numpy(int) if n else np.zeros(0, int),
             opt=legs["option_type"].to_numpy(str) if n else np.zeros(0, str),
             bucket=legs["vol_bucket"].astype(str).to_numpy() if n else np.zeros(0, str),
             divcls=legs["dividend_class"].to_numpy(str) if n else np.zeros(0, str),
             exdiv=legs["ex_dividend_in_window_flag"].to_numpy(bool) if n else np.zeros(0, bool))
    for metric in {m for m, _ in CELL_METRICS}:
        if metric == "mid_minus_euro_bps":
            g.values[metric] = -legs["signed_err_euro_bps"].to_numpy(float) if n else np.zeros(0)
        else:
            g.values[metric] = legs[metric].to_numpy(float) if n else np.zeros(0)
    g.samples["all"] = np.ones(n, dtype=bool)
    g.samples["iv_amer_sample"] = legs["iv_amer_sample"].to_numpy(bool) if n else np.zeros(0, bool)
    g.samples["iv_common_sample"] = legs["iv_common_sample"].to_numpy(bool) if n else np.zeros(0, bool)
    g.samples["iv_euro_sample"] = (legs["iv_euro_reason"] == "OK").to_numpy(bool) if n else np.zeros(0, bool)
    return g


def ticker_week_matrices(grid: Grid, values: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """``X[w, i]`` = mean of the cell's legs of ticker ``i`` in week ``w`` (so ``both`` weights each ticker-week once)."""
    W, S = len(grid.weeks), len(grid.tickers)
    sel = mask & np.isfinite(values)
    sums, cnt = np.zeros((W, S)), np.zeros((W, S))
    np.add.at(sums, (grid.w[sel], grid.t[sel]), values[sel])
    np.add.at(cnt, (grid.w[sel], grid.t[sel]), 1.0)
    M = cnt > 0
    X = np.divide(sums, cnt, out=np.zeros_like(sums), where=M)
    return X, M, int(sel.sum())


def _infer_full(obs: Optional[float], boot: np.ndarray, L: int, cache: st._CountsCache) -> Dict[str, Any]:
    inf = st._infer(obs, boot, L, cache.r, cache.seed)
    p_gt = None
    if inf["ci95_low"] is not None:
        b = boot[~np.isnan(boot)]
        p_gt = float((1 + int(np.sum((b - obs) >= obs - 1e-15))) / (len(b) + 1))
    return {"estimate": obs, "ci_low": inf["ci95_low"], "ci_high": inf["ci95_high"], "boot_se": inf["bootstrap_se"],
            "p_two_sided": inf["p_value_two_sided"], "p_lt": inf["p_value_one_sided_negative"], "p_gt": p_gt,
            "B_valid": inf["n_valid_resamples"], "block_L": int(L)}


def analyse_cell(grid: Grid, metric: str, mask: np.ndarray, blocks: Sequence[int] = (PRIMARY_BLOCK,)) -> Dict[str, Any]:
    """Equal-stock and pooled estimates (+ joint week-block bootstrap per ``L`` in ``blocks``) of one cell."""
    X, M, n_legs = ticker_week_matrices(grid, grid.values[metric], mask)
    n_j = M.sum(axis=0)
    tw = int(n_j.sum())
    cal = int(M.any(axis=1).sum())
    n_st = int((n_j > 0).sum())
    max_share = float(n_j.max() / tw) if tw else None
    min_tw = int(n_j[n_j > 0].min()) if tw else None
    cell: Dict[str, Any] = {
        "n_legs": n_legs, "n_stocks": n_st, "n_ticker_weeks": tw, "n_calendar_weeks": cal,
        "max_single_ticker_week_share": max_share, "median": float(np.median(X[M])) if tw else None,
        "flags": m1d.sparsity_flags(n_st, tw, cal, max_share, min_tw), "per_stock_ticker_weeks":
            {grid.tickers[j]: int(n_j[j]) for j in range(len(grid.tickers)) if n_j[j] > 0},
        "X": X, "M": M, "inference": {"equal_stock": {}, "pooled": {}}}
    if tw == 0:
        for est in ("equal_stock", "pooled"):
            cell["inference"][est] = {L: _infer_full(None, np.full(1, np.nan), L, grid.cache) for L in blocks}
        return cell
    ones = np.ones((1, len(grid.weeks)))
    o_eq, o_pool, _ = m1d.eq_weight_stats(ones, X, M)
    obs = {"equal_stock": float(o_eq[0]), "pooled": float(o_pool[0])}
    for L in blocks:
        b_eq, b_pool, _ = m1d.eq_weight_stats(grid.cache.get(L), X, M)
        cell["inference"]["equal_stock"][L] = _infer_full(obs["equal_stock"], b_eq, L, grid.cache)
        cell["inference"]["pooled"][L] = _infer_full(obs["pooled"], b_pool, L, grid.cache)
    return cell


H1_DEF = "H1: combined_15, all buckets, both, equal-stock mean delta_abs_err_bps < 0 (American closer to mid than European)"
H2_DEF = "H2: combined_15, all buckets, both, iv_amer_sample, equal-stock mean vrp_amer_volpts > 0 (IV - RV60 spread)"
H3_DEF = ("H3: combined_15, both, iv_amer_sample, within-stock step in mean vrp_amer_rel_pct between the >=60% and 40-60% "
          "buckets (two-sided)")
COLUMNS_CELL = ["metric", "sample", "cohort", "vol_bucket", "dividend_class", "ex_div_split", "option_type", "estimator",
                "estimate", "ci_low", "ci_high", "boot_se", "p_two_sided", "p_dir", "dir_hypothesis", "block_L", "B_valid",
                "n_stocks", "n_ticker_weeks", "n_legs", "n_calendar_weeks", "max_single_ticker_week_share", "median",
                "flags", "exploratory"]


def _cell_rows(cell: Dict[str, Any], dims: Dict[str, Any], metric: str, sample: str,
               direction: Optional[Tuple[str, str]] = None) -> List[Dict[str, Any]]:
    rows = []
    for est in ("equal_stock", "pooled"):
        inf = cell["inference"][est][PRIMARY_BLOCK]
        pdir, hyp = None, ""
        if direction is not None and est == "equal_stock":
            pdir = inf["p_lt"] if direction[0] == "lt0" else inf["p_gt"]
            hyp = direction[1]
        rows.append({"metric": metric, "sample": sample, **dims, "estimator": est, "estimate": inf["estimate"],
                     "ci_low": inf["ci_low"], "ci_high": inf["ci_high"], "boot_se": inf["boot_se"],
                     "p_two_sided": inf["p_two_sided"], "p_dir": pdir, "dir_hypothesis": hyp, "block_L": PRIMARY_BLOCK,
                     "B_valid": inf["B_valid"], "n_stocks": cell["n_stocks"], "n_ticker_weeks": cell["n_ticker_weeks"],
                     "n_legs": cell["n_legs"], "n_calendar_weeks": cell["n_calendar_weeks"],
                     "max_single_ticker_week_share": cell["max_single_ticker_week_share"], "median": cell["median"],
                     "flags": ";".join(cell["flags"]), "exploratory": False})
    return rows


def _opt_mask(grid: Grid, option_type: str) -> np.ndarray:
    return np.ones(len(grid.opt), dtype=bool) if option_type == "both" else grid.opt == option_type


def _bucket_mask(grid: Grid, bucket: str) -> np.ndarray:
    return np.ones(len(grid.bucket), dtype=bool) if bucket == "all" else grid.bucket == bucket


def cell_summary(grid: Grid) -> pd.DataFrame:
    """Every §3.3 metric x {4 cohorts} x {4 buckets + all} x {call, put, both}; dividend-class and ex-dividend cells."""
    rows: List[Dict[str, Any]] = []
    dim0 = {"dividend_class": "all", "ex_div_split": "all"}
    for cohort in COHORT_ORDER:
        cm = grid.cohort_mask(cohort)
        for bucket in BUCKETS:
            bm = _bucket_mask(grid, bucket)
            for opt in OPTION_TYPES:
                base = cm & bm & _opt_mask(grid, opt)
                for metric, sample in CELL_METRICS:
                    cell = analyse_cell(grid, metric, base & grid.samples[sample])
                    direction = None
                    if cohort == "combined_15" and bucket == "all" and opt == "both":
                        if metric == "delta_abs_err_bps" and sample == "all":
                            direction = ("lt0", "H1: mean < 0")
                        elif metric == "vrp_amer_volpts" and sample == "iv_amer_sample":
                            direction = ("gt0", "H2: mean > 0")
                    rows += _cell_rows(cell, {"cohort": cohort, "vol_bucket": bucket, **dim0, "option_type": opt},
                                       metric, sample, direction)
    for cohort, classes in (("combined_15", DIVIDEND_CLASSES[:3]), ("SPY", DIVIDEND_CLASSES[3:])):
        cm = grid.cohort_mask(cohort)
        for dcls in classes:
            for opt in OPTION_TYPES:
                base = cm & (grid.divcls == dcls) & _opt_mask(grid, opt)
                for metric, sample in CELL_METRICS:
                    cell = analyse_cell(grid, metric, base & grid.samples[sample])
                    rows += _cell_rows(cell, {"cohort": cohort, "vol_bucket": "all", "dividend_class": dcls,
                                              "ex_div_split": "all", "option_type": opt}, metric, sample)
    for cohort in ("combined_15", "SPY"):
        cm = grid.cohort_mask(cohort)
        for flag in (True, False):
            base = cm & (grid.exdiv == flag) & _opt_mask(grid, "call")
            for metric, sample in CELL_METRICS:
                cell = analyse_cell(grid, metric, base & grid.samples[sample])
                rows += _cell_rows(cell, {"cohort": cohort, "vol_bucket": "all", "dividend_class": "all",
                                          "ex_div_split": "ex_div_in_window" if flag else "no_ex_div_in_window",
                                          "option_type": "call"}, metric, sample)
    return pd.DataFrame(rows, columns=COLUMNS_CELL)


def h3_step(grid: Grid, blocks: Sequence[int] = SENSITIVITY_BLOCKS) -> Dict[str, Any]:
    """H3: within-stock ``mean(vrp_amer_rel_pct | >=60%) - mean(... | 40-60%)``, equal-stock, joint week-block bootstrap."""
    cm = grid.cohort_mask("combined_15") & grid.samples["iv_amer_sample"]
    hi_b, lo_b = m1d.TOP_BUCKET, m1d.STEP_FROM
    vals = grid.legs["vrp_amer_rel_pct"].to_numpy(float) if len(grid.legs) else np.zeros(0)
    X, M, _ = ticker_week_matrices(grid, vals, cm & ((grid.bucket == hi_b) | (grid.bucket == lo_b)))
    W, S = X.shape
    flag = np.zeros((W, S), dtype=bool)
    sel = cm & (grid.bucket == hi_b) & np.isfinite(vals)
    flag[grid.w[sel], grid.t[sel]] = True
    panel = st.Panel(list(grid.tickers), list(grid.weeks), np.where(M, X, np.nan), M, np.full((W, S), np.nan),
                     np.zeros((W, S), dtype=bool))
    test = st.regime_contrast_test(panel, flag & M, grid.cache, M, blocks=tuple(blocks), primary_block=PRIMARY_BLOCK,
                                   label="H3 within-stock >=60% minus 40-60% (vrp_amer_rel_pct)")
    qual = test["stocks_with_both_regimes"]
    qual_idx = [grid.tickers.index(t) for t in qual]
    q_legs = int((cm & ((grid.bucket == hi_b) | (grid.bucket == lo_b)) & np.isin(grid.t, qual_idx)
                  & np.isfinite(vals)).sum()) if qual_idx else 0
    M_qual = M[:, qual_idx] if qual_idx else np.zeros((W, 0), dtype=bool)
    n_j = M_qual.sum(axis=0) if len(qual_idx) else np.zeros(0, dtype=int)
    tw_q = int(n_j.sum())
    cal_q = int(M_qual.any(axis=1).sum()) if len(qual_idx) else 0
    max_sh = float(n_j.max() / tw_q) if tw_q else None
    min_tw = int(n_j[n_j > 0].min()) if tw_q else None
    flags_h3 = m1d.sparsity_flags(len(qual), tw_q, cal_q, max_sh, min_tw)
    out: Dict[str, Any] = {"hypothesis": "H3", "definition": H3_DEF, "n_stocks": test["n_stocks_with_both_regimes"],
                           "qualifying_tickers": qual,
                           "stocks_missing_a_bucket": test["stocks_missing_a_regime"],
                           "per_stock": test["per_stock"], "n_ticker_weeks": test["n_paired_ticker_weeks"],
                           "n_legs": q_legs, "flags": flags_h3, "status": "estimable", "sensitivity": []}
    if out["n_stocks"] < 2 or "bootstrap_primary" not in test:
        out["flags"] = flags_h3 + (["not_estimable"] if "not_estimable" not in flags_h3 else [])
        out.update(status="not_estimable", note="fewer than 2 stocks have >= 1 iv_amer_sample week in both buckets",
                   estimate=None, ci_low=None, ci_high=None, boot_se=None, p_two_sided=None, B_valid=0)
        return out
    b = test["bootstrap_primary"]
    out.update(estimate=test["contrast_mean"], mean_ge60=test["high_mean"], mean_40_60=test["low_mean"],
               ci_low=b["ci95_low"], ci_high=b["ci95_high"], boot_se=b["bootstrap_se"], p_two_sided=b["p_value_two_sided"],
               B_valid=b["n_valid_resamples"])
    out["sensitivity"] = [{"block_L": s["block_length"], "estimate": s["mean"], "ci_low": s["ci95_low"],
                           "ci_high": s["ci95_high"], "boot_se": s["bootstrap_se"], "p_two_sided": s["p_value_two_sided"],
                           "p_dir": None, "B_valid": s["n_valid_resamples"]}
                          for s in test["block_length_sensitivity"]]
    return out


def holm_bonferroni(pvals: Dict[str, Optional[float]], alpha: float = ALPHA) -> Dict[str, Dict[str, Any]]:
    """Holm-Bonferroni step-down over the whole family (``m = len(pvals)``; a missing p counts as 1.0, never rejects)."""
    m = len(pvals)
    order = sorted(pvals, key=lambda k: (1.0 if pvals[k] is None else pvals[k], k))
    out: Dict[str, Dict[str, Any]] = {}
    running, still = 0.0, True
    for rank, k in enumerate(order, start=1):
        p = 1.0 if pvals[k] is None else float(pvals[k])
        thr = alpha / (m - rank + 1)
        running = max(running, min(1.0, (m - rank + 1) * p))
        still = still and p <= thr
        out[k] = {"rank": rank, "p_value": None if pvals[k] is None else p, "holm_threshold": thr,
                  "holm_adjusted_p": running, "reject_null": bool(still)}
    return out


def primary_tests(grid: Grid) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """H1-H3 with Holm (m = 3) and the block-length sensitivity (also put/call EEP in combined_15)."""
    cm = grid.cohort_mask("combined_15")
    both = _opt_mask(grid, "both")
    h1 = analyse_cell(grid, "delta_abs_err_bps", cm & both, SENSITIVITY_BLOCKS)
    h2 = analyse_cell(grid, "vrp_amer_volpts", cm & both & grid.samples["iv_amer_sample"], SENSITIVITY_BLOCKS)
    h3 = h3_step(grid)
    prim = {k: v["inference"]["equal_stock"][PRIMARY_BLOCK] for k, v in (("H1", h1), ("H2", h2))}
    pvals = {"H1": prim["H1"]["p_lt"], "H2": prim["H2"]["p_gt"], "H3": h3["p_two_sided"]}
    holm = holm_bonferroni(pvals)
    rows, sens = [], []

    def add_cell(hid: str, definition: str, direction: str, cell: Dict[str, Any], metric: str) -> None:
        inf = cell["inference"]["equal_stock"][PRIMARY_BLOCK]
        pd_ = inf["p_lt"] if direction == "lt0" else inf["p_gt"]
        h = holm[hid]
        rows.append({"hypothesis": hid, "definition": definition, "metric": metric, "direction": direction,
                     "estimate": inf["estimate"], "ci_low": inf["ci_low"], "ci_high": inf["ci_high"],
                     "boot_se": inf["boot_se"], "p_dir": pd_, "p_two_sided": inf["p_two_sided"], "block_L": PRIMARY_BLOCK,
                     "B_valid": inf["B_valid"], "n_stocks": cell["n_stocks"], "n_ticker_weeks": cell["n_ticker_weeks"],
                     "n_legs": cell["n_legs"], "status": "estimable" if inf["estimate"] is not None else "not_estimable",
                     "holm_rank": h["rank"], "holm_threshold": h["holm_threshold"], "holm_adjusted_p": h["holm_adjusted_p"],
                     "reject_null": h["reject_null"], "alpha": ALPHA, "family_size": 3, "flags": ";".join(cell["flags"]),
                     "exploratory": False})
        for L, s in sorted(cell["inference"]["equal_stock"].items()):
            sens.append({"estimand": hid, "metric": metric, "block_L": L, "estimate": s["estimate"], "ci_low": s["ci_low"],
                         "ci_high": s["ci_high"], "boot_se": s["boot_se"], "p_two_sided": s["p_two_sided"],
                         "p_dir": s["p_lt"] if direction == "lt0" else s["p_gt"], "B_valid": s["B_valid"],
                         "n_stocks": cell["n_stocks"], "exploratory": False})

    add_cell("H1", H1_DEF, "lt0", h1, "delta_abs_err_bps")
    add_cell("H2", H2_DEF, "gt0", h2, "vrp_amer_volpts")
    h = holm["H3"]
    rows.append({"hypothesis": "H3", "definition": H3_DEF, "metric": "vrp_amer_rel_pct", "direction": "two_sided",
                 "estimate": h3.get("estimate"), "ci_low": h3.get("ci_low"), "ci_high": h3.get("ci_high"),
                 "boot_se": h3.get("boot_se"), "p_dir": None, "p_two_sided": h3.get("p_two_sided"),
                 "block_L": PRIMARY_BLOCK, "B_valid": h3.get("B_valid"), "n_stocks": h3["n_stocks"],
                 "n_ticker_weeks": h3["n_ticker_weeks"], "n_legs": h3["n_legs"], "status": h3["status"],
                 "holm_rank": h["rank"], "holm_threshold": h["holm_threshold"], "holm_adjusted_p": h["holm_adjusted_p"],
                 "reject_null": h["reject_null"], "alpha": ALPHA, "family_size": 3, "flags": ";".join(h3["flags"]),
                 "exploratory": False})
    for s in h3["sensitivity"]:
        sens.append({"estimand": "H3", "metric": "vrp_amer_rel_pct", **s, "n_stocks": h3["n_stocks"], "exploratory": False})
    for opt in ("call", "put"):
        c = analyse_cell(grid, "eep_60_bps", cm & (grid.opt == opt), SENSITIVITY_BLOCKS)
        for L, s in sorted(c["inference"]["equal_stock"].items()):
            sens.append({"estimand": f"eep_60_bps_combined_15_{opt}", "metric": "eep_60_bps", "block_L": L,
                         "estimate": s["estimate"], "ci_low": s["ci_low"], "ci_high": s["ci_high"], "boot_se": s["boot_se"],
                         "p_two_sided": s["p_two_sided"], "p_dir": None, "B_valid": s["B_valid"],
                         "n_stocks": c["n_stocks"], "exploratory": False})
    detail = {"H1": {"definition": H1_DEF, "cell_flags": h1["flags"]}, "H2": {"definition": H2_DEF, "cell_flags": h2["flags"]},
              "H3": {k: v for k, v in h3.items() if k not in ("sensitivity",)}, "holm": holm,
              "alpha": ALPHA, "family_size": 3}
    return pd.DataFrame(rows), pd.DataFrame(sens), detail


def gap_share(cells: pd.DataFrame) -> List[Dict[str, Any]]:
    """Descriptive ratio of means ``mean EEP / mean (mid - P_E)`` (equal-stock, all buckets, both); unstable if CI of den. has 0."""
    out = []
    for cohort in COHORT_ORDER:
        sel = cells[(cells["cohort"] == cohort) & (cells["vol_bucket"] == "all") & (cells["option_type"] == "both") &
                    (cells["dividend_class"] == "all") & (cells["ex_div_split"] == "all") &
                    (cells["estimator"] == "equal_stock") & (cells["sample"] == "all")]
        num = sel[sel["metric"] == "eep_60_bps"]
        den = sel[sel["metric"] == "mid_minus_euro_bps"]
        if num.empty or den.empty:
            continue
        n, d = num.iloc[0], den.iloc[0]
        est_n, est_d = _opt(n["estimate"]), _opt(d["estimate"])
        lo, hi = _opt(d["ci_low"]), _opt(d["ci_high"])
        unstable = est_d is None or lo is None or hi is None or lo <= 0.0 <= hi
        out.append({"cohort": cohort, "mean_eep_bps": est_n, "mean_mid_minus_euro_bps": est_d,
                    "ratio": (est_n / est_d) if est_n is not None and est_d not in (None, 0.0) else None,
                    "unstable_ratio": bool(unstable), "denominator_ci95": [lo, hi]})
    return out


# ======================================================================================
# Tables
# ======================================================================================
def iv_exclusion_table(legs: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """§3.7: ticker/cohort/type/method/reason rows (all 13 codes, zeros included) + per-cohort and grand TOTAL rows."""
    rows: List[Dict[str, Any]] = []
    cohort_of = {t: (dd.COHORT_OF[t] if t != dd.REFERENCE else "SPY") for t in tickers}

    def emit(label: str, cohort: str, sub: pd.DataFrame, opt: str) -> None:
        total = len(sub)
        for method, col in (("euro", "iv_euro_reason"), ("amer", "iv_amer_reason")):
            counts = sub[col].value_counts().to_dict() if total else {}
            for code in IV_REASON_CODES:
                nl = int(counts.get(code, 0))
                rows.append({"ticker": label, "cohort": cohort, "option_type": opt, "method": method, "reason_code": code,
                             "n_legs": nl, "share_of_ticker_type_legs": (nl / total) if total else None,
                             "n_ticker_type_legs": total})

    for t in tickers:
        for opt in ("call", "put"):
            emit(t, cohort_of[t], legs[(legs["ticker"] == t) & (legs["option_type"] == opt)], opt)
    for c in COHORT_ORDER:
        members = set(COHORT_TICKERS[c])
        for opt in ("call", "put", "both"):
            sub = legs[legs["ticker"].isin(members)]
            emit("COHORT_TOTAL", c, sub if opt == "both" else sub[sub["option_type"] == opt], opt)
    for opt in ("call", "put", "both"):
        emit("TOTAL", "ALL", legs if opt == "both" else legs[legs["option_type"] == opt], opt)
    return pd.DataFrame(rows)


def ticker_summary(legs: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        for opt in ("call", "put"):
            g = legs[(legs["ticker"] == t) & (legs["option_type"] == opt)]
            n = len(g)
            amer = g[g["iv_amer_sample"]]
            euro = g[g["iv_euro_reason"] == "OK"]
            rows.append({
                "ticker": t, "cohort": dd.COHORT_OF[t] if t != dd.REFERENCE else "SPY", "dividend_class": DIVIDEND_CLASS_OF[t],
                "option_type": opt, "status": "ok" if n else "no_data", "n_legs": n,
                "n_weeks": int(g["week_index"].nunique()) if n else 0,
                "n_iv_euro_ok": len(euro), "iv_euro_pass_rate": (len(euro) / n) if n else None,
                "n_iv_amer_ok": len(amer), "iv_amer_pass_rate": (len(amer) / n) if n else None,
                "mean_eep_60_bps": float(g["eep_60_bps"].mean()) if n else None,
                "median_eep_60_bps": float(g["eep_60_bps"].median()) if n else None,
                "mean_delta_abs_err_bps": float(g["delta_abs_err_bps"].mean()) if n else None,
                "median_delta_abs_err_bps": float(g["delta_abs_err_bps"].median()) if n else None,
                "mean_vrp_amer_volpts": float(amer["vrp_amer_volpts"].mean()) if len(amer) else None,
                "median_vrp_amer_volpts": float(amer["vrp_amer_volpts"].median()) if len(amer) else None,
                "mean_vrp_euro_volpts": float(euro["vrp_euro_volpts"].mean()) if len(euro) else None,
                "median_vrp_euro_volpts": float(euro["vrp_euro_volpts"].median()) if len(euro) else None,
                "n_dividend_class_mismatch": int(g["dividend_class_mismatch"].sum()) if n else 0})
    return pd.DataFrame(rows)


def convergence_table(legs: pd.DataFrame, bridge: BatchPricerBridge, with_vectors: bool = True) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if with_vectors:
        reqs = [american_price_request(typ, S, K, T, r, q, v, N) for (_, typ, S, K, T, r, q, v, _, _) in SPEC_VECTORS
                for N in CONV_STEPS]
        resp = bridge.run(reqs)
        for i, (vid, typ, S, K, T, r, q, v, p500, pref) in enumerate(SPEC_VECTORS):
            for j, N in enumerate(CONV_STEPS):
                p = float(resp[i * len(CONV_STEPS) + j]["price"])
                rows.append({"row_type": "reference_vector", "id": vid, "option_type": typ, "spot": S, "strike": K,
                             "T_years": T, "rate_r": r, "div_yield_q": q, "sigma": v, "steps": N, "price": p,
                             "spec_price_N500": p500, "spec_price_N20000": pref, "abs_err_vs_N20000_spec": abs(p - pref),
                             "abs_diff_N500_vs_spec": abs(p - p500) if N == 500 else None})
    n = len(legs)
    for N, col in ((100, "amer_60_N100"), (200, "amer_60_N200"), (500, "amer_60_N500"), (1000, "amer_60_N1000")):
        d = (np.abs(legs[col].to_numpy(float) - legs["amer_60_N1000"].to_numpy(float)) * 1e4 / legs["spot"].to_numpy(float)) \
            if n else np.zeros(0)
        rows.append({"row_type": "study_legs", "id": f"N{N}_vs_N1000", "steps": N, "n_legs": n,
                     "median_absdiff_bps": float(np.median(d)) if n else None,
                     "p95_absdiff_bps": float(np.percentile(d, 95)) if n else None,
                     "max_absdiff_bps": float(d.max()) if n else None,
                     "n_convergence_warning": int(legs["convergence_warning"].sum()) if n and N == 500 else None})
    return pd.DataFrame(rows)


# ======================================================================================
# Orchestration
# ======================================================================================
@dataclass
class M2AOutput:
    legs: pd.DataFrame
    cells: pd.DataFrame
    primary: pd.DataFrame
    sensitivity: pd.DataFrame
    exclusions: pd.DataFrame
    ticker_summary: pd.DataFrame
    convergence: pd.DataFrame
    regression: Dict[str, Any]
    summary: Dict[str, Any]


def git_sha() -> Optional[str]:
    try:
        p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parent), capture_output=True,
                           text=True, timeout=15, check=False)
        return p.stdout.strip() or None if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _fmt(x: Optional[float], nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:+.{nd}f}"


def interpretation(detail: Dict[str, Any], prim: pd.DataFrame, source: str) -> str:
    parts = []
    for _, r in prim.iterrows():
        est = _opt(r["estimate"])
        txt = (f"{r['hypothesis']}: estimate {_fmt(est)} [{_fmt(_opt(r['ci_low']))}, {_fmt(_opt(r['ci_high']))}] "
               f"({r['metric']}, {int(r['n_stocks'])} stocks, L={int(r['block_L'])}), "
               f"{'two-sided' if r['direction'] == 'two_sided' else 'directional'} p="
               f"{_fmt(_opt(r['p_two_sided'] if r['direction'] == 'two_sided' else r['p_dir']), 3).lstrip('+')}, Holm "
               f"{'rejects' if r['reject_null'] else 'does not reject'} the null (adjusted p="
               f"{_fmt(_opt(r['holm_adjusted_p']), 3).lstrip('+')}).")
        parts.append(txt)
    tag = " [OFFLINE FIXTURE - synthetic, not market data]" if source == "offline_fixture" else ""
    return (" ".join(parts) + f" '{LABEL_VRP}' is backward-looking, not the forward variance risk premium; q is a continuous "
            "TTM yield (early exercise of calls near discrete ex-dates is mis-stated, see the ex-dividend split); every "
            "statement is descriptive of EOD option mids and none is a mispricing or tradability claim." + tag)


def run_analysis(base: pd.DataFrame, bridge: BatchPricerBridge, source: str, tickers: Sequence[str],
                 resamples: int = BOOT_RESAMPLES, weeks: Optional[Sequence[str]] = None,
                 extra_provenance: Optional[Dict[str, Any]] = None,
                 regression: Optional[Dict[str, Any]] = None) -> M2AOutput:
    weeks = list(weeks) if weeks is not None else [r["week_wednesday"].isoformat() for r in ms.weekly_schedule()]
    tickers = list(tickers)
    legs, diag = compute_leg_metrics(prepare_base(base, weeks), bridge)
    grid = build_grid(legs, tickers, weeks, resamples)
    cells = cell_summary(grid)
    prim, sens, detail = primary_tests(grid)
    excl = iv_exclusion_table(legs, tickers)
    tsum = ticker_summary(legs, tickers)
    conv = convergence_table(legs, bridge)
    gs = gap_share(cells)
    n = len(legs)
    counts: Dict[str, Any] = {"n_legs": n, "n_paired_ticker_weeks": int(legs.drop_duplicates(["ticker", "week_index"]).shape[0]) if n else 0,
                              "by_cohort_type_bucket": {}, "per_ticker_legs": {t: int((legs["ticker"] == t).sum()) for t in tickers},
                              "tickers_with_no_data": [t for t in tickers if not (legs["ticker"] == t).any()]}
    for c in COHORT_ORDER:
        sub_c = legs[legs["ticker"].isin(COHORT_TICKERS[c])]
        counts["by_cohort_type_bucket"][c] = {
            o: {b: int(((sub_c["vol_bucket"] == b) & ((sub_c["option_type"] == o) if o != "both" else True)).sum())
                for b in m1d.BUCKET_NAMES} | {"all": int(((sub_c["option_type"] == o) if o != "both" else
                                                          pd.Series(True, index=sub_c.index)).sum())}
            for o in OPTION_TYPES}
    mism = legs[legs["dividend_class_mismatch"]] if n else legs
    common_legs = legs[legs["iv_common_sample"]] if n else legs
    iv_diff = (common_legs["iv_euro"].to_numpy(float) - common_legs["iv_amer"].to_numpy(float)) if len(common_legs) else np.zeros(0)
    iv_viol = int(np.sum(iv_diff < -1e-6)) if len(iv_diff) else 0
    eq = cells[cells["estimator"] == "equal_stock"]
    flag_counts: Dict[str, int] = {}
    for f in eq["flags"]:
        for tok in str(f).split(";"):
            if tok:
                flag_counts[tok] = flag_counts.get(tok, 0) + 1
    flag_counts = dict(sorted(flag_counts.items()))
    prov: Dict[str, Any] = {"source": source, "git_sha": git_sha(), "bridge": bridge.provenance(),
                            **(extra_provenance or {})}
    summary: Dict[str, Any] = {
        "benchmark_label": BENCHMARK_LABEL, "vrp_label": LABEL_VRP, "source": source, "provenance": prov,
        "frozen_parameters": {
            "crr": {"model": "crr_binomial", "default_steps": STEPS_PRIMARY, "smoothing": "average_n_n_plus_1",
                    "estimator": "control_variate_bsm: max(BSM + EEP_lat, intrinsic)", "convergence_steps": list(CONV_STEPS),
                    "convergence_warning_bps": CONV_WARN_BPS, "max_steps": 20000},
            "iv": {"solver": "Brent (zbrent)", "tol_sigma": 1e-10, "tol_price": 1e-10, "max_iter": 100, "sigma_hi_start": 5.0,
                   "sigma_cap": 20.0, "steps": STEPS_PRIMARY, "reason_codes": list(IV_REASON_CODES)},
            "bootstrap": {"type": "joint calendar-week circular moving-block", "resamples": resamples, "seed": BOOT_SEED,
                          "primary_block": PRIMARY_BLOCK, "sensitivity_blocks": list(SENSITIVITY_BLOCKS),
                          "grid_weeks": len(weeks)},
            "holm": {"alpha": ALPHA, "m": 3, "family": ["H1", "H2", "H3"]},
            "buckets": list(m1d.BUCKET_NAMES), "dividend_class_of": DIVIDEND_CLASS_OF,
            "sparsity_flags": {"min_stocks": m1d.FLAG_MIN_STOCKS, "min_ticker_weeks": m1d.FLAG_MIN_TICKER_WEEKS,
                               "min_calendar_weeks": m1d.FLAG_MIN_CAL_WEEKS, "max_share": m1d.FLAG_MAX_SHARE,
                               "min_per_ticker": m1d.FLAG_MIN_PER_TICKER}},
        "tickers": tickers, "counts": counts,
        "iv": {"n_legs": n, "euro_ok": int((legs["iv_euro_reason"] == "OK").sum()) if n else 0,
               "amer_ok": int(legs["iv_amer_sample"].sum()) if n else 0,
               "common_ok": int(legs["iv_common_sample"].sum()) if n else 0,
               "euro_reason_counts": dict(sorted(legs["iv_euro_reason"].value_counts().to_dict().items())) if n else {},
               "amer_reason_counts": dict(sorted(legs["iv_amer_reason"].value_counts().to_dict().items())) if n else {},
               "iv_ordering_violations": iv_viol,
               "min_iv_euro_minus_amer": float(iv_diff.min()) if len(iv_diff) else None},
        "dividend_class_mismatch": {"n_legs": int(len(mism)), "tickers": sorted(mism["ticker"].unique().tolist()) if n else [],
                                    "rule": "zero_dividend_extension requires q == 0; every other class requires q > 0; "
                                            "classes are fixed by ticker and never reassigned"},
        "early_exercise_floor_binding_legs": int(legs["eep_floor_binding"].sum()) if n else 0,
        "convergence_warning_legs": int(legs["convergence_warning"].sum()) if n else 0,
        "american_bsm_vs_model_60d_max_abs_diff": diag["american_bsm_vs_model_60d_max_abs_diff"],
        "primary_tests": json.loads(prim.to_json(orient="records")), "primary_test_detail": detail,
        "gap_share": gs, "sparsity_flag_counts_equal_stock_cells": flag_counts,
        "regression": regression if regression is not None else {"status": "not_run"},
        "limitations": LIMITATIONS, "exploratory": False,
        "exploratory_guardrail": "all reported cells are pre-registered (exploratory = false); any post-hoc subgroup, "
                                 "alternative sigma/N/estimator must be tagged exploratory = true",
        "interpretation": interpretation(detail, prim, source)}
    return M2AOutput(legs, cells, prim, sens, excl, tsum, conv, regression or {}, summary)


def check_cache_complete(inputs: M1CInputs, tickers: Sequence[str]) -> None:
    """Fail loudly if a required cached file is missing (MSTR has no option parquet and stays visible as ``no_data``)."""
    problems = []
    for t in tickers:
        ti = inputs.tickers.get(t)
        if ti is None:
            problems.append(f"{t}: not loaded")
            continue
        if t == "MSTR":
            continue
        if ti.options is None:
            problems.append(f"{t}: options cache missing")
        if ti.raw_bars is None:
            problems.append(f"{t}: adj-raw bars missing")
        if ti.adj_bars is None:
            problems.append(f"{t}: adj-all bars missing")
        if "corporate_actions_missing" in ti.notes:
            problems.append(f"{t}: corporate actions cache missing")
    if problems:
        raise DataError("required cached input files are missing (zero network calls are made): " + "; ".join(problems))


def write_regression_report(report: Dict[str, Any], output_dir: Path | str) -> Path:
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    path = p / "m2a_regression_report.json"
    path.write_text(json.dumps(st._clean(report), indent=2), encoding="utf-8")
    return path


def binary_provenance(bridge: Any) -> Dict[str, Any]:
    b = getattr(bridge, "binary", None)
    if b is None:
        return {"path": None, "sha256": None, "note": "no native binary (offline stub bridge)"}
    return {"path": str(b), "sha256": sha256_file(b),
            "ctest": "not executed by this script; ctest status of the exact binary is recorded by the C++ workstream"}


def run_cached(inputs: M1CInputs, bridge: BatchPricerBridge, source: str, tickers: Sequence[str], data_dir: Path | str,
               m1a_dir: Path | str, m1b_results: Path | str, m1c_results: Path | str, m1d_results: Path | str,
               output_dir: Path | str, resamples: int = BOOT_RESAMPLES,
               schedule: Optional[List[Dict[str, Any]]] = None, skip_m1a: bool = False) -> M2AOutput:
    """Regenerate M1D, run every mandatory §3.8 check, then the M2A analysis.  Writes ``m2a_regression_report.json`` in all
    cases and raises :class:`RegressionError` BEFORE any M2A estimate is computed or written when a check fails."""
    schedule = schedule if schedule is not None else ms.weekly_schedule()
    weeks = [r["week_wednesday"].isoformat() for r in schedule]
    tickers = list(tickers)
    check_cache_complete(inputs, tickers)
    runs, memo_info = regenerate_m1d(inputs, tickers, bridge, source, schedule)
    results = results_frame(runs, tickers)
    report: Dict[str, Any] = {"status": "running", "tolerance": 0.0, "tickers": tickers, "binary": binary_provenance(bridge),
                              "regeneration": memo_info, "checks": {}}
    failures: List[str] = []

    def run_check(name: str, fn: Callable[[], Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        try:
            out = fn()
        except (RegressionError, DataError) as exc:
            report["checks"][name] = {"status": "FAILED", "error": str(exc)[:4000]}
            failures.append(name)
            return None
        report["checks"][name] = out
        return out

    if skip_m1a:
        report["checks"]["M1A"] = {"status": "not_run", "reason": "SPY not in the run universe"}
    else:
        run_check("M1A", lambda: m1a_check(data_dir, m1a_dir))
    run_check("M1B", lambda: m1b_check(runs, m1b_results))
    run_check("M1C", lambda: m1c_check(runs, m1c_results))
    m1d_rep = run_check("M1D", lambda: m1d_check(results, m1d_results, tickers))
    batch_prices = {}
    for r in results.itertuples(index=False):
        batch_prices[(r.option_type, float(r.spot), float(r.strike), float(r.T_years), float(r.rate_r),
                      float(r.div_yield_q), float(r.vol_60d))] = float(r.model_60d)
        batch_prices[(r.option_type, float(r.spot), float(r.strike), float(r.T_years), float(r.rate_r),
                      float(r.div_yield_q), float(r.vol_20d))] = float(r.model_20d)
    sample = legacy_cli_sample(list(batch_prices), batch_prices, bridge)
    cols = (m1d_rep or {}).get("column_max_abs_diff", {})
    if sample["status"] == "MISMATCH":
        report["checks"]["CLI_legacy"] = {"status": "FAILED", "legacy_cli_sample": sample}
        failures.append("CLI_legacy")
    if failures:
        report["status"] = "failed"
        write_regression_report(report, output_dir)
        raise RegressionError("mandatory M2A regression check(s) failed before any estimate was computed: "
                              + ", ".join(failures) + "; see m2a_regression_report.json")
    out = run_analysis(results, bridge, source, tickers, resamples, weeks,
                       {"cache_input_files": inputs.provenance.get("input_files", {}),
                        "binary": binary_provenance(bridge), "european_batch": memo_info,
                        "baseline_files": {k: v for c in report["checks"].values() if isinstance(c, dict)
                                           for k, v in (c.get("baseline_files") or {}).items()}},
                       report)
    # CLI legacy: batch European price == M1D model_20d/model_60d bitwise (verified by exact M1D match) and the
    # American response's BSM leg == model_60d, plus the single-process spot check against the native binary.
    diag_bsm = out.summary["american_bsm_vs_model_60d_max_abs_diff"]
    cli = {"status": "match" if cols.get("model_20d") == 0.0 and cols.get("model_60d") == 0.0 and diag_bsm == 0.0
           and sample["status"] != "MISMATCH" else "MISMATCH", "n_legs": int(len(results)),
           "batch_vs_m1d_model_20d_max_abs_diff": cols.get("model_20d"),
           "batch_vs_m1d_model_60d_max_abs_diff": cols.get("model_60d"),
           "american_response_bsm_european_price_vs_model_60d_max_abs_diff": diag_bsm, "legacy_cli_sample": sample,
           "n_unique_european_price_requests": memo_info["n_unique_european_price_requests"]}
    report["checks"]["CLI_legacy"] = cli
    report["checks"]["C++"] = {"status": "recorded", **binary_provenance(bridge)}
    if cli["status"] != "match":
        report["status"] = "failed"
        write_regression_report(report, output_dir)
        raise RegressionError("CLI legacy check failed: " + json.dumps(cli, default=str))
    report["status"] = "passed"
    write_regression_report(report, output_dir)
    out.regression = report
    out.summary["regression"] = report
    return out


# ======================================================================================
# Outputs
# ======================================================================================
def _pick(cells: pd.DataFrame, **flt: Any) -> Optional[pd.Series]:
    sel = cells
    for k, v in flt.items():
        sel = sel[sel[k] == v]
    return sel.iloc[0] if len(sel) else None


def _tag(source: str) -> str:
    return "OFFLINE FIXTURE (synthetic, not market data)" if source == "offline_fixture" else f"cached EOD option mids ({source})"


def _bar(ax: Any, x: float, row: Optional[pd.Series], width: float, color: str) -> None:
    if row is None or _opt(row["estimate"]) is None:
        m1d._bar_ci(ax, x, None, None, None, width, color)
        return
    m1d._bar_ci(ax, x, _opt(row["estimate"]), _opt(row["ci_low"]), _opt(row["ci_high"]), width, color)


def write_charts(out: M2AOutput, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    tag = _tag(out.summary["source"])
    cells = out.cells[out.cells["estimator"] == "equal_stock"]
    # ---- chart 1: EEP by dividend class (call / put)
    fig, ax = plt.subplots(figsize=(10, 5.4))
    classes = [("combined_15", c) for c in DIVIDEND_CLASSES[:3]] + [("SPY", DIVIDEND_CLASSES[3])]
    for i, (coh, dcls) in enumerate(classes):
        for j, (opt, color) in enumerate((("call", "tab:blue"), ("put", "tab:red"))):
            _bar(ax, i + (j - 0.5) * 0.36, _pick(cells, metric="eep_60_bps", sample="all", cohort=coh, vol_bucket="all",
                                                 dividend_class=dcls, ex_div_split="all", option_type=opt), 0.34, color)
    ax.axhline(0, color="k", lw=1.0)
    ax.set_xticks(range(len(classes)), [c.replace("_", "\n") for _, c in classes], fontsize=8)
    ax.set_ylabel("early-exercise premium at sigma60 (bps of spot), equal-stock mean")
    ax.legend(handles=[Patch(color="tab:blue", label="call"), Patch(color="tab:red", label="put")], fontsize=8)
    ax.set_title("EEP = P_Amer(sigma60) - BSM(sigma60) by pre-registered dividend class (95% joint week-block CI)\n"
                 "continuous-q model: call EEP is mis-stated around discrete ex-dates", fontsize=9)
    fig.suptitle(f"{BENCHMARK_LABEL}  [{tag}]", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "m2a_eep_by_dividend_class.png", dpi=130)
    plt.close(fig)
    # ---- chart 2: IV - RV60 spread by bucket
    fig, ax = plt.subplots(figsize=(10, 5.4))
    colors = {"original_9": "tab:blue", "additional_6": "tab:red", "combined_15": "tab:gray"}
    for bi, b in enumerate(m1d.BUCKET_NAMES):
        for ci, coh in enumerate(("original_9", "additional_6", "combined_15")):
            _bar(ax, bi + (ci - 1) * 0.27, _pick(cells, metric="vrp_amer_volpts", sample="iv_amer_sample", cohort=coh,
                                                 vol_bucket=b, dividend_class="all", ex_div_split="all",
                                                 option_type="both"), 0.25, colors[coh])
    ax.axhline(0, color="k", lw=1.0)
    ax.set_xticks(range(4), ["<20%", "20-40%", "40-60%", ">=60%"])
    ax.set_xlabel("trailing 120d volatility bucket (causal)")
    ax.set_ylabel(f"{LABEL_VRP}: 100 (IV_amer - sigma60), vol pts")
    ax.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], fontsize=8)
    ax.set_title(f"{LABEL_VRP} by volatility bucket (equal-stock mean, 95% joint week-block CI; backward-looking, "
                 "not a forward VRP)", fontsize=9)
    fig.suptitle(f"{BENCHMARK_LABEL}  [{tag}]", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "m2a_vrp_by_bucket.png", dpi=130)
    plt.close(fig)
    # ---- chart 3: |error| European vs American
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for ci, coh in enumerate(COHORT_ORDER):
        for j, (metric, color) in enumerate((("abs_err_euro_bps", "tab:orange"), ("abs_err_amer_bps", "tab:green"))):
            _bar(ax, ci + (j - 0.5) * 0.36, _pick(cells, metric=metric, sample="all", cohort=coh, vol_bucket="all",
                                                  dividend_class="all", ex_div_split="all", option_type="both"), 0.34, color)
    ax.set_xticks(range(len(COHORT_ORDER)), list(COHORT_ORDER))
    ax.set_ylabel("|model(sigma60) - mid| (bps of spot), equal-stock mean")
    ax.legend(handles=[Patch(color="tab:orange", label="European BSM(sigma60)"),
                       Patch(color="tab:green", label="American CRR(sigma60)")], fontsize=8)
    ax.set_title("Absolute pricing error vs mid: European vs American at sigma60 (95% joint week-block CI)", fontsize=9)
    fig.suptitle(f"{BENCHMARK_LABEL}  [{tag}]", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "m2a_abs_err_euro_vs_amer.png", dpi=130)
    plt.close(fig)


def write_outputs(out: M2AOutput, output_dir: Path | str) -> Path:
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    out.legs.to_csv(p / "m2a_leg_results.csv", index=False)
    out.cells.to_csv(p / "m2a_cell_summary.csv", index=False)
    out.primary.to_csv(p / "m2a_primary_tests.csv", index=False)
    out.sensitivity.to_csv(p / "m2a_block_sensitivity.csv", index=False)
    out.exclusions.to_csv(p / "m2a_iv_exclusions.csv", index=False)
    out.ticker_summary.to_csv(p / "m2a_ticker_summary.csv", index=False)
    out.convergence.to_csv(p / "m2a_convergence.csv", index=False)
    write_regression_report(out.regression if out.regression else {"status": "not_run"}, p)
    (p / "summary_metrics.json").write_text(json.dumps(st._clean(out.summary), indent=2), encoding="utf-8")
    write_charts(out, p)
    return p


# ======================================================================================
# CLI
# ======================================================================================
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M2A: American CRR early-exercise premium, implied volatility and the "
                                             f"'{LABEL_VRP}' on the cached M1B-M1D legs (zero network calls).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--use-cache", action="store_true", help="read inputs cached under --data-dir (default mode)")
    mode.add_argument("--offline-fixture", action="store_true",
                      help="committed SYNTHETIC fixture + pure-Python stub bridge (source=offline_fixture; never market data)")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--output-dir", help="default outputs/m2a (outputs/m2a_offline for the fixture)")
    ap.add_argument("--pricer-bin", help="path to the M2A-capable bsm_pricer_cli (else QTLAB_PRICER_BIN / build\\Release)")
    ap.add_argument("--bootstrap-resamples", type=int, default=BOOT_RESAMPLES)
    ap.add_argument("--skip-regressions", action="store_true",
                    help="ONLY allowed with --offline-fixture (synthetic data has no M1A-M1D baselines); refused with --use-cache")
    ap.add_argument("--m1a-dir", default="outputs/m1", help="M1A baseline directory (spy_vol_forecasts.csv, summary_metrics.json)")
    ap.add_argument("--m1b-results", default="outputs/m1b/spy_m1b_contract_results.csv")
    ap.add_argument("--m1c-results", default="outputs/m1c/m1c_contract_results.csv")
    ap.add_argument("--m1d-results", default="outputs/m1d/m1d_contract_results.csv")
    ap.add_argument("--tickers", help="comma-separated subset of the 16-ticker universe (default: all 16; subsets are for "
                                      "debugging - regressions then compare only the selected tickers)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.skip_regressions and not args.offline_fixture:
        ap.error("--skip-regressions is only permitted together with --offline-fixture (never with --use-cache)")
    if args.bootstrap_resamples < 1:
        ap.error("--bootstrap-resamples must be >= 1")
    tickers = dd.parse_tickers(args.tickers)
    out_dir = Path(args.output_dir) if args.output_dir else Path("outputs/m2a_offline" if args.offline_fixture else "outputs/m2a")
    if args.offline_fixture:
        from .m2a_fixture import SOURCE, StubBatchBridge, build_fixture_legs, load_spec

        source = SOURCE
        bridge: BatchPricerBridge = BatchPricerBridge(args.pricer_bin) if args.pricer_bin else StubBatchBridge()
        base = build_fixture_legs()
        all_tickers = list(dd.ALL_TICKERS) if not args.tickers else tickers
        if args.tickers:
            base = base[base["ticker"].isin(all_tickers)].reset_index(drop=True)
        report = {"status": "skipped_offline_fixture", "reason": "synthetic fixture has no M1A-M1D baselines",
                  "label": load_spec()["label"], "binary": binary_provenance(bridge)}
        out = run_analysis(base, bridge, source, all_tickers, args.bootstrap_resamples, None,
                           {"fixture": load_spec()["label"], "warning": load_spec()["warning"], "binary": report["binary"]},
                           report)
    else:
        bridge = BatchPricerBridge(args.pricer_bin)
        source = "m1d_cache"
        sched = ms.weekly_schedule()
        sched_dates = [r["scheduled_date"] for r in sched if r["scheduled_date"] is not None]
        treasury_p = Path(args.data_dir) / md.TREASURY_NAME
        if not treasury_p.is_file():
            raise DataError(f"required cached Treasury file missing (zero network calls are made): {treasury_p}")
        try:
            inputs = dd.load_inputs(args.data_dir, tickers, sched_dates, None)
        except FileNotFoundError as exc:
            raise DataError(f"required cached input file missing (zero network calls are made): {exc}") from None
        out = run_cached(inputs, bridge, source, tickers, args.data_dir, args.m1a_dir, args.m1b_results,
                         args.m1c_results, args.m1d_results, out_dir, args.bootstrap_resamples, sched,
                         skip_m1a=dd.REFERENCE not in tickers)
    write_outputs(out, out_dir)
    s = out.summary
    print(f"{BENCHMARK_LABEL} | source={source}")
    print(f"regression: {out.regression.get('status')} | legs={s['counts']['n_legs']} | "
          f"IV ok (euro/amer/common)={s['iv']['euro_ok']}/{s['iv']['amer_ok']}/{s['iv']['common_ok']}")
    for r in out.primary.itertuples(index=False):
        p = r.p_two_sided if r.direction == "two_sided" else r.p_dir
        print(f"  {r.hypothesis}: est={_fmt(_opt(r.estimate))} CI=[{_fmt(_opt(r.ci_low))},{_fmt(_opt(r.ci_high))}] "
              f"p={_fmt(_opt(p), 4).lstrip('+')} holm_reject={r.reject_null} status={r.status}")
    print(f"Interpretation: {s['interpretation']}")
    print(f"Outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
