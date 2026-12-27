"""M2B: causal EWMA historical volatility vs. rolling 20d/60d baselines (Track 1 + Track 2).

Frozen pre-analysis contract: ``docs/m2b_spec.md`` (parent task: ``M2B-001``).

* Track 1 (realised-volatility forecasting, 2022-01..2025-12):
    - Panel 1A: ``SPY`` (48 month-ends; M1A ``adj-all`` series; ``0.0`` in-process / ``<= 1e-12`` CSV regression).
    - Panel 1B: ``combined_15`` single-name equities (incl. ``MSTR``, excl. ``SPY``; 47 eligible month-ends
      ``2022-01..2025-11`` on full cache because ``2025-12`` is deterministically truncated).
    - Equal-stock-weighted + pooled MAE in annualised vol percentage points; circular month-block bootstrap
      (``L_month = 3``, sensitivity ``{1, 2, 3, 6}``, ``B = 10,000``, ``seed = 20260301``).
* Track 2 (EOD option-quote European BSM benchmark for American-style equity/ETF options, 96 scheduled Wednesdays,
  ``[21, 45]`` DTE):
    - Reuses M1B/M1C/M1D contract selection, quote filters, Treasury lag, split/stock-dividend basis verification,
      and C++17 ``bsm_pricer_cli.exe`` unchanged (only ``--vol`` varies across ``VOL_KEYS``).
    - ``MSTR`` remains permanently visible in coverage/summary tables as ``no_data``.
    - Primary ``H1``: equal-stock-weighted mean ``D_ewma094_60 < 0`` on ``combined_15`` (96-week master grid,
      ``L = 6``, sensitivity ``{2, 4, 6, 8, 12}``, ``B = 10,000``, ``seed = 20260301``).
    - Secondary ``S1`` (``cooldown`` vs. ``rising_or_flat``), ``S2`` (4 fixed ``vol_120d`` buckets),
      ``S3`` (``lambda`` shape-vs-horizon grid & demeaned check), ``S4`` (leave-one-stock-out).

No fair-value, implied-volatility, VRP, arbitrage, or tradable-mispricing claim is made.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import warnings
from bisect import bisect_left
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
from . import m1d_extreme_vol_study as m1d
from . import volatility_study as vs
from .alpaca_client import MarketData
from .m1c_data import M1CInputs, TickerInputs
from .nyse_calendar import expected_sessions, last_expected_session_of_month
from .pricer_bridge import PricerBridge, PricerError

# --------------------------------------------------------------------------------------
# Frozen specification constants (docs/m2b_spec.md)
# --------------------------------------------------------------------------------------
BENCHMARK_LABEL = st.BENCHMARK_LABEL
RegressionError = st.RegressionError

VOL_KEYS: Tuple[str, ...] = ("20d", "60d", "ewma_094", "ewma_090", "ewma_097", "ewma_pre", "ewma_094_dem")
EWMA_VOL_KEYS: Tuple[str, ...] = ("ewma_094", "ewma_090", "ewma_097", "ewma_pre", "ewma_094_dem")
S3_KEYS: Tuple[str, ...] = ("ewma_090", "ewma_094", "ewma_097", "ewma_pre", "ewma_094_dem")

LAMBDA_PRIMARY = 0.94
LAMBDA_SHORT = 0.90
LAMBDA_LONG = 0.97
LAMBDA_TUNE_GRID: Tuple[float, ...] = (0.88, 0.90, 0.92, 0.94, 0.96, 0.97, 0.98)
FIXED_LAMBDA_MAP: Dict[str, float] = {
    "ewma_094": LAMBDA_PRIMARY,
    "ewma_090": LAMBDA_SHORT,
    "ewma_097": LAMBDA_LONG,
}

CALIB_START_DATE = dt.date(2022, 1, 1)
CALIB_CUTOFF_END = dt.date(2023, 12, 31)
CALIB_FIRST_MONTH = (2022, 1)
CALIB_LAST_MONTH = (2023, 12)
CALIB_TIE_TOL = 1e-12
OOS_START_YEAR = 2024

TRACK1_MIN_CONTIGUOUS = 60
TRACK2_MIN_CONTIGUOUS = st.REGIME_WINDOW  # 120
TRACK1_PRIMARY_BLOCK_MONTHS = 3
TRACK1_SENSITIVITY_BLOCKS_MONTHS: Tuple[int, ...] = (1, 2, 3, 6)
TRACK2_PRIMARY_BLOCK = st.PRIMARY_BLOCK  # 6
TRACK2_SENSITIVITY_BLOCKS: Tuple[int, ...] = tuple(sorted(st.SENSITIVITY_BLOCKS))  # (2, 4, 6, 8, 12)

BOOT_SEED = st.BOOT_SEED  # 20260301
BOOT_RESAMPLES = st.BOOT_RESAMPLES  # 10_000
TIE_EPS_BPS = st.TIE_EPS_BPS  # 1e-9

CSV_REGRESSION_TOL = 1e-12
M1D_REGRESSION_TOL = m1d.M1D_REGRESSION_TOL  # 0.0

COHORT_ORDER: Tuple[str, ...] = ("combined_15", "original_9", "additional_6")
S2_COHORT_ORDER: Tuple[str, ...] = dd.COHORT_ORDER  # ("additional_6", "original_9", "combined_15")

# (score_name, est_a, est_b, orthogonal_label) — negative favors est_a over est_b
SCORE_DEFS: Tuple[Tuple[str, str, str, str], ...] = (
    ("D_bps", "20d", "60d", "m1d_anchor_20d_vs_60d"),
    ("D_ewma094_60", "ewma_094", "60d", "primary_riskmetrics_vs_60d"),
    ("D_ewma094_20", "ewma_094", "20d", "secondary_riskmetrics_vs_20d"),
    ("D_ewma_090_60", "ewma_090", "60d", "decay_short_vs_60d"),
    ("D_ewma_090_20", "ewma_090", "20d", "shape_short_horizon"),
    ("D_ewma_097_60", "ewma_097", "60d", "shape_long_horizon"),
    ("D_ewma_097_20", "ewma_097", "20d", "decay_long_vs_20d"),
    ("D_ewma_pre_60", "ewma_pre", "60d", "causal_tuned_vs_60d"),
    ("D_ewma_pre_20", "ewma_pre", "20d", "causal_tuned_vs_20d"),
    ("D_ewma_094_dem_60", "ewma_094_dem", "60d", "demeaned_vs_60d"),
    ("D_ewma_094_dem_20", "ewma_094_dem", "20d", "demeaned_vs_20d"),
    ("D_ewma_094_dem_vs_094", "ewma_094_dem", "ewma_094", "centering"),
    ("D_ewma_pre_vs_094", "ewma_pre", "ewma_094", "causal_tuning"),
)
SCORE_BY_NAME: Dict[str, Tuple[str, str, str]] = {s: (a, b, lbl) for s, a, b, lbl in SCORE_DEFS}
PRIMARY_SCORE = "D_ewma094_60"
S1_SCORES: Tuple[str, ...] = ("D_ewma094_60", "D_ewma094_20", "D_bps")
S2_SCORES: Tuple[str, ...] = ("D_ewma094_60", "D_ewma094_20", "D_bps")
S3_SCORES: Tuple[str, ...] = (
    "D_ewma_090_60", "D_ewma_090_20",
    "D_ewma094_60", "D_ewma094_20",
    "D_ewma_097_60", "D_ewma_097_20",
    "D_ewma_pre_60", "D_ewma_pre_20",
    "D_ewma_094_dem_60", "D_ewma_094_dem_20",
    "D_ewma_094_dem_vs_094", "D_ewma_pre_vs_094",
)
S4_SCORES: Tuple[str, ...] = ("D_ewma094_60", "D_ewma094_20")

# Exact column lists
def _track1_columns() -> List[str]:
    cols = [
        "ticker", "cohort", "month", "forecast_date", "target_end_date",
        "n_contiguous_returns", "span_start_date",
        "sigma_hat_20d", "sigma_hat_60d",
    ]
    cols += [f"sigma_hat_{k}" for k in EWMA_VOL_KEYS]
    cols += ["sigma_real_20d", "abs_err_20d_pct_pts", "abs_err_60d_pct_pts"]
    cols += [f"abs_err_{k}_pct_pts" for k in EWMA_VOL_KEYS]
    cols += ["diff_20d_minus_60d"]
    for k in EWMA_VOL_KEYS:
        cols += [f"diff_{k}_minus_60d", f"diff_{k}_minus_20d"]
    cols += ["regime", "in_sample_calibration", "period_label", "lambda_pre", "eligible", "exclusion_reason", "source"]
    return cols


TRACK1_COLUMNS = _track1_columns()


def _track2_result_columns() -> List[str]:
    cols = list(st.RESULT_COLUMNS)
    for k in EWMA_VOL_KEYS:
        cols += [f"vol_{k}", f"model_{k}", f"err_{k}", f"abs_err_{k}", f"inside_spread_{k}", f"dist_outside_{k}"]
    cols += ["D_ewma094_60", "D_ewma094_20"]
    for k in EWMA_VOL_KEYS:
        cols += [f"D_{k}_60", f"D_{k}_20"]
    cols += [
        "D_ewma_094_dem_vs_094", "D_ewma_pre_vs_094",
        "put_early_exercise_bound_flag_ewma",
        "bucket", "regime_cooldown", "regime_label",
        "ewma_n_contiguous_returns", "ewma_span_start_date", "ewma_lambda_pre",
    ]
    return cols


RESULT_COLUMNS = _track2_result_columns()
LOG_COLUMNS = list(st.LOG_COLUMNS) + ["ewma_n_contiguous_returns", "ewma_span_start_date", "regime_label"]

TRACK1_SUMMARY_COLUMNS = [
    "track", "level", "cohort", "ticker", "period", "regime", "comparison", "est_a", "est_b",
    "in_sample_calibration", "n_contributing_stocks", "contributing_tickers", "n_months",
    "n_stock_months", "mae_a_eq_wt_pct_pts", "mae_b_eq_wt_pct_pts",
    "mean_diff_eq_wt_pct_pts", "mean_diff_pooled_pct_pts",
    "naive_se_pct_pts", "naive_t_stat", "wins_a", "losses_a", "ties", "pct_wins_a",
    "primary_block", "ci95_low", "ci95_high", "bootstrap_se",
    "p_two_sided", "p_directional_lt_zero", "p_boot_ge_zero", "n_valid_resamples",
    "block_length_sensitivity", "note",
]

LAMBDA_CALIB_COLUMNS = [
    "scope", "lambda", "half_life_sessions", "com_inf_sessions", "n_eff_inf",
    "n_calibration_tickers", "calibration_tickers", "n_months", "n_stock_months",
    "window_start", "window_end", "max_target_end_date",
    "mae_eq_wt_pct_pts", "mae_pooled_pct_pts", "min_mae_pct_pts", "diff_from_min_pct_pts",
    "is_selected", "tie_broken", "tied_candidates", "tie_tol_pct_pts", "source",
]

COHORT_SUMMARY_COLUMNS = [
    "cohort", "is_reference", "score", "est_a", "est_b", "orthogonal_label",
    "n_contributing_stocks", "contributing_tickers", "n_paired_ticker_weeks", "n_calendar_weeks",
    "mean_eq_wt_bps", "mean_pooled_bps", "wins_a", "losses_a", "ties", "pct_wins_a",
    "mae_a_usd", "mae_b_usd", "mae_a_bps", "mae_b_bps",
    "bias_a_usd", "bias_b_usd", "inside_spread_a_pct", "inside_spread_b_pct",
    "dist_outside_a_usd_all", "dist_outside_b_usd_all",
    "dist_outside_a_usd_outside_only", "dist_outside_b_usd_outside_only",
    "primary_block", "ci95_low", "ci95_high", "bootstrap_se",
    "p_two_sided", "p_directional_lt_zero", "p_boot_ge_zero", "n_valid_resamples",
    "block_length_sensitivity", "exploratory",
]

REGIME_COOLDOWN_COLUMNS = [
    "level", "cohort", "ticker", "score", "est_a", "est_b",
    "n_contributing_stocks", "contributing_tickers", "stocks_missing_a_regime",
    "n_paired_ticker_weeks", "n_calendar_weeks", "n_cooldown", "n_rising_or_flat",
    "mean_eq_wt_bps", "mean_pooled_bps", "mean_cooldown_bps", "mean_rising_or_flat_bps",
    "wins_a", "losses_a", "ties", "pct_wins_a",
    "primary_block", "ci95_low", "ci95_high", "bootstrap_se",
    "p_two_sided", "p_directional_lt_zero", "p_boot_ge_zero", "n_valid_resamples",
    "block_length_sensitivity", "flags", "exploratory",
]

BUCKET_SUMMARY_COLUMNS = [
    "cohort", "bucket", "score", "est_a", "est_b",
    "n_contributing_stocks", "contributing_tickers", "n_paired_ticker_weeks", "n_calendar_weeks",
    "max_single_ticker_share", "min_ticker_weeks",
    "mean_eq_wt_bps", "mean_pooled_bps", "mae_a_usd", "mae_b_usd", "mae_a_bps", "mae_b_bps",
    "wins_a", "losses_a", "ties", "pct_wins_a",
    "primary_block", "ci95_low", "ci95_high", "bootstrap_se",
    "p_two_sided", "p_directional_lt_zero", "p_boot_ge_zero", "n_valid_resamples",
    "block_length_sensitivity", "flags", "per_stock_ticker_weeks", "per_stock_mean_bps", "exploratory",
]

LAMBDA_GRID_COLUMNS = [
    "cohort", "is_reference", "regime", "score", "est_a", "est_b", "orthogonal_label",
    "lambda_a", "n_contributing_stocks", "contributing_tickers", "n_paired_ticker_weeks", "n_calendar_weeks",
    "mean_eq_wt_bps", "mean_pooled_bps", "wins_a", "losses_a", "ties", "pct_wins_a",
    "primary_block", "ci95_low", "ci95_high", "bootstrap_se",
    "p_two_sided", "p_directional_lt_zero", "p_boot_ge_zero", "n_valid_resamples",
    "block_length_sensitivity", "flags", "exploratory",
]

LOO_COLUMNS = [
    "score", "cohort", "omitted_ticker", "n_stocks", "remaining_tickers",
    "estimate_bps", "delta_vs_full_bps",
    "ci95_low", "ci95_high", "ci_width", "bootstrap_se",
    "p_two_sided", "p_directional_lt_zero", "n_valid_resamples",
]


# --------------------------------------------------------------------------------------
# Generic numerical / JSON / null-safe formatting helpers
# --------------------------------------------------------------------------------------
def _opt_float(v: Any) -> Optional[float]:
    """``None`` for ``None`` / NaN / NA / non-finite (object-dtype safe), else ``float(v)``."""
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return float(int(v))
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    f = float(v)
    return f if math.isfinite(f) else None


def _clean_json(o: Any) -> Any:
    """Recursively convert objects to strictly finite JSON-serializable values (no NaN/Infinity)."""
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean_json(v) for v in o.tolist()]
    if isinstance(o, np.generic):
        o = o.item()
    if o is None:
        return None
    if isinstance(o, bool):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, (dt.date, dt.datetime)):
        return o.isoformat()
    try:
        if pd.isna(o):
            return None
    except (TypeError, ValueError):
        pass
    return st._clean(o)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt(x: Optional[float], nd: int = 2) -> str:
    f = _opt_float(x)
    return "n/a" if f is None else f"{f:+.{nd}f}"


def _classify_pair(val: float, eps: float = TIE_EPS_BPS) -> str:
    """Negative favors estimator A; ``|val| <= eps`` is a tie."""
    if val < -eps:
        return "a"
    if val > eps:
        return "b"
    return "tie"


# --------------------------------------------------------------------------------------
# Pure causal EWMA volatility estimator (docs/m2b_spec.md §2)
# --------------------------------------------------------------------------------------
def _validate_lambda(lam: float) -> float:
    f = float(lam)
    if not (math.isfinite(f) and 0.0 < f < 1.0):
        raise ValueError(f"EWMA decay lambda must satisfy 0 < lambda < 1, got {lam!r}")
    return f


def ewma_weights(lam: float, n: int) -> List[float]:
    """Finite-sample normalized EWMA weights ``w_s = ((1 - lam) / (1 - lam**n)) * lam**s`` for ``s = 0..n-1``.

    ``s = 0`` weights the most recent return ``r_m``; ``s = n - 1`` weights the oldest return ``r_{m - n + 1}``.
    Uses ``-math.expm1(n * math.log(lam))`` for ``1 - lam**n``.
    """
    lam = _validate_lambda(lam)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"EWMA return count n must be an integer >= 1, got {n!r}")
    denom = -math.expm1(n * math.log(lam))
    scale = (1.0 - lam) / denom
    return [scale * (lam ** s) for s in range(n)]


def ewma_demeaned_denom(lam: float, n: int) -> float:
    """Closed-form reliability-weights denominator ``1 - sum(w_s**2)`` without catastrophic cancellation.

    Algebraically equal to ``2 * lam * (1 - lam**(n - 1)) / ((1 + lam) * (1 - lam**n))``; strictly > 0 for ``n >= 2``.
    """
    lam = _validate_lambda(lam)
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(f"demeaned EWMA denominator requires integer n >= 2, got {n!r}")
    num = 2.0 * lam * (-math.expm1((n - 1) * math.log(lam)))
    den = (1.0 + lam) * (-math.expm1(n * math.log(lam)))
    return num / den


def ewma_effective_horizon(lam: float, n: Optional[int] = None) -> Dict[str, Any]:
    """Half-life, center-of-mass lag, Kish effective sample size, and 90% mass lag."""
    lam = _validate_lambda(lam)
    log_lam = math.log(lam)
    out: Dict[str, Any] = {
        "lambda": lam,
        "half_life_sessions": math.log(0.5) / log_lam,
        "com_inf_sessions": lam / (1.0 - lam),
        "n_eff_inf": (1.0 + lam) / (1.0 - lam),
        "lag_90pct_mass_sessions": int(math.ceil(math.log(0.1) / log_lam)),
    }
    if n is not None:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n!r}")
        lam_n = lam ** n
        one_minus_lam_n = -math.expm1(n * log_lam)
        out.update(
            {
                "n": int(n),
                "lam_pow_n": lam_n,
                "com_n_sessions": (lam / (1.0 - lam)) - (n * lam_n) / one_minus_lam_n,
                "n_eff_n": ((1.0 + lam) / (1.0 - lam)) * (one_minus_lam_n / (1.0 + lam_n)),
            }
        )
    return out


def contiguous_span_start(dates: Sequence[dt.date], m: int, idx: st.SessionIndex) -> int:
    """Earliest index ``a <= m`` such that ``dates[a..m]`` are ``m - a + 1`` consecutive expected NYSE sessions.

    Restarts causally after any missing expected NYSE session; multi-day return ``returns[a]`` is never included
    when consuming returns ``returns[a + 1 : m + 1]``.
    """
    if m < 0 or m >= len(dates):
        raise ValueError(f"evaluation index m={m} out of range for len(dates)={len(dates)}")
    p_cur = idx.pos.get(dates[m])
    if p_cur is None:
        return m
    a = m
    while a > 0:
        p_prev = idx.pos.get(dates[a - 1])
        if p_prev is None or p_cur - p_prev != 1:
            break
        a -= 1
        p_cur = p_prev
    return a


def ewma_variance_zero_mean(returns: Sequence[float], start_idx: int, end_idx: int, lam: float) -> float:
    """Exact O(1)-step finite-sample normalized zero-mean EWMA variance over ``returns[start_idx + 1 .. end_idx]``.

    Recursion from ``S_a = 0, W_a = 0``: ``S_u = lam * S_{u-1} + (1 - lam) * r_u^2``,
    ``W_u = lam * W_{u-1} + (1 - lam)``, ``v = S_m / W_m``. Returns exact ``0.0`` on constant zero returns.
    """
    lam = _validate_lambda(lam)
    if start_idx < 0 or end_idx >= len(returns) or end_idx < start_idx + 1:
        raise ValueError(
            f"invalid return span start_idx={start_idx}, end_idx={end_idx} for len(returns)={len(returns)}"
        )
    one_minus = 1.0 - lam
    s_acc = 0.0
    w_acc = 0.0
    for u in range(start_idx + 1, end_idx + 1):
        r = float(returns[u])
        if not math.isfinite(r):
            raise ValueError(f"non-finite return at index {u}: {r!r}")
        s_acc = lam * s_acc + one_minus * (r * r)
        w_acc = lam * w_acc + one_minus
    v = s_acc / w_acc
    return 0.0 if v <= 0.0 else v


def ewma_variance_demeaned(returns: Sequence[float], start_idx: int, end_idx: int, lam: float) -> float:
    """Reliability-weights bias-corrected demeaned EWMA variance over ``returns[start_idx + 1 .. end_idx]``.

    Always computes centered deviations ``(r - r_bar)^2`` with ``math.fsum`` and closed-form denominator
    ``1 - sum(w_s^2)`` (never one-pass ``E[r^2] - E[r]^2``). Requires ``N = end_idx - start_idx >= 2``.
    """
    lam = _validate_lambda(lam)
    n = end_idx - start_idx
    if start_idx < 0 or end_idx >= len(returns) or n < 2:
        raise ValueError(
            f"demeaned EWMA requires N>=2 valid returns; got start_idx={start_idx}, end_idx={end_idx}, len={len(returns)}"
        )
    w = ewma_weights(lam, n)
    r_lag = [float(returns[end_idx - s]) for s in range(n)]
    for s, r in enumerate(r_lag):
        if not math.isfinite(r):
            raise ValueError(f"non-finite return at index {end_idx - s}: {r!r}")
    r_bar = math.fsum(ws * rs for ws, rs in zip(w, r_lag))
    num = math.fsum(ws * (rs - r_bar) ** 2 for ws, rs in zip(w, r_lag))
    denom = ewma_demeaned_denom(lam, n)
    v = num / denom
    return 0.0 if v <= 0.0 else v


def _ann_vol_from_var(v: float) -> float:
    return 0.0 if v <= 0.0 else vs.SQRT_ANNUAL * math.sqrt(v)


def ewma_vol_bundle(
    dates: Sequence[dt.date],
    rets: Sequence[float],
    m: int,
    idx: st.SessionIndex,
    lam_pre: Optional[float] = None,
    min_n: int = TRACK2_MIN_CONTIGUOUS,
) -> Dict[str, Any]:
    """Annualised causal EWMA vols at bar index ``m`` after NYSE-gap-safe restart at ``a``."""
    a = contiguous_span_start(dates, m, idx)
    n = m - a
    span_start = dates[a].isoformat()
    if n < min_n:
        reason = (
            f"insufficient_contiguous_returns(n={n}<{min_n})"
            if m < min_n
            else f"missing_expected_session_in_ewma_span(n={n}<{min_n},span_start={span_start})"
        )
        return {
            "ok": False,
            "reason": reason,
            "n_contiguous_returns": int(n),
            "span_start_date": span_start,
        }
    v_094 = ewma_variance_zero_mean(rets, a, m, LAMBDA_PRIMARY)
    v_090 = ewma_variance_zero_mean(rets, a, m, LAMBDA_SHORT)
    v_097 = ewma_variance_zero_mean(rets, a, m, LAMBDA_LONG)
    v_dem = ewma_variance_demeaned(rets, a, m, LAMBDA_PRIMARY)
    vols: Dict[str, Optional[float]] = {
        "ewma_094": _ann_vol_from_var(v_094),
        "ewma_090": _ann_vol_from_var(v_090),
        "ewma_097": _ann_vol_from_var(v_097),
        "ewma_094_dem": _ann_vol_from_var(v_dem),
        "ewma_pre": None,
    }
    if lam_pre is not None:
        lp = _validate_lambda(lam_pre)
        if lp == LAMBDA_PRIMARY:
            vols["ewma_pre"] = vols["ewma_094"]
        elif lp == LAMBDA_SHORT:
            vols["ewma_pre"] = vols["ewma_090"]
        elif lp == LAMBDA_LONG:
            vols["ewma_pre"] = vols["ewma_097"]
        else:
            vols["ewma_pre"] = _ann_vol_from_var(ewma_variance_zero_mean(rets, a, m, lp))
    return {
        "ok": True,
        "reason": "",
        "n_contiguous_returns": int(n),
        "span_start_date": span_start,
        "last_return_date": dates[m].isoformat(),
        **vols,
    }


# --------------------------------------------------------------------------------------
# Pre-study causal lambda_pre calibration (strict zero-2024 boundary: dates[k+20] <= 2023-12-31)
# --------------------------------------------------------------------------------------
def select_lambda_with_tiebreak(
    mae_by_lam: Dict[float, float],
    tol: float = CALIB_TIE_TOL,
) -> Tuple[float, Dict[str, Any]]:
    """Choose ``argmin MAE``; candidates within ``tol`` of min break ties by ``|lam - 0.94|``, then smaller ``lam``."""
    if not mae_by_lam:
        raise ValueError("mae_by_lam must be non-empty")
    min_mae = min(mae_by_lam.values())
    tied = sorted(float(lam) for lam, mae in mae_by_lam.items() if mae <= min_mae + tol)
    chosen = min(tied, key=lambda lam: (abs(lam - LAMBDA_PRIMARY), lam))
    return chosen, {
        "min_mae_pct_pts": float(min_mae),
        "tied_candidates": tied,
        "tie_tol_pct_pts": float(tol),
        "tie_broken": len(tied) > 1,
    }


def _track1_eligibility_reasons(
    dates: Sequence[dt.date],
    k: int,
    year: int,
    month: int,
    m_total: int,
    enforce_calendar: bool = True,
) -> List[str]:
    """Exact eligibility checks matching ``volatility_study.compute_study``."""
    reasons: List[str] = []
    if k < TRACK1_MIN_CONTIGUOUS:
        reasons.append(f"insufficient_trailing_returns(k={k}<{TRACK1_MIN_CONTIGUOUS})")
    if k + vs.FORWARD_HORIZON > m_total - 1:
        reasons.append(
            f"insufficient_forward_returns(k+20={k + vs.FORWARD_HORIZON}>M-1={m_total - 1})"
        )
    if enforce_calendar:
        expected_me = last_expected_session_of_month(year, month)
        if dates[k] != expected_me:
            reasons.append(
                f"missing_month_end_session(expected={expected_me.isoformat()},"
                f"observed_last={dates[k].isoformat()})"
            )
        if k >= TRACK1_MIN_CONTIGUOUS:
            exp = expected_sessions(dates[k - TRACK1_MIN_CONTIGUOUS], dates[k])
            if list(dates[k - TRACK1_MIN_CONTIGUOUS: k + 1]) != exp:
                gap = sorted(set(exp) - set(dates[k - TRACK1_MIN_CONTIGUOUS: k + 1]))
                reasons.append(
                    "missing_expected_trailing_session(" + ",".join(d.isoformat() for d in gap) + ")"
                )
        if k + vs.FORWARD_HORIZON <= m_total - 1:
            exp = expected_sessions(dates[k], dates[k + vs.FORWARD_HORIZON])
            if list(dates[k: k + vs.FORWARD_HORIZON + 1]) != exp:
                gap = sorted(set(exp) - set(dates[k: k + vs.FORWARD_HORIZON + 1]))
                reasons.append(
                    "missing_expected_forward_session(" + ",".join(d.isoformat() for d in gap) + ")"
                )
    return reasons


def _pre_study_errors_for_series(
    dates: Sequence[dt.date],
    closes: Sequence[float],
    idx: Optional[st.SessionIndex],
    grid: Sequence[float],
    calib_start: dt.date = CALIB_START_DATE,
    calib_cutoff_end: dt.date = CALIB_CUTOFF_END,
) -> Tuple[List[Dict[str, Any]], Dict[float, List[float]]]:
    """Compute per-month abs errors on strictly pre-2024 eligible month-ends (reads only closes <= calib_cutoff_end)."""
    dates_list = list(dates)
    closes_list = [float(c) for c in closes]
    # Strictly slice up to calib_cutoff_end so no post-cutoff close ever enters return arrays or validation
    cut = bisect_left(dates_list, calib_cutoff_end + dt.timedelta(days=1))
    d_pre = dates_list[:cut]
    c_pre = closes_list[:cut]
    if not d_pre:
        return [], {float(lam): [] for lam in grid}
    vs.validate_series(d_pre, c_pre)
    rets = vs.log_returns(c_pre)
    idx_use = idx if idx is not None else st.SessionIndex(d_pre)
    m_total = len(d_pre)
    first_ym = (calib_start.year, calib_start.month)
    last_ym = (calib_cutoff_end.year, calib_cutoff_end.month)
    err_by_lam: Dict[float, List[float]] = {float(lam): [] for lam in grid}
    records: List[Dict[str, Any]] = []
    for item in vs.month_end_indices(d_pre, first=first_ym, last=last_ym):
        k = item["index"]
        if k is None:
            continue
        if d_pre[k] < calib_start:
            continue
        if k + vs.FORWARD_HORIZON >= m_total:
            # Excludes 2023-12-29 because its 20th forward session lands in 2024-01 (> calib_cutoff_end)
            continue
        target_end = d_pre[k + vs.FORWARD_HORIZON]
        if target_end > calib_cutoff_end:
            continue
        reasons = _track1_eligibility_reasons(d_pre, k, item["year"], item["month"], m_total, enforce_calendar=True)
        if reasons:
            continue
        a = contiguous_span_start(d_pre, k, idx_use)
        if k - a < TRACK1_MIN_CONTIGUOUS:
            continue
        s_real = vs.forward_vol(rets, k)
        if s_real is None:
            continue
        row: Dict[str, Any] = {
            "month": f"{item['year']}-{item['month']:02d}",
            "forecast_date": d_pre[k].isoformat(),
            "target_end_date": target_end.isoformat(),
            "sigma_real_20d": s_real,
        }
        for lam in grid:
            lf = float(lam)
            s_hat = _ann_vol_from_var(ewma_variance_zero_mean(rets, a, k, lf))
            ae = 100.0 * abs(s_hat - s_real)
            err_by_lam[lf].append(ae)
            row[lf] = ae
        records.append(row)
    return records, err_by_lam


def calibrate_lambda_pre(
    series_map: Dict[str, Tuple[Sequence[dt.date], Sequence[float], Optional[st.SessionIndex]]],
    scope: str,
    grid: Sequence[float] = LAMBDA_TUNE_GRID,
    source: str = "unspecified",
    calib_start: dt.date = CALIB_START_DATE,
    calib_cutoff_end: dt.date = CALIB_CUTOFF_END,
) -> Tuple[Optional[float], Dict[str, Any], pd.DataFrame]:
    """Calibrate ``lambda_pre`` by minimizing equal-stock-weighted Track-1 MAE on strictly pre-2024 month-ends.

    ``series_map`` maps ticker -> ``(dates, closes, SessionIndex|None)``. For ``SPY``, pass ``{"SPY": ...}``.
    For equities, pass all loaded non-reference equities (``SPY`` is forbidden here for ``scope != 'SPY'``).
    """
    per_ticker_mae: Dict[str, Dict[float, float]] = {}
    pooled_errs: Dict[float, List[float]] = {float(lam): [] for lam in grid}
    all_months: set[str] = set()
    max_target: Optional[str] = None
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    n_stock_months = 0

    for ticker, (ds, cs, idx) in series_map.items():
        if not ds or not cs:
            continue
        recs, errs = _pre_study_errors_for_series(ds, cs, idx, grid, calib_start, calib_cutoff_end)
        if not recs:
            continue
        per_ticker_mae[ticker] = {
            float(lam): math.fsum(errs[float(lam)]) / len(errs[float(lam)]) for lam in grid
        }
        for lam in grid:
            lf = float(lam)
            pooled_errs[lf].extend(errs[lf])
        n_stock_months += len(recs)
        for r in recs:
            all_months.add(r["month"])
            fd, te = r["forecast_date"], r["target_end_date"]
            window_start = fd if window_start is None or fd < window_start else window_start
            window_end = fd if window_end is None or fd > window_end else window_end
            max_target = te if max_target is None or te > max_target else max_target

    calib_tickers = list(per_ticker_mae.keys())
    if not calib_tickers:
        meta = {
            "scope": scope,
            "status": "no_eligible_calibration_months",
            "selected_lambda": None,
            "calibration_tickers": [],
            "n_calibration_tickers": 0,
            "n_months": 0,
            "n_stock_months": 0,
            "window_start": None,
            "window_end": None,
            "max_target_end_date": None,
            "grid": [float(x) for x in grid],
            "cutoff_rule": f"forecast_date >= {calib_start.isoformat()} and target_end_date <= {calib_cutoff_end.isoformat()}",
        }
        return None, meta, pd.DataFrame(columns=LAMBDA_CALIB_COLUMNS)

    mae_eq: Dict[float, float] = {}
    mae_pool: Dict[float, float] = {}
    for lam in grid:
        lf = float(lam)
        mae_eq[lf] = math.fsum(per_ticker_mae[t][lf] for t in calib_tickers) / len(calib_tickers)
        mae_pool[lf] = math.fsum(pooled_errs[lf]) / len(pooled_errs[lf])

    chosen, tb = select_lambda_with_tiebreak(mae_eq, CALIB_TIE_TOL)
    rows: List[Dict[str, Any]] = []
    for lam in grid:
        lf = float(lam)
        hz = ewma_effective_horizon(lf)
        rows.append(
            {
                "scope": scope,
                "lambda": lf,
                "half_life_sessions": hz["half_life_sessions"],
                "com_inf_sessions": hz["com_inf_sessions"],
                "n_eff_inf": hz["n_eff_inf"],
                "n_calibration_tickers": len(calib_tickers),
                "calibration_tickers": ",".join(calib_tickers),
                "n_months": len(all_months),
                "n_stock_months": n_stock_months,
                "window_start": window_start,
                "window_end": window_end,
                "max_target_end_date": max_target,
                "mae_eq_wt_pct_pts": mae_eq[lf],
                "mae_pooled_pct_pts": mae_pool[lf],
                "min_mae_pct_pts": tb["min_mae_pct_pts"],
                "diff_from_min_pct_pts": mae_eq[lf] - tb["min_mae_pct_pts"],
                "is_selected": lf == chosen,
                "tie_broken": tb["tie_broken"],
                "tied_candidates": json.dumps(tb["tied_candidates"]),
                "tie_tol_pct_pts": tb["tie_tol_pct_pts"],
                "source": source,
            }
        )
    meta = {
        "scope": scope,
        "status": "ok",
        "selected_lambda": chosen,
        "selected_horizon": ewma_effective_horizon(chosen),
        "calibration_tickers": calib_tickers,
        "n_calibration_tickers": len(calib_tickers),
        "n_months": len(all_months),
        "n_stock_months": n_stock_months,
        "window_start": window_start,
        "window_end": window_end,
        "max_target_end_date": max_target,
        "mae_by_lambda_eq_wt": {f"{float(k):.2f}": v for k, v in mae_eq.items()},
        "mae_by_lambda_pooled": {f"{float(k):.2f}": v for k, v in mae_pool.items()},
        "grid": [float(x) for x in grid],
        "tie_break": tb,
        "cutoff_rule": f"forecast_date >= {calib_start.isoformat()} and target_end_date <= {calib_cutoff_end.isoformat()}",
        "per_ticker_mae_at_selected": {t: per_ticker_mae[t][chosen] for t in calib_tickers},
    }
    return chosen, meta, pd.DataFrame(rows, columns=LAMBDA_CALIB_COLUMNS)


def calibrate_lambda_pre_single(
    dates: Sequence[dt.date],
    closes: Sequence[float],
    idx: Optional[st.SessionIndex] = None,
    ticker: str = "SPY",
    grid: Sequence[float] = LAMBDA_TUNE_GRID,
    source: str = "unspecified",
) -> Tuple[Optional[float], Dict[str, Any], pd.DataFrame]:
    """Convenience wrapper calibrating ``lambda_pre`` on a single ticker series."""
    return calibrate_lambda_pre({ticker: (dates, closes, idx)}, scope=ticker, grid=grid, source=source)


# --------------------------------------------------------------------------------------
# Track 1 evaluation & circular month-block bootstrap (docs/m2b_spec.md §3)
# --------------------------------------------------------------------------------------
def _period_label(month_str: str, target_end_str: Optional[str]) -> str:
    year = int(month_str[:4])
    if year >= OOS_START_YEAR:
        return "oos_2024_2025"
    if target_end_str is not None and dt.date.fromisoformat(target_end_str) <= CALIB_CUTOFF_END:
        return "calibration_2022_01_to_2023_11"
    return "boundary_2023_12_excluded_from_calib"


def compute_track1_ticker_table(
    ticker: str,
    cohort: str,
    dates: Optional[Sequence[dt.date]],
    closes: Optional[Sequence[float]],
    lam_pre: Optional[float],
    source: str,
    idx: Optional[st.SessionIndex] = None,
    enforce_calendar: bool = True,
) -> pd.DataFrame:
    """Compute month-end Track 1 rows (``2022-01..2025-12``) for one ticker."""
    rows: List[Dict[str, Any]] = []
    if not dates or not closes:
        y, m = vs.FIRST_MONTH
        while (y, m) <= vs.LAST_MONTH:
            label = f"{y}-{m:02d}"
            rows.append(
                {
                    "ticker": ticker, "cohort": cohort, "month": label, "forecast_date": f"{label}-??",
                    "target_end_date": None, "n_contiguous_returns": 0, "span_start_date": None,
                    "regime": "", "in_sample_calibration": False,
                    "period_label": "oos_2024_2025" if y >= OOS_START_YEAR else "",
                    "lambda_pre": lam_pre, "eligible": False, "exclusion_reason": "bars_adj_all_missing",
                    "source": source,
                }
            )
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        return pd.DataFrame(rows, columns=TRACK1_COLUMNS)

    dates_list = list(dates)
    closes_list = [float(c) for c in closes]
    vs.validate_series(dates_list, closes_list)
    rets = vs.log_returns(closes_list)
    m_total = len(closes_list)
    idx_use = idx if idx is not None else st.SessionIndex(dates_list)

    for item in vs.month_end_indices(dates_list, vs.FIRST_MONTH, vs.LAST_MONTH):
        year, month, k = item["year"], item["month"], item["index"]
        label = f"{year}-{month:02d}"
        if k is None:
            rows.append(
                {
                    "ticker": ticker, "cohort": cohort, "month": label, "forecast_date": f"{label}-??",
                    "target_end_date": None, "n_contiguous_returns": 0, "span_start_date": None,
                    "regime": "", "in_sample_calibration": False,
                    "period_label": "oos_2024_2025" if year >= OOS_START_YEAR else "",
                    "lambda_pre": lam_pre, "eligible": False, "exclusion_reason": f"no_session_in_month_{label}",
                    "source": source,
                }
            )
            continue
        s20 = vs.trailing_vol(rets, k, 20)
        s60 = vs.trailing_vol(rets, k, 60)
        sreal = vs.forward_vol(rets, k)
        target_end = dates_list[k + vs.FORWARD_HORIZON].isoformat() if k + vs.FORWARD_HORIZON < m_total else None
        reasons = _track1_eligibility_reasons(dates_list, k, year, month, m_total, enforce_calendar=enforce_calendar)
        ewma = ewma_vol_bundle(dates_list, rets, k, idx_use, lam_pre=lam_pre, min_n=TRACK1_MIN_CONTIGUOUS)
        if not ewma["ok"]:
            reasons.append(ewma["reason"])
        eligible = not reasons
        in_sample = bool(eligible and target_end is not None and dt.date.fromisoformat(target_end) <= CALIB_CUTOFF_END)
        rec: Dict[str, Any] = {
            "ticker": ticker,
            "cohort": cohort,
            "month": label,
            "forecast_date": dates_list[k].isoformat(),
            "target_end_date": target_end,
            "n_contiguous_returns": ewma["n_contiguous_returns"],
            "span_start_date": ewma["span_start_date"],
            "sigma_hat_20d": s20,
            "sigma_hat_60d": s60,
            "sigma_real_20d": sreal,
            "abs_err_20d_pct_pts": 100.0 * abs(s20 - sreal) if eligible else None,
            "abs_err_60d_pct_pts": 100.0 * abs(s60 - sreal) if eligible else None,
            "diff_20d_minus_60d": (
                100.0 * abs(s20 - sreal) - 100.0 * abs(s60 - sreal) if eligible else None
            ),
            # Causal regime distinct from M1C's panel.rising
            "regime": ("cooldown" if s20 < s60 else "rising_or_flat") if eligible else "",
            "in_sample_calibration": in_sample,
            "period_label": _period_label(label, target_end),
            "lambda_pre": lam_pre,
            "eligible": eligible,
            "exclusion_reason": ";".join(reasons),
            "source": source,
        }
        for ek in EWMA_VOL_KEYS:
            sv = ewma.get(ek) if ewma["ok"] else None
            rec[f"sigma_hat_{ek}"] = sv
            if eligible and sv is not None and sreal is not None:
                ae = 100.0 * abs(sv - sreal)
                rec[f"abs_err_{ek}_pct_pts"] = ae
                rec[f"diff_{ek}_minus_60d"] = ae - rec["abs_err_60d_pct_pts"]
                rec[f"diff_{ek}_minus_20d"] = ae - rec["abs_err_20d_pct_pts"]
            else:
                rec[f"abs_err_{ek}_pct_pts"] = None
                rec[f"diff_{ek}_minus_60d"] = None
                rec[f"diff_{ek}_minus_20d"] = None
        rows.append(rec)
    return pd.DataFrame(rows, columns=TRACK1_COLUMNS)


def _month_range(first_ym: str, last_ym: str) -> List[str]:
    fy, fm = int(first_ym[:4]), int(first_ym[5:7])
    ly, lm = int(last_ym[:4]), int(last_ym[5:7])
    out: List[str] = []
    y, m = fy, fm
    while (y, m) <= (ly, lm):
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _track1_pair_comparisons() -> List[Tuple[str, str, str]]:
    out: List[Tuple[str, str, str]] = [("20d_minus_60d", "20d", "60d")]
    for ek in EWMA_VOL_KEYS:
        out.append((f"{ek}_minus_60d", ek, "60d"))
        out.append((f"{ek}_minus_20d", ek, "20d"))
    return out


def _summarize_track1_slice(
    df_elig: pd.DataFrame,
    tickers: Sequence[str],
    month_grid: Sequence[str],
    cache: st._CountsCache,
    track: str,
    cohort: str,
    period: str,
    regime: str,
    est_a: str,
    est_b: str,
    comp_label: str,
    in_sample_flag: bool,
    resamples: int,
    blocks: Tuple[int, ...] = TRACK1_SENSITIVITY_BLOCKS_MONTHS,
    primary_block: int = TRACK1_PRIMARY_BLOCK_MONTHS,
    regime_mask_col: Optional[str] = None,
    regime_mask_val: Optional[str] = None,
    note: str = "",
) -> Dict[str, Any]:
    col_a = f"abs_err_{est_a}_pct_pts"
    col_b = f"abs_err_{est_b}_pct_pts"
    sub = df_elig[df_elig["ticker"].isin(tickers) & df_elig["month"].isin(month_grid)]
    if regime_mask_col is not None and regime_mask_val is not None:
        sub = sub[sub[regime_mask_col] == regime_mask_val]
    sub = sub[sub[col_a].notna() & sub[col_b].notna()]

    W, S = len(month_grid), len(tickers)
    t_idx = {t: j for j, t in enumerate(tickers)}
    m_idx = {m: i for i, m in enumerate(month_grid)}
    Dm = np.full((W, S), np.nan)
    Am = np.full((W, S), np.nan)
    Bm = np.full((W, S), np.nan)
    for r in sub.itertuples(index=False):
        i, j = m_idx[r.month], t_idx[r.ticker]
        va, vb = float(getattr(r, col_a)), float(getattr(r, col_b))
        Am[i, j], Bm[i, j], Dm[i, j] = va, vb, va - vb

    M = ~np.isnan(Dm)
    n_j = M.sum(axis=0)
    contrib = [tickers[j] for j in range(S) if n_j[j] > 0]
    n_sm = int(n_j.sum())
    n_mo = int(M.any(axis=1).sum())
    ones = np.ones((1, W))
    Dz = np.nan_to_num(Dm)
    obs_eq, obs_pool, k_arr = m1d.eq_weight_stats(ones, Dz, M)
    obs_a_eq, _, _ = m1d.eq_weight_stats(ones, np.nan_to_num(Am), M)
    obs_b_eq, _, _ = m1d.eq_weight_stats(ones, np.nan_to_num(Bm), M)

    eq_diff = float(obs_eq[0]) if k_arr[0] > 0 else None
    pool_diff = float(obs_pool[0]) if n_sm > 0 else None
    mae_a_eq = float(obs_a_eq[0]) if k_arr[0] > 0 else None
    mae_b_eq = float(obs_b_eq[0]) if k_arr[0] > 0 else None

    diffs_flat = (sub[col_a].astype(float) - sub[col_b].astype(float)).tolist() if len(sub) else []
    wins_a = sum(1 for d in diffs_flat if d < -1e-12)
    losses_a = sum(1 for d in diffs_flat if d > 1e-12)
    ties = len(diffs_flat) - wins_a - losses_a
    pct_wins = 100.0 * wins_a / len(diffs_flat) if diffs_flat else None

    if len(diffs_flat) >= 2:
        sd = vs.sample_std(diffs_flat)
        naive_se = sd / math.sqrt(len(diffs_flat))
        naive_t = (math.fsum(diffs_flat) / len(diffs_flat)) / naive_se if naive_se > 0 else None
    else:
        naive_se = naive_t = None

    prim: Dict[str, Any] = {}
    sens: List[Dict[str, Any]] = []
    pge: Optional[float] = None
    if eq_diff is not None and W >= 1:
        prim, sens, pge = m1d.boot_summary(
            eq_diff,
            lambda C, Dz=Dz, M=M: m1d.eq_weight_stats(C, Dz, M)[0],
            cache,
            blocks=blocks,
            primary=primary_block,
        )

    return {
        "track": track,
        "level": "cohort" if track == "track1b" else "spy",
        "cohort": cohort,
        "ticker": "SPY" if track == "track1a" else "",
        "period": period,
        "regime": regime,
        "comparison": comp_label,
        "est_a": est_a,
        "est_b": est_b,
        "in_sample_calibration": bool(in_sample_flag),
        "n_contributing_stocks": len(contrib),
        "contributing_tickers": ",".join(contrib),
        "n_months": n_mo,
        "n_stock_months": n_sm,
        "mae_a_eq_wt_pct_pts": mae_a_eq,
        "mae_b_eq_wt_pct_pts": mae_b_eq,
        "mean_diff_eq_wt_pct_pts": eq_diff,
        "mean_diff_pooled_pct_pts": pool_diff,
        "naive_se_pct_pts": naive_se,
        "naive_t_stat": naive_t,
        "wins_a": wins_a,
        "losses_a": losses_a,
        "ties": ties,
        "pct_wins_a": pct_wins,
        "primary_block": primary_block,
        "ci95_low": prim.get("ci95_low"),
        "ci95_high": prim.get("ci95_high"),
        "bootstrap_se": prim.get("bootstrap_se"),
        "p_two_sided": prim.get("p_value_two_sided"),
        "p_directional_lt_zero": prim.get("p_value_one_sided_negative"),
        "p_boot_ge_zero": pge,
        "n_valid_resamples": prim.get("n_valid_resamples"),
        "block_length_sensitivity": json.dumps([m1d._slim(s) for s in sens]),
        "note": note,
    }


def _track1_regime_contrast_row(
    df_elig: pd.DataFrame,
    tickers: Sequence[str],
    month_grid: Sequence[str],
    cache: st._CountsCache,
    track: str,
    cohort: str,
    est_a: str,
    est_b: str,
    comp_label: str,
    blocks: Tuple[int, ...] = TRACK1_SENSITIVITY_BLOCKS_MONTHS,
    primary_block: int = TRACK1_PRIMARY_BLOCK_MONTHS,
) -> Dict[str, Any]:
    col_a = f"abs_err_{est_a}_pct_pts"
    col_b = f"abs_err_{est_b}_pct_pts"
    sub = df_elig[df_elig["ticker"].isin(tickers) & df_elig["month"].isin(month_grid)]
    sub = sub[sub[col_a].notna() & sub[col_b].notna()]
    W, S = len(month_grid), len(tickers)
    t_idx = {t: j for j, t in enumerate(tickers)}
    m_idx = {m: i for i, m in enumerate(month_grid)}
    Dm = np.full((W, S), np.nan)
    Cool = np.zeros((W, S), dtype=bool)
    for r in sub.itertuples(index=False):
        i, j = m_idx[r.month], t_idx[r.ticker]
        Dm[i, j] = float(getattr(r, col_a)) - float(getattr(r, col_b))
        Cool[i, j] = (r.regime == "cooldown")
    panel = st.Panel(list(tickers), list(month_grid), Dm, ~np.isnan(Dm), np.full((W, S), np.nan), np.zeros((W, S), dtype=bool))
    test = st.regime_contrast_test(
        panel, Cool, cache, paired=panel.paired, blocks=blocks, primary_block=primary_block,
        label=f"{track} {cohort} cooldown_minus_rising_or_flat {comp_label}",
    )
    bp = test.get("bootstrap_primary", {})
    sens = [m1d._slim(s) for s in test.get("block_length_sensitivity", [])]
    return {
        "track": track,
        "level": "contrast",
        "cohort": cohort,
        "ticker": "SPY" if track == "track1a" else "",
        "period": "overall_eligible",
        "regime": "cooldown_minus_rising_or_flat",
        "comparison": comp_label,
        "est_a": est_a,
        "est_b": est_b,
        "in_sample_calibration": False,
        "n_contributing_stocks": test["n_stocks_with_both_regimes"],
        "contributing_tickers": ",".join(test["stocks_with_both_regimes"]),
        "n_months": int(panel.paired.any(axis=1).sum()),
        "n_stock_months": test["n_paired_ticker_weeks"],
        "mae_a_eq_wt_pct_pts": None,
        "mae_b_eq_wt_pct_pts": None,
        "mean_diff_eq_wt_pct_pts": test.get("contrast_mean"),
        "mean_diff_pooled_pct_pts": None,
        "naive_se_pct_pts": None,
        "naive_t_stat": None,
        "wins_a": None,
        "losses_a": None,
        "ties": None,
        "pct_wins_a": None,
        "primary_block": primary_block,
        "ci95_low": bp.get("ci95_low"),
        "ci95_high": bp.get("ci95_high"),
        "bootstrap_se": bp.get("bootstrap_se"),
        "p_two_sided": bp.get("p_value_two_sided"),
        "p_directional_lt_zero": bp.get("p_value_one_sided_negative"),
        "p_boot_ge_zero": None,
        "n_valid_resamples": bp.get("n_valid_resamples"),
        "block_length_sensitivity": json.dumps(sens),
        "note": "within-stock mean_cooldown - mean_rising_or_flat (negative favors est_a more during cooldown)",
    }


def track1a_spy_regression_check(
    dates: Sequence[dt.date],
    closes: Sequence[float],
    provenance: Dict[str, Any],
    track1a_table: pd.DataFrame,
    m1a_results_csv: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Verify Track 1A SPY reproduces ``volatility_study.compute_study`` (0.0) and optional M1A CSV (<= 1e-12)."""
    cols = [
        "sigma_hat_20d", "sigma_hat_60d", "sigma_real_20d",
        "abs_err_20d_pct_pts", "abs_err_60d_pct_pts",
    ]

    def _cmp(a: pd.DataFrame, b: pd.DataFrame, tol: float, what: str) -> Dict[str, Any]:
        ka = a.sort_values("forecast_date").reset_index(drop=True)
        kb = b.sort_values("forecast_date").reset_index(drop=True)
        out: Dict[str, Any] = {"compared_against": what, "n_m2b_rows": int(len(ka)), "n_ref_rows": int(len(kb))}
        if len(ka) != len(kb) or not (ka["forecast_date"].astype(str).to_numpy() == kb["forecast_date"].astype(str).to_numpy()).all():
            out.update(match=False, max_abs_diff=None, reason="row sets (forecast_date) differ")
            return out
        if not (ka["eligible"].astype(bool).to_numpy() == kb["eligible"].astype(bool).to_numpy()).all():
            out.update(match=False, max_abs_diff=None, reason="eligible flags differ")
            return out
        worst = 0.0
        for col in cols:
            x = pd.to_numeric(ka[col], errors="coerce").to_numpy(float)
            y = pd.to_numeric(kb[col], errors="coerce").to_numpy(float)
            if not np.allclose(x, y, rtol=tol, atol=tol, equal_nan=True):
                diff = np.abs(x - y)
                dmax = float(np.nanmax(diff)) if np.any(np.isfinite(diff)) else None
                out.update(match=False, max_abs_diff=dmax, reason=f"column {col} differs")
                return out
            finite = np.abs(x - y)
            finite = finite[np.isfinite(finite)]
            if len(finite):
                worst = max(worst, float(finite.max()))
        out.update(match=True, max_abs_diff=worst, reason="")
        return out

    ref_inproc = vs.compute_study(dates, closes, provenance, enforce_calendar=True).table
    checks = [_cmp(track1a_table, ref_inproc, 0.0, "in-process volatility_study.compute_study")]
    if m1a_results_csv is not None:
        p = Path(m1a_results_csv)
        if p.is_file():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref_csv = pd.read_csv(p, float_precision="round_trip")
            checks.append(_cmp(track1a_table, ref_csv, CSV_REGRESSION_TOL, str(p)))
        else:
            checks.append({"compared_against": str(p), "match": None, "status": "not_run",
                           "reason": "reference_csv_not_found"})
    bad = [c for c in checks if c["match"] is False]
    status = "MISMATCH" if bad else "match"
    out = {
        "status": status,
        "max_abs_diff": max([c["max_abs_diff"] for c in checks if c.get("max_abs_diff") is not None], default=0.0),
        "checks": checks,
    }
    if bad:
        raise RegressionError("M2B Track 1A SPY does not reproduce M1A outputs: " + json.dumps(bad, default=str))
    return out


def run_track1(
    spy_market: Optional[MarketData],
    inputs: M1CInputs,
    stocks: Sequence[str],
    source: str,
    resamples: int,
    m1a_results_csv: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Calibrate ``lambda_pre`` strictly pre-2024 and run Track 1A (SPY) + Track 1B (equities)."""
    # --- Pre-2024 calibration (strict dates[k+20] <= 2023-12-31)
    lam_spy: Optional[float] = None
    meta_spy: Dict[str, Any] = {"scope": "SPY", "status": "not_run", "selected_lambda": None, "calibration_tickers": []}
    calib_spy_df = pd.DataFrame(columns=LAMBDA_CALIB_COLUMNS)
    spy_dates: List[dt.date] = []
    spy_closes: List[float] = []
    spy_idx: Optional[st.SessionIndex] = None
    if spy_market is not None and len(spy_market.bars) > 0:
        bars = spy_market.bars.sort_values("session_date", kind="mergesort")
        spy_dates = list(bars["session_date"])
        spy_closes = [float(c) for c in bars["close"]]
        spy_idx = st.SessionIndex(spy_dates)
        lam_spy, meta_spy, calib_spy_df = calibrate_lambda_pre_single(
            spy_dates, spy_closes, spy_idx, ticker="SPY", source=source
        )

    eq_series: Dict[str, Tuple[List[dt.date], List[float], Optional[st.SessionIndex]]] = {}
    eq_idx_map: Dict[str, st.SessionIndex] = {}
    for t in stocks:
        ti = inputs.tickers.get(t)
        if ti is not None and ti.adj_bars is not None and len(ti.adj_bars) > 0:
            adj = ti.adj_bars.sort_values("session_date", kind="mergesort")
            ds = list(adj["session_date"])
            cs = [float(c) for c in adj["close"]]
            sidx = st.SessionIndex(ds)
            eq_series[t] = (ds, cs, sidx)
            eq_idx_map[t] = sidx

    lam_eq: Optional[float] = None
    meta_eq: Dict[str, Any] = {
        "scope": "combined_15",
        "status": "not_run",
        "selected_lambda": None,
        "calibration_tickers": [],
    }
    calib_eq_df = pd.DataFrame(columns=LAMBDA_CALIB_COLUMNS)
    if eq_series:
        lam_eq, meta_eq, calib_eq_df = calibrate_lambda_pre(
            eq_series, scope="combined_15", grid=LAMBDA_TUNE_GRID, source=source
        )

    calib_parts = [df for df in (calib_spy_df, calib_eq_df) if len(df)]
    calib_df = pd.concat(calib_parts, ignore_index=True) if calib_parts else pd.DataFrame(columns=LAMBDA_CALIB_COLUMNS)

    # --- Track 1A (SPY)
    t1a_df = pd.DataFrame(columns=TRACK1_COLUMNS)
    t1a_reg: Dict[str, Any] = {"status": "not_run", "reason": "SPY not in --tickers or Track 1A SPY bars missing", "checks": []}
    summary_rows: List[Dict[str, Any]] = []
    pair_comps = _track1_pair_comparisons()

    if spy_dates:
        t1a_df = compute_track1_ticker_table("SPY", "reference", spy_dates, spy_closes, lam_spy, source, idx=spy_idx)
        t1a_reg = track1a_spy_regression_check(spy_dates, spy_closes, spy_market.provenance, t1a_df, m1a_results_csv)
        elig_a = t1a_df[t1a_df["eligible"]].copy()
        if len(elig_a):
            all_months_a = _month_range("2022-01", "2025-12")
            oos_months_a = _month_range("2024-01", "2025-12")
            cal_months_a = _month_range("2022-01", "2023-11")
            periods_a: List[Tuple[str, List[str], bool]] = [
                ("overall_2022_2025", all_months_a, False),
                ("oos_2024_2025", oos_months_a, False),
                ("calib_2022_01_2023_11", cal_months_a, True),
            ]
            for yr in vs.SUBPERIOD_YEARS:
                periods_a.append((f"year_{yr}", _month_range(f"{yr}-01", f"{yr}-12"), yr <= 2023))

            cache_map_a: Dict[int, st._CountsCache] = {}

            def _cache_a(n_mo: int) -> st._CountsCache:
                if n_mo not in cache_map_a:
                    cache_map_a[n_mo] = st._CountsCache(n_mo, resamples, BOOT_SEED)
                return cache_map_a[n_mo]

            for per, mgrid, is_cal in periods_a:
                cc = _cache_a(len(mgrid))
                for comp_lbl, ea, eb in pair_comps:
                    in_samp = bool(is_cal and (ea == "ewma_pre" or eb == "ewma_pre"))
                    note = "in_sample_calibration_for_ewma_pre" if in_samp else "indicative_naive_t_serial_dependence"
                    summary_rows.append(
                        _summarize_track1_slice(
                            elig_a, ["SPY"], mgrid, cc, "track1a", "reference", per, "all",
                            ea, eb, comp_lbl, in_samp, resamples, note=note,
                        )
                    )
            cc_full_a = _cache_a(len(all_months_a))
            for reg_val in ("cooldown", "rising_or_flat"):
                for comp_lbl, ea, eb in pair_comps:
                    summary_rows.append(
                        _summarize_track1_slice(
                            elig_a, ["SPY"], all_months_a, cc_full_a, "track1a", "reference", "overall_2022_2025",
                            reg_val, ea, eb, comp_lbl, False, resamples,
                            regime_mask_col="regime", regime_mask_val=reg_val,
                            note="marginal regime cell masked on 48-month grid",
                        )
                    )
            for comp_lbl, ea, eb in pair_comps:
                summary_rows.append(
                    _track1_regime_contrast_row(elig_a, ["SPY"], all_months_a, cc_full_a, "track1a", "reference", ea, eb, comp_lbl)
                )

    # --- Track 1B (combined_15 equities; SPY strictly excluded)
    eq_frames: List[pd.DataFrame] = []
    for t in stocks:
        ds, cs = eq_series[t][0:2] if t in eq_series else (None, None)
        sidx = eq_idx_map.get(t)
        eq_frames.append(compute_track1_ticker_table(t, dd.COHORT_OF[t], ds, cs, lam_eq, source, idx=sidx))
    t1b_df = pd.concat(eq_frames, ignore_index=True) if eq_frames else pd.DataFrame(columns=TRACK1_COLUMNS)
    elig_b = t1b_df[t1b_df["eligible"]].copy() if len(t1b_df) else t1b_df

    grid_full_b: List[str] = []
    grid_oos_b: List[str] = []
    grid_cal_b: List[str] = []
    if len(elig_b):
        min_mo = str(elig_b["month"].min())
        max_mo = str(elig_b["month"].max())
        grid_full_b = _month_range(min_mo, max_mo)  # 47 months 2022-01..2025-11 on full cache
        oos_cand = [m for m in grid_full_b if int(m[:4]) >= OOS_START_YEAR]
        grid_oos_b = _month_range(oos_cand[0], oos_cand[-1]) if oos_cand else []
        cal_cand = [m for m in grid_full_b if m <= "2023-11"]
        grid_cal_b = _month_range(cal_cand[0], cal_cand[-1]) if cal_cand else []

        cache_map_b: Dict[int, st._CountsCache] = {}

        def _cache_b(n_mo: int) -> st._CountsCache:
            if n_mo not in cache_map_b:
                cache_map_b[n_mo] = st._CountsCache(n_mo, resamples, BOOT_SEED)
            return cache_map_b[n_mo]

        for cohort in COHORT_ORDER:
            ctickers = [t for t in dd.COHORTS[cohort] if t in stocks]
            if not ctickers:
                continue
            periods_b: List[Tuple[str, List[str], bool]] = [("overall_2022_2025", grid_full_b, False)]
            if grid_oos_b:
                periods_b.append(("oos_2024_2025", grid_oos_b, False))
            if grid_cal_b:
                periods_b.append(("calib_2022_01_2023_11", grid_cal_b, True))
            for yr in vs.SUBPERIOD_YEARS:
                ym = [m for m in grid_full_b if m.startswith(f"{yr}-")]
                if ym:
                    periods_b.append((f"year_{yr}", _month_range(ym[0], ym[-1]), yr <= 2023))

            for per, mgrid, is_cal in periods_b:
                cc = _cache_b(len(mgrid))
                for comp_lbl, ea, eb in pair_comps:
                    in_samp = bool(is_cal and (ea == "ewma_pre" or eb == "ewma_pre"))
                    note = "in_sample_calibration_for_ewma_pre" if in_samp else (
                        f"compact_master_grid_n={len(mgrid)}"
                    )
                    summary_rows.append(
                        _summarize_track1_slice(
                            elig_b, ctickers, mgrid, cc, "track1b", cohort, per, "all",
                            ea, eb, comp_lbl, in_samp, resamples, note=note,
                        )
                    )
            cc_full_b = _cache_b(len(grid_full_b))
            for reg_val in ("cooldown", "rising_or_flat"):
                for comp_lbl, ea, eb in pair_comps:
                    summary_rows.append(
                        _summarize_track1_slice(
                            elig_b, ctickers, grid_full_b, cc_full_b, "track1b", cohort, "overall_2022_2025",
                            reg_val, ea, eb, comp_lbl, False, resamples,
                            regime_mask_col="regime", regime_mask_val=reg_val,
                            note=f"marginal regime cell masked on {len(grid_full_b)}-month grid",
                        )
                    )
            for comp_lbl, ea, eb in pair_comps:
                summary_rows.append(
                    _track1_regime_contrast_row(elig_b, ctickers, grid_full_b, cc_full_b, "track1b", cohort, ea, eb, comp_lbl)
                )

        # Per-stock visibility (all requested non-reference stocks)
        cc_stock = _cache_b(len(grid_full_b))
        for t in stocks:
            for comp_lbl, ea, eb in (("ewma_094_minus_60d", "ewma_094", "60d"),
                                     ("ewma_094_minus_20d", "ewma_094", "20d"),
                                     ("20d_minus_60d", "20d", "60d")):
                row = _summarize_track1_slice(
                    elig_b, [t], grid_full_b, cc_stock, "track1b", dd.COHORT_OF[t], "overall_2022_2025",
                    "all", ea, eb, comp_lbl, False, resamples, note="per_stock_track1b",
                )
                row["level"] = "stock"
                row["ticker"] = t
                summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows, columns=TRACK1_SUMMARY_COLUMNS)

    def _pick(track: str, cohort: str, period: str, regime: str, comp: str) -> Optional[Dict[str, Any]]:
        for r in summary_rows:
            if (r["track"] == track and r["cohort"] == cohort and r["period"] == period
                    and r["regime"] == regime and r["comparison"] == comp and r["level"] in ("spy", "cohort", "contrast")):
                return r
        return None

    t1_json: Dict[str, Any] = {
        "lambda_calibration": {"SPY": meta_spy, "combined_15": meta_eq},
        "regression_track1a_spy": t1a_reg,
        "track1a_spy": {
            "n_eligible": int(t1a_df["eligible"].sum()) if len(t1a_df) else 0,
            "n_months_total": int(len(t1a_df)),
            "overall_ewma094_vs_60d": _pick("track1a", "reference", "overall_2022_2025", "all", "ewma_094_minus_60d"),
            "overall_ewma094_vs_20d": _pick("track1a", "reference", "overall_2022_2025", "all", "ewma_094_minus_20d"),
            "overall_20d_vs_60d": _pick("track1a", "reference", "overall_2022_2025", "all", "20d_minus_60d"),
            "oos_2024_2025_ewma094_vs_60d": _pick("track1a", "reference", "oos_2024_2025", "all", "ewma_094_minus_60d"),
            "oos_2024_2025_ewma_pre_vs_60d": _pick("track1a", "reference", "oos_2024_2025", "all", "ewma_pre_minus_60d"),
            "cooldown_ewma094_vs_60d": _pick("track1a", "reference", "overall_2022_2025", "cooldown", "ewma_094_minus_60d"),
            "rising_or_flat_ewma094_vs_60d": _pick("track1a", "reference", "overall_2022_2025", "rising_or_flat", "ewma_094_minus_60d"),
        },
        "track1b_equities": {
            "n_eligible_stock_months": int(elig_b.shape[0]) if len(elig_b) else 0,
            "n_rows_total": int(len(t1b_df)),
            "master_month_grid": grid_full_b,
            "n_master_months": len(grid_full_b),
            "oos_month_grid_count": len(grid_oos_b),
            "combined_15_overall_ewma094_vs_60d": _pick("track1b", "combined_15", "overall_2022_2025", "all", "ewma_094_minus_60d"),
            "combined_15_overall_ewma094_vs_20d": _pick("track1b", "combined_15", "overall_2022_2025", "all", "ewma_094_minus_20d"),
            "combined_15_oos_ewma094_vs_60d": _pick("track1b", "combined_15", "oos_2024_2025", "all", "ewma_094_minus_60d"),
            "combined_15_oos_ewma_pre_vs_60d": _pick("track1b", "combined_15", "oos_2024_2025", "all", "ewma_pre_minus_60d"),
            "combined_15_cooldown_ewma094_vs_60d": _pick("track1b", "combined_15", "overall_2022_2025", "cooldown", "ewma_094_minus_60d"),
            "combined_15_rising_or_flat_ewma094_vs_60d": _pick("track1b", "combined_15", "overall_2022_2025", "rising_or_flat", "ewma_094_minus_60d"),
            "combined_15_contrast_ewma094_vs_60d": _pick("track1b", "combined_15", "overall_eligible", "cooldown_minus_rising_or_flat", "ewma_094_minus_60d"),
            "original_9_overall_ewma094_vs_60d": _pick("track1b", "original_9", "overall_2022_2025", "all", "ewma_094_minus_60d"),
            "additional_6_overall_ewma094_vs_60d": _pick("track1b", "additional_6", "overall_2022_2025", "all", "ewma_094_minus_60d"),
        },
        "exclusions_track1a": [
            {"month": r.month, "forecast_date": r.forecast_date, "reason": r.exclusion_reason}
            for r in t1a_df.itertuples(index=False) if not r.eligible
        ] if len(t1a_df) else [],
        "exclusions_track1b_counts": (
            t1b_df.loc[~t1b_df["eligible"], "exclusion_reason"].str.split("(").str[0].value_counts().to_dict()
            if len(t1b_df) else {}
        ),
    }

    return {
        "track1a_table": t1a_df,
        "track1b_table": t1b_df,
        "summary_table": summary_df,
        "calib_table": calib_df,
        "lambda_spy": lam_spy,
        "lambda_eq": lam_eq,
        "meta_spy": meta_spy,
        "meta_eq": meta_eq,
        "regression_track1a": t1a_reg,
        "summary_json": t1_json,
    }


# --------------------------------------------------------------------------------------
# Memoizing pricer bridge wrapper
# --------------------------------------------------------------------------------------
class MemoizingPricerBridge:
    """Exact memoization wrapper around ``PricerBridge`` (or stub) keyed by all 7 pricing inputs."""

    def __init__(self, inner: Any):
        self._inner = inner
        self._cache: Dict[Tuple[str, float, float, float, float, float, float], Dict[str, Any]] = {}
        self.calls = 0
        self.hits = 0

    def price(
        self,
        option_type: str,
        spot: float,
        strike: float,
        expiry: float,
        rate: float,
        dividend: float,
        vol: float,
    ) -> Dict[str, Any]:
        key = (
            str(option_type),
            float(spot),
            float(strike),
            float(expiry),
            float(rate),
            float(dividend),
            float(vol),
        )
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.calls += 1
        res = self._inner.price(*key)
        self._cache[key] = res
        return res


# --------------------------------------------------------------------------------------
# Track 2 per-ticker pipeline (M1D pipeline + causal EWMA vols)
# --------------------------------------------------------------------------------------
def estimator_metrics_key(df: pd.DataFrame, key: str) -> Dict[str, Any]:
    """Per-estimator diagnostics matching ``m1b_quotes_study.estimator_metrics`` for any ``VOL_KEYS`` entry."""
    if key in ("20d", "60d"):
        w = 20 if key == "20d" else 60
        return ms.estimator_metrics(df, w)
    if len(df) == 0:
        return {
            "n": 0, "bias_usd": None, "mae_usd": None, "mae_bps_of_spot": None,
            "inside_spread_rate_pct": None, "mean_dist_outside_usd_all": None,
            "mean_dist_outside_usd_when_outside": None, "n_outside": 0,
        }
    sub = df[df[f"err_{key}"].notna()]
    n = len(sub)
    if n == 0:
        return {
            "n": 0, "bias_usd": None, "mae_usd": None, "mae_bps_of_spot": None,
            "inside_spread_rate_pct": None, "mean_dist_outside_usd_all": None,
            "mean_dist_outside_usd_when_outside": None, "n_outside": 0,
        }
    err = sub[f"err_{key}"].to_numpy(float)
    dist = sub[f"dist_outside_{key}"].to_numpy(float)
    outside = dist > 0
    return {
        "n": int(n),
        "bias_usd": float(np.mean(err)),
        "mae_usd": float(np.mean(np.abs(err))),
        "mae_bps_of_spot": float(np.mean(np.abs(err) / sub["spot"].to_numpy(float)) * 1e4),
        "inside_spread_rate_pct": float(100.0 * np.mean(~outside)),
        "mean_dist_outside_usd_all": float(np.mean(dist)),
        "mean_dist_outside_usd_when_outside": float(np.mean(dist[outside])) if outside.any() else 0.0,
        "n_outside": int(outside.sum()),
    }


def run_ticker_m2b(
    ti: TickerInputs,
    treasury: pd.DataFrame,
    bridge: Any,
    source: str,
    lam_pre: Optional[float],
    schedule: Optional[List[Dict[str, Any]]] = None,
) -> st.TickerRun:
    """Exact M1D weekly pipeline extended with causal EWMA volatilities & scores (only ``--vol`` varies)."""
    schedule = schedule if schedule is not None else ms.weekly_schedule()
    t = ti.ticker
    have_bars = ti.raw_bars is not None and ti.adj_bars is not None and len(ti.raw_bars) > 0 and len(ti.adj_bars) > 0
    chain_all, counts = (
        cd.standard_ticker_chain(ti.options, t)
        if ti.options is not None
        else (
            pd.DataFrame(),
            {
                "n_option_rows_loaded": 0,
                "n_excluded_other_symbol": 0,
                "n_excluded_adjusted_or_other_root": 0,
                "n_option_rows_standard": 0,
            },
        )
    )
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
            "split_basis_status": "", "ewma_n_contiguous_returns": None, "ewma_span_start_date": None,
            "regime_label": "",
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

        assert idx is not None
        vols = st.trailing_vols(adj_dates, rets, d, idx)
        j = bisect_left(adj_dates, d) - 1
        ewma = (
            ewma_vol_bundle(adj_dates, rets, j, idx, lam_pre=lam_pre, min_n=TRACK2_MIN_CONTIGUOUS)
            if vols["ok"] and j >= 0
            else {"ok": False, "reason": "ewma_skipped_vols_unavailable", "n_contiguous_returns": None,
                  "span_start_date": None}
        )
        log["ewma_n_contiguous_returns"] = ewma.get("n_contiguous_returns")
        log["ewma_span_start_date"] = ewma.get("span_start_date")
        rate = ms.lagged_treasury_rate(treasury, d)
        if not vols["ok"] or not ewma["ok"] or not rate["ok"]:
            reasons = [x["reason"] for x in (vols, ewma, rate) if not x["ok"] and x["reason"] != "ewma_skipped_vols_unavailable"]
            log["exclusion_reason"] = "inputs_unavailable:" + ";".join(reasons)
            continue
        is_cooldown = bool(vols["vol_20d"] < vols["vol_60d"])
        regime_lbl = "cooldown" if is_cooldown else "rising_or_flat"
        log["regime_label"] = regime_lbl

        div = st.normalised_ttm_dividends(ti.dividends, ti.splits, d)
        q = math.log(1.0 + div["total"] / spot)
        t_years = ms.expiry_years(d, sel["expiry"])
        exdiv_flag = ms.ex_dividend_in_window(ti.dividends, d, sel["expiry"])
        mids = {cp: 0.5 * (sel["legs"][cp]["bid"] + sel["legs"][cp]["ask"]) if cp in valid_types else None
                for cp in ("call", "put")}
        basis = m1d.verify_split_basis(
            spot, sel["strike"], mids["call"], mids["put"], t_years, rate["r"],
            [r for r, x in zip(future_ratios_all, split_dates) if x > d],
        )
        log["split_basis_status"] = basis["status"]
        if basis["flagged"]:
            log["exclusion_reason"] = f"split_basis_mismatch:{basis['status']}"
            continue

        all_vols: Dict[str, Optional[float]] = {
            "20d": vols["vol_20d"],
            "60d": vols["vol_60d"],
            **{ek: ewma[ek] for ek in EWMA_VOL_KEYS},
        }
        try:
            rows: List[Dict[str, Any]] = []
            for cp in valid_types:
                leg = sel["legs"][cp]
                models: Dict[str, Optional[float]] = {}
                for k in VOL_KEYS:
                    vk = all_vols[k]
                    models[k] = (
                        bridge.price(cp, spot, sel["strike"], t_years, rate["r"], q, vk)["price"]
                        if vk is not None
                        else None
                    )
                assert models["20d"] is not None and models["60d"] is not None
                ewma_models = [models[k] for k in EWMA_VOL_KEYS if models[k] is not None]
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
                    # Strictly over {model_20d, model_60d} for M1B/M1C/M1D regression parity
                    "put_early_exercise_bound_flag": ms.put_early_exercise_bound_flag(
                        cp, sel["strike"], spot, [models["20d"], models["60d"]]
                    ),
                    "put_early_exercise_bound_flag_ewma": ms.put_early_exercise_bound_flag(
                        cp, sel["strike"], spot, ewma_models
                    ),
                    "vol_120d": vols["vol_120d"], "vol_20d_lag20": vols["vol_20d_lag20"],
                    "ttm_dividend_raw": div["total_raw"], "n_dividends_in_window": div["n_dividends"],
                    "n_splits_applied": div["n_splits_applied"],
                    "dividend_split_factors": ";".join(f"{f:g}" for f in div["factors"]),
                    "quote_size_present": leg["size"] is not None, "split_basis_status": basis["status"],
                    "atm_spot_over_strike": basis["atm_spot_over_strike"],
                    "parity_implied_spot": basis["parity_implied_spot"],
                    "parity_spot_ratio": basis["parity_spot_ratio"], "standard_contract_only": True,
                    "bucket": m1d.classify_bucket(vols["vol_120d"]),
                    "regime_cooldown": is_cooldown,
                    "regime_label": regime_lbl,
                    "ewma_n_contiguous_returns": ewma["n_contiguous_returns"],
                    "ewma_span_start_date": ewma["span_start_date"],
                    "ewma_lambda_pre": lam_pre,
                }
                sc_ref: Optional[Dict[str, float]] = None
                for k in VOL_KEYS:
                    mk = models[k]
                    if k not in ("20d", "60d"):
                        row[f"vol_{k}"] = all_vols[k]
                    if mk is None:
                        row[f"model_{k}"] = None
                        row[f"err_{k}"] = None
                        row[f"abs_err_{k}"] = None
                        row[f"inside_spread_{k}"] = None
                        row[f"dist_outside_{k}"] = None
                    else:
                        sc = ms.spread_score(mk, leg["bid"], leg["ask"])
                        sc_ref = sc
                        row[f"model_{k}"] = mk
                        row[f"err_{k}"] = sc["err"]
                        row[f"abs_err_{k}"] = sc["abs_err"]
                        row[f"inside_spread_{k}"] = sc["inside"]
                        row[f"dist_outside_{k}"] = sc["dist_outside"]
                assert sc_ref is not None
                row["mid"] = sc_ref["mid"]
                row["rel_spread"] = row["spread"] / row["mid"]
                row["D_bps"] = 1e4 * (row["abs_err_20d"] - row["abs_err_60d"]) / spot
                for ek in EWMA_VOL_KEYS:
                    ae = row[f"abs_err_{ek}"]
                    row[f"D_{ek}_60"] = 1e4 * (ae - row["abs_err_60d"]) / spot if ae is not None else None
                    row[f"D_{ek}_20"] = 1e4 * (ae - row["abs_err_20d"]) / spot if ae is not None else None
                row["D_ewma094_60"] = row["D_ewma_094_60"]
                row["D_ewma094_20"] = row["D_ewma_094_20"]
                row["D_ewma_094_dem_vs_094"] = (
                    1e4 * (row["abs_err_ewma_094_dem"] - row["abs_err_ewma_094"]) / spot
                )
                row["D_ewma_pre_vs_094"] = (
                    1e4 * (row["abs_err_ewma_pre"] - row["abs_err_ewma_094"]) / spot
                    if row["abs_err_ewma_pre"] is not None
                    else None
                )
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
# Track 2 regression guards (M1B SPY, M1C original_9 + SPY, M1D combined_15 + SPY)
# --------------------------------------------------------------------------------------
def _bool_arr(series: pd.Series) -> np.ndarray:
    def _to_bool(v: Any) -> bool:
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes")
        return bool(v)

    return np.array([_to_bool(v) for v in series], dtype=bool)


def _compare_frames_m1d(a: pd.DataFrame, b: pd.DataFrame, tol: float, what: str) -> Dict[str, Any]:
    ka = a.sort_values(["date", "option_type"]).reset_index(drop=True)
    kb = b.sort_values(["date", "option_type"]).reset_index(drop=True)
    out: Dict[str, Any] = {"compared_against": what, "n_m2b_rows": int(len(ka)), "n_ref_rows": int(len(kb))}
    if len(ka) != len(kb) or not (ka["date"].astype(str).to_numpy() == kb["date"].astype(str).to_numpy()).all() or \
            not (ka["option_type"].to_numpy() == kb["option_type"].to_numpy()).all():
        out.update(match=False, max_abs_diff=None, reason="row sets (date, option_type) differ")
        return out
    worst = 0.0
    num_cols = list(st.REGRESSION_COLUMNS) + ["vol_120d", "vol_20d_lag20", "D_bps"]
    for col in num_cols:
        x, y = ka[col].to_numpy(float), kb[col].to_numpy(float)
        if not np.allclose(x, y, rtol=tol, atol=tol, equal_nan=True):
            finite = np.abs(x - y)
            finite = finite[np.isfinite(finite)]
            dmax = float(finite.max()) if len(finite) else None
            out.update(match=False, max_abs_diff=dmax, reason=f"column {col} differs")
            return out
        finite = np.abs(x - y)
        finite = finite[np.isfinite(finite)]
        if len(finite):
            worst = max(worst, float(finite.max()))
    for col in ("inside_spread_20d", "inside_spread_60d", "put_early_exercise_bound_flag"):
        if not (_bool_arr(ka[col]) == _bool_arr(kb[col])).all():
            out.update(match=False, max_abs_diff=worst, reason=f"column {col} differs")
            return out
    out.update(match=True, max_abs_diff=worst, reason="")
    return out


def m1c_regression_check_m2b(
    runs: Dict[str, st.TickerRun],
    m1c_results_csv: Optional[Path | str],
    tol: float = CSV_REGRESSION_TOL,
) -> Dict[str, Any]:
    """Compare retained ``original_9 + SPY`` rows against ``m1c_contract_results.csv``."""
    if m1c_results_csv is None:
        return {"status": "not_run", "reason": "skipped_or_offline", "path": None, "checks": []}
    p = Path(m1c_results_csv)
    if not p.is_file():
        return {"status": "not_run", "reason": "reference_csv_not_found", "path": str(p), "checks": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = pd.read_csv(p, float_precision="round_trip")
    checks = []
    for t in dd.ORIGINAL_9 + [dd.REFERENCE]:
        run = runs.get(t)
        if run is None:
            continue
        mine = run.results
        theirs = ref[ref["ticker"] == t]
        if len(mine) == 0 and len(theirs) == 0:
            continue
        c = st._compare_frames(mine, theirs, tol, tol, f"{p}:{t}")
        c["ticker"] = t
        checks.append(c)
    bad = [c for c in checks if not c["match"] or (c.get("max_abs_diff") or 0.0) > tol]
    out = {
        "status": "match" if not bad else "MISMATCH",
        "path": str(p),
        "tolerance": tol,
        "tickers_checked": [c["ticker"] for c in checks],
        "max_abs_diff": max([c.get("max_abs_diff") or 0.0 for c in checks], default=0.0),
        "checks": checks,
    }
    if bad:
        raise RegressionError("M2B original_9/SPY rows do not reproduce M1C outputs: " + json.dumps(bad, default=str))
    return out


def m1d_regression_check_m2b(
    runs: Dict[str, st.TickerRun],
    m1d_results_csv: Optional[Path | str],
    tol: float = M1D_REGRESSION_TOL,
) -> Dict[str, Any]:
    """Compare all loaded ``combined_15 + SPY`` rows against ``m1d_contract_results.csv`` (``tol = 0.0``)."""
    if m1d_results_csv is None:
        return {"status": "not_run", "reason": "skipped_or_offline", "path": None, "checks": []}
    p = Path(m1d_results_csv)
    if not p.is_file():
        return {"status": "not_run", "reason": "reference_csv_not_found", "path": str(p), "checks": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = pd.read_csv(p, float_precision="round_trip")
    checks = []
    for t in dd.ALL_TICKERS:
        run = runs.get(t)
        if run is None:
            continue
        mine = run.results
        theirs = ref[ref["ticker"] == t]
        if len(mine) == 0 and len(theirs) == 0:
            continue
        c = _compare_frames_m1d(mine, theirs, tol, f"{p}:{t}")
        c["ticker"] = t
        checks.append(c)
    bad = [c for c in checks if not c["match"] or (c.get("max_abs_diff") or 0.0) > tol]
    out = {
        "status": "match" if not bad else "MISMATCH",
        "path": str(p),
        "tolerance": tol,
        "tickers_checked": [c["ticker"] for c in checks],
        "max_abs_diff": max([c.get("max_abs_diff") or 0.0 for c in checks], default=0.0),
        "checks": checks,
    }
    if bad:
        raise RegressionError("M2B rows do not reproduce M1D outputs: " + json.dumps(bad, default=str))
    return out


# --------------------------------------------------------------------------------------
# Track 2 paired scores & multi-score panel helpers (never reuses M1C panel.rising)
# --------------------------------------------------------------------------------------
def paired_scores_m2b(results: pd.DataFrame) -> pd.DataFrame:
    """One row per paired ``(ticker, date)`` with mean Call/Put score for every entry in ``SCORE_DEFS``."""
    base_cols = [
        "ticker", "date", "week_wednesday", "vol_120d", "vol_20d", "vol_60d", "vol_20d_lag20",
        "bucket", "regime_cooldown", "regime_label",
    ]
    score_cols = [s for s, _, _, _ in SCORE_DEFS]
    cols = base_cols + score_cols + ["D_call", "D_put"]
    if len(results) == 0:
        return pd.DataFrame(columns=cols)
    p = results[results["paired_date"].astype(bool)]
    rows: List[Dict[str, Any]] = []
    for (t, d), g in p.groupby(["ticker", "date"], sort=True):
        c, u = g[g["option_type"] == "call"], g[g["option_type"] == "put"]
        if len(c) != 1 or len(u) != 1:
            continue
        rec: Dict[str, Any] = {
            "ticker": t,
            "date": d,
            "week_wednesday": g["week_wednesday"].iloc[0],
            "vol_120d": float(g["vol_120d"].iloc[0]),
            "vol_20d": float(g["vol_20d"].iloc[0]),
            "vol_60d": float(g["vol_60d"].iloc[0]),
            "vol_20d_lag20": float(g["vol_20d_lag20"].iloc[0]),
            "bucket": g["bucket"].iloc[0],
            "regime_cooldown": bool(g["regime_cooldown"].iloc[0]),
            "regime_label": g["regime_label"].iloc[0],
            "D_call": float(c["D_bps"].iloc[0]),
            "D_put": float(u["D_bps"].iloc[0]),
        }
        for sname in score_cols:
            vc = _opt_float(c[sname].iloc[0])
            vp = _opt_float(u[sname].iloc[0])
            rec[sname] = 0.5 * (vc + vp) if (vc is not None and vp is not None) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows, columns=cols)


def build_score_panel(
    scores: pd.DataFrame,
    tickers: Sequence[str],
    weeks: Sequence[str],
    score_col: str,
) -> Tuple[st.Panel, np.ndarray, np.ndarray]:
    """Build ``(Panel, cooldown_mat, bmat)`` on the 96-week master calendar grid for ``score_col``.

    ``panel.rising`` is intentionally kept all-False and never consulted; ``cooldown_mat`` holds
    ``vol_20d < vol_60d`` strictly from trailing vols before ``d``.
    """
    w_idx = {w: i for i, w in enumerate(weeks)}
    t_idx = {t: j for j, t in enumerate(tickers)}
    W, S = len(weeks), len(tickers)
    Dm = np.full((W, S), np.nan)
    V = np.full((W, S), np.nan)
    Cool = np.zeros((W, S), dtype=bool)
    for r in scores.itertuples(index=False):
        j = t_idx.get(r.ticker)
        if j is None:
            continue
        i = w_idx[r.week_wednesday]
        sv = _opt_float(getattr(r, score_col))
        if sv is not None:
            Dm[i, j] = sv
        V[i, j] = float(r.vol_120d)
        Cool[i, j] = bool(r.regime_cooldown)
    panel = st.Panel(list(tickers), list(weeks), Dm, ~np.isnan(Dm), V, np.zeros((W, S), dtype=bool))
    return panel, Cool, m1d.bucket_matrix(V)


def _cell_stats_generic(
    panel: st.Panel,
    mask: np.ndarray,
    scores: pd.DataFrame,
    results: pd.DataFrame,
    score_col: str,
    cache: st._CountsCache,
    blocks: Tuple[int, ...] = TRACK2_SENSITIVITY_BLOCKS,
    primary_block: int = TRACK2_PRIMARY_BLOCK,
) -> Dict[str, Any]:
    est_a, est_b, _ = SCORE_BY_NAME[score_col]
    Dz = np.nan_to_num(panel.D)
    ones = np.ones((1, len(panel.weeks)))
    n_j = mask.sum(axis=0)
    contrib = [panel.tickers[j] for j in range(len(panel.tickers)) if n_j[j] > 0]
    tw = int(n_j.sum())
    cal = int(mask.any(axis=1).sum())
    max_share = float(n_j.max() / tw) if tw else None
    min_tw = int(n_j[n_j > 0].min()) if tw else None
    obs_eq, obs_pool, k = m1d.eq_weight_stats(ones, Dz, mask)
    eq = float(obs_eq[0]) if k[0] > 0 else None
    pooled = float(obs_pool[0]) if tw else None

    # Exact paired (ticker, date) slice for win/loss/tie and leg-level MAEs
    pair_keys = set()
    w_arr = panel.weeks
    for wi, ti_idx in zip(*np.where(mask)):
        pair_keys.add((panel.tickers[ti_idx], w_arr[wi]))
    if pair_keys and len(scores):
        keep = [
            (t, w) in pair_keys for t, w in zip(scores["ticker"], scores["week_wednesday"])
        ]
        sel = scores[keep]
        sel = sel[sel[score_col].notna()]
    else:
        sel = scores.iloc[0:0]

    vals = [float(x) for x in sel[score_col]]
    wins = sum(1 for x in vals if _classify_pair(x) == "a")
    losses = sum(1 for x in vals if _classify_pair(x) == "b")
    ties = len(vals) - wins - losses
    pct_wins = float(100.0 * wins / len(vals)) if vals else None

    per_stock_tw = {panel.tickers[j]: int(n_j[j]) for j in range(len(panel.tickers)) if n_j[j] > 0}
    per_stock_mean: Dict[str, float] = {}
    if len(sel):
        for t, g in sel.groupby("ticker"):
            per_stock_mean[str(t)] = float(g[score_col].mean())

    legs = results.merge(sel[["ticker", "date"]], on=["ticker", "date"]) if (len(sel) and len(results)) else results.iloc[0:0]
    em_a = estimator_metrics_key(legs, est_a)
    em_b = estimator_metrics_key(legs, est_b)

    prim: Dict[str, Any] = {}
    sens: List[Dict[str, Any]] = []
    pge: Optional[float] = None
    if eq is not None:
        prim, sens, pge = m1d.boot_summary(
            eq,
            lambda C, Dz=Dz, mask=mask: m1d.eq_weight_stats(C, Dz, mask)[0],
            cache,
            blocks=blocks,
            primary=primary_block,
        )
    flags = m1d.sparsity_flags(len(contrib), tw, cal, max_share, min_tw)
    return {
        "n_contributing_stocks": len(contrib),
        "contributing_tickers": contrib,
        "n_paired_ticker_weeks": tw,
        "n_calendar_weeks": cal,
        "max_single_ticker_share": max_share,
        "min_ticker_weeks": min_tw,
        "mean_eq_wt_bps": eq,
        "mean_pooled_bps": pooled,
        "wins_a": wins,
        "losses_a": losses,
        "ties": ties,
        "pct_wins_a": pct_wins,
        "mae_a_usd": em_a["mae_usd"],
        "mae_b_usd": em_b["mae_usd"],
        "mae_a_bps": em_a["mae_bps_of_spot"],
        "mae_b_bps": em_b["mae_bps_of_spot"],
        "bias_a_usd": em_a["bias_usd"],
        "bias_b_usd": em_b["bias_usd"],
        "inside_spread_a_pct": em_a["inside_spread_rate_pct"],
        "inside_spread_b_pct": em_b["inside_spread_rate_pct"],
        "dist_outside_a_usd_all": em_a["mean_dist_outside_usd_all"],
        "dist_outside_b_usd_all": em_b["mean_dist_outside_usd_all"],
        "dist_outside_a_usd_outside_only": em_a["mean_dist_outside_usd_when_outside"],
        "dist_outside_b_usd_outside_only": em_b["mean_dist_outside_usd_when_outside"],
        "primary_block": primary_block,
        "ci95_low": prim.get("ci95_low"),
        "ci95_high": prim.get("ci95_high"),
        "bootstrap_se": prim.get("bootstrap_se"),
        "p_two_sided": prim.get("p_value_two_sided"),
        "p_directional_lt_zero": prim.get("p_value_one_sided_negative"),
        "p_boot_ge_zero": pge,
        "n_valid_resamples": prim.get("n_valid_resamples"),
        "block_length_sensitivity": [m1d._slim(s) for s in sens],
        "flags": flags,
        "per_stock_ticker_weeks": per_stock_tw,
        "per_stock_mean_bps": per_stock_mean,
    }


def _relabel_cooldown_missing(missing: Dict[str, str]) -> Dict[str, str]:
    mapping = {"no_high_regime_week": "no_cooldown_week", "no_low_regime_week": "no_rising_or_flat_week"}
    return {t: mapping.get(v, v) for t, v in missing.items()}


def _build_track2_analyses(
    runs: Dict[str, st.TickerRun],
    inputs: M1CInputs,
    tickers: Sequence[str],
    results: pd.DataFrame,
    log: pd.DataFrame,
    weeks: Sequence[str],
    resamples: int,
    lam_spy: Optional[float],
    lam_eq: Optional[float],
) -> Dict[str, Any]:
    stocks = [t for t in tickers if t != dd.REFERENCE]
    scores = paired_scores_m2b(results)
    cache = st._CountsCache(len(weeks), resamples, BOOT_SEED)

    # Helper mapping cohort name -> tickers list (SPY kept strictly separate)
    cohort_tickers_map: Dict[str, Tuple[List[str], bool]] = {
        c: ([t for t in dd.COHORTS[c] if t in stocks], False) for c in COHORT_ORDER
    }
    if dd.REFERENCE in tickers:
        cohort_tickers_map["SPY"] = ([dd.REFERENCE], True)

    # Cache (cohort, score) panels
    panel_cache: Dict[Tuple[str, str], Tuple[st.Panel, np.ndarray, np.ndarray]] = {}

    def _get_panel(cohort: str, score_col: str) -> Tuple[st.Panel, np.ndarray, np.ndarray]:
        key = (cohort, score_col)
        if key not in panel_cache:
            ct, _ = cohort_tickers_map.get(cohort, ([], False))
            panel_cache[key] = build_score_panel(scores, ct, weeks, score_col)
        return panel_cache[key]

    # --- 1) Cohort summary (H1 + all scores across combined_15, original_9, additional_6, SPY)
    cohort_rows: List[Dict[str, Any]] = []
    cohort_cells: Dict[Tuple[str, str], Dict[str, Any]] = {}
    cohort_names = list(COHORT_ORDER) + (["SPY"] if dd.REFERENCE in tickers else [])
    for cname in cohort_names:
        ct, is_ref = cohort_tickers_map[cname]
        c_res = results[results["ticker"].isin(ct)] if (len(results) and ct) else results.iloc[0:0]
        c_sc = scores[scores["ticker"].isin(ct)] if (len(scores) and ct) else scores.iloc[0:0]
        for sname, est_a, est_b, orth in SCORE_DEFS:
            panel, _, _ = _get_panel(cname, sname)
            st_d = _cell_stats_generic(panel, panel.paired, c_sc, c_res, sname, cache)
            row = {
                "cohort": cname,
                "is_reference": is_ref,
                "score": sname,
                "est_a": est_a,
                "est_b": est_b,
                "orthogonal_label": orth,
                "n_contributing_stocks": st_d["n_contributing_stocks"],
                "contributing_tickers": ",".join(st_d["contributing_tickers"]),
                "n_paired_ticker_weeks": st_d["n_paired_ticker_weeks"],
                "n_calendar_weeks": st_d["n_calendar_weeks"],
                "mean_eq_wt_bps": st_d["mean_eq_wt_bps"],
                "mean_pooled_bps": st_d["mean_pooled_bps"],
                "wins_a": st_d["wins_a"],
                "losses_a": st_d["losses_a"],
                "ties": st_d["ties"],
                "pct_wins_a": st_d["pct_wins_a"],
                "mae_a_usd": st_d["mae_a_usd"],
                "mae_b_usd": st_d["mae_b_usd"],
                "mae_a_bps": st_d["mae_a_bps"],
                "mae_b_bps": st_d["mae_b_bps"],
                "bias_a_usd": st_d["bias_a_usd"],
                "bias_b_usd": st_d["bias_b_usd"],
                "inside_spread_a_pct": st_d["inside_spread_a_pct"],
                "inside_spread_b_pct": st_d["inside_spread_b_pct"],
                "dist_outside_a_usd_all": st_d["dist_outside_a_usd_all"],
                "dist_outside_b_usd_all": st_d["dist_outside_b_usd_all"],
                "dist_outside_a_usd_outside_only": st_d["dist_outside_a_usd_outside_only"],
                "dist_outside_b_usd_outside_only": st_d["dist_outside_b_usd_outside_only"],
                "primary_block": st_d["primary_block"],
                "ci95_low": st_d["ci95_low"],
                "ci95_high": st_d["ci95_high"],
                "bootstrap_se": st_d["bootstrap_se"],
                "p_two_sided": st_d["p_two_sided"],
                "p_directional_lt_zero": st_d["p_directional_lt_zero"],
                "p_boot_ge_zero": st_d["p_boot_ge_zero"],
                "n_valid_resamples": st_d["n_valid_resamples"],
                "block_length_sensitivity": json.dumps(st_d["block_length_sensitivity"]),
                "exploratory": False,
            }
            cohort_rows.append(row)
            cohort_cells[(cname, sname)] = {**st_d, "cohort": cname, "is_reference": is_ref, "score": sname,
                                            "est_a": est_a, "est_b": est_b, "orthogonal_label": orth}
    cohort_df = pd.DataFrame(cohort_rows, columns=COHORT_SUMMARY_COLUMNS)

    # --- 2) S1: cooldown vs rising_or_flat marginal cells + within-stock contrast
    s1_rows: List[Dict[str, Any]] = []
    s1_json: Dict[str, Any] = {}
    for cname in cohort_names:
        ct, _ = cohort_tickers_map[cname]
        c_res = results[results["ticker"].isin(ct)] if (len(results) and ct) else results.iloc[0:0]
        c_sc = scores[scores["ticker"].isin(ct)] if (len(scores) and ct) else scores.iloc[0:0]
        for sname in S1_SCORES:
            est_a, est_b, _ = SCORE_BY_NAME[sname]
            panel, cool_mat, _ = _get_panel(cname, sname)
            m_cool = _cell_stats_generic(panel, panel.paired & cool_mat, c_sc, c_res, sname, cache)
            m_rise = _cell_stats_generic(panel, panel.paired & ~cool_mat, c_sc, c_res, sname, cache)
            for lvl, m_d in (("marginal_cooldown", m_cool), ("marginal_rising_or_flat", m_rise)):
                s1_rows.append(
                    {
                        "level": lvl, "cohort": cname, "ticker": "", "score": sname, "est_a": est_a, "est_b": est_b,
                        "n_contributing_stocks": m_d["n_contributing_stocks"],
                        "contributing_tickers": ",".join(m_d["contributing_tickers"]),
                        "stocks_missing_a_regime": "",
                        "n_paired_ticker_weeks": m_d["n_paired_ticker_weeks"],
                        "n_calendar_weeks": m_d["n_calendar_weeks"],
                        "n_cooldown": m_d["n_paired_ticker_weeks"] if lvl == "marginal_cooldown" else 0,
                        "n_rising_or_flat": m_d["n_paired_ticker_weeks"] if lvl == "marginal_rising_or_flat" else 0,
                        "mean_eq_wt_bps": m_d["mean_eq_wt_bps"],
                        "mean_pooled_bps": m_d["mean_pooled_bps"],
                        "mean_cooldown_bps": m_d["mean_eq_wt_bps"] if lvl == "marginal_cooldown" else None,
                        "mean_rising_or_flat_bps": m_d["mean_eq_wt_bps"] if lvl == "marginal_rising_or_flat" else None,
                        "wins_a": m_d["wins_a"], "losses_a": m_d["losses_a"], "ties": m_d["ties"],
                        "pct_wins_a": m_d["pct_wins_a"],
                        "primary_block": m_d["primary_block"],
                        "ci95_low": m_d["ci95_low"], "ci95_high": m_d["ci95_high"],
                        "bootstrap_se": m_d["bootstrap_se"],
                        "p_two_sided": m_d["p_two_sided"],
                        "p_directional_lt_zero": m_d["p_directional_lt_zero"],
                        "p_boot_ge_zero": m_d["p_boot_ge_zero"],
                        "n_valid_resamples": m_d["n_valid_resamples"],
                        "block_length_sensitivity": json.dumps(m_d["block_length_sensitivity"]),
                        "flags": ";".join(m_d["flags"]),
                        "exploratory": False,
                    }
                )
            test = st.regime_contrast_test(
                panel, cool_mat, cache, paired=panel.paired,
                blocks=TRACK2_SENSITIVITY_BLOCKS, primary_block=TRACK2_PRIMARY_BLOCK,
                label=f"S1 cooldown_minus_rising_or_flat ({cname}, {sname})",
            )
            missing_relab = _relabel_cooldown_missing(test.get("stocks_missing_a_regime", {}))
            bp = test.get("bootstrap_primary", {})
            sens = [m1d._slim(s) for s in test.get("block_length_sensitivity", [])]
            s1_rows.append(
                {
                    "level": "contrast_cohort", "cohort": cname, "ticker": "", "score": sname,
                    "est_a": est_a, "est_b": est_b,
                    "n_contributing_stocks": test["n_stocks_with_both_regimes"],
                    "contributing_tickers": ",".join(test["stocks_with_both_regimes"]),
                    "stocks_missing_a_regime": json.dumps(missing_relab, sort_keys=True),
                    "n_paired_ticker_weeks": test["n_paired_ticker_weeks"],
                    "n_calendar_weeks": int(panel.paired[:, [panel.tickers.index(t) for t in test["stocks_with_both_regimes"]]].any(axis=1).sum())
                    if test["stocks_with_both_regimes"] else 0,
                    "n_cooldown": sum(ps["n_high"] for ps in test["per_stock"].values()),
                    "n_rising_or_flat": sum(ps["n_low"] for ps in test["per_stock"].values()),
                    "mean_eq_wt_bps": test.get("contrast_mean"),
                    "mean_pooled_bps": None,
                    "mean_cooldown_bps": test.get("high_mean"),
                    "mean_rising_or_flat_bps": test.get("low_mean"),
                    "wins_a": None, "losses_a": None, "ties": None, "pct_wins_a": None,
                    "primary_block": TRACK2_PRIMARY_BLOCK,
                    "ci95_low": bp.get("ci95_low"), "ci95_high": bp.get("ci95_high"),
                    "bootstrap_se": bp.get("bootstrap_se"),
                    "p_two_sided": bp.get("p_value_two_sided"),
                    "p_directional_lt_zero": bp.get("p_value_one_sided_negative"),
                    "p_boot_ge_zero": None,
                    "n_valid_resamples": bp.get("n_valid_resamples"),
                    "block_length_sensitivity": json.dumps(sens),
                    "flags": "", "exploratory": False,
                }
            )
            for t, ps in test["per_stock"].items():
                s1_rows.append(
                    {
                        "level": "contrast_stock", "cohort": cname, "ticker": t, "score": sname,
                        "est_a": est_a, "est_b": est_b,
                        "n_contributing_stocks": 1, "contributing_tickers": t, "stocks_missing_a_regime": "",
                        "n_paired_ticker_weeks": ps["n_high"] + ps["n_low"], "n_calendar_weeks": ps["n_high"] + ps["n_low"],
                        "n_cooldown": ps["n_high"], "n_rising_or_flat": ps["n_low"],
                        "mean_eq_wt_bps": ps["contrast"], "mean_pooled_bps": ps["contrast"],
                        "mean_cooldown_bps": ps["mean_high"], "mean_rising_or_flat_bps": ps["mean_low"],
                        "exploratory": False,
                    }
                )
            s1_json[f"{cname}__{sname}"] = {
                "marginal_cooldown": m_cool,
                "marginal_rising_or_flat": m_rise,
                "contrast_cooldown_minus_rising_or_flat": {
                    "contrast_mean_bps": test.get("contrast_mean"),
                    "mean_cooldown_bps": test.get("high_mean"),
                    "mean_rising_or_flat_bps": test.get("low_mean"),
                    "n_stocks_with_both_regimes": test["n_stocks_with_both_regimes"],
                    "stocks_with_both_regimes": test["stocks_with_both_regimes"],
                    "stocks_missing_a_regime": missing_relab,
                    "per_stock": {
                        t: {
                            "n_cooldown": ps["n_high"], "n_rising_or_flat": ps["n_low"],
                            "mean_cooldown_bps": ps["mean_high"], "mean_rising_or_flat_bps": ps["mean_low"],
                            "contrast_bps": ps["contrast"],
                        }
                        for t, ps in test["per_stock"].items()
                    },
                    "bootstrap_primary": m1d._slim(bp) if bp else None,
                    "block_length_sensitivity": sens,
                },
            }
    s1_df = pd.DataFrame(s1_rows, columns=REGIME_COOLDOWN_COLUMNS)

    # --- 3) S2: 4 fixed vol_120d buckets (3 equity cohorts; SPY strictly excluded)
    s2_rows: List[Dict[str, Any]] = []
    s2_cells: List[Dict[str, Any]] = []
    for cname in S2_COHORT_ORDER:
        ct, _ = cohort_tickers_map[cname]
        c_res = results[results["ticker"].isin(ct)] if (len(results) and ct) else results.iloc[0:0]
        c_sc = scores[scores["ticker"].isin(ct)] if (len(scores) and ct) else scores.iloc[0:0]
        for sname in S2_SCORES:
            est_a, est_b, _ = SCORE_BY_NAME[sname]
            panel, _, bmat = _get_panel(cname, sname)
            for bi, bname in enumerate(m1d.BUCKET_NAMES):
                mask = panel.paired & (bmat == bi)
                st_d = _cell_stats_generic(panel, mask, c_sc, c_res, sname, cache)
                row = {
                    "cohort": cname, "bucket": bname, "score": sname, "est_a": est_a, "est_b": est_b,
                    "n_contributing_stocks": st_d["n_contributing_stocks"],
                    "contributing_tickers": ",".join(st_d["contributing_tickers"]),
                    "n_paired_ticker_weeks": st_d["n_paired_ticker_weeks"],
                    "n_calendar_weeks": st_d["n_calendar_weeks"],
                    "max_single_ticker_share": st_d["max_single_ticker_share"],
                    "min_ticker_weeks": st_d["min_ticker_weeks"],
                    "mean_eq_wt_bps": st_d["mean_eq_wt_bps"],
                    "mean_pooled_bps": st_d["mean_pooled_bps"],
                    "mae_a_usd": st_d["mae_a_usd"], "mae_b_usd": st_d["mae_b_usd"],
                    "mae_a_bps": st_d["mae_a_bps"], "mae_b_bps": st_d["mae_b_bps"],
                    "wins_a": st_d["wins_a"], "losses_a": st_d["losses_a"], "ties": st_d["ties"],
                    "pct_wins_a": st_d["pct_wins_a"],
                    "primary_block": st_d["primary_block"],
                    "ci95_low": st_d["ci95_low"], "ci95_high": st_d["ci95_high"],
                    "bootstrap_se": st_d["bootstrap_se"],
                    "p_two_sided": st_d["p_two_sided"],
                    "p_directional_lt_zero": st_d["p_directional_lt_zero"],
                    "p_boot_ge_zero": st_d["p_boot_ge_zero"],
                    "n_valid_resamples": st_d["n_valid_resamples"],
                    "block_length_sensitivity": json.dumps(st_d["block_length_sensitivity"]),
                    "flags": ";".join(st_d["flags"]),
                    "per_stock_ticker_weeks": json.dumps(st_d["per_stock_ticker_weeks"], sort_keys=True),
                    "per_stock_mean_bps": json.dumps(st_d["per_stock_mean_bps"], sort_keys=True),
                    "exploratory": False,
                }
                s2_rows.append(row)
                s2_cells.append({**st_d, "cohort": cname, "bucket": bname, "score": sname, "est_a": est_a, "est_b": est_b})
    s2_df = pd.DataFrame(s2_rows, columns=BUCKET_SUMMARY_COLUMNS)

    # --- 4) S3: lambda grid & demeaned check across cohorts & regimes
    s3_rows: List[Dict[str, Any]] = []
    for cname in cohort_names:
        ct, is_ref = cohort_tickers_map[cname]
        c_res = results[results["ticker"].isin(ct)] if (len(results) and ct) else results.iloc[0:0]
        c_sc = scores[scores["ticker"].isin(ct)] if (len(scores) and ct) else scores.iloc[0:0]
        lam_pre_here = lam_spy if is_ref else lam_eq
        lam_a_lookup: Dict[str, Optional[float]] = {
            "ewma_090": LAMBDA_SHORT,
            "ewma_094": LAMBDA_PRIMARY,
            "ewma_097": LAMBDA_LONG,
            "ewma_pre": lam_pre_here,
            "ewma_094_dem": LAMBDA_PRIMARY,
        }
        for sname in S3_SCORES:
            est_a, est_b, orth = SCORE_BY_NAME[sname]
            panel, cool_mat, _ = _get_panel(cname, sname)
            for reg_lbl, mask in (
                ("all", panel.paired),
                ("cooldown", panel.paired & cool_mat),
                ("rising_or_flat", panel.paired & ~cool_mat),
            ):
                st_d = _cell_stats_generic(panel, mask, c_sc, c_res, sname, cache)
                s3_rows.append(
                    {
                        "cohort": cname, "is_reference": is_ref, "regime": reg_lbl,
                        "score": sname, "est_a": est_a, "est_b": est_b, "orthogonal_label": orth,
                        "lambda_a": lam_a_lookup.get(est_a),
                        "n_contributing_stocks": st_d["n_contributing_stocks"],
                        "contributing_tickers": ",".join(st_d["contributing_tickers"]),
                        "n_paired_ticker_weeks": st_d["n_paired_ticker_weeks"],
                        "n_calendar_weeks": st_d["n_calendar_weeks"],
                        "mean_eq_wt_bps": st_d["mean_eq_wt_bps"],
                        "mean_pooled_bps": st_d["mean_pooled_bps"],
                        "wins_a": st_d["wins_a"], "losses_a": st_d["losses_a"], "ties": st_d["ties"],
                        "pct_wins_a": st_d["pct_wins_a"],
                        "primary_block": st_d["primary_block"],
                        "ci95_low": st_d["ci95_low"], "ci95_high": st_d["ci95_high"],
                        "bootstrap_se": st_d["bootstrap_se"],
                        "p_two_sided": st_d["p_two_sided"],
                        "p_directional_lt_zero": st_d["p_directional_lt_zero"],
                        "p_boot_ge_zero": st_d["p_boot_ge_zero"],
                        "n_valid_resamples": st_d["n_valid_resamples"],
                        "block_length_sensitivity": json.dumps(st_d["block_length_sensitivity"]),
                        "flags": ";".join(st_d["flags"]),
                        "exploratory": False,
                    }
                )
    s3_df = pd.DataFrame(s3_rows, columns=LAMBDA_GRID_COLUMNS)

    # --- 5) S4: Leave-one-stock-out on combined_15, original_9, additional_6 (when >= 2 contributing stocks)
    s4_rows: List[Dict[str, Any]] = []
    ones = np.ones((1, len(weeks)))
    for sname in S4_SCORES:
        for cname in COHORT_ORDER:
            panel, _, _ = _get_panel(cname, sname)
            contrib = [panel.tickers[j] for j in range(len(panel.tickers)) if panel.paired[:, j].any()]
            if len(contrib) < 2:
                continue
            Dz = np.nan_to_num(panel.D)
            full_est: Optional[float] = None
            for omitted in ["none"] + contrib:
                if omitted == "none":
                    Mo = panel.paired
                    rem = list(contrib)
                else:
                    col_keep = np.array([t != omitted for t in panel.tickers], dtype=bool)
                    Mo = panel.paired & col_keep[None, :]
                    rem = [t for t in contrib if t != omitted]
                o, _, k = m1d.eq_weight_stats(ones, Dz, Mo)
                est = float(o[0]) if k[0] > 0 else None
                pr, _, _ = m1d.boot_summary(
                    est,
                    lambda C, Dz=Dz, Mo=Mo: m1d.eq_weight_stats(C, Dz, Mo)[0],
                    cache,
                    blocks=(TRACK2_PRIMARY_BLOCK,),
                    primary=TRACK2_PRIMARY_BLOCK,
                )
                if omitted == "none":
                    full_est = est
                lo, hi = pr.get("ci95_low"), pr.get("ci95_high")
                s4_rows.append(
                    {
                        "score": sname, "cohort": cname, "omitted_ticker": omitted,
                        "n_stocks": len(rem), "remaining_tickers": ",".join(rem),
                        "estimate_bps": est,
                        "delta_vs_full_bps": (est - full_est) if (est is not None and full_est is not None) else None,
                        "ci95_low": lo, "ci95_high": hi,
                        "ci_width": (hi - lo) if (lo is not None and hi is not None) else None,
                        "bootstrap_se": pr.get("bootstrap_se"),
                        "p_two_sided": pr.get("p_value_two_sided"),
                        "p_directional_lt_zero": pr.get("p_value_one_sided_negative"),
                        "n_valid_resamples": pr.get("n_valid_resamples"),
                    }
                )
    s4_df = pd.DataFrame(s4_rows, columns=LOO_COLUMNS)

    # --- Per-ticker summary & coverage (all requested tickers permanently visible, incl. MSTR no_data)
    tsum_rows: List[Dict[str, Any]] = []
    cov_rows: List[Dict[str, Any]] = []
    for t in tickers:
        run, ti = runs[t], inputs.tickers[t]
        res, lg = run.results, run.log
        sc = scores[scores["ticker"] == t] if len(scores) else scores.iloc[0:0]
        is_ref = (t == dd.REFERENCE)
        status = "ok" if len(sc) else ("no_paired_weeks" if len(res) else "no_data")
        trec: Dict[str, Any] = {
            "ticker": t, "cohort": dd.COHORT_OF[t], "group": dd.GROUP_OF[t],
            "is_reference": is_ref, "in_equity_cohorts": not is_ref,
            "n_scheduled_weeks": int(len(lg)), "n_paired_dates": int(len(sc)),
            "n_single_leg_dates": int((lg["status"] == "partial_single_leg").sum()),
            "n_excluded_dates": int((lg["status"] == "excluded").sum()),
            "n_contract_rows": int(len(res)),
            "pre_study_median_vol120": run.calibration.get("median"),
            "ewma_lambda_pre": lam_spy if is_ref else lam_eq,
            "status": status,
        }
        for sname in ("D_ewma094_60", "D_ewma094_20", "D_bps"):
            if len(sc) and sc[sname].notna().any():
                sv = sc[sname].dropna().to_numpy(float)
                wa = int(np.sum(sv < -TIE_EPS_BPS))
                wb = int(np.sum(sv > TIE_EPS_BPS))
                wt = int(len(sv)) - wa - wb
                trec[f"mean_{sname}_bps"] = float(np.mean(sv))
                trec[f"median_{sname}_bps"] = float(np.median(sv))
                trec[f"wins_{sname}"] = wa
                trec[f"losses_{sname}"] = wb
                trec[f"ties_{sname}"] = wt
                trec[f"pct_wins_{sname}"] = float(100.0 * wa / len(sv))
            else:
                trec[f"mean_{sname}_bps"] = None
                trec[f"median_{sname}_bps"] = None
                trec[f"wins_{sname}"] = None
                trec[f"losses_{sname}"] = None
                trec[f"ties_{sname}"] = None
                trec[f"pct_wins_{sname}"] = None
        for k in VOL_KEYS:
            em = estimator_metrics_key(res, k)
            trec[f"mae_{k}_usd"] = em["mae_usd"]
            trec[f"mae_{k}_bps_of_spot"] = em["mae_bps_of_spot"]
            trec[f"bias_{k}_usd"] = em["bias_usd"]
            trec[f"inside_spread_{k}_pct"] = em["inside_spread_rate_pct"]
        cool_sc = sc[sc["regime_cooldown"]] if len(sc) else sc
        rise_sc = sc[~sc["regime_cooldown"]] if len(sc) else sc
        trec["n_cooldown_weeks"] = int(len(cool_sc))
        trec["n_rising_or_flat_weeks"] = int(len(rise_sc))
        c_m = float(cool_sc["D_ewma094_60"].mean()) if len(cool_sc) else None
        r_m = float(rise_sc["D_ewma094_60"].mean()) if len(rise_sc) else None
        trec["cooldown_mean_D_ewma094_60_bps"] = c_m
        trec["rising_or_flat_mean_D_ewma094_60_bps"] = r_m
        trec["contrast_ewma094_60_bps"] = (c_m - r_m) if (c_m is not None and r_m is not None) else None
        for b in m1d.BUCKET_NAMES:
            trec[f"n_weeks_{b}"] = int((sc["bucket"] == b).sum()) if (not is_ref and len(sc)) else None
        tsum_rows.append(trec)

        reasons = lg.loc[lg["exclusion_reason"] != "", "exclusion_reason"].str.split(":").str[0].value_counts().to_dict()
        have = sorted(lg.loc[lg["status"] != "excluded", "scheduled_date"].dropna())
        basis = lg["split_basis_status"].value_counts().to_dict()
        n_sched = int(len(lg))
        n_paired = int((lg["status"] == "ok").sum())
        cov_rows.append(
            {
                "ticker": t, "cohort": dd.COHORT_OF[t], "group": dd.GROUP_OF[t], "is_reference": is_ref,
                "track2_status": status,
                "options_cache_present": ti.options is not None,
                "bars_raw_present": ti.raw_bars is not None,
                "bars_adj_all_present": ti.adj_bars is not None,
                "n_scheduled_weeks": n_sched, "n_dates_both_legs_valid": n_paired,
                "n_dates_single_leg": int((lg["status"] == "partial_single_leg").sum()),
                "n_dates_excluded": int((lg["status"] == "excluded").sum()),
                "n_contract_rows": int(len(res)),
                "paired_coverage_pct": round(100.0 * n_paired / n_sched, 2) if n_sched else 0.0,
                "first_date_with_quotes": have[0] if have else None,
                "last_date_with_quotes": have[-1] if have else None,
                "n_cooldown_weeks": int(len(cool_sc)),
                "n_rising_or_flat_weeks": int(len(rise_sc)),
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
                "ewma_lambda_pre": lam_spy if is_ref else lam_eq,
                "exclusion_reason_counts": json.dumps(reasons, sort_keys=True),
                "notes": ";".join(run.notes),
            }
        )
    tsum_df = pd.DataFrame(tsum_rows)
    cov_df = pd.DataFrame(cov_rows)

    # Per-estimator diagnostics JSON (overall, calls, puts, paired_only)
    per_est: Dict[str, Any] = {}
    for cname in cohort_names:
        ct, _ = cohort_tickers_map[cname]
        c_res = results[results["ticker"].isin(ct)] if (len(results) and ct) else results.iloc[0:0]
        per_est[cname] = {
            "overall": {k: estimator_metrics_key(c_res, k) for k in VOL_KEYS},
            "calls": {k: estimator_metrics_key(c_res[c_res["option_type"] == "call"] if len(c_res) else c_res, k) for k in VOL_KEYS},
            "puts": {k: estimator_metrics_key(c_res[c_res["option_type"] == "put"] if len(c_res) else c_res, k) for k in VOL_KEYS},
            "paired_only": {k: estimator_metrics_key(c_res[c_res["paired_date"].astype(bool)] if len(c_res) else c_res, k) for k in VOL_KEYS},
        }

    h1_cell = cohort_cells[("combined_15", PRIMARY_SCORE)]
    lo, hi = h1_cell["ci95_low"], h1_cell["ci95_high"]
    mean_h1 = h1_cell["mean_eq_wt_bps"]
    ci_excl = lo is not None and hi is not None and (lo > 0 or hi < 0)
    h1_decision = {
        "point_estimate_direction": (
            "favors_ewma_094" if (mean_h1 is not None and mean_h1 < 0)
            else ("favors_60d" if (mean_h1 is not None and mean_h1 > 0) else "indeterminate")
        ),
        "ci_excludes_zero": bool(ci_excl),
        "economic_magnitude_bps": mean_h1,
        "reference_mae_60d_bps": h1_cell["mae_b_bps"],
        "reference_mae_ewma094_bps": h1_cell["mae_a_bps"],
    }

    return {
        "scores": scores,
        "cohort_summary": cohort_df,
        "cohort_cells": cohort_cells,
        "s1_df": s1_df,
        "s1_json": s1_json,
        "s2_df": s2_df,
        "s2_cells": s2_cells,
        "s3_df": s3_df,
        "s4_df": s4_df,
        "ticker_summary": tsum_df,
        "coverage": cov_df,
        "per_estimator_diagnostics": per_est,
        "h1": {
            "pre_registered": True,
            "hypothesis": "H1: equal-stock-weighted mean D_ewma094_60 < 0 on combined_15",
            "result": h1_cell,
            "comparison": {
                c: cohort_cells[(c, PRIMARY_SCORE)]
                for c in cohort_names if c != "combined_15"
            },
            "decision": h1_decision,
        },
    }


def _interpretation(h1: Dict[str, Any], t1_json: Dict[str, Any]) -> str:
    r = h1["result"]
    if r["mean_eq_wt_bps"] is None:
        return "No combined_15 stock has a paired week in Track 2: H1 cannot be evaluated from this sample."
    d = h1["decision"]
    txt = (
        f"Track 2 H1 (combined_15, equal weight over {r['n_contributing_stocks']} stocks "
        f"{r['contributing_tickers']}, {r['n_paired_ticker_weeks']} paired ticker-weeks across "
        f"{r['n_calendar_weeks']} calendar weeks): mean D_ewma094_60 = {r['mean_eq_wt_bps']:+.2f} bps "
        f"(negative favors EWMA(0.94) over 60d), 95% joint week-block CI "
        f"[{_fmt(r['ci95_low'])}, {_fmt(r['ci95_high'])}] (L={r['primary_block']}), "
        f"two-sided p={_fmt(r['p_two_sided'], 3).lstrip('+')}, "
        f"directional p(mu<0)={_fmt(r['p_directional_lt_zero'], 3).lstrip('+')}. "
        f"Point estimate direction: {d['point_estimate_direction']}; CI excludes zero: {d['ci_excludes_zero']}. "
    )
    t1b = t1_json.get("track1b_equities", {}).get("combined_15_overall_ewma094_vs_60d")
    if t1b and t1b.get("mean_diff_eq_wt_pct_pts") is not None:
        txt += (
            f"Track 1B combined_15 (N={t1b['n_stock_months']} stock-months, {t1b['n_months']} months): "
            f"mean dMAE(EWMA(0.94)-60d) = {t1b['mean_diff_eq_wt_pct_pts']:+.3f} vol pts "
            f"(CI [{_fmt(t1b['ci95_low'], 3)}, {_fmt(t1b['ci95_high'], 3)}], L_month={t1b['primary_block']}). "
        )
    txt += (
        "This is a European BSM benchmark for American-style equity/ETF options fed with historical "
        "(not implied) volatility against EOD quotes of unknown timestamp; it makes no fair-value, VRP, "
        "arbitrage, or tradability claim. Secondary tests S1-S4 are unadjusted diagnostic checks; any "
        "post-hoc cut must be marked exploratory=true."
    )
    return txt


# --------------------------------------------------------------------------------------
# Orchestration & output container
# --------------------------------------------------------------------------------------
@dataclass
class M2BOutput:
    track1a_forecasts: pd.DataFrame
    track1b_forecasts: pd.DataFrame
    track1_summary: pd.DataFrame
    track1_lambda_calibration: pd.DataFrame
    results: pd.DataFrame
    log: pd.DataFrame
    coverage: pd.DataFrame
    ticker_summary: pd.DataFrame
    cohort_summary: pd.DataFrame
    regime_cooldown_summary: pd.DataFrame
    bucket_summary: pd.DataFrame
    lambda_grid_summary: pd.DataFrame
    leave_one_out: pd.DataFrame
    scores: pd.DataFrame
    summary: Dict[str, Any]
    s2_cells: List[Dict[str, Any]] = field(default_factory=list)


def run_study(
    inputs: M1CInputs,
    bridge: Any,
    source: str,
    spy_track1_market: Optional[MarketData] = None,
    tickers: Optional[Sequence[str]] = None,
    resamples: int = BOOT_RESAMPLES,
    schedule: Optional[List[Dict[str, Any]]] = None,
    m1a_results_csv: Optional[Path | str] = None,
    m1b_results_csv: Optional[Path | str] = None,
    m1c_results_csv: Optional[Path | str] = None,
    m1d_results_csv: Optional[Path | str] = None,
) -> M2BOutput:
    """Run Track 1 + Track 2 end to end with exact price memoization and baseline regression guards."""
    tickers = list(tickers) if tickers else list(inputs.tickers)
    stocks = [t for t in tickers if t != dd.REFERENCE]
    schedule = schedule if schedule is not None else ms.weekly_schedule()
    weeks = [r["week_wednesday"].isoformat() for r in schedule]

    # --- Track 1 + strictly pre-2024 lambda_pre calibration
    t1 = run_track1(
        spy_market=spy_track1_market if dd.REFERENCE in tickers else None,
        inputs=inputs,
        stocks=stocks,
        source=source,
        resamples=resamples,
        m1a_results_csv=m1a_results_csv,
    )
    lam_spy = t1["lambda_spy"]
    lam_eq = t1["lambda_eq"]

    # --- Track 2 pricing (memoized wrapper over C++17 bsm_pricer_cli / stub)
    memo_bridge = MemoizingPricerBridge(bridge)
    runs: Dict[str, st.TickerRun] = {}
    for t in tickers:
        ti = inputs.tickers.get(t) or TickerInputs(t, dd.GROUP_OF[t], notes=["ticker_not_loaded"])
        inputs.tickers.setdefault(t, ti)
        runs[t] = run_ticker_m2b(
            ti, inputs.treasury, memo_bridge, source,
            lam_pre=lam_spy if t == dd.REFERENCE else lam_eq,
            schedule=schedule,
        )

    # --- Track 2 Regression guards (fail loudly via RegressionError)
    spy_check: Dict[str, Any] = {"status": "not_run", "reason": "SPY not in --tickers or SPY inputs missing", "checks": []}
    if dd.REFERENCE in runs:
        spy_ti = inputs.tickers[dd.REFERENCE]
        if spy_ti.options is not None and spy_ti.raw_bars is not None and spy_ti.adj_bars is not None:
            # Pass uncached inner bridge to ensure memoization can never mask a regression
            spy_check = st.spy_regression_check(
                spy_ti, inputs.treasury, bridge, runs[dd.REFERENCE].results, source, schedule, m1b_results_csv
            )
    m1c_check = m1c_regression_check_m2b(runs, m1c_results_csv, tol=CSV_REGRESSION_TOL)
    m1d_check = m1d_regression_check_m2b(runs, m1d_results_csv, tol=M1D_REGRESSION_TOL)

    parts = [runs[t].results for t in tickers if len(runs[t].results)]
    results = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RESULT_COLUMNS)
    log = pd.concat([runs[t].log for t in tickers], ignore_index=True) if tickers else pd.DataFrame(columns=LOG_COLUMNS)

    t2 = _build_track2_analyses(runs, inputs, tickers, results, log, weeks, resamples, lam_spy, lam_eq)

    # Enrich coverage table with Track 1 eligible/excluded counts
    t1_counts: Dict[str, Tuple[int, int]] = {}
    if len(t1["track1a_table"]):
        df_a = t1["track1a_table"]
        t1_counts["SPY"] = (int(df_a["eligible"].sum()), int((~df_a["eligible"]).sum()))
    if len(t1["track1b_table"]):
        for t, g in t1["track1b_table"].groupby("ticker"):
            t1_counts[str(t)] = (int(g["eligible"].sum()), int((~g["eligible"]).sum()))
    cov_df = t2["coverage"].copy()
    cov_df["track1_eligible_months"] = [t1_counts.get(t, (0, 0))[0] for t in cov_df["ticker"]]
    cov_df["track1_excluded_months"] = [t1_counts.get(t, (0, 0))[1] for t in cov_df["ticker"]]

    reason_counts = (
        log.loc[log["exclusion_reason"] != "", "exclusion_reason"].str.split(":").str[0].value_counts().to_dict()
        if len(log) else {}
    )
    summary: Dict[str, Any] = {
        "benchmark_label": BENCHMARK_LABEL,
        "source": source,
        "provenance": {
            "source": source,
            **inputs.provenance,
            "track1_spy_provenance": spy_track1_market.provenance if spy_track1_market is not None else None,
        },
        "config": {
            "spec_path": "docs/m2b_spec.md",
            "tickers": tickers,
            "cohorts": {k: list(v) for k, v in dd.COHORTS.items()},
            "reference_ticker": dd.REFERENCE,
            "reference_excluded_from_cohorts": True,
            "vol_keys": list(VOL_KEYS),
            "ewma_primary_lambda": LAMBDA_PRIMARY,
            "ewma_sensitivity_lambdas": [LAMBDA_SHORT, LAMBDA_PRIMARY, LAMBDA_LONG],
            "lambda_tune_grid": list(LAMBDA_TUNE_GRID),
            "lambda_pre_cutoff": {
                "start": CALIB_START_DATE.isoformat(),
                "target_end_max": CALIB_CUTOFF_END.isoformat(),
                "tie_tol_pct_pts": CALIB_TIE_TOL,
                "tie_break": "smallest |lambda - 0.94|, then smaller lambda",
            },
            "schedule": f"every Wednesday {ms.SCHEDULE_START}..{ms.SCHEDULE_END}; holiday/13:00 ET early close -> preceding full session",
            "dte_window_days": [ms.DTE_MIN, ms.DTE_MAX],
            "dte_target": ms.DTE_TARGET,
            "min_mid": ms.MIN_MID,
            "max_relative_spread": ms.MAX_REL_SPREAD,
            "tie_tolerance_bps": TIE_EPS_BPS,
            "regime_definition": "cooldown iff vol_20d < vol_60d; rising_or_flat iff vol_20d >= vol_60d (distinct from M1C panel.rising)",
            "bootstrap_track1": {
                "type": "circular moving-block over months (joint across stocks in Track 1B)",
                "resamples": resamples, "seed": BOOT_SEED,
                "primary_block_months": TRACK1_PRIMARY_BLOCK_MONTHS,
                "sensitivity_blocks_months": list(TRACK1_SENSITIVITY_BLOCKS_MONTHS),
            },
            "bootstrap_track2": {
                "type": "joint calendar-week circular moving-block on 96-week master grid",
                "resamples": resamples, "seed": BOOT_SEED,
                "primary_block_weeks": TRACK2_PRIMARY_BLOCK,
                "sensitivity_blocks_weeks": list(TRACK2_SENSITIVITY_BLOCKS),
                "grid_weeks": len(weeks),
            },
            "memoization": {
                "enabled": True,
                "key": "(option_type, spot, strike, T_years, rate_r, div_yield_q, vol)",
                "uncached_pricer_calls": memo_bridge.calls,
                "cache_hits": memo_bridge.hits,
            },
            "quote_timestamps": "unknown in the EOD archive (last_quote_time='unknown', quote_age_seconds=None)",
        },
        "lambda_pre": {
            "SPY": lam_spy,
            "equities": lam_eq,
            "calibration_tickers_SPY": t1["meta_spy"]["calibration_tickers"],
            "calibration_tickers_equities": t1["meta_eq"]["calibration_tickers"],
            "horizon_notes": {str(lam): ewma_effective_horizon(lam) for lam in LAMBDA_TUNE_GRID},
        },
        "regression": {
            "track1a_spy": t1["regression_track1a"],
            "m1b_spy": spy_check,
            "m1c_original_9_and_spy": m1c_check,
            "m1d_combined_15_and_spy": m1d_check,
        },
        "track1": t1["summary_json"],
        "counts": {
            "n_contract_rows": int(len(results)),
            "n_paired_ticker_weeks_all": int(len(t2["scores"])),
            "exclusion_reasons": reason_counts,
            "stocks_without_track2_data": [t for t in stocks if runs[t].results.empty],
        },
        "h1_primary": t2["h1"],
        "s1_cooldown_vs_rising_or_flat": t2["s1_json"],
        "per_estimator_diagnostics": t2["per_estimator_diagnostics"],
        "ticker_summary": _clean_json(t2["ticker_summary"].to_dict(orient="records")),
    }
    summary["interpretation"] = _interpretation(t2["h1"], t1["summary_json"])

    return M2BOutput(
        track1a_forecasts=t1["track1a_table"],
        track1b_forecasts=t1["track1b_table"],
        track1_summary=t1["summary_table"],
        track1_lambda_calibration=t1["calib_table"],
        results=results,
        log=log,
        coverage=cov_df,
        ticker_summary=t2["ticker_summary"],
        cohort_summary=t2["cohort_summary"],
        regime_cooldown_summary=t2["s1_df"],
        bucket_summary=t2["s2_df"],
        lambda_grid_summary=t2["s3_df"],
        leave_one_out=t2["s4_df"],
        scores=t2["scores"],
        summary=summary,
        s2_cells=t2["s2_cells"],
    )


# --------------------------------------------------------------------------------------
# Charts (null-safe via _opt_float; handles empty subsets & bootstrap_resamples=1)
# --------------------------------------------------------------------------------------
def _tag(source: str) -> str:
    return "OFFLINE FIXTURE (synthetic, not market data)" if source == "offline_fixture" else f"cached market data ({source})"


def _bar_ci(
    ax: Any,
    x: float,
    y: Any,
    lo: Any,
    hi: Any,
    width: float,
    color: str,
    label: Optional[str] = None,
) -> None:
    yv = _opt_float(y)
    if yv is None:
        ax.annotate("n/a", (x, 0), ha="center", va="bottom", fontsize=7, color="gray")
        return
    ax.bar(x, yv, width, color=color, label=label, alpha=0.85)
    lov, hiv = _opt_float(lo), _opt_float(hi)
    if lov is not None and hiv is not None:
        ax.errorbar(x, yv, yerr=[[max(yv - lov, 0.0)], [max(hiv - yv, 0.0)]], color="k", capsize=2.5, lw=1.0)


def _legend(ax: Any) -> None:
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=7)


def write_charts(out: M2BOutput, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    tag = _tag(out.summary["source"])

    # --- Chart 1: Track 1 vol comparison (SPY time series + combined_15 dMAE by year/regime + lambda calibration)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    ax = axes[0]
    elig_a = out.track1a_forecasts[out.track1a_forecasts["eligible"]] if len(out.track1a_forecasts) else pd.DataFrame()
    if len(elig_a):
        xd = pd.to_datetime(elig_a["forecast_date"])
        for col, lbl, kw in (
            ("sigma_hat_20d", "20d", {"lw": 1.0, "alpha": 0.75}),
            ("sigma_hat_60d", "60d", {"lw": 1.1, "ls": "--"}),
            ("sigma_hat_ewma_094", "EWMA(0.94)", {"lw": 1.5, "color": "tab:red"}),
            ("sigma_real_20d", "Realised 20d", {"lw": 1.4, "color": "black"}),
        ):
            vals = [_opt_float(v) for v in elig_a[col]]
            ax.plot(xd, [v * 100.0 if v is not None else np.nan for v in vals], label=lbl, **kw)
        ax.set_ylabel("Annualised volatility (%)")
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        _legend(ax)
    else:
        ax.text(0.5, 0.5, "No eligible Track 1A SPY rows", ha="center", transform=ax.transAxes, fontsize=8)
    ax.set_title("Track 1A: SPY month-end vols")
    ax.grid(alpha=0.25)

    ax = axes[1]
    t1s = out.track1_summary
    sub_b = t1s[(t1s["track"] == "track1b") & (t1s["cohort"] == "combined_15") & (t1s["level"] == "cohort")
                & (t1s["comparison"] == "ewma_094_minus_60d")] if len(t1s) else pd.DataFrame()
    cats = [
        ("overall", "overall_2022_2025", "all"),
        ("OOS\n24-25", "oos_2024_2025", "all"),
        ("2022", "year_2022", "all"),
        ("2023", "year_2023", "all"),
        ("2024", "year_2024", "all"),
        ("2025", "year_2025", "all"),
        ("cool", "overall_2022_2025", "cooldown"),
        ("rise/flat", "overall_2022_2025", "rising_or_flat"),
    ]
    if len(sub_b):
        for i, (lbl, per, reg) in enumerate(cats):
            row = sub_b[(sub_b["period"] == per) & (sub_b["regime"] == reg)]
            if len(row):
                rr = row.iloc[0]
                _bar_ci(ax, i, rr["mean_diff_eq_wt_pct_pts"], rr["ci95_low"], rr["ci95_high"], 0.65,
                        "tab:blue" if reg == "all" else ("tab:green" if reg == "cooldown" else "tab:orange"))
            else:
                _bar_ci(ax, i, None, None, None, 0.65, "gray")
        ax.axhline(0, color="k", lw=0.9)
        ax.set_xticks(range(len(cats)), [c[0] for c in cats], fontsize=7)
        ax.set_ylabel("dMAE = EWMA(0.94) - 60d (vol pts; neg = EWMA better)")
    else:
        ax.text(0.5, 0.5, "No Track 1B combined_15 rows", ha="center", transform=ax.transAxes, fontsize=8)
    ax.set_title("Track 1B: combined_15 dMAE (95% CI, L_mo=3)")
    ax.grid(alpha=0.25, axis="y")

    ax = axes[2]
    cal = out.track1_lambda_calibration
    if len(cal):
        for scope, colr in (("SPY", "tab:blue"), ("combined_15", "tab:red")):
            g = cal[cal["scope"] == scope].sort_values("lambda")
            if len(g):
                xs = [_opt_float(v) for v in g["lambda"]]
                ys = [_opt_float(v) for v in g["mae_eq_wt_pct_pts"]]
                ax.plot(xs, ys, marker="o", color=colr, label=scope)
                sel = g[g["is_selected"].astype(bool)]
                if len(sel):
                    sx, sy = _opt_float(sel["lambda"].iloc[0]), _opt_float(sel["mae_eq_wt_pct_pts"].iloc[0])
                    if sx is not None and sy is not None:
                        ax.scatter([sx], [sy], s=90, color=colr, marker="*", zorder=5, label=f"{scope} best={sx:.2f}")
        ax.set_xlabel("lambda (strictly pre-2024: target <= 2023-12-31)")
        ax.set_ylabel("Pre-study MAE (vol pts)")
        _legend(ax)
    else:
        ax.text(0.5, 0.5, "No calibration data", ha="center", transform=ax.transAxes, fontsize=8)
    ax.set_title("Pre-2024 lambda calibration curve")
    ax.grid(alpha=0.25)
    fig.suptitle(f"M2B Track 1 Realised Volatility Comparison  [{tag}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / "m2b_track1_vol_comparison.png", dpi=130)
    plt.close(fig)

    # --- Chart 2: Track 2 H1 cohort comparison + per-stock cooldown vs rising_or_flat contrast
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    ax = axes[0]
    csum = out.cohort_summary
    cnames = [c for c in ("combined_15", "original_9", "additional_6", "SPY")
              if len(csum) and (csum["cohort"] == c).any()]
    score_plot = [("D_ewma094_60", "EWMA(0.94) vs 60d", "tab:red"),
                  ("D_ewma094_20", "EWMA(0.94) vs 20d", "tab:blue"),
                  ("D_bps", "20d vs 60d (anchor)", "tab:gray")]
    w = 0.25
    for si, (sname, slbl, colr) in enumerate(score_plot):
        for ci, cname in enumerate(cnames):
            row = csum[(csum["cohort"] == cname) & (csum["score"] == sname)]
            if len(row):
                rr = row.iloc[0]
                _bar_ci(ax, ci + (si - 1) * w, rr["mean_eq_wt_bps"], rr["ci95_low"], rr["ci95_high"], w, colr)
            else:
                _bar_ci(ax, ci + (si - 1) * w, None, None, None, w, colr)
    ax.axhline(0, color="k", lw=0.9)
    if cnames:
        ax.set_xticks(range(len(cnames)), cnames, fontsize=8)
    ax.legend(handles=[Patch(color=c, label=lbl) for _, lbl, c in score_plot]
              + [Line2D([0], [0], color="k", lw=0.9, label="zero")], fontsize=7)
    ax.set_ylabel("equal-stock-weight mean score (bps; neg = first better)")
    ax.set_title("Track 2 H1 & cohort comparison (95% joint week-block CI, L=6)")
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    tsum = out.ticker_summary
    if len(tsum):
        eq_ts = tsum[tsum["in_equity_cohorts"].astype(bool)].reset_index(drop=True)
        if len(eq_ts):
            x = np.arange(len(eq_ts))
            for i, r in eq_ts.iterrows():
                cv = _opt_float(r["cooldown_mean_D_ewma094_60_bps"])
                rv = _opt_float(r["rising_or_flat_mean_D_ewma094_60_bps"])
                if cv is None and rv is None:
                    ax.annotate("n/a", (i, 0), ha="center", va="bottom", fontsize=7, color="gray")
                else:
                    _bar_ci(ax, i - 0.19, cv, None, None, 0.36, "tab:green")
                    _bar_ci(ax, i + 0.19, rv, None, None, 0.36, "tab:orange")
            ax.axhline(0, color="k", lw=0.9)
            ax.set_xticks(x, list(eq_ts["ticker"]), rotation=45, fontsize=8)
            ax.legend(handles=[Patch(color="tab:green", label="cooldown (vol20 < vol60)"),
                               Patch(color="tab:orange", label="rising_or_flat (vol20 >= vol60)")], fontsize=7)
        else:
            ax.text(0.5, 0.5, "No non-reference equities in --tickers", ha="center", transform=ax.transAxes, fontsize=8)
    else:
        ax.text(0.5, 0.5, "No ticker summary rows", ha="center", transform=ax.transAxes, fontsize=8)
    ax.set_ylabel("mean D_ewma094_60 (bps; neg = EWMA(0.94) better)")
    ax.set_title("S1 per-stock: cooldown vs rising_or_flat (SPY excluded)")
    ax.grid(alpha=0.25, axis="y")
    fig.suptitle(f"{BENCHMARK_LABEL}  [{tag}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / "m2b_track2_primary_and_cooldown.png", dpi=130)
    plt.close(fig)

    # --- Chart 3: S2 4-bucket means with CIs/! flags + S3 lambda shape-vs-horizon comparison
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    ax = axes[0]
    b_colors = {"additional_6": "tab:red", "original_9": "tab:blue", "combined_15": "tab:gray"}
    w = 0.26
    for ci, c in enumerate(S2_COHORT_ORDER):
        for bi, b in enumerate(m1d.BUCKET_NAMES):
            cell = next((x for x in out.s2_cells if x["cohort"] == c and x["bucket"] == b and x["score"] == PRIMARY_SCORE), None)
            if cell is None:
                _bar_ci(ax, bi + (ci - 1) * w, None, None, None, w, b_colors[c])
                continue
            _bar_ci(ax, bi + (ci - 1) * w, cell["mean_eq_wt_bps"], cell["ci95_low"], cell["ci95_high"], w, b_colors[c])
            if cell["flags"] and _opt_float(cell["mean_eq_wt_bps"]) is not None:
                hi_y = _opt_float(cell["ci95_high"])
                top_y = hi_y if hi_y is not None else max(_opt_float(cell["mean_eq_wt_bps"]) or 0.0, 0.0)
                ax.annotate("!", (bi + (ci - 1) * w, top_y), ha="center", va="bottom", fontsize=8, color="darkorange")
    ax.axhline(0, color="k", lw=0.9)
    ax.set_xticks(range(len(m1d.BUCKET_NAMES)), ["<20%", "20-40%", "40-60%", ">=60%"])
    ax.set_xlabel("trailing 120d volatility bucket (causal)")
    ax.set_ylabel("equal-stock-weight mean D_ewma094_60 (bps)")
    ax.legend(handles=[Patch(color=b_colors[c], label=c) for c in S2_COHORT_ORDER]
              + [Line2D([0], [0], color="k", lw=0.9, label="zero")], fontsize=7)
    ax.set_title("S2: D_ewma094_60 by vol_120d bucket (! = sparsity flag)")
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    s3 = out.lambda_grid_summary
    s3_sub = s3[(s3["cohort"] == "combined_15") & (s3["regime"] == "all")] if len(s3) else pd.DataFrame()
    if len(s3_sub) == 0 and len(s3):
        # Fallback to SPY when --tickers SPY
        s3_sub = s3[(s3["cohort"] == "SPY") & (s3["regime"] == "all")]
    orth_items = [
        ("ewma_090\nvs 60d", "D_ewma_090_60", "tab:blue"),
        ("ewma_094\nvs 60d", "D_ewma094_60", "tab:red"),
        ("ewma_097\nvs 60d", "D_ewma_097_60", "tab:purple"),
        ("ewma_pre\nvs 60d", "D_ewma_pre_60", "tab:brown"),
        ("dem(0.94)\nvs 60d", "D_ewma_094_dem_60", "tab:cyan"),
        ("ewma_090\nvs 20d*", "D_ewma_090_20", "tab:green"),
        ("dem\nvs 0.94*", "D_ewma_094_dem_vs_094", "tab:olive"),
        ("pre\nvs 0.94*", "D_ewma_pre_vs_094", "tab:orange"),
    ]
    if len(s3_sub):
        for i, (lbl, sname, colr) in enumerate(orth_items):
            row = s3_sub[s3_sub["score"] == sname]
            if len(row):
                rr = row.iloc[0]
                _bar_ci(ax, i, rr["mean_eq_wt_bps"], rr["ci95_low"], rr["ci95_high"], 0.65, colr)
            else:
                _bar_ci(ax, i, None, None, None, 0.65, colr)
        ax.axhline(0, color="k", lw=0.9)
        ax.set_xticks(range(len(orth_items)), [x[0] for x in orth_items], fontsize=7)
        cohort_shown = str(s3_sub["cohort"].iloc[0])
        ax.set_title(f"S3: lambda horizon vs shape & centering ({cohort_shown}; *orthogonal)")
    else:
        ax.text(0.5, 0.5, "No S3 rows", ha="center", transform=ax.transAxes, fontsize=8)
        ax.set_title("S3: lambda horizon vs shape")
    ax.set_ylabel("equal-stock-weight mean score (bps; neg = first better)")
    ax.grid(alpha=0.25, axis="y")
    fig.suptitle(f"{BENCHMARK_LABEL}  [{tag}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / "m2b_track2_buckets_and_lambda.png", dpi=130)
    plt.close(fig)

    # --- Chart 4: S4 leave-one-stock-out (null-safe via _opt_float)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    for ax, sname in zip(axes, S4_SCORES):
        g_all = out.leave_one_out[out.leave_one_out["score"] == sname] if len(out.leave_one_out) else pd.DataFrame()
        labels: List[str] = []
        if len(g_all):
            for c in COHORT_ORDER:
                gc = g_all[g_all["cohort"] == c].reset_index(drop=True)
                if not len(gc):
                    continue
                for _, r in gc.iterrows():
                    pos = len(labels)
                    om = str(r["omitted_ticker"])
                    colr = "tab:purple" if om == "none" else b_colors.get(c, "tab:gray")
                    _bar_ci(ax, pos, _opt_float(r["estimate_bps"]), _opt_float(r["ci95_low"]),
                            _opt_float(r["ci95_high"]), 0.72, colr)
                    labels.append(f"{c[:4]}:" + ("all" if om == "none" else f"-{om}"))
                labels.append("")
            ax.axhline(0, color="k", lw=0.9, label="zero")
            ax.set_xticks(range(len(labels)), labels, rotation=60, fontsize=6.5)
            _legend(ax)
        else:
            ax.text(0.5, 0.5, "No cohort has >= 2 contributing stocks", ha="center", transform=ax.transAxes, fontsize=8)
        ax.set_ylabel(f"{sname} (bps)")
        ax.set_title(f"S4 leave-one-stock-out: {sname} (95% CI, L=6)")
        ax.grid(alpha=0.25, axis="y")
    fig.suptitle(f"{BENCHMARK_LABEL}  [{tag}]  SPY excluded", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / "m2b_leave_one_out.png", dpi=130)
    plt.close(fig)


def write_outputs(out: M2BOutput, output_dir: Path | str) -> Path:
    """Write all 13 CSVs, finite ``summary_metrics.json`` (``allow_nan=False``), and 4 PNG charts."""
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    out.track1a_forecasts.to_csv(p / "m2b_track1_spy_forecasts.csv", index=False)
    out.track1b_forecasts.to_csv(p / "m2b_track1_equities_forecasts.csv", index=False)
    out.track1_summary.to_csv(p / "m2b_track1_summary.csv", index=False)
    out.track1_lambda_calibration.to_csv(p / "m2b_track1_lambda_calibration.csv", index=False)
    out.results.to_csv(p / "m2b_contract_results.csv", index=False)
    out.log.to_csv(p / "m2b_schedule_log.csv", index=False)
    out.coverage.to_csv(p / "m2b_coverage_table.csv", index=False)
    out.ticker_summary.to_csv(p / "m2b_ticker_summary.csv", index=False)
    out.cohort_summary.to_csv(p / "m2b_cohort_summary.csv", index=False)
    out.regime_cooldown_summary.to_csv(p / "m2b_regime_cooldown_summary.csv", index=False)
    out.bucket_summary.to_csv(p / "m2b_bucket_summary.csv", index=False)
    out.lambda_grid_summary.to_csv(p / "m2b_lambda_grid_summary.csv", index=False)
    out.leave_one_out.to_csv(p / "m2b_leave_one_out.csv", index=False)
    (p / "summary_metrics.json").write_text(
        json.dumps(_clean_json(out.summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    write_charts(out, p)
    return p


# --------------------------------------------------------------------------------------
# Cache loader for Track 1A SPY (prefers M1A 2026-02-28 file when present)
# --------------------------------------------------------------------------------------
def load_spy_track1_from_cache(data_dir: Path | str) -> Optional[MarketData]:
    """Load the cached M1A SPY ``adjustment=all`` series (preferring ``*2026-02-28*`` for 48/48 months)."""
    d = Path(data_dir)
    if not d.is_dir():
        return None
    m1a_cands = sorted(d.glob("SPY_1Day_*_adj-all_*2026-02-28*.json"))
    if m1a_cands:
        sip = [c for c in m1a_cands if "_sip_" in c.name]
        p = (sip or m1a_cands)[-1]
    else:
        try:
            p = md.pick_cached_bars(d, "all")
        except md.DataError:
            return None
    df, meta = md.load_bars_json(p)
    prov = {
        "source": "m1a_cache",
        "file": str(p),
        "sha256": _sha256(p),
        "feed": meta.get("feed"),
        "adjustment": meta.get("adjustment"),
        "start": meta.get("start"),
        "end": meta.get("end"),
        "session_count": int(len(df)),
        "min_date": df["session_date"].min().isoformat() if len(df) else None,
        "max_date": df["session_date"].max().isoformat() if len(df) else None,
    }
    return MarketData(bars=df, provenance=prov)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="M2B: causal EWMA historical volatility vs rolling 20d/60d baselines (Track 1 + Track 2)."
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--use-cache", action="store_true", help="read cached inputs under --data-dir (default mode)")
    mode.add_argument("--offline-fixture", action="store_true", help="use committed synthetic M2B fixture (no network)")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--options-dir", help="directory holding <TICKER>_options_*.parquet|csv overriding cache subdirs")
    ap.add_argument("--output-dir", help="default outputs/m2b (outputs/m2b_offline for --offline-fixture)")
    ap.add_argument("--tickers", help="comma-separated subset of the 15 equities + SPY (default: all 16)")
    ap.add_argument("--pricer-bin", help="path to bsm_pricer_cli (else QTLAB_PRICER_BIN / build\\Release)")
    ap.add_argument("--bootstrap-resamples", type=int, default=BOOT_RESAMPLES)
    ap.add_argument("--m1a-results", default="outputs/m1/spy_vol_forecasts.csv",
                    help="M1A SPY Track 1 CSV reference ('none' to skip)")
    ap.add_argument("--m1b-results", default="outputs/m1b/spy_m1b_contract_results.csv",
                    help="M1B SPY Track 2 CSV reference ('none' to skip)")
    ap.add_argument("--m1c-results", default="outputs/m1c/m1c_contract_results.csv",
                    help="M1C original_9 + SPY CSV reference ('none' to skip)")
    ap.add_argument("--m1d-results", default="outputs/m1d/m1d_contract_results.csv",
                    help="M1D combined_15 + SPY CSV reference ('none' to skip)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    tickers = dd.parse_tickers(args.tickers)
    bridge = PricerBridge(args.pricer_bin)
    sched_dates = [r["scheduled_date"] for r in ms.weekly_schedule() if r["scheduled_date"] is not None]
    if args.offline_fixture:
        from .m2b_fixture import load_offline_inputs

        inputs, spy_t1 = load_offline_inputs(tickers)
        source = "offline_fixture"
    else:
        inputs = dd.load_inputs(args.data_dir, tickers, sched_dates, args.options_dir)
        spy_t1 = load_spy_track1_from_cache(args.data_dir) if dd.REFERENCE in tickers else None
        source = "m2b_cache"
    out_dir = Path(args.output_dir) if args.output_dir else Path("outputs/m2b_offline" if args.offline_fixture else "outputs/m2b")
    skip = args.offline_fixture

    def _csv(v: Optional[str]) -> Optional[str]:
        return None if (skip or v is None or str(v).lower() == "none") else v

    out = run_study(
        inputs,
        bridge,
        source,
        spy_track1_market=spy_t1,
        tickers=tickers,
        resamples=args.bootstrap_resamples,
        m1a_results_csv=_csv(args.m1a_results),
        m1b_results_csv=_csv(args.m1b_results),
        m1c_results_csv=_csv(args.m1c_results),
        m1d_results_csv=_csv(args.m1d_results),
    )
    write_outputs(out, out_dir)
    s = out.summary
    print(f"M2B EWMA Volatility Study | {BENCHMARK_LABEL} | source={source}")
    print(
        f"lambda_pre: SPY={s['lambda_pre']['SPY']} equities={s['lambda_pre']['equities']} "
        f"(calib_tickers={s['lambda_pre']['calibration_tickers_equities']})"
    )
    print(
        "regressions: "
        f"T1A_SPY={s['regression']['track1a_spy']['status']} | "
        f"M1B_SPY={s['regression']['m1b_spy']['status']} | "
        f"M1C={s['regression']['m1c_original_9_and_spy']['status']} | "
        f"M1D={s['regression']['m1d_combined_15_and_spy']['status']}"
    )
    h1r = s["h1_primary"]["result"]
    print(
        f"H1 (combined_15 D_ewma094_60): n_stocks={h1r['n_contributing_stocks']} "
        f"weeks={h1r['n_paired_ticker_weeks']} mean={_fmt(h1r['mean_eq_wt_bps'])} bps "
        f"CI=[{_fmt(h1r['ci95_low'])},{_fmt(h1r['ci95_high'])}] p2={h1r['p_two_sided']}"
    )
    print(f"Interpretation: {s['interpretation']}")
    print(f"Outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
