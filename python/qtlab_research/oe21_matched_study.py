"""OE-21: Matched 2x2 Exercise x Volatility Experiment (Exploratory Reanalysis).

Implements the frozen pre-analysis specification in ``docs/oe21_spec.md`` (task ``OE-21`` / ``OE-21-BLD``).
Crosses European BSM vs. American CRR (``N = 500``) exercise against trailing volatility input
``sigma in {RV60, EWMA(0.97)}`` (plus ``EWMA(0.94)`` anchor) on the exact joined M2A/M2B option leg universe
(2,269 legs; 1,047 paired ticker-weeks primary; 175 single-leg sensitivity; MSTR visible as ``no_data``).

EXPLORATORY GUARDRAIL:
    Every result on the 2024-2025 sample carries ``exploratory = True`` (same-sample reuse after M1B-M1D, M2A, M2B).
    Only two-sided centred-bootstrap p-values are reported (no directional hypotheses, no confirmatory decisions,
    zero promotion of ``lambda = 0.97`` or American pricing). Confirmation is reserved for the sealed prospective
    protocol in ``docs/oe21_spec.md`` §8 (status: ``pending_data``).

CAUSALITY RULE (docs/m2b_spec.md §2.1 line 51):
    Trailing volatilities (``vol_60d``, ``vol_ewma_097``, ``vol_ewma_094``) on pricing date ``d`` use
    ``adjustment=all`` closes strictly through ``previous_expected(d)`` (``d^-``) — never ``d``'s close.
    Raw close ``S_d`` is used only as ``spot``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import warnings
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import m1b_data as md
from . import m1b_quotes_study as ms
from . import m1c_data as cd
from . import m1c_stocks_study as st
from . import m1d_data as dd
from . import m1d_extreme_vol_study as m1d
from . import m2a_fixture as m2afx
from . import m2a_vrp_study as m2a
from . import m2b_ewma_study as m2b
from . import oe21_fixture as oe21fx
from .pricer_bridge import BatchPricerBridge, PricerError, american_price_request, european_price_request

# --------------------------------------------------------------------------------------
# Frozen specification constants (docs/oe21_spec.md)
# --------------------------------------------------------------------------------------
RegressionError = st.RegressionError


class JoinError(ValueError):
    """Strict 6-part join, input-identity, or reconciliation failure (aborts loudly)."""


class CausalityError(AssertionError):
    """Future-data mutation invariance or power check failed."""


SPEC_REF = "docs/oe21_spec.md"
BENCHMARK_LABEL = (
    "OE-21 Matched 2x2 Exercise (European BSM vs American CRR N=500) x Volatility (RV60 vs EWMA 0.97) "
    "[EXPLORATORY REANALYSIS]"
)

JOIN_KEYS: Tuple[str, ...] = ("ticker", "week_wednesday", "date", "option_type", "strike", "expiry")
IDENTITY_COLS: Tuple[str, ...] = ("spot", "T_years", "rate_r", "div_yield_q", "vol_60d", "bid", "ask", "mid")
M2A_REQUIRED_COLS: Tuple[str, ...] = JOIN_KEYS + IDENTITY_COLS + (
    "paired_date", "euro_bsm_60", "amer_60", "vol_120d", "vol_bucket", "dividend_class", "delta_abs_err_bps",
)
M2B_REQUIRED_COLS: Tuple[str, ...] = JOIN_KEYS + IDENTITY_COLS + (
    "paired_date", "model_60d", "vol_20d", "model_20d", "D_bps",
    "vol_ewma_097", "model_ewma_097", "D_ewma_097_60",
    "vol_ewma_094", "model_ewma_094", "D_ewma094_60",
    "regime_cooldown", "regime_label",
)

STEPS_PRIMARY = 500
BOOT_SEED = st.BOOT_SEED  # 20260301
BOOT_RESAMPLES = st.BOOT_RESAMPLES  # 10_000
PRIMARY_BLOCK = st.PRIMARY_BLOCK  # 6
SENSITIVITY_BLOCKS: Tuple[int, ...] = tuple(sorted(st.SENSITIVITY_BLOCKS))  # (2, 4, 6, 8, 12)
ALPHA = 0.05
VOL_REG_TOL = 1e-12
IDENTITY_TOL = 1e-12
ANCHOR_TOL = 1e-12
ANCHOR_CI_DISPLAY_TOL = 0.015

COHORT_ORDER: Tuple[str, ...] = ("combined_15", "original_9", "additional_6", "SPY")
COHORT_TICKERS: Dict[str, List[str]] = {
    "combined_15": list(dd.COMBINED_15),
    "original_9": list(dd.ORIGINAL_9),
    "additional_6": list(dd.ADDITIONAL_6),
    "SPY": [dd.REFERENCE],
}
DIVIDEND_CLASSES: Tuple[str, ...] = m2a.DIVIDEND_CLASSES
OPTION_TYPES: Tuple[str, ...] = ("both", "call", "put")
REGIMES: Tuple[str, ...] = ("cooldown", "rising_or_flat")

ARMS: Tuple[str, ...] = ("E60", "A60", "E97", "A97", "E94", "A94")
PRIMARY_ARMS: Tuple[str, ...] = ("E60", "A60", "E97", "A97")
PRIMARY_ESTIMANDS: Tuple[str, ...] = ("X60", "X97", "V_E", "V_A", "INT", "BEST")
ANCHOR_ESTIMANDS: Tuple[str, ...] = ("X94", "V_E_94", "V_A_94", "INT_94", "BEST_94")
ALL_ESTIMANDS: Tuple[str, ...] = PRIMARY_ESTIMANDS + ANCHOR_ESTIMANDS
HOLM_FAMILY: Tuple[str, ...] = ("X60", "X97", "V_E", "V_A", "INT")

RECONCILIATION_TARGETS: Dict[str, int] = {
    "total_legs": 2269,
    "equity_legs": 2084,
    "spy_legs": 185,
    "total_ticker_weeks": 1222,
    "paired_ticker_weeks": 1047,
    "paired_equity_weeks": 955,
    "paired_spy_weeks": 92,
    "single_leg_ticker_weeks": 175,
    "single_leg_equity_weeks": 174,
    "single_leg_spy_weeks": 1,
    "paired_legs": 2094,
    "paired_date_disagreements": 0,
}

# Exact §7 frozen anchors (verified on M2A c08d53c & M2B a51d3e8)
FROZEN_ANCHORS: Dict[str, Dict[str, Any]] = {
    "m2a_h1": {
        "label": "M2A H1 (X60 on all 2,084 combined_15 legs, equal-stock, L=6)",
        "estimate_bps": 0.06492896735162254,
        "display_bps": 0.065,
        "display_decimals": 3,
        "ci95_low": -0.11331463292195135,
        "ci95_high": 0.2420732000784455,
        "display_ci": (-0.113, 0.242),
    },
    "m2b_s3_097": {
        "label": "M2B S3 long shape (V_E on 955 paired equity weeks, equal-stock, L=6)",
        "estimate_bps": -7.246964530920648,
        "display_bps": -7.25,
        "display_decimals": 2,
        "ci95_low": -14.573516127282968,
        "ci95_high": -0.9575993347917103,
        "display_ci": (-14.57, -0.96),
    },
    "m2b_h1_094": {
        "label": "M2B H1 (V_E_94 on 955 paired equity weeks, equal-stock, L=6)",
        "estimate_bps": -0.15305920908621115,
        "display_bps": -0.15,
        "display_decimals": 2,
        "ci95_low": -14.211765829145557,
        "ci95_high": 11.617843928189052,
        "display_ci": (-14.21, 11.62),
    },
    "m1d_d_bps": {
        "label": "M1D anchor (D_bps 20d-60d on 955 paired equity weeks, equal-stock, L=6)",
        "estimate_bps": 19.201391254639702,
        "display_bps": 19.20,
        "display_decimals": 2,
        "ci95_low": 2.167296180836899,
        "ci95_high": 34.47658311230751,
        "display_ci": (2.17, 34.48),
    },
}

# True LF UTF-8 SHA-256 of docs/oe21_spec.md §8 (lines 107-115, i.e., lines 107-114 + trailing LF).
# Supersedes the earlier PowerShell 5.1 cp1252-mojibake digest 88d9a583... recorded prior to OE-21-CORR-R1.
SEALED_PROTOCOL_S8_SHA256 = "feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88"
SEALED_PROTOCOL_S8_SUPERSEDED_CP1252_SHA256 = "88d9a583e6e91b41dfc88ab9b236d4d2ec2a291317b2bf4f25198d12f20dbc5d"
SEALED_PROSPECTIVE_PROTOCOL: Dict[str, Any] = {
    "section": "docs/oe21_spec.md#8",
    "status": "pending_data",
    "sha256": SEALED_PROTOCOL_S8_SHA256,
    "sha256_encoding": "utf-8_lf_lines_107_115",
    "superseded_cp1252_sha256": SEALED_PROTOCOL_S8_SUPERSEDED_CP1252_SHA256,
    "cache_end_date": "2025-12-31",
    "window": "first 52 schedule Wednesdays strictly after 2025-12-31 (M2B holiday/early-close rule)",
    "primary_confirmatory_estimand": "INT on combined_15 paired weeks, equal-stock, two-sided, alpha=0.05, L=6",
    "secondary_confirmatory_estimand": "V_A (pre-registered direction < 0)",
    "decision_rule": (
        "lambda=0.97 may be proposed for promotion only if V_A < 0 with 95% CI excluding 0 AND INT's 95% CI "
        "includes 0 or is < 0; even then promotion requires separate Lead/user approval."
    ),
    "promotion_of_097_authorized": False,
}


def verify_sealed_protocol_s8(spec_path: Optional[Path | str] = None) -> str:
    """Verify LF-normalized UTF-8 SHA-256 of docs/oe21_spec.md §8 (lines 107-115) at runtime.

    Normalizes CRLF to LF so Windows checkouts do not falsely fail the seal check.
    Raises ``FileNotFoundError`` if the spec is missing and ``ValueError`` on any byte mismatch.
    """
    path = Path(spec_path) if spec_path is not None else (Path(__file__).resolve().parents[2] / "docs" / "oe21_spec.md")
    if not path.is_file():
        raise FileNotFoundError(f"OE-21 spec not found for §8 seal verification: {path}")
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    start_idx = next((i for i, ln in enumerate(lines) if ln.startswith("## 8. ")), None)
    if start_idx is None:
        raise ValueError(f"OE-21 §8 heading not found in {path}")
    end_idx = next((i for i in range(start_idx + 1, len(lines)) if ln_is_s9(lines[i])), None)
    if end_idx is None:
        raise ValueError(f"OE-21 §9 heading not found after §8 in {path}")
    # Lines 107..115 inclusive (1-based) == lines[start_idx:end_idx] joined by LF (i.e. lines 107..114 + trailing LF).
    section_text = "\n".join(lines[start_idx:end_idx])
    digest = hashlib.sha256(section_text.encode("utf-8")).hexdigest()
    if digest != SEALED_PROTOCOL_S8_SHA256:
        raise ValueError(
            f"OE-21 §8 sealed protocol SHA-256 mismatch in {path}: "
            f"expected {SEALED_PROTOCOL_S8_SHA256}, got {digest}"
        )
    return digest


def ln_is_s9(line: str) -> bool:
    return line.startswith("## 9. ")

LIMITATIONS: List[str] = [
    "Exploratory (post-hoc): the 2024-2025 sample was previously inspected by M1B-M1D, M2A, and M2B; every result "
    "carries exploratory=True and no confirmatory decision or promotion of lambda=0.97 or American pricing is made.",
    "Continuous-q American CRR (N=500) model: discrete ex-dividend timing for calls is not modelled.",
    "EOD option quote timestamps and sizes are unknown ('unknown'), not zero.",
    "EWMA(0.97) is the M2B calibrated equity decay chosen within the same research programme; fixed lambda=0.97 is "
    "applied uniformly to all tickers including SPY (never ewma_pre).",
    "Sparse cells in high-volatility buckets (e.g., AMD >=60% and COIN 40-60%) are flagged with M1D §3.4 sparsity "
    "flags and printed explicitly.",
]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _read_csv_exact(path: Path | str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.read_csv(path)


def _to_bool_scalar(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
    if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
        return bool(int(v))
    raise JoinError(f"cannot parse boolean value {v!r}")


def _to_bool_array(series: pd.Series) -> np.ndarray:
    return np.array([_to_bool_scalar(v) for v in series], dtype=bool)


def _clean_json(o: Any) -> Any:
    return m2b._clean_json(o)


def _norm_key_tuple(row: pd.Series) -> Tuple[str, str, str, str, float, str]:
    try:
        strike_f = float(row["strike"])
    except (TypeError, ValueError) as exc:
        raise JoinError(f"non-numeric strike in join key: {row['strike']!r}") from exc
    if not math.isfinite(strike_f):
        raise JoinError(f"non-finite strike in join key: {strike_f!r}")
    return (
        str(row["ticker"]).strip(),
        str(row["week_wednesday"]).strip(),
        str(row["date"]).strip(),
        str(row["option_type"]).strip(),
        strike_f,
        str(row["expiry"]).strip(),
    )


def _key_list(df: pd.DataFrame) -> List[Tuple[str, str, str, str, float, str]]:
    tickers = [str(v).strip() for v in df["ticker"]]
    wws = [str(v).strip() for v in df["week_wednesday"]]
    dates = [str(v).strip() for v in df["date"]]
    opts = [str(v).strip() for v in df["option_type"]]
    exps = [str(v).strip() for v in df["expiry"]]
    strikes: List[float] = []
    for v in df["strike"]:
        try:
            f = float(v)
        except (TypeError, ValueError) as exc:
            raise JoinError(f"non-numeric strike in join key: {v!r}") from exc
        if not math.isfinite(f):
            raise JoinError(f"non-finite strike in join key: {f!r}")
        strikes.append(f)
    return list(zip(tickers, wws, dates, opts, strikes, exps))


# --------------------------------------------------------------------------------------
# 1. Strict 6-part join, input identity, and reconciliation (docs/oe21_spec.md §2)
# --------------------------------------------------------------------------------------
def strict_join_m2a_m2b(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    enforce_reconciliation: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """Strict 1-to-1 join on ``JOIN_KEYS`` (float-exact strike), bitwise input identity, and reconciliation."""
    miss_a = [c for c in M2A_REQUIRED_COLS if c not in df_a.columns]
    miss_b = [c for c in M2B_REQUIRED_COLS if c not in df_b.columns]
    if miss_a:
        raise JoinError(f"M2A table missing required columns: {miss_a}")
    if miss_b:
        raise JoinError(f"M2B table missing required columns: {miss_b}")

    keys_a = _key_list(df_a)
    keys_b = _key_list(df_b)

    # Reject duplicates loudly
    seen_a: Dict[Tuple[Any, ...], int] = {}
    dups_a: List[Tuple[Any, ...]] = []
    for k in keys_a:
        seen_a[k] = seen_a.get(k, 0) + 1
        if seen_a[k] == 2:
            dups_a.append(k)
    if dups_a:
        raise JoinError(f"duplicate join key(s) in M2A ({len(dups_a)}): {dups_a[:5]}")

    seen_b: Dict[Tuple[Any, ...], int] = {}
    dups_b: List[Tuple[Any, ...]] = []
    for k in keys_b:
        seen_b[k] = seen_b.get(k, 0) + 1
        if seen_b[k] == 2:
            dups_b.append(k)
    if dups_b:
        raise JoinError(f"duplicate join key(s) in M2B ({len(dups_b)}): {dups_b[:5]}")

    set_a, set_b = set(keys_a), set(keys_b)
    only_a = sorted(set_a - set_b)
    only_b = sorted(set_b - set_a)
    if only_a or only_b:
        unmatched = {"only_in_m2a": [list(k) for k in only_a[:10]], "only_in_m2b": [list(k) for k in only_b[:10]],
                     "n_only_in_m2a": len(only_a), "n_only_in_m2b": len(only_b)}
        raise JoinError(f"unmatched_rows in strict 6-part join: {json.dumps(unmatched)}")

    # Deterministic alignment by sorted key tuple
    idx_a = {k: i for i, k in enumerate(keys_a)}
    idx_b = {k: i for i, k in enumerate(keys_b)}
    sorted_keys = sorted(set_a)
    order_a = [idx_a[k] for k in sorted_keys]
    order_b = [idx_b[k] for k in sorted_keys]
    a = df_a.iloc[order_a].reset_index(drop=True).copy()
    b = df_b.iloc[order_b].reset_index(drop=True).copy()

    # Exact float strike normalization
    a["strike"] = a["strike"].astype(float)
    b["strike"] = b["strike"].astype(float)

    # Bitwise input identity across all 8 input columns + euro_bsm_60 == model_60d
    max_deltas: Dict[str, float] = {}
    for col in IDENTITY_COLS:
        xa = a[col].to_numpy(dtype=float)
        xb = b[col].to_numpy(dtype=float)
        if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
            raise JoinError(f"non-finite value in identity column {col!r}")
        neq = xa != xb
        if np.any(neq):
            i0 = int(np.flatnonzero(neq)[0])
            dmax = float(np.max(np.abs(xa - xb)))
            raise JoinError(
                f"input identity mismatch in column {col!r}: n_mismatch={int(neq.sum())}, "
                f"max_abs_delta={dmax!r}, first_key={sorted_keys[i0]!r} (A={xa[i0]!r}, B={xb[i0]!r})"
            )
        max_deltas[col] = 0.0

    xe = a["euro_bsm_60"].to_numpy(dtype=float)
    xm = b["model_60d"].to_numpy(dtype=float)
    if not (np.all(np.isfinite(xe)) and np.all(np.isfinite(xm))):
        raise JoinError("non-finite value in euro_bsm_60 / model_60d")
    neq_e = xe != xm
    if np.any(neq_e):
        i0 = int(np.flatnonzero(neq_e)[0])
        dmax = float(np.max(np.abs(xe - xm)))
        raise JoinError(
            f"A.euro_bsm_60 != B.model_60d: n_mismatch={int(neq_e.sum())}, max_abs_delta={dmax!r}, "
            f"first_key={sorted_keys[i0]!r} (A={xe[i0]!r}, B={xm[i0]!r})"
        )
    max_deltas["euro_bsm_60_vs_model_60d"] = 0.0

    # paired_date exact agreement
    pa = _to_bool_array(a["paired_date"])
    pb = _to_bool_array(b["paired_date"])
    pd_disagree = int(np.sum(pa != pb))
    if pd_disagree > 0:
        i0 = int(np.flatnonzero(pa != pb)[0])
        raise JoinError(
            f"paired_date disagreement between M2A and M2B: n={pd_disagree}, "
            f"first_key={sorted_keys[i0]!r} (A={bool(pa[i0])}, B={bool(pb[i0])})"
        )

    # Assemble clean joined table
    joined = pd.DataFrame({
        "ticker": [k[0] for k in sorted_keys],
        "week_wednesday": [k[1] for k in sorted_keys],
        "date": [k[2] for k in sorted_keys],
        "option_type": [k[3] for k in sorted_keys],
        "strike": [k[4] for k in sorted_keys],
        "expiry": [k[5] for k in sorted_keys],
        "cohort": ["SPY" if k[0] == dd.REFERENCE else dd.COHORT_OF[k[0]] for k in sorted_keys],
        "sector": a["sector"].astype(str).to_numpy() if "sector" in a.columns else [dd.GROUP_OF[k[0]] for k in sorted_keys],
        "is_reference": [k[0] == dd.REFERENCE for k in sorted_keys],
        "dividend_class": [m2a.DIVIDEND_CLASS_OF[k[0]] for k in sorted_keys],
        "dte_days": a["dte_days"].to_numpy() if "dte_days" in a.columns else b["dte_days"].to_numpy(),
        "paired_date": pa,
        "ex_dividend_in_window_flag": _to_bool_array(a["ex_dividend_in_window_flag"])
        if "ex_dividend_in_window_flag" in a.columns
        else np.zeros(len(sorted_keys), dtype=bool),
        "spot": a["spot"].to_numpy(dtype=float),
        "T_years": a["T_years"].to_numpy(dtype=float),
        "rate_r": a["rate_r"].to_numpy(dtype=float),
        "div_yield_q": a["div_yield_q"].to_numpy(dtype=float),
        "bid": a["bid"].to_numpy(dtype=float),
        "ask": a["ask"].to_numpy(dtype=float),
        "mid": a["mid"].to_numpy(dtype=float),
        "vol_20d": b["vol_20d"].to_numpy(dtype=float),
        "vol_60d": a["vol_60d"].to_numpy(dtype=float),
        "vol_120d": a["vol_120d"].to_numpy(dtype=float),
        "vol_bucket": [m1d.classify_bucket(v) for v in a["vol_120d"].to_numpy(dtype=float)],
        "vol_ewma_097": b["vol_ewma_097"].to_numpy(dtype=float),
        "vol_ewma_094": b["vol_ewma_094"].to_numpy(dtype=float),
        "regime_cooldown": _to_bool_array(b["regime_cooldown"]),
        "regime_label": b["regime_label"].astype(str).to_numpy(),
        "model_20d": b["model_20d"].to_numpy(dtype=float),
        "euro_bsm_60": a["euro_bsm_60"].to_numpy(dtype=float),
        "amer_60": a["amer_60"].to_numpy(dtype=float),
        "model_ewma_097": b["model_ewma_097"].to_numpy(dtype=float),
        "model_ewma_094": b["model_ewma_094"].to_numpy(dtype=float),
        "A_delta_abs_err_bps": a["delta_abs_err_bps"].to_numpy(dtype=float),
        "B_D_bps": b["D_bps"].to_numpy(dtype=float),
        "B_D_ewma_097_60": b["D_ewma_097_60"].to_numpy(dtype=float),
        "B_D_ewma094_60": b["D_ewma094_60"].to_numpy(dtype=float),
    })

    # Verify paired_date structural consistency: paired_date==True => exactly 2 legs (call+put) per (ticker, week_wednesday)
    for (t, w), g in joined.groupby(["ticker", "week_wednesday"], sort=False):
        p_flags = set(bool(x) for x in g["paired_date"])
        if len(p_flags) != 1:
            raise JoinError(f"mixed paired_date flags within ({t}, {w})")
        is_p = next(iter(p_flags))
        if is_p and set(g["option_type"]) != {"call", "put"}:
            raise JoinError(f"paired_date=True row ({t}, {w}) does not have both call and put")
        if (not is_p) and len(g) != 1:
            raise JoinError(f"paired_date=False row ({t}, {w}) has {len(g)} legs instead of 1")

    eq = joined[~joined["is_reference"]]
    spy = joined[joined["is_reference"]]
    tw_all = joined.drop_duplicates(["ticker", "week_wednesday"])
    tw_eq = eq.drop_duplicates(["ticker", "week_wednesday"])
    tw_spy = spy.drop_duplicates(["ticker", "week_wednesday"])

    recon: Dict[str, Any] = {
        "n_rows_m2a": int(len(df_a)),
        "n_rows_m2b": int(len(df_b)),
        "total_legs": int(len(joined)),
        "equity_legs": int(len(eq)),
        "spy_legs": int(len(spy)),
        "total_ticker_weeks": int(len(tw_all)),
        "paired_ticker_weeks": int(tw_all["paired_date"].sum()),
        "paired_equity_weeks": int(tw_eq["paired_date"].sum()),
        "paired_spy_weeks": int(tw_spy["paired_date"].sum()),
        "single_leg_ticker_weeks": int((~tw_all["paired_date"]).sum()),
        "single_leg_equity_weeks": int((~tw_eq["paired_date"]).sum()),
        "single_leg_spy_weeks": int((~tw_spy["paired_date"]).sum()),
        "paired_legs": int(joined["paired_date"].sum()),
        "single_legs": int((~joined["paired_date"]).sum()),
        "paired_date_disagreements": pd_disagree,
        "mstr_status": "no_data" if int((joined["ticker"] == "MSTR").sum()) == 0 else "present",
        "max_abs_delta": max_deltas,
        "reconciliation_targets_enforced": bool(enforce_reconciliation),
    }

    if enforce_reconciliation:
        mismatches = {
            k: {"observed": recon[k], "expected": v}
            for k, v in RECONCILIATION_TARGETS.items()
            if recon[k] != v
        }
        if mismatches:
            raise JoinError(f"reconciliation targets failed: {json.dumps(mismatches)}")
        if recon["mstr_status"] != "no_data":
            raise JoinError(f"expected MSTR status='no_data', got {recon['mstr_status']!r}")

    attrition = pd.DataFrame([
        {"stage": "m2a_input_legs", "n_in": len(df_a), "n_excluded": 0, "n_out": len(df_a), "reason": "none"},
        {"stage": "m2b_input_legs", "n_in": len(df_b), "n_excluded": 0, "n_out": len(df_b), "reason": "none"},
        {"stage": "duplicate_keys_m2a", "n_in": len(df_a), "n_excluded": 0, "n_out": len(df_a), "reason": "none"},
        {"stage": "duplicate_keys_m2b", "n_in": len(df_b), "n_excluded": 0, "n_out": len(df_b), "reason": "none"},
        {"stage": "unmatched_m2a_only", "n_in": len(df_a), "n_excluded": 0, "n_out": len(joined), "reason": "none"},
        {"stage": "unmatched_m2b_only", "n_in": len(df_b), "n_excluded": 0, "n_out": len(joined), "reason": "none"},
        {"stage": "input_identity_mismatch", "n_in": len(joined), "n_excluded": 0, "n_out": len(joined), "reason": "none"},
        {"stage": "euro_bsm_60_vs_model_60d_mismatch", "n_in": len(joined), "n_excluded": 0, "n_out": len(joined), "reason": "none"},
        {"stage": "paired_date_disagreement", "n_in": len(joined), "n_excluded": 0, "n_out": len(joined), "reason": "none"},
        {"stage": "final_matched_legs", "n_in": len(joined), "n_excluded": 0, "n_out": len(joined), "reason": "none"},
    ])
    return joined, recon, attrition


# --------------------------------------------------------------------------------------
# 2. Cached bar/rate/dividend loader (read-only from data/raw)
# --------------------------------------------------------------------------------------
def load_cached_series(data_dir: Path | str, tickers: Sequence[str]) -> oe21fx.OE21SeriesBundle:
    """Load read-only cached ``adj-all``/``adj-raw`` bars, corporate actions, and Treasury rates for ``tickers``."""
    data_dir = Path(data_dir)
    treasury_path = data_dir / md.TREASURY_NAME
    if not treasury_path.is_file():
        raise RegressionError(f"cached Treasury CSV missing: {treasury_path}")
    treasury = md.load_treasury_csv(treasury_path)
    file_hashes: Dict[str, str] = {str(treasury_path): m2a.sha256_file(treasury_path)}

    adj_bars: Dict[str, pd.DataFrame] = {}
    raw_bars: Dict[str, pd.DataFrame] = {}
    dividends: Dict[str, pd.DataFrame] = {}
    splits: Dict[str, pd.DataFrame] = {}

    ca_m1c_path = data_dir / dd.M1C_SUBDIR / dd.M1C_CORP_ACTIONS_NAME
    ca_m1c_obj = md.load_json(ca_m1c_path) if ca_m1c_path.is_file() else None
    if ca_m1c_path.is_file():
        file_hashes[str(ca_m1c_path)] = m2a.sha256_file(ca_m1c_path)

    for t in sorted(set(tickers)):
        if t == "MSTR":
            continue
        p_adj = dd.pick_ticker_bars(data_dir, t, "all")
        p_raw = dd.pick_ticker_bars(data_dir, t, "raw")
        if p_adj is None or not p_adj.is_file():
            raise RegressionError(f"cached adj-all bars missing for {t} under {data_dir}")
        df_adj, _ = md.load_bars_json(p_adj)
        adj_bars[t] = df_adj.sort_values("session_date", kind="mergesort").reset_index(drop=True)
        file_hashes[str(p_adj)] = m2a.sha256_file(p_adj)

        if p_raw is not None and p_raw.is_file():
            df_raw, _ = md.load_bars_json(p_raw)
            raw_bars[t] = df_raw.sort_values("session_date", kind="mergesort").reset_index(drop=True)
            file_hashes[str(p_raw)] = m2a.sha256_file(p_raw)

        if t == dd.REFERENCE:
            div_p = data_dir / md.DIVIDENDS_NAME
            if div_p.is_file():
                dividends[t] = md.load_dividends_json(div_p)
                file_hashes[str(div_p)] = m2a.sha256_file(div_p)
            else:
                dividends[t] = pd.DataFrame(columns=["ex_date", "amount"])
            if ca_m1c_obj is not None:
                _, spl = cd.parse_corporate_actions(ca_m1c_obj, t)
                splits[t] = spl
            else:
                splits[t] = pd.DataFrame(columns=dd.SPLIT_COLUMNS)
        else:
            parts = []
            for p_ca in dd.corporate_action_paths(data_dir, t):
                if p_ca.is_file():
                    file_hashes[str(p_ca)] = m2a.sha256_file(p_ca)
                    parts.append(dd.parse_corporate_actions(md.load_json(p_ca), t))
            if parts:
                dividends[t], splits[t] = dd.merge_corporate_actions(parts)
            else:
                dividends[t] = pd.DataFrame(columns=["ex_date", "amount"])
                splits[t] = pd.DataFrame(columns=dd.SPLIT_COLUMNS)

    return oe21fx.OE21SeriesBundle(
        adj_bars=adj_bars,
        raw_bars=raw_bars,
        dividends=dividends,
        splits=splits,
        treasury=treasury,
        file_hashes=file_hashes,
    )


# --------------------------------------------------------------------------------------
# 3. Matched 2x2 arms, regression guards & causal vol verification (docs/oe21_spec.md §3)
# --------------------------------------------------------------------------------------
def recompute_causal_vols(
    joined: pd.DataFrame,
    series: oe21fx.OE21SeriesBundle,
    tol: float = VOL_REG_TOL,
) -> Dict[str, Any]:
    """Recompute ``vol_60d``, ``vol_ewma_097``, ``vol_ewma_094`` from ``adj-all`` closes strictly through ``d^-``."""
    max_diff = {"vol_60d": 0.0, "vol_ewma_097": 0.0, "vol_ewma_094": 0.0}
    n_checked = 0
    for ticker, g_t in joined.groupby("ticker", sort=True):
        if ticker not in series.adj_bars:
            raise RegressionError(f"missing adj-all bars for ticker {ticker!r} in vol recomputation guard")
        adj = series.adj_bars[ticker].sort_values("session_date", kind="mergesort")
        adj_dates = list(adj["session_date"])
        adj_closes = [float(c) for c in adj["close"]]
        rets = st.log_returns(adj_closes)
        sidx = st.SessionIndex(adj_dates)
        for d_str, g_d in g_t.groupby("date", sort=True):
            d = dt.date.fromisoformat(str(d_str))
            vols = st.trailing_vols(adj_dates, rets, d, sidx)
            j = bisect_left(adj_dates, d) - 1
            if not vols["ok"] or j < 0 or adj_dates[j] != sidx.previous_expected(d):
                raise RegressionError(f"causal trailing_vols unavailable for {ticker} on {d_str}: {vols}")
            ew = m2b.ewma_vol_bundle(adj_dates, rets, j, sidx, lam_pre=None, min_n=m2b.TRACK2_MIN_CONTIGUOUS)
            if not ew["ok"]:
                raise RegressionError(f"causal ewma_vol_bundle unavailable for {ticker} on {d_str}: {ew}")
            for col, recomputed in (
                ("vol_60d", float(vols["vol_60d"])),
                ("vol_ewma_097", float(ew["ewma_097"])),
                ("vol_ewma_094", float(ew["ewma_094"])),
            ):
                obs = g_d[col].to_numpy(dtype=float)
                diff = float(np.max(np.abs(obs - recomputed)))
                max_diff[col] = max(max_diff[col], diff)
                if diff > tol:
                    raise RegressionError(
                        f"vol recomputation guard failed for {col} on {ticker} {d_str}: "
                        f"recomputed={recomputed!r}, csv={obs[0]!r}, abs_diff={diff!r} > tol={tol!r}"
                    )
            n_checked += int(len(g_d))
    return {"status": "match", "tolerance": tol, "n_legs_checked": n_checked, "max_abs_diff": max_diff}


def compute_arms_and_guards(
    joined: pd.DataFrame,
    bridge: BatchPricerBridge,
    series: Optional[oe21fx.OE21SeriesBundle] = None,
    steps: int = STEPS_PRIMARY,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run all pricer & vol regression guards (abort on any drift), then compute A97/A94 and all §4 scores."""
    n = len(joined)
    if n == 0:
        raise JoinError("joined leg table is empty")

    # Guard 1: causal vol recomputation from adj-all closes strictly through d^-
    vol_guard: Dict[str, Any]
    if series is not None:
        vol_guard = recompute_causal_vols(joined, series, tol=VOL_REG_TOL)
    else:
        vol_guard = {"status": "skipped", "reason": "no_series_bundle_provided"}

    # Guard 2 + new arms in one deterministic batch pass (order preserved strictly)
    opt_arr = joined["option_type"].to_numpy(dtype=str)
    spot_arr = joined["spot"].to_numpy(dtype=float)
    strike_arr = joined["strike"].to_numpy(dtype=float)
    t_arr = joined["T_years"].to_numpy(dtype=float)
    r_arr = joined["rate_r"].to_numpy(dtype=float)
    q_arr = joined["div_yield_q"].to_numpy(dtype=float)
    v60_arr = joined["vol_60d"].to_numpy(dtype=float)
    v97_arr = joined["vol_ewma_097"].to_numpy(dtype=float)
    v94_arr = joined["vol_ewma_094"].to_numpy(dtype=float)

    reqs_e60 = [european_price_request(opt_arr[i], spot_arr[i], strike_arr[i], t_arr[i], r_arr[i], q_arr[i], v60_arr[i]) for i in range(n)]
    reqs_e97 = [european_price_request(opt_arr[i], spot_arr[i], strike_arr[i], t_arr[i], r_arr[i], q_arr[i], v97_arr[i]) for i in range(n)]
    reqs_e94 = [european_price_request(opt_arr[i], spot_arr[i], strike_arr[i], t_arr[i], r_arr[i], q_arr[i], v94_arr[i]) for i in range(n)]
    reqs_a60 = [american_price_request(opt_arr[i], spot_arr[i], strike_arr[i], t_arr[i], r_arr[i], q_arr[i], v60_arr[i], steps) for i in range(n)]
    reqs_a97 = [american_price_request(opt_arr[i], spot_arr[i], strike_arr[i], t_arr[i], r_arr[i], q_arr[i], v97_arr[i], steps) for i in range(n)]
    reqs_a94 = [american_price_request(opt_arr[i], spot_arr[i], strike_arr[i], t_arr[i], r_arr[i], q_arr[i], v94_arr[i], steps) for i in range(n)]

    resp = bridge.run(reqs_e60 + reqs_e97 + reqs_e94 + reqs_a60 + reqs_a97 + reqs_a94)
    p_e60 = np.array([float(r["price"]) for r in resp[0 * n: 1 * n]], dtype=float)
    p_e97 = np.array([float(r["price"]) for r in resp[1 * n: 2 * n]], dtype=float)
    p_e94 = np.array([float(r["price"]) for r in resp[2 * n: 3 * n]], dtype=float)
    p_a60 = np.array([float(r["price"]) for r in resp[3 * n: 4 * n]], dtype=float)
    p_a97 = np.array([float(r["price"]) for r in resp[4 * n: 5 * n]], dtype=float)
    p_a94 = np.array([float(r["price"]) for r in resp[5 * n: 6 * n]], dtype=float)

    # Bitwise regression checks BEFORE any estimate
    pricer_guard: Dict[str, float] = {}
    for label, recomp, ref_col in (
        ("E60_vs_A_euro_bsm_60", p_e60, "euro_bsm_60"),
        ("E97_vs_B_model_ewma_097", p_e97, "model_ewma_097"),
        ("E94_vs_B_model_ewma_094", p_e94, "model_ewma_094"),
        ("A60_vs_A_amer_60", p_a60, "amer_60"),
    ):
        ref = joined[ref_col].to_numpy(dtype=float)
        neq = recomp != ref
        if np.any(neq):
            i0 = int(np.flatnonzero(neq)[0])
            dmax = float(np.max(np.abs(recomp - ref)))
            raise RegressionError(
                f"bitwise pricer regression guard failed for {label}: n_mismatch={int(neq.sum())}, "
                f"max_abs_diff={dmax!r}, row={i0} ({joined['ticker'].iloc[i0]} {joined['date'].iloc[i0]} "
                f"{joined['option_type'].iloc[i0]}): recomputed={recomp[i0]!r}, ref={ref[i0]!r}"
            )
        pricer_guard[label] = 0.0

    # Also verify American BSM control-variate identity on A97/A94
    bsm_a97 = np.array([float(r["bsm_european_price"]) for r in resp[4 * n: 5 * n]], dtype=float)
    bsm_a94 = np.array([float(r["bsm_european_price"]) for r in resp[5 * n: 6 * n]], dtype=float)
    if np.any(bsm_a97 != p_e97) or np.any(bsm_a94 != p_e94):
        raise RegressionError("American response bsm_european_price does not match European E97/E94 bitwise")

    # Build leg-level scores & estimands (§4)
    legs = joined.copy()
    legs["P_E60"] = p_e60
    legs["P_A60"] = p_a60
    legs["P_E97"] = p_e97
    legs["P_A97"] = p_a97
    legs["P_E94"] = p_e94
    legs["P_A94"] = p_a94

    bid_arr = legs["bid"].to_numpy(dtype=float)
    ask_arr = legs["ask"].to_numpy(dtype=float)
    mid_arr = legs["mid"].to_numpy(dtype=float)
    bps_scale = 1e4 / spot_arr

    arm_prices = {"E60": p_e60, "A60": p_a60, "E97": p_e97, "A97": p_a97, "E94": p_e94, "A94": p_a94}
    ae_bps: Dict[str, np.ndarray] = {}
    for arm, p_arr in arm_prices.items():
        err = p_arr - mid_arr
        ae_usd = np.abs(err)
        ae_b = ae_usd * bps_scale
        dist_usd = np.maximum(np.maximum(bid_arr - p_arr, p_arr - ask_arr), 0.0)
        legs[f"err_{arm}_usd"] = err
        legs[f"err_{arm}_bps"] = err * bps_scale
        legs[f"AE_{arm}_usd"] = ae_usd
        legs[f"AE_{arm}"] = ae_b
        legs[f"inside_spread_{arm}"] = dist_usd == 0.0
        legs[f"dist_outside_{arm}_usd"] = dist_usd
        legs[f"dist_outside_{arm}_bps"] = dist_usd * bps_scale
        ae_bps[arm] = ae_b

    # Primary 2x2 estimands (lambda = 0.97)
    legs["X60"] = ae_bps["A60"] - ae_bps["E60"]
    legs["X97"] = ae_bps["A97"] - ae_bps["E97"]
    legs["V_E"] = ae_bps["E97"] - ae_bps["E60"]
    legs["V_A"] = ae_bps["A97"] - ae_bps["A60"]
    legs["INT"] = (ae_bps["A97"] - ae_bps["A60"]) - (ae_bps["E97"] - ae_bps["E60"])
    legs["BEST"] = ae_bps["A97"] - ae_bps["E60"]

    # Anchor 2x2 estimands (lambda = 0.94)
    legs["X94"] = ae_bps["A94"] - ae_bps["E94"]
    legs["V_E_94"] = ae_bps["E94"] - ae_bps["E60"]
    legs["V_A_94"] = ae_bps["A94"] - ae_bps["A60"]
    legs["INT_94"] = (ae_bps["A94"] - ae_bps["A60"]) - (ae_bps["E94"] - ae_bps["E60"])
    legs["BEST_94"] = ae_bps["A94"] - ae_bps["E60"]

    # Exact interaction & decomposition identity checks per leg (<= 1e-12)
    id_checks = {
        "INT_vs_VA_minus_VE": float(np.max(np.abs(legs["INT"] - (legs["V_A"] - legs["V_E"])))),
        "INT_vs_X97_minus_X60": float(np.max(np.abs(legs["INT"] - (legs["X97"] - legs["X60"])))),
        "BEST_vs_X60_plus_VE_plus_INT": float(np.max(np.abs(legs["BEST"] - (legs["X60"] + legs["V_E"] + legs["INT"])))),
        "INT94_vs_VA94_minus_VE94": float(np.max(np.abs(legs["INT_94"] - (legs["V_A_94"] - legs["V_E_94"])))),
        "INT94_vs_X94_minus_X60": float(np.max(np.abs(legs["INT_94"] - (legs["X94"] - legs["X60"])))),
        "X60_vs_A_delta_abs_err_bps": float(np.max(np.abs(legs["X60"] - legs["A_delta_abs_err_bps"]))),
        "V_E_vs_B_D_ewma_097_60": float(np.max(np.abs(legs["V_E"] - legs["B_D_ewma_097_60"]))),
        "V_E_94_vs_B_D_ewma094_60": float(np.max(np.abs(legs["V_E_94"] - legs["B_D_ewma094_60"]))),
    }
    for k, val in id_checks.items():
        if not math.isfinite(val) or val > IDENTITY_TOL:
            raise RegressionError(f"estimand identity check failed: {k} max_abs_diff={val!r} > {IDENTITY_TOL!r}")

    legs["exploratory"] = True

    guards = {
        "status": "pass",
        "pricer_bitwise_max_abs_diff": pricer_guard,
        "vol_recomputation": vol_guard,
        "estimand_identities_max_abs_diff": id_checks,
        "steps_primary": int(steps),
    }
    return legs, guards


# --------------------------------------------------------------------------------------
# 4. Future-data mutation test + power check (Lead Causality Clarification)
# --------------------------------------------------------------------------------------
def _eval_causal_date(
    ticker: str,
    d: dt.date,
    legs_on_d: pd.DataFrame,
    adj_bars: pd.DataFrame,
    raw_bars: pd.DataFrame,
    dividends: pd.DataFrame,
    splits: pd.DataFrame,
    treasury: pd.DataFrame,
    bridge: BatchPricerBridge,
    steps: int = STEPS_PRIMARY,
) -> Dict[str, Any]:
    """Compute causal inputs and all 6 arms at pricing date ``d`` strictly from in-memory series."""
    adj = adj_bars.sort_values("session_date", kind="mergesort")
    adj_dates = list(adj["session_date"])
    adj_closes = [float(c) for c in adj["close"]]
    rets = st.log_returns(adj_closes)
    sidx = st.SessionIndex(adj_dates)

    raw_map = {r.session_date: float(r.close) for r in raw_bars.itertuples(index=False)}
    if d not in raw_map:
        raise CausalityError(f"raw close missing for {ticker} on {d}")
    spot = raw_map[d]

    vols = st.trailing_vols(adj_dates, rets, d, sidx)
    j = bisect_left(adj_dates, d) - 1
    if not vols["ok"] or j < 0 or adj_dates[j] != sidx.previous_expected(d):
        raise CausalityError(f"trailing_vols failed for {ticker} on {d}: {vols}")
    ew = m2b.ewma_vol_bundle(adj_dates, rets, j, sidx, lam_pre=None, min_n=m2b.TRACK2_MIN_CONTIGUOUS)
    if not ew["ok"]:
        raise CausalityError(f"ewma_vol_bundle failed for {ticker} on {d}: {ew}")

    rate = ms.lagged_treasury_rate(treasury.sort_values("date", kind="mergesort").reset_index(drop=True), d)
    if not rate["ok"]:
        raise CausalityError(f"lagged_treasury_rate failed for {ticker} on {d}: {rate}")

    div = st.normalised_ttm_dividends(dividends, splits, d)
    q = math.log(1.0 + div["total"] / spot)
    r = float(rate["r"])
    v60, v97, v94 = float(vols["vol_60d"]), float(ew["ewma_097"]), float(ew["ewma_094"])

    reqs: List[Dict[str, Any]] = []
    leg_keys: List[Tuple[str, float, str]] = []
    for row in legs_on_d.sort_values(["option_type", "strike", "expiry"], kind="mergesort").itertuples(index=False):
        t_years = float(row.T_years)
        base = (str(row.option_type), spot, float(row.strike), t_years, r, q)
        leg_keys.append((str(row.option_type), float(row.strike), str(row.expiry)))
        reqs.extend([
            european_price_request(*base, v60),
            american_price_request(*base, v60, steps),
            european_price_request(*base, v97),
            american_price_request(*base, v97, steps),
            european_price_request(*base, v94),
            american_price_request(*base, v94, steps),
        ])
    resp = bridge.run(reqs)
    arms_out: Dict[str, List[float]] = {a: [] for a in ARMS}
    for i in range(len(leg_keys)):
        for k_idx, arm in enumerate(ARMS):
            arms_out[arm].append(float(resp[6 * i + k_idx]["price"]))

    return {
        "ticker": ticker,
        "date": d.isoformat(),
        "prev_expected_date": adj_dates[j].isoformat(),
        "spot": spot,
        "rate_r": r,
        "div_yield_q": q,
        "vol_60d": v60,
        "vol_ewma_097": v97,
        "vol_ewma_094": v94,
        "arms": arms_out,
    }


def run_future_data_mutation_test(
    joined: pd.DataFrame,
    series: oe21fx.OE21SeriesBundle,
    bridge: BatchPricerBridge,
    sample_tickers: Optional[Sequence[str]] = None,
    steps: int = STEPS_PRIMARY,
) -> Dict[str, Any]:
    """Verify strict causality invariance + d-1 power check in memory (Lead Causality Clarification).

    1. Future mutation:
       - Multiply every ``adj-all`` close on **or after** ``d`` (``t >= d``) by ``1.5``;
       - Multiply every ``adj-raw`` close **strictly after** ``d`` (``t > d``) by ``1.5``;
       - Insert a fake dividend **strictly after** ``d`` (``d + 5 days``, ``amount = 9.99``);
       - Shift every Treasury yield **strictly after** ``d`` (``t > d``) by ``+0.01`` (+100 bp).
       -> All inputs (``spot``, ``rate_r``, ``div_yield_q``, ``vol_60d``, ``vol_ewma_097``, ``vol_ewma_094``)
          and all 6 arms (``E60, A60, E97, A97, E94, A94``) at ``d`` MUST stay **bitwise unchanged**.
    2. Power check:
       - Multiply the ``adj-all`` close at ``previous_expected(d)`` (``d^-``) by ``1.5``.
       -> ``vol_60d``, ``vol_ewma_097``, ``vol_ewma_094`` at ``d`` MUST all strictly change.
    """
    avail = [t for t in sorted(joined["ticker"].unique()) if t in series.adj_bars and t in series.raw_bars]
    if not avail:
        raise CausalityError("no tickers with both adj_bars and raw_bars available for causality test")
    chosen = [t for t in sample_tickers if t in avail] if sample_tickers is not None else avail[: min(4, len(avail))]
    if not chosen:
        chosen = avail[:1]

    checks: List[Dict[str, Any]] = []
    for ticker in chosen:
        g_t = joined[joined["ticker"] == ticker]
        adj_base = series.adj_bars[ticker].sort_values("session_date", kind="mergesort").reset_index(drop=True)
        raw_base = series.raw_bars[ticker].sort_values("session_date", kind="mergesort").reset_index(drop=True)
        div_base = series.dividends.get(ticker, pd.DataFrame(columns=["ex_date", "amount"])).copy()
        spl_base = series.splits.get(ticker, pd.DataFrame(columns=dd.SPLIT_COLUMNS)).copy()
        tr_base = series.treasury.sort_values("date", kind="mergesort").reset_index(drop=True)

        # Pick an interior pricing date d that has strictly later sessions in adj, raw, and treasury
        max_adj = adj_base["session_date"].max()
        max_raw = raw_base["session_date"].max()
        max_tr = tr_base["date"].max()
        cand_dates = sorted({dt.date.fromisoformat(str(x)) for x in g_t["date"]})
        interior = [d for d in cand_dates if d < max_adj and d < max_raw and d < max_tr]
        if not interior:
            raise CausalityError(f"no interior pricing date with post-d data found for {ticker}")
        d = interior[len(interior) // 2]
        legs_d = g_t[g_t["date"] == d.isoformat()].copy()

        base = _eval_causal_date(ticker, d, legs_d, adj_base, raw_base, div_base, spl_base, tr_base, bridge, steps)

        # (a) Future mutation: adj-all t >= d, raw t > d, fake dividend t > d, treasury t > d
        adj_mut = adj_base.copy()
        mask_adj_ge = adj_mut["session_date"] >= d
        if not mask_adj_ge.any():
            raise CausalityError(f"future mutation touched 0 adj-all rows for {ticker} on {d}")
        adj_mut.loc[mask_adj_ge, "close"] = adj_mut.loc[mask_adj_ge, "close"].astype(float) * 1.5

        raw_mut = raw_base.copy()
        mask_raw_gt = raw_mut["session_date"] > d
        if not mask_raw_gt.any():
            raise CausalityError(f"future mutation touched 0 raw rows for {ticker} on {d}")
        raw_mut.loc[mask_raw_gt, "close"] = raw_mut.loc[mask_raw_gt, "close"].astype(float) * 1.5

        fake_div = pd.DataFrame([{"ex_date": d + dt.timedelta(days=5), "amount": 9.99}])
        div_mut = pd.concat([div_base, fake_div], ignore_index=True) if len(div_base) else fake_div

        tr_mut = tr_base.copy()
        mask_tr_gt = tr_mut["date"] > d
        if not mask_tr_gt.any():
            raise CausalityError(f"future mutation touched 0 treasury rows for {ticker} on {d}")
        tr_mut.loc[mask_tr_gt, "y1m"] = tr_mut.loc[mask_tr_gt, "y1m"].astype(float) + 0.01

        fut = _eval_causal_date(ticker, d, legs_d, adj_mut, raw_mut, div_mut, spl_base, tr_mut, bridge, steps)

        # Assert bitwise invariance across all inputs & all 6 arms
        for field_name in ("spot", "rate_r", "div_yield_q", "vol_60d", "vol_ewma_097", "vol_ewma_094"):
            if base[field_name] != fut[field_name]:
                raise CausalityError(
                    f"future-data leakage detected in {field_name} for {ticker} on {d}: "
                    f"base={base[field_name]!r} vs mutated={fut[field_name]!r}"
                )
        for arm in ARMS:
            if base["arms"][arm] != fut["arms"][arm]:
                raise CausalityError(
                    f"future-data leakage detected in arm {arm} for {ticker} on {d}: "
                    f"base={base['arms'][arm]!r} vs mutated={fut['arms'][arm]!r}"
                )

        # (b) Power check: mutate adj-all close at previous_expected(d) (d^-)
        d_prev = dt.date.fromisoformat(base["prev_expected_date"])
        adj_pow = adj_base.copy()
        mask_prev = adj_pow["session_date"] == d_prev
        if int(mask_prev.sum()) != 1:
            raise CausalityError(f"expected exactly 1 adj-all row at d_prev={d_prev} for {ticker}")
        adj_pow.loc[mask_prev, "close"] = adj_pow.loc[mask_prev, "close"].astype(float) * 1.5
        pwr = _eval_causal_date(ticker, d, legs_d, adj_pow, raw_base, div_base, spl_base, tr_base, bridge, steps)

        deltas_pow = {
            k: abs(float(pwr[k]) - float(base[k]))
            for k in ("vol_60d", "vol_ewma_097", "vol_ewma_094")
        }
        for k, delta in deltas_pow.items():
            if not (math.isfinite(delta) and delta > 1e-6):
                raise CausalityError(
                    f"power check failed for {k} on {ticker} {d} (mutated {d_prev}): delta={delta!r}"
                )

        checks.append({
            "ticker": ticker,
            "date": d.isoformat(),
            "prev_expected_date": d_prev.isoformat(),
            "n_adj_rows_mutated_ge_d": int(mask_adj_ge.sum()),
            "n_raw_rows_mutated_gt_d": int(mask_raw_gt.sum()),
            "n_treasury_rows_mutated_gt_d": int(mask_tr_gt.sum()),
            "future_mutation_bitwise_equal": True,
            "power_check_passed": True,
            "power_check_abs_vol_deltas": deltas_pow,
        })

    return {
        "status": "pass",
        "rule": "adj-all closes strictly through previous_expected(d) (d^-); raw close S_d used only as spot",
        "n_checks": len(checks),
        "checks": checks,
    }


# --------------------------------------------------------------------------------------
# 5. Per-arm diagnostics (reusing m1b_quotes_study.estimator_metrics + §4 bps distance)
# --------------------------------------------------------------------------------------
def arm_diagnostics_for_slice(legs: pd.DataFrame, arm: str) -> Dict[str, Any]:
    """Per-arm MAE ($ and bps), signed bias, inside-spread rate, and outside distance ($ and bps)."""
    n = int(len(legs))
    if n == 0:
        return {
            "arm": arm,
            "n_legs": 0,
            "mae_usd": None,
            "mae_bps": None,
            "bias_usd": None,
            "bias_bps": None,
            "inside_spread_rate_pct": None,
            "mean_dist_outside_usd_all": None,
            "mean_dist_outside_usd_when_outside": None,
            "mean_dist_outside_bps_all": None,
            "mean_dist_outside_bps_when_outside": None,
            "n_outside": 0,
            "exploratory": True,
        }
    # Reuse m1b_quotes_study.estimator_metrics directly on the exact USD error/distance columns
    proxy = pd.DataFrame({
        "err_60d": legs[f"err_{arm}_usd"].to_numpy(dtype=float),
        "dist_outside_60d": legs[f"dist_outside_{arm}_usd"].to_numpy(dtype=float),
        "spot": legs["spot"].to_numpy(dtype=float),
    })
    em = ms.estimator_metrics(proxy, 60)
    err_bps = legs[f"err_{arm}_bps"].to_numpy(dtype=float)
    dist_bps = legs[f"dist_outside_{arm}_bps"].to_numpy(dtype=float)
    outside = dist_bps > 0.0
    return {
        "arm": arm,
        "n_legs": int(em["n"]),
        "mae_usd": em["mae_usd"],
        "mae_bps": em["mae_bps_of_spot"],
        "bias_usd": em["bias_usd"],
        "bias_bps": float(np.mean(err_bps)),
        "inside_spread_rate_pct": em["inside_spread_rate_pct"],
        "mean_dist_outside_usd_all": em["mean_dist_outside_usd_all"],
        "mean_dist_outside_usd_when_outside": em["mean_dist_outside_usd_when_outside"],
        "mean_dist_outside_bps_all": float(np.mean(dist_bps)),
        "mean_dist_outside_bps_when_outside": float(np.mean(dist_bps[outside])) if outside.any() else 0.0,
        "n_outside": int(em["n_outside"]),
        "exploratory": True,
    }


# --------------------------------------------------------------------------------------
# 6. Panel aggregation, joint week-block bootstrap (two-sided p only), & frozen anchors
# --------------------------------------------------------------------------------------
@dataclass
class OE21Grid:
    """Leg-level arrays aligned to the 96-week master calendar grid."""

    legs: pd.DataFrame
    tickers: List[str]
    weeks: List[str]
    cache: st._CountsCache
    t: np.ndarray
    w: np.ndarray
    paired: np.ndarray
    opt: np.ndarray
    bucket: np.ndarray
    divcls: np.ndarray
    cooldown: np.ndarray
    values: Dict[str, np.ndarray]

    def cohort_mask(self, cohort: str) -> np.ndarray:
        idx = [self.tickers.index(x) for x in COHORT_TICKERS[cohort] if x in self.tickers]
        return np.isin(self.t, idx)


def build_grid(legs: pd.DataFrame, tickers: Sequence[str], weeks: Sequence[str], resamples: int) -> OE21Grid:
    tickers_l = list(tickers)
    weeks_l = list(weeks)
    t_idx = {x: i for i, x in enumerate(tickers_l)}
    w_idx = {w: i for i, w in enumerate(weeks_l)}
    unknown_w = sorted(set(legs["week_wednesday"]) - set(w_idx))
    if unknown_w:
        raise JoinError(f"week_wednesday values outside master 96-week grid: {unknown_w[:3]}")
    unknown_t = sorted(set(legs["ticker"]) - set(t_idx))
    if unknown_t:
        raise JoinError(f"tickers outside universe: {unknown_t}")

    vals: Dict[str, np.ndarray] = {e: legs[e].to_numpy(dtype=float) for e in ALL_ESTIMANDS}
    vals["D_bps"] = legs["B_D_bps"].to_numpy(dtype=float)
    vals["A_delta_abs_err_bps"] = legs["A_delta_abs_err_bps"].to_numpy(dtype=float)

    return OE21Grid(
        legs=legs,
        tickers=tickers_l,
        weeks=weeks_l,
        cache=st._CountsCache(len(weeks_l), resamples, BOOT_SEED),
        t=np.array([t_idx[x] for x in legs["ticker"]], dtype=int),
        w=np.array([w_idx[x] for x in legs["week_wednesday"]], dtype=int),
        paired=legs["paired_date"].to_numpy(dtype=bool),
        opt=legs["option_type"].to_numpy(dtype=str),
        bucket=legs["vol_bucket"].astype(str).to_numpy(),
        divcls=legs["dividend_class"].to_numpy(dtype=str),
        cooldown=legs["regime_cooldown"].to_numpy(dtype=bool),
        values=vals,
    )


def _ticker_week_matrix(grid: OE21Grid, values: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """``X[w, i]`` = mean of selected legs of ticker ``i`` in week ``w`` (call+put averaged for paired weeks)."""
    W, S = len(grid.weeks), len(grid.tickers)
    sel = mask & np.isfinite(values)
    sums = np.zeros((W, S), dtype=float)
    cnt = np.zeros((W, S), dtype=float)
    np.add.at(sums, (grid.w[sel], grid.t[sel]), values[sel])
    np.add.at(cnt, (grid.w[sel], grid.t[sel]), 1.0)
    M = cnt > 0
    X = np.divide(sums, cnt, out=np.zeros_like(sums), where=M)
    return X, M, int(sel.sum())


def _infer_two_sided(obs: Optional[float], boot: np.ndarray, L: int, cache: st._CountsCache) -> Dict[str, Any]:
    """Two-sided centred-bootstrap inference only (no directional p-values per docs/oe21_spec.md §6)."""
    inf = st._infer(obs, boot, L, cache.r, cache.seed)
    return {
        "block_L": int(L),
        "estimate": inf["mean"],
        "ci95_low": inf["ci95_low"],
        "ci95_high": inf["ci95_high"],
        "bootstrap_se": inf["bootstrap_se"],
        "p_two_sided": inf["p_value_two_sided"],
        "B_valid": int(inf["n_valid_resamples"]),
        "exploratory": True,
    }


def analyse_cell(
    grid: OE21Grid,
    estimand: str,
    mask: np.ndarray,
    blocks: Sequence[int] = (PRIMARY_BLOCK,),
) -> Dict[str, Any]:
    """Compute equal-stock and pooled estimates, M1D sparsity flags, and joint week-block bootstrap (two-sided p)."""
    X, M, n_legs = _ticker_week_matrix(grid, grid.values[estimand], mask)
    n_j = M.sum(axis=0)
    tw = int(n_j.sum())
    cal = int(M.any(axis=1).sum())
    contrib = [grid.tickers[j] for j in range(len(grid.tickers)) if n_j[j] > 0]
    n_st = len(contrib)
    max_share = float(n_j.max() / tw) if tw else None
    min_tw = int(n_j[n_j > 0].min()) if tw else None
    flags = m1d.sparsity_flags(n_st, tw, cal, max_share, min_tw)
    per_stock_tw = {grid.tickers[j]: int(n_j[j]) for j in range(len(grid.tickers)) if n_j[j] > 0}
    per_stock_mean = {
        grid.tickers[j]: float(X[M[:, j], j].mean())
        for j in range(len(grid.tickers))
        if n_j[j] > 0
    }
    out: Dict[str, Any] = {
        "estimand": estimand,
        "n_legs": n_legs,
        "n_contributing_stocks": n_st,
        "contributing_tickers": contrib,
        "n_ticker_weeks": tw,
        "n_calendar_weeks": cal,
        "max_single_ticker_share": max_share,
        "min_ticker_weeks": min_tw,
        "flags": flags,
        "per_stock_ticker_weeks": per_stock_tw,
        "per_stock_mean_bps": per_stock_mean,
        "inference": {"equal_stock": {}, "pooled": {}},
        "exploratory": True,
    }
    if tw == 0:
        for est_kind in ("equal_stock", "pooled"):
            out["inference"][est_kind] = {L: _infer_two_sided(None, np.full(1, np.nan), L, grid.cache) for L in blocks}
        return out
    ones = np.ones((1, len(grid.weeks)), dtype=float)
    o_eq, o_pool, _ = m1d.eq_weight_stats(ones, X, M)
    obs = {"equal_stock": float(o_eq[0]), "pooled": float(o_pool[0])}
    for L in blocks:
        b_eq, b_pool, _ = m1d.eq_weight_stats(grid.cache.get(L), X, M)
        out["inference"]["equal_stock"][L] = _infer_two_sided(obs["equal_stock"], b_eq, L, grid.cache)
        out["inference"]["pooled"][L] = _infer_two_sided(obs["pooled"], b_pool, L, grid.cache)
    return out


def verify_frozen_anchors(grid: OE21Grid, enforce_full_cache_values: bool) -> Dict[str, Any]:
    """Reproduce all 4 §7 frozen anchors (abort with RegressionError on any mismatch in full-cache runs)."""
    cm = grid.cohort_mask("combined_15")
    paired_eq = cm & grid.paired

    c_m2a_h1 = analyse_cell(grid, "X60", cm, (PRIMARY_BLOCK,))
    c_m2a_h1_ref = analyse_cell(grid, "A_delta_abs_err_bps", cm, (PRIMARY_BLOCK,))
    c_m2b_s3 = analyse_cell(grid, "V_E", paired_eq, (PRIMARY_BLOCK,))
    c_m2b_h1 = analyse_cell(grid, "V_E_94", paired_eq, (PRIMARY_BLOCK,))
    c_m1d = analyse_cell(grid, "D_bps", paired_eq, (PRIMARY_BLOCK,))

    computed = {
        "m2a_h1": c_m2a_h1["inference"]["equal_stock"][PRIMARY_BLOCK],
        "m2b_s3_097": c_m2b_s3["inference"]["equal_stock"][PRIMARY_BLOCK],
        "m2b_h1_094": c_m2b_h1["inference"]["equal_stock"][PRIMARY_BLOCK],
        "m1d_d_bps": c_m1d["inference"]["equal_stock"][PRIMARY_BLOCK],
    }

    # Internal consistency check (always runs, even on offline fixture)
    est_x60 = computed["m2a_h1"]["estimate"]
    est_a_ref = c_m2a_h1_ref["inference"]["equal_stock"][PRIMARY_BLOCK]["estimate"]
    if est_x60 is not None and est_a_ref is not None and abs(est_x60 - est_a_ref) > ANCHOR_TOL:
        raise RegressionError(
            f"internal M2A H1 parity failed: X60={est_x60!r} vs A.delta_abs_err_bps={est_a_ref!r}"
        )

    out: Dict[str, Any] = {
        "enforced": bool(enforce_full_cache_values),
        "internal_x60_vs_A_delta_abs_diff": abs(est_x60 - est_a_ref) if (est_x60 is not None and est_a_ref is not None) else None,
        "anchors": {},
    }

    check_ci = grid.cache.r == BOOT_RESAMPLES
    for key, spec in FROZEN_ANCHORS.items():
        inf = computed[key]
        est = inf["estimate"]
        lo, hi = inf["ci95_low"], inf["ci95_high"]
        diff_pt = abs(est - spec["estimate_bps"]) if est is not None else None
        nd = int(spec["display_decimals"])
        disp_ok = (est is not None and round(est, nd) == spec["display_bps"])
        ci_ok = (
            lo is not None and hi is not None
            and round(lo, nd) == spec["display_ci"][0]
            and round(hi, nd) == spec["display_ci"][1]
        ) if check_ci else None
        pt_ok = (diff_pt is not None and diff_pt <= ANCHOR_TOL)
        rec = {
            "label": spec["label"],
            "observed_estimate_bps": est,
            "frozen_estimate_bps": spec["estimate_bps"],
            "abs_diff_bps": diff_pt,
            "observed_ci95": [lo, hi],
            "frozen_ci95": [spec["ci95_low"], spec["ci95_high"]],
            "display_match": disp_ok,
            "ci_display_match": ci_ok,
            "point_parity_1e12": pt_ok,
        }
        out["anchors"][key] = rec
        if enforce_full_cache_values:
            if not pt_ok or not disp_ok:
                raise RegressionError(f"frozen §7 anchor {key!r} point estimate mismatch: {json.dumps(rec)}")
            if check_ci and not ci_ok:
                raise RegressionError(f"frozen §7 anchor {key!r} CI mismatch: {json.dumps(rec)}")

    out["status"] = "pass" if enforce_full_cache_values else "internal_only_offline_fixture"
    return out


# --------------------------------------------------------------------------------------
# 7. Tables: decision table, groupings, spotlight cells, LOSO, arm diagnostics, tickers
# --------------------------------------------------------------------------------------
def _cell_to_rows(
    cell: Dict[str, Any],
    meta: Dict[str, Any],
    holm_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    est_name = cell["estimand"]
    for est_kind in ("equal_stock", "pooled"):
        inf = cell["inference"][est_kind][PRIMARY_BLOCK]
        h_info = holm_map.get(est_name) if (holm_map is not None and est_kind == "equal_stock") else None
        rows.append({
            **meta,
            "estimand": est_name,
            "weighting": est_kind,
            "estimate_bps": inf["estimate"],
            "ci95_low": inf["ci95_low"],
            "ci95_high": inf["ci95_high"],
            "bootstrap_se": inf["bootstrap_se"],
            "p_two_sided": inf["p_two_sided"],
            "holm_adjusted_p_informational": h_info["holm_adjusted_p"] if h_info else None,
            "holm_rank_informational": h_info["rank"] if h_info else None,
            "block_L": PRIMARY_BLOCK,
            "B_valid": inf["B_valid"],
            "n_contributing_stocks": cell["n_contributing_stocks"],
            "contributing_tickers": ",".join(cell["contributing_tickers"]),
            "n_ticker_weeks": cell["n_ticker_weeks"],
            "n_legs": cell["n_legs"],
            "n_calendar_weeks": cell["n_calendar_weeks"],
            "max_single_ticker_share": cell["max_single_ticker_share"],
            "min_ticker_weeks": cell["min_ticker_weeks"],
            "flags": ";".join(cell["flags"]),
            "exploratory": True,
        })
    return rows


def build_decision_and_sensitivity(
    grid: OE21Grid,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Primary paired 2x2 decision table, block-length sensitivity (L in {2,4,6,8,12}), and informational Holm."""
    dec_rows: List[Dict[str, Any]] = []
    sens_rows: List[Dict[str, Any]] = []
    decision_json: Dict[str, Any] = {}
    holm_json: Dict[str, Any] = {}

    for cohort in COHORT_ORDER:
        mask = grid.cohort_mask(cohort) & grid.paired
        cells: Dict[str, Dict[str, Any]] = {
            est: analyse_cell(grid, est, mask, SENSITIVITY_BLOCKS) for est in ALL_ESTIMANDS
        }
        # Informational Holm across {X60, X97, V_E, V_A, INT} using two-sided p (equal_stock)
        pvals = {
            e: cells[e]["inference"]["equal_stock"][PRIMARY_BLOCK]["p_two_sided"]
            for e in HOLM_FAMILY
        }
        holm = m2a.holm_bonferroni(pvals, alpha=ALPHA)
        holm_json[cohort] = {
            "family": list(HOLM_FAMILY),
            "family_size": len(HOLM_FAMILY),
            "alpha": ALPHA,
            "informational_only": True,
            "confirmatory": False,
            "exploratory": True,
            "results": {
                k: {
                    "rank": v["rank"],
                    "p_two_sided": v["p_value"],
                    "holm_threshold": v["holm_threshold"],
                    "holm_adjusted_p": v["holm_adjusted_p"],
                    "exploratory": True,
                }
                for k, v in holm.items()
            },
        }

        sub_legs = grid.legs[mask]
        arm_diag = {arm: arm_diagnostics_for_slice(sub_legs, arm) for arm in ARMS}
        decision_json[cohort] = {
            "cohort": cohort,
            "is_reference": cohort == "SPY",
            "sample": "paired",
            "n_contributing_stocks": cells["INT"]["n_contributing_stocks"],
            "contributing_tickers": cells["INT"]["contributing_tickers"],
            "n_ticker_weeks": cells["INT"]["n_ticker_weeks"],
            "n_legs": cells["INT"]["n_legs"],
            "n_calendar_weeks": cells["INT"]["n_calendar_weeks"],
            "flags": cells["INT"]["flags"],
            "arms": arm_diag,
            "estimands": {
                e: {
                    "equal_stock": cells[e]["inference"]["equal_stock"][PRIMARY_BLOCK],
                    "pooled": cells[e]["inference"]["pooled"][PRIMARY_BLOCK],
                    "holm_adjusted_p_informational": holm[e]["holm_adjusted_p"] if e in holm else None,
                }
                for e in ALL_ESTIMANDS
            },
            "exploratory": True,
        }

        for est in ALL_ESTIMANDS:
            cell = cells[est]
            dec_rows.extend(_cell_to_rows(
                cell,
                {"cohort": cohort, "is_reference": cohort == "SPY", "sample": "paired", "option_type": "both"},
                holm_map=holm,
            ))
            for weighting in ("equal_stock", "pooled"):
                for L in SENSITIVITY_BLOCKS:
                    inf = cell["inference"][weighting][L]
                    sens_rows.append({
                        "cohort": cohort,
                        "is_reference": cohort == "SPY",
                        "sample": "paired",
                        "estimand": est,
                        "weighting": weighting,
                        "block_L": int(L),
                        "estimate_bps": inf["estimate"],
                        "ci95_low": inf["ci95_low"],
                        "ci95_high": inf["ci95_high"],
                        "bootstrap_se": inf["bootstrap_se"],
                        "p_two_sided": inf["p_two_sided"],
                        "B_valid": inf["B_valid"],
                        "n_contributing_stocks": cell["n_contributing_stocks"],
                        "n_ticker_weeks": cell["n_ticker_weeks"],
                        "exploratory": True,
                    })

    return pd.DataFrame(dec_rows), pd.DataFrame(sens_rows), decision_json, holm_json


def build_groupings(grid: OE21Grid) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """All §5 groupings: option type, vol_120d bucket, dividend class, M2B regime (+contrast), and single-leg sensitivity."""
    rows: List[Dict[str, Any]] = []
    single_leg_json: Dict[str, Any] = {}
    est_set = PRIMARY_ESTIMANDS

    # 1. Option type (primary paired sample)
    for cohort in COHORT_ORDER:
        cm = grid.cohort_mask(cohort) & grid.paired
        for opt in OPTION_TYPES:
            om = np.ones(len(grid.opt), dtype=bool) if opt == "both" else (grid.opt == opt)
            for est in est_set:
                cell = analyse_cell(grid, est, cm & om, (PRIMARY_BLOCK,))
                rows.extend(_cell_to_rows(cell, {
                    "grouping": "option_type", "sample": "paired", "cohort": cohort,
                    "is_reference": cohort == "SPY", "group_value": opt, "option_type": opt,
                }))

    # 2. Causal vol_120d bucket (primary paired sample)
    for cohort in COHORT_ORDER:
        cm = grid.cohort_mask(cohort) & grid.paired
        for bkt in m1d.BUCKET_NAMES:
            bm = grid.bucket == bkt
            for est in est_set:
                cell = analyse_cell(grid, est, cm & bm, (PRIMARY_BLOCK,))
                rows.extend(_cell_to_rows(cell, {
                    "grouping": "vol_bucket", "sample": "paired", "cohort": cohort,
                    "is_reference": cohort == "SPY", "group_value": bkt, "option_type": "both",
                }))

    # 3. M2A dividend class (primary paired sample; equity classes under combined_15, etf_reference under SPY)
    for cohort, dclasses in (("combined_15", DIVIDEND_CLASSES[:3]), ("SPY", DIVIDEND_CLASSES[3:])):
        cm = grid.cohort_mask(cohort) & grid.paired
        for dcls in dclasses:
            dm = grid.divcls == dcls
            for opt in OPTION_TYPES:
                om = np.ones(len(grid.opt), dtype=bool) if opt == "both" else (grid.opt == opt)
                for est in est_set:
                    cell = analyse_cell(grid, est, cm & dm & om, (PRIMARY_BLOCK,))
                    rows.extend(_cell_to_rows(cell, {
                        "grouping": "dividend_class", "sample": "paired", "cohort": cohort,
                        "is_reference": cohort == "SPY", "group_value": dcls, "option_type": opt,
                    }))

    # 4. M2B regime (cooldown vs rising_or_flat + within-stock contrast) on primary paired sample
    for cohort in COHORT_ORDER:
        cm = grid.cohort_mask(cohort) & grid.paired
        for reg_lbl, is_cool in (("cooldown", True), ("rising_or_flat", False)):
            rm = grid.cooldown if is_cool else (~grid.cooldown)
            for est in est_set:
                cell = analyse_cell(grid, est, cm & rm, (PRIMARY_BLOCK,))
                rows.extend(_cell_to_rows(cell, {
                    "grouping": "regime", "sample": "paired", "cohort": cohort,
                    "is_reference": cohort == "SPY", "group_value": reg_lbl, "option_type": "both",
                }))
        # Within-stock contrast: cooldown - rising_or_flat
        for est in est_set:
            X, M, n_legs = _ticker_week_matrix(grid, grid.values[est], cm)
            _, M_cool, _ = _ticker_week_matrix(grid, grid.values[est], cm & grid.cooldown)
            panel = st.Panel(
                list(grid.tickers), list(grid.weeks),
                np.where(M, X, np.nan), M,
                np.full(X.shape, np.nan), np.zeros(X.shape, dtype=bool),
            )
            test = st.regime_contrast_test(
                panel, M_cool, grid.cache, paired=M,
                blocks=(PRIMARY_BLOCK,), primary_block=PRIMARY_BLOCK,
                label=f"OE21 cooldown_minus_rising_or_flat ({cohort}, {est})",
            )
            bp = test.get("bootstrap_primary", {})
            qual = test["stocks_with_both_regimes"]
            qual_idx = [grid.tickers.index(t) for t in qual]
            M_q = M[:, qual_idx] if qual_idx else np.zeros((len(grid.weeks), 0), dtype=bool)
            n_j = M_q.sum(axis=0) if len(qual_idx) else np.zeros(0, dtype=int)
            tw_q = int(n_j.sum())
            cal_q = int(M_q.any(axis=1).sum()) if len(qual_idx) else 0
            max_sh = float(n_j.max() / tw_q) if tw_q else None
            min_tw = int(n_j[n_j > 0].min()) if tw_q else None
            flags_c = m1d.sparsity_flags(len(qual), tw_q, cal_q, max_sh, min_tw)
            rows.append({
                "grouping": "regime_contrast",
                "sample": "paired",
                "cohort": cohort,
                "is_reference": cohort == "SPY",
                "group_value": "cooldown_minus_rising_or_flat",
                "option_type": "both",
                "estimand": est,
                "weighting": "equal_stock",
                "estimate_bps": test.get("contrast_mean"),
                "ci95_low": bp.get("ci95_low"),
                "ci95_high": bp.get("ci95_high"),
                "bootstrap_se": bp.get("bootstrap_se"),
                "p_two_sided": bp.get("p_value_two_sided"),
                "holm_adjusted_p_informational": None,
                "holm_rank_informational": None,
                "block_L": PRIMARY_BLOCK,
                "B_valid": bp.get("n_valid_resamples", 0),
                "n_contributing_stocks": len(qual),
                "contributing_tickers": ",".join(qual),
                "n_ticker_weeks": tw_q,
                "n_legs": n_legs,
                "n_calendar_weeks": cal_q,
                "max_single_ticker_share": max_sh,
                "min_ticker_weeks": min_tw,
                "flags": ";".join(flags_c),
                "exploratory": True,
            })

    # 5. Sensitivity: 175 single-leg ticker-weeks (strictly separate, NEVER pooled into primary!)
    for cohort in COHORT_ORDER:
        cm_s = grid.cohort_mask(cohort) & (~grid.paired)
        single_leg_json[cohort] = {
            "cohort": cohort,
            "is_reference": cohort == "SPY",
            "sample": "single_leg",
            "pooled_into_primary": False,
            "estimands": {},
            "exploratory": True,
        }
        for est in est_set:
            cell = analyse_cell(grid, est, cm_s, (PRIMARY_BLOCK,))
            rows.extend(_cell_to_rows(cell, {
                "grouping": "sensitivity_single_leg", "sample": "single_leg", "cohort": cohort,
                "is_reference": cohort == "SPY", "group_value": "single_leg", "option_type": "both",
            }))
            single_leg_json[cohort]["n_contributing_stocks"] = cell["n_contributing_stocks"]
            single_leg_json[cohort]["n_ticker_weeks"] = cell["n_ticker_weeks"]
            single_leg_json[cohort]["n_legs"] = cell["n_legs"]
            single_leg_json[cohort]["flags"] = cell["flags"]
            single_leg_json[cohort]["estimands"][est] = {
                "equal_stock": cell["inference"]["equal_stock"][PRIMARY_BLOCK],
                "pooled": cell["inference"]["pooled"][PRIMARY_BLOCK],
            }

    return pd.DataFrame(rows), single_leg_json


def build_arm_diagnostics_table(legs: pd.DataFrame) -> pd.DataFrame:
    """Per-arm diagnostics across cohorts x samples (paired / single_leg) x option types."""
    rows: List[Dict[str, Any]] = []
    for cohort in COHORT_ORDER:
        sub_c = legs[legs["ticker"].isin(COHORT_TICKERS[cohort])]
        for sample_lbl, p_val in (("paired", True), ("single_leg", False)):
            sub_s = sub_c[sub_c["paired_date"] == p_val]
            for opt in OPTION_TYPES:
                sub_o = sub_s if opt == "both" else sub_s[sub_s["option_type"] == opt]
                for arm in ARMS:
                    d = arm_diagnostics_for_slice(sub_o, arm)
                    rows.append({
                        "cohort": cohort,
                        "is_reference": cohort == "SPY",
                        "sample": sample_lbl,
                        "option_type": opt,
                        **d,
                    })
    return pd.DataFrame(rows)


def build_ticker_summary(legs: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Per-ticker summary for all 16 universe tickers (MSTR permanently visible with status='no_data')."""
    rows: List[Dict[str, Any]] = []
    for t in tickers:
        g_all = legs[legs["ticker"] == t]
        g_p = g_all[g_all["paired_date"]]
        g_s = g_all[~g_all["paired_date"]]
        tw_p = int(g_p["week_wednesday"].nunique()) if len(g_p) else 0
        tw_s = int(g_s["week_wednesday"].nunique()) if len(g_s) else 0
        tw_tot = int(g_all["week_wednesday"].nunique()) if len(g_all) else 0
        rec: Dict[str, Any] = {
            "ticker": t,
            "cohort": "SPY" if t == dd.REFERENCE else dd.COHORT_OF[t],
            "is_reference": t == dd.REFERENCE,
            "dividend_class": m2a.DIVIDEND_CLASS_OF[t],
            "status": "ok" if len(g_all) else "no_data",
            "n_legs_total": int(len(g_all)),
            "n_legs_paired": int(len(g_p)),
            "n_legs_single": int(len(g_s)),
            "n_weeks_total": tw_tot,
            "n_weeks_paired": tw_p,
            "n_weeks_single": tw_s,
        }
        # Paired-week means (ticker-week = mean of call and put)
        if len(g_p):
            tw_means = g_p.groupby("week_wednesday", sort=True)
            for arm in PRIMARY_ARMS:
                rec[f"paired_mae_{arm}_bps"] = float(tw_means[f"AE_{arm}"].mean().mean())
            for est in PRIMARY_ESTIMANDS:
                rec[f"paired_mean_{est}_bps"] = float(tw_means[est].mean().mean())
        else:
            for arm in PRIMARY_ARMS:
                rec[f"paired_mae_{arm}_bps"] = None
            for est in PRIMARY_ESTIMANDS:
                rec[f"paired_mean_{est}_bps"] = None
        rec["exploratory"] = True
        rows.append(rec)
    return pd.DataFrame(rows)


def build_spotlight_cells(legs: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Explicit AMD (>=60% and overall) and COIN (40-60%, >=60%, and overall) sparse cells per docs/oe21_spec.md §5."""
    specs = [
        ("AMD", "at_least_60pct"),
        ("AMD", "all"),
        ("COIN", "40_to_60pct"),
        ("COIN", "at_least_60pct"),
        ("COIN", "all"),
    ]
    rows: List[Dict[str, Any]] = []
    for ticker, bucket in specs:
        g_all = legs[legs["ticker"] == ticker]
        if bucket != "all":
            g_all = g_all[g_all["vol_bucket"] == bucket]
        g_p = g_all[g_all["paired_date"]]
        g_s = g_all[~g_all["paired_date"]]
        tw_p = int(g_p["week_wednesday"].nunique()) if len(g_p) else 0
        tw_s = int(g_s["week_wednesday"].nunique()) if len(g_s) else 0
        tw_tot = int(g_all["week_wednesday"].nunique()) if len(g_all) else 0
        n_st = 1 if tw_p > 0 else 0
        flags = m1d.sparsity_flags(n_st, tw_p, tw_p, 1.0 if tw_p > 0 else None, tw_p if tw_p > 0 else None)
        rec: Dict[str, Any] = {
            "ticker": ticker,
            "vol_bucket": bucket,
            "n_weeks_paired": tw_p,
            "n_weeks_single_leg": tw_s,
            "n_weeks_total": tw_tot,
            "n_legs_paired": int(len(g_p)),
            "n_legs_total": int(len(g_all)),
            "flags": ";".join(flags),
        }
        if len(g_p):
            tw_m = g_p.groupby("week_wednesday", sort=True)
            for arm in PRIMARY_ARMS:
                rec[f"paired_mae_{arm}_bps"] = float(tw_m[f"AE_{arm}"].mean().mean())
            for est in PRIMARY_ESTIMANDS:
                rec[f"paired_mean_{est}_bps"] = float(tw_m[est].mean().mean())
        else:
            for arm in PRIMARY_ARMS:
                rec[f"paired_mae_{arm}_bps"] = None
            for est in PRIMARY_ESTIMANDS:
                rec[f"paired_mean_{est}_bps"] = None
        rec["exploratory"] = True
        rows.append(rec)
    return pd.DataFrame(rows), rows


def build_loso_table(grid: OE21Grid, estimands: Sequence[str] = ("INT", "INT_94", "V_A")) -> pd.DataFrame:
    """Leave-one-stock-out sensitivity on primary paired weeks across equity cohorts."""
    rows: List[Dict[str, Any]] = []
    for cohort in ("combined_15", "original_9", "additional_6"):
        cm_base = grid.cohort_mask(cohort) & grid.paired
        contrib_tickers = [
            t for t in COHORT_TICKERS[cohort]
            if t in grid.tickers and np.any(cm_base & (grid.t == grid.tickers.index(t)))
        ]
        for est in estimands:
            full_cell = analyse_cell(grid, est, cm_base, (PRIMARY_BLOCK,))
            full_est = full_cell["inference"]["equal_stock"][PRIMARY_BLOCK]["estimate"]
            for omitted in ["none"] + contrib_tickers:
                if omitted == "none":
                    mask = cm_base
                    rem = list(contrib_tickers)
                else:
                    om_idx = grid.tickers.index(omitted)
                    mask = cm_base & (grid.t != om_idx)
                    rem = [t for t in contrib_tickers if t != omitted]
                cell = analyse_cell(grid, est, mask, (PRIMARY_BLOCK,))
                inf = cell["inference"]["equal_stock"][PRIMARY_BLOCK]
                val = inf["estimate"]
                rows.append({
                    "estimand": est,
                    "cohort": cohort,
                    "sample": "paired",
                    "omitted_ticker": omitted,
                    "n_contributing_stocks": cell["n_contributing_stocks"],
                    "remaining_tickers": ",".join(rem),
                    "n_ticker_weeks": cell["n_ticker_weeks"],
                    "estimate_bps": val,
                    "delta_vs_full_bps": (val - full_est) if (val is not None and full_est is not None) else None,
                    "ci95_low": inf["ci95_low"],
                    "ci95_high": inf["ci95_high"],
                    "bootstrap_se": inf["bootstrap_se"],
                    "p_two_sided": inf["p_two_sided"],
                    "block_L": PRIMARY_BLOCK,
                    "B_valid": inf["B_valid"],
                    "exploratory": True,
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 8. End-to-end orchestration & deterministic writer
# --------------------------------------------------------------------------------------
@dataclass
class OE21Output:
    legs: pd.DataFrame
    decision_table: pd.DataFrame
    groupings: pd.DataFrame
    arm_diagnostics: pd.DataFrame
    ticker_summary: pd.DataFrame
    spotlight_cells: pd.DataFrame
    loso_int: pd.DataFrame
    block_sensitivity: pd.DataFrame
    attrition: pd.DataFrame
    summary: Dict[str, Any]


def run_study(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    bridge: BatchPricerBridge,
    source: str,
    series: Optional[oe21fx.OE21SeriesBundle] = None,
    tickers: Optional[Sequence[str]] = None,
    weeks: Optional[Sequence[str]] = None,
    resamples: int = BOOT_RESAMPLES,
    enforce_reconciliation: bool = False,
    enforce_anchors: bool = False,
    run_causality_audit: bool = True,
    extra_provenance: Optional[Dict[str, Any]] = None,
) -> OE21Output:
    """Run the complete OE-21 matched 2x2 experiment with all guards, anchors, groupings, and audits."""
    tickers_l = list(tickers) if tickers is not None else list(dd.ALL_TICKERS)
    if "MSTR" not in tickers_l:
        tickers_l.append("MSTR")
    weeks_l = list(weeks) if weeks is not None else [r["week_wednesday"].isoformat() for r in ms.weekly_schedule()]
    n_sub_before = int(getattr(bridge, "n_subprocesses", 0))
    n_batches_before = int(getattr(bridge, "n_batches", 0))
    n_reqs_before = int(getattr(bridge, "n_requests", 0))

    # Step 1: strict 6-part join & reconciliation
    joined, recon, attrition = strict_join_m2a_m2b(df_a, df_b, enforce_reconciliation=enforce_reconciliation)

    # Step 2: matched 2x2 arms + bitwise pricer guards + causal vol recomputation guard
    legs, guards = compute_arms_and_guards(joined, bridge, series=series, steps=STEPS_PRIMARY)

    # Step 3: future-data mutation test & power check (in memory)
    causality_audit: Dict[str, Any]
    if run_causality_audit and series is not None:
        sample_ts = [t for t in ("SPY", "KO", "NVDA", "AMD") if t in series.adj_bars and t in series.raw_bars]
        causality_audit = run_future_data_mutation_test(joined, series, bridge, sample_tickers=sample_ts or None)
    else:
        causality_audit = {"status": "skipped", "reason": "disabled_or_no_series"}

    # Step 4: grid, §7 frozen anchors, decision table, groupings, diagnostics, spotlight, LOSO
    grid = build_grid(legs, tickers_l, weeks_l, resamples=resamples)
    anchors = verify_frozen_anchors(grid, enforce_full_cache_values=enforce_anchors)
    decision_df, block_sens_df, decision_json, holm_json = build_decision_and_sensitivity(grid)
    groupings_df, single_leg_json = build_groupings(grid)
    arm_diag_df = build_arm_diagnostics_table(legs)
    ticker_df = build_ticker_summary(legs, tickers_l)
    spotlight_df, spotlight_list = build_spotlight_cells(legs)
    loso_df = build_loso_table(grid)

    pricer_prov = dict(bridge.provenance())
    if "n_subprocesses" in pricer_prov:
        pricer_prov["n_subprocesses"] = int(getattr(bridge, "n_subprocesses", 0)) - n_sub_before
    if "n_batches" in pricer_prov:
        pricer_prov["n_batches"] = int(getattr(bridge, "n_batches", 0)) - n_batches_before
    if "n_requests" in pricer_prov:
        pricer_prov["n_requests"] = int(getattr(bridge, "n_requests", 0)) - n_reqs_before
    prov: Dict[str, Any] = {
        "spec": SPEC_REF,
        "pricer": pricer_prov,
        "series_file_hashes": dict(sorted(series.file_hashes.items())) if series is not None else {},
    }
    if getattr(bridge, "binary", None) is not None and Path(bridge.binary).is_file():
        prov["pricer_binary_sha256"] = m2a.sha256_file(bridge.binary)
    if extra_provenance:
        prov.update(extra_provenance)

    summary: Dict[str, Any] = {
        "benchmark_label": BENCHMARK_LABEL,
        "source": source,
        "exploratory": True,
        "promotion_of_097_authorized": False,
        "config": {
            "steps_primary": STEPS_PRIMARY,
            "bootstrap_resamples": int(resamples),
            "bootstrap_seed": int(BOOT_SEED),
            "primary_block_L": int(PRIMARY_BLOCK),
            "sensitivity_blocks_L": list(SENSITIVITY_BLOCKS),
            "p_value_sidedness": "two_sided_only",
            "lambda_primary_experiment": 0.97,
            "lambda_anchor": 0.94,
            "lambda_policy": "fixed_0.97_uniform_all_tickers_including_SPY_never_ewma_pre",
            "alpha_holm_informational": ALPHA,
        },
        "provenance": prov,
        "reconciliation": recon,
        "attrition": attrition.to_dict(orient="records"),
        "regression_guards": guards,
        "causality_audit": causality_audit,
        "frozen_anchors": anchors,
        "decision_table": decision_json,
        "holm_informational": holm_json,
        "sensitivity_single_leg": single_leg_json,
        "spotlight_cells": spotlight_list,
        "loso_int_combined_15": loso_df[(loso_df["cohort"] == "combined_15") & (loso_df["estimand"] == "INT")].to_dict(orient="records"),
        "sealed_prospective_protocol": {
            **SEALED_PROSPECTIVE_PROTOCOL,
            "sha256_verified_at_runtime": True,
            "verified_digest": verify_sealed_protocol_s8(),
        },
        "limitations": LIMITATIONS,
    }

    return OE21Output(
        legs=legs,
        decision_table=decision_df,
        groupings=groupings_df,
        arm_diagnostics=arm_diag_df,
        ticker_summary=ticker_df,
        spotlight_cells=spotlight_df,
        loso_int=loso_df,
        block_sensitivity=block_sens_df,
        attrition=attrition,
        summary=summary,
    )


def write_outputs(out: OE21Output, output_dir: Path | str) -> Dict[str, Path]:
    """Write all CSVs and ``summary_metrics.json`` deterministically (LF newlines, sorted keys, finite JSON)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "oe21_leg_results.csv": out.legs,
        "oe21_decision_table.csv": out.decision_table,
        "oe21_groupings.csv": out.groupings,
        "oe21_arm_diagnostics.csv": out.arm_diagnostics,
        "oe21_ticker_summary.csv": out.ticker_summary,
        "oe21_spotlight_cells.csv": out.spotlight_cells,
        "oe21_loso_int.csv": out.loso_int,
        "oe21_block_sensitivity.csv": out.block_sensitivity,
        "oe21_attrition.csv": out.attrition,
    }
    written: Dict[str, Path] = {}
    for fname, df in frames.items():
        p = out_dir / fname
        p.write_text(df.to_csv(index=False, lineterminator="\n"), encoding="utf-8", newline="\n")
        written[fname] = p
    p_js = out_dir / "summary_metrics.json"
    js_text = json.dumps(_clean_json(out.summary), indent=2, sort_keys=True, allow_nan=False) + "\n"
    p_js.write_text(js_text, encoding="utf-8", newline="\n")
    written["summary_metrics.json"] = p_js
    return written


# --------------------------------------------------------------------------------------
# 9. CLI entry point
# --------------------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OE-21 Matched 2x2 Exercise x Volatility Study (Exploratory Reanalysis)")
    p.add_argument("--offline-fixture", action="store_true", help="Run on synthetic offline fixture (no private cache)")
    p.add_argument("--use-stub", action="store_true", help="Use pure-Python StubBatchBridge (offline fixture only)")
    p.add_argument("--m2a-csv", type=str, default=str(Path("..") / "repo" / "outputs" / "m2a" / "m2a_leg_results.csv"))
    p.add_argument("--m2b-csv", type=str, default=str(Path("..") / "repo-m2b" / "outputs" / "m2b" / "m2b_contract_results.csv"))
    p.add_argument("--data-dir", type=str, default=str(Path("..") / "repo" / "data" / "raw"))
    p.add_argument("--pricer-bin", type=str, default=None, help="Path to bsm_pricer_cli executable")
    p.add_argument("--output-dir", type=str, default=str(Path("outputs") / "oe21"))
    p.add_argument("--bootstrap-resamples", type=int, default=BOOT_RESAMPLES)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.offline_fixture:
        if args.use_stub:
            if args.pricer_bin is not None:
                raise ValueError("--use-stub cannot be combined with explicit --pricer-bin")
            bridge: BatchPricerBridge = m2afx.StubBatchBridge()
        elif args.pricer_bin is not None:
            # Explicit --pricer-bin must fail loudly if invalid (never silently fall back to StubBatchBridge).
            bridge = BatchPricerBridge(args.pricer_bin)
        else:
            try:
                bridge = BatchPricerBridge(None)
            except PricerError:
                bridge = m2afx.StubBatchBridge()
        fx = oe21fx.build_offline_fixture(bridge=bridge)
        out = run_study(
            fx.m2a_df,
            fx.m2b_df,
            bridge=bridge,
            source=oe21fx.SOURCE,
            series=fx.series,
            tickers=list(dd.ALL_TICKERS),
            weeks=fx.weeks,
            resamples=int(args.bootstrap_resamples),
            enforce_reconciliation=False,
            enforce_anchors=False,
            run_causality_audit=True,
            extra_provenance={"fixture_warning": oe21fx.WARNING},
        )
    else:
        if args.use_stub:
            raise ValueError("--use-stub is forbidden on cached market data; use the compiled C++ bsm_pricer_cli binary")
        m2a_path = Path(args.m2a_csv)
        m2b_path = Path(args.m2b_csv)
        data_dir = Path(args.data_dir)
        for p in (m2a_path, m2b_path):
            if not p.is_file():
                raise FileNotFoundError(f"required input CSV missing: {p}")
        if not data_dir.is_dir():
            raise FileNotFoundError(f"required data directory missing: {data_dir}")
        bridge = BatchPricerBridge(args.pricer_bin)
        df_a = _read_csv_exact(m2a_path)
        df_b = _read_csv_exact(m2b_path)
        series = load_cached_series(data_dir, dd.ALL_TICKERS)
        out = run_study(
            df_a,
            df_b,
            bridge=bridge,
            source="cached_m2a_m2b",
            series=series,
            tickers=list(dd.ALL_TICKERS),
            resamples=int(args.bootstrap_resamples),
            enforce_reconciliation=True,
            enforce_anchors=True,
            run_causality_audit=True,
            extra_provenance={
                "m2a_csv_sha256": m2a.sha256_file(m2a_path),
                "m2b_csv_sha256": m2a.sha256_file(m2b_path),
            },
        )

    write_outputs(out, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
