"""OE-30: Offline Chain Eligibility Report.

Implements the frozen specification in ``docs/oe30_spec.md`` (task ``OE-30`` / ``OE-30-BLD``)
using frozen M1B/M1C/M1D helpers verbatim and the compiled C++17 ``bsm_pricer_cli --batch-stdin``
binary (with ``oe10.v1`` identifiability diagnostics) through :class:`BatchPricerBridge`.

Key guarantees:
  * Every loaded row (63,362 across 14 cached stocks; MSTR permanently visible as ``no_data``)
    reaches exactly one terminal state in the ordered 11-stage funnel (Stages 0..10 + ``retained``).
  * Reuses ``m1b_data.load_options``, ``m1c_data.standard_ticker_chain``,
    ``m1c_data.duplicate_key_rows``, ``m1b_quotes_study.quote_reasons``, and M1D as-of inputs /
    ``verify_split_basis`` verbatim.
  * Never reads vendor IV/Greeks (``vol, delta, gamma, theta, vega, rho``) past ``load_options``.
  * Preserves unknown metadata verbatim (``quote_size="unknown"``, ``last_quote_time="unknown"``,
    ``quote_age_seconds=None``, ``quote_freshness_status="unknown"``).
  * Reports each new stage (4..10) separately as a "would-exclude" / flag count on the frozen
    pass-quote base (48,135 on the full cache), and reconciles §3 baseline census counts exactly.
  * Enforces §6 held-out strike feasibility with the exact arithmetic identity
    ``n_holdout_strikes == (len(P) - 4) // 3 >= 1`` (>= 2 legs) and ``n_train_strikes >= 6``
    for ``|P| >= 7`` (with ``>= 2`` paired strikes strictly below and ``>= 2`` strictly above ``S_d``),
    plus ``reliable U weak`` sensitivity counts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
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
from .pricer_bridge import BatchPricerBridge, iv_outcome, iv_request

# --------------------------------------------------------------------------------------
# Frozen specification constants (docs/oe30_spec.md)
# --------------------------------------------------------------------------------------
SPEC_REF = "docs/oe30_spec.md"
STEPS_IV = 500
INTRINSIC_TOL_REL = 1e-12
STALE_SPOT_MOVE_THRESHOLD = 0.02
FEASIBLE_MIN_PAIRED = 7
FEASIBLE_MIN_EACH_SIDE = 2

QUOTE_PRECEDENCE: Tuple[str, ...] = (
    "non_finite_quote",
    "bid_not_positive",
    "ask_not_above_bid",
    "midpoint_below_0.10",
    "relative_spread_above_25pct",
    "size_below_1",
)

# Frozen §3 baseline census targets on the 14-stock cached archive (MSTR = no_data)
CENSUS_TARGETS: Dict[str, Any] = {
    "n_tickers_with_files": 14,
    "mstr_status": "no_data",
    "n_rows_loaded": 63362,
    "n_excluded_other_symbol": 0,
    "n_excluded_adjusted_or_other_root": 0,
    "n_rows_standard": 63362,
    "n_duplicate_key_rows": 0,
    "n_quote_pass": 48135,
    "n_quote_bid_not_positive": 3885,
    "n_quote_ask_not_above_bid": 2,
    "n_quote_mid_below_010_only": 158,
    "n_quote_mid_and_spread": 1359,
    "n_quote_spread_only": 9823,
    "n_ticker_dates": 1187,
    "n_ticker_date_expiries": 1629,
    "max_raw_expiries_per_date": 2,
    "n_expiries_ge5_each_side": 1592,
    "ticker_dates_by_ge5_expiries": {"0": 15, "1": 752, "2": 420},
    "per_ticker_loaded": {
        "AAPL": 5388, "ABBV": 4760, "JNJ": 4598, "KO": 4640, "MRK": 4540, "MSFT": 5798,
        "NVDA": 5304, "PEP": 4788, "PG": 4400, "AMD": 4712, "COIN": 2062, "MARA": 3282,
        "PLTR": 3422, "TSLA": 5668,
    },
}


class CensusReconciliationError(ValueError):
    """Raised when the frozen §3 census reconciliation fails on the cached archive."""


@dataclass
class TickerChainSource:
    """In-memory inputs for one ticker (used by both cached archive loader and offline fixture)."""

    ticker: str
    options_path: Optional[Path]
    options_sha256: Optional[str]
    options_df: Optional[pd.DataFrame]
    raw_bars: Optional[pd.DataFrame]
    dividends: pd.DataFrame
    splits: pd.DataFrame


@dataclass
class OE30Inputs:
    tickers: List[str]
    sources: Dict[str, TickerChainSource]
    treasury: pd.DataFrame
    source_label: str
    file_hashes: Dict[str, str]


@dataclass
class OE30Output:
    ledger: pd.DataFrame
    funnel: pd.DataFrame
    coverage: pd.DataFrame
    reconciliation: Dict[str, Any]
    summary_md: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _first_quote_reason(reasons: Sequence[str]) -> str:
    for code in QUOTE_PRECEDENCE:
        if code in reasons:
            return code
    return reasons[0]


# --------------------------------------------------------------------------------------
# 1. Read-only cached archive loader (reusing M1B/M1C/M1D loaders verbatim)
# --------------------------------------------------------------------------------------
def load_cached_oe30_inputs(
    data_dir: Path | str,
    tickers: Optional[Sequence[str]] = None,
) -> OE30Inputs:
    """Load the 15-equity (14 cached + MSTR no_data) archive read-only via frozen loaders."""
    data_dir = Path(data_dir)
    req_tickers = list(tickers) if tickers is not None else list(dd.COMBINED_15)
    treasury_path = data_dir / md.TREASURY_NAME
    if not treasury_path.is_file():
        raise FileNotFoundError(f"cached Treasury CSV missing: {treasury_path}")
    treasury = md.load_treasury_csv(treasury_path)
    file_hashes: Dict[str, str] = {str(treasury_path): _sha256_file(treasury_path)}

    sources: Dict[str, TickerChainSource] = {}
    for t in req_tickers:
        odir = dd.default_options_dir(data_dir, t)
        opt_path = cd.pick_ticker_options(data_dir, t, odir)
        opt_df: Optional[pd.DataFrame] = None
        opt_hash: Optional[str] = None
        if opt_path is not None and opt_path.is_file():
            opt_df, _ = md.load_options(opt_path)
            opt_hash = _sha256_file(opt_path)
            file_hashes[str(opt_path)] = opt_hash

        p_raw = dd.pick_ticker_bars(data_dir, t, "raw")
        raw_df: Optional[pd.DataFrame] = None
        if p_raw is not None and p_raw.is_file():
            raw_df, _ = md.load_bars_json(p_raw)
            raw_df = raw_df.sort_values("session_date", kind="mergesort").reset_index(drop=True)
            file_hashes[str(p_raw)] = _sha256_file(p_raw)

        parts = []
        for p_ca in dd.corporate_action_paths(data_dir, t):
            if p_ca.is_file():
                file_hashes[str(p_ca)] = _sha256_file(p_ca)
                parts.append(dd.parse_corporate_actions(md.load_json(p_ca), t))
        if parts:
            divs, spls = dd.merge_corporate_actions(parts)
        else:
            divs = pd.DataFrame(columns=["ex_date", "amount"])
            spls = pd.DataFrame(columns=dd.SPLIT_COLUMNS)

        sources[t] = TickerChainSource(
            ticker=t,
            options_path=opt_path,
            options_sha256=opt_hash,
            options_df=opt_df,
            raw_bars=raw_df,
            dividends=divs,
            splits=spls,
        )

    return OE30Inputs(
        tickers=req_tickers,
        sources=sources,
        treasury=treasury,
        source_label="cached_archive",
        file_hashes=file_hashes,
    )


# --------------------------------------------------------------------------------------
# 2. Held-out strike feasibility rule (§6 + Lead's exact arithmetic identity)
# --------------------------------------------------------------------------------------
def evaluate_slice_feasibility(strikes: Sequence[float], spot: Optional[float]) -> Dict[str, Any]:
    """Classify a sorted paired-strike set ``P`` into ``feasible`` / ``thin`` / ``empty`` per §6.

    Feasible iff ``|P| >= 7`` AND ``>= 2`` strikes strictly below ``spot`` AND ``>= 2`` strictly above.
    Wing policy: keep 2 outermost strikes on each side in training; hold out 0-based interior
    indices ``2, 5, 8, ...`` -> ``n_holdout_strikes == (len(P) - 4) // 3 >= 1`` (>= 2 legs) and
    ``n_train_strikes >= 6``.
    """
    p_sorted = sorted(float(x) for x in set(strikes))
    n_p = len(p_sorted)
    if n_p == 0:
        return {
            "status": "empty",
            "holdout_feasible": False,
            "n_paired_strikes": 0,
            "n_below_spot": 0,
            "n_above_spot": 0,
            "n_holdout_strikes": 0,
            "n_holdout_legs": 0,
            "n_train_strikes": 0,
            "holdout_strikes": [],
        }
    if spot is None or not math.isfinite(float(spot)) or float(spot) <= 0.0:
        return {
            "status": "thin",
            "holdout_feasible": False,
            "n_paired_strikes": n_p,
            "n_below_spot": 0,
            "n_above_spot": 0,
            "n_holdout_strikes": 0,
            "n_holdout_legs": 0,
            "n_train_strikes": n_p,
            "holdout_strikes": [],
        }
    s_val = float(spot)
    n_below = sum(1 for k in p_sorted if k < s_val)
    n_above = sum(1 for k in p_sorted if k > s_val)
    feasible = (n_p >= FEASIBLE_MIN_PAIRED) and (n_below >= FEASIBLE_MIN_EACH_SIDE) and (n_above >= FEASIBLE_MIN_EACH_SIDE)
    if not feasible:
        return {
            "status": "thin",
            "holdout_feasible": False,
            "n_paired_strikes": n_p,
            "n_below_spot": n_below,
            "n_above_spot": n_above,
            "n_holdout_strikes": 0,
            "n_holdout_legs": 0,
            "n_train_strikes": n_p,
            "holdout_strikes": [],
        }
    interior = p_sorted[2:-2]
    holdout = [interior[i] for i in range(2, len(interior), 3)]
    n_hold = len(holdout)
    n_train = n_p - n_hold
    # Lead's exact arithmetic invariant: (len(P) - 4) // 3 >= 1 strike (>= 2 legs) and >= 6 train strikes
    assert n_hold == (n_p - 4) // 3 and n_hold >= 1, f"holdout arithmetic invariant broken: |P|={n_p}, n_hold={n_hold}"
    assert n_train >= 6, f"train strike count invariant broken: |P|={n_p}, n_train={n_train}"
    return {
        "status": "feasible",
        "holdout_feasible": True,
        "n_paired_strikes": n_p,
        "n_below_spot": n_below,
        "n_above_spot": n_above,
        "n_holdout_strikes": n_hold,
        "n_holdout_legs": 2 * n_hold,
        "n_train_strikes": n_train,
        "holdout_strikes": holdout,
    }


# --------------------------------------------------------------------------------------
# 3. Deterministic parallel chunked IV execution via BatchPricerBridge
# --------------------------------------------------------------------------------------
def _run_iv_chunked(
    requests: Sequence[Dict[str, Any]],
    pricer_bin: Path | str,
    chunk_size: int = 1000,
    workers: int = 1,
) -> List[Dict[str, Any]]:
    """Run ``requests`` through ``BatchPricerBridge`` in bounded chunks; deterministic order preserved."""
    total = len(requests)
    if total == 0:
        return []
    w_req = max(1, int(workers))
    eff_chunk = min(int(chunk_size), max(1, math.ceil(total / w_req)))
    chunks = [list(requests[i: i + eff_chunk]) for i in range(0, total, eff_chunk)]

    def _run_one(chunk: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        bridge = BatchPricerBridge(pricer_bin)
        return bridge.run(chunk, raise_on_error=False)

    w_eff = max(1, min(w_req, len(chunks)))
    if w_eff == 1:
        out: List[Dict[str, Any]] = []
        for ch in chunks:
            out.extend(_run_one(ch))
        return out

    out_par: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=w_eff) as pool:
        for res_chunk in pool.map(_run_one, chunks):
            out_par.extend(res_chunk)
    return out_par


# --------------------------------------------------------------------------------------
# 4. Split-basis evaluation helper on (ticker, date) reusing m1d.verify_split_basis
# --------------------------------------------------------------------------------------
def _check_date_split_basis(
    chain_d: pd.DataFrame,
    spot: float,
    d: dt.date,
    rate_r: float,
    future_split_ratios: Sequence[float],
) -> Dict[str, Any]:
    """Run frozen ``m1d.verify_split_basis`` on the date's ATM option pair (M1D selection, general fallback)."""
    sel = ms.select_contracts(chain_d, spot, d)
    if sel["expiry"] is not None and sel["strike"] is not None:
        call_leg = sel["legs"].get("call") or {}
        put_leg = sel["legs"].get("put") or {}
        c_mid = (
            0.5 * (call_leg["bid"] + call_leg["ask"])
            if call_leg.get("present") and not call_leg.get("reasons")
            else None
        )
        p_mid = (
            0.5 * (put_leg["bid"] + put_leg["ask"])
            if put_leg.get("present") and not put_leg.get("reasons")
            else None
        )
        t_years = ms.expiry_years(d, sel["expiry"])
        return m1d.verify_split_basis(spot, float(sel["strike"]), c_mid, p_mid, t_years, rate_r, future_split_ratios)

    # General fallback when no expiry lies in [21, 45] DTE (e.g. synthetic fixtures or non-schedule dates)
    work = chain_d[chain_d["strike"].notna()].copy()
    if len(work) == 0:
        return {"status": "no_strikes_on_date", "flagged": False}
    work["dte"] = [(e - d).days for e in work["expiry"]]
    pos_dte = work[work["dte"] >= 1]
    use = pos_dte if len(pos_dte) else work
    use = use.assign(_k=use["strike"].round(6))
    # Pick expiry closest to 30 DTE (tie-break by earliest expiry)
    expiries = sorted(use["expiry"].unique(), key=lambda e: (abs((e - d).days - ms.DTE_TARGET), e))
    exp = expiries[0]
    g_e = use[use["expiry"] == exp]
    # Pick strike closest to spot
    k_vals = sorted(set(float(k) for k in g_e["_k"]))
    k_atm = min(k_vals, key=lambda k: (abs(k - spot), k))
    sub = g_e[g_e["_k"] == k_atm]
    c_rows, p_rows = sub[sub["cp"] == "call"], sub[sub["cp"] == "put"]
    c_mid = p_mid = None
    if len(c_rows) == 1 and not ms.quote_reasons(c_rows["bid"].iloc[0], c_rows["ask"].iloc[0], None):
        c_mid = 0.5 * (float(c_rows["bid"].iloc[0]) + float(c_rows["ask"].iloc[0]))
    if len(p_rows) == 1 and not ms.quote_reasons(p_rows["bid"].iloc[0], p_rows["ask"].iloc[0], None):
        p_mid = 0.5 * (float(p_rows["bid"].iloc[0]) + float(p_rows["ask"].iloc[0]))
    t_years = max(ms.expiry_years(d, exp), 1.0 / 365.0)
    return m1d.verify_split_basis(spot, k_atm, c_mid, p_mid, t_years, rate_r, future_split_ratios)


# --------------------------------------------------------------------------------------
# 5. Core OE-30 11-stage funnel, Stage 10 IV + diagnostics, coverage & reconciliation
# --------------------------------------------------------------------------------------
def run_chain_report(
    inputs: OE30Inputs,
    pricer_bin: Optional[Path | str] = None,
    run_stage10_iv: bool = True,
    enforce_census: bool = False,
    chunk_size: int = 1000,
    workers: int = 1,
) -> OE30Output:
    """Execute the complete OE-30 11-stage eligibility report."""
    treasury = inputs.treasury.sort_values("date", kind="mergesort").reset_index(drop=True)
    ledger_rows: List[Dict[str, Any]] = []

    # Census accumulators (§3)
    census_loaded = census_other_sym = census_adj_root = census_std = census_dup = 0
    census_q_pass = 0
    census_q_combos: Dict[str, int] = {}
    census_td = census_tde = census_ge5 = 0
    census_max_exp_per_date = 0
    census_td_hist: Dict[int, int] = {0: 0, 1: 0, 2: 0}
    census_per_ticker: Dict[str, int] = {}
    n_tickers_with_files = 0
    mstr_status = "no_data"

    # Separate "would-exclude" / flag counters on the frozen Stage-3 pass-quote base (§4 line 70)
    would_exclude_on_pass_quote: Dict[str, int] = {
        "stage4_missing_asof_input": 0,
        "stage5_split_basis": 0,
        "stage6_expiry_out_of_range": 0,
        "stage7_mid_below_american_intrinsic": 0,
        "stage8_flag_stale_looking": 0,
        "stage9_flag_unpaired_strike": 0,
        "stage10_iv_mid_not_ok": 0,
        "stage10_iv_unidentified": 0,
        "stage10_flag_iv_weak": 0,
        "stage10_flag_iv_bid_or_ask_not_ok": 0,
    }

    for ticker in inputs.tickers:
        src = inputs.sources.get(ticker)
        if src is None or src.options_df is None or len(src.options_df) == 0:
            if ticker == "MSTR":
                mstr_status = "no_data"
            continue
        if ticker == "MSTR":
            mstr_status = "present"
        n_tickers_with_files += 1

        df = src.options_df.reset_index(drop=True).copy()
        n_rows = len(df)
        census_per_ticker[ticker] = n_rows

        # Stage 1: verbatim m1c_data.standard_ticker_chain
        std_df, std_counts = cd.standard_ticker_chain(df, ticker)
        census_loaded += std_counts["n_option_rows_loaded"]
        census_other_sym += std_counts["n_excluded_other_symbol"]
        census_adj_root += std_counts["n_excluded_adjusted_or_other_root"]
        census_std += std_counts["n_option_rows_standard"]

        # Exact per-row Stage 1 classification matching standard_ticker_chain
        stage1_state: List[Optional[str]] = [None] * n_rows
        has_sym = "symbol" in df.columns
        has_cid = "contract_id" in df.columns
        c_other = c_adj = 0
        for i in range(n_rows):
            if has_sym and df["symbol"].iloc[i] != ticker:
                stage1_state[i] = "excluded:other_symbol"
                c_other += 1
            elif has_cid:
                rt = md.contract_root(df["contract_id"].iloc[i])
                if rt is not None and rt != ticker:
                    stage1_state[i] = "excluded:adjusted_or_other_root"
                    c_adj += 1
        assert c_other == std_counts["n_excluded_other_symbol"]
        assert c_adj == std_counts["n_excluded_adjusted_or_other_root"]

        # Stage 2: verbatim m1c_data.duplicate_key_rows on standard rows
        n_dup_t = cd.duplicate_key_rows(std_df)
        census_dup += n_dup_t
        std_indices = [i for i in range(n_rows) if stage1_state[i] is None]
        dup_mask_std = (
            std_df.assign(_k=std_df["strike"].round(6)).duplicated(["date", "expiry", "_k", "cp"], keep=False).to_numpy(dtype=bool)
            if len(std_df) else np.zeros(0, dtype=bool)
        )
        assert int(dup_mask_std.sum()) == n_dup_t
        is_dup = [False] * n_rows
        for pos_s, orig_i in enumerate(std_indices):
            is_dup[orig_i] = bool(dup_mask_std[pos_s])

        # Stage 3: verbatim m1b_quotes_study.quote_reasons on standard rows
        has_size_col = "size" in df.columns
        q_reasons_all: List[List[str]] = [[] for _ in range(n_rows)]
        q_pass_std = [False] * len(std_indices)
        for pos_s, orig_i in enumerate(std_indices):
            b_val = df["bid"].iloc[orig_i]
            a_val = df["ask"].iloc[orig_i]
            s_val = df["size"].iloc[orig_i] if has_size_col else None
            if s_val is not None and pd.isna(s_val):
                s_val = None
            rs = ms.quote_reasons(b_val, a_val, s_val)
            q_reasons_all[orig_i] = rs
            if not is_dup[orig_i]:
                k_combo = "PASS" if not rs else "+".join(rs)
                census_q_combos[k_combo] = census_q_combos.get(k_combo, 0) + 1
                if not rs:
                    census_q_pass += 1
                    q_pass_std[pos_s] = True

        # Census date/expiry stats on standard rows (matching §3 author census)
        std_work = std_df.copy()
        std_work["_q_pass"] = q_pass_std
        census_td += int(std_work["date"].nunique())
        census_tde += int(std_work.groupby(["date", "expiry"]).ngroups)
        for d_val, g_d in std_work.groupby("date"):
            n_exp_d = int(g_d["expiry"].nunique())
            census_max_exp_per_date = max(census_max_exp_per_date, n_exp_d)
            ok_exp = 0
            for _, g_e in g_d.groupby("expiry"):
                gp = g_e[g_e["_q_pass"]]
                if int((gp["cp"] == "call").sum()) >= 5 and int((gp["cp"] == "put").sum()) >= 5:
                    ok_exp += 1
            census_ge5 += ok_exp
            census_td_hist[ok_exp] = census_td_hist.get(ok_exp, 0) + 1

        # Precompute per-date as-of inputs (Stage 4) & split basis (Stage 5)
        raw_map: Dict[dt.date, float] = (
            {r.session_date: float(r.close) for r in src.raw_bars.itertuples(index=False)}
            if src.raw_bars is not None and len(src.raw_bars) else {}
        )
        splits_sorted = src.splits.sort_values("ex_date", kind="mergesort") if len(src.splits) else src.splits
        split_dates = list(splits_sorted["ex_date"]) if len(splits_sorted) else []
        split_ratios = [float(r) for r in splits_sorted["ratio"]] if len(splits_sorted) else []

        date_asof: Dict[dt.date, Dict[str, Any]] = {}
        std_by_date = {k: g for k, g in std_df.groupby("date")} if len(std_df) else {}
        for d_val in sorted(set(df["date"])):
            spot = raw_map.get(d_val)
            spot_ok = spot is not None and math.isfinite(float(spot)) and float(spot) > 0.0
            rate = ms.lagged_treasury_rate(treasury, d_val)
            rate_ok = bool(rate.get("ok"))
            q_val: Optional[float] = None
            q_ok = False
            if spot_ok:
                div = st.normalised_ttm_dividends(src.dividends, src.splits, d_val)
                q_cand = math.log(1.0 + float(div["total"]) / float(spot))
                if math.isfinite(q_cand):
                    q_val = q_cand
                    q_ok = True
            asof_ok = spot_ok and rate_ok and q_ok
            miss_reasons: List[str] = []
            if not spot_ok:
                miss_reasons.append("raw_spot_close_missing")
            if not rate_ok:
                miss_reasons.append(str(rate.get("reason") or "treasury_rate_unavailable"))
            if not q_ok:
                miss_reasons.append("div_yield_unavailable")

            basis_flagged = False
            basis_status = "not_checked_missing_asof"
            if asof_ok and d_val in std_by_date:
                assert spot is not None
                fut_ratios = [r for r, xd in zip(split_ratios, split_dates) if xd > d_val]
                basis = _check_date_split_basis(std_by_date[d_val], float(spot), d_val, float(rate["r"]), fut_ratios)
                basis_flagged = bool(basis.get("flagged", False))
                basis_status = str(basis.get("status", ""))
            date_asof[d_val] = {
                "ok": asof_ok,
                "miss_reasons": miss_reasons,
                "spot": float(spot) if spot_ok else None,
                "rate_r": float(rate["r"]) if rate_ok else None,
                "rate_obs_date": rate["obs_date"].isoformat() if rate_ok and rate.get("obs_date") else None,
                "div_yield_q": q_val,
                "split_basis_flagged": basis_flagged,
                "split_basis_status": basis_status,
            }

        # Precompute Stage 8 stale-looking map per contract (expiry, round(strike,6), cp) across sorted dates
        stale_indices: set[int] = set()
        contract_hist: Dict[Tuple[dt.date, float, str], List[Tuple[dt.date, int, float, float]]] = {}
        for orig_i in std_indices:
            if is_dup[orig_i] or q_reasons_all[orig_i]:
                continue
            d_val = df["date"].iloc[orig_i]
            e_val = df["expiry"].iloc[orig_i]
            k_val = round(float(df["strike"].iloc[orig_i]), 6)
            cp_val = str(df["cp"].iloc[orig_i])
            b_val = float(df["bid"].iloc[orig_i])
            a_val = float(df["ask"].iloc[orig_i])
            contract_hist.setdefault((e_val, k_val, cp_val), []).append((d_val, orig_i, b_val, a_val))
        for _, obs_list in contract_hist.items():
            obs_list.sort(key=lambda x: (x[0], x[1]))
            for j in range(1, len(obs_list)):
                d_prev, _, b_prev, a_prev = obs_list[j - 1]
                d_cur, idx_cur, b_cur, a_cur = obs_list[j]
                s_prev = date_asof[d_prev]["spot"]
                s_cur = date_asof[d_cur]["spot"]
                if (
                    b_cur == b_prev
                    and a_cur == a_prev
                    and s_prev is not None
                    and s_cur is not None
                    and s_prev > 0.0
                    and abs(s_cur - s_prev) / s_prev >= STALE_SPOT_MOVE_THRESHOLD
                ):
                    stale_indices.add(idx_cur)

        # Evaluate Stages 1..7 per row & accumulate separate would-exclude counts on Stage-3 pass base
        pass_s7_keys: set[Tuple[dt.date, dt.date, float, str]] = set()
        pass_q_keys: set[Tuple[dt.date, dt.date, float, str]] = set()
        row_stage_info: List[Dict[str, Any]] = []

        for i in range(n_rows):
            d_val = df["date"].iloc[i]
            e_val = df["expiry"].iloc[i]
            k_val = float(df["strike"].iloc[i])
            k_rnd = round(k_val, 6)
            cp_val = str(df["cp"].iloc[i])
            b_raw = df["bid"].iloc[i]
            a_raw = df["ask"].iloc[i]
            b_f = float(b_raw) if pd.notna(b_raw) and math.isfinite(float(b_raw)) else None
            a_f = float(a_raw) if pd.notna(a_raw) and math.isfinite(float(a_raw)) else None
            mid_f = 0.5 * (b_f + a_f) if (b_f is not None and a_f is not None) else None
            asof = date_asof[d_val]
            spot = asof["spot"]
            r_val = asof["rate_r"]
            q_val = asof["div_yield_q"]
            dte = (e_val - d_val).days
            t_years = ms.expiry_years(d_val, e_val)

            # Intrinsic check (Stage 7)
            intr: Optional[float] = None
            below_intr = False
            if spot is not None and mid_f is not None:
                intr = max(spot - k_val, 0.0) if cp_val == "call" else max(k_val - spot, 0.0)
                below_intr = mid_f < intr - INTRINSIC_TOL_REL * max(spot, k_val)

            # Determine ordered terminal state through Stage 7
            term: Optional[str] = None
            full_reasons: List[str] = []
            if stage1_state[i] is not None:
                term = stage1_state[i]
                full_reasons.append(term)
            elif is_dup[i]:
                term = "excluded:duplicate_key"
                full_reasons.append(term)
            elif q_reasons_all[i]:
                first_r = _first_quote_reason(q_reasons_all[i])
                term = f"excluded:quote:{first_r}"
                full_reasons.extend(q_reasons_all[i])
            else:
                # Row is in the frozen Stage-3 pass-quote base! Record independent would-exclude counts
                pass_q_keys.add((d_val, e_val, k_rnd, cp_val))
                if not asof["ok"]:
                    would_exclude_on_pass_quote["stage4_missing_asof_input"] += 1
                if asof["ok"] and asof["split_basis_flagged"]:
                    would_exclude_on_pass_quote["stage5_split_basis"] += 1
                if dte < 1 or t_years <= 0.0:
                    would_exclude_on_pass_quote["stage6_expiry_out_of_range"] += 1
                if below_intr:
                    would_exclude_on_pass_quote["stage7_mid_below_american_intrinsic"] += 1
                if i in stale_indices:
                    would_exclude_on_pass_quote["stage8_flag_stale_looking"] += 1

                # Ordered Stages 4..7 precedence
                if not asof["ok"]:
                    term = "excluded:missing_asof_input"
                    full_reasons.extend(asof["miss_reasons"])
                elif asof["split_basis_flagged"]:
                    term = "excluded:split_basis"
                    full_reasons.append(asof["split_basis_status"])
                elif dte < 1 or t_years <= 0.0:
                    term = "excluded:expiry_out_of_range"
                    full_reasons.append(f"dte={dte}")
                elif below_intr:
                    term = "excluded:mid_below_american_intrinsic"
                    full_reasons.append("mid_below_american_intrinsic")
                else:
                    pass_s7_keys.add((d_val, e_val, k_rnd, cp_val))

            s_raw = df["size"].iloc[i] if has_size_col else None
            q_size = "unknown" if (s_raw is None or pd.isna(s_raw)) else str(s_raw)
            row_stage_info.append({
                "ticker": ticker,
                "source_file": src.options_path.name if src.options_path else "synthetic_in_memory",
                "source_sha256": src.options_sha256 or "",
                "date": d_val.isoformat(),
                "expiry": e_val.isoformat(),
                "strike": k_val,
                "strike_key": k_rnd,
                "cp": cp_val,
                "bid": b_f,
                "ask": a_f,
                "mid": mid_f,
                "quote_size": q_size,
                "last_quote_time": "unknown",
                "quote_age_seconds": None,
                "quote_freshness_status": "unknown",
                "dte_days": int(dte),
                "T_years": float(t_years),
                "spot": spot,
                "rate_r": r_val,
                "div_yield_q": q_val,
                "split_basis_status": asof["split_basis_status"],
                "passed_frozen_quote_filter": (stage1_state[i] is None) and (not is_dup[i]) and (not q_reasons_all[i]),
                "terminal_state": term,
                "full_reasons": ";".join(full_reasons),
                "quote_reasons_all": ";".join(q_reasons_all[i]),
                "flag_stale_looking": i in stale_indices,
                "flag_unpaired_strike": False,
                "iv_mid": None,
                "iv_mid_reason": None,
                "iv_mid_identifiability": None,
                "iv_mid_flags": "",
                "iv_bid": None,
                "iv_bid_reason": None,
                "iv_ask": None,
                "iv_ask_reason": None,
                "iv_band_width_volpts": None,
                "flags_list": [],
            })

        # Stage 9 unpaired_strike flag (and independent would-flag on pass-quote base)
        for rec in row_stage_info:
            d_val = dt.date.fromisoformat(rec["date"])
            e_val = dt.date.fromisoformat(rec["expiry"])
            opp = "put" if rec["cp"] == "call" else "call"
            if rec["passed_frozen_quote_filter"]:
                if (d_val, e_val, rec["strike_key"], opp) not in pass_q_keys:
                    would_exclude_on_pass_quote["stage9_flag_unpaired_strike"] += 1
            if rec["terminal_state"] is None:
                if rec["flag_stale_looking"]:
                    rec["flags_list"].append("flag:stale_looking")
                if (d_val, e_val, rec["strike_key"], opp) not in pass_s7_keys:
                    rec["flag_unpaired_strike"] = True
                    rec["flags_list"].append("flag:unpaired_strike")

        ledger_rows.extend(row_stage_info)

    # ----------------------------------------------------------------------------------
    # Stage 10: American IV (N=500) + oe10.v1 diagnostics on rows passing Stages 1..7
    # ----------------------------------------------------------------------------------
    s7_indices = [i for i, r in enumerate(ledger_rows) if r["terminal_state"] is None]
    if run_stage10_iv and s7_indices:
        if pricer_bin is None:
            from .pricer_bridge import find_pricer_binary
            pricer_bin = find_pricer_binary(None, required=True)
        assert pricer_bin is not None

        # Pass 10a: mid IV with diagnostics=True
        mid_reqs = [
            iv_request(
                "american",
                ledger_rows[i]["cp"],
                ledger_rows[i]["spot"],
                ledger_rows[i]["strike"],
                ledger_rows[i]["T_years"],
                ledger_rows[i]["rate_r"],
                ledger_rows[i]["div_yield_q"],
                ledger_rows[i]["mid"],
                steps=STEPS_IV,
                diagnostics=True,
            )
            for i in s7_indices
        ]
        mid_resps = _run_iv_chunked(mid_reqs, pricer_bin, chunk_size=chunk_size, workers=workers)

        retained_indices: List[int] = []
        for idx, resp in zip(s7_indices, mid_resps):
            rec = ledger_rows[idx]
            if not resp.get("ok"):
                code = str(resp.get("error_code", "PRICER_ERROR"))
                rec["iv_mid_reason"] = code
                rec["terminal_state"] = f"excluded:iv_mid:{code}"
                rec["full_reasons"] = ";".join(x for x in (rec["full_reasons"], rec["terminal_state"]) if x)
                would_exclude_on_pass_quote["stage10_iv_mid_not_ok"] += 1
                continue
            out_m = iv_outcome(resp)
            diag = out_m.get("diagnostics") or {}
            ident = str(diag.get("identifiability", "not_applicable"))
            d_flags = diag.get("flags") or []
            rec["iv_mid_reason"] = out_m["reason_code"]
            rec["iv_mid_identifiability"] = ident
            rec["iv_mid_flags"] = ";".join(str(f) for f in d_flags)
            if not out_m["ok"]:
                rec["terminal_state"] = f"excluded:iv_mid:{out_m['reason_code']}"
                rec["full_reasons"] = ";".join(x for x in (rec["full_reasons"], rec["terminal_state"]) if x)
                would_exclude_on_pass_quote["stage10_iv_mid_not_ok"] += 1
                continue
            rec["iv_mid"] = float(out_m["iv"])
            if ident == "unidentified":
                rec["terminal_state"] = "excluded:iv_unidentified"
                rec["full_reasons"] = ";".join(x for x in (rec["full_reasons"], "excluded:iv_unidentified") if x)
                would_exclude_on_pass_quote["stage10_iv_unidentified"] += 1
                continue
            if ident == "weak":
                rec["flags_list"].append("flag:iv_weak")
                would_exclude_on_pass_quote["stage10_flag_iv_weak"] += 1
            rec["terminal_state"] = "retained"
            retained_indices.append(idx)

        # Pass 10b: bid & ask IV (diagnostics=False) on retained rows for band width & bid/ask flag
        if retained_indices:
            ba_reqs: List[Dict[str, Any]] = []
            for idx in retained_indices:
                r = ledger_rows[idx]
                base_args = ("american", r["cp"], r["spot"], r["strike"], r["T_years"], r["rate_r"], r["div_yield_q"])
                ba_reqs.append(iv_request(*base_args, r["bid"], steps=STEPS_IV, diagnostics=False))
                ba_reqs.append(iv_request(*base_args, r["ask"], steps=STEPS_IV, diagnostics=False))
            ba_resps = _run_iv_chunked(ba_reqs, pricer_bin, chunk_size=chunk_size, workers=workers)
            for pos_r, idx in enumerate(retained_indices):
                rec = ledger_rows[idx]
                rb = ba_resps[2 * pos_r]
                ra = ba_resps[2 * pos_r + 1]
                ob = iv_outcome(rb) if rb.get("ok") else {"ok": False, "iv": None, "reason_code": str(rb.get("error_code", "PRICER_ERROR"))}
                oa = iv_outcome(ra) if ra.get("ok") else {"ok": False, "iv": None, "reason_code": str(ra.get("error_code", "PRICER_ERROR"))}
                rec["iv_bid_reason"] = ob["reason_code"]
                rec["iv_ask_reason"] = oa["reason_code"]
                if ob["ok"]:
                    rec["iv_bid"] = float(ob["iv"])
                if oa["ok"]:
                    rec["iv_ask"] = float(oa["iv"])
                if ob["ok"] and oa["ok"]:
                    rec["iv_band_width_volpts"] = 100.0 * (float(oa["iv"]) - float(ob["iv"]))
                else:
                    bad_code = ob["reason_code"] if not ob["ok"] else oa["reason_code"]
                    rec["flags_list"].append(f"flag:iv_bid_or_ask_not_ok:{bad_code}")
                    would_exclude_on_pass_quote["stage10_flag_iv_bid_or_ask_not_ok"] += 1
    else:
        for idx in s7_indices:
            ledger_rows[idx]["terminal_state"] = "retained"

    # Finalize flags string & build deterministic sorted ledger DataFrame
    for rec in ledger_rows:
        rec["flags"] = ";".join(rec.pop("flags_list"))

    ledger_cols = [
        "ticker", "source_file", "source_sha256", "date", "expiry", "strike", "cp",
        "bid", "ask", "mid", "quote_size", "last_quote_time", "quote_age_seconds", "quote_freshness_status",
        "dte_days", "T_years", "spot", "rate_r", "div_yield_q", "split_basis_status",
        "passed_frozen_quote_filter", "terminal_state", "full_reasons", "quote_reasons_all",
        "flag_stale_looking", "flag_unpaired_strike", "flags",
        "iv_mid", "iv_mid_reason", "iv_mid_identifiability", "iv_mid_flags",
        "iv_bid", "iv_bid_reason", "iv_ask", "iv_ask_reason", "iv_band_width_volpts",
    ]
    ledger_df = pd.DataFrame(ledger_rows)[ledger_cols] if ledger_rows else pd.DataFrame(columns=ledger_cols)
    if len(ledger_df):
        ledger_df = ledger_df.sort_values(
            ["ticker", "date", "expiry", "strike", "cp", "terminal_state"], kind="mergesort"
        ).reset_index(drop=True)

    # ----------------------------------------------------------------------------------
    # Funnel table (counts per stage x ticker + TOTAL, plus MSTR no_data)
    # ----------------------------------------------------------------------------------
    all_states = sorted(set(ledger_df["terminal_state"])) if len(ledger_df) else []
    funnel_rows: List[Dict[str, Any]] = []
    for t in inputs.tickers:
        sub = ledger_df[ledger_df["ticker"] == t]
        if len(sub) == 0:
            funnel_rows.append({
                "ticker": t, "status": "no_data", "n_loaded": 0, "n_frozen_pass_quote": 0,
                "n_retained": 0, "n_excluded_total": 0,
                **{st_name: 0 for st_name in all_states},
            })
            continue
        vc = sub["terminal_state"].value_counts().to_dict()
        n_ret = int(vc.get("retained", 0))
        funnel_rows.append({
            "ticker": t,
            "status": "ok",
            "n_loaded": int(len(sub)),
            "n_frozen_pass_quote": int(sub["passed_frozen_quote_filter"].sum()),
            "n_retained": n_ret,
            "n_excluded_total": int(len(sub) - n_ret),
            **{st_name: int(vc.get(st_name, 0)) for st_name in all_states},
        })
    vc_all = ledger_df["terminal_state"].value_counts().to_dict() if len(ledger_df) else {}
    n_ret_all = int(vc_all.get("retained", 0))
    funnel_rows.append({
        "ticker": "TOTAL",
        "status": "total",
        "n_loaded": int(len(ledger_df)),
        "n_frozen_pass_quote": int(ledger_df["passed_frozen_quote_filter"].sum()) if len(ledger_df) else 0,
        "n_retained": n_ret_all,
        "n_excluded_total": int(len(ledger_df) - n_ret_all),
        **{st_name: int(vc_all.get(st_name, 0)) for st_name in all_states},
    })
    funnel_df = pd.DataFrame(funnel_rows)

    # ----------------------------------------------------------------------------------
    # Coverage & §6 held-out strike feasibility per (ticker, date, expiry)
    # ----------------------------------------------------------------------------------
    cov_rows: List[Dict[str, Any]] = []
    if len(ledger_df):
        std_mask = ~ledger_df["terminal_state"].isin(["excluded:other_symbol", "excluded:adjusted_or_other_root"])
        std_l = ledger_df[std_mask]
        for (t, d_s, e_s), g in std_l.groupby(["ticker", "date", "expiry"], sort=True):
            spot_v = g["spot"].dropna().iloc[0] if g["spot"].notna().any() else None
            g_q = g[g["passed_frozen_quote_filter"]]
            g_ret = g[g["terminal_state"] == "retained"]
            g_rel = g_ret[g_ret["iv_mid_identifiability"] == "reliable"] if run_stage10_iv else g_ret
            g_rw = g_ret[g_ret["iv_mid_identifiability"].isin(["reliable", "weak"])] if run_stage10_iv else g_ret

            c_rel = set(g_rel[g_rel["cp"] == "call"]["strike"].round(6))
            p_rel = set(g_rel[g_rel["cp"] == "put"]["strike"].round(6))
            paired_rel = sorted(c_rel & p_rel)

            c_rw = set(g_rw[g_rw["cp"] == "call"]["strike"].round(6))
            p_rw = set(g_rw[g_rw["cp"] == "put"]["strike"].round(6))
            paired_rw = sorted(c_rw & p_rw)

            f_rel = evaluate_slice_feasibility(paired_rel, spot_v)
            f_rw = evaluate_slice_feasibility(paired_rw, spot_v)

            bw = g_ret["iv_band_width_volpts"].dropna().to_numpy(dtype=float)
            cov_rows.append({
                "ticker": t,
                "date": d_s,
                "expiry": e_s,
                "dte_days": int(g["dte_days"].iloc[0]),
                "spot": float(spot_v) if spot_v is not None else None,
                "raw_call_strikes": int(g[g["cp"] == "call"]["strike"].round(6).nunique()),
                "raw_put_strikes": int(g[g["cp"] == "put"]["strike"].round(6).nunique()),
                "pass_quote_call_strikes": int(g_q[g_q["cp"] == "call"]["strike"].round(6).nunique()),
                "pass_quote_put_strikes": int(g_q[g_q["cp"] == "put"]["strike"].round(6).nunique()),
                "retained_legs": int(len(g_ret)),
                "iv_reliable_legs": int(len(g_rel)),
                "iv_weak_legs": int((g_ret["iv_mid_identifiability"] == "weak").sum()) if run_stage10_iv else 0,
                "band_width_median_volpts": float(np.median(bw)) if len(bw) else None,
                "band_width_p95_volpts": float(np.percentile(bw, 95)) if len(bw) else None,
                "paired_reliable_strikes": f_rel["n_paired_strikes"],
                "n_below_spot_reliable": f_rel["n_below_spot"],
                "n_above_spot_reliable": f_rel["n_above_spot"],
                "holdout_strikes_reliable": f_rel["n_holdout_strikes"],
                "holdout_legs_reliable": f_rel["n_holdout_legs"],
                "train_strikes_reliable": f_rel["n_train_strikes"],
                "feasibility_reliable": f_rel["status"],
                "holdout_feasible": f_rel["holdout_feasible"],
                "paired_reliable_or_weak_strikes": f_rw["n_paired_strikes"],
                "holdout_strikes_reliable_or_weak": f_rw["n_holdout_strikes"],
                "feasibility_reliable_or_weak": f_rw["status"],
                "holdout_feasible_reliable_or_weak": f_rw["holdout_feasible"],
            })
    cov_df = pd.DataFrame(cov_rows)

    # ----------------------------------------------------------------------------------
    # Census reconciliation JSON (§3) + Stage 10 & feasibility summary
    # ----------------------------------------------------------------------------------
    observed_census: Dict[str, Any] = {
        "n_tickers_with_files": int(n_tickers_with_files),
        "mstr_status": mstr_status,
        "n_rows_loaded": int(census_loaded),
        "n_excluded_other_symbol": int(census_other_sym),
        "n_excluded_adjusted_or_other_root": int(census_adj_root),
        "n_rows_standard": int(census_std),
        "n_duplicate_key_rows": int(census_dup),
        "n_quote_pass": int(census_q_pass),
        "n_quote_bid_not_positive": int(census_q_combos.get("bid_not_positive", 0)),
        "n_quote_ask_not_above_bid": int(census_q_combos.get("ask_not_above_bid", 0)),
        "n_quote_mid_below_010_only": int(census_q_combos.get("midpoint_below_0.10", 0)),
        "n_quote_mid_and_spread": int(census_q_combos.get("midpoint_below_0.10+relative_spread_above_25pct", 0)),
        "n_quote_spread_only": int(census_q_combos.get("relative_spread_above_25pct", 0)),
        "n_ticker_dates": int(census_td),
        "n_ticker_date_expiries": int(census_tde),
        "max_raw_expiries_per_date": int(census_max_exp_per_date),
        "n_expiries_ge5_each_side": int(census_ge5),
        "ticker_dates_by_ge5_expiries": {str(k): int(v) for k, v in sorted(census_td_hist.items())},
        "per_ticker_loaded": dict(sorted(census_per_ticker.items())),
    }

    mismatches: Dict[str, Any] = {}
    if enforce_census:
        for k, expected in CENSUS_TARGETS.items():
            obs = observed_census.get(k)
            if obs != expected:
                mismatches[k] = {"observed": obs, "expected": expected}
        if mismatches:
            raise CensusReconciliationError(f"§3 census reconciliation failed: {json.dumps(mismatches)}")

    # Aggregate Stage 10 IV & feasibility stats
    ret_df = ledger_df[ledger_df["terminal_state"] == "retained"] if len(ledger_df) else ledger_df
    bw_all = ret_df["iv_band_width_volpts"].dropna().to_numpy(dtype=float) if len(ret_df) else np.zeros(0)
    iv_class_counts = (
        ledger_df["iv_mid_identifiability"].fillna("not_evaluated").value_counts().to_dict()
        if len(ledger_df) else {}
    )
    feas_rel_counts = cov_df["feasibility_reliable"].value_counts().to_dict() if len(cov_df) else {}
    feas_rw_counts = cov_df["feasibility_reliable_or_weak"].value_counts().to_dict() if len(cov_df) else {}
    td_with_feas_rel = int(cov_df.groupby(["ticker", "date"])["holdout_feasible"].any().sum()) if len(cov_df) else 0
    td_with_feas_rw = int(cov_df.groupby(["ticker", "date"])["holdout_feasible_reliable_or_weak"].any().sum()) if len(cov_df) else 0
    td_total_cov = int(cov_df.groupby(["ticker", "date"]).ngroups) if len(cov_df) else 0

    reconciliation: Dict[str, Any] = {
        "spec": SPEC_REF,
        "source": inputs.source_label,
        "enforced": bool(enforce_census),
        "status": "pass" if (not mismatches) else "MISMATCH",
        "observed_census": observed_census,
        "targets": CENSUS_TARGETS if enforce_census else None,
        "mismatches": mismatches,
        "unknown_metadata_note": (
            "Cache has no quote size or timestamp columns; quote_size='unknown', last_quote_time='unknown', "
            "quote_age_seconds=null, quote_freshness_status='unknown'. size_below_1 never fires on this cache."
        ),
        "stage10_iv_mode": {
            "enabled": bool(run_stage10_iv),
            "mid_diagnostics": True,
            "bid_ask_diagnostics": False,
            "steps": STEPS_IV,
            "identifiability_counts": {str(k): int(v) for k, v in sorted(iv_class_counts.items())},
            "retained_band_width_n": int(len(bw_all)),
            "retained_band_width_median_volpts": float(np.median(bw_all)) if len(bw_all) else None,
            "retained_band_width_p95_volpts": float(np.percentile(bw_all, 95)) if len(bw_all) else None,
        },
        "would_exclude_on_frozen_pass_quote_base": would_exclude_on_pass_quote,
        "funnel_terminal_totals": {str(k): int(v) for k, v in sorted(vc_all.items())},
        "feasibility_summary": {
            "reliable": {
                "feasible": int(feas_rel_counts.get("feasible", 0)),
                "thin": int(feas_rel_counts.get("thin", 0)),
                "empty": int(feas_rel_counts.get("empty", 0)),
                "ticker_dates_with_ge1_feasible": td_with_feas_rel,
                "total_ticker_dates": td_total_cov,
                "share_ticker_dates_ge1_feasible": (td_with_feas_rel / td_total_cov) if td_total_cov else None,
            },
            "reliable_or_weak": {
                "feasible": int(feas_rw_counts.get("feasible", 0)),
                "thin": int(feas_rw_counts.get("thin", 0)),
                "empty": int(feas_rw_counts.get("empty", 0)),
                "ticker_dates_with_ge1_feasible": td_with_feas_rw,
                "total_ticker_dates": td_total_cov,
                "share_ticker_dates_ge1_feasible": (td_with_feas_rw / td_total_cov) if td_total_cov else None,
            },
        },
        "file_hashes": dict(sorted(inputs.file_hashes.items())),
    }

    summary_md = _render_summary_md(inputs, funnel_df, cov_df, reconciliation)
    return OE30Output(
        ledger=ledger_df,
        funnel=funnel_df,
        coverage=cov_df,
        reconciliation=reconciliation,
        summary_md=summary_md,
    )


def _render_summary_md(
    inputs: OE30Inputs,
    funnel_df: pd.DataFrame,
    cov_df: pd.DataFrame,
    recon: Dict[str, Any],
) -> str:
    obs = recon["observed_census"]
    fs_rel = recon["feasibility_summary"]["reliable"]
    fs_rw = recon["feasibility_summary"]["reliable_or_weak"]
    ivm = recon["stage10_iv_mode"]
    lines = [
        f"# OE-30 Offline Chain Eligibility Summary (`{inputs.source_label}`)",
        "",
        f"- **Rows loaded:** `{obs['n_rows_loaded']:,}` | **Standard:** `{obs['n_rows_standard']:,}` | **Duplicates:** `{obs['n_duplicate_key_rows']:,}` | **Frozen pass-quote base:** `{obs['n_quote_pass']:,}`",
        f"- **MSTR status:** `{obs['mstr_status']}` (visible in all per-ticker tables)",
        f"- **Unknown metadata:** {recon['unknown_metadata_note']}",
        "",
        "## Terminal Funnel Totals",
        "",
        "| Terminal State | Rows |",
        "| :- | -: |",
    ]
    for k, v in sorted(recon["funnel_terminal_totals"].items()):
        lines.append(f"| `{k}` | {v:,} |")

    lines.extend([
        "",
        "## Separate New-Filter Effects on Frozen Pass-Quote Base",
        "",
        "| New Stage / Flag | Would-Exclude / Flagged Count |",
        "| :- | -: |",
    ])
    for k, v in recon["would_exclude_on_frozen_pass_quote_base"].items():
        lines.append(f"| `{k}` | {v:,} |")

    lines.extend([
        "",
        "## Stage 10 American IV (`N=500`, `oe10.v1`) & Band Width",
        "",
        f"- Identifiability counts: `{json.dumps(ivm['identifiability_counts'], sort_keys=True)}`",
        f"- Retained bid-ask IV band width (vol pts, n={ivm['retained_band_width_n']:,}): "
        f"median = `{ivm['retained_band_width_median_volpts']:.4f}`" if ivm["retained_band_width_median_volpts"] is not None else "- Retained band width: `n/a`",
        f"- Retained bid-ask IV band width p95 (vol pts): `{ivm['retained_band_width_p95_volpts']:.4f}`"
        if ivm["retained_band_width_p95_volpts"] is not None else "",
        "",
        "## Held-Out Strike Feasibility (§6)",
        "",
        f"- **Primary (`reliable`):** feasible = `{fs_rel['feasible']}`, thin = `{fs_rel['thin']}`, empty = `{fs_rel['empty']}` "
        f"({fs_rel['ticker_dates_with_ge1_feasible']}/{fs_rel['total_ticker_dates']} ticker-dates with >=1 feasible expiry)",
        f"- **Sensitivity (`reliable ∪ weak`):** feasible = `{fs_rw['feasible']}`, thin = `{fs_rw['thin']}`, empty = `{fs_rw['empty']}` "
        f"({fs_rw['ticker_dates_with_ge1_feasible']}/{fs_rw['total_ticker_dates']} ticker-dates with >=1 feasible expiry)",
        "",
        "## Per-Ticker Funnel Overview",
        "",
        "| Ticker | Status | Loaded | Frozen Pass-Quote | Retained | Excluded |",
        "| :- | :- | -: | -: | -: | -: |",
    ])
    for r in funnel_df.to_dict(orient="records"):
        lines.append(
            f"| {r['ticker']} | {r['status']} | {int(r['n_loaded']):,} | {int(r['n_frozen_pass_quote']):,} "
            f"| {int(r['n_retained']):,} | {int(r['n_excluded_total']):,} |"
        )
    lines.append("")
    return "\n".join(line for line in lines if line is not None)


def write_outputs(out: OE30Output, out_dir: Path | str) -> Dict[str, Path]:
    """Write all 5 OE-30 outputs deterministically."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}

    p_pq = out_p / "oe30_row_ledger.parquet"
    out.ledger.to_parquet(p_pq, index=False)
    written["oe30_row_ledger.parquet"] = p_pq

    for fname, df in (
        ("oe30_funnel.csv", out.funnel),
        ("oe30_coverage_ticker_date_expiry.csv", out.coverage),
    ):
        p = out_p / fname
        p.write_text(df.to_csv(index=False, lineterminator="\n"), encoding="utf-8", newline="\n")
        written[fname] = p

    p_js = out_p / "oe30_census_reconciliation.json"
    p_js.write_text(json.dumps(out.reconciliation, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    written["oe30_census_reconciliation.json"] = p_js

    p_md = out_p / "oe30_summary.md"
    p_md.write_text(out.summary_md, encoding="utf-8", newline="\n")
    written["oe30_summary.md"] = p_md
    return written


# --------------------------------------------------------------------------------------
# 6. CLI entry point
# --------------------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OE-30 Offline Chain Eligibility Report")
    p.add_argument("--data-dir", type=str, default=str(Path("..") / "repo" / "data" / "raw"))
    p.add_argument("--out", type=str, default=str(Path("outputs") / "oe30"))
    p.add_argument("--pricer-bin", type=str, default=None)
    p.add_argument("--offline-fixture", action="store_true", help="Run on synthetic offline fixture (no private cache)")
    p.add_argument("--chunk-size", type=int, default=1000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--skip-stage10", action="store_true", help="Skip Stage 10 IV inversion (stages 0-9 only)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.offline_fixture:
        from . import oe30_fixture as oe30fx
        inputs = oe30fx.build_offline_inputs(pricer_bin=args.pricer_bin)
        out = run_chain_report(
            inputs,
            pricer_bin=args.pricer_bin,
            run_stage10_iv=not args.skip_stage10,
            enforce_census=False,
            chunk_size=int(args.chunk_size),
            workers=int(args.workers),
        )
    else:
        inputs = load_cached_oe30_inputs(args.data_dir)
        out = run_chain_report(
            inputs,
            pricer_bin=args.pricer_bin,
            run_stage10_iv=not args.skip_stage10,
            enforce_census=True,
            chunk_size=int(args.chunk_size),
            workers=int(args.workers),
        )
    write_outputs(out, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
