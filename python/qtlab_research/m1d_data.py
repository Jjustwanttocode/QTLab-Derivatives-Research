"""Data access for the M1D extreme-volatility extension study (cache / local files / offline fixture).

Only *loads and normalises* data; no look-ahead logic lives here (see ``m1d_extreme_vol_study``).

Universe (frozen in ``docs/m1d_spec.md``)::

    original_9   NVDA MSFT AAPL | PG KO PEP | JNJ MRK ABBV   (retained M1C equities, cache under ``m1c/``)
    additional_6 AMD TSLA COIN PLTR MSTR MARA                (group "Extension", cache under ``m1d/``)
    combined_15  original_9 + additional_6
    reference    SPY                                         (M1B files; never part of an equity cohort / bucket)

Cache layout under ``--data-dir`` (default ``data/raw``)::

    m1c/options/<T>_options_2024_2025.(parquet|csv)               # original_9   (``--options-dir`` overrides for all)
    m1c/<T>_1Day_*_adj-raw_*.json, m1c/<T>_1Day_*_adj-all_*.json
    m1c/corporate_actions_2021_2026.json                          # original_9 corporate actions
    m1d/options/<T>_options_2024_2025.(parquet|csv)               # additional_6
    m1d/<T>_1Day_*_adj-raw_*.json, m1d/<T>_1Day_*_adj-all_*.json
    m1d/corporate_actions_m1d_2021_2026.json                      # additional_6 (merged with the m1c file if present)
    us_treasury_par_yields_2023_2025.csv, SPY_* , options_dataset_hist/   # reused from M1B / M1C exactly as in M1C

Splits come from ``forward_splits`` / ``reverse_splits`` / ``splits`` / ``unit_splits`` / ``stock_splits`` **and**
``stock_dividends`` (``new_rate / old_rate`` when both exist, else ``1 + rate``: a 9-for-1 stock dividend ``rate = 9`` is a
10x forward split, e.g. MSTR on 2024-08-08).  Identical ``(ex_date, ratio)`` splits listed under several keys / files are
de-duplicated.

A ticker whose files are absent is kept (``options=None`` / ``bars=None`` plus a note) so every requested ticker stays
visible in coverage and ticker-summary tables.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from . import m1b_data as md
from . import m1c_data as cd
from .m1b_data import DataError
from .m1c_data import M1CInputs, TickerInputs

REFERENCE = cd.REFERENCE
ORIGINAL_9: List[str] = list(cd.STOCKS)
ADDITIONAL_6: List[str] = ["AMD", "TSLA", "COIN", "PLTR", "MSTR", "MARA"]
COMBINED_15: List[str] = ORIGINAL_9 + ADDITIONAL_6
ALL_TICKERS: List[str] = COMBINED_15 + [REFERENCE]
EXTENSION_GROUP = "Extension"
REFERENCE_GROUP = cd.REFERENCE_SECTOR
COHORTS: Dict[str, List[str]] = {"additional_6": ADDITIONAL_6, "original_9": ORIGINAL_9, "combined_15": COMBINED_15}
COHORT_ORDER: Tuple[str, ...] = ("additional_6", "original_9", "combined_15")
GROUP_OF: Dict[str, str] = dict(cd.SECTOR_OF)
GROUP_OF.update({t: EXTENSION_GROUP for t in ADDITIONAL_6})
COHORT_OF: Dict[str, str] = {**{t: "original_9" for t in ORIGINAL_9}, **{t: "additional_6" for t in ADDITIONAL_6},
                             REFERENCE: "reference"}

M1C_SUBDIR = cd.M1C_SUBDIR
M1D_SUBDIR = "m1d"
OPTIONS_SUBDIR = cd.OPTIONS_SUBDIR
M1C_CORP_ACTIONS_NAME = cd.CORP_ACTIONS_NAME
M1D_CORP_ACTIONS_NAME = "corporate_actions_m1d_2021_2026.json"
SPLIT_KINDS = cd.SPLIT_KINDS
STOCK_DIVIDEND_KINDS = ("stock_dividends",)
SPLIT_COLUMNS = ["ex_date", "old_rate", "new_rate", "ratio"]


def subdir_of(ticker: str) -> str:
    """Cache sub-directory of a ticker: ``m1d`` for the Extension tickers, ``m1c`` for the retained nine."""
    return M1D_SUBDIR if ticker in ADDITIONAL_6 else M1C_SUBDIR


def parse_tickers(text: Optional[str]) -> List[str]:
    """``"NVDA,spy"`` -> ``["NVDA", "SPY"]`` (default: all 16); unknown tickers raise ``DataError``."""
    if not text:
        return list(ALL_TICKERS)
    out: List[str] = []
    for tok in str(text).split(","):
        t = tok.strip().upper()
        if not t:
            continue
        if t not in GROUP_OF:
            raise DataError(f"unknown ticker {t!r}; M1D universe is {ALL_TICKERS}")
        if t not in out:
            out.append(t)
    if not out:
        raise DataError("--tickers selected no tickers")
    return out


# --------------------------------------------------------------------------------------
# Corporate actions: cash dividends, splits AND stock dividends (+ cross-key / cross-file de-duplication)
# --------------------------------------------------------------------------------------
def _action_container(obj: Any, symbol: str) -> Any:
    if isinstance(obj, dict):
        if isinstance(obj.get(symbol), dict):
            obj = obj[symbol]
        return obj.get("corporate_actions", obj)
    return obj


def _is_stock_dividend_item(item: Dict[str, Any]) -> bool:
    kind = str(item.get("type", item.get("corporate_action_type", item.get("kind", "")))).lower()
    return "stock_dividend" in kind or "stock dividend" in kind


def stock_dividend_ratio(item: Dict[str, Any], symbol: str = "?") -> Tuple[float, float, float]:
    """``(old_rate, new_rate, ratio)`` of a stock dividend: ``new/old`` when present, else ``1 + rate`` (9-for-1 -> 10x)."""
    new, old = item.get("new_rate"), item.get("old_rate")
    if new is not None and old is not None:
        new, old = float(new), float(old)
    else:
        rate = item.get("rate")
        if rate is None:
            raise DataError(f"stock dividend for {symbol} on {item.get('ex_date')} has neither new_rate/old_rate nor rate")
        new, old = 1.0 + float(rate), 1.0
    if not (math.isfinite(new) and math.isfinite(old) and new > 0 and old > 0):
        raise DataError(f"invalid stock-dividend rates for {symbol} on {item.get('ex_date')}: new={new}, old={old}")
    return old, new, new / old


def dedupe_splits(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate split frames, drop identical ``(ex_date, ratio)`` duplicates (any listing key / file), sort by date."""
    parts = [f for f in frames if f is not None and len(f)]
    if not parts:
        return pd.DataFrame(columns=SPLIT_COLUMNS)
    df = pd.concat(parts, ignore_index=True)
    key = df["ratio"].astype(float).round(9)
    df = df.assign(_k=key).drop_duplicates(["ex_date", "_k"], keep="first").drop(columns="_k")
    return df.sort_values("ex_date", kind="mergesort").reset_index(drop=True)[SPLIT_COLUMNS]


def parse_corporate_actions(obj: Any, symbol: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Corporate-actions JSON -> ``(dividends(ex_date, amount), splits(ex_date, old_rate, new_rate, ratio))``.

    Same accepted shapes as ``m1c_data.parse_corporate_actions`` plus ``stock_dividends`` lists (symbol-keyed dicts and
    ``{"corporate_actions": ...}`` wrappers included; flat lists mark stock dividends with ``type="stock_dividend"``).
    Identical ``(ex_date, ratio)`` splits that appear under several keys are returned once.
    """
    symbol = symbol.upper()
    sd_items: List[Dict[str, Any]] = []
    if isinstance(obj, list):
        flat = [i for i in obj if isinstance(i, dict)]
        sd_items = [i for i in flat if _is_stock_dividend_item(i) and cd._matches_symbol(i, symbol)]
        base_obj: Any = [i for i in flat if not _is_stock_dividend_item(i)]
    else:
        base_obj = obj
        sd_items = cd._kind_items(_action_container(obj, symbol), STOCK_DIVIDEND_KINDS, symbol)
    dividends, splits = cd.parse_corporate_actions(base_obj, symbol)
    rows = []
    for it in sd_items:
        ex = it.get("ex_date") or it.get("process_date")
        if ex is None:
            continue
        old, new, ratio = stock_dividend_ratio(it, symbol)
        rows.append({"ex_date": dt.date.fromisoformat(str(ex)[:10]), "old_rate": old, "new_rate": new, "ratio": ratio})
    sd = pd.DataFrame(rows, columns=SPLIT_COLUMNS)
    return dividends, dedupe_splits([splits, sd])


def merge_corporate_actions(parts: Sequence[Tuple[pd.DataFrame, pd.DataFrame]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Merge ``(dividends, splits)`` parsed from several files (identical rows de-duplicated)."""
    divs = [d for d, _ in parts if len(d)]
    if len(parts) == 1:                       # single file: dividends untouched (bit-identical to M1C)
        dv = parts[0][0]
    elif divs:
        dv = pd.concat(divs, ignore_index=True).drop_duplicates(["ex_date", "amount"]).sort_values("ex_date", kind="mergesort")
        dv = dv.reset_index(drop=True)
    else:
        dv = pd.DataFrame(columns=["ex_date", "amount"])
    return dv, dedupe_splits([s for _, s in parts])


# --------------------------------------------------------------------------------------
# Cache discovery
# --------------------------------------------------------------------------------------
def corporate_action_paths(data_dir: Path, ticker: str) -> List[Path]:
    """Corporate-action files consulted for ``ticker`` (original_9: m1c file; additional_6: m1c then m1d file)."""
    m1c = data_dir / M1C_SUBDIR / M1C_CORP_ACTIONS_NAME
    m1d = data_dir / M1D_SUBDIR / M1D_CORP_ACTIONS_NAME
    return [m1c, m1d] if ticker in ADDITIONAL_6 else [m1c]


def pick_ticker_bars(data_dir: Path, ticker: str, adjustment: str) -> Optional[Path]:
    """Cached bars JSON for ``ticker`` / ``adjustment`` (``raw`` / ``all``) or ``None``; SPY reuses the M1B files."""
    if ticker == REFERENCE:
        return cd.pick_ticker_bars(data_dir, ticker, adjustment)
    base = data_dir / subdir_of(ticker)
    cands = sorted(base.glob(f"{ticker}_1Day_*_adj-{adjustment}_*.json")) if base.is_dir() else []
    if not cands:
        return None
    sip = [c for c in cands if "_sip_" in c.name]
    return (sip or cands)[-1]


def default_options_dir(data_dir: Path, ticker: str) -> Path:
    return data_dir / subdir_of(ticker) / OPTIONS_SUBDIR


def load_ticker_inputs(ticker: str, data_dir: Path, needed_dates: Sequence[dt.date],
                       options_dir: Optional[Path] = None) -> TickerInputs:
    """Load everything cached for one ticker; absent pieces are recorded in ``notes`` (never raised)."""
    data_dir = Path(data_dir)
    if ticker == REFERENCE:      # SPY: identical loading path as M1C (M1B archive, SPY bars/dividends, m1c corp file)
        ca = data_dir / M1C_SUBDIR / M1C_CORP_ACTIONS_NAME
        return cd.load_ticker_inputs(ticker, data_dir, needed_dates, options_dir,
                                     md.load_json(ca) if ca.is_file() else None)
    ti = TickerInputs(ticker=ticker, sector=GROUP_OF[ticker])
    opt_path = cd.pick_ticker_options(data_dir, ticker, options_dir if options_dir is not None
                                      else default_options_dir(data_dir, ticker))
    if opt_path is None:
        ti.notes.append("options_cache_missing")
    else:
        ti.options, used = md.load_options(opt_path, needed_dates)
        ti.files.extend(used)
    for adj, attr in (("raw", "raw_bars"), ("all", "adj_bars")):
        p = pick_ticker_bars(data_dir, ticker, adj)
        if p is None:
            ti.notes.append(f"bars_adj_{adj}_missing")
            continue
        df, _meta = md.load_bars_json(p)
        setattr(ti, attr, df)
        ti.files.append(str(p))
    parts = []
    for path in corporate_action_paths(data_dir, ticker):
        if path.is_file():
            parts.append(parse_corporate_actions(md.load_json(path), ticker))
            ti.files.append(str(path))
    if parts:
        ti.dividends, ti.splits = merge_corporate_actions(parts)
    else:
        ti.notes.append("corporate_actions_missing")
    return ti


def load_inputs(data_dir: Path | str, tickers: Sequence[str], needed_dates: Sequence[dt.date],
                options_dir: Optional[Path | str] = None) -> M1CInputs:
    """Assemble :class:`M1CInputs` (reused container) from the cache layout in the module docstring."""
    data_dir = Path(data_dir)
    odir = Path(options_dir) if options_dir else None
    treasury_path = data_dir / md.TREASURY_NAME
    treasury = md.load_treasury_csv(treasury_path)
    out: Dict[str, TickerInputs] = {t: load_ticker_inputs(t, data_dir, needed_dates, odir) for t in tickers}
    ca_files = sorted({str(p) for t in tickers for p in corporate_action_paths(data_dir, t) if p.is_file()})
    files = [str(treasury_path)] + ca_files
    for ti in out.values():
        files.extend(ti.files)
    prov = {"input_files": {f: cd.md_sha256(Path(f)) for f in sorted(set(files)) if Path(f).is_file()},
            "corporate_actions_files": ca_files, "options_dir_override": str(odir) if odir else None,
            "cache_layout": {"original_9": M1C_SUBDIR, "additional_6": M1D_SUBDIR, "reference": "M1B files in data-dir"}}
    return M1CInputs(out, treasury, prov)
