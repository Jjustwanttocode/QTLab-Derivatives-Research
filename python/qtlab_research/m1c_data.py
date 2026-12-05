"""Data access for the M1C multi-ticker stock EOD option-quote study (cache / local files / offline fixture).

Only *loads and normalises* data; no look-ahead logic lives here (see ``m1c_stocks_study``).

Cache layout under ``--data-dir`` (default ``data/raw``)::

    m1c/options/<TICKER>_options_2024_2025.(parquet|csv)          # per-ticker EOD chain (``--options-dir`` overrides)
    m1c/<TICKER>_1Day_sip_adj-raw_2023-11-01_2026-01-05.json     # glob fallback  <TICKER>_1Day_*_adj-raw_*.json
    m1c/<TICKER>_1Day_sip_adj-all_2021-09-01_2026-01-05.json     # glob fallback  <TICKER>_1Day_*_adj-all_*.json
    m1c/corporate_actions_2021_2026.json                          # cash_dividends + forward/reverse splits
    us_treasury_par_yields_2023_2025.csv                          # reused from M1B
    options_dataset_hist/, SPY_1Day_*_adj-{raw,all}_*.json, SPY_cash_dividends_2022_2026.json   # reused M1B SPY files

A ticker whose files are absent is kept (with ``options=None`` / ``bars=None`` and a note) so that coverage tables
still list every requested ticker.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from . import m1b_data as md
from .m1b_data import DataError

REFERENCE = "SPY"
SECTORS: Dict[str, List[str]] = {
    "Technology": ["NVDA", "MSFT", "AAPL"],
    "Consumer Staples": ["PG", "KO", "PEP"],
    "Healthcare": ["JNJ", "MRK", "ABBV"],
}
REFERENCE_SECTOR = "Reference"
STOCKS: List[str] = [t for ts in SECTORS.values() for t in ts]
ALL_TICKERS: List[str] = STOCKS + [REFERENCE]
SECTOR_OF: Dict[str, str] = {t: s for s, ts in SECTORS.items() for t in ts}
SECTOR_OF[REFERENCE] = REFERENCE_SECTOR

M1C_SUBDIR = "m1c"
OPTIONS_SUBDIR = "options"
CORP_ACTIONS_NAME = "corporate_actions_2021_2026.json"
OPTIONS_SUFFIXES = (".parquet", ".csv")
SPLIT_KINDS = ("forward_splits", "reverse_splits", "splits", "unit_splits", "stock_splits")
DIVIDEND_KINDS = ("cash_dividends", "dividends")


def parse_tickers(text: Optional[str]) -> List[str]:
    """``"NVDA,spy"`` -> ``["NVDA", "SPY"]`` (default: 9 stocks + SPY); unknown tickers raise ``DataError``."""
    if not text:
        return list(ALL_TICKERS)
    out: List[str] = []
    for tok in str(text).split(","):
        t = tok.strip().upper()
        if not t:
            continue
        if t not in SECTOR_OF:
            raise DataError(f"unknown ticker {t!r}; M1C universe is {ALL_TICKERS}")
        if t not in out:
            out.append(t)
    if not out:
        raise DataError("--tickers selected no tickers")
    return out


# --------------------------------------------------------------------------------------
# Standard-contract filtering
# --------------------------------------------------------------------------------------
def standard_ticker_chain(frame: pd.DataFrame, ticker: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Keep only standard-root contracts of ``ticker``; returns ``(chain, excluded_counts)``.

    ``symbol == ticker`` when a symbol column exists; the OCC root parsed from ``contract_id`` must equal ``ticker``
    when parseable (``1NVDA...`` adjusted roots are excluded).  Rows are counted, never silently dropped.
    """
    n = int(len(frame))
    keep = pd.Series(True, index=frame.index)
    n_other_symbol = n_adjusted_root = 0
    if "symbol" in frame.columns:
        bad = frame["symbol"] != ticker
        n_other_symbol = int(bad.sum())
        keep &= ~bad
    if "contract_id" in frame.columns:
        roots = frame["contract_id"].map(md.contract_root)
        bad = roots.notna() & (roots != ticker) & keep
        n_adjusted_root = int(bad.sum())
        keep &= ~bad
    chain = frame[keep].reset_index(drop=True)
    return chain, {"n_option_rows_loaded": n, "n_excluded_other_symbol": n_other_symbol,
                   "n_excluded_adjusted_or_other_root": n_adjusted_root, "n_option_rows_standard": int(len(chain))}


def duplicate_key_rows(chain: pd.DataFrame) -> int:
    """Number of rows sharing a ``(date, expiry, strike, cp)`` key with another row (collision rows)."""
    if len(chain) == 0:
        return 0
    k = chain.assign(_k=chain["strike"].round(6)).duplicated(["date", "expiry", "_k", "cp"], keep=False)
    return int(k.sum())


# --------------------------------------------------------------------------------------
# Corporate actions
# --------------------------------------------------------------------------------------
def _matches_symbol(item: Dict[str, Any], symbol: str) -> bool:
    s = item.get("symbol")
    return s is None or str(s).upper() == symbol


def _kind_items(container: Any, kinds: Sequence[str], symbol: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not isinstance(container, dict):
        return out
    for kind in kinds:
        v = container.get(kind)
        if isinstance(v, dict):                       # keyed by symbol
            v = v.get(symbol, [])
        if isinstance(v, list):
            out.extend(i for i in v if isinstance(i, dict) and _matches_symbol(i, symbol))
    return out


def _is_split_item(item: Dict[str, Any]) -> bool:
    return ("new_rate" in item and "old_rate" in item) or "split_ratio" in item


def parse_corporate_actions(obj: Any, symbol: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Alpaca corporate-actions JSON -> ``(dividends(ex_date, amount), splits(ex_date, old_rate, new_rate, ratio))``.

    Accepts ``{"corporate_actions": {...}}`` or a bare dict with ``cash_dividends`` / ``forward_splits`` /
    ``reverse_splits`` (lists carrying ``symbol`` or dicts keyed by symbol), a dict keyed by symbol, or a flat list
    of items (split items carry ``new_rate``/``old_rate``; anything else with ``rate`` is a cash dividend).
    ``ratio = new_rate / old_rate`` is the share-count multiplier (forward 10-for-1 -> 10.0; 1-for-10 reverse -> 0.1).
    """
    symbol = symbol.upper()
    div_items: List[Dict[str, Any]] = []
    split_items: List[Dict[str, Any]] = []
    if isinstance(obj, list):
        for it in obj:
            if isinstance(it, dict) and _matches_symbol(it, symbol):
                (split_items if _is_split_item(it) else div_items).append(it)
    elif isinstance(obj, dict):
        if isinstance(obj.get(symbol), dict):
            obj = obj[symbol]
        container = obj.get("corporate_actions", obj)
        div_items = _kind_items(container, DIVIDEND_KINDS, symbol)
        split_items = _kind_items(container, SPLIT_KINDS, symbol)
    else:
        raise DataError("corporate-actions JSON must be an object or a list")
    dividends = md.parse_dividends(div_items) if div_items else pd.DataFrame(columns=["ex_date", "amount"])
    rows = []
    for it in split_items:
        ex = it.get("ex_date") or it.get("process_date")
        if ex is None:
            continue
        new, old = it.get("new_rate"), it.get("old_rate")
        if new is None or old is None:
            ratio = float(it.get("split_ratio", it.get("rate")))
            new, old = ratio, 1.0
        new, old = float(new), float(old)
        if not (math.isfinite(new) and math.isfinite(old) and new > 0 and old > 0):
            raise DataError(f"invalid split rates for {symbol} on {ex}: new_rate={new}, old_rate={old}")
        rows.append({"ex_date": dt.date.fromisoformat(str(ex)[:10]), "old_rate": old, "new_rate": new, "ratio": new / old})
    splits = pd.DataFrame(rows, columns=["ex_date", "old_rate", "new_rate", "ratio"])
    splits = splits.sort_values("ex_date", kind="mergesort").reset_index(drop=True)
    return dividends, splits


# --------------------------------------------------------------------------------------
# Inputs bundle + cache discovery
# --------------------------------------------------------------------------------------
@dataclass
class TickerInputs:
    ticker: str
    sector: str
    options: Optional[pd.DataFrame] = None      # normalised chain (standard-root filter applied later, with counts)
    raw_bars: Optional[pd.DataFrame] = None     # adjustment=raw
    adj_bars: Optional[pd.DataFrame] = None     # adjustment=all
    dividends: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["ex_date", "amount"]))
    splits: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"]))
    files: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def is_reference(self) -> bool:
        return self.ticker == REFERENCE


@dataclass
class M1CInputs:
    tickers: Dict[str, TickerInputs]
    treasury: pd.DataFrame
    provenance: Dict[str, Any] = field(default_factory=dict)


def pick_ticker_bars(data_dir: Path, ticker: str, adjustment: str) -> Optional[Path]:
    """Cached bars JSON for ``ticker``/``adjustment`` (``raw``/``all``) or ``None``.  SPY reuses the M1B files."""
    if ticker == REFERENCE:
        try:
            return md.pick_cached_bars(data_dir, adjustment)
        except DataError:
            return None
    base = data_dir / M1C_SUBDIR
    pattern = f"{ticker}_1Day_*_adj-{adjustment}_*.json"
    cands = sorted(base.glob(pattern)) if base.is_dir() else []
    if not cands:
        return None
    sip = [c for c in cands if "_sip_" in c.name]
    return (sip or cands)[-1]


def pick_ticker_options(data_dir: Path, ticker: str, options_dir: Optional[Path] = None) -> Optional[Path]:
    """Per-ticker options file (``<ticker>_options_2024_2025.parquet|csv``; glob ``<ticker>_options_*``), else ``None``."""
    base = options_dir if options_dir is not None else data_dir / M1C_SUBDIR / OPTIONS_SUBDIR
    if not base.is_dir():
        return None
    for suffix in OPTIONS_SUFFIXES:
        p = base / f"{ticker}_options_2024_2025{suffix}"
        if p.is_file():
            return p
    cands = sorted(f for s in OPTIONS_SUFFIXES for f in base.glob(f"{ticker}_options_*{s}"))
    return cands[0] if cands else None


def load_ticker_inputs(ticker: str, data_dir: Path, needed_dates: Sequence[dt.date], options_dir: Optional[Path] = None,
                       corp_actions: Optional[Any] = None) -> TickerInputs:
    """Load everything cached for one ticker; absent pieces are recorded in ``notes`` (never raised)."""
    ti = TickerInputs(ticker=ticker, sector=SECTOR_OF[ticker])
    opt_path: Optional[Path]
    if ticker == REFERENCE:
        # SPY reuses the M1B archive unless the user dropped a SPY_options_* file into --options-dir
        opt_path = pick_ticker_options(data_dir, ticker, options_dir) if options_dir is not None else None
        if opt_path is None:
            m1b_dir = data_dir / md.OPTIONS_SUBDIR
            opt_path = m1b_dir if m1b_dir.exists() else None
    else:
        opt_path = pick_ticker_options(data_dir, ticker, options_dir)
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
    if ticker == REFERENCE:
        div_path = data_dir / md.DIVIDENDS_NAME
        if div_path.is_file():
            ti.dividends = md.load_dividends_json(div_path)
            ti.files.append(str(div_path))
        else:
            ti.notes.append("spy_dividends_missing")
        # SPY has no splits in the study window; a corporate-actions file (if present) may still add some
    if corp_actions is not None:
        divs, splits = parse_corporate_actions(corp_actions, ticker)
        if ticker != REFERENCE or len(ti.dividends) == 0:
            ti.dividends = divs
        ti.splits = splits
    elif ticker != REFERENCE:
        ti.notes.append("corporate_actions_missing")
    return ti


def load_inputs(data_dir: Path | str, tickers: Sequence[str], needed_dates: Sequence[dt.date],
                options_dir: Optional[Path | str] = None) -> M1CInputs:
    """Assemble :class:`M1CInputs` from the cache layout in the module docstring (raises only for the Treasury file)."""
    data_dir = Path(data_dir)
    odir = Path(options_dir) if options_dir else None
    ca_path = data_dir / M1C_SUBDIR / CORP_ACTIONS_NAME
    corp = md.load_json(ca_path) if ca_path.is_file() else None
    treasury_path = data_dir / md.TREASURY_NAME
    treasury = md.load_treasury_csv(treasury_path)
    out: Dict[str, TickerInputs] = {t: load_ticker_inputs(t, data_dir, needed_dates, odir, corp) for t in tickers}
    files = [str(treasury_path)] + ([str(ca_path)] if corp is not None else [])
    for ti in out.values():
        files.extend(ti.files)
    prov = {"input_files": {f: md_sha256(Path(f)) for f in sorted(set(files)) if Path(f).is_file()},
            "corporate_actions_file": str(ca_path) if corp is not None else None,
            "options_dir_override": str(odir) if odir else None}
    return M1CInputs(out, treasury, prov)


def md_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
