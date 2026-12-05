"""Data access for the M1B EOD SPY option-quote study (cache / local file / fetch / offline fixture).

Everything here only *loads and normalises* data; no look-ahead logic lives here (see ``m1b_quotes_study``).

Normalised option schema (``normalise_options``): ``date`` (python date), ``expiry`` (date), ``strike`` (float),
``cp`` (``"call"``/``"put"``), ``bid``/``ask`` (float), optional ``size`` (min of bid/ask size when present),
optional ``contract_id`` (str) and ``symbol`` (str).  Column aliases are matched case-insensitively so the
loader works for the public ``options-dataset-hist`` archive and for user-supplied local CSV/parquet files.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PKG_DIR = Path(__file__).resolve().parent
FIXTURE_DIR = PKG_DIR / "fixtures"
OPTIONS_FIXTURE = FIXTURE_DIR / "spy_m1b_offline_fixture.csv"
CBOE_FIXTURE = FIXTURE_DIR / "cboe_2023_08_25_spy_441_fixture.json"

OPTIONS_SUBDIR = "options_dataset_hist"
TREASURY_NAME = "us_treasury_par_yields_2023_2025.csv"
DIVIDENDS_NAME = "SPY_cash_dividends_2022_2026.json"
CBOE_NAME = "cboe_2023_08_25_spy_441_pair.json"

_ALIASES: Dict[str, Tuple[str, ...]] = {
    "date": ("date", "quotedate", "quote_date", "snapshot_date", "trade_date", "data_date"),
    "expiry": ("expiry", "expiration", "expiration_date", "expiry_date", "maturity", "expdate"),
    "strike": ("strike", "strike_price"),
    "cp": ("type", "option_type", "cp_flag", "call_put", "right", "cp", "putcall"),
    "bid": ("bid", "bid_price", "best_bid"),
    "ask": ("ask", "ask_price", "best_ask"),
    "contract_id": ("contract_id", "contractid", "option_symbol", "osi", "optionsymbol", "contract"),
    "symbol": ("symbol", "underlying", "underlying_symbol", "root", "ticker"),
    "bid_size": ("bid_size", "bidsize", "bid_sz"),
    "ask_size": ("ask_size", "asksize", "ask_sz"),
    "size": ("size", "quote_size"),
}
_CP_MAP = {"c": "call", "call": "call", "calls": "call", "p": "put", "put": "put", "puts": "put"}
_ROOT_RE = re.compile(r"^(\d?[A-Za-z]+)(?=\d{6}[CPcp])")


class DataError(RuntimeError):
    """Required study input is missing or malformed."""


# --------------------------------------------------------------------------------------
# Options chain
# --------------------------------------------------------------------------------------
def _match_columns(columns: Iterable[str]) -> Dict[str, str]:
    lower = {c.lower(): c for c in columns}
    out: Dict[str, str] = {}
    for key, names in _ALIASES.items():
        for n in names:
            if n in lower:
                out[key] = lower[n]
                break
    return out


def contract_root(contract_id: Any) -> Optional[str]:
    """Option root parsed from an OSI-like ``contract_id`` (``SPY240315C00500000`` -> ``SPY``; ``1SPY...`` -> ``1SPY``)."""
    if not isinstance(contract_id, str):
        return None
    m = _ROOT_RE.match(contract_id.strip())
    return m.group(1).upper() if m else None


def normalise_options(raw: pd.DataFrame, source_label: str = "?") -> pd.DataFrame:
    """Map an archive frame to the normalised schema (see module docstring)."""
    cols = _match_columns(raw.columns)
    missing = [k for k in ("date", "expiry", "strike", "cp", "bid", "ask") if k not in cols]
    if missing:
        raise DataError(f"options source {source_label} lacks required columns {missing}; has {list(raw.columns)}")
    out = pd.DataFrame({
        "date": pd.to_datetime(raw[cols["date"]]).dt.date,
        "expiry": pd.to_datetime(raw[cols["expiry"]]).dt.date,
        "strike": pd.to_numeric(raw[cols["strike"]], errors="coerce").astype(float),
        "cp": raw[cols["cp"]].astype(str).str.strip().str.lower().map(_CP_MAP),
        "bid": pd.to_numeric(raw[cols["bid"]], errors="coerce").astype(float),
        "ask": pd.to_numeric(raw[cols["ask"]], errors="coerce").astype(float),
    })
    if "contract_id" in cols:
        out["contract_id"] = raw[cols["contract_id"]].astype(str)
    if "symbol" in cols:
        out["symbol"] = raw[cols["symbol"]].astype(str).str.strip().str.upper()
    if "bid_size" in cols and "ask_size" in cols:
        out["size"] = np.fmin(pd.to_numeric(raw[cols["bid_size"]], errors="coerce"),
                              pd.to_numeric(raw[cols["ask_size"]], errors="coerce")).astype(float)
    elif "size" in cols:
        out["size"] = pd.to_numeric(raw[cols["size"]], errors="coerce").astype(float)
    out = out[out["cp"].notna()].reset_index(drop=True)
    return out


def standard_spy_mask(frame: pd.DataFrame) -> pd.Series:
    """Standard-root SPY contracts only (excludes adjusted ``1SPY``/``2SPY``... contracts and other underlyings)."""
    mask = pd.Series(True, index=frame.index)
    if "symbol" in frame.columns:
        mask &= frame["symbol"] == "SPY"
    if "contract_id" in frame.columns:
        roots = frame["contract_id"].map(contract_root)
        mask &= roots.isna() | (roots == "SPY")
    return mask


def _read_one(path: Path, needed_dates: Optional[set] = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise DataError("reading .parquet requires pyarrow (pip install pyarrow)") from exc
        schema = pq.ParquetFile(path).schema_arrow
        cols = _match_columns(schema.names)
        keep = sorted({cols[k] for k in cols})
        filters = None
        if needed_dates is not None and "date" in cols:
            import pyarrow as pa

            if pa.types.is_string(schema.field(cols["date"]).type) or pa.types.is_large_string(schema.field(cols["date"]).type):
                values = sorted(d.isoformat() for d in needed_dates)
            else:
                values = sorted(needed_dates)
            filters = [(cols["date"], "in", values)]
        raw = pq.read_table(path, columns=keep, filters=filters).to_pandas()
    elif suffix == ".csv":
        raw = pd.read_csv(path)
    else:
        raise DataError(f"unsupported options file type {path} (expected .parquet or .csv)")
    norm = normalise_options(raw, str(path))
    if needed_dates is not None:
        norm = norm[norm["date"].isin(needed_dates)].reset_index(drop=True)
    return norm


def load_options(path: Path | str, needed_dates: Optional[Iterable[dt.date]] = None) -> Tuple[pd.DataFrame, List[str]]:
    """Load ``path`` (a ``.parquet``/``.csv`` file or a directory of them) -> (normalised frame, files used)."""
    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".parquet", ".csv"))
    elif p.is_file():
        files = [p]
    else:
        raise DataError(f"options path not found: {p}")
    if not files:
        raise DataError(f"no .parquet/.csv option files found under {p}")
    dates = set(needed_dates) if needed_dates is not None else None
    frames = [_read_one(f, dates) for f in files]
    return pd.concat(frames, ignore_index=True), [str(f) for f in files]


# --------------------------------------------------------------------------------------
# Underlying closes, Treasury, dividends, Cboe example
# --------------------------------------------------------------------------------------
def pick_cached_bars(data_dir: Path, adjustment: str) -> Path:
    cands = sorted(data_dir.glob(f"SPY_1Day_*_adj-{adjustment}_*.json"))
    if not cands:
        raise DataError(f"no cached SPY adj-{adjustment} bars JSON under {data_dir}")
    sip = [c for c in cands if "_sip_" in c.name]
    return (sip or cands)[-1]


def load_bars_json(path: Path | str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    from .alpaca_client import bars_to_frame

    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    df = bars_to_frame(obj["bars"])
    meta = {k: obj.get(k) for k in ("feed", "adjustment", "start", "end", "fetched_at_utc")}
    meta["file"] = str(path)
    return df, meta


def _find_col(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in columns}
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]", "", cand.lower())
        if key in norm:
            return norm[key]
    return None


def load_treasury_csv(path: Path | str) -> pd.DataFrame:
    """Treasury par-yield CSV -> frame(date, y1m) with ``y1m`` in *decimal* (4.50% -> 0.045)."""
    raw = pd.read_csv(path)
    dcol = _find_col(raw.columns, ["date", "record_date", "Date"])
    ycol = _find_col(raw.columns, ["1 Mo", "1Mo", "1M", "1 Month", "BC_1MONTH", "1_MO", "y1m", "yield_1m"])
    if dcol is None or ycol is None:
        raise DataError(f"Treasury CSV {path} needs date and 1-month columns; has {list(raw.columns)}")
    out = pd.DataFrame({"date": pd.to_datetime(raw[dcol]).dt.date,
                        "y1m": pd.to_numeric(raw[ycol], errors="coerce") / 100.0})
    out = out.dropna().sort_values("date", kind="mergesort").drop_duplicates("date", keep="last")
    return out.reset_index(drop=True)


def parse_dividends(obj: Any) -> pd.DataFrame:
    """Alpaca corporate-action JSON (or a plain list) -> frame(ex_date, amount) of *cash* dividends."""
    if isinstance(obj, dict):
        if "cash_dividends" in obj:
            obj = obj["cash_dividends"]
        elif "corporate_actions" in obj and isinstance(obj["corporate_actions"], dict):
            obj = obj["corporate_actions"].get("cash_dividends", [])
        elif "dividends" in obj:
            obj = obj["dividends"]
    if not isinstance(obj, list):
        raise DataError("dividend JSON must be a list or contain 'cash_dividends'")
    rows = []
    for item in obj:
        ex = item.get("ex_date") or item.get("ex_dividend_date")
        amt = item.get("rate", item.get("amount", item.get("cash")))
        if ex is None or amt is None:
            continue
        rows.append({"ex_date": dt.date.fromisoformat(str(ex)[:10]), "amount": float(amt)})
    out = pd.DataFrame(rows, columns=["ex_date", "amount"])
    return out.sort_values("ex_date", kind="mergesort").reset_index(drop=True)


def load_dividends_json(path: Path | str) -> pd.DataFrame:
    return parse_dividends(json.loads(Path(path).read_text(encoding="utf-8")))


def load_json(path: Path | str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalise_cboe(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Cboe 15:45 ET pair JSON -> ``{quote_date, quote_time_et, underlying_price, expiry, strike, call, put, ...}``.

    Accepts the cached Cboe DataShop extract (``snapshot_1545_et`` with ``*_1545`` fields; the separate
    ``snapshot_eod_separate`` block is deliberately ignored) or an already-normalised dict.
    """
    if "snapshot_1545_et" not in obj:
        return obj
    snap, spec = obj["snapshot_1545_et"], obj["contract_spec"]
    out: Dict[str, Any] = {
        "quote_date": spec["quote_date"], "quote_time_et": str(snap["call"]["snapshot_time_et"])[:5],
        "underlying_price": float(snap["call"]["active_underlying_price_1545"]), "expiry": spec["expiration"],
        "strike": float(spec["strike"]), "last_quote_time": "unknown", "quote_freshness_status": "unknown",
        "source_note": (obj.get("provenance") or {}).get("source_product", "Cboe 15:45 ET snapshot"),
        "snapshot_time_et": str(snap["call"]["snapshot_time_et"]),
    }
    for leg in ("call", "put"):
        s = snap[leg]
        out[leg] = {"bid": float(s["bid_1545"]), "ask": float(s["ask_1545"]),
                    "size": float(min(s["bid_size_1545"], s["ask_size_1545"]))}
    return out
