"""``--fetch`` support for M1B: download the public inputs into ``data/raw`` (git-ignored) with provenance.

Sources (all public except Alpaca, whose credentials come from ``.env`` / the environment and are never printed):
  * ``anahatsingh-ui/options-dataset-hist`` ``spy/options_{2024,2025}.parquet`` pinned to a commit SHA
  * U.S. Treasury daily par yield curve CSV (``1 Mo`` column), 2023-2025
  * Alpaca SPY ``1Day`` bars with ``adjustment=raw`` and the cash-dividend corporate actions
The adjusted-close (``adjustment=all``) bars of M1A and the Cboe 15:45 ET pair are re-used from the cache if present.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from . import m1b_data as md
from .alpaca_client import SYMBOL, TIMEFRAME, AlpacaError, fetch_bars_for_feed, load_credentials, load_live_spy

REPO = "anahatsingh-ui/options-dataset-hist"
PINNED_SHA = "37f6c456fe1a4775c875673fb8ef907d5cd2fd66"
OPTIONS_FILES = ("options_2024.parquet", "options_2025.parquet")
RAW_START, RAW_END = dt.date(2023, 11, 1), dt.date(2026, 1, 5)
DIV_START, DIV_END = dt.date(2022, 1, 1), dt.date(2026, 2, 15)  # Alpaca filters on process_date; extend end past ex_date
TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
                "{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv")
ALPACA_CORP_ACTIONS = "https://data.alpaca.markets/v1/corporate-actions"


def _log(msg: str) -> None:
    print(f"[m1b-fetch] {msg}", file=sys.stderr)


def _get(http: Any, url: str, **kw: Any) -> Any:
    resp = http.get(url, timeout=kw.pop("timeout", 120), **kw)
    if resp.status_code != 200:
        raise AlpacaError(f"HTTP {resp.status_code} for {url.split('?')[0]}")
    return resp


def fetch_options(data_dir: Path, http: Any, sha: str = PINNED_SHA) -> Dict[str, Any]:
    out_dir = data_dir / md.OPTIONS_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Any] = {}
    for name in OPTIONS_FILES:
        dest = out_dir / name
        if dest.is_file():
            _log(f"options file already cached: {dest}")
        else:
            url = f"https://raw.githubusercontent.com/{REPO}/{sha}/spy/{name}"
            _log(f"downloading {url}")
            dest.write_bytes(_get(http, url, timeout=600).content)
        files[name] = {"sha256": hashlib.sha256(dest.read_bytes()).hexdigest(), "bytes": dest.stat().st_size}
    manifest = {"repository": REPO, "commit_sha": sha, "snapshot_convention": "4:00 PM ET daily close", "files": files}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def fetch_treasury(data_dir: Path, http: Any, years=(2023, 2024, 2025)) -> Path:
    frames = []
    for y in years:
        text = _get(http, TREASURY_URL.format(year=y)).text
        frames.append(pd.read_csv(io.StringIO(text)))
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("Date", kind="mergesort").drop_duplicates("Date", keep="last")
    dest = data_dir / md.TREASURY_NAME
    df.to_csv(dest, index=False)
    return dest


def fetch_raw_bars(data_dir: Path, key: str, secret: str, session: Any = None) -> Path:
    bars = fetch_bars_for_feed("sip", key, secret, RAW_START, RAW_END, session=session, adjustment="raw")
    dest = data_dir / f"{SYMBOL}_{TIMEFRAME}_sip_adj-raw_{RAW_START}_{RAW_END}.json"
    dest.write_text(json.dumps({
        "symbol": SYMBOL, "timeframe": TIMEFRAME, "feed": "sip", "adjustment": "raw", "start": RAW_START.isoformat(),
        "end": RAW_END.isoformat(), "fetched_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bars": bars}), encoding="utf-8")
    return dest


def fetch_dividends(data_dir: Path, key: str, secret: str, http: Any) -> Path:
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret, "accept": "application/json"}
    params = {"symbols": SYMBOL, "types": "cash_dividend", "start": DIV_START.isoformat(), "end": DIV_END.isoformat(),
              "limit": 1000}
    obj = _get(http, ALPACA_CORP_ACTIONS, headers=headers, params=params, timeout=60).json()
    md.parse_dividends(obj)  # validate shape before caching
    dest = data_dir / md.DIVIDENDS_NAME
    dest.write_text(json.dumps(obj), encoding="utf-8")
    return dest


def fetch_all(data_dir: Path | str, env_file: Optional[str] = None, http: Any = None) -> None:
    import requests

    http = http or requests
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    fetch_options(data_dir, http)
    fetch_treasury(data_dir, http)
    key, secret = load_credentials(env_file)
    fetch_raw_bars(data_dir, key, secret)
    fetch_dividends(data_dir, key, secret, http)
    load_live_spy(env_file=env_file, data_dir=data_dir, use_cache=True)  # M1A adjustment=all bars (cached if present)
    for needed in (md.CBOE_NAME,):
        if not (data_dir / needed).is_file():
            _log(f"note: {needed} is not fetchable here; the Cboe 15:45 ET example will be skipped unless the file is provided")
