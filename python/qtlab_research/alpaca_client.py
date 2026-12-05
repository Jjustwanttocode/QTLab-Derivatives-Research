"""Alpaca Market Data REST v2 client for SPY daily bars + provenance + offline fixture.

Security: credentials are read at runtime from an env file / process environment and are
only ever placed in HTTP request headers.  They are never printed, logged, cached, or
written into provenance records.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .nyse_calendar import expected_sessions

SYMBOL = "SPY"
TIMEFRAME = "1Day"
ADJUSTMENT = "all"
FETCH_START = dt.date(2021, 9, 1)
FETCH_END = dt.date(2026, 2, 28)
DEFAULT_DATA_URL = "https://data.alpaca.markets"
TIMESTAMP_CONVENTION = (
    "Alpaca daily bar timestamp 't' is UTC (RFC-3339, e.g. 04:00Z/05:00Z = 00:00 US/Eastern); "
    "each bar is mapped to its US/Eastern calendar date, which is the NYSE session date."
)
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "spy_offline_fixture.csv"

_KEY_NAMES = ("ALPACA_API_KEY", "ALPACA_API_KEY_ID", "APCA_API_KEY_ID")
_SECRET_NAMES = ("ALPACA_API_SECRET", "ALPACA_SECRET_KEY", "ALPACA_API_SECRET_KEY", "APCA_API_SECRET_KEY")


class AlpacaError(RuntimeError):
    """Generic Alpaca client failure (never contains credentials)."""


class AlpacaAuthError(AlpacaError):
    """Missing/invalid credentials (HTTP 401 or no credentials found)."""


class AlpacaEntitlementError(AlpacaError):
    """HTTP 403 or subscription/entitlement limit for the requested feed."""


# --------------------------------------------------------------------------------------
# .env handling (runtime only, never echoed)
# --------------------------------------------------------------------------------------
def resolve_env_file(env_file: Optional[str | os.PathLike] = None) -> Optional[Path]:
    """Explicit ``env_file`` > ``QTLAB_ENV_FILE`` > ``Path.cwd() / '.env'`` (if it exists)."""
    if env_file:
        return Path(env_file)
    env_var = os.environ.get("QTLAB_ENV_FILE")
    if env_var:
        return Path(env_var)
    candidate = Path.cwd() / ".env"
    return candidate if candidate.is_file() else None


def parse_env_file(path: Path) -> Dict[str, str]:
    """Parse simple ``KEY=VALUE`` lines (supports ``export`` prefix, quotes, comments)."""
    values: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        values[key] = val
    return values


def load_credentials(env_file: Optional[str | os.PathLike] = None) -> Tuple[str, str]:
    """Return ``(key, secret)`` from the env file, else process environment.

    The values are returned to the caller only; nothing is printed or stored in ``os.environ``.
    """
    merged: Dict[str, str] = {}
    path = resolve_env_file(env_file)
    if path is not None:
        if not path.is_file():
            raise AlpacaAuthError(f"env file not found: {path}")
        merged.update(parse_env_file(path))

    def lookup(names: Tuple[str, ...]) -> Optional[str]:
        for name in names:
            value = merged.get(name) or os.environ.get(name)
            if value:
                return value
        return None

    key, secret = lookup(_KEY_NAMES), lookup(_SECRET_NAMES)
    if not key or not secret:
        raise AlpacaAuthError(
            "Alpaca credentials not found (expected ALPACA_API_KEY and ALPACA_API_SECRET in the "
            "env file passed via --env-file / QTLAB_ENV_FILE / ./.env, or in the process environment)."
        )
    return key, secret


# --------------------------------------------------------------------------------------
# Live fetch
# --------------------------------------------------------------------------------------
def _is_entitlement_failure(status: int, body: str) -> bool:
    if status == 403:
        return True
    low = body.lower()
    return status in (400, 422) and any(t in low for t in ("subscription", "entitle", "not permit"))


def fetch_bars_for_feed(
    feed: str,
    key: str,
    secret: str,
    start: dt.date = FETCH_START,
    end: dt.date = FETCH_END,
    base_url: Optional[str] = None,
    session: Any = None,
    adjustment: str = ADJUSTMENT,
) -> List[Dict[str, Any]]:
    """Fetch every SPY ``1Day`` bar for ``feed`` (``adjustment``: all|raw|split|dividend) following pagination."""
    import requests  # local import keeps offline use light

    http = session or requests
    url = f"{(base_url or os.environ.get('ALPACA_DATA_URL') or DEFAULT_DATA_URL).rstrip('/')}/v2/stocks/{SYMBOL}/bars"
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret, "accept": "application/json"}
    params: Dict[str, Any] = {
        "timeframe": TIMEFRAME,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "adjustment": adjustment,
        "feed": feed,
        "limit": 10000,
        "sort": "asc",
    }
    bars: List[Dict[str, Any]] = []
    token: Optional[str] = None
    for _ in range(1000):  # hard bound on pagination
        page_params = dict(params)
        if token:
            page_params["page_token"] = token
        try:
            resp = http.get(url, headers=headers, params=page_params, timeout=60)
        except requests.RequestException as exc:  # type: ignore[attr-defined]
            raise AlpacaError(f"network error contacting Alpaca data API ({type(exc).__name__})") from None
        if resp.status_code == 401:
            raise AlpacaAuthError("Alpaca rejected the credentials (HTTP 401).")
        if resp.status_code != 200:
            body = resp.text[:300]
            if _is_entitlement_failure(resp.status_code, body):
                raise AlpacaEntitlementError(
                    f"feed={feed} not permitted for this account (HTTP {resp.status_code}): {body}"
                )
            raise AlpacaError(f"Alpaca HTTP {resp.status_code} for feed={feed}: {body}")
        payload = resp.json()
        bars.extend(payload.get("bars") or [])
        token = payload.get("next_page_token")
        if not token:
            return bars
    raise AlpacaError("pagination did not terminate within 1000 pages")


def bars_to_frame(raw_bars: List[Dict[str, Any]]) -> pd.DataFrame:
    """Raw Alpaca bar dicts -> frame with ``session_date`` (US/Eastern date) and OHLCV."""
    if not raw_bars:
        return pd.DataFrame(columns=["session_date", "timestamp_utc", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(raw_bars).rename(
        columns={"t": "timestamp_utc", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    )
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["session_date"] = ts.dt.tz_convert("US/Eastern").dt.date
    df["timestamp_utc"] = ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    cols = ["session_date", "timestamp_utc", "open", "high", "low", "close", "volume"]
    return df[cols].sort_values(["session_date", "timestamp_utc"], kind="mergesort").reset_index(drop=True)


def diagnose_bars(df: pd.DataFrame, start: dt.date = FETCH_START, end: dt.date = FETCH_END) -> Dict[str, Any]:
    """Data-quality diagnostics: duplicates, non-positive/NaN closes, ordering, missing sessions."""
    dates = list(df["session_date"])
    closes = pd.to_numeric(df["close"], errors="coerce")
    dup_dates = sorted(d for d, n in Counter(dates).items() if n > 1)
    observed = set(dates)
    min_d = min(dates) if dates else None
    max_d = max(dates) if dates else None
    expected = expected_sessions(min_d, max_d) if dates else []
    exp_set = set(expected)
    missing = [d for d in expected if d not in observed]
    unexpected = sorted(d for d in observed if d not in exp_set)
    window_expected = expected_sessions(start, end)
    window_missing = [d for d in window_expected if d not in observed]
    return {
        "min_date": min_d.isoformat() if min_d else None,
        "max_date": max_d.isoformat() if max_d else None,
        "session_count": len(observed),
        "row_count": len(df),
        "duplicate_session_dates": [d.isoformat() for d in dup_dates],
        "n_duplicate_session_dates": len(dup_dates),
        "n_non_positive_or_nan_close": int((~(closes > 0)).sum()),
        "strictly_ascending_dates": all(a < b for a, b in zip(dates, dates[1:])),
        "expected_sessions_between_min_max": len(expected),
        "missing_expected_sessions": [d.isoformat() for d in missing],
        "n_missing_expected_sessions": len(missing),
        "unexpected_non_session_dates": [d.isoformat() for d in unexpected],
        "requested_window": [start.isoformat(), end.isoformat()],
        "expected_sessions_in_requested_window": len(window_expected),
        "missing_sessions_vs_requested_window": [d.isoformat() for d in window_missing],
        "calendar_note": "Expected sessions use an internal NYSE full-day-closure calendar (diagnostic only).",
    }


@dataclass
class MarketData:
    bars: pd.DataFrame  # session_date, timestamp_utc, open, high, low, close, volume
    provenance: Dict[str, Any]


def _build_provenance(source: str, feed: str, df: pd.DataFrame, **extra: Any) -> Dict[str, Any]:
    prov: Dict[str, Any] = {
        "source": source,
        "symbol": SYMBOL,
        "timeframe": TIMEFRAME,
        "feed": feed,
        "adjustment": ADJUSTMENT if source != "offline_fixture" else "n/a (synthetic)",
        "timestamp_convention": TIMESTAMP_CONVENTION,
        "fetched_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    prov.update(diagnose_bars(df))
    prov.update(extra)
    return prov


def _cache_path(data_dir: Path, feed: str, start: dt.date, end: dt.date) -> Path:
    return data_dir / f"{SYMBOL}_{TIMEFRAME}_{feed}_adj-{ADJUSTMENT}_{start}_{end}.json"


def load_live_spy(
    env_file: Optional[str | os.PathLike] = None,
    data_dir: Path | str = Path("data/raw"),
    use_cache: bool = False,
    feeds: Tuple[str, ...] = ("sip", "iex"),
    start: dt.date = FETCH_START,
    end: dt.date = FETCH_END,
    log=lambda msg: print(msg, file=sys.stderr),
    session: Any = None,
) -> MarketData:
    """Fetch (or reload from ``data/raw`` cache) SPY daily bars, falling back sip -> iex on entitlement errors."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    fallback_log: List[str] = []

    if use_cache:
        for feed in feeds:
            path = _cache_path(data_dir, feed, start, end)
            if path.is_file():
                cached = json.loads(path.read_text(encoding="utf-8"))
                df = bars_to_frame(cached["bars"])
                log(f"[alpaca] loaded cached bars from {path}")
                prov = _build_provenance("alpaca_live_cache", feed, df, cache_file=str(path),
                                         original_fetched_at_utc=cached.get("fetched_at_utc"),
                                         feed_fallback_log=cached.get("feed_fallback_log", []))
                prov["fetched_at_utc"] = cached.get("fetched_at_utc", prov["fetched_at_utc"])
                return MarketData(df, prov)

    key, secret = load_credentials(env_file)
    last_exc: Optional[Exception] = None
    for feed in feeds:
        try:
            log(f"[alpaca] requesting SPY {TIMEFRAME} bars feed={feed} adjustment={ADJUSTMENT} {start}..{end}")
            raw = fetch_bars_for_feed(feed, key, secret, start, end, session=session)
        except AlpacaEntitlementError as exc:
            msg = f"feed={feed} unavailable ({exc}); falling back to next feed"
            log(f"[alpaca] {msg}")
            fallback_log.append(msg)
            last_exc = exc
            continue
        fetched_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cache_file = _cache_path(data_dir, feed, start, end)
        cache_file.write_text(
            json.dumps({"symbol": SYMBOL, "timeframe": TIMEFRAME, "feed": feed, "adjustment": ADJUSTMENT,
                        "start": start.isoformat(), "end": end.isoformat(), "fetched_at_utc": fetched_at,
                        "feed_fallback_log": fallback_log, "bars": raw}),
            encoding="utf-8",
        )
        df = bars_to_frame(raw)
        prov = _build_provenance("alpaca_live", feed, df, cache_file=str(cache_file), feed_fallback_log=fallback_log)
        prov["fetched_at_utc"] = fetched_at
        return MarketData(df, prov)
    raise AlpacaError(f"all feeds failed ({', '.join(feeds)}); last error: {last_exc}")


# --------------------------------------------------------------------------------------
# Offline fixture
# --------------------------------------------------------------------------------------
def load_offline_fixture(path: Path | str = FIXTURE_PATH) -> MarketData:
    """Load the deterministic synthetic SPY-like fixture; clearly labelled ``source='offline_fixture'``."""
    df = pd.read_csv(path)
    raw = [
        {"t": r.timestamp, "o": r.open, "h": r.high, "l": r.low, "c": r.close, "v": r.volume}
        for r in df.itertuples(index=False)
    ]
    frame = bars_to_frame(raw)
    prov = _build_provenance(
        "offline_fixture", "offline_fixture", frame,
        fixture_file=str(Path(path).name),
        warning="SYNTHETIC deterministic data - NOT Alpaca market data; results must not be reported as live SPY.",
    )
    return MarketData(frame, prov)
