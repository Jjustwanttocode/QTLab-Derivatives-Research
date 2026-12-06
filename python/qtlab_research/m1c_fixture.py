"""Committed SYNTHETIC offline inputs for the M1C pipeline (never real market data).

The compact spec ``fixtures/m1c_offline_fixture.json`` is expanded deterministically (``random.Random(seed)``) into:

* per-ticker ``adjustment=all`` bars (continuous, split-adjusted random walks with regime-dependent daily vol) and
  ``adjustment=raw`` bars (pre-split closes multiplied by the split ratio),
* per-ticker weekly option chains on the 96 scheduled dates priced with a fixed synthetic implied vol,
* cash dividends / splits (raw as-paid basis),
* ``SPY`` = the M1B synthetic fixture (so the M1B regression check is exercised end to end).

Fixture tickers cover: a split-like NVDA (10-for-1 on 2024-06-10), a high-vol regime flip (MSFT), a low-vol ticker (KO),
missing option coverage (PG), adjusted-root and duplicate-key rows (MRK), omitted quote sizes (JNJ) and a ticker with no
data at all (ABBV).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import m1b_data as md
from . import m1b_fixture as m1bfx
from . import m1b_quotes_study as ms
from . import m1c_data as cd
from .m1c_data import M1CInputs, TickerInputs
from .nyse_calendar import expected_sessions

FIXTURE_PATH = md.FIXTURE_DIR / "m1c_offline_fixture.json"
WARNING = "SYNTHETIC deterministic data - NOT market data; results must not be reported as stock/ETF results."


def load_spec(path: Path | str = FIXTURE_PATH) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bsm_price(cp: str, spot: float, strike: float, t: float, r: float, q: float, sigma: float) -> float:
    """Closed-form European BSM price (fixture generator only; the study itself uses the C++ CLI)."""
    srt = sigma * math.sqrt(t)
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t) / srt
    d2 = d1 - srt
    if cp == "call":
        return spot * math.exp(-q * t) * _norm_cdf(d1) - strike * math.exp(-r * t) * _norm_cdf(d2)
    return strike * math.exp(-r * t) * _norm_cdf(-d2) - spot * math.exp(-q * t) * _norm_cdf(-d1)


def _daily_vol(segments: Sequence[Sequence[Any]], day: dt.date) -> float:
    vol = float(segments[0][1])
    for start, v in segments:
        if dt.date.fromisoformat(start) <= day:
            vol = float(v)
    return vol


def synth_bars(spec: Dict[str, Any], bars_cfg: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """``{"adj": frame, "raw": frame}`` of Alpaca-shaped daily bars for one ticker spec."""
    start, end = dt.date.fromisoformat(bars_cfg["start"]), dt.date.fromisoformat(bars_cfg["end"])
    raw_start = dt.date.fromisoformat(bars_cfg["raw_start"])
    sessions = expected_sessions(start, end)
    rnd = random.Random(int(spec["seed"]))
    splits = [(dt.date.fromisoformat(s["ex_date"]), float(s["new_rate"]) / float(s["old_rate"])) for s in spec.get("splits", [])]
    closes, c = [], float(spec["start_price"])
    for day in sessions:
        c *= math.exp(rnd.gauss(float(spec["drift"]), _daily_vol(spec["vol_segments"], day)))
        closes.append(c)

    def frame(days: List[dt.date], vals: List[float]) -> pd.DataFrame:
        return pd.DataFrame({
            "session_date": days, "timestamp_utc": [f"{d.isoformat()}T05:00:00Z" for d in days],
            "open": vals, "high": [v * 1.005 for v in vals], "low": [v * 0.995 for v in vals], "close": vals,
            "volume": [1_000_000] * len(days)})

    raw_vals = []
    for day, cl in zip(sessions, closes):
        mult = 1.0
        for ex, ratio in splits:
            if day < ex:
                mult *= ratio
        raw_vals.append(cl * mult)
    keep = [i for i, d in enumerate(sessions) if d >= raw_start]
    return {"adj": frame(sessions, closes), "raw": frame([sessions[i] for i in keep], [raw_vals[i] for i in keep])}


def synth_dividends(spec: Dict[str, Any]) -> pd.DataFrame:
    if "dividends" in spec:
        rows = [{"ex_date": dt.date.fromisoformat(x["ex_date"]), "amount": float(x["rate"])} for x in spec["dividends"]]
    else:
        g = spec["dividend"]
        rows = [{"ex_date": dt.date(y, m, int(g["day"])), "amount": float(g["amount"])}
                for y in range(2022, 2027) for m in g["months"]]
    return pd.DataFrame(rows, columns=["ex_date", "amount"]).sort_values("ex_date").reset_index(drop=True)


def synth_splits(spec: Dict[str, Any]) -> pd.DataFrame:
    rows = [{"ex_date": dt.date.fromisoformat(s["ex_date"]), "old_rate": float(s["old_rate"]), "new_rate": float(s["new_rate"]),
             "ratio": float(s["new_rate"]) / float(s["old_rate"])} for s in spec.get("splits", [])]
    return pd.DataFrame(rows, columns=["ex_date", "old_rate", "new_rate", "ratio"])


def synth_chain(ticker: str, spec: Dict[str, Any], opt_cfg: Dict[str, Any], raw_bars: pd.DataFrame) -> pd.DataFrame:
    """Weekly EOD chains on every scheduled date (raw-basis spot/strikes), see module docstring for injected defects."""
    raw_close = {r.session_date: float(r.close) for r in raw_bars.itertuples(index=False)}
    missing = set(spec.get("missing_week_indices", []))
    wide_put = set(spec.get("wide_put_weeks", []))
    dup_weeks = set(spec.get("duplicate_key_weeks", []))
    rate, h = float(opt_cfg["rate"]), float(opt_cfg["half_spread_pct"])
    rows: List[Dict[str, Any]] = []
    for wi, item in enumerate(ms.weekly_schedule()):
        d = item["scheduled_date"]
        if d is None or wi in missing or d not in raw_close:
            continue
        spot = raw_close[d]
        iv = float(spec["iv"]) * (1.0 + 0.15 * math.sin(0.7 * wi + int(spec["seed"])))
        step = max(0.5, round(spot * float(opt_cfg["strike_step_pct"]) * 2) / 2)
        base = round(spot / step) * step
        dtes = [int(opt_cfg["dte_near"]), int(opt_cfg["dte_mid_base"]) + wi % int(opt_cfg["dte_mid_cycle"]),
                int(opt_cfg["dte_far"])]
        for dte in dtes:
            expiry = d + dt.timedelta(days=dte)
            for k in range(-int(opt_cfg["n_strikes_each_side"]), int(opt_cfg["n_strikes_each_side"]) + 1):
                strike = round(base + k * step, 4)
                if strike <= 0:
                    continue
                for cp in ("call", "put"):
                    px = bsm_price(cp, spot, strike, dte / 365.0, rate, 0.0, iv)
                    half = 0.30 if (cp == "put" and wi in wide_put) else h
                    row = {"date": d, "expiry": expiry, "strike": float(strike), "cp": cp,
                           "bid": round(px * (1 - half), 2), "ask": round(px * (1 + half), 2),
                           "contract_id": f"{ticker}{expiry:%y%m%d}{cp[0].upper()}{int(round(strike * 1000)):08d}",
                           "symbol": ticker}
                    if not spec.get("omit_sizes"):
                        row["size"] = 50.0
                    rows.append(row)
                    if spec.get("adjusted_root_rows") and k == 0:
                        adj = dict(row, contract_id="1" + row["contract_id"], bid=round(px * 0.5, 2), ask=round(px * 0.55, 2))
                        rows.append(adj)
                    if wi in dup_weeks and cp == "call":
                        rows.append(dict(row, bid=round(px * 0.9, 2), ask=round(px * 0.95, 2)))
    return pd.DataFrame(rows)


def load_offline_inputs(tickers: Optional[Sequence[str]] = None, spec_path: Path | str = FIXTURE_PATH) -> M1CInputs:
    """Deterministic synthetic :class:`M1CInputs` for ``tickers`` (default: the nine stocks + SPY)."""
    spec = load_spec(spec_path)
    tickers = list(tickers) if tickers else list(cd.ALL_TICKERS)
    out: Dict[str, TickerInputs] = {}
    for t in tickers:
        if t == cd.REFERENCE:
            m1b = m1bfx.load_offline_inputs()
            out[t] = TickerInputs(t, cd.SECTOR_OF[t], m1b.options, m1b.raw_bars, m1b.adj_bars, m1b.dividends,
                                  cd.parse_corporate_actions([], t)[1], ["m1b_offline_fixture"])
            continue
        ts = spec["tickers"].get(t)
        if ts is None or ts.get("absent"):
            out[t] = TickerInputs(t, cd.SECTOR_OF[t], notes=["options_cache_missing", "bars_adj_raw_missing",
                                                              "bars_adj_all_missing", "corporate_actions_missing"])
            continue
        bars = synth_bars(ts, spec["bars"])
        out[t] = TickerInputs(t, cd.SECTOR_OF[t], synth_chain(t, ts, spec["options"], bars["raw"]), bars["raw"], bars["adj"],
                              synth_dividends(ts), synth_splits(ts), [], [])
    prov = {"warning": WARNING, "fixture": FIXTURE_PATH.name, "label": spec["label"], "spy": "m1b_offline_fixture (synthetic)"}
    return M1CInputs(out, m1bfx.synthetic_treasury(), prov)


# --------------------------------------------------------------------------------------
# Write a synthetic *cache directory* (exercises the real cache loaders in tests)
# --------------------------------------------------------------------------------------
def bars_to_json(df: pd.DataFrame, adjustment: str) -> Dict[str, Any]:
    bars = [{"t": r.timestamp_utc, "o": r.open, "h": r.high, "l": r.low, "c": r.close, "v": int(r.volume)}
            for r in df.itertuples(index=False)]
    return {"symbol": "SYNTH", "feed": "sip", "adjustment": adjustment, "timeframe": "1Day", "bars": bars}


def write_cache(data_dir: Path | str, inputs: M1CInputs) -> Path:
    """Materialise ``inputs`` in the documented cache layout under ``data_dir`` (synthetic; for loader tests)."""
    data_dir = Path(data_dir)
    m1c = data_dir / cd.M1C_SUBDIR
    (m1c / cd.OPTIONS_SUBDIR).mkdir(parents=True, exist_ok=True)
    corp: Dict[str, List[Dict[str, Any]]] = {"cash_dividends": [], "forward_splits": []}
    for t, ti in inputs.tickers.items():
        if t == cd.REFERENCE:
            (data_dir / md.OPTIONS_SUBDIR).mkdir(exist_ok=True)
            _options_csv(ti.options).to_csv(data_dir / md.OPTIONS_SUBDIR / "options_spy.csv", index=False)
            (data_dir / "SPY_1Day_sip_adj-raw_2023-11-01_2026-01-05.json").write_text(json.dumps(bars_to_json(ti.raw_bars, "raw")))
            (data_dir / "SPY_1Day_sip_adj-all_2021-09-01_2026-01-05.json").write_text(json.dumps(bars_to_json(ti.adj_bars, "all")))
            (data_dir / md.DIVIDENDS_NAME).write_text(json.dumps({"cash_dividends": [
                {"symbol": "SPY", "ex_date": r.ex_date.isoformat(), "rate": r.amount} for r in ti.dividends.itertuples(index=False)]}))
            continue
        if ti.options is None or ti.raw_bars is None or ti.adj_bars is None:
            continue
        _options_csv(ti.options).to_csv(m1c / cd.OPTIONS_SUBDIR / f"{t}_options_2024_2025.csv", index=False)
        (m1c / f"{t}_1Day_sip_adj-raw_2023-11-01_2026-01-05.json").write_text(json.dumps(bars_to_json(ti.raw_bars, "raw")))
        (m1c / f"{t}_1Day_sip_adj-all_2021-09-01_2026-01-05.json").write_text(json.dumps(bars_to_json(ti.adj_bars, "all")))
        corp["cash_dividends"] += [{"symbol": t, "ex_date": r.ex_date.isoformat(), "rate": r.amount}
                                   for r in ti.dividends.itertuples(index=False)]
        corp["forward_splits"] += [{"symbol": t, "ex_date": r.ex_date.isoformat(), "old_rate": r.old_rate, "new_rate": r.new_rate}
                                   for r in ti.splits.itertuples(index=False)]
    (m1c / cd.CORP_ACTIONS_NAME).write_text(json.dumps({"corporate_actions": corp}))
    tr = inputs.treasury
    pd.DataFrame({"Date": [d.isoformat() for d in tr["date"]], "1 Mo": (tr["y1m"] * 100.0).tolist()}).to_csv(
        data_dir / md.TREASURY_NAME, index=False)
    return data_dir


def _options_csv(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.rename(columns={"cp": "type"}).copy()
    out["date"] = [d.isoformat() for d in out["date"]]
    out["expiry"] = [d.isoformat() for d in out["expiry"]]
    if "size" in out.columns:
        out["bid_size"] = out["size"]
        out["ask_size"] = out["size"]
        out = out.drop(columns=["size"])
    return out
