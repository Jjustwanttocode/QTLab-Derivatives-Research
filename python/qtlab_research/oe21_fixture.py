"""Committed SYNTHETIC offline inputs for OE-21 matched 2x2 exercise x volatility study (never real market data).

Builds deterministic NYSE-session bar series (``adj-all`` and ``adj-raw``), quarterly cash dividends, lagged Treasury
rates, and paired M2A-shaped (A) + M2B-shaped (B) leg DataFrames strictly from ``fixtures/oe21_offline_fixture.json``
without reading any private cache or external repo.

Every trailing volatility (``vol_20d``, ``vol_60d``, ``vol_120d``, ``vol_ewma_094``, ``vol_ewma_097``) is computed
causally from ``adj-all`` closes strictly through ``previous_expected(d)`` (``d^-``) using the frozen M1C/M2B
machinery, and every option arm price is generated through the supplied ``BatchPricerBridge`` (either the compiled
``bsm_pricer_cli --batch-stdin`` binary or :class:`qtlab_research.m2a_fixture.StubBatchBridge`), so join identity,
pricer regression guards, vol recomputation guards, and future-data mutation tests all run genuinely end-to-end.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import m1b_data as md
from . import m1b_quotes_study as ms
from . import m1c_stocks_study as st
from . import m1d_data as dd
from . import m1d_extreme_vol_study as m1d
from . import m2a_fixture as m2afx
from . import m2a_vrp_study as m2a
from . import m2b_ewma_study as m2b
from .nyse_calendar import expected_sessions
from .pricer_bridge import BatchPricerBridge, american_price_request, european_price_request

FIXTURE_PATH = md.FIXTURE_DIR / "oe21_offline_fixture.json"
SOURCE = "offline_fixture"
WARNING = (
    "SYNTHETIC deterministic data - NOT cached Alpaca/DoltHub market data; "
    "results must not be reported as market evidence."
)


@dataclass
class OE21SeriesBundle:
    """In-memory bar, dividend, split, and Treasury series for causal vol recomputation & mutation tests."""

    adj_bars: Dict[str, pd.DataFrame]
    raw_bars: Dict[str, pd.DataFrame]
    dividends: Dict[str, pd.DataFrame]
    splits: Dict[str, pd.DataFrame]
    treasury: pd.DataFrame
    file_hashes: Dict[str, str]


@dataclass
class OE21OfflineFixture:
    """Complete synthetic fixture bundle: A (M2A-shaped), B (M2B-shaped), and underlying causal series."""

    m2a_df: pd.DataFrame
    m2b_df: pd.DataFrame
    series: OE21SeriesBundle
    tickers: List[str]
    weeks: List[str]
    spec: Dict[str, Any]


def load_spec(path: Path | str = FIXTURE_PATH) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _synth_treasury(sessions: Sequence[dt.date], base_rate: float, slope: float) -> pd.DataFrame:
    d0 = sessions[0]
    rows = []
    for d in sessions:
        yr = (d - d0).days / 365.0
        y1m = max(0.005, base_rate + slope * yr)
        rows.append({"date": d, "y1m": float(y1m)})
    return pd.DataFrame(rows)


def _synth_dividends(sessions: Sequence[dt.date], annual_div: float) -> pd.DataFrame:
    if annual_div <= 0.0:
        return pd.DataFrame(columns=["ex_date", "amount"])
    q_amt = float(annual_div / 4.0)
    by_ym: Dict[Tuple[int, int], dt.date] = {}
    for d in sessions:
        if d.month in (3, 6, 9, 12) and (d.year, d.month) not in by_ym and d.day >= 10:
            by_ym[(d.year, d.month)] = d
    rows = [{"ex_date": by_ym[k], "amount": q_amt} for k in sorted(by_ym)]
    return pd.DataFrame(rows, columns=["ex_date", "amount"])


def _synth_bars(
    sessions: Sequence[dt.date],
    ts: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    spot0 = float(ts["spot0"])
    base_sig = float(ts["base_sigma"])
    sp_start = dt.date.fromisoformat(str(ts["spike_start"]))
    sp_end = dt.date.fromisoformat(str(ts["spike_end"]))
    sp_mult = float(ts["spike_mult"])
    adj_closes: List[float] = [spot0]
    raw_closes: List[float] = [spot0]
    sqrt_dt = 1.0 / math.sqrt(252.0)
    for i in range(1, len(sessions)):
        d = sessions[i]
        sig = base_sig * sp_mult if (sp_start <= d <= sp_end) else base_sig
        z = float(rng.standard_normal())
        ret = -0.5 * (sig ** 2) / 252.0 + sig * sqrt_dt * z
        c_next = adj_closes[-1] * math.exp(ret)
        adj_closes.append(c_next)
        raw_closes.append(c_next)
    adj_df = pd.DataFrame({"session_date": list(sessions), "close": adj_closes})
    raw_df = pd.DataFrame({"session_date": list(sessions), "close": raw_closes})
    return adj_df, raw_df


def build_offline_fixture(
    bridge: Optional[BatchPricerBridge] = None,
    spec_path: Path | str = FIXTURE_PATH,
    tickers_subset: Optional[Sequence[str]] = None,
    max_weeks: Optional[int] = None,
) -> OE21OfflineFixture:
    """Build deterministic synthetic M2A/M2B frames and matching causal series without private cache."""
    spec = load_spec(spec_path)
    use_bridge: BatchPricerBridge = bridge if bridge is not None else m2afx.StubBatchBridge()
    d_start = dt.date.fromisoformat(str(spec["bars_start"]))
    d_end = dt.date.fromisoformat(str(spec["bars_end"]))
    sessions = expected_sessions(d_start, d_end)
    treasury = _synth_treasury(sessions, float(spec["base_rate"]), float(spec["rate_slope_per_year"]))
    sched = ms.weekly_schedule()
    weeks = [r["week_wednesday"].isoformat() for r in sched]
    week_indices = [int(w) for w in spec["week_indices"]]
    if max_weeks is not None:
        week_indices = week_indices[: int(max_weeks)]
    dte_days = int(spec["dte_days"])
    t_years = dte_days / 365.0
    half_spread = float(spec["half_spread_rel"])
    mid_steps = int(spec["mid_generation_steps"])

    single_leg_map: Dict[Tuple[str, int], str] = {
        (str(s["ticker"]), int(s["week_pos"])): str(s["keep_option_type"])
        for s in spec.get("single_leg_specs", [])
    }

    adj_bars: Dict[str, pd.DataFrame] = {}
    raw_bars: Dict[str, pd.DataFrame] = {}
    dividends: Dict[str, pd.DataFrame] = {}
    splits: Dict[str, pd.DataFrame] = {}

    tickers = list(spec["tickers"].keys())
    if tickers_subset is not None:
        allow = set(tickers_subset)
        tickers = [t for t in tickers if t in allow]
    rng_root = int(spec["rng_seed"])

    # Pass 1: generate causal series and leg specifications
    leg_specs: List[Dict[str, Any]] = []
    for t_ord, ticker in enumerate(tickers):
        ts = spec["tickers"][ticker]
        if ts.get("absent"):
            continue
        rng = np.random.default_rng(rng_root + 1009 * (t_ord + 1))
        adj_df, raw_df = _synth_bars(sessions, ts, rng)
        div_df = _synth_dividends(sessions, float(ts["annual_div"]))
        spl_df = pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"])
        adj_bars[ticker] = adj_df
        raw_bars[ticker] = raw_df
        dividends[ticker] = div_df
        splits[ticker] = spl_df

        adj_dates = list(adj_df["session_date"])
        adj_closes = [float(c) for c in adj_df["close"]]
        rets = st.log_returns(adj_closes)
        sidx = st.SessionIndex(adj_dates)
        raw_map = {r.session_date: float(r.close) for r in raw_df.itertuples(index=False)}

        for w_pos, w_idx in enumerate(week_indices):
            item = sched[w_idx]
            d = item["scheduled_date"]
            if d is None or d not in raw_map:
                continue
            spot = raw_map[d]
            vols = st.trailing_vols(adj_dates, rets, d, sidx)
            j = bisect_left(adj_dates, d) - 1
            ewma = m2b.ewma_vol_bundle(adj_dates, rets, j, sidx, lam_pre=None, min_n=m2b.TRACK2_MIN_CONTIGUOUS)
            rate = ms.lagged_treasury_rate(treasury, d)
            if not (vols["ok"] and ewma["ok"] and rate["ok"]):
                continue
            div = st.normalised_ttm_dividends(div_df, spl_df, d)
            q = math.log(1.0 + div["total"] / spot)
            expiry = d + dt.timedelta(days=dte_days)
            exdiv_flag = ms.ex_dividend_in_window(div_df, d, expiry)
            strike = float(round(spot * float(ts["strike_rel"])))
            iv_ratio = float(ts["iv_ratio"]) * (1.0 + 0.03 * (1 if w_pos % 2 == 0 else -1))
            # Synthetic market mid uses a blend of true vol_ewma_097 and vol_60d scaled by iv_ratio
            mid_vol = max(0.05, (0.65 * float(ewma["ewma_097"]) + 0.35 * float(vols["vol_60d"])) * iv_ratio)
            keep_one = single_leg_map.get((ticker, w_pos))
            cps = [keep_one] if keep_one is not None else ["call", "put"]
            paired = len(cps) == 2
            for cp in cps:
                leg_specs.append({
                    "ticker": ticker,
                    "cohort": "SPY" if ticker == dd.REFERENCE else dd.COHORT_OF[ticker],
                    "sector": ts["sector"],
                    "is_reference": ticker == dd.REFERENCE,
                    "dividend_class": m2a.DIVIDEND_CLASS_OF[ticker],
                    "week_wednesday": item["week_wednesday"].isoformat(),
                    "date": d.isoformat(),
                    "week_index": w_idx,
                    "option_type": cp,
                    "expiry": expiry.isoformat(),
                    "dte_days": dte_days,
                    "paired_date": paired,
                    "ex_dividend_in_window_flag": bool(exdiv_flag),
                    "spot": spot,
                    "strike": strike,
                    "T_years": t_years,
                    "rate_r": float(rate["r"]),
                    "div_yield_q": float(q),
                    "vol_20d": float(vols["vol_20d"]),
                    "vol_60d": float(vols["vol_60d"]),
                    "vol_120d": float(vols["vol_120d"]),
                    "vol_20d_lag20": float(vols["vol_20d_lag20"]),
                    "vol_ewma_094": float(ewma["ewma_094"]),
                    "vol_ewma_097": float(ewma["ewma_097"]),
                    "vol_bucket": m1d.classify_bucket(vols["vol_120d"]),
                    "regime_cooldown": bool(vols["vol_20d"] < vols["vol_60d"]),
                    "regime_label": "cooldown" if vols["vol_20d"] < vols["vol_60d"] else "rising_or_flat",
                    "ewma_n_contiguous_returns": int(ewma["n_contiguous_returns"]),
                    "ewma_span_start_date": str(ewma["span_start_date"]),
                    "mid_vol": mid_vol,
                })

    # Pass 2: batch price all European & American arms through the active bridge
    n = len(leg_specs)
    reqs: List[Dict[str, Any]] = []
    for lg in leg_specs:
        base_args = (lg["option_type"], lg["spot"], lg["strike"], lg["T_years"], lg["rate_r"], lg["div_yield_q"])
        reqs.append(european_price_request(*base_args, lg["vol_20d"]))
        reqs.append(european_price_request(*base_args, lg["vol_60d"]))
        reqs.append(european_price_request(*base_args, lg["vol_ewma_094"]))
        reqs.append(european_price_request(*base_args, lg["vol_ewma_097"]))
        reqs.append(american_price_request(*base_args, lg["vol_60d"], 500))
        reqs.append(american_price_request(*base_args, lg["mid_vol"], mid_steps))
    resp = use_bridge.run(reqs)

    m2a_rows: List[Dict[str, Any]] = []
    m2b_rows: List[Dict[str, Any]] = []
    for i, lg in enumerate(leg_specs):
        p20 = float(resp[6 * i + 0]["price"])
        p60 = float(resp[6 * i + 1]["price"])
        p94 = float(resp[6 * i + 2]["price"])
        p97 = float(resp[6 * i + 3]["price"])
        pa60 = float(resp[6 * i + 4]["price"])
        mid_raw = float(resp[6 * i + 5]["price"])
        bid = mid_raw * (1.0 - half_spread)
        ask = mid_raw * (1.0 + half_spread)
        mid = 0.5 * (bid + ask)
        spot = lg["spot"]
        bps = 1e4 / spot

        ae_e60 = abs(p60 - mid)
        ae_a60 = abs(pa60 - mid)
        ae_20 = abs(p20 - mid)
        ae_94 = abs(p94 - mid)
        ae_97 = abs(p97 - mid)

        m2a_rows.append({
            "ticker": lg["ticker"],
            "cohort": lg["cohort"],
            "sector": lg["sector"],
            "dividend_class": lg["dividend_class"],
            "week_wednesday": lg["week_wednesday"],
            "date": lg["date"],
            "week_index": lg["week_index"],
            "option_type": lg["option_type"],
            "expiry": lg["expiry"],
            "dte_days": lg["dte_days"],
            "paired_date": lg["paired_date"],
            "ex_dividend_in_window_flag": lg["ex_dividend_in_window_flag"],
            "spot": spot,
            "strike": lg["strike"],
            "T_years": lg["T_years"],
            "rate_r": lg["rate_r"],
            "div_yield_q": lg["div_yield_q"],
            "vol_20d": lg["vol_20d"],
            "vol_60d": lg["vol_60d"],
            "vol_120d": lg["vol_120d"],
            "vol_bucket": lg["vol_bucket"],
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "rel_spread": (ask - bid) / mid,
            "euro_bsm_60": p60,
            "amer_60": pa60,
            "eep_60_usd": pa60 - p60,
            "eep_60_bps": (pa60 - p60) * bps,
            "abs_err_euro_bps": ae_e60 * bps,
            "abs_err_amer_bps": ae_a60 * bps,
            "delta_abs_err_bps": (ae_a60 - ae_e60) * bps,
            "signed_err_euro_bps": (p60 - mid) * bps,
            "signed_err_amer_bps": (pa60 - mid) * bps,
        })

        sc60 = ms.spread_score(p60, bid, ask)
        sc94 = ms.spread_score(p94, bid, ask)
        sc97 = ms.spread_score(p97, bid, ask)
        m2b_rows.append({
            "ticker": lg["ticker"],
            "sector": lg["sector"],
            "is_reference": lg["is_reference"],
            "week_wednesday": lg["week_wednesday"],
            "date": lg["date"],
            "option_type": lg["option_type"],
            "source": SOURCE,
            "spot": spot,
            "strike": lg["strike"],
            "expiry": lg["expiry"],
            "dte_days": lg["dte_days"],
            "T_years": lg["T_years"],
            "rate_r": lg["rate_r"],
            "div_yield_q": lg["div_yield_q"],
            "vol_20d": lg["vol_20d"],
            "vol_60d": lg["vol_60d"],
            "vol_120d": lg["vol_120d"],
            "vol_20d_lag20": lg["vol_20d_lag20"],
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "spread": ask - bid,
            "rel_spread": (ask - bid) / mid,
            "model_20d": p20,
            "model_60d": p60,
            "err_60d": sc60["err"],
            "abs_err_60d": sc60["abs_err"],
            "inside_spread_60d": sc60["inside"],
            "dist_outside_60d": sc60["dist_outside"],
            "paired_date": lg["paired_date"],
            "D_bps": (ae_20 - ae_e60) * bps,
            "vol_ewma_094": lg["vol_ewma_094"],
            "model_ewma_094": p94,
            "err_ewma_094": sc94["err"],
            "abs_err_ewma_094": sc94["abs_err"],
            "inside_spread_ewma_094": sc94["inside"],
            "dist_outside_ewma_094": sc94["dist_outside"],
            "vol_ewma_097": lg["vol_ewma_097"],
            "model_ewma_097": p97,
            "err_ewma_097": sc97["err"],
            "abs_err_ewma_097": sc97["abs_err"],
            "inside_spread_ewma_097": sc97["inside"],
            "dist_outside_ewma_097": sc97["dist_outside"],
            "D_ewma094_60": (ae_94 - ae_e60) * bps,
            "D_ewma_094_60": (ae_94 - ae_e60) * bps,
            "D_ewma_097_60": (ae_97 - ae_e60) * bps,
            "bucket": lg["vol_bucket"],
            "regime_cooldown": lg["regime_cooldown"],
            "regime_label": lg["regime_label"],
            "ewma_n_contiguous_returns": lg["ewma_n_contiguous_returns"],
            "ewma_span_start_date": lg["ewma_span_start_date"],
        })

    series = OE21SeriesBundle(
        adj_bars=adj_bars,
        raw_bars=raw_bars,
        dividends=dividends,
        splits=splits,
        treasury=treasury,
        file_hashes={"fixture_spec": m2a.sha256_file(spec_path)},
    )
    return OE21OfflineFixture(
        m2a_df=pd.DataFrame(m2a_rows),
        m2b_df=pd.DataFrame(m2b_rows),
        series=series,
        tickers=tickers,
        weeks=weeks,
        spec=spec,
    )
