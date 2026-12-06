"""Offline regression tests for the M1C multi-ticker stock option-quote study (in-process BSM: no binary/network)."""

from __future__ import annotations

import datetime as dt
import json
import math
from itertools import cycle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helpers import InProcessBridge, synthetic_series
from qtlab_research import m1b_fixture as m1bfx
from qtlab_research import m1b_quotes_study as ms
from qtlab_research import m1c_data as cd
from qtlab_research import m1c_fixture as fx
from qtlab_research import m1c_stocks_study as st
from qtlab_research.nyse_calendar import expected_sessions
from qtlab_research.volatility_study import log_returns

D = dt.date
SPLIT_EX = D(2024, 6, 10)
BOOT_N = 300


# ---------------------------------------------------------------- shared (expensive) fixtures
@pytest.fixture(scope="module")
def fixture_inputs():
    return fx.load_offline_inputs()


@pytest.fixture(scope="module")
def fixture_run(fixture_inputs):
    return st.run_study(fixture_inputs, InProcessBridge(), "offline_fixture", resamples=BOOT_N)


@pytest.fixture(scope="module")
def nvda():
    return fx.load_offline_inputs(["NVDA"]).tickers["NVDA"]


def bars_frame(dates, closes):
    return pd.DataFrame({"session_date": list(dates), "timestamp_utc": [f"{d.isoformat()}T05:00:00Z" for d in dates],
                         "open": closes, "high": closes, "low": closes, "close": closes, "volume": [1] * len(dates)})


def sched_for(*wednesdays):
    out = [r for r in ms.weekly_schedule() if r["week_wednesday"] in wednesdays]
    assert len(out) == len(wednesdays)
    return out


class SeqBridge:
    """Returns a fixed price sequence (call20, call60, put20, put60, ...) regardless of the inputs."""

    def __init__(self, prices):
        self._it = cycle(prices)
        self.calls = []

    def price(self, option_type, spot, strike, expiry, rate, dividend, vol):
        self.calls.append((option_type, spot, strike, expiry, rate, dividend, vol))
        return {"price": next(self._it)}


def hand_ticker(put_bid=3.9, put_ask=4.1, ticker="TST"):
    sessions, closes = synthetic_series(1400, seed=11)
    d = D(2024, 3, 6)
    spot = closes[sessions.index(d)]
    k = float(round(spot))
    e = d + dt.timedelta(days=30)
    rows = []
    for cp, b, a in (("call", 4.9, 5.1), ("put", put_bid, put_ask)):
        rows.append({"date": d, "expiry": e, "strike": k, "cp": cp, "bid": b, "ask": a, "size": 10.0, "symbol": ticker,
                     "contract_id": f"{ticker}{e:%y%m%d}{cp[0].upper()}{int(k * 1000):08d}"})
    ti = cd.TickerInputs(ticker, "Technology", pd.DataFrame(rows), bars_frame(sessions, closes), bars_frame(sessions, closes))
    return ti, spot, k


def treasury():
    return m1bfx.synthetic_treasury()


# ---------------------------------------------------------------- universe, tickers, schedule
def test_universe_sectors_and_reference():
    assert cd.SECTORS == {"Technology": ["NVDA", "MSFT", "AAPL"], "Consumer Staples": ["PG", "KO", "PEP"],
                          "Healthcare": ["JNJ", "MRK", "ABBV"]}
    assert cd.STOCKS == ["NVDA", "MSFT", "AAPL", "PG", "KO", "PEP", "JNJ", "MRK", "ABBV"] and cd.ALL_TICKERS[-1] == "SPY"
    assert cd.parse_tickers(None) == cd.ALL_TICKERS and cd.parse_tickers("nvda, SPY ,nvda") == ["NVDA", "SPY"]
    with pytest.raises(cd.DataError):
        cd.parse_tickers("NVDA,TSLA")


def test_schedule_is_the_96_week_m1b_grid():
    assert len(ms.weekly_schedule()) == 96 and st.PRIMARY_BLOCK == 6 and st.BOOT_SEED == 20260301
    assert st.BOOT_RESAMPLES == 10_000 and st.SENSITIVITY_BLOCKS == (2, 4, 6, 8, 12)


# ---------------------------------------------------------------- standard contracts / collisions / sizes
def test_standard_ticker_chain_excludes_adjusted_roots_and_other_symbols_with_counts():
    df = pd.DataFrame([
        {"date": D(2024, 3, 6), "expiry": D(2024, 4, 5), "strike": 100.0, "cp": "call", "bid": 1.0, "ask": 1.1,
         "symbol": "NVDA", "contract_id": "NVDA240405C00100000"},
        {"date": D(2024, 3, 6), "expiry": D(2024, 4, 5), "strike": 100.0, "cp": "put", "bid": 1.0, "ask": 1.1,
         "symbol": "NVDA", "contract_id": "1NVDA240405P00100000"},
        {"date": D(2024, 3, 6), "expiry": D(2024, 4, 5), "strike": 100.0, "cp": "put", "bid": 1.0, "ask": 1.1,
         "symbol": "NVDL", "contract_id": "NVDL240405P00100000"}])
    chain, counts = cd.standard_ticker_chain(df, "NVDA")
    assert list(chain["contract_id"]) == ["NVDA240405C00100000"]
    assert counts == {"n_option_rows_loaded": 3, "n_excluded_other_symbol": 1,
                      "n_excluded_adjusted_or_other_root": 1, "n_option_rows_standard": 1}


def test_fixture_adjusted_roots_excluded_and_duplicate_key_marks_leg_collision(fixture_run):
    res, cov = fixture_run.results, fixture_run.coverage.set_index("ticker")
    assert cov.loc["MRK", "n_excluded_adjusted_root_rows"] > 0 and not res["contract_id"].dropna().str.startswith("1").any()
    assert cov.loc["MRK", "n_duplicate_key_rows"] > 0 and cov.loc["MRK", "n_duplicate_collision_legs"] == 1
    log = fixture_run.log
    row = log[(log["ticker"] == "MRK") & (log["week_index"] == 10)].iloc[0]
    assert row["call_status"] == "duplicate_or_adjusted_contract_collision" and row["put_status"] == "valid"
    assert row["status"] == "partial_single_leg"
    mrk10 = res[(res["ticker"] == "MRK") & (res["week_wednesday"] == row["week_wednesday"])]
    assert list(mrk10["option_type"]) == ["put"] and not mrk10["paired_date"].any()


def test_missing_quote_sizes_are_recorded_not_fatal(fixture_run):
    jnj = fixture_run.results[fixture_run.results["ticker"] == "JNJ"]
    assert len(jnj) > 150 and jnj["size"].isna().all() and not jnj["quote_size_present"].astype(bool).any()
    assert fixture_run.results[fixture_run.results["ticker"] == "KO"]["quote_size_present"].all()
    assert set(jnj["last_quote_time"]) == {"unknown"} and jnj["quote_age_seconds"].isna().all()
    assert set(jnj["quote_freshness_status"]) == {"unknown"}


# ---------------------------------------------------------------- dividends, splits, basis
def test_parse_corporate_actions_formats():
    div = {"symbol": "NVDA", "ex_date": "2024-03-06", "rate": 0.04}
    fwd = {"symbol": "NVDA", "ex_date": "2024-06-10", "new_rate": 10, "old_rate": 1}
    rev = {"symbol": "NVDA", "ex_date": "2030-01-02", "new_rate": 1, "old_rate": 10}
    other = {"symbol": "AAPL", "ex_date": "2024-03-06", "rate": 9.0}
    for obj in ({"corporate_actions": {"cash_dividends": [div, other], "forward_splits": [fwd], "reverse_splits": [rev]}},
                {"cash_dividends": {"NVDA": [div], "AAPL": [other]}, "forward_splits": {"NVDA": [fwd]}, "reverse_splits": [rev]},
                {"NVDA": {"cash_dividends": [div], "forward_splits": [fwd], "reverse_splits": [rev]}},
                [div, other, fwd, rev]):
        divs, splits = cd.parse_corporate_actions(obj, "NVDA")
        assert list(divs["amount"]) == [0.04] and divs["ex_date"].iloc[0] == D(2024, 3, 6)
        assert list(splits["ratio"]) == [10.0, 0.1] and list(splits["ex_date"]) == [SPLIT_EX, D(2030, 1, 2)]
    with pytest.raises(cd.DataError):
        cd.parse_corporate_actions([{"symbol": "X", "ex_date": "2024-01-01", "new_rate": 0, "old_rate": 1}], "X")


def test_split_dividend_normalisation_uses_strict_ex_date_ordering(nvda):
    div, spl = nvda.dividends, nvda.splits
    pre = st.normalised_ttm_dividends(div, spl, D(2024, 6, 5))                      # before the split: nothing to adjust
    assert pre["total_raw"] == pytest.approx(0.08) and pre["total"] == pre["total_raw"] and pre["n_splits_applied"] == 0
    post = st.normalised_ttm_dividends(div, spl, D(2024, 9, 4))                     # 2 pre-split dividends /10, 2024-06-11 as is
    assert post["total_raw"] == pytest.approx(0.09)
    assert post["total"] == pytest.approx(0.04 / 10 + 0.04 / 10 + 0.01, abs=1e-15) and post["n_splits_applied"] == 2
    assert post["factors"] == [10.0, 10.0, 1.0]
    on_split_day = st.normalised_ttm_dividends(div, spl, SPLIT_EX)                  # split_ex <= d applies, d included
    assert on_split_day["n_splits_applied"] == 2 and on_split_day["total"] == pytest.approx(0.008)
    same_day = pd.DataFrame({"ex_date": [SPLIT_EX], "amount": [0.5]})                # dividend ex == split ex: NOT adjusted
    assert st.normalised_ttm_dividends(same_day, spl, D(2024, 9, 4))["total"] == 0.5
    rev = pd.DataFrame({"ex_date": [D(2024, 7, 1)], "old_rate": [10.0], "new_rate": [1.0], "ratio": [0.1]})
    assert st.normalised_ttm_dividends(same_day.assign(ex_date=D(2024, 6, 1)), rev, D(2024, 9, 4))["total"] == pytest.approx(5.0)


def test_fixture_nvda_rows_use_normalised_dividends_on_raw_post_split_spot(fixture_run, fixture_inputs):
    n = fixture_run.results[(fixture_run.results["ticker"] == "NVDA")]
    post = n[n["date"] >= "2024-06-12"].iloc[0]
    assert post["ttm_dividend_raw"] > post["ttm_dividend"] > 0 and "10" in post["dividend_split_factors"]
    assert post["div_yield_q"] == pytest.approx(math.log(1 + post["ttm_dividend"] / post["spot"]), abs=1e-15)
    pre = n[n["date"] <= "2024-06-05"].iloc[0]
    assert pre["ttm_dividend_raw"] == pre["ttm_dividend"] and pre["n_splits_applied"] == 0
    adj = fixture_inputs.tickers["NVDA"].adj_bars.set_index("session_date")["close"]      # split-adjusted series
    assert pre["spot"] / adj[D.fromisoformat(pre["date"])] == pytest.approx(10.0, rel=1e-12)   # raw spot is on the x10 scale
    assert post["spot"] / adj[D.fromisoformat(post["date"])] == pytest.approx(1.0, rel=1e-12)
    assert set(n["split_basis_status"]) <= {"verified_raw_basis", "verified_raw_basis_strike_only"}


def test_verify_split_basis_statuses():
    ok = st.verify_split_basis(100.0, 100.0, 5.0, 4.0, 30 / 365, 0.04, [])
    assert ok["status"] == "verified_raw_basis" and not ok["flagged"] and ok["parity_spot_ratio"] == pytest.approx(1.0, abs=0.02)
    assert st.verify_split_basis(100.0, 100.0, 5.0, None, 0.1, 0.04)["status"] == "verified_raw_basis_strike_only"
    v = st.verify_split_basis(850.0, 85.0, 5.0, 4.0, 0.08, 0.04, [10.0])
    assert v["status"] == "flag_vendor_appears_split_adjusted" and v["flagged"]
    assert st.verify_split_basis(850.0, 85.0, 5.0, 4.0, 0.08, 0.04, [])["status"] == "flag_strike_and_parity_mismatch"
    assert st.verify_split_basis(850.0, 85.0, 5.0, None, 0.08, 0.04, [])["status"] == "flag_strike_far_from_spot"
    assert st.verify_split_basis(100.0, 100.0, 5.0, 40.0, 0.08, 0.04, [])["status"] == "flag_parity_spot_mismatch"


def test_vendor_split_adjusted_chain_is_flagged_and_excluded_from_results(nvda):
    sched = sched_for(D(2024, 3, 6), D(2024, 6, 12))
    ok = st.run_ticker(nvda, treasury(), InProcessBridge(), "offline_fixture", sched)
    assert list(ok.log["status"]) == ["ok", "ok"]
    ch = nvda.options.copy()
    pre = ch["date"] < SPLIT_EX                        # vendor retro-adjusts pre-split chains to the post-split basis
    for col in ("strike", "bid", "ask"):
        ch.loc[pre, col] = ch.loc[pre, col] / 10.0
    ch["contract_id"] = ch["contract_id"]
    bad_inputs = cd.TickerInputs("NVDA", "Technology", ch, nvda.raw_bars, nvda.adj_bars, nvda.dividends, nvda.splits)
    bad = st.run_ticker(bad_inputs, treasury(), InProcessBridge(), "offline_fixture", sched)
    row = bad.log.iloc[0]
    assert row["status"] == "excluded" and row["split_basis_status"] == "flag_vendor_appears_split_adjusted"
    assert row["exclusion_reason"] == "split_basis_mismatch:flag_vendor_appears_split_adjusted"
    assert set(bad.results["date"]) == {"2024-06-12"}


# ---------------------------------------------------------------- 120d yardstick + pre-study calibration
def _indep_vol(closes, j, n):
    r = np.diff(np.log(np.asarray(closes[j - n: j + 1], float)))
    return float(np.std(r, ddof=1) * math.sqrt(252))


def test_pre_study_median_matches_independent_computation_and_is_strictly_causal(nvda):
    dates = list(nvda.adj_bars["session_date"])
    closes = [float(c) for c in nvda.adj_bars["close"]]
    cal = st.pre_study_calibration(dates, closes)
    pos = {d: i for i, d in enumerate(dates)}
    expect = []
    for u in expected_sessions(D(2022, 3, 1), D(2024, 2, 29)):
        j = pos[u] - 1                                  # last close strictly before u
        expect.append(_indep_vol(closes, j, 120))
    assert cal["n_sessions"] == cal["n_expected_sessions"] == len(expect) > 480        # warm-up from 2021-09-01 suffices
    assert cal["median"] == pytest.approx(float(np.median(expect)), rel=1e-12)
    # mutate every close on/after the last calibration session: m_i is bitwise unchanged
    last_u = pos[D(2024, 2, 29)]
    mut = list(closes)
    for i in range(last_u, len(mut)):
        mut[i] = mut[i] * 7.31 + i
    assert st.pre_study_calibration(dates, mut)["median"] == cal["median"]
    # mutating a close inside the warm-up/calibration window does change it
    mut2 = list(closes)
    mut2[pos[D(2023, 5, 3)]] *= 1.5
    assert st.pre_study_calibration(dates, mut2)["median"] != cal["median"]
    # too little warm-up -> fewer calibration sessions (never silently padded)
    short = st.pre_study_calibration(dates[30:], closes[30:])
    assert short["n_sessions"] < short["n_expected_sessions"]


def test_vol_bundle_is_causal_contiguous_and_includes_lag20(nvda):
    dates = list(nvda.adj_bars["session_date"])
    closes = [float(c) for c in nvda.adj_bars["close"]]
    idx = st.SessionIndex(dates)
    d = D(2024, 9, 4)
    v = st.trailing_vols(dates, log_returns(closes), d, idx)
    j = dates.index(d) - 1
    assert v["ok"] and v["last_return_date"] == dates[j]
    assert v["vol_120d"] == pytest.approx(_indep_vol(closes, j, 120), rel=1e-12)
    assert v["vol_20d"] == pytest.approx(_indep_vol(closes, j, 20), rel=1e-12)
    assert v["vol_20d_lag20"] == pytest.approx(_indep_vol(closes, j - 20, 20), rel=1e-12)   # non-overlapping prior 20d window
    mut = list(closes)
    for i in range(j + 1, len(mut)):                    # close on d and later cannot matter
        mut[i] *= 3.0
    v2 = st.trailing_vols(dates, log_returns(mut), d, idx)
    assert all(v2[k] == v[k] for k in ("vol_20d", "vol_60d", "vol_120d", "vol_20d_lag20"))
    mut3 = list(closes)
    mut3[j] *= 1.2                                      # the previous close does matter
    assert st.trailing_vols(dates, log_returns(mut3), d, idx)["vol_120d"] != v["vol_120d"]
    # M1B 20/60 identity
    m1b = ms.previous_session_vols(dates, closes, d)
    assert m1b["vol_20d"] == v["vol_20d"] and m1b["vol_60d"] == v["vol_60d"]


def test_missing_session_inside_120d_window_makes_yardstick_unavailable(nvda):
    dates = list(nvda.adj_bars["session_date"])
    closes = [float(c) for c in nvda.adj_bars["close"]]
    d = D(2024, 9, 4)
    j = dates.index(d) - 1
    for drop, expect_vol60_ok in ((j - 100, True), (j - 30, False)):          # outside / inside the 61-close window
        ds, cs = dates[:drop] + dates[drop + 1:], closes[:drop] + closes[drop + 1:]
        out = st.trailing_vols(ds, log_returns(cs), d, st.SessionIndex(ds))
        assert not out["ok"]
        assert ("missing_expected_session_in_window(" in out["reason"]) is (not expect_vol60_ok)
        assert "missing_expected_session_in_120d_window(" in out["reason"]
    ds, cs = dates[:j], closes[:j]                                           # previous session absent
    assert "previous_session_missing" in st.trailing_vols(ds, log_returns(cs), d, st.SessionIndex(ds))["reason"]


# ---------------------------------------------------------------- contract-level D, call/put pairing, ticker weighting
def test_contract_d_in_bps_and_equal_call_put_weight():
    ti, spot, k = hand_ticker()
    bridge = SeqBridge([5.30, 4.95, 4.40, 3.70])
    run = st.run_ticker(ti, treasury(), bridge, "offline_fixture", sched_for(D(2024, 3, 6)))
    res = run.results
    assert list(res["option_type"]) == ["call", "put"] and res["paired_date"].all()
    call, put = res.iloc[0], res.iloc[1]
    assert call["D_bps"] == pytest.approx(1e4 * ((5.30 - 5.0) - (5.0 - 4.95)) / spot, rel=1e-12)    # |5.30-5| - |4.95-5|
    assert put["D_bps"] == pytest.approx(1e4 * ((4.40 - 4.0) - (4.0 - 3.70)) / spot, rel=1e-12)
    assert call["D_bps"] == pytest.approx(2500.0 / spot, rel=1e-12) and put["D_bps"] == pytest.approx(1000.0 / spot, rel=1e-12)
    sc = st.paired_scores(res)
    assert len(sc) == 1 and sc["D_bps"].iloc[0] == pytest.approx(0.5 * (2500.0 + 1000.0) / spot, rel=1e-12)
    assert set(res["benchmark_label"]) == {"European BSM benchmark for American-style equity/ETF options"}
    # S, K, T, r, q held fixed across the two vol runs; only vol differs
    assert len(bridge.calls) == 4
    for a, b in ((0, 1), (2, 3)):
        assert bridge.calls[a][1:6] == bridge.calls[b][1:6] and bridge.calls[a][6] != bridge.calls[b][6]
    assert bridge.calls[0][1] == spot and bridge.calls[0][2] == k


def test_single_leg_dates_are_not_paired_and_do_not_form_a_ticker_date_score():
    ti, spot, k = hand_ticker(put_bid=3.0, put_ask=5.0)                       # 50% relative spread -> put fails the filter
    run = st.run_ticker(ti, treasury(), SeqBridge([5.30, 4.95]), "offline_fixture", sched_for(D(2024, 3, 6)))
    assert list(run.results["option_type"]) == ["call"] and not run.results["paired_date"].any()
    assert run.log.iloc[0]["status"] == "partial_single_leg" and run.log.iloc[0]["strike"] == k   # strike NOT switched
    assert len(st.paired_scores(run.results)) == 0


def test_equal_ticker_weighting_not_pooled_observations():
    W = 8
    weeks = [f"w{i}" for i in range(W)]
    Dm = np.full((W, 2), np.nan)
    Dm[:, 0] = [10, 10, 10, 10, 0, 0, 0, 0]              # ticker A: 8 paired weeks, high on weeks 0-3
    Dm[0, 1], Dm[1, 1] = -4.0, 0.0                       # ticker B: only 2 paired weeks (high, low)
    paired = ~np.isnan(Dm)
    vol = np.full((W, 2), 0.2)
    flag = np.zeros((W, 2), bool)
    flag[:4, 0] = True
    flag[0, 1] = True
    panel = st.Panel(["A", "B"], weeks, Dm, paired, vol, flag)
    out = st.regime_contrast_test(panel, flag, st._CountsCache(W, 200, 1))
    assert out["per_stock"]["A"]["contrast"] == 10.0 and out["per_stock"]["B"]["contrast"] == -4.0
    assert out["contrast_mean"] == 3.0 and out["high_mean"] == pytest.approx((10 - 4) / 2) and out["low_mean"] == 0.0
    pooled = (np.nansum(np.where(flag & paired, Dm, 0)) / (flag & paired).sum()
              - np.nansum(np.where(~flag & paired, Dm, 0)) / (~flag & paired).sum())
    assert pooled != out["contrast_mean"]
    # a ticker lacking a regime is excluded and listed, not zero-filled
    Dm2 = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, np.nan], [4.0, np.nan]])
    f2 = np.array([[True, True], [False, True], [True, False], [False, False]])
    p2 = st.Panel(["A", "B"], weeks[:4], Dm2, ~np.isnan(Dm2), np.full((4, 2), 0.2), f2)
    o2 = st.regime_contrast_test(p2, f2, st._CountsCache(4, 50, 1))
    assert o2["stocks_with_both_regimes"] == ["A"] and o2["stocks_missing_a_regime"] == {"B": "no_low_regime_week"}


# ---------------------------------------------------------------- joint week-block bootstrap
def _brute_force_contrasts(Dm, flag, block, R, seed):
    W = Dm.shape[0]
    rng = np.random.default_rng(seed)
    nb = math.ceil(W / block)
    starts = rng.integers(0, W, size=(R, nb))
    out = []
    for r in range(R):
        weeks = [(s + i) % W for s in starts[r] for i in range(block)][:W]
        con = []
        for j in range(Dm.shape[1]):
            hi = [Dm[w, j] for w in weeks if flag[w, j]]
            lo = [Dm[w, j] for w in weeks if not flag[w, j]]
            if hi and lo:
                con.append(np.mean(hi) - np.mean(lo))
        out.append(np.mean(con) if con else np.nan)
    return np.array(out)


def test_week_block_bootstrap_is_deterministic_matches_brute_force_and_m1b_rng():
    rng = np.random.default_rng(5)
    W = 30
    Dm = rng.normal(0, 5, size=(W, 3))
    flag = rng.random((W, 3)) > 0.5
    weeks = [f"w{i}" for i in range(W)]
    panel = st.Panel(["A", "B", "C"], weeks, Dm, np.ones((W, 3), bool), np.zeros((W, 3)), flag)
    a = st.regime_contrast_test(panel, flag, st._CountsCache(W, BOOT_N, st.BOOT_SEED))
    b = st.regime_contrast_test(panel, flag, st._CountsCache(W, BOOT_N, st.BOOT_SEED))
    assert a["bootstrap_primary"] == b["bootstrap_primary"] and a["block_length_sensitivity"] == b["block_length_sensitivity"]
    brute = _brute_force_contrasts(Dm, flag, st.PRIMARY_BLOCK, BOOT_N, st.BOOT_SEED)
    lo, hi = np.percentile(brute[~np.isnan(brute)], [2.5, 97.5])
    assert a["bootstrap_primary"]["ci95_low"] == pytest.approx(lo, abs=1e-10)
    assert a["bootstrap_primary"]["ci95_high"] == pytest.approx(hi, abs=1e-10)
    assert [s["block_length"] for s in a["block_length_sensitivity"]] == [2, 4, 6, 8, 12]
    counts = st.week_block_counts(W, 6, BOOT_N, st.BOOT_SEED)
    assert (counts.sum(axis=1) == W).all()
    x = rng.normal(size=W)                              # same RNG stream as the M1B circular block bootstrap
    assert np.allclose(counts @ x / W, ms.circular_block_bootstrap_means(x, 6, BOOT_N, st.BOOT_SEED), atol=1e-12)
    other = st.regime_contrast_test(panel, flag, st._CountsCache(W, BOOT_N, st.BOOT_SEED + 1))
    assert other["bootstrap_primary"]["ci95_low"] != a["bootstrap_primary"]["ci95_low"]


def test_bootstrap_resamples_whole_calendar_weeks_jointly_across_tickers():
    W = 24
    rng = np.random.default_rng(3)
    base = rng.normal(0, 3, size=W)
    flag1 = rng.random(W) > 0.5
    flag = np.stack([flag1, flag1], axis=1)
    Dm = np.stack([base, -base], axis=1)                # B is exactly -A in every week
    panel = st.Panel(["A", "B"], [f"w{i}" for i in range(W)], Dm, np.ones((W, 2), bool), np.zeros((W, 2)), flag)
    out = st.regime_contrast_test(panel, flag, st._CountsCache(W, BOOT_N, 7))
    b = out["bootstrap_primary"]
    assert out["per_stock"]["A"]["contrast"] != 0 and out["contrast_mean"] == 0.0
    # joint week resampling keeps A and -A aligned in every replicate, so the equal-weight contrast is identically zero
    assert b["ci95_low"] == 0.0 and b["ci95_high"] == 0.0 and b["bootstrap_se"] == 0.0
    ind = st.Panel(["A", "B"], panel.weeks, np.stack([base, -np.roll(base, 5)], axis=1), np.ones((W, 2), bool), np.zeros((W, 2)), flag)
    assert st.regime_contrast_test(ind, flag, st._CountsCache(W, BOOT_N, 7))["bootstrap_primary"]["bootstrap_se"] > 0


def test_common_date_sensitivity_uses_only_weeks_paired_for_every_eligible_ticker():
    W = 8
    Dm = np.full((W, 3), np.nan)
    Dm[0:6, 0] = [1, 2, 3, 4, 5, 6]
    Dm[2:8, 1] = [1, 2, 3, 4, 5, 6]
    Dm[:, 2] = np.nan                                   # third ticker never paired -> not part of the intersection
    panel = st.Panel(["A", "B", "C"], [f"w{i}" for i in range(W)], Dm, ~np.isnan(Dm), np.zeros((W, 3)), np.zeros((W, 3), bool))
    mask, tick = st.common_week_mask(panel)
    assert list(np.where(mask)[0]) == [2, 3, 4, 5] and tick == ["A", "B"]


def test_study_level_common_date_sensitivity_matches_independent_intersection(fixture_run):
    s = fixture_run.summary
    sc = fixture_run.scores
    sc = sc[sc["ticker"] != "SPY"]
    sets = [set(g["week_wednesday"]) for _, g in sc.groupby("ticker")]
    common = set.intersection(*sets)
    sens = s["sensitivity_common_dates"]
    assert sens["n_common_weeks"] == len(common) > 40 and set(sens["common_date_tickers"]) == set(sc["ticker"])
    assert sens["n_paired_ticker_weeks"] == len(common) * len(sets)
    assert "within-sample" in s["sensitivity_within_sample_median"]["label"].lower()


# ---------------------------------------------------------------- full-study aggregation (fixture)
def test_primary_hypothesis_matches_independent_recomputation_from_contract_rows(fixture_run):
    res = fixture_run.results
    m_i = {t: c["median"] for t, c in fixture_run.summary["pre_study_medians"].items()}
    paired = res[res["paired_date"] & (res["ticker"] != "SPY")]
    contrasts = []
    for t, g in paired.groupby("ticker"):
        per_date = g.groupby("date").agg(D=("D_bps", "mean"), v=("vol_120d", "first"), n=("D_bps", "size"))
        assert (per_date["n"] == 2).all()
        hi, lo = per_date[per_date["v"] > m_i[t]]["D"], per_date[per_date["v"] <= m_i[t]]["D"]
        if len(hi) and len(lo):
            contrasts.append(hi.mean() - lo.mean())
    prim = fixture_run.summary["hypothesis_primary"]
    assert prim["n_stocks_with_both_regimes"] == len(contrasts) == 8
    assert prim["contrast_mean"] == pytest.approx(float(np.mean(contrasts)), abs=1e-10)
    assert prim["high_mean"] - prim["low_mean"] == pytest.approx(prim["contrast_mean"], abs=1e-10)
    b = prim["bootstrap_primary"]
    assert b["resamples"] == BOOT_N and b["seed"] == 20260301 and b["block_length"] == 6
    assert b["ci95_low"] <= b["ci95_high"] and 0.0 < b["p_value_two_sided"] <= 1.0


def test_ticker_summary_equal_weight_and_regime_split(fixture_run):
    ts = fixture_run.ticker_summary.set_index("ticker")
    res = fixture_run.results
    n = res[(res["ticker"] == "NVDA") & res["paired_date"]]
    per_date = n.groupby("date")["D_bps"].mean()
    assert ts.loc["NVDA", "mean_D_bps"] == pytest.approx(per_date.mean(), rel=1e-12)
    assert ts.loc["NVDA", "pct_weeks_favoring_20d"] == pytest.approx(100.0 * (per_date < 0).mean(), rel=1e-12)
    assert ts.loc["NVDA", "n_high_weeks"] + ts.loc["NVDA", "n_low_weeks"] == ts.loc["NVDA", "n_paired_dates"]
    cross = fixture_run.summary["cross_section"]
    stocks = ts[(~ts["is_reference"]) & (ts["status"] == "ok")]
    assert cross["mean_D_bps_equal_weight"] == pytest.approx(stocks["mean_D_bps"].mean(), rel=1e-12)
    pooled = res[res["paired_date"] & (res["ticker"] != "SPY")].groupby(["ticker", "date"])["D_bps"].mean().mean()
    assert pooled != pytest.approx(cross["mean_D_bps_equal_weight"], rel=1e-9)     # pooled-by-observation differs
    assert fixture_run.summary["cross_section"]["correlation_m_i_vs_D_i"]["n"] == 8


def test_correlations_known_values():
    c = st.correlations([1, 2, 3, 4], [1, 3, 2, 4])
    assert c["spearman"] == pytest.approx(0.8) and c["pearson"] == pytest.approx(0.8)
    assert st.correlations([1, 2], [1, 2])["pearson"] is None and st.correlations([1, 1, 1], [1, 2, 3])["spearman"] is None


def test_secondary_rising_vs_falling_flag_and_contrast(fixture_run):
    sc = fixture_run.scores
    sc = sc[sc["ticker"] != "SPY"]
    rising = sc["vol_20d"] > sc["vol_20d_lag20"]
    sec = fixture_run.summary["hypothesis_secondary_rising_vs_falling"]
    assert sec["label"].startswith("SECONDARY") and sec["n_paired_ticker_weeks"] == len(sc)
    contrasts = []
    for t, g in sc.assign(r=rising).groupby("ticker"):
        hi, lo = g[g["r"]]["D_bps"], g[~g["r"]]["D_bps"]
        if len(hi) and len(lo):
            contrasts.append(hi.mean() - lo.mean())
            assert sec["per_stock"][t]["n_high"] == len(hi) and sec["per_stock"][t]["n_low"] == len(lo)
    assert sec["contrast_mean"] == pytest.approx(float(np.mean(contrasts)), abs=1e-10)
    assert sec["bootstrap_primary"]["ci95_low"] <= sec["bootstrap_primary"]["ci95_high"]
    assert "n_common_weeks" not in sec


def test_missing_ticker_and_partial_coverage_preserved_in_all_tables(fixture_run):
    cov = fixture_run.coverage.set_index("ticker")
    assert list(cov.index) == cd.ALL_TICKERS
    abbv = cov.loc["ABBV"]
    assert not abbv["options_cache_present"] and abbv["n_dates_both_legs_valid"] == 0 and abbv["n_contract_rows"] == 0
    assert abbv["n_dates_excluded"] == 96 and json.loads(abbv["exclusion_reason_counts"]) == {"ticker_options_cache_missing": 96}
    pg = cov.loc["PG"]
    assert pg["n_dates_both_legs_valid"] == 90 and json.loads(pg["exclusion_reason_counts"]) == {"archive_date_missing": 6}
    assert pg["paired_coverage_pct"] == pytest.approx(100 * 90 / 96, abs=0.01)
    assert cov.loc["NVDA", "n_splits"] == 1 and cov.loc["SPY", "is_reference"]
    ts = fixture_run.ticker_summary.set_index("ticker")
    assert list(ts.index) == cd.ALL_TICKERS and ts.loc["ABBV", "status"] == "no_data" and ts.loc["ABBV", "n_paired_dates"] == 0
    assert ts.loc["SPY", "is_reference"] and not ts.loc["SPY", "in_nine_stock_metrics"]
    sec = fixture_run.sector_summary.set_index("sector")
    assert list(sec.index) == ["Technology", "Consumer Staples", "Healthcare", "Reference"]
    assert sec.loc["Healthcare", "n_tickers"] == 3 and sec.loc["Healthcare", "n_tickers_eligible"] == 2   # ABBV kept, not eligible
    assert sec.loc["Reference", "tickers"] == "SPY" and not sec.loc["Reference", "in_nine_stock_metrics"]
    log = fixture_run.log
    assert (log.groupby("ticker").size() == 96).all() and set(log["ticker"]) == set(cd.ALL_TICKERS)
    assert fixture_run.summary["cross_section"]["stocks_without_data"] == ["ABBV"]


def test_spy_is_reference_only_and_never_pooled(fixture_inputs, fixture_run):
    sub = st.run_study(fixture_inputs, InProcessBridge(), "offline_fixture", ["NVDA", "MSFT", "KO"], resamples=BOOT_N)
    sub_spy = st.run_study(fixture_inputs, InProcessBridge(), "offline_fixture", ["NVDA", "MSFT", "KO", "SPY"], resamples=BOOT_N)
    assert sub.summary["hypothesis_primary"]["contrast_mean"] == sub_spy.summary["hypothesis_primary"]["contrast_mean"]
    assert sub.summary["cross_section"]["mean_D_bps_equal_weight"] == sub_spy.summary["cross_section"]["mean_D_bps_equal_weight"]
    assert list(sub.coverage["ticker"]) == ["NVDA", "MSFT", "KO"] and sub.summary["spy_reference_regression"]["status"] == "not_run"
    assert sub_spy.summary["spy_reference_regression"]["status"] == "match"
    assert "SPY" not in sub_spy.summary["hypothesis_primary"]["per_stock"]


# ---------------------------------------------------------------- SPY regression against M1B
def test_spy_reference_matches_m1b_outputs_exactly(fixture_run):
    m1b, _ = ms.run_schedule(m1bfx.load_offline_inputs(), InProcessBridge(), "offline_fixture")
    spy = fixture_run.results[fixture_run.results["ticker"] == "SPY"].reset_index(drop=True)
    assert len(spy) == len(m1b) > 150
    for col in st.REGRESSION_COLUMNS + ["inside_spread_20d", "inside_spread_60d"]:
        assert np.array_equal(spy[col].to_numpy(), m1b[col].to_numpy()), col
    assert list(spy["date"]) == list(m1b["date"]) and list(spy["option_type"]) == list(m1b["option_type"])
    reg = fixture_run.summary["spy_reference_regression"]
    assert reg["status"] == "match" and reg["checks"][0]["max_abs_diff"] == 0.0 and reg["checks"][0]["match"]


def test_spy_regression_check_raises_on_any_difference_and_checks_m1b_csv(fixture_inputs, tmp_path):
    ti = fixture_inputs.tickers["SPY"]
    sched = ms.weekly_schedule()[:12]
    run = st.run_ticker(ti, fixture_inputs.treasury, InProcessBridge(), "offline_fixture", sched)
    m1b, _ = ms.run_schedule(ms.StudyInputs(ti.options, ti.raw_bars, ti.adj_bars, fixture_inputs.treasury, ti.dividends),
                             InProcessBridge(), "offline_fixture", sched)
    csv = tmp_path / "spy_m1b_contract_results.csv"
    m1b.to_csv(csv, index=False)
    ok = st.spy_regression_check(ti, fixture_inputs.treasury, InProcessBridge(), run.results, "offline_fixture", sched, csv)
    assert ok["status"] == "match" and len(ok["checks"]) == 2 and all(c["match"] for c in ok["checks"])
    tampered = run.results.copy()
    tampered.loc[tampered.index[0], "model_20d"] += 1e-6
    with pytest.raises(st.RegressionError, match="model_20d"):
        st.spy_regression_check(ti, fixture_inputs.treasury, InProcessBridge(), tampered, "offline_fixture", sched, None)
    bad_csv = m1b.copy()
    bad_csv.loc[bad_csv.index[3], "err_60d"] += 1e-3
    bad_csv.to_csv(csv, index=False)
    with pytest.raises(st.RegressionError, match="err_60d"):
        st.spy_regression_check(ti, fixture_inputs.treasury, InProcessBridge(), run.results, "offline_fixture", sched, csv)
    with pytest.raises(st.RegressionError, match="row sets"):
        st.spy_regression_check(ti, fixture_inputs.treasury, InProcessBridge(), run.results.iloc[1:], "offline_fixture", sched, None)


# ---------------------------------------------------------------- cache loaders, CLI, outputs
def test_cache_layout_loaders_glob_fallback_and_options_dir(fixture_inputs, tmp_path):
    names = ["NVDA", "KO", "SPY"]
    sub = cd.M1CInputs({t: fixture_inputs.tickers[t] for t in names}, fixture_inputs.treasury)
    data = fx.write_cache(tmp_path / "raw", sub)
    # glob fallback for the bars file name and an alternative options dir
    p = data / "m1c" / "NVDA_1Day_sip_adj-raw_2023-11-01_2026-01-05.json"
    p.rename(data / "m1c" / "NVDA_1Day_iex_adj-raw_2023-11-01_2026-02-01.json")
    assert cd.pick_ticker_bars(data, "NVDA", "raw").name == "NVDA_1Day_iex_adj-raw_2023-11-01_2026-02-01.json"
    assert cd.pick_ticker_bars(data, "ABBV", "all") is None
    alt = tmp_path / "alt_options"
    alt.mkdir()
    (data / "m1c" / "options" / "KO_options_2024_2025.csv").rename(alt / "KO_options_2024_2025.csv")
    assert cd.pick_ticker_options(data, "KO") is None and cd.pick_ticker_options(data, "KO", alt).parent == alt
    sched_dates = [r["scheduled_date"] for r in ms.weekly_schedule() if r["scheduled_date"]]
    loaded = cd.load_inputs(data, ["NVDA", "KO", "ABBV", "SPY"], sched_dates, options_dir=alt)
    assert loaded.tickers["NVDA"].options is None and "options_cache_missing" in loaded.tickers["NVDA"].notes   # not in alt
    assert loaded.tickers["KO"].options is not None and loaded.tickers["ABBV"].options is None
    assert "bars_adj_raw_missing" in loaded.tickers["ABBV"].notes and len(loaded.tickers["SPY"].dividends) > 0
    assert len(loaded.provenance["input_files"]) >= 8 and all(len(h) == 64 for h in loaded.provenance["input_files"].values())
    loaded2 = cd.load_inputs(data, ["NVDA", "SPY"], sched_dates)
    assert len(loaded2.tickers["NVDA"].splits) == 1 and loaded2.tickers["NVDA"].splits["ratio"].iloc[0] == 10.0
    sched = sched_for(D(2024, 3, 6), D(2024, 6, 12), D(2025, 6, 4))
    mem = st.run_ticker(fixture_inputs.tickers["NVDA"], fixture_inputs.treasury, InProcessBridge(), "x", sched)
    disk = st.run_ticker(loaded2.tickers["NVDA"], loaded2.treasury, InProcessBridge(), "x", sched)
    assert list(mem.results["strike"]) == list(disk.results["strike"]) and len(disk.results) == 6
    assert np.allclose(mem.results["D_bps"], disk.results["D_bps"], rtol=1e-6, atol=1e-6)   # Treasury % round-trip only
    assert list(mem.results["dividend_split_factors"]) == list(disk.results["dividend_split_factors"])


def test_cli_offline_fixture_subset_writes_all_outputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(st, "PricerBridge", lambda binary=None: InProcessBridge())
    out = tmp_path / "m1c_out"
    rc = st.main(["--offline-fixture", "--tickers", "NVDA,SPY", "--output-dir", str(out), "--bootstrap-resamples", "200"])
    assert rc == 0
    for name in ("summary_metrics.json", "m1c_coverage_table.csv", "m1c_contract_results.csv", "m1c_schedule_log.csv",
                 "m1c_ticker_summary.csv", "m1c_sector_summary.csv", "m1c_high_low_contrast.png"):
        assert (out / name).is_file() and (out / name).stat().st_size > 0, name
    assert (out / "m1c_high_low_contrast.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    s = json.loads((out / "summary_metrics.json").read_text())
    assert s["source"] == "offline_fixture" and s["config"]["tickers"] == ["NVDA", "SPY"]
    assert s["benchmark_label"] == "European BSM benchmark for American-style equity/ETF options"
    assert s["spy_reference_regression"]["status"] == "match" and "NOT market data" in s["provenance"]["warning"]
    res = pd.read_csv(out / "m1c_contract_results.csv")
    assert set(res["source"]) == {"offline_fixture"} and set(res["ticker"]) == {"NVDA", "SPY"}
    cov = pd.read_csv(out / "m1c_coverage_table.csv")
    assert list(cov["ticker"]) == ["NVDA", "SPY"]
    stdout = capsys.readouterr().out
    assert "source=offline_fixture" in stdout and "SPY reference regression vs M1B: match" in stdout


def test_cli_use_cache_end_to_end_on_synthetic_cache(fixture_inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(st, "PricerBridge", lambda binary=None: InProcessBridge())
    sub = cd.M1CInputs({t: fixture_inputs.tickers[t] for t in ("KO", "ABBV")}, fixture_inputs.treasury)
    data = fx.write_cache(tmp_path / "raw", sub)
    out = tmp_path / "out"
    assert st.main(["--use-cache", "--data-dir", str(data), "--tickers", "KO,ABBV", "--output-dir", str(out),
                    "--bootstrap-resamples", "100"]) == 0
    s = json.loads((out / "summary_metrics.json").read_text())
    assert s["source"] == "m1c_cache" and s["spy_reference_regression"]["status"] == "not_run"
    cov = pd.read_csv(out / "m1c_coverage_table.csv").set_index("ticker")
    assert cov.loc["KO", "n_dates_both_legs_valid"] == 96 and cov.loc["ABBV", "n_dates_both_legs_valid"] == 0
    assert bool(cov.loc["ABBV", "options_cache_present"]) is False


def test_interpretation_is_balanced_and_labelled(fixture_run):
    txt = fixture_run.summary["interpretation"]
    assert "European BSM benchmark" in txt and "historical (not implied) volatility" in txt
    assert ("does not exclude zero" in txt) or ("excludes zero" in txt)
    assert "not establish tradable mispricing" in txt


# ---------------------------------------------------------------- M1C-CORR-R1: tie tolerance, contributing counts, leave-NVDA-out
def test_classify_winner_tie_tolerance_absorbs_ieee754_noise():
    assert st.TIE_EPS_BPS == 1e-9
    assert st.classify_winner(-5e-13) == "tie" and st.classify_winner(5e-13) == "tie" and st.classify_winner(0.0) == "tie"
    assert st.classify_winner(-1e-6) == "20d" and st.classify_winner(1e-6) == "60d"
    assert st.classify_winner(-1e-9) == "tie" and st.classify_winner(1e-9) == "tie"      # boundary is inclusive tie
    assert st.classify_winner(-0.2, eps=0.5) == "tie" and st.classify_winner(-0.7, eps=0.5) == "20d"


def test_ticker_summary_tie_counts_use_tolerance_and_sum_to_paired_dates():
    d = [-3.0, -1e-6, -5e-13, 0.0, 5e-13, 1e-6, 2.0, 4.0]
    sc = pd.DataFrame({"ticker": "KO", "D_bps": d, "vol_120d": 0.2})
    log = pd.DataFrame({"status": ["ok"] * len(d)})
    run = st.TickerRun("KO", pd.DataFrame(), log, {}, {})
    panel = st.Panel(["KO"], [f"w{i}" for i in range(len(d))], np.array(d, float)[:, None], np.ones((len(d), 1), bool),
                     np.full((len(d), 1), 0.2), np.zeros((len(d), 1), bool))
    test = {"per_stock": {}, "stocks_missing_a_regime": {}}
    row = st.ticker_summary_table({"KO": run}, sc, panel, test, ["KO"]).iloc[0]
    assert (row["n_weeks_favoring_20d"], row["n_weeks_favoring_60d"], row["n_weeks_tied"]) == (2, 3, 3)
    assert row["n_weeks_favoring_20d"] + row["n_weeks_favoring_60d"] + row["n_weeks_tied"] == row["n_paired_dates"] == 8
    assert row["pct_weeks_favoring_20d"] == pytest.approx(25.0) and row["pct_weeks_favoring_60d"] == pytest.approx(37.5)
    assert row["pct_weeks_tied"] == pytest.approx(37.5)
    assert row["pct_weeks_favoring_20d"] + row["pct_weeks_favoring_60d"] + row["pct_weeks_tied"] == pytest.approx(100.0)
    assert row["mean_D_bps"] == pytest.approx(float(np.mean(d)))            # means are not tolerance-affected
    cols = list(st.ticker_summary_table({"KO": run}, sc, panel, test, ["KO"]).columns)
    assert cols.index("pct_weeks_favoring_20d") < cols.index("mean_vol120_study") < cols.index("n_weeks_favoring_20d")


def test_contributing_vs_available_paired_ticker_weeks_and_leave_nvda_out_inputs():
    W = 6
    weeks = [f"w{i}" for i in range(W)]
    Dm = np.full((W, 3), np.nan)
    Dm[:, 0] = [-60, -70, 5, 6, 4, 7]                   # NVDA-like: high weeks 0-1 strongly favour 20d
    Dm[:, 1] = [10, 12, 1, 2, 3, 2]                     # AAA: contrast positive
    Dm[:4, 2] = [1, 2, 3, 4]                            # MSFT-like: never in the high regime -> not contributing
    paired = ~np.isnan(Dm)
    flag = np.zeros((W, 3), bool)
    flag[:2, 0] = flag[:2, 1] = True
    panel = st.Panel(["NVDA", "AAA", "MSFT"], weeks, Dm, paired, np.zeros((W, 3)), flag)
    out = st.regime_contrast_test(panel, flag, st._CountsCache(W, 50, 1), paired)
    assert out["stocks_missing_a_regime"] == {"MSFT": "no_high_regime_week"}
    assert out["n_paired_ticker_weeks_available"] == int(paired.sum()) == 16
    assert out["n_paired_ticker_weeks_contributing"] == out["n_paired_ticker_weeks"] == 12
    assert out["n_paired_ticker_weeks_contributing"] == sum(v["n_high"] + v["n_low"] for v in out["per_stock"].values())
    # common-date style restriction (weeks 0-3 only)
    common = np.array([True] * 4 + [False] * 2)
    pc = paired & common[:, None]
    oc = st.regime_contrast_test(panel, flag, st._CountsCache(W, 50, 1), pc, blocks=(st.PRIMARY_BLOCK,))
    assert oc["n_paired_ticker_weeks_available"] == 12 and oc["n_paired_ticker_weeks_contributing"] == 8
    assert oc["n_paired_ticker_weeks_contributing"] == sum(v["n_high"] + v["n_low"] for v in oc["per_stock"].values())
    # leave-NVDA-out helper: equal-weight mean of the remaining per-stock contrasts
    diag = st._leave_nvda_out_diagnostic(out)
    rest = [t for t in out["per_stock"] if t != "NVDA"]
    assert diag["remaining_tickers"] == rest == ["AAA"] and diag["n_remaining_stocks"] == 1
    assert diag["contrast_mean"] == pytest.approx(np.mean([out["per_stock"][t]["contrast"] for t in rest]))
    assert diag["contrast_mean"] > out["contrast_mean"] and "exploratory" in diag["note"].lower()
    assert st._leave_nvda_out_diagnostic({"per_stock": {"NVDA": out["per_stock"]["NVDA"]}}) is None
    assert st._leave_nvda_out_diagnostic({"per_stock": {"AAA": out["per_stock"]["AAA"], "BBB": out["per_stock"]["AAA"]}}) is None


def test_study_level_counts_tie_config_and_leave_nvda_out(fixture_run):
    s = fixture_run.summary
    assert s["config"]["tie_tolerance_bps"] == st.TIE_EPS_BPS
    for key in ("hypothesis_primary", "sensitivity_common_dates", "sensitivity_within_sample_median"):
        t = s[key]
        assert t["n_paired_ticker_weeks_contributing"] == t["n_paired_ticker_weeks"]
        assert t["n_paired_ticker_weeks_contributing"] == sum(v["n_high"] + v["n_low"] for v in t["per_stock"].values())
        assert t["n_paired_ticker_weeks_available"] >= t["n_paired_ticker_weeks_contributing"]
    prim = s["hypothesis_primary"]
    assert "leave_nvda_out_diagnostic" not in s["sensitivity_common_dates"]
    diag = prim["leave_nvda_out_diagnostic"]
    rest = [t for t in prim["per_stock"] if t != "NVDA"]
    assert diag["remaining_tickers"] == rest and diag["n_remaining_stocks"] == len(rest) == 7
    assert diag["contrast_mean"] == pytest.approx(np.mean([prim["per_stock"][t]["contrast"] for t in rest]), abs=1e-12)
    assert diag["high_mean"] - diag["low_mean"] == pytest.approx(diag["contrast_mean"], abs=1e-10)
    ts = fixture_run.ticker_summary
    assert (ts["n_weeks_favoring_20d"] + ts["n_weeks_favoring_60d"] + ts["n_weeks_tied"]).where(ts["status"] == "ok").dropna().eq(
        ts["n_paired_dates"].where(ts["status"] == "ok").dropna()).all()
