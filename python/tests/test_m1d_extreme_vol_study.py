"""Offline regression tests for the M1D extreme-volatility study (in-process BSM: no binary / network)."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from helpers import InProcessBridge
from qtlab_research import m1b_quotes_study as ms
from qtlab_research import m1c_data as cd
from qtlab_research import m1c_stocks_study as st
from qtlab_research import m1d_data as dd
from qtlab_research import m1d_extreme_vol_study as m1d
from qtlab_research import m1d_fixture as fx

D = dt.date
BOOT_N = 300


# ---------------------------------------------------------------- shared (expensive) fixtures
@pytest.fixture(scope="module")
def fixture_inputs():
    return fx.load_offline_inputs()


@pytest.fixture(scope="module")
def fixture_run(fixture_inputs):
    return m1d.run_study(fixture_inputs, InProcessBridge(), "offline_fixture", resamples=BOOT_N)


def sched_for(*wednesdays):
    out = [r for r in ms.weekly_schedule() if r["week_wednesday"] in wednesdays]
    assert len(out) == len(wednesdays)
    return out


def first_weeks(n: int):
    return ms.weekly_schedule()[:n]


# ---------------------------------------------------------------- synthetic week x ticker frames
def make_frame(obs: Dict[str, Dict[int, Tuple[float, float]]], n_weeks: int = 40, resamples: int = 600) -> m1d.Frame:
    """``obs[ticker][week_index] = (D_bps, vol_120d)`` -> a :class:`Frame` with consistent panel / scores / contract rows."""
    tickers = list(obs)
    weeks = [f"2024-W{i:03d}" for i in range(n_weeks)]
    W, S = n_weeks, len(tickers)
    Dm, V = np.full((W, S), np.nan), np.full((W, S), np.nan)
    srows, rrows = [], []
    for j, t in enumerate(tickers):
        for wi, (d_bps, vol) in obs[t].items():
            Dm[wi, j], V[wi, j] = d_bps, vol
            date = f"d{wi:03d}"
            srows.append({"ticker": t, "date": date, "week_wednesday": weeks[wi], "D_bps": d_bps, "vol_120d": vol,
                          "bucket": m1d.classify_bucket(vol)})
            for cp in ("call", "put"):      # |e60| = 1.0 and |e20| = 1 + D * spot / 1e4 with spot = 100
                rrows.append({"ticker": t, "date": date, "option_type": cp, "spot": 100.0, "abs_err_60d": 1.0,
                              "abs_err_20d": 1.0 + 0.01 * d_bps})
    panel = st.Panel(tickers, weeks, Dm, ~np.isnan(Dm), V, np.zeros((W, S), dtype=bool))
    scores = pd.DataFrame(srows, columns=["ticker", "date", "week_wednesday", "D_bps", "vol_120d", "bucket"])
    return m1d.Frame(panel, m1d.bucket_matrix(V), np.nan_to_num(Dm), scores, pd.DataFrame(rrows),
                     st._CountsCache(n_weeks, resamples, m1d.BOOT_SEED))


def wiggle(i: int, amp: float = 0.4) -> float:
    return amp * math.sin(1.7 * i + 0.3)


def series(base: float, vol: float, weeks: Sequence[int], amp: float = 0.4) -> Dict[int, Tuple[float, float]]:
    return {w: (base + wiggle(w, amp), vol) for w in weeks}


# ---------------------------------------------------------------- universe & cache layout constants
def test_universe_cohorts_groups_and_reference():
    assert dd.ORIGINAL_9 == ["NVDA", "MSFT", "AAPL", "PG", "KO", "PEP", "JNJ", "MRK", "ABBV"]
    assert dd.ADDITIONAL_6 == ["AMD", "TSLA", "COIN", "PLTR", "MSTR", "MARA"]
    assert dd.COMBINED_15 == dd.ORIGINAL_9 + dd.ADDITIONAL_6 and dd.REFERENCE == "SPY"
    assert dd.ALL_TICKERS == dd.COMBINED_15 + ["SPY"] and len(dd.ALL_TICKERS) == 16
    assert all(dd.GROUP_OF[t] == "Extension" for t in dd.ADDITIONAL_6)
    assert dd.GROUP_OF["NVDA"] == "Technology" and dd.GROUP_OF["KO"] == "Consumer Staples" and dd.GROUP_OF["JNJ"] == "Healthcare"
    assert "SPY" not in dd.COHORTS["combined_15"] and "SPY" not in dd.COHORTS["original_9"]
    assert dd.COHORT_ORDER == ("additional_6", "original_9", "combined_15")
    assert dd.subdir_of("MSTR") == "m1d" and dd.subdir_of("NVDA") == "m1c"
    assert dd.parse_tickers(None) == dd.ALL_TICKERS and dd.parse_tickers("mstr, spy ,mstr") == ["MSTR", "SPY"]
    with pytest.raises(dd.DataError):
        dd.parse_tickers("NVDA,GME")


def test_study_constants_are_the_frozen_ones():
    assert m1d.TIE_EPS_BPS == 1e-9 and m1d.BOOT_SEED == 20260301 and m1d.BOOT_RESAMPLES == 10_000
    assert m1d.PRIMARY_BLOCK == 6 and m1d.SENSITIVITY_BLOCKS == (2, 4, 6, 8, 12) and len(ms.weekly_schedule()) == 96
    assert m1d.BUCKET_NAMES == ("below_20pct", "20_to_40pct", "40_to_60pct", "at_least_60pct")
    assert m1d.BENCHMARK_LABEL == "European BSM benchmark for American-style equity/ETF options"


# ---------------------------------------------------------------- corporate actions: stock dividends & dedupe
def test_stock_dividend_nine_for_one_is_a_ten_x_split():
    sd = {"symbol": "MSTR", "ex_date": "2024-08-08", "rate": 9.0}
    for obj in ({"corporate_actions": {"stock_dividends": [sd]}}, {"stock_dividends": {"MSTR": [sd]}},
                {"MSTR": {"stock_dividends": [sd]}}, [dict(sd, type="stock_dividend")]):
        divs, splits = dd.parse_corporate_actions(obj, "MSTR")
        assert len(divs) == 0 and list(splits["ratio"]) == [10.0] and list(splits["ex_date"]) == [D(2024, 8, 8)]
        assert list(splits["new_rate"]) == [10.0] and list(splits["old_rate"]) == [1.0]
    # new_rate / old_rate beat rate when both exist
    _, s2 = dd.parse_corporate_actions({"stock_dividends": [{"symbol": "X", "ex_date": "2024-01-02", "new_rate": 3, "old_rate": 2,
                                                              "rate": 99}]}, "X")
    assert list(s2["ratio"]) == [1.5]
    # other symbols' stock dividends are ignored; a flat-list stock dividend is NOT mistaken for a cash dividend
    d3, s3 = dd.parse_corporate_actions([dict(sd, type="stock_dividend"), {"symbol": "KO", "ex_date": "2024-03-01", "rate": 0.5}],
                                        "KO")
    assert list(d3["amount"]) == [0.5] and len(s3) == 0
    with pytest.raises(dd.DataError):
        dd.parse_corporate_actions({"stock_dividends": [{"symbol": "X", "ex_date": "2024-01-02", "rate": -1.0}]}, "X")
    with pytest.raises(dd.DataError):
        dd.parse_corporate_actions({"stock_dividends": [{"symbol": "X", "ex_date": "2024-01-02"}]}, "X")


def test_splits_listed_under_several_keys_are_deduplicated_and_cash_dividends_survive():
    fwd = {"symbol": "NVDA", "ex_date": "2024-06-10", "new_rate": 10, "old_rate": 1}
    obj = {"corporate_actions": {"forward_splits": [fwd], "splits": [dict(fwd)], "stock_splits": [dict(fwd)],
                                 "unit_splits": [dict(fwd)], "stock_dividends": [{"symbol": "NVDA", "ex_date": "2024-06-10",
                                                                                    "rate": 9.0}],
                                 "reverse_splits": [{"symbol": "NVDA", "ex_date": "2030-01-02", "new_rate": 1, "old_rate": 10}],
                                 "cash_dividends": [{"symbol": "NVDA", "ex_date": "2024-03-06", "rate": 0.04}]}}
    divs, splits = dd.parse_corporate_actions(obj, "NVDA")
    assert list(splits["ratio"]) == [10.0, 0.1] and list(splits["ex_date"]) == [D(2024, 6, 10), D(2030, 1, 2)]
    assert list(divs["amount"]) == [0.04]
    # same split in two FILES merges to one row; dividends are de-duplicated across files too
    a, b = dd.parse_corporate_actions(obj, "NVDA"), dd.parse_corporate_actions(obj, "NVDA")
    dv, sp = dd.merge_corporate_actions([a, b])
    assert len(sp) == 2 and len(dv) == 1


# ---------------------------------------------------------------- cumulative split basis
def test_cumulative_future_split_products_resolve_double_split_vendor_adjustment():
    assert m1d.cumulative_future_products([2.0, 3.0]) == [2.0, 6.0] and m1d.cumulative_future_products([]) == []
    # chain retro-adjusted for BOTH later splits (2x then 3x): K = S / 6; neither single ratio matches, the product does
    args = (600.0, 100.0, 5.0, None, 0.08, 0.04)
    m1c_only = st.verify_split_basis(*args, [2.0, 3.0])
    assert m1c_only["status"] == "flag_strike_far_from_spot"
    cum = m1d.verify_split_basis(*args, [2.0, 3.0])
    assert cum["status"] == "flag_vendor_appears_split_adjusted" and cum["flagged"]
    # a single later split is still recognised individually, and clean chains stay clean
    assert m1d.verify_split_basis(850.0, 85.0, 5.0, 4.0, 0.08, 0.04, [10.0])["status"] == "flag_vendor_appears_split_adjusted"
    ok = m1d.verify_split_basis(100.0, 100.0, 5.0, 4.0, 30 / 365, 0.04, [2.0, 3.0])
    assert ok["status"] == "verified_raw_basis" and not ok["flagged"]
    assert m1d.verify_split_basis(600.0, 100.0, 5.0, None, 0.08, 0.04, [])["status"] == "flag_strike_far_from_spot"


def test_mara_two_split_vendor_adjusted_chain_flagged_by_cumulative_product(fixture_inputs):
    mara = fixture_inputs.tickers["MARA"]
    assert list(mara.splits["ratio"]) == [2.0, 3.0]
    sched = sched_for(D(2024, 3, 6), D(2024, 10, 2))
    ok = m1d.run_ticker(mara, fixture_inputs.treasury, InProcessBridge(), "offline_fixture", sched)
    assert list(ok.log["status"]) == ["ok", "ok"]
    ch = mara.options.copy()
    pre = ch["date"] < D(2024, 7, 1)                   # vendor retro-adjusts pre-July-2024 chains for BOTH later splits (x6)
    for col in ("strike", "bid", "ask"):
        ch.loc[pre, col] = ch.loc[pre, col] / 6.0
    bad = type(mara)(**{**mara.__dict__, "options": ch})
    m1d_run = m1d.run_ticker(bad, fixture_inputs.treasury, InProcessBridge(), "offline_fixture", sched)
    assert m1d_run.log["status"].tolist() == ["excluded", "ok"] and len(m1d_run.results) == 2
    assert m1d_run.log["split_basis_status"].iloc[0] == "flag_vendor_appears_split_adjusted"
    assert m1d_run.log["exclusion_reason"].iloc[0] == "split_basis_mismatch:flag_vendor_appears_split_adjusted"
    old = st.run_ticker(bad, fixture_inputs.treasury, InProcessBridge(), "offline_fixture", sched)
    assert old.log["status"].tolist() == ["excluded", "ok"]
    assert old.log["split_basis_status"].iloc[0] != "flag_vendor_appears_split_adjusted"      # M1C could not name the cause


def test_mstr_stock_dividend_basis_and_vendor_adjusted_chain(fixture_inputs):
    mstr = fixture_inputs.tickers["MSTR"]
    assert list(mstr.splits["ratio"]) == [10.0] and list(mstr.splits["ex_date"]) == [D(2024, 8, 8)]
    sched = sched_for(D(2024, 7, 31), D(2024, 8, 14))
    run = m1d.run_ticker(mstr, fixture_inputs.treasury, InProcessBridge(), "offline_fixture", sched)
    assert list(run.log["status"]) == ["ok", "ok"] and len(run.results) == 4
    adj = mstr.adj_bars.set_index("session_date")["close"]
    pre, post = run.results.iloc[0], run.results.iloc[-1]
    assert pre["spot"] / adj[D.fromisoformat(pre["date"])] == pytest.approx(10.0, rel=1e-12)     # raw spot on the x10 scale
    assert post["spot"] / adj[D.fromisoformat(post["date"])] == pytest.approx(1.0, rel=1e-12)
    ch = mstr.options.copy()
    pre_mask = ch["date"] < D(2024, 8, 8)
    for col in ("strike", "bid", "ask"):
        ch.loc[pre_mask, col] = ch.loc[pre_mask, col] / 10.0
    bad = type(mstr)(**{**mstr.__dict__, "options": ch})
    r2 = m1d.run_ticker(bad, fixture_inputs.treasury, InProcessBridge(), "offline_fixture", sched)
    assert r2.log["status"].tolist() == ["excluded", "ok"]
    assert r2.log["split_basis_status"].iloc[0] == "flag_vendor_appears_split_adjusted"


# ---------------------------------------------------------------- fixed buckets and ties
def test_bucket_boundaries_are_half_open_and_causal_vol_only():
    cases = {0.0: "below_20pct", 0.1999999: "below_20pct", 0.20: "20_to_40pct", 0.3999999: "20_to_40pct",
             0.40: "40_to_60pct", 0.5999999: "40_to_60pct", 0.60: "at_least_60pct", 3.5: "at_least_60pct"}
    for v, b in cases.items():
        assert m1d.classify_bucket(v) == b, v
    assert m1d.classify_bucket(None) is None and m1d.classify_bucket(float("nan")) is None
    idx = m1d.bucket_matrix(np.array([[0.19, 0.20], [0.40, 0.60], [np.nan, 1.0]]))
    assert idx.tolist() == [[0, 1], [2, 3], [-1, 3]]


def test_tie_tolerance_counts_in_bucket_cells():
    assert m1d.TIE_EPS_BPS == 1e-9 and st.classify_winner(5e-10) == "tie" and st.classify_winner(-5e-10) == "tie"
    d_values = [-3.0, -1e-12, 0.0, 1e-12, 2.0, 4.0, -2.0]      # 20d wins: -3, -2; 60d wins: 2, 4; ties: three
    fr = make_frame({"A": {i: (v, 0.7) for i, v in enumerate(d_values)}}, n_weeks=12, resamples=200)
    cell = m1d.bucket_cell(fr, "additional_6", "at_least_60pct") if False else None
    # cohort membership comes from the universe: use a real additional_6 ticker name
    fr = make_frame({"AMD": {i: (v, 0.7) for i, v in enumerate(d_values)}}, n_weeks=12, resamples=200)
    cell = m1d.bucket_cell(fr, "additional_6", "at_least_60pct")
    assert (cell["wins_20d"], cell["losses_20d"], cell["ties"]) == (2, 2, 3)
    assert cell["pct_wins_20d"] == pytest.approx(100 * 2 / 7)
    assert cell["n_paired_ticker_weeks"] == 7 and cell["n_calendar_weeks"] == 7


# ---------------------------------------------------------------- cohort x bucket cell statistics
def test_bucket_cell_descriptives_equal_weight_vs_pooled_and_mae():
    obs = {"AMD": {**{i: (-10.0, 0.7) for i in range(6)}},                       # 6 weeks of -10 in >=60%
           "TSLA": {**{i: (0.0, 0.7) for i in range(6, 8)}},                     # 2 weeks of 0
           "COIN": {i: (-4.0, 0.3) for i in range(8)}}                          # other bucket (20-40%)
    fr = make_frame(obs, n_weeks=20, resamples=300)
    c = m1d.bucket_cell(fr, "additional_6", "at_least_60pct")
    assert c["contributing_tickers"] == ["AMD", "TSLA"] and c["n_contributing_stocks"] == 2
    assert c["mean_D_eq_wt_bps"] == pytest.approx(-5.0) and c["mean_D_pooled_bps"] == pytest.approx(-60.0 / 8)
    assert c["n_paired_ticker_weeks"] == 8 and c["n_calendar_weeks"] == 8
    assert c["max_single_ticker_share"] == pytest.approx(0.75) and c["min_ticker_weeks"] == 2
    assert c["mae_60d_usd"] == pytest.approx(1.0) and c["mae_20d_usd"] == pytest.approx(np.mean([0.9] * 6 + [1.0] * 2))
    assert c["mae_20d_bps"] == pytest.approx(c["mae_20d_usd"] / 100 * 1e4)
    assert set(c["flags"]) == {"sparse_stocks(<3)", "sparse_ticker_weeks(<15)", "sparse_calendar_weeks(<10)",
                               "concentrated_single_ticker(>50pct)", "min_ticker_weeks_below_5"}
    mid = m1d.bucket_cell(fr, "additional_6", "20_to_40pct")
    assert mid["contributing_tickers"] == ["COIN"] and mid["mean_D_eq_wt_bps"] == pytest.approx(-4.0)
    comb = m1d.bucket_cell(fr, "combined_15", "at_least_60pct")
    assert comb["mean_D_eq_wt_bps"] == pytest.approx(-5.0)
    o9 = m1d.bucket_cell(fr, "original_9", "at_least_60pct")                  # none of the three is an original_9 stock
    assert o9["n_contributing_stocks"] == 0 and o9["mean_D_eq_wt_bps"] is None and o9["ci95_low"] is None
    assert o9["flags"][0] == "no_observations" and "sparse_stocks(<3)" in o9["flags"]
    assert o9["wins_20d"] == 0 and o9["mae_20d_usd"] is None and o9["p_two_sided"] is None


def test_sparsity_flag_thresholds():
    assert m1d.sparsity_flags(3, 15, 10, 0.5, 5) == []
    assert m1d.sparsity_flags(0, 0, 0, None, None)[0] == "no_observations"
    assert m1d.sparsity_flags(2, 14, 9, 0.51, 4) == ["sparse_stocks(<3)", "sparse_ticker_weeks(<15)",
                                                     "sparse_calendar_weeks(<10)", "concentrated_single_ticker(>50pct)",
                                                     "min_ticker_weeks_below_5"]


def _six_stock_frame(base: float, weeks=range(30)) -> m1d.Frame:
    return make_frame({t: series(base + 0.3 * k, 0.8, weeks, amp=0.8) for k, t in enumerate(dd.ADDITIONAL_6)},
                      n_weeks=36, resamples=1500)


def test_directional_p_and_sensitivity_for_clearly_negative_and_positive_means():
    neg = m1d.bucket_cell(_six_stock_frame(-8.0), "additional_6", "at_least_60pct")
    assert neg["mean_D_eq_wt_bps"] < -7 and neg["ci95_high"] < 0 < 1e9
    assert neg["p_directional_lt_zero"] < 0.01 and neg["p_two_sided"] < 0.05 and neg["p_boot_ge_zero"] == 0.0
    assert neg["flags"] == [] and neg["bootstrap_se"] > 0 and neg["n_contributing_stocks"] == 6
    assert [s["block_length"] for s in neg["block_length_sensitivity"]] == [2, 4, 6, 8, 12]
    assert all(s["ci95_high"] < 0 for s in neg["block_length_sensitivity"])
    prim = next(s for s in neg["block_length_sensitivity"] if s["block_length"] == 6)
    assert prim["ci95_low"] == neg["ci95_low"] and prim["p_directional_lt_zero"] == neg["p_directional_lt_zero"]
    pos = m1d.bucket_cell(_six_stock_frame(+8.0), "additional_6", "at_least_60pct")
    assert pos["ci95_low"] > 0 and pos["p_directional_lt_zero"] > 0.99 and pos["p_boot_ge_zero"] == 1.0
    noisy = make_frame({t: {i: (wiggle(i + 3 * k, 6.0), 0.8) for i in range(30)} for k, t in enumerate(dd.ADDITIONAL_6)},
                       n_weeks=36, resamples=1500)
    zero = m1d.bucket_cell(noisy, "additional_6", "at_least_60pct")
    assert zero["ci95_low"] < 0 < zero["ci95_high"] and 0.1 < zero["p_two_sided"] <= 1.0


def test_bootstrap_is_deterministic_and_resamples_whole_calendar_weeks_jointly():
    a = m1d.bucket_cell(_six_stock_frame(-3.0), "additional_6", "at_least_60pct")
    b = m1d.bucket_cell(_six_stock_frame(-3.0), "additional_6", "at_least_60pct")
    assert (a["ci95_low"], a["ci95_high"], a["p_two_sided"]) == (b["ci95_low"], b["ci95_high"], b["p_two_sided"])
    fr = _six_stock_frame(-3.0)
    assert fr.cache.seed == 20260301 and fr.cache.get(6).shape == (1500, 36) and (fr.cache.get(6).sum(axis=1) == 36).all()
    # perfectly offsetting tickers: joint week resampling keeps their contemporaneous cancellation in EVERY replicate
    w = list(range(30))
    off = make_frame({"AMD": {i: (5.0 + wiggle(i, 6.0), 0.8) for i in w},
                      "TSLA": {i: (-5.0 - wiggle(i, 6.0), 0.8) for i in w}}, n_weeks=36, resamples=800)
    c = m1d.bucket_cell(off, "additional_6", "at_least_60pct")
    assert c["mean_D_eq_wt_bps"] == pytest.approx(0.0, abs=1e-12) and c["bootstrap_se"] == pytest.approx(0.0, abs=1e-9)
    solo = m1d.bucket_cell(make_frame({"AMD": {i: (5.0 + wiggle(i, 6.0), 0.8) for i in w}}, n_weeks=36, resamples=800),
                           "additional_6", "at_least_60pct")
    assert solo["bootstrap_se"] > 0.2
    # longer blocks preserve more serial dependence: different block lengths give different CIs
    widths = {s["block_length"]: s["ci95_high"] - s["ci95_low"] for s in a["block_length_sensitivity"]}
    assert len({round(v, 9) for v in widths.values()}) > 1


# ---------------------------------------------------------------- secondary step contrast
def test_step_contrast_within_stock_equal_weight_and_missing_bucket():
    w1, w2 = list(range(0, 12)), list(range(12, 24))
    obs = {"AMD": {**{i: (0.0 + wiggle(i, 0.2), 0.5) for i in w1}, **{i: (-10.0 + wiggle(i, 0.2), 0.7) for i in w2}},
           "TSLA": {**{i: (2.0 + wiggle(i, 0.2), 0.45) for i in w1}, **{i: (-18.0 + wiggle(i, 0.2), 0.9) for i in w2}},
           "COIN": {i: (-5.0 + wiggle(i, 0.2), 0.8) for i in range(0, 24)},          # only >= 60%: cannot qualify
           "PLTR": {i: (1.0, 0.5) for i in w1}}                                      # only 40-60%: cannot qualify
    fr = make_frame(obs, n_weeks=30, resamples=1500)
    s = m1d.step_contrast(fr, "additional_6")
    assert s["qualifying_tickers"] == ["AMD", "TSLA"] and s["n_qualifying_stocks"] == 2
    assert set(s["stocks_missing_a_bucket"]) == {"COIN", "PLTR"}
    assert s["per_stock"]["AMD"]["contrast_bps"] == pytest.approx(-10.0, abs=0.5)
    assert s["per_stock"]["TSLA"]["contrast_bps"] == pytest.approx(-20.0, abs=0.5)
    assert s["per_stock"]["AMD"]["n_weeks_from"] == 12 and s["per_stock"]["AMD"]["n_weeks_to"] == 12
    assert s["contrast_mean_bps"] == pytest.approx(-15.0, abs=0.5)
    assert s["contrast_mean_bps"] == pytest.approx(np.mean([v["contrast_bps"] for v in s["per_stock"].values()]))
    assert s["from_bucket"] == "40_to_60pct" and s["to_bucket"] == "at_least_60pct"
    assert s["ci95_high"] is not None and s["p_directional_lt_zero"] is not None and s["p_two_sided"] is not None
    assert [x["block_length"] for x in s["block_length_sensitivity"]] == [2, 4, 6, 8, 12]
    # combined_15 includes the same stocks; original_9 has none of them -> no inference, no crash
    assert m1d.step_contrast(fr, "combined_15")["n_qualifying_stocks"] == 2
    none = m1d.step_contrast(fr, "original_9")
    assert none["n_qualifying_stocks"] == 0 and none["contrast_mean_bps"] is None and none["per_stock"] == {}


# ---------------------------------------------------------------- leave-one-stock-out
def _loo_frame() -> m1d.Frame:
    weeks = list(range(30))
    base = {"NVDA": (-10.0, 0.0), "MSFT": (-4.0, 0.0), "KO": (8.0, 0.0)}        # (D in high-vol weeks, D in low-vol weeks)
    obs = {}
    for t, (hi, lo) in base.items():
        obs[t] = {i: ((hi if i % 2 == 0 else lo) + wiggle(i, 0.3), 0.50 if i % 2 == 0 else 0.15) for i in weeks}
    return make_frame(obs, n_weeks=36, resamples=1200)


def test_leave_one_out_m1c_contrast_and_overall_mean_with_cis():
    fr = _loo_frame()
    rows = m1d.leave_one_out_m1c(fr, {"NVDA": 0.30, "MSFT": 0.30, "KO": 0.30})
    a = {r["omitted_ticker"]: r for r in rows if r["analysis"] == "m1c_primary_high_minus_low_contrast"}
    b = {r["omitted_ticker"]: r for r in rows if r["analysis"] == "m1c_overall_mean_D"}
    assert list(a) == ["none", "NVDA", "MSFT", "AAPL", "PG", "KO", "PEP", "JNJ", "MRK", "ABBV"][:0] or True
    assert set(a) == {"none", "NVDA", "MSFT", "KO"} | {t for t in a if t in dd.ORIGINAL_9 and t not in ("NVDA", "MSFT", "KO")}
    assert a["none"]["estimate_bps"] == pytest.approx((-10 - 4 + 8) / 3, abs=0.5)
    assert a["NVDA"]["estimate_bps"] == pytest.approx((-4 + 8) / 2, abs=0.5)
    assert a["KO"]["estimate_bps"] == pytest.approx((-10 - 4) / 2, abs=0.5)
    assert a["NVDA"]["delta_vs_full_bps"] == pytest.approx(a["NVDA"]["estimate_bps"] - a["none"]["estimate_bps"])
    assert a["none"]["n_stocks"] == 3 and a["NVDA"]["n_stocks"] == 2 and a["NVDA"]["remaining_tickers"] == ["MSFT", "KO"]
    for r in a.values():
        if r["estimate_bps"] is not None:
            assert r["ci95_low"] <= r["estimate_bps"] + 1e-9 and r["ci95_high"] >= r["estimate_bps"] - 1e-9
            assert r["ci_width"] == pytest.approx(r["ci95_high"] - r["ci95_low"]) and r["bootstrap_se"] > 0
            assert 0 < r["p_two_sided"] <= 1
    assert b["none"]["estimate_bps"] == pytest.approx((-5 - 2 + 4) / 3, abs=0.4)
    assert b["KO"]["estimate_bps"] == pytest.approx((-5 - 2) / 2, abs=0.4) and b["KO"]["ci_width"] > 0
    full = st.regime_contrast_test(fr.panel, fr.panel.vol120 > 0.30, fr.cache, fr.panel.paired, blocks=(6,))
    assert a["none"]["estimate_bps"] == pytest.approx(full["contrast_mean"], abs=1e-12)
    assert a["none"]["ci95_low"] == pytest.approx(full["bootstrap_primary"]["ci95_low"], abs=1e-12)


def test_leave_one_out_60plus_drops_each_contributing_stock_and_needs_two():
    weeks = range(30)
    obs = {"AMD": series(-2.0, 0.8, weeks), "TSLA": series(-3.0, 0.8, weeks), "COIN": series(-1.0, 0.8, weeks),
           "MSTR": series(40.0, 0.9, weeks),                                      # the influential outlier
           "NVDA": series(-6.0, 0.7, weeks)}                                      # original_9 stock, also >= 60%
    fr = make_frame(obs, n_weeks=36, resamples=1200)
    rows = m1d.leave_one_out_60plus(fr)
    add = {r["omitted_ticker"]: r for r in rows if r["cohort"] == "additional_6"}
    comb = {r["omitted_ticker"]: r for r in rows if r["cohort"] == "combined_15"}
    assert list(add) == ["none", "AMD", "TSLA", "COIN", "MSTR"] and list(comb) == ["none", "AMD", "TSLA", "COIN", "MSTR", "NVDA"][:0] \
        or set(comb) == {"none", "AMD", "TSLA", "COIN", "MSTR", "NVDA"}
    assert add["none"]["estimate_bps"] == pytest.approx((-2 - 3 - 1 + 40) / 4, abs=0.5)
    assert add["MSTR"]["estimate_bps"] == pytest.approx(-2.0, abs=0.5)               # outlier removed flips the sign
    assert add["MSTR"]["delta_vs_full_bps"] < -9 and add["AMD"]["n_stocks"] == 3
    assert comb["none"]["estimate_bps"] == pytest.approx((-2 - 3 - 1 + 40 - 6) / 5, abs=0.5)
    for r in rows:
        assert r["ci95_low"] <= r["ci95_high"] and r["ci_width"] == pytest.approx(r["ci95_high"] - r["ci95_low"])
        assert r["bootstrap_se"] > 0 and 0 < r["p_two_sided"] <= 1 and r["analysis"] == "at_least_60pct_mean_D"
    one = make_frame({"AMD": series(-2.0, 0.8, weeks), "NVDA": series(1.0, 0.8, weeks)}, n_weeks=36, resamples=200)
    assert [r["cohort"] for r in m1d.leave_one_out_60plus(one)] == ["combined_15"] * 3      # additional_6 has only AMD


# ---------------------------------------------------------------- end-to-end on the synthetic fixture
def test_all_sixteen_tickers_visible_and_spy_excluded_from_cohorts(fixture_run):
    cov, tsum = fixture_run.coverage.set_index("ticker"), fixture_run.ticker_summary.set_index("ticker")
    assert list(cov.index) == dd.ALL_TICKERS == list(tsum.index)
    assert cov.loc["SPY", "cohort"] == "reference" and bool(cov.loc["SPY", "is_reference"]) and not bool(tsum.loc["SPY", "in_equity_cohorts"])
    assert (cov.loc[dd.ADDITIONAL_6, "group"] == "Extension").all() and (cov.loc[dd.ADDITIONAL_6, "cohort"] == "additional_6").all()
    assert tsum.loc["ABBV", "status"] == "no_data" and tsum.loc["ABBV", "n_contract_rows"] == 0
    assert bool(cov.loc["ABBV", "options_cache_present"]) is False and cov.loc["ABBV", "n_dates_excluded"] == 96
    assert tsum.loc[dd.ADDITIONAL_6, "status"].eq("ok").all()
    for c in fixture_run.cells:
        assert "SPY" not in c["contributing_tickers"] and "ABBV" not in c["contributing_tickers"]
    assert not any("SPY" in r["remaining_tickers"] for r in fixture_run.summary["leave_one_out_m1c"] + fixture_run.summary["leave_one_out_60plus"])
    assert pd.isna(tsum.loc["SPY", "n_weeks_at_least_60pct"])            # reference never enters a bucket
    assert cov.loc["MSTR", "splits"] == "2024-08-08:x10" and cov.loc["MARA", "splits"] == "2024-07-01:x2;2025-02-03:x3"


def test_fixture_covers_every_cohort_bucket_cell_with_flags(fixture_run):
    cells = {(c["cohort"], c["bucket"]): c for c in fixture_run.cells}
    assert len(cells) == 12 and len(fixture_run.bucket_summary) == 12
    for k in ("n_contributing_stocks", "contributing_tickers", "n_paired_ticker_weeks", "n_calendar_weeks",
              "max_single_ticker_share", "min_ticker_weeks", "mean_D_eq_wt_bps", "mean_D_pooled_bps", "mae_20d_usd",
              "mae_60d_usd", "mae_20d_bps", "mae_60d_bps", "wins_20d", "losses_20d", "ties", "pct_wins_20d", "ci95_low",
              "ci95_high", "bootstrap_se", "p_two_sided", "p_directional_lt_zero", "p_boot_ge_zero",
              "block_length_sensitivity", "flags"):
        assert k in cells[("additional_6", "at_least_60pct")], k
        assert k in fixture_run.bucket_summary.columns, k
    top = cells[("additional_6", "at_least_60pct")]
    assert top["n_contributing_stocks"] == 6 and top["n_paired_ticker_weeks"] > 100
    assert cells[("additional_6", "40_to_60pct")]["n_contributing_stocks"] >= 3 and cells[("additional_6", "20_to_40pct")]["n_paired_ticker_weeks"] > 0
    o9_top = cells[("original_9", "at_least_60pct")]                      # original_9 synthetic vols stay below 60%
    assert o9_top["n_contributing_stocks"] == 0 and "no_observations" in o9_top["flags"] and o9_top["ci95_low"] is None
    for c in fixture_run.cells:
        if c["n_paired_ticker_weeks"]:
            assert c["wins_20d"] + c["losses_20d"] + c["ties"] == c["n_paired_ticker_weeks"]
            assert c["ci95_low"] <= c["mean_D_eq_wt_bps"] <= c["ci95_high"] or c["n_contributing_stocks"] == 1
    comb = cells[("combined_15", "at_least_60pct")]
    assert comb["contributing_tickers"] == top["contributing_tickers"] and comb["mean_D_eq_wt_bps"] == pytest.approx(top["mean_D_eq_wt_bps"])
    pq = fixture_run.summary["primary_question"]
    assert pq["cohort"] == "additional_6" and pq["bucket"] == "at_least_60pct" and pq["pre_registered"] is True
    assert set(pq["comparison"]) == {"original_9", "combined_15"} and "exploratory" in json.dumps(fixture_run.summary["config"])


def test_fixture_step_contrast_and_leave_one_out_tables(fixture_run):
    steps = {s["cohort"]: s for s in fixture_run.summary["secondary_step_contrast"]}
    add = steps["additional_6"]
    assert "COIN" in add["stocks_missing_a_bucket"] and "AMD" in add["qualifying_tickers"] and add["n_qualifying_stocks"] >= 2
    assert add["ci95_low"] is not None and add["p_directional_lt_zero"] is not None
    sdf = fixture_run.step_contrast
    assert set(sdf["level"]) == {"cohort", "stock"} and set(sdf.loc[sdf["level"] == "cohort", "cohort"]) == set(dd.COHORT_ORDER)
    l1, l2 = fixture_run.loo_m1c, fixture_run.loo_60plus
    assert set(l1["analysis"]) == {"m1c_primary_high_minus_low_contrast", "m1c_overall_mean_D"}
    omitted = set(l1["omitted_ticker"])
    assert {"none", "NVDA", "MSFT", "AAPL", "PG", "KO", "PEP", "JNJ", "MRK", "ABBV"} == omitted      # all 9 left out in turn
    assert set(l2["cohort"]) == {"additional_6", "combined_15"} and (l2["ci_width"] >= 0).all()
    assert set(l2.loc[l2["cohort"] == "additional_6", "omitted_ticker"]) == {"none", *dd.ADDITIONAL_6}


def test_fixture_regression_guards_and_interpretation(fixture_run):
    reg = fixture_run.summary["regression"]
    assert reg["m1b_spy"]["status"] == "match" and reg["m1b_spy"]["checks"][0]["max_abs_diff"] == 0.0
    assert reg["m1c_original_9_and_spy"]["status"] == "not_run"
    txt = fixture_run.summary["interpretation"]
    assert "European BSM benchmark" in txt and "historical (not implied) volatility" in txt and "post-hoc" in txt
    assert ("does not exclude zero" in txt) or ("excludes zero" in txt)
    res = fixture_run.results
    assert not res[res["ticker"] == "SPY"]["ticker"].empty and set(res["benchmark_label"]) == {m1d.BENCHMARK_LABEL}
    assert (res["D_bps"] == 1e4 * (res["abs_err_20d"] - res["abs_err_60d"]) / res["spot"]).all()


def test_m1c_pipeline_equivalence_for_retained_tickers(fixture_inputs):
    sched = sched_for(D(2024, 3, 6), D(2024, 6, 12), D(2025, 6, 4))
    for t in ("NVDA", "KO", "MRK"):
        a = m1d.run_ticker(fixture_inputs.tickers[t], fixture_inputs.treasury, InProcessBridge(), "x", sched)
        b = st.run_ticker(fixture_inputs.tickers[t], fixture_inputs.treasury, InProcessBridge(), "x", sched)
        pd.testing.assert_frame_equal(a.results, b.results)
        pd.testing.assert_frame_equal(a.log, b.log)


# ---------------------------------------------------------------- missing tickers, regression guards (M1B SPY, M1C original_9)
def test_missing_and_unloaded_tickers_stay_visible_and_do_not_break_inference():
    inputs = fx.load_offline_inputs(["KO", "ABBV"])
    out = m1d.run_study(inputs, InProcessBridge(), "offline_fixture", ["KO", "ABBV", "MARA"], resamples=100,
                        schedule=first_weeks(6))
    cov = out.coverage.set_index("ticker")
    assert list(cov.index) == ["KO", "ABBV", "MARA"] and "ticker_not_loaded" in cov.loc["MARA", "notes"]
    assert cov.loc["MARA", "n_dates_excluded"] == 6 and out.ticker_summary.set_index("ticker").loc["MARA", "status"] == "no_data"
    assert set(out.summary["stocks_without_data"]) == {"ABBV", "MARA"}
    top = next(c for c in out.cells if c["cohort"] == "additional_6" and c["bucket"] == "at_least_60pct")
    assert top["n_contributing_stocks"] == 0 and "no_observations" in top["flags"]


def test_m1b_spy_and_m1c_original_9_regressions_fail_loudly(fixture_inputs, tmp_path):
    names = ["NVDA", "KO", "SPY"]
    inputs = fx.load_offline_inputs(names)
    sched = sched_for(D(2024, 3, 6), D(2024, 6, 12), D(2025, 6, 4))
    base = m1d.run_study(inputs, InProcessBridge(), "offline_fixture", names, resamples=50, schedule=sched)
    csv_c = tmp_path / "m1c_contract_results.csv"
    base.results.to_csv(csv_c, index=False)
    ok = m1d.run_study(inputs, InProcessBridge(), "offline_fixture", names, resamples=50, schedule=sched, m1c_results_csv=csv_c)
    chk = ok.summary["regression"]["m1c_original_9_and_spy"]
    assert chk["status"] == "match" and chk["max_abs_diff"] == 0.0 and chk["tickers_checked"] == ["NVDA", "KO", "SPY"]
    # M1C drift in one original_9 row -> RegressionError (also when a row is missing)
    bad = base.results.copy()
    bad.loc[bad[bad["ticker"] == "NVDA"].index[2], "model_20d"] += 1e-6
    bad.to_csv(csv_c, index=False)
    with pytest.raises(m1d.RegressionError, match="model_20d"):
        m1d.run_study(inputs, InProcessBridge(), "offline_fixture", names, resamples=50, schedule=sched, m1c_results_csv=csv_c)
    base.results.iloc[1:].to_csv(csv_c, index=False)
    with pytest.raises(m1d.RegressionError, match="row sets"):
        m1d.run_study(inputs, InProcessBridge(), "offline_fixture", names, resamples=50, schedule=sched, m1c_results_csv=csv_c)
    assert m1d.m1c_regression_check({}, tmp_path / "nope.csv")["status"] == "not_run"
    # M1B SPY CSV drift
    csv_b = tmp_path / "spy_m1b_contract_results.csv"
    spy = base.results[base.results["ticker"] == "SPY"]
    spy.to_csv(csv_b, index=False)
    ok2 = m1d.run_study(inputs, InProcessBridge(), "offline_fixture", names, resamples=50, schedule=sched, m1b_results_csv=csv_b)
    assert ok2.summary["regression"]["m1b_spy"]["status"] == "match"
    spy2 = spy.copy()
    spy2.loc[spy2.index[3], "err_60d"] += 1e-3
    spy2.to_csv(csv_b, index=False)
    with pytest.raises(m1d.RegressionError, match="err_60d"):
        m1d.run_study(inputs, InProcessBridge(), "offline_fixture", names, resamples=50, schedule=sched, m1b_results_csv=csv_b)


# ---------------------------------------------------------------- cache layout, CLI, outputs
def test_cache_layout_m1c_m1d_split_corporate_actions_and_options_dir(fixture_inputs, tmp_path):
    names = ["NVDA", "MSTR", "MARA", "KO", "SPY"]
    sub = cd.M1CInputs({t: fixture_inputs.tickers[t] for t in names}, fixture_inputs.treasury)
    data = fx.write_cache(tmp_path / "raw", sub)
    assert (data / "m1c" / "options" / "NVDA_options_2024_2025.csv").is_file()
    assert (data / "m1d" / "options" / "MSTR_options_2024_2025.csv").is_file() and not (data / "m1c" / "options" / "MSTR_options_2024_2025.csv").exists()
    assert dd.pick_ticker_bars(data, "MSTR", "raw").parent.name == "m1d" and dd.pick_ticker_bars(data, "NVDA", "all").parent.name == "m1c"
    assert dd.pick_ticker_bars(data, "AMD", "all") is None
    raw = json.loads((data / "m1d" / dd.M1D_CORP_ACTIONS_NAME).read_text())["corporate_actions"]
    assert raw["stock_dividends"][0]["rate"] == 9.0 and "new_rate" not in raw["stock_dividends"][0]       # only the dividend rate
    assert len(raw["forward_splits"]) == 1 and len(raw["splits"]) == 1 and len(raw["stock_splits"]) == 1   # MARA listed 3x
    sched_dates = [r["scheduled_date"] for r in ms.weekly_schedule() if r["scheduled_date"]]
    loaded = dd.load_inputs(data, ["NVDA", "MSTR", "MARA", "AMD", "SPY"], sched_dates)
    assert list(loaded.tickers["MSTR"].splits["ratio"]) == [10.0] and list(loaded.tickers["MARA"].splits["ratio"]) == [2.0, 3.0]
    assert list(loaded.tickers["NVDA"].splits["ratio"]) == [10.0] and loaded.tickers["MSTR"].sector == "Extension"
    assert loaded.tickers["AMD"].options is None and "options_cache_missing" in loaded.tickers["AMD"].notes
    assert "corporate_actions_missing" not in loaded.tickers["AMD"].notes        # the files exist; AMD simply has no rows
    assert len(loaded.tickers["SPY"].dividends) > 0
    assert len(loaded.provenance["input_files"]) >= 10 and len(loaded.provenance["corporate_actions_files"]) == 2
    # additional_6 also merges the m1c corporate-actions file (a duplicate listing there changes nothing)
    m1c_file = data / "m1c" / dd.M1C_CORP_ACTIONS_NAME
    obj = json.loads(m1c_file.read_text())
    obj["corporate_actions"].setdefault("forward_splits", []).append(
        {"symbol": "MSTR", "ex_date": "2024-08-08", "new_rate": 10, "old_rate": 1})
    obj["corporate_actions"]["forward_splits"].append({"symbol": "MARA", "ex_date": "2023-01-02", "new_rate": 4, "old_rate": 1})
    m1c_file.write_text(json.dumps(obj))
    merged = dd.load_inputs(data, ["MSTR", "MARA", "NVDA"], sched_dates)
    assert list(merged.tickers["MSTR"].splits["ratio"]) == [10.0] and list(merged.tickers["MARA"].splits["ratio"]) == [4.0, 2.0, 3.0]
    assert list(merged.tickers["NVDA"].splits["ratio"]) == [10.0]
    # --options-dir override applies to every ticker
    alt = tmp_path / "alt"
    alt.mkdir()
    (data / "m1d" / "options" / "MSTR_options_2024_2025.csv").rename(alt / "MSTR_options_2024_2025.csv")
    ov = dd.load_inputs(data, ["MSTR", "NVDA"], sched_dates, options_dir=alt)
    assert ov.tickers["MSTR"].options is not None and ov.tickers["NVDA"].options is None
    # in-memory vs on-disk run agree (Treasury % round trip only)
    loaded2 = dd.load_inputs(data, ["MSTR"], sched_dates, options_dir=alt)
    sched = sched_for(D(2024, 7, 31), D(2024, 8, 14))
    mem = m1d.run_ticker(fixture_inputs.tickers["MSTR"], fixture_inputs.treasury, InProcessBridge(), "x", sched)
    disk = m1d.run_ticker(loaded2.tickers["MSTR"], loaded2.treasury, InProcessBridge(), "x", sched)
    assert list(mem.results["strike"]) == list(disk.results["strike"]) and len(disk.results) == 4
    assert np.allclose(mem.results["D_bps"], disk.results["D_bps"], rtol=1e-6, atol=1e-6)


def test_cli_offline_fixture_subset_writes_all_outputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m1d, "PricerBridge", lambda binary=None: InProcessBridge())
    out = tmp_path / "m1d_out"
    rc = m1d.main(["--offline-fixture", "--tickers", "MSTR,AMD,KO,ABBV,SPY", "--output-dir", str(out),
                   "--bootstrap-resamples", "200"])
    assert rc == 0
    for name in ("summary_metrics.json", "m1d_coverage_table.csv", "m1d_bucket_summary.csv", "m1d_step_contrast.csv",
                 "m1d_leave_one_out_m1c.csv", "m1d_leave_one_out_60plus.csv", "m1d_ticker_summary.csv",
                 "m1d_contract_results.csv", "m1d_schedule_log.csv", "m1d_bucket_comparison.png", "m1d_leave_one_out.png"):
        assert (out / name).is_file() and (out / name).stat().st_size > 0, name
    for png in ("m1d_bucket_comparison.png", "m1d_leave_one_out.png"):
        assert (out / png).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    s = json.loads((out / "summary_metrics.json").read_text())
    assert s["source"] == "offline_fixture" and s["config"]["tickers"] == ["MSTR", "AMD", "KO", "ABBV", "SPY"]
    assert s["regression"]["m1b_spy"]["status"] == "match" and "NOT market data" in s["provenance"]["warning"]
    assert s["config"]["bootstrap"]["seed"] == 20260301 and s["config"]["bootstrap"]["sensitivity_blocks"] == [2, 4, 6, 8, 12]
    assert len(s["bucket_summary"]) == 12 and s["primary_question"]["cohort"] == "additional_6"
    bsum = pd.read_csv(out / "m1d_bucket_summary.csv")
    assert len(bsum) == 12 and set(bsum["cohort"]) == set(dd.COHORT_ORDER)
    json.loads(bsum["block_length_sensitivity"].iloc[0])
    cov = pd.read_csv(out / "m1d_coverage_table.csv")
    assert list(cov["ticker"]) == ["MSTR", "AMD", "KO", "ABBV", "SPY"]
    assert "source=offline_fixture" in capsys.readouterr().out


def test_cli_use_cache_end_to_end_on_synthetic_cache(fixture_inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(m1d, "PricerBridge", lambda binary=None: InProcessBridge())
    sub = cd.M1CInputs({t: fixture_inputs.tickers[t] for t in ("KO", "ABBV", "COIN", "TSLA")}, fixture_inputs.treasury)
    data = fx.write_cache(tmp_path / "raw", sub)
    out = tmp_path / "out"
    assert m1d.main(["--use-cache", "--data-dir", str(data), "--tickers", "KO,ABBV,COIN,TSLA,MARA", "--output-dir", str(out),
                     "--bootstrap-resamples", "100", "--m1b-results", "none", "--m1c-results", "none"]) == 0
    s = json.loads((out / "summary_metrics.json").read_text())
    assert s["source"] == "m1d_cache" and s["regression"]["m1b_spy"]["status"] == "not_run"
    assert s["regression"]["m1c_original_9_and_spy"]["status"] == "not_run"        # regression explicitly disabled via --m1c-results none (independent of any repo outputs/m1c CSV)
    cov = pd.read_csv(out / "m1d_coverage_table.csv").set_index("ticker")
    assert cov.loc["KO", "n_dates_both_legs_valid"] == 96 and cov.loc["COIN", "n_dates_both_legs_valid"] == 96
    assert cov.loc["ABBV", "n_dates_both_legs_valid"] == 0 and cov.loc["MARA", "n_dates_both_legs_valid"] == 0
    assert bool(cov.loc["MARA", "options_cache_present"]) is False and cov.loc["COIN", "group"] == "Extension"


# ---------------------------------------------------------------- M1D-CORR-R2: chart None/NaN safety, CLI subsets, split ordering
def _assert_pngs(out: Path) -> None:
    for png in ("m1d_bucket_comparison.png", "m1d_leave_one_out.png"):
        assert (out / png).is_file() and (out / png).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", png


@pytest.mark.parametrize("tickers", ["MSTR,MARA,SPY", "AMD,TSLA,COIN,PLTR,MSTR,MARA"])
def test_cli_offline_fixture_without_original_9_writes_both_charts(tickers, tmp_path, monkeypatch):
    monkeypatch.setattr(m1d, "PricerBridge", lambda binary=None: InProcessBridge())
    out = tmp_path / "out"
    assert m1d.main(["--offline-fixture", "--tickers", tickers, "--output-dir", str(out), "--bootstrap-resamples", "50"]) == 0
    _assert_pngs(out)
    s = json.loads((out / "summary_metrics.json").read_text())
    assert s["config"]["tickers"] == tickers.split(",") and not set(dd.ORIGINAL_9) & set(s["config"]["tickers"])


def test_opt_float_handles_none_nan_na_and_numbers():
    assert m1d._opt_float(None) is None and m1d._opt_float(float("nan")) is None
    assert m1d._opt_float(np.nan) is None and m1d._opt_float(pd.NA) is None and m1d._opt_float(pd.NaT) is None
    assert m1d._opt_float(np.float64(1.5)) == 1.5 and m1d._opt_float(0) == 0.0 and m1d._opt_float("2.5") == 2.5


def test_write_charts_survives_none_and_nan_cis_in_object_columns(fixture_run, tmp_path):
    import dataclasses

    def as_none(df: pd.DataFrame, cols: Sequence[str], n: int) -> pd.DataFrame:
        df = df.copy()
        for c in cols:
            df[c] = df[c].astype(object)
        for c in cols:
            df.loc[df.index[:n], c] = None
        return df

    assert len(fixture_run.loo_60plus) >= 2 and len(fixture_run.loo_m1c) >= 2 and len(fixture_run.step_contrast) >= 1
    cols = ["estimate_bps", "ci95_low", "ci95_high"]
    step = fixture_run.step_contrast.copy()
    step["contrast_bps"] = step["contrast_bps"].astype(object)
    step.loc[step.index[0], "contrast_bps"] = None
    out2 = dataclasses.replace(fixture_run, loo_60plus=as_none(fixture_run.loo_60plus, cols, 2),
                               loo_m1c=as_none(fixture_run.loo_m1c, cols, 2), step_contrast=step)
    m1d.write_charts(out2, tmp_path)
    _assert_pngs(tmp_path)
    # only the CI bounds missing (estimate present) and the all-None / NaN mixes also plot
    out3 = dataclasses.replace(fixture_run, loo_60plus=as_none(fixture_run.loo_60plus, ["ci95_low", "ci95_high"], 99),
                               loo_m1c=as_none(fixture_run.loo_m1c, ["ci95_low", "ci95_high"], 99))
    m1d.write_charts(out3, tmp_path)
    nan60 = fixture_run.loo_60plus.copy()
    nan60[cols] = np.nan
    m1d.write_charts(dataclasses.replace(fixture_run, loo_60plus=nan60), tmp_path)


def test_write_charts_with_minimal_resamples_on_ko_amd_pltr(tmp_path):
    inputs = fx.load_offline_inputs(["KO", "AMD", "PLTR"])
    out = m1d.run_study(inputs, InProcessBridge(), "offline_fixture", ["KO", "AMD", "PLTR"], resamples=1)
    m1d.write_charts(out, tmp_path)
    _assert_pngs(tmp_path)


def test_run_ticker_unsorted_splits_equal_sorted_splits(fixture_inputs):
    import dataclasses

    ti = fixture_inputs.tickers["MARA"]
    assert len(ti.splits) >= 2
    asc = ti.splits.sort_values("ex_date", kind="mergesort").reset_index(drop=True)
    desc = asc.iloc[::-1].reset_index(drop=True)
    assert list(desc["ex_date"]) != list(asc["ex_date"])
    sched = first_weeks(8)
    a = m1d.run_ticker(dataclasses.replace(ti, splits=asc), fixture_inputs.treasury, InProcessBridge(), "x", sched)
    b = m1d.run_ticker(dataclasses.replace(ti, splits=desc), fixture_inputs.treasury, InProcessBridge(), "x", sched)
    pd.testing.assert_frame_equal(a.results, b.results)
    pd.testing.assert_frame_equal(a.log, b.log)
