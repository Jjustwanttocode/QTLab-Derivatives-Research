"""Offline regression tests for the M1B EOD SPY quote study (stub pricer: no binary/network/credentials needed)."""

from __future__ import annotations

import datetime as dt
import json
import math
import struct

import numpy as np
import pandas as pd
import pytest

from helpers import STUB, InProcessBridge
from qtlab_research import m1b_data as md
from qtlab_research import m1b_fixture as fx
from qtlab_research import m1b_quotes_study as ms

D = dt.date


def bits(x: float) -> bytes:
    return struct.pack("<d", x)


def chain(rows, date=D(2024, 3, 6)):
    """rows: (expiry, strike, cp, bid, ask[, size]) -> normalised frame dated ``date``."""
    recs = []
    for r in rows:
        recs.append({"date": date, "expiry": r[0], "strike": float(r[1]), "cp": r[2], "bid": float(r[3]),
                     "ask": float(r[4]), "size": float(r[5]) if len(r) > 5 else np.nan,
                     "symbol": "SPY", "contract_id": f"SPY{r[0]:%y%m%d}{r[2][0].upper()}{int(r[1] * 1000):08d}"})
    return pd.DataFrame(recs)


def both(expiry, strike, bid=2.0, ask=2.1):
    return [(expiry, strike, "call", bid, ask), (expiry, strike, "put", bid, ask)]


# ---------------------------------------------------------------- schedule
def test_schedule_has_96_wednesdays_and_frozen_shifts():
    sched = ms.weekly_schedule()
    assert len(sched) == 96
    assert sched[0]["week_wednesday"] == D(2024, 3, 6) and sched[-1]["week_wednesday"] == D(2025, 12, 31)
    assert all(r["week_wednesday"].weekday() == 2 for r in sched)
    shifted = {r["week_wednesday"]: (r["scheduled_date"], r["shift_reason"]) for r in sched if r["shift_reason"]}
    assert {w: d for w, (d, _) in shifted.items()} == {
        D(2024, 6, 19): D(2024, 6, 18), D(2024, 7, 3): D(2024, 7, 2), D(2024, 12, 25): D(2024, 12, 23),
        D(2025, 1, 1): D(2024, 12, 31), D(2025, 12, 24): D(2025, 12, 23)}
    assert shifted[D(2024, 6, 19)][1] == "holiday" and shifted[D(2024, 7, 3)][1] == "early_close_1300_ET"
    assert len({r["scheduled_date"] for r in sched}) == 96  # no collisions


def test_expiry_years_uses_1600_et_closes_including_dst_change():
    assert ms.expiry_years(D(2024, 4, 10), D(2024, 5, 10)) == pytest.approx(30 / 365, abs=1e-15)
    # DST starts 2024-03-10: 16:00 EST -> 16:00 EDT is 23 h shorter in UTC
    assert ms.expiry_years(D(2024, 3, 6), D(2024, 3, 13)) == pytest.approx((7 * 86400 - 3600) / (365 * 86400), abs=1e-15)


# ---------------------------------------------------------------- quote quality
@pytest.mark.parametrize("bid,ask,size,expect", [
    (1.0, 1.1, None, []),
    (0.0, 1.0, None, ["bid_not_positive"]),
    (1.0, 1.0, None, ["ask_not_above_bid"]),
    (1.1, 1.0, None, ["ask_not_above_bid"]),
    (float("nan"), 1.0, None, ["non_finite_quote"]),
    (1.0, float("inf"), None, ["non_finite_quote"]),
    (0.09, 0.10, None, ["midpoint_below_0.10"]),
    (0.09, 0.11, None, []),                       # mid exactly 0.10 passes
    (1.0, 1.3, None, ["relative_spread_above_25pct"]),   # spread/mid = 0.2609
    (1.0, 1.2857, None, []),                      # ~0.25 passes (0.2857/1.14285 = 0.25)
    (1.0, 1.1, 0, ["size_below_1"]),
    (1.0, 1.1, 1, []),
])
def test_quote_reasons(bid, ask, size, expect):
    assert ms.quote_reasons(bid, ask, size) == expect


# ---------------------------------------------------------------- contract selection
def test_selection_minimises_distance_to_30dte_and_ties_choose_longer():
    d = D(2024, 3, 6)
    rows = both(d + dt.timedelta(days=25), 500) + both(d + dt.timedelta(days=35), 500)  # |D-30| = 5 both
    sel = ms.select_contracts(chain(rows), 500.0, d)
    assert sel["dte"] == 35 and sel["status"] == "ok" and sel["n_candidate_expiries"] == 2
    rows = both(d + dt.timedelta(days=28), 500) + both(d + dt.timedelta(days=34), 500) + both(d + dt.timedelta(days=21), 500)
    assert ms.select_contracts(chain(rows), 500.0, d)["dte"] == 28


def test_selection_requires_common_call_put_strike_and_dte_window():
    d = D(2024, 3, 6)
    e30, e40 = d + dt.timedelta(days=30), d + dt.timedelta(days=40)
    rows = [(e30, 500, "call", 2, 2.1)] + [(e30, 505, "put", 2, 2.1)] + both(e40, 495) + both(d + dt.timedelta(days=20), 500) \
        + both(d + dt.timedelta(days=46), 500)
    sel = ms.select_contracts(chain(rows), 500.0, d)
    assert sel["expiry"] == e40 and sel["strike"] == 495.0 and sel["n_candidate_expiries"] == 1  # 30d lacks a common strike
    assert ms.select_contracts(chain(both(d + dt.timedelta(days=20), 500) + both(d + dt.timedelta(days=46), 500)), 500.0, d)[
        "reason"].startswith("no_eligible_expiry")


def test_selection_standard_monthly_tiebreak_key():
    assert ms.is_standard_monthly(D(2024, 3, 15)) and not ms.is_standard_monthly(D(2024, 3, 22))
    assert not ms.is_standard_monthly(D(2024, 3, 14))  # Thursday


def test_strike_nearest_spot_and_tie_goes_to_lower():
    d, e = D(2024, 3, 6), D(2024, 4, 5)
    rows = both(e, 498) + both(e, 502) + both(e, 510)
    assert ms.select_contracts(chain(rows), 500.0, d)["strike"] == 498.0       # tie 2.0/2.0 -> lower
    assert ms.select_contracts(chain(rows), 500.9, d)["strike"] == 502.0


def test_failed_quote_never_switches_contract_and_pricing_error_is_not_an_input():
    d, e = D(2024, 3, 6), D(2024, 4, 5)
    rows = [(e, 500, "call", 2.0, 2.1), (e, 500, "put", 2.0, 4.0)] + both(e, 501, 2.0, 2.1) + both(e + dt.timedelta(days=-1), 500)
    sel = ms.select_contracts(chain(rows), 500.0, d)
    assert sel["strike"] == 500.0 and sel["expiry"] == e            # not switched to the clean 501 strike
    assert sel["status"] == "partial_single_leg" and sel["legs"]["put"]["reasons"] == ["relative_spread_above_25pct"]
    assert sel["legs"]["call"]["reasons"] == []
    both_bad = [(e, 500, "call", 0.0, 2.1), (e, 500, "put", 2.0, 4.0)] + both(e, 501)
    sel = ms.select_contracts(chain(both_bad), 500.0, d)
    assert sel["status"] == "excluded" and sel["reason"] == "both_legs_failed_quote_filters" and sel["strike"] == 500.0


def test_duplicate_rows_for_selected_contract_invalidate_that_leg():
    d, e = D(2024, 3, 6), D(2024, 4, 5)
    rows = both(e, 500) + [(e, 500, "call", 2.0, 2.1)]
    sel = ms.select_contracts(chain(rows), 500.0, d)
    assert sel["legs"]["call"]["reasons"] == ["duplicate_quote_rows"] and sel["status"] == "partial_single_leg"


def test_adjusted_roots_and_other_symbols_are_excluded():
    d = D(2024, 3, 6)
    c = pd.DataFrame({"date": [d] * 4, "symbol": ["SPY", "SPY", "QQQ", "SPY"],
                      "contract_id": ["SPY240405C00500000", "1SPY240405C00500000", "QQQ240405C00500000", "2SPY240405C00500000"]})
    assert ms.md.standard_spy_mask(c).tolist() == [True, False, False, False]
    assert md.contract_root("1SPY240405C00500000") == "1SPY" and md.contract_root("SPY240405P00500000") == "SPY"
    assert md.contract_root("garbage") is None


# ---------------------------------------------------------------- spread scoring / flags
def test_spread_score_exact_values():
    inside = ms.spread_score(5.06, 4.90, 5.10)
    assert inside["inside"] is True and inside["dist_outside"] == 0.0
    assert inside["mid"] == pytest.approx(5.0) and inside["err"] == pytest.approx(0.06)
    outside = ms.spread_score(5.60, 4.90, 5.10)
    assert outside["inside"] is False and outside["dist_outside"] == pytest.approx(0.50)
    assert outside["err"] == pytest.approx(0.60) and outside["abs_err"] == pytest.approx(0.60)
    below = ms.spread_score(4.50, 4.90, 5.10)
    assert below["dist_outside"] == pytest.approx(0.40) and below["err"] == pytest.approx(-0.50)
    assert ms.spread_score(4.90, 4.90, 5.10)["inside"] is True  # boundary counts as inside


def test_put_early_exercise_bound_flag():
    assert ms.put_early_exercise_bound_flag("put", 110.0, 100.0, [9.0, 9.5]) is True      # model < K - S = 10
    assert ms.put_early_exercise_bound_flag("put", 110.0, 100.0, [10.5, 11.0]) is False
    assert ms.put_early_exercise_bound_flag("call", 110.0, 100.0, [0.0]) is False


# ---------------------------------------------------------------- causal inputs
def test_treasury_rate_is_lagged_one_business_day_and_log_compounded():
    t = pd.DataFrame({"date": [D(2024, 3, 4), D(2024, 3, 5), D(2024, 3, 6), D(2024, 3, 7)],
                      "y1m": [0.0530, 0.0531, 0.0999, 0.0777]})
    got = ms.lagged_treasury_rate(t, D(2024, 3, 6))
    assert got["obs_date"] == D(2024, 3, 5) and got["y"] == 0.0531 and got["r"] == math.log(1.0531)
    # Monday uses Friday's (or earlier) observation, never Monday's own
    t2 = pd.DataFrame({"date": [D(2024, 3, 1), D(2024, 3, 4)], "y1m": [0.05, 0.09]})
    assert ms.lagged_treasury_rate(t2, D(2024, 3, 4))["obs_date"] == D(2024, 3, 1)
    assert not ms.lagged_treasury_rate(t2, D(2024, 4, 3))["ok"]  # stale


def test_ttm_dividend_window_is_inclusive_of_d_and_excludes_future():
    div = pd.DataFrame({"ex_date": [D(2023, 3, 1), D(2023, 3, 20), D(2024, 3, 6), D(2024, 3, 7)], "amount": [9.0, 1.0, 2.0, 50.0]})
    got = ms.ttm_dividend_yield(div, D(2024, 3, 6), 400.0)
    assert got["ttm"] == 3.0 and got["n"] == 2 and got["q"] == math.log(1 + 3.0 / 400.0)
    assert ms.ex_dividend_in_window(div, D(2024, 3, 6), D(2024, 3, 8)) is True
    assert ms.ex_dividend_in_window(div, D(2024, 3, 7), D(2024, 3, 8)) is False  # ex_date == d is not in (d, E]


def _fake_adj(n=200, start=D(2023, 9, 1)):
    from qtlab_research.nyse_calendar import expected_sessions
    days = expected_sessions(start, D(2024, 12, 31))[:n]
    rng = np.random.default_rng(3)
    return days, list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))))


def test_previous_session_vols_use_61_closes_strictly_before_d():
    days, closes = _fake_adj()
    d = days[150]
    got = ms.previous_session_vols(days, closes, d)
    r = np.diff(np.log(closes[89:150]))  # closes idx 89..149 (61 closes) -> 60 returns ending at t_{k-1}
    assert got["ok"] and got["last_return_date"] == days[149]
    assert got["vol_60d"] == pytest.approx(np.std(r, ddof=1) * math.sqrt(252), rel=1e-12)
    assert got["vol_20d"] == pytest.approx(np.std(r[-20:], ddof=1) * math.sqrt(252), rel=1e-12)
    mutated = list(closes)
    for i in range(150, 200):
        mutated[i] *= 3.0
    again = ms.previous_session_vols(days, mutated, d)
    assert bits(again["vol_20d"]) == bits(got["vol_20d"]) and bits(again["vol_60d"]) == bits(got["vol_60d"])


def test_previous_session_vols_reject_gaps_and_short_history():
    days, closes = _fake_adj()
    d = days[150]
    gap_days, gap_closes = days[:100] + days[101:], closes[:100] + closes[101:]    # missing session inside window
    assert ms.previous_session_vols(gap_days, gap_closes, d)["reason"].startswith("missing_expected_session_in_window")
    prev_missing = days[:149] + days[150:]                                              # t_{k-1} itself missing
    assert ms.previous_session_vols(prev_missing, closes[:149] + closes[150:], d)["reason"].startswith("previous_session_missing")
    assert ms.previous_session_vols(days, closes, days[40])["reason"].startswith("insufficient_history")
    # a gap *older* than 61 sessions does not matter
    old_gap = days[:5] + days[6:]
    assert ms.previous_session_vols(old_gap, closes[:5] + closes[6:], d)["ok"] is True


# ---------------------------------------------------------------- offline end-to-end
@pytest.fixture(scope="module")
def offline_run():
    inputs = fx.load_offline_inputs()
    return inputs, ms.run_study(inputs, InProcessBridge(), "offline_fixture", resamples=500)


def test_offline_fixture_run_logs_every_date_and_exclusions(offline_run):
    inputs, out = offline_run
    log, res = out.log, out.results
    assert len(log) == 96 and log["source"].eq("offline_fixture").all()
    counts = out.summary["counts"]
    assert counts["exclusion_reasons"] == {"single_leg_only": 2, "archive_date_missing": 1}
    assert (counts["n_dates_both_legs_valid"], counts["n_dates_single_leg"], counts["n_dates_excluded"]) == (93, 2, 1)
    assert log.loc[log["exclusion_reason"] == "archive_date_missing", "scheduled_date"].shape[0] == 1
    assert (res["benchmark_label"] == ms.BENCHMARK_LABEL).all()
    assert not res["contract_id"].astype(str).str.startswith("1SPY").any()
    assert (res["last_quote_time"] == "unknown").all() and res["quote_age_seconds"].isna().all()
    assert (res["quote_freshness_status"] == "unknown").all() and res["american_exercise_flag"].all()
    single = res.loc[~res["paired_date"], "date"].unique()
    assert len(single) == 2 and out.summary["primary_comparison"]["n_single_leg_dates"] == 2
    assert out.summary["primary_comparison"]["n_paired_dates"] == 93


def test_only_volatility_differs_between_estimators(offline_run):
    _, out = offline_run
    res = out.results
    stub_price = __import__("stub_pricer").price
    for r in res.head(12).itertuples(index=False):
        for w in (20, 60):
            ref = stub_price(r.option_type, r.spot, r.strike, r.T_years, r.rate_r, r.div_yield_q, getattr(r, f"vol_{w}d"))
            assert getattr(r, f"model_{w}d") == pytest.approx(ref["price"], abs=1e-12, rel=1e-12)
    assert (res["vol_20d"] != res["vol_60d"]).all()


def test_cboe_example_is_separate_and_never_pooled(offline_run, tmp_path):
    inputs, out = offline_run
    ex = out.cboe_example
    assert ex["pooled_with_eod"] is False and ex["quote_date"] == "2023-08-25" and ex["quote_time_et"] == "15:45"
    assert ex["underlying_price_1545"] == 440.5 and ex["legs"]["call"]["bid"] < ex["legs"]["call"]["ask"]
    assert "2023-08-25" not in set(out.results["date"]) and ex["benchmark_label"] == ms.BENCHMARK_LABEL
    assert ex["status"] == "ok" and set(ex["legs"]) == {"call", "put"}
    assert out.summary["metrics"]["overall"]["20d"]["n"] == len(out.results)  # example rows not in metrics
    ms.write_outputs(out, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "cboe_2023_08_25_1545_example.json", "spy_m1b_comparison.png", "spy_m1b_contract_results.csv",
        "spy_m1b_schedule_log.csv", "summary_metrics.json"]
    assert not pd.read_csv(tmp_path / "spy_m1b_contract_results.csv")["date"].eq("2023-08-25").any()
    assert (tmp_path / "spy_m1b_comparison.png").stat().st_size > 5000


def test_strict_causality_future_data_cannot_change_inputs_or_prices():
    inputs = fx.load_offline_inputs()
    bridge = InProcessBridge()
    item = [r for r in ms.weekly_schedule() if r["scheduled_date"] == D(2025, 6, 4)]
    assert len(item) == 1
    d = item[0]["scheduled_date"]
    base, _ = ms.run_schedule(inputs, bridge, "t", item)
    mutated = fx.load_offline_inputs()
    rng = np.random.default_rng(5)
    for bars, cmp_ge in ((mutated.adj_bars, True), (mutated.raw_bars, False)):   # adj: >= d, raw: > d (S_d is an input)
        mask = bars["session_date"] >= d if cmp_ge else bars["session_date"] > d
        bars.loc[mask, "close"] = bars.loc[mask, "close"].to_numpy() * rng.uniform(0.3, 3.0, int(mask.sum()))
    mutated.treasury.loc[mutated.treasury["date"] >= d, "y1m"] = 0.123
    mutated.dividends.loc[mutated.dividends["ex_date"] > d, "amount"] = 77.0
    changed, _ = ms.run_schedule(mutated, bridge, "t", item)
    assert len(base) == len(changed) == 2
    for col in ("vol_20d", "vol_60d", "rate_r", "y_1m", "div_yield_q", "ttm_dividend", "model_20d", "model_60d",
                "err_20d", "err_60d"):
        assert [bits(float(x)) for x in base[col]] == [bits(float(x)) for x in changed[col]], col
    # sensitivity: mutating the information at/before d DOES move the inputs (guards against a vacuous test)
    sens = fx.load_offline_inputs()
    sens.treasury.loc[sens.treasury["date"] == ms.previous_weekday(d), "y1m"] = 0.123
    moved, _ = ms.run_schedule(sens, bridge, "t", item)
    assert moved["rate_r"].iloc[0] != base["rate_r"].iloc[0]
    sens = fx.load_offline_inputs()
    sens.adj_bars.loc[sens.adj_bars["session_date"] == ms.expected_sessions(d - dt.timedelta(days=5), d - dt.timedelta(days=1))[-1],
                      "close"] *= 1.05
    moved, _ = ms.run_schedule(sens, bridge, "t", item)
    assert moved["vol_20d"].iloc[0] != base["vol_20d"].iloc[0]


def test_schedule_log_records_archive_gap_for_missing_options_date():
    inputs = fx.load_offline_inputs()
    inputs.options = inputs.options[inputs.options["date"] != D(2024, 3, 6)]
    res, log = ms.run_schedule(inputs, InProcessBridge(), "t", ms.weekly_schedule()[:2])
    assert log["exclusion_reason"].tolist()[0] == "archive_date_missing" and log["status"].tolist()[0] == "excluded"
    assert set(res["date"]) == {"2024-03-13"}


def test_cli_offline_fixture_writes_outputs(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ms, "PricerBridge", lambda binary=None: InProcessBridge())  # real binary: test_real_pricer_integration
    rc = ms.main(["--offline-fixture", "--pricer-bin", str(STUB), "--output-dir", str(tmp_path), "--bootstrap-resamples", "200"])
    out = capsys.readouterr().out
    assert rc == 0 and ms.BENCHMARK_LABEL in out and "source=offline_fixture" in out
    summary = json.loads((tmp_path / "summary_metrics.json").read_text())
    assert summary["provenance"]["source"] == "offline_fixture" and summary["counts"]["n_scheduled_weeks"] == 96


def test_local_options_csv_path_flag_offline_inputs(tmp_path):
    inputs = fx.load_offline_inputs()
    csv = tmp_path / "chain.csv"
    pd.read_csv(md.OPTIONS_FIXTURE).to_csv(csv, index=False)
    opts, files = md.load_options(csv, [D(2024, 3, 6)])
    assert files == [str(csv)] and set(opts["date"]) == {D(2024, 3, 6)} and set(opts["cp"]) == {"call", "put"}
    assert len(opts) == len(inputs.options[inputs.options["date"] == D(2024, 3, 6)])


# ---------------------------------------------------------------- pairing + bootstrap
def _results(rows):
    cols = {"date": [], "option_type": [], "abs_err_20d": [], "abs_err_60d": [], "paired_date": []}
    for date, cp, a20, a60, paired in rows:
        for k, v in zip(cols, (date, cp, a20, a60, paired)):
            cols[k].append(v)
    return pd.DataFrame(cols)


def test_date_level_pairing_equal_weight_per_date():
    res = _results([("2024-03-06", "call", 1.0, 0.5, True), ("2024-03-06", "put", 3.0, 1.0, True),   # D = (0.5 + 2.0)/2
                    ("2024-03-13", "call", 0.2, 0.7, False)])                                         # single leg: D = -0.5
    dd = ms.date_level_differences(res)
    assert dd["D"].tolist() == pytest.approx([1.25, -0.5]) and dd["n_legs"].tolist() == [2, 1] and dd["paired"].tolist() == [True, False]
    # a date with 2 legs and a date with 1 leg each contribute one observation to the primary statistic
    many = _results([(f"2024-03-{d:02d}", cp, 1.0 + i * 0.1, 1.0, True) for i, d in enumerate(range(1, 21)) for cp in ("call", "put")]
                    + [("2024-04-30", "call", 9.0, 1.0, False)])
    comp = ms.primary_comparison(many, resamples=200)
    assert comp["n_paired_dates"] == 20 and comp["n_single_leg_dates"] == 1 and comp["single_leg_mean_D"] == 8.0
    assert comp["mean_D_usd"] == pytest.approx(np.mean([i * 0.1 for i in range(20)]))


def test_block_bootstrap_is_deterministic_and_wraps_circularly():
    x = np.arange(10, dtype=float)
    a = ms.circular_block_bootstrap_means(x, 3, 1000, 20260301)
    b = ms.circular_block_bootstrap_means(x, 3, 1000, 20260301)
    assert np.array_equal(a, b) and not np.array_equal(a, ms.circular_block_bootstrap_means(x, 3, 1000, 1))
    assert a.min() >= 0 and a.max() <= 9 and abs(a.mean() - 4.5) < 0.3
    # block == n reproduces cyclic rotations of the whole series => every mean equals the sample mean
    assert np.allclose(ms.circular_block_bootstrap_means(x, 10, 50, 7), 4.5)
    # block == 1 is the iid bootstrap: sd ~ s/sqrt(n)
    iid = ms.circular_block_bootstrap_means(x, 1, 20000, 3)
    assert iid.std(ddof=1) == pytest.approx(np.std(x, ddof=0) / math.sqrt(10), rel=0.05)


def test_bootstrap_inference_fields_and_reproducibility():
    rng = np.random.default_rng(11)
    x = 0.4 + rng.normal(0, 0.3, 80)
    r1 = ms.bootstrap_inference(x, 6, 2000)
    r2 = ms.bootstrap_inference(x, 6, 2000)
    assert r1 == r2 and r1["seed"] == 20260301 and r1["block_length"] == 6 and r1["resamples"] == 2000
    assert r1["ci95_low"] < r1["mean"] < r1["ci95_high"] and r1["p_value_two_sided"] < 0.01
    null = ms.bootstrap_inference(rng.normal(0, 0.3, 80), 6, 2000)
    assert null["p_value_two_sided"] > 0.01 and 0 < null["p_value_two_sided"] <= 1
    nw = ms.newey_west(x, 5)
    assert nw["lags"] == 5 and nw["se"] > 0 and nw["p_value_normal"] < 0.01 and nw["n_eff"] > 0
    ar = np.zeros(300)
    e = np.random.default_rng(2).normal(size=300)
    for i in range(1, 300):
        ar[i] = 0.8 * ar[i - 1] + e[i]
    assert ms.newey_west(ar, 10)["n_eff"] < 0.5 * 300   # strong positive autocorrelation => N_eff well below N


def test_primary_comparison_reports_block_length_sensitivity():
    inputs_rows = [(f"d{i:03d}", cp, 1.0 + 0.05 * (i % 7), 1.0, True) for i in range(40) for cp in ("call", "put")]
    comp = ms.primary_comparison(_results(inputs_rows), resamples=300)
    assert [s["block_length"] for s in comp["block_length_sensitivity"]] == [2, 4, 6, 8, 12]
    assert comp["bootstrap_primary"]["block_length"] == 6 and comp["N_eff"] > 0
    assert comp["n_20d_better_dates"] + comp["n_60d_better_dates"] <= 40


def test_estimator_metrics_split_by_type():
    res = pd.DataFrame({"option_type": ["call", "put"], "spot": [500.0, 500.0], "err_20d": [0.06, -0.50],
                        "err_60d": [0.0, 0.1], "dist_outside_20d": [0.0, 0.40], "dist_outside_60d": [0.0, 0.0]})
    m = ms.estimator_metrics(res, 20)
    assert m["bias_usd"] == pytest.approx(-0.22) and m["mae_usd"] == pytest.approx(0.28)
    assert m["mae_bps_of_spot"] == pytest.approx(0.28 / 500 * 1e4) and m["inside_spread_rate_pct"] == 50.0
    assert m["mean_dist_outside_usd_all"] == pytest.approx(0.20) and m["mean_dist_outside_usd_when_outside"] == pytest.approx(0.40)
    assert ms.estimator_metrics(res.iloc[0:0], 20)["n"] == 0


# ---------------------------------------------------------------- loaders / fetch (no network: fake HTTP)
def test_loaders_parse_cached_formats(tmp_path):
    tre = tmp_path / "t.csv"
    tre.write_text("Date,1 Mo,1.5 Month,2 Mo\n2024-03-04,5.50,5.4,5.3\n2024-03-05,5.51,5.4,5.3\n")
    t = md.load_treasury_csv(tre)
    assert t["y1m"].tolist() == pytest.approx([0.055, 0.0551]) and t["date"].tolist() == [D(2024, 3, 4), D(2024, 3, 5)]
    div = md.parse_dividends({"corporate_actions": {"cash_dividends": [
        {"ex_date": "2024-03-15", "rate": 1.59, "process_date": "2024-03-19"}, {"ex_date": "2023-12-15", "rate": 1.9}]}})
    assert div["ex_date"].tolist() == [D(2023, 12, 15), D(2024, 3, 15)] and div["amount"].tolist() == [1.9, 1.59]
    cboe = md.normalise_cboe({"snapshot_1545_et": {
        "call": {"snapshot_time_et": "15:45:00", "active_underlying_price_1545": 440.79, "bid_1545": 6.63, "ask_1545": 6.67,
                 "bid_size_1545": 37, "ask_size_1545": 59},
        "put": {"snapshot_time_et": "15:45:00", "active_underlying_price_1545": 440.79, "bid_1545": 6.47, "ask_1545": 6.5,
                "bid_size_1545": 59, "ask_size_1545": 77}},
        "snapshot_eod_separate": {"call": {"bid_eod": 6.24}},
        "contract_spec": {"quote_date": "2023-08-25", "expiration": "2023-09-22", "strike": 441.0}})
    assert cboe["underlying_price"] == 440.79 and cboe["call"] == {"bid": 6.63, "ask": 6.67, "size": 37.0}
    assert cboe["put"]["bid"] == 6.47 and cboe["quote_time_et"] == "15:45"


def test_parquet_loader_filters_dates_and_maps_archive_schema(tmp_path):
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({
        "contract_id": ["SPY240405C00510000", "SPY240405P00510000", "SPY240405C00510000"], "symbol": ["SPY"] * 3,
        "expiration": ["2024-04-05"] * 3, "strike": [510.0] * 3, "type": ["call", "put", "call"],
        "bid": [7.5, 6.8, 7.4], "bid_size": [10, 20, 5], "ask": [7.6, 6.9, 7.5], "ask_size": [11, 21, 6],
        "date": ["2024-03-06", "2024-03-06", "2024-03-07"], "volume": [1, 2, 3]})
    p = tmp_path / "options_2024.parquet"
    df.to_parquet(p)
    opts, files = md.load_options(tmp_path, [D(2024, 3, 6)])
    assert len(opts) == 2 and set(opts["cp"]) == {"call", "put"} and opts["size"].tolist() == [10.0, 20.0]
    assert opts["expiry"].iloc[0] == D(2024, 4, 5) and files == [str(p)]
    with pytest.raises(md.DataError):
        md.normalise_options(pd.DataFrame({"foo": [1]}))


class _Resp:
    def __init__(self, text="", content=b"", obj=None, status=200):
        self.text, self.content, self._obj, self.status_code = text, content, obj, status

    def json(self):
        return self._obj


class _FakeHttp:
    def __init__(self):
        self.calls = []

    def get(self, url, **kw):
        self.calls.append(url)
        if "raw.githubusercontent.com" in url:
            return _Resp(content=b"PARQUET-BYTES")
        if "treasury.gov" in url:
            year = int(url.split("/")[-2] if url.split("/")[-2].isdigit() else url.split("field_tdr_date_value=")[1][:4])
            return _Resp(text=f"Date,1 Mo\n01/03/{year},5.0\n01/02/{year},4.9\n")
        if "corporate-actions" in url:
            return _Resp(obj={"corporate_actions": {"cash_dividends": [{"ex_date": "2024-03-15", "rate": 1.59}]}})
        return _Resp(status=404)


def test_fetch_helpers_with_fake_http_cache_and_normalise(tmp_path):
    from qtlab_research import m1b_fetch as mf

    http = _FakeHttp()
    man = mf.fetch_options(tmp_path, http)
    assert man["commit_sha"] == mf.PINNED_SHA and set(man["files"]) == {"options_2024.parquet", "options_2025.parquet"}
    n_calls = len(http.calls)
    mf.fetch_options(tmp_path, http)                       # cached: no new downloads
    assert len(http.calls) == n_calls
    t = md.load_treasury_csv(mf.fetch_treasury(tmp_path, http))
    assert t["date"].is_monotonic_increasing and t["date"].iloc[0] == D(2023, 1, 2) and len(t) == 6
    div = md.load_dividends_json(mf.fetch_dividends(tmp_path, "k", "s", http))
    assert div["amount"].tolist() == [1.59]
