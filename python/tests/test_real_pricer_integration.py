"""Integration tests against the REAL compiled C++17 ``bsm_pricer_cli``.

Skipped locally when the binary is absent; set ``QTLAB_REQUIRE_REAL_PRICER=1`` (done in CI) to make a
missing binary a hard failure.
"""

from __future__ import annotations

import json
import math
import subprocess

import pytest

from qtlab_research.pricer_bridge import PricerBridge, PricerError
from stub_pricer import price as ref_price
from test_demo_m1 import check_demo_output, run_demo

GOLDEN = {"price": 10.450583572185565, "delta": 0.6368306511756191,
          "gamma": 0.018762017345846895, "vega": 0.3752403469169379}
CASES = {
    "A": ("call", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2),
    "A_put": ("put", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2),
    "B": ("call", 100.0, 100.0, 1.0, 0.05, 0.02, 0.2),
    "C": ("call", 110.0, 100.0, 0.5, 0.04, 0.03, 0.25),
    "C_put": ("put", 110.0, 100.0, 0.5, 0.04, 0.03, 0.25),
    "scenario": ("call", 100.0, 100.0, 30 / 365, 0.04, 0.0, 0.1523),
}


def test_real_cli_golden_vector_exact_json(real_pricer):
    proc = subprocess.run([real_pricer, "--type", "call", "--spot", "100", "--strike", "100", "--expiry", "1",
                           "--rate", "0.05", "--dividend", "0", "--vol", "0.2"],
                          capture_output=True, text=True, check=True)
    obj = json.loads(proc.stdout)
    assert obj["vega_unit"] == "per_0.01_vol" and obj["warnings"] == [] and obj["ok"] is True
    for k, v in GOLDEN.items():
        assert obj[k] == pytest.approx(v, abs=1e-12)


@pytest.mark.parametrize("name", list(CASES))
def test_real_cli_matches_python_reference_through_bridge(real_pricer, name):
    typ, s, k, t, r, q, sig = CASES[name]
    got = PricerBridge(real_pricer).price(typ, s, k, t, r, q, sig)
    ref = ref_price(typ, s, k, t, r, q, sig)
    for key in ("price", "delta", "gamma", "vega"):
        assert got[key] == pytest.approx(ref[key], abs=1e-12, rel=1e-12), (name, key)


def test_real_cli_error_exit_surfaces_as_pricer_error(real_pricer):
    with pytest.raises(PricerError, match="exited with code 2"):
        PricerBridge(real_pricer).price("call", -1.0, 100.0, 1.0, 0.05, 0.0, 0.2)
    with pytest.raises(PricerError, match="exited with code 2"):
        PricerBridge(real_pricer).price("call", 100.0, 100.0, 1.0, 0.05, 0.0, -0.1)


def test_real_cli_null_greeks_at_expiry_kink_accepted(real_pricer):
    res = PricerBridge(real_pricer).price("call", 100.0, 100.0, 0.0, 0.05, 0.0, 0.2)
    assert res["delta"] is None and res["gamma"] is None and res["vega"] == 0.0 and res["warnings"]


def test_offline_demo_against_real_cli(capsys, tmp_path, real_pricer):
    rc, out, err = run_demo(capsys, tmp_path, real_pricer)
    check_demo_output(rc, out, err, tmp_path)
    assert math.isfinite(json.loads((tmp_path / "demo_m1_results.json").read_text())["vega_vs_exact"]["vomma"])


# ---------------------------------------------------------------- M1B pipeline against the real binary
def test_m1b_offline_pipeline_real_cli_matches_reference_bsm(real_pricer):
    import datetime as dt

    from qtlab_research import m1b_fixture as fx
    from qtlab_research import m1b_quotes_study as ms

    inputs = fx.load_offline_inputs()
    sched = [r for r in ms.weekly_schedule() if r["scheduled_date"] in (dt.date(2024, 3, 6), dt.date(2024, 6, 18), dt.date(2025, 6, 4))]
    assert len(sched) == 3
    res, log = ms.run_schedule(inputs, PricerBridge(real_pricer), "offline_fixture", sched)
    assert len(res) == 6 and (log["status"] == "ok").all()
    for r in res.itertuples(index=False):
        for w in (20, 60):
            ref = ref_price(r.option_type, r.spot, r.strike, r.T_years, r.rate_r, r.div_yield_q, getattr(r, f"vol_{w}d"))
            assert getattr(r, f"model_{w}d") == pytest.approx(ref["price"], abs=1e-9, rel=1e-12)
    assert set(res["benchmark_label"]) == {ms.BENCHMARK_LABEL}


def test_m1b_cboe_example_real_cli_and_separation(real_pricer):
    from qtlab_research import m1b_fixture as fx
    from qtlab_research import m1b_quotes_study as ms

    inputs = fx.load_offline_inputs()
    ex = ms.build_cboe_example(inputs.cboe, inputs, PricerBridge(real_pricer))
    assert ex["status"] == "ok" and ex["pooled_with_eod"] is False and ex["quote_time_et"] == "15:45"
    for leg in ex["legs"].values():
        assert math.isfinite(leg["model_20d"]) and math.isfinite(leg["model_60d"]) and leg["model_20d"] != leg["model_60d"]
        assert leg["err_20d"] == pytest.approx(leg["model_20d"] - leg["mid"], abs=1e-12)


# ---------------------------------------------------------------- M1C pipeline against the real binary
def test_m1c_offline_pipeline_real_cli_matches_reference_bsm_and_m1b_spy(real_pricer):
    import datetime as dt

    from qtlab_research import m1b_quotes_study as ms
    from qtlab_research import m1c_fixture as fx
    from qtlab_research import m1c_stocks_study as st

    inputs = fx.load_offline_inputs(["NVDA", "KO", "SPY"])
    wanted = (dt.date(2024, 3, 6), dt.date(2024, 6, 12), dt.date(2025, 6, 4))     # NVDA: pre-split, post-split, later
    sched = [r for r in ms.weekly_schedule() if r["scheduled_date"] in wanted]
    assert len(sched) == 3
    bridge = PricerBridge(real_pricer)
    runs = {t: st.run_ticker(inputs.tickers[t], inputs.treasury, bridge, "offline_fixture", sched) for t in ("NVDA", "KO", "SPY")}
    for t, run in runs.items():
        assert len(run.results) == 6 and (run.log["status"] == "ok").all(), t
        for r in run.results.itertuples(index=False):
            for w in (20, 60):                      # S, K, T, r, q held fixed; only vol varies between the two prices
                ref = ref_price(r.option_type, r.spot, r.strike, r.T_years, r.rate_r, r.div_yield_q, getattr(r, f"vol_{w}d"))
                assert getattr(r, f"model_{w}d") == pytest.approx(ref["price"], abs=1e-9, rel=1e-12), (t, r.date, w)
            expect_d = 1e4 * (abs(r.model_20d - r.mid) - abs(r.model_60d - r.mid)) / r.spot
            assert r.D_bps == pytest.approx(expect_d, rel=1e-12, abs=1e-9)
            assert r.model_20d != r.model_60d and r.benchmark_label == st.BENCHMARK_LABEL
    nv = runs["NVDA"].results
    post = nv[nv["date"] == "2024-06-12"].iloc[0]
    norm = st.normalised_ttm_dividends(inputs.tickers["NVDA"].dividends, inputs.tickers["NVDA"].splits, dt.date(2024, 6, 12))
    assert post["ttm_dividend"] == pytest.approx(norm["total"], abs=1e-15) and post["ttm_dividend_raw"] > post["ttm_dividend"]
    assert post["div_yield_q"] == pytest.approx(math.log(1 + norm["total"] / post["spot"]), abs=1e-15)
    # SPY reference: the real-CLI M1C rows reproduce the unmodified M1B pipeline (also run with the real CLI)
    reg = st.spy_regression_check(inputs.tickers["SPY"], inputs.treasury, bridge, runs["SPY"].results, "offline_fixture", sched)
    assert reg["status"] == "match" and reg["checks"][0]["max_abs_diff"] == 0.0



# ---------------------------------------------------------------- M1D pipeline against the real binary
def test_m1d_offline_pipeline_real_cli_stock_dividend_reference_bsm_and_regressions(real_pricer, tmp_path):
    import datetime as dt

    from qtlab_research import m1b_quotes_study as ms
    from qtlab_research import m1c_stocks_study as st
    from qtlab_research import m1d_extreme_vol_study as m1d
    from qtlab_research import m1d_fixture as fx

    names = ["MSTR", "MARA", "NVDA", "KO", "SPY"]
    inputs = fx.load_offline_inputs(names)
    wanted = (dt.date(2024, 3, 6), dt.date(2024, 8, 14), dt.date(2025, 6, 4))     # MSTR: pre / post 9-for-1 stock dividend / later
    sched = [r for r in ms.weekly_schedule() if r["scheduled_date"] in wanted]
    assert len(sched) == 3
    bridge = PricerBridge(real_pricer)
    runs = {t: m1d.run_ticker(inputs.tickers[t], inputs.treasury, bridge, "offline_fixture", sched) for t in names}
    for t, run in runs.items():
        assert len(run.results) == 6 and (run.log["status"] == "ok").all(), t
        for r in run.results.itertuples(index=False):
            for w in (20, 60):                      # S, K, T, r, q held fixed; only vol varies between the two prices
                ref = ref_price(r.option_type, r.spot, r.strike, r.T_years, r.rate_r, r.div_yield_q, getattr(r, f"vol_{w}d"))
                assert getattr(r, f"model_{w}d") == pytest.approx(ref["price"], abs=1e-9, rel=1e-12), (t, r.date, w)
            expect_d = 1e4 * (abs(r.model_20d - r.mid) - abs(r.model_60d - r.mid)) / r.spot
            assert r.D_bps == pytest.approx(expect_d, rel=1e-12, abs=1e-9)
            assert r.benchmark_label == m1d.BENCHMARK_LABEL and r.model_20d != r.model_60d
    # MSTR 9-for-1 stock dividend (= x10): raw spot is on the x10 basis before 2024-08-08, x1 after; basis checks verified
    mstr = inputs.tickers["MSTR"]
    assert list(mstr.splits["ratio"]) == [10.0]
    adj = mstr.adj_bars.set_index("session_date")["close"]
    res = runs["MSTR"].results
    assert res.iloc[0]["spot"] / adj[dt.date.fromisoformat(res.iloc[0]["date"])] == pytest.approx(10.0, rel=1e-12)
    assert res.iloc[-1]["spot"] / adj[dt.date.fromisoformat(res.iloc[-1]["date"])] == pytest.approx(1.0, rel=1e-12)
    assert set(res["split_basis_status"]) <= {"verified_raw_basis", "verified_raw_basis_strike_only"}
    # retained M1C tickers: the M1D pipeline equals the M1C pipeline exactly, also with the real binary
    for t in ("NVDA", "KO"):
        old = st.run_ticker(inputs.tickers[t], inputs.treasury, bridge, "offline_fixture", sched)
        assert list(old.results["D_bps"]) == list(runs[t].results["D_bps"])
    # SPY reference: unmodified M1B pipeline reproduced to 0.0 max difference
    reg = st.spy_regression_check(inputs.tickers["SPY"], inputs.treasury, bridge, runs["SPY"].results, "offline_fixture", sched)
    assert reg["status"] == "match" and reg["checks"][0]["max_abs_diff"] == 0.0
    # M1C regression guard (original_9 + SPY) through the real CLI: identical -> match; drift -> RegressionError
    out = m1d.run_study(inputs, bridge, "offline_fixture", ["NVDA", "KO", "SPY"], resamples=50, schedule=sched)
    csv = tmp_path / "m1c_contract_results.csv"
    out.results.to_csv(csv, index=False)
    ok = m1d.run_study(inputs, bridge, "offline_fixture", ["NVDA", "KO", "SPY"], resamples=50, schedule=sched, m1c_results_csv=csv)
    chk = ok.summary["regression"]["m1c_original_9_and_spy"]
    assert chk["status"] == "match" and chk["max_abs_diff"] == 0.0
    bad = out.results.copy()
    bad.loc[bad.index[1], "model_60d"] += 1e-6
    bad.to_csv(csv, index=False)
    with pytest.raises(m1d.RegressionError, match="model_60d"):
        m1d.run_study(inputs, bridge, "offline_fixture", ["NVDA", "KO", "SPY"], resamples=50, schedule=sched, m1c_results_csv=csv)


# ---------------------------------------------------------------- M2A batch, American CRR & IV against the real binary
def test_m2a_real_cli_batch_european_matches_legacy_and_american_vectors(real_pricer):
    from qtlab_research.m2a_vrp_study import SPEC_VECTORS
    from qtlab_research.pricer_bridge import (BatchPricerBridge, american_price_request, european_price_request)

    legacy = PricerBridge(real_pricer).price("call", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2)
    batch = BatchPricerBridge(real_pricer)
    reqs = [european_price_request("call", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2)]
    reqs += [american_price_request(typ, S, K, T, r, q, sig, 500)
             for (_, typ, S, K, T, r, q, sig, _, _) in SPEC_VECTORS]
    out = batch.run(reqs)
    assert batch.n_subprocesses == 1 and len(out) == 1 + len(SPEC_VECTORS)
    # Bitwise parity between legacy single-call CLI and batch European mode
    for k in ("price", "delta", "gamma", "vega"):
        assert out[0][k] == legacy[k], k
    for idx, (vid, _typ, _S, _K, _T, _r, _q, _sig, p500, _pref) in enumerate(SPEC_VECTORS, start=1):
        r = out[idx]
        assert r["price"] == pytest.approx(p500, abs=1e-9), vid
        assert r["early_exercise_premium"] >= 0.0
        if vid in ("V2", "V7"):
            assert r["early_exercise_premium"] == pytest.approx(0.0, abs=1e-12)


def test_m2a_real_cli_batch_iv_roundtrip_and_rejections(real_pricer):
    from qtlab_research.pricer_bridge import (BatchPricerBridge, american_price_request, european_price_request,
                                              iv_outcome, iv_request)

    batch = BatchPricerBridge(real_pricer)
    cases = [
        ("call", 100.0, 100.0, 30 / 365, 0.05, 0.0, 0.25),
        ("put", 100.0, 105.0, 30 / 365, 0.05, 0.03, 0.35),
        ("call", 100.0, 95.0, 45 / 365, 0.04, 0.06, 0.40),
    ]
    price_reqs = []
    for args in cases:
        price_reqs.append(european_price_request(*args))
        price_reqs.append(american_price_request(*args, steps=500))
    prices = batch.run(price_reqs)

    iv_reqs = []
    for i, (typ, S, K, T, r, q, _sig) in enumerate(cases):
        p_e = prices[2 * i]["price"]
        p_a = prices[2 * i + 1]["price"]
        iv_reqs.append(iv_request("european", typ, S, K, T, r, q, p_e))
        iv_reqs.append(iv_request("american", typ, S, K, T, r, q, p_a, steps=500))
        iv_reqs.append(iv_request("european", typ, S, K, T, r, q, p_a))
    # Plus structured non-invertible quotes and one invalid argument
    iv_reqs.append(iv_request("american", "put", 100.0, 100.0, 1.0, 0.05, 0.0, -1.0, steps=500))
    iv_reqs.append(iv_request("american", "call", 100.0, 100.0, 0.0, 0.05, 0.0, 1.0, steps=500))
    iv_reqs.append(iv_request("american", "put", 100.0, 110.0, 0.5, 0.05, 0.0, 5.0, steps=500))
    iv_reqs.append(iv_request("european", "put", 100.0, 110.0, 1.0, 0.05, 0.0, 120.0))
    iv_reqs.append(european_price_request("call", -1.0, 100.0, 1.0, 0.05, 0.0, 0.2))

    res = batch.run(iv_reqs, raise_on_error=False)
    for i, (_typ, _S, _K, _T, _r, _q, sig) in enumerate(cases):
        oe = iv_outcome(res[3 * i])
        oa = iv_outcome(res[3 * i + 1])
        oe_on_pa = iv_outcome(res[3 * i + 2])
        assert oe["ok"] is True and oe["iv"] == pytest.approx(sig, abs=1e-8)
        assert oa["ok"] is True and oa["iv"] == pytest.approx(sig, abs=1e-7)
        assert oe_on_pa["ok"] is True and oe_on_pa["iv"] >= oa["iv"] - 1e-6
    n0 = 3 * len(cases)
    assert res[n0]["ok"] is True and res[n0]["iv"] is None and res[n0]["reason_code"] == "NONPOSITIVE_PRICE"
    assert res[n0 + 1]["ok"] is True and res[n0 + 1]["iv"] is None and res[n0 + 1]["reason_code"] == "EXPIRED"
    assert res[n0 + 2]["ok"] is True and res[n0 + 2]["iv"] is None and res[n0 + 2]["reason_code"] == "SUB_INTRINSIC"
    assert res[n0 + 3]["ok"] is True and res[n0 + 3]["iv"] is None and res[n0 + 3]["reason_code"] == "ABOVE_UPPER_BOUND"
    assert res[n0 + 4]["ok"] is False and res[n0 + 4]["error_code"] == "INVALID_ARGUMENT"


def test_m2a_offline_subset_pipeline_against_real_cli(real_pricer, tmp_path):
    from qtlab_research import m2a_vrp_study as m2a

    rc = m2a.main([
        "--offline-fixture", "--skip-regressions",
        "--tickers", "KO,NVDA,AMD,MSTR,SPY",
        "--pricer-bin", real_pricer,
        "--bootstrap-resamples", "100",
        "--output-dir", str(tmp_path),
    ])
    assert rc == 0
    s = json.loads((tmp_path / "summary_metrics.json").read_text(encoding="utf-8"))
    assert s["source"] == "offline_fixture"
    assert s["provenance"]["binary"]["sha256"] and len(s["provenance"]["binary"]["sha256"]) == 64
    assert s["american_bsm_vs_model_60d_max_abs_diff"] <= 1e-12
    assert "MSTR" in s["counts"]["tickers_with_no_data"]
    assert s["iv"]["iv_ordering_violations"] == 0
    assert (tmp_path / "m2a_eep_by_dividend_class.png").is_file()
    assert (tmp_path / "m2a_vrp_by_bucket.png").is_file()
    assert (tmp_path / "m2a_abs_err_euro_vs_amer.png").is_file()
