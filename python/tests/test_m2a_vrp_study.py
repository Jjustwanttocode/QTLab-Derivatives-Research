"""Unit, regression-guard, and end-to-end offline tests for ``qtlab_research.m2a_vrp_study``."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from qtlab_research import alpaca_client as ac
from qtlab_research import m1b_quotes_study as ms
from qtlab_research import m1d_data as dd
from qtlab_research import m1d_extreme_vol_study as m1d
from qtlab_research import m1d_fixture as m1dfx
from qtlab_research import m2a_fixture as fx
from qtlab_research import m2a_vrp_study as m2a
from qtlab_research import pricer_bridge as pb
from qtlab_research import volatility_study as vs


@pytest.fixture(scope="module")
def offline_run(tmp_path_factory):
    """Run the full offline-fixture CLI once for the module and return ``(output_dir, summary)``."""
    out_dir = tmp_path_factory.mktemp("m2a_offline_e2e")
    rc = m2a.main([
        "--offline-fixture",
        "--skip-regressions",
        "--bootstrap-resamples", "200",
        "--output-dir", str(out_dir),
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary_metrics.json").read_text(encoding="utf-8"))
    return out_dir, summary


# ======================================================================================
# 1. Frozen specifications, groupings, and Holm-Bonferroni
# ======================================================================================
def test_frozen_constants_groupings_and_dividend_mismatch():
    assert m2a.LABEL_VRP == "IV - RV60 spread (VRP proxy)"
    assert m2a.STEPS_PRIMARY == 500
    assert m2a.CONV_STEPS == (100, 200, 500, 1000)
    assert m2a.CONV_WARN_BPS == 0.05
    assert m2a.BOOT_SEED == 20260301 and m2a.BOOT_RESAMPLES == 10_000
    assert m2a.PRIMARY_BLOCK == 6 and m2a.SENSITIVITY_BLOCKS == (2, 4, 6, 8, 12)
    assert len(m2a.LEG_COLUMNS) == 61
    assert set(m2a.DIVIDEND_CLASS_OF) == set(dd.ALL_TICKERS)
    assert m2a.COHORT_ORDER == ("original_9", "additional_6", "combined_15", "SPY")
    # SPY never pooled into equity cohorts
    for c in ("original_9", "additional_6", "combined_15"):
        assert "SPY" not in m2a.COHORT_TICKERS[c]

    # Dividend class is fixed by ticker; mismatch is flagged without reassignment
    assert m2a.dividend_class_mismatch("KO", 0.03) is False
    assert m2a.dividend_class_mismatch("ABBV", 0.0) is True
    assert m2a.dividend_class_mismatch("MSFT", 0.008) is False
    assert m2a.dividend_class_mismatch("NVDA", 0.0) is True
    assert m2a.dividend_class_mismatch("AMD", 0.0) is False
    assert m2a.dividend_class_mismatch("PLTR", 0.01) is True
    assert m2a.dividend_class_mismatch("SPY", 0.013) is False
    assert m2a.dividend_class_mismatch("SPY", 0.0) is True


def test_holm_bonferroni_step_down_and_missing_pvalue():
    # Rank 1 rejects (0.01 <= 0.05/3), rank 2 fails (0.03 > 0.05/2), so rank 3 also cannot reject even with 0.04 <= 0.05
    res = m2a.holm_bonferroni({"H1": 0.01, "H2": 0.03, "H3": 0.04}, alpha=0.05)
    assert res["H1"]["rank"] == 1 and res["H1"]["reject_null"] is True
    assert res["H1"]["holm_adjusted_p"] == pytest.approx(0.03)
    assert res["H2"]["rank"] == 2 and res["H2"]["reject_null"] is False
    assert res["H2"]["holm_adjusted_p"] == pytest.approx(0.06)
    assert res["H3"]["rank"] == 3 and res["H3"]["reject_null"] is False
    assert res["H3"]["holm_adjusted_p"] == pytest.approx(0.06)  # step-down monotonicity

    # All three reject
    all_rej = m2a.holm_bonferroni({"H1": 0.005, "H2": 0.02, "H3": 0.04}, alpha=0.05)
    assert all(v["reject_null"] for v in all_rej.values())

    # Not-estimable (None) keeps m=3 intact (does NOT shrink family size to m=2)
    miss = m2a.holm_bonferroni({"H1": 0.02, "H2": 0.04, "H3": None}, alpha=0.05)
    assert miss["H1"]["holm_threshold"] == pytest.approx(0.05 / 3)
    assert miss["H1"]["reject_null"] is False  # 0.02 > 0.01667
    assert miss["H3"]["reject_null"] is False and miss["H3"]["p_value"] is None and miss["H3"]["holm_adjusted_p"] == 1.0


# ======================================================================================
# 2. Leg-level formulas, IV exclusions, and sample separation
# ======================================================================================
def test_compute_leg_metrics_formulas_and_sub_intrinsic_exclusion():
    sched = ms.weekly_schedule()
    w0 = sched[4]
    weeks = [r["week_wednesday"].isoformat() for r in sched]
    t_years = 30 / 365
    r, v60 = 0.05, 0.25
    # 4 legs: dividend call/put, zero-div call (EEP=0), and sub-intrinsic put (IV rejected, kept in EEP/delta_AE)
    p_call_e = fx.bsm_eval("call", 100.0, 95.0, t_years, r, 0.04, v60)["price"]
    p_put_e = fx.bsm_eval("put", 100.0, 105.0, t_years, r, 0.0, v60)["price"]
    p_zd_e = fx.bsm_eval("call", 100.0, 100.0, t_years, r, 0.0, 0.50)["price"]
    mid_call = fx.american_estimate("call", 100.0, 95.0, t_years, r, 0.04, 0.30, 500)["price"]
    mid_put = fx.american_estimate("put", 100.0, 105.0, t_years, r, 0.0, 0.30, 500)["price"]
    mid_zd = fx.bsm_eval("call", 100.0, 100.0, t_years, r, 0.0, 0.55)["price"]

    def make_row(ticker, cp, K, q, v60_, v120, mid, p_e, exdiv=False):
        return {
            "ticker": ticker, "sector": dd.GROUP_OF[ticker], "week_wednesday": w0["week_wednesday"].isoformat(),
            "date": w0["scheduled_date"].isoformat(), "option_type": cp,
            "expiry": (w0["scheduled_date"] + dt.timedelta(days=30)).isoformat(), "dte_days": 30, "spot": 100.0,
            "strike": K, "T_years": t_years, "rate_r": r, "div_yield_q": q, "vol_20d": v60_ * 0.9, "vol_60d": v60_,
            "vol_120d": v120, "bid": mid * 0.99, "ask": mid * 1.01, "mid": mid, "rel_spread": 0.02,
            "model_20d": p_e, "model_60d": p_e, "ex_dividend_in_window_flag": exdiv, "paired_date": True,
        }

    base = pd.DataFrame([
        make_row("KO", "call", 95.0, 0.04, v60, 0.18, mid_call, p_call_e, exdiv=True),
        make_row("KO", "put", 105.0, 0.0, v60, 0.18, mid_put, p_put_e, exdiv=False),
        make_row("AMD", "call", 100.0, 0.0, 0.50, 0.65, mid_zd, p_zd_e, exdiv=False),
        make_row("AMD", "put", 110.0, 0.0, 0.50, 0.65, 8.0,
                 fx.bsm_eval("put", 100.0, 110.0, t_years, r, 0.0, 0.50)["price"], exdiv=False),  # sub-intrinsic (K-S=10)
    ])
    legs, diag = m2a.compute_leg_metrics(m2a.prepare_base(base, weeks), fx.StubBatchBridge())
    assert list(legs.columns) == m2a.LEG_COLUMNS
    assert diag["american_bsm_vs_model_60d_max_abs_diff"] == pytest.approx(0.0, abs=1e-12)

    # Zero-dividend call has EEP == 0; put has EEP > 0
    assert legs.loc[2, "eep_60_usd"] == pytest.approx(0.0, abs=1e-12)
    assert legs.loc[1, "eep_60_usd"] > 0.0
    assert (legs["eep_60_usd"] >= 0.0).all()
    for _, row in legs.iterrows():
        assert row["eep_60_bps"] == pytest.approx(1e4 * row["eep_60_usd"] / row["spot"], abs=1e-12)
        assert row["delta_abs_err_bps"] == pytest.approx(row["abs_err_amer_bps"] - row["abs_err_euro_bps"], abs=1e-12)
        assert row["conv_absdiff_500_1000_bps"] == pytest.approx(
            abs(row["amer_60_N500"] - row["amer_60_N1000"]) * 1e4 / row["spot"], abs=1e-12)
        assert bool(row["convergence_warning"]) == (row["conv_absdiff_500_1000_bps"] > m2a.CONV_WARN_BPS)

    # Dividend-class mismatch on KO put (q=0 in dividend_staples_healthcare)
    assert bool(legs.loc[0, "dividend_class_mismatch"]) is False
    assert bool(legs.loc[1, "dividend_class_mismatch"]) is True
    assert legs.loc[1, "dividend_class"] == "dividend_staples_healthcare"  # never reassigned

    # IV recovery on valid legs
    assert legs.loc[0, "iv_amer"] == pytest.approx(0.30, abs=1e-6)
    assert legs.loc[0, "vrp_amer_volpts"] == pytest.approx(5.0, abs=1e-4)
    assert legs.loc[0, "vrp_amer_rel_pct"] == pytest.approx(20.0, abs=1e-3)
    assert legs.loc[1, "euro_iv_bias_volpts"] >= -1e-4
    assert math.isfinite(legs.loc[0, "eep_at_iv_amer_bps"])

    # Sub-intrinsic leg excluded from IV samples, kept in ΔAE/EEP ("all" sample)
    sub = legs.loc[3]
    assert sub["iv_amer_reason"] == "SUB_INTRINSIC" and math.isnan(sub["iv_amer"])
    assert bool(sub["iv_amer_sample"]) is False and bool(sub["iv_common_sample"]) is False
    assert math.isfinite(sub["eep_60_bps"]) and math.isfinite(sub["delta_abs_err_bps"])

    # IV exclusion table covers all 16 tickers + cohort + grand TOTAL, all 13 codes even when 0
    excl = m2a.iv_exclusion_table(legs, dd.ALL_TICKERS)
    assert set(excl["reason_code"]) == set(pb.IV_REASON_CODES)
    assert set(dd.ALL_TICKERS) <= set(excl["ticker"])
    assert "COHORT_TOTAL" in set(excl["ticker"]) and "TOTAL" in set(excl["ticker"])
    mstr_rows = excl[excl["ticker"] == "MSTR"]
    assert len(mstr_rows) == 2 * 2 * len(pb.IV_REASON_CODES) and (mstr_rows["n_legs"] == 0).all()
    amd_sub = excl[(excl["ticker"] == "AMD") & (excl["option_type"] == "put") & (excl["method"] == "amer")
                   & (excl["reason_code"] == "SUB_INTRINSIC")]
    assert int(amd_sub["n_legs"].iloc[0]) == 1


# ======================================================================================
# 3. Equal-stock vs pooled weights, H3 step, gap_share, and bootstrap determinism
# ======================================================================================
def _synthetic_legs_df(rows_spec: List[Dict]) -> pd.DataFrame:
    """Build a minimal valid ``m2a_leg_results``-shaped DataFrame for fast unit testing of aggregation/bootstrap."""
    sched = ms.weekly_schedule()
    out = []
    for r in rows_spec:
        wi = r["week_index"]
        t = r["ticker"]
        val = float(r.get("delta_abs_err_bps", -1.0))
        vrp = float(r.get("vrp_amer_volpts", 4.0))
        vrp_rel = float(r.get("vrp_amer_rel_pct", 15.0))
        mid_minus_e = float(r.get("mid_minus_euro_bps", 20.0))
        rec = {c: 0.0 for c in m2a.LEG_COLUMNS}
        rec.update({
            "ticker": t, "cohort": dd.COHORT_OF[t] if t != "SPY" else "SPY", "sector": dd.GROUP_OF[t],
            "dividend_class": m2a.DIVIDEND_CLASS_OF[t], "week_wednesday": sched[wi]["week_wednesday"].isoformat(),
            "date": sched[wi]["scheduled_date"].isoformat(), "week_index": wi, "option_type": r["option_type"],
            "expiry": "2024-05-01", "dte_days": 30, "paired_date": True,
            "ex_dividend_in_window_flag": bool(r.get("exdiv", False)), "spot": 100.0, "strike": 100.0,
            "T_years": 30 / 365, "rate_r": 0.05, "div_yield_q": 0.02, "vol_20d": 0.2, "vol_60d": 0.2,
            "vol_120d": float(r.get("vol_120d", 0.3)), "vol_bucket": r["vol_bucket"],
            "eep_60_usd": 0.02, "eep_60_bps": float(r.get("eep_60_bps", 2.0)), "eep_floor_binding": False,
            "abs_err_euro_bps": 25.0, "abs_err_amer_bps": 25.0 + val, "delta_abs_err_bps": val,
            "signed_err_euro_bps": -mid_minus_e, "signed_err_amer_bps": -mid_minus_e + 2.0,
            "conv_absdiff_500_1000_bps": 0.01, "convergence_warning": False,
            "iv_euro": 0.24, "iv_euro_reason": "OK", "iv_euro_iterations": 8,
            "iv_amer": 0.24, "iv_amer_reason": "OK", "iv_amer_iterations": 8, "iv_amer_sigma_lo": 1e-4,
            "vrp_amer_volpts": vrp, "vrp_amer_rel_pct": vrp_rel, "vrp_euro_volpts": vrp, "vrp_euro_rel_pct": vrp_rel,
            "euro_iv_bias_volpts": 0.0, "iv_amer_sample": True, "iv_common_sample": True,
            "eep_at_iv_amer_usd": 0.02, "eep_at_iv_amer_bps": 2.0, "dividend_class_mismatch": False,
        })
        out.append(rec)
    return pd.DataFrame(out, columns=m2a.LEG_COLUMNS)


def test_equal_stock_vs_pooled_and_ticker_week_averaging():
    weeks = [r["week_wednesday"].isoformat() for r in ms.weekly_schedule()]
    # KO has 1 week (call=-2, put=-4 -> week mean = -3); JNJ has 5 weeks each with both legs = -9
    rows = [
        {"ticker": "KO", "week_index": 0, "option_type": "call", "vol_bucket": "below_20pct", "delta_abs_err_bps": -2.0},
        {"ticker": "KO", "week_index": 0, "option_type": "put", "vol_bucket": "below_20pct", "delta_abs_err_bps": -4.0},
    ]
    for w in range(1, 6):
        for cp in ("call", "put"):
            rows.append({"ticker": "JNJ", "week_index": w, "option_type": "call" if cp == "call" else "put",
                         "vol_bucket": "below_20pct", "delta_abs_err_bps": -9.0})
    grid = m2a.build_grid(_synthetic_legs_df(rows), dd.ALL_TICKERS, weeks, resamples=200)
    cell = m2a.analyse_cell(grid, "delta_abs_err_bps", grid.cohort_mask("original_9"), blocks=(6,))
    # Equal-stock: mean(-3, -9) = -6.0; Pooled: (-3 + 5 * -9) / 6 = -8.0
    assert cell["inference"]["equal_stock"][6]["estimate"] == pytest.approx(-6.0)
    assert cell["inference"]["pooled"][6]["estimate"] == pytest.approx(-8.0)
    assert cell["n_stocks"] == 2 and cell["n_ticker_weeks"] == 6 and cell["n_legs"] == 12
    assert "sparse_stocks(<3)" in cell["flags"] and "min_ticker_weeks_below_5" in cell["flags"]
    assert "concentrated_single_ticker(>50pct)" in cell["flags"]


def test_h3_not_estimable_with_one_stock_and_estimable_with_two():
    weeks = [r["week_wednesday"].isoformat() for r in ms.weekly_schedule()]
    # Only 1 stock (AMD) has both 40-60% and >=60% -> H3 must be not_estimable
    rows1 = [
        {"ticker": "AMD", "week_index": w, "option_type": "call", "vol_bucket": "40_to_60pct", "vrp_amer_rel_pct": 10.0}
        for w in range(5)
    ] + [
        {"ticker": "AMD", "week_index": w, "option_type": "call", "vol_bucket": "at_least_60pct", "vrp_amer_rel_pct": 30.0}
        for w in range(5, 10)
    ]
    g1 = m2a.build_grid(_synthetic_legs_df(rows1), dd.ALL_TICKERS, weeks, resamples=200)
    h3_1 = m2a.h3_step(g1, blocks=(6,))
    assert h3_1["status"] == "not_estimable" and h3_1["estimate"] is None and "not_estimable" in h3_1["flags"]

    # Add a 2nd qualifying stock (TSLA: 40-60%=20, >=60%=50 -> step +30; AMD step +20 -> equal-stock mean +25)
    rows2 = rows1 + [
        {"ticker": "TSLA", "week_index": w, "option_type": "call", "vol_bucket": "40_to_60pct", "vrp_amer_rel_pct": 20.0}
        for w in range(10, 15)
    ] + [
        {"ticker": "TSLA", "week_index": w, "option_type": "call", "vol_bucket": "at_least_60pct", "vrp_amer_rel_pct": 50.0}
        for w in range(15, 20)
    ]
    g2 = m2a.build_grid(_synthetic_legs_df(rows2), dd.ALL_TICKERS, weeks, resamples=300)
    h3_2 = m2a.h3_step(g2, blocks=m2a.SENSITIVITY_BLOCKS)
    assert h3_2["status"] == "estimable" and h3_2["n_stocks"] == 2
    assert h3_2["estimate"] == pytest.approx(25.0)
    assert h3_2["n_legs"] == 20 and len(h3_2["sensitivity"]) == 5


def test_gap_share_flags_unstable_when_denominator_ci_spans_zero():
    weeks = [r["week_wednesday"].isoformat() for r in ms.weekly_schedule()]
    rows = []
    for w in range(20):
        # Alternating +10 and -10 -> mean near 0, CI spans 0
        rows.append({"ticker": "SPY", "week_index": w, "option_type": "call", "vol_bucket": "below_20pct",
                     "eep_60_bps": 2.0, "mid_minus_euro_bps": 10.0 if w % 2 == 0 else -10.0})
    g = m2a.build_grid(_synthetic_legs_df(rows), dd.ALL_TICKERS, weeks, resamples=300)
    cells = m2a.cell_summary(g)
    gs = {x["cohort"]: x for x in m2a.gap_share(cells)}
    assert gs["SPY"]["unstable_ratio"] is True


# ======================================================================================
# 4. Mandatory §3.8 regression checks & fail-loud guards
# ======================================================================================
def _build_synthetic_cached_env(tmp_path: Path):
    """Build a tiny 3-week synthetic cache + matching M1A/M1B/M1C/M1D baselines for fast regression testing."""
    names = ["KO", "NVDA", "AMD", "MSTR", "SPY"]
    inputs = m1dfx.load_offline_inputs(names)
    # Remove MSTR options so it behaves like real cache (no_data)
    inputs.tickers["MSTR"].options = None
    data_dir = tmp_path / "data" / "raw"
    m1dfx.write_cache(data_dir, inputs)

    # M1A cached SPY bars + baseline outputs/m1
    mkt = ac.load_offline_fixture()
    m1a_dir = tmp_path / "outputs" / "m1"
    vs.run_study(mkt, m1a_dir)
    raw_bars = [{"t": r.timestamp_utc, "o": r.open, "h": r.high, "l": r.low, "c": r.close, "v": r.volume}
                for r in mkt.bars.itertuples(index=False)]
    (data_dir / m2a.SPY_BARS_NAME).write_text(json.dumps({"bars": raw_bars}), encoding="utf-8")

    # 3-week schedule (2024-03-06, 2024-06-12, 2025-06-04)
    wanted = (dt.date(2024, 3, 6), dt.date(2024, 6, 12), dt.date(2025, 6, 4))
    sched = [r for r in ms.weekly_schedule() if r["scheduled_date"] in wanted]
    sched_dates = [r["scheduled_date"] for r in sched]
    loaded = dd.load_inputs(data_dir, names, sched_dates, None)

    # Generate exact M1B / M1C / M1D baselines using the same StubBatchBridge European prices
    bridge = fx.StubBatchBridge()
    runs, _ = m2a.regenerate_m1d(loaded, names, bridge, "m1d_cache", sched)
    m1b_csv = tmp_path / "outputs" / "m1b" / "spy_m1b_contract_results.csv"
    m1c_csv = tmp_path / "outputs" / "m1c" / "m1c_contract_results.csv"
    m1d_csv = tmp_path / "outputs" / "m1d" / "m1d_contract_results.csv"
    for p in (m1b_csv, m1c_csv, m1d_csv):
        p.parent.mkdir(parents=True, exist_ok=True)
    runs["SPY"].results.to_csv(m1b_csv, index=False)
    pd.concat([runs[t].results for t in ("KO", "NVDA", "SPY")], ignore_index=True).to_csv(m1c_csv, index=False)
    m2a.results_frame(runs, names).to_csv(m1d_csv, index=False)
    return {"names": names, "loaded": loaded, "sched": sched, "data_dir": data_dir,
            "m1a_dir": m1a_dir, "m1b_csv": m1b_csv, "m1c_csv": m1c_csv, "m1d_csv": m1d_csv}


def test_cached_regressions_pass_and_abort_before_writing_estimates_on_drift(tmp_path):
    env = _build_synthetic_cached_env(tmp_path)
    out_ok = tmp_path / "out_ok"
    res = m2a.run_cached(
        env["loaded"], fx.StubBatchBridge(), "m1d_cache", env["names"], env["data_dir"],
        env["m1a_dir"], env["m1b_csv"], env["m1c_csv"], env["m1d_csv"], out_ok,
        resamples=100, schedule=env["sched"],
    )
    rep = json.loads((out_ok / "m2a_regression_report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "passed"
    for k in ("M1A", "M1B", "M1C", "M1D", "CLI_legacy"):
        assert rep["checks"][k]["status"] == "match", (k, rep["checks"][k])
    assert rep["checks"]["M1A"]["max_abs_diff"] == 0.0
    assert rep["checks"]["M1B"]["max_abs_diff"] == 0.0
    assert rep["checks"]["M1C"]["max_abs_diff"] == 0.0
    assert rep["checks"]["M1D"]["max_abs_diff"] == 0.0
    assert len(res.legs) > 0

    # Drift each baseline (M1A, M1B, M1C, M1D) in turn -> must raise RegressionError BEFORE writing estimates
    for which, path, col in (
        ("M1A", env["m1a_dir"] / "spy_vol_forecasts.csv", "sigma_hat_20d"),
        ("M1B", env["m1b_csv"], "model_60d"),
        ("M1C", env["m1c_csv"], "model_60d"),
        ("M1D", env["m1d_csv"], "model_60d"),
    ):
        orig = path.read_text(encoding="utf-8")
        try:
            df = pd.read_csv(path)
            idx = df[col].first_valid_index()
            df.loc[idx, col] = float(df.loc[idx, col]) + 1e-6
            df.to_csv(path, index=False)
            out_bad = tmp_path / f"out_bad_{which}"
            with pytest.raises(m2a.RegressionError, match=which):
                m2a.run_cached(
                    env["loaded"], fx.StubBatchBridge(), "m1d_cache", env["names"], env["data_dir"],
                    env["m1a_dir"], env["m1b_csv"], env["m1c_csv"], env["m1d_csv"], out_bad,
                    resamples=50, schedule=env["sched"],
                )
            bad_rep = json.loads((out_bad / "m2a_regression_report.json").read_text(encoding="utf-8"))
            assert bad_rep["status"] == "failed" and bad_rep["checks"][which]["status"] == "FAILED"
            assert not (out_bad / "m2a_leg_results.csv").exists()
            assert not (out_bad / "summary_metrics.json").exists()
        finally:
            path.write_text(orig, encoding="utf-8")


def test_cli_refuses_skip_regressions_with_use_cache_and_fails_on_missing_cache(tmp_path):
    with pytest.raises(SystemExit) as ei:
        m2a.main(["--use-cache", "--skip-regressions", "--output-dir", str(tmp_path)])
    assert ei.value.code == 2

    # Missing cached inputs fail loudly (zero network calls)
    with pytest.raises(m2a.DataError):
        m2a.main(["--use-cache", "--data-dir", str(tmp_path / "empty_cache"),
                  "--pricer-bin", str(Path(__file__).resolve().parent / "stub_pricer.py"),
                  "--output-dir", str(tmp_path / "out")])


# ======================================================================================
# 5. End-to-end offline fixture artifacts, subset CLI, and bitwise determinism
# ======================================================================================
def test_offline_fixture_writes_all_spec_artifacts_and_disclosures(offline_run):
    out_dir, s = offline_run
    expected_files = [
        "m2a_leg_results.csv", "m2a_cell_summary.csv", "m2a_primary_tests.csv", "m2a_block_sensitivity.csv",
        "m2a_iv_exclusions.csv", "m2a_ticker_summary.csv", "m2a_convergence.csv", "m2a_regression_report.json",
        "summary_metrics.json", "m2a_eep_by_dividend_class.png", "m2a_vrp_by_bucket.png",
        "m2a_abs_err_euro_vs_amer.png",
    ]
    for name in expected_files:
        p = out_dir / name
        assert p.is_file() and p.stat().st_size > 0, name

    assert s["source"] == "offline_fixture"
    assert s["vrp_label"] == "IV - RV60 spread (VRP proxy)"
    assert s["exploratory"] is False
    assert "MSTR" in s["counts"]["tickers_with_no_data"]
    assert s["dividend_class_mismatch"]["tickers"] == ["ABBV", "PLTR"]
    assert s["dividend_class_mismatch"]["n_legs"] > 0
    assert any("Continuous-q" in lim for lim in s["limitations"])
    assert any("backward-looking" in lim for lim in s["limitations"])

    legs = pd.read_csv(out_dir / "m2a_leg_results.csv")
    assert list(legs.columns) == m2a.LEG_COLUMNS
    assert len(legs) == 264 and (legs["eep_60_usd"] >= 0.0).all()

    cells = pd.read_csv(out_dir / "m2a_cell_summary.csv")
    assert (cells["exploratory"] == False).all()  # noqa: E712
    assert set(cells["ex_div_split"]) == {"all", "ex_div_in_window", "no_ex_div_in_window"}
    assert set(cells["dividend_class"]) == {"all", *m2a.DIVIDEND_CLASSES}

    prim = pd.read_csv(out_dir / "m2a_primary_tests.csv")
    assert list(prim["hypothesis"]) == ["H1", "H2", "H3"]
    assert (prim["family_size"] == 3).all() and (prim["exploratory"] == False).all()  # noqa: E712

    sens = pd.read_csv(out_dir / "m2a_block_sensitivity.csv")
    assert set(sens["block_L"]) == {2, 4, 6, 8, 12}
    assert {"H1", "H2", "H3", "eep_60_bps_combined_15_call", "eep_60_bps_combined_15_put"} <= set(sens["estimand"])

    tsum = pd.read_csv(out_dir / "m2a_ticker_summary.csv")
    assert len(tsum) == 32  # 16 tickers x 2 option types
    assert (tsum[tsum["ticker"] == "MSTR"]["status"] == "no_data").all()

    conv = pd.read_csv(out_dir / "m2a_convergence.csv")
    assert set(conv[conv["row_type"] == "reference_vector"]["id"]) == {f"V{i}" for i in range(1, 8)}
    assert set(conv[conv["row_type"] == "study_legs"]["steps"]) == {100, 200, 500, 1000}


def test_offline_fixture_subset_and_bitwise_reproducibility(tmp_path):
    """Subsetting ``--tickers`` works cleanly and two identical runs produce byte-identical CSVs & JSON."""
    d1, d2 = tmp_path / "run1", tmp_path / "run2"
    base = fx.build_fixture_legs()
    sub = base[base["ticker"].isin(["KO", "SPY"])].head(8).reset_index(drop=True)
    for d in (d1, d2):
        out = m2a.run_analysis(sub, fx.StubBatchBridge(), "offline_fixture", ["KO", "MSTR", "SPY"], resamples=100)
        m2a.write_outputs(out, d)
    for name in ("m2a_leg_results.csv", "m2a_cell_summary.csv", "m2a_primary_tests.csv",
                 "m2a_block_sensitivity.csv", "m2a_iv_exclusions.csv", "m2a_ticker_summary.csv",
                 "m2a_convergence.csv", "summary_metrics.json"):
        assert (d1 / name).read_bytes() == (d2 / name).read_bytes(), name

    # CLI --tickers subset with MSTR (no_data)
    d3 = tmp_path / "cli_sub"
    assert m2a.main(["--offline-fixture", "--skip-regressions", "--tickers", "MSTR,SPY",
                     "--bootstrap-resamples", "50", "--output-dir", str(d3)]) == 0
    assert (d3 / "m2a_eep_by_dividend_class.png").is_file()
