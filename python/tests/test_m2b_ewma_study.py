"""Tests for M2B causal EWMA volatility study (all 9 invariants from docs/m2b_spec.md §6.2)."""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helpers import InProcessBridge, synthetic_series
from qtlab_research import m1b_quotes_study as ms
from qtlab_research import m1c_stocks_study as st
from qtlab_research import m1d_data as dd
from qtlab_research import m1d_extreme_vol_study as m1d
from qtlab_research import m2b_ewma_study as m2b
from qtlab_research import m2b_fixture as fx
from qtlab_research import volatility_study as vs
from qtlab_research.pricer_bridge import PricerBridge, find_pricer_binary

D = dt.date


# --------------------------------------------------------------------------------------
# 1. Hand-computed EWMA accuracy & constant-series 0.0
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [3, 5, 10])
@pytest.mark.parametrize("lam", [0.88, 0.90, 0.94, 0.97, 0.98])
def test_hand_computed_ewma_matches_closed_form_and_fsum(n: int, lam: float):
    # Prepend a sentinel NaN/huge value at index 0 to confirm returns[start_idx] is never touched
    rets = [999.0] + [0.01 * ((-1) ** i) * (i + 1) * 0.35 for i in range(n)]
    start_idx = 0
    end_idx = n
    v_rec = m2b.ewma_variance_zero_mean(rets, start_idx, end_idx, lam)
    # Explicit closed form: ((1 - lam) / (1 - lam^N)) * sum_{s=0}^{N-1} lam^s r_{m-s}^2
    num = math.fsum((lam ** s) * (rets[end_idx - s] ** 2) for s in range(n))
    v_cf = ((1.0 - lam) / (1.0 - lam ** n)) * num
    w = m2b.ewma_weights(lam, n)
    v_fsum = math.fsum(ws * (rets[end_idx - s] ** 2) for s, ws in enumerate(w))
    assert math.isclose(v_rec, v_cf, rel_tol=1e-15, abs_tol=1e-18)
    assert math.isclose(v_rec, v_fsum, rel_tol=1e-15, abs_tol=1e-18)


def test_ewma_constant_close_series_is_exact_zero():
    dates, _ = synthetic_series(n_days=200, seed=1)
    closes = [123.45] * len(dates)
    rets = vs.log_returns(closes)
    idx = st.SessionIndex(dates)
    v0 = m2b.ewma_variance_zero_mean(rets, 0, len(dates) - 1, 0.94)
    vd = m2b.ewma_variance_demeaned(rets, 0, len(dates) - 1, 0.94)
    assert v0 == 0.0
    assert vd == 0.0
    bundle = m2b.ewma_vol_bundle(dates, rets, len(dates) - 1, idx, lam_pre=0.92, min_n=120)
    assert bundle["ok"] is True
    for k in m2b.EWMA_VOL_KEYS:
        assert bundle[k] == 0.0
        assert math.isfinite(bundle[k])


def test_ewma_hand_computed_n3_exact():
    # r1=0.01, r2=-0.02, r3=0.03, lam=0.94
    rets = [float("nan"), 0.01, -0.02, 0.03]
    lam = 0.94
    expected = (0.03 ** 2 + lam * (-0.02) ** 2 + lam ** 2 * 0.01 ** 2) / (1.0 + lam + lam ** 2)
    got = m2b.ewma_variance_zero_mean(rets, 0, 3, lam)
    assert math.isclose(got, expected, rel_tol=1e-15, abs_tol=0.0)


# --------------------------------------------------------------------------------------
# 2. Weight normalization, horizon identities, and demeaned shift invariance
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("lam", m2b.LAMBDA_TUNE_GRID)
@pytest.mark.parametrize("n", [2, 60, 120, 500])
def test_weights_normalization_and_demeaned_denominator(lam: float, n: int):
    w = m2b.ewma_weights(lam, n)
    assert len(w) == n
    assert all(ws > 0.0 and math.isfinite(ws) for ws in w)
    assert abs(math.fsum(w) - 1.0) <= 1e-14
    sum_w2 = math.fsum(ws * ws for ws in w)
    denom_direct = 1.0 - sum_w2
    denom_cf = m2b.ewma_demeaned_denom(lam, n)
    assert denom_direct > 0.0
    assert denom_cf > 0.0
    assert math.isclose(denom_direct, denom_cf, rel_tol=1e-14, abs_tol=1e-15)
    # Closed-form identity from spec §2.5
    denom_spec = (2.0 * lam) / (1.0 + lam) - (2.0 * (1.0 - lam) * (lam ** n)) / ((1.0 + lam) * (1.0 - lam ** n))
    assert math.isclose(denom_cf, denom_spec, rel_tol=1e-14, abs_tol=1e-15)


def test_demeaned_shift_invariance_and_reliability_formula():
    rets = [float("nan")] + [0.005 * math.sin(1.3 * i) + 0.002 * math.cos(0.7 * i) for i in range(1, 150)]
    shift = 0.07
    rets_shifted = [rets[0]] + [r + shift for r in rets[1:]]
    v_base = m2b.ewma_variance_demeaned(rets, 0, len(rets) - 1, 0.94)
    v_shift = m2b.ewma_variance_demeaned(rets_shifted, 0, len(rets_shifted) - 1, 0.94)
    assert math.isclose(v_base, v_shift, rel_tol=1e-12, abs_tol=1e-15)
    # Direct reliability-weighted formula agreement
    n = len(rets) - 1
    w = m2b.ewma_weights(0.94, n)
    rlag = [rets[-1 - s] for s in range(n)]
    rbar = math.fsum(ws * rs for ws, rs in zip(w, rlag))
    ref = math.fsum(ws * (rs - rbar) ** 2 for ws, rs in zip(w, rlag)) / (1.0 - math.fsum(ws * ws for ws in w))
    assert math.isclose(v_base, ref, rel_tol=1e-14, abs_tol=1e-18)
    # Constant shifted return has exact 0.0 demeaned variance (and positive zero-mean variance)
    const_r = [float("nan")] + [0.02] * 80
    assert m2b.ewma_variance_demeaned(const_r, 0, 80, 0.94) == 0.0
    assert m2b.ewma_variance_zero_mean(const_r, 0, 80, 0.94) > 0.0


def test_horizon_table_analytical_values():
    h90 = m2b.ewma_effective_horizon(0.90)
    h94 = m2b.ewma_effective_horizon(0.94)
    h97 = m2b.ewma_effective_horizon(0.97)
    assert math.isclose(h90["half_life_sessions"], 6.578813, rel_tol=1e-6)
    assert math.isclose(h90["com_inf_sessions"], 9.0, rel_tol=1e-12)
    assert math.isclose(h94["half_life_sessions"], 11.202306, rel_tol=1e-6)
    assert math.isclose(h94["com_inf_sessions"], 15.6666666667, rel_tol=1e-9)
    assert math.isclose(h97["half_life_sessions"], 22.756573, rel_tol=1e-6)
    assert math.isclose(h97["com_inf_sessions"], 32.3333333333, rel_tol=1e-9)


# --------------------------------------------------------------------------------------
# 3. NYSE gap truncation causal restart & minimum-history exclusions
# --------------------------------------------------------------------------------------
def test_nyse_gap_truncates_span_and_never_uses_multiday_return():
    dates, closes = synthetic_series(n_days=260, seed=11)
    idx = st.SessionIndex(dates)
    gap_pos = 150
    # Drop one expected session at gap_pos and inject an enormous jump on the post-gap bar
    d_gap = dates[:gap_pos] + dates[gap_pos + 1:]
    c_gap = closes[:gap_pos] + [closes[gap_pos + 1] * 50.0] + [c * 50.0 for c in closes[gap_pos + 2:]]
    r_gap = vs.log_returns(c_gap)
    m = len(d_gap) - 1
    a = m2b.contiguous_span_start(d_gap, m, idx)
    assert a == gap_pos
    assert d_gap[a] == dates[gap_pos + 1]
    assert m - a == len(d_gap) - 1 - gap_pos  # 108 contiguous returns (>= 60, < 120)

    # Track 2 requires N >= 120 -> cleanly excluded!
    b_t2 = m2b.ewma_vol_bundle(d_gap, r_gap, m, idx, lam_pre=0.94, min_n=120)
    assert b_t2["ok"] is False
    assert "n=" in b_t2["reason"] and "<120" in b_t2["reason"]

    # Track 1 allows N >= 60 -> succeeds and is bitwise invariant to a 64x jump at index a (and never reads r_a!)
    c_gap_pow2 = closes[:gap_pos] + [c * 64.0 for c in closes[gap_pos + 1:]]
    r_gap_pow2 = vs.log_returns(c_gap_pow2)
    c_gap_clean = closes[:gap_pos] + closes[gap_pos + 1:]
    r_gap_clean = vs.log_returns(c_gap_clean)
    # Also poison r_gap_pow2[gap_pos] to NaN to prove the multi-day gap return is never read
    r_gap_pow2[gap_pos] = float("nan")
    b1_jump = m2b.ewma_vol_bundle(d_gap, r_gap_pow2, m, idx, lam_pre=0.94, min_n=60)
    b1_clean = m2b.ewma_vol_bundle(d_gap, r_gap_clean, m, idx, lam_pre=0.94, min_n=60)
    assert b1_jump["ok"] is True and b1_clean["ok"] is True
    assert b1_jump["span_start_date"] == dates[gap_pos + 1].isoformat()
    for k in m2b.EWMA_VOL_KEYS:
        assert b1_jump[k] == b1_clean[k]


def test_nyse_gap_inside_track1_excludes_month():
    dates, closes = synthetic_series(n_days=1200, seed=19)
    # Remove one session inside 2023-03 -> month-end 2023-03-31 must be ineligible
    drop_date = D(2023, 3, 15)
    keep = [(d, c) for d, c in zip(dates, closes) if d != drop_date]
    d2, c2 = [x[0] for x in keep], [x[1] for x in keep]
    df = m2b.compute_track1_ticker_table("TEST", "original_9", d2, c2, 0.94, "synthetic")
    row = df[df["month"] == "2023-03"].iloc[0]
    assert bool(row["eligible"]) is False
    assert "missing_expected_trailing_session" in row["exclusion_reason"] or "ewma" in row["exclusion_reason"]


# --------------------------------------------------------------------------------------
# 4. Bitwise future non-leakage on Track 1 (> t_k) and Track 2 (>= d)
# --------------------------------------------------------------------------------------
def test_track1_bitwise_future_non_leakage():
    dates, closes = synthetic_series(n_days=1200, seed=23)
    base = m2b.compute_track1_ticker_table("SPY", "reference", dates, closes, 0.94, "synthetic")
    cutoff = D(2024, 6, 28)
    pert_closes = [c * 17.5 if d > cutoff else c for d, c in zip(dates, closes)]
    pert = m2b.compute_track1_ticker_table("SPY", "reference", dates, pert_closes, 0.94, "synthetic")
    cols = ["sigma_hat_20d", "sigma_hat_60d"] + [f"sigma_hat_{k}" for k in m2b.EWMA_VOL_KEYS]
    sub_b = base[base["forecast_date"] <= cutoff.isoformat()].reset_index(drop=True)
    sub_p = pert[pert["forecast_date"] <= cutoff.isoformat()].reset_index(drop=True)
    assert len(sub_b) > 20
    for col in cols:
        assert np.array_equal(sub_b[col].to_numpy(float), sub_p[col].to_numpy(float))


def test_track2_bitwise_future_non_leakage():
    inputs, _ = fx.load_offline_inputs(["AMD", "SPY"])
    sched = [r for r in ms.weekly_schedule() if r["scheduled_date"] is not None][:20]
    cutoff = sched[10]["scheduled_date"]
    bridge = InProcessBridge()

    inputs_pert = copy.deepcopy(inputs)
    ti = inputs_pert.tickers["AMD"]
    ti.adj_bars = ti.adj_bars.copy()
    mask = ti.adj_bars["session_date"] >= cutoff
    ti.adj_bars.loc[mask, "close"] = ti.adj_bars.loc[mask, "close"] * 12.345

    r_base = m2b.run_ticker_m2b(inputs.tickers["AMD"], inputs.treasury, bridge, "offline_fixture", 0.94, sched).results
    r_pert = m2b.run_ticker_m2b(ti, inputs_pert.treasury, bridge, "offline_fixture", 0.94, sched).results
    cut_str = cutoff.isoformat()
    sb = r_base[r_base["date"] <= cut_str].reset_index(drop=True)
    sp = r_pert[r_pert["date"] <= cut_str].reset_index(drop=True)
    assert len(sb) >= 10
    for k in m2b.VOL_KEYS:
        assert np.array_equal(sb[f"vol_{k}"].to_numpy(float), sp[f"vol_{k}"].to_numpy(float))
        assert np.array_equal(sb[f"model_{k}"].to_numpy(float), sp[f"model_{k}"].to_numpy(float))


# --------------------------------------------------------------------------------------
# 5. Pre-2024 lambda_pre non-leakage & deterministic tie-break
# --------------------------------------------------------------------------------------
def test_lambda_pre_zero_2024_non_leakage():
    inputs, spy_t1 = fx.load_offline_inputs(["AMD", "TSLA", "MSTR", "SPY"])
    assert spy_t1 is not None
    # SPY calibration
    s_dates = list(spy_t1.bars["session_date"])
    s_closes = [float(c) for c in spy_t1.bars["close"]]
    s_pert = [c * 99.0 if d >= D(2024, 1, 1) else c for d, c in zip(s_dates, s_closes)]
    lam_s1, meta_s1, _ = m2b.calibrate_lambda_pre_single(s_dates, s_closes, ticker="SPY", source="offline_fixture")
    lam_s2, meta_s2, _ = m2b.calibrate_lambda_pre_single(s_dates, s_pert, ticker="SPY", source="offline_fixture")
    assert lam_s1 == lam_s2 and lam_s1 in m2b.LAMBDA_TUNE_GRID
    assert meta_s1["n_months"] == 23
    assert meta_s1["max_target_end_date"] <= "2023-12-31"
    assert meta_s1["mae_by_lambda_eq_wt"] == meta_s2["mae_by_lambda_eq_wt"]

    # Equity cohort calibration (incl. MSTR)
    eq_base = {}
    eq_pert = {}
    for t in ("AMD", "TSLA", "MSTR"):
        adj = inputs.tickers[t].adj_bars.sort_values("session_date")
        ds = list(adj["session_date"])
        cs = [float(c) for c in adj["close"]]
        cp = [c * (0.05 if i % 2 else 40.0) if d >= D(2024, 1, 1) else c for i, (d, c) in enumerate(zip(ds, cs))]
        eq_base[t] = (ds, cs, st.SessionIndex(ds))
        eq_pert[t] = (ds, cp, st.SessionIndex(ds))
    lam_e1, meta_e1, _ = m2b.calibrate_lambda_pre(eq_base, scope="combined_15", source="offline_fixture")
    lam_e2, meta_e2, _ = m2b.calibrate_lambda_pre(eq_pert, scope="combined_15", source="offline_fixture")
    assert lam_e1 == lam_e2 and lam_e1 in m2b.LAMBDA_TUNE_GRID
    assert meta_e1["n_months"] == 23
    assert meta_e1["max_target_end_date"] <= "2023-12-31"
    assert meta_e1["calibration_tickers"] == ["AMD", "TSLA", "MSTR"]
    assert meta_e1["mae_by_lambda_eq_wt"] == meta_e2["mae_by_lambda_eq_wt"]


def test_lambda_tie_break_deterministic():
    # Equal within 1e-12: prefer smallest |lam - 0.94|
    chosen, info = m2b.select_lambda_with_tiebreak({0.88: 2.0, 0.92: 2.0 + 5e-13, 0.97: 2.0 + 4e-13})
    assert chosen == 0.92 and info["tie_broken"] is True
    # Equidistant from 0.94 (0.92 and 0.96): prefer smaller lam -> 0.92
    chosen2, info2 = m2b.select_lambda_with_tiebreak({0.92: 1.5, 0.96: 1.5})
    assert chosen2 == 0.92 and info2["tie_broken"] is True
    # Outside 1e-12 tolerance: strictly pick min MAE
    chosen3, info3 = m2b.select_lambda_with_tiebreak({0.94: 1.5 + 2e-12, 0.98: 1.5})
    assert chosen3 == 0.98 and info3["tie_broken"] is False


# --------------------------------------------------------------------------------------
# 6. Zero-NaN JSON & subset / bootstrap_resamples=1 null-safe charts (offline fixture)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "tickers_arg,boot_n",
    [
        ("MSTR,MARA,SPY", 50),
        ("SPY", 50),
        ("AMD,TSLA,COIN,PLTR,MSTR,MARA", 50),
        ("AMD,TSLA,SPY", 1),
    ],
)
def test_cli_subsets_zero_nan_json_and_null_safe_charts(tmp_path: Path, monkeypatch, tickers_arg: str, boot_n: int):
    # Use InProcessBridge for fast multi-subset CLI/chart/JSON verification; real C++ CLI is enforced separately below
    monkeypatch.setattr(m2b, "PricerBridge", lambda *_a, **_kw: InProcessBridge())
    out_dir = tmp_path / f"out_{tickers_arg.replace(',', '_')}_{boot_n}"
    rc = m2b.main([
        "--offline-fixture",
        "--tickers", tickers_arg,
        "--output-dir", str(out_dir),
        "--bootstrap-resamples", str(boot_n),
    ])
    assert rc == 0
    expected_csvs = [
        "m2b_track1_spy_forecasts.csv",
        "m2b_track1_equities_forecasts.csv",
        "m2b_track1_summary.csv",
        "m2b_track1_lambda_calibration.csv",
        "m2b_contract_results.csv",
        "m2b_schedule_log.csv",
        "m2b_coverage_table.csv",
        "m2b_ticker_summary.csv",
        "m2b_cohort_summary.csv",
        "m2b_regime_cooldown_summary.csv",
        "m2b_bucket_summary.csv",
        "m2b_lambda_grid_summary.csv",
        "m2b_leave_one_out.csv",
    ]
    for fn in expected_csvs:
        assert (out_dir / fn).is_file(), f"missing {fn}"
    for fn in (
        "m2b_track1_vol_comparison.png",
        "m2b_track2_primary_and_cooldown.png",
        "m2b_track2_buckets_and_lambda.png",
        "m2b_leave_one_out.png",
    ):
        assert (out_dir / fn).is_file() and (out_dir / fn).stat().st_size > 1000
    raw_json = (out_dir / "summary_metrics.json").read_text(encoding="utf-8")
    # Reject NaN / Infinity tokens strictly
    parsed = json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"bad JSON constant {c}")))
    assert parsed["source"] == "offline_fixture"
    assert parsed["regression"]["m1b_spy"]["status"] in ("match", "not_run")
    if "SPY" in tickers_arg.split(","):
        assert parsed["regression"]["track1a_spy"]["status"] == "match"
        assert parsed["regression"]["m1b_spy"]["status"] == "match"
    # Confirm deterministic 2025-12 tail exclusion on equity Track 1B
    if any(t != "SPY" for t in tickers_arg.split(",")):
        t1b = pd.read_csv(out_dir / "m2b_track1_equities_forecasts.csv")
        dec25 = t1b[t1b["month"] == "2025-12"]
        assert len(dec25) > 0
        assert (~dec25["eligible"].astype(bool)).all()
        assert dec25["exclusion_reason"].str.contains("insufficient_forward_returns").all()


def test_mstr_absent_options_stays_visible_no_data_in_track2_and_joins_track1b():
    inputs, spy_t1 = fx.load_offline_inputs(["MSTR", "MARA", "SPY"])
    # Mirror real DoltHub: MSTR has adj-all bars (Track 1B) but no option quotes (Track 2)
    inputs.tickers["MSTR"].options = None
    inputs.tickers["MSTR"].notes.append("options_cache_missing")
    out = m2b.run_study(inputs, InProcessBridge(), "offline_fixture", spy_track1_market=spy_t1,
                        tickers=["MSTR", "MARA", "SPY"], resamples=50)
    assert "MSTR" in out.summary["lambda_pre"]["calibration_tickers_equities"]
    mstr_t1 = out.track1b_forecasts[out.track1b_forecasts["ticker"] == "MSTR"]
    assert int(mstr_t1["eligible"].sum()) == 47
    cov_mstr = out.coverage[out.coverage["ticker"] == "MSTR"].iloc[0]
    assert cov_mstr["track2_status"] == "no_data"
    assert int(cov_mstr["n_dates_both_legs_valid"]) == 0
    assert int(cov_mstr["track1_eligible_months"]) == 47


# --------------------------------------------------------------------------------------
# 7. Real C++ bsm_pricer_cli.exe integration & memoization bit-identical check
# --------------------------------------------------------------------------------------
def test_real_cpp_pricer_memoization_bit_identical():
    require = os.environ.get("QTLAB_REQUIRE_REAL_PRICER") == "1"
    binary = find_pricer_binary(required=require)
    if binary is None:
        if require:
            pytest.fail("bsm_pricer_cli not built while QTLAB_REQUIRE_REAL_PRICER=1")
        pytest.skip("bsm_pricer_cli not built; set QTLAB_REQUIRE_REAL_PRICER=1 to enforce")
    bridge = PricerBridge(binary)
    memo = m2b.MemoizingPricerBridge(bridge)
    inputs, _ = fx.load_offline_inputs(["AMD"])
    sched = [r for r in ms.weekly_schedule() if r["scheduled_date"] is not None][:3]
    run = m2b.run_ticker_m2b(inputs.tickers["AMD"], inputs.treasury, memo, "offline_fixture", lam_pre=0.94, schedule=sched)
    assert len(run.results) > 0
    # Because lam_pre == 0.94, ewma_pre hits cache on every leg!
    assert memo.hits >= len(run.results)
    # Compare every single priced leg (all 7 VOL_KEYS) bit-for-bit against uncached direct CLI calls
    for row in run.results.itertuples(index=False):
        for k in m2b.VOL_KEYS:
            vk = getattr(row, f"vol_{k}")
            direct = bridge.price(row.option_type, row.spot, row.strike, row.T_years, row.rate_r, row.div_yield_q, vk)["price"]
            assert getattr(row, f"model_{k}") == direct


# --------------------------------------------------------------------------------------
# 8. RegressionError triggers on deliberate drift in Track 1A / M1B / M1C / M1D
# --------------------------------------------------------------------------------------
def test_regression_guards_raise_on_drift(tmp_path: Path):
    inputs, spy_t1 = fx.load_offline_inputs(["NVDA", "AMD", "SPY"])
    assert spy_t1 is not None
    bridge = InProcessBridge()
    sched = [r for r in ms.weekly_schedule() if r["scheduled_date"] is not None][:4]
    out = m2b.run_study(inputs, bridge, "offline_fixture", spy_track1_market=spy_t1,
                        tickers=["NVDA", "AMD", "SPY"], schedule=sched, resamples=50)

    # Track 1A drift
    m1a_path = tmp_path / "m1a.csv"
    t1a_ref = vs.compute_study(list(spy_t1.bars["session_date"]), list(spy_t1.bars["close"]), spy_t1.provenance).table
    t1a_ref.loc[t1a_ref["eligible"], "abs_err_20d_pct_pts"] += 1e-6
    t1a_ref.to_csv(m1a_path, index=False)
    with pytest.raises(m2b.RegressionError):
        m2b.track1a_spy_regression_check(
            list(spy_t1.bars["session_date"]), list(spy_t1.bars["close"]), spy_t1.provenance,
            out.track1a_forecasts, m1a_path,
        )

    # M1B SPY drift
    m1b_path = tmp_path / "m1b.csv"
    spy_rows = out.results[out.results["ticker"] == "SPY"].copy()
    assert len(spy_rows) > 0
    spy_rows.loc[spy_rows.index[0], "model_20d"] += 1e-6
    spy_rows.to_csv(m1b_path, index=False)
    with pytest.raises(m2b.RegressionError):
        st.spy_regression_check(
            inputs.tickers["SPY"], inputs.treasury, bridge,
            out.results[out.results["ticker"] == "SPY"], "offline_fixture", sched, m1b_path,
        )

    # M1C original_9 + SPY drift
    m1c_path = tmp_path / "m1c.csv"
    o9_rows = out.results[out.results["ticker"].isin(["NVDA", "SPY"])].copy()
    o9_rows.loc[o9_rows.index[0], "model_60d"] += 1e-6
    o9_rows.to_csv(m1c_path, index=False)
    runs_map = {t: st.TickerRun(t, out.results[out.results["ticker"] == t].copy(), pd.DataFrame(), {}, {})
                for t in ("NVDA", "AMD", "SPY")}
    with pytest.raises(m2b.RegressionError):
        m2b.m1c_regression_check_m2b(runs_map, m1c_path)

    # M1D combined_15 + SPY drift (both numerical D_bps and boolean put_early_exercise_bound_flag)
    m1d_path = tmp_path / "m1d.csv"
    all_rows = out.results.copy()
    all_rows.loc[all_rows.index[0], "D_bps"] += 1e-12
    all_rows.to_csv(m1d_path, index=False)
    with pytest.raises(m2b.RegressionError):
        m2b.m1d_regression_check_m2b(runs_map, m1d_path)

    m1d_flag = tmp_path / "m1d_flag.csv"
    all_rows2 = out.results.copy()
    all_rows2.loc[all_rows2.index[0], "put_early_exercise_bound_flag"] = not bool(all_rows2.loc[all_rows2.index[0], "put_early_exercise_bound_flag"])
    all_rows2.to_csv(m1d_flag, index=False)
    with pytest.raises(m2b.RegressionError):
        m2b.m1d_regression_check_m2b(runs_map, m1d_flag)

    # Clean exact round-trip M1D CSV passes with 0.0 diff!
    m1d_ok = tmp_path / "m1d_ok.csv"
    out.results[m1d.RESULT_COLUMNS].to_csv(m1d_ok, index=False)
    res_ok = m2b.m1d_regression_check_m2b(runs_map, m1d_ok)
    assert res_ok["status"] == "match" and res_ok["max_abs_diff"] == 0.0


# --------------------------------------------------------------------------------------
# 9. Cooldown vs rising_or_flat partition distinct from M1C's panel.rising
# --------------------------------------------------------------------------------------
def test_cooldown_regime_distinct_from_m1c_panel_rising():
    inputs, spy_t1 = fx.load_offline_inputs(["AMD", "TSLA", "SPY"])
    out = m2b.run_study(inputs, InProcessBridge(), "offline_fixture", spy_track1_market=spy_t1,
                        tickers=["AMD", "TSLA", "SPY"], resamples=100)
    sc = out.scores[out.scores["ticker"].isin(["AMD", "TSLA"])].copy()
    assert len(sc) > 0
    # Verify exact causal partition definition
    expected_cool = sc["vol_20d"] < sc["vol_60d"]
    assert (sc["regime_cooldown"] == expected_cool).all()
    assert (sc["regime_label"] == np.where(expected_cool, "cooldown", "rising_or_flat")).all()
    # Compare against M1C's panel.rising = vol_20d > vol_20d_lag20: must NOT be identical!
    m1c_rising = sc["vol_20d"] > sc["vol_20d_lag20"]
    assert not ((~sc["regime_cooldown"]) == m1c_rising).all()
    # Both regimes populated by our M2B spike overlay fixture
    assert int(sc["regime_cooldown"].sum()) > 10
    assert int((~sc["regime_cooldown"]).sum()) > 10
    # Confirm M2B build_score_panel leaves panel.rising all-False
    weeks = [r["week_wednesday"].isoformat() for r in ms.weekly_schedule()]
    panel, cool_mat, _ = m2b.build_score_panel(sc, ["AMD", "TSLA"], weeks, "D_ewma094_60")
    assert not panel.rising.any()
    assert cool_mat.any() and (~cool_mat & panel.paired).any()
