"""Tests S1-S9 for OE-31 Single-Expiry Smile Fitting and No-Arbitrage Diagnostics (``qtlab_research.oe31_smile``)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtlab_research import oe30_chain_report as oe30
from qtlab_research import oe31_fixture as oe31fx
from qtlab_research import oe31_smile as oe31


# ======================================================================================
# S1: Flat smile (sigma=0.25, T=30/365, 11 strikes, noise-free American quotes)
# ======================================================================================
def test_s1_flat_smile_recovery(real_pricer):
    S, r, q, T = 100.0, 0.05, 0.01, 30.0 / 365.0
    strikes = [90.0 + 2.0 * i for i in range(11)]
    ledger = oe31fx.build_synthetic_slice_ledger(
        real_pricer, "SYNA", "2025-01-08", "2025-02-07", S, r, q, T, strikes,
        sigma_fn=lambda k: 0.25, band_half_vol=0.002,
    )
    out = oe31.run_smile_study(ledger, pricer_bin=real_pricer, source_label="s1", resamples=50, workers=1)
    assert len(out.slices) == 1
    sl = out.slices.iloc[0]
    assert sl["status"] == "feasible"
    assert float(sl["holdout_iv_err_FLAT_volpts"]) <= 1e-4  # <= 1e-6 decimal vol = 1e-4 vol pts
    assert float(sl["holdout_iv_err_QTV_volpts"]) <= 1e-4
    if bool(sl["svi_ok"]):
        assert float(sl["holdout_iv_err_SVI_volpts"]) <= 1e-4
        sp = out.slice_registry[sl["slice_id"]]["svi_params"]
        assert sp["b"] < 1e-3
    else:
        assert sl["svi_failure_reason"] != "butterfly_violation"


# ======================================================================================
# S2: Skewed, arbitrage-free SVI truth (a=0.02, b=0.10, rho=-0.5, m=0.0, sigma=0.15, T=0.25)
# ======================================================================================
def test_s2_skewed_svi_truth_recovery(real_pricer):
    p = oe31fx.S2_SVI_TRUTH
    S, r, q, T = 100.0, 0.05, 0.01, p["T"]
    F = S * math.exp((r - q) * T)
    # Verify frozen analytical properties on k in [-1.5, 1.5]
    k_check = np.linspace(-1.5, 1.5, 3001)
    bf = oe31.evaluate_svi_butterfly(p["a"], p["b"], p["rho"], p["m"], p["sigma"], k_check)
    assert bf["min_w_analytic"] == pytest.approx(0.03299, abs=1e-4)
    assert bf["min_g"] == pytest.approx(0.2718, abs=5e-4)
    assert bf["butterfly_violation"] is False

    rel_k = np.linspace(-0.25, 0.25, 13)
    strikes = [float(round(F * math.exp(rk), 4)) for rk in rel_k]
    def sig_fn(lk: float) -> float:
        w, _, _ = oe31.svi_eval(lk, p["a"], p["b"], p["rho"], p["m"], p["sigma"])
        return math.sqrt(float(w) / T)

    ledger = oe31fx.build_synthetic_slice_ledger(
        real_pricer, "SYNA", "2025-01-08", "2025-04-09", S, r, q, T, strikes,
        sigma_fn=sig_fn, band_half_vol=0.002,
    )
    out = oe31.run_smile_study(ledger, pricer_bin=real_pricer, source_label="s2", resamples=50, workers=1)
    sl = out.slices.iloc[0]
    assert bool(sl["svi_ok"]) is True
    sp = out.slice_registry[sl["slice_id"]]["svi_params"]
    k_tr = np.linspace(float(sl["k_min"]), float(sl["k_max"]), 201)
    w_true, _, _ = oe31.svi_eval(k_tr, p["a"], p["b"], p["rho"], p["m"], p["sigma"])
    w_fit, _, _ = oe31.svi_eval(k_tr, sp["a"], sp["b"], sp["rho"], sp["m"], sp["sigma"])
    # S2 gate: SVI recovers total variance w within 1e-8 on the training range
    assert float(np.max(np.abs(w_fit - w_true))) <= 1e-8
    assert float(sl["holdout_price_err_SVI_bps"]) <= float(sl["holdout_price_err_QTV_bps"]) + 1e-6
    assert float(sl["holdout_price_err_QTV_bps"]) <= float(sl["holdout_price_err_FLAT_bps"]) + 1e-6


# ======================================================================================
# S3: S2 + deterministic band noise (+-0.5 vol pt band, seeded +-0.2 vol pt mid shift)
# ======================================================================================
def test_s3_noisy_band_runs_deterministically(real_pricer):
    p = oe31fx.S2_SVI_TRUTH
    S, r, q, T = 100.0, 0.05, 0.01, p["T"]
    F = S * math.exp((r - q) * T)
    strikes = [float(round(F * math.exp(rk), 2)) for rk in np.linspace(-0.20, 0.20, 11)]
    rng = np.random.default_rng(20260331)
    noise = rng.uniform(-0.002, 0.002, size=len(strikes))
    def sig_fn(lk: float) -> float:
        w, _, _ = oe31.svi_eval(lk, p["a"], p["b"], p["rho"], p["m"], p["sigma"])
        return math.sqrt(float(w) / T)

    ledger = oe31fx.build_synthetic_slice_ledger(
        real_pricer, "SYNA", "2025-01-08", "2025-04-09", S, r, q, T, strikes,
        sigma_fn=sig_fn, band_half_vol=0.005, mid_noise_vol=noise,
    )
    out = oe31.run_smile_study(ledger, pricer_bin=real_pricer, source_label="s3", resamples=50, workers=1)
    sl = out.slices.iloc[0]
    assert np.isfinite(float(sl["holdout_price_err_FLAT_bps"]))
    assert np.isfinite(float(sl["holdout_price_err_QTV_bps"]))
    assert out.summary["slice_counts"]["feasible"] == 1


# ======================================================================================
# S4: Verified Gatheral-Jacquier / Vogt Example 3.1 butterfly-arbitrage counterexample
# ======================================================================================
def test_s4_vogt_example_3_1_butterfly_violation_detected():
    v = oe31fx.VOGT_EXAMPLE_3_1
    k_grid = np.linspace(-1.5, 2.0, 3501)
    bf = oe31.evaluate_svi_butterfly(v["a"], v["b"], v["rho"], v["m"], v["sigma"], k_grid)
    assert bf["min_w_analytic"] == pytest.approx(0.0116249, abs=1e-6)
    assert bf["min_w_grid"] > 0.0
    assert bf["min_g"] == pytest.approx(-0.03286, abs=2e-4)
    assert bf["k_at_min_g"] == pytest.approx(0.879, abs=0.01)
    assert bf["butterfly_violation"] is True

    # Also verify fitted curve checker flags g_violation and C^E convexity violation
    w, wp, wpp = oe31.svi_eval(k_grid, v["a"], v["b"], v["rho"], v["m"], v["sigma"])
    arb = oe31.check_fitted_curve_arbitrage(100.0, 100.0, v["T"], 0.0, 0.0, k_grid, w, wp, wpp)
    assert arb["g_violation"] is True
    assert arb["ce_convex_viol"] >= 1
    assert arb["any_violation"] is True


# ======================================================================================
# S5: Two-maturity synthetic slices with crossing total variance (calendar arbitrage)
# ======================================================================================
def test_s5_calendar_arbitrage_detected():
    k_grid = np.linspace(-0.5, 0.5, 201)
    # Short maturity T1=0.25 has w1 = 0.04 + 0.02*k^2; Long maturity T2=0.50 dips below w1 near k=0!
    w_short = 0.04 + 0.02 * (k_grid ** 2)
    w_long_bad = 0.035 + 0.05 * (k_grid ** 2)
    w_long_ok = 0.07 + 0.04 * (k_grid ** 2)

    bad = oe31.check_calendar_arbitrage(w_short, w_long_bad)
    assert bad["calendar_violation"] is True
    assert bad["min_w_long_minus_short"] < 0.0
    assert bad["n_violating_points"] >= 1

    ok = oe31.check_calendar_arbitrage(w_short, w_long_ok)
    assert ok["calendar_violation"] is False


# ======================================================================================
# S6: Thin chain (|P| = 5) -> FLAT-only fallback, excluded from comparison
# ======================================================================================
def test_s6_thin_chain_flat_only_fallback(real_pricer):
    strikes = [94.0, 97.0, 100.0, 103.0, 106.0]
    ledger = oe31fx.build_synthetic_slice_ledger(
        real_pricer, "SYNA", "2025-01-08", "2025-02-07", 100.0, 0.05, 0.0, 30.0 / 365.0, strikes,
        sigma_fn=lambda k: 0.25,
    )
    out = oe31.run_smile_study(ledger, pricer_bin=real_pricer, source_label="s6", resamples=50, workers=1)
    sl = out.slices.iloc[0]
    assert sl["status"] == "thin"
    assert sl["model_selected"] == "FLAT"
    assert len(out.heldout_legs) == 0
    assert out.summary["slice_counts"]["thin"] == 1
    assert out.summary["slice_counts"]["feasible"] == 0


# ======================================================================================
# S7: Hold-out arithmetic for |P| in {7..20}
# ======================================================================================
@pytest.mark.parametrize("n_p", list(range(7, 21)))
def test_s7_holdout_arithmetic_7_to_20(n_p):
    strikes = [80.0 + 2.0 * i for i in range(n_p)]
    spot = strikes[n_p // 2]
    res = oe30.evaluate_slice_feasibility(strikes, spot)
    assert res["status"] == "feasible"
    assert res["n_holdout_strikes"] == (n_p - 4) // 3
    assert res["n_holdout_strikes"] >= 1
    assert res["n_holdout_legs"] >= 2
    assert res["n_train_strikes"] >= 6
    # Wings always trained
    for wing in (strikes[0], strikes[1], strikes[-2], strikes[-1]):
        assert wing not in res["holdout_strikes"]


# ======================================================================================
# S8: American <-> European conversion (invert CRR quotes -> recover sigma <= 1e-7, 0 obs violations)
# ======================================================================================
def test_s8_american_inversion_and_zero_observed_violations(real_pricer):
    p = oe31fx.S2_SVI_TRUTH
    S, r, q, T = 100.0, 0.05, 0.01, p["T"]
    F = S * math.exp((r - q) * T)
    strikes = [float(round(F * math.exp(rk), 2)) for rk in np.linspace(-0.20, 0.20, 9)]
    def sig_fn(lk: float) -> float:
        w, _, _ = oe31.svi_eval(lk, p["a"], p["b"], p["rho"], p["m"], p["sigma"])
        return math.sqrt(float(w) / T)

    ledger = oe31fx.build_synthetic_slice_ledger(
        real_pricer, "SYNA", "2025-01-08", "2025-04-09", S, r, q, T, strikes,
        sigma_fn=sig_fn, band_half_vol=0.002, invert_with_engine=True,
    )
    rel = ledger[ledger["iv_mid_identifiability"] == "reliable"]
    assert len(rel) == len(ledger)
    for row in rel.itertuples(index=False):
        expected_sig = sig_fn(math.log(float(row.strike) / F))
        assert abs(float(row.iv_mid) - expected_sig) <= 1e-7

    # Observed de-Americanised C^E violations must be 0 on arbitrage-free S2 truth
    out = oe31.run_smile_study(ledger, pricer_bin=real_pricer, source_label="s8", resamples=50, workers=1)
    v = out.summary["violations"]["observed_on_feasible_slices"]
    assert v["slices_with_any_mid_violation"] == 0
    assert v["slices_with_any_robust_violation"] == 0


# ======================================================================================
# S9: Bitwise determinism across 2 runs (incl. slice registry & PNG plots)
# ======================================================================================
def test_s9_offline_determinism_and_plots(tmp_path, real_pricer):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    for od in (out1, out2):
        assert oe31.main([
            "--offline-fixture", "--pricer-bin", str(real_pricer),
            "--bootstrap-resamples", "100", "--workers", "4", "--out", str(od),
        ]) == 0

    for fname in ("oe31_slice_fits.csv", "oe31_heldout_legs.csv", "oe31_summary.json", "oe31_slice_registry.json"):
        assert (out1 / fname).read_bytes() == (out2 / fname).read_bytes(), f"non-deterministic {fname}"

    plots1 = sorted(p.name for p in (out1 / "plots").glob("*.png"))
    plots2 = sorted(p.name for p in (out2 / "plots").glob("*.png"))
    assert len(plots1) >= 2 and plots1 == plots2
    for pname in plots1:
        assert (out1 / "plots" / pname).read_bytes() == (out2 / "plots" / pname).read_bytes()
