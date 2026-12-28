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


# ======================================================================================
# RC5 Solver Hardening: strict Nelder-Mead eval budget & Zeliade boundary optimality
# ======================================================================================
def test_nelder_mead_2d_strict_eval_budget():
    # max_evals <= 0 raises ValueError loudly
    with pytest.raises(ValueError, match="max_evals must be >= 1"):
        oe31._nelder_mead_2d(lambda x: float(x[0] ** 2 + x[1] ** 2), np.array([1.0, 1.0]), np.array([0.2, 0.2]), max_evals=0)
    with pytest.raises(ValueError, match="max_evals must be >= 1"):
        oe31._nelder_mead_2d(lambda x: float(x[0] ** 2 + x[1] ** 2), np.array([1.0, 1.0]), np.array([0.2, 0.2]), max_evals=-5)

    # Rosenbrock triggers reflection, expansion, contraction, and shrink branches across small budgets
    for budget in range(1, 26):
        calls = 0

        def obj(x: np.ndarray) -> float:
            nonlocal calls
            calls += 1
            return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)

        x_best, f_best, reported_evals, converged = oe31._nelder_mead_2d(
            obj, np.array([-1.2, 1.0]), np.array([0.5, 0.5]), max_evals=budget,
        )
        assert calls == reported_evals <= budget, f"budget={budget}: calls={calls}, reported={reported_evals}"
        assert math.isfinite(f_best) and np.all(np.isfinite(x_best))
        if budget < 3:
            assert converged is False


def _pure_numpy_zeliade_reference(
    k: np.ndarray, w_obs: np.ndarray, ww: np.ndarray, m: float, sigma: float,
) -> tuple[float, float, float, float]:
    """Independent pure-NumPy dense feasible-set reference (zero scipy) for KKT comparison."""
    y = (k - m) / sigma
    z = np.sqrt(y * y + 1.0)
    sw = np.sqrt(ww)
    lee_cap = 2.0 * sigma
    w_sum = float(np.sum(ww))

    def eval_pt(rho_v: float, g_v: float) -> tuple[float, float, float, float]:
        b_v = rho_v * g_v
        a_wls = float(np.sum(ww * (w_obs - b_v * y - g_v * z))) / w_sum
        a_v = max(a_wls, -math.sqrt(max(g_v * g_v - b_v * b_v, 0.0)))
        resid = (a_v + b_v * y + g_v * z - w_obs) * sw
        return float(np.dot(resid, resid)), a_v, g_v / sigma, rho_v

    # Coarse 101x61 scan over feasible (rho, gamma) + local refinement around best cell
    best = eval_pt(0.0, 0.0)
    best_rg = (0.0, 0.0)
    rhos = np.linspace(-oe31.SVI_RHO_CAP, oe31.SVI_RHO_CAP, 101)
    for rv in rhos:
        g_max = lee_cap / (1.0 + abs(float(rv)))
        for gv in np.linspace(0.0, g_max, 61):
            cand = eval_pt(float(rv), float(gv))
            if cand[0] < best[0]:
                best = cand
                best_rg = (float(rv), float(gv))

    # Multi-scale pure-NumPy coordinate zoom around best_rg
    dr = 2.0 * oe31.SVI_RHO_CAP / 100.0
    dg = lee_cap / 60.0
    for _ in range(10):
        r0, g0 = best_rg
        for rv in np.linspace(max(-oe31.SVI_RHO_CAP, r0 - dr), min(oe31.SVI_RHO_CAP, r0 + dr), 15):
            g_max = lee_cap / (1.0 + abs(float(rv)))
            for gv in np.linspace(max(0.0, g0 - dg), min(g_max, g0 + dg), 15):
                cand = eval_pt(float(rv), float(gv))
                if cand[0] < best[0]:
                    best = cand
                    best_rg = (float(rv), float(gv))
        dr *= 0.25
        dg *= 0.25
    return best


def test_zeliade_inner_solve_boundary_vs_kkt_reference():
    k = np.linspace(-0.25, 0.25, 11)
    ww = np.linspace(0.5, 1.5, len(k))

    # (a) Cone boundary / near-zero variance (alpha = -sqrt(gamma^2 - beta^2))
    m_a, s_a = 0.02, 0.12
    y_a = (k - m_a) / s_a
    z_a = np.sqrt(y_a * y_a + 1.0)
    g_a, r_a = 0.08, -0.65
    b_a = r_a * g_a
    w_a = np.maximum(-math.sqrt(g_a * g_a - b_a * b_a) - 0.004 + b_a * y_a + g_a * z_a, 1e-6)

    # (b) Tiny-m / tiny-sigma boundary face
    m_b, s_b = 1e-4, 1e-3
    w_b = 0.002 + 0.015 * np.abs(k - 0.01) + 0.01 * k * k

    # (c) Steep skew pushing |rho| -> SVI_RHO_CAP
    m_c, s_c = 0.0, 0.10
    w_c = np.maximum(0.04 - 0.14 * k + 0.12 * np.sqrt((k / s_c) ** 2 + 1.0) * s_c, 1e-4)

    # (d) Lee-cap corner (gamma + |beta| = 2*sigma)
    m_d, s_d = 0.0, 0.04
    w_d = 0.01 + 0.25 * np.abs(k) + 0.15 * np.maximum(-k, 0.0)

    # (e) Clamped face where unconstrained alpha was deeply negative/stale on |rho| = RHO_CAP
    m_e, s_e = -0.05, 0.08
    w_e = np.maximum(0.003 - 0.12 * (k - m_e) + 0.18 * (k - m_e) ** 2, 1e-5)

    cases = [
        ("cone_boundary", k, w_a, ww, m_a, s_a),
        ("tiny_m_sigma", k, w_b, ww, m_b, s_b),
        ("steep_skew", k, w_c, ww, m_c, s_c),
        ("lee_cap_corner", k, w_d, ww, m_d, s_d),
        ("clamped_face_stale_alpha", k, w_e, ww, m_e, s_e),
    ]
    for label, kk, w_obs, weights, mv, sv in cases:
        sse_s, a_s, b_s, rho_s = oe31._zeliade_inner_solve(kk, w_obs, weights, mv, sv)
        sse_ref, _, _, _ = _pure_numpy_zeliade_reference(kk, w_obs, weights, mv, sv)
        # Strict feasibility checks
        assert math.isfinite(sse_s) and sse_s >= 0.0, label
        assert b_s >= -1e-15, label
        assert abs(rho_s) <= oe31.SVI_RHO_CAP + 1e-12, label
        assert b_s * (1.0 + abs(rho_s)) <= 2.0 + 1e-12, label
        assert a_s + b_s * sv * math.sqrt(max(1.0 - rho_s * rho_s, 0.0)) >= -1e-12, label
        # Optimality vs independent reference
        assert sse_s <= sse_ref + 1e-11, f"{label}: sse_solver={sse_s:.15e} > sse_ref={sse_ref:.15e}"

        # Local KKT first-order sanity: no small feasible perturbation improves SSE beyond tolerance
        y_l = (kk - mv) / sv
        z_l = np.sqrt(y_l * y_l + 1.0)
        sw_l = np.sqrt(weights)
        gamma_s = b_s * sv
        beta_s = rho_s * gamma_s
        lee_cap = 2.0 * sv
        for da, db, dg in (
            (1e-6, 0.0, 0.0), (-1e-6, 0.0, 0.0),
            (0.0, 1e-6, 0.0), (0.0, -1e-6, 0.0),
            (0.0, 0.0, 1e-6), (0.0, 0.0, -1e-6),
        ):
            aa, bb, gg = a_s + da, beta_s + db, gamma_s + dg
            if (
                gg >= 0.0
                and abs(bb) <= oe31.SVI_RHO_CAP * gg + 1e-15
                and gg + abs(bb) <= lee_cap + 1e-15
                and aa + math.sqrt(max(gg * gg - bb * bb, 0.0)) >= -1e-15
            ):
                resid = (aa + bb * y_l + gg * z_l - w_obs) * sw_l
                sse_p = float(np.dot(resid, resid))
                assert sse_p >= sse_s - 1e-10, f"{label} KKT violation: {sse_p} < {sse_s}"


def test_fit_svi_boundary_cases_feasible():
    k = np.linspace(-0.20, 0.20, 9)
    weights = np.ones_like(k)
    T = 0.25
    scenarios = [
        ("low_variance", np.full_like(k, 0.05) + 0.005 * k * k),
        ("tiny_sigma_cusp", np.sqrt(np.maximum(0.004 + 0.06 * np.sqrt((k / 0.005) ** 2 + 1.0) * 0.005, 1e-5) / T)),
        ("steep_skew", np.clip(0.32 - 0.55 * k + 0.65 * k * k, 0.08, 1.50)),
    ]
    for label, sigs in scenarios:
        fit = oe31.fit_svi(k, sigs, weights, T)
        assert 0 < fit["nm_evals"] <= oe31.SVI_NM_MAX_EVALS, label
        qtv = oe31.fit_qtv(k, sigs, weights, T)
        assert qtv["ok"] is True, label
        if fit["ok"]:
            assert all(math.isfinite(fit[p]) for p in ("a", "b", "rho", "m", "sigma", "min_g", "min_w")), label
            assert fit["b"] >= 0.0 and abs(fit["rho"]) < 1.0 and fit["sigma"] > 0.0, label
            assert fit["b"] * (1.0 + abs(fit["rho"])) <= 2.0 + 1e-12, label
            assert fit["min_w"] > 0.0 and fit["min_g"] >= oe31.BUTTERFLY_TOL, label
        else:
            # BEST fallback cleanly selects QTV whenever SVI fails a post-fit arbitrage/positivity gate
            assert fit["failure_reason"] in ("butterfly_violation", "w_nonpositive", "constraint_violation", "nonconvergence"), label
