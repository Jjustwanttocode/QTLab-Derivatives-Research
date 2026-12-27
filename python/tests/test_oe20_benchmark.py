"""OE-20 unit and smoke tests: regime precedence, stability gates, Spearman, QuantLib pin hashes, driver round-trip."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import pytest

from qtlab_research import oe20_benchmark as ob


def _pt(typ: str = "put", s: float = 100.0, k: float = 100.0, t: float = 1.0, sig: float = 0.2,
        r: float = 0.05, q: float = 0.0, pid: str = "T0") -> ob.GridPoint:
    return ob.GridPoint(pid, "grid_1800", typ, s, k, t, sig, r, q)


def test_synthetic_grid_and_anchor_counts():
    grid = ob.build_synthetic_grid()
    assert len(grid) == 1800
    assert len({p.cache_key() for p in grid}) == 1800
    extra = ob.build_anchor_and_named_points()
    assert sum(1 for p in extra if p.set_name == "m2a_vectors") == 7
    assert sum(1 for p in extra if p.set_name == "oe10_named") == 9
    named = next(p for p in extra if p.point_id == "OE10_K108")
    assert (named.option_type, named.spot, named.strike, named.expiry, named.sigma, named.rate, named.dividend) == (
        "put", 100.0, 108.0, 1.0, 0.10, 0.05, 0.0)


def test_regime_precedence_r4_over_r3_over_r5_over_r2_over_r1():
    # R4 beats R3 (deep ITM + in exercise region + low vol)
    assert ob.assign_regime(_pt("put", 100, 120, 1.0, 0.05, 0.05, 0.0), 20.0, 20.0) == "R4"
    # R4 high carry beats R5 and R2
    assert ob.assign_regime(_pt("call", 100, 100, 1.0 / 365.0, 0.10, -0.01, 0.15), 1.0, 0.0) == "R4"
    # R3 (in exercise region) beats R5 and R2
    assert ob.assign_regime(_pt("put", 100, 108, 1.0 / 365.0, 0.10, -0.01, 0.0), 8.0, 8.0) == "R3"
    # R3 (deep ITM |ln(K/S)| > 0.25) beats R5
    assert ob.assign_regime(_pt("put", 100, 130, 1.0, 0.20, 0.0, 0.0), 32.0, 30.0) == "R3"
    # Deep OTM (|ln(K/S)| > 0.25 but NOT ITM) is NOT R3
    assert ob.assign_regime(_pt("call", 100, 130, 1.0, 0.20, 0.05, 0.0), 2.0, 0.0) == "R1"
    # R5 split into R5-short (T < 7/365) vs R5-std (T >= 7/365)
    assert ob.assign_regime(_pt("put", 100, 100, 1.0 / 365.0, 0.20, 0.0, 0.0), 0.4, 0.0) == "R5-short"
    assert ob.assign_regime(_pt("put", 100, 100, 1.0 / 365.0, 0.20, -0.01, 0.0), 0.4, 0.0) == "R5-short"
    assert ob.assign_regime(_pt("put", 100, 100, 7.0 / 365.0, 0.20, 0.0, 0.0), 1.1, 0.0) == "R5-std"
    assert ob.assign_regime(_pt("put", 100, 100, 1.0, 0.20, -0.01, 0.0), 8.0, 0.0) == "R5-std"
    # R2 (T < 7/365, r > 0) vs R1 (T >= 7/365, r > 0)
    assert ob.assign_regime(_pt("put", 100, 100, 1.0 / 365.0, 0.20, 0.05, 0.0), 0.4, 0.0) == "R2"
    assert ob.assign_regime(_pt("put", 100, 100, 7.0 / 365.0, 0.20, 0.05, 0.0), 1.1, 0.0) == "R1"


def test_price_and_greek_stability_rules():
    base = {
        "status": "stable", "psor_converged": True, "lcp_ok": True, "peclet_ok": True, "m_matrix_ok": True,
        "price": {"v_r": 6.09, "e_ref": 1e-4, "stable": True, "why": ""},
        "delta": {"v_r": -0.41, "e_ref": 1e-5, "stable": True, "why": ""},
        "gamma": {"v_r": 0.023, "e_ref": 1e-6, "stable": True, "why": ""},
        "vega": {"v_r": 0.37, "e_ref": 1e-5, "stable": True, "why": ""},
    }
    # e_ref = 1e-4 <= 0.25 * 2e-5 * 100 = 5e-4 (stable for N=500) and <= 2.5e-4 (not too coarse for N=1000)
    assert ob.evaluate_price_stability(base, 100.0) == (True, "stable", False)
    # 3e-4 is stable for N=500 but too coarse for N=1000 (> 2.5e-4)
    mid = {**base, "price": {**base["price"], "e_ref": 3e-4}}
    assert ob.evaluate_price_stability(mid, 100.0) == (True, "stable", True)
    # 6e-4 exceeds 1/4 of N=500 budget (5e-4) => unstable
    coarse = {**base, "price": {**base["price"], "e_ref": 6e-4}}
    assert ob.evaluate_price_stability(coarse, 100.0)[0] is False
    # Solver failure (e.g., m_matrix) fails price and greeks
    bad_m = {**base, "status": "reference_unstable:unstable_m_matrix", "m_matrix_ok": False}
    assert ob.evaluate_price_stability(bad_m, 100.0)[0] is False
    assert ob.evaluate_greek_stability(bad_m, "delta", "R1", 100.0)[0] is False
    # Unstable vega excludes only vega, not price or delta
    bad_vega = {**base, "vega": {"v_r": 0.37, "e_ref": 0.05, "stable": False, "why": "order_out_of_range"}}
    assert ob.evaluate_price_stability(bad_vega, 100.0)[0] is True
    assert ob.evaluate_greek_stability(bad_vega, "delta", "R1", 100.0)[0] is True
    assert ob.evaluate_greek_stability(bad_vega, "vega", "R1", 100.0)[0] is False


def test_spearman_rho_exact_and_ties():
    assert ob.spearman_rho([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == pytest.approx(1.0)
    assert ob.spearman_rho([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) == pytest.approx(-1.0)
    # With ties
    rho = ob.spearman_rho([1, 2, 2, 4], [1, 2, 3, 4])
    assert rho is not None and 0.9 < rho < 1.0
    # Constant vector -> None
    assert ob.spearman_rho([1, 1, 1], [1, 2, 3]) is None


def test_quantlib_fixture_hashes_and_continuous_compounding():
    root = Path(__file__).resolve().parents[2]
    qdir = root / "tests" / "fixtures" / "oe20" / "quantlib_d3c77695"
    prov = json.loads((qdir / "PROVENANCE.json").read_text(encoding="utf-8"))
    assert prov["commit_sha"] == "d3c77695ff50ca0aa5b6cd0f84ab43574d049928"
    assert prov["compounding_convention_check"]["status"] == "verified"
    for fname, meta in prov["files"].items():
        fpath = qdir / fname
        assert fpath.is_file(), f"missing pinned QuantLib fixture file {fname}"
        raw = fpath.read_bytes()
        assert len(raw) == meta["bytes"], fname
        assert hashlib.sha256(raw).hexdigest().upper() == meta["sha256"].upper(), fname
    # Confirm FlatForward default is Continuous directly from the pinned header
    ff_text = (qdir / "flatforward.hpp").read_text(encoding="utf-8")
    assert "Compounding compounding = Continuous" in ff_text


def test_real_driver_and_crr_smoke(real_pricer, tmp_path):
    try:
        ref_bin = ob.find_fd_driver()
    except FileNotFoundError:
        if os.environ.get("QTLAB_REQUIRE_REAL_PRICER") == "1":
            pytest.fail("test_oe20_benchmark driver not built while QTLAB_REQUIRE_REAL_PRICER=1")
        pytest.skip("test_oe20_benchmark driver not built in standard path")
    pts = [
        ob.GridPoint("V1", "m2a_vectors", "put", 100.0, 100.0, 1.0, 0.2, 0.05, 0.0),
        ob.GridPoint("OE10_K108", "oe10_named", "put", 100.0, 108.0, 1.0, 0.10, 0.05, 0.0),
    ]
    cache = tmp_path / "cache.jsonl"
    refs = ob.load_or_compute_references(pts, ref_bin, cache)
    assert cache.is_file()
    # Second call uses cache cleanly without error
    refs2 = ob.load_or_compute_references(pts, ref_bin, cache)
    assert refs == refs2
    crr = ob.run_crr_batch(pts, Path(real_pricer), ob.CRR_STEPS)
    rep = ob.evaluate_benchmark(pts, refs, crr)
    # Named case V_R == 8.0 and CRR_500 - V_R matches cv_shift within 10%
    nk = rep["hypotheses"]["H-OE20-3"]["named_K108"]
    assert nk["v_r_eq_8_within_eref"] is True
    assert nk["within_10pct_of_cv_shift"] is True
    # Regression: --ref-batch JSON-escapes quoted ids and rejects invalid boundary inputs cleanly
    import subprocess
    proc = subprocess.run(
        [str(ref_bin), "--ref-batch"],
        input='bad"id put -10 100 0 0.2 0.05 0\n',
        text=True,
        capture_output=True,
        check=True,
    )
    row = json.loads(proc.stdout.strip())
    assert row["id"] == 'bad"id'
    assert row["status"] == "error"
