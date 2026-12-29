"""OE-80 Comprehensive Surface, Portfolio Stress, Benchmark & Offline Explorer Test Suite.

Requires real compiled ``bsm_pricer_cli`` when ``QTLAB_REQUIRE_REAL_PRICER=1`` is set.
Pure NumPy + Python stdlib (zero SciPy / zero CVXPY).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest

from qtlab_research import oe40_risk as oe40
from qtlab_research import oe80_benchmark as bench
from qtlab_research import oe80_explorer as explorer
from qtlab_research import oe80_fixtures as fix
from qtlab_research import oe80_surface as surf
from qtlab_research import oe80_validator as val
from qtlab_research.oe80_lp_qp import solve_lp_ipm, solve_lp_simplex
from qtlab_research.pricer_bridge import BatchPricerBridge, find_pricer_binary


def _require_real_pricer() -> Path:
    try:
        return find_pricer_binary()
    except FileNotFoundError as exc:
        if os.environ.get("QTLAB_REQUIRE_REAL_PRICER", "0") == "1":
            pytest.fail(f"QTLAB_REQUIRE_REAL_PRICER=1 but bsm_pricer_cli not found: {exc}")
        pytest.skip(f"bsm_pricer_cli not found: {exc}")


# --------------------------------------------------------------------------------------
# 1. Tiny Exact Polytope & Non-Unique Wide Spreads
# --------------------------------------------------------------------------------------
def test_tiny_exact_ipm_simplex_vertex_agreement() -> None:
    bundle, _ = fix.generate_tiny_exact_bundle(seed=fix.DEV_SEED)
    s = surf.calibrate_cncs(bundle, interp="bilinear_sqrt_T", repair=False)
    assert s.status == "ok"
    assert s.qualifies_bid_ask

    A_poly, b_poly, c_curr = surf._rebuild_cncs_polytope(s)
    c_obj = np.zeros(c_curr.shape[0], dtype=np.float64)
    c_obj[1] = 1.0  # ATM call on first expiry

    ipm_min = solve_lp_ipm(c_obj, A_poly, b_poly, x0=c_curr, tol=1e-11, max_iter=120)
    ipm_max = solve_lp_ipm(-c_obj, A_poly, b_poly, x0=c_curr, tol=1e-11, max_iter=120)
    spx_min = solve_lp_simplex(c_obj, A_poly, b_poly, tol=1e-11, max_iter=2000)
    spx_max = solve_lp_simplex(-c_obj, A_poly, b_poly, tol=1e-11, max_iter=2000)
    v_st_min, v_val_min, _, n_verts, _ = val.enumerate_lp_vertices(A_poly, b_poly, c_obj, tol=1e-10)
    v_st_max, v_val_max, _, _, _ = val.enumerate_lp_vertices(A_poly, b_poly, -c_obj, tol=1e-10)

    assert ipm_min.status == "optimal" and ipm_max.status == "optimal"
    assert spx_min.status == "optimal" and spx_max.status == "optimal"
    assert v_st_min == "optimal" and v_st_max == "optimal"
    assert n_verts >= 1

    assert abs(float(ipm_min.obj) - float(spx_min.obj)) < 1e-8
    assert abs(float(ipm_min.obj) - float(v_val_min)) < 1e-8
    assert abs(float(-ipm_max.obj) - float(-spx_max.obj)) < 1e-8
    assert abs(float(-ipm_max.obj) - float(-v_val_max)) < 1e-8

    # Independent interpolated cell audit
    x_arr = np.array(s.x_grid, dtype=np.float64)
    T_arr = np.array([float(e["T_years"]) for e in s.expiries], dtype=np.float64)
    audit = val.audit_interpolated_cells(
        x_arr, T_arr, lambda xq, Tq: float(surf.query_surface(s, xq, Tq, is_normalized_x=True)["c_norm"]), n_sub=5
    )
    assert audit["ok"]


def test_nonunique_wide_spread_lp_bounds() -> None:
    bundle, meta = fix.generate_nonunique_wide_bundle(seed=fix.DEV_SEED)
    vrep = val.validate_quote_bundle_and_normalize(bundle)
    assert vrep["ok"]

    params = meta.get("params", meta)
    for sig in (float(params["sigma_lo"]), float(params["sigma_hi"])):
        qfit = val.audit_quote_fit(
            vrep["normalized_quotes"],
            lambda xq, Tq, s_val=sig: val.bsm_norm_call(xq, Tq, s_val),
            tol=1e-9,
        )
        assert qfit["ok"], f"truth sigma={sig} should lie strictly inside wide spread"

    s = surf.calibrate_cncs(bundle, repair=False)
    assert s.status == "ok" and s.qualifies_bid_ask

    T_mid = float(s.expiries[len(s.expiries) // 2]["T_years"])
    q_atm = surf.query_surface(s, 1.0, T_mid, is_normalized_x=True, compute_bounds=True)
    assert not q_atm["abstained"]
    assert q_atm["c_lo"] is not None and q_atm["c_hi"] is not None
    assert float(q_atm["c_lo"]) - 1e-8 <= float(q_atm["c_norm"]) <= float(q_atm["c_hi"]) + 1e-8
    assert float(q_atm["c_hi"] - q_atm["c_lo"]) > 0.01
    assert float(q_atm["price_hi_usd"] - q_atm["price_lo_usd"]) > 1.0


# --------------------------------------------------------------------------------------
# 2. Stage 1 Feasibility vs Opt-In Repair & All 10 F6 Sub-Cases
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("subcase", fix.F6_SUBCASES)
def test_f6_strict_blocks_all_10_inconsistency_subcases(subcase: str) -> None:
    bundle, meta, _ = fix.generate_family_bundle(
        "F6_DELIBERATE_INCONSISTENCY", split="DEV", seed=fix.DEV_SEED, subcase=subcase
    )
    s_strict = surf.calibrate_cncs(bundle, repair=False)
    assert s_strict.status in ("rejected", "infeasible")
    assert not s_strict.qualifies_bid_ask
    assert s_strict.diagnostics.get("rejection_reason")
    assert len(s_strict.diagnostics.get("conflicts", [])) > 0

    if meta["expected_validator_ok"]:
        # LP-level infeasibility must carry a valid Farkas certificate (b^T y < 0)
        assert s_strict.status == "infeasible"
        assert s_strict.diagnostics.get("farkas_bTy") is not None
        assert float(s_strict.diagnostics["farkas_bTy"]) < 0.0

    # Hard domain rejections must stay rejected even when opt-in repair=True
    hard_subcases = {
        "american_exercise", "discrete_cash_dividend", "unknown_split_basis",
        "mixed_ticker", "mixed_dates", "thin_expiry",
    }
    s_rep = surf.calibrate_cncs(bundle, repair=True, repair_metric="spread_l1")
    if subcase in hard_subcases:
        assert s_rep.status == "rejected"
        assert not s_rep.repair_applied
    else:
        assert s_rep.status == "repaired"
        assert s_rep.repair_applied
        assert s_rep.repair_audit["n_adjusted_quotes"] > 0
        x_a = np.array(s_rep.x_grid, dtype=np.float64)
        T_a = np.array([float(e["T_years"]) for e in s_rep.expiries], dtype=np.float64)
        cell_a = val.audit_interpolated_cells(
            x_a, T_a, lambda xq, Tq: float(surf.query_surface(s_rep, xq, Tq, is_normalized_x=True)["c_norm"]), n_sub=3
        )
        assert cell_a["ok"]


@pytest.mark.parametrize("repair_metric", ("spread_l1", "dollar_l1", "spread_linf"))
def test_cncs_opt_in_repair_all_three_metrics(repair_metric: str) -> None:
    bundle, _, _ = fix.generate_family_bundle(
        "F6_DELIBERATE_INCONSISTENCY", split="DEV", seed=fix.DEV_SEED, subcase="negative_butterfly"
    )
    s_rep = surf.calibrate_cncs(bundle, repair=True, repair_metric=repair_metric)
    assert s_rep.status == "repaired"
    assert s_rep.repair_applied
    assert s_rep.repair_audit["metric"] == repair_metric
    assert s_rep.repair_audit["n_adjusted_quotes"] > 0
    assert s_rep.no_arbitrage_audit["ok"]


# --------------------------------------------------------------------------------------
# 3. CNCS Dual Qualification, SSVI Theorem 4.1/4.2, OE-31 Baseline, Invariance & Abstention
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", bench.BENCHMARK_FAMILIES)
def test_cncs_dual_qualifies_across_f1_to_f5(family: str) -> None:
    bundle, _, _ = fix.generate_family_bundle(family, split="DEV", seed=fix.DEV_SEED)
    vrep = val.validate_quote_bundle_and_normalize(bundle)
    assert vrep["ok"]

    s = surf.calibrate_cncs(bundle, interp="bilinear_sqrt_T", repair=False)
    assert s.status == "ok"
    assert s.qualifies_bid_ask

    eval_fn = lambda xq, Tq: float(surf.query_surface(s, xq, Tq, is_normalized_x=True)["c_norm"])
    cell_a = val.audit_interpolated_cells(
        np.array(s.x_grid), np.array([e["T_years"] for e in s.expiries]), eval_fn, n_sub=4, tol=1e-10
    )
    q_a = val.audit_quote_fit(vrep["normalized_quotes"], eval_fn, tol=1e-9)
    assert cell_a["ok"], f"{family} cell audit failed: {cell_a}"
    assert q_a["ok"], f"{family} quote fit audit failed: {q_a}"


def test_cncs_bilinear_T_quote_order_invariance_and_roundtrip(tmp_path: Path) -> None:
    bundle, _, _ = fix.generate_family_bundle("F2_COHERENT_SKEW_SSVI", split="DEV", seed=fix.DEV_SEED)
    s1 = surf.calibrate_cncs(bundle, interp="bilinear_T", repair=False)
    assert s1.status == "ok" and s1.qualifies_bid_ask

    # Shuffle quotes and expiries -> bitwise identical sha256
    shuffled = copy.deepcopy(bundle)
    shuffled["quotes"] = list(reversed(shuffled["quotes"]))
    shuffled["expiries"] = list(reversed(shuffled["expiries"]))
    s2 = surf.calibrate_cncs(shuffled, interp="bilinear_T", repair=False)
    assert s1.sha256 == s2.sha256

    # Save & load round-trip + tamper detection
    p = tmp_path / "surf.json"
    surf.save_surface(s1, p)
    s_loaded = surf.load_surface(p)
    assert s_loaded.sha256 == s1.sha256

    raw = json.loads(p.read_text(encoding="utf-8"))
    raw["c_grid"][0][0] = float(raw["c_grid"][0][0]) + 1e-4
    p_bad = tmp_path / "surf_tampered.json"
    p_bad.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        surf.load_surface(p_bad)

    # Out-of-support abstention
    T_min = float(s1.expiries[0]["T_years"])
    T_max = float(s1.expiries[-1]["T_years"])
    x_max = float(s1.x_grid[-1])
    assert surf.query_surface(s1, 1.0, T_min * 0.5, is_normalized_x=True)["domain_status"] == "outside_maturity_range"
    assert surf.query_surface(s1, 1.0, T_max * 1.5, is_normalized_x=True)["domain_status"] == "outside_maturity_range"
    assert surf.query_surface(s1, x_max + 0.1, T_min, is_normalized_x=True)["domain_status"] == "outside_strike_mesh"


def test_ssvi_theorem41_42_and_oe31_baseline_dual_audit() -> None:
    bundle, _, _ = fix.generate_family_bundle("F2_COHERENT_SKEW_SSVI", split="DEV", seed=fix.DEV_SEED)
    vrep = val.validate_quote_bundle_and_normalize(bundle)

    s_ssvi = surf.calibrate_ssvi(bundle, enforce_theorem41_42=True)
    assert s_ssvi.status == "ok"
    assert s_ssvi.proof_level == "analytical_sufficient_theorem41_42"
    assert s_ssvi.model_params["theorem41_42_satisfied"]
    assert s_ssvi.no_arbitrage_audit["ok"]
    eval_ssvi = lambda xq, Tq: float(surf.query_surface(s_ssvi, xq, Tq, is_normalized_x=True)["c_norm"])
    assert val.audit_interpolated_cells(
        np.array(s_ssvi.x_grid), np.array([e["T_years"] for e in s_ssvi.expiries]), eval_ssvi, n_sub=4, tol=1e-10
    )["ok"]
    assert val.audit_quote_fit(vrep["normalized_quotes"], eval_ssvi, tol=1e-9)["ok"]

    s_oe31 = surf.calibrate_oe31_baseline(bundle)
    assert s_oe31.status == "ok"
    assert s_oe31.proof_level == "unconstrained_baseline_dense_audited"
    eval_oe31 = lambda xq, Tq: float(surf.query_surface(s_oe31, xq, Tq, is_normalized_x=True)["c_norm"])
    q_oe31 = val.audit_quote_fit(vrep["normalized_quotes"], eval_oe31, tol=1e-9)
    assert 0.0 <= q_oe31["coverage_fraction"] <= 1.0


# --------------------------------------------------------------------------------------
# 4. Complete 2-Underlying Signed Portfolio Stress (INV-1..9 + Edge Cases + Real C++ Binary)
# --------------------------------------------------------------------------------------
def test_signed_2_underlying_portfolio_stress_inv1_to_9_and_edge_cases() -> None:
    pbin = _require_real_pricer()
    pf = bench.run_portfolio_stress_benchmark(pricer_bin=pbin)

    expected_counts = {
        "sticky_strike": (13, 22),
        "sticky_moneyness": (20, 15),
    }
    for mode_name, (exp_ok, exp_inc) in expected_counts.items():
        m = pf["modes"][mode_name]
        assert m["schema_version"] == oe40.SURFACE_BOOK_SCHEMA_VERSION
        assert m["n_joint_scenarios"] == 35
        assert m["n_complete_joint_scenarios"] == exp_ok
        assert m["n_incomplete_joint_scenarios"] == exp_inc
        assert m["n_ok_joint_scenarios"] == exp_ok
        assert m["n_flagged_joint_scenarios"] == 0
        assert len(m["invalidated_scenario_witnesses"]) >= exp_inc
        assert m["all_invariants_passed"], f"{mode_name} invariants failed: {m['invariants_passed']}"
        for i in range(1, 10):
            assert m["invariants_passed"][f"INV-{i}"] is True

    # Shared-variable book LP bounds tighter than naive sum; exact [0, 0] on offsetting pair
    lp_all = pf["book_lp_bounds_all_surface_legs"]
    assert lp_all["ok"]
    assert lp_all["book_width_usd"] < lp_all["naive_width_usd"]
    assert lp_all["book_lo_usd"] - 1e-6 <= lp_all["point_value_usd"] <= lp_all["book_hi_usd"] + 1e-6

    lp_off = pf["book_lp_bounds_offsetting_pair"]
    assert lp_off["ok"]
    assert lp_off["exact_cancellation"] is True
    assert lp_off["book_lo_usd"] == 0.0 and lp_off["book_hi_usd"] == 0.0
    assert lp_off["naive_width_usd"] > 0.0

    # Direct analytic BSM vs C++ bsm_pricer_cli parity
    assert pf["analytic_vs_cpp_max_abs_diff_usd"] < 1e-9

    # Explicit edge cases: price_only, invalid_stressed_surface, outside_surface_support
    ec = pf["edge_cases"]
    assert ec["price_only_base_status"] == "price_only"
    assert ec["price_only_base_value_usd"] is not None
    assert "unusable_vol_shock_unidentified_iv" in ec["price_only_nonzero_vol_statuses"]
    assert "invalid_stressed_surface" in ec["invalid_stressed_surface_statuses"]
    assert ec["outside_surface_support_m10_status"] == "outside_surface_support"
    assert ec["outside_surface_support_m10_value_is_null"] is True


def test_book_v3_roundtrip_reordering_and_re_evaluation_without_external_surfaces(tmp_path: Path) -> None:
    pbin = _require_real_pricer()
    bridge = BatchPricerBridge(pbin)
    raw_book, surfaces_map, smile_reg, _ = bench.build_portfolio_stress_book_and_artifacts("sticky_moneyness")
    book1 = oe40.validate_book(raw_book, smile_slices=smile_reg, surfaces=surfaces_map)

    saved = oe40.save_book(book1, tmp_path / "book_v3.json")
    book2 = oe40.load_book(saved)  # No external surfaces/smile_slices needed!
    assert book2 == book1

    out1 = oe40.evaluate_book(book1, bridge, run_invariants=False)
    out2 = oe40.evaluate_book(book2, bridge, run_invariants=False)
    assert out1.risk_table.equals(out2.risk_table)
    assert out1.scenarios.equals(out2.scenarios)

    # Reversed position order yields identical cross-underlying risk totals
    ser = oe40.serialize_book(book1)
    ser["positions"] = list(reversed(ser["positions"]))
    book_rev = oe40.validate_book(ser)
    out_rev = oe40.evaluate_book(book_rev, bridge, run_invariants=False)
    v1 = float(out1.risk_table.loc[out1.risk_table["scope"] == "CROSS_UNDERLYING_USD", "value_usd"].iloc[0])
    v2 = float(out_rev.risk_table.loc[out_rev.risk_table["scope"] == "CROSS_UNDERLYING_USD", "value_usd"].iloc[0])
    assert abs(v1 - v2) < 1e-10


# --------------------------------------------------------------------------------------
# 5. All 5 Explicit Falsification Traps
# --------------------------------------------------------------------------------------
def test_all_five_falsification_traps_caught() -> None:
    res = bench.run_falsification_traps()
    assert res["n_traps"] == 5
    for name in ("broken_interpolator", "switched_ticker", "stale_digest", "wrong_forward", "dropped_warning"):
        assert res["traps"][name]["caught"] is True, f"Trap {name!r} was not caught: {res['traps'][name]}"
    assert res["all_caught"] is True


# --------------------------------------------------------------------------------------
# 6. End-to-End Benchmark, Offline Explorer HTML & CLI Subcommands
# --------------------------------------------------------------------------------------
def test_benchmark_explorer_offline_html_determinism_and_cli(tmp_path: Path) -> None:
    pbin = _require_real_pricer()
    bm_dir = tmp_path / "bench"
    data = bench.run_benchmark(
        out_dir=bm_dir,
        splits=("DEV",),
        families=("F1_FLAT_BSM", "F2_COHERENT_SKEW_SSVI"),
        pricer_bin=pbin,
        include_f6=True,
        include_special=True,
        include_scaling=False,
        include_portfolio=True,
        include_traps=True,
        n_sub_audit=3,
    )
    assert (bm_dir / "benchmark_summary.json").exists()
    assert (bm_dir / "benchmark_metrics.csv").exists()
    assert (bm_dir / "portfolio_stress_summary.json").exists()
    assert (bm_dir / "falsification_traps.json").exists()
    assert (bm_dir / "empty_infeasible_case.json").exists()
    assert data["qualification_summary"]["DEV"]["CNCS"]["n_dual_qualified"] == 2
    assert data["f6_inconsistency"]["DEV"]["all_strict_blocked"] is True
    assert data["special_benchmarks"]["tiny_exact"]["all_agree_1e8"] is True
    assert data["falsification_traps"]["all_caught"] is True

    # Build explorer twice -> bitwise identical bytes + strict offline assertions
    ui1 = tmp_path / "ui1"
    ui2 = tmp_path / "ui2"
    w1 = explorer.build_explorer(data, ui1)
    w2 = explorer.build_explorer(data, ui2)

    html1 = w1["html"].read_bytes()
    html2 = w2["html"].read_bytes()
    assert html1 == html2, "Explorer HTML must be bitwise deterministic"
    assert w1["data_json"].read_bytes() == w2["data_json"].read_bytes()

    html_text = html1.decode("utf-8")
    # Strict zero external URLs anywhere in HTML
    assert re.search(r"https?://", html_text, re.IGNORECASE) is None, "Explorer HTML must contain ZERO http/https URLs"
    assert "SYNTHETIC OFFLINE DATA" in html_text
    # Okabe-Ito colorblind-safe palette
    for hex_code in ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"):
        assert hex_code in html_text
    # All interactive controls & panels + infeasible/empty states
    for dom_id in (
        "sel-split", "sel-family", "sel-model", "sel-maturity", "sel-strike", "sel-stickiness",
        "svg-quote-fit", "svg-heatmap", "tbl-comparison", "tbl-shocks", "tbl-queries", "inspector-box",
        "F6_DELIBERATE_INCONSISTENCY", "EMPTY_QUERY_CASE",
    ):
        assert dom_id in html_text

    # Embedded JSON parses cleanly and reflects updated OE-80.1 counts (20/15 SM, 13/22 SS)
    m = re.search(r'<script id="oe80-data" type="application/json">(.*?)</script>', html_text, re.DOTALL)
    assert m is not None
    embedded = json.loads(m.group(1))
    assert embedded["schema_version"] == explorer.EXPLORER_SCHEMA_VERSION
    assert embedded["data_provenance"] == "synthetic_offline_only"
    for mode_name, (exp_ok, exp_inc) in (("sticky_strike", (13, 22)), ("sticky_moneyness", (20, 15))):
        pf_m = embedded["portfolio_stress"]["modes"][mode_name]
        assert pf_m["n_complete_joint_scenarios"] == exp_ok
        assert pf_m["n_incomplete_joint_scenarios"] == exp_inc
        assert pf_m["n_joint_scenarios"] == 35
        assert pf_m["n_ok_joint_scenarios"] == exp_ok
        assert pf_m["n_flagged_joint_scenarios"] == 0

    # CLI wiring through oe80_surface.main for explorer & calibrate/query/explain/portfolio
    ui_cli = tmp_path / "ui_cli"
    rc_ui = surf.main(["explorer", "--data-dir", str(bm_dir), "--out", str(ui_cli)])
    assert rc_ui == 0
    assert (ui_cli / "oe80_surface_explorer.html").read_bytes() == html1

    tiny_b, _ = fix.generate_tiny_exact_bundle(seed=fix.DEV_SEED)
    b_path = tmp_path / "tiny_bundle.json"
    s_path = tmp_path / "tiny_surface.json"
    h_path = tmp_path / "tiny_holdings.json"
    b_path.write_text(json.dumps(tiny_b), encoding="utf-8")
    assert surf.main(["calibrate", "--bundle", str(b_path), "--out", str(s_path), "--model", "CNCS"]) == 0
    assert surf.main(["query", "--surface", str(s_path), "--strike", "100", "--T", str(tiny_b["expiries"][0]["T_years"]), "--bounds"]) == 0
    assert surf.main(["explain", "--surface", str(s_path), "--strike", "100", "--T", str(tiny_b["expiries"][0]["T_years"])]) == 0
    h_path.write_text(json.dumps([{"id": "c1", "strike": 100.0, "T": tiny_b["expiries"][0]["T_years"], "option_type": "call", "quantity": 1, "multiplier": 100}]), encoding="utf-8")
    assert surf.main(["portfolio", "--surface", str(s_path), "--holdings", str(h_path)]) == 0


# --------------------------------------------------------------------------------------
# 7. DEF-OE80-IMPL-02 Regression Tests: Forged BoundSurface / PositionSpec (0 Pricer Calls)
# --------------------------------------------------------------------------------------
class _SpyBridge:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, requests, raise_on_error: bool = False):  # type: ignore[no-untyped-def]
        self.calls += 1
        raise AssertionError(f"_SpyBridge.run should never be invoked on forged bindings (called with {len(requests)} reqs)")


def test_forged_bound_surface_split_brain_rejected_with_zero_pricer_calls() -> None:
    raw_book, surfaces_map, smile_reg, _ = bench.build_portfolio_stress_book_and_artifacts("sticky_strike")
    book = oe40.validate_book(raw_book, smile_slices=smile_reg, surfaces=surfaces_map)
    bs = book.bound_surfaces["SYN_A_CNCS_DEV"]

    bad_c = tuple(
        tuple(v + (0.02 if (m == 0 and j == 0) else 0.0) for j, v in enumerate(row))
        for m, row in enumerate(bs.c_grid)
    )

    # (a) dataclasses.replace(bs, c_grid=bad_c) fails immediately in BoundSurface.__post_init__
    with pytest.raises(oe40.SurfaceBindingMismatchError, match="c_grid"):
        dataclasses.replace(bs, c_grid=bad_c)

    # (b) Even bypassing __post_init__ via object.__setattr__ on a forged BookSpec is blocked with 0 pricer calls
    bs_forged = oe40.BoundSurface.from_surface_entry("SYN_A_CNCS_DEV", bs.to_dict())
    object.__setattr__(bs_forged, "c_grid", bad_c)
    forged_positions = tuple(
        dataclasses.replace(p, bound_surface=bs_forged) if p.bound_surface is not None else p
        for p in book.positions
    )
    forged_book = dataclasses.replace(
        book,
        bound_surfaces={"SYN_A_CNCS_DEV": bs_forged},
        positions=forged_positions,
    )
    spy = _SpyBridge()
    with pytest.raises(oe40.SurfaceBindingMismatchError):
        oe40.evaluate_book(forged_book, spy, run_invariants=False)
    assert spy.calls == 0


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("base_curve_status", "outside_bracket_support"),
        ("base_surface_price_usd", 999.99),
        ("vol", 0.55),
        ("base_k", 0.12345),
        ("smile_extrapolated", True),
        ("base_surface_iv_status", "price_only"),
    ],
)
def test_forged_position_surface_metadata_rejected_with_zero_pricer_calls(
    field_name: str, bad_value: object
) -> None:
    raw_book, surfaces_map, smile_reg, _ = bench.build_portfolio_stress_book_and_artifacts("sticky_strike")
    book = oe40.validate_book(raw_book, smile_slices=smile_reg, surfaces=surfaces_map)

    idx_surf = next(i for i, p in enumerate(book.positions) if p.vol_source.startswith("surface:"))
    pos_list = list(book.positions)
    pos_list[idx_surf] = dataclasses.replace(pos_list[idx_surf], **{field_name: bad_value})
    forged_book = dataclasses.replace(book, positions=tuple(pos_list))

    spy = _SpyBridge()
    with pytest.raises(oe40.SurfaceBindingMismatchError):
        oe40.evaluate_book(forged_book, spy, run_invariants=False)
    assert spy.calls == 0


# --------------------------------------------------------------------------------------
# 8. OE-80.1 Stressed Repriced-Mark Cohort Audit & Shift-Aware Knot Audit Regressions
# --------------------------------------------------------------------------------------
def _build_syn_a_butterfly_book(
    strikes=(171.0, 172.0, 173.0),
    option_types=("call", "call", "call"),
    quantities=(1, -2, 1),
    leg_ids=("A_BFLY_LOW", "A_BFLY_MID", "A_BFLY_HIGH"),
    stickiness: str = "sticky_strike",
    include_syn_b: bool = False,
):
    _, surfaces_map, _, surf_a = bench.build_portfolio_stress_book_and_artifacts("sticky_strike")
    e_75 = [e for e in surf_a.expiries if abs(float(e["T_years"]) - 75.0 / 365.0) < 1e-6][0]
    markets = {"SYN_A": {"spot": float(surf_a.spot), "rate": float(e_75["rate"]), "dividend": float(e_75["dividend"])}}
    positions = []
    for lid, K, opt, qty in zip(leg_ids, strikes, option_types, quantities):
        positions.append({
            "id": lid,
            "underlying": "SYN_A",
            "instrument": "option",
            "type": opt,
            "exercise": "european",
            "strike": float(K),
            "expiry": float(e_75["T_years"]),
            "expiry_date": str(e_75["expiry_date"]),
            "quantity": int(qty),
            "multiplier": 100,
            "vol_source": "surface:SYN_A_CNCS_DEV",
            "smile_stickiness": stickiness,
        })
    if include_syn_b:
        markets["SYN_B"] = {"spot": 120.0, "rate": float(e_75["rate"]), "dividend": float(e_75["dividend"])}
        positions.append({
            "id": "B_FLAT_CTRL",
            "underlying": "SYN_B",
            "instrument": "option",
            "type": "call",
            "exercise": "european",
            "strike": 120.0,
            "expiry": float(e_75["T_years"]),
            "quantity": 2,
            "multiplier": 100,
            "vol": 0.24,
            "vol_source": "flat",
            "smile_stickiness": "sticky_strike",
        })
    raw = {
        "schema_version": oe40.SURFACE_BOOK_SCHEMA_VERSION,
        "valuation_label": f"OE80_1_BFLY_{stickiness.upper()}",
        "valuation_date": surf_a.valuation_date,
        "currency": "USD",
        "markets": markets,
        "positions": positions,
    }
    return raw, surfaces_map, surf_a, e_75


def test_butterfly_171_172_173_witness_both_conventions_and_batch_and_roundtrip(tmp_path: Path) -> None:
    pbin = _require_real_pricer()
    bridge = BatchPricerBridge(pbin)

    for stickiness in ("sticky_strike", "sticky_moneyness"):
        raw, smap, _, _ = _build_syn_a_butterfly_book(stickiness=stickiness, include_syn_b=True)
        bk = oe40.validate_book(raw, surfaces=smap)
        out = oe40.evaluate_book(bk, bridge, run_invariants=True)
        assert out.invariants["all_passed"] is True
        assert out.invariants["INV-8"]["passed"] is True
        assert out.invariants["INV-8"]["repriced_scenario_audit"]["ok"] is True

        def _row_state(sp: int, vp: int):
            sub = out.scenario_positions[
                (out.scenario_positions["spot_shock_pct"] == sp)
                & (out.scenario_positions["vol_shock_pts"] == vp)
                & (out.scenario_positions["underlying"] == "SYN_A")
            ]
            return sub

        # Base (0,0) stays ok (butterfly noise ~ -2.79e-9 << tol)
        s00 = _row_state(0, 0)
        assert bool(s00["ok"].all())
        assert abs(float(s00["value_usd"].sum())) < 1e-6

        # (0,+1) and (0,+5) caught under BOTH conventions via repriced_butterfly
        for vp in (1, 5):
            sv = _row_state(0, vp)
            assert not bool(sv["ok"].any())
            assert set(sv["shocked_curve_status"]) == {"invalid_stressed_surface"}
            assert sv["value_usd"].isna().all()
            assert all("repriced_butterfly" in str(r) for r in sv["reason"])
            # Unaffected SYN_B control stays ok!
            sb = out.scenario_positions[
                (out.scenario_positions["spot_shock_pct"] == 0)
                & (out.scenario_positions["vol_shock_pts"] == vp)
                & (out.scenario_positions["underlying"] == "SYN_B")
            ]
            assert bool(sb["ok"].all())
            assert sb["value_usd"].notna().all()

        # (+10,0) and (+10,+5): caught under sticky_strike, valid positive control under sticky_moneyness
        s10_0 = _row_state(10, 0)
        s10_5 = _row_state(10, 5)
        if stickiness == "sticky_strike":
            assert not bool(s10_0["ok"].any())
            assert not bool(s10_5["ok"].any())
            assert all("repriced_butterfly" in str(r) for r in s10_0["reason"])
            assert all("repriced_butterfly" in str(r) for r in s10_5["reason"])
        else:
            assert bool(s10_0["ok"].all())
            assert abs(float(s10_0["value_usd"].sum()) - 11.158227305) < 1e-5
            assert bool(s10_5["ok"].all())
            assert float(s10_5["value_usd"].sum()) > 10.0

        # Direct _evaluate_positions_batch stressed call clears prices AND Greeks
        b_rows = oe40._evaluate_positions_batch(bk, bridge, {"SYN_A": 0, "SYN_B": 0}, {"SYN_A": 5, "SYN_B": 5})
        syn_a_rows = [r for r in b_rows if r["underlying"] == "SYN_A"]
        syn_b_rows = [r for r in b_rows if r["underlying"] == "SYN_B"]
        assert all(not r["ok"] and r["unit_price"] is None and r["unit_delta"] is None and r["delta_usd"] is None for r in syn_a_rows)
        assert all(r["ok"] and r["unit_price"] is not None for r in syn_b_rows)

        # Saved/reloaded oe40.book.v3 round-trip reproduces identical invalidations without external surfaces
        p_v3 = tmp_path / f"bfly_{stickiness}.json"
        oe40.save_book(bk, p_v3)
        bk_rt = oe40.load_book(p_v3)
        out_rt = oe40.evaluate_book(bk_rt, bridge, run_invariants=False)
        assert out_rt.scenarios.equals(out.scenarios)
        assert out_rt.scenario_positions.equals(out.scenario_positions)


def test_butterfly_unequal_spacing_puts_parity_and_order_id_qty_invariance() -> None:
    pbin = _require_real_pricer()
    bridge = BatchPricerBridge(pbin)

    # 1. Alternate unequal strike spacing (170.5, 171.8, 173.5) caught at (0, +5)
    raw_uneq, smap, _, _ = _build_syn_a_butterfly_book(strikes=(170.5, 171.8, 173.5), stickiness="sticky_strike")
    out_u = oe40.evaluate_book(oe40.validate_book(raw_uneq, surfaces=smap), bridge, run_invariants=False)
    su = out_u.scenario_positions[(out_u.scenario_positions["spot_shock_pct"] == 0) & (out_u.scenario_positions["vol_shock_pts"] == 5)]
    assert not bool(su["ok"].any())
    assert all("repriced_butterfly" in str(r) for r in su["reason"])

    # 2. Same 171/172/173 strikes written as European PUTS (via shocked parity) caught identically
    raw_puts, smap, _, _ = _build_syn_a_butterfly_book(option_types=("put", "put", "put"), stickiness="sticky_strike")
    out_p = oe40.evaluate_book(oe40.validate_book(raw_puts, surfaces=smap), bridge, run_invariants=False)
    sp_05 = out_p.scenario_positions[(out_p.scenario_positions["spot_shock_pct"] == 0) & (out_p.scenario_positions["vol_shock_pts"] == 5)]
    assert not bool(sp_05["ok"].any())
    assert all("repriced_butterfly" in str(r) for r in sp_05["reason"])

    # 3. Signed, shuffled, renamed book produces identical invalidation behavior (zero ID/order/qty heuristics)
    raw_orig, smap, _, _ = _build_syn_a_butterfly_book(stickiness="sticky_strike")
    raw_shuf, _, _, _ = _build_syn_a_butterfly_book(
        strikes=(173.0, 171.0, 172.0),
        quantities=(-4, 9, -3),
        leg_ids=("Z_99", "A_01", "M_50"),
        stickiness="sticky_strike",
    )
    out_orig = oe40.evaluate_book(oe40.validate_book(raw_orig, surfaces=smap), bridge, run_invariants=False)
    out_shuf = oe40.evaluate_book(oe40.validate_book(raw_shuf, surfaces=smap), bridge, run_invariants=False)
    inc_orig = sorted(
        (int(r["spot_shock_pct"]), int(r["vol_shock_pts"]))
        for r in out_orig.scenarios[(out_orig.scenarios["scope"] == "joint_total") & (out_orig.scenarios["scenario_status"] == "incomplete")].to_dict(orient="records")
    )
    inc_shuf = sorted(
        (int(r["spot_shock_pct"]), int(r["vol_shock_pts"]))
        for r in out_shuf.scenarios[(out_shuf.scenarios["scope"] == "joint_total") & (out_shuf.scenarios["scenario_status"] == "incomplete")].to_dict(orient="records")
    )
    assert inc_orig == inc_shuf


def test_cache_key_isolation_across_spot_and_convention() -> None:
    pbin = _require_real_pricer()
    bridge = BatchPricerBridge(pbin)
    _, smap, surf_a, e_75 = _build_syn_a_butterfly_book(stickiness="sticky_strike")

    # Single book holding BOTH sticky_strike and sticky_moneyness legs on the SAME SYN_A surface
    raw_mix = {
        "schema_version": oe40.SURFACE_BOOK_SCHEMA_VERSION,
        "valuation_label": "OE80_1_CACHE_ISOLATION",
        "valuation_date": surf_a.valuation_date,
        "currency": "USD",
        "markets": {"SYN_A": {"spot": float(surf_a.spot), "rate": float(e_75["rate"]), "dividend": float(e_75["dividend"])}},
        "positions": [
            {
                "id": "LEG_SS",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": float(round(e_75["F"], 2)),
                "expiry": float(e_75["T_years"]),
                "expiry_date": str(e_75["expiry_date"]),
                "quantity": 1,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": "sticky_strike",
            },
            {
                "id": "LEG_SM",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": float(round(e_75["F"], 2)),
                "expiry": float(e_75["T_years"]),
                "expiry_date": str(e_75["expiry_date"]),
                "quantity": 1,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": "sticky_moneyness",
            },
        ],
    }
    bk = oe40.validate_book(raw_mix, surfaces=smap)
    out = oe40.evaluate_book(bk, bridge, run_invariants=True)
    assert out.invariants["all_passed"] is True

    # At (-10, 0): sticky_strike fails shifted knot slope, while sticky_moneyness stays ok (no cross-convention cache pollution)
    sp_m10 = out.scenario_positions[(out.scenario_positions["spot_shock_pct"] == -10) & (out.scenario_positions["vol_shock_pts"] == 0)]
    r_ss_m10 = sp_m10[sp_m10["id"] == "LEG_SS"].iloc[0]
    r_sm_m10 = sp_m10[sp_m10["id"] == "LEG_SM"].iloc[0]
    assert bool(r_ss_m10["ok"]) is False and r_ss_m10["shocked_curve_status"] == "invalid_stressed_surface"
    assert bool(r_sm_m10["ok"]) is True

    # At (+10, 0): sticky_strike is ok (no cross-spot cache pollution from (-10, 0)!)
    sp_p10 = out.scenario_positions[(out.scenario_positions["spot_shock_pct"] == 10) & (out.scenario_positions["vol_shock_pts"] == 0)]
    r_ss_p10 = sp_p10[sp_p10["id"] == "LEG_SS"].iloc[0]
    assert bool(r_ss_p10["ok"]) is True


def test_post_pricing_cohort_catches_parity_and_calendar_chord_violations() -> None:
    _, smap, surf_a, e_75 = _build_syn_a_butterfly_book(stickiness="sticky_moneyness")
    e_180 = surf_a.expiries[4]
    F75 = float(e_75["F"])
    F180 = float(e_180["F"])

    # 1. Duplicate call/put parity conflict under shock caught by _audit_repriced_surface_cohorts
    raw_par = {
        "schema_version": oe40.SURFACE_BOOK_SCHEMA_VERSION,
        "valuation_label": "OE80_1_PARITY_CONFLICT",
        "valuation_date": surf_a.valuation_date,
        "currency": "USD",
        "markets": {"SYN_A": {"spot": float(surf_a.spot), "rate": float(e_75["rate"]), "dividend": float(e_75["dividend"])}},
        "positions": [
            {"id": "C_ATM", "underlying": "SYN_A", "instrument": "option", "type": "call", "exercise": "european", "strike": round(F75, 2), "expiry": float(e_75["T_years"]), "expiry_date": str(e_75["expiry_date"]), "quantity": 1, "multiplier": 100, "vol_source": "surface:SYN_A_CNCS_DEV", "smile_stickiness": "sticky_moneyness"},
            {"id": "P_ATM", "underlying": "SYN_A", "instrument": "option", "type": "put", "exercise": "european", "strike": round(F75, 2), "expiry": float(e_75["T_years"]), "expiry_date": str(e_75["expiry_date"]), "quantity": 1, "multiplier": 100, "vol_source": "surface:SYN_A_CNCS_DEV", "smile_stickiness": "sticky_moneyness"},
        ],
    }
    bk_par = oe40.validate_book(raw_par, surfaces=smap)

    class _PerturbedPutBridge:
        def run(self, requests, raise_on_error: bool = False):  # type: ignore[no-untyped-def]
            out = []
            for req in requests:
                p = val.bsm_call_price(req["spot"], req["strike"], req["expiry"], req["rate"], req["dividend"], req["vol"]) if req["type"] == "call" else val.bsm_put_price(req["spot"], req["strike"], req["expiry"], req["rate"], req["dividend"], req["vol"])
                if req["type"] == "put" and abs(req["spot"] - surf_a.spot) > 1e-6:
                    p += 0.50  # inject shocked parity conflict
                out.append({"ok": True, "price": p, "delta": 0.5, "gamma": 0.01, "vega": 0.2})
            return out

    b_par = oe40._evaluate_positions_batch(bk_par, _PerturbedPutBridge(), {"SYN_A": 5}, {"SYN_A": 0})
    assert all(not r["ok"] and r["shocked_curve_status"] == "invalid_stressed_surface" and "repriced_parity" in r["shocked_reason"] for r in b_par)

    # 2. Comparable convex-chord calendar dominance violation with changed forward invalidates both T_a and T_b
    raw_cal = {
        "schema_version": oe40.SURFACE_BOOK_SCHEMA_VERSION,
        "valuation_label": "OE80_1_CAL_CHORD",
        "valuation_date": surf_a.valuation_date,
        "currency": "USD",
        "markets": {"SYN_A": {"spot": float(surf_a.spot), "rate": float(e_75["rate"]), "dividend": float(e_75["dividend"])}},
        "positions": [
            {"id": "SHORT_MID", "underlying": "SYN_A", "instrument": "option", "type": "call", "exercise": "european", "strike": round(F75, 2), "expiry": float(e_75["T_years"]), "expiry_date": str(e_75["expiry_date"]), "quantity": 1, "multiplier": 100, "vol_source": "surface:SYN_A_CNCS_DEV", "smile_stickiness": "sticky_moneyness"},
            {"id": "LONG_LO", "underlying": "SYN_A", "instrument": "option", "type": "call", "exercise": "european", "strike": round(0.92 * F180, 2), "expiry": float(e_180["T_years"]), "expiry_date": str(e_180["expiry_date"]), "quantity": 1, "multiplier": 100, "vol_source": "surface:SYN_A_CNCS_DEV", "smile_stickiness": "sticky_moneyness"},
            {"id": "LONG_HI", "underlying": "SYN_A", "instrument": "option", "type": "call", "exercise": "european", "strike": round(1.08 * F180, 2), "expiry": float(e_180["T_years"]), "expiry_date": str(e_180["expiry_date"]), "quantity": 1, "multiplier": 100, "vol_source": "surface:SYN_A_CNCS_DEV", "smile_stickiness": "sticky_moneyness"},
        ],
    }
    bk_cal = oe40.validate_book(raw_cal, surfaces=smap)

    class _InvertedCalBridge:
        def run(self, requests, raise_on_error: bool = False):  # type: ignore[no-untyped-def]
            out = []
            for req in requests:
                p = val.bsm_call_price(req["spot"], req["strike"], req["expiry"], req["rate"], req["dividend"], req["vol"])
                if abs(req["expiry"] - float(e_75["T_years"])) < 1e-6 and abs(req["spot"] - surf_a.spot) > 1e-6:
                    p += 12.0  # force short expiry above longer expiry convex chord
                out.append({"ok": True, "price": p, "delta": 0.5, "gamma": 0.01, "vega": 0.2})
            return out

    b_cal = oe40._evaluate_positions_batch(bk_cal, _InvertedCalBridge(), {"SYN_A": 5}, {"SYN_A": 0})
    assert all(not r["ok"] and r["shocked_curve_status"] == "invalid_stressed_surface" and "repriced_calendar_" in r["shocked_reason"] for r in b_cal)


@pytest.mark.parametrize("bad_price", [float("nan"), float("inf"), None])
def test_nonfinite_or_none_pricer_output_caught_by_cohort_audit_and_invariants(bad_price: object) -> None:
    _, smap, surf_a, e_75 = _build_syn_a_butterfly_book(stickiness="sticky_moneyness")
    raw = {
        "schema_version": oe40.SURFACE_BOOK_SCHEMA_VERSION,
        "valuation_label": "OE80_1_R1_BAD_PRICE",
        "valuation_date": surf_a.valuation_date,
        "currency": "USD",
        "markets": {"SYN_A": {"spot": float(surf_a.spot), "rate": float(e_75["rate"]), "dividend": float(e_75["dividend"])}},
        "positions": [
            {
                "id": "ATM_CALL",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": round(float(e_75["F"]), 2),
                "expiry": float(e_75["T_years"]),
                "expiry_date": str(e_75["expiry_date"]),
                "quantity": 1,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": "sticky_moneyness",
            }
        ],
    }
    bk = oe40.validate_book(raw, surfaces=smap)

    class _BadBridge:
        def run(self, requests, raise_on_error: bool = False):  # type: ignore[no-untyped-def]
            out = []
            for req in requests:
                # Inject bad_price whenever spot is shocked to +10% while base & other spot shocks price normally
                if abs(req["spot"] - 1.10 * surf_a.spot) < 1e-6:
                    out.append({"ok": True, "price": bad_price, "delta": 0.5, "gamma": 0.01, "vega": 0.2})
                else:
                    p = val.bsm_call_price(req["spot"], req["strike"], req["expiry"], req["rate"], req["dividend"], req["vol"])
                    out.append({"ok": True, "price": p, "delta": 0.5, "gamma": 0.01, "vega": 0.2})
            return out

    # 1. Direct _audit_repriced_surface_cohorts catches bad_price on ok=True row
    b_rows = oe40._evaluate_positions_batch(bk, _BadBridge(), {"SYN_A": 10}, {"SYN_A": 0})
    assert b_rows[0]["ok"] is False
    assert b_rows[0]["unit_price"] is None and b_rows[0]["value_usd"] is None
    assert b_rows[0]["shocked_curve_status"] == "invalid_stressed_surface"
    assert "repriced_nonfinite_price" in b_rows[0]["shocked_reason"]

    # 2. Full evaluate_book marks (+10, 0) incomplete with exact_pnl_usd=None and passes INV-5, INV-6, INV-8
    out = oe40.evaluate_book(bk, _BadBridge(), run_invariants=True)
    sc_10_0 = out.scenarios[
        (out.scenarios["scope"] == "joint_total")
        & (out.scenarios["spot_shock_pct"] == 10)
        & (out.scenarios["vol_shock_pts"] == 0)
    ].iloc[0]
    assert sc_10_0["scenario_status"] == "incomplete"
    assert sc_10_0["exact_pnl_usd"] is None or (isinstance(sc_10_0["exact_pnl_usd"], float) and math.isnan(sc_10_0["exact_pnl_usd"]))
    assert out.invariants["INV-5"]["passed"] is True
    assert out.invariants["INV-6"]["passed"] is True
    assert out.invariants["INV-8"]["passed"] is True

    # 3. Direct INV-5 guard rejects raw NaN even if cohort audit were bypassed
    base_rows = oe40._evaluate_positions_batch(bk, _BadBridge(), {"SYN_A": 0}, {"SYN_A": 0})
    _, scen_pos_rows = oe40.run_scenarios(bk, base_rows, _BadBridge())
    scen_pos_nan = copy.deepcopy(scen_pos_rows)
    scen_pos_nan[(10, 0)][0]["value_usd"] = float("nan")
    scen_pos_nan[(10, 0)][0]["ok"] = True
    inv5_nan = oe40._check_inv5_sum_of_legs(bk, scen_pos_nan, _BadBridge())
    assert inv5_nan["passed"] is False


def test_inv6_rejects_tampered_cohort_invalidated_row_with_non_none_price() -> None:
    pbin = _require_real_pricer()
    bridge = BatchPricerBridge(pbin)
    raw, smap, _, _ = _build_syn_a_butterfly_book(stickiness="sticky_strike")
    bk = oe40.validate_book(raw, surfaces=smap)
    base_rows = oe40._evaluate_positions_batch(bk, bridge, {"SYN_A": 0}, {"SYN_A": 0})
    _, scen_pos_rows = oe40.run_scenarios(bk, base_rows, bridge)

    # Confirm clean INV-6 passes first
    assert oe40._check_inv6_model_binding(bk, scen_pos_rows)["passed"] is True

    # Tamper a cohort-invalidated (0, +5) row to retain a non-None unit_price -> INV-6 must fail!
    tampered = copy.deepcopy(scen_pos_rows)
    row_t = tampered[(0, 5)][0]
    assert row_t["shocked_curve_status"] == "invalid_stressed_surface"
    assert row_t["unit_price"] is None
    row_t["unit_price"] = 1.23
    inv6_bad = oe40._check_inv6_model_binding(bk, tampered)
    assert inv6_bad["passed"] is False
    assert inv6_bad["n_status_mismatches"] >= 1
