"""OE-60 end-to-end offline release demo verification tests."""

from __future__ import annotations

import json
from pathlib import Path

from qtlab_research import oe60_release_demo as oe60


def test_offline_release_demo_end_to_end_and_bitwise_determinism(real_pricer, tmp_path):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    s1 = oe60.run_offline_demo(out1, pricer_bin=real_pricer)
    s2 = oe60.run_offline_demo(out2, pricer_bin=real_pricer)

    # Strict provenance separation (never claims market result)
    assert s1["data_provenance"] == "synthetic_offline_only"
    assert "SYNTHETIC OFFLINE DEMO ONLY" in s1["synthetic_banner"]
    assert "not be cited as market results" in (out1 / "demo_report.md").read_text(encoding="utf-8").lower()

    # Bitwise determinism across 2 runs on ALL emitted files
    for fname in ("demo_summary.json", "demo_report.md", "oe40_risk_table.md", "oe31_offline_slice_registry.json"):
        b1 = (out1 / fname).read_bytes()
        b2 = (out2 / fname).read_bytes()
        assert b1 == b2, f"{fname} differed across two offline runs"
    assert s1 == s2

    # OE-11 BatchPricerBridge vs PersistentPricerBridge parity
    assert s1["oe11_bridge_parity"]["bitwise_identical"] is True
    assert s1["oe11_bridge_parity"]["batch_vs_persistent_max_abs_diff"] == 0.0

    # OE-10 flagged ambiguous K=108 put + reliable ATM control V1
    named = s1["oe10_iv_quality"]["named_ambiguous_put_K108"]
    ctrl = s1["oe10_iv_quality"]["reliable_atm_control_V1"]
    assert named["identifiability"] == "unidentified"
    assert "EXERCISE_REGION" in named["flags"]
    assert abs(named["raw_iv"] - 0.011281) < 1e-4
    assert ctrl["identifiability"] == "reliable"
    assert ctrl["flags"] == []

    # OE-30 offline chain eligibility + exact row conservation + OE-10 exclusion
    c30 = s1["oe30_chain_eligibility"]
    assert c30["data_provenance"] == "synthetic_fixture"
    assert c30["row_conservation_exact"] is True
    assert c30["rows_loaded"] == c30["rows_retained"] + c30["rows_excluded"]
    assert c30["oe10_iv_unidentified_excluded"] >= 1

    # OE-31 offline smile fit & held-out challenge
    c31 = s1["oe31_smile_fit"]
    assert c31["data_provenance"] == "synthetic_fixture"
    assert c31["slice_counts"]["feasible"] >= 1
    assert {"FLAT", "QTV", "SVI"}.issubset(c31["equal_stock_heldout"].keys())

    # OE-40 / OE-70 portfolio risk + durable smile binding + INV-1..6
    c40 = s1["oe40_portfolio_risk"]
    assert c40["data_provenance"] == "synthetic_fixture"
    assert c40["invariants"]["all_passed"] is True
    for inv_k in ("INV-1", "INV-2", "INV-3", "INV-4", "INV-5", "INV-6"):
        assert c40["invariants"][inv_k] is True
    assert c40["n_scenarios_joint"] == 35
    assert c40["smile_slice_id_used"] in c31["registry_slice_ids"]
    assert c40["base_curve_status"] == "in_support"
    assert c40["valuation_date_verified"] is True
    assert c40["n_base_smile_extrapolated"] == 0
    assert c40["n_shocked_smile_extrapolated_scenarios"] == 0
    assert c40["shocked_extrapolated_position_ids"] == []
    assert c40["model_binding_verified"] is True
    for ex_k in ("spot_-10pct_vol_+5pts", "spot_+10pct_vol_-5pts"):
        ex = c40["extreme_scenarios_all_usd"][ex_k]
        assert ex["scenario_status"] == "ok"
        assert ex["flags"] == ""
        assert ex["n_base_smile_extrapolated"] == 0
        assert ex["n_shocked_smile_extrapolated"] == 0
        assert ex["n_flagged_stress_estimates"] == 0
    demo_md = (out1 / "demo_report.md").read_text(encoding="utf-8")
    assert "INV-6" in demo_md and "base_curve_status = in_support" in demo_md

    # Optional engines reported honestly (either checked or binary_not_supplied)
    opt = s1["optional_engines"]
    for k in ("oe20_fd_reference", "oe50_discrete_div", "oe51_monte_carlo"):
        assert opt[k]["status"] in ("checked", "binary_not_supplied")
    if opt["oe51_monte_carlo"]["status"] == "checked":
        assert opt["oe51_monte_carlo"]["american_rejected_correctly"] is True


def test_compare_cache_writes_strictly_separate_files(real_pricer, tmp_path):
    out_dir = tmp_path / "demo_with_cmp"
    rc = oe60.main([
        "--output-dir", str(out_dir),
        "--pricer-bin", str(real_pricer),
        "--compare-cache",
        "--outputs-root", str(tmp_path / "empty_outputs"),
    ])
    assert rc == 0
    demo = json.loads((out_dir / "demo_summary.json").read_text(encoding="utf-8"))
    emp = json.loads((out_dir / "empirical_cache_summary.json").read_text(encoding="utf-8"))
    assert demo["data_provenance"] == "synthetic_offline_only"
    assert emp["data_provenance"] == "cached_market_outputs_separate"
    assert emp["mixed_with_offline_fixture"] is False
    assert all(v["status"] == "absent" for v in emp["artifacts"].values())
