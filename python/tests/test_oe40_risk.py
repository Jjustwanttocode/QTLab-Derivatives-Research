"""Tests for OE-40 Offline Portfolio Risk and Scenario Engine (``qtlab_research.oe40_risk``)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from qtlab_research import oe40_risk as oe40
from qtlab_research.pricer_bridge import BatchPricerBridge, PersistentPricerBridge

SAMPLE_BOOK_PATH = Path(__file__).resolve().parent / "fixtures" / "oe40_sample_book.json"


@pytest.fixture(scope="module")
def sample_book() -> oe40.BookSpec:
    return oe40.load_book(SAMPLE_BOOK_PATH)


@pytest.fixture(scope="module")
def persistent_bridge(real_pricer):
    with PersistentPricerBridge(real_pricer) as bridge:
        yield bridge


@pytest.fixture(scope="module")
def sample_eval(sample_book, persistent_bridge) -> oe40.OE40Output:
    return oe40.evaluate_book(sample_book, persistent_bridge, run_invariants=True)


def _make_seeded_random_book(seed: int) -> oe40.BookSpec:
    rng = np.random.default_rng(seed)
    s_a = float(round(rng.uniform(80.0, 140.0), 2))
    s_b = float(round(rng.uniform(180.0, 320.0), 2))
    markets = {
        "SYN_A": {"spot": s_a, "rate": float(round(rng.uniform(0.02, 0.06), 4)), "dividend": float(round(rng.uniform(0.0, 0.02), 4))},
        "SYN_B": {"spot": s_b, "rate": float(round(rng.uniform(0.02, 0.06), 4)), "dividend": float(round(rng.uniform(0.0, 0.03), 4))},
    }
    n_pos = int(rng.integers(6, 13))  # <= 12 positions
    positions: List[Dict[str, Any]] = []
    for i in range(n_pos):
        u = "SYN_A" if i % 2 == 0 else "SYN_B"
        spot = markets[u]["spot"]
        if i in (n_pos - 2, n_pos - 1):
            positions.append({
                "id": f"stk_{i}",
                "underlying": u,
                "instrument": "stock",
                "quantity": float(round(rng.uniform(-400.0, 400.0), 2)),
            })
            continue
        opt_type = "call" if rng.random() < 0.5 else "put"
        exercise = "european" if rng.random() < 0.5 else "american"
        strike = float(round(spot * rng.uniform(0.88, 1.12), 2))
        expiry = float(round(rng.uniform(0.08, 0.75), 4))
        vol = float(round(rng.uniform(0.15, 0.40), 4))
        qty = int(rng.choice([-15, -10, -5, -2, 2, 5, 10, 15]))
        pos: Dict[str, Any] = {
            "id": f"opt_{i}",
            "underlying": u,
            "instrument": "option",
            "type": opt_type,
            "exercise": exercise,
            "strike": strike,
            "expiry": expiry,
            "vol": vol,
            "quantity": qty,
            "multiplier": int(rng.choice([10, 50, 100])),
        }
        if exercise == "american":
            pos["steps"] = 500
        positions.append(pos)
    raw = {
        "valuation_label": f"RAND-SEED-{seed}",
        "currency": "USD",
        "markets": markets,
        "positions": positions,
    }
    return oe40.validate_book(raw)


# ======================================================================================
# 1. INV-1 .. INV-5 on sample book and 3 seeded random books (<= 12 positions)
# ======================================================================================
def test_invariants_inv1_to_inv5_on_sample_book(sample_eval):
    inv = sample_eval.invariants
    assert inv["INV-1"]["passed"] is True
    assert inv["INV-1"]["max_pair_abs"] == 0.0
    assert inv["INV-1"]["max_total_rel_A"] <= oe40.INV1_REL_TOL

    assert inv["INV-2"]["passed"] is True
    assert inv["INV-2"]["max_abs_diff"] == 0.0

    assert inv["INV-3"]["passed"] is True
    assert inv["INV-3"]["max_abs_pnl"] == 0.0

    assert inv["INV-4"]["passed"] is True
    assert inv["INV-4"]["n_smooth_positions"] >= 5
    assert inv["INV-4"]["n_nonsmooth_positions"] == 2  # expired + zero_vol

    assert inv["INV-5"]["passed"] is True
    assert inv["INV-5"]["max_rel_A"] <= oe40.INV5_REL_TOL
    assert inv["all_passed"] is True


@pytest.mark.parametrize("seed", [20260401, 20260402, 20260403])
def test_invariants_inv1_to_inv5_on_seeded_random_books(seed, persistent_bridge):
    book = _make_seeded_random_book(seed)
    assert len(book.positions) <= 12
    assert set(book.underlyings) == {"SYN_A", "SYN_B"}
    out = oe40.evaluate_book(book, persistent_bridge, run_invariants=True)
    inv = out.invariants
    assert inv["INV-1"]["passed"] is True and inv["INV-1"]["max_pair_abs"] == 0.0
    assert inv["INV-2"]["passed"] is True and inv["INV-2"]["max_abs_diff"] == 0.0
    assert inv["INV-3"]["passed"] is True and inv["INV-3"]["max_abs_pnl"] == 0.0
    assert inv["INV-4"]["passed"] is True
    assert inv["INV-5"]["passed"] is True
    assert inv["all_passed"] is True

    # Also verify joint_total == sum of isolated_total across both underlyings for all 35 scenarios
    sc = out.scenarios
    jt = sc[sc["scope"] == "joint_total"].set_index(["spot_shock_pct", "vol_shock_pts"])
    iso_a = sc[(sc["scope"] == "isolated_total") & (sc["shocked_underlying"] == "SYN_A")].set_index(["spot_shock_pct", "vol_shock_pts"])
    iso_b = sc[(sc["scope"] == "isolated_total") & (sc["shocked_underlying"] == "SYN_B")].set_index(["spot_shock_pct", "vol_shock_pts"])
    assert len(jt) == 35
    for idx in jt.index:
        tot = float(jt.loc[idx, "exact_pnl_usd"])
        sa = float(iso_a.loc[idx, "exact_pnl_usd"])
        sb = float(iso_b.loc[idx, "exact_pnl_usd"])
        A = abs(sa) + abs(sb) + 1.0
        assert abs(tot - (sa + sb)) <= 1e-12 * A


# ======================================================================================
# 2. Strict schema validation rejections & §7 smile hook placeholder
# ======================================================================================
def _base_valid_raw() -> Dict[str, Any]:
    return json.loads(SAMPLE_BOOK_PATH.read_text(encoding="utf-8"))


def test_schema_rejections_and_smile_hook():
    # Unknown top-level key
    raw = _base_valid_raw()
    raw["extra_field"] = 123
    with pytest.raises(oe40.InvalidBookError, match="unknown top-level"):
        oe40.validate_book(raw)

    # Unknown market key
    raw = _base_valid_raw()
    raw["markets"]["SYN_A"]["borrow_fee"] = 0.01
    with pytest.raises(oe40.InvalidBookError, match="unknown key.*markets"):
        oe40.validate_book(raw)

    # Unknown position key
    raw = _base_valid_raw()
    raw["positions"][0]["desk"] = "vol"
    with pytest.raises(oe40.InvalidBookError, match="unknown key"):
        oe40.validate_book(raw)

    # Non-integer steps (float, bool, out-of-range)
    for bad_steps in (500.5, 500.0, True, "500", 1, 20001):
        raw = _base_valid_raw()
        raw["positions"][1]["steps"] = bad_steps
        with pytest.raises(oe40.InvalidBookError, match="steps"):
            oe40.validate_book(raw)

    # Steps on a European option
    raw = _base_valid_raw()
    raw["positions"][0]["steps"] = 500
    with pytest.raises(oe40.InvalidBookError, match="only allowed for American"):
        oe40.validate_book(raw)

    # Multiplier <= 0 or non-integer
    for bad_mult in (0, -100, 100.5, False):
        raw = _base_valid_raw()
        raw["positions"][0]["multiplier"] = bad_mult
        with pytest.raises(oe40.InvalidBookError, match="multiplier"):
            oe40.validate_book(raw)

    # Missing market for underlying
    raw = _base_valid_raw()
    raw["positions"][0]["underlying"] = "SYN_MISSING"
    with pytest.raises(oe40.InvalidBookError, match="missing from markets"):
        oe40.validate_book(raw)

    # Negative expiry
    raw = _base_valid_raw()
    raw["positions"][0]["expiry"] = -0.01
    with pytest.raises(oe40.InvalidBookError, match="expiry"):
        oe40.validate_book(raw)

    # Negative vol
    raw = _base_valid_raw()
    raw["positions"][0]["vol"] = -0.05
    with pytest.raises(oe40.InvalidBookError, match="vol"):
        oe40.validate_book(raw)

    # Fractional quantity on option rejected; fractional quantity on stock accepted
    raw = _base_valid_raw()
    raw["positions"][0]["quantity"] = 1.5
    with pytest.raises(oe40.InvalidBookError, match="signed integer"):
        oe40.validate_book(raw)

    raw_frac_stock = _base_valid_raw()
    raw_frac_stock["positions"][4]["quantity"] = -350.25
    b_ok = oe40.validate_book(raw_frac_stock)
    assert b_ok.positions[4].quantity == -350.25

    # §7 smile-mark hook: "flat" accepted; "smile:<slice_id>" rejected explicitly until OE-31
    raw_flat = _base_valid_raw()
    raw_flat["positions"][0]["vol_source"] = "flat"
    assert oe40.validate_book(raw_flat).positions[0].vol_source == "flat"

    raw_smile = _base_valid_raw()
    raw_smile["positions"][0]["vol_source"] = "smile:2025-03-19_30d"
    with pytest.raises(oe40.SmileHookDisabledError, match="disabled until OE-31"):
        oe40.validate_book(raw_smile)


# ======================================================================================
# 3. Cross-underlying share-exposure rejection & USD tagging
# ======================================================================================
def test_cross_underlying_share_summation_rejected_and_usd_tagged(sample_eval):
    pos_records = sample_eval.positions.to_dict(orient="records")
    with pytest.raises(ValueError, match="incompatible underlyings"):
        oe40.sum_share_exposure(pos_records, "delta_shares")
    with pytest.raises(ValueError, match="incompatible underlyings"):
        oe40.sum_share_exposure(pos_records, "gamma_shares_per_usd")

    rt = sample_eval.risk_table
    cross = rt[rt["scope"] == "CROSS_UNDERLYING_USD"].iloc[0]
    assert bool(cross["cross_underlying_usd_total"]) is True
    assert pd.isna(cross["delta_shares"])
    assert pd.isna(cross["gamma_shares_per_usd"])
    assert cross["vega_note"] == oe40.VEGA_CROSS_UNDERLYING_NOTE
    assert cross["share_note"] == oe40.SHARE_CROSS_UNDERLYING_NOTE


# ======================================================================================
# 4. All edge & error flags triggered and totals become null
# ======================================================================================
def test_edge_and_failure_flags_trigger_and_null_totals(persistent_bridge):
    # (a) invalid_vol_shock (sigma=0.03 with Delta_sigma=-5), zero_vol_boundary (sigma=0.05 with -5),
    #     expired_position (T=0 at S=K), undefined_greek
    raw_edge = {
        "valuation_label": "EDGE-TEST",
        "currency": "USD",
        "markets": {"SYN_A": {"spot": 100.0, "rate": 0.05, "dividend": 0.0}},
        "positions": [
            {"id": "low_vol", "underlying": "SYN_A", "instrument": "option", "type": "call",
             "exercise": "european", "strike": 100.0, "expiry": 0.25, "vol": 0.03, "quantity": 1, "multiplier": 100},
            {"id": "five_vol", "underlying": "SYN_A", "instrument": "option", "type": "put",
             "exercise": "european", "strike": 100.0, "expiry": 0.25, "vol": 0.05, "quantity": 1, "multiplier": 100},
            {"id": "exp_kink", "underlying": "SYN_A", "instrument": "option", "type": "call",
             "exercise": "european", "strike": 100.0, "expiry": 0.0, "vol": 0.20, "quantity": 1, "multiplier": 100},
        ],
    }
    out_edge = oe40.evaluate_book(oe40.validate_book(raw_edge), persistent_bridge, run_invariants=False)
    pos_by_id = out_edge.positions.set_index("id")
    assert "expired_position" in str(pos_by_id.loc["exp_kink", "flags"])
    assert "undefined_greek" in str(pos_by_id.loc["exp_kink", "flags"])
    assert pd.isna(pos_by_id.loc["exp_kink", "delta_shares"])
    assert pd.isna(pos_by_id.loc["exp_kink", "gamma_shares_per_usd"])

    # Base risk table delta/gamma totals must be null with incomplete_components = 1
    rt_a = out_edge.risk_table[out_edge.risk_table["underlying"] == "SYN_A"].iloc[0]
    assert pd.isna(rt_a["delta_shares"]) and int(rt_a["delta_shares_incomplete"]) == 1
    assert pd.isna(rt_a["gamma_shares_per_usd"]) and int(rt_a["gamma_shares_incomplete"]) == 1

    # Scenario (0%, -5pt): low_vol -> invalid_vol_shock, five_vol -> zero_vol_boundary; exact total is null
    sc = out_edge.scenarios
    s_neg5 = sc[(sc["scope"] == "joint_total") & (sc["spot_shock_pct"] == 0) & (sc["vol_shock_pts"] == -5)].iloc[0]
    assert "invalid_vol_shock" in str(s_neg5["flags"])
    assert "zero_vol_boundary" in str(s_neg5["flags"])
    assert pd.isna(s_neg5["exact_pnl_usd"])
    assert int(s_neg5["exact_pnl_incomplete_components"]) == 1

    # (b) pricing_failure forced through unstable American lattice (|r-q|*sqrt(dt) > sigma/2 => N_stab > 20000)
    raw_fail = {
        "valuation_label": "FAIL-TEST",
        "currency": "USD",
        "markets": {"SYN_A": {"spot": 100.0, "rate": 0.50, "dividend": 0.0}},
        "positions": [
            {"id": "ok_call", "underlying": "SYN_A", "instrument": "option", "type": "call",
             "exercise": "european", "strike": 100.0, "expiry": 1.0, "vol": 0.25, "quantity": 1, "multiplier": 100},
            {"id": "unstable_amer", "underlying": "SYN_A", "instrument": "option", "type": "put",
             "exercise": "american", "strike": 100.0, "expiry": 1.0, "vol": 1e-4, "steps": 500, "quantity": 1, "multiplier": 100},
        ],
    }
    out_fail = oe40.evaluate_book(oe40.validate_book(raw_fail), persistent_bridge, run_invariants=False)
    assert len(out_fail.positions) == 2  # never silently dropped
    p_bad = out_fail.positions.set_index("id").loc["unstable_amer"]
    assert "pricing_failure" in str(p_bad["flags"])
    assert pd.isna(p_bad["value_usd"])
    rt_f = out_fail.risk_table[out_fail.risk_table["scope"] == "CROSS_UNDERLYING_USD"].iloc[0]
    assert pd.isna(rt_f["value_usd"]) and int(rt_f["value_usd_incomplete"]) == 1
    s_up = out_fail.scenarios[(out_fail.scenarios["scope"] == "joint_total") & (out_fail.scenarios["spot_shock_pct"] == 1) & (out_fail.scenarios["vol_shock_pts"] == 0)].iloc[0]
    assert "pricing_failure" in str(s_up["flags"])
    assert pd.isna(s_up["exact_pnl_usd"])

    # (c) invalid_spot flag path validated explicitly
    book_one = oe40.validate_book(raw_edge)
    bad_spot_rows = oe40._evaluate_positions_batch(
        book_one, persistent_bridge, {"SYN_A": 0}, {"SYN_A": 0}, explicit_spot_override={"SYN_A": -1.0}
    )
    assert all("invalid_spot" in r["flags"] and r["value_usd"] is None for r in bad_spot_rows)


# ======================================================================================
# 5. Taylor residual monotonicity (±1%/±1pt corners < ±10%/±5pt corners on sample book)
# ======================================================================================
def test_taylor_residual_monotonicity_on_sample_book(sample_eval):
    jt = sample_eval.scenarios[sample_eval.scenarios["scope"] == "joint_total"].set_index(
        ["spot_shock_pct", "vol_shock_pts"]
    )
    # Every corner (+1/+1 vs +10/+5, +1/-1 vs +10/-5, -1/+1 vs -10/+5, -1/-1 vs -10/-5)
    for s_sign in (-1, 1):
        for v_sign in (-1, 1):
            r_small = abs(float(jt.loc[(1 * s_sign, 1 * v_sign), "residual2_usd"]))
            r_large = abs(float(jt.loc[(10 * s_sign, 5 * v_sign), "residual2_usd"]))
            assert np.isfinite(r_small) and np.isfinite(r_large)
            assert r_small < r_large, f"corner ({s_sign}, {v_sign}): small={r_small} not < large={r_large}"


# ======================================================================================
# 6. Bitwise determinism across 2 runs AND exact Batch vs Persistent bridge parity
# ======================================================================================
def test_bitwise_determinism_and_batch_vs_persistent_parity(tmp_path, real_pricer):
    out_b1 = tmp_path / "batch_1"
    out_b2 = tmp_path / "batch_2"
    out_p1 = tmp_path / "persistent_1"

    assert oe40.main(["--book", str(SAMPLE_BOOK_PATH), "--out", str(out_b1), "--pricer-bin", str(real_pricer), "--bridge", "batch"]) == 0
    assert oe40.main(["--book", str(SAMPLE_BOOK_PATH), "--out", str(out_b2), "--pricer-bin", str(real_pricer), "--bridge", "batch"]) == 0
    assert oe40.main(["--book", str(SAMPLE_BOOK_PATH), "--out", str(out_p1), "--pricer-bin", str(real_pricer), "--bridge", "persistent"]) == 0

    expected_files = [
        "oe40_invariants.json",
        "oe40_positions.csv",
        "oe40_risk_table.csv",
        "oe40_risk_table.md",
        "oe40_scenarios.csv",
    ]
    assert sorted(p.name for p in out_b1.iterdir()) == expected_files
    assert sorted(p.name for p in out_b2.iterdir()) == expected_files
    assert sorted(p.name for p in out_p1.iterdir()) == expected_files

    for fname in expected_files:
        b1 = (out_b1 / fname).read_bytes()
        b2 = (out_b2 / fname).read_bytes()
        p1 = (out_p1 / fname).read_bytes()
        assert b1 == b2, f"non-deterministic across 2 batch runs: {fname}"
        assert b1 == p1, f"BatchPricerBridge != PersistentPricerBridge in {fname}"


# ======================================================================================
# 7. OE-40 §7 Smile-Mark Hook (enabled ONLY when OE-31 slice registry is supplied)
# ======================================================================================
def test_oe40_smile_hook_sticky_strike_vs_moneyness_and_extrapolation(tmp_path, persistent_bridge, real_pricer):
    # Synthetic OE-31 slice registry with one skewed feasible SVI slice and one thin FLAT slice
    registry = {
        "SYN_A_2025-01-08_2025-04-09": {
            "slice_id": "SYN_A_2025-01-08_2025-04-09",
            "ticker": "SYN_A",
            "date": "2025-01-08",
            "expiry": "2025-04-09",
            "spot": 100.0,
            "rate": 0.05,
            "dividend": 0.0,
            "T_years": 0.25,
            "F": 100.0 * np.exp(0.05 * 0.25),
            "k_min": -0.15,
            "k_max": 0.15,
            "feasibility": "feasible",
            "model_selected": "SVI",
            "flat_sigma": 0.36,
            "qtv_params": None,
            "svi_params": {"a": 0.02, "b": 0.10, "rho": -0.5, "m": 0.0, "sigma": 0.15},
        },
        "SYN_A_THIN": {
            "slice_id": "SYN_A_THIN",
            "ticker": "SYN_A",
            "date": "2025-01-08",
            "expiry": "2025-04-09",
            "spot": 100.0,
            "rate": 0.05,
            "dividend": 0.0,
            "T_years": 0.25,
            "F": 100.0 * np.exp(0.05 * 0.25),
            "k_min": -0.05,
            "k_max": 0.05,
            "feasibility": "thin",
            "model_selected": "FLAT",
            "flat_sigma": 0.30,
            "qtv_params": None,
            "svi_params": None,
        },
    }

    raw_smile_book = {
        "valuation_label": "SMILE-HOOK-TEST",
        "currency": "USD",
        "markets": {"SYN_A": {"spot": 100.0, "rate": 0.05, "dividend": 0.0}},
        "positions": [
            {
                "id": "p_sticky_strike", "underlying": "SYN_A", "instrument": "option", "type": "put",
                "exercise": "european", "strike": 95.0, "expiry": 0.25,
                "vol_source": "smile:SYN_A_2025-01-08_2025-04-09", "quantity": 5, "multiplier": 100,
            },
            {
                "id": "p_sticky_moneyness", "underlying": "SYN_A", "instrument": "option", "type": "put",
                "exercise": "european", "strike": 95.0, "expiry": 0.25,
                "vol_source": "smile:SYN_A_2025-01-08_2025-04-09", "smile_stickiness": "sticky_moneyness",
                "quantity": 5, "multiplier": 100,
            },
            {
                "id": "p_extrap_wing", "underlying": "SYN_A", "instrument": "option", "type": "call",
                "exercise": "european", "strike": 130.0, "expiry": 0.25,
                "vol_source": "smile:SYN_A_2025-01-08_2025-04-09", "quantity": 2, "multiplier": 100,
            },
            {
                "id": "p_thin_slice", "underlying": "SYN_A", "instrument": "option", "type": "call",
                "exercise": "european", "strike": 100.0, "expiry": 0.25,
                "vol_source": "smile:SYN_A_THIN", "quantity": 2, "multiplier": 100,
            },
        ],
    }

    # Without smile_slices registry, smile:<slice_id> MUST STILL be rejected!
    with pytest.raises(oe40.SmileHookDisabledError, match="disabled"):
        oe40.validate_book(raw_smile_book)

    # Missing slice_id in provided registry raises InvalidBookError
    bad_id = copy.deepcopy(raw_smile_book)
    bad_id["positions"][0]["vol_source"] = "smile:DOES_NOT_EXIST"
    with pytest.raises(oe40.InvalidBookError, match="not found in smile_slices"):
        oe40.validate_book(bad_id, smile_slices=registry)

    # With registry supplied, validates and evaluates cleanly
    book = oe40.validate_book(raw_smile_book, smile_slices=registry)
    out = oe40.evaluate_book(book, persistent_bridge, run_invariants=True, smile_slices=registry)
    pos = out.positions.set_index("id")
    assert bool(pos.loc["p_sticky_strike", "smile_extrapolated"]) is False
    assert bool(pos.loc["p_sticky_moneyness", "smile_extrapolated"]) is False
    assert bool(pos.loc["p_extrap_wing", "smile_extrapolated"]) is True   # K=130 -> k > k_max=0.15
    assert bool(pos.loc["p_thin_slice", "smile_extrapolated"]) is True    # thin slice -> extrapolated=True

    # Sticky-strike and sticky-moneyness have identical base price, but DIFFER under spot shock (due to negative skew!)
    assert float(pos.loc["p_sticky_strike", "value_usd"]) == float(pos.loc["p_sticky_moneyness", "value_usd"])
    _, scen_pos = oe40.run_scenarios(book, oe40._evaluate_positions_batch(book, persistent_bridge, {"SYN_A": 0}, {"SYN_A": 0}), persistent_bridge, smile_slices=registry)
    row_ss = [r for r in scen_pos[(-10, 0)] if r["id"] == "p_sticky_strike"][0]
    row_sm = [r for r in scen_pos[(-10, 0)] if r["id"] == "p_sticky_moneyness"][0]
    assert row_ss["vol_shocked"] != row_sm["vol_shocked"]
    assert row_ss["value_usd"] != row_sm["value_usd"]

    # Invariants INV-1, INV-2, INV-3, INV-5 pass on smile-marked book
    assert out.invariants["INV-1"]["passed"] is True
    assert out.invariants["INV-2"]["passed"] is True
    assert out.invariants["INV-3"]["passed"] is True
    assert out.invariants["INV-5"]["passed"] is True

    # CLI --smile-slices end-to-end check
    book_p = tmp_path / "smile_book.json"
    reg_p = tmp_path / "slices.json"
    out_p = tmp_path / "cli_out"
    book_p.write_text(json.dumps(raw_smile_book), encoding="utf-8")
    reg_p.write_text(json.dumps(registry), encoding="utf-8")
    assert oe40.main([
        "--book", str(book_p), "--out", str(out_p), "--pricer-bin", str(real_pricer),
        "--bridge", "persistent", "--smile-slices", str(reg_p),
    ]) == 0
    assert (out_p / "oe40_positions.csv").is_file()
