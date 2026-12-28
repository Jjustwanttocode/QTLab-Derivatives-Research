"""OE-70 Reliability & Falsification Suite for durable smile-slice binding and curve diagnostics.

Covers:
  - Phase 3A RED regression cases (RC6 probe sticky_moneyness silent fallback, shocked extrapolation
    surfacing, cross-underlying/maturity rejection, post-validation caller dict mutation).
  - Independent analytic European BSM cross-check across all 35 scenarios (pure stdlib math.erf, ZERO scipy).
  - Controlled 2-underlying multi-slice fixture (SYN_A T=0.25 QTV + T=0.50 SVI, SYN_B flat).
  - Batch vs Persistent parity, CLI --write-scenario-positions, and position permutation invariance.
  - oe40.book.v2 serialization round trips (with/without external registry, tampered digests/slices).
  - Immutability and pre-pricer enforcement (0 pricer calls on mismatch or forged BookSpec).
  - Exact support boundary semantics (k == k_min, k == k_max, k_min - 1e-9, k_max + 1e-9).
  - Selective shock isolation (joint_underlying & isolated_total only warn on affected underlying).
  - Offsetting P&L == 0.0 still propagating warning flags, counts, and position IDs.
  - Thin/empty/infeasible slices, invalid QTV/SVI params, non-finite inputs, T=0 smile rejection.
  - Shocked w(k) <= 0 (unusable_model_input -> exact_pnl_usd=None, scenario_status="incomplete", NO clamping).
  - Explicit valuation_date vs descriptive valuation_label separation.
  - INV-6 catching silent model drift even when INV-1..5 pass.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from qtlab_research import oe40_risk as oe40
from qtlab_research.pricer_bridge import BatchPricerBridge, PersistentPricerBridge

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
MULTI_SLICE_BOOK_PATH = FIXTURES_DIR / "oe70_multi_slice_book.json"
MULTI_SLICE_REG_PATH = FIXTURES_DIR / "oe70_multi_slice_registry.json"


# --------------------------------------------------------------------------------------
# Pure stdlib analytic European BSM reference (ZERO scipy)
# --------------------------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bsm_european_price(opt_type: str, S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    if T == 0.0:
        return max(S - K, 0.0) if opt_type == "call" else max(K - S, 0.0)
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    if sigma == 0.0:
        fwd_disc = S * disc_q - K * disc_r
        return max(fwd_disc, 0.0) if opt_type == "call" else max(-fwd_disc, 0.0)
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    if opt_type == "call":
        return S * disc_q * _norm_cdf(d1) - K * disc_r * _norm_cdf(d2)
    return K * disc_r * _norm_cdf(-d2) - S * disc_q * _norm_cdf(-d1)


def _make_rc6_probe_registry_and_book() -> Tuple[str, Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """1-contract European call (S=K=100, r=q=0, T=0.25, mult=100, sticky_moneyness)
    with QTV w(k) = 0.01 - 0.02*k + 0.05*k^2 over [-0.05, 0.05]."""
    sid = "SYN_A_2025-01-08_2025-04-09"
    registry = {
        sid: {
            "slice_id": sid,
            "ticker": "SYN_A",
            "date": "2025-01-08",
            "expiry": "2025-04-09",
            "spot": 100.0,
            "rate": 0.0,
            "dividend": 0.0,
            "T_years": 0.25,
            "F": 100.0,
            "k_min": -0.05,
            "k_max": 0.05,
            "feasibility": "feasible",
            "model_selected": "QTV",
            "flat_sigma": 0.20,
            "qtv_params": {"c0": 0.01, "c1": -0.02, "c2": 0.05},
            "svi_params": None,
        }
    }
    raw_book = {
        "valuation_label": "OE70-RC6-PROBE",
        "currency": "USD",
        "markets": {"SYN_A": {"spot": 100.0, "rate": 0.0, "dividend": 0.0}},
        "positions": [
            {
                "id": "p_call_sm",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": 100.0,
                "expiry": 0.25,
                "quantity": 1,
                "multiplier": 100,
                "vol_source": f"smile:{sid}",
                "smile_stickiness": "sticky_moneyness",
            }
        ],
    }
    return sid, registry, raw_book


@pytest.fixture(scope="module")
def persistent_bridge(real_pricer):
    with PersistentPricerBridge(real_pricer) as bridge:
        yield bridge


class _SpyBridge:
    """Fails immediately if any pricer call is attempted when binding verification should block first."""

    def __init__(self) -> None:
        self.calls = 0

    def run(self, reqs, raise_on_error: bool = False):
        self.calls += 1
        raise AssertionError(f"Pricer should not have been called; got {len(reqs)} request(s)")


# ======================================================================================
# 1. Phase 3A RED Regression Proofs (all 4 must pass after Phase 3B)
# ======================================================================================
def test_red_rc6_probe_omitting_smile_slices_preserves_sticky_moneyness_pnl(persistent_bridge):
    """Omitting smile_slices on validated BookSpec MUST still yield +$727.667706..., NOT +$696.618622..."""
    _, registry, raw_book = _make_rc6_probe_registry_and_book()
    book = oe40.validate_book(raw_book, smile_slices=registry)

    out_with = oe40.evaluate_book(book, persistent_bridge, run_invariants=True, smile_slices=registry)
    out_omitted = oe40.evaluate_book(book, persistent_bridge, run_invariants=True)

    sc_with = out_with.scenarios
    row_with = sc_with[(sc_with["scope"] == "joint_total") & (sc_with["spot_shock_pct"] == 10) & (sc_with["vol_shock_pts"] == 0)].iloc[0]
    sc_omit = out_omitted.scenarios
    row_omit = sc_omit[(sc_omit["scope"] == "joint_total") & (sc_omit["spot_shock_pct"] == 10) & (sc_omit["vol_shock_pts"] == 0)].iloc[0]

    assert float(row_with["exact_pnl_usd"]) == pytest.approx(727.6677063148243, abs=1e-6)
    assert float(row_omit["exact_pnl_usd"]) == pytest.approx(float(row_with["exact_pnl_usd"]), abs=1e-12)
    assert out_with.invariants["all_passed"] is True
    assert out_omitted.invariants["all_passed"] is True
    assert out_omitted.invariants["INV-6"]["passed"] is True


def test_red_shocked_extrapolation_surfaces_flags_and_position_id(persistent_bridge):
    """At +10% spot, k = ln(100/110) = -0.0953101798043249 outside [-0.05, 0.05] MUST surface
    'smile_extrapolated' and affected position ID in scenarios and scenario_positions."""
    _, registry, raw_book = _make_rc6_probe_registry_and_book()
    book = oe40.validate_book(raw_book, smile_slices=registry)
    out = oe40.evaluate_book(book, persistent_bridge, run_invariants=True, smile_slices=registry)

    sc = out.scenarios
    row_up = sc[(sc["scope"] == "joint_total") & (sc["spot_shock_pct"] == 10) & (sc["vol_shock_pts"] == 0)].iloc[0]
    assert "smile_extrapolated" in str(row_up["flags"]).split(";")
    assert "p_call_sm" in str(row_up["shocked_smile_extrapolated_ids"]).split(";")
    assert int(row_up["n_shocked_smile_extrapolated"]) == 1
    assert row_up["scenario_status"] == "flagged"

    assert hasattr(out, "scenario_positions")
    sp_df = out.scenario_positions
    sp_row = sp_df[(sp_df["spot_shock_pct"] == 10) & (sp_df["vol_shock_pts"] == 0) & (sp_df["id"] == "p_call_sm")].iloc[0]
    assert float(sp_row["k_shocked"]) == pytest.approx(math.log(100.0 / 110.0), abs=1e-12)
    assert sp_row["shocked_curve_status"] == "outside_support"
    assert "smile_extrapolated" in str(sp_row["flags"]).split(";")


def test_red_cross_underlying_and_cross_maturity_binding_rejected():
    """SYN_B 1-year option linked to SYN_A 0.25-year curve MUST raise InvalidBookError."""
    sid, registry, _ = _make_rc6_probe_registry_and_book()
    bad_book = {
        "valuation_label": "CROSS-MISMATCH",
        "currency": "USD",
        "markets": {
            "SYN_A": {"spot": 100.0, "rate": 0.0, "dividend": 0.0},
            "SYN_B": {"spot": 200.0, "rate": 0.04, "dividend": 0.01},
        },
        "positions": [
            {
                "id": "p_bad",
                "underlying": "SYN_B",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": 200.0,
                "expiry": 1.0,
                "quantity": 1,
                "multiplier": 100,
                "vol_source": f"smile:{sid}",
                "smile_stickiness": "sticky_moneyness",
            }
        ],
    }
    with pytest.raises(oe40.InvalidBookError):
        oe40.validate_book(bad_book, smile_slices=registry)


def test_red_post_validation_caller_mutation_isolated_and_detected(persistent_bridge):
    """Post-validation caller dict mutation MUST NOT alter pricing when omitted,
    and MUST raise SmileBindingMismatchError when passed (before calling pricer)."""
    sid, registry, raw_book = _make_rc6_probe_registry_and_book()
    book = oe40.validate_book(raw_book, smile_slices=registry)

    mutated = copy.deepcopy(registry)
    registry[sid]["qtv_params"]["c1"] = 0.05
    mutated[sid]["qtv_params"]["c1"] = 0.05

    # Omitting smile_slices still uses immutable bound snapshot (+$727.667706...)
    out_omitted = oe40.evaluate_book(book, persistent_bridge, run_invariants=False)
    sc_omit = out_omitted.scenarios
    row_omit = sc_omit[(sc_omit["scope"] == "joint_total") & (sc_omit["spot_shock_pct"] == 10) & (sc_omit["vol_shock_pts"] == 0)].iloc[0]
    assert float(row_omit["exact_pnl_usd"]) == pytest.approx(727.6677063148243, abs=1e-6)

    # Passing mutated dict raises SmileBindingMismatchError BEFORE any pricer call
    spy = _SpyBridge()
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40.evaluate_book(book, spy, run_invariants=False, smile_slices=mutated)  # type: ignore[arg-type]
    assert spy.calls == 0

    # Also verify immutability of BookSpec and BoundSmileSlice mappings
    with pytest.raises(TypeError):
        book.markets["SYN_A"] = oe40.MarketSpec("SYN_A", 99.0, 0.0, 0.0)  # type: ignore[index]
    with pytest.raises(TypeError):
        book.bound_smile_slices[sid] = book.bound_smile_slices[sid]  # type: ignore[index]
    with pytest.raises(TypeError):
        book.bound_smile_slices[sid].qtv_params["c1"] = 0.99  # type: ignore[index]


# ======================================================================================
# 2. Multi-Slice Fixture: Analytic BSM Parity (all 35 scenarios), Selective Isolation,
#    Batch vs Persistent Parity, Permutations, and In-Range vs Crossing Behavior
# ======================================================================================
def test_multi_slice_fixture_analytic_bsm_all_35_scenarios_and_isolation(persistent_bridge):
    registry = oe40.load_smile_slices(MULTI_SLICE_REG_PATH)
    book = oe40.load_book(MULTI_SLICE_BOOK_PATH, smile_slices=registry)
    assert book.valuation_date == "2025-01-08"
    assert book.valuation_date_verified is True
    assert set(book.bound_smile_slices.keys()) == {
        "SYN_A_2025-01-08_2025-04-09",
        "SYN_A_2025-01-08_2025-07-09",
    }

    out_with = oe40.evaluate_book(book, persistent_bridge, run_invariants=True, smile_slices=registry)
    out_omit = oe40.evaluate_book(book, persistent_bridge, run_invariants=True)
    assert out_with.invariants["all_passed"] is True
    assert out_omit.invariants["all_passed"] is True
    for k in ("INV-1", "INV-2", "INV-3", "INV-4", "INV-5", "INV-6"):
        assert out_with.invariants[k]["passed"] is True
        assert out_omit.invariants[k]["passed"] is True

    # Bitwise parity between passing registry vs omitting registry
    pd.testing.assert_frame_equal(out_with.scenarios, out_omit.scenarios)
    pd.testing.assert_frame_equal(out_with.scenario_positions, out_omit.scenario_positions)

    # Independent analytic European BSM cross-check across ALL 35 scenarios for all 3 European smile legs
    pos_map = {p.id: p for p in book.positions}
    sp_df = out_omit.scenario_positions
    for pid in ("syn_a_3m_cross_sm", "syn_a_6m_inrange_sm", "syn_a_6m_short_ss"):
        p = pos_map[pid]
        mkt = book.markets[p.underlying]
        assert p.bound_smile is not None and p.strike is not None and p.expiry is not None and p.option_type is not None
        sub = sp_df[sp_df["id"] == pid]
        assert len(sub) == 35
        for _, row in sub.iterrows():
            sp = int(row["spot_shock_pct"])
            vp = int(row["vol_shock_pts"])
            s_val = mkt.spot if sp == 0 else mkt.spot * (1.0 + sp / 100.0)
            if p.smile_stickiness == "sticky_moneyness":
                f_sh = s_val * math.exp((mkt.rate - mkt.dividend) * p.expiry)
                k_sh = math.log(p.strike / f_sh)
                sig_base, _, _, _ = p.bound_smile.evaluate_at_k(k_sh)
                assert sig_base is not None
            else:
                sig_base = float(p.vol)  # type: ignore[arg-type]
            sig_sh = sig_base + vp / 100.0
            assert float(row["vol_shocked"]) == pytest.approx(sig_sh, abs=1e-14)
            ref_unit = _bsm_european_price(p.option_type, s_val, p.strike, p.expiry, mkt.rate, mkt.dividend, sig_sh)
            assert float(row["unit_price"]) == pytest.approx(ref_unit, abs=1e-9)
            assert float(row["value_usd"]) == pytest.approx(p.notional_units * ref_unit, abs=1e-6)

    # Verify syn_a_6m_inrange_sm stays strictly in_support across ALL 35 scenarios,
    # AND its sticky_moneyness P&L at +10% differs strictly from sticky_strike!
    sub_6m = sp_df[sp_df["id"] == "syn_a_6m_inrange_sm"]
    assert (sub_6m["shocked_curve_status"] == "in_support").all()
    assert (sub_6m["flags"] == "").all()
    row_6m_up = sub_6m[(sub_6m["spot_shock_pct"] == 10) & (sub_6m["vol_shock_pts"] == 0)].iloc[0]
    p6 = pos_map["syn_a_6m_inrange_sm"]
    sticky_strike_up = p6.notional_units * _bsm_european_price(
        "put", 110.0, 100.0, 0.50, 0.04, 0.01, float(p6.vol)  # type: ignore[arg-type]
    )
    assert abs(float(row_6m_up["value_usd"]) - sticky_strike_up) > 50.0  # material >$50 difference!

    # Verify syn_a_3m_cross_sm starts in_support at base and crosses outside_support ONLY at ±10% spot
    sub_3m = sp_df[sp_df["id"] == "syn_a_3m_cross_sm"]
    for _, row in sub_3m.iterrows():
        if abs(int(row["spot_shock_pct"])) == 10:
            assert row["shocked_curve_status"] == "outside_support"
            assert "smile_extrapolated" in str(row["flags"]).split(";")
        else:
            assert row["shocked_curve_status"] == "in_support"
            assert "smile_extrapolated" not in str(row["flags"]).split(";")

    # Verify selective shock isolation at (+10%, 0): ONLY SYN_A and joint/isolated(SYN_A) warn!
    sc = out_omit.scenarios
    sc_10 = sc[(sc["spot_shock_pct"] == 10) & (sc["vol_shock_pts"] == 0)]
    jt = sc_10[sc_10["scope"] == "joint_total"].iloc[0]
    ju_a = sc_10[(sc_10["scope"] == "joint_underlying") & (sc_10["underlying"] == "SYN_A")].iloc[0]
    ju_b = sc_10[(sc_10["scope"] == "joint_underlying") & (sc_10["underlying"] == "SYN_B")].iloc[0]
    iso_a = sc_10[(sc_10["scope"] == "isolated_total") & (sc_10["shocked_underlying"] == "SYN_A")].iloc[0]
    iso_b = sc_10[(sc_10["scope"] == "isolated_total") & (sc_10["shocked_underlying"] == "SYN_B")].iloc[0]

    for flagged_row in (jt, ju_a, iso_a):
        assert int(flagged_row["n_shocked_smile_extrapolated"]) == 1
        assert flagged_row["shocked_smile_extrapolated_ids"] == "syn_a_3m_cross_sm"
        assert "smile_extrapolated" in str(flagged_row["flags"]).split(";")
        assert flagged_row["scenario_status"] == "flagged"

    for clean_row in (ju_b, iso_b):
        assert int(clean_row["n_shocked_smile_extrapolated"]) == 0
        assert clean_row["shocked_smile_extrapolated_ids"] == ""
        assert clean_row["flags"] == ""
        assert clean_row["scenario_status"] == "ok"


def test_multi_slice_batch_vs_persistent_cli_and_permutations(tmp_path, real_pricer):
    out_b = tmp_path / "batch_default"
    out_p = tmp_path / "pers_with_sp"
    assert oe40.main([
        "--book", str(MULTI_SLICE_BOOK_PATH),
        "--smile-slices", str(MULTI_SLICE_REG_PATH),
        "--out", str(out_b),
        "--pricer-bin", str(real_pricer),
        "--bridge", "batch",
    ]) == 0
    assert oe40.main([
        "--book", str(MULTI_SLICE_BOOK_PATH),
        "--smile-slices", str(MULTI_SLICE_REG_PATH),
        "--out", str(out_p),
        "--pricer-bin", str(real_pricer),
        "--bridge", "persistent",
        "--write-scenario-positions",
    ]) == 0

    std_files = [
        "oe40_invariants.json", "oe40_positions.csv", "oe40_risk_table.csv",
        "oe40_risk_table.md", "oe40_scenarios.csv",
    ]
    assert sorted(p.name for p in out_b.iterdir()) == std_files
    assert sorted(p.name for p in out_p.iterdir()) == sorted(std_files + ["oe40_scenario_positions.csv"])
    for fname in std_files:
        assert (out_b / fname).read_bytes() == (out_p / fname).read_bytes()

    # Position permutation invariance
    raw = json.loads(MULTI_SLICE_BOOK_PATH.read_text(encoding="utf-8"))
    reg = oe40.load_smile_slices(MULTI_SLICE_REG_PATH)
    raw_rev = copy.deepcopy(raw)
    raw_rev["positions"] = list(reversed(raw_rev["positions"]))

    b1 = oe40.validate_book(raw, smile_slices=reg)
    b2 = oe40.validate_book(raw_rev, smile_slices=reg)
    with PersistentPricerBridge(real_pricer) as bridge:
        o1 = oe40.evaluate_book(b1, bridge, run_invariants=True)
        o2 = oe40.evaluate_book(b2, bridge, run_invariants=True)

    assert o1.invariants["all_passed"] is True and o2.invariants["all_passed"] is True
    for col in ("value_usd", "delta_usd", "gamma_pnl_1pct_usd", "vega_usd_per_volpt"):
        np.testing.assert_allclose(o1.risk_table[col].to_numpy(dtype=float), o2.risk_table[col].to_numpy(dtype=float), rtol=0, atol=1e-12)
    np.testing.assert_allclose(o1.scenarios["exact_pnl_usd"].to_numpy(dtype=float), o2.scenarios["exact_pnl_usd"].to_numpy(dtype=float), rtol=0, atol=1e-12)
    assert list(o1.scenarios["shocked_smile_extrapolated_ids"]) == list(o2.scenarios["shocked_smile_extrapolated_ids"])
    assert list(o1.scenarios["flags"]) == list(o2.scenarios["flags"])
    assert list(o1.scenarios["scenario_status"]) == list(o2.scenarios["scenario_status"])


# ======================================================================================
# 3. oe40.book.v2 Serialization Round Trips & Tampered Digest Detection
# ======================================================================================
def test_v2_serialization_roundtrip_and_tampering_detection(tmp_path, persistent_bridge):
    reg = oe40.load_smile_slices(MULTI_SLICE_REG_PATH)
    book = oe40.load_book(MULTI_SLICE_BOOK_PATH, smile_slices=reg)

    v2_path = oe40.save_book(book, tmp_path / "bound_book_v2.json")
    raw_v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    assert raw_v2["schema_version"] == oe40.BOOK_SCHEMA_VERSION
    assert set(raw_v2["bound_smile_slices"].keys()) == set(book.bound_smile_slices.keys())
    assert set(raw_v2["bound_smile_digests"].keys()) == set(book.bound_smile_slices.keys())

    # Round trip WITHOUT external registry
    book_rt_no_ext = oe40.load_book(v2_path)
    assert book_rt_no_ext == book
    # Round trip WITH matching external registry
    book_rt_with_ext = oe40.load_book(v2_path, smile_slices=reg)
    assert book_rt_with_ext == book

    out_orig = oe40.evaluate_book(book, persistent_bridge, run_invariants=False)
    out_rt = oe40.evaluate_book(book_rt_no_ext, persistent_bridge, run_invariants=False)
    pd.testing.assert_frame_equal(out_orig.scenarios, out_rt.scenarios)

    # Tampered digest -> SmileBindingMismatchError
    tampered_dig = copy.deepcopy(raw_v2)
    sid0 = sorted(tampered_dig["bound_smile_digests"].keys())[0]
    tampered_dig["bound_smile_digests"][sid0] = "0" * 64
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40.validate_book(tampered_dig)

    # Tampered embedded slice payload (without updating digest) -> SmileBindingMismatchError
    tampered_slice = copy.deepcopy(raw_v2)
    tampered_slice["bound_smile_slices"][sid0]["qtv_params"]["c1"] = 0.01
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40.validate_book(tampered_slice)

    # Conflicting external registry passed alongside valid v2 -> SmileBindingMismatchError
    bad_ext = copy.deepcopy(reg)
    bad_ext[sid0]["qtv_params"]["c1"] = 0.01
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40.validate_book(raw_v2, smile_slices=bad_ext)

    # External registry missing a bound slice -> SmileBindingMismatchError
    missing_ext = copy.deepcopy(reg)
    del missing_ext[sid0]
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40.validate_book(raw_v2, smile_slices=missing_ext)

    # Embedded slices without digests or under v1 -> InvalidBookError
    no_dig = copy.deepcopy(raw_v2)
    del no_dig["bound_smile_digests"]
    with pytest.raises(oe40.InvalidBookError):
        oe40.validate_book(no_dig)
    bad_v1 = copy.deepcopy(raw_v2)
    bad_v1["schema_version"] = "oe40.book.v1"
    with pytest.raises(oe40.InvalidBookError):
        oe40.validate_book(bad_v1)


# ======================================================================================
# 4. Exact Support Boundaries (k == k_min, k == k_max, k_min - 1e-9, k_max + 1e-9)
# ======================================================================================
def test_exact_support_boundary_semantics(persistent_bridge):
    sid, reg, raw_book = _make_rc6_probe_registry_and_book()
    bound = oe40.BoundSmileSlice.from_registry_entry(sid, reg[sid])
    k_min, k_max = bound.k_min, bound.k_max

    # Direct BoundSmileSlice.evaluate_at_k exact boundary tests
    for k_in in (k_min, k_max):
        sig, status, extrap, reason = bound.evaluate_at_k(k_in)
        assert sig is not None and sig > 0.0
        assert status == "in_support" and extrap is False and reason == ""
    for k_out in (k_min - 1e-9, k_max + 1e-9):
        sig, status, extrap, reason = bound.evaluate_at_k(k_out)
        assert sig is not None and sig > 0.0
        assert status == "outside_support" and extrap is True and reason != ""

    # End-to-end through validate_book + evaluate_book using exact strike-derived k_min/k_max
    # (matching OE-31 where k_min = ln(K_min/F), k_max = ln(K_max/F) avoids 1-ULP log(exp(x)) drift)
    reg_exact = copy.deepcopy(reg)
    k_min_ex = math.log(95.0 / 100.0)
    k_max_ex = math.log(105.0 / 100.0)
    reg_exact[sid]["k_min"] = k_min_ex
    reg_exact[sid]["k_max"] = k_max_ex
    cases = [
        ("at_k_min", 95.0, False, "in_support"),
        ("at_k_max", 105.0, False, "in_support"),
        ("below_k_min", 100.0 * math.exp(k_min_ex - 1e-9), True, "outside_support"),
        ("above_k_max", 100.0 * math.exp(k_max_ex + 1e-9), True, "outside_support"),
    ]
    raw_multi = copy.deepcopy(raw_book)
    raw_multi["positions"] = [
        {
            "id": pid, "underlying": "SYN_A", "instrument": "option", "type": "call",
            "exercise": "european", "strike": K, "expiry": 0.25, "quantity": 1, "multiplier": 100,
            "vol_source": f"smile:{sid}", "smile_stickiness": "sticky_strike",
        }
        for pid, K, _, _ in cases
    ]
    book = oe40.validate_book(raw_multi, smile_slices=reg_exact)
    out = oe40.evaluate_book(book, persistent_bridge, run_invariants=False)
    pos = out.positions.set_index("id")
    for pid, _, exp_extrap, exp_status in cases:
        assert bool(pos.loc[pid, "smile_extrapolated"]) is exp_extrap
        assert pos.loc[pid, "base_curve_status"] == exp_status
        has_flag = "smile_extrapolated" in str(pos.loc[pid, "flags"]).split(";")
        assert has_flag is exp_extrap


# ======================================================================================
# 5. Offsetting P&L == 0.0 Still Propagates Warning Flags, Counts, and Position IDs
# ======================================================================================
def test_offsetting_zero_pnl_still_propagates_curve_warnings(persistent_bridge):
    sid, reg, raw_book = _make_rc6_probe_registry_and_book()
    raw_off = copy.deepcopy(raw_book)
    p_short = copy.deepcopy(raw_off["positions"][0])
    p_short["id"] = "p_call_sm_short"
    p_short["quantity"] = -1
    raw_off["positions"].append(p_short)

    book = oe40.validate_book(raw_off, smile_slices=reg)
    out = oe40.evaluate_book(book, persistent_bridge, run_invariants=True)
    assert out.invariants["all_passed"] is True

    sc = out.scenarios
    row_up = sc[(sc["scope"] == "joint_total") & (sc["spot_shock_pct"] == 10) & (sc["vol_shock_pts"] == 0)].iloc[0]
    assert float(row_up["exact_pnl_usd"]) == 0.0
    assert row_up["scenario_status"] == "flagged"
    assert int(row_up["n_shocked_smile_extrapolated"]) == 2
    assert row_up["shocked_smile_extrapolated_ids"] == "p_call_sm;p_call_sm_short"
    assert "smile_extrapolated" in str(row_up["flags"]).split(";")


# ======================================================================================
# 6. Thin Slices, Markdown Warnings, Invalid Slices/Params, Non-Finite Inputs, T=0 Smile
# ======================================================================================
def test_thin_slice_flags_risk_table_and_markdown_warnings(persistent_bridge):
    sid = "SYN_A_THIN_2025-01-08"
    reg = {
        sid: {
            "slice_id": sid, "ticker": "SYN_A", "date": "2025-01-08", "expiry": "2025-04-09",
            "spot": 100.0, "rate": 0.0, "dividend": 0.0, "T_years": 0.25, "F": 100.0,
            "k_min": -0.02, "k_max": 0.02, "feasibility": "thin", "model_selected": "FLAT",
            "flat_sigma": 0.25, "qtv_params": None, "svi_params": None,
        }
    }
    raw = {
        "valuation_label": "THIN-WARN",
        "currency": "USD",
        "markets": {"SYN_A": {"spot": 100.0, "rate": 0.0, "dividend": 0.0}},
        "positions": [
            {
                "id": "p_thin", "underlying": "SYN_A", "instrument": "option", "type": "call",
                "exercise": "european", "strike": 100.0, "expiry": 0.25, "quantity": 1, "multiplier": 100,
                "vol_source": f"smile:{sid}", "smile_stickiness": "sticky_moneyness",
            }
        ],
    }
    book = oe40.validate_book(raw, smile_slices=reg)
    out = oe40.evaluate_book(book, persistent_bridge, run_invariants=True)
    assert out.invariants["all_passed"] is True

    p_row = out.positions.iloc[0]
    assert p_row["base_curve_status"] == "thin_slice"
    assert {"thin_slice", "smile_extrapolated"}.issubset(set(str(p_row["flags"]).split(";")))

    rt_all = out.risk_table[out.risk_table["scope"] == "CROSS_UNDERLYING_USD"].iloc[0]
    assert int(rt_all["n_thin_slice"]) == 1
    assert rt_all["thin_slice_ids"] == "p_thin"
    assert int(rt_all["n_smile_extrapolated"]) == 1
    assert int(rt_all["n_unreliable_marks"]) == 1
    assert rt_all["unreliable_mark_ids"] == "p_thin"

    md = oe40.render_risk_table_markdown(out)
    assert "Mark & Curve Reliability Warnings" in md
    assert "p_thin" in md

    # At +10% spot, thin slice outside support reports thin_slice_outside_support
    sp_up = out.scenario_positions[
        (out.scenario_positions["spot_shock_pct"] == 10) & (out.scenario_positions["vol_shock_pts"] == 0)
    ].iloc[0]
    assert sp_up["shocked_curve_status"] == "thin_slice_outside_support"


def test_validation_rejects_bad_slices_params_dates_and_t0_smile():
    sid, base_reg, base_book = _make_rc6_probe_registry_and_book()

    def _check_bad_slice(mutator):
        r = copy.deepcopy(base_reg)
        mutator(r)
        with pytest.raises(oe40.InvalidBookError):
            oe40.validate_book(base_book, smile_slices=r)

    # Empty / infeasible feasibility
    _check_bad_slice(lambda r: r[sid].__setitem__("feasibility", "empty"))
    _check_bad_slice(lambda r: r[sid].__setitem__("feasibility", "infeasible"))
    # Thin with non-FLAT model
    _check_bad_slice(lambda r: r[sid].__setitem__("feasibility", "thin"))
    # Feasible with k_min >= k_max
    _check_bad_slice(lambda r: r[sid].update({"k_min": 0.05, "k_max": 0.05}))
    _check_bad_slice(lambda r: r[sid].update({"k_min": 0.06, "k_max": 0.05}))
    # Registry key != slice_id
    _check_bad_slice(lambda r: r[sid].__setitem__("slice_id", "WRONG_ID"))
    # Spot / rate / dividend / F mismatch
    _check_bad_slice(lambda r: r[sid].__setitem__("spot", 101.0))
    _check_bad_slice(lambda r: r[sid].__setitem__("rate", 0.05))
    _check_bad_slice(lambda r: r[sid].__setitem__("dividend", 0.02))
    _check_bad_slice(lambda r: r[sid].__setitem__("F", 105.0))
    # ACT/365 date mismatch & expiry <= date
    _check_bad_slice(lambda r: r[sid].__setitem__("expiry", "2025-07-09"))
    _check_bad_slice(lambda r: r[sid].__setitem__("expiry", "2025-01-08"))
    _check_bad_slice(lambda r: r[sid].__setitem__("date", "2025-1-8"))
    # Invalid QTV params (c2 < -1e-12, missing key, NaN, base w(k) <= 0)
    _check_bad_slice(lambda r: r[sid]["qtv_params"].__setitem__("c2", -1e-6))
    _check_bad_slice(lambda r: r[sid]["qtv_params"].__delitem__("c2"))
    _check_bad_slice(lambda r: r[sid]["qtv_params"].__setitem__("c0", float("nan")))
    _check_bad_slice(lambda r: r[sid]["qtv_params"].__setitem__("c0", -0.001))

    # Invalid SVI params (b < 0, |rho| >= 1, sigma <= 0, Lee bound violated, inf)
    def _make_svi_mut(updates):
        def _m(r):
            r[sid]["model_selected"] = "SVI"
            r[sid]["qtv_params"] = None
            svi = {"a": 0.02, "b": 0.1, "rho": -0.4, "m": 0.0, "sigma": 0.1}
            svi.update(updates)
            r[sid]["svi_params"] = svi
        return _m

    _check_bad_slice(_make_svi_mut({"b": -0.01}))
    _check_bad_slice(_make_svi_mut({"rho": 1.0}))
    _check_bad_slice(_make_svi_mut({"rho": -1.0}))
    _check_bad_slice(_make_svi_mut({"sigma": 0.0}))
    _check_bad_slice(_make_svi_mut({"b": 1.5, "rho": -0.5}))  # b*(1+|rho|)=2.25 > 2
    _check_bad_slice(_make_svi_mut({"a": float("inf")}))

    # Explicit vol + vol_source="smile:..." rejected
    b_both = copy.deepcopy(base_book)
    b_both["positions"][0]["vol"] = 0.20
    with pytest.raises(oe40.InvalidBookError, match="explicit 'vol'"):
        oe40.validate_book(b_both, smile_slices=base_reg)

    # vol_source="flat" + sticky_moneyness rejected
    b_flat_sm = copy.deepcopy(base_book)
    b_flat_sm["positions"][0]["vol_source"] = "flat"
    b_flat_sm["positions"][0]["vol"] = 0.20
    with pytest.raises(oe40.InvalidBookError, match="sticky_moneyness"):
        oe40.validate_book(b_flat_sm)

    # T=0 smile rejected, whereas T=0 flat remains accepted
    b_t0_smile = copy.deepcopy(base_book)
    b_t0_smile["positions"][0]["expiry"] = 0.0
    with pytest.raises(oe40.InvalidBookError, match="expiry must be > 0"):
        oe40.validate_book(b_t0_smile, smile_slices=base_reg)

    b_t0_flat = {
        "valuation_label": "T0-FLAT-OK",
        "currency": "USD",
        "markets": {"SYN_A": {"spot": 100.0, "rate": 0.0, "dividend": 0.0}},
        "positions": [
            {
                "id": "p_t0", "underlying": "SYN_A", "instrument": "option", "type": "call",
                "exercise": "european", "strike": 100.0, "expiry": 0.0, "vol": 0.20,
                "quantity": 1, "multiplier": 100,
            }
        ],
    }
    assert oe40.validate_book(b_t0_flat).positions[0].expiry == 0.0

    # Inconsistent slice dates across two slices in one book rejected
    reg_two = oe40.load_smile_slices(MULTI_SLICE_REG_PATH)
    book_two = json.loads(MULTI_SLICE_BOOK_PATH.read_text(encoding="utf-8"))
    del book_two["valuation_date"]
    reg_two["SYN_A_2025-01-08_2025-07-09"]["date"] = "2025-01-09"
    reg_two["SYN_A_2025-01-08_2025-07-09"]["expiry"] = "2025-07-10"
    book_two["positions"][2]["expiry_date"] = "2025-07-10"
    book_two["positions"][3]["expiry_date"] = "2025-07-10"
    with pytest.raises(oe40.InvalidBookError, match="conflicts with earlier bound slice date"):
        oe40.validate_book(book_two, smile_slices=reg_two)


# ======================================================================================
# 7. Shocked w(k) <= 0 -> unusable_model_input, NO Clamping, exact_pnl_usd = None
# ======================================================================================
def test_shocked_non_positive_total_variance_is_unusable_no_clamping(persistent_bridge):
    """QTV w(k) = 0.0025 + 0.05*k (c2=0 >= -1e-12): positive at base k=0 (sigma=0.10),
    negative at +10% spot k=ln(100/110)=-0.09531 -> w(k)=-0.0022655 <= 0.
    MUST NOT clamp w to 1e-12: must emit unusable_model_input and exact_pnl_usd=None."""
    sid = "SYN_A_NEGW_2025-01-08_2025-04-09"
    reg = {
        sid: {
            "slice_id": sid, "ticker": "SYN_A", "date": "2025-01-08", "expiry": "2025-04-09",
            "spot": 100.0, "rate": 0.0, "dividend": 0.0, "T_years": 0.25, "F": 100.0,
            "k_min": -0.02, "k_max": 0.02, "feasibility": "feasible", "model_selected": "QTV",
            "flat_sigma": 0.10, "qtv_params": {"c0": 0.0025, "c1": 0.05, "c2": 0.0}, "svi_params": None,
        }
    }
    raw = {
        "valuation_label": "NEGW-TEST",
        "valuation_date": "2025-01-08",
        "currency": "USD",
        "markets": {"SYN_A": {"spot": 100.0, "rate": 0.0, "dividend": 0.0}},
        "positions": [
            {
                "id": "p_neg_w", "underlying": "SYN_A", "instrument": "option", "type": "call",
                "exercise": "european", "strike": 100.0, "expiry": 0.25, "quantity": 1, "multiplier": 100,
                "vol_source": f"smile:{sid}", "smile_stickiness": "sticky_moneyness",
            },
            {
                "id": "p_clean_stk", "underlying": "SYN_A", "instrument": "stock", "quantity": 10,
            },
        ],
    }
    book = oe40.validate_book(raw, smile_slices=reg)
    out = oe40.evaluate_book(book, persistent_bridge, run_invariants=True)
    assert out.invariants["all_passed"] is True

    sp_up = out.scenario_positions[
        (out.scenario_positions["spot_shock_pct"] == 10)
        & (out.scenario_positions["vol_shock_pts"] == 0)
        & (out.scenario_positions["id"] == "p_neg_w")
    ].iloc[0]
    assert pd.isna(sp_up["vol_shocked"])
    assert pd.isna(sp_up["value_usd"])
    assert sp_up["shocked_curve_status"] == "unusable_model_input"
    assert sp_up["priceable_status"] == "unusable_model_input"
    assert bool(sp_up["ok"]) is False
    assert "unusable_model_input" in str(sp_up["flags"]).split(";")

    sc_up = out.scenarios[
        (out.scenarios["scope"] == "joint_total")
        & (out.scenarios["spot_shock_pct"] == 10)
        & (out.scenarios["vol_shock_pts"] == 0)
    ].iloc[0]
    assert pd.isna(sc_up["exact_pnl_usd"])  # NEVER zero-filled!
    assert sc_up["scenario_status"] == "incomplete"
    assert int(sc_up["n_unusable_model_inputs"]) == 1
    assert sc_up["unusable_model_input_ids"] == "p_neg_w"
    assert "p_neg_w" in str(sc_up["taylor_excluded_ids"]).split(";")
    # Clean stock leg's Taylor remains separate and equals 10 * (+10) = +100.0
    assert float(sc_up["taylor1_pnl_usd"]) == pytest.approx(100.0, abs=1e-12)


# ======================================================================================
# 8. Explicit valuation_date vs Descriptive valuation_label
# ======================================================================================
def test_valuation_date_vs_descriptive_label_semantics():
    sid, reg, raw_book = _make_rc6_probe_registry_and_book()

    # Label that looks like a date MUST NOT mark valuation_date_verified=True
    b_label_only = copy.deepcopy(raw_book)
    b_label_only["valuation_label"] = "2025-01-08"
    book_unv = oe40.validate_book(b_label_only, smile_slices=reg)
    assert book_unv.valuation_date is None
    assert book_unv.valuation_date_verified is False

    # Explicit valuation_date matching slice date marks valuation_date_verified=True
    b_with_date = copy.deepcopy(raw_book)
    b_with_date["valuation_date"] = "2025-01-08"
    book_ver = oe40.validate_book(b_with_date, smile_slices=reg)
    assert book_ver.valuation_date == "2025-01-08"
    assert book_ver.valuation_date_verified is True

    # Explicit valuation_date mismatching slice date raises InvalidBookError
    b_wrong_date = copy.deepcopy(raw_book)
    b_wrong_date["valuation_date"] = "2025-01-09"
    with pytest.raises(oe40.InvalidBookError, match="does not match book valuation_date"):
        oe40.validate_book(b_wrong_date, smile_slices=reg)

    # Malformed ISO date raises InvalidBookError
    for bad_d in ("2025-1-8", "2025-02-30", "2025/01/08", 20250108):
        b_bad = copy.deepcopy(raw_book)
        b_bad["valuation_date"] = bad_d
        with pytest.raises(oe40.InvalidBookError, match="ISO date|calendar date"):
            oe40.validate_book(b_bad, smile_slices=reg)


# ======================================================================================
# 9. Manually Forged BookSpec Rejection & INV-6 Catching Silent Model Drift
# ======================================================================================
def test_manually_forged_bookspec_rejected_before_pricer_call():
    sid, reg, raw_book = _make_rc6_probe_registry_and_book()
    valid_book = oe40.validate_book(raw_book, smile_slices=reg)
    spy = _SpyBridge()

    # Forged PositionSpec with vol_source='smile:...' but bound_smile=None
    forged_pos = oe40.PositionSpec(
        id="p_forged", underlying="SYN_A", instrument="option", quantity=1, multiplier=100,
        option_type="call", exercise="european", strike=100.0, expiry=0.25, vol=0.20,
        vol_source=f"smile:{sid}", smile_stickiness="sticky_moneyness", bound_smile=None,
    )
    forged_book = oe40.BookSpec(
        valuation_label="FORGED", currency="USD", markets=valid_book.markets, positions=(forged_pos,),
    )
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40.evaluate_book(forged_book, spy, run_invariants=False)  # type: ignore[arg-type]
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40._evaluate_positions_batch(forged_book, spy, {"SYN_A": 0}, {"SYN_A": 0})  # type: ignore[arg-type]
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40.run_scenarios(forged_book, [], spy)  # type: ignore[arg-type]
    assert spy.calls == 0

    # Forged BookSpec missing entry in book.bound_smile_slices
    forged_book2 = oe40.BookSpec(
        valuation_label="FORGED2", currency="USD", markets=valid_book.markets,
        positions=valid_book.positions, bound_smile_slices={},
    )
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40.evaluate_book(forged_book2, spy, run_invariants=False)  # type: ignore[arg-type]
    assert spy.calls == 0


def test_inv6_catches_silent_model_drift_when_inv1_to_inv5_pass(persistent_bridge):
    """Demonstrates that sticky-strike fallback satisfies INV-1..5, whereas INV-6 detects the model drift."""
    _, reg, raw_sm = _make_rc6_probe_registry_and_book()
    book_sm = oe40.validate_book(raw_sm, smile_slices=reg)

    # Identical book evaluated with sticky_strike (the RC6 silent-fallback behavior)
    raw_ss = copy.deepcopy(raw_sm)
    raw_ss["positions"][0]["smile_stickiness"] = "sticky_strike"
    book_ss = oe40.validate_book(raw_ss, smile_slices=reg)
    out_ss = oe40.evaluate_book(book_ss, persistent_bridge, run_invariants=True)
    # All structural invariants INV-1..5 pass on sticky-strike fallback!
    for k in ("INV-1", "INV-2", "INV-3", "INV-4", "INV-5"):
        assert out_ss.invariants[k]["passed"] is True

    # Build drifted scenario_pos_rows (from sticky_strike) and check INV-6 against sticky_moneyness book_sm
    base_ss = oe40._evaluate_positions_batch(book_ss, persistent_bridge, {"SYN_A": 0}, {"SYN_A": 0})
    _, drifted_scen_pos = oe40.run_scenarios(book_ss, base_ss, persistent_bridge)

    inv6_drifted = oe40._check_inv6_model_binding(book_sm, drifted_scen_pos, smile_slices=None)
    assert inv6_drifted["passed"] is False
    assert inv6_drifted["n_vol_mismatches"] > 0
    assert inv6_drifted["max_vol_abs_diff"] > 1e-3

    # Whereas genuine sticky_moneyness evaluation passes INV-6 cleanly with 0 diff
    base_sm = oe40._evaluate_positions_batch(book_sm, persistent_bridge, {"SYN_A": 0}, {"SYN_A": 0})
    _, true_scen_pos = oe40.run_scenarios(book_sm, base_sm, persistent_bridge)
    inv6_true = oe40._check_inv6_model_binding(book_sm, true_scen_pos, smile_slices=None)
    assert inv6_true["passed"] is True
    assert inv6_true["n_vol_mismatches"] == 0
    assert inv6_true["max_vol_abs_diff"] == 0.0


# ======================================================================================
# 10. OE-70-CORR-R1 Hardening Regression Tests (DEF-OE70-IMPL-01, -02, -03)
# ======================================================================================
def test_r1_def01_forged_bound_slice_domains_and_base_curve_metadata_rejected_before_pricer(persistent_bridge):
    """DEF-OE70-IMPL-01(a)(b)(c): forged BoundSmileSlice domains, forged base_k/base_curve_status/
    smile_extrapolated/base_curve_reason, _resolve_shocked_position_vol ignoring pos.base_k,
    and INV-6 independent direct bound.evaluate_at_k check."""
    from dataclasses import replace

    sid, reg, raw_book = _make_rc6_probe_registry_and_book()
    valid_book = oe40.validate_book(raw_book, smile_slices=reg)
    valid_pos = valid_book.positions[0]
    valid_bound = valid_pos.bound_smile
    assert valid_bound is not None
    spy = _SpyBridge()

    def _assert_rejected_zero_calls(book_obj: oe40.BookSpec) -> None:
        with pytest.raises(oe40.SmileBindingMismatchError):
            oe40.evaluate_book(book_obj, spy, run_invariants=False)  # type: ignore[arg-type]
        with pytest.raises(oe40.SmileBindingMismatchError):
            oe40._evaluate_positions_batch(book_obj, spy, {"SYN_A": 0}, {"SYN_A": 0})  # type: ignore[arg-type]
        with pytest.raises(oe40.SmileBindingMismatchError):
            oe40.run_scenarios(book_obj, [], spy)  # type: ignore[arg-type]
        assert spy.calls == 0

    # (a) Directly constructed BoundSmileSlice with forged domain violations (bypassing from_registry_entry)
    base_kwargs = valid_bound.canonical_dict()
    bad_slice_variants = [
        {**base_kwargs, "feasibility": "empty"},
        {**base_kwargs, "k_min": 0.05, "k_max": 0.05},
        {**base_kwargs, "k_min": 0.06, "k_max": -0.06},
        {**base_kwargs, "qtv_params": {"c0": 0.01, "c1": -0.02, "c2": -0.1}},
        {
            **base_kwargs,
            "model_selected": "SVI",
            "qtv_params": None,
            "svi_params": {"a": 0.02, "b": -0.1, "rho": -0.4, "m": 0.0, "sigma": 0.1},
        },
        {
            **base_kwargs,
            "model_selected": "SVI",
            "qtv_params": None,
            "svi_params": {"a": 0.02, "b": 1.6, "rho": -0.5, "m": 0.0, "sigma": 0.1},
        },
        {**base_kwargs, "T_years": 0.0},
        {**base_kwargs, "expiry": "2025-07-09"},  # violates ACT/365 vs T_years=0.25
        {**base_kwargs, "F": 120.0},  # inconsistent forward
        {**base_kwargs, "qtv_params": {"c0": float("nan"), "c1": 0.0, "c2": 0.0}},
    ]
    for variant in bad_slice_variants:
        forged_slice = oe40.BoundSmileSlice(**variant)
        forged_pos = replace(valid_pos, bound_smile=forged_slice)
        forged_book = oe40.BookSpec(
            valuation_label="FORGED-DOMAIN",
            currency="USD",
            markets=valid_book.markets,
            positions=(forged_pos,),
            bound_smile_slices={sid: forged_slice},
        )
        _assert_rejected_zero_calls(forged_book)

    # (b) Forged base_k, base_curve_status, smile_extrapolated, base_curve_reason on PositionSpec
    raw_wing = copy.deepcopy(raw_book)
    raw_wing["positions"][0]["strike"] = 120.0  # k > k_max=0.05 -> outside_support
    wing_book = oe40.validate_book(raw_wing, smile_slices=reg)
    wing_pos = wing_book.positions[0]
    assert wing_pos.base_curve_status == "outside_support"
    assert wing_pos.smile_extrapolated is True
    assert wing_pos.base_curve_reason != ""

    for bad_pos in (
        replace(wing_pos, base_k=None),
        replace(wing_pos, base_k=0.0),
        replace(wing_pos, base_k=float("nan")),
        replace(wing_pos, base_curve_status="in_support"),
        replace(wing_pos, smile_extrapolated=False),
        replace(wing_pos, base_curve_reason=""),
    ):
        forged_meta_book = oe40.BookSpec(
            valuation_label="FORGED-META",
            currency="USD",
            markets=wing_book.markets,
            positions=(bad_pos,),
            bound_smile_slices=wing_book.bound_smile_slices,
        )
        _assert_rejected_zero_calls(forged_meta_book)

    # _resolve_shocked_position_vol MUST ignore forged pos.base_k and recompute ln(K / F_base)
    forged_k_pos = replace(wing_pos, base_k=0.0, smile_stickiness="sticky_strike")
    mkt_a = wing_book.markets["SYN_A"]
    v_res, k_res, st_res, ex_res, _, _ = oe40._resolve_shocked_position_vol(forged_k_pos, mkt_a, mkt_a.spot, 0)
    expected_k = math.log(120.0 / 100.0)
    assert k_res == pytest.approx(expected_k, abs=1e-15)
    assert st_res == "outside_support" and ex_res is True
    exp_sig, _, _, _ = valid_bound.evaluate_at_k(expected_k)
    assert v_res == pytest.approx(exp_sig, abs=1e-15)

    # (c) INV-6 independently verifies bound.evaluate_at_k even if _resolve_shocked_position_vol is monkeypatched
    base_sm = oe40._evaluate_positions_batch(valid_book, persistent_bridge, {"SYN_A": 0}, {"SYN_A": 0})
    _, true_scen_pos = oe40.run_scenarios(valid_book, base_sm, persistent_bridge)
    orig_resolver = oe40._resolve_shocked_position_vol
    try:
        def _broken_resolver(*_args, **_kwargs):
            raise AssertionError("INV-6 must evaluate bound.evaluate_at_k directly, not depend on _resolve_shocked_position_vol")
        oe40._resolve_shocked_position_vol = _broken_resolver  # type: ignore[assignment]
        inv6_indep = oe40._check_inv6_model_binding(valid_book, true_scen_pos, smile_slices=None)
        assert inv6_indep["passed"] is True
        assert inv6_indep["n_base_attr_mismatches"] == 0
        assert inv6_indep["n_vol_mismatches"] == 0
    finally:
        oe40._resolve_shocked_position_vol = orig_resolver  # type: ignore[assignment]


def test_r1_def02_forged_stock_and_unreferenced_bound_slices_and_v2_retention():
    """DEF-OE70-IMPL-02(a)(b): forged stock positions rejected before pricer; unreferenced slices in
    book.bound_smile_slices validated & cross-checked; unused embedded v2 slices retained and checked."""
    sid, reg, raw_book = _make_rc6_probe_registry_and_book()
    valid_book = oe40.validate_book(raw_book, smile_slices=reg)
    valid_bound = valid_book.bound_smile_slices[sid]
    spy = _SpyBridge()

    def _assert_rejected_zero_calls(book_obj: oe40.BookSpec, ext=None) -> None:
        with pytest.raises(oe40.SmileBindingMismatchError):
            oe40.evaluate_book(book_obj, spy, run_invariants=False, smile_slices=ext)  # type: ignore[arg-type]
        with pytest.raises(oe40.SmileBindingMismatchError):
            oe40._evaluate_positions_batch(book_obj, spy, {"SYN_A": 0}, {"SYN_A": 0}, smile_slices=ext)  # type: ignore[arg-type]
        with pytest.raises(oe40.SmileBindingMismatchError):
            oe40.run_scenarios(book_obj, [], spy, smile_slices=ext)  # type: ignore[arg-type]
        assert spy.calls == 0

    # (a) Forged stock positions carrying smile metadata
    for bad_stk in (
        oe40.PositionSpec(id="s1", underlying="SYN_A", instrument="stock", quantity=10, multiplier=1, bound_smile=valid_bound),
        oe40.PositionSpec(id="s2", underlying="SYN_A", instrument="stock", quantity=10, multiplier=1, base_k=0.0),
        oe40.PositionSpec(id="s3", underlying="SYN_A", instrument="stock", quantity=10, multiplier=1, vol_source=f"smile:{sid}"),
        oe40.PositionSpec(id="s4", underlying="SYN_A", instrument="stock", quantity=10, multiplier=1, smile_extrapolated=True),
    ):
        forged_stk_book = oe40.BookSpec(
            valuation_label="FORGED-STK",
            currency="USD",
            markets=valid_book.markets,
            positions=(bad_stk,),
        )
        _assert_rejected_zero_calls(forged_stk_book)

    # (b1) Unreferenced slice in book.bound_smile_slices that is domain-invalid or has conflicting date
    clean_stk = oe40.PositionSpec(
        id="s_ok", underlying="SYN_A", instrument="stock", quantity=10, multiplier=1, base_curve_status="not_applicable",
    )
    bad_unref_slice = oe40.BoundSmileSlice(**{**valid_bound.canonical_dict(), "feasibility": "empty"})
    book_bad_unref = oe40.BookSpec(
        valuation_label="BAD-UNREF",
        currency="USD",
        markets=valid_book.markets,
        positions=(clean_stk,),
        bound_smile_slices={sid: bad_unref_slice},
    )
    _assert_rejected_zero_calls(book_bad_unref)

    # Unreferenced slice with conflicting date vs valuation_date or another slice
    other_sid = "SYN_A_2025-01-09_2025-04-10"
    other_date_slice = oe40.BoundSmileSlice.from_registry_entry(
        other_sid,
        {**reg[sid], "slice_id": other_sid, "date": "2025-01-09", "expiry": "2025-04-10"},
    )
    book_date_conflict = oe40.BookSpec(
        valuation_label="DATE-CONFLICT-UNREF",
        currency="USD",
        markets=valid_book.markets,
        positions=valid_book.positions,
        bound_smile_slices={sid: valid_bound, other_sid: other_date_slice},
    )
    _assert_rejected_zero_calls(book_date_conflict)

    # Valid unreferenced slice checked against external smile_slices (missing or mutated -> rejected)
    book_valid_unref = oe40.BookSpec(
        valuation_label="VALID-UNREF",
        currency="USD",
        markets=valid_book.markets,
        positions=(clean_stk,),
        bound_smile_slices={sid: valid_bound},
    )
    _assert_rejected_zero_calls(book_valid_unref, ext={})
    mut_reg = copy.deepcopy(reg)
    mut_reg[sid]["qtv_params"]["c1"] = 0.05
    _assert_rejected_zero_calls(book_valid_unref, ext=mut_reg)

    # (b2) Unused embedded v2 slice is retained by validate_book and cross-checked against external smile_slices
    multi_reg = oe40.load_smile_slices(MULTI_SLICE_REG_PATH)
    sid_3m = "SYN_A_2025-01-08_2025-04-09"
    sid_6m = "SYN_A_2025-01-08_2025-07-09"
    bound_3m = oe40.BoundSmileSlice.from_registry_entry(sid_3m, multi_reg[sid_3m])
    bound_6m = oe40.BoundSmileSlice.from_registry_entry(sid_6m, multi_reg[sid_6m])
    raw_v2_extra = {
        "schema_version": oe40.BOOK_SCHEMA_VERSION,
        "valuation_label": "V2-UNUSED-SLICE",
        "valuation_date": "2025-01-08",
        "currency": "USD",
        "markets": {"SYN_A": {"spot": 100.0, "rate": 0.04, "dividend": 0.01}},
        "positions": [
            {
                "id": "p_3m_only", "underlying": "SYN_A", "instrument": "option", "type": "call",
                "exercise": "european", "strike": 100.0, "expiry": 0.25, "expiry_date": "2025-04-09",
                "quantity": 1, "multiplier": 100, "vol_source": f"smile:{sid_3m}", "smile_stickiness": "sticky_moneyness",
            }
        ],
        "bound_smile_slices": {sid_3m: bound_3m.to_dict(), sid_6m: bound_6m.to_dict()},
        "bound_smile_digests": {sid_3m: bound_3m.sha256, sid_6m: bound_6m.sha256},
    }
    book_v2_retained = oe40.validate_book(raw_v2_extra)
    assert set(book_v2_retained.bound_smile_slices.keys()) == {sid_3m, sid_6m}
    assert set(oe40.serialize_book(book_v2_retained)["bound_smile_slices"].keys()) == {sid_3m, sid_6m}
    # Matching full external registry passes
    assert set(oe40.validate_book(raw_v2_extra, smile_slices=multi_reg).bound_smile_slices.keys()) == {sid_3m, sid_6m}
    # External registry omitting or mutating the unused 6m slice raises SmileBindingMismatchError
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40.validate_book(raw_v2_extra, smile_slices={sid_3m: multi_reg[sid_3m]})
    mut_multi = copy.deepcopy(multi_reg)
    mut_multi[sid_6m]["svi_params"]["rho"] = -0.20
    with pytest.raises(oe40.SmileBindingMismatchError):
        oe40.validate_book(raw_v2_extra, smile_slices=mut_multi)


def test_r1_def03_evaluate_at_k_guards_zero_T_nonfinite_and_missing_params():
    """DEF-OE70-IMPL-03: direct BoundSmileSlice.evaluate_at_k returns (None, 'unusable_model_input', True, ...)
    without raising ZeroDivisionError, AssertionError, KeyError, or TypeError."""
    _, reg, _ = _make_rc6_probe_registry_and_book()
    base = reg["SYN_A_2025-01-08_2025-04-09"]

    bad_cases = [
        # T_years == 0.0, < 0, NaN
        oe40.BoundSmileSlice(**{**base, "T_years": 0.0}),
        oe40.BoundSmileSlice(**{**base, "T_years": -0.25}),
        oe40.BoundSmileSlice(**{**base, "T_years": float("nan")}),
        # Non-finite support bounds
        oe40.BoundSmileSlice(**{**base, "k_min": float("nan")}),
        oe40.BoundSmileSlice(**{**base, "k_max": float("inf")}),
        # Missing/invalid FLAT sigma
        oe40.BoundSmileSlice(**{**base, "model_selected": "FLAT", "flat_sigma": None, "qtv_params": None}),
        oe40.BoundSmileSlice(**{**base, "model_selected": "FLAT", "flat_sigma": 0.0, "qtv_params": None}),
        # Missing/incomplete/non-finite QTV params
        oe40.BoundSmileSlice(**{**base, "model_selected": "QTV", "qtv_params": None}),
        oe40.BoundSmileSlice(**{**base, "model_selected": "QTV", "qtv_params": {"c0": 0.01, "c1": 0.0}}),
        oe40.BoundSmileSlice(**{**base, "model_selected": "QTV", "qtv_params": {"c0": 0.01, "c1": float("nan"), "c2": 0.05}}),
        # Missing/incomplete/non-finite SVI params
        oe40.BoundSmileSlice(**{**base, "model_selected": "SVI", "qtv_params": None, "svi_params": None}),
        oe40.BoundSmileSlice(**{**base, "model_selected": "SVI", "qtv_params": None, "svi_params": {"a": 0.02, "b": 0.1, "rho": -0.3, "m": 0.0}}),
        oe40.BoundSmileSlice(**{**base, "model_selected": "SVI", "qtv_params": None, "svi_params": {"a": 0.02, "b": float("inf"), "rho": -0.3, "m": 0.0, "sigma": 0.1}}),
    ]
    for s in bad_cases:
        sig, status, extrap, reason = s.evaluate_at_k(0.0)
        assert sig is None
        assert status == "unusable_model_input"
        assert extrap is True
        assert isinstance(reason, str) and len(reason) > 0
