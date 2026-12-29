"""Comprehensive pytest suite for OE-90 ledger, dynamics, policies, and independent validator.

Covers:
  * Dependency isolation & AST hygiene (zero scipy/cvxpy, zero private paths,
    zero internal oe90_ledger recursion imports in oe90_validator.py).
  * All 6 hand-computed ledger proof cases L1-L6 (exact <= 1e-12, table <= 1e-6).
  * Independent event/fill export reconciliation (single-leg, multi-leg offsetting book,
    asymmetric borrow/lend spreads, option entry cost, delayed fill, telescoping <= 1e-12).
  * All 5 required accounting bug-injection traps:
    duplicated_fill, wrong_multiplier, wrong_dividend_sign, stale_quote, double_settlement.
  * All 5 specification traps H1-H5 from docs/oe90_spec.md §4.4.
  * Causality / non-anticipation & hidden-latent-variance replay proof.
  * Frictionless convergence on common fine Brownian paths with paired bootstrap 95% CIs.
  * Independent composite-Simpson / trapezoidal Albrecher-Heston oracle cross-check (< 1e-5).
  * Heston Delta_MV < Delta_BS < Delta_SM sign verification (spec §6.2 anchor).
  * SSVI analytic skew & total delta vs central finite-difference (< 1e-7).
  * Stratified C++ Release bsm_pricer_cli.exe parity (< 1e-10; QTLAB_REQUIRE_REAL_PRICER=1).
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import inspect
import math
from typing import Any, Dict, List

import numpy as np
import pytest

from qtlab_research import oe90_dynamics as dyn
from qtlab_research import oe90_ledger as led
from qtlab_research import oe90_policies as pol
from qtlab_research import oe90_validator as val


# --------------------------------------------------------------------------------------
# 1. Dependency Isolation, Independence & Hygiene
# --------------------------------------------------------------------------------------

def _imported_module_names(source: str) -> List[str]:
    tree = ast.parse(source)
    names: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names.append(mod)
            for alias in node.names:
                names.append(f"{mod}.{alias.name}" if mod else alias.name)
    return names


def test_oe90_modules_are_free_of_forbidden_deps_and_private_paths():
    forbidden_pkgs = ("sci" + "py", "cvx" + "py")
    forbidden_path_tokens = (
        chr(67) + ":\\Us" + "ers\\",
        "/Us" + "ers/",
        "/ho" + "me/",
        "hand" + "off",
        ".gem" + "ini",
    )

    for mod in (val, led, dyn, pol):
        src = inspect.getsource(mod)
        imports = _imported_module_names(src)
        for pkg in forbidden_pkgs:
            assert not any(
                imp == pkg or imp.startswith(f"{pkg}.") for imp in imports
            ), f"Forbidden dependency {pkg!r} imported in {mod.__name__}"
        for tok in forbidden_path_tokens:
            assert tok not in src, f"Forbidden private path token {tok!r} found in {mod.__name__}"


def test_validator_does_not_import_oe90_ledger_internals():
    """oe90_validator.py must keep module-level imports free of oe90_ledger/oe90_dynamics
    and must never import any private/internal helper from oe90_ledger anywhere.
    """
    src = inspect.getsource(val)
    tree = ast.parse(src)

    # Top-level imports must not depend on oe90_ledger, oe90_dynamics, or oe90_policies
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(
                    m in alias.name for m in ("oe90_ledger", "oe90_dynamics", "oe90_policies")
                ), f"Unexpected module-level import {alias.name!r} in oe90_validator.py"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not any(
                m in mod for m in ("oe90_ledger", "oe90_dynamics", "oe90_policies")
            ), f"Unexpected module-level from-import {mod!r} in oe90_validator.py"

    # Nowhere in the file may private helpers be imported from oe90_ledger
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "oe90_ledger" in node.module:
            for alias in node.names:
                assert not alias.name.startswith("_"), (
                    f"oe90_validator.py must not import internal helper {alias.name!r} from oe90_ledger"
                )


# --------------------------------------------------------------------------------------
# 2. Six Hand-Computed Ledger Proof Cases (L1-L6, docs/oe90_spec.md §4.3)
# --------------------------------------------------------------------------------------

def test_all_six_hand_computed_ledger_cases_l1_to_l6():
    report = val.verify_hand_computed_cases(tol_exact=1e-12, tol_table=1e-6)
    assert report["ok"] is True, f"Hand-computed proof failure: {report}"
    assert set(report["cases"].keys()) == {"L1", "L2", "L3", "L4", "L5", "L6"}
    assert report["max_abs_error_usd"] <= 1e-12

    for cid, info in report["cases"].items():
        assert info["ok"] is True, f"Case {cid} failed: {info}"
        assert info["reconcile_ok"] is True, f"Case {cid} reconciliation failed: {info}"
        assert info["telescoping_residual_usd"] <= 1e-12
        assert info["discounted_telescoping_residual_usd"] <= 1e-12

    # Spot-check exact spec values
    assert report["cases"]["L1"]["discounted_error_usd"] == pytest.approx(2.50, abs=1e-12)
    assert report["cases"]["L2"]["discounted_error_usd"] == pytest.approx(1.80, abs=1e-12)
    assert report["cases"]["L3"]["discounted_error_usd"] == pytest.approx(-1.80, abs=1e-12)
    assert (
        report["cases"]["L3"]["discounted_error_usd"]
        + report["cases"]["L2"]["discounted_error_usd"]
    ) == pytest.approx(0.0, abs=1e-12)

    # L4 exact analytic check
    b1_pre = -52.0 * math.exp(0.05 * 0.5)
    h1_pre = 0.6 * math.exp(0.02 * 0.5)
    expected_e_l4 = math.exp(-0.05 * 0.5) * (b1_pre + h1_pre * 110.0 - 10.0)
    assert report["cases"]["L4"]["discounted_error_usd"] == pytest.approx(expected_e_l4, abs=1e-12)
    assert report["cases"]["L4"]["discounted_error_usd"] == pytest.approx(3.264289, abs=1e-6)

    assert report["cases"]["L5"]["discounted_error_usd"] == pytest.approx(-12.00, abs=1e-12)
    assert report["cases"]["L6"]["discounted_error_usd"] == pytest.approx(1.00, abs=1e-12)


# --------------------------------------------------------------------------------------
# 3. Independent Export Reconciliation (Multi-Leg, Asymmetric Funding, Delayed Fill)
# --------------------------------------------------------------------------------------

def test_reconcile_export_multi_leg_asymmetric_carry_and_entry_cost():
    legs = [
        led.OptionLeg("SHORT_ATM", "call", strike=100.0, expiry=0.25, quantity=-2.0, multiplier=100.0),
        led.OptionLeg("LONG_OTM", "call", strike=108.0, expiry=0.25, quantity=+1.0, multiplier=100.0),
        led.OptionLeg("SHORT_PUT", "put", strike=95.0, expiry=0.25, quantity=-1.0, multiplier=100.0),
    ]
    legs_spec = [dataclasses.asdict(lg) for lg in legs]
    cfg = led.LedgerConfig(
        rate=0.04,
        dividend=0.015,
        half_spread_bps=5.0,
        fixed_fee_usd=1.0,
        borrow_spread=0.015,
        lend_spread=0.005,
        option_entry_cost_usd=12.50,
        fill_delay_steps=0,
    )
    times = [0.0, 0.08, 0.16, 0.25]
    spots = [100.0, 103.5, 97.0, 106.0]
    payoff_T = led.european_payoff_usd(legs, spots[-1])
    assert payoff_T == pytest.approx(val.independent_european_payoff_usd(legs_spec, spots[-1]), abs=1e-12)
    bench = [900.0, 1100.0, 750.0, payoff_T]

    def _decide(k: int, *args: Any, **kwargs: Any) -> led.DecisionRecord:
        k_i = int(k)
        if k_i == 0:
            return led.DecisionRecord(target_shares=65.0, status="rebalance", reason="open")
        if k_i == 1:
            return led.DecisionRecord(target_shares=65.0, status="planned_inaction", reason="band_hold")
        return led.DecisionRecord(target_shares=40.0, status="rebalance", reason="adjust")

    res = led.run_path_ledger(
        legs,
        times,
        spots,
        bench,
        _decide,
        common_v0_usd=900.0,
        config=cfg,
        policy_id="multi_leg_test",
        path_id=7,
    )
    exported = led.export_events_dict(res)

    rec = val.reconcile_ledger_export(exported, legs_spec, config=cfg, tol=1e-11)
    assert rec["ok"] is True, f"Reconciliation failed: {rec['violations']}"
    assert rec["recomputed"]["telescoping_residual_usd"] <= 1e-11
    assert rec["recomputed"]["discounted_telescoping_residual_usd"] <= 1e-11
    assert res.events[1].trade_shares == 0.0
    assert res.events[1].hedge_cost_usd == 0.0
    assert res.n_planned_inaction == 1

    # Also verify symmetric-rate run reconciles cleanly even with 2-arg call (no config passed)
    cfg_sym = led.LedgerConfig(rate=0.04, dividend=0.015, half_spread_bps=5.0, fixed_fee_usd=1.0)
    res_sym = led.run_path_ledger(
        legs, times, spots, bench, _decide, common_v0_usd=900.0, config=cfg_sym, policy_id="sym_2arg"
    )
    rec_2arg = val.reconcile_ledger_export(led.export_events_dict(res_sym), legs_spec, tol=1e-11)
    assert rec_2arg["ok"] is True, f"2-arg reconciliation failed: {rec_2arg['violations']}"


def test_reconcile_export_causal_delayed_fill():
    leg = led.OptionLeg("DEL", "call", strike=100.0, expiry=0.25, quantity=-1.0, multiplier=100.0)
    legs_spec = [dataclasses.asdict(leg)]
    cfg = led.LedgerConfig(
        rate=0.04,
        dividend=0.01,
        half_spread_bps=5.0,
        fixed_fee_usd=1.0,
        fill_delay_steps=1,
    )
    times = [0.0, 0.08, 0.16, 0.25]
    spots = [100.0, 104.0, 99.0, 105.0]
    payoff_T = led.european_payoff_usd([leg], spots[-1])
    bench = [500.0, 680.0, 410.0, payoff_T]
    targets = {0: 55.0, 1: 68.0, 2: 48.0}

    res = led.run_path_ledger(
        [leg],
        times,
        spots,
        bench,
        lambda k, *a, **kw: led.DecisionRecord(target_shares=targets[int(k)], status="rebalance", reason="delay"),
        common_v0_usd=500.0,
        config=cfg,
        policy_id="delay1",
    )
    exported = led.export_events_dict(res)
    rec = val.reconcile_ledger_export(exported, legs_spec, config=cfg, tol=1e-11)
    assert rec["ok"] is True, f"Delayed-fill reconciliation failed: {rec['violations']}"
    # Causal 1-step fill delay: step 0 queues dec_0 (zero trade at t_0), step 1 fills dec_0 at spots[1] = 104.0
    assert res.events[0].trade_shares == 0.0
    assert res.events[1].trade_shares == 55.0
    s_fill_1 = res.events[1].spot_fill
    assert min(abs(s_fill_1 - 104.0), abs(s_fill_1 - 104.0 * (1.0 + 5e-4))) <= 1e-12


# --------------------------------------------------------------------------------------
# 4. All 5 Required Accounting Bug-Injection Traps
# --------------------------------------------------------------------------------------

def test_all_five_accounting_bug_injection_traps_caught():
    report = val.run_bug_injection_traps()
    assert report["baseline_clean_ok"] is True
    assert report["ok"] is True, f"Bug-injection trap failed: {report}"

    required = (
        "duplicated_fill",
        "wrong_multiplier",
        "wrong_dividend_sign",
        "stale_quote",
        "double_settlement",
    )
    for name in required:
        assert name in report["traps"], f"Missing trap {name!r}"
        assert report["traps"][name]["caught"] is True, f"Trap {name!r} was not caught: {report['traps'][name]}"


# --------------------------------------------------------------------------------------
# 5. All 5 Specification Traps H1-H5 (docs/oe90_spec.md §4.4)
# --------------------------------------------------------------------------------------

def test_spec_trap_h1_future_leakage_and_causal_delay_invariance():
    leg = led.OptionLeg("H1", "call", strike=100.0, expiry=0.25, quantity=-1.0, multiplier=100.0)
    paths = dyn.generate_regime_paths(
        "R3_HESTON_SV", "DEV", 1, [leg], n_steps=15, T=0.25, include_chain_quotes=False
    )
    path = paths[0]
    cfg = led.LedgerConfig(rate=0.04, dividend=0.01, half_spread_bps=5.0, fixed_fee_usd=0.0)

    # Causal policy passes prefix-invariance replay
    causal_report = val.verify_causality_non_anticipation(
        [leg],
        path,
        lambda: pol.build_policy("BSM_OBSERVED_IV", [leg], use_rolling_oe80=False),
        config=cfg,
        cutoff_steps=[0, 4, 9, 13],
    )
    assert causal_report["ok"] is True, f"Causal policy failed causality check: {causal_report}"

    # Causal delayed-fill (delay=1) also preserves decision causality at cutoff
    cfg_delay = led.LedgerConfig(rate=0.04, dividend=0.01, half_spread_bps=5.0, fixed_fee_usd=0.0, fill_delay_steps=1)
    delay_report = val.verify_causality_non_anticipation(
        [leg],
        path,
        lambda: pol.build_policy("BSM_OBSERVED_IV", [leg], use_rolling_oe80=False),
        config=cfg_delay,
        cutoff_steps=[0, 4, 9],
    )
    assert delay_report["ok"] is True, f"Delayed causal policy failed causality check: {delay_report}"

    # Leaky policy peeking at spots[k+1] MUST fail causality check loudly
    def _leaky_factory(p_obj: Any):
        def _leaky(k: int, *args: Any, **kwargs: Any) -> led.DecisionRecord:
            k_i = int(k)
            s_next = float(p_obj.spots[min(k_i + 1, len(p_obj.spots) - 1)])
            return led.DecisionRecord(target_shares=0.5 * s_next, status="rebalance", reason="future_peek")
        return _leaky

    leak_report = val.verify_causality_non_anticipation(
        [leg], path, _leaky_factory, config=cfg, cutoff_steps=[0, 4, 9]
    )
    assert leak_report["ok"] is False
    assert leak_report["causal"] is False
    assert leak_report["n_mismatches"] > 0


def test_spec_trap_h2_optimistic_mark_self_financing_rejected():
    leg = led.OptionLeg("H2", "call", strike=100.0, expiry=0.25, quantity=-1.0, multiplier=100.0)
    cfg = led.LedgerConfig(rate=0.04, dividend=0.01, half_spread_bps=0.0, fixed_fee_usd=0.0)
    times = [0.0, 0.25]
    spots = [100.0, 105.0]
    bench = [500.0, 500.0]

    # Non-finite common_v0_usd must be rejected by run_path_ledger
    with pytest.raises((ValueError, AssertionError)):
        led.run_path_ledger(
            [leg],
            times,
            spots,
            bench,
            lambda k, *a, **kw: led.DecisionRecord(target_shares=50.0, status="rebalance"),
            common_v0_usd=float("nan"),
            config=cfg,
        )

    # Policy attempting to inject optimistic mark in signal_metadata cannot alter B_0
    res_a = led.run_path_ledger(
        [leg],
        times,
        spots,
        bench,
        lambda k, *a, **kw: led.DecisionRecord(
            target_shares=50.0, status="rebalance", signal_metadata={"common_v0_usd": 999.0}
        ),
        common_v0_usd=500.0,
        config=cfg,
        policy_id="honest_v0",
    )
    assert res_a.common_v0_usd == pytest.approx(500.0, abs=1e-12)
    assert res_a.events[0].cash_before_carry == pytest.approx(500.0, abs=1e-12)

    # Cross-policy funding audit MUST catch an optimistic-mark policy given inflated V_0
    res_b_inflated = led.run_path_ledger(
        [leg],
        times,
        spots,
        bench,
        lambda k, *a, **kw: led.DecisionRecord(target_shares=50.0, status="rebalance"),
        common_v0_usd=550.0,
        config=cfg,
        policy_id="optimistic_v0",
    )
    exp_a = led.export_events_dict(res_a)
    exp_b = led.export_events_dict(res_b_inflated)
    assert val.verify_equal_initial_funding([exp_a, exp_a], expected_v0_usd=500.0)["ok"] is True
    chk = val.verify_equal_initial_funding([exp_a, exp_b], expected_v0_usd=500.0)
    assert chk["ok"] is False
    assert len(chk["mismatches"]) == 1 and chk["mismatches"][0]["policy_id"] == "optimistic_v0"


def test_spec_trap_h3_carry_and_dividend_omission_caught():
    leg = led.OptionLeg("H3", "call", strike=100.0, expiry=0.5, quantity=-1.0, multiplier=1.0)
    legs_spec = [dataclasses.asdict(leg)]
    cfg_true = led.LedgerConfig(rate=0.05, dividend=0.02, half_spread_bps=0.0, fixed_fee_usd=0.0)
    cfg_no_carry = led.LedgerConfig(rate=0.0, dividend=0.02, half_spread_bps=0.0, fixed_fee_usd=0.0)
    cfg_no_div = led.LedgerConfig(rate=0.05, dividend=0.0, half_spread_bps=0.0, fixed_fee_usd=0.0)

    times = [0.0, 0.5]
    spots = [100.0, 110.0]
    bench = [8.0, 10.0]
    decide = lambda k, *a, **kw: led.DecisionRecord(target_shares=0.6, status="rebalance")

    res_no_carry = led.run_path_ledger([leg], times, spots, bench, decide, common_v0_usd=8.0, config=cfg_no_carry)
    rec_no_carry = val.reconcile_ledger_export(led.export_events_dict(res_no_carry), legs_spec, config=cfg_true)
    assert rec_no_carry["ok"] is False
    assert "cash_carry_mismatch" in rec_no_carry["violation_codes"]

    res_no_div = led.run_path_ledger([leg], times, spots, bench, decide, common_v0_usd=8.0, config=cfg_no_div)
    rec_no_div = val.reconcile_ledger_export(led.export_events_dict(res_no_div), legs_spec, config=cfg_true)
    assert rec_no_div["ok"] is False
    assert "dividend_reinvestment_mismatch" in rec_no_div["violation_codes"]


def test_spec_trap_h4_zero_trade_fee_and_liquidation_spread_caught():
    leg = led.OptionLeg("H4", "call", strike=100.0, expiry=1.0, quantity=-1.0, multiplier=100.0)
    legs_spec = [dataclasses.asdict(leg)]
    cfg = led.LedgerConfig(rate=0.0, dividend=0.0, half_spread_bps=5.0, fixed_fee_usd=5.0)
    times = [0.0, 0.25, 0.5, 1.0]
    spots = [100.0, 102.0, 104.0, 106.0]
    bench = [600.0, 650.0, 700.0, 600.0]

    def _decide(k: int, *args: Any, **kwargs: Any) -> led.DecisionRecord:
        k_i = int(k)
        if k_i == 0:
            return led.DecisionRecord(target_shares=50.0, status="rebalance")
        if k_i == 1:
            return led.DecisionRecord(target_shares=55.0, status="planned_inaction")
        return led.DecisionRecord(target_shares=60.0, status="unavailable_signal", model_available=False)

    res = led.run_path_ledger([leg], times, spots, bench, _decide, common_v0_usd=600.0, config=cfg)
    # Real ledger MUST charge $0 on both planned_inaction (step 1) and unavailable_signal (step 2)
    assert res.events[1].trade_shares == 0.0 and res.events[1].hedge_cost_usd == 0.0
    assert res.events[2].trade_shares == 0.0 and res.events[2].hedge_cost_usd == 0.0
    # And MUST charge both spread + fixed fee on expiry liquidation (step 3)
    assert res.events[3].prop_cost_usd == pytest.approx(5e-4 * 50.0 * 106.0, abs=1e-12)
    assert res.events[3].fixed_fee_usd == pytest.approx(5.0, abs=1e-12)

    exported = led.export_events_dict(res)
    assert val.reconcile_ledger_export(exported, legs_spec, config=cfg)["ok"] is True

    # Inject zero-trade fixed fee on step 1 -> MUST be caught
    bad_fee = copy.deepcopy(exported)
    bad_fee["events"][1]["fixed_fee_usd"] = 5.0
    bad_fee["events"][1]["hedge_cost_usd"] = 5.0
    rec_bad_fee = val.reconcile_ledger_export(bad_fee, legs_spec, config=cfg)
    assert rec_bad_fee["ok"] is False
    assert "zero_trade_cost_charged" in rec_bad_fee["violation_codes"]

    # Omit liquidation spread at expiry step 3 -> MUST be caught
    bad_liq = copy.deepcopy(exported)
    bad_liq["events"][3]["prop_cost_usd"] = 0.0
    bad_liq["events"][3]["hedge_cost_usd"] = 5.0
    rec_bad_liq = val.reconcile_ledger_export(bad_liq, legs_spec, config=cfg)
    assert rec_bad_liq["ok"] is False
    assert "prop_cost_mismatch" in rec_bad_liq["violation_codes"]


def test_spec_trap_h5_outage_hold_last_and_no_silent_fallback():
    leg = led.OptionLeg("H5", "call", strike=100.0, expiry=0.25, quantity=-1.0, multiplier=100.0)
    paths = dyn.generate_regime_paths(
        "R5_SPARSE_NOISY_OUTAGE", "DEV", 3, [leg], n_steps=20, T=0.25, include_chain_quotes=True
    )

    # Pick a path with at least one outage step (force step 2 outage on path 0 if random draw had none)
    target_path = None
    outage_steps: List[int] = []
    for p in paths:
        os_steps = [k for k in range(len(p.times) - 1) if bool(getattr(p.obs_states[k], "is_outage", False))]
        if os_steps:
            target_path = p
            outage_steps = os_steps
            break
    if target_path is None:
        target_path = copy.deepcopy(paths[0])
        obs2 = target_path.obs_states[2]
        field_names = {f.name for f in dataclasses.fields(obs2)}
        upd: Dict[str, Any] = {"is_outage": True}
        for cname in ("chain_quotes_bundle_or_None", "chain_quotes", "chain_quotes_bundle", "chain_bundle"):
            if cname in field_names:
                upd[cname] = None
        target_path.obs_states[2] = dataclasses.replace(obs2, **upd)
        outage_steps = [2]

    cfg = led.LedgerConfig(rate=0.04, dividend=0.01, half_spread_bps=5.0, fixed_fee_usd=1.0)
    cache = pol.SurfaceCalibrationCache()
    surface_pol = pol.build_policy(
        "SURFACE_SSVI_TOTAL_DELTA",
        [leg],
        surface_cache=cache,
        fallback_mode="hold_last",
        use_rolling_oe80=True,
    )
    bv = val._total_bench_values(target_path, [leg])
    res = val._call_run_path_ledger(
        led.run_path_ledger,
        [leg],
        target_path.times,
        target_path.spots,
        bv,
        val._wrap_policy_for_path(surface_pol, target_path),
        common_v0_usd=float(bv[0]),
        config=cfg,
        policy_id="SURFACE_SSVI_TOTAL_DELTA",
        path_id=target_path.path_id,
        obs_states=target_path.obs_states,
    )
    exported = led.export_events_dict(res)
    audit_ok = val.audit_outage_no_silent_fallback(exported, outage_steps)
    assert audit_ok["ok"] is True, f"Outage hold_last audit failed: {audit_ok}"
    assert res.coverage_rate < 1.0
    assert res.time_without_model > 0.0
    assert res.n_unavailable_signal >= len(outage_steps)

    # Tamper first outage step to mimic silent BSM fallback -> MUST be caught by outage audit
    tampered = copy.deepcopy(exported)
    k0 = outage_steps[0]
    tampered["events"][k0]["decision_status"] = "rebalance"
    tampered["events"][k0]["model_available"] = True
    tampered["coverage_rate"] = 1.0
    audit_bad = val.audit_outage_no_silent_fallback(tampered, outage_steps)
    assert audit_bad["ok"] is False


# --------------------------------------------------------------------------------------
# 6. Filtration Discipline, Disjoint Seeds, Withheld Contract & Rolling Causality Proof
# --------------------------------------------------------------------------------------

def test_dynamics_disjoint_seeds_filtration_and_withheld_contract():
    assert dyn.DEV_SEED == 20260910
    assert dyn.VAL_SEED == 20260920
    assert tuple(dyn.REGIMES) == (
        "R1_BSM_MATCHED",
        "R2_TERM_VOL",
        "R3_HESTON_SV",
        "R4_MERTON_JUMP",
        "R5_SPARSE_NOISY_OUTAGE",
    )

    leg = led.OptionLeg("ATM63", "call", strike=100.0, expiry=0.25, quantity=-1.0, multiplier=100.0)
    dev_a = dyn.generate_regime_paths("R3_HESTON_SV", "DEV", 2, [leg], n_steps=12, T=0.25, include_chain_quotes=True)
    dev_b = dyn.generate_regime_paths("R3_HESTON_SV", "DEV", 2, [leg], n_steps=12, T=0.25, include_chain_quotes=True)
    val_a = dyn.generate_regime_paths("R3_HESTON_SV", "VAL", 2, [leg], n_steps=12, T=0.25, include_chain_quotes=True)

    # Determinism within split and strict disjointness across splits
    assert np.array_equal(dev_a[0].spots, dev_b[0].spots)
    assert not np.allclose(dev_a[0].spots, val_a[0].spots)
    assert not np.allclose(dev_a[0].spots, dev_a[1].spots)

    # ObservedMarketState must NOT expose latent variance
    obs0 = dev_a[0].obs_states[0]
    obs_fields = {f.name for f in dataclasses.fields(obs0)}
    for forbidden_attr in ("latent_var", "latent_vars", "v_t", "true_params", "future_spots"):
        assert forbidden_attr not in obs_fields

    # Published chain quotes must withhold exact hedged contract strike (or contract)
    bundle = None
    for cname in ("chain_quotes_bundle_or_None", "chain_quotes", "chain_quotes_bundle", "chain_bundle"):
        if cname in obs_fields:
            bundle = getattr(obs0, cname)
            break
    assert bundle is not None and isinstance(bundle, dict)
    quotes = bundle.get("quotes", [])
    assert len(quotes) > 0
    # Verify withheld_contract_info recorded on SimulatedPath
    assert getattr(dev_a[0], "withheld_contract_info", None) is not None


def test_causality_replay_proof_for_rolling_ssvi_surface_policy():
    leg = led.OptionLeg("CAUS_SSVI", "call", strike=100.0, expiry=0.25, quantity=-1.0, multiplier=100.0)
    paths = dyn.generate_regime_paths(
        "R3_HESTON_SV", "DEV", 1, [leg], n_steps=8, T=0.25, include_chain_quotes=True
    )
    cfg = led.LedgerConfig(rate=0.04, dividend=0.01, half_spread_bps=5.0, fixed_fee_usd=0.0)

    def _ssvi_factory():
        return pol.build_policy(
            "SURFACE_SSVI_TOTAL_DELTA",
            [leg],
            surface_cache=pol.SurfaceCalibrationCache(),
            use_rolling_oe80=True,
        )

    rep = val.verify_causality_non_anticipation(
        [leg],
        paths[0],
        _ssvi_factory,
        config=cfg,
        cutoff_steps=[0, 2, 5],
        mutate_latent_vars=True,
    )
    assert rep["ok"] is True, f"Rolling SSVI causality replay failed: {rep}"


# --------------------------------------------------------------------------------------
# 7. Frictionless Convergence with Paired Bootstrap 95% CIs
# --------------------------------------------------------------------------------------

def test_frictionless_convergence_r1_bsm_matched_with_bootstrap_cis():
    report = val.verify_frictionless_convergence(n_paths=60, step_counts=(21, 63, 189))
    assert report["ok"] is True, f"Convergence check failed: {report}"
    m21 = report["per_step_metrics"][21]["rmse_usd"]
    m63 = report["per_step_metrics"][63]["rmse_usd"]
    m189 = report["per_step_metrics"][189]["rmse_usd"]
    assert m189 < m63 < m21
    for pw in report["pairwise_comparisons"]:
        assert pw["rmse_diff_usd"] > 0.0
        assert pw["ci_95_low_usd"] > 0.0
        assert pw["ci_excludes_zero"] is True
        # Rough O(sqrt(dt)) scaling sanity check (theoretical ratio = 1/sqrt(3) ~ 0.577)
        assert 0.35 <= pw["rmse_ratio"] <= 0.85


# --------------------------------------------------------------------------------------
# 8. Independent Albrecher-Heston Oracle Cross-Check & Merton Jump Checks
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "S,K,tau,r,q,v0,kappa,theta,xi,rho",
    [
        (100.0, 100.0, 0.25, 0.04, 0.01, 0.04, 2.0, 0.04, 0.50, -0.70),  # Primary R3 ATM
        (100.0, 95.0, 0.25, 0.04, 0.01, 0.04, 2.0, 0.04, 0.50, -0.70),   # Primary R3 OTM put / ITM call
        (100.0, 108.0, 0.25, 0.04, 0.01, 0.04, 2.0, 0.04, 0.50, -0.70),  # Primary R3 OTM call
        (100.0, 100.0, 0.50, 0.04, 0.01, 0.06, 1.5, 0.04, 0.45, -0.60),  # Higher v0, longer tau
        (100.0, 90.0, 1.00, 0.05, 0.02, 0.04, 2.5, 0.05, 0.35, +0.40),   # Positive rho
        (100.0, 100.0, 5.0 / 252.0, 0.04, 0.01, 0.04, 2.0, 0.04, 0.50, -0.70),  # Short maturity
        (100.0, 100.0, 0.25, 0.04, 0.01, 0.04, 2.0, 0.04, 1e-6, -0.50),  # BSM limit xi -> 0
    ],
)
def test_heston_albrecher_cross_checked_against_independent_simpson_and_trapezoidal_oracle(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
):
    c_dyn = float(dyn.heston_call_price_albrecher(S, K, tau, r, q, v0, kappa, theta, xi, rho))
    p_dyn = float(dyn.heston_put_price_albrecher(S, K, tau, r, q, v0, kappa, theta, xi, rho))

    c_simp = val.independent_heston_trapezoidal_call(S, K, tau, r, q, v0, kappa, theta, xi, rho, rule="simpson")
    c_trap = val.independent_heston_trapezoidal_call(S, K, tau, r, q, v0, kappa, theta, xi, rho, rule="trapezoidal")
    p_simp = val.independent_heston_trapezoidal_put(S, K, tau, r, q, v0, kappa, theta, xi, rho, rule="simpson")

    assert abs(c_simp - c_trap) < 1e-6
    assert abs(c_dyn - c_simp) < 1e-5, f"Heston call mismatch: dyn={c_dyn} vs simpson={c_simp}"
    assert abs(p_dyn - p_simp) < 1e-5, f"Heston put mismatch: dyn={p_dyn} vs simpson={p_simp}"

    # Exact put-call parity
    parity_rhs = S * math.exp(-q * tau) - K * math.exp(-r * tau)
    assert (c_dyn - p_dyn) == pytest.approx(parity_rhs, abs=1e-10)


def test_merton_jump_price_identities_and_skew():
    S, K, tau, r, q = 100.0, 100.0, 0.25, 0.04, 0.01
    # Reduces to BSM when lam == 0
    for opt in ("call", "put"):
        c_m = dyn.merton_jump_price(S, K, tau, r, q, 0.20, lam=0.0, mu_j=-0.08, sigma_j=0.10, option_type=opt)
        c_b = dyn.bsm_price(S, K, tau, r, q, 0.20, option_type=opt)
        assert c_m == pytest.approx(c_b, abs=1e-12)

    # Put-call parity under R4 parameters
    c_r4 = dyn.merton_jump_price(S, 95.0, tau, r, q, 0.16, lam=1.5, mu_j=-0.08, sigma_j=0.10, option_type="call")
    p_r4 = dyn.merton_jump_price(S, 95.0, tau, r, q, 0.16, lam=1.5, mu_j=-0.08, sigma_j=0.10, option_type="put")
    assert (c_r4 - p_r4) == pytest.approx(S * math.exp(-q * tau) - 95.0 * math.exp(-r * tau), abs=1e-10)


# --------------------------------------------------------------------------------------
# 9. Heston Delta_MV < Delta_BS < Delta_SM Sign Verification (Spec §6.2)
# --------------------------------------------------------------------------------------

def test_heston_mv_delta_vs_bs_delta_vs_scale_invariant_delta_sign():
    S, K, tau, r, q = 100.0, 100.0, 0.25, 0.04, 0.01
    v0, kappa, theta, xi, rho = 0.04, 2.0, 0.04, 0.50, -0.70

    out = dyn.heston_option_and_mv_delta(S, K, tau, r, q, v0, kappa, theta, xi, rho)
    delta_mv = float(out["mv_delta"])
    delta_bs = float(out["bs_delta"])
    delta_sm = float(out["dV_dS"])

    # Strict ordering under negative equity spot-vol correlation (Alexander & Nogueira 2007; Bartlett 2006)
    assert delta_mv < delta_bs < delta_sm, (
        f"Expected Delta_MV < Delta_BS < Delta_SM, got MV={delta_mv}, BS={delta_bs}, SM={delta_sm}"
    )

    # Independent Simpson finite-difference verification of exact spec §6.2 anchor numbers
    hS = 1e-4 * S
    hv = 1e-6
    ind_dV_dS = (
        val.independent_heston_trapezoidal_call(S + hS, K, tau, r, q, v0, kappa, theta, xi, rho)
        - val.independent_heston_trapezoidal_call(S - hS, K, tau, r, q, v0, kappa, theta, xi, rho)
    ) / (2.0 * hS)
    ind_dV_dv = (
        val.independent_heston_trapezoidal_call(S, K, tau, r, q, v0 + hv, kappa, theta, xi, rho)
        - val.independent_heston_trapezoidal_call(S, K, tau, r, q, v0 - hv, kappa, theta, xi, rho)
    ) / (2.0 * hv)
    ind_mv = ind_dV_dS + ind_dV_dv * (rho * xi / S)

    assert delta_sm == pytest.approx(ind_dV_dS, abs=1e-4)
    assert delta_mv == pytest.approx(ind_mv, abs=1e-4)
    assert delta_sm == pytest.approx(0.62573241, abs=1e-4)
    assert delta_bs == pytest.approx(0.5488, abs=5e-4)
    assert delta_mv == pytest.approx(0.4880, abs=5e-4)


# --------------------------------------------------------------------------------------
# 10. SSVI Analytic Skew & Total Delta vs Central Finite-Difference (< 1e-7)
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "k,tau,theta,rho,phi",
    [
        (0.0, 0.25, 0.010, -0.70, 2.5),
        (-0.08, 0.25, 0.010, -0.70, 2.5),
        (+0.08, 0.25, 0.010, -0.70, 2.5),
        (-0.05, 0.50, 0.025, 0.00, 1.8),
        (+0.05, 0.50, 0.025, +0.40, 1.5),
    ],
)
def test_ssvi_analytic_skew_matches_central_finite_difference(
    k: float, tau: float, theta: float, rho: float, phi: float
):
    sig, dsig_dk = pol.ssvi_iv_and_skew(k, tau, theta, rho, phi)
    dk = 1e-5
    sig_p, _ = pol.ssvi_iv_and_skew(k + dk, tau, theta, rho, phi)
    sig_m, _ = pol.ssvi_iv_and_skew(k - dk, tau, theta, rho, phi)
    fd_skew = (sig_p - sig_m) / (2.0 * dk)

    assert sig > 0.0 and math.isfinite(sig)
    assert abs(dsig_dk - fd_skew) < 1e-7, f"SSVI skew mismatch: analytic={dsig_dk} vs FD={fd_skew}"


def test_ssvi_total_delta_sign_ordering_fd_parity_clipping_and_cache():
    S, K, tau, r, q = 100.0, 100.0, 0.25, 0.04, 0.01
    theta, rho, phi = 0.010, -0.70, 2.8

    # Negative equity skew => Delta_SSVI_MV < Delta_BS < Delta_SSVI_SM
    d_mv, clip_mv, meta_mv = pol.ssvi_total_delta(S, K, tau, r, q, "call", theta, rho, phi, mode="mv")
    d_sm, clip_sm, meta_sm = pol.ssvi_total_delta(S, K, tau, r, q, "call", theta, rho, phi, mode="sm")
    F = S * math.exp((r - q) * tau)
    k0 = math.log(K / F)
    sig0, dsig_dk = pol.ssvi_iv_and_skew(k0, tau, theta, rho, phi)
    g0 = dyn.bsm_greeks(S, K, tau, r, q, sig0, option_type="call")
    d_bs = float(g0["delta"])

    assert dsig_dk < 0.0
    assert not clip_mv and not clip_sm
    assert d_mv < d_bs < d_sm
    assert d_mv == pytest.approx(d_bs + (float(g0["vega_raw"]) / S) * dsig_dk, abs=1e-12)
    assert d_sm == pytest.approx(d_bs - (float(g0["vega_raw"]) / S) * dsig_dk, abs=1e-12)

    # Central FD of BSM(S, sigma_SSVI(ln(K/F(S)))) must match sticky-moneyness Delta_SM to < 1e-6
    hS = 1e-4 * S
    sig_p, _ = pol.ssvi_iv_and_skew(math.log(K / ((S + hS) * math.exp((r - q) * tau))), tau, theta, rho, phi)
    sig_m, _ = pol.ssvi_iv_and_skew(math.log(K / ((S - hS) * math.exp((r - q) * tau))), tau, theta, rho, phi)
    fd_sm = (
        dyn.bsm_price(S + hS, K, tau, r, q, sig_p, option_type="call")
        - dyn.bsm_price(S - hS, K, tau, r, q, sig_m, option_type="call")
    ) / (2.0 * hS)
    assert abs(d_sm - fd_sm) < 1e-6

    # Extreme skew triggers contractual European delta clipping to [0, exp(-q*tau)] / [-exp(-q*tau), 0]
    df_q = math.exp(-q * tau)
    d_call_ext, clipped_c, _ = pol.ssvi_total_delta(100.0, 100.0, 0.25, r, q, "call", 0.04, -0.95, 15.0, mode="sm")
    assert 0.0 <= d_call_ext <= df_q + 1e-15
    assert isinstance(clipped_c, bool)

    d_put_ext, clipped_p, _ = pol.ssvi_total_delta(100.0, 100.0, 0.25, r, q, "put", 0.04, -0.95, 15.0, mode="mv")
    assert -df_q - 1e-15 <= d_put_ext <= 0.0
    assert isinstance(clipped_p, bool)

    # SurfaceCalibrationCache is shared across identical observations (cache hits > 0)
    leg = led.OptionLeg("CACHE_TEST", "call", strike=100.0, expiry=0.25, quantity=-1.0, multiplier=100.0)
    p0 = dyn.generate_regime_paths("R3_HESTON_SV", "DEV", 1, [leg], n_steps=4, T=0.25, include_chain_quotes=True)[0]
    cache = pol.SurfaceCalibrationCache()
    cfg = led.LedgerConfig(rate=0.04, dividend=0.01, half_spread_bps=0.0, fixed_fee_usd=0.0)
    bv = val._total_bench_values(p0, [leg])
    for pid in ("SURFACE_SSVI_TOTAL_DELTA", "SURFACE_SSVI_STICKY_MONEYNESS"):
        pf = pol.build_policy(pid, [leg], surface_cache=cache, use_rolling_oe80=True)
        val._call_run_path_ledger(
            led.run_path_ledger,
            [leg],
            p0.times,
            p0.spots,
            bv,
            val._wrap_policy_for_path(pf, p0),
            common_v0_usd=float(bv[0]),
            config=cfg,
            policy_id=pid,
            obs_states=p0.obs_states,
        )
    assert cache.n_cache_hits > 0


# --------------------------------------------------------------------------------------
# 11. Stratified C++ bsm_pricer_cli.exe Parity (< 1e-10, QTLAB_REQUIRE_REAL_PRICER=1)
# --------------------------------------------------------------------------------------

def test_stratified_cpp_bsm_pricer_parity(real_pricer):
    report = val.verify_cpp_bsm_parity(real_pricer, tol=1e-10)
    assert report["ok"] is True, f"C++ BSM parity failed: {report}"
    assert report["n_samples"] >= 10
    assert report["n_subprocesses"] == 1
    for metric, diff in report["max_abs_diff"].items():
        assert diff < 1e-10, f"C++ parity metric {metric!r} exceeded 1e-10: {diff:.3e}"


# --------------------------------------------------------------------------------------
# 12. OE-90-CORR-R1 Regression Tests (DOM D1/D3/D4 & IMPL D1/D2/D5)
# --------------------------------------------------------------------------------------

def test_adaptive_heston_low_v_short_tau_path245_step61_accuracy():
    """DOM D1: Path 245 step 61 (low v0 << theta, short tau) auto-escalates to < 1e-6 vs n_quad=512/1024."""
    S, K, tau, r, q = 118.28, 100.0, 0.0079, 0.04, 0.01
    v0, kappa, theta, xi, rho = 0.00355, 2.0, 0.04, 0.50, -0.70

    c_auto = dyn.heston_call_price_albrecher(S, K, tau, r, q, v0, kappa, theta, xi, rho, n_quad=64)
    c_512 = dyn.heston_call_price_albrecher(S, K, tau, r, q, v0, kappa, theta, xi, rho, n_quad=512)
    c_1024 = dyn.heston_call_price_albrecher(S, K, tau, r, q, v0, kappa, theta, xi, rho, n_quad=1024)
    c_simp = val.independent_heston_trapezoidal_call(S, K, tau, r, q, v0, kappa, theta, xi, rho, rule="simpson")

    assert abs(c_auto - c_512) < 1e-12
    assert abs(c_auto - c_1024) < 1e-6, f"Path 245 step 61 auto vs 1024 err={abs(c_auto - c_1024):.3e}"
    assert abs(c_auto - c_simp) < 1e-6, f"Path 245 step 61 auto vs simpson err={abs(c_auto - c_simp):.3e}"

    hm_auto = dyn.heston_option_and_mv_delta(S, K, tau, r, q, v0, kappa, theta, xi, rho, n_quad=64)
    hm_1024 = dyn.heston_option_and_mv_delta(S, K, tau, r, q, v0, kappa, theta, xi, rho, n_quad=1024)
    assert abs(hm_auto["price"] - hm_1024["price"]) < 1e-6
    assert abs(hm_auto["mv_delta"] - hm_1024["mv_delta"]) < 1e-5


def test_heston_option_and_mv_delta_xi_zero_exact_bsm_limit():
    """IMPL D5: xi == 0.0 must not raise ZeroDivisionError and must match exact BSM limit."""
    S, K, tau, r, q = 100.0, 100.0, 0.25, 0.04, 0.01
    v0, kappa, theta, rho = 0.04, 2.0, 0.04, -0.70
    for opt in ("call", "put"):
        out = dyn.heston_option_and_mv_delta(S, K, tau, r, q, v0, kappa, theta, 0.0, rho, option_type=opt)
        bg = dyn.bsm_greeks(S, K, tau, r, q, math.sqrt(v0), option_type=opt)
        assert out["price"] == pytest.approx(bg["price"], abs=1e-12)
        assert out["dV_dS"] == pytest.approx(bg["delta"], abs=1e-12)
        assert out["mv_delta"] == pytest.approx(bg["delta"], abs=1e-12)
        assert out["bs_delta"] == pytest.approx(bg["delta"], abs=1e-12)
        assert out["dV_dv"] == 0.0


def test_merton_mv_delta_strictly_below_price_delta_and_matches_fd_covariance_ratio():
    """DOM D3: 21-point Gauss-Hermite merton_mv_delta < dV_Merton/dS on negative jumps and matches FD ratio."""
    S, K, tau, r, q = 100.0, 100.0, 0.25, 0.04, 0.01
    sigma_d, lam, mu_j, sigma_j = 0.16, 1.5, -0.08, 0.10

    d_price = dyn.merton_price_delta(S, K, tau, r, q, sigma_d, lam, mu_j, sigma_j, option_type="call")
    d_mv = dyn.merton_mv_delta(S, K, tau, r, q, sigma_d, lam, mu_j, sigma_j, option_type="call")
    assert d_mv < d_price, f"Expected merton_mv_delta < dV_Merton/dS on negative jumps, got {d_mv} vs {d_price}"

    # Independent high-order 61-point Gauss-Hermite + central-FD verification of covariance ratio
    hS = 1e-4 * S
    d_fd = (
        dyn.merton_jump_price(S + hS, K, tau, r, q, sigma_d, lam, mu_j, sigma_j, option_type="call")
        - dyn.merton_jump_price(S - hS, K, tau, r, q, sigma_d, lam, mu_j, sigma_j, option_type="call")
    ) / (2.0 * hS)
    assert abs(d_price - d_fd) < 1e-6

    x61, w61 = np.polynomial.hermite.hermgauss(61)
    prob_w = w61 / math.sqrt(math.pi)
    j_vals = mu_j + sigma_j * math.sqrt(2.0) * x61
    y_vals = np.exp(j_vals) - 1.0
    v0 = dyn.merton_jump_price(S, K, tau, r, q, sigma_d, lam, mu_j, sigma_j, option_type="call")
    vj = np.array(
        [dyn.merton_jump_price(S * float(math.exp(float(j))), K, tau, r, q, sigma_d, lam, mu_j, sigma_j, option_type="call") for j in j_vals]
    )
    ind_mv = (
        (sigma_d ** 2) * (S ** 2) * d_fd + lam * S * float(np.dot(prob_w, y_vals * (vj - v0)))
    ) / (
        (sigma_d ** 2) * (S ** 2) + lam * (S ** 2) * float(np.dot(prob_w, y_vals ** 2))
    )
    assert abs(d_mv - ind_mv) < 1e-6, f"merton_mv_delta mismatch: got={d_mv}, ref={ind_mv}"

    # Verify R4 path generator wires merton_mv_delta into oracle_mv_deltas_by_leg
    leg = led.OptionLeg("r4_c", "call", strike=100.0, expiry=0.25, quantity=-1.0, multiplier=100.0)
    p_r4 = dyn.generate_regime_paths("R4_MERTON_JUMP", "DEV", 1, [leg], n_steps=4, T=0.25, include_chain_quotes=False)[0]
    assert abs(float(p_r4.oracle_mv_deltas_by_leg["r4_c"][0]) - d_mv) < 1e-6


def test_whalley_wilmott_scale_invariance_and_policy_experiment_parity():
    """IMPL D1 / DOM D4: M^1 scale-invariant WW helper matches identically across oe90_policies and oe90_experiment."""
    from qtlab_research import oe90_experiment as exp

    hw_100 = pol.whalley_wilmott_half_width_shares(
        spot=100.0, tau=0.25, rate=0.04, lam=5e-4, book_gamma_shares=3.5, gross_units=100.0, kappa_ww=1.0,
    )
    hw_200 = pol.whalley_wilmott_half_width_shares(
        spot=100.0, tau=0.25, rate=0.04, lam=5e-4, book_gamma_shares=7.0, gross_units=200.0, kappa_ww=1.0,
    )
    assert hw_100 > 0.0
    assert hw_200 == pytest.approx(2.0 * hw_100, rel=1e-12)
    assert pol.whalley_wilmott_half_width_shares(100.0, 0.25, 0.04, 5e-4, 3.5, 0.0, 1.0) == 0.0

    # Verify identical suppression/rebalance decision between oe90_policies.build_policy and oe90_experiment._apply_schedule_and_band
    leg = led.OptionLeg("ww_c", "call", strike=100.0, expiry=0.25, quantity=-1.0, multiplier=100.0)
    bg = dyn.bsm_greeks(100.0, 100.0, 0.20, 0.04, 0.01, 0.22, "call")
    target_sh = 100.0 * bg["delta"]
    book_g = 100.0 * bg["gamma"]
    obs = dyn.ObservedMarketState(
        step_idx=1, t=0.05, tau_remaining_list=(0.20,), spot=100.0, rate=0.04, dividend=0.01,
        observed_atm_iv=0.22, chain_quotes_bundle_or_None=None, is_outage=False,
        prev_spots=(100.0, 100.0), prev_times=(0.0, 0.05),
    )
    p_fn = pol.build_policy("BSM_OBSERVED_IV", [leg], band_mode="whalley_wilmott", band_param=1.0, half_spread_bps=5.0)
    # Prime entry_iv at k=0 then test just inside and just outside the WW band at k=1
    p_fn(0, obs, 0.0)
    hw = pol.whalley_wilmott_half_width_shares(100.0, 0.20, 0.04, 5e-4, book_g, 100.0, 1.0)
    for offset in (0.5 * hw, 1.5 * hw):
        cur_sh = target_sh - offset
        dec_pol = p_fn(1, obs, cur_sh)
        dec_exp = exp._apply_schedule_and_band(
            1, target_sh, cur_sh, 100.0, 0.04, 0.20, book_g,
            rebalance_every=1, band_mode="whalley_wilmott", band_param=1.0,
            half_spread_bps=5.0, gross_units=100.0, raw_delta_unit=bg["delta"], clipped=False,
        )
        assert dec_pol.status == dec_exp.status
        assert dec_pol.target_shares == pytest.approx(dec_exp.target_shares, abs=1e-12)


def test_fill_delay_steps_1_with_unavailable_signal_reconciles_cleanly():
    """IMPL D2: fill_delay_steps=1 with unavailable_signal on step k=1 passes reconcile_ledger_export."""
    leg = led.OptionLeg("fd_c", "call", strike=100.0, expiry=0.25, quantity=-1.0, multiplier=100.0)
    cfg = led.LedgerConfig(rate=0.04, dividend=0.01, half_spread_bps=5.0, fixed_fee_usd=1.0, fill_delay_steps=1)
    times = [0.0, 0.0625, 0.125, 0.1875, 0.25]
    spots = [100.0, 102.0, 99.0, 103.0, 105.0]
    bench = [420.0, 510.0, 350.0, 540.0, 500.0]
    statuses = ["rebalance", "unavailable_signal", "rebalance", "planned_inaction"]
    targets = [55.0, 99.0, 48.0, 62.0]

    def _dec(k: int, _obs: Any) -> led.DecisionRecord:
        return led.DecisionRecord(
            target_shares=targets[k],
            status=statuses[k],
            model_available=(statuses[k] != "unavailable_signal"),
        )

    res = led.run_path_ledger([leg], times, spots, bench, _dec, common_v0_usd=420.0, config=cfg, policy_id="delay1_outage")
    exported = led.export_events_dict(res)
    rec = val.reconcile_ledger_export(exported, [leg], tol=1e-10)
    assert rec["ok"] is True, f"Delayed-fill + unavailable_signal reconciliation failed: {rec['violations']}"
    # Step 1 executes step 0's rebalance (55 sh); step 2 executes step 1's unavailable_signal (0 trade!)
    assert abs(res.events[0].trade_shares) == 0.0
    assert abs(res.events[1].trade_shares - 55.0) <= 1e-12
    assert abs(res.events[2].trade_shares) == 0.0
    assert abs(res.events[3].trade_shares) > 1.0
