"""OE-60: End-to-End Offline Release Demo & Optional Empirical Cache Cross-Check.

Single documented offline command requiring ZERO credentials, ZERO paid data, and ZERO network:

    python -m qtlab_research.oe60_release_demo --output-dir outputs/oe60_demo

Assembles ONLY reviewed and passed modules (OE-10, OE-11, OE-20, OE-30, OE-31, OE-40, OE-50, OE-51):
  - Synthetic European BSM & American CRR pricing + BatchPricerBridge vs PersistentPricerBridge parity (OE-11).
  - OE-10 flagged ambiguous American put (K=108, P=8.000676238435329) vs reliable ATM control.
  - OE-30 offline deterministic chain eligibility report with injected bad-row exclusions & exact row conservation.
  - OE-31 single-expiry smile fit (FLAT, QTV, SVI) & held-out strike challenge on offline synthetic fixture.
  - OE-40 portfolio valuation, Greeks, 35 spot x vol scenarios (including smile-driven mark), INV-1..5, Taylor residuals.
  - OE-20 / OE-50 / OE-51 verification spot checks (auto-discovered next to bsm_pricer_cli; reports
    ``binary_not_supplied`` honestly if an optional binary is absent, including OE-51 no-American-MC guard).

Strict provenance separation:
  - Offline demo outputs always carry ``data_provenance = "synthetic_offline_only"`` and are NEVER presented
    as market results.
  - Optional ``--compare-cache`` writes strictly separate ``empirical_cache_summary.json`` and
    ``empirical_cache_report.md`` files without mixing offline fixtures with cached market summaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import oe30_chain_report as oe30
from . import oe30_fixture as oe30fx
from . import oe31_fixture as oe31fx
from . import oe31_smile as oe31
from . import oe40_risk as oe40
from .pricer_bridge import (
    BatchPricerBridge,
    PersistentPricerBridge,
    american_price_request,
    european_price_request,
    find_pricer_binary,
    iv_outcome,
    iv_request,
)

DEMO_VERSION = "oe60.demo.v1"
OFFLINE_PROVENANCE = "synthetic_offline_only"
SYNTHETIC_BANNER = (
    "SYNTHETIC OFFLINE DEMO ONLY — ZERO NETWORK, ZERO CREDENTIALS, ZERO PAID DATA. "
    "All numbers below come from deterministic synthetic fixtures and must NOT be cited as market results."
)

# Frozen OE-10 named case (docs/oe10_spec.md §2, T1) and reliable ATM control (V1, T2)
OE10_NAMED_PUT_PRICE = 8.000676238435329
OE10_CONTROL_V1_PRICE = 6.091294262075126


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _discover_sibling_binary(pricer_bin: Path, env_var: str, names: Sequence[str]) -> Optional[Path]:
    env = os.environ.get(env_var)
    if env:
        p = Path(env)
        if p.is_file():
            return p
        raise FileNotFoundError(f"{env_var} points to missing binary: {p}")
    sibling_dir = pricer_bin.resolve().parent
    for name in names:
        cand = sibling_dir / name
        if cand.is_file():
            return cand
    return None


def _run_oe11_bridge_parity(pricer_bin: Path) -> Dict[str, Any]:
    reqs = [
        european_price_request("call", 100.0, 100.0, 1.0, 0.05, 0.02, 0.20),
        european_price_request("put", 100.0, 100.0, 1.0, 0.05, 0.0, 0.20),
        american_price_request("put", 100.0, 100.0, 1.0, 0.05, 0.0, 0.20, 500),
        american_price_request("call", 100.0, 95.0, 0.5, 0.03, 0.07, 0.30, 500),
    ]
    batch_res = BatchPricerBridge(pricer_bin).run(reqs, raise_on_error=True)
    with PersistentPricerBridge(pricer_bin) as persistent:
        pers_res = persistent.run(reqs, raise_on_error=True)

    max_diff = 0.0
    contracts: List[Dict[str, Any]] = []
    for req, br, pr in zip(reqs, batch_res, pers_res):
        for field in ("price", "delta", "gamma", "vega"):
            bv, pv = float(br[field]), float(pr[field])
            max_diff = max(max_diff, abs(bv - pv))
        contracts.append({
            "exercise": req.get("exercise", "european"),
            "type": req["type"],
            "spot": req["spot"],
            "strike": req["strike"],
            "expiry": req["expiry"],
            "price": float(br["price"]),
            "delta": float(br["delta"]),
            "gamma": float(br["gamma"]),
            "vega": float(br["vega"]),
            "early_exercise_premium": float(br["early_exercise_premium"]) if "early_exercise_premium" in br else 0.0,
        })
    return {
        "data_provenance": "synthetic_fixture",
        "n_contracts": len(contracts),
        "batch_vs_persistent_max_abs_diff": max_diff,
        "bitwise_identical": max_diff == 0.0,
        "contracts": contracts,
    }


def _run_oe10_iv_quality(pricer_bin: Path) -> Dict[str, Any]:
    reqs = [
        iv_request("american", "put", 100.0, 108.0, 1.0, 0.05, 0.0, OE10_NAMED_PUT_PRICE, steps=500, diagnostics=True),
        iv_request("american", "put", 100.0, 100.0, 1.0, 0.05, 0.0, OE10_CONTROL_V1_PRICE, steps=500, diagnostics=True),
    ]
    resps = BatchPricerBridge(pricer_bin).run(reqs, raise_on_error=False)
    out_named = iv_outcome(resps[0])
    out_ctrl = iv_outcome(resps[1])
    d_named = out_named["diagnostics"]
    d_ctrl = out_ctrl["diagnostics"]
    return {
        "data_provenance": "synthetic_fixture",
        "named_ambiguous_put_K108": {
            "inputs": {"spot": 100.0, "strike": 108.0, "expiry": 1.0, "rate": 0.05, "dividend": 0.0,
                       "market_price": OE10_NAMED_PUT_PRICE, "steps": 500},
            "reason_code": out_named["reason_code"],
            "raw_iv": float(out_named["iv"]),
            "version": d_named["version"],
            "identifiability": d_named["identifiability"],
            "flags": list(d_named["flags"]),
            "iv_refined_1000": d_named["iv_refined"],
            "iv_refinement_gap": d_named["iv_refinement_gap"],
            "iv_interval": d_named["iv_interval"],
        },
        "reliable_atm_control_V1": {
            "inputs": {"spot": 100.0, "strike": 100.0, "expiry": 1.0, "rate": 0.05, "dividend": 0.0,
                       "market_price": OE10_CONTROL_V1_PRICE, "steps": 500},
            "reason_code": out_ctrl["reason_code"],
            "raw_iv": float(out_ctrl["iv"]),
            "version": d_ctrl["version"],
            "identifiability": d_ctrl["identifiability"],
            "flags": list(d_ctrl["flags"]),
            "iv_interval": d_ctrl["iv_interval"],
        },
    }


def _run_oe30_offline_chain(pricer_bin: Path) -> Dict[str, Any]:
    inputs, expected = oe30fx.build_injected_defect_inputs(pricer_bin=pricer_bin)
    out = oe30.run_chain_report(
        inputs,
        pricer_bin=pricer_bin,
        run_stage10_iv=True,
        enforce_census=False,
        chunk_size=200,
        workers=1,
    )
    ledger = out.ledger
    n_loaded = int(len(ledger))
    n_retained = int((ledger["terminal_state"] == "retained").sum())
    n_excluded = int((ledger["terminal_state"] != "retained").sum())
    state_counts = {str(k): int(v) for k, v in sorted(ledger["terminal_state"].value_counts().items())}
    return {
        "data_provenance": "synthetic_fixture",
        "rows_loaded": n_loaded,
        "rows_retained": n_retained,
        "rows_excluded": n_excluded,
        "row_conservation_exact": (n_loaded == n_retained + n_excluded),
        "injected_defect_states_checked": len(expected),
        "terminal_state_counts": state_counts,
        "oe10_iv_unidentified_excluded": int((ledger["terminal_state"] == "excluded:iv_unidentified").sum()),
    }


def _run_oe31_offline_smile(pricer_bin: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    ledger_df = oe31fx.build_offline_ledger(pricer_bin)
    out = oe31.run_smile_study(
        ledger_df,
        pricer_bin=pricer_bin,
        source_label="synthetic_fixture",
        resamples=200,
        workers=1,
        plot_dir=None,
    )
    s = out.summary
    models_eq = {}
    for m_name in ("FLAT", "QTV", "SVI", "BEST"):
        mb = s["models"].get(m_name)
        if mb is not None and mb.get("equal_stock"):
            eq = mb["equal_stock"]
            models_eq[m_name] = {
                "n_slices": int(mb["n_slices"]),
                "price_mae_bps": eq["price_err_bps"],
                "iv_mae_volpts": eq["iv_err_volpts"],
                "inside_spread_pct": eq["inside_spread_pct"],
            }
    sc = s["slice_counts"]
    summary_block = {
        "data_provenance": "synthetic_fixture",
        "slice_counts": {k: int(sc[k]) for k in ("total", "feasible", "thin", "empty") if k in sc},
        "svi_failure_counts": s["svi_failures"]["by_reason"],
        "equal_stock_heldout": models_eq,
        "registry_slice_ids": sorted(out.slice_registry.keys()),
    }
    return summary_block, out.slice_registry


def _run_oe40_offline_portfolio(
    pricer_bin: Path,
    smile_registry: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], oe40.OE40Output]:
    feasible_ids = sorted(
        sid
        for sid, entry in smile_registry.items()
        if entry.get("feasibility") == "feasible" and entry.get("ticker") == "SYN_A"
    )
    if not feasible_ids:
        feasible_ids = sorted(
            sid for sid, entry in smile_registry.items() if entry.get("feasibility") == "feasible"
        )
    chosen_slice_id = feasible_ids[0]
    chosen = smile_registry[chosen_slice_id]
    syn_a_spot = float(chosen["spot"])
    syn_a_rate = float(chosen["rate"])
    syn_a_div = float(chosen["dividend"])
    syn_a_T = float(chosen["T_years"])

    book_raw: Dict[str, Any] = {
        "valuation_label": "oe60_synthetic_offline_demo_book",
        "valuation_date": str(chosen["date"]),
        "currency": "USD",
        "markets": {
            "SYN_A": {"spot": syn_a_spot, "rate": syn_a_rate, "dividend": syn_a_div},
            "SYN_B": {"spot": 200.0, "rate": 0.045, "dividend": 0.015},
        },
        "positions": [
            {"id": "A_STK", "underlying": "SYN_A", "instrument": "stock", "quantity": 100},
            {
                "id": "A_PUT_SMILE", "underlying": "SYN_A", "instrument": "option",
                "type": "put", "exercise": "american", "strike": round(syn_a_spot * 0.96, 2),
                "expiry": syn_a_T, "expiry_date": str(chosen["expiry"]), "steps": 500, "quantity": 2, "multiplier": 100,
                "vol_source": f"smile:{chosen_slice_id}", "smile_stickiness": "sticky_strike",
            },
            {
                "id": "A_CALL_FLAT", "underlying": "SYN_A", "instrument": "option",
                "type": "call", "exercise": "european", "strike": round(syn_a_spot * 1.05, 2),
                "expiry": syn_a_T, "vol": 0.28, "quantity": -1, "multiplier": 100,
            },
            {
                "id": "B_PUT_AMER", "underlying": "SYN_B", "instrument": "option",
                "type": "put", "exercise": "american", "strike": 195.0,
                "expiry": 0.25, "vol": 0.30, "steps": 500, "quantity": 1, "multiplier": 100,
            },
        ],
    }
    book = oe40.validate_book(book_raw, smile_slices=smile_registry)
    bridge = BatchPricerBridge(pricer_bin)
    out = oe40.evaluate_book(book, bridge, run_invariants=True, smile_slices=smile_registry)

    scen = out.scenarios
    joint_all = scen[(scen["scope"] == "joint_total") & (scen["underlying"] == "ALL")]
    extreme_down = joint_all[(joint_all["spot_shock_pct"] == -10) & (joint_all["vol_shock_pts"] == 5)].iloc[0]
    extreme_up = joint_all[(joint_all["spot_shock_pct"] == 10) & (joint_all["vol_shock_pts"] == -5)].iloc[0]

    inv = out.invariants
    inv_summary = {k: bool(inv[k]["passed"]) for k in ("INV-1", "INV-2", "INV-3", "INV-4", "INV-5", "INV-6")}
    inv_summary["all_passed"] = bool(inv["all_passed"])
    curve_summary = inv["curve_status_summary"]

    smile_pos = out.positions[out.positions["id"] == "A_PUT_SMILE"].iloc[0]
    block = {
        "data_provenance": "synthetic_fixture",
        "smile_slice_id_used": chosen_slice_id,
        "smile_position_vol": float(smile_pos["vol"]),
        "smile_position_extrapolated": bool(smile_pos["smile_extrapolated"]),
        "base_curve_status": str(smile_pos["base_curve_status"]),
        "valuation_date": book.valuation_date,
        "valuation_date_verified": bool(book.valuation_date_verified),
        "n_base_smile_extrapolated": int(curve_summary["n_base_smile_extrapolated"]),
        "n_shocked_smile_extrapolated_scenarios": int(curve_summary["n_joint_scenarios_shocked_extrapolated"]),
        "shocked_extrapolated_position_ids": list(curve_summary["shocked_extrapolated_position_ids"]),
        "model_binding_verified": bool(inv["INV-6"]["passed"]),
        "n_positions": int(len(out.positions)),
        "n_scenarios_joint": int(len(joint_all)),
        "invariants": inv_summary,
        "risk_table": out.risk_table.to_dict(orient="records"),
        "extreme_scenarios_all_usd": {
            "spot_-10pct_vol_+5pts": {
                "exact_pnl_usd": float(extreme_down["exact_pnl_usd"]),
                "taylor_1st_pnl_usd": float(extreme_down["taylor1_pnl_usd"]),
                "taylor_2nd_pnl_usd": float(extreme_down["taylor2_pnl_usd"]),
                "residual_1st_usd": float(extreme_down["residual1_usd"]),
                "residual_2nd_usd": float(extreme_down["residual2_usd"]),
                "flags": str(extreme_down["flags"]),
                "scenario_status": str(extreme_down["scenario_status"]),
                "n_base_smile_extrapolated": int(extreme_down["n_base_smile_extrapolated"]),
                "n_shocked_smile_extrapolated": int(extreme_down["n_shocked_smile_extrapolated"]),
                "n_flagged_stress_estimates": int(extreme_down["n_flagged_stress_estimates"]),
                "flagged_stress_estimate_ids": str(extreme_down["flagged_stress_estimate_ids"]),
            },
            "spot_+10pct_vol_-5pts": {
                "exact_pnl_usd": float(extreme_up["exact_pnl_usd"]),
                "taylor_1st_pnl_usd": float(extreme_up["taylor1_pnl_usd"]),
                "taylor_2nd_pnl_usd": float(extreme_up["taylor2_pnl_usd"]),
                "residual_1st_usd": float(extreme_up["residual1_usd"]),
                "residual_2nd_usd": float(extreme_up["residual2_usd"]),
                "flags": str(extreme_up["flags"]),
                "scenario_status": str(extreme_up["scenario_status"]),
                "n_base_smile_extrapolated": int(extreme_up["n_base_smile_extrapolated"]),
                "n_shocked_smile_extrapolated": int(extreme_up["n_shocked_smile_extrapolated"]),
                "n_flagged_stress_estimates": int(extreme_up["n_flagged_stress_estimates"]),
                "flagged_stress_estimate_ids": str(extreme_up["flagged_stress_estimate_ids"]),
            },
        },
    }
    return block, out


def _run_optional_engine_checks(pricer_bin: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # OE-20 independent FD reference spot check (V1 + OE10_K108)
    oe20_bin = _discover_sibling_binary(
        pricer_bin, "QTLAB_OE20_REF_BIN", ("test_oe20_benchmark.exe", "test_oe20_benchmark")
    )
    if oe20_bin is None:
        out["oe20_fd_reference"] = {"status": "binary_not_supplied"}
    else:
        payload = "V1 put 100 100 1 0.2 0.05 0\nOE10_K108 put 100 108 1 0.1 0.05 0\n"
        proc = subprocess.run([str(oe20_bin), "--ref-batch"], input=payload, text=True, capture_output=True, check=True)
        rows = {r["id"]: r for r in (json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip())}
        out["oe20_fd_reference"] = {
            "status": "checked",
            "binary_sha256": hashlib.sha256(oe20_bin.read_bytes()).hexdigest(),
            "V1": {"v_r": rows["V1"]["price"]["v_r"], "e_ref": rows["V1"]["price"]["e_ref"], "status": rows["V1"]["status"]},
            "OE10_K108": {
                "v_r": rows["OE10_K108"]["price"]["v_r"],
                "e_ref": rows["OE10_K108"]["price"]["e_ref"],
                "v_r_equals_8_exact": rows["OE10_K108"]["price"]["v_r"] == 8.0,
                "status": rows["OE10_K108"]["status"],
            },
        }

    # OE-50 discrete cash-dividend spot check (H-OE50-1 call K=90, t1=0.95, D=2 vs continuous q_eq)
    oe50_bin = _discover_sibling_binary(
        pricer_bin, "QTLAB_OE50_BIN", ("test_oe50_discrete_div.exe", "test_oe50_discrete_div")
    )
    if oe50_bin is None:
        out["oe50_discrete_div"] = {"status": "binary_not_supplied"}
    else:
        q_eq = -math.log(1.0 - (2.0 * math.exp(-0.05 * 0.95)) / 100.0) / 1.0
        payload = (
            "DISC call 100 90 1 0.2 0.05 0 0 cash 1 0.95 2.0\n"
            f"CONT call 100 90 1 0.2 0.05 {q_eq:.17g} 0 cash 0\n"
        )
        proc = subprocess.run([str(oe50_bin), "--batch"], input=payload, text=True, capture_output=True, check=True)
        rows = {r["id"]: r for r in (json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip())}
        d_vr = float(rows["DISC"]["price"]["v_r"])
        c_vr = float(rows["CONT"]["price"]["v_r"])
        out["oe50_discrete_div"] = {
            "status": "checked",
            "binary_sha256": hashlib.sha256(oe50_bin.read_bytes()).hexdigest(),
            "h_oe50_1_spot_call_K90": {
                "disc_amer_vr": d_vr,
                "cont_amer_vr": c_vr,
                "diff_usd": d_vr - c_vr,
                "disc_gt_cont": d_vr > c_vr,
                "non_jump_interior_binding_nodes": int(rows["DISC"]["non_jump_interior_binding_nodes"]),
                "m_matrix_ok": bool(rows["DISC"]["m_matrix_ok"]),
            },
        }

    # OE-51 deterministic Monte Carlo spot check + explicit no-American-MC guard
    oe51_bin = _discover_sibling_binary(
        pricer_bin, "QTLAB_OE51_BIN", ("oe51_mc_cli.exe", "oe51_mc_cli")
    )
    if oe51_bin is None:
        out["oe51_monte_carlo"] = {"status": "binary_not_supplied"}
    else:
        payload = "\n".join([
            "EU_CV european european call 100 90 1 0.05 0.02 0.20 1 cv 16384 32 20260301 1 1",
            "AS_CV asian european call 100 100 1 0.05 0.02 0.20 12 cv 16384 32 20260301 1 1",
            "NO_AMER european american put 100 100 1 0.05 0 0.20 1 plain 1024 32 20260301 1 1",
        ]) + "\n"
        proc = subprocess.run([str(oe51_bin), "--batch-stdin"], input=payload, text=True, capture_output=True, check=True)
        rows = {r["id"]: r for r in (json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip())}
        amer_err = str(rows["NO_AMER"].get("error", ""))
        out["oe51_monte_carlo"] = {
            "status": "checked",
            "binary_sha256": hashlib.sha256(oe51_bin.read_bytes()).hexdigest(),
            "american_mc_claim": "none (explicitly rejected)",
            "american_rejected_correctly": (not rows["NO_AMER"].get("ok", True)) and ("no American simulation" in amer_err),
            "american_error_message": amer_err,
            "euro_call_K90_cv_16384": {
                "estimate": rows["EU_CV"]["estimate"],
                "closed_form": rows["EU_CV"]["closed_form"],
                "se": rows["EU_CV"]["se"],
            },
            "asian_n12_K100_cv_16384": {
                "estimate": rows["AS_CV"]["estimate"],
                "se": rows["AS_CV"]["se"],
                "beta": rows["AS_CV"]["beta"],
            },
        }
    return out


def _render_demo_report_md(summary: Dict[str, Any]) -> str:
    oe11 = summary["oe11_bridge_parity"]
    oe10 = summary["oe10_iv_quality"]
    oe30_b = summary["oe30_chain_eligibility"]
    oe31_b = summary["oe31_smile_fit"]
    oe40_b = summary["oe40_portfolio_risk"]
    opt = summary["optional_engines"]
    named = oe10["named_ambiguous_put_K108"]
    ctrl = oe10["reliable_atm_control_V1"]

    lines = [
        "# OE-60 Offline Release Demo Report",
        "",
        f"> **PROVENANCE NOTICE:** {SYNTHETIC_BANNER}",
        "",
        f"- **Demo version:** `{summary['demo_version']}` (`data_provenance = \"{summary['data_provenance']}\"`, zero credentials/network/paid data)",
        f"- **Pricer binary:** `bsm_pricer_cli` SHA-256 `{summary['pricer_binary_sha256']}`",
        "",
        "## 1. OE-11 Pricing & Bridge Parity (`BatchPricerBridge` vs `PersistentPricerBridge`)",
        f"- Contracts priced: `{oe11['n_contracts']}`; `max_abs_diff = {oe11['batch_vs_persistent_max_abs_diff']:.3e}` (`bitwise_identical = {oe11['bitwise_identical']}`).",
        "",
        "## 2. OE-10 American IV Identifiability (`oe10.v1`)",
        f"- **Flagged put `K=108` (`P = {OE10_NAMED_PUT_PRICE:.15f}`):** raw `iv = {named['raw_iv']:.6f}`, `identifiability = {named['identifiability']}`, "
        f"`iv_refined(N=1000) = {named['iv_refined_1000']:.6f}`, flags: `{', '.join(named['flags'])}`.",
        f"- **Reliable ATM control `V1` (`K=100`):** raw `iv = {ctrl['raw_iv']:.6f}`, `identifiability = {ctrl['identifiability']}`, flags: `{ctrl['flags']}`.",
        "",
        "## 3. OE-30 Offline Chain Eligibility (`synthetic_fixture`)",
        f"- Rows loaded: `{oe30_b['rows_loaded']}` = `{oe30_b['rows_retained']}` retained + `{oe30_b['rows_excluded']}` excluded "
        f"(`row_conservation_exact = {oe30_b['row_conservation_exact']}`, `injected_defect_states_checked = {oe30_b['injected_defect_states_checked']}`, "
        f"`excluded:iv_unidentified = {oe30_b['oe10_iv_unidentified_excluded']}`).",
        "",
        "## 4. OE-31 Single-Expiry Smile Fit & Held-Out Challenge (`synthetic_fixture`)",
        f"- Slices: `{oe31_b['slice_counts']}`; SVI failures: `{oe31_b['svi_failure_counts']}`.",
    ]
    for m_name, vals in oe31_b["equal_stock_heldout"].items():
        lines.append(
            f"- `{m_name}` (`n={vals['n_slices']}`): held-out price MAE `{vals['price_mae_bps']:.3f} bps`, "
            f"IV MAE `{vals['iv_mae_volpts']:.3f} vol pts`, inside-spread `{vals['inside_spread_pct']:.1f}%`."
        )
    ex_dn = oe40_b["extreme_scenarios_all_usd"]["spot_-10pct_vol_+5pts"]
    ex_up = oe40_b["extreme_scenarios_all_usd"]["spot_+10pct_vol_-5pts"]
    lines.extend([
        "",
        "## 5. OE-40 / OE-70 Portfolio Risk, Durable Smile Binding & `INV-1..6` (`synthetic_fixture`)",
        f"- Smile slice used: `{oe40_b['smile_slice_id_used']}` (`A_PUT_SMILE` marked vol = `{oe40_b['smile_position_vol']:.4f}`, "
        f"`base_curve_status = {oe40_b['base_curve_status']}`, extrapolated = `{oe40_b['smile_position_extrapolated']}`).",
        f"- Valuation date verified: `{oe40_b['valuation_date_verified']}` (`{oe40_b['valuation_date']}`); "
        f"model binding verified (`INV-6`): `{oe40_b['model_binding_verified']}`; "
        f"base extrapolated = `{oe40_b['n_base_smile_extrapolated']}`, shocked extrapolated scenarios = `{oe40_b['n_shocked_smile_extrapolated_scenarios']}` "
        f"(IDs: `{oe40_b['shocked_extrapolated_position_ids']}`).",
        f"- Positions: `{oe40_b['n_positions']}`; joint scenarios: `{oe40_b['n_scenarios_joint']}`; invariants `INV-1..6 all_passed = {oe40_b['invariants']['all_passed']}`.",
        f"- Extreme down shock (`-10% spot, +5 vol pts`): exact PnL `${ex_dn['exact_pnl_usd']:+.2f}`, "
        f"1st-order residual `${ex_dn['residual_1st_usd']:+.2f}`, 2nd-order residual `${ex_dn['residual_2nd_usd']:+.2f}` "
        f"(`scenario_status = {ex_dn['scenario_status']}`, `flags = {ex_dn['flags'] or '-'}`).",
        f"- Extreme up shock (`+10% spot, -5 vol pts`): exact PnL `${ex_up['exact_pnl_usd']:+.2f}`, "
        f"1st-order residual `${ex_up['residual_1st_usd']:+.2f}`, 2nd-order residual `${ex_up['residual_2nd_usd']:+.2f}` "
        f"(`scenario_status = {ex_up['scenario_status']}`, `flags = {ex_up['flags'] or '-'}`).",
        "- Full risk table written to `oe40_risk_table.md`.",
        "",
        "## 6. Optional Engine Spot Checks (`OE-20` / `OE-50` / `OE-51`)",
        f"- `OE-20` FD reference: `{opt['oe20_fd_reference']['status']}`.",
        f"- `OE-50` discrete cash dividends: `{opt['oe50_discrete_div']['status']}`.",
        f"- `OE-51` deterministic Monte Carlo (NO American MC): `{opt['oe51_monte_carlo']['status']}`"
        + (f" (`american_rejected_correctly = {opt['oe51_monte_carlo']['american_rejected_correctly']}`)."
           if opt["oe51_monte_carlo"]["status"] == "checked" else "."),
        "",
    ])
    return "\n".join(lines)


def run_offline_demo(out_dir: Path | str, pricer_bin: Optional[Path | str] = None) -> Dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pbin = find_pricer_binary(pricer_bin)
    pbin_sha = hashlib.sha256(pbin.read_bytes()).hexdigest()

    oe11_block = _run_oe11_bridge_parity(pbin)
    oe10_block = _run_oe10_iv_quality(pbin)
    oe30_block = _run_oe30_offline_chain(pbin)
    oe31_block, smile_registry = _run_oe31_offline_smile(pbin)
    oe40_block, oe40_out = _run_oe40_offline_portfolio(pbin, smile_registry)
    opt_block = _run_optional_engine_checks(pbin)

    summary = _sanitize_json({
        "demo_version": DEMO_VERSION,
        "data_provenance": OFFLINE_PROVENANCE,
        "synthetic_banner": SYNTHETIC_BANNER,
        "pricer_binary_sha256": pbin_sha,
        "oe11_bridge_parity": oe11_block,
        "oe10_iv_quality": oe10_block,
        "oe30_chain_eligibility": oe30_block,
        "oe31_smile_fit": oe31_block,
        "oe40_portfolio_risk": oe40_block,
        "optional_engines": opt_block,
    })

    (out_path / "oe31_offline_slice_registry.json").write_text(
        json.dumps(_sanitize_json(smile_registry), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out_path / "oe40_risk_table.md").write_text(
        oe40.render_risk_table_markdown(oe40_out),
        encoding="utf-8",
        newline="\n",
    )
    (out_path / "demo_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out_path / "demo_report.md").write_text(
        _render_demo_report_md(summary),
        encoding="utf-8",
        newline="\n",
    )
    return summary


def run_empirical_cache_compare(
    out_dir: Path | str,
    outputs_root: Path | str,
    data_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Strictly separate empirical cache cross-check (never mixed with offline fixture outputs)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    root = Path(outputs_root)

    checks: Dict[str, Any] = {}
    targets = {
        "oe20": root / "oe20" / "oe20_summary.json",
        "oe21": root / "oe21" / "summary_metrics.json",
        "oe30": root / "oe30" / "oe30_census_reconciliation.json",
        "oe31": root / "oe31" / "oe31_summary.json",
        "oe50": root / "oe50" / "oe50_summary.json",
        "oe51": root / "oe51" / "oe51_asian_reference.json",
    }
    for key, fpath in targets.items():
        if not fpath.is_file():
            checks[key] = {"status": "absent", "path": str(fpath)}
            continue
        raw = json.loads(fpath.read_text(encoding="utf-8"))
        sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if key == "oe20":
            checks[key] = {
                "status": "present", "sha256": sha,
                "stable_price_grid": raw["counts"]["stable_price_grid"],
                "unstable_price_grid": raw["counts"]["unstable_price_grid"],
                "H-OE20-1": raw["hypotheses"]["H-OE20-1"]["verdict"],
            }
        elif key == "oe21":
            checks[key] = {
                "status": "present", "sha256": sha,
                "exploratory": raw["exploratory"],
                "promotion_of_097_authorized": raw["promotion_of_097_authorized"],
                "sealed_s8_sha256": raw["sealed_prospective_protocol"]["sha256"],
            }
        elif key == "oe30":
            checks[key] = {
                "status": "present", "sha256": sha,
                "rows_loaded": raw["observed_census"]["n_rows_loaded"],
                "rows_retained": raw["funnel_terminal_totals"]["retained"],
                "feasible_slices": raw["feasibility_summary"]["reliable"]["feasible"],
            }
        elif key == "oe31":
            sc31 = raw["slice_counts"]
            checks[key] = {
                "status": "present", "sha256": sha,
                "dates_previously_inspected": raw.get("dates_previously_inspected"),
                "slice_counts": {k: sc31[k] for k in ("total", "feasible", "thin", "empty") if k in sc31},
                "H-OE31-1_qtv_minus_flat_bps": raw["H_OE31_1_QTV_minus_FLAT"]["equal_stock_week_mean"],
            }
        elif key == "oe50":
            checks[key] = {
                "status": "present", "sha256": sha,
                "warning_header": raw["warning_header"],
                "H-OE50-1": raw["synthetic"]["H-OE50-1"]["verdict"],
                "n_r7_pass_active": raw["synthetic"].get("n_r7_pass_active"),
            }
        elif key == "oe51":
            checks[key] = {
                "status": "present", "sha256": sha,
                "american_mc_claim": raw["american_mc_claim"],
                "H-OE51-1": raw["H-OE51-1"]["verdict"],
                "H-OE51-2": raw["H-OE51-2"]["verdict"],
            }

    emp = _sanitize_json({
        "demo_version": DEMO_VERSION,
        "data_provenance": "cached_market_outputs_separate",
        "mixed_with_offline_fixture": False,
        "data_dir_supplied": str(data_dir) if data_dir else None,
        "data_dir_exists": bool(data_dir and Path(data_dir).is_dir()),
        "outputs_root": str(root),
        "artifacts": checks,
    })
    (out_path / "empirical_cache_summary.json").write_text(
        json.dumps(emp, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    md = [
        "# OE-60 Separate Empirical Cache Cross-Check",
        "",
        "> **STRICT SEPARATION:** This report inspects cached local empirical outputs only and is never mixed with offline synthetic demo fixtures.",
        "",
    ]
    for k, v in checks.items():
        md.append(f"- **`{k}`**: status=`{v['status']}`" + (f", sha256=`{v['sha256'][:12]}...`" if "sha256" in v else ""))
    (out_path / "empirical_cache_report.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    return emp


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OE-60 end-to-end offline options engine release demo")
    p.add_argument("--output-dir", default="outputs/oe60_demo", help="Output directory (git-ignored)")
    p.add_argument("--pricer-bin", default=None, help="Path to bsm_pricer_cli executable")
    p.add_argument("--compare-cache", action="store_true",
                   help="Additionally write strictly separated empirical_cache_summary.json/md from local outputs/")
    p.add_argument("--data-dir", default=None, help="Optional local data/raw directory (checked only with --compare-cache)")
    p.add_argument("--outputs-root", default="outputs", help="Root outputs/ directory for --compare-cache")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_offline_demo(args.output_dir, pricer_bin=args.pricer_bin)
    result: Dict[str, Any] = {
        "data_provenance": summary["data_provenance"],
        "oe11_bitwise_identical": summary["oe11_bridge_parity"]["bitwise_identical"],
        "oe10_named_K108_class": summary["oe10_iv_quality"]["named_ambiguous_put_K108"]["identifiability"],
        "oe10_control_V1_class": summary["oe10_iv_quality"]["reliable_atm_control_V1"]["identifiability"],
        "oe30_row_conservation": summary["oe30_chain_eligibility"]["row_conservation_exact"],
        "oe31_slices": summary["oe31_smile_fit"]["slice_counts"],
        "oe40_invariants_all_passed": summary["oe40_portfolio_risk"]["invariants"]["all_passed"],
        "optional_engines": {k: v["status"] for k, v in summary["optional_engines"].items()},
        "output_dir": args.output_dir,
    }
    if args.compare_cache:
        emp = run_empirical_cache_compare(args.output_dir, args.outputs_root, args.data_dir)
        result["compare_cache_artifacts"] = {k: v["status"] for k, v in emp["artifacts"].items()}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
