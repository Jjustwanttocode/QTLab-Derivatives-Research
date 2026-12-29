"""OE-80 Multi-Expiry Surface Benchmark, Portfolio Stress & Falsification Harness.

Runs a reproducible offline benchmark across:
  * 4 calibration methods: ``CNCS`` (default strict, ``repair=False``),
    ``CNCS_REPAIR`` (opt-in ``repair=True, repair_metric="spread_l1"``),
    ``SSVI`` (Gatheral & Jacquier 2014 Eq. 4.1 with Theorem 4.1/4.2 enforcement), and
    ``OE31_LINEARTOTALVAR`` (unconstrained read-only OE-31 baseline).
  * 6 synthetic data families (``F1``..``F5`` + all 10 ``F6`` deliberate inconsistency
    sub-cases) across both ``DEV`` (``DEV_SEED=20260801``) and ``VAL`` (``VAL_SEED=20260901``).
  * Independent dual qualification via ``oe80_validator.audit_interpolated_cells`` AND
    ``oe80_validator.audit_quote_fit``, common-query vs per-method holdout scoring,
    discrete delta/gamma stability, LP bound widths, wall time, and ``tracemalloc`` RAM.
  * Special exact/boundary checks: tiny-exact IPM == Simplex == vertex enumeration,
    non-unique wide spreads, and 14x35 scaling benchmark.
  * Complete signed 2-underlying ``oe40.book.v3`` portfolio stress test across all 35
    spot x vol shocks under both ``sticky_strike`` and ``sticky_moneyness`` via real
    ``bsm_pricer_cli``, including calendar/butterfly/vertical/offsetting/OE-70 smile/
    flat/stock legs, shared-variable vs naive LP bounds, ``price_only``,
    ``outside_surface_support``, ``invalid_stressed_surface``, analytic BSM vs C++ parity,
    and mandatory ``INV-1..9``.
  * 5 explicit falsification traps (broken interpolator, switched ticker, stale digest,
    wrong forward, dropped warning).

Pure NumPy + Python stdlib (zero SciPy / zero CVXPY).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import oe40_risk as oe40
from . import oe80_fixtures as fix
from . import oe80_surface as surf_mod
from . import oe80_validator as val_mod
from .oe80_lp_qp import solve_lp_ipm, solve_lp_simplex
from .pricer_bridge import BatchPricerBridge, find_pricer_binary

BENCHMARK_SCHEMA_VERSION = "oe80.benchmark.v1"
METHODS: Tuple[str, ...] = ("CNCS", "CNCS_REPAIR", "SSVI", "OE31_LINEARTOTALVAR")
BENCHMARK_FAMILIES: Tuple[str, ...] = (
    "F1_FLAT_BSM",
    "F2_COHERENT_SKEW_SSVI",
    "F3_TERM_STRUCTURE_REGIME",
    "F4_MERTON_JUMP_DIFFUSION",
    "F5_SPARSE_IRREGULAR_WIDE_SPREAD",
)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    f = float(v)
    return None if not math.isfinite(f) else (0.0 if f == 0.0 else f)


def _mean_or_none(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _max_or_none(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(max(vals))


def _make_surface_eval_fn(surface: surf_mod.CalibratedSurface) -> Callable[[float, float], float]:
    def _eval(xq: float, Tq: float) -> float:
        res = surf_mod.query_surface(surface, float(xq), float(Tq), is_normalized_x=True)
        if res["abstained"] or res["c_norm"] is None:
            return float("nan")
        return float(res["c_norm"])

    return _eval


def _calibrate_method(method: str, bundle: Mapping[str, Any]) -> Tuple[surf_mod.CalibratedSurface, float, float]:
    """Run one calibration method measuring wall time and peak tracemalloc delta (MB)."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    cur_before, _ = tracemalloc.get_traced_memory()
    t0 = time.perf_counter()

    if method == "CNCS":
        surface = surf_mod.calibrate_cncs(bundle, interp="bilinear_sqrt_T", repair=False)
    elif method == "CNCS_REPAIR":
        surface = surf_mod.calibrate_cncs(
            bundle, interp="bilinear_sqrt_T", repair=True, repair_metric="spread_l1"
        )
    elif method == "SSVI":
        surface = surf_mod.calibrate_ssvi(bundle, enforce_theorem41_42=True)
    elif method == "OE31_LINEARTOTALVAR":
        surface = surf_mod.calibrate_oe31_baseline(bundle)
    else:
        raise ValueError(f"Unknown method: {method!r}")

    wall_s = time.perf_counter() - t0
    _, peak_after = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    peak_mb = max(0.0, float(peak_after - cur_before) / (1024.0 * 1024.0))
    return surface, float(wall_s), float(peak_mb)


def _compute_grid_risk_instability(surface: surf_mod.CalibratedSurface) -> Dict[str, Optional[float]]:
    """Measure discrete delta/gamma stability across interior strike knots of ``c_grid``."""
    if surface.status not in ("ok", "repaired") or not surface.x_grid or not surface.c_grid:
        return {"max_delta_jump": None, "max_abs_gamma": None, "max_gamma_jump": None}
    x = np.array(surface.x_grid, dtype=np.float64)
    c = np.array(surface.c_grid, dtype=np.float64)
    M, N = c.shape
    if N < 3:
        return {"max_delta_jump": 0.0, "max_abs_gamma": 0.0, "max_gamma_jump": 0.0}

    max_d_jump = 0.0
    max_g_abs = 0.0
    max_g_jump = 0.0
    for m in range(M):
        slopes = np.diff(c[m]) / np.diff(x)
        if slopes.size >= 2:
            d_jumps = np.abs(np.diff(slopes))
            max_d_jump = max(max_d_jump, float(np.max(d_jumps)))
            gammas = []
            for j in range(1, N - 1):
                dx_avg = 0.5 * float(x[j + 1] - x[j - 1])
                g_val = float(slopes[j] - slopes[j - 1]) / max(dx_avg, 1e-12)
                gammas.append(g_val)
            if gammas:
                g_arr = np.array(gammas, dtype=np.float64)
                max_g_abs = max(max_g_abs, float(np.max(np.abs(g_arr))))
                if g_arr.size >= 2:
                    max_g_jump = max(max_g_jump, float(np.max(np.abs(np.diff(g_arr)))))
    return {
        "max_delta_jump": float(max_d_jump),
        "max_abs_gamma": float(max_g_abs),
        "max_gamma_jump": float(max_g_jump),
    }


def _compute_cell_residual_matrix(surface: surf_mod.CalibratedSurface) -> List[List[float]]:
    """Compute per-knot (M x N) max static arbitrage residual matrix for visualization."""
    if surface.status not in ("ok", "repaired") or not surface.x_grid or not surface.c_grid:
        return []
    x = np.array(surface.x_grid, dtype=np.float64)
    c = np.array(surface.c_grid, dtype=np.float64)
    M, N = c.shape
    res = np.zeros((M, N), dtype=np.float64)

    for m in range(M):
        for j in range(N):
            lb = max(1.0 - float(x[j]), 0.0)
            v_b = max(0.0, lb - float(c[m, j]), float(c[m, j]) - 1.0)
            res[m, j] = max(res[m, j], v_b)
        s_anchor = (float(c[m, 0]) - 1.0) / float(x[0])
        res[m, 0] = max(res[m, 0], max(0.0, -1.0 - s_anchor, s_anchor))
        slopes = [s_anchor]
        for j in range(N - 1):
            sj = (float(c[m, j + 1]) - float(c[m, j])) / float(x[j + 1] - x[j])
            slopes.append(sj)
            v_s = max(0.0, -1.0 - sj, sj)
            res[m, j] = max(res[m, j], v_s)
            res[m, j + 1] = max(res[m, j + 1], v_s)
        for j in range(len(slopes) - 1):
            v_bf = max(0.0, slopes[j] - slopes[j + 1])
            res[m, j] = max(res[m, j], v_bf)
    for m in range(M - 1):
        for j in range(N):
            v_cal = max(0.0, float(c[m, j] - c[m + 1, j]))
            res[m, j] = max(res[m, j], v_cal)
            res[m + 1, j] = max(res[m + 1, j], v_cal)

    return [[_safe_float(res[m, j]) or 0.0 for j in range(N)] for m in range(M)]


def _score_family_split(
    family: str,
    split: str,
    seed: int,
    *,
    n_sub_audit: int = 4,
    compute_holdout_bounds: bool = True,
) -> Dict[str, Any]:
    """Run all 4 methods on one ``(family, split)`` with strict dual qualification & common-query scoring."""
    bundle, truth_meta, holdout_queries = fix.generate_family_bundle(family, split=split, seed=seed)
    val_rep = val_mod.validate_quote_bundle_and_normalize(bundle)
    norm_quotes = val_rep["normalized_quotes"]

    method_results: Dict[str, Dict[str, Any]] = {}
    per_method_holdouts: Dict[str, Dict[str, Dict[str, Any]]] = {}
    explorer_slices: Dict[str, Any] = {}

    for method in METHODS:
        surface, wall_s, peak_mb = _calibrate_method(method, bundle)
        usable = surface.status in ("ok", "repaired") and len(surface.x_grid) > 0

        if usable:
            eval_fn = _make_surface_eval_fn(surface)
            x_arr = np.array(surface.x_grid, dtype=np.float64)
            T_arr = np.array([float(e["T_years"]) for e in surface.expiries], dtype=np.float64)
            cell_audit = val_mod.audit_interpolated_cells(x_arr, T_arr, eval_fn, n_sub=n_sub_audit, tol=1e-10)
            quote_audit = val_mod.audit_quote_fit(norm_quotes, eval_fn, tol=1e-9)
            dual_qualified = bool(cell_audit["ok"] and quote_audit["ok"])
        else:
            cell_audit = {
                "ok": False,
                "max_bound_viol": None,
                "max_slope_viol": None,
                "max_butterfly_viol": None,
                "max_calendar_viol": None,
                "max_total_viol": None,
            }
            quote_audit = {
                "ok": False,
                "n_quotes": len(norm_quotes),
                "n_covered": 0,
                "n_violations": len(norm_quotes),
                "coverage_fraction": 0.0,
                "max_miss_norm": None,
                "max_miss_usd": None,
                "max_miss_spread": None,
            }
            dual_qualified = False

        # Evaluate holdout queries
        q_map: Dict[str, Dict[str, Any]] = {}
        strike_errs_norm: List[float] = []
        strike_errs_usd: List[float] = []
        exp_errs_norm: List[float] = []
        exp_errs_usd: List[float] = []
        all_errs_norm: List[float] = []
        all_errs_usd: List[float] = []
        lp_widths_norm: List[float] = []
        lp_widths_usd: List[float] = []
        iv_unidentified = 0
        iv_weak = 0
        n_abstained = 0
        holdout_rows_export: List[Dict[str, Any]] = []

        do_bounds = bool(compute_holdout_bounds and usable and method == "CNCS")
        # Rebuild CNCS polytope once per surface so holdout LP bounds avoid repeated matrix setup
        A_poly_h = b_poly_h = c_curr_h = None
        x_grid_h = T_grid_h = None
        if do_bounds:
            A_poly_h, b_poly_h, c_curr_h = surf_mod._rebuild_cncs_polytope(surface)
            x_grid_h = np.array(surface.x_grid, dtype=np.float64)
            T_grid_h = np.array([float(e["T_years"]) for e in surface.expiries], dtype=np.float64)
        for hq in holdout_queries:
            qid = str(hq["query_id"])
            res = surf_mod.query_surface(
                surface,
                float(hq["strike"]),
                float(hq["T_years"]),
                option_type=str(hq["option_type"]),
                compute_bounds=False,
                compute_iv=True,
            )
            if do_bounds and not res["abstained"] and A_poly_h is not None and b_poly_h is not None and c_curr_h is not None:
                assert x_grid_h is not None and T_grid_h is not None
                xq_f = float(res["x"])
                Tq_f = float(res["T"])
                DF_f = float(res["D"]) * float(res["F"])
                a_v, cnst = surf_mod._cncs_query_linear_functional(x_grid_h, T_grid_h, xq_f, Tq_f, surface.interpolation_method)
                r_mn = solve_lp_ipm(a_v, A_poly_h, b_poly_h, x0=c_curr_h, tol=1e-8, max_iter=100)
                r_mx = solve_lp_ipm(-a_v, A_poly_h, b_poly_h, x0=c_curr_h, tol=1e-8, max_iter=100)
                if r_mn.status == "optimal" and r_mn.obj is not None:
                    c_lo_v = float(r_mn.obj + cnst)
                    res["c_lo"] = c_lo_v
                    res["price_lo_usd"] = float(DF_f * c_lo_v) if hq["option_type"] == "call" else float(DF_f * (c_lo_v - 1.0 + xq_f))
                if r_mx.status == "optimal" and r_mx.obj is not None:
                    c_hi_v = float(-r_mx.obj + cnst)
                    res["c_hi"] = c_hi_v
                    res["price_hi_usd"] = float(DF_f * c_hi_v) if hq["option_type"] == "call" else float(DF_f * (c_hi_v - 1.0 + xq_f))
            abstained = bool(res["abstained"])
            if abstained:
                n_abstained += 1
                err_norm = None
                err_usd = None
                w_norm = None
                w_usd = None
            else:
                err_norm = abs(float(res["c_norm"]) - float(hq["c_true"]))
                err_usd = abs(float(res["price_usd"]) - float(hq["price_true_usd"]))
                all_errs_norm.append(err_norm)
                all_errs_usd.append(err_usd)
                if hq["holdout_type"] == "held_out_strike":
                    strike_errs_norm.append(err_norm)
                    strike_errs_usd.append(err_usd)
                else:
                    exp_errs_norm.append(err_norm)
                    exp_errs_usd.append(err_usd)

                if res["c_lo"] is not None and res["c_hi"] is not None:
                    w_norm = max(0.0, float(res["c_hi"]) - float(res["c_lo"]))
                    lp_widths_norm.append(w_norm)
                else:
                    w_norm = None
                if res["price_lo_usd"] is not None and res["price_hi_usd"] is not None:
                    w_usd = max(0.0, float(res["price_hi_usd"]) - float(res["price_lo_usd"]))
                    lp_widths_usd.append(w_usd)
                else:
                    w_usd = None

                if res["iv_status"] in ("price_only", "unidentified"):
                    iv_unidentified += 1
                elif res["iv_status"] == "weak":
                    iv_weak += 1

            rec = {
                "query_id": qid,
                "holdout_type": str(hq["holdout_type"]),
                "expiry_date": str(hq["expiry_date"]),
                "T_years": float(hq["T_years"]),
                "strike": float(hq["strike"]),
                "x": float(hq["x"]),
                "option_type": str(hq["option_type"]),
                "c_true": float(hq["c_true"]),
                "price_true_usd": float(hq["price_true_usd"]),
                "abstained": abstained,
                "domain_status": str(res["domain_status"]),
                "reason": str(res["reason"]),
                "bracketing_expiries": list(res["bracketing_expiries"]),
                "c_hat": _safe_float(res["c_norm"]),
                "price_hat_usd": _safe_float(res["price_usd"]),
                "c_lo": _safe_float(res["c_lo"]),
                "c_hi": _safe_float(res["c_hi"]),
                "price_lo_usd": _safe_float(res["price_lo_usd"]),
                "price_hi_usd": _safe_float(res["price_hi_usd"]),
                "abs_err_norm": _safe_float(err_norm),
                "abs_err_usd": _safe_float(err_usd),
                "lp_width_norm": _safe_float(w_norm),
                "lp_width_usd": _safe_float(w_usd),
                "iv_status": str(res["iv_status"]),
                "iv": _safe_float(res["iv"]),
            }
            q_map[qid] = rec
            holdout_rows_export.append(rec)

        per_method_holdouts[method] = q_map
        risk_inst = _compute_grid_risk_instability(surface)

        n_hq = len(holdout_queries)
        method_results[method] = {
            "family": family,
            "split": split,
            "method": method,
            "status": surface.status,
            "surface_sha256": surface.sha256,
            "proof_level": surface.proof_level,
            "repair_applied": bool(surface.repair_applied),
            "dual_qualified": dual_qualified,
            "na_cell_ok": bool(cell_audit["ok"]),
            "max_bound_viol": _safe_float(cell_audit["max_bound_viol"]),
            "max_slope_viol": _safe_float(cell_audit["max_slope_viol"]),
            "max_butterfly_viol": _safe_float(cell_audit["max_butterfly_viol"]),
            "max_calendar_viol": _safe_float(cell_audit["max_calendar_viol"]),
            "max_total_na_viol": _safe_float(cell_audit["max_total_viol"]),
            "quote_fit_ok": bool(quote_audit["ok"]),
            "quote_coverage_fraction": float(quote_audit["coverage_fraction"]),
            "max_quote_miss_norm": _safe_float(quote_audit["max_miss_norm"]),
            "max_quote_miss_usd": _safe_float(quote_audit["max_miss_usd"]),
            "max_quote_miss_spread": _safe_float(quote_audit["max_miss_spread"]),
            "n_holdout_total": n_hq,
            "n_holdout_accepted": n_hq - n_abstained,
            "abstention_rate": float(n_abstained / max(n_hq, 1)),
            "held_out_strike_mae_norm": _mean_or_none(strike_errs_norm),
            "held_out_strike_mae_usd": _mean_or_none(strike_errs_usd),
            "leave_one_expiry_out_mae_norm": _mean_or_none(exp_errs_norm),
            "leave_one_expiry_out_mae_usd": _mean_or_none(exp_errs_usd),
            "overall_holdout_mae_norm": _mean_or_none(all_errs_norm),
            "overall_holdout_mae_usd": _mean_or_none(all_errs_usd),
            "mean_lp_width_norm": _mean_or_none(lp_widths_norm),
            "mean_lp_width_usd": _mean_or_none(lp_widths_usd),
            "iv_unidentified_count": int(iv_unidentified),
            "iv_weak_count": int(iv_weak),
            "risk_instability": risk_inst,
            "wall_seconds": float(wall_s),
            "peak_ram_mb": float(peak_mb),
            "n_expiries": len(surface.expiries),
            "n_x_knots": len(surface.x_grid),
        }

        # Build compact per-expiry slice data for explorer visualizations
        if usable:
            # Evaluate quote overlays on each observed expiry
            quotes_by_exp: Dict[str, List[Dict[str, Any]]] = {str(e["expiry_date"]): [] for e in surface.expiries}
            # Compute LP bands on CNCS knots for the middle expiry (fast & informative for explorer)
            M_e = len(surface.expiries)
            mid_m = M_e // 2
            knot_bands: Dict[str, Dict[str, List[Optional[float]]]] = {}
            if method == "CNCS":
                A_poly, b_poly, c_curr = surf_mod._rebuild_cncs_polytope(surface)
                N_e = len(surface.x_grid)
                ed = str(surface.expiries[mid_m]["expiry_date"])
                lo_list: List[Optional[float]] = []
                hi_list: List[Optional[float]] = []
                for j_idx in range(N_e):
                    e_vec = np.zeros(M_e * N_e, dtype=np.float64)
                    e_vec[mid_m * N_e + j_idx] = 1.0
                    r_mn = solve_lp_ipm(e_vec, A_poly, b_poly, x0=c_curr, tol=1e-8, max_iter=100)
                    r_mx = solve_lp_ipm(-e_vec, A_poly, b_poly, x0=c_curr, tol=1e-8, max_iter=100)
                    lo_list.append(_safe_float(r_mn.obj) if r_mn.status == "optimal" else None)
                    hi_list.append(_safe_float(-r_mx.obj) if (r_mx.status == "optimal" and r_mx.obj is not None) else None)
                knot_bands[ed] = {"c_lo": lo_list, "c_hi": hi_list}

            for q in norm_quotes:
                ed = str(q["expiry_date"])
                q_ev = surf_mod.query_surface(surface, float(q["x"]), float(q["T_years"]), is_normalized_x=True)
                quotes_by_exp[ed].append({
                    "quote_id": str(q["quote_id"]),
                    "option_type": str(q["option_type"]),
                    "strike": float(q["strike"]),
                    "x": float(q["x"]),
                    "c_bid": float(q["c_bid"]),
                    "c_ask": float(q["c_ask"]),
                    "c_mid": float(q["c_mid"]),
                    "c_hat": _safe_float(q_ev["c_norm"]),
                    "bid_usd": float(q["bid"]),
                    "ask_usd": float(q["ask"]),
                })

            explorer_slices[method] = {
                "status": surface.status,
                "proof_level": surface.proof_level,
                "qualifies_bid_ask": bool(surface.qualifies_bid_ask),
                "dual_qualified": dual_qualified,
                "expiries": [
                    {
                        "expiry_date": str(e["expiry_date"]),
                        "T_years": float(e["T_years"]),
                        "D": float(e["D"]),
                        "F": float(e["F"]),
                    }
                    for e in surface.expiries
                ],
                "x_grid": [float(v) for v in surface.x_grid],
                "c_grid": [[float(v) for v in row] for row in surface.c_grid],
                "residual_matrix": _compute_cell_residual_matrix(surface),
                "knot_bands": knot_bands,
                "quotes_by_expiry": quotes_by_exp,
                "holdout_queries": holdout_rows_export,
                "diagnostics": {
                    k: v for k, v in surface.diagnostics.items() if not str(k).endswith("wall_seconds")
                },
            }
        else:
            explorer_slices[method] = {
                "status": surface.status,
                "proof_level": surface.proof_level,
                "qualifies_bid_ask": False,
                "dual_qualified": False,
                "expiries": [],
                "x_grid": [],
                "c_grid": [],
                "residual_matrix": [],
                "knot_bands": {},
                "quotes_by_expiry": {},
                "holdout_queries": holdout_rows_export,
                "diagnostics": {
                    k: v for k, v in surface.diagnostics.items() if not str(k).endswith("wall_seconds")
                },
            }

    # Common-query subset accepted by ALL 4 methods
    common_qids = [
        str(hq["query_id"])
        for hq in holdout_queries
        if all(not per_method_holdouts[m][str(hq["query_id"])]["abstained"] for m in METHODS)
    ]
    n_common = len(common_qids)
    for method in METHODS:
        qm = per_method_holdouts[method]
        c_strike_n = [float(qm[q]["abs_err_norm"]) for q in common_qids if qm[q]["holdout_type"] == "held_out_strike"]
        c_strike_u = [float(qm[q]["abs_err_usd"]) for q in common_qids if qm[q]["holdout_type"] == "held_out_strike"]
        c_exp_n = [float(qm[q]["abs_err_norm"]) for q in common_qids if qm[q]["holdout_type"] == "leave_one_expiry_out"]
        c_exp_u = [float(qm[q]["abs_err_usd"]) for q in common_qids if qm[q]["holdout_type"] == "leave_one_expiry_out"]
        c_all_n = [float(qm[q]["abs_err_norm"]) for q in common_qids]
        c_all_u = [float(qm[q]["abs_err_usd"]) for q in common_qids]
        method_results[method].update({
            "n_common_queries": n_common,
            "common_query_fraction": float(n_common / max(len(holdout_queries), 1)),
            "common_strike_mae_norm": _mean_or_none(c_strike_n),
            "common_strike_mae_usd": _mean_or_none(c_strike_u),
            "common_expiry_mae_norm": _mean_or_none(c_exp_n),
            "common_expiry_mae_usd": _mean_or_none(c_exp_u),
            "common_overall_mae_norm": _mean_or_none(c_all_n),
            "common_overall_mae_usd": _mean_or_none(c_all_u),
        })

    return {
        "family": family,
        "split": split,
        "seed": int(seed),
        "truth_meta": truth_meta,
        "n_quotes": len(norm_quotes),
        "n_holdout_queries": len(holdout_queries),
        "n_common_queries": n_common,
        "methods": method_results,
        "explorer_slices": explorer_slices,
    }


def _score_f6_inconsistency_split(split: str, seed: int) -> Dict[str, Any]:
    """Run all 10 F6 deliberate inconsistency sub-cases across CNCS (strict) & CNCS_REPAIR."""
    subcase_rows: List[Dict[str, Any]] = []
    for subcase in fix.F6_SUBCASES:
        bundle, truth_meta, _ = fix.generate_family_bundle(
            "F6_DELIBERATE_INCONSISTENCY", split=split, seed=seed, subcase=subcase
        )
        v_rep = val_mod.validate_quote_bundle_and_normalize(bundle)
        s_strict, w_strict, _ = _calibrate_method("CNCS", bundle)
        s_repair, w_repair, _ = _calibrate_method("CNCS_REPAIR", bundle)

        repair_na_ok = False
        if s_repair.status in ("ok", "repaired") and len(s_repair.x_grid) > 0:
            x_a = np.array(s_repair.x_grid, dtype=np.float64)
            T_a = np.array([float(e["T_years"]) for e in s_repair.expiries], dtype=np.float64)
            ev = _make_surface_eval_fn(s_repair)
            repair_na_ok = bool(val_mod.audit_interpolated_cells(x_a, T_a, ev, n_sub=3, tol=1e-10)["ok"])

        subcase_rows.append({
            "split": split,
            "subcase": subcase,
            "expected_validator_ok": bool(truth_meta.get("expected_validator_ok", False)),
            "expected_conflict_type": str(truth_meta.get("expected_conflict_type", "")),
            "validator_ok": bool(v_rep["ok"]),
            "validator_rejection_reason": v_rep["rejection_reason"],
            "cncs_strict_status": s_strict.status,
            "cncs_strict_rejection_reason": s_strict.diagnostics.get("rejection_reason"),
            "cncs_strict_n_conflicts": len(s_strict.diagnostics.get("conflicts", [])),
            "cncs_strict_conflicts": s_strict.diagnostics.get("conflicts", [])[:10],
            "cncs_strict_farkas_bTy": _safe_float(s_strict.diagnostics.get("farkas_bTy")),
            "cncs_strict_farkas_norm_ATy": _safe_float(s_strict.diagnostics.get("farkas_norm_ATy")),
            "cncs_strict_wall_seconds": w_strict,
            "cncs_repair_status": s_repair.status,
            "cncs_repair_applied": bool(s_repair.repair_applied),
            "cncs_repair_n_adjusted": int(s_repair.repair_audit.get("n_adjusted_quotes", 0)),
            "cncs_repair_total_usd_adj": _safe_float(s_repair.repair_audit.get("total_usd_adjustment")),
            "cncs_repair_na_cell_ok": repair_na_ok,
            "cncs_repair_wall_seconds": w_repair,
        })

    n_strict_rejected = sum(1 for r in subcase_rows if r["cncs_strict_status"] in ("rejected", "infeasible"))
    return {
        "family": "F6_DELIBERATE_INCONSISTENCY",
        "split": split,
        "seed": int(seed),
        "n_subcases": len(subcase_rows),
        "n_strict_blocked": n_strict_rejected,
        "all_strict_blocked": n_strict_rejected == len(subcase_rows),
        "subcases": subcase_rows,
    }


# --------------------------------------------------------------------------------------
# Special Benchmarks: Tiny Exact, Non-Unique Wide, Scaling
# --------------------------------------------------------------------------------------
def run_special_benchmarks(include_scaling: bool = True) -> Dict[str, Any]:
    """Run tiny-exact (IPM == Simplex == vertices), non-unique wide, and 14x35 scaling checks."""
    # 1. Tiny exact 2x3 polytope
    tiny_bundle, tiny_meta = fix.generate_tiny_exact_bundle(seed=fix.DEV_SEED)
    tiny_surf = surf_mod.calibrate_cncs(tiny_bundle, repair=False)
    A_poly, b_poly, c_curr = surf_mod._rebuild_cncs_polytope(tiny_surf)
    n_vars = c_curr.shape[0]
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[1] = 1.0  # ATM call at m=0, j=1 (x=1.0)

    ipm_min = solve_lp_ipm(c_obj, A_poly, b_poly, x0=c_curr, tol=1e-11, max_iter=120)
    ipm_max = solve_lp_ipm(-c_obj, A_poly, b_poly, x0=c_curr, tol=1e-11, max_iter=120)
    spx_min = solve_lp_simplex(c_obj, A_poly, b_poly, tol=1e-11, max_iter=2000)
    spx_max = solve_lp_simplex(-c_obj, A_poly, b_poly, tol=1e-11, max_iter=2000)
    v_st_min, v_val_min, _, n_verts_min, _ = val_mod.enumerate_lp_vertices(A_poly, b_poly, c_obj, tol=1e-10)
    v_st_max, v_val_max, _, n_verts_max, _ = val_mod.enumerate_lp_vertices(A_poly, b_poly, -c_obj, tol=1e-10)

    min_vals = [float(ipm_min.obj), float(spx_min.obj), float(v_val_min)]  # type: ignore[arg-type]
    max_vals = [float(-ipm_max.obj), float(-spx_max.obj), float(-v_val_max)]  # type: ignore[arg-type]
    min_spread = max(min_vals) - min(min_vals)
    max_spread = max(max_vals) - min(max_vals)

    tiny_exact = {
        "surface_status": tiny_surf.status,
        "n_grid_vars": int(n_vars),
        "n_polytope_rows": int(A_poly.shape[0]),
        "n_feasible_vertices": int(n_verts_min),
        "min_ipm": min_vals[0],
        "min_simplex": min_vals[1],
        "min_vertices": min_vals[2],
        "max_ipm": max_vals[0],
        "max_simplex": max_vals[1],
        "max_vertices": max_vals[2],
        "min_max_discrepancy": float(max(min_spread, max_spread)),
        "all_agree_1e8": bool(
            ipm_min.status == "optimal"
            and ipm_max.status == "optimal"
            and spx_min.status == "optimal"
            and spx_max.status == "optimal"
            and v_st_min == "optimal"
            and v_st_max == "optimal"
            and max(min_spread, max_spread) < 1e-8
        ),
        "truth_meta": tiny_meta,
    }

    # 2. Non-unique wide spreads
    wide_bundle, wide_meta = fix.generate_nonunique_wide_bundle(seed=fix.DEV_SEED)
    wide_val = val_mod.validate_quote_bundle_and_normalize(wide_bundle)
    wide_params = wide_meta.get("params", wide_meta)
    sig_lo = float(wide_params["sigma_lo"])
    sig_hi = float(wide_params["sigma_hi"])
    lo_ok = val_mod.audit_quote_fit(
        wide_val["normalized_quotes"], lambda x, T: val_mod.bsm_norm_call(x, T, sig_lo), tol=1e-9
    )["ok"]
    hi_ok = val_mod.audit_quote_fit(
        wide_val["normalized_quotes"], lambda x, T: val_mod.bsm_norm_call(x, T, sig_hi), tol=1e-9
    )["ok"]
    wide_surf = surf_mod.calibrate_cncs(wide_bundle, repair=False)
    T_mid = float(wide_surf.expiries[len(wide_surf.expiries) // 2]["T_years"])
    q_atm = surf_mod.query_surface(wide_surf, 1.0, T_mid, is_normalized_x=True, compute_bounds=True)
    w_norm = float(q_atm["c_hi"] - q_atm["c_lo"]) if (q_atm["c_lo"] is not None and q_atm["c_hi"] is not None) else 0.0
    w_usd = (
        float(q_atm["price_hi_usd"] - q_atm["price_lo_usd"])
        if (q_atm["price_lo_usd"] is not None and q_atm["price_hi_usd"] is not None)
        else 0.0
    )
    nonunique_wide = {
        "surface_status": wide_surf.status,
        "sigma_lo": sig_lo,
        "sigma_hi": sig_hi,
        "both_truths_strictly_feasible": bool(lo_ok and hi_ok),
        "atm_T": T_mid,
        "atm_c_lo": _safe_float(q_atm["c_lo"]),
        "atm_c_hat": _safe_float(q_atm["c_norm"]),
        "atm_c_hi": _safe_float(q_atm["c_hi"]),
        "atm_width_norm": w_norm,
        "atm_width_usd": w_usd,
        "point_inside_bounds": bool(
            q_atm["c_lo"] is not None
            and q_atm["c_hi"] is not None
            and float(q_atm["c_lo"]) - 1e-8 <= float(q_atm["c_norm"]) <= float(q_atm["c_hi"]) + 1e-8
        ),
        "materially_wide": bool(w_norm > 0.01 and w_usd > 1.0),
    }

    # 3. 14x35 scaling benchmark
    scaling: Optional[Dict[str, Any]] = None
    if include_scaling:
        sc_bundle, sc_meta = fix.generate_scaling_bundle(n_expiries=14, n_strikes=35, seed=fix.DEV_SEED)
        sc_surf, sc_wall, sc_ram = _calibrate_method("CNCS", sc_bundle)
        scaling = {
            "n_expiries": int(sc_meta["n_expiries"]),
            "n_strikes": int(sc_meta["n_strikes"]),
            "n_grid_vars": int(sc_surf.diagnostics.get("n_grid_vars", 0)),
            "n_quotes": len(sc_bundle["quotes"]),
            "n_na_constraints": int(sc_surf.diagnostics.get("n_na_constraints", 0)),
            "status": sc_surf.status,
            "qualifies_bid_ask": bool(sc_surf.qualifies_bid_ask),
            "na_knot_ok": bool(sc_surf.no_arbitrage_audit.get("ok", False)),
            "quote_fit_ok": bool(sc_surf.quote_fit_audit.get("ok", False)),
            "wall_seconds": float(sc_wall),
            "peak_ram_mb": float(sc_ram),
            "stage1_iterations": sc_surf.diagnostics.get("stage1_iterations"),
            "stage2_iterations": sc_surf.diagnostics.get("stage2_iterations"),
            "stage2_primal_res": _safe_float(sc_surf.diagnostics.get("stage2_primal_res")),
            "stage2_dual_res": _safe_float(sc_surf.diagnostics.get("stage2_dual_res")),
            "stage2_comp_gap": _safe_float(sc_surf.diagnostics.get("stage2_comp_gap")),
            "stage2_cond_est": _safe_float(sc_surf.diagnostics.get("stage2_cond_est")),
        }

    return {
        "tiny_exact": tiny_exact,
        "nonunique_wide": nonunique_wide,
        "scaling_14x35": scaling,
    }


# --------------------------------------------------------------------------------------
# Signed 2-Underlying Portfolio Stress Scenario (INV-1..9 + Edge Cases)
# --------------------------------------------------------------------------------------
def _make_low_vol_bundle(
    *,
    sigma: float = 0.06,
    surface_id: str = "SYN_LOWVOL_CNCS",
    ticker: str = "SYN_LV",
    valuation_date: str = "2026-08-03",
    spot: float = 100.0,
    rate: float = 0.04,
    dividend: float = 0.01,
) -> Dict[str, Any]:
    """Construct a clean low-vol European BSM bundle for price_only & invalid_stressed_surface checks."""
    import datetime

    val_d = datetime.date.fromisoformat(valuation_date)
    dtes = (30, 90, 180)
    xs = (0.80, 0.90, 1.00, 1.15, 1.30, 1.50)
    expiries: List[Dict[str, Any]] = []
    quotes: List[Dict[str, Any]] = []
    q_idx = 0
    for dte in dtes:
        ed = (val_d + datetime.timedelta(days=dte)).isoformat()
        T_y = dte / 365.0
        D_val = math.exp(-rate * T_y)
        F_val = spot * math.exp((rate - dividend) * T_y)
        DF = D_val * F_val
        expiries.append({
            "expiry_date": ed,
            "T_years": T_y,
            "rate": rate,
            "dividend": dividend,
            "D": D_val,
            "F": F_val,
        })
        for x in xs:
            c_true = val_mod.bsm_norm_call(x, T_y, sigma)
            lb = max(1.0 - x, 0.0)
            time_val = max(c_true - lb, 0.0)
            if x >= 1.25 and time_val < 1e-6:
                half_s = 2e-7
            elif time_val < 1e-4:
                half_s = max(1e-6, 0.01 * time_val)
            else:
                half_s = max(5e-5, 0.01 * time_val)
            c_bid = max(lb, c_true - half_s)
            c_ask = min(1.0, c_true + half_s)
            quotes.append({
                "quote_id": f"lv_{q_idx:03d}",
                "expiry_date": ed,
                "option_type": "call",
                "strike": float(x * F_val),
                "bid": float(c_bid * DF),
                "ask": float(c_ask * DF),
            })
            q_idx += 1
    return {
        "schema_version": "oe80.quotes.v1",
        "surface_id": surface_id,
        "ticker": ticker,
        "valuation_date": valuation_date,
        "currency": "USD",
        "spot": spot,
        "day_count": "ACT/365",
        "exercise": "european",
        "dividend_model": "continuous_yield",
        "split_basis_status": "verified",
        "expiries": expiries,
        "quotes": quotes,
    }


def _make_oe70_smile_entry(
    slice_id: str,
    ticker: str,
    val_date: str,
    expiry_date: str,
    T_years: float,
    spot: float,
    rate: float,
    dividend: float,
    sigma_atm: float = 0.22,
) -> Dict[str, Any]:
    """Construct a valid OE-70 BoundSmileSlice registry entry matching SYN_A market/date."""
    F_val = spot * math.exp((rate - dividend) * T_years)
    w_atm = sigma_atm * sigma_atm * T_years
    return {
        "slice_id": slice_id,
        "ticker": ticker,
        "date": val_date,
        "expiry": expiry_date,
        "T_years": float(T_years),
        "spot": float(spot),
        "rate": float(rate),
        "dividend": float(dividend),
        "F": float(F_val),
        "k_min": -0.20,
        "k_max": 0.20,
        "feasibility": "feasible",
        "model_selected": "QTV",
        "flat_sigma": float(sigma_atm),
        "qtv_params": {"c0": float(w_atm), "c1": -0.02 * T_years, "c2": 0.08 * T_years},
        "svi_params": None,
    }


def _normalize_bundle_constant_carry(
    bundle: Mapping[str, Any],
    *,
    rate: float = 0.04,
    dividend: float = 0.01,
    surface_id: str = "SYN_A_CNCS_DEV",
    ticker: str = "SYN_A",
) -> Dict[str, Any]:
    """Re-express a normalized synthetic quote bundle under constant (rate, dividend) matching OE-40 MarketSpec."""
    b = json.loads(json.dumps(bundle))
    b["surface_id"] = surface_id
    b["ticker"] = ticker
    spot = float(b["spot"])
    old_by_ed: Dict[str, Tuple[float, float]] = {}
    new_by_ed: Dict[str, Tuple[float, float]] = {}
    for e in b["expiries"]:
        ed = str(e["expiry_date"])
        T_y = float(e["T_years"])
        old_by_ed[ed] = (float(e["D"]), float(e["F"]))
        D_new = math.exp(-rate * T_y)
        F_new = spot * math.exp((rate - dividend) * T_y)
        e["rate"] = float(rate)
        e["dividend"] = float(dividend)
        e["D"] = float(D_new)
        e["F"] = float(F_new)
        new_by_ed[ed] = (D_new, F_new)
    for q in b["quotes"]:
        ed = str(q["expiry_date"])
        D_old, F_old = old_by_ed[ed]
        D_new, F_new = new_by_ed[ed]
        x = float(q["strike"]) / F_old
        scale_df = (D_new * F_new) / (D_old * F_old)
        q["strike"] = float(x * F_new)
        q["bid"] = float(q["bid"]) * scale_df
        q["ask"] = float(q["ask"]) * scale_df
    return b


def build_portfolio_stress_book_and_artifacts(
    stickiness: str = "sticky_strike",
) -> Tuple[Dict[str, Any], Dict[str, surf_mod.CalibratedSurface], Dict[str, Dict[str, Any]], surf_mod.CalibratedSurface]:
    """Build the canonical 2-underlying signed portfolio book (SYN_A + SYN_B) with CNCS surface & OE-70 smile."""
    raw_a, _, _ = fix.generate_family_bundle("F2_COHERENT_SKEW_SSVI", split="DEV", seed=fix.DEV_SEED)
    bundle_a = _normalize_bundle_constant_carry(
        raw_a, rate=0.04, dividend=0.01, surface_id="SYN_A_CNCS_DEV", ticker="SYN_A"
    )
    surf_a = surf_mod.calibrate_cncs(bundle_a, interp="bilinear_sqrt_T", repair=False)
    assert surf_a.status == "ok" and surf_a.qualifies_bid_ask

    val_date = surf_a.valuation_date
    spot_a = float(surf_a.spot)
    e0 = surf_a.expiries[0]
    e1 = surf_a.expiries[1]
    e2 = surf_a.expiries[2]
    e4 = surf_a.expiries[4]
    rate_a = float(e1["rate"])
    div_a = float(e1["dividend"])

    # Interpolated maturity between e2 and e4 for calendar long leg
    T_cal_long = 0.5 * (float(e2["T_years"]) + float(e4["T_years"]))
    F_e0 = float(e0["F"])
    F_e1 = float(e1["F"])
    F_e2 = float(e2["F"])
    F_cal_long = spot_a * math.exp((rate_a - div_a) * T_cal_long)

    smile_id = "SYN_A_SMILE_E1"
    smile_reg = {
        smile_id: _make_oe70_smile_entry(
            smile_id,
            "SYN_A",
            val_date,
            str(e1["expiry_date"]),
            float(e1["T_years"]),
            spot_a,
            rate_a,
            div_a,
            sigma_atm=0.22,
        )
    }

    raw_book: Dict[str, Any] = {
        "schema_version": oe40.SURFACE_BOOK_SCHEMA_VERSION,
        "valuation_label": f"OE80_2UNDERLYING_{stickiness.upper()}",
        "valuation_date": val_date,
        "currency": "USD",
        "markets": {
            "SYN_A": {"spot": spot_a, "rate": rate_a, "dividend": div_a},
            "SYN_B": {"spot": 120.0, "rate": rate_a, "dividend": div_a},
        },
        "positions": [
            # Calendar spread on SYN_A surface (ATM relative to F)
            {
                "id": "A_CAL_SHORT",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": round(1.00 * F_e1, 2),
                "expiry": float(e1["T_years"]),
                "expiry_date": str(e1["expiry_date"]),
                "quantity": -2,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": stickiness,
            },
            {
                "id": "A_CAL_LONG",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": round(1.00 * F_cal_long, 2),
                "expiry": float(T_cal_long),
                "quantity": 2,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": stickiness,
            },
            # Butterfly spread on SYN_A surface (0.94, 1.00, 1.06 of F_e2)
            {
                "id": "A_BFLY_LOW",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": round(0.94 * F_e2, 2),
                "expiry": float(e2["T_years"]),
                "expiry_date": str(e2["expiry_date"]),
                "quantity": 1,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": stickiness,
            },
            {
                "id": "A_BFLY_MID",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": round(1.00 * F_e2, 2),
                "expiry": float(e2["T_years"]),
                "expiry_date": str(e2["expiry_date"]),
                "quantity": -2,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": stickiness,
            },
            {
                "id": "A_BFLY_HIGH",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": round(1.06 * F_e2, 2),
                "expiry": float(e2["T_years"]),
                "expiry_date": str(e2["expiry_date"]),
                "quantity": 1,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": stickiness,
            },
            # Vertical put spread on SYN_A surface (0.96, 0.90 of F_e1)
            {
                "id": "A_VERT_PUT_LONG",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "put",
                "exercise": "european",
                "strike": round(0.96 * F_e1, 2),
                "expiry": float(e1["T_years"]),
                "expiry_date": str(e1["expiry_date"]),
                "quantity": 3,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": stickiness,
            },
            {
                "id": "A_VERT_PUT_SHORT",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "put",
                "exercise": "european",
                "strike": round(0.90 * F_e1, 2),
                "expiry": float(e1["T_years"]),
                "expiry_date": str(e1["expiry_date"]),
                "quantity": -3,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": stickiness,
            },
            # Offsetting duplicate legs (+5 / -5) on SYN_A surface
            {
                "id": "A_OFF_LONG",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": round(1.04 * F_e0, 2),
                "expiry": float(e0["T_years"]),
                "expiry_date": str(e0["expiry_date"]),
                "quantity": 5,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": stickiness,
            },
            {
                "id": "A_OFF_SHORT",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": round(1.04 * F_e0, 2),
                "expiry": float(e0["T_years"]),
                "expiry_date": str(e0["expiry_date"]),
                "quantity": -5,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": stickiness,
            },
            # OE-70 single-expiry smile leg on SYN_A
            {
                "id": "A_OE70_SMILE_CALL",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": round(1.00 * F_e1, 2),
                "expiry": float(e1["T_years"]),
                "expiry_date": str(e1["expiry_date"]),
                "quantity": 2,
                "multiplier": 100,
                "vol_source": f"smile:{smile_id}",
                "smile_stickiness": stickiness,
            },
            # SYN_B flat control option + stock hedge
            {
                "id": "B_FLAT_CALL",
                "underlying": "SYN_B",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": 120.0,
                "expiry": float(e2["T_years"]),
                "quantity": 3,
                "multiplier": 100,
                "vol": 0.24,
                "vol_source": "flat",
                "smile_stickiness": "sticky_strike",
            },
            {
                "id": "B_STOCK_HEDGE",
                "underlying": "SYN_B",
                "instrument": "stock",
                "quantity": -150,
                "multiplier": 1,
            },
        ],
    }
    return raw_book, {"SYN_A_CNCS_DEV": surf_a}, smile_reg, surf_a


def run_portfolio_stress_benchmark(pricer_bin: Optional[Path | str] = None) -> Dict[str, Any]:
    """Run full 2-underlying portfolio stress under sticky_strike & sticky_moneyness + edge cases."""
    pbin = Path(pricer_bin) if pricer_bin is not None else find_pricer_binary()
    bridge = BatchPricerBridge(pbin)

    mode_summaries: Dict[str, Any] = {}
    surf_a_ref: Optional[surf_mod.CalibratedSurface] = None
    analytic_max_abs_diff = 0.0

    for stickiness in ("sticky_strike", "sticky_moneyness"):
        raw_book, surfaces_map, smile_reg, surf_a = build_portfolio_stress_book_and_artifacts(stickiness=stickiness)
        surf_a_ref = surf_a
        book = oe40.validate_book(raw_book, smile_slices=smile_reg, surfaces=surfaces_map)
        out = oe40.evaluate_book(book, bridge, run_invariants=True)

        # Direct analytic BSM vs C++ bsm_pricer_cli parity on base European option legs
        for pos, row in zip(book.positions, out.positions.to_dict(orient="records")):
            if pos.instrument == "option" and pos.exercise == "european" and pos.vol is not None and row["unit_price"] is not None:
                mkt = book.markets[pos.underlying]
                assert pos.strike is not None and pos.expiry is not None
                if pos.option_type == "call":
                    p_ana = val_mod.bsm_call_price(mkt.spot, pos.strike, pos.expiry, mkt.rate, mkt.dividend, pos.vol)
                else:
                    p_ana = val_mod.bsm_put_price(mkt.spot, pos.strike, pos.expiry, mkt.rate, mkt.dividend, pos.vol)
                analytic_max_abs_diff = max(analytic_max_abs_diff, abs(float(row["unit_price"]) - p_ana))

        joint_df = out.scenarios[out.scenarios["scope"] == "joint_total"]
        shock_rows: List[Dict[str, Any]] = []
        for r in joint_df.to_dict(orient="records"):
            shock_rows.append({
                "spot_shock_pct": int(r["spot_shock_pct"]),
                "vol_shock_pts": int(r["vol_shock_pts"]),
                "exact_pnl_usd": _safe_float(r["exact_pnl_usd"]),
                "taylor1_pnl_usd": _safe_float(r["taylor1_pnl_usd"]),
                "taylor2_pnl_usd": _safe_float(r["taylor2_pnl_usd"]),
                "scenario_status": str(r["scenario_status"]),
                "exact_pnl_incomplete_components": int(r["exact_pnl_incomplete_components"]),
                "flags": str(r["flags"] or ""),
            })

        # Extract per-position scenario failure details + deduplicated scenario-level witnesses
        sp_df = out.scenario_positions
        unusable_rows = sp_df[~sp_df["ok"]].to_dict(orient="records") if not sp_df.empty else []
        unusable_preview = [
            {
                "spot_shock_pct": int(r["spot_shock_pct"]),
                "vol_shock_pts": int(r["vol_shock_pts"]),
                "id": str(r["id"]),
                "shocked_curve_status": str(r["shocked_curve_status"]),
                "priceable_status": str(r["priceable_status"]),
                "reason": str(r["reason"]),
            }
            for r in unusable_rows[:25]
        ]
        seen_witness_keys: set[Tuple[int, int, str, str]] = set()
        scenario_witnesses: List[Dict[str, Any]] = []
        for r in unusable_rows:
            wk = (
                int(r["spot_shock_pct"]),
                int(r["vol_shock_pts"]),
                str(r["shocked_curve_status"]),
                str(r["reason"]),
            )
            if wk not in seen_witness_keys:
                seen_witness_keys.add(wk)
                scenario_witnesses.append({
                    "spot_shock_pct": wk[0],
                    "vol_shock_pts": wk[1],
                    "shocked_curve_status": wk[2],
                    "reason": wk[3],
                    "sample_id": str(r["id"]),
                })

        inv_flags = {
            f"INV-{i}": bool(out.invariants[f"INV-{i}"]["passed"])
            for i in range(1, 10)
            if f"INV-{i}" in out.invariants
        }

        mode_summaries[stickiness] = {
            "schema_version": book.schema_version,
            "n_positions": len(book.positions),
            "underlyings": list(book.underlyings),
            "all_invariants_passed": bool(out.invariants["all_passed"]),
            "invariants_passed": inv_flags,
            "n_joint_scenarios": len(shock_rows),
            "n_complete_joint_scenarios": sum(1 for r in shock_rows if r["scenario_status"] != "incomplete"),
            "n_incomplete_joint_scenarios": sum(1 for r in shock_rows if r["scenario_status"] == "incomplete"),
            "n_ok_joint_scenarios": sum(1 for r in shock_rows if r["scenario_status"] == "ok"),
            "n_flagged_joint_scenarios": sum(1 for r in shock_rows if r["scenario_status"] == "flagged"),
            "n_unusable_position_scenarios": len(unusable_rows),
            "unusable_examples": unusable_preview,
            "invalidated_scenario_witnesses": scenario_witnesses,
            "risk_table": [
                {
                    "scope": str(r["scope"]),
                    "underlying": str(r["underlying"]),
                    "value_usd": _safe_float(r["value_usd"]),
                    "delta_usd": _safe_float(r["delta_usd"]),
                    "gamma_pnl_1pct_usd": _safe_float(r["gamma_pnl_1pct_usd"]),
                    "vega_usd_per_volpt": _safe_float(r["vega_usd_per_volpt"]),
                }
                for r in out.risk_table.to_dict(orient="records")
            ],
            "joint_shocks": shock_rows,
        }

    # Shared-variable book LP bounds vs naive sum of extremes on SYN_A surface legs
    assert surf_a_ref is not None
    raw_st, _, _, _ = build_portfolio_stress_book_and_artifacts(stickiness="sticky_strike")
    surface_holdings = [
        {
            "id": p["id"],
            "strike": float(p["strike"]),
            "T": float(p["expiry"]),
            "option_type": str(p["type"]),
            "quantity": float(p["quantity"]),
            "multiplier": float(p["multiplier"]),
        }
        for p in raw_st["positions"]
        if p.get("vol_source") == "surface:SYN_A_CNCS_DEV"
    ]
    book_lp_all = surf_mod.book_lp_bounds(surf_a_ref, surface_holdings)
    offset_holdings = [h for h in surface_holdings if h["id"] in ("A_OFF_LONG", "A_OFF_SHORT")]
    book_lp_offset = surf_mod.book_lp_bounds(surf_a_ref, offset_holdings)

    # Edge case 1: price_only base mark (low-vega deep OTM call) & invalid_stressed_surface (-5 vol pts on sigma=0.04)
    low_vol_bundle = _make_low_vol_bundle(sigma=0.04, surface_id="SYN_LOWVOL_CNCS")
    low_vol_surf = surf_mod.calibrate_cncs(low_vol_bundle, repair=False)
    e0_lv = low_vol_surf.expiries[0]
    price_only_book_raw = {
        "schema_version": oe40.SURFACE_BOOK_SCHEMA_VERSION,
        "valuation_label": "OE80_EDGE_PRICE_ONLY_AND_INVALID_STRESS",
        "valuation_date": low_vol_surf.valuation_date,
        "currency": "USD",
        "markets": {
            low_vol_surf.ticker: {
                "spot": float(low_vol_surf.spot),
                "rate": float(e0_lv["rate"]),
                "dividend": float(e0_lv["dividend"]),
            }
        },
        "positions": [
            {
                "id": "DEEP_OTM_PRICE_ONLY",
                "underlying": low_vol_surf.ticker,
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": float(1.48 * float(e0_lv["F"])),
                "expiry": float(e0_lv["T_years"]),
                "expiry_date": str(e0_lv["expiry_date"]),
                "quantity": 1,
                "multiplier": 100,
                "vol_source": f"surface:{low_vol_surf.surface_id}",
                "smile_stickiness": "sticky_strike",
            },
            {
                "id": "ATM_LOW_VOL",
                "underlying": low_vol_surf.ticker,
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": float(1.00 * float(e0_lv["F"])),
                "expiry": float(e0_lv["T_years"]),
                "expiry_date": str(e0_lv["expiry_date"]),
                "quantity": 1,
                "multiplier": 100,
                "vol_source": f"surface:{low_vol_surf.surface_id}",
                "smile_stickiness": "sticky_moneyness",
            },
        ],
    }
    lv_book = oe40.validate_book(price_only_book_raw, surfaces={low_vol_surf.surface_id: low_vol_surf})
    lv_out = oe40.evaluate_book(lv_book, bridge, run_invariants=False)
    lv_pos = {r["id"]: r for r in lv_out.positions.to_dict(orient="records")}
    lv_sp = lv_out.scenario_positions

    po_nonzero_vol = lv_sp[(lv_sp["id"] == "DEEP_OTM_PRICE_ONLY") & (lv_sp["vol_shock_pts"] == 5)]
    po_unid_statuses = sorted(set(str(x) for x in po_nonzero_vol["shocked_curve_status"].tolist()))

    inv_stress_rows = lv_sp[(lv_sp["id"] == "ATM_LOW_VOL") & (lv_sp["vol_shock_pts"] == -5)]
    inv_stress_statuses = sorted(set(str(x) for x in inv_stress_rows["shocked_curve_status"].tolist()))

    # Edge case 2: outside_surface_support under sticky_moneyness spot shock (-10% moves 0.95*x_max -> 1.056*x_max > x_max)
    oss_rows = lv_sp[(lv_sp["id"] == "ATM_LOW_VOL") & (lv_sp["vol_shock_pts"] == 0)]
    x_max_a = float(surf_a_ref.x_grid[-1])
    e1_a = surf_a_ref.expiries[1]
    oss_book_raw = {
        "schema_version": oe40.SURFACE_BOOK_SCHEMA_VERSION,
        "valuation_label": "OE80_EDGE_OUTSIDE_SUPPORT",
        "valuation_date": surf_a_ref.valuation_date,
        "currency": "USD",
        "markets": {
            "SYN_A": {"spot": float(surf_a_ref.spot), "rate": float(e1_a["rate"]), "dividend": float(e1_a["dividend"])}
        },
        "positions": [
            {
                "id": "NEAR_WING_SM",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": float(0.95 * x_max_a * float(e1_a["F"])),
                "expiry": float(e1_a["T_years"]),
                "expiry_date": str(e1_a["expiry_date"]),
                "quantity": 1,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": "sticky_moneyness",
            }
        ],
    }
    oss_book = oe40.validate_book(oss_book_raw, surfaces={"SYN_A_CNCS_DEV": surf_a_ref})
    oss_out = oe40.evaluate_book(oss_book, bridge, run_invariants=False)
    oss_m10 = oss_out.scenario_positions[
        (oss_out.scenario_positions["spot_shock_pct"] == -10)
        & (oss_out.scenario_positions["vol_shock_pts"] == 0)
    ]
    oss_status = str(oss_m10.iloc[0]["shocked_curve_status"]) if not oss_m10.empty else ""
    oss_val = oss_m10.iloc[0]["value_usd"] if not oss_m10.empty else 0.0
    oss_is_null = (oss_val is None) or (isinstance(oss_val, float) and math.isnan(oss_val))

    po_pos_spec = next(p for p in lv_book.positions if p.id == "DEEP_OTM_PRICE_ONLY")
    return {
        "modes": mode_summaries,
        "book_lp_bounds_all_surface_legs": book_lp_all,
        "book_lp_bounds_offsetting_pair": book_lp_offset,
        "analytic_vs_cpp_max_abs_diff_usd": float(analytic_max_abs_diff),
        "edge_cases": {
            "price_only_base_status": str(po_pos_spec.base_surface_iv_status),
            "price_only_base_flags": str(lv_pos["DEEP_OTM_PRICE_ONLY"]["flags"]),
            "price_only_base_value_usd": _safe_float(lv_pos["DEEP_OTM_PRICE_ONLY"]["value_usd"]),
            "price_only_nonzero_vol_statuses": po_unid_statuses,
            "invalid_stressed_surface_statuses": inv_stress_statuses,
            "outside_surface_support_m10_status": oss_status,
            "outside_surface_support_m10_value_is_null": bool(oss_is_null),
            "low_vol_zero_vol_count": int(len(oss_rows)),
        },
    }


# --------------------------------------------------------------------------------------
# 5 Explicit Falsification Traps
# --------------------------------------------------------------------------------------
def _natural_cubic_spline_eval(xs: np.ndarray, ys: np.ndarray, xq: float) -> float:
    """Pure-NumPy natural cubic spline evaluator (intentionally non-convexity-preserving)."""
    n = xs.shape[0]
    h = np.diff(xs)
    A = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    A[0, 0] = 1.0
    A[n - 1, n - 1] = 1.0
    for i in range(1, n - 1):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2.0 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        rhs[i] = 3.0 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
    c_coef = np.linalg.solve(A, rhs)
    i = int(np.searchsorted(xs, xq, side="right")) - 1
    i = max(0, min(n - 2, i))
    dx = xq - float(xs[i])
    hi = float(h[i])
    b_i = (float(ys[i + 1] - ys[i]) / hi) - hi * (2.0 * float(c_coef[i]) + float(c_coef[i + 1])) / 3.0
    d_i = float(c_coef[i + 1] - c_coef[i]) / (3.0 * hi)
    return float(ys[i]) + b_i * dx + float(c_coef[i]) * dx * dx + d_i * dx * dx * dx


def run_falsification_traps() -> Dict[str, Any]:
    """Run all 5 explicit falsification traps and verify each one is deterministically caught."""
    traps: Dict[str, Dict[str, Any]] = {}

    # Trap 1: Broken interpolator (cubic spline overshoot across convex knots creates negative butterfly)
    x_knots = np.array([0.70, 0.90, 0.95, 1.00, 1.05, 1.40], dtype=np.float64)
    T_knots = np.array([0.04, 0.25], dtype=np.float64)
    c_knots = np.array(
        [[val_mod.bsm_norm_call(float(xj), float(Tm), 0.10) for xj in x_knots] for Tm in T_knots],
        dtype=np.float64,
    )

    def _cubic_eval(xq: float, Tq: float) -> float:
        w = (Tq - float(T_knots[0])) / float(T_knots[1] - T_knots[0])
        v0 = _natural_cubic_spline_eval(x_knots, c_knots[0], xq)
        v1 = _natural_cubic_spline_eval(x_knots, c_knots[1], xq)
        return (1.0 - w) * v0 + w * v1

    knot_audit = val_mod.audit_call_grid(x_knots, T_knots, c_knots, tol=1e-10)
    dense_audit = val_mod.audit_interpolated_cells(x_knots, T_knots, _cubic_eval, n_sub=8, tol=1e-10)
    traps["broken_interpolator"] = {
        "caught": bool(knot_audit["ok"] and not dense_audit["ok"]),
        "knot_audit_ok": bool(knot_audit["ok"]),
        "dense_audit_ok": bool(dense_audit["ok"]),
        "max_butterfly_viol": float(dense_audit["max_butterfly_viol"]),
        "max_total_viol": float(dense_audit["max_total_viol"]),
    }

    # Trap 2: Switched ticker (SYN_A surface bound to SYN_B position)
    raw_book, surfaces_map, smile_reg, surf_a = build_portfolio_stress_book_and_artifacts("sticky_strike")
    bad_ticker_book = json.loads(json.dumps(raw_book))
    bad_ticker_book["positions"] = [
        {
            "id": "BAD_TICKER_LEG",
            "underlying": "SYN_B",
            "instrument": "option",
            "type": "call",
            "exercise": "european",
            "strike": 150.0,
            "expiry": float(surf_a.expiries[1]["T_years"]),
            "quantity": 1,
            "multiplier": 100,
            "vol_source": "surface:SYN_A_CNCS_DEV",
            "smile_stickiness": "sticky_strike",
        }
    ]
    caught_ticker = False
    ticker_err = ""
    try:
        oe40.validate_book(bad_ticker_book, surfaces=surfaces_map)
    except (oe40.InvalidBookError, oe40.SurfaceBindingMismatchError) as exc:
        caught_ticker = True
        ticker_err = str(exc)
    traps["switched_ticker"] = {
        "caught": caught_ticker,
        "error": ticker_err,
    }

    # Trap 3: Stale / tampered digest in serialized oe40.book.v3
    valid_book = oe40.validate_book(raw_book, smile_slices=smile_reg, surfaces=surfaces_map)
    ser = oe40.serialize_book(valid_book)
    ser_tampered = json.loads(json.dumps(ser))
    ser_tampered["bound_surface_digests"]["SYN_A_CNCS_DEV"] = "0" * 64
    caught_digest = False
    digest_err = ""
    try:
        oe40.validate_book(ser_tampered)
    except oe40.SurfaceBindingMismatchError as exc:
        caught_digest = True
        digest_err = str(exc)
    traps["stale_digest"] = {
        "caught": caught_digest,
        "error": digest_err,
    }

    # Trap 4: Wrong forward F in bundle expiry
    b_wf, _, _ = fix.generate_family_bundle("F1_FLAT_BSM", split="DEV", seed=fix.DEV_SEED)
    b_wf = json.loads(json.dumps(b_wf))
    b_wf["expiries"][0]["F"] = float(b_wf["expiries"][0]["F"]) * 1.02
    v_wf = val_mod.validate_quote_bundle_and_normalize(b_wf)
    s_wf = surf_mod.calibrate_cncs(b_wf, repair=False)
    traps["wrong_forward"] = {
        "caught": bool((not v_wf["ok"]) and s_wf.status == "rejected"),
        "validator_reason": v_wf["rejection_reason"],
        "surface_status": s_wf.status,
    }

    # Trap 5: Dropped warning (mutating shocked_curve_status in scenario row caught by INV-6)
    e1_a = surf_a.expiries[1]
    x_max_a = float(surf_a.x_grid[-1])
    dw_book_raw = {
        "schema_version": oe40.SURFACE_BOOK_SCHEMA_VERSION,
        "valuation_label": "OE80_TRAP_DROPPED_WARNING",
        "valuation_date": surf_a.valuation_date,
        "currency": "USD",
        "markets": {
            "SYN_A": {"spot": float(surf_a.spot), "rate": float(e1_a["rate"]), "dividend": float(e1_a["dividend"])}
        },
        "positions": [
            {
                "id": "TRAP_WING_LEG",
                "underlying": "SYN_A",
                "instrument": "option",
                "type": "call",
                "exercise": "european",
                "strike": float(0.95 * x_max_a * float(e1_a["F"])),
                "expiry": float(e1_a["T_years"]),
                "expiry_date": str(e1_a["expiry_date"]),
                "quantity": 1,
                "multiplier": 100,
                "vol_source": "surface:SYN_A_CNCS_DEV",
                "smile_stickiness": "sticky_moneyness",
            }
        ],
    }
    dw_book = oe40.validate_book(dw_book_raw, surfaces={"SYN_A_CNCS_DEV": surf_a})
    # Build minimal synthetic scenario_pos_rows where (-20, 0) status is falsely stripped to "in_common_support"
    scen_pos_fake: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    pos0 = dw_book.positions[0]
    mkt0 = dw_book.markets["SYN_A"]
    for sp in oe40.SPOT_SHOCKS_PCT:
        for vp in oe40.VOL_SHOCKS_PTS:
            s_val = oe40._shocked_spot(mkt0.spot, sp)
            v_val, _, _, st, _, _, _ = oe40._resolve_shocked_surface_position(pos0, mkt0, s_val, vp)
            if sp == -10 and vp == 0:
                st = "in_common_support"  # dropped outside_surface_support warning!
            scen_pos_fake[(sp, vp)] = [{"vol_shocked": v_val, "shocked_curve_status": st}]
    inv6_check = oe40._check_inv6_model_binding(dw_book, scen_pos_fake)
    traps["dropped_warning"] = {
        "caught": bool((not inv6_check["passed"]) and inv6_check["n_status_mismatches"] > 0),
        "inv6_passed": bool(inv6_check["passed"]),
        "n_status_mismatches": int(inv6_check["n_status_mismatches"]),
    }

    return {
        "all_caught": all(t["caught"] for t in traps.values()),
        "n_traps": len(traps),
        "traps": traps,
    }


def build_empty_infeasible_case() -> Dict[str, Any]:
    """Build deterministic empty-query & infeasible-surface showcase payloads for the explorer."""
    b_bfly, meta_bfly, _ = fix.generate_family_bundle(
        "F6_DELIBERATE_INCONSISTENCY", split="DEV", seed=fix.DEV_SEED, subcase="negative_butterfly"
    )
    b_cal, meta_cal, _ = fix.generate_family_bundle(
        "F6_DELIBERATE_INCONSISTENCY", split="DEV", seed=fix.DEV_SEED, subcase="calendar_inversion"
    )
    s_bfly = surf_mod.calibrate_cncs(b_bfly, repair=False)
    s_cal = surf_mod.calibrate_cncs(b_cal, repair=False)
    empty_batch = surf_mod.query_batch(s_bfly, [])
    return {
        "empty_query_batch_count": len(empty_batch),
        "infeasible_cases": {
            "negative_butterfly": {
                "surface_id": s_bfly.surface_id,
                "status": s_bfly.status,
                "rejection_reason": s_bfly.diagnostics.get("rejection_reason"),
                "min_uniform_violation": _safe_float(s_bfly.diagnostics.get("min_uniform_violation")),
                "farkas_bTy": _safe_float(s_bfly.diagnostics.get("farkas_bTy")),
                "farkas_norm_ATy": _safe_float(s_bfly.diagnostics.get("farkas_norm_ATy")),
                "conflicts": s_bfly.diagnostics.get("conflicts", [])[:15],
                "truth_meta": meta_bfly,
            },
            "calendar_inversion": {
                "surface_id": s_cal.surface_id,
                "status": s_cal.status,
                "rejection_reason": s_cal.diagnostics.get("rejection_reason"),
                "min_uniform_violation": _safe_float(s_cal.diagnostics.get("min_uniform_violation")),
                "farkas_bTy": _safe_float(s_cal.diagnostics.get("farkas_bTy")),
                "farkas_norm_ATy": _safe_float(s_cal.diagnostics.get("farkas_norm_ATy")),
                "conflicts": s_cal.diagnostics.get("conflicts", [])[:15],
                "truth_meta": meta_cal,
            },
        },
    }


# --------------------------------------------------------------------------------------
# Top-Level Orchestrator & Checkpoint Writers
# --------------------------------------------------------------------------------------
def _flatten_metrics_rows(family_runs: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for fr in family_runs:
        for method in METHODS:
            m = fr["methods"][method]
            ri = m["risk_instability"]
            rows.append({
                "split": m["split"],
                "family": m["family"],
                "method": m["method"],
                "status": m["status"],
                "proof_level": m["proof_level"],
                "dual_qualified": m["dual_qualified"],
                "na_cell_ok": m["na_cell_ok"],
                "quote_fit_ok": m["quote_fit_ok"],
                "quote_coverage_fraction": m["quote_coverage_fraction"],
                "max_total_na_viol": m["max_total_na_viol"],
                "max_quote_miss_norm": m["max_quote_miss_norm"],
                "max_quote_miss_usd": m["max_quote_miss_usd"],
                "n_holdout_total": m["n_holdout_total"],
                "n_holdout_accepted": m["n_holdout_accepted"],
                "abstention_rate": m["abstention_rate"],
                "n_common_queries": m["n_common_queries"],
                "common_query_fraction": m["common_query_fraction"],
                "held_out_strike_mae_norm": m["held_out_strike_mae_norm"],
                "held_out_strike_mae_usd": m["held_out_strike_mae_usd"],
                "leave_one_expiry_out_mae_norm": m["leave_one_expiry_out_mae_norm"],
                "leave_one_expiry_out_mae_usd": m["leave_one_expiry_out_mae_usd"],
                "overall_holdout_mae_norm": m["overall_holdout_mae_norm"],
                "overall_holdout_mae_usd": m["overall_holdout_mae_usd"],
                "common_strike_mae_norm": m["common_strike_mae_norm"],
                "common_strike_mae_usd": m["common_strike_mae_usd"],
                "common_expiry_mae_norm": m["common_expiry_mae_norm"],
                "common_expiry_mae_usd": m["common_expiry_mae_usd"],
                "common_overall_mae_norm": m["common_overall_mae_norm"],
                "common_overall_mae_usd": m["common_overall_mae_usd"],
                "mean_lp_width_norm": m["mean_lp_width_norm"],
                "mean_lp_width_usd": m["mean_lp_width_usd"],
                "iv_unidentified_count": m["iv_unidentified_count"],
                "iv_weak_count": m["iv_weak_count"],
                "max_delta_jump": ri["max_delta_jump"],
                "max_abs_gamma": ri["max_abs_gamma"],
                "max_gamma_jump": ri["max_gamma_jump"],
                "wall_seconds": m["wall_seconds"],
                "peak_ram_mb": m["peak_ram_mb"],
            })
    return rows


def run_benchmark(
    out_dir: Optional[Path | str] = None,
    *,
    splits: Sequence[str] = ("DEV", "VAL"),
    families: Optional[Sequence[str]] = None,
    pricer_bin: Optional[Path | str] = None,
    include_f6: bool = True,
    include_special: bool = True,
    include_scaling: bool = True,
    include_portfolio: bool = True,
    include_traps: bool = True,
    n_sub_audit: int = 4,
) -> Dict[str, Any]:
    """Run the complete OE-80 benchmark suite and optionally write checkpoint artifacts."""
    fam_list = tuple(families) if families is not None else BENCHMARK_FAMILIES
    split_seeds = {"DEV": fix.DEV_SEED, "VAL": fix.VAL_SEED}

    family_runs: List[Dict[str, Any]] = []
    f6_runs: Dict[str, Any] = {}

    for split in splits:
        if split not in split_seeds:
            raise ValueError(f"Unsupported split={split!r}; expected 'DEV' or 'VAL'")
        seed = split_seeds[split]
        for fam in fam_list:
            family_runs.append(_score_family_split(fam, split, seed, n_sub_audit=n_sub_audit))
        if include_f6:
            f6_runs[split] = _score_f6_inconsistency_split(split, seed)

    special = run_special_benchmarks(include_scaling=include_scaling) if include_special else None
    portfolio = run_portfolio_stress_benchmark(pricer_bin=pricer_bin) if include_portfolio else None
    traps = run_falsification_traps() if include_traps else None
    empty_infeasible = build_empty_infeasible_case()

    metrics_rows = _flatten_metrics_rows(family_runs)
    # Build compact summary without explorer_slices for benchmark_summary.json, keeping full data for explorer
    summary_runs = [
        {k: v for k, v in fr.items() if k != "explorer_slices"}
        for fr in family_runs
    ]

    # Aggregate pass counts by split & method
    qualification_summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for split in splits:
        qualification_summary[split] = {}
        for method in METHODS:
            sub_rows = [r for r in metrics_rows if r["split"] == split and r["method"] == method]
            qualification_summary[split][method] = {
                "n_families": len(sub_rows),
                "n_dual_qualified": sum(1 for r in sub_rows if r["dual_qualified"]),
                "n_na_cell_ok": sum(1 for r in sub_rows if r["na_cell_ok"]),
                "n_quote_fit_ok": sum(1 for r in sub_rows if r["quote_fit_ok"]),
                "mean_common_overall_mae_usd": _mean_or_none(
                    [float(r["common_overall_mae_usd"]) for r in sub_rows if r["common_overall_mae_usd"] is not None]
                ),
                "mean_overall_mae_usd": _mean_or_none(
                    [float(r["overall_holdout_mae_usd"]) for r in sub_rows if r["overall_holdout_mae_usd"] is not None]
                ),
                "mean_quote_coverage": _mean_or_none(
                    [float(r["quote_coverage_fraction"]) for r in sub_rows]
                ),
            }

    payload: Dict[str, Any] = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "data_provenance": "synthetic_offline_only",
        "splits": list(splits),
        "seeds": {s: split_seeds[s] for s in splits},
        "families": list(fam_list),
        "methods": list(METHODS),
        "qualification_summary": qualification_summary,
        "family_runs": summary_runs,
        "f6_inconsistency": f6_runs,
        "special_benchmarks": special,
        "portfolio_stress": portfolio,
        "falsification_traps": traps,
        "empty_infeasible_case": empty_infeasible,
        "explorer_family_slices": {
            f"{fr['split']}::{fr['family']}": fr["explorer_slices"] for fr in family_runs
        },
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "benchmark_summary.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        if metrics_rows:
            fieldnames = list(metrics_rows[0].keys())
            with (out_p / "benchmark_metrics.csv").open("w", encoding="utf-8", newline="\n") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
                for row in metrics_rows:
                    writer.writerow(row)
        if portfolio is not None:
            (out_p / "portfolio_stress_summary.json").write_text(
                json.dumps(portfolio, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        if traps is not None:
            (out_p / "falsification_traps.json").write_text(
                json.dumps(traps, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        (out_p / "empty_infeasible_case.json").write_text(
            json.dumps(empty_infeasible, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OE-80 Multi-Expiry Surface Benchmark & Portfolio Stress Harness")
    p.add_argument("--out", required=True, help="Output directory for benchmark checkpoints")
    p.add_argument("--splits", default="DEV,VAL", help="Comma-separated splits (DEV,VAL)")
    p.add_argument("--pricer-bin", default=None, help="Path to compiled bsm_pricer_cli binary")
    p.add_argument("--skip-scaling", action="store_true", help="Skip 14x35 scaling benchmark")
    p.add_argument("--skip-portfolio", action="store_true", help="Skip 2-underlying portfolio stress")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    splits = tuple(s.strip().upper() for s in str(args.splits).split(",") if s.strip())
    res = run_benchmark(
        out_dir=args.out,
        splits=splits,
        pricer_bin=args.pricer_bin,
        include_scaling=not bool(args.skip_scaling),
        include_portfolio=not bool(args.skip_portfolio),
    )
    print(
        json.dumps(
            {
                "schema_version": res["schema_version"],
                "data_provenance": res["data_provenance"],
                "splits": res["splits"],
                "qualification_summary": res["qualification_summary"],
                "all_traps_caught": (
                    res["falsification_traps"]["all_caught"] if res["falsification_traps"] else None
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
