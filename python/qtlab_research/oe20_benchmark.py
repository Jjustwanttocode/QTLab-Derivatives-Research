"""OE-20: Independent Finite-Difference Benchmark for the American CRR Pricer (docs/oe20_spec.md).

Drives the standalone C++17 finite-difference reference (``test_oe20_benchmark --ref-batch``) and compares
against the unchanged M2A CRR binary (``bsm_pricer_cli --batch-stdin``) at ``N in {100, 200, 500, 1000}``
across the frozen 1,800-point synthetic grid plus M2A V1-V7 and the OE-10 named case / neighbours
(``K in {104..112}``).

All regime precedence rules, reference stability filters, error budgets and hypothesis checks (H-OE20-1..4)
are implemented deterministically from ``docs/oe20_spec.md`` and ``REV-OE-00-DOM`` clarifications.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .pricer_bridge import BatchPricerBridge, PricerError, american_price_request, find_pricer_binary

SOLVER_VERSION = "oe20.fd.v1"
CRR_STEPS: Tuple[int, ...] = (100, 200, 500, 1000)
PRIMARY_N = 500
SHORT_DATED_T = 7.0 / 365.0

GATING_REGIMES: Tuple[str, ...] = ("R1", "R2", "R3", "R5-std", "R5-short")
ALL_REGIMES: Tuple[str, ...] = ("R1", "R2", "R3", "R5-std", "R5-short", "R4")

PRICE_BUDGET_REL: Dict[int, float] = {100: 1e-4, 200: 5e-5, 500: 2e-5, 1000: 1e-5}
GREEK_STEPS: Tuple[int, ...] = (500, 1000)


@dataclass(frozen=True)
class GridPoint:
    point_id: str
    set_name: str      # "grid_1800" | "m2a_vectors" | "oe10_named"
    option_type: str   # "call" | "put"
    spot: float
    strike: float
    expiry: float
    sigma: float
    rate: float
    dividend: float

    def cache_key(self, solver_version: str = SOLVER_VERSION) -> str:
        payload = (f"{solver_version}|{self.option_type}|{self.spot:.17g}|{self.strike:.17g}|"
                   f"{self.expiry:.17g}|{self.sigma:.17g}|{self.rate:.17g}|{self.dividend:.17g}")
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def build_synthetic_grid() -> List[GridPoint]:
    """Frozen 1,800-point synthetic grid from docs/oe20_spec.md section 6.1."""
    spot = 100.0
    types = ("call", "put")
    strikes = (80.0, 90.0, 100.0, 110.0, 120.0)
    expiries = (1.0 / 365.0, 7.0 / 365.0, 30.0 / 365.0, 0.25, 1.0, 2.0)
    rq_pairs = ((0.05, 0.0), (0.05, 0.03), (0.03, 0.07), (0.0, 0.0), (-0.01, 0.0), (0.02, 0.08))
    sigmas = (0.05, 0.10, 0.20, 0.40, 0.80)
    pts: List[GridPoint] = []
    idx = 0
    for typ in types:
        for k in strikes:
            for t in expiries:
                for r, q in rq_pairs:
                    for sig in sigmas:
                        pts.append(GridPoint(f"G{idx:04d}", "grid_1800", typ, spot, k, t, sig, r, q))
                        idx += 1
    assert len(pts) == 1800
    return pts


def build_anchor_and_named_points() -> List[GridPoint]:
    """M2A V1-V7 anchors (docs/m2a_spec.md 1.10) + OE-10 named case and K=104..112 neighbours."""
    v = [
        GridPoint("V1", "m2a_vectors", "put", 100.0, 100.0, 1.0, 0.2, 0.05, 0.0),
        GridPoint("V2", "m2a_vectors", "call", 100.0, 100.0, 1.0, 0.2, 0.05, 0.0),
        GridPoint("V3", "m2a_vectors", "call", 100.0, 100.0, 1.0, 0.3, 0.03, 0.07),
        GridPoint("V4", "m2a_vectors", "put", 100.0, 100.0, 30.0 / 365.0, 0.25, 0.05, 0.03),
        GridPoint("V5", "m2a_vectors", "call", 100.0, 95.0, 30.0 / 365.0, 0.2, 0.05, 0.04),
        GridPoint("V6", "m2a_vectors", "put", 100.0, 110.0, 0.5, 0.3, 0.05, 0.0),
        GridPoint("V7", "m2a_vectors", "put", 40.0, 40.0, 0.5, 0.3, 0.0, 0.0),
    ]
    named = [
        GridPoint(f"OE10_K{k}", "oe10_named", "put", 100.0, float(k), 1.0, 0.10, 0.05, 0.0)
        for k in range(104, 113)
    ]
    return v + named


def assign_regime(pt: GridPoint, v_r: Optional[float], intrinsic_val: float) -> str:
    """Assign regime using strict REV-OE-00-DOM precedence:

    ``R4 (low-vol/high-carry) > R3 (exercise-dominated) > R5 (nonpositive rate: R5-short vs R5-std) >
      R2 (short-dated T < 7/365) > R1 (standard)``.
    """
    # 1. R4 (low-vol / high-carry, non-gating)
    if pt.sigma < 0.10 or pt.dividend >= 1.0 or (pt.sigma > 0.0 and abs(pt.rate - pt.dividend) / pt.sigma > 1.0):
        return "R4"
    # 2. R3 (exercise-dominated)
    is_itm = (pt.spot > pt.strike) if pt.option_type == "call" else (pt.strike > pt.spot)
    deep_itm = abs(math.log(pt.strike / pt.spot)) > 0.25 and is_itm
    in_exercise_region = (v_r is not None and math.isfinite(v_r) and (v_r - intrinsic_val) <= 1e-6 * pt.spot)
    if in_exercise_region or deep_itm:
        return "R3"
    # 3. R5 (nonpositive rate, split into R5-short vs R5-std)
    if pt.rate <= 0.0:
        return "R5-short" if pt.expiry < SHORT_DATED_T - 1e-15 else "R5-std"
    # 4. R2 (short-dated)
    if pt.expiry < SHORT_DATED_T - 1e-15:
        return "R2"
    # 5. R1 (standard)
    return "R1"


def price_budget(spot: float, steps: int) -> float:
    return PRICE_BUDGET_REL[steps] * spot


def delta_budget(regime: str, steps: int) -> float:
    # R1 / R5-std / R5-short gate like R1/R5 per spec 6.2 & 6.3 (R5 gates like R1; R2/R3 wider).
    if regime in ("R2", "R3"):
        return 1e-3 if steps == 500 else 5e-4
    return 5e-4 if steps == 500 else 3e-4


def gamma_s_budget(regime: str, gamma_ref: float, spot: float, steps: int) -> float:
    gs = abs(gamma_ref) * spot
    if regime in ("R2", "R3"):
        return max(2e-2 if steps == 500 else 1e-2, 0.02 * gs)
    return max(5e-3 if steps == 500 else 3e-3, 0.01 * gs)


def vega_budget(vega_ref: float, spot: float, steps: int) -> float:
    rel = 5e-3 if steps == 500 else 3e-3
    return max(1e-5 * spot, rel * abs(vega_ref))


def evaluate_price_stability(ref: Dict[str, Any], spot: float) -> Tuple[bool, str, bool]:
    """Return ``(is_stable_for_N500, reason, too_coarse_for_N1000)`` per docs/oe20_spec.md 3.7."""
    if ref.get("status") != "stable":
        return False, str(ref.get("status", "reference_unstable:unknown")), False
    e_ref = float(ref["price"]["e_ref"])
    n500_limit = 0.25 * price_budget(spot, PRIMARY_N)
    if not math.isfinite(e_ref) or e_ref > n500_limit:
        return False, "reference_unstable:e_ref_exceeds_quarter_budget", True
    too_coarse_1000 = e_ref > 0.25 * price_budget(spot, 1000)
    return True, "stable", too_coarse_1000


def evaluate_greek_stability(ref: Dict[str, Any], greek: str, regime: str, spot: float) -> Tuple[bool, str]:
    """Separate per-Greek stability check per spec 3.7(f)."""
    if not (ref.get("psor_converged") and ref.get("lcp_ok") and ref.get("peclet_ok") and ref.get("m_matrix_ok")):
        return False, str(ref.get("status", "reference_unstable:solver"))
    q = ref.get(greek, {})
    if not q.get("stable"):
        return False, f"reference_unstable:{greek}:{q.get('why', 'unstable')}"
    v_r = q.get("v_r")
    e_ref = q.get("e_ref")
    if v_r is None or e_ref is None or not (math.isfinite(v_r) and math.isfinite(e_ref)):
        return False, f"reference_unstable:{greek}:nonfinite"
    if greek == "delta":
        lim = 0.25 * delta_budget(regime, PRIMARY_N)
        err_val = float(e_ref)
    elif greek == "gamma":
        lim = 0.25 * gamma_s_budget(regime, float(v_r), spot, PRIMARY_N)
        err_val = float(e_ref) * spot
    elif greek == "vega":
        lim = 0.25 * vega_budget(float(v_r), spot, PRIMARY_N)
        err_val = float(e_ref)
    else:
        raise ValueError(f"unknown greek {greek!r}")
    if err_val > lim:
        return False, f"reference_unstable:{greek}:e_ref_exceeds_quarter_budget"
    return True, "stable"


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Exact Spearman rank correlation with average-rank tie handling (NumPy only, no scipy required)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.size < 3 or xa.size != ya.size:
        return None
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        return None

    def avg_ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        s = arr[order]
        ranks = np.empty(arr.size, dtype=float)
        i = 0
        while i < arr.size:
            j = i + 1
            while j < arr.size and s[j] == s[i]:
                j += 1
            avg = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg
            i = j
        return ranks

    rx = avg_ranks(xa)
    ry = avg_ranks(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom == 0.0:
        return None
    return float(np.dot(rx, ry) / denom)


def find_fd_driver(explicit: Optional[str | os.PathLike] = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"FD reference driver not found: {p}")
    env = os.environ.get("QTLAB_OE20_REF_BIN")
    if env:
        p = Path(env)
        if p.is_file():
            return p
        raise FileNotFoundError(f"QTLAB_OE20_REF_BIN missing: {p}")
    pricer_env = os.environ.get("QTLAB_PRICER_BIN")
    if pricer_env:
        pricer_dir = Path(pricer_env).resolve().parent
        for name in ("test_oe20_benchmark.exe", "test_oe20_benchmark"):
            cand = pricer_dir / name
            if cand.is_file():
                return cand
    root = Path(__file__).resolve().parents[2]
    for rel in ("build/oe20-verify/test_oe20_benchmark.exe", "build/Release/test_oe20_benchmark.exe",
                "build/test_oe20_benchmark.exe", "build/test_oe20_benchmark"):
        cand = root / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError("test_oe20_benchmark executable not found; pass --ref-bin or set QTLAB_OE20_REF_BIN")


def load_or_compute_references(points: Sequence[GridPoint], ref_bin: Path,
                               cache_path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Run ``test_oe20_benchmark --ref-batch`` for uncached points and persist cache keyed by inputs+solver."""
    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path and cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("solver") == SOLVER_VERSION and "cache_key" in obj:
                    cache[obj["cache_key"]] = obj

    missing: List[Tuple[str, GridPoint]] = []
    seen_missing = set()
    for pt in points:
        ck = pt.cache_key()
        if ck not in cache and ck not in seen_missing:
            seen_missing.add(ck)
            missing.append((ck, pt))

    if missing:
        lines = [
            f"{ck} {pt.option_type} {pt.spot:.17g} {pt.strike:.17g} {pt.expiry:.17g} "
            f"{pt.sigma:.17g} {pt.rate:.17g} {pt.dividend:.17g}\n"
            for ck, pt in missing
        ]
        proc = subprocess.run([str(ref_bin), "--ref-batch"], input="".join(lines).encode("utf-8"),
                              capture_output=True, timeout=3600, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FD reference driver exited {proc.returncode}: "
                               f"{proc.stderr.decode('utf-8', errors='replace')[:400]}")
        out_lines = [ln for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
        if len(out_lines) != len(missing):
            raise RuntimeError(f"FD reference driver returned {len(out_lines)} lines for {len(missing)} inputs")
        for (ck, _), raw in zip(missing, out_lines):
            obj = json.loads(raw)
            if obj.get("id") != ck:
                raise RuntimeError(f"FD reference driver id mismatch: {obj.get('id')!r} != {ck!r}")
            obj["cache_key"] = ck
            cache[ck] = obj
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("w", encoding="utf-8") as fh:
                for ck in sorted(cache):
                    fh.write(json.dumps(cache[ck], separators=(",", ":"), allow_nan=False) + "\n")

    return {pt.point_id: cache[pt.cache_key()] for pt in points}


def run_crr_batch(points: Sequence[GridPoint], pricer_bin: Path,
                  steps_list: Sequence[int] = CRR_STEPS) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Evaluate all ``(point, N)`` pairs through the unchanged M2A ``bsm_pricer_cli --batch-stdin``."""
    bridge = BatchPricerBridge(pricer_bin, timeout=1800.0)
    reqs: List[Dict[str, Any]] = []
    keys: List[Tuple[str, int]] = []
    for pt in points:
        for n in steps_list:
            reqs.append(american_price_request(pt.option_type, pt.spot, pt.strike, pt.expiry,
                                               pt.rate, pt.dividend, pt.sigma, steps=n))
            keys.append((pt.point_id, n))
    resps = bridge.run(reqs, raise_on_error=True)
    return dict(zip(keys, resps))


def _residual_stats(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"max_abs": None, "median_abs": None, "median_signed": None, "p5_signed": None, "p95_signed": None}
    arr = np.asarray(vals, dtype=float)
    ab = np.abs(arr)
    return {
        "max_abs": float(np.max(ab)),
        "median_abs": float(np.median(ab)),
        "median_signed": float(np.median(arr)),
        "p5_signed": float(np.percentile(arr, 5)),
        "p95_signed": float(np.percentile(arr, 95)),
    }


def evaluate_benchmark(points: Sequence[GridPoint], refs: Dict[str, Dict[str, Any]],
                       crr: Dict[Tuple[str, int], Dict[str, Any]]) -> Dict[str, Any]:
    """Assemble per-point rows, regime x N x metric summaries, worst cases, and H-OE20-1..4 verdicts."""
    rows: List[Dict[str, Any]] = []
    for pt in points:
        ref = refs[pt.point_id]
        v_r = ref["price"]["v_r"]
        intr = float(ref["intrinsic"])
        regime = assign_regime(pt, v_r, intr)
        p_stable, p_reason, too_coarse_1000 = evaluate_price_stability(ref, pt.spot)
        g_stab = {g: evaluate_greek_stability(ref, g, regime, pt.spot) for g in ("delta", "gamma", "vega")}

        rec: Dict[str, Any] = {
            **asdict(pt),
            "regime": regime,
            "intrinsic": intr,
            "bsm_ref": ref["bsm"],
            "euro_v_r": ref["euro"]["v_r"],
            "v1": ref["price"]["v"][0], "v2": ref["price"]["v"][1], "v3": ref["price"]["v"][2],
            "v_r": v_r, "e_ref": ref["price"]["e_ref"], "order": ref["price"]["order"],
            "fd_status": ref["status"],
            "price_stable": p_stable, "price_stability_reason": p_reason,
            "too_coarse_for_N1000": too_coarse_1000,
            "peclet": ref["peclet"], "lcp_max_diff": ref["lcp_max_diff"],
            "psor_converged": ref["psor_converged"], "m_matrix_ok": ref["m_matrix_ok"],
            "delta_ref": ref["delta"]["v_r"], "delta_e_ref": ref["delta"]["e_ref"],
            "delta_stable": g_stab["delta"][0], "delta_reason": g_stab["delta"][1],
            "gamma_ref": ref["gamma"]["v_r"], "gamma_e_ref": ref["gamma"]["e_ref"],
            "gamma_stable": g_stab["gamma"][0], "gamma_reason": g_stab["gamma"][1],
            "vega_ref": ref["vega"]["v_r"], "vega_e_ref": ref["vega"]["e_ref"],
            "vega_stable": g_stab["vega"][0], "vega_reason": g_stab["vega"][1],
        }
        for n in CRR_STEPS:
            c = crr[(pt.point_id, n)]
            res_p = float(c["price"]) - float(v_r)
            bud_p = price_budget(pt.spot, n)
            e_ref = float(ref["price"]["e_ref"])
            if not p_stable:
                verdict_p = "unstable"
            elif n == 1000 and too_coarse_1000:
                verdict_p = "reference_too_coarse_for_N1000"
            else:
                verdict_p = "pass" if abs(res_p) <= bud_p + e_ref else "fail"
            rec[f"crr_p_{n}"] = float(c["price"])
            rec[f"res_p_{n}"] = res_p
            rec[f"verdict_p_{n}"] = verdict_p
            rec[f"cv_shift_{n}"] = float(c["bsm_european_price"]) - float(c["crr_european_price"])
            rec[f"crr_bsm_{n}"] = float(c["bsm_european_price"])
            rec[f"steps_eff_{n}"] = int(c["steps_effective"])
            if n in GREEK_STEPS:
                # delta
                d_res = float(c["delta"]) - float(ref["delta"]["v_r"]) if c["delta"] is not None else math.nan
                d_bud = delta_budget(regime, n)
                rec[f"res_delta_{n}"] = d_res
                rec[f"verdict_delta_{n}"] = ("unstable" if not g_stab["delta"][0]
                                             else ("pass" if abs(d_res) <= d_bud + float(ref["delta"]["e_ref"]) else "fail"))
                # gamma * S
                g_res_s = (float(c["gamma"]) - float(ref["gamma"]["v_r"])) * pt.spot if c["gamma"] is not None else math.nan
                g_bud_s = gamma_s_budget(regime, float(ref["gamma"]["v_r"]), pt.spot, n)
                rec[f"res_gamma_s_{n}"] = g_res_s
                rec[f"verdict_gamma_{n}"] = ("unstable" if not g_stab["gamma"][0]
                                             else ("pass" if abs(g_res_s) <= g_bud_s + float(ref["gamma"]["e_ref"]) * pt.spot else "fail"))
                # vega
                v_res = float(c["vega"]) - float(ref["vega"]["v_r"]) if c["vega"] is not None else math.nan
                v_bud = vega_budget(float(ref["vega"]["v_r"]), pt.spot, n)
                rec[f"res_vega_{n}"] = v_res
                rec[f"verdict_vega_{n}"] = ("unstable" if not g_stab["vega"][0]
                                            else ("pass" if abs(v_res) <= v_bud + float(ref["vega"]["e_ref"]) else "fail"))
        rows.append(rec)

    grid_rows = [r for r in rows if r["set_name"] == "grid_1800"]

    # Regime x N x metric table on the 1,800-point synthetic grid
    summary_table: List[Dict[str, Any]] = []
    for reg in ALL_REGIMES:
        sub = [r for r in grid_rows if r["regime"] == reg]
        for n in CRR_STEPS:
            n_pass = sum(1 for r in sub if r[f"verdict_p_{n}"] == "pass")
            n_fail = sum(1 for r in sub if r[f"verdict_p_{n}"] == "fail")
            n_unst = sum(1 for r in sub if r[f"verdict_p_{n}"] == "unstable")
            n_coarse = sum(1 for r in sub if r[f"verdict_p_{n}"] == "reference_too_coarse_for_N1000")
            eval_res = [r[f"res_p_{n}"] for r in sub if r[f"verdict_p_{n}"] in ("pass", "fail")]
            summary_table.append({
                "regime": reg, "metric": "price", "steps": n, "total": len(sub),
                "pass": n_pass, "fail": n_fail, "unstable": n_unst, "too_coarse": n_coarse,
                "pass_rate": (n_pass / (n_pass + n_fail)) if (n_pass + n_fail) else None,
                **_residual_stats(eval_res),
            })
        for metric, res_k, v_k in (("delta", "res_delta", "verdict_delta"),
                                   ("gamma_s", "res_gamma_s", "verdict_gamma"),
                                   ("vega", "res_vega", "verdict_vega")):
            for n in GREEK_STEPS:
                n_pass = sum(1 for r in sub if r[f"{v_k}_{n}"] == "pass")
                n_fail = sum(1 for r in sub if r[f"{v_k}_{n}"] == "fail")
                n_unst = sum(1 for r in sub if r[f"{v_k}_{n}"] == "unstable")
                eval_res = [r[f"{res_k}_{n}"] for r in sub if r[f"{v_k}_{n}"] in ("pass", "fail")]
                summary_table.append({
                    "regime": reg, "metric": metric, "steps": n, "total": len(sub),
                    "pass": n_pass, "fail": n_fail, "unstable": n_unst, "too_coarse": 0,
                    "pass_rate": (n_pass / (n_pass + n_fail)) if (n_pass + n_fail) else None,
                    **_residual_stats(eval_res),
                })

    # Worst 10 cases at N=500 across gating regimes (price) and per-regime worst cases
    def worst_list(subset: List[Dict[str, Any]], key: str, v_key: str, limit: int = 10) -> List[Dict[str, Any]]:
        cand = [r for r in subset if r[v_key] in ("pass", "fail")]
        cand.sort(key=lambda r: abs(r[key]), reverse=True)
        out = []
        for r in cand[:limit]:
            out.append({
                "point_id": r["point_id"], "regime": r["regime"], "type": r["option_type"],
                "S": r["spot"], "K": r["strike"], "T": r["expiry"], "sigma": r["sigma"],
                "r": r["rate"], "q": r["dividend"], "v_r": r["v_r"], "e_ref": r["e_ref"],
                "crr_500": r["crr_p_500"], "residual": r[key], "verdict": r[v_key],
                "cv_shift_500": r["cv_shift_500"], "steps_eff_500": r["steps_eff_500"],
            })
        return out

    gating_grid = [r for r in grid_rows if r["regime"] in GATING_REGIMES]
    non_r3_gating = [r for r in grid_rows if r["regime"] in ("R1", "R2", "R5-std", "R5-short")]

    # Unstable reference breakdown on 1,800-point grid
    unstable_reasons: Dict[str, int] = {}
    for r in grid_rows:
        if not r["price_stable"]:
            k = f"{r['regime']} | {r['price_stability_reason']}"
            unstable_reasons[k] = unstable_reasons.get(k, 0) + 1

    # ---- Pre-registered hypotheses H-OE20-1..4 ----
    # H-OE20-1: >= 99% of stable R1/R2/R5 points pass N=500 price budget
    h1_eval = [r for r in non_r3_gating if r["verdict_p_500"] in ("pass", "fail")]
    h1_pass = sum(1 for r in h1_eval if r["verdict_p_500"] == "pass")
    h1_rate = (h1_pass / len(h1_eval)) if h1_eval else 0.0
    h1_verdict = "SUPPORTED" if (h1_eval and h1_rate >= 0.99) else "REFUTED"

    # H-OE20-2: R1 median |err| strictly decreases N=200 -> N=500 -> N=1000
    r1_all_stable = [r for r in grid_rows if r["regime"] == "R1" and r["price_stable"]]
    r1_common = [r for r in r1_all_stable if not r["too_coarse_for_N1000"]]
    med_all = {n: float(np.median([abs(r[f"res_p_{n}"]) for r in r1_all_stable])) if r1_all_stable else None for n in CRR_STEPS}
    med_common = {n: float(np.median([abs(r[f"res_p_{n}"]) for r in r1_common])) if r1_common else None for n in CRR_STEPS}
    h2_common_mono = (med_common[1000] is not None and med_common[500] is not None and med_common[200] is not None
                      and med_common[1000] < med_common[500] < med_common[200])
    h2_all_mono = (med_all[1000] is not None and med_all[500] is not None and med_all[200] is not None
                   and med_all[1000] < med_all[500] < med_all[200])
    h2_verdict = "SUPPORTED" if (h2_common_mono and h2_all_mono) else ("MIXED" if (h2_common_mono or h2_all_mono) else "REFUTED")

    # H-OE20-3: OE-10 named case + R3 signed residual & Spearman vs BSM - E_bar
    named_row = next((r for r in rows if r["point_id"] == "OE10_K108"), None)
    named_check: Dict[str, Any] = {}
    if named_row is not None:
        diff_from_8 = float(named_row["v_r"]) - 8.0
        p500_minus_vr = float(named_row["res_p_500"])
        cv_500 = float(named_row["cv_shift_500"])
        rel_gap = abs(p500_minus_vr - cv_500) / abs(cv_500) if cv_500 != 0 else math.inf
        named_check = {
            "v_r": named_row["v_r"], "e_ref": named_row["e_ref"], "v_r_minus_8": diff_from_8,
            "v_r_eq_8_within_eref": abs(diff_from_8) <= float(named_row["e_ref"]),
            "p500": named_row["crr_p_500"], "p500_minus_v_r": p500_minus_vr,
            "cv_shift_500": cv_500, "rel_diff_vs_cv_shift": rel_gap,
            "within_10pct_of_cv_shift": rel_gap <= 0.10,
        }
    r3_stable = [r for r in grid_rows if r["regime"] == "R3" and r["price_stable"]]
    r3_res = [float(r["res_p_500"]) for r in r3_stable]
    r3_cv = [float(r["cv_shift_500"]) for r in r3_stable]
    r3_nonneg = sum(1 for x in r3_res if x >= -1e-12)
    r3_rho = spearman_rho(r3_res, r3_cv)
    r3_ex_region = [r for r in r3_stable if (float(r["v_r"]) - float(r["intrinsic"])) <= 1e-6 * float(r["spot"])]
    r3_ex_rho = spearman_rho([float(r["res_p_500"]) for r in r3_ex_region],
                             [float(r["cv_shift_500"]) for r in r3_ex_region])
    h3_named_ok = bool(named_check.get("v_r_eq_8_within_eref") and named_check.get("within_10pct_of_cv_shift"))
    h3_rho_ok = r3_rho is not None and r3_rho > 0.5
    h3_verdict = "SUPPORTED" if (h3_named_ok and h3_rho_ok) else ("PARTIAL" if h3_named_ok else "REFUTED")

    # H-OE20-4: zero-dividend calls with r >= 0
    zdc_rows = [r for r in grid_rows if r["option_type"] == "call" and r["dividend"] == 0.0 and r["rate"] >= 0.0]
    zdc_max_crr_bsm = max((abs(r["crr_p_500"] - r["crr_bsm_500"]) / r["spot"] for r in zdc_rows), default=0.0)
    zdc_stable = [r for r in zdc_rows if r["price_stable"]]
    zdc_max_ref_bsm = max((abs(r["v_r"] - r["bsm_ref"]) / r["spot"] for r in zdc_stable), default=0.0)
    zdc_max_euro_bsm = max((abs(r["euro_v_r"] - r["bsm_ref"]) / r["spot"] for r in zdc_stable), default=0.0)
    h4_verdict = "SUPPORTED" if (zdc_rows and zdc_max_crr_bsm <= 1e-12 and zdc_max_ref_bsm <= 1e-6
                                 and zdc_max_euro_bsm <= 1e-6) else "REFUTED"

    return {
        "solver_version": SOLVER_VERSION,
        "counts": {
            "grid_1800": len(grid_rows),
            "m2a_vectors": sum(1 for r in rows if r["set_name"] == "m2a_vectors"),
            "oe10_named": sum(1 for r in rows if r["set_name"] == "oe10_named"),
            "by_regime_grid": {reg: sum(1 for r in grid_rows if r["regime"] == reg) for reg in ALL_REGIMES},
            "stable_price_grid": sum(1 for r in grid_rows if r["price_stable"]),
            "unstable_price_grid": sum(1 for r in grid_rows if not r["price_stable"]),
            "unstable_reasons_grid": dict(sorted(unstable_reasons.items())),
        },
        "summary_table": summary_table,
        "worst_10_gating_price_500": worst_list(gating_grid, "res_p_500", "verdict_p_500", 10),
        "worst_10_non_r3_gating_price_500": worst_list(non_r3_gating, "res_p_500", "verdict_p_500", 10),
        "worst_10_r1_price_500": worst_list([r for r in grid_rows if r["regime"] == "R1"], "res_p_500", "verdict_p_500", 10),
        "worst_10_gating_delta_500": worst_list(gating_grid, "res_delta_500", "verdict_delta_500", 10),
        "worst_10_gating_gamma_s_500": worst_list(gating_grid, "res_gamma_s_500", "verdict_gamma_500", 10),
        "worst_10_gating_vega_500": worst_list(gating_grid, "res_vega_500", "verdict_vega_500", 10),
        "hypotheses": {
            "H-OE20-1": {
                "verdict": h1_verdict, "pass": h1_pass, "evaluated": len(h1_eval), "pass_rate": h1_rate,
                "unstable_excluded": sum(1 for r in non_r3_gating if r["verdict_p_500"] == "unstable"),
            },
            "H-OE20-2": {
                "verdict": h2_verdict, "n_r1_stable": len(r1_all_stable), "n_r1_common_n1000": len(r1_common),
                "median_abs_all_r1": med_all, "median_abs_common_n1000": med_common,
                "monotone_all": h2_all_mono, "monotone_common": h2_common_mono,
            },
            "H-OE20-3": {
                "verdict": h3_verdict, "named_K108": named_check,
                "r3_stable_count": len(r3_stable), "r3_nonneg_count": r3_nonneg,
                "r3_residual_stats": _residual_stats(r3_res), "r3_spearman_rho": r3_rho,
                "r3_exercise_region_count": len(r3_ex_region), "r3_exercise_region_spearman_rho": r3_ex_rho,
                "r3_exercise_region_nonneg": sum(1 for r in r3_ex_region if float(r["res_p_500"]) >= -1e-12),
            },
            "H-OE20-4": {
                "verdict": h4_verdict, "n_zdc": len(zdc_rows), "n_zdc_stable": len(zdc_stable),
                "max_crr_minus_bsm_rel": zdc_max_crr_bsm, "max_amer_ref_minus_bsm_rel": zdc_max_ref_bsm,
                "max_euro_ref_minus_bsm_rel": zdc_max_euro_bsm,
            },
        },
        "m2a_vectors": [r for r in rows if r["set_name"] == "m2a_vectors"],
        "oe10_named": [r for r in rows if r["set_name"] == "oe10_named"],
        "rows": rows,
    }


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def write_outputs(report: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = report["rows"]
    if rows:
        csv_path = out_dir / "oe20_grid_results.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    summary_only = _sanitize_json({k: v for k, v in report.items() if k != "rows"})
    (out_dir / "oe20_summary.json").write_text(json.dumps(summary_only, indent=2, allow_nan=False), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="OE-20 independent FD benchmark vs American CRR pricer")
    ap.add_argument("--full-grid", action="store_true", help="Run all 1,800 synthetic grid points + V1-V7 + OE-10 K=104..112")
    ap.add_argument("--subset", type=int, default=0, help="Run only first N synthetic grid points (+ anchors/named)")
    ap.add_argument("--ref-bin", default=None, help="Path to test_oe20_benchmark executable")
    ap.add_argument("--pricer-bin", default=None, help="Path to bsm_pricer_cli executable")
    ap.add_argument("--output-dir", default="outputs/oe20", help="Output directory (git-ignored)")
    ap.add_argument("--cache-file", default=None, help="FD reference JSONL cache (default: <output-dir>/fd_ref_cache.jsonl)")
    args = ap.parse_args(argv)

    ref_bin = find_fd_driver(args.ref_bin)
    pricer_bin = find_pricer_binary(args.pricer_bin, required=True)
    assert pricer_bin is not None
    out_dir = Path(args.output_dir)
    cache_path = Path(args.cache_file) if args.cache_file else (out_dir / "fd_ref_cache.jsonl")

    grid = build_synthetic_grid()
    if args.subset > 0 and not args.full_grid:
        grid = grid[:args.subset]
    elif not args.full_grid:
        grid = grid[:24]
    points = grid + build_anchor_and_named_points()

    refs = load_or_compute_references(points, ref_bin, cache_path)
    crr = run_crr_batch(points, pricer_bin, CRR_STEPS)
    report = evaluate_benchmark(points, refs, crr)
    report["provenance"] = {
        "ref_bin": str(ref_bin),
        "ref_bin_sha256": hashlib.sha256(ref_bin.read_bytes()).hexdigest(),
        "pricer_bin": str(pricer_bin),
        "pricer_bin_sha256": hashlib.sha256(pricer_bin.read_bytes()).hexdigest(),
    }
    write_outputs(report, out_dir)
    print(json.dumps({
        "counts": report["counts"],
        "hypotheses": report["hypotheses"],
        "output_dir": str(out_dir),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
