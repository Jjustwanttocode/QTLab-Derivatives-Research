"""OE-51: Deterministic Monte Carlo Study Driver (European BSM control & Discrete Arithmetic Asian).

Explicit non-claim: OE-51 makes NO American-option simulation claim (``exercise="american"`` is
rejected with an explicit ``"no American simulation"`` error).

Drives the standalone C++17 binary ``oe51_mc_cli`` (``--batch-stdin`` and single-shot) to produce:
- ``oe51_convergence.csv``
- ``oe51_efficiency.csv``
- ``oe51_coverage.csv``
- ``oe51_asian_reference.json``
- ``oe51_se_convergence.png`` (log-log SE vs M with slope -1/2 guide)
- ``oe51_efficiency_gains.png`` (efficiency gain bar chart)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ENGINE_VERSION = "oe51.mc.v1"
EURO_STRIKES = (90.0, 100.0, 110.0)
EURO_TYPES = ("call", "put")
EURO_ESTIMATORS = ("plain", "antithetic", "cv")
EURO_POWERS = tuple(range(12, 21))    # 2^12 .. 2^20
EURO_HEADLINE_M = 1 << 20

ASIAN_STEPS = (12, 52)
ASIAN_STRIKES = (90.0, 100.0, 110.0)
ASIAN_ESTIMATORS = ("plain", "antithetic", "cv", "cv_beta1")
ASIAN_POWERS = tuple(range(10, 19))   # 2^10 .. 2^18
ASIAN_HEADLINE_M = 1 << 18
ASIAN_REF_M = 1 << 24
ASIAN_REF_B = 64
ASIAN_REF_SEED = 4242

COVERAGE_SEEDS = tuple(20260301 + i for i in range(50))
DEFAULT_SEED = 20260301
DEFAULT_B = 32


def find_mc_cli(explicit: Optional[str | os.PathLike] = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"oe51_mc_cli not found: {p}")
    env = os.environ.get("QTLAB_OE51_BIN")
    if env:
        p = Path(env)
        if p.is_file():
            return p
        raise FileNotFoundError(f"QTLAB_OE51_BIN missing: {p}")
    pricer_env = os.environ.get("QTLAB_PRICER_BIN")
    if pricer_env:
        parent = Path(pricer_env).resolve().parent
        for exe_name in ("oe51_mc_cli.exe", "oe51_mc_cli"):
            cand = parent / exe_name
            if cand.is_file():
                return cand
    root = Path(__file__).resolve().parents[2]
    for rel in ("build/oe51-verify/oe51_mc_cli.exe", "build/Release/oe51_mc_cli.exe",
                "build/oe51_mc_cli.exe", "build/oe51_mc_cli"):
        cand = root / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError("oe51_mc_cli executable not found; pass --mc-bin or set QTLAB_OE51_BIN")


def run_mc_batch(jobs: Sequence[Dict[str, Any]], cli_bin: Path, raise_on_error: bool = True) -> List[Dict[str, Any]]:
    """Run jobs through ``oe51_mc_cli --batch-stdin``."""
    if not jobs:
        return []
    lines = []
    for j in jobs:
        lines.append(
            f"{j['id']} {j['contract']} {j.get('exercise', 'european')} {j['type']} "
            f"{float(j.get('spot', 100.0)):.17g} {float(j['strike']):.17g} {float(j.get('expiry', 1.0)):.17g} "
            f"{float(j.get('rate', 0.05)):.17g} {float(j.get('dividend', 0.02)):.17g} "
            f"{float(j.get('sigma', 0.20)):.17g} {int(j.get('n_steps', 12))} {j['estimator']} "
            f"{int(j['paths'])} {int(j.get('units', DEFAULT_B))} {int(j.get('seed', DEFAULT_SEED))} "
            f"{int(j.get('threads', os.cpu_count() or 1))} {int(j.get('repeats', 1))}\n"
        )
    proc = subprocess.run([str(cli_bin), "--batch-stdin"], input="".join(lines).encode("utf-8"),
                          capture_output=True, timeout=1800, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"oe51_mc_cli exited {proc.returncode}: {proc.stderr.decode('utf-8', errors='replace')[:300]}")
    out = [json.loads(ln) for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    if len(out) != len(jobs):
        raise RuntimeError(f"oe51_mc_cli returned {len(out)} lines for {len(jobs)} jobs")
    if raise_on_error:
        for r in out:
            if r.get("ok") is not True:
                raise RuntimeError(f"oe51_mc_cli job {r.get('id')} failed: {r.get('error')}")
    return out


def run_mc_single(cli_bin: Path, args: Sequence[str]) -> Tuple[int, Dict[str, Any], str]:
    proc = subprocess.run([str(cli_bin), *args], capture_output=True, text=True, timeout=120, check=False)
    raw = proc.stdout.strip()
    return proc.returncode, json.loads(raw), raw


def ols_log_slope(ms: Sequence[int], ses: Sequence[float]) -> float:
    x = np.log(np.asarray(ms, dtype=float))
    y = np.log(np.asarray(ses, dtype=float))
    xm, ym = x.mean(), y.mean()
    return float(np.dot(x - xm, y - ym) / np.dot(x - xm, x - xm))


def verify_t1_sha256(cli_bin: Path) -> Dict[str, Any]:
    """T1: bit-identical JSON SHA-256 across 2 runs and across 1 vs 8 threads."""
    checks = []
    for contract, est in (("european", "cv"), ("asian", "cv")):
        base = ["--contract", contract, "--type", "call", "--spot", "100", "--strike", "100",
                "--expiry", "1", "--rate", "0.05", "--dividend", "0.02", "--vol", "0.20",
                "--steps", "12", "--estimator", est, "--paths", "16384", "--units", "32", "--seed", "20260301"]
        rc1, _, raw1 = run_mc_single(cli_bin, [*base, "--threads", "1"])
        rc2, _, raw2 = run_mc_single(cli_bin, [*base, "--threads", "1"])
        rc8, _, raw8 = run_mc_single(cli_bin, [*base, "--threads", "8"])
        assert rc1 == 0 and rc2 == 0 and rc8 == 0
        h1 = hashlib.sha256(raw1.encode("utf-8")).hexdigest()
        h2 = hashlib.sha256(raw2.encode("utf-8")).hexdigest()
        h8 = hashlib.sha256(raw8.encode("utf-8")).hexdigest()
        checks.append({
            "contract": contract, "estimator": est, "sha256_run1_t1": h1,
            "sha256_run2_t1": h2, "sha256_run1_t8": h8,
            "bitwise_identical": (raw1 == raw2 == raw8 and h1 == h2 == h8),
        })
    return {"all_bitwise_identical": all(c["bitwise_identical"] for c in checks), "checks": checks}


def run_full_study(cli_bin: Path, out_dir: Path, threads: Optional[int] = None) -> Dict[str, Any]:
    """Execute the full OE-51 study (T1-T10, H-OE51-1/2, CSVs, JSON, and 2 PNG plots)."""
    thr = threads or (os.cpu_count() or 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    t1 = verify_t1_sha256(cli_bin)

    # 1. High-budget arithmetic Asian references (M = 2^24, B = 64, seed = 4242)
    ref_jobs = [
        {"id": f"REF_n{n}_K{int(k)}", "contract": "asian", "type": "call", "strike": k, "n_steps": n,
         "estimator": "cv", "paths": ASIAN_REF_M, "units": ASIAN_REF_B, "seed": ASIAN_REF_SEED,
         "threads": thr, "repeats": 1}
        for n in ASIAN_STEPS for k in ASIAN_STRIKES
    ]
    ref_outs = run_mc_batch(ref_jobs, cli_bin)
    asian_refs = {(r["n_steps"], float(r["strike"])): r for r in ref_outs}

    # 2. Convergence curves + headline 5-repeat wall-time timing
    conv_jobs: List[Dict[str, Any]] = []
    for typ in EURO_TYPES:
        for k in EURO_STRIKES:
            for est in EURO_ESTIMATORS:
                for p in EURO_POWERS:
                    m = 1 << p
                    conv_jobs.append({
                        "id": f"E_{typ}_K{int(k)}_{est}_M{m}", "contract": "european", "type": typ,
                        "strike": k, "estimator": est, "paths": m, "units": DEFAULT_B,
                        "seed": DEFAULT_SEED, "threads": thr, "repeats": 5 if m == EURO_HEADLINE_M else 1,
                    })
    for n in ASIAN_STEPS:
        for k in ASIAN_STRIKES:
            for est in ASIAN_ESTIMATORS:
                for p in ASIAN_POWERS:
                    m = 1 << p
                    conv_jobs.append({
                        "id": f"A_n{n}_K{int(k)}_{est}_M{m}", "contract": "asian", "type": "call",
                        "strike": k, "n_steps": n, "estimator": est, "paths": m, "units": DEFAULT_B,
                        "seed": DEFAULT_SEED, "threads": thr, "repeats": 5 if m == ASIAN_HEADLINE_M else 1,
                    })
    conv_outs = run_mc_batch(conv_jobs, cli_bin)

    conv_rows: List[Dict[str, Any]] = []
    for r in conv_outs:
        if r["contract"] == "european":
            case_label = f"euro_{r['type']}_K{int(r['strike'])}"
            truth = float(r["closed_form"])
            ref_se = 0.0
        else:
            case_label = f"asian_n{r['n_steps']}_K{int(r['strike'])}"
            ref = asian_refs[(r["n_steps"], float(r["strike"]))]
            truth = float(ref["estimate"])
            ref_se = float(ref["se"])
        bias = float(r["estimate"]) - truth
        comb_se = math.hypot(float(r["se"]), ref_se)
        conv_rows.append({
            "contract": r["contract"], "case": case_label, "type": r["type"], "strike": r["strike"],
            "n_steps": r.get("n_steps", 0), "estimator": r["estimator"], "M": r["paths"], "B": r["units"],
            "estimate": r["estimate"], "se": r["se"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "truth": truth, "ref_se": ref_se, "bias": bias, "abs_bias_over_se": abs(bias) / comb_se,
            "var_per_work": r["var_per_work"], "beta": r["beta"], "pilot_paths": r["pilot_paths"],
            "median_wall_seconds": r["median_wall_seconds"], "repeats": r["repeats"],
        })

    # 3. Efficiency table (headline M) + T4 log-log SE slopes
    eff_rows: List[Dict[str, Any]] = []
    # Group by (contract, case)
    by_case: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in conv_rows:
        by_case.setdefault((row["contract"], row["case"]), []).append(row)

    h1_eff = None
    h2_vrf = None
    euro_t4_in_band = 0
    asian_t4_in_band = 0
    t4_excursions: List[Dict[str, Any]] = []
    for (contract, case), crows in sorted(by_case.items()):
        head_m = EURO_HEADLINE_M if contract == "european" else ASIAN_HEADLINE_M
        head = {r["estimator"]: r for r in crows if r["M"] == head_m}
        plain = head["plain"]
        v_p, t_p = float(plain["var_per_work"]), float(plain["median_wall_seconds"])
        for est, hr in head.items():
            curve = sorted([r for r in crows if r["estimator"] == est], key=lambda x: x["M"])
            slope = ols_log_slope([r["M"] for r in curve], [r["se"] for r in curve])
            in_band = (-0.55 <= slope <= -0.45)
            if contract == "european":
                if in_band:
                    euro_t4_in_band += 1
            else:
                if in_band:
                    asian_t4_in_band += 1
            if not in_band:
                t4_excursions.append({"contract": contract, "case": case, "estimator": est, "se_log_slope": slope})
            v_m, t_m = float(hr["var_per_work"]), float(hr["median_wall_seconds"])
            vrf = v_p / v_m
            eff = (v_p * t_p) / (v_m * t_m)
            eff_rows.append({
                "contract": contract, "case": case, "estimator": est, "M": head_m,
                "estimate": hr["estimate"], "se": hr["se"], "abs_bias_over_se": hr["abs_bias_over_se"],
                "var_per_work": v_m, "median_wall_seconds": t_m, "var_per_second": v_m * t_m,
                "vrf": vrf, "efficiency_gain": eff, "se_log_slope": slope,
                "beta": hr["beta"], "pilot_paths": hr["pilot_paths"],
            })
            if case == "euro_call_K90" and est == "cv":
                h1_eff = eff
            if case == "asian_n12_K100" and est == "cv":
                h2_vrf = vrf
    t4_slopes_ok = (euro_t4_in_band == len(EURO_TYPES) * len(EURO_STRIKES) * len(EURO_ESTIMATORS))

    # 3b. Orthogonal 10-seed RMS-SE T4 verification (seeds 20260301..20260310) on excursion cells
    rms_seeds = COVERAGE_SEEDS[:10]
    rms_jobs: List[Dict[str, Any]] = []
    euro_curve_ms = [1 << p for p in EURO_POWERS]
    asian_curve_ms = [1 << p for p in ASIAN_POWERS]
    rms_specs = [
        ("euro_put_K100:antithetic", "european", "put", 100.0, 0, "antithetic", euro_curve_ms),
        ("asian_n52_K90:plain", "asian", "call", 90.0, 52, "plain", asian_curve_ms),
        ("asian_n52_K110:plain", "asian", "call", 110.0, 52, "plain", asian_curve_ms),
    ]
    for label, contract, typ, k, n_steps, est, ms_grid in rms_specs:
        for m in ms_grid:
            for seed in rms_seeds:
                job: Dict[str, Any] = {
                    "id": f"RMS|{label}|{m}|{seed}", "contract": contract, "type": typ,
                    "strike": k, "estimator": est, "paths": m, "units": DEFAULT_B,
                    "seed": seed, "threads": thr, "repeats": 1,
                }
                if contract == "asian":
                    job["n_steps"] = n_steps
                rms_jobs.append(job)
    rms_outs = run_mc_batch(rms_jobs, cli_bin)
    rms_by_key: Dict[Tuple[str, int], List[float]] = {}
    for r in rms_outs:
        _, label, m_s, _ = str(r["id"]).split("|")
        rms_by_key.setdefault((label, int(m_s)), []).append(float(r["se"]))
    t4_rms_check: Dict[str, Any] = {}
    for label, _, _, _, _, _, ms_grid in rms_specs:
        rms_ses = [math.sqrt(sum(s * s for s in rms_by_key[(label, m)]) / len(rms_seeds)) for m in ms_grid]
        rms_slope = ols_log_slope(ms_grid, rms_ses)
        t4_rms_check[label] = {
            "seeds": f"{rms_seeds[0]}..{rms_seeds[-1]}",
            "rms_se_log_slope": rms_slope,
            "in_tight_band_052_048": (-0.52 <= rms_slope <= -0.48),
        }

    # 4. 50-seed coverage (18 European cells @ M=2^20 + 6 Asian CV cells @ M=2^18)
    cov_jobs: List[Dict[str, Any]] = []
    for typ in EURO_TYPES:
        for k in EURO_STRIKES:
            for est in EURO_ESTIMATORS:
                for seed in COVERAGE_SEEDS:
                    cov_jobs.append({
                        "id": f"CE_{typ}_K{int(k)}_{est}_{seed}", "contract": "european", "type": typ,
                        "strike": k, "estimator": est, "paths": EURO_HEADLINE_M, "units": DEFAULT_B,
                        "seed": seed, "threads": thr, "repeats": 1,
                    })
    for n in ASIAN_STEPS:
        for k in ASIAN_STRIKES:
            for seed in COVERAGE_SEEDS:
                cov_jobs.append({
                    "id": f"CA_n{n}_K{int(k)}_cv_{seed}", "contract": "asian", "type": "call",
                    "strike": k, "n_steps": n, "estimator": "cv", "paths": ASIAN_HEADLINE_M,
                    "units": DEFAULT_B, "seed": seed, "threads": thr, "repeats": 1,
                })
    cov_outs = run_mc_batch(cov_jobs, cli_bin)

    cov_rows: List[Dict[str, Any]] = []
    cell_counts: Dict[Tuple[str, str, str], int] = {}
    for r in cov_outs:
        if r["contract"] == "european":
            case = f"euro_{r['type']}_K{int(r['strike'])}"
            truth = float(r["closed_form"])
            covered = (float(r["ci_low"]) <= truth <= float(r["ci_high"]))
        else:
            case = f"asian_n{r['n_steps']}_K{int(r['strike'])}"
            ref = asian_refs[(r["n_steps"], float(r["strike"]))]
            truth = float(ref["estimate"])
            half = float(r["t_crit"]) * math.hypot(float(r["se"]), float(ref["se"]))
            covered = abs(float(r["estimate"]) - truth) <= half
        key = (r["contract"], case, r["estimator"])
        cell_counts[key] = cell_counts.get(key, 0) + (1 if covered else 0)
        cov_rows.append({
            "contract": r["contract"], "case": case, "estimator": r["estimator"], "seed": r["master_seed"],
            "estimate": r["estimate"], "se": r["se"], "truth": truth, "covered": int(covered),
        })

    euro_cov = {f"{case}:{est}": cnt for (c, case, est), cnt in sorted(cell_counts.items()) if c == "european"}
    asian_cov = {f"{case}:{est}": cnt for (c, case, est), cnt in sorted(cell_counts.items()) if c == "asian"}
    euro_50_of_50 = sum(1 for v in euro_cov.values() if v == 50)

    # Write CSVs
    def dump_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    dump_csv(out_dir / "oe51_convergence.csv", conv_rows)
    dump_csv(out_dir / "oe51_efficiency.csv", eff_rows)
    dump_csv(out_dir / "oe51_coverage.csv", cov_rows)

    summary = {
        "engine_version": ENGINE_VERSION,
        "cli_bin": str(cli_bin),
        "cli_bin_sha256": hashlib.sha256(cli_bin.read_bytes()).hexdigest(),
        "american_mc_claim": "none (explicitly rejected with 'no American simulation' error)",
        "T1_determinism": t1,
        "T4_all_euro_slopes_in_band": t4_slopes_ok,
        "T4_single_seed_euro_in_band_count": euro_t4_in_band,
        "T4_single_seed_euro_total": len(EURO_TYPES) * len(EURO_STRIKES) * len(EURO_ESTIMATORS),
        "T4_single_seed_asian_in_band_count": asian_t4_in_band,
        "T4_single_seed_asian_total": len(ASIAN_STEPS) * len(ASIAN_STRIKES) * len(ASIAN_ESTIMATORS),
        "T4_single_seed_excursions": t4_excursions,
        "T4_10seed_rms_se_check": t4_rms_check,
        "H-OE51-1": {
            "case": "euro_call_K90", "estimator": "cv", "efficiency_gain": h1_eff,
            "threshold": 2.0, "verdict": "SUPPORTED" if (h1_eff is not None and h1_eff >= 2.0) else "REFUTED",
        },
        "H-OE51-2": {
            "case": "asian_n12_K100", "estimator": "cv", "vrf": h2_vrf,
            "threshold": 10.0, "verdict": "SUPPORTED" if (h2_vrf is not None and h2_vrf >= 10.0) else "REFUTED",
        },
        "T3_euro_coverage_50seeds": {
            "min_count": min(euro_cov.values()), "max_count": max(euro_cov.values()),
            "all_ge_42": all(v >= 42 for v in euro_cov.values()),
            "cells_50_of_50": euro_50_of_50,
            "se_overestimation_flag_ge_6": euro_50_of_50 >= 6,
            "by_cell": euro_cov,
        },
        "T8_asian_cv_coverage_50seeds": {
            "min_count": min(asian_cov.values()), "max_count": max(asian_cov.values()),
            "all_ge_42": all(v >= 42 for v in asian_cov.values()),
            "by_cell": asian_cov,
        },
        "asian_references": {
            f"n{n}_K{int(k)}": {
                "n_steps": n, "strike": k, "paths": ASIAN_REF_M, "units": ASIAN_REF_B, "seed": ASIAN_REF_SEED,
                "estimate": r["estimate"], "se": r["se"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                "beta": r["beta"], "control_mean_C_G": r["control_mean"],
            }
            for (n, k), r in sorted(asian_refs.items())
        },
    }
    (out_dir / "oe51_asian_reference.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    # 5. Static plots (2 PNGs)
    _plot_convergence(conv_rows, out_dir / "oe51_se_convergence.png")
    _plot_efficiency(eff_rows, out_dir / "oe51_efficiency_gains.png")
    return summary


def _plot_convergence(conv_rows: Sequence[Dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=140)
    panels = [
        (axes[0], "euro_call_K100", "European Call K=100 (M = 2^12..2^20)", ("plain", "antithetic", "cv")),
        (axes[1], "asian_n12_K100", "Arithmetic Asian Call n=12, K=100 (M = 2^10..2^18)", ("plain", "antithetic", "cv", "cv_beta1")),
    ]
    for ax, case, title, ests in panels:
        ms_ref = None
        se_ref = None
        for est in ests:
            pts = sorted([r for r in conv_rows if r["case"] == case and r["estimator"] == est], key=lambda x: x["M"])
            ms = [r["M"] for r in pts]
            ses = [r["se"] for r in pts]
            ax.loglog(ms, ses, marker="o", linewidth=1.6, markersize=4, label=est)
            if est == "plain":
                ms_ref, se_ref = np.asarray(ms, dtype=float), float(ses[0])
        if ms_ref is not None and se_ref is not None:
            guide = se_ref * (ms_ref / ms_ref[0]) ** (-0.5)
            ax.loglog(ms_ref, guide, linestyle="--", color="black", alpha=0.65, label="slope -1/2 guide")
        ax.set_title(title)
        ax.set_xlabel("Work units M")
        ax.set_ylabel("Standard error (SE)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_efficiency(eff_rows: Sequence[Dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)
    # Left: European efficiency gains (antithetic, cv)
    euro_cases = sorted({r["case"] for r in eff_rows if r["contract"] == "european"})
    x = np.arange(len(euro_cases))
    w = 0.35
    for idx, est in enumerate(("antithetic", "cv")):
        vals = [next(r["efficiency_gain"] for r in eff_rows if r["case"] == c and r["estimator"] == est) for c in euro_cases]
        axes[0].bar(x + (idx - 0.5) * w, vals, width=w, label=est)
    axes[0].axhline(1.0, color="gray", linestyle=":", linewidth=1)
    axes[0].axhline(2.0, color="red", linestyle="--", linewidth=1, label="H-OE51-1 gate (2x)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.replace("euro_", "") for c in euro_cases], rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("Efficiency gain (v*t)_plain / (v*t)_method")
    axes[0].set_title("European Vanilla Efficiency Gain (M = 2^20)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    # Right: Asian efficiency gains (log scale because geometric CV is huge!)
    asian_cases = sorted({r["case"] for r in eff_rows if r["contract"] == "asian"})
    x2 = np.arange(len(asian_cases))
    w2 = 0.25
    for idx, est in enumerate(("antithetic", "cv", "cv_beta1")):
        vals = [next(r["efficiency_gain"] for r in eff_rows if r["case"] == c and r["estimator"] == est) for c in asian_cases]
        axes[1].bar(x2 + (idx - 1) * w2, vals, width=w2, label=est)
    axes[1].set_yscale("log")
    axes[1].axhline(10.0, color="red", linestyle="--", linewidth=1, label="H-OE51-2 ref (10x)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([c.replace("asian_", "") for c in asian_cases], rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Efficiency gain (log scale)")
    axes[1].set_title("Discrete Arithmetic Asian Efficiency Gain (M = 2^18)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="OE-51 deterministic Monte Carlo study driver")
    ap.add_argument("--mc-bin", default=None, help="Path to oe51_mc_cli executable")
    ap.add_argument("--output-dir", default="outputs/oe51", help="Output directory (git-ignored)")
    ap.add_argument("--threads", type=int, default=None, help="Worker thread count (output is thread-invariant)")
    args = ap.parse_args(argv)
    cli_bin = find_mc_cli(args.mc_bin)
    summary = run_full_study(cli_bin, Path(args.output_dir), args.threads)
    print(json.dumps({
        "T1_bitwise_identical": summary["T1_determinism"]["all_bitwise_identical"],
        "T4_all_euro_slopes_in_band": summary["T4_all_euro_slopes_in_band"],
        "T4_single_seed_euro_in_band_count": summary["T4_single_seed_euro_in_band_count"],
        "T4_single_seed_asian_in_band_count": summary["T4_single_seed_asian_in_band_count"],
        "T4_10seed_rms_se_check": summary["T4_10seed_rms_se_check"],
        "H-OE51-1": summary["H-OE51-1"],
        "H-OE51-2": summary["H-OE51-2"],
        "T3_euro_coverage": {k: v for k, v in summary["T3_euro_coverage_50seeds"].items() if k != "by_cell"},
        "T8_asian_coverage": {k: v for k, v in summary["T8_asian_cv_coverage_50seeds"].items() if k != "by_cell"},
        "output_dir": args.output_dir,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
