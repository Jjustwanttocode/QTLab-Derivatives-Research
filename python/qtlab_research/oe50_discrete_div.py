"""OE-50: Event-Aligned Discrete Cash-Dividend Finite-Difference Model (docs/oe50_spec.md).

Opt-in Python driver around ``test_oe50_discrete_div --batch`` (C++17 uniform-S Crank-Nicolson +
Rannacher + PSOR / Brennan-Schwartz solver; empty/dropped schedules delegate directly to OE-20).

Provides:
- Strict schedule normalization, ex-date 09:30 ET event-time conversion, and no-double-counting guards.
- Frozen synthetic continuous-yield vs discrete-cash comparison grid + H-OE50-1 evaluation (§5).
- Explicitly RETROSPECTIVE (not point-in-time) ex-dividend sensitivity table on M2A call legs (§8).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import m1b_data as md
from . import m1c_data as cd
from . import m1d_data as dd

SOLVER_VERSION = "oe50.discdiv.v1"
RETROSPECTIVE_WARNING = (
    "Ex-dates and amounts are taken from the cache after the fact; "
    "announcement timing is unverified; not a point-in-time result."
)


@dataclass(frozen=True)
class DividendEvent:
    time: float
    amount: float


@dataclass(frozen=True)
class ExcludedEvent:
    time: float
    amount: float
    reason: str


def ex_date_to_years(valuation_date: dt.date, ex_date: dt.date) -> float:
    """Spec §2 item 2: ``(ex_date 09:30 ET - valuation_date 16:00 ET) / (365 * 86400)``.

    An ex-date equal to ``valuation_date`` gives ``-6.5 / (365*24) < 0`` (excluded); an ex-date equal to
    ``expiry_date`` gives ``T - 6.5 / (365*24) < T`` (active, since stock trades ex-div from the open).
    """
    delta_days = (ex_date - valuation_date).days
    seconds = delta_days * 86400.0 + (9.5 - 16.0) * 3600.0
    return seconds / (365.0 * 86400.0)


def normalize_schedule(raw: Sequence[Tuple[float, float] | DividendEvent], expiry: float,
                       dynamics: str = "cash") -> Tuple[List[DividendEvent], List[ExcludedEvent]]:
    """Validate and normalize a dividend schedule per docs/oe50_spec.md §2."""
    if not math.isfinite(expiry) or expiry < 0.0:
        raise ValueError("INVALID_SCHEDULE: expiry must be finite and >= 0")
    merged: Dict[float, float] = {}
    excluded: List[ExcludedEvent] = []
    for item in raw:
        t, amt = (item.time, item.amount) if isinstance(item, DividendEvent) else (float(item[0]), float(item[1]))
        if not (math.isfinite(t) and math.isfinite(amt)):
            raise ValueError("INVALID_SCHEDULE: dividend time and amount must be finite")
        if amt < 0.0:
            raise ValueError("INVALID_SCHEDULE: dividend amount must be >= 0")
        if dynamics == "prop" and amt >= 1.0:
            raise ValueError("INVALID_SCHEDULE: proportional dividend must be < 1")
        if t <= 0.0:
            excluded.append(ExcludedEvent(t, amt, "dividend_before_valuation"))
            continue
        if t >= expiry:
            excluded.append(ExcludedEvent(t, amt, "dividend_at_or_after_expiry"))
            continue
        if amt == 0.0:
            excluded.append(ExcludedEvent(t, amt, "zero_amount"))
            continue
        if dynamics == "prop":
            merged[t] = amt if t not in merged else (1.0 - (1.0 - merged[t]) * (1.0 - amt))
        else:
            merged[t] = merged.get(t, 0.0) + amt
    active = [DividendEvent(t, merged[t]) for t in sorted(merged)]
    return active, excluded


def validate_no_double_counting(dividend_yield_q: float, active: Sequence[DividendEvent],
                                residual_yield: Optional[float] = None) -> None:
    """Enforce docs/oe50_spec.md §2 item 7: reject nonzero ``q`` with active cash dividends or ``residual_yield``."""
    if residual_yield is not None:
        raise ValueError("INVALID_ARGUMENT: residual_yield is out of scope for OE-50")
    if active and dividend_yield_q != 0.0:
        raise ValueError("INVALID_ARGUMENT: nonzero continuous yield q is forbidden with active discrete dividends")


def continuous_equivalent_yield(spot: float, expiry: float, rate: float, active: Sequence[DividendEvent]) -> float:
    """Continuous yield ``q_eq`` with the same PV: ``S * (1 - exp(-q_eq * T)) = sum D_k * exp(-r * t_k)``."""
    if not active or spot <= 0.0 or expiry <= 0.0:
        return 0.0
    pv = sum(ev.amount * math.exp(-rate * ev.time) for ev in active)
    if pv <= 0.0:
        return 0.0
    if pv >= spot:
        raise ValueError("PV of dividends >= spot; no finite continuous equivalent yield")
    return -math.log(1.0 - pv / spot) / expiry


def find_oe50_driver(explicit: Optional[str | os.PathLike] = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"OE-50 driver not found: {p}")
    env = os.environ.get("QTLAB_OE50_BIN")
    if env:
        p = Path(env)
        if p.is_file():
            return p
        raise FileNotFoundError(f"QTLAB_OE50_BIN missing: {p}")
    pricer_env = os.environ.get("QTLAB_PRICER_BIN")
    if pricer_env:
        pricer_dir = Path(pricer_env).resolve().parent
        for name in ("test_oe50_discrete_div.exe", "test_oe50_discrete_div"):
            cand = pricer_dir / name
            if cand.is_file():
                return cand
    root = Path(__file__).resolve().parents[2]
    for rel in ("build/oe50-verify/test_oe50_discrete_div.exe", "build/Release/test_oe50_discrete_div.exe",
                "build/test_oe50_discrete_div.exe", "build/test_oe50_discrete_div"):
        cand = root / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError("test_oe50_discrete_div executable not found; pass --driver-bin or set QTLAB_OE50_BIN")


def run_driver_batch(jobs: Sequence[Dict[str, Any]], driver_bin: Path) -> List[Dict[str, Any]]:
    """Run discrete-dividend jobs through ``test_oe50_discrete_div --batch`` (multi-threaded C++17)."""
    if not jobs:
        return []
    lines: List[str] = []
    for j in jobs:
        sched = j.get("schedule", [])
        toks = [
            str(j["id"]), str(j["type"]), f"{float(j['spot']):.17g}", f"{float(j['strike']):.17g}",
            f"{float(j['expiry']):.17g}", f"{float(j['sigma']):.17g}", f"{float(j['rate']):.17g}",
            f"{float(j.get('dividend', 0.0)):.17g}", "1" if j.get("with_vega", False) else "0",
            str(j.get("dynamics", "cash")), str(len(sched)),
        ]
        for ev in sched:
            t, d = (ev.time, ev.amount) if isinstance(ev, DividendEvent) else (float(ev[0]), float(ev[1]))
            toks.extend([f"{t:.17g}", f"{d:.17g}"])
        lines.append(" ".join(toks) + "\n")
    proc = subprocess.run([str(driver_bin), "--batch"], input="".join(lines).encode("utf-8"),
                          capture_output=True, timeout=3600, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"OE-50 driver exited {proc.returncode}: {proc.stderr.decode('utf-8', errors='replace')[:400]}")
    out_lines = [ln for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    if len(out_lines) != len(jobs):
        raise RuntimeError(f"OE-50 driver returned {len(out_lines)} lines for {len(jobs)} jobs")
    res = [json.loads(ln) for ln in out_lines]
    for j, r in zip(jobs, res):
        if r.get("id") != str(j["id"]):
            raise RuntimeError(f"OE-50 driver id mismatch: {r.get('id')!r} != {j['id']!r}")
        if r.get("status") == "error":
            raise RuntimeError(f"OE-50 driver error on {j['id']}: {r.get('error')}")
    return res


def build_synthetic_comparison_grid() -> List[Dict[str, Any]]:
    """Frozen §5 synthetic comparison grid (72 base contracts x 10 schedules = 720 cases)."""
    cases: List[Dict[str, Any]] = []
    idx = 0
    for typ in ("call", "put"):
        for k in (90.0, 100.0, 110.0):
            for t in (30.0 / 365.0, 0.25, 1.0):
                for r in (0.0, 0.05):
                    for sig in (0.20, 0.40):
                        schedules: List[Tuple[str, List[Tuple[float, float]]]] = [
                            ("empty", []),
                            ("1div_t0.10_D0.5", [(0.10 * t, 0.5)]),
                            ("1div_t0.10_D2.0", [(0.10 * t, 2.0)]),
                            ("1div_t0.50_D0.5", [(0.50 * t, 0.5)]),
                            ("1div_t0.50_D2.0", [(0.50 * t, 2.0)]),
                            ("1div_t0.95_D0.5", [(0.95 * t, 0.5)]),
                            ("1div_t0.95_D2.0", [(0.95 * t, 2.0)]),
                            ("2div_t0.3_0.8_D1.0", [(0.30 * t, 1.0), (0.80 * t, 1.0)]),
                            ("out_of_horizon", [(1.10 * t, 1.0)]),
                            ("zero_amount", [(0.50 * t, 0.0)]),
                        ]
                        for sname, sched in schedules:
                            cases.append({
                                "case_id": f"S{idx:04d}", "schedule_name": sname, "type": typ,
                                "spot": 100.0, "strike": k, "expiry": t, "rate": r, "sigma": sig,
                                "raw_schedule": sched,
                            })
                            idx += 1
    assert len(cases) == 720
    return cases


def run_synthetic_comparison(driver_bin: Path, cases: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Run the synthetic continuous-yield vs discrete-cash comparison and evaluate H-OE50-1."""
    if cases is None:
        cases = build_synthetic_comparison_grid()
    jobs: List[Dict[str, Any]] = []
    meta: List[Tuple[Dict[str, Any], List[DividendEvent], List[ExcludedEvent], float]] = []
    for c in cases:
        active, excl = normalize_schedule(c["raw_schedule"], c["expiry"])
        q_eq = continuous_equivalent_yield(c["spot"], c["expiry"], c["rate"], active)
        meta.append((c, active, excl, q_eq))
        jobs.append({
            "id": f"{c['case_id']}_disc", "type": c["type"], "spot": c["spot"], "strike": c["strike"],
            "expiry": c["expiry"], "sigma": c["sigma"], "rate": c["rate"], "dividend": 0.0,
            "with_vega": False, "dynamics": "cash", "schedule": c["raw_schedule"],
        })
        jobs.append({
            "id": f"{c['case_id']}_cont", "type": c["type"], "spot": c["spot"], "strike": c["strike"],
            "expiry": c["expiry"], "sigma": c["sigma"], "rate": c["rate"], "dividend": q_eq,
            "with_vega": False, "dynamics": "cash", "schedule": [],
        })

    outs = run_driver_batch(jobs, driver_bin)
    by_id = {o["id"]: o for o in outs}
    rows: List[Dict[str, Any]] = []
    for c, active, excl, q_eq in meta:
        rd = by_id[f"{c['case_id']}_disc"]
        rc = by_id[f"{c['case_id']}_cont"]
        ad, ac = float(rd["price"]["v_r"]), float(rc["price"]["v_r"])
        ed, ec = float(rd["euro"]["v_r"]), float(rc["euro"]["v_r"])
        bps = 1e4 / c["spot"]
        rows.append({
            "case_id": c["case_id"], "schedule_name": c["schedule_name"], "type": c["type"],
            "spot": c["spot"], "strike": c["strike"], "expiry": c["expiry"], "rate": c["rate"], "sigma": c["sigma"],
            "n_active": len(active), "n_excluded": len(excl), "q_eq": q_eq,
            "delegated_to_oe20": rd["delegated_to_oe20"],
            "disc_amer_v1": rd["price"]["v"][0], "disc_amer_v2": rd["price"]["v"][1], "disc_amer_v3": rd["price"]["v"][2],
            "disc_amer_vr": ad, "disc_amer_eref": rd["price"]["e_ref"], "disc_amer_order": rd["price"]["order"],
            "disc_status": rd["status"],
            "disc_euro_vr": ed, "cont_amer_vr": ac, "cont_amer_eref": rc["price"]["e_ref"],
            "cont_status": rc["status"], "cont_euro_vr": ec,
            "delta_amer_usd": ad - ac, "delta_amer_bps": (ad - ac) * bps,
            "delta_euro_usd": ed - ec, "delta_euro_bps": (ed - ec) * bps,
            "eep_disc": ad - ed, "eep_cont": ac - ec,
            "lcp_max_diff": float(rd["lcp_max_diff"]),
            "lcp_max_diff_over_scale": float(rd["lcp_max_diff"]) / max(c["spot"], c["strike"]),
            "lb_min_vs_intrinsic": float(rd["lb_min_vs_intrinsic"]),
            "lb_min_vs_european": float(rd["lb_min_vs_european"]),
            "m_matrix_ok": bool(rd["m_matrix_ok"]),
            "non_jump_bind": rd["non_jump_interior_binding_nodes"], "jump_bind": rd["jump_binding_nodes"],
        })

    # Pre-registered H-OE50-1: call, K=90, r=0.05, t1=0.95*T, D=2.0 -> disc_amer - cont_amer > 2 * e_ref
    h_rows = [r for r in rows if r["type"] == "call" and r["strike"] == 90.0 and r["rate"] == 0.05
              and r["schedule_name"] == "1div_t0.95_D2.0"]
    h_details = []
    all_supported = bool(h_rows)
    for r in h_rows:
        bound = 2.0 * max(float(r["disc_amer_eref"]), float(r["cont_amer_eref"]))
        passed = float(r["delta_amer_usd"]) > bound
        all_supported = all_supported and passed
        h_details.append({
            "case_id": r["case_id"], "T": r["expiry"], "sigma": r["sigma"], "q_eq": r["q_eq"],
            "disc_amer": r["disc_amer_vr"], "cont_amer": r["cont_amer_vr"],
            "diff_usd": r["delta_amer_usd"], "diff_bps": r["delta_amer_bps"],
            "two_eref": bound, "disc_status": r["disc_status"], "supported": passed,
        })

    # Verify R1/R2 equivalence on empty, out_of_horizon, zero_amount in the synthetic grid
    zero_sched_rows = [r for r in rows if r["schedule_name"] in ("empty", "out_of_horizon", "zero_amount")]
    max_r1_r2_diff = max((abs(r["delta_amer_usd"]) for r in zero_sched_rows), default=0.0)
    active_rows = [r for r in rows if r["n_active"] > 0]
    max_lcp_rel = max((float(r["lcp_max_diff_over_scale"]) for r in active_rows), default=0.0)
    min_lb_e = min((float(r["lb_min_vs_european"]) for r in active_rows), default=0.0)
    n_r7_pass = sum(1 for r in active_rows if float(r["lb_min_vs_european"]) >= -1e-10 * float(r["spot"])
                    and float(r["lb_min_vs_intrinsic"]) >= 0.0)
    n_m_ok = sum(1 for r in active_rows if r["m_matrix_ok"])

    return {
        "n_cases": len(rows),
        "n_active_cases": len(active_rows),
        "n_disc_stable": sum(1 for r in rows if r["disc_status"] == "stable"),
        "n_disc_unstable": sum(1 for r in rows if r["disc_status"] != "stable"),
        "n_cont_stable": sum(1 for r in rows if r["cont_status"] == "stable"),
        "max_r1_r2_diff": max_r1_r2_diff,
        "max_lcp_max_diff_over_scale": max_lcp_rel,
        "min_lb_min_vs_european": min_lb_e,
        "n_r7_pass_active": n_r7_pass,
        "n_m_matrix_ok_active": n_m_ok,
        "H-OE50-1": {"verdict": "SUPPORTED" if all_supported else "REFUTED", "cases": h_details},
        "rows": rows,
    }


# ----------------------------------------------------------------------------------------------------
# Retrospective sensitivity table (§8, explicitly NOT point-in-time)
# ----------------------------------------------------------------------------------------------------
def load_cached_dividends_and_splits(data_dir: Path, tickers: Sequence[str]) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Read-only load of cached cash dividends and splits matching M1B/M1C/M1D conventions."""
    out: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    m1c_ca_path = data_dir / cd.M1C_SUBDIR / "corporate_actions_2021_2026.json"
    m1d_ca_path = data_dir / dd.M1D_SUBDIR / "corporate_actions_m1d_2021_2026.json"
    m1c_ca = json.loads(m1c_ca_path.read_text(encoding="utf-8")) if m1c_ca_path.is_file() else None
    m1d_ca = json.loads(m1d_ca_path.read_text(encoding="utf-8")) if m1d_ca_path.is_file() else None

    for t in sorted(set(tickers)):
        if t == "SPY":
            spy_path = data_dir / "SPY_cash_dividends_2022_2026.json"
            divs = md.load_dividends_json(spy_path) if spy_path.is_file() else pd.DataFrame(columns=["ex_date", "amount"])
            splits = pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"])
            out[t] = (divs, splits)
            continue
        d_parts, s_parts = [], []
        for ca in (m1c_ca, m1d_ca):
            if ca is None:
                continue
            d_df, s_df = cd.parse_corporate_actions(ca, t)
            if not d_df.empty:
                d_parts.append(d_df)
            if not s_df.empty:
                s_parts.append(s_df)
        divs = (pd.concat(d_parts, ignore_index=True).drop_duplicates(subset=["ex_date", "amount"])
                .sort_values("ex_date").reset_index(drop=True)
                if d_parts else pd.DataFrame(columns=["ex_date", "amount"]))
        splits = (pd.concat(s_parts, ignore_index=True).drop_duplicates(subset=["ex_date", "ratio"])
                  .sort_values("ex_date").reset_index(drop=True)
                  if s_parts else pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"]))
        out[t] = (divs, splits)
    return out


def spot_basis_dividend_schedule(divs: pd.DataFrame, splits: pd.DataFrame, val_date: dt.date,
                                 expiry_date: dt.date) -> Tuple[List[DividendEvent], bool]:
    """Extract cached dividends with ``val_date < ex_date <= expiry_date`` expressed on ``val_date``'s split basis."""
    if divs.empty:
        return [], False
    sel = divs[(divs["ex_date"] > val_date) & (divs["ex_date"] <= expiry_date)]
    if sel.empty:
        return [], False
    events: List[DividendEvent] = []
    spanned_split = False
    for r in sel.itertuples(index=False):
        factor = 1.0
        if not splits.empty:
            for sp in splits.itertuples(index=False):
                if val_date < sp.ex_date <= r.ex_date:
                    factor *= float(sp.ratio)
                    spanned_split = True
        amt = float(r.amount) * factor
        t_k = ex_date_to_years(val_date, r.ex_date)
        events.append(DividendEvent(t_k, amt))
    return events, spanned_split


def run_retrospective_sensitivity(legs_df: pd.DataFrame, div_map: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]],
                                  driver_bin: Path) -> Dict[str, Any]:
    """Run §8 explicitly RETROSPECTIVE sensitivity table on M2A call legs with ``ex_dividend_in_window_flag==True``."""
    ex_calls = legs_df[(legs_df["option_type"] == "call") & (legs_df["ex_dividend_in_window_flag"] == True)].copy()  # noqa: E712
    ex_calls = ex_calls.sort_values(["ticker", "date", "expiry", "strike"], kind="mergesort").reset_index(drop=True)

    jobs: List[Dict[str, Any]] = []
    leg_meta: List[Tuple[Dict[str, Any], List[DividendEvent], bool]] = []
    for idx, row in ex_calls.iterrows():
        ticker = str(row["ticker"])
        val_date = dt.date.fromisoformat(str(row["date"])[:10])
        exp_date = dt.date.fromisoformat(str(row["expiry"])[:10])
        divs, splits = div_map.get(ticker, (pd.DataFrame(columns=["ex_date", "amount"]),
                                            pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"])))
        raw_evs, spanned_split = spot_basis_dividend_schedule(divs, splits, val_date, exp_date)
        active, _ = normalize_schedule(raw_evs, float(row["T_years"]))
        leg_meta.append((row.to_dict(), active, spanned_split))
        jobs.append({
            "id": f"LEG_{idx:04d}", "type": "call", "spot": float(row["spot"]), "strike": float(row["strike"]),
            "expiry": float(row["T_years"]), "sigma": float(row["vol_60d"]), "rate": float(row["rate_r"]),
            "dividend": 0.0, "with_vega": False, "dynamics": "cash", "schedule": active,
        })

    outs = run_driver_batch(jobs, driver_bin)
    rows: List[Dict[str, Any]] = []
    for (m, active, spanned_split), r in zip(leg_meta, outs):
        s = float(m["spot"])
        bps = 1e4 / s
        mid = float(m["mid"])
        ac = float(m["amer_60"])
        ec = float(m["euro_bsm_60"])
        ad = float(r["price"]["v_r"])
        ed = float(r["euro"]["v_r"])
        rows.append({
            "ticker": m["ticker"], "cohort": m["cohort"], "date": m["date"], "expiry": m["expiry"],
            "spot": s, "strike": float(m["strike"]), "T_years": float(m["T_years"]),
            "rate_r": float(m["rate_r"]), "div_yield_q_m2a": float(m["div_yield_q"]), "vol_60d": float(m["vol_60d"]),
            "n_cash_divs": len(active), "total_cash_div_usd": sum(e.amount for e in active),
            "spanned_split": spanned_split, "mid": mid,
            "amer_cont_m2a": ac, "amer_disc_oe50": ad, "diff_amer_usd": ad - ac, "diff_amer_bps": (ad - ac) * bps,
            "euro_cont_m2a": ec, "euro_disc_oe50": ed, "diff_euro_usd": ed - ec, "diff_euro_bps": (ed - ec) * bps,
            "dist_amer_cont_to_mid_bps": abs(ac - mid) * bps, "dist_amer_disc_to_mid_bps": abs(ad - mid) * bps,
            "dist_euro_cont_to_mid_bps": abs(ec - mid) * bps, "dist_euro_disc_to_mid_bps": abs(ed - mid) * bps,
            "oe50_e_ref": r["price"]["e_ref"], "oe50_status": r["status"],
            "retrospective": True, "exploratory": True,
        })

    df_out = pd.DataFrame(rows)

    def agg_group(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {"n_legs": 0, "n_tickers": 0}
        per_t = sub.groupby("ticker", sort=True)
        return {
            "n_legs": int(len(sub)),
            "n_tickers": int(sub["ticker"].nunique()),
            "n_stable": int((sub["oe50_status"] == "stable").sum()),
            "n_zero_cash_found": int((sub["n_cash_divs"] == 0).sum()),
            "n_spanned_split": int(sub["spanned_split"].sum()),
            "equal_stock_mean_diff_amer_bps": float(per_t["diff_amer_bps"].mean().mean()),
            "equal_stock_mean_diff_euro_bps": float(per_t["diff_euro_bps"].mean().mean()),
            "equal_stock_mean_dist_amer_cont_mid_bps": float(per_t["dist_amer_cont_to_mid_bps"].mean().mean()),
            "equal_stock_mean_dist_amer_disc_mid_bps": float(per_t["dist_amer_disc_to_mid_bps"].mean().mean()),
            "equal_stock_mean_dist_euro_cont_mid_bps": float(per_t["dist_euro_cont_to_mid_bps"].mean().mean()),
            "equal_stock_mean_dist_euro_disc_mid_bps": float(per_t["dist_euro_disc_to_mid_bps"].mean().mean()),
            "pooled_mean_diff_amer_bps": float(sub["diff_amer_bps"].mean()),
            "pooled_mean_diff_euro_bps": float(sub["diff_euro_bps"].mean()),
            "per_ticker": {
                t: {
                    "n_legs": int(len(g)),
                    "mean_diff_amer_bps": float(g["diff_amer_bps"].mean()),
                    "mean_diff_euro_bps": float(g["diff_euro_bps"].mean()),
                    "mean_dist_amer_cont_mid_bps": float(g["dist_amer_cont_to_mid_bps"].mean()),
                    "mean_dist_amer_disc_mid_bps": float(g["dist_amer_disc_to_mid_bps"].mean()),
                }
                for t, g in per_t
            },
        }

    comb_sub = df_out[df_out["ticker"] != "SPY"] if not df_out.empty else df_out
    spy_sub = df_out[df_out["ticker"] == "SPY"] if not df_out.empty else df_out
    return {
        "warning_header": RETROSPECTIVE_WARNING,
        "retrospective": True,
        "exploratory": True,
        "combined_15": agg_group(comb_sub),
        "SPY": agg_group(spy_sub),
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


def write_outputs(out_dir: Path, synth: Dict[str, Any], retro: Optional[Dict[str, Any]],
                  driver_bin: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if synth["rows"]:
        with (out_dir / "oe50_synthetic_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(synth["rows"][0].keys()))
            w.writeheader()
            w.writerows(synth["rows"])
    if retro and retro["rows"]:
        with (out_dir / "oe50_retrospective_exdiv_calls.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(retro["rows"][0].keys()))
            w.writeheader()
            w.writerows(retro["rows"])
    summary = _sanitize_json({
        "solver_version": SOLVER_VERSION,
        "driver_bin": str(driver_bin),
        "driver_bin_sha256": hashlib.sha256(driver_bin.read_bytes()).hexdigest(),
        "warning_header": RETROSPECTIVE_WARNING,
        "synthetic": {k: v for k, v in synth.items() if k != "rows"},
        "retrospective": ({k: v for k, v in retro.items() if k != "rows"} if retro else None),
    })
    (out_dir / "oe50_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    md_lines = [
        "# OE-50 Discrete Cash-Dividend Summary",
        "",
        f"> **WARNING:** {RETROSPECTIVE_WARNING}",
        "",
        f"- **Solver:** `{SOLVER_VERSION}` (`test_oe50_discrete_div` SHA-256 `{summary['driver_bin_sha256']}`)",
        f"- **Synthetic grid:** `{synth['n_cases']}` cases (`{synth['n_disc_stable']}` discrete stable, "
        f"`{synth['n_disc_unstable']}` unstable; `max |empty/dropped diff| = {synth['max_r1_r2_diff']:.3e}`)",
        f"- **H-OE50-1 verdict:** **`{synth['H-OE50-1']['verdict']}`**",
        "",
    ]
    if retro:
        c15, sp = retro["combined_15"], retro["SPY"]
        md_lines.extend([
            "## Retrospective Ex-Dividend Call Sensitivity (Descriptive Only, Exploratory, Not Point-in-Time)",
            "",
            f"- **`combined_15` (`{c15['n_legs']}` legs, `{c15['n_tickers']}` stocks):** "
            f"equal-stock mean `amer_disc - amer_cont = {c15['equal_stock_mean_diff_amer_bps']:+.2f} bps`, "
            f"`euro_disc - euro_cont = {c15['equal_stock_mean_diff_euro_bps']:+.2f} bps`; "
            f"mean `|amer - mid|` cont `{c15['equal_stock_mean_dist_amer_cont_mid_bps']:.2f}` vs disc `{c15['equal_stock_mean_dist_amer_disc_mid_bps']:.2f} bps`.",
            f"- **`SPY` (`{sp['n_legs']}` legs):** "
            f"mean `amer_disc - amer_cont = {sp['equal_stock_mean_diff_amer_bps']:+.2f} bps`, "
            f"`euro_disc - euro_cont = {sp['equal_stock_mean_diff_euro_bps']:+.2f} bps`; "
            f"mean `|amer - mid|` cont `{sp['equal_stock_mean_dist_amer_cont_mid_bps']:.2f}` vs disc `{sp['equal_stock_mean_dist_amer_disc_mid_bps']:.2f} bps`.",
        ])
    (out_dir / "oe50_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="OE-50 discrete cash-dividend synthetic + retrospective sensitivity")
    ap.add_argument("--driver-bin", default=None, help="Path to test_oe50_discrete_div executable")
    ap.add_argument("--m2a-csv", default=None, help="Read-only path to m2a_leg_results.csv for §8 retrospective table")
    ap.add_argument("--data-dir", default=None, help="Read-only path to cached data/raw directory")
    ap.add_argument("--output-dir", default="outputs/oe50", help="Output directory (git-ignored)")
    ap.add_argument("--skip-synthetic", action="store_true", help="Skip the 720-case synthetic grid")
    args = ap.parse_args(argv)

    driver_bin = find_oe50_driver(args.driver_bin)
    synth = ({"n_cases": 0, "n_disc_stable": 0, "n_disc_unstable": 0, "n_cont_stable": 0,
              "max_r1_r2_diff": 0.0, "H-OE50-1": {"verdict": "SKIPPED", "cases": []}, "rows": []}
             if args.skip_synthetic else run_synthetic_comparison(driver_bin))
    retro = None
    if args.m2a_csv and args.data_dir:
        legs_df = pd.read_csv(args.m2a_csv)
        tickers = sorted(legs_df.loc[(legs_df["option_type"] == "call") & (legs_df["ex_dividend_in_window_flag"] == True), "ticker"].unique())  # noqa: E712
        div_map = load_cached_dividends_and_splits(Path(args.data_dir), tickers)
        retro = run_retrospective_sensitivity(legs_df, div_map, driver_bin)

    write_outputs(Path(args.output_dir), synth, retro, driver_bin)
    print(json.dumps({
        "synthetic_cases": synth["n_cases"],
        "H-OE50-1": synth["H-OE50-1"]["verdict"],
        "retro_combined_15_legs": retro["combined_15"]["n_legs"] if retro else 0,
        "retro_spy_legs": retro["SPY"]["n_legs"] if retro else 0,
        "output_dir": args.output_dir,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
