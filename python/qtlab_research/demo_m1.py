"""Integrated M1 demo: SPY volatility study -> ``bsm_pricer_cli`` scenario pricing.

    python -m qtlab_research.demo_m1 [--env-file PATH] [--offline-fixture] [--pricer-bin PATH]

Prices a hypothetical ATM 30-day European call (S=K=100, T=30/365, r=0.04, q=0) at the last eligible
forecast date using the trailing 60d and 20d volatility estimates.  All such values are *Theoretical
Scenario Values* (historical-vol inputs, not market quotes / implied vols).  Anything that uses the
subsequent realised vol is printed in a separate *Retrospective Evaluation* section.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .pricer_bridge import PricerBridge, PricerError
from .volatility_study import (
    StudyResult, default_output_dir, load_market_data, print_summary, run_study,
)

SCENARIO = {"type": "call", "spot": 100.0, "strike": 100.0, "expiry": 30.0 / 365.0, "rate": 0.04, "dividend": 0.0}


def _price(bridge: PricerBridge, vol: float) -> Dict[str, Any]:
    return bridge.price(SCENARIO["type"], SCENARIO["spot"], SCENARIO["strike"], SCENARIO["expiry"],
                        SCENARIO["rate"], SCENARIO["dividend"], vol)


def d1_d2(vol: float) -> tuple[float, float]:
    s, k, t, r, q = (SCENARIO[x] for x in ("spot", "strike", "expiry", "rate", "dividend"))
    d1 = (math.log(s / k) + (r - q + 0.5 * vol * vol) * t) / (vol * math.sqrt(t))
    return d1, d1 - vol * math.sqrt(t)


def compute_scenario(summary: Dict[str, Any], bridge: PricerBridge) -> Dict[str, Any]:
    """Price the scenario via the CLI for sigma_60, sigma_20 and (retrospectively) sigma_real."""
    last = summary.get("last_eligible_forecast")
    if not last:
        raise ValueError("no eligible forecast date available for the scenario demo")
    s20, s60, sreal = last["sigma_hat_20d"], last["sigma_hat_60d"], last["sigma_real_20d"]
    res60, res20, resreal = _price(bridge, s60), _price(bridge, s20), _price(bridge, sreal)

    # Exact repricing vs first-order Vega vs second-order Vomma term (spec 4.3).
    delta_sigma = s20 - s60
    delta_sigma_pct = 100.0 * delta_sigma
    exact = res20["price"] - res60["price"]
    vega_term = res60["vega"] * delta_sigma_pct
    residual = exact - vega_term
    d1, d2 = d1_d2(s60)
    vega_raw = 100.0 * res60["vega"]
    vomma = vega_raw * d1 * d2 / s60
    second_order = 0.5 * vomma * delta_sigma ** 2
    return {
        "forecast_date": last["forecast_date"],
        "contract": dict(SCENARIO),
        "theoretical_scenario_values": {
            "sigma_60d": {"vol_pct": 100 * s60, **{k: res60[k] for k in ("price", "delta", "gamma", "vega")}},
            "sigma_20d": {"vol_pct": 100 * s20, **{k: res20[k] for k in ("price", "delta", "gamma", "vega")}},
        },
        "vega_vs_exact": {
            "base_vol": "sigma_60d", "delta_sigma_pct_points": delta_sigma_pct,
            "delta_C_exact": exact, "delta_C_vega_first_order": vega_term,
            "residual_exact_minus_vega": residual, "vomma": vomma, "d1": d1, "d2": d2,
            "second_order_half_vomma_dsigma2": second_order,
            "third_order_and_higher_remainder": residual - second_order,
            "abs_gap_exact_vs_vega": abs(residual),
            "rel_gap_exact_vs_vega": abs(residual) / abs(exact) if exact != 0 else None,
        },
        "retrospective_evaluation": {
            "note": "uses sigma_real_20d (the 20 returns AFTER the forecast date): not knowable on the forecast date",
            "sigma_real_20d_pct": 100 * sreal,
            "call_price_at_sigma_real": resreal["price"],
            "vol_error_20d_pct_pts": 100 * (s20 - sreal), "vol_error_60d_pct_pts": 100 * (s60 - sreal),
            "price_error_20d": res20["price"] - resreal["price"],
            "price_error_60d": res60["price"] - resreal["price"],
        },
    }


def _fmt(v: Optional[float], spec: str) -> str:
    return "null" if v is None else format(v, spec)


def print_scenario(sc: Dict[str, Any], out: Any = None) -> None:
    out = out or sys.stdout
    c = sc["contract"]
    print("", file=out)
    print("=== Theoretical Scenario Values ===", file=out)
    print("Hypothetical European call priced by bsm_pricer_cli with HISTORICAL volatility inputs "
          "(not market quotes, not implied vol).", file=out)
    print(f"Contract: {c['type']} S={c['spot']:g} K={c['strike']:g} T=30/365={c['expiry']:.10f} "
          f"r={c['rate']:g} q={c['dividend']:g}", file=out)
    hdr = f"{'forecast_date':<14}{'estimator':<10}{'vol_pct':>9}{'call_price':>13}{'delta':>11}{'gamma':>11}{'vega(/0.01 vol)':>17}"
    print(hdr, file=out)
    for name, label in (("sigma_60d", "60d"), ("sigma_20d", "20d")):
        v = sc["theoretical_scenario_values"][name]
        print(f"{sc['forecast_date']:<14}{label:<10}{v['vol_pct']:>9.4f}{v['price']:>13.6f}"
              f"{_fmt(v['delta'], '.6f'):>11}{_fmt(v['gamma'], '.6f'):>11}{_fmt(v['vega'], '.6f'):>17}", file=out)
    g = sc["vega_vs_exact"]
    print("", file=out)
    print("Exact repricing vs first-order Vega (base = sigma_60d):", file=out)
    print(f"  Delta sigma            = {g['delta_sigma_pct_points']:+.4f} vol points", file=out)
    print(f"  Delta C exact          = C(sigma_20d) - C(sigma_60d)            = {g['delta_C_exact']:+.8f}", file=out)
    print(f"  Delta C vega           = Vega_1pt(sigma_60d) * 100*(s20 - s60)  = {g['delta_C_vega_first_order']:+.8f}", file=out)
    print(f"  Residual (exact-vega)  = {g['residual_exact_minus_vega']:+.3e}   "
          f"(0.5*Vomma*dsigma^2 = {g['second_order_half_vomma_dsigma2']:+.3e}; "
          f"higher-order remainder = {g['third_order_and_higher_remainder']:+.3e})", file=out)
    rel = g["rel_gap_exact_vs_vega"]
    print(f"  |Residual| / |Delta C| = {_fmt(rel, '.4%')}", file=out)
    print(f"  Vomma explanation: Vomma = Vega_raw*d1*d2/sigma = {g['vomma']:.6f} with d1={g['d1']:.6f}, d2={g['d2']:.6f}. "
          "For this short-dated ATM call d1*d2 = (r^2 - sigma^4/4)*T/sigma^2 is near zero (positive for "
          "sigma < sqrt(2r) = 28.28%, negative above), so C(sigma) is almost linear in sigma and the Vega "
          "approximation is close; the small residual is the convexity term 0.5*Vomma*dsigma^2 plus higher orders.", file=out)
    r = sc["retrospective_evaluation"]
    print("", file=out)
    print("=== Retrospective Evaluation (post-hoc; NOT available on the forecast date) ===", file=out)
    print(f"  sigma_real_20d (next 20 sessions) = {r['sigma_real_20d_pct']:.4f}%   "
          f"call price at sigma_real = {r['call_price_at_sigma_real']:.6f}", file=out)
    print(f"  vol error (estimate - realised): 20d {r['vol_error_20d_pct_pts']:+.4f} pts, 60d {r['vol_error_60d_pct_pts']:+.4f} pts", file=out)
    print(f"  price error vs C(sigma_real):    20d {r['price_error_20d']:+.6f}, 60d {r['price_error_60d']:+.6f}", file=out)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M1 integrated demo: SPY vol study + bsm_pricer_cli scenario.")
    ap.add_argument("--env-file", help="path to .env with Alpaca credentials (never printed)")
    ap.add_argument("--offline-fixture", action="store_true", help="use synthetic offline fixture (no network)")
    ap.add_argument("--use-cache", action="store_true", help="reuse bars cached under data/raw")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--output-dir")
    ap.add_argument("--pricer-bin", help="path to bsm_pricer_cli (default: QTLAB_PRICER_BIN or build/...)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bridge = PricerBridge(args.pricer_bin)  # fail fast before any network access
        market = load_market_data(args.offline_fixture, args.env_file, args.data_dir, args.use_cache)
        out_dir = Path(args.output_dir) if args.output_dir else default_output_dir(args.offline_fixture)
        result: StudyResult = run_study(market, out_dir)
        print_summary(result.summary)
        scenario = compute_scenario(result.summary, bridge)
    except PricerError as exc:
        print(f"ERROR (pricer): {exc}", file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001 - CLI boundary; never print credentials
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if market.provenance.get("source") == "offline_fixture":
        print("\n*** SOURCE = offline_fixture: SYNTHETIC data, not Alpaca SPY. ***")
    print_scenario(scenario)
    scenario["pricer_binary"] = str(bridge.binary)
    scenario["data_source"] = market.provenance.get("source")
    (out_dir / "demo_m1_results.json").write_text(json.dumps(scenario, indent=2), encoding="utf-8")
    print(f"\nOutputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
