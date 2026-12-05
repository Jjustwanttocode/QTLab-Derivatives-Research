"""SPY historical-volatility forecasting study (20-day vs 60-day trailing vs subsequent 20-day realised).

Conventions (docs/m1_spec.md section 3.2):
  * sessions strictly ascending t_0 < ... < t_{M-1}; adjusted closes C > 0
  * r_i = ln(C_i / C_{i-1}), i = 1..M-1  (stored aligned: ``returns[0]`` is NaN, ``returns[i]`` = r_i)
  * forecast date t_k = last session of each calendar month 2022-01 .. 2025-12 (formed after close)
  * trailing sigma_W(t_k): sample std (ddof=1) of r_{k-W+1..k} times sqrt(252)   (needs k >= W)
  * forward sigma_real(t_k): sample std (ddof=1) of r_{k+1..k+20} times sqrt(252) (needs k+20 <= M-1)
  * paired eligibility: sigma_20, sigma_60 and sigma_real all defined (k >= 60 and k+20 <= M-1)
  * MAE_W = mean over eligible dates of 100*|sigma_W - sigma_real| (annualised vol percentage points)

The trailing estimators only ever receive the slice ``returns[k-W+1 : k+1]`` so no later price can
influence them (verified bitwise by the chronological non-leakage regression test).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from .alpaca_client import MarketData, load_live_spy, load_offline_fixture
from .nyse_calendar import expected_sessions, last_expected_session_of_month

ANNUALISATION_DAYS = 252
WINDOWS = (20, 60)
FORWARD_HORIZON = 20
FIRST_MONTH = (2022, 1)
LAST_MONTH = (2025, 12)
SUBPERIOD_YEARS = (2022, 2023, 2024, 2025)
SQRT_ANNUAL = math.sqrt(ANNUALISATION_DAYS)

CSV_COLUMNS = [
    "forecast_date", "sigma_hat_20d", "sigma_hat_60d", "sigma_real_20d",
    "abs_err_20d_pct_pts", "abs_err_60d_pct_pts", "eligible", "exclusion_reason", "source",
]


# --------------------------------------------------------------------------------------
# Core numerics
# --------------------------------------------------------------------------------------
def validate_series(dates: Sequence[dt.date], closes: Sequence[float]) -> None:
    """Raise ``ValueError`` unless dates are strictly ascending/unique and closes finite and > 0."""
    if len(dates) != len(closes):
        raise ValueError("dates and closes must have equal length")
    for a, b in zip(dates, dates[1:]):
        if not a < b:
            raise ValueError(f"session dates must be strictly ascending/unique; found {a} then {b}")
    for d, c in zip(dates, closes):
        if not (isinstance(c, (int, float)) or hasattr(c, "__float__")) or not math.isfinite(float(c)) or float(c) <= 0:
            raise ValueError(f"non-positive or non-finite close {c!r} on {d}")


def log_returns(closes: Sequence[float]) -> List[float]:
    """Aligned log returns: ``out[0] = nan``; ``out[i] = ln(C_i / C_{i-1})`` for ``i >= 1``.

    Uses ``math.log`` per element so each return depends only on its own two closes.
    """
    out = [float("nan")]
    for prev, cur in zip(closes, closes[1:]):
        out.append(math.log(float(cur) / float(prev)))
    return out


def sample_std(values: Sequence[float]) -> float:
    """Sample standard deviation (ddof=1) with compensated summation (deterministic, position-independent)."""
    n = len(values)
    if n < 2:
        raise ValueError("sample_std needs at least 2 observations")
    mean = math.fsum(values) / n
    return math.sqrt(math.fsum((x - mean) ** 2 for x in values) / (n - 1))


def annualised_vol(values: Sequence[float]) -> float:
    """``sample_std(values, ddof=1) * sqrt(252)`` (decimal, e.g. 0.18 = 18%)."""
    return sample_std(values) * SQRT_ANNUAL


def trailing_vol(returns: Sequence[float], k: int, window: int) -> Optional[float]:
    """sigma_W(t_k) from exactly ``r_{k-W+1..k}``; ``None`` if ``k < W``."""
    if k - window + 1 < 1 or k >= len(returns):
        return None
    return annualised_vol(returns[k - window + 1: k + 1])


def forward_vol(returns: Sequence[float], k: int, horizon: int = FORWARD_HORIZON) -> Optional[float]:
    """sigma_real(t_k) from exactly ``r_{k+1..k+horizon}``; ``None`` if not enough later returns."""
    if k < 0 or k + horizon > len(returns) - 1:
        return None
    return annualised_vol(returns[k + 1: k + horizon + 1])


def mae_pct_points(estimates: Sequence[float], realised: Sequence[float]) -> float:
    """Mean absolute error in annualised-volatility percentage points: mean(100*|est - real|)."""
    if len(estimates) != len(realised) or not estimates:
        raise ValueError("estimates/realised must be equal-length and non-empty")
    return math.fsum(100.0 * abs(e - r) for e, r in zip(estimates, realised)) / len(estimates)


def month_end_indices(dates: Sequence[dt.date], first=FIRST_MONTH, last=LAST_MONTH) -> List[Dict[str, Any]]:
    """Index of the last available session in each month ``first..last`` (``index=None`` if no session)."""
    last_idx: Dict[tuple, int] = {}
    for i, d in enumerate(dates):
        last_idx[(d.year, d.month)] = i
    out: List[Dict[str, Any]] = []
    y, m = first
    while (y, m) <= last:
        out.append({"year": y, "month": m, "index": last_idx.get((y, m))})
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


# --------------------------------------------------------------------------------------
# Study
# --------------------------------------------------------------------------------------
@dataclass
class StudyResult:
    table: pd.DataFrame
    summary: Dict[str, Any]
    output_dir: Optional[Path] = None


def _interpretation(summary: Dict[str, Any]) -> str:
    n = summary["N_eligible"]
    if n == 0:
        return "No eligible forecast dates: no conclusion can be drawn."
    m20, m60 = summary["MAE_20d_pct_pts"], summary["MAE_60d_pct_pts"]
    diff = m20 - m60
    lower = "20-day" if diff < 0 else "60-day"
    p = summary["paired_difference"]
    t = p["t_stat"]
    years = summary["annual_subperiods"]
    year_winners = {
        y: ("20d" if v["MAE_20d_pct_pts"] < v["MAE_60d_pct_pts"] else "60d")
        for y, v in years.items() if v["N_eligible"] > 0
    }
    consistent = len(set(year_winners.values())) == 1
    stat_clause = (
        f"The paired monthly difference (mean {p['mean_diff_pct_pts']:+.3f} pts, SE {p['std_error_pct_pts']:.3f}, "
        f"t={t:+.2f}, 20d better in {p['n_20d_better']}/{n} months) "
        if t is not None else "The paired difference could not be tested. "
    )
    small = t is None or abs(t) < 2.0
    verdict = (
        "is not distinguishable from zero at conventional levels, so the data do not establish that either "
        "window is the better forecaster"
        if small else
        "is large relative to its naive standard error, but monthly observations are few and serially "
        "dependent, so this is suggestive rather than conclusive"
    )
    return (
        f"Over N={n} paired month-end forecasts the {lower} trailing estimator has the lower MAE "
        f"(MAE_20d={m20:.3f}, MAE_60d={m60:.3f}, difference 20d-60d={diff:+.3f} vol points). "
        f"{stat_clause}{verdict}. "
        f"Annual winners {year_winners}: "
        f"{'the ranking is the same in every year' if consistent else 'the ranking flips across years, i.e. it is regime dependent'}. "
        "Caveats: N<=48 monthly points, dominated by a few volatility spikes; overlapping/serially correlated "
        "windows make the naive t-statistic optimistic; a single instrument and period; no intraday or implied-vol information."
    )


def compute_study(
    dates: Sequence[dt.date],
    closes: Sequence[float],
    provenance: Optional[Dict[str, Any]] = None,
    enforce_calendar: bool = True,
) -> StudyResult:
    """Run the full month-end study on an ascending close series (no file I/O).

    With ``enforce_calendar=True`` (default) a forecast date is *ineligible* when the archive is missing an
    expected NYSE session that matters: (a) the forecast date is not the last expected session of its month
    (``missing_month_end_session``), (b) the 60-return trailing window ``dates[k-60..k]`` has a gap vs the NYSE
    calendar (``missing_expected_trailing_session``; this also covers the 20-return window), or (c) the
    20-return forward window ``dates[k..k+20]`` has a gap (``missing_expected_forward_session``).  A missing
    session would otherwise silently turn a multi-day return into a single "daily" return.  Pass
    ``enforce_calendar=False`` only for intentionally non-NYSE synthetic calendars.
    """
    validate_series(dates, closes)
    dates = list(dates)
    closes = [float(c) for c in closes]
    returns = log_returns(closes)
    m_total = len(closes)
    source = (provenance or {}).get("source", "unspecified")

    rows: List[Dict[str, Any]] = []
    exclusions: List[Dict[str, str]] = []
    for item in month_end_indices(dates):
        label = f"{item['year']}-{item['month']:02d}"
        k = item["index"]
        if k is None:
            rows.append({"forecast_date": label + "-??", "sigma_hat_20d": None, "sigma_hat_60d": None,
                         "sigma_real_20d": None, "abs_err_20d_pct_pts": None, "abs_err_60d_pct_pts": None,
                         "eligible": False, "exclusion_reason": f"no_session_in_month_{label}", "source": source})
            exclusions.append({"forecast_date": label, "reason": f"no_session_in_month_{label}"})
            continue
        s20, s60, sreal = trailing_vol(returns, k, 20), trailing_vol(returns, k, 60), forward_vol(returns, k)
        reasons = []
        if s20 is None or s60 is None:
            reasons.append(f"insufficient_trailing_returns(k={k}<60)")
        if sreal is None:
            reasons.append(f"insufficient_forward_returns(k+20={k + FORWARD_HORIZON}>M-1={m_total - 1})")
        if enforce_calendar:
            expected_me = last_expected_session_of_month(item["year"], item["month"])
            if dates[k] != expected_me:
                reasons.append(f"missing_month_end_session(expected={expected_me.isoformat()},"
                               f"observed_last={dates[k].isoformat()})")
            if k >= 60:
                exp = expected_sessions(dates[k - 60], dates[k])
                if dates[k - 60: k + 1] != exp:
                    gap = sorted(set(exp) - set(dates[k - 60: k + 1]))
                    reasons.append("missing_expected_trailing_session(" + ",".join(d.isoformat() for d in gap) + ")")
            if k + FORWARD_HORIZON <= m_total - 1:
                exp = expected_sessions(dates[k], dates[k + FORWARD_HORIZON])
                if dates[k: k + FORWARD_HORIZON + 1] != exp:
                    gap = sorted(set(exp) - set(dates[k: k + FORWARD_HORIZON + 1]))
                    reasons.append("missing_expected_forward_session(" + ",".join(d.isoformat() for d in gap) + ")")
        eligible = not reasons
        rows.append({
            "forecast_date": dates[k].isoformat(),
            "sigma_hat_20d": s20, "sigma_hat_60d": s60, "sigma_real_20d": sreal,
            "abs_err_20d_pct_pts": 100.0 * abs(s20 - sreal) if eligible else None,
            "abs_err_60d_pct_pts": 100.0 * abs(s60 - sreal) if eligible else None,
            "eligible": eligible, "exclusion_reason": ";".join(reasons), "source": source,
        })
        if not eligible:
            exclusions.append({"forecast_date": dates[k].isoformat(), "reason": ";".join(reasons)})

    table = pd.DataFrame(rows, columns=CSV_COLUMNS)
    elig = table[table["eligible"]]
    n = len(elig)

    def block(sub: pd.DataFrame) -> Dict[str, Any]:
        if len(sub) == 0:
            return {"N_eligible": 0, "MAE_20d_pct_pts": None, "MAE_60d_pct_pts": None, "MAE_diff_20d_minus_60d": None}
        m20 = mae_pct_points(list(sub["sigma_hat_20d"]), list(sub["sigma_real_20d"]))
        m60 = mae_pct_points(list(sub["sigma_hat_60d"]), list(sub["sigma_real_20d"]))
        return {"N_eligible": len(sub), "MAE_20d_pct_pts": m20, "MAE_60d_pct_pts": m60,
                "MAE_diff_20d_minus_60d": m20 - m60}

    overall = block(elig)
    years = pd.to_datetime(elig["forecast_date"]).dt.year
    annual = {str(y): block(elig[years == y]) for y in SUBPERIOD_YEARS}

    diffs = [a - b for a, b in zip(elig["abs_err_20d_pct_pts"], elig["abs_err_60d_pct_pts"])]
    if n >= 2:
        mean_d = math.fsum(diffs) / n
        sd = sample_std(diffs)
        se = sd / math.sqrt(n)
        t_stat = mean_d / se if se > 0 else None
    else:
        mean_d, se, t_stat = (diffs[0] if diffs else None), None, None
    paired = {
        "definition": "d_k = abs_err_20d - abs_err_60d (vol points); negative favours the 20-day window",
        "mean_diff_pct_pts": mean_d, "std_error_pct_pts": se, "t_stat": t_stat,
        "n_20d_better": int(sum(1 for d in diffs if d < 0)), "n_60d_better": int(sum(1 for d in diffs if d > 0)),
        "caveat": "naive paired t on monthly points; serial dependence and N<=48 make it indicative only",
    }

    last = elig.iloc[-1] if n else None
    summary: Dict[str, Any] = {
        "provenance": provenance or {},
        "study_config": {
            "annualisation_days": ANNUALISATION_DAYS, "windows": list(WINDOWS), "forward_horizon": FORWARD_HORIZON,
            "ddof": 1, "forecast_dates": "last available session of each month 2022-01..2025-12",
            "n_forecast_months": len(rows), "return": "ln(C_i/C_{i-1})",
            "enforce_calendar": enforce_calendar,
        },
        "N_sessions": m_total, "N_forecast_months": len(rows), "N_eligible": n,
        "exclusions": exclusions,
        "MAE_20d_pct_pts": overall["MAE_20d_pct_pts"], "MAE_60d_pct_pts": overall["MAE_60d_pct_pts"],
        "MAE_diff_20d_minus_60d": overall["MAE_diff_20d_minus_60d"],
        "annual_subperiods": annual, "paired_difference": paired,
        "last_eligible_forecast": (
            {"forecast_date": last["forecast_date"], "sigma_hat_20d": float(last["sigma_hat_20d"]),
             "sigma_hat_60d": float(last["sigma_hat_60d"]), "sigma_real_20d": float(last["sigma_real_20d"])}
            if last is not None else None
        ),
    }
    summary["interpretation"] = _interpretation(summary)
    return StudyResult(table=table, summary=summary)


# --------------------------------------------------------------------------------------
# Output writers
# --------------------------------------------------------------------------------------
def write_chart(table: pd.DataFrame, path: Path, provenance: Dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    elig = table[table["eligible"]]
    x = pd.to_datetime(elig["forecast_date"])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(x, 100 * elig["sigma_hat_20d"], marker="o", ms=3, lw=1.2, label="Trailing 20d vol (at forecast date)")
    ax.plot(x, 100 * elig["sigma_hat_60d"], marker="s", ms=3, lw=1.2, label="Trailing 60d vol (at forecast date)")
    ax.plot(x, 100 * elig["sigma_real_20d"], marker="^", ms=3, lw=1.6, color="black",
            label="Subsequent 20d realised vol (target)")
    src = provenance.get("source", "?")
    feed = provenance.get("feed", "?")
    tag = "OFFLINE FIXTURE (synthetic, not Alpaca data)" if src == "offline_fixture" else f"Alpaca SPY, feed={feed}, adjustment=all"
    ax.set_title(f"SPY month-end annualised volatility, 2022-2025  [{tag}]")
    ax.set_xlabel("Forecast date (last session of month)")
    ax.set_ylabel("Annualised volatility (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_outputs(result: StudyResult, output_dir: Path | str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.table.to_csv(out / "spy_vol_forecasts.csv", index=False)
    (out / "summary_metrics.json").write_text(
        json.dumps(result.summary, indent=2, default=str), encoding="utf-8")
    write_chart(result.table, out / "spy_vol_comparison.png", result.summary["provenance"])
    result.output_dir = out
    return out


def load_market_data(
    offline_fixture: bool = False,
    env_file: Optional[str] = None,
    data_dir: str | Path = "data/raw",
    use_cache: bool = False,
) -> MarketData:
    if offline_fixture:
        return load_offline_fixture()
    return load_live_spy(env_file=env_file, data_dir=data_dir, use_cache=use_cache)


def run_study(market: MarketData, output_dir: Optional[Path | str] = None) -> StudyResult:
    df = market.bars
    result = compute_study(list(df["session_date"]), list(df["close"]), market.provenance)
    if output_dir is not None:
        write_outputs(result, output_dir)
    return result


def default_output_dir(offline: bool) -> Path:
    return Path("outputs/m1_offline") if offline else Path("outputs/m1")


def print_summary(summary: Dict[str, Any], out: Any = None) -> None:
    out = out or sys.stdout
    p = summary["provenance"]
    print(f"Data source: {p.get('source')} | feed={p.get('feed')} | adjustment={p.get('adjustment')}", file=out)
    print(f"  sessions={p.get('session_count')} min={p.get('min_date')} max={p.get('max_date')} "
          f"missing_expected={p.get('n_missing_expected_sessions')} fetched_at_utc={p.get('fetched_at_utc')}", file=out)
    print(f"N_eligible={summary['N_eligible']}/{summary['N_forecast_months']}  "
          f"MAE_20d={summary['MAE_20d_pct_pts']:.4f} pts  MAE_60d={summary['MAE_60d_pct_pts']:.4f} pts  "
          f"diff(20d-60d)={summary['MAE_diff_20d_minus_60d']:+.4f}", file=out)
    for y, v in summary["annual_subperiods"].items():
        if v["N_eligible"]:
            print(f"  {y}: N={v['N_eligible']:2d}  MAE_20d={v['MAE_20d_pct_pts']:.3f}  MAE_60d={v['MAE_60d_pct_pts']:.3f}", file=out)
    print(f"Interpretation: {summary['interpretation']}", file=out)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SPY 20d vs 60d historical volatility forecasting study (M1).")
    ap.add_argument("--env-file", help="path to .env with ALPACA_API_KEY / ALPACA_API_SECRET (never printed)")
    ap.add_argument("--offline-fixture", action="store_true", help="use the synthetic offline fixture (no network)")
    ap.add_argument("--use-cache", action="store_true", help="reuse bars cached under data/raw instead of refetching")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--output-dir", help="default: outputs/m1 (live) or outputs/m1_offline (fixture)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    market = load_market_data(args.offline_fixture, args.env_file, args.data_dir, args.use_cache)
    out_dir = Path(args.output_dir) if args.output_dir else default_output_dir(args.offline_fixture)
    result = run_study(market, out_dir)
    print_summary(result.summary)
    print(f"Outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
