"""Unit + regression tests for the SPY volatility study (docs/m1_spec.md section 3)."""

from __future__ import annotations

import datetime as dt
import json
import math
import struct

import numpy as np
import pandas as pd
import pytest

from helpers import synthetic_series
from qtlab_research import volatility_study as vs


def bits(x: float) -> bytes:
    return struct.pack(">d", x)


# ---------------------------------------------------------------- returns / estimators
def test_log_returns_alignment_and_values():
    r = vs.log_returns([100.0, 110.0, 121.0, 100.0])
    assert math.isnan(r[0]) and len(r) == 4
    assert r[1] == pytest.approx(math.log(1.1), abs=1e-15)
    assert r[2] == pytest.approx(math.log(1.1), abs=1e-15)
    assert r[3] == pytest.approx(math.log(100 / 121), abs=1e-15)


def test_sample_std_is_ddof1_and_annualised_by_sqrt252():
    x = [0.01, -0.02, 0.015, 0.0, 0.007, -0.011]
    assert vs.sample_std(x) == pytest.approx(float(np.std(x, ddof=1)), rel=1e-14)
    assert vs.sample_std(x) != pytest.approx(float(np.std(x, ddof=0)), rel=1e-6)
    assert vs.annualised_vol(x) == pytest.approx(float(np.std(x, ddof=1)) * math.sqrt(252), rel=1e-14)
    with pytest.raises(ValueError):
        vs.sample_std([0.01])


def test_trailing_window_uses_exactly_last_W_returns_up_to_tk():
    _, closes = synthetic_series(300)
    r = vs.log_returns(closes)
    k = 150
    for w in (20, 60):
        expect = float(np.std(r[k - w + 1: k + 1], ddof=1)) * math.sqrt(252)
        assert vs.trailing_vol(r, k, w) == pytest.approx(expect, rel=1e-13)
        # one-day-shifted windows must differ (guards against off-by-one)
        assert vs.trailing_vol(r, k, w) != pytest.approx(
            float(np.std(r[k - w: k], ddof=1)) * math.sqrt(252), rel=1e-9)
    assert vs.trailing_vol(r, 19, 20) is None  # needs r_0.. which does not exist
    assert vs.trailing_vol(r, 20, 20) is not None
    assert vs.trailing_vol(r, 59, 60) is None and vs.trailing_vol(r, 60, 60) is not None


def test_forward_window_starts_at_r_k_plus_1_from_close_k():
    sessions, closes = synthetic_series(300)
    k = 120
    base = vs.forward_vol(vs.log_returns(closes), k)
    expect = float(np.std(vs.log_returns(closes)[k + 1: k + 21], ddof=1)) * math.sqrt(252)
    assert base == pytest.approx(expect, rel=1e-13)
    # r_{k+1} = ln(C_{k+1}/C_k): perturbing C_{k+1} (only) must change the forward vol; C_k must too
    bumped = list(closes)
    bumped[k + 1] *= 1.05
    assert vs.forward_vol(vs.log_returns(bumped), k) != base
    # C_{k+21} is NOT part of r_{k+1..k+20}? r_{k+21}=ln(C_{k+21}/C_{k+20}) -> excluded
    bumped = list(closes)
    bumped[k + 21] *= 1.05
    bumped_r = vs.log_returns(bumped)
    assert vs.forward_vol(bumped_r, k) == base  # exact: r_{k+21} not in the window, only C_{k+21}
    assert vs.forward_vol(vs.log_returns(closes), len(closes) - 20) is None
    assert vs.forward_vol(vs.log_returns(closes), len(closes) - 21) is not None


def test_mae_in_percentage_points():
    assert vs.mae_pct_points([0.20, 0.30], [0.25, 0.20]) == pytest.approx(7.5, abs=1e-12)
    with pytest.raises(ValueError):
        vs.mae_pct_points([], [])


def test_validate_series_rejects_bad_input():
    d = [dt.date(2022, 1, 3), dt.date(2022, 1, 4)]
    with pytest.raises(ValueError):
        vs.validate_series(d[::-1], [1.0, 2.0])
    with pytest.raises(ValueError):
        vs.validate_series([d[0], d[0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        vs.validate_series(d, [1.0, 0.0])
    with pytest.raises(ValueError):
        vs.validate_series(d, [1.0, float("nan")])


# ---------------------------------------------------------------- study on fixture
def test_fixture_study_shape_and_paired_eligibility(fixture_series):
    res = vs.compute_study(*fixture_series, provenance={"source": "offline_fixture"})
    t = res.table
    assert len(t) == 48 and t["eligible"].all() and res.summary["N_eligible"] == 48
    assert t["forecast_date"].iloc[0] == "2022-01-31" and t["forecast_date"].iloc[-1] == "2025-12-31"
    for col in ("sigma_hat_20d", "sigma_hat_60d", "sigma_real_20d", "abs_err_20d_pct_pts", "abs_err_60d_pct_pts"):
        assert t[col].notna().all()
    assert (t["source"] == "offline_fixture").all()
    assert res.summary["last_eligible_forecast"]["forecast_date"] == "2025-12-31"


def test_forecast_dates_are_last_session_of_each_month(fixture_series):
    dates, _ = fixture_series
    res = vs.compute_study(dates, fixture_series[1])
    for s in res.table["forecast_date"]:
        d = dt.date.fromisoformat(s)
        later_same_month = [x for x in dates if x > d and (x.year, x.month) == (d.year, d.month)]
        assert d in dates and not later_same_month


def test_paired_eligibility_excludes_both_estimators_together():
    # Series from 2022-01-03 -> first 60-return window is not available for Jan/Feb/Mar-2022;
    # series ends 2025-12-10 -> December 2025 lacks 20 forward returns.
    sessions, closes = synthetic_series(2000)
    keep = [i for i, d in enumerate(sessions) if dt.date(2022, 1, 3) <= d <= dt.date(2025, 12, 10)]
    res = vs.compute_study([sessions[i] for i in keep], [closes[i] for i in keep])
    t = res.table
    assert not t["eligible"].iloc[0] and not t["eligible"].iloc[-1]
    assert "insufficient_trailing_returns" in t["exclusion_reason"].iloc[0]
    assert "insufficient_forward_returns" in t["exclusion_reason"].iloc[-1]
    elig = t[t["eligible"]]
    assert 0 < len(elig) < 48 and res.summary["N_eligible"] == len(elig)
    # identical date set for both estimators: errors defined exactly on eligible rows
    assert t["abs_err_20d_pct_pts"].notna().tolist() == t["eligible"].tolist()
    assert t["abs_err_60d_pct_pts"].notna().tolist() == t["eligible"].tolist()
    assert len(res.summary["exclusions"]) == 48 - len(elig)
    # MAE averages over exactly the eligible dates
    assert res.summary["MAE_20d_pct_pts"] == pytest.approx(float(elig["abs_err_20d_pct_pts"].mean()), rel=1e-12)


def test_study_mae_matches_independent_numpy_recomputation(fixture_series):
    res = vs.compute_study(*fixture_series)
    t = res.table
    mae20 = float(np.mean(100 * np.abs(t["sigma_hat_20d"] - t["sigma_real_20d"])))
    mae60 = float(np.mean(100 * np.abs(t["sigma_hat_60d"] - t["sigma_real_20d"])))
    assert res.summary["MAE_20d_pct_pts"] == pytest.approx(mae20, rel=1e-12)
    assert res.summary["MAE_60d_pct_pts"] == pytest.approx(mae60, rel=1e-12)
    assert res.summary["MAE_diff_20d_minus_60d"] == pytest.approx(mae20 - mae60, abs=1e-12)
    # annual subperiods: 12 months each and N-weighted mean reproduces the overall MAE
    ann = res.summary["annual_subperiods"]
    assert list(ann) == ["2022", "2023", "2024", "2025"] and all(v["N_eligible"] == 12 for v in ann.values())
    assert sum(v["N_eligible"] * v["MAE_20d_pct_pts"] for v in ann.values()) / 48 == pytest.approx(mae20, rel=1e-12)
    assert sum(v["N_eligible"] * v["MAE_60d_pct_pts"] for v in ann.values()) / 48 == pytest.approx(mae60, rel=1e-12)


# ---------------------------------------------------------------- chronological non-leakage
def _row(res: vs.StudyResult, date: str) -> pd.Series:
    return res.table[res.table["forecast_date"] == date].iloc[0]


@pytest.mark.parametrize("forecast_date", ["2022-01-31", "2023-03-31", "2024-08-30", "2025-06-30", "2025-12-31"])
@pytest.mark.parametrize("mutation", ["shock5x", "random"])
def test_no_lookahead_trailing_vols_bitwise_identical_after_mutating_future(fixture_series, forecast_date, mutation):
    dates, closes = fixture_series
    k = dates.index(dt.date.fromisoformat(forecast_date))
    base = vs.compute_study(dates, closes)

    mutated = list(closes)
    rng = np.random.default_rng(123)
    for i in range(k + 1, len(mutated)):  # strictly AFTER t_k
        mutated[i] = closes[i] * 5.0 if mutation == "shock5x" else closes[i] * float(rng.uniform(0.3, 3.0))
    changed = vs.compute_study(dates, mutated)

    b, c = _row(base, forecast_date), _row(changed, forecast_date)
    assert bits(b["sigma_hat_20d"]) == bits(c["sigma_hat_20d"])
    assert bits(b["sigma_hat_60d"]) == bits(c["sigma_hat_60d"])
    # all earlier month-end estimates must be unaffected too
    earlier = base.table[base.table["forecast_date"] <= forecast_date]
    earlier_c = changed.table[changed.table["forecast_date"] <= forecast_date]
    for col in ("sigma_hat_20d", "sigma_hat_60d"):
        assert [bits(x) for x in earlier[col]] == [bits(x) for x in earlier_c[col]]
    # sensitivity check: the *forward* target is allowed to (and, except at series end, does) change
    assert bits(b["sigma_real_20d"]) != bits(c["sigma_real_20d"])


def test_mutating_close_at_tk_changes_estimators(fixture_series):
    """Sanity: the test above is sensitive - the forecast-date close itself is used by the estimators."""
    dates, closes = fixture_series
    k = dates.index(dt.date(2024, 8, 30))
    mutated = list(closes)
    mutated[k] *= 1.1
    b = _row(vs.compute_study(dates, closes), "2024-08-30")
    c = _row(vs.compute_study(dates, mutated), "2024-08-30")
    assert b["sigma_hat_20d"] != c["sigma_hat_20d"] and b["sigma_hat_60d"] != c["sigma_hat_60d"]


# ---------------------------------------------------------------- offline end-to-end outputs
def test_offline_study_writes_labelled_outputs(tmp_path, fixture_market):
    res = vs.run_study(fixture_market, tmp_path)
    csv = pd.read_csv(tmp_path / "spy_vol_forecasts.csv")
    assert list(csv.columns[:8]) == ["forecast_date", "sigma_hat_20d", "sigma_hat_60d", "sigma_real_20d",
                                     "abs_err_20d_pct_pts", "abs_err_60d_pct_pts", "eligible", "exclusion_reason"]
    assert (csv["source"] == "offline_fixture").all() and len(csv) == 48
    summary = json.loads((tmp_path / "summary_metrics.json").read_text())
    p = summary["provenance"]
    assert p["source"] == "offline_fixture" and p["feed"] == "offline_fixture"
    assert p["session_count"] == 1127 and p["n_missing_expected_sessions"] == 0
    assert p["n_duplicate_session_dates"] == 0 and p["n_non_positive_or_nan_close"] == 0
    assert summary["N_eligible"] == 48 and summary["exclusions"] == []
    for key in ("MAE_20d_pct_pts", "MAE_60d_pct_pts", "annual_subperiods", "interpretation", "paired_difference"):
        assert key in summary
    assert (tmp_path / "spy_vol_comparison.png").stat().st_size > 5000
    assert res.summary["MAE_20d_pct_pts"] == summary["MAE_20d_pct_pts"]


# ---------------------------------------------------------------- NYSE calendar: early closes / month ends
from qtlab_research import nyse_calendar as cal  # noqa: E402


def test_scheduled_early_closes_2021_2030():
    D = dt.date
    assert cal.nyse_early_closes(2024) == {D(2024, 7, 3), D(2024, 11, 29), D(2024, 12, 24)}
    assert cal.nyse_early_closes(2025) == {D(2025, 7, 3), D(2025, 11, 28), D(2025, 12, 24)}
    assert cal.nyse_early_closes(2023) == {D(2023, 7, 3), D(2023, 11, 24)}      # Dec 24 2023 is a Sunday
    assert cal.nyse_early_closes(2022) == {D(2022, 11, 25)}                     # Jul 3 2022 Sunday, Dec 24 Saturday
    assert cal.nyse_early_closes(2021) == {D(2021, 11, 26)}                     # Dec 24 2021 is the observed Christmas closure
    # 2026-07-03 is the observed Independence Day FULL closure (July 4 is a Saturday), not an early close
    assert D(2026, 7, 3) not in cal.nyse_early_closes(2026) and D(2026, 7, 3) in cal.nyse_holidays(2026)
    assert cal.nyse_early_closes(2026) == {D(2026, 11, 27), D(2026, 12, 24)}
    for year in range(2021, 2031):
        for day in cal.nyse_early_closes(year):
            assert cal.is_session(day) and cal.is_early_close(day) and not cal.is_full_regular_session(day)
            assert day in cal.expected_sessions(day, day)         # early closes remain sessions
    assert cal.is_full_regular_session(D(2024, 12, 23)) and not cal.is_full_regular_session(D(2024, 12, 25))
    assert not cal.is_full_regular_session(D(2024, 6, 22))                       # weekend


def test_last_expected_session_of_month_and_preceding_full_session():
    D = dt.date
    assert cal.last_expected_session_of_month(2024, 3) == D(2024, 3, 28)     # Good Friday 2024-03-29
    assert cal.last_expected_session_of_month(2024, 12) == D(2024, 12, 31)
    assert cal.last_expected_session_of_month(2023, 9) == D(2023, 9, 29)
    assert cal.last_expected_session_of_month(2022, 12) == D(2022, 12, 30)   # Jan 1 2023 is a Sunday: holiday Jan 2
    assert cal.last_expected_session_of_month(2025, 2) == D(2025, 2, 28)
    assert cal.preceding_full_regular_session(D(2024, 12, 25), same_iso_week=True) == D(2024, 12, 23)
    assert cal.preceding_full_regular_session(D(2025, 1, 1), same_iso_week=True) == D(2024, 12, 31)
    assert cal.preceding_full_regular_session(D(2024, 7, 3), same_iso_week=True) == D(2024, 7, 2)
    assert cal.preceding_full_regular_session(D(2024, 6, 19), same_iso_week=True) == D(2024, 6, 18)


# ---------------------------------------------------------------- missing-session regression (M1 bug fix)
def _drop(dates, closes, drop):
    keep = [i for i, d in enumerate(dates) if d not in drop]
    return [dates[i] for i in keep], [closes[i] for i in keep]


def test_calendar_enforcement_is_a_noop_on_complete_series(fixture_series):
    dates, closes = fixture_series
    a = vs.compute_study(dates, closes, enforce_calendar=True)
    b = vs.compute_study(dates, closes, enforce_calendar=False)
    pd.testing.assert_frame_equal(a.table, b.table)
    assert a.summary["N_eligible"] == 48 and a.summary["study_config"]["enforce_calendar"] is True


def test_missing_month_end_session_is_excluded_not_replaced_by_earlier_day(fixture_series):
    dates, closes = fixture_series
    d, c = _drop(dates, closes, {dt.date(2023, 3, 31)})
    res = vs.compute_study(d, c)
    row = _row(res, "2023-03-30")
    assert not row["eligible"] and "missing_month_end_session" in row["exclusion_reason"]
    assert "expected=2023-03-31" in row["exclusion_reason"]
    # the gap also contaminates the trailing windows of the next ~60 sessions, so more than one date drops out
    assert res.summary["N_eligible"] < 47 and pd.isna(row["abs_err_20d_pct_pts"])
    assert any("missing_expected_trailing_session(2023-03-31)" in r for r in res.table["exclusion_reason"])
    loose = vs.compute_study(d, c, enforce_calendar=False)
    assert _row(loose, "2023-03-30")["eligible"] and loose.summary["N_eligible"] == 48


@pytest.mark.parametrize("offset", [5, 30, 59])   # sessions before the month-end: inside 20d, inside 60d only, oldest edge
def test_gap_inside_trailing_window_excludes_forecast_date(fixture_series, offset):
    dates, closes = fixture_series
    k = dates.index(dt.date(2024, 8, 30))
    missing = dates[k - offset]
    d, c = _drop(dates, closes, {missing})
    res = vs.compute_study(d, c)
    row = _row(res, "2024-08-30")
    assert not row["eligible"] and "missing_expected_trailing_session" in row["exclusion_reason"]
    assert missing.isoformat() in row["exclusion_reason"]
    assert _row(vs.compute_study(d, c, enforce_calendar=False), "2024-08-30")["eligible"]


def test_gap_outside_the_61_close_trailing_window_is_ignored(fixture_series):
    dates, closes = fixture_series
    k = dates.index(dt.date(2024, 8, 30))
    d, c = _drop(dates, closes, {dates[k - 70]})
    assert _row(vs.compute_study(d, c), "2024-08-30")["eligible"]


@pytest.mark.parametrize("offset", [1, 10, 20])
def test_gap_inside_forward_window_excludes_forecast_date(fixture_series, offset):
    dates, closes = fixture_series
    k = dates.index(dt.date(2024, 8, 30))
    missing = dates[k + offset]
    d, c = _drop(dates, closes, {missing})
    row = _row(vs.compute_study(d, c), "2024-08-30")
    assert not row["eligible"] and "missing_expected_forward_session" in row["exclusion_reason"]
    assert missing.isoformat() in row["exclusion_reason"]


def test_non_nyse_calendar_series_requires_enforce_calendar_false():
    start = dt.date(2022, 1, 3)
    days = [start + dt.timedelta(days=i) for i in range(1500)]              # every calendar day: not an NYSE calendar
    closes = [100.0 * (1.001 ** i) * (1 + 0.01 * ((i * 7919) % 13 - 6) / 6) for i in range(1500)]
    strict = vs.compute_study(days, closes)
    assert strict.summary["N_eligible"] == 0
    loose = vs.compute_study(days, closes, enforce_calendar=False)
    assert loose.summary["N_eligible"] > 0 and loose.summary["study_config"]["enforce_calendar"] is False
