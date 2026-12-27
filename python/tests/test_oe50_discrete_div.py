"""OE-50 unit, schedule-rule, determinism, H-OE50-1, and offline retrospective fixture tests."""

from __future__ import annotations

import datetime as dt
import math
import os
from pathlib import Path

import pandas as pd
import pytest

from qtlab_research import oe50_discrete_div as o50


def test_ex_date_event_time_and_horizon_rules():
    val = dt.date(2025, 3, 5)
    exp = dt.date(2025, 4, 4)          # 30 days
    t_exp = 30.0 / 365.0
    # Ex-date on valuation date -> 09:30 - 16:00 < 0 -> excluded as dividend_before_valuation
    t_same = o50.ex_date_to_years(val, val)
    assert t_same < 0.0
    # Ex-date on expiry date -> 09:30 < 16:00 -> strictly < T -> ACTIVE
    t_on_exp = o50.ex_date_to_years(val, exp)
    assert 0.0 < t_on_exp < t_exp
    # Ex-date after expiry -> > T -> excluded as dividend_at_or_after_expiry
    t_after = o50.ex_date_to_years(val, dt.date(2025, 4, 5))
    assert t_after > t_exp

    active, excl = o50.normalize_schedule([
        (t_same, 0.50),
        (t_on_exp, 0.25),
        (t_after, 0.50),
        (0.04, 0.0),
        (0.03, 0.30),
        (0.03, 0.20),
    ], t_exp)
    assert len(active) == 2
    assert active[0].time == pytest.approx(0.03) and active[0].amount == pytest.approx(0.50)
    assert active[1].time == pytest.approx(t_on_exp) and active[1].amount == pytest.approx(0.25)
    reasons = sorted(e.reason for e in excl)
    assert reasons == ["dividend_at_or_after_expiry", "dividend_before_valuation", "zero_amount"]


def test_schedule_validation_and_no_double_counting():
    with pytest.raises(ValueError, match="INVALID_SCHEDULE"):
        o50.normalize_schedule([(0.5, -0.01)], 1.0)
    with pytest.raises(ValueError, match="INVALID_SCHEDULE"):
        o50.normalize_schedule([(float("nan"), 1.0)], 1.0)
    with pytest.raises(ValueError, match="INVALID_SCHEDULE"):
        o50.normalize_schedule([(0.5, float("inf"))], 1.0)
    active = [o50.DividendEvent(0.5, 1.0)]
    with pytest.raises(ValueError, match="INVALID_ARGUMENT"):
        o50.validate_no_double_counting(0.02, active)
    with pytest.raises(ValueError, match="INVALID_ARGUMENT"):
        o50.validate_no_double_counting(0.0, active, residual_yield=0.005)
    o50.validate_no_double_counting(0.0, active)
    o50.validate_no_double_counting(0.02, [])


def test_continuous_equivalent_yield_and_grid_size():
    active = [o50.DividendEvent(0.5, 2.0)]
    q_eq = o50.continuous_equivalent_yield(100.0, 1.0, 0.05, active)
    pv = 2.0 * math.exp(-0.05 * 0.5)
    assert 100.0 * (1.0 - math.exp(-q_eq * 1.0)) == pytest.approx(pv, rel=1e-13)
    assert len(o50.build_synthetic_comparison_grid()) == 720


def test_spot_basis_split_adjustment_for_future_dividends():
    # Valuation 2024-06-05 (pre-split), 10-for-1 split on 2024-06-10, post-split $0.01 div on 2024-06-11 -> $0.10 pre-split
    divs = pd.DataFrame([{"ex_date": dt.date(2024, 6, 11), "amount": 0.01}])
    splits = pd.DataFrame([{"ex_date": dt.date(2024, 6, 10), "old_rate": 1.0, "new_rate": 10.0, "ratio": 10.0}])
    evs, spanned = o50.spot_basis_dividend_schedule(divs, splits, dt.date(2024, 6, 5), dt.date(2024, 7, 5))
    assert spanned is True and len(evs) == 1
    assert evs[0].amount == pytest.approx(0.10)


def test_driver_h_oe50_1_determinism_and_offline_retrospective_fixture(tmp_path):
    try:
        driver = o50.find_oe50_driver()
    except FileNotFoundError:
        if os.environ.get("QTLAB_REQUIRE_REAL_PRICER") == "1":
            pytest.fail("test_oe50_discrete_div driver not built while QTLAB_REQUIRE_REAL_PRICER=1")
        pytest.skip("test_oe50_discrete_div driver not built")

    # Small synthetic subset covering empty, out_of_horizon, zero_amount, and H-OE50-1 call
    cases = [
        {"case_id": "C0", "schedule_name": "empty", "type": "call", "spot": 100.0, "strike": 90.0,
         "expiry": 1.0, "rate": 0.05, "sigma": 0.20, "raw_schedule": []},
        {"case_id": "C1", "schedule_name": "out_of_horizon", "type": "call", "spot": 100.0, "strike": 90.0,
         "expiry": 1.0, "rate": 0.05, "sigma": 0.20, "raw_schedule": [(1.1, 1.0)]},
        {"case_id": "C2", "schedule_name": "zero_amount", "type": "call", "spot": 100.0, "strike": 90.0,
         "expiry": 1.0, "rate": 0.05, "sigma": 0.20, "raw_schedule": [(0.5, 0.0)]},
        {"case_id": "C3", "schedule_name": "1div_t0.95_D2.0", "type": "call", "spot": 100.0, "strike": 90.0,
         "expiry": 1.0, "rate": 0.05, "sigma": 0.20, "raw_schedule": [(0.95, 2.0)]},
    ]
    r1 = o50.run_synthetic_comparison(driver, cases)
    r2 = o50.run_synthetic_comparison(driver, cases)
    assert r1 == r2                                        # bitwise determinism
    assert r1["max_r1_r2_diff"] == 0.0                     # R1/R2 exact delegation
    assert r1["H-OE50-1"]["verdict"] == "SUPPORTED"

    # Offline synthetic retrospective fixture (no private cache required)
    legs = pd.DataFrame([
        {"ticker": "SYN", "cohort": "original_9", "date": "2025-03-05", "expiry": "2025-04-04",
         "option_type": "call", "ex_dividend_in_window_flag": True, "spot": 100.0, "strike": 95.0,
         "T_years": 30.0 / 365.0, "rate_r": 0.05, "div_yield_q": 0.03, "vol_60d": 0.25,
         "amer_60": 6.0, "euro_bsm_60": 5.95, "mid": 6.05},
        {"ticker": "SPY", "cohort": "SPY", "date": "2025-03-05", "expiry": "2025-04-04",
         "option_type": "call", "ex_dividend_in_window_flag": True, "spot": 500.0, "strike": 500.0,
         "T_years": 30.0 / 365.0, "rate_r": 0.05, "div_yield_q": 0.015, "vol_60d": 0.15,
         "amer_60": 9.5, "euro_bsm_60": 9.48, "mid": 9.6},
    ])
    div_map = {
        "SYN": (pd.DataFrame([{"ex_date": dt.date(2025, 3, 20), "amount": 0.75}]),
                pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"])),
        "SPY": (pd.DataFrame([{"ex_date": dt.date(2025, 3, 21), "amount": 1.60}]),
                pd.DataFrame(columns=["ex_date", "old_rate", "new_rate", "ratio"])),
    }
    retro = o50.run_retrospective_sensitivity(legs, div_map, driver)
    assert retro["warning_header"] == o50.RETROSPECTIVE_WARNING
    assert retro["retrospective"] is True and retro["exploratory"] is True
    assert retro["combined_15"]["n_legs"] == 1 and retro["SPY"]["n_legs"] == 1
    assert all(r["retrospective"] and r["exploratory"] for r in retro["rows"])
    o50.write_outputs(tmp_path / "oe50_out", r1, retro, driver)
    assert (tmp_path / "oe50_out" / "oe50_summary.json").is_file()
    assert o50.RETROSPECTIVE_WARNING in (tmp_path / "oe50_out" / "oe50_summary.md").read_text(encoding="utf-8")


def test_driver_domain_guards_and_zero_vol_active_trajectories():
    import json
    import subprocess
    try:
        driver = o50.find_oe50_driver()
    except FileNotFoundError:
        if os.environ.get("QTLAB_REQUIRE_REAL_PRICER") == "1":
            pytest.fail("test_oe50_discrete_div driver not built while QTLAB_REQUIRE_REAL_PRICER=1")
        pytest.skip("test_oe50_discrete_div driver not built")

    batch = "\n".join([
        "BAD_S0 call 0 100 1 0.25 0.05 0 0 cash 1 0.5 1.0",
        "BAD_SNEG call -10 100 1 0.25 0.05 0 0 cash 1 0.5 1.0",
        "ZV_CALL call 100 95 1 0 0.05 0 0 cash 1 0.5 2.0",
        "ZV_PUT0 put 100 100 1 0 0 0 0 cash 1 0.5 2.0",
        "ZV_PUT5 put 100 100 1 0 0.05 0 0 cash 1 0.5 10.0",
    ]) + "\n"
    proc = subprocess.run([str(driver), "--batch"], input=batch.encode("utf-8"), capture_output=True, check=True)
    rows = {r["id"]: r for r in (json.loads(ln) for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip())}
    assert rows["BAD_S0"]["status"] == "error" and "INVALID_ARGUMENT" in rows["BAD_S0"]["error"]
    assert rows["BAD_SNEG"]["status"] == "error" and "INVALID_ARGUMENT" in rows["BAD_SNEG"]["error"]
    exp_call = math.exp(-0.05) * ((100.0 * math.exp(0.025) - 2.0) * math.exp(0.025) - 95.0)
    assert rows["ZV_CALL"]["status"] == "exact_boundary"
    assert rows["ZV_CALL"]["price"]["v_r"] == pytest.approx(exp_call, abs=1e-12)
    assert rows["ZV_CALL"]["euro"]["v_r"] == pytest.approx(exp_call, abs=1e-12)
    assert rows["ZV_PUT0"]["price"]["v_r"] == pytest.approx(2.0, abs=1e-12)
    assert rows["ZV_PUT5"]["price"]["v_r"] > rows["ZV_PUT5"]["euro"]["v_r"] + 1.0
