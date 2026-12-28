"""Tests for OE-30 Offline Chain Eligibility Report (``qtlab_research.oe30_chain_report``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtlab_research import oe30_chain_report as oe30
from qtlab_research import oe30_fixture as oe30fx


# ======================================================================================
# 1. Deterministic offline fixture (2 tickers x 3 dates x 2 expiries, bitwise across 2 runs)
# ======================================================================================
def test_offline_fixture_runs_and_is_bitwise_deterministic(tmp_path, real_pricer):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    assert oe30.main(["--offline-fixture", "--pricer-bin", str(real_pricer), "--workers", "8", "--out", str(out1)]) == 0
    assert oe30.main(["--offline-fixture", "--pricer-bin", str(real_pricer), "--workers", "4", "--out", str(out2)]) == 0

    expected_files = [
        "oe30_census_reconciliation.json",
        "oe30_coverage_ticker_date_expiry.csv",
        "oe30_funnel.csv",
        "oe30_row_ledger.parquet",
        "oe30_summary.md",
    ]
    assert sorted(p.name for p in out1.iterdir()) == expected_files
    assert sorted(p.name for p in out2.iterdir()) == expected_files

    # Bitwise identical across workers=4 vs workers=1 and independent runs
    for fname in ("oe30_census_reconciliation.json", "oe30_coverage_ticker_date_expiry.csv", "oe30_funnel.csv", "oe30_summary.md"):
        assert (out1 / fname).read_bytes() == (out2 / fname).read_bytes(), f"non-deterministic {fname}"

    df1 = pd.read_parquet(out1 / "oe30_row_ledger.parquet")
    df2 = pd.read_parquet(out2 / "oe30_row_ledger.parquet")
    pd.testing.assert_frame_equal(df1, df2, check_exact=True)

    # Check MSTR no_data visibility, 2 tickers x 3 dates x 2 expiries = 12 slices, feasible + thin present
    funnel = pd.read_csv(out1 / "oe30_funnel.csv")
    mstr = funnel[funnel["ticker"] == "MSTR"].iloc[0]
    assert mstr["status"] == "no_data" and int(mstr["n_loaded"]) == 0
    cov = pd.read_csv(out1 / "oe30_coverage_ticker_date_expiry.csv")
    assert len(cov) == 12
    assert "feasible" in set(cov["feasibility_reliable"])
    assert "thin" in set(cov["feasibility_reliable"])


# ======================================================================================
# 2. ALL 16 injected bad-row / flag states (§7 table) and rows_in == rows_out
# ======================================================================================
def test_all_16_injected_defect_states_and_row_conservation(real_pricer):
    inputs, expected = oe30fx.build_injected_defect_inputs(pricer_bin=real_pricer)
    n_in = len(inputs.sources["SYNA"].options_df)
    out = oe30.run_chain_report(inputs, pricer_bin=real_pricer, run_stage10_iv=True, enforce_census=False, workers=8)

    # Strict row conservation: rows_in == rows_out == funnel TOTAL n_loaded
    assert len(out.ledger) == n_in
    tot = out.funnel[out.funnel["ticker"] == "TOTAL"].iloc[0]
    assert int(tot["n_loaded"]) == n_in
    assert int(tot["n_retained"]) + int(tot["n_excluded_total"]) == n_in

    led = out.ledger
    # Check each of the 16 injected defects
    for tag, exp_val in expected.items():
        if tag == "101.0_d2":
            sub = led[(led["strike"] == 101.0) & (led["date"] == "2025-02-12")]
            assert len(sub) == 2
            assert (sub["terminal_state"] == "retained").all()
            assert bool(sub["flag_stale_looking"].all())
            assert all("flag:stale_looking" in str(f) for f in sub["flags"])
        elif tag == "102.0":
            sub = led[led["strike"] == 102.0]
            assert len(sub) == 1
            assert sub.iloc[0]["terminal_state"] == "retained"
            assert bool(sub.iloc[0]["flag_unpaired_strike"]) is True
            assert "flag:unpaired_strike" in str(sub.iloc[0]["flags"])
        else:
            k_val = float(tag)
            sub = led[led["strike"] == k_val]
            assert len(sub) >= 1, f"missing injected row for strike {k_val}"
            assert all(st_v == exp_val for st_v in sub["terminal_state"]), (
                f"strike {k_val}: got {list(sub['terminal_state'])}, expected {exp_val}"
            )


# ======================================================================================
# 3. Vendor-column mutation test (§2) and unknown-metadata test
# ======================================================================================
def test_vendor_column_mutation_leaves_outputs_bitwise_identical_and_unknown_metadata(tmp_path, real_pricer):
    in_base, pq_base = oe30fx.write_offline_fixture_parquets(tmp_path / "pq_base", pricer_bin=real_pricer)
    # Confirm raw parquet genuinely contains the 6 forbidden vendor columns and NO size column
    raw_sample = pd.read_parquet(pq_base["SYN_A"])
    for vc in oe30fx.VENDOR_FORBIDDEN_COLS:
        assert vc in raw_sample.columns
    assert "size" not in raw_sample.columns

    def mutate_vendor(df: pd.DataFrame) -> pd.DataFrame:
        df["vol"] = df["vol"] * 10.0 + 3.14
        df["delta"] = np.nan
        df["gamma"] = -999.0
        df["theta"] = 42.0
        df["vega"] = np.nan
        df["rho"] = 1e6
        return df

    in_mut, _ = oe30fx.write_offline_fixture_parquets(tmp_path / "pq_mut", pricer_bin=real_pricer, vendor_mutator=mutate_vendor)
    out_base = oe30.run_chain_report(in_base, pricer_bin=real_pricer, run_stage10_iv=True, enforce_census=False, workers=8)
    out_mut = oe30.run_chain_report(in_mut, pricer_bin=real_pricer, run_stage10_iv=True, enforce_census=False, workers=8)

    # All analytical tables & summary markdown MUST be bitwise identical
    assert out_base.funnel.to_csv(index=False, lineterminator="\n") == out_mut.funnel.to_csv(index=False, lineterminator="\n")
    assert out_base.coverage.to_csv(index=False, lineterminator="\n") == out_mut.coverage.to_csv(index=False, lineterminator="\n")
    assert out_base.summary_md == out_mut.summary_md
    pd.testing.assert_frame_equal(
        out_base.ledger.drop(columns=["source_sha256"]),
        out_mut.ledger.drop(columns=["source_sha256"]),
        check_exact=True,
    )
    r1 = {k: v for k, v in out_base.reconciliation.items() if k != "file_hashes"}
    r2 = {k: v for k, v in out_mut.reconciliation.items() if k != "file_hashes"}
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)

    # Unknown metadata preserved verbatim (never 0 or imputed)
    led = out_base.ledger
    assert (led["quote_size"] == "unknown").all()
    assert (led["last_quote_time"] == "unknown").all()
    assert led["quote_age_seconds"].isna().all()
    assert (led["quote_freshness_status"] == "unknown").all()


# ======================================================================================
# 4. Held-out strike feasibility arithmetic (§6 + Lead's exact correction)
# ======================================================================================
@pytest.mark.parametrize("n_strikes,expected_hold,expected_train", [
    (7, 1, 6),
    (8, 1, 7),
    (9, 1, 8),
    (10, 2, 8),
    (11, 2, 9),
    (12, 2, 10),
    (13, 3, 10),
])
def test_holdout_feasibility_exact_arithmetic(n_strikes, expected_hold, expected_train):
    strikes = [90.0 + 2.0 * i for i in range(n_strikes)]
    spot = strikes[n_strikes // 2]
    res = oe30.evaluate_slice_feasibility(strikes, spot)
    assert res["status"] == "feasible"
    assert res["holdout_feasible"] is True
    assert res["n_holdout_strikes"] == expected_hold
    assert res["n_holdout_legs"] == 2 * expected_hold
    assert res["n_train_strikes"] == expected_train
    # Wing policy: 2 outermost on each side NEVER held out
    assert strikes[0] not in res["holdout_strikes"]
    assert strikes[1] not in res["holdout_strikes"]
    assert strikes[-1] not in res["holdout_strikes"]
    assert strikes[-2] not in res["holdout_strikes"]


def test_holdout_thin_and_empty_classifications():
    # Empty
    assert oe30.evaluate_slice_feasibility([], 100.0)["status"] == "empty"
    # Thin: 6 strikes (< 7)
    assert oe30.evaluate_slice_feasibility([94, 96, 98, 102, 104, 106], 100.0)["status"] == "thin"
    # Thin: 7 strikes but only 1 below spot (fails >=2 each side)
    assert oe30.evaluate_slice_feasibility([98, 100, 102, 104, 106, 108, 110], 100.0)["status"] == "thin"


# ======================================================================================
# 5. Deterministic offline enforce_census=True pass & mismatch enforcement
# ======================================================================================
def test_offline_enforce_census_pass_and_deliberate_mismatch(monkeypatch, real_pricer):
    inputs = oe30fx.build_offline_inputs(pricer_bin=real_pricer)
    baseline = oe30.run_chain_report(inputs, run_stage10_iv=False, enforce_census=False)
    expected_targets = dict(baseline.reconciliation["observed_census"])

    # Exact match passes cleanly with zero mismatches
    monkeypatch.setattr(oe30, "CENSUS_TARGETS", expected_targets)
    checked = oe30.run_chain_report(inputs, run_stage10_iv=False, enforce_census=True)
    assert checked.reconciliation["status"] == "pass"
    assert checked.reconciliation["mismatches"] == {}

    # Deliberate count perturbation raises CensusReconciliationError loudly
    bad_targets = dict(expected_targets)
    bad_targets["n_rows_loaded"] = int(expected_targets["n_rows_loaded"]) + 1
    monkeypatch.setattr(oe30, "CENSUS_TARGETS", bad_targets)
    with pytest.raises(oe30.CensusReconciliationError, match="n_rows_loaded"):
        oe30.run_chain_report(inputs, run_stage10_iv=False, enforce_census=True)


# ======================================================================================
# 6. Real-cache §3 census reconciliation (stages 0-9; opt-in via QTLAB_PRIVATE_DATA_DIR)
# ======================================================================================
def test_real_cache_census_reconciliation_if_available():
    data_env = os.environ.get("QTLAB_PRIVATE_DATA_DIR")
    if not data_env:
        pytest.skip("optional private cache env var QTLAB_PRIVATE_DATA_DIR not set in this environment")
    data_dir = Path(data_env)
    if not (data_dir / "m1c" / "options").is_dir():
        pytest.skip("optional private cache directory not present in this environment")
    inputs = oe30.load_cached_oe30_inputs(data_dir)
    out = oe30.run_chain_report(inputs, run_stage10_iv=False, enforce_census=True)
    assert out.reconciliation["status"] == "pass"
    obs = out.reconciliation["observed_census"]
    assert obs["n_rows_loaded"] == 63362
    assert obs["n_quote_pass"] == 48135
    assert obs["mstr_status"] == "no_data"
    assert obs["n_ticker_dates"] == 1187
    assert obs["n_ticker_date_expiries"] == 1629
    assert obs["n_expiries_ge5_each_side"] == 1592
    assert obs["ticker_dates_by_ge5_expiries"] == {"0": 15, "1": 752, "2": 420}
    assert (out.ledger["quote_size"] == "unknown").all()
