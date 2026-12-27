"""Unit, join, causality, regression-guard, determinism, and end-to-end tests for ``qtlab_research.oe21_matched_study``."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtlab_research import m2a_fixture as m2afx
from qtlab_research import oe21_fixture as oe21fx
from qtlab_research import oe21_matched_study as oe21
from qtlab_research.pricer_bridge import BatchPricerBridge


@pytest.fixture(scope="module")
def real_bridge(real_pricer):
    return BatchPricerBridge(real_pricer)


@pytest.fixture(scope="module")
def fixture_bundle(real_bridge):
    return oe21fx.build_offline_fixture(bridge=real_bridge)


@pytest.fixture(scope="module")
def offline_e2e(tmp_path_factory, real_pricer):
    out_dir = tmp_path_factory.mktemp("oe21_offline_e2e")
    rc = oe21.main([
        "--offline-fixture",
        "--pricer-bin", str(real_pricer),
        "--bootstrap-resamples", "200",
        "--output-dir", str(out_dir),
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary_metrics.json").read_text(encoding="utf-8"))
    return out_dir, summary


# ======================================================================================
# 1. Strict 6-part join rejections (duplicates, unmatched rows, input & paired_date diffs)
# ======================================================================================
def test_join_rejects_duplicates_in_m2a_and_m2b(fixture_bundle):
    a, b = fixture_bundle.m2a_df.copy(), fixture_bundle.m2b_df.copy()
    a_dup = pd.concat([a, a.iloc[[0]]], ignore_index=True)
    with pytest.raises(oe21.JoinError, match="duplicate join key.*M2A"):
        oe21.strict_join_m2a_m2b(a_dup, b)

    b_dup = pd.concat([b, b.iloc[[0]]], ignore_index=True)
    with pytest.raises(oe21.JoinError, match="duplicate join key.*M2B"):
        oe21.strict_join_m2a_m2b(a, b_dup)


def test_join_rejects_unmatched_rows_in_either_file(fixture_bundle):
    a, b = fixture_bundle.m2a_df.copy(), fixture_bundle.m2b_df.copy()
    with pytest.raises(oe21.JoinError, match="unmatched_rows"):
        oe21.strict_join_m2a_m2b(a.iloc[1:].reset_index(drop=True), b)
    with pytest.raises(oe21.JoinError, match="unmatched_rows"):
        oe21.strict_join_m2a_m2b(a, b.iloc[:-1].reset_index(drop=True))


def test_join_strike_float_exactness(fixture_bundle):
    a, b = fixture_bundle.m2a_df.copy(), fixture_bundle.m2b_df.copy()
    # String formatting of identical float strike matches cleanly
    a_str = a.copy()
    a_str["strike"] = a_str["strike"].map(lambda x: f"{float(x):.6f}")
    joined, _, _ = oe21.strict_join_m2a_m2b(a_str, b)
    assert len(joined) == len(a)

    # Perturbed float strike rejects loudly as unmatched
    b_pert = b.copy()
    b_pert.loc[0, "strike"] = float(b_pert.loc[0, "strike"]) + 1e-6
    with pytest.raises(oe21.JoinError, match="unmatched_rows"):
        oe21.strict_join_m2a_m2b(a, b_pert)


@pytest.mark.parametrize("col", oe21.IDENTITY_COLS)
def test_join_rejects_any_nonzero_input_identity_diff(fixture_bundle, col):
    a, b = fixture_bundle.m2a_df.copy(), fixture_bundle.m2b_df.copy()
    b.loc[0, col] = float(b.loc[0, col]) + 1e-12
    with pytest.raises(oe21.JoinError, match=f"input identity mismatch in column '{col}'"):
        oe21.strict_join_m2a_m2b(a, b)


def test_join_rejects_euro_bsm_60_vs_model_60d_mismatch(fixture_bundle):
    a, b = fixture_bundle.m2a_df.copy(), fixture_bundle.m2b_df.copy()
    b.loc[0, "model_60d"] = float(b.loc[0, "model_60d"]) + 1e-12
    with pytest.raises(oe21.JoinError, match="euro_bsm_60 != B.model_60d"):
        oe21.strict_join_m2a_m2b(a, b)


def test_join_rejects_paired_date_disagreement(fixture_bundle):
    a, b = fixture_bundle.m2a_df.copy(), fixture_bundle.m2b_df.copy()
    b.loc[0, "paired_date"] = not bool(b.loc[0, "paired_date"])
    with pytest.raises(oe21.JoinError, match="paired_date disagreement"):
        oe21.strict_join_m2a_m2b(a, b)


# ======================================================================================
# 2. Interaction identity to 1e-12 per leg
# ======================================================================================
def test_interaction_identities_hold_to_1e12_per_leg(fixture_bundle, real_bridge):
    joined, _, _ = oe21.strict_join_m2a_m2b(fixture_bundle.m2a_df, fixture_bundle.m2b_df)
    legs, guards = oe21.compute_arms_and_guards(joined, real_bridge, series=fixture_bundle.series)
    assert guards["status"] == "pass"
    assert float(np.max(np.abs(legs["INT"] - (legs["V_A"] - legs["V_E"])))) <= 1e-12
    assert float(np.max(np.abs(legs["INT"] - (legs["X97"] - legs["X60"])))) <= 1e-12
    assert float(np.max(np.abs(legs["BEST"] - (legs["X60"] + legs["V_E"] + legs["INT"])))) <= 1e-12
    assert float(np.max(np.abs(legs["INT_94"] - (legs["V_A_94"] - legs["V_E_94"])))) <= 1e-12
    assert float(np.max(np.abs(legs["INT_94"] - (legs["X94"] - legs["X60"])))) <= 1e-12


# ======================================================================================
# 3. Regression guards fail loudly when perturbed
# ======================================================================================
@pytest.mark.parametrize("col,pattern", [
    ("model_ewma_097", "E97_vs_B_model_ewma_097"),
    ("model_ewma_094", "E94_vs_B_model_ewma_094"),
    ("amer_60", "A60_vs_A_amer_60"),
    ("euro_bsm_60", "E60_vs_A_euro_bsm_60"),
])
def test_pricer_regression_guards_fail_loudly_on_perturbation(fixture_bundle, real_bridge, col, pattern):
    joined, _, _ = oe21.strict_join_m2a_m2b(fixture_bundle.m2a_df, fixture_bundle.m2b_df)
    joined_bad = joined.copy()
    joined_bad.loc[0, col] = float(joined_bad.loc[0, col]) + 1e-10
    with pytest.raises(oe21.RegressionError, match=pattern):
        oe21.compute_arms_and_guards(joined_bad, real_bridge, series=fixture_bundle.series)


@pytest.mark.parametrize("vol_col", ["vol_60d", "vol_ewma_097", "vol_ewma_094"])
def test_vol_recomputation_guard_fails_loudly_on_perturbation(fixture_bundle, real_bridge, vol_col):
    joined, _, _ = oe21.strict_join_m2a_m2b(fixture_bundle.m2a_df, fixture_bundle.m2b_df)
    joined_bad = joined.copy()
    joined_bad.loc[0, vol_col] = float(joined_bad.loc[0, vol_col]) + 1e-9
    with pytest.raises(oe21.RegressionError, match=f"vol recomputation guard failed for {vol_col}"):
        oe21.compute_arms_and_guards(joined_bad, real_bridge, series=fixture_bundle.series)


# ======================================================================================
# 4. Future-data mutation test & d-1 power check (Lead Causality Clarification)
# ======================================================================================
def test_future_data_mutation_and_power_check_on_fixture(fixture_bundle, real_bridge):
    joined, _, _ = oe21.strict_join_m2a_m2b(fixture_bundle.m2a_df, fixture_bundle.m2b_df)
    audit = oe21.run_future_data_mutation_test(
        joined,
        fixture_bundle.series,
        real_bridge,
        sample_tickers=["SPY", "KO", "NVDA", "AMD"],
    )
    assert audit["status"] == "pass"
    assert audit["n_checks"] == 4
    for chk in audit["checks"]:
        assert chk["future_mutation_bitwise_equal"] is True
        assert chk["power_check_passed"] is True
        assert chk["n_adj_rows_mutated_ge_d"] >= 1
        assert chk["n_raw_rows_mutated_gt_d"] >= 1
        assert chk["n_treasury_rows_mutated_gt_d"] >= 1
        for k in ("vol_60d", "vol_ewma_097", "vol_ewma_094"):
            assert chk["power_check_abs_vol_deltas"][k] > 1e-6


def test_future_data_mutation_and_power_check_on_cached_series_if_available(real_bridge):
    m2a_env = os.environ.get("QTLAB_OE21_M2A_CSV")
    m2b_env = os.environ.get("QTLAB_OE21_M2B_CSV")
    data_env = os.environ.get("QTLAB_PRIVATE_DATA_DIR")
    if not (m2a_env and m2b_env and data_env):
        pytest.skip("optional private cache env vars not set in this environment")
    m2a_csv = Path(m2a_env)
    m2b_csv = Path(m2b_env)
    data_dir = Path(data_env)
    if not (m2a_csv.is_file() and m2b_csv.is_file() and data_dir.is_dir()):
        pytest.skip("optional private cache env vars not set in this environment")
    df_a = oe21._read_csv_exact(m2a_csv)
    df_b = oe21._read_csv_exact(m2b_csv)
    joined, _, _ = oe21.strict_join_m2a_m2b(df_a, df_b, enforce_reconciliation=True)
    series = oe21.load_cached_series(data_dir, ["SPY", "KO", "AMD"])
    audit = oe21.run_future_data_mutation_test(
        joined, series, real_bridge, sample_tickers=["SPY", "KO", "AMD"]
    )
    assert audit["status"] == "pass"
    assert audit["n_checks"] == 3


# ======================================================================================
# 5. Bitwise determinism across two independent runs
# ======================================================================================
def test_output_is_bitwise_deterministic_across_two_runs(tmp_path, real_pricer):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    for out_dir in (out1, out2):
        rc = oe21.main([
            "--offline-fixture",
            "--pricer-bin", str(real_pricer),
            "--bootstrap-resamples", "200",
            "--output-dir", str(out_dir),
        ])
        assert rc == 0

    files1 = sorted(p.name for p in out1.iterdir() if p.is_file())
    files2 = sorted(p.name for p in out2.iterdir() if p.is_file())
    assert files1 == files2
    assert "summary_metrics.json" in files1
    for fname in files1:
        b1 = (out1 / fname).read_bytes()
        b2 = (out2 / fname).read_bytes()
        assert b1 == b2, f"non-deterministic output in {fname}"


# ======================================================================================
# 6. Offline fixture end-to-end contract, exploratory guardrail, & §8 seal
# ======================================================================================
def test_offline_e2e_outputs_guardrails_and_seal(offline_e2e):
    out_dir, summary = offline_e2e
    assert summary["source"] == "offline_fixture"
    assert summary["exploratory"] is True
    assert summary["promotion_of_097_authorized"] is False
    assert summary["config"]["p_value_sidedness"] == "two_sided_only"
    assert summary["config"]["lambda_primary_experiment"] == 0.97
    assert summary["config"]["lambda_anchor"] == 0.94
    assert summary["causality_audit"]["status"] == "pass"
    assert summary["regression_guards"]["status"] == "pass"

    # §8 sealed prospective protocol recorded verbatim and verified at runtime
    seal = summary["sealed_prospective_protocol"]
    assert seal["status"] == "pending_data"
    assert seal["sha256"] == "feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88"
    assert seal["verified_digest"] == seal["sha256"]
    assert seal["sha256_verified_at_runtime"] is True
    assert seal["promotion_of_097_authorized"] is False

    # Every row in every analytical CSV carries exploratory=True and no directional p columns
    for csv_name in (
        "oe21_leg_results.csv",
        "oe21_decision_table.csv",
        "oe21_groupings.csv",
        "oe21_arm_diagnostics.csv",
        "oe21_ticker_summary.csv",
        "oe21_spotlight_cells.csv",
        "oe21_loso_int.csv",
        "oe21_block_sensitivity.csv",
    ):
        df = pd.read_csv(out_dir / csv_name)
        assert len(df) > 0
        assert "exploratory" in df.columns
        assert bool(df["exploratory"].astype(bool).all()), f"non-exploratory row in {csv_name}"
        assert not any("p_dir" in c or "one_sided" in c for c in df.columns), f"directional p column in {csv_name}"

    # MSTR visible as no_data in ticker summary
    tsum = pd.read_csv(out_dir / "oe21_ticker_summary.csv")
    mstr = tsum[tsum["ticker"] == "MSTR"]
    assert len(mstr) == 1
    assert mstr.iloc[0]["status"] == "no_data"
    assert int(mstr.iloc[0]["n_legs_total"]) == 0

    # SPY kept strictly separate from equity cohorts
    dec = pd.read_csv(out_dir / "oe21_decision_table.csv")
    for cohort in ("combined_15", "original_9", "additional_6"):
        c_rows = dec[dec["cohort"] == cohort]
        assert not any("SPY" in str(x).split(",") for x in c_rows["contributing_tickers"])
    spy_rows = dec[dec["cohort"] == "SPY"]
    assert len(spy_rows) > 0 and bool(spy_rows["is_reference"].all())

    # Single-leg sensitivity kept strictly separate
    for cohort in oe21.COHORT_ORDER:
        assert summary["sensitivity_single_leg"][cohort]["pooled_into_primary"] is False

    # AMD and COIN spotlight cells explicitly printed
    spot = pd.read_csv(out_dir / "oe21_spotlight_cells.csv")
    assert set(spot["ticker"]) == {"AMD", "COIN"}
    assert "at_least_60pct" in set(spot[spot["ticker"] == "AMD"]["vol_bucket"])
    assert "40_to_60pct" in set(spot[spot["ticker"] == "COIN"]["vol_bucket"])

    # Block-length sensitivity covers L in {2, 4, 6, 8, 12}
    bsens = pd.read_csv(out_dir / "oe21_block_sensitivity.csv")
    assert set(int(x) for x in bsens["block_L"].unique()) == {2, 4, 6, 8, 12}

    # Informational Holm over exact 5-estimand family
    for cohort in oe21.COHORT_ORDER:
        h = summary["holm_informational"][cohort]
        assert h["informational_only"] is True
        assert h["confirmatory"] is False
        assert tuple(h["family"]) == ("X60", "X97", "V_E", "V_A", "INT")

    # Attrition table has 0 exclusions on every stage
    att = pd.read_csv(out_dir / "oe21_attrition.csv")
    assert (att["n_excluded"] == 0).all()

    # Pure-Python StubBatchBridge path also works completely offline without native binary
    stub = m2afx.StubBatchBridge()
    fx_stub = oe21fx.build_offline_fixture(bridge=stub, tickers_subset=["SPY", "KO", "AMD", "MSTR"], max_weeks=3)
    out_stub = oe21.run_study(
        fx_stub.m2a_df, fx_stub.m2b_df, bridge=stub, source="offline_fixture",
        series=fx_stub.series, weeks=fx_stub.weeks, resamples=50,
    )
    assert out_stub.summary["regression_guards"]["status"] == "pass"
    assert out_stub.summary["causality_audit"]["status"] == "pass"


def test_sealed_protocol_s8_runtime_verification_and_mismatch_raises(tmp_path):
    # Real docs/oe21_spec.md verifies cleanly to the exact LF UTF-8 digest
    digest = oe21.verify_sealed_protocol_s8()
    assert digest == "feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88"

    # CRLF copy of the exact same spec still passes (LF-normalized verification)
    spec_src = Path(__file__).resolve().parents[2] / "docs" / "oe21_spec.md"
    crlf_copy = tmp_path / "oe21_spec_crlf.md"
    crlf_copy.write_bytes(spec_src.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
    assert oe21.verify_sealed_protocol_s8(crlf_copy) == digest

    # Any byte edit inside §8 raises ValueError loudly
    tampered = tmp_path / "oe21_spec_tampered.md"
    tampered.write_text(spec_src.read_text(encoding="utf-8").replace("52 schedule Wednesdays", "53 schedule Wednesdays"), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        oe21.verify_sealed_protocol_s8(tampered)


def test_offline_fixture_explicit_bad_pricer_bin_fails_loudly(tmp_path):
    bad_bin = tmp_path / "nonexistent_bsm_pricer_cli.exe"
    with pytest.raises(oe21.PricerError):
        oe21.main([
            "--offline-fixture",
            "--pricer-bin", str(bad_bin),
            "--output-dir", str(tmp_path / "out"),
            "--bootstrap-resamples", "50",
        ])
