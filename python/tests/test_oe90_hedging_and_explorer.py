"""OE-90 End-to-End Smoke Experiment, Deterministic Replay & Offline Explorer Tests.

Pure NumPy + stdlib + pytest (zero SciPy / zero CVXPY / zero network calls).
"""

from __future__ import annotations

import ast
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict

import pytest

from qtlab_research import oe90_experiment, oe90_explorer, oe90_validator
from qtlab_research.oe90_dynamics import BOOT_SEED, DEV_SEED, REGIMES, VAL_SEED

VALID_DECISION_STATES = {
    "surface_wins_after_costs",
    "bsm_wins_after_costs",
    "disqualified_coverage_or_tail_guard",
    "no_winner_inconclusive",
}

REMOTE_URL_RE = re.compile("htt" + "ps?://", re.IGNORECASE)
PRIVACY_RE = re.compile(
    "|".join((
        "C:\\\\" + "Users",
        "App" + "Data",
        "One" + "Drive",
        "OPTIONS_ENGINE_" + "ROADMAP",
        "@gm" + r"ail\.com",
        "@yah" + r"oo\.com",
        "@out" + r"look\.com",
    )),
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def smoke_run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("oe90_smoke_exp")
    rc = oe90_experiment.main(["--config", "smoke", "--out", str(out_dir)])
    assert rc == 0
    return out_dir


def test_no_forbidden_dependencies_ast() -> None:
    """Verify oe90_experiment.py and oe90_explorer.py never use forbidden external solvers."""
    base = Path(oe90_experiment.__file__).resolve().parent
    for fname in ("oe90_experiment.py", "oe90_explorer.py"):
        tree = ast.parse((base / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in ("scipy", "cvxpy"), f"{fname} imports forbidden {top}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in ("scipy", "cvxpy"), f"{fname} imports forbidden {top}"


def test_smoke_artifacts_manifest_and_val_summary(smoke_run_dir: Path) -> None:
    expected = (
        "manifest.json",
        "dev_pilot_summary.json",
        "val_results_summary.json",
        "val_metrics.csv",
        "rolling_oe80_study.json",
        "recalibration_vs_approx.json",
        "counterexample_and_worst_paths.json",
        "explorer_paths.json",
    )
    for fn in expected:
        assert (smoke_run_dir / fn).is_file(), f"Missing artifact {fn}"

    manifest = json.loads((smoke_run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["data_provenance"] == "synthetic_offline_only"
    assert manifest["seeds"] == {"DEV_SEED": DEV_SEED, "VAL_SEED": VAL_SEED, "BOOT_SEED": BOOT_SEED}
    assert manifest["protocol_freeze"]["n_val_frozen"] == 16
    assert manifest["runtime_environment"]["scipy_imported"] is False
    assert manifest["runtime_environment"]["cvxpy_imported"] is False
    assert manifest["headline_decision_state"] in VALID_DECISION_STATES
    assert manifest["runtime_metrics"]["n_full_ssvi_fits"] > 0
    assert manifest["runtime_metrics"]["n_full_cncs_fits"] > 0
    assert manifest["runtime_metrics"]["n_cache_hits"] > 0

    val_sum = json.loads((smoke_run_dir / "val_results_summary.json").read_text(encoding="utf-8"))
    assert set(val_sum["regimes"].keys()) == set(REGIMES)
    for reg in REGIMES:
        for ctr in ("atm_call_63d", "otm_put_63d", "portfolio_3leg"):
            c_obj = val_sum["regimes"][reg][ctr]
            assert "5bps_fee0" in c_obj["cost_grid"]
            assert "5bps_fee1" in c_obj["cost_grid"]
            dec = c_obj["cost_grid"]["5bps_fee0"]["decisions"]["SURFACE_SSVI_TOTAL_DELTA"]
            assert dec["decision_state"] in VALID_DECISION_STATES
            assert "has_crossing" in c_obj["breakeven_half_spread"]

    # R3 counterfactuals and R5 outage fallback diagnostic must be populated
    r3_atm = val_sum["regimes"]["R3_HESTON_SV"]["atm_call_63d"]
    assert "5bps_fee0" in r3_atm["matched_counterfactuals"]
    assert "ssvi_ww_band" in r3_atm["matched_counterfactuals"]["5bps_fee0"]["variants"]
    assert "ssvi_fixed_band" in r3_atm["matched_counterfactuals"]["5bps_fee0"]["variants"]

    r5_diag = val_sum["regimes"]["R5_SPARSE_NOISY_OUTAGE"]["atm_call_63d"]["r5_fallback_diagnostic"]
    assert r5_diag is not None
    assert r5_diag["n_paths"] == 16

    # CSV table populated cleanly
    with (smoke_run_dir / "val_metrics.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    # 5 regimes * 3 contracts * 6 cost configs * 8 policies = 720 rows
    assert len(rows) == 5 * 3 * 6 * 8


def test_rolling_oe80_withheld_and_cache_hits(smoke_run_dir: Path) -> None:
    rolling = json.loads((smoke_run_dir / "rolling_oe80_study.json").read_text(encoding="utf-8"))
    cs = rolling["cache_stats"]
    assert cs["n_full_ssvi_fits"] > 0
    assert cs["n_full_cncs_fits"] > 0
    assert cs["n_cache_hits"] > 0
    for reg in REGIMES:
        robj = rolling["regimes"][reg]
        assert robj["bundles_audited_no_leak"] > 0
        assert "SURFACE_SSVI_TOTAL_DELTA" in robj["policies"]
        assert "CNCS_KNOT_DIAGNOSTIC" in robj["policies"]

    recal = json.loads((smoke_run_dir / "recalibration_vs_approx.json").read_text(encoding="utf-8"))
    assert set(recal["methods"].keys()) >= {
        "full_daily_oe80_ssvi",
        "periodic_5d_oe80_ssvi",
        "fast_observable_wing_smile",
        "bsm_observed_iv_reference",
    }
    assert recal["methods"]["full_daily_oe80_ssvi"]["cache_stats"]["n_full_ssvi_fits"] > 0


def test_independent_reconciliation_of_all_explorer_and_counterexample_exports(smoke_run_dir: Path) -> None:
    exp_doc = json.loads((smoke_run_dir / "explorer_paths.json").read_text(encoding="utf-8"))
    assert exp_doc["all_reconciled_ok"] is True
    assert len(exp_doc["paths"]) >= 5

    for entry in exp_doc["paths"]:
        legs_spec = entry["legs"]
        for pid, pack in entry["policies"].items():
            rec = oe90_validator.reconcile_ledger_export(pack["export"], legs_spec, tol=1e-10)
            assert rec["ok"] is True, f"Reconcile failed for {entry['case_id']}/{pid}: {rec['violations']}"

    ce_doc = json.loads((smoke_run_dir / "counterexample_and_worst_paths.json").read_text(encoding="utf-8"))
    legs_atm = [
        {"leg_id": "atm_c63", "option_type": "call", "strike": 100.0, "expiry": 0.25, "quantity": -1.0, "multiplier": 100.0}
    ]
    for section in ("worst_ssvi_shortfall_path", "better_price_fit_hurts_hedging_counterexample"):
        for k_exp in ("ssvi_export", "bsm_export"):
            rec = oe90_validator.reconcile_ledger_export(ce_doc[section][k_exp], legs_atm, tol=1e-10)
            assert rec["ok"] is True, f"Reconcile failed for {section}/{k_exp}: {rec['violations']}"


def test_deterministic_replay_matches_exported_path_to_1e_12(smoke_run_dir: Path, tmp_path: Path) -> None:
    exp_doc = json.loads((smoke_run_dir / "explorer_paths.json").read_text(encoding="utf-8"))
    entry = exp_doc["paths"][0]
    manifest_path = smoke_run_dir / "manifest.json"
    out_file = tmp_path / "replay_out.json"

    rc = oe90_experiment.main([
        "replay",
        "--manifest", str(manifest_path),
        "--path-id", str(entry["path_id"]),
        "--regime", str(entry["regime"]),
        "--policy", "SURFACE_SSVI_TOTAL_DELTA",
        "--contract", str(entry["contract"]),
        "--half-spread-bps", str(entry["half_spread_bps"]),
        "--fixed-fee", str(entry["fixed_fee_usd"]),
        "--out", str(out_file),
    ])
    assert rc == 0
    rep = json.loads(out_file.read_text(encoding="utf-8"))
    assert rep["reconciliation"]["ok"] is True

    orig = entry["policies"]["SURFACE_SSVI_TOTAL_DELTA"]["export"]
    got = rep["export"]
    assert abs(got["discounted_error_usd"] - orig["discounted_error_usd"]) <= 1e-12
    assert abs(got["final_cash_usd"] - orig["final_cash_usd"]) <= 1e-12
    assert abs(got["total_hedge_cost_usd"] - orig["total_hedge_cost_usd"]) <= 1e-12
    assert len(got["events"]) == len(orig["events"])
    for e_g, e_o in zip(got["events"], orig["events"]):
        assert abs(e_g["shares_post_trade"] - e_o["shares_post_trade"]) <= 1e-12
        assert abs(e_g["cash_post_trade"] - e_o["cash_post_trade"]) <= 1e-12
        assert e_g["decision_status"] == e_o["decision_status"]


def test_explorer_html_offline_zero_urls_privacy_and_valid_json(smoke_run_dir: Path, tmp_path: Path) -> None:
    exp_out = tmp_path / "oe90_explorer"
    rc = oe90_explorer.main(["--data-dir", str(smoke_run_dir), "--out", str(exp_out)])
    assert rc == 0

    html_file = exp_out / "oe90_hedging_explorer.html"
    json_file = exp_out / "oe90_explorer_data.json"
    assert html_file.is_file()
    assert json_file.is_file()

    html_text = html_file.read_text(encoding="utf-8")
    json_text = json_file.read_text(encoding="utf-8")

    # ZERO external URLs and ZERO privacy leaks
    assert not REMOTE_URL_RE.search(html_text), "Explorer HTML must contain ZERO remote URLs"
    assert not REMOTE_URL_RE.search(json_text), "Explorer JSON must contain ZERO remote URLs"
    assert not PRIVACY_RE.search(html_text), "Explorer HTML contains private path/email pattern"
    assert not PRIVACY_RE.search(json_text), "Explorer JSON contains private path/email pattern"

    # Provenance banner & Okabe-Ito palette present
    assert "SYNTHETIC OFFLINE DATA" in html_text
    assert "#0072B2" in html_text and "#D55E00" in html_text and "#E69F00" in html_text

    # Valid embedded JSON matches standalone JSON file
    m = re.search(
        r'<script id="oe90-explorer-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert m is not None
    embedded: Dict[str, Any] = json.loads(m.group(1))
    standalone: Dict[str, Any] = json.loads(json_text)
    assert embedded["has_data"] is True
    assert embedded["data_provenance"] == "synthetic_offline_only"
    assert embedded["manifest"]["config_name"] == "smoke"
    assert embedded["schema_version"] == standalone["schema_version"]
    assert any(lk["name"] == "manifest.json" and lk["present"] for lk in embedded["artifact_links"])


def test_explorer_empty_state_html(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    exp_out = tmp_path / "oe90_explorer_empty"
    res = oe90_explorer.generate_explorer(missing_dir, exp_out)
    assert res["has_data"] is False

    html_text = (exp_out / "oe90_hedging_explorer.html").read_text(encoding="utf-8")
    assert "SYNTHETIC OFFLINE DATA" in html_text
    assert "OE-90 Experiment Data Missing or Incomplete" in html_text
    assert not REMOTE_URL_RE.search(html_text)
    assert not PRIVACY_RE.search(html_text)


def test_bootstrap_seed_invariant_across_pythonhashseed() -> None:
    """IMPL D3: oe90_experiment uses deterministic SHA-256 seeds (no built-in hash() dependence)."""
    import os
    import subprocess
    import sys

    src = Path(oe90_experiment.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hash":
            raise AssertionError("oe90_experiment.py must not call built-in hash() for deterministic seeding")

    snippet = (
        "import hashlib, json; "
        "from qtlab_research import oe90_experiment as e; "
        "s = e.BOOT_SEED + (int.from_bytes(hashlib.sha256(b'R3_HESTON_SV|atm_call_63d|5bps_fee0|SURFACE_SSVI_TOTAL_DELTA').digest()[:4], 'big') % 100000); "
        "r = e.paired_bootstrap_rmse_test([10.0, -25.0, 40.0, -15.0], [8.0, -20.0, 35.0, -12.0], n_bootstrap=500, seed=s); "
        "print(json.dumps({'seed': s, 'ci': r['paired_rel_rmse_reduction_ci95'], 'p': r['p_value_raw']}, sort_keys=True))"
    )
    outputs = []
    for hseed in ("1", "42"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hseed
        out = subprocess.check_output([sys.executable, "-B", "-c", snippet], env=env, text=True).strip()
        outputs.append(out)
    assert outputs[0] == outputs[1], f"Bootstrap output differed across PYTHONHASHSEED: {outputs}"


def test_reconciliation_residuals_and_r5_coverage_guard_semantics(smoke_run_dir: Path, tmp_path: Path) -> None:
    """IMPL D4 & DOM minor: real recomputed residuals exported (no fake 0.0) and R5 coverage_guard_ok is None."""
    exp_doc = json.loads((smoke_run_dir / "explorer_paths.json").read_text(encoding="utf-8"))
    found_nonzero = False
    for entry in exp_doc["paths"]:
        legs_spec = entry["legs"]
        for pid, pack in entry["policies"].items():
            rec_info = pack["reconciliation"]
            assert rec_info["ok"] is True
            assert "max_step_residual_usd" in rec_info
            assert "discounted_telescoping_residual_usd" in rec_info
            assert rec_info["max_step_residual_usd"] is not None
            assert rec_info["discounted_telescoping_residual_usd"] is not None
            recheck = oe90_validator.reconcile_ledger_export(pack["export"], legs_spec, tol=1e-10)
            assert rec_info["max_step_residual_usd"] == pytest.approx(
                recheck["recomputed"]["max_step_residual_usd"], abs=1e-15
            )
            assert rec_info["discounted_telescoping_residual_usd"] == pytest.approx(
                recheck["recomputed"]["discounted_telescoping_residual_usd"], abs=1e-15
            )
            if rec_info["max_step_residual_usd"] > 0.0 or rec_info["discounted_telescoping_residual_usd"] > 0.0:
                found_nonzero = True
    assert found_nonzero, "Expected non-zero floating-point reconciliation residual in exported paths (not fake 0.0)"

    # Also verify replay_path populates real recomputed residuals
    entry0 = exp_doc["paths"][0]
    rep = oe90_experiment.replay_path(
        smoke_run_dir / "manifest.json",
        entry0["path_id"],
        entry0["regime"],
        "SURFACE_SSVI_TOTAL_DELTA",
        contract=entry0["contract"],
        half_spread_bps=entry0["half_spread_bps"],
        fixed_fee=entry0["fixed_fee_usd"],
    )
    assert rep["reconciliation"]["ok"] is True
    assert "max_step_residual_usd" in rep["reconciliation"]
    assert "discounted_telescoping_residual_usd" in rep["reconciliation"]
    assert rep["reconciliation"]["max_step_residual_usd"] is not None

    # DOM minor: R5 must report coverage_guard_enforced=False and coverage_guard_ok=None
    val_sum = json.loads((smoke_run_dir / "val_results_summary.json").read_text(encoding="utf-8"))
    r5_dec = val_sum["regimes"]["R5_SPARSE_NOISY_OUTAGE"]["atm_call_63d"]["cost_grid"]["5bps_fee0"]["decisions"]["SURFACE_SSVI_TOTAL_DELTA"]
    assert r5_dec["coverage_guard_enforced"] is False
    assert r5_dec["coverage_guard_ok"] is None

    r3_dec = val_sum["regimes"]["R3_HESTON_SV"]["atm_call_63d"]["cost_grid"]["5bps_fee0"]["decisions"]["SURFACE_SSVI_TOTAL_DELTA"]
    assert r3_dec["coverage_guard_enforced"] is True
    assert isinstance(r3_dec["coverage_guard_ok"], bool)
