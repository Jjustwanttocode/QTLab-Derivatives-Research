"""Integrated demo tests: offline fixture + stub CLI (always) and the real C++ binary (integration)."""

from __future__ import annotations

import json
import math

import pytest

from qtlab_research import demo_m1
from qtlab_research.pricer_bridge import PricerBridge
from stub_pricer import price as ref_price


def run_demo(capsys, tmp_path, pricer):
    rc = demo_m1.main(["--offline-fixture", "--pricer-bin", pricer, "--output-dir", str(tmp_path)])
    out = capsys.readouterr()
    return rc, out.out, out.err


def check_demo_output(rc, out, err, tmp_path, abs_tol_ref=1e-12):
    assert rc == 0, err
    assert "=== Theoretical Scenario Values ===" in out
    assert "=== Retrospective Evaluation" in out
    assert "offline_fixture" in out
    # sigma_real is only ever discussed after the Retrospective header
    head, _, retro = out.partition("=== Retrospective Evaluation")
    assert "sigma_real_20d (next 20" in retro and "sigma_real_20d (next 20" not in head
    assert "call price at sigma_real" in retro and "call price at sigma_real" not in head
    for col in ("forecast_date", "estimator", "vol_pct", "call_price", "delta", "gamma", "vega"):
        assert col in head
    assert "2025-12-31" in head

    res = json.loads((tmp_path / "demo_m1_results.json").read_text())
    assert res["forecast_date"] == "2025-12-31"
    tsv = res["theoretical_scenario_values"]
    c = res["contract"]
    assert (c["type"], c["spot"], c["strike"], c["rate"], c["dividend"]) == ("call", 100.0, 100.0, 0.04, 0.0)
    assert c["expiry"] == 30 / 365
    for name in ("sigma_20d", "sigma_60d"):
        vol = tsv[name]["vol_pct"] / 100
        ref = ref_price("call", 100.0, 100.0, 30 / 365, 0.04, 0.0, vol)
        for k in ("price", "delta", "gamma", "vega"):
            assert tsv[name][k] == pytest.approx(ref[k], abs=abs_tol_ref)
    g = res["vega_vs_exact"]
    assert g["delta_C_exact"] == pytest.approx(tsv["sigma_20d"]["price"] - tsv["sigma_60d"]["price"], abs=1e-14)
    s20, s60 = tsv["sigma_20d"]["vol_pct"], tsv["sigma_60d"]["vol_pct"]
    assert g["delta_C_vega_first_order"] == pytest.approx(tsv["sigma_60d"]["vega"] * (s20 - s60), abs=1e-14)
    assert g["residual_exact_minus_vega"] == pytest.approx(g["delta_C_exact"] - g["delta_C_vega_first_order"], abs=1e-14)
    # ATM short-dated: vega approximation is close; Vomma term has the right sign and magnitude
    assert abs(g["residual_exact_minus_vega"]) < 0.1 * abs(g["delta_C_exact"])
    assert abs(g["third_order_and_higher_remainder"]) < abs(g["second_order_half_vomma_dsigma2"])
    assert math.copysign(1, g["residual_exact_minus_vega"]) == math.copysign(1, g["second_order_half_vomma_dsigma2"])


def test_offline_demo_with_stub_cli(capsys, tmp_path, stub_pricer):
    rc, out, err = run_demo(capsys, tmp_path, stub_pricer)
    check_demo_output(rc, out, err, tmp_path)
    assert "SOURCE = offline_fixture" in out and "SYNTHETIC" in out


def test_demo_fails_cleanly_without_pricer(capsys, tmp_path, monkeypatch):
    monkeypatch.delenv("QTLAB_PRICER_BIN", raising=False)
    rc = demo_m1.main(["--offline-fixture", "--pricer-bin", str(tmp_path / "missing.exe"),
                       "--output-dir", str(tmp_path)])
    assert rc == 3 and "ERROR (pricer)" in capsys.readouterr().err


def test_demo_reports_pricer_failure(capsys, tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import sys; print('garbage'); sys.exit(0)")
    rc = demo_m1.main(["--offline-fixture", "--pricer-bin", str(bad), "--output-dir", str(tmp_path / "o")])
    assert rc == 3 and "invalid JSON" in capsys.readouterr().err


def test_scenario_uses_last_eligible_date_and_sigma_inputs(tmp_path, stub_pricer, fixture_market):
    from qtlab_research.volatility_study import run_study
    result = run_study(fixture_market)
    sc = demo_m1.compute_scenario(result.summary, PricerBridge(stub_pricer))
    last = result.summary["last_eligible_forecast"]
    assert sc["forecast_date"] == last["forecast_date"] == "2025-12-31"
    assert sc["theoretical_scenario_values"]["sigma_20d"]["vol_pct"] == pytest.approx(100 * last["sigma_hat_20d"])
    assert sc["theoretical_scenario_values"]["sigma_60d"]["vol_pct"] == pytest.approx(100 * last["sigma_hat_60d"])
    assert sc["retrospective_evaluation"]["sigma_real_20d_pct"] == pytest.approx(100 * last["sigma_real_20d"])
    # theoretical section must not contain the realised vol
    assert "sigma_real_20d" not in json.dumps(sc["theoretical_scenario_values"])
