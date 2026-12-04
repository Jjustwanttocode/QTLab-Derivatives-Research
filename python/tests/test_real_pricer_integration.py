"""Integration tests against the REAL compiled C++17 ``bsm_pricer_cli``.

Skipped locally when the binary is absent; set ``QTLAB_REQUIRE_REAL_PRICER=1`` (done in CI) to make a
missing binary a hard failure.
"""

from __future__ import annotations

import json
import math
import subprocess

import pytest

from qtlab_research.pricer_bridge import PricerBridge, PricerError
from stub_pricer import price as ref_price
from test_demo_m1 import check_demo_output, run_demo

GOLDEN = {"price": 10.450583572185565, "delta": 0.6368306511756191,
          "gamma": 0.018762017345846895, "vega": 0.3752403469169379}
CASES = {
    "A": ("call", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2),
    "A_put": ("put", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2),
    "B": ("call", 100.0, 100.0, 1.0, 0.05, 0.02, 0.2),
    "C": ("call", 110.0, 100.0, 0.5, 0.04, 0.03, 0.25),
    "C_put": ("put", 110.0, 100.0, 0.5, 0.04, 0.03, 0.25),
    "scenario": ("call", 100.0, 100.0, 30 / 365, 0.04, 0.0, 0.1523),
}


def test_real_cli_golden_vector_exact_json(real_pricer):
    proc = subprocess.run([real_pricer, "--type", "call", "--spot", "100", "--strike", "100", "--expiry", "1",
                           "--rate", "0.05", "--dividend", "0", "--vol", "0.2"],
                          capture_output=True, text=True, check=True)
    obj = json.loads(proc.stdout)
    assert obj["vega_unit"] == "per_0.01_vol" and obj["warnings"] == [] and obj["ok"] is True
    for k, v in GOLDEN.items():
        assert obj[k] == pytest.approx(v, abs=1e-12)


@pytest.mark.parametrize("name", list(CASES))
def test_real_cli_matches_python_reference_through_bridge(real_pricer, name):
    typ, s, k, t, r, q, sig = CASES[name]
    got = PricerBridge(real_pricer).price(typ, s, k, t, r, q, sig)
    ref = ref_price(typ, s, k, t, r, q, sig)
    for key in ("price", "delta", "gamma", "vega"):
        assert got[key] == pytest.approx(ref[key], abs=1e-12, rel=1e-12), (name, key)


def test_real_cli_error_exit_surfaces_as_pricer_error(real_pricer):
    with pytest.raises(PricerError, match="exited with code 2"):
        PricerBridge(real_pricer).price("call", -1.0, 100.0, 1.0, 0.05, 0.0, 0.2)
    with pytest.raises(PricerError, match="exited with code 2"):
        PricerBridge(real_pricer).price("call", 100.0, 100.0, 1.0, 0.05, 0.0, -0.1)


def test_real_cli_null_greeks_at_expiry_kink_accepted(real_pricer):
    res = PricerBridge(real_pricer).price("call", 100.0, 100.0, 0.0, 0.05, 0.0, 0.2)
    assert res["delta"] is None and res["gamma"] is None and res["vega"] == 0.0 and res["warnings"]


def test_offline_demo_against_real_cli(capsys, tmp_path, real_pricer):
    rc, out, err = run_demo(capsys, tmp_path, real_pricer)
    check_demo_output(rc, out, err, tmp_path)
    assert math.isfinite(json.loads((tmp_path / "demo_m1_results.json").read_text())["vega_vs_exact"]["vomma"])
