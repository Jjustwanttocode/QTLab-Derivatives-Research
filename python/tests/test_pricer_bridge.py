"""Python <-> C++ bridge tests using the pure-Python stub CLI plus failure-mode scripts."""

from __future__ import annotations

import json
import sys

import pytest

from qtlab_research import pricer_bridge as pb

GOLDEN_ARGS = ("call", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2)
GOLDEN = {"price": 10.450583572185565, "delta": 0.6368306511756191,
          "gamma": 0.018762017345846895, "vega": 0.3752403469169379}


def script(tmp_path, body: str, name="fake.py") -> str:
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    return str(p)


def test_stub_golden_vector_through_bridge(stub_pricer):
    res = pb.PricerBridge(stub_pricer).price(*GOLDEN_ARGS)
    assert res["ok"] is True and res["vega_unit"] == "per_0.01_vol" and res["warnings"] == []
    for k, v in GOLDEN.items():
        assert res[k] == pytest.approx(v, abs=1e-12)
    assert res["inputs"]["expiry"] == 1.0


def test_full_precision_arguments_roundtrip(stub_pricer):
    t = 30 / 365
    res = pb.PricerBridge(stub_pricer).price("call", 100, 100, t, 0.04, 0.0, 0.123456789012345)
    assert res["inputs"]["expiry"] == t and res["inputs"]["vol"] == 0.123456789012345


def test_nonzero_exit_raises_descriptive_error(stub_pricer):
    with pytest.raises(pb.PricerError) as ei:
        pb.PricerBridge(stub_pricer).price("call", -1.0, 100, 1.0, 0.05, 0.0, 0.2)
    assert "exited with code 2" in str(ei.value) and "--spot" in str(ei.value)


def test_error_json_from_nonzero_exit_includes_message(tmp_path):
    exe = script(tmp_path, 'import sys; print(\'{"ok":false,"error":"vol must be >= 0"}\'); sys.exit(2)')
    with pytest.raises(pb.PricerError, match="vol must be >= 0"):
        pb.PricerBridge(exe).price(*GOLDEN_ARGS)


@pytest.mark.parametrize("stdout", ["not json", "", "{\"ok\":true,\"price\":NaN,\"delta\":0,\"gamma\":0,\"vega\":0,"
                                     "\"vega_unit\":\"per_0.01_vol\",\"warnings\":[]}",
                                    "[1,2]", "{\"ok\":true}"])
def test_invalid_or_incomplete_json_rejected(tmp_path, stdout):
    exe = script(tmp_path, f"import sys; sys.stdout.write({stdout!r})")
    with pytest.raises(pb.PricerError):
        pb.PricerBridge(exe).price(*GOLDEN_ARGS)


def test_wrong_vega_unit_rejected():
    obj = {"ok": True, "price": 1.0, "delta": 0.5, "gamma": 0.1, "vega": 0.2, "vega_unit": "per_1.00_vol", "warnings": []}
    with pytest.raises(pb.PricerError, match="vega_unit"):
        pb.parse_pricer_json(json.dumps(obj))
    obj["vega_unit"] = "per_0.01_vol"
    obj["delta"] = None  # null greeks at kinks are allowed
    assert pb.parse_pricer_json(json.dumps(obj))["delta"] is None
    obj["price"] = None
    with pytest.raises(pb.PricerError, match="price"):
        pb.parse_pricer_json(json.dumps(obj))


def test_missing_binary_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("QTLAB_PRICER_BIN", raising=False)
    with pytest.raises(pb.PricerError, match="not found"):
        pb.find_pricer_binary(tmp_path / "nope.exe")
    monkeypatch.setenv("QTLAB_PRICER_BIN", str(tmp_path / "missing.exe"))
    with pytest.raises(pb.PricerError, match="QTLAB_PRICER_BIN"):
        pb.find_pricer_binary()


def test_discovery_order_explicit_then_env(tmp_path, monkeypatch, stub_pricer):
    other = script(tmp_path, "print('x')", "other.py")
    monkeypatch.setenv("QTLAB_PRICER_BIN", other)
    assert str(pb.find_pricer_binary()) == other
    assert str(pb.find_pricer_binary(stub_pricer)) == stub_pricer  # explicit wins over env
    names = [str(c).replace("\\", "/") for c in pb.candidate_binaries()]
    assert any(n.endswith("build/Release/bsm_pricer_cli.exe") for n in names)
    assert any(n.endswith("build/bsm_pricer_cli") for n in names)
