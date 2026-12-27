"""Tests for ``BatchPricerBridge`` (append-only extension in ``pricer_bridge.py``) and the M2A stub reference."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from qtlab_research import m2a_fixture as fx
from qtlab_research import pricer_bridge as pb

GOLDEN_ARGS = ("call", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2)
GOLDEN_PRICE = 10.450583572185565
V1_ARGS = ("put", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2)
V1_PRICE_500 = 6.091294261529497
V1_VEGA_500 = 0.3749116472606344


def write_script(tmp_path: Path, body: str, name: str = "fake_batch.py") -> str:
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    return str(p)


@pytest.fixture()
def batch_stub_script(tmp_path: Path) -> str:
    """Real ``*.py`` subprocess CLI backed by ``m2a_fixture.stub_cli_main``."""
    repo_python = str(Path(__file__).resolve().parents[1])
    return write_script(
        tmp_path,
        f"import sys\nsys.path.insert(0, {repo_python!r})\n"
        "from qtlab_research.m2a_fixture import stub_cli_main\n"
        "raise SystemExit(stub_cli_main(sys.argv[1:]))\n",
        "m2a_stub_cli.py",
    )


def test_legacy_pricer_bridge_untouched(stub_pricer):
    """Existing ``PricerBridge`` / ``find_pricer_binary`` / ``parse_pricer_json`` behavior is preserved."""
    res = pb.PricerBridge(stub_pricer).price(*GOLDEN_ARGS)
    assert res["ok"] is True and res["price"] == pytest.approx(GOLDEN_PRICE, abs=1e-12)
    assert pb.find_pricer_binary(stub_pricer) == Path(stub_pricer)


def test_batch_bridge_single_subprocess_mixed_requests(batch_stub_script):
    """One ``--batch-stdin`` subprocess serves European price, American price, European IV, and American IV."""
    bridge = pb.BatchPricerBridge(batch_stub_script)
    assert bridge.run([]) == []
    assert bridge.n_subprocesses == 0

    reqs = [
        pb.european_price_request(*GOLDEN_ARGS),
        pb.american_price_request(*V1_ARGS, steps=500),
        pb.american_price_request(*GOLDEN_ARGS, steps=500),
        pb.iv_request("european", "call", 100.0, 100.0, 1.0, 0.05, 0.0, GOLDEN_PRICE),
        pb.iv_request("american", "put", 100.0, 100.0, 1.0, 0.05, 0.0, V1_PRICE_500, steps=500),
        pb.iv_request("american", "put", 100.0, 110.0, 0.5, 0.05, 0.0, 5.0, steps=500),  # SUB_INTRINSIC
    ]
    out = bridge.run(reqs)
    assert bridge.n_subprocesses == 1
    assert len(out) == len(reqs)
    assert [r["line"] for r in out] == [1, 2, 3, 4, 5, 6]
    assert [r["id"] for r in out] == ["0", "1", "2", "3", "4", "5"]

    assert out[0]["price"] == pytest.approx(GOLDEN_PRICE, abs=1e-12)
    assert out[1]["price"] == pytest.approx(V1_PRICE_500, abs=1e-9)
    assert out[1]["early_exercise_premium"] > 0.5
    assert out[2]["early_exercise_premium"] == pytest.approx(0.0, abs=1e-12)

    iv_e = pb.iv_outcome(out[3])
    iv_a = pb.iv_outcome(out[4])
    iv_rej = pb.iv_outcome(out[5])
    assert iv_e["ok"] is True and iv_e["reason_code"] == "OK" and iv_e["iv"] == pytest.approx(0.2, abs=1e-8)
    assert iv_a["ok"] is True and iv_a["reason_code"] == "OK" and iv_a["iv"] == pytest.approx(0.2, abs=1e-7)
    # Non-invertible quote is ok:true with iv:null and reason_code != OK (NOT an ok:false error)
    assert out[5]["ok"] is True and out[5]["iv"] is None
    assert iv_rej["ok"] is False and iv_rej["iv"] is None and iv_rej["reason_code"] == "SUB_INTRINSIC"
    assert bridge.provenance()["n_subprocesses"] == 1


def test_encode_compact_ndjson_and_guards():
    reqs = [pb.european_price_request(*GOLDEN_ARGS), pb.american_price_request(*V1_ARGS, steps=200)]
    payload = pb.BatchPricerBridge.encode(reqs)
    lines = payload.splitlines()
    assert len(lines) == 2 and payload.endswith("\n")
    assert ": " not in lines[0] and ", " not in lines[0]
    assert json.loads(lines[0])["id"] == "0" and json.loads(lines[1])["id"] == "1"

    with pytest.raises(pb.PricerError, match="must not carry an 'id'"):
        pb.BatchPricerBridge.encode([{"id": "custom", **reqs[0]}])
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(pb.PricerError, match="non-finite"):
            pb.BatchPricerBridge.encode([pb.european_price_request("call", bad, 100, 1, 0.05, 0, 0.2)])
    oversized = dict(reqs[0], extra="x" * (pb.BATCH_MAX_LINE_BYTES + 10))
    with pytest.raises(pb.PricerError, match="byte batch line limit"):
        pb.BatchPricerBridge.encode([oversized])


def test_request_builders_and_kind_validation():
    with pytest.raises(ValueError, match="exercise"):
        pb.iv_request("bermudan", "call", 100, 100, 1, 0.05, 0, 10.0)
    with pytest.raises(ValueError, match="American"):
        pb.iv_request("european", "call", 100, 100, 1, 0.05, 0, 10.0, steps=500)
    assert pb.request_kind(pb.european_price_request(*GOLDEN_ARGS)) == "european_price"
    assert pb.request_kind(pb.american_price_request(*V1_ARGS)) == "american_price"
    assert pb.request_kind(pb.iv_request("european", "call", 100, 100, 1, 0.05, 0, 10.0)) == "iv"
    with pytest.raises(pb.PricerError, match="mode"):
        pb.request_kind({"mode": "greeks"})
    with pytest.raises(pb.PricerError, match="exercise"):
        pb.request_kind({"mode": "price", "exercise": "asian"})


def test_parse_batch_output_strict_ordering_and_json_errors():
    req0 = pb.european_price_request(*GOLDEN_ARGS)
    req1 = pb.european_price_request("put", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2)
    valid0 = fx.stub_batch_response(json.dumps({"id": "0", **req0}), 1)
    valid1 = fx.stub_batch_response(json.dumps({"id": "1", **req1}), 2)
    assert len(pb.parse_batch_output([req0, req1], json.dumps(valid0) + "\r\n" + json.dumps(valid1) + "\r\n")) == 2

    # Wrong line count (missing line / extra blank line)
    with pytest.raises(pb.PricerError, match="protocol violation"):
        pb.parse_batch_output([req0, req1], json.dumps(valid0) + "\n")
    with pytest.raises(pb.PricerError, match="protocol violation"):
        pb.parse_batch_output([req0], json.dumps(valid0) + "\n\n")

    # Swapped / wrong line or id
    swapped = dict(valid0, line=2)
    with pytest.raises(pb.PricerError, match="response 'line'"):
        pb.parse_batch_output([req0], json.dumps(swapped) + "\n")
    bad_id = dict(valid0, id="9")
    with pytest.raises(pb.PricerError, match="response 'id'"):
        pb.parse_batch_output([req0], json.dumps(bad_id) + "\n")

    # Non-standard JSON constants (NaN / Infinity)
    nan_line = json.dumps(valid0).replace(str(valid0["price"]), "NaN")
    with pytest.raises(pb.PricerError, match="invalid JSON"):
        pb.parse_batch_output([req0], nan_line + "\n")
    inf_line = json.dumps(valid0).replace(str(valid0["price"]), "Infinity")
    with pytest.raises(pb.PricerError, match="invalid JSON"):
        pb.parse_batch_output([req0], inf_line + "\n")

    # Non-object / malformed JSON
    with pytest.raises(pb.PricerError, match="JSON object"):
        pb.parse_batch_output([req0], "[1,2,3]\n")
    with pytest.raises(pb.PricerError, match="invalid JSON"):
        pb.parse_batch_output([req0], "{broken\n")

    # Echoed input mismatch
    bad_echo = json.loads(json.dumps(valid0))
    bad_echo["inputs"]["strike"] = 999.0
    with pytest.raises(pb.PricerError, match="echoed input"):
        pb.parse_batch_output([req0], json.dumps(bad_echo) + "\n")


def test_parse_batch_output_american_and_iv_schema_checks():
    # American price without explicit steps defaults to echoed 500
    req_a = {"mode": "price", "exercise": "american", "type": "put", "spot": 100.0, "strike": 100.0,
             "expiry": 1.0, "rate": 0.05, "dividend": 0.0, "vol": 0.2}
    resp_a = fx.stub_batch_response(json.dumps({"id": "0", **req_a}), 1)
    assert pb.parse_batch_output([req_a], json.dumps(resp_a) + "\n")[0]["inputs"]["steps"] == 500

    # Negative EEP rejected
    bad_eep = dict(resp_a, early_exercise_premium=-1e-9)
    with pytest.raises(pb.PricerError, match="early_exercise_premium"):
        pb.parse_batch_output([req_a], json.dumps(bad_eep) + "\n")

    # Exact-boundary American response with null CRR fields and exercise_time accepted
    exact_a = dict(resp_a, model="exact_boundary", smoothing=None, estimator=None, steps_effective=0,
                   crr_american_price=None, crr_european_price=None, exercise_time=0.0, vega=None)
    assert pb.parse_batch_output([req_a], json.dumps(exact_a) + "\n")[0]["steps_effective"] == 0

    # Every IV reason_code accepted with iv=None; non-null iv on rejected code fails
    req_iv = pb.iv_request("american", "put", 100.0, 100.0, 1.0, 0.05, 0.0, 6.0, steps=500)
    base_iv = fx.stub_batch_response(json.dumps({"id": "0", **req_iv}), 1)
    for code in pb.IV_REASON_CODES:
        if code == "OK":
            continue
        rej = dict(base_iv, iv=None, reason_code=code, iterations=0, residual=None)
        parsed = pb.parse_batch_output([req_iv], json.dumps(rej) + "\n")[0]
        assert parsed["ok"] is True and parsed["iv"] is None and parsed["reason_code"] == code
        bad_rej = dict(rej, iv=0.25)
        with pytest.raises(pb.PricerError, match="requires iv == null"):
            pb.parse_batch_output([req_iv], json.dumps(bad_rej) + "\n")

    # Unknown reason_code / invalid OK iv rejected
    with pytest.raises(pb.PricerError, match="unknown reason_code"):
        pb.parse_batch_output([req_iv], json.dumps(dict(base_iv, reason_code="BOGUS")) + "\n")
    with pytest.raises(pb.PricerError, match="finite positive 'iv'"):
        pb.parse_batch_output([req_iv], json.dumps(dict(base_iv, iv=None)) + "\n")

    # European IV must omit steps in inputs and have steps_effective == None
    req_eiv = pb.iv_request("european", "call", 100.0, 100.0, 1.0, 0.05, 0.0, GOLDEN_PRICE)
    resp_eiv = fx.stub_batch_response(json.dumps({"id": "0", **req_eiv}), 1)
    assert pb.parse_batch_output([req_eiv], json.dumps(resp_eiv) + "\n")[0]["steps_effective"] is None
    with pytest.raises(pb.PricerError, match="steps_effective"):
        pb.parse_batch_output([req_eiv], json.dumps(dict(resp_eiv, steps_effective=500)) + "\n")


def test_per_line_errors_vs_non_invertible_quotes_and_nonzero_exit(batch_stub_script, tmp_path):
    bridge = pb.BatchPricerBridge(batch_stub_script)
    bad_req = pb.european_price_request("call", -5.0, 100.0, 1.0, 0.05, 0.0, 0.2)
    non_inv = pb.iv_request("american", "put", 100.0, 100.0, 1.0, 0.05, 0.0, -1.0, steps=500)

    # Non-invertible quote succeeds with raise_on_error=True
    ok_res = bridge.run([non_inv], raise_on_error=True)
    assert ok_res[0]["ok"] is True and ok_res[0]["iv"] is None and ok_res[0]["reason_code"] == "NONPOSITIVE_PRICE"

    # Bad domain argument returns ok:false -> raises when raise_on_error=True, returned when False
    with pytest.raises(pb.PricerError, match="INVALID_ARGUMENT"):
        bridge.run([bad_req], raise_on_error=True)
    mixed = bridge.run([bad_req, non_inv], raise_on_error=False)
    assert mixed[0]["ok"] is False and mixed[0]["error_code"] == "INVALID_ARGUMENT"
    assert mixed[1]["ok"] is True and mixed[1]["reason_code"] == "NONPOSITIVE_PRICE"
    with pytest.raises(pb.PricerError, match="not an IV response"):
        pb.iv_outcome(mixed[0])

    # Malformed error object raises even with raise_on_error=False
    bad_err = json.dumps({"id": "0", "line": 1, "ok": False, "error_code": "UNKNOWN", "error": "x"}) + "\n"
    with pytest.raises(pb.PricerError, match="malformed error"):
        pb.parse_batch_output([bad_req], bad_err, raise_on_error=False)

    # Subprocess non-zero exit surfaces as PricerError
    crash = write_script(tmp_path, 'import sys; sys.stderr.write("boom"); sys.exit(2)', "crash.py")
    with pytest.raises(pb.PricerError, match="exited with code 2.*boom"):
        pb.BatchPricerBridge(crash).run([pb.european_price_request(*GOLDEN_ARGS)])


def test_stub_reference_matches_spec_vectors_and_iv_rejections():
    """Verify the offline reference stub matches §1.10 V1-V7 and §2.3 IV rejection precedence."""
    from qtlab_research.m2a_vrp_study import SPEC_VECTORS

    for vid, typ, S, K, T, r, q, sig, p500, _pref in SPEC_VECTORS:
        est = fx.american_estimate(typ, S, K, T, r, q, sig, steps=500, with_vega=(vid == "V1"))
        assert est["price"] == pytest.approx(p500, abs=1e-9), vid
        assert est["early_exercise_premium"] >= 0.0
        if vid == "V1":
            assert est["vega"] == pytest.approx(V1_VEGA_500, abs=1e-6)
        if vid in ("V2", "V7"):
            assert est["early_exercise_premium"] == pytest.approx(0.0, abs=1e-12)

    # Rejection precedence vectors (§2.3)
    assert fx.implied_vol("american", "call", 100, 100, 1.0, 0.05, 0.0, float("nan"))["reason_code"] == "NONFINITE_PRICE"
    assert fx.implied_vol("american", "call", 100, 100, 1.0, 0.05, 0.0, 0.0)["reason_code"] == "NONPOSITIVE_PRICE"
    assert fx.implied_vol("american", "call", 100, 100, 0.0, 0.05, 0.0, 1.0)["reason_code"] == "EXPIRED"
    assert fx.implied_vol("american", "put", 100, 110, 0.5, 0.05, 0.0, 9.0)["reason_code"] == "SUB_INTRINSIC"
    assert fx.implied_vol("european", "call", 100, 90, 1.0, 0.05, 0.0, 10.0)["reason_code"] == "BELOW_LOWER_BOUND"
    lb_e = 100.0 - 90.0 * math.exp(-0.05)
    assert fx.implied_vol("european", "call", 100, 90, 1.0, 0.05, 0.0, lb_e)["reason_code"] == "AT_LOWER_BOUND"
    assert fx.implied_vol("european", "put", 100, 110, 1.0, 0.05, 0.0, 110.0)["reason_code"] == "ABOVE_UPPER_BOUND"
    assert fx.implied_vol("european", "put", 100, 100, 1.0, 0.05, 0.0, 100.0 * math.exp(-0.05))["reason_code"] == "AT_UPPER_BOUND"
    p_cap = fx.bsm_eval("call", 100, 100, 7 / 365, 0.0, 0.0, 25.0)["price"]
    assert fx.implied_vol("european", "call", 100, 100, 7 / 365, 0.0, 0.0, p_cap)["reason_code"] == "ABOVE_SIGMA_CAP"
