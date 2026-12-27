"""OE-11: open-pipe batch framing, hardened bridge validation, ``PersistentPricerBridge`` and fixture alignment.

Real-binary tests use the ``real_pricer`` fixture (hard failure under ``QTLAB_REQUIRE_REAL_PRICER=1``); every other
test is pure Python (hand-built replies or tiny fake ``*.py`` pricers) and always runs.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from qtlab_research import m2a_fixture as fx
from qtlab_research import pricer_bridge as pb

EURO = dict(type="put", spot=100.0, strike=100.0, expiry=1.0, rate=0.05, dividend=0.0, vol=0.2)
EURO_PRICE = 5.573526022256971          # BSM put, S=K=100, T=1, r=5%, q=0, sigma=20%
AMER_PRICE_500 = 6.091294261529497      # CRR American put at N=500 (docs/m2a_spec.md V1)
MAX_LINE = 65536


# ----------------------------------------------------------------------------------------------------------------
# Raw interactive client (open pipes, reply read in a thread so a hung binary fails the test instead of hanging it)
# ----------------------------------------------------------------------------------------------------------------
class Interactive:
    def __init__(self, binary: str):
        self.proc = subprocess.Popen([binary, "--batch-stdin"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL)
        self.replies: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        while True:
            raw = self.proc.stdout.readline()
            self.replies.put(raw or None)
            if not raw:
                return

    def send(self, data: bytes) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def recv(self, timeout: float = 2.0) -> Dict[str, Any]:
        raw = self.replies.get(timeout=timeout)       # queue.Empty => no reply before EOF within `timeout`
        assert raw is not None, "binary closed stdout"
        assert raw.endswith(b"\n") and not raw.endswith(b"\r\n"), "NDJSON replies end in a bare LF"
        return json.loads(raw)

    def finish(self) -> int:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        code = self.proc.wait(timeout=10)
        self.thread.join(timeout=5)
        assert self.proc.stdout is not None
        self.proc.stdout.close()
        return code

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)


@pytest.fixture()
def interactive(real_pricer):
    c = Interactive(real_pricer)
    try:
        yield c
    finally:
        c.kill()
        if c.proc.stdin and not c.proc.stdin.closed:
            try:
                c.proc.stdin.close()
            except OSError:
                pass
        if c.proc.stdout:
            c.proc.stdout.close()


def req_line(i: Any, **extra: Any) -> bytes:
    return (json.dumps({"id": str(i), **EURO, **extra}, separators=(",", ":")) + "\n").encode()


def padded_request(total_bytes: int, id_: str = "pad") -> bytes:
    """A valid request line whose body (excluding the terminator) is EXACTLY ``total_bytes`` bytes (JSON whitespace)."""
    body = json.dumps({"id": id_, **EURO}, separators=(",", ":"))
    pad = total_bytes - len(body)
    assert pad >= 0
    return (body[:-1] + " " * pad + "}").encode()


# ----------------------------------------------------------------------------------------------------------------
# 1. open-pipe framing of the real binary
# ----------------------------------------------------------------------------------------------------------------
def test_open_pipe_reply_arrives_before_eof(interactive):
    interactive.send(req_line(0))
    reply = interactive.recv(timeout=2.0)                 # stdin is still open: the reply must not wait for EOF
    assert reply["ok"] is True and reply["id"] == "0" and reply["line"] == 1
    assert reply["price"] == pytest.approx(EURO_PRICE, abs=1e-12)
    assert interactive.finish() == 0


def test_interactive_client_waits_for_each_reply_before_next_line(interactive):
    for i in range(6):
        interactive.send(req_line(i, strike=90.0 + 4 * i))
        reply = interactive.recv(timeout=2.0)
        assert reply["ok"] is True and reply["id"] == str(i) and reply["line"] == i + 1
        assert reply["inputs"]["strike"] == 90.0 + 4 * i
    assert interactive.finish() == 0


def test_partial_line_waits_then_replies_as_soon_as_newline_arrives(interactive):
    line = req_line(0)
    interactive.send(line[:25])
    with pytest.raises(queue.Empty):
        interactive.recv(timeout=0.4)                      # nothing to answer yet
    interactive.send(line[25:])
    assert interactive.recv(timeout=2.0)["ok"] is True
    assert interactive.finish() == 0


def test_two_valid_requests_around_a_malformed_line(interactive):
    interactive.send(req_line(0))
    assert interactive.recv()["ok"] is True
    interactive.send(b"{not json\n")
    bad = interactive.recv()
    assert bad["ok"] is False and bad["error_code"] == "INVALID_REQUEST" and bad["line"] == 2 and bad["id"] is None
    interactive.send(req_line(2))
    good = interactive.recv()
    assert good["ok"] is True and good["id"] == "2" and good["line"] == 3
    assert interactive.finish() == 0


def test_crlf_framing_on_open_pipe(interactive):
    interactive.send(req_line(0)[:-1] + b"\r\n")
    r0 = interactive.recv()
    assert r0["ok"] is True and r0["id"] == "0"
    interactive.send(b"\r\n")                              # blank CRLF line is an error but keeps framing intact
    blank = interactive.recv()
    assert blank["ok"] is False and blank["line"] == 2
    interactive.send(req_line(2)[:-1] + b"\r\n")
    assert interactive.recv()["line"] == 3
    assert interactive.finish() == 0


def test_exact_65536_byte_line_accepted_and_65537_rejected_with_recovery(interactive):
    interactive.send(padded_request(MAX_LINE) + b"\n")
    ok = interactive.recv()
    assert ok["ok"] is True and ok["id"] == "pad" and ok["line"] == 1
    interactive.send(padded_request(MAX_LINE + 1) + b"\n")
    over = interactive.recv()
    assert over["ok"] is False and over["error_code"] == "INVALID_REQUEST" and over["line"] == 2
    assert "65536" in over["error"]
    interactive.send(req_line(3))
    after = interactive.recv()
    assert after["ok"] is True and after["id"] == "3" and after["line"] == 3
    assert interactive.finish() == 0


def test_exact_limit_with_crlf_terminator_is_accepted(interactive):
    interactive.send(padded_request(MAX_LINE) + b"\r\n")
    assert interactive.recv()["ok"] is True
    assert interactive.finish() == 0


def test_oversized_record_recovers_onto_the_next_valid_line(interactive):
    big = b"x" * 300_000                                    # several pipe buffers; sent in chunks, one record
    for i in range(0, len(big), 50_000):
        interactive.send(big[i:i + 50_000])
    interactive.send(b"\n")
    over = interactive.recv(timeout=5.0)
    assert over["ok"] is False and over["error_code"] == "INVALID_REQUEST" and over["line"] == 1
    interactive.send(req_line(1))
    nxt = interactive.recv()
    assert nxt["ok"] is True and nxt["id"] == "1" and nxt["line"] == 2
    assert interactive.finish() == 0


def test_final_line_without_trailing_newline_is_answered_at_eof(interactive):
    interactive.send(req_line(0))
    assert interactive.recv()["ok"] is True
    interactive.send(req_line(1)[:-1])                      # no terminator: nothing to answer until EOF
    with pytest.raises(queue.Empty):
        interactive.recv(timeout=0.4)
    code = interactive.finish()
    last = interactive.recv(timeout=2.0)
    assert last["ok"] is True and last["id"] == "1" and last["line"] == 2
    assert code == 0


def test_whole_batch_via_closed_pipe_unchanged(real_pricer):
    payload = b"".join(req_line(i, strike=95.0 + i) for i in range(4))
    proc = subprocess.run([real_pricer, "--batch-stdin"], input=payload, capture_output=True, timeout=30, check=False)
    assert proc.returncode == 0
    lines = proc.stdout.decode().split("\n")
    assert lines[-1] == "" and len(lines) == 5
    assert [json.loads(x)["line"] for x in lines[:-1]] == [1, 2, 3, 4]


def test_legacy_single_shot_output_byte_for_byte(real_pricer):
    args = ["--type", "put", "--spot", "100", "--strike", "100", "--expiry", "1", "--rate", "0.05", "--dividend", "0",
            "--vol", "0.2"]
    out = subprocess.run([real_pricer, *args], capture_output=True, timeout=30, check=True).stdout.decode()
    assert out.startswith('{"ok":true,"inputs":{"type":"put","spot":100.0,"strike":100.0,"expiry":1.0,"rate":0.05,'
                          '"dividend":0.0,"vol":0.2},"price":5.573526022256971,"delta":')
    assert out.endswith('"vega_unit":"per_0.01_vol","warnings":[]}\r\n') or out.endswith(
        '"vega_unit":"per_0.01_vol","warnings":[]}\n')
    assert "mode" not in out and "exercise" not in out


# ----------------------------------------------------------------------------------------------------------------
# 2. bridge hardening (pure Python)
# ----------------------------------------------------------------------------------------------------------------
def _resp(req: Dict[str, Any], i: int = 0) -> Dict[str, Any]:
    return fx.stub_batch_response(json.dumps({"id": str(i), **req}), i + 1)


def _parse(req: Dict[str, Any], obj: Dict[str, Any]) -> Any:
    return pb.parse_batch_output([req], json.dumps(obj) + "\n")


def test_swapped_american_reply_to_european_request_is_rejected():
    euro = pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2)
    amer = pb.american_price_request("put", 100, 100, 1, 0.05, 0, 0.2, steps=500)
    good = _resp(euro)
    assert _parse(euro, good)[0]["price"] == pytest.approx(EURO_PRICE, abs=1e-12)
    swapped = _resp(amer)                                   # the American answer to the same economic inputs
    with pytest.raises(pb.PricerError, match="swapped|mode/exercise"):
        _parse(euro, swapped)
    # mode/exercise stripped but American-only fields remain: still a swap
    stripped = {k: v for k, v in swapped.items() if k not in ("mode", "exercise")}
    stripped["inputs"] = {k: v for k, v in swapped["inputs"].items() if k != "steps"}
    with pytest.raises(pb.PricerError, match="American/IV-only"):
        _parse(euro, stripped)
    # IV reply to a European price request
    iv = _resp(pb.iv_request("european", "put", 100, 100, 1, 0.05, 0, EURO_PRICE))
    with pytest.raises(pb.PricerError):
        _parse(euro, iv)
    for key in ("early_exercise_premium", "crr_american_price", "reason_code", "iv"):
        with pytest.raises(pb.PricerError, match="American/IV-only"):
            _parse(euro, dict(good, **{key: 1.0}))


def test_valid_legacy_european_responses_without_mode_or_exercise_still_accepted():
    euro = pb.european_price_request("call", 100, 100, 1, 0.05, 0, 0.2)
    good = _resp(euro)
    assert "mode" not in good and "exercise" not in good
    assert _parse(euro, good)[0]["ok"] is True
    explicit = dict(good, mode="price", exercise="european")        # explicit-but-correct style fields are fine
    assert _parse(euro, explicit)[0]["ok"] is True


@pytest.mark.parametrize("bad", [500.9, 500.0, True, False, "500", None, float("nan"), [500]])
def test_non_integer_steps_rejected_by_builders_and_request_kind(bad):
    with pytest.raises(ValueError, match="steps must be an integer"):
        pb.american_price_request("put", 100, 100, 1, 0.05, 0, 0.2, steps=bad)
    if bad is not None:                                     # iv_request(steps=None) means "use the binary default"
        with pytest.raises(ValueError, match="steps must be an integer"):
            pb.iv_request("american", "put", 100, 100, 1, 0.05, 0, 5.0, steps=bad)
    hand_built = {"mode": "price", "exercise": "american", "type": "put", "spot": 100.0, "strike": 100.0,
                  "expiry": 1.0, "rate": 0.05, "dividend": 0.0, "vol": 0.2, "steps": bad}
    with pytest.raises(ValueError, match="steps must be an integer"):
        pb.request_kind(hand_built)


def test_integer_steps_accepted_including_numpy_integers():
    np = pytest.importorskip("numpy")
    assert pb.american_price_request("put", 100, 100, 1, 0.05, 0, 0.2, steps=np.int64(200))["steps"] == 200
    assert isinstance(pb.american_price_request("put", 100, 100, 1, 0.05, 0, 0.2, steps=np.int64(200))["steps"], int)
    assert pb.iv_request("american", "put", 100, 100, 1, 0.05, 0, 5.0, steps=1000)["steps"] == 1000
    assert pb.iv_request("american", "put", 100, 100, 1, 0.05, 0, 5.0)["exercise"] == "american"


def test_response_steps_must_be_true_integers():
    amer = pb.american_price_request("put", 100, 100, 1, 0.05, 0, 0.2, steps=500)
    good = _resp(amer)
    assert _parse(amer, good)[0]["inputs"]["steps"] == 500
    for bad in (500.9, 500.0, True, "500"):
        broken = json.loads(json.dumps(good))
        broken["inputs"]["steps"] = bad
        with pytest.raises(pb.PricerError, match="echoed steps"):
            _parse(amer, broken)
    for bad in (500.9, True, -1):
        with pytest.raises(pb.PricerError, match="steps_effective"):
            _parse(amer, dict(good, steps_effective=bad))


def test_inconsistent_american_premium_fields_rejected():
    amer = pb.american_price_request("put", 100, 100, 1, 0.05, 0, 0.2, steps=500)
    good = _resp(amer)
    assert _parse(amer, good)[0]["price"] == pytest.approx(AMER_PRICE_500, abs=1e-12)
    # premium that is not price - bsm
    with pytest.raises(pb.PricerError, match="inconsistent premium"):
        _parse(amer, dict(good, early_exercise_premium=good["early_exercise_premium"] + 1e-6))
    # price below intrinsic (premium kept consistent so only the intrinsic rule fires)
    deep = pb.american_price_request("put", 80, 100, 1, 0.05, 0, 0.2, steps=500)
    g2 = _resp(deep)
    low = dict(g2, price=g2["intrinsic"] - 1e-3, early_exercise_premium=g2["intrinsic"] - 1e-3 - g2["bsm_european_price"])
    with pytest.raises(pb.PricerError, match="intrinsic|< bsm|early_exercise_premium"):
        _parse(deep, low)
    # price below the European value (premium consistently negative)
    below = dict(good, price=good["bsm_european_price"] - 1e-3, early_exercise_premium=-1e-3)
    with pytest.raises(pb.PricerError, match="early_exercise_premium|< bsm"):
        _parse(amer, below)
    # intrinsic that disagrees with the echoed inputs
    with pytest.raises(pb.PricerError, match="intrinsic"):
        _parse(deep, dict(g2, intrinsic=g2["intrinsic"] + 1.0))
    # tolerance helper is the documented 1e-10 * max(1, |x|)
    assert pb.premium_tolerance(0.5) == 1e-10 and pb.premium_tolerance(1e3, 2.0) == pytest.approx(1e-7)


def test_incoherent_iv_brackets_rejected():
    req = pb.iv_request("american", "put", 100, 100, 1, 0.05, 0, AMER_PRICE_500, steps=500)
    good = _resp(req)
    assert good["reason_code"] == "OK" and good["sigma_lo"] <= good["iv"] <= good["sigma_hi"]
    assert _parse(req, good)[0]["reason_code"] == "OK"
    with pytest.raises(pb.PricerError, match="volatility bracket"):
        _parse(req, dict(good, sigma_lo=good["sigma_hi"] + 0.1))
    with pytest.raises(pb.PricerError, match="price bounds"):
        _parse(req, dict(good, lower_bound=good["upper_bound"] + 1.0))
    with pytest.raises(pb.PricerError, match="outside its bracket"):
        _parse(req, dict(good, iv=good["sigma_hi"] + 0.5))
    with pytest.raises(pb.PricerError, match="outside its bracket"):
        _parse(req, dict(good, iv=good["sigma_lo"] * 0.5))
    with pytest.raises(pb.PricerError, match="requires a finite"):
        _parse(req, dict(good, sigma_hi=None))
    # rejected quotes with a coherent bracket stay valid
    rej = dict(good, iv=None, reason_code="ABOVE_SIGMA_CAP", residual=None)
    assert _parse(req, rej)[0]["iv"] is None


def test_out_of_order_ids_and_lines_rejected():
    r0, r1 = pb.european_price_request(**{"option_type": "put", "spot": 100, "strike": 100, "expiry": 1, "rate": 0.05,
                                           "dividend": 0, "vol": 0.2}), pb.european_price_request(
        "put", 100, 105, 1, 0.05, 0, 0.2)
    a, b = _resp(r0, 0), _resp(r1, 1)
    assert len(pb.parse_batch_output([r0, r1], json.dumps(a) + "\n" + json.dumps(b) + "\n")) == 2
    with pytest.raises(pb.PricerError, match="response 'id'|response 'line'"):
        pb.parse_batch_output([r0, r1], json.dumps(b) + "\n" + json.dumps(a) + "\n")
    with pytest.raises(pb.PricerError, match="response 'line'"):
        pb.parse_batch_output([r0, r1], json.dumps(a) + "\n" + json.dumps(dict(b, line=3)) + "\n")


# ----------------------------------------------------------------------------------------------------------------
# 3. fixture alignment: pre-bracket American IV rejections carry steps_effective == null like the real CLI
# ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("price,code", [(float("nan"), "NONFINITE_PRICE"), (-1.0, "NONPOSITIVE_PRICE"),
                                        (1.0, "SUB_INTRINSIC")])
def test_fixture_pre_bracket_american_iv_rejections_have_null_steps_effective(price, code):
    res = fx.implied_vol("american", "put", 80.0, 100.0, 1.0, 0.05, 0.0, price, 500)
    assert res["reason_code"] == code and res["steps_effective"] is None and res["iv"] is None
    line = fx.stub_batch_response(json.dumps({"id": "0", "mode": "iv", "exercise": "american", "type": "put",
                                              "spot": 80.0, "strike": 100.0, "expiry": 1.0, "rate": 0.05,
                                              "dividend": 0.0, "market_price": 1.0, "steps": 500}), 1)
    assert line["ok"] is True and line["steps_effective"] is None


def test_fixture_expired_and_bound_rejections_null_and_ok_case_reports_effective_steps():
    expired = fx.implied_vol("american", "put", 100.0, 100.0, 0.0, 0.05, 0.0, 5.0, 500)
    assert expired["reason_code"] == "EXPIRED" and expired["steps_effective"] is None
    ok = fx.implied_vol("american", "put", 100.0, 100.0, 1.0, 0.05, 0.0, AMER_PRICE_500, 500)
    assert ok["reason_code"] == "OK" and ok["steps_effective"] == 500
    assert fx.implied_vol("european", "put", 100.0, 100.0, 1.0, 0.05, 0.0, EURO_PRICE, 500)["steps_effective"] is None


@pytest.mark.parametrize("req_extra", [dict(price=1.0), dict(price=-1.0), dict(price=1e9)])
def test_real_cli_and_fixture_agree_on_pre_bracket_steps_effective(real_pricer, req_extra):
    base = {"mode": "iv", "exercise": "american", "type": "put", "spot": 80.0, "strike": 100.0, "expiry": 1.0,
            "rate": 0.05, "dividend": 0.0, "market_price": req_extra["price"], "steps": 500}
    with pb.PersistentPricerBridge(real_pricer) as persistent:
        real = persistent.request(base)
    stub = fx.stub_batch_response(json.dumps({"id": "0", **base}), 1)
    assert real["reason_code"] == stub["reason_code"]
    assert real["steps_effective"] == stub["steps_effective"]


# ----------------------------------------------------------------------------------------------------------------
# 4. PersistentPricerBridge against the real binary
# ----------------------------------------------------------------------------------------------------------------
def _mixed_requests() -> List[Dict[str, Any]]:
    return [
        pb.european_price_request("call", 100, 100, 1, 0.05, 0, 0.2),
        pb.american_price_request("put", 100, 100, 1, 0.05, 0, 0.2, steps=500),
        pb.iv_request("european", "put", 100, 100, 1, 0.05, 0, EURO_PRICE),
        pb.iv_request("american", "put", 100, 100, 1, 0.05, 0, AMER_PRICE_500, steps=500),
        pb.iv_request("american", "put", 80, 100, 1, 0.05, 0, 1.0, steps=500),       # SUB_INTRINSIC
        pb.european_price_request("put", 100, 110, 0.5, 0.01, 0.02, 0.35),
    ]


def test_persistent_bridge_matches_batch_bridge_exactly_with_one_process(real_pricer):
    reqs = _mixed_requests()
    batch = pb.BatchPricerBridge(real_pricer).run(reqs)
    with pb.PersistentPricerBridge(real_pricer) as persistent:
        got = persistent.run(reqs)
        assert persistent.n_subprocesses == 1 and persistent.n_requests == len(reqs) and persistent.is_open
        pid = persistent.pid
    assert got == batch
    assert persistent.pid is None and not persistent.is_open
    assert pid is not None


def test_persistent_price_is_a_drop_in_for_the_legacy_bridge(real_pricer):
    legacy = pb.PricerBridge(real_pricer)
    keys = [("call", 100.0, 100.0, 1.0, 0.05, 0.0, 0.2), ("put", 120.0, 100.0, 0.25, 0.03, 0.01, 0.4),
            ("call", 100.0, 100.0, 0.0, 0.05, 0.0, 0.2), ("put", 100.0, 100.0, 1.0, 0.05, 0.0, 0.0)]
    with pb.PersistentPricerBridge(real_pricer) as persistent:
        many = persistent.price_many(keys)
        for key, res in zip(keys, many):
            want = legacy.price(*key)
            for field in ("price", "delta", "gamma", "vega", "vega_unit", "warnings"):
                assert res[field] == want[field], (key, field)
            assert res["inputs"] == want["inputs"]
        assert persistent.provenance()["persistent"] is True


def test_persistent_per_request_error_keeps_bridge_usable_and_ids_sequential(real_pricer):
    with pb.PersistentPricerBridge(real_pricer) as persistent:
        ok1 = persistent.request(pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2))
        with pytest.raises(pb.PricerError, match="INVALID_ARGUMENT"):
            persistent.request(pb.european_price_request("put", -1, 100, 1, 0.05, 0, 0.2))
        bad = persistent.request(pb.european_price_request("put", -1, 100, 1, 0.05, 0, 0.2), raise_on_error=False)
        assert bad["ok"] is False and bad["error_code"] == "INVALID_ARGUMENT" and bad["line"] == 3
        ok2 = persistent.request(pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2))
        assert (ok1["id"], ok1["line"], ok2["id"], ok2["line"]) == ("0", 1, "3", 4)
        assert persistent.is_open


def test_persistent_rejects_invalid_requests_before_sending_and_restarts_cleanly(real_pricer):
    pbr = pb.PersistentPricerBridge(real_pricer)
    with pytest.raises(pb.PricerError, match="not running"):
        pbr.request(pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2))
    with pbr:
        with pytest.raises(ValueError, match="steps must be an integer"):
            pbr.request({"mode": "price", "exercise": "american", "type": "put", "spot": 100.0, "strike": 100.0,
                         "expiry": 1.0, "rate": 0.05, "dividend": 0.0, "vol": 0.2, "steps": 500.9})
        with pytest.raises(pb.PricerError, match="non-finite"):
            pbr.request(pb.european_price_request("put", float("nan"), 100, 1, 0.05, 0, 0.2))
        with pytest.raises(pb.PricerError, match="must not carry an 'id'"):
            pbr.request(dict(pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2), id="x"))
        assert pbr.request(pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2))["id"] == "0"
    pbr.close()                                    # idempotent
    pbr.start()                                    # restart resets ids / lines
    try:
        assert pbr.request(pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2))["line"] == 1
        assert pbr.n_subprocesses == 2
    finally:
        pbr.close()


def test_persistent_close_is_idempotent_and_waits_for_clean_exit(real_pricer):
    pbr = pb.PersistentPricerBridge(real_pricer).start()
    pbr.request(pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2))
    assert pbr.close() == 0
    assert pbr.close() is None
    with pytest.raises(pb.PricerError, match="not running"):
        pbr.request(pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2))


# ----------------------------------------------------------------------------------------------------------------
# 5. failure handling with fake line-oriented pricers (no hang ever)
# ----------------------------------------------------------------------------------------------------------------
def _fake(tmp_path: Path, body: str, name: str = "fake_pricer.py") -> str:
    repo_python = str(Path(__file__).resolve().parents[1])
    script = (f"import sys, json\nsys.path.insert(0, {repo_python!r})\n"
              "from qtlab_research.m2a_fixture import stub_batch_response\n" + body)
    path = tmp_path / name
    path.write_text(script, encoding="utf-8")
    return str(path)


REQ = pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2)


def test_persistent_works_with_a_line_by_line_python_pricer(tmp_path):
    binary = _fake(tmp_path, "for n, raw in enumerate(sys.stdin, 1):\n"
                              "    sys.stdout.write(json.dumps(stub_batch_response(raw, n)) + '\\n'); sys.stdout.flush()\n")
    with pb.PersistentPricerBridge(binary, timeout=30.0) as persistent:
        got = persistent.run([REQ, REQ, REQ])
    assert [g["line"] for g in got] == [1, 2, 3] and got[0]["price"] == pytest.approx(EURO_PRICE, abs=1e-12)


def test_persistent_crash_after_first_reply_raises_without_hanging(tmp_path):
    binary = _fake(tmp_path, "raw = sys.stdin.readline()\n"
                              "sys.stdout.write(json.dumps(stub_batch_response(raw, 1)) + '\\n'); sys.stdout.flush()\n"
                              "sys.stderr.write('boom\\n'); sys.exit(3)\n")
    t0 = time.monotonic()
    with pb.PersistentPricerBridge(binary, timeout=20.0) as persistent:
        assert persistent.request(REQ)["line"] == 1
        with pytest.raises(pb.PricerError, match="crashed|exited|closed its"):
            persistent.request(REQ)
        assert not persistent.is_open
        with pytest.raises(pb.PricerError, match="not running"):
            persistent.request(REQ)
    assert time.monotonic() - t0 < 15.0


def test_persistent_immediate_exit_is_reported_as_broken_pipe(tmp_path):
    binary = _fake(tmp_path, "sys.exit(7)\n")
    with pb.PersistentPricerBridge(binary, timeout=20.0) as persistent:
        time.sleep(0.5)
        with pytest.raises(pb.PricerError, match="exit code 7"):
            persistent.request(REQ)
        assert not persistent.is_open


def test_persistent_silent_pricer_times_out_and_is_killed(tmp_path):
    binary = _fake(tmp_path, "import time\nsys.stdin.readline()\ntime.sleep(60)\n")
    t0 = time.monotonic()
    persistent = pb.PersistentPricerBridge(binary, timeout=0.8).start()
    try:
        with pytest.raises(pb.PricerError, match="did not answer request 0 within"):
            persistent.request(REQ)
        assert time.monotonic() - t0 < 20.0
        assert persistent._proc is not None and persistent._proc.poll() is not None      # killed, not left running
    finally:
        persistent.close()


def test_persistent_detects_swapped_out_of_order_reply(tmp_path):
    binary = _fake(tmp_path, "for n, raw in enumerate(sys.stdin, 1):\n"
                              "    sys.stdout.write(json.dumps(stub_batch_response(raw, n + 1)) + '\\n'); sys.stdout.flush()\n")
    with pb.PersistentPricerBridge(binary, timeout=20.0) as persistent:
        with pytest.raises(pb.PricerError, match="response 'line'"):
            persistent.request(REQ)
        assert not persistent.is_open                      # protocol errors poison the bridge instead of desyncing


def test_persistent_missing_binary_fails_fast():
    with pytest.raises(pb.PricerError, match="not found"):
        pb.PersistentPricerBridge("Z:/definitely/not/here/bsm_pricer_cli.exe")


# ----------------------------------------------------------------------------------------------------------------
# 6. OE-10-WIRE: opt-in ``oe10.v1`` diagnostics through the bridges (real binary)
# ----------------------------------------------------------------------------------------------------------------
NAMED_PRICE = 8.000676238435329            # S=100, K=108, T=1, r=5%, q=0, sigma=10%, N=500 (OE-10 named case)


def _named_iv(diagnostics: bool = False) -> Dict[str, Any]:
    return pb.iv_request("american", "put", 100, 108, 1, 0.05, 0, NAMED_PRICE, steps=500, diagnostics=diagnostics)


def _v1_iv(diagnostics: bool = False) -> Dict[str, Any]:
    return pb.iv_request("american", "put", 100, 100, 1, 0.05, 0, AMER_PRICE_500, steps=500, diagnostics=diagnostics)


def test_iv_request_diagnostics_flag_and_default_payload_unchanged():
    base = pb.iv_request("american", "put", 100, 108, 1, 0.05, 0, NAMED_PRICE, steps=500)
    assert "diagnostics" not in base and pb.iv_request(
        "american", "put", 100, 108, 1, 0.05, 0, NAMED_PRICE, steps=500, diagnostics=False) == base
    on = _named_iv(True)
    assert on == dict(base, diagnostics=True) and pb.request_kind(on) == "iv"
    for bad in ("yes", 1, 0, None, [True]):
        with pytest.raises(ValueError, match="diagnostics must be a bool"):
            pb.iv_request("american", "put", 100, 108, 1, 0.05, 0, NAMED_PRICE, steps=500, diagnostics=bad)
        with pytest.raises(ValueError, match="diagnostics must be a bool"):
            pb.request_kind(dict(base, diagnostics=bad))
    with pytest.raises(ValueError, match="only allowed for IV"):
        pb.request_kind(dict(pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2), diagnostics=True))
    with pytest.raises(ValueError, match="only allowed for IV"):
        pb.request_kind(dict(pb.american_price_request("put", 100, 100, 1, 0.05, 0, 0.2), diagnostics=False))
    # the batch encoder sends the key only when it was asked for
    assert '"diagnostics"' not in pb.BatchPricerBridge.encode([base]) and '"diagnostics":true' in pb.BatchPricerBridge.encode([on])


@pytest.fixture(scope="module")
def diag_replies(real_pricer):
    """Real-binary replies: (named, v1, european, sub_intrinsic) each as (legacy reply, diagnostics reply)."""
    eu = pb.iv_request("european", "put", 100, 100, 1, 0.05, 0, EURO_PRICE)
    eu_d = dict(eu, diagnostics=True)
    sub = pb.iv_request("american", "put", 80, 100, 1, 0.05, 0, 1.0, steps=500)
    sub_d = dict(sub, diagnostics=True)
    reqs = [_named_iv(False), _named_iv(True), _v1_iv(False), _v1_iv(True), eu, eu_d, sub, sub_d]
    got = pb.BatchPricerBridge(real_pricer).run(reqs)
    return {"named": (got[0], got[1]), "v1": (got[2], got[3]), "euro": (got[4], got[5]), "sub": (got[6], got[7]),
            "reqs": reqs}


def test_real_binary_diagnostics_named_case_and_controls_via_batch_bridge(diag_replies):
    legacy, diag = diag_replies["named"]
    d = diag["diagnostics"]
    assert d["version"] == "oe10.v1" and d["identifiability"] == "unidentified"
    assert "EXERCISE_REGION" in d["flags"] and "GRID_UNSTABLE" in d["flags"] and d["exercise_region_at_iv"] is True
    assert "diagnostics" not in legacy
    # the legacy reply is reproduced byte-for-byte (same dict) with exactly one appended key
    assert {k: v for k, v in diag.items() if k not in ("diagnostics", "id", "line")} == \
           {k: v for k, v in legacy.items() if k not in ("id", "line")}
    assert list(diag)[-1] == "diagnostics"
    assert diag_replies["v1"][1]["diagnostics"]["identifiability"] == "reliable" and \
           diag_replies["v1"][1]["diagnostics"]["flags"] == []
    out = pb.iv_outcome(diag)
    assert out["diagnostics"] is d and out["iv"] == legacy["iv"]
    assert "diagnostics" not in pb.iv_outcome(legacy)


def test_real_binary_diagnostics_european_and_not_applicable(diag_replies):
    eu = diag_replies["euro"][1]["diagnostics"]
    assert eu["identifiability"] in ("reliable", "weak") and eu["exercise_region_at_iv"] is None
    assert eu["cv_shift_at_iv"] is None and eu["iv_refined"] is None and eu["iv_refined_steps"] is None
    sub_legacy, sub = diag_replies["sub"]
    assert sub_legacy["reason_code"] == "SUB_INTRINSIC" and sub["reason_code"] == "SUB_INTRINSIC"
    na = sub["diagnostics"]
    assert na["identifiability"] == "not_applicable" and na["flags"] == []
    assert all(na[k] is None for k in pb._DIAG_KEYS[3:])


def test_persistent_and_batch_bridges_return_identical_diagnostics(real_pricer, diag_replies):
    with pb.PersistentPricerBridge(real_pricer) as persistent:
        got = persistent.run(diag_replies["reqs"])
    batch = pb.BatchPricerBridge(real_pricer).run(diag_replies["reqs"])
    assert got == batch
    assert got[1]["diagnostics"]["identifiability"] == "unidentified"
    assert got[3]["diagnostics"]["identifiability"] == "reliable"


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.pop("fd_vega_at_iv"), "keys differ"),
    (lambda d: d.update(extra=1), "keys differ"),
    (lambda d: d.update(version="oe10.v2"), "version"),
    (lambda d: d.update(identifiability="maybe"), "unknown identifiability"),
    (lambda d: d.update(identifiability="reliable"), "inconsistent with flags"),
    (lambda d: d.update(identifiability="not_applicable"), "inconsistent with the legacy reason_code"),
    (lambda d: d.update(flags="EXERCISE_REGION"), "flags must be a list"),
    (lambda d: d.update(flags=["EXERCISE_REGION", "EXERCISE_REGION"]), "unique known"),
    (lambda d: d.update(flags=["NOT_A_FLAG"]), "unique known"),
    (lambda d: d.update(flags=[1]), "list of strings"),
    (lambda d: d.update(time_value=float("inf")), None),
    (lambda d: d.update(time_value="0.1"), "finite number"),
    (lambda d: d.update(scan_roots_spread=-1.0), "finite number >= 0.0"),
    (lambda d: d.update(iv_refined_steps=1000.0), "positive integer"),
    (lambda d: d.update(iv_refined_reason="BOGUS"), "iv_refined_reason"),
    (lambda d: d.update(scan_sign_changes=-1), "scan_sign_changes"),
    (lambda d: d.update(scan_root_brackets=[[0.2, 0.1]]), "malformed scan root bracket"),
    (lambda d: d.update(scan_root_brackets=[[0.1, 0.2]] * 9), "at most 8"),
    (lambda d: d.update(slope_min=1.0, slope_max=0.5), "slope_min"),
    (lambda d: d.update(slopes_per_volpt={"h_1e-4": 1.0}), "slopes_per_volpt"),
    (lambda d: d["iv_interval"].update(iv_minus=0.1), "inconsistent with reason"),
    (lambda d: d["iv_interval"].update(reason_plus="BOGUS"), "unknown iv_interval"),
    (lambda d: d["iv_interval"].pop("delta"), "malformed 'iv_interval'"),
    (lambda d: d.update(exercise_region_at_iv="yes"), "exercise_region_at_iv"),
])
def test_malformed_diagnostics_responses_rejected(diag_replies, mutate, match):
    req = diag_replies["reqs"][1]
    good = json.loads(json.dumps(diag_replies["named"][1]))
    assert pb.parse_batch_line(1, req, json.dumps(good))["diagnostics"]["identifiability"] == "unidentified"  # control
    bad = json.loads(json.dumps(good))
    mutate(bad["diagnostics"])
    text = json.dumps(bad, allow_nan=True)
    with pytest.raises(pb.PricerError, match=match) if match else pytest.raises(pb.PricerError):
        pb.parse_batch_line(1, req, text)


def test_diagnostics_presence_must_match_the_request(diag_replies):
    req_plain, req_diag = diag_replies["reqs"][0], diag_replies["reqs"][1]
    legacy, diag = diag_replies["named"]
    assert pb.parse_batch_line(0, req_plain, json.dumps(legacy))["ok"] is True
    with pytest.raises(pb.PricerError, match="unexpected 'diagnostics'"):
        pb.parse_batch_line(1, req_plain, json.dumps(diag))          # legacy strictness: key not asked for
    with pytest.raises(pb.PricerError, match="no 'diagnostics'"):
        pb.parse_batch_line(0, req_diag, json.dumps(legacy))         # asked for but missing
    # diagnostics on non-IV replies are rejected wherever they appear
    euro = pb.european_price_request("put", 100, 100, 1, 0.05, 0, 0.2)
    amer = pb.american_price_request("put", 100, 100, 1, 0.05, 0, 0.2, steps=500)
    for req in (euro, amer):
        with pytest.raises(pb.PricerError, match="diagnostics"):
            pb.parse_batch_line(0, req, json.dumps(dict(_resp(req), diagnostics=diag["diagnostics"])))


def test_not_applicable_requires_a_non_ok_legacy_reason_and_vice_versa(diag_replies):
    req = diag_replies["reqs"][7]
    sub = json.loads(json.dumps(diag_replies["sub"][1]))
    assert pb.parse_batch_line(7, req, json.dumps(sub))["diagnostics"]["identifiability"] == "not_applicable"
    leaked = json.loads(json.dumps(sub))
    leaked["diagnostics"]["time_value"] = 0.1
    with pytest.raises(pb.PricerError, match="null D-fields"):
        pb.parse_batch_line(7, req, json.dumps(leaked))
    flagged = json.loads(json.dumps(sub))
    flagged["diagnostics"]["flags"] = ["LOW_VEGA"]
    with pytest.raises(pb.PricerError, match="inconsistent with flags"):
        pb.parse_batch_line(7, req, json.dumps(flagged))
    ok_req, ok_reply = diag_replies["reqs"][3], json.loads(json.dumps(diag_replies["v1"][1]))
    ok_reply["diagnostics"] = sub["diagnostics"]                      # not_applicable on an OK legacy reply
    with pytest.raises(pb.PricerError, match="inconsistent with the legacy reason_code"):
        pb.parse_batch_line(3, ok_req, json.dumps(ok_reply))

def test_zero_tolerance_below_bsm_and_below_intrinsic_rejected():
    """OE-11-CORR-R1: a ``-tol`` slack used to mask violations in [bound - tol, bound); the bounds are now strict."""
    amer = pb.american_price_request("put", 100, 100, 1, 0.05, 0, 0.2, steps=500)
    good = _resp(amer)
    tol = pb.premium_tolerance(good["price"], good["bsm_european_price"], good["early_exercise_premium"],
                               good["intrinsic"])
    # price below the European value by 0.5*tol; premium forced to 0 so only the bsm bound can fire
    below_bsm = dict(good, price=good["bsm_european_price"] - 0.5 * tol, early_exercise_premium=0.0)
    with pytest.raises(pb.PricerError, match="< bsm_european_price"):
        _parse(amer, below_bsm)
    # exactly at the European value (zero premium) is still fine
    at_bsm = dict(good, price=good["bsm_european_price"], early_exercise_premium=0.0, intrinsic=0.0)
    assert _parse(amer, at_bsm)[0]["early_exercise_premium"] == 0.0

    deep = pb.american_price_request("put", 80, 100, 1, 0.05, 0, 0.2, steps=500)
    g2 = _resp(deep)
    tol2 = pb.premium_tolerance(g2["price"], g2["bsm_european_price"], g2["early_exercise_premium"], g2["intrinsic"])
    price = g2["intrinsic"] - 0.5 * tol2                          # premium kept self-consistent: price - bsm
    below_intr = dict(g2, price=price, early_exercise_premium=price - g2["bsm_european_price"])
    assert below_intr["early_exercise_premium"] > 0 and price >= g2["bsm_european_price"]
    with pytest.raises(pb.PricerError, match="< intrinsic"):
        _parse(deep, below_intr)
    at_intr = dict(g2, price=g2["intrinsic"], early_exercise_premium=g2["intrinsic"] - g2["bsm_european_price"])
    assert _parse(deep, at_intr)[0]["price"] == g2["intrinsic"]


def test_request_kind_validates_exercise_for_iv_requests_too():
    for exercise in ("european", "american"):
        assert pb.request_kind({"mode": "iv", "exercise": exercise}) == "iv"
    assert pb.request_kind({"mode": "iv"}) == "iv"                  # default exercise is european
    for bad in ("asian", "", None, 1):
        with pytest.raises(pb.PricerError, match="unknown request exercise"):
            pb.request_kind({"mode": "iv", "exercise": bad})