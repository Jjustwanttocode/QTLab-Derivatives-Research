"""Subprocess bridge to the C++17 ``bsm_pricer_cli`` binary (strict JSON on stdout)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

VEGA_UNIT = "per_0.01_vol"
REQUIRED_NUMERIC = ("price", "delta", "gamma", "vega")


class PricerError(RuntimeError):
    """The pricer binary was missing, exited non-zero, or produced invalid JSON."""


def _repo_roots() -> List[Path]:
    roots = [Path.cwd()]
    here = Path(__file__).resolve()
    roots.extend(here.parents[2:3])  # python/qtlab_research/pricer_bridge.py -> repo root
    seen, out = set(), []
    for r in roots:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def candidate_binaries() -> List[Path]:
    """Documented discovery order after ``--pricer-bin`` and ``QTLAB_PRICER_BIN``."""
    names = ("build/Release/bsm_pricer_cli.exe", "build/Debug/bsm_pricer_cli.exe",
             "build/bsm_pricer_cli.exe", "build/bsm_pricer_cli",
             "build/Release/bsm_pricer_cli", "build/Debug/bsm_pricer_cli")
    return [root / n for root in _repo_roots() for n in names]


def find_pricer_binary(explicit: Optional[str | os.PathLike] = None, required: bool = True) -> Optional[Path]:
    """``explicit`` > ``QTLAB_PRICER_BIN`` > ``build/Release/bsm_pricer_cli.exe`` / ``build/bsm_pricer_cli``."""
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        raise PricerError(f"pricer binary not found at --pricer-bin path: {path}")
    env = os.environ.get("QTLAB_PRICER_BIN")
    if env:
        path = Path(env)
        if path.is_file():
            return path
        raise PricerError(f"QTLAB_PRICER_BIN points to a missing file: {path}")
    for cand in candidate_binaries():
        if cand.is_file():
            return cand
    if required:
        raise PricerError(
            "bsm_pricer_cli not found. Build it first (cmake -S . -B build; cmake --build build --config Release) "
            "or set QTLAB_PRICER_BIN / pass --pricer-bin. Searched: "
            + ", ".join(str(c) for c in candidate_binaries()[:4]) + ", ..."
        )
    return None


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name!r} is not allowed")


def parse_pricer_json(stdout: str) -> Dict[str, Any]:
    """Parse strictly (no NaN/Infinity, exactly one JSON object) and validate the M1 success schema."""
    try:
        obj = json.loads(stdout, parse_constant=_reject_constant)
    except ValueError as exc:
        raise PricerError(f"pricer produced invalid JSON ({exc}): {stdout[:200]!r}") from None
    if not isinstance(obj, dict):
        raise PricerError(f"pricer JSON must be an object, got {type(obj).__name__}")
    if obj.get("ok") is not True:
        raise PricerError(f"pricer reported failure: {obj.get('error', obj)}")
    for key in REQUIRED_NUMERIC:
        if key not in obj:
            raise PricerError(f"pricer JSON missing key {key!r}")
    price = obj["price"]
    if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price):
        raise PricerError(f"pricer 'price' must be a finite number, got {price!r}")
    for key in ("delta", "gamma", "vega"):
        v = obj[key]
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
            raise PricerError(f"pricer {key!r} must be a finite number or null, got {v!r}")
    if obj.get("vega_unit") != VEGA_UNIT:
        raise PricerError(f"unexpected vega_unit {obj.get('vega_unit')!r}; expected {VEGA_UNIT!r}")
    if not isinstance(obj.get("warnings"), list):
        raise PricerError("pricer JSON 'warnings' must be an array")
    return obj


class PricerBridge:
    """Invoke ``bsm_pricer_cli`` once per pricing request.

    ``binary`` may be a native executable or (for tests/stubs) a ``*.py`` script, which is run with the
    current interpreter.
    """

    def __init__(self, binary: Optional[str | os.PathLike] = None, timeout: float = 30.0):
        self.binary = find_pricer_binary(binary)
        self.timeout = timeout

    def _command(self) -> List[str]:
        assert self.binary is not None
        if self.binary.suffix.lower() == ".py":
            return [sys.executable, str(self.binary)]
        return [str(self.binary)]

    def price(self, option_type: str, spot: float, strike: float, expiry: float, rate: float,
              dividend: float, vol: float) -> Dict[str, Any]:
        args = ["--type", option_type, "--spot", repr(float(spot)), "--strike", repr(float(strike)),
                "--expiry", repr(float(expiry)), "--rate", repr(float(rate)),
                "--dividend", repr(float(dividend)), "--vol", repr(float(vol))]
        cmd = self._command() + args
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PricerError(f"failed to run pricer {cmd[0]!r}: {type(exc).__name__}: {exc}") from None
        if proc.returncode != 0:
            detail = proc.stdout.strip()[:300]
            try:
                detail = json.loads(proc.stdout).get("error", detail)
            except ValueError:
                pass
            raise PricerError(
                f"pricer exited with code {proc.returncode} for args {' '.join(args)}: {detail}"
                + (f" | stderr: {proc.stderr.strip()[:300]}" if proc.stderr.strip() else "")
            )
        return parse_pricer_json(proc.stdout)


# ======================================================================================
# M2A: batch NDJSON bridge (``bsm_pricer_cli --batch-stdin``); append-only extension.
# The classes above (``PricerBridge`` & co.) are intentionally unchanged.
# ======================================================================================
IV_REASON_CODES = ("OK", "NONFINITE_PRICE", "NONPOSITIVE_PRICE", "EXPIRED", "SUB_INTRINSIC", "BELOW_LOWER_BOUND",
                   "AT_LOWER_BOUND", "ABOVE_UPPER_BOUND", "AT_UPPER_BOUND", "BELOW_SIGMA_FLOOR", "ABOVE_SIGMA_CAP",
                   "NUMERICAL_FAILURE", "NO_CONVERGENCE")
BATCH_ERROR_CODES = ("INVALID_REQUEST", "INVALID_ARGUMENT", "NUMERICAL_FAILURE")
BATCH_MAX_LINE_BYTES = 65536
_ECHO_KEYS = (("type", "type"), ("spot", "spot"), ("strike", "strike"), ("expiry", "expiry"), ("rate", "rate"),
              ("dividend", "dividend"))


def _is_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float))


def _is_int(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, int)


def _finite_or_none(obj: Dict[str, Any], key: str, line: int, allow_none: bool = True) -> Optional[float]:
    if key not in obj:
        raise PricerError(f"batch line {line}: response missing key {key!r}")
    v = obj[key]
    if v is None:
        if allow_none:
            return None
        raise PricerError(f"batch line {line}: {key!r} must be a finite number, got null")
    if not _is_number(v) or not math.isfinite(v):
        raise PricerError(f"batch line {line}: {key!r} must be a finite number{' or null' if allow_none else ''}, got {v!r}")
    return float(v)


def european_price_request(option_type: str, spot: float, strike: float, expiry: float, rate: float, dividend: float,
                           vol: float) -> Dict[str, Any]:
    """Legacy-shaped European price request (the response carries the M1 fields byte-for-byte)."""
    return {"type": option_type, "spot": float(spot), "strike": float(strike), "expiry": float(expiry),
            "rate": float(rate), "dividend": float(dividend), "vol": float(vol)}


def american_price_request(option_type: str, spot: float, strike: float, expiry: float, rate: float, dividend: float,
                           vol: float, steps: int = 500) -> Dict[str, Any]:
    return {"mode": "price", "exercise": "american", "type": option_type, "spot": float(spot), "strike": float(strike),
            "expiry": float(expiry), "rate": float(rate), "dividend": float(dividend), "vol": float(vol),
            "steps": int(steps)}


def iv_request(exercise: str, option_type: str, spot: float, strike: float, expiry: float, rate: float, dividend: float,
               market_price: float, steps: Optional[int] = None) -> Dict[str, Any]:
    """Implied-volatility request; ``steps`` is only valid for ``exercise='american'`` (default 500 in the binary)."""
    if exercise not in ("european", "american"):
        raise ValueError(f"exercise must be 'european' or 'american', got {exercise!r}")
    req = {"mode": "iv", "exercise": exercise, "type": option_type, "spot": float(spot), "strike": float(strike),
           "expiry": float(expiry), "rate": float(rate), "dividend": float(dividend),
           "market_price": float(market_price)}
    if steps is not None:
        if exercise != "american":
            raise ValueError("steps is only allowed for American IV requests")
        req["steps"] = int(steps)
    return req


def request_kind(req: Dict[str, Any]) -> str:
    """``european_price`` | ``american_price`` | ``iv`` from the request's (defaulted) ``mode`` / ``exercise``."""
    mode, exercise = req.get("mode", "price"), req.get("exercise", "european")
    if mode == "iv":
        return "iv"
    if mode != "price":
        raise PricerError(f"unknown request mode {mode!r}")
    if exercise == "american":
        return "american_price"
    if exercise != "european":
        raise PricerError(f"unknown request exercise {exercise!r}")
    return "european_price"


def _validate_price_fields(obj: Dict[str, Any], line: int) -> None:
    price = _finite_or_none(obj, "price", line, allow_none=False)
    assert price is not None
    for key in ("delta", "gamma", "vega"):
        _finite_or_none(obj, key, line)
    if obj.get("vega_unit") != VEGA_UNIT:
        raise PricerError(f"batch line {line}: unexpected vega_unit {obj.get('vega_unit')!r}")
    if not isinstance(obj.get("warnings"), list):
        raise PricerError(f"batch line {line}: 'warnings' must be an array")


def validate_batch_success(kind: str, req: Dict[str, Any], obj: Dict[str, Any]) -> None:
    """Schema checks for one ``ok:true`` batch response (raises :class:`PricerError`)."""
    line = obj["line"]
    inputs = obj.get("inputs")
    if not isinstance(inputs, dict):
        raise PricerError(f"batch line {line}: response missing 'inputs' object")
    for rk, ik in _ECHO_KEYS:
        ev = inputs.get(ik)
        rv = req.get(rk)
        if isinstance(ev, bool) or ev != rv:
            raise PricerError(f"batch line {line}: echoed input {ik!r}={ev!r} != request {rv!r} "
                              "(response is not the answer to this request)")
    if kind == "european_price":
        if "vol" in req and (isinstance(inputs.get("vol"), bool) or inputs.get("vol") != req.get("vol")):
            raise PricerError(f"batch line {line}: echoed vol {inputs.get('vol')!r} != request {req.get('vol')!r}")
        _validate_price_fields(obj, line)
        return
    if obj.get("mode") != req.get("mode", "price") or obj.get("exercise") != req.get("exercise", "european"):
        raise PricerError(f"batch line {line}: response mode/exercise {obj.get('mode')!r}/{obj.get('exercise')!r} "
                          "does not match the request")
    if kind == "american_price":
        _validate_price_fields(obj, line)
        if not _is_int(obj.get("steps_effective")) or obj["steps_effective"] < 0:
            raise PricerError(f"batch line {line}: 'steps_effective' must be a non-negative integer")
        exp_steps = req.get("steps", 500)
        if not _is_int(inputs.get("steps")) or inputs.get("steps") != exp_steps:
            raise PricerError(f"batch line {line}: echoed steps {inputs.get('steps')!r} != request {exp_steps!r}")
        if "vol" in req and (isinstance(inputs.get("vol"), bool) or inputs.get("vol") != req.get("vol")):
            raise PricerError(f"batch line {line}: echoed vol {inputs.get('vol')!r} != request {req.get('vol')!r}")
        bsm = _finite_or_none(obj, "bsm_european_price", line, allow_none=False)
        eep = _finite_or_none(obj, "early_exercise_premium", line, allow_none=False)
        assert bsm is not None and eep is not None
        if eep < 0.0:
            raise PricerError(f"batch line {line}: early_exercise_premium {eep!r} < 0 violates P_Amer >= BSM")
        _finite_or_none(obj, "intrinsic", line, allow_none=False)
        for key in ("crr_american_price", "crr_european_price", "exercise_time"):
            _finite_or_none(obj, key, line)
        if not isinstance(obj.get("intrinsic_floor_applied"), bool):
            raise PricerError(f"batch line {line}: 'intrinsic_floor_applied' must be a boolean")
        return
    # IV
    if "market_price" in req and (isinstance(inputs.get("market_price"), bool)
                                  or inputs.get("market_price") != req.get("market_price")):
        raise PricerError(f"batch line {line}: echoed market_price {inputs.get('market_price')!r} "
                          f"!= request {req.get('market_price')!r}")
    if req.get("exercise", "european") == "american":
        exp_steps = req.get("steps", 500)
        if not _is_int(inputs.get("steps")) or inputs.get("steps") != exp_steps:
            raise PricerError(f"batch line {line}: echoed steps {inputs.get('steps')!r} != request {exp_steps!r}")
    else:
        if "steps" in inputs:
            raise PricerError(f"batch line {line}: European IV inputs must omit 'steps', got {inputs['steps']!r}")
    code = obj.get("reason_code")
    if code not in IV_REASON_CODES:
        raise PricerError(f"batch line {line}: unknown reason_code {code!r}")
    iv = obj.get("iv", "<missing>")
    if code == "OK":
        if not _is_number(iv) or not math.isfinite(iv) or iv <= 0:
            raise PricerError(f"batch line {line}: reason_code OK requires a finite positive 'iv', got {iv!r}")
        _finite_or_none(obj, "residual", line, allow_none=False)
    elif iv is not None:
        raise PricerError(f"batch line {line}: reason_code {code} requires iv == null, got {iv!r}")
    if not _is_int(obj.get("iterations")) or obj["iterations"] < 0:
        raise PricerError(f"batch line {line}: 'iterations' must be a non-negative integer")
    for key in ("sigma_lo", "sigma_hi", "lower_bound", "upper_bound", "intrinsic", "residual"):
        _finite_or_none(obj, key, line)
    if "steps_effective" not in obj:
        raise PricerError(f"batch line {line}: response missing key 'steps_effective'")
    se = obj.get("steps_effective")
    if req.get("exercise", "european") == "european":
        if se is not None:
            raise PricerError(f"batch line {line}: European IV 'steps_effective' must be null, got {se!r}")
    elif se is not None and (not _is_int(se) or se < 0):
        raise PricerError(f"batch line {line}: 'steps_effective' must be a non-negative integer or null, got {se!r}")
    if not isinstance(obj.get("warnings"), list):
        raise PricerError(f"batch line {line}: 'warnings' must be an array")


def parse_batch_output(requests: Sequence[Dict[str, Any]], stdout: str, raise_on_error: bool = True) -> List[Dict[str, Any]]:
    """Strictly validate NDJSON ``stdout`` against ``requests`` (strict 1:1 ``line`` / ``id`` ordering).

    Every input line must have produced exactly one output line (no NaN/Infinity literals, one JSON object per line,
    ``line == i + 1`` and ``id == str(i)``).  Per-line ``ok:false`` responses raise unless ``raise_on_error=False``
    (then they are returned verbatim, ``error_code`` in :data:`BATCH_ERROR_CODES`).  A valid-but-non-invertible IV quote
    is **not** an error: it is ``ok:true`` with ``iv:null`` and ``reason_code != "OK"``.
    """
    text = stdout.replace("\r\n", "\n")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != len(requests):
        raise PricerError(f"batch protocol violation: {len(requests)} request lines produced {len(lines)} response lines")
    out: List[Dict[str, Any]] = []
    for i, (req, raw) in enumerate(zip(requests, lines)):
        try:
            obj = json.loads(raw, parse_constant=_reject_constant)
        except ValueError as exc:
            raise PricerError(f"batch line {i + 1}: invalid JSON ({exc}): {raw[:200]!r}") from None
        if not isinstance(obj, dict):
            raise PricerError(f"batch line {i + 1}: response must be a JSON object, got {type(obj).__name__}")
        if not _is_int(obj.get("line")) or obj["line"] != i + 1:
            raise PricerError(f"batch line {i + 1}: response 'line' is {obj.get('line')!r}, expected {i + 1}")
        expected_id = req.get("id", str(i))
        if obj.get("id") != expected_id:
            raise PricerError(f"batch line {i + 1}: response 'id' is {obj.get('id')!r}, expected {expected_id!r}")
        ok = obj.get("ok")
        if not isinstance(ok, bool):
            raise PricerError(f"batch line {i + 1}: response 'ok' must be a boolean")
        if not ok:
            if obj.get("error_code") not in BATCH_ERROR_CODES or not isinstance(obj.get("error"), str):
                raise PricerError(f"batch line {i + 1}: malformed error response {raw[:200]!r}")
            if raise_on_error:
                raise PricerError(f"batch line {i + 1} (id {obj['id']}) failed: {obj['error_code']}: {obj['error']}")
        else:
            validate_batch_success(request_kind(req), req, obj)
        out.append(obj)
    return out


class BatchPricerBridge:
    """One ``bsm_pricer_cli --batch-stdin`` subprocess per :meth:`run` call (NDJSON in, NDJSON out).

    ``binary`` may be a native executable or a ``*.py`` test script (run with the current interpreter).  Requests are
    dictionaries built by :func:`european_price_request`, :func:`american_price_request` or :func:`iv_request`; they
    are sent as compact JSON lines with sequential string ids ``"0", "1", ...`` and every response is validated by
    :func:`parse_batch_output`.  Non-finite request numbers are refused (strict JSON, never ``NaN``/``Infinity``).
    """

    def __init__(self, binary: Optional[str | os.PathLike] = None, timeout: float = 900.0):
        self.binary = find_pricer_binary(binary)
        self.timeout = timeout
        self.n_subprocesses = 0

    def _command(self) -> List[str]:
        assert self.binary is not None
        base = [sys.executable, str(self.binary)] if self.binary.suffix.lower() == ".py" else [str(self.binary)]
        return base + ["--batch-stdin"]

    @staticmethod
    def encode(requests: Sequence[Dict[str, Any]]) -> str:
        lines = []
        for i, req in enumerate(requests):
            body = dict(req)
            if "id" in body:
                raise PricerError("requests must not carry an 'id'; the bridge assigns sequential ids")
            try:
                line = json.dumps({"id": str(i), **body}, separators=(",", ":"), allow_nan=False)
            except ValueError as exc:
                raise PricerError(f"request {i} contains a non-finite number: {exc}") from None
            if len(line.encode("utf-8")) > BATCH_MAX_LINE_BYTES:
                raise PricerError(f"request {i} exceeds the {BATCH_MAX_LINE_BYTES}-byte batch line limit")
            lines.append(line)
        return "".join(line + "\n" for line in lines)

    def _execute(self, payload: str) -> str:
        cmd = self._command()
        try:
            proc = subprocess.run(cmd, input=payload.encode("utf-8"), capture_output=True, timeout=self.timeout,
                                  check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PricerError(f"failed to run pricer {cmd[0]!r}: {type(exc).__name__}: {exc}") from None
        self.n_subprocesses += 1
        stdout = proc.stdout.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()[:300]
            raise PricerError(f"pricer {' '.join(cmd[1:])} exited with code {proc.returncode}: {stdout.strip()[:300]}"
                              + (f" | stderr: {err}" if err else ""))
        return stdout

    def run(self, requests: Sequence[Dict[str, Any]], raise_on_error: bool = True) -> List[Dict[str, Any]]:
        """Send all ``requests`` through ONE subprocess and return the validated responses in request order."""
        requests = list(requests)
        if not requests:
            return []
        for req in requests:
            request_kind(req)       # unknown mode/exercise fail before spawning anything
        return parse_batch_output(requests, self._execute(self.encode(requests)), raise_on_error)

    def provenance(self) -> Dict[str, Any]:
        return {"binary": str(self.binary), "n_subprocesses": self.n_subprocesses}


def iv_outcome(resp: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a validated IV response: ``{"ok": bool, "iv", "reason_code", "iterations", "sigma_lo", ...}``.

    ``ok`` is ``True`` iff ``reason_code == "OK"``; a rejected quote (``ok:true, iv:null``) is distinct from an
    ``ok:false`` request error, which :func:`parse_batch_output` reports separately (``error_code``).
    """
    if resp.get("ok") is not True:
        raise PricerError(f"not an IV response: {resp!r}")
    return {"ok": resp["reason_code"] == "OK", "iv": resp.get("iv"), "reason_code": resp["reason_code"],
            "iterations": resp.get("iterations"), "residual": resp.get("residual"), "sigma_lo": resp.get("sigma_lo"),
            "sigma_hi": resp.get("sigma_hi"), "steps_effective": resp.get("steps_effective")}
