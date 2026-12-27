"""Subprocess bridge to the C++17 ``bsm_pricer_cli`` binary (strict JSON on stdout)."""

from __future__ import annotations

import json
import math
import numbers
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _checked_steps(steps: Any) -> int:
    """OE-11: ``steps`` must be a true integer (``numbers.Integral``, never ``bool``).

    ``int(500.9)`` used to silently become ``500``; fractional floats, booleans, strings and ``None`` now raise
    :class:`ValueError` before anything is sent to the pricer (range checks stay in the C++ binary).
    """
    if isinstance(steps, bool) or not isinstance(steps, numbers.Integral):
        raise ValueError(f"steps must be an integer, got {type(steps).__name__} {steps!r}")
    return int(steps)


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
            "steps": _checked_steps(steps)}


def iv_request(exercise: str, option_type: str, spot: float, strike: float, expiry: float, rate: float, dividend: float,
               market_price: float, steps: Optional[int] = None, diagnostics: bool = False) -> Dict[str, Any]:
    """Implied-volatility request; ``steps`` is only valid for ``exercise='american'`` (default 500 in the binary).

    ``diagnostics=True`` (OE-10, opt-in) asks the binary to append the ``oe10.v1`` identifiability object to the reply;
    ``False`` (default) omits the key so the payload and the reply stay byte-identical to the M2A protocol.
    """
    if not isinstance(diagnostics, bool):
        raise ValueError(f"diagnostics must be a bool, got {type(diagnostics).__name__} {diagnostics!r}")
    if exercise not in ("european", "american"):
        raise ValueError(f"exercise must be 'european' or 'american', got {exercise!r}")
    req = {"mode": "iv", "exercise": exercise, "type": option_type, "spot": float(spot), "strike": float(strike),
           "expiry": float(expiry), "rate": float(rate), "dividend": float(dividend),
           "market_price": float(market_price)}
    if steps is not None:
        if exercise != "american":
            raise ValueError("steps is only allowed for American IV requests")
        req["steps"] = _checked_steps(steps)
    if diagnostics:
        req["diagnostics"] = True
    return req


def request_kind(req: Dict[str, Any]) -> str:
    """``european_price`` | ``american_price`` | ``iv`` from the request's (defaulted) ``mode`` / ``exercise``."""
    mode, exercise = req.get("mode", "price"), req.get("exercise", "european")
    if "steps" in req:
        _checked_steps(req["steps"])
    if "diagnostics" in req:
        if not isinstance(req["diagnostics"], bool):
            raise ValueError(f"diagnostics must be a bool, got {type(req['diagnostics']).__name__} {req['diagnostics']!r}")
        if mode != "iv":
            raise ValueError("diagnostics is only allowed for IV requests")
    if mode == "iv":
        if exercise not in ("european", "american"):
            raise PricerError(f"unknown request exercise {exercise!r}")
        return "iv"
    if mode != "price":
        raise PricerError(f"unknown request mode {mode!r}")
    if exercise == "american":
        return "american_price"
    if exercise != "european":
        raise PricerError(f"unknown request exercise {exercise!r}")
    return "european_price"


# Keys that can only appear in American-price / IV responses.  A European price response carrying any of them (or a
# non-european ``mode`` / ``exercise``) is the answer to a different request, e.g. a deliberately swapped reply.
_EUROPEAN_FORBIDDEN_KEYS = ("early_exercise_premium", "crr_american_price", "crr_european_price", "bsm_european_price",
                            "intrinsic", "intrinsic_floor_applied", "exercise_time", "steps_effective", "model",
                            "smoothing", "estimator", "iv", "reason_code", "iterations", "residual", "sigma_lo",
                            "sigma_hi", "lower_bound", "upper_bound", "market_price", "diagnostics")


def premium_tolerance(*values: float) -> float:
    """Documented tight tolerance for American premium identities: ``1e-10 * max(1, |values|...)``.

    The C++ CLI emits shortest round-trip doubles and computes ``early_exercise_premium = price - bsm_european_price``
    in double precision, so the identity holds to a few ulps (~1e-15 relative); ``1e-10`` leaves five orders of
    magnitude headroom while staying far below any economically meaningful premium.
    """
    return 1e-10 * max(1.0, *(abs(v) for v in values))


def _validate_european_response(obj: Dict[str, Any], inputs: Dict[str, Any], line: int) -> None:
    if obj.get("mode", "price") != "price" or obj.get("exercise", "european") != "european":
        raise PricerError(f"batch line {line}: response mode/exercise {obj.get('mode')!r}/{obj.get('exercise')!r} is not "
                          "a European price response (swapped reply?)")
    extra = [k for k in _EUROPEAN_FORBIDDEN_KEYS if k in obj]
    if extra or "steps" in inputs:
        raise PricerError(f"batch line {line}: European price response carries American/IV-only fields "
                          f"{extra or ['inputs.steps']} (swapped reply?)")


def _validate_price_fields(obj: Dict[str, Any], line: int) -> None:
    if "diagnostics" in obj:
        raise PricerError(f"batch line {line}: 'diagnostics' is only valid in IV responses")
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
        _validate_european_response(obj, inputs, line)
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
        intr = _finite_or_none(obj, "intrinsic", line, allow_none=False)
        assert intr is not None
        price = float(obj["price"])
        tol = premium_tolerance(price, bsm, eep, intr)
        if abs((price - bsm) - eep) > tol:
            raise PricerError(f"batch line {line}: inconsistent premium: price {price!r} - bsm_european_price {bsm!r} "
                              f"!= early_exercise_premium {eep!r} (tol {tol:.3g})")
        if price < bsm:        # strict (zero tolerance, m2a_spec 1.9 I2): a tolerance here would mask arbitrage
            raise PricerError(f"batch line {line}: American price {price!r} < bsm_european_price {bsm!r}")
        if price < intr:       # strict: the CLI floors the price at the intrinsic value bitwise
            raise PricerError(f"batch line {line}: American price {price!r} < intrinsic {intr!r}")
        s_in, k_in = inputs.get("spot"), inputs.get("strike")
        if _is_number(s_in) and _is_number(k_in) and inputs.get("type") in ("call", "put"):
            want = max(s_in - k_in, 0.0) if inputs["type"] == "call" else max(k_in - s_in, 0.0)
            if abs(intr - want) > premium_tolerance(want, s_in, k_in):
                raise PricerError(f"batch line {line}: intrinsic {intr!r} != max(payoff, 0) = {want!r} for the echoed inputs")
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
    s_lo, s_hi = obj.get("sigma_lo"), obj.get("sigma_hi")
    if s_lo is not None and s_hi is not None and s_lo > s_hi:
        raise PricerError(f"batch line {line}: incoherent volatility bracket sigma_lo {s_lo!r} > sigma_hi {s_hi!r}")
    l_b, u_b = obj.get("lower_bound"), obj.get("upper_bound")
    if l_b is not None and u_b is not None and l_b > u_b:
        raise PricerError(f"batch line {line}: incoherent price bounds lower_bound {l_b!r} > upper_bound {u_b!r}")
    if code == "OK":
        if s_lo is None or s_hi is None:
            raise PricerError(f"batch line {line}: reason_code OK requires a finite [sigma_lo, sigma_hi] bracket")
        slack = 1e-12 * max(1.0, abs(s_hi))
        if not (s_lo - slack <= iv <= s_hi + slack):
            raise PricerError(f"batch line {line}: OK iv {iv!r} lies outside its bracket [{s_lo!r}, {s_hi!r}]")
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
    if req.get("diagnostics") is True:
        if "diagnostics" not in obj:
            raise PricerError(f"batch line {line}: diagnostics were requested but the response has no 'diagnostics'")
        validate_iv_diagnostics(obj["diagnostics"], line, req.get("exercise", "european") == "american",
                                code == "OK")
    elif "diagnostics" in obj:
        raise PricerError(f"batch line {line}: unexpected 'diagnostics' in a response to a request without "
                          "diagnostics=true")


# --------------------------------------------------------------------------------------------------
# OE-10 ``oe10.v1`` identifiability diagnostics (docs/oe10_spec.md section 4.3): strict response validation.
# --------------------------------------------------------------------------------------------------
IV_DIAGNOSTICS_VERSION = "oe10.v1"
IV_IDENTIFIABILITY = ("reliable", "weak", "unidentified", "not_applicable")
IV_UNIDENTIFIED_FLAGS = ("EXERCISE_REGION", "MULTIPLE_ROOTS", "GRID_UNSTABLE", "SIGNAL_BELOW_NOISE")
IV_WEAK_FLAGS = ("GRID_SENSITIVE", "NEARBY_ROOTS", "SLOPE_INCONSISTENT", "QUOTE_SENSITIVE", "LOW_VEGA",
                 "REFINED_COARSER")
_DIAG_KEYS = ("version", "identifiability", "flags", "exercise_region_at_iv", "time_value", "lower_bound_gap",
              "cv_shift_at_iv", "iv_refined", "iv_refined_reason", "iv_refined_steps", "iv_refinement_gap",
              "model_gap_refined", "slopes_per_volpt", "slope_min", "slope_max", "scan_sign_changes",
              "scan_root_brackets", "scan_roots_spread", "iv_interval", "fd_vega_at_iv")
_DIAG_AMERICAN_ONLY = ("exercise_region_at_iv", "cv_shift_at_iv", "iv_refined", "iv_refined_reason",
                       "iv_refined_steps", "iv_refinement_gap", "model_gap_refined")


def validate_iv_diagnostics(diag: Any, line: int, american: bool, legacy_ok: bool) -> None:
    """Strict schema / coherence check of one ``oe10.v1`` diagnostics object (raises :class:`PricerError`).

    ``legacy_ok`` is whether the legacy IV ``reason_code`` is ``OK``: diagnostics are ``not_applicable`` (every D-field
    null, no flags) exactly when it is not.  Numbers must be finite or null (model failures inside a diagnostic are
    reported as null by the binary); no field outside the frozen 20-key schema is accepted.
    """
    where = f"batch line {line}: diagnostics"
    if not isinstance(diag, dict):
        raise PricerError(f"{where} must be an object, got {type(diag).__name__}")
    if set(diag) != set(_DIAG_KEYS):
        raise PricerError(f"{where} keys differ from the oe10.v1 schema: missing {sorted(set(_DIAG_KEYS) - set(diag))}, "
                          f"unexpected {sorted(set(diag) - set(_DIAG_KEYS))}")
    if diag["version"] != IV_DIAGNOSTICS_VERSION:
        raise PricerError(f"{where} version {diag['version']!r} != {IV_DIAGNOSTICS_VERSION!r}")
    cls, flags = diag["identifiability"], diag["flags"]
    if cls not in IV_IDENTIFIABILITY:
        raise PricerError(f"{where} unknown identifiability {cls!r}")
    if (cls == "not_applicable") == legacy_ok:
        raise PricerError(f"{where} identifiability {cls!r} is inconsistent with the legacy reason_code "
                          f"({'OK' if legacy_ok else 'not OK'})")
    if not isinstance(flags, list) or any(not isinstance(f, str) for f in flags):
        raise PricerError(f"{where} flags must be a list of strings, got {flags!r}")
    if len(set(flags)) != len(flags) or any(f not in IV_UNIDENTIFIED_FLAGS + IV_WEAK_FLAGS for f in flags):
        raise PricerError(f"{where} flags must be unique known oe10.v1 codes, got {flags!r}")
    has_u = any(f in IV_UNIDENTIFIED_FLAGS for f in flags)
    has_w = any(f in IV_WEAK_FLAGS for f in flags)
    if (cls == "unidentified") != has_u or (cls == "weak" and not has_w) or (cls in ("reliable", "not_applicable")
                                                                         and flags):
        raise PricerError(f"{where} identifiability {cls!r} is inconsistent with flags {flags!r}")
    if not american and ("EXERCISE_REGION" in flags or "REFINED_COARSER" in flags):
        raise PricerError(f"{where} American-only flags on a European request: {flags!r}")
    if cls == "not_applicable":
        bad = [k for k in _DIAG_KEYS[3:] if diag[k] is not None]
        if bad:
            raise PricerError(f"{where} not_applicable requires null D-fields, got non-null {bad}")
        return
    if not american:
        bad = [k for k in _DIAG_AMERICAN_ONLY if diag[k] is not None]
        if bad:
            raise PricerError(f"{where} American-only fields must be null for a European request, got {bad}")

    def num(key: str, minimum: Optional[float] = None) -> Optional[float]:
        v = diag[key]
        if v is None:
            return None
        if not _is_number(v) or not math.isfinite(v) or (minimum is not None and v < minimum):
            raise PricerError(f"{where} {key!r} must be a finite number"
                              f"{'' if minimum is None else f' >= {minimum}'} or null, got {v!r}")
        return float(v)

    for key in ("time_value", "lower_bound_gap", "cv_shift_at_iv", "slope_min", "slope_max", "fd_vega_at_iv"):
        num(key)
    for key in ("iv_refined", "iv_refinement_gap", "model_gap_refined", "scan_roots_spread"):
        num(key, 0.0)
    if diag["exercise_region_at_iv"] is not None and not isinstance(diag["exercise_region_at_iv"], bool):
        raise PricerError(f"{where} 'exercise_region_at_iv' must be a boolean or null")
    reason = diag["iv_refined_reason"]
    if reason is not None and reason not in IV_REASON_CODES:
        raise PricerError(f"{where} unknown iv_refined_reason {reason!r}")
    steps = diag["iv_refined_steps"]
    if steps is not None and (not _is_int(steps) or steps <= 0):
        raise PricerError(f"{where} 'iv_refined_steps' must be a positive integer or null, got {steps!r}")
    sl = diag["slopes_per_volpt"]
    if not isinstance(sl, dict) or set(sl) != {"h_1e-4", "h_1e-3", "h_1e-2"}:
        raise PricerError(f"{where} 'slopes_per_volpt' must hold exactly h_1e-4, h_1e-3, h_1e-2")
    for k, v in sl.items():
        if v is not None and (not _is_number(v) or not math.isfinite(v)):
            raise PricerError(f"{where} slope {k!r} must be a finite number or null, got {v!r}")
    lo, hi = diag["slope_min"], diag["slope_max"]
    if lo is not None and hi is not None and lo > hi:
        raise PricerError(f"{where} slope_min {lo!r} > slope_max {hi!r}")
    n_sc = diag["scan_sign_changes"]
    if not _is_int(n_sc) or n_sc < 0:
        raise PricerError(f"{where} 'scan_sign_changes' must be a non-negative integer, got {n_sc!r}")
    br = diag["scan_root_brackets"]
    if not isinstance(br, list) or len(br) > 8:
        raise PricerError(f"{where} 'scan_root_brackets' must be a list of at most 8 brackets")
    for pair in br:
        if (not isinstance(pair, list) or len(pair) != 2 or any(not _is_number(x) or not math.isfinite(x) for x in pair)
                or pair[0] > pair[1]):
            raise PricerError(f"{where} malformed scan root bracket {pair!r}")
    if n_sc == 0 and br:
        raise PricerError(f"{where} scan_sign_changes == 0 but brackets were listed")
    iv_int = diag["iv_interval"]
    if not isinstance(iv_int, dict) or set(iv_int) != {"delta", "iv_minus", "reason_minus", "iv_plus", "reason_plus"}:
        raise PricerError(f"{where} malformed 'iv_interval'")
    if not _is_number(iv_int["delta"]) or not (iv_int["delta"] > 0 and math.isfinite(iv_int["delta"])):
        raise PricerError(f"{where} iv_interval.delta must be a positive finite number")
    for side in ("minus", "plus"):
        v, r = iv_int[f"iv_{side}"], iv_int[f"reason_{side}"]
        if r not in IV_REASON_CODES:
            raise PricerError(f"{where} unknown iv_interval.reason_{side} {r!r}")
        if (v is None) == (r == "OK") or (v is not None and (not _is_number(v) or not math.isfinite(v) or v <= 0)):
            raise PricerError(f"{where} iv_interval.iv_{side} {v!r} is inconsistent with reason {r!r}")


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
        out.append(parse_batch_line(i, req, raw, raise_on_error))
    return out


def parse_batch_line(i: int, req: Dict[str, Any], raw: str, raise_on_error: bool = True) -> Dict[str, Any]:
    """Validate ONE response line for the request at zero-based position ``i`` (``line == i + 1``, ``id == str(i)``).

    Shared by :func:`parse_batch_output` (whole stdout) and :class:`PersistentPricerBridge` (one reply at a time).
    """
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
    return obj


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


# ======================================================================================
# OE-11: persistent interactive bridge (one long-lived ``--batch-stdin`` subprocess, open pipes).
# Opt-in: nothing above changes behaviour, and the historical M1/M2A/M2B code paths do not use this class.
# ======================================================================================
class PersistentPricerBridge:
    """One long-lived ``bsm_pricer_cli --batch-stdin`` process answering one request at a time over open pipes.

    Each request is sent as a compact NDJSON line, flushed, and its single reply line is read back before the next
    request is sent (the binary answers every ``\\n``-terminated line immediately; it does not wait for EOF).  Ids are
    sequential (``"0", "1", ...``) and every reply is validated by :func:`parse_batch_line` (``line == id + 1``,
    echoed inputs, style / premium / bracket coherence), so an out-of-order, swapped or truncated reply is an error.

    Use as a context manager (``with PersistentPricerBridge(bin) as pb: ...``); :meth:`close` is idempotent.  If the
    process crashes, closes its pipe, or does not answer within ``timeout`` seconds, the pending call raises
    :class:`PricerError` (the process is killed on timeout), the bridge becomes unusable until :meth:`start` is called
    again (which restarts the id/line counters), and nothing ever hangs.

    :meth:`price` has the exact signature of :meth:`PricerBridge.price`, so an instance is a drop-in *opt-in replay
    adapter* for study code that calls ``bridge.price(type, spot, strike, expiry, rate, dividend, vol)`` serially
    (e.g. M2B's ``MemoizingPricerBridge``); the historical per-call path is left untouched.
    """

    def __init__(self, binary: Optional[str | os.PathLike] = None, timeout: float = 60.0):
        self.binary = find_pricer_binary(binary)
        self.timeout = timeout
        self.n_subprocesses = 0
        self.n_requests = 0
        self._proc: Optional[subprocess.Popen] = None
        self._replies: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._reader: Optional[threading.Thread] = None
        self._stderr: Any = None
        self._seq = 0
        self._failed: Optional[str] = None

    # -- lifecycle ---------------------------------------------------------------------------------------------
    def _command(self) -> List[str]:
        assert self.binary is not None
        base = [sys.executable, str(self.binary)] if self.binary.suffix.lower() == ".py" else [str(self.binary)]
        return base + ["--batch-stdin"]

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self._proc is not None else None

    @property
    def is_open(self) -> bool:
        return self._proc is not None and self._failed is None and self._proc.poll() is None

    def start(self) -> "PersistentPricerBridge":
        """Spawn the subprocess (restarting it, with fresh id/line counters, if one is already attached)."""
        self.close()
        cmd = self._command()
        self._stderr = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr)
        except OSError as exc:
            self._stderr.close()
            self._stderr = None
            raise PricerError(f"failed to start pricer {cmd[0]!r}: {type(exc).__name__}: {exc}") from None
        self.n_subprocesses += 1
        self._seq = 0
        self._failed = None
        self._replies = queue.Queue()
        proc, replies = self._proc, self._replies
        stdout = proc.stdout
        assert stdout is not None

        def pump() -> None:                      # one reader thread per process: never blocks the caller
            try:
                while True:
                    raw = stdout.readline()
                    if not raw:
                        break
                    replies.put(raw)
            except (OSError, ValueError):
                pass
            finally:
                replies.put(None)                 # EOF sentinel

        self._reader = threading.Thread(target=pump, name="qtlab-pricer-reader", daemon=True)
        self._reader.start()
        return self

    def close(self, timeout: float = 10.0) -> Optional[int]:
        """Close stdin (clean EOF), wait for the process to exit (kill after ``timeout``); idempotent."""
        proc, self._proc = self._proc, None
        code: Optional[int] = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait()
            for stream in (proc.stdout,):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
            if self._reader is not None:
                self._reader.join(timeout=5.0)
        self._reader = None
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None
        self._failed = self._failed or ("closed" if proc is not None else None)
        return code

    def __enter__(self) -> "PersistentPricerBridge":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:               # best effort: never leave an orphan process behind
        try:
            self.close(timeout=2.0)
        except Exception:
            pass

    # -- request / reply ---------------------------------------------------------------------------------------
    def _stderr_tail(self) -> str:
        if self._stderr is None:
            return ""
        try:
            self._stderr.seek(0)
            return self._stderr.read()[-300:].decode("utf-8", errors="replace").strip()
        except (OSError, ValueError):
            return ""

    def _fail(self, message: str, kill: bool = False) -> PricerError:
        self._failed = message
        proc = self._proc
        code: Optional[int] = None
        if proc is not None:
            if kill and proc.poll() is None:
                proc.kill()
            try:
                code = proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                code = None
        err = self._stderr_tail()
        return PricerError(f"persistent pricer {message} (exit code {code})" + (f" | stderr: {err}" if err else ""))

    def request(self, req: Dict[str, Any], raise_on_error: bool = True) -> Dict[str, Any]:
        """Send one request, wait for its reply (``timeout``) and return the validated response object."""
        if self._proc is None or self._failed is not None:
            raise PricerError("persistent pricer is not running" + (f" ({self._failed})" if self._failed else "")
                              + "; call start() first")
        request_kind(req)                                  # unknown mode / exercise / bad steps fail before sending
        if "id" in req:
            raise PricerError("requests must not carry an 'id'; the bridge assigns sequential ids")
        i = self._seq
        try:
            line = json.dumps({"id": str(i), **req}, separators=(",", ":"), allow_nan=False)
        except ValueError as exc:
            raise PricerError(f"request {i} contains a non-finite number: {exc}") from None
        data = line.encode("utf-8")
        if len(data) > BATCH_MAX_LINE_BYTES:
            raise PricerError(f"request {i} exceeds the {BATCH_MAX_LINE_BYTES}-byte batch line limit")
        proc = self._proc
        if proc.poll() is not None:
            raise self._fail("exited before the request was sent")
        try:
            assert proc.stdin is not None
            proc.stdin.write(data + b"\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            raise self._fail("closed its stdin pipe (crashed?)") from None
        self._seq += 1
        try:
            raw = self._replies.get(timeout=self.timeout)
        except queue.Empty:
            raise self._fail(f"did not answer request {i} within {self.timeout:g}s", kill=True) from None
        if raw is None:
            raise self._fail(f"closed its stdout before answering request {i} (crashed?)")
        self.n_requests += 1
        text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        try:
            return parse_batch_line(i, req, text, raise_on_error)
        except PricerError as exc:
            if not str(exc).startswith(f"batch line {i + 1} (id"):   # per-request ok:false errors keep the bridge usable
                self._failed = f"protocol error: {exc}"
            raise

    def run(self, requests: Sequence[Dict[str, Any]], raise_on_error: bool = True) -> List[Dict[str, Any]]:
        """Sequential round trips (send, flush, read one reply) for every request; same result as BatchPricerBridge."""
        return [self.request(req, raise_on_error) for req in requests]

    def price(self, option_type: str, spot: float, strike: float, expiry: float, rate: float, dividend: float,
              vol: float) -> Dict[str, Any]:
        """Drop-in for :meth:`PricerBridge.price` (European BSM, legacy-shaped response) over the open pipe."""
        resp = self.request(european_price_request(option_type, spot, strike, expiry, rate, dividend, vol))
        parse_pricer_json(json.dumps(resp))                  # same strict M1 schema gate as the legacy bridge
        return resp

    def price_many(self, keys: Sequence[Tuple[str, float, float, float, float, float, float]]) -> List[Dict[str, Any]]:
        """Opt-in replay helper: ``keys`` are ``(type, spot, strike, expiry, rate, dividend, vol)`` tuples."""
        return [self.price(*key) for key in keys]

    def provenance(self) -> Dict[str, Any]:
        return {"binary": str(self.binary), "n_subprocesses": self.n_subprocesses, "n_requests": self.n_requests,
                "persistent": True}


def iv_outcome(resp: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a validated IV response: ``{"ok": bool, "iv", "reason_code", "iterations", "sigma_lo", ...}``.

    ``ok`` is ``True`` iff ``reason_code == "OK"``; a rejected quote (``ok:true, iv:null``) is distinct from an
    ``ok:false`` request error, which :func:`parse_batch_output` reports separately (``error_code``).
    """
    if resp.get("ok") is not True:
        raise PricerError(f"not an IV response: {resp!r}")
    return {"ok": resp["reason_code"] == "OK", "iv": resp.get("iv"), "reason_code": resp["reason_code"],
            "iterations": resp.get("iterations"), "residual": resp.get("residual"), "sigma_lo": resp.get("sigma_lo"),
            "sigma_hi": resp.get("sigma_hi"), "steps_effective": resp.get("steps_effective"),
            **({"diagnostics": resp["diagnostics"]} if "diagnostics" in resp else {})}
