"""Offline M2A support: a pure-Python reference of the frozen C++ batch pricer + a SYNTHETIC leg fixture.

``StubBatchBridge`` is a test-only stand-in for ``BatchPricerBridge`` / ``bsm_pricer_cli --batch-stdin``.  It implements the
frozen M2A algorithms of ``docs/m2a_spec.md`` in numpy/pure Python (BSM, CRR American with odd/even smoothing and BSM control
variate, Brent implied volatility with the 12 ordered ``reason_code`` rules) and emits the exact NDJSON response shapes, so the
real :func:`qtlab_research.pricer_bridge.parse_batch_output` validators run against it.  It supports the interior domain
(``S, K, T, sigma > 0``) for price modes (``T == 0`` is answered ``EXPIRED`` by the IV mode, as in the spec); it is **not** the
production pricer (the compiled binary is covered by ``test_real_pricer_integration.py``) and is not bit-identical to it.

``build_fixture_legs`` expands ``fixtures/m2a_offline_fixture.json`` into a deterministic SYNTHETIC M1D-style leg table
(``source = "offline_fixture"``) covering calls and puts, all four vol buckets, every dividend class (including two
deliberate ``dividend_class_mismatch`` tickers), ex-dividend flags and a ticker with no data (MSTR).  Never market data.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import m1b_data as md
from . import m1b_quotes_study as ms
from .pricer_bridge import BatchPricerBridge, PricerError

FIXTURE_PATH = md.FIXTURE_DIR / "m2a_offline_fixture.json"
SOURCE = "offline_fixture"
K_MIN_STEPS, K_MAX_STEPS, K_DEFAULT_STEPS = 2, 20000, 500
IV_TOL_SIGMA = 1e-10
IV_TOL_PRICE = 1e-10
IV_MAX_ITER = 100
_EPS = 2.220446049250313e-16
STUB_COMPUTE_VEGA = False  # American FD vega triples stub cost; study never uses it (tests may enable it)
_REQUEST_KEYS = {"id", "mode", "exercise", "type", "spot", "strike", "expiry", "rate", "dividend", "vol", "market_price",
                 "steps"}


class _NumericalFailure(Exception):
    """Lattice unstable / overflow (batch ``NUMERICAL_FAILURE``)."""


# --------------------------------------------------------------------------------------
# BSM (interior domain)
# --------------------------------------------------------------------------------------
def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bsm_eval(typ: str, s: float, k: float, t: float, r: float, q: float, sig: float) -> Dict[str, float]:
    sq = math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sig * sig) * t) / (sig * sq)
    d2 = d1 - sig * sq
    dq, dr = math.exp(-q * t), math.exp(-r * t)
    if typ == "call":
        price, delta = s * dq * _ncdf(d1) - k * dr * _ncdf(d2), dq * _ncdf(d1)
    else:
        price, delta = k * dr * _ncdf(-d2) - s * dq * _ncdf(-d1), -dq * _ncdf(-d1)
    return {"price": price, "delta": delta, "gamma": dq * _npdf(d1) / (s * sig * sq),
            "vega": 0.01 * s * dq * sq * _npdf(d1)}


def _intrinsic(typ: str, s: float, k: float) -> float:
    return max(s - k, 0.0) if typ == "call" else max(k - s, 0.0)


# --------------------------------------------------------------------------------------
# CRR lattice, odd/even smoothing and BSM control variate (spec §1)
# --------------------------------------------------------------------------------------
def _binom_european_root(pay_term: np.ndarray, p: float, pd_: float, disc_T: float, n: int) -> float:
    """Exact European CRR root value via log-binomial weights (single vectorized pass, no Python loop)."""
    j = np.arange(n + 1, dtype=float)
    lg = np.fromiter((math.lgamma(k + 1) for k in range(n + 1)), dtype=float, count=n + 1)
    log_w = lg[n] - lg - lg[::-1] + j * math.log(p) + (n - j) * math.log(pd_)
    return float(disc_T * np.dot(np.exp(log_w), pay_term))


def _crr_lattice(typ: str, s: float, k: float, t: float, r: float, q: float, sig: float, n: int,
                 greeks: bool = True) -> Dict[str, Any]:
    dt = t / n
    a = sig * math.sqrt(dt)
    u, d = math.exp(a), math.exp(-a)
    g = math.exp((r - q) * dt)
    p = (g - d) / (u - d)
    if not (math.isfinite(p) and 0.0 < p < 1.0):
        raise _NumericalFailure(f"lattice unstable: p={p!r} for n={n}")
    pd_ = 1.0 - p
    disc = math.exp(-r * dt)
    off = n + 1
    pw = s * np.exp(np.arange(-(n + 1), n + 2) * a)
    if not np.all(np.isfinite(pw)):
        raise _NumericalFailure("lattice overflow")
    pay_all = np.maximum(pw - k, 0.0) if typ == "call" else np.maximum(k - pw, 0.0)
    va = pay_all[off - n: off + n + 1: 2].copy()  # nodes S * exp((2j - n) a), j = 0..n
    if not greeks:
        e_root = _binom_european_root(va, p, pd_, math.exp(-r * t), n)
        dp, dpd = disc * p, disc * pd_
        for i in range(n - 1, -1, -1):
            va = np.maximum(dp * va[1:] + dpd * va[:-1], pay_all[off - i: off + i + 1: 2])
        a_root = float(va[0])
        if not (math.isfinite(a_root) and math.isfinite(e_root)):
            raise _NumericalFailure("lattice overflow")
        return {"A": max(a_root, e_root), "E": e_root}
    ve = va.copy()
    keep: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if n in (1, 2):
        keep[n] = (va.copy(), ve.copy())
    dp, dpd = disc * p, disc * pd_
    for i in range(n - 1, -1, -1):
        ve = dp * ve[1:] + dpd * ve[:-1]
        va = np.maximum(dp * va[1:] + dpd * va[:-1], pay_all[off - i: off + i + 1: 2])
        if i in (1, 2):
            keep[i] = (va.copy(), ve.copy())
    if not (math.isfinite(va[0]) and math.isfinite(ve[0])):
        raise _NumericalFailure("lattice overflow")
    out: Dict[str, Any] = {"A": float(va[0]), "E": float(ve[0])}
    su, sd = s * u, s * d
    suu, sdd = s * math.exp(2 * a), s * math.exp(-2 * a)

    def greeks_of(v1: np.ndarray, v2: np.ndarray) -> Tuple[float, float]:
        delta = (v1[1] - v1[0]) / (su - sd)
        gamma = (((v2[2] - v2[1]) / (suu - s) - (v2[1] - v2[0]) / (s - sdd)) / (0.5 * (suu - sdd)))
        return float(delta), float(gamma)

    out["dA"], out["gA"] = greeks_of(keep[1][0], keep[2][0])
    out["dE"], out["gE"] = greeks_of(keep[1][1], keep[2][1])
    return out


def _n_effective(r: float, q: float, t: float, sig: float, n_req: int) -> int:
    n_stab = 0 if r == q else int(math.ceil(4.0 * (r - q) ** 2 * t / (sig * sig)))
    n_eff = max(n_req, n_stab)
    if n_eff > K_MAX_STEPS:
        raise _NumericalFailure(f"lattice unstable: N_stab={n_stab} exceeds {K_MAX_STEPS}")
    return n_eff


def american_price_only(typ: str, s: float, k: float, t: float, r: float, q: float, sig: float, steps: int) -> float:
    n = _n_effective(r, q, t, sig, steps)
    if (typ == "call" and q <= 0.0 and r >= 0.0) or (typ == "put" and r <= 0.0 and q >= 0.0):
        return max(bsm_eval(typ, s, k, t, r, q, sig)["price"], _intrinsic(typ, s, k))
    a0 = _crr_lattice(typ, s, k, t, r, q, sig, n, False)
    a1 = _crr_lattice(typ, s, k, t, r, q, sig, n + 1, False)
    eep = 0.5 * ((a0["A"] - a0["E"]) + (a1["A"] - a1["E"]))
    return max(bsm_eval(typ, s, k, t, r, q, sig)["price"] + eep, _intrinsic(typ, s, k))


def american_estimate(typ: str, s: float, k: float, t: float, r: float, q: float, sig: float, steps: int = 500,
                      with_vega: Optional[bool] = None) -> Dict[str, Any]:
    """The frozen §1.4 estimator ``max(BSM + EEP_lat, intrinsic)`` with control-variate Greeks and FD vega."""
    if not (K_MIN_STEPS <= steps <= K_MAX_STEPS):
        raise ValueError(f"steps must be in [{K_MIN_STEPS}, {K_MAX_STEPS}]")
    if not (s > 0 and k > 0 and t > 0 and sig > 0):
        raise ValueError("stub supports only the interior domain S, K, T, sigma > 0")
    n = _n_effective(r, q, t, sig, steps)
    l0, l1 = _crr_lattice(typ, s, k, t, r, q, sig, n), _crr_lattice(typ, s, k, t, r, q, sig, n + 1)
    bsm = bsm_eval(typ, s, k, t, r, q, sig)
    eep = 0.5 * ((l0["A"] - l0["E"]) + (l1["A"] - l1["E"]))
    intr = _intrinsic(typ, s, k)
    raw = bsm["price"] + eep
    floor = raw < intr
    price = max(raw, intr)
    delta = 0.5 * (l0["dA"] + l1["dA"]) - 0.5 * (l0["dE"] + l1["dE"]) + bsm["delta"]
    gamma = 0.5 * (l0["gA"] + l1["gA"]) - 0.5 * (l0["gE"] + l1["gE"]) + bsm["gamma"]
    if floor:
        delta, gamma = (1.0 if typ == "call" else -1.0), 0.0
    warnings: List[str] = []
    if n > steps:
        warnings.append(f"steps raised from {steps} to {n} for lattice stability (|r-q|*sqrt(dt) <= sigma/2)")
    if with_vega is None:
        with_vega = STUB_COMPUTE_VEGA
    h = min(0.01, sig / 2.0)
    vega: Optional[float] = None
    if not with_vega:
        warnings.append("stub: American vega finite difference not computed (STUB_COMPUTE_VEGA = False); returned as null")
    else:
        try:
            vega = 0.01 * (american_price_only(typ, s, k, t, r, q, sig + h, steps)
                           - american_price_only(typ, s, k, t, r, q, sig - h, steps)) / (2.0 * h)
        except (_NumericalFailure, ValueError):
            vega = None
            warnings.append("American vega finite difference failed; returned as null")
    return {"price": price, "delta": delta, "gamma": gamma, "vega": vega, "steps_effective": n,
            "crr_american_price": 0.5 * (l0["A"] + l1["A"]), "crr_european_price": 0.5 * (l0["E"] + l1["E"]),
            "bsm_european_price": bsm["price"], "early_exercise_premium": price - bsm["price"], "intrinsic": intr,
            "intrinsic_floor_applied": bool(floor), "warnings": warnings}


# --------------------------------------------------------------------------------------
# Bounds, Brent and the IV solver (spec §2)
# --------------------------------------------------------------------------------------
def american_sigma0_price(typ: str, s: float, k: float, t: float, r: float, q: float) -> float:
    """``V_A(sigma = 0)`` (spec §1.7 Case B): max over {0, T, tau*} of the discounted exercise value."""
    def f(tau: float) -> float:
        call = s * math.exp(-q * tau) - k * math.exp(-r * tau)
        return call if typ == "call" else -call

    cands = [0.0, t]
    if r * q > 0 and r != q:
        tau = math.log(r * k / (q * s)) / (r - q)
        if 0.0 < tau < t:
            cands.append(tau)
    return max(0.0, max(f(c) for c in cands))


def _bounds(style: str, typ: str, s: float, k: float, t: float, r: float, q: float) -> Tuple[float, float]:
    dq, dr = math.exp(-q * t), math.exp(-r * t)
    if style == "european":
        lb = max(0.0, s * dq - k * dr) if typ == "call" else max(0.0, k * dr - s * dq)
        return lb, (s * dq if typ == "call" else k * dr)
    lb = american_sigma0_price(typ, s, k, t, r, q)
    return lb, (s * max(1.0, dq) if typ == "call" else k * max(1.0, dr))


def _zbrent(f, x1: float, x2: float, f1: float, f2: float) -> Tuple[str, float, float, int]:
    a, b, c = x1, x2, x2
    fa, fb = f1, f2
    fc = fb
    d = e = 0.0
    for it in range(1, IV_MAX_ITER + 1):
        if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
            c, fc = a, fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2.0 * _EPS * abs(b) + 0.5 * IV_TOL_SIGMA
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or abs(fb) <= IV_TOL_PRICE:
            return "OK", b, fb, it
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            sfac = fb / fa
            if a == c:
                p, qq = 2.0 * xm * sfac, 1.0 - sfac
            else:
                qq, rr = fa / fc, fb / fc
                p = sfac * (2.0 * xm * qq * (qq - rr) - (b - a) * (rr - 1.0))
                qq = (qq - 1.0) * (rr - 1.0) * (sfac - 1.0)
            if p > 0:
                qq = -qq
            p = abs(p)
            if 2.0 * p < min(3.0 * xm * qq - abs(tol1 * qq), abs(e * qq)):
                e, d = d, p / qq
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a, fa = b, fb
        b += d if abs(d) > tol1 else math.copysign(tol1, xm)
        fb = f(b)
    return "NO_CONVERGENCE", b, fb, IV_MAX_ITER


def implied_vol(style: str, typ: str, s: float, k: float, t: float, r: float, q: float, price: float,
                steps: int = K_DEFAULT_STEPS) -> Dict[str, Any]:
    """Reference IV solver; returns the ``reason_code`` / ``iv`` / bracket fields of the spec's IV JSON."""
    if not (s > 0 and k > 0 and t >= 0 and all(math.isfinite(x) for x in (s, k, t, r, q))):
        raise ValueError("invalid arguments: need finite S, K, T, r, q with S > 0, K > 0, T >= 0")
    if style == "american" and not (K_MIN_STEPS <= steps <= K_MAX_STEPS):
        raise ValueError(f"steps must be in [{K_MIN_STEPS}, {K_MAX_STEPS}]")
    out: Dict[str, Any] = {"iv": None, "reason_code": "", "iterations": 0, "residual": None, "sigma_lo": None,
                           "sigma_hi": None, "lower_bound": None, "upper_bound": None,
                           "intrinsic": _intrinsic(typ, s, k), "steps_effective": None, "warnings": []}
    # OE-11: like the real CLI, ``steps_effective`` stays ``None`` (JSON null) for every pre-bracket rejection
    # (NONFINITE/NONPOSITIVE/EXPIRED/SUB_INTRINSIC and the bound-based codes) and is only populated once the
    # lattice has actually been evaluated at sigma_lo.

    def reject(code: str) -> Dict[str, Any]:
        out["reason_code"] = code
        return out

    if not math.isfinite(price):
        return reject("NONFINITE_PRICE")
    if price <= 0:
        return reject("NONPOSITIVE_PRICE")
    if t == 0:
        return reject("EXPIRED")
    lb, ub = _bounds(style, typ, s, k, t, r, q)
    out["lower_bound"], out["upper_bound"] = lb, ub
    tol_b = 1e-12 * max(s, k)
    if style == "american" and price < out["intrinsic"] - tol_b:
        return reject("SUB_INTRINSIC")
    if price < lb - tol_b:
        return reject("BELOW_LOWER_BOUND")
    if price <= lb + tol_b:
        return reject("AT_LOWER_BOUND")
    if price > ub + tol_b:
        return reject("ABOVE_UPPER_BOUND")
    if price >= ub - tol_b:
        return reject("AT_UPPER_BOUND")

    if style == "european":
        def model(sig: float) -> float:
            return bsm_eval(typ, s, k, t, r, q, sig)["price"]
        sig_lo, cap = 1e-4, 20.0
    else:
        def model(sig: float) -> float:
            return american_price_only(typ, s, k, t, r, q, sig, steps)
        sig_lo = max(1e-4, 2.0 * (1.0 + 1e-9) * abs(r - q) * math.sqrt(t / steps))
        cap = min(20.0, 600.0 / math.sqrt(t * (steps + 1)))
    try:
        f_lo = model(sig_lo) - price
        if style == "american":
            out["steps_effective"] = _n_effective(r, q, t, sig_lo, steps)
        if f_lo >= 0:
            out["sigma_lo"] = sig_lo
            return reject("BELOW_SIGMA_FLOOR")
        sig_hi = min(5.0, cap)
        f_hi = model(sig_hi) - price
        while f_hi <= 0 and sig_hi < cap:
            sig_hi = min(2.0 * sig_hi, cap)
            f_hi = model(sig_hi) - price
        out["sigma_lo"], out["sigma_hi"] = sig_lo, sig_hi
        if f_hi <= 0:
            return reject("ABOVE_SIGMA_CAP")
        code, root, froot, iters = _zbrent(lambda x: model(x) - price, sig_lo, sig_hi, f_lo, f_hi)
    except (_NumericalFailure, ValueError, ZeroDivisionError, OverflowError):
        return reject("NUMERICAL_FAILURE")
    out["iterations"] = iters
    if code == "OK":
        out.update(iv=root, residual=froot, reason_code="OK")
        return out
    return reject(code)


# --------------------------------------------------------------------------------------
# NDJSON framing
# --------------------------------------------------------------------------------------
def _num(req: Dict[str, Any], key: str) -> float:
    v = req.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise _Invalid(f"{key} must be a JSON number")
    return float(v)


class _Invalid(Exception):
    """Per-line ``INVALID_REQUEST``."""


def stub_batch_response(raw: str, line_no: int) -> Dict[str, Any]:
    """One NDJSON response for one request line (never raises)."""
    rid: Optional[str] = None
    try:
        try:
            req = json.loads(raw)
        except ValueError:
            raise _Invalid("malformed JSON") from None
        if not isinstance(req, dict):
            raise _Invalid("request must be a JSON object")
        if "id" in req:
            if not isinstance(req["id"], str) or len(req["id"]) > 256:
                raise _Invalid("id must be a string of at most 256 characters")
            rid = req["id"]
        unknown = set(req) - _REQUEST_KEYS
        if unknown:
            raise _Invalid(f"unknown key(s): {sorted(unknown)}")
        mode, exercise = req.get("mode", "price"), req.get("exercise", "european")
        if mode not in ("price", "iv") or exercise not in ("european", "american"):
            raise _Invalid("mode must be price|iv and exercise european|american")
        typ = req.get("type")
        if typ not in ("call", "put"):
            raise _Invalid("type must be 'call' or 'put'")
        s, k, t, r, q = (_num(req, key) for key in ("spot", "strike", "expiry", "rate", "dividend"))
        steps = req.get("steps")
        if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int)):
            raise _Invalid("steps must be a JSON integer")
        if mode == "price":
            if "market_price" in req:
                raise _Invalid("market_price is only valid in iv mode")
            if "vol" not in req:
                raise _Invalid("vol is required in price mode")
            vol = _num(req, "vol")
            if exercise == "european" and steps is not None:
                raise _Invalid("steps requires exercise american")
            if not all(math.isfinite(x) for x in (s, k, t, r, q, vol)) or s <= 0 or k <= 0 or t < 0 or vol < 0:
                raise ValueError("invalid arguments")
            inputs = {"type": typ, "spot": s, "strike": k, "expiry": t, "rate": r, "dividend": q, "vol": vol}
            if exercise == "european":
                res = bsm_eval(typ, s, k, t, r, q, vol) if t > 0 and vol > 0 else None
                if res is None:
                    raise ValueError("stub supports only the interior domain S, K, T, sigma > 0")
                body = {"ok": True, "inputs": inputs, **res, "vega_unit": "per_0.01_vol", "warnings": []}
            else:
                n_req = K_DEFAULT_STEPS if steps is None else steps
                est = american_estimate(typ, s, k, t, r, q, vol, n_req)
                inputs["steps"] = n_req
                body = {"ok": True, "mode": "price", "exercise": "american", "inputs": inputs, "price": est["price"],
                        "delta": est["delta"], "gamma": est["gamma"], "vega": est["vega"], "vega_unit": "per_0.01_vol",
                        "model": "crr_binomial", "smoothing": "average_n_n_plus_1", "estimator": "control_variate_bsm",
                        "steps_effective": est["steps_effective"], "crr_american_price": est["crr_american_price"],
                        "crr_european_price": est["crr_european_price"], "bsm_european_price": est["bsm_european_price"],
                        "early_exercise_premium": est["early_exercise_premium"], "intrinsic": est["intrinsic"],
                        "intrinsic_floor_applied": est["intrinsic_floor_applied"], "exercise_time": None,
                        "warnings": est["warnings"]}
        else:
            if "vol" in req:
                raise _Invalid("vol is forbidden in iv mode")
            if "market_price" not in req:
                raise _Invalid("market_price is required in iv mode")
            if exercise == "european" and steps is not None:
                raise _Invalid("steps requires exercise american")
            mp = _num(req, "market_price")
            n_req = K_DEFAULT_STEPS if steps is None else steps
            res = implied_vol(exercise, typ, s, k, t, r, q, mp, n_req)
            inputs = {"type": typ, "spot": s, "strike": k, "expiry": t, "rate": r, "dividend": q, "market_price": mp}
            if exercise == "american":
                inputs["steps"] = n_req
            body = {"ok": True, "mode": "iv", "exercise": exercise, "inputs": inputs, **res}
        return {"id": rid, "line": line_no, **body}
    except _Invalid as exc:
        err = {"error_code": "INVALID_REQUEST", "error": str(exc)}
    except _NumericalFailure as exc:
        err = {"error_code": "NUMERICAL_FAILURE", "error": str(exc)}
    except ValueError as exc:
        err = {"error_code": "INVALID_ARGUMENT", "error": str(exc)}
    return {"id": rid, "line": line_no, "ok": False, **err}


def stub_batch_text(payload: str) -> str:
    """Process a whole NDJSON payload (every input line, blank included, yields one output line)."""
    lines = payload.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return "".join(json.dumps(stub_batch_response(raw, i + 1), separators=(",", ":"), allow_nan=False) + "\n"
                   for i, raw in enumerate(lines))


def stub_cli_main(argv: Sequence[str], stdin: Any = None, stdout: Any = None) -> int:
    """``python <script> --batch-stdin`` entry point mimicking ``bsm_pricer_cli --batch-stdin``."""
    stdin = stdin if stdin is not None else sys.stdin
    stdout = stdout if stdout is not None else sys.stdout
    if list(argv) != ["--batch-stdin"]:
        stdout.write(json.dumps({"ok": False, "error": "stub supports only --batch-stdin"}) + "\n")
        return 2
    stdout.write(stub_batch_text(stdin.read()))
    stdout.flush()
    return 0


class StubBatchBridge(BatchPricerBridge):
    """In-process drop-in for :class:`BatchPricerBridge` (same encode / strict validation path, no subprocess)."""

    def __init__(self) -> None:           # no binary
        self.binary = None
        self.timeout = 0.0
        self.n_subprocesses = 0
        self.n_batches = 0
        self.n_requests = 0

    def _execute(self, payload: str) -> str:
        self.n_batches += 1
        self.n_requests += payload.count("\n")
        return stub_batch_text(payload)

    def provenance(self) -> Dict[str, Any]:
        return {"binary": "StubBatchBridge (pure-Python reference, NOT the C++ binary)", "n_batches": self.n_batches,
                "n_requests": self.n_requests}


# --------------------------------------------------------------------------------------
# SYNTHETIC leg fixture
# --------------------------------------------------------------------------------------
def load_spec(path: Path | str = FIXTURE_PATH) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _cached_legs(path: str) -> pd.DataFrame:
    spec = load_spec(path)
    sched = ms.weekly_schedule()
    rate, dte = float(spec["rate"]), int(spec["dte_days"])
    half, mid_steps = float(spec["half_spread_rel"]), int(spec["mid_generation_steps"])
    t_years = dte / 365.0
    rows: List[Dict[str, Any]] = []
    for ticker, ts in spec["tickers"].items():
        if ts.get("absent"):
            continue
        for k, widx in enumerate(spec["week_indices"]):
            item = sched[widx]
            d = item["scheduled_date"]
            spot = float(ts["spot"]) * (1.0 + 0.02 * ((k % 4) - 1.5) / 1.5)
            strike = float(round(spot * float(ts["strike_rel"])))
            v120, v60, v20 = float(ts["vol120"][k]), float(ts["vol120"][k]) * float(spec["vol60_factor"]), \
                float(ts["vol120"][k]) * float(spec["vol20_factor"])
            ratio = float(ts["iv_ratio"]) * (1.0 + float(spec["iv_ratio_wiggle"]) * (1 if k % 2 == 0 else -1))
            exdiv = k in ts.get("exdiv_weeks", [])
            q = float(ts["q"])
            for cp in ("call", "put"):
                mid_raw = american_estimate(cp, spot, strike, t_years, rate, q, v60 * ratio, mid_steps)["price"]
                bid, ask = mid_raw * (1.0 - half), mid_raw * (1.0 + half)
                mid = 0.5 * (bid + ask)
                rows.append({
                    "ticker": ticker, "sector": ts["sector"], "is_reference": ts["cohort"] == "reference",
                    "week_wednesday": item["week_wednesday"].isoformat(), "date": d.isoformat(), "option_type": cp,
                    "source": SOURCE, "spot": spot, "strike": strike,
                    "expiry": (d + dt.timedelta(days=dte)).isoformat(), "dte_days": dte, "T_years": t_years,
                    "rate_r": rate, "div_yield_q": q, "vol_20d": v20, "vol_60d": v60, "vol_120d": v120, "bid": bid,
                    "ask": ask, "mid": mid, "rel_spread": (ask - bid) / mid,
                    "model_20d": bsm_eval(cp, spot, strike, t_years, rate, q, v20)["price"],
                    "model_60d": bsm_eval(cp, spot, strike, t_years, rate, q, v60)["price"],
                    "ex_dividend_in_window_flag": exdiv, "paired_date": True})
    return pd.DataFrame(rows)


def build_fixture_legs(path: Path | str = FIXTURE_PATH) -> pd.DataFrame:
    """Deterministic SYNTHETIC M1D-style leg table (``source='offline_fixture'``; never market data)."""
    return _cached_legs(str(path)).copy()
