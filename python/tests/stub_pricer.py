#!/usr/bin/env python
"""Test-only stand-in for ``bsm_pricer_cli`` (pure-Python reference BSM, same CLI + JSON contract).

Used to exercise the Python bridge/demo when no compiled binary is available.  It is NOT the
production pricer; the real binary is covered by ``test_real_pricer_integration.py``.
"""

from __future__ import annotations

import json
import math
import sys

FLAGS = ("--type", "--spot", "--strike", "--expiry", "--rate", "--dividend", "--vol")


def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def price(typ: str, s: float, k: float, t: float, r: float, q: float, sig: float) -> dict:
    sq = math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sig * sig) * t) / (sig * sq)
    d2 = d1 - sig * sq
    dq, dr = math.exp(-q * t), math.exp(-r * t)
    if typ == "call":
        p, delta = s * dq * _ncdf(d1) - k * dr * _ncdf(d2), dq * _ncdf(d1)
    else:
        p, delta = k * dr * _ncdf(-d2) - s * dq * _ncdf(-d1), -dq * _ncdf(-d1)
    return {"ok": True,
            "inputs": {"type": typ, "spot": s, "strike": k, "expiry": t, "rate": r, "dividend": q, "vol": sig},
            "price": p, "delta": delta, "gamma": dq * _npdf(d1) / (s * sig * sq),
            "vega": 0.01 * s * dq * sq * _npdf(d1), "vega_unit": "per_0.01_vol", "warnings": []}


def main(argv: list) -> int:
    try:
        if len(argv) != 14 or sorted(argv[0::2]) != sorted(FLAGS):
            raise ValueError("expected exactly the seven flags " + " ".join(FLAGS))
        a = dict(zip(argv[0::2], argv[1::2]))
        if a["--type"] not in ("call", "put"):
            raise ValueError("--type must be call or put")
        nums = {f: float(a[f]) for f in FLAGS[1:]}
        if not all(math.isfinite(v) for v in nums.values()):
            raise ValueError("non-finite input")
        if nums["--spot"] <= 0 or nums["--strike"] <= 0 or nums["--expiry"] <= 0 or nums["--vol"] <= 0:
            raise ValueError("stub supports only the interior domain S,K,T,sigma > 0")
        out = price(a["--type"], nums["--spot"], nums["--strike"], nums["--expiry"],
                    nums["--rate"], nums["--dividend"], nums["--vol"])
    except (ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
