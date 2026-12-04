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
