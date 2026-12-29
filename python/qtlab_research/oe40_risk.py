"""OE-40 / OE-70: Offline Portfolio Risk and Scenario Engine with Durable Smile Binding.

Implements the frozen specification in ``docs/oe40_spec.md`` and the OE-70 reliability
contract in ``docs/oe70_spec.md`` using the compiled C++17 ``bsm_pricer_cli --batch-stdin``
binary unchanged through the public OE-11 bridges
(:class:`qtlab_research.pricer_bridge.BatchPricerBridge` and
:class:`qtlab_research.pricer_bridge.PersistentPricerBridge`).

Key contracts:
  * Strict JSON book schema validation (unknown keys rejected, missing markets rejected,
    option contracts must be true integers, American-only ``steps in [2, 20000]``,
    optional ``vol_source`` defaults to ``"flat"`` and rejects ``"smile:<slice_id>"`` unless
    an OE-31 slice registry or verified ``oe40.book.v2`` bound snapshot is supplied).
  * Durable immutable smile-slice binding (OE-70): every smile-marked position binds an
    immutable :class:`BoundSmileSlice` snapshot with a deterministic SHA-256 digest and strict
    underlying/date/maturity/market/forward/parameter consistency checks. Downstream
    evaluation uses ``pos.bound_smile`` authoritatively (never silently falling back to
    sticky-strike when external ``smile_slices`` is omitted) and detects any external drift.
  * Explicit curve & stress reliability diagnostics: raw total variance ``w(k)`` is evaluated
    directly with zero silent clamping (``w(k) <= 0`` becomes ``unusable_model_input`` and
    propagates ``exact_pnl_usd = None`` / ``scenario_status = "incomplete"``); base and shocked
    extrapolation and thin-slice fallbacks surface position IDs and counts across
    ``positions``, ``risk_table``, ``scenarios``, ``scenario_positions``, and Markdown reports.
  * Strict underlying separation: share-denominated exposures (``delta_shares``,
    ``gamma_shares_per_usd``) are summed ONLY within a single underlying; attempting to sum
    share exposures across distinct underlyings raises :class:`ValueError`. Cross-underlying
    totals are strictly USD-tagged (``cross_underlying_usd_total = True``) with explicit vega note.
  * 35-scenario instantaneous shock grid: spot ``x (1 + s)`` for ``s in {-10,-5,-1,0,1,5,10}%``
    x additive parallel vol ``{-5,-1,0,1,5}`` vol pts, applied jointly to all underlyings AND
    per underlying in isolation, with exact repricing vs. 1st- and 2nd-order Taylor residuals.
  * Mandatory structural invariants ``INV-1..INV-6`` checked with frozen tolerances.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import numbers
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from .pricer_bridge import (
    BatchPricerBridge,
    PersistentPricerBridge,
    PricerError,
    american_price_request,
    european_price_request,
)

# --------------------------------------------------------------------------------------
# Frozen specification constants (docs/oe40_spec.md & docs/oe70_spec.md)
# --------------------------------------------------------------------------------------
SPEC_REF = "docs/oe40_spec.md"
OE70_SPEC_REF = "docs/oe70_spec.md"
BOOK_SCHEMA_VERSION = "oe40.book.v2"
SURFACE_BOOK_SCHEMA_VERSION = "oe40.book.v3"
LEGACY_BOOK_SCHEMA_VERSION = "oe40.book.v1"

SPOT_SHOCKS_PCT: Tuple[int, ...] = (-10, -5, -1, 0, 1, 5, 10)
VOL_SHOCKS_PTS: Tuple[int, ...] = (-5, -1, 0, 1, 5)
K_MIN_STEPS = 2
K_MAX_STEPS = 20000
K_DEFAULT_STEPS = 500
DEFAULT_OPTION_MULTIPLIER = 100

# OE-70 smile-slice binding & model parameter tolerances
SMILE_T_ABS_TOL = 1e-6
SMILE_DATE_T_TOL = 1.0 / 365.0
SMILE_SPOT_REL_TOL = 1e-8
SMILE_RATE_ABS_TOL = 1e-8
SMILE_F_REL_TOL = 1e-6
SMILE_QTV_C2_TOL = -1e-12
SMILE_SVI_LEE_TOL = 1e-9

VEGA_CROSS_UNDERLYING_NOTE = "parallel vol shock across underlyings; not a hedge ratio"
SHARE_CROSS_UNDERLYING_NOTE = "not_applicable_incompatible_underlyings"

# Frozen invariant tolerances (§6)
INV1_REL_TOL = 1e-12
INV5_REL_TOL = 1e-12
INV4_EURO_H_S_REL = 1e-4
INV4_EURO_H_SIGMA = 1e-4
INV4_EURO_DELTA_TOL = 1e-6
INV4_EURO_GAMMA_S_TOL = 1e-4
INV4_EURO_VEGA_S_TOL = 1e-6

INV4_AMER_H_S_REL = 1e-2
INV4_AMER_DELTA_TOL = 2e-3
INV4_AMER_GAMMA_REL_TOL = 2e-2
INV4_AMER_GAMMA_ABS_TOL = 2e-3
INV4_AMER_VEGA_S_TOL = 1e-12

SMOOTH_MAX_ABS_LOG_MONEYNESS = 0.3
SMOOTH_MIN_T = 7.0 / 365.0
SMOOTH_MIN_SIGMA = 0.10
SMOOTH_MAX_SIGMA = 1.0
SMOOTH_AMER_MIN_TIME_VAL_REL = 1e-3

_BOOK_REQUIRED_KEYS = {"valuation_label", "currency", "markets", "positions"}
_BOOK_OPTIONAL_KEYS = {
    "schema_version", "valuation_date",
    "bound_smile_slices", "bound_smile_digests",
    "bound_surfaces", "bound_surface_digests",
}
_BOOK_KEYS = _BOOK_REQUIRED_KEYS | _BOOK_OPTIONAL_KEYS
_MARKET_KEYS = {"spot", "rate", "dividend"}
_OPTION_KEYS = {
    "id", "underlying", "instrument", "type", "exercise", "strike", "expiry", "expiry_date",
    "vol", "steps", "quantity", "multiplier", "vol_source", "smile_stickiness",
}
_OPTION_REQUIRED = {"id", "underlying", "instrument", "type", "exercise", "strike", "expiry", "quantity"}
_SMILE_STICKINESS_VALUES = ("sticky_strike", "sticky_moneyness")
_STOCK_KEYS = {"id", "underlying", "instrument", "quantity", "multiplier"}
_STOCK_REQUIRED = {"id", "underlying", "instrument", "quantity"}

_SLICE_REQUIRED_KEYS = {
    "slice_id", "ticker", "date", "expiry", "spot", "rate", "dividend",
    "T_years", "F", "k_min", "k_max", "feasibility", "model_selected",
    "flat_sigma", "qtv_params", "svi_params",
}
_QTV_PARAM_KEYS = ("c0", "c1", "c2")
_SVI_PARAM_KEYS = ("a", "b", "rho", "m", "sigma")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_EXTRAPOLATED_CURVE_STATUSES = frozenset({"outside_support", "thin_slice", "thin_slice_outside_support"})
_STRESS_FLAGGED_FLAGS = frozenset({
    "smile_extrapolated", "thin_slice", "unusable_model_input",
    "pricing_failure", "invalid_vol_shock", "invalid_spot",
    "outside_surface_support", "outside_bracket_support",
    "invalid_stressed_surface", "unusable_vol_shock_unidentified_iv", "price_only",
})
_UNRELIABLE_MARK_FLAGS = _STRESS_FLAGGED_FLAGS | frozenset({"undefined_greek"})

BridgeLike = Union[BatchPricerBridge, PersistentPricerBridge]


class InvalidBookError(ValueError):
    """Strict book schema validation error (``INVALID_BOOK``)."""


class SmileHookDisabledError(InvalidBookError):
    """Raised when ``vol_source='smile:<slice_id>'`` is requested without smile slices."""


class SmileBindingMismatchError(InvalidBookError):
    """Raised when an external slice registry, embedded digest, or forged BookSpec conflicts with bound slices."""


class SurfaceHookDisabledError(InvalidBookError):
    """Raised when ``vol_source='surface:<surface_id>'`` is requested without calibrated surfaces."""


class SurfaceBindingMismatchError(InvalidBookError):
    """Raised when an external surface registry, embedded digest, or forged BookSpec conflicts with bound surfaces."""


# --------------------------------------------------------------------------------------
# Helpers for strict scalar / date / JSON validation
# --------------------------------------------------------------------------------------
def _is_true_int(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, numbers.Integral)


def _is_finite_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _canonical_float(x: float) -> float:
    f = float(x)
    return 0.0 if f == 0.0 else f


def _parse_strict_iso_date(val: Any, field_name: str) -> datetime.date:
    if not isinstance(val, str) or not _ISO_DATE_RE.match(val):
        raise InvalidBookError(
            f"INVALID_BOOK: {field_name} must be a strict ISO date 'YYYY-MM-DD', got {val!r}"
        )
    try:
        return datetime.date.fromisoformat(val)
    except ValueError as exc:
        raise InvalidBookError(f"INVALID_BOOK: {field_name} is not a valid calendar date ({exc})") from None


def _reject_json_constant(name: str) -> Any:
    raise InvalidBookError(f"INVALID_BOOK: non-standard JSON constant {name!r} is not allowed")


# --------------------------------------------------------------------------------------
# Schema dataclasses & immutable BoundSmileSlice (OE-40 §2/§7 + OE-70)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BoundSmileSlice:
    """Immutable, digest-verified OE-31 single-expiry smile slice snapshot."""

    slice_id: str
    ticker: str
    date: str
    expiry: str
    spot: float
    rate: float
    dividend: float
    T_years: float
    F: float
    k_min: float
    k_max: float
    feasibility: str
    model_selected: str
    flat_sigma: Optional[float]
    qtv_params: Optional[Mapping[str, float]] = None
    svi_params: Optional[Mapping[str, float]] = None
    sha256: str = ""

    def __post_init__(self) -> None:
        if self.qtv_params is not None and isinstance(self.qtv_params, Mapping):
            frozen_qtv = MappingProxyType({
                k: (_canonical_float(v) if _is_finite_number(v) else v)
                for k, v in self.qtv_params.items()
            })
            object.__setattr__(self, "qtv_params", frozen_qtv)
        if self.svi_params is not None and isinstance(self.svi_params, Mapping):
            frozen_svi = MappingProxyType({
                k: (_canonical_float(v) if _is_finite_number(v) else v)
                for k, v in self.svi_params.items()
            })
            object.__setattr__(self, "svi_params", frozen_svi)
        for attr in ("spot", "rate", "dividend", "T_years", "F", "k_min", "k_max"):
            val = getattr(self, attr)
            if _is_finite_number(val):
                object.__setattr__(self, attr, _canonical_float(val))
        if self.flat_sigma is not None and _is_finite_number(self.flat_sigma):
            object.__setattr__(self, "flat_sigma", _canonical_float(self.flat_sigma))

        try:
            digest = hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()
        except (ValueError, TypeError, KeyError):
            digest = ""
        if self.sha256 and self.sha256 != digest:
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: BoundSmileSlice {self.slice_id!r} sha256 mismatch "
                f"(given {self.sha256!r} != computed {digest!r})"
            )
        object.__setattr__(self, "sha256", digest)

    def canonical_dict(self) -> Dict[str, Any]:
        return {
            "slice_id": self.slice_id,
            "ticker": self.ticker,
            "date": self.date,
            "expiry": self.expiry,
            "spot": _canonical_float(self.spot) if _is_finite_number(self.spot) else self.spot,
            "rate": _canonical_float(self.rate) if _is_finite_number(self.rate) else self.rate,
            "dividend": _canonical_float(self.dividend) if _is_finite_number(self.dividend) else self.dividend,
            "T_years": _canonical_float(self.T_years) if _is_finite_number(self.T_years) else self.T_years,
            "F": _canonical_float(self.F) if _is_finite_number(self.F) else self.F,
            "k_min": _canonical_float(self.k_min) if _is_finite_number(self.k_min) else self.k_min,
            "k_max": _canonical_float(self.k_max) if _is_finite_number(self.k_max) else self.k_max,
            "feasibility": self.feasibility,
            "model_selected": self.model_selected,
            "flat_sigma": (
                None if self.flat_sigma is None
                else (_canonical_float(self.flat_sigma) if _is_finite_number(self.flat_sigma) else self.flat_sigma)
            ),
            "qtv_params": (
                None if self.qtv_params is None
                else (
                    {k: (_canonical_float(v) if _is_finite_number(v) else v) for k, v in self.qtv_params.items()}
                    if isinstance(self.qtv_params, Mapping)
                    else self.qtv_params
                )
            ),
            "svi_params": (
                None if self.svi_params is None
                else (
                    {k: (_canonical_float(v) if _is_finite_number(v) else v) for k, v in self.svi_params.items()}
                    if isinstance(self.svi_params, Mapping)
                    else self.svi_params
                )
            ),
        }

    def canonical_json(self) -> str:
        return json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def to_dict(self) -> Dict[str, Any]:
        return self.canonical_dict()

    @classmethod
    def from_registry_entry(cls, registry_key: str, entry: Any) -> "BoundSmileSlice":
        if not isinstance(registry_key, str) or not registry_key.strip():
            raise InvalidBookError(f"INVALID_BOOK: smile slice registry key must be a non-empty string, got {registry_key!r}")
        if not isinstance(entry, Mapping):
            raise InvalidBookError(f"INVALID_BOOK: smile slice {registry_key!r} must be an object, got {type(entry).__name__}")

        keys = set(entry.keys())
        unk = sorted(keys - _SLICE_REQUIRED_KEYS)
        if unk:
            raise InvalidBookError(f"INVALID_BOOK: unknown key(s) in smile slice {registry_key!r}: {unk}")
        miss = sorted(_SLICE_REQUIRED_KEYS - keys)
        if miss:
            raise InvalidBookError(f"INVALID_BOOK: missing required key(s) in smile slice {registry_key!r}: {miss}")

        slice_id = entry["slice_id"]
        if not isinstance(slice_id, str) or not slice_id.strip():
            raise InvalidBookError(f"INVALID_BOOK: smile slice {registry_key!r}.slice_id must be a non-empty string")
        if slice_id != registry_key:
            raise InvalidBookError(
                f"INVALID_BOOK: smile slice key {registry_key!r} does not match entry slice_id {slice_id!r}"
            )

        ticker = entry["ticker"]
        if not isinstance(ticker, str) or not ticker.strip():
            raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r}.ticker must be a non-empty string")

        val_d = _parse_strict_iso_date(entry["date"], f"smile_slices[{slice_id!r}].date")
        exp_d = _parse_strict_iso_date(entry["expiry"], f"smile_slices[{slice_id!r}].expiry")
        if exp_d <= val_d:
            raise InvalidBookError(
                f"INVALID_BOOK: smile slice {slice_id!r} expiry {entry['expiry']!r} must be strictly after date {entry['date']!r}"
            )

        for num_k in ("spot", "rate", "dividend", "T_years", "F", "k_min", "k_max"):
            if not _is_finite_number(entry[num_k]):
                raise InvalidBookError(
                    f"INVALID_BOOK: smile slice {slice_id!r}.{num_k} must be a finite number, got {entry[num_k]!r}"
                )

        spot = float(entry["spot"])
        rate = float(entry["rate"])
        dividend = float(entry["dividend"])
        t_years = float(entry["T_years"])
        fwd = float(entry["F"])
        k_min = float(entry["k_min"])
        k_max = float(entry["k_max"])

        if spot <= 0.0:
            raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r}.spot must be > 0, got {spot!r}")
        if t_years <= 0.0:
            raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r}.T_years must be > 0, got {t_years!r}")
        if fwd <= 0.0:
            raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r}.F must be > 0, got {fwd!r}")

        t_act365 = (exp_d - val_d).days / 365.0
        if abs(t_years - t_act365) > SMILE_DATE_T_TOL:
            raise InvalidBookError(
                f"INVALID_BOOK: smile slice {slice_id!r} T_years={t_years:.8g} inconsistent with "
                f"ACT/365 ({entry['date']} -> {entry['expiry']} = {t_act365:.8g}, tol={SMILE_DATE_T_TOL:.8g})"
            )

        f_expected = spot * math.exp((rate - dividend) * t_years)
        if not math.isfinite(f_expected) or abs(fwd - f_expected) > SMILE_F_REL_TOL * max(abs(f_expected), 1.0):
            raise InvalidBookError(
                f"INVALID_BOOK: smile slice {slice_id!r} forward F={fwd:.10g} inconsistent with "
                f"S*exp((r-q)*T)={f_expected:.10g} (rel_tol={SMILE_F_REL_TOL})"
            )

        feasibility = entry["feasibility"]
        if feasibility not in ("feasible", "thin"):
            raise InvalidBookError(
                f"INVALID_BOOK: smile slice {slice_id!r}.feasibility must be 'feasible' or 'thin', got {feasibility!r}"
            )
        if feasibility == "feasible":
            if not (k_min < k_max):
                raise InvalidBookError(
                    f"INVALID_BOOK: feasible smile slice {slice_id!r} requires k_min < k_max, got [{k_min!r}, {k_max!r}]"
                )
        else:
            if not (k_min <= k_max):
                raise InvalidBookError(
                    f"INVALID_BOOK: thin smile slice {slice_id!r} requires k_min <= k_max, got [{k_min!r}, {k_max!r}]"
                )

        model_selected = entry["model_selected"]
        if model_selected not in ("FLAT", "QTV", "SVI"):
            raise InvalidBookError(
                f"INVALID_BOOK: smile slice {slice_id!r}.model_selected must be 'FLAT', 'QTV', or 'SVI', got {model_selected!r}"
            )
        if feasibility == "thin" and model_selected != "FLAT":
            raise InvalidBookError(
                f"INVALID_BOOK: thin smile slice {slice_id!r} must use model_selected='FLAT', got {model_selected!r}"
            )

        flat_raw = entry["flat_sigma"]
        flat_sigma: Optional[float]
        if flat_raw is None:
            if model_selected == "FLAT":
                raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r} FLAT model requires finite flat_sigma > 0")
            flat_sigma = None
        else:
            if not _is_finite_number(flat_raw) or float(flat_raw) <= 0.0:
                raise InvalidBookError(
                    f"INVALID_BOOK: smile slice {slice_id!r}.flat_sigma must be finite > 0, got {flat_raw!r}"
                )
            flat_sigma = float(flat_raw)

        qtv_raw = entry["qtv_params"]
        qtv_clean: Optional[Dict[str, float]] = None
        if qtv_raw is not None:
            if not isinstance(qtv_raw, Mapping):
                raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r}.qtv_params must be an object or null")
            if set(qtv_raw.keys()) != set(_QTV_PARAM_KEYS):
                raise InvalidBookError(
                    f"INVALID_BOOK: smile slice {slice_id!r}.qtv_params must have exact keys {list(_QTV_PARAM_KEYS)}, "
                    f"got {sorted(qtv_raw.keys())}"
                )
            qtv_clean = {}
            for pk in _QTV_PARAM_KEYS:
                if not _is_finite_number(qtv_raw[pk]):
                    raise InvalidBookError(
                        f"INVALID_BOOK: smile slice {slice_id!r}.qtv_params.{pk} must be finite, got {qtv_raw[pk]!r}"
                    )
                qtv_clean[pk] = float(qtv_raw[pk])

        svi_raw = entry["svi_params"]
        svi_clean: Optional[Dict[str, float]] = None
        if svi_raw is not None:
            if not isinstance(svi_raw, Mapping):
                raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r}.svi_params must be an object or null")
            if set(svi_raw.keys()) != set(_SVI_PARAM_KEYS):
                raise InvalidBookError(
                    f"INVALID_BOOK: smile slice {slice_id!r}.svi_params must have exact keys {list(_SVI_PARAM_KEYS)}, "
                    f"got {sorted(svi_raw.keys())}"
                )
            svi_clean = {}
            for pk in _SVI_PARAM_KEYS:
                if not _is_finite_number(svi_raw[pk]):
                    raise InvalidBookError(
                        f"INVALID_BOOK: smile slice {slice_id!r}.svi_params.{pk} must be finite, got {svi_raw[pk]!r}"
                    )
                svi_clean[pk] = float(svi_raw[pk])

        if model_selected == "QTV":
            if qtv_clean is None:
                raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r} QTV model requires qtv_params")
            if qtv_clean["c2"] < SMILE_QTV_C2_TOL:
                raise InvalidBookError(
                    f"INVALID_BOOK: smile slice {slice_id!r} QTV c2={qtv_clean['c2']!r} violates c2 >= {SMILE_QTV_C2_TOL}"
                )
        elif model_selected == "SVI":
            if svi_clean is None:
                raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r} SVI model requires svi_params")
            b_v, rho_v, sig_v = svi_clean["b"], svi_clean["rho"], svi_clean["sigma"]
            if b_v < 0.0:
                raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r} SVI b={b_v!r} must be >= 0")
            if abs(rho_v) >= 1.0:
                raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r} SVI |rho|={abs(rho_v)!r} must be < 1")
            if sig_v <= 0.0:
                raise InvalidBookError(f"INVALID_BOOK: smile slice {slice_id!r} SVI sigma={sig_v!r} must be > 0")
            if b_v * (1.0 + abs(rho_v)) > 2.0 + SMILE_SVI_LEE_TOL:
                raise InvalidBookError(
                    f"INVALID_BOOK: smile slice {slice_id!r} SVI violates Lee wing bound "
                    f"b*(1+|rho|)={b_v * (1.0 + abs(rho_v)):.10g} > 2+{SMILE_SVI_LEE_TOL}"
                )

        return cls(
            slice_id=slice_id,
            ticker=ticker,
            date=str(entry["date"]),
            expiry=str(entry["expiry"]),
            spot=spot,
            rate=rate,
            dividend=dividend,
            T_years=t_years,
            F=fwd,
            k_min=k_min,
            k_max=k_max,
            feasibility=feasibility,
            model_selected=model_selected,
            flat_sigma=flat_sigma,
            qtv_params=qtv_clean,
            svi_params=svi_clean,
        )

    def evaluate_at_k(self, k: float) -> Tuple[Optional[float], str, bool, str]:
        """Evaluate raw total variance ``w(k)`` directly (NO silent clamping).

        Returns ``(sigma_or_None, status, extrapolated_bool, reason)``.
        """
        if not _is_finite_number(k):
            return None, "unusable_model_input", True, f"non_finite_k:{k!r}"
        kv = float(k)

        if not _is_finite_number(self.T_years) or float(self.T_years) <= 0.0:
            return None, "unusable_model_input", True, f"invalid_T_years:{self.T_years!r}"
        t_years = float(self.T_years)

        if not _is_finite_number(self.k_min) or not _is_finite_number(self.k_max):
            return None, "unusable_model_input", True, f"non_finite_support:[{self.k_min!r},{self.k_max!r}]"
        k_min = float(self.k_min)
        k_max = float(self.k_max)

        if self.model_selected == "FLAT":
            if not _is_finite_number(self.flat_sigma) or float(self.flat_sigma) <= 0.0:
                return None, "unusable_model_input", True, f"invalid_flat_sigma:{self.flat_sigma!r}"
            flat_sig = float(self.flat_sigma)
            w = flat_sig * flat_sig * t_years
        elif self.model_selected == "QTV":
            if not isinstance(self.qtv_params, Mapping):
                return None, "unusable_model_input", True, "missing_qtv_params"
            missing = [pk for pk in _QTV_PARAM_KEYS if pk not in self.qtv_params]
            if missing:
                return None, "unusable_model_input", True, f"missing_qtv_param_keys:{missing}"
            if any(not _is_finite_number(self.qtv_params[pk]) for pk in _QTV_PARAM_KEYS):
                return None, "unusable_model_input", True, "non_finite_qtv_params"
            c0 = float(self.qtv_params["c0"])
            c1 = float(self.qtv_params["c1"])
            c2 = float(self.qtv_params["c2"])
            w = c0 + c1 * kv + c2 * kv * kv
        elif self.model_selected == "SVI":
            if not isinstance(self.svi_params, Mapping):
                return None, "unusable_model_input", True, "missing_svi_params"
            missing = [pk for pk in _SVI_PARAM_KEYS if pk not in self.svi_params]
            if missing:
                return None, "unusable_model_input", True, f"missing_svi_param_keys:{missing}"
            if any(not _is_finite_number(self.svi_params[pk]) for pk in _SVI_PARAM_KEYS):
                return None, "unusable_model_input", True, "non_finite_svi_params"
            a_v = float(self.svi_params["a"])
            b_v = float(self.svi_params["b"])
            rho_v = float(self.svi_params["rho"])
            m_v = float(self.svi_params["m"])
            sig_v = float(self.svi_params["sigma"])
            dk = kv - m_v
            w = a_v + b_v * (rho_v * dk + math.sqrt(dk * dk + sig_v * sig_v))
        else:
            return None, "unusable_model_input", True, f"unsupported_model:{self.model_selected!r}"

        if not math.isfinite(w) or w <= 0.0:
            return None, "unusable_model_input", True, f"non_positive_total_variance:w({kv:.8g})={w!r}"

        sigma = math.sqrt(w / t_years)
        if not math.isfinite(sigma) or sigma <= 0.0:
            return None, "unusable_model_input", True, f"invalid_sigma:sigma({kv:.8g})={sigma!r}"

        in_range = (k_min <= kv <= k_max)
        if self.feasibility == "thin":
            status = "thin_slice" if in_range else "thin_slice_outside_support"
            reason = f"thin_slice_flat_fallback(k={kv:.8g},support=[{k_min:.8g},{k_max:.8g}])"
            return float(sigma), status, True, reason

        if in_range:
            return float(sigma), "in_support", False, ""
        side = "below_k_min" if kv < k_min else "above_k_max"
        reason = f"k={kv:.8g}_{side}[{k_min:.8g},{k_max:.8g}]"
        return float(sigma), "outside_support", True, reason


@dataclass(frozen=True)
class BoundSurface:
    """Immutable, digest-verified OE-80 multi-expiry European surface snapshot."""

    surface_id: str
    model: str
    ticker: str
    valuation_date: str
    day_count: str
    exercise: str
    dividend_model: str
    split_basis_status: str
    spot: float
    rate: float
    dividend: float
    T_grid: Tuple[float, ...]
    x_grid: Tuple[float, ...]
    c_grid: Tuple[Tuple[float, ...], ...]
    support: Mapping[str, Any]
    interpolation_method: str
    repair_applied: bool
    sha256: str
    _raw_surface_json: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.support, Mapping) and not isinstance(self.support, MappingProxyType):
            object.__setattr__(self, "support", MappingProxyType(dict(self.support)))
        object.__setattr__(self, "T_grid", tuple(float(t) for t in self.T_grid))
        object.__setattr__(self, "x_grid", tuple(float(x) for x in self.x_grid))
        object.__setattr__(self, "c_grid", tuple(tuple(float(v) for v in row) for row in self.c_grid))
        self._verify_internal_consistency()

    def _verify_internal_consistency(self) -> Any:
        """Verify SHA-256 and exact parity of EVERY public field against ``_raw_surface_json``."""
        if not isinstance(self._raw_surface_json, str) or not self._raw_surface_json.strip():
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: BoundSurface {self.surface_id!r} missing _raw_surface_json payload"
            )
        try:
            cal = self.to_calibrated_surface()
        except Exception as exc:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: BoundSurface {self.surface_id!r} payload invalid ({exc})"
            ) from None
        if cal.sha256 != self.sha256:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: BoundSurface {self.surface_id!r} sha256 {self.sha256!r} != recomputed {cal.sha256!r}"
            )
        if not cal.expiries:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: BoundSurface {self.surface_id!r} payload has empty expiries"
            )
        e0 = cal.expiries[0]
        expected_fields: Dict[str, Any] = {
            "surface_id": cal.surface_id,
            "model": cal.model,
            "ticker": cal.ticker,
            "valuation_date": cal.valuation_date,
            "day_count": cal.day_count,
            "exercise": cal.exercise,
            "dividend_model": cal.dividend_model,
            "split_basis_status": cal.split_basis_status,
            "spot": float(cal.spot),
            "rate": float(e0["rate"]),
            "dividend": float(e0["dividend"]),
            "T_grid": tuple(float(e["T_years"]) for e in cal.expiries),
            "x_grid": tuple(float(x) for x in cal.x_grid),
            "c_grid": tuple(tuple(float(v) for v in row) for row in cal.c_grid),
            "interpolation_method": cal.interpolation_method,
            "repair_applied": bool(cal.repair_applied),
        }
        for fname, expected in expected_fields.items():
            actual = getattr(self, fname)
            if actual != expected:
                raise SurfaceBindingMismatchError(
                    f"SURFACE_BINDING_MISMATCH: BoundSurface {self.surface_id!r} field {fname!r} disagrees with "
                    f"verified _raw_surface_json payload"
                )
        try:
            sup_actual = json.dumps(dict(self.support), sort_keys=True, separators=(",", ":"), allow_nan=False)
            sup_expected = json.dumps(dict(cal.support), sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: BoundSurface {self.surface_id!r} support non-canonical ({exc})"
            ) from None
        if sup_actual != sup_expected:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: BoundSurface {self.surface_id!r} field 'support' disagrees with "
                f"verified _raw_surface_json payload"
            )
        return cal

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(self._raw_surface_json)

    def to_calibrated_surface(self) -> Any:
        from . import oe80_surface as oe80
        raw = self.to_dict()
        return oe80.CalibratedSurface(
            schema_version=str(raw["schema_version"]),
            surface_id=str(raw["surface_id"]),
            model=str(raw["model"]),
            status=str(raw["status"]),
            ticker=str(raw["ticker"]),
            valuation_date=str(raw["valuation_date"]),
            currency=str(raw["currency"]),
            day_count=str(raw["day_count"]),
            exercise=str(raw["exercise"]),
            dividend_model=str(raw["dividend_model"]),
            split_basis_status=str(raw["split_basis_status"]),
            spot=float(raw["spot"]),
            interpolation_method=str(raw["interpolation_method"]),
            proof_level=str(raw["proof_level"]),
            repair_applied=bool(raw["repair_applied"]),
            qualifies_bid_ask=bool(raw["qualifies_bid_ask"]),
            expiries=tuple(raw["expiries"]),
            x_grid=tuple(float(x) for x in raw["x_grid"]),
            c_grid=tuple(tuple(float(v) for v in row) for row in raw["c_grid"]),
            support=dict(raw["support"]),
            model_params=dict(raw["model_params"]),
            no_arbitrage_audit=dict(raw["no_arbitrage_audit"]),
            quote_fit_audit=dict(raw["quote_fit_audit"]),
            repair_audit=dict(raw["repair_audit"]),
            diagnostics=dict(raw["diagnostics"]),
            sha256=str(raw["sha256"]),
        )

    @classmethod
    def from_surface_entry(cls, registry_key: str, entry: Any) -> "BoundSurface":
        import numpy as np
        from . import oe80_surface as oe80

        if not isinstance(registry_key, str) or not registry_key.strip():
            raise InvalidBookError(f"INVALID_BOOK: surface registry key must be non-empty string, got {registry_key!r}")
        if isinstance(entry, oe80.CalibratedSurface):
            raw = entry.to_dict()
        elif isinstance(entry, BoundSurface):
            raw = entry.to_dict()
        elif isinstance(entry, Mapping):
            raw = dict(entry)
        else:
            raise InvalidBookError(f"INVALID_BOOK: surface {registry_key!r} must be a CalibratedSurface or mapping")

        if raw.get("surface_id") != registry_key:
            raise InvalidBookError(
                f"INVALID_BOOK: surface key {registry_key!r} != entry surface_id {raw.get('surface_id')!r}"
            )
        if raw.get("status") not in ("ok", "repaired"):
            raise InvalidBookError(
                f"INVALID_BOOK: surface {registry_key!r} status={raw.get('status')!r} is not usable (must be 'ok' or 'repaired')"
            )
        if raw.get("day_count") != "ACT/365":
            raise InvalidBookError(f"INVALID_BOOK: surface {registry_key!r} day_count must be 'ACT/365'")
        if raw.get("exercise") != "european":
            raise InvalidBookError(f"INVALID_BOOK: surface {registry_key!r} exercise must be 'european'")
        if raw.get("dividend_model") != "continuous_yield":
            raise InvalidBookError(f"INVALID_BOOK: surface {registry_key!r} dividend_model must be 'continuous_yield'")
        if raw.get("split_basis_status") not in ("verified", "verified_raw_basis"):
            raise InvalidBookError(f"INVALID_BOOK: surface {registry_key!r} split_basis_status unverified")
        _parse_strict_iso_date(raw.get("valuation_date"), f"surfaces[{registry_key!r}].valuation_date")
        if not _is_finite_number(raw.get("spot")) or float(raw["spot"]) <= 0.0:
            raise InvalidBookError(f"INVALID_BOOK: surface {registry_key!r} spot must be finite > 0")

        try:
            cal = oe80.CalibratedSurface(
                schema_version=str(raw["schema_version"]),
                surface_id=str(raw["surface_id"]),
                model=str(raw["model"]),
                status=str(raw["status"]),
                ticker=str(raw["ticker"]),
                valuation_date=str(raw["valuation_date"]),
                currency=str(raw.get("currency", "USD")),
                day_count=str(raw["day_count"]),
                exercise=str(raw["exercise"]),
                dividend_model=str(raw["dividend_model"]),
                split_basis_status=str(raw["split_basis_status"]),
                spot=float(raw["spot"]),
                interpolation_method=str(raw["interpolation_method"]),
                proof_level=str(raw["proof_level"]),
                repair_applied=bool(raw["repair_applied"]),
                qualifies_bid_ask=bool(raw["qualifies_bid_ask"]),
                expiries=tuple(raw["expiries"]),
                x_grid=tuple(float(x) for x in raw["x_grid"]),
                c_grid=tuple(tuple(float(v) for v in row) for row in raw["c_grid"]),
                support=dict(raw["support"]),
                model_params=dict(raw["model_params"]),
                no_arbitrage_audit=dict(raw["no_arbitrage_audit"]),
                quote_fit_audit=dict(raw["quote_fit_audit"]),
                repair_audit=dict(raw["repair_audit"]),
                diagnostics=dict(raw["diagnostics"]),
                sha256=str(raw.get("sha256", "")),
            )
        except ValueError as exc:
            if "sha256 mismatch" in str(exc):
                raise SurfaceBindingMismatchError(f"SURFACE_BINDING_MISMATCH: {exc}") from None
            raise InvalidBookError(f"INVALID_BOOK: malformed surface {registry_key!r} ({exc})") from None
        except (KeyError, TypeError) as exc:
            raise InvalidBookError(f"INVALID_BOOK: missing/invalid fields in surface {registry_key!r} ({exc})") from None

        if len(cal.expiries) == 0 or len(cal.x_grid) < 2 or len(cal.c_grid) != len(cal.expiries):
            raise InvalidBookError(f"INVALID_BOOK: surface {registry_key!r} has empty or malformed grid")

        x_arr = np.array(cal.x_grid, dtype=np.float64)
        T_arr = np.array([float(e["T_years"]) for e in cal.expiries], dtype=np.float64)
        c_arr = np.array(cal.c_grid, dtype=np.float64)
        if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(T_arr)) and np.all(np.isfinite(c_arr))):
            raise InvalidBookError(f"INVALID_BOOK: surface {registry_key!r} contains non-finite grid entries")
        audit = oe80.audit_normalized_call_grid(x_arr, T_arr, c_arr, tol=1e-8)
        if not audit["ok"]:
            raise InvalidBookError(
                f"INVALID_BOOK: surface {registry_key!r} failed static no-arbitrage audit ({audit})"
            )

        e0 = cal.expiries[0]
        raw_clean = cal.to_dict()
        raw_json = json.dumps(raw_clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return cls(
            surface_id=cal.surface_id,
            model=cal.model,
            ticker=cal.ticker,
            valuation_date=cal.valuation_date,
            day_count=cal.day_count,
            exercise=cal.exercise,
            dividend_model=cal.dividend_model,
            split_basis_status=cal.split_basis_status,
            spot=float(cal.spot),
            rate=float(e0["rate"]),
            dividend=float(e0["dividend"]),
            T_grid=tuple(float(t) for t in T_arr),
            x_grid=tuple(float(x) for x in x_arr),
            c_grid=tuple(tuple(float(v) for v in row) for row in c_arr),
            support=dict(cal.support),
            interpolation_method=cal.interpolation_method,
            repair_applied=bool(cal.repair_applied),
            sha256=cal.sha256,
            _raw_surface_json=raw_json,
        )


def load_surfaces(path: Path | str) -> Dict[str, Dict[str, Any]]:
    """Load either a single serialized OE-80 surface JSON or a mapping ``{surface_id: surface_dict}``."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        obj = json.loads(text, parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise InvalidBookError(f"INVALID_BOOK: malformed surfaces JSON ({exc})") from None
    if not isinstance(obj, dict):
        raise InvalidBookError("INVALID_BOOK: surfaces JSON must be an object")
    if "surface_id" in obj and "c_grid" in obj:
        return {str(obj["surface_id"]): obj}
    return obj


@dataclass(frozen=True)
class MarketSpec:
    underlying: str
    spot: float
    rate: float
    dividend: float


@dataclass(frozen=True)
class PositionSpec:
    id: str
    underlying: str
    instrument: str  # "option" | "stock"
    quantity: Union[int, float]
    multiplier: int
    option_type: Optional[str] = None  # "call" | "put"
    exercise: Optional[str] = None     # "european" | "american"
    strike: Optional[float] = None
    expiry: Optional[float] = None
    vol: Optional[float] = None
    steps: Optional[int] = None
    vol_source: str = "flat"
    smile_stickiness: str = "sticky_strike"
    smile_extrapolated: bool = False
    expiry_date: Optional[str] = None
    bound_smile: Optional[BoundSmileSlice] = None
    base_k: Optional[float] = None
    base_curve_status: str = "flat"
    base_curve_reason: str = ""
    bound_surface: Optional[BoundSurface] = None
    base_surface_price_usd: Optional[float] = None
    base_surface_iv_status: str = ""

    @property
    def notional_units(self) -> Union[int, float]:
        """Signed share/contract equivalent ``n_i = q_i * M_i`` (exact int for options)."""
        return self.quantity * self.multiplier


@dataclass(frozen=True)
class BookSpec:
    valuation_label: str
    currency: str
    markets: Mapping[str, MarketSpec]
    positions: Tuple[PositionSpec, ...]
    valuation_date: Optional[str] = None
    valuation_date_verified: bool = False
    schema_version: str = BOOK_SCHEMA_VERSION
    bound_smile_slices: Mapping[str, BoundSmileSlice] = field(default_factory=dict)
    bound_surfaces: Mapping[str, BoundSurface] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "markets", MappingProxyType(dict(self.markets)))
        object.__setattr__(self, "bound_smile_slices", MappingProxyType(dict(self.bound_smile_slices)))
        object.__setattr__(self, "bound_surfaces", MappingProxyType(dict(self.bound_surfaces)))
        object.__setattr__(self, "positions", tuple(self.positions))

    @property
    def underlyings(self) -> List[str]:
        return sorted(self.markets.keys())

    def to_dict(self) -> Dict[str, Any]:
        return serialize_book(self)


def load_smile_slices(path: Path | str) -> Dict[str, Dict[str, Any]]:
    """Load an OE-31 serialized slice registry JSON (``oe31_slice_registry.json``)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        obj = json.loads(text, parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise InvalidBookError(f"INVALID_BOOK: malformed smile_slices JSON ({exc})") from None
    if not isinstance(obj, dict):
        raise InvalidBookError("INVALID_BOOK: smile_slices registry must be a JSON object")
    return obj


def _check_slice_market_consistency(
    bound: BoundSmileSlice,
    mkt: MarketSpec,
    expiry: float,
    where: str,
    error_cls: type[InvalidBookError] = InvalidBookError,
) -> float:
    """Validate slice/market/maturity consistency and return market forward ``F``."""
    if bound.ticker != mkt.underlying:
        raise error_cls(
            f"INVALID_BOOK: {where} underlying {mkt.underlying!r} does not match slice "
            f"{bound.slice_id!r} ticker {bound.ticker!r}"
        )
    if abs(expiry - bound.T_years) > SMILE_T_ABS_TOL:
        raise error_cls(
            f"INVALID_BOOK: {where} expiry={expiry:.8g} does not match slice {bound.slice_id!r} "
            f"T_years={bound.T_years:.8g} (tol={SMILE_T_ABS_TOL})"
        )
    if abs(mkt.spot - bound.spot) > SMILE_SPOT_REL_TOL * max(abs(bound.spot), 1.0):
        raise error_cls(
            f"INVALID_BOOK: {where} market spot={mkt.spot:.10g} inconsistent with slice {bound.slice_id!r} "
            f"spot={bound.spot:.10g} (rel_tol={SMILE_SPOT_REL_TOL})"
        )
    if abs(mkt.rate - bound.rate) > SMILE_RATE_ABS_TOL:
        raise error_cls(
            f"INVALID_BOOK: {where} market rate={mkt.rate:.10g} inconsistent with slice {bound.slice_id!r} "
            f"rate={bound.rate:.10g} (abs_tol={SMILE_RATE_ABS_TOL})"
        )
    if abs(mkt.dividend - bound.dividend) > SMILE_RATE_ABS_TOL:
        raise error_cls(
            f"INVALID_BOOK: {where} market dividend={mkt.dividend:.10g} inconsistent with slice {bound.slice_id!r} "
            f"dividend={bound.dividend:.10g} (abs_tol={SMILE_RATE_ABS_TOL})"
        )
    f_mkt = mkt.spot * math.exp((mkt.rate - mkt.dividend) * expiry)
    if not math.isfinite(f_mkt) or abs(f_mkt - bound.F) > SMILE_F_REL_TOL * max(abs(bound.F), 1.0):
        raise error_cls(
            f"INVALID_BOOK: {where} market forward F={f_mkt:.10g} inconsistent with slice {bound.slice_id!r} "
            f"F={bound.F:.10g} (rel_tol={SMILE_F_REL_TOL})"
        )
    return float(f_mkt)


def _revalidate_bound_slice(sid: str, bound: Any, where: str) -> BoundSmileSlice:
    """Re-validate domain invariants and SHA-256 digest of a ``BoundSmileSlice``."""
    if not isinstance(bound, BoundSmileSlice):
        raise SmileBindingMismatchError(
            f"SMILE_BINDING_MISMATCH: {where} ({sid!r}) lacks a valid BoundSmileSlice"
        )
    if bound.slice_id != sid:
        raise SmileBindingMismatchError(
            f"SMILE_BINDING_MISMATCH: {where} slice_id {sid!r} != bound_smile.slice_id {bound.slice_id!r}"
        )
    try:
        reval = BoundSmileSlice.from_registry_entry(sid, bound.canonical_dict())
    except (InvalidBookError, ValueError, TypeError, KeyError) as exc:
        raise SmileBindingMismatchError(
            f"SMILE_BINDING_MISMATCH: {where} bound slice {sid!r} failed domain validation ({exc})"
        ) from None
    if bound.sha256 != reval.sha256 or bound.canonical_json() != reval.canonical_json():
        raise SmileBindingMismatchError(
            f"SMILE_BINDING_MISMATCH: {where} bound slice {sid!r} digest {bound.sha256!r} != recomputed {reval.sha256!r}"
        )
    return reval


def _verify_book_smile_bindings(
    book: BookSpec,
    smile_slices: Optional[Mapping[str, Any]] = None,
) -> None:
    """Authoritative pre-pricing integrity guard for bound smile slices and optional external registry.

    Rejects:
      * Manually forged ``PositionSpec`` / ``BookSpec`` / ``BoundSmileSlice`` violating domain invariants,
        base curve fields, stock invariants, or SHA-256 digests.
      * Unreferenced slices in ``book.bound_smile_slices`` that fail domain, date, or external registry checks.
      * Cross-underlying / cross-maturity / market / date drift on bound slices.
      * External ``smile_slices`` missing a bound slice or differing from the bound slice digest.
    """
    if not isinstance(book, BookSpec):
        raise SmileBindingMismatchError(f"SMILE_BINDING_MISMATCH: expected BookSpec, got {type(book).__name__}")
    if smile_slices is not None and not isinstance(smile_slices, Mapping):
        raise SmileBindingMismatchError(
            f"SMILE_BINDING_MISMATCH: external smile_slices must be a mapping, got {type(smile_slices).__name__}"
        )

    seen_slice_date: Optional[str] = None
    validated_book_slices: Dict[str, BoundSmileSlice] = {}

    # 1. Validate EVERY slice in book.bound_smile_slices (including unreferenced slices)
    for sid, b in book.bound_smile_slices.items():
        reval = _revalidate_bound_slice(sid, b, f"book.bound_smile_slices[{sid!r}]")
        if book.valuation_date is not None and reval.date != book.valuation_date:
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: bound slice {sid!r} date {reval.date!r} != book valuation_date {book.valuation_date!r}"
            )
        if seen_slice_date is None:
            seen_slice_date = reval.date
        elif reval.date != seen_slice_date:
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: inconsistent slice valuation dates in book ({seen_slice_date!r} vs {reval.date!r})"
            )
        if smile_slices is not None:
            if sid not in smile_slices:
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: external smile_slices is missing bound slice_id {sid!r}"
                )
            try:
                ext_bound = BoundSmileSlice.from_registry_entry(sid, smile_slices[sid])
            except InvalidBookError as exc:
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: external smile_slices[{sid!r}] failed validation ({exc})"
                ) from None
            if ext_bound.sha256 != reval.sha256:
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: external smile_slices[{sid!r}] digest {ext_bound.sha256!r} "
                    f"differs from bound digest {reval.sha256!r}"
                )
        validated_book_slices[sid] = reval

    # 2. Validate EVERY position against markets, bound slices, and recomputed base curve fields
    for pos in book.positions:
        if pos.underlying not in book.markets:
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: position {pos.id!r} underlying {pos.underlying!r} missing from book.markets"
            )
        if pos.instrument == "stock":
            if pos.bound_smile is not None:
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: stock position {pos.id!r} must not carry a bound_smile"
                )
            if pos.bound_surface is not None:
                raise SurfaceBindingMismatchError(
                    f"SURFACE_BINDING_MISMATCH: stock position {pos.id!r} must not carry a bound_surface"
                )
            if pos.base_k is not None:
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: stock position {pos.id!r} must not carry base_k={pos.base_k!r}"
                )
            if pos.vol_source != "flat":
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: stock position {pos.id!r} must have vol_source='flat', got {pos.vol_source!r}"
                )
            if bool(pos.smile_extrapolated):
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: stock position {pos.id!r} must not have smile_extrapolated=True"
                )
            continue

        if pos.instrument != "option":
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: position {pos.id!r} has unknown instrument={pos.instrument!r}"
            )

        if pos.vol_source == "flat":
            if pos.smile_stickiness != "sticky_strike":
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: flat position {pos.id!r} cannot use smile_stickiness={pos.smile_stickiness!r}"
                )
            if pos.bound_smile is not None:
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: flat position {pos.id!r} must not carry a bound_smile"
                )
            if pos.bound_surface is not None:
                raise SurfaceBindingMismatchError(
                    f"SURFACE_BINDING_MISMATCH: flat position {pos.id!r} must not carry a bound_surface"
                )
            continue

        if isinstance(pos.vol_source, str) and pos.vol_source.startswith("surface:") and len(pos.vol_source) > len("surface:"):
            if pos.bound_smile is not None:
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: surface position {pos.id!r} must not carry a bound_smile"
                )
            continue

        if not (isinstance(pos.vol_source, str) and pos.vol_source.startswith("smile:") and len(pos.vol_source) > len("smile:")):
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: position {pos.id!r} has invalid vol_source={pos.vol_source!r}"
            )

        sid = pos.vol_source[len("smile:"):]
        reval_pos = _revalidate_bound_slice(sid, pos.bound_smile, f"position {pos.id!r}")
        if sid not in validated_book_slices:
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: book.bound_smile_slices missing bound slice {sid!r} for position {pos.id!r}"
            )
        book_bound = validated_book_slices[sid]
        if book_bound.sha256 != reval_pos.sha256 or book_bound.canonical_json() != reval_pos.canonical_json():
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: position {pos.id!r} bound_smile disagrees with book.bound_smile_slices[{sid!r}]"
            )

        if (
            pos.expiry is None or not _is_finite_number(pos.expiry) or float(pos.expiry) <= 0.0
            or pos.strike is None or not _is_finite_number(pos.strike) or float(pos.strike) <= 0.0
        ):
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: smile position {pos.id!r} requires positive finite strike and expiry"
            )
        if pos.expiry_date is not None and pos.expiry_date != reval_pos.expiry:
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: position {pos.id!r} expiry_date {pos.expiry_date!r} != bound slice expiry {reval_pos.expiry!r}"
            )

        mkt = book.markets[pos.underlying]
        f_mkt = _check_slice_market_consistency(reval_pos, mkt, float(pos.expiry), f"position {pos.id!r}", SmileBindingMismatchError)
        k_base_expected = math.log(float(pos.strike) / f_mkt)
        sig_base, exp_base_status, exp_base_extrap, exp_base_reason = reval_pos.evaluate_at_k(k_base_expected)
        if (
            sig_base is None
            or pos.vol is None
            or not _is_finite_number(pos.vol)
            or abs(float(pos.vol) - sig_base) > 1e-12 * max(abs(sig_base), 1.0)
        ):
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: position {pos.id!r} base vol={pos.vol!r} inconsistent with bound slice "
                f"{sid!r} evaluation={sig_base!r} ({exp_base_reason})"
            )
        if (
            pos.base_k is None
            or not _is_finite_number(pos.base_k)
            or abs(float(pos.base_k) - k_base_expected) > 1e-12 * max(1.0, abs(k_base_expected))
        ):
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: position {pos.id!r} base_k={pos.base_k!r} inconsistent with "
                f"recomputed k_base={k_base_expected!r}"
            )
        if pos.base_curve_status != exp_base_status:
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: position {pos.id!r} base_curve_status={pos.base_curve_status!r} != "
                f"expected {exp_base_status!r}"
            )
        if bool(pos.smile_extrapolated) != bool(exp_base_extrap):
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: position {pos.id!r} smile_extrapolated={pos.smile_extrapolated!r} != "
                f"expected {exp_base_extrap!r}"
            )
        if pos.base_curve_reason != exp_base_reason:
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: position {pos.id!r} base_curve_reason={pos.base_curve_reason!r} != "
                f"expected {exp_base_reason!r}"
            )


def _verify_book_surface_bindings(
    book: BookSpec,
    surfaces: Optional[Mapping[str, Any]] = None,
) -> None:
    """Authoritative pre-pricing integrity guard for bound OE-80 multi-expiry surfaces."""
    has_any_surface = bool(book.bound_surfaces) or any(
        (isinstance(p.vol_source, str) and p.vol_source.startswith("surface:")) or (p.bound_surface is not None)
        for p in book.positions
    )
    if not has_any_surface:
        return

    if surfaces is not None and not isinstance(surfaces, Mapping):
        raise SurfaceBindingMismatchError(
            f"SURFACE_BINDING_MISMATCH: external surfaces must be a mapping, got {type(surfaces).__name__}"
        )

    seen_dates = {b.date for b in book.bound_smile_slices.values()}
    validated_surfaces: Dict[str, BoundSurface] = {}

    for sid, bs in book.bound_surfaces.items():
        if not isinstance(bs, BoundSurface):
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: book.bound_surfaces[{sid!r}] is not a BoundSurface"
            )
        bs._verify_internal_consistency()
        try:
            reval = BoundSurface.from_surface_entry(sid, bs.to_dict())
        except (InvalidBookError, ValueError, TypeError, KeyError) as exc:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: bound surface {sid!r} failed domain validation ({exc})"
            ) from None
        if bs.sha256 != reval.sha256 or bs != reval:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: bound surface {sid!r} disagrees with revalidated snapshot"
            )
        if book.valuation_date is not None and reval.valuation_date != book.valuation_date:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: surface {sid!r} date {reval.valuation_date!r} != book valuation_date {book.valuation_date!r}"
            )
        seen_dates.add(reval.valuation_date)
        if len(seen_dates) > 1:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: inconsistent valuation dates across bound surfaces/slices: {sorted(seen_dates)}"
            )
        if surfaces is not None:
            if sid not in surfaces:
                raise SurfaceBindingMismatchError(
                    f"SURFACE_BINDING_MISMATCH: external surfaces missing bound surface_id {sid!r}"
                )
            try:
                ext_bs = BoundSurface.from_surface_entry(sid, surfaces[sid])
            except InvalidBookError as exc:
                raise SurfaceBindingMismatchError(
                    f"SURFACE_BINDING_MISMATCH: external surfaces[{sid!r}] invalid ({exc})"
                ) from None
            if ext_bs.sha256 != reval.sha256:
                raise SurfaceBindingMismatchError(
                    f"SURFACE_BINDING_MISMATCH: external surfaces[{sid!r}] sha256 {ext_bs.sha256!r} != bound {reval.sha256!r}"
                )
        validated_surfaces[sid] = reval

    from . import oe80_surface as oe80
    cal_cache: Dict[str, Any] = {}

    for pos in book.positions:
        if pos.instrument != "option" or not (isinstance(pos.vol_source, str) and pos.vol_source.startswith("surface:")):
            if pos.bound_surface is not None:
                raise SurfaceBindingMismatchError(
                    f"SURFACE_BINDING_MISMATCH: non-surface position {pos.id!r} must not carry bound_surface"
                )
            continue
        sid = pos.vol_source[len("surface:"):]
        if pos.exercise != "european":
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: surface position {pos.id!r} must be European, got {pos.exercise!r}"
            )
        bs = pos.bound_surface
        if not isinstance(bs, BoundSurface) or bs.surface_id != sid:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: surface position {pos.id!r} lacks matching BoundSurface {sid!r}"
            )
        bs._verify_internal_consistency()
        if sid not in validated_surfaces or validated_surfaces[sid].sha256 != bs.sha256 or validated_surfaces[sid] != bs:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} bound_surface disagrees with book.bound_surfaces[{sid!r}]"
            )
        if pos.underlying not in book.markets:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} underlying {pos.underlying!r} missing from book.markets"
            )
        mkt = book.markets[pos.underlying]
        if bs.ticker != pos.underlying:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} underlying {pos.underlying!r} != surface ticker {bs.ticker!r}"
            )
        if abs(mkt.spot - bs.spot) > SMILE_SPOT_REL_TOL * max(abs(bs.spot), 1.0):
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} spot {mkt.spot} != surface spot {bs.spot}"
            )
        if (
            pos.expiry is None or not _is_finite_number(pos.expiry) or float(pos.expiry) <= 0.0
            or pos.strike is None or not _is_finite_number(pos.strike) or float(pos.strike) <= 0.0
        ):
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: surface position {pos.id!r} requires positive finite strike and expiry"
            )
        if sid not in cal_cache:
            cal_cache[sid] = validated_surfaces[sid].to_calibrated_surface()
        cal_surf = cal_cache[sid]
        q_base = oe80.query_surface(
            cal_surf, float(pos.strike), float(pos.expiry), option_type=str(pos.option_type), compute_iv=True
        )
        if q_base["abstained"] or q_base["price_usd"] is None:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} outside bound surface {sid!r} support ({q_base.get('reason')})"
            )
        if (
            abs(mkt.rate - float(q_base["rate"])) > SMILE_RATE_ABS_TOL
            or abs(mkt.dividend - float(q_base["dividend"])) > SMILE_RATE_ABS_TOL
        ):
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} carry ({mkt.rate}, {mkt.dividend}) inconsistent with "
                f"surface carry ({q_base['rate']}, {q_base['dividend']})"
            )
        exp_k = math.log(float(q_base["x"]))
        if pos.base_k is None or not _is_finite_number(pos.base_k) or abs(float(pos.base_k) - exp_k) > 1e-12 * max(1.0, abs(exp_k)):
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} base_k={pos.base_k!r} != expected {exp_k!r}"
            )
        exp_status = str(q_base["domain_status"])
        if pos.base_curve_status != exp_status:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} base_curve_status={pos.base_curve_status!r} != expected {exp_status!r}"
            )
        exp_reason = str(q_base.get("reason", ""))
        if pos.base_curve_reason != exp_reason:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} base_curve_reason={pos.base_curve_reason!r} != expected {exp_reason!r}"
            )
        if bool(pos.smile_extrapolated):
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: surface position {pos.id!r} must have smile_extrapolated=False"
            )
        exp_price = float(q_base["price_usd"])
        if (
            pos.base_surface_price_usd is None
            or not _is_finite_number(pos.base_surface_price_usd)
            or abs(float(pos.base_surface_price_usd) - exp_price) > 1e-12 * max(1.0, abs(exp_price))
        ):
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} base_surface_price_usd={pos.base_surface_price_usd!r} "
                f"!= expected {exp_price!r}"
            )
        exp_iv_status = str(q_base["iv_status"])
        if pos.base_surface_iv_status != exp_iv_status:
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: position {pos.id!r} base_surface_iv_status={pos.base_surface_iv_status!r} "
                f"!= expected {exp_iv_status!r}"
            )
        exp_iv = None if q_base["iv"] is None else float(q_base["iv"])
        if exp_iv is None:
            if pos.vol is not None:
                raise SurfaceBindingMismatchError(
                    f"SURFACE_BINDING_MISMATCH: price_only position {pos.id!r} must have vol=None, got {pos.vol!r}"
                )
        else:
            if pos.vol is None or not _is_finite_number(pos.vol) or abs(float(pos.vol) - exp_iv) > 1e-12 * max(1.0, abs(exp_iv)):
                raise SurfaceBindingMismatchError(
                    f"SURFACE_BINDING_MISMATCH: position {pos.id!r} vol={pos.vol!r} != expected {exp_iv!r}"
                )


def _audit_stressed_surface(
    bound_surf: BoundSurface,
    vol_pts: int,
    *,
    s_val: Optional[float] = None,
    stickiness: str = "sticky_moneyness",
) -> Tuple[bool, str]:
    """Audit stressed surface knots against static no-arbitrage with ZERO silent repair.

    Under ``sticky_moneyness``, normalized strikes remain ``x_sh = x_grid`` (``s_ratio = 1.0``)
    and audit is skipped only when ``vol_pts == 0``.
    Under ``sticky_strike``, spot moves shift normalized strikes to ``x_sh = x_grid / s_ratio``
    (``s_ratio = s_val / spot_base``) while holding knot IVs fixed before adding ``dv``;
    audit is skipped only when ``vol_pts == 0`` AND ``abs(s_ratio - 1.0) <= 1e-15``.
    """
    stick = str(stickiness)
    if stick == "sticky_strike":
        s_ratio = 1.0 if s_val is None else float(s_val) / float(bound_surf.spot)
        if not math.isfinite(s_ratio) or s_ratio <= 0.0:
            return False, f"invalid_stressed_surface:invalid_s_ratio(stickiness={stick},s_ratio={s_ratio!r})"
        if vol_pts == 0 and abs(s_ratio - 1.0) <= 1e-15:
            return True, ""
    else:
        s_ratio = 1.0
        if vol_pts == 0:
            return True, ""

    import numpy as np
    from . import oe80_surface as oe80

    x_grid = np.array(bound_surf.x_grid, dtype=np.float64)
    x_sh = x_grid / s_ratio
    T_grid = np.array(bound_surf.T_grid, dtype=np.float64)
    c_grid = np.array(bound_surf.c_grid, dtype=np.float64)
    M, N = c_grid.shape
    c_shifted = np.zeros_like(c_grid)
    dv = vol_pts / 100.0
    for m in range(M):
        T_m = float(T_grid[m])
        for j in range(N):
            x_j = float(x_grid[j])
            x_sh_j = float(x_sh[j])
            c_mj = float(c_grid[m, j])
            iv_mj, _ = oe80._invert_norm_call_iv(x_j, T_m, c_mj)
            if iv_mj is None:
                c_shifted[m, j] = max(0.0, 1.0 - x_sh_j)
            else:
                iv_new = iv_mj + dv
                if iv_new < -1e-15:
                    return False, (
                        f"invalid_stressed_surface:negative_knot_vol("
                        f"stickiness={stick},s_ratio={s_ratio:.6g},vol_pts={vol_pts:+d},"
                        f"m={m},j={j},iv_prime={iv_new:.6g})"
                    )
                c_shifted[m, j] = oe80.bsm_norm_call(x_sh_j, T_m, max(iv_new, 0.0))
    audit = oe80.audit_normalized_call_grid(x_sh, T_grid, c_shifted, tol=1e-7)
    if not audit["ok"]:
        viols = audit.get("violations") or []
        first_str = (
            f"{viols[0]['type']}(m={viols[0]['m']},j={viols[0]['j']},v={viols[0]['viol']:.3e})"
            if viols
            else "none"
        )
        return False, (
            f"invalid_stressed_surface:knot_grid("
            f"stickiness={stick},s_ratio={s_ratio:.6g},vol_pts={vol_pts:+d},"
            f"bound={audit['max_bound_viol']:.3e},slope={audit['max_slope_viol']:.3e},"
            f"bfly={audit['max_butterfly_viol']:.3e},cal={audit['max_calendar_viol']:.3e},"
            f"first={first_str})"
        )
    return True, ""


def _audit_repriced_surface_cohorts(
    book: BookSpec,
    rows: Sequence[Dict[str, Any]],
    *,
    tol: float = 1e-7,
    shocked_underlyings: Optional[set[str]] = None,
) -> int:
    """Post-pricing static no-arbitrage cohort audit on actual delivered repriced surface marks.

    Groups usable ``surface:*`` option rows by ``(surface_id, surface_sha256, underlying,
    stickiness, round(spot_shocked, 12), round(rate, 12), round(dividend, 12))`` for shocked
    underlyings only, converts delivered call/put marks into shocked normalized call coordinates,
    and checks bounds, duplicate/call-put parity, left-anchor vertical slopes, unequal-spacing
    butterfly chord convexity, and fixed-x / convex-chord calendar dominance.

    On any violation ``> tol``, invalidates ALL legs in the affected ``(cohort_key, T_key)``
    (or both ``T_a, T_b`` for calendar violations) while leaving ``vol_shocked`` intact and
    unaffected cohorts/underlyings untouched. Returns number of rows invalidated.
    """
    import numpy as np

    if len(rows) != len(book.positions):
        return 0

    cohorts: Dict[Tuple[Any, ...], List[Tuple[int, PositionSpec, Dict[str, Any], float, float, float, float]]] = {}
    affected: Dict[Tuple[Tuple[Any, ...], float], List[str]] = {}
    row_membership: Dict[Tuple[Tuple[Any, ...], float], List[int]] = {}

    for idx, (pos, row) in enumerate(zip(book.positions, rows)):
        if (
            pos.instrument != "option"
            or not (isinstance(pos.vol_source, str) and pos.vol_source.startswith("surface:"))
            or pos.bound_surface is None
            or not row.get("ok", False)
        ):
            continue
        if shocked_underlyings is not None and pos.underlying not in shocked_underlyings:
            continue
        mkt = book.markets[pos.underlying]
        s_sh = float(row["spot_shocked"])
        if not math.isfinite(s_sh) or s_sh <= 0.0:
            continue
        assert pos.strike is not None and pos.expiry is not None and pos.option_type is not None
        T = float(pos.expiry)
        K = float(pos.strike)
        if T <= 0.0 or K <= 0.0:
            continue
        T_k = round(T, 12)
        ckey = (
            pos.bound_surface.surface_id,
            pos.bound_surface.sha256,
            pos.underlying,
            pos.smile_stickiness,
            round(s_sh, 12),
            round(mkt.rate, 12),
            round(mkt.dividend, 12),
        )
        row_membership.setdefault((ckey, T_k), []).append(idx)

        D = math.exp(-mkt.rate * T)
        F_sh = s_sh * math.exp((mkt.rate - mkt.dividend) * T)
        DF = D * F_sh
        if not math.isfinite(DF) or DF <= 0.0:
            affected.setdefault((ckey, T_k), []).append(
                f"repriced_nonfinite_df(T={T:.6g},DF={DF!r},legs=[{pos.id}])"
            )
            continue

        raw_p = row.get("unit_price")
        if raw_p is None or not _is_finite_number(raw_p):
            affected.setdefault((ckey, T_k), []).append(
                f"repriced_nonfinite_price(T={T:.6g},unit_price={raw_p!r},legs=[{pos.id}])"
            )
            continue

        x_sh = K / F_sh
        p_u = float(raw_p)
        c_sh = (p_u / DF) if pos.option_type == "call" else (p_u / DF + 1.0 - x_sh)
        if not math.isfinite(x_sh) or not math.isfinite(c_sh):
            affected.setdefault((ckey, T_k), []).append(
                f"repriced_nonfinite_price(T={T:.6g},x={x_sh!r},c={c_sh!r},legs=[{pos.id}])"
            )
            continue
        cohorts.setdefault(ckey, []).append((idx, pos, row, T, T_k, x_sh, c_sh))

    if not cohorts and not affected:
        return 0

    for ckey, entries in cohorts.items():
        by_exp: Dict[float, List[Tuple[int, PositionSpec, Dict[str, Any], float, float, float, float]]] = {}
        for ent in entries:
            T_k = ent[4]
            by_exp.setdefault(T_k, []).append(ent)

        sorted_T = sorted(by_exp.keys())
        exp_points: Dict[float, List[Tuple[float, float, List[str]]]] = {}

        for T_k in sorted_T:
            sl_entries = sorted(by_exp[T_k], key=lambda e: (e[5], e[1].id))
            # 1. Pointwise bounds
            for _, pos, _, T_val, _, x_sh, c_sh in sl_entries:
                lb = max(0.0, 1.0 - x_sh)
                v_b = max(0.0, lb - c_sh, c_sh - 1.0)
                if not math.isfinite(v_b) or v_b > tol:
                    affected.setdefault((ckey, T_k), []).append(
                        f"repriced_bound(T={T_val:.6g},x={x_sh:.6g},c={c_sh:.6g},viol={v_b:.3e},legs=[{pos.id}])"
                    )

            # 2. Duplicate / call-put parity consistency (|x_a - x_b| <= 1e-12)
            clusters: List[List[Tuple[int, PositionSpec, Dict[str, Any], float, float, float, float]]] = []
            for ent in sl_entries:
                if clusters and abs(ent[5] - clusters[-1][0][5]) <= 1e-12:
                    clusters[-1].append(ent)
                else:
                    clusters.append([ent])

            uniq_pts: List[Tuple[float, float, List[str]]] = []
            for cl in clusters:
                xs = [e[5] for e in cl]
                cs = [e[6] for e in cl]
                ids = sorted(e[1].id for e in cl)
                sp_c = max(cs) - min(cs)
                x_avg = float(sum(xs) / len(xs))
                c_avg = float(sum(cs) / len(cs))
                if sp_c > tol:
                    affected.setdefault((ckey, T_k), []).append(
                        f"repriced_parity(T={cl[0][3]:.6g},x={x_avg:.6g},c_spread={sp_c:.3e},legs={ids})"
                    )
                uniq_pts.append((x_avg, c_avg, ids))

            # Prepend left anchor (0.0, 1.0)
            pts_a: List[Tuple[float, float, List[str]]] = [(0.0, 1.0, ["ANCHOR_0"])] + uniq_pts
            exp_points[T_k] = pts_a
            T_ref = sl_entries[0][3]

            # 3. Adjacent vertical slopes
            for j in range(1, len(pts_a)):
                x0, c0, ids0 = pts_a[j - 1]
                x1, c1, ids1 = pts_a[j]
                dx = x1 - x0
                if dx <= 0.0:
                    continue
                v_up = max(0.0, c1 - c0)
                v_dn = max(0.0, (c0 - c1) - dx)
                v_sl = max(v_up, v_dn)
                if v_sl > tol:
                    lids = sorted(set(ids0 + ids1))
                    affected.setdefault((ckey, T_k), []).append(
                        f"repriced_slope(T={T_ref:.6g},x=[{x0:.6g},{x1:.6g}],c=[{c0:.6g},{c1:.6g}],viol={v_sl:.3e},legs={lids})"
                    )

            # 4. Unequal-spacing butterfly convexity (incl. left anchor)
            for j in range(1, len(pts_a) - 1):
                x0, c0, ids0 = pts_a[j - 1]
                x1, c1, ids1 = pts_a[j]
                x2, c2, ids2 = pts_a[j + 1]
                span = x2 - x0
                if span <= 0.0:
                    continue
                lam = (x1 - x0) / span
                c_chord = (1.0 - lam) * c0 + lam * c2
                v_bf = c1 - c_chord
                if v_bf > tol:
                    lids = sorted(set(ids0 + ids1 + ids2))
                    affected.setdefault((ckey, T_k), []).append(
                        f"repriced_butterfly(T={T_ref:.6g},x=[{x0:.6g},{x1:.6g},{x2:.6g}],"
                        f"c_mid={c1:.6g},c_chord={c_chord:.6g},viol={v_bf:.3e},legs={lids})"
                    )

        # 5. Cross-expiry calendar monotonicity (fixed-x & convex-chord dominance)
        for ia in range(len(sorted_T)):
            T_a = sorted_T[ia]
            pts_a_only = exp_points[T_a][1:]
            for ib in range(ia + 1, len(sorted_T)):
                T_b = sorted_T[ib]
                pts_b = exp_points[T_b]
                xb_arr = [p[0] for p in pts_b]
                for xa, ca, idsa in pts_a_only:
                    matched = False
                    for xb, cb, idsb in pts_b[1:]:
                        if abs(xa - xb) <= 1e-9:
                            matched = True
                            v_cal = ca - cb
                            if v_cal > tol:
                                lids = sorted(set(idsa + idsb))
                                msg = (
                                    f"repriced_calendar_fixed_x(T_a={T_a:.6g},T_b={T_b:.6g},"
                                    f"x={xa:.6g},c_a={ca:.6g},c_b={cb:.6g},viol={v_cal:.3e},legs={lids})"
                                )
                                affected.setdefault((ckey, T_a), []).append(msg)
                                affected.setdefault((ckey, T_b), []).append(msg)
                            break
                    if matched:
                        continue
                    if xb_arr[0] <= xa <= xb_arr[-1]:
                        j = int(np.searchsorted(xb_arr, xa, side="right")) - 1
                        j = max(0, min(len(pts_b) - 2, j))
                        xb0, cb0, idsb0 = pts_b[j]
                        xb1, cb1, idsb1 = pts_b[j + 1]
                        if xb1 > xb0:
                            lam = (xa - xb0) / (xb1 - xb0)
                            cb_ch = (1.0 - lam) * cb0 + lam * cb1
                            v_cal = ca - cb_ch
                            if v_cal > tol:
                                lids = sorted(set(idsa + idsb0 + idsb1))
                                msg = (
                                    f"repriced_calendar_chord(T_a={T_a:.6g},T_b={T_b:.6g},"
                                    f"x={xa:.6g},c_a={ca:.6g},c_b_chord={cb_ch:.6g},viol={v_cal:.3e},legs={lids})"
                                )
                                affected.setdefault((ckey, T_a), []).append(msg)
                                affected.setdefault((ckey, T_b), []).append(msg)

    n_invalidated = 0
    _clear_keys = (
        "unit_price", "value_usd", "exact_pnl_usd",
        "unit_delta", "unit_gamma", "unit_vega",
        "delta_shares", "delta_usd", "gamma_shares_per_usd",
        "gamma_pnl_1pct_usd", "vega_usd_per_volpt",
    )
    for (ckey, T_k), witnesses in affected.items():
        witness_msg = "; ".join(sorted(set(witnesses))[:8])
        for row_idx in row_membership.get((ckey, T_k), ()):
            row = rows[row_idx]
            row["ok"] = False
            for k in _clear_keys:
                if k in row:
                    row[k] = None
            row["shocked_curve_status"] = "invalid_stressed_surface"
            row["priceable_status"] = "invalid_stressed_surface"
            row["shocked_reason"] = witness_msg
            row["error"] = f"invalid_stressed_surface: {witness_msg}"
            row["flags"] = sorted(set(row.get("flags", [])) | {"invalid_stressed_surface"})
            n_invalidated += 1

    return n_invalidated


def serialize_book(book: BookSpec) -> Dict[str, Any]:
    """Serialize a validated :class:`BookSpec` into canonical ``oe40.book.v2`` (or ``v3`` for surfaces) dict."""
    _verify_book_smile_bindings(book, smile_slices=None)
    _verify_book_surface_bindings(book, surfaces=None)
    has_surfaces = bool(book.bound_surfaces)
    out: Dict[str, Any] = {
        "schema_version": SURFACE_BOOK_SCHEMA_VERSION if has_surfaces else BOOK_SCHEMA_VERSION,
        "valuation_label": book.valuation_label,
        "currency": book.currency,
    }
    if book.valuation_date is not None:
        out["valuation_date"] = book.valuation_date
    out["markets"] = {
        u: {
            "spot": float(book.markets[u].spot),
            "rate": float(book.markets[u].rate),
            "dividend": float(book.markets[u].dividend),
        }
        for u in sorted(book.markets.keys())
    }
    pos_list: List[Dict[str, Any]] = []
    for p in book.positions:
        if p.instrument == "stock":
            pos_list.append({
                "id": p.id,
                "underlying": p.underlying,
                "instrument": "stock",
                "quantity": p.quantity,
                "multiplier": int(p.multiplier),
            })
        else:
            item: Dict[str, Any] = {
                "id": p.id,
                "underlying": p.underlying,
                "instrument": "option",
                "type": p.option_type,
                "exercise": p.exercise,
                "strike": float(p.strike) if p.strike is not None else None,
                "expiry": float(p.expiry) if p.expiry is not None else None,
                "quantity": int(p.quantity),
                "multiplier": int(p.multiplier),
                "vol_source": p.vol_source,
                "smile_stickiness": p.smile_stickiness,
            }
            if p.vol_source == "flat":
                item["vol"] = float(p.vol) if p.vol is not None else None
            if p.exercise == "american":
                item["steps"] = int(p.steps) if p.steps is not None else K_DEFAULT_STEPS
            if p.expiry_date is not None:
                item["expiry_date"] = p.expiry_date
            pos_list.append(item)
    out["positions"] = pos_list

    if book.bound_smile_slices:
        out["bound_smile_slices"] = {
            sid: book.bound_smile_slices[sid].to_dict()
            for sid in sorted(book.bound_smile_slices.keys())
        }
        out["bound_smile_digests"] = {
            sid: book.bound_smile_slices[sid].sha256
            for sid in sorted(book.bound_smile_slices.keys())
        }
    if book.bound_surfaces:
        out["bound_surfaces"] = {
            sid: book.bound_surfaces[sid].to_dict()
            for sid in sorted(book.bound_surfaces.keys())
        }
        out["bound_surface_digests"] = {
            sid: book.bound_surfaces[sid].sha256
            for sid in sorted(book.bound_surfaces.keys())
        }
    return out


def save_book(book: BookSpec, path: Path | str) -> Path:
    """Serialize and write a validated ``BookSpec`` in ``oe40.book.v2`` format."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_book(book)
    p.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return p


def validate_book(
    raw: Any,
    smile_slices: Optional[Mapping[str, Any]] = None,
    surfaces: Optional[Mapping[str, Any]] = None,
) -> BookSpec:
    """Validate raw book dict strictly per ``docs/oe40_spec.md`` §2/§7, ``docs/oe70_spec.md``, and ``docs/oe80_spec.md``."""
    if not isinstance(raw, dict):
        raise InvalidBookError(f"INVALID_BOOK: book root must be a JSON object, got {type(raw).__name__}")
    unknown_top = sorted(set(raw.keys()) - _BOOK_KEYS)
    if unknown_top:
        raise InvalidBookError(f"INVALID_BOOK: unknown top-level key(s): {unknown_top}")
    missing_top = sorted(_BOOK_REQUIRED_KEYS - set(raw.keys()))
    if missing_top:
        raise InvalidBookError(f"INVALID_BOOK: missing required top-level key(s): {missing_top}")

    if smile_slices is not None and not isinstance(smile_slices, Mapping):
        raise InvalidBookError(
            f"INVALID_BOOK: smile_slices must be a mapping when supplied, got {type(smile_slices).__name__}"
        )
    if surfaces is not None and not isinstance(surfaces, Mapping):
        raise InvalidBookError(
            f"INVALID_BOOK: surfaces must be a mapping when supplied, got {type(surfaces).__name__}"
        )

    schema_version = raw.get("schema_version", LEGACY_BOOK_SCHEMA_VERSION)
    if schema_version not in (LEGACY_BOOK_SCHEMA_VERSION, BOOK_SCHEMA_VERSION, SURFACE_BOOK_SCHEMA_VERSION):
        raise InvalidBookError(
            f"INVALID_BOOK: unsupported schema_version {schema_version!r} "
            f"(expected {LEGACY_BOOK_SCHEMA_VERSION!r}, {BOOK_SCHEMA_VERSION!r}, or {SURFACE_BOOK_SCHEMA_VERSION!r})"
        )

    label = raw["valuation_label"]
    currency = raw["currency"]
    if not isinstance(label, str) or not label.strip():
        raise InvalidBookError("INVALID_BOOK: valuation_label must be a non-empty string")
    if not isinstance(currency, str) or not currency.strip():
        raise InvalidBookError("INVALID_BOOK: currency must be a non-empty string")

    val_date_raw = raw.get("valuation_date")
    valuation_date: Optional[str] = None
    val_date_obj: Optional[datetime.date] = None
    if val_date_raw is not None:
        val_date_obj = _parse_strict_iso_date(val_date_raw, "valuation_date")
        valuation_date = str(val_date_raw)
    valuation_date_verified = valuation_date is not None

    # Embedded v2/v3 bound smile snapshots & digest verification
    has_emb_slices = "bound_smile_slices" in raw
    has_emb_digests = "bound_smile_digests" in raw
    embedded_slices: Optional[Dict[str, BoundSmileSlice]] = None
    if has_emb_slices or has_emb_digests:
        if schema_version not in (BOOK_SCHEMA_VERSION, SURFACE_BOOK_SCHEMA_VERSION):
            raise InvalidBookError(
                f"INVALID_BOOK: bound_smile_slices/bound_smile_digests require schema_version={BOOK_SCHEMA_VERSION!r} or {SURFACE_BOOK_SCHEMA_VERSION!r}"
            )
        if not (has_emb_slices and has_emb_digests):
            raise InvalidBookError(
                "INVALID_BOOK: bound_smile_slices and bound_smile_digests must both be provided together"
            )
        emb_raw = raw["bound_smile_slices"]
        dig_raw = raw["bound_smile_digests"]
        if not isinstance(emb_raw, dict) or not isinstance(dig_raw, dict):
            raise InvalidBookError("INVALID_BOOK: bound_smile_slices and bound_smile_digests must be JSON objects")
        if set(emb_raw.keys()) != set(dig_raw.keys()):
            raise SmileBindingMismatchError(
                f"SMILE_BINDING_MISMATCH: bound_smile_slices keys {sorted(emb_raw.keys())} != "
                f"bound_smile_digests keys {sorted(dig_raw.keys())}"
            )
        embedded_slices = {}
        for sid, entry in emb_raw.items():
            bound = BoundSmileSlice.from_registry_entry(sid, entry)
            expected_dig = dig_raw[sid]
            if not isinstance(expected_dig, str) or expected_dig != bound.sha256:
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: embedded bound_smile_digests[{sid!r}]={expected_dig!r} "
                    f"!= computed sha256 {bound.sha256!r}"
                )
            embedded_slices[sid] = bound

    # Embedded v3 bound surfaces & digest verification
    has_emb_surfs = "bound_surfaces" in raw
    has_emb_surf_digs = "bound_surface_digests" in raw
    embedded_surfaces: Optional[Dict[str, BoundSurface]] = None
    if has_emb_surfs or has_emb_surf_digs:
        if schema_version != SURFACE_BOOK_SCHEMA_VERSION:
            raise InvalidBookError(
                f"INVALID_BOOK: bound_surfaces/bound_surface_digests require schema_version={SURFACE_BOOK_SCHEMA_VERSION!r}"
            )
        if not (has_emb_surfs and has_emb_surf_digs):
            raise InvalidBookError(
                "INVALID_BOOK: bound_surfaces and bound_surface_digests must both be provided together"
            )
        es_raw = raw["bound_surfaces"]
        ed_raw = raw["bound_surface_digests"]
        if not isinstance(es_raw, dict) or not isinstance(ed_raw, dict):
            raise InvalidBookError("INVALID_BOOK: bound_surfaces and bound_surface_digests must be JSON objects")
        if set(es_raw.keys()) != set(ed_raw.keys()):
            raise SurfaceBindingMismatchError(
                f"SURFACE_BINDING_MISMATCH: bound_surfaces keys {sorted(es_raw.keys())} != "
                f"bound_surface_digests keys {sorted(ed_raw.keys())}"
            )
        embedded_surfaces = {}
        for sid, entry in es_raw.items():
            bs = BoundSurface.from_surface_entry(sid, entry)
            expected_dig = ed_raw[sid]
            if not isinstance(expected_dig, str) or expected_dig != bs.sha256:
                raise SurfaceBindingMismatchError(
                    f"SURFACE_BINDING_MISMATCH: embedded bound_surface_digests[{sid!r}]={expected_dig!r} "
                    f"!= computed sha256 {bs.sha256!r}"
                )
            embedded_surfaces[sid] = bs

    raw_markets = raw["markets"]
    if not isinstance(raw_markets, dict) or len(raw_markets) == 0:
        raise InvalidBookError("INVALID_BOOK: markets must be a non-empty object")
    markets: Dict[str, MarketSpec] = {}
    for u, m in raw_markets.items():
        if not isinstance(u, str) or not u.strip():
            raise InvalidBookError(f"INVALID_BOOK: market underlying key must be a non-empty string, got {u!r}")
        if not isinstance(m, dict):
            raise InvalidBookError(f"INVALID_BOOK: market entry for {u!r} must be an object")
        unk_m = sorted(set(m.keys()) - _MARKET_KEYS)
        if unk_m:
            raise InvalidBookError(f"INVALID_BOOK: unknown key(s) in markets[{u!r}]: {unk_m}")
        miss_m = sorted(_MARKET_KEYS - set(m.keys()))
        if miss_m:
            raise InvalidBookError(f"INVALID_BOOK: missing key(s) in markets[{u!r}]: {miss_m}")
        for k in ("spot", "rate", "dividend"):
            if not _is_finite_number(m[k]):
                raise InvalidBookError(f"INVALID_BOOK: markets[{u!r}].{k} must be a finite number, got {m[k]!r}")
        spot = float(m["spot"])
        if spot <= 0.0:
            raise InvalidBookError(f"INVALID_BOOK: markets[{u!r}].spot must be > 0, got {spot!r}")
        markets[u] = MarketSpec(underlying=u, spot=spot, rate=float(m["rate"]), dividend=float(m["dividend"]))

    raw_pos = raw["positions"]
    if not isinstance(raw_pos, list) or len(raw_pos) == 0:
        raise InvalidBookError("INVALID_BOOK: positions must be a non-empty list")

    seen_ids: set[str] = set()
    positions: List[PositionSpec] = []
    bound_slices_used: Dict[str, BoundSmileSlice] = dict(embedded_slices) if embedded_slices is not None else {}
    bound_surfaces_used: Dict[str, BoundSurface] = dict(embedded_surfaces) if embedded_surfaces is not None else {}
    book_slice_date: Optional[str] = None

    for idx, p in enumerate(raw_pos):
        where = f"positions[{idx}]"
        if not isinstance(p, dict):
            raise InvalidBookError(f"INVALID_BOOK: {where} must be an object")
        inst = p.get("instrument")
        if inst not in ("option", "stock"):
            raise InvalidBookError(f"INVALID_BOOK: {where}.instrument must be 'option' or 'stock', got {inst!r}")

        allowed = _OPTION_KEYS if inst == "option" else _STOCK_KEYS
        required = _OPTION_REQUIRED if inst == "option" else _STOCK_REQUIRED
        unk_p = sorted(set(p.keys()) - allowed)
        if unk_p:
            raise InvalidBookError(f"INVALID_BOOK: unknown key(s) in {where} ({inst}): {unk_p}")
        miss_p = sorted(required - set(p.keys()))
        if miss_p:
            raise InvalidBookError(f"INVALID_BOOK: missing required key(s) in {where} ({inst}): {miss_p}")

        pid = p["id"]
        if not isinstance(pid, str) or not pid.strip():
            raise InvalidBookError(f"INVALID_BOOK: {where}.id must be a non-empty string")
        if pid in seen_ids:
            raise InvalidBookError(f"INVALID_BOOK: duplicate position id {pid!r}")
        seen_ids.add(pid)

        und = p["underlying"]
        if not isinstance(und, str) or und not in markets:
            raise InvalidBookError(f"INVALID_BOOK: {where}.underlying {und!r} missing from markets")

        qty_raw = p["quantity"]
        if not _is_finite_number(qty_raw):
            raise InvalidBookError(f"INVALID_BOOK: {where}.quantity must be a finite number, got {qty_raw!r}")

        if inst == "stock":
            mult_raw = p.get("multiplier", 1)
            if not _is_true_int(mult_raw) or int(mult_raw) != 1:
                raise InvalidBookError(f"INVALID_BOOK: {where} (stock) multiplier must be 1 if provided, got {mult_raw!r}")
            qty_val: Union[int, float] = int(qty_raw) if _is_true_int(qty_raw) else float(qty_raw)
            positions.append(PositionSpec(
                id=pid,
                underlying=und,
                instrument="stock",
                quantity=qty_val,
                multiplier=1,
                base_curve_status="not_applicable",
                base_curve_reason="",
            ))
            continue

        # Option position
        if not _is_true_int(qty_raw):
            raise InvalidBookError(
                f"INVALID_BOOK: {where} (option) quantity must be a signed integer (fractional allowed only for stock), "
                f"got {qty_raw!r}"
            )
        qty_int = int(qty_raw)

        mult_raw = p.get("multiplier", DEFAULT_OPTION_MULTIPLIER)
        if not _is_true_int(mult_raw) or int(mult_raw) <= 0:
            raise InvalidBookError(
                f"INVALID_BOOK: {where}.multiplier must be a positive integer, got {mult_raw!r}"
            )
        mult_int = int(mult_raw)

        opt_type = p["type"]
        if opt_type not in ("call", "put"):
            raise InvalidBookError(f"INVALID_BOOK: {where}.type must be 'call' or 'put', got {opt_type!r}")

        exercise = p["exercise"]
        if exercise not in ("european", "american"):
            raise InvalidBookError(f"INVALID_BOOK: {where}.exercise must be 'european' or 'american', got {exercise!r}")

        for num_k in ("strike", "expiry"):
            if not _is_finite_number(p[num_k]):
                raise InvalidBookError(f"INVALID_BOOK: {where}.{num_k} must be a finite number, got {p[num_k]!r}")
        strike = float(p["strike"])
        expiry = float(p["expiry"])
        if strike <= 0.0:
            raise InvalidBookError(f"INVALID_BOOK: {where}.strike must be > 0, got {strike!r}")
        if expiry < 0.0:
            raise InvalidBookError(f"INVALID_BOOK: {where}.expiry must be >= 0, got {expiry!r}")

        pos_expiry_date: Optional[str] = None
        pos_exp_d_obj: Optional[datetime.date] = None
        if "expiry_date" in p and p["expiry_date"] is not None:
            pos_exp_d_obj = _parse_strict_iso_date(p["expiry_date"], f"{where}.expiry_date")
            pos_expiry_date = str(p["expiry_date"])
            if val_date_obj is not None:
                if expiry > 0.0 and pos_exp_d_obj <= val_date_obj:
                    raise InvalidBookError(
                        f"INVALID_BOOK: {where}.expiry_date {pos_expiry_date!r} must be after valuation_date {valuation_date!r}"
                    )
                if expiry == 0.0 and pos_exp_d_obj < val_date_obj:
                    raise InvalidBookError(
                        f"INVALID_BOOK: {where}.expiry_date {pos_expiry_date!r} precedes valuation_date {valuation_date!r}"
                    )

        steps_int: Optional[int] = None
        if exercise == "european":
            if "steps" in p:
                raise InvalidBookError(f"INVALID_BOOK: {where}.steps is only allowed for American options")
        else:
            steps_raw = p.get("steps", K_DEFAULT_STEPS)
            if not _is_true_int(steps_raw):
                raise InvalidBookError(
                    f"INVALID_BOOK: {where}.steps must be a true integer in [{K_MIN_STEPS}, {K_MAX_STEPS}], got {steps_raw!r}"
                )
            steps_int = int(steps_raw)
            if not (K_MIN_STEPS <= steps_int <= K_MAX_STEPS):
                raise InvalidBookError(
                    f"INVALID_BOOK: {where}.steps={steps_int} out of range [{K_MIN_STEPS}, {K_MAX_STEPS}]"
                )

        # §7 & OE-70 smile-mark binding
        vol_source = p.get("vol_source", "flat")
        if not isinstance(vol_source, str):
            raise InvalidBookError(f"INVALID_BOOK: {where}.vol_source must be a string, got {vol_source!r}")
        stickiness = p.get("smile_stickiness", "sticky_strike")
        if stickiness not in _SMILE_STICKINESS_VALUES:
            raise InvalidBookError(
                f"INVALID_BOOK: {where}.smile_stickiness must be one of {_SMILE_STICKINESS_VALUES}, got {stickiness!r}"
            )

        smile_extrap = False
        bound_slice: Optional[BoundSmileSlice] = None
        bound_surf: Optional[BoundSurface] = None
        base_surf_price: Optional[float] = None
        base_surf_iv_status = ""
        base_k: Optional[float] = None
        base_curve_status = "flat"
        base_curve_reason = ""
        vol: Optional[float] = None

        if vol_source == "flat":
            if stickiness == "sticky_moneyness":
                raise InvalidBookError(
                    f"INVALID_BOOK: {where}.smile_stickiness='sticky_moneyness' is only valid when vol_source='smile:<slice_id>'"
                )
            if "vol" not in p:
                raise InvalidBookError(f"INVALID_BOOK: missing required key(s) in {where} (option): ['vol']")
            if not _is_finite_number(p["vol"]):
                raise InvalidBookError(f"INVALID_BOOK: {where}.vol must be a finite number, got {p['vol']!r}")
            vol = float(p["vol"])
            if vol < 0.0:
                raise InvalidBookError(f"INVALID_BOOK: {where}.vol must be >= 0, got {vol!r}")
        elif vol_source.startswith("smile:") and len(vol_source) > len("smile:"):
            # Check SmileHookDisabledError BEFORE explicit-vol conflict so legacy disabled-hook behavior stays intact
            if embedded_slices is None and smile_slices is None:
                raise SmileHookDisabledError(
                    f"INVALID_BOOK: {where}.vol_source={vol_source!r} is disabled until OE-31 smile slices are "
                    "explicitly provided via --smile-slices / smile_slices=... or embedded in oe40.book.v2 "
                    "(docs/oe40_spec.md §7, docs/oe70_spec.md)"
                )
            if "vol" in p:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} cannot specify explicit 'vol' alongside vol_source={vol_source!r}"
                )
            if expiry <= 0.0:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where}.expiry must be > 0 for smile-marked options (T=0 is supported only for flat vol), "
                    f"got {expiry!r}"
                )
            slice_id = vol_source[len("smile:"):]

            if embedded_slices is not None:
                if slice_id not in embedded_slices:
                    raise InvalidBookError(
                        f"INVALID_BOOK: {where}.vol_source slice_id {slice_id!r} not found in bound_smile_slices"
                    )
                bound_slice = embedded_slices[slice_id]
                if smile_slices is not None:
                    if slice_id not in smile_slices:
                        raise SmileBindingMismatchError(
                            f"SMILE_BINDING_MISMATCH: slice_id {slice_id!r} missing from external smile_slices"
                        )
                    try:
                        ext_slice = BoundSmileSlice.from_registry_entry(slice_id, smile_slices[slice_id])
                    except InvalidBookError as exc:
                        raise SmileBindingMismatchError(
                            f"SMILE_BINDING_MISMATCH: external smile_slices[{slice_id!r}] invalid ({exc})"
                        ) from None
                    if ext_slice.sha256 != bound_slice.sha256:
                        raise SmileBindingMismatchError(
                            f"SMILE_BINDING_MISMATCH: external smile_slices[{slice_id!r}] digest {ext_slice.sha256!r} "
                            f"!= embedded digest {bound_slice.sha256!r}"
                        )
            else:
                assert smile_slices is not None
                if slice_id not in smile_slices:
                    raise InvalidBookError(
                        f"INVALID_BOOK: {where}.vol_source slice_id {slice_id!r} not found in smile_slices"
                    )
                bound_slice = BoundSmileSlice.from_registry_entry(slice_id, smile_slices[slice_id])

            if valuation_date is not None and bound_slice.date != valuation_date:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} slice {slice_id!r} date {bound_slice.date!r} "
                    f"does not match book valuation_date {valuation_date!r}"
                )
            if book_slice_date is None:
                book_slice_date = bound_slice.date
            elif bound_slice.date != book_slice_date:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} slice {slice_id!r} date {bound_slice.date!r} "
                    f"conflicts with earlier bound slice date {book_slice_date!r}"
                )
            if pos_expiry_date is not None and pos_expiry_date != bound_slice.expiry:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where}.expiry_date {pos_expiry_date!r} does not match "
                    f"slice {slice_id!r} expiry {bound_slice.expiry!r}"
                )

            mkt_u = markets[und]
            f_mkt = _check_slice_market_consistency(bound_slice, mkt_u, expiry, where, InvalidBookError)
            base_k = math.log(strike / f_mkt)
            sig_base, base_curve_status, smile_extrap, base_curve_reason = bound_slice.evaluate_at_k(base_k)
            if sig_base is None:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} smile slice {slice_id!r} unusable at base k={base_k:.8g}: {base_curve_reason}"
                )
            vol = float(sig_base)

            if slice_id in bound_slices_used and bound_slices_used[slice_id].sha256 != bound_slice.sha256:
                raise SmileBindingMismatchError(
                    f"SMILE_BINDING_MISMATCH: conflicting bound snapshots for slice_id {slice_id!r}"
                )
            bound_slices_used[slice_id] = bound_slice
        elif vol_source.startswith("surface:") and len(vol_source) > len("surface:"):
            from . import oe80_surface as oe80
            if embedded_surfaces is None and surfaces is None:
                raise SurfaceHookDisabledError(
                    f"INVALID_BOOK: {where}.vol_source={vol_source!r} requires --surfaces / surfaces=... "
                    "or embedded bound_surfaces in oe40.book.v3 (docs/oe80_spec.md)"
                )
            if "vol" in p:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} cannot specify explicit 'vol' alongside vol_source={vol_source!r}"
                )
            if exercise != "european":
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} surface vol_source is strictly limited to European options (got {exercise!r})"
                )
            if expiry <= 0.0:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where}.expiry must be > 0 for surface-marked options, got {expiry!r}"
                )
            surf_id = vol_source[len("surface:"):]
            if embedded_surfaces is not None:
                if surf_id not in embedded_surfaces:
                    raise InvalidBookError(
                        f"INVALID_BOOK: {where}.vol_source surface_id {surf_id!r} not found in bound_surfaces"
                    )
                bound_surf = embedded_surfaces[surf_id]
                if surfaces is not None:
                    if surf_id not in surfaces:
                        raise SurfaceBindingMismatchError(
                            f"SURFACE_BINDING_MISMATCH: surface_id {surf_id!r} missing from external surfaces"
                        )
                    try:
                        ext_bs = BoundSurface.from_surface_entry(surf_id, surfaces[surf_id])
                    except InvalidBookError as exc:
                        raise SurfaceBindingMismatchError(
                            f"SURFACE_BINDING_MISMATCH: external surfaces[{surf_id!r}] invalid ({exc})"
                        ) from None
                    if ext_bs.sha256 != bound_surf.sha256:
                        raise SurfaceBindingMismatchError(
                            f"SURFACE_BINDING_MISMATCH: external surfaces[{surf_id!r}] digest != embedded digest"
                        )
            else:
                assert surfaces is not None
                if surf_id not in surfaces:
                    raise InvalidBookError(
                        f"INVALID_BOOK: {where}.vol_source surface_id {surf_id!r} not found in surfaces"
                    )
                bound_surf = BoundSurface.from_surface_entry(surf_id, surfaces[surf_id])

            if bound_surf.ticker != und:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} underlying {und!r} does not match surface {surf_id!r} ticker {bound_surf.ticker!r}"
                )
            if valuation_date is not None and bound_surf.valuation_date != valuation_date:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} surface {surf_id!r} date {bound_surf.valuation_date!r} "
                    f"!= book valuation_date {valuation_date!r}"
                )
            if book_slice_date is None:
                book_slice_date = bound_surf.valuation_date
            elif bound_surf.valuation_date != book_slice_date:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} surface {surf_id!r} date {bound_surf.valuation_date!r} "
                    f"conflicts with earlier date {book_slice_date!r}"
                )
            mkt_u = markets[und]
            if abs(mkt_u.spot - bound_surf.spot) > SMILE_SPOT_REL_TOL * max(abs(bound_surf.spot), 1.0):
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} market spot {mkt_u.spot} != surface spot {bound_surf.spot}"
                )

            cal_surf = bound_surf.to_calibrated_surface()
            q_base = oe80.query_surface(cal_surf, strike, expiry, option_type=opt_type, compute_iv=True)
            if q_base["abstained"] or q_base["price_usd"] is None:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} outside bound surface {surf_id!r} support: {q_base.get('reason')}"
                )
            if abs(mkt_u.rate - float(q_base["rate"])) > SMILE_RATE_ABS_TOL or abs(mkt_u.dividend - float(q_base["dividend"])) > SMILE_RATE_ABS_TOL:
                raise InvalidBookError(
                    f"INVALID_BOOK: {where} market rate/dividend ({mkt_u.rate}, {mkt_u.dividend}) inconsistent "
                    f"with surface carry ({q_base['rate']}, {q_base['dividend']}) at T={expiry}"
                )

            base_k = math.log(float(q_base["x"]))
            base_curve_status = str(q_base["domain_status"])
            base_curve_reason = str(q_base.get("reason", ""))
            base_surf_price = float(q_base["price_usd"])
            base_surf_iv_status = str(q_base["iv_status"])
            vol = None if q_base["iv"] is None else float(q_base["iv"])
            bound_surfaces_used[surf_id] = bound_surf
        else:
            raise InvalidBookError(
                f"INVALID_BOOK: {where}.vol_source must be 'flat', 'smile:<slice_id>', or 'surface:<surface_id>', got {vol_source!r}"
            )

        positions.append(PositionSpec(
            id=pid,
            underlying=und,
            instrument="option",
            quantity=qty_int,
            multiplier=mult_int,
            option_type=opt_type,
            exercise=exercise,
            strike=strike,
            expiry=expiry,
            vol=vol,
            steps=steps_int,
            vol_source=vol_source,
            smile_stickiness=stickiness,
            smile_extrapolated=smile_extrap,
            expiry_date=pos_expiry_date,
            bound_smile=bound_slice,
            base_k=base_k,
            base_curve_status=base_curve_status,
            base_curve_reason=base_curve_reason,
            bound_surface=bound_surf,
            base_surface_price_usd=base_surf_price,
            base_surface_iv_status=base_surf_iv_status,
        ))

    book = BookSpec(
        valuation_label=label,
        currency=currency,
        markets=markets,
        positions=tuple(positions),
        valuation_date=valuation_date,
        valuation_date_verified=valuation_date_verified,
        schema_version=SURFACE_BOOK_SCHEMA_VERSION if bound_surfaces_used else BOOK_SCHEMA_VERSION,
        bound_smile_slices=bound_slices_used,
        bound_surfaces=bound_surfaces_used,
    )
    _verify_book_smile_bindings(book, smile_slices=smile_slices)
    _verify_book_surface_bindings(book, surfaces=surfaces)
    return book


def load_book(
    path: Path | str,
    smile_slices: Optional[Mapping[str, Any]] = None,
    surfaces: Optional[Mapping[str, Any]] = None,
) -> BookSpec:
    text = Path(path).read_text(encoding="utf-8")
    try:
        raw = json.loads(text, parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise InvalidBookError(f"INVALID_BOOK: malformed JSON ({exc})") from None
    return validate_book(raw, smile_slices=smile_slices, surfaces=surfaces)


# --------------------------------------------------------------------------------------
# Strict underlying-aware aggregation helpers (§3)
# --------------------------------------------------------------------------------------
def sum_share_exposure(rows: Sequence[Dict[str, Any]], field: str) -> Tuple[Optional[float], int]:
    """Sum a share-denominated exposure strictly within ONE underlying.

    Raises :class:`ValueError` if ``rows`` contain more than one distinct underlying.
    Returns ``(total_or_None, incomplete_components)``.
    """
    underlyings = {str(r["underlying"]) for r in rows}
    if len(underlyings) > 1:
        raise ValueError(
            f"cannot sum share-denominated exposure {field!r} across incompatible underlyings: {sorted(underlyings)}"
        )
    vals: List[float] = []
    n_null = 0
    for r in rows:
        v = r.get(field)
        if v is None:
            n_null += 1
        else:
            vals.append(float(v))
    if n_null > 0:
        return None, n_null
    return float(math.fsum(vals)), 0


def sum_usd_exposure(rows: Sequence[Dict[str, Any]], field: str) -> Tuple[Optional[float], int]:
    """Sum a USD-denominated exposure across rows; any ``None`` makes the total ``None``."""
    vals: List[float] = []
    n_null = 0
    for r in rows:
        v = r.get(field)
        if v is None:
            n_null += 1
        else:
            vals.append(float(v))
    if n_null > 0:
        return None, n_null
    return float(math.fsum(vals)), 0


# --------------------------------------------------------------------------------------
# Pricing helpers & authoritative shocked vol resolution (§3, §4, OE-70)
# --------------------------------------------------------------------------------------
def _make_option_request(pos: PositionSpec, spot: float, rate: float, div: float, vol: float) -> Dict[str, Any]:
    assert pos.instrument == "option"
    assert pos.option_type is not None and pos.strike is not None and pos.expiry is not None
    if pos.exercise == "european":
        return european_price_request(pos.option_type, spot, pos.strike, pos.expiry, rate, div, vol)
    assert pos.steps is not None
    return american_price_request(pos.option_type, spot, pos.strike, pos.expiry, rate, div, vol, pos.steps)


def _intrinsic(option_type: str, spot: float, strike: float) -> float:
    return max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)


def _shocked_spot(spot: float, spot_pct: int) -> float:
    return float(spot) if spot_pct == 0 else float(spot * (1.0 + spot_pct / 100.0))


def _shocked_vol(vol: float, vol_pts: int) -> float:
    if vol_pts == 0:
        return float(vol)
    v = float(vol + vol_pts / 100.0)
    # Guard against exact-zero decimal round-off (e.g. 0.05 + (-5)/100 -> 0.0, never -1e-17)
    if -1e-15 < v < 0.0:
        return 0.0
    return v


def _resolve_shocked_position_vol(
    pos: PositionSpec,
    mkt: MarketSpec,
    s_val: float,
    vol_pts: int,
) -> Tuple[Optional[float], Optional[float], str, bool, str, str]:
    """Resolve shocked vol and curve diagnostics using ``pos.bound_smile`` authoritatively.

    Returns ``(vol_prime_or_None, k_shocked_or_None, shocked_curve_status,
    shocked_extrapolated, shocked_reason, priceable_status)``.
    """
    assert pos.vol is not None and pos.expiry is not None
    if not pos.vol_source.startswith("smile:"):
        v_prime = _shocked_vol(float(pos.vol), vol_pts)
        if v_prime < 0.0:
            return v_prime, None, "flat", False, f"invalid_vol_shock: vol_prime={v_prime!r} < 0", "invalid_vol_shock"
        return v_prime, None, "flat", False, "", "priceable"

    bound = pos.bound_smile
    assert bound is not None and pos.strike is not None
    f_base = mkt.spot * math.exp((mkt.rate - mkt.dividend) * float(pos.expiry))
    k_base = math.log(float(pos.strike) / f_base)

    if pos.smile_stickiness == "sticky_moneyness":
        if s_val == mkt.spot:
            k_eval = k_base
        else:
            f_shock = s_val * math.exp((mkt.rate - mkt.dividend) * float(pos.expiry))
            k_eval = math.log(float(pos.strike) / f_shock)
        base_v, shocked_status, shocked_extrap, shocked_reason = bound.evaluate_at_k(k_eval)
        if base_v is None:
            return None, k_eval, "unusable_model_input", True, shocked_reason, "unusable_model_input"
    else:
        # sticky_strike: smile is not re-evaluated at shocked moneyness; strike mark stays fixed
        k_eval = k_base
        base_v, shocked_status, shocked_extrap, shocked_reason = bound.evaluate_at_k(k_base)
        if base_v is None:
            return None, k_base, "unusable_model_input", True, shocked_reason, "unusable_model_input"

    v_prime = _shocked_vol(base_v, vol_pts)
    if v_prime < 0.0:
        inv_msg = f"invalid_vol_shock: vol_prime={v_prime!r} < 0"
        reason = inv_msg if not shocked_reason else f"{shocked_reason}; {inv_msg}"
        return v_prime, k_eval, shocked_status, shocked_extrap, reason, "invalid_vol_shock"
    return v_prime, k_eval, shocked_status, shocked_extrap, shocked_reason, "priceable"


def _append_curve_flags(
    flags: List[str],
    bound: Optional[BoundSmileSlice],
    curve_status: str,
    extrapolated: bool,
    k_val: Optional[float],
) -> None:
    if bound is not None and bound.feasibility == "thin" and "thin_slice" not in flags:
        flags.append("thin_slice")
    if curve_status == "unusable_model_input":
        if "unusable_model_input" not in flags:
            flags.append("unusable_model_input")
        if bound is not None and k_val is not None and math.isfinite(k_val):
            if (k_val < bound.k_min or k_val > bound.k_max) and "smile_extrapolated" not in flags:
                flags.append("smile_extrapolated")
    elif extrapolated:
        if "smile_extrapolated" not in flags:
            flags.append("smile_extrapolated")


def _resolve_shocked_surface_position(
    pos: PositionSpec,
    mkt: MarketSpec,
    s_val: float,
    vol_pts: int,
    stressed_cache: Optional[Dict[Tuple[str, str, float, int, str], Tuple[bool, str]]] = None,
    cal_cache: Optional[Dict[Tuple[str, str], Any]] = None,
) -> Tuple[Optional[float], Optional[float], Optional[float], str, str, str, List[str]]:
    """Resolve shocked vol or direct surface price for ``vol_source='surface:<id>'``.

    Returns ``(vol_prime_or_None, direct_unit_price_or_None, k_shocked_or_None,
    shocked_curve_status, shocked_reason, priceable_status, extra_flags)``.
    """
    from . import oe80_surface as oe80

    bs = pos.bound_surface
    assert bs is not None and pos.strike is not None and pos.expiry is not None and pos.option_type is not None
    sid = bs.surface_id
    cal_key = (sid, bs.sha256)
    if cal_cache is not None and cal_key in cal_cache:
        cal_surf = cal_cache[cal_key]
    else:
        cal_surf = bs.to_calibrated_surface()
        if cal_cache is not None:
            cal_cache[cal_key] = cal_surf

    extra_flags: List[str] = []

    # 1. Stressed-surface knot static no-arbitrage audit (ZERO silent repair; respects stickiness & s_ratio)
    stick = str(pos.smile_stickiness)
    s_ratio = (float(s_val) / float(bs.spot)) if stick == "sticky_strike" else 1.0
    need_audit = (vol_pts != 0) or (stick == "sticky_strike" and abs(s_ratio - 1.0) > 1e-15)
    if need_audit:
        ckey = (sid, bs.sha256, round(float(s_ratio), 12), int(vol_pts), stick)
        if stressed_cache is not None and ckey in stressed_cache:
            stress_ok, stress_reason = stressed_cache[ckey]
        else:
            stress_ok, stress_reason = _audit_stressed_surface(bs, int(vol_pts), s_val=s_val, stickiness=stick)
            if stressed_cache is not None:
                stressed_cache[ckey] = (stress_ok, stress_reason)
        if not stress_ok:
            extra_flags.append("invalid_stressed_surface")
            return None, None, pos.base_k, "invalid_stressed_surface", stress_reason, "invalid_stressed_surface", extra_flags

    # 2. Query surface respecting sticky_moneyness vs sticky_strike
    if pos.smile_stickiness == "sticky_moneyness" and s_val != mkt.spot:
        q_res = oe80.query_surface(
            cal_surf, float(pos.strike), float(pos.expiry),
            option_type=pos.option_type, compute_iv=True, spot_override=s_val,
        )
        if q_res["abstained"] or q_res["price_usd"] is None:
            extra_flags.append("outside_surface_support")
            k_sh = math.log(float(q_res["x"])) if q_res.get("x") is not None and float(q_res["x"]) > 0.0 else None
            return None, None, k_sh, "outside_surface_support", str(q_res.get("reason", "outside_surface_support")), "outside_surface_support", extra_flags
        k_eval = math.log(float(q_res["x"]))
        dom_status = str(q_res["domain_status"])
        dom_reason = str(q_res.get("reason", ""))
        if dom_status == "outside_bracket_support":
            extra_flags.append("outside_bracket_support")
        base_iv = None if q_res["iv"] is None else float(q_res["iv"])
        direct_price = float(q_res["price_usd"])
    else:
        k_eval = pos.base_k
        dom_status = pos.base_curve_status
        dom_reason = pos.base_curve_reason
        if dom_status == "outside_bracket_support":
            extra_flags.append("outside_bracket_support")
        base_iv = None if pos.vol is None else float(pos.vol)
        direct_price = pos.base_surface_price_usd if s_val == mkt.spot else None

    # 3. Separate price feasibility from IV identifiability (price_only vs vol shocks)
    if base_iv is None:
        if vol_pts != 0:
            extra_flags.append("unusable_vol_shock_unidentified_iv")
            return (
                None, None, k_eval, "unusable_vol_shock_unidentified_iv",
                "nonzero vol shock blocked on price_only leg with unidentified IV",
                "unusable_vol_shock_unidentified_iv", extra_flags,
            )
        if direct_price is None:
            extra_flags.append("unusable_vol_shock_unidentified_iv")
            return (
                None, None, k_eval, "unusable_vol_shock_unidentified_iv",
                "spot shock under sticky_strike requires identifiable IV",
                "unusable_vol_shock_unidentified_iv", extra_flags,
            )
        extra_flags.append("price_only")
        return None, float(direct_price), k_eval, dom_status, dom_reason, "priceable", extra_flags

    v_prime = _shocked_vol(base_iv, vol_pts)
    if v_prime < 0.0:
        inv_msg = f"invalid_vol_shock: vol_prime={v_prime!r} < 0"
        reason = inv_msg if not dom_reason else f"{dom_reason}; {inv_msg}"
        return v_prime, None, k_eval, dom_status, reason, "invalid_vol_shock", extra_flags
    return v_prime, None, k_eval, dom_status, dom_reason, "priceable", extra_flags


def _evaluate_positions_batch(
    book: BookSpec,
    bridge: BridgeLike,
    spot_shocks_by_underlying: Dict[str, int],
    vol_shocks_by_underlying: Dict[str, int],
    explicit_spot_override: Optional[Dict[str, float]] = None,
    smile_slices: Optional[Mapping[str, Any]] = None,
    surfaces: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate every position in ``book`` at the requested shocked state in ONE bridge call."""
    _verify_book_smile_bindings(book, smile_slices=smile_slices)
    _verify_book_surface_bindings(book, surfaces=surfaces)

    reqs: List[Dict[str, Any]] = []
    req_pos_indices: List[int] = []
    pre_rows: List[Dict[str, Any]] = []
    stressed_cache: Dict[Tuple[str, str, float, int, str], Tuple[bool, str]] = {}
    cal_cache: Dict[Tuple[str, str], Any] = {}
    shocked_underlyings: set[str] = set()
    for u in book.underlyings:
        mkt_u = book.markets[u]
        s_pct_u = int(spot_shocks_by_underlying.get(u, 0))
        v_pts_u = int(vol_shocks_by_underlying.get(u, 0))
        s_val_u = (
            float(explicit_spot_override[u])
            if (explicit_spot_override and u in explicit_spot_override)
            else _shocked_spot(mkt_u.spot, s_pct_u)
        )
        if v_pts_u != 0 or abs(s_val_u - mkt_u.spot) > 1e-15 * max(abs(mkt_u.spot), 1.0):
            shocked_underlyings.add(u)

    for idx, pos in enumerate(book.positions):
        mkt = book.markets[pos.underlying]
        s_pct = int(spot_shocks_by_underlying.get(pos.underlying, 0))
        v_pts = int(vol_shocks_by_underlying.get(pos.underlying, 0))
        s_val = (
            float(explicit_spot_override[pos.underlying])
            if (explicit_spot_override and pos.underlying in explicit_spot_override)
            else _shocked_spot(mkt.spot, s_pct)
        )
        n_units = pos.notional_units
        flags: List[str] = []
        bound = pos.bound_smile
        bsurf = pos.bound_surface
        slice_id = bound.slice_id if bound is not None else (bsurf.surface_id if bsurf is not None else "")
        slice_sha = bound.sha256 if bound is not None else (bsurf.sha256 if bsurf is not None else "")
        k_min = bound.k_min if bound is not None else (math.log(bsurf.x_grid[0]) if bsurf is not None else None)
        k_max = bound.k_max if bound is not None else (math.log(bsurf.x_grid[-1]) if bsurf is not None else None)

        common_curve = {
            "vol_source": pos.vol_source,
            "smile_stickiness": pos.smile_stickiness if pos.instrument == "option" else "",
            "smile_extrapolated": bool(pos.smile_extrapolated),
            "expiry_date": pos.expiry_date,
            "slice_id": slice_id,
            "slice_sha256": slice_sha,
            "base_k": pos.base_k,
            "k_base": pos.base_k,
            "k_shocked": pos.base_k,
            "k_min": k_min,
            "k_max": k_max,
            "base_curve_status": pos.base_curve_status,
            "base_curve_reason": pos.base_curve_reason,
            "shocked_curve_status": pos.base_curve_status,
            "shocked_reason": pos.base_curve_reason,
            "priceable_status": "priceable",
        }

        if not math.isfinite(s_val) or s_val <= 0.0:
            flags.append("invalid_spot")
            pre_rows.append({
                "id": pos.id, "underlying": pos.underlying, "instrument": pos.instrument,
                "option_type": pos.option_type, "exercise": pos.exercise, "strike": pos.strike,
                "expiry": pos.expiry, "vol": pos.vol, "vol_shocked": None, "steps": pos.steps,
                "quantity": pos.quantity, "multiplier": pos.multiplier, "notional_units": n_units,
                "spot_base": mkt.spot, "spot_shocked": s_val, "rate": mkt.rate, "dividend": mkt.dividend,
                **common_curve,
                "k_shocked": None, "shocked_curve_status": "invalid_spot",
                "shocked_reason": "invalid_spot", "priceable_status": "invalid_spot",
                "unit_price": None, "unit_delta": None, "unit_gamma": None, "unit_vega": None,
                "value_usd": None, "delta_shares": None, "delta_usd": None,
                "gamma_shares_per_usd": None, "gamma_pnl_1pct_usd": None, "vega_usd_per_volpt": None,
                "flags": sorted(set(flags)), "error": "invalid_spot", "ok": False,
            })
            continue

        if pos.instrument == "stock":
            val_usd = float(n_units * s_val)
            d_sh = float(n_units)
            pre_rows.append({
                "id": pos.id, "underlying": pos.underlying, "instrument": "stock",
                "option_type": None, "exercise": None, "strike": None,
                "expiry": None, "vol": None, "vol_shocked": None, "steps": None,
                "quantity": pos.quantity, "multiplier": 1, "notional_units": n_units,
                "spot_base": mkt.spot, "spot_shocked": s_val, "rate": mkt.rate, "dividend": mkt.dividend,
                **common_curve,
                "unit_price": s_val, "unit_delta": 1.0, "unit_gamma": 0.0, "unit_vega": 0.0,
                "value_usd": val_usd, "delta_shares": d_sh, "delta_usd": val_usd,
                "gamma_shares_per_usd": 0.0, "gamma_pnl_1pct_usd": 0.0, "vega_usd_per_volpt": 0.0,
                "flags": sorted(set(flags)), "error": "", "ok": True,
            })
            continue

        if pos.vol_source.startswith("surface:"):
            v_val, direct_p, k_shocked, shocked_status, shocked_reason, priceable_status, s_flags = (
                _resolve_shocked_surface_position(pos, mkt, s_val, v_pts, stressed_cache=stressed_cache, cal_cache=cal_cache)
            )
            flags.extend(s_flags)
            if priceable_status != "priceable":
                if priceable_status == "invalid_vol_shock" and "invalid_vol_shock" not in flags:
                    flags.append("invalid_vol_shock")
                pre_rows.append({
                    "id": pos.id, "underlying": pos.underlying, "instrument": "option",
                    "option_type": pos.option_type, "exercise": pos.exercise, "strike": pos.strike,
                    "expiry": pos.expiry, "vol": pos.vol, "vol_shocked": v_val, "steps": pos.steps,
                    "quantity": pos.quantity, "multiplier": pos.multiplier, "notional_units": n_units,
                    "spot_base": mkt.spot, "spot_shocked": s_val, "rate": mkt.rate, "dividend": mkt.dividend,
                    **common_curve,
                    "k_shocked": k_shocked, "shocked_curve_status": shocked_status,
                    "shocked_reason": shocked_reason, "priceable_status": priceable_status,
                    "unit_price": None, "unit_delta": None, "unit_gamma": None, "unit_vega": None,
                    "value_usd": None, "delta_shares": None, "delta_usd": None,
                    "gamma_shares_per_usd": None, "gamma_pnl_1pct_usd": None, "vega_usd_per_volpt": None,
                    "flags": sorted(set(flags)), "error": f"{priceable_status}: {shocked_reason}", "ok": False,
                })
                continue
            if direct_p is not None and v_val is None:
                flags.append("undefined_greek")
                pre_rows.append({
                    "id": pos.id, "underlying": pos.underlying, "instrument": "option",
                    "option_type": pos.option_type, "exercise": pos.exercise, "strike": pos.strike,
                    "expiry": pos.expiry, "vol": pos.vol, "vol_shocked": None, "steps": pos.steps,
                    "quantity": pos.quantity, "multiplier": pos.multiplier, "notional_units": n_units,
                    "spot_base": mkt.spot, "spot_shocked": s_val, "rate": mkt.rate, "dividend": mkt.dividend,
                    **common_curve,
                    "k_shocked": k_shocked, "shocked_curve_status": shocked_status,
                    "shocked_reason": shocked_reason, "priceable_status": "priceable",
                    "unit_price": float(direct_p), "unit_delta": None, "unit_gamma": None, "unit_vega": None,
                    "value_usd": float(n_units * direct_p), "delta_shares": None, "delta_usd": None,
                    "gamma_shares_per_usd": None, "gamma_pnl_1pct_usd": None, "vega_usd_per_volpt": None,
                    "flags": sorted(set(flags)), "error": "", "ok": True,
                })
                continue
            assert v_val is not None
            if v_val == 0.0:
                flags.append("zero_vol_boundary")
            reqs.append(_make_option_request(pos, s_val, mkt.rate, mkt.dividend, v_val))
            req_pos_indices.append(idx)
            pre_rows.append({
                "id": pos.id, "underlying": pos.underlying, "instrument": "option",
                "option_type": pos.option_type, "exercise": pos.exercise, "strike": pos.strike,
                "expiry": pos.expiry, "vol": pos.vol, "vol_shocked": v_val, "steps": pos.steps,
                "quantity": pos.quantity, "multiplier": pos.multiplier, "notional_units": n_units,
                "spot_base": mkt.spot, "spot_shocked": s_val, "rate": mkt.rate, "dividend": mkt.dividend,
                **common_curve,
                "k_shocked": k_shocked, "shocked_curve_status": shocked_status,
                "shocked_reason": shocked_reason, "priceable_status": "priceable",
                "flags": sorted(set(flags)), "error": "", "ok": True,
            })
            continue

        assert pos.vol is not None and pos.expiry is not None
        v_val, k_shocked, shocked_status, shocked_extrap, shocked_reason, priceable_status = (
            _resolve_shocked_position_vol(pos, mkt, s_val, v_pts)
        )
        _append_curve_flags(flags, bound, shocked_status, shocked_extrap, k_shocked)

        if pos.expiry == 0.0:
            flags.append("expired_position")

        if priceable_status == "unusable_model_input":
            pre_rows.append({
                "id": pos.id, "underlying": pos.underlying, "instrument": "option",
                "option_type": pos.option_type, "exercise": pos.exercise, "strike": pos.strike,
                "expiry": pos.expiry, "vol": pos.vol, "vol_shocked": None, "steps": pos.steps,
                "quantity": pos.quantity, "multiplier": pos.multiplier, "notional_units": n_units,
                "spot_base": mkt.spot, "spot_shocked": s_val, "rate": mkt.rate, "dividend": mkt.dividend,
                **common_curve,
                "k_shocked": k_shocked, "shocked_curve_status": shocked_status,
                "shocked_reason": shocked_reason, "priceable_status": priceable_status,
                "unit_price": None, "unit_delta": None, "unit_gamma": None, "unit_vega": None,
                "value_usd": None, "delta_shares": None, "delta_usd": None,
                "gamma_shares_per_usd": None, "gamma_pnl_1pct_usd": None, "vega_usd_per_volpt": None,
                "flags": sorted(set(flags)), "error": f"unusable_model_input: {shocked_reason}", "ok": False,
            })
            continue

        assert v_val is not None
        if priceable_status == "invalid_vol_shock" or v_val < 0.0:
            flags.append("invalid_vol_shock")
            pre_rows.append({
                "id": pos.id, "underlying": pos.underlying, "instrument": "option",
                "option_type": pos.option_type, "exercise": pos.exercise, "strike": pos.strike,
                "expiry": pos.expiry, "vol": pos.vol, "vol_shocked": v_val, "steps": pos.steps,
                "quantity": pos.quantity, "multiplier": pos.multiplier, "notional_units": n_units,
                "spot_base": mkt.spot, "spot_shocked": s_val, "rate": mkt.rate, "dividend": mkt.dividend,
                **common_curve,
                "k_shocked": k_shocked, "shocked_curve_status": shocked_status,
                "shocked_reason": shocked_reason, "priceable_status": "invalid_vol_shock",
                "unit_price": None, "unit_delta": None, "unit_gamma": None, "unit_vega": None,
                "value_usd": None, "delta_shares": None, "delta_usd": None,
                "gamma_shares_per_usd": None, "gamma_pnl_1pct_usd": None, "vega_usd_per_volpt": None,
                "flags": sorted(set(flags)), "error": f"invalid_vol_shock: vol_prime={v_val!r} < 0", "ok": False,
            })
            continue

        if v_val == 0.0:
            flags.append("zero_vol_boundary")

        reqs.append(_make_option_request(pos, s_val, mkt.rate, mkt.dividend, v_val))
        req_pos_indices.append(idx)
        pre_rows.append({
            "id": pos.id, "underlying": pos.underlying, "instrument": "option",
            "option_type": pos.option_type, "exercise": pos.exercise, "strike": pos.strike,
            "expiry": pos.expiry, "vol": pos.vol, "vol_shocked": v_val, "steps": pos.steps,
            "quantity": pos.quantity, "multiplier": pos.multiplier, "notional_units": n_units,
            "spot_base": mkt.spot, "spot_shocked": s_val, "rate": mkt.rate, "dividend": mkt.dividend,
            **common_curve,
            "k_shocked": k_shocked, "shocked_curve_status": shocked_status,
            "shocked_reason": shocked_reason, "priceable_status": "priceable",
            "flags": sorted(set(flags)), "error": "", "ok": True,
        })

    if reqs:
        resps = bridge.run(reqs, raise_on_error=False)
        for pos_idx, resp in zip(req_pos_indices, resps):
            row = pre_rows[pos_idx]
            n_units = row["notional_units"]
            s_val = float(row["spot_shocked"])
            if not resp.get("ok"):
                row["flags"] = sorted(set(row["flags"]) | {"pricing_failure"})
                row["error"] = f"{resp.get('error_code', 'ERROR')}: {resp.get('error', '')}"
                row["priceable_status"] = "pricing_failure"
                row["ok"] = False
                for k in (
                    "unit_price", "unit_delta", "unit_gamma", "unit_vega",
                    "value_usd", "delta_shares", "delta_usd",
                    "gamma_shares_per_usd", "gamma_pnl_1pct_usd", "vega_usd_per_volpt",
                ):
                    row[k] = None
                continue
            raw_p_resp = resp.get("price")
            p_u = None if raw_p_resp is None else float(raw_p_resp)
            d_u = None if resp["delta"] is None else float(resp["delta"])
            g_u = None if resp["gamma"] is None else float(resp["gamma"])
            v_u = None if resp["vega"] is None else float(resp["vega"])
            if d_u is None or g_u is None or v_u is None:
                row["flags"] = sorted(set(row["flags"]) | {"undefined_greek"})
            row["unit_price"] = p_u
            row["unit_delta"] = d_u
            row["unit_gamma"] = g_u
            row["unit_vega"] = v_u
            row["value_usd"] = None if p_u is None else float(n_units * p_u)
            row["delta_shares"] = None if d_u is None else float(n_units * d_u)
            row["delta_usd"] = None if d_u is None else float(n_units * d_u * s_val)
            row["gamma_shares_per_usd"] = None if g_u is None else float(n_units * g_u)
            row["gamma_pnl_1pct_usd"] = None if g_u is None else float(0.5 * n_units * g_u * ((0.01 * s_val) ** 2))
            row["vega_usd_per_volpt"] = None if v_u is None else float(n_units * v_u)

    if shocked_underlyings and book.bound_surfaces:
        _audit_repriced_surface_cohorts(book, pre_rows, tol=1e-7, shocked_underlyings=shocked_underlyings)

    return pre_rows


# --------------------------------------------------------------------------------------
# Base risk table & full 35-scenario shock engine (§3, §4, §5, OE-70)
# --------------------------------------------------------------------------------------
def _mark_reliability_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    extrap_ids = sorted(str(r["id"]) for r in rows if "smile_extrapolated" in r["flags"])
    thin_ids = sorted(str(r["id"]) for r in rows if "thin_slice" in r["flags"])
    unrel_ids = sorted(
        str(r["id"]) for r in rows if (set(r["flags"]) & _UNRELIABLE_MARK_FLAGS) or not r.get("ok", True)
    )
    return {
        "n_smile_extrapolated": len(extrap_ids),
        "smile_extrapolated_ids": ";".join(extrap_ids),
        "n_thin_slice": len(thin_ids),
        "thin_slice_ids": ";".join(thin_ids),
        "n_unreliable_marks": len(unrel_ids),
        "unreliable_mark_ids": ";".join(unrel_ids),
    }


def build_risk_table(book: BookSpec, base_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate base exposures per underlying (including share-denominated) and cross-underlying USD."""
    table: List[Dict[str, Any]] = []
    for u in book.underlyings:
        u_rows = [r for r in base_rows if r["underlying"] == u]
        val, val_inc = sum_usd_exposure(u_rows, "value_usd")
        d_sh, d_sh_inc = sum_share_exposure(u_rows, "delta_shares")
        d_usd, d_usd_inc = sum_usd_exposure(u_rows, "delta_usd")
        g_sh, g_sh_inc = sum_share_exposure(u_rows, "gamma_shares_per_usd")
        g_1p, g_1p_inc = sum_usd_exposure(u_rows, "gamma_pnl_1pct_usd")
        veg, veg_inc = sum_usd_exposure(u_rows, "vega_usd_per_volpt")
        flags_u = sorted({f for r in u_rows for f in r["flags"]})
        table.append({
            "scope": "UNDERLYING",
            "underlying": u,
            "currency": book.currency,
            "cross_underlying_usd_total": False,
            "n_positions": len(u_rows),
            "value_usd": val,
            "value_usd_incomplete": val_inc,
            "delta_shares": d_sh,
            "delta_shares_incomplete": d_sh_inc,
            "delta_usd": d_usd,
            "delta_usd_incomplete": d_usd_inc,
            "gamma_shares_per_usd": g_sh,
            "gamma_shares_incomplete": g_sh_inc,
            "gamma_pnl_1pct_usd": g_1p,
            "gamma_pnl_1pct_incomplete": g_1p_inc,
            "vega_usd_per_volpt": veg,
            "vega_incomplete": veg_inc,
            "incomplete_components": int(max(val_inc, d_sh_inc, d_usd_inc, g_sh_inc, g_1p_inc, veg_inc)),
            **_mark_reliability_summary(u_rows),
            "flags": ";".join(flags_u),
            "vega_note": "",
            "share_note": "",
        })

    # Cross-underlying USD totals ONLY (share-denominated exposures explicitly null / N/A)
    val_all, val_all_inc = sum_usd_exposure(base_rows, "value_usd")
    d_all, d_all_inc = sum_usd_exposure(base_rows, "delta_usd")
    g_all, g_all_inc = sum_usd_exposure(base_rows, "gamma_pnl_1pct_usd")
    v_all, v_all_inc = sum_usd_exposure(base_rows, "vega_usd_per_volpt")
    flags_all = sorted({f for r in base_rows for f in r["flags"]})
    table.append({
        "scope": "CROSS_UNDERLYING_USD",
        "underlying": "ALL",
        "currency": book.currency,
        "cross_underlying_usd_total": True,
        "n_positions": len(base_rows),
        "value_usd": val_all,
        "value_usd_incomplete": val_all_inc,
        "delta_shares": None,
        "delta_shares_incomplete": None,
        "delta_usd": d_all,
        "delta_usd_incomplete": d_all_inc,
        "gamma_shares_per_usd": None,
        "gamma_shares_incomplete": None,
        "gamma_pnl_1pct_usd": g_all,
        "gamma_pnl_1pct_incomplete": g_all_inc,
        "vega_usd_per_volpt": v_all,
        "vega_incomplete": v_all_inc,
        "incomplete_components": int(max(val_all_inc, d_all_inc, g_all_inc, v_all_inc)),
        **_mark_reliability_summary(base_rows),
        "flags": ";".join(flags_all),
        "vega_note": VEGA_CROSS_UNDERLYING_NOTE,
        "share_note": SHARE_CROSS_UNDERLYING_NOTE,
    })
    return table


def _taylor_pnl_position(base_row: Dict[str, Any], s_prime: float, v_prime: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    """Return ``(taylor1_usd, taylor2_usd)`` using base Greeks, or ``(None, None)`` if any base Greek is null."""
    if not base_row["ok"]:
        return None, None
    s0 = float(base_row["spot_base"])
    ds = float(s_prime - s0)
    n_u = base_row["notional_units"]
    if base_row["instrument"] == "stock":
        pnl = float(n_u * ds)
        return pnl, pnl
    d_u, g_u, v_u = base_row["unit_delta"], base_row["unit_gamma"], base_row["unit_vega"]
    if d_u is None or g_u is None or v_u is None or v_prime is None:
        return None, None
    d_sig_pts = 100.0 * (float(v_prime) - float(base_row["vol"]))
    t1 = float(n_u * (d_u * ds + v_u * d_sig_pts))
    t2 = float(n_u * (d_u * ds + 0.5 * g_u * (ds * ds) + v_u * d_sig_pts))
    return t1, t2


def _aggregate_scenario_slice(
    base_rows: Sequence[Dict[str, Any]],
    shocked_rows: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Aggregate exact P&L, Taylor 1st/2nd order P&L, residuals (USD & rel), flags, and OE-70 diagnostics."""
    exact_all: List[Optional[float]] = []
    exact_elig: List[Optional[float]] = []
    t1_elig: List[float] = []
    t2_elig: List[float] = []
    elig_notional_terms: List[float] = []
    taylor_excluded: List[str] = []
    flags: set[str] = set()
    invalid_reasons: List[str] = []

    base_extrap_ids: List[str] = []
    shocked_extrap_ids: List[str] = []
    thin_ids: List[str] = []
    unusable_ids: List[str] = []
    pricing_fail_ids: List[str] = []
    invalid_vol_ids: List[str] = []
    flagged_stress_ids: List[str] = []
    status_counts: Dict[str, int] = {}

    for br, sr in zip(base_rows, shocked_rows):
        pid = str(br["id"])
        sr_flags = set(sr["flags"])
        for f in sr_flags:
            flags.add(f)

        base_status = str(br.get("base_curve_status", "flat"))
        shocked_status = str(sr.get("shocked_curve_status", base_status))
        status_counts[shocked_status] = status_counts.get(shocked_status, 0) + 1

        if base_status in _EXTRAPOLATED_CURVE_STATUSES or bool(br.get("smile_extrapolated", False)):
            base_extrap_ids.append(pid)
        if shocked_status in _EXTRAPOLATED_CURVE_STATUSES or "smile_extrapolated" in sr_flags:
            shocked_extrap_ids.append(pid)
        if "thin_slice" in sr_flags or shocked_status in ("thin_slice", "thin_slice_outside_support"):
            thin_ids.append(pid)
        if "unusable_model_input" in sr_flags or shocked_status == "unusable_model_input":
            unusable_ids.append(pid)
        if "pricing_failure" in sr_flags:
            pricing_fail_ids.append(pid)
        if "invalid_vol_shock" in sr_flags:
            invalid_vol_ids.append(pid)
        if (sr_flags & _STRESS_FLAGGED_FLAGS) or not sr["ok"]:
            flagged_stress_ids.append(pid)

        if not sr["ok"] and sr["error"]:
            invalid_reasons.append(f"{sr['id']}:{sr['error']}")
        if br["value_usd"] is None or sr["value_usd"] is None:
            ex_pnl: Optional[float] = None
        else:
            ex_pnl = (
                0.0
                if (
                    sr["spot_shocked"] == br["spot_base"]
                    and sr["vol_shocked"] == br["vol"]
                    and sr["value_usd"] == br["value_usd"]
                )
                else float(sr["value_usd"] - br["value_usd"])
            )
        exact_all.append(ex_pnl)

        t1, t2 = _taylor_pnl_position(br, float(sr["spot_shocked"]), sr["vol_shocked"])
        if t1 is None or t2 is None:
            taylor_excluded.append(pid)
        else:
            t1_elig.append(t1)
            t2_elig.append(t2)
            exact_elig.append(ex_pnl)
            elig_notional_terms.append(abs(float(br["notional_units"])) * float(br["spot_base"]))

    n_inc_exact = sum(1 for x in exact_all if x is None)
    exact_pnl_usd = None if n_inc_exact > 0 else float(math.fsum(x for x in exact_all if x is not None))

    n_inc_elig = sum(1 for x in exact_elig if x is None)
    exact_elig_usd = None if (len(exact_elig) == 0 or n_inc_elig > 0) else float(math.fsum(x for x in exact_elig if x is not None))
    t1_sum = float(math.fsum(t1_elig)) if t1_elig else None
    t2_sum = float(math.fsum(t2_elig)) if t2_elig else None

    if exact_elig_usd is not None and t1_sum is not None and t2_sum is not None:
        res1_usd: Optional[float] = float(exact_elig_usd - t1_sum)
        res2_usd: Optional[float] = float(exact_elig_usd - t2_sum)
        denom = max(abs(exact_elig_usd), 1e-8 * float(math.fsum(elig_notional_terms)))
        res1_rel: Optional[float] = float(abs(res1_usd) / denom) if denom > 0.0 else 0.0
        res2_rel: Optional[float] = float(abs(res2_usd) / denom) if denom > 0.0 else 0.0
    else:
        res1_usd = res2_usd = res1_rel = res2_rel = None

    base_extrap_ids = sorted(set(base_extrap_ids))
    shocked_extrap_ids = sorted(set(shocked_extrap_ids))
    thin_ids = sorted(set(thin_ids))
    unusable_ids = sorted(set(unusable_ids))
    pricing_fail_ids = sorted(set(pricing_fail_ids))
    invalid_vol_ids = sorted(set(invalid_vol_ids))
    flagged_stress_ids = sorted(set(flagged_stress_ids))
    taylor_excluded_sorted = sorted(set(taylor_excluded))

    if n_inc_exact > 0:
        scenario_status = "incomplete"
    elif len(flagged_stress_ids) > 0:
        scenario_status = "flagged"
    else:
        scenario_status = "ok"

    curve_diag = {
        "scenario_status": scenario_status,
        "shocked_curve_status_counts": {k: status_counts[k] for k in sorted(status_counts.keys())},
        "base_smile_extrapolated_ids": base_extrap_ids,
        "shocked_smile_extrapolated_ids": shocked_extrap_ids,
        "thin_slice_ids": thin_ids,
        "unusable_model_input_ids": unusable_ids,
        "pricing_failure_ids": pricing_fail_ids,
        "invalid_vol_shock_ids": invalid_vol_ids,
        "flagged_stress_estimate_ids": flagged_stress_ids,
    }

    return {
        **meta,
        "n_positions": len(base_rows),
        "exact_pnl_usd": exact_pnl_usd,
        "exact_pnl_incomplete_components": int(n_inc_exact),
        "exact_pnl_taylor_eligible_usd": exact_elig_usd,
        "taylor1_pnl_usd": t1_sum,
        "taylor2_pnl_usd": t2_sum,
        "residual1_usd": res1_usd,
        "residual2_usd": res2_usd,
        "residual1_rel": res1_rel,
        "residual2_rel": res2_rel,
        "n_taylor_excluded": len(taylor_excluded_sorted),
        "taylor_excluded_ids": ";".join(taylor_excluded_sorted),
        "n_base_smile_extrapolated": len(base_extrap_ids),
        "base_smile_extrapolated_ids": ";".join(base_extrap_ids),
        "n_shocked_smile_extrapolated": len(shocked_extrap_ids),
        "shocked_smile_extrapolated_ids": ";".join(shocked_extrap_ids),
        "n_thin_slice": len(thin_ids),
        "thin_slice_ids": ";".join(thin_ids),
        "n_unusable_model_inputs": len(unusable_ids),
        "unusable_model_input_ids": ";".join(unusable_ids),
        "n_pricing_failures": len(pricing_fail_ids),
        "pricing_failure_ids": ";".join(pricing_fail_ids),
        "n_invalid_vol_shocks": len(invalid_vol_ids),
        "invalid_vol_shock_ids": ";".join(invalid_vol_ids),
        "n_flagged_stress_estimates": len(flagged_stress_ids),
        "flagged_stress_estimate_ids": ";".join(flagged_stress_ids),
        "scenario_status": scenario_status,
        "curve_diagnostics_json": json.dumps(curve_diag, sort_keys=True, separators=(",", ":"), allow_nan=False),
        "flags": ";".join(sorted(flags)),
        "invalid_reasons": ";".join(sorted(invalid_reasons)),
    }


def _shocked_position_vol(
    pos: PositionSpec,
    mkt: MarketSpec,
    s_val: float,
    vol_pts: int,
    smile_slices: Optional[Mapping[str, Any]] = None,
) -> Optional[float]:
    """Thin wrapper returning shocked vol using ``pos.bound_smile`` authoritatively (or ``None`` if unusable)."""
    v_val, _, _, _, _, _ = _resolve_shocked_position_vol(pos, mkt, s_val, vol_pts)
    return v_val


def run_scenarios(
    book: BookSpec,
    base_rows: Sequence[Dict[str, Any]],
    bridge: BridgeLike,
    smile_slices: Optional[Mapping[str, Any]] = None,
    surfaces: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[int, int], List[Dict[str, Any]]]]:
    """Run all 35 joint scenarios in ONE batched call and derive joint + per-underlying + isolated decompositions.

    Because every position's price depends solely on its own underlying's ``(S', sigma')``, pricing each
    position at all 35 ``(s_pct, v_pts)`` pairs in one deterministic batch yields exact repricing for:
      (i)  ``joint_total`` (all underlyings shocked simultaneously, ``cross_underlying_usd_total = True``);
      (ii) ``joint_underlying`` (per-underlying slice of the joint shock);
      (iii) ``isolated_total`` (only ``shocked_underlying = u`` shocked; all other underlyings held at base ``(0, 0)``).
    """
    _verify_book_smile_bindings(book, smile_slices=smile_slices)
    _verify_book_surface_bindings(book, surfaces=surfaces)

    grid_pairs: List[Tuple[int, int]] = [(s_pct, v_pts) for s_pct in SPOT_SHOCKS_PCT for v_pts in VOL_SHOCKS_PTS]
    reqs: List[Dict[str, Any]] = []
    req_map: List[Tuple[Tuple[int, int], int]] = []
    scenario_pos_rows: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    stressed_cache: Dict[Tuple[str, str, float, int, str], Tuple[bool, str]] = {}
    cal_cache: Dict[Tuple[str, str], Any] = {}

    for sp, vp in grid_pairs:
        if sp == 0 and vp == 0:
            # Base state already computed with identical inputs (INV-3 exact 0.0)
            base_copy: List[Dict[str, Any]] = []
            for br in base_rows:
                row0 = dict(br, flags=list(br["flags"]))
                row0["exact_pnl_usd"] = 0.0 if br.get("value_usd") is not None else None
                base_copy.append(row0)
            scenario_pos_rows[(0, 0)] = base_copy
            continue

        rows_sc: List[Dict[str, Any]] = []
        for idx, (pos, br) in enumerate(zip(book.positions, base_rows)):
            mkt = book.markets[pos.underlying]
            s_val = _shocked_spot(mkt.spot, sp)
            n_u = pos.notional_units
            flags: List[str] = []
            bound = pos.bound_smile
            bsurf = pos.bound_surface
            slice_id = bound.slice_id if bound is not None else (bsurf.surface_id if bsurf is not None else "")
            k_min = bound.k_min if bound is not None else (math.log(bsurf.x_grid[0]) if bsurf is not None else None)
            k_max = bound.k_max if bound is not None else (math.log(bsurf.x_grid[-1]) if bsurf is not None else None)
            stickiness_rule = pos.smile_stickiness if pos.instrument == "option" else ""

            base_meta = {
                "id": pos.id,
                "underlying": pos.underlying,
                "instrument": pos.instrument,
                "notional_units": n_u,
                "spot_base": mkt.spot,
                "spot_shocked": s_val,
                "vol": pos.vol,
                "slice_id": slice_id,
                "stickiness_rule": stickiness_rule,
                "k_base": pos.base_k,
                "k_min": k_min,
                "k_max": k_max,
                "base_curve_status": pos.base_curve_status,
                "base_curve_reason": pos.base_curve_reason,
                "smile_extrapolated": bool(pos.smile_extrapolated),
            }

            if not math.isfinite(s_val) or s_val <= 0.0:
                flags.append("invalid_spot")
                rows_sc.append({
                    **base_meta,
                    "vol_shocked": None,
                    "k_shocked": None,
                    "shocked_curve_status": "invalid_spot",
                    "shocked_reason": "invalid_spot",
                    "priceable_status": "invalid_spot",
                    "unit_price": None,
                    "value_usd": None,
                    "exact_pnl_usd": None,
                    "flags": sorted(set(flags)),
                    "error": "invalid_spot",
                    "ok": False,
                })
                continue

            if pos.instrument == "stock":
                val_usd = float(n_u * s_val)
                pnl = None if br["value_usd"] is None else float(val_usd - float(br["value_usd"]))
                rows_sc.append({
                    **base_meta,
                    "vol_shocked": None,
                    "k_shocked": None,
                    "shocked_curve_status": "not_applicable",
                    "shocked_reason": "",
                    "priceable_status": "priceable",
                    "unit_price": s_val,
                    "value_usd": val_usd,
                    "exact_pnl_usd": pnl,
                    "flags": sorted(set(flags)),
                    "error": "",
                    "ok": True,
                })
                continue

            if pos.vol_source.startswith("surface:"):
                v_val, direct_p, k_shocked, shocked_status, shocked_reason, priceable_status, s_flags = (
                    _resolve_shocked_surface_position(pos, mkt, s_val, vp, stressed_cache=stressed_cache, cal_cache=cal_cache)
                )
                flags.extend(s_flags)
                if priceable_status != "priceable":
                    if priceable_status == "invalid_vol_shock" and "invalid_vol_shock" not in flags:
                        flags.append("invalid_vol_shock")
                    rows_sc.append({
                        **base_meta,
                        "vol_shocked": v_val,
                        "k_shocked": k_shocked,
                        "shocked_curve_status": shocked_status,
                        "shocked_reason": shocked_reason,
                        "priceable_status": priceable_status,
                        "unit_price": None,
                        "value_usd": None,
                        "exact_pnl_usd": None,
                        "flags": sorted(set(flags)),
                        "error": f"{priceable_status}: {shocked_reason}",
                        "ok": False,
                    })
                    continue
                if direct_p is not None and v_val is None:
                    val_usd = float(n_u * direct_p)
                    pnl = None if br["value_usd"] is None else float(val_usd - float(br["value_usd"]))
                    rows_sc.append({
                        **base_meta,
                        "vol_shocked": None,
                        "k_shocked": k_shocked,
                        "shocked_curve_status": shocked_status,
                        "shocked_reason": shocked_reason,
                        "priceable_status": "priceable",
                        "unit_price": float(direct_p),
                        "value_usd": val_usd,
                        "exact_pnl_usd": pnl,
                        "flags": sorted(set(flags)),
                        "error": "",
                        "ok": True,
                    })
                    continue
                assert v_val is not None
                if v_val == 0.0:
                    flags.append("zero_vol_boundary")
                reqs.append(_make_option_request(pos, s_val, mkt.rate, mkt.dividend, v_val))
                req_map.append(((sp, vp), idx))
                rows_sc.append({
                    **base_meta,
                    "vol_shocked": v_val,
                    "k_shocked": k_shocked,
                    "shocked_curve_status": shocked_status,
                    "shocked_reason": shocked_reason,
                    "priceable_status": "priceable",
                    "unit_price": None,
                    "value_usd": None,
                    "exact_pnl_usd": None,
                    "flags": sorted(set(flags)),
                    "error": "",
                    "ok": True,
                })
                continue

            assert pos.vol is not None and pos.expiry is not None
            v_val, k_shocked, shocked_status, shocked_extrap, shocked_reason, priceable_status = (
                _resolve_shocked_position_vol(pos, mkt, s_val, vp)
            )
            _append_curve_flags(flags, bound, shocked_status, shocked_extrap, k_shocked)

            if pos.expiry == 0.0:
                flags.append("expired_position")

            if priceable_status == "unusable_model_input":
                rows_sc.append({
                    **base_meta,
                    "vol_shocked": None,
                    "k_shocked": k_shocked,
                    "shocked_curve_status": shocked_status,
                    "shocked_reason": shocked_reason,
                    "priceable_status": "unusable_model_input",
                    "unit_price": None,
                    "value_usd": None,
                    "exact_pnl_usd": None,
                    "flags": sorted(set(flags)),
                    "error": f"unusable_model_input: {shocked_reason}",
                    "ok": False,
                })
                continue

            assert v_val is not None
            if priceable_status == "invalid_vol_shock" or v_val < 0.0:
                flags.append("invalid_vol_shock")
                rows_sc.append({
                    **base_meta,
                    "vol_shocked": v_val,
                    "k_shocked": k_shocked,
                    "shocked_curve_status": shocked_status,
                    "shocked_reason": shocked_reason,
                    "priceable_status": "invalid_vol_shock",
                    "unit_price": None,
                    "value_usd": None,
                    "exact_pnl_usd": None,
                    "flags": sorted(set(flags)),
                    "error": f"invalid_vol_shock: vol_prime={v_val!r} < 0",
                    "ok": False,
                })
                continue

            if v_val == 0.0:
                flags.append("zero_vol_boundary")

            reqs.append(_make_option_request(pos, s_val, mkt.rate, mkt.dividend, v_val))
            req_map.append(((sp, vp), idx))
            rows_sc.append({
                **base_meta,
                "vol_shocked": v_val,
                "k_shocked": k_shocked,
                "shocked_curve_status": shocked_status,
                "shocked_reason": shocked_reason,
                "priceable_status": "priceable",
                "unit_price": None,
                "value_usd": None,
                "exact_pnl_usd": None,
                "flags": sorted(set(flags)),
                "error": "",
                "ok": True,
            })
        scenario_pos_rows[(sp, vp)] = rows_sc

    if reqs:
        resps = bridge.run(reqs, raise_on_error=False)
        for (pair, pos_idx), resp in zip(req_map, resps):
            row = scenario_pos_rows[pair][pos_idx]
            br = base_rows[pos_idx]
            if not resp.get("ok"):
                row["flags"] = sorted(set(row["flags"]) | {"pricing_failure"})
                row["error"] = f"{resp.get('error_code', 'ERROR')}: {resp.get('error', '')}"
                row["priceable_status"] = "pricing_failure"
                row["ok"] = False
                row["unit_price"] = None
                row["value_usd"] = None
                row["exact_pnl_usd"] = None
            else:
                raw_p_resp = resp.get("price")
                p_u = None if raw_p_resp is None else float(raw_p_resp)
                if resp["delta"] is None or resp["gamma"] is None or resp["vega"] is None:
                    row["flags"] = sorted(set(row["flags"]) | {"undefined_greek"})
                row["unit_price"] = p_u
                val_usd = None if p_u is None else float(row["notional_units"] * p_u)
                row["value_usd"] = val_usd
                if br["value_usd"] is None or val_usd is None:
                    row["exact_pnl_usd"] = None
                else:
                    row["exact_pnl_usd"] = (
                        0.0
                        if (
                            row["spot_shocked"] == br["spot_base"]
                            and row["vol_shocked"] == br["vol"]
                            and val_usd == br["value_usd"]
                        )
                        else float(val_usd - float(br["value_usd"]))
                    )

    # Post-pricing static no-arbitrage cohort audit on actual delivered repriced surface marks
    if book.bound_surfaces:
        all_unds = set(book.underlyings)
        for sp, vp in grid_pairs:
            if sp == 0 and vp == 0:
                continue
            _audit_repriced_surface_cohorts(book, scenario_pos_rows[(sp, vp)], tol=1e-7, shocked_underlyings=all_unds)

    # Assemble scenario summary rows: joint_total, joint_underlying, isolated_total
    out_rows: List[Dict[str, Any]] = []
    for sp, vp in grid_pairs:
        s_rows = scenario_pos_rows[(sp, vp)]
        # (i) Joint all underlyings total (cross-underlying USD)
        out_rows.append(_aggregate_scenario_slice(base_rows, s_rows, {
            "scope": "joint_total",
            "shocked_underlying": "ALL",
            "underlying": "ALL",
            "cross_underlying_usd_total": True,
            "spot_shock_pct": int(sp),
            "vol_shock_pts": int(vp),
        }))
        # (ii) Joint per-underlying breakdown
        for u in book.underlyings:
            b_u = [r for r in base_rows if r["underlying"] == u]
            s_u = [r for r in s_rows if r["underlying"] == u]
            out_rows.append(_aggregate_scenario_slice(b_u, s_u, {
                "scope": "joint_underlying",
                "shocked_underlying": "ALL",
                "underlying": u,
                "cross_underlying_usd_total": False,
                "spot_shock_pct": int(sp),
                "vol_shock_pts": int(vp),
            }))
        # (iii) Per-underlying isolation (only underlying u shocked; all other underlyings held at base (0, 0))
        for u in book.underlyings:
            iso_rows = [
                sr if br["underlying"] == u else dict(br, flags=list(br["flags"]))
                for br, sr in zip(base_rows, s_rows)
            ]
            out_rows.append(_aggregate_scenario_slice(base_rows, iso_rows, {
                "scope": "isolated_total",
                "shocked_underlying": u,
                "underlying": "ALL",
                "cross_underlying_usd_total": True,
                "spot_shock_pct": int(sp),
                "vol_shock_pts": int(vp),
            }))

    return out_rows, scenario_pos_rows


# --------------------------------------------------------------------------------------
# Mandatory Invariants INV-1 .. INV-6 (§6 & OE-70)
# --------------------------------------------------------------------------------------
def _clone_position_with_quantity(p: PositionSpec, new_id: str, new_qty: Union[int, float]) -> PositionSpec:
    return PositionSpec(
        id=new_id,
        underlying=p.underlying,
        instrument=p.instrument,
        quantity=new_qty,
        multiplier=p.multiplier,
        option_type=p.option_type,
        exercise=p.exercise,
        strike=p.strike,
        expiry=p.expiry,
        vol=p.vol,
        steps=p.steps,
        vol_source=p.vol_source,
        smile_stickiness=p.smile_stickiness,
        smile_extrapolated=p.smile_extrapolated,
        expiry_date=p.expiry_date,
        bound_smile=p.bound_smile,
        base_k=p.base_k,
        base_curve_status=p.base_curve_status,
        base_curve_reason=p.base_curve_reason,
        bound_surface=p.bound_surface,
        base_surface_price_usd=p.base_surface_price_usd,
        base_surface_iv_status=p.base_surface_iv_status,
    )


def _check_inv1_offsetting(
    book: BookSpec,
    bridge: BridgeLike,
    smile_slices: Optional[Mapping[str, Any]] = None,
    surfaces: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """INV-1: book + (-book) nets to 0 (|x| <= 1e-12 * A; each pair (q, -q) exactly 0.0)."""
    offset_positions: List[PositionSpec] = []
    for p in book.positions:
        offset_positions.append(p)
        offset_positions.append(_clone_position_with_quantity(p, f"{p.id}__offset", -p.quantity))
    off_book = BookSpec(
        valuation_label=book.valuation_label,
        currency=book.currency,
        markets=book.markets,
        positions=tuple(offset_positions),
        valuation_date=book.valuation_date,
        valuation_date_verified=book.valuation_date_verified,
        schema_version=book.schema_version,
        bound_smile_slices=book.bound_smile_slices,
        bound_surfaces=book.bound_surfaces,
    )
    zero_s = {u: 0 for u in book.underlyings}
    base_off = _evaluate_positions_batch(off_book, bridge, zero_s, zero_s, smile_slices=smile_slices, surfaces=surfaces)
    scen_off, scen_pos_off = run_scenarios(off_book, base_off, bridge, smile_slices=smile_slices, surfaces=surfaces)

    max_pair_abs = 0.0
    max_total_rel = 0.0
    pair_ok = True
    total_ok = True

    exp_fields = ("value_usd", "delta_shares", "delta_usd", "gamma_shares_per_usd", "gamma_pnl_1pct_usd", "vega_usd_per_volpt")
    for i in range(0, len(base_off), 2):
        r1, r2 = base_off[i], base_off[i + 1]
        for f in exp_fields:
            v1, v2 = r1[f], r2[f]
            if (v1 is None) != (v2 is None):
                pair_ok = False
            elif v1 is not None:
                s = abs(v1 + v2)
                max_pair_abs = max(max_pair_abs, s)
                if s != 0.0:
                    pair_ok = False

    for _, s_rows in scen_pos_off.items():
        for i in range(0, len(s_rows), 2):
            v1, v2 = s_rows[i]["value_usd"], s_rows[i + 1]["value_usd"]
            if (v1 is None) != (v2 is None):
                pair_ok = False
            elif v1 is not None:
                s = abs(v1 + v2)
                max_pair_abs = max(max_pair_abs, s)
                if s != 0.0:
                    pair_ok = False

    rt_off = build_risk_table(off_book, base_off)
    for row in rt_off:
        subset = base_off if row["underlying"] == "ALL" else [r for r in base_off if r["underlying"] == row["underlying"]]
        for f in exp_fields:
            tot = row[f]
            if tot is None:
                continue
            A = float(math.fsum(abs(float(r[f])) for r in subset if r[f] is not None))
            rel = abs(float(tot)) / A if A > 0.0 else abs(float(tot))
            max_total_rel = max(max_total_rel, rel)
            if abs(float(tot)) > INV1_REL_TOL * A:
                total_ok = False

    for sr in scen_off:
        tot = sr["exact_pnl_usd"]
        if tot is None:
            continue
        pair_key = (int(sr["spot_shock_pct"]), int(sr["vol_shock_pts"]))
        s_rows = scen_pos_off[pair_key]
        if sr["scope"] == "joint_underlying":
            b_sub = [r for r in base_off if r["underlying"] == sr["underlying"]]
            s_sub = [r for r in s_rows if r["underlying"] == sr["underlying"]]
        elif sr["scope"] == "isolated_total":
            u = sr["shocked_underlying"]
            b_sub = base_off
            s_sub = [s if b["underlying"] == u else b for b, s in zip(base_off, s_rows)]
        else:
            b_sub, s_sub = base_off, s_rows
        A = float(math.fsum(
            abs(float(s["value_usd"]) - float(b["value_usd"]))
            for b, s in zip(b_sub, s_sub)
            if b["value_usd"] is not None and s["value_usd"] is not None
        ))
        rel = abs(float(tot)) / A if A > 0.0 else abs(float(tot))
        max_total_rel = max(max_total_rel, rel)
        if abs(float(tot)) > INV1_REL_TOL * A:
            total_ok = False

    return {
        "passed": bool(pair_ok and total_ok),
        "max_pair_abs": float(max_pair_abs),
        "max_total_rel_A": float(max_total_rel),
        "tolerance_rel_A": INV1_REL_TOL,
    }


def _check_inv2_doubling(
    book: BookSpec,
    base_1x: Sequence[Dict[str, Any]],
    rt_1x: Sequence[Dict[str, Any]],
    scen_1x: Sequence[Dict[str, Any]],
    bridge: BridgeLike,
    smile_slices: Optional[Mapping[str, Any]] = None,
    surfaces: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """INV-2: doubling quantities doubles every exposure and scenario P&L bitwise."""
    pos_2x = tuple(_clone_position_with_quantity(p, p.id, 2 * p.quantity) for p in book.positions)
    book_2x = BookSpec(
        valuation_label=book.valuation_label,
        currency=book.currency,
        markets=book.markets,
        positions=pos_2x,
        valuation_date=book.valuation_date,
        valuation_date_verified=book.valuation_date_verified,
        schema_version=book.schema_version,
        bound_smile_slices=book.bound_smile_slices,
        bound_surfaces=book.bound_surfaces,
    )
    zero_s = {u: 0 for u in book.underlyings}
    base_2x = _evaluate_positions_batch(book_2x, bridge, zero_s, zero_s, smile_slices=smile_slices, surfaces=surfaces)
    rt_2x = build_risk_table(book_2x, base_2x)
    scen_2x, _ = run_scenarios(book_2x, base_2x, bridge, smile_slices=smile_slices, surfaces=surfaces)

    max_diff = 0.0
    ok = True
    exp_fields = ("value_usd", "delta_shares", "delta_usd", "gamma_shares_per_usd", "gamma_pnl_1pct_usd", "vega_usd_per_volpt")
    for r1, r2 in zip(base_1x, base_2x):
        for f in exp_fields:
            v1, v2 = r1[f], r2[f]
            if (v1 is None) != (v2 is None):
                ok = False
            elif v1 is not None:
                d = abs(v2 - 2.0 * v1)
                max_diff = max(max_diff, d)
                if v2 != 2.0 * v1:
                    ok = False

    for r1, r2 in zip(rt_1x, rt_2x):
        for f in exp_fields:
            v1, v2 = r1[f], r2[f]
            if (v1 is None) != (v2 is None):
                ok = False
            elif v1 is not None:
                d = abs(v2 - 2.0 * v1)
                max_diff = max(max_diff, d)
                if v2 != 2.0 * v1:
                    ok = False

    for s1, s2 in zip(scen_1x, scen_2x):
        for f in ("exact_pnl_usd", "exact_pnl_taylor_eligible_usd", "taylor1_pnl_usd", "taylor2_pnl_usd"):
            v1, v2 = s1[f], s2[f]
            if (v1 is None) != (v2 is None):
                ok = False
            elif v1 is not None:
                d = abs(v2 - 2.0 * v1)
                max_diff = max(max_diff, d)
                if v2 != 2.0 * v1:
                    ok = False

    return {"passed": bool(ok), "max_abs_diff": float(max_diff), "tolerance": 0.0}


def _check_inv3_zero_shock(
    base_rows: Sequence[Dict[str, Any]],
    scen_rows: Sequence[Dict[str, Any]],
    scen_pos_rows: Dict[Tuple[int, int], List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """INV-3: scenario (0, 0) yields exact 0.0 P&L on every valid position and aggregate."""
    max_abs = 0.0
    ok = True
    for br, sr in zip(base_rows, scen_pos_rows[(0, 0)]):
        if br["value_usd"] is not None and sr["value_usd"] is not None:
            d = abs(sr["value_usd"] - br["value_usd"])
            max_abs = max(max_abs, d)
            if d != 0.0:
                ok = False
    for sr in scen_rows:
        if int(sr["spot_shock_pct"]) == 0 and int(sr["vol_shock_pts"]) == 0:
            for f in ("exact_pnl_usd", "exact_pnl_taylor_eligible_usd", "taylor1_pnl_usd", "taylor2_pnl_usd"):
                v = sr[f]
                if v is not None:
                    max_abs = max(max_abs, abs(float(v)))
                    if float(v) != 0.0:
                        ok = False
    return {"passed": bool(ok), "max_abs_pnl": float(max_abs), "tolerance": 0.0}


def _is_in_smooth_region(pos: PositionSpec, base_row: Dict[str, Any]) -> bool:
    """§6.1 smooth-region predicate for INV-4."""
    if pos.instrument != "option" or not base_row["ok"]:
        return False
    assert pos.strike is not None and pos.expiry is not None and pos.vol is not None and pos.option_type is not None
    if base_row["unit_delta"] is None or base_row["unit_gamma"] is None or base_row["unit_vega"] is None:
        return False
    S = float(base_row["spot_base"])
    K = float(pos.strike)
    T = float(pos.expiry)
    sig = float(pos.vol)
    if abs(math.log(S / K)) > SMOOTH_MAX_ABS_LOG_MONEYNESS:
        return False
    if T < SMOOTH_MIN_T:
        return False
    if not (SMOOTH_MIN_SIGMA <= sig <= SMOOTH_MAX_SIGMA):
        return False
    if pos.exercise == "american":
        intr = _intrinsic(pos.option_type, S, K)
        if float(base_row["unit_price"]) - intr < SMOOTH_AMER_MIN_TIME_VAL_REL * S:
            return False
    return True


def _check_inv4_fd_greeks(
    book: BookSpec,
    base_rows: Sequence[Dict[str, Any]],
    bridge: BridgeLike,
) -> Dict[str, Any]:
    """INV-4: central FD Greek agreement in the §6.1 smooth region (non-smooth reported, non-gating)."""
    reqs: List[Dict[str, Any]] = []
    meta: List[Tuple[int, PositionSpec, Dict[str, Any], float, float, bool]] = []

    for idx, (pos, br) in enumerate(zip(book.positions, base_rows)):
        if pos.instrument != "option" or not br["ok"] or pos.vol is None:
            continue
        assert pos.vol is not None
        mkt = book.markets[pos.underlying]
        S = mkt.spot
        sig = pos.vol
        smooth = _is_in_smooth_region(pos, br)
        if pos.exercise == "european":
            h_s = INV4_EURO_H_S_REL * S
            h_v = INV4_EURO_H_SIGMA
        else:
            h_s = INV4_AMER_H_S_REL * S
            h_v = min(0.01, sig / 2.0) if sig > 0.0 else 0.0
        if sig - h_v <= 0.0 or S - h_s <= 0.0:
            meta.append((idx, pos, br, h_s, h_v, smooth))
            continue
        reqs.append(_make_option_request(pos, S + h_s, mkt.rate, mkt.dividend, sig))
        reqs.append(_make_option_request(pos, S - h_s, mkt.rate, mkt.dividend, sig))
        reqs.append(_make_option_request(pos, S, mkt.rate, mkt.dividend, sig + h_v))
        reqs.append(_make_option_request(pos, S, mkt.rate, mkt.dividend, sig - h_v))
        meta.append((idx, pos, br, h_s, h_v, smooth))

    resps = bridge.run(reqs, raise_on_error=False) if reqs else []
    r_cursor = 0
    per_pos: List[Dict[str, Any]] = []
    passed = True
    maxima = {
        "euro_max_delta_err": 0.0, "euro_max_gamma_S_err": 0.0, "euro_max_vega_over_S_err": 0.0,
        "amer_max_delta_err": 0.0, "amer_max_gamma_S_err": 0.0, "amer_max_vega_over_S_err": 0.0,
    }

    for _, pos, br, h_s, h_v, smooth in meta:
        S = float(br["spot_base"])
        assert pos.vol is not None
        if pos.vol - h_v <= 0.0 or S - h_s <= 0.0:
            per_pos.append({
                "id": pos.id, "exercise": pos.exercise, "in_smooth_region": smooth,
                "gating": smooth, "passed": (not smooth), "note": "boundary_fd_step_unavailable",
            })
            if smooth:
                passed = False
            continue
        r_sp, r_sm, r_vp, r_vm = resps[r_cursor: r_cursor + 4]
        r_cursor += 4
        if not all(r.get("ok") for r in (r_sp, r_sm, r_vp, r_vm)):
            per_pos.append({
                "id": pos.id, "exercise": pos.exercise, "in_smooth_region": smooth,
                "gating": smooth, "passed": (not smooth), "note": "fd_pricer_failure",
            })
            if smooth:
                passed = False
            continue
        v0 = float(br["unit_price"])
        d_fd = (float(r_sp["price"]) - float(r_sm["price"])) / (2.0 * h_s)
        g_fd = (float(r_sp["price"]) - 2.0 * v0 + float(r_sm["price"])) / (h_s * h_s)
        v_fd = 0.01 * (float(r_vp["price"]) - float(r_vm["price"])) / (2.0 * h_v)

        d_err = None if br["unit_delta"] is None else abs(float(br["unit_delta"]) - d_fd)
        g_s_err = None if br["unit_gamma"] is None else abs(float(br["unit_gamma"]) - g_fd) * S
        v_err = None if br["unit_vega"] is None else abs(float(br["unit_vega"]) - v_fd)

        pos_pass = True
        if smooth:
            assert d_err is not None and g_s_err is not None and v_err is not None
            if pos.exercise == "european":
                maxima["euro_max_delta_err"] = max(maxima["euro_max_delta_err"], d_err)
                maxima["euro_max_gamma_S_err"] = max(maxima["euro_max_gamma_S_err"], g_s_err)
                maxima["euro_max_vega_over_S_err"] = max(maxima["euro_max_vega_over_S_err"], v_err / S)
                pos_pass = (
                    d_err <= INV4_EURO_DELTA_TOL
                    and g_s_err <= INV4_EURO_GAMMA_S_TOL
                    and v_err <= INV4_EURO_VEGA_S_TOL * S
                )
            else:
                g_tol = max(INV4_AMER_GAMMA_REL_TOL * abs(float(br["unit_gamma"]) * S), INV4_AMER_GAMMA_ABS_TOL)
                maxima["amer_max_delta_err"] = max(maxima["amer_max_delta_err"], d_err)
                maxima["amer_max_gamma_S_err"] = max(maxima["amer_max_gamma_S_err"], g_s_err)
                maxima["amer_max_vega_over_S_err"] = max(maxima["amer_max_vega_over_S_err"], v_err / S)
                pos_pass = (
                    d_err <= INV4_AMER_DELTA_TOL
                    and g_s_err <= g_tol
                    and v_err <= INV4_AMER_VEGA_S_TOL * S
                )
            if not pos_pass:
                passed = False
        per_pos.append({
            "id": pos.id, "exercise": pos.exercise, "in_smooth_region": smooth, "gating": smooth,
            "passed": bool(pos_pass),
            "delta_abs_err": d_err, "gamma_S_abs_err": g_s_err, "vega_abs_err": v_err,
            "vega_over_S_err": None if v_err is None else float(v_err / S),
        })

    return {
        "passed": bool(passed),
        "n_smooth_positions": sum(1 for x in per_pos if x["in_smooth_region"]),
        "n_nonsmooth_positions": sum(1 for x in per_pos if not x["in_smooth_region"]),
        "maxima": maxima,
        "positions": per_pos,
    }


def _check_inv5_sum_of_legs(
    book: BookSpec,
    scen_pos_rows: Dict[Tuple[int, int], List[Dict[str, Any]]],
    bridge: BridgeLike,
    smile_slices: Optional[Mapping[str, Any]] = None,
    surfaces: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """INV-5: book scenario value equals sum of independently priced legs (separate engine call per leg)."""
    _verify_book_smile_bindings(book, smile_slices=smile_slices)
    _verify_book_surface_bindings(book, surfaces=surfaces)
    grid_pairs: List[Tuple[int, int]] = [(s_pct, v_pts) for s_pct in SPOT_SHOCKS_PCT for v_pts in VOL_SHOCKS_PTS]
    leg_vals: Dict[Tuple[int, Tuple[int, int]], Optional[float]] = {}
    leg_unit_prices: Dict[Tuple[int, Tuple[int, int]], Optional[float]] = {}
    leg_ok_flags: Dict[Tuple[int, Tuple[int, int]], bool] = {}
    stressed_cache: Dict[Tuple[str, str, float, int, str], Tuple[bool, str]] = {}
    cal_cache: Dict[Tuple[str, str], Any] = {}
    for pos_idx, pos in enumerate(book.positions):
        mkt = book.markets[pos.underlying]
        n_u = pos.notional_units
        if pos.instrument == "stock":
            for sp, vp in grid_pairs:
                s_val = _shocked_spot(mkt.spot, sp)
                leg_unit_prices[(pos_idx, (sp, vp))] = float(s_val)
                leg_vals[(pos_idx, (sp, vp))] = float(n_u * s_val)
                leg_ok_flags[(pos_idx, (sp, vp))] = True
            continue
        reqs_leg: List[Dict[str, Any]] = []
        pairs_leg: List[Tuple[int, int]] = []
        for sp, vp in grid_pairs:
            s_val = _shocked_spot(mkt.spot, sp)
            if pos.vol_source.startswith("surface:"):
                v_val, direct_p, _, _, _, p_status, _ = _resolve_shocked_surface_position(
                    pos, mkt, s_val, vp, stressed_cache=stressed_cache, cal_cache=cal_cache
                )
                if s_val <= 0.0 or p_status != "priceable":
                    leg_unit_prices[(pos_idx, (sp, vp))] = None
                    leg_vals[(pos_idx, (sp, vp))] = None
                    leg_ok_flags[(pos_idx, (sp, vp))] = False
                    continue
                if direct_p is not None and v_val is None:
                    leg_unit_prices[(pos_idx, (sp, vp))] = float(direct_p)
                    leg_vals[(pos_idx, (sp, vp))] = float(n_u * direct_p)
                    leg_ok_flags[(pos_idx, (sp, vp))] = True
                    continue
            else:
                v_val, _, _, _, _, p_status = _resolve_shocked_position_vol(pos, mkt, s_val, vp)
            if s_val <= 0.0 or v_val is None or p_status != "priceable" or v_val < 0.0:
                leg_unit_prices[(pos_idx, (sp, vp))] = None
                leg_vals[(pos_idx, (sp, vp))] = None
                leg_ok_flags[(pos_idx, (sp, vp))] = False
                continue
            reqs_leg.append(_make_option_request(pos, s_val, mkt.rate, mkt.dividend, v_val))
            pairs_leg.append((sp, vp))
        if reqs_leg:
            resps = bridge.run(reqs_leg, raise_on_error=False)
            for pair, resp in zip(pairs_leg, resps):
                if resp.get("ok"):
                    raw_p = resp.get("price")
                    p_u = None if raw_p is None else float(raw_p)
                    leg_unit_prices[(pos_idx, pair)] = p_u
                    leg_vals[(pos_idx, pair)] = None if p_u is None else float(n_u * p_u)
                    leg_ok_flags[(pos_idx, pair)] = True
                else:
                    leg_unit_prices[(pos_idx, pair)] = None
                    leg_vals[(pos_idx, pair)] = None
                    leg_ok_flags[(pos_idx, pair)] = False

    # Apply the same post-pricing cohort audit to independently priced surface legs
    if book.bound_surfaces:
        all_unds = set(book.underlyings)
        for sp, vp in grid_pairs:
            if sp == 0 and vp == 0:
                continue
            ind_rows: List[Dict[str, Any]] = []
            for pos_idx, pos in enumerate(book.positions):
                mkt = book.markets[pos.underlying]
                s_val = _shocked_spot(mkt.spot, sp)
                p_u = leg_unit_prices.get((pos_idx, (sp, vp)))
                ind_rows.append({
                    "id": pos.id,
                    "underlying": pos.underlying,
                    "spot_shocked": s_val,
                    "unit_price": p_u,
                    "value_usd": leg_vals.get((pos_idx, (sp, vp))),
                    "ok": bool(leg_ok_flags.get((pos_idx, (sp, vp)), False)),
                    "flags": [],
                })
            _audit_repriced_surface_cohorts(book, ind_rows, tol=1e-7, shocked_underlyings=all_unds)
            for pos_idx, ir in enumerate(ind_rows):
                if not ir["ok"]:
                    leg_vals[(pos_idx, (sp, vp))] = None

    max_abs = 0.0
    max_rel_A = 0.0
    ok = True
    n_checked = 0
    for pair in grid_pairs:
        s_rows = scen_pos_rows[pair]
        if any(r["value_usd"] is None for r in s_rows):
            if not any(leg_vals[(i, pair)] is None for i in range(len(book.positions))):
                ok = False
            continue
        book_val = float(math.fsum(float(r["value_usd"]) for r in s_rows))
        ind_vals = [leg_vals[(i, pair)] for i in range(len(book.positions))]
        if any(v is None for v in ind_vals):
            ok = False
            continue
        ind_sum = float(math.fsum(float(v) for v in ind_vals if v is not None))
        A = float(math.fsum(abs(float(v)) for v in ind_vals if v is not None))
        diff = abs(book_val - ind_sum)
        n_checked += 1
        if not (
            math.isfinite(book_val)
            and math.isfinite(ind_sum)
            and math.isfinite(A)
            and math.isfinite(diff)
            and diff <= INV5_REL_TOL * A
        ):
            ok = False
        else:
            rel = diff / A if A > 0.0 else diff
            max_abs = max(max_abs, diff)
            max_rel_A = max(max_rel_A, rel)

    return {
        "passed": bool(ok),
        "n_scenarios_checked": int(n_checked),
        "max_abs_diff_usd": float(max_abs),
        "max_rel_A": float(max_rel_A),
        "tolerance_rel_A": INV5_REL_TOL,
    }


def _check_inv6_model_binding(
    book: BookSpec,
    scen_pos_rows: Dict[Tuple[int, int], List[Dict[str, Any]]],
    smile_slices: Optional[Mapping[str, Any]] = None,
    surfaces: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """INV-6 (OE-70/OE-80): bound smile/surface integrity & independent shocked-vol/status parity."""
    binding_ok = True
    binding_error = ""
    try:
        _verify_book_smile_bindings(book, smile_slices=smile_slices)
        _verify_book_surface_bindings(book, surfaces=surfaces)
    except InvalidBookError as exc:
        binding_ok = False
        binding_error = str(exc)

    grid_pairs: List[Tuple[int, int]] = [(s_pct, v_pts) for s_pct in SPOT_SHOCKS_PCT for v_pts in VOL_SHOCKS_PTS]
    max_vol_diff = 0.0
    n_vol_mismatches = 0
    n_status_mismatches = 0
    n_base_attr_mismatches = 0
    n_checked = 0

    if binding_ok:
        # Independently verify base curve attributes directly via bound.evaluate_at_k
        for pos in book.positions:
            if pos.instrument == "option" and pos.vol_source.startswith("smile:"):
                mkt = book.markets[pos.underlying]
                bound = pos.bound_smile
                assert bound is not None and pos.strike is not None and pos.expiry is not None
                f_base = mkt.spot * math.exp((mkt.rate - mkt.dividend) * float(pos.expiry))
                k_base_exp = math.log(float(pos.strike) / f_base)
                sig_b, status_b, extrap_b, reason_b = bound.evaluate_at_k(k_base_exp)
                if (
                    sig_b is None
                    or pos.vol is None
                    or abs(float(pos.vol) - sig_b) > 1e-12 * max(abs(sig_b), 1.0)
                    or pos.base_k is None
                    or abs(float(pos.base_k) - k_base_exp) > 1e-12 * max(1.0, abs(k_base_exp))
                    or pos.base_curve_status != status_b
                    or bool(pos.smile_extrapolated) != bool(extrap_b)
                    or pos.base_curve_reason != reason_b
                ):
                    n_base_attr_mismatches += 1

        # Independently evaluate shocked vol & curve status directly via bound.evaluate_at_k / bound_surface
        stressed_cache_i6: Dict[Tuple[str, str, float, int, str], Tuple[bool, str]] = {}
        cal_cache_i6: Dict[Tuple[str, str], Any] = {}
        for sp, vp in grid_pairs:
            s_rows = scen_pos_rows.get((sp, vp), [])
            if len(s_rows) != len(book.positions):
                n_status_mismatches += 1
                continue
            for pos, sr in zip(book.positions, s_rows):
                if pos.instrument != "option":
                    continue
                mkt = book.markets[pos.underlying]
                s_val = _shocked_spot(mkt.spot, sp)
                if pos.vol_source.startswith("surface:"):
                    exp_v, _, _, exp_status, _, _, _ = _resolve_shocked_surface_position(
                        pos, mkt, s_val, vp, stressed_cache=stressed_cache_i6, cal_cache=cal_cache_i6
                    )
                elif not pos.vol_source.startswith("smile:"):
                    assert pos.vol is not None
                    exp_v = _shocked_vol(float(pos.vol), vp)
                    exp_status = "flat"
                else:
                    bound = pos.bound_smile
                    assert bound is not None and pos.strike is not None and pos.expiry is not None
                    s_for_curve = mkt.spot if (pos.smile_stickiness == "sticky_strike" or s_val == mkt.spot) else s_val
                    f_eval = s_for_curve * math.exp((mkt.rate - mkt.dividend) * float(pos.expiry))
                    k_eval = math.log(float(pos.strike) / f_eval)
                    base_sig, exp_status, _, _ = bound.evaluate_at_k(k_eval)
                    exp_v = None if base_sig is None else _shocked_vol(base_sig, vp)

                obs_v = sr.get("vol_shocked")
                obs_status = sr.get("shocked_curve_status")
                n_checked += 1

                if (exp_v is None) != (obs_v is None):
                    n_vol_mismatches += 1
                elif exp_v is not None and obs_v is not None:
                    dv = abs(float(exp_v) - float(obs_v))
                    max_vol_diff = max(max_vol_diff, dv)
                    if dv != 0.0:
                        n_vol_mismatches += 1
                if obs_status != exp_status:
                    # Allow post-pricing cohort invalidation ONLY on shocked surface legs that passed pre-pricing
                    cohort_invalidated = (
                        pos.vol_source.startswith("surface:")
                        and (sp != 0 or vp != 0)
                        and exp_status in ("in_common_support", "outside_bracket_support")
                        and obs_status == "invalid_stressed_surface"
                        and sr.get("ok") is False
                        and sr.get("priceable_status") == "invalid_stressed_surface"
                        and sr.get("unit_price") is None
                        and sr.get("value_usd") is None
                        and sr.get("exact_pnl_usd") is None
                        and "repriced_" in str(sr.get("shocked_reason", ""))
                    )
                    if not cohort_invalidated:
                        n_status_mismatches += 1

    smile_positions = [p for p in book.positions if p.instrument == "option" and p.vol_source.startswith("smile:")]
    bound_digests = {sid: book.bound_smile_slices[sid].sha256 for sid in sorted(book.bound_smile_slices.keys())}
    passed = bool(
        binding_ok
        and n_base_attr_mismatches == 0
        and n_vol_mismatches == 0
        and n_status_mismatches == 0
        and max_vol_diff == 0.0
    )
    return {
        "passed": passed,
        "binding_integrity_ok": bool(binding_ok),
        "binding_error": binding_error,
        "n_smile_positions": len(smile_positions),
        "n_bound_slices": len(bound_digests),
        "bound_slice_digests": bound_digests,
        "n_base_attr_mismatches": int(n_base_attr_mismatches),
        "n_option_scenario_checks": int(n_checked),
        "n_vol_mismatches": int(n_vol_mismatches),
        "n_status_mismatches": int(n_status_mismatches),
        "max_vol_abs_diff": float(max_vol_diff),
        "tolerance": 0.0,
    }


def _check_inv7_surface_cancellation(book: BookSpec, inv1: Dict[str, Any]) -> Dict[str, Any]:
    """INV-7 (OE-80): equal-and-opposite surface holdings cancel to exact [0.0, 0.0] LP interval."""
    from . import oe80_surface as oe80

    per_surface: Dict[str, Any] = {}
    ok = bool(inv1["passed"])
    for sid, bs in sorted(book.bound_surfaces.items()):
        surf_pos = [p for p in book.positions if p.instrument == "option" and p.vol_source == f"surface:{sid}"]
        if not surf_pos or bs.model != "CNCS":
            per_surface[sid] = {"checked": False, "model": bs.model, "passed": True}
            continue
        cal = bs.to_calibrated_surface()
        holdings: List[Dict[str, Any]] = []
        for p in surf_pos:
            holdings.append({
                "id": p.id, "strike": float(p.strike), "T": float(p.expiry),  # type: ignore[arg-type]
                "option_type": str(p.option_type), "quantity": float(p.quantity), "multiplier": float(p.multiplier),
            })
            holdings.append({
                "id": f"{p.id}__offset", "strike": float(p.strike), "T": float(p.expiry),  # type: ignore[arg-type]
                "option_type": str(p.option_type), "quantity": float(-p.quantity), "multiplier": float(p.multiplier),
            })
        res = oe80.book_lp_bounds(cal, holdings)
        s_ok = bool(res.get("ok")) and res.get("book_lo_usd") == 0.0 and res.get("book_hi_usd") == 0.0
        if not s_ok:
            ok = False
        per_surface[sid] = {
            "checked": True,
            "passed": s_ok,
            "book_lo_usd": res.get("book_lo_usd"),
            "book_hi_usd": res.get("book_hi_usd"),
            "naive_width_usd": res.get("naive_width_usd"),
        }
    return {"passed": bool(ok), "surfaces": per_surface}


def _check_inv8_surface_spread_bounds(
    book: BookSpec,
    scen_pos_rows: Optional[Dict[Tuple[int, int], List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """INV-8 (OE-80): static surface grid audit + independent output-price cohort audit across all scenarios."""
    import numpy as np
    from . import oe80_surface as oe80
    from . import oe80_validator as val_mod

    per_surface: Dict[str, Any] = {}
    ok = True
    for sid, bs in sorted(book.bound_surfaces.items()):
        audit = oe80.audit_normalized_call_grid(
            np.array(bs.x_grid, dtype=np.float64),
            np.array(bs.T_grid, dtype=np.float64),
            np.array(bs.c_grid, dtype=np.float64),
            tol=1e-8,
        )
        if not audit["ok"]:
            ok = False
        per_surface[sid] = audit

    repriced_audit: Optional[Dict[str, Any]] = None
    if scen_pos_rows is not None:
        records: List[Dict[str, Any]] = []
        for pair in sorted(scen_pos_rows.keys()):
            s_rows = scen_pos_rows[pair]
            for pos, sr in zip(book.positions, s_rows):
                if (
                    pos.instrument != "option"
                    or not (isinstance(pos.vol_source, str) and pos.vol_source.startswith("surface:"))
                    or pos.bound_surface is None
                ):
                    continue
                mkt = book.markets[pos.underlying]
                records.append({
                    "scenario_key": pair,
                    "id": pos.id,
                    "surface_id": pos.bound_surface.surface_id,
                    "underlying": pos.underlying,
                    "stickiness_rule": pos.smile_stickiness,
                    "option_type": pos.option_type,
                    "strike": pos.strike,
                    "expiry": pos.expiry,
                    "spot_shocked": sr.get("spot_shocked"),
                    "rate": mkt.rate,
                    "dividend": mkt.dividend,
                    "unit_price": sr.get("unit_price"),
                    "ok": bool(sr.get("ok", False)),
                })
        repriced_audit = val_mod.audit_repriced_scenario_outputs(records, tol=1e-7)
        if not repriced_audit["ok"]:
            ok = False

    out_d: Dict[str, Any] = {"passed": bool(ok), "surfaces": per_surface}
    if repriced_audit is not None:
        out_d["repriced_scenario_audit"] = repriced_audit
    return out_d


def _check_inv9_surface_determinism(book: BookSpec) -> Dict[str, Any]:
    """INV-9 (OE-80): oe40.book.v3 serialization round-trip, reordering, and SHA-256 determinism."""
    payload = serialize_book(book)
    reloaded = validate_book(payload)
    rt_ok = (
        payload.get("schema_version") == SURFACE_BOOK_SCHEMA_VERSION
        and reloaded == book
        and {sid: bs.sha256 for sid, bs in reloaded.bound_surfaces.items()}
        == {sid: bs.sha256 for sid, bs in book.bound_surfaces.items()}
    )
    rev_payload = dict(payload)
    rev_payload["positions"] = list(reversed(payload["positions"]))
    reordered = validate_book(rev_payload)
    reorder_ok = (
        {sid: bs.sha256 for sid, bs in reordered.bound_surfaces.items()}
        == {sid: bs.sha256 for sid, bs in book.bound_surfaces.items()}
    )
    return {
        "passed": bool(rt_ok and reorder_ok),
        "schema_version": payload.get("schema_version"),
        "roundtrip_ok": bool(rt_ok),
        "reorder_digest_ok": bool(reorder_ok),
        "bound_surface_digests": {sid: bs.sha256 for sid, bs in sorted(book.bound_surfaces.items())},
    }


def _build_curve_status_summary(
    book: BookSpec,
    base_rows: Sequence[Dict[str, Any]],
    scen_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    base_status_counts: Dict[str, int] = {}
    for br in base_rows:
        st = str(br.get("base_curve_status", "flat"))
        base_status_counts[st] = base_status_counts.get(st, 0) + 1

    joint_rows = [r for r in scen_rows if r["scope"] == "joint_total"]
    shocked_extrap_scens = [r for r in joint_rows if int(r["n_shocked_smile_extrapolated"]) > 0]
    unusable_scens = [r for r in joint_rows if int(r["n_unusable_model_inputs"]) > 0]
    incomplete_scens = [r for r in joint_rows if r["scenario_status"] == "incomplete"]
    shocked_extrap_pos_ids = sorted({
        pid
        for r in shocked_extrap_scens
        for pid in str(r["shocked_smile_extrapolated_ids"]).split(";")
        if pid
    })
    unusable_pos_ids = sorted({
        pid
        for r in unusable_scens
        for pid in str(r["unusable_model_input_ids"]).split(";")
        if pid
    })
    base_extrap_ids = sorted(str(r["id"]) for r in base_rows if "smile_extrapolated" in r["flags"])
    thin_ids = sorted(str(r["id"]) for r in base_rows if "thin_slice" in r["flags"])
    return {
        "schema_version": book.schema_version,
        "valuation_date": book.valuation_date,
        "valuation_date_verified": bool(book.valuation_date_verified),
        "n_bound_slices": len(book.bound_smile_slices),
        "bound_slice_digests": {sid: book.bound_smile_slices[sid].sha256 for sid in sorted(book.bound_smile_slices.keys())},
        "base_curve_status_counts": {k: base_status_counts[k] for k in sorted(base_status_counts.keys())},
        "n_base_smile_extrapolated": len(base_extrap_ids),
        "base_smile_extrapolated_ids": base_extrap_ids,
        "n_thin_slice": len(thin_ids),
        "thin_slice_ids": thin_ids,
        "n_joint_scenarios_shocked_extrapolated": len(shocked_extrap_scens),
        "shocked_extrapolated_position_ids": shocked_extrap_pos_ids,
        "n_joint_scenarios_unusable_model_input": len(unusable_scens),
        "unusable_model_input_position_ids": unusable_pos_ids,
        "n_joint_scenarios_incomplete": len(incomplete_scens),
    }


def _build_scenario_positions_df(
    scen_pos_rows: Dict[Tuple[int, int], List[Dict[str, Any]]],
) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    for sp in SPOT_SHOCKS_PCT:
        for vp in VOL_SHOCKS_PTS:
            for r in scen_pos_rows[(sp, vp)]:
                records.append({
                    "spot_shock_pct": int(sp),
                    "vol_shock_pts": int(vp),
                    "id": r["id"],
                    "underlying": r["underlying"],
                    "instrument": r["instrument"],
                    "slice_id": r.get("slice_id", ""),
                    "stickiness_rule": r.get("stickiness_rule", r.get("smile_stickiness", "")),
                    "spot_base": r["spot_base"],
                    "spot_shocked": r["spot_shocked"],
                    "k_base": r.get("k_base", r.get("base_k")),
                    "k_shocked": r.get("k_shocked"),
                    "k_min": r.get("k_min"),
                    "k_max": r.get("k_max"),
                    "vol_base": r["vol"],
                    "vol_shocked": r["vol_shocked"],
                    "unit_price": r["unit_price"],
                    "value_usd": r["value_usd"],
                    "exact_pnl_usd": r.get("exact_pnl_usd"),
                    "base_curve_status": r.get("base_curve_status", "flat"),
                    "shocked_curve_status": r.get("shocked_curve_status", r.get("base_curve_status", "flat")),
                    "reason": r.get("shocked_reason", r.get("base_curve_reason", "")),
                    "priceable_status": r.get("priceable_status", "priceable"),
                    "flags": ";".join(r["flags"]),
                    "error": r["error"],
                    "ok": bool(r["ok"]),
                })
    cols = [
        "spot_shock_pct", "vol_shock_pts", "id", "underlying", "instrument",
        "slice_id", "stickiness_rule", "spot_base", "spot_shocked",
        "k_base", "k_shocked", "k_min", "k_max", "vol_base", "vol_shocked",
        "unit_price", "value_usd", "exact_pnl_usd",
        "base_curve_status", "shocked_curve_status", "reason", "priceable_status",
        "flags", "error", "ok",
    ]
    return pd.DataFrame(records, columns=cols)


# --------------------------------------------------------------------------------------
# Orchestration & deterministic output writers (§8 & OE-70)
# --------------------------------------------------------------------------------------
@dataclass
class OE40Output:
    book: BookSpec
    positions: pd.DataFrame
    risk_table: pd.DataFrame
    scenarios: pd.DataFrame
    invariants: Dict[str, Any]
    scenario_positions: pd.DataFrame = field(default_factory=pd.DataFrame)


def evaluate_book(
    book: BookSpec,
    bridge: BridgeLike,
    run_invariants: bool = True,
    smile_slices: Optional[Mapping[str, Any]] = None,
    surfaces: Optional[Mapping[str, Any]] = None,
) -> OE40Output:
    """Evaluate base exposures, 35-scenario shock grid, curve diagnostics, and mandatory INV-1..6 (plus INV-7..9 for surfaces)."""
    _verify_book_smile_bindings(book, smile_slices=smile_slices)
    _verify_book_surface_bindings(book, surfaces=surfaces)

    zero_s = {u: 0 for u in book.underlyings}
    base_rows = _evaluate_positions_batch(book, bridge, zero_s, zero_s, smile_slices=smile_slices, surfaces=surfaces)
    rt_rows = build_risk_table(book, base_rows)
    scen_rows, scen_pos_rows = run_scenarios(book, base_rows, bridge, smile_slices=smile_slices, surfaces=surfaces)

    curve_summary = _build_curve_status_summary(book, base_rows, scen_rows)
    invariants: Dict[str, Any] = {
        "spec": SPEC_REF,
        "oe70_spec": OE70_SPEC_REF,
        "schema_version": book.schema_version,
        "valuation_label": book.valuation_label,
        "valuation_date": book.valuation_date,
        "valuation_date_verified": bool(book.valuation_date_verified),
        "currency": book.currency,
        "curve_status_summary": curve_summary,
    }
    if run_invariants:
        inv1 = _check_inv1_offsetting(book, bridge, smile_slices=smile_slices, surfaces=surfaces)
        inv2 = _check_inv2_doubling(book, base_rows, rt_rows, scen_rows, bridge, smile_slices=smile_slices, surfaces=surfaces)
        inv3 = _check_inv3_zero_shock(base_rows, scen_rows, scen_pos_rows)
        inv4 = _check_inv4_fd_greeks(book, base_rows, bridge)
        inv5 = _check_inv5_sum_of_legs(book, scen_pos_rows, bridge, smile_slices=smile_slices, surfaces=surfaces)
        inv6 = _check_inv6_model_binding(book, scen_pos_rows, smile_slices=smile_slices, surfaces=surfaces)
        all_ok = bool(
            inv1["passed"] and inv2["passed"] and inv3["passed"]
            and inv4["passed"] and inv5["passed"] and inv6["passed"]
        )
        invariants.update({
            "INV-1": inv1,
            "INV-2": inv2,
            "INV-3": inv3,
            "INV-4": inv4,
            "INV-5": inv5,
            "INV-6": inv6,
        })
        if book.bound_surfaces:
            inv7 = _check_inv7_surface_cancellation(book, inv1)
            inv8 = _check_inv8_surface_spread_bounds(book, scen_pos_rows=scen_pos_rows)
            inv9 = _check_inv9_surface_determinism(book)
            all_ok = bool(all_ok and inv7["passed"] and inv8["passed"] and inv9["passed"])
            invariants.update({"INV-7": inv7, "INV-8": inv8, "INV-9": inv9})
        invariants["all_passed"] = all_ok
    else:
        invariants["all_passed"] = None

    pos_records = [{**r, "flags": ";".join(r["flags"])} for r in base_rows]
    pos_cols = [
        "id", "underlying", "instrument", "option_type", "exercise", "strike", "expiry", "expiry_date",
        "vol", "steps", "vol_source", "smile_stickiness", "smile_extrapolated",
        "slice_id", "slice_sha256", "base_k", "k_min", "k_max", "base_curve_status", "base_curve_reason",
        "priceable_status",
        "quantity", "multiplier", "notional_units", "spot_base", "rate", "dividend",
        "unit_price", "unit_delta", "unit_gamma", "unit_vega",
        "value_usd", "delta_shares", "delta_usd", "gamma_shares_per_usd", "gamma_pnl_1pct_usd", "vega_usd_per_volpt",
        "flags", "error",
    ]
    pos_df = pd.DataFrame(pos_records)[pos_cols]
    rt_df = pd.DataFrame(rt_rows)
    scen_df = pd.DataFrame(scen_rows)
    scen_pos_df = _build_scenario_positions_df(scen_pos_rows)
    return OE40Output(
        book=book,
        positions=pos_df,
        risk_table=rt_df,
        scenarios=scen_df,
        invariants=invariants,
        scenario_positions=scen_pos_df,
    )


def _fmt_num(v: Any, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or not math.isfinite(v))):
        return "null"
    return f"{float(v):,.{nd}f}"


def render_risk_table_markdown(out: OE40Output) -> str:
    val_date_note = (
        f"verified `{out.book.valuation_date}`"
        if out.book.valuation_date_verified
        else "unverified (label-only)"
    )
    lines = [
        f"# OE-40 Portfolio Risk Table — `{out.book.valuation_label}` ({out.book.currency})",
        "",
        f"- **Valuation date:** {val_date_note} | **Schema:** `{out.book.schema_version}`",
        "",
        "| Scope | Underlying | Positions | Value (USD) | Delta (shares) | Delta (USD) | Gamma (shares/$) | Gamma 1% P&L (USD) | Vega (USD/vol pt) | Incomplete | Cross-USD | Flags | Notes |",
        "| :- | :- | -: | -: | -: | -: | -: | -: | -: | -: | :- | :- | :- |",
    ]
    records = out.risk_table.to_dict(orient="records")
    for r in records:
        notes = "; ".join(x for x in (r.get("vega_note"), r.get("share_note")) if x)
        lines.append(
            f"| {r['scope']} | {r['underlying']} | {int(r['n_positions'])} "
            f"| {_fmt_num(r['value_usd'], 2)} | {_fmt_num(r['delta_shares'], 4)} "
            f"| {_fmt_num(r['delta_usd'], 2)} | {_fmt_num(r['gamma_shares_per_usd'], 4)} "
            f"| {_fmt_num(r['gamma_pnl_1pct_usd'], 2)} | {_fmt_num(r['vega_usd_per_volpt'], 2)} "
            f"| {int(r['incomplete_components'])} | {str(bool(r['cross_underlying_usd_total'])).lower()} "
            f"| {r['flags'] or '-'} | {notes or '-'} |"
        )

    cross_rows = [r for r in records if r.get("scope") == "CROSS_UNDERLYING_USD"]
    if cross_rows:
        cr = cross_rows[0]
        n_unrel = int(cr.get("n_unreliable_marks", 0))
        n_extrap = int(cr.get("n_smile_extrapolated", 0))
        n_thin = int(cr.get("n_thin_slice", 0))
        if n_unrel > 0 or n_extrap > 0 or n_thin > 0:
            lines.extend([
                "",
                "## Mark & Curve Reliability Warnings",
                "",
                f"> **WARNING:** {n_unrel} position mark(s) carry reliability flags (`{cr.get('unreliable_mark_ids') or '-'}`).",
                "",
                f"- **Smile-extrapolated base marks:** `{n_extrap}` (`{cr.get('smile_extrapolated_ids') or '-'}`)",
                f"- **Thin-slice fallback marks:** `{n_thin}` (`{cr.get('thin_slice_ids') or '-'}`)",
                f"- **Valuation date verified:** `{str(out.book.valuation_date_verified).lower()}`",
            ])

    lines.append("")
    return "\n".join(lines)


def write_outputs(
    out: OE40Output,
    out_dir: Path | str,
    include_scenario_positions: bool = False,
) -> Dict[str, Path]:
    """Write ``oe40_positions.csv``, ``oe40_risk_table.csv/.md``, ``oe40_scenarios.csv``, ``oe40_invariants.json``.

    When ``include_scenario_positions=True``, also writes ``oe40_scenario_positions.csv``.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    csv_targets: List[Tuple[str, pd.DataFrame]] = [
        ("oe40_positions.csv", out.positions),
        ("oe40_risk_table.csv", out.risk_table),
        ("oe40_scenarios.csv", out.scenarios),
    ]
    if include_scenario_positions:
        csv_targets.append(("oe40_scenario_positions.csv", out.scenario_positions))

    for fname, df in csv_targets:
        p = out_p / fname
        p.write_text(df.to_csv(index=False, lineterminator="\n"), encoding="utf-8", newline="\n")
        written[fname] = p

    p_md = out_p / "oe40_risk_table.md"
    p_md.write_text(render_risk_table_markdown(out), encoding="utf-8", newline="\n")
    written["oe40_risk_table.md"] = p_md

    p_js = out_p / "oe40_invariants.json"
    p_js.write_text(json.dumps(out.invariants, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    written["oe40_invariants.json"] = p_js
    return written


# --------------------------------------------------------------------------------------
# CLI entry point (§8 & OE-70)
# --------------------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OE-40 / OE-70 Offline Portfolio Risk and Scenario Engine")
    p.add_argument("--book", type=str, required=True, help="Path to portfolio book JSON file")
    p.add_argument("--out", type=str, required=True, help="Output directory for OE-40 risk/scenario/invariant files")
    p.add_argument("--pricer-bin", type=str, default=None, help="Path to compiled bsm_pricer_cli executable")
    p.add_argument("--bridge", choices=("batch", "persistent"), default="batch", help="Pricer bridge mode")
    p.add_argument("--smile-slices", type=str, default=None, help="Optional OE-31 slice registry JSON enabling vol_source='smile:<slice_id>'")
    p.add_argument("--surfaces", type=str, default=None, help="Optional OE-80 calibrated surface JSON enabling vol_source='surface:<surface_id>'")
    p.add_argument("--write-scenario-positions", action="store_true", help="Also write oe40_scenario_positions.csv per-position scenario curve diagnostics")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    smile_slices = load_smile_slices(args.smile_slices) if args.smile_slices else None
    surfaces = load_surfaces(args.surfaces) if args.surfaces else None
    book = load_book(args.book, smile_slices=smile_slices, surfaces=surfaces)
    if args.bridge == "persistent":
        with PersistentPricerBridge(args.pricer_bin) as bridge:
            out = evaluate_book(book, bridge, run_invariants=True, smile_slices=smile_slices, surfaces=surfaces)
    else:
        bridge_b = BatchPricerBridge(args.pricer_bin)
        out = evaluate_book(book, bridge_b, run_invariants=True, smile_slices=smile_slices, surfaces=surfaces)
    write_outputs(out, args.out, include_scenario_positions=bool(args.write_scenario_positions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
