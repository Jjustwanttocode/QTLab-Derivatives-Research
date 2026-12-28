"""OE-40: Offline Portfolio Risk and Scenario Engine.

Implements the frozen specification in ``docs/oe40_spec.md`` using the compiled C++17
``bsm_pricer_cli --batch-stdin`` binary unchanged through the public OE-11 bridges
(:class:`qtlab_research.pricer_bridge.BatchPricerBridge` and
:class:`qtlab_research.pricer_bridge.PersistentPricerBridge`).

Key contracts:
  * Strict JSON book schema validation (unknown keys rejected, missing markets rejected,
    option contracts must be true integers, American-only ``steps in [2, 20000]``,
    optional ``vol_source`` defaults to ``"flat"`` and rejects ``"smile:<slice_id>"`` until OE-31).
  * Strict underlying separation: share-denominated exposures (``delta_shares``,
    ``gamma_shares_per_usd``) are summed ONLY within a single underlying; attempting to sum
    share exposures across distinct underlyings raises :class:`ValueError`. Cross-underlying
    totals are strictly USD-tagged (``cross_underlying_usd_total = True``) with explicit vega note.
  * Null propagation: null engine Greeks stay ``None`` (never coerced to 0), totals with any
    null component become ``None`` with ``incomplete_components``, and engine pricing failures
    are flagged ``pricing_failure`` (never dropped).
  * 35-scenario instantaneous shock grid: spot ``x (1 + s)`` for ``s in {-10,-5,-1,0,1,5,10}%``
    x additive parallel vol ``{-5,-1,0,1,5}`` vol pts, applied jointly to all underlyings AND
    per underlying in isolation, with exact repricing vs. 1st- and 2nd-order Taylor residuals.
  * Mandatory structural invariants ``INV-1..INV-5`` checked with frozen tolerances.
"""

from __future__ import annotations

import argparse
import json
import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from .pricer_bridge import (
    BatchPricerBridge,
    PersistentPricerBridge,
    PricerError,
    american_price_request,
    european_price_request,
)

# --------------------------------------------------------------------------------------
# Frozen specification constants (docs/oe40_spec.md)
# --------------------------------------------------------------------------------------
SPEC_REF = "docs/oe40_spec.md"
SPOT_SHOCKS_PCT: Tuple[int, ...] = (-10, -5, -1, 0, 1, 5, 10)
VOL_SHOCKS_PTS: Tuple[int, ...] = (-5, -1, 0, 1, 5)
K_MIN_STEPS = 2
K_MAX_STEPS = 20000
K_DEFAULT_STEPS = 500
DEFAULT_OPTION_MULTIPLIER = 100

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

_BOOK_KEYS = {"valuation_label", "currency", "markets", "positions"}
_MARKET_KEYS = {"spot", "rate", "dividend"}
_OPTION_KEYS = {
    "id", "underlying", "instrument", "type", "exercise", "strike", "expiry", "vol",
    "steps", "quantity", "multiplier", "vol_source", "smile_stickiness",
}
_OPTION_REQUIRED = {"id", "underlying", "instrument", "type", "exercise", "strike", "expiry", "quantity"}
_SMILE_STICKINESS_VALUES = ("sticky_strike", "sticky_moneyness")
_STOCK_KEYS = {"id", "underlying", "instrument", "quantity", "multiplier"}
_STOCK_REQUIRED = {"id", "underlying", "instrument", "quantity"}

BridgeLike = Union[BatchPricerBridge, PersistentPricerBridge]


class InvalidBookError(ValueError):
    """Strict book schema validation error (``INVALID_BOOK``)."""


class SmileHookDisabledError(InvalidBookError):
    """Raised when ``vol_source='smile:<slice_id>'`` is requested before OE-31 is accepted."""


# --------------------------------------------------------------------------------------
# Schema dataclasses & strict validation (§2 & §7)
# --------------------------------------------------------------------------------------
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

    @property
    def notional_units(self) -> Union[int, float]:
        """Signed share/contract equivalent ``n_i = q_i * M_i`` (exact int for options)."""
        return self.quantity * self.multiplier


@dataclass(frozen=True)
class BookSpec:
    valuation_label: str
    currency: str
    markets: Dict[str, MarketSpec]
    positions: Tuple[PositionSpec, ...]

    @property
    def underlyings(self) -> List[str]:
        return sorted(self.markets.keys())


def _is_true_int(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, numbers.Integral)


def _is_finite_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _reject_json_constant(name: str) -> Any:
    raise InvalidBookError(f"INVALID_BOOK: non-standard JSON constant {name!r} is not allowed")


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


def _resolve_smile_vol(
    slice_entry: Dict[str, Any],
    strike: float,
    spot: float,
    rate: float,
    dividend: float,
    expiry: float,
) -> Tuple[float, bool]:
    """Evaluate ``sigma(K)`` from an OE-31 slice entry and return ``(sigma, smile_extrapolated)``."""
    from . import oe31_smile as oe31
    F = spot * math.exp((rate - dividend) * expiry)
    k = math.log(strike / F)
    sig = oe31.eval_slice_sigma(slice_entry, k)
    feas = str(slice_entry.get("feasibility", "feasible"))
    k_min = slice_entry.get("k_min")
    k_max = slice_entry.get("k_max")
    extrap = (feas == "thin") or (k_min is not None and k < float(k_min)) or (k_max is not None and k > float(k_max))
    return float(sig), bool(extrap)


def validate_book(raw: Any, smile_slices: Optional[Dict[str, Dict[str, Any]]] = None) -> BookSpec:
    """Validate raw book dict strictly per ``docs/oe40_spec.md`` §2 & §7 (unknown keys rejected)."""
    if not isinstance(raw, dict):
        raise InvalidBookError(f"INVALID_BOOK: book root must be a JSON object, got {type(raw).__name__}")
    unknown_top = sorted(set(raw.keys()) - _BOOK_KEYS)
    if unknown_top:
        raise InvalidBookError(f"INVALID_BOOK: unknown top-level key(s): {unknown_top}")
    missing_top = sorted(_BOOK_KEYS - set(raw.keys()))
    if missing_top:
        raise InvalidBookError(f"INVALID_BOOK: missing required top-level key(s): {missing_top}")

    label = raw["valuation_label"]
    currency = raw["currency"]
    if not isinstance(label, str) or not label.strip():
        raise InvalidBookError("INVALID_BOOK: valuation_label must be a non-empty string")
    if not isinstance(currency, str) or not currency.strip():
        raise InvalidBookError("INVALID_BOOK: currency must be a non-empty string")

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

        # §7 smile-mark hook (enabled ONLY when smile_slices registry is explicitly supplied)
        vol_source = p.get("vol_source", "flat")
        if not isinstance(vol_source, str):
            raise InvalidBookError(f"INVALID_BOOK: {where}.vol_source must be a string, got {vol_source!r}")
        stickiness = p.get("smile_stickiness", "sticky_strike")
        if stickiness not in _SMILE_STICKINESS_VALUES:
            raise InvalidBookError(
                f"INVALID_BOOK: {where}.smile_stickiness must be one of {_SMILE_STICKINESS_VALUES}, got {stickiness!r}"
            )

        smile_extrap = False
        if vol_source == "flat":
            if "vol" not in p:
                raise InvalidBookError(f"INVALID_BOOK: missing required key(s) in {where} (option): ['vol']")
            if not _is_finite_number(p["vol"]):
                raise InvalidBookError(f"INVALID_BOOK: {where}.vol must be a finite number, got {p['vol']!r}")
            vol = float(p["vol"])
            if vol < 0.0:
                raise InvalidBookError(f"INVALID_BOOK: {where}.vol must be >= 0, got {vol!r}")
        elif vol_source.startswith("smile:") and len(vol_source) > len("smile:"):
            if smile_slices is None:
                raise SmileHookDisabledError(
                    f"INVALID_BOOK: {where}.vol_source={vol_source!r} is disabled until OE-31 smile slices are "
                    "explicitly provided via --smile-slices / smile_slices=... (docs/oe40_spec.md §7)"
                )
            slice_id = vol_source[len("smile:"):]
            if slice_id not in smile_slices:
                raise InvalidBookError(f"INVALID_BOOK: {where}.vol_source slice_id {slice_id!r} not found in smile_slices")
            mkt_u = markets[und]
            vol, smile_extrap = _resolve_smile_vol(
                smile_slices[slice_id], strike, mkt_u.spot, mkt_u.rate, mkt_u.dividend, expiry
            )
        else:
            raise InvalidBookError(
                f"INVALID_BOOK: {where}.vol_source must be 'flat' or 'smile:<slice_id>', got {vol_source!r}"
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
        ))

    return BookSpec(
        valuation_label=label,
        currency=currency,
        markets=markets,
        positions=tuple(positions),
    )


def load_book(path: Path | str, smile_slices: Optional[Dict[str, Dict[str, Any]]] = None) -> BookSpec:
    text = Path(path).read_text(encoding="utf-8")
    try:
        raw = json.loads(text, parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise InvalidBookError(f"INVALID_BOOK: malformed JSON ({exc})") from None
    return validate_book(raw, smile_slices=smile_slices)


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
# Pricing helpers & single-state evaluation (§3 & §4)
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


def _evaluate_positions_batch(
    book: BookSpec,
    bridge: BridgeLike,
    spot_shocks_by_underlying: Dict[str, int],
    vol_shocks_by_underlying: Dict[str, int],
    explicit_spot_override: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate every position in ``book`` at the requested shocked state in ONE bridge call."""
    reqs: List[Dict[str, Any]] = []
    req_pos_indices: List[int] = []
    pre_rows: List[Dict[str, Any]] = []

    for idx, pos in enumerate(book.positions):
        mkt = book.markets[pos.underlying]
        s_pct = int(spot_shocks_by_underlying.get(pos.underlying, 0))
        v_pts = int(vol_shocks_by_underlying.get(pos.underlying, 0))
        s_val = float(explicit_spot_override[pos.underlying]) if (explicit_spot_override and pos.underlying in explicit_spot_override) else _shocked_spot(mkt.spot, s_pct)
        n_units = pos.notional_units
        flags: List[str] = []

        if not math.isfinite(s_val) or s_val <= 0.0:
            flags.append("invalid_spot")
            pre_rows.append({
                "id": pos.id, "underlying": pos.underlying, "instrument": pos.instrument,
                "option_type": pos.option_type, "exercise": pos.exercise, "strike": pos.strike,
                "expiry": pos.expiry, "vol": pos.vol, "vol_shocked": None, "steps": pos.steps,
                "quantity": pos.quantity, "multiplier": pos.multiplier, "notional_units": n_units,
                "spot_base": mkt.spot, "spot_shocked": s_val, "rate": mkt.rate, "dividend": mkt.dividend,
                "unit_price": None, "unit_delta": None, "unit_gamma": None, "unit_vega": None,
                "value_usd": None, "delta_shares": None, "delta_usd": None,
                "gamma_shares_per_usd": None, "gamma_pnl_1pct_usd": None, "vega_usd_per_volpt": None,
                "flags": flags, "error": "invalid_spot", "ok": False,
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
                "unit_price": s_val, "unit_delta": 1.0, "unit_gamma": 0.0, "unit_vega": 0.0,
                "value_usd": val_usd, "delta_shares": d_sh, "delta_usd": val_usd,
                "gamma_shares_per_usd": 0.0, "gamma_pnl_1pct_usd": 0.0, "vega_usd_per_volpt": 0.0,
                "flags": flags, "error": "", "ok": True,
            })
            continue

        assert pos.vol is not None and pos.expiry is not None
        v_val = _shocked_vol(pos.vol, v_pts)
        if pos.expiry == 0.0:
            flags.append("expired_position")
        if v_val < 0.0:
            flags.append("invalid_vol_shock")
            pre_rows.append({
                "id": pos.id, "underlying": pos.underlying, "instrument": "option",
                "option_type": pos.option_type, "exercise": pos.exercise, "strike": pos.strike,
                "expiry": pos.expiry, "vol": pos.vol, "vol_shocked": v_val, "steps": pos.steps,
                "quantity": pos.quantity, "multiplier": pos.multiplier, "notional_units": n_units,
                "spot_base": mkt.spot, "spot_shocked": s_val, "rate": mkt.rate, "dividend": mkt.dividend,
                "unit_price": None, "unit_delta": None, "unit_gamma": None, "unit_vega": None,
                "value_usd": None, "delta_shares": None, "delta_usd": None,
                "gamma_shares_per_usd": None, "gamma_pnl_1pct_usd": None, "vega_usd_per_volpt": None,
                "flags": flags, "error": f"invalid_vol_shock: vol_prime={v_val!r} < 0", "ok": False,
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
            "flags": flags, "error": "", "ok": True,
        })

    if reqs:
        resps = bridge.run(reqs, raise_on_error=False)
        for pos_idx, resp in zip(req_pos_indices, resps):
            row = pre_rows[pos_idx]
            n_units = row["notional_units"]
            s_val = float(row["spot_shocked"])
            if not resp.get("ok"):
                row["flags"].append("pricing_failure")
                row["error"] = f"{resp.get('error_code', 'ERROR')}: {resp.get('error', '')}"
                row["ok"] = False
                for k in (
                    "unit_price", "unit_delta", "unit_gamma", "unit_vega",
                    "value_usd", "delta_shares", "delta_usd",
                    "gamma_shares_per_usd", "gamma_pnl_1pct_usd", "vega_usd_per_volpt",
                ):
                    row[k] = None
                continue
            p_u = float(resp["price"])
            d_u = None if resp["delta"] is None else float(resp["delta"])
            g_u = None if resp["gamma"] is None else float(resp["gamma"])
            v_u = None if resp["vega"] is None else float(resp["vega"])
            if d_u is None or g_u is None or v_u is None:
                row["flags"].append("undefined_greek")
            row["unit_price"] = p_u
            row["unit_delta"] = d_u
            row["unit_gamma"] = g_u
            row["unit_vega"] = v_u
            row["value_usd"] = float(n_units * p_u)
            row["delta_shares"] = None if d_u is None else float(n_units * d_u)
            row["delta_usd"] = None if d_u is None else float(n_units * d_u * s_val)
            row["gamma_shares_per_usd"] = None if g_u is None else float(n_units * g_u)
            row["gamma_pnl_1pct_usd"] = None if g_u is None else float(0.5 * n_units * g_u * ((0.01 * s_val) ** 2))
            row["vega_usd_per_volpt"] = None if v_u is None else float(n_units * v_u)

    return pre_rows


# --------------------------------------------------------------------------------------
# Base risk table & full 35-scenario shock engine (§3, §4, §5)
# --------------------------------------------------------------------------------------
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
    """Aggregate exact P&L, Taylor 1st/2nd order P&L, residuals (USD & rel), flags, and exclusions."""
    exact_all: List[Optional[float]] = []
    exact_elig: List[Optional[float]] = []
    t1_elig: List[float] = []
    t2_elig: List[float] = []
    elig_notional_terms: List[float] = []
    taylor_excluded: List[str] = []
    flags: set[str] = set()
    invalid_reasons: List[str] = []

    for br, sr in zip(base_rows, shocked_rows):
        for f in sr["flags"]:
            flags.add(f)
        if not sr["ok"] and sr["error"]:
            invalid_reasons.append(f"{sr['id']}:{sr['error']}")
        if br["value_usd"] is None or sr["value_usd"] is None:
            ex_pnl: Optional[float] = None
        else:
            ex_pnl = 0.0 if (sr["spot_shocked"] == br["spot_base"] and sr["vol_shocked"] == br["vol"] and sr["value_usd"] == br["value_usd"]) else float(sr["value_usd"] - br["value_usd"])
        exact_all.append(ex_pnl)

        t1, t2 = _taylor_pnl_position(br, float(sr["spot_shocked"]), sr["vol_shocked"])
        if t1 is None or t2 is None:
            taylor_excluded.append(str(br["id"]))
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
        "n_taylor_excluded": len(taylor_excluded),
        "taylor_excluded_ids": ";".join(taylor_excluded),
        "flags": ";".join(sorted(flags)),
        "invalid_reasons": ";".join(invalid_reasons),
    }


def _shocked_position_vol(
    pos: PositionSpec,
    mkt: MarketSpec,
    s_val: float,
    vol_pts: int,
    smile_slices: Optional[Dict[str, Dict[str, Any]]] = None,
) -> float:
    """Compute shocked vol for ``pos`` respecting sticky-strike (default) vs sticky-moneyness (§7)."""
    assert pos.vol is not None
    base_v = pos.vol
    if (
        pos.vol_source.startswith("smile:")
        and pos.smile_stickiness == "sticky_moneyness"
        and smile_slices is not None
        and s_val != mkt.spot
        and s_val > 0.0
        and pos.strike is not None
        and pos.expiry is not None
    ):
        slice_id = pos.vol_source[len("smile:"):]
        base_v, _ = _resolve_smile_vol(smile_slices[slice_id], pos.strike, s_val, mkt.rate, mkt.dividend, pos.expiry)
    return _shocked_vol(base_v, vol_pts)


def run_scenarios(
    book: BookSpec,
    base_rows: Sequence[Dict[str, Any]],
    bridge: BridgeLike,
    smile_slices: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[int, int], List[Dict[str, Any]]]]:
    """Run all 35 joint scenarios in ONE batched call and derive joint + per-underlying + isolated decompositions.

    Because every position's price depends solely on its own underlying's ``(S', sigma')``, pricing each
    position at all 35 ``(s_pct, v_pts)`` pairs in one deterministic batch yields exact repricing for:
      (i)  ``joint_total`` (all underlyings shocked simultaneously, ``cross_underlying_usd_total = True``);
      (ii) ``joint_underlying`` (per-underlying slice of the joint shock);
      (iii) ``isolated_total`` (only ``shocked_underlying = u`` shocked; all other underlyings held at base ``(0, 0)``).
    """
    # Build one deterministic batch for all 35 scenarios x option positions
    grid_pairs: List[Tuple[int, int]] = [(s_pct, v_pts) for s_pct in SPOT_SHOCKS_PCT for v_pts in VOL_SHOCKS_PTS]
    reqs: List[Dict[str, Any]] = []
    req_map: List[Tuple[Tuple[int, int], int]] = []
    scenario_pos_rows: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

    for sp, vp in grid_pairs:
        if sp == 0 and vp == 0:
            # Base state already computed with identical inputs (INV-3 exact 0.0)
            scenario_pos_rows[(0, 0)] = [dict(r, flags=list(r["flags"])) for r in base_rows]
            continue
        rows_sc: List[Dict[str, Any]] = []
        for idx, pos in enumerate(book.positions):
            mkt = book.markets[pos.underlying]
            s_val = _shocked_spot(mkt.spot, sp)
            n_u = pos.notional_units
            flags: List[str] = []
            if not math.isfinite(s_val) or s_val <= 0.0:
                flags.append("invalid_spot")
                rows_sc.append({
                    "id": pos.id, "underlying": pos.underlying, "instrument": pos.instrument,
                    "notional_units": n_u, "spot_base": mkt.spot, "spot_shocked": s_val,
                    "vol": pos.vol, "vol_shocked": None,
                    "unit_price": None, "value_usd": None, "flags": flags, "error": "invalid_spot", "ok": False,
                })
                continue
            if pos.instrument == "stock":
                rows_sc.append({
                    "id": pos.id, "underlying": pos.underlying, "instrument": "stock",
                    "notional_units": n_u, "spot_base": mkt.spot, "spot_shocked": s_val,
                    "vol": None, "vol_shocked": None,
                    "unit_price": s_val, "value_usd": float(n_u * s_val), "flags": flags, "error": "", "ok": True,
                })
                continue
            assert pos.vol is not None and pos.expiry is not None
            v_val = _shocked_position_vol(pos, mkt, s_val, vp, smile_slices=smile_slices)
            if pos.expiry == 0.0:
                flags.append("expired_position")
            if v_val < 0.0:
                flags.append("invalid_vol_shock")
                rows_sc.append({
                    "id": pos.id, "underlying": pos.underlying, "instrument": "option",
                    "notional_units": n_u, "spot_base": mkt.spot, "spot_shocked": s_val,
                    "vol": pos.vol, "vol_shocked": v_val,
                    "unit_price": None, "value_usd": None, "flags": flags,
                    "error": f"invalid_vol_shock: vol_prime={v_val!r} < 0", "ok": False,
                })
                continue
            if v_val == 0.0:
                flags.append("zero_vol_boundary")
            reqs.append(_make_option_request(pos, s_val, mkt.rate, mkt.dividend, v_val))
            req_map.append(((sp, vp), idx))
            rows_sc.append({
                "id": pos.id, "underlying": pos.underlying, "instrument": "option",
                "notional_units": n_u, "spot_base": mkt.spot, "spot_shocked": s_val,
                "vol": pos.vol, "vol_shocked": v_val,
                "unit_price": None, "value_usd": None, "flags": flags, "error": "", "ok": True,
            })
        scenario_pos_rows[(sp, vp)] = rows_sc

    if reqs:
        resps = bridge.run(reqs, raise_on_error=False)
        for (pair, pos_idx), resp in zip(req_map, resps):
            row = scenario_pos_rows[pair][pos_idx]
            if not resp.get("ok"):
                row["flags"].append("pricing_failure")
                row["error"] = f"{resp.get('error_code', 'ERROR')}: {resp.get('error', '')}"
                row["ok"] = False
                row["unit_price"] = None
                row["value_usd"] = None
            else:
                p_u = float(resp["price"])
                if resp["delta"] is None or resp["gamma"] is None or resp["vega"] is None:
                    row["flags"].append("undefined_greek")
                row["unit_price"] = p_u
                row["value_usd"] = float(row["notional_units"] * p_u)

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
# Mandatory Invariants INV-1 .. INV-5 (§6)
# --------------------------------------------------------------------------------------
def _check_inv1_offsetting(
    book: BookSpec,
    bridge: BridgeLike,
    smile_slices: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """INV-1: book + (-book) nets to 0 (|x| <= 1e-12 * A; each pair (q, -q) exactly 0.0)."""
    offset_positions: List[PositionSpec] = []
    for p in book.positions:
        offset_positions.append(p)
        offset_positions.append(PositionSpec(
            id=f"{p.id}__offset",
            underlying=p.underlying,
            instrument=p.instrument,
            quantity=-p.quantity,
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
        ))
    off_book = BookSpec(book.valuation_label, book.currency, book.markets, tuple(offset_positions))
    zero_s = {u: 0 for u in book.underlyings}
    base_off = _evaluate_positions_batch(off_book, bridge, zero_s, zero_s)
    scen_off, scen_pos_off = run_scenarios(off_book, base_off, bridge, smile_slices=smile_slices)

    max_pair_abs = 0.0
    max_total_rel = 0.0
    pair_ok = True
    total_ok = True

    # Check every (q, -q) pair on base exposures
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

    # Check every (q, -q) pair on all 35 scenarios
    for pair, s_rows in scen_pos_off.items():
        for i in range(0, len(s_rows), 2):
            v1, v2 = s_rows[i]["value_usd"], s_rows[i + 1]["value_usd"]
            if (v1 is None) != (v2 is None):
                pair_ok = False
            elif v1 is not None:
                s = abs(v1 + v2)
                max_pair_abs = max(max_pair_abs, s)
                if s != 0.0:
                    pair_ok = False

    # Check aggregate totals on base risk table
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

    # Check aggregate totals on all scenarios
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
        A = float(math.fsum(abs(float(s["value_usd"]) - float(b["value_usd"])) for b, s in zip(b_sub, s_sub)
                            if b["value_usd"] is not None and s["value_usd"] is not None))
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
    smile_slices: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """INV-2: doubling quantities doubles every exposure and scenario P&L bitwise."""
    pos_2x = tuple(
        PositionSpec(
            id=p.id, underlying=p.underlying, instrument=p.instrument,
            quantity=2 * p.quantity, multiplier=p.multiplier,
            option_type=p.option_type, exercise=p.exercise, strike=p.strike,
            expiry=p.expiry, vol=p.vol, steps=p.steps, vol_source=p.vol_source,
            smile_stickiness=p.smile_stickiness, smile_extrapolated=p.smile_extrapolated,
        )
        for p in book.positions
    )
    book_2x = BookSpec(book.valuation_label, book.currency, book.markets, pos_2x)
    zero_s = {u: 0 for u in book.underlyings}
    base_2x = _evaluate_positions_batch(book_2x, bridge, zero_s, zero_s)
    rt_2x = build_risk_table(book_2x, base_2x)
    scen_2x, _ = run_scenarios(book_2x, base_2x, bridge, smile_slices=smile_slices)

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
        if pos.instrument != "option" or not br["ok"]:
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
    smile_slices: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """INV-5: book scenario value equals sum of independently priced legs (separate engine call per leg)."""
    grid_pairs: List[Tuple[int, int]] = [(s_pct, v_pts) for s_pct in SPOT_SHOCKS_PCT for v_pts in VOL_SHOCKS_PTS]
    # Price each option leg completely alone in its own independent engine call
    leg_vals: Dict[Tuple[int, Tuple[int, int]], Optional[float]] = {}
    for pos_idx, pos in enumerate(book.positions):
        mkt = book.markets[pos.underlying]
        n_u = pos.notional_units
        if pos.instrument == "stock":
            for sp, vp in grid_pairs:
                leg_vals[(pos_idx, (sp, vp))] = float(n_u * _shocked_spot(mkt.spot, sp))
            continue
        assert pos.vol is not None
        reqs_leg: List[Dict[str, Any]] = []
        pairs_leg: List[Tuple[int, int]] = []
        for sp, vp in grid_pairs:
            s_val = _shocked_spot(mkt.spot, sp)
            v_val = _shocked_position_vol(pos, mkt, s_val, vp, smile_slices=smile_slices)
            if s_val <= 0.0 or v_val < 0.0:
                leg_vals[(pos_idx, (sp, vp))] = None
                continue
            reqs_leg.append(_make_option_request(pos, s_val, mkt.rate, mkt.dividend, v_val))
            pairs_leg.append((sp, vp))
        if reqs_leg:
            resps = bridge.run(reqs_leg, raise_on_error=False)
            for pair, resp in zip(pairs_leg, resps):
                leg_vals[(pos_idx, pair)] = float(n_u * float(resp["price"])) if resp.get("ok") else None

    max_abs = 0.0
    max_rel_A = 0.0
    ok = True
    n_checked = 0
    for pair in grid_pairs:
        s_rows = scen_pos_rows[pair]
        if any(r["value_usd"] is None for r in s_rows):
            # Both must agree on nullness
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
        rel = diff / A if A > 0.0 else diff
        max_abs = max(max_abs, diff)
        max_rel_A = max(max_rel_A, rel)
        n_checked += 1
        if diff > INV5_REL_TOL * A:
            ok = False

    return {
        "passed": bool(ok),
        "n_scenarios_checked": int(n_checked),
        "max_abs_diff_usd": float(max_abs),
        "max_rel_A": float(max_rel_A),
        "tolerance_rel_A": INV5_REL_TOL,
    }


# --------------------------------------------------------------------------------------
# Orchestration & deterministic output writers (§8)
# --------------------------------------------------------------------------------------
@dataclass
class OE40Output:
    book: BookSpec
    positions: pd.DataFrame
    risk_table: pd.DataFrame
    scenarios: pd.DataFrame
    invariants: Dict[str, Any]


def evaluate_book(
    book: BookSpec,
    bridge: BridgeLike,
    run_invariants: bool = True,
    smile_slices: Optional[Dict[str, Dict[str, Any]]] = None,
) -> OE40Output:
    """Evaluate base exposures, 35-scenario shock grid, and mandatory INV-1..5 invariants."""
    zero_s = {u: 0 for u in book.underlyings}
    base_rows = _evaluate_positions_batch(book, bridge, zero_s, zero_s)
    for pos, br in zip(book.positions, base_rows):
        br["vol_source"] = pos.vol_source
        br["smile_stickiness"] = pos.smile_stickiness
        br["smile_extrapolated"] = bool(pos.smile_extrapolated)
    rt_rows = build_risk_table(book, base_rows)
    scen_rows, scen_pos_rows = run_scenarios(book, base_rows, bridge, smile_slices=smile_slices)

    invariants: Dict[str, Any] = {"spec": SPEC_REF, "valuation_label": book.valuation_label, "currency": book.currency}
    if run_invariants:
        inv1 = _check_inv1_offsetting(book, bridge, smile_slices=smile_slices)
        inv2 = _check_inv2_doubling(book, base_rows, rt_rows, scen_rows, bridge, smile_slices=smile_slices)
        inv3 = _check_inv3_zero_shock(base_rows, scen_rows, scen_pos_rows)
        inv4 = _check_inv4_fd_greeks(book, base_rows, bridge)
        inv5 = _check_inv5_sum_of_legs(book, scen_pos_rows, bridge, smile_slices=smile_slices)
        invariants.update({
            "INV-1": inv1,
            "INV-2": inv2,
            "INV-3": inv3,
            "INV-4": inv4,
            "INV-5": inv5,
            "all_passed": bool(inv1["passed"] and inv2["passed"] and inv3["passed"] and inv4["passed"] and inv5["passed"]),
        })
    else:
        invariants["all_passed"] = None

    pos_records = [{**r, "flags": ";".join(r["flags"])} for r in base_rows]
    pos_cols = [
        "id", "underlying", "instrument", "option_type", "exercise", "strike", "expiry", "vol", "steps",
        "vol_source", "smile_stickiness", "smile_extrapolated",
        "quantity", "multiplier", "notional_units", "spot_base", "rate", "dividend",
        "unit_price", "unit_delta", "unit_gamma", "unit_vega",
        "value_usd", "delta_shares", "delta_usd", "gamma_shares_per_usd", "gamma_pnl_1pct_usd", "vega_usd_per_volpt",
        "flags", "error",
    ]
    pos_df = pd.DataFrame(pos_records)[pos_cols]
    rt_df = pd.DataFrame(rt_rows)
    scen_df = pd.DataFrame(scen_rows)
    return OE40Output(book=book, positions=pos_df, risk_table=rt_df, scenarios=scen_df, invariants=invariants)


def _fmt_num(v: Any, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or not math.isfinite(v))):
        return "null"
    return f"{float(v):,.{nd}f}"


def render_risk_table_markdown(out: OE40Output) -> str:
    lines = [
        f"# OE-40 Portfolio Risk Table — `{out.book.valuation_label}` ({out.book.currency})",
        "",
        "| Scope | Underlying | Positions | Value (USD) | Delta (shares) | Delta (USD) | Gamma (shares/$) | Gamma 1% P&L (USD) | Vega (USD/vol pt) | Incomplete | Cross-USD | Flags | Notes |",
        "| :- | :- | -: | -: | -: | -: | -: | -: | -: | -: | :- | :- | :- |",
    ]
    for r in out.risk_table.to_dict(orient="records"):
        notes = "; ".join(x for x in (r.get("vega_note"), r.get("share_note")) if x)
        lines.append(
            f"| {r['scope']} | {r['underlying']} | {int(r['n_positions'])} "
            f"| {_fmt_num(r['value_usd'], 2)} | {_fmt_num(r['delta_shares'], 4)} "
            f"| {_fmt_num(r['delta_usd'], 2)} | {_fmt_num(r['gamma_shares_per_usd'], 4)} "
            f"| {_fmt_num(r['gamma_pnl_1pct_usd'], 2)} | {_fmt_num(r['vega_usd_per_volpt'], 2)} "
            f"| {int(r['incomplete_components'])} | {str(bool(r['cross_underlying_usd_total'])).lower()} "
            f"| {r['flags'] or '-'} | {notes or '-'} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_outputs(out: OE40Output, out_dir: Path | str) -> Dict[str, Path]:
    """Write ``oe40_positions.csv``, ``oe40_risk_table.csv/.md``, ``oe40_scenarios.csv``, ``oe40_invariants.json``."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    for fname, df in (
        ("oe40_positions.csv", out.positions),
        ("oe40_risk_table.csv", out.risk_table),
        ("oe40_scenarios.csv", out.scenarios),
    ):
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
# CLI entry point (§8)
# --------------------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OE-40 Offline Portfolio Risk and Scenario Engine")
    p.add_argument("--book", type=str, required=True, help="Path to portfolio book JSON file")
    p.add_argument("--out", type=str, required=True, help="Output directory for OE-40 risk/scenario/invariant files")
    p.add_argument("--pricer-bin", type=str, default=None, help="Path to compiled bsm_pricer_cli executable")
    p.add_argument("--bridge", choices=("batch", "persistent"), default="batch", help="Pricer bridge mode")
    p.add_argument("--smile-slices", type=str, default=None, help="Optional OE-31 slice registry JSON enabling vol_source='smile:<slice_id>'")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    smile_slices = load_smile_slices(args.smile_slices) if args.smile_slices else None
    book = load_book(args.book, smile_slices=smile_slices)
    if args.bridge == "persistent":
        with PersistentPricerBridge(args.pricer_bin) as bridge:
            out = evaluate_book(book, bridge, run_invariants=True, smile_slices=smile_slices)
    else:
        bridge_b = BatchPricerBridge(args.pricer_bin)
        out = evaluate_book(book, bridge_b, run_invariants=True, smile_slices=smile_slices)
    write_outputs(out, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
