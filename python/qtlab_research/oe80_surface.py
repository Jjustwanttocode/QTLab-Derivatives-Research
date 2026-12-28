"""OE-80 Arbitrage-Free Multi-Expiry European Option Surface Engine.

Implements:
  * Self-contained strict quote-bundle validation & put-call parity normalization
    (``x = K / F(T)``, ``c = C / (D(T) * F(T))``; puts via ``c_bid = P_bid/(D*F) + 1 - x``,
    ``c_ask = P_ask/(D*F) + 1 - x`` preserving bid/ask direction).
  * Order-invariant common normalized strike mesh builder (``dx_min = 0.005``) and exact
    affine quote interpolation operator ``E``.
  * Convex Nonparametric Call Surface (``CNCS``): exact static no-arbitrage inequalities
    with left anchor ``(x_0 = 0, c_{m,0} = 1)``, Stage 1 feasibility & Farkas localization
    (``repair=False``), opt-in Stage 1 minimum-distance repair (``spread_l1``, ``dollar_l1``,
    ``spread_linf``), Stage 2 strictly convex QP smoothness objective, bilinear ``sqrt(T)``
    or ``T`` arbitrage-preserving cell interpolation, per-query LP bounds, and shared-variable
    book-level signed LP uncertainty intervals (exact ``[0, 0]`` on offsetting holdings).
  * Gatheral & Jacquier (2014) Eq. (4.1) modified power-law ``SSVI`` smooth challenger with
    Theorem 4.1 & 4.2 analytical no-arbitrage enforcement, knot certification, dense-grid
    audit, and strict bid-ask qualification.
  * Unconstrained ``OE31_LINEARTOTALVAR`` baseline (reusing read-only ``oe31_smile`` per-expiry
    fits + linear total-variance interpolation in ``T`` at fixed ``k = ln(x)``).
  * Immutable canonical serialization with SHA-256 digests and CLI entry point.

Pure NumPy + Python stdlib (zero SciPy / zero CVXPY).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import numbers
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .oe80_lp_qp import SolverResult, solve_lp_ipm, solve_lp_simplex, solve_qp_ipm

SURFACE_SCHEMA_VERSION = "oe80.surface.v1"
DEFAULT_DX_MIN = 0.005
DEFAULT_NA_TOL = 1e-10
DEFAULT_QUOTE_TOL = 1e-9
DEFAULT_PARITY_TOL = 1e-11
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SQRT2 = math.sqrt(2.0)


# --------------------------------------------------------------------------------------
# Independent pure-stdlib BSM helpers (zero SciPy)
# --------------------------------------------------------------------------------------
def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / _SQRT2)


def bsm_norm_call(x: float, T: float, sigma: float) -> float:
    """Normalized European call ``c(x, T) = C / (D*F)`` at ``x = K/F`` under BSM."""
    if x <= 0.0:
        return 1.0
    if T <= 0.0 or sigma <= 0.0:
        return max(1.0 - x, 0.0)
    vs = sigma * math.sqrt(T)
    if vs < 1e-14:
        return max(1.0 - x, 0.0)
    d1 = (-math.log(x) + 0.5 * vs * vs) / vs
    d2 = d1 - vs
    return float(_norm_cdf(d1) - x * _norm_cdf(d2))


def bsm_norm_vega(x: float, T: float, sigma: float) -> float:
    """Normalized European call derivative ``dc / dsigma``."""
    if x <= 0.0 or T <= 0.0 or sigma <= 0.0:
        return 0.0
    vs = sigma * math.sqrt(T)
    if vs < 1e-14:
        return 0.0
    d1 = (-math.log(x) + 0.5 * vs * vs) / vs
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return float(pdf * math.sqrt(T))


def _invert_norm_call_iv(x: float, T: float, c_norm: float) -> Tuple[Optional[float], str]:
    """Pure-stdlib bracketed Brent/bisection European IV inversion with identifiability check."""
    if x <= 0.0 or T <= 0.0 or not math.isfinite(c_norm):
        return None, "unidentified"
    lb = max(1.0 - x, 0.0)
    if c_norm <= lb + 1e-12 or c_norm >= 1.0 - 1e-12:
        return None, "unidentified"
    lo, hi = 1e-6, 5.0
    f_lo = bsm_norm_call(x, T, lo) - c_norm
    f_hi = bsm_norm_call(x, T, hi) - c_norm
    while f_hi < 0.0 and hi < 20.0:
        hi *= 2.0
        f_hi = bsm_norm_call(x, T, hi) - c_norm
    if f_lo > 0.0 or f_hi < 0.0:
        return None, "unidentified"
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        fm = bsm_norm_call(x, T, mid) - c_norm
        if abs(fm) <= 1e-13 or (hi - lo) <= 1e-12 * max(1.0, mid):
            v = bsm_norm_vega(x, T, mid)
            if v < 1e-5:
                return None, "unidentified"
            return float(mid), ("weak" if v < 1e-3 else "reliable")
        if fm < 0.0:
            lo = mid
        else:
            hi = mid
    mid = 0.5 * (lo + hi)
    v = bsm_norm_vega(x, T, mid)
    if v < 1e-5:
        return None, "unidentified"
    return float(mid), ("weak" if v < 1e-3 else "reliable")


def _is_finite_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float, numbers.Real)) and math.isfinite(float(v))


def _parse_iso_date(val: Any) -> Optional[datetime.date]:
    if not isinstance(val, str) or not _ISO_DATE_RE.match(val):
        return None
    try:
        return datetime.date.fromisoformat(val)
    except ValueError:
        return None


def _canon_float(x: float) -> float:
    v = float(x)
    return 0.0 if v == 0.0 else v


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


# --------------------------------------------------------------------------------------
# Quote Bundle Validation & Normalization (self-contained, matches oe80_validator schema)
# --------------------------------------------------------------------------------------
def _validate_and_normalize_bundle(
    bundle: Mapping[str, Any],
    min_strikes_per_expiry: int = 3,
    parity_tol: float = DEFAULT_PARITY_TOL,
) -> Dict[str, Any]:
    """Validate canonical quote bundle and normalize all quotes into ``(x, c_bid, c_ask)``."""
    conflicts: List[Dict[str, Any]] = []

    def _fail(reason: str, detail: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        c_rec = {"type": reason, "detail": detail}
        if extra:
            c_rec.update(extra)
        conflicts.append(c_rec)
        return {
            "ok": False,
            "rejection_reason": reason,
            "conflicts": conflicts,
            "expiries": [],
            "normalized_quotes": [],
            "intervals_by_expiry_x": {},
        }

    if not isinstance(bundle, Mapping):
        return _fail("invalid_domain", "bundle must be a mapping")

    surface_id = bundle.get("surface_id")
    ticker = bundle.get("ticker")
    val_date_str = bundle.get("valuation_date")
    currency = bundle.get("currency", "USD")
    spot = bundle.get("spot")
    day_count = bundle.get("day_count")
    exercise = bundle.get("exercise")
    div_model = bundle.get("dividend_model")
    split_status = bundle.get("split_basis_status")

    if not isinstance(surface_id, str) or not surface_id.strip():
        return _fail("invalid_domain", "surface_id must be non-empty string")
    if not isinstance(ticker, str) or not ticker.strip():
        return _fail("invalid_domain", "ticker must be non-empty string")
    val_d = _parse_iso_date(val_date_str)
    if val_d is None:
        return _fail("invalid_domain", f"invalid valuation_date: {val_date_str!r}")
    if not _is_finite_number(spot) or float(spot) <= 0.0:
        return _fail("non_finite" if (isinstance(spot, float) and not math.isfinite(spot)) else "invalid_domain", f"invalid spot: {spot!r}")
    spot_f = float(spot)
    if day_count != "ACT/365":
        return _fail("invalid_domain", f"unsupported day_count: {day_count!r}")
    if exercise != "european":
        return _fail("unsupported_exercise", f"only European options supported; got exercise={exercise!r}")
    if div_model != "continuous_yield":
        return _fail("discrete_dividend_rejected", f"only continuous_yield supported; got dividend_model={div_model!r}")
    if split_status not in ("verified", "verified_raw_basis"):
        return _fail("unknown_split_basis", f"split_basis_status must be verified/verified_raw_basis, got {split_status!r}")

    raw_expiries = bundle.get("expiries")
    if not isinstance(raw_expiries, list) or len(raw_expiries) == 0:
        return _fail("invalid_domain", "expiries must be a non-empty list")

    expiries_clean: List[Dict[str, Any]] = []
    exp_by_date: Dict[str, Dict[str, Any]] = {}
    for e in raw_expiries:
        if not isinstance(e, Mapping):
            return _fail("invalid_domain", "expiry entry must be a mapping")
        ed_str = e.get("expiry_date")
        ed = _parse_iso_date(ed_str)
        if ed is None or ed <= val_d:
            return _fail("invalid_domain", f"invalid expiry_date {ed_str!r} vs valuation_date {val_date_str!r}")
        for fk in ("T_years", "rate", "dividend", "D", "F"):
            if not _is_finite_number(e.get(fk)):
                return _fail("non_finite", f"non-finite {fk} in expiry {ed_str!r}")
        T_y = float(e["T_years"])
        rate = float(e["rate"])
        div = float(e["dividend"])
        D_val = float(e["D"])
        F_val = float(e["F"])
        if T_y <= 0.0 or D_val <= 0.0 or F_val <= 0.0:
            return _fail("invalid_domain", f"non-positive T/D/F in expiry {ed_str!r}")
        t_act = (ed - val_d).days / 365.0
        if abs(T_y - t_act) > (1.0 / 365.0) + 1e-9:
            return _fail("invalid_domain", f"expiry {ed_str!r} T_years={T_y} inconsistent with ACT/365 {t_act}")
        d_exp = math.exp(-rate * T_y)
        f_exp = spot_f * math.exp((rate - div) * T_y)
        if abs(D_val - d_exp) > 1e-6 * max(1.0, abs(d_exp)) or abs(F_val - f_exp) > 1e-6 * max(1.0, abs(f_exp)):
            return _fail("invalid_domain", f"expiry {ed_str!r} D/F inconsistent with spot/rate/dividend/T")
        if ed_str in exp_by_date:
            return _fail("invalid_domain", f"duplicate expiry_date {ed_str!r}")
        rec = {
            "expiry_date": str(ed_str),
            "T_years": T_y,
            "rate": rate,
            "dividend": div,
            "D": D_val,
            "F": F_val,
        }
        expiries_clean.append(rec)
        exp_by_date[str(ed_str)] = rec

    # Sort expiries strictly ascending by T_years
    expiries_clean.sort(key=lambda r: r["T_years"])
    for m_i in range(len(expiries_clean) - 1):
        if expiries_clean[m_i + 1]["T_years"] <= expiries_clean[m_i]["T_years"]:
            return _fail("invalid_domain", "expiries must have strictly distinct T_years")
    exp_index = {r["expiry_date"]: idx for idx, r in enumerate(expiries_clean)}

    raw_quotes = bundle.get("quotes")
    if not isinstance(raw_quotes, list) or len(raw_quotes) == 0:
        return _fail("invalid_domain", "quotes must be a non-empty list")

    norm_quotes: List[Dict[str, Any]] = []
    # Check hard domain rejections first, collect quote-level conflicts
    for idx_q, q in enumerate(raw_quotes):
        if not isinstance(q, Mapping):
            return _fail("invalid_domain", f"quotes[{idx_q}] must be a mapping")
        qid = str(q.get("quote_id", f"q_{idx_q}"))
        if "ticker" in q and q["ticker"] is not None and q["ticker"] != ticker:
            return _fail("mixed_ticker", f"quote {qid!r} ticker {q['ticker']!r} != bundle ticker {ticker!r}", {"quote_id": qid})
        if "valuation_date" in q and q["valuation_date"] is not None and q["valuation_date"] != val_date_str:
            return _fail("mixed_date", f"quote {qid!r} valuation_date {q['valuation_date']!r} != {val_date_str!r}", {"quote_id": qid})
        q_ex = q.get("exercise", "european")
        if q_ex != "european":
            return _fail("unsupported_exercise", f"quote {qid!r} exercise={q_ex!r} unsupported", {"quote_id": qid})
        q_div = q.get("dividend_model", "continuous_yield")
        if q_div != "continuous_yield":
            return _fail("discrete_dividend_rejected", f"quote {qid!r} dividend_model={q_div!r} rejected", {"quote_id": qid})
        if q.get("cash_dividends"):
            return _fail("discrete_dividend_rejected", f"quote {qid!r} carries discrete cash_dividends", {"quote_id": qid})
        q_split = q.get("split_basis_status", split_status)
        if q_split not in ("verified", "verified_raw_basis"):
            return _fail("unknown_split_basis", f"quote {qid!r} split_basis_status={q_split!r}", {"quote_id": qid})

        ed_str = q.get("expiry_date")
        if not isinstance(ed_str, str) or ed_str not in exp_by_date:
            return _fail("invalid_domain", f"quote {qid!r} expiry_date {ed_str!r} not in bundle expiries", {"quote_id": qid})
        opt_type = q.get("option_type")
        if opt_type not in ("call", "put"):
            return _fail("invalid_domain", f"quote {qid!r} option_type must be call/put, got {opt_type!r}", {"quote_id": qid})

        for fk in ("strike", "bid", "ask"):
            if not _is_finite_number(q.get(fk)):
                return _fail("non_finite", f"quote {qid!r} has non-finite {fk}={q.get(fk)!r}", {"quote_id": qid})
        strike = float(q["strike"])
        bid = float(q["bid"])
        ask = float(q["ask"])
        if strike <= 0.0 or bid < 0.0 or ask < 0.0:
            return _fail("invalid_domain", f"quote {qid!r} negative price or non-positive strike", {"quote_id": qid})

        e_rec = exp_by_date[ed_str]
        DF = e_rec["D"] * e_rec["F"]
        x = strike / e_rec["F"]
        if opt_type == "call":
            c_bid = bid / DF
            c_ask = ask / DF
        else:
            # Put-call parity preserving bid/ask direction: C = P + D*(F - K) => c = P/(D*F) + 1 - x
            c_bid = bid / DF + 1.0 - x
            c_ask = ask / DF + 1.0 - x

        if bid > ask + parity_tol * DF:
            conflicts.append({
                "type": "crossed_quotes",
                "quote_id": qid,
                "expiry_date": ed_str,
                "strike": strike,
                "x": x,
                "bid": bid,
                "ask": ask,
            })

        lb = max(1.0 - x, 0.0)
        if c_ask < lb - parity_tol or c_bid > 1.0 + parity_tol:
            conflicts.append({
                "type": "sub_intrinsic_or_super_upper",
                "quote_id": qid,
                "expiry_date": ed_str,
                "strike": strike,
                "x": x,
                "c_bid": c_bid,
                "c_ask": c_ask,
                "lower_bound": lb,
                "upper_bound": 1.0,
            })

        norm_quotes.append({
            "quote_id": qid,
            "expiry_idx": exp_index[ed_str],
            "expiry_date": ed_str,
            "T_years": e_rec["T_years"],
            "D": e_rec["D"],
            "F": e_rec["F"],
            "DF": DF,
            "option_type": opt_type,
            "strike": strike,
            "x": x,
            "bid": bid,
            "ask": ask,
            "c_bid": c_bid,
            "c_ask": c_ask,
            "c_mid": 0.5 * (c_bid + c_ask),
            "c_spread": max(c_ask - c_bid, 0.0),
        })

    # Canonical deterministic order (guarantees order-invariance of mesh, LP, QP, and SHA-256)
    norm_quotes.sort(key=lambda r: (r["expiry_idx"], r["x"], r["option_type"], r["quote_id"], r["c_bid"], r["c_ask"]))

    # Group by (expiry_idx, rounded strike) to check parity/duplicate overlap & per-expiry strike count
    intervals: Dict[Tuple[int, float], Dict[str, Any]] = {}
    strikes_per_exp: Dict[int, set[float]] = {m: set() for m in range(len(expiries_clean))}
    for q in norm_quotes:
        m = q["expiry_idx"]
        x_key = round(q["x"], 12)
        strikes_per_exp[m].add(x_key)
        k = (m, x_key)
        if k not in intervals:
            intervals[k] = {
                "expiry_idx": m,
                "expiry_date": q["expiry_date"],
                "x": q["x"],
                "c_bid_max": q["c_bid"],
                "c_ask_min": q["c_ask"],
                "option_types": {q["option_type"]},
                "quote_ids": [q["quote_id"]],
            }
        else:
            iv = intervals[k]
            iv["c_bid_max"] = max(iv["c_bid_max"], q["c_bid"])
            iv["c_ask_min"] = min(iv["c_ask_min"], q["c_ask"])
            iv["option_types"].add(q["option_type"])
            iv["quote_ids"].append(q["quote_id"])

    for m_i, sk in strikes_per_exp.items():
        if len(sk) < min_strikes_per_expiry:
            return _fail(
                "thin_expiry",
                f"expiry {expiries_clean[m_i]['expiry_date']!r} has {len(sk)} distinct strikes < {min_strikes_per_expiry}",
                {"expiry_idx": m_i, "expiry_date": expiries_clean[m_i]["expiry_date"], "n_strikes": len(sk)},
            )

    for (m_i, _), iv in sorted(intervals.items()):
        if iv["c_bid_max"] > iv["c_ask_min"] + parity_tol:
            c_type = "parity_conflict" if len(iv["option_types"]) > 1 else "crossed_quotes"
            conflicts.append({
                "type": c_type,
                "expiry_idx": m_i,
                "expiry_date": iv["expiry_date"],
                "x": iv["x"],
                "c_bid_max": iv["c_bid_max"],
                "c_ask_min": iv["c_ask_min"],
                "gap": iv["c_bid_max"] - iv["c_ask_min"],
                "quote_ids": sorted(iv["quote_ids"]),
            })

    if conflicts:
        # Priority rejection reason
        primary = conflicts[0]["type"]
        return {
            "ok": False,
            "rejection_reason": primary,
            "conflicts": conflicts,
            "expiries": expiries_clean,
            "normalized_quotes": norm_quotes,
            "intervals_by_expiry_x": intervals,
        }

    return {
        "ok": True,
        "rejection_reason": None,
        "conflicts": [],
        "expiries": expiries_clean,
        "normalized_quotes": norm_quotes,
        "intervals_by_expiry_x": intervals,
    }


# --------------------------------------------------------------------------------------
# Common Strike Mesh Builder & Affine Quote Interpolation Operator E
# --------------------------------------------------------------------------------------
def build_common_strike_mesh(
    norm_quotes: Sequence[Mapping[str, Any]],
    n_expiries: int,
    dx_min: float = DEFAULT_DX_MIN,
) -> Tuple[np.ndarray, Dict[int, Tuple[float, float]], Tuple[float, float]]:
    """Build deterministic common normalized strike mesh ``X = {x_1 < ... < x_N}``.

    Preserves global endpoints, per-slice endpoints (when ``>= dx_min`` apart), and ``1.0``
    if strictly inside the global strike span. Guarantees ``x_grid[0] <= x_q <= x_grid[-1]``
    for every quote.
    """
    per_exp_xs: Dict[int, List[float]] = {m: [] for m in range(n_expiries)}
    all_xs: List[float] = []
    for q in norm_quotes:
        xv = float(q["x"])
        per_exp_xs[int(q["expiry_idx"])].append(xv)
        all_xs.append(xv)

    x_min_global = min(all_xs)
    x_max_global = max(all_xs)

    per_slice_support: Dict[int, Tuple[float, float]] = {}
    anchors: set[float] = {x_min_global, x_max_global}
    for m in range(n_expiries):
        xs_m = per_exp_xs[m]
        lo_m, hi_m = min(xs_m), max(xs_m)
        per_slice_support[m] = (lo_m, hi_m)
        anchors.add(lo_m)
        anchors.add(hi_m)
    if x_min_global + dx_min <= 1.0 <= x_max_global - dx_min:
        anchors.add(1.0)

    # Sort all unique candidate knots (anchors + observed strikes)
    sorted_all = sorted(set(all_xs) | anchors)
    anchor_sorted = sorted(anchors)

    # First keep global endpoints and well-separated anchors
    kept: List[float] = [x_min_global]
    for a in anchor_sorted:
        if a <= kept[-1] + 1e-14:
            continue
        if a >= x_max_global - 1e-14:
            continue
        if (a - kept[-1] >= dx_min - 1e-12) and (x_max_global - a >= dx_min - 1e-12):
            kept.append(a)
    if x_max_global > kept[-1] + 1e-14:
        kept.append(x_max_global)

    # Insert remaining observed strikes whenever separated by >= dx_min from all kept knots
    for xv in sorted_all:
        if xv <= x_min_global + 1e-14 or xv >= x_max_global - 1e-14:
            continue
        # Binary search nearest neighbors in kept
        pos = int(np.searchsorted(kept, xv))
        left_gap = xv - kept[pos - 1]
        right_gap = kept[pos] - xv
        if left_gap >= dx_min - 1e-12 and right_gap >= dx_min - 1e-12:
            kept.insert(pos, xv)

    # Guarantee at least 2 knots for non-degenerate mesh
    if len(kept) < 2:
        kept = sorted(set(all_xs))

    x_grid = np.array(kept, dtype=np.float64)
    common_lo = max(v[0] for v in per_slice_support.values())
    common_hi = min(v[1] for v in per_slice_support.values())
    return x_grid, per_slice_support, (common_lo, common_hi)


def build_quote_interpolation_matrix(
    norm_quotes: Sequence[Mapping[str, Any]],
    x_grid: np.ndarray,
    n_expiries: int,
) -> np.ndarray:
    """Build exact affine quote interpolation matrix ``E`` of shape ``(n_quotes, M * N)``."""
    N = int(x_grid.shape[0])
    Q = len(norm_quotes)
    E = np.zeros((Q, n_expiries * N), dtype=np.float64)
    for qi, q in enumerate(norm_quotes):
        m = int(q["expiry_idx"])
        xq = float(q["x"])
        j = int(np.searchsorted(x_grid, xq, side="right")) - 1
        j = max(0, min(N - 2, j))
        x_l = float(x_grid[j])
        x_r = float(x_grid[j + 1])
        if abs(xq - x_l) <= 1e-14:
            E[qi, m * N + j] = 1.0
        elif abs(xq - x_r) <= 1e-14:
            E[qi, m * N + j + 1] = 1.0
        else:
            alpha = (xq - x_l) / (x_r - x_l)
            alpha = float(np.clip(alpha, 0.0, 1.0))
            E[qi, m * N + j] = 1.0 - alpha
            E[qi, m * N + j + 1] = alpha
    return E


# --------------------------------------------------------------------------------------
# Exact Static No-Arbitrage Linear Inequalities (with left anchor (x_0=0, c_{m,0}=1))
# --------------------------------------------------------------------------------------
def build_no_arbitrage_constraints(
    x_grid: np.ndarray,
    T_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Build exact static no-arbitrage constraints ``A_na c <= b_na`` and row metadata."""
    M = int(T_grid.shape[0])
    N = int(x_grid.shape[0])
    n_vars = M * N
    rows: List[np.ndarray] = []
    rhs: List[float] = []
    meta: List[Dict[str, Any]] = []

    def _add(entries: Sequence[Tuple[int, float]], b_val: float, kind: str, m_i: int, j_i: int) -> None:
        r = np.zeros(n_vars, dtype=np.float64)
        for col, coef in entries:
            r[col] += coef
        rows.append(r)
        rhs.append(float(b_val))
        meta.append({"kind": kind, "m": m_i, "j": j_i})

    # 1. Bounds: max(1 - x_j, 0) <= c_{m, j} <= 1
    for m in range(M):
        for j in range(N):
            idx = m * N + j
            lb = max(1.0 - float(x_grid[j]), 0.0)
            _add([(idx, -1.0)], -lb, "lower_bound", m, j)
            _add([(idx, 1.0)], 1.0, "upper_bound", m, j)

    # 2. Adjacent vertical slopes: -1 <= (c_{m, j+1} - c_{m, j}) / dx_j <= 0
    for m in range(M):
        for j in range(N - 1):
            dx = float(x_grid[j + 1] - x_grid[j])
            i0 = m * N + j
            i1 = m * N + j + 1
            _add([(i0, -1.0), (i1, 1.0)], 0.0, "vertical_slope_upper", m, j)
            _add([(i0, 1.0), (i1, -1.0)], dx, "vertical_slope_lower", m, j)

    # 3. Left-anchor butterfly convexity at j = 0: (c_{m,0} - 1)/x_1 <= (c_{m,1} - c_{m,0})/(x_2 - x_1)
    if N >= 2:
        x1 = float(x_grid[0])
        dx0 = float(x_grid[1] - x_grid[0])
        scale0 = min(x1, dx0)
        for m in range(M):
            i0 = m * N
            i1 = m * N + 1
            _add(
                [(i0, scale0 * (1.0 / x1 + 1.0 / dx0)), (i1, -scale0 / dx0)],
                scale0 / x1,
                "butterfly_left_anchor",
                m,
                0,
            )

    # 4. Interior unequal-spacing butterfly convexity for j = 1..N-2
    for m in range(M):
        for j in range(1, N - 1):
            dx_l = float(x_grid[j] - x_grid[j - 1])
            dx_r = float(x_grid[j + 1] - x_grid[j])
            sc = min(dx_l, dx_r)
            im1 = m * N + (j - 1)
            i0 = m * N + j
            ip1 = m * N + (j + 1)
            _add(
                [(im1, -sc / dx_l), (i0, sc * (1.0 / dx_l + 1.0 / dx_r)), (ip1, -sc / dx_r)],
                0.0,
                "butterfly_convexity",
                m,
                j,
            )

    # 5. Fixed-x calendar monotonicity: c_{m, j} - c_{m+1, j} <= 0
    for m in range(M - 1):
        for j in range(N):
            _add([(m * N + j, 1.0), ((m + 1) * N + j, -1.0)], 0.0, "calendar_monotonicity", m, j)

    return np.array(rows, dtype=np.float64), np.array(rhs, dtype=np.float64), meta


def audit_normalized_call_grid(
    x_grid: np.ndarray,
    T_grid: np.ndarray,
    c_grid: np.ndarray,
    tol: float = DEFAULT_NA_TOL,
) -> Dict[str, Any]:
    """Independent static no-arbitrage audit of normalized call grid ``c_grid`` (shape ``(M, N)``)."""
    M, N = c_grid.shape
    max_bound = 0.0
    max_slope = 0.0
    max_bfly = 0.0
    max_cal = 0.0
    violations: List[Dict[str, Any]] = []

    for m in range(M):
        # Bounds
        for j in range(N):
            c_v = float(c_grid[m, j])
            lb = max(1.0 - float(x_grid[j]), 0.0)
            v_lo = max(0.0, lb - c_v)
            v_hi = max(0.0, c_v - 1.0)
            if v_lo > max_bound:
                max_bound = v_lo
            if v_hi > max_bound:
                max_bound = v_hi
            if v_lo > tol or v_hi > tol:
                violations.append({"type": "bound", "m": m, "j": j, "viol": max(v_lo, v_hi)})

        # Left-anchor slope
        x0 = float(x_grid[0])
        s_anchor = (float(c_grid[m, 0]) - 1.0) / x0
        v_sa = max(0.0, -1.0 - s_anchor, s_anchor)
        max_slope = max(max_slope, v_sa)
        if v_sa > tol:
            violations.append({"type": "slope_anchor", "m": m, "j": 0, "viol": v_sa})

        # Slopes & convexity
        slopes: List[float] = [s_anchor]
        for j in range(N - 1):
            dx = float(x_grid[j + 1] - x_grid[j])
            sj = (float(c_grid[m, j + 1]) - float(c_grid[m, j])) / dx
            slopes.append(sj)
            v_s = max(0.0, -1.0 - sj, sj)
            max_slope = max(max_slope, v_s)
            if v_s > tol:
                violations.append({"type": "slope", "m": m, "j": j, "viol": v_s})

        for j in range(len(slopes) - 1):
            vb = max(0.0, slopes[j] - slopes[j + 1])
            max_bfly = max(max_bfly, vb)
            if vb > tol:
                violations.append({"type": "butterfly", "m": m, "j": j, "viol": vb})

    for m in range(M - 1):
        for j in range(N):
            vc = max(0.0, float(c_grid[m, j] - c_grid[m + 1, j]))
            max_cal = max(max_cal, vc)
            if vc > tol:
                violations.append({"type": "calendar", "m": m, "j": j, "viol": vc})

    ok = (max_bound <= tol) and (max_slope <= tol) and (max_bfly <= tol) and (max_cal <= tol)
    return {
        "ok": bool(ok),
        "tol": float(tol),
        "max_bound_viol": float(max_bound),
        "max_slope_viol": float(max_slope),
        "max_butterfly_viol": float(max_bfly),
        "max_calendar_viol": float(max_cal),
        "n_violations": len(violations),
        "violations": violations[:25],
    }


def _flat_bsm_slater_grid(x_grid: np.ndarray, T_grid: np.ndarray, sigma: float = 0.30) -> np.ndarray:
    M = int(T_grid.shape[0])
    N = int(x_grid.shape[0])
    c = np.zeros((M, N), dtype=np.float64)
    for m in range(M):
        for j in range(N):
            c[m, j] = bsm_norm_call(float(x_grid[j]), float(T_grid[m]), sigma)
    return c.ravel()


def _build_qp_smoothness_objective(
    E: np.ndarray,
    norm_quotes: Sequence[Mapping[str, Any]],
    x_grid: np.ndarray,
    T_grid: np.ndarray,
    reg_strike: float,
    reg_time: float,
    c_anchor: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly convex QP objective ``0.5 c^T H c + g^T c`` (mid-fit + strike/time smoothness)."""
    M = int(T_grid.shape[0])
    N = int(x_grid.shape[0])
    n_vars = M * N

    # Quote mid-fit weights (inverse variance proxy normalized by median so H stays O(1))
    c_mid = np.array([float(q["c_mid"]) for q in norm_quotes], dtype=np.float64)
    spreads = np.array([max(float(q["c_spread"]), 1e-4) for q in norm_quotes], dtype=np.float64)
    raw_w = 1.0 / (spreads * spreads)
    med_w = float(np.median(raw_w)) if raw_w.size > 0 else 1.0
    w_q = np.clip(raw_w / max(med_w, 1e-12), 0.1, 10.0) / max(len(norm_quotes), 1)

    H = 2.0 * ((E.T * w_q) @ E)
    g = -2.0 * (E.T @ (w_q * c_mid))

    # Strike 2nd-difference curvature penalty per expiry
    if reg_strike > 0.0 and N >= 3:
        D_s_rows: List[np.ndarray] = []
        for m in range(M):
            for j in range(1, N - 1):
                dx_l = float(x_grid[j] - x_grid[j - 1])
                dx_r = float(x_grid[j + 1] - x_grid[j])
                sc = min(dx_l, dx_r)
                r = np.zeros(n_vars, dtype=np.float64)
                r[m * N + j - 1] = sc / dx_l
                r[m * N + j] = -sc * (1.0 / dx_l + 1.0 / dx_r)
                r[m * N + j + 1] = sc / dx_r
                D_s_rows.append(r)
        if D_s_rows:
            Ds = np.array(D_s_rows, dtype=np.float64)
            H = H + (2.0 * reg_strike / max(len(D_s_rows), 1)) * (Ds.T @ Ds)

    # Time slope smoothness in sqrt(T) across maturities
    if reg_time > 0.0 and M >= 2:
        tau = np.sqrt(T_grid)
        D_t_rows: List[np.ndarray] = []
        if M >= 3:
            for m in range(1, M - 1):
                dt_l = float(tau[m] - tau[m - 1])
                dt_r = float(tau[m + 1] - tau[m])
                sc = min(dt_l, dt_r)
                for j in range(N):
                    r = np.zeros(n_vars, dtype=np.float64)
                    r[(m - 1) * N + j] = sc / dt_l
                    r[m * N + j] = -sc * (1.0 / dt_l + 1.0 / dt_r)
                    r[(m + 1) * N + j] = sc / dt_r
                    D_t_rows.append(r)
        else:
            dt0 = float(tau[1] - tau[0])
            for j in range(N):
                r = np.zeros(n_vars, dtype=np.float64)
                r[j] = -1.0 / max(dt0, 1e-6)
                r[N + j] = 1.0 / max(dt0, 1e-6)
                D_t_rows.append(r)
        if D_t_rows:
            Dt = np.array(D_t_rows, dtype=np.float64)
            H = H + (2.0 * reg_time / max(len(D_t_rows), 1)) * (Dt.T @ Dt)

    # Tiny strict-convexity Tikhonov anchor toward flat-BSM Slater point
    eps = 1e-7
    H = H + 2.0 * eps * np.eye(n_vars, dtype=np.float64)
    g = g - 2.0 * eps * c_anchor
    H = 0.5 * (H + H.T)
    return H, g


def _classify_farkas_conflict(
    farkas_y: Optional[np.ndarray],
    na_meta: Sequence[Dict[str, Any]],
    norm_quotes: Sequence[Mapping[str, Any]],
    intervals: Mapping[Tuple[int, float], Mapping[str, Any]],
) -> Tuple[str, List[Dict[str, Any]]]:
    """Classify and localize infeasibility witness from Farkas multipliers and quote intervals."""
    witnesses: List[Dict[str, Any]] = []
    n_na = len(na_meta)
    n_q = len(norm_quotes)

    active_kinds: set[str] = set()
    if farkas_y is not None and farkas_y.size >= n_na:
        thr = max(1e-7 * float(np.max(farkas_y)), 1e-10)
        for idx_r in np.flatnonzero(farkas_y[:n_na] > thr):
            meta = na_meta[int(idx_r)]
            active_kinds.add(meta["kind"])
            witnesses.append({
                "constraint_type": meta["kind"],
                "m": meta["m"],
                "j": meta["j"],
                "farkas_weight": float(farkas_y[int(idx_r)]),
            })
        if farkas_y.size >= n_na + 2 * n_q:
            for qi in range(n_q):
                w_ask = float(farkas_y[n_na + qi])
                w_bid = float(farkas_y[n_na + n_q + qi])
                if w_ask > thr or w_bid > thr:
                    q = norm_quotes[qi]
                    witnesses.append({
                        "constraint_type": "quote_ask" if w_ask >= w_bid else "quote_bid",
                        "quote_id": q["quote_id"],
                        "expiry_date": q["expiry_date"],
                        "x": q["x"],
                        "farkas_weight": max(w_ask, w_bid),
                    })

    # Determine primary conflict class
    has_cal = "calendar_monotonicity" in active_kinds
    has_bfly = ("butterfly_convexity" in active_kinds) or ("butterfly_left_anchor" in active_kinds)
    has_slope = ("vertical_slope_upper" in active_kinds) or ("vertical_slope_lower" in active_kinds)
    has_bound = ("lower_bound" in active_kinds) or ("upper_bound" in active_kinds)

    n_families = int(has_cal) + int(has_bfly) + int(has_slope) + int(has_bound)
    if n_families == 1:
        if has_cal:
            return "calendar_conflict", witnesses[:30]
        if has_bfly:
            return "butterfly_conflict", witnesses[:30]
        if has_slope:
            return "vertical_spread_conflict", witnesses[:30]
        return "sub_intrinsic_or_super_upper", witnesses[:30]
    if has_cal and not has_bfly and not has_slope:
        return "calendar_conflict", witnesses[:30]
    if has_bfly and not has_cal:
        return "butterfly_conflict", witnesses[:30]
    if has_slope and not has_cal and not has_bfly:
        return "vertical_spread_conflict", witnesses[:30]
    return "joint_farkas_conflict", witnesses[:30]


# --------------------------------------------------------------------------------------
# Immutable Surface Representation & Canonical Serialization
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CalibratedSurface:
    """Immutable, digest-verified multi-expiry European option surface artifact."""

    schema_version: str
    surface_id: str
    model: str  # "CNCS" | "SSVI" | "OE31_LINEARTOTALVAR"
    status: str  # "ok" | "repaired" | "infeasible" | "indeterminate_numerical" | "rejected"
    ticker: str
    valuation_date: str
    currency: str
    day_count: str
    exercise: str
    dividend_model: str
    split_basis_status: str
    spot: float
    interpolation_method: str
    proof_level: str
    repair_applied: bool
    qualifies_bid_ask: bool
    expiries: Tuple[Dict[str, Any], ...]
    x_grid: Tuple[float, ...]
    c_grid: Tuple[Tuple[float, ...], ...]
    support: Dict[str, Any]
    model_params: Dict[str, Any]
    no_arbitrage_audit: Dict[str, Any]
    quote_fit_audit: Dict[str, Any]
    repair_audit: Dict[str, Any]
    diagnostics: Dict[str, Any]
    sha256: str = ""

    def __post_init__(self) -> None:
        digest = hashlib.sha256(_canonical_json_bytes(self.digest_dict())).hexdigest()
        if self.sha256 and self.sha256 != digest:
            raise ValueError(f"CalibratedSurface {self.surface_id!r} sha256 mismatch ({self.sha256!r} != {digest!r})")
        object.__setattr__(self, "sha256", digest)

    def digest_dict(self) -> Dict[str, Any]:
        """Deterministic mathematical payload hashed into ``sha256`` (excludes wall-clock timing)."""
        d = self.canonical_dict()
        d["diagnostics"] = {
            k: v for k, v in d["diagnostics"].items() if not str(k).endswith("wall_seconds")
        }
        return d

    def canonical_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "surface_id": self.surface_id,
            "model": self.model,
            "status": self.status,
            "ticker": self.ticker,
            "valuation_date": self.valuation_date,
            "currency": self.currency,
            "day_count": self.day_count,
            "exercise": self.exercise,
            "dividend_model": self.dividend_model,
            "split_basis_status": self.split_basis_status,
            "spot": _canon_float(self.spot),
            "interpolation_method": self.interpolation_method,
            "proof_level": self.proof_level,
            "repair_applied": bool(self.repair_applied),
            "qualifies_bid_ask": bool(self.qualifies_bid_ask),
            "expiries": [
                {
                    "expiry_date": str(e["expiry_date"]),
                    "T_years": _canon_float(e["T_years"]),
                    "rate": _canon_float(e["rate"]),
                    "dividend": _canon_float(e["dividend"]),
                    "D": _canon_float(e["D"]),
                    "F": _canon_float(e["F"]),
                }
                for e in self.expiries
            ],
            "x_grid": [_canon_float(x) for x in self.x_grid],
            "c_grid": [[_canon_float(v) for v in row] for row in self.c_grid],
            "support": self.support,
            "model_params": self.model_params,
            "no_arbitrage_audit": self.no_arbitrage_audit,
            "quote_fit_audit": self.quote_fit_audit,
            "repair_audit": self.repair_audit,
            "diagnostics": self.diagnostics,
        }

    def to_dict(self) -> Dict[str, Any]:
        d = self.canonical_dict()
        d["sha256"] = self.sha256
        return d


def serialize_surface(surface: CalibratedSurface) -> Dict[str, Any]:
    return surface.to_dict()


def save_surface(surface: CalibratedSurface, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(serialize_surface(surface), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return p


def load_surface(path: Path | str) -> CalibratedSurface:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("surface JSON root must be an object")
    given_sha = raw.get("sha256", "")
    surf = CalibratedSurface(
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
        sha256=str(given_sha),
    )
    return surf


# --------------------------------------------------------------------------------------
# Quote-Fit Audit Helper
# --------------------------------------------------------------------------------------
def _audit_quotes_against_eval(
    norm_quotes: Sequence[Mapping[str, Any]],
    eval_c_fn: Callable[[float, float], Optional[float]],
    tol: float = DEFAULT_QUOTE_TOL,
) -> Dict[str, Any]:
    max_norm_miss = 0.0
    max_usd_miss = 0.0
    max_spread_miss = 0.0
    n_inside = 0
    misses: List[Dict[str, Any]] = []
    for q in norm_quotes:
        c_hat = eval_c_fn(float(q["x"]), float(q["T_years"]))
        if c_hat is None or not math.isfinite(c_hat):
            misses.append({"quote_id": q["quote_id"], "reason": "unusable_eval"})
            continue
        miss = max(0.0, float(q["c_bid"]) - c_hat, c_hat - float(q["c_ask"]))
        if miss <= tol:
            n_inside += 1
        else:
            usd_m = miss * float(q["DF"])
            spr = max(float(q["c_spread"]), 1e-12)
            spr_m = miss / spr
            max_norm_miss = max(max_norm_miss, miss)
            max_usd_miss = max(max_usd_miss, usd_m)
            max_spread_miss = max(max_spread_miss, spr_m)
            misses.append({
                "quote_id": q["quote_id"],
                "expiry_date": q["expiry_date"],
                "x": float(q["x"]),
                "c_bid": float(q["c_bid"]),
                "c_ask": float(q["c_ask"]),
                "c_hat": float(c_hat),
                "norm_miss": float(miss),
                "usd_miss": float(usd_m),
            })
    n_tot = len(norm_quotes)
    return {
        "ok": len(misses) == 0,
        "tol": float(tol),
        "n_quotes": n_tot,
        "n_inside_bid_ask": int(n_inside),
        "coverage_fraction": float(n_inside / max(n_tot, 1)),
        "max_norm_miss": float(max_norm_miss),
        "max_usd_miss": float(max_usd_miss),
        "max_spread_miss": float(max_spread_miss),
        "n_misses": len(misses),
        "misses": misses[:25],
    }


# --------------------------------------------------------------------------------------
# CNCS Calibrator (Stage 1 Feasibility / Opt-In Repair + Stage 2 Smoothness QP)
# --------------------------------------------------------------------------------------
def _make_rejected_surface(
    bundle: Mapping[str, Any],
    model: str,
    status: str,
    interp: str,
    reason: str,
    conflicts: Sequence[Dict[str, Any]],
    expiries: Sequence[Dict[str, Any]],
    diagnostics: Optional[Dict[str, Any]] = None,
) -> CalibratedSurface:
    return CalibratedSurface(
        schema_version=SURFACE_SCHEMA_VERSION,
        surface_id=str(bundle.get("surface_id", "unknown")),
        model=model,
        status=status,
        ticker=str(bundle.get("ticker", "")),
        valuation_date=str(bundle.get("valuation_date", "")),
        currency=str(bundle.get("currency", "USD")),
        day_count=str(bundle.get("day_count", "ACT/365")),
        exercise=str(bundle.get("exercise", "")),
        dividend_model=str(bundle.get("dividend_model", "")),
        split_basis_status=str(bundle.get("split_basis_status", "")),
        spot=float(bundle["spot"]) if _is_finite_number(bundle.get("spot")) else 0.0,
        interpolation_method=interp,
        proof_level="none",
        repair_applied=False,
        qualifies_bid_ask=False,
        expiries=tuple(expiries),
        x_grid=(),
        c_grid=(),
        support={},
        model_params={},
        no_arbitrage_audit={"ok": False, "reason": reason},
        quote_fit_audit={"ok": False, "reason": reason},
        repair_audit={"applied": False},
        diagnostics={
            "rejection_reason": reason,
            "conflicts": list(conflicts),
            **(diagnostics or {}),
        },
    )


def calibrate_cncs(
    bundle: Mapping[str, Any],
    interp: str = "bilinear_sqrt_T",
    repair: bool = False,
    repair_metric: str = "spread_l1",
    reg_strike: float = 1e-4,
    reg_time: float = 1e-4,
    dx_min: float = DEFAULT_DX_MIN,
    min_strikes_per_expiry: int = 3,
    tol: float = DEFAULT_NA_TOL,
) -> CalibratedSurface:
    """Calibrate Convex Nonparametric Call Surface (CNCS) with Stage 1 feasibility / opt-in repair."""
    if interp not in ("bilinear_sqrt_T", "bilinear_T"):
        raise ValueError(f"unsupported interp={interp!r}; expected 'bilinear_sqrt_T' or 'bilinear_T'")
    if repair_metric not in ("spread_l1", "dollar_l1", "spread_linf"):
        raise ValueError(f"unsupported repair_metric={repair_metric!r}")

    val = _validate_and_normalize_bundle(bundle, min_strikes_per_expiry=min_strikes_per_expiry)
    hard_domain_reasons = {
        "unsupported_exercise", "discrete_dividend_rejected", "unknown_split_basis",
        "mixed_ticker", "mixed_date", "thin_expiry", "non_finite", "invalid_domain",
    }
    if not val["ok"]:
        reason = str(val["rejection_reason"])
        if reason in hard_domain_reasons or not repair:
            st = "rejected" if reason in hard_domain_reasons else "infeasible"
            return _make_rejected_surface(bundle, "CNCS", st, interp, reason, val["conflicts"], val["expiries"])

    expiries = val["expiries"]
    norm_quotes = val["normalized_quotes"]
    M = len(expiries)
    T_grid = np.array([float(e["T_years"]) for e in expiries], dtype=np.float64)
    x_grid, per_slice_support, common_span = build_common_strike_mesh(norm_quotes, M, dx_min=dx_min)
    N = int(x_grid.shape[0])
    n_vars = M * N
    Q = len(norm_quotes)

    E = build_quote_interpolation_matrix(norm_quotes, x_grid, M)
    A_na, b_na, na_meta = build_no_arbitrage_constraints(x_grid, T_grid)
    c_bid = np.array([float(q["c_bid"]) for q in norm_quotes], dtype=np.float64)
    c_ask = np.array([float(q["c_ask"]) for q in norm_quotes], dtype=np.float64)
    c_slater = _flat_bsm_slater_grid(x_grid, T_grid, sigma=0.30)

    # Stage 1: Exact feasibility LP  min t  s.t. A_na c <= b_na, E c - t <= c_ask, -E c - t <= -c_bid, -t <= 0
    m_na = A_na.shape[0]
    A_p1 = np.zeros((m_na + 2 * Q + 1, n_vars + 1), dtype=np.float64)
    b_p1 = np.zeros(m_na + 2 * Q + 1, dtype=np.float64)
    A_p1[:m_na, :n_vars] = A_na
    b_p1[:m_na] = b_na
    A_p1[m_na:m_na + Q, :n_vars] = E
    A_p1[m_na:m_na + Q, n_vars] = -1.0
    b_p1[m_na:m_na + Q] = c_ask
    A_p1[m_na + Q:m_na + 2 * Q, :n_vars] = -E
    A_p1[m_na + Q:m_na + 2 * Q, n_vars] = -1.0
    b_p1[m_na + Q:m_na + 2 * Q] = -c_bid
    A_p1[m_na + 2 * Q, n_vars] = -1.0
    b_p1[m_na + 2 * Q] = 0.0

    g_p1 = np.zeros(n_vars + 1, dtype=np.float64)
    g_p1[n_vars] = 1.0
    Ec0 = E @ c_slater
    t_init = max(0.0, float(np.max(Ec0 - c_ask)), float(np.max(c_bid - Ec0))) + 0.1
    z0_p1 = np.concatenate([c_slater, [t_init]])

    res_p1 = solve_lp_ipm(g_p1, A_p1, b_p1, x0=z0_p1, tol=min(tol, 1e-10), max_iter=120)
    if res_p1.status != "optimal" or res_p1.x is None or res_p1.y_ub is None:
        return _make_rejected_surface(
            bundle, "CNCS", "indeterminate_numerical", interp, "indeterminate_numerical",
            [{"type": "indeterminate_numerical", "solver_status": res_p1.status, "message": res_p1.message}],
            expiries,
            diagnostics={"stage1_solver": res_p1.status, "cond_est": res_p1.cond_est},
        )

    t_star = float(res_p1.x[n_vars])
    is_feasible = t_star <= max(tol * 10.0, 1e-9)

    if not is_feasible and not repair:
        # Build normalized Farkas witness from Stage 1 dual multipliers
        y_raw = np.maximum(res_p1.y_ub[:m_na + 2 * Q], 0.0)
        y_sum = float(np.sum(y_raw))
        farkas_y = (y_raw / y_sum) if y_sum > 0.0 else None
        # For tiny systems, cross-check with Simplex for exact vertex Farkas certificate
        simplex_farkas_checked = False
        if n_vars <= 30 and (m_na + 2 * Q) <= 220:
            A_chk = np.vstack([A_na, E, -E])
            b_chk = np.concatenate([b_na, c_ask, -c_bid])
            spx_res = solve_lp_simplex(np.zeros(n_vars), A_chk, b_chk, tol=1e-10, max_iter=2000)
            if spx_res.status == "infeasible" and spx_res.farkas_y is not None:
                farkas_y = spx_res.farkas_y
                simplex_farkas_checked = True

        conflict_kind, witnesses = _classify_farkas_conflict(farkas_y, na_meta, norm_quotes, val["intervals_by_expiry_x"])
        return _make_rejected_surface(
            bundle, "CNCS", "infeasible", interp, conflict_kind, witnesses, expiries,
            diagnostics={
                "min_uniform_violation": t_star,
                "stage1_iterations": res_p1.iterations,
                "simplex_farkas_verified": simplex_farkas_checked,
                "farkas_norm_ATy": (
                    float(np.linalg.norm(np.vstack([A_na, E, -E]).T @ farkas_y, ord=np.inf))
                    if farkas_y is not None else None
                ),
                "farkas_bTy": (
                    float(np.concatenate([b_na, c_ask, -c_bid]) @ farkas_y)
                    if farkas_y is not None else None
                ),
            },
        )

    # Optional Stage 1 Repair (opt-in only!)
    repair_audit: Dict[str, Any] = {"applied": False, "metric": None}
    c_bid_eff = c_bid.copy()
    c_ask_eff = c_ask.copy()
    c_warm = res_p1.x[:n_vars].copy()

    if not is_feasible and repair:
        spreads = np.maximum(np.abs(c_ask - c_bid), 1e-4)
        dfs = np.array([float(q["DF"]) for q in norm_quotes], dtype=np.float64)
        if repair_metric == "spread_linf":
            # min t  s.t. A_na c <= b_na, E c - s_q t <= c_ask, -E c - s_q t <= -c_bid, -t <= 0
            A_rep = np.zeros((m_na + 2 * Q + 1, n_vars + 1), dtype=np.float64)
            b_rep = np.zeros(m_na + 2 * Q + 1, dtype=np.float64)
            A_rep[:m_na, :n_vars] = A_na
            b_rep[:m_na] = b_na
            A_rep[m_na:m_na + Q, :n_vars] = E
            A_rep[m_na:m_na + Q, n_vars] = -spreads
            b_rep[m_na:m_na + Q] = c_ask
            A_rep[m_na + Q:m_na + 2 * Q, :n_vars] = -E
            A_rep[m_na + Q:m_na + 2 * Q, n_vars] = -spreads
            b_rep[m_na + Q:m_na + 2 * Q] = -c_bid
            A_rep[m_na + 2 * Q, n_vars] = -1.0
            g_rep = np.zeros(n_vars + 1, dtype=np.float64)
            g_rep[n_vars] = 1.0
            t0_r = max(0.0, float(np.max((Ec0 - c_ask) / spreads)), float(np.max((c_bid - Ec0) / spreads))) + 0.5
            res_rep = solve_lp_ipm(g_rep, A_rep, b_rep, x0=np.concatenate([c_slater, [t0_r]]), tol=1e-8, max_iter=150)
            if res_rep.status != "optimal" or res_rep.x is None:
                return _make_rejected_surface(
                    bundle, "CNCS", "indeterminate_numerical", interp, "indeterminate_numerical",
                    [{"type": "repair_solver_failed", "status": res_rep.status, "message": res_rep.message}],
                    expiries,
                )
            c_rep = res_rep.x[:n_vars]
            t_rep = max(0.0, float(res_rep.x[n_vars]))
            u_plus = np.maximum(E @ c_rep - c_ask, 0.0)
            u_minus = np.maximum(c_bid - E @ c_rep, 0.0)
            rep_obj = t_rep
        else:
            # L1 repair: z = [c (n_vars), u_minus (Q), u_plus (Q)]
            # Rescale objective weights by median so g_rep is O(1) (invariant minimizer!)
            w_rep_raw = (1.0 / spreads) if repair_metric == "spread_l1" else dfs
            w_scale = max(float(np.median(w_rep_raw)), 1e-12) if w_rep_raw.size > 0 else 1.0
            w_rep_scaled = w_rep_raw / w_scale
            n_rep = n_vars + 2 * Q
            A_rep = np.zeros((m_na + 4 * Q, n_rep), dtype=np.float64)
            b_rep = np.zeros(m_na + 4 * Q, dtype=np.float64)
            A_rep[:m_na, :n_vars] = A_na
            b_rep[:m_na] = b_na
            idx_q = np.arange(Q)
            # E c - u_plus <= c_ask
            A_rep[m_na:m_na + Q, :n_vars] = E
            A_rep[m_na + idx_q, n_vars + Q + idx_q] = -1.0
            b_rep[m_na:m_na + Q] = c_ask
            # -E c - u_minus <= -c_bid
            A_rep[m_na + Q:m_na + 2 * Q, :n_vars] = -E
            A_rep[m_na + Q + idx_q, n_vars + idx_q] = -1.0
            b_rep[m_na + Q:m_na + 2 * Q] = -c_bid
            # -u_minus <= 0, -u_plus <= 0
            A_rep[m_na + 2 * Q + idx_q, n_vars + idx_q] = -1.0
            A_rep[m_na + 3 * Q + idx_q, n_vars + Q + idx_q] = -1.0

            g_rep = np.zeros(n_rep, dtype=np.float64)
            g_rep[n_vars:n_vars + Q] = w_rep_scaled
            g_rep[n_vars + Q:] = w_rep_scaled
            u_p0 = np.maximum(Ec0 - c_ask, 0.0) + 0.05
            u_m0 = np.maximum(c_bid - Ec0, 0.0) + 0.05
            res_rep = solve_lp_ipm(g_rep, A_rep, b_rep, x0=np.concatenate([c_slater, u_m0, u_p0]), tol=1e-8, max_iter=150)
            if res_rep.status != "optimal" or res_rep.x is None:
                return _make_rejected_surface(
                    bundle, "CNCS", "indeterminate_numerical", interp, "indeterminate_numerical",
                    [{"type": "repair_solver_failed", "status": res_rep.status, "message": res_rep.message}],
                    expiries,
                )
            c_rep = res_rep.x[:n_vars]
            u_minus = np.maximum(res_rep.x[n_vars:n_vars + Q], 0.0)
            u_plus = np.maximum(res_rep.x[n_vars + Q:], 0.0)
            rep_obj = float(np.dot(w_rep_raw, u_minus + u_plus))

        c_bid_eff = c_bid - u_minus - 1e-10
        c_ask_eff = c_ask + u_plus + 1e-10
        c_warm = c_rep.copy()

        adjusted_quotes: List[Dict[str, Any]] = []
        for qi, q in enumerate(norm_quotes):
            dm = float(u_minus[qi])
            dp = float(u_plus[qi])
            if dm > 1e-9 or dp > 1e-9:
                dist_norm = max(dm, dp)
                adjusted_quotes.append({
                    "quote_id": q["quote_id"],
                    "expiry_date": q["expiry_date"],
                    "x": float(q["x"]),
                    "orig_c_bid": float(q["c_bid"]),
                    "orig_c_ask": float(q["c_ask"]),
                    "u_minus": dm,
                    "u_plus": dp,
                    "norm_distance": dist_norm,
                    "usd_distance": dist_norm * float(q["DF"]),
                    "spread_distance": dist_norm / max(float(q["c_spread"]), 1e-6),
                })

        repair_audit = {
            "applied": True,
            "metric": repair_metric,
            "objective": float(rep_obj),
            "n_adjusted_quotes": len(adjusted_quotes),
            "max_norm_adjustment": float(np.max(np.maximum(u_minus, u_plus))) if Q > 0 else 0.0,
            "max_usd_adjustment": float(np.max(np.maximum(u_minus, u_plus) * dfs)) if Q > 0 else 0.0,
            "total_usd_adjustment": float(np.sum((u_minus + u_plus) * dfs)),
            "solver_status": res_rep.status,
            "solver_primal_res": res_rep.primal_res,
            "solver_dual_res": res_rep.dual_res,
            "solver_comp_gap": res_rep.comp_gap,
            "adjusted_quotes": adjusted_quotes[:50],
        }

    # Stage 2: Strictly convex QP smoothness objective inside feasible (or minimally widened) polytope
    A_qp = np.vstack([A_na, E, -E])
    b_qp = np.concatenate([b_na, c_ask_eff, -c_bid_eff])
    H, g = _build_qp_smoothness_objective(E, norm_quotes, x_grid, T_grid, reg_strike, reg_time, c_slater)

    res_qp = solve_qp_ipm(H, g, A_qp, b_qp, x0=c_warm, tol=1e-9, max_iter=120)
    if res_qp.status == "optimal" and res_qp.x is not None:
        c_opt = res_qp.x.copy()
        stage2_status = "optimal"
    else:
        # Honest fallback: check if Stage 1 feasible point itself passes strict audit (still disclose stage2 status)
        c_opt = c_warm.copy()
        stage2_status = res_qp.status

    c_grid = c_opt.reshape((M, N))
    na_audit = audit_normalized_call_grid(x_grid, T_grid, c_grid, tol=tol)

    # Binding constraints summary (slacks <= 1e-6)
    slacks_qp = b_qp - A_qp @ c_opt
    n_binding_na = int(np.sum(slacks_qp[:m_na] <= 1e-6))
    n_binding_quotes = int(np.sum(slacks_qp[m_na:] <= 1e-6))

    # Build support metadata
    support = {
        "T_min": float(T_grid[0]),
        "T_max": float(T_grid[-1]),
        "x_mesh_min": float(x_grid[0]),
        "x_mesh_max": float(x_grid[-1]),
        "common_x_min": float(common_span[0]),
        "common_x_max": float(common_span[1]),
        "per_expiry_x_bounds": {
            expiries[m]["expiry_date"]: [float(per_slice_support[m][0]), float(per_slice_support[m][1])]
            for m in range(M)
        },
        "finite_domain_tail_caveat": (
            "Static no-arbitrage is certified on [0, x_mesh_max] x [T_min, T_max] via left anchor (0, 1); "
            "right tail x > x_mesh_max is uncertified and abstained."
        ),
    }

    # Store compact polytope quote constraints in model_params so query_surface & book_lp_bounds work on serialized surfaces!
    model_params = {
        "dx_min": float(dx_min),
        "reg_strike": float(reg_strike),
        "reg_time": float(reg_time),
        "polytope_quotes": [
            {
                "quote_id": q["quote_id"],
                "expiry_idx": int(q["expiry_idx"]),
                "x": _canon_float(q["x"]),
                "c_bid_eff": _canon_float(c_bid_eff[qi]),
                "c_ask_eff": _canon_float(c_ask_eff[qi]),
            }
            for qi, q in enumerate(norm_quotes)
        ],
    }

    # Evaluate quote fit against ORIGINAL quotes
    def _eval_c_grid_local(xq: float, Tq: float) -> Optional[float]:
        return _eval_cncs_grid(x_grid, T_grid, c_grid, xq, Tq, interp)

    q_audit = _audit_quotes_against_eval(norm_quotes, _eval_c_grid_local, tol=DEFAULT_QUOTE_TOL)

    final_status = "repaired" if repair_audit["applied"] else ("ok" if na_audit["ok"] else "indeterminate_numerical")
    if stage2_status != "optimal" and not na_audit["ok"]:
        final_status = "indeterminate_numerical"

    return CalibratedSurface(
        schema_version=SURFACE_SCHEMA_VERSION,
        surface_id=str(bundle["surface_id"]),
        model="CNCS",
        status=final_status,
        ticker=str(bundle["ticker"]),
        valuation_date=str(bundle["valuation_date"]),
        currency=str(bundle.get("currency", "USD")),
        day_count="ACT/365",
        exercise="european",
        dividend_model="continuous_yield",
        split_basis_status=str(bundle["split_basis_status"]),
        spot=float(bundle["spot"]),
        interpolation_method=interp,
        proof_level="analytical_cell_preserving_bilinear_cncs",
        repair_applied=bool(repair_audit["applied"]),
        qualifies_bid_ask=bool(na_audit["ok"] and q_audit["ok"]),
        expiries=tuple(expiries),
        x_grid=tuple(_canon_float(v) for v in x_grid),
        c_grid=tuple(tuple(_canon_float(v) for v in row) for row in c_grid),
        support=support,
        model_params=model_params,
        no_arbitrage_audit=na_audit,
        quote_fit_audit=q_audit,
        repair_audit=repair_audit,
        diagnostics={
            "stage1_status": res_p1.status,
            "stage1_min_violation": t_star,
            "stage1_iterations": res_p1.iterations,
            "stage2_status": stage2_status,
            "stage2_iterations": res_qp.iterations,
            "stage2_primal_res": res_qp.primal_res,
            "stage2_dual_res": res_qp.dual_res,
            "stage2_comp_gap": res_qp.comp_gap,
            "stage2_cond_est": res_qp.cond_est,
            "stage2_wall_seconds": res_qp.wall_seconds,
            "n_binding_na": n_binding_na,
            "n_binding_quotes": n_binding_quotes,
            "n_grid_vars": n_vars,
            "n_na_constraints": m_na,
        },
    )


# --------------------------------------------------------------------------------------
# Smooth Challenger: Gatheral & Jacquier (2014) Eq. (4.1) Modified Power-Law SSVI
# --------------------------------------------------------------------------------------
def ssvi_total_variance(k: float, theta: float, rho: float, eta: float, gamma: float) -> float:
    """Gatheral & Jacquier (2014) Eq. (4.1) modified power-law SSVI total variance ``w(k, theta)``."""
    phi = eta / ((theta ** gamma) * ((1.0 + theta) ** (1.0 - gamma)))
    pk = phi * k
    return float(0.5 * theta * (1.0 + rho * pk + math.sqrt((pk + rho) ** 2 + max(1.0 - rho * rho, 0.0))))


def _nelder_mead_bounded(
    fn: Callable[[np.ndarray], float],
    x0: np.ndarray,
    step: np.ndarray,
    max_evals: int = 1200,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, float, int]:
    """Deterministic pure-NumPy Nelder-Mead optimizer with strict evaluation budget."""
    d = x0.shape[0]
    simplex = np.zeros((d + 1, d), dtype=np.float64)
    simplex[0] = x0
    for i in range(d):
        v = x0.copy()
        v[i] += step[i]
        simplex[i + 1] = v
    fvals = np.array([fn(simplex[i]) for i in range(d + 1)], dtype=np.float64)
    evals = d + 1

    while evals < max_evals:
        order = np.argsort(fvals)
        simplex = simplex[order]
        fvals = fvals[order]
        if (fvals[-1] - fvals[0]) <= tol * max(1.0, abs(fvals[0])):
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = fn(xr)
        evals += 1
        if fvals[0] <= fr < fvals[-2]:
            simplex[-1] = xr
            fvals[-1] = fr
        elif fr < fvals[0]:
            if evals < max_evals:
                xe = centroid + 2.0 * (xr - centroid)
                fe = fn(xe)
                evals += 1
                if fe < fr:
                    simplex[-1] = xe
                    fvals[-1] = fe
                else:
                    simplex[-1] = xr
                    fvals[-1] = fr
            else:
                simplex[-1] = xr
                fvals[-1] = fr
        else:
            if evals >= max_evals:
                break
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = fn(xc)
            evals += 1
            if fc < fvals[-1]:
                simplex[-1] = xc
                fvals[-1] = fc
            else:
                for i in range(1, d + 1):
                    if evals >= max_evals:
                        break
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    fvals[i] = fn(simplex[i])
                    evals += 1

    best = int(np.argmin(fvals))
    return simplex[best].copy(), float(fvals[best]), evals


def calibrate_ssvi(
    bundle: Mapping[str, Any],
    enforce_theorem41_42: bool = True,
    dx_min: float = DEFAULT_DX_MIN,
    min_strikes_per_expiry: int = 3,
    tol: float = DEFAULT_NA_TOL,
) -> CalibratedSurface:
    """Calibrate Gatheral & Jacquier (2014) Eq. (4.1) modified power-law SSVI challenger."""
    val = _validate_and_normalize_bundle(bundle, min_strikes_per_expiry=min_strikes_per_expiry)
    if not val["ok"]:
        reason = str(val["rejection_reason"])
        st = "rejected" if reason in {
            "unsupported_exercise", "discrete_dividend_rejected", "unknown_split_basis",
            "mixed_ticker", "mixed_date", "thin_expiry", "non_finite", "invalid_domain",
        } else "infeasible"
        return _make_rejected_surface(bundle, "SSVI", st, "ssvi_linear_theta_T", reason, val["conflicts"], val["expiries"])

    expiries = val["expiries"]
    norm_quotes = val["normalized_quotes"]
    M = len(expiries)
    T_grid = np.array([float(e["T_years"]) for e in expiries], dtype=np.float64)
    x_grid, per_slice_support, common_span = build_common_strike_mesh(norm_quotes, M, dx_min=dx_min)
    N = int(x_grid.shape[0])

    # Extract ATM total variance estimates per expiry for initialization
    theta_init = np.zeros(M, dtype=np.float64)
    q_by_m: Dict[int, List[Dict[str, Any]]] = {m: [] for m in range(M)}
    for q in norm_quotes:
        q_by_m[int(q["expiry_idx"])].append(q)

    for m in range(M):
        qs = q_by_m[m]
        best_q = min(qs, key=lambda r: abs(math.log(max(float(r["x"]), 1e-8))))
        iv_est, _ = _invert_norm_call_iv(float(best_q["x"]), float(T_grid[m]), float(best_q["c_mid"]))
        sig0 = iv_est if iv_est is not None else 0.25
        theta_init[m] = max(sig0 * sig0 * float(T_grid[m]), 1e-5)
    # Enforce monotone non-decreasing initialization
    for m in range(1, M):
        theta_init[m] = max(theta_init[m], theta_init[m - 1] + 1e-5)

    # Parameterization: u = [atanh(rho/0.98), log_eta_frac, log(theta_0), log(dtheta_1), ..., log(dtheta_{M-1})]
    # Enforcing gamma = 0.5 and eta = frac * 2.0 / (1 + |rho|) with frac in (0, 0.999] guarantees Theorem 4.1 & 4.2!
    gamma_val = 0.5
    q_m = np.array([int(q["expiry_idx"]) for q in norm_quotes], dtype=np.int64)
    q_x = np.array([float(q["x"]) for q in norm_quotes], dtype=np.float64)
    q_k = np.log(q_x)
    q_T = np.array([float(q["T_years"]) for q in norm_quotes], dtype=np.float64)
    q_mid = np.array([float(q["c_mid"]) for q in norm_quotes], dtype=np.float64)
    q_bid = np.array([float(q["c_bid"]) for q in norm_quotes], dtype=np.float64)
    q_ask = np.array([float(q["c_ask"]) for q in norm_quotes], dtype=np.float64)
    q_spr = np.maximum(q_ask - q_bid, 1e-4)

    def _unpack(u: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
        rho = 0.98 * math.tanh(float(u[0]))
        eta_max = (2.0 / (1.0 + abs(rho))) * (1.0 - 1e-6) if enforce_theorem41_42 else 5.0
        eta_frac = 1.0 / (1.0 + math.exp(-float(np.clip(u[1], -15.0, 15.0))))
        eta = max(1e-4, eta_frac * eta_max)
        thetas = np.zeros(M, dtype=np.float64)
        thetas[0] = math.exp(float(np.clip(u[2], -12.0, 3.0)))
        for m_i in range(1, M):
            thetas[m_i] = thetas[m_i - 1] + math.exp(float(np.clip(u[2 + m_i], -14.0, 3.0)))
        return rho, eta, gamma_val, thetas

    def _loss(u: np.ndarray) -> float:
        rho, eta, gam, thetas = _unpack(u)
        total = 0.0
        for qi in range(len(norm_quotes)):
            th = float(thetas[int(q_m[qi])])
            w = ssvi_total_variance(float(q_k[qi]), th, rho, eta, gam)
            sig = math.sqrt(max(w, 1e-14) / float(q_T[qi]))
            c_hat = bsm_norm_call(float(q_x[qi]), float(q_T[qi]), sig)
            # Mid error + strong hinge penalty outside bid-ask
            err_mid = (c_hat - float(q_mid[qi])) / float(q_spr[qi])
            miss = max(0.0, float(q_bid[qi]) - c_hat, c_hat - float(q_ask[qi])) / float(q_spr[qi])
            total += err_mid * err_mid + 25.0 * miss * miss
        return float(total / max(len(norm_quotes), 1))

    # Multi-start over skew rho in {-0.5, -0.2, 0.1}
    d_base = np.zeros(M, dtype=np.float64)
    d_base[0] = math.log(max(theta_init[0], 1e-5))
    for m_i in range(1, M):
        d_base[m_i] = math.log(max(theta_init[m_i] - theta_init[m_i - 1], 1e-5))

    best_u = None
    best_f = float("inf")
    total_evals = 0
    for rho0 in (-0.5, -0.2, 0.1):
        u0 = np.concatenate([[math.atanh(rho0 / 0.98), 0.0], d_base])
        step = np.full(u0.shape[0], 0.25, dtype=np.float64)
        u_opt, f_opt, ev = _nelder_mead_bounded(_loss, u0, step, max_evals=800 + 80 * M, tol=1e-10)
        total_evals += ev
        if f_opt < best_f:
            best_f = f_opt
            best_u = u_opt

    assert best_u is not None
    rho, eta, gam, thetas = _unpack(best_u)

    def _eval_ssvi_c(xq: float, Tq: float) -> Optional[float]:
        if xq <= 0.0 or Tq < T_grid[0] - 1e-12 or Tq > T_grid[-1] + 1e-12:
            return None
        th = float(np.interp(Tq, T_grid, thetas))
        w = ssvi_total_variance(math.log(xq), th, rho, eta, gam)
        if not math.isfinite(w) or w <= 0.0:
            return None
        return bsm_norm_call(xq, Tq, math.sqrt(w / Tq))

    c_grid = np.zeros((M, N), dtype=np.float64)
    for m_i in range(M):
        for j_i in range(N):
            val_c = _eval_ssvi_c(float(x_grid[j_i]), float(T_grid[m_i]))
            c_grid[m_i, j_i] = 0.0 if val_c is None else float(val_c)

    na_knot = audit_normalized_call_grid(x_grid, T_grid, c_grid, tol=tol)
    # Dense-grid check across interpolated maturities
    T_dense = np.linspace(float(T_grid[0]), float(T_grid[-1]), max(2 * M + 1, 9))
    x_dense = np.linspace(float(x_grid[0]), float(x_grid[-1]), max(2 * N + 1, 25))
    c_dense = np.zeros((T_dense.shape[0], x_dense.shape[0]), dtype=np.float64)
    for m_i in range(T_dense.shape[0]):
        for j_i in range(x_dense.shape[0]):
            v = _eval_ssvi_c(float(x_dense[j_i]), float(T_dense[m_i]))
            c_dense[m_i, j_i] = 0.0 if v is None else float(v)
    na_dense = audit_normalized_call_grid(x_dense, T_dense, c_dense, tol=tol)
    q_audit = _audit_quotes_against_eval(norm_quotes, _eval_ssvi_c, tol=DEFAULT_QUOTE_TOL)

    thm_ok = (gam <= 0.5 + 1e-12) and (eta * (1.0 + abs(rho)) <= 2.0 + 1e-9) and bool(np.all(np.diff(thetas) >= -1e-12))
    proof_level = "analytical_sufficient_theorem41_42" if (thm_ok and abs(gam - 0.5) <= 1e-12) else "dense_grid_audited_only"

    support = {
        "T_min": float(T_grid[0]),
        "T_max": float(T_grid[-1]),
        "x_mesh_min": float(x_grid[0]),
        "x_mesh_max": float(x_grid[-1]),
        "common_x_min": float(common_span[0]),
        "common_x_max": float(common_span[1]),
        "per_expiry_x_bounds": {
            expiries[m]["expiry_date"]: [float(per_slice_support[m][0]), float(per_slice_support[m][1])]
            for m in range(M)
        },
    }

    return CalibratedSurface(
        schema_version=SURFACE_SCHEMA_VERSION,
        surface_id=str(bundle["surface_id"]),
        model="SSVI",
        status="ok" if (na_knot["ok"] and na_dense["ok"]) else "indeterminate_numerical",
        ticker=str(bundle["ticker"]),
        valuation_date=str(bundle["valuation_date"]),
        currency=str(bundle.get("currency", "USD")),
        day_count="ACT/365",
        exercise="european",
        dividend_model="continuous_yield",
        split_basis_status=str(bundle["split_basis_status"]),
        spot=float(bundle["spot"]),
        interpolation_method="ssvi_linear_theta_T",
        proof_level=proof_level,
        repair_applied=False,
        qualifies_bid_ask=bool(na_knot["ok"] and na_dense["ok"] and q_audit["ok"]),
        expiries=tuple(expiries),
        x_grid=tuple(_canon_float(v) for v in x_grid),
        c_grid=tuple(tuple(_canon_float(v) for v in row) for row in c_grid),
        support=support,
        model_params={
            "rho": _canon_float(rho),
            "eta": _canon_float(eta),
            "gamma": _canon_float(gam),
            "eta_one_plus_abs_rho": _canon_float(eta * (1.0 + abs(rho))),
            "theorem41_42_satisfied": bool(thm_ok),
            "thetas": [_canon_float(v) for v in thetas],
        },
        no_arbitrage_audit={"knot_audit": na_knot, "dense_audit": na_dense, "ok": bool(na_knot["ok"] and na_dense["ok"])},
        quote_fit_audit=q_audit,
        repair_audit={"applied": False},
        diagnostics={"loss": float(best_f), "n_evals": int(total_evals)},
    )


# --------------------------------------------------------------------------------------
# Unconstrained Baseline: OE-31 per-expiry fits + Linear Total-Variance in T
# --------------------------------------------------------------------------------------
def calibrate_oe31_baseline(
    bundle: Mapping[str, Any],
    pricer_bin: Optional[Path | str] = None,
    dx_min: float = DEFAULT_DX_MIN,
    min_strikes_per_expiry: int = 3,
    tol: float = DEFAULT_NA_TOL,
    slice_model: str = "QTV",
) -> CalibratedSurface:
    """Unconstrained baseline reusing read-only ``oe31_smile`` fits + linear ``w(k, T)`` in ``T``.

    Uses OE-31's primary ``QTV`` model (with ``FLAT`` fallback) by default per ``H-OE31-1``;
    set ``slice_model="SVI"`` to invoke ``oe31_smile.fit_svi`` on slices with ``>= 5`` strikes.
    """
    from . import oe31_smile as oe31  # read-only reuse; oe31_smile.py is never modified

    val = _validate_and_normalize_bundle(bundle, min_strikes_per_expiry=min_strikes_per_expiry)
    if not val["ok"]:
        reason = str(val["rejection_reason"])
        st = "rejected" if reason in {
            "unsupported_exercise", "discrete_dividend_rejected", "unknown_split_basis",
            "mixed_ticker", "mixed_date", "thin_expiry", "non_finite", "invalid_domain",
        } else "infeasible"
        return _make_rejected_surface(bundle, "OE31_LINEARTOTALVAR", st, "linear_total_var_T", reason, val["conflicts"], val["expiries"])

    expiries = val["expiries"]
    norm_quotes = val["normalized_quotes"]
    M = len(expiries)
    T_grid = np.array([float(e["T_years"]) for e in expiries], dtype=np.float64)
    x_grid, per_slice_support, common_span = build_common_strike_mesh(norm_quotes, M, dx_min=dx_min)
    N = int(x_grid.shape[0])

    # Fit each expiry independently using oe31_smile.fit_flat / fit_qtv / fit_svi
    slice_fits: List[Dict[str, Any]] = []
    for m in range(M):
        T_m = float(T_grid[m])
        F_m = float(expiries[m]["F"])
        qs_m = [q for q in norm_quotes if int(q["expiry_idx"]) == m]
        # Aggregate by unique strike
        by_x: Dict[float, List[Dict[str, Any]]] = {}
        for q in qs_m:
            by_x.setdefault(round(float(q["x"]), 10), []).append(q)
        ks_list, sigs_list, wts_list, strikes_list = [], [], [], []
        for _, grp in sorted(by_x.items()):
            x_v = float(grp[0]["x"])
            c_m = float(np.mean([g["c_mid"] for g in grp]))
            c_b = float(max(g["c_bid"] for g in grp))
            c_a = float(min(g["c_ask"] for g in grp))
            iv_m, _ = _invert_norm_call_iv(x_v, T_m, c_m)
            if iv_m is None:
                continue
            iv_b, _ = _invert_norm_call_iv(x_v, T_m, max(c_b, max(1.0 - x_v, 0.0) + 1e-10))
            iv_a, _ = _invert_norm_call_iv(x_v, T_m, min(c_a, 1.0 - 1e-10))
            iv_w = abs((iv_a or iv_m) - (iv_b or iv_m))
            ks_list.append(math.log(x_v))
            sigs_list.append(iv_m)
            wts_list.append(1.0 / max(iv_w * iv_w, 1e-4))
            strikes_list.append(x_v * F_m)

        k_arr = np.array(ks_list, dtype=np.float64)
        sig_arr = np.array(sigs_list, dtype=np.float64)
        w_arr = np.array(wts_list, dtype=np.float64)
        st_arr = np.array(strikes_list, dtype=np.float64)

        if k_arr.size >= 1:
            f_res = oe31.fit_flat(st_arr, F_m, sig_arr, sig_arr)
            q_res = oe31.fit_qtv(k_arr, sig_arr, w_arr, T_m) if k_arr.size >= 3 else {"ok": False}
            s_res = (
                oe31.fit_svi(k_arr, sig_arr, w_arr, T_m)
                if (slice_model.upper() == "SVI" and k_arr.size >= 5)
                else {"ok": False}
            )
        else:
            f_res = {"ok": True, "sigma_atm": 0.25}
            q_res = {"ok": False}
            s_res = {"ok": False}

        if s_res.get("ok"):
            fit_rec = {
                "expiry_date": expiries[m]["expiry_date"],
                "model": "SVI",
                "svi_params": {k: float(s_res[k]) for k in ("a", "b", "rho", "m", "sigma")},
            }
        elif q_res.get("ok"):
            fit_rec = {
                "expiry_date": expiries[m]["expiry_date"],
                "model": "QTV",
                "qtv_params": {k: float(q_res[k]) for k in ("c0", "c1", "c2")},
            }
        else:
            fit_rec = {
                "expiry_date": expiries[m]["expiry_date"],
                "model": "FLAT",
                "flat_sigma": float(f_res["sigma_atm"]) if f_res.get("ok") else 0.25,
            }
        slice_fits.append(fit_rec)

    def _eval_slice_w(m_i: int, kv: float) -> float:
        fr = slice_fits[m_i]
        if fr["model"] == "SVI":
            p = fr["svi_params"]
            dk = kv - p["m"]
            return float(p["a"] + p["b"] * (p["rho"] * dk + math.sqrt(dk * dk + p["sigma"] ** 2)))
        if fr["model"] == "QTV":
            p = fr["qtv_params"]
            return float(p["c0"] + p["c1"] * kv + p["c2"] * kv * kv)
        sig_f = float(fr["flat_sigma"])
        return float(sig_f * sig_f * float(T_grid[m_i]))

    def _eval_oe31_c(xq: float, Tq: float) -> Optional[float]:
        if xq <= 0.0 or Tq < T_grid[0] - 1e-12 or Tq > T_grid[-1] + 1e-12:
            return None
        kv = math.log(xq)
        m_hi = int(np.searchsorted(T_grid, Tq, side="left"))
        if m_hi == 0:
            w = _eval_slice_w(0, kv)
        elif m_hi >= M:
            w = _eval_slice_w(M - 1, kv)
        elif abs(Tq - float(T_grid[m_hi])) <= 1e-12:
            w = _eval_slice_w(m_hi, kv)
        else:
            m_lo = m_hi - 1
            alpha = (Tq - float(T_grid[m_lo])) / float(T_grid[m_hi] - T_grid[m_lo])
            w = (1.0 - alpha) * _eval_slice_w(m_lo, kv) + alpha * _eval_slice_w(m_hi, kv)
        if not math.isfinite(w) or w <= 0.0:
            return None
        return bsm_norm_call(xq, Tq, math.sqrt(w / Tq))

    c_grid = np.zeros((M, N), dtype=np.float64)
    for m_i in range(M):
        for j_i in range(N):
            v = _eval_oe31_c(float(x_grid[j_i]), float(T_grid[m_i]))
            c_grid[m_i, j_i] = 0.0 if v is None else float(v)

    na_knot = audit_normalized_call_grid(x_grid, T_grid, c_grid, tol=tol)
    T_dense = np.linspace(float(T_grid[0]), float(T_grid[-1]), max(2 * M + 1, 9))
    x_dense = np.linspace(float(x_grid[0]), float(x_grid[-1]), max(2 * N + 1, 25))
    c_dense = np.zeros((T_dense.shape[0], x_dense.shape[0]), dtype=np.float64)
    for m_i in range(T_dense.shape[0]):
        for j_i in range(x_dense.shape[0]):
            v = _eval_oe31_c(float(x_dense[j_i]), float(T_dense[m_i]))
            c_dense[m_i, j_i] = 0.0 if v is None else float(v)
    na_dense = audit_normalized_call_grid(x_dense, T_dense, c_dense, tol=tol)
    q_audit = _audit_quotes_against_eval(norm_quotes, _eval_oe31_c, tol=DEFAULT_QUOTE_TOL)

    support = {
        "T_min": float(T_grid[0]),
        "T_max": float(T_grid[-1]),
        "x_mesh_min": float(x_grid[0]),
        "x_mesh_max": float(x_grid[-1]),
        "common_x_min": float(common_span[0]),
        "common_x_max": float(common_span[1]),
        "per_expiry_x_bounds": {
            expiries[m]["expiry_date"]: [float(per_slice_support[m][0]), float(per_slice_support[m][1])]
            for m in range(M)
        },
    }

    return CalibratedSurface(
        schema_version=SURFACE_SCHEMA_VERSION,
        surface_id=str(bundle["surface_id"]),
        model="OE31_LINEARTOTALVAR",
        status="ok",
        ticker=str(bundle["ticker"]),
        valuation_date=str(bundle["valuation_date"]),
        currency=str(bundle.get("currency", "USD")),
        day_count="ACT/365",
        exercise="european",
        dividend_model="continuous_yield",
        split_basis_status=str(bundle["split_basis_status"]),
        spot=float(bundle["spot"]),
        interpolation_method="linear_total_var_T",
        proof_level="unconstrained_baseline_dense_audited",
        repair_applied=False,
        qualifies_bid_ask=bool(na_knot["ok"] and na_dense["ok"] and q_audit["ok"]),
        expiries=tuple(expiries),
        x_grid=tuple(_canon_float(v) for v in x_grid),
        c_grid=tuple(tuple(_canon_float(v) for v in row) for row in c_grid),
        support=support,
        model_params={"slice_fits": slice_fits},
        no_arbitrage_audit={"knot_audit": na_knot, "dense_audit": na_dense, "ok": bool(na_knot["ok"] and na_dense["ok"])},
        quote_fit_audit=q_audit,
        repair_audit={"applied": False},
        diagnostics={"n_slices": M},
    )


# --------------------------------------------------------------------------------------
# Surface Evaluation, Querying, Explanation & Book-Level Shared-Variable LP Bounds
# --------------------------------------------------------------------------------------
def _eval_cncs_grid(
    x_grid: np.ndarray,
    T_grid: np.ndarray,
    c_grid: np.ndarray,
    xq: float,
    Tq: float,
    interp: str,
) -> Optional[float]:
    """Evaluate bilinear ``sqrt(T)`` or ``T`` interpolation on ``[0, x_max] x [T_min, T_max]``."""
    M, N = c_grid.shape
    if xq < 0.0 or xq > float(x_grid[-1]) + 1e-12:
        return None
    if Tq < float(T_grid[0]) - 1e-12 or Tq > float(T_grid[-1]) + 1e-12:
        return None
    Tq_c = float(np.clip(Tq, T_grid[0], T_grid[-1]))
    xq_c = float(np.clip(xq, 0.0, x_grid[-1]))

    # Time weights
    tau_grid = np.sqrt(T_grid) if interp == "bilinear_sqrt_T" else T_grid
    tau_q = math.sqrt(Tq_c) if interp == "bilinear_sqrt_T" else Tq_c
    m_hi = int(np.searchsorted(T_grid, Tq_c, side="left"))
    if m_hi == 0:
        m_lo, m_hi_i, wt = 0, 0, 0.0
    elif m_hi >= M:
        m_lo, m_hi_i, wt = M - 1, M - 1, 0.0
    elif abs(Tq_c - float(T_grid[m_hi])) <= 1e-12:
        m_lo, m_hi_i, wt = m_hi, m_hi, 0.0
    else:
        m_lo = m_hi - 1
        m_hi_i = m_hi
        wt = (tau_q - float(tau_grid[m_lo])) / float(tau_grid[m_hi_i] - tau_grid[m_lo])

    def _interp_x_at_m(m_idx: int) -> float:
        if xq_c <= float(x_grid[0]):
            # Left anchor (0, 1.0) -> (x_grid[0], c_grid[m_idx, 0])
            ax = xq_c / float(x_grid[0])
            return (1.0 - ax) * 1.0 + ax * float(c_grid[m_idx, 0])
        j = int(np.searchsorted(x_grid, xq_c, side="right")) - 1
        j = max(0, min(N - 2, j))
        ax = (xq_c - float(x_grid[j])) / float(x_grid[j + 1] - x_grid[j])
        return (1.0 - ax) * float(c_grid[m_idx, j]) + ax * float(c_grid[m_idx, j + 1])

    c_lo = _interp_x_at_m(m_lo)
    if m_lo == m_hi_i:
        return float(c_lo)
    c_hi = _interp_x_at_m(m_hi_i)
    return float((1.0 - wt) * c_lo + wt * c_hi)


def _cncs_query_linear_functional(
    x_grid: np.ndarray,
    T_grid: np.ndarray,
    xq: float,
    Tq: float,
    interp: str,
) -> Tuple[np.ndarray, float]:
    """Return ``(a_vec, const)`` such that ``c_interp(xq, Tq) = a_vec @ c_flat + const``."""
    M = int(T_grid.shape[0])
    N = int(x_grid.shape[0])
    a = np.zeros(M * N, dtype=np.float64)
    const = 0.0
    Tq_c = float(np.clip(Tq, T_grid[0], T_grid[-1]))
    xq_c = float(np.clip(xq, 0.0, x_grid[-1]))

    tau_grid = np.sqrt(T_grid) if interp == "bilinear_sqrt_T" else T_grid
    tau_q = math.sqrt(Tq_c) if interp == "bilinear_sqrt_T" else Tq_c
    m_hi = int(np.searchsorted(T_grid, Tq_c, side="left"))
    if m_hi == 0:
        t_terms = [(0, 1.0)]
    elif m_hi >= M:
        t_terms = [(M - 1, 1.0)]
    elif abs(Tq_c - float(T_grid[m_hi])) <= 1e-12:
        t_terms = [(m_hi, 1.0)]
    else:
        m_lo = m_hi - 1
        wt = (tau_q - float(tau_grid[m_lo])) / float(tau_grid[m_hi] - tau_grid[m_lo])
        t_terms = [(m_lo, 1.0 - wt), (m_hi, wt)]

    for m_idx, w_m in t_terms:
        if xq_c <= float(x_grid[0]):
            ax = xq_c / float(x_grid[0])
            const += w_m * (1.0 - ax)
            a[m_idx * N + 0] += w_m * ax
        else:
            j = int(np.searchsorted(x_grid, xq_c, side="right")) - 1
            j = max(0, min(N - 2, j))
            ax = (xq_c - float(x_grid[j])) / float(x_grid[j + 1] - x_grid[j])
            a[m_idx * N + j] += w_m * (1.0 - ax)
            a[m_idx * N + j + 1] += w_m * ax
    return a, float(const)


def _interpolate_carry(surface: CalibratedSurface, Tq: float) -> Tuple[float, float, float, float, Tuple[str, ...]]:
    """Interpolate ``(rate, dividend, D, F, bracketing_expiry_dates)`` at maturity ``Tq``."""
    exps = surface.expiries
    T_grid = np.array([float(e["T_years"]) for e in exps], dtype=np.float64)
    M = len(exps)
    m_hi = int(np.searchsorted(T_grid, Tq, side="left"))
    if m_hi == 0:
        e0 = exps[0]
        return float(e0["rate"]), float(e0["dividend"]), float(e0["D"]), float(e0["F"]), (str(e0["expiry_date"]),)
    if m_hi >= M:
        e1 = exps[-1]
        return float(e1["rate"]), float(e1["dividend"]), float(e1["D"]), float(e1["F"]), (str(e1["expiry_date"]),)
    if abs(Tq - float(T_grid[m_hi])) <= 1e-12:
        em = exps[m_hi]
        return float(em["rate"]), float(em["dividend"]), float(em["D"]), float(em["F"]), (str(em["expiry_date"]),)
    m_lo = m_hi - 1
    e_lo, e_hi = exps[m_lo], exps[m_hi]
    alpha = (Tq - float(e_lo["T_years"])) / float(e_hi["T_years"] - e_lo["T_years"])
    r_q = (1.0 - alpha) * float(e_lo["rate"]) + alpha * float(e_hi["rate"])
    q_q = (1.0 - alpha) * float(e_lo["dividend"]) + alpha * float(e_hi["dividend"])
    D_q = math.exp(-r_q * Tq)
    F_q = float(surface.spot) * math.exp((r_q - q_q) * Tq)
    return float(r_q), float(q_q), float(D_q), float(F_q), (str(e_lo["expiry_date"]), str(e_hi["expiry_date"]))


def _rebuild_cncs_polytope(surface: CalibratedSurface) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct ``(A_poly, b_poly, c_curr)`` for exact LP bounds on a CNCS surface."""
    x_grid = np.array(surface.x_grid, dtype=np.float64)
    T_grid = np.array([float(e["T_years"]) for e in surface.expiries], dtype=np.float64)
    c_curr = np.array(surface.c_grid, dtype=np.float64).ravel()
    M = int(T_grid.shape[0])
    A_na, b_na, _ = build_no_arbitrage_constraints(x_grid, T_grid)
    pq = surface.model_params.get("polytope_quotes", [])
    if not pq:
        return A_na, b_na, c_curr
    E = build_quote_interpolation_matrix(pq, x_grid, M)
    c_bid_eff = np.array([float(r["c_bid_eff"]) for r in pq], dtype=np.float64)
    c_ask_eff = np.array([float(r["c_ask_eff"]) for r in pq], dtype=np.float64)
    A_poly = np.vstack([A_na, E, -E])
    b_poly = np.concatenate([b_na, c_ask_eff, -c_bid_eff])
    return A_poly, b_poly, c_curr


def query_surface(
    surface: CalibratedSurface,
    strike_or_x: float,
    T: float,
    *,
    is_normalized_x: bool = False,
    option_type: str = "call",
    compute_bounds: bool = False,
    compute_iv: bool = False,
    pricer_bin: Optional[Path | str] = None,
    spot_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Query a calibrated multi-expiry surface with explicit support status, LP bounds, and IV audit."""
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if surface.status not in ("ok", "repaired") or len(surface.x_grid) == 0:
        return {
            "abstained": True,
            "domain_status": "surface_unusable",
            "reason": f"surface status={surface.status!r}",
            "price_usd": None,
            "c_norm": None,
            "x": None,
            "T": float(T),
            "D": None,
            "F": None,
            "in_rectangular_common_support": False,
            "bracketing_expiries": (),
            "c_lo": None,
            "c_hi": None,
            "price_lo_usd": None,
            "price_hi_usd": None,
            "iv_status": "unidentified",
            "iv": None,
        }

    x_grid = np.array(surface.x_grid, dtype=np.float64)
    T_grid = np.array([float(e["T_years"]) for e in surface.expiries], dtype=np.float64)
    if not _is_finite_number(strike_or_x) or not _is_finite_number(T) or float(strike_or_x) <= 0.0 or float(T) <= 0.0:
        return {
            "abstained": True,
            "domain_status": "outside_maturity_range" if (not _is_finite_number(T) or float(T) <= 0.0) else "outside_strike_mesh",
            "reason": "non-positive or non-finite strike/T",
            "price_usd": None, "c_norm": None, "x": None, "T": float(T) if _is_finite_number(T) else None,
            "D": None, "F": None, "in_rectangular_common_support": False, "bracketing_expiries": (),
            "c_lo": None, "c_hi": None, "price_lo_usd": None, "price_hi_usd": None,
            "iv_status": "unidentified", "iv": None,
        }

    Tq = float(T)
    if Tq < float(T_grid[0]) - 1e-12 or Tq > float(T_grid[-1]) + 1e-12:
        return {
            "abstained": True,
            "domain_status": "outside_maturity_range",
            "reason": f"T={Tq:.8g} outside calibrated range [{T_grid[0]:.8g}, {T_grid[-1]:.8g}]",
            "price_usd": None, "c_norm": None, "x": None, "T": Tq,
            "D": None, "F": None, "in_rectangular_common_support": False, "bracketing_expiries": (),
            "c_lo": None, "c_hi": None, "price_lo_usd": None, "price_hi_usd": None,
            "iv_status": "unidentified", "iv": None,
        }

    r_q, q_q, D_q, F_q, bracket_dates = _interpolate_carry(surface, Tq)
    if spot_override is not None:
        F_q = float(spot_override) * math.exp((r_q - q_q) * Tq)
    xq = float(strike_or_x) if is_normalized_x else float(strike_or_x) / F_q
    strike_val = xq * F_q

    if xq < float(x_grid[0]) - 1e-12 or xq > float(x_grid[-1]) + 1e-12:
        return {
            "abstained": True,
            "domain_status": "outside_strike_mesh",
            "reason": f"x={xq:.8g} outside certified strike mesh [{x_grid[0]:.8g}, {x_grid[-1]:.8g}]",
            "price_usd": None, "c_norm": None, "x": xq, "T": Tq,
            "D": D_q, "F": F_q, "in_rectangular_common_support": False,
            "bracketing_expiries": bracket_dates,
            "c_lo": None, "c_hi": None, "price_lo_usd": None, "price_hi_usd": None,
            "iv_status": "unidentified", "iv": None,
        }

    # Support classification
    per_bounds = surface.support.get("per_expiry_x_bounds", {})
    b_lo = max(float(per_bounds[d][0]) for d in bracket_dates if d in per_bounds) if per_bounds else float(x_grid[0])
    b_hi = min(float(per_bounds[d][1]) for d in bracket_dates if d in per_bounds) if per_bounds else float(x_grid[-1])
    in_bracket = (b_lo - 1e-12 <= xq <= b_hi + 1e-12)
    c_lo_rect = float(surface.support.get("common_x_min", x_grid[0]))
    c_hi_rect = float(surface.support.get("common_x_max", x_grid[-1]))
    in_rect = (c_lo_rect - 1e-12 <= xq <= c_hi_rect + 1e-12)
    domain_status = "in_common_support" if in_bracket else "outside_bracket_support"

    # Evaluate normalized call c_norm
    if surface.model == "CNCS":
        c_grid = np.array(surface.c_grid, dtype=np.float64)
        c_norm = _eval_cncs_grid(x_grid, T_grid, c_grid, xq, Tq, surface.interpolation_method)
    elif surface.model == "SSVI":
        mp = surface.model_params
        th = float(np.interp(Tq, T_grid, np.array(mp["thetas"], dtype=np.float64)))
        w = ssvi_total_variance(math.log(xq), th, float(mp["rho"]), float(mp["eta"]), float(mp["gamma"]))
        c_norm = bsm_norm_call(xq, Tq, math.sqrt(w / Tq)) if (math.isfinite(w) and w > 0.0) else None
    else:
        # OE31_LINEARTOTALVAR
        sf = surface.model_params["slice_fits"]
        kv = math.log(xq)

        def _w_m(m_idx: int) -> float:
            fr = sf[m_idx]
            if fr["model"] == "SVI":
                p = fr["svi_params"]
                dk = kv - p["m"]
                return float(p["a"] + p["b"] * (p["rho"] * dk + math.sqrt(dk * dk + p["sigma"] ** 2)))
            if fr["model"] == "QTV":
                p = fr["qtv_params"]
                return float(p["c0"] + p["c1"] * kv + p["c2"] * kv * kv)
            sig_f = float(fr["flat_sigma"])
            return float(sig_f * sig_f * float(T_grid[m_idx]))

        m_hi = int(np.searchsorted(T_grid, Tq, side="left"))
        if m_hi == 0:
            w = _w_m(0)
        elif m_hi >= len(sf):
            w = _w_m(len(sf) - 1)
        elif abs(Tq - float(T_grid[m_hi])) <= 1e-12:
            w = _w_m(m_hi)
        else:
            m_lo = m_hi - 1
            al = (Tq - float(T_grid[m_lo])) / float(T_grid[m_hi] - T_grid[m_lo])
            w = (1.0 - al) * _w_m(m_lo) + al * _w_m(m_hi)
        c_norm = bsm_norm_call(xq, Tq, math.sqrt(w / Tq)) if (math.isfinite(w) and w > 0.0) else None

    if c_norm is None or not math.isfinite(c_norm):
        return {
            "abstained": True,
            "domain_status": "unusable_surface_value",
            "reason": "non-positive or non-finite total variance",
            "price_usd": None, "c_norm": None, "x": xq, "T": Tq,
            "D": D_q, "F": F_q, "in_rectangular_common_support": in_rect,
            "bracketing_expiries": bracket_dates,
            "c_lo": None, "c_hi": None, "price_lo_usd": None, "price_hi_usd": None,
            "iv_status": "unidentified", "iv": None,
        }

    DF = D_q * F_q
    price_usd = float(DF * c_norm) if option_type == "call" else float(DF * (c_norm - 1.0 + xq))

    c_lo: Optional[float] = None
    c_hi: Optional[float] = None
    p_lo: Optional[float] = None
    p_hi: Optional[float] = None
    if compute_bounds and surface.model == "CNCS":
        A_poly, b_poly, c_curr = _rebuild_cncs_polytope(surface)
        a_vec, const = _cncs_query_linear_functional(x_grid, T_grid, xq, Tq, surface.interpolation_method)
        r_min = solve_lp_ipm(a_vec, A_poly, b_poly, x0=c_curr, tol=1e-9, max_iter=120)
        r_max = solve_lp_ipm(-a_vec, A_poly, b_poly, x0=c_curr, tol=1e-9, max_iter=120)
        if r_min.status == "optimal" and r_min.obj is not None:
            c_lo = float(r_min.obj + const)
            p_lo = float(DF * c_lo) if option_type == "call" else float(DF * (c_lo - 1.0 + xq))
        if r_max.status == "optimal" and r_max.obj is not None:
            c_hi = float(-r_max.obj + const)
            p_hi = float(DF * c_hi) if option_type == "call" else float(DF * (c_hi - 1.0 + xq))

    iv_val: Optional[float] = None
    iv_status = "not_requested"
    if compute_iv:
        if pricer_bin is not None:
            from .pricer_bridge import BatchPricerBridge, iv_outcome, iv_request
            s_eff = float(spot_override) if spot_override is not None else float(surface.spot)
            req = iv_request("european", option_type, s_eff, strike_val, Tq, r_q, q_q, price_usd, diagnostics=True)
            resp = BatchPricerBridge(pricer_bin).run([req], raise_on_error=False)[0]
            out_iv = iv_outcome(resp)
            diag_iv = out_iv.get("diagnostics") or {}
            ident = str(diag_iv.get("identifiability", "unidentified" if out_iv["iv"] is None else "reliable"))
            if out_iv["iv"] is not None and ident in ("reliable", "weak"):
                iv_val = float(out_iv["iv"])
                iv_status = ident
            else:
                iv_val = None
                iv_status = "price_only"
        else:
            iv_est, st_iv = _invert_norm_call_iv(xq, Tq, c_norm)
            if iv_est is not None:
                iv_val = iv_est
                iv_status = st_iv
            else:
                iv_val = None
                iv_status = "price_only"

    return {
        "abstained": False,
        "domain_status": domain_status,
        "reason": "" if domain_status == "in_common_support" else f"x={xq:.6g} outside bracketing slice span [{b_lo:.6g}, {b_hi:.6g}]",
        "price_usd": price_usd,
        "c_norm": float(c_norm),
        "x": float(xq),
        "strike": float(strike_val),
        "T": Tq,
        "rate": r_q,
        "dividend": q_q,
        "D": D_q,
        "F": F_q,
        "in_rectangular_common_support": bool(in_rect),
        "bracketing_expiries": bracket_dates,
        "c_lo": c_lo,
        "c_hi": c_hi,
        "price_lo_usd": p_lo,
        "price_hi_usd": p_hi,
        "iv_status": iv_status,
        "iv": iv_val,
    }


def query_batch(
    surface: CalibratedSurface,
    queries: Sequence[Mapping[str, Any]],
    *,
    compute_bounds: bool = False,
    compute_iv: bool = False,
    pricer_bin: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Batch query a surface across multiple ``(strike|x, T, option_type)`` specs."""
    out: List[Dict[str, Any]] = []
    for q in queries:
        is_x = "x" in q and "strike" not in q
        val_sx = float(q["x"]) if is_x else float(q["strike"])
        res = query_surface(
            surface,
            val_sx,
            float(q["T"]),
            is_normalized_x=is_x,
            option_type=str(q.get("option_type", "call")),
            compute_bounds=compute_bounds,
            compute_iv=compute_iv,
            pricer_bin=pricer_bin,
        )
        if "query_id" in q:
            res["query_id"] = q["query_id"]
        out.append(res)
    return out


def explain_query(
    surface: CalibratedSurface,
    strike_or_x: float,
    T: float,
    *,
    is_normalized_x: bool = False,
    option_type: str = "call",
) -> Dict[str, Any]:
    """Return full provenance, interpolation weights, support status, and LP interval for a query."""
    res = query_surface(
        surface,
        strike_or_x,
        T,
        is_normalized_x=is_normalized_x,
        option_type=option_type,
        compute_bounds=(surface.model == "CNCS"),
        compute_iv=True,
    )
    res["surface_id"] = surface.surface_id
    res["surface_sha256"] = surface.sha256
    res["model"] = surface.model
    res["interpolation_method"] = surface.interpolation_method
    res["proof_level"] = surface.proof_level
    res["repair_applied"] = surface.repair_applied
    return res


def book_lp_bounds(
    surface: CalibratedSurface,
    holdings: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute shared-variable signed book-level LP bounds vs naive sum of independent extremes.

    Exact ``[0.0, 0.0]`` cancellation is guaranteed on equal-and-opposite holdings because
    the signed linear functional ``a_book = sum_i w_i a_i`` vanishes identically.
    """
    if surface.model != "CNCS" or surface.status not in ("ok", "repaired"):
        return {"ok": False, "reason": f"LP bounds require calibrated CNCS surface (got {surface.model}/{surface.status})"}

    x_grid = np.array(surface.x_grid, dtype=np.float64)
    T_grid = np.array([float(e["T_years"]) for e in surface.expiries], dtype=np.float64)
    A_poly, b_poly, c_curr = _rebuild_cncs_polytope(surface)

    a_book = np.zeros(c_curr.shape[0], dtype=np.float64)
    const_book = 0.0
    naive_lo = 0.0
    naive_hi = 0.0
    point_val = 0.0
    leg_details: List[Dict[str, Any]] = []

    for idx, h in enumerate(holdings):
        is_x = "x" in h and "strike" not in h
        val_sx = float(h["x"]) if is_x else float(h["strike"])
        Tq = float(h["T"])
        opt_type = str(h.get("option_type", "call"))
        qty = float(h["quantity"])
        mult = float(h.get("multiplier", 100.0))
        n_units = qty * mult

        q_res = query_surface(surface, val_sx, Tq, is_normalized_x=is_x, option_type=opt_type, compute_bounds=True)
        if q_res["abstained"] or q_res["price_lo_usd"] is None or q_res["price_hi_usd"] is None:
            return {
                "ok": False,
                "reason": f"holding {h.get('id', idx)!r} abstained or unbounded: {q_res.get('reason')}",
            }

        xq = float(q_res["x"])
        DF = float(q_res["D"]) * float(q_res["F"])
        a_i, const_i = _cncs_query_linear_functional(x_grid, T_grid, xq, Tq, surface.interpolation_method)
        parity_shift = 0.0 if opt_type == "call" else (xq - 1.0)
        scale = n_units * DF
        a_book = a_book + scale * a_i
        const_book += scale * (const_i + parity_shift)
        point_val += n_units * float(q_res["price_usd"])

        p1 = n_units * float(q_res["price_lo_usd"])
        p2 = n_units * float(q_res["price_hi_usd"])
        naive_lo += min(p1, p2)
        naive_hi += max(p1, p2)
        leg_details.append({
            "id": str(h.get("id", f"leg_{idx}")),
            "notional_units": n_units,
            "point_usd": n_units * float(q_res["price_usd"]),
            "leg_lo_usd": min(p1, p2),
            "leg_hi_usd": max(p1, p2),
        })

    # Exact cancellation when signed book functional vanishes identically
    if float(np.linalg.norm(a_book, ord=np.inf)) <= 1e-14:
        val_exact = 0.0 if abs(const_book) <= 1e-14 else float(const_book)
        return {
            "ok": True,
            "point_value_usd": val_exact,
            "book_lo_usd": val_exact,
            "book_hi_usd": val_exact,
            "book_width_usd": 0.0,
            "naive_lo_usd": float(naive_lo),
            "naive_hi_usd": float(naive_hi),
            "naive_width_usd": float(naive_hi - naive_lo),
            "exact_cancellation": True,
            "legs": leg_details,
        }

    r_min = solve_lp_ipm(a_book, A_poly, b_poly, x0=c_curr, tol=1e-9, max_iter=120)
    r_max = solve_lp_ipm(-a_book, A_poly, b_poly, x0=c_curr, tol=1e-9, max_iter=120)
    if r_min.status != "optimal" or r_max.status != "optimal" or r_min.obj is None or r_max.obj is None:
        return {
            "ok": False,
            "reason": f"book LP solver status min={r_min.status}, max={r_max.status}",
        }
    book_lo = float(r_min.obj + const_book)
    book_hi = float(-r_max.obj + const_book)
    return {
        "ok": True,
        "point_value_usd": float(point_val),
        "book_lo_usd": book_lo,
        "book_hi_usd": book_hi,
        "book_width_usd": float(max(0.0, book_hi - book_lo)),
        "naive_lo_usd": float(naive_lo),
        "naive_hi_usd": float(naive_hi),
        "naive_width_usd": float(max(0.0, naive_hi - naive_lo)),
        "exact_cancellation": False,
        "cond_est": float(max(r_min.cond_est, r_max.cond_est)),
        "legs": leg_details,
    }


# --------------------------------------------------------------------------------------
# CLI Entry Point (calibrate, query, explain, portfolio + Wave 2 hooks)
# --------------------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OE-80 Arbitrage-Free Multi-Expiry Option Surface Engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Calibrate CNCS/SSVI/OE31 surface from quote bundle JSON")
    p_cal.add_argument("--bundle", required=True, help="Path to quote bundle JSON")
    p_cal.add_argument("--out", required=True, help="Path to output serialized surface JSON")
    p_cal.add_argument("--model", choices=("CNCS", "SSVI", "OE31_LINEARTOTALVAR"), default="CNCS")
    p_cal.add_argument("--interp", choices=("bilinear_sqrt_T", "bilinear_T"), default="bilinear_sqrt_T")
    p_cal.add_argument("--repair", action="store_true", help="Enable opt-in Stage 1 minimum-distance repair")
    p_cal.add_argument("--repair-metric", choices=("spread_l1", "dollar_l1", "spread_linf"), default="spread_l1")

    p_q = sub.add_parser("query", help="Query a calibrated surface JSON at (strike, T)")
    p_q.add_argument("--surface", required=True)
    p_q.add_argument("--strike", type=float, required=True)
    p_q.add_argument("--T", type=float, required=True)
    p_q.add_argument("--type", choices=("call", "put"), default="call")
    p_q.add_argument("--bounds", action="store_true")
    p_q.add_argument("--iv", action="store_true")

    p_ex = sub.add_parser("explain", help="Explain a surface query with bounds and provenance")
    p_ex.add_argument("--surface", required=True)
    p_ex.add_argument("--strike", type=float, required=True)
    p_ex.add_argument("--T", type=float, required=True)
    p_ex.add_argument("--type", choices=("call", "put"), default="call")

    p_pf = sub.add_parser("portfolio", help="Compute book-level LP uncertainty bounds for holdings JSON")
    p_pf.add_argument("--surface", required=True)
    p_pf.add_argument("--holdings", required=True, help="Path to holdings JSON list")

    p_bm = sub.add_parser("benchmark", help="Run OE-80 multi-family benchmark & portfolio stress harness")
    p_bm.add_argument("--out", required=True, help="Output directory for benchmark checkpoints")
    p_bm.add_argument("--splits", default="DEV,VAL", help="Comma-separated splits (DEV,VAL)")
    p_bm.add_argument("--pricer-bin", default=None, help="Path to compiled bsm_pricer_cli binary")
    p_bm.add_argument("--skip-scaling", action="store_true", help="Skip 14x35 scaling benchmark")
    p_bm.add_argument("--skip-portfolio", action="store_true", help="Skip 2-underlying portfolio stress")

    p_ui = sub.add_parser("explorer", help="Build self-contained offline OE-80 HTML surface explorer")
    p_ui.add_argument("--data-dir", default=None, help="Directory containing benchmark_summary.json")
    p_ui.add_argument("--out", required=True, help="Output directory for oe80_surface_explorer.html")
    p_ui.add_argument("--splits", default="DEV", help="Splits to generate if --data-dir is omitted")
    p_ui.add_argument("--pricer-bin", default=None, help="Optional bsm_pricer_cli path")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "calibrate":
        bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
        if args.model == "CNCS":
            surf = calibrate_cncs(bundle, interp=args.interp, repair=bool(args.repair), repair_metric=args.repair_metric)
        elif args.model == "SSVI":
            surf = calibrate_ssvi(bundle)
        else:
            surf = calibrate_oe31_baseline(bundle)
        save_surface(surf, args.out)
        print(json.dumps({"surface_id": surf.surface_id, "model": surf.model, "status": surf.status, "sha256": surf.sha256}, indent=2))
        return 0
    if args.cmd == "query":
        surf = load_surface(args.surface)
        res = query_surface(surf, args.strike, args.T, option_type=args.type, compute_bounds=bool(args.bounds), compute_iv=bool(args.iv))
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.cmd == "explain":
        surf = load_surface(args.surface)
        res = explain_query(surf, args.strike, args.T, option_type=args.type)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.cmd == "portfolio":
        surf = load_surface(args.surface)
        holdings = json.loads(Path(args.holdings).read_text(encoding="utf-8"))
        res = book_lp_bounds(surf, holdings)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.cmd == "benchmark":
        from . import oe80_benchmark as bench_mod

        bm_argv: List[str] = ["--out", str(args.out), "--splits", str(args.splits)]
        if args.pricer_bin:
            bm_argv.extend(["--pricer-bin", str(args.pricer_bin)])
        if args.skip_scaling:
            bm_argv.append("--skip-scaling")
        if args.skip_portfolio:
            bm_argv.append("--skip-portfolio")
        return int(bench_mod.main(bm_argv))
    if args.cmd == "explorer":
        from . import oe80_explorer as exp_mod

        ui_argv: List[str] = ["--out", str(args.out), "--splits", str(args.splits)]
        if args.data_dir:
            ui_argv.extend(["--data-dir", str(args.data_dir)])
        if args.pricer_bin:
            ui_argv.extend(["--pricer-bin", str(args.pricer_bin)])
        return int(exp_mod.main(ui_argv))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
