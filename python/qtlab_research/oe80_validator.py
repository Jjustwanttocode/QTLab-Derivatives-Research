"""OE-80 Independent Reference Pricers, Static No-Arbitrage Auditor, Exact Vertex Enumerator,
and Analytical Hand-Check / Counterexample Verifier.

Design constraint: strictly dependency-free (Python standard library + NumPy only).
Must NOT import ``oe80_surface``, ``oe80_lp_qp``, ``oe40_risk``, ``oe31_smile``, ``scipy``, or ``cvxpy``.

Normalized European call coordinates (ACT/365, continuous deterministic carry):
    D(T) = exp(-r(T) * T) > 0
    F(T) = S0 * exp((r(T) - q(T)) * T) > 0
    x    = K / F(T)
    c(x, T) = C^E(K, T) / (D(T) * F(T))

Put-call parity with bid/ask direction preserved:
    c_bid = P_bid / (D(T) * F(T)) + 1.0 - x
    c_ask = P_ask / (D(T) * F(T)) + 1.0 - x
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_VALID_SPLIT_BASIS = frozenset({"verified", "verified_raw_basis"})

# Deterministic priority order for reporting top-level rejection_reason when multiple conflicts exist.
_REJECTION_PRIORITY: Tuple[str, ...] = (
    "non_finite",
    "invalid_domain",
    "unsupported_exercise",
    "discrete_dividend_rejected",
    "unknown_split_basis",
    "mixed_ticker",
    "mixed_date",
    "crossed_quotes",
    "sub_intrinsic_or_super_upper",
    "parity_conflict",
    "thin_expiry",
)


# ---------------------------------------------------------------------------
# Internal numeric & date helpers
# ---------------------------------------------------------------------------

def _norm_cdf(z: float) -> float:
    """Standard normal CDF via ``math.erfc`` (exact to float64 precision)."""
    return 0.5 * math.erfc(-z / _SQRT_2)


def _norm_pdf(z: float) -> float:
    """Standard normal PDF."""
    return math.exp(-0.5 * z * z) / _SQRT_2PI


def _is_finite_number(val: Any) -> bool:
    """True iff ``val`` is a real numeric (not bool) and finite."""
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float, np.number)):
        return False
    return math.isfinite(float(val))


def _parse_iso_date(val: Any) -> Optional[dt.date]:
    """Strict ``YYYY-MM-DD`` ISO date parser; returns ``None`` if invalid."""
    if not isinstance(val, str) or not _ISO_DATE_RE.match(val):
        return None
    try:
        return dt.date.fromisoformat(val)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Independent Reference Pricers (pure math.erfc + NumPy)
# ---------------------------------------------------------------------------

def bsm_norm_call_from_total_var(x: float, w: float) -> float:
    """Normalized Black-Scholes European call ``c(x, w)`` for moneyness ``x = K/F`` and total variance ``w = sigma^2 T``."""
    x_f = float(x)
    w_f = float(w)
    if not (math.isfinite(x_f) and math.isfinite(w_f)):
        raise ValueError("x and w must be finite")
    if x_f < 0.0 or w_f < 0.0:
        raise ValueError("x and w must be non-negative")
    if x_f == 0.0:
        return 1.0
    intrinsic = max(0.0, 1.0 - x_f)
    if w_f == 0.0:
        return intrinsic
    s = math.sqrt(w_f)
    if s < 1e-15:
        return intrinsic
    d1 = (-math.log(x_f) + 0.5 * w_f) / s
    d2 = d1 - s
    val = _norm_cdf(d1) - x_f * _norm_cdf(d2)
    return max(intrinsic, min(1.0, val))


def bsm_norm_call(x: float, T: float, sigma: float) -> float:
    """Normalized European BSM call ``c(x, T) = C(K, T) / (D(T) * F(T))`` using ``math.erfc``.

    Args:
        x: Forward moneyness ``K / F(T) >= 0``.
        T: Time to maturity in years ``>= 0``.
        sigma: Annualized volatility ``>= 0``.
    """
    x_f = float(x)
    T_f = float(T)
    sig_f = float(sigma)
    if not (math.isfinite(x_f) and math.isfinite(T_f) and math.isfinite(sig_f)):
        raise ValueError("x, T, and sigma must be finite")
    if x_f < 0.0 or T_f < 0.0 or sig_f < 0.0:
        raise ValueError("x, T, and sigma must be non-negative")
    return bsm_norm_call_from_total_var(x_f, sig_f * sig_f * T_f)


def bsm_call_price(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """Dollar European BSM call price ``C^E(S, K, T, r, q, sigma)`` via ``bsm_norm_call``."""
    S_f, K_f, T_f, r_f, q_f, sig_f = (
        float(S), float(K), float(T), float(r), float(q), float(sigma)
    )
    if not all(math.isfinite(v) for v in (S_f, K_f, T_f, r_f, q_f, sig_f)):
        raise ValueError("All BSM inputs must be finite")
    if S_f <= 0.0 or K_f < 0.0 or T_f < 0.0 or sig_f < 0.0:
        raise ValueError("Require S > 0, K >= 0, T >= 0, sigma >= 0")
    D = math.exp(-r_f * T_f)
    F = S_f * math.exp((r_f - q_f) * T_f)
    x = K_f / F
    return D * F * bsm_norm_call(x, T_f, sig_f)


def bsm_put_price(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """Dollar European BSM put price via exact put-call parity ``P = C - D*(F - K)``."""
    S_f, K_f, T_f, r_f, q_f, sig_f = (
        float(S), float(K), float(T), float(r), float(q), float(sigma)
    )
    call_px = bsm_call_price(S_f, K_f, T_f, r_f, q_f, sig_f)
    D = math.exp(-r_f * T_f)
    F = S_f * math.exp((r_f - q_f) * T_f)
    return max(0.0, call_px - D * (F - K_f))


def merton_jump_norm_call(
    x: float,
    T: float,
    sigma: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    n_terms: int = 60,
) -> float:
    """Exact martingale-neutral Merton (1976) jump-diffusion normalized European call price.

    Under the risk-neutral measure:
        S_T / F(T) = exp(-0.5*sigma^2*T + sigma*W_T - lam*kappa*T + sum_{i=1}^{N_T} Y_i)
    where N_T ~ Poisson(lam * T), Y_i ~ N(mu_j, sigma_j^2), and
    kappa = exp(mu_j + 0.5 * sigma_j^2) - 1 so E[S_T / F(T)] = 1 identically.

    Conditional on N_T = n:
        E[(S_T/F(T) - x)_+ | N_T = n] = m_n * bsm_norm_call_from_total_var(x / m_n, w_n)
    with m_n = exp(-lam * kappa * T + n * (mu_j + 0.5 * sigma_j^2)) and w_n = sigma^2 * T + n * sigma_j^2.
    Because S_T / F(T) is a positive martingale Lévy process, this pricer is strictly free of
    static arbitrage (bounds, vertical slopes, convexity, and calendar monotonicity) and lies
    outside both piecewise-linear CNCS and parametric SSVI families.
    """
    x_f = float(x)
    T_f = float(T)
    sig_f = float(sigma)
    lam_f = float(lam)
    mu_f = float(mu_j)
    sj_f = float(sigma_j)
    if not all(math.isfinite(v) for v in (x_f, T_f, sig_f, lam_f, mu_f, sj_f)):
        raise ValueError("All Merton jump-diffusion parameters must be finite")
    if x_f < 0.0 or T_f < 0.0 or sig_f < 0.0 or lam_f < 0.0 or sj_f < 0.0:
        raise ValueError("Require x >= 0, T >= 0, sigma >= 0, lam >= 0, sigma_j >= 0")
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1")
    if x_f == 0.0:
        return 1.0
    intrinsic = max(0.0, 1.0 - x_f)
    if T_f == 0.0:
        return intrinsic
    if lam_f == 0.0:
        return bsm_norm_call(x_f, T_f, sig_f)

    log_one_plus_kappa = mu_f + 0.5 * sj_f * sj_f
    kappa = math.expm1(log_one_plus_kappa)
    lam_T = lam_f * T_f
    lam_prime_T = lam_T * (1.0 + kappa)

    # Ensure sufficient terms even for large lam_T so truncation never breaks monotonicity.
    effective_terms = max(
        int(n_terms),
        int(math.ceil(max(lam_T, lam_prime_T) + 12.0 * math.sqrt(max(lam_T, lam_prime_T, 1.0)) + 20.0)),
    )

    log_lam_T = math.log(lam_T)
    total = 0.0
    for n in range(effective_terms):
        # log(p_n * m_n) = -lam*T + n*log(lam*T) - lgamma(n+1) - lam*kappa*T + n*log(1+kappa)
        #                = -lam_prime*T + n*(log(lam*T) + log(1+kappa)) - lgamma(n+1)
        log_w_n = -lam_prime_T + n * (log_lam_T + log_one_plus_kappa) - math.lgamma(n + 1)
        if log_w_n < -745.0:
            if n > lam_prime_T:
                break
            continue
        weight = math.exp(log_w_n)
        log_m_n = -lam_T * kappa + n * log_one_plus_kappa
        m_n = math.exp(log_m_n)
        w_n = sig_f * sig_f * T_f + n * sj_f * sj_f
        c_n = bsm_norm_call_from_total_var(x_f / m_n, w_n)
        total += weight * c_n

    return max(intrinsic, min(1.0, total))


# ---------------------------------------------------------------------------
# Quote Bundle Validation & Normalization
# ---------------------------------------------------------------------------

def _select_rejection_reason(conflicts: Sequence[Dict[str, Any]]) -> Optional[str]:
    """Choose deterministic top-level rejection_reason by priority order."""
    if not conflicts:
        return None
    present = {str(c.get("reason", "invalid_domain")) for c in conflicts}
    for reason in _REJECTION_PRIORITY:
        if reason in present:
            return reason
    return str(conflicts[0].get("reason", "invalid_domain"))


def validate_quote_bundle_and_normalize(
    bundle: Dict[str, Any],
    min_strikes_per_expiry: int = 3,
    parity_tol: float = 1e-11,
) -> Dict[str, Any]:
    """Validate a canonical OE-80 quote bundle and normalize all calls & puts into ``c(x, T)``.

    Explicitly distinguishes:
        ``unsupported_exercise``, ``discrete_dividend_rejected``, ``unknown_split_basis``,
        ``mixed_ticker``, ``mixed_date``, ``crossed_quotes``, ``parity_conflict``,
        ``sub_intrinsic_or_super_upper``, ``thin_expiry``, ``non_finite``, ``invalid_domain``.

    Returns:
        Structured dict with keys:
            ``ok`` (bool),
            ``rejection_reason`` (Optional[str]),
            ``conflicts`` (List[Dict[str, Any]]),
            ``normalized_quotes`` (List[Dict[str, Any]]),
            ``intervals_by_expiry_x`` (Dict[str, List[Dict[str, Any]]]),
            ``expiries`` (List[Dict[str, Any]]),
            ``summary`` (Dict[str, Any]).
    """
    conflicts: List[Dict[str, Any]] = []
    normalized_quotes: List[Dict[str, Any]] = []
    intervals_by_expiry_x: Dict[str, List[Dict[str, Any]]] = {}

    def _fail_early() -> Dict[str, Any]:
        return {
            "ok": False,
            "rejection_reason": _select_rejection_reason(conflicts),
            "conflicts": conflicts,
            "normalized_quotes": normalized_quotes,
            "intervals_by_expiry_x": intervals_by_expiry_x,
            "expiries": [],
            "summary": {
                "n_expiries": 0,
                "n_quotes": len(normalized_quotes),
                "n_conflicts": len(conflicts),
            },
        }

    if not isinstance(bundle, dict):
        conflicts.append({"reason": "invalid_domain", "detail": "bundle must be a dict"})
        return _fail_early()

    required_top = (
        "surface_id",
        "ticker",
        "valuation_date",
        "currency",
        "spot",
        "day_count",
        "exercise",
        "dividend_model",
        "split_basis_status",
        "expiries",
        "quotes",
    )
    missing_top = [k for k in required_top if k not in bundle]
    if missing_top:
        conflicts.append({
            "reason": "invalid_domain",
            "detail": f"missing required top-level keys: {missing_top}",
        })
        return _fail_early()

    surface_id = bundle["surface_id"]
    ticker = bundle["ticker"]
    val_date_str = bundle["valuation_date"]
    currency = bundle["currency"]
    spot_raw = bundle["spot"]
    day_count = bundle["day_count"]
    exercise = bundle["exercise"]
    dividend_model = bundle["dividend_model"]
    split_basis_status = bundle["split_basis_status"]

    if not isinstance(surface_id, str) or not surface_id.strip():
        conflicts.append({"reason": "invalid_domain", "detail": "surface_id must be a non-empty string"})
    if not isinstance(ticker, str) or not ticker.strip():
        conflicts.append({"reason": "invalid_domain", "detail": "ticker must be a non-empty string"})
    val_date = _parse_iso_date(val_date_str)
    if val_date is None:
        conflicts.append({"reason": "invalid_domain", "detail": f"valuation_date must be strict ISO YYYY-MM-DD, got {val_date_str!r}"})
    if currency != "USD":
        conflicts.append({"reason": "invalid_domain", "detail": f"currency must be 'USD', got {currency!r}"})
    if day_count != "ACT/365":
        conflicts.append({"reason": "invalid_domain", "detail": f"day_count must be 'ACT/365', got {day_count!r}"})

    if not _is_finite_number(spot_raw):
        conflicts.append({"reason": "non_finite", "detail": f"spot is non-finite or non-numeric: {spot_raw!r}"})
        spot = math.nan
    else:
        spot = float(spot_raw)
        if spot <= 0.0:
            conflicts.append({"reason": "invalid_domain", "detail": f"spot must be > 0, got {spot}"})

    if exercise != "european":
        conflicts.append({
            "reason": "unsupported_exercise",
            "detail": f"only 'european' exercise is supported in OE-80, got {exercise!r}",
        })

    top_cash_divs = bundle.get("cash_dividends")
    if dividend_model != "continuous_yield" or (isinstance(top_cash_divs, list) and len(top_cash_divs) > 0):
        if (
            (isinstance(top_cash_divs, list) and len(top_cash_divs) > 0)
            or "discrete" in str(dividend_model).lower()
            or "cash" in str(dividend_model).lower()
        ):
            conflicts.append({
                "reason": "discrete_dividend_rejected",
                "detail": f"discrete/cash dividends rejected (dividend_model={dividend_model!r})",
            })
        else:
            conflicts.append({
                "reason": "invalid_domain",
                "detail": f"dividend_model must be 'continuous_yield', got {dividend_model!r}",
            })

    if split_basis_status not in _VALID_SPLIT_BASIS:
        conflicts.append({
            "reason": "unknown_split_basis",
            "detail": f"split_basis_status must be in {sorted(_VALID_SPLIT_BASIS)}, got {split_basis_status!r}",
        })

    expiries_raw = bundle["expiries"]
    quotes_raw = bundle["quotes"]
    if not isinstance(expiries_raw, list) or len(expiries_raw) == 0:
        conflicts.append({"reason": "invalid_domain", "detail": "expiries must be a non-empty list"})
        return _fail_early()
    if not isinstance(quotes_raw, list) or len(quotes_raw) == 0:
        conflicts.append({"reason": "invalid_domain", "detail": "quotes must be a non-empty list"})
        return _fail_early()

    # Validate expiries
    expiry_map: Dict[str, Dict[str, Any]] = {}
    parsed_expiries: List[Dict[str, Any]] = []
    prev_T: Optional[float] = None
    for idx, exp in enumerate(expiries_raw):
        if not isinstance(exp, dict):
            conflicts.append({"reason": "invalid_domain", "detail": f"expiry[{idx}] must be a dict"})
            continue
        req_exp = ("expiry_date", "T_years", "rate", "dividend", "D", "F")
        miss_e = [k for k in req_exp if k not in exp]
        if miss_e:
            conflicts.append({"reason": "invalid_domain", "detail": f"expiry[{idx}] missing keys {miss_e}"})
            continue

        # Optional per-expiry discrete dividend override check
        exp_cash_divs = exp.get("cash_dividends")
        if ("dividend_model" in exp and exp["dividend_model"] != "continuous_yield") or (
            isinstance(exp_cash_divs, list) and len(exp_cash_divs) > 0
        ):
            conflicts.append({
                "reason": "discrete_dividend_rejected",
                "detail": f"expiry[{idx}] carries discrete/cash dividends",
            })

        exp_date_str = exp["expiry_date"]
        exp_date = _parse_iso_date(exp_date_str)
        if exp_date is None:
            conflicts.append({"reason": "invalid_domain", "detail": f"expiry[{idx}] invalid ISO date {exp_date_str!r}"})
            continue
        if exp_date_str in expiry_map:
            conflicts.append({"reason": "invalid_domain", "detail": f"duplicate expiry_date {exp_date_str!r}"})
            continue
        if val_date is not None and exp_date <= val_date:
            conflicts.append({
                "reason": "invalid_domain",
                "detail": f"expiry_date {exp_date_str} must be strictly > valuation_date {val_date_str}",
            })

        numeric_fields = ("T_years", "rate", "dividend", "D", "F")
        bad_num = [k for k in numeric_fields if not _is_finite_number(exp[k])]
        if bad_num:
            conflicts.append({
                "reason": "non_finite",
                "detail": f"expiry[{idx}] ({exp_date_str}) non-finite numeric fields {bad_num}",
            })
            continue

        T_y = float(exp["T_years"])
        rate = float(exp["rate"])
        div = float(exp["dividend"])
        D_val = float(exp["D"])
        F_val = float(exp["F"])

        if T_y <= 0.0 or D_val <= 0.0 or F_val <= 0.0:
            conflicts.append({
                "reason": "invalid_domain",
                "detail": f"expiry[{idx}] ({exp_date_str}) requires T_years>0, D>0, F>0",
            })
            continue

        if prev_T is not None and T_y <= prev_T:
            conflicts.append({
                "reason": "invalid_domain",
                "detail": f"expiries must be sorted strictly ascending by T_years: {T_y} <= {prev_T}",
            })
        prev_T = T_y

        if val_date is not None:
            expected_T = (exp_date - val_date).days / 365.0
            if abs(T_y - expected_T) > 1e-9:
                conflicts.append({
                    "reason": "invalid_domain",
                    "detail": f"expiry {exp_date_str} T_years={T_y} != ACT/365 {expected_T}",
                })

        expected_D = math.exp(-rate * T_y)
        if abs(D_val - expected_D) > 1e-8 * max(1.0, expected_D):
            conflicts.append({
                "reason": "invalid_domain",
                "detail": f"expiry {exp_date_str} D={D_val} != exp(-r*T)={expected_D}",
            })
        if math.isfinite(spot) and spot > 0.0:
            expected_F = spot * math.exp((rate - div) * T_y)
            if abs(F_val - expected_F) > 1e-8 * max(1.0, expected_F):
                conflicts.append({
                    "reason": "invalid_domain",
                    "detail": f"expiry {exp_date_str} F={F_val} != S*exp((r-q)*T)={expected_F}",
                })

        rec = {
            "expiry_index": len(parsed_expiries),
            "expiry_date": exp_date_str,
            "T_years": T_y,
            "rate": rate,
            "dividend": div,
            "D": D_val,
            "F": F_val,
        }
        expiry_map[exp_date_str] = rec
        parsed_expiries.append(rec)

    # Validate & normalize quotes
    grouped: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    strikes_per_expiry: Dict[str, set] = {e["expiry_date"]: set() for e in parsed_expiries}

    for q_idx, q in enumerate(quotes_raw):
        if not isinstance(q, dict):
            conflicts.append({"reason": "invalid_domain", "detail": f"quote[{q_idx}] must be a dict"})
            continue

        qid = q.get("quote_id", f"quote_{q_idx}")

        # Optional per-quote negative-test overrides
        q_ex = q.get("exercise", exercise)
        if q_ex != "european":
            conflicts.append({
                "reason": "unsupported_exercise",
                "quote_id": qid,
                "detail": f"quote {qid} exercise={q_ex!r} != 'european'",
            })

        q_div_model = q.get("dividend_model", dividend_model)
        q_cash_divs = q.get("cash_dividends")
        if q_div_model != "continuous_yield" or (isinstance(q_cash_divs, list) and len(q_cash_divs) > 0):
            conflicts.append({
                "reason": "discrete_dividend_rejected",
                "quote_id": qid,
                "detail": f"quote {qid} carries discrete/cash dividends (dividend_model={q_div_model!r})",
            })

        q_split = q.get("split_basis_status", split_basis_status)
        if q_split not in _VALID_SPLIT_BASIS:
            conflicts.append({
                "reason": "unknown_split_basis",
                "quote_id": qid,
                "detail": f"quote {qid} split_basis_status={q_split!r}",
            })

        if "ticker" in q and q["ticker"] != ticker:
            conflicts.append({
                "reason": "mixed_ticker",
                "quote_id": qid,
                "detail": f"quote {qid} ticker={q['ticker']!r} != bundle ticker={ticker!r}",
            })

        if "valuation_date" in q and q["valuation_date"] != val_date_str:
            conflicts.append({
                "reason": "mixed_date",
                "quote_id": qid,
                "detail": f"quote {qid} valuation_date={q['valuation_date']!r} != bundle valuation_date={val_date_str!r}",
            })

        req_q = ("quote_id", "expiry_date", "option_type", "exercise", "strike", "bid", "ask")
        miss_q = [k for k in req_q if k not in q]
        if miss_q:
            conflicts.append({
                "reason": "invalid_domain",
                "quote_id": qid,
                "detail": f"quote {qid} missing keys {miss_q}",
            })
            continue

        exp_str = q["expiry_date"]
        if exp_str not in expiry_map:
            conflicts.append({
                "reason": "invalid_domain",
                "quote_id": qid,
                "detail": f"quote {qid} expiry_date={exp_str!r} not in bundle expiries",
            })
            continue

        opt_type = q["option_type"]
        if opt_type not in ("call", "put"):
            conflicts.append({
                "reason": "invalid_domain",
                "quote_id": qid,
                "detail": f"quote {qid} option_type={opt_type!r} must be 'call' or 'put'",
            })
            continue

        bad_q_num = [k for k in ("strike", "bid", "ask") if not _is_finite_number(q[k])]
        if bad_q_num:
            conflicts.append({
                "reason": "non_finite",
                "quote_id": qid,
                "detail": f"quote {qid} non-finite numeric fields {bad_q_num}",
            })
            continue

        strike = float(q["strike"])
        bid = float(q["bid"])
        ask = float(q["ask"])

        if strike <= 0.0 or bid < 0.0 or ask < 0.0:
            conflicts.append({
                "reason": "invalid_domain",
                "quote_id": qid,
                "detail": f"quote {qid} requires strike>0, bid>=0, ask>=0 (got K={strike}, bid={bid}, ask={ask})",
            })
            continue

        if bid > ask:
            conflicts.append({
                "reason": "crossed_quotes",
                "quote_id": qid,
                "expiry_date": exp_str,
                "strike": strike,
                "bid": bid,
                "ask": ask,
                "detail": f"quote {qid} has bid={bid} > ask={ask}",
            })

        exp_rec = expiry_map[exp_str]
        D_val = exp_rec["D"]
        F_val = exp_rec["F"]
        df = D_val * F_val
        x = strike / F_val

        if opt_type == "call":
            c_bid = bid / df
            c_ask = ask / df
        else:
            # Put-call parity: C - P = D*(F - K) => c = p + 1 - x (bid/ask direction preserved!)
            c_bid = bid / df + 1.0 - x
            c_ask = ask / df + 1.0 - x

        intrinsic = max(0.0, 1.0 - x)
        if c_ask < intrinsic - parity_tol:
            conflicts.append({
                "reason": "sub_intrinsic_or_super_upper",
                "quote_id": qid,
                "expiry_date": exp_str,
                "strike": strike,
                "x": x,
                "c_bid": c_bid,
                "c_ask": c_ask,
                "intrinsic": intrinsic,
                "detail": f"quote {qid} c_ask={c_ask:.12g} < intrinsic={intrinsic:.12g}",
            })
        elif c_bid > 1.0 + parity_tol:
            conflicts.append({
                "reason": "sub_intrinsic_or_super_upper",
                "quote_id": qid,
                "expiry_date": exp_str,
                "strike": strike,
                "x": x,
                "c_bid": c_bid,
                "c_ask": c_ask,
                "detail": f"quote {qid} c_bid={c_bid:.12g} > 1.0",
            })

        norm_rec = {
            "quote_id": str(qid),
            "expiry_date": exp_str,
            "expiry_index": exp_rec["expiry_index"],
            "T_years": exp_rec["T_years"],
            "rate": exp_rec["rate"],
            "dividend": exp_rec["dividend"],
            "D": D_val,
            "F": F_val,
            "strike": strike,
            "x": x,
            "option_type": opt_type,
            "bid": bid,
            "ask": ask,
            "c_bid": c_bid,
            "c_ask": c_ask,
            "c_mid": 0.5 * (c_bid + c_ask),
            "spread_norm": c_ask - c_bid,
            "spread_usd": ask - bid,
        }
        normalized_quotes.append(norm_rec)

        x_key = round(x, 12)
        grouped.setdefault((exp_str, x_key), []).append(norm_rec)
        strikes_per_expiry[exp_str].add(x_key)

    # Intersect intervals at identical (expiry, x) -> detect put-call parity / duplicate conflicts
    for exp_rec in parsed_expiries:
        exp_str = exp_rec["expiry_date"]
        exp_intervals: List[Dict[str, Any]] = []
        x_keys = sorted(strikes_per_expiry[exp_str])
        for x_key in x_keys:
            grp = grouped[(exp_str, x_key)]
            lo = max(item["c_bid"] for item in grp)
            hi = min(item["c_ask"] for item in grp)
            x_val = grp[0]["x"]
            intrinsic = max(0.0, 1.0 - x_val)
            opt_types = sorted({item["option_type"] for item in grp})
            qids = [item["quote_id"] for item in grp]
            if lo > hi + parity_tol:
                # Only emit parity_conflict if quotes weren't individually crossed (or if multiple quotes disagree)
                if len(grp) > 1:
                    conflicts.append({
                        "reason": "parity_conflict",
                        "expiry_date": exp_str,
                        "strike": grp[0]["strike"],
                        "x": x_val,
                        "quote_ids": qids,
                        "option_types": opt_types,
                        "c_bid_max": lo,
                        "c_ask_min": hi,
                        "gap": lo - hi,
                        "detail": (
                            f"disjoint normalized intervals at ({exp_str}, x={x_val:.6f}): "
                            f"max(c_bid)={lo:.10g} > min(c_ask)={hi:.10g}"
                        ),
                    })
            exp_intervals.append({
                "expiry_date": exp_str,
                "T_years": exp_rec["T_years"],
                "D": exp_rec["D"],
                "F": exp_rec["F"],
                "strike": grp[0]["strike"],
                "x": x_val,
                "c_bid": lo,
                "c_ask": hi,
                "c_bid_clipped": max(lo, intrinsic),
                "c_ask_clipped": min(hi, 1.0),
                "quote_ids": qids,
                "option_types": opt_types,
            })
        intervals_by_expiry_x[exp_str] = exp_intervals

        if len(x_keys) < int(min_strikes_per_expiry):
            conflicts.append({
                "reason": "thin_expiry",
                "expiry_date": exp_str,
                "n_strikes": len(x_keys),
                "min_strikes_per_expiry": int(min_strikes_per_expiry),
                "detail": (
                    f"expiry {exp_str} has {len(x_keys)} distinct strikes "
                    f"< min_strikes_per_expiry={min_strikes_per_expiry}"
                ),
            })

    rejection_reason = _select_rejection_reason(conflicts)
    return {
        "ok": len(conflicts) == 0,
        "rejection_reason": rejection_reason,
        "conflicts": conflicts,
        "normalized_quotes": normalized_quotes,
        "intervals_by_expiry_x": intervals_by_expiry_x,
        "expiries": parsed_expiries,
        "summary": {
            "surface_id": surface_id,
            "ticker": ticker,
            "valuation_date": val_date_str,
            "n_expiries": len(parsed_expiries),
            "n_quotes": len(normalized_quotes),
            "n_conflicts": len(conflicts),
        },
    }


# ---------------------------------------------------------------------------
# Static No-Arbitrage Grid, Cell, and Quote-Fit Auditors
# ---------------------------------------------------------------------------

def audit_call_grid(
    x_grid: Sequence[float],
    T_grid: Sequence[float],
    c_grid: Any,
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """Independently audit ALL normalized static no-arbitrage inequalities on a call grid.

    Checks (including left anchor ``(x_0 = 0.0, c_{m,0} = 1.0)``):
      1. Bounds: ``max(0, 1 - x_j) <= c_{m,j} <= 1`` for all ``m, j``.
      2. Vertical slopes: ``-1 <= s_{m,0} <= 0`` where ``s_{m,0} = (c_{m,0} - 1) / x_0``,
         and ``-1 <= s_{m,j} <= 0`` where ``s_{m,j} = (c_{m,j} - c_{m,j-1}) / (x_j - x_{j-1})``.
      3. Unequal-spacing strike convexity (butterfly): ``s_{m,j} - s_{m,j-1} >= 0`` for ``j = 1..N-1``
         (comparing the segment left of knot ``x_{j-1}`` with the segment right of ``x_{j-1}``).
      4. Fixed-``x`` calendar ordering: ``c_{m+1,j} - c_{m,j} >= 0`` for ``m = 0..M-2``.

    Returns detailed residuals, violation lists with exact 0-based ``(m, j)`` locators,
    ``max_bound_viol``, ``max_slope_viol``, ``max_butterfly_viol``, ``max_calendar_viol``,
    ``max_total_viol``, and ``ok``.
    """
    x = np.asarray(x_grid, dtype=float)
    T = np.asarray(T_grid, dtype=float)
    c = np.asarray(c_grid, dtype=float)

    if x.ndim != 1 or T.ndim != 1:
        raise ValueError("x_grid and T_grid must be 1D sequences")
    if c.ndim == 1 and len(T) == 1:
        c = c.reshape(1, -1)
    if c.ndim != 2 or c.shape != (len(T), len(x)):
        raise ValueError(f"c_grid shape {c.shape} does not match (len(T)={len(T)}, len(x)={len(x)})")
    if len(x) == 0 or len(T) == 0:
        raise ValueError("x_grid and T_grid must be non-empty")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(T)) and np.all(np.isfinite(c))):
        return {
            "ok": False,
            "reason": "non_finite",
            "max_bound_viol": math.inf,
            "max_slope_viol": math.inf,
            "max_butterfly_viol": math.inf,
            "max_calendar_viol": math.inf,
            "max_total_viol": math.inf,
            "bound_violations": [{"reason": "non_finite"}],
            "slope_violations": [],
            "butterfly_violations": [],
            "calendar_violations": [],
            "residuals": {},
            "tol": float(tol),
            "shape": tuple(c.shape),
        }
    if x[0] <= 0.0 or np.any(np.diff(x) <= 0.0):
        raise ValueError("x_grid must be strictly positive and strictly increasing")
    if T[0] <= 0.0 or np.any(np.diff(T) <= 0.0):
        raise ValueError("T_grid must be strictly positive and strictly increasing")

    M, N = c.shape
    bound_violations: List[Dict[str, Any]] = []
    slope_violations: List[Dict[str, Any]] = []
    butterfly_violations: List[Dict[str, Any]] = []
    calendar_violations: List[Dict[str, Any]] = []

    # 1. Bounds: (1 - x_j)+ <= c_{m,j} <= 1
    lb = np.maximum(0.0, 1.0 - x)[None, :]  # (1, N)
    lb_margin = c - lb
    ub_margin = 1.0 - c
    bound_viol_arr = np.maximum(0.0, np.maximum(-lb_margin, -ub_margin))
    max_bound_viol = float(np.max(bound_viol_arr))
    for m in range(M):
        for j in range(N):
            v = float(bound_viol_arr[m, j])
            if v > tol:
                bound_violations.append({
                    "m": m,
                    "j": j,
                    "T": float(T[m]),
                    "x": float(x[j]),
                    "c": float(c[m, j]),
                    "lb": float(lb[0, j]),
                    "ub": 1.0,
                    "violation": v,
                })

    # 2. Vertical slopes including left anchor (x_0 = 0.0, c_{m,0} = 1.0)
    # slopes[:, 0] = (c[:, 0] - 1.0) / x[0]
    # slopes[:, j] = (c[:, j] - c[:, j-1]) / (x[j] - x[j-1]) for j = 1..N-1
    x_ext = np.concatenate(([0.0], x))
    c_ext = np.concatenate((np.ones((M, 1), dtype=float), c), axis=1)
    dx_ext = np.diff(x_ext)  # length N, all > 0
    slopes = np.diff(c_ext, axis=1) / dx_ext[None, :]  # shape (M, N)

    slope_lo_viol = np.maximum(0.0, -1.0 - slopes)
    slope_hi_viol = np.maximum(0.0, slopes)
    slope_viol_arr = np.maximum(slope_lo_viol, slope_hi_viol)
    max_slope_viol = float(np.max(slope_viol_arr))
    for m in range(M):
        for j in range(N):
            v = float(slope_viol_arr[m, j])
            if v > tol:
                slope_violations.append({
                    "m": m,
                    "j": j,
                    "T": float(T[m]),
                    "x_left": float(x_ext[j]),
                    "x_right": float(x_ext[j + 1]),
                    "slope": float(slopes[m, j]),
                    "violation": v,
                })

    # 3. Unequal-spacing strike convexity: slopes[:, j] - slopes[:, j-1] >= 0 for j = 1..N-1
    # Note: knot index j_knot = j - 1 in 0..N-2 corresponds to x[j_knot].
    if N >= 2:
        slope_diffs = np.diff(slopes, axis=1)  # shape (M, N-1)
        bf_viol_arr = np.maximum(0.0, -slope_diffs)
        max_butterfly_viol = float(np.max(bf_viol_arr))
        min_slope_diff = float(np.min(slope_diffs))
        for m in range(M):
            for k in range(N - 1):
                v = float(bf_viol_arr[m, k])
                if v > tol:
                    butterfly_violations.append({
                        "m": m,
                        "j": k,  # 0-based knot index where slope left vs right is compared
                        "T": float(T[m]),
                        "x_knot": float(x[k]),
                        "slope_left": float(slopes[m, k]),
                        "slope_right": float(slopes[m, k + 1]),
                        "slope_diff": float(slope_diffs[m, k]),
                        "violation": v,
                    })
    else:
        slope_diffs = np.empty((M, 0), dtype=float)
        max_butterfly_viol = 0.0
        min_slope_diff = 0.0

    # 4. Fixed-x calendar ordering: c[m+1, j] - c[m, j] >= 0 for m = 0..M-2
    if M >= 2:
        cal_diffs = np.diff(c, axis=0)  # shape (M-1, N)
        cal_viol_arr = np.maximum(0.0, -cal_diffs)
        max_calendar_viol = float(np.max(cal_viol_arr))
        min_calendar_diff = float(np.min(cal_diffs))
        for m in range(M - 1):
            for j in range(N):
                v = float(cal_viol_arr[m, j])
                if v > tol:
                    calendar_violations.append({
                        "m": m,
                        "j": j,
                        "T_lo": float(T[m]),
                        "T_hi": float(T[m + 1]),
                        "x": float(x[j]),
                        "c_lo": float(c[m, j]),
                        "c_hi": float(c[m + 1, j]),
                        "diff": float(cal_diffs[m, j]),
                        "violation": v,
                    })
    else:
        cal_diffs = np.empty((0, N), dtype=float)
        max_calendar_viol = 0.0
        min_calendar_diff = 0.0

    max_total_viol = max(max_bound_viol, max_slope_viol, max_butterfly_viol, max_calendar_viol)
    ok = (
        len(bound_violations) == 0
        and len(slope_violations) == 0
        and len(butterfly_violations) == 0
        and len(calendar_violations) == 0
        and max_total_viol <= tol
    )

    return {
        "ok": bool(ok),
        "max_bound_viol": max_bound_viol,
        "max_slope_viol": max_slope_viol,
        "max_butterfly_viol": max_butterfly_viol,
        "max_calendar_viol": max_calendar_viol,
        "max_total_viol": max_total_viol,
        "bound_violations": bound_violations,
        "slope_violations": slope_violations,
        "butterfly_violations": butterfly_violations,
        "calendar_violations": calendar_violations,
        "residuals": {
            "min_lower_bound_margin": float(np.min(lb_margin)),
            "min_upper_bound_margin": float(np.min(ub_margin)),
            "min_slope": float(np.min(slopes)),
            "max_slope": float(np.max(slopes)),
            "min_slope_diff": min_slope_diff,
            "min_calendar_diff": min_calendar_diff,
        },
        "tol": float(tol),
        "shape": (M, N),
    }


def audit_interpolated_cells(
    x_grid: Sequence[float],
    T_grid: Sequence[float],
    eval_fn: Callable[[float, float], float],
    n_sub: int = 5,
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """Densely subdivide every ``(x, T)`` cell and audit an arbitrary ``eval_fn(x, T)``."""
    x = np.asarray(x_grid, dtype=float)
    T = np.asarray(T_grid, dtype=float)
    if n_sub < 1:
        raise ValueError("n_sub must be >= 1")
    if x.ndim != 1 or T.ndim != 1 or len(x) == 0 or len(T) == 0:
        raise ValueError("x_grid and T_grid must be non-empty 1D sequences")

    def _subdivide(arr: np.ndarray, k: int) -> np.ndarray:
        if len(arr) == 1:
            return arr.copy()
        pieces = [np.linspace(arr[i], arr[i + 1], k + 1)[:-1] for i in range(len(arr) - 1)]
        pieces.append(arr[-1:])
        return np.concatenate(pieces)

    x_dense = _subdivide(x, int(n_sub))
    T_dense = _subdivide(T, int(n_sub))

    c_dense = np.empty((len(T_dense), len(x_dense)), dtype=float)
    for m, t_val in enumerate(T_dense):
        t_f = float(t_val)
        for j, x_val in enumerate(x_dense):
            c_dense[m, j] = float(eval_fn(float(x_val), t_f))

    report = audit_call_grid(x_dense, T_dense, c_dense, tol=tol)
    report["n_sub"] = int(n_sub)
    report["dense_shape"] = (len(T_dense), len(x_dense))
    report["x_dense_count"] = len(x_dense)
    report["T_dense_count"] = len(T_dense)
    return report


def audit_quote_fit(
    normalized_quotes: Sequence[Dict[str, Any]],
    eval_fn: Callable[[float, float], float],
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """Check ``c_bid - tol <= eval_fn(x, T) <= c_ask + tol`` on every normalized quote."""
    n_quotes = len(normalized_quotes)
    violations: List[Dict[str, Any]] = []
    max_miss_norm = 0.0
    max_miss_usd = 0.0
    max_miss_spread = 0.0
    n_covered = 0

    for q in normalized_quotes:
        x_val = float(q["x"])
        T_val = float(q["T_years"])
        c_bid = float(q["c_bid"])
        c_ask = float(q["c_ask"])
        df = float(q["D"]) * float(q["F"])
        c_hat = float(eval_fn(x_val, T_val))

        if not math.isfinite(c_hat):
            violations.append({
                "quote_id": q.get("quote_id", ""),
                "expiry_date": q.get("expiry_date", ""),
                "strike": float(q["strike"]),
                "x": x_val,
                "T_years": T_val,
                "option_type": q.get("option_type", ""),
                "c_bid": c_bid,
                "c_ask": c_ask,
                "c_hat": c_hat,
                "miss_norm": math.inf,
                "miss_usd": math.inf,
                "miss_spread": math.inf,
            })
            max_miss_norm = math.inf
            max_miss_usd = math.inf
            max_miss_spread = math.inf
            continue

        miss_norm = max(0.0, c_bid - c_hat, c_hat - c_ask)
        miss_usd = miss_norm * df
        spread = max(c_ask - c_bid, 1e-12)
        miss_spread = (miss_norm / spread) if miss_norm > 0.0 else 0.0

        if miss_norm > max_miss_norm:
            max_miss_norm = miss_norm
        if miss_usd > max_miss_usd:
            max_miss_usd = miss_usd
        if miss_spread > max_miss_spread:
            max_miss_spread = miss_spread

        if miss_norm <= tol:
            n_covered += 1
        else:
            violations.append({
                "quote_id": q.get("quote_id", ""),
                "expiry_date": q.get("expiry_date", ""),
                "strike": float(q["strike"]),
                "x": x_val,
                "T_years": T_val,
                "option_type": q.get("option_type", ""),
                "c_bid": c_bid,
                "c_ask": c_ask,
                "c_hat": c_hat,
                "miss_norm": miss_norm,
                "miss_usd": miss_usd,
                "miss_spread": miss_spread,
            })

    coverage_fraction = (n_covered / n_quotes) if n_quotes > 0 else 1.0
    return {
        "ok": len(violations) == 0,
        "n_quotes": n_quotes,
        "n_covered": n_covered,
        "n_violations": len(violations),
        "coverage_fraction": float(coverage_fraction),
        "max_miss_norm": float(max_miss_norm),
        "max_miss_usd": float(max_miss_usd),
        "max_miss_spread": float(max_miss_spread),
        "violations": violations,
        "tol": float(tol),
    }


# ---------------------------------------------------------------------------
# Exact Combinatorial Vertex Enumerator for Tiny LPs (n_vars <= 8)
# ---------------------------------------------------------------------------

def _deduplicate_parallel_rows(
    A: np.ndarray, b: np.ndarray, tol: float
) -> Tuple[bool, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Normalize rows to unit L2 norm, tighten parallel rows, and flag antiparallel conflicts.

    Returns:
        ``(feasible, A_reduced, b_reduced, antiparallel_pairs)`` where ``antiparallel_pairs``
        lists pairs ``(i, j)`` of opposite-direction rows that are linearly dependent (and thus
        never simultaneously part of an invertible ``n x n`` basis).
    """
    m, _ = A.shape
    norms = np.linalg.norm(A, axis=1)
    kept_dirs: List[np.ndarray] = []
    kept_rhs: List[float] = []

    for i in range(m):
        nrm = float(norms[i])
        if nrm <= 1e-15:
            if float(b[i]) < -tol:
                return False, np.empty((0, A.shape[1])), np.empty((0,)), []
            continue
        u = A[i] / nrm
        rhs = float(b[i]) / nrm

        merged = False
        for k, uk in enumerate(kept_dirs):
            if float(np.dot(u, uk)) >= 1.0 - 1e-12 and float(np.linalg.norm(u - uk)) <= 1e-9:
                # Same direction: tighten RHS
                if rhs < kept_rhs[k]:
                    kept_rhs[k] = rhs
                merged = True
                break
        if not merged:
            kept_dirs.append(u)
            kept_rhs.append(rhs)

    k_len = len(kept_dirs)
    antiparallel_pairs: List[Tuple[int, int]] = []
    for i in range(k_len):
        for j in range(i + 1, k_len):
            if float(np.dot(kept_dirs[i], kept_dirs[j])) <= -1.0 + 1e-12 and float(
                np.linalg.norm(kept_dirs[i] + kept_dirs[j])
            ) <= 1e-9:
                if kept_rhs[i] + kept_rhs[j] < -tol:
                    return False, np.empty((0, A.shape[1])), np.empty((0,)), []
                antiparallel_pairs.append((i, j))

    if k_len == 0:
        return True, np.empty((0, A.shape[1])), np.empty((0,)), []
    return True, np.vstack(kept_dirs), np.array(kept_rhs, dtype=float), antiparallel_pairs


def _check_unbounded_at_vertex(
    A: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    x_opt: np.ndarray,
    tol: float,
) -> bool:
    """Check whether there exists an extreme ray ``d`` with ``A d <= 0`` and ``c^T d < 0``.

    For a pointed polyhedron in ``R^n`` with ``n <= 8``, an extreme ray of the recession cone
    ``{d : A d <= 0}`` is spanned by the 1D nullspace of some ``(n - 1)`` linearly independent
    rows of ``A`` (actually active rows at ``x_opt`` suffice by Minkowski-Weyl, and checking
    ``(n - 1)``-tuples of active rows at ``x_opt`` is exact and fast!).
    """
    n = A.shape[1]
    slack = b - A @ x_opt
    active_idx = np.where(slack <= max(tol * 1e3, 1e-7))[0]
    if len(active_idx) < n:
        return True

    if n == 1:
        # 1D check: d = +1 or d = -1
        for d_val in (1.0, -1.0):
            if np.all(A[:, 0] * d_val <= tol) and c[0] * d_val < -tol:
                return True
        return False

    A_act = A[active_idx]
    # Every edge emanating from x_opt lies in the 1D nullspace of (n-1) active rows.
    for comb in itertools.combinations(range(len(active_idx)), n - 1):
        sub = A_act[list(comb), :]  # (n-1, n)
        _, svals, vt = np.linalg.svd(sub, full_matrices=True)
        if svals[-1] <= 1e-12:
            continue
        d = vt[-1, :]  # unit vector in nullspace of sub
        for sign in (1.0, -1.0):
            dv = sign * d
            if float(np.dot(c, dv)) < -tol and bool(np.all(A @ dv <= tol)):
                return True
    return False


def enumerate_lp_vertices(
    A_ub: Any,
    b_ub: Any,
    c_obj: Any,
    tol: float = 1e-10,
) -> Tuple[str, Optional[float], Optional[np.ndarray], int, List[np.ndarray]]:
    """Exact combinatorial vertex enumerator for tiny LPs ``min c_obj^T x  s.t.  A_ub x <= b_ub``.

    Uses ``itertools.combinations`` over row subsets of size ``n_vars`` (requiring ``1 <= n_vars <= 8``),
    vectorized in NumPy batches after exact parallel-row deduplication and opposite-pair pruning.

    Returns:
        ``(status, optimal_value, optimal_vertex, n_feasible_vertices, vertices)`` where
        ``status`` is one of ``"optimal"``, ``"infeasible"``, or ``"unbounded"``.
    """
    A = np.asarray(A_ub, dtype=float)
    b = np.asarray(b_ub, dtype=float)
    c = np.asarray(c_obj, dtype=float)

    if A.ndim != 2:
        raise ValueError("A_ub must be a 2D array")
    m, n = A.shape
    if b.ndim != 1 or b.shape[0] != m:
        raise ValueError("b_ub must be 1D with length matching A_ub rows")
    if c.ndim != 1 or c.shape[0] != n:
        raise ValueError("c_obj must be 1D with length matching A_ub columns")
    if n < 1 or n > 8:
        raise ValueError(f"enumerate_lp_vertices supports 1 <= n_vars <= 8, got {n}")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b)) and np.all(np.isfinite(c))):
        raise ValueError("A_ub, b_ub, and c_obj must be finite")

    feas_pre, A_red, b_red, anti_pairs = _deduplicate_parallel_rows(A, b, tol=tol)
    if not feas_pre:
        return ("infeasible", None, None, 0, [])

    m_red = A_red.shape[0]
    if m_red < n:
        # Under-constrained: either unbounded or no vertices
        if float(np.linalg.norm(c)) <= tol:
            return ("optimal", 0.0, np.zeros(n, dtype=float), 0, [])
        return ("unbounded", -math.inf, None, 0, [])

    # Build adjacency mask for antiparallel rows (picking both always yields singular A_B).
    anti_map: Dict[int, set] = {}
    for i, j in anti_pairs:
        anti_map.setdefault(i, set()).add(j)
        anti_map.setdefault(j, set()).add(i)

    # Generate valid combinations of size n without antiparallel pairs, solving in vectorized batches.
    def _valid_combos():
        if not anti_map:
            yield from itertools.combinations(range(m_red), n)
        else:
            for comb in itertools.combinations(range(m_red), n):
                conflict = False
                for idx_a in range(n):
                    a_row = comb[idx_a]
                    if a_row in anti_map:
                        bad = anti_map[a_row]
                        for idx_b in range(idx_a + 1, n):
                            if comb[idx_b] in bad:
                                conflict = True
                                break
                        if conflict:
                            break
                if not conflict:
                    yield comb

    raw_vertices: List[np.ndarray] = []
    batch_size = 4096
    combo_iter = _valid_combos()

    while True:
        batch = list(itertools.islice(combo_iter, batch_size))
        if not batch:
            break
        idx_arr = np.array(batch, dtype=np.intp)  # (B, n)
        A_batch = A_red[idx_arr]  # (B, n, n)
        b_batch = b_red[idx_arr]  # (B, n)

        # Quick determinant / singular filter via batched LU / det
        dets = np.linalg.det(A_batch)
        good_mask = np.abs(dets) > 1e-13
        if not np.any(good_mask):
            continue

        A_good = A_batch[good_mask]
        b_good = b_batch[good_mask]
        try:
            X = np.linalg.solve(A_good, b_good[..., None])[..., 0]  # (B_good, n)
        except np.linalg.LinAlgError:
            # Fallback row-by-row if a near-singular matrix slipped past det filter
            sols = []
            for k in range(A_good.shape[0]):
                try:
                    xk = np.linalg.solve(A_good[k], b_good[k])
                    if np.all(np.isfinite(xk)):
                        sols.append(xk)
                except np.linalg.LinAlgError:
                    continue
            if not sols:
                continue
            X = np.vstack(sols)

        # Verify residual & full primal feasibility against original (A, b)
        # Note: checking against A_red, b_red (which are unit-normalized and tighter/equivalent)
        # AND original (A, b) guarantees exact feasibility.
        viol_red = np.max(X @ A_red.T - b_red[None, :], axis=1)
        feas_idx = np.where(viol_red <= tol)[0]
        if len(feas_idx) == 0:
            continue

        X_cand = X[feas_idx]
        viol_orig = np.max(X_cand @ A.T - b[None, :], axis=1)
        # Scale tolerance softly for original unnormalized rows
        row_scales = np.maximum(1.0, np.linalg.norm(A, axis=1))
        scaled_viol = np.max((X_cand @ A.T - b[None, :]) / row_scales[None, :], axis=1)
        ok_idx = np.where((viol_orig <= max(tol, 1e-9)) & (scaled_viol <= tol))[0]
        for idx_k in ok_idx:
            raw_vertices.append(X_cand[idx_k].copy())

    if not raw_vertices:
        return ("infeasible", None, None, 0, [])

    # Deduplicate geometric vertices (degenerate bases produce identical vertices)
    dedup_tol = max(1e-8, tol * 100.0)
    unique_vertices: List[np.ndarray] = []
    for v in raw_vertices:
        is_dup = False
        for u in unique_vertices:
            if float(np.linalg.norm(v - u)) <= dedup_tol:
                is_dup = True
                break
        if not is_dup:
            unique_vertices.append(v)

    # Sort deterministically by objective then lexicographically
    objs = [float(np.dot(c, v)) for v in unique_vertices]
    best_idx = int(np.argmin(objs))
    best_val = objs[best_idx]
    best_vtx = unique_vertices[best_idx].copy()

    # Check if unbounded along an extreme ray from the best vertex
    if _check_unbounded_at_vertex(A_red, b_red, c, best_vtx, tol=tol):
        return ("unbounded", -math.inf, None, len(unique_vertices), unique_vertices)

    return ("optimal", best_val, best_vtx, len(unique_vertices), unique_vertices)


# ---------------------------------------------------------------------------
# Section A.3 Analytical Hand Checks
# ---------------------------------------------------------------------------

def verify_hand_checks() -> Dict[str, Any]:
    """Numerically verify all Section A.3 analytical hand checks.

    1. Negative butterfly on equally spaced strikes:
       ``x = (0.9, 1.0, 1.1), c = (0.13, 0.10, 0.04)`` -> bounds & slopes OK,
       butterfly violation ``0.30`` (slope diff ``-0.30``; ``c1 - 2*c2 + c3 = -0.03 < 0``).
    2. Calendar infeasibility & minimum widening:
       ``x = 1.0, T1: [0.060, 0.062], T2: [0.055, 0.057]`` -> gap ``0.003``;
       min symmetric widening of ``T2`` only = ``0.003`` (``[0.052, 0.060]``, met at ``c1 = c2 = 0.060``);
       min joint equal widening of both = ``0.0015`` (met at ``c1 = c2 = 0.0585``).
    3. Valid uneven grid:
       ``x = (0.85, 0.95, 1.20), c = (0.18, 0.10, 0.02)`` -> passes all bounds, slopes, convexity.
    4. Forward-shift raw-strike traps in BOTH directions:
       (i) ``q = 0.08, r = 0.01`` (decaying ``F(T)``, flat vol ``0.20``): raw ``C(K, T2) < C(K, T1)``
           false calendar alarm while normalized ``c(x, T2) > c(x, T1)``!
       (ii) ``r = 0.12, q = 0.0`` (growing ``F(T)``, falling total variance): raw ``C(K, T2) > C(K, T1)``
           hides true calendar arbitrage ``c(x, T2) < c(x, T1)``!
    """
    # --- Check 1: Negative butterfly ---
    x1 = np.array([0.9, 1.0, 1.1])
    T1 = np.array([0.25])
    c1 = np.array([[0.13, 0.10, 0.04]])
    aud1 = audit_call_grid(x1, T1, c1, tol=1e-10)
    second_diff_1 = float(c1[0, 0] - 2.0 * c1[0, 1] + c1[0, 2])
    slope_diff_1 = float(aud1["residuals"]["min_slope_diff"])
    check1_ok = (
        aud1["max_bound_viol"] <= 1e-12
        and aud1["max_slope_viol"] <= 1e-12
        and not aud1["ok"]
        and abs(aud1["max_butterfly_viol"] - 0.30) <= 1e-12
        and abs(slope_diff_1 - (-0.30)) <= 1e-12
        and abs(second_diff_1 - (-0.03)) <= 1e-12
    )

    # --- Check 2: Calendar infeasibility & minimum widening ---
    # Variables [c1, c2]: 0.060 <= c1 <= 0.062, 0.055 <= c2 <= 0.057, c1 - c2 <= 0
    A_inf = np.array([
        [-1.0,  0.0],
        [ 1.0,  0.0],
        [ 0.0, -1.0],
        [ 0.0,  1.0],
        [ 1.0, -1.0],
    ])
    b_inf = np.array([-0.060, 0.062, -0.055, 0.057, 0.0])
    st_inf, _, _, n_vtx_inf, _ = enumerate_lp_vertices(A_inf, b_inf, np.array([0.0, 0.0]))

    # Min symmetric widening of T2 only: vars [c1, c2, u2], min u2
    # s.t. 0.060 <= c1 <= 0.062, 0.055 - u2 <= c2 <= 0.057 + u2, c1 <= c2, u2 >= 0, u2 <= 0.5
    A_w2 = np.array([
        [-1.0,  0.0,  0.0],
        [ 1.0,  0.0,  0.0],
        [ 0.0, -1.0, -1.0],
        [ 0.0,  1.0, -1.0],
        [ 1.0, -1.0,  0.0],
        [ 0.0,  0.0, -1.0],
        [ 0.0,  0.0,  1.0],
    ])
    b_w2 = np.array([-0.060, 0.062, -0.055, 0.057, 0.0, 0.0, 0.5])
    st_w2, val_w2, vtx_w2, _, _ = enumerate_lp_vertices(A_w2, b_w2, np.array([0.0, 0.0, 1.0]))

    # Min joint equal widening of both T1 and T2: vars [c1, c2, u], min u
    # s.t. 0.060 - u <= c1 <= 0.062 + u, 0.055 - u <= c2 <= 0.057 + u, c1 <= c2, 0 <= u <= 0.5
    A_wb = np.array([
        [-1.0,  0.0, -1.0],
        [ 1.0,  0.0, -1.0],
        [ 0.0, -1.0, -1.0],
        [ 0.0,  1.0, -1.0],
        [ 1.0, -1.0,  0.0],
        [ 0.0,  0.0, -1.0],
        [ 0.0,  0.0,  1.0],
    ])
    b_wb = np.array([-0.060, 0.062, -0.055, 0.057, 0.0, 0.0, 0.5])
    st_wb, val_wb, vtx_wb, _, _ = enumerate_lp_vertices(A_wb, b_wb, np.array([0.0, 0.0, 1.0]))

    check2_ok = (
        st_inf == "infeasible"
        and n_vtx_inf == 0
        and st_w2 == "optimal"
        and val_w2 is not None
        and vtx_w2 is not None
        and abs(val_w2 - 0.003) <= 1e-12
        and abs(float(vtx_w2[0]) - 0.060) <= 1e-12
        and abs(float(vtx_w2[1]) - 0.060) <= 1e-12
        and st_wb == "optimal"
        and val_wb is not None
        and vtx_wb is not None
        and abs(val_wb - 0.0015) <= 1e-12
        and abs(float(vtx_wb[0]) - 0.0585) <= 1e-12
        and abs(float(vtx_wb[1]) - 0.0585) <= 1e-12
    )

    # --- Check 3: Valid uneven grid ---
    x3 = np.array([0.85, 0.95, 1.20])
    T3 = np.array([0.25])
    c3 = np.array([[0.18, 0.10, 0.02]])
    aud3 = audit_call_grid(x3, T3, c3, tol=1e-10)
    check3_ok = (
        aud3["ok"]
        and aud3["max_total_viol"] <= 1e-12
        and abs(aud3["residuals"]["min_slope_diff"] - (-0.80 - (-0.82 / 0.85))) <= 1e-12
    )

    # --- Check 4(i): Forward-shift trap (false raw calendar alarm under decaying forward) ---
    # S=100, K=90, q=0.08, r=0.01, flat sigma=0.20, T1=0.5, T2=1.0
    S_t1, K_t1, r_t1, q_t1, sig_t1, Ta_1, Tb_1 = 100.0, 90.0, 0.01, 0.08, 0.20, 0.5, 1.0
    C_raw_1a = bsm_call_price(S_t1, K_t1, Ta_1, r_t1, q_t1, sig_t1)
    C_raw_1b = bsm_call_price(S_t1, K_t1, Tb_1, r_t1, q_t1, sig_t1)
    c_norm_1a = bsm_norm_call(1.0, Ta_1, sig_t1)
    c_norm_1b = bsm_norm_call(1.0, Tb_1, sig_t1)
    trap1_ok = (C_raw_1b < C_raw_1a) and (c_norm_1b > c_norm_1a)

    # --- Check 4(ii): Forward-shift trap (hidden true calendar arbitrage under growing forward) ---
    # S=100, K=100, r=0.12, q=0.0, falling total variance: w1=0.30^2*0.5=0.045 > w2=0.20^2*1.0=0.040
    S_t2, K_t2, r_t2, q_t2, Ta_2, Tb_2, sig_2a, sig_2b = 100.0, 100.0, 0.12, 0.0, 0.5, 1.0, 0.30, 0.20
    C_raw_2a = bsm_call_price(S_t2, K_t2, Ta_2, r_t2, q_t2, sig_2a)
    C_raw_2b = bsm_call_price(S_t2, K_t2, Tb_2, r_t2, q_t2, sig_2b)
    c_norm_2a = bsm_norm_call(1.0, Ta_2, sig_2a)
    c_norm_2b = bsm_norm_call(1.0, Tb_2, sig_2b)
    trap2_ok = (C_raw_2b > C_raw_2a) and (c_norm_2b < c_norm_2a)

    return {
        "ok": bool(check1_ok and check2_ok and check3_ok and trap1_ok and trap2_ok),
        "negative_butterfly": {
            "ok": bool(check1_ok),
            "x": x1.tolist(),
            "c": c1[0].tolist(),
            "second_diff": second_diff_1,
            "slope_diff": slope_diff_1,
            "max_butterfly_viol": aud1["max_butterfly_viol"],
            "audit": aud1,
        },
        "calendar_widening": {
            "ok": bool(check2_ok),
            "infeasible_gap": 0.060 - 0.057,
            "infeasible_status": st_inf,
            "t2_only_min_widening": float(val_w2) if val_w2 is not None else None,
            "t2_only_interval": [0.055 - float(val_w2), 0.057 + float(val_w2)] if val_w2 is not None else None,
            "t2_only_point": vtx_w2[:2].tolist() if vtx_w2 is not None else None,
            "joint_min_widening": float(val_wb) if val_wb is not None else None,
            "joint_point": vtx_wb[:2].tolist() if vtx_wb is not None else None,
        },
        "uneven_valid_grid": {
            "ok": bool(check3_ok),
            "x": x3.tolist(),
            "c": c3[0].tolist(),
            "audit": aud3,
        },
        "forward_shift_trap_false_alarm": {
            "ok": bool(trap1_ok),
            "S": S_t1,
            "K": K_t1,
            "r": r_t1,
            "q": q_t1,
            "sigma": sig_t1,
            "T1": Ta_1,
            "T2": Tb_1,
            "C_raw_T1": C_raw_1a,
            "C_raw_T2": C_raw_1b,
            "raw_diff": C_raw_1b - C_raw_1a,
            "c_norm_x1_T1": c_norm_1a,
            "c_norm_x1_T2": c_norm_1b,
            "norm_diff": c_norm_1b - c_norm_1a,
        },
        "forward_shift_trap_hidden_arb": {
            "ok": bool(trap2_ok),
            "S": S_t2,
            "K": K_t2,
            "r": r_t2,
            "q": q_t2,
            "T1": Ta_2,
            "T2": Tb_2,
            "sigma1": sig_2a,
            "sigma2": sig_2b,
            "w1": sig_2a * sig_2a * Ta_2,
            "w2": sig_2b * sig_2b * Tb_2,
            "C_raw_T1": C_raw_2a,
            "C_raw_T2": C_raw_2b,
            "raw_diff": C_raw_2b - C_raw_2a,
            "c_norm_x1_T1": c_norm_2a,
            "c_norm_x1_T2": c_norm_2b,
            "norm_diff": c_norm_2b - c_norm_2a,
        },
    }


# ---------------------------------------------------------------------------
# Unsafe Interpolation Counterexamples
# ---------------------------------------------------------------------------

def _natural_cubic_spline_coeffs(
    x_knots: np.ndarray, y_knots: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy natural cubic spline solver (tridiagonal Thomas algorithm).

    Returns ``(a, b, c, d)`` of length ``n - 1`` such that on ``[x_i, x_{i+1}]`` with ``t = x - x_i``:
        ``S_i(x) = a[i] + b[i]*t + c[i]*t^2 + d[i]*t^3``
        ``S_i''(x) = 2*c[i] + 6*d[i]*t``.
    """
    x = np.asarray(x_knots, dtype=float)
    y = np.asarray(y_knots, dtype=float)
    n = len(x)
    if n < 3:
        raise ValueError("Natural cubic spline requires at least 3 knots")
    h = np.diff(x)
    if np.any(h <= 0.0):
        raise ValueError("Knots must be strictly increasing")

    # Build tridiagonal system for c[0..n-1] with natural boundary c[0] = c[n-1] = 0
    diag = np.ones(n, dtype=float)
    lower = np.zeros(n - 1, dtype=float)
    upper = np.zeros(n - 1, dtype=float)
    rhs = np.zeros(n, dtype=float)

    for i in range(1, n - 1):
        lower[i - 1] = h[i - 1]
        diag[i] = 2.0 * (h[i - 1] + h[i])
        upper[i] = h[i]
        rhs[i] = 3.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])

    # Thomas algorithm forward elimination
    c_full = np.zeros(n, dtype=float)
    d_mod = diag.copy()
    rhs_mod = rhs.copy()
    for i in range(1, n):
        w = lower[i - 1] / d_mod[i - 1]
        d_mod[i] -= w * upper[i - 1]
        rhs_mod[i] -= w * rhs_mod[i - 1]
    c_full[n - 1] = rhs_mod[n - 1] / d_mod[n - 1]
    for i in range(n - 2, -1, -1):
        c_full[i] = (rhs_mod[i] - upper[i] * c_full[i + 1]) / d_mod[i]

    a = y[:-1].copy()
    b = np.diff(y) / h - h * (2.0 * c_full[:-1] + c_full[1:]) / 3.0
    c = c_full[:-1].copy()
    d = np.diff(c_full) / (3.0 * h)
    return a, b, c, d


def _eval_natural_cubic_spline(
    x_knots: np.ndarray,
    coeffs: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    x_val: float,
) -> float:
    """Evaluate natural cubic spline at scalar ``x_val``."""
    a, b, c, d = coeffs
    idx = int(np.searchsorted(x_knots, x_val, side="right")) - 1
    idx = max(0, min(len(a) - 1, idx))
    t = float(x_val) - float(x_knots[idx])
    return float(a[idx] + t * (b[idx] + t * (c[idx] + t * d[idx])))


def _invert_total_var_otm_call(x: float, c_target: float) -> float:
    """High-precision bisection for BSM implied total variance ``w`` from normalized call ``c(x)`` (``x >= 1``)."""
    lo, hi = 1e-14, 30.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if bsm_norm_call_from_total_var(x, mid) < c_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gatheral_jacquier_g(
    k: np.ndarray, w: np.ndarray, wp: np.ndarray, wpp: np.ndarray
) -> np.ndarray:
    """Gatheral & Jacquier (2014) butterfly density factor ``g(k)``."""
    return (1.0 - (k * wp) / (2.0 * w)) ** 2 - 0.25 * (wp ** 2) * (1.0 / w + 0.25) + 0.5 * wpp


def build_interpolation_counterexamples() -> Dict[str, Any]:
    """Construct two rigorous counterexamples proving naive interpolation breaks no-arbitrage.

    (a) Natural cubic spline across strikes between strictly convex BSM knots yields negative
        butterfly density ``c''(x) < 0`` inside a cell (caught by ``audit_interpolated_cells``).
    (b) Linear total-variance interpolation ``w(k, T)`` across maturities between two individually
        butterfly-free, strictly calendar-ordered slices yields negative Gatheral-Jacquier
        ``g(k) < 0`` and negative call-price butterfly convexity at midpoint maturity, whereas
        linear interpolation in normalized call price ``c(x, T)`` preserves no-arbitrage!
    """
    # --- Counterexample (a): Natural cubic spline across strikes ---
    x_knots = np.array([0.70, 0.90, 0.96, 1.00, 1.04, 1.25, 1.50], dtype=float)
    T_spline = np.array([0.05], dtype=float)
    sigma_spline = 0.20
    c_knots = np.array([[bsm_norm_call(float(x), float(T_spline[0]), sigma_spline) for x in x_knots]])

    knots_audit = audit_call_grid(x_knots, T_spline, c_knots, tol=1e-10)
    coeffs = _natural_cubic_spline_coeffs(x_knots, c_knots[0])
    _, _, c_coef, d_coef = coeffs

    # Compute analytic minimum second derivative S''(x) = 2*c_i + 6*d_i*t inside all cells
    min_d2 = math.inf
    min_d2_x = float(x_knots[0])
    for i in range(len(x_knots) - 1):
        h_i = float(x_knots[i + 1] - x_knots[i])
        # Linear function on [0, h_i] attains extremum at endpoints t=0 or t=h_i
        for t_end in (0.0, h_i):
            d2_val = 2.0 * float(c_coef[i]) + 6.0 * float(d_coef[i]) * t_end
            if d2_val < min_d2:
                min_d2 = d2_val
                min_d2_x = float(x_knots[i] + t_end)

    spline_cell_audit = audit_interpolated_cells(
        x_knots,
        T_spline,
        lambda x_v, _t_v: _eval_natural_cubic_spline(x_knots, coeffs, x_v),
        n_sub=10,
        tol=1e-10,
    )
    ce_a_ok = bool(knots_audit["ok"]) and (not spline_cell_audit["ok"]) and (min_d2 < -0.1)

    # --- Counterexample (b): Linear total-variance interpolation across maturities ---
    # Exact martingale bimodal lognormal mixture at T1 = 0.25 (strictly positive density f_1(x) > 0
    # and Gatheral-Jacquier g_1(k) > 0 analytically everywhere on (0, +inf)!) paired with a flat BSM
    # slice at T2 = 1.0 whose total variance satisfies w_2(k) > w_1(k) strictly everywhere
    # (zero calendar arbitrage). Blending linearly in total variance w_mid = 0.5*(w_1 + w_2)
    # activates the negative cross term -(w_2 - w_1)*(w_2'' - w_1'')/8 where w_1'' < 0, driving
    # BOTH g_mid(k) < 0 AND call-price butterfly convexity < 0 at midpoint maturity!
    # By contrast, linear interpolation in normalized call prices c_mid = 0.5*(c_1 + c_2) stays
    # strictly arbitrage-free!
    wt2, mu2 = 0.01, 5.0
    wt1 = 1.0 - wt2
    mu1 = (1.0 - wt2 * mu2) / wt1  # exact martingale: wt1*mu1 + wt2*mu2 = 1.0
    sd1, sd2 = 0.03, 0.03
    T1_val, T2_val = 0.25, 1.0
    T_mid_val = 0.5 * (T1_val + T2_val)

    ks = np.linspace(1.20, 1.75, 551)  # dk = 0.001
    xs = np.exp(ks)
    dk = float(ks[1] - ks[0])

    w1 = np.empty_like(ks)
    c1_arr = np.empty_like(ks)
    g1_analytic = np.empty_like(ks)
    for i, x_val in enumerate(xs):
        xf = float(x_val)
        c_mix = 0.0
        pdf_mix = 0.0
        for wt, mu, sd in ((wt1, mu1, sd1), (wt2, mu2, sd2)):
            w_comp = sd * sd
            c_mix += wt * mu * bsm_norm_call_from_total_var(xf / mu, w_comp)
            z = (math.log(xf / mu) + 0.5 * w_comp) / sd
            pdf_mix += wt * _norm_pdf(z) / (xf * sd)
        c1_arr[i] = c_mix
        w_imp = _invert_total_var_otm_call(xf, c_mix)
        w1[i] = w_imp
        s_imp = math.sqrt(w_imp)
        d2_imp = -float(ks[i]) / s_imp - 0.5 * s_imp
        # Exact Breeden-Litzenberger identity: c''(x) = pdf_mix = phi(d2)/(x*sqrt(w)) * g(k)
        g1_analytic[i] = pdf_mix * xf * s_imp / max(_norm_pdf(d2_imp), 1e-300)

    # Slice 2 at T2 > T1: flat BSM with total variance strictly > w1 everywhere (g_2(k) == 1.0 > 0)
    w2_level = float(np.max(w1)) + 0.15
    w2 = np.full_like(w1, w2_level)
    c2_arr = np.array([bsm_norm_call_from_total_var(float(xf), w2_level) for xf in xs])

    # Midpoint via linear total-variance interpolation: w_mid = 0.5*(w1 + w2)
    w_mid = 0.5 * (w1 + w2)
    wp_mid = np.gradient(w_mid, dk)
    wpp_mid = np.gradient(wp_mid, dk)
    g_mid = gatheral_jacquier_g(ks, w_mid, wp_mid, wpp_mid)
    c_mid_lin_w = np.array([bsm_norm_call_from_total_var(float(xf), float(wv)) for xf, wv in zip(xs, w_mid)])

    # Midpoint via linear normalized call-price interpolation: c_mid = 0.5*(c1 + c2)
    c_mid_lin_c = 0.5 * (c1_arr + c2_arr)

    # Audit endpoint 2-slice grid, midpoint linear-w slice, and midpoint linear-c slice
    endpoints_audit = audit_call_grid(xs, np.array([T1_val, T2_val]), np.vstack([c1_arr, c2_arr]), tol=1e-10)
    mid_lin_w_audit = audit_call_grid(xs, np.array([T_mid_val]), c_mid_lin_w.reshape(1, -1), tol=1e-10)
    mid_lin_c_audit = audit_call_grid(xs, np.array([T_mid_val]), c_mid_lin_c.reshape(1, -1), tol=1e-10)

    # Trim 5 boundary finite-difference points when reporting g_mid minimum
    inner = slice(5, -5)
    min_g_mid_idx = 5 + int(np.argmin(g_mid[inner]))
    min_g_mid = float(g_mid[min_g_mid_idx])
    min_g_mid_k = float(ks[min_g_mid_idx])

    ce_b_ok = (
        bool(endpoints_audit["ok"])
        and float(np.min(g1_analytic)) > 0.0
        and float(np.min(w2 - w1)) > 0.0
        and min_g_mid < -0.1
        and (not mid_lin_w_audit["ok"])
        and mid_lin_w_audit["max_butterfly_viol"] > 0.0
        and bool(mid_lin_c_audit["ok"])
    )

    return {
        "ok": bool(ce_a_ok and ce_b_ok),
        "natural_cubic_spline_butterfly": {
            "ok": bool(ce_a_ok),
            "x_knots": x_knots.tolist(),
            "T": float(T_spline[0]),
            "sigma": sigma_spline,
            "knots_ok": bool(knots_audit["ok"]),
            "cells_ok": bool(spline_cell_audit["ok"]),
            "min_second_derivative": float(min_d2),
            "min_second_derivative_x": float(min_d2_x),
            "max_cell_butterfly_viol": float(spline_cell_audit["max_butterfly_viol"]),
            "knots_audit": knots_audit,
            "cell_audit": spline_cell_audit,
        },
        "linear_total_variance_butterfly": {
            "ok": bool(ce_b_ok),
            "T1": T1_val,
            "T2": T2_val,
            "T_mid": T_mid_val,
            "endpoints_ok": bool(endpoints_audit["ok"]),
            "min_g1_analytic": float(np.min(g1_analytic)),
            "min_g2_analytic": 1.0,
            "min_calendar_w_diff": float(np.min(w2 - w1)),
            "min_g_mid": min_g_mid,
            "min_g_mid_k": min_g_mid_k,
            "min_g_mid_x": float(math.exp(min_g_mid_k)),
            "linear_w_mid_ok": bool(mid_lin_w_audit["ok"]),
            "linear_w_max_butterfly_viol": float(mid_lin_w_audit["max_butterfly_viol"]),
            "linear_price_mid_ok": bool(mid_lin_c_audit["ok"]),
            "mechanism_note": (
                "Qualitative mixing convexity gap: Gatheral & Jacquier's butterfly density g(k) "
                "is non-concave in (w, w', w''). When a strictly arbitrage-free slice with localized "
                "negative total-variance curvature w1''(k) < 0 (exact bimodal lognormal mixture) is "
                "blended linearly in total variance with a smoother calendar-ordered slice w2 > w1, "
                "the midpoint total variance can drive g_mid(k) < 0 and violate call convexity, "
                "whereas linear call-price interpolation stays arbitrage-free."
            ),
        },
    }


# --------------------------------------------------------------------------------------
# 7. Independent Output-Price Static No-Arbitrage Checker (OE-80.1)
# --------------------------------------------------------------------------------------
def audit_repriced_scenario_outputs(
    scenario_records: Sequence[Mapping[str, Any]],
    *,
    tol: float = 1e-7,
) -> Dict[str, Any]:
    """Independently audit delivered repriced surface option marks for static no-arbitrage.

    Operates purely on delivered output prices and contract/market metadata (never calls
    ``oe40_risk`` or ``oe80_surface``). Groups usable ``ok == True`` option marks by
    ``(scenario_key, surface_id, underlying, stickiness, spot_shocked, rate, dividend)``
    and converts each delivered call or put price into shocked normalized call coordinates:
      ``D = exp(-r * T)``, ``F_sh = S_sh * exp((r - q) * T)``, ``x_sh = K / F_sh``,
      call ``c_sh = price / (D * F_sh)``, put ``c_sh = price / (D * F_sh) + 1 - x_sh``.

    Checks, within each cohort (independent of position IDs, row order, or quantities):
      1. Pointwise bounds: ``max(0, 1 - x_sh) - tol <= c_sh <= 1 + tol``.
      2. Duplicate strike & call-put parity consistency: ``|x_a - x_b| <= 1e-12 => |c_a - c_b| <= tol``.
      3. Adjacent vertical slopes (with left anchor ``(0, 1)``):
         ``c_j - c_{j-1} <= tol`` and ``(c_{j-1} - c_j) - (x_j - x_{j-1}) <= tol``.
      4. Unequal-spacing butterfly convexity on every consecutive triple (incl. left anchor ``(0, 1)``):
         ``c_mid - c_chord <= tol``.
      5. Across sorted expiries ``T_a < T_b``: fixed-``x`` calendar monotonicity
         (``|x_a - x_b| <= 1e-9 => c_a - c_b <= tol``) and convex-chord calendar dominance
         (``x_{b,j} <= x_a <= x_{b,j+1} => c_a - c_b_chord <= tol``, incl. anchor ``(0, 1)``).
    """
    cohorts: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    n_records = 0
    max_bound = 0.0
    max_parity = 0.0
    max_slope = 0.0
    max_bfly = 0.0
    max_cal = 0.0
    violations: List[Dict[str, Any]] = []

    for idx, rec in enumerate(scenario_records):
        if not rec.get("ok", True):
            continue
        opt_type = str(rec.get("option_type", "")).lower()
        if opt_type not in ("call", "put"):
            continue
        rec_id = str(rec.get("id", f"rec_{idx}"))
        scen_key = rec.get("scenario_key", "default")
        surf_id = str(rec.get("surface_id", rec.get("slice_id", "")))
        und = str(rec.get("underlying", ""))
        stick = str(rec.get("stickiness_rule", rec.get("smile_stickiness", "")))

        price = rec.get("unit_price")
        if price is None or not _is_finite_number(price):
            n_records += 1
            violations.append({
                "type": "nonfinite_or_missing_price",
                "scenario_key": scen_key,
                "surface_id": surf_id,
                "underlying": und,
                "unit_price": None if price is None else str(price),
                "leg_ids": [rec_id],
            })
            continue
        strike = rec.get("strike")
        expiry = rec.get("expiry")
        spot_sh = rec.get("spot_shocked")
        rate = rec.get("rate")
        div = rec.get("dividend")
        if not all(_is_finite_number(v) for v in (strike, expiry, spot_sh, rate, div)):
            n_records += 1
            violations.append({
                "type": "nonfinite_or_missing_price",
                "scenario_key": scen_key,
                "surface_id": surf_id,
                "underlying": und,
                "detail": "nonfinite_contract_or_market_metadata",
                "leg_ids": [rec_id],
            })
            continue
        K = float(strike)
        T = float(expiry)
        S_sh = float(spot_sh)
        r = float(rate)
        q = float(div)
        if K <= 0.0 or T <= 0.0 or S_sh <= 0.0:
            continue

        D = math.exp(-r * T)
        F_sh = S_sh * math.exp((r - q) * T)
        DF = D * F_sh
        if not math.isfinite(DF) or DF <= 0.0:
            n_records += 1
            violations.append({
                "type": "nonfinite_or_missing_price",
                "scenario_key": scen_key,
                "surface_id": surf_id,
                "underlying": und,
                "detail": f"nonfinite_or_nonpositive_DF={DF!r}",
                "leg_ids": [rec_id],
            })
            continue
        x_sh = K / F_sh
        p_u = float(price)
        c_sh = (p_u / DF) if opt_type == "call" else (p_u / DF + 1.0 - x_sh)
        if not math.isfinite(x_sh) or not math.isfinite(c_sh):
            n_records += 1
            violations.append({
                "type": "nonfinite_or_missing_price",
                "scenario_key": scen_key,
                "surface_id": surf_id,
                "underlying": und,
                "detail": f"nonfinite_normalized_price(x={x_sh!r},c={c_sh!r})",
                "leg_ids": [rec_id],
            })
            continue

        ckey = (
            scen_key,
            surf_id,
            und,
            stick,
            round(S_sh, 12),
            round(r, 12),
            round(q, 12),
        )
        cohorts.setdefault(ckey, []).append({
            "id": rec_id,
            "option_type": opt_type,
            "strike": K,
            "T": T,
            "T_key": round(T, 12),
            "x": x_sh,
            "c": c_sh,
            "unit_price": p_u,
            "DF": DF,
        })
        n_records += 1

    for ckey in sorted(cohorts.keys(), key=lambda t: str(t)):
        items = cohorts[ckey]
        by_exp: Dict[float, List[Dict[str, Any]]] = {}
        for it in items:
            by_exp.setdefault(it["T_key"], []).append(it)

        sorted_T_keys = sorted(by_exp.keys())
        # Per-expiry deduplicated anchor-prepended points for calendar dominance checks
        exp_points: Dict[float, List[Tuple[float, float, List[str]]]] = {}

        for T_k in sorted_T_keys:
            slice_items = sorted(by_exp[T_k], key=lambda d: (d["x"], d["id"]))

            # 1. Pointwise bounds
            for it in slice_items:
                lb = max(0.0, 1.0 - it["x"])
                v_lo = max(0.0, lb - it["c"])
                v_hi = max(0.0, it["c"] - 1.0)
                vb = max(v_lo, v_hi)
                if math.isfinite(vb) and vb > max_bound:
                    max_bound = vb
                if not math.isfinite(vb) or vb > tol:
                    violations.append({
                        "type": "bound",
                        "cohort_key": ckey,
                        "T_key": T_k,
                        "T": it["T"],
                        "x": it["x"],
                        "c": it["c"],
                        "residual": vb if math.isfinite(vb) else None,
                        "leg_ids": [it["id"]],
                    })

            # 2. Cluster duplicate strikes / call-put parity (|x_a - x_b| <= 1e-12)
            clusters: List[List[Dict[str, Any]]] = []
            for it in slice_items:
                if clusters and abs(it["x"] - clusters[-1][0]["x"]) <= 1e-12:
                    clusters[-1].append(it)
                else:
                    clusters.append([it])

            uniq_pts: List[Tuple[float, float, List[str]]] = []
            for cl in clusters:
                cs = [d["c"] for d in cl]
                xs = [d["x"] for d in cl]
                ids = sorted(d["id"] for d in cl)
                spread_c = max(cs) - min(cs)
                if spread_c > max_parity:
                    max_parity = spread_c
                if spread_c > tol:
                    violations.append({
                        "type": "duplicate_or_parity",
                        "cohort_key": ckey,
                        "T_key": T_k,
                        "T": cl[0]["T"],
                        "x": float(sum(xs) / len(xs)),
                        "c": float(sum(cs) / len(cs)),
                        "residual": float(spread_c),
                        "leg_ids": ids,
                    })
                uniq_pts.append((float(sum(xs) / len(xs)), float(sum(cs) / len(cs)), ids))

            # Prepend left anchor (0.0, 1.0)
            pts_with_anchor: List[Tuple[float, float, List[str]]] = [(0.0, 1.0, ["ANCHOR_0"])] + uniq_pts
            exp_points[T_k] = pts_with_anchor

            # 3. Adjacent vertical slopes
            for j in range(1, len(pts_with_anchor)):
                x0, c0, ids0 = pts_with_anchor[j - 1]
                x1, c1, ids1 = pts_with_anchor[j]
                dx = x1 - x0
                if dx <= 0.0:
                    continue
                v_up = max(0.0, c1 - c0)
                v_dn = max(0.0, (c0 - c1) - dx)
                vs = max(v_up, v_dn)
                if vs > max_slope:
                    max_slope = vs
                if vs > tol:
                    violations.append({
                        "type": "vertical_slope",
                        "cohort_key": ckey,
                        "T_key": T_k,
                        "T": slice_items[0]["T"],
                        "x": x1,
                        "c": c1,
                        "residual": float(vs),
                        "leg_ids": sorted(set(ids0 + ids1)),
                    })

            # 4. Unequal-spacing butterfly convexity on every consecutive triple (incl. left anchor)
            for j in range(1, len(pts_with_anchor) - 1):
                x0, c0, ids0 = pts_with_anchor[j - 1]
                x1, c1, ids1 = pts_with_anchor[j]
                x2, c2, ids2 = pts_with_anchor[j + 1]
                span = x2 - x0
                if span <= 0.0:
                    continue
                lam = (x1 - x0) / span
                c_chord = (1.0 - lam) * c0 + lam * c2
                v_bf = max(0.0, c1 - c_chord)
                if v_bf > max_bfly:
                    max_bfly = v_bf
                if v_bf > tol:
                    violations.append({
                        "type": "butterfly",
                        "cohort_key": ckey,
                        "T_key": T_k,
                        "T": slice_items[0]["T"],
                        "x": x1,
                        "c": c1,
                        "c_chord": float(c_chord),
                        "residual": float(v_bf),
                        "leg_ids": sorted(set(ids0 + ids1 + ids2)),
                    })

        # 5. Cross-expiry calendar monotonicity (fixed-x & convex-chord dominance)
        for ia in range(len(sorted_T_keys)):
            T_a = sorted_T_keys[ia]
            pts_a = exp_points[T_a][1:]  # exclude anchor (0, 1)
            for ib in range(ia + 1, len(sorted_T_keys)):
                T_b = sorted_T_keys[ib]
                pts_b = exp_points[T_b]  # includes anchor (0, 1)
                xb_arr = [p[0] for p in pts_b]
                for xa, ca, idsa in pts_a:
                    # Check exact fixed-x match first (|x_a - x_b| <= 1e-9)
                    matched_exact = False
                    for xb, cb, idsb in pts_b[1:]:
                        if abs(xa - xb) <= 1e-9:
                            matched_exact = True
                            vc = max(0.0, ca - cb)
                            if vc > max_cal:
                                max_cal = vc
                            if vc > tol:
                                violations.append({
                                    "type": "calendar_fixed_x",
                                    "cohort_key": ckey,
                                    "T_a_key": T_a,
                                    "T_b_key": T_b,
                                    "x": xa,
                                    "c_a": ca,
                                    "c_b": cb,
                                    "residual": float(vc),
                                    "leg_ids": sorted(set(idsa + idsb)),
                                })
                            break
                    if matched_exact:
                        continue
                    # Convex-chord calendar dominance: x_{b,j} <= x_a <= x_{b,j+1}
                    if xb_arr[0] <= xa <= xb_arr[-1]:
                        j = int(np.searchsorted(xb_arr, xa, side="right")) - 1
                        j = max(0, min(len(pts_b) - 2, j))
                        xb0, cb0, idsb0 = pts_b[j]
                        xb1, cb1, idsb1 = pts_b[j + 1]
                        if xb1 > xb0:
                            lam = (xa - xb0) / (xb1 - xb0)
                            cb_chord = (1.0 - lam) * cb0 + lam * cb1
                            vc = max(0.0, ca - cb_chord)
                            if vc > max_cal:
                                max_cal = vc
                            if vc > tol:
                                violations.append({
                                    "type": "calendar_chord",
                                    "cohort_key": ckey,
                                    "T_a_key": T_a,
                                    "T_b_key": T_b,
                                    "x": xa,
                                    "c_a": ca,
                                    "c_b_chord": float(cb_chord),
                                    "residual": float(vc),
                                    "leg_ids": sorted(set(idsa + idsb0 + idsb1)),
                                })

    max_total = max(max_bound, max_parity, max_slope, max_bfly, max_cal)
    return {
        "ok": len(violations) == 0,
        "tol": float(tol),
        "n_cohorts_checked": len(cohorts),
        "n_records_checked": int(n_records),
        "max_bound_viol": float(max_bound),
        "max_parity_viol": float(max_parity),
        "max_slope_viol": float(max_slope),
        "max_butterfly_viol": float(max_bfly),
        "max_calendar_viol": float(max_cal),
        "max_total_viol": float(max_total),
        "n_violations": len(violations),
        "violations": violations[:50],
    }
