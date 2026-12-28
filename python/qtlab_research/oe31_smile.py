"""OE-31: Single-Expiry Implied-Volatility Smile Fitting, No-Arbitrage Diagnostics, and Held-Out Evaluation.

Implements the frozen pre-analysis specification in ``docs/oe31_spec.md`` (task ``OE-31`` / ``OE-31-BLD``).
Consumes the OE-30 eligibility ledger (``outputs/oe30/oe30_row_ledger.parquet``) and the compiled C++17
``bsm_pricer_cli --batch-stdin`` binary unchanged.

Models compared on held-out interior strikes (with wings always in training):
  * (a) ``FLAT``: mean of call and put mid-IV at training strike nearest forward ``F`` (ties -> lower strike).
  * (b) ``QTV``: constrained total-variance quadratic ``w(k) = c0 + c1*k + c2*k^2`` (``c2 >= 0``, ``w > 0`` on
        training range), delta-method weighted ``w_i / (2*sigma_i*T)^2``, exact 3-param active-set QP.
  * (c) ``SVI``: raw SVI ``w(k) = a + b*(rho*(k-m) + sqrt((k-m)^2 + sigma^2))`` fitted via deterministic
        quasi-explicit Zeliade 21x21 grid + Nelder-Mead (<= 2,000 evals), enforcing non-negativity, Lee wing
        bound ``b*(1+|rho|) <= 2``, and Gatheral-Jacquier butterfly density ``min g(k) >= -1e-10`` on 1,001
        grid points over ``[k_min - 0.5*Delta, k_max + 0.5*Delta]``. Failures are counted by exact reason
        with zero imputation in the SVI column.

Data-reuse disclosure: off-ATM strikes have never been priced or inverted in M1C-M2B, while the calendar dates
themselves were previously inspected; all outputs carry ``dates_previously_inspected = True``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import m1b_quotes_study as ms
from . import m1c_stocks_study as st
from . import m1d_data as dd
from . import m1d_extreme_vol_study as m1d
from . import oe30_chain_report as oe30
from .pricer_bridge import BatchPricerBridge, american_price_request

# --------------------------------------------------------------------------------------
# Frozen specification constants (docs/oe31_spec.md)
# --------------------------------------------------------------------------------------
SPEC_REF = "docs/oe31_spec.md"
STEPS_SCORING = 500
BAND_FLOOR = 0.0025          # 0.25 vol pt floor on OTM bid-ask band
WEIGHT_CAP_MULT = 10.0       # cap weights at 10x slice median
DENSE_GRID_N = 1001
BUTTERFLY_TOL = -1e-10
CE_ARB_SLACK_REL = 1e-12
SVI_GRID_N = 21
SVI_SIGMA_MIN = 1e-3
SVI_SIGMA_MAX = 1.0
SVI_NM_MAX_EVALS = 2000
SVI_RHO_CAP = 1.0 - 1e-6

BOOT_SEED = st.BOOT_SEED               # 20260301
BOOT_RESAMPLES = st.BOOT_RESAMPLES     # 10_000
PRIMARY_BLOCK = st.PRIMARY_BLOCK       # 6
SENSITIVITY_BLOCKS: Tuple[int, ...] = tuple(sorted(st.SENSITIVITY_BLOCKS))  # (2, 4, 6, 8, 12)

SVI_FAILURE_REASONS: Tuple[str, ...] = (
    "nonconvergence",
    "constraint_violation",
    "w_nonpositive",
    "butterfly_violation",
    "insufficient_points",
)


# --------------------------------------------------------------------------------------
# 1. Exact BSM European Call & SVI / QTV Analytic Formulae (§1, §4, §5)
# --------------------------------------------------------------------------------------
def _ncdf_vec(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=float)
    inv_s2 = 1.0 / math.sqrt(2.0)
    return 0.5 * np.vectorize(math.erfc)(-v * inv_s2)


def bsm_call_price(S: float, K: np.ndarray | float, T: float, r: float, q: float, sigma: np.ndarray | float) -> np.ndarray:
    """Exact European BSM call price ``C^E(K)`` for de-Americanised static no-arbitrage checks (§5)."""
    k_arr = np.asarray(K, dtype=float)
    s_arr = np.asarray(sigma, dtype=float)
    k_b, s_b = np.broadcast_arrays(k_arr, s_arr)
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    if T <= 0.0:
        return np.maximum(S - k_b, 0.0)
    out = np.empty_like(k_b, dtype=float)
    zero_m = s_b <= 0.0
    if np.any(zero_m):
        out[zero_m] = np.maximum(S * disc_q - k_b[zero_m] * disc_r, 0.0)
    pos_m = ~zero_m
    if np.any(pos_m):
        sv = s_b[pos_m] * math.sqrt(T)
        d1 = (np.log(S / k_b[pos_m]) + (r - q + 0.5 * s_b[pos_m] ** 2) * T) / sv
        d2 = d1 - sv
        out[pos_m] = S * disc_q * _ncdf_vec(d1) - k_b[pos_m] * disc_r * _ncdf_vec(d2)
    return out


def svi_eval(k: np.ndarray | float, a: float, b: float, rho: float, m: float, sigma: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(w, w', w'')`` for raw SVI at log-moneyness ``k``."""
    kv = np.asarray(k, dtype=float)
    u = kv - m
    r = np.sqrt(u * u + sigma * sigma)
    w = a + b * (rho * u + r)
    wp = b * (rho + u / r)
    wpp = b * (sigma * sigma) / (r * r * r)
    return w, wp, wpp


def qtv_eval(k: np.ndarray | float, c0: float, c1: float, c2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(w, w', w'')`` for quadratic total variance ``c0 + c1*k + c2*k^2``."""
    kv = np.asarray(k, dtype=float)
    w = c0 + c1 * kv + c2 * (kv * kv)
    wp = c1 + 2.0 * c2 * kv
    wpp = np.full_like(kv, 2.0 * c2, dtype=float)
    return w, wp, wpp


def gatheral_jacquier_g(k: np.ndarray | float, w: np.ndarray, wp: np.ndarray, wpp: np.ndarray) -> np.ndarray:
    """Gatheral & Jacquier (2014) butterfly density function ``g(k)`` (§1)."""
    kv = np.asarray(k, dtype=float)
    wv = np.asarray(w, dtype=float)
    wpv = np.asarray(wp, dtype=float)
    wppv = np.asarray(wpp, dtype=float)
    g = np.full_like(wv, -np.inf, dtype=float)
    pos = wv > 0.0
    if np.any(pos):
        k_p, w_p, wp_p, wpp_p = kv[pos], wv[pos], wpv[pos], wppv[pos]
        t1 = (1.0 - (k_p * wp_p) / (2.0 * w_p)) ** 2
        t2 = 0.25 * (wp_p * wp_p) * (1.0 / w_p + 0.25)
        t3 = 0.5 * wpp_p
        g[pos] = t1 - t2 + t3
    return g


def evaluate_svi_butterfly(a: float, b: float, rho: float, m: float, sigma: float, k_grid: np.ndarray) -> Dict[str, Any]:
    """Evaluate raw SVI total variance and ``g(k)`` on ``k_grid`` (used directly by S4 Vogt counterexample)."""
    w, wp, wpp = svi_eval(k_grid, a, b, rho, m, sigma)
    g = gatheral_jacquier_g(k_grid, w, wp, wpp)
    min_w_analytic = float(a + b * sigma * math.sqrt(max(1.0 - rho * rho, 0.0)))
    i_min_g = int(np.argmin(g))
    min_g = float(g[i_min_g])
    return {
        "min_w_analytic": min_w_analytic,
        "min_w_grid": float(np.min(w)),
        "min_g": min_g,
        "k_at_min_g": float(k_grid[i_min_g]),
        "w_nonpositive": bool(min_w_analytic <= 0.0 or float(np.min(w)) <= 0.0),
        "butterfly_violation": bool(min_g < BUTTERFLY_TOL),
    }


def check_calendar_arbitrage(w_short: np.ndarray, w_long: np.ndarray, tol: float = 1e-10) -> Dict[str, Any]:
    """Synthetic multi-maturity calendar check (§5 & S5): flag if ``w(k, t2) < w(k, t1) - tol``."""
    diff = np.asarray(w_long, dtype=float) - np.asarray(w_short, dtype=float)
    min_diff = float(np.min(diff))
    return {
        "calendar_violation": bool(min_diff < -tol),
        "min_w_long_minus_short": min_diff,
        "n_violating_points": int(np.sum(diff < -tol)),
    }


# --------------------------------------------------------------------------------------
# 2. De-Americanised European No-Arbitrage Checks (§5)
# --------------------------------------------------------------------------------------
def check_observed_ce_arbitrage(
    S: float,
    K: np.ndarray,
    T: float,
    r: float,
    q: float,
    sig_bid: np.ndarray,
    sig_mid: np.ndarray,
    sig_ask: np.ndarray,
) -> Dict[str, Any]:
    """Check bounds, monotonicity, and uneven-strike convexity on de-Americanised ``C^E`` (mid & robust)."""
    order = np.argsort(K, kind="mergesort")
    ks = np.asarray(K, dtype=float)[order]
    sb = np.asarray(sig_bid, dtype=float)[order]
    sm = np.asarray(sig_mid, dtype=float)[order]
    sa = np.asarray(sig_ask, dtype=float)[order]
    n = len(ks)
    slack = CE_ARB_SLACK_REL * S
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)

    cb = bsm_call_price(S, ks, T, r, q, sb)
    cm = bsm_call_price(S, ks, T, r, q, sm)
    ca = bsm_call_price(S, ks, T, r, q, sa)
    lb = np.maximum(S * disc_q - ks * disc_r, 0.0)
    ub = S * disc_q

    # Bounds
    b_mid = int(np.sum((cm < lb - slack) | (cm > ub + slack)))
    b_rob = int(np.sum((ca < lb - slack) | (cb > ub + slack)))

    # Monotonicity: -exp(-rT) <= (C(K_{i+1}) - C(K_i)) / (K_{i+1} - K_i) <= 0
    m_mid = m_rob = 0
    for i in range(n - 1):
        dk = float(ks[i + 1] - ks[i])
        if dk <= 0.0:
            continue
        if (cm[i + 1] > cm[i] + slack) or (cm[i] - cm[i + 1] > disc_r * dk + slack):
            m_mid += 1
        if (cb[i + 1] > ca[i] + slack) or (cb[i] - ca[i + 1] > disc_r * dk + slack):
            m_rob += 1

    # Convexity on unevenly spaced strikes
    c_mid = c_rob = 0
    for i in range(1, n - 1):
        dk_tot = float(ks[i + 1] - ks[i - 1])
        if dk_tot <= 0.0:
            continue
        lam = float(ks[i + 1] - ks[i]) / dk_tot
        if cm[i] > lam * cm[i - 1] + (1.0 - lam) * cm[i + 1] + slack:
            c_mid += 1
        if cb[i] > lam * ca[i - 1] + (1.0 - lam) * ca[i + 1] + slack:
            c_rob += 1

    return {
        "obs_bounds_mid": b_mid,
        "obs_bounds_robust": b_rob,
        "obs_mono_mid": m_mid,
        "obs_mono_robust": m_rob,
        "obs_convex_mid": c_mid,
        "obs_convex_robust": c_rob,
        "obs_any_mid": bool((b_mid + m_mid + c_mid) > 0),
        "obs_any_robust": bool((b_rob + m_rob + c_rob) > 0),
    }


def check_fitted_curve_arbitrage(
    S: float,
    F: float,
    T: float,
    r: float,
    q: float,
    k_dense: np.ndarray,
    w_dense: np.ndarray,
    wp_dense: np.ndarray,
    wpp_dense: np.ndarray,
) -> Dict[str, Any]:
    """Check ``g(k) >= -1e-10`` AND discrete bounds/monotonicity/convexity of ``C^E`` on ``k_dense``."""
    g = gatheral_jacquier_g(k_dense, w_dense, wp_dense, wpp_dense)
    min_w = float(np.min(w_dense))
    min_g = float(np.min(g))
    if min_w <= 0.0:
        return {
            "min_w": min_w, "min_g": min_g, "g_violation": True,
            "ce_bounds_viol": 1, "ce_mono_viol": 0, "ce_convex_viol": 0, "any_violation": True,
        }
    sig_d = np.sqrt(w_dense / T)
    ks = F * np.exp(k_dense)
    ce = bsm_call_price(S, ks, T, r, q, sig_d)
    slack = CE_ARB_SLACK_REL * S
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    lb = np.maximum(S * disc_q - ks * disc_r, 0.0)
    ub = S * disc_q

    b_v = int(np.sum((ce < lb - slack) | (ce > ub + slack)))
    dk = np.diff(ks)
    dc = np.diff(ce)
    m_v = int(np.sum((dc > slack) | (-dc > disc_r * dk + slack)))
    # Uneven strike convexity vectorized: lam = (K_{i+1}-K_i)/(K_{i+1}-K_{i-1})
    lam = (ks[2:] - ks[1:-1]) / (ks[2:] - ks[:-2])
    c_v = int(np.sum(ce[1:-1] > lam * ce[:-2] + (1.0 - lam) * ce[2:] + slack))
    g_v = bool(min_g < BUTTERFLY_TOL)
    return {
        "min_w": min_w,
        "min_g": min_g,
        "g_violation": g_v,
        "ce_bounds_viol": b_v,
        "ce_mono_viol": m_v,
        "ce_convex_viol": c_v,
        "any_violation": bool(g_v or b_v > 0 or m_v > 0 or c_v > 0),
    }


# --------------------------------------------------------------------------------------
# 3. Weights & Models: (a) FLAT, (b) QTV active-set QP, (c) Zeliade Raw SVI (§2, §4)
# --------------------------------------------------------------------------------------
def compute_otm_weights(sig_bid: np.ndarray, sig_ask: np.ndarray) -> np.ndarray:
    """``w_i = 1 / max(sig_ask - sig_bid, 0.0025)^2``, capped at ``10x`` slice median and normalized to mean 1."""
    band = np.maximum(np.asarray(sig_ask, dtype=float) - np.asarray(sig_bid, dtype=float), BAND_FLOOR)
    raw = 1.0 / (band * band)
    med = float(np.median(raw))
    capped = np.minimum(raw, WEIGHT_CAP_MULT * med)
    mean_w = float(np.mean(capped))
    return capped / mean_w if mean_w > 0.0 else np.ones_like(capped)


def fit_flat(strikes_train: np.ndarray, F: float, call_iv_train: np.ndarray, put_iv_train: np.ndarray) -> Dict[str, Any]:
    """Model (a) FLAT: mean of call and put mid-IV at training strike nearest ``F`` (ties -> lower strike)."""
    dists = np.abs(strikes_train - F)
    # Deterministic tie-break: smallest distance, then smallest strike
    idx = min(range(len(strikes_train)), key=lambda i: (float(dists[i]), float(strikes_train[i])))
    sig_atm = 0.5 * (float(call_iv_train[idx]) + float(put_iv_train[idx]))
    return {
        "ok": bool(math.isfinite(sig_atm) and sig_atm > 0.0),
        "sigma_atm": sig_atm,
        "atm_strike": float(strikes_train[idx]),
        "failure_reason": "" if (math.isfinite(sig_atm) and sig_atm > 0.0) else "w_nonpositive",
    }


def _wls_solve(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(np.maximum(w, 0.0))
    coef, _, _, _ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return coef


def _qtv_min_on_interval(c0: float, c1: float, c2: float, k_lo: float, k_hi: float) -> Tuple[float, float]:
    cands = [k_lo, k_hi]
    if c2 > 1e-15:
        k_star = -c1 / (2.0 * c2)
        if k_lo < k_star < k_hi:
            cands.append(k_star)
    best_k = min(cands, key=lambda kv: c0 + c1 * kv + c2 * kv * kv)
    return best_k, float(c0 + c1 * best_k + c2 * best_k * best_k)


def fit_qtv(
    k_train: np.ndarray,
    sig_train: np.ndarray,
    weights_iv: np.ndarray,
    T: float,
) -> Dict[str, Any]:
    """Model (b) QTV: deterministic 3-parameter active-set QP on total variance ``w = c0 + c1*k + c2*k^2``.

    Constraints: ``c2 >= 0`` and ``w(k) > 0`` on ``[k_min, k_max]``.
    Delta-method weights: ``w_i^(w) = w_i / (2 * sigma_i * T)^2``.
    """
    k = np.asarray(k_train, dtype=float)
    w_obs = (np.asarray(sig_train, dtype=float) ** 2) * T
    denom = np.maximum(2.0 * np.asarray(sig_train, dtype=float) * T, 1e-12)
    ww = np.asarray(weights_iv, dtype=float) / (denom * denom)
    k_lo, k_hi = float(np.min(k)), float(np.max(k))
    eps_w = 1e-8

    X3 = np.column_stack([np.ones_like(k), k, k * k])
    c = _wls_solve(X3, w_obs, ww)
    c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])

    # Active-set Step 1: enforce convexity c2 >= 0
    if c2 < 0.0:
        X2 = np.column_stack([np.ones_like(k), k])
        c_lin = _wls_solve(X2, w_obs, ww)
        c0, c1, c2 = float(c_lin[0]), float(c_lin[1]), 0.0

    # Active-set Step 2: enforce strict positivity w(k) >= eps_w on [k_lo, k_hi]
    k_min_v, w_min_v = _qtv_min_on_interval(c0, c1, c2, k_lo, k_hi)
    if w_min_v <= eps_w:
        # Try pinning w(k_min_v) = eps_w with c2 >= 0
        # w(k) = eps_w + c1*(k - k_min_v) + c2*(k^2 - k_min_v^2)
        d1 = k - k_min_v
        d2 = k * k - k_min_v * k_min_v
        c_p = _wls_solve(np.column_stack([d1, d2]), w_obs - eps_w, ww)
        c1_p, c2_p = float(c_p[0]), float(c_p[1])
        if c2_p < 0.0:
            c2_p = 0.0
            c1_p = float(_wls_solve(d1[:, None], w_obs - eps_w, ww)[0])
        c0_p = eps_w - c1_p * k_min_v - c2_p * (k_min_v * k_min_v)
        _, w_min_2 = _qtv_min_on_interval(c0_p, c1_p, c2_p, k_lo, k_hi)
        if w_min_2 >= 0.5 * eps_w:
            c0, c1, c2 = c0_p, c1_p, c2_p
        else:
            # Vertex fallback: flat positive weighted mean total variance
            c0 = max(float(np.sum(ww * w_obs) / max(float(np.sum(ww)), 1e-15)), eps_w)
            c1, c2 = 0.0, 0.0

    _, w_min_final = _qtv_min_on_interval(c0, c1, c2, k_lo, k_hi)
    ok = bool(all(math.isfinite(x) for x in (c0, c1, c2)) and c2 >= -1e-15 and w_min_final > 0.0)
    return {
        "ok": ok,
        "c0": c0,
        "c1": c1,
        "c2": max(c2, 0.0),
        "min_w_train": w_min_final,
        "failure_reason": "" if ok else "w_nonpositive",
    }


def _zeliade_inner_solve(
    k: np.ndarray,
    w_obs: np.ndarray,
    ww: np.ndarray,
    m: float,
    sigma: float,
) -> Tuple[float, float, float, float]:
    """Deterministic constrained linear least squares for ``(a, b, rho)`` given fixed ``(m, sigma)``.

    Parameterized in ``(alpha, beta, gamma) = (a, b*rho*sigma, b*sigma)`` with:
      ``gamma >= 0``, ``|beta| <= RHO_CAP * gamma``, ``gamma + |beta| <= 2*sigma``,
      ``alpha + sqrt(max(gamma^2 - beta^2, 0)) >= 0``.
    Returns ``(sse, a, b, rho)``.
    """
    y = (k - m) / sigma
    z = np.sqrt(y * y + 1.0)
    ones = np.ones_like(k)
    sw = np.sqrt(ww)
    ys = w_obs * sw
    lee_cap = 2.0 * sigma
    w_sum = max(float(np.sum(ww)), 1e-15)
    sw_wobs = float(np.dot(ww, w_obs))
    sy = float(np.dot(ww, y))
    sz = float(np.dot(ww, z))
    syy = float(np.dot(ww * y, y))
    syz = float(np.dot(ww * y, z))
    szz = float(np.dot(ww * z, z))
    syw = float(np.dot(ww * y, w_obs))
    szw = float(np.dot(ww * z, w_obs))

    def _opt_alpha(beta: float, gamma: float) -> float:
        a_wls = (sw_wobs - beta * sy - gamma * sz) / w_sum
        return max(a_wls, -math.sqrt(max(gamma * gamma - beta * beta, 0.0)))

    def _eval_abg(alpha: float, beta: float, gamma: float) -> Tuple[float, float, float, float]:
        if gamma < 0.0:
            gamma = 0.0
            beta = 0.0
        # Enforce |beta| <= RHO_CAP * gamma
        max_b = SVI_RHO_CAP * gamma
        if abs(beta) > max_b:
            beta = math.copysign(max_b, beta)
        # Enforce Lee bound: gamma + |beta| <= 2*sigma
        if gamma + abs(beta) > lee_cap:
            scale = lee_cap / (gamma + abs(beta))
            gamma *= scale
            beta *= scale
        # Enforce minimum variance alpha + sqrt(gamma^2 - beta^2) >= 0
        min_alpha = -math.sqrt(max(gamma * gamma - beta * beta, 0.0))
        if alpha < min_alpha:
            alpha = min_alpha
        pred = alpha + beta * y + gamma * z
        resid = (pred - w_obs) * sw
        sse = float(np.dot(resid, resid))
        b_val = gamma / sigma
        rho_val = (beta / gamma) if gamma > 1e-15 else 0.0
        return sse, alpha, b_val, rho_val

    # Candidate 1: unconstrained 3x3 WLS projected to exact feasible set
    X3 = np.column_stack([ones, y, z]) * sw[:, None]
    coef, _, _, _ = np.linalg.lstsq(X3, ys, rcond=None)
    best = _eval_abg(float(coef[0]), float(coef[1]), float(coef[2]))

    # If unconstrained was interior-feasible (exact zero projection), we are already at the global optimum!
    a0, b0, g0 = float(coef[0]), float(coef[1]), float(coef[2])
    if (
        g0 >= 0.0
        and abs(b0) <= SVI_RHO_CAP * g0
        and g0 + abs(b0) <= lee_cap
        and a0 + math.sqrt(max(g0 * g0 - b0 * b0, 0.0)) >= 0.0
    ):
        return best

    # Active-set boundary candidates when unconstrained violates a constraint:
    # (i) Flat wing (gamma = 0, beta = 0): optimal constant alpha >= 0
    a_flat = _opt_alpha(0.0, 0.0)
    cand = _eval_abg(a_flat, 0.0, 0.0)
    if cand[0] < best[0]:
        best = cand

    # Polygon vertices of the feasible (beta, gamma) triangle: (0, 0) and (±RHO_CAP * g_v, g_v)
    g_vertex = lee_cap / (1.0 + SVI_RHO_CAP)
    for sgn in (-1.0, 1.0):
        bv = sgn * SVI_RHO_CAP * g_vertex
        cand = _eval_abg(_opt_alpha(bv, g_vertex), bv, g_vertex)
        if cand[0] < best[0]:
            best = cand

    # (ii) |rho| = RHO_CAP faces: beta = s * RHO_CAP * gamma -> 2-param WLS in (alpha, gamma) + exact _opt_alpha
    for sgn in (-1.0, 1.0):
        col_g = (sgn * SVI_RHO_CAP * y + z) * sw
        X2 = np.column_stack([ones * sw, col_g])
        c2, _, _, _ = np.linalg.lstsq(X2, ys, rcond=None)
        g_c = max(0.0, min(float(c2[1]), g_vertex))
        b_c = sgn * SVI_RHO_CAP * g_c
        cand = _eval_abg(_opt_alpha(b_c, g_c), b_c, g_c)
        if cand[0] < best[0]:
            best = cand

    # (iii) Lee boundary faces: gamma + s*beta = lee_cap -> gamma = lee_cap - s*beta -> 2-param WLS + exact _opt_alpha
    b_hi = SVI_RHO_CAP * lee_cap / (1.0 + SVI_RHO_CAP)
    for sgn in (-1.0, 1.0):
        rhs = (w_obs - lee_cap * z) * sw
        X2 = np.column_stack([ones * sw, (y - sgn * z) * sw])
        c2, _, _, _ = np.linalg.lstsq(X2, rhs, rcond=None)
        b_c = float(c2[1])
        b_c = max(0.0, min(b_c, b_hi)) if sgn > 0 else min(0.0, max(b_c, -b_hi))
        g_c = lee_cap - abs(b_c)
        cand = _eval_abg(_opt_alpha(b_c, g_c), b_c, g_c)
        if cand[0] < best[0]:
            best = cand

    # (iv) Deterministic 1-D profile minimization over rho in [-SVI_RHO_CAP, +SVI_RHO_CAP]
    #      evaluating both (1) exact cone boundary alpha = -gamma * sqrt(1 - rho^2) and
    #      (2) general feasible ray 2-param WLS in (alpha, gamma) with exact _opt_alpha.
    def _eval_cone_rho(rho_v: float) -> Tuple[float, float, float, float]:
        c_cone = math.sqrt(max(1.0 - rho_v * rho_v, 0.0))
        phi = rho_v * y + z - c_cone
        den = float(np.dot(ww * phi, phi))
        g_max = lee_cap / (1.0 + abs(rho_v))
        if den > 1e-15:
            g_c = max(0.0, min(float(np.dot(ww * phi, w_obs) / den), g_max))
        else:
            g_c = 0.0
        b_c = rho_v * g_c
        a_c = -math.sqrt(max(g_c * g_c - b_c * b_c, 0.0))
        return _eval_abg(a_c, b_c, g_c)

    def _eval_ray_rho(rho_v: float) -> Tuple[float, float, float, float]:
        sv = rho_v * sy + sz
        svv = rho_v * rho_v * syy + 2.0 * rho_v * syz + szz
        svw = rho_v * syw + szw
        den = svv - (sv * sv) / w_sum
        g_max = lee_cap / (1.0 + abs(rho_v))
        if den > 1e-15:
            g_c = max(0.0, min((svw - (sv * sw_wobs) / w_sum) / den, g_max))
        else:
            g_c = 0.0
        b_c = rho_v * g_c
        return _eval_abg(_opt_alpha(b_c, g_c), b_c, g_c)

    def _golden_refine(eval_fn, lo: float, hi: float) -> Tuple[float, float, float, float]:
        inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)
        inv_phi2 = 1.0 - inv_phi
        a_l, b_r = lo, hi
        c_pt = a_l + inv_phi2 * (b_r - a_l)
        d_pt = a_l + inv_phi * (b_r - a_l)
        fc = eval_fn(c_pt)
        fd = eval_fn(d_pt)
        best_loc = fc if fc[0] <= fd[0] else fd
        for _ in range(70):
            if b_r - a_l <= 1e-13:
                break
            if fc[0] <= fd[0]:
                b_r = d_pt
                d_pt, fd = c_pt, fc
                c_pt = a_l + inv_phi2 * (b_r - a_l)
                fc = eval_fn(c_pt)
                if fc[0] < best_loc[0]:
                    best_loc = fc
            else:
                a_l = c_pt
                c_pt, fc = d_pt, fd
                d_pt = a_l + inv_phi * (b_r - a_l)
                fd = eval_fn(d_pt)
                if fd[0] < best_loc[0]:
                    best_loc = fd
        fm = eval_fn(0.5 * (a_l + b_r))
        return fm if fm[0] < best_loc[0] else best_loc

    rho_dir = max(-SVI_RHO_CAP, min(SVI_RHO_CAP, b0 / g0)) if g0 > 1e-12 else 0.0
    rho_grid = np.unique(
        np.concatenate([
            np.linspace(-SVI_RHO_CAP, SVI_RHO_CAP, 65),
            np.array([-SVI_RHO_CAP, 0.0, rho_dir, SVI_RHO_CAP], dtype=float),
        ])
    )
    n_g = len(rho_grid)
    for eval_fn in (_eval_cone_rho, _eval_ray_rho):
        vals = [eval_fn(float(rv)) for rv in rho_grid]
        sses = [v[0] for v in vals]
        # Track best grid sample directly
        for v in vals:
            if v[0] < best[0]:
                best = v
        # Identify local minima indices (including endpoints) and refine top 2 distinct brackets
        loc_min = []
        for idx in range(n_g):
            left_ok = (idx == 0) or (sses[idx] <= sses[idx - 1])
            right_ok = (idx == n_g - 1) or (sses[idx] <= sses[idx + 1])
            if left_ok and right_ok:
                loc_min.append(idx)
        loc_min.sort(key=lambda i: (sses[i], i))
        chosen_brackets: List[Tuple[int, int]] = []
        for idx in loc_min:
            lo_i = max(0, idx - 1)
            hi_i = min(n_g - 1, idx + 1)
            if any(not (hi_i <= b_lo or lo_i >= b_hi) for b_lo, b_hi in chosen_brackets):
                continue
            chosen_brackets.append((lo_i, hi_i))
            if len(chosen_brackets) >= 2:
                break
        for lo_i, hi_i in chosen_brackets:
            if hi_i > lo_i:
                ref = _golden_refine(eval_fn, float(rho_grid[lo_i]), float(rho_grid[hi_i]))
                if ref[0] < best[0]:
                    best = ref

    return best


def _nelder_mead_2d(
    func,
    x0: np.ndarray,
    step: np.ndarray,
    max_evals: int = SVI_NM_MAX_EVALS,
    x_tol: float = 1e-12,
    f_tol: float = 1e-15,
) -> Tuple[np.ndarray, float, int, bool]:
    """Deterministic 2-D Nelder-Mead optimizer (pure NumPy, strict eval budget)."""
    if max_evals <= 0:
        raise ValueError("max_evals must be >= 1")

    verts = [
        np.asarray(x0, dtype=float).copy(),
        np.asarray(x0, dtype=float) + np.array([float(step[0]), 0.0], dtype=float),
        np.asarray(x0, dtype=float) + np.array([0.0, float(step[1])], dtype=float),
    ]
    f_init: List[float] = []
    evals = 0
    for v in verts:
        if evals >= max_evals:
            break
        f_init.append(float(func(v)))
        evals += 1

    if len(f_init) < 3:
        best_i = int(np.argmin(f_init))
        return verts[best_i].copy(), float(f_init[best_i]), evals, False

    simplex = np.array(verts, dtype=float)
    fvals = np.array(f_init, dtype=float)

    converged = False
    while evals < max_evals:
        order = np.argsort(fvals, kind="mergesort")
        simplex = simplex[order]
        fvals = fvals[order]
        if (
            float(np.max(np.abs(simplex[1:] - simplex[0]))) <= x_tol
            and float(fvals[2] - fvals[0]) <= f_tol
        ):
            converged = True
            break
        centroid = 0.5 * (simplex[0] + simplex[1])
        xr = centroid + (centroid - simplex[2])
        if evals >= max_evals:
            break
        fr = float(func(xr))
        evals += 1
        if fvals[0] <= fr < fvals[1]:
            simplex[2], fvals[2] = xr, fr
            continue
        if fr < fvals[0]:
            if evals >= max_evals:
                simplex[2], fvals[2] = xr, fr
                break
            xe = centroid + 2.0 * (xr - centroid)
            fe = float(func(xe))
            evals += 1
            if fe < fr:
                simplex[2], fvals[2] = xe, fe
            else:
                simplex[2], fvals[2] = xr, fr
            continue
        # Contraction
        if evals >= max_evals:
            break
        if fr < fvals[2]:
            xc = centroid + 0.5 * (xr - centroid)
            fc = float(func(xc))
            evals += 1
            if fc <= fr:
                simplex[2], fvals[2] = xc, fc
                continue
        else:
            xc = centroid + 0.5 * (simplex[2] - centroid)
            fc = float(func(xc))
            evals += 1
            if fc < fvals[2]:
                simplex[2], fvals[2] = xc, fc
                continue
        # Shrink
        shrunk_all = True
        for i in (1, 2):
            if evals >= max_evals:
                shrunk_all = False
                break
            xs = simplex[0] + 0.5 * (simplex[i] - simplex[0])
            fs = float(func(xs))
            evals += 1
            simplex[i], fvals[i] = xs, fs
        if not shrunk_all:
            break

    order = np.argsort(fvals, kind="mergesort")
    return simplex[order[0]], float(fvals[order[0]]), evals, converged


def fit_svi(
    k_train: np.ndarray,
    sig_train: np.ndarray,
    weights_iv: np.ndarray,
    T: float,
) -> Dict[str, Any]:
    """Model (c) Raw SVI: Zeliade 21x21 grid + Nelder-Mead polish (<= 2,000 evals) + §4 failure checks."""
    k = np.asarray(k_train, dtype=float)
    if len(k) < 6:
        return {"ok": False, "failure_reason": "insufficient_points", "a": None, "b": None, "rho": None, "m": None, "sigma": None, "min_g": None, "min_w": None, "nm_evals": 0}

    w_obs = (np.asarray(sig_train, dtype=float) ** 2) * T
    denom = np.maximum(2.0 * np.asarray(sig_train, dtype=float) * T, 1e-12)
    ww = np.asarray(weights_iv, dtype=float) / (denom * denom)

    k_min, k_max = float(np.min(k)), float(np.max(k))
    delta = max(k_max - k_min, 1e-4)
    m_lo, m_hi = k_min - 0.5 * delta, k_max + 0.5 * delta
    m_grid = np.linspace(m_lo, m_hi, SVI_GRID_N)
    s_grid = np.geomspace(SVI_SIGMA_MIN, SVI_SIGMA_MAX, SVI_GRID_N)

    # Stage 1: exact 21x21 Zeliade grid
    best_sse = math.inf
    best_grid_ms = (0.5 * (k_min + k_max), 0.1)
    for m_g in m_grid:
        for s_g in s_grid:
            sse, _, _, _ = _zeliade_inner_solve(k, w_obs, ww, float(m_g), float(s_g))
            if sse < best_sse:
                best_sse = sse
                best_grid_ms = (float(m_g), float(s_g))

    if not math.isfinite(best_sse):
        return {"ok": False, "failure_reason": "nonconvergence", "a": None, "b": None, "rho": None, "m": None, "sigma": None, "min_g": None, "min_w": None, "nm_evals": 0}

    # Stage 2: deterministic Nelder-Mead polish on (m, log(sigma)) <= 2,000 evals
    m_bound_lo, m_bound_hi = k_min - 4.0 * delta, k_max + 4.0 * delta
    log_s_lo, log_s_hi = math.log(1e-5), math.log(5.0)

    def _obj(x: np.ndarray) -> float:
        mv, lsv = float(x[0]), float(x[1])
        if not (m_bound_lo <= mv <= m_bound_hi and log_s_lo <= lsv <= log_s_hi):
            return 1e30
        sv = math.exp(lsv)
        sse, _, _, _ = _zeliade_inner_solve(k, w_obs, ww, mv, sv)
        return sse

    x0 = np.array([best_grid_ms[0], math.log(best_grid_ms[1])], dtype=float)
    step = np.array([max(delta / 20.0, 0.02), 0.25], dtype=float)
    x_best, sse_best, n_evals, _ = _nelder_mead_2d(_obj, x0, step, max_evals=SVI_NM_MAX_EVALS)

    m_f = float(x_best[0])
    s_f = math.exp(float(x_best[1]))
    sse_f, a_f, b_f, rho_f = _zeliade_inner_solve(k, w_obs, ww, m_f, s_f)

    if not all(math.isfinite(v) for v in (sse_f, a_f, b_f, rho_f, m_f, s_f)):
        return {"ok": False, "failure_reason": "nonconvergence", "a": None, "b": None, "rho": None, "m": None, "sigma": None, "min_g": None, "min_w": None, "nm_evals": n_evals}

    # Post-fit constraints (§4)
    if not (b_f >= 0.0 and abs(rho_f) < 1.0 and s_f > 0.0 and b_f * (1.0 + abs(rho_f)) <= 2.0 + 1e-12):
        return {
            "ok": False, "failure_reason": "constraint_violation",
            "a": a_f, "b": b_f, "rho": rho_f, "m": m_f, "sigma": s_f,
            "min_g": None, "min_w": None, "nm_evals": n_evals,
        }

    k_dense = np.linspace(k_min - 0.5 * delta, k_max + 0.5 * delta, DENSE_GRID_N)
    bf = evaluate_svi_butterfly(a_f, b_f, rho_f, m_f, s_f, k_dense)
    if bf["w_nonpositive"]:
        return {
            "ok": False, "failure_reason": "w_nonpositive",
            "a": a_f, "b": b_f, "rho": rho_f, "m": m_f, "sigma": s_f,
            "min_g": bf["min_g"], "min_w": bf["min_w_grid"], "nm_evals": n_evals,
        }
    if bf["butterfly_violation"]:
        return {
            "ok": False, "failure_reason": "butterfly_violation",
            "a": a_f, "b": b_f, "rho": rho_f, "m": m_f, "sigma": s_f,
            "min_g": bf["min_g"], "min_w": bf["min_w_grid"], "nm_evals": n_evals,
        }

    return {
        "ok": True,
        "failure_reason": "",
        "a": a_f,
        "b": b_f,
        "rho": rho_f,
        "m": m_f,
        "sigma": s_f,
        "min_g": bf["min_g"],
        "min_w": bf["min_w_grid"],
        "sse": sse_f,
        "nm_evals": n_evals,
    }


def eval_slice_sigma(slice_entry: Dict[str, Any], k: float, model: Optional[str] = None) -> float:
    """Evaluate fitted annualized IV ``sigma(k)`` from a serialized OE-31 slice registry entry."""
    use_model = model or str(slice_entry["model_selected"])
    T = float(slice_entry["T_years"])
    if use_model == "FLAT":
        return float(slice_entry["flat_sigma"])
    if use_model == "QTV":
        p = slice_entry["qtv_params"]
        w, _, _ = qtv_eval(k, float(p["c0"]), float(p["c1"]), float(p["c2"]))
        return math.sqrt(max(float(w), 1e-12) / T)
    if use_model == "SVI":
        p = slice_entry["svi_params"]
        w, _, _ = svi_eval(k, float(p["a"]), float(p["b"]), float(p["rho"]), float(p["m"]), float(p["sigma"]))
        return math.sqrt(max(float(w), 1e-12) / T)
    raise ValueError(f"unknown smile model {use_model!r}")


# --------------------------------------------------------------------------------------
# 4. Slice extraction, fitting, held-out scoring, bootstrap, and diagnostic plots
# --------------------------------------------------------------------------------------
def _run_price_chunked(
    requests: Sequence[Dict[str, Any]],
    pricer_bin: Path | str,
    chunk_size: int = 2000,
    workers: int = 8,
) -> List[Dict[str, Any]]:
    total = len(requests)
    if total == 0:
        return []
    w_req = max(1, int(workers))
    eff_chunk = min(int(chunk_size), max(1, math.ceil(total / w_req)))
    chunks = [list(requests[i: i + eff_chunk]) for i in range(0, total, eff_chunk)]

    def _one(ch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return BatchPricerBridge(pricer_bin).run(ch, raise_on_error=True)

    w_eff = max(1, min(w_req, len(chunks)))
    if w_eff == 1:
        out: List[Dict[str, Any]] = []
        for ch in chunks:
            out.extend(_one(ch))
        return out
    out_p: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=w_eff) as pool:
        for rc in pool.map(_one, chunks):
            out_p.extend(rc)
    return out_p


def _date_to_week_map() -> Dict[str, str]:
    sched = ms.weekly_schedule()
    return {
        item["scheduled_date"].isoformat(): item["week_wednesday"].isoformat()
        for item in sched
        if item["scheduled_date"] is not None
    }


def _bootstrap_slice_diff(
    slices_df: pd.DataFrame,
    metric_col: str,
    tickers: Sequence[str],
    weeks: Sequence[str],
    cache: st._CountsCache,
    blocks: Sequence[int] = SENSITIVITY_BLOCKS,
) -> Dict[str, Any]:
    """Equal-stock and pooled-slice inference on the 96-week master grid (two-sided p only)."""
    valid = slices_df[slices_df[metric_col].notna() & slices_df["week_wednesday"].notna()].copy()
    W, S = len(weeks), len(tickers)
    w_idx = {w: i for i, w in enumerate(weeks)}
    t_idx = {t: j for j, t in enumerate(tickers)}

    # Average within each (ticker, week_wednesday) cell (a ticker-date may have 1 or 2 expiries)
    sums = np.zeros((W, S), dtype=float)
    cnt = np.zeros((W, S), dtype=float)
    for r in valid.itertuples(index=False):
        wi = w_idx.get(str(r.week_wednesday))
        ti = t_idx.get(str(r.ticker))
        if wi is None or ti is None:
            continue
        sums[wi, ti] += float(getattr(r, metric_col))
        cnt[wi, ti] += 1.0
    M = cnt > 0
    X = np.divide(sums, cnt, out=np.zeros_like(sums), where=M)
    n_j = M.sum(axis=0)
    contrib = [tickers[j] for j in range(S) if n_j[j] > 0]
    tw = int(n_j.sum())
    cal = int(M.any(axis=1).sum())
    max_sh = float(n_j.max() / tw) if tw else None
    min_tw = int(n_j[n_j > 0].min()) if tw else None
    flags = m1d.sparsity_flags(len(contrib), tw, cal, max_sh, min_tw)

    # Exact §6 aggregation: slice -> ticker mean -> equal-stock mean; plus pooled-slice mean
    all_fin = slices_df[slices_df[metric_col].notna()]
    per_ticker_slice_means = {
        str(t): float(g[metric_col].mean())
        for t, g in all_fin.groupby("ticker", sort=True)
    }
    eq_slice_mean = float(np.mean(list(per_ticker_slice_means.values()))) if per_ticker_slice_means else None
    pooled_slice_mean = float(all_fin[metric_col].mean()) if len(all_fin) else None

    if tw == 0:
        return {
            "metric": metric_col,
            "n_slices": int(len(all_fin)),
            "n_slices_on_schedule": 0,
            "n_contributing_stocks": 0,
            "contributing_tickers": [],
            "n_ticker_weeks": 0,
            "n_calendar_weeks": 0,
            "equal_stock_slice_mean": eq_slice_mean,
            "pooled_slice_mean": pooled_slice_mean,
            "equal_stock_week_mean": None,
            "primary_L": PRIMARY_BLOCK,
            "ci95_low": None,
            "ci95_high": None,
            "bootstrap_se": None,
            "p_two_sided": None,
            "B_valid": 0,
            "flags": flags,
            "sensitivity": [],
        }

    ones = np.ones((1, W), dtype=float)
    o_eq, o_pool, _ = m1d.eq_weight_stats(ones, X, M)
    obs_eq = float(o_eq[0])
    sens: List[Dict[str, Any]] = []
    prim: Dict[str, Any] = {}
    for L in blocks:
        b_eq, _, _ = m1d.eq_weight_stats(cache.get(L), X, M)
        inf = st._infer(obs_eq, b_eq, L, cache.r, cache.seed)
        rec = {
            "block_L": int(L),
            "estimate": inf["mean"],
            "ci95_low": inf["ci95_low"],
            "ci95_high": inf["ci95_high"],
            "bootstrap_se": inf["bootstrap_se"],
            "p_two_sided": inf["p_value_two_sided"],
            "B_valid": int(inf["n_valid_resamples"]),
        }
        sens.append(rec)
        if L == PRIMARY_BLOCK:
            prim = rec

    return {
        "metric": metric_col,
        "n_slices": int(len(all_fin)),
        "n_slices_on_schedule": int(len(valid)),
        "n_contributing_stocks": len(contrib),
        "contributing_tickers": contrib,
        "n_ticker_weeks": tw,
        "n_calendar_weeks": cal,
        "equal_stock_slice_mean": eq_slice_mean,
        "pooled_slice_mean": pooled_slice_mean,
        "equal_stock_week_mean": obs_eq,
        "primary_L": PRIMARY_BLOCK,
        "ci95_low": prim.get("ci95_low"),
        "ci95_high": prim.get("ci95_high"),
        "bootstrap_se": prim.get("bootstrap_se"),
        "p_two_sided": prim.get("p_two_sided"),
        "B_valid": prim.get("B_valid", 0),
        "flags": flags,
        "sensitivity": sens,
    }


def render_slice_diagnostic_plot(
    slice_rec: Dict[str, Any],
    slice_full_rows: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Deterministic static PNG diagnostic plot per ``docs/oe31_spec.md`` §8."""
    S = float(slice_rec["spot"])
    F = float(slice_rec["F"])
    T = float(slice_rec["T_years"])
    k_min = float(slice_rec["k_min"])
    k_max = float(slice_rec["k_max"])
    delta = max(k_max - k_min, 0.02)
    k_lo_plot = k_min - 0.35 * delta
    k_hi_plot = k_max + 0.35 * delta
    k_in = np.linspace(k_min, k_max, 251)
    k_left = np.linspace(k_lo_plot, k_min, 61)
    k_right = np.linspace(k_max, k_hi_plot, 61)
    k_all = np.linspace(k_lo_plot, k_hi_plot, 401)

    fig, (ax_iv, ax_g) = plt.subplots(2, 1, figsize=(8.5, 6.2), gridspec_kw={"height_ratios": [3.0, 1.2]}, sharex=True)

    # Plot curves: solid inside [k_min, k_max], dashed outside
    flat_sig = float(slice_rec["flat_sigma"])
    ax_iv.plot(k_in, np.full_like(k_in, 100.0 * flat_sig), color="#555555", lw=1.4, label="FLAT")
    ax_iv.plot(k_left, np.full_like(k_left, 100.0 * flat_sig), color="#555555", lw=1.1, ls="--")
    ax_iv.plot(k_right, np.full_like(k_right, 100.0 * flat_sig), color="#555555", lw=1.1, ls="--")

    if slice_rec["qtv_ok"]:
        qp = slice_rec["qtv_params"]
        for seg, ls, lbl in ((k_in, "-", "QTV"), (k_left, "--", None), (k_right, "--", None)):
            w_s, _, _ = qtv_eval(seg, qp["c0"], qp["c1"], qp["c2"])
            s_s = np.where(w_s > 0.0, 100.0 * np.sqrt(np.maximum(w_s, 0.0) / T), np.nan)
            ax_iv.plot(seg, s_s, color="#1f77b4", lw=1.8, ls=ls, label=lbl)
        wq, wpq, wppq = qtv_eval(k_all, qp["c0"], qp["c1"], qp["c2"])
        gq = gatheral_jacquier_g(k_all, wq, wpq, wppq)
        ax_g.plot(k_all, gq, color="#1f77b4", lw=1.5, label="QTV g(k)")

    if slice_rec["svi_ok"]:
        sp = slice_rec["svi_params"]
        for seg, ls, lbl in ((k_in, "-", "SVI"), (k_left, "--", None), (k_right, "--", None)):
            w_s, _, _ = svi_eval(seg, sp["a"], sp["b"], sp["rho"], sp["m"], sp["sigma"])
            s_s = np.where(w_s > 0.0, 100.0 * np.sqrt(np.maximum(w_s, 0.0) / T), np.nan)
            ax_iv.plot(seg, s_s, color="#d62728", lw=1.8, ls=ls, label=lbl)
        ws, wps, wpps = svi_eval(k_all, sp["a"], sp["b"], sp["rho"], sp["m"], sp["sigma"])
        gs = gatheral_jacquier_g(k_all, ws, wps, wpps)
        ax_g.plot(k_all, gs, color="#d62728", lw=1.5, label="SVI g(k)")

    # Plot observed quotes (OTM & ITM, train filled vs holdout hollow ringed, excluded x)
    train_k = set(round(float(x), 6) for x in slice_rec["train_strikes"])
    hold_k = set(round(float(x), 6) for x in slice_rec["holdout_strikes"])

    for row in slice_full_rows.itertuples(index=False):
        k_val = float(row.strike)
        k_rnd = round(k_val, 6)
        log_k = math.log(k_val / F)
        is_otm = (row.cp == "put" and k_val < F) or (row.cp == "call" and k_val >= F)
        marker = "o" if row.cp == "call" else "s"
        color = "#2ca02c" if is_otm else "#9467bd"
        iv_m = row.iv_mid
        if pd.isna(iv_m):
            continue
        iv_m_pts = 100.0 * float(iv_m)
        if k_rnd in train_k or k_rnd in hold_k:
            if pd.notna(row.iv_bid) and pd.notna(row.iv_ask):
                ax_iv.vlines(log_k, 100.0 * float(row.iv_bid), 100.0 * float(row.iv_ask), color=color, alpha=0.55, lw=1.2)
            if k_rnd in hold_k:
                ax_iv.scatter([log_k], [iv_m_pts], marker=marker, s=55, facecolors="none", edgecolors=color, linewidths=1.8, zorder=5)
            else:
                ax_iv.scatter([log_k], [iv_m_pts], marker=marker, s=30, color=color, zorder=4)
        else:
            ax_iv.scatter([log_k], [iv_m_pts], marker="x", s=28, color="#8c564b", alpha=0.75, zorder=3)
            short_r = "weak" if row.iv_mid_identifiability == "weak" else ("unid" if row.terminal_state == "excluded:iv_unidentified" else "excl")
            ax_iv.annotate(short_r, (log_k, iv_m_pts), fontsize=6.5, color="#8c564b", xytext=(2, 2), textcoords="offset points")

    ax_iv.axvline(0.0, color="#aaaaaa", ls=":", lw=0.9)
    ax_g.axvline(0.0, color="#aaaaaa", ls=":", lw=0.9)
    ax_g.axhline(0.0, color="#000000", ls="--", lw=1.0)
    ax_iv.set_ylabel("Implied Vol (vol pts)")
    ax_g.set_ylabel("g(k)")
    ax_g.set_xlabel("Log-moneyness k = ln(K / F)")
    ax_iv.legend(loc="best", fontsize=8)
    ax_g.legend(loc="best", fontsize=8)
    ax_iv.grid(True, alpha=0.25)
    ax_g.grid(True, alpha=0.25)

    # Secondary top axis for Strike K = F * exp(k)
    ax_top = ax_iv.secondary_xaxis("top", functions=(lambda x: F * np.exp(x), lambda k_: np.log(np.maximum(k_, 1e-9) / F)))
    ax_top.set_xlabel("Strike K ($)")

    e_flat = slice_rec.get("holdout_price_err_FLAT_bps")
    e_qtv = slice_rec.get("holdout_price_err_QTV_bps")
    e_svi = slice_rec.get("holdout_price_err_SVI_bps")
    svi_txt = f"{e_svi:.2f}" if e_svi is not None else f"FAIL({slice_rec['svi_failure_reason']})"
    title = (
        f"{slice_rec['ticker']} {slice_rec['date']} exp={slice_rec['expiry']} | |P|={slice_rec['n_paired']} "
        f"hold={slice_rec['n_holdout_strikes']} | Err(bps): FLAT={e_flat:.2f}, QTV={e_qtv:.2f}, SVI={svi_txt}"
    )
    fig.suptitle(title, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, metadata={"Software": "qtlab-oe31"})
    plt.close(fig)
    return out_path


@dataclass
class OE31Output:
    slices: pd.DataFrame
    heldout_legs: pd.DataFrame
    slice_registry: Dict[str, Dict[str, Any]]
    summary: Dict[str, Any]
    plot_paths: List[Path]


def run_smile_study(
    ledger_df: pd.DataFrame,
    pricer_bin: Path | str,
    source_label: str = "oe30_cached_ledger",
    resamples: int = BOOT_RESAMPLES,
    workers: int = 8,
    plot_dir: Optional[Path | str] = None,
) -> OE31Output:
    """Run the complete OE-31 single-expiry smile study on an OE-30 row ledger."""
    date_to_week = _date_to_week_map()
    weeks = [item["week_wednesday"].isoformat() for item in ms.weekly_schedule()]

    # Filter out Stage-1 non-standard rows for slice grouping
    std_mask = ~ledger_df["terminal_state"].isin(["excluded:other_symbol", "excluded:adjusted_or_other_root"])
    work_df = ledger_df[std_mask].copy()
    tickers_present = sorted(set(work_df["ticker"]))

    slice_records: List[Dict[str, Any]] = []
    slice_registry: Dict[str, Dict[str, Any]] = {}
    slice_full_map: Dict[str, pd.DataFrame] = {}
    heldout_eval_specs: List[Dict[str, Any]] = []
    parity_residuals_volpts: List[float] = []

    # Counters for oe10 exclusions and failures
    oe10_excl_counts = {
        "iv_mid_not_ok": int(work_df["terminal_state"].str.startswith("excluded:iv_mid:").sum()),
        "iv_unidentified": int((work_df["terminal_state"] == "excluded:iv_unidentified").sum()),
        "iv_weak_excluded_from_P": int((work_df["iv_mid_identifiability"] == "weak").sum()),
    }

    for (ticker, d_s, e_s), g in work_df.groupby(["ticker", "date", "expiry"], sort=True):
        slice_id = f"{ticker}_{d_s}_{e_s}"
        spot_s = g["spot"].dropna()
        r_s = g["rate_r"].dropna()
        q_s = g["div_yield_q"].dropna()
        t_s = g["T_years"].dropna()
        spot = float(spot_s.iloc[0]) if len(spot_s) else None
        r_val = float(r_s.iloc[0]) if len(r_s) else None
        q_val = float(q_s.iloc[0]) if len(q_s) else None
        T_val = float(t_s.iloc[0]) if len(t_s) else None
        F = spot * math.exp((r_val - q_val) * T_val) if (spot and r_val is not None and q_val is not None and T_val and T_val > 0) else None

        # Paired set P: both call & put retained, reliable, and OTM leg has OK bid & ask IV bands (§2)
        g_rel = g[(g["terminal_state"] == "retained") & (g["iv_mid_identifiability"] == "reliable")]
        c_by_k = {round(float(row.strike), 6): row for row in g_rel[g_rel["cp"] == "call"].itertuples(index=False)}
        p_by_k = {round(float(row.strike), 6): row for row in g_rel[g_rel["cp"] == "put"].itertuples(index=False)}
        common_k = sorted(set(c_by_k) & set(p_by_k))

        paired_rows: List[Dict[str, Any]] = []
        n_both_band_ok = 0
        for k_rnd in common_k:
            c_r, p_r = c_by_k[k_rnd], p_by_k[k_rnd]
            k_val = float(c_r.strike)
            otm_r = p_r if (F is not None and k_val < F) else c_r
            if otm_r.iv_bid_reason != "OK" or otm_r.iv_ask_reason != "OK":
                continue
            if c_r.iv_bid_reason == "OK" and c_r.iv_ask_reason == "OK" and p_r.iv_bid_reason == "OK" and p_r.iv_ask_reason == "OK":
                n_both_band_ok += 1
            pr_vp = 100.0 * (float(c_r.iv_mid) - float(p_r.iv_mid))
            parity_residuals_volpts.append(pr_vp)
            paired_rows.append({
                "strike": k_val,
                "k": math.log(k_val / F) if F else 0.0,
                "otm_cp": str(otm_r.cp),
                "otm_iv_bid": float(otm_r.iv_bid),
                "otm_iv_mid": float(otm_r.iv_mid),
                "otm_iv_ask": float(otm_r.iv_ask),
                "call_row": c_r,
                "put_row": p_r,
                "parity_resid_volpts": pr_vp,
            })

        p_strikes = [pr["strike"] for pr in paired_rows]
        feas = oe30.evaluate_slice_feasibility(p_strikes, spot)
        status = feas["status"]
        n_p = len(paired_rows)
        week_wed = date_to_week.get(str(d_s))

        if status == "empty" or F is None or spot is None or T_val is None or r_val is None or q_val is None:
            slice_records.append({
                "slice_id": slice_id, "ticker": ticker, "date": d_s, "expiry": e_s, "week_wednesday": week_wed,
                "spot": spot, "rate": r_val, "dividend": q_val, "T_years": T_val, "F": F,
                "status": "empty", "n_paired": 0, "n_both_band_ok": 0, "n_train": 0, "n_holdout_strikes": 0,
                "k_min": None, "k_max": None,
                "flat_ok": False, "flat_sigma": None,
                "qtv_ok": False, "qtv_failure_reason": "empty", "qtv_params": None,
                "svi_ok": False, "svi_failure_reason": "insufficient_points", "svi_params": None,
                "svi_min_g": None, "qtv_min_g": None,
                "obs_any_mid": False, "obs_any_robust": False,
                "obs_bounds_mid": 0, "obs_bounds_robust": 0, "obs_mono_mid": 0, "obs_mono_robust": 0,
                "obs_convex_mid": 0, "obs_convex_robust": 0,
                "qtv_fitted_viol": False, "svi_fitted_viol": False,
                "model_selected": None, "train_strikes": [], "holdout_strikes": [],
            })
            continue

        # Observed quote arbitrage checks on paired OTM IVs (de-Americanised C^E)
        ks_all = np.array([pr["strike"] for pr in paired_rows], dtype=float)
        sb_all = np.array([pr["otm_iv_bid"] for pr in paired_rows], dtype=float)
        sm_all = np.array([pr["otm_iv_mid"] for pr in paired_rows], dtype=float)
        sa_all = np.array([pr["otm_iv_ask"] for pr in paired_rows], dtype=float)
        obs_arb = check_observed_ce_arbitrage(spot, ks_all, T_val, r_val, q_val, sb_all, sm_all, sa_all)

        if status == "thin":
            # Thin chain: FLAT-only fallback, excluded from model comparison (§3)
            c_ivs = np.array([float(pr["call_row"].iv_mid) for pr in paired_rows], dtype=float)
            p_ivs = np.array([float(pr["put_row"].iv_mid) for pr in paired_rows], dtype=float)
            f_res = fit_flat(ks_all, F, c_ivs, p_ivs)
            k_arr = np.array([pr["k"] for pr in paired_rows], dtype=float)
            rec = {
                "slice_id": slice_id, "ticker": ticker, "date": d_s, "expiry": e_s, "week_wednesday": week_wed,
                "spot": spot, "rate": r_val, "dividend": q_val, "T_years": T_val, "F": F,
                "status": "thin", "n_paired": n_p, "n_both_band_ok": n_both_band_ok,
                "n_train": n_p, "n_holdout_strikes": 0,
                "k_min": float(np.min(k_arr)), "k_max": float(np.max(k_arr)),
                "flat_ok": f_res["ok"], "flat_sigma": f_res["sigma_atm"],
                "qtv_ok": False, "qtv_failure_reason": "thin_chain_flat_only", "qtv_params": None,
                "svi_ok": False, "svi_failure_reason": "insufficient_points", "svi_params": None,
                "svi_min_g": None, "qtv_min_g": None,
                **obs_arb,
                "qtv_fitted_viol": False, "svi_fitted_viol": False,
                "model_selected": "FLAT" if f_res["ok"] else None,
                "train_strikes": [float(x) for x in ks_all], "holdout_strikes": [],
            }
            slice_records.append(rec)
            if f_res["ok"]:
                slice_registry[slice_id] = {
                    "slice_id": slice_id, "ticker": ticker, "date": d_s, "expiry": e_s,
                    "spot": spot, "rate": r_val, "dividend": q_val, "T_years": T_val, "F": F,
                    "k_min": rec["k_min"], "k_max": rec["k_max"], "feasibility": "thin",
                    "model_selected": "FLAT", "flat_sigma": f_res["sigma_atm"],
                    "qtv_params": None, "svi_params": None,
                }
            continue

        # Feasible slice: split into training and held-out sets (§3)
        hold_set = set(round(float(x), 6) for x in feas["holdout_strikes"])
        train_rows = [pr for pr in paired_rows if round(pr["strike"], 6) not in hold_set]
        hold_rows = [pr for pr in paired_rows if round(pr["strike"], 6) in hold_set]
        assert len(hold_rows) == feas["n_holdout_strikes"] and len(train_rows) >= 6

        tr_strikes = np.array([pr["strike"] for pr in train_rows], dtype=float)
        tr_k = np.array([pr["k"] for pr in train_rows], dtype=float)
        tr_sig = np.array([pr["otm_iv_mid"] for pr in train_rows], dtype=float)
        tr_sb = np.array([pr["otm_iv_bid"] for pr in train_rows], dtype=float)
        tr_sa = np.array([pr["otm_iv_ask"] for pr in train_rows], dtype=float)
        tr_call_iv = np.array([float(pr["call_row"].iv_mid) for pr in train_rows], dtype=float)
        tr_put_iv = np.array([float(pr["put_row"].iv_mid) for pr in train_rows], dtype=float)
        tr_weights = compute_otm_weights(tr_sb, tr_sa)

        k_min, k_max = float(np.min(tr_k)), float(np.max(tr_k))
        delta = max(k_max - k_min, 1e-4)
        k_dense = np.linspace(k_min - 0.5 * delta, k_max + 0.5 * delta, DENSE_GRID_N)

        # Fit (a) FLAT, (b) QTV, (c) SVI
        f_res = fit_flat(tr_strikes, F, tr_call_iv, tr_put_iv)
        q_res = fit_qtv(tr_k, tr_sig, tr_weights, T_val)
        s_res = fit_svi(tr_k, tr_sig, tr_weights, T_val)

        # Fitted curve arbitrage checks on dense grid
        q_arb = {"any_violation": False, "min_g": None}
        if q_res["ok"]:
            wq, wpq, wppq = qtv_eval(k_dense, q_res["c0"], q_res["c1"], q_res["c2"])
            q_arb = check_fitted_curve_arbitrage(spot, F, T_val, r_val, q_val, k_dense, wq, wpq, wppq)
        s_arb = {"any_violation": (s_res["failure_reason"] == "butterfly_violation"), "min_g": s_res.get("min_g")}
        if s_res["ok"]:
            ws, wps, wpps = svi_eval(k_dense, s_res["a"], s_res["b"], s_res["rho"], s_res["m"], s_res["sigma"])
            s_arb = check_fitted_curve_arbitrage(spot, F, T_val, r_val, q_val, k_dense, ws, wps, wpps)

        best_model = "SVI" if s_res["ok"] else ("QTV" if q_res["ok"] else "FLAT")
        qtv_params = {"c0": q_res["c0"], "c1": q_res["c1"], "c2": q_res["c2"]} if q_res["ok"] else None
        svi_params = (
            {"a": s_res["a"], "b": s_res["b"], "rho": s_res["rho"], "m": s_res["m"], "sigma": s_res["sigma"]}
            if s_res["ok"] else None
        )
        rec = {
            "slice_id": slice_id, "ticker": ticker, "date": d_s, "expiry": e_s, "week_wednesday": week_wed,
            "spot": spot, "rate": r_val, "dividend": q_val, "T_years": T_val, "F": F,
            "status": "feasible", "n_paired": n_p, "n_both_band_ok": n_both_band_ok,
            "n_train": len(train_rows), "n_holdout_strikes": len(hold_rows),
            "k_min": k_min, "k_max": k_max,
            "flat_ok": f_res["ok"], "flat_sigma": f_res["sigma_atm"],
            "qtv_ok": q_res["ok"], "qtv_failure_reason": q_res["failure_reason"], "qtv_params": qtv_params,
            "svi_ok": s_res["ok"], "svi_failure_reason": s_res["failure_reason"], "svi_params": svi_params,
            "svi_min_g": s_arb["min_g"], "qtv_min_g": q_arb["min_g"],
            **obs_arb,
            "qtv_fitted_viol": bool(q_arb["any_violation"]),
            "svi_fitted_viol": bool(s_arb["any_violation"]),
            "model_selected": best_model,
            "train_strikes": [float(x) for x in tr_strikes],
            "holdout_strikes": [float(pr["strike"]) for pr in hold_rows],
        }
        slice_records.append(rec)
        slice_full_map[slice_id] = g
        slice_registry[slice_id] = {
            "slice_id": slice_id, "ticker": ticker, "date": d_s, "expiry": e_s,
            "spot": spot, "rate": r_val, "dividend": q_val, "T_years": T_val, "F": F,
            "k_min": k_min, "k_max": k_max, "feasibility": "feasible",
            "model_selected": best_model, "flat_sigma": f_res["sigma_atm"],
            "qtv_params": qtv_params, "svi_params": svi_params,
        }

        # Queue held-out leg American pricing for FLAT, QTV, and SVI (if SVI succeeded — NO imputation!)
        for pr in hold_rows:
            kv = pr["k"]
            sig_flat = f_res["sigma_atm"]
            sig_qtv = math.sqrt(max(float(qtv_eval(kv, q_res["c0"], q_res["c1"], q_res["c2"])[0]), 1e-12) / T_val) if q_res["ok"] else None
            sig_svi = math.sqrt(max(float(svi_eval(kv, s_res["a"], s_res["b"], s_res["rho"], s_res["m"], s_res["sigma"])[0]), 1e-12) / T_val) if s_res["ok"] else None
            for cp_name, leg_r in (("call", pr["call_row"]), ("put", pr["put_row"])):
                heldout_eval_specs.append({
                    "slice_id": slice_id, "ticker": ticker, "date": d_s, "expiry": e_s, "week_wednesday": week_wed,
                    "strike": float(pr["strike"]), "k": kv, "cp": cp_name,
                    "spot": spot, "rate": r_val, "dividend": q_val, "T_years": T_val,
                    "bid": float(leg_r.bid), "ask": float(leg_r.ask), "mid": float(leg_r.mid),
                    "iv_mid_obs": float(leg_r.iv_mid),
                    "sig_FLAT": sig_flat, "sig_QTV": sig_qtv, "sig_SVI": sig_svi,
                })

    # Batch American CRR N=500 pricing for all held-out legs
    price_reqs: List[Dict[str, Any]] = []
    price_map: List[Tuple[int, str]] = []
    for i, sp_rec in enumerate(heldout_eval_specs):
        for mname in ("FLAT", "QTV", "SVI"):
            sv = sp_rec[f"sig_{mname}"]
            if sv is not None and math.isfinite(sv) and sv > 0.0:
                price_reqs.append(american_price_request(
                    sp_rec["cp"], sp_rec["spot"], sp_rec["strike"], sp_rec["T_years"],
                    sp_rec["rate"], sp_rec["dividend"], sv, STEPS_SCORING,
                ))
                price_map.append((i, mname))

    price_resps = _run_price_chunked(price_reqs, pricer_bin, chunk_size=2000, workers=workers) if price_reqs else []
    priced: Dict[Tuple[int, str], float] = {
        (idx, mname): float(resp["price"]) for (idx, mname), resp in zip(price_map, price_resps)
    }

    heldout_rows: List[Dict[str, Any]] = []
    for i, sp_rec in enumerate(heldout_eval_specs):
        S = sp_rec["spot"]
        bid, ask, mid = sp_rec["bid"], sp_rec["ask"], sp_rec["mid"]
        obs_iv = sp_rec["iv_mid_obs"]
        bps = 1e4 / S
        row_out: Dict[str, Any] = {
            "slice_id": sp_rec["slice_id"], "ticker": sp_rec["ticker"], "date": sp_rec["date"],
            "expiry": sp_rec["expiry"], "week_wednesday": sp_rec["week_wednesday"],
            "strike": sp_rec["strike"], "k": sp_rec["k"], "cp": sp_rec["cp"],
            "spot": S, "bid": bid, "ask": ask, "mid": mid, "iv_mid_obs": obs_iv,
        }
        for mname in ("FLAT", "QTV", "SVI"):
            sv = sp_rec[f"sig_{mname}"]
            pv = priced.get((i, mname))
            row_out[f"sigma_{mname}"] = sv
            row_out[f"price_{mname}"] = pv
            if sv is not None and pv is not None:
                dist = max(bid - pv, pv - ask, 0.0)
                row_out[f"iv_err_{mname}_volpts"] = 100.0 * abs(sv - obs_iv)
                row_out[f"price_err_{mname}_bps"] = abs(pv - mid) * bps
                row_out[f"inside_spread_{mname}"] = (dist == 0.0)
                row_out[f"dist_outside_{mname}_bps"] = dist * bps
            else:
                row_out[f"iv_err_{mname}_volpts"] = None
                row_out[f"price_err_{mname}_bps"] = None
                row_out[f"inside_spread_{mname}"] = None
                row_out[f"dist_outside_{mname}_bps"] = None
        # Best available fallback (SVI -> QTV -> FLAT)
        best_m = "SVI" if row_out["price_SVI"] is not None else ("QTV" if row_out["price_QTV"] is not None else "FLAT")
        row_out["best_available_model"] = best_m
        row_out["price_err_BEST_bps"] = row_out[f"price_err_{best_m}_bps"]
        row_out["iv_err_BEST_volpts"] = row_out[f"iv_err_{best_m}_volpts"]
        row_out["inside_spread_BEST"] = row_out[f"inside_spread_{best_m}"]
        row_out["dist_outside_BEST_bps"] = row_out[f"dist_outside_{best_m}_bps"]
        heldout_rows.append(row_out)

    heldout_df = pd.DataFrame(heldout_rows)

    # Aggregate held-out leg metrics up to slice level
    by_slice = {sid: g for sid, g in heldout_df.groupby("slice_id", sort=False)} if len(heldout_df) else {}
    for rec in slice_records:
        g_h = by_slice.get(rec["slice_id"])
        for mname in ("FLAT", "QTV", "SVI", "BEST"):
            if g_h is not None and g_h[f"price_err_{mname}_bps"].notna().any():
                rec[f"holdout_iv_err_{mname}_volpts"] = float(g_h[f"iv_err_{mname}_volpts"].mean())
                rec[f"holdout_price_err_{mname}_bps"] = float(g_h[f"price_err_{mname}_bps"].mean())
                rec[f"holdout_inside_spread_{mname}"] = float(g_h[f"inside_spread_{mname}"].astype(float).mean())
                rec[f"holdout_dist_outside_{mname}_bps"] = float(g_h[f"dist_outside_{mname}_bps"].mean())
            else:
                rec[f"holdout_iv_err_{mname}_volpts"] = None
                rec[f"holdout_price_err_{mname}_bps"] = None
                rec[f"holdout_inside_spread_{mname}"] = None
                rec[f"holdout_dist_outside_{mname}_bps"] = None
        # Pairwise slice diffs (negative favours first model)
        ef, eq, es = rec["holdout_price_err_FLAT_bps"], rec["holdout_price_err_QTV_bps"], rec["holdout_price_err_SVI_bps"]
        rec["diff_QTV_minus_FLAT_bps"] = (eq - ef) if (eq is not None and ef is not None) else None
        rec["diff_SVI_minus_QTV_bps"] = (es - eq) if (es is not None and eq is not None) else None
        rec["diff_SVI_minus_FLAT_bps"] = (es - ef) if (es is not None and ef is not None) else None

    slices_df = pd.DataFrame(slice_records)

    # Bootstrap inference on 96-week grid (feasible slices)
    feas_df = slices_df[slices_df["status"] == "feasible"].copy() if len(slices_df) else slices_df
    off_schedule = feas_df[feas_df["week_wednesday"].isna()]["slice_id"].tolist() if len(feas_df) else []
    cache = st._CountsCache(len(weeks), resamples, BOOT_SEED)

    comparisons: Dict[str, Any] = {}
    for col in ("diff_QTV_minus_FLAT_bps", "diff_SVI_minus_QTV_bps", "diff_SVI_minus_FLAT_bps"):
        comparisons[col] = _bootstrap_slice_diff(feas_df, col, tickers_present, weeks, cache)

    # Per-model equal-stock and pooled-slice metrics
    model_summaries: Dict[str, Any] = {}
    for mname in ("FLAT", "QTV", "SVI", "BEST"):
        sub = feas_df[feas_df[f"holdout_price_err_{mname}_bps"].notna()] if len(feas_df) else feas_df
        if len(sub) == 0:
            model_summaries[mname] = {"n_slices": 0, "equal_stock": {}, "pooled_slice": {}}
            continue
        by_t = sub.groupby("ticker", sort=True)
        model_summaries[mname] = {
            "n_slices": int(len(sub)),
            "n_tickers": int(sub["ticker"].nunique()),
            "equal_stock": {
                "iv_err_volpts": float(by_t[f"holdout_iv_err_{mname}_volpts"].mean().mean()),
                "price_err_bps": float(by_t[f"holdout_price_err_{mname}_bps"].mean().mean()),
                "inside_spread_pct": float(100.0 * by_t[f"holdout_inside_spread_{mname}"].mean().mean()),
                "dist_outside_bps": float(by_t[f"holdout_dist_outside_{mname}_bps"].mean().mean()),
            },
            "pooled_slice": {
                "iv_err_volpts": float(sub[f"holdout_iv_err_{mname}_volpts"].mean()),
                "price_err_bps": float(sub[f"holdout_price_err_{mname}_bps"].mean()),
                "inside_spread_pct": float(100.0 * sub[f"holdout_inside_spread_{mname}"].mean()),
                "dist_outside_bps": float(sub[f"holdout_dist_outside_{mname}_bps"].mean()),
            },
        }

    # SVI failure counts (exact reasons, feasible slices only)
    svi_fail_counts = {r: 0 for r in SVI_FAILURE_REASONS}
    if len(feas_df):
        for r_str in feas_df.loc[~feas_df["svi_ok"], "svi_failure_reason"]:
            svi_fail_counts[str(r_str)] = svi_fail_counts.get(str(r_str), 0) + 1

    # Observed vs fitted violations summary
    viol_summary = {
        "observed_on_feasible_slices": {
            "n_slices": int(len(feas_df)),
            "slices_with_any_mid_violation": int(feas_df["obs_any_mid"].sum()) if len(feas_df) else 0,
            "slices_with_any_robust_violation": int(feas_df["obs_any_robust"].sum()) if len(feas_df) else 0,
            "bounds_mid": int(feas_df["obs_bounds_mid"].sum()) if len(feas_df) else 0,
            "bounds_robust": int(feas_df["obs_bounds_robust"].sum()) if len(feas_df) else 0,
            "mono_mid": int(feas_df["obs_mono_mid"].sum()) if len(feas_df) else 0,
            "mono_robust": int(feas_df["obs_mono_robust"].sum()) if len(feas_df) else 0,
            "convex_mid": int(feas_df["obs_convex_mid"].sum()) if len(feas_df) else 0,
            "convex_robust": int(feas_df["obs_convex_robust"].sum()) if len(feas_df) else 0,
        },
        "fitted_on_feasible_slices": {
            "FLAT_violations": 0,
            "QTV_slices_with_violation": int(feas_df["qtv_fitted_viol"].sum()) if len(feas_df) else 0,
            "SVI_slices_with_violation": int(feas_df["svi_fitted_viol"].sum()) if len(feas_df) else 0,
        },
    }

    # Parity residual distribution (sigma_call - sigma_put in vol pts)
    pr_arr = np.array(parity_residuals_volpts, dtype=float)
    parity_summary = {
        "n_paired_strikes": int(len(pr_arr)),
        "mean_volpts": float(np.mean(pr_arr)) if len(pr_arr) else None,
        "median_volpts": float(np.median(pr_arr)) if len(pr_arr) else None,
        "p05_volpts": float(np.percentile(pr_arr, 5)) if len(pr_arr) else None,
        "p95_volpts": float(np.percentile(pr_arr, 95)) if len(pr_arr) else None,
        "abs_median_volpts": float(np.median(np.abs(pr_arr))) if len(pr_arr) else None,
    }

    # Diagnostic PNG plots (§8: first feasible slice per ticker + 5 worst held-out per model)
    plot_paths: List[Path] = []
    if plot_dir is not None and len(feas_df):
        plot_root = Path(plot_dir)
        selected_ids: List[str] = []
        rec_by_id = {r["slice_id"]: r for r in slice_records}
        # First feasible slice per ticker
        for t, g_t in feas_df.groupby("ticker", sort=True):
            sid = str(g_t.sort_values(["date", "expiry"], kind="mergesort").iloc[0]["slice_id"])
            if sid not in selected_ids:
                selected_ids.append(sid)
        # 5 worst held-out price error slices per model
        for mname in ("FLAT", "QTV", "SVI"):
            col = f"holdout_price_err_{mname}_bps"
            sub = feas_df[feas_df[col].notna()].sort_values([col, "slice_id"], ascending=[False, True], kind="mergesort")
            for sid in sub["slice_id"].head(5):
                if str(sid) not in selected_ids:
                    selected_ids.append(str(sid))
        for sid in selected_ids:
            if sid in rec_by_id and sid in slice_full_map:
                p_out = render_slice_diagnostic_plot(rec_by_id[sid], slice_full_map[sid], plot_root / f"{sid}.png")
                plot_paths.append(p_out)

    # Coverage per ticker
    cov_by_ticker: Dict[str, Dict[str, int]] = {}
    for t in sorted(set(tickers_present) | {"MSTR"}):
        sub_t = slices_df[slices_df["ticker"] == t] if len(slices_df) else slices_df
        cov_by_ticker[t] = {
            "feasible": int((sub_t["status"] == "feasible").sum()) if len(sub_t) else 0,
            "thin": int((sub_t["status"] == "thin").sum()) if len(sub_t) else 0,
            "empty": int((sub_t["status"] == "empty").sum()) if len(sub_t) else 0,
            "status": "no_data" if len(sub_t) == 0 else "ok",
        }

    summary: Dict[str, Any] = {
        "spec": SPEC_REF,
        "source": source_label,
        "dates_previously_inspected": True,
        "config": {
            "steps_scoring": STEPS_SCORING,
            "band_floor_vol": BAND_FLOOR,
            "weight_cap_mult": WEIGHT_CAP_MULT,
            "dense_grid_n": DENSE_GRID_N,
            "butterfly_tol": BUTTERFLY_TOL,
            "bootstrap_resamples": int(resamples),
            "bootstrap_seed": int(BOOT_SEED),
            "primary_block_L": int(PRIMARY_BLOCK),
            "sensitivity_blocks_L": list(SENSITIVITY_BLOCKS),
        },
        "slice_counts": {
            "total": int(len(slices_df)),
            "feasible": int((slices_df["status"] == "feasible").sum()) if len(slices_df) else 0,
            "thin": int((slices_df["status"] == "thin").sum()) if len(slices_df) else 0,
            "empty": int((slices_df["status"] == "empty").sum()) if len(slices_df) else 0,
            "off_schedule_feasible_slices": off_schedule,
            "per_ticker": cov_by_ticker,
        },
        "oe10_exclusions": oe10_excl_counts,
        "parity_residuals": parity_summary,
        "svi_failures": {
            "total_failed_feasible_slices": int(sum(svi_fail_counts.values())),
            "total_succeeded_feasible_slices": int(feas_df["svi_ok"].sum()) if len(feas_df) else 0,
            "by_reason": svi_fail_counts,
        },
        "violations": viol_summary,
        "models": model_summaries,
        "H_OE31_1_QTV_minus_FLAT": comparisons["diff_QTV_minus_FLAT_bps"],
        "secondary_comparisons": {
            "SVI_minus_QTV": comparisons["diff_SVI_minus_QTV_bps"],
            "SVI_minus_FLAT": comparisons["diff_SVI_minus_FLAT_bps"],
        },
        "plots": [p.name for p in plot_paths],
    }

    # Drop nested dict/list columns when building flat CSV-safe slices DataFrame
    flat_slices = slices_df.copy()
    for col in ("qtv_params", "svi_params", "train_strikes", "holdout_strikes"):
        if col in flat_slices.columns:
            flat_slices[col] = flat_slices[col].map(lambda v: json.dumps(v, sort_keys=True) if v is not None else "")

    return OE31Output(
        slices=flat_slices,
        heldout_legs=heldout_df,
        slice_registry=slice_registry,
        summary=summary,
        plot_paths=plot_paths,
    )


def write_outputs(out: OE31Output, out_dir: Path | str) -> Dict[str, Path]:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    for fname, df in (
        ("oe31_slice_fits.csv", out.slices),
        ("oe31_heldout_legs.csv", out.heldout_legs),
    ):
        p = out_p / fname
        p.write_text(df.to_csv(index=False, lineterminator="\n"), encoding="utf-8", newline="\n")
        written[fname] = p

    p_sum = out_p / "oe31_summary.json"
    p_sum.write_text(json.dumps(out.summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    written["oe31_summary.json"] = p_sum

    p_reg = out_p / "oe31_slice_registry.json"
    p_reg.write_text(json.dumps(out.slice_registry, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    written["oe31_slice_registry.json"] = p_reg
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OE-31 Single-Expiry Smile Fitting and Held-Out Evaluation")
    p.add_argument("--oe30-ledger", type=str, default=str(Path("outputs") / "oe30" / "oe30_row_ledger.parquet"))
    p.add_argument("--out", type=str, default=str(Path("outputs") / "oe31"))
    p.add_argument("--pricer-bin", type=str, default=None)
    p.add_argument("--bootstrap-resamples", type=int, default=BOOT_RESAMPLES)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--offline-fixture", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    from .pricer_bridge import find_pricer_binary
    pbin = find_pricer_binary(args.pricer_bin, required=True)
    assert pbin is not None
    plot_dir = None if args.no_plots else (Path(args.out) / "plots")

    if args.offline_fixture:
        from . import oe31_fixture as oe31fx
        ledger = oe31fx.build_offline_ledger(pbin)
        out = run_smile_study(
            ledger, pricer_bin=pbin, source_label="offline_fixture",
            resamples=int(args.bootstrap_resamples), workers=int(args.workers), plot_dir=plot_dir,
        )
    else:
        ledger = pd.read_parquet(args.oe30_ledger)
        out = run_smile_study(
            ledger, pricer_bin=pbin, source_label="oe30_cached_ledger",
            resamples=int(args.bootstrap_resamples), workers=int(args.workers), plot_dir=plot_dir,
        )
    write_outputs(out, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
