"""OE-90 Economically Consistent Multi-Regime Generators & Pure-NumPy Analytic Pricers.

Implements all five frozen regimes from ``docs/oe90_spec.md`` §5:
  * ``R1_BSM_MATCHED``: Constant volatility GBM (``sigma = 0.22``).
  * ``R2_TERM_VOL``: Deterministic piecewise-varying forward volatility
    (``sigma_short = 0.30`` for ``t < 0.125``, ``sigma_long = 0.18`` for ``t >= 0.125``).
  * ``R3_HESTON_SV`` (PRIMARY): Correlated Heston stochastic volatility
    (``v0 = theta = 0.04, kappa = 2.0, xi = 0.50, rho = -0.70``), simulated via
    full-truncation Euler with ``substeps = 10`` and priced via Albrecher et al. (2007)
    branch-cut-free characteristic function with cached Gauss-Legendre quadrature.
  * ``R4_MERTON_JUMP``: Merton (1976) jump-diffusion
    (``sigma_d = 0.16, lam = 1.5, mu_j = -0.08, sigma_j = 0.10``), priced via exact
    Poisson-weighted BSM series.
  * ``R5_SPARSE_NOISY_OUTAGE``: ``R3_HESTON_SV`` truth with sparse irregular strike grids,
    wider spreads, and 15% random chain-outage days.

Strictly enforces separation of physical measure (``P``), pricing measure (``Q``), and
observable filtration (``ObservedMarketState``, containing zero latent variance, zero
future spots, and zero true parameters).

Pure NumPy + Python stdlib (zero SciPy / zero CVXPY).
"""

from __future__ import annotations

import datetime
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .oe90_ledger import OptionLeg

DEV_SEED = 20260910
VAL_SEED = 20260920
BOOT_SEED = 20260999

REGIMES: Tuple[str, ...] = (
    "R1_BSM_MATCHED",
    "R2_TERM_VOL",
    "R3_HESTON_SV",
    "R4_MERTON_JUMP",
    "R5_SPARSE_NOISY_OUTAGE",
)

REGIME_PARAMS: Dict[str, Dict[str, Any]] = {
    "R1_BSM_MATCHED": {"sigma": 0.22},
    "R2_TERM_VOL": {"sigma_short": 0.30, "sigma_long": 0.18, "t_split": 0.125},
    "R3_HESTON_SV": {"v0": 0.04, "kappa": 2.0, "theta": 0.04, "xi": 0.50, "rho": -0.70},
    "R4_MERTON_JUMP": {"sigma_d": 0.16, "lam": 1.5, "mu_j": -0.08, "sigma_j": 0.10},
    "R5_SPARSE_NOISY_OUTAGE": {
        "v0": 0.04, "kappa": 2.0, "theta": 0.04, "xi": 0.50, "rho": -0.70,
        "outage_prob": 0.15,
    },
}

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRTPI = 1.0 / math.sqrt(math.pi)
_GL_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
_GH21_X, _GH21_W = np.polynomial.hermite.hermgauss(21)
_GH21_Z = _SQRT2 * _GH21_X
_GH21_PROB_W = _INV_SQRTPI * _GH21_W
_BASE_VAL_DATE = datetime.date(2026, 9, 1)


# --------------------------------------------------------------------------------------
# Pure-NumPy / Stdlib BSM Pricer, Greeks & IV Inversion
# --------------------------------------------------------------------------------------
def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / _SQRT2)


def _norm_pdf(z: float) -> float:
    return _INV_SQRT2PI * math.exp(-0.5 * z * z)


def bsm_price(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """Exact European BSM option price with continuous dividend yield ``q``."""
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if tau <= 0.0:
        return float(max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0))
    df_q = math.exp(-q * tau)
    df_r = math.exp(-r * tau)
    if sigma <= 0.0 or sigma * math.sqrt(tau) < 1e-14:
        fwd_disc_diff = S * df_q - K * df_r
        return float(max(fwd_disc_diff, 0.0) if option_type == "call" else max(-fwd_disc_diff, 0.0))
    vs = sigma * math.sqrt(tau)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / vs
    d2 = d1 - vs
    if option_type == "call":
        return float(S * df_q * _norm_cdf(d1) - K * df_r * _norm_cdf(d2))
    return float(K * df_r * _norm_cdf(-d2) - S * df_q * _norm_cdf(-d1))


def bsm_greeks(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str = "call",
) -> Dict[str, float]:
    """Exact European BSM price and analytic Greeks (``vega_raw`` per 1.0 decimal vol)."""
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if tau <= 0.0:
        p = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
        if option_type == "call":
            dlt = 1.0 if S > K else (0.5 if S == K else 0.0)
        else:
            dlt = -1.0 if S < K else (-0.5 if S == K else 0.0)
        return {"price": float(p), "delta": float(dlt), "gamma": 0.0, "vega_raw": 0.0, "theta": 0.0}

    df_q = math.exp(-q * tau)
    df_r = math.exp(-r * tau)
    vs = sigma * math.sqrt(tau)
    if sigma <= 0.0 or vs < 1e-14:
        fwd_diff = S * df_q - K * df_r
        if option_type == "call":
            p = max(fwd_diff, 0.0)
            dlt = df_q if fwd_diff > 0.0 else 0.0
        else:
            p = max(-fwd_diff, 0.0)
            dlt = -df_q if fwd_diff < 0.0 else 0.0
        return {"price": float(p), "delta": float(dlt), "gamma": 0.0, "vega_raw": 0.0, "theta": 0.0}

    sqrt_t = math.sqrt(tau)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / vs
    d2 = d1 - vs
    nd1 = _norm_cdf(d1)
    nd2 = _norm_cdf(d2)
    pdf1 = _norm_pdf(d1)

    gamma = float(df_q * pdf1 / (S * vs))
    vega_raw = float(S * df_q * pdf1 * sqrt_t)
    common_theta = -(S * df_q * pdf1 * sigma) / (2.0 * sqrt_t)
    if option_type == "call":
        price = float(S * df_q * nd1 - K * df_r * nd2)
        delta = float(df_q * nd1)
        theta = float(common_theta + q * S * df_q * nd1 - r * K * df_r * nd2)
    else:
        price = float(K * df_r * _norm_cdf(-d2) - S * df_q * _norm_cdf(-d1))
        delta = float(df_q * (nd1 - 1.0))
        theta = float(common_theta - q * S * df_q * _norm_cdf(-d1) + r * K * df_r * _norm_cdf(-d2))
    return {"price": price, "delta": delta, "gamma": gamma, "vega_raw": vega_raw, "theta": theta}


def invert_bsm_iv(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    price: float,
    option_type: str = "call",
) -> Optional[float]:
    """Pure-stdlib bracketed bisection European implied volatility inversion."""
    if tau <= 0.0 or S <= 0.0 or K <= 0.0 or not math.isfinite(price):
        return None
    df_q = math.exp(-q * tau)
    df_r = math.exp(-r * tau)
    if option_type == "call":
        lb = max(S * df_q - K * df_r, 0.0)
        ub = S * df_q
    else:
        lb = max(K * df_r - S * df_q, 0.0)
        ub = K * df_r
    if price <= lb + 1e-12 * max(S, 1.0) or price >= ub - 1e-12 * max(S, 1.0):
        return None
    lo, hi = 1e-6, 3.0
    f_lo = bsm_price(S, K, tau, r, q, lo, option_type) - price
    f_hi = bsm_price(S, K, tau, r, q, hi, option_type) - price
    while f_hi < 0.0 and hi < 15.0:
        hi *= 2.0
        f_hi = bsm_price(S, K, tau, r, q, hi, option_type) - price
    if f_lo > 0.0 or f_hi < 0.0:
        return None
    for _ in range(85):
        mid = 0.5 * (lo + hi)
        fm = bsm_price(S, K, tau, r, q, mid, option_type) - price
        if abs(fm) <= 1e-12 * max(S, 1.0) or (hi - lo) <= 1e-11 * max(1.0, mid):
            return float(mid)
        if fm < 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


# --------------------------------------------------------------------------------------
# Albrecher et al. (2007) "Little Heston Trap" Pricer & Exact Oracle MV Delta
# --------------------------------------------------------------------------------------
def _effective_heston_n_quad(n_quad: int, v0: float, tau: float) -> int:
    """Auto-escalate Gauss-Legendre order for low integrated variance ``v0 * tau``."""
    var_t = max(float(v0), 1e-6) * max(float(tau), 0.0)
    if var_t >= 0.01:
        min_n = 64
    elif var_t >= 0.002:
        min_n = 128
    elif var_t >= 0.0005:
        min_n = 256
    else:
        min_n = 512
    return max(int(n_quad), min_n)


def _get_heston_quad_nodes(
    n_quad: int,
    tau: float,
    v0: float,
    theta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Adaptive-scale log-mapped Gauss-Legendre rule ``u = -L * ln((1 + z) / 2)`` on ``(0, inf)``."""
    nq = max(16, int(n_quad))
    cached = _GL_CACHE.get(nq)
    if cached is None:
        z, w = np.polynomial.legendre.leggauss(nq)
        x = 0.5 * (z + 1.0)
        u0 = -np.log(x)
        w0 = 0.5 * w / x
        cached = (u0, w0)
        _GL_CACHE[nq] = cached
    u0, w0 = cached
    v_eff = min(max(float(v0), 1e-4), max(float(theta), 1e-4))
    L = max(35.0, min(800.0, 2.5 / math.sqrt(max(v_eff * tau, 1e-8))))
    return L * u0, L * w0


def _heston_cf_albrecher(
    u: np.ndarray,
    tau: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Albrecher et al. (2007) branch-cut-free Heston CF ``(phi(u), D(u, tau))``."""
    iu = 1j * u
    b_minus = kappa - rho * xi * iu
    d = np.sqrt(b_minus * b_minus + (xi * xi) * (iu + u * u))
    # Ensure Re(d) >= 0 so exp(-d * tau) decays cleanly without branch-cut jumps
    d = np.where(np.real(d) < 0.0, -d, d)
    g2 = (b_minus - d) / (b_minus + d)
    exp_dt = np.exp(-d * tau)
    one_minus_g2_exp = 1.0 - g2 * exp_dt
    one_minus_g2 = 1.0 - g2
    C_val = (
        iu * (r - q) * tau
        + (kappa * theta / (xi * xi)) * ((b_minus - d) * tau - 2.0 * np.log(one_minus_g2_exp / one_minus_g2))
    )
    D_val = ((b_minus - d) / (xi * xi)) * ((1.0 - exp_dt) / one_minus_g2_exp)
    phi = np.exp(C_val + D_val * v0)
    return phi, D_val


def heston_calls_vectorized_albrecher(
    S: float,
    strikes: np.ndarray,
    tau: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    n_quad: int = 64,
) -> np.ndarray:
    """Vectorized Albrecher-Heston European call prices for an array of strikes (1 CF pass)."""
    K_arr = np.asarray(strikes, dtype=np.float64)
    if tau <= 0.0:
        return np.maximum(S - K_arr, 0.0)
    if xi <= 1e-5:
        sig_eff = math.sqrt(max(theta + (v0 - theta) * (1.0 - math.exp(-kappa * tau)) / max(kappa * tau, 1e-12), 1e-12))
        return np.array([bsm_price(S, float(k), tau, r, q, sig_eff, "call") for k in K_arr], dtype=np.float64)

    eff_n_quad = _effective_heston_n_quad(n_quad, v0, tau)
    u, w = _get_heston_quad_nodes(eff_n_quad, tau, v0, theta)
    phi_u, _ = _heston_cf_albrecher(u, tau, r, q, v0, kappa, theta, xi, rho)
    phi_u_m_i, _ = _heston_cf_albrecher(u - 1j, tau, r, q, v0, kappa, theta, xi, rho)
    phi_m_i = math.exp((r - q) * tau)

    # log(K / S) shape (n_K, 1), u shape (1, n_u)
    ln_ks = np.log(K_arr / S)[:, None]
    exp_term = np.exp(-1j * ln_ks * u[None, :])
    inv_iu = 1.0 / (1j * u[None, :])

    int2 = np.real(exp_term * phi_u[None, :] * inv_iu) @ w
    int1 = np.real(exp_term * (phi_u_m_i[None, :] / phi_m_i) * inv_iu) @ w

    P1 = 0.5 + int1 / math.pi
    P2 = 0.5 + int2 / math.pi
    df_q = math.exp(-q * tau)
    df_r = math.exp(-r * tau)
    calls = S * df_q * P1 - K_arr * df_r * P2
    lb = np.maximum(S * df_q - K_arr * df_r, 0.0)
    ub = S * df_q
    return np.clip(calls, lb, ub)


def heston_call_price_albrecher(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    n_quad: int = 64,
) -> float:
    """Albrecher et al. (2007) branch-cut-free Heston European call price."""
    return float(
        heston_calls_vectorized_albrecher(
            S, np.array([float(K)], dtype=np.float64), tau, r, q, v0, kappa, theta, xi, rho, n_quad=n_quad
        )[0]
    )


def heston_put_price_albrecher(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    n_quad: int = 64,
) -> float:
    """Albrecher-Heston European put price via exact European put-call parity."""
    c = heston_call_price_albrecher(S, K, tau, r, q, v0, kappa, theta, xi, rho, n_quad=n_quad)
    if tau <= 0.0:
        return float(max(K - S, 0.0))
    return float(max(c - S * math.exp(-q * tau) + K * math.exp(-r * tau), 0.0))


def heston_option_and_mv_delta(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    option_type: str = "call",
    n_quad: int = 64,
) -> Dict[str, float]:
    """Compute exact Albrecher-Heston price, ``dV/dS``, ``dV/dv``, and minimum-variance delta.

    Uses exact CF differentiation for ``dV/dv`` and ``dV/dS`` (scale-invariant ``e^{-q tau} P1``
    for calls, ``e^{-q tau}(P1 - 1)`` for puts; verified to ``< 1e-8`` against central FD).
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if tau <= 0.0:
        p = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
        dlt = (1.0 if S > K else 0.0) if option_type == "call" else (-1.0 if S < K else 0.0)
        return {
            "price": float(p), "dV_dS": float(dlt), "dV_dv": 0.0,
            "mv_delta": float(dlt), "bs_iv": 0.0, "bs_delta": float(dlt), "bs_vega_raw": 0.0,
        }
    if xi <= 1e-5:
        # Exact deterministic integrated-variance BSM limit (guards xi -> 0 without ZeroDivisionError)
        alpha_k = (1.0 - math.exp(-kappa * tau)) / (kappa * tau) if kappa * tau > 1e-12 else 1.0
        v_bar = max(theta + (v0 - theta) * alpha_k, 1e-12)
        sig_eff = math.sqrt(v_bar)
        bg = bsm_greeks(S, K, tau, r, q, sig_eff, option_type)
        dV_dv_lim = (bg["vega_raw"] / (2.0 * sig_eff)) * alpha_k if (xi > 0.0 and sig_eff > 1e-12) else 0.0
        return {
            "price": float(bg["price"]),
            "dV_dS": float(bg["delta"]),
            "dV_dv": float(dV_dv_lim),
            "mv_delta": float(bg["delta"]),
            "bs_iv": float(sig_eff),
            "bs_delta": float(bg["delta"]),
            "bs_vega_raw": float(bg["vega_raw"]),
        }

    eff_n_quad = _effective_heston_n_quad(n_quad, v0, tau)
    u, w = _get_heston_quad_nodes(eff_n_quad, tau, v0, theta)
    phi_u, D_u = _heston_cf_albrecher(u, tau, r, q, v0, kappa, theta, xi, rho)
    phi_u_m_i, D_u_m_i = _heston_cf_albrecher(u - 1j, tau, r, q, v0, kappa, theta, xi, rho)
    phi_m_i = math.exp((r - q) * tau)

    ln_ks = math.log(K / S)
    exp_term = np.exp(-1j * ln_ks * u)
    inv_iu = 1.0 / (1j * u)

    P1 = 0.5 + float(np.real(exp_term * (phi_u_m_i / phi_m_i) * inv_iu) @ w) / math.pi
    P2 = 0.5 + float(np.real(exp_term * phi_u * inv_iu) @ w) / math.pi
    dP1_dv = float(np.real(exp_term * (phi_u_m_i * D_u_m_i / phi_m_i) * inv_iu) @ w) / math.pi
    dP2_dv = float(np.real(exp_term * (phi_u * D_u) * inv_iu) @ w) / math.pi

    df_q = math.exp(-q * tau)
    df_r = math.exp(-r * tau)
    call_p = float(np.clip(S * df_q * P1 - K * df_r * P2, max(S * df_q - K * df_r, 0.0), S * df_q))
    dC_dS = float(df_q * P1)
    dV_dv = float(S * df_q * dP1_dv - K * df_r * dP2_dv)  # identical for calls and puts by parity!

    if option_type == "call":
        price = call_p
        dV_dS = dC_dS
    else:
        price = float(max(call_p - S * df_q + K * df_r, 0.0))
        dV_dS = float(dC_dS - df_q)

    # Exact Heston minimum-variance delta: dV/dS + (dV/dv) * (rho * xi / S)
    mv_delta = float(dV_dS + dV_dv * (rho * xi / S))
    iv = invert_bsm_iv(S, K, tau, r, q, price, option_type)
    if iv is not None:
        bg = bsm_greeks(S, K, tau, r, q, iv, option_type)
        bs_iv = float(iv)
        bs_delta = float(bg["delta"])
        bs_vega_raw = float(bg["vega_raw"])
    else:
        bs_iv = math.sqrt(max(v0, 1e-8))
        bg = bsm_greeks(S, K, tau, r, q, bs_iv, option_type)
        bs_delta = float(bg["delta"])
        bs_vega_raw = float(bg["vega_raw"])

    return {
        "price": price,
        "dV_dS": dV_dS,
        "dV_dv": dV_dv,
        "mv_delta": mv_delta,
        "bs_iv": bs_iv,
        "bs_delta": bs_delta,
        "bs_vega_raw": bs_vega_raw,
    }


# --------------------------------------------------------------------------------------
# Merton (1976) Jump-Diffusion & Deterministic Term-Structure Effective Vol
# --------------------------------------------------------------------------------------
def merton_jump_price(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    sigma_d: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    option_type: str = "call",
    max_terms: int = 40,
) -> float:
    """Exact Merton (1976) Poisson-weighted BSM European option price."""
    if tau <= 0.0:
        return float(max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0))
    kappa_j = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    lam_p = lam * (1.0 + kappa_j)
    lam_t = lam_p * tau
    total = 0.0
    pois_w = math.exp(-lam_t)
    for n in range(max_terms):
        if n > 0:
            pois_w *= lam_t / n
        if pois_w < 1e-16 and n > lam_t + 5.0:
            break
        r_n = r - lam * kappa_j + (n * (mu_j + 0.5 * sigma_j * sigma_j)) / tau
        sig_n = math.sqrt(sigma_d * sigma_d + (n * sigma_j * sigma_j) / tau)
        total += pois_w * bsm_price(S, K, tau, r_n, q, sig_n, option_type=option_type)
    return float(total)


def merton_price_delta(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    sigma_d: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    option_type: str = "call",
    max_terms: int = 40,
) -> float:
    """Exact Merton (1976) partial price delta ``dV_Merton/dS`` via Poisson-weighted BSM series."""
    if tau <= 0.0:
        if option_type == "call":
            return 1.0 if S > K else (0.5 if S == K else 0.0)
        return -1.0 if S < K else (-0.5 if S == K else 0.0)
    kappa_j = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    lam_p = lam * (1.0 + kappa_j)
    lam_t = lam_p * tau
    total = 0.0
    pois_w = math.exp(-lam_t)
    for n in range(max_terms):
        if n > 0:
            pois_w *= lam_t / n
        if pois_w < 1e-16 and n > lam_t + 5.0:
            break
        r_n = r - lam * kappa_j + (n * (mu_j + 0.5 * sigma_j * sigma_j)) / tau
        sig_n = math.sqrt(sigma_d * sigma_d + (n * sigma_j * sigma_j) / tau)
        total += pois_w * bsm_greeks(S, K, tau, r_n, q, sig_n, option_type=option_type)["delta"]
    return float(total)


def merton_mv_delta(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    sigma_d: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    option_type: str = "call",
    max_terms: int = 40,
) -> float:
    """Exact 21-point Gauss-Hermite Merton (1976) minimum-variance delta.

    Minimizes instantaneous ``Var(dV - Delta * dS)`` across combined Brownian diffusion
    and compound Poisson jump shocks ``J ~ N(mu_j, sigma_j^2)``:
      ``Delta_MV = (sigma_d^2 * S^2 * dV/dS + lam * S * E[(e^J - 1)(V(S e^J) - V(S))]) /
                   (sigma_d^2 * S^2 + lam * S^2 * E[(e^J - 1)^2])``.
    """
    if tau <= 0.0:
        if option_type == "call":
            return 1.0 if S > K else (0.5 if S == K else 0.0)
        return -1.0 if S < K else (-0.5 if S == K else 0.0)
    dV_dS = merton_price_delta(
        S, K, tau, r, q, sigma_d, lam, mu_j, sigma_j, option_type=option_type, max_terms=max_terms,
    )
    if lam <= 0.0:
        return float(dV_dS)
    v_curr = merton_jump_price(
        S, K, tau, r, q, sigma_d, lam, mu_j, sigma_j, option_type=option_type, max_terms=max_terms,
    )
    j_nodes = mu_j + sigma_j * _GH21_Z
    y_nodes = np.exp(j_nodes) - 1.0
    v_jumped = np.array(
        [
            merton_jump_price(
                S * float(math.exp(float(jn))), K, tau, r, q,
                sigma_d, lam, mu_j, sigma_j, option_type=option_type, max_terms=max_terms,
            )
            for jn in j_nodes
        ],
        dtype=np.float64,
    )
    e_cov_jump = float(np.dot(_GH21_PROB_W, y_nodes * (v_jumped - v_curr)))
    e_var_jump = float(np.dot(_GH21_PROB_W, y_nodes * y_nodes))
    s2 = S * S
    num = (sigma_d * sigma_d) * s2 * dV_dS + lam * S * e_cov_jump
    den = (sigma_d * sigma_d) * s2 + lam * s2 * e_var_jump
    if den <= 1e-18:
        return float(dV_dS)
    return float(num / den)


def term_vol_effective_sigma(
    t_now: float,
    T: float,
    regime_params: Optional[Mapping[str, Any]] = None,
) -> float:
    """Exact RMS forward volatility over ``[t_now, T]`` for ``R2_TERM_VOL``."""
    p = regime_params if regime_params is not None else REGIME_PARAMS["R2_TERM_VOL"]
    sig_s = float(p.get("sigma_short", 0.30))
    sig_l = float(p.get("sigma_long", 0.18))
    t_sp = float(p.get("t_split", 0.125))
    tau = T - t_now
    if tau <= 1e-14:
        return sig_s if t_now < t_sp else sig_l
    if T <= t_sp:
        return sig_s
    if t_now >= t_sp:
        return sig_l
    int_var = sig_s * sig_s * (t_sp - t_now) + sig_l * sig_l * (T - t_sp)
    return float(math.sqrt(max(int_var / tau, 1e-12)))


# --------------------------------------------------------------------------------------
# Strictly Causal Filtration & Multi-Regime Path Generator
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ObservedMarketState:
    """Strictly causal observable state at ``t_k`` (ZERO latent variance, future spots, or true params)."""

    step_idx: int
    t: float
    tau_remaining_list: Tuple[float, ...]
    spot: float
    rate: float
    dividend: float
    observed_atm_iv: float
    chain_quotes_bundle_or_None: Optional[Dict[str, Any]]
    is_outage: bool
    prev_spots: Tuple[float, ...]
    prev_times: Tuple[float, ...]


@dataclass
class SimulatedPath:
    """Full simulated path separating physical truth from ``obs_states`` (hedger filtration).

    ``bench_values_by_leg`` stores per-unit option benchmark values and ``oracle_mv_deltas_by_leg``
    stores per-unit oracle minimum-variance deltas. Use ``portfolio_bench_values_usd(legs)`` to
    obtain the signed USD written-liability value stream matching ``european_payoff_usd``.
    """

    regime: str
    split: str
    path_id: int
    times: np.ndarray
    spots: np.ndarray
    latent_vars: np.ndarray
    jump_counts: np.ndarray
    bench_values_by_leg: Dict[str, np.ndarray]
    oracle_mv_deltas_by_leg: Dict[str, np.ndarray]
    obs_states: List[ObservedMarketState]
    withheld_contract_info: Dict[str, Any]

    def portfolio_bench_values_usd(self, legs: Sequence[OptionLeg]) -> np.ndarray:
        """Signed USD written-liability benchmark stream ``sum(-q_l * M_l * V_l(t_k))``."""
        total = np.zeros(len(self.times), dtype=np.float64)
        for leg in legs:
            total += (-float(leg.quantity) * float(leg.multiplier)) * np.asarray(
                self.bench_values_by_leg[leg.leg_id], dtype=np.float64
            )
        return total


def _path_rng(split: str, regime: str, path_id: int) -> np.random.Generator:
    base_seed = DEV_SEED if split.upper() == "DEV" else VAL_SEED
    digest = hashlib.sha256(f"{base_seed}|{split.upper()}|{regime}|{int(path_id)}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def _price_regime_calls(
    regime: str,
    S: float,
    strikes: np.ndarray,
    t_now: float,
    tau: float,
    r: float,
    q: float,
    v_curr: float,
    params: Mapping[str, Any],
) -> np.ndarray:
    if regime == "R1_BSM_MATCHED":
        sig = float(params["sigma"])
        return np.array([bsm_price(S, float(k), tau, r, q, sig, "call") for k in strikes], dtype=np.float64)
    if regime == "R2_TERM_VOL":
        sig = term_vol_effective_sigma(t_now, t_now + tau, params)
        return np.array([bsm_price(S, float(k), tau, r, q, sig, "call") for k in strikes], dtype=np.float64)
    if regime in ("R3_HESTON_SV", "R5_SPARSE_NOISY_OUTAGE"):
        return heston_calls_vectorized_albrecher(
            S, strikes, tau, r, q, max(v_curr, 1e-6),
            float(params["kappa"]), float(params["theta"]), float(params["xi"]), float(params["rho"]),
            n_quad=48,
        )
    if regime == "R4_MERTON_JUMP":
        return np.array([
            merton_jump_price(
                S, float(k), tau, r, q,
                float(params["sigma_d"]), float(params["lam"]), float(params["mu_j"]), float(params["sigma_j"]),
                option_type="call", max_terms=35,
            )
            for k in strikes
        ], dtype=np.float64)
    raise ValueError(f"Unsupported regime: {regime!r}")


def _build_chain_quote_bundle(
    regime: str,
    step_idx: int,
    t_now: float,
    S_k: float,
    r: float,
    q: float,
    v_curr: float,
    params: Mapping[str, Any],
    legs: Sequence[OptionLeg],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Build an OE-80-compatible multi-expiry quote bundle strictly withholding hedged strikes & an interior T."""
    val_d = _BASE_VAL_DATE + datetime.timedelta(days=int(round(t_now * 365.0)))
    val_date_str = val_d.isoformat()

    # Candidate DTEs spanning short to long maturities while avoiding exact leg remaining DTEs
    leg_taus = [max(leg.expiry - t_now, 1.0 / 365.0) for leg in legs]
    leg_dtes = {max(1, int(round(lt * 365.0))) for lt in leg_taus}

    if regime == "R5_SPARSE_NOISY_OUTAGE":
        cand_dtes = [14, 42, 112, 196]
        base_x = np.array([0.84, 0.92, 1.00, 1.08, 1.16], dtype=np.float64)
        rel_half_spread = 0.025
        min_abs_half = 0.05
    else:
        cand_dtes = [14, 35, 63, 126, 189]
        base_x = np.array([0.82, 0.87, 0.92, 0.96, 1.00, 1.04, 1.09, 1.15, 1.22], dtype=np.float64)
        rel_half_spread = 0.008
        min_abs_half = 0.015

    # Shift any DTE that collides with an active leg's remaining DTE so interior maturity is withheld
    obs_dtes: List[int] = []
    for dte in cand_dtes:
        d = int(dte)
        while d in leg_dtes or d in obs_dtes:
            d += 5
        obs_dtes.append(d)
    obs_dtes.sort()

    # Ensure shortest observed maturity <= min(leg_taus) (unless near expiry) & longest >= max(leg_taus)
    min_leg_dte = min(leg_dtes)
    max_leg_dte = max(leg_dtes)
    if min_leg_dte >= 4 and obs_dtes[0] >= min_leg_dte:
        d_short = max(2, min_leg_dte - 2)
        if d_short not in obs_dtes:
            obs_dtes[0] = d_short
            obs_dtes.sort()
    if obs_dtes[-1] <= max_leg_dte:
        obs_dtes[-1] = max_leg_dte + 14

    leg_strikes = [float(leg.strike) for leg in legs]
    expiries: List[Dict[str, Any]] = []
    quotes: List[Dict[str, Any]] = []
    q_idx = 0

    for dte in obs_dtes:
        tau = dte / 365.0
        ed_str = (val_d + datetime.timedelta(days=dte)).isoformat()
        D_val = math.exp(-r * tau)
        F_val = S_k * math.exp((r - q) * tau)
        expiries.append({
            "expiry_date": ed_str,
            "T_years": tau,
            "rate": r,
            "dividend": q,
            "D": D_val,
            "F": F_val,
        })

        # Slightly perturb strikes on R5 for irregular spacing; strictly withhold exact hedged strikes
        x_slice = base_x.copy()
        if regime == "R5_SPARSE_NOISY_OUTAGE":
            jitter = rng.uniform(-0.012, 0.012, size=x_slice.shape[0])
            x_slice = np.sort(np.clip(x_slice + jitter, 0.80, 1.24))

        strikes_raw = x_slice * F_val
        strikes_clean: List[float] = []
        for K_cand in strikes_raw:
            K_val = float(K_cand)
            # Withhold exact hedged contract strike (offset by 0.75% of F if within 0.25%)
            if any(abs(K_val - lk) <= 0.0025 * F_val for lk in leg_strikes):
                K_val = K_val + 0.0075 * F_val
            strikes_clean.append(K_val)
        strikes_arr = np.array(sorted(strikes_clean), dtype=np.float64)

        mids = _price_regime_calls(regime, S_k, strikes_arr, t_now, tau, r, q, v_curr, params)
        DF = D_val * F_val
        for K_val, mid_c in zip(strikes_arr, mids):
            x_val = K_val / F_val
            lb_usd = max(S_k * math.exp(-q * tau) - K_val * D_val, 0.0)
            half_s = max(min_abs_half, rel_half_spread * max(mid_c, 0.05))
            # Bounded zero-mean quote noise strictly inside 35% of half-spread so true mid remains feasible
            noise = float(rng.uniform(-0.35, 0.35) * half_s)
            mid_noisy = max(lb_usd + 1e-6, mid_c + noise)
            bid_c = max(lb_usd, mid_noisy - half_s)
            ask_c = min(DF - 1e-8, max(bid_c + 1e-4, mid_noisy + half_s))
            quotes.append({
                "quote_id": f"q_{step_idx:03d}_{q_idx:03d}",
                "expiry_date": ed_str,
                "option_type": "call",
                "strike": float(K_val),
                "bid": float(bid_c),
                "ask": float(ask_c),
            })
            q_idx += 1

    return {
        "schema_version": "oe80.quotes.v1",
        "surface_id": f"OE90_{regime}_STEP{step_idx:03d}",
        "ticker": "SYN_HEDGED",
        "valuation_date": val_date_str,
        "currency": "USD",
        "spot": float(S_k),
        "day_count": "ACT/365",
        "exercise": "european",
        "dividend_model": "continuous_yield",
        "split_basis_status": "verified",
        "expiries": expiries,
        "quotes": quotes,
    }


def generate_regime_paths(
    regime: str,
    split: str,
    n_paths: int,
    legs: Sequence[OptionLeg],
    *,
    n_steps: int = 63,
    T: float = 0.25,
    substeps: int = 10,
    S0: float = 100.0,
    r: float = 0.04,
    q: float = 0.01,
    eq_risk_prem: float = 0.04,
    include_chain_quotes: bool = True,
    chain_steps_mode: Any = "all",
    regime_params_override: Optional[Mapping[str, Any]] = None,
) -> List[SimulatedPath]:
    """Simulate ``n_paths`` deterministic paths under ``regime`` with strict ``P``/``Q``/``F_t^obs`` separation."""
    if regime not in REGIMES:
        raise ValueError(f"Unsupported regime={regime!r}; expected one of {REGIMES}")
    if split.upper() not in ("DEV", "VAL"):
        raise ValueError(f"split must be 'DEV' or 'VAL', got {split!r}")
    if n_paths <= 0 or n_steps <= 0 or T <= 0.0 or S0 <= 0.0:
        raise ValueError("n_paths, n_steps, T, S0 must be positive")

    params = dict(REGIME_PARAMS[regime])
    if regime_params_override:
        params.update(regime_params_override)

    times = np.linspace(0.0, float(T), int(n_steps) + 1, dtype=np.float64)
    dt_step = float(T) / float(n_steps)
    dt_sub = dt_step / float(max(1, substeps))
    sqrt_dt_sub = math.sqrt(dt_sub)
    mu_phys = float(r - q + eq_risk_prem)

    paths: List[SimulatedPath] = []
    for pid in range(int(n_paths)):
        rng = _path_rng(split, regime, pid)
        spots = np.empty(n_steps + 1, dtype=np.float64)
        latent_vars = np.empty(n_steps + 1, dtype=np.float64)
        jump_counts = np.zeros(n_steps + 1, dtype=np.int64)
        spots[0] = float(S0)

        # 1. Simulate physical path (P) using vectorized random draws per path
        if regime == "R1_BSM_MATCHED":
            sig = float(params["sigma"])
            latent_vars[:] = sig * sig
            z = rng.standard_normal(n_steps)
            log_inc = (mu_phys - 0.5 * sig * sig) * dt_step + sig * math.sqrt(dt_step) * z
            spots[1:] = S0 * np.exp(np.cumsum(log_inc))
        elif regime == "R2_TERM_VOL":
            sig_s = float(params["sigma_short"])
            sig_l = float(params["sigma_long"])
            t_sp = float(params["t_split"])
            z = rng.standard_normal(n_steps)
            s_cur = float(S0)
            latent_vars[0] = (sig_s if 0.0 < t_sp else sig_l) ** 2
            for k in range(n_steps):
                sig_k = term_vol_effective_sigma(float(times[k]), float(times[k + 1]), params)
                s_cur *= math.exp((mu_phys - 0.5 * sig_k * sig_k) * dt_step + sig_k * math.sqrt(dt_step) * float(z[k]))
                spots[k + 1] = s_cur
                latent_vars[k + 1] = (sig_s if times[k + 1] < t_sp else sig_l) ** 2
        elif regime in ("R3_HESTON_SV", "R5_SPARSE_NOISY_OUTAGE"):
            v_cur = float(params["v0"])
            kappa = float(params["kappa"])
            theta = float(params["theta"])
            xi = float(params["xi"])
            rho = float(params["rho"])
            rho_perp = math.sqrt(max(1.0 - rho * rho, 0.0))
            s_cur = float(S0)
            latent_vars[0] = v_cur
            z1 = rng.standard_normal((n_steps, substeps))
            z2 = rng.standard_normal((n_steps, substeps))
            for k in range(n_steps):
                for j in range(substeps):
                    v_pos = max(v_cur, 0.0)
                    sqrt_v = math.sqrt(v_pos)
                    dW_s = sqrt_dt_sub * float(z1[k, j])
                    dW_v = sqrt_dt_sub * (rho * float(z1[k, j]) + rho_perp * float(z2[k, j]))
                    s_cur *= math.exp((mu_phys - 0.5 * v_pos) * dt_sub + sqrt_v * dW_s)
                    v_cur = v_cur + kappa * (theta - v_pos) * dt_sub + xi * sqrt_v * dW_v
                spots[k + 1] = s_cur
                latent_vars[k + 1] = max(v_cur, 1e-8)
        elif regime == "R4_MERTON_JUMP":
            sig_d = float(params["sigma_d"])
            lam_j = float(params["lam"])
            mu_j = float(params["mu_j"])
            sig_j = float(params["sigma_j"])
            kappa_j = math.exp(mu_j + 0.5 * sig_j * sig_j) - 1.0
            latent_vars[:] = sig_d * sig_d
            z = rng.standard_normal(n_steps)
            nj = rng.poisson(lam_j * dt_step, size=n_steps)
            s_cur = float(S0)
            for k in range(n_steps):
                n_k = int(nj[k])
                jump_counts[k + 1] = n_k
                j_log = float(np.sum(rng.normal(mu_j, sig_j, size=n_k))) if n_k > 0 else 0.0
                s_cur *= math.exp(
                    (mu_phys - lam_j * kappa_j - 0.5 * sig_d * sig_d) * dt_step
                    + sig_d * math.sqrt(dt_step) * float(z[k])
                    + j_log
                )
                spots[k + 1] = s_cur

        # 2. Compute true Q benchmark values & oracle MV deltas per leg, plus strictly causal obs_states
        bench_by_leg: Dict[str, np.ndarray] = {leg.leg_id: np.empty(n_steps + 1, dtype=np.float64) for leg in legs}
        oracle_by_leg: Dict[str, np.ndarray] = {leg.leg_id: np.empty(n_steps + 1, dtype=np.float64) for leg in legs}
        obs_states: List[ObservedMarketState] = []

        outage_prob = float(params.get("outage_prob", 0.0))
        outage_flags = (rng.random(n_steps) < outage_prob) if outage_prob > 0.0 else np.zeros(n_steps, dtype=bool)
        if n_steps > 0:
            outage_flags[0] = False  # Initial step t_0 always publishes quotes so initial entry is clean

        for k in range(n_steps + 1):
            t_k = float(times[k])
            S_k = float(spots[k])
            v_k = float(latent_vars[k])

            # Per-leg benchmark mid price & oracle MV delta (written-liability signed in bench_by_leg?
            # Store unit option price in bench_by_leg, and unit MV delta in oracle_by_leg!)
            for leg in legs:
                tau_l = max(leg.expiry - t_k, 0.0)
                if tau_l <= 1e-14:
                    p_u = max(S_k - leg.strike, 0.0) if leg.option_type == "call" else max(leg.strike - S_k, 0.0)
                    d_mv = (1.0 if S_k > leg.strike else 0.0) if leg.option_type == "call" else (-1.0 if S_k < leg.strike else 0.0)
                elif regime == "R1_BSM_MATCHED":
                    bg = bsm_greeks(S_k, leg.strike, tau_l, r, q, float(params["sigma"]), leg.option_type)
                    p_u, d_mv = bg["price"], bg["delta"]
                elif regime == "R2_TERM_VOL":
                    sig_eff = term_vol_effective_sigma(t_k, leg.expiry, params)
                    bg = bsm_greeks(S_k, leg.strike, tau_l, r, q, sig_eff, leg.option_type)
                    p_u, d_mv = bg["price"], bg["delta"]
                elif regime in ("R3_HESTON_SV", "R5_SPARSE_NOISY_OUTAGE"):
                    hm = heston_option_and_mv_delta(
                        S_k, leg.strike, tau_l, r, q, max(v_k, 1e-6),
                        float(params["kappa"]), float(params["theta"]), float(params["xi"]), float(params["rho"]),
                        option_type=leg.option_type, n_quad=64,
                    )
                    p_u, d_mv = hm["price"], hm["mv_delta"]
                else:
                    # R4_MERTON_JUMP: exact Merton price and 21-point Gauss-Hermite minimum-variance delta
                    p_u = merton_jump_price(
                        S_k, leg.strike, tau_l, r, q,
                        float(params["sigma_d"]), float(params["lam"]), float(params["mu_j"]), float(params["sigma_j"]),
                        option_type=leg.option_type, max_terms=35,
                    )
                    d_mv = merton_mv_delta(
                        S_k, leg.strike, tau_l, r, q,
                        float(params["sigma_d"]), float(params["lam"]), float(params["mu_j"]), float(params["sigma_j"]),
                        option_type=leg.option_type, max_terms=35,
                    )
                bench_by_leg[leg.leg_id][k] = float(p_u)
                oracle_by_leg[leg.leg_id][k] = float(d_mv)

            # Build strictly causal ObservedMarketState for active steps k = 0..n_steps-1
            if k < n_steps:
                is_out = bool(outage_flags[k])
                tau_rem = tuple(max(leg.expiry - t_k, 0.0) for leg in legs)
                # Observed ATM IV at primary leg's remaining maturity (with small quote noise)
                tau_ref = max(tau_rem[0], 1.0 / 365.0)
                F_ref = S_k * math.exp((r - q) * tau_ref)
                atm_call = float(_price_regime_calls(regime, S_k, np.array([F_ref]), t_k, tau_ref, r, q, v_k, params)[0])
                atm_iv = invert_bsm_iv(S_k, F_ref, tau_ref, r, q, atm_call, "call")
                if atm_iv is None:
                    atm_iv = math.sqrt(max(v_k, 1e-6))
                # Tiny observation noise on published ATM IV (0 on R1 so BSM matched control stays exact)
                if regime != "R1_BSM_MATCHED":
                    atm_iv = max(0.01, float(atm_iv + rng.normal(0.0, 0.0005 if regime != "R5_SPARSE_NOISY_OUTAGE" else 0.0025)))

                want_chain = False
                if include_chain_quotes and not is_out:
                    if chain_steps_mode == "all":
                        want_chain = True
                    elif isinstance(chain_steps_mode, int) and chain_steps_mode > 0:
                        want_chain = (k % chain_steps_mode == 0)
                    elif isinstance(chain_steps_mode, str) and chain_steps_mode.startswith("every_"):
                        step_n = max(1, int(chain_steps_mode.split("_", 1)[1]))
                        want_chain = (k % step_n == 0)

                bundle = (
                    _build_chain_quote_bundle(regime, k, t_k, S_k, r, q, v_k, params, legs, rng)
                    if want_chain
                    else None
                )
                obs_states.append(ObservedMarketState(
                    step_idx=k,
                    t=t_k,
                    tau_remaining_list=tau_rem,
                    spot=S_k,
                    rate=float(r),
                    dividend=float(q),
                    observed_atm_iv=float(atm_iv),
                    chain_quotes_bundle_or_None=bundle,
                    is_outage=is_out,
                    prev_spots=tuple(float(x) for x in spots[: k + 1]),
                    prev_times=tuple(float(x) for x in times[: k + 1]),
                ))

        paths.append(SimulatedPath(
            regime=regime,
            split=split.upper(),
            path_id=pid,
            times=times,
            spots=spots,
            latent_vars=latent_vars,
            jump_counts=jump_counts,
            bench_values_by_leg=bench_by_leg,
            oracle_mv_deltas_by_leg=oracle_by_leg,
            obs_states=obs_states,
            withheld_contract_info={
                "withheld_strikes": [float(leg.strike) for leg in legs],
                "withheld_expiries": [float(leg.expiry) for leg in legs],
                "include_chain_quotes": bool(include_chain_quotes),
            },
        ))

    return paths
