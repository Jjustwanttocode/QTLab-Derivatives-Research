"""OE-80 Independent 6-Family Synthetic Quote-Bundle Fixtures & Specialized Stress Bundles.

Provides strictly disjoint frozen ``DEV`` (``DEV_SEED = 20260801``) and ``VAL``
(``VAL_SEED = 20260901``) benchmark splits across six independent families:
  * ``F1_FLAT_BSM``: constant vol 0.22, varied carry, tight spreads, 8 expiries.
  * ``F2_COHERENT_SKEW_SSVI``: exact Gatheral-Jacquier (2014) Eq. (4.1) modified power-law
    SSVI (gamma=0.5, eta*(1+|rho|) <= 2), 8 expiries, paired calls & puts.
  * ``F3_TERM_STRUCTURE_REGIME``: monotone piecewise-increasing total variance (high short vol
    to lower long vol), shifted forwards, near-expiry (7d), low-vega wings, 8 expiries.
  * ``F4_MERTON_JUMP_DIFFUSION``: independent Merton (1976) jump-diffusion European calls/puts
    (strictly outside both CNCS piecewise-linear and SSVI parametric families), 8 expiries.
  * ``F5_SPARSE_IRREGULAR_WIDE_SPREAD``: irregular per-expiry strikes, missing middle maturity,
    wide bid-ask spreads yielding non-unique feasible fits, shifted forwards, near-expiry,
    low-vega wings, 6 expiries.
  * ``F6_DELIBERATE_INCONSISTENCY``: 10 deliberate failure sub-cases covering single-quote,
    domain, parity, thin-expiry, butterfly, and calendar inconsistencies.

Plus specialized builders:
  * ``generate_tiny_exact_bundle`` (2 expiries x 3 strikes = 6 variables, exact vertex LP).
  * ``generate_nonunique_wide_bundle`` (wide spreads with materially distinct feasible marks).
  * ``generate_scaling_bundle`` (default 14 expiries x 35 strikes = 490 variables).

Zero ``scipy``/``cvxpy``; pure Python stdlib + NumPy + ``oe80_validator`` only.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .oe80_validator import (
    bsm_norm_call,
    bsm_norm_call_from_total_var,
    merton_jump_norm_call,
)

DEV_SEED: int = 20260801
VAL_SEED: int = 20260901

FAMILIES: Tuple[str, ...] = (
    "F1_FLAT_BSM",
    "F2_COHERENT_SKEW_SSVI",
    "F3_TERM_STRUCTURE_REGIME",
    "F4_MERTON_JUMP_DIFFUSION",
    "F5_SPARSE_IRREGULAR_WIDE_SPREAD",
    "F6_DELIBERATE_INCONSISTENCY",
)

F6_SUBCASES: Tuple[str, ...] = (
    "crossed_quotes",
    "parity_conflict",
    "negative_butterfly",
    "calendar_inversion",
    "american_exercise",
    "discrete_cash_dividend",
    "unknown_split_basis",
    "mixed_ticker",
    "mixed_dates",
    "thin_expiry",
)


# ---------------------------------------------------------------------------
# Deterministic seed & math helpers
# ---------------------------------------------------------------------------

def _derive_seed(base_seed: int, *tags: str) -> int:
    """Derive a deterministic 32-bit seed from ``base_seed`` and string tags."""
    payload = f"{int(base_seed)}|" + "|".join(str(t) for t in tags)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _resolve_split_and_seed(family: str, split: str, seed: Optional[int], subcase: Optional[str]) -> Tuple[str, int]:
    split_norm = str(split).upper()
    if split_norm not in ("DEV", "VAL"):
        raise ValueError(f"split must be 'DEV' or 'VAL', got {split!r}")
    base = int(seed) if seed is not None else (DEV_SEED if split_norm == "DEV" else VAL_SEED)
    derived = _derive_seed(base, family, split_norm, str(subcase or ""))
    return split_norm, derived


def _ssvi_total_var(k: float, theta: float, rho: float, eta: float, gamma: float = 0.5) -> float:
    """Gatheral & Jacquier (2014) Eq. (4.1) modified power-law SSVI total variance ``w(k, theta)``.

    phi(theta) = eta / (theta^gamma * (1 + theta)^(1 - gamma))
    w(k, theta) = 0.5 * theta * (1 + rho * phi * k + sqrt((phi * k + rho)^2 + (1 - rho^2)))

    When gamma = 0.5 and eta * (1 + |rho|) <= 2 with theta(T) strictly increasing in T,
    Theorem 4.1 (calendar) and Theorem 4.2 (butterfly) hold analytically for all k in R.
    """
    th = float(theta)
    if th <= 0.0:
        raise ValueError("theta must be strictly positive")
    phi = float(eta) / ((th ** float(gamma)) * ((1.0 + th) ** (1.0 - float(gamma))))
    z = phi * float(k)
    return 0.5 * th * (1.0 + float(rho) * z + math.sqrt((z + float(rho)) ** 2 + (1.0 - float(rho) ** 2)))


def _piecewise_integrated_var(T: float, knots: Sequence[Tuple[float, float]]) -> float:
    """Integrate piecewise-constant forward variance ``sigma_fwd(t)^2`` from ``0`` to ``T``.

    ``knots`` is a sequence of ``(t_end, sigma_fwd)`` sorted ascending by ``t_end``;
    the final segment extends to ``+inf``. Guaranteed strictly increasing in ``T > 0``.
    """
    t_rem = float(T)
    t_prev = 0.0
    total_w = 0.0
    for t_end, sig in knots:
        if t_rem <= 0.0:
            break
        seg = min(t_rem, max(0.0, float(t_end) - t_prev))
        total_w += seg * (float(sig) ** 2)
        t_rem -= seg
        t_prev = float(t_end)
    if t_rem > 0.0:
        last_sig = float(knots[-1][1])
        total_w += t_rem * (last_sig ** 2)
    return total_w


def _make_expiry_record(
    val_date: dt.date,
    dte_days: int,
    spot: float,
    rate: float,
    dividend: float,
) -> Dict[str, Any]:
    exp_date = val_date + dt.timedelta(days=int(dte_days))
    T_years = int(dte_days) / 365.0
    D = math.exp(-float(rate) * T_years)
    F = float(spot) * math.exp((float(rate) - float(dividend)) * T_years)
    return {
        "expiry_date": exp_date.isoformat(),
        "T_years": T_years,
        "rate": float(rate),
        "dividend": float(dividend),
        "D": D,
        "F": F,
    }


def _make_quote_pair_or_single(
    rng: np.random.Generator,
    quote_id_prefix: str,
    exp_rec: Dict[str, Any],
    x: float,
    c_true: float,
    half_spread_norm: float,
    include_call: bool = True,
    include_put: bool = True,
    max_mid_shift_frac: float = 0.35,
) -> List[Dict[str, Any]]:
    """Construct call and/or put dollar quotes enclosing exact truth ``c_true``.

    Guarantees:
      * ``0 <= bid <= ask`` in dollars for both call and put,
      * ``c_bid <= c_true <= c_ask`` in normalized call coordinates (so the true
        arbitrage-free surface is strictly feasible!),
      * paired calls & puts have overlapping normalized intervals around ``c_true``.
    """
    D = float(exp_rec["D"])
    F = float(exp_rec["F"])
    df = D * F
    strike = round(float(x) * F, 6)
    x_exact = strike / F  # match strike / F exactly
    # Re-evaluate shift relative to true call at x_exact? Caller passes c_true at x_exact!
    intrinsic = max(0.0, 1.0 - x_exact)
    p_true_norm = max(0.0, c_true - 1.0 + x_exact)

    quotes: List[Dict[str, Any]] = []
    if include_call:
        # Random mid perturbation strictly inside [-max_mid_shift_frac, +max_mid_shift_frac] * half_spread
        shift = float(rng.uniform(-max_mid_shift_frac, max_mid_shift_frac)) * half_spread_norm
        c_mid = c_true + shift
        c_bid = max(0.0, min(c_true, c_mid - half_spread_norm))
        c_ask = min(1.0, max(c_true, c_mid + half_spread_norm))
        # Ensure strict non-zero spread where possible without violating [0, 1]
        if c_ask < max(intrinsic, c_true):
            c_ask = min(1.0, max(intrinsic, c_true) + 1e-8)
        if c_bid > c_ask:
            c_bid = c_ask
        quotes.append({
            "quote_id": f"{quote_id_prefix}_C",
            "expiry_date": exp_rec["expiry_date"],
            "option_type": "call",
            "exercise": "european",
            "strike": strike,
            "bid": float(c_bid * df),
            "ask": float(c_ask * df),
        })

    if include_put:
        # Independent random mid perturbation on put, still strictly enclosing p_true_norm
        shift_p = float(rng.uniform(-max_mid_shift_frac, max_mid_shift_frac)) * half_spread_norm
        p_mid = p_true_norm + shift_p
        p_bid = max(0.0, min(p_true_norm, p_mid - half_spread_norm))
        p_ask = min(x_exact, max(p_true_norm, p_mid + half_spread_norm))
        if p_bid > p_ask:
            p_bid = p_ask
        quotes.append({
            "quote_id": f"{quote_id_prefix}_P",
            "expiry_date": exp_rec["expiry_date"],
            "option_type": "put",
            "exercise": "european",
            "strike": strike,
            "bid": float(p_bid * df),
            "ask": float(p_ask * df),
        })
    return quotes


def _build_truth_grid_eval(
    expiries: Sequence[Dict[str, Any]],
    x_grid: Sequence[float],
    c_eval: Callable[[float, float], float],
) -> Dict[str, Any]:
    T_grid = [float(e["T_years"]) for e in expiries]
    x_list = [float(x) for x in x_grid]
    c_grid = [[float(c_eval(xv, tv)) for xv in x_list] for tv in T_grid]
    return {"T_grid": T_grid, "x_grid": x_list, "c_grid": c_grid}


def _assemble_family_bundle(
    *,
    family: str,
    split: str,
    seed: int,
    surface_id: str,
    ticker: str,
    val_date: dt.date,
    spot: float,
    all_dtes: Sequence[int],
    holdout_expiry_idx: int,
    carry_fn: Callable[[float], Tuple[float, float]],
    c_eval: Callable[[float, float], float],
    iv_eval: Optional[Callable[[float, float], float]],
    per_expiry_x_fn: Callable[[int, Dict[str, Any]], Tuple[List[float], List[float]]],
    half_spread_fn: Callable[[float, float, float], float],
    pair_mode_fn: Callable[[int, int], Tuple[bool, bool]],
    model_type: str,
    params: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Build canonical bundle, truth_meta, and holdout_queries (held-out strikes + leave-one-expiry-out)."""
    rng = np.random.default_rng(seed)

    all_expiries: List[Dict[str, Any]] = []
    for dte in all_dtes:
        T_y = int(dte) / 365.0
        r_val, q_val = carry_fn(T_y)
        all_expiries.append(_make_expiry_record(val_date, int(dte), spot, r_val, q_val))

    if not (0 < holdout_expiry_idx < len(all_expiries) - 1):
        raise ValueError("holdout_expiry_idx must be strictly interior")

    holdout_exp = all_expiries[holdout_expiry_idx]
    observed_expiries = [e for idx, e in enumerate(all_expiries) if idx != holdout_expiry_idx]

    quotes: List[Dict[str, Any]] = []
    holdout_queries: List[Dict[str, Any]] = []
    all_x_observed: List[float] = []

    q_counter = 0
    h_counter = 0
    for m_idx, exp_rec in enumerate(observed_expiries):
        T_y = float(exp_rec["T_years"])
        D_val = float(exp_rec["D"])
        F_val = float(exp_rec["F"])
        obs_xs, hold_xs = per_expiry_x_fn(m_idx, exp_rec)

        for j_idx, x_target in enumerate(obs_xs):
            strike = round(float(x_target) * F_val, 6)
            x_exact = strike / F_val
            all_x_observed.append(x_exact)
            c_true = float(c_eval(x_exact, T_y))
            hs = float(half_spread_fn(x_exact, T_y, c_true))
            inc_c, inc_p = pair_mode_fn(m_idx, j_idx)
            q_counter += 1
            quotes.extend(
                _make_quote_pair_or_single(
                    rng,
                    f"{surface_id}_Q{q_counter:04d}",
                    exp_rec,
                    x_exact,
                    c_true,
                    hs,
                    include_call=inc_c,
                    include_put=inc_p,
                )
            )

        for x_h in hold_xs:
            strike_h = round(float(x_h) * F_val, 6)
            x_h_exact = strike_h / F_val
            c_true_h = float(c_eval(x_h_exact, T_y))
            h_counter += 1
            holdout_queries.append({
                "query_id": f"{surface_id}_HS{h_counter:04d}",
                "holdout_type": "held_out_strike",
                "expiry_date": exp_rec["expiry_date"],
                "T_years": T_y,
                "rate": exp_rec["rate"],
                "dividend": exp_rec["dividend"],
                "D": D_val,
                "F": F_val,
                "strike": strike_h,
                "x": x_h_exact,
                "option_type": "call",
                "c_true": c_true_h,
                "price_true_usd": c_true_h * D_val * F_val,
                "iv_true": float(iv_eval(x_h_exact, T_y)) if iv_eval is not None else None,
            })

    # Leave-one-expiry-out interior holdout queries inside common strike span
    x_min_common = max(0.80, min(all_x_observed) + 0.03)
    x_max_common = min(1.25, max(all_x_observed) - 0.03)
    loeo_xs = np.linspace(x_min_common, x_max_common, 7).tolist()
    T_ho = float(holdout_exp["T_years"])
    D_ho = float(holdout_exp["D"])
    F_ho = float(holdout_exp["F"])
    for x_ho in loeo_xs:
        strike_ho = round(float(x_ho) * F_ho, 6)
        x_ho_exact = strike_ho / F_ho
        c_true_ho = float(c_eval(x_ho_exact, T_ho))
        h_counter += 1
        holdout_queries.append({
            "query_id": f"{surface_id}_HE{h_counter:04d}",
            "holdout_type": "leave_one_expiry_out",
            "expiry_date": holdout_exp["expiry_date"],
            "T_years": T_ho,
            "rate": holdout_exp["rate"],
            "dividend": holdout_exp["dividend"],
            "D": D_ho,
            "F": F_ho,
            "strike": strike_ho,
            "x": x_ho_exact,
            "option_type": "call",
            "c_true": c_true_ho,
            "price_true_usd": c_true_ho * D_ho * F_ho,
            "iv_true": float(iv_eval(x_ho_exact, T_ho)) if iv_eval is not None else None,
        })

    # Build dense truth grid across ALL expiries (observed + holdout) for zero-arbitrage audit
    truth_x_grid = sorted({round(v, 6) for v in all_x_observed})
    truth_grid = _build_truth_grid_eval(all_expiries, truth_x_grid, c_eval)

    bundle = {
        "surface_id": surface_id,
        "ticker": ticker,
        "valuation_date": val_date.isoformat(),
        "currency": "USD",
        "spot": float(spot),
        "day_count": "ACT/365",
        "exercise": "european",
        "dividend_model": "continuous_yield",
        "split_basis_status": "verified",
        "expiries": observed_expiries,
        "quotes": quotes,
    }
    truth_meta = {
        "family": family,
        "split": split,
        "seed": int(seed),
        "model_type": model_type,
        "params": params,
        "valuation_date": val_date.isoformat(),
        "spot": float(spot),
        "n_observed_expiries": len(observed_expiries),
        "held_out_expiry_date": holdout_exp["expiry_date"],
        "held_out_expiry_T": T_ho,
        "expected_validator_ok": True,
        "expected_surface_feasible": True,
        "expected_rejection_reason": None,
        "expected_conflict_type": None,
        "truth_grid": truth_grid,
    }
    return bundle, truth_meta, holdout_queries


# ---------------------------------------------------------------------------
# Individual Family Generators (F1 .. F6)
# ---------------------------------------------------------------------------

def _gen_f1_flat_bsm(split: str, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    sigma = 0.22
    if split == "DEV":
        val_date = dt.date(2025, 3, 14)
        spot = 100.0
        ticker = "SYN1D"
        # 9 total -> 8 observed + 1 interior holdout (idx 4: 150d)
        all_dtes = [21, 42, 70, 105, 150, 210, 280, 365, 540]
        carry_fn = lambda T: (0.042 + 0.008 * math.exp(-T), 0.012 + 0.006 * T)
        x_base = [0.76, 0.82, 0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.14, 1.22, 1.30]
        hold_idx_set = {3, 7}
    else:
        val_date = dt.date(2025, 9, 19)
        spot = 215.0
        ticker = "SYN1V"
        all_dtes = [28, 56, 84, 126, 168, 224, 308, 420, 560]
        carry_fn = lambda T: (0.036 + 0.010 * T / (1.0 + T), 0.022 - 0.005 * math.exp(-T))
        x_base = [0.75, 0.81, 0.87, 0.93, 0.97, 1.00, 1.03, 1.09, 1.15, 1.23, 1.32]
        hold_idx_set = {2, 8}

    def per_exp_x(_m: int, _e: Dict[str, Any]) -> Tuple[List[float], List[float]]:
        obs = [x for i, x in enumerate(x_base) if i not in hold_idx_set]
        ho = [x for i, x in enumerate(x_base) if i in hold_idx_set]
        return obs, ho

    return _assemble_family_bundle(
        family="F1_FLAT_BSM",
        split=split,
        seed=seed,
        surface_id=f"OE80_F1_{split}",
        ticker=ticker,
        val_date=val_date,
        spot=spot,
        all_dtes=all_dtes,
        holdout_expiry_idx=4,
        carry_fn=carry_fn,
        c_eval=lambda x, T: bsm_norm_call(x, T, sigma),
        iv_eval=lambda _x, _T: sigma,
        per_expiry_x_fn=per_exp_x,
        half_spread_fn=lambda _x, T, _c: max(0.0004, 0.0012 * math.sqrt(T)),
        pair_mode_fn=lambda _m, _j: (True, True),
        model_type="flat_bsm",
        params={"sigma": sigma},
    )


def _gen_f2_coherent_skew_ssvi(split: str, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    if split == "DEV":
        val_date = dt.date(2025, 3, 14)
        spot = 150.0
        ticker = "SYN2D"
        all_dtes = [21, 45, 75, 110, 155, 210, 290, 380, 540]
        rho, eta, gamma = -0.55, 1.10, 0.5  # eta*(1+|rho|) = 1.705 <= 2.0
        theta_rate = 0.0484  # ATM vol ~ 0.22
        theta_fn = lambda T: theta_rate * T * (1.0 + 0.12 * math.exp(-1.5 * T))
        carry_fn = lambda T: (0.045, 0.015 + 0.003 * T)
        x_base = [0.74, 0.80, 0.86, 0.91, 0.96, 1.00, 1.04, 1.09, 1.15, 1.22, 1.30]
        hold_idx_set = {3, 7}
    else:
        val_date = dt.date(2025, 9, 19)
        spot = 280.0
        ticker = "SYN2V"
        all_dtes = [25, 50, 85, 125, 175, 235, 320, 420, 580]
        rho, eta, gamma = -0.45, 1.25, 0.5  # eta*(1+|rho|) = 1.8125 <= 2.0
        theta_rate = 0.0576  # ATM vol ~ 0.24
        theta_fn = lambda T: theta_rate * T * (1.0 + 0.10 * math.exp(-1.2 * T))
        carry_fn = lambda T: (0.038, 0.018 + 0.002 * T)
        x_base = [0.72, 0.79, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.16, 1.24, 1.33]
        hold_idx_set = {2, 8}

    # Verify theta_fn is strictly increasing on all_dtes
    def c_eval(x: float, T: float) -> float:
        w = _ssvi_total_var(math.log(x), theta_fn(T), rho=rho, eta=eta, gamma=gamma)
        return bsm_norm_call_from_total_var(x, w)

    def iv_eval(x: float, T: float) -> float:
        w = _ssvi_total_var(math.log(x), theta_fn(T), rho=rho, eta=eta, gamma=gamma)
        return math.sqrt(w / T)

    def per_exp_x(_m: int, _e: Dict[str, Any]) -> Tuple[List[float], List[float]]:
        obs = [x for i, x in enumerate(x_base) if i not in hold_idx_set]
        ho = [x for i, x in enumerate(x_base) if i in hold_idx_set]
        return obs, ho

    return _assemble_family_bundle(
        family="F2_COHERENT_SKEW_SSVI",
        split=split,
        seed=seed,
        surface_id=f"OE80_F2_{split}",
        ticker=ticker,
        val_date=val_date,
        spot=spot,
        all_dtes=all_dtes,
        holdout_expiry_idx=4,
        carry_fn=carry_fn,
        c_eval=c_eval,
        iv_eval=iv_eval,
        per_expiry_x_fn=per_exp_x,
        half_spread_fn=lambda x, T, _c: max(0.0008, (0.0018 + 0.0015 * abs(x - 1.0)) * math.sqrt(T)),
        pair_mode_fn=lambda _m, _j: (True, True),
        model_type="ssvi_modified_power_law",
        params={
            "rho": rho,
            "eta": eta,
            "gamma": gamma,
            "eta_one_plus_abs_rho": eta * (1.0 + abs(rho)),
            "theta_rate": theta_rate,
        },
    )


def _gen_f3_term_structure_regime(split: str, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    # High short vol -> lower long vol via piecewise-constant forward vol (strictly increasing total variance!)
    # Includes near-expiry (7d), shifted forwards (r != q), and low-vega wings!
    if split == "DEV":
        val_date = dt.date(2025, 3, 14)
        spot = 120.0
        ticker = "SYN3D"
        all_dtes = [7, 21, 45, 84, 130, 195, 285, 390, 540]  # 7d near-expiry!
        fwd_knots = [(30.0 / 365.0, 0.44), (90.0 / 365.0, 0.30), (210.0 / 365.0, 0.22), (10.0, 0.17)]
        rho, eta, gamma = -0.40, 0.95, 0.5  # 0.95*1.40 = 1.33 <= 2.0
        # Shifted forward: q > r so forward decays with T
        carry_fn = lambda T: (0.015, 0.075)
        x_base = [0.65, 0.74, 0.84, 0.91, 0.96, 1.00, 1.04, 1.10, 1.18, 1.30, 1.45]
        hold_idx_set = {3, 7}
    else:
        val_date = dt.date(2025, 9, 19)
        spot = 310.0
        ticker = "SYN3V"
        all_dtes = [7, 28, 56, 98, 147, 210, 300, 420, 570]  # 7d near-expiry!
        fwd_knots = [(28.0 / 365.0, 0.48), (98.0 / 365.0, 0.32), (220.0 / 365.0, 0.23), (10.0, 0.18)]
        rho, eta, gamma = -0.35, 1.05, 0.5  # 1.05*1.35 = 1.4175 <= 2.0
        # Shifted forward: r >> q so forward grows rapidly with T
        carry_fn = lambda T: (0.095, 0.005)
        x_base = [0.64, 0.73, 0.83, 0.90, 0.95, 1.00, 1.05, 1.11, 1.20, 1.32, 1.48]
        hold_idx_set = {2, 8}

    def c_eval(x: float, T: float) -> float:
        theta_T = _piecewise_integrated_var(T, fwd_knots)
        w = _ssvi_total_var(math.log(x), theta_T, rho=rho, eta=eta, gamma=gamma)
        return bsm_norm_call_from_total_var(x, w)

    def iv_eval(x: float, T: float) -> float:
        theta_T = _piecewise_integrated_var(T, fwd_knots)
        w = _ssvi_total_var(math.log(x), theta_T, rho=rho, eta=eta, gamma=gamma)
        return math.sqrt(w / T)

    def per_exp_x(_m: int, _e: Dict[str, Any]) -> Tuple[List[float], List[float]]:
        obs = [x for i, x in enumerate(x_base) if i not in hold_idx_set]
        ho = [x for i, x in enumerate(x_base) if i in hold_idx_set]
        return obs, ho

    return _assemble_family_bundle(
        family="F3_TERM_STRUCTURE_REGIME",
        split=split,
        seed=seed,
        surface_id=f"OE80_F3_{split}",
        ticker=ticker,
        val_date=val_date,
        spot=spot,
        all_dtes=all_dtes,
        holdout_expiry_idx=4,
        carry_fn=carry_fn,
        c_eval=c_eval,
        iv_eval=iv_eval,
        per_expiry_x_fn=per_exp_x,
        half_spread_fn=lambda x, T, _c: max(0.0006, (0.0020 + 0.0020 * abs(x - 1.0)) * math.sqrt(T)),
        pair_mode_fn=lambda _m, _j: (True, True),
        model_type="piecewise_forward_var_ssvi",
        params={
            "fwd_knots": [list(k) for k in fwd_knots],
            "rho": rho,
            "eta": eta,
            "gamma": gamma,
            "near_expiry_days": 7,
        },
    )


def _gen_f4_merton_jump_diffusion(split: str, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    # Strictly outside both CNCS piecewise-linear and SSVI parametric families!
    if split == "DEV":
        val_date = dt.date(2025, 3, 14)
        spot = 180.0
        ticker = "SYN4D"
        all_dtes = [14, 35, 63, 105, 154, 217, 294, 385, 540]
        sigma, lam, mu_j, sigma_j = 0.16, 1.20, -0.12, 0.18
        carry_fn = lambda T: (0.044, 0.016)
        x_base = [0.72, 0.78, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.16, 1.24, 1.34]
        hold_idx_set = {3, 7}
    else:
        val_date = dt.date(2025, 9, 19)
        spot = 245.0
        ticker = "SYN4V"
        all_dtes = [18, 42, 77, 119, 168, 231, 315, 420, 560]
        sigma, lam, mu_j, sigma_j = 0.18, 0.95, -0.15, 0.15
        carry_fn = lambda T: (0.039, 0.021)
        x_base = [0.70, 0.77, 0.84, 0.91, 0.96, 1.00, 1.04, 1.11, 1.18, 1.26, 1.35]
        hold_idx_set = {2, 8}

    def c_eval(x: float, T: float) -> float:
        return merton_jump_norm_call(x, T, sigma=sigma, lam=lam, mu_j=mu_j, sigma_j=sigma_j, n_terms=60)

    def per_exp_x(_m: int, _e: Dict[str, Any]) -> Tuple[List[float], List[float]]:
        obs = [x for i, x in enumerate(x_base) if i not in hold_idx_set]
        ho = [x for i, x in enumerate(x_base) if i in hold_idx_set]
        return obs, ho

    return _assemble_family_bundle(
        family="F4_MERTON_JUMP_DIFFUSION",
        split=split,
        seed=seed,
        surface_id=f"OE80_F4_{split}",
        ticker=ticker,
        val_date=val_date,
        spot=spot,
        all_dtes=all_dtes,
        holdout_expiry_idx=4,
        carry_fn=carry_fn,
        c_eval=c_eval,
        iv_eval=None,
        per_expiry_x_fn=per_exp_x,
        half_spread_fn=lambda x, T, _c: max(0.0009, (0.0022 + 0.0020 * abs(x - 1.0)) * math.sqrt(T)),
        pair_mode_fn=lambda _m, _j: (True, True),
        model_type="merton_jump_diffusion",
        params={"sigma": sigma, "lam": lam, "mu_j": mu_j, "sigma_j": sigma_j, "n_terms": 60},
    )


def _gen_f5_sparse_irregular_wide_spread(split: str, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    # Irregular per-expiry strikes, missing middle maturity (large gap!), wide bid-ask spreads
    # producing non-unique feasible fits, shifted forwards (r != q), near-expiry (7d), low-vega wings, 6 observed expiries!
    if split == "DEV":
        val_date = dt.date(2025, 3, 14)
        spot = 95.0
        ticker = "SYN5D"
        # 7 total -> 6 observed + 1 held-out interior expiry sitting inside the missing middle maturity gap (150d)!
        all_dtes = [7, 28, 63, 150, 252, 365, 510]
        sigma, lam, mu_j, sigma_j = 0.19, 0.70, -0.10, 0.14
        carry_fn = lambda T: (0.070, 0.015)
        irregular_sets = [
            ([0.75, 0.88, 0.96, 1.00, 1.07, 1.20, 1.38], [0.92, 1.12]),
            ([0.68, 0.82, 0.93, 1.01, 1.11, 1.26, 1.42], [0.87, 1.17]),
            ([0.72, 0.85, 0.95, 1.02, 1.14, 1.32], [0.90, 1.21]),
            ([0.66, 0.79, 0.91, 1.00, 1.09, 1.23, 1.45], [0.85, 1.15]),
            ([0.70, 0.84, 0.94, 1.03, 1.16, 1.35], [0.89, 1.24]),
            ([0.65, 0.81, 0.92, 1.00, 1.12, 1.28, 1.48], [0.86, 1.18]),
        ]
    else:
        val_date = dt.date(2025, 9, 19)
        spot = 175.0
        ticker = "SYN5V"
        all_dtes = [7, 35, 70, 165, 273, 395, 540]
        sigma, lam, mu_j, sigma_j = 0.21, 0.60, -0.12, 0.15
        carry_fn = lambda T: (0.012, 0.068)
        irregular_sets = [
            ([0.73, 0.86, 0.95, 1.00, 1.08, 1.22, 1.40], [0.91, 1.14]),
            ([0.67, 0.80, 0.92, 1.02, 1.13, 1.29, 1.44], [0.86, 1.19]),
            ([0.71, 0.84, 0.96, 1.04, 1.17, 1.34], [0.90, 1.23]),
            ([0.65, 0.78, 0.90, 1.00, 1.10, 1.25, 1.46], [0.84, 1.16]),
            ([0.69, 0.83, 0.93, 1.01, 1.15, 1.33], [0.88, 1.22]),
            ([0.64, 0.79, 0.91, 1.00, 1.11, 1.27, 1.50], [0.85, 1.18]),
        ]

    def c_eval(x: float, T: float) -> float:
        return merton_jump_norm_call(x, T, sigma=sigma, lam=lam, mu_j=mu_j, sigma_j=sigma_j, n_terms=60)

    def per_exp_x(m_idx: int, _e: Dict[str, Any]) -> Tuple[List[float], List[float]]:
        return irregular_sets[m_idx]

    # Alternate call-only / put-only / paired to create sparse asymmetric quote structure
    def pair_mode(m_idx: int, j_idx: int) -> Tuple[bool, bool]:
        if (m_idx + j_idx) % 3 == 0:
            return (True, True)
        if j_idx % 2 == 0:
            return (True, False)
        return (False, True)

    return _assemble_family_bundle(
        family="F5_SPARSE_IRREGULAR_WIDE_SPREAD",
        split=split,
        seed=seed,
        surface_id=f"OE80_F5_{split}",
        ticker=ticker,
        val_date=val_date,
        spot=spot,
        all_dtes=all_dtes,
        holdout_expiry_idx=3,  # missing middle maturity!
        carry_fn=carry_fn,
        c_eval=c_eval,
        iv_eval=None,
        per_expiry_x_fn=per_exp_x,
        # Wide bid-ask spreads producing materially non-unique feasible fits!
        half_spread_fn=lambda x, T, _c: max(0.008, (0.022 + 0.018 * abs(x - 1.0)) * math.sqrt(max(T, 0.15))),
        pair_mode_fn=pair_mode,
        model_type="merton_sparse_wide",
        params={
            "sigma": sigma,
            "lam": lam,
            "mu_j": mu_j,
            "sigma_j": sigma_j,
            "near_expiry_days": 7,
            "missing_middle_dte": all_dtes[3],
        },
    )


def _gen_f6_deliberate_inconsistency(
    split: str, seed: int, subcase: str
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    if subcase not in F6_SUBCASES:
        raise ValueError(f"Unknown F6 subcase {subcase!r}; expected one of {F6_SUBCASES}")

    # Start from a clean small 3-expiry x 5-strike BSM base bundle
    val_date = dt.date(2025, 3, 14) if split == "DEV" else dt.date(2025, 9, 19)
    spot = 100.0 if split == "DEV" else 200.0
    ticker = f"SYN6{split[0]}"
    surface_id = f"OE80_F6_{subcase}_{split}"
    dtes = [60, 120, 240] if split == "DEV" else [45, 105, 210]
    r_val, q_val = (0.04, 0.01) if split == "DEV" else (0.035, 0.015)
    sigma = 0.22
    xs = [0.85, 0.90, 1.00, 1.10, 1.20]

    expiries = [_make_expiry_record(val_date, d, spot, r_val, q_val) for d in dtes]
    quotes: List[Dict[str, Any]] = []
    qid_n = 0
    for e in expiries:
        df = e["D"] * e["F"]
        for x_val in xs:
            strike = round(x_val * e["F"], 6)
            x_ex = strike / e["F"]
            c_true = bsm_norm_call(x_ex, e["T_years"], sigma)
            p_true = max(0.0, c_true - 1.0 + x_ex)
            hs = 0.001
            qid_n += 1
            quotes.append({
                "quote_id": f"{surface_id}_Q{qid_n:03d}_C",
                "expiry_date": e["expiry_date"],
                "option_type": "call",
                "exercise": "european",
                "strike": strike,
                "bid": max(0.0, (c_true - hs) * df),
                "ask": min(df, (c_true + hs) * df),
            })
            quotes.append({
                "quote_id": f"{surface_id}_Q{qid_n:03d}_P",
                "expiry_date": e["expiry_date"],
                "option_type": "put",
                "exercise": "european",
                "strike": strike,
                "bid": max(0.0, (p_true - hs) * df),
                "ask": min(x_ex * df, (p_true + hs) * df),
            })

    bundle: Dict[str, Any] = {
        "surface_id": surface_id,
        "ticker": ticker,
        "valuation_date": val_date.isoformat(),
        "currency": "USD",
        "spot": spot,
        "day_count": "ACT/365",
        "exercise": "european",
        "dividend_model": "continuous_yield",
        "split_basis_status": "verified",
        "expiries": expiries,
        "quotes": quotes,
    }

    expected_validator_ok = False
    expected_surface_feasible = False
    expected_rejection_reason: Optional[str] = None
    expected_conflict_type: Optional[str] = None

    if subcase == "crossed_quotes":
        q0 = bundle["quotes"][4]
        q0["bid"], q0["ask"] = q0["ask"] + 0.50, q0["bid"]
        expected_rejection_reason = "crossed_quotes"
        expected_conflict_type = "crossed_quotes"

    elif subcase == "parity_conflict":
        # Push put quote far above call quote at same (expiry, strike) so normalized intervals are disjoint
        e0 = expiries[0]
        df0 = e0["D"] * e0["F"]
        # quotes[4] = call at x=1.0, quotes[5] = put at x=1.0
        bundle["quotes"][5]["bid"] += 0.04 * df0
        bundle["quotes"][5]["ask"] += 0.04 * df0
        expected_rejection_reason = "parity_conflict"
        expected_conflict_type = "parity_conflict"

    elif subcase == "negative_butterfly":
        # Passes single-quote validation, but expiry 0 at x=(0.90, 1.00, 1.10) has tight intervals
        # around (0.13, 0.10, 0.04) -> butterfly slope diff -0.30 < 0, mathematically infeasible!
        e0 = expiries[0]
        df0 = e0["D"] * e0["F"]
        # Replace expiry 0 quotes with calls only at x=(0.90, 1.00, 1.10) with tight +/-0.001 bands
        other_quotes = [q for q in bundle["quotes"] if q["expiry_date"] != e0["expiry_date"]]
        bf_quotes: List[Dict[str, Any]] = []
        for idx_k, (xv, cv) in enumerate(((0.90, 0.13), (1.00, 0.10), (1.10, 0.04))):
            k_str = round(xv * e0["F"], 6)
            bf_quotes.append({
                "quote_id": f"{surface_id}_BF_{idx_k}",
                "expiry_date": e0["expiry_date"],
                "option_type": "call",
                "exercise": "european",
                "strike": k_str,
                "bid": (cv - 0.001) * df0,
                "ask": (cv + 0.001) * df0,
            })
        bundle["quotes"] = bf_quotes + other_quotes
        expected_validator_ok = True
        expected_rejection_reason = None
        expected_conflict_type = "butterfly_conflict"

    elif subcase == "calendar_inversion":
        # Passes single-quote validation, but at x=1.0: T1 in [0.060, 0.062], T2 in [0.055, 0.057]
        # (and shift entire T2 slice down cleanly while staying individually butterfly-free!)
        e0, e1 = expiries[0], expiries[1]
        df0, df1 = e0["D"] * e0["F"], e1["D"] * e1["F"]
        # Use clean call quotes on e0 (high vol 0.38) and e1 (low vol 0.15) so each slice is individually
        # arbitrage-free, while e1 < e0 at ATM (and specifically matches [0.060,0.062] vs [0.055,0.057] at x=1)!
        new_quotes: List[Dict[str, Any]] = []
        q_i = 0
        for m_i, e in enumerate(expiries):
            df = e["D"] * e["F"]
            sig_m = 0.36 if m_i == 0 else (0.16 if m_i == 1 else 0.28)
            for xv in (0.90, 1.00, 1.10):
                k_str = round(xv * e["F"], 6)
                x_ex = k_str / e["F"]
                if abs(xv - 1.0) < 1e-9 and m_i == 0:
                    c_lo, c_hi = 0.060, 0.062
                elif abs(xv - 1.0) < 1e-9 and m_i == 1:
                    c_lo, c_hi = 0.055, 0.057
                else:
                    c_v = bsm_norm_call(x_ex, e["T_years"], sig_m)
                    c_lo, c_hi = max(max(0.0, 1.0 - x_ex), c_v - 0.001), min(1.0, c_v + 0.001)
                q_i += 1
                new_quotes.append({
                    "quote_id": f"{surface_id}_CAL_{q_i}",
                    "expiry_date": e["expiry_date"],
                    "option_type": "call",
                    "exercise": "european",
                    "strike": k_str,
                    "bid": c_lo * df,
                    "ask": c_hi * df,
                })
        bundle["quotes"] = new_quotes
        expected_validator_ok = True
        expected_rejection_reason = None
        expected_conflict_type = "calendar_conflict"

    elif subcase == "american_exercise":
        bundle["exercise"] = "american"
        for q in bundle["quotes"]:
            q["exercise"] = "american"
        expected_rejection_reason = "unsupported_exercise"
        expected_conflict_type = "unsupported_exercise"

    elif subcase == "discrete_cash_dividend":
        bundle["dividend_model"] = "discrete_cash"
        bundle["cash_dividends"] = [
            {"ex_date": (val_date + dt.timedelta(days=30)).isoformat(), "amount": 1.25}
        ]
        expected_rejection_reason = "discrete_dividend_rejected"
        expected_conflict_type = "discrete_dividend_rejected"

    elif subcase == "unknown_split_basis":
        bundle["split_basis_status"] = "unknown"
        expected_rejection_reason = "unknown_split_basis"
        expected_conflict_type = "unknown_split_basis"

    elif subcase == "mixed_ticker":
        bundle["quotes"][0]["ticker"] = "OTHER_TICKER"
        expected_rejection_reason = "mixed_ticker"
        expected_conflict_type = "mixed_ticker"

    elif subcase == "mixed_dates":
        other_date = (val_date + dt.timedelta(days=1)).isoformat()
        bundle["quotes"][0]["valuation_date"] = other_date
        expected_rejection_reason = "mixed_date"
        expected_conflict_type = "mixed_date"

    elif subcase == "thin_expiry":
        # Keep only 2 strikes on the first expiry (< min_strikes_per_expiry=3)
        e0_date = expiries[0]["expiry_date"]
        kept_strikes = sorted({q["strike"] for q in bundle["quotes"] if q["expiry_date"] == e0_date})[:2]
        bundle["quotes"] = [
            q for q in bundle["quotes"]
            if q["expiry_date"] != e0_date or q["strike"] in kept_strikes
        ]
        expected_rejection_reason = "thin_expiry"
        expected_conflict_type = "thin_expiry"

    truth_meta = {
        "family": "F6_DELIBERATE_INCONSISTENCY",
        "subcase": subcase,
        "split": split,
        "seed": int(seed),
        "model_type": "deliberate_inconsistency",
        "params": {"subcase": subcase},
        "valuation_date": val_date.isoformat(),
        "spot": float(spot),
        "n_observed_expiries": len(expiries),
        "held_out_expiry_date": None,
        "held_out_expiry_T": None,
        "expected_validator_ok": expected_validator_ok,
        "expected_surface_feasible": expected_surface_feasible,
        "expected_rejection_reason": expected_rejection_reason,
        "expected_conflict_type": expected_conflict_type,
        "truth_grid": None,
    }
    return bundle, truth_meta, []


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------

def generate_family_bundle(
    family: str,
    split: str = "DEV",
    seed: Optional[int] = None,
    subcase: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Generate a canonical OE-80 quote bundle, truth metadata, and holdout queries.

    Args:
        family: One of ``FAMILIES`` (``F1_FLAT_BSM`` .. ``F6_DELIBERATE_INCONSISTENCY``).
        split: ``"DEV"`` (default, frozen seed ``DEV_SEED``) or ``"VAL"`` (``VAL_SEED``).
        seed: Optional integer seed override.
        subcase: Subcase name for ``F6_DELIBERATE_INCONSISTENCY`` (defaults to ``"crossed_quotes"``).

    Returns:
        ``(bundle, truth_meta, holdout_queries)``
    """
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    split_norm, derived_seed = _resolve_split_and_seed(family, split, seed, subcase)

    if family == "F1_FLAT_BSM":
        return _gen_f1_flat_bsm(split_norm, derived_seed)
    if family == "F2_COHERENT_SKEW_SSVI":
        return _gen_f2_coherent_skew_ssvi(split_norm, derived_seed)
    if family == "F3_TERM_STRUCTURE_REGIME":
        return _gen_f3_term_structure_regime(split_norm, derived_seed)
    if family == "F4_MERTON_JUMP_DIFFUSION":
        return _gen_f4_merton_jump_diffusion(split_norm, derived_seed)
    if family == "F5_SPARSE_IRREGULAR_WIDE_SPREAD":
        return _gen_f5_sparse_irregular_wide_spread(split_norm, derived_seed)
    return _gen_f6_deliberate_inconsistency(split_norm, derived_seed, subcase or "crossed_quotes")


def generate_all_f6_subcases(
    split: str = "DEV", seed: Optional[int] = None
) -> Dict[str, Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]]:
    """Convenience helper returning all 10 ``F6_DELIBERATE_INCONSISTENCY`` sub-cases."""
    return {
        sc: generate_family_bundle("F6_DELIBERATE_INCONSISTENCY", split=split, seed=seed, subcase=sc)
        for sc in F6_SUBCASES
    }


def generate_tiny_exact_bundle(seed: int = DEV_SEED) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Generate a tiny 2-expiry x 3-strike (6-variable) bundle directly solvable by ``enumerate_lp_vertices``."""
    rng = np.random.default_rng(_derive_seed(seed, "TINY_EXACT"))
    val_date = dt.date(2025, 3, 14)
    spot = 100.0
    r_val, q_val = 0.04, 0.01
    sigma = 0.24
    dtes = [90, 180]
    xs = [0.90, 1.00, 1.10]

    expiries = [_make_expiry_record(val_date, d, spot, r_val, q_val) for d in dtes]
    quotes: List[Dict[str, Any]] = []
    q_idx = 0
    for e in expiries:
        for xv in xs:
            strike = round(xv * e["F"], 6)
            x_ex = strike / e["F"]
            c_true = bsm_norm_call(x_ex, e["T_years"], sigma)
            q_idx += 1
            quotes.extend(
                _make_quote_pair_or_single(
                    rng,
                    f"TINY_Q{q_idx:02d}",
                    e,
                    x_ex,
                    c_true,
                    half_spread_norm=0.004,
                    include_call=True,
                    include_put=True,
                    max_mid_shift_frac=0.25,
                )
            )

    bundle = {
        "surface_id": "OE80_TINY_EXACT",
        "ticker": "SYNTINY",
        "valuation_date": val_date.isoformat(),
        "currency": "USD",
        "spot": spot,
        "day_count": "ACT/365",
        "exercise": "european",
        "dividend_model": "continuous_yield",
        "split_basis_status": "verified",
        "expiries": expiries,
        "quotes": quotes,
    }
    truth_meta = {
        "family": "TINY_EXACT",
        "seed": int(seed),
        "n_expiries": 2,
        "n_strikes": 3,
        "n_grid_vars": 6,
        "params": {"sigma": sigma, "x_grid": xs, "dtes": dtes},
        "truth_grid": _build_truth_grid_eval(expiries, xs, lambda x, T: bsm_norm_call(x, T, sigma)),
    }
    return bundle, truth_meta


def generate_nonunique_wide_bundle(seed: int = DEV_SEED) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Generate a bundle with wide bid-ask spreads admitting materially different feasible surfaces.

    Constructed so both ``sigma_low = 0.18`` and ``sigma_high = 0.28`` flat BSM surfaces
    (and every convex combination between them) lie strictly inside all quote bid-ask intervals!
    """
    rng = np.random.default_rng(_derive_seed(seed, "NONUNIQUE_WIDE"))
    val_date = dt.date(2025, 3, 14)
    spot = 100.0
    r_val, q_val = 0.035, 0.015
    sigma_lo, sigma_mid, sigma_hi = 0.18, 0.23, 0.28
    dtes = [45, 90, 180, 365]
    xs = [0.80, 0.88, 0.94, 1.00, 1.06, 1.14, 1.25]

    expiries = [_make_expiry_record(val_date, d, spot, r_val, q_val) for d in dtes]
    quotes: List[Dict[str, Any]] = []
    q_idx = 0
    for e in expiries:
        df = e["D"] * e["F"]
        for xv in xs:
            strike = round(xv * e["F"], 6)
            x_ex = strike / e["F"]
            c_lo_sig = bsm_norm_call(x_ex, e["T_years"], sigma_lo)
            c_hi_sig = bsm_norm_call(x_ex, e["T_years"], sigma_hi)
            # Pad slightly beyond [c(sigma_lo), c(sigma_hi)] so both are strictly feasible
            pad = 0.002 + float(rng.uniform(0.0, 0.002))
            c_bid = max(0.0, c_lo_sig - pad)
            c_ask = min(1.0, c_hi_sig + pad)
            q_idx += 1
            quotes.append({
                "quote_id": f"WIDE_Q{q_idx:03d}_C",
                "expiry_date": e["expiry_date"],
                "option_type": "call",
                "exercise": "european",
                "strike": strike,
                "bid": c_bid * df,
                "ask": c_ask * df,
            })
            p_bid = max(0.0, (c_bid - 1.0 + x_ex) * df)
            p_ask = min(x_ex * df, (c_ask - 1.0 + x_ex) * df)
            quotes.append({
                "quote_id": f"WIDE_Q{q_idx:03d}_P",
                "expiry_date": e["expiry_date"],
                "option_type": "put",
                "exercise": "european",
                "strike": strike,
                "bid": p_bid,
                "ask": p_ask,
            })

    bundle = {
        "surface_id": "OE80_NONUNIQUE_WIDE",
        "ticker": "SYNWIDE",
        "valuation_date": val_date.isoformat(),
        "currency": "USD",
        "spot": spot,
        "day_count": "ACT/365",
        "exercise": "european",
        "dividend_model": "continuous_yield",
        "split_basis_status": "verified",
        "expiries": expiries,
        "quotes": quotes,
    }
    truth_meta = {
        "family": "NONUNIQUE_WIDE",
        "seed": int(seed),
        "params": {"sigma_lo": sigma_lo, "sigma_mid": sigma_mid, "sigma_hi": sigma_hi},
        "truth_grid": _build_truth_grid_eval(expiries, xs, lambda x, T: bsm_norm_call(x, T, sigma_mid)),
        "truth_grid_lo": _build_truth_grid_eval(expiries, xs, lambda x, T: bsm_norm_call(x, T, sigma_lo)),
        "truth_grid_hi": _build_truth_grid_eval(expiries, xs, lambda x, T: bsm_norm_call(x, T, sigma_hi)),
    }
    return bundle, truth_meta


def generate_scaling_bundle(
    n_expiries: int = 14,
    n_strikes: int = 35,
    seed: int = DEV_SEED,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Generate a large arbitrage-free SSVI bundle (default 14 x 35 = 490 grid vars) for solver scaling."""
    if n_expiries < 2 or n_strikes < 3:
        raise ValueError("n_expiries >= 2 and n_strikes >= 3 required")
    rng = np.random.default_rng(_derive_seed(seed, f"SCALING_{n_expiries}x{n_strikes}"))
    val_date = dt.date(2025, 3, 14)
    spot = 250.0
    r_val, q_val = 0.042, 0.014
    rho, eta, gamma = -0.50, 1.10, 0.5
    theta_rate = 0.0529  # ~23% ATM vol

    # Strictly increasing DTE schedule from 14d to 730d
    dtes_raw = np.round(np.geomspace(14, 730, n_expiries)).astype(int).tolist()
    dtes: List[int] = []
    for d in dtes_raw:
        if not dtes or d > dtes[-1]:
            dtes.append(d)
        else:
            dtes.append(dtes[-1] + 1)

    xs = np.linspace(0.68, 1.38, n_strikes).tolist()
    expiries = [_make_expiry_record(val_date, d, spot, r_val, q_val) for d in dtes]

    def c_eval(x: float, T: float) -> float:
        w = _ssvi_total_var(math.log(x), theta_rate * T, rho=rho, eta=eta, gamma=gamma)
        return bsm_norm_call_from_total_var(x, w)

    quotes: List[Dict[str, Any]] = []
    q_idx = 0
    for e in expiries:
        for xv in xs:
            strike = round(xv * e["F"], 6)
            x_ex = strike / e["F"]
            c_true = c_eval(x_ex, e["T_years"])
            q_idx += 1
            quotes.extend(
                _make_quote_pair_or_single(
                    rng,
                    f"SCALE_Q{q_idx:05d}",
                    e,
                    x_ex,
                    c_true,
                    half_spread_norm=max(0.001, 0.002 * math.sqrt(e["T_years"])),
                    include_call=True,
                    include_put=False,
                    max_mid_shift_frac=0.30,
                )
            )

    bundle = {
        "surface_id": f"OE80_SCALING_{n_expiries}x{n_strikes}",
        "ticker": "SYNSCALE",
        "valuation_date": val_date.isoformat(),
        "currency": "USD",
        "spot": spot,
        "day_count": "ACT/365",
        "exercise": "european",
        "dividend_model": "continuous_yield",
        "split_basis_status": "verified",
        "expiries": expiries,
        "quotes": quotes,
    }
    truth_meta = {
        "family": "SCALING",
        "seed": int(seed),
        "n_expiries": n_expiries,
        "n_strikes": n_strikes,
        "n_grid_vars": n_expiries * n_strikes,
        "params": {"rho": rho, "eta": eta, "gamma": gamma, "theta_rate": theta_rate},
        "truth_grid": _build_truth_grid_eval(expiries, xs, c_eval),
    }
    return bundle, truth_meta
