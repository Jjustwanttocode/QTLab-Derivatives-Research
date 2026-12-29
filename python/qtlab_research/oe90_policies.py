"""OE-90 Forecast-Free Hedging Policies, Analytic SSVI Total Delta & Observation-Keyed Cache.

Implements the complete policy matrix from ``docs/oe90_spec.md`` §6:
  * ``UNHEDGED``
  * ``FIXED_INITIAL_BSM``
  * ``BSM_ENTRY_IV``
  * ``BSM_OBSERVED_IV`` (primary baseline)
  * ``SURFACE_SSVI_TOTAL_DELTA`` (primary challenger: skew-adjusted minimum-variance SSVI delta)
  * ``SURFACE_SSVI_STICKY_MONEYNESS`` (Alexander-Nogueira 2007 scale-invariant contrast)
  * ``CNCS_KNOT_DIAGNOSTIC`` (diagnostic raw piecewise-linear CNCS finite-difference delta)
  * ``DEV_MINVAR_SURFACE`` (optional DEV-calibrated scalar beta_DEV challenger)
  * ``ORACLE_REFERENCE`` (isolated theoretical upper bound; never enters forecast-free selection)

Enforces strict separation between ``planned_inaction`` (schedule skip or no-trade band) and
``unavailable_signal`` (deterministic ``hold_last`` with zero silent fallback to BSM).

Pure NumPy + Python stdlib (zero SciPy / zero CVXPY).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import oe80_surface as oe80
from .oe90_dynamics import ObservedMarketState, bsm_greeks
from .oe90_ledger import DecisionRecord, OptionLeg

ALL_POLICIES: Tuple[str, ...] = (
    "UNHEDGED",
    "FIXED_INITIAL_BSM",
    "BSM_ENTRY_IV",
    "BSM_OBSERVED_IV",
    "SURFACE_SSVI_TOTAL_DELTA",
    "SURFACE_SSVI_STICKY_MONEYNESS",
    "CNCS_KNOT_DIAGNOSTIC",
    "DEV_MINVAR_SURFACE",
    "ORACLE_REFERENCE",
)


# --------------------------------------------------------------------------------------
# Bounded Observation-Keyed OE-80 Surface Calibration Cache
# --------------------------------------------------------------------------------------
def canonical_bundle_observation_key(bundle: Mapping[str, Any]) -> str:
    """Compute strictly observation-only SHA-256 key from canonical chain quotes at ``t_k``."""
    payload = {
        "spot": float(bundle.get("spot", 0.0)),
        "expiries": [
            {
                "T_years": round(float(e["T_years"]), 12),
                "rate": round(float(e["rate"]), 12),
                "dividend": round(float(e["dividend"]), 12),
            }
            for e in sorted(bundle.get("expiries", []), key=lambda r: float(r["T_years"]))
        ],
        "quotes": [
            {
                "expiry_date": str(q["expiry_date"]),
                "option_type": str(q["option_type"]),
                "strike": round(float(q["strike"]), 10),
                "bid": round(float(q["bid"]), 10),
                "ask": round(float(q["ask"]), 10),
            }
            for q in sorted(
                bundle.get("quotes", []),
                key=lambda r: (str(r["expiry_date"]), str(r["option_type"]), float(r["strike"])),
            )
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class SurfaceCalibrationCache:
    """Bounded observation-keyed cache for rolling real ``OE-80`` surface calibrations."""

    def __init__(self, max_entries: int = 20000) -> None:
        self.max_entries = int(max_entries)
        self._store: Dict[Tuple[str, str], oe80.CalibratedSurface] = {}
        self.n_full_cncs_fits: int = 0
        self.n_full_ssvi_fits: int = 0
        self.n_cache_hits: int = 0
        self.fit_wall_seconds: float = 0.0

    def get_or_calibrate(
        self,
        bundle: Mapping[str, Any],
        model: str = "SSVI",
    ) -> oe80.CalibratedSurface:
        m_tag = str(model).upper()
        obs_key = canonical_bundle_observation_key(bundle)
        ckey = (m_tag, obs_key)
        cached = self._store.get(ckey)
        if cached is not None:
            self.n_cache_hits += 1
            return cached

        t0 = time.perf_counter()
        if m_tag == "SSVI":
            surf = oe80.calibrate_ssvi(bundle, enforce_theorem41_42=True)
            self.n_full_ssvi_fits += 1
        elif m_tag == "CNCS":
            surf = oe80.calibrate_cncs(bundle, interp="bilinear_sqrt_T", repair=False)
            self.n_full_cncs_fits += 1
        else:
            raise ValueError(f"Unsupported surface cache model={model!r}; expected 'SSVI' or 'CNCS'")
        self.fit_wall_seconds += time.perf_counter() - t0

        if len(self._store) >= self.max_entries:
            # FIFO eviction keeping memory bounded
            oldest_key = next(iter(self._store))
            del self._store[oldest_key]
        self._store[ckey] = surf
        return surf

    def stats(self) -> Dict[str, Any]:
        return {
            "n_entries": len(self._store),
            "n_full_ssvi_fits": int(self.n_full_ssvi_fits),
            "n_full_cncs_fits": int(self.n_full_cncs_fits),
            "n_cache_hits": int(self.n_cache_hits),
            "fit_wall_seconds": float(self.fit_wall_seconds),
        }


# --------------------------------------------------------------------------------------
# Analytic SSVI IV, Skew & Total Delta (docs/oe90_spec.md §6.2)
# --------------------------------------------------------------------------------------
def ssvi_iv_and_skew(
    k: float,
    tau: float,
    theta: float,
    rho: float,
    phi: float,
) -> Tuple[float, float]:
    """Compute exact SSVI implied volatility ``sigma(k, tau)`` and analytic slope ``dsigma/dk``."""
    if tau <= 0.0 or theta <= 0.0 or phi <= 0.0:
        raise ValueError(f"tau, theta, phi must be positive (got tau={tau}, theta={theta}, phi={phi})")
    if abs(rho) >= 1.0:
        raise ValueError(f"|rho| must be < 1, got rho={rho}")
    pk = phi * k
    rad = math.sqrt((pk + rho) * (pk + rho) + max(1.0 - rho * rho, 1e-15))
    w = 0.5 * theta * (1.0 + rho * pk + rad)
    if w <= 0.0 or not math.isfinite(w):
        raise ValueError(f"Non-positive SSVI total variance w={w}")
    sigma = math.sqrt(w / tau)
    dw_dk = 0.5 * theta * phi * (rho + (pk + rho) / rad)
    dsigma_dk = dw_dk / (2.0 * sigma * tau)
    return float(sigma), float(dsigma_dk)


def ssvi_total_delta(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    option_type: str,
    theta: float,
    rho: float,
    phi: float,
    mode: str = "mv",
    beta: float = 1.0,
) -> Tuple[float, bool, Dict[str, Any]]:
    """Compute analytic SSVI total delta under ``mode`` in ``{'mv', 'sm', 'ss'}``.

    - ``mode='mv'``: ``Delta_BS + beta * (Vega_raw / S) * dsigma/dk`` (skew-adjusted MV delta).
    - ``mode='sm'``: ``Delta_BS - (Vega_raw / S) * dsigma/dk`` (Alexander-Nogueira scale-invariant).
    - ``mode='ss'``: ``Delta_BS`` (sticky-strike).

    Clips output strictly to contractual European bounds ``[0, e^{-q tau}]`` (call) or
    ``[-e^{-q tau}, 0]`` (put), returning ``(delta, clipped, diagnostics_dict)``.
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if mode not in ("mv", "sm", "ss"):
        raise ValueError(f"mode must be 'mv', 'sm', or 'ss', got {mode!r}")

    F = S * math.exp((r - q) * tau)
    k = math.log(K / F)
    sigma, dsigma_dk = ssvi_iv_and_skew(k, tau, theta, rho, phi)

    # Central-FD bump check on analytic dsigma/dk
    dk_bump = 1e-5
    sig_p, _ = ssvi_iv_and_skew(k + dk_bump, tau, theta, rho, phi)
    sig_m, _ = ssvi_iv_and_skew(k - dk_bump, tau, theta, rho, phi)
    fd_slope = (sig_p - sig_m) / (2.0 * dk_bump)
    fd_residual = abs(dsigma_dk - fd_slope)

    bg = bsm_greeks(S, K, tau, r, q, sigma, option_type=option_type)
    skew_term = (bg["vega_raw"] / S) * dsigma_dk
    if mode == "mv":
        raw_delta = bg["delta"] + float(beta) * skew_term
    elif mode == "sm":
        raw_delta = bg["delta"] - skew_term
    else:
        raw_delta = bg["delta"]

    df_q = math.exp(-q * tau)
    if option_type == "call":
        lo, hi = 0.0, df_q
    else:
        lo, hi = -df_q, 0.0
    clipped_delta = float(min(max(raw_delta, lo), hi))
    clipped = abs(clipped_delta - raw_delta) > 1e-15

    diag = {
        "k": float(k),
        "sigma": float(sigma),
        "dsigma_dk": float(dsigma_dk),
        "fd_skew_residual": float(fd_residual),
        "bs_delta": float(bg["delta"]),
        "bs_gamma": float(bg["gamma"]),
        "bs_vega_raw": float(bg["vega_raw"]),
        "skew_term": float(skew_term),
        "raw_delta": float(raw_delta),
    }
    return clipped_delta, bool(clipped), diag


def _extract_ssvi_params_at_tau(
    surf: oe80.CalibratedSurface,
    tau: float,
) -> Optional[Tuple[float, float, float]]:
    """Interpolate ``(theta_tau, rho, phi_tau)`` from a calibrated OE-80 SSVI surface."""
    if surf.model != "SSVI" or surf.status != "ok" or not surf.expiries:
        return None
    T_grid = np.array([float(e["T_years"]) for e in surf.expiries], dtype=np.float64)
    if tau < float(T_grid[0]) - 1e-12 or tau > float(T_grid[-1]) + 1e-12:
        return None
    mp = surf.model_params
    thetas = np.array(mp["thetas"], dtype=np.float64)
    theta_tau = float(np.interp(float(np.clip(tau, T_grid[0], T_grid[-1])), T_grid, thetas))
    rho = float(mp["rho"])
    eta = float(mp["eta"])
    gamma = float(mp["gamma"])
    if theta_tau <= 0.0 or eta <= 0.0 or abs(rho) >= 1.0:
        return None
    phi_tau = float(eta / ((theta_tau ** gamma) * ((1.0 + theta_tau) ** (1.0 - gamma))))
    return theta_tau, rho, phi_tau


def _cncs_raw_knot_delta(
    surf: oe80.CalibratedSurface,
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    option_type: str,
) -> Optional[Tuple[float, bool]]:
    """Diagnostic raw finite-difference delta directly on piecewise-linear CNCS call grid."""
    if surf.model != "CNCS" or surf.status not in ("ok", "repaired"):
        return None
    h_s = 1e-3 * S
    q_up = oe80.query_surface(surf, K, tau, option_type=option_type, spot_override=S + h_s)
    q_dn = oe80.query_surface(surf, K, tau, option_type=option_type, spot_override=S - h_s)
    if q_up["abstained"] or q_dn["abstained"] or q_up["price_usd"] is None or q_dn["price_usd"] is None:
        return None
    raw_d = float((float(q_up["price_usd"]) - float(q_dn["price_usd"])) / (2.0 * h_s))
    df_q = math.exp(-q * tau)
    lo, hi = (0.0, df_q) if option_type == "call" else (-df_q, 0.0)
    cl_d = float(min(max(raw_d, lo), hi))
    return cl_d, abs(cl_d - raw_d) > 1e-15


def whalley_wilmott_half_width_shares(
    spot: float,
    tau: float,
    rate: float,
    lam: float,
    book_gamma_shares: float,
    gross_units: float,
    kappa_ww: float,
) -> float:
    """Canonical ``M^1`` scale-invariant Whalley-Wilmott (1997) no-trade band half-width in shares.

    Under contract-size scaling ``M`` (``gross_units = sum |q_i| * m_i``) with risk aversion
    scaled inversely with notional ``gamma_risk ~ 1 / M``:
      ``H_shares = M * kappa_WW * (1.5 * exp(-r * tau) * lam * S * (Gamma_book / M)^2)^(1/3)``.
    """
    if gross_units <= 0.0 or kappa_ww <= 0.0 or lam <= 0.0 or spot <= 0.0 or abs(book_gamma_shares) <= 1e-12:
        return 0.0
    g_unit = abs(float(book_gamma_shares)) / float(gross_units)
    core = 1.5 * math.exp(-float(rate) * max(float(tau), 0.0)) * float(lam) * float(spot) * (g_unit * g_unit)
    return float(gross_units) * float(kappa_ww) * (core ** (1.0 / 3.0))


# --------------------------------------------------------------------------------------
# Policy Factory
# --------------------------------------------------------------------------------------
def build_policy(
    policy_id: str,
    legs: Sequence[OptionLeg],
    *,
    rebalance_every: int = 1,
    band_mode: str = "none",
    band_param: float = 0.0,
    half_spread_bps: float = 0.0,
    beta_dev: float = 1.0,
    surface_cache: Optional[SurfaceCalibrationCache] = None,
    fallback_mode: str = "hold_last",
    use_rolling_oe80: bool = True,
    oracle_deltas: Optional[Mapping[str, Sequence[float]]] = None,
) -> Callable[[int, Any, float], DecisionRecord]:
    """Build a strictly causal policy closure ``decide_fn(k, obs_state, current_shares)``."""
    if policy_id not in ALL_POLICIES:
        raise ValueError(f"Unknown policy_id={policy_id!r}; expected one of {ALL_POLICIES}")
    if rebalance_every < 1:
        raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every!r}")
    if band_mode not in ("none", "fixed", "whalley_wilmott"):
        raise ValueError(f"band_mode must be 'none', 'fixed', or 'whalley_wilmott', got {band_mode!r}")
    if fallback_mode != "hold_last":
        raise ValueError(f"Only fallback_mode='hold_last' is authorized (got {fallback_mode!r})")
    if policy_id == "ORACLE_REFERENCE" and oracle_deltas is None:
        raise ValueError("ORACLE_REFERENCE policy requires explicit oracle_deltas mapping")

    cache = surface_cache if surface_cache is not None else SurfaceCalibrationCache()
    lam = float(half_spread_bps) * 1e-4
    gross_units = sum(abs(leg.quantity) * leg.multiplier for leg in legs)
    state: Dict[str, Any] = {"entry_iv": None, "fixed_initial_shares": None}

    def _apply_band_and_schedule(
        k: int,
        target_shares: float,
        current_shares: float,
        S_k: float,
        r_k: float,
        tau_ref: float,
        book_gamma_shares: float,
        raw_delta_unit: Optional[float],
        clipped: bool,
        meta: Optional[Dict[str, Any]],
    ) -> DecisionRecord:
        if k > 0 and (k % rebalance_every != 0):
            return DecisionRecord(
                target_shares=current_shares,
                status="planned_inaction",
                reason=f"schedule_skip(every={rebalance_every})",
                raw_delta_per_unit=raw_delta_unit,
                clipped=clipped,
                model_available=True,
                signal_metadata=meta,
            )
        if k > 0 and band_mode != "none" and band_param > 0.0:
            if band_mode == "fixed":
                hw_shares = float(band_param) * gross_units
            else:
                hw_shares = whalley_wilmott_half_width_shares(
                    spot=S_k,
                    tau=tau_ref,
                    rate=r_k,
                    lam=lam,
                    book_gamma_shares=book_gamma_shares,
                    gross_units=gross_units,
                    kappa_ww=float(band_param),
                )
            if abs(target_shares - current_shares) <= hw_shares:
                return DecisionRecord(
                    target_shares=current_shares,
                    status="planned_inaction",
                    reason=f"no_trade_band({band_mode},hw={hw_shares:.4f})",
                    raw_delta_per_unit=raw_delta_unit,
                    clipped=clipped,
                    model_available=True,
                    signal_metadata=meta,
                )
        return DecisionRecord(
            target_shares=float(target_shares),
            status="rebalance",
            reason=policy_id,
            raw_delta_per_unit=raw_delta_unit,
            clipped=clipped,
            model_available=True,
            signal_metadata=meta,
        )

    def _decide(k: int, obs: Any, current_shares: float = 0.0) -> DecisionRecord:
        if isinstance(obs, ObservedMarketState):
            S_k = float(obs.spot)
            t_k = float(obs.t)
            r_k = float(obs.rate)
            q_k = float(obs.dividend)
            obs_iv = float(obs.observed_atm_iv)
            bundle = obs.chain_quotes_bundle_or_None
            is_outage = bool(obs.is_outage)
        else:
            S_k = float(obs["spot"])
            t_k = float(obs["t"])
            r_k = float(obs["rate"])
            q_k = float(obs.get("dividend", 0.0))
            obs_iv = float(obs.get("observed_atm_iv", 0.22))
            bundle = obs.get("chain_quotes_bundle_or_None")
            is_outage = bool(obs.get("is_outage", False))

        if state["entry_iv"] is None:
            state["entry_iv"] = obs_iv

        tau_ref = max(min(max(leg.expiry - t_k, 1e-8) for leg in legs), 1e-8)

        # 1. UNHEDGED
        if policy_id == "UNHEDGED":
            return DecisionRecord(
                target_shares=0.0,
                status="planned_inaction",
                reason="unhedged_policy",
                raw_delta_per_unit=0.0,
                clipped=False,
                model_available=True,
            )

        # 2. ORACLE_REFERENCE (strictly isolated upper bound)
        if policy_id == "ORACLE_REFERENCE":
            assert oracle_deltas is not None
            tgt = 0.0
            book_gamma = 0.0
            for leg in legs:
                d_leg = float(oracle_deltas[leg.leg_id][k])
                tgt += (-leg.quantity) * leg.multiplier * d_leg
                tau_l = max(leg.expiry - t_k, 1e-8)
                bg = bsm_greeks(S_k, leg.strike, tau_l, r_k, q_k, obs_iv, leg.option_type)
                book_gamma += (-leg.quantity) * leg.multiplier * bg["gamma"]
            return _apply_band_and_schedule(
                k, tgt, current_shares, S_k, r_k, tau_ref, book_gamma,
                raw_delta_unit=float(oracle_deltas[legs[0].leg_id][k]),
                clipped=False, meta={"oracle": True},
            )

        # 3. BSM-family policies (FIXED_INITIAL_BSM, BSM_ENTRY_IV, BSM_OBSERVED_IV)
        if policy_id in ("FIXED_INITIAL_BSM", "BSM_ENTRY_IV", "BSM_OBSERVED_IV"):
            if policy_id == "BSM_OBSERVED_IV" and is_outage:
                return DecisionRecord(
                    target_shares=current_shares,
                    status="unavailable_signal",
                    reason="market_quote_outage_hold_last",
                    raw_delta_per_unit=None,
                    clipped=False,
                    model_available=False,
                )
            if policy_id == "FIXED_INITIAL_BSM" and state["fixed_initial_shares"] is not None:
                return DecisionRecord(
                    target_shares=current_shares,
                    status="planned_inaction",
                    reason="fixed_initial_bsm_hold",
                    raw_delta_per_unit=None,
                    clipped=False,
                    model_available=True,
                )
            sig_use = float(state["entry_iv"]) if policy_id in ("FIXED_INITIAL_BSM", "BSM_ENTRY_IV") else obs_iv
            tgt = 0.0
            book_gamma = 0.0
            first_d = None
            for leg in legs:
                tau_l = max(leg.expiry - t_k, 1e-8)
                bg = bsm_greeks(S_k, leg.strike, tau_l, r_k, q_k, sig_use, leg.option_type)
                if first_d is None:
                    first_d = bg["delta"]
                tgt += (-leg.quantity) * leg.multiplier * bg["delta"]
                book_gamma += (-leg.quantity) * leg.multiplier * bg["gamma"]
            if policy_id == "FIXED_INITIAL_BSM":
                state["fixed_initial_shares"] = tgt
                return DecisionRecord(
                    target_shares=float(tgt),
                    status="rebalance",
                    reason="fixed_initial_bsm_entry",
                    raw_delta_per_unit=first_d,
                    clipped=False,
                    model_available=True,
                )
            return _apply_band_and_schedule(
                k, tgt, current_shares, S_k, r_k, tau_ref, book_gamma,
                raw_delta_unit=first_d, clipped=False, meta={"sigma": sig_use},
            )

        # 4. Surface-based policies: NEVER silently fall back to BSM on outage / missing chain / calibration failure!
        if is_outage or bundle is None or not use_rolling_oe80:
            return DecisionRecord(
                target_shares=current_shares,
                status="unavailable_signal",
                reason="chain_outage_or_missing_quotes_hold_last",
                raw_delta_per_unit=None,
                clipped=False,
                model_available=False,
            )

        # Schedule skip check BEFORE running expensive rolling OE-80 calibration when k % rebalance_every != 0
        if k > 0 and (k % rebalance_every != 0):
            return DecisionRecord(
                target_shares=current_shares,
                status="planned_inaction",
                reason=f"schedule_skip(every={rebalance_every})",
                raw_delta_per_unit=None,
                clipped=False,
                model_available=True,
            )

        if policy_id == "CNCS_KNOT_DIAGNOSTIC":
            surf = cache.get_or_calibrate(bundle, model="CNCS")
            if surf.status not in ("ok", "repaired") or not surf.no_arbitrage_audit.get("ok", False):
                return DecisionRecord(
                    target_shares=current_shares,
                    status="unavailable_signal",
                    reason=f"cncs_calibration_unusable(status={surf.status})",
                    raw_delta_per_unit=None,
                    clipped=False,
                    model_available=False,
                )
            tgt = 0.0
            book_gamma = 0.0
            any_clipped = False
            first_d = None
            for leg in legs:
                tau_l = max(leg.expiry - t_k, 1e-8)
                res_d = _cncs_raw_knot_delta(surf, S_k, leg.strike, tau_l, r_k, q_k, leg.option_type)
                if res_d is None:
                    return DecisionRecord(
                        target_shares=current_shares,
                        status="unavailable_signal",
                        reason=f"cncs_outside_support(leg={leg.leg_id})",
                        raw_delta_per_unit=None,
                        clipped=False,
                        model_available=False,
                    )
                d_leg, cl = res_d
                any_clipped = any_clipped or cl
                if first_d is None:
                    first_d = d_leg
                tgt += (-leg.quantity) * leg.multiplier * d_leg
                bg = bsm_greeks(S_k, leg.strike, tau_l, r_k, q_k, obs_iv, leg.option_type)
                book_gamma += (-leg.quantity) * leg.multiplier * bg["gamma"]
            return _apply_band_and_schedule(
                k, tgt, current_shares, S_k, r_k, tau_ref, book_gamma,
                raw_delta_unit=first_d, clipped=any_clipped, meta={"surface_sha256": surf.sha256},
            )

        # SSVI-based policies (SURFACE_SSVI_TOTAL_DELTA, SURFACE_SSVI_STICKY_MONEYNESS, DEV_MINVAR_SURFACE)
        surf = cache.get_or_calibrate(bundle, model="SSVI")
        if surf.status != "ok" or not surf.no_arbitrage_audit.get("ok", False):
            return DecisionRecord(
                target_shares=current_shares,
                status="unavailable_signal",
                reason=f"ssvi_calibration_unusable(status={surf.status})",
                raw_delta_per_unit=None,
                clipped=False,
                model_available=False,
            )

        ssvi_mode = "sm" if policy_id == "SURFACE_SSVI_STICKY_MONEYNESS" else "mv"
        beta_use = float(beta_dev) if policy_id == "DEV_MINVAR_SURFACE" else 1.0

        tgt = 0.0
        book_gamma = 0.0
        any_clipped = False
        first_d = None
        max_fd_res = 0.0
        x_lo = float(surf.x_grid[0])
        x_hi = float(surf.x_grid[-1])

        for leg in legs:
            tau_l = max(leg.expiry - t_k, 1e-8)
            F_l = S_k * math.exp((r_k - q_k) * tau_l)
            x_l = leg.strike / F_l
            if x_l < x_lo - 1e-12 or x_l > x_hi + 1e-12:
                return DecisionRecord(
                    target_shares=current_shares,
                    status="unavailable_signal",
                    reason=f"ssvi_outside_strike_mesh(leg={leg.leg_id},x={x_l:.4f})",
                    raw_delta_per_unit=None,
                    clipped=False,
                    model_available=False,
                )
            p_tau = _extract_ssvi_params_at_tau(surf, tau_l)
            if p_tau is None:
                return DecisionRecord(
                    target_shares=current_shares,
                    status="unavailable_signal",
                    reason=f"ssvi_outside_maturity_range(leg={leg.leg_id},tau={tau_l:.4f})",
                    raw_delta_per_unit=None,
                    clipped=False,
                    model_available=False,
                )
            theta_tau, rho_s, phi_tau = p_tau
            d_leg, cl, diag = ssvi_total_delta(
                S_k, leg.strike, tau_l, r_k, q_k, leg.option_type,
                theta_tau, rho_s, phi_tau, mode=ssvi_mode, beta=beta_use,
            )
            any_clipped = any_clipped or cl
            max_fd_res = max(max_fd_res, float(diag["fd_skew_residual"]))
            if first_d is None:
                first_d = d_leg
            tgt += (-leg.quantity) * leg.multiplier * d_leg
            book_gamma += (-leg.quantity) * leg.multiplier * float(diag["bs_gamma"])

        return _apply_band_and_schedule(
            k, tgt, current_shares, S_k, r_k, tau_ref, book_gamma,
            raw_delta_unit=first_d, clipped=any_clipped,
            meta={"surface_sha256": surf.sha256, "max_fd_skew_residual": max_fd_res, "mode": ssvi_mode, "beta": beta_use},
        )

    return _decide
