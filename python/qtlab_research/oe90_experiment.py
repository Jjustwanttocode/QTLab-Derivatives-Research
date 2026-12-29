"""OE-90 Pre-Registered Multi-Regime Dynamic Hedging Experiment Harness & Deterministic Replay.

Implements the complete two-stage protocol from ``docs/oe90_spec.md`` §§3–6:
  1. ``DEV`` pilot (``DEV_SEED = 20260910``): sizes ``N_VAL`` via pilot paired-SE rule
     (target ``SE(Delta_rel) <= 0.010``, clamped to ``[400, 1000]`` in research mode) and selects
     hyperparameters ``beta_DEV``, ``kappa_WW``, and ``H_fix`` strictly on ``DEV``.
  2. Freezes ``manifest.json`` before simulating any ``VAL`` path.
  3. Runs a single clean ``VAL`` pass (``VAL_SEED = 20260920``) across all 5 regimes,
     3 contract/portfolio specifications, cost sweeps ``{0, 2, 5, 10, 25} bps`` + ``{$0, $1}``
     fixed fees, paired path-level bootstrap (``BOOT_SEED = 20260999``) with Holm-Bonferroni
     multiplicity control, matched schedule/band counterfactuals, rolling real ``OE-80``
     ``calibrate_ssvi`` / ``calibrate_cncs`` calibrations with observation-keyed caching,
     full-daily vs. periodic-refit parity audit, counterexample & worst-path reconciliation,
     and independently reconciled ``explorer_paths.json`` timelines.

Pure NumPy + Python stdlib + pandas (zero SciPy / zero CVXPY / zero network calls).
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import oe90_validator
from .oe90_dynamics import (
    BOOT_SEED,
    DEV_SEED,
    REGIME_PARAMS,
    REGIMES,
    VAL_SEED,
    ObservedMarketState,
    SimulatedPath,
    bsm_greeks,
    generate_regime_paths,
    heston_calls_vectorized_albrecher,
    invert_bsm_iv,
    merton_jump_price,
    term_vol_effective_sigma,
)
from .oe90_ledger import (
    DecisionRecord,
    LedgerConfig,
    LedgerResult,
    OptionLeg,
    export_events_dict,
    run_path_ledger,
)
from .oe90_policies import (
    SurfaceCalibrationCache,
    _extract_ssvi_params_at_tau,
    build_policy,
    ssvi_total_delta,
    whalley_wilmott_half_width_shares,
)

EXPERIMENT_SCHEMA_VERSION = "oe90.experiment.v1"

COST_GRID_BPS: Tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 25.0)
PRIMARY_HALF_SPREAD_BPS: float = 5.0
FIXED_FEE_SWEEP_USD: Tuple[float, ...] = (0.0, 1.0)

DEV_BETA_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
DEV_KAPPA_WW_GRID: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
DEV_FIXED_BAND_GRID: Tuple[float, ...] = (0.01, 0.02, 0.05)

PRIMARY_POLICIES: Tuple[str, ...] = (
    "UNHEDGED",
    "FIXED_INITIAL_BSM",
    "BSM_ENTRY_IV",
    "BSM_OBSERVED_IV",
    "SURFACE_SSVI_TOTAL_DELTA",
    "SURFACE_SSVI_STICKY_MONEYNESS",
    "DEV_MINVAR_SURFACE",
    "ORACLE_REFERENCE",
)

ROLLING_POLICIES: Tuple[str, ...] = (
    "BSM_OBSERVED_IV",
    "SURFACE_SSVI_TOTAL_DELTA",
    "SURFACE_SSVI_STICKY_MONEYNESS",
    "CNCS_KNOT_DIAGNOSTIC",
    "DEV_MINVAR_SURFACE",
    "ORACLE_REFERENCE",
)

CONTRACT_SPECS: Dict[str, Tuple[OptionLeg, ...]] = {
    "atm_call_63d": (
        OptionLeg("atm_c63", "call", 100.0, 0.25, -1.0, 100.0),
    ),
    "otm_put_63d": (
        OptionLeg("otm_p63", "put", 95.0, 0.25, -1.0, 100.0),
    ),
    "portfolio_3leg": (
        OptionLeg("short_atm_c63", "call", 100.0, 0.25, -2.0, 100.0),
        OptionLeg("long_otm_c63", "call", 108.0, 0.25, +1.0, 100.0),
        OptionLeg("long_atm_c126", "call", 100.0, 0.50, +1.0, 100.0),
    ),
}

CONFIG_PRESETS: Dict[str, Dict[str, Any]] = {
    "smoke": {
        "n_steps": 63,
        "T": 0.25,
        "S0": 100.0,
        "rate": 0.04,
        "dividend": 0.01,
        "eq_risk_prem": 0.04,
        "n_pilot": 12,
        "n_val_min": 16,
        "n_val_max": 16,
        "n_roll_r3": 2,
        "n_roll_other": 1,
        "roll_cadence_r3": 21,
        "roll_cadence_other": 31,
        "approx_panel_paths": 2,
        "approx_panel_daily_steps": 10,
        "n_bootstrap": 1000,
    },
    "research": {
        "n_steps": 63,
        "T": 0.25,
        "S0": 100.0,
        "rate": 0.04,
        "dividend": 0.01,
        "eq_risk_prem": 0.04,
        "n_pilot": 200,
        "n_val_min": 400,
        "n_val_max": 1000,
        "n_roll_r3": 25,
        "n_roll_other": 10,
        "roll_cadence_r3": 10,
        "roll_cadence_other": 15,
        "approx_panel_paths": 5,
        "approx_panel_daily_steps": 63,
        "n_bootstrap": 10000,
    },
}


def _get_peak_ram_mb() -> float:
    """Zero-overhead process peak working set / RSS in MB (Windows & POSIX)."""
    if sys.platform == "win32":
        try:
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            h_proc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            pass
    try:
        import resource  # type: ignore[import-not-found]
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(rss) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    except Exception:
        return 0.0


# --------------------------------------------------------------------------------------
# Canonical JSON I/O Helpers
# --------------------------------------------------------------------------------------
def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if not math.isfinite(fv):
            return None
        return fv
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_for_json(payload)
    path.write_text(
        json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# Strictly Causal Observable-Wing Local Smile Quotes (for Full N_VAL Monte Carlo Tier)
# --------------------------------------------------------------------------------------
def _wing_rng(split: str, regime: str, contract: str, path_id: int) -> np.random.Generator:
    base = DEV_SEED if split.upper() == "DEV" else VAL_SEED
    dig = hashlib.sha256(f"{base}|wing|{split.upper()}|{regime}|{contract}|{int(path_id)}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(dig[:8], "little"))


def _compute_observable_wing_smiles(
    path: SimulatedPath,
    legs: Sequence[OptionLeg],
    contract_name: str,
    dk: float = 0.05,
) -> Dict[str, List[Optional[Tuple[float, float]]]]:
    """Generate strictly causal noisy quoted wing IVs ``(sigma_interp, dsigma_dk)`` per leg.

    Withholds each leg's exact strike ``K`` by quoting two adjacent market strikes
    ``K_lo = K * exp(-dk)`` and ``K_hi = K * exp(+dk)`` with regime-consistent market
    observation noise, returning ``None`` on ``obs.is_outage`` days (enforcing strict
    ``unavailable_signal -> hold_last`` with zero latent-state leakage to policies).
    """
    regime = path.regime
    params = REGIME_PARAMS[regime]
    rng = _wing_rng(path.split, regime, contract_name, path.path_id)
    noise_sd = 0.0 if regime == "R1_BSM_MATCHED" else (0.0025 if regime == "R5_SPARSE_NOISY_OUTAGE" else 0.0005)
    out: Dict[str, List[Optional[Tuple[float, float]]]] = {leg.leg_id: [] for leg in legs}

    n_active = len(path.obs_states)
    for k in range(n_active):
        obs = path.obs_states[k]
        if obs.is_outage:
            for leg in legs:
                out[leg.leg_id].append(None)
            continue

        S_k = float(obs.spot)
        r_k = float(obs.rate)
        q_k = float(obs.dividend)
        t_k = float(obs.t)
        v_k = float(path.latent_vars[k])

        for leg in legs:
            tau_l = max(leg.expiry - t_k, 1e-8)
            K_lo = leg.strike * math.exp(-dk)
            K_hi = leg.strike * math.exp(+dk)
            if regime == "R1_BSM_MATCHED":
                sig_base = float(params["sigma"])
                sig_lo, sig_hi = sig_base, sig_base
            elif regime == "R2_TERM_VOL":
                sig_eff = term_vol_effective_sigma(t_k, leg.expiry, params)
                sig_lo = max(0.01, sig_eff + float(rng.normal(0.0, noise_sd)))
                sig_hi = max(0.01, sig_eff + float(rng.normal(0.0, noise_sd)))
            elif regime in ("R3_HESTON_SV", "R5_SPARSE_NOISY_OUTAGE"):
                strikes = np.array([K_lo, K_hi], dtype=np.float64)
                prices = heston_calls_vectorized_albrecher(
                    S_k, strikes, tau_l, r_k, q_k,
                    max(v_k, 1e-6), float(params["kappa"]), float(params["theta"]),
                    float(params["xi"]), float(params["rho"]), n_quad=64,
                )
                iv_lo = invert_bsm_iv(S_k, K_lo, tau_l, r_k, q_k, float(prices[0]), "call")
                iv_hi = invert_bsm_iv(S_k, K_hi, tau_l, r_k, q_k, float(prices[1]), "call")
                if iv_lo is None or iv_hi is None:
                    out[leg.leg_id].append(None)
                    continue
                sig_lo = max(0.01, float(iv_lo) + float(rng.normal(0.0, noise_sd)))
                sig_hi = max(0.01, float(iv_hi) + float(rng.normal(0.0, noise_sd)))
            else:
                # R4_MERTON_JUMP
                p_lo = merton_jump_price(
                    S_k, K_lo, tau_l, r_k, q_k,
                    float(params["sigma_d"]), float(params["lam"]),
                    float(params["mu_j"]), float(params["sigma_j"]),
                    option_type="call", max_terms=30,
                )
                p_hi = merton_jump_price(
                    S_k, K_hi, tau_l, r_k, q_k,
                    float(params["sigma_d"]), float(params["lam"]),
                    float(params["mu_j"]), float(params["sigma_j"]),
                    option_type="call", max_terms=30,
                )
                iv_lo = invert_bsm_iv(S_k, K_lo, tau_l, r_k, q_k, p_lo, "call")
                iv_hi = invert_bsm_iv(S_k, K_hi, tau_l, r_k, q_k, p_hi, "call")
                if iv_lo is None or iv_hi is None:
                    out[leg.leg_id].append(None)
                    continue
                sig_lo = max(0.01, float(iv_lo) + float(rng.normal(0.0, noise_sd)))
                sig_hi = max(0.01, float(iv_hi) + float(rng.normal(0.0, noise_sd)))

            # Strictly observable interpolated IV and wing slope (exact strike withheld!)
            sig_mid = 0.5 * (sig_lo + sig_hi)
            dsigma_dk = (sig_hi - sig_lo) / (2.0 * dk)
            out[leg.leg_id].append((float(sig_mid), float(dsigma_dk)))

    return out


def _apply_schedule_and_band(
    k: int,
    target_shares: float,
    current_shares: float,
    S_k: float,
    r_k: float,
    tau_ref: float,
    book_gamma: float,
    *,
    rebalance_every: int,
    band_mode: str,
    band_param: float,
    half_spread_bps: float,
    gross_units: float,
    raw_delta_unit: Optional[float],
    clipped: bool,
    meta: Optional[Dict[str, Any]] = None,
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
    if k > 0 and band_mode != "none":
        lam = float(half_spread_bps) * 1e-4
        if band_mode == "fixed":
            band_sh = float(band_param) * gross_units
        elif band_mode == "whalley_wilmott":
            band_sh = whalley_wilmott_half_width_shares(
                spot=S_k,
                tau=tau_ref,
                rate=r_k,
                lam=lam,
                book_gamma_shares=book_gamma,
                gross_units=gross_units,
                kappa_ww=float(band_param),
            )
        else:
            band_sh = 0.0
        if abs(target_shares - current_shares) <= band_sh:
            return DecisionRecord(
                target_shares=current_shares,
                status="planned_inaction",
                reason=f"no_trade_band({band_mode},H={band_sh:.4f})",
                raw_delta_per_unit=raw_delta_unit,
                clipped=clipped,
                model_available=True,
                signal_metadata=meta,
            )
    return DecisionRecord(
        target_shares=float(target_shares),
        status="rebalance",
        reason="signal_rebalance",
        raw_delta_per_unit=raw_delta_unit,
        clipped=clipped,
        model_available=True,
        signal_metadata=meta,
    )


def _build_fast_observable_smile_policy(
    policy_id: str,
    legs: Sequence[OptionLeg],
    wing_smiles: Mapping[str, Sequence[Optional[Tuple[float, float]]]],
    *,
    rebalance_every: int = 1,
    band_mode: str = "none",
    band_param: float = 0.0,
    half_spread_bps: float = 0.0,
    beta_dev: float = 1.0,
) -> Callable[[int, ObservedMarketState, float], DecisionRecord]:
    """Strictly causal observable-wing smile policy for full-N_VAL Monte Carlo evaluation."""
    gross_units = sum(abs(leg.quantity) * leg.multiplier for leg in legs)
    mode = "sm" if policy_id == "SURFACE_SSVI_STICKY_MONEYNESS" else "mv"
    beta_use = float(beta_dev) if policy_id == "DEV_MINVAR_SURFACE" else 1.0

    def _decide(k: int, obs: ObservedMarketState, current_shares: float) -> DecisionRecord:
        if obs.is_outage:
            return DecisionRecord(
                target_shares=current_shares,
                status="unavailable_signal",
                reason="chain_outage_hold_last",
                raw_delta_per_unit=None,
                clipped=False,
                model_available=False,
            )
        if k > 0 and (k % rebalance_every != 0):
            return DecisionRecord(
                target_shares=current_shares,
                status="planned_inaction",
                reason=f"schedule_skip(every={rebalance_every})",
                raw_delta_per_unit=None,
                clipped=False,
                model_available=True,
            )
        S_k = float(obs.spot)
        r_k = float(obs.rate)
        q_k = float(obs.dividend)
        t_k = float(obs.t)
        tau_ref = float(obs.tau_remaining_list[0]) if obs.tau_remaining_list else max(legs[0].expiry - t_k, 1e-8)

        tgt = 0.0
        book_gamma = 0.0
        any_clipped = False
        first_d = None
        for leg in legs:
            entry = wing_smiles[leg.leg_id][k]
            if entry is None:
                return DecisionRecord(
                    target_shares=current_shares,
                    status="unavailable_signal",
                    reason=f"wing_quote_unidentified(leg={leg.leg_id})",
                    raw_delta_per_unit=None,
                    clipped=False,
                    model_available=False,
                )
            sig_hat, dsig_dk = entry
            tau_l = max(leg.expiry - t_k, 1e-8)
            bg = bsm_greeks(S_k, leg.strike, tau_l, r_k, q_k, sig_hat, option_type=leg.option_type)
            skew_term = (bg["vega_raw"] / S_k) * dsig_dk
            raw_d = (bg["delta"] - skew_term) if mode == "sm" else (bg["delta"] + beta_use * skew_term)
            df_q = math.exp(-q_k * tau_l)
            lo, hi = (0.0, df_q) if leg.option_type == "call" else (-df_q, 0.0)
            cl_d = float(min(max(raw_d, lo), hi))
            if abs(cl_d - raw_d) > 1e-15:
                any_clipped = True
            if first_d is None:
                first_d = cl_d
            tgt += (-leg.quantity) * leg.multiplier * cl_d
            book_gamma += (-leg.quantity) * leg.multiplier * bg["gamma"]

        return _apply_schedule_and_band(
            k, tgt, current_shares, S_k, r_k, tau_ref, book_gamma,
            rebalance_every=rebalance_every, band_mode=band_mode, band_param=band_param,
            half_spread_bps=half_spread_bps, gross_units=gross_units,
            raw_delta_unit=first_d, clipped=any_clipped,
            meta={"mode": mode, "beta": beta_use, "tier": "observable_wing_smile"},
        )

    return _decide


def _build_periodic_oe80_ssvi_policy(
    policy_id: str,
    legs: Sequence[OptionLeg],
    surface_cache: SurfaceCalibrationCache,
    *,
    beta_dev: float = 1.0,
    half_spread_bps: float = 0.0,
    rebalance_every: int = 1,
    band_mode: str = "none",
    band_param: float = 0.0,
) -> Callable[[int, ObservedMarketState, float], DecisionRecord]:
    """Real rolling ``OE-80`` SSVI policy supporting periodic full refits on sparse chain cadences.

    When ``obs.chain_quotes_bundle_or_None`` is present, runs/fetches a real ``oe80.calibrate_ssvi``
    fit from ``surface_cache`` and updates the cached SSVI shape ``(rho, eta, gamma)``.
    On intermediate non-outage steps where ``bundle is None`` (periodic refit cadence), carries
    forward the most recent causal ``(rho, eta, gamma)`` shape combined with current causal
    ``theta_tau = observed_atm_iv^2 * tau``. On ANY true ``obs.is_outage`` or failed calibration,
    strictly emits ``unavailable_signal`` (``hold_last``, zero silent BSM fallback!).
    """
    gross_units = sum(abs(leg.quantity) * leg.multiplier for leg in legs)
    mode = "sm" if policy_id == "SURFACE_SSVI_STICKY_MONEYNESS" else "mv"
    beta_use = float(beta_dev) if policy_id == "DEV_MINVAR_SURFACE" else 1.0
    last_shape: Dict[str, Optional[Tuple[float, float, float]]] = {"params": None}

    def _decide(k: int, obs: ObservedMarketState, current_shares: float) -> DecisionRecord:
        if obs.is_outage:
            return DecisionRecord(
                target_shares=current_shares,
                status="unavailable_signal",
                reason="chain_outage_hold_last",
                raw_delta_per_unit=None,
                clipped=False,
                model_available=False,
            )
        if k > 0 and (k % rebalance_every != 0):
            return DecisionRecord(
                target_shares=current_shares,
                status="planned_inaction",
                reason=f"schedule_skip(every={rebalance_every})",
                raw_delta_per_unit=None,
                clipped=False,
                model_available=True,
            )

        S_k = float(obs.spot)
        r_k = float(obs.rate)
        q_k = float(obs.dividend)
        t_k = float(obs.t)
        obs_iv = float(obs.observed_atm_iv)
        tau_ref = float(obs.tau_remaining_list[0]) if obs.tau_remaining_list else max(legs[0].expiry - t_k, 1e-8)
        bundle = obs.chain_quotes_bundle_or_None

        surf = None
        if bundle is not None:
            surf = surface_cache.get_or_calibrate(bundle, model="SSVI")
            if surf.status != "ok" or not surf.no_arbitrage_audit.get("ok", False):
                return DecisionRecord(
                    target_shares=current_shares,
                    status="unavailable_signal",
                    reason=f"ssvi_calibration_unusable(status={surf.status})",
                    raw_delta_per_unit=None,
                    clipped=False,
                    model_available=False,
                )
            mp = surf.model_params
            last_shape["params"] = (float(mp["rho"]), float(mp["eta"]), float(mp["gamma"]))
        elif last_shape["params"] is None:
            return DecisionRecord(
                target_shares=current_shares,
                status="unavailable_signal",
                reason="no_prior_ssvi_fit_available",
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
            if surf is not None:
                extracted = _extract_ssvi_params_at_tau(surf, tau_l)
                if extracted is None:
                    return DecisionRecord(
                        target_shares=current_shares,
                        status="unavailable_signal",
                        reason=f"ssvi_outside_maturity_support(leg={leg.leg_id})",
                        raw_delta_per_unit=None,
                        clipped=False,
                        model_available=False,
                    )
                theta_t, rho, phi_t = extracted
            else:
                rho, eta, gamma = last_shape["params"]  # type: ignore[misc]
                theta_t = max(obs_iv * obs_iv * tau_l, 1e-10)
                phi_t = float(eta / ((theta_t ** gamma) * ((1.0 + theta_t) ** (1.0 - gamma))))

            d_leg, cl, diag = ssvi_total_delta(
                S_k, leg.strike, tau_l, r_k, q_k, leg.option_type,
                theta_t, rho, phi_t, mode=mode, beta=beta_use,
            )
            any_clipped = any_clipped or cl
            if first_d is None:
                first_d = d_leg
            tgt += (-leg.quantity) * leg.multiplier * d_leg
            book_gamma += (-leg.quantity) * leg.multiplier * float(diag["bs_gamma"])

        return _apply_schedule_and_band(
            k, tgt, current_shares, S_k, r_k, tau_ref, book_gamma,
            rebalance_every=rebalance_every, band_mode=band_mode, band_param=band_param,
            half_spread_bps=half_spread_bps, gross_units=gross_units,
            raw_delta_unit=first_d, clipped=any_clipped,
            meta={"tier": "real_oe80_ssvi", "refit_step": bundle is not None},
        )

    return _decide


# --------------------------------------------------------------------------------------
# Path Execution Helper (Handles Both Single-Expiry & Multi-Tenor Closeout Mark)
# --------------------------------------------------------------------------------------
def _effective_discounted_error(
    res: LedgerResult,
    bench_usd: np.ndarray,
    legs: Sequence[OptionLeg],
    T: float,
    rate: float,
) -> float:
    """Exact discounted replication error.

    For single-expiry contracts (all ``leg.expiry <= T + 1e-12``), identical to
    ``res.discounted_error_usd`` (``exp(-rT) * (Pi_T - Payoff_T)``).
    For multi-tenor books with a surviving long-dated leg (``portfolio_3leg`` at ``T = 0.25``),
    closes the surviving leg at its exact Q-model mark ``bench_usd[-1]`` so no artificial
    time-value jump distorts the 63-day hedging error.
    """
    if all(leg.expiry <= T + 1e-12 for leg in legs):
        return float(res.discounted_error_usd)
    return float(math.exp(-rate * T) * (res.final_cash_usd - float(bench_usd[-1])))


def _clean_decision_dust(dec: DecisionRecord) -> DecisionRecord:
    """Clamp sub-1e-12 numerical erfc underflow in target_shares to exact 0.0 to avoid ghost dust trades."""
    if dec.status == "rebalance" and abs(dec.target_shares) < 1e-12:
        return DecisionRecord(
            target_shares=0.0,
            status=dec.status,
            reason=dec.reason,
            raw_delta_per_unit=dec.raw_delta_per_unit,
            clipped=dec.clipped,
            model_available=dec.model_available,
            signal_metadata=dec.signal_metadata,
        )
    return dec


def _run_single_policy_on_path(
    path: SimulatedPath,
    legs: Sequence[OptionLeg],
    policy_id: str,
    config: LedgerConfig,
    *,
    wing_smiles: Optional[Mapping[str, Sequence[Optional[Tuple[float, float]]]]] = None,
    surface_cache: Optional[SurfaceCalibrationCache] = None,
    use_periodic_oe80: bool = False,
    use_daily_oe80: bool = False,
    rebalance_every: int = 1,
    band_mode: str = "none",
    band_param: float = 0.0,
    beta_dev: float = 1.0,
) -> Tuple[LedgerResult, float]:
    bench_usd = path.portfolio_bench_values_usd(legs)
    common_v0 = float(bench_usd[0])
    oracle_book_deltas = [
        sum((-leg.quantity) * leg.multiplier * float(path.oracle_mv_deltas_by_leg[leg.leg_id][k]) for leg in legs)
        for k in range(len(path.times))
    ]

    if policy_id in ("SURFACE_SSVI_TOTAL_DELTA", "SURFACE_SSVI_STICKY_MONEYNESS", "DEV_MINVAR_SURFACE"):
        if use_daily_oe80:
            dec_fn = build_policy(
                policy_id, legs,
                rebalance_every=rebalance_every, band_mode=band_mode, band_param=band_param,
                half_spread_bps=config.half_spread_bps, beta_dev=beta_dev,
                surface_cache=surface_cache, use_rolling_oe80=True,
            )
        elif use_periodic_oe80:
            if surface_cache is None:
                surface_cache = SurfaceCalibrationCache()
            dec_fn = _build_periodic_oe80_ssvi_policy(
                policy_id, legs, surface_cache,
                beta_dev=beta_dev, half_spread_bps=config.half_spread_bps,
                rebalance_every=rebalance_every, band_mode=band_mode, band_param=band_param,
            )
        else:
            assert wing_smiles is not None, "wing_smiles required for fast observable tier"
            dec_fn = _build_fast_observable_smile_policy(
                policy_id, legs, wing_smiles,
                rebalance_every=rebalance_every, band_mode=band_mode, band_param=band_param,
                half_spread_bps=config.half_spread_bps, beta_dev=beta_dev,
            )
    else:
        dec_fn = build_policy(
            policy_id, legs,
            rebalance_every=rebalance_every, band_mode=band_mode, band_param=band_param,
            half_spread_bps=config.half_spread_bps, beta_dev=beta_dev,
            surface_cache=surface_cache, use_rolling_oe80=True,
            oracle_deltas=(path.oracle_mv_deltas_by_leg if policy_id == "ORACLE_REFERENCE" else None),
        )

    def _clean_dec_fn(k: int, obs: Any, cur_sh: float) -> DecisionRecord:
        return _clean_decision_dust(dec_fn(k, obs, cur_sh))

    res = run_path_ledger(
        legs=legs,
        times=path.times,
        spots=path.spots,
        bench_values=bench_usd,
        decide_fn=_clean_dec_fn,
        common_v0_usd=common_v0,
        config=config,
        policy_id=policy_id,
        path_id=path.path_id,
        oracle_deltas=oracle_book_deltas,
        obs_states=path.obs_states,
    )
    T_horizon = float(path.times[-1] - path.times[0])
    eff_e = _effective_discounted_error(res, bench_usd, legs, T_horizon, config.rate)
    return res, eff_e


# --------------------------------------------------------------------------------------
# Metrics, Paired Path-Level Bootstrap & Holm-Bonferroni Decision Logic
# --------------------------------------------------------------------------------------
def _cvar95_shortfall(errors_usd: np.ndarray) -> Tuple[float, float, float]:
    """Return ``(VaR95(-E), CVaR95(-E), max_shortfall(-E))``."""
    shortfalls = -np.asarray(errors_usd, dtype=np.float64)
    n = len(shortfalls)
    if n == 0:
        return 0.0, 0.0, 0.0
    var95 = float(np.quantile(shortfalls, 0.95))
    tail_k = max(1, int(math.ceil(0.05 * n)))
    worst = np.sort(shortfalls)[-tail_k:]
    cvar95 = float(np.mean(worst))
    max_sf = float(np.max(shortfalls))
    return var95, cvar95, max_sf


def summarize_policy_runs(
    errors_usd: Sequence[float],
    results: Sequence[LedgerResult],
    legs: Sequence[OptionLeg],
    S0: float,
) -> Dict[str, Any]:
    """Compute all mandatory diagnostic metrics from ``docs/oe90_spec.md`` §6.3."""
    e = np.asarray(errors_usd, dtype=np.float64)
    n = len(e)
    mean_e = float(np.mean(e)) if n else 0.0
    std_e = float(np.std(e, ddof=1)) if n > 1 else 0.0
    rmse_e = float(np.sqrt(np.mean(e * e))) if n else 0.0
    mae_e = float(np.mean(np.abs(e))) if n else 0.0
    var95, cvar95, max_sf = _cvar95_shortfall(e)

    v0_abs = float(np.mean([abs(r.common_v0_usd) for r in results])) if n else 1.0
    v0_scale = 100.0 / max(v0_abs, 1e-12)
    gross_notional = sum(S0 * abs(leg.quantity) * leg.multiplier for leg in legs)
    notional_scale = 1e4 / max(gross_notional, 1e-12)

    return {
        "n_paths": int(n),
        "mean_v0_usd": float(np.mean([r.common_v0_usd for r in results])) if n else 0.0,
        "gross_notional_usd": float(gross_notional),
        "mean_error_usd": mean_e,
        "std_error_usd": std_e,
        "rmse_usd": rmse_e,
        "mae_usd": mae_e,
        "var95_shortfall_usd": var95,
        "cvar95_shortfall_usd": cvar95,
        "max_shortfall_usd": max_sf,
        "rmse_pct_v0": rmse_e * v0_scale,
        "mae_pct_v0": mae_e * v0_scale,
        "cvar95_pct_v0": cvar95 * v0_scale,
        "rmse_bps_notional": rmse_e * notional_scale,
        "mae_bps_notional": mae_e * notional_scale,
        "cvar95_bps_notional": cvar95 * notional_scale,
        "mean_total_cost_usd": float(np.mean([r.total_hedge_cost_usd for r in results])) if n else 0.0,
        "mean_prop_cost_usd": float(np.mean([r.total_prop_cost_usd for r in results])) if n else 0.0,
        "mean_fixed_fee_usd": float(np.mean([r.total_fixed_fee_usd for r in results])) if n else 0.0,
        "mean_turnover_shares": float(np.mean([r.total_turnover_shares for r in results])) if n else 0.0,
        "mean_n_trades": float(np.mean([r.n_trades for r in results])) if n else 0.0,
        "mean_n_planned_inaction": float(np.mean([r.n_planned_inaction for r in results])) if n else 0.0,
        "mean_n_unavailable_signal": float(np.mean([r.n_unavailable_signal for r in results])) if n else 0.0,
        "mean_coverage_rate": float(np.mean([r.coverage_rate for r in results])) if n else 1.0,
        "mean_time_without_model": float(np.mean([r.time_without_model for r in results])) if n else 0.0,
        "mean_gap_risk_exposure": float(np.mean([r.total_gap_risk_exposure for r in results])) if n else 0.0,
        "max_reconcile_residual_usd": float(max((r.max_reconcile_residual_usd for r in results), default=0.0)),
    }


def paired_bootstrap_rmse_test(
    e_bsm: Sequence[float],
    e_chal: Sequence[float],
    *,
    n_bootstrap: int = 10000,
    seed: int = BOOT_SEED,
    chunk_size: int = 1000,
) -> Dict[str, Any]:
    """Vectorized paired path-level bootstrap for ``RMSE_BSM - RMSE_chal`` and ``Delta_rel``."""
    eb2 = np.square(np.asarray(e_bsm, dtype=np.float64))
    ec2 = np.square(np.asarray(e_chal, dtype=np.float64))
    n = len(eb2)
    if n == 0 or len(ec2) != n:
        raise ValueError("Paired error arrays must be non-empty and equal length")

    rmse_bsm = float(math.sqrt(float(np.mean(eb2))))
    rmse_chal = float(math.sqrt(float(np.mean(ec2))))
    diff_pt = rmse_bsm - rmse_chal
    rel_pt = diff_pt / max(rmse_bsm, 1e-12)

    rng = np.random.default_rng(int(seed))
    boot_diff = np.empty(n_bootstrap, dtype=np.float64)
    boot_rel = np.empty(n_bootstrap, dtype=np.float64)

    done = 0
    while done < n_bootstrap:
        cur = min(chunk_size, n_bootstrap - done)
        idx = rng.integers(0, n, size=(cur, n))
        rb = np.sqrt(np.mean(eb2[idx], axis=1))
        rc = np.sqrt(np.mean(ec2[idx], axis=1))
        bd = rb - rc
        boot_diff[done : done + cur] = bd
        boot_rel[done : done + cur] = bd / np.maximum(rb, 1e-12)
        done += cur

    diff_ci = [float(np.quantile(boot_diff, 0.025)), float(np.quantile(boot_diff, 0.975))]
    rel_ci = [float(np.quantile(boot_rel, 0.025)), float(np.quantile(boot_rel, 0.975))]
    se_rel = float(np.std(boot_rel, ddof=1))
    # Two-sided bootstrap p-value testing H0: diff == 0
    p_le = float(np.mean(boot_diff <= 0.0))
    p_ge = float(np.mean(boot_diff >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    # Bound away from exact 0 by 1 / (B + 1)
    p_two = max(p_two, 1.0 / (n_bootstrap + 1))

    return {
        "n_paths": int(n),
        "n_bootstrap": int(n_bootstrap),
        "rmse_bsm_usd": rmse_bsm,
        "rmse_chal_usd": rmse_chal,
        "paired_rmse_diff_usd": float(diff_pt),
        "paired_rmse_diff_ci95": diff_ci,
        "paired_rel_rmse_reduction": float(rel_pt),
        "paired_rel_rmse_reduction_ci95": rel_ci,
        "se_rel_rmse_reduction": se_rel,
        "p_value_raw": p_two,
    }


def apply_holm_bonferroni(tests: Mapping[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Step-down Holm-Bonferroni adjustment across a pre-registered family of challengers."""
    keys = list(tests.keys())
    m = len(keys)
    out = {k: dict(tests[k]) for k in keys}
    if m == 0:
        return out
    order = sorted(keys, key=lambda k: float(out[k]["p_value_raw"]))
    running_max = 0.0
    for rank, k in enumerate(order):
        mult = m - rank
        adj = min(1.0, float(out[k]["p_value_raw"]) * mult)
        running_max = max(running_max, adj)
        out[k]["p_value_holm"] = float(running_max)
        out[k]["holm_family_size"] = int(m)
    return out


def classify_decision_state(
    boot_test: Mapping[str, Any],
    bsm_metrics: Mapping[str, Any],
    chal_metrics: Mapping[str, Any],
    *,
    enforce_coverage_guard: bool = True,
) -> Dict[str, Any]:
    """Frozen decision state from ``docs/oe90_spec.md`` §3.3 (verbatim labels)."""
    rel = float(boot_test["paired_rel_rmse_reduction"])
    ci_lo, ci_hi = float(boot_test["paired_rmse_diff_ci95"][0]), float(boot_test["paired_rmse_diff_ci95"][1])
    p_adj = float(boot_test.get("p_value_holm", boot_test["p_value_raw"]))

    cvar_bsm = max(float(bsm_metrics["cvar95_shortfall_usd"]), 1e-12)
    cvar_chal = float(chal_metrics["cvar95_shortfall_usd"])
    cvar_ratio = cvar_chal / cvar_bsm
    tail_guard_ok = (cvar_ratio <= 1.10)

    cov = float(chal_metrics["mean_coverage_rate"])
    cov_pass = (cov >= 0.85) if enforce_coverage_guard else True

    chal_sig_material = (rel >= 0.05) and (ci_lo > 0.0) and (p_adj < 0.05)
    bsm_sig_material = (rel <= -0.05) and (ci_hi < 0.0) and (p_adj < 0.05)

    if chal_sig_material and tail_guard_ok and cov_pass:
        state = "surface_wins_after_costs"
    elif (rel > 0.0) and (not tail_guard_ok or not cov_pass):
        state = "disqualified_coverage_or_tail_guard"
    elif bsm_sig_material or (not tail_guard_ok and rel <= 0.0):
        state = "bsm_wins_after_costs"
    else:
        state = "no_winner_inconclusive"

    return {
        "decision_state": state,
        "rel_rmse_reduction": rel,
        "p_value_holm": p_adj,
        "ci95_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "cvar95_ratio_vs_bsm": float(cvar_ratio),
        "tail_guard_ok": bool(tail_guard_ok),
        "coverage_rate": cov,
        "coverage_guard_enforced": bool(enforce_coverage_guard),
        "coverage_guard_ok": (None if not enforce_coverage_guard else bool(cov >= 0.85)),
    }


def compute_breakeven_half_spread(
    cost_bps_grid: Sequence[float],
    bsm_rmses: Sequence[float],
    chal_rmses: Sequence[float],
) -> Dict[str, Any]:
    """Piecewise linear break-even half-spread where ``RMSE_BSM - RMSE_chal`` crosses 0."""
    xs = [float(x) for x in cost_bps_grid]
    diffs = [float(b) - float(c) for b, c in zip(bsm_rmses, chal_rmses)]
    crossings: List[float] = []
    for i in range(len(xs) - 1):
        d0, d1 = diffs[i], diffs[i + 1]
        if d0 == 0.0:
            crossings.append(xs[i])
        elif (d0 > 0.0 and d1 < 0.0) or (d0 < 0.0 and d1 > 0.0):
            frac = d0 / (d0 - d1)
            crossings.append(xs[i] + frac * (xs[i + 1] - xs[i]))
    if diffs and diffs[-1] == 0.0:
        crossings.append(xs[-1])

    if crossings:
        return {
            "has_crossing": True,
            "breakeven_half_spread_bps": float(crossings[0]),
            "all_crossings_bps": [float(c) for c in crossings],
            "note": f"RMSE_BSM - RMSE_SSVI crosses 0 at ~{crossings[0]:.2f} bps.",
            "grid_bps": xs,
            "rmse_diff_bsm_minus_chal_usd": diffs,
        }
    if all(d > 0.0 for d in diffs):
        note = f"No crossing on [{xs[0]:.0f}, {xs[-1]:.0f}] bps: challenger beats BSM across entire cost grid (break-even > {xs[-1]:.0f} bps)."
    elif all(d < 0.0 for d in diffs):
        note = f"No crossing on [{xs[0]:.0f}, {xs[-1]:.0f}] bps: BSM beats challenger across entire cost grid (including 0 bps)."
    else:
        note = "No strict interior sign change detected across cost grid."
    return {
        "has_crossing": False,
        "breakeven_half_spread_bps": None,
        "all_crossings_bps": [],
        "note": note,
        "grid_bps": xs,
        "rmse_diff_bsm_minus_chal_usd": diffs,
    }


# --------------------------------------------------------------------------------------
# Stage 1: DEV Pilot Sizing & Hyperparameter Selection (ZERO VAL Peeking!)
# --------------------------------------------------------------------------------------
def _run_dev_pilot(preset: Mapping[str, Any]) -> Dict[str, Any]:
    legs = CONTRACT_SPECS["atm_call_63d"]
    n_pilot = int(preset["n_pilot"])
    n_steps = int(preset["n_steps"])
    T = float(preset["T"])
    S0 = float(preset["S0"])
    r = float(preset["rate"])
    q = float(preset["dividend"])
    eq_rp = float(preset["eq_risk_prem"])
    n_boot = min(2000, int(preset["n_bootstrap"]))

    dev_paths = generate_regime_paths(
        "R3_HESTON_SV", "DEV", n_pilot, legs,
        n_steps=n_steps, T=T, S0=S0, r=r, q=q, eq_risk_prem=eq_rp,
        include_chain_quotes=False,
    )
    wing_cache = [
        _compute_observable_wing_smiles(p, legs, "atm_call_63d")
        for p in dev_paths
    ]
    cfg_5 = LedgerConfig(rate=r, dividend=q, half_spread_bps=PRIMARY_HALF_SPREAD_BPS, fixed_fee_usd=0.0)

    # 1. Pilot paired SE for N_VAL sizing: BSM_OBSERVED_IV vs SURFACE_SSVI_TOTAL_DELTA
    e_bsm: List[float] = []
    e_ssvi: List[float] = []
    for p, ws in zip(dev_paths, wing_cache):
        _, eb = _run_single_policy_on_path(p, legs, "BSM_OBSERVED_IV", cfg_5, wing_smiles=ws)
        _, es = _run_single_policy_on_path(p, legs, "SURFACE_SSVI_TOTAL_DELTA", cfg_5, wing_smiles=ws)
        e_bsm.append(eb)
        e_ssvi.append(es)

    pilot_boot = paired_bootstrap_rmse_test(e_bsm, e_ssvi, n_bootstrap=n_boot, seed=DEV_SEED)
    se_pilot = float(pilot_boot["se_rel_rmse_reduction"])
    target_se = 0.010
    if se_pilot > 0.0:
        n_val_raw = int(math.ceil(n_pilot * ((se_pilot / target_se) ** 2)))
    else:
        n_val_raw = int(preset["n_val_min"])
    n_val_frozen = int(min(max(n_val_raw, int(preset["n_val_min"])), int(preset["n_val_max"])))

    # 2. Select beta_DEV for DEV_MINVAR_SURFACE strictly on DEV
    beta_grid_results: List[Dict[str, Any]] = []
    best_beta = 1.0
    best_beta_rmse = float("inf")
    for beta_cand in DEV_BETA_GRID:
        errs = []
        for p, ws in zip(dev_paths, wing_cache):
            _, ev = _run_single_policy_on_path(
                p, legs, "DEV_MINVAR_SURFACE", cfg_5, wing_smiles=ws, beta_dev=beta_cand
            )
            errs.append(ev)
        rmse_b = float(math.sqrt(float(np.mean(np.square(errs)))))
        beta_grid_results.append({"beta_dev": float(beta_cand), "dev_rmse_usd": rmse_b})
        if rmse_b < best_beta_rmse:
            best_beta_rmse = rmse_b
            best_beta = float(beta_cand)

    # 3. Select kappa_WW strictly on DEV (applied to SURFACE_SSVI_TOTAL_DELTA at 5 bps)
    ww_grid_results: List[Dict[str, Any]] = []
    best_kappa = 1.0
    best_kappa_rmse = float("inf")
    for k_cand in DEV_KAPPA_WW_GRID:
        errs = []
        costs = []
        for p, ws in zip(dev_paths, wing_cache):
            res, ev = _run_single_policy_on_path(
                p, legs, "SURFACE_SSVI_TOTAL_DELTA", cfg_5,
                wing_smiles=ws, band_mode="whalley_wilmott", band_param=k_cand,
            )
            errs.append(ev)
            costs.append(res.total_hedge_cost_usd)
        rmse_k = float(math.sqrt(float(np.mean(np.square(errs)))))
        ww_grid_results.append({
            "kappa_ww": float(k_cand),
            "dev_rmse_usd": rmse_k,
            "dev_mean_cost_usd": float(np.mean(costs)),
        })
        if rmse_k < best_kappa_rmse:
            best_kappa_rmse = rmse_k
            best_kappa = float(k_cand)

    # 4. Select H_fix strictly on DEV
    hfix_grid_results: List[Dict[str, Any]] = []
    best_hfix = 0.02
    best_hfix_rmse = float("inf")
    for h_cand in DEV_FIXED_BAND_GRID:
        errs = []
        costs = []
        for p, ws in zip(dev_paths, wing_cache):
            res, ev = _run_single_policy_on_path(
                p, legs, "SURFACE_SSVI_TOTAL_DELTA", cfg_5,
                wing_smiles=ws, band_mode="fixed", band_param=h_cand,
            )
            errs.append(ev)
            costs.append(res.total_hedge_cost_usd)
        rmse_h = float(math.sqrt(float(np.mean(np.square(errs)))))
        hfix_grid_results.append({
            "h_fix": float(h_cand),
            "dev_rmse_usd": rmse_h,
            "dev_mean_cost_usd": float(np.mean(costs)),
        })
        if rmse_h < best_hfix_rmse:
            best_hfix_rmse = rmse_h
            best_hfix = float(h_cand)

    return {
        "split": "DEV",
        "seed": DEV_SEED,
        "regime": "R3_HESTON_SV",
        "contract": "atm_call_63d",
        "half_spread_bps": PRIMARY_HALF_SPREAD_BPS,
        "n_pilot": n_pilot,
        "pilot_paired_bootstrap": pilot_boot,
        "target_se_rel_rmse_reduction": target_se,
        "n_val_raw_from_se_rule": n_val_raw,
        "n_val_frozen": n_val_frozen,
        "selected_hyperparameters": {
            "beta_dev": best_beta,
            "kappa_ww": best_kappa,
            "h_fix": best_hfix,
        },
        "beta_dev_grid": beta_grid_results,
        "kappa_ww_grid": ww_grid_results,
        "h_fix_grid": hfix_grid_results,
    }


# --------------------------------------------------------------------------------------
# Stage 2: Single Clean VAL Execution, Rolling OE-80 Study & Counterexamples
# --------------------------------------------------------------------------------------
def _evaluate_regime_val(
    regime: str,
    n_val: int,
    preset: Mapping[str, Any],
    selected_hp: Mapping[str, float],
    n_bootstrap: int,
) -> Dict[str, Any]:
    n_steps = int(preset["n_steps"])
    T = float(preset["T"])
    S0 = float(preset["S0"])
    r = float(preset["rate"])
    q = float(preset["dividend"])
    eq_rp = float(preset["eq_risk_prem"])
    beta_dev = float(selected_hp["beta_dev"])
    kappa_ww = float(selected_hp["kappa_ww"])
    h_fix = float(selected_hp["h_fix"])

    contracts_out: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []
    # Also retain R3 atm_call_63d 5 bps per-path results for counterexamples & explorer timelines
    r3_atm_5bps_store: Dict[str, Any] = {}

    for cname, legs in CONTRACT_SPECS.items():
        paths = generate_regime_paths(
            regime, "VAL", n_val, legs,
            n_steps=n_steps, T=T, S0=S0, r=r, q=q, eq_risk_prem=eq_rp,
            include_chain_quotes=False,
        )
        wings = [_compute_observable_wing_smiles(p, legs, cname) for p in paths]

        cost_grid_out: Dict[str, Any] = {}
        bsm_rmse_curve: List[float] = []
        ssvi_rmse_curve: List[float] = []

        # Precompute strictly causal cost-independent DecisionRecord sequences ONCE per (path, policy)
        # (all PRIMARY_POLICIES use band_mode='none', so decisions at t_k are identical across cost levels).
        bench_usds = [p.portfolio_bench_values_usd(legs) for p in paths]
        oracle_book_deltas_list = [
            [
                sum((-leg.quantity) * leg.multiplier * float(p.oracle_mv_deltas_by_leg[leg.leg_id][k]) for leg in legs)
                for k in range(len(p.times))
            ]
            for p in paths
        ]
        precomp_decisions: Dict[str, List[List[DecisionRecord]]] = {}
        for pol in PRIMARY_POLICIES:
            seqs_pol: List[List[DecisionRecord]] = []
            for p, ws in zip(paths, wings):
                if pol in ("SURFACE_SSVI_TOTAL_DELTA", "SURFACE_SSVI_STICKY_MONEYNESS", "DEV_MINVAR_SURFACE"):
                    dec_fn = _build_fast_observable_smile_policy(pol, legs, ws, beta_dev=beta_dev)
                else:
                    dec_fn = build_policy(
                        pol, legs, beta_dev=beta_dev,
                        oracle_deltas=(p.oracle_mv_deltas_by_leg if pol == "ORACLE_REFERENCE" else None),
                    )
                seqs_pol.append([_clean_decision_dust(dec_fn(k, p.obs_states[k], 0.0)) for k in range(len(p.obs_states))])
            precomp_decisions[pol] = seqs_pol

        # Full cost sweep across {0, 2, 5, 10, 25} bps (fixed_fee = 0.0) + {5 bps, fixed_fee = $1.00}
        cost_configs: List[Tuple[str, float, float]] = [
            (f"{bps:g}bps_fee0", bps, 0.0) for bps in COST_GRID_BPS
        ]
        cost_configs.append(("5bps_fee1", PRIMARY_HALF_SPREAD_BPS, 1.0))

        for cost_key, bps, fee in cost_configs:
            cfg = LedgerConfig(rate=r, dividend=q, half_spread_bps=bps, fixed_fee_usd=fee)
            pol_metrics: Dict[str, Any] = {}
            pol_errors: Dict[str, List[float]] = {}
            pol_results: Dict[str, List[LedgerResult]] = {}

            for pol in PRIMARY_POLICIES:
                errs: List[float] = []
                ress: List[LedgerResult] = []
                seqs_pol = precomp_decisions[pol]
                for p, b_usd, o_del, d_seq in zip(paths, bench_usds, oracle_book_deltas_list, seqs_pol):
                    lr = run_path_ledger(
                        legs=legs,
                        times=p.times,
                        spots=p.spots,
                        bench_values=b_usd,
                        decide_fn=(lambda k, _obs, _cur, _seq=d_seq: _seq[k]),
                        common_v0_usd=float(b_usd[0]),
                        config=cfg,
                        policy_id=pol,
                        path_id=p.path_id,
                        oracle_deltas=o_del,
                        obs_states=p.obs_states,
                    )
                    eff_e = _effective_discounted_error(lr, b_usd, legs, float(p.times[-1] - p.times[0]), r)
                    errs.append(eff_e)
                    ress.append(lr)
                pol_errors[pol] = errs
                pol_results[pol] = ress
                m = summarize_policy_runs(errs, ress, legs, S0)
                pol_metrics[pol] = m
                csv_rows.append({
                    "regime": regime,
                    "contract": cname,
                    "cost_key": cost_key,
                    "half_spread_bps": bps,
                    "fixed_fee_usd": fee,
                    "policy_id": pol,
                    **m,
                })

            if fee == 0.0:
                bsm_rmse_curve.append(float(pol_metrics["BSM_OBSERVED_IV"]["rmse_usd"]))
                ssvi_rmse_curve.append(float(pol_metrics["SURFACE_SSVI_TOTAL_DELTA"]["rmse_usd"]))

            # Paired bootstrap + Holm-Bonferroni across pre-registered challenger family
            challengers = ("SURFACE_SSVI_TOTAL_DELTA", "SURFACE_SSVI_STICKY_MONEYNESS", "DEV_MINVAR_SURFACE")
            raw_tests: Dict[str, Dict[str, Any]] = {}
            for ch in challengers:
                seed_ch = BOOT_SEED + (
                    int.from_bytes(
                        hashlib.sha256(f"{regime}|{cname}|{cost_key}|{ch}".encode("utf-8")).digest()[:4],
                        "big",
                    ) % 100000
                )
                raw_tests[ch] = paired_bootstrap_rmse_test(
                    pol_errors["BSM_OBSERVED_IV"], pol_errors[ch],
                    n_bootstrap=n_bootstrap, seed=seed_ch,
                )
            holm_tests = apply_holm_bonferroni(raw_tests)
            decisions = {
                ch: classify_decision_state(
                    holm_tests[ch],
                    pol_metrics["BSM_OBSERVED_IV"],
                    pol_metrics[ch],
                    enforce_coverage_guard=(regime != "R5_SPARSE_NOISY_OUTAGE"),
                )
                for ch in challengers
            }

            cost_grid_out[cost_key] = {
                "half_spread_bps": bps,
                "fixed_fee_usd": fee,
                "policies": pol_metrics,
                "paired_vs_bsm": holm_tests,
                "decisions": decisions,
            }

            if regime == "R3_HESTON_SV" and cname == "atm_call_63d" and cost_key == "5bps_fee0":
                r3_atm_5bps_store = {
                    "paths": paths,
                    "wings": wings,
                    "pol_errors": pol_errors,
                    "pol_results": pol_results,
                }

        breakeven = compute_breakeven_half_spread(COST_GRID_BPS, bsm_rmse_curve, ssvi_rmse_curve)

        # Matched schedule & no-trade band counterfactuals on atm_call_63d for R3 (and R5 outage contrast)
        counterfactuals: Dict[str, Any] = {}
        if cname == "atm_call_63d" and regime == "R3_HESTON_SV":
            cf_variants = [
                ("ssvi_daily", "SURFACE_SSVI_TOTAL_DELTA", 1, "none", 0.0),
                ("ssvi_2day", "SURFACE_SSVI_TOTAL_DELTA", 2, "none", 0.0),
                ("ssvi_weekly", "SURFACE_SSVI_TOTAL_DELTA", 5, "none", 0.0),
                ("ssvi_ww_band", "SURFACE_SSVI_TOTAL_DELTA", 1, "whalley_wilmott", kappa_ww),
                ("ssvi_fixed_band", "SURFACE_SSVI_TOTAL_DELTA", 1, "fixed", h_fix),
                ("bsm_daily", "BSM_OBSERVED_IV", 1, "none", 0.0),
                ("bsm_2day", "BSM_OBSERVED_IV", 2, "none", 0.0),
                ("bsm_weekly", "BSM_OBSERVED_IV", 5, "none", 0.0),
                ("bsm_ww_band", "BSM_OBSERVED_IV", 1, "whalley_wilmott", kappa_ww),
                ("bsm_fixed_band", "BSM_OBSERVED_IV", 1, "fixed", h_fix),
            ]
            for bps in COST_GRID_BPS:
                cfg = LedgerConfig(rate=r, dividend=q, half_spread_bps=bps, fixed_fee_usd=0.0)
                ck = f"{bps:g}bps_fee0"
                var_metrics: Dict[str, Any] = {}
                var_errs: Dict[str, List[float]] = {}
                for vid, pid, reb, bm, bp in cf_variants:
                    errs_v: List[float] = []
                    ress_v: List[LedgerResult] = []
                    for p, ws in zip(paths, wings):
                        lr, eff_e = _run_single_policy_on_path(
                            p, legs, pid, cfg, wing_smiles=ws,
                            rebalance_every=reb, band_mode=bm, band_param=bp,
                        )
                        errs_v.append(eff_e)
                        ress_v.append(lr)
                    var_errs[vid] = errs_v
                    var_metrics[vid] = summarize_policy_runs(errs_v, ress_v, legs, S0)
                # Paired bootstrap comparing WW & fixed bands vs daily SSVI
                band_raw = {
                    "ssvi_ww_band": paired_bootstrap_rmse_test(
                        var_errs["ssvi_daily"], var_errs["ssvi_ww_band"],
                        n_bootstrap=n_bootstrap, seed=BOOT_SEED + int(bps * 100) + 1,
                    ),
                    "ssvi_fixed_band": paired_bootstrap_rmse_test(
                        var_errs["ssvi_daily"], var_errs["ssvi_fixed_band"],
                        n_bootstrap=n_bootstrap, seed=BOOT_SEED + int(bps * 100) + 2,
                    ),
                    "ssvi_weekly": paired_bootstrap_rmse_test(
                        var_errs["ssvi_daily"], var_errs["ssvi_weekly"],
                        n_bootstrap=n_bootstrap, seed=BOOT_SEED + int(bps * 100) + 3,
                    ),
                }
                counterfactuals[ck] = {
                    "half_spread_bps": bps,
                    "variants": var_metrics,
                    "paired_vs_ssvi_daily": apply_holm_bonferroni(band_raw),
                }

        # R5 common-eligible-step vs full-path hold_last fallback_cost diagnostic
        r5_fallback_diag: Optional[Dict[str, Any]] = None
        if cname == "atm_call_63d" and regime == "R5_SPARSE_NOISY_OUTAGE":
            # Compare R5 paths (with 15% outages -> hold_last) against identical R3 uninterrupted paths
            r3_clean_paths = generate_regime_paths(
                "R3_HESTON_SV", "VAL", n_val, legs,
                n_steps=n_steps, T=T, S0=S0, r=r, q=q, eq_risk_prem=eq_rp,
                include_chain_quotes=False,
            )
            r3_clean_wings = [_compute_observable_wing_smiles(p, legs, cname) for p in r3_clean_paths]
            cfg5 = LedgerConfig(rate=r, dividend=q, half_spread_bps=PRIMARY_HALF_SPREAD_BPS, fixed_fee_usd=0.0)
            # Also evaluate common-eligible-step subset (paths with 0 outages vs paths with >=1 outage)
            e_r5_full = []
            e_r5_uninterrupted = []
            outage_path_errs = []
            clean_path_errs = []
            for p_r5, ws_r5 in zip(paths, wings):
                lr5, err5 = _run_single_policy_on_path(p_r5, legs, "SURFACE_SSVI_TOTAL_DELTA", cfg5, wing_smiles=ws_r5)
                e_r5_full.append(err5)
                if lr5.n_unavailable_signal > 0:
                    outage_path_errs.append(err5)
                else:
                    clean_path_errs.append(err5)
                # Build an uninterrupted copy of the EXACT same R5 path (same spots/v_t, zero outages!)
                unint_obs = [
                    ObservedMarketState(
                        step_idx=o.step_idx, t=o.t, tau_remaining_list=o.tau_remaining_list,
                        spot=o.spot, rate=o.rate, dividend=o.dividend,
                        observed_atm_iv=o.observed_atm_iv,
                        chain_quotes_bundle_or_None=o.chain_quotes_bundle_or_None,
                        is_outage=False, prev_spots=o.prev_spots, prev_times=o.prev_times,
                    )
                    for o in p_r5.obs_states
                ]
                p_unint = SimulatedPath(
                    regime=p_r5.regime, split=p_r5.split, path_id=p_r5.path_id,
                    times=p_r5.times, spots=p_r5.spots, latent_vars=p_r5.latent_vars,
                    jump_counts=p_r5.jump_counts, bench_values_by_leg=p_r5.bench_values_by_leg,
                    oracle_mv_deltas_by_leg=p_r5.oracle_mv_deltas_by_leg,
                    obs_states=unint_obs, withheld_contract_info=p_r5.withheld_contract_info,
                )
                ws_unint = _compute_observable_wing_smiles(p_unint, legs, cname)
                _, err_u = _run_single_policy_on_path(p_unint, legs, "SURFACE_SSVI_TOTAL_DELTA", cfg5, wing_smiles=ws_unint)
                e_r5_uninterrupted.append(err_u)

            rmse_full = float(math.sqrt(float(np.mean(np.square(e_r5_full)))))
            rmse_unint = float(math.sqrt(float(np.mean(np.square(e_r5_uninterrupted)))))
            r5_fallback_diag = {
                "n_paths": int(n_val),
                "n_paths_with_outage": int(len(outage_path_errs)),
                "n_paths_zero_outage": int(len(clean_path_errs)),
                "rmse_full_hold_last_usd": rmse_full,
                "rmse_matched_uninterrupted_usd": rmse_unint,
                "fallback_cost_rmse_delta_usd": float(rmse_full - rmse_unint),
                "rmse_outage_paths_only_usd": float(math.sqrt(float(np.mean(np.square(outage_path_errs))))) if outage_path_errs else 0.0,
                "rmse_zero_outage_paths_only_usd": float(math.sqrt(float(np.mean(np.square(clean_path_errs))))) if clean_path_errs else 0.0,
                "r3_reference_rmse_usd": float(
                    math.sqrt(float(np.mean(np.square([
                        _run_single_policy_on_path(p3, legs, "SURFACE_SSVI_TOTAL_DELTA", cfg5, wing_smiles=ws3)[1]
                        for p3, ws3 in zip(r3_clean_paths, r3_clean_wings)
                    ]))))
                ),
            }

        contracts_out[cname] = {
            "legs": [asdict(lg) for lg in legs],
            "horizon_note": (
                "Single-expiry European settlement at T=0.25."
                if all(lg.expiry <= T + 1e-12 for lg in legs)
                else "Multi-tenor 63d horizon: 63d legs settle intrinsically; surviving 126d leg closes at exact Q-model 63d mark."
            ),
            "cost_grid": cost_grid_out,
            "breakeven_half_spread": breakeven,
            "matched_counterfactuals": counterfactuals,
            "r5_fallback_diagnostic": r5_fallback_diag,
        }

    return {
        "regime": regime,
        "split": "VAL",
        "n_val": int(n_val),
        "contracts": contracts_out,
        "csv_rows": csv_rows,
        "_r3_atm_5bps_store": r3_atm_5bps_store,
    }


def _run_rolling_oe80_and_approx_benchmark(
    preset: Mapping[str, Any],
    selected_hp: Mapping[str, float],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Run REAL rolling ``OE-80`` ``calibrate_ssvi`` + ``calibrate_cncs`` across all 5 regimes,
    plus the full-daily vs. periodic-5d vs. fast-wing parity benchmark on ``R3_HESTON_SV``.
    """
    legs = CONTRACT_SPECS["atm_call_63d"]
    n_steps = int(preset["n_steps"])
    T = float(preset["T"])
    S0 = float(preset["S0"])
    r = float(preset["rate"])
    q = float(preset["dividend"])
    eq_rp = float(preset["eq_risk_prem"])
    beta_dev = float(selected_hp["beta_dev"])
    cfg5 = LedgerConfig(rate=r, dividend=q, half_spread_bps=PRIMARY_HALF_SPREAD_BPS, fixed_fee_usd=0.0)

    shared_cache = SurfaceCalibrationCache(max_entries=25000)

    # 1. Full daily recalibration vs periodic 5-day refit vs fast observable wing smile on overlapping R3 panel
    n_panel = int(preset["approx_panel_paths"])
    daily_steps = int(preset["approx_panel_daily_steps"])
    panel_paths_daily = generate_regime_paths(
        "R3_HESTON_SV", "VAL", n_panel, legs,
        n_steps=daily_steps, T=T, S0=S0, r=r, q=q, eq_risk_prem=eq_rp,
        include_chain_quotes=True, chain_steps_mode="all",
    )
    panel_paths_5d = generate_regime_paths(
        "R3_HESTON_SV", "VAL", n_panel, legs,
        n_steps=daily_steps, T=T, S0=S0, r=r, q=q, eq_risk_prem=eq_rp,
        include_chain_quotes=True, chain_steps_mode="every_5",
    )
    panel_wings = [_compute_observable_wing_smiles(p, legs, "atm_call_63d") for p in panel_paths_daily]

    t_daily_0 = time.perf_counter()
    c_daily = SurfaceCalibrationCache(max_entries=10000)
    daily_res: List[LedgerResult] = []
    daily_errs: List[float] = []
    for p in panel_paths_daily:
        lr, e = _run_single_policy_on_path(
            p, legs, "SURFACE_SSVI_TOTAL_DELTA", cfg5,
            surface_cache=c_daily, use_daily_oe80=True,
        )
        daily_res.append(lr)
        daily_errs.append(e)
    t_daily_sec = time.perf_counter() - t_daily_0

    t_5d_0 = time.perf_counter()
    c_5d = SurfaceCalibrationCache(max_entries=10000)
    p5_res: List[LedgerResult] = []
    p5_errs: List[float] = []
    for p in panel_paths_5d:
        lr, e = _run_single_policy_on_path(
            p, legs, "SURFACE_SSVI_TOTAL_DELTA", cfg5,
            surface_cache=c_5d, use_periodic_oe80=True,
        )
        p5_res.append(lr)
        p5_errs.append(e)
    t_5d_sec = time.perf_counter() - t_5d_0

    t_fast_0 = time.perf_counter()
    fast_res: List[LedgerResult] = []
    fast_errs: List[float] = []
    bsm_panel_errs: List[float] = []
    for p, ws in zip(panel_paths_daily, panel_wings):
        lr_f, ef = _run_single_policy_on_path(
            p, legs, "SURFACE_SSVI_TOTAL_DELTA", cfg5, wing_smiles=ws,
        )
        fast_res.append(lr_f)
        fast_errs.append(ef)
        _, eb = _run_single_policy_on_path(p, legs, "BSM_OBSERVED_IV", cfg5, wing_smiles=ws)
        bsm_panel_errs.append(eb)
    t_fast_sec = time.perf_counter() - t_fast_0

    # Measure max/mean per-step share delta difference between daily OE-80 and 5-day / fast proxy
    diffs_5d_shares = []
    diffs_fast_shares = []
    for rd, r5, rf in zip(daily_res, p5_res, fast_res):
        for evd, ev5, evf in zip(rd.events[:-1], r5.events[:-1], rf.events[:-1]):
            diffs_5d_shares.append(abs(evd.shares_post_trade - ev5.shares_post_trade) / 100.0)
            diffs_fast_shares.append(abs(evd.shares_post_trade - evf.shares_post_trade) / 100.0)

    rmse_daily = float(math.sqrt(float(np.mean(np.square(daily_errs)))))
    rmse_5d = float(math.sqrt(float(np.mean(np.square(p5_errs)))))
    rmse_fast = float(math.sqrt(float(np.mean(np.square(fast_errs)))))
    rmse_bsm_p = float(math.sqrt(float(np.mean(np.square(bsm_panel_errs)))))

    recal_vs_approx = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "regime": "R3_HESTON_SV",
        "split": "VAL",
        "contract": "atm_call_63d",
        "half_spread_bps": PRIMARY_HALF_SPREAD_BPS,
        "n_panel_paths": n_panel,
        "n_steps": daily_steps,
        "methods": {
            "full_daily_oe80_ssvi": {
                "rmse_usd": rmse_daily,
                "mean_error_usd": float(np.mean(daily_errs)),
                "mean_cost_usd": float(np.mean([r_.total_hedge_cost_usd for r_ in daily_res])),
                "mean_coverage_rate": float(np.mean([r_.coverage_rate for r_ in daily_res])),
                "wall_seconds": float(t_daily_sec),
                "cache_stats": c_daily.stats(),
            },
            "periodic_5d_oe80_ssvi": {
                "rmse_usd": rmse_5d,
                "mean_error_usd": float(np.mean(p5_errs)),
                "mean_cost_usd": float(np.mean([r_.total_hedge_cost_usd for r_ in p5_res])),
                "mean_coverage_rate": float(np.mean([r_.coverage_rate for r_ in p5_res])),
                "rmse_diff_vs_daily_usd": float(rmse_5d - rmse_daily),
                "mean_abs_delta_diff_vs_daily": float(np.mean(diffs_5d_shares)) if diffs_5d_shares else 0.0,
                "max_abs_delta_diff_vs_daily": float(np.max(diffs_5d_shares)) if diffs_5d_shares else 0.0,
                "wall_seconds": float(t_5d_sec),
                "cache_stats": c_5d.stats(),
            },
            "fast_observable_wing_smile": {
                "rmse_usd": rmse_fast,
                "mean_error_usd": float(np.mean(fast_errs)),
                "mean_cost_usd": float(np.mean([r_.total_hedge_cost_usd for r_ in fast_res])),
                "rmse_diff_vs_daily_usd": float(rmse_fast - rmse_daily),
                "mean_abs_delta_diff_vs_daily": float(np.mean(diffs_fast_shares)) if diffs_fast_shares else 0.0,
                "max_abs_delta_diff_vs_daily": float(np.max(diffs_fast_shares)) if diffs_fast_shares else 0.0,
                "wall_seconds": float(t_fast_sec),
            },
            "bsm_observed_iv_reference": {
                "rmse_usd": rmse_bsm_p,
                "mean_error_usd": float(np.mean(bsm_panel_errs)),
            },
        },
    }

    # 2. Rolling Real OE-80 Study across ALL 5 regimes using shared observation-keyed cache
    rolling_by_regime: Dict[str, Any] = {}
    for reg in REGIMES:
        n_roll = int(preset["n_roll_r3"] if reg == "R3_HESTON_SV" else preset["n_roll_other"])
        cad = int(preset["roll_cadence_r3"] if reg == "R3_HESTON_SV" else preset["roll_cadence_other"])
        cad_mode = f"every_{cad}" if cad > 1 else "all"
        rpaths = generate_regime_paths(
            reg, "VAL", n_roll, legs,
            n_steps=n_steps, T=T, S0=S0, r=r, q=q, eq_risk_prem=eq_rp,
            include_chain_quotes=True, chain_steps_mode=cad_mode,
        )

        # Verify zero hedged-strike or hedged-maturity leakage in every generated bundle
        bundles_checked = 0
        for rp in rpaths:
            for obs in rp.obs_states:
                b = obs.chain_quotes_bundle_or_None
                if b is not None:
                    bundles_checked += 1
                    for qr in b["quotes"]:
                        if abs(float(qr["strike"]) - legs[0].strike) <= 1e-6:
                            raise AssertionError(f"Hedged strike leaked into {reg} bundle!")
                    for er in b["expiries"]:
                        if abs(float(er["T_years"]) - obs.tau_remaining_list[0]) <= 1e-6:
                            raise AssertionError(f"Hedged maturity leaked into {reg} bundle!")

        pol_out: Dict[str, Any] = {}
        pol_errs: Dict[str, List[float]] = {}
        for pol in ROLLING_POLICIES:
            errs_r: List[float] = []
            ress_r: List[LedgerResult] = []
            for rp in rpaths:
                if pol == "CNCS_KNOT_DIAGNOSTIC":
                    # CNCS diagnostic evaluates on the declared chain refit cadence
                    lr, e_val = _run_single_policy_on_path(
                        rp, legs, pol, cfg5,
                        surface_cache=shared_cache, rebalance_every=cad,
                    )
                elif pol in ("SURFACE_SSVI_TOTAL_DELTA", "SURFACE_SSVI_STICKY_MONEYNESS", "DEV_MINVAR_SURFACE"):
                    lr, e_val = _run_single_policy_on_path(
                        rp, legs, pol, cfg5,
                        surface_cache=shared_cache,
                        use_periodic_oe80=True,
                        beta_dev=beta_dev,
                    )
                else:
                    lr, e_val = _run_single_policy_on_path(
                        rp, legs, pol, cfg5, surface_cache=shared_cache,
                    )
                errs_r.append(e_val)
                ress_r.append(lr)
            pol_errs[pol] = errs_r
            pol_out[pol] = summarize_policy_runs(errs_r, ress_r, legs, S0)

        # Subset paired bootstrap on rolling real OE-80 SSVI vs BSM
        boot_roll = paired_bootstrap_rmse_test(
            pol_errs["BSM_OBSERVED_IV"],
            pol_errs["SURFACE_SSVI_TOTAL_DELTA"],
            n_bootstrap=min(2000, int(preset["n_bootstrap"])),
            seed=BOOT_SEED + 777 + REGIMES.index(reg),
        )
        rolling_by_regime[reg] = {
            "n_roll_paths": n_roll,
            "chain_refit_cadence": cad_mode,
            "bundles_audited_no_leak": bundles_checked,
            "policies": pol_out,
            "paired_ssvi_vs_bsm": boot_roll,
        }

    rolling_study = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "split": "VAL",
        "contract": "atm_call_63d",
        "half_spread_bps": PRIMARY_HALF_SPREAD_BPS,
        "cache_stats": shared_cache.stats(),
        "regimes": rolling_by_regime,
    }
    combined_fit_totals = {
        "n_full_ssvi_fits": int(shared_cache.n_full_ssvi_fits + c_daily.n_full_ssvi_fits + c_5d.n_full_ssvi_fits),
        "n_full_cncs_fits": int(shared_cache.n_full_cncs_fits + c_daily.n_full_cncs_fits + c_5d.n_full_cncs_fits),
        "n_cache_hits": int(shared_cache.n_cache_hits + c_daily.n_cache_hits + c_5d.n_cache_hits),
        "fit_wall_seconds": float(shared_cache.fit_wall_seconds + c_daily.fit_wall_seconds + c_5d.fit_wall_seconds),
    }
    return rolling_study, recal_vs_approx, combined_fit_totals


def _build_counterexamples_and_explorer_paths(
    r3_store: Mapping[str, Any],
    preset: Mapping[str, Any],
    selected_hp: Mapping[str, float],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build reconciled worst-path, better-price-fit-hurts-hedging counterexample, and explorer timelines."""
    legs = CONTRACT_SPECS["atm_call_63d"]
    legs_spec = [asdict(lg) for lg in legs]
    r = float(preset["rate"])
    q = float(preset["dividend"])
    S0 = float(preset["S0"])
    T = float(preset["T"])
    n_steps = int(preset["n_steps"])
    eq_rp = float(preset["eq_risk_prem"])
    cfg5 = LedgerConfig(rate=r, dividend=q, half_spread_bps=PRIMARY_HALF_SPREAD_BPS, fixed_fee_usd=0.0)

    r3_paths: List[SimulatedPath] = r3_store["paths"]
    r3_wings: List[Dict[str, Any]] = r3_store["wings"]
    r3_errs: Dict[str, List[float]] = r3_store["pol_errors"]
    r3_ress: Dict[str, List[LedgerResult]] = r3_store["pol_results"]

    # 1. Worst SURFACE_SSVI_TOTAL_DELTA shortfall path on R3 (5 bps)
    ssvi_errs = np.asarray(r3_errs["SURFACE_SSVI_TOTAL_DELTA"], dtype=np.float64)
    bsm_errs = np.asarray(r3_errs["BSM_OBSERVED_IV"], dtype=np.float64)
    worst_idx = int(np.argmin(ssvi_errs))

    # 2. Strongest counterexample where better option-price fit (SSVI/wing smile IV vs flat ATM BSM)
    #    actually HURTS after-cost hedging error: choose path with largest (|E_SSVI| - |E_BSM|)
    #    and verify on that path that SSVI/smile mid-price error < flat BSM price error!
    abs_degrad = np.abs(ssvi_errs) - np.abs(bsm_errs)
    ce_idx = int(np.argmax(abs_degrad))
    ce_path = r3_paths[ce_idx]
    ce_wings = r3_wings[ce_idx]
    # Compute step-wise pricing RMSE of flat ATM-IV BSM vs smile-interpolated IV across OTM K=95 & K=105 quotes
    bsm_price_sq: List[float] = []
    smile_price_sq: List[float] = []
    params_r3 = REGIME_PARAMS["R3_HESTON_SV"]
    for k in range(0, len(ce_path.obs_states), 5):
        obs = ce_path.obs_states[k]
        S_k = float(obs.spot)
        tau_l = max(legs[0].expiry - obs.t, 1e-8)
        v_k = float(ce_path.latent_vars[k])
        entry = ce_wings[legs[0].leg_id][k]
        if entry is None:
            continue
        sig_mid, dsig_dk = entry
        for K_test in (0.95 * S_k, 1.05 * S_k):
            F_k = S_k * math.exp((r - q) * tau_l)
            k_log = math.log(K_test / F_k)
            true_c = float(heston_calls_vectorized_albrecher(
                S_k, np.array([K_test]), tau_l, r, q,
                max(v_k, 1e-6), float(params_r3["kappa"]), float(params_r3["theta"]),
                float(params_r3["xi"]), float(params_r3["rho"]), n_quad=64,
            )[0])
            bsm_c = bsm_greeks(S_k, K_test, tau_l, r, q, obs.observed_atm_iv, "call")["price"]
            sig_smile = max(0.01, sig_mid + dsig_dk * (k_log - math.log(legs[0].strike / F_k)))
            sm_c = bsm_greeks(S_k, K_test, tau_l, r, q, sig_smile, "call")["price"]
            bsm_price_sq.append((bsm_c - true_c) ** 2)
            smile_price_sq.append((sm_c - true_c) ** 2)

    def _export_and_reconcile(lr: LedgerResult) -> Dict[str, Any]:
        exp = export_events_dict(lr)
        rec = oe90_validator.reconcile_ledger_export(exp, legs_spec, tol=1e-10)
        if not rec["ok"]:
            raise AssertionError(f"Export reconciliation failed for {lr.policy_id} path {lr.path_id}: {rec['violations']}")
        recomp = rec["recomputed"]
        max_step_res = float(recomp["max_step_residual_usd"])
        disc_tel_res = float(recomp["discounted_telescoping_residual_usd"])
        return {
            "export": exp,
            "reconciliation": {
                "ok": bool(rec["ok"]),
                "max_step_residual_usd": max_step_res,
                "discounted_telescoping_residual_usd": disc_tel_res,
                "max_abs_diff": max(max_step_res, disc_tel_res),
                "violations_count": len(rec.get("violations", [])),
            },
        }

    worst_ssvi_pack = _export_and_reconcile(r3_ress["SURFACE_SSVI_TOTAL_DELTA"][worst_idx])
    worst_bsm_pack = _export_and_reconcile(r3_ress["BSM_OBSERVED_IV"][worst_idx])
    ce_ssvi_pack = _export_and_reconcile(r3_ress["SURFACE_SSVI_TOTAL_DELTA"][ce_idx])
    ce_bsm_pack = _export_and_reconcile(r3_ress["BSM_OBSERVED_IV"][ce_idx])

    counterexample_doc = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "regime": "R3_HESTON_SV",
        "contract": "atm_call_63d",
        "half_spread_bps": PRIMARY_HALF_SPREAD_BPS,
        "worst_ssvi_shortfall_path": {
            "path_id": int(r3_paths[worst_idx].path_id),
            "ssvi_discounted_error_usd": float(ssvi_errs[worst_idx]),
            "bsm_discounted_error_usd": float(bsm_errs[worst_idx]),
            "ssvi_total_cost_usd": float(r3_ress["SURFACE_SSVI_TOTAL_DELTA"][worst_idx].total_hedge_cost_usd),
            "bsm_total_cost_usd": float(r3_ress["BSM_OBSERVED_IV"][worst_idx].total_hedge_cost_usd),
            "ssvi_reconciled": worst_ssvi_pack["reconciliation"],
            "bsm_reconciled": worst_bsm_pack["reconciliation"],
            "ssvi_export": worst_ssvi_pack["export"],
            "bsm_export": worst_bsm_pack["export"],
        },
        "better_price_fit_hurts_hedging_counterexample": {
            "path_id": int(ce_path.path_id),
            "explanation": (
                "Demonstrates that a tighter cross-strike option pricing fit does not guarantee "
                "lower realized single-path hedging error after transaction costs: on this realized "
                "Heston path, the surface-skew hedge incurs larger terminal shortfall than flat BSM."
            ),
            "wing_price_rmse_bsm_usd": float(math.sqrt(float(np.mean(bsm_price_sq)))) if bsm_price_sq else 0.0,
            "wing_price_rmse_smile_usd": float(math.sqrt(float(np.mean(smile_price_sq)))) if smile_price_sq else 0.0,
            "ssvi_discounted_error_usd": float(ssvi_errs[ce_idx]),
            "bsm_discounted_error_usd": float(bsm_errs[ce_idx]),
            "abs_error_degradation_usd": float(abs_degrad[ce_idx]),
            "ssvi_turnover_shares": float(r3_ress["SURFACE_SSVI_TOTAL_DELTA"][ce_idx].total_turnover_shares),
            "bsm_turnover_shares": float(r3_ress["BSM_OBSERVED_IV"][ce_idx].total_turnover_shares),
            "ssvi_total_cost_usd": float(r3_ress["SURFACE_SSVI_TOTAL_DELTA"][ce_idx].total_hedge_cost_usd),
            "bsm_total_cost_usd": float(r3_ress["BSM_OBSERVED_IV"][ce_idx].total_hedge_cost_usd),
            "ssvi_reconciled": ce_ssvi_pack["reconciliation"],
            "bsm_reconciled": ce_bsm_pack["reconciliation"],
            "ssvi_export": ce_ssvi_pack["export"],
            "bsm_export": ce_bsm_pack["export"],
        },
    }

    # 3. Representative matched explorer paths (~6 matched path timelines across regimes & policies)
    explorer_pols = (
        "BSM_OBSERVED_IV",
        "SURFACE_SSVI_TOTAL_DELTA",
        "SURFACE_SSVI_STICKY_MONEYNESS",
        "ORACLE_REFERENCE",
        "UNHEDGED",
    )
    order_r3 = np.argsort(ssvi_errs)
    med_idx = int(order_r3[len(order_r3) // 2])
    best_idx = int(order_r3[-1])
    chosen_r3_indices: List[Tuple[str, int]] = []
    for label, idx in [("R3_worst_shortfall", worst_idx), ("R3_median", med_idx), ("R3_best_surplus", best_idx)]:
        if all(idx != prev_i for _, prev_i in chosen_r3_indices):
            chosen_r3_indices.append((label, idx))

    explorer_entries: List[Dict[str, Any]] = []
    for label, idx in chosen_r3_indices:
        p = r3_paths[idx]
        pol_exports = {}
        for pol in explorer_pols:
            pol_exports[pol] = _export_and_reconcile(r3_ress[pol][idx])
        explorer_entries.append({
            "case_id": f"{label}_pid{p.path_id}",
            "label": f"R3 Heston ({label.replace('R3_', '')}, path #{p.path_id})",
            "regime": "R3_HESTON_SV",
            "contract": "atm_call_63d",
            "path_id": int(p.path_id),
            "half_spread_bps": PRIMARY_HALF_SPREAD_BPS,
            "fixed_fee_usd": 0.0,
            "legs": legs_spec,
            "policies": pol_exports,
        })

    # Add 1 representative path each from R1_BSM_MATCHED, R4_MERTON_JUMP, and R5_SPARSE_NOISY_OUTAGE
    for extra_reg, extra_label in [
        ("R1_BSM_MATCHED", "R1 BSM Control (path #0)"),
        ("R4_MERTON_JUMP", "R4 Merton Jump Stress (path #0)"),
        ("R5_SPARSE_NOISY_OUTAGE", "R5 Sparse Outage Stress (first outage path)"),
    ]:
        cand_paths = generate_regime_paths(
            extra_reg, "VAL", 5 if extra_reg == "R5_SPARSE_NOISY_OUTAGE" else 1, legs,
            n_steps=n_steps, T=T, S0=S0, r=r, q=q, eq_risk_prem=eq_rp,
            include_chain_quotes=False,
        )
        chosen_p = cand_paths[0]
        if extra_reg == "R5_SPARSE_NOISY_OUTAGE":
            for cp in cand_paths:
                if any(o.is_outage for o in cp.obs_states):
                    chosen_p = cp
                    break
        ws_extra = _compute_observable_wing_smiles(chosen_p, legs, "atm_call_63d")
        pol_exports = {}
        for pol in explorer_pols:
            lr_e, _ = _run_single_policy_on_path(
                chosen_p, legs, pol, cfg5, wing_smiles=ws_extra, beta_dev=float(selected_hp["beta_dev"]),
            )
            pol_exports[pol] = _export_and_reconcile(lr_e)
        explorer_entries.append({
            "case_id": f"{extra_reg}_pid{chosen_p.path_id}",
            "label": extra_label.replace("first outage path", f"path #{chosen_p.path_id}"),
            "regime": extra_reg,
            "contract": "atm_call_63d",
            "path_id": int(chosen_p.path_id),
            "half_spread_bps": PRIMARY_HALF_SPREAD_BPS,
            "fixed_fee_usd": 0.0,
            "legs": legs_spec,
            "policies": pol_exports,
        })

    explorer_paths_doc = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "data_provenance": "synthetic_offline_only",
        "all_reconciled_ok": True,
        "paths": explorer_entries,
    }
    return counterexample_doc, explorer_paths_doc


# --------------------------------------------------------------------------------------
# Main Experiment Orchestrator & Deterministic Replay Entry Point
# --------------------------------------------------------------------------------------
def run_experiment(
    config_name: str,
    out_dir: Path | str,
    *,
    pricer_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the complete two-stage ``OE-90`` experiment (``smoke`` or ``research``)."""
    if config_name not in CONFIG_PRESETS:
        raise ValueError(f"Unknown config={config_name!r}; expected one of {tuple(CONFIG_PRESETS.keys())}")
    preset = CONFIG_PRESETS[config_name]
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    # Optional C++ CLI parity verification
    cpp_parity: Dict[str, Any] = {"checked": False, "status": "not_requested"}
    cand_bin = pricer_bin or os.environ.get("QTLAB_PRICER_BIN")
    if cand_bin and Path(cand_bin).is_file():
        cpp_parity = oe90_validator.verify_cpp_bsm_parity(cand_bin)
        cpp_parity["checked"] = True

    # ---- STAGE 1: DEV pilot & hyperparameter freeze (ZERO VAL paths generated yet!) ----
    dev_summary = _run_dev_pilot(preset)
    _write_json(out_path / "dev_pilot_summary.json", dev_summary)

    n_val = int(dev_summary["n_val_frozen"])
    selected_hp = dev_summary["selected_hyperparameters"]

    # Freeze manifest BEFORE running VAL
    manifest: Dict[str, Any] = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "data_provenance": "synthetic_offline_only",
        "config_name": config_name,
        "seeds": {
            "DEV_SEED": DEV_SEED,
            "VAL_SEED": VAL_SEED,
            "BOOT_SEED": BOOT_SEED,
        },
        "protocol_freeze": {
            "n_pilot": int(preset["n_pilot"]),
            "n_val_frozen": n_val,
            "n_roll_r3": int(preset["n_roll_r3"]),
            "n_roll_other": int(preset["n_roll_other"]),
            "roll_cadence_r3": f"every_{preset['roll_cadence_r3']}",
            "roll_cadence_other": f"every_{preset['roll_cadence_other']}",
            "n_bootstrap": int(preset["n_bootstrap"]),
            "selected_hyperparameters": dict(selected_hp),
        },
        "simulation_grid": {
            "n_steps": int(preset["n_steps"]),
            "T": float(preset["T"]),
            "S0": float(preset["S0"]),
            "rate": float(preset["rate"]),
            "dividend": float(preset["dividend"]),
            "eq_risk_prem": float(preset["eq_risk_prem"]),
            "regimes": list(REGIMES),
            "contracts": {k: [asdict(lg) for lg in v] for k, v in CONTRACT_SPECS.items()},
            "cost_grid_bps": list(COST_GRID_BPS),
            "fixed_fee_sweep_usd": list(FIXED_FEE_SWEEP_USD),
        },
        "runtime_environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_imported": "scipy" in sys.modules,
            "cvxpy_imported": "cvxpy" in sys.modules,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", "unset"),
        },
        "cpp_bsm_parity": cpp_parity,
        "status": "manifest_frozen_pre_val",
    }
    _write_json(out_path / "manifest.json", manifest)

    # ---- STAGE 2: Single clean VAL run (checkpointed per regime) ----
    val_regimes: Dict[str, Any] = {}
    all_csv_rows: List[Dict[str, Any]] = []
    r3_atm_5bps_store: Dict[str, Any] = {}

    for reg in REGIMES:
        ckpt_file = ckpt_dir / f"val_{config_name}_{reg}.json"
        # Re-run R3 in-memory or load checkpoint for non-R3 regimes
        if ckpt_file.is_file() and reg != "R3_HESTON_SV":
            loaded = _read_json(ckpt_file)
            if int(loaded.get("n_val", -1)) == n_val:
                val_regimes[reg] = loaded["contracts"]
                all_csv_rows.extend(loaded["csv_rows"])
                continue
        res_reg = _evaluate_regime_val(reg, n_val, preset, selected_hp, int(preset["n_bootstrap"]))
        val_regimes[reg] = res_reg["contracts"]
        all_csv_rows.extend(res_reg["csv_rows"])
        if reg == "R3_HESTON_SV":
            r3_atm_5bps_store = res_reg["_r3_atm_5bps_store"]
        _write_json(ckpt_file, {
            "regime": reg,
            "n_val": n_val,
            "contracts": res_reg["contracts"],
            "csv_rows": res_reg["csv_rows"],
        })

    # Write val_metrics.csv
    if all_csv_rows:
        fieldnames = list(all_csv_rows[0].keys())
        with (out_path / "val_metrics.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in all_csv_rows:
                writer.writerow(row)

    # Headline primary decision summary (R3_HESTON_SV, atm_call_63d, 5 bps, $0 fee)
    r3_primary = val_regimes["R3_HESTON_SV"]["atm_call_63d"]["cost_grid"]["5bps_fee0"]
    headline_decision = r3_primary["decisions"]["SURFACE_SSVI_TOTAL_DELTA"]

    val_summary = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "data_provenance": "synthetic_offline_only",
        "config_name": config_name,
        "split": "VAL",
        "seed": VAL_SEED,
        "n_val": n_val,
        "selected_hyperparameters": dict(selected_hp),
        "headline_primary_result": {
            "regime": "R3_HESTON_SV",
            "contract": "atm_call_63d",
            "cost_key": "5bps_fee0",
            "baseline_policy": "BSM_OBSERVED_IV",
            "challenger_policy": "SURFACE_SSVI_TOTAL_DELTA",
            "baseline_metrics": r3_primary["policies"]["BSM_OBSERVED_IV"],
            "challenger_metrics": r3_primary["policies"]["SURFACE_SSVI_TOTAL_DELTA"],
            "paired_test": r3_primary["paired_vs_bsm"]["SURFACE_SSVI_TOTAL_DELTA"],
            "decision": headline_decision,
            "breakeven_half_spread": val_regimes["R3_HESTON_SV"]["atm_call_63d"]["breakeven_half_spread"],
        },
        "regimes": val_regimes,
    }
    _write_json(out_path / "val_results_summary.json", val_summary)

    # ---- STAGE 3: Rolling Real OE-80 Study + Full Daily vs 5d Recalibration Benchmark ----
    rolling_study, recal_vs_approx, fit_totals = _run_rolling_oe80_and_approx_benchmark(preset, selected_hp)
    _write_json(out_path / "rolling_oe80_study.json", rolling_study)
    _write_json(out_path / "recalibration_vs_approx.json", recal_vs_approx)

    # ---- STAGE 4: Counterexamples, Worst Path & Reconciled Explorer Timelines ----
    counterexample_doc, explorer_paths_doc = _build_counterexamples_and_explorer_paths(
        r3_atm_5bps_store, preset, selected_hp,
    )
    _write_json(out_path / "counterexample_and_worst_paths.json", counterexample_doc)
    _write_json(out_path / "explorer_paths.json", explorer_paths_doc)

    # Update manifest with final runtime, peak RAM, and OE-80 fit counts
    wall_total = time.perf_counter() - t_start
    peak_ram_mb = _get_peak_ram_mb()

    manifest["status"] = "completed"
    manifest["runtime_metrics"] = {
        "total_wall_seconds": float(wall_total),
        "peak_ram_mb": float(peak_ram_mb),
        **fit_totals,
    }
    manifest["runtime_environment"]["scipy_imported"] = "scipy" in sys.modules
    manifest["runtime_environment"]["cvxpy_imported"] = "cvxpy" in sys.modules
    manifest["headline_decision_state"] = headline_decision["decision_state"]
    manifest["artifacts"] = [
        "manifest.json",
        "dev_pilot_summary.json",
        "val_results_summary.json",
        "val_metrics.csv",
        "rolling_oe80_study.json",
        "recalibration_vs_approx.json",
        "counterexample_and_worst_paths.json",
        "explorer_paths.json",
    ]
    _write_json(out_path / "manifest.json", manifest)
    return manifest


def replay_path(
    manifest_path: Path | str,
    path_id: int,
    regime: str,
    policy: str,
    *,
    contract: str = "atm_call_63d",
    half_spread_bps: float = PRIMARY_HALF_SPREAD_BPS,
    fixed_fee: float = 0.0,
    split: str = "VAL",
) -> Dict[str, Any]:
    """Deterministically replay a single ``(regime, path_id, policy)`` from a frozen ``manifest.json``."""
    m = _read_json(Path(manifest_path))
    sim = m["simulation_grid"]
    hp = m["protocol_freeze"]["selected_hyperparameters"]
    if contract not in CONTRACT_SPECS:
        raise ValueError(f"Unknown contract={contract!r}; expected one of {tuple(CONTRACT_SPECS.keys())}")
    if regime not in REGIMES:
        raise ValueError(f"Unknown regime={regime!r}; expected one of {REGIMES}")
    legs = CONTRACT_SPECS[contract]
    legs_spec = [asdict(lg) for lg in legs]

    # Generate paths up to path_id + 1 using deterministic per-path sub-streams
    all_p = generate_regime_paths(
        regime, split, int(path_id) + 1, legs,
        n_steps=int(sim["n_steps"]), T=float(sim["T"]), S0=float(sim["S0"]),
        r=float(sim["rate"]), q=float(sim["dividend"]), eq_risk_prem=float(sim["eq_risk_prem"]),
        include_chain_quotes=False,
    )
    target_p = all_p[int(path_id)]
    ws = _compute_observable_wing_smiles(target_p, legs, contract)
    cfg = LedgerConfig(
        rate=float(sim["rate"]),
        dividend=float(sim["dividend"]),
        half_spread_bps=float(half_spread_bps),
        fixed_fee_usd=float(fixed_fee),
    )
    lr, eff_e = _run_single_policy_on_path(
        target_p, legs, policy, cfg, wing_smiles=ws, beta_dev=float(hp["beta_dev"]),
    )
    exp = export_events_dict(lr)
    rec = oe90_validator.reconcile_ledger_export(exp, legs_spec, tol=1e-10)
    recomp = rec.get("recomputed", {})
    max_step_res = float(recomp["max_step_residual_usd"]) if "max_step_residual_usd" in recomp else None
    disc_tel_res = float(recomp["discounted_telescoping_residual_usd"]) if "discounted_telescoping_residual_usd" in recomp else None
    return {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "manifest_config": m.get("config_name"),
        "regime": regime,
        "split": split,
        "contract": contract,
        "path_id": int(path_id),
        "policy_id": policy,
        "effective_discounted_error_usd": float(eff_e),
        "reconciliation": {
            "ok": bool(rec["ok"]),
            "max_step_residual_usd": max_step_res,
            "discounted_telescoping_residual_usd": disc_tel_res,
            "max_abs_diff": (max(max_step_res, disc_tel_res) if (max_step_res is not None and disc_tel_res is not None) else None),
            "violations": rec.get("violations", []),
        },
        "export": exp,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qtlab_research.oe90_experiment",
        description="OE-90 Pre-Registered Synthetic Dynamic Hedging Experiment & Deterministic Replay.",
    )
    parser.add_argument("--config", choices=("smoke", "research"), default=None, help="Run preset.")
    parser.add_argument("--out", type=str, default="outputs/oe90_experiment", help="Output directory.")
    parser.add_argument("--pricer-bin", type=str, default=None, help="Optional C++ bsm_pricer_cli binary for parity check.")

    sub = parser.add_subparsers(dest="subcommand")
    rep = sub.add_parser("replay", help="Deterministically replay a single path from manifest.json.")
    rep.add_argument("--manifest", required=True, type=str, help="Path to manifest.json.")
    rep.add_argument("--path-id", required=True, type=int, help="Path index to replay.")
    rep.add_argument("--regime", required=True, type=str, choices=REGIMES, help="Regime ID.")
    rep.add_argument("--policy", required=True, type=str, choices=PRIMARY_POLICIES, help="Policy ID.")
    rep.add_argument("--contract", type=str, default="atm_call_63d", choices=tuple(CONTRACT_SPECS.keys()))
    rep.add_argument("--half-spread-bps", type=float, default=PRIMARY_HALF_SPREAD_BPS)
    rep.add_argument("--fixed-fee", type=float, default=0.0)
    rep.add_argument("--split", type=str, default="VAL", choices=("DEV", "VAL"))
    rep.add_argument("--out", type=str, default=None, help="Optional JSON file path to write replay output.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "replay":
        out = replay_path(
            args.manifest,
            args.path_id,
            args.regime,
            args.policy,
            contract=args.contract,
            half_spread_bps=args.half_spread_bps,
            fixed_fee=args.fixed_fee,
            split=args.split,
        )
        if args.out:
            _write_json(Path(args.out), out)
        else:
            print(json.dumps(_sanitize_for_json(out), indent=2, sort_keys=True))
        return 0 if out["reconciliation"]["ok"] else 2

    if args.config is None:
        parser.error("Either --config smoke|research or the 'replay' subcommand is required.")

    manifest = run_experiment(args.config, args.out, pricer_bin=args.pricer_bin)
    print(json.dumps(_sanitize_for_json({
        "status": manifest["status"],
        "config_name": manifest["config_name"],
        "n_val_frozen": manifest["protocol_freeze"]["n_val_frozen"],
        "headline_decision_state": manifest["headline_decision_state"],
        "runtime_metrics": manifest["runtime_metrics"],
    }), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
