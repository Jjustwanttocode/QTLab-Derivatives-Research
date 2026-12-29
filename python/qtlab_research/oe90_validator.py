"""OE-90 Independent Ledger Reconciler, Proof Verifier, Causality & Oracle Checks.

Pure NumPy + Python stdlib (zero external optimization dependencies, zero private paths).

Design principle:
  * All reconciliation math (cash carry, continuous-dividend share reinvestment,
    execution fills, proportional spread & fixed fees, expiry liquidation,
    contractual European payoff, discounted terminal error ``E``, and step-by-step
    telescoping residuals) and independent reference pricers (BSM, composite-Simpson
    and composite-trapezoidal Albrecher-Heston) are implemented from scratch here
    with ZERO imports of internal recursion helpers from ``oe90_ledger.py`` or
    ``oe90_dynamics.py``.
  * Public API symbols from ``oe90_ledger``, ``oe90_dynamics``, and ``oe90_policies``
    are imported lazily strictly inside the verification entry points that test them.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import math
import numbers
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_VALID_PRE_EXPIRY_STATUSES = frozenset({"rebalance", "planned_inaction", "unavailable_signal"})


# --------------------------------------------------------------------------------------
# Internal helpers (strictly standalone)
# --------------------------------------------------------------------------------------

def _is_finite_number(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float, numbers.Real))
        and math.isfinite(float(val))
    )


def _attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / _SQRT2)


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) * _INV_SQRT_2PI


def independent_bsm_price(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """Standalone pure-stdlib BSM European option price."""
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError(f"Unsupported option_type {option_type!r}")
    if tau <= 0.0 or sigma <= 0.0:
        intrinsic = max(S - K, 0.0) if opt == "call" else max(K - S, 0.0)
        return float(intrinsic)
    df_r = math.exp(-r * tau)
    df_q = math.exp(-q * tau)
    vs = sigma * math.sqrt(tau)
    if vs < 1e-14:
        fwd_diff = S * df_q - K * df_r
        return float(max(fwd_diff, 0.0) if opt == "call" else max(-fwd_diff, 0.0))
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / vs
    d2 = d1 - vs
    if opt == "call":
        return float(S * df_q * _norm_cdf(d1) - K * df_r * _norm_cdf(d2))
    return float(K * df_r * _norm_cdf(-d2) - S * df_q * _norm_cdf(-d1))


def independent_bsm_delta(
    S: float,
    K: float,
    tau: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """Standalone pure-stdlib BSM European delta."""
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError(f"Unsupported option_type {option_type!r}")
    if tau <= 0.0 or sigma <= 0.0:
        if opt == "call":
            return 1.0 if S > K else (0.5 if S == K else 0.0)
        return -1.0 if S < K else (-0.5 if S == K else 0.0)
    df_q = math.exp(-q * tau)
    vs = sigma * math.sqrt(tau)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / vs
    if opt == "call":
        return float(df_q * _norm_cdf(d1))
    return float(-df_q * _norm_cdf(-d1))


def independent_european_payoff_usd(legs_spec: Sequence[Any], spot_T: float) -> float:
    """Independent contractual European cash-settlement liability at expiry.

    Written-liability sign convention from ``docs/oe90_spec.md`` §3.1:
      ``Payoff_T = sum_i (-q_i) * m_i * intrinsic_i(S_T)``
    so a short call (``quantity = -1, multiplier = 100``) produces a positive
    liability ``+100 * max(S_T - K, 0)``, and a long call (``quantity = +1``)
    produces a negative liability ``-100 * max(S_T - K, 0)`` (cash receipt).
    """
    if not _is_finite_number(spot_T) or float(spot_T) < 0.0:
        raise ValueError(f"spot_T must be finite and non-negative, got {spot_T!r}")
    S = float(spot_T)
    total = 0.0
    for idx, leg in enumerate(legs_spec):
        opt = str(_attr_or_key(leg, "option_type", "")).lower()
        if opt not in ("call", "put"):
            raise ValueError(f"Leg {idx} has invalid option_type {opt!r}")
        K = float(_attr_or_key(leg, "strike"))
        qty = float(_attr_or_key(leg, "quantity"))
        mult = float(_attr_or_key(leg, "multiplier", 100.0))
        if not (math.isfinite(K) and math.isfinite(qty) and math.isfinite(mult) and mult > 0.0):
            raise ValueError(f"Leg {idx} has non-finite or invalid parameters: {leg!r}")
        intrinsic = max(S - K, 0.0) if opt == "call" else max(K - S, 0.0)
        total += (-qty) * mult * intrinsic
    return float(total)


def _extract_config_value(
    key: str,
    config: Optional[Any],
    exported: Mapping[str, Any],
    default: Optional[float] = None,
) -> Tuple[Optional[float], bool]:
    """Return ``(value, was_explicit)`` from explicit config, exported['config'], or exported."""
    val = _attr_or_key(config, key, None)
    if val is not None:
        return float(val), True
    exp_cfg = exported.get("config")
    val = _attr_or_key(exp_cfg, key, None)
    if val is not None:
        return float(val), True
    if key in exported and exported[key] is not None:
        return float(exported[key]), True
    return default, False


def _scale_leg_bench_if_unit(arr: np.ndarray, leg: Any, path: Any) -> np.ndarray:
    """Return signed, contract-scaled liability series for ``leg`` whether
    ``path.bench_values_by_leg`` stores scaled liabilities or per-unit prices.
    """
    obs_list = getattr(path, "obs_states", None)
    if obs_list is None or len(obs_list) == 0 or len(arr) == 0:
        return arr
    qty = float(_attr_or_key(leg, "quantity", -1.0))
    mult = float(_attr_or_key(leg, "multiplier", 100.0))
    factor = (-qty) * mult
    if abs(factor - 1.0) <= 1e-12:
        return arr
    obs0 = obs_list[0]
    s0 = float(_attr_or_key(obs0, "spot", float(path.spots[0])))
    r0 = float(_attr_or_key(obs0, "rate", 0.04))
    q0 = float(_attr_or_key(obs0, "dividend", 0.01))
    iv0 = _attr_or_key(obs0, "observed_atm_iv", None)
    sig0 = float(iv0) if (_is_finite_number(iv0) and float(iv0) > 0.0) else 0.22
    strike = float(_attr_or_key(leg, "strike", s0))
    expiry = float(_attr_or_key(leg, "expiry", float(path.times[-1])))
    opt = str(_attr_or_key(leg, "option_type", "call")).lower()
    unit_est = independent_bsm_price(s0, strike, expiry, r0, q0, sig0, option_type=opt)
    if unit_est <= 1e-8:
        return arr
    v0 = float(arr[0])
    if abs(v0 - unit_est) < abs(v0 - factor * unit_est):
        return arr * factor
    return arr


def _total_bench_values(path: Any, legs: Sequence[Any]) -> np.ndarray:
    """Aggregate benchmark option liability values across all legs for a SimulatedPath."""
    n_pts = len(path.times)
    bv = getattr(path, "bench_values_by_leg", None)
    if bv is None:
        return np.zeros(n_pts, dtype=float)
    if isinstance(bv, Mapping):
        total = np.zeros(n_pts, dtype=float)
        for leg in legs:
            lid = _attr_or_key(leg, "leg_id")
            if lid in bv:
                arr = np.asarray(bv[lid], dtype=float)
                total += _scale_leg_bench_if_unit(arr, leg, path)
            else:
                raise KeyError(f"Leg {lid!r} missing from bench_values_by_leg")
        return total
    arr = np.asarray(bv, dtype=float)
    if arr.ndim == 1 and len(arr) == n_pts:
        if len(legs) == 1:
            return _scale_leg_bench_if_unit(arr.copy(), legs[0], path)
        return arr.copy()
    if arr.ndim == 2:
        if arr.shape[1] == n_pts and arr.shape[0] == len(legs):
            return sum(_scale_leg_bench_if_unit(arr[i], legs[i], path) for i in range(len(legs)))
        if arr.shape[0] == n_pts and arr.shape[1] == len(legs):
            return sum(_scale_leg_bench_if_unit(arr[:, i], legs[i], path) for i in range(len(legs)))
        if arr.shape[1] == n_pts:
            return np.sum(arr, axis=0)
        if arr.shape[0] == n_pts:
            return np.sum(arr, axis=1)
    raise ValueError(f"Unrecognized bench_values_by_leg shape: {arr.shape}")


def _call_run_path_ledger(
    run_path_ledger_fn: Callable[..., Any],
    legs: Sequence[Any],
    times: Sequence[float],
    spots: Sequence[float],
    bench_values: Sequence[float],
    decide_fn: Callable[..., Any],
    *,
    common_v0_usd: float,
    config: Any,
    policy_id: str = "",
    path_id: int = 0,
    step_greeks: Optional[Sequence[Dict[str, float]]] = None,
    oracle_deltas: Optional[Sequence[float]] = None,
    obs_states: Optional[Sequence[Any]] = None,
) -> Any:
    """Invoke ``oe90_ledger.run_path_ledger`` cleanly whether or not it accepts ``obs_states``."""
    sig = inspect.signature(run_path_ledger_fn)
    kwargs: Dict[str, Any] = {
        "common_v0_usd": float(common_v0_usd),
        "config": config,
        "policy_id": policy_id,
        "path_id": int(path_id),
    }
    if step_greeks is not None and "step_greeks" in sig.parameters:
        kwargs["step_greeks"] = step_greeks
    if oracle_deltas is not None and "oracle_deltas" in sig.parameters:
        kwargs["oracle_deltas"] = oracle_deltas
    if obs_states is not None and "obs_states" in sig.parameters:
        kwargs["obs_states"] = obs_states
    return run_path_ledger_fn(legs, times, spots, bench_values, decide_fn, **kwargs)


def _wrap_policy_for_path(
    policy_fn: Callable[..., Any],
    path: Any,
) -> Callable[..., Any]:
    """Ensure ``policy_fn`` receives ``path.obs_states[k]`` cleanly regardless of ledger call form."""
    obs_list = getattr(path, "obs_states", None)
    obs_type = type(obs_list[0]) if (obs_list is not None and len(obs_list) > 0) else None
    pol_sig = inspect.signature(policy_fn)
    pos_params = [
        p
        for p in pol_sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in pol_sig.parameters.values())

    def _wrapped(step_or_obs: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(step_or_obs, (int, np.integer)):
            k = int(step_or_obs)
            obs_arg = args[0] if len(args) >= 1 else None
            rest = args[1:]
            if obs_list is not None and obs_type is not None and not isinstance(obs_arg, obs_type):
                obs_to_pass = obs_list[k]
                # If obs_arg was a dict containing current_shares and policy expects 3 positional args
                if isinstance(obs_arg, Mapping) and len(rest) == 0 and (len(pos_params) >= 3 or has_varargs):
                    cur_sh = obs_arg.get("shares_pre_trade", obs_arg.get("current_shares"))
                    if cur_sh is not None:
                        rest = (float(cur_sh),)
                return policy_fn(k, obs_to_pass, *rest, **kwargs)
            return policy_fn(k, *args, **kwargs)
        return policy_fn(step_or_obs, *args, **kwargs)

    return _wrapped


# --------------------------------------------------------------------------------------
# 1. Independent Export Reconciler
# --------------------------------------------------------------------------------------

def reconcile_ledger_export(
    exported: Dict[str, Any],
    legs_spec: Sequence[Dict[str, Any]],
    *,
    config: Optional[Any] = None,
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """Independently recompute every cash, share, cost, payoff, and telescoping identity
    purely from exported event/fill dicts and ``legs_spec``.

    Does NOT call any internal helper from ``oe90_ledger.py``.
    Catches duplicated fills, wrong contract multiplier, wrong dividend sign,
    stale/corrupted execution quotes, double settlement, zero-trade fee charges,
    omitted carry/dividends, and broken telescoping identities.
    """
    violations: List[Dict[str, Any]] = []

    def _add_viol(code: str, detail: str, step_idx: Optional[int] = None, diff: Optional[float] = None) -> None:
        entry: Dict[str, Any] = {"code": code, "detail": detail}
        if step_idx is not None:
            entry["step_idx"] = int(step_idx)
        if diff is not None and math.isfinite(diff):
            entry["abs_diff"] = float(abs(diff))
        violations.append(entry)

    if not isinstance(exported, Mapping):
        _add_viol("invalid_export", f"exported must be a mapping, got {type(exported).__name__}")
        return {"ok": False, "violations": violations}

    events = exported.get("events")
    if not isinstance(events, Sequence) or len(events) < 2:
        _add_viol("invalid_events", "exported['events'] must be a sequence with at least 2 steps (t_0 and t_K)")
        return {"ok": False, "violations": violations}

    # Check common_v0_usd and option_entry_cost_usd
    common_v0 = exported.get("common_v0_usd")
    opt_entry_cost = exported.get("option_entry_cost_usd", 0.0)
    if not _is_finite_number(common_v0):
        _add_viol("non_finite_v0", f"common_v0_usd is not finite: {common_v0!r}")
        return {"ok": False, "violations": violations}
    if not _is_finite_number(opt_entry_cost) or float(opt_entry_cost) < -tol:
        _add_viol("invalid_option_entry_cost", f"option_entry_cost_usd invalid: {opt_entry_cost!r}")
        return {"ok": False, "violations": violations}
    common_v0 = float(common_v0)
    opt_entry_cost = float(opt_entry_cost)

    # Validate event schemas, step index uniqueness/monotonicity, and finiteness
    required_event_keys = (
        "step_idx",
        "t",
        "dt",
        "spot",
        "spot_fill",
        "shares_before_div",
        "shares_pre_trade",
        "shares_post_trade",
        "trade_shares",
        "cash_before_carry",
        "cash_pre_trade",
        "cash_post_trade",
        "hedge_cost_usd",
        "prop_cost_usd",
        "fixed_fee_usd",
        "decision_status",
    )
    seen_steps: set[int] = set()
    for pos, ev in enumerate(events):
        if not isinstance(ev, Mapping):
            _add_viol("invalid_event_row", f"event[{pos}] is not a mapping", step_idx=pos)
            return {"ok": False, "violations": violations}
        missing = [k for k in required_event_keys if k not in ev]
        if missing:
            _add_viol("missing_event_fields", f"event[{pos}] missing keys {missing}", step_idx=pos)
            return {"ok": False, "violations": violations}
        raw_idx = ev["step_idx"]
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, numbers.Integral):
            _add_viol("invalid_step_idx", f"event[{pos}] step_idx={raw_idx!r} not integer", step_idx=pos)
            return {"ok": False, "violations": violations}
        sidx = int(raw_idx)
        if sidx in seen_steps:
            _add_viol(
                "duplicated_fill",
                f"duplicate step_idx={sidx} encountered at events[{pos}]",
                step_idx=sidx,
            )
        seen_steps.add(sidx)
        if sidx != pos:
            _add_viol(
                "non_sequential_step_idx",
                f"events[{pos}] has step_idx={sidx}, expected {pos}",
                step_idx=sidx,
            )
        for num_k in (
            "t",
            "dt",
            "spot",
            "spot_fill",
            "shares_before_div",
            "shares_pre_trade",
            "shares_post_trade",
            "trade_shares",
            "cash_before_carry",
            "cash_pre_trade",
            "cash_post_trade",
            "hedge_cost_usd",
            "prop_cost_usd",
            "fixed_fee_usd",
        ):
            if not _is_finite_number(ev[num_k]):
                _add_viol("non_finite_field", f"event[{pos}][{num_k!r}]={ev[num_k]!r} is not finite", step_idx=pos)
                return {"ok": False, "violations": violations}
        if float(ev["spot"]) <= 0.0:
            _add_viol("non_positive_spot", f"event[{pos}]['spot']={ev['spot']!r} must be > 0", step_idx=pos)
            return {"ok": False, "violations": violations}

    # Resolve configuration parameters (explicit when provided, otherwise inferred with strict consistency checks)
    rate, rate_explicit = _extract_config_value("rate", config, exported, None)
    dividend, div_explicit = _extract_config_value("dividend", config, exported, None)
    half_spread_bps, bps_explicit = _extract_config_value("half_spread_bps", config, exported, None)
    fixed_fee_cfg, fee_explicit = _extract_config_value("fixed_fee_usd", config, exported, None)
    borrow_spread, _ = _extract_config_value("borrow_spread", config, exported, 0.0)
    lend_spread, _ = _extract_config_value("lend_spread", config, exported, 0.0)
    fill_delay_raw, _ = _extract_config_value("fill_delay_steps", config, exported, 0.0)
    borrow_spread = float(borrow_spread or 0.0)
    lend_spread = float(lend_spread or 0.0)
    fill_delay_steps = int(round(float(fill_delay_raw or 0.0)))
    if fill_delay_steps not in (0, 1):
        _add_viol("unsupported_fill_delay", f"fill_delay_steps={fill_delay_steps} not in {{0, 1}}")

    n_events = len(events)
    last_idx = n_events - 1

    # Infer missing parameters strictly from first applicable step (with sign sanity guards)
    if rate is None:
        rate = 0.0
        for k in range(1, n_events):
            dt_k = float(events[k]["dt"])
            b_prev = float(events[k]["cash_before_carry"])
            b_pre = float(events[k]["cash_pre_trade"])
            if dt_k > 0.0 and abs(b_prev) > 1e-12 and (b_pre / b_prev) > 0.0:
                rate = math.log(b_pre / b_prev) / dt_k
                break

    if dividend is None:
        dividend = 0.0
        for k in range(1, n_events):
            dt_k = float(events[k]["dt"])
            h_prev = float(events[k]["shares_before_div"])
            h_pre = float(events[k]["shares_pre_trade"])
            if dt_k > 0.0 and abs(h_prev) > 1e-12 and (h_pre / h_prev) > 0.0:
                q_imp = math.log(h_pre / h_prev) / dt_k
                if q_imp < -1e-9:
                    _add_viol(
                        "wrong_dividend_sign",
                        f"implied continuous dividend yield {q_imp:.8f} is negative at step {k}",
                        step_idx=k,
                        diff=abs(q_imp),
                    )
                dividend = max(q_imp, 0.0)
                break

    if half_spread_bps is None:
        lam = 0.0
        for k in range(n_events):
            tr = float(events[k]["trade_shares"])
            s_exec_k = float(events[k]["spot"])
            if abs(tr) > 1e-12 and s_exec_k > 0.0:
                lam = float(events[k]["prop_cost_usd"]) / (abs(tr) * s_exec_k)
                break
        if lam < -1e-12:
            _add_viol("negative_spread", f"implied half-spread {lam} is negative")
        half_spread_bps = max(lam, 0.0) * 1e4
    lam = float(half_spread_bps) * 1e-4

    if fixed_fee_cfg is None:
        fixed_fee_cfg = 0.0
        for k in range(n_events):
            if abs(float(events[k]["trade_shares"])) > 1e-12:
                fixed_fee_cfg = float(events[k]["fixed_fee_usd"])
                break
    fixed_fee_cfg = float(fixed_fee_cfg)
    if fixed_fee_cfg < -tol:
        _add_viol("negative_fixed_fee", f"fixed_fee_usd={fixed_fee_cfg} must be >= 0")

    # Independent step-by-step forward replay from t_0 to t_K
    t_prev = float(events[0]["t"])
    if abs(t_prev) > tol:
        _add_viol("nonzero_t0", f"t_0={t_prev} expected 0.0", step_idx=0, diff=abs(t_prev))
    if abs(float(events[0]["dt"])) > tol:
        _add_viol("nonzero_dt0", f"dt_0={events[0]['dt']} expected 0.0", step_idx=0, diff=abs(float(events[0]["dt"])))

    exp_cash = common_v0 - opt_entry_cost
    exp_shares = 0.0
    total_hedge_cost = 0.0
    total_prop_cost = 0.0
    total_fixed_fee = 0.0
    total_turnover_all = 0.0
    total_turnover_ex_liq = 0.0
    n_trades_all = 0
    n_trades_rebal = 0
    n_planned_inaction = 0
    n_unavailable_signal = 0
    max_step_residual = 0.0

    # Track mark-to-market wealth errors for telescoping verification
    w_raw_series: List[float] = []
    w_eff_series: List[float] = []
    t_series: List[float] = []

    exp_payoff = independent_european_payoff_usd(legs_spec, float(events[last_idx]["spot"]))

    for k, ev in enumerate(events):
        t_k = float(ev["t"])
        dt_k = float(ev["dt"])
        spot_k = float(ev["spot"])
        spot_fill_k = float(ev["spot_fill"])
        status_k = str(ev["decision_status"])
        t_series.append(t_k)

        if k == 0:
            exp_dt = 0.0
            exp_cash_before = exp_cash
            exp_cash_pre = exp_cash
            exp_shares_before = 0.0
            exp_shares_pre = 0.0
        else:
            exp_dt = t_k - t_prev
            if exp_dt <= 0.0:
                _add_viol("non_monotonic_time", f"step {k}: t_k={t_k} <= t_prev={t_prev}", step_idx=k)
            exp_cash_before = exp_cash
            exp_shares_before = exp_shares
            r_eff = (rate + borrow_spread) if exp_cash_before < 0.0 else (rate - lend_spread)
            exp_cash_pre = exp_cash_before * math.exp(r_eff * exp_dt)
            exp_shares_pre = exp_shares_before * math.exp(dividend * exp_dt)

        t_prev = t_k

        # Check dt
        dt_diff = abs(dt_k - exp_dt)
        if dt_diff > tol:
            _add_viol("dt_mismatch", f"step {k}: dt={dt_k} != {exp_dt}", step_idx=k, diff=dt_diff)

        # Check pre-carry/pre-div continuity
        for field_name, got_val, exp_val, vcode in (
            ("cash_before_carry", float(ev["cash_before_carry"]), exp_cash_before, "cash_continuity_mismatch"),
            ("shares_before_div", float(ev["shares_before_div"]), exp_shares_before, "shares_continuity_mismatch"),
            ("cash_pre_trade", float(ev["cash_pre_trade"]), exp_cash_pre, "cash_carry_mismatch"),
            ("shares_pre_trade", float(ev["shares_pre_trade"]), exp_shares_pre, "dividend_reinvestment_mismatch"),
        ):
            diff = abs(got_val - exp_val)
            scale = max(1.0, abs(exp_val))
            max_step_residual = max(max_step_residual, diff)
            if diff > tol * scale:
                _add_viol(
                    vcode,
                    f"step {k}: {field_name}={got_val:.12g} != independent {exp_val:.12g} (diff={diff:.3e})",
                    step_idx=k,
                    diff=diff,
                )

        # Decision status and trade rules (under fill_delay_steps == 1, step k executes
        # step k-1's queued decision; step k=0 executes no trade while queueing k=0's decision).
        trade_k = float(ev["trade_shares"])
        if k < last_idx:
            if status_k not in _VALID_PRE_EXPIRY_STATUSES:
                _add_viol("invalid_decision_status", f"step {k}: status={status_k!r}", step_idx=k)
            if status_k == "planned_inaction":
                n_planned_inaction += 1
            elif status_k == "unavailable_signal":
                n_unavailable_signal += 1

            exec_status_k = (
                ("planned_inaction" if k == 0 else str(events[k - 1]["decision_status"]))
                if fill_delay_steps == 1
                else status_k
            )
            if exec_status_k == "planned_inaction":
                if abs(trade_k) > tol:
                    _add_viol(
                        "trade_during_planned_inaction",
                        f"step {k}: trade_shares={trade_k} must be 0 during executing planned_inaction",
                        step_idx=k,
                        diff=abs(trade_k),
                    )
            elif exec_status_k == "unavailable_signal":
                if abs(trade_k) > tol:
                    _add_viol(
                        "trade_during_unavailable_signal",
                        f"step {k}: trade_shares={trade_k} must be 0 during executing unavailable_signal (hold_last)",
                        step_idx=k,
                        diff=abs(trade_k),
                    )
        else:
            # Final expiry liquidation: MUST liquidate all shares_pre_trade
            exp_liq_trade = -exp_shares_pre
            liq_diff = abs(trade_k - exp_liq_trade)
            if liq_diff > tol * max(1.0, abs(exp_liq_trade)):
                _add_viol(
                    "incomplete_expiry_liquidation",
                    f"step {k}: trade_shares={trade_k} != -shares_pre_trade={exp_liq_trade}",
                    step_idx=k,
                    diff=liq_diff,
                )

        # Execution spot check: causally executed orders always fill at events[k]["spot"]
        # (for fill_delay_steps=1, the order decided at k-1 executes at step k's realized spot S_k)
        s_exec = spot_k
        sign_tr = 1.0 if trade_k > 0.0 else (-1.0 if trade_k < 0.0 else 0.0)
        s_fill_mid = s_exec
        s_fill_eff = s_exec * (1.0 + lam * sign_tr)
        fill_diff_mid = abs(spot_fill_k - s_fill_mid)
        fill_diff_eff = abs(spot_fill_k - s_fill_eff)
        if min(fill_diff_mid, fill_diff_eff) > tol * max(1.0, s_exec):
            _add_viol(
                "stale_quote",
                (
                    f"step {k}: spot_fill={spot_fill_k:.12g} matches neither execution mid "
                    f"{s_fill_mid:.12g} nor spread-adjusted fill {s_fill_eff:.12g}"
                ),
                step_idx=k,
                diff=min(fill_diff_mid, fill_diff_eff),
            )

        # Independent cost recomputation
        traded = abs(trade_k) > 1e-15
        exp_prop = (lam * abs(trade_k) * s_exec) if traded else 0.0
        exp_fee = fixed_fee_cfg if traded else 0.0
        exp_hedge_cost = exp_prop + exp_fee

        got_prop = float(ev["prop_cost_usd"])
        got_fee = float(ev["fixed_fee_usd"])
        got_cost = float(ev["hedge_cost_usd"])

        if not traded and (abs(got_prop) > tol or abs(got_fee) > tol or abs(got_cost) > tol):
            _add_viol(
                "zero_trade_cost_charged",
                f"step {k}: zero trade but costs=({got_prop}, {got_fee}, {got_cost})",
                step_idx=k,
                diff=max(abs(got_prop), abs(got_fee), abs(got_cost)),
            )

        for cname, got_c, exp_c, vcode in (
            ("prop_cost_usd", got_prop, exp_prop, "prop_cost_mismatch"),
            ("fixed_fee_usd", got_fee, exp_fee, "fixed_fee_mismatch"),
            ("hedge_cost_usd", got_cost, exp_hedge_cost, "hedge_cost_mismatch"),
        ):
            diff = abs(got_c - exp_c)
            max_step_residual = max(max_step_residual, diff)
            if diff > tol * max(1.0, abs(exp_c)):
                _add_viol(
                    vcode,
                    f"step {k}: {cname}={got_c:.12g} != independent {exp_c:.12g} (diff={diff:.3e})",
                    step_idx=k,
                    diff=diff,
                )

        # Independent post-trade share and cash updates
        exp_shares_post = exp_shares_pre + trade_k
        exp_cash_post = exp_cash_pre - trade_k * s_exec - exp_hedge_cost

        got_shares_post = float(ev["shares_post_trade"])
        got_cash_post = float(ev["cash_post_trade"])

        sh_diff = abs(got_shares_post - exp_shares_post)
        ca_diff = abs(got_cash_post - exp_cash_post)
        max_step_residual = max(max_step_residual, sh_diff, ca_diff)

        if sh_diff > tol * max(1.0, abs(exp_shares_post)):
            _add_viol(
                "shares_post_trade_mismatch",
                f"step {k}: shares_post_trade={got_shares_post:.12g} != {exp_shares_post:.12g}",
                step_idx=k,
                diff=sh_diff,
            )
        if ca_diff > tol * max(1.0, abs(exp_cash_post)):
            _add_viol(
                "cash_post_trade_mismatch",
                f"step {k}: cash_post_trade={got_cash_post:.12g} != {exp_cash_post:.12g}",
                step_idx=k,
                diff=ca_diff,
            )
        if k == last_idx and abs(got_shares_post) > tol:
            _add_viol(
                "nonzero_terminal_shares",
                f"step {k}: shares_post_trade={got_shares_post} != 0 after expiry liquidation",
                step_idx=k,
                diff=abs(got_shares_post),
            )

        # Update independent running state
        exp_shares = exp_shares_post
        exp_cash = exp_cash_post
        total_hedge_cost += exp_hedge_cost
        total_prop_cost += exp_prop
        total_fixed_fee += exp_fee
        total_turnover_all += abs(trade_k)
        if k < last_idx:
            total_turnover_ex_liq += abs(trade_k)
        if traded:
            n_trades_all += 1
            if k < last_idx:
                n_trades_rebal += 1

        # Wealth error series for telescoping check
        bench_k = float(ev.get("bench_value_usd", 0.0))
        w_raw_k = exp_shares * spot_k + exp_cash - bench_k
        w_eff_k = exp_shares * spot_k + exp_cash - (exp_payoff if k == last_idx else bench_k)
        w_raw_series.append(w_raw_k)
        w_eff_series.append(w_eff_k)

    # Independent terminal quantities
    T_final = float(events[last_idx]["t"])
    exp_final_cash = exp_cash
    exp_terminal_error = exp_final_cash - exp_payoff
    exp_discounted_error = math.exp(-rate * T_final) * exp_terminal_error

    # Telescoping checks (both undiscounted exact wealth telescope and carry-adjusted discounted telescope)
    undisc_telescope_sum = w_eff_series[0] + sum(
        w_eff_series[k] - w_eff_series[k - 1] for k in range(1, n_events)
    )
    undisc_telescoping_residual = abs(undisc_telescope_sum - exp_terminal_error)

    disc_telescope_sum = w_eff_series[0]
    for k in range(1, n_events):
        dt_k = t_series[k] - t_series[k - 1]
        excess_step = w_eff_series[k] - math.exp(rate * dt_k) * w_eff_series[k - 1]
        disc_telescope_sum += math.exp(-rate * t_series[k]) * excess_step
    disc_telescoping_residual = abs(disc_telescope_sum - exp_discounted_error)

    if undisc_telescoping_residual > tol * max(1.0, abs(exp_terminal_error)):
        _add_viol(
            "telescoping_residual_exceeded",
            f"undiscounted telescoping residual {undisc_telescoping_residual:.3e} > tol",
            diff=undisc_telescoping_residual,
        )
    if disc_telescoping_residual > tol * max(1.0, abs(exp_discounted_error)):
        _add_viol(
            "discounted_telescoping_residual_exceeded",
            f"discounted telescoping residual {disc_telescoping_residual:.3e} > tol",
            diff=disc_telescoping_residual,
        )

    # Top-level summary comparisons against exported dict
    summary_checks = (
        ("final_cash_usd", exp_final_cash, "final_cash_mismatch"),
        ("terminal_payoff_usd", exp_payoff, "terminal_payoff_mismatch"),
        ("terminal_error_usd", exp_terminal_error, "terminal_error_mismatch"),
        ("discounted_error_usd", exp_discounted_error, "discounted_error_mismatch"),
        ("total_hedge_cost_usd", total_hedge_cost, "total_hedge_cost_mismatch"),
        ("total_prop_cost_usd", total_prop_cost, "total_prop_cost_mismatch"),
        ("total_fixed_fee_usd", total_fixed_fee, "total_fixed_fee_mismatch"),
    )
    for key, exp_val, vcode in summary_checks:
        if key not in exported or not _is_finite_number(exported[key]):
            _add_viol(vcode, f"exported missing or non-finite {key!r}: {exported.get(key)!r}")
            continue
        got_val = float(exported[key])
        diff = abs(got_val - exp_val)
        max_step_residual = max(max_step_residual, diff)
        if diff > tol * max(1.0, abs(exp_val)):
            _add_viol(
                vcode,
                f"{key}={got_val:.12g} != independent {exp_val:.12g} (diff={diff:.3e})",
                diff=diff,
            )

    # Check turnover & trade count (detecting duplicated fills while tolerating liq-included vs liq-excluded)
    turnover_convention = "all_including_liquidation"
    if "total_turnover_shares" in exported and _is_finite_number(exported["total_turnover_shares"]):
        got_turn = float(exported["total_turnover_shares"])
        diff_all = abs(got_turn - total_turnover_all)
        diff_ex = abs(got_turn - total_turnover_ex_liq)
        if diff_all <= tol * max(1.0, total_turnover_all):
            turnover_convention = "all_including_liquidation"
        elif diff_ex <= tol * max(1.0, total_turnover_ex_liq):
            turnover_convention = "rebalance_only"
        else:
            _add_viol(
                "total_turnover_mismatch",
                (
                    f"total_turnover_shares={got_turn:.12g} matches neither all={total_turnover_all:.12g} "
                    f"nor ex_liq={total_turnover_ex_liq:.12g}"
                ),
                diff=min(diff_all, diff_ex),
            )

    if "n_trades" in exported and isinstance(exported["n_trades"], numbers.Integral):
        got_nt = int(exported["n_trades"])
        if got_nt not in (n_trades_all, n_trades_rebal):
            _add_viol(
                "n_trades_mismatch",
                f"n_trades={got_nt} matches neither all={n_trades_all} nor rebalance_only={n_trades_rebal}",
                diff=float(min(abs(got_nt - n_trades_all), abs(got_nt - n_trades_rebal))),
            )

    if "n_planned_inaction" in exported and isinstance(exported["n_planned_inaction"], numbers.Integral):
        if int(exported["n_planned_inaction"]) != n_planned_inaction:
            _add_viol(
                "n_planned_inaction_mismatch",
                f"n_planned_inaction={exported['n_planned_inaction']} != {n_planned_inaction}",
            )

    if "n_unavailable_signal" in exported and isinstance(exported["n_unavailable_signal"], numbers.Integral):
        if int(exported["n_unavailable_signal"]) != n_unavailable_signal:
            _add_viol(
                "n_unavailable_signal_mismatch",
                f"n_unavailable_signal={exported['n_unavailable_signal']} != {n_unavailable_signal}",
            )

    # Check mandatory normalizations (when denominator > 0)
    if abs(common_v0) > 1e-12 and "normalized_error_pct_v0" in exported and _is_finite_number(exported["normalized_error_pct_v0"]):
        exp_pct_v0 = 100.0 * exp_discounted_error / abs(common_v0)
        got_pct_v0 = float(exported["normalized_error_pct_v0"])
        diff_pct = abs(got_pct_v0 - exp_pct_v0)
        if diff_pct > tol * max(1.0, abs(exp_pct_v0)):
            _add_viol(
                "normalized_error_pct_v0_mismatch",
                f"normalized_error_pct_v0={got_pct_v0:.12g} != {exp_pct_v0:.12g}",
                diff=diff_pct,
            )

    s0 = float(events[0]["spot"])
    gross_notional = sum(
        s0 * abs(float(_attr_or_key(leg, "quantity"))) * float(_attr_or_key(leg, "multiplier", 100.0))
        for leg in legs_spec
    )
    if gross_notional > 1e-12 and "normalized_error_bps_notional" in exported and _is_finite_number(exported["normalized_error_bps_notional"]):
        exp_bps_not = 1e4 * exp_discounted_error / gross_notional
        got_bps_not = float(exported["normalized_error_bps_notional"])
        diff_bps = abs(got_bps_not - exp_bps_not)
        if diff_bps > tol * max(1.0, abs(exp_bps_not)):
            _add_viol(
                "normalized_error_bps_notional_mismatch",
                f"normalized_error_bps_notional={got_bps_not:.12g} != {exp_bps_not:.12g}",
                diff=diff_bps,
            )

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "violation_codes": sorted({v["code"] for v in violations}),
        "recomputed": {
            "final_cash_usd": exp_final_cash,
            "terminal_payoff_usd": exp_payoff,
            "terminal_error_usd": exp_terminal_error,
            "discounted_error_usd": exp_discounted_error,
            "total_hedge_cost_usd": total_hedge_cost,
            "total_prop_cost_usd": total_prop_cost,
            "total_fixed_fee_usd": total_fixed_fee,
            "total_turnover_all_shares": total_turnover_all,
            "total_turnover_ex_liq_shares": total_turnover_ex_liq,
            "n_trades_all": n_trades_all,
            "n_trades_rebalance": n_trades_rebal,
            "n_planned_inaction": n_planned_inaction,
            "n_unavailable_signal": n_unavailable_signal,
            "telescoping_residual_usd": undisc_telescoping_residual,
            "discounted_telescoping_residual_usd": disc_telescoping_residual,
            "max_step_residual_usd": max_step_residual,
            "gross_notional_usd": gross_notional,
        },
        "parameters_used": {
            "rate": rate,
            "rate_explicit": rate_explicit,
            "dividend": dividend,
            "dividend_explicit": div_explicit,
            "half_spread_bps": half_spread_bps,
            "half_spread_explicit": bps_explicit,
            "fixed_fee_usd": fixed_fee_cfg,
            "fixed_fee_explicit": fee_explicit,
            "borrow_spread": borrow_spread,
            "lend_spread": lend_spread,
            "fill_delay_steps": fill_delay_steps,
            "turnover_convention": turnover_convention,
        },
    }


def verify_equal_initial_funding(
    exports: Sequence[Mapping[str, Any]],
    *,
    expected_v0_usd: Optional[float] = None,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Trap H2 guard: verify all policies on a path share identical ``common_v0_usd``."""
    if not exports:
        return {"ok": False, "reason": "empty_exports", "v0_values": []}
    v0_values: List[Tuple[str, float]] = []
    for idx, exp in enumerate(exports):
        pid = str(exp.get("policy_id", f"policy_{idx}"))
        v0 = exp.get("common_v0_usd")
        if not _is_finite_number(v0):
            return {"ok": False, "reason": f"non_finite_v0:{pid}", "v0_values": v0_values}
        v0_values.append((pid, float(v0)))
    ref = float(expected_v0_usd) if expected_v0_usd is not None else v0_values[0][1]
    mismatches = [
        {"policy_id": pid, "common_v0_usd": v0, "expected_v0_usd": ref, "abs_diff": abs(v0 - ref)}
        for pid, v0 in v0_values
        if abs(v0 - ref) > tol * max(1.0, abs(ref))
    ]
    return {
        "ok": len(mismatches) == 0,
        "reference_v0_usd": ref,
        "v0_values": v0_values,
        "mismatches": mismatches,
    }


def audit_outage_no_silent_fallback(
    exported: Mapping[str, Any],
    outage_steps: Sequence[int],
    *,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Trap H5 guard: verify every outage step records ``unavailable_signal`` + ``hold_last``
    (zero trade, zero cost, ``model_available=False``) rather than silently substituting BSM.
    """
    events = exported.get("events", [])
    violations: List[Dict[str, Any]] = []
    outage_set = sorted({int(s) for s in outage_steps})
    for k in outage_set:
        if k < 0 or k >= len(events) - 1:
            continue
        ev = events[k]
        status = str(ev.get("decision_status", ""))
        trade = float(ev.get("trade_shares", 0.0))
        cost = float(ev.get("hedge_cost_usd", 0.0))
        avail = bool(ev.get("model_available", True))
        if status != "unavailable_signal":
            violations.append({"step_idx": k, "code": "silent_fallback_status", "status": status})
        if avail:
            violations.append({"step_idx": k, "code": "silent_fallback_model_available", "model_available": avail})
        if abs(trade) > tol:
            violations.append({"step_idx": k, "code": "outage_nonzero_trade", "trade_shares": trade})
        if abs(cost) > tol:
            violations.append({"step_idx": k, "code": "outage_nonzero_cost", "hedge_cost_usd": cost})

    if outage_set:
        cov = float(exported.get("coverage_rate", 1.0))
        twm = float(exported.get("time_without_model", 0.0))
        if cov >= 1.0 - 1e-12:
            violations.append({"code": "coverage_not_degraded_on_outage", "coverage_rate": cov})
        if twm <= 0.0:
            violations.append({"code": "time_without_model_not_positive", "time_without_model": twm})

    return {
        "ok": len(violations) == 0,
        "outage_steps_checked": outage_set,
        "violations": violations,
    }


# --------------------------------------------------------------------------------------
# 2. Six Hand-Computed Ledger Proof Cases (L1-L6, docs/oe90_spec.md §4.3)
# --------------------------------------------------------------------------------------

def verify_hand_computed_cases(tol_exact: float = 1e-12, tol_table: float = 1e-6) -> Dict[str, Any]:
    """Independently verify ALL 6 hand-computed proof cases L1-L6 from ``docs/oe90_spec.md`` §4.3
    against ``oe90_ledger.run_path_ledger`` and ``reconcile_ledger_export``.
    """
    from .oe90_ledger import (
        DecisionRecord,
        LedgerConfig,
        OptionLeg,
        export_events_dict,
        run_path_ledger,
    )

    cases_out: Dict[str, Dict[str, Any]] = {}
    max_abs_err = 0.0

    def _check_case(
        case_id: str,
        res: Any,
        cfg: Any,
        legs_spec: Sequence[Dict[str, Any]],
        expected_scalars: Mapping[str, float],
        expected_event_checks: Sequence[Tuple[int, str, float]],
        table_checks: Sequence[Tuple[str, float, float]] = (),
    ) -> None:
        nonlocal max_abs_err
        exported = export_events_dict(res)
        rec = reconcile_ledger_export(exported, legs_spec, config=cfg, tol=1e-11)
        errors: Dict[str, float] = {}
        ok = bool(rec["ok"])

        for attr, exp_val in expected_scalars.items():
            got_val = float(getattr(res, attr))
            err = abs(got_val - exp_val)
            errors[attr] = err
            max_abs_err = max(max_abs_err, err)
            if err > tol_exact * max(1.0, abs(exp_val)):
                ok = False

        for step_idx, attr, exp_val in expected_event_checks:
            got_val = float(getattr(res.events[step_idx], attr))
            err = abs(got_val - exp_val)
            errors[f"event[{step_idx}].{attr}"] = err
            max_abs_err = max(max_abs_err, err)
            if err > tol_exact * max(1.0, abs(exp_val)):
                ok = False

        table_errors: Dict[str, float] = {}
        for label, got_val, tbl_val in table_checks:
            terr = abs(got_val - tbl_val)
            table_errors[label] = terr
            if terr > tol_table:
                ok = False

        cases_out[case_id] = {
            "ok": ok,
            "reconcile_ok": rec["ok"],
            "reconcile_violations": rec["violations"],
            "telescoping_residual_usd": rec["recomputed"]["telescoping_residual_usd"],
            "discounted_telescoping_residual_usd": rec["recomputed"]["discounted_telescoping_residual_usd"],
            "errors": errors,
            "table_errors": table_errors,
            "discounted_error_usd": float(res.discounted_error_usd),
            "terminal_error_usd": float(res.terminal_error_usd),
            "final_cash_usd": float(res.final_cash_usd),
            "terminal_payoff_usd": float(res.terminal_payoff_usd),
        }

    # --- L1: 1-step zero-cost ---
    leg_l1 = OptionLeg("L1", "call", strike=100.0, expiry=1.0, quantity=-1.0, multiplier=1.0)
    cfg_l1 = LedgerConfig(rate=0.0, dividend=0.0, half_spread_bps=0.0, fixed_fee_usd=0.0)
    res_l1 = _call_run_path_ledger(
        run_path_ledger,
        [leg_l1],
        [0.0, 1.0],
        [100.0, 105.0],
        [5.0, 5.0],
        lambda k, *a, **kw: DecisionRecord(target_shares=0.5, status="rebalance", reason="L1"),
        common_v0_usd=5.0,
        config=cfg_l1,
        policy_id="L1",
    )
    _check_case(
        "L1",
        res_l1,
        cfg_l1,
        [{"leg_id": "L1", "option_type": "call", "strike": 100.0, "expiry": 1.0, "quantity": -1.0, "multiplier": 1.0}],
        {"final_cash_usd": 7.50, "terminal_payoff_usd": 5.00, "terminal_error_usd": 2.50, "discounted_error_usd": 2.50},
        [(0, "cash_post_trade", -45.00), (0, "shares_post_trade", 0.5)],
    )

    # --- L2: 2-step zero-cost ---
    leg_l2 = OptionLeg("L2", "call", strike=100.0, expiry=1.0, quantity=-1.0, multiplier=1.0)
    cfg_l2 = LedgerConfig(rate=0.0, dividend=0.0, half_spread_bps=0.0, fixed_fee_usd=0.0)
    targets_l2 = {0: 0.5, 1: 0.7}
    res_l2 = _call_run_path_ledger(
        run_path_ledger,
        [leg_l2],
        [0.0, 0.5, 1.0],
        [100.0, 104.0, 98.0],
        [4.0, 6.0, 0.0],
        lambda k, *a, **kw: DecisionRecord(target_shares=targets_l2[int(k)], status="rebalance", reason="L2"),
        common_v0_usd=4.0,
        config=cfg_l2,
        policy_id="L2",
    )
    _check_case(
        "L2",
        res_l2,
        cfg_l2,
        [{"leg_id": "L2", "option_type": "call", "strike": 100.0, "expiry": 1.0, "quantity": -1.0, "multiplier": 1.0}],
        {"final_cash_usd": 1.80, "terminal_payoff_usd": 0.0, "terminal_error_usd": 1.80, "discounted_error_usd": 1.80},
        [(0, "cash_post_trade", -46.00), (1, "cash_post_trade", -66.80)],
    )

    # --- L3: Sign reversal (long 1 call on exact L2 path) ---
    leg_l3 = OptionLeg("L3", "call", strike=100.0, expiry=1.0, quantity=+1.0, multiplier=1.0)
    cfg_l3 = LedgerConfig(rate=0.0, dividend=0.0, half_spread_bps=0.0, fixed_fee_usd=0.0)
    targets_l3 = {0: -0.5, 1: -0.7}
    res_l3 = _call_run_path_ledger(
        run_path_ledger,
        [leg_l3],
        [0.0, 0.5, 1.0],
        [100.0, 104.0, 98.0],
        [-4.0, -6.0, 0.0],
        lambda k, *a, **kw: DecisionRecord(target_shares=targets_l3[int(k)], status="rebalance", reason="L3"),
        common_v0_usd=-4.0,
        config=cfg_l3,
        policy_id="L3",
    )
    _check_case(
        "L3",
        res_l3,
        cfg_l3,
        [{"leg_id": "L3", "option_type": "call", "strike": 100.0, "expiry": 1.0, "quantity": +1.0, "multiplier": 1.0}],
        {
            "final_cash_usd": -1.80,
            "terminal_payoff_usd": 0.0,
            "terminal_error_usd": -1.80,
            "discounted_error_usd": -res_l2.discounted_error_usd,
        },
        [(0, "cash_post_trade", +46.00), (1, "cash_post_trade", +66.80)],
    )

    # --- L4: Nonzero carry (r=0.05) and continuous dividend (q=0.02) ---
    r4, q4, T4 = 0.05, 0.02, 0.5
    b0_l4 = 8.0 - 0.6 * 100.0  # -52.0
    b1_pre_l4 = b0_l4 * math.exp(r4 * T4)
    h1_pre_l4 = 0.6 * math.exp(q4 * T4)
    pi_T_l4 = b1_pre_l4 + h1_pre_l4 * 110.0
    payoff_l4 = 10.0
    e_T_l4 = pi_T_l4 - payoff_l4
    e_disc_l4 = math.exp(-r4 * T4) * e_T_l4

    leg_l4 = OptionLeg("L4", "call", strike=100.0, expiry=T4, quantity=-1.0, multiplier=1.0)
    cfg_l4 = LedgerConfig(rate=r4, dividend=q4, half_spread_bps=0.0, fixed_fee_usd=0.0)
    res_l4 = _call_run_path_ledger(
        run_path_ledger,
        [leg_l4],
        [0.0, T4],
        [100.0, 110.0],
        [8.0, payoff_l4],
        lambda k, *a, **kw: DecisionRecord(target_shares=0.6, status="rebalance", reason="L4"),
        common_v0_usd=8.0,
        config=cfg_l4,
        policy_id="L4",
    )
    _check_case(
        "L4",
        res_l4,
        cfg_l4,
        [{"leg_id": "L4", "option_type": "call", "strike": 100.0, "expiry": T4, "quantity": -1.0, "multiplier": 1.0}],
        {
            "final_cash_usd": pi_T_l4,
            "terminal_payoff_usd": payoff_l4,
            "terminal_error_usd": e_T_l4,
            "discounted_error_usd": e_disc_l4,
        },
        [
            (0, "cash_post_trade", b0_l4),
            (1, "cash_pre_trade", b1_pre_l4),
            (1, "shares_pre_trade", h1_pre_l4),
        ],
        table_checks=(
            ("B_1_pre_table", float(res_l4.events[1].cash_pre_trade), -53.316386),
            ("h_1_pre_table", float(res_l4.events[1].shares_pre_trade), 0.606030),
            ("Pi_T_table", float(res_l4.final_cash_usd), 13.346925),
            ("E_T_table", float(res_l4.terminal_error_usd), 3.346925),
            ("E_disc_table", float(res_l4.discounted_error_usd), 3.264289),
        ),
    )

    # --- L5: Pure spread (5 bps) + fixed fee ($1.00/trade) ---
    leg_l5 = OptionLeg("L5", "call", strike=200.0, expiry=1.0, quantity=-1.0, multiplier=1.0)
    cfg_l5 = LedgerConfig(rate=0.0, dividend=0.0, half_spread_bps=5.0, fixed_fee_usd=1.0)
    res_l5 = _call_run_path_ledger(
        run_path_ledger,
        [leg_l5],
        [0.0, 1.0],
        [100.0, 100.0],
        [0.0, 0.0],
        lambda k, *a, **kw: DecisionRecord(target_shares=100.0, status="rebalance", reason="L5"),
        common_v0_usd=0.0,
        config=cfg_l5,
        policy_id="L5",
    )
    _check_case(
        "L5",
        res_l5,
        cfg_l5,
        [{"leg_id": "L5", "option_type": "call", "strike": 200.0, "expiry": 1.0, "quantity": -1.0, "multiplier": 1.0}],
        {
            "final_cash_usd": -12.00,
            "terminal_payoff_usd": 0.0,
            "terminal_error_usd": -12.00,
            "discounted_error_usd": -12.00,
            "total_hedge_cost_usd": 12.00,
            "total_prop_cost_usd": 10.00,
            "total_fixed_fee_usd": 2.00,
        },
        [(0, "hedge_cost_usd", 6.00), (1, "hedge_cost_usd", 6.00)],
    )

    # --- L6: Missing decision / hold_last (t_1 unavailable_signal) ---
    leg_l6 = OptionLeg("L6", "call", strike=100.0, expiry=1.0, quantity=-1.0, multiplier=1.0)
    cfg_l6 = LedgerConfig(rate=0.0, dividend=0.0, half_spread_bps=0.0, fixed_fee_usd=0.0)

    def _decide_l6(k: int, *args: Any, **kwargs: Any) -> Any:
        if int(k) == 0:
            return DecisionRecord(target_shares=0.5, status="rebalance", reason="L6_init", model_available=True)
        # Deliberately pass a different target_shares=0.9 to prove unavailable_signal executes hold_last (trade=0)
        return DecisionRecord(target_shares=0.9, status="unavailable_signal", reason="L6_outage", model_available=False)

    res_l6 = _call_run_path_ledger(
        run_path_ledger,
        [leg_l6],
        [0.0, 0.5, 1.0],
        [100.0, 108.0, 110.0],
        [6.0, 9.5, 10.0],
        _decide_l6,
        common_v0_usd=6.0,
        config=cfg_l6,
        policy_id="L6",
    )
    _check_case(
        "L6",
        res_l6,
        cfg_l6,
        [{"leg_id": "L6", "option_type": "call", "strike": 100.0, "expiry": 1.0, "quantity": -1.0, "multiplier": 1.0}],
        {
            "final_cash_usd": 11.00,
            "terminal_payoff_usd": 10.00,
            "terminal_error_usd": 1.00,
            "discounted_error_usd": 1.00,
            "total_hedge_cost_usd": 0.0,
            "n_unavailable_signal": 1.0,
        },
        [
            (1, "shares_post_trade", 0.5),
            (1, "trade_shares", 0.0),
            (1, "hedge_cost_usd", 0.0),
        ],
    )

    all_ok = all(c["ok"] for c in cases_out.values())
    return {
        "ok": all_ok,
        "tol_exact": tol_exact,
        "tol_table": tol_table,
        "max_abs_error_usd": max_abs_err,
        "cases": cases_out,
    }


# --------------------------------------------------------------------------------------
# 3. Causality & Non-Anticipation Replay Proof
# --------------------------------------------------------------------------------------

def _mutate_obs_state(obs: Any, new_spot: float, spot_factor: float, cutoff_step: int) -> Any:
    """Return a copy of a (possibly frozen) ObservedMarketState with shocked spot/quotes."""
    if obs is None:
        return None
    if not dataclasses.is_dataclass(obs):
        out = copy.deepcopy(obs)
        if isinstance(out, dict):
            out["spot"] = float(new_spot)
            if "observed_atm_iv" in out and out["observed_atm_iv"] is not None:
                out["observed_atm_iv"] = float(out["observed_atm_iv"]) * 1.25
        return out

    updates: Dict[str, Any] = {}
    field_names = {f.name for f in dataclasses.fields(obs)}
    if "spot" in field_names:
        updates["spot"] = float(new_spot)
    if "observed_atm_iv" in field_names:
        v = getattr(obs, "observed_atm_iv")
        if _is_finite_number(v):
            updates["observed_atm_iv"] = float(v) * 1.25
    if "prev_spots" in field_names:
        ps = getattr(obs, "prev_spots")
        if ps is not None:
            ps_list = list(ps)
            for idx in range(len(ps_list)):
                if idx > cutoff_step:
                    ps_list[idx] = float(ps_list[idx]) * spot_factor
            updates["prev_spots"] = tuple(ps_list) if isinstance(ps, tuple) else ps_list
    for cname in ("chain_quotes_bundle_or_None", "chain_quotes", "chain_quotes_bundle", "chain_bundle"):
        if cname in field_names:
            bundle = getattr(obs, cname)
            if bundle is not None:
                b_copy = copy.deepcopy(bundle)
                if isinstance(b_copy, dict):
                    if "spot" in b_copy and _is_finite_number(b_copy["spot"]):
                        b_copy["spot"] = float(new_spot)
                    for qrow in b_copy.get("quotes", []):
                        if isinstance(qrow, dict):
                            if _is_finite_number(qrow.get("bid")):
                                qrow["bid"] = float(qrow["bid"]) * 1.20
                            if _is_finite_number(qrow.get("ask")):
                                qrow["ask"] = float(qrow["ask"]) * 1.25
                updates[cname] = b_copy
    return dataclasses.replace(obs, **updates)


def _mutate_simulated_path(
    path: Any,
    cutoff_step: int,
    *,
    spot_shock_factor: float = 1.35,
    var_shock_factor: float = 2.50,
    mutate_latent_vars: bool = True,
) -> Any:
    """Create a mutated path identical on ``t <= t_{cutoff_step}`` (observables)
    but shocked on ``t > t_{cutoff_step}`` and on hidden latent variance everywhere.
    """
    mut = copy.deepcopy(path)
    spots_arr = np.asarray(mut.spots, dtype=float).copy()
    for j in range(cutoff_step + 1, len(spots_arr)):
        spots_arr[j] *= spot_shock_factor
    mut.spots = spots_arr

    # Shock hidden latent_vars across ALL steps (including <= cutoff_step) to prove zero latent peeking
    if mutate_latent_vars and getattr(mut, "latent_vars", None) is not None:
        lv = np.asarray(mut.latent_vars, dtype=float).copy()
        lv = np.maximum(lv * var_shock_factor, 1e-6)
        mut.latent_vars = lv

    # Shock bench_values for j > cutoff_step
    bv = getattr(mut, "bench_values_by_leg", None)
    if isinstance(bv, dict):
        for k, arr in bv.items():
            a2 = np.asarray(arr, dtype=float).copy()
            a2[cutoff_step + 1 :] *= 1.15
            bv[k] = a2
    elif bv is not None:
        a2 = np.asarray(bv, dtype=float).copy()
        if a2.ndim == 1:
            a2[cutoff_step + 1 :] *= 1.15
        else:
            a2[..., cutoff_step + 1 :] *= 1.15
        mut.bench_values_by_leg = a2

    # Shock obs_states ONLY for j > cutoff_step
    obs_list = getattr(mut, "obs_states", None)
    if obs_list is not None:
        new_obs = list(obs_list)
        for j in range(cutoff_step + 1, len(new_obs)):
            new_obs[j] = _mutate_obs_state(new_obs[j], float(spots_arr[j]), spot_shock_factor, cutoff_step)
        mut.obs_states = new_obs
    return mut


def verify_causality_non_anticipation(
    legs: Sequence[Any],
    path: Any,
    policy_factory: Callable[..., Any],
    *,
    config: Optional[Any] = None,
    cutoff_steps: Optional[Sequence[int]] = None,
    spot_shock_factor: float = 1.35,
    var_shock_factor: float = 2.50,
    mutate_latent_vars: bool = True,
) -> Dict[str, Any]:
    """Mutate future spots/quotes (``t > t_k``) and hidden latent variance on ``path``
    and verify every decision and fill at ``t <= t_k`` is **bitwise identical**.
    """
    from .oe90_ledger import LedgerConfig, run_path_ledger

    n_steps = len(path.times) - 1
    if config is None:
        obs0 = path.obs_states[0] if getattr(path, "obs_states", None) else None
        r0 = float(_attr_or_key(obs0, "rate", 0.04))
        q0 = float(_attr_or_key(obs0, "dividend", 0.01))
        config = LedgerConfig(rate=r0, dividend=q0, half_spread_bps=5.0, fixed_fee_usd=0.0)

    fill_delay = int(getattr(config, "fill_delay_steps", 0))

    if cutoff_steps is None:
        if n_steps >= 4:
            cutoff_steps = sorted({0, n_steps // 3, (2 * n_steps) // 3, n_steps - 2})
        else:
            cutoff_steps = list(range(max(n_steps - 1, 1)))

    # Determine how to invoke policy_factory (0 args vs 1 arg taking path)
    pf_sig = inspect.signature(policy_factory)
    req_pos = [
        p
        for p in pf_sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and p.default is inspect.Parameter.empty
    ]
    takes_path = len(req_pos) >= 1

    def _run_on(p_obj: Any) -> Any:
        bv = _total_bench_values(p_obj, legs)
        v0 = float(bv[0])
        pol = policy_factory(p_obj) if takes_path else policy_factory()
        decide = _wrap_policy_for_path(pol, p_obj)
        return _call_run_path_ledger(
            run_path_ledger,
            legs,
            p_obj.times,
            p_obj.spots,
            bv,
            decide,
            common_v0_usd=v0,
            config=config,
            policy_id="causality_check",
            path_id=int(getattr(p_obj, "path_id", 0)),
            obs_states=getattr(p_obj, "obs_states", None),
        )

    base_res = _run_on(path)
    mismatches: List[Dict[str, Any]] = []

    decision_fields = (
        "decision_status",
        "decision_reason",
        "model_available",
        "shares_before_div",
        "shares_pre_trade",
        "shares_post_trade",
        "trade_shares",
    )
    fill_fields = (
        "spot_fill",
        "cash_before_carry",
        "cash_pre_trade",
        "cash_post_trade",
        "hedge_cost_usd",
        "prop_cost_usd",
        "fixed_fee_usd",
    )

    checked: List[int] = []
    for k_cut in cutoff_steps:
        k_cut = int(k_cut)
        if k_cut < 0 or k_cut >= n_steps:
            continue
        checked.append(k_cut)
        mut_path = _mutate_simulated_path(
            path,
            k_cut,
            spot_shock_factor=spot_shock_factor,
            var_shock_factor=var_shock_factor,
            mutate_latent_vars=mutate_latent_vars,
        )
        mut_res = _run_on(mut_path)

        for j in range(0, k_cut + 1):
            ev_b = base_res.events[j]
            ev_m = mut_res.events[j]
            # Under causal k-1 -> k fill_delay == 1, step j executes step j-1's queued order at
            # spots[j] (so all decision and fill fields for j <= k_cut depend only on <= k_cut).
            fields_to_check = decision_fields if (fill_delay == 1 and j == k_cut) else (decision_fields + fill_fields)
            for fname in fields_to_check:
                vb = getattr(ev_b, fname)
                vm = getattr(ev_m, fname)
                if vb != vm:
                    mismatches.append(
                        {
                            "cutoff_step": k_cut,
                            "step_idx": j,
                            "field": fname,
                            "base_value": vb,
                            "mutated_value": vm,
                        }
                    )

    ok = len(mismatches) == 0 and len(checked) > 0
    return {
        "ok": ok,
        "causal": ok,
        "cutoffs_checked": checked,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:20],
    }


# --------------------------------------------------------------------------------------
# 4. Five Mandatory Bug-Injection Accounting Traps
# --------------------------------------------------------------------------------------

def run_bug_injection_traps() -> Dict[str, Any]:
    """Inject ALL 5 required accounting traps and prove ``reconcile_ledger_export`` /
    causality replay checks catch every single one:
      1. ``duplicated_fill``
      2. ``wrong_multiplier``
      3. ``wrong_dividend_sign``
      4. ``stale_quote`` (both stale fill quote AND future-price leakage into ``decide_fn``)
      5. ``double_settlement``
    """
    from .oe90_ledger import (
        DecisionRecord,
        LedgerConfig,
        OptionLeg,
        export_events_dict,
        run_path_ledger,
    )

    traps: Dict[str, Dict[str, Any]] = {}

    # Shared clean baseline: 2-step ITM short call with multiplier=100, r=0.05, q=0.02, 5 bps, $1 fee
    leg = OptionLeg("TRAP", "call", strike=100.0, expiry=0.5, quantity=-1.0, multiplier=100.0)
    legs_spec = [
        {"leg_id": "TRAP", "option_type": "call", "strike": 100.0, "expiry": 0.5, "quantity": -1.0, "multiplier": 100.0}
    ]
    cfg = LedgerConfig(rate=0.05, dividend=0.02, half_spread_bps=5.0, fixed_fee_usd=1.0)
    times = [0.0, 0.25, 0.5]
    spots = [100.0, 106.0, 112.0]
    bench = [800.0, 1000.0, 1200.0]
    targets = {0: 55.0, 1: 72.0}

    clean_res = _call_run_path_ledger(
        run_path_ledger,
        [leg],
        times,
        spots,
        bench,
        lambda k, *a, **kw: DecisionRecord(target_shares=targets[int(k)], status="rebalance", reason="trap_base"),
        common_v0_usd=800.0,
        config=cfg,
        policy_id="trap_clean",
    )
    clean_export = export_events_dict(clean_res)
    clean_rec = reconcile_ledger_export(clean_export, legs_spec, config=cfg)

    # --- Trap 1: duplicated_fill ---
    dup_exp = copy.deepcopy(clean_export)
    ev1_dup = copy.deepcopy(dup_exp["events"][1])
    dup_exp["events"].insert(2, ev1_dup)
    dup_rec = reconcile_ledger_export(dup_exp, legs_spec, config=cfg)
    traps["duplicated_fill"] = {
        "caught": not dup_rec["ok"],
        "violation_codes": dup_rec["violation_codes"],
    }

    # --- Trap 2: wrong_multiplier (payoff computed with multiplier=1 instead of 100) ---
    wm_exp = copy.deepcopy(clean_export)
    wrong_payoff = 12.0  # should be 1200.0!
    wm_exp["terminal_payoff_usd"] = wrong_payoff
    wm_exp["terminal_error_usd"] = wm_exp["final_cash_usd"] - wrong_payoff
    wm_exp["discounted_error_usd"] = math.exp(-cfg.rate * times[-1]) * wm_exp["terminal_error_usd"]
    wm_rec = reconcile_ledger_export(wm_exp, legs_spec, config=cfg)
    traps["wrong_multiplier"] = {
        "caught": (not wm_rec["ok"]) and ("terminal_payoff_mismatch" in wm_rec["violation_codes"]),
        "violation_codes": wm_rec["violation_codes"],
    }

    # --- Trap 3: wrong_dividend_sign (exp(-q*dt) instead of exp(+q*dt)) ---
    wd_exp = copy.deepcopy(clean_export)
    # Tamper step 1 shares_pre_trade to use -q instead of +q, and keep shares_post_trade / trade_shares locally plausible
    h0 = float(wd_exp["events"][0]["shares_post_trade"])
    dt1 = float(wd_exp["events"][1]["dt"])
    bad_h1_pre = h0 * math.exp(-cfg.dividend * dt1)
    wd_exp["events"][1]["shares_pre_trade"] = bad_h1_pre
    wd_exp["events"][1]["trade_shares"] = float(wd_exp["events"][1]["shares_post_trade"]) - bad_h1_pre
    wd_rec = reconcile_ledger_export(wd_exp, legs_spec, config=cfg)
    # Also verify caught even without explicit config (negative implied dividend yield)
    wd_rec_nocfg = reconcile_ledger_export(wd_exp, legs_spec)
    traps["wrong_dividend_sign"] = {
        "caught": (
            (not wd_rec["ok"])
            and ("dividend_reinvestment_mismatch" in wd_rec["violation_codes"])
            and (not wd_rec_nocfg["ok"])
        ),
        "violation_codes": wd_rec["violation_codes"],
        "violation_codes_no_config": wd_rec_nocfg["violation_codes"],
    }

    # --- Trap 4: stale_quote (4a: stale fill spot on step 1; 4b: future-price leakage into decide_fn) ---
    sq_exp = copy.deepcopy(clean_export)
    stale_s = float(sq_exp["events"][0]["spot"])  # 100.0 instead of 106.0!
    tr1 = float(sq_exp["events"][1]["trade_shares"])
    lam = cfg.half_spread_bps * 1e-4
    sq_exp["events"][1]["spot_fill"] = stale_s
    sq_exp["events"][1]["prop_cost_usd"] = lam * abs(tr1) * stale_s
    sq_exp["events"][1]["hedge_cost_usd"] = sq_exp["events"][1]["prop_cost_usd"] + cfg.fixed_fee_usd
    sq_exp["events"][1]["cash_post_trade"] = (
        float(sq_exp["events"][1]["cash_pre_trade"]) - tr1 * stale_s - sq_exp["events"][1]["hedge_cost_usd"]
    )
    sq_rec = reconcile_ledger_export(sq_exp, legs_spec, config=cfg)

    # 4b: Future-price leakage trap via verify_causality_non_anticipation
    class _MiniPath:
        def __init__(self) -> None:
            self.path_id = 0
            self.times = np.asarray(times, dtype=float)
            self.spots = np.asarray(spots, dtype=float)
            self.latent_vars = np.asarray([0.04, 0.045, 0.05], dtype=float)
            self.bench_values_by_leg = {"TRAP": np.asarray(bench, dtype=float)}
            self.obs_states = None

    def _leaky_policy_factory(p_obj: Any) -> Callable[..., Any]:
        def _leaky_decide(k: int, *args: Any, **kwargs: Any) -> Any:
            k_i = int(k)
            # Illegally peeks at future spot spots[k+1]!
            future_s = float(p_obj.spots[min(k_i + 1, len(p_obj.spots) - 1)])
            return DecisionRecord(target_shares=0.5 * future_s, status="rebalance", reason="leaky_future")
        return _leaky_decide

    leak_res = verify_causality_non_anticipation(
        [leg],
        _MiniPath(),
        _leaky_policy_factory,
        config=cfg,
        cutoff_steps=[0, 1],
    )
    traps["stale_quote"] = {
        "caught": (
            (not sq_rec["ok"])
            and ("stale_quote" in sq_rec["violation_codes"])
            and (not leak_res["causal"])
        ),
        "violation_codes": sq_rec["violation_codes"],
        "future_leakage_caught": not leak_res["causal"],
    }

    # --- Trap 5: double_settlement (payoff subtracted twice from terminal_error) ---
    ds_exp = copy.deepcopy(clean_export)
    payoff_clean = float(ds_exp["terminal_payoff_usd"])
    ds_exp["terminal_error_usd"] = float(ds_exp["final_cash_usd"]) - 2.0 * payoff_clean
    ds_exp["discounted_error_usd"] = math.exp(-cfg.rate * times[-1]) * ds_exp["terminal_error_usd"]
    ds_rec = reconcile_ledger_export(ds_exp, legs_spec, config=cfg)
    traps["double_settlement"] = {
        "caught": (not ds_rec["ok"]) and ("terminal_error_mismatch" in ds_rec["violation_codes"]),
        "violation_codes": ds_rec["violation_codes"],
    }

    all_caught = bool(clean_rec["ok"]) and all(t["caught"] for t in traps.values())
    return {
        "ok": all_caught,
        "baseline_clean_ok": bool(clean_rec["ok"]),
        "traps": traps,
    }


# --------------------------------------------------------------------------------------
# 5. Independent Albrecher-Heston Pricer (Composite Simpson & Trapezoidal Quadrature)
# --------------------------------------------------------------------------------------

def _albrecher_heston_cf_norm(
    u: np.ndarray,
    tau: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
) -> np.ndarray:
    """Albrecher et al. (2007) ``g_2`` characteristic function of ``ln(S_T / F)``."""
    iu = 1j * u
    beta = kappa - rho * xi * iu
    xi2 = xi * xi
    d = np.sqrt(beta * beta + xi2 * (u * u + iu))
    # Enforce principal branch Re(d) >= 0 so exp(-d * tau) strictly decays
    d = np.where(np.real(d) < 0.0, -d, d)
    g2 = (beta - d) / (beta + d)
    exp_dt = np.exp(-d * tau)
    one_m_g2e = 1.0 - g2 * exp_dt
    D = ((beta - d) / xi2) * ((1.0 - exp_dt) / one_m_g2e)
    C = (kappa * theta / xi2) * ((beta - d) * tau - 2.0 * np.log(one_m_g2e / (1.0 - g2)))
    return np.exp(C + D * v0)


def independent_heston_trapezoidal_call(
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
    *,
    u_max: Optional[float] = None,
    n_intervals: int = 4000,
    rule: str = "simpson",
) -> float:
    """Independent Albrecher-Heston European call pricer using composite Simpson
    or composite trapezoidal quadrature (distinct quadrature rule from Gauss-Legendre).
    """
    if S <= 0.0 or K <= 0.0:
        raise ValueError(f"S and K must be positive, got S={S}, K={K}")
    if tau <= 0.0:
        return float(max(S - K, 0.0))
    if v0 < 0.0 or theta < 0.0 or kappa <= 0.0 or xi < 0.0 or not (-1.0 < rho < 1.0):
        raise ValueError(
            f"Invalid Heston params: v0={v0}, kappa={kappa}, theta={theta}, xi={xi}, rho={rho}"
        )
    if xi <= 1e-5:
        # Exact deterministic-variance BSM limit (avoids 1/xi^2 float64 catastrophic cancellation)
        if kappa * tau < 1e-12:
            v_bar = v0
        else:
            v_bar = theta + (v0 - theta) * (1.0 - math.exp(-kappa * tau)) / (kappa * tau)
        return independent_bsm_price(S, K, tau, r, q, math.sqrt(max(v_bar, 0.0)), option_type="call")

    if rule not in ("simpson", "trapezoidal"):
        raise ValueError(f"rule must be 'simpson' or 'trapezoidal', got {rule!r}")
    n_int = int(n_intervals)
    if rule == "simpson" and n_int % 2 == 1:
        n_int += 1
    if n_int < 100:
        raise ValueError(f"n_intervals must be >= 100, got {n_intervals}")

    # Adaptive truncation ceiling for short maturities so characteristic tail is < 1e-12
    eff_var_t = max(0.5 * (v0 + theta) * tau, 1e-5)
    if u_max is None:
        u_max_val = float(min(max(250.0, 22.0 / math.sqrt(eff_var_t)), 2000.0))
    else:
        u_max_val = float(u_max)

    F = S * math.exp((r - q) * tau)
    k = math.log(K / F)

    h = u_max_val / n_int
    u = np.linspace(0.0, u_max_val, n_int + 1)
    u_eval = u.copy()
    u_eval[0] = 1e-8  # smooth removable-singularity evaluation at u -> 0+

    psi2 = _albrecher_heston_cf_norm(u_eval, tau, v0, kappa, theta, xi, rho)
    psi1 = _albrecher_heston_cf_norm(u_eval - 1j, tau, v0, kappa, theta, xi, rho)
    phase = np.exp(-1j * u_eval * k)
    f2 = np.real(phase * psi2 / (1j * u_eval))
    f1 = np.real(phase * psi1 / (1j * u_eval))

    if rule == "simpson":
        w = np.ones_like(u)
        w[1:-1:2] = 4.0
        w[2:-2:2] = 2.0
        scale = h / (3.0 * math.pi)
    else:
        w = np.ones_like(u)
        w[0] = 0.5
        w[-1] = 0.5
        scale = h / math.pi

    p1 = 0.5 + scale * float(np.dot(w, f1))
    p2 = 0.5 + scale * float(np.dot(w, f2))
    price = S * math.exp(-q * tau) * p1 - K * math.exp(-r * tau) * p2
    lower_bound = max(S * math.exp(-q * tau) - K * math.exp(-r * tau), 0.0)
    return float(max(price, lower_bound))


def independent_heston_trapezoidal_put(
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
    *,
    u_max: Optional[float] = None,
    n_intervals: int = 4000,
    rule: str = "simpson",
) -> float:
    """Independent Albrecher-Heston European put pricer via exact put-call parity."""
    c = independent_heston_trapezoidal_call(
        S, K, tau, r, q, v0, kappa, theta, xi, rho, u_max=u_max, n_intervals=n_intervals, rule=rule
    )
    if tau <= 0.0:
        return float(max(K - S, 0.0))
    p = c - S * math.exp(-q * tau) + K * math.exp(-r * tau)
    lower_bound = max(K * math.exp(-r * tau) - S * math.exp(-q * tau), 0.0)
    return float(max(p, lower_bound))


# --------------------------------------------------------------------------------------
# 6. Stratified C++ bsm_pricer_cli Parity Check
# --------------------------------------------------------------------------------------

DEFAULT_CPP_PARITY_SAMPLES: Tuple[Dict[str, Any], ...] = (
    {"option_type": "call", "spot": 100.0, "strike": 100.0, "tau": 1.0, "rate": 0.05, "dividend": 0.0, "sigma": 0.20},
    {"option_type": "put", "spot": 100.0, "strike": 100.0, "tau": 1.0, "rate": 0.05, "dividend": 0.0, "sigma": 0.20},
    {"option_type": "call", "spot": 100.0, "strike": 100.0, "tau": 0.25, "rate": 0.04, "dividend": 0.01, "sigma": 0.22},
    {"option_type": "put", "spot": 100.0, "strike": 95.0, "tau": 0.25, "rate": 0.04, "dividend": 0.01, "sigma": 0.22},
    {"option_type": "call", "spot": 100.0, "strike": 75.0, "tau": 0.25, "rate": 0.04, "dividend": 0.01, "sigma": 0.25},
    {"option_type": "put", "spot": 100.0, "strike": 130.0, "tau": 0.50, "rate": 0.04, "dividend": 0.02, "sigma": 0.30},
    {"option_type": "call", "spot": 100.0, "strike": 120.0, "tau": 1.0 / 252.0, "rate": 0.04, "dividend": 0.01, "sigma": 0.45},
    {"option_type": "call", "spot": 100.0, "strike": 100.0, "tau": 3.0 / 252.0, "rate": 0.04, "dividend": 0.01, "sigma": 0.20},
    {"option_type": "put", "spot": 100.0, "strike": 100.0, "tau": 3.0 / 252.0, "rate": 0.04, "dividend": 0.01, "sigma": 0.20},
    {"option_type": "call", "spot": 100.0, "strike": 90.0, "tau": 2.0, "rate": 0.01, "dividend": 0.04, "sigma": 0.15},
    {"option_type": "put", "spot": 100.0, "strike": 110.0, "tau": 2.0, "rate": 0.01, "dividend": 0.04, "sigma": 0.15},
    {"option_type": "call", "spot": 250.5, "strike": 240.0, "tau": 0.75, "rate": 0.0, "dividend": 0.0, "sigma": 0.08},
    {"option_type": "put", "spot": 250.5, "strike": 265.0, "tau": 0.75, "rate": 0.0, "dividend": 0.0, "sigma": 0.65},
    {"option_type": "call", "spot": 85.0, "strike": 108.0, "tau": 0.50, "rate": 0.05, "dividend": 0.03, "sigma": 0.55},
    {"option_type": "put", "spot": 115.0, "strike": 92.0, "tau": 0.10, "rate": 0.03, "dividend": 0.015, "sigma": 0.35},
)


def _normalize_parity_sample(sample: Any) -> Tuple[str, float, float, float, float, float, float]:
    if isinstance(sample, Mapping):
        opt = str(sample.get("option_type", sample.get("type", "call"))).lower()
        S = float(sample.get("spot", sample.get("S")))
        K = float(sample.get("strike", sample.get("K")))
        tau = float(sample.get("tau", sample.get("expiry", sample.get("T"))))
        r = float(sample.get("rate", sample.get("r", 0.0)))
        q = float(sample.get("dividend", sample.get("q", 0.0)))
        sigma = float(sample.get("sigma", sample.get("vol")))
        return opt, S, K, tau, r, q, sigma
    if isinstance(sample, Sequence) and len(sample) == 7:
        opt, S, K, tau, r, q, sigma = sample
        return str(opt).lower(), float(S), float(K), float(tau), float(r), float(q), float(sigma)
    raise ValueError(f"Unsupported parity sample format: {sample!r}")


def verify_cpp_bsm_parity(
    pricer_bin: Any,
    samples: Optional[Sequence[Any]] = None,
    *,
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """Stratified parity check comparing ``oe90_dynamics.bsm_price`` and ``bsm_greeks``
    against the compiled C++17 ``bsm_pricer_cli`` binary via ``BatchPricerBridge``.

    Note on vega units: ``bsm_pricer_cli`` reports ``vega`` in ``per_0.01_vol``
    whereas ``oe90_dynamics.bsm_greeks`` reports ``vega_raw`` (per ``1.0`` vol,
    i.e., ``vega_raw / 100.0 == cpp_vega``).
    """
    from .oe90_dynamics import bsm_greeks, bsm_price
    from .pricer_bridge import BatchPricerBridge, european_price_request

    sample_list = list(DEFAULT_CPP_PARITY_SAMPLES if samples is None else samples)
    norm_samples = [_normalize_parity_sample(s) for s in sample_list]

    reqs = [
        european_price_request(opt, S, K, tau, r, q, sigma)
        for (opt, S, K, tau, r, q, sigma) in norm_samples
    ]
    bridge = BatchPricerBridge(pricer_bin)
    cpp_rows = bridge.run(reqs)

    max_diff = {"price": 0.0, "greeks_price": 0.0, "delta": 0.0, "gamma": 0.0, "vega_per_001": 0.0}
    failures: List[Dict[str, Any]] = []

    for idx, ((opt, S, K, tau, r, q, sigma), cpp) in enumerate(zip(norm_samples, cpp_rows)):
        py_p = float(bsm_price(S, K, tau, r, q, sigma, option_type=opt))
        py_g = bsm_greeks(S, K, tau, r, q, sigma, option_type=opt)

        diffs = {
            "price": abs(py_p - float(cpp["price"])),
            "greeks_price": abs(float(py_g["price"]) - float(cpp["price"])),
            "delta": abs(float(py_g["delta"]) - float(cpp["delta"])),
            "gamma": abs(float(py_g["gamma"]) - float(cpp["gamma"])),
            "vega_per_001": abs(float(py_g["vega_raw"]) / 100.0 - float(cpp["vega"])),
        }
        for k, d in diffs.items():
            max_diff[k] = max(max_diff[k], d)
            if not math.isfinite(d) or d > tol:
                failures.append(
                    {
                        "sample_idx": idx,
                        "metric": k,
                        "abs_diff": d,
                        "sample": {"option_type": opt, "S": S, "K": K, "tau": tau, "r": r, "q": q, "sigma": sigma},
                    }
                )

    return {
        "ok": len(failures) == 0 and len(norm_samples) > 0,
        "n_samples": len(norm_samples),
        "n_subprocesses": bridge.n_subprocesses,
        "tol": tol,
        "max_abs_diff": max_diff,
        "failures": failures,
    }


# --------------------------------------------------------------------------------------
# 7. Frictionless Convergence Verification (Common Fine Brownian Paths + Paired Bootstrap)
# --------------------------------------------------------------------------------------

def verify_frictionless_convergence(
    n_paths: int = 60,
    step_counts: Sequence[int] = (21, 63, 189),
    *,
    T: float = 0.25,
    S0: float = 100.0,
    K: float = 100.0,
    r: float = 0.04,
    q: float = 0.01,
    sigma: float = 0.22,
    eq_risk_prem: float = 0.04,
    multiplier: float = 100.0,
    seed: int = 20260910,
    n_boot: int = 2000,
    boot_seed: int = 20260999,
) -> Dict[str, Any]:
    """Verify frictionless BSM delta-hedging RMSE strictly decreases as ``dt`` shrinks
    on common fine Brownian paths under ``R1_BSM_MATCHED`` (``half_spread_bps=0, fixed_fee=0``)
    with paired path-level nonparametric bootstrap 95% CIs (without requiring every individual
    path to improve monotonically).
    """
    from .oe90_dynamics import bsm_greeks, bsm_price
    from .oe90_ledger import DecisionRecord, LedgerConfig, OptionLeg, run_path_ledger

    counts = tuple(int(c) for c in step_counts)
    if len(counts) < 2 or any(c <= 0 for c in counts) or list(counts) != sorted(set(counts)):
        raise ValueError(f"step_counts must be strictly increasing positive integers, got {step_counts!r}")

    fine_steps = 1
    for c in counts:
        fine_steps = math.lcm(fine_steps, c)

    dt_fine = T / fine_steps
    mu = r - q + eq_risk_prem
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((int(n_paths), fine_steps))
    log_inc = (mu - 0.5 * sigma * sigma) * dt_fine + sigma * math.sqrt(dt_fine) * z
    log_s = np.concatenate([np.zeros((int(n_paths), 1), dtype=float), np.cumsum(log_inc, axis=1)], axis=1)
    spots_fine = S0 * np.exp(log_s)
    times_fine = np.linspace(0.0, T, fine_steps + 1)

    leg = OptionLeg("CONV_CALL", "call", strike=K, expiry=T, quantity=-1.0, multiplier=multiplier)
    cfg = LedgerConfig(rate=r, dividend=q, half_spread_bps=0.0, fixed_fee_usd=0.0)
    common_v0 = float(bsm_price(S0, K, T, r, q, sigma, option_type="call")) * multiplier

    errors_by_step: Dict[int, np.ndarray] = {}
    per_step_metrics: Dict[int, Dict[str, float]] = {}

    for n_st in counts:
        stride = fine_steps // n_st
        idx = np.arange(0, fine_steps + 1, stride, dtype=int)
        t_sub = times_fine[idx]
        errs = np.empty(int(n_paths), dtype=float)

        for p_idx in range(int(n_paths)):
            s_sub = spots_fine[p_idx, idx]
            bench_sub = np.array(
                [
                    float(bsm_price(float(s_sub[k]), K, max(T - float(t_sub[k]), 0.0), r, q, sigma, option_type="call"))
                    * multiplier
                    for k in range(n_st + 1)
                ],
                dtype=float,
            )

            def _bsm_decide(k: int, *args: Any, _s: np.ndarray = s_sub, _t: np.ndarray = t_sub, **kwargs: Any) -> Any:
                k_i = int(k)
                tau_k = max(T - float(_t[k_i]), 0.0)
                g = bsm_greeks(float(_s[k_i]), K, tau_k, r, q, sigma, option_type="call")
                target = multiplier * float(g["delta"])
                return DecisionRecord(
                    target_shares=target,
                    status="rebalance",
                    reason="r1_bsm_exact",
                    raw_delta_per_unit=float(g["delta"]),
                    model_available=True,
                )

            res = _call_run_path_ledger(
                run_path_ledger,
                [leg],
                t_sub,
                s_sub,
                bench_sub,
                _bsm_decide,
                common_v0_usd=common_v0,
                config=cfg,
                policy_id=f"R1_BSM_n{n_st}",
                path_id=p_idx,
            )
            errs[p_idx] = float(res.discounted_error_usd)

        errors_by_step[n_st] = errs
        per_step_metrics[n_st] = {
            "dt": T / n_st,
            "rmse_usd": float(np.sqrt(np.mean(errs * errs))),
            "mean_error_usd": float(np.mean(errs)),
            "std_error_usd": float(np.std(errs, ddof=1)) if len(errs) > 1 else 0.0,
            "max_abs_error_usd": float(np.max(np.abs(errs))),
        }

    # Paired nonparametric bootstrap across adjacent step counts
    boot_rng = np.random.default_rng(int(boot_seed))
    boot_idx = boot_rng.integers(0, int(n_paths), size=(int(n_boot), int(n_paths)))

    pairwise: List[Dict[str, Any]] = []
    all_improved = True
    for n_coarse, n_fine in zip(counts[:-1], counts[1:]):
        ec = errors_by_step[n_coarse]
        ef = errors_by_step[n_fine]
        rmse_c = per_step_metrics[n_coarse]["rmse_usd"]
        rmse_f = per_step_metrics[n_fine]["rmse_usd"]
        diff_pt = rmse_c - rmse_f
        ratio_pt = rmse_f / rmse_c if rmse_c > 0.0 else float("nan")

        boot_rmse_c = np.sqrt(np.mean(ec[boot_idx] ** 2, axis=1))
        boot_rmse_f = np.sqrt(np.mean(ef[boot_idx] ** 2, axis=1))
        boot_diff = boot_rmse_c - boot_rmse_f
        ci_lo, ci_hi = [float(x) for x in np.quantile(boot_diff, [0.025, 0.975])]
        ci_excl_zero = ci_lo > 0.0
        frac_path_imp = float(np.mean(np.abs(ef) < np.abs(ec)))

        if not (diff_pt > 0.0 and ci_excl_zero):
            all_improved = False

        pairwise.append(
            {
                "n_coarse": n_coarse,
                "n_fine": n_fine,
                "rmse_coarse_usd": rmse_c,
                "rmse_fine_usd": rmse_f,
                "rmse_diff_usd": diff_pt,
                "rmse_ratio": ratio_pt,
                "theoretical_sqrt_dt_ratio": math.sqrt(n_coarse / n_fine),
                "ci_95_low_usd": ci_lo,
                "ci_95_high_usd": ci_hi,
                "ci_excludes_zero": ci_excl_zero,
                "fraction_paths_improved": frac_path_imp,
            }
        )

    return {
        "ok": all_improved,
        "n_paths": int(n_paths),
        "fine_steps": fine_steps,
        "step_counts": list(counts),
        "common_v0_usd": common_v0,
        "per_step_metrics": per_step_metrics,
        "pairwise_comparisons": pairwise,
    }
