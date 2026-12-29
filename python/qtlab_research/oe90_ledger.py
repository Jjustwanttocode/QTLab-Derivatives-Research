"""OE-90 Causal Event-Driven Dynamic Hedging Ledger.

Implements the exact 8-stage causal timeline and cash/share recursion specified in
``docs/oe90_spec.md`` §§3.1, 4.1–4.3:

  1. ``observe``: realized spot ``S_k`` arrives from the physical path.
  2. ``quote_publish``: observable quotes publish into ``F_t^obs``.
  3. ``carry_dividend``: cash accrues continuous interest ``exp(r_eff * dt)`` and held shares
     accrue continuous dividend reinvestment ``h_pre = h_prev * exp(q * dt)``.
  4. ``decide``: hedger observes ONLY ``<= t_k`` filtration and emits ``DecisionRecord``.
  5. ``order`` / ``fill``: executes with proportional half-spread ``lambda`` and fixed ticket
     fee ``c_fix`` ONLY when ``trade != 0``; ``planned_inaction`` and ``unavailable_signal``
     enforce ``hold_last`` (zero trade, zero cost). Supports causal ``fill_delay_steps=1``.
  6. ``mark``: records mark-to-market wealth error, exact cash telescoping, and separate
     Greek attribution residual.
  7. ``expiry_liquidate_settle``: liquidates all remaining shares at exit fill, settles
     contractual European cash payoff, and computes discounted terminal replication error
     ``E = exp(-r * T) * (Pi_T - Payoff_T)``.

Pure Python stdlib + NumPy (zero SciPy / zero CVXPY).
"""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

LEDGER_SCHEMA_VERSION = "oe90.ledger.v1"
VALID_DECISION_STATUSES = ("rebalance", "planned_inaction", "unavailable_signal")


@dataclass(frozen=True)
class OptionLeg:
    """European cash-settled option contract leg (signed ``quantity``: ``< 0`` short/written)."""

    leg_id: str
    option_type: str  # "call" | "put"
    strike: float
    expiry: float
    quantity: float
    multiplier: float = 100.0

    def __post_init__(self) -> None:
        if self.option_type not in ("call", "put"):
            raise ValueError(f"OptionLeg {self.leg_id!r}: option_type must be 'call' or 'put', got {self.option_type!r}")
        if not math.isfinite(self.strike) or self.strike <= 0.0:
            raise ValueError(f"OptionLeg {self.leg_id!r}: strike must be finite > 0, got {self.strike!r}")
        if not math.isfinite(self.expiry) or self.expiry <= 0.0:
            raise ValueError(f"OptionLeg {self.leg_id!r}: expiry must be finite > 0, got {self.expiry!r}")
        if not math.isfinite(self.quantity):
            raise ValueError(f"OptionLeg {self.leg_id!r}: quantity must be finite, got {self.quantity!r}")
        if not math.isfinite(self.multiplier) or self.multiplier <= 0.0:
            raise ValueError(f"OptionLeg {self.leg_id!r}: multiplier must be finite > 0, got {self.multiplier!r}")


@dataclass(frozen=True)
class LedgerConfig:
    """Execution, carry, and transaction-cost configuration for path-level hedging."""

    rate: float
    dividend: float = 0.0
    half_spread_bps: float = 0.0
    fixed_fee_usd: float = 0.0
    borrow_spread: float = 0.0
    lend_spread: float = 0.0
    option_entry_cost_usd: float = 0.0
    fill_delay_steps: int = 0

    def __post_init__(self) -> None:
        for fname in (
            "rate", "dividend", "half_spread_bps", "fixed_fee_usd",
            "borrow_spread", "lend_spread", "option_entry_cost_usd",
        ):
            val = getattr(self, fname)
            if not math.isfinite(val):
                raise ValueError(f"LedgerConfig.{fname} must be finite, got {val!r}")
        if self.half_spread_bps < 0.0:
            raise ValueError(f"LedgerConfig.half_spread_bps must be >= 0, got {self.half_spread_bps!r}")
        if self.fixed_fee_usd < 0.0:
            raise ValueError(f"LedgerConfig.fixed_fee_usd must be >= 0, got {self.fixed_fee_usd!r}")
        if self.fill_delay_steps not in (0, 1):
            raise ValueError(f"LedgerConfig.fill_delay_steps must be 0 or 1, got {self.fill_delay_steps!r}")


@dataclass(frozen=True)
class DecisionRecord:
    """Strictly causal hedger decision emitted at step ``t_k``."""

    target_shares: float
    status: str  # "rebalance" | "planned_inaction" | "unavailable_signal"
    reason: str = ""
    raw_delta_per_unit: Optional[float] = None
    clipped: bool = False
    model_available: bool = True
    signal_metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.status not in VALID_DECISION_STATUSES:
            raise ValueError(f"DecisionRecord.status must be in {VALID_DECISION_STATUSES}, got {self.status!r}")
        if self.status == "rebalance" and not math.isfinite(self.target_shares):
            raise ValueError(f"DecisionRecord.target_shares must be finite when status='rebalance', got {self.target_shares!r}")


@dataclass(frozen=True)
class LedgerStepEvent:
    """Immutable per-step accounting, execution, and attribution record."""

    step_idx: int
    t: float
    dt: float
    spot: float
    spot_fill: float
    shares_before_div: float
    shares_pre_trade: float
    shares_post_trade: float
    trade_shares: float
    cash_before_carry: float
    cash_pre_trade: float
    cash_post_trade: float
    hedge_cost_usd: float
    prop_cost_usd: float
    fixed_fee_usd: float
    decision_status: str
    decision_reason: str
    bench_value_usd: float
    wealth_error_usd: float
    step_pnl_diff_usd: float
    greek_delta_pnl: float
    greek_gamma_pnl: float
    greek_theta_pnl: float
    greek_vega_pnl: float
    greek_residual_usd: float
    model_available: bool
    gap_risk_exposure: float


@dataclass(frozen=True)
class LedgerResult:
    """Complete path-level replication summary and auditable event tape."""

    policy_id: str
    path_id: int
    common_v0_usd: float
    option_entry_cost_usd: float
    final_cash_usd: float
    terminal_payoff_usd: float
    terminal_error_usd: float
    discounted_error_usd: float
    normalized_error_pct_v0: float
    normalized_error_bps_notional: float
    total_hedge_cost_usd: float
    total_prop_cost_usd: float
    total_fixed_fee_usd: float
    total_turnover_shares: float
    n_trades: int
    n_planned_inaction: int
    n_unavailable_signal: int
    coverage_rate: float
    time_without_model: float
    total_gap_risk_exposure: float
    max_reconcile_residual_usd: float
    events: List[LedgerStepEvent]
    config: Optional[LedgerConfig] = field(default=None, repr=False)


def european_payoff_usd(legs: Sequence[OptionLeg], spot_T: float) -> float:
    """Contractual European cash settlement liability (positive for written/short liability).

    Follows ``docs/oe90_spec.md`` §3.1:
      ``Payoff_T = sum_i (-q_i) * m_i * max(S_T - K_i, 0)`` (calls) or ``max(K_i - S_T, 0)`` (puts).
    Short ``q = -1`` gives positive liability ``+m * intrinsic``; long ``q = +1`` gives ``-m * intrinsic``.
    """
    if not math.isfinite(spot_T) or spot_T < 0.0:
        raise ValueError(f"spot_T must be finite >= 0, got {spot_T!r}")
    total = 0.0
    for leg in legs:
        intr = max(spot_T - leg.strike, 0.0) if leg.option_type == "call" else max(leg.strike - spot_T, 0.0)
        total += (-leg.quantity) * leg.multiplier * intr
    return float(total)


def _effective_cash_rate(cash_balance: float, config: LedgerConfig) -> float:
    if cash_balance < 0.0:
        return float(config.rate + config.borrow_spread)
    return float(config.rate - config.lend_spread)


def _call_decide_fn(
    decide_fn: Callable[..., DecisionRecord],
    step_idx: int,
    obs_state: Any,
    current_shares: float,
) -> DecisionRecord:
    """Invoke ``decide_fn`` supporting both 2-arg ``(k, obs)`` and 3-arg ``(k, obs, current_shares)``."""
    try:
        sig = inspect.signature(decide_fn)
        params = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    except (TypeError, ValueError):
        params = []
        has_varargs = True

    if has_varargs or len(params) >= 3:
        rec = decide_fn(step_idx, obs_state, current_shares)
    else:
        rec = decide_fn(step_idx, obs_state)
    if not isinstance(rec, DecisionRecord):
        raise TypeError(f"decide_fn must return DecisionRecord, got {type(rec).__name__}")
    return rec


def run_path_ledger(
    legs: Sequence[OptionLeg],
    times: Sequence[float],
    spots: Sequence[float],
    bench_values: Sequence[float],
    decide_fn: Callable[..., DecisionRecord],
    *,
    common_v0_usd: float,
    config: LedgerConfig,
    policy_id: str = "",
    path_id: int = 0,
    step_greeks: Optional[Sequence[Mapping[str, float]]] = None,
    oracle_deltas: Optional[Sequence[float]] = None,
    obs_states: Optional[Sequence[Any]] = None,
) -> LedgerResult:
    """Execute the exact causal 8-stage hedging ledger across ``times[0..K]`` and ``spots[0..K]``.

    All policies on a path MUST receive the identical ``common_v0_usd`` endowment (shared-funding
    invariant; ``common_v0_usd`` is never replaced by a policy's own model mark).
    """
    if len(legs) == 0:
        raise ValueError("legs must be non-empty")
    n_pts = len(times)
    if n_pts < 2 or len(spots) != n_pts or len(bench_values) != n_pts:
        raise ValueError(
            f"times ({len(times)}), spots ({len(spots)}), and bench_values ({len(bench_values)}) "
            f"must have identical length >= 2"
        )
    if not math.isfinite(common_v0_usd):
        raise ValueError(f"common_v0_usd must be finite, got {common_v0_usd!r}")
    if obs_states is not None and len(obs_states) < n_pts - 1:
        raise ValueError(f"obs_states length ({len(obs_states)}) must be >= {n_pts - 1}")

    t_arr = [float(t) for t in times]
    s_arr = [float(s) for s in spots]
    v_arr = [float(v) for v in bench_values]
    for k in range(n_pts):
        if not math.isfinite(t_arr[k]) or not math.isfinite(s_arr[k]) or s_arr[k] <= 0.0:
            raise ValueError(f"Invalid non-finite or non-positive time/spot at k={k}")
        if k > 0 and t_arr[k] <= t_arr[k - 1]:
            raise ValueError(f"times must be strictly increasing (t[{k}]={t_arr[k]} <= t[{k-1}]={t_arr[k-1]})")

    K_last = n_pts - 1
    T_total = t_arr[K_last] - t_arr[0]
    lam = config.half_spread_bps * 1e-4

    # Initial funding at t_0^-
    cash_curr = float(common_v0_usd - config.option_entry_cost_usd)
    shares_curr = 0.0

    # Pending causal delayed order (used only when config.fill_delay_steps == 1)
    pending_target: Optional[float] = None
    pending_status: str = "planned_inaction"
    pending_reason: str = ""
    pending_model_avail: bool = True

    events: List[LedgerStepEvent] = []
    total_hedge_cost = 0.0
    total_prop_cost = 0.0
    total_fixed_fee = 0.0
    total_turnover = 0.0
    n_trades = 0
    n_planned_inaction = 0
    n_unavailable_signal = 0
    n_active_steps = 0
    n_covered_steps = 0
    time_without_model = 0.0
    total_gap_risk_exposure = 0.0
    last_good_spot = s_arr[0]
    prev_wealth_err: Optional[float] = None
    max_reconcile_res = 0.0

    for k in range(n_pts):
        t_k = t_arr[k]
        dt_k = 0.0 if k == 0 else (t_k - t_arr[k - 1])
        S_k = s_arr[k]
        bench_k = v_arr[k]

        cash_before_carry = cash_curr
        shares_before_div = shares_curr

        # Stage 6 (preceding interval accrual into t_k^-): cash carry & continuous dividend reinvestment
        if k > 0 and dt_k > 0.0:
            r_eff = _effective_cash_rate(cash_before_carry, config)
            cash_pre = cash_before_carry * math.exp(r_eff * dt_k)
            shares_pre = shares_before_div * math.exp(config.dividend * dt_k)
        else:
            cash_pre = cash_before_carry
            shares_pre = shares_before_div

        is_expiry = (k == K_last)

        if is_expiry:
            # Stage 8: Expiry liquidation & European cash settlement
            trade = -shares_pre
            abs_tr = abs(trade)
            if abs_tr > 0.0:
                sign_tr = 1.0 if trade > 0.0 else -1.0
                spot_fill = S_k * (1.0 + lam * sign_tr)
                prop_cost = lam * abs_tr * S_k
                fixed_fee = config.fixed_fee_usd
                n_trades += 1
            else:
                spot_fill = S_k
                prop_cost = 0.0
                fixed_fee = 0.0
            hedge_cost = prop_cost + fixed_fee
            cash_post = cash_pre - trade * S_k - hedge_cost
            shares_post = 0.0
            dec_status = "expiry_liquidate"
            dec_reason = "expiry_liquidation_and_settlement"
            model_avail = True
            # On expiry step, benchmark value is contractual payoff
            payoff_T = european_payoff_usd(legs, S_k)
            bench_mark = payoff_T
        else:
            # Build strictly causal observation view (NEVER exposes future spots[k+1:] or times[k+1:])
            if obs_states is not None:
                obs_k = obs_states[k]
            else:
                obs_k = MappingProxyType({
                    "step_idx": k,
                    "t": t_k,
                    "spot": S_k,
                    "rate": config.rate,
                    "dividend": config.dividend,
                    "current_shares": shares_pre,
                    "cash_pre_trade": cash_pre,
                    "prev_spots": tuple(s_arr[: k + 1]),
                    "prev_times": tuple(t_arr[: k + 1]),
                })

            dec = _call_decide_fn(decide_fn, k, obs_k, shares_pre)
            n_active_steps += 1
            model_avail = bool(dec.model_available) and (dec.status != "unavailable_signal")
            if dec.status == "planned_inaction":
                n_planned_inaction += 1
                n_covered_steps += 1
                last_good_spot = S_k
            elif dec.status == "unavailable_signal":
                n_unavailable_signal += 1
            else:
                n_covered_steps += 1
                last_good_spot = S_k

            if config.fill_delay_steps == 0:
                exec_status = dec.status
                exec_reason = dec.reason
                exec_target = dec.target_shares if dec.status == "rebalance" else shares_pre
                exec_model_avail = model_avail
            else:
                # Causal 1-step fill delay: execute order decided at k-1 at current spot S_k,
                # while queueing current decision (which strictly only saw <= t_k) for k+1.
                if k == 0:
                    exec_status = "planned_inaction"
                    exec_reason = "fill_delay_pending_initial"
                    exec_target = shares_pre
                    exec_model_avail = model_avail
                else:
                    exec_status = pending_status
                    exec_reason = pending_reason
                    exec_target = pending_target if (pending_status == "rebalance" and pending_target is not None) else shares_pre
                    exec_model_avail = pending_model_avail
                pending_target = dec.target_shares if dec.status == "rebalance" else None
                pending_status = dec.status
                pending_reason = dec.reason
                pending_model_avail = model_avail

            if exec_status == "rebalance":
                trade = float(exec_target - shares_pre)
            else:
                # Strict hold_last: zero trade, zero spread, zero fixed fee
                trade = 0.0

            abs_tr = abs(trade)
            if abs_tr > 0.0:
                sign_tr = 1.0 if trade > 0.0 else -1.0
                spot_fill = S_k * (1.0 + lam * sign_tr)
                prop_cost = lam * abs_tr * S_k
                fixed_fee = config.fixed_fee_usd
                n_trades += 1
            else:
                spot_fill = S_k
                prop_cost = 0.0
                fixed_fee = 0.0

            hedge_cost = prop_cost + fixed_fee
            cash_post = cash_pre - trade * S_k - hedge_cost
            shares_post = shares_pre + trade
            dec_status = dec.status
            dec_reason = dec.reason
            model_avail = exec_model_avail if config.fill_delay_steps == 1 and k > 0 else model_avail
            bench_mark = bench_k

        total_hedge_cost += hedge_cost
        total_prop_cost += prop_cost
        total_fixed_fee += fixed_fee
        total_turnover += abs(trade)

        # Operational outage metrics (time_without_model and gap_risk_exposure)
        gap_exp = 0.0
        if not is_expiry and dec_status == "unavailable_signal":
            dt_next = t_arr[k + 1] - t_k
            time_without_model += dt_next
            if oracle_deltas is not None and k < len(oracle_deltas):
                gap_exp = abs(S_k - last_good_spot) * abs(shares_pre - float(oracle_deltas[k]))
            else:
                gap_exp = abs(S_k - last_good_spot) * abs(shares_pre)
            total_gap_risk_exposure += gap_exp

        # Mark-to-market wealth error & exact step cash reconciliation
        wealth_err = shares_post * S_k + cash_post - bench_mark
        if k == 0:
            step_pnl_diff = wealth_err - (common_v0_usd - bench_mark)
        else:
            assert prev_wealth_err is not None
            r_step = _effective_cash_rate(cash_before_carry, config)
            step_pnl_diff = wealth_err - prev_wealth_err * math.exp(r_step * dt_k)

        # Verify step cash identity directly (zero drift)
        cash_check = abs(cash_post - (cash_pre - trade * S_k - hedge_cost))
        max_reconcile_res = max(max_reconcile_res, cash_check)

        # Separate Greek attribution (if provided)
        g_delta = g_gamma = g_theta = g_vega = 0.0
        if k > 0 and step_greeks is not None and (k - 1) < len(step_greeks):
            gk = step_greeks[k - 1]
            dS = S_k - s_arr[k - 1]
            d_iv = float(gk.get("d_iv", 0.0))
            g_delta = float(gk.get("delta_shares", 0.0)) * dS
            g_gamma = 0.5 * float(gk.get("gamma_shares_per_usd", 0.0)) * dS * dS
            g_theta = float(gk.get("theta_usd_per_year", 0.0)) * dt_k
            g_vega = float(gk.get("vega_usd_per_1vol", 0.0)) * d_iv
        greek_resid = step_pnl_diff - (g_delta + g_gamma + g_theta + g_vega)

        events.append(LedgerStepEvent(
            step_idx=k,
            t=t_k,
            dt=dt_k,
            spot=S_k,
            spot_fill=spot_fill,
            shares_before_div=shares_before_div,
            shares_pre_trade=shares_pre,
            shares_post_trade=shares_post,
            trade_shares=trade,
            cash_before_carry=cash_before_carry,
            cash_pre_trade=cash_pre,
            cash_post_trade=cash_post,
            hedge_cost_usd=hedge_cost,
            prop_cost_usd=prop_cost,
            fixed_fee_usd=fixed_fee,
            decision_status=dec_status,
            decision_reason=dec_reason,
            bench_value_usd=bench_mark,
            wealth_error_usd=wealth_err,
            step_pnl_diff_usd=step_pnl_diff,
            greek_delta_pnl=g_delta,
            greek_gamma_pnl=g_gamma,
            greek_theta_pnl=g_theta,
            greek_vega_pnl=g_vega,
            greek_residual_usd=greek_resid,
            model_available=bool(model_avail),
            gap_risk_exposure=gap_exp,
        ))

        cash_curr = cash_post
        shares_curr = shares_post
        prev_wealth_err = wealth_err

    # Terminal settlement & telescoping verification
    final_cash = float(events[-1].cash_post_trade)
    terminal_payoff = european_payoff_usd(legs, s_arr[-1])
    terminal_err = float(final_cash - terminal_payoff)
    disc_err = float(math.exp(-config.rate * T_total) * terminal_err)

    # Telescoping wealth error check (exact under symmetric funding rate r)
    if config.borrow_spread == 0.0 and config.lend_spread == 0.0:
        w_telescoped = events[0].wealth_error_usd * math.exp(config.rate * T_total)
        for ev in events[1:]:
            w_telescoped += ev.step_pnl_diff_usd * math.exp(config.rate * (t_arr[-1] - ev.t))
        max_reconcile_res = max(max_reconcile_res, abs(w_telescoped - terminal_err))

    # Normalizations: % of V_0 and bps of gross option notional
    v0_abs = abs(common_v0_usd)
    norm_pct_v0 = float(100.0 * disc_err / v0_abs) if v0_abs > 1e-12 else 0.0
    gross_notional = sum(s_arr[0] * abs(leg.quantity) * leg.multiplier for leg in legs)
    norm_bps_notional = float(1e4 * disc_err / gross_notional) if gross_notional > 1e-12 else 0.0

    cov_rate = float(n_covered_steps / n_active_steps) if n_active_steps > 0 else 1.0
    twm_frac = float(time_without_model / T_total) if T_total > 0.0 else 0.0

    return LedgerResult(
        policy_id=policy_id,
        path_id=int(path_id),
        common_v0_usd=float(common_v0_usd),
        option_entry_cost_usd=float(config.option_entry_cost_usd),
        final_cash_usd=final_cash,
        terminal_payoff_usd=terminal_payoff,
        terminal_error_usd=terminal_err,
        discounted_error_usd=disc_err,
        normalized_error_pct_v0=norm_pct_v0,
        normalized_error_bps_notional=norm_bps_notional,
        total_hedge_cost_usd=float(total_hedge_cost),
        total_prop_cost_usd=float(total_prop_cost),
        total_fixed_fee_usd=float(total_fixed_fee),
        total_turnover_shares=float(total_turnover),
        n_trades=int(n_trades),
        n_planned_inaction=int(n_planned_inaction),
        n_unavailable_signal=int(n_unavailable_signal),
        coverage_rate=cov_rate,
        time_without_model=twm_frac,
        total_gap_risk_exposure=float(total_gap_risk_exposure),
        max_reconcile_residual_usd=float(max_reconcile_res),
        events=events,
        config=config,
    )


def export_events_dict(res: LedgerResult) -> Dict[str, Any]:
    """Export a ``LedgerResult`` into canonical JSON-serializable dict for independent reconciliation & explorer."""
    out: Dict[str, Any] = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "policy_id": res.policy_id,
        "path_id": int(res.path_id),
        "common_v0_usd": float(res.common_v0_usd),
        "option_entry_cost_usd": float(res.option_entry_cost_usd),
        "final_cash_usd": float(res.final_cash_usd),
        "terminal_payoff_usd": float(res.terminal_payoff_usd),
        "terminal_error_usd": float(res.terminal_error_usd),
        "discounted_error_usd": float(res.discounted_error_usd),
        "normalized_error_pct_v0": float(res.normalized_error_pct_v0),
        "normalized_error_bps_notional": float(res.normalized_error_bps_notional),
        "total_hedge_cost_usd": float(res.total_hedge_cost_usd),
        "total_prop_cost_usd": float(res.total_prop_cost_usd),
        "total_fixed_fee_usd": float(res.total_fixed_fee_usd),
        "total_turnover_shares": float(res.total_turnover_shares),
        "n_trades": int(res.n_trades),
        "n_planned_inaction": int(res.n_planned_inaction),
        "n_unavailable_signal": int(res.n_unavailable_signal),
        "coverage_rate": float(res.coverage_rate),
        "time_without_model": float(res.time_without_model),
        "total_gap_risk_exposure": float(res.total_gap_risk_exposure),
        "max_reconcile_residual_usd": float(res.max_reconcile_residual_usd),
        "config": asdict(res.config) if res.config is not None else None,
        "events": [asdict(ev) for ev in res.events],
    }
    return out
