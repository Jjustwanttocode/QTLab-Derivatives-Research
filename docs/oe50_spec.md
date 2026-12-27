# OE-50 Frozen Pre-Analysis Specification: Event-Aligned Discrete Cash-Dividend Finite-Difference Model (Stretch)

- **Task:** `OE-50-51-SPEC` (feeds `OE-50`). **Workstream:** `options-pricing`
- **Base:** `shared/OE-00-local-integration` (`cd4704c`). Builds on the OE-20 independent CN–Rannacher + PSOR/Brennan–Schwartz reference (`docs/oe20_spec.md`).
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Status:** **Proposed frozen pre-analysis specification.** It becomes binding when Lead accepts `PROP-OE50-SPEC`.
- **Freeze statement:** All model choices, grids, tolerances and tests below were frozen before any discrete-dividend code or run existed.
- **Point-in-time guardrail:** The cached ex-date flags and dividend amounts used in M1C–M2A are **retrospective**. The cache has no announcement dates. OE-50 therefore stops at synthetic validation plus one explicitly **retrospective** sensitivity table (§8). No result may be presented as information available at the valuation date.
- **Default pricing:** The M1 BSM, M2A CRR, CLI and bridge are untouched. OE-50 is a separate opt-in module.

---

## 1. Primary sources

| Source | Use |
| :- | :- |
| R. C. Merton (1973), "Theory of rational option pricing", *Bell J. Econ.* 4(1) | With no continuous yield, early exercise of an American call can be optimal only immediately before an ex-dividend date. This is the structural test S7. |
| F. Black (1975), "Fact and fantasy in the use of options", *FAJ* 31(4) | Escrowed-dividend model: $S^* = S - \sum_k D_k e^{-r t_k}$ is lognormal, so the European price equals BSM evaluated at $S^*$. Used only as a **different model** for contrast, never as a reference for the spot-jump model. |
| E. G. Haug, J. Haug & A. Lewis (2003), "Back to basics: a new approach to the discrete dividend problem", *Wilmott Magazine* (Sept.) | For one cash dividend, the European spot-jump value has an exact one-dimensional integral, $V_0 = e^{-r t_1}\,\mathbb E\big[V^{\rm BSM}\big(\max(S_{t_1} - D_1, 0),\ T - t_1\big)\big]$, where $S_{t_1}$ is lognormal. Two dividends give a nested two-dimensional integral. This is the **independent European reference**. |
| Vellekoop & Nieuwenhuis (2006), "Efficient pricing of derivatives on assets with discrete dividends", *Appl. Math. Finance* 13(3) | Lattice and grid treatment of the jump condition, including interpolation across the dividend. Used for design comparison only. |
| OE-20 spec §3 | CN–Rannacher, PSOR (ω = 1.2, tol 1e-12·max(S,K)), the Brennan–Schwartz cross-check, Richardson extrapolation and the stability rules §3.7(a)–(f). |

## 2. Dividend schedule semantics (frozen)

The input schedule is $\{(t_k, D_k)\}$: `t_k` is in years from valuation and `D_k` in cash per share.

1. **Validation.** Every $D_k$ and $t_k$ must be finite and $D_k \ge 0$; otherwise `INVALID_SCHEDULE`.
2. **Event time.** For dated inputs, $t_k = (\text{ex-date}\ 09{:}30\ \text{ET} - \text{valuation}\ 16{:}00\ \text{ET})/(365\cdot86400)$. The convention for T is unchanged from M1/M2A (expiry at 16:00 ET). A stock trades ex-dividend from the open, so an ex-date that falls on the expiry date gives $t_k < T$ and is **active**.
3. **Horizon.** An event is active iff $0 < t_k < T$. Events with $t_k \le 0$ are excluded as `dividend_before_valuation`: they are already reflected in the spot. Events with $t_k \ge T$ are excluded as `dividend_at_or_after_expiry`. Every excluded event is listed in the output.
4. **Zero amounts.** Events with $D_k = 0$ are dropped and recorded. A schedule of zeros is therefore identical to an empty schedule.
5. **Shared dates.** Events with the same $t_k$ are merged into a single jump with $D = \sum D_k$. This is order-independent for additive cash jumps.
6. **Ordering.** Active events are sorted by $t_k$. In backward time, the jump at $t_k$ is applied after the PDE has been solved down to $t_k$ and before solving below it (§3).
7. **No double counting.** When a cash schedule is active, the continuous yield is **forced to 0**, and supplying a nonzero `q` together with a cash schedule is `INVALID_ARGUMENT`. A separate, explicitly named `residual_yield` (for borrow or convenience) may be added later; it is out of scope here and is rejected if supplied.

## 3. Model and numerical method (spot-jump dynamics)

- **Dynamics.** Between events, $dS = rS\,dt + \sigma S\,dW$ (q = 0). At $t_k$, $S(t_k^+) = \max(S(t_k^-) - D_k,\ 0)$, so a dividend larger than the spot is capped at the spot.
- **Jump condition** in backward time τ, at the ex-date:
  - European: $V(S, t_k^-) = V(\max(S - D_k, 0), t_k^+)$.
  - American: $V(S, t_k^-) = \max\big(V(\max(S - D_k, 0), t_k^+),\ \text{payoff}(S)\big)$, which allows exercise **just before** the ex-date at the cum-dividend price.
- **Grid.** The grid is uniform in S, because the cash shift is a translation in S: $S_j = j\Delta S$, $j = 0..J$, with $S_{\max} = \max(S, K)\cdot\max(4,\ e^{6\sigma\sqrt T})$. ΔS is chosen so that the spot lies exactly on a node ($\Delta S = S/j_0$ with $j_0 = \text{round}(J S/S_{\max})$, then $S_{\max} = J\Delta S$).
- **Event-aligned time grid.** Every active $t_k$ is a time node. With M total steps, each interval $[t_{k}, t_{k+1}]$ (including 0 and T) receives $\max(4,\ \text{round}(M\cdot\text{length}/T))$ steps.
- **Rannacher damping** (4 implicit-Euler half-steps) is applied at the payoff **and again immediately after every jump**, because each jump re-introduces non-smoothness.
- **Jump interpolation.** The value at $S_j - D_k$ uses 4-point cubic Lagrange interpolation on the post-jump values, switching to linear in the cells next to the boundaries. Points below 0 take the S = 0 boundary value. Points above $S_{\max}$ cannot occur because the shift is downward.
- **Boundaries.**
  - At S = 0 the spot is absorbing. Put: European $Ke^{-r\tau}$, American $K$. Call: 0.
  - At $S_{\max}$, for a call: European $S - \text{PV}_\tau(\text{remaining } D) - Ke^{-r\tau}$; American is the max of that and $S - K$. For a put: 0.
- **Spatial operator.** Second-order central differences in S. The LCP is solved by PSOR with the Brennan–Schwartz cross-check, exactly as in OE-20 §3.4.
- **Refinement levels.** L1 $(J, M) = (400, 400)$, L2 $(800, 800)$, L3 $(1600, 1600)$. Richardson extrapolation and the stability rules are OE-20 §3.5 and §3.7, with the price budget $2\times10^{-5}S$ used in rule (c).
- **Greeks.** Delta and gamma use the 3-point S-difference at the spot node. Vega uses a bump of $h = \min(0.01, \sigma/2)$ on a frozen grid.
- **Validation-only dynamics (not for pricing claims):**
  - (P) **Proportional dividends**: $S^+ = (1-\delta_k)S^-$. This exercises the same jump and interpolation code and has an exact European value, $\text{BSM}(S\prod_k(1-\delta_k),\ q=0)$.
  - (E) **Escrowed**: Black's model, solved as a no-jump PDE in $S^*$. It is used for contrast only.

## 4. Independent references and gates

| ID | Check | Tolerance |
| :- | :- | :- |
| R1 | **Empty schedule**: the code path must be the OE-20 no-dividend solver on the OE-20 grid | Bitwise equal to the OE-20 reference output (same function, same grid) |
| R2 | **All-zero or out-of-horizon schedule** | Bitwise equal to R1 after events are dropped |
| R3 | **Event-aligned grid with D = 0 forced through the jump code** (a test hook that skips the drop rule) | $|V_R - V^{\rm OE20}_R| \le \max(2\times10^{-6}S,\ 2e_{\rm ref})$ |
| R4 | **Proportional-dividend European** (P) vs the exact BSM value | $\le 10^{-6}S$ on $V_R$; L3 alone $\le 10^{-5}S$ |
| R5 | **One cash dividend, European**, spot-jump FD vs HHL quadrature (Gauss–Hermite with 256 nodes in $\ln S_{t_1}$, convergence-checked against 512 nodes to within 1e-10·S) | $|V_R - V^{\rm HHL}| \le \max(2\times10^{-6}S,\ 2e_{\rm ref})$ |
| R6 | **Two cash dividends, European**, FD vs nested 2-D HHL quadrature (128 × 128 nodes, checked against 256 × 256) | same as R5 |
| R7 | **American ≥ max(intrinsic, European)** at every node and level | exact for intrinsic; $\ge -10^{-10}S$ for European |
| R8 | **Merton structure**: a call with q = 0 and r ≥ 0 has its projection bind only on the time levels at $t_k^-$ | 0 binding nodes at other time levels, away from the $S_{\max}$ boundary |
| R9 | **Monotonicity in D**: American put non-decreasing and American call non-increasing in $D_1$ (grid $D_1 \in \{0, 0.5, 1, 2, 4\}$) | $\ge -10^{-8}S$ |
| R10 | **Refinement stability** (OE-20 §3.7) on every synthetic case | otherwise `reference_unstable`, reported as unresolved |

## 5. Synthetic comparison grid (continuous yield vs discrete cash)

- **Base contracts:** S = 100; K ∈ {90, 100, 110}; T ∈ {30/365, 0.25, 1.0}; r ∈ {0.0, 0.05}; σ ∈ {0.20, 0.40}; call and put.
- **Schedules:**
  - (i) empty;
  - (ii) one event at $t_1 \in \{0.1T, 0.5T, 0.95T\}$ with D ∈ {0.5, 2.0};
  - (iii) two events at $\{0.3T, 0.8T\}$ with D = 1.0 each;
  - (iv) one out-of-horizon event at $t = 1.1T$;
  - (v) one zero-amount event.
- **Continuous equivalent:** for each schedule, $q_{\rm eq}$ is the yield with the same present value, $S(1 - e^{-q_{\rm eq}T}) = \sum_k D_k e^{-rt_k}$.
- **Reported quantities:**
  - $\Delta^{\rm disc-cont}$, the American price under discrete cash minus the price under $q_{\rm eq}$ (in $ and bps of spot), plus the same difference for the European price;
  - EEP under each model;
  - each in its own convention.
- **Pre-registered hypothesis H-OE50-1 (disprovable):** for American calls with one dividend at $t_1 = 0.95T$, $D = 2$, r = 0.05 and K = 90, the discrete-cash American price **exceeds** the $q_{\rm eq}$ American price, because exercising just before the jump is worth more than continuous leakage. The hypothesis is refuted if the difference is ≤ $2e_{\rm ref}$.

## 6. Error budgets (frozen; used only after R1–R10 pass)

- The discrete-dividend reference must satisfy R4–R6 before any comparison is reported.
- Differences between continuous and discrete models are reported **descriptively**. There is no pass/fail on model disagreement, because the two are different models.
- CRR (M2A, continuous q only) is **not** compared with the discrete model as a correctness test. That would be a model comparison, not a validation.

## 7. Tests and deliverables

- **Own:** `python/qtlab_research/oe50_discrete_div.py`, which imports the OE-20 solver read-only. The OE-20 harness file may not be modified unless Lead approves a shared-ownership change. Also own `python/tests/test_oe50_discrete_div.py`, `docs/oe50_note.md`, and outputs under `outputs/oe50/` (gitignored).
- **Tests:**
  - every schedule rule in §2: validation, horizon, zero amounts, shared dates, ordering, and the no-double-counting rejection;
  - R1–R10;
  - H-OE50-1;
  - determinism;
  - an offline synthetic fixture.
- **Exit:**
  - all gates pass;
  - the convergence table at 3 refinements;
  - the synthetic comparison table;
  - the retrospective table (§8), labelled as such.

## 8. Retrospective sensitivity table (exploratory; not point-in-time)

- **Sample:** M2A call legs with `ex_dividend_in_window_flag = True`: 227 in `combined_15` and 36 in SPY, using the frozen inputs from `m2a_leg_results.csv`.
- **Schedule:** the cached ex-date(s) and amount(s) inside the option's life, read from the cached dividend files that M1D used. These are split-adjusted consistently with the spot basis.
- **Columns:**
  - continuous-q American price (M2A `amer_60`), discrete-cash American price (OE-50 at σ60, with q forced to 0) and their difference in bps of spot;
  - the European analogues;
  - distance from each price to mid;
  - `retrospective = true` and `exploratory = true` on every row.
- **Aggregation:** equal-stock means, descriptive only, with no hypothesis test.
- **Warning header (mandatory):** "Ex-dates and amounts are taken from the cache after the fact; announcement timing is unverified; not a point-in-time result."

## 9. Limitations

1. Spot-jump dynamics with constant σ; volatility is not rescaled around ex-dates.
2. Cash amounts are deterministic. Dividend uncertainty and suspension are not modelled.
3. A uniform S-grid is less efficient for very small σ√T. Such cases fall into OE-20 regime R4 and are non-gating.
4. A dividend larger than the spot is capped at the spot (`max(S − D, 0)`). This convention is documented, not market-verified.
