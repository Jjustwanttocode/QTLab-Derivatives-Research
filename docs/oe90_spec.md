# OE-90 Frozen Pre-Analysis Specification: Dynamic Hedging of European Options Under Multi-Expiry Surfaces and Transaction Costs

- **Task:** `OE-90` (`docs/oe90_spec.md` on `options-pricing/OE-90-dynamic-hedging`). **Workstream:** `options-pricing`
- **Lineage:** Builds directly on the frozen multi-expiry surface engine (`OE-80` / `OE-80.1`, `docs/oe80_spec.md`, `docs/oe80_math_report.md`), durable portfolio risk & diagnostics (`OE-40`/`OE-70`), and IV identifiability (`OE-10`). Preserves all prior study locks and methodological disclosures verbatim.
- **Computational Stack:** Pure `numpy` + Python stdlib + `pandas` + unchanged C++17 `bsm_pricer_cli` where invoked (zero `scipy`, zero `cvxpy`, zero network calls, zero market credentials).
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-29
- **Status:** **Frozen specification** (pre-registered before any `OE-90` hedging simulation code or `VAL` outcomes existed; editorial/implementation clarifications recorded in `OE-90-CORR-R1`).

---

## 1. Research Question and Scope

**Primary Question:** *Using synthetic European cash-settled options and forecast-free hedging policies evaluated on identical contracts, market observations, fill rules, and realized price paths, can a surface-aware delta hedge reduce after-cost terminal replication error relative to a transparent Black–Scholes observed-IV delta hedge at useful model coverage?*

**Secondary Question:** *Does a precommitted no-trade band (Whalley–Wilmott-inspired or fixed delta band selected strictly on `DEV`) improve the replication-risk versus transaction-cost trade-off relative to fixed rebalancing schedules (`daily`, `2-day`, `weekly`)?*

**Scope Boundaries:**
- European cash-settled equity options under deterministic continuous carry ($r, q$, ACT/365) on synthetic multi-regime paths; **no** American early exercise, **no** discrete cash dividends, **no** live market data, and **no** fair-value or trading-edge claim.
- Every hedger operates strictly on the **observable filtration** $\mathcal{F}_t^{\text{obs}}$ (past/current spot and noisy quoted option chains), with **zero** access to future spots, latent volatility states, or true data-generating parameters (except the strictly isolated `ORACLE_REFERENCE` upper bound, which never enters forecast-free policy selection).

---

## 2. Primary-Source Literature Review and Continuous-vs-Discrete Boundary

### 2.1 Verified Primary-Source Locators

1. **Black, F., & Scholes, M. (1973).** *"The Pricing of Options and Corporate Liabilities."* ***Journal of Political Economy***, Vol. 81, No. 3, pp. 637–654. Derives continuous-time frictionless self-financing delta replication ($\Delta_{\text{BS}} = \partial V_{\text{BS}} / \partial S$) under constant-volatility geometric Brownian motion (GBM), yielding zero terminal replication error in continuous trading.
2. **Merton, R. C. (1976).** *"Option pricing when underlying stock returns are discontinuous."* ***Journal of Financial Economics***, Vol. 3, Nos. 1–2, pp. 125–144. Extends GBM with compound Poisson jumps, deriving the Poisson-weighted BSM European call series and proving that discontinuous jump risk is **structurally unhedgeable** by continuous or discrete delta trading in the underlying alone (markets are incomplete).
3. **Leland, H. E. (1985).** *"Option Pricing and Replication with Transactions Costs."* ***Journal of Finance***, Vol. 40, No. 5, pp. 1283–1301. Analyzes discrete-time delta replication over step $\Delta t$ under proportional round-trip transaction cost $k$, introducing the modified volatility $\hat{\sigma}^2 = \sigma^2\left(1 + \frac{k}{\sigma}\sqrt{\frac{2}{\pi\Delta t}}\right)$ to account for rehedging friction (subsequently refined in limit analysis by Kabanov & Safarian 1997).
4. **Heston, S. L. (1993).** *"A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options."* ***Review of Financial Studies***, Vol. 6, No. 2, pp. 327–343; paired with **Albrecher, H., Mayer, P., Schoutens, W., & Tistaert, J. (2007).** *"The Little Heston Trap."* ***Wilmott Magazine***, January 2007 (Issue 1), pp. 83–92. Heston derives the semi-closed-form characteristic-function pricing formula for correlated square-root stochastic volatility; Albrecher et al. (2007) resolve the complex-logarithm branch-cut discontinuity ("little Heston trap") via the algebraically equivalent $g_2 = (b - \rho\xi i u - d)/(b - \rho\xi i u + d)$ formulation with $e^{-dT}$ decay, which OE-90 mandates for all Heston pricing and oracle Greeks.
5. **Whalley, A. E., & Wilmott, P. (1997).** *"An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs."* ***Mathematical Finance***, Vol. 7, No. 3, pp. 307–324. Applies small-cost asymptotic analysis to the Davis–Panas–Zariphopoulou exponential-utility free-boundary problem (risk aversion $\gamma$, proportional cost rate $\lambda$), obtaining the asymptotic **no-transaction band half-width** around Black–Scholes delta:
   $$H(S, t) = \left(\frac{3}{2} \frac{e^{-r(T-t)} \lambda S \Gamma^2}{\gamma}\right)^{1/3}.$$
6. **Bartlett, B. (2006).** *"Hedging under the SABR Model."* ***Wilmott Magazine***, July/August 2006, Issue 4, pp. 2–4 *(bibliographic note: cited as Vol. 4, No. 6 in some indices)*; and **Alexander, C., & Nogueira, L. M. (2007).** *"Model-free hedge ratios and scale-invariant models."* ***Journal of Banking & Finance***, Vol. 31, No. 6, pp. 1839–1861. *(Bibliographic note: verified primary locator is Vol. 31, Issue 6, pp. 1839–1861.)* Alexander & Nogueira (2007) prove that in any scale-invariant model (including Heston and Merton jump-diffusion), the exact model price delta $\partial V / \partial S$ equals the **sticky-moneyness** total delta $\Delta_{\text{BS}} - \frac{\mathcal{V}_{\text{BS}}}{S}\frac{\partial\sigma}{\partial k}$, **but** explicitly warn that when spot–volatility correlation $\rho \ne 0$, this scale-invariant price delta is **not** the minimum-variance hedge ratio; Bartlett (2006) and Alexander & Nogueira (2007) show that minimum-variance delta must include the spot–vol backbone covariance adjustment $\frac{\partial V}{\partial v}\frac{\text{Cov}(dv, dS)}{\text{Var}(dS)}$.
7. **Gatheral, J., & Jacquier, A. (2014).** *"Arbitrage-free SVI volatility surfaces."* ***Quantitative Finance***, Vol. 14, No. 1, pp. 59–71 (`arXiv:1204.0646`). Definition 4.1 / Eq. (4.1) SSVI surface, Theorems 4.1–4.2 (calendar & butterfly no-arbitrage conditions), Example 4.2 modified power-law $\varphi(\theta) = \eta / (\theta^\gamma(1+\theta)^{1-\gamma})$, and analytic smile slope $\partial w/\partial k \implies \partial\sigma/\partial k$.

### 2.2 Continuous-Trading Theorems vs. What OE-90 Actually Tests

| Theoretical Result | Continuous-Time Idealization | What OE-90 Discrete-Time Finite-Cost Program Actually Tests |
| :- | :- | :- |
| **Black & Scholes (1973)** | Continuous rebalancing ($\Delta t \to 0$), zero spread/fees, constant known $\sigma \implies E \equiv 0$. | Discrete rebalancing ($\Delta t \ge 1/252$) with half-spreads `0–25 bps` and fixed fees; tests residual gamma discretization + friction error on `R1_BSM_MATCHED`. |
| **Alexander & Nogueira (2007) / Bartlett (2006)** | Instantaneous local variance minimization $\min_\Delta \text{Var}(dV - \Delta dS)$ under frictionless continuous trading with known smooth smile dynamics. | Finite-step discrete rebalancing using **rolling noisy OE-80 calibrated surfaces** (subject to calibration error, bid–ask noise, support exits, and turnover costs) on `R3_HESTON_SV` and `R5_SPARSE_NOISY_OUTAGE`. |
| **Merton (1976)** | Jump variance cannot be eliminated by continuous delta hedging alone. | Verifies whether any surface-aware delta reduces or merely redistributes terminal shortfall on `R4_MERTON_JUMP`, without claiming jump completeness. |
| **Whalley & Wilmott (1997)** | Continuous-time small-$\lambda$ asymptotic expansion under exponential utility in GBM. | Discrete-step heuristic band (`DEV`-calibrated scalar $\kappa_{\text{WW}}$ and fixed $\Delta$-band grid) evaluated empirically on multi-regime terminal RMSE/CVaR95 vs. turnover cost. |
| **Leland (1985)** | Infinite-variation cost scaling $\propto \sqrt{1/\Delta t}$ under fixed interval $\Delta t$ in GBM. | Explicit cost-curve sweep across half-spreads `{0, 2, 5, 10, 25} bps` and schedules `{daily, 2-day, weekly}` showing exact crossover where rehedging turnover outweighs variance reduction. |

---

## 3. Pre-Registered / Frozen Statistical & Evaluation Protocol

All estimands, normalizations, challengers, decision thresholds, and splits below are **frozen before any `VAL` path is simulated or inspected**.

### 3.1 Estimand, Sign Convention, Equal Funding, and Normalizations

- **Position sign convention:** Primary single-option study evaluates a **short European call or put hedger** (replicating a written liability of $|q|$ contracts $\times$ multiplier $m$, e.g., $q = -1, m = 100$; long sign-reversal is verified in ledger proof tests).
- **Common initial funding $V_0$:** Every policy on a given path starts at $t_0$ with the **identical** initial cash endowment $V_0$ equal to the benchmark market mid-price of the written option(s) (minus any common initial option-entry half-spread when option-entry cost reporting is toggled on). **No policy is permitted to use its own model mark as $V_0$** — eliminating the "optimistic-mark self-financing" fallacy.
- **Terminal discounted replication error (primary estimand):**
  $$E := e^{-r T}\left(\Pi_T - \text{Payoff}_T\right),$$
  where $\Pi_T$ is the realized cash balance after final hedge liquidation and dividend/interest accrual at $t_K = T$, and $\text{Payoff}_T$ is the contractual European cash settlement (for a written call: $|q| m \max(S_T - K, 0)$; for a written put: $|q| m \max(K - S_T, 0)$; for a multi-leg portfolio: $\sum_i (-q_i) m_i \cdot \text{payoff}_i(S_T)$).
  - **Sign:** $E > 0$ = hedger surplus; $E < 0$ = replication shortfall (loss).
- **Mandatory normalizations (all three reported side-by-side):**
  1. Raw currency (`USD`),
  2. Percentage of initial premium: $100 \cdot E / V_0$ (`% of V_0`),
  3. Basis points of option notional: $10^4 \cdot E / (S_0 \cdot |q| \cdot m)$ (`bps of notional`; for multi-leg books, gross notional $\sum_i S_0 |q_i| m_i$).

### 3.2 Primary and Secondary Comparisons

- **Primary Comparison (Headline Decision Test):**
  - **Challenger:** `SURFACE_SSVI_TOTAL_DELTA` (skew-adjusted minimum-variance SSVI total delta, §6.2) vs. **Baseline:** `BSM_OBSERVED_IV` (BSM delta evaluated at the observed ATM/matched-contract IV from $\mathcal{F}_t^{\text{obs}}$).
  - **Common grid & baseline friction:** Fixed `daily` rebalancing ($\Delta t = 1/252$), proportional stock half-spread $\lambda = 5\text{ bps}$ (`0.0005`), fixed ticket fee $c_{\text{fix}} = \$0.00$.
  - **Primary regime:** **`R3_HESTON_SV`** (skewed correlated stochastic volatility, $\rho = -0.70$).
  - **Full friction sweep (reported across all regimes):** half-spread $\lambda \in \{0, 2, 5, 10, 25\}\text{ bps}$ and fixed ticket fee $c_{\text{fix}} \in \{\$0.00, \$1.00/\text{trade}\}$.
  - **Secondary regimes (reported separately, never pooled into `R3`):** `R1_BSM_MATCHED` (sanity/zero-edge control), `R2_TERM_VOL` (deterministic time-varying vol), `R4_MERTON_JUMP` (unhedgeable jump stress), and `R5_SPARSE_NOISY_OUTAGE` (sparse chains, wide spreads, scheduled quote outages).
- **Secondary Comparison (No-Trade Band vs. Fixed Schedules):**
  - Compare precommitted no-trade bands—(a) Whalley–Wilmott-inspired **`M^1` scale-invariant** share half-width `whalley_wilmott_half_width_shares` (risk aversion scaled inversely with contract size $M = \sum_i |q_i| m_i$ so share half-width scales linearly with $M$):
    $$H_{\text{shares},t} = M \cdot \kappa_{\text{WW}} \left(\frac{3}{2} e^{-r(T-t)} \lambda S_t \left(\frac{\Gamma_{\text{book},t}}{M}\right)^2\right)^{1/3}$$
    with $\kappa_{\text{WW}}$ selected from a frozen `DEV` grid $\{0.25, 0.5, 1.0, 2.0, 4.0\}$ and (b) fixed delta band $H_{\text{fix}} \in \{0.01, 0.02, 0.05\}$ ($H_{\text{shares}} = M \cdot H_{\text{fix}}$) selected on `DEV`—against fixed schedules (`daily`, `2-day`, `weekly`) on `R3_HESTON_SV` across $\lambda \in \{0, 2, 5, 10, 25\}\text{ bps}$, evaluating the Pareto frontier of `(RMSE(E), CVaR95(-E), total_hedge_cost, turnover)`.

### 3.3 Materiality Threshold, Guards, Multiplicity Control & Decision States

Let $\text{RMSE}_p = \sqrt{\frac{1}{N}\sum_{i=1}^N E_{i,p}^2}$ and $\text{CVaR95}_p$ be the mean of the worst 5% shortfalls $(-E_{i,p})$ across the $N$ paired `VAL` paths. Define the paired relative RMSE reduction:
$$\Delta_{\text{rel}} := \frac{\text{RMSE}_{\text{BSM}} - \text{RMSE}_{\text{chal}}}{\text{RMSE}_{\text{BSM}}}.$$
Uncertainty is quantified via **paired path-level nonparametric bootstrap** (`B = 10,000` resamples, deterministic seed `BOOT_SEED = 20260999`) resampling path indices $\{1, \dots, N\}$ jointly across all policies, with **Holm–Bonferroni** step-down adjustment across the pre-registered challenger family (`SURFACE_SSVI_TOTAL_DELTA`, `SURFACE_SSVI_STICKY_MONEYNESS`, `DEV_MINVAR_SURFACE`, plus band challengers in the secondary test).

- **Materiality & Statistical Criterion:** Challenger wins ONLY if $\Delta_{\text{rel}} \ge +0.05$ (`>= 5%` relative RMSE reduction) **AND** the paired 95% bootstrap CI for $\text{RMSE}_{\text{BSM}} - \text{RMSE}_{\text{chal}}$ excludes `0` (Holm–Bonferroni adjusted two-sided $p_{\text{adj}} < 0.05$).
- **Tail-Risk Guard:** Challenger $\text{CVaR95}$ of shortfall MUST NOT worsen relative to `BSM_OBSERVED_IV` by more than `10%` ($\text{CVaR95}_{\text{chal}} \le 1.10 \cdot \text{CVaR95}_{\text{BSM}}$).
- **Coverage Guard:** Qualified surface model availability MUST be $\ge 85\%$ of active rebalance steps across `R1`–`R4` (`R5` outage coverage is reported explicitly as a stress diagnostic without hiding outages).
- **Frozen Decision States (mutually exclusive, reported verbatim):**
  1. **`surface_wins_after_costs`**: Materiality ($\ge 5\%$), Holm–Bonferroni significance, tail-risk guard, and $\ge 85\%$ coverage guard ALL pass on `R3_HESTON_SV` (`VAL`, `5 bps`).
  2. **`bsm_wins_after_costs`**: `BSM_OBSERVED_IV` beats `SURFACE_SSVI_TOTAL_DELTA` by $\ge 5\%$ relative RMSE with Holm–Bonferroni 95% CI excluding `0`, OR challenger fails the tail-risk guard by $> 10\%$ while `BSM_OBSERVED_IV` is superior.
  3. **`disqualified_coverage_or_tail_guard`**: Challenger shows point RMSE reduction but violates either the $\ge 85\%$ coverage guard or the $\le 10\%$ `CVaR95` tail guard.
  4. **`no_winner_inconclusive`**: Neither policy achieves a statistically significant $\ge 5\%$ after-cost relative RMSE reduction (e.g., CI spans `0` or effect size $< 5\%$).

### 3.4 Disjoint Splits, DEV Pilot Sizing, and Compute/RAM Bounds

- **Disjoint Seeds & Path-Level Grouping:** `DEV_SEED = 20260910`, `VAL_SEED = 20260920`. Every simulated path $i$ is generated from an independent deterministic sub-stream keyed by `(split, regime, path_id)`, keeping all daily spot increments, latent variance/jump draws, and chain quote noise strictly inside one split (zero cross-split sharing).
- **DEV Pilot Sizing Rule:** Run a `DEV` pilot of $N_{\text{pilot}} = 200$ paths on `R3_HESTON_SV` (`5 bps`) to measure the paired path-level standard deviation $\hat{s}_d$ of $d_i = E_{i,\text{BSM}}^2 - E_{i,\text{SSVI}}^2$ and bootstrap SE of $\Delta_{\text{rel}}$. Size the `VAL` sample to target $\text{SE}(\Delta_{\text{rel}}) \le 0.010$ (`1.0%` relative RMSE SE), bounded by $N_{\text{VAL}} \in [400, 1000]$ paths per regime (with exact `N_VAL` frozen before running `VAL`).
- **Bounded Compute & RAM Protocol:** Enforce `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, peak RAM `< 500 MB` (`tracemalloc` monitored). Full rolling `OE-80` `calibrate_ssvi` / `calibrate_cncs` chain calibrations run on a pre-registered bounded path subset (e.g., $N_{\text{roll}} = 50$ paired `DEV`/`VAL` paths per regime with observation-keyed caching, §5.3) while fast analytic/closed-form regime paths scale across the full $N_{\text{VAL}}$ Monte Carlo sample, with exact subset parity audited on the overlapping paths.

---

## 4. Exact Event-Driven Ledger Timeline, Recursion, Proof Cases & Bug Traps

### 4.1 Causal 8-Stage Event Timeline at Every Step $t_k$ ($0 = t_0 < t_1 < \dots < t_K = T$)

At each discrete step $t_k$ (with $\Delta t_k = t_k - t_{k-1} > 0$ in ACT/365 years):
1. **`observe`**: Realized spot $S_k$ arrives from the physical path ($\mathbb{P}$).
2. **`quote_publish`**: Synthetic option chain quotes (bid/ask across strikes & maturities, excluding the hedged option's own exact mid if withheld) and stock bid/ask quotes $[S_k(1 - \lambda), S_k(1 + \lambda)]$ are published into $\mathcal{F}_{t_k}^{\text{obs}}$.
3. **`decide`**: Hedger inspects **only** $\mathcal{F}_{t_k}^{\text{obs}}$ and current holding $h_{k^-}$ (post-dividend accrual) to emit a decision record `(target_shares, decision_status in {"rebalance", "planned_inaction", "unavailable_signal"}, reason)`.
4. **`order`**: If `decision_status == "rebalance"`, order quantity $\Delta h_k = h_k^{\text{target}} - h_{k^-}$ is generated; if `"planned_inaction"` or `"unavailable_signal"` (`hold_last`), $\Delta h_k = 0$ identically (zero order, zero fee!).
5. **`fill`**: Order executes with causal fill price $S_k^{\text{fill}}$:
   - Baseline immediate-close fill: $S_k^{\text{fill}} = S_k \cdot (1 + \lambda \cdot \text{sign}(\Delta h_k))$ plus fixed ticket fee $c_{\text{fix}} \cdot \mathbb{I}(\Delta h_k \ne 0)$.
   - Causal delayed-fill sensitivity (`delay = 1` sub-step): order decided at $t_k$ fills at the next realized execution price $S_{k+\delta}$ **without** allowing the decision at $t_k$ to observe $S_{k+\delta}$ (strictly $\mathcal{F}_{t_k}^{\text{obs}}$-measurable).
6. **`carry_dividend`**: Over the preceding interval $[t_{k-1}, t_k]$ (applied before `decide` at $t_k$, or equivalently propagated forward from $t_{k-1}$ to $t_k^-$):
   - Cash balance accrues continuous interest: $B_{k^-} = B_{k-1} \exp(r_{\text{eff}}(B_{k-1}) \Delta t_k)$, where $r_{\text{eff}} = r$ in the symmetric baseline, and $r_{\text{eff}} = r + s_{\text{borrow}}$ if $B_{k-1} < 0$ vs. $r - s_{\text{lend}}$ if $B_{k-1} \ge 0$ in the asymmetric funding sensitivity.
   - Continuous dividend yield $q$ accrues on held shares via exact share reinvestment $h_{k^-} = h_{k-1} e^{q \Delta t_k}$ (equivalently, crediting continuous dividend cash; share-reinvestment keeps exact Black–Scholes continuous-$q$ replication identity $\Delta_{\text{BS}} = e^{-q(T-t)} N(d_1)$ exact in the $\Delta t \to 0$ limit!).
7. **`mark`**: Record mark-to-market ledger state $(S_k, h_k, B_k, V_k^{\text{bench}}, \Pi_k - V_k^{\text{bench}})$ and step-level P&L attribution.
8. **`expiry_liquidate_settle`** (at $t_K = T$): Liquidate all remaining shares ($\Delta h_K = -h_{K^-}$) at causal exit fill $S_K(1 - \lambda \cdot \text{sign}(h_{K^-}))$ minus $c_{\text{fix}}\mathbb{I}(h_{K^-} \ne 0)$, settle contractual European cash payoff $\text{Payoff}_T$, and compute $\Pi_T = B_K^{\text{post-liq}}$ and $E = e^{-r T}(\Pi_T - \text{Payoff}_T)$.

### 4.2 Exact Cash Recursion, Separate Entry vs. Hedge Costs, and Attribution Residual

- **Initial funding ($t_0$):** $B_{0^-} = V_0 - C_{\text{opt,entry}}$ (where option-entry spread $C_{\text{opt,entry}} = 0$ in the primary replication comparison and reported separately from hedge execution costs $\sum_{k=0}^K C_{\text{hedge},k}$ when toggled on).
- **Trade cash update ($t_k$):**
  $$C_{\text{hedge},k} = \lambda |\Delta h_k| S_k + c_{\text{fix}} \mathbb{I}(\Delta h_k \ne 0), \qquad B_k = B_{k^-} - \Delta h_k S_k - C_{\text{hedge},k}, \qquad h_k = h_{k^-} + \Delta h_k.$$
- **Exact cash reconciliation vs. Greek attribution:** At every step, realized wealth change $\Delta W_k = (h_{k^-} S_k + B_{k^-} - V_k^{\text{bench}}) - (h_{k-1} S_{k-1} + B_{k-1} - V_{k-1}^{\text{bench}}) - C_{\text{hedge},k}$ MUST telescope exactly to $\Pi_T - \text{Payoff}_T = \sum_{k=1}^K \Delta W_k \cdot e^{r(T-t_k)}$ (to $\le 10^{-12}$ USD). Step Greek attribution ($\Delta \cdot \Delta S + \frac{1}{2}\Gamma (\Delta S)^2 + \Theta \Delta t + \mathcal{V} \Delta\sigma$) is reported separately alongside its exact unexplained residual (vanna/volga/jump/discretization/cost).

### 4.3 Six Hand-Computed Ledger Proof Cases (Independently Verified)

Every ledger implementation MUST reproduce all 6 cases to $\le 10^{-12}$ USD before any Monte Carlo run (short 1 European call, $K = 100, m = 1$ unless noted):

| Proof Case | Setup & Path | Verified Exact Quantities |
| :- | :- | :- |
| **L1 (1-step zero-cost)** | $r=q=0$, $S_0=100 \to S_1=105$, $V_0=5.00$, $h_0=0.5$, $\lambda=0, c_{\text{fix}}=0$ | $B_0 = -45.00$, $\Pi_T = 0.5(105) - 45 = 7.50$, $\text{Payoff}_T = 5.00$, **$E = +2.50$**. |
| **L2 (2-step zero-cost)** | $r=q=0$, $S_0=100 \to S_1=104 \to S_2=98$, $V_0=4.00$, $h_0=0.5, h_1=0.7$ | $B_0 = -46.00$, $B_1 = -66.80$, $\Pi_T = 0.7(98) - 66.80 = 1.80$, $\text{Payoff}_T = 0$, **$E = +1.80$**. |
| **L3 (Sign reversal)** | Long 1 call on exact L2 path ($q=+1$, $h_0=-0.5, h_1=-0.7$, zero cost) | $B_0 = +46.00$, $B_1 = +66.80$, **$E_{\text{long}} = -1.80 \equiv -E_{\text{short}}$** (exact negation). |
| **L4 (Nonzero carry & div)** | $r=0.05, q=0.02, T=\Delta t=0.5$, $S_0=100 \to S_1=110$, $V_0=8.00$, $h_0=0.6$ | $B_0 = -52.00$, $B_{1^-} = -53.316386$, $h_{1^-} = 0.6 e^{0.01} = 0.606030$, $\Pi_T = 13.346925$, $\text{Payoff}_T = 10.00$, $E_T = +3.346925$, **$E = e^{-0.025} E_T = +3.264289$**. |
| **L5 (Pure spread + fee)** | $r=q=0$, $S_0=S_1=100$, $V_0=0, K=200$, buy $100$ sh at $t_0$, liquidate $100$ sh at $t_1$, $\lambda=5\text{ bps}$, $c_{\text{fix}}=\$1.00$ | $C_{\text{hedge},0} = \$6.00$, $C_{\text{hedge},1} = \$6.00$, total cost $\$12.00$, **$E = -\$12.00$** exact. |
| **L6 (Missing decision / `hold_last`)** | $r=q=0$, $S_0=100 \to S_1=108 \to S_2=110$, $V_0=6.00, h_0=0.5$; $t_1$ `unavailable_signal` | $h_1 = h_0 = 0.5$, $\Delta h_1 = 0$, $C_{\text{hedge},1} = 0.00$, $\Pi_T = 11.00$, $\text{Payoff}_T = 10.00$, **$E = +1.00$**. |

### 4.4 Five Mandatory Bug-Injection Traps (Must All Fail Loudly When Injected)

1. **Trap H1 (Future-Leakage Trap):** Supplying $S_{k+1}$ or future volatility to `decide(obs_k)` MUST be caught by the strict causal filtration wrapper (passing only a frozen snapshot of $\le t_k$ observations and testing prefix-invariance: mutating path $t > t_k$ MUST leave all decisions and fills at $\le t_k$ bitwise identical!).
2. **Trap H2 (Optimistic-Mark Self-Financing Trap):** Allowing a policy to fund $B_{0^-}$ with its own inflated model mark $V_0^{\text{model}} > V_0$ MUST be rejected by the shared-funding ledger assertion (`all policies share identical V_0`).
3. **Trap H3 (Carry / Dividend Omission Trap):** Dropping $e^{q \Delta t}$ or $e^{r \Delta t}$ accrual MUST fail Proof Case L4 and break BSM continuous-limit zero-error convergence on `R1_BSM_MATCHED` as $\Delta t \to 0$.
4. **Trap H4 (Cost Accounting / Zero-Trade Fee Trap):** Charging fixed ticket fee $c_{\text{fix}}$ when $\Delta h_k = 0$ (`planned_inaction` or `unavailable_signal`) or omitting liquidation spread at $t_K$ MUST fail Proof Cases L5 and L6.
5. **Trap H5 (Silent Fallback / Unrecorded Outage Trap):** Silently substituting `BSM_OBSERVED_IV` when surface calibration fails (instead of recording `unavailable_signal` + `hold_last`) MUST be caught by the outage audit (`coverage < 1.0`, `time_without_model > 0` on `R5_SPARSE_NOISY_OUTAGE`).

---

## 5. Economically Consistent Multi-Regime Generators & Rolling `OE-80` Calibration

### 5.1 Explicit Separation of $\mathbb{P}$ (Physical), $\mathbb{Q}$ (Pricing), and $\mathcal{F}_t^{\text{obs}}$ (Hedger Filtration)

- **Physical measure $\mathbb{P}$:** Governs realized spot dynamics $S_t$ (with physical equity drift $\mu = r - q + \pi_{\text{eq}}$, default equity risk premium $\pi_{\text{eq}} = 0.04$ on `R1`–`R5`, plus zero-premium $\pi_{\text{eq}} = 0$ sensitivity), realized stochastic variance $v_t$ (`R3`), and realized jumps (`R4`).
- **Pricing measure $\mathbb{Q}$:** Governs published option mid-prices at every $t_k$ using deterministic $(r, q)$ and current latent state $(S_k, v_k)$ (never looking ahead to $t_{k+1}$!). Quoted bid/ask prices add symmetric market microstructure half-spreads plus bounded zero-mean quote noise while staying arbitrage-free on `R1`–`R4` (and intentionally stressed/sparse/outaged on `R5`).
- **Observable filtration $\mathcal{F}_t^{\text{obs}}$:** Contains strictly $(t_k, S_k, r, q$, published noisy option chain quotes at $t_k$, and past history $\le t_k$). Latent $v_k$, jump parameters, and true $\mathbb{Q}$ functions are strictly hidden from all forecast-free policies.

### 5.2 Five Frozen Regimes & Portfolio Scope

| Regime ID | Data-Generating Process ($\mathbb{P}$ / $\mathbb{Q}$) | Role in OE-90 |
| :- | :- | :- |
| **`R1_BSM_MATCHED`** | Constant $\sigma = 0.22$, $r = 0.04, q = 0.01$, $T = 0.25$ (63 trading days). | **Sanity control:** `BSM_OBSERVED_IV` is exact continuous-time optimal; verifies zero spurious surface edge and $\Delta t \to 0$ convergence. |
| **`R2_TERM_VOL`** | Deterministic piecewise-varying forward volatility ($\sigma_{\text{short}} = 0.30 \to \sigma_{\text{long}} = 0.18$, flat across strikes per expiry). | **Term-structure control:** tests whether multi-expiry interpolation helps vs. matched-expiry BSM when skew is zero. |
| **`R3_HESTON_SV`** *(PRIMARY)* | Correlated Heston SV: $v_0 = \theta_v = 0.04$ ($\sigma_0 = 20\%$), $\kappa = 2.0$, $\xi = 0.50$, $\rho = -0.70$ (satisfies Feller $2\kappa\theta_v = 0.16$ vs. $\xi^2 = 0.25$ — note QE/Andersen or full-truncation Euler with $\Delta t_{\text{sub}} = 1/2520$ prevents negative $v_t$, priced via Albrecher et al. 2007 CF!). | **Primary skewed-SV testbed** where spot–vol correlation creates steep negative skew and a genuine gap between $\Delta_{\text{BS}}$ and $\Delta_{\text{MV}}$. |
| **`R4_MERTON_JUMP`** | Merton jump-diffusion ($\sigma_d = 0.16$, $\lambda_J = 1.5/\text{yr}$, $\mu_J = -0.08$, $\sigma_J = 0.10$, exact Poisson-weighted BSM quotes). | **Incomplete-market stress:** tests behavior under unhedgeable discontinuous jumps where SSVI fails exact bid–ask fit (per `OE-80` `F4`). |
| **`R5_SPARSE_NOISY_OUTAGE`** | `R3_HESTON_SV` truth with sparse irregular strikes, wide bid–ask spreads, near-expiry support exits, and scheduled 15% random chain-outage days. | **Operational stress:** tests `unavailable_signal` -> `hold_last` fallback, coverage degradation, gap-risk exposure, and fallback cost. |

- **Contracts & Multi-Leg Portfolio:**
  - *Primary single contracts:* Short 63-day ($T = 0.25$) ATM call ($K = 100$) and OTM put ($K = 95$, $S_0 = 100, m = 100$).
  - *Multi-strike/tenor portfolio with offsetting exposure:* Short 63-day ATM call ($K=100, q=-2$) + long 63-day OTM call ($K=108, q=+1$) + long 126-day ATM call ($K=100, q=+1$), testing net delta/gamma/vega cancellation, near-expiry ($T - t \le 3/252$) gamma spikes, and support exits when $S_k$ moves outside the quoted strike mesh.

### 5.3 Rolling Real `OE-80` Chain Calibration Protocol

- At each active rebalance date $t_k$ on the rolling calibration subset, the synthetic chain publishes 5–6 expiries × 9–11 strikes, **explicitly withholding the hedged contract's exact strike and an interior maturity** so the surface hedger must genuinely interpolate across strikes/maturities via `oe80_surface.calibrate_ssvi` / `calibrate_cncs`.
- Results are cached deterministically by an **observation-only key** `sha256(canonical_chain_quotes_at_tk)` so identical observations across policies (`SURFACE_SSVI_TOTAL_DELTA`, `SURFACE_SSVI_STICKY_MONEYNESS`, band variants) reuse the exact same calibrated surface artifact with zero lookahead and bounded runtime.

---

## 6. Policy Matrix, Analytic SSVI Delta Derivation, Fallback Contract & Metrics

### 6.1 Complete Policy Matrix

| Policy ID | Category | Delta Rule (Strictly $\mathcal{F}_{t_k}^{\text{obs}}$-Measurable) |
| :- | :- | :- |
| **`UNHEDGED`** | Null reference | $h_k \equiv 0$ (raw unhedged option liability variance baseline). |
| **`FIXED_INITIAL_BSM`** | Static baseline | $h_k \equiv \Delta_{\text{BS}}(S_0, K, T, r, q, \sigma_0)$ held constant until expiry. |
| **`BSM_ENTRY_IV`** | Dynamic naive | $\Delta_{\text{BS}}(S_k, K, T-t_k, r, q, \sigma_0)$ using frozen entry IV $\sigma_0$. |
| **`BSM_OBSERVED_IV`** *(PRIMARY BASELINE)* | Transparent dynamic | $\Delta_{\text{BS}}(S_k, K, T-t_k, r, q, \sigma_{\text{obs},k})$ using current observed IV from $\mathcal{F}_{t_k}^{\text{obs}}$. |
| **`SURFACE_SSVI_TOTAL_DELTA`** *(PRIMARY CHALLENGER)* | Forecast-free surface-aware MV | Skew-adjusted minimum-variance SSVI total delta $\Delta_{\text{SSVI-MV}} = \Delta_{\text{BS}} + \frac{\mathcal{V}_{\text{BS}}^{\text{raw}}}{S_k}\frac{\partial\sigma_{\text{SSVI}}}{\partial k}$ (§6.2). |
| **`SURFACE_SSVI_STICKY_MONEYNESS`** | Structural diagnostic | Exact scale-invariant partial delta $\Delta_{\text{SM}} = \Delta_{\text{BS}} - \frac{\mathcal{V}_{\text{BS}}^{\text{raw}}}{S_k}\frac{\partial\sigma_{\text{SSVI}}}{\partial k}$ (tests Alexander–Nogueira 2007 sign contrast directly!). |
| **`CNCS_KNOT_DIAGNOSTIC`** | Diagnostic only | Raw piecewise-linear `CNCS` finite-difference delta across knots (explicitly non-primary; quantifies knot-jump turnover hazard identified in `docs/oe80_math_report.md` §6). |
| **`DEV_MINVAR_SURFACE`** *(optional)* | `DEV`-tuned challenger | $\Delta_{\text{BS}} + \beta_{\text{DEV}} \frac{\mathcal{V}_{\text{BS}}^{\text{raw}}}{S_k}\frac{\partial\sigma_{\text{SSVI}}}{\partial k}$ with scalar $\beta_{\text{DEV}}$ fit strictly on `DEV` paths (zero `VAL` peeking). |
| **`ORACLE_REFERENCE`** *(isolated)* | Theoretical upper bound | Exact minimum-variance delta using latent state: on `R3`/`R5`, Heston $\frac{\partial V_{\text{Heston}}}{\partial S} + \frac{\partial V_{\text{Heston}}}{\partial v}\frac{\rho\xi}{S}$ via Albrecher et al. (2007) CF; on `R4_MERTON_JUMP`, exact 21-point Gauss–Hermite jump-diffusion minimum-variance delta $\Delta_{\text{MV}}^{\text{Merton}} = \frac{\sigma_d^2 S^2 \frac{\partial V}{\partial S} + \lambda S \mathbb{E}[(e^J - 1)(V(S e^J) - V(S))]}{\sigma_d^2 S^2 + \lambda S^2 \mathbb{E}[(e^J - 1)^2]}$ (`merton_mv_delta`, $J \sim \mathcal{N}(\mu_J, \sigma_J^2)$). **Never enters forecast-free winner selection.** |

### 6.2 Exact SSVI Analytic Total-Delta Derivation & Sign Verification

For an `OE-80` calibrated modified power-law SSVI surface at remaining maturity $\tau = T - t_k > 0$, forward $F = S e^{(r-q)\tau}$, log-forward moneyness $k = \ln(K / F)$, ATM total variance $\theta_\tau > 0$, and curvature $\varphi = \varphi(\theta_\tau) = \frac{\eta}{\theta_\tau^\gamma(1+\theta_\tau)^{1-\gamma}}$:
$$w(k, \theta_\tau) = \frac{\theta_\tau}{2}\left[1 + \rho\varphi k + \sqrt{(\varphi k + \rho)^2 + 1 - \rho^2}\right], \qquad \sigma(k, \tau) = \sqrt{\frac{w(k, \theta_\tau)}{\tau}},$$
$$\frac{\partial w}{\partial k} = \frac{\theta_\tau \varphi}{2}\left(\rho + \frac{\varphi k + \rho}{\sqrt{(\varphi k + \rho)^2 + 1 - \rho^2}}\right), \qquad \frac{\partial \sigma}{\partial k} = \frac{1}{2 \sigma \tau}\frac{\partial w}{\partial k}.$$
Because $\frac{\partial k}{\partial S} = -\frac{1}{S}$ and raw Black–Scholes vega is $\mathcal{V}_{\text{BS}}^{\text{raw}} = \frac{\partial V_{\text{BS}}}{\partial \sigma} = S e^{-q\tau}\phi(d_1)\sqrt{\tau}$ (per 1.0 decimal vol, i.e. $100 \times$ per-vol-pt vega):
1. **Sticky-strike delta:** $\Delta_{\text{SS}} = \Delta_{\text{BS}}(S, K, \tau, r, q, \sigma(k, \tau))$ ($\partial\sigma/\partial S = 0$).
2. **Sticky-moneyness / scale-invariant price delta (`SURFACE_SSVI_STICKY_MONEYNESS`):** Holding the SSVI curve fixed in $k$ as $S$ moves gives $\frac{\partial\sigma}{\partial S}\big|_{\text{SM}} = -\frac{1}{S}\frac{\partial\sigma}{\partial k}$, hence
   $$\Delta_{\text{SM}} = \Delta_{\text{BS}} - \frac{\mathcal{V}_{\text{BS}}^{\text{raw}}}{S}\frac{\partial\sigma_{\text{SSVI}}}{\partial k}.$$
   *Verified independently against central finite differences ($h = 10^{-4} S$) to `7.51e-8`, and against exact Heston $\partial V_{\text{Heston}}/\partial S$ (`v0=0.04, kappa=2, theta=0.04, xi=0.5, rho=-0.7`, ATM $T=0.25$: $\Delta_{\text{Heston}} = 0.62573241$ vs. $\Delta_{\text{SM}} = 0.62573199$, diff `4.16e-7`, confirming Alexander & Nogueira 2007 scale invariance).*
3. **Minimum-variance skew-adjusted total delta (`SURFACE_SSVI_TOTAL_DELTA`):** Under negative equity spot–vol correlation ($\rho < 0 \implies \partial\sigma/\partial k < 0$), when $S$ rises, ATM variance falls with $\frac{\text{Cov}(d\sigma_{\text{ATM}}, dS/S)}{\text{Var}(dS/S)} \approx \frac{\rho\xi}{2\sqrt{v}} \approx 2\,\frac{\partial\sigma}{\partial k}\big|_{\text{ATM}}$ (Bartlett 2006; Alexander & Nogueira 2007). Combining sticky-moneyness shift ($-\frac{1}{S}\frac{\partial\sigma}{\partial k}$) with backbone correlation shift ($+\frac{2}{S}\frac{\partial\sigma}{\partial k}$) yields the forecast-free skew-adjusted minimum-variance delta:
   $$\Delta_{\text{SSVI-MV}} = \Delta_{\text{BS}} + \frac{\mathcal{V}_{\text{BS}}^{\text{raw}}}{S}\frac{\partial\sigma_{\text{SSVI}}}{\partial k}.$$
   *Verified on the same Heston ATM call: $\Delta_{\text{BS}} = 0.5488$, exact Heston $\Delta_{\text{MV}} = \frac{\partial V}{\partial S} + \frac{\partial V}{\partial v}\frac{\rho\xi}{S} = \mathbf{0.4880}$ (strictly below $\Delta_{\text{BS}}$!), and forecast-free $\Delta_{\text{SSVI-MV}} = \mathbf{0.4719}$ (moving in the correct variance-minimizing direction, whereas $\Delta_{\text{SM}} = 0.6257$ moves in the opposite direction).*
- **Finite-difference bump stability check:** At calibration verification, analytic $\partial\sigma_{\text{SSVI}}/\partial k$ MUST agree with central finite difference $(\sigma(k+\delta k) - \sigma(k-\delta k))/(2\delta k)$ ($\delta k = 10^{-5}$) to $\le 10^{-7}$, and delta outputs are clipped only at contractual European bounds ($[0, e^{-q\tau}]$ for calls, $[-e^{-q\tau}, 0]$ for puts) with explicit `delta_clipped` flag if ever triggered.

### 6.3 Fallback Contract & Mandatory Diagnostic Metrics

- **Strict distinction between `planned_inaction` and `unavailable_signal`:**
  - `planned_inaction`: Scheduled non-rebalance day (`2-day`, `weekly`) or trade suppressed by a no-trade band ($|h_k^{\text{target}} - h_{k^-}| \le H_k$). Counted as **covered / available** (`0` trade, `0` cost).
  - `unavailable_signal`: Surface calibration failed/rejected (`status != "ok"` or failed dual qualification), query exited supported domain (`outside_strike_mesh` / `outside_maturity_range`), or IV is `price_only` / unidentified (`oe10.v1`). Policy executes deterministic **`hold_last`** ($\Delta h_k = 0$, `0` trade, `0` cost) — NEVER silently falls back to `BSM_OBSERVED_IV`!
- **Mandatory Diagnostic Metrics (Reported Per Regime × Policy × Cost Level):**
  1. Replication accuracy: `mean(E)`, `std(E)`, `RMSE(E)`, `MAE(E)`, `VaR95(-E)`, `CVaR95(-E)`, `max_shortfall` (in USD, `% of V_0`, and `bps of notional`).
  2. Friction & trading: `mean_total_cost_usd`, `mean_turnover_shares`, `n_trades`, `n_planned_inaction`.
  3. Coverage & operational risk: `coverage_rate` (fraction of active steps with valid signal), `time_without_model` (fraction of path calendar time in `unavailable_signal`), `gap_risk_exposure` (mean $|S_{k} - S_{k_{\text{last}}}| \cdot |h_{k^-} - \Delta_{\text{oracle},k}|$ accumulated during outages), and `fallback_cost` (paired RMSE degradation attributable to outage steps vs. uninterrupted path).
  4. Paired inference: `paired_rmse_diff`, `paired_rel_rmse_reduction`, 95% bootstrap CI (`B = 10,000`), Holm–Bonferroni adjusted $p$-value, and frozen decision state (§3.3).

---

## 7. Preserved Cross-Milestone Disclosures

All prior repository disclosures remain intact and unmodified by `OE-90`:
- `OE-10`: untuned `T5`/`T8` operating point (`27.79%` of eligible M2A American puts flagged under `T5`/`T8`, `0 / 1,416` stress false accepts).
- `OE-21`: strictly exploratory status (`promotion_of_097_authorized = false`) and §8 SHA-256 prospective seal (`feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88`).
- `OE-30`: `MSTR` `no_data` and unknown quote timestamps/sizes preserved verbatim.
- `OE-31`: single-expiry scope and prior-date inspection disclosure.
- `OE-50`: non-PIT discrete-dividend retrospective call sensitivity warning.
- `OE-51`: explicitly **NO American MC** simulation claim (`T10`).
- `OE-70`: durable single-expiry `BoundSmileSlice` binding (`oe40.book.v2`).
- `OE-80` / `OE-80.1`: European continuous-carry multi-expiry surface scope, dual-qualification reporting, and stacked parent `OE-80.1` (`8fc6e71`) solver/surface hardening.
