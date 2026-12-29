# OE-90 Mathematical & Empirical Research Report (R1): Dynamic Hedging of European Options Under Multi-Expiry Surfaces and Transaction Costs

- **Task:** `OE-90-DOC-R1` (updating `OE-90-REPORT`, parent `OE-90-001`, workstream `options-pricing`)
- **Branch & Lineage:** `options-pricing/OE-90-dynamic-hedging` stacked on `OE-80.1` parent commit `8fc6e71` (`docs/oe90_spec.md` frozen at `f1d1441`; R0 record `0163c29` archived intact under `outputs/oe90_experiment_r0_archive/`; R1 hardening commit `8a28c44` adding adaptive log-mapped Heston quadrature up to `n_quad = 512`, 21-point Gauss–Hermite `merton_mv_delta` oracle, unified `M^1` `whalley_wilmott_half_width_shares`, `fill_delay_steps = 1` validator fix, SHA-256 bootstrap seeds, real non-zero ledger reconciliation residuals, and `R5` `coverage_guard_enforced = false`).
- **Provenance:** `data_provenance = "synthetic_offline_only"`, `config_name = "research"`, `schema_version = "oe90.experiment.v1"`. Zero `scipy` (`scipy_imported = false`), zero `cvxpy` (`cvxpy_imported = false`), zero network calls, zero live market data. Runtime environment: Python `3.12.10`, NumPy `2.5.5`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`.
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-29.

---

## 1. Executive Summary & Frozen Decision Answer

- **Primary Research Question:** *Using synthetic European cash-settled options and forecast-free hedging policies evaluated on identical contracts, market observations, fill rules, and realized price paths, can a surface-aware delta hedge reduce after-cost terminal replication error relative to a transparent Black–Scholes observed-IV delta hedge at useful model coverage?*
- **Up-Front Proxy-Tier Disclosure (`DOM D2`):** The large-scale `N = 1,000` paired `VAL` Monte Carlo comparison in §4–§5 evaluates surface-aware policies using the strictly $\mathcal{F}_t^{\text{obs}}$-measurable **2-point noisy finite-difference `fast_observable_wing_smile` proxy** (`0` `oe80.calibrate_ssvi` fits inside the `N = 1,000` loop). Those conclusions are separately corroborated in §6 by the **real rolling `OE-80` `SSVI`/`CNCS` calibration panel** (`n_roll = 25` on `R3_HESTON_SV`, `10` each on `R1`/`R2`/`R4`/`R5`, executing **`369` full `CNCS` fits + `749` full `SSVI` fits** with **`738` cache hits** and **`0 / 369`** strike/maturity leaks) and the 5-path daily-vs-periodic-vs-fast benchmark (`recalibration_vs_approx.json`), where full daily `OE-80` `SSVI` outperforms the fast wing proxy (`$73.97` vs. `$87.45` vs. BSM `$99.00`).
- **Frozen Headline Decision State (Verbatim from `outputs/oe90_experiment/manifest.json` & `val_results_summary.json`):**
  > **`headline_decision_state = "surface_wins_after_costs"`**
- **Primary Test Summary (`R3_HESTON_SV`, `atm_call_63d`, daily rebalancing, `5 bps` half-spread, `$0` ticket fee, `N = 1,000` paired `VAL` paths, `V_0 = $419.21`, gross notional `$10,000`):**
  - **`BSM_OBSERVED_IV` (Baseline):** `RMSE = $108.67` (`25.92%` of `V_0`, `108.67 bps` of notional), bias `-$22.19`, `std = $106.43`, `MAE = $84.92`, `CVaR95 = $273.85` (`65.33%` of `V_0`), `VaR95 = $214.32`, worst shortfall `$562.18`, mean cost `$18.70` (`63.34` trades, `368.14` shares turnover), coverage `100.00%`.
  - **`SURFACE_SSVI_TOTAL_DELTA` (Primary Challenger, R1):** `RMSE = $99.57` (`23.75%` of `V_0`, `99.57 bps` of notional), bias `-$28.83`, `std = $95.35`, `MAE = $76.27`, `CVaR95 = $251.78` (`60.06%` of `V_0`), `VaR95 = $191.44`, worst shortfall `$558.99`, mean cost `$18.05` (`61.37` trades, `354.76` shares turnover), coverage **`95.82%`** (`time_without_model = 4.18%`, `2.63` unavailable `wing_quote_unidentified` steps/path, `gap_risk_exposure = 4.07`).
  - **Paired Inference (`B = 10,000` path-level bootstrap, deterministic SHA-256 seed derivation from `BOOT_SEED = 20260999`, `holm_family_size = 3`):**
    - Paired relative RMSE reduction: **`+8.37%`** (`+0.083716`, `+$9.10` USD, `SE = 1.34%`), 95% CI **`[+5.76%, +11.05%]`** (`[$6.20, $12.13]` USD) — strictly exceeds the pre-registered `+5.0%` materiality floor and excludes `0`.
    - Holm–Bonferroni adjusted two-sided $p$-value: **`p_adj = 3.00e-4`** (`p_raw = 1.00e-4`).
    - Tail-risk guard: `CVaR95` ratio **`0.9194x <= 1.10x`** (**PASS**; worst-5% shortfall improves by `8.06%`).
    - Coverage guard: **`95.82% >= 85.00%`** (`coverage_guard_enforced = true`, `coverage_guard_ok = true`, **PASS**).
- **Secondary Research Question Answer (Unified `M^1` No-Trade Bands vs. Fixed Schedules on `R3_HESTON_SV`, `atm_call_63d`):**
  - At the primary `5 bps` half-spread, neither precommitted band beats `ssvi_daily` (`$99.57`) on RMSE: `ssvi_ww_band` (`$100.09`, `-0.52%`, `p_holm = 4.70e-2`) and `ssvi_fixed_band` (`$100.22`, `-0.65%`, `p_holm = 4.00e-3`) cut trades by `37–39%` (`37.26` and `38.52` vs. `61.37`) and cut cost by `$0.76–$1.12` at a `~$0.52–$0.65` RMSE trade-off, while `ssvi_weekly` degrades RMSE sharply (`$133.06`, `-33.63%`, `p_holm = 3.00e-4`). Under unified `M^1` scaling (`whalley_wilmott_half_width_shares`), `bsm_ww_band` exhibits matched trade suppression (`39.33` trades, `24.50` planned inaction vs. `ssvi_ww_band` `24.10`).
  - Under high friction (`25 bps` half-spread), both precommitted bands significantly beat `ssvi_daily` (`$142.85`): **`ssvi_ww_band`** cuts RMSE to `$136.89` (**`+4.17%`**, `CI [+3.07%, +5.27%]`, `p_holm = 3.00e-4`, `26.42` trades, `34.94` planned inaction, cost `$77.44` vs. `$90.27`, `CVaR95 $335.45` vs. `$340.36`) and **`ssvi_fixed_band`** cuts RMSE to `$141.11` (`+1.22%`, `CI [+0.87%, +1.58%]`, `p_holm = 3.00e-4`), while `bsm_ww_band` similarly improves over `bsm_daily` (`$140.57` vs. `$146.34`, `34.98` planned inaction), and fixed `ssvi_2day` achieves the lowest `25 bps` RMSE (`$135.01`, cost `$72.59`).
- **Scoped Engineering Recommendation (NOT Real-Market Alpha):**
  - For **simulated European cash-settled single-option risk management** in negatively skewed stochastic-volatility or jump regimes with moderate spreads (`<= 10 bps`), skew-adjusted minimum-variance SSVI total delta (`SURFACE_SSVI_TOTAL_DELTA`, or `DEV`-shrunk `DEV_MINVAR_SURFACE` with `beta_dev = 0.75`) is materially preferable to flat `BSM_OBSERVED_IV` and dramatically preferable to wrong-sign sticky-moneyness delta (`SURFACE_SSVI_STICKY_MONEYNESS`, which *loses* by `-15.75%` on `R3` `atm_call_63d`) or raw piecewise-linear `CNCS_KNOT_DIAGNOSTIC` (`$236.82` rolling RMSE).
  - **Strict boundaries where `SURFACE_SSVI_TOTAL_DELTA` does NOT win:** (i) zero-skew single options (`R1_BSM_MATCHED` and `R2_TERM_VOL` `atm_call_63d`/`otm_put_63d`: `no_winner_inconclusive`), (ii) multi-strike/multi-tenor books where low-vega wing legs trigger frequent `wing_quote_unidentified` `hold_last` freezes (`R3` and `R5` `portfolio_3leg`: `bsm_wins_after_costs` with `RMSE -6.01%` / `-9.37%` and `CVaR95` ratio `1.1683x` / `1.3085x > 1.10x`), and (iii) high friction (`25 bps` half-spread or `5 bps + $1/trade` ticket fee: `no_winner_inconclusive` as relative edge compresses below `5%`).
  - **No fair-value, live-market, or trading-edge claim is made.** All results apply solely to synthetic European cash-settled replication under continuous carry.

---

## 2. Primary-Source Locators & Continuous-vs-Discrete Framing

This report executes the frozen pre-analysis specification in `docs/oe90_spec.md` (`f1d1441`, editorial/R1 clarifications at `8a28c44`) and preserves all seven verified primary-source locators:

1. **Black, F., & Scholes, M. (1973).** *"The Pricing of Options and Corporate Liabilities."* *Journal of Political Economy*, Vol. 81, No. 3, pp. 637–654. Continuous-time frictionless self-financing replication under constant-vol GBM (`R1_BSM_MATCHED` control).
2. **Merton, R. C. (1976).** *"Option pricing when underlying stock returns are discontinuous."* *Journal of Financial Economics*, Vol. 3, Nos. 1–2, pp. 125–144. Poisson-weighted BSM pricing and structural incompleteness of discontinuous jumps under delta hedging alone (`R4_MERTON_JUMP`).
3. **Leland, H. E. (1985).** *"Option Pricing and Replication with Transactions Costs."* *Journal of Finance*, Vol. 40, No. 5, pp. 1283–1301. Discrete-time transaction-cost drag scaling with rehedging frequency (`{0, 2, 5, 10, 25} bps` sweep and fixed-interval counterfactuals).
4. **Heston, S. L. (1993).** *"A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options."* *Review of Financial Studies*, Vol. 6, No. 2, pp. 327–343; paired with **Albrecher, H., Mayer, P., Schoutens, W., & Tistaert, J. (2007).** *"The Little Heston Trap."* *Wilmott Magazine*, January 2007 (Issue 1), pp. 83–92. Branch-cut-safe $g_2$ characteristic function with R1 adaptive log-mapped Gauss–Legendre quadrature (`n_quad` auto-escalating `64 -> 128 -> 256 -> 512` as $v_t \tau$ shrinks) used for all `R3`/`R5` pricing and isolated `ORACLE_REFERENCE` Greeks.
5. **Whalley, A. E., & Wilmott, P. (1997).** *"An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs."* *Mathematical Finance*, Vol. 7, No. 3, pp. 307–324. Small-cost asymptotic no-trade half-width implemented via the canonical `M^1` scale-invariant helper `whalley_wilmott_half_width_shares`:
   $$H_{\text{shares},t} = M \cdot \kappa_{\text{WW}} \left(\frac{3}{2} e^{-r(T-t)} \lambda S_t \left(\frac{\Gamma_{\text{book},t}}{M}\right)^2\right)^{1/3}, \qquad M = \sum_i |q_i| m_i.$$
6. **Bartlett, B. (2006).** *"Hedging under the SABR Model."* *Wilmott Magazine*, July/August 2006, Issue 4, pp. 2–4 *(bibliographic note: cited as Vol. 4, No. 6 in some indices)*; and **Alexander, C., & Nogueira, L. M. (2007).** *"Model-free hedge ratios and scale-invariant models."* ***Journal of Banking & Finance***, **Vol. 31, No. 6, pp. 1839–1861**. Proves that in scale-invariant models (including Heston and Merton), the exact model price partial $\partial V / \partial S$ equals the sticky-moneyness delta $\Delta_{\text{SM}} = \Delta_{\text{BS}} - \frac{\mathcal{V}_{\text{BS}}^{\text{raw}}}{S}\frac{\partial\sigma}{\partial k}$, which is **not** minimum-variance when $\rho \ne 0$ or jumps are asymmetric; incorporating spot–vol covariance reverses the skew sign to $\Delta_{\text{MV}} = \Delta_{\text{BS}} + \frac{\mathcal{V}_{\text{BS}}^{\text{raw}}}{S}\frac{\partial\sigma}{\partial k}$ under negative skew ($\rho < 0 \implies \partial\sigma/\partial k < 0$).
7. **Gatheral, J., & Jacquier, A. (2014).** *"Arbitrage-free SVI volatility surfaces."* *Quantitative Finance*, Vol. 14, No. 1, pp. 59–71 (`arXiv:1204.0646`). Modified power-law SSVI parameterization and analytic $\partial\sigma_{\text{SSVI}}/\partial k$ used by all surface policies.

### Continuous-vs-Discrete Boundary, Sign-Contrast Verification & R1 Oracle Restoration

- **Verified Analytic Sign Contrast (`docs/oe90_spec.md` §6.2, Heston ATM call $S=K=100, T=0.25, r=0.04, q=0.01, v_0=\theta_v=0.04, \kappa=2, \xi=0.5, \rho=-0.7$):**
  $$\Delta_{\text{MV}}^{\text{Heston}}\ (0.48805) \;<\; \Delta_{\text{BS}}\ (0.54880) \;<\; \Delta_{\text{SM}}\ (0.62573),$$
  with forecast-free $\Delta_{\text{SSVI-MV}} = 0.4719$ moving in the variance-minimizing direction while $\Delta_{\text{SM}} = 0.6257$ moves in the opposite direction.
- **Empirical Confirmation on `VAL` (`R3_HESTON_SV`, `atm_call_63d`, `5 bps`):** `SURFACE_SSVI_TOTAL_DELTA` lowers RMSE to `$99.57` (`+8.37%` vs. `BSM_OBSERVED_IV` `$108.67`), whereas `SURFACE_SSVI_STICKY_MONEYNESS` worsens RMSE to `$125.78` (`-15.75%`, `CVaR95 = $306.47`, ratio `1.1191x` -> `bsm_wins_after_costs`) — a `$26.21` RMSE swing driven purely by the Alexander–Nogueira / Bartlett sign term.
- **R1 Oracle Restoration (`DOM D1` & `DOM D3`):**
  - In R0 (`0163c29`), fixed `n_quad = 48` under-integrated Heston characteristic-function tails when $v_t \tau$ became small, injecting finite-difference noise into `dV/dv` that inflated `ORACLE_REFERENCE` turnover to `456.45` shares (`$105.89` RMSE at `5 bps`). With R1 adaptive log-mapped quadrature up to `n_quad = 512`, `R3` `ORACLE_REFERENCE` turnover drops to `359.79` shares and RMSE drops to **`$98.77`** at `5 bps` (`$94.15` at `0 bps`, `$79.97` on `otm_put_63d`, **`$85.93`** on `portfolio_3leg`) — cleanly outperforming every forecast-free policy at `0–10 bps` (and trailing slightly only at `25 bps` / `$1`-ticket fees where higher daily rebalancing count `63.94` vs. `61.37` trades incurs extra friction).
  - Similarly, replacing R0's `merton_price_delta` ($\partial V_{\text{Merton}}/\partial S$) with R1's exact 21-point Gauss–Hermite minimum-variance jump delta `merton_mv_delta` ($\Delta_{\text{MV}}^{\text{Merton}} = \frac{\sigma_d^2 S^2 \partial V/\partial S + \lambda S \mathbb{E}[(e^J - 1)(V(S e^J) - V(S))]}{\sigma_d^2 S^2 + \lambda S^2 \mathbb{E}[(e^J - 1)^2]}$) turns `R4_MERTON_JUMP` `ORACLE_REFERENCE` from the worst dynamic policy in R0 (`$248.76`) into the **best** policy across every `R4` contract (`$215.00` / `$199.20` / `$181.29`, cutting `CVaR95` by `24–34%`).

---

## 3. `DEV` Pilot Sizing, Hyperparameter Selection & C++ Parity

All sample-size freezing and hyperparameter tuning were performed strictly on `DEV` (`DEV_SEED = 20260910`, `R3_HESTON_SV`, `atm_call_63d`, `5 bps`, `$0` fee) before any `VAL` (`VAL_SEED = 20260920`) path was run (`outputs/oe90_experiment/dev_pilot_summary.json` & `manifest.json`).

### 3.1 `DEV` Pilot Sample-Size Calculation (`n_pilot = 200`)

- **Pilot Paired Bootstrap (`B = 2,000`):** `BSM_OBSERVED_IV` RMSE = `$111.11`, `SURFACE_SSVI_TOTAL_DELTA` RMSE = `$101.85`, paired RMSE diff = `+$9.26` (`95% CI [$3.26, $15.26]`), paired relative RMSE reduction = **`+8.33%`** (`95% CI [+2.94%, +14.04%]`, `p_raw = 5.00e-4`, `se_rel_rmse_reduction = 0.02805`).
- **Frozen `VAL` Sample Size:** Targeting `SE <= 0.010` yields `n_val_raw_from_se_rule = 1574`, capped at the pre-registered upper bound `[400, 1000]` -> **`n_val_frozen = 1000`** paired paths per regime.

### 3.2 `DEV`-Selected Hyperparameters (Frozen Before `VAL`)

| `beta_dev` Grid | `DEV` RMSE ($) | `kappa_ww` Grid | `DEV` RMSE ($) | `DEV` Cost ($) | `h_fix` Grid | `DEV` RMSE ($) | `DEV` Cost ($) |
| --: | --: | --: | --: | --: | --: | --: | --: |
| `0.00` | `105.79` | `0.25` | `101.84` | `17.28` | `0.01` | `101.56` | `17.35` |
| `0.25` | `102.93` | **`0.50` *(selected)*** | **`101.76`** | **`16.50`** | **`0.02` *(selected)*** | **`101.11`** | **`16.81`** |
| `0.50` | `101.29` | `1.00` | `103.52` | `14.49` | `0.05` | `104.08` | `14.77` |
| **`0.75` *(selected)*** | **`100.92`** | `2.00` | `108.74` | `11.73` | — | — | — |
| `1.00` | `101.85` | `4.00` | `131.25` | `9.51` | — | — | — |
| `1.25` | `104.04` | — | — | — | — | — | — |
| `1.50` | `107.41` | — | — | — | — | — | — |

### 3.3 C++17 `bsm_pricer_cli` Parity Audit (`manifest.json`)

- `checked = true`, `ok = true`, `n_samples = 15`, `n_subprocesses = 1`, `tol = 1e-10`, `failures = []`.
- Max absolute differences between Python BSM helpers and C++17 `bsm_pricer_cli`:
  - `price`: **`4.263e-14`** | `greeks_price`: **`4.263e-14`** | `delta`: **`1.110e-16`** | `vega_per_001`: **`1.110e-16`** | `gamma`: **`0.0`**.

---

## 4. `VAL` 5-Regime × 3-Contract Results (`5 bps`, `$0` Fee, `N = 1,000`) & R0-vs-R1 Audit

All figures below are transcribed verbatim from R1 `outputs/oe90_experiment/val_results_summary.json` (`VAL_SEED = 20260920`, `n_val = 1000`, `n_bootstrap = 10000`, SHA-256 deterministic seeds from `BOOT_SEED = 20260999`).
- **Proxy-Tier Scope (`DOM D2`):** Every `N = 1,000` `VAL` surface policy row below uses the observable 2-point noisy FD `fast_observable_wing_smile` proxy (`0` `oe80.calibrate_ssvi` fits); real rolling `OE-80` `SSVI`/`CNCS` calibrations are reported separately in §6.
- **Multi-Tenor Closeout Mark Distinction (`IMPL N1`):** For single-expiry contracts (`atm_call_63d`, `otm_put_63d`, all legs `expiry <= T = 0.25`), the reported discounted replication error equals the exported ledger intrinsic settlement $e^{-rT}(\Pi_T - \text{Payoff}_T)$. For `portfolio_3leg` (`-2` 63d `K=100` call, `+1` 63d `K=108` call, `+1` 126d `K=100` call evaluated over the 63-day horizon `T = 0.25`), `oe90_experiment._effective_discounted_error` closes the surviving 126-day leg at its exact $\mathbb{Q}$-model 63-day mark `bench_usd[-1]` ($e^{-rT}(\Pi_T - V_T^{\text{bench}})$) so no artificial time-value jump distorts the 63-day hedging error, whereas raw exported ledger JSONs also record intrinsic terminal cash settlement separately.
- **Reconciliation (`IMPL D4`):** Every `N = 1,000` ledger run reconciled within `max_reconcile_residual_usd <= 1.09e-11` USD, and all 6 detailed paths × 5 policies in `explorer_paths.json` (`all_reconciled_ok = true`) report real `max_step_residual_usd = 0.0` and non-zero `discounted_telescoping_residual_usd` in `[1.421e-14, 3.865e-12]` USD.

### 4.1 Complete 5-Regime × 3-Contract Headline Matrix (`5bps_fee0`, R1)

| Regime | Contract (`V_0` / Notional) | Policy | RMSE ($) | RMSE (`% V_0`) | RMSE (`bps`) | Bias ($) | CVaR95 ($) | Worst ($) | Cost ($) | Trades | Turnover (sh) | Cov | `twm` | Gap Risk | Rel. Diff vs. BSM (`95% CI`) | `p_holm` | Decision State |
| :- | :- | :- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | :- | --: | :- |
| **`R1_BSM_MATCHED`** | `atm_call_63d` (`$474.16` / `$10k`) | `BSM_OBSERVED_IV` | `52.67` | `11.11%` | `52.67` | `-19.53` | `136.18` | `191.49` | `18.44` | `63.73` | `363.06` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `52.67` | `11.11%` | `52.67` | `-19.53` | `136.18` | `191.49` | `18.44` | `63.73` | `363.06` | `1.0000` | `0.0000` | `0.00` | `+0.00%` (`[-0.00%, +0.00%]`) | `1.00e+00` | `no_winner_inconclusive` |
| **`R1_BSM_MATCHED`** | `otm_put_63d` (`$199.47` / `$10k`) | `BSM_OBSERVED_IV` | `45.14` | `22.63%` | `45.14` | `-12.18` | `121.82` | `248.82` | `12.92` | `63.17` | `266.24` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `45.14` | `22.63%` | `45.14` | `-12.18` | `121.82` | `248.82` | `12.92` | `63.17` | `266.24` | `1.0000` | `0.0000` | `0.00` | `+0.00%` (`[-0.00%, +0.00%]`) | `1.00e+00` | `no_winner_inconclusive` |
| **`R1_BSM_MATCHED`** | `portfolio_3leg` (`$77.27` / `$40k`) | `BSM_OBSERVED_IV` | `65.82` | `85.18%` | `16.45` | `-17.20` | `165.85` | `383.28` | `16.39` | `64.00` | `323.73` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `65.82` | `85.18%` | `16.45` | `-17.20` | `165.85` | `383.28` | `16.39` | `64.00` | `323.73` | `1.0000` | `0.0000` | `0.00` | `+0.00%` (`[-0.00%, +0.00%]`) | `1.00e+00` | `no_winner_inconclusive` |
| **`R2_TERM_VOL`** | `atm_call_63d` (`$528.25` / `$10k`) | `BSM_OBSERVED_IV` | `58.66` | `11.10%` | `58.66` | `-16.38` | `144.42` | `287.92` | `17.66` | `63.22` | `347.19` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `58.67` | `11.11%` | `58.67` | `-16.36` | `144.44` | `288.45` | `17.66` | `63.22` | `347.23` | `1.0000` | `0.0000` | `0.00` | `-0.01%` (`[-0.16%, +0.13%]`) | `1.00e+00` | `no_winner_inconclusive` |
| **`R2_TERM_VOL`** | `otm_put_63d` (`$246.00` / `$10k`) | `BSM_OBSERVED_IV` | `50.92` | `20.70%` | `50.92` | `-11.99` | `125.66` | `227.70` | `13.17` | `62.24` | `273.15` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `50.99` | `20.73%` | `50.99` | `-12.00` | `126.03` | `228.12` | `13.18` | `62.24` | `273.17` | `1.0000` | `0.0000` | `0.00` | `-0.15%` (`[-0.30%, +0.01%]`) | `1.88e-01` | `no_winner_inconclusive` |
| **`R2_TERM_VOL`** | `portfolio_3leg` (`$148.40` / `$40k`) | `BSM_OBSERVED_IV` | `60.40` | `40.70%` | `15.10` | `-12.90` | `150.17` | `478.22` | `15.41` | `64.00` | `303.92` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `57.24` | `38.57%` | `14.31` | `-13.00` | `139.74` | `469.91` | `15.06` | `64.00` | `296.65` | `1.0000` | `0.0000` | `0.00` | `+5.24%` (`[+4.01%, +6.56%]`) | `3.00e-04` | `surface_wins_after_costs` |
| **`R3_HESTON_SV`** *(PRIMARY)* | `atm_call_63d` (`$419.21` / `$10k`) | `BSM_OBSERVED_IV` | `108.67` | `25.92%` | `108.67` | `-22.19` | `273.85` | `562.18` | `18.70` | `63.34` | `368.14` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | **`SURFACE_SSVI_TOTAL_DELTA`** | **`99.57`** | **`23.75%`** | **`99.57`** | **`-28.83`** | **`251.78`** | **`558.99`** | **`18.05`** | **`61.37`** | **`354.76`** | **`0.9582`** | **`0.0418`** | **`4.07`** | **`+8.37%` (`[+5.76%, +11.05%]`)** | **`3.00e-04`** | **`surface_wins_after_costs`** |
| | | `DEV_MINVAR_SURFACE` | `99.08` | `23.64%` | `99.08` | `-27.62` | `250.78` | `560.06` | `18.12` | `61.37` | `356.36` | `0.9582` | `0.0418` | `4.08` | `+8.82%` (`[+6.65%, +11.02%]`) | `3.00e-04` | `surface_wins_after_costs` |
| | | `SURFACE_SSVI_STICKY_MONEYNESS` | `125.78` | `30.00%` | `125.78` | `-19.21` | `306.47` | `567.50` | `18.64` | `61.35` | `368.24` | `0.9582` | `0.0418` | `4.13` | `-15.75%` (`[-18.09%, -13.55%]`) | `3.00e-04` | `bsm_wins_after_costs` |
| **`R3_HESTON_SV`** | `otm_put_63d` (`$185.22` / `$10k`) | `BSM_OBSERVED_IV` | `94.06` | `50.78%` | `94.06` | `-10.71` | `254.34` | `423.02` | `12.11` | `59.97` | `248.65` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `80.48` | `43.45%` | `80.48` | `-17.73` | `210.28` | `415.37` | `12.61` | `60.89` | `257.96` | `0.9506` | `0.0494` | `3.00` | `+14.44%` (`[+11.53%, +17.36%]`) | `3.00e-04` | `surface_wins_after_costs` |
| | | `DEV_MINVAR_SURFACE` | `80.57` | `43.50%` | `80.57` | `-16.32` | `211.97` | `412.64` | `12.39` | `60.89` | `253.67` | `0.9506` | `0.0494` | `3.00` | `+14.35%` (`[+11.97%, +16.77%]`) | `3.00e-04` | `surface_wins_after_costs` |
| | | `SURFACE_SSVI_STICKY_MONEYNESS` | `104.73` | `56.54%` | `104.73` | `-6.43` | `289.74` | `393.59` | `10.87` | `60.57` | `224.14` | `0.9506` | `0.0494` | `3.02` | `-11.34%` (`[-13.68%, -9.03%]`) | `3.00e-04` | `bsm_wins_after_costs` |
| **`R3_HESTON_SV`** | `portfolio_3leg` (`$143.56` / `$40k`) | `BSM_OBSERVED_IV` | `98.41` | `68.55%` | `24.60` | `-22.76` | `202.44` | `292.40` | `19.75` | `64.00` | `388.72` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `104.33` | `72.67%` | `26.08` | `-14.74` | `236.51` | `604.13` | `17.21` | `58.61` | `338.15` | `0.9145` | `0.0855` | `141.94` | `-6.01%` (`[-12.34%, -0.26%]`) | `7.60e-02` | `bsm_wins_after_costs` *(tail `1.1683x`)* |
| | | `DEV_MINVAR_SURFACE` | `104.20` | `72.58%` | `26.05` | `-15.29` | `234.20` | `606.22` | `17.06` | `58.61` | `335.49` | `0.9145` | `0.0855` | `142.46` | `-5.88%` (`[-12.15%, -0.24%]`) | `7.60e-02` | `bsm_wins_after_costs` *(tail `1.1569x`)* |
| | | `SURFACE_SSVI_STICKY_MONEYNESS` | `119.73` | `83.40%` | `29.93` | `-19.84` | `244.29` | `621.57` | `16.71` | `58.61` | `330.05` | `0.9145` | `0.0855` | `154.97` | `-21.67%` (`[-27.40%, -16.42%]`) | `3.00e-04` | `bsm_wins_after_costs` |
| **`R4_MERTON_JUMP`** | `atm_call_63d` (`$455.70` / `$10k`) | `BSM_OBSERVED_IV` | `238.36` | `52.31%` | `238.36` | `-12.97` | `871.03` | `1630.88` | `16.44` | `63.42` | `322.79` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `218.44` | `47.94%` | `218.44` | `-19.32` | `765.80` | `1563.37` | `15.29` | `64.00` | `299.27` | `1.0000` | `0.0000` | `0.00` | `+8.35%` (`[+5.90%, +10.33%]`) | `3.00e-04` | `surface_wins_after_costs` |
| | | `DEV_MINVAR_SURFACE` | `220.13` | `48.31%` | `220.13` | `-17.99` | `781.13` | `1565.31` | `15.44` | `64.00` | `302.54` | `1.0000` | `0.0000` | `0.00` | `+7.65%` (`[+5.67%, +9.26%]`) | `3.00e-04` | `surface_wins_after_costs` |
| **`R4_MERTON_JUMP`** | `otm_put_63d` (`$205.40` / `$10k`) | `BSM_OBSERVED_IV` | `229.01` | `111.49%` | `229.01` | `+0.37` | `844.42` | `1894.41` | `10.02` | `62.60` | `206.72` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `202.15` | `98.42%` | `202.15` | `-10.85` | `705.41` | `1507.73` | `10.26` | `64.00` | `209.98` | `1.0000` | `0.0000` | `0.00` | `+11.73%` (`[+9.09%, +13.80%]`) | `3.00e-04` | `surface_wins_after_costs` |
| **`R4_MERTON_JUMP`** | `portfolio_3leg` (`$87.84` / `$40k`) | `BSM_OBSERVED_IV` | `207.16` | `235.84%` | `51.79` | `-4.52` | `673.30` | `2052.66` | `15.01` | `64.00` | `295.46` | `1.0000` | `0.0000` | `0.00` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `188.64` | `214.75%` | `47.16` | `-6.82` | `556.76` | `1798.72` | `11.95` | `64.00` | `235.63` | `1.0000` | `0.0000` | `0.00` | `+8.94%` (`[+4.60%, +12.07%]`) | `3.00e-04` | `surface_wins_after_costs` |
| **`R5_SPARSE_NOISY_OUTAGE`** | `atm_call_63d` (`$419.21` / `$10k`) | `BSM_OBSERVED_IV` | `113.20` | `27.00%` | `113.20` | `-20.49` | `282.48` | `503.44` | `17.10` | `54.21` | `336.79` | `0.8514` | `0.1486` | `76.37` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `102.80` | `24.52%` | `102.80` | `-24.11` | `261.37` | `469.64` | `16.54` | `52.33` | `325.21` | `0.8148` | `0.1852` | `70.39` | `+9.19%` (`[+6.68%, +11.73%]`) | `3.00e-04` | `surface_wins_after_costs` *(`cov_enf=false`, `cov_ok=null`)* |
| | | `DEV_MINVAR_SURFACE` | `102.42` | `24.43%` | `102.42` | `-23.41` | `261.91` | `475.33` | `16.59` | `52.33` | `326.37` | `0.8148` | `0.1852` | `70.33` | `+9.53%` (`[+7.49%, +11.66%]`) | `3.00e-04` | `surface_wins_after_costs` *(`cov_enf=false`, `cov_ok=null`)* |
| **`R5_SPARSE_NOISY_OUTAGE`** | `otm_put_63d` (`$185.22` / `$10k`) | `BSM_OBSERVED_IV` | `101.29` | `54.69%` | `101.29` | `-12.37` | `269.24` | `453.86` | `11.39` | `51.38` | `234.93` | `0.8514` | `0.1486` | `69.89` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `87.07` | `47.01%` | `87.07` | `-16.92` | `222.85` | `428.34` | `11.91` | `52.02` | `244.55` | `0.8098` | `0.1902` | `61.89` | `+14.04%` (`[+11.22%, +16.80%]`) | `3.00e-04` | `surface_wins_after_costs` *(`cov_enf=false`, `cov_ok=null`)* |
| **`R5_SPARSE_NOISY_OUTAGE`** | `portfolio_3leg` (`$143.56` / `$40k`) | `BSM_OBSERVED_IV` | `104.31` | `72.65%` | `26.08` | `-16.76` | `218.63` | `506.81` | `17.91` | `54.64` | `352.80` | `0.8514` | `0.1486` | `83.96` | baseline | — | — |
| | | `SURFACE_SSVI_TOTAL_DELTA` | `114.08` | `79.46%` | `28.52` | `-15.43` | `286.07` | `676.19` | `16.19` | `49.85` | `318.46` | `0.7755` | `0.2245` | `211.90` | `-9.37%` (`[-16.07%, -3.14%]`) | `6.80e-03` | `bsm_wins_after_costs` *(tail `1.3085x`, `cov_ok=null`)* |

*Note on `R5` coverage & `fallback_cost` (`r5_fallback_diagnostic` on `R5_SPARSE_NOISY_OUTAGE | atm_call_63d`):* Per `docs/oe90_spec.md` §3.3 and R1 JSON schema, the `>= 85%` coverage guard is enforced on `R1`–`R4` (`coverage_guard_enforced = true`), while on `R5` `coverage_guard_enforced = false` and `coverage_guard_ok = null` so operational outage degradation is never mislabeled as passing a coverage guard (`1,000/1,000` paths experience outages; `n_paths_zero_outage = 0`). On `R5` `atm_call_63d`, `SURFACE_SSVI_TOTAL_DELTA` incurs `11.67` unavailable steps/path (`chain_outage_hold_last` + `wing_quote_unidentified`, `coverage = 81.48%`, `time_without_model = 18.52%`, `gap_risk_exposure = 70.39`), with exact paired **`fallback_cost_rmse_delta_usd = +$3.35`** (`$102.80` full `hold_last` RMSE minus `$99.45` matched uninterrupted RMSE; `r3_reference_rmse_usd = $99.57`). `BSM_OBSERVED_IV` drops to `85.14%` coverage (`9.36` `market_quote_outage_hold_last` steps/path, `gap_risk = 76.37`), confirming zero silent fallback (`Trap H5`).

### 4.2 Reference Policies (`UNHEDGED`, `FIXED_INITIAL_BSM`, `BSM_ENTRY_IV`, `ORACLE_REFERENCE`) at `5bps_fee0` (R1)

| Regime | Contract | `UNHEDGED` RMSE / CVaR95 ($) | `FIXED_INITIAL_BSM` RMSE / Cost ($) | `BSM_ENTRY_IV` RMSE / Cost ($) | `ORACLE_REFERENCE` RMSE / CVaR95 / Cost ($) |
| :- | :- | --: | --: | --: | --: |
| `R1_BSM_MATCHED` | `atm_call_63d` | `695.40` / `1947.61` | `308.10` / `5.53` | `52.67` / `18.44` | `52.67` / `136.18` / `18.44` |
| `R1_BSM_MATCHED` | `otm_put_63d` | `358.57` / `1143.38` | `257.78` / `2.80` | `45.14` / `12.92` | `45.14` / `121.82` / `12.92` |
| `R1_BSM_MATCHED` | `portfolio_3leg` | `400.14` / `636.19` | `264.94` / `2.50` | `65.82` / `16.39` | `65.82` / `165.85` / `16.39` |
| `R2_TERM_VOL` | `atm_call_63d` | `852.69` / `2539.76` | `373.77` / `5.53` | `68.43` / `17.07` | `58.65` / `144.44` / `17.66` |
| `R2_TERM_VOL` | `otm_put_63d` | `442.32` / `1388.32` | `322.76` / `2.98` | `60.63` / `12.77` | `50.91` / `125.53` / `13.17` |
| `R2_TERM_VOL` | `portfolio_3leg` | `391.17` / `576.81` | `252.73` / `2.23` | `84.24` / `13.19` | `56.98` / `139.73` / `15.01` |
| `R3_HESTON_SV` | `atm_call_63d` | `564.99` / `1474.70` | `298.23` / `5.56` | `118.23` / `18.41` | **`98.77` / `251.14` / `18.32`** |
| `R3_HESTON_SV` | `otm_put_63d` | `416.43` / `1478.50` | `282.95` / `2.54` | `96.85` / `11.67` | **`79.97` / `210.78` / `12.78`** |
| `R3_HESTON_SV` | `portfolio_3leg` | `398.28` / `569.89` | `271.27` / `2.88` | `122.05` / `17.09` | **`85.93` / `179.12` / `20.32`** |
| `R4_MERTON_JUMP` | `atm_call_63d` | `705.70` / `2031.93` | `343.26` / `5.55` | `237.02` / `16.30` | **`215.00` / `682.28` / `14.29`** *(21-pt GH `merton_mv_delta`)* |
| `R4_MERTON_JUMP` | `otm_put_63d` | `430.21` / `1521.85` | `302.90` / `2.72` | `226.10` / `10.01` | **`199.20` / `629.45` / `11.02`** *(21-pt GH `merton_mv_delta`)* |
| `R4_MERTON_JUMP` | `portfolio_3leg` | `388.52` / `604.37` | `271.20` / `2.63` | `203.69` / `14.46` | **`181.29` / `477.70` / `10.96`** *(21-pt GH `merton_mv_delta`)* |
| `R5_SPARSE_NOISY_OUTAGE` | `atm_call_63d` | `553.26` / `1448.54` | `302.16` / `5.54` | `110.35` / `17.79` | **`98.50` / `250.08` / `17.73`** |
| `R5_SPARSE_NOISY_OUTAGE` | `otm_put_63d` | `425.83` / `1513.37` | `285.69` / `2.53` | `105.47` / `11.92` | **`84.56` / `222.42` / `12.80`** |
| `R5_SPARSE_NOISY_OUTAGE` | `portfolio_3leg` | `396.32` / `569.62` | `276.77` / `2.87` | `111.17` / `16.41` | **`86.81` / `187.52` / `19.63`** |

*Key structural observations:*
1. **Sanity & Term-Structure Controls (`R1`, `R2`):** On `R1_BSM_MATCHED`, all dynamic policies agree identically to `$0.00` (zero spurious edge). On `R2_TERM_VOL`, single-expiry options show zero skew so surface and BSM deltas match (`-0.01%` / `-0.15%`, inconclusive), whereas multi-tenor `portfolio_3leg` benefits materially (`+5.24%`, `p_holm = 3.00e-4`) via multi-expiry forward-variance interpolation.
2. **Incomplete-Market Jump Stress & True `merton_mv_delta` Oracle (`R4_MERTON_JUMP`, `DOM D3`):** Terminal RMSE remains large (`$181–$218`, `47–215%` of `V_0`) for every policy, confirming Merton (1976) jump incompleteness. With R1's exact 21-point Gauss–Hermite `merton_mv_delta`, `ORACLE_REFERENCE` beats every forecast-free policy on all 3 contracts (`$215.00` vs. `SSVI $218.44` vs. `BSM $238.36` on `atm_call_63d`; `$199.20` vs. `$202.15` vs. `$229.01` on `otm_put_63d`; `$181.29` vs. `$188.64` vs. `$207.16` on `portfolio_3leg`), reducing `CVaR95` by `24–34%` relative to R0's scale-invariant `dV_Merton/dS` (`$248.76` / `$237.26` / `$218.26`), which behaved like wrong-sign sticky-moneyness delta (`$247.88`).
3. **Multi-Leg `wing_quote_unidentified` Failure (`R3`/`R5` `portfolio_3leg`):** On `portfolio_3leg`, the OTM `K = 108` 63-day leg frequently enters low-vega deep-OTM/ITM states where its 2-point wing IV quotes fail identifiability (`wing_quote_unidentified(leg=...)`), triggering `5.39` unavailable steps/path on `R3` (`coverage = 91.45%`, `gap_risk = 141.94`) and `14.15` unavailable steps/path on `R5` (`coverage = 77.55%`, `gap_risk = 211.90`, combining `chain_outage_hold_last` + `wing_quote_unidentified`). Because strict `hold_last` freezes the entire net 3-leg hedge whenever any leg's wing slope is unidentified, `SURFACE_SSVI_TOTAL_DELTA` loses to `BSM_OBSERVED_IV` (`-6.01%` / `-9.37%`, `CVaR95` ratio `1.1683x` / `1.3085x > 1.10x` -> **`bsm_wins_after_costs`**), whereas `ORACLE_REFERENCE` (`100%` coverage) achieves `$85.93` / `$86.81`.

### 4.3 R0 (`0163c29`, Archived) vs. R1 (`8a28c44`) Verification & Sensitivity Comparison (`DOM D1`, `DOM D3`, `DOM D4`)

| Target Metric (`5bps_fee0` unless noted) | R0 (`0163c29`, `n_quad=48`, `merton_price_delta`, `M^(2/3)` BSM WW) | R1 (`8a28c44`, adaptive log-mapped `n_quad<=512`, `merton_mv_delta`, unified `M^1` WW) | Root Cause of Shift |
| :- | :- | :- | :- |
| `R3 atm_call_63d` `SSVI_TOTAL` | `RMSE $99.97` (`+8.01%`), `CVaR95 $253.03`, `cov 91.98%`, `gap 56.21` | **`RMSE $99.57` (`+8.37%`), `CVaR95 $251.78`, `cov 95.82%`, `gap 4.07`** | Adaptive quadrature eliminates false `wing_quote_unidentified` drops at small $v_t \tau$ (`5.05 -> 2.63` steps) |
| `R3 atm_call_63d` `ORACLE_REF` | `RMSE $105.89`, `CVaR95 $277.30`, `cost $23.78` (`456.45` sh) | **`RMSE $98.77`, `CVaR95 $251.14`, `cost $18.32` (`359.79` sh)** | Eliminates `n_quad=48` FD `dV/dv` jitter; oracle now strictly beats all forecast-free hedges at `0–10 bps` |
| `R3 otm_put_63d` `SSVI_TOTAL` | `RMSE $81.35` (`+13.51%`), `CVaR95 $212.28`, `cov 88.16%` | **`RMSE $80.48` (`+14.44%`), `CVaR95 $210.28`, `cov 95.06%`** | Higher quadrature accuracy cuts `wing_quote_unidentified` from `7.46 -> 3.11` steps/path |
| `R3 portfolio_3leg` `SSVI_TOTAL` / `ORACLE` | `SSVI $102.08` (`-3.73%`, `cov 86.16%`) / `ORA $120.33` | **`SSVI $104.33` (`-6.01%`, `cov 91.45%`) / `ORA $85.93`** | Oracle jumps from `$120.33` -> `$85.93` (`-28.6%`); `SSVI` still loses via `wing_quote_unidentified` (`bsm_wins_after_costs`) |
| `R4 atm_call_63d` `ORACLE_REF` | `RMSE $248.76`, `CVaR95 $903.56` (`dV_Merton/dS`) | **`RMSE $215.00`, `CVaR95 $682.28` (`merton_mv_delta`)** | Exact 21-pt GH jump-covariance MV delta replaces scale-invariant price partial (`-13.6%` RMSE, `-24.5%` CVaR95) |
| `R4 otm_put_63d` / `port_3leg` `ORACLE_REF` | `$237.26` (`$871.27`) / `$218.26` (`$722.23`) | **`$199.20` (`$629.45`) / `$181.29` (`$477.70`)** | Same `merton_mv_delta` correction; oracle becomes best policy on every `R4` contract |
| `R5 atm_call_63d` `SSVI_TOTAL` | `RMSE $102.94` (`+9.06%`), `cov 78.19%`, `fb +$3.16` | **`RMSE $102.80` (`+9.19%`), `cov 81.48%`, `fb +$3.35`** | Fewer false `wing_quote_unidentified` drops; `coverage_guard_enforced=false, coverage_guard_ok=null` |
| `R5 portfolio_3leg` `SSVI_TOTAL` / `ORACLE` | `SSVI $107.47` (`-3.04%`, `cov 73.12%`) / `ORA $104.03` | **`SSVI $114.08` (`-9.37%`, `cov 77.55%`) / `ORA $86.81`** | Accurate tail valuation exposes true `hold_last` gap drag (`CVaR95` ratio `1.3085x`, `bsm_wins_after_costs`) |
| `R3` `bsm_ww_band` vs `ssvi_ww_band` (`5 bps`) | `BSM $108.69` (`7.98` inact) vs `SSVI $100.42` (`21.95` inact) | **`BSM $109.19` (`24.50` inact) vs `SSVI $100.09` (`24.10` inact)** | Unified `M^1` `whalley_wilmott_half_width_shares` fixes `M^(2/3)` `BSM` band mismatch |
| `R3` `bsm_ww_band` vs `ssvi_ww_band` (`25 bps`) | `BSM $145.91` (`11.89` inact, `$92.58`) vs `SSVI $137.59` (`32.65`, `$77.38`) | **`BSM $140.57` (`34.98` inact, `$80.96`) vs `SSVI $136.89` (`34.94`, `$77.44`)** | Apples-to-apples WW band cuts `BSM` `25 bps` RMSE by `$5.77` and `SSVI` by `$5.96` (`+4.17%`) |

---

## 5. Cost Sweep, Break-Even Half-Spread & Secondary No-Trade-Band Comparison

### 5.1 Full Friction Sweep (`R3_HESTON_SV`, `atm_call_63d`, `N = 1,000`, R1)

| Cost Regime | `BSM_OBSERVED_IV` RMSE / Cost ($) | `SURFACE_SSVI_TOTAL_DELTA` RMSE / Cost ($) | `DEV_MINVAR_SURFACE` RMSE / Cost ($) | `STICKY_MONEYNESS` RMSE ($) | `ORACLE_REF` RMSE / Cost ($) | `SSVI_TOTAL` vs. BSM Diff (`%`, `95% CI`) | `p_holm` | `CVaR95` Ratio | Frozen Decision (`SSVI_TOTAL`) |
| :- | --: | --: | --: | --: | --: | :- | --: | --: | :- |
| **`0bps_fee0`** | `106.17` / `0.00` | `95.02` / `0.00` | `94.90` / `0.00` | `123.84` | `94.15` / `0.00` | `+$11.15` (`+10.50%`, `[+7.85%, +13.13%]`) | `3.00e-4` | `0.9005x` | `surface_wins_after_costs` |
| **`2bps_fee0`** | `106.76` / `7.48` | `96.44` / `7.22` | `96.16` / `7.25` | `124.27` | `95.58` / `7.33` | `+$10.32` (`+9.67%`, `[+7.08%, +12.26%]`) | `3.00e-4` | `0.9087x` | `surface_wins_after_costs` |
| **`5bps_fee0`** *(PRIMARY)* | `108.67` / `18.70` | **`99.57` / `18.05`** | `99.08` / `18.12` | `125.78` | `98.77` / `18.32` | **`+$9.10` (`+8.37%`, `[+5.76%, +11.05%]`)** | **`3.00e-4`** | **`0.9194x`** | **`surface_wins_after_costs`** |
| **`10bps_fee0`** | `114.42` / `37.40` | `107.21` / `36.11` | `106.44` / `36.25` | `130.54` | `106.62` / `36.64` | `+$7.20` (`+6.30%`, `[+3.75%, +8.82%]`) | `3.00e-4` | `0.9331x` | `surface_wins_after_costs` |
| **`25bps_fee0`** | `146.34` / `93.49` | `142.85` / `90.27` | `141.63` / `90.62` | `158.48` | `143.27` / `91.59` | `+$3.49` (`+2.38%`, `[+0.28%, +4.42%]`) | `2.40e-2` | `0.9603x` | `no_winner_inconclusive` |
| **`5bps_fee1`** (`$1`/trade) | `136.42` / `82.04` | `131.21` / `79.42` | `130.27` / `79.49` | `148.09` | `132.21` / `82.25` | `+$5.21` (`+3.82%`, `[+1.42%, +6.13%]`) | `2.20e-3` | `0.9320x` | `no_winner_inconclusive` |

### 5.2 Break-Even Half-Spread Analysis (`[0, 25] bps`)

- **Primary `R3_HESTON_SV | atm_call_63d`:** **No zero-crossing on `[0, 25] bps` (break-even `> 25 bps`).** `RMSE_BSM - RMSE_SSVI` remains positive across the entire grid (`+$11.15, +$10.32, +$9.10, +$7.20, +$3.49` USD across `{0, 2, 5, 10, 25} bps`), with 95% CI excluding `0` even at `25 bps` (`p_holm = 2.40e-2`), but relative reduction compresses below the frozen `5%` materiality floor between `10 bps` (`+6.30%`) and `25 bps` (`+2.38%` -> `no_winner_inconclusive`). Adding a `$1.00/trade` ticket fee (`5bps_fee1`) adds `$61.37` (`SSVI`) to `$63.34` (`BSM`) of fixed fees per path, pulling relative RMSE reduction to `+3.82%` (`DEV_MINVAR_SURFACE` `+4.51%`, also below `5%` materiality -> `no_winner_inconclusive`).
- **Cross-Regime Break-Even Behavior:**
  - **Break-even `> 25 bps` (challenger ahead across `[0, 25] bps`):** `R3` `atm_call_63d` & `otm_put_63d`, `R4` all 3 contracts, `R5` `atm_call_63d` & `otm_put_63d`, `R2` `portfolio_3leg`.
  - **BSM ahead across `[0, 25] bps`:** `R2` `atm_call_63d` & `otm_put_63d` (noise-level zero-skew tie), and `R5` `portfolio_3leg` (BSM beats challenger across entire `[0, 25] bps` grid in R1).
  - **Interior Sign Crossing (`RMSE_BSM - RMSE_SSVI` turns from negative to positive):** `R3` `portfolio_3leg` crosses `0` at **`15.08 bps`**, where `SSVI`'s lower turnover (`338.15` vs. `388.72` shares) eventually offsets its `wing_quote_unidentified` `hold_last` drag. (`R1` `otm_put_63d` reports a machine-precision noise crossing at `1.06 bps` with `|diff| <= 2.4e-10` USD.)

### 5.3 Secondary No-Trade-Band & Fixed-Schedule Counterfactuals (`R3_HESTON_SV`, `atm_call_63d`, Unified `M^1` WW Scaling, R1)

Both `bsm_ww_band` and `ssvi_ww_band` invoke the identical canonical `M^1` scale-invariant helper `whalley_wilmott_half_width_shares` (`DOM D4` / `IMPL D1`), producing matched planned-inaction frequencies across every cost level:

| Cost | Variant (`SSVI` / `BSM`) | RMSE ($) | `CVaR95` ($) | Cost ($) | Trades | Planned Inact. | Turnover (sh) | Paired vs. `ssvi_daily` (`%`, `95% CI`, `p_holm`) |
| :- | :- | --: | --: | --: | --: | --: | --: | :- |
| **`0 bps`** | `ssvi_daily` / `bsm_daily` | `95.02` / `106.17` | `230.48` / `255.96` | `0.00` / `0.00` | `61.37` / `63.34` | `0.00` / `0.00` | `354.76` / `368.14` | baseline |
| | `ssvi_ww_band` / `bsm_ww_band` | `95.02` / `106.17` | `230.48` / `255.96` | `0.00` / `0.00` | `61.37` / `63.34` | `0.00` / `0.48` | `354.76` / `368.14` | `+0.00%` (`[0.00%, 0.00%]`, `1.00e+00`) *(WW $H_t \propto \lambda^{1/3}=0$)* |
| | `ssvi_fixed_band` / `bsm_fixed_band` | `95.84` / `106.58` | `231.77` / `257.13` | `0.00` / `0.00` | `38.52` / `38.15` | `22.84` / `25.85` | `339.71` / `353.94` | `-0.85%` (`[-1.26%, -0.45%]`, `3.00e-04`) |
| | `ssvi_2day` / `bsm_2day` | `101.88` / `112.44` | `252.68` / `275.80` | `0.00` / `0.00` | `31.44` / `32.88` | `31.00` / `31.00` | `284.29` / `297.51` | — |
| | `ssvi_weekly` / `bsm_weekly` | `131.09` / `139.29` | `346.40` / `371.95` | `0.00` / `0.00` | `13.54` / `13.98` | `50.00` / `50.00` | `219.66` / `229.50` | `-37.95%` (`[-48.63%, -28.01%]`, `3.00e-04`) |
| **`2 bps`** | `ssvi_daily` / `bsm_daily` | `96.44` / `106.76` | `238.91` / `262.91` | `7.22` / `7.48` | `61.37` / `63.34` | `0.00` / `0.00` | `354.76` / `368.14` | baseline |
| | `ssvi_ww_band` / `bsm_ww_band` | `96.73` / `107.07` | `239.17` / `263.66` | `6.95` / `7.23` | `42.32` / `44.22` | `19.04` / `19.60` | `341.31` / `355.57` | `-0.31%` (`[-0.66%, +0.04%]`, `8.30e-02`) |
| | `ssvi_fixed_band` / `bsm_fixed_band` | `97.22` / `107.17` | `239.95` / `263.97` | `6.92` / `7.19` | `38.52` / `38.15` | `22.84` / `25.85` | `339.71` / `353.94` | `-0.81%` (`[-1.23%, -0.39%]`, `3.00e-04`) |
| | `ssvi_2day` / `bsm_2day` | `102.94` / `112.78` | `259.37` / `281.60` | `5.81` / `6.06` | `31.44` / `32.88` | `31.00` / `31.00` | `284.29` / `297.51` | — |
| | `ssvi_weekly` / `bsm_weekly` | `131.76` / `139.43` | `351.56` / `376.57` | `4.51` / `4.70` | `13.54` / `13.98` | `50.00` / `50.00` | `219.66` / `229.50` | `-36.63%` (`[-47.05%, -26.78%]`, `3.00e-04`) |
| **`5 bps`** | **`ssvi_daily`** / `bsm_daily` | **`99.57`** / `108.67` | **`251.78`** / `273.85` | `18.05` / `18.70` | `61.37` / `63.34` | `0.00` / `0.00` | `354.76` / `368.14` | baseline |
| | `ssvi_ww_band` / `bsm_ww_band` | `100.09` / `109.19` | `252.47` / `274.61` | `16.93` / `17.63` | `37.26` / `39.33` | `24.10` / `24.50` | `332.29` / `346.81` | `-0.52%` (`[-1.02%, -0.01%]`, `4.70e-02`) |
| | `ssvi_fixed_band` / `bsm_fixed_band` | `100.22` / `109.01` | `252.27` / `274.43` | `17.29` / `17.98` | `38.52` / `38.15` | `22.84` / `25.85` | `339.71` / `353.94` | `-0.65%` (`[-1.07%, -0.24%]`, `4.00e-03`) |
| | `ssvi_2day` / `bsm_2day` | `105.14` / `113.93` | `269.46` / `290.39` | `14.52` / `15.16` | `31.44` / `32.88` | `31.00` / `31.00` | `284.29` / `297.51` | — |
| | `ssvi_weekly` / `bsm_weekly` | `133.06` / `139.96` | `359.39` / `383.54` | `11.27` / `11.74` | `13.54` / `13.98` | `50.00` / `50.00` | `219.66` / `229.50` | `-33.63%` (`[-44.01%, -23.93%]`, `3.00e-04`) |
| **`10 bps`** | `ssvi_daily` / `bsm_daily` | `107.21` / `114.42` | `273.52` / `293.14` | `36.11` / `37.40` | `61.37` / `63.34` | `0.00` / `0.00` | `354.76` / `368.14` | baseline |
| | `ssvi_ww_band` / `bsm_ww_band` | `107.44` / `114.85` | `273.19` / `292.53` | `32.82` / `34.24` | `32.79` / `35.03` | `28.57` / `28.79` | `322.05` / `336.62` | `-0.21%` (`[-1.01%, +0.58%]`, `5.89e-01`) |
| | `ssvi_fixed_band` / `bsm_fixed_band` | `107.46` / `114.46` | `273.18` / `292.75` | `34.58` / `35.96` | `38.52` / `38.15` | `22.84` / `25.85` | `339.71` / `353.94` | `-0.23%` (`[-0.64%, +0.18%]`, `5.35e-01`) |
| | `ssvi_2day` / `bsm_2day` | `110.35` / `117.49` | `286.64` / `305.62` | `29.03` / `30.32` | `31.44` / `32.88` | `31.00` / `31.00` | `284.29` / `297.51` | — |
| | `ssvi_weekly` / `bsm_weekly` | `136.00` / `141.65` | `372.60` / `395.27` | `22.54` / `23.49` | `13.54` / `13.98` | `50.00` / `50.00` | `219.66` / `229.50` | `-26.85%` (`[-36.53%, -17.57%]`, `3.00e-04`) |
| **`25 bps`** | `ssvi_daily` / `bsm_daily` | `142.85` / `146.34` | `340.36` / `354.42` | `90.27` / `93.49` | `61.37` / `63.34` | `0.00` / `0.00` | `354.76` / `368.14` | baseline |
| | **`ssvi_ww_band`** / `bsm_ww_band` | **`136.89`** / `140.57` | **`335.45`** / `347.81` | `77.44` / `80.96` | `26.42` / `28.84` | `34.94` / `34.98` | `303.61` / `318.10` | **`+4.17%` (`[+3.07%, +5.27%]`, `3.00e-04`)** |
| | **`ssvi_fixed_band`** / `bsm_fixed_band` | **`141.11`** / `144.66` | `338.42` / `352.22` | `86.46` / `89.91` | `38.52` / `38.15` | `22.84` / `25.85` | `339.71` / `353.94` | **`+1.22%` (`[+0.87%, +1.58%]`, `3.00e-04`)** |
| | **`ssvi_2day`** / `bsm_2day` | **`135.01`** / `138.56` | `339.74` / `353.39` | `72.59` / `75.79` | `31.44` / `32.88` | `31.00` / `31.00` | `284.29` / `297.51` | *(beats daily by `+$7.84`, lower turnover)* |
| | `ssvi_weekly` / `bsm_weekly` | `149.94` / `152.43` | `412.88` / `431.89` | `56.35` / `58.72` | `13.54` / `13.98` | `50.00` / `50.00` | `219.66` / `229.50` | `-4.96%` (`[-12.42%, +2.26%]`, `1.90e-01`) |

---

## 6. Real Rolling `OE-80` Calibration Study & Recalibration-vs-Approximation Benchmark

### 6.1 Compute, Cache & Leak-Audit Accounting (`manifest.json` & `rolling_oe80_study.json`)

- **Total Real `OE-80` Fits Executed (R1):**
  - **`369` full `CNCS` fits** (`calibrate_cncs` across the rolling subset: `50` `R1` + `50` `R2` + `175` `R3` + `50` `R4` + `44` `R5` = `369` non-outage chain bundles).
  - **`749` full `SSVI` fits** (`calibrate_ssvi`: `369` rolling + `315` `full_daily_oe80_ssvi` + `65` `periodic_5d_oe80_ssvi` = `749`).
  - **`738` cache hits** (`n_entries = 738` observation-keyed SHA-256 chain caches in the rolling study).
  - **Withheld-Strike & Withheld-Maturity Leak Audit:** **`0` leaks** across all **`369 / 369`** audited rolling chain bundles (`50` `R1`, `50` `R2`, `175` `R3`, `50` `R4`, `44` `R5`); every chain withheld both the hedged strike and hedged maturity so `OE-80` interpolated genuinely.
- **Wall Time & Unmeasured Windows `peak_ram_mb` Disclosure:**
  - `fit_wall_seconds = 306.86 s` (`163.47 s` rolling + `119.20 s` full-daily + `24.20 s` periodic-5d).
  - `total_wall_seconds = 2,613.41 s` (`~43.6 min` for the complete R1 `research` run).
  - **Explicit Disclosure (`peak_ram_mb: 0.0`):** `outputs/oe90_experiment/manifest.json` records `"peak_ram_mb": 0.0`. Inspection of `_get_peak_ram_mb()` in `python/qtlab_research/oe90_experiment.py` confirms this is an **unmeasured Windows fallback**, **NOT** actual zero RAM consumption (the Windows `ctypes.windll.psapi.GetProcessMemoryInfo` call lacks 64-bit `HANDLE` `restype`/`argtypes`, falls through to POSIX `import resource` which fails on Windows, and returns `0.0`). Actual memory usage during this Windows run was therefore not captured in `manifest.json`.

### 6.2 Real Rolling `OE-80` Calibration Study Across All 5 Regimes (`atm_call_63d`, `5 bps`, R1)

| Regime (`n_roll`, Cadence, Audited Bundles) | `BSM_OBS` RMSE ($) | `SSVI_TOTAL` RMSE ($) | `DEV_MINVAR` RMSE ($) | `STICKY_MNY` RMSE ($) | `ORACLE_REF` RMSE ($) | `CNCS_KNOT_DIAG` RMSE / Cov / Gap Risk | Paired `SSVI_TOTAL` vs. BSM (`%`, `95% CI`, `p_raw`) |
| :- | --: | --: | --: | --: | --: | :- | :- |
| **`R1_BSM_MATCHED`** (`10`, `every_15`, `50`) | `33.27` | `33.18` | `33.21` | `33.46` | `33.27` | `$161.34` / `7.46%` / `3330.69` | `+0.28%` (`[-1.35%, +1.15%]`, `0.615`) |
| **`R2_TERM_VOL`** (`10`, `every_15`, `50`) | `61.61` | `61.72` | `61.72` | `61.71` | `61.60` | `$126.29` / `7.78%` / `2982.74` | `-0.18%` (`[-1.13%, +0.42%]`, `0.400`) |
| **`R3_HESTON_SV`** (`25`, `every_10`, `175`) | `102.27` | **`92.62`** | **`89.08`** | `117.46` | **`89.66`** | **`$236.82` / `10.92%` / `1972.76`** | **`+9.43%`** (`[-12.16%, +36.36%]`, `0.383`) |
| **`R4_MERTON_JUMP`** (`10`, `every_15`, `50`) | `189.13` | **`161.78`** | `166.37` | `206.30` | **`146.73`** | `$208.30` / `7.78%` / `4338.31` | **`+14.46%`** (`[+1.15%, +20.20%]`, `0.037`) |
| **`R5_SPARSE_NOISY_OUTAGE`** (`10`, `every_15`, `44`) | `116.61` | **`112.62`** | **`108.52`** | `136.30` | **`112.58`** | `$299.30` / `6.67%` / `4607.16` | `+3.42%` (`[-24.62%, +30.80%]`, `0.837`) |

*Rolling study confirmation:* Real rolling `OE-80` `SSVI` calibration reproduces both the direction and magnitude of the `N = 1,000` proxy study (`R3` `+9.43%` vs. `+8.37%`, `R4` `+14.46%` vs. `+8.35%`, `R3` `STICKY_MONEYNESS` `$117.46` worse than BSM `$102.27`), with R1's restored oracles cleanly ahead (`R3` `$89.66`, `R4` `$146.73`). Meanwhile **`CNCS_KNOT_DIAGNOSTIC`** fails severely across every regime (`RMSE $126–$299`, coverage `6.67%–10.92%` due to strict `outside_strike_mesh` / knot-jump rejections, `gap_risk 1,973–4,607`), directly confirming `docs/oe80_math_report.md` §6 against differentiating raw piecewise-linear `CNCS` knots directly.

### 6.3 Full-Daily vs. Periodic 5-Day vs. Fast Wing-Smile Benchmark (`recalibration_vs_approx.json`, R1)

Evaluated on `5` paired `VAL` panel paths of `R3_HESTON_SV` (`atm_call_63d`, `63` steps, `5 bps` half-spread):

| Method | Full `SSVI` Fits | Total Wall (s) | Fit Wall (s) | Coverage | Mean Err ($) | RMSE ($) | Diff vs. Daily ($) | Mean Cost ($) | Mean `|dDelta|` | Max `|dDelta|` |
| :- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **`full_daily_oe80_ssvi`** | `315` | `119.33` | `119.20` | `96.83%` | `+$12.37` | **`$73.96`** | `0.00` | `$17.94` | `0.0000` | `0.0000` |
| **`periodic_5d_oe80_ssvi`** | `65` | `24.23` | `24.20` | `100.00%` | `-$2.62` | **`$89.14`** | `+$15.17` | `$19.60` | `0.0056` | `0.3257` |
| **`fast_observable_wing_smile`** | `0` | `0.021` | `0.00` | — | `+$6.97` | **`$87.45`** | `+$13.49` | `$18.56` | `0.0171` | `0.1972` |
| **`bsm_observed_iv_reference`** | `0` | — | — | `100.00%` | `+$5.71` | **`$99.00`** | `+$25.04` | — | — | — |

*Takeaway:* `fast_observable_wing_smile` runs **`~5,670×` faster** than `full_daily_oe80_ssvi` (`0.021 s` vs. `119.33 s`) with tight delta tracking (`mean|dDelta| = 0.0171`, `max|dDelta| = 0.1972`). Full daily `OE-80` SSVI recalibration outperforms both proxies on this 5-path panel (`$73.96` vs. `$87.45` / `$89.14` vs. BSM `$99.00`), indicating that the `fast_observable_wing_smile` proxy used in the `N = 1,000` study is **conservative** rather than inflating SSVI performance (subject to 5-path sampling noise).

---

## 7. Reconciled Worst Path & Strongest Counterexample Where Better Fit Hurts Hedging

Both paths below are extracted verbatim from R1 `outputs/oe90_experiment/counterexample_and_worst_paths.json` (`R3_HESTON_SV`, `atm_call_63d`, `5 bps`, `V_0 = $419.21`), with real non-zero telescoping residuals (`IMPL D4`, zero fake `0.0`!).

### 7.1 Strongest Counterexample Where Better Cross-Strike Fit Hurts Realized Hedging (`VAL` Path `490`)

*(Note: In R0, `n_quad = 48` artificial quadrature failures made Path `245` the worst counterexample; after R1 adaptive quadrature fixed Path `245`, `VAL` Path `490` emerges as the true strongest counterexample.)*

- **Cross-Strike Pricing Fit Paradox:** On Path `490`, the smile surface fits the cross-strike option wings **`2.63×` tighter** than flat BSM (`wing_price_rmse_smile_usd = $0.0990` vs. `wing_price_rmse_bsm_usd = $0.2603`), yet incurs **`+$113.73`** worse absolute terminal hedging error after transaction costs!
- **Realized Path Trajectory:** Spot rallies monotonically from `S_0 = $100.00` to max/final `S_T = $123.40` (terminal call payoff `$2,339.66`).
- **Exact Reconciled Ledger Comparison (`Path 490`):**

| Metric (`Path 490`) | `BSM_OBSERVED_IV` | `SURFACE_SSVI_TOTAL_DELTA` | Mechanism Explaining the `+$113.73` Degradation |
| :- | --: | --: | :- |
| **Discounted Error `E` ($)** | **`+$7.28`** (`+1.74% V_0`, `+7.28 bps`) | **`-$121.02`** (`-28.87% V_0`, `-121.02 bps`) | `abs_error_degradation_usd = +$113.73` |
| **Terminal Cash / Error ($)** | `$2,347.02` / `+$7.36` | `$2,217.43` / `-$122.23` | `max_step_residual_usd = 0.0` (both); `disc_tele = 0.0` (`BSM`, export `1.599e-14`) / **`3.695e-13`** (`SSVI`) |
| **Initial Hedge ($t=0$, shares)** | `54.90` | `47.39` | Negative-skew MV reduction under-hedges an immediate sustained rally |
| **Pre-Expiry Shares Held ($t_{63}^-$)** | `100.00` | `100.00` | Both reach `100` shares before late deep-ITM wing quotes lose identifiability |
| **Coverage / Unavailable Steps** | `100.00%` (`0`) | **`88.89%` (`7`)** | Exact reason: **`wing_quote_unidentified(leg=atm_c63)`** on steps `[56..62]` (`S = $122.13–$123.28`) |
| **`time_without_model` / `gap_risk`** | `0.0000` / `0.00` | **`0.1111` / `325.69`** | Strict `hold_last` on low-vega deep-ITM wing steps |
| **Max Single-Step PnL Diff ($)** | `-$22.42` (step `6`, `S = $105.28`) | **`-$33.97`** (step `6`, `S = $105.28`) | Early skew under-hedging drives the cumulative shortfall on a monotonic rally |
| **Total Cost ($) / Turnover (sh)** | `$13.40` / `238.17` (`61` trades) | `$13.81` / `244.11` (`57` trades) | Slightly higher spread cost + turnover on top of directional skew drag |

- **Additional Multi-Leg Counterexample (`R3_HESTON_SV | portfolio_3leg`):** Across all `1,000` `VAL` paths, `SURFACE_SSVI_TOTAL_DELTA` loses to `BSM_OBSERVED_IV` (`RMSE $104.33` vs. `$98.41`, `-6.01%`; `CVaR95 $236.51` vs. `$202.44`, ratio `1.1683x > 1.10x`; worst shortfall `$604.13` vs. `$292.40`) because `wing_quote_unidentified(leg=...)` on the OTM `K = 108` leg freezes the net portfolio hedge for `5.39` steps/path (`gap_risk = 141.94`).

### 7.2 Reconciled Worst `SSVI` Shortfall Path (`VAL` Path `692`)

- **Realized Path Trajectory:** Spot drops to `$85.24`, whipsaws back above strike to max `$109.08`, and settles at `S_T = $108.13` (terminal call payoff `$813.26`). Both policies maintain `100.00%` coverage (`0` unavailable steps, `64` trades), proving this tail event is pure late-life gamma/whipsaw risk rather than a surface outage.
- **`SURFACE_SSVI_TOTAL_DELTA`:** Discounted error **`-$558.99`** (`-133.34% V_0`, `-558.99 bps`), terminal error `-$564.61`, final cash `$248.64`, total cost `$29.87`, turnover `590.16` shares, largest single-step hit `-$126.80` at step `61` (`S = $104.83`), reconciled `ok = true`, `max_step_residual_usd = 0.0`, **`discounted_telescoping_residual_usd = 1.251e-12`** (export `max_reconcile_residual_usd = 1.478e-12`).
- **`BSM_OBSERVED_IV`:** Discounted error **`-$562.18`** (`-134.10% V_0`, `-562.18 bps`), terminal error `-$567.83`, final cash `$245.43`, total cost `$30.48`, turnover `602.29` shares, largest single-step hit `-$120.64` at step `61`, reconciled `ok = true`, `max_step_residual_usd = 0.0`, **`discounted_telescoping_residual_usd = 1.137e-12`** (export `max_reconcile_residual_usd = 1.364e-12`).

---

## 8. Offline Explorer Provenance, One-Command Reproduction & Preserved Disclosures

### 8.1 Offline HTML5 Explorer Provenance (Disk-Verified, R1)

| Artifact | Exact Bytes | SHA-256 Digest | Offline Verification |
| :- | --: | :- | :- |
| `outputs/oe90_explorer/oe90_hedging_explorer.html` | **`2,841,761`** | `33a4f03ce343bc284d23ac6723d410c46640e9903d5d5b03ac2652d06e7efb75` | **`0` `http://` / `https://` URLs**; explicit `SYNTHETIC OFFLINE DATA` banner; Okabe–Ito palette |
| `outputs/oe90_explorer/oe90_explorer_data.json` | **`4,692,996`** | `2990cc495a14f9de5d579b89676ef867be29862555786f2d10795c6bbcb88075` | Deterministic canonical JSON (`allow_nan=False`, `sort_keys=True`) |

### 8.2 One-Command Reproduction & Deterministic Path Replay

From repository root on branch `options-pricing/OE-90-dynamic-hedging` (stacked on `OE-80.1` commit `8fc6e71`, with `PYTHONPATH=python`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, using the project venv Python with zero `scipy`/`cvxpy`; note the repo-root Release CLI path `build/Release/bsm_pricer_cli.exe` per `IMPL N4`, and note that for `portfolio_3leg` replay both exported intrinsic settlement and `effective_discounted_error_usd` at exact $\mathbb{Q}$-model 63d mark are emitted per `IMPL N1`):

```powershell
# 1. Full pre-registered R1 research experiment + C++17 BSM parity audit (~44 min)
$env:PYTHONPATH="python"; $env:OMP_NUM_THREADS="2"; $env:OPENBLAS_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
..\repo\.venv\Scripts\python.exe -B -m qtlab_research.oe90_experiment --config research --out outputs/oe90_experiment --pricer-bin build/Release/bsm_pricer_cli.exe

# 2. Rebuild self-contained offline HTML5 explorer
..\repo\.venv\Scripts\python.exe -B -m qtlab_research.oe90_explorer --data-dir outputs/oe90_experiment --out outputs/oe90_explorer

# 3. Deterministic single-path replay & ledger reconciliation (Counterexample Path 490 & Worst Path 692)
..\repo\.venv\Scripts\python.exe -B -m qtlab_research.oe90_experiment replay --manifest outputs/oe90_experiment/manifest.json --path-id 490 --regime R3_HESTON_SV --policy SURFACE_SSVI_TOTAL_DELTA
..\repo\.venv\Scripts\python.exe -B -m qtlab_research.oe90_experiment replay --manifest outputs/oe90_experiment/manifest.json --path-id 692 --regime R3_HESTON_SV --policy SURFACE_SSVI_TOTAL_DELTA

# 4. Run OE-90 unit, proof-case, bug-trap, regression, and explorer test suites (44 tests)
$env:QTLAB_REQUIRE_REAL_PRICER="1"
..\repo\.venv\Scripts\python.exe -B -m pytest python/tests/test_oe90_ledger_and_dynamics.py python/tests/test_oe90_hedging_and_explorer.py -q
```

### 8.3 Preserved Cross-Milestone Disclosures (`OE-10`–`OE-80.1`, Unmodified)

All prior repository methodological locks and disclosures remain intact and unmodified by `OE-90`:
- **`OE-10`:** Untuned `T5` overall false-alarm miss (`27.79% > 10%`; `0/445` near-ATM) and `T8` quote-noise blind spot (`36/2,882 = 1.25%` American).
- **`OE-21`:** Strictly exploratory (`promotion_of_097_authorized = false`, §8 LF UTF-8 seal `feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88`, `status = pending_data`).
- **`OE-30`:** `MSTR` `no_data`, unknown `quote_size` & `last_quote_time`, zero vendor IV/Greeks leakage.
- **`OE-31`:** `dates_previously_inspected = true`, single-expiry scope, `SVI` failure accounting (`222 + 2 = 224` affected on `fcfb5a7` + `RC5` `MSFT` recovery), zero `scipy`.
- **`OE-50` & `OE-51`:** Non-PIT discrete-dividend warning header and explicit **NO American Monte Carlo simulation** boundary (`T10`, **NO American MC**).
- **`OE-70`:** Durable single-expiry `BoundSmileSlice` binding (`oe40.book.v2`).
- **`OE-80` & `OE-80.1` (parent `8fc6e71`):** European continuous-carry scope, `OE-80.1` finite-set delivered repriced-mark cohort audit boundary (certifies the delivered finite cohort of repriced marks at `tol = 1e-7`; does **not** claim continuous $(x, T)$ no-arbitrage between unqueried off-grid strikes), and zero `scipy`/`cvxpy`.
- **No fair-value, live-market, or trading-edge claim is made.**
