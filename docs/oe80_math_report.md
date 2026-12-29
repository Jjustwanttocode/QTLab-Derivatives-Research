# OE-80 Mathematical Research & Benchmark Report: Multi-Expiry Arbitrage-Free Call Surface, Uncertainty Bounds, and Stressed Portfolio Integration

- **Task:** `OE-80-REPORT` + `OE-80-DOC-R1` + `OE-80-1-FIX` (`31db111`) / `OE-80-1-FIX-R1` (parent `OE-80-001`, documenting executed `OE-80-VAL-FIX`, `OE-80-CORE`, `OE-80-BENCH-UI`, `OE-80-CORR-R1` (`acb4656`), and `OE-80.1` stressed repriced-mark cohort audit outputs governed by frozen [docs/oe80_spec.md](oe80_spec.md)). **Workstream:** `options-pricing`
- **Branch & Base:** `options-pricing/OE-80-multi-expiry-surface-and-stress` (local-only; built on `83969e3` + `OE-80` implementation, `OE-80-CORR-R1` `acb4656`, and `OE-80-1-FIX` `31db111` / `OE-80-1-FIX-R1` commits; zero push/PR).
- **Provenance:** `data_provenance = "synthetic_offline_only"`. Every figure below is taken verbatim from `outputs/oe80_benchmark/` (`benchmark_summary.json`, `benchmark_metrics.csv`, `portfolio_stress_summary.json`, `falsification_traps.json`, `empty_infeasible_case.json`) and `outputs/oe80_explorer/oe80_surface_explorer.html`.
- **Engines & Dependencies:** Unchanged C++17 `bsm_pricer_cli` (`QTLAB_REQUIRE_REAL_PRICER=1`), unchanged `oe31_smile.py` (read-only baseline import), pure `numpy` + Python stdlib + `pandas` (**zero `scipy`**, **zero `cvxpy`**).
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-29

---

## 1. Executive Summary & Decision Answer

**Research Question:** *Given bid–ask quotes for European options across multiple expiries on one underlying under deterministic continuous carry, can we mark unquoted $(K^*, T^*)$ contracts coherently without static arbitrage, expose tight model-free uncertainty bounds, and quantify interpolation and stress risk without silent repair?*

**Decision Answer — Yes, with a clear model-vs-smoothness trade-off:**

1. **Certified Model-Free Marking (`CNCS`):** Constrained Normalized Call Surface calibration (`CNCS`, pure-NumPy Mehrotra IPM LP/QP + bilinear $(x, \sqrt{T})$ cell-preserving interpolation) is the **only** method passing the frozen dual qualification gate (zero cell-interior static arbitrage $\le 10^{-10}$ **and** 100% bid–ask band honor $\le 10^{-9}$) on **`5/5` `DEV` and `5/5` `VAL`** benchmark families (`max_total_na_viol <= 6.58e-14`, `0.0` quote miss, `0.17–0.83 s` per family, `4.26 s` / `75.82 MB` peak RAM on `14×35` scaling), while strictly blocking **`10/10` `DEV` and `10/10` `VAL`** deliberate inconsistency cases (`F6`) with verifiable Farkas certificates (`||A^T y|| <= 4.16e-17`) and zero silent repair.
2. **Smooth Parametric Challenger (`SSVI`) vs. Unconstrained Baseline (`OE31_LINEARTOTALVAR`):**
   - Modified power-law **`SSVI`** (Gatheral & Jacquier 2014 Theorems 4.1–4.2) passes **`5/5` `DEV` and `5/5` `VAL`** no-arbitrage certification (`max_total_na_viol = 0.0`) and achieves lower held-out price MAE on smooth families (`$0.0856` `DEV` / `$0.1430` `VAL` vs. `CNCS` `$0.3182` / `$0.6458`), **but fails dual qualification on `F4_MERTON_JUMP_DIFFUSION`** (a jump-diffusion truth outside SSVI's parametric family: `72.22%` quote coverage / `$0.4640` max miss on `DEV`; `87.50%` coverage / `$0.3582` max miss on `VAL`), yielding **`4/5` `DEV` and `4/5` `VAL`** overall (and taking `3.89–22.77 s` per fit).
   - Unconstrained slice stitching **`OE31_LINEARTOTALVAR`** passes **`0/5` `DEV` and `0/5` `VAL`** dual qualification (failing static no-arbitrage on `5/5` `DEV` and `4/5` `VAL` with violations up to `1.593e-2` on `F5` `DEV`, and failing bid–ask honor on `4/5` `DEV` and `4/5` `VAL`), proving that low held-out MAE (`$0.1000` `DEV` / `$0.1786` `VAL`) without cross-expiry arbitrage constraints is operationally unsafe.
3. **Uncertainty Bounds & Stressed Portfolio Discipline (`oe40.book.v3`):** On a wide-spread book, per-query LP intervals (`$3.49` ATM width on `nonunique_wide`) and shared-variable `book_lp_bounds` (`$252.22` width vs. `$503.22` naive independent-leg sum; exact **`[0.0, 0.0]`** on offsetting duplicates vs. `$206.65` naive width) directly quantify quote-band ambiguity. Under 35 spot×vol shocks in `oe40.book.v3`, all 9 invariants **`INV-1..9` pass** in both `sticky_strike` and `sticky_moneyness`: negative vol shocks, `OE-80.1` off-grid repriced-mark cohort violations (`SM` **`20 ok / 15 incomplete`**), and `sticky_strike` down-spot shifted-knot violations (`SS` **`13 ok / 22 incomplete`**) that break stressed static no-arbitrage are flagged **`invalid_stressed_surface`** (`exact_pnl_usd = null`, zero silent repair), while low-vega unidentified-IV legs price as **`price_only`** at base and block non-zero vol shocks (`unusable_vol_shock_unidentified_iv`).

---

## 2. Mathematical Reference Model, Primary-Source Locators, Hand Checks & Counterexamples

Full derivations, schemas, and proofs live in frozen [docs/oe80_spec.md](oe80_spec.md) §§1–3. Key verified mathematical foundations:

- **Forward-Normalized European Call Coordinates:** With $D(T) = e^{-r(T)T} > 0$, $F(T) = S_0 e^{(r(T) - q(T))T} > 0$, ACT/365 year fractions, $x = K / F(T)$, and $c(x, T) = C^E(K, T) / (D(T)F(T))$, European put–call parity preserves bid/ask ordering via $c_{\text{bid}} = P_{\text{bid}}/(DF) + 1 - x$ and $c_{\text{ask}} = P_{\text{ask}}/(DF) + 1 - x$. With left anchor $(x_0, c_{m,0}) = (0, 1)$, static no-arbitrage on the common mesh $\mathcal{X} = \{x_1 < \dots < x_N\}$ (`dx_min = 0.005`) is a linear inequality system $A_{\text{arb}} c \le b_{\text{arb}}$ (bounds, vertical slopes $[-1, 0]$, unequal-spacing convexity $s_{m,j-1} \le s_{m,j}$, and fixed-$x$ calendar ordering $c_{m+1,j} \ge c_{m,j}$), preserved globally on every interior cell and knot of $[0, x_N] \times [T_1, T_M]$ by bilinear interpolation in $(x, \sqrt{T})$ or $(x, T)$ ([docs/oe80_spec.md](oe80_spec.md) §2.5).
- **Verified Primary-Source Citations:**
  1. **Carr & Madan (2005)**, *"A note on sufficient conditions for no arbitrage"*, ***Finance Research Letters*** 2(3):125–130 (DOI `10.1016/j.frl.2005.04.005`; published in *Finance Research Letters*, not *J. Computational Finance*) — sufficiency of vertical, butterfly, and calendar spread constraints for an arbitrage-free discrete martingale measure.
  2. **Davis & Hobson (2007)**, *"The Range of Traded Option Prices"*, ***Mathematical Finance*** 17(1):1–14 — Theorem 3.1 (single-maturity trichotomy), Theorem 4.1 (Sherman–Stein–Blackwell convex order), Theorem 4.2 (multi-maturity consistency & model-independent price bounds).
  3. **Fengler (2009)**, *"Arbitrage-free smoothing of the implied volatility surface"*, ***Quantitative Finance*** 9(4):417–428 (DOI `10.1080/14697680802595585`) — forward-moneyness call smoothing under linear no-arbitrage QP constraints.
  4. **Glaser & Heider (2012)**, *"Arbitrage-free approximation of call price surfaces and input data risk"*, ***Quantitative Finance*** 12(1):61–73 — constrained least-squares QP call surfaces and input-data valuation risk.
  5. **Gatheral & Jacquier (2014)**, *"Arbitrage-free SVI volatility surfaces"*, ***Quantitative Finance*** 14(1):59–71 (`arXiv:1204.0646`) — Definition 4.1 & Eq. (4.1) SSVI surface; Theorem 4.1 (calendar arbitrage iff $\partial_t\theta_t \ge 0$ and $0 \le \partial_\theta(\theta\varphi(\theta)) \le \frac{1}{\rho^2}(1+\sqrt{1-\rho^2})\varphi(\theta)$); Theorem 4.2 (sufficient butterfly bounds: strict $\theta\varphi(\theta)(1+|\rho|) < 4$ and $\theta\varphi(\theta)^2(1+|\rho|) \le 4$); Example 4.2 / Corollary 4.1 modified power-law $\varphi(\theta) = \frac{\eta}{\theta^\gamma(1+\theta)^{1-\gamma}}$ satisfying Theorems 4.1–4.2 globally for $\gamma \in (0, 1/2], \eta(1+|\rho|) \le 2$.
- **Verified Section A.3 Hand Checks & Unsafe Interpolation Counterexamples** (confirmed in `oe80_validator.verify_hand_checks()` & `build_interpolation_counterexamples()`):
  - *Negative butterfly:* $x=(0.9, 1.0, 1.1), c=(0.13, 0.10, 0.04)$ passes bounds/slopes but violates convexity by $-0.30$ ($c_1 - 2c_2 + c_3 = -0.03$).
  - *Calendar infeasibility & exact minimum widening:* $x=1$, $T_1:[0.060, 0.062]$, $T_2:[0.055, 0.057]$ has gap $0.003$; min symmetric widening of $T_2$ only is $0.003$ ($[0.052, 0.060]$, met at $0.060$) vs. joint equal widening $0.0015$ (met at $0.0585$).
  - *Valid uneven grid:* $x=(0.85, 0.95, 1.20), c=(0.18, 0.10, 0.02)$ passes all bounds, slopes, and uneven convexity checks ($+0.1647, +0.48$).
  - *Bidirectional forward-shift raw-$K$ traps:* (i) $q=0.08, r=0.01$, flat $\sigma=0.20$ yields raw $C(K=85, 1.0) - C(85, 0.25) = -1.6881 < 0$ (false raw-$K$ alarm) while fixed-$x$ $c(0.90, T)$ rises $+0.0288$; (ii) $r=0.12, q=0.0$, $\sigma_1=0.25$ ($w_1=0.03125$) vs. $\sigma_2=0.15$ ($w_2=0.0225$) yields raw $C(100, 1.0) - C(100, 0.5) = +2.8644 > 0$ (masking true arbitrage) while fixed-$x$ $c(1.0, T)$ drops $-0.0106 < 0$.
  - *Unsafe interpolators:* (a) natural cubic spline across convex BSM knots yields negative $c''(x) < 0$ inside cells (`min c'' = -0.1999` on $T=0.25, \sigma=0.15$; `-0.6046` on $T=0.05, \sigma=0.10$; `< -0.54` in `oe80_validator`); (b) linear total-variance interpolation $w(k, T)$ across individually butterfly-free slices yields negative butterfly density at midpoint (`min g_mid = -0.0210` at $k=2.1310$ on twisted-skew SVI slices in `docs/oe80_spec.md` §2.8, and `min g_mid = -0.508` on calendar-ordered bimodal/flat slices in `oe80_validator`), while linear call-price interpolation stays arbitrage-free.

---

## 3. `DEV` (`20260801`) vs. `VAL` (`20260901`) 4-Method Benchmark (`F1`–`F5`)

All 40 runs (`2 splits × 5 families × 4 methods`, `100%` common-query overlap: `23/23` holdout queries on `F1`–`F4` and `19/19` on `F5`, `abstention_rate = 0.0` across all methods) come verbatim from `outputs/oe80_benchmark/benchmark_metrics.csv`. Because `F1`–`F5` are feasible, `CNCS_REPAIR` invokes zero relaxation and matches `CNCS` identically on accuracy, coverage, and stability.

### 3.1 Aggregate Summary Across `F1`–`F5` (`DEV` vs. `VAL`)

| Split | Method | Dual Qual. | NA Cell OK | Quote Fit OK | Mean Quote Cov. | Max NA Viol. | Max Quote Miss ($) | Common Overall MAE ($) | Held-Out Strike MAE ($) | Leave-One-Expiry MAE ($) | Mean Wall (s) | Max Peak RAM (MB) | IV Unid / Weak |
| :- | :- | :-: | :-: | :-: | --: | --: | --: | --: | --: | --: | --: | --: | :-: |
| **DEV** | **`CNCS`** | **5/5** | 5/5 | 5/5 | 100.00% | `4.49e-14` | `$0.0000` | `$0.3182` | `$0.3485` | `$0.2451` | `0.339` | `13.50` | `0 / 0` |
| **DEV** | **`CNCS_REPAIR`** | **5/5** | 5/5 | 5/5 | 100.00% | `4.49e-14` | `$0.0000` | `$0.3182` | `$0.3485` | `$0.2451` | `0.314` | `13.50` | `0 / 0` |
| **DEV** | **`SSVI`** | **4/5** | 5/5 | 4/5 | 94.44% | `0.00e+00` | `$0.4640` | `$0.0856` | `$0.0819` | `$0.0903` | `16.875` | `0.20` | `0 / 0` |
| **DEV** | **`OE31_LINEARTOTALVAR`** | **0/5** | 0/5 | 1/5 | 94.72% | `1.59e-02` | `$0.1302` | `$0.1000` | `$0.1070` | `$0.0858` | `0.850` | `24.29` | `0 / 0` |
| **VAL** | **`CNCS`** | **5/5** | 5/5 | 5/5 | 100.00% | `6.58e-14` | `$0.0000` | `$0.6458` | `$0.6977` | `$0.5198` | `0.299` | `13.50` | `0 / 0` |
| **VAL** | **`CNCS_REPAIR`** | **5/5** | 5/5 | 5/5 | 100.00% | `6.58e-14` | `$0.0000` | `$0.6458` | `$0.6977` | `$0.5198` | `0.283` | `13.50` | `0 / 0` |
| **VAL** | **`SSVI`** | **4/5** | 5/5 | 4/5 | 97.50% | `0.00e+00` | `$0.3582` | `$0.1430` | `$0.1395` | `$0.1422` | `16.914` | `0.19` | `0 / 1` |
| **VAL** | **`OE31_LINEARTOTALVAR`** | **0/5** | 1/5 | 1/5 | 93.89% | `1.47e-02` | `$0.2599` | `$0.1786` | `$0.1837` | `$0.1673` | `0.183` | `0.18` | `0 / 0` |

### 3.2 Per-Family Breakdown (`CNCS`, `SSVI`, `OE31_LINEARTOTALVAR`; `CNCS_REPAIR` Identical to `CNCS` on `F1`–`F5`)

| Split | Family | Method | Dual Qual (`NA/QFit`) | Quote Cov. | Max NA Viol. | Strike MAE ($) | LOEO MAE ($) | Overall MAE ($) | CNCS LP Width (norm / $) | Max $\Delta$ Jump | Max $\Gamma$ Jump | Wall (s) | RAM (MB) |
| :- | :- | :- | :-: | --: | --: | --: | --: | --: | :-: | --: | --: | --: | --: |
| DEV | `F1_FLAT_BSM` | `CNCS` | **True** (`T/T`) | 100.0% | `5.55e-15` | `0.2172` | `0.1204` | `0.1878` | `0.00140 / $0.138` | `0.286` | `3.59` | `0.222` | `2.08` |
| DEV | `F1_FLAT_BSM` | `SSVI` | **True** (`T/T`) | 100.0% | `0.00e+00` | `0.0033` | `0.0055` | `0.0040` | — | `0.290` | `3.60` | `20.496` | `0.17` |
| DEV | `F1_FLAT_BSM` | `OE31_LTV` | False (`F/F`) | 97.9% | `1.06e-05` | `0.0140` | `0.0082` | `0.0123` | — | `0.313` | `3.92` | `3.483` | `24.29` |
| DEV | `F2_COHERENT_SKEW_SSVI` | `CNCS` | **True** (`T/T`) | 100.0% | `5.55e-15` | `0.4096` | `0.1965` | `0.3448` | `0.00239 / $0.354` | `0.371` | `5.34` | `0.201` | `2.07` |
| DEV | `F2_COHERENT_SKEW_SSVI` | `SSVI` | **True** (`T/T`) | 100.0% | `0.00e+00` | `0.0124` | `0.0046` | `0.0100` | — | `0.369` | `5.25` | `22.772` | `0.18` |
| DEV | `F2_COHERENT_SKEW_SSVI` | `OE31_LTV` | False (`F/F`) | 86.8% | `2.60e-05` | `0.1374` | `0.0886` | `0.1225` | — | `0.329` | `4.33` | `0.219` | `0.18` |
| DEV | `F3_TERM_STRUCTURE_REGIME` | `CNCS` | **True** (`T/T`) | 100.0% | `9.77e-15` | `0.4298` | `0.2148` | `0.3643` | `0.00245 / $0.280` | `0.350` | `4.19` | `0.250` | `2.07` |
| DEV | `F3_TERM_STRUCTURE_REGIME` | `SSVI` | **True** (`T/T`) | 100.0% | `0.00e+00` | `0.0101` | `0.0400` | `0.0192` | — | `0.345` | `4.37` | `18.663` | `0.17` |
| DEV | `F3_TERM_STRUCTURE_REGIME` | `OE31_LTV` | False (`F/F`) | 93.1% | `3.16e-05` | `0.0757` | `0.0666` | `0.0729` | — | `0.324` | `3.67` | `0.182` | `0.18` |
| DEV | `F4_MERTON_JUMP_DIFFUSION` | `CNCS` | **True** (`T/T`) | 100.0% | `6.22e-15` | `0.3690` | `0.2828` | `0.3428` | `0.00288 / $0.512` | `0.510` | `7.74` | `0.196` | `2.07` |
| DEV | `F4_MERTON_JUMP_DIFFUSION` | `SSVI` | **False** (`T/F`) | **72.2%** | `0.00e+00` | `0.1882` | `0.1157` | `0.1661` | — | `0.468` | `6.64` | `18.551` | `0.20` |
| DEV | `F4_MERTON_JUMP_DIFFUSION` | `OE31_LTV` | False (`F/F`) | 95.8% | `9.68e-04` | `0.0833` | `0.0859` | `0.0841` | — | `0.481` | `6.80` | `0.195` | `0.18` |
| DEV | `F5_SPARSE_IRREG_WIDE` | `CNCS` | **True** (`T/T`) | 100.0% | `4.49e-14` | `0.3167` | `0.4111` | `0.3515` | `0.03244 / $3.048` | `0.627` | `40.58` | `0.826` | `13.50` |
| DEV | `F5_SPARSE_IRREG_WIDE` | `SSVI` | **True** (`T/T`) | 100.0% | `0.00e+00` | `0.1956` | `0.2858` | `0.2289` | — | `0.363` | `8.62` | `3.893` | `0.11` |
| DEV | `F5_SPARSE_IRREG_WIDE` | `OE31_LTV` | False (`F/T`) | 100.0% | `1.59e-02` | `0.2248` | `0.1798` | `0.2082` | — | `0.272` | `4.55` | `0.171` | `0.13` |
| VAL | `F1_FLAT_BSM` | `CNCS` | **True** (`T/T`) | 100.0% | `6.33e-15` | `0.6055` | `0.3382` | `0.5241` | `0.00144 / $0.306` | `0.222` | `3.56` | `0.184` | `2.07` |
| VAL | `F1_FLAT_BSM` | `SSVI` | **True** (`T/T`) | 100.0% | `0.00e+00` | `0.0111` | `0.0121` | `0.0114` | — | `0.223` | `3.47` | `21.541` | `0.17` |
| VAL | `F1_FLAT_BSM` | `OE31_LTV` | False (`T/F`) | 99.3% | `0.00e+00` | `0.0359` | `0.0122` | `0.0287` | — | `0.228` | `3.71` | `0.182` | `0.17` |
| VAL | `F2_COHERENT_SKEW_SSVI` | `CNCS` | **True** (`T/T`) | 100.0% | `1.07e-14` | `0.5403` | `0.2895` | `0.4640` | `0.00260 / $0.717` | `0.352` | `4.56` | `0.205` | `2.07` |
| VAL | `F2_COHERENT_SKEW_SSVI` | `SSVI` | **True** (`T/T`) | 100.0% | `0.00e+00` | `0.0262` | `0.0256` | `0.0260` | — | `0.346` | `4.79` | `22.035` | `0.17` |
| VAL | `F2_COHERENT_SKEW_SSVI` | `OE31_LTV` | False (`F/F`) | 86.1% | `2.23e-04` | `0.2134` | `0.2364` | `0.2204` | — | `0.320` | `4.33` | `0.183` | `0.18` |
| VAL | `F3_TERM_STRUCTURE_REGIME` | `CNCS` | **True** (`T/T`) | 100.0% | `7.44e-15` | `1.2504` | `0.8584` | `1.1311` | `0.00283 / $0.874` | `0.339` | `4.10` | `0.249` | `2.09` |
| VAL | `F3_TERM_STRUCTURE_REGIME` | `SSVI` | **True** (`T/T`) | 100.0% | `0.00e+00` | `0.0164` | `0.0135` | `0.0155` | — | `0.333` | `4.22` | `17.913` | `0.17` |
| VAL | `F3_TERM_STRUCTURE_REGIME` | `OE31_LTV` | False (`F/F`) | 86.1% | `3.19e-05` | `0.2128` | `0.1816` | `0.2033` | — | `0.309` | `3.85` | `0.181` | `0.18` |
| VAL | `F4_MERTON_JUMP_DIFFUSION` | `CNCS` | **True** (`T/T`) | 100.0% | `6.33e-15` | `0.5952` | `0.4410` | `0.5483` | `0.00319 / $0.770` | `0.351` | `4.91` | `0.172` | `2.07` |
| VAL | `F4_MERTON_JUMP_DIFFUSION` | `SSVI` | **False** (`T/F`) | **87.5%** | `0.00e+00` | `0.2883` | `0.1005` | `0.2311` | — | `0.326` | `4.69` | `19.045` | `0.19` |
| VAL | `F4_MERTON_JUMP_DIFFUSION` | `OE31_LTV` | False (`F/F`) | 97.9% | `2.50e-04` | `0.0873` | `0.0418` | `0.0734` | — | `0.347` | `4.65` | `0.173` | `0.17` |
| VAL | `F5_SPARSE_IRREG_WIDE` | `CNCS` | **True** (`T/T`) | 100.0% | `6.58e-14` | `0.4972` | `0.6717` | `0.5615` | `0.03630 / $6.021` | `0.328` | `26.19` | `0.685` | `13.50` |
| VAL | `F5_SPARSE_IRREG_WIDE` | `SSVI` | **True** (`T/T`) | 100.0% | `0.00e+00` | `0.3557` | `0.5594` | `0.4308` | — | `0.296` | `5.80` | `4.039` | `0.11` |
| VAL | `F5_SPARSE_IRREG_WIDE` | `OE31_LTV` | False (`F/T`) | 100.0% | `1.47e-02` | `0.3689` | `0.3643` | `0.3672` | — | `0.265` | `4.70` | `0.198` | `0.13` |

**Interpretation of Risk Instability (`max_gamma_jump`) and Accuracy Trade-off:** Piecewise-linear call interpolation (`CNCS`) is strictly convex across knots, meaning its second derivative concentrates as discrete slope jumps at mesh knots—most visible on sparse wide-spread `F5` (`max_gamma_jump = 40.58` `DEV` / `26.19` `VAL` vs. smooth `SSVI` `8.62` / `5.80`). Conversely, `CNCS` never violates bid–ask bands even on non-SSVI jump-diffusion (`F4`), computes exact LP uncertainty intervals (`$0.14–$0.87` on tight families, `$3.05–$6.02` on wide `F5`), and runs `~50×` faster than `SSVI` (`0.30–0.34 s` vs. `16.9 s`).

---

## 4. `F6_DELIBERATE_INCONSISTENCY`, Tiny Exact Oracle, Non-Unique Wide Spreads & `14×35` Scaling

### 4.1 `F6_DELIBERATE_INCONSISTENCY` (`10/10` Blocked on Both `DEV` and `VAL`)

| Sub-case | Validator (`val_ok` / reason) | `CNCS` Strict (`repair=False`) | Farkas $b^\top y$ (`DEV` / `VAL`) | `CNCS_REPAIR` (`repair=True`) | Adj. Quotes & Total USD Adj. (`DEV` / `VAL`) |
| :- | :- | :- | :-: | :- | :-: |
| `crossed_quotes` | `False` (`crossed_quotes`) | `infeasible` (`crossed_quotes`) | — *(pre-LP)* | `repaired` (`na_cell_ok=True`) | `1` (`$0.6997`) / `1` (`$0.8993`) |
| `parity_conflict` | `False` (`parity_conflict`) | `infeasible` (`parity_conflict`) | — *(pre-LP)* | `repaired` (`na_cell_ok=True`) | `2` (`$3.7938`) / `2` (`$7.5860`) |
| `negative_butterfly` | `True` *(passes quote-level check)* | `infeasible` (`calendar_conflict`*) | **`-0.009227` / `-0.010102`** | `repaired` (`na_cell_ok=True`) | `3` (`$8.2908`) / `3` (`$18.1497`) |
| `calendar_inversion` | `True` *(passes quote-level check)* | `infeasible` (`calendar_conflict` / `joint_farkas_conflict`) | **`-0.003201` / `-0.002135`** | `repaired` (`na_cell_ok=True`) | `9` (`$2.8737`) / `9` (`$3.8793`) |
| `american_exercise` | `False` (`unsupported_exercise`) | `rejected` (`unsupported_exercise`) | — | **`rejected`** *(no repair)* | `0` (`None`) |
| `discrete_cash_dividend` | `False` (`discrete_dividend_rejected`) | `rejected` (`discrete_dividend_rejected`) | — | **`rejected`** *(no repair)* | `0` (`None`) |
| `unknown_split_basis` | `False` (`unknown_split_basis`) | `rejected` (`unknown_split_basis`) | — | **`rejected`** *(no repair)* | `0` (`None`) |
| `mixed_ticker` | `False` (`mixed_ticker`) | `rejected` (`mixed_ticker`) | — | **`rejected`** *(no repair)* | `0` (`None`) |
| `mixed_dates` | `False` (`mixed_date`) | `rejected` (`mixed_date`) | — | **`rejected`** *(no repair)* | `0` (`None`) |
| `thin_expiry` | `False` (`thin_expiry`) | `rejected` (`thin_expiry`) | — | **`rejected`** *(no repair)* | `0` (`None`) |

*\*Transparent witness note (`empty_infeasible_case.json`):* On `negative_butterfly`, the injected short-dated quotes (`2025-05-13`) also exceed the longer-dated `2025-07-12` asks, so Simplex terminates on a valid Farkas ray (`||A^T y|| = 1.39e-17` `DEV`) labeled `calendar_conflict` (on `calendar_inversion`, `||A^T y|| = 4.16e-17` `DEV`). All `6` domain-violation sub-cases remain strictly `"rejected"` even when `repair=True`.

### 4.2 Special Benchmarks (`special_benchmarks` in `benchmark_summary.json`)

- **Tiny Exact Oracle (`2×3`, `6` grid vars, `51` polytope rows, `64` feasible vertices, `sigma = 0.24`):**
  - `min`: `IPM = 0.0436441924642293`, `Simplex = 0.0436441924595029`, `Vertices = 0.0436441924595029`.
  - `max`: `IPM = 0.0514115089224795`, `Simplex = 0.0514115089281574`, `Vertices = 0.0514115089281574`.
  - Max cross-solver discrepancy across all 3 solvers: **`5.68e-12`** (`all_agree_1e8 = true`).
- **Non-Unique Wide-Spread Case (`sigma_lo = 0.18`, `sigma_hi = 0.28`, `T = 0.49315`):**
  - Both truth surfaces are strictly feasible inside the bid–ask polytope (`both_truths_strictly_feasible = true`).
  - ATM LP interval: `[c_lo, c_hi] = [0.046796, 0.081916]`, point mark `c_hat = 0.064356` (`point_inside_bounds = true`), width **`0.035120` norm (`$3.4862` USD)**—demonstrating materially different equally defensible marks inside wide quotes.
- **Scaling Benchmark (`14` expiries × `35` strikes, `504` grid vars, `490` quotes, `2,946` NA constraints):**
  - `status = "ok"`, `na_knot_ok = true`, `quote_fit_ok = true`, `qualifies_bid_ask = true`.
  - Wall time **`4.256 s`**, peak RAM **`75.82 MB`** (`< 500 MB` budget), Stage 1 **`19` iters**, Stage 2 **`14` iters** (`primal_res = 2.22e-16`, `dual_res = 6.86e-11`, `comp_gap = 3.00e-14`, `cond_est = 4.63e7`).

---

## 5. Signed 2-Underlying `oe40.book.v3` Portfolio Stress Summary

From `outputs/oe80_benchmark/portfolio_stress_summary.json` (`12` positions across `SYN_A` surface/smile/calendar/butterfly/vertical/offsetting legs and `SYN_B` flat control; compiled `bsm_pricer_cli` vs. analytic BSM **`max_abs_diff = 2.13e-14 USD`**):

- **Base Exposures (identical across `sticky_strike` & `sticky_moneyness`):**
  - `SYN_A`: Value `$2,321.64`, Delta USD `$8,910.71`, Gamma 1% P&L `$7.05`, Vega `$82.46 / vol pt`.
  - `SYN_B`: Value `-$16,333.43`, Delta USD `$1,551.52`, Gamma 1% P&L `$6.55`, Vega `$64.57 / vol pt`.
  - `ALL` (cross-underlying USD): Value `-$14,011.79`, Delta USD `$10,462.23`, Gamma 1% P&L `$13.60`, Vega `$147.03 / vol pt`.
- **Shared-Variable vs. Naive LP Uncertainty Bounds (`SYN_A` 9 surface legs):**
  - **All 9 surface legs:** point value `$1,398.90`; shared-variable LP interval **`[$1,272.81, $1,525.03]`** (width **`$252.22`**) vs. naive independent-leg sum `[$1,147.30, $1,650.53]` (width **`$503.22`**, `1.995×` wider). *Conditioning disclosure:* `cond_est = 1.55e20` at the barrier endpoint is reported transparently in JSON per `docs/oe80_spec.md` §3.3.
  - **Offsetting duplicate pair (`A_OFF_LONG` +500 / `A_OFF_SHORT` -500):** shared-variable LP interval collapses to **exact `[0.0, 0.0]`** (`exact_cancellation = true`) vs. naive independent sum `[-$103.33, +$103.33]` (width `$206.65`).
- **35 Joint Spot × Vol Shocks & Mandatory Invariants (`INV-1..9`, updated in `OE-80.1`):**
  - **`INV-1` through `INV-9`: ALL `true` (`all_invariants_passed = true`)** in both `sticky_moneyness` and `sticky_strike` (including `INV-8` independent output-price cohort verification via `oe80_validator.audit_repriced_scenario_outputs`).
  - **Before/After `OE-80.1` Coverage on the Unchanged 12-Position Benchmark:**
    - `sticky_moneyness`: **`21 ok / 14 incomplete` (`126` unusable) $\rightarrow$ `20 ok / 15 incomplete` (`129` unusable)** — the `14` negative vol shocks (`vol_shock_pts in {-5, -1}`) fail knot-grid static no-arbitrage across all `9` surface legs (`126`), plus `(+5%, +5 pt)` fails the post-pricing repriced-mark cohort audit strictly on the `3` legs sharing expiry `T = 0.123288` (`A_CAL_SHORT`, `A_VERT_PUT_LONG`, `A_VERT_PUT_SHORT`: unequal-spacing mixed put/call butterfly `x = [0.857141, 0.914263, 0.952407]`, `c_mid = 0.104793`, `c_chord = 0.104777`, `viol = 1.561e-05 > 1e-7`), while `A_BFLY_*`, `A_CAL_LONG`, `A_OFF_*`, `A_OE70_SMILE_CALL`, and `SYN_B` remain unaffected (`ok`).
    - `sticky_strike`: **`21 ok / 14 incomplete` (`126` unusable) $\rightarrow$ `13 ok / 22 incomplete` (`198` unusable)** — in addition to the `14` negative vol shocks, `8` down-spot scenarios (`(-10%, 0/+1/+5)`, `(-5%, 0/+1/+5)`, `(-1%, 0/+1)`) fail the convention- and spot-aware knot-grid audit on shifted strikes `x_sh = x_grid / s_ratio` (`s_ratio < 1.0`) due to positive flat-shelf call slope (e.g. `(-10%, 0 pt)`: `s_ratio = 0.9`, `slope = 8.611e-05`, first violation `slope(m=0, j=6, v=5.099e-05)`).

| Benchmark Mode | Prior (`67d819a`) `ok / incomplete` (Unusable) | Updated (`OE-80.1`) `ok / incomplete` (Unusable) | Newly Caught Scenarios & Mechanism |
| :- | :-: | :-: | :- |
| `sticky_moneyness` | `21 / 14` (`126`) | **`20 / 15` (`129`)** | `(+5%, +5 pt)` localized `3`-leg mixed put/call butterfly at `T = 0.123288` (`viol = 1.561e-05`) |
| `sticky_strike` | `21 / 14` (`126`) | **`13 / 22` (`198`)** | `8` down-spot `s_ratio < 1` shocks (`(-10%, 0/+1/+5)`, `(-5%, 0/+1/+5)`, `(-1%, 0/+1)`) failing shifted-knot slope audit (`slope` up to `8.611e-05`) |

| Extreme Joint Shock | `sticky_moneyness` Exact P&L ($) | `sticky_moneyness` Taylor 2nd ($) | `sticky_strike` Exact P&L ($) | `sticky_strike` Taylor 2nd ($) | Status (`SM` / `SS`) |
| :- | --: | --: | --: | --: | :- |
| `(-10%, -5 pt)` | `null` | `-$815.45` | `null` | `-$803.76` | `incomplete` / `incomplete` (`invalid_stressed_surface`) |
| `(-10%, 0 pt)` | `+$461.10` | `+$189.15` | `null` | `-$271.21` | `ok` / `incomplete` (`invalid_stressed_surface`) |
| `(-10%, +5 pt)` | `+$864.99` | `+$924.31` | `null` | `+$261.34` | `ok` / `incomplete` (`invalid_stressed_surface`) |
| `(0%, 0 pt)` | `$0.00` | `$0.00` | `$0.00` | `$0.00` | `ok` / `ok` (`INV-3` exact) |
| `(+5%, +5 pt)` | `null` | `+$1,766.24` | `+$1,559.66` | `+$1,598.16` | `incomplete` (`repriced_butterfly`) / `ok` |
| `(+10%, -5 pt)` | `null` | `+$2,619.06` | `null` | `+$2,594.30` | `incomplete` / `incomplete` (`invalid_stressed_surface`) |
| `(+10%, 0 pt)` | `+$2,356.34` | `+$2,461.52` | `+$2,258.47` | `+$2,405.76` | `ok` / `ok` |
| `(+10%, +5 pt)` | `+$2,955.06` | `+$3,196.68` | `+$2,863.99` | `+$3,140.93` | `ok` / `ok` |

### 5.1 `OE-80.1` Stressed Repriced-Mark Audit Root Cause, Witness Table & Finite-Set Disclosure

- **Root Cause:** Between consecutive `CNCS` knots (e.g. `x_grid` knots `1.04` and `1.15` on `SYN_A` at `T = 75/365`, `F0 = 150.927513`), piecewise-linear call interpolation is arbitrage-free at base (`c(x)` affine -> butterfly `0`), but its implied volatility `sigma_0(x)` is **locally concave** (`iv0 = [0.219788, 0.213137, 0.203916]` at `K = 171, 172, 173`). Applying a parallel vol shift (`+dv`) or a `sticky_strike` spot shift (`x_sh = K / F_sh`) via BSM repricing maps concave off-grid IV into a strictly **concave** repriced call segment (`butterfly < 0`) even when the stressed knot grid `(x_grid, c_sh)` passes. Separately, under `sticky_strike`, down-spot moves (`s_ratio = S_sh / S_0 < 1`) expand normalized strikes `x_sh = x_grid / s_ratio` while holding knot IVs fixed, causing positive flat-shelf call slopes (`c_{j+1} > c_j`) when `s_ratio` was omitted from `_audit_stressed_surface` and its cache key.
- **Exact `171 / 172 / 173` Call Butterfly Witness (`SYN_A`, `T = 75/365 = 0.205479`, `F0 = 150.927513`, `D = 0.99181451`, `multiplier = 100`):**

| Scenario (`Convention`) | Shocked `x = K / F_sh` (`171, 172, 173`) | Shocked IVs (`171, 172, 173`) | Repriced Calls (`$`) | Butterfly (`$`) | Norm. Slopes `dc/dx [s_L, s_R]` | Chord Residual `c_mid - c_chord` | Audit Outcome |
| :- | :- | :- | :- | --: | :- | --: | :- |
| `Base (0%, 0 pt)` | `[1.132994, 1.139620, 1.146246]` | `[0.219788, 0.213137, 0.203916]` | `[0.796880, 0.627171, 0.457462]` | `-$2.79e-9` | `[-0.171109, -0.171109]` | `+9.331e-14` | **`ok`** (base noise `<< 1e-7`) |
| `SS/SM (0%, +1 pt)` | `[1.132994, 1.139620, 1.146246]` | `[0.229788, 0.223137, 0.213916]` | `[0.932677, 0.747648, 0.559905]` | `-$0.271450` | `[-0.186556, -0.189293]` | **`+9.067e-06`** | **`invalid_stressed_surface`** |
| `SS/SM (0%, +5 pt)` | `[1.132994, 1.139620, 1.146246]` | `[0.269788, 0.263137, 0.253916]` | `[1.557693, 1.317577, 1.064088]` | `-$1.337383` | `[-0.242097, -0.255582]` | **`+4.467e-05`** | **`invalid_stressed_surface`** |
| `SS (+10%, 0 pt)` | `[1.029995, 1.036018, 1.042041]` | `[0.219788, 0.213137, 0.203916]` | `[4.460374, 3.921032, 3.340772]` | `-$4.091718` | `[-0.543794, -0.585049]` | **`+1.242e-04`** | **`invalid_stressed_surface`** |
| `SS (+10%, +5 pt)` | `[1.029995, 1.036018, 1.042041]` | `[0.269788, 0.263137, 0.253916]` | `[5.915967, 5.354279, 4.742355]` | `-$5.023563` | `[-0.566324, -0.616975]` | **`+1.525e-04`** | **`invalid_stressed_surface`** |
| `SM (+10%, 0 pt)` | `[1.029995, 1.036018, 1.042041]` | `[0.215113, 0.209795, 0.207489]` | `[4.325455, 3.826522, 3.439172]` | `+$11.158227` | `[-0.503051, -0.390547]` | `-3.388e-04` | **`ok`** (positive control) |

- **Audited Finite-Set Domain & Query-Dependence Disclosure:** `_audit_stressed_surface` audits the shifted knot grid `(x_grid / s_ratio, T_grid, c_sh)`, and `_audit_repriced_surface_cohorts` (independently cross-checked by `INV-8` via `oe80_validator.audit_repriced_scenario_outputs`) audits the **exact finite set of delivered repriced portfolio marks** in each shocked `(surface_id, underlying, stickiness, spot_shocked, rate, dividend)` cohort (bounds, duplicate/put–call parity, left-anchor vertical slopes, unequal-spacing butterfly chord convexity, fixed-`x` and convex-chord calendar dominance; `tol = 1e-7`, strictly independent of position IDs, row ordering, or quantities). This certifies the delivered finite cohort of repriced marks and **does NOT claim continuous $(x, T)$ no-arbitrage certification** of stressed surfaces between unqueried off-grid strikes.

- **Edge-Case Contracts Verified (`edge_cases`):** `price_only` low-vega leg prices at base (`$0.000515`, `flags = "price_only;undefined_greek"`, `status = "price_only"`) and blocks non-zero vol shocks (`unusable_vol_shock_unidentified_iv`); spot shock outside surface strike mesh emits `outside_surface_support` with `value_usd = null` (distinct from `0.0`); `low_vol_zero_vol_count = 7` boundary cells handled without error.

---

## 6. Falsification Traps, Offline Explorer, Strongest Abstain Case, Future Recommendation & Preserved Disclosures

- **5 Explicit Mutation / Falsification Traps (`falsification_traps.json` — `all_caught = true`, `5/5`):**
  1. `broken_interpolator`: knot audit passes (`knot_audit_ok = true`) while `audit_interpolated_cells` catches interior violation (`dense_audit_ok = false`, `max_butterfly_viol = 0.009282`, `max_total_viol = 0.081364`).
  2. `switched_ticker`: raises `InvalidBookError` (`positions[0] underlying 'SYN_B' does not match surface 'SYN_A_CNCS_DEV' ticker 'SYN_A'`).
  3. `stale_digest`: raises `SurfaceBindingMismatchError` (tampered all-zeros digest rejected against computed SHA-256 `c65d4a16...d1565374`).
  4. `wrong_forward`: rejected (`surface_status = "rejected"`, `validator_reason = "invalid_domain"`).
  5. `dropped_warning`: caught by `INV-6` (`inv6_passed = false`, `n_status_mismatches = 1`).
- **Offline Explorer Provenance:** `outputs/oe80_explorer/oe80_surface_explorer.html` (`2,326,585` bytes, SHA-256 `c21bb50117334c59e380fcfd19ce9a4049a292cd1c4296bfae761f3b37e775c8`) and `outputs/oe80_explorer/oe80_explorer_data.json` (`3,845,011` bytes, SHA-256 `8ae7c19b82bc04af40ce0e17fb51469de7e7a66601c48a7c9fe2043702cc594d`) are bitwise deterministic with **`0` `http://` / `https://` remote URLs** and explicit `SYNTHETIC OFFLINE DATA` banners and infeasible/empty views.
- **Strongest Abstain Case:** Any query outside $[x_1, x_N] \times [T_1, T_M]$ (`outside_strike_mesh` / `outside_maturity_range`), any non-zero vol shock on an unidentified-IV `price_only` wing leg (`unusable_vol_shock_unidentified_iv`), any stressed surface violating static no-arbitrage (`invalid_stressed_surface`), and any American-exercise, discrete-cash-dividend, or unverified-split quote bundle (`F6`) MUST abstain/reject rather than extrapolate or silently repair.
- **Recommendation for Any Future Delta-Hedging Study (Scoped, Not Started):** Because `CNCS` piecewise-linear call interpolation exhibits discrete knot gamma jumps (`max_gamma_jump = 26.2–40.6` on sparse `F5`), a future delta-hedging study should **not** differentiate raw piecewise-linear `CNCS` knots directly for hedge ratios; instead, it should evaluate dual-qualified smooth surfaces (`SSVI` where bid–ask qualified, or $C^2$ shape-constrained splines inside the `CNCS` LP polytope $\mathcal{P}_{\text{feas}}$) alongside `CNCS` LP price-uncertainty bands and transaction-cost spreads on out-of-sample European/index chains.
- **Preserved Prior Disclosures (Unchanged):**
  - `OE-10`: untuned `T5` overall false-alarm miss (`27.79% > 10%`; `0/445` near-ATM) and `T8` quote-noise blind spot (`36/2,882 = 1.25%` American).
  - `OE-21`: strictly exploratory (`promotion_of_097_authorized = false`, §8 LF UTF-8 seal `feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88`, `status = pending_data`).
  - `OE-30`: `MSTR` `no_data`, unknown `quote_size` & `last_quote_time`, zero vendor IV/Greeks leakage.
  - `OE-31`: `dates_previously_inspected = true`, single-expiry scope, `SVI` failure accounting (`222 + 2 = 224` affected on `fcfb5a7` + `RC5` `MSFT` recovery), zero `scipy`.
  - `OE-50` & `OE-51`: non-PIT discrete-dividend warning header and explicit **NO American Monte Carlo simulation** boundary (`T10`).
  - No fair-value or trading-edge claim is made.
