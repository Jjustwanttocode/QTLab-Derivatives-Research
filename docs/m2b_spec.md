# M2B Statistical & Implementation Specification (Frozen Pre-Analysis)

- **Task ID:** `M2B-SPEC` (parent: `M2B-001`)
- **Workstream:** `trading-research` (reuses `options-pricing` C++17 `bsm_pricer_cli.exe` unchanged)
- **Branch / Base Commit:** `trading-research/M2B-ewma-volatility-study` @ `7c39619a8150aedd6a49aa2178b20400ef199f51`
- **Status:** **Frozen prior to computing or inspecting any empirical M2B EWMA volatility forecast or option-pricing output**
- **Track 2 Benchmark Label:** `European BSM benchmark for American-style equity/ETF options`
- **Incremental Cash Data Budget:** `$0` (strictly reuses cached M1A/M1B/M1C/M1D inputs and existing `bsm_pricer_cli.exe`)

> [!IMPORTANT]
> **Framing & Non-Claim Guardrail.** Every Track 2 price, error, and hypothesis test compares a **European Black–Scholes–Merton (BSM) benchmark** fed with **causal historical close-to-close volatility** against **American-style EOD option bid/ask quotes of unknown quote-update timestamp** (and absent quote sizes in DoltHub). Differences reflect variance risk premia (VRP), scheduled earnings implied-volatility cycles, volatility regime transitions, discrete dividend timing, and European-vs.-American exercise structure. M2B makes **no** fair-value, implied-volatility, VRP, arbitrage, or tradable-mispricing claim.

> [!WARNING]
> **Pre-Analysis Discrepancies Resolved Against Existing Code & Strict Non-Leakage (Flagged for Lead Confirmation):**
> 1. **Track 2 DTE window (`[21, 45]`, NOT `[14, 45]`):** The M2B brief referenced `14–45 DTE`, whereas `m1b_quotes_study.py` (`DTE_MIN, DTE_MAX, DTE_TARGET = 21, 45, 30`), `docs/m1d_spec.md` §2.2, and the cached DoltHub archives (`data/raw/m1c/`, `data/raw/m1d/`) all use **`[21, 45]` calendar DTE**. M2B freezes **`[21, 45]` DTE** so cached option chains remain complete and all `0.0` regression guards against M1B, M1C, and M1D hold exactly.
> 2. **Strict zero-`2024–2025` boundary for $\hat{\lambda}_{\text{pre}}$ (`2022-01..2023-11`, 23 month-ends):** The M2B brief specified both "`2022-01..2023-12` Track-1 eligible month-ends" and "strictly zero `2024–2025` data enters $\hat{\lambda}_{\text{pre}}$." By the NYSE calendar, the `2023-12-29` month-end's 20-session forward target $\sigma_{\text{real},20}$ uses returns through **`2024-01-30`** (20 January 2024 sessions), which violates strict zero-`2024` non-leakage. M2B enforces the stricter invariant `target_end_date = dates[k + 20] <= 2023-12-31`, yielding the **`23` month-ends `2022-01..2023-11`** (`2023-11-30`'s 20th forward return ends on `2023-12-29`). Mutating any close dated `>= 2024-01-01` leaves $\hat{\lambda}_{\text{pre}}$ bit-identical.

---

## 1. Research Question, Motivation & Scope

### 1.1 Question
Holding all other inputs identical, does **causal Exponentially Weighted Moving Average (EWMA) historical volatility** outperform the **`60d`** (and **`20d`**) equal-weight rolling historical volatility baselines?

- **In realized-volatility forecasting (Track 1, `2022–2025`):** Does exponential decay achieve lower MAE against subsequent 20-session realized volatility $\sigma_{\text{real},20}$ than `60d` and `20d` sample standard deviations on `SPY` and across the 15 single-name M1D equities?
- **In EOD option-quote benchmarking (Track 2, `2024-03..2025-12`):** Holding spot, strike, expiry, rate, dividend yield, and the C++17 `bsm_pricer_cli.exe` engine strictly fixed, does replacing `60d` (or `20d`) with RiskMetrics causal EWMA ($\lambda = 0.94$) produce European BSM prices closer to observed American-style EOD midpoints across `combined_15` — and specifically during **post-spike volatility cooldowns**?

### 1.2 Motivation (Why M2B Follows M1A–M1D)
Verified canonical findings from M1A–M1D motivate testing decay *shape* directly rather than choosing between two flat boxcar windows:
- **M1A (`SPY` Track 1, `MEM-PROP-M1-RESULT`):** `20d` had lower raw monthly MAE (`4.7161` vs. `5.6274` vol pts, `-0.9113`, naive `t = -1.139`, `N = 48`), but flipped in `2024` and was heavily influenced by the Mar–Jun 2025 spike; difference was statistically noisy.
- **M1B/M1C/M1D (Track 2, `MEM-PROP-M1B-RESULT-V2`, `MEM-PROP-M1C-RESULT-R1`, `MEM-PROP-M1D-RESULT`):** The `60d` baseline outperformed `20d` overall across `original_9` (`+15.21` bps, 95% CI `[+4.54, +25.24]`, `p = 0.0061`) and pooled `combined_15` extreme-volatility weeks (`+16.38` bps in `>=60%`), yet **post-spike cooldown episodes** exposed a structural limitation of the flat `60d` boxcar: extreme returns remain at full weight `1/60` until suddenly dropping off at lag 60 (the **ghost-spike lag** / cliff-edge echo; e.g., `AMD`'s 3 Nov–Dec 2025 cooldown weeks and `SPY`'s Apr–Jun 2025 whipsaw). Meanwhile, the flat `20d` boxcar is noisy in calm regimes.
- **Hypothesis under test:** Exponential weighting down-weights aging shocks smoothly instead of holding them at constant weight until day 60, potentially reducing ghost-spike lag during cooldowns while preserving stability in calm regimes.

### 1.3 Scope Boundaries & Reused Assets
- **Zero new market data fetched:** Strictly reuses cached M1A (`SPY`), M1B (`SPY` options, Treasury, dividends), M1C (`original_9`), and M1D (`additional_6`) artifacts under `data/raw/`.
- **No C++ pricer changes:** Reuses compiled `bsm_pricer_cli.exe` via `qtlab_research.pricer_bridge.PricerBridge` with exact M1 JSON schema (`vega_unit = "per_0.01_vol"`).
- **Same-sample disclosure:** The `2022–2025` `SPY` bars and `2024–2025` `combined_15` option quotes were previously inspected in M1A–M1D for `20d` vs. `60d` (never for EWMA). Primary parameter $\lambda = 0.94$ is fixed a priori from RiskMetrics (1996) with zero tuning; $\hat{\lambda}_{\text{pre}}$ uses strictly pre-2024 data; the `cooldown` vs. `rising_or_flat` partition (`S1`) is defined causally before running EWMA, while disclosing that prior M1B/M1D observations motivated investigating cooldowns.
- **Out of scope:** GARCH / EGARCH / HAR / stochastic volatility, OHLC range estimators (Parkinson/Garman–Klass), implied volatility inversion, American exercise trees (CRR), discrete dividend pricing, live execution, or trading rules.

---

## 2. Exact Causal EWMA Volatility Estimator

### 2.1 Inputs, Alignment & Evaluation Index
Let a ticker's validated `adjustment=all` daily bars have strictly ascending, unique NYSE session dates $t_0 < t_1 < \dots < t_{M-1}$ and finite adjusted closes $C_u > 0$.

- **Aligned daily log returns** (exact `volatility_study.log_returns` convention):
  $$r_0 = \text{NaN}, \qquad r_u = \ln\!\left(\frac{C_u}{C_{u-1}}\right) \quad (u = 1, \dots, M-1).$$
- **Evaluation index $m$ (last usable return index):**
  - **Track 1 (month-end realized-vol benchmark):** $m = k$, where $t_k$ is the last session of the forecast month (forecast formed strictly **after market close** on $t_k$).
  - **Track 2 (weekly option-quote benchmark):** $m = j = \text{bisect\_left}(\text{dates}, d) - 1$, strictly before pricing session $d$, requiring $j \ge 0$ and `dates[j] == idx.previous_expected(d)` via `m1c_stocks_study.SessionIndex`.
- **Contiguous NYSE span & gap-safe causal restart:**
  Let $a \in \{0, \dots, m\}$ be the **earliest** index such that `dates[a..m]` are $m - a + 1$ consecutive expected NYSE sessions (`idx.contiguous(dates, m, m - a)` is `True`; equivalently, walking backward from $m$ while both dates lie in `idx.pos` and `idx.pos[dates[u]] - idx.pos[dates[u-1]] == 1`).
  - This yields exactly $N = m - a$ contiguous single-session log returns: $r_{a+1}, r_{a+2}, \dots, r_m$.
  - **Gap handling:** If any expected NYSE session is missing earlier in the series (between $t_{a-1}$ and $t_a$), the recursion **restarts causally at $a$** with $S_a = W_a = 0$. The multi-day return $r_a = \ln(C_a / C_{a-1})$ is **never** included.
  - **Minimum contiguous history (100% paired eligibility):**
    - **Track 1:** Require $N \ge 60$ (i.e., 61 contiguous sessions ending at $t_k$), matching `volatility_study.compute_study(..., enforce_calendar=True)` so `EWMA`, `60d`, and `20d` evaluate the exact same rows. *(On the cached series with zero gaps from `2021-09-01`, the first forecast date `2022-01-31` has $N = 104$.)*
    - **Track 2:** Require $N \ge 120$ (i.e., 121 contiguous sessions ending at $t_j$), matching `m1c_stocks_study.vol_bundle` (`REGIME_WINDOW = 120`) so `EWMA`, `60d`, `20d`, `vol_120d`, and `vol_20d_lag20` evaluate the exact same rows. *(On the cached series from `2021-09-01`, the first scheduled date `2024-03-06` has prior session `2024-03-05` with $N = 629$.)*

### 2.2 Primary Estimator: Normalized Zero-Mean RiskMetrics EWMA
For decay factor $\lambda \in (0, 1)$ and contiguous single-session return count $N = m - a \ge 1$, define normalized exponential weights:
$$w_s(\lambda, N) = \frac{1 - \lambda}{1 - \lambda^N}\,\lambda^s, \qquad s = 0, 1, \dots, N - 1.$$

The finite-sample normalized zero-mean EWMA variance and annualized volatility (decimal form, `252` trading-day convention matching `volatility_study.annualised_vol`) are:
$$v_m(\lambda) = \sum_{s=0}^{N-1} w_s(\lambda, N)\,r_{m-s}^2 = \frac{1 - \lambda}{1 - \lambda^N}\sum_{s=0}^{N-1}\lambda^s r_{m-s}^2, \qquad \hat{\sigma}_{\text{EWMA}(\lambda)}(t_m) = \sqrt{252 \cdot v_m(\lambda)}.$$

**Exact $O(1)$-per-step causal recursion:** Initialize $S_a = 0$, $W_a = 0$; for $u = a + 1, \dots, m$:
$$S_u = \lambda S_{u-1} + (1 - \lambda) r_u^2, \qquad W_u = \lambda W_{u-1} + (1 - \lambda), \qquad v_u(\lambda) = \frac{S_u}{W_u}.$$

**Verified analytical properties:**
1. **Strict positivity & unit weight sum:** For every $\lambda \in (0, 1)$ and every finite $N \ge 1$, $w_s > 0$ for all $s \in \{0, \dots, N-1\}$ and $\sum_{s=0}^{N-1} w_s = \frac{1-\lambda}{1-\lambda^N}\cdot\frac{1-\lambda^N}{1-\lambda} = 1$ identically.
2. **Exact recursion identity:** By induction, $S_m = (1 - \lambda)\sum_{s=0}^{N-1}\lambda^s r_{m-s}^2$ and $W_m = (1-\lambda)\sum_{s=0}^{N-1}\lambda^s = 1 - \lambda^N$, so $S_m / W_m = v_m(\lambda)$ exactly.
3. **No arbitrary variance seed:** Unlike unnormalized $v_u = \lambda v_{u-1} + (1-\lambda)r_u^2$ seeded with $v_a = r_{a+1}^2$ or sample variance, normalization eliminates seed-choice sensitivity while converging smoothly to the infinite-horizon RiskMetrics weights as $\lambda^N \to 0$.
4. **Numerical precision:** For $\lambda \in [0.88, 0.98]$ and $N \le 1{,}200$, $1 - \lambda^N \ge 1 - 0.98^{60} \approx 0.7024$ (no cancellation in denominator) and $0.88^{1200} \approx 2.4 \times 10^{-67}$ (still normal IEEE-754 float64; for extremely large $N$, $\lambda^N \to 0$ cleanly yields `1 - 0 = 1`). When evaluating weights explicitly, prefer `-math.expm1(N * math.log(lam))` for $1 - \lambda^N$ and `math.fsum` for compensated summation. Note $v_m(\lambda) \ge 0$ strictly (exact `0.0` on a flat constant-close span). Implementation tests must assert $|v_{\text{recursion}} - v_{\text{explicit}}| \le 10^{-15} \cdot \max(1, v_{\text{explicit}})$.

### 2.3 Effective Horizon, Half-Life & Pre-Registered Decay Parameters
Key horizon metrics for geometric weights $w_s \propto \lambda^s$ vs. equal-weight boxcar window $W$:
- **Half-life:** $s_{1/2} = \frac{\ln(0.5)}{\ln(\lambda)}$ (continuous lag where weight halves).
- **Center-of-mass lag (mean lag):**
  $$\text{CoM}_\infty(\lambda) = \frac{\lambda}{1 - \lambda}, \qquad \text{CoM}_N(\lambda) = \frac{\lambda}{1 - \lambda} - \frac{N \lambda^N}{1 - \lambda^N}, \qquad \text{CoM}_{\text{boxcar}}(W) = \frac{W - 1}{2}.$$
- **Kish effective sample size ($1 / \sum w_s^2$):**
  $$N_{\text{eff},\infty}(\lambda) = \frac{1 + \lambda}{1 - \lambda}, \qquad N_{\text{eff},N}(\lambda) = \frac{1 + \lambda}{1 - \lambda}\cdot\frac{1 - \lambda^N}{1 + \lambda^N}, \qquad N_{\text{eff},\text{boxcar}}(W) = W.$$

| Estimator / $\lambda$ | Role | Half-Life (sess.) | $\text{CoM}_\infty$ (sess.) | $N_{\text{eff},\infty}$ | 90% Mass Lag (sess.) | $\lambda^{60}$ | $\text{CoM}_{60}$ | $\lambda^{104}$ | $\lambda^{120}$ | $\text{CoM}_{120}$ |
| :--- | :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **`EWMA(0.88)`** | Tune grid only | `5.42` | `7.33` | `15.67` | `19` | `0.00047` | `7.31` | `0.00000` | `0.00000` | `7.33` |
| **`EWMA(0.90)`** | Sensitivity grid (matches `20d`) | **`6.58`** | **`9.00`** | **`19.00`** | `22` | `0.00180` | `8.89` | `0.00002` | `0.00000` | `9.00` |
| **`EWMA(0.92)`** | Tune grid only | `8.31` | `11.50` | `24.00` | `28` | `0.00672` | `11.09` | `0.00017` | `0.00005` | `11.49` |
| **`EWMA(0.94)`** | **Primary (RiskMetrics)** | **`11.20`** | **`15.67`** | **`32.33`** | `38` | `0.02442` | `14.17` | `0.00160` | `0.00060` | `15.60` |
| **`EWMA(0.96)`** | Tune grid only | `16.98` | `24.00` | `49.00` | `57` | `0.08635` | `18.33` | `0.01433` | `0.00746` | `23.10` |
| **`EWMA(0.97)`** | Sensitivity grid (matches `60d`) | **`22.76`** | **`32.33`** | **`65.67`** | `76` | `0.16081` | `20.84` | `0.04210` | `0.02586` | `29.15` |
| **`EWMA(0.98)`** | Tune grid only | `34.31` | `49.00` | `99.00` | `114` | `0.29755` | `23.58` | `0.12232` | `0.08854` | `37.34` |
| Boxcar `20d` | Baseline (`ddof=1`) | — | `9.50` | `20.00` | `18` | — | — | — | — | — |
| Boxcar `60d` | Primary baseline (`ddof=1`) | — | `29.50` | `60.00` | `54` | — | — | — | — | — |
| Boxcar `120d` | Regime yardstick (`ddof=1`) | — | `59.50` | `120.00` | `108` | — | — | — | — | — |

*(Verified analytically with zero market data. Exact values: $\lambda = 0.90 \Rightarrow s_{1/2} = 6.578813$, $\text{CoM}_\infty = 9.000000$; $\lambda = 0.94 \Rightarrow s_{1/2} = 11.202306$, $\text{CoM}_\infty = 15.666667$; $\lambda = 0.97 \Rightarrow s_{1/2} = 22.756573$, $\text{CoM}_\infty = 32.333333$. Note that `90% mass lag` for $\lambda$ is $\lceil \ln(0.1)/\ln(\lambda) \rceil$ — i.e., $1 - \lambda^K \ge 0.90$ — and for boxcar $W$ is $\lceil 0.9 W \rceil$.)*

**Why this grid separates *shape* from *horizon*:**
- `EWMA(0.90)` vs. `20d` compares **exponential decay vs. flat boxcar** at virtually the same effective horizon ($\text{CoM} = 9.0$ vs. `9.5`; $N_{\text{eff}} = 19.0$ vs. `20`).
- `EWMA(0.97)` vs. `60d` compares **exponential decay vs. flat boxcar** at virtually the same effective horizon ($\text{CoM} = 32.3$ vs. `29.5`; $N_{\text{eff}} = 65.7$ vs. `60`). *(Note: at the minimum `N = 60` truncation, `EWMA(0.97)` has $\lambda^{60} = 0.1608$, so it requires longer history to realize its full tail; on the cached series from `2021-09-01`, $N \ge 104$ for all Track 1 dates and $N \ge 629$ for all Track 2 dates.)*
- `EWMA(0.94)` (RiskMetrics standard) sits geometrically between `20d` and `60d`.

### 2.4 Causal Pre-Study Tuned Decay $\hat{\lambda}_{\text{pre}}$
- **Candidate grid:** $\Lambda = \{0.88, 0.90, 0.92, 0.94, 0.96, 0.97, 0.98\}$.
- **Calibration window (strict zero-`2024–2025` non-leakage):** Track-1 eligible month-ends $t_k$ satisfying **both** $t_k \ge \text{2022-01-01}$ **and** target end session $t_{k+20} \le \text{2023-12-31}$. On the NYSE calendar, this is the **`23` month-ends `2022-01..2023-11`** (`2023-11-30`'s 20th forward return ends on `2023-12-29`). The `2023-12-29` month-end is **excluded** because its forward target runs `2024-01-02..2024-01-30` (see Lead-confirmation box at top).
- **Objective:** Minimize Track-1 MAE (annualized vol percentage points) against $\sigma_{\text{real},20}$:
  - **`SPY` ($\hat{\lambda}_{\text{pre}}^{\text{SPY}}$):** Minimized over `SPY`'s `23` eligible pre-study month-ends (`SPY` never pools with equities).
  - **Equities ($\hat{\lambda}_{\text{pre}}^{\text{eq}}$):** Minimized over equal-stock-weighted `combined_15` MAE across the `23` eligible pre-study month-ends (`345` stock-months on the complete equity cache, including `MSTR` since its `adj-all` bars exist `2021-09-01..2026-01-05`). If a CLI subset run omits some `combined_15` stocks, calibrate on the loaded non-reference equities and record `calibration_tickers` explicitly in `summary_metrics.json`.
- **Deterministic tie-break:** Any $\lambda \in \Lambda$ within `1e-12` vol points of $\min_{\lambda' \in \Lambda}\text{MAE}(\lambda')$ is treated as tied; break ties by smallest $|\lambda - 0.94|$, then smaller $\lambda$.
- **Strict isolation:** Zero `2024–2025` bars, returns, option quotes, or pricing errors enter $\hat{\lambda}_{\text{pre}}$. For Track 2, `SPY` uses $\hat{\lambda}_{\text{pre}}^{\text{SPY}}$ and all `15` single-name equities use $\hat{\lambda}_{\text{pre}}^{\text{eq}}$. *(Track 1 evaluation on `2022–2023` for `ewma_pre` is **in-sample** and MUST be labeled `in_sample_calibration = true`; only `2024–2025` is out-of-sample for `ewma_pre`.)*

### 2.5 Demeaned EWMA Sensitivity Check ($\lambda = 0.94$)
To test whether dropping the sample mean matters for drifting high-momentum equities (e.g., `PLTR`, `MSTR`, `COIN`), evaluate the reliability-weights bias-corrected demeaned EWMA at $\lambda = 0.94$ using normalized weights $w_s = w_s(0.94, N)$:
$$\bar{r}_m = \sum_{s=0}^{N-1} w_s r_{m-s}, \qquad v_m^{\text{dem}}(\lambda) = \frac{\sum_{s=0}^{N-1} w_s \left(r_{m-s} - \bar{r}_m\right)^2}{1 - \sum_{s=0}^{N-1} w_s^2}, \qquad \hat{\sigma}_{\text{EWMA,dem}(0.94)}(t_m) = \sqrt{252 \cdot v_m^{\text{dem}}(\lambda)}.$$

- **Closed-form denominator identity:**
  $$\sum_{s=0}^{N-1} w_s^2 = \frac{1 - \lambda}{1 + \lambda}\cdot\frac{1 + \lambda^N}{1 - \lambda^N} \quad \Longrightarrow \quad 1 - \sum_{s=0}^{N-1} w_s^2 = \frac{2\lambda}{1 + \lambda} - \frac{2(1-\lambda)\lambda^N}{(1+\lambda)(1-\lambda^N)}.$$
- **Well-posedness:** Requires $N \ge 2$ (automatically satisfied since Track 1 requires $N \ge 60$ and Track 2 requires $N \ge 120$). At $N = 1$, $1 - w_0^2 = 0$; for every $N \ge 2$ and $\lambda \in (0, 1)$, each $w_s \in (0, 1)$ with $\sum w_s = 1$, so $\sum w_s^2 < \sum w_s = 1$ and $1 - \sum w_s^2 > 0$ strictly (approaching $\frac{2\lambda}{1+\lambda} \approx 0.969072$ for $\lambda = 0.94$ as $N \to \infty$).
- **Unbiasedness & numerical rule:** Under i.i.d. returns with constant mean $\mu$ and variance $\sigma^2$, $E[v_m^{\text{dem}}] = \sigma^2$. Always compute centered deviations $(r_{m-s} - \bar{r}_m)^2 \ge 0$ directly with `math.fsum` — **never** use the cancellation-prone one-pass identity $\sum w_s r^2 - \bar{r}_m^2$.

---

## 3. Track 1 — Realized-Volatility Forecast Benchmark (`2022–2025`)

### 3.1 Target, Loss & Regime Definitions
- **Forecast target:** Subsequent 20-session realized volatility (`volatility_study.forward_vol`):
  $$\sigma_{\text{real},20}(t_k) = \sqrt{252} \cdot \text{std}_{\text{ddof}=1}\!\left(r_{k+1}, \dots, r_{k+20}\right).$$
- **Per-month absolute error (annualized volatility percentage points):**
  $$e_{k, \text{est}} = 100 \cdot \left|\hat{\sigma}_{\text{est}}(t_k) - \sigma_{\text{real},20}(t_k)\right|.$$
- **Estimators evaluated on identical paired eligible rows:** `20d`, `60d`, `ewma_094` (primary), `ewma_090`, `ewma_097`, `ewma_pre`, `ewma_094_dem`.
- **Pairwise score differences (negative favors EWMA):**
  $$\Delta_{k}^{\text{EWMA}(\lambda), 60} = e_{k, \text{EWMA}(\lambda)} - e_{k, 60\text{d}}, \qquad \Delta_{k}^{\text{EWMA}(\lambda), 20} = e_{k, \text{EWMA}(\lambda)} - e_{k, 20\text{d}}.$$
  *(Also report `20d - 60d` for direct continuity with M1A.)*
- **Causal month-end regime partition (distinct from M1C's `panel.rising`):**
  - `cooldown`: $\hat{\sigma}_{20}(t_k) < \hat{\sigma}_{60}(t_k)$
  - `rising_or_flat`: $\hat{\sigma}_{20}(t_k) \ge \hat{\sigma}_{60}(t_k)$
  *(Note: M1C's secondary `panel.rising` compared non-overlapping `vol_20d(t_{k-1}) > vol_20d(t_{k-21})`; M2B explicitly uses $\hat{\sigma}_{20}$ vs. $\hat{\sigma}_{60}$ — do not reuse `panel.rising`.)*
- **Eligibility:** Exact `volatility_study.compute_study(..., enforce_calendar=True)` criteria: month-end matches `last_expected_session_of_month`, trailing 60-return span `dates[k-60..k]` contiguous (`N >= 60`), forward 20-return span `dates[k..k+20]` contiguous (`k + 20 <= M - 1`). Every exclusion logged with exact reason.

### 3.2 Panel 1A: `SPY` (M1A Cached Series)
- **Cache:** `data/raw/SPY_1Day_sip_adj-all_2021-09-01_2026-02-28.json` (`1,127` NYSE sessions, `2021-09-01..2026-02-27`, `0` gaps).
- **Schedule:** `48` month-ends `2022-01..2025-12` (`48/48` eligible; `2025-12-31` has `39` forward sessions available).
- **Regression guard:** `20d`, `60d`, `sigma_real_20d`, `abs_err_20d_pct_pts`, and `abs_err_60d_pct_pts` must match `volatility_study.compute_study` to **`0.0` max abs diff** in-process and **`<= 1e-12`** against `outputs/m1/spy_vol_forecasts.csv`.
- **Required breakdowns:**
  - Overall (`2022–2025`, `N = 48`)
  - Annual subperiods (`2022`, `2023`, `2024`, `2025`)
  - Strict OOS (`2024–2025`, `N = 24`; primary OOS check for `ewma_pre`) vs. pre-study calibration (`2022-01..2023-11`, `N = 23`, flagged `in_sample_calibration = true` for `ewma_pre`)
  - `cooldown` vs. `rising_or_flat`
- **Inference:**
  - Naive paired SE and `t`-statistic (for continuity with M1A, labeled indicative only due to serial dependence).
  - Circular moving-block bootstrap over months: `10,000` resamples, `seed = 20260301`, primary **`L_month = 3`**, sensitivity **`L_month in {1, 2, 3, 6}`**. Report mean, 95% percentile CI, bootstrap SE, centered-null two-sided $p$, and one-sided directional $p(\Delta\text{MAE} < 0)$ (same formulas as §4.3). *(For the `2024–2025` OOS subset, run the same circular block bootstrap over the `24` OOS months.)*

### 3.3 Panel 1B: `combined_15` Equities (M1C + M1D Cached `adj-all` Series)
- **Universe:** All `15` single-name M1D equities: `original_9` (`NVDA, MSFT, AAPL, PG, KO, PEP, JNJ, MRK, ABBV`) and `additional_6` (`AMD, TSLA, COIN, PLTR, MSTR, MARA`). `SPY` is strictly excluded. **`MSTR` participates in Track 1B** because its split-adjusted `adj-all` bars (`2024-08-08` 10-for-1 split already adjusted) are complete (`1,090` sessions).
- **Cache:** `adj-all` JSON files `2021-09-01..2026-01-05` (`1,090` sessions/stock, `0` gaps).
- **Deterministic tail exclusion:** For `2025-12-31` (`k = 1087`), only `2` forward sessions exist through `2026-01-05`, so **`2025-12` is deterministically excluded** by `insufficient_forward_returns`. For `2025-11-28` (`k = 1065`), `24 >= 20` forward sessions exist. Yield: up to **`47` eligible month-ends `2022-01..2025-11` per stock = `705` stock-months** (`2024-01..2025-11` OOS = `23` months = `345` stock-months).
- **Weighting:** Equal weight per contributing stock (each stock's mean MAE / $\Delta\text{MAE}$ over its eligible months, then averaged equally across contributing stocks in the cohort; coincides identically with pooled mean when all 15 stocks share the balanced 47-month panel). Report pooled stock-month means alongside equal-stock-weighted means for `combined_15`, `original_9`, and `additional_6`, plus per-stock rows (all 15 visible).
- **Inference:** Joint calendar-month circular moving-block bootstrap across the **eligible master calendar-month grid** (`47` contiguous months `2022-01..2025-11` on the full cache, avoiding an empty `2025-12` wrap-around slot), resampling whole calendar months jointly across all stocks via `m1c_stocks_study.week_block_counts`-style multiplicity matrices: `10,000` resamples, `seed = 20260301`, primary **`L_month = 3`**, sensitivity **`L_month in {1, 2, 3, 6}`**. Also report `2024–2025` OOS (`23` months) and `cooldown` vs. `rising_or_flat` cell means and within-stock regime contrast (`mean_cooldown - mean_rising_or_flat`).

---

## 4. Track 2 — EOD Option-Quote European BSM Benchmark (`2024-03..2025-12`)

### 4.1 Unchanged M1B/M1C/M1D Pipeline & Pricing Inputs
All data alignment, contract selection, quote filtering, basis verification, and C++ pricing rules are inherited **unchanged** from `docs/m1d_spec.md` §2 and `m1b_quotes_study.py` / `m1d_extreme_vol_study.py`:
1. **Universe & reference separation:** `original_9` (`NVDA, MSFT, AAPL, PG, KO, PEP, JNJ, MRK, ABBV`), `additional_6` (`AMD, TSLA, COIN, PLTR, MSTR, MARA`), `combined_15`, and separate `reference` (`SPY`). **`MSTR` stays permanently visible in coverage/summary tables as `no_data` (`0/96` DoltHub rows).**
2. **Schedule (`96` weeks):** Every Wednesday in `2024-03-01..2025-12-31` (`2024-03-06..2025-12-31`); holiday or `13:00 ET` early-close Wednesdays shift to the preceding full `16:00 ET` session in the same ISO week (`5` shifted weeks: `2024-06-19 -> 2024-06-18`, `2024-07-03 -> 2024-07-02`, `2024-12-25 -> 2024-12-23`, `2025-01-01 -> 2024-12-31`, `2025-12-24 -> 2025-12-23`).
3. **Contract selection (`m1b_quotes_study.select_contracts`):** Standard 100-share root contracts (`symbol == TICKER`, OCC root `== TICKER`), duplicate `(date, expiry, strike, cp)` collisions excluded and counted. Expiries with calendar DTE $D = (E - d).\text{days} \in [21, 45]$ and at least one common Call/Put strike; pick $E^*$ minimizing `(|D - 30|, -D, 0 if 3rd-Friday monthly else 1, E)`; pick $K^*$ minimizing `(|K - S_d|, K)`.
4. **Quote filters (per leg, no post-filter switching):** Finite, `bid > 0`, `ask > bid`, `mid >= $0.10`, `(ask - bid)/mid <= 0.25`, and `size >= 1` when present (`quote_size_present = False` in DoltHub; `last_quote_time = "unknown"`, `quote_age_seconds = null`, `quote_freshness_status = "unknown"`).
5. **Fixed BSM inputs & basis safety:** Raw close $S_d$ (`adjustment=raw`), $T = (\text{UTC}(E^*, 16{:}00\text{ ET}) - \text{UTC}(d, 16{:}00\text{ ET}))/(365 \cdot 86400)$, lagged continuous 1M Treasury rate $r(d)$ (`<= 7` calendar days staleness), split-normalized TTM cash dividend yield $q(d)$, and `m1d_extreme_vol_study.verify_split_basis` (`BASIS_TOL = 0.10`, covering `stock_dividends` and cumulative future split products).
6. **C++17 `bsm_pricer_cli.exe` calls (varying ONLY `--vol`):** Price every valid leg across all `7` volatility inputs:
   `VOL_KEYS = ("20d", "60d", "ewma_094", "ewma_090", "ewma_097", "ewma_pre", "ewma_094_dem")`.
   - Exact memoization keyed by `(option_type, spot, strike, T_years, rate_r, div_yield_q, vol)` is permitted (e.g., if $\hat{\lambda}_{\text{pre}} \in \{0.90, 0.94, 0.97\}$), returning the identical `bsm_pricer_cli.exe` output.
   - **Regression preservation:** Compute `put_early_exercise_bound_flag` strictly over `{model_20d, model_60d}` (identical to M1B/M1C/M1D); if EWMA coverage is desired, store it in a separate column `put_early_exercise_bound_flag_ewma`.

### 4.2 Contract & Paired Ticker-Date Scores (bps of Raw Spot)
For each valid leg $j \in \{\text{call}, \text{put}\}$ of ticker $i$ on date $d$, estimator $A$, and baseline $B$:
$$D^{A,B}_{i,d,j} = 10{,}000 \times \frac{|P_{A,i,d,j} - \text{Mid}_{i,d,j}| - |P_{B,i,d,j} - \text{Mid}_{i,d,j}|}{S_{i,d}}.$$
Negative $D^{A,B}$ favors estimator $A$ over baseline $B$. On **paired** ticker-dates (both Call and Put pass quote filters):
$$D^{A,B}_{i,d} = \frac{1}{2}\left(D^{A,B}_{i,d,\text{call}} + D^{A,B}_{i,d,\text{put}}\right).$$

- **Primary score:** $D^{\text{EWMA}(0.94), 60}_{i,d}$ (negative favors `EWMA(0.94)` over `60d`).
- **Secondary baseline score:** $D^{\text{EWMA}(0.94), 20}_{i,d}$ (negative favors `EWMA(0.94)` over `20d`).
- **Decay-grid & demeaned scores:** $D^{\text{EWMA}(\lambda), 60}_{i,d}$ and $D^{\text{EWMA}(\lambda), 20}_{i,d}$ for $\lambda \in \{0.90, 0.94, 0.97, \hat{\lambda}_{\text{pre}}\}$ and `ewma_094_dem`.
- **Retained M1D anchor:** $D^{20,60}_{i,d}$ (column `D_bps`, exact unchanged definition).
- **Tie classification (`TIE_EPS_BPS = 1e-9` bps):** `win` ($A$ better) if $D^{A,B}_{i,d} < -10^{-9}$; `loss` ($B$ better) if $D^{A,B}_{i,d} > +10^{-9}$; `tie` if $|D^{A,B}_{i,d}| \le 10^{-9}$.
- **Per-estimator diagnostics:** Report dollar MAE, bps-of-spot MAE, signed bias ($P - \text{Mid}$), inside-spread rate (`%`), and mean distance outside `[bid, ask]` (all rows and outside-only rows), matching `m1b_quotes_study.estimator_metrics`.

### 4.3 Primary Hypothesis (`H1`) & Joint Week-Block Bootstrap Inference
- **Primary pre-registered hypothesis (`H1`):**
  $$H_1: \bar{D}^{\text{EWMA}(0.94), 60}_{\text{combined\_15}} < 0$$
  where $\bar{D}_{\mathcal{C}} = \frac{1}{|\mathcal{I}_{\mathcal{C}}|} \sum_{i \in \mathcal{I}_{\mathcal{C}}} \bar{D}_{i}$ assigns equal weight to each contributing stock ($|\mathcal{I}_{\mathcal{C}}| = 14$ on the full cache since `MSTR` has `0/96` option rows).
- **Parallel reporting (same inference machinery):** `original_9`, `additional_6`, and `SPY` reference (strictly excluded from equity cohorts).
- **Inference (`m1c_stocks_study._CountsCache` + `_infer`):**
  - Joint calendar-week circular moving-block bootstrap on the **96-week master calendar grid** (`week_wednesday` order). Whole calendar weeks are resampled jointly across all equities and both legs, preserving contemporaneous cross-stock correlation and serial dependence.
  - **`SPY` single-series inference:** Uses the same 96-week master calendar grid (`S = 1` via `eq_weight_stats`; the 4 non-paired weeks are masked out as `NaN`) so `L = 6` consistently means `6` calendar weeks across all cohorts and `SPY`. *(Regression check against M1B runs on the deterministic contract rows, not bootstrap RNG order.)*
  - Parameters: `B = 10,000` resamples, `seed = 20260301` (`np.random.default_rng`), primary block length **`L = 6`**, sensitivity **`L in {2, 4, 6, 8, 12}`**. Stocks losing all valid weeks inside a replicate drop from that replicate's equal weighting.
  - **Exact statistics & p-value formulas** (let $\hat{\mu}$ be the observed estimate and $\{\hat{\mu}^{*(b)}\}_{b=1}^{B_{\text{valid}}}$ the non-NaN replicates):
    - 95% percentile CI: `[percentile(boot, 2.5), percentile(boot, 97.5)]`; bootstrap SE: `std(boot, ddof=1)`.
    - Two-sided centered-null $p$-value:
      $$p_{\text{two}} = \frac{1 + \sum_{b=1}^{B_{\text{valid}}} \mathbf{1}\left\{\left|\hat{\mu}^{*(b)} - \hat{\mu}\right| \ge |\hat{\mu}| - 10^{-15}\right\}}{B_{\text{valid}} + 1}.$$
    - One-sided directional $p$-value for $H_1: \mu < 0$:
      $$p_{\text{dir}}(\mu < 0) = \frac{1 + \sum_{b=1}^{B_{\text{valid}}} \mathbf{1}\left\{\left(\hat{\mu}^{*(b)} - \hat{\mu}\right) \le \hat{\mu} + 10^{-15}\right\}}{B_{\text{valid}} + 1}.$$
    - Percentile share at or above zero: $P(\hat{\mu}^* \ge 0) = \frac{1}{B_{\text{valid}}}\sum_{b=1}^{B_{\text{valid}}} \mathbf{1}\{\hat{\mu}^{*(b)} \ge 0\}$.
  - Also report pooled ticker-week mean, contributing stocks, paired ticker-weeks, distinct calendar weeks, `wins / losses / ties`, and decision label separating *"point estimate direction"*, *"CI excludes zero"*, and *"economic magnitude"*.

### 4.4 Pre-Registered Secondary Track-2 Diagnostics (`S1–S4`)
All secondary tests are reported with unadjusted $p$-values and explicitly treated as diagnostic/mechanism checks rather than Holm-adjusted primary confirmation (no cherry-picking of winning $\lambda$, cohort, or bucket).

- **S1 — Ghost-Spike Contrast (`cooldown` vs. `rising_or_flat`):**
  - Causal partition strictly from trailing vols through $t_j < d$:
    - `cooldown`: $\hat{\sigma}_{20}(i, d^-) < \hat{\sigma}_{60}(i, d^-)$ (`flag = True`)
    - `rising_or_flat`: $\hat{\sigma}_{20}(i, d^-) \ge \hat{\sigma}_{60}(i, d^-)$ (`flag = False`)
  - Report for $D^{\text{EWMA}(0.94), 60}$ (primary ghost-spike test), $D^{\text{EWMA}(0.94), 20}$, and retained $D^{20, 60}$ across `combined_15`, `original_9`, `additional_6`, and `SPY`:
    1. Marginal cell means (`cooldown` and `rising_or_flat` separately: equal-stock-weighted, pooled, counts, sparsity flags, 95% CIs).
    2. Within-stock paired regime contrast using `m1c_stocks_study.regime_contrast_test(..., flag=cooldown)`: **`mean_cooldown - mean_rising_or_flat`** across stocks observed in *both* regimes (negative supports a stronger EWMA advantage over `60d` during post-spike cooldowns). List any excluded stock with `no_cooldown_week` or `no_rising_or_flat_week`.
- **S2 — Four Fixed `vol_120d` Buckets:**
  - Exact M1D buckets on causal $\hat{\sigma}_{120}(i, d^-)$: `below_20pct` (`< 0.20`), `20_to_40pct` (`[0.20, 0.40)`), `40_to_60pct` (`[0.40, 0.60)`), `at_least_60pct` (`>= 0.60`).
  - Cohorts: `original_9`, `additional_6`, `combined_15` (`SPY` strictly separate).
  - Scores: $D^{\text{EWMA}(0.94), 60}$, $D^{\text{EWMA}(0.94), 20}$, and retained $D^{20, 60}$, with exact M1D sparsity flags (`no_observations`, `sparse_stocks(<3)`, `sparse_ticker_weeks(<15)`, `sparse_calendar_weeks(<10)`, `concentrated_single_ticker(>50pct)`, `min_ticker_weeks_below_5`).
- **S3 — $\lambda$ Horizon vs. Shape Grid & Demeaned Check:**
  - Compare `ewma_090`, `ewma_094`, `ewma_097`, `ewma_pre`, and `ewma_094_dem` against both `60d` and `20d` across `combined_15`, `original_9`, `additional_6`, `SPY`, and `S1` regimes (`cooldown` vs. `rising_or_flat`).
  - Explicitly highlight the orthogonal contrasts: `ewma_090` vs. `20d` (shape at short horizon), `ewma_097` vs. `60d` (shape at long horizon), `ewma_094_dem` vs. `ewma_094` (centering), and `ewma_pre` vs. `ewma_094` (causal tuning vs. fixed default).
- **S4 — Leave-One-Stock-Out Influence:**
  - Recompute overall equal-stock-weighted mean $D^{\text{EWMA}(0.94), 60}$ (and $D^{\text{EWMA}(0.94), 20}$) on `combined_15`, `original_9`, and `additional_6` omitting each contributing ticker in turn (only when $\ge 2$ contributing stocks exist).
  - Report `estimate_bps`, `delta_vs_full_bps`, `L = 6` joint week-block bootstrap 95% CI, `ci_width`, `bootstrap_se`, `p_two_sided`, and `p_directional_lt_zero`.

### 4.5 Multiple-Testing & Post-Hoc / Exploratory Guardrail
- Any threshold, subgroup, ticker-episode cut (e.g., excluding `AMD` Nov–Dec 2025 or `SPY` Apr–Jun 2025), or alternate $\lambda$ chosen **after** inspecting M2B outputs **MUST** be labeled `exploratory = true` / **Exploratory (Post-Hoc)** and never presented as confirmatory evidence.
- Note transparently that M2B evaluates one primary Track-2 test (`H1`: `EWMA(0.94)` vs. `60d` on `combined_15`), while `S1–S4` and Track 1 comprise multiple related comparisons; report exact unadjusted `p`-values and avoid elevating an isolated nominal `p < 0.05` cell without consistent cross-cohort/block-length/LOO support.

---

## 5. Regression Guards (Fail Loudly via `RegressionError`)

Every full cached run MUST pass all baseline regression checks (Track 1A + M1B + M1C + M1D) before writing conclusions:

| Anchor | Reference Path / Call | Tolerance | Scope |
| :--- | :--- | :--- | :--- |
| **Track 1A `SPY`** | `volatility_study.compute_study` (in-process) | `0.0` | `sigma_hat_20d`, `sigma_hat_60d`, `sigma_real_20d`, `abs_err_20d_pct_pts`, `abs_err_60d_pct_pts`, `eligible` (`48/48` rows) |
| **Track 1A `SPY` CSV** | `outputs/m1/spy_vol_forecasts.csv` | `<= 1e-12` | Same columns as above |
| **Track 2 `SPY` (M1B)** | `m1b_quotes_study.run_schedule` (in-process) & `outputs/m1b/spy_m1b_contract_results.csv` | `0.0` in-process; `<= 1e-12` CSV | `st.REGRESSION_COLUMNS` + `inside_spread_{20d,60d}` (`185/185` rows) |
| **Track 2 `original_9 + SPY` (M1C)** | `outputs/m1c/m1c_contract_results.csv` | `0.0` in-process / exact round-trip CSV (`<= 1e-12` fallback if pandas CSV rounding occurs) | `st.REGRESSION_COLUMNS` + `inside_spread_{20d,60d}` (`1,559/1,559` rows) |
| **Track 2 `combined_15 + SPY` (M1D)** | `outputs/m1d/m1d_contract_results.csv` | `0.0` (round-trip CSV, matching `M1D_REGRESSION_TOL`) | `st.REGRESSION_COLUMNS` + `inside_spread_{20d,60d}` + `vol_120d`, `vol_20d_lag20`, `D_bps`, `put_early_exercise_bound_flag` (`2,269/2,269` rows) |

*(Skip CSV checks cleanly when running `--offline-fixture` or when the user explicitly passes `none`, recording `status = "not_run"` with reason in `summary_metrics.json`. Always enforce in-process `0.0` checks when the anchor ticker is present.)*

---

## 6. Planned Artifacts, Offline Fixture & Verification Criteria

### 6.1 Planned Output Artifacts (`outputs/m2b/` or `outputs/m2b_offline/`, gitignored)
- **Track 1:**
  - `m2b_track1_spy_forecasts.csv` (48 rows: `20d, 60d, ewma_094, ewma_090, ewma_097, ewma_pre, ewma_094_dem`, `sigma_real_20d`, abs errors, diffs, `regime`, `in_sample_calibration`)
  - `m2b_track1_equities_forecasts.csv` (up to `15 x 48 = 720` rows including excluded `2025-12` rows with exact `exclusion_reason`)
  - `m2b_track1_summary.csv` (overall, annual, `2024–2025` OOS, `cooldown`/`rising_or_flat`, naive SE/`t`, `L_month = 3` CI/`p`, sensitivity)
  - `m2b_track1_lambda_calibration.csv` (full $\Lambda$ grid MAE curve for `SPY` and `combined_15` over `2022-01..2023-11`, selected $\hat{\lambda}_{\text{pre}}$, tie-break metadata)
- **Track 2:**
  - `m2b_contract_results.csv` (all valid legs, retained M1D columns + all EWMA vols/prices/errors/spread scores/`D_ewma_*` columns + `put_early_exercise_bound_flag_ewma`)
  - `m2b_schedule_log.csv` (all `16 x 96 = 1,536` ticker-weeks)
  - `m2b_coverage_table.csv` (all 16 tickers visible, `MSTR` marked `no_data`)
  - `m2b_ticker_summary.csv` (per-ticker `D_ewma094_60`, `D_ewma094_20`, `D_20_60`, wins/losses/ties, MAEs, regime counts)
  - `m2b_cohort_summary.csv` (`combined_15`, `original_9`, `additional_6`, `SPY` reference across all estimators + `L` sensitivity)
  - `m2b_regime_cooldown_summary.csv` (`S1`: marginal `cooldown`/`rising_or_flat` cells + within-stock contrast)
  - `m2b_bucket_summary.csv` (`S2`: 3 cohorts $\times$ 4 `vol_120d` buckets $\times$ scores + sparsity flags)
  - `m2b_lambda_grid_summary.csv` (`S3`: $\lambda \in \{0.90, 0.94, 0.97, \hat{\lambda}_{\text{pre}}\}$ + `ewma_094_dem` across cohorts & regimes)
  - `m2b_leave_one_out.csv` (`S4`: `combined_15`, `original_9`, `additional_6` omitting each contributing ticker, `L = 6` CIs)
- **Consolidated Metadata & Charts:**
  - `summary_metrics.json` (provenance, SHA-256 input hashes, `calibration_tickers`, exact $\hat{\lambda}_{\text{pre}}$, regression checks, `H1` + `S1–S4`, Track 1 summaries, balanced interpretation; finite JSON via `st._clean` with no `NaN`/`Infinity`)
  - `m2b_track1_vol_comparison.png` (`SPY` time series + `combined_15` $\Delta\text{MAE}$ by year/regime and $\Lambda$ calibration curve)
  - `m2b_track2_primary_and_cooldown.png` (`H1` cohort comparison + per-stock `cooldown` vs. `rising_or_flat` contrast)
  - `m2b_track2_buckets_and_lambda.png` (`S2` 4-bucket means with CIs/sparsity `!` flags + `S3` $\lambda$ shape-vs.-horizon comparison)
  - `m2b_leave_one_out.png` (`S4` LOO with `L = 6` 95% CIs, null-safe via `_opt_float`)
- **Offline fixture:** `--offline-fixture` runs deterministically without network or cached files, labels every table/chart/JSON `source = "offline_fixture"`, and writes to `outputs/m2b_offline/`.
- **Suggested module layout (non-binding for Builder scoping):** `python/qtlab_research/ewma_vol.py` (pure causal estimator & $\hat{\lambda}_{\text{pre}}$ calibration), `python/qtlab_research/m2b_ewma_study.py` (Track 1 + Track 2 CLI & outputs), `python/qtlab_research/m2b_fixture.py` (reusing M1D/M1A fixtures), `tests/test_m2b_ewma_study.py`.

### 6.2 Mandatory Test Invariants & Acceptance Criteria
1. **Hand-computed EWMA accuracy:** Synthetic short series (`N = 3, 5, 10`) verified against exact closed-form $\frac{1-\lambda}{1-\lambda^N}\sum \lambda^s r_{m-s}^2$ (`<= 1e-15` rel err), explicit recursion == weighted `math.fsum` (`<= 1e-15` rel err), and flat constant-close series returning exact `0.0` (no `NaN`/negative `sqrt`).
2. **Weight normalization & horizon identities:** For all $\lambda \in \Lambda$ and $N \in \{2, 60, 120, 500\}$, assert weights strictly positive, $\left|\sum w_s - 1.0\right| \le 10^{-14}$, $1 - \sum w_s^2 > 0$ matching closed form, and demeaned variance invariant to adding a constant log return shift $r_u \mapsto r_u + c$ (exact centering check, plus agreement with unbiased reliability-weighted variance).
3. **NYSE gap truncation:** Inserting a missing expected NYSE session inside `dates[0..m]` forces EWMA to restart causally at the post-gap bar `a`, **never** including the multi-day return $r_a$; if post-gap $N < 60$ (Track 1) or $N < 120$ (Track 2), row is cleanly excluded with exact reason.
4. **Bitwise future non-leakage (Track 1 & Track 2):** Arbitrarily multiplying/perturbing all closes strictly after `t_k` (Track 1) or `>= d` (Track 2) leaves every EWMA vol estimate (`0.90, 0.94, 0.97, 0.94_dem`) and Track 2 price **bit-identical** (`0.0` diff).
5. **Pre-2024 $\hat{\lambda}_{\text{pre}}$ non-leakage:** Arbitrarily perturbing all closes dated **`>= 2024-01-01`** leaves both $\hat{\lambda}_{\text{pre}}^{\text{SPY}}$ and $\hat{\lambda}_{\text{pre}}^{\text{eq}}$ **bit-identical** (passes strictly because `dates[k + 20] <= 2023-12-31` excludes `2023-12-29`). Also verify deterministic tie-break (`smallest |lam - 0.94|`, then `smaller lam`).
6. **Zero-`NaN` JSON & subset/`None`-safe charts:** CLI runs on `--offline-fixture` with `--tickers MSTR,MARA,SPY`, `--tickers SPY`, and `--tickers AMD,TSLA,COIN,PLTR,MSTR,MARA` (plus `bootstrap_resamples=1`) succeed without `TypeError` (`_opt_float` handling for `None`/object `NaN`, avoiding the M1D `REV-M1D-IMPL` defect), emitting valid finite JSON (`allow_nan=False` check).
7. **Real C++ pricer integration:** Under `QTLAB_REQUIRE_REAL_PRICER=1`, end-to-end offline fixture test invokes actual `bsm_pricer_cli.exe` and verifies memoized prices equal uncached direct CLI calls bit-for-bit.
8. **All regression guards pass (`0.0` in-process / exact M1B, M1C, M1D parity):** On the cached run, Track 1A `SPY`, Track 2 `SPY` (M1B), `original_9 + SPY` (M1C), and `combined_15 + SPY` (M1D) all report `status = "match"`.
9. **Full-suite CI green:** Existing C++ tests (`test_bsm.exe`) and full Python `pytest` suite pass with `0` regressions; `git status` confirms no `.env`, `data/raw/`, or `outputs/` tracked.

---

## 7. Alternatives Considered & Trade-Offs

| Design Choice | Chosen for M2B | Alternative Considered | Rationale |
| :--- | :--- | :--- | :--- |
| Variance centering | Zero-mean primary; demeaned $\lambda=0.94$ sensitivity | Demeaned primary | Standard RiskMetrics (1996) practice: daily mean^2 $\ll$ variance, and estimating weighted mean over $N_{\text{eff}} \approx 19\text{–}66$ adds estimation noise on volatile/trending stocks. |
| Initialization | Finite-sample normalization $(1-\lambda)/(1-\lambda^N)$ | Seed with $r_1^2$ or first-20d sample variance | Zero seed sensitivity, exact positive weights summing to 1 for every finite $N$, exact $O(1)$ recursion. |
| Primary $\lambda$ | Fixed $\lambda = 0.94$ (RiskMetrics) | Tuned $\hat{\lambda}_{\text{pre}}$ as primary | Eliminates tuning degrees of freedom and protects against regime shift between `2022–2023` and `2024–2025`; $\hat{\lambda}_{\text{pre}}$ is evaluated cleanly alongside. |
| Decay sensitivity grid | $\{0.90, 0.94, 0.97\}$ | Arbitrary fine sweep | `0.90` ($\text{CoM}=9.0$) matches `20d` (`9.5`), `0.97` ($\text{CoM}=32.3$) matches `60d` (`29.5`), isolating *shape* from *horizon*. |
| $\hat{\lambda}_{\text{pre}}$ cutoff | `dates[k+20] <= 2023-12-31` (`2022-01..2023-11`, 23 mo.) | Forecast date `<= 2023-12-31` (`2022-01..2023-12`, 24 mo.) | Enforces literal zero-`2024` leakage even in the forward target (`2023-12-29`'s target ends `2024-01-30`). |
| Track 2 DTE window | `[21, 45]` DTE (`DTE_TARGET = 30`) | `[14, 45]` DTE | Required to match cached DoltHub archives (`21–45` DTE) and preserve `0.0` M1B/M1C/M1D regression parity. |
| Track 1B bootstrap grid | `47` eligible months (`2022-01..2025-11`) | `48` months incl. empty `2025-12` | `2025-12` is deterministically truncated by cache end, not an interior missing month; compact grid prevents empty wrap-around slots. |
| Track 2 `SPY` bootstrap | 96-week master grid (`S = 1`) | Compacted 92 paired dates (M1B) | Keeps `L = 6` aligned strictly to `6` calendar weeks across `SPY` and equity cohorts (deterministic contract rows still match M1B `0.0`). |

---

## 8. Feasibility Risks, Counterexamples & Unresolved Questions

### 8.1 Counterexamples & Failure Modes
- **Gradual rising volatility (calm-to-storm ramp):** Exponential decay reacts faster upward than `60d`, which can *help* on persistent ramps, but can **overshoot** on one-day idiosyncratic shocks (e.g., earnings gaps in `NVDA`/`TSLA`/`PLTR`/`AMD`), where `EWMA(0.94)` puts `~6%` weight on day 0 vs. `1.67%` for `60d` — roughly $3.6\times$ the variance contribution (i.e., $\approx 1.9\times$ larger volatility jump on a dominant day-1 shock) — potentially hurting option pricing if the market's implied vol discounts a one-off jump as non-persistent.
- **Mean-reverting post-earnings / short-spike regime:** After that day-1 jump, `EWMA(0.94)` decays with an 11.2-day half-life, so it can initially *overprice* 30-DTE options even more strongly than `60d` immediately after earnings before eventually cooling down faster.
- **Persistent VRP & earnings-IV gap dominates vol estimator choice:** If option midpoints embed large VRP or scheduled earnings IV, shifting between `60d` and `EWMA(0.94)` may yield small/mixed differences relative to overall `~100–250 bps` pricing error.
- **High-drift equities (`PLTR`, `MSTR`, `COIN`):** Zero-mean EWMA treats sustained directional trends as variance ($\mu^2$ bias); `ewma_094_dem` directly measures whether this matters.
- **Equal-stock weighting vs. sparse tickers:** `COIN` (`30` paired weeks starting Jun 2025) and `MSTR` (`0` paired weeks) create uneven exposure in Track 2; `S4` (leave-one-stock-out) and pooled-vs.-equal-weight reporting expose single-stock leverage.
- **Same-sample power:** `2024–2025` spans ~22 months (`96` overlapping ~30-DTE weekly observations across 14 optioned equities, `N = 23–24` Track-1 OOS months); correlated market-wide shocks (e.g., Apr 2025 tariff selloff) shrink effective sample size.

### 8.2 Unresolved Questions & Lead Confirmation Items (Before Builder Kickoff)
1. **Confirm `[21, 45]` DTE window:** Confirm keeping `m1b_quotes_study.DTE_MIN = 21` (not `14–45 DTE` mentioned in the brief), preserving cached DoltHub completeness and `0.0` M1B/M1C/M1D regressions.
2. **Confirm `2022-01..2023-11` (`dates[k + 20] <= 2023-12-31`) for $\hat{\lambda}_{\text{pre}}$:** Confirm excluding `2023-12-29` from $\hat{\lambda}_{\text{pre}}$ calibration so zero `2024-01` closes enter $\hat{\lambda}_{\text{pre}}$ (vs. allowing `2023-12-29` because its target ends `2024-01-30` prior to Track 2 `2024-03-06`).
3. **Confirm Track 1B `47`-month compact grid & `SPY` 96-week master grid** for bootstrap resampling.
4. **Confirm `data/raw/` access for Builder:** Verify whether cached `data/raw/` lives only in `repo/` (read-only reference copy) or will be mirrored into `repo-m2b/data/raw/` prior to the cached run; keep `repo/` untouched until Lead authorizes data-dir invocation.
5. **Confirm Track 2 `bsm_pricer_cli.exe` location in `repo-m2b`:** Verify `build\Release\bsm_pricer_cli.exe` availability and Python venv location inside `repo-m2b` before running `M2B-IMPL`.
