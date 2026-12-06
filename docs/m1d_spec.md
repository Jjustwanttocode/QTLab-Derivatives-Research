# M1D Statistical & Implementation Specification (Frozen Pre-Analysis)

- **Branch Base Revision:** `cf50ef48b04760f43295e08285f630b74902f206` (`main`, merged M1C PR #6)
- **Status:** **Frozen prior to inspecting any M1D pricing errors on the six additional equities**
- **Benchmark Label:** `European BSM benchmark for American-style equity/ETF options`

---

## 1. Universe, Cohorts & Reference Separation

All 16 tickers remain permanently visible in M1D coverage and summary outputs so missing or sparse tickers cannot silently bias conclusions:

- **`original_9` (retained M1C equities):**
  - Technology: `NVDA`, `MSFT`, `AAPL`
  - Consumer Staples: `PG`, `KO`, `PEP`
  - Healthcare: `JNJ`, `MRK`, `ABBV`
- **`additional_6` (`Extension` sample exposed to shared 2024–2025 market events):**
  - `AMD`, `TSLA`, `COIN`, `PLTR`, `MSTR`, `MARA`
- **`combined_15`:** `original_9 + additional_6` (`15` single-name equities)
- **`reference`:** `SPY` (reused M1B cached data; strictly excluded from `original_9`, `additional_6`, and `combined_15` cohort/bucket estimates; must reproduce both M1B `outputs/m1b/spy_m1b_contract_results.csv` and M1C `outputs/m1c/m1c_contract_results.csv` (`original_9` + `SPY`) to `0.0` maximum numerical difference).

---

## 2. Shared Pricing Pipeline, Contract Rules & Split/Basis Safety

M1D reuses the exact frozen M1B/M1C data-alignment, contract-selection, and C++17 pricing rules:

1. **Schedule (`96` weeks):** Every Wednesday in `2024-03-01..2025-12-31`; full-day NYSE holidays or `13:00 ET` early closes shift to the immediately preceding full `16:00 ET` session in the same ISO week.
2. **Standard Contracts & Deterministic Selection:** Standard 100-share root contracts (`symbol == TICKER`, OCC root `== TICKER` when `contract_id` present; adjusted roots and `(date, expiry, strike, cp)` collision duplicates excluded and counted). Among expiries $E$ with calendar DTE $D = (E - d).\text{days} \in [21, 45]$ and at least one common Call/Put strike, select $E^*$ minimizing $|D - 30|$ (ties: longer $D$, 3rd-Friday monthly, earlier $E$); select $K^*$ minimizing $|K - S_d|$ (tie: lower $K$).
3. **Quote-Quality Filters (Per Leg, No Post-Filter Switching):** Finite, `bid > 0`, `ask > bid`, `mid >= $0.10`, `(ask - bid)/mid <= 0.25`, and `size >= 1` when quote sizes exist in the source schema (`quote_size_present = False` and `size = null` when absent). Record `last_quote_time = "unknown"`, `quote_age_seconds = null`, `quote_freshness_status = "unknown"` when quote-update timestamps are absent.
4. **C++17 `bsm_pricer_cli.exe` Inputs (Varying Only `--vol`):**
   - `spot`: as-traded unadjusted close $S_d$ (`adjustment=raw`).
   - `expiry`: `(UTC(E*, 16:00 ET) - UTC(d, 16:00 ET)) / (365 * 86400)`.
   - `rate`: continuous $r(d) = \ln(1 + y_{\text{1M}}(d^-))$ from the latest official 1M Treasury par yield dated on or before the previous weekday ($\le 7$ calendar days staleness).
   - `dividend`: $q(d) = \ln(1 + D_{\text{TTM}}(d) / S_d)$ summing cash dividends with `ex_date` $\in (d - 365\text{d}, d]$, normalizing each pre-split cash dividend ($\text{ex\_date} < d_{\text{split}} \le d$) by cumulative split factor $\prod (\text{new\_rate}/\text{old\_rate})$.
   - `vol`: causal `20`-session and `60`-session annualized log-return sample std (`ddof=1`, $\times \sqrt{252}$) on `adjustment=all` closes strictly through prior completed NYSE session $t_{k-1} < d$ (contiguous NYSE window).
5. **Explicit Split & Stock-Dividend Basis Safety (`verify_split_basis`):**
   - Parse both standard split arrays (`forward_splits`, `reverse_splits`, `splits`, `unit_splits`, `stock_splits`) and `stock_dividends` (using `new_rate / old_rate` when present, else `1.0 + float(rate)`, explicitly covering 10-for-1 forward splits enacted as a 9-for-1 stock dividend such as `MSTR` on `2024-08-08` alongside `NVDA` on `2024-06-10`).
   - Keep split-adjusted `adjustment=all` closes strictly for volatility/calibration and as-traded `adjustment=raw` closes strictly for spot/strike/parity basis checks. Verify both individual split ratios and cumulative future split products against `|K* / S_d - 1|` and put–call parity `|S_imp / S_d - 1|` (`BASIS_TOL = 0.10`), flagging and excluding any mismatched date cleanly.

---

## 3. Error Metric, Tie Tolerance & Volatility Buckets

1. **Contract & Paired Ticker-Date Error (bps of spot):**
   $$D_{i,d,j} = 10{,}000 \times \frac{|\text{Price}_{20,i,d,j} - \text{Mid}_{i,d,j}| - |\text{Price}_{60,i,d,j} - \text{Mid}_{i,d,j}|}{S_{i,d}}$$
   Negative $D$ favors `20d`; positive $D$ favors `60d`. For paired ticker-dates where both Call and Put pass quote filters, $D_{i,d} = \frac{1}{2}(D_{i,d,\text{call}} + D_{i,d,\text{put}})$.
2. **Tie Classification (`TIE_EPS_BPS = 1e-9` bps):**
   - `20d` win (`wins_20d`): $D_{i,d} < -10^{-9}$
   - `60d` win (`losses_20d` / `wins_60d`): $D_{i,d} > +10^{-9}$
   - `tie`: $|D_{i,d}| \le 10^{-9}$ (absorbs IEEE-754 parity-zero floating-point noise).
3. **Fixed Trailing 120-Session Volatility Yardstick & Buckets:**
   - Yardstick: causal $\hat{\sigma}_{120}(i, d^-)$ (`ddof=1`, $\times \sqrt{252}$) on `adjustment=all` closes over 121 contiguous NYSE sessions ending strictly at $t_{k-1} < d$.
   - Four fixed buckets:
     - `below_20pct`: $\hat{\sigma}_{120}(i, d^-) < 0.20$
     - `20_to_40pct`: $0.20 \le \hat{\sigma}_{120}(i, d^-) < 0.40$
     - `40_to_60pct`: $0.40 \le \hat{\sigma}_{120}(i, d^-) < 0.60$
     - `at_least_60pct`: $\hat{\sigma}_{120}(i, d^-) \ge 0.60$
4. **Equal-Ticker Weighting & Sparsity Flags Within Bucket:**
   - Within each cohort $\mathcal{C} \in \{\text{additional\_6}, \text{original\_9}, \text{combined\_15}\}$ and bucket $B$, let $\mathcal{I}_{\mathcal{C},B}$ be stocks in $\mathcal{C}$ with $\ge 1$ paired week in bucket $B$. Weight contributing stocks equally: $\bar{D}_{\mathcal{C},B} = \frac{1}{|\mathcal{I}_{\mathcal{C},B}|} \sum_{i \in \mathcal{I}_{\mathcal{C},B}} \bar{D}_{i,B}$. Also report pooled ticker-week mean, contributing stocks $|\mathcal{I}_{\mathcal{C},B}|$, paired ticker-weeks, distinct calendar weeks, max single-ticker week share, dollar & bps MAEs, and `wins_20d / losses_20d / ties`.
   - Flag sparse/concentrated buckets automatically: `no_observations` (`ticker_weeks == 0`), `sparse_stocks(<3)`, `sparse_ticker_weeks(<15)`, `sparse_calendar_weeks(<10)`, `concentrated_single_ticker(>50pct)`, `min_ticker_weeks_below_5`.

---

## 4. Pre-Registered Inference, Hypothesis Tests & Leave-One-Out Influence

1. **Joint Calendar-Week Circular Moving-Block Bootstrap:**
   - `10,000` resamples, `seed = 20260301`, primary block length $L = 6$ calendar weeks on the 96-week master calendar grid; sensitivity $L \in \{2, 4, 6, 8, 12\}$.
   - Whole calendar weeks are resampled jointly across all equities and Call/Put legs, preserving contemporaneous cross-stock correlation and weekly serial dependence.
   - Report point estimate $\hat{\mu}$, 95% percentile CI, bootstrap SE, two-sided centered-null $p$-value, and one-sided directional $p$-value $p_{\text{dir}}(\mu < 0) = \frac{1 + \sum \mathbf{1}\{(\hat{\mu}^{*(b)} - \hat{\mu}) \le \hat{\mu} + 10^{-15}\}}{B_{\text{valid}} + 1}$ (and percentile share $P(\hat{\mu}^* \ge 0)$).
2. **Primary Question (`additional_6` in `60%+`):**
   - Among `additional_6` (`AMD, TSLA, COIN, PLTR, MSTR, MARA`), test $H_1: \bar{D}_{\text{additional\_6}, 60\%+} < 0$ (equal weight per contributing stock). Report alongside `original_9` and `combined_15`.
3. **Secondary Question (Within-Stock `40–60%` to `60%+` Step Contrast):**
   - Across stocks in each cohort observed in **both** `40_to_60pct` ($\ge 1$ week) and `at_least_60pct` ($\ge 1$ week), compute $\Delta D_i = \bar{D}_{i, 60\%+} - \bar{D}_{i, 40\text{--}60\%}$ (negative supports $D$ decreasing as trailing volatility enters `60%+`). Average equally across qualifying stocks with 95% joint week-block bootstrap CI, two-sided $p$, and directional $p(\Delta D < 0)$.
4. **Leave-One-Stock-Out Influence (With 95% Bootstrap CIs):**
   - Recompute **M1C primary within-stock high-vs-low contrast** (`vol_120d >` `2022-03-01..2024-02-29` pre-study median) and **M1C across-stock overall mean $D$** leaving out each of the 9 `original_9` stocks in turn, including 95% joint week-block bootstrap CIs (`L = 6`), CI widths, SEs, and two-sided $p$-values.
   - Recompute **M1D `60%+` equal-weighted mean $D$** (for `additional_6` and `combined_15`, when $\ge 2$ stocks contribute) leaving out each contributing ticker in turn, including 95% bootstrap CIs.
5. **Exploratory Guardrail:**
   - Any threshold or subgroup split chosen after viewing M1D outputs (for instance `60–80%` vs `80%+`) MUST be explicitly tagged `exploratory = true` / **Exploratory (Post-Hoc)** and never presented as pre-registered confirmatory evidence.
