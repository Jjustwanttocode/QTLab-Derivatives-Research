# M1B SPY EOD Option Quotes Study Report

- **Tasks:** `M1B-DATA` (workstream `trading-research`, author `researcher-7`) & `M1B-IMPL` (workstream `shared`, author `builder-4`)
- **Benchmark Label:** **European BSM benchmark for American-style SPY options**
- **Reference Implementation:** `python/qtlab_research/m1b_quotes_study.py` + C++17 `bsm_pricer_cli` (`cpp/src/bsm_cli.cpp`)
- **Chart:** `outputs/m1b/spy_m1b_comparison.png` (git-ignored generated artifact; reproduced by the commands in §8)

> [!NOTE]
> All results below are **ex-post statistics on one ETF (`SPY`) over one period (`2024-03-01..2025-12-12`)** comparing a **European Black–Scholes–Merton (BSM) benchmark** fed with historical close-to-close volatility against **American-style SPY EOD bid/ask quotes of unknown quote-update timestamp**. Large differences between historical-vol BSM values and market quotes reflect variance risk premia, volatility regime shifts, discrete dividend timing, and European-vs-American model differences — **not** tradable mispricing or trading recommendations.

---

## 1. Data Provenance, Schema Audit & Empirical Verification

All raw inputs were acquired at **$0 budget** and cached locally under git-ignored `data/raw/` (manifests: `data/raw/options_dataset_hist/manifest.json` and `data/raw/m1b_data_manifest.json`). Alpaca API credentials were read in memory only from local `.env` and are never logged, printed, or stored in outputs.

### 1.1 Primary Options Archive Provenance (`options-dataset-hist`)

| Field | Verified Value |
| :--- | :--- |
| Repository | `https://github.com/anahatsingh-ui/options-dataset-hist` (MIT preservation mirror of `philippdubach/options-dataset-hist`) |
| Branch / HEAD Commit SHA | `main` / `37f6c456fe1a4775c875673fb8ef907d5cd2fd66` (committed `2026-07-16T06:36:18Z`) |
| License | `MIT` (`© 2025 Philipp D. Dubach`) |
| Storage Layout | Plain git blobs (no Git LFS) under `spy/options_2024.parquet` and `spy/options_2025.parquet` |
| Documented EOD Snapshot Convention | **4:00 PM ET (16:00 ET market close)** daily option chain snapshot (`README.md`, `dataset_description.tex`) |
| Quote Timestamps & Freshness | **Absent** from schema — every output row records `last_quote_time = "unknown"`, `quote_age_seconds = null`, `quote_freshness_status = "unknown"` |

### 1.2 Cached Raw Inputs & SHA-256 Hashes

| Local Path (git-ignored) | Bytes | SHA-256 | Provenance / Notes |
| :--- | --: | :--- | :--- |
| `data/raw/options_dataset_hist/options_2024.parquet` | 56,948,550 | `d9bf7c14b5bfb01cf03bc413773d30eee14026afc377e2daf3d0691a92a0b38d` | `spy/options_2024.parquet` at `37f6c456...` (2,292,800 rows; 253 dates `2024-01-02..2024-12-31`) |
| `data/raw/options_dataset_hist/options_2025.parquet` | 58,216,546 | `77def9302fec018a926b270841a6507bfd69a5e46b3680fbb78267f73efb611e` | `spy/options_2025.parquet` at `37f6c456...` (2,320,196 rows; 238 dates `2025-01-02..2025-12-12`) |
| `data/raw/options_dataset_hist/manifest.json` | 1,779 | `4f3ff9c1234f1d0027b1b0729aadfd85647ef34d0e9cad59f961f16f6fdc6cd6` | GitHub revision, file sizes, and SHA-256 manifest |
| `data/raw/SPY_1Day_sip_adj-raw_2023-11-01_2026-01-05.json` | 70,542 | `511c1a891e0d3f935f7ee083726c4de0a1e53964d889a45f20ec7197db13185d` | Alpaca `/v2/stocks/SPY/bars` (`feed=sip`, `adjustment=raw`, 545 bars; fetched `2026-12-05T13:17:30Z`) |
| `data/raw/SPY_1Day_sip_adj-all_2021-09-01_2026-02-28.json` | 140,652 | `a1e191c680f51373dd3bd4a2ea7137e7416aacc4aab3a7a3bc7bf46522c07de1` | Pre-existing Alpaca `/v2/stocks/SPY/bars` (`feed=sip`, `adjustment=all`, 1,127 bars; fetched `2026-12-04T17:34:39Z`) |
| `data/raw/us_treasury_par_yields_2023_2025.csv` | 59,378 | `443da15d25cbff2182a11841a5f9b4598edeb92f4a5959ce1d670d48d0620825` | Official U.S. Treasury Daily Par Yield Curve (`home.treasury.gov`, 2023–2025 combined; 749 rows `2023-01-03..2025-12-31`, `1 Mo` col 0 nulls, includes `1.5 Month` added in 2025) |
| `data/raw/SPY_cash_dividends_2022_2026.json` | 5,652 | `9a99c4ef50c2cb882f54cfb2e805bc06a4083dd9c59eb09c07cbd0dcf8feec2e` | Alpaca `/v1/corporate-actions` (`symbols=SPY`, `types=cash_dividend`, `start=2022-08-01`, `end=2026-02-15`, 14 events `ex_date 2022-09-16..2025-12-19`; `end` extended past `2026-01-05` because Alpaca filters on `process_date` and `2025-12-19` has `process_date=2026-01-30`) |
| `data/raw/cboe_2023_08_25_spy_441_pair.json` | 7,811 | `903f70c1d129d8e14645fda075436fc96d2bde743c9deed50fdaa95594965159` | Extracted from Cboe DataShop Public Sample #217 (`UnderlyingOptionsEODCalcs_2023-08-25_cgi_or_historical.csv`, archive SHA-256 `981be1aa...`); `15:45 ET` fields strictly separated from EOD fields |

### 1.3 Empirical Schema Audit (`options_2024.parquet` & `options_2025.parquet`)

- **Identical 21-column Arrow schema across 2024 and 2025** (`4,612,996` combined rows, **0 nulls**, **0 duplicate `(date, contract_id)` rows**, **0 crossed quotes `bid > ask`**):
  - String columns: `contract_id`, `symbol`, `expiration` (`YYYY-MM-DD`), `type`, `date` (`YYYY-MM-DD`).
  - Float64 columns: `strike`, `last`, `mark`, `bid`, `ask`, `implied_volatility`, `delta`, `gamma`, `theta`, `vega`, `rho`.
  - Int64 columns: `bid_size`, `ask_size`, `volume`, `open_interest`, `in_the_money`.
- **Contract identifiers & roots:** `type` is lowercase `'call'` (`2,306,498`) / `'put'` (`2,306,498`). Every `contract_id` matches the 18-character compact OCC pattern `^SPY\d{6}[CP]\d{8}$` (e.g., `SPY240102C00402000`) with zero mismatches against `type` or `strike`. **No adjusted or non-standard roots** (`1SPY`, `2SPY`, etc.) appear (`symbol` and OCC root are 100% `'SPY'`).
- **Quote sizes, timestamps & quirks:** `bid_size` and `ask_size` are present (`int64`, non-null; zeros coincide with `bid == 0` / `ask == 0`). **No quote-update timestamp or quote-age column exists**, so quote freshness is explicitly recorded as `"unknown"`. Two vendor-column quirks were observed and bypassed: `mark` is rounded to `$0.01` (`median |mark - (bid+ask)/2| = $0.005`), so the study computes midpoint directly as `0.5 * (bid + ask)`; vendor `in_the_money` is `0` on `4,612,995` of `4,612,996` rows and is never used. Outside the study window, `2024-01-15` (MLK Day) contains 2 stray rows.

### 1.4 Coverage Audit (`2024-03-01..2025-12-31`)

- **NYSE expected sessions** (`qtlab_research.nyse_calendar.expected_sessions`): **461** (matches Alpaca `SPY` `1Day` `adjustment=raw` bars **461 / 461** with 0 missing and 0 unexpected dates).
- **Options archive observed sessions:** **449** (`2024-03-01..2025-12-12`), with **0 interior gaps** and **0 unexpected dates**.
- **Tail truncation (12 missing sessions `> 2025-12-12`):** `2025-12-15`, `2025-12-16`, `2025-12-17`, `2025-12-18`, `2025-12-19`, `2025-12-22`, `2025-12-23`, `2025-12-24`, `2025-12-26`, `2025-12-29`, `2025-12-30`, `2025-12-31`. On the frozen 96-week schedule, this causes exactly **3** scheduled dates (`2025-12-17`, `2025-12-23`, `2025-12-31`) to be logged as `archive_date_missing`.

### 1.5 Underlying Price Basis Verification (`adjustment=raw` vs `adjustment=all`)

Two independent checks confirm that option strikes and prices in `options-dataset-hist` are strictly on the **unadjusted (`adjustment=raw`)** spot basis:

1. **Direct close cross-check:** The source repository's `spy/underlying_prices.parquet` `close` column matches Alpaca `SPY` `1Day` `adjustment=raw` close with **`$0.0000` median and `$0.0000` max absolute difference** across all 449 observed sessions (vs `$11.61` median abs difference against Alpaca `adjustment=all` close).
2. **Empirical put–call parity check:** Across **6,812 liquid ATM SPY pairs** on 364 sessions (`2024-03-01..2025-12-12`, DTE 14–45, $|K - S| \le \$2.50$, volume $\ge 50$, relative spread $\le 5\%$, **no ex-dividend date in `(date, exp]`**), European parity implied spot $S_{\text{imp}} = (C_{\text{mid}} - P_{\text{mid}}) + K e^{-r T}$ yields:
   - vs. Alpaca **`adjustment=raw`** close: median **`+$0.0501` (`+0.90 bps`)**, median abs **`$0.2766` (`4.83 bps`)**, IQR `[−$0.2255, +$0.3459]` (residual scale consistent with SPY ETF options trading 15 minutes past the 16:00 ET equity close until 16:15 ET).
   - vs. Alpaca **`adjustment=all`** close: median **`+$12.0232` (`+208.74 bps`)** (`+$14.13` in 2024, `+$8.56` in 2025 — pure backward dividend-adjustment bias).
   - On **3,259 pre-Dec-2025 liquid ATM pairs with a dividend in `(date, exp]`**, adding $\text{PV}(D)$ gives median **`+$0.2373` (`+4.05 bps`)** vs. raw close.

Accordingly, M1B matches option quotes to **unadjusted (`adjustment=raw`) SPY close $S_d$** while computing trailing close-to-close realized volatility on **dividend-adjusted (`adjustment=all`) SPY closes** so ex-dividend price drops do not inflate realized volatility.

---

## 2. M1A Missing-Session Fix & Invariance Verification

Before running M1B, `qtlab_research.nyse_calendar` and `qtlab_research.volatility_study` were hardened so missing exchange sessions cannot silently shift month-ends or span multi-day gaps inside return windows:

- **`nyse_calendar.py`:** Added scheduled NYSE `13:00 ET` early closes (`nyse_early_closes`, `is_early_close`, `is_full_regular_session` for 2021–2030: July 3 weekday when July 4 is not Saturday, day after Thanksgiving, Dec 24 weekday; `2026-07-03` is properly treated as a full closure, not an early close) plus `last_expected_session_of_month` and `preceding_full_regular_session`.
- **`volatility_study.py`:** `compute_study(..., enforce_calendar=True)` (default `True`) now marks a forecast date ineligible when the bar archive misses the true month-end session (`missing_month_end_session`) or any expected NYSE session inside the 61-close trailing window (`missing_expected_trailing_session`) or 21-close forward window (`missing_expected_forward_session`).
- **Invariance on cached M1A data (`data/raw/SPY_1Day_sip_adj-all_2021-09-01_2026-02-28.json`):** Verified **0 missing expected sessions** and **0 unexpected non-session dates** across all 1,127 bars. Running `compute_study` with `enforce_calendar=True` vs `enforce_calendar=False` produces an **identical forecast table (`table.equals == True`)** and **unchanged M1A metrics**:
  - `N_eligible = 48 / 48` (0 exclusions)
  - `MAE_20d = 4.7161` vol pts, `MAE_60d = 5.6274` vol pts, `MAE_diff (20d − 60d) = −0.9113` vol pts (`t = −1.14`).

---

## 3. Frozen M1B Methodology

All schedule, contract-selection, input-causality, and inference rules were fixed prior to inspection of pricing errors:

1. **Weekly schedule (`2024-03-01..2025-12-31`, 96 weeks):** Every Wednesday; if a Wednesday is an NYSE full holiday or `13:00 ET` early close, shift to the immediately preceding full regular `16:00 ET` session in the same ISO week. Exactly 5 dates shifted: `2024-06-19 → 2024-06-18` (holiday), `2024-07-03 → 2024-07-02` (early close), `2024-12-25 → 2024-12-23` (holiday), `2025-01-01 → 2024-12-31` (holiday), and `2025-12-24 → 2025-12-23` (early close).
2. **Deterministic contract selection (no post-hoc switching):** Restrict to standard `SPY` contracts; among expiries $E$ with calendar DTE $D = (E - d).\text{days} \in [21, 45]$ that have at least one common strike with both a Call and a Put, select $E^*$ minimizing $|D - 30|$ (tie-break 1: $D > 30$; tie-break 2: 3rd-Friday monthly). On $E^*$, select strike $K^*$ minimizing $|K - S_d|$ (tie-break: lower strike). Apply quote-quality filters independently to `Call(E*, K*)` and `Put(E*, K*)`: finite, `bid > 0`, `ask > bid`, `mid >= $0.10`, `(ask - bid)/mid <= 0.25`, and `size >= 1` (`min(bid_size, ask_size)`). If a leg fails, log the exclusion without switching contracts.
3. **Causal C++ BSM inputs (varying ONLY `--vol`):**
   - `spot`: same-session unadjusted close $S_d$ (`adjustment=raw`).
   - `expiry`: exact DST-aware UTC elapsed time $T = (\text{UTC}(E^*, 16{:}00\text{ ET}) - \text{UTC}(d, 16{:}00\text{ ET})) / (365 \times 86{,}400)$.
   - `rate`: continuous $r(d) = \ln(1 + y_{\text{1M}}(d^-))$ using the latest official 1M Treasury par yield dated on or before the previous weekday $\le d - 1$ (max staleness 7 calendar days).
   - `dividend`: continuous $q(d) = \ln(1 + D_{\text{TTM}}(d) / S_d)$ where $D_{\text{TTM}}(d)$ sums SPY cash dividends with `ex_date` strictly in $(d - 365\text{d}, d]$.
   - `vol`: trailing `20`-session and `60`-session close-to-close log-return sample std (`ddof=1`, $\times \sqrt{252}$) on `adjustment=all` closes **strictly through the previous completed session $t_{k-1} < d$** (enforcing 61-session NYSE calendar continuity).
   - Diagnostic flags (never used as pricing inputs): `american_exercise_flag` (`True` on all SPY options), `ex_dividend_in_window_flag` (`ex_date` $\in (d, E^*]$), and `put_early_exercise_bound_flag` (put with European BSM value $< K - S_d$ for either vol).
4. **Spread scoring & date-level inference:** For each valid contract leg $j$ on date $d$, signed mid error $e_{W,d,j} = \text{BSM}(\hat{\sigma}_{W}) - \text{mid}$, `inside_spread` $= \mathbf{1}\{\text{bid} \le \text{BSM} \le \text{ask}\}$, and dollar distance outside spread $= \max(0, \text{bid} - \text{BSM}, \text{BSM} - \text{ask})$ (reported both over all rows and over outside-only rows). Primary comparison uses paired dates where both Call and Put pass filters, forming date-level $D_d = \frac{1}{m_d}\sum_j (|e_{20,d,j}| - |e_{60,d,j}|)$ (negative favors 20d), weighted equally across paired dates, evaluated with a **circular moving-block bootstrap** (`10,000` resamples, `seed=20260301`, primary block length $L = 6$ weeks; sensitivity $L \in \{2, 4, 6, 8, 12\}$) plus a **Newey–West HAC** cross-check ($L - 1$ Bartlett lags) and $N_{\text{eff}} = N \hat{\gamma}_0 / \hat{\omega}_{\text{NW}}$.

---

## 4. Empirical Results (`2024-03-01..2025-12-31` Weekly EOD Panel)

### 4.1 Schedule Accounting (`outputs/m1b/spy_m1b_schedule_log.csv`)

| Category | Count | Details |
| :--- | --: | :--- |
| Scheduled weekly dates | **96** | 91 regular Wednesdays + 5 shifted dates (`2024-06-18`, `2024-07-02`, `2024-12-23`, `2024-12-31`, `2025-12-23`) |
| Valid paired dates (Call + Put) | **92** | 184 contract rows; DTE distribution across all 185 rows: 29d (4), 30d (173), 31d (6), 32d (2) |
| Partial single-leg dates | **1** | `2025-01-29` (`SPY 2025-02-28 $602`): **Call** (`$8.45/$11.77`, rel spread `32.8%`) excluded (`relative_spread_above_25pct`); **Put** (`$8.26/$8.72`, mid `$8.49`) valid (`D = +$0.5230`) |
| Excluded dates (`archive_date_missing`) | **3** | `2025-12-17`, `2025-12-23` (shifted from Dec 24 early close), `2025-12-31` (archive ends `2025-12-12`) |
| Total valid contract rows | **185** | 92 Calls + 93 Puts (`last_quote_time = "unknown"` on 185/185; `american_exercise_flag = True` on 185/185; `ex_dividend_in_window_flag = True` on 72/185; `put_early_exercise_bound_flag = False` on 185/185) |

### 4.2 Per-Estimator Pricing Accuracy (`outputs/m1b/summary_metrics.json`)

| Slice | Estimator | $n$ | Bias (`$/sh`) | MAE (`$/sh`) | MAE (bps of spot) | Inside Spread (%) | Mean Dist Outside — All (`$/sh`) | Mean Dist Outside — Outside Only (`$/sh`, $n_{\text{out}}$) |
| :--- | :--- | --: | --: | --: | --: | --: | --: | --: |
| **Overall (all valid legs)** | **20d** | 185 | −0.2869 | 2.7777 | 48.07 | 1.62% | 2.7146 | 2.7593 (182) |
| **Overall (all valid legs)** | **60d** | 185 | +0.3164 | **2.6481** | **44.70** | **3.78%** | **2.5906** | **2.6925** (178) |
| Paired dates only | 20d | 184 | −0.2944 | 2.7869 | 48.24 | 1.63% | 2.7247 | 2.7698 (181) |
| Paired dates only | 60d | 184 | +0.3151 | 2.6595 | 44.90 | 3.80% | 2.6029 | 2.7059 (177) |
| **Calls** | 20d | 92 | −0.3774 | 2.8189 | 48.67 | 2.17% | 2.7532 | 2.8144 (90) |
| **Calls** | 60d | 92 | +0.2321 | 2.7035 | 45.58 | 3.26% | 2.6477 | 2.7369 (89) |
| **Puts** | 20d | 93 | −0.1974 | 2.7369 | 47.48 | 1.08% | 2.6764 | 2.7055 (92) |
| **Puts** | 60d | 93 | +0.3999 | 2.5933 | 43.84 | 4.30% | 2.5342 | 2.6481 (89) |

*Calendar-year diagnostic breakdown (from `outputs/m1b/spy_m1b_contract_results.csv`):*

| Year | Rows (Dates) | 20d Bias / Median Err (`$/sh`) | 20d MAE (`$/sh`) | 20d Inside | 60d Bias / Median Err (`$/sh`) | 60d MAE (`$/sh`) | 60d Inside |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| **2024** | 88 (44) | −0.9131 / −0.7964 | 2.0695 | 0.00% | −0.6855 / −0.3216 | **1.2036** | 5.68% |
| **2025** | 97 (49) | +0.2811 / −0.9370 | **3.4202** | 3.09% | +1.2254 / −0.6874 | 3.9586 | 2.06% |

### 4.3 Primary Paired Comparison & Block-Length Sensitivity ($N = 92$ Paired Dates)

- **Equal-date-weighted mean difference** $\bar{D} = \frac{1}{92}\sum_d D_d$: **`+$0.1274 / share`** (median `+$0.2639`, sample SD `$4.1532`, range `[−$11.7389, +$12.5508]`; `20d` better on **36** dates, `60d` better on **55** dates, exact tie on **1** date `2025-02-05`).
- **Primary inference ($L = 6$ weeks, circular moving-block bootstrap, 10,000 resamples, `seed=20260301`):**
  - 95% CI: **`[−$1.4915, +$1.4199]`** (bootstrap SE `$0.7426`), two-sided bootstrap **`p = 0.8662`**.
  - Newey–West HAC cross-check (`5` Bartlett lags): SE **`$0.7509`**, **`t = +0.1697`**, normal **`p = 0.8653`**, variance-inflation effective sample size **`N_eff = 30.26`** (note: $N_{\text{eff}} = N \hat{\gamma}_0 / \hat{\omega}_{\text{NW}}$ measures autocorrelation-induced variance inflation, not a count of independent weeks).
- **Single-leg sensitivity:** On the single non-paired date (`2025-01-29`, Put only), $D = +\$0.5230$; pooling all 185 rows gives overall MAE difference `$2.7777 − $2.6481 = +$0.1295/sh`, leaving conclusions unchanged.

| Block Length $L$ (weeks) | Bootstrap SE (`$/sh`) | Bootstrap 95% CI (`$/sh`) | Bootstrap Two-Sided $p$ | NW Lags ($L-1$) | NW SE (`$/sh`) | NW $t$-stat | NW Normal $p$ | $N_{\text{eff}}$ |
| --: | --: | :---: | --: | --: | --: | --: | --: | --: |
| 2 | 0.5717 | `[−1.0166, +1.2159]` | 0.8144 | 1 | 0.5754 | +0.2214 | 0.8248 | 51.52 |
| 4 | 0.7156 | `[−1.3447, +1.4646]` | 0.8591 | 3 | 0.7144 | +0.1783 | 0.8584 | 33.43 |
| **6 (primary)** | **0.7426** | **`[−1.4915, +1.4199]`** | **0.8662** | **5** | **0.7509** | **+0.1697** | **0.8653** | **30.26** |
| 8 | 0.7319 | `[−1.4720, +1.3551]` | 0.8720 | 7 | 0.7387 | +0.1725 | 0.8631 | 31.27 |
| 12 | 0.6652 | `[−1.3045, +1.2668]` | 0.8499 | 11 | 0.6581 | +0.1936 | 0.8465 | 39.39 |

Across every tested block length ($L \in \{2, 4, 6, 8, 12\}$), both circular-block bootstrap and Newey–West HAC yield $p \in [0.81, 0.87]$ and wide confidence intervals straddling zero.

---

## 5. Worked Dollar Contract Example (`2024-03-06` SPY Call)

Taken directly from `outputs/m1b/spy_m1b_contract_results.csv` (matching `outputs/m1b/summary_metrics.json["worked_example"]`) for the first scheduled date, **`2024-03-06`**, contract **`SPY240405C00510000`** (`SPY 2024-04-05 $510.00 Call`):

### 5.1 Fixed Causal Inputs

| Input | Value | Exact Formula / Source |
| :--- | :--- | :--- |
| Quote date $d$ / Expiry $E^*$ | `2024-03-06` / `2024-04-05` | Calendar DTE $= 30$ days (exact match to 30d target) |
| Time to expiry $T$ | `0.08207763` yr (`719 / 8760`) | `(UTC(2024-04-05 16:00 EDT) − UTC(2024-03-06 16:00 EST)) / (365 × 86400)` — 719 h due to US DST spring-forward on `2024-03-10` |
| Underlying spot $S_d$ / Strike $K^*$ | `$509.75` / `$510.00` | Alpaca `SPY` `1Day` `adjustment=raw` close on `2024-03-06`; nearest common strike |
| Risk-free rate $r(d)$ | `0.05354077` (`5.3541%`) | $\ln(1 + 0.0550)$ from lagged `2024-03-05` official 1M Treasury par yield `5.50%` |
| Continuous dividend yield $q(d)$ | `0.01292990` (`1.2930%`) | $\ln(1 + 6.633813 / 509.75)$ from 4 trailing SPY cash dividends (`ex_date` in `(2023-03-06, 2024-03-06]`) |
| Causal trailing vol $\hat{\sigma}_{20}$ / $\hat{\sigma}_{60}$ | `0.12006461` (`12.01%`) / `0.11144912` (`11.14%`) | `adjustment=all` log returns strictly through previous completed session `2024-03-05` |
| Observed EOD quote (`options_dataset_hist`) | Bid `$7.54`, Ask `$7.57`, Mid **`$7.5550`** | Spread `$0.03` (`0.397%` of mid), `min(bid_size, ask_size) = 94`, `last_quote_time = "unknown"` |
| Flags | `american_exercise=True`, `ex_dividend_in_window=True` (`2024-03-15`), `put_early_exercise_bound=False` | Diagnostic flags only |

### 5.2 Step-by-Step Dollar Scoring

| Quantity | 20d Vol (`12.0065%`) | 60d Vol (`11.1449%`) | Arithmetic Check |
| :--- | --: | --: | :--- |
| C++ `bsm_pricer_cli` Call price | **`$7.724040`** | **`$7.225243`** | Only `--vol` varied between the two CLI calls |
| Signed mid error (`model − $7.5550`) | **`+$0.169040`** | **`−$0.329757`** | `$7.724040 − $7.5550 = +$0.169040`; `$7.225243 − $7.5550 = −$0.329757` |
| Absolute mid error $\|e\|$ | `$0.169040` | `$0.329757` | `20d` closer to market mid by `$0.160717/sh` |
| Inside `[$7.54, $7.57]` spread? | **`False`** | **`False`** | `$7.724040 > $7.57` (above ask); `$7.225243 < $7.54` (below bid) |
| Dollars outside spread | **`$0.154040`** | **`$0.314757`** | `$7.724040 − $7.57 = $0.154040`; `$7.54 − $7.225243 = $0.314757` |
| Leg difference $\|e_{20}\| - \|e_{60}\|$ | — | — | **`−$0.160717 / share`** (negative favors 20d) |

*(For completeness, the paired put `SPY240405P00510000` on `2024-03-06` quoted `$6.84/$6.87`, mid `$6.8550`, against BSM `$6.278451` [20d, error `−$0.576549`, outside `$0.561549`] and `$5.779654` [60d, error `−$1.075346`, outside `$1.060346`], giving put leg difference `−$0.498797/sh` and date-level paired $D_{2024\text{-}03\text{-}06} = \frac{1}{2}(-0.160717 - 0.498797) = -\$0.329757/\text{sh}$. Notice the Call − Put signed error gap is `+$0.7456/sh` because SPY went ex-dividend `$1.5949` on `2024-03-15`, inside the 30-day window.)*

---

## 6. Separate Intraday Example: August 25, 2023 Cboe `15:45 ET`

> [!IMPORTANT]
> This single-date example (`outputs/m1b/cboe_2023_08_25_1545_example.json`) uses **Cboe `15:45 ET` synchronized intraday quotes** from Public Sample #217 (`UnderlyingOptionsEODCalcs_2023-08-25_cgi_or_historical.csv`) and is **strictly NOT pooled** (`pooled_with_eod = false`) with the 2024–2025 `16:00 ET` EOD panel or metrics.

- **Contract & synchronized inputs (`2023-08-25 15:45 ET`):** `SPY 2023-09-22 $441.00` Call & Put (28 calendar DTE, $T = 0.07674087\text{ yr}$), `active_underlying_price_1545` $= \$440.79$, lagged 1M Treasury $y_{\text{1M}} = 5.55\%$ ($r = 0.05401459$), TTM cash dividend `$6.522369` ($q = 0.01468859$), causal trailing vols through `2023-08-24`: $\hat{\sigma}_{20} = 11.8445\%$, $\hat{\sigma}_{60} = 10.5625\%$.
- **Cboe archive note:** All 15:45 option quotes and `active_underlying_price_1545 = $440.79` are identical across `cgi_or_historical.csv` and `no_cgi_subscription.csv` in the Cboe sample zip; only 6 vendor-calc / EOD-underlying fields differ slightly (e.g., vendor `implied_volatility_1545` is `0.1315/0.1315` in `cgi_or_historical.csv` vs `0.1313/0.1316` in `no_cgi_subscription.csv`).

| Leg | Bid / Ask (`15:45 ET`) | Mid (`$/sh`) | BSM 20d (`$/sh`) | Error 20d (`$/sh`) | Outside 20d (`$/sh`) | BSM 60d (`$/sh`) | Error 60d (`$/sh`) | Outside 60d (`$/sh`) |
| :--- | :---: | --: | --: | --: | --: | --: | --: | --: |
| **Call** | `$6.63 / $6.67` | `6.6500` | `6.3319` | `−0.3181` | `0.2981` | `5.7111` | `−0.9389` | `0.9189` |
| **Put** | `$6.47 / $6.50` | `6.4850` | `5.2143` | `−1.2707` | `1.2557` | `4.5935` | `−1.8915` | `1.8765` |

Both estimators underprice both legs (trailing vols `11.84%` / `10.56%` sit below Cboe's `13.15%` 15:45 implied vol — a clean single-date illustration of the variance risk premium), and the Call − Put error gap (`+$0.9526/sh`) again mirrors the upcoming `2023-09-15` SPY quarterly ex-dividend (`$1.5832`) inside `(2023-08-25, 2023-09-22]` versus continuous TTM yield `q`.

---

## 7. Economic & Statistical Interpretation and Limitations

1. **No statistically distinguishable difference between 20d and 60d historical volatility in SPY ATM option pricing.** Over 92 paired weekly dates, the 60d window has a marginally lower pooled MAE (`$2.6481` vs `$2.7777` per share; `44.70` vs `48.07` bps of spot) and a slightly higher inside-spread rate (`3.78%` vs `1.62%`), with equal-date-weighted $\bar{D} = +\$0.1274/\text{sh}$. However, the 95% circular-block bootstrap CI `[−$1.4915, +$1.4199]` (`p = 0.8662`, $L=6$; Newey–West `p = 0.8653`) spans more than `±$1.40/sh` on both sides of zero across every block length ($L \in \{2,4,6,8,12\}$). The data **do not** support preferring either historical window over the other.
2. **Regime-shift whipsaw drives huge serial dependence (`N_eff = 30.3`) and year-to-year flips.** As shown in `outputs/m1b/spy_m1b_comparison.png`, two opposite episodes during the April–June 2025 tariff volatility shock nearly cancel in the sample mean while dominating variance:
   - *Initial shock (`2025-04-16..2025-05-07`):* `20d` trailing vol spikes above `51%–53%` while implied vol is already mean-reverting, causing `20d` BSM to overshoot market mid by up to `+$19.78/sh` (`2025-04-30`, $\hat{\sigma}_{20} = 53.3\%$ vs $\hat{\sigma}_{60} = 33.4\%$, $D = +\$12.55/\text{sh}$ favoring `60d`, alongside 3 adjacent weeks of `+$7.08` to `+$11.97`).
   - *Post-shock "ghost effect" (`2025-05-21..2025-06-25`):* `20d` vol drops back to `12%–17%` while `60d` stays pinned at `32.6%–34.2%` until the April returns roll out, causing `60d` BSM to overshoot by `+$10.76` to `+$12.96/sh` for six consecutive weeks ($D$ between `−$8.87` and `−$11.74/sh` favoring `20d`).
   - In calmer 2024 (including the smaller Aug 2024 Yen-carry spike, $D = +\$4.86$ on `2024-08-21`), `60d` led clearly (`MAE $1.20` vs `$2.07`); in volatile 2025, `20d` had lower MAE (`$3.42` vs `$3.96`).
3. **Variance Risk Premium (VRP) & tight SPY spreads explain the low inside-spread rate.** Although the 2025 vol-spike overshoots lift *mean* signed errors near zero (`−$0.2869` for 20d, `+$0.3164` for 60d), **median signed errors are clearly negative (`−$0.8930` for 20d, `−$0.3666` for 60d)** and **63.8% (20d) / 61.1% (60d)** of all 185 observations lie below market mid. Because ATM SPY spreads are very tight (median `$0.06`, mean `$0.141`) relative to historical-vol pricing errors (`~$2.65–$2.78`), historical-vol BSM rarely falls inside the bid–ask spread (`1.62%` / `3.78%`).
4. **Discrete quarterly dividends vs. continuous yield $q$ create a clean Call–Put parity signature.** Across the 92 paired dates, `err_call − err_put` (which is invariant to $\sigma$ by put–call parity) averages **`−$0.8263/sh`** (median `−$0.8109`) on the **56** pairs with **no** ex-dividend in $(d, E^*]$ (where continuous $q$ subtracts dividend carry that does not occur) and flips to **`+$0.8611/sh`** (median `+$0.9879`) on the **36** pairs **containing** a quarterly ex-dividend (where continuous $q$ spreads a ~$1.60–$1.99 lump dividend over 12 months instead of 30 days). This is a textbook, un-tuned consequence of the fixed continuous-$q$ European BSM benchmark.
5. **Key limitations:**
   - **European benchmark on American options:** `american_exercise_flag = True` on all 185 rows (though `put_early_exercise_bound_flag = False` on all 185 ATM rows); early-exercise premia (especially for calls just before ex-dividend and deep ITM puts) are unmodeled in M1B and belong to the American Binomial Tree milestone.
   - **EOD quote timestamp & close-time microstructure:** `options-dataset-hist` lacks quote timestamps (`quote_freshness_status = "unknown"`), and SPY options trade until `16:15 ET` whereas SPY equity closes at `16:00 ET` (our parity audit found `4.83 bps` median abs spot discrepancy, far smaller than the `45–48 bps` historical-vol pricing MAE, but still non-zero).
   - **Archive tail truncation & scope:** The public archive ends `2025-12-12` (3 missing tail weeks), covers one ETF (`SPY`) near ATM (`~30 DTE`), and evaluates simple close-to-close rolling volatility (not EWMA, range-based, or implied volatility). `--fetch` is unit-tested with fake HTTP and does not re-download the Cboe sample; `--offline-fixture` uses synthetic data (`source="offline_fixture"`) and is never reported here.

---

## 8. Reproducibility (Windows PowerShell)

All commands match [README.md](../README.md) §4 and run from the repository root (requires `build\Release\bsm_pricer_cli.exe` and `pyarrow` in `.venv`):

```powershell
$env:PYTHONPATH = "$PWD\python"

# 1. Reproduce full M1B real-data results from local data\raw\ cache (no network)
.\.venv\Scripts\python.exe -m qtlab_research.m1b_quotes_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1b

# 2. Run completely offline on a local options file (.parquet or .csv, or directory) + cached auxiliary inputs
.\.venv\Scripts\python.exe -m qtlab_research.m1b_quotes_study --options-path .\data\raw\options_dataset_hist --data-dir .\data\raw --output-dir .\outputs\m1b

# 3. Synthetic committed offline fixture (writes outputs\m1b_offline\, labelled source="offline_fixture")
.\.venv\Scripts\python.exe -m qtlab_research.m1b_quotes_study --offline-fixture
```

Generated artifacts in git-ignored `outputs/m1b/`:
- `outputs/m1b/summary_metrics.json` — provenance hashes, schedule counts, overall & Call/Put metrics, bootstrap CI/sensitivity, Newey–West HAC, `N_eff`, and worked dollar record.
- `outputs/m1b/spy_m1b_contract_results.csv` — all 185 scored contract rows with both 20d and 60d C++ BSM prices, errors, spread metrics, and diagnostic flags.
- `outputs/m1b/spy_m1b_schedule_log.csv` — complete 96-week audit log including holiday/early-close shifts, quote filter outcomes, and 3 `archive_date_missing` rows.
- `outputs/m1b/cboe_2023_08_25_1545_example.json` — separate unpooled August 25, 2023 `15:45 ET` Cboe example.
- `outputs/m1b/spy_m1b_comparison.png` — three-panel diagnostic chart (signed errors over time, MAE comparison overall/Calls/Puts, and date-level $D_d$ with 95% block-bootstrap CI band).
