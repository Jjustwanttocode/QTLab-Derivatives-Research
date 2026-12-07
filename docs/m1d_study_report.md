# M1D Extreme-Volatility Extension Study Report (2024–2025)

- **Tasks:** `M1D-DATA` (extension data sourcing, split/basis verification, report & readable PDF; workstream `trading-research`, author `researcher-9`), `M1D-IMPL` (16-ticker cohort/bucket/step-contrast/leave-one-out pipeline & tests; workstream `shared`, author `builder-7`), governed by pre-analysis frozen spec [docs/m1d_spec.md](../docs/m1d_spec.md)
- **Benchmark Label:** **European BSM benchmark for American-style equity/ETF options**
- **Reference Implementation:** `python/qtlab_research/m1d_extreme_vol_study.py` + `python/qtlab_research/m1d_data.py` + C++17 `bsm_pricer_cli` (`cpp/src/bsm_cli.cpp`)
- **Charts:** `outputs/m1d/m1d_bucket_comparison.png` and `outputs/m1d/m1d_leave_one_out.png` (git-ignored generated artifacts; reproduced by the command in §10 and embedded in [docs/reports/2026-12-07_m1d_extreme_volatility_option_pricing_report.pdf](reports/2026-12-07_m1d_extreme_volatility_option_pricing_report.pdf))
- **Regression & Engine Verification:** `test_bsm.exe` (`1,749/1,749` passed); `M1B` `SPY` reference regression (`185/185` rows, `max_abs_diff = 0.0`, status `match`); `M1C` `original_9 + SPY` regression (`1,559/1,559` rows across all 10 tickers, `max_abs_diff = 0.0`, status `match`)
- **Roadmap Status:** `M2` remains **paused** pending Lead/user review of M1D.

> [!NOTE]
> All results below are **ex-post benchmark statistics across 15 single-name U.S. equities** (`original_9` retained from M1C + `additional_6` high-volatility extension cohort, with `SPY` kept strictly separate as a regression reference) over **2024-03-01..2025-12-31**, comparing a **European Black–Scholes–Merton (BSM) benchmark** fed with causal historical close-to-close volatility (`20d` vs. `60d`) against **American-style EOD option bid/ask quotes of unknown quote-update timestamp and absent quote sizes**. Differences between historical-volatility BSM prices and market midpoints reflect variance risk premia, scheduled earnings implied-volatility cycles, volatility regime transitions, discrete dividend timing, and European-vs.-American exercise structure — **not** tradable mispricing or trading recommendations.

---

## 1. Executive Summary: Plain-English Answers

> [!IMPORTANT]
> **Bottom line — 60-day historical volatility remains our preferred baseline even among extreme-volatility equities.** Extending M1C with six high-volatility stocks (`AMD`, `TSLA`, `COIN`, `PLTR`, `MSTR`, `MARA`; 5 covered in DoltHub, `MSTR` absent `0/96`) **did not replicate `NVDA`'s `-45.56 bps` extreme-volatility result**. Although the headline equal-stock-weight mean in the `>= 60%` bucket for `additional_6` is slightly negative (**`-11.95 bps`**, `95% CI [-61.56, +42.62]`, two-sided `p = 0.650`, directional `p = 0.264`), that negative sign is driven **entirely by just 3 paired weeks of `AMD`** (`-149.61 bps`, flagged `min_ticker_weeks_below_5`). Every extension stock with substantial `>= 60%` coverage — **`TSLA` (`+24.69 bps`, 59 wks), `COIN` (`+4.59 bps`, 29 wks), `PLTR` (`+31.27 bps`, 41 wks), and `MARA` (`+29.29 bps`, 71 wks)** — favored **`60d`** on average. Dropping `AMD`'s 3 weeks flips `additional_6` `>= 60%` by `+34.41 bps` to **`+22.46 bps`** (`[-13.66, +58.01]`), and the pooled `additional_6` `>= 60%` mean across all `203` paired ticker-weeks is **`+22.18 bps`** (`60d` won `117` weeks vs. `83` for `20d` and `3` ties; lower dollar and bps MAE for `60d`).

### 1.1 Did volatile extension stocks replicate `NVDA`? (Primary Question: `additional_6` in `>= 60%`)
- **No.** In M1C, `NVDA` was the lone equity to reach trailing 120-session volatility $\hat{\sigma}_{120} \ge 60\%$, where it posted `-45.56 bps` (`19` paired weeks, `12` wins for `20d` vs. `7` for `60d`, `95% CI [-135.27, +88.47]`). M1D tested whether that exploratory pattern generalized to six independent high-volatility equities exposed to the same 2024–2025 market calendar (`additional_6`: `AMD`, `TSLA`, `COIN`, `PLTR`, `MSTR`, `MARA`).
- Across the **5 covered extension stocks** (`203` paired ticker-weeks across `77` distinct calendar weeks; `MSTR` has `0/96` rows in DoltHub), the pre-registered equal-stock-weight mean in `>= 60%` is **`-11.95 bps`** (`95% CI [-61.56, +42.62]`, bootstrap SE `26.37 bps`, two-sided **`p = 0.650`**, directional **`p(mu < 0) = 0.264`** at primary block length `L = 6`). The confidence interval spans more than `104 bps` and comfortably includes zero across every block length `L in {2, 4, 6, 8, 12}` (`p_two_sided` in `[0.632, 0.661]`).
- **Why the equal-weight mean is negative while 4 of 5 stocks and 200 of 203 weeks favor `60d`:** `AMD` crossed $\hat{\sigma}_{120} \ge 60\%$ on only **3 weeks** (late Nov–Dec 2025, right during a post-spike volatility cooldown), posting `-149.61 bps` (including `-323.88 bps` on `2025-12-23`). Equal-ticker weighting gives `AMD`'s 3 weeks the exact same 20% weight as `MARA`'s 71 weeks (`+29.29 bps`) or `TSLA`'s 59 weeks (`+24.69 bps`). Excluding `AMD`, the remaining 4 extension stocks average **`+22.46 bps`** (`[-13.66, +58.01]`, `p = 0.219`, `p_dir = 0.889`). Pooled across all `203` extension ticker-weeks, `mean_D_pooled = +22.18 bps` (`MAE_60d = $2.52 / 147.87 bps` vs. `MAE_20d = $2.72 / 170.05 bps`).
- Across **`combined_15`** (`6` contributing stocks including `NVDA`, `222` paired ticker-weeks), the equal-weight mean is **`-17.55 bps`** (`[-64.05, +36.63]`, `p = 0.499`, `p_dir = 0.199`), while the pooled mean is **`+16.38 bps`** (`95` wins for `20d`, `124` for `60d`, `3` ties; `MAE_60d = $2.53 / 152.42 bps` vs. `MAE_20d = $2.65 / 168.80 bps`), and omitting `AMD` flips `combined_15` to **`+8.86 bps`** (`[-30.46, +55.40]`).

### 1.2 Within the same stock, does entering `>= 60%` from `40–60%` shift errors toward `20d`? (Secondary Step Contrast)
- **Partially in direction, but fragile and still positive for `60d` inside `>= 60%` on well-covered names.** Among stocks observed in **both** `40–60%` and `>= 60%`:
  - **`additional_6`** (`4` stocks: `AMD`, `TSLA`, `COIN`, `PLTR`; `MARA` excluded because all `71` of its paired weeks were `>= 60%`): equal-weighted step $\Delta D = \bar{D}_{60\%+} - \bar{D}_{40\text{--}60\%} = \mathbf{-56.03\text{ bps}}$ (`+33.76` $\to$ `-22.26 bps`, `95% CI [-130.33, -7.15]`, two-sided **`p = 0.0917`**, directional **`p = 0.0751`** at `L = 6`).
  - **`combined_15`** (`5` stocks: `NVDA`, `AMD`, `TSLA`, `COIN`, `PLTR`): equal-weighted step $\Delta D = \mathbf{-60.74\text{ bps}}$ (`+33.81` $\to$ `-26.92 bps`, `95% CI [-124.17, -7.39]`, two-sided **`p = 0.0466`**, directional **`p = 0.0307`** at `L = 6`; weakens above `0.05` at longer blocks: two-sided `p = 0.0586` at `L = 8` and `p = 0.0796` at `L = 12`, where the 95% CI `[-133.07, +0.69]` crosses zero).
- **Crucial practical interpretation:** A negative step contrast does **not** mean `20d` beats `60d` above `60%` volatility. In **`PLTR`** (`+108.45` $\to$ `+31.27 bps`, $\Delta = -77.18$) and **`TSLA`** (`+34.93` $\to$ `+24.69 bps`, $\Delta = -10.24$), `60d` **still beats `20d`** inside `>= 60%` — its margin simply narrows from an unusually large `40–60%` advantage. Meanwhile, `COIN` moved in the **opposite** direction (`-23.94` [1 week!] $\to$ `+4.59 bps`, $\Delta = +28.54$), and the largest contributor to the negative step is again **`AMD`'s 3-week `>= 60%` sample** (`+15.62` [88 wks] $\to$ `-149.61` [3 wks], $\Delta = -165.23$ bps).

### 1.3 How sensitive are M1C and M1D `>= 60%` conclusions to leaving out any single stock?
- **M1C overall `60d` advantage (`original_9`):** Completely robust. Full 9-stock equal-weight mean is **`+15.21 bps`** (`95% CI [+4.54, +25.24]`, `p = 0.0061`). Leaving out **any** single stock keeps the estimate between **`+13.94` and `+16.13 bps`** with every 95% CI strictly above zero and every `p <= 0.022`; dropping `NVDA` strengthens it to **`+16.13 bps`** (`[+7.14, +24.54]`, `p = 0.0008`).
- **M1C primary high-minus-low contrast (`original_9`, 8 qualifying stocks):** Full contrast is **`-0.45 bps`** (`[-32.44, +33.83]`, `p = 0.979`, CI width `66.27 bps`). Leaving out **`NVDA`** produces the largest shift (`+9.06 bps`), moving the contrast to **`+8.62 bps`** (`[-17.69, +33.06]`, `p = 0.501`, CI width shrinking 23% to `50.75 bps`), while leaving out **`AAPL`** shrinks CI width 28% to `47.44 bps` (`-0.04 bps`, `[-21.30, +26.14]`). None of the 9 leave-one-out subsets yields a statistically significant shift toward `20d`.
- **M1D `>= 60%` bucket (`additional_6` & `combined_15`):** Dominated by **`AMD`'s 3 weeks**. Dropping `AMD` shifts `additional_6` by **`+34.41 bps`** (`-11.95` $\to$ **`+22.46 bps`**, `[-13.66, +58.01]`, CI width shrinking 31% from `104.17` to `71.67 bps`) and shifts `combined_15` by **`+26.41 bps`** (`-17.55` $\to$ **`+8.86 bps`**, `[-30.46, +55.40]`). Dropping any other stock (`TSLA`, `COIN`, `PLTR`, `MARA`, or `NVDA`) changes the estimate by `-10.80` to `+5.60 bps` and leaves every 95% CI spanning zero.

---

## 2. Data Provenance, Source Audit & 16-Ticker Coverage

All M1D extension inputs were acquired at **$0 cash budget** and cached locally under git-ignored `data/raw/m1d/` (full file-level SHA-256 inventory and per-ticker basis audits in `data/raw/m1d/manifest.json`, `18` cached files; all `52` loaded input files across `data/raw/`, `data/raw/m1c/`, and `data/raw/m1d/` are SHA-256 hashed in `outputs/m1d/summary_metrics.json`). Alpaca API credentials were loaded in memory from local `.env` and never logged, printed, or persisted.

### 2.1 Source Audit & Entitlement Verification

| Input Layer | Source / Endpoint | Revision / Provenance | License / Entitlement | Key Audit Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Extension EOD Option Chains (`additional_6`)** | DoltHub `post-no-preference/options` (`option_chain` via HTTP SQL API `.../master`) | HEAD verified identical before & after fetch: **`57nc856if0ef7qlf3lq99nd7pk7ncf9u`**; latest `option_chain` commit **`9bqluc838f07vfqbsg1onlhnr0ip8p1o`** (exact same snapshot as M1C) | **CC BY-SA 4.0** | Queried per `(act_symbol, date)` across all 96 scheduled weekly dates (`21–45` calendar DTE) for `AMD, TSLA, COIN, PLTR, MSTR, MARA`. Asserted `fetched_rows == COUNT(*)` on every single query (`360/360` date queries passed; **`19,146` rows total**, `0` duplicates, `0` crossed quotes). **`MSTR` has `0` rows** across all 96 scheduled dates even across any DTE — no empty/fake parquet written. Schema omits quote sizes (`quote_size_present = False`) and quote timestamps (`last_quote_time = "unknown"`, `quote_age_seconds = null`, `quote_freshness_status = "unknown"`). |
| **Alpaca Options Entitlement Check** | `https://data.alpaca.markets/v1beta1/options/quotes/latest?symbols=AMD250117C00120000&feed=opra` | Checked `2026-12-07` | **HTTP 403** (`{"message":"OPRA agreement is not signed"}`) | Confirmed OPRA historical option quotes remain unavailable on this account; trade-only option bars and synthetic `feed=indicative` quotes were **strictly rejected**. |
| **Underlying Daily Bars (`raw` & `all`)** | Alpaca `/v2/stocks/{symbol}/bars` (`timeframe=1Day`, `feed=sip`) | `adj-raw`: `2023-11-01..2026-01-05` (`545` sessions/stock); `adj-all`: `2021-09-01..2026-01-05` (`1,090` sessions/stock) | Existing Alpaca SIP account | All 6 extension stocks IPO'd prior to `2021-09-01` (`AMD`, `TSLA`, `COIN` Apr 2021, `PLTR` Sep 2020, `MSTR`, `MARA`). Verified **`0` missing expected NYSE sessions**, `0` duplicates, and `0` non-positive/NaN closes across all 6 tickers in both `adj-raw` and `adj-all`. |
| **Extension Corporate Actions** | Alpaca `/v1/corporate-actions` (`cash_dividend, forward_split, reverse_split, unit_split, stock_dividend, spin_off`) | `2021-09-01..2026-02-15` (`data/raw/m1d/corporate_actions_m1d_2021_2026.json`, SHA-256 `16605f52...`) | Existing Alpaca account | Returned **`2` forward splits** (`MSTR` 10-for-1 `ex_date=2024-08-08`; `TSLA` 3-for-1 `ex_date=2022-08-25`) and **`1` cash dividend** (`MSTR` `$0.335`, `ex_date=2025-05-21`); `0` `stock_dividends`, `reverse_splits`, `unit_splits`, or `spin_offs`. |
| **Retained M1C (`original_9`), Treasury & `SPY`** | Reused verbatim from `data/raw/m1c/` and `data/raw/` | See `data/raw/m1c/manifest.json` & `data/raw/m1b_data_manifest.json` | CC BY-SA 4.0 / Public Domain / MIT | Verified exact `0.0` maximum numerical difference against both `outputs/m1b/spy_m1b_contract_results.csv` (`185/185` rows) and `outputs/m1c/m1c_contract_results.csv` (`1,559/1,559` rows). |

### 2.2 Complete 16-Ticker Coverage & Provenance Table (`outputs/m1d/m1d_coverage_table.csv`)

Schedule: **96 weekly dates** (`2024-03-06..2025-12-31`, every Wednesday; 5 holiday/13:00 ET early-close Wednesdays shifted to the preceding full session). All 16 tickers remain permanently visible in M1D outputs; `SPY` is excluded from all equity cohorts.

| Ticker | Cohort / Group | Archive Dates (of 96) | First – Last Valid Quote Date | Paired Dates (Call+Put) | Single-Leg | Excluded (Archive / Cache / Filters) | Valid Legs | Paired Cov. (%) | Loaded Rows (21–45 DTE) | Med. Valid Mid (`$`) | Med. Rel. Spread (%) | Pre-Study $m_i$ (503 sess.) | Basis Flagged |
| :--- | :--- | --: | :---: | --: | --: | :---: | --: | --: | --: | --: | --: | --: | --: |
| **NVDA** | `original_9` / Tech | 92 | `2024-03-06` – `2025-12-31` | 88 | 4 | 4 (4 / 0 / 0) | 180 | 91.67% | 5,304 | $7.89 | 1.76% | 58.44% | 0 |
| **MSFT** | `original_9` / Tech | 92 | `2024-03-06` – `2025-12-31` | 80 | 11 | 5 (4 / 0 / 1) | 171 | 83.33% | 5,798 | $11.75 | 4.36% | 31.80% | 0 |
| **AAPL** | `original_9` / Tech | 92 | `2024-03-06` – `2025-12-31` | 91 | 1 | 4 (4 / 0 / 0) | 183 | 94.79% | 5,388 | $6.40 | 2.99% | 29.04% | 0 |
| **PG** | `original_9` / Staples | 92 | `2024-03-06` – `2025-12-31` | 50 | 29 | 17 (4 / 0 / 13) | 129 | 52.08% | 4,400 | $3.08 | 10.31% | 17.58% | 0 |
| **KO** | `original_9` / Staples | 91 | `2024-03-06` – `2025-12-31` | 62 | 23 | 11 (5 / 0 / 6) | 147 | 64.58% | 4,640 | $1.26 | 8.64% | 17.42% | 0 |
| **PEP** | `original_9` / Staples | 92 | `2024-03-06` – `2025-12-23` | 68 | 18 | 10 (4 / 0 / 6) | 154 | 70.83% | 4,788 | $3.45 | 6.58% | 16.85% | 0 |
| **JNJ** | `original_9` / Health | 92 | `2024-03-06` – `2025-12-31` | 48 | 29 | 19 (4 / 0 / 15) | 125 | 50.00% | 4,598 | $3.05 | 9.66% | 17.13% | 0 |
| **MRK** | `original_9` / Health | 92 | `2024-03-06` – `2025-12-31` | 54 | 28 | 14 (4 / 0 / 10) | 136 | 56.25% | 4,540 | $2.84 | 9.12% | 20.12% | 0 |
| **ABBV** | `original_9` / Health | 92 | `2024-03-06` – `2025-12-31` | 64 | 21 | 11 (4 / 0 / 7) | 149 | 66.67% | 4,760 | $5.28 | 10.13% | 21.62% | 0 |
| **AMD** | `additional_6` / Ext | 92 | `2024-03-06` – `2025-12-31` | 91 | 1 | 4 (4 / 0 / 0) | 183 | 94.79% | 4,712 | $7.70 | 2.16% | 56.20% | 0 |
| **TSLA** | `additional_6` / Ext | 92 | `2024-03-06` – `2025-12-31` | 92 | 0 | 4 (4 / 0 / 0) | 184 | 95.83% | 5,668 | $20.58 | 1.17% | 64.11% | 0 |
| **COIN** | `additional_6` / Ext | 31 | `2025-06-04` – `2025-12-31` | 30 | 1 | 65 (65 / 0 / 0) | 61 | 31.25% | 2,062 | $20.18 | 4.90% | 103.62% | 0 |
| **PLTR** | `additional_6` / Ext | 66 | `2024-10-02` – `2025-12-31` | 66 | 0 | 30 (30 / 0 / 0) | 132 | 68.75% | 3,422 | $8.44 | 2.21% | 67.33% | 0 |
| **MSTR** | `additional_6` / Ext | **0** | *none (0 rows in DoltHub)* | **0** | 0 | 96 (0 / 96 / 0) | **0** | **0.00%** | **0** | — | — | 86.82% | 0 |
| **MARA** | `additional_6` / Ext | 79 | `2024-06-05` – `2025-12-31` | 71 | 8 | 17 (17 / 0 / 0) | 150 | 73.96% | 3,282 | $1.53 | 4.08% | 117.51% | 0 |
| **15-Stock Total** | **`combined_15`** | — | — | **955** | **174** | **311 (157 / 96 / 58)** | **2,084** | **66.32%** | **63,362** | — | — | — | **0** |
| *SPY (Ref.)* | *`reference` / ETF* | *93* | *`2024-03-06` – `2025-12-10`* | *92* | *1* | *3 (3 / 0 / 0)* | *185* | *95.83%* | *883,810* | *$9.65* | *0.59%* | *18.68%* | *0* |

### 2.3 Why `MARA`, `PLTR`, `COIN`, and `MSTR` Have Partial or Zero DoltHub Coverage
- **Index-membership capture boundary in `post-no-preference/options`:** DoltHub's free community archive tracks U.S. S&P Composite 1500 constituents (S&P 500 + MidCap 400 + SmallCap 600). Consequently, option chains appear in DoltHub strictly *after* index addition:
  - `AMD` & `TSLA` (S&P 500 throughout 2024–2025): **`92/96`** dates (missing only the same 4 mid-2024 archive gaps shared by `original_9`: `2024-06-18`, `2024-07-02`, `2024-07-31`, `2024-08-07`).
  - `MARA` (added to S&P SmallCap 600 in May 2024): **`79/96`** dates starting `2024-06-05`.
  - `PLTR` (added to S&P 500 in Sep 2024): **`66/96`** dates starting `2024-10-02`.
  - `COIN` (added to S&P 500 in May 2025): **`31/96`** dates starting `2025-06-04`.
  - `MSTR` (not in S&P 500/400/600 during 2024–2025): **`0/96`** dates (verified `0` rows even without the `21–45` DTE filter). No synthetic or paid substitute was introduced; `MSTR` remains visible in all coverage and ticker summaries with status `no_data`.
- **High option-quote pass rates on covered extension stocks:** Unlike defensive M1C stocks (`PG`, `JNJ`, `MRK`), the five covered high-volatility extension stocks have thick, high-premium ATM markets (median relative spreads `1.17%–4.90%`). Across all `360` available extension ticker-dates, **zero** dates failed both legs (`both_legs_failed_quote_filters = 0`), and only **`10`** ticker-dates (`MARA` 8, `AMD` 1, `COIN` 1; `100%` due to `relative_spread_above_25pct`) were downgraded to single-leg! Zero non-standard roots and zero duplicate-key rows occurred across all 16 tickers.

---

## 3. Stock-Split & Raw-Basis Verification (`MSTR`, `NVDA`, `TSLA`, and All Covered Equities)

### 3.1 Explicit `MSTR` 10-for-1 Split Audit (`ex_date = 2024-08-08`)
- **Alpaca corporate-actions encoding:** Alpaca `/v1/corporate-actions` (`data/raw/m1d/corporate_actions_m1d_2021_2026.json`) encodes `MSTR`'s August 2024 10-for-1 stock split directly under **`forward_splits`** (`id = 07a2416a-6b24-47df-ba95-c0d552225fd3`, `cusip = 594972408`, `ex_date = 2024-08-08`, `record_date = 2024-08-01`, `payable_date = 2024-08-07`, `new_rate = 10`, `old_rate = 1`), and **not** under `stock_dividends` (`stock_dividends` returned `0` records). Alpaca also returned `1` `MSTR` cash dividend (`ex_date = 2025-05-21`, `rate = $0.335`). Even though Alpaca used `forward_splits`, `m1d_data.py` defensively parses both standard split arrays and `stock_dividends` (via `new_rate / old_rate` or `1 + rate`) and verifies both single and cumulative split products.
- **SIP `adj-raw` vs. `adj-all` bar alignment:**
  - Pre-split close (`2024-08-07`): `adj-raw = $1,246.85` vs. `adj-all = $124.58` (ratio **`10.008428`**; pre-split range across `2023-11-01..2024-08-07`: min `10.0071`, median `10.0081`, max `10.0090` — the exact `10x` split factor times the `~1.0008x` adjustment for the later `$0.335` cash dividend).
  - Ex-split close (`2024-08-08`): `adj-raw = $135.99` vs. `adj-all = $135.88` (ratio **`1.000810`**, transitioning to `1.000000` after `2025-05-21`).
  - Pre-study `MSTR` volatility median ($m_{\text{MSTR}} = 86.82\%$ across `503/503` sessions) is computed cleanly on split-adjusted `adj-all` closes without any split-induced jump.
- **Options parity check for `MSTR`:** Not applicable (`no_options_in_dolthub`) because `MSTR` has `0` rows in `post-no-preference/options`.

### 3.2 `NVDA`, `TSLA`, and All Covered Extension Stocks Raw-Basis Verification

| Ticker | Splits in `2021-09..2026-02` | Valid Parity Pairs | Chain Strike Range (`21–45` DTE) | Med. `\|K* − S_raw\| / S_raw` | Med. `\|Parity vs. adj-raw\|` (bps) | Max `\|Parity vs. adj-raw\|` (bps) | Basis Status (`BASIS_TOL = 10%`) |
| :--- | :--- | --: | :---: | --: | --: | --: | :--- |
| **NVDA** (M1C retained) | `2024-06-10` 10:1 (`forward_splits`) | 92 (14 pre / 78 post) | `$560–$1,600` pre; `$74–$270` post | `0.22%` (`0.13%` pre / `0.23%` post) | `5.12 bps` (`5.41` pre / `5.05` post) | `614.52 bps` (`2025-03-26`) | `verified_raw_basis` (`0` flagged) |
| **AMD** | None | 92 | `$70 – $345` | `0.32%` | `6.27 bps` | `430.15 bps` (`2025-03-26`) | `verified_raw_basis` (`0` flagged) |
| **TSLA** | `2022-08-25` 3:1 (`forward_splits`, pre-study) | 92 | `$110 – $630` | `0.39%` | `5.31 bps` | `591.58 bps` (`2025-03-26`) | `verified_raw_basis` (`0` flagged) |
| **COIN** | None | 31 | `$160 – $520` | `0.39%` | `10.66 bps` | `259.66 bps` (`2025-11-19`) | `verified_raw_basis` (`0` flagged) |
| **PLTR** | None | 66 | `$30 – $260` | `0.35%` | `5.39 bps` | `463.03 bps` (`2025-03-26`) | `verified_raw_basis` (`0` flagged) |
| **MARA** | None | 79 | `$6.50 – $33` | `0.87%` | `17.49 bps` | `337.91 bps` (`2025-03-26`) | `verified_raw_basis` (`0` flagged) |

- **Snapshot-timing diagnostic on `2025-03-26`:** Across `NVDA`, `AMD`, `TSLA`, `PLTR`, and `MARA`, the single largest put–call parity residual (`337.91–614.52 bps`, still well below `1,000 bps` `BASIS_TOL`) occurs simultaneously on **`2025-03-26`** — an intraday auto-tariff selloff where DoltHub's EOD option snapshot (unknown exact capture time) reflects slightly higher pre-close prices than the 16:00 ET SIP close, while ATM strikes `K*` remain tightly centered on `S_raw` (e.g., `TSLA` `S=$272.06, K*=$270`; `AMD` `S=$110.19, K*=$110`). Similarly, `COIN`'s peak gap (`260 bps`) occurs on `2025-11-19` (`S=$257.29, K*=$260`). Zero split-basis mismatches occurred on any date across all 16 tickers.

---

## 4. Fixed Volatility-Bucket Results Across All Cohorts (`outputs/m1d/m1d_bucket_summary.csv`)

Every paired ticker-week is assigned causally using $\hat{\sigma}_{120}(i, d^-)$ (121 contiguous NYSE `adjustment=all` closes strictly before $d$). Negative $D$ favors `20d`; positive $D$ favors `60d`; ties are $|D_{i,d}| \le 10^{-9}$ bps. Equal-ticker-weight means $\bar{D}_{\mathcal{C},B}$ are paired with 95% joint calendar-week circular moving-block bootstrap CIs (`10,000` resamples, `seed = 20260301`, primary block $L = 6$).

### 4.1 All 4 Buckets $\times$ 3 Cohorts (`additional_6`, `original_9`, `combined_15`)

| Cohort | Bucket ($\hat{\sigma}_{120}$) | Stocks (Tickers) | Ticker-Weeks | Cal. Weeks | Equal-Wt Mean $D$ (bps) | 95% CI ($L=6$) | $p_{\text{2-sided}}$ | $p_{\text{dir}}(\mu<0)$ | Pooled Mean $D$ (bps) | `20d` / `60d` / Tie (% `20d`) | MAE `20d` (`$` / bps) | MAE `60d` (`$` / bps) | Sparsity / Concentration Flags |
| :--- | :--- | :--- | --: | --: | --: | :---: | --: | --: | --: | :---: | :---: | :---: | :--- |
| **`additional_6`** | `< 20%` | 0 (—) | 0 | 0 | — | — | — | — | — | 0 / 0 / 0 (—) | — | — | `no_observations; sparse_stocks(<3); sparse_ticker_weeks(<15); sparse_calendar_weeks(<10)` |
| **`additional_6`** | `20–40%` | 0 (—) | 0 | 0 | — | — | — | — | — | 0 / 0 / 0 (—) | — | — | `no_observations; sparse_stocks(<3); sparse_ticker_weeks(<15); sparse_calendar_weeks(<10)` |
| **`additional_6`** | `40–60%` | 4 (`AMD,TSLA,COIN,PLTR`) | 147 | 92 | **`+33.76`** | `[+2.53, +102.19]` | `0.168` | `0.848` | `+35.47` | 58 / 88 / 1 (`39.5%`) | `$2.15 / 140.19` | `$1.76 / 104.72` | `concentrated_single_ticker(>50pct)` (`AMD` 59.9%); `min_ticker_weeks_below_5` (`COIN` 1) |
| **`additional_6`** | **`>= 60%` (PRIMARY)** | **5 (`AMD,TSLA,COIN,PLTR,MARA`)** | **203** | **77** | **`-11.95`** | **`[-61.56, +42.62]`** | **`0.650`** | **`0.264`** | **`+22.18`** | **83 / 117 / 3 (`40.9%`)** | **`$2.72 / 170.05`** | **`$2.52 / 147.87`** | **`min_ticker_weeks_below_5`** (`AMD` 3 wks!) |
| **`original_9`** | `< 20%` | 8 (`MSFT,AAPL,PG,KO,PEP,JNJ,MRK,ABBV`) | 242 | 84 | `+6.84` | `[-1.93, +19.09]` | `0.216` | `0.853` | `+10.26` | 81 / 145 / 16 (`33.5%`) | `$1.02 / 51.49` | `$0.85 / 41.23` | *(none)* |
| **`original_9`** | `20–40%` | 9 (all `original_9`) | 276 | 85 | `+13.78` | `[+1.50, +31.65]` | `0.090` | `0.925` | `+24.88` | 88 / 181 / 7 (`31.9%`) | `$1.78 / 80.49` | `$1.25 / 55.61` | `min_ticker_weeks_below_5` (`KO` 2) |
| **`original_9`** | `40–60%` | 2 (`NVDA,AAPL`) | 68 | 66 | `-36.00` | `[-88.91, +43.57]` | `0.320` | `0.109` | `+9.30` | 28 / 38 / 2 (`41.2%`) | `$2.97 / 112.85` | `$2.71 / 103.55` | `sparse_stocks(<3); concentrated_single_ticker(>50pct)` (`NVDA` 82.4%) |
| **`original_9`** | `>= 60%` | 1 (`NVDA`) | 19 | 19 | `-45.56` | `[-135.27, +88.47]` | `0.392` | `0.169` | `-45.56` | 12 / 7 / 0 (`63.2%`) | `$1.89 / 155.42` | `$2.61 / 200.98` | `sparse_stocks(<3); concentrated_single_ticker(>50pct)` (`NVDA` 100%) |
| **`combined_15`** | `< 20%` | 8 (`MSFT,AAPL,PG,KO,PEP,JNJ,MRK,ABBV`) | 242 | 84 | `+6.84` | `[-1.93, +19.09]` | `0.216` | `0.853` | `+10.26` | 81 / 145 / 16 (`33.5%`) | `$1.02 / 51.49` | `$0.85 / 41.23` | *(none)* |
| **`combined_15`** | `20–40%` | 9 (all `original_9`) | 276 | 85 | `+13.78` | `[+1.50, +31.65]` | `0.090` | `0.925` | `+24.88` | 88 / 181 / 7 (`31.9%`) | `$1.78 / 80.49` | `$1.25 / 55.61` | `min_ticker_weeks_below_5` (`KO` 2) |
| **`combined_15`** | `40–60%` | 6 (`NVDA,AAPL,AMD,TSLA,COIN,PLTR`) | 215 | 92 | `+10.51` | `[-18.76, +60.98]` | `0.609` | `0.631` | `+27.20` | 86 / 126 / 3 (`40.0%`) | `$2.41 / 131.54` | `$2.06 / 104.35` | `min_ticker_weeks_below_5` (`COIN` 1) |
| **`combined_15`** | `>= 60%` | 6 (`NVDA,AMD,TSLA,COIN,PLTR,MARA`) | 222 | 77 | `-17.55` | `[-64.05, +36.63]` | `0.499` | `0.199` | `+16.38` | 95 / 124 / 3 (`42.8%`) | `$2.65 / 168.80` | `$2.53 / 152.42` | `min_ticker_weeks_below_5` (`AMD` 3) |

### 4.2 Per-Stock Breakdown Inside `>= 60%` (Why Equal-Weight vs. Pooled Diverge by `34 bps`)

| Ticker | Cohort | `>= 60%` Paired Weeks | Share of `additional_6` `>= 60%` Weeks | Mean $D$ in `>= 60%` (bps) | Overall Paired Weeks (All Buckets) | Overall Mean $D$ (bps) | Study Mean / Max `vol_120d` |
| :--- | :--- | --: | --: | --: | --: | --: | :---: |
| **AMD** | `additional_6` | **3** *(flagged `<5`)* | `1.5%` | **`-149.61`** | 91 | `+10.17` | `51.8% / 61.3%` |
| **TSLA** | `additional_6` | **59** | `29.1%` | **`+24.69`** | 92 | `+28.36` | `63.4% / 83.2%` |
| **COIN** | `additional_6` | **29** | `14.3%` | **`+4.59`** | 30 | `+3.64` | `73.8% / 85.3%` |
| **PLTR** | `additional_6` | **41** | `20.2%` | **`+31.27`** | 66 | `+60.50` | `65.7% / 86.5%` |
| **MARA** | `additional_6` | **71** | `35.0%` | **`+29.29`** | 71 | `+29.29` | `89.7% / 119.9%` |
| **MSTR** | `additional_6` | **0** *(no options)* | `0.0%` | *n/a* | 0 | *n/a* | *pre-study $m_i = 86.8\%$* |
| *NVDA* | *`original_9`* | *19* | *—* | *`-45.56`* | *88* | *`+7.78`* | *`50.8% / 64.4%`* |

- **Key structural takeaway:** Every single stock in the entire 15-stock equity universe (`original_9` + 5 covered `additional_6`, plus `SPY`) has a **positive overall mean $D$** favoring `60d` (`+3.64 bps` on `COIN` up to `+60.50 bps` on `PLTR`; `SPY = +3.34 bps`). Inside `>= 60%`, all 4 extension stocks with double-digit week counts (`TSLA`, `COIN`, `PLTR`, `MARA`; `200` of `203` extension weeks) favor `60d` (`+4.59` to `+31.27 bps`). Only `NVDA` (`19` weeks) and `AMD` (`3` weeks, all during late-2025 post-spike cooldowns: `2025-11-26` `-73.07`, `2025-12-03` `-51.88`, `2025-12-23` `-323.88 bps`) are negative.

---

## 5. Secondary Question: Within-Stock `40–60%` $\to$ `>= 60%` Step Contrast (`outputs/m1d/m1d_step_contrast.csv`)

### 5.1 Cohort Step Contrasts & Per-Stock Components

| Level | Cohort | Ticker(s) | `40–60%` Weeks | `>= 60%` Weeks | Mean $D_{40\text{--}60\%}$ (bps) | Mean $D_{60\%+}$ (bps) | Step $\Delta D$ (bps) | 95% CI ($L=6$) | SE | $p_{\text{2-sided}}$ | $p_{\text{dir}}(\Delta D<0)$ | Excluded (Missing Bucket) |
| :--- | :--- | :--- | --: | --: | --: | --: | --: | :---: | --: | --: | --: | :--- |
| **Cohort** | **`additional_6`** | 4 (`AMD,TSLA,COIN,PLTR`) | — | — | `+33.76` | `-22.26` | **`-56.03`** | **`[-130.33, -7.15]`** | `31.88` | **`0.0917`** | **`0.0751`** | `MARA` (`no_low_regime_week`), `MSTR` (`no_data`) |
| *Stock* | `additional_6` | `AMD` | 88 | **3** | `+15.62` | `-149.61` | `-165.23` | — | — | — | — | — |
| *Stock* | `additional_6` | `TSLA` | 33 | 59 | `+34.93` | `+24.69` | `-10.24` | — | — | — | — | — |
| *Stock* | `additional_6` | `COIN` | **1** | 29 | `-23.94` | `+4.59` | `+28.54` | — | — | — | — | — |
| *Stock* | `additional_6` | `PLTR` | 25 | 41 | `+108.45` | `+31.27` | `-77.18` | — | — | — | — | — |
| **Cohort** | **`original_9`** | 1 (`NVDA`) | 56 | 19 | `+34.02` | `-45.56` | **`-79.57`** | `[-179.58, +63.26]` | `62.07` | `0.1763` | `0.0610` | `AAPL` (`no_high_regime_week`) |
| **Cohort** | **`combined_15`** | 5 (`NVDA,AMD,TSLA,COIN,PLTR`) | — | — | `+33.81` | `-26.92` | **`-60.74`** | **`[-124.17, -7.39]`** | `29.76` | **`0.0466`** | **`0.0307`** | `AAPL` (no `>=60%`), `MARA` (no `40–60%`) |

### 5.2 Block-Length Sensitivity (`L in {2, 4, 6, 8, 12}` Weeks; 10,000 Joint Calendar-Week Resamples)

| Estimand | Cohort | Point Est. (bps) | $L = 2$ (95% CI; $p_{\text{2s}}$ / $p_{\text{dir}}$) | $L = 4$ (95% CI; $p_{\text{2s}}$ / $p_{\text{dir}}$) | **$L = 6$ Primary** (95% CI; $p_{\text{2s}}$ / $p_{\text{dir}}$) | $L = 8$ (95% CI; $p_{\text{2s}}$ / $p_{\text{dir}}$) | $L = 12$ (95% CI; $p_{\text{2s}}$ / $p_{\text{dir}}$) |
| :--- | :--- | --: | :---: | :---: | :---: | :---: | :---: |
| **Primary `>= 60%` Mean $D$** | `additional_6` | `-11.95` | `[-58.79, +30.60]`; `0.636` / `0.286` | `[-61.66, +37.05]`; `0.661` / `0.291` | **`[-61.56, +42.62]`; `0.650` / `0.264`** | `[-58.55, +45.15]`; `0.632` / `0.238` | `[-56.39, +49.07]`; `0.639` / `0.222` |
| **Primary `>= 60%` Mean $D$** | `original_9` (`NVDA`) | `-45.56` | `[-131.53, +50.16]`; `0.308` / `0.149` | `[-139.12, +75.15]`; `0.378` / `0.172` | **`[-135.27, +88.47]`; `0.392` / `0.169`** | `[-125.10, +99.55]`; `0.364` / `0.148` | `[-112.80, +105.33]`; `0.264` / `0.088` |
| **Primary `>= 60%` Mean $D$** | `combined_15` | `-17.55` | `[-61.41, +23.46]`; `0.450` / `0.214` | `[-65.30, +31.36]`; `0.489` / `0.220` | **`[-64.05, +36.63]`; `0.499` / `0.199`** | `[-61.05, +39.49]`; `0.485` / `0.175` | `[-56.86, +41.45]`; `0.486` / `0.160` |
| **Step `40–60% -> >=60%`** | `additional_6` | `-56.03` | `[-133.30, -15.44]`; `0.072` / `0.067` | `[-124.81, -12.17]`; `0.071` / `0.060` | **`[-130.33, -7.15]`; `0.092` / `0.075`** | `[-138.34, -6.65]`; `0.105` / `0.088` | `[-147.58, -7.02]`; `0.121` / `0.107` |
| **Step `40–60% -> >=60%`** | `original_9` (`NVDA`) | `-79.57` | `[-170.05, +16.06]`; `0.091` / `0.041` | `[-178.37, +43.02]`; `0.152` / `0.059` | **`[-179.58, +63.26]`; `0.176` / `0.061`** | `[-171.87, +76.89]`; `0.163` / `0.047` | `[-158.25, +82.80]`; `0.126` / `0.024` |
| **Step `40–60% -> >=60%`** | `combined_15` | `-60.74` | `[-123.42, -22.70]`; `0.032` / `0.030` | `[-120.15, -16.28]`; `0.031` / `0.022` | **`[-124.17, -7.39]`; `0.047` / `0.031`** | `[-127.73, -4.37]`; `0.059` / `0.038` | `[-133.07, +0.69]`; `0.080` / `0.053` |

*Note on percentile CI vs. centered-null two-sided $p$:* For `additional_6` step contrast (`-56.03 bps`), the asymmetric percentile CI `[-130.33, -7.15]` excludes zero while centered-null `p_two_sided = 0.0917` reflects left-skewed resamples when `AMD`'s 3 extreme weeks (`-323.88 bps` on `2025-12-23`) are repeatedly drawn or omitted. Similarly, `combined_15` step contrast crosses `p_two_sided > 0.05` at `L = 8` (`0.059`) and `L = 12` (`0.080`, CI crossing zero).

---

## 6. Leave-One-Stock-Out Influence Analysis (With 95% Bootstrap CIs, $L = 6$)

### 6.1 M1C `original_9` Leave-One-Stock-Out (`outputs/m1d/m1d_leave_one_out_m1c.csv`)

| Omitted Ticker | Primary High-Minus-Low Contrast (`original_9`, $n$ stocks) | $\Delta$ vs. Full | 95% CI ($L=6$) | CI Width | $p_{\text{2-sided}}$ | Overall Mean $D$ (`original_9`, $n$ stocks) | $\Delta$ vs. Full | 95% CI ($L=6$) | CI Width | $p_{\text{2-sided}}$ |
| :--- | --: | --: | :---: | --: | --: | --: | --: | :---: | --: | --: |
| **None (Full)** | **`-0.45`** (8) | `0.00` | `[-32.44, +33.83]` | `66.27` | `0.979` | **`+15.21`** (9) | `0.00` | `[+4.54, +25.24]` | `20.70` | `0.0061` |
| **-NVDA** | **`+8.62`** (7) | **`+9.06`** | `[-17.69, +33.06]` | **`50.75`** | `0.501` | **`+16.13`** (8) | **`+0.93`** | `[+7.14, +24.54]` | **`17.40`** | **`0.0008`** |
| **-MSFT** ¹ | `-0.45` (8) | `0.00` | `[-32.44, +33.83]` | `66.27` | `0.979` | `+15.14` (8) | `-0.06` | `[+4.57, +25.03]` | `20.46` | `0.0052` |
| **-AAPL** | `-0.04` (7) | `+0.40` | `[-21.30, +26.14]` | **`47.44`** | `0.998` | `+15.09` (8) | `-0.11` | `[+6.14, +24.25]` | `18.11` | `0.0014` |
| **-PG** | `+2.48` (7) | `+2.92` | `[-32.30, +41.09]` | `73.39` | `0.892` | `+15.78` (8) | `+0.58` | `[+4.34, +26.70]` | `22.36` | `0.0079` |
| **-KO** | `-1.01` (7) | `-0.56` | `[-37.87, +38.19]` | `76.06` | `0.958` | `+15.97` (8) | `+0.77` | `[+3.87, +27.45]` | `23.58` | `0.0098` |
| **-PEP** | `-3.48` (7) | `-3.03` | `[-39.88, +36.18]` | `76.05` | `0.856` | `+13.94` (8) | `-1.26` | `[+1.84, +25.55]` | `23.71` | `0.0220` |
| **-JNJ** | `-3.98` (7) | `-3.53` | `[-36.67, +30.51]` | `67.17` | `0.811` | `+15.19` (8) | `-0.02` | `[+4.23, +25.49]` | `21.26` | `0.0068` |
| **-MRK** | `-3.12` (7) | `-2.67` | `[-38.43, +35.82]` | `74.25` | `0.864` | `+14.57` (8) | `-0.63` | `[+2.97, +25.16]` | `22.19` | `0.0120` |
| **-ABBV** | `-3.04` (7) | `-2.60` | `[-37.83, +34.47]` | `72.30` | `0.865` | `+15.02` (8) | `-0.18` | `[+3.79, +25.10]` | `21.31` | `0.0078` |

¹ `MSFT` never exceeded its `31.80%` pre-study median during 2024–2025, so it contributes `0` high-vol weeks and omitting it leaves the 8-stock primary contrast identical.

### 6.2 M1D `>= 60%` Leave-One-Stock-Out (`outputs/m1d/m1d_leave_one_out_60plus.csv`)

| Cohort | Omitted Ticker | Remaining Stocks ($n$) | Equal-Wt Mean $D$ (bps) | $\Delta$ vs. Full (bps) | 95% CI ($L=6$) | CI Width | Bootstrap SE | $p_{\text{2-sided}}$ | $p_{\text{dir}}(\mu<0)$ |
| :--- | :--- | :--- | --: | --: | :---: | --: | --: | --: | --: |
| **`additional_6`** | **None (Full)** | `AMD,TSLA,COIN,PLTR,MARA` (5) | **`-11.95`** | `0.00` | `[-61.56, +42.62]` | `104.17` | `26.37` | `0.650` | `0.264` |
| **`additional_6`** | **`-AMD`** | **`TSLA,COIN,PLTR,MARA` (4)** | **`+22.46`** | **`+34.41`** | **`[-13.66, +58.01]`** | **`71.67`** | **`18.28`** | **`0.219`** | **`0.889`** |
| **`additional_6`** | `-TSLA` | `AMD,COIN,PLTR,MARA` (4) | `-21.11` | `-9.16` | `[-79.88, +42.62]` | `122.50` | `30.81` | `0.489` | `0.193` |
| **`additional_6`** | `-COIN` | `AMD,TSLA,PLTR,MARA` (4) | `-16.09` | `-4.14` | `[-76.70, +54.77]` | `131.47` | `32.47` | `0.609` | `0.244` |
| **`additional_6`** | `-PLTR` | `AMD,TSLA,COIN,MARA` (4) | `-22.76` | `-10.80` | `[-78.26, +36.16]` | `114.42` | `29.41` | `0.443` | `0.171` |
| **`additional_6`** | `-MARA` | `AMD,TSLA,COIN,PLTR` (4) | `-22.26` | `-10.31` | `[-80.90, +40.10]` | `121.01` | `31.31` | `0.485` | `0.192` |
| **`combined_15`** | **None (Full)** | `NVDA,AMD,TSLA,COIN,PLTR,MARA` (6) | **`-17.55`** | `0.00` | `[-64.05, +36.63]` | `100.68` | `25.80` | `0.499` | `0.199` |
| **`combined_15`** | `-NVDA` | `AMD,TSLA,COIN,PLTR,MARA` (5) | `-11.95` | `+5.60` | `[-61.56, +42.62]` | `104.17` | `26.37` | `0.650` | `0.264` |
| **`combined_15`** | **`-AMD`** | **`NVDA,TSLA,COIN,PLTR,MARA` (5)** | **`+8.86`** | **`+26.41`** | **`[-30.46, +55.40]`** | **`85.85`** | **`22.13`** | **`0.689`** | **`0.637`** |
| **`combined_15`** | `-TSLA` | `NVDA,AMD,COIN,PLTR,MARA` (5) | `-26.00` | `-8.45` | `[-78.30, +34.38]` | `112.68` | `28.48` | `0.364` | `0.143` |
| **`combined_15`** | `-COIN` | `NVDA,AMD,TSLA,PLTR,MARA` (5) | `-21.98` | `-4.43` | `[-77.61, +45.08]` | `122.69` | `30.77` | `0.468` | `0.185` |
| **`combined_15`** | `-PLTR` | `NVDA,AMD,TSLA,COIN,MARA` (5) | `-27.32` | `-9.76` | `[-76.72, +30.58]` | `107.30` | `27.09` | `0.323` | `0.123` |
| **`combined_15`** | `-MARA` | `NVDA,AMD,TSLA,COIN,PLTR` (5) | `-26.92` | `-9.37` | `[-79.82, +35.65]` | `115.46` | `29.41` | `0.364` | `0.144` |

---

## 7. Real Extension-Stock Extreme-Volatility Contracts Worked in Dollars (`outputs/m1d/m1d_contract_results.csv`)

### 7.1 Representative `>= 60%` Extension Contract (`TSLA`, `2024-12-31`, `60d` Wins by `~$1.04/sh`)
- **Contract & Market State:** `TSLA` on **`2024-12-31`** (shifted Tuesday before New Year's Day), expiry **`2025-01-31`** (`31` calendar DTE, $T = 0.084932$ yr), unadjusted spot $S_d = \mathbf{\$403.84}$, ATM strike $K^* = \mathbf{\$405.00}$, continuous risk-free rate $r = 4.3347\%$ (1M Treasury par yield $4.43\%$ observed `2024-12-30`), TTM dividend yield $q = 0.00\%$.
- **Causal Volatilities (strictly through `2024-12-30`):** $\hat{\sigma}_{120} = \mathbf{70.43\%}$ (`>= 60%` bucket), $\hat{\sigma}_{20} = \mathbf{66.17\%}$, $\hat{\sigma}_{60} = \mathbf{76.27\%}$.
- **Dollar Pricing & Error Walkthrough:**

| Leg | Market Bid / Ask | Market Mid | `BSM(20d)` | `BSM(60d)` | Abs. Err `20d` (`$/sh`) | Abs. Err `60d` (`$/sh`) | Outside Spread `20d` (`$/sh`) | Outside Spread `60d` (`$/sh`) | $D$ (bps of spot) |
| :--- | :---: | --: | --: | --: | --: | --: | --: | --: | --: |
| **`$405` Call** | `$33.80 / $34.35` | **`$34.075`** | `$31.174` | `$35.887` | `$2.901` | **`$1.812`** | `$2.626` | **`$1.537`** | **`+26.96 bps`** |
| **`$405` Put** | `$33.45 / $33.95` | **`$33.700`** | `$30.846` | `$35.559` | `$2.854` | **`$1.859`** | `$2.604` | **`$1.609`** | **`+24.65 bps`** |
| **Paired Avg.** | — | `$33.888` | — | — | `$2.878` | **`$1.836`** | `$2.615` | **`$1.573`** | **`+25.80 bps`** |

- **Plain-English reading:** Even with `TSLA`'s trailing 120-day volatility at `70.43%`, the market priced 31-day options closer to `60d` volatility (`76.27%`) than `20d` (`66.17%`). `BSM(60d)` beat `BSM(20d)` by **`$1.09/sh` on the Call** and **`$1.00/sh` on the Put** (`$109` and `$100` per standard 100-share contract), producing a paired $D = \mathbf{+25.80\text{ bps}}$ — almost identical to `TSLA`'s 59-week `>= 60%` average (`+24.69 bps`). Both models still landed more than `$1.50/sh` outside the `$0.50–$0.55` bid-ask spread because historical realized volatility is not forward implied volatility.

### 7.2 Why `AMD`'s 3 Weeks Dominated Equal-Weight `>= 60%` (`AMD`, `2025-12-23`, Post-Spike Cooldown)
- **Contract & Market State:** `AMD` on **`2025-12-23`** (one of only 3 weeks where `AMD` crossed $\hat{\sigma}_{120} \ge 60\%$), expiry **`2026-01-23`** (`31` DTE), $S_d = \mathbf{\$214.90}$, $K^* = \mathbf{\$215.00}$. Trailing $\hat{\sigma}_{120} = \mathbf{60.39\%}$ sat barely above the `60%` threshold, while short-window $\hat{\sigma}_{20}$ had cooled sharply to **`47.18%`** after a November surge whereas $\hat{\sigma}_{60}$ remained stuck high at **`75.19%`**.
- **`$215` Call:** Market bid `$11.00` / ask `$11.19` / **mid `$11.095`**. `BSM(20d) = $12.048` (`$0.953` error, `$0.858` outside spread) vs. `BSM(60d) = $19.009` (`$7.914` error, `$7.819` outside spread) $\Rightarrow D_{\text{call}} = \mathbf{-323.88\text{ bps}}$ (and `$215` Put: mid `$10.450`, `BSM(20d) = $11.483` vs. `BSM(60d) = $18.443`, $D_{\text{put}} = \mathbf{-323.88\text{ bps}}$).
- **Takeaway:** Combined with `AMD`'s other two cooldown weeks (`2025-11-26`: `-73.07 bps`; `2025-12-03`: `-51.88 bps`), this single post-spike decay episode created a `-149.61 bps` 3-week mean that pulled the entire 5-stock equal-weighted `additional_6` average from `+22.46 bps` down to `-11.95 bps`.

---

## 8. Exploratory (Post-Hoc) Sub-Threshold Check: `60–80%` vs. `>= 80%` (`exploratory = true`)

> [!WARNING]
> **Exploratory (Post-Hoc) — Not Pre-Registered Confirmatory Evidence.** Per `docs/m1d_spec.md` §4.5, the sub-bucket split below (`60–80%` vs. `>= 80%`) was inspected **after** viewing M1D outputs to check whether extreme volatility above `80%` behaved differently from `60–80%`. It must never be cited as a pre-registered hypothesis test.

| Cohort | Exploratory Sub-Bucket (`exploratory = true`) | Stocks | Paired Ticker-Weeks | Equal-Wt Mean $D$ (bps) | Pooled Mean $D$ (bps) | `20d` / `60d` / Tie | Per-Stock Means (bps; weeks) |
| :--- | :--- | --: | --: | --: | --: | :---: | :--- |
| `additional_6` | `60–80%` *(Exploratory)* | 5 | 121 | `-6.27` | `+24.75` | 49 / 69 / 3 | `AMD -149.61` (3), `COIN +6.65` (19), `MARA +1.24` (17), `PLTR +93.53` (25), `TSLA +16.81` (57) |
| `additional_6` | `>= 80%` *(Exploratory)* | 4 | 82 | **`+55.50`** | **`+18.39`** | 34 / 48 / 0 | `COIN +0.68` (10), `MARA +38.12` (54), `PLTR -66.01` (16), `TSLA +249.21` (2) |
| `combined_15` | `60–80%` *(Exploratory)* | 6 | 140 | `-12.82` | `+15.21` | 61 / 76 / 3 | Above + `NVDA -45.56` (19) |
| `combined_15` | `>= 80%` *(Exploratory)* | 4 | 82 | **`+55.50`** | **`+18.39`** | 34 / 48 / 0 | Same 4 stocks (no `original_9` stock ever reached `80%`) |

- **Interpretation (`exploratory = true`):** Moving even further into extreme volatility (`>= 80%`) **does not help `20d` win**. Both equal-weighted (`+55.50 bps`) and pooled (`+18.39 bps`) means in `>= 80%` favor **`60d`**, led by `MARA` (`+38.12 bps` across `54` weeks). Only `PLTR`'s `16` weeks above `80%` (`-66.01 bps`) favored `20d`, consistent with post-spike cooldown dynamics rather than a universal high-volatility threshold rule.

---

## 9. Material Limitations & Scope Guardrails

1. **`MSTR` unavailable in free archive (`0/96` weeks):** `MSTR` is not covered by DoltHub `post-no-preference/options` during 2024–2025 (`0` rows across all DTEs), and Alpaca OPRA returned HTTP 403 (`"OPRA agreement is not signed"`). Under the `$0` cash budget and no-synthetic-data rule, `additional_6` has `5` covered stocks rather than `6`; `MSTR` stays visible as `no_data` in all tables.
2. **Partial coverage on recent S&P index entrants (`COIN` 31 wks, `PLTR` 66 wks, `MARA` 79 wks):** Because DoltHub began capturing these names only after their S&P 1500 additions, `COIN` and `PLTR` lack early-2024 weeks (including pre-election 2024 regimes).
3. **Small-cell leverage under equal-ticker weighting (`AMD` 3 weeks in `>= 60%`, `COIN` 1 week in `40–60%`):** Equal-ticker weighting prevents high-coverage tickers from drowning out others, but amplifies extreme single-stock episodes when a stock barely touches a bucket (explicitly flagged by `min_ticker_weeks_below_5` and exposed by our leave-one-out and pooled metrics).
4. **EOD quote timestamp & size limitations:** DoltHub provides EOD option snapshots with **no quote-update timestamps** (`last_quote_time = "unknown"`, `quote_age_seconds = null`, `quote_freshness_status = "unknown"`) and **no quote sizes** (`quote_size_present = False`). Fast intraday selloffs (such as `2025-03-26`, where 4 extension tickers simultaneously showed `3.4%–5.9%` parity drift against 16:00 ET SIP closes) inject noise into EOD model-vs.-mid comparisons.
5. **European BSM benchmark vs. American-style options & historical vs. implied volatility:** Single-name U.S. equity options are American-style; historical close-to-close realized volatility ignores earnings implied-volatility ramps, volatility risk premia, and jump/skew pricing. Even the winning `60d` model lands outside the bid-ask spread on `84%–97%` of covered extension legs (`MAE = $0.27–$4.89/sh`).
6. **Shared 2024–2025 calendar:** `additional_6` is an **Extension** cohort sharing the same 2024–2025 macroeconomic and market-volatility shocks (e.g., Aug 2024 carry unwind, Mar–Apr 2025 tariff shock) as `original_9`, not an independent out-of-time replication.

---

## 10. Reproduction Command & Exact Regression Verification

All `outputs/m1d/` CSVs, `summary_metrics.json`, and both PNG charts are reproduced offline from the local cache on Windows with:

```powershell
.\.venv\Scripts\python.exe -m qtlab_research.m1d_extreme_vol_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1d
```

- **Regression checks enforced at runtime (`RegressionError` on mismatch):**
  - `M1B` `SPY` (`outputs/m1b/spy_m1b_contract_results.csv` + in-process `m1b_quotes_study.run_schedule`): `185/185` rows, **`max_abs_diff = 0.0`**, status **`match`**.
  - `M1C` `original_9 + SPY` (`outputs/m1c/m1c_contract_results.csv`): `1,559/1,559` rows across all 10 tickers (`NVDA 180, MSFT 171, AAPL 183, PG 129, KO 147, PEP 154, JNJ 125, MRK 136, ABBV 149, SPY 185`), **`max_abs_diff = 0.0`**, status **`match`**.
- **Next milestone guardrail:** **`M2` remains paused** until Lead and user review the M1D findings and decide whether further volatility modeling (e.g., HAR/EWMA/GARCH or implied-volatility benchmarks) is warranted.
