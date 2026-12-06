# M1C Multi-Stock EOD Option Quotes Study Report (2024–2025)

- **Tasks:** `M1C-DATA` (workstream `trading-research`, author `researcher-8`), `M1C-IMPL` (workstream `shared`, author `builder-5`) & `M1C-CORR-R1` (correction round 1: floating-point tie tolerance, contributing-vs-available stock-week counts, leave-`NVDA`-out diagnostic, provenance wording; author `builder-6`)
- **Benchmark Label:** **European BSM benchmark for American-style equity/ETF options**
- **Reference Implementation:** `python/qtlab_research/m1c_stocks_study.py` + `python/qtlab_research/m1c_data.py` + C++17 `bsm_pricer_cli` (`cpp/src/bsm_cli.cpp`)
- **Chart:** `outputs/m1c/m1c_high_low_contrast.png` (git-ignored generated artifact; reproduced by the command in §10)
- **Verification Status:** `test_bsm.exe` (`1749/1749` passed), `pytest python/tests -v` with `QTLAB_REQUIRE_REAL_PRICER=1` (`151/151` passed), `SPY` reference regression vs. M1B (`185/185` rows, `max_abs_diff = 0.0`, status `match`)

> [!NOTE]
> All findings below are **ex-post benchmark statistics across 9 large-cap U.S. stocks** (plus `SPY` kept strictly separate as a regression reference) over **2024-03-01..2025-12-31**, comparing a **European Black–Scholes–Merton (BSM) benchmark** fed with causal historical close-to-close volatility (`20d` vs. `60d`) against **American-style EOD option bid/ask quotes of unknown quote-update timestamp and absent quote sizes**. Differences between historical-vol BSM prices and market mids reflect variance risk premia, scheduled earnings implied-volatility cycles, volatility regime transitions, discrete dividend timing, and European-vs.-American exercise structure — **not** tradable mispricing or trading recommendations.

---

## 1. Executive Summary: Three Plain-English Answers

> [!IMPORTANT]
> **Bottom line.** **60-day historical volatility is our preferred baseline** for estimating option premiums across all nine equities: it achieved the lower dollar and bps pricing error (MAE) in **all nine names** and a positive mean $D_i$ in all nine. There is some **exploratory** evidence that `20d` becomes more competitive under extreme volatility (`NVDA`'s high-volatility result, `-63.89 bps`, remains **exploratory**; see §1.2 and §9). Nothing here is a tradable-mispricing claim.

### 1.1 Which stocks favored 20-day volatility?
- **None of the 9 stocks favored 20-day volatility overall.** Over the 2024–2025 weekly sample, **60-day historical volatility beat 20-day volatility on average in all 9 stocks**, producing positive mean $D_i = 10{,}000 \times (|\text{BSM}_{20} - \text{mid}| - |\text{BSM}_{60} - \text{mid}|)/S_d$ in every single ticker (negative $D$ favors `20d`; positive $D$ favors `60d`).
- Across the 9 stocks (equal-weighted), mean $D = \mathbf{+15.21\text{ bps}}$ of spot (`20d` won only **`34.59%`** of paired weeks on average across the 9 stocks, `60d` won `60.97%` and `4.44%` were floating-point ties, `|D| <= 1e-9 bps`; average dollar MAE **`$1.4636/sh`** for `20d` vs. **`$1.1613/sh`** for `60d`; the equal-weighted mean $D$ and all MAEs are unaffected by the tie tolerance).
- Individually, `NVDA` came closest to a tie (**`+7.78 bps`**, `20d` better on `45.45%` of paired weeks), followed by `KO` (`+9.06 bps`) and `PG` (`+10.61 bps`), while `PEP` (`+25.32 bps`, `20d` better on only `17.65%` of weeks) and `MRK` (`+20.25 bps`) favored `60d` most strongly. The excluded `SPY` reference ETF showed the same direction (`+3.34 bps`, `34.78%` favoring `20d`, `7.61%` ties).
- Across the 9 names, higher pre-study baseline volatility ($m_i$) was weakly associated with a smaller `60d` advantage (Pearson $r = -0.459$, Spearman $\rho = -0.283$, $N = 9$), driven mainly by `NVDA` ($m_i = 58.44\%$).
- **Sector view (descriptive only, 3 stocks per sector):** the average `60d` advantage was `Technology: +13.20 bps`, `Consumer Staples: +15.00 bps` and `Healthcare: +17.42 bps`. The `60d` advantage is smallest in the highest-volatility sector (Technology, mean $m_i = 39.76\%$) and somewhat larger in the calmer sectors, but the ordering is not monotonic in $m_i$ (Healthcare $m_i = 19.62\%$ vs. Staples $17.28\%$) and 3 tickers per sector cannot separate sector identity from ticker-specific volatility or liquidity.

### 1.2 Within the same stock, did higher volatility shift the advantage toward 20-day volatility?
- **No consistent shift was observed.** On the frozen primary test — comparing each stock's weeks where causal `vol_120d` exceeded its pre-study `2022-03-01..2024-02-29` median $m_i$ (`high_vol`) against its `low_vol` weeks across the **8 stocks** that experienced both regimes (`MSFT` never exceeded its `31.80%` pre-study median during 2024–2025; its peak was `30.42%`, so its `80` paired weeks do not contribute: `525` contributing of `605` available paired stock-weeks) — the equal-weighted high-minus-low contrast was **`-0.45 bps`** (`high_mean = +11.28 bps`, `low_mean = +11.72 bps`), essentially **zero**.
- Rather than a uniform shift, the 8 stocks split sharply: **only 3 of 8** had negative contrasts (`NVDA -63.89 bps`, `PG -20.92 bps`, `AAPL -3.28 bps`), whereas **5 of 8** shifted in the **opposite direction**, with `60d` outperforming `20d` by *more* during high-vol weeks (`JNJ +24.28 bps`, `PEP +20.78 bps`, `MRK +18.25 bps`, `ABBV +17.72 bps`, `KO +3.46 bps`).
- **Leave-`NVDA`-out diagnostic (exploratory, no inference):** removing `NVDA` (`-63.89 bps`) moves the equal-weighted high-minus-low contrast from **`-0.45 bps`** (8 stocks) to **`+8.62 bps`** (7 remaining stocks; `high_mean = +18.73 bps`, `low_mean = +10.11 bps`), i.e. the remaining stocks shift toward `60d` in high-volatility weeks. `NVDA` alone pulls the aggregate contrast toward zero/negative; its high-volatility result remains **exploratory**.
- **Observed pattern vs. possible explanation:** In `NVDA`'s 21 high-vol weeks, `20d` lost heavily during volatility *spikes* (`2024-08-14`, `2025-04-16..2025-05-07`) but won heavily during *post-spike cooldowns* (`2024-09-11..2024-10-09`, `2025-05-14..2025-07-02`) when `vol_20d` had already decayed while `vol_60d` remained elevated. Consistently, in the secondary **rising-vs.-falling volatility** check (`vol_20d` rising vs. falling across non-overlapping 20-session windows), **8 of 9 stocks** moved *toward `60d`* when volatility was rising (`+17.62 bps` equal-weight contrast: rising `+24.59 bps` vs. falling `+6.97 bps`). One plausible explanation (untested here) is that 30-day option implied volatility mean-reverts relative to sudden 20-day realized spikes, so `20d` overshoots during shocks and only catches up faster during sustained post-shock decay.

### 1.3 How much uncertainty remains?
- **Substantial uncertainty remains.** Under the primary **joint calendar-week circular moving-block bootstrap** (`10,000` resamples, `seed = 20260301`, block length $L = 6$ weeks across the 96-week master grid), the 95% confidence interval for the `-0.45 bps` primary contrast is **`[-32.44, +33.83] bps`** (bootstrap SE `16.89 bps`, two-sided **`p = 0.979`**, one-sided negative `p = 0.470`). The data cannot distinguish a ~32 bps shift favoring `20d` from a ~34 bps shift favoring `60d`.
- Every sensitivity check confirms that the hypothesis is **not statistically separated from zero**:
  - Block lengths $L \in \{2, 4, 6, 8, 12\}$: two-sided $p \in [0.971, 0.980]$, 95% CIs at least `[-25.73, +26.23] bps` wide.
  - Common-date sensitivity (`20` weeks where all 9 stocks had valid paired quotes; 8 contrast stocks; `160` contributing of `180` available paired stock-weeks): **`+0.37 bps`**, 95% CI **`[-33.50, +33.76] bps`**, `p = 0.981`.
  - Within-sample ticker-median sensitivity (all `9` stocks incl. `MSFT`, not the frozen yardstick): **`+9.94 bps`**, 95% CI **`[-12.06, +30.13] bps`**, `p = 0.369` (notably, `NVDA` itself flips from `-63.89 bps` to `+16.59 bps` under its lower in-sample median).
  - Secondary rising-vs.-falling volatility check (`9` stocks): **`+17.62 bps`**, 95% CI **`[-5.04, +43.97] bps`** (`L = 6`, `p = 0.157`; $p \in [0.055, 0.246]$ across $L \in \{2, 4, 6, 8, 12\}$).

---

## 2. Data Provenance, Schema Audit & Coverage

All inputs were acquired at **$0 budget** and cached locally under git-ignored `data/raw/m1c/` (full file-level SHA-256 inventory and per-ticker audits in `data/raw/m1c/manifest.json`, `24,820` bytes; SHA-256 hashes of all `34` loaded inputs — `27` stock files + `1` corporate-actions file + `1` Treasury file + `5` SPY files — are also echoed in `outputs/m1c/summary_metrics.json`). Alpaca API credentials were loaded in memory from local `.env` and are never logged, printed, or written to outputs.

### 2.1 Source Audit & Provenance

| Input Layer | Source / Endpoint | Revision / Provenance | License / Entitlement | Key Audit Notes |
| :--- | :--- | :--- | :--- | :--- |
| **9-Stock EOD Option Chains** | DoltHub `post-no-preference/options` (`option_chain` table via HTTP SQL API `.../master`) | HEAD verified identical before & after fetch: **`57nc856if0ef7qlf3lq99nd7pk7ncf9u`** (`2026-12-05 06:33:34 UTC`); latest `option_chain` commit **`9bqluc838f07vfqbsg1onlhnr0ip8p1o`** | **CC BY-SA 4.0** | Queried per `(act_symbol, date)` across all 96 scheduled dates with `21–45` calendar DTE; asserted `fetched_rows == COUNT(*)` on every query (**zero truncation**, `44,216` rows total). PK `(date, act_symbol, expiration, strike, call_put)` guarantees **0 duplicates**. **No quote-size columns** (`quote_size_present = False`) and **no quote-update timestamp** (`last_quote_time = "unknown"`, `quote_age_seconds = null`, `quote_freshness_status = "unknown"`). |
| **Alpaca Options Audit** | `https://data.alpaca.markets/v1beta1/options/quotes/latest?feed=opra` | Checked `2026-12-05` | **HTTP 403** (`"OPRA agreement is not signed"`) | Historical OPRA bid/ask quotes unavailable on this account; Alpaca trade-only bars and synthetic `feed=indicative` quotes were **strictly rejected**. |
| **Underlying Daily Bars (`raw` & `all`)** | Alpaca `/v2/stocks/{symbol}/bars` (`timeframe=1Day`, `feed=sip`) | `adj-raw`: `2023-11-01..2026-01-05` (`545` sessions/stock); `adj-all`: `2021-09-01..2026-01-05` (`1,090` sessions/stock) | Existing Alpaca SIP account | Verified `0` missing expected NYSE sessions, `0` unexpected dates, `0` duplicates, and `0` non-positive/NaN closes across all 9 stocks in both `adj-raw` and `adj-all` caches. |
| **Corporate Actions** | Alpaca `/v1/corporate-actions` (`cash_dividend, forward_split, reverse_split, unit_split, stock_dividend, spin_off`) | `2021-09-01..2026-02-15` (all 9 tickers, `data/raw/m1c/corporate_actions_2021_2026.json`, SHA-256 `e766fa90...`) | Existing Alpaca account | Extended end date past `2026-01-05` because Alpaca filters on `process_date`. Returned **`160` cash dividends** and **`1` forward split** (`NVDA 10-for-1`, `ex_date = 2024-06-10`, `old_rate = 1`, `new_rate = 10`); `0` reverse splits, unit splits, stock dividends, or spin-offs. |
| **Risk-Free Rate & SPY Reference** | Reused M1B cached `us_treasury_par_yields_2023_2025.csv` (SHA-256 `443da15d...`) + `options_dataset_hist/options_{2024,2025}.parquet` (`37f6c456...`, MIT) + `SPY_*` | See `data/raw/m1b_data_manifest.json` | Public Domain / MIT | `SPY` is kept strictly separate from 9-stock metrics and asserts exact numerical regression match against M1B (`185/185` rows, `max_abs_diff = 0.0`). |

### 2.2 Complete 9-Stock + SPY Coverage Table (`outputs/m1c/m1c_coverage_table.csv`)

Schedule: **96 weekly dates** (`2024-03-01..2025-12-31`, every Wednesday; 5 holiday/13:00 ET early-close Wednesdays shifted to the preceding full session: `2024-06-18`, `2024-07-02`, `2024-12-23`, `2024-12-31`, `2025-12-23`).

| Ticker | Sector | Archive Dates (of 96) | Paired Dates (Call+Put) | Single-Leg Dates | Excluded Dates (Archive / Both Failed) | Valid Legs | Paired Cov. (%) | Loaded Rows (21–45 DTE) | Med. Valid Mid (`$`) | Med. Rel. Spread (%) | Pre-Study $m_i$ (503 sess.) | Basis Flagged |
| :--- | :--- | --: | --: | --: | :---: | --: | --: | --: | --: | --: | --: | --: |
| **NVDA** | Technology | 92 | 88 | 4 | 4 (4 / 0) | 180 | 91.67% | 5,304 | $7.89 | 1.76% | 58.44% | 0 |
| **MSFT** | Technology | 92 | 80 | 11 | 5 (4 / 1) | 171 | 83.33% | 5,798 | $11.75 | 4.36% | 31.80% | 0 |
| **AAPL** | Technology | 92 | 91 | 1 | 4 (4 / 0) | 183 | 94.79% | 5,388 | $6.40 | 2.99% | 29.04% | 0 |
| **PG** | Consumer Staples | 92 | 50 | 29 | 17 (4 / 13) | 129 | 52.08% | 4,400 | $3.08 | 10.31% | 17.58% | 0 |
| **KO** | Consumer Staples | 91 | 62 | 23 | 11 (5 / 6) | 147 | 64.58% | 4,640 | $1.26 | 8.64% | 17.42% | 0 |
| **PEP** | Consumer Staples | 92 | 68 | 18 | 10 (4 / 6) | 154 | 70.83% | 4,788 | $3.45 | 6.58% | 16.85% | 0 |
| **JNJ** | Healthcare | 92 | 48 | 29 | 19 (4 / 15) | 125 | 50.00% | 4,598 | $3.05 | 9.66% | 17.13% | 0 |
| **MRK** | Healthcare | 92 | 54 | 28 | 14 (4 / 10) | 136 | 56.25% | 4,540 | $2.84 | 9.12% | 20.12% | 0 |
| **ABBV** | Healthcare | 92 | 64 | 21 | 11 (4 / 7) | 149 | 66.67% | 4,760 | $5.28 | 10.13% | 21.62% | 0 |
| **9-Stock Total** | **3 Sectors** | — | **605** | **164** | **95 (37 / 58)** | **1,374** | **70.02%** | **44,216** | — | — | — | **0** |
| *SPY (Ref.)* | *Reference ETF* | *93* | *92* | *1* | *3 (3 / 0)* | *185* | *95.83%* | *883,810* | *$9.65* | *0.59%* | *18.68%* | *0* |

### 2.3 Skipped Dates, Quote Quality & Why Defensive Sectors Have More Exclusions

- **Missing archive dates (`37` stock-dates across the 9 stocks):** All 9 stocks share exactly 4 missing dates in DoltHub `option_chain` — `2024-06-18` (Tue, Juneteenth shift), `2024-07-02` (Tue, Jul 3 early-close shift), `2024-07-31` (Wed), and `2024-08-07` (Wed) — reflecting DoltHub's primarily Mon/Wed/Fri capture cadence in mid-2024 plus two missed Wednesdays. `KO` is additionally missing `2025-08-27` (`91/96` dates). `SPY` (from `options-dataset-hist`) misses only the 3 tail dates `> 2025-12-12` (`2025-12-17`, `2025-12-23`, `2025-12-31`).
- **Quote-filter exclusions (`164` single-leg + `58` both-legs-failed stock-dates = `280` excluded legs: `130` Calls, `150` Puts):**
  - Across all 9 stocks, **100% of quote-filter leg exclusions (`280 / 280`)** failed the frozen relative-spread cap **`relative_spread_above_25pct`** (`(ask - bid) / mid > 0.25`); zero selected ATM legs failed `mid < $0.10`, `bid <= 0`, or `ask <= bid` (the raw `KO` parquet contained 1 deep-OTM crossed quote on `2025-08-06` `$80 Call` `bid=0.08/ask=0.07`, far from ATM and never selected).
  - **Why Consumer Staples and Healthcare have much lower paired coverage (`50.0%–70.8%`) than Technology (`83.3%–94.8%`):** Single-stock options on lower-volatility defensive names (`PG`, `KO`, `PEP`, `JNJ`, `MRK`, `ABBV`) trade at much smaller 30-day ATM dollar premiums (`$1.26–$5.28` median mid vs. `$6.40–$11.75` in Tech) and noticeably thinner EOD option books, so even a `$0.40–$1.00` end-of-day bid-ask spread pushes `(ask - bid) / mid` above `25%` (median valid relative spreads are `6.6%–10.3%` in Staples/Healthcare vs. `1.8%–4.4%` in Tech and `0.59%` in `SPY`). Because the frozen design **never switches contracts** when a leg fails quote filters, dates with wide EOD spreads become single-leg or excluded rows rather than biased replacements.
- **Standard contracts, quote sizes & timestamps:** `0` non-standard/adjusted roots and `0` duplicate-key collisions occurred across all 9 stocks. DoltHub omits `bid_size`/`ask_size` (`quote_size_present = False`, `size = null` on all `1,374` stock rows) and omits quote timestamps (`quote_freshness_status = "unknown"` on all `1,374` stock rows and `185` SPY rows).

---

## 3. Stock-Split & Price-Basis Verification (`NVDA` 10-for-1 Split + All 9 Stocks)

Across `2021-09-01..2026-02-15`, Alpaca `/v1/corporate-actions` confirms **exactly one split** across the 9-stock universe: **`NVDA` 10-for-1 forward split (`ex_date = 2024-06-10`, `old_rate = 1`, `new_rate = 10`)**.

### 3.1 Explicit `NVDA` Pre-Split vs. Post-Split Basis Audit

| Slice / Date | Alpaca `adj-raw` Close | Alpaca `adj-all` Close | Option Strike Range (`21–45` DTE) | Med. `\|K* − S_raw\| / S_raw` | Parity vs. `adj-raw` (Med / Med Abs) | Parity vs. `adj-all` (Med / Med Abs) |
| :--- | --: | --: | :---: | --: | --: | --: |
| `2024-06-05` (Wed pre-split) | `$1,224.40` | `$121.90` | `$855.00 – $1,600.00` | `0.36%` (`K*=$1,220`) | — | — |
| `2024-06-07` (Fri pre-split) ¹ | `$1,208.88` | `$120.35` | `$850.00 – $1,550.00` ¹ | — | — | — |
| `2024-06-10` (Mon ex-split) ¹ | `$121.79` | `$121.25` | `$85.00 – $160.00` ¹ | — | — | — |
| `2024-06-12` (Wed post-split) | `$125.20` | `$124.66` | `$88.00 – $165.00` | `0.16%` (`K*=$125`) | `+4.39 bps` (`S_imp=$125.255`) | — |
| **All Pre-Split (`< 2024-06-10`, 14 dates)** | — | — | `$560.00 – $1,600.00` | **`0.13%`** | **`+4.92 / 5.41 bps`** | `+90,495.69 / 90,495.69 bps` |
| **All Post-Split (`>= 2024-06-10`, 78 dates)** | — | — | `$74.00 – $270.00` | **`0.23%`** | **`+3.87 / 5.05 bps`** | `+44.89 / 44.99 bps` |

¹ **Provenance of the `2024-06-07` and `2024-06-10` rows:** these two reference dates are non-Wednesday dates outside the 96-week scheduled grid. Their equity closes (`adj-raw` and `adj-all`) are cached in the Alpaca daily-bar JSONs. Their option strike ranges (`$850–$1,550` and `$85–$160`) come from a separate live DoltHub `option_chain` audit query at commit `57nc856if0ef7qlf3lq99nd7pk7ncf9u` and are **not** stored in the scheduled-Wednesday-only `NVDA_options_2024_2025.parquet` cache, so they cannot be regenerated from `--use-cache` alone. The scheduled-Wednesday rows (`2024-06-05`, `2024-06-12`) and the aggregate pre/post-split rows are reproducible from the cache.

- **Unadjusted (`raw`) options confirmed:** Pre-split DoltHub `NVDA` strikes (`$560–$1,600`) and option premiums align to `adj-raw` close within `5.41 bps` median absolute parity residual (vs. `>90,000 bps` / 9× off against `adj-all`), and transition cleanly on `2024-06-10` to post-split `$74–$270` strikes matching post-split `adj-raw` close within `5.05 bps`.
- **Dividend split normalization confirmed:** Alpaca reports cash dividends on an **as-declared (unadjusted)** basis (`NVDA` paid `$0.04/sh` quarterly pre-split through `2024-03-05`, then raised its dividend to `$0.01/sh` post-split starting `ex_date = 2024-06-11`). For every session $d$, `m1c_stocks_study.py` divides each cash dividend in $(d - 365\text{d}, d]$ by $\prod (\text{new\_rate}/\text{old\_rate})$ for splits satisfying $\text{ex\_date} < \text{split\_ex} \le d$. Thus on `2024-06-05` (pre-split), $D_{\text{TTM}} = 4 \times \$0.04 = \$0.160/\$1{,}224.40 \Rightarrow q = 0.0131\%$; on `2024-06-12` (post-split), the three pre-split `$0.04` payouts are each divided by `10` (`$0.004`) and added to the `2024-06-11` `$0.01` payout, yielding $D_{\text{TTM}} = \$0.022/\$125.20 \Rightarrow q = 0.0176\%$ (instead of an erroneous unnormalized `$0.130`).
- **Realized volatility continuity confirmed:** `vol_20d`, `vol_60d`, and `vol_120d` use strictly `adjustment=all` closes through session $t_{k-1} < d$, so `NVDA`'s 10-for-1 split creates zero artificial return jump (`vol_20d` moves smoothly from `48.47%` on `2024-06-05` to `49.07%` on `2024-06-12`).
- **All 9 stocks pass `verified_raw_basis`:** Across the remaining 8 stocks, median `|K* - S_raw|/S_raw` ranges from `0.25%` (`MSFT`) to `0.74%` (`PG`), and median absolute put–call parity residuals vs. `adj-raw` range from `5.96 bps` (`AAPL`) to `27.71 bps` (`PG`), versus `74.87` to `757.48 bps` against `adj-all` (negative signed raw-basis medians of `-1.7` to `-13.2 bps` on higher-dividend stocks reflect discrete dividends inside $(d, E^*]$ reducing $C - P$). Zero dates were flagged by `verify_split_basis` across all 10 tickers.

---

## 4. Pre-Study Calibration, Across-Stock Results & Sector Summary

### 4.1 Pre-Study Calibration (`2022-03-01..2024-02-29`, 503 Sessions)

Using `adjustment=all` daily closes starting `2021-09-01` (ensuring $\ge 120$ prior sessions before `2022-03-01`), each stock's frozen regime threshold $m_i = \text{median}_{u \in [\text{2022-03-01}, \text{2024-02-29}]} \text{vol}_{120\text{d}}(i, u^-)$ was computed over all **`503 / 503`** expected NYSE sessions before touching any 2024–2025 option quote.

- **`MSFT` regime note (`no_high_regime_week`):** `MSFT`'s 2022–2024 pre-study median was **`31.80%`** (reflecting the 2022 tech rate-hike drawdown), whereas throughout the 2024–2025 study period its causal `vol_120d` stayed in **`15.29% – 30.42%`** (median `20.47%`, peaking at `30.42%` on `2025-05-07`). Under the frozen pre-study yardstick, `MSFT` therefore had **0 high-vol weeks** and is retained in all coverage, across-stock, sector, within-sample-median sensitivity, and secondary rising-vs.-falling tables, while excluded from the 8-stock primary high-vs.-low contrast.

### 4.2 Per-Stock Across-Stock Results (`outputs/m1c/m1c_ticker_summary.csv`)

Negative $D$ favors `20d`; positive $D$ favors `60d`; `% Weeks 20d Better` counts only $D < -10^{-9}$ bps (`tie_tolerance_bps = 1e-9`), so weeks where `20d` and `60d` give identical prices up to IEEE-754 noise are ties, not `20d` wins (per-ticker counts of `20d` / `60d` / tied weeks are in the table note below). Dollar and bps MAEs, signed biases, inside-spread rates, and distance outside spread are computed over all valid legs per ticker; paired $D$ uses equal Call+Put averages on paired dates.

| Ticker | Sector | Pre-Study $m_i$ | Study Mean `vol_120d` | Paired Dates | Mean $D_i$ (bps) | Median $D_i$ (bps) | % Weeks 20d Better | 20d MAE (`$/sh` / bps) | 60d MAE (`$/sh` / bps) | 20d / 60d Bias (`$/sh`) | 20d / 60d Inside Spread | 20d / 60d Dist Out All (`$/sh`) |
| :--- | :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **NVDA** | Tech | 58.44% | 50.78% | 88 | +7.78 | +3.45 | 45.45% | $2.683 / 122.2 | **$2.442 / 115.4** | +0.098 / +0.121 | 3.89% / 2.78% | $2.463 / $2.218 |
| **MSFT** | Tech | 31.80% | 22.13% | 80 | +15.72 | +17.46 | 35.00% | $3.600 / 80.2 | **$2.960 / 64.7** | -1.491 / -1.019 | 7.02% / 8.77% | $3.228 / $2.588 |
| **AAPL** | Tech | 29.04% | 27.37% | 91 | +16.09 | +17.65 | 31.87% | $1.679 / 77.1 | **$1.292 / 61.2** | +0.003 / +0.358 | 3.83% / 7.10% | $1.547 / $1.161 |
| **PG** | Staples | 17.58% | 17.37% | 50 | +10.61 | +10.63 | 38.00% | $0.824 / 50.9 | **$0.628 / 39.0** | -0.208 / -0.063 | 13.18% / 13.95% | $0.655 / $0.464 |
| **KO** | Staples | 17.42% | 15.22% | 62 | +9.06 | +3.80 | 29.03% | $0.291 / 43.3 | **$0.225 / 33.6** | -0.147 / -0.105 | 11.56% / 12.93% | $0.231 / $0.166 |
| **PEP** | Staples | 16.85% | 19.26% | 68 | +25.32 | +13.83 | 17.65% | $0.916 / 60.5 | **$0.537 / 34.9** | -0.134 / -0.049 | 9.09% / 17.53% | $0.767 / $0.395 |
| **JNJ** | Health | 17.13% | 16.88% | 48 | +15.35 | +2.25 | 41.67% | $0.921 / 57.3 | **$0.635 / 39.5** | -0.098 / -0.051 | 9.60% / 16.80% | $0.756 / $0.483 |
| **MRK** | Health | 20.12% | 26.11% | 54 | +20.25 | +13.27 | 35.19% | $0.725 / 74.1 | **$0.549 / 54.8** | -0.045 / +0.031 | 15.44% / 17.65% | $0.605 / $0.423 |
| **ABBV** | Health | 21.62% | 25.37% | 64 | +16.66 | +11.52 | 37.50% | $1.533 / 81.6 | **$1.185 / 63.3** | -0.049 / +0.158 | 14.77% / 13.42% | $1.279 / $0.922 |
| **9-Stock Eq.-Wt. Mean** | — | **25.55%** | **24.50%** | **605 tot.** | **+15.21** | — | **34.59%** | **$1.464 / 71.9** | **$1.161 / 56.3** | — | — | — |
| *SPY (Ref., excl.)* | *Ref. ETF* | *18.68%* | *15.85%* | *92* | *+3.34* | *+4.64* | *34.78%* | *$2.778 / 48.1* | *$2.648 / 44.7* | *-0.287 / +0.316* | *1.62% / 3.78%* | *$2.715 / $2.591* |

- **Winner counts per ticker (`20d` / `60d` / tied paired weeks; tie tolerance `1e-9` bps):** `NVDA` 40 / 46 / 2 of 88; `MSFT` 28 / 51 / 1 of 80; `AAPL` 29 / 60 / 2 of 91; `PG` 19 / 29 / 2 of 50; `KO` 18 / 36 / 8 of 62; `PEP` 12 / 51 / 5 of 68; `JNJ` 20 / 25 / 3 of 48; `MRK` 19 / 33 / 2 of 54; `ABBV` 24 / 40 / 0 of 64; 9-stock total 209 / 371 / 25 of 605; `SPY` (reference) 32 / 53 / 7 of 92. The equal-weighted `% Weeks 20d Better` is `34.59%` (`60d`: `60.97%`, ties: `4.44%`). Mean, median, MAE, bias and all contrast/CI figures are unchanged by the tie tolerance (before the correction, tie weeks were counted as `20d` wins for `AAPL`, `KO`, `JNJ`, `MRK` and `SPY` because of $\sim 10^{-13}$ bps rounding noise).
- **Cross-sectional correlation of $(m_i, D_i)$ across the 9 stocks:** Pearson $r = \mathbf{-0.4585}$, Spearman $\rho = \mathbf{-0.2833}$ ($N = 9$, descriptive only).
- **Calls vs. Puts (9 stocks pooled, `1,374` legs):** Calls (`n = 697`) MAE `20d` `$1.5811` (`74.51 bps`) vs. `60d` `$1.2566` (`58.65 bps`), inside-spread `9.47%` vs. `11.76%`; Puts (`n = 677`) MAE `20d` `$1.5305` (`73.16 bps`) vs. `60d` `$1.2312` (`58.10 bps`), inside-spread `9.31%` vs. `11.82%`. Diagnostic flags: `american_exercise_flag = True` (`1,374/1,374`), `ex_dividend_in_window_flag = True` (`455/1,374`), `put_early_exercise_bound_flag = True` (`0/1,374`).

### 4.3 Descriptive Sector Breakdown (`outputs/m1c/m1c_sector_summary.csv`)

Sector `% Weeks 20d Better` values are simple averages of the tie-corrected per-ticker percentages in Table 4.2.

Sector averages are kept strictly **descriptive and separate** from the within-stock volatility test (3 tickers per sector cannot disentangle sector identity from ticker-specific volatility or liquidity).

| Sector | Tickers | Mean Pre-Study $m_i$ | Mean $D$ (bps) | % Weeks 20d Better | Mean 20d MAE (`$/sh` / bps) | Mean 60d MAE (`$/sh` / bps) | Mean High−Low Contrast (bps) |
| :--- | :--- | --: | --: | --: | --: | --: | --: |
| **Technology** | NVDA, MSFT, AAPL | 39.76% | +13.20 | 37.44% | $2.654 / 93.15 | $2.231 / 80.43 | −33.58 *(2 stocks: NVDA, AAPL)* |
| **Consumer Staples** | PG, KO, PEP | 17.28% | +15.00 | 28.23% | $0.677 / 51.59 | $0.463 / 35.86 | +1.11 *(3 stocks)* |
| **Healthcare** | JNJ, MRK, ABBV | 19.62% | +17.42 | 38.12% | $1.060 / 70.99 | $0.790 / 52.53 | +20.09 *(3 stocks)* |
| *Reference (excl.)* | *SPY* | *18.68%* | *+3.34* | *34.78%* | *$2.778 / 48.07* | *$2.648 / 44.70* | *n/a* |

---

## 5. Main Hypothesis Test: Within-Stock High- vs. Low-Volatility Contrast

Each paired `(ticker, date)` row is classified strictly causally as `high_vol` if $\text{vol}_{120\text{d}}(i, d^-) > m_i$, else `low_vol`. For each stock with $\ge 1$ week in both regimes, $\text{contrast}_i = \bar{D}_{i,\text{high}} - \bar{D}_{i,\text{low}}$ (negative supports the hypothesis that higher volatility shifts the advantage toward `20d`). Equal ticker weight is then averaged across the 8 eligible stocks, and uncertainty is evaluated via a **joint calendar-week circular moving-block bootstrap** (`10,000` resamples, `seed = 20260301`) resampling whole calendar weeks simultaneously across all tickers, calls, and puts to preserve cross-stock market-shock correlation and temporal autocorrelation.

### 5.1 Per-Stock Regime Breakdown (`outputs/m1c/summary_metrics.json["hypothesis_primary"]`)

| Ticker | Sector | High-Vol Weeks ($n_{\text{high}}$) | Low-Vol Weeks ($n_{\text{low}}$) | Mean $D_{\text{high}}$ (bps) | Mean $D_{\text{low}}$ (bps) | Contrast $\bar{D}_{\text{high}} - \bar{D}_{\text{low}}$ (bps) | Direction |
| :--- | :--- | --: | --: | --: | --: | --: | :--- |
| **NVDA** | Tech | 21 | 67 | −40.86 | +23.03 | **−63.89** | Shifts toward 20d |
| **MSFT** | Tech | 0 | 80 | — | — | *excluded (`no_high_regime_week`)* | — |
| **AAPL** | Tech | 26 | 65 | +13.75 | +17.03 | **−3.28** | Slight shift toward 20d |
| **PG** | Staples | 20 | 30 | −1.94 | +18.97 | **−20.92** | Shifts toward 20d |
| **KO** | Staples | 17 | 45 | +11.57 | +8.11 | **+3.46** | Shifts toward 60d |
| **PEP** | Staples | 46 | 22 | +32.05 | +11.26 | **+20.78** | Shifts toward 60d |
| **JNJ** | Health | 16 | 32 | +31.54 | +7.26 | **+24.28** | Shifts toward 60d |
| **MRK** | Health | 45 | 9 | +23.29 | +5.04 | **+18.25** | Shifts toward 60d |
| **ABBV** | Health | 49 | 15 | +20.82 | +3.09 | **+17.72** | Shifts toward 60d |
| **Equal-Weight Mean (8 stocks)** | — | **240** | **285** | **+11.28** | **+11.72** | **−0.45** | **Near zero (3 neg / 5 pos)** |

- Primary regime means (`L = 6` joint week-block bootstrap):
  - **`contrast_mean = −0.45 bps`**, bootstrap SE `16.89 bps`, **95% CI `[-32.44, +33.83] bps`**, two-sided **`p = 0.979`**, one-sided negative `p = 0.470`.
  - `high_mean = +11.28 bps`, 95% CI `[-18.88, +43.18] bps`, `p = 0.479`.
  - `low_mean = +11.72 bps`, 95% CI `[+2.73, +21.58] bps`, `p = 0.016` (during calmer low-vol weeks, `60d` outperformed `20d` more consistently across stocks).

### 5.2 Block-Length & Specification Sensitivity

| Test / Specification | Eligible Stocks | Paired Stock-Weeks: Contributing (Available) | Estimate (bps) | Bootstrap SE (bps) | 95% Joint Block CI (bps) | Two-Sided $p$ | One-Sided Neg. $p$ |
| :--- | --: | --: | --: | --: | :---: | --: | --: |
| Primary contrast, $L = 2$ weeks | 8 | 525 (605) | −0.45 | 13.22 | `[−25.73, +26.23]` | 0.972 | 0.487 |
| Primary contrast, $L = 4$ weeks | 8 | 525 (605) | −0.45 | 16.16 | `[−31.25, +31.87]` | 0.978 | 0.482 |
| **Primary contrast, $L = 6$ weeks (primary)** | **8** | **525 (605)** | **−0.45** | **16.89** | **`[−32.44, +33.83]`** | **0.979** | **0.470** |
| Primary contrast, $L = 8$ weeks | 8 | 525 (605) | −0.45 | 16.01 | `[−30.02, +34.06]` | 0.980 | 0.481 |
| Primary contrast, $L = 12$ weeks | 8 | 525 (605) | −0.45 | 13.83 | `[−22.12, +33.73]` | 0.971 | 0.507 |
| **Sensitivity: Common dates (20 weeks, $L = 6$)** | 8 | 160 (180) *(20 wks × 8 contributing; × 9 available)* | **+0.37** | 17.04 | `[−33.50, +33.76]` | 0.981 | 0.507 |
| **Sensitivity: Within-sample ticker median ($L = 6$)** *(non-frozen)* | 9 *(incl. MSFT)* | 605 (605) | **+9.94** | 10.92 | `[−12.06, +30.13]` | 0.369 | 0.808 |

- **Contributing vs. available paired stock-weeks:** *Available* = all paired (stock, week) observations in the sample (`605` primary; `180` = 20 common weeks × 9 stocks; `605` within-sample). *Contributing* = those from stocks that have both regimes and therefore enter the equal-weight contrast (`525` = `240` high + `285` low for the 8 primary stocks; `160` = 20 × 8 for common dates; `605` for the within-sample median, where `MSFT` has both regimes). The difference is `MSFT`'s `80` (primary) or `20` (common-date) paired weeks, which never enter the frozen-yardstick contrast.
- **Common-date sensitivity (`20` calendar weeks where all 9 stocks had valid paired quotes):** Confirms that unequal missingness/spread exclusions between Tech and Staples/Healthcare are **not** driving the null result (`+0.37 bps`, 95% CI `[-33.50, +33.76] bps`, `p = 0.981`; `NVDA` `-67.39 bps`, `PG` `-30.54 bps`, `AAPL` `+6.10 bps`, `KO` `+3.22 bps`, `PEP` `+10.85 bps`, `MRK` `+18.88 bps`, `ABBV` `+30.43 bps`, `JNJ` `+31.40 bps`).
- **Within-sample median sensitivity (clearly non-frozen, uses study median `vol_120d` per ticker):** Includes all 9 stocks (`MSFT +11.59 bps`) and shifts the equal-weighted contrast to **`+9.94 bps`** (`high_mean = +20.18 bps`, `low_mean = +10.23 bps`, 95% CI `[-12.06, +30.13] bps`, `p = 0.369`), with **8 of 9** stocks positive (only `PG` remains negative at `-17.74 bps`; `NVDA` flips to `+16.59 bps` because splitting `NVDA` at its lower in-sample median pools its calmer mid-2024 weeks into `high_vol`).

---

### 5.3 Leave-`NVDA`-Out Diagnostic (Exploratory)

Because `NVDA` is the largest negative contrast (`-63.89 bps`, `21` high-vol weeks, pre-study $m_i = 58.44\%$), the equal-weighted primary contrast was recomputed from the existing per-stock results with `NVDA` removed (`summary_metrics.json["hypothesis_primary"]["leave_nvda_out_diagnostic"]`; no bootstrap, no p-value — **exploratory** only).

| Specification | Stocks | Equal-Weight Contrast (bps) | `high_mean` (bps) | `low_mean` (bps) |
| :--- | --: | --: | --: | --: |
| Primary (frozen) | 8 | **−0.45** | +11.28 | +11.72 |
| Leave-`NVDA`-out | 7 (`AAPL, PG, KO, PEP, JNJ, MRK, ABBV`) | **+8.62** | +18.73 | +10.11 |

Without `NVDA`, the remaining stocks shift toward `60d` in high-volatility weeks (`+8.62 bps`), whereas `NVDA` alone pulls the aggregate contrast toward zero/negative. This is a post-hoc diagnostic on a single outlier stock; the primary 8-stock result (`-0.45 bps`, 95% CI `[-32.44, +33.83]`, `p = 0.979`) is unchanged and remains the pre-specified test.

---

## 6. Secondary Hypothesis Check: Rising vs. Falling Volatility

Clearly labeled as a **secondary check** (separate from the primary `vol_120d > m_i` level test), each paired `(ticker, date)` observation is classified as `rising_vol` iff $\text{vol}_{20\text{d}}(i, t_{k-1}) > \text{vol}_{20\text{d}}(i, t_{k-21})$ — comparing two consecutive **non-overlapping** 20-session realized volatility windows strictly prior to date $d$ — else `falling_vol`. All **9 stocks** have substantial observations in both regimes (`24–40` rising weeks and `22–52` falling weeks per ticker).

| Ticker | Rising Weeks | Falling Weeks | Mean $D_{\text{rising}}$ (bps) | Mean $D_{\text{falling}}$ (bps) | Contrast Rising − Falling (bps) |
| :--- | --: | --: | --: | --: | --: |
| **NVDA** | 40 | 48 | +39.96 | −19.04 | **+59.00** |
| **MSFT** | 40 | 40 | +18.43 | +13.02 | **+5.41** |
| **AAPL** | 39 | 52 | +37.36 | +0.14 | **+37.22** |
| **PG** | 24 | 26 | +14.64 | +6.88 | **+7.77** |
| **KO** | 25 | 37 | +1.32 | +14.29 | **−12.97** |
| **PEP** | 29 | 39 | +31.24 | +20.92 | **+10.32** |
| **JNJ** | 26 | 22 | +17.50 | +12.81 | **+4.69** |
| **MRK** | 30 | 24 | +29.88 | +8.22 | **+21.66** |
| **ABBV** | 28 | 36 | +30.98 | +5.52 | **+25.46** |
| **Equal-Weight Mean (9 stocks)** | **281** | **324** | **+24.59** | **+6.97** | **+17.62** |

- **Joint week-block bootstrap (`L = 6` primary):** Contrast = **`+17.62 bps`** (SE `12.57 bps`, **95% CI `[-5.04, +43.97] bps`**, two-sided **`p = 0.157`**, one-sided negative `p = 0.912`). Rising-vol mean alone is `+24.59 bps` (95% CI `[+9.76, +41.97] bps`, `p = 0.003`); falling-vol mean alone is `+6.97 bps` (95% CI `[-8.45, +20.80] bps`, `p = 0.366`).
- **Block-length sensitivity:** $L = 2$: CI `[+0.11, +36.00]`, $p = 0.055$; $L = 4$: `[-3.44, +40.82]`, $p = 0.121$; $L = 6$: `[-5.04, +43.97]`, $p = 0.157$; $L = 8$: `[-5.90, +46.83]`, $p = 0.190$; $L = 12$: `[-7.61, +50.23]`, $p = 0.246$.
- **Interpretation:** Although not statistically significant at the 5% level under serial-correlation-adjusted block lengths ($L \ge 4$), the direction is notably consistent across stocks (**8 of 9** positive): during *rising* realized volatility, `20d` tends to overshoot market mid quotes more than `60d`, whereas during *falling* realized volatility, `20d` catches up downward faster (`NVDA` falling-vol mean $D = -19.04\text{ bps}$, `AAPL` $+0.14\text{ bps}$).

---

## 7. Real Worked Contract Example in Dollars (`NVDA 2024-06-12` Call)

Taken verbatim from `outputs/m1c/m1c_contract_results.csv` for **`NVDA` on `2024-06-12`** — the **first scheduled Wednesday after `NVDA`'s 10-for-1 split (`2024-06-10`)** and one day after its first post-split `$0.01` ex-dividend date (`2024-06-11`), demonstrating live split-basis and dividend-normalization mechanics in full dollar terms.

### 7.1 Selected Contract & Causal Pricing Inputs (`NVDA 2024-07-12 $125.00 Call`)

| Input / Field | Value | Exact Source / Causal Formula |
| :--- | :--- | :--- |
| Quote date $d$ / Expiry $E^*$ | `2024-06-12` / `2024-07-12` | Calendar DTE = **`30` days** (exact 30-day target; `T = 0.08219178` yr = `30 / 365`, both EDT) |
| Underlying unadjusted spot $S_d$ | **`$125.20`** | Alpaca SIP `adjustment=raw` close on `2024-06-12` (post-split raw basis) |
| Selected ATM strike $K^*$ | **`$125.00`** | Minimizes $\|K - \$125.20\|$ (`S_d / K* = 1.0016`); paired Put parity $S_{\text{imp}} = \$125.2550$ (`+4.39 bps`) |
| Risk-free rate $r(d)$ | **`0.05316155`** (`5.3162%`) | $\ln(1 + 0.0546)$ from lagged 1M Treasury par yield `5.46%` on `2024-06-11` ($\le d - 1$ weekday) |
| Split-normalized TTM dividend $D_{\text{TTM}}(d)$ | **`$0.022 / sh`** | `4` ex-dates in `(2023-06-12, 2024-06-12]`: raw sum `$0.13` (`$0.04 + $0.04 + $0.04` pre-split + `$0.01` post-split); `3` pre-split dividends divided by `10` (`dividend_split_factors = 10;10;10;1`) $\Rightarrow 3 \times \$0.004 + \$0.01 = \$0.022$ |
| Continuous dividend yield $q(d)$ | **`0.00017570`** (`0.0176%`) | $\ln(1 + 0.022 / 125.20)$ |
| Causal trailing volatilities (strictly `< 2024-06-12`, `adj-all`) | **`vol_20d = 49.0728%`**, **`vol_60d = 49.6587%`** | `vol_120d = 49.4633%` ($\le m_{\text{NVDA}} = 58.44\% \Rightarrow$ `low_vol` regime); `vol_20d_lag20 = 61.3247%` ($\Rightarrow$ `falling_vol`) |
| Observed DoltHub EOD quote | **`Bid $5.95 / Ask $6.20`** | **`Mid = $6.075`**, spread `$0.25` (`rel_spread = 4.12% <= 25%`); `size = null`, `quote_freshness_status = "unknown"` |

### 7.2 C++ `bsm_pricer_cli` Outputs & Spread-Aware Scoring (Varying ONLY `--vol`)

| Estimator | Input `--vol` | C++ BSM Price (`$/sh`) | Signed Error vs. Mid (`$/sh`) | Abs Error (`$/sh` / bps of `$125.20`) | Inside `[$5.95, $6.20]`? | Distance Outside Spread (`$/sh`) | Per 100-Share Contract (`$`) |
| :--- | --: | --: | --: | --: | :---: | --: | --: |
| **`20d` vol** | `0.490728` | **`$7.3781`** | `+$1.3031` | **`$1.3031`** (`104.08 bps`) | No (above ask) | `$1.1781` | `$737.81` vs. `$607.50` mid (`+$130.31`) |
| **`60d` vol** | `0.496587` | **`$7.4615`** | `+$1.3865` | **`$1.3865`** (`110.74 bps`) | No (above ask) | `$1.2615` | `$746.15` vs. `$607.50` mid (`+$138.65`) |
| **Difference (`20d − 60d`)** | `−0.586 pts` | **`−$0.0834`** | — | **`−$0.0834` (`−6.66 bps`)** | — | **`−$0.0834`** | **`−$8.34` (slightly favors `20d`)** |

- **Paired-date check:** The matching `NVDA 2024-07-12 $125.00 Put` on `2024-06-12` (`Bid $5.20 / Ask $5.35 / Mid $5.275`) priced at `$6.6349` (`20d`) vs. `$6.7183` (`60d`), giving the identical `D = -6.66 bps` (by European put–call parity) and paired date score `D_id = -6.66 bps`.
- **High-vol contrast illustration in dollars (`NVDA` spike vs. cooldown):** Within `NVDA`'s high-`vol_120d` regime (`vol_120d > 58.44%`), the same mechanics swing violently in opposite directions:
  - *Rising-vol shock (`2025-05-07`, `NVDA 2025-06-06 $117 Call`, $S_d = \$117.06$, `vol_120d = 63.53%`):* `vol_20d` surged to `79.81%` vs. `vol_60d = 68.22%`, while the option quoted `$7.55 / $7.70` (`mid = $7.625`); BSM priced `$10.8761` (`20d`) vs. `$9.3368` (`60d`), so **`60d` beat `20d` by `$1.5394/sh` (`D = +131.50 bps`)**.
  - *Post-shock cooldown (`2025-06-04`, `NVDA 2025-07-03 $142 Call`, $S_d = \$141.92$, `vol_120d = 64.19%`):* `vol_20d` cooled to `37.80%` while `vol_60d` remained stuck at `62.73%`, against a `$5.75 / $5.80` (`mid = $5.775`) quote; BSM priced `$6.2200` (`20d`) vs. `$10.1819` (`60d`), so **`20d` beat `60d` by `$3.9619/sh` (`D = −279.16 bps`)**.

---

## 8. Material Limitations & Interpretation Guardrails

1. **Quote timestamps & quote sizes unknown:** DoltHub `option_chain` lacks per-quote update timestamps and bid/ask sizes (`quote_freshness_status = "unknown"`, `quote_size_present = False`). Stale EOD quotes on less-active single-stock contracts cannot be separated from active 16:00 ET quotes, and the `size >= 1` filter cannot be enforced on the 9 stocks (it remains active on `SPY`).
2. **Unequal quote-filter attrition across sectors:** Enforcing `(ask - bid)/mid <= 25%` without contract switching left `83%–95%` paired-date coverage in Technology (`NVDA, MSFT, AAPL`) vs. `50%–71%` in Consumer Staples and Healthcare (`PG, KO, PEP, JNJ, MRK, ABBV`). While the 20-week common-date sensitivity (`+0.37 bps`, CI `[-33.50, +33.76]`) shows this did not alter the primary null result, common-date power is low (`20` weeks).
3. **European BSM benchmark on American-style single-stock options:** All 9 stocks trade American-style options (`american_exercise_flag = True` on `1,374/1,374` rows), and `455/1,374` legs span a quarterly ex-dividend date inside $(d, E^*]$ (`ex_dividend_in_window_flag = True`). Modeling discrete quarterly dividends as a continuous TTM yield $q$ and omitting American early-exercise value introduces systematic level differences — though holding $S_d, K^*, T, r, q$ identical across `20d` and `60d` partially cancels shared model bias in $D$.
4. **Quarterly earnings cycles (single stocks vs. `SPY`):** Unlike `SPY`, individual stocks undergo four scheduled quarterly earnings announcements per year. Around earnings, 30-day implied volatility rises ahead of the event and drops immediately afterward, whereas trailing close-to-close realized volatility reacts *after* the earnings gap occurs — creating mechanical divergence between historical-vol BSM prices and market mids that is unrelated to persistent volatility-estimator skill.
5. **Small cross-section & single macro window:** Nine stocks across 3 sectors over 22 months (`2024-03..2025-12`) provide limited independent effective observations (`MSFT` never even entered its pre-study high-vol regime). Because stocks co-move during macro shocks (August 2024 carry-trade unwind, April 2025 tariff shock), cross-sectional averaging does not multiply independent sample size — which the joint calendar-week block bootstrap captures via its wide `[-32.44, +33.83] bps` CI.
6. **Observed patterns vs. explanations; not tradable mispricing:** All statistical claims above describe ex-post benchmark fit of a fixed European BSM model fed with close-to-close historical volatility. Suggested explanations (e.g., implied-vol mean reversion during shocks vs. mechanical 60d lag during cooldowns) are hypotheses for future research, not causal proofs or trading signals.

---

## 9. Interpretation, Conclusions & New Exploratory Hypothesis

1. **Preferred baseline: `60d`.** Across all nine equities, `60d` historical volatility produced lower overall pricing errors than `20d` (lower MAE in all 9 names; positive mean $D_i$ in all 9; equal-weighted `+15.21 bps`; `20d` better in only `34.59%` of paired weeks, with `4.44%` ties). We therefore prefer `60d` as the baseline historical-volatility input for estimating option premiums in this benchmark.
2. **Higher volatility does not reliably favor `20d`.** The frozen within-stock test is null (`-0.45 bps`, 95% CI `[-32.44, +33.83]`, `p = 0.979`; 3 of 8 negative). There is only *exploratory* evidence that `20d` becomes more competitive in extreme volatility, and it rests on `NVDA` (`-63.89 bps`), whose high-volatility result remains **exploratory**.
3. **Leave-`NVDA`-out.** Removing `NVDA` shifts the equal-weighted contrast from `-0.45 bps` (8 stocks) to `+8.62 bps` (7 stocks), favoring `60d` even more in higher-volatility periods (§5.3).
4. **Sectors (descriptive).** Mean `60d` advantage: `Technology +13.20 bps`, `Consumer Staples +15.00 bps`, `Healthcare +17.42 bps`; the advantage is smallest in the highest-baseline-volatility sector but not monotonic in $m_i$, and 3 stocks per sector cannot support sector-level inference.
5. **Not tradable mispricing.** All results are ex-post fit statistics of a European BSM benchmark against American-style EOD quotes of unknown timestamp.

> [!NOTE]
> **New exploratory hypothesis (for future investigation, not tested here):** *`20d` becomes preferable only beyond an extreme volatility threshold (`NVDA`'s high-volatility result remains exploratory).* A future study would pre-specify an absolute or percentile volatility threshold (e.g., an upper-tail `vol_120d` level) and test it on a larger, more extreme-volatility sample before any claim is made.

---

## 10. Reproducibility (Windows PowerShell)

All commands run from the repository root with the C++17 pricer built at `.\build\Release\bsm_pricer_cli.exe` and cached raw inputs under git-ignored `.\data\raw\` (hashes recorded in `data/raw/m1c/manifest.json` and `outputs/m1c/summary_metrics.json`):

```powershell
# 1. Reproduce full M1C 9-stock + SPY reference study from local cache (no network, no API keys needed)
.\.venv\Scripts\python.exe -m qtlab_research.m1c_stocks_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1c

# 2. Optional: single-stock or subset run (e.g., NVDA + SPY reference)
.\.venv\Scripts\python.exe -m qtlab_research.m1c_stocks_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1c_nvda --tickers NVDA,SPY

# 3. Verify C++ unit tests (1749/1749) and full Python + real-C++-pricer regression suite (151/151)
.\build\Release\test_bsm.exe
$env:QTLAB_REQUIRE_REAL_PRICER = "1"
.\.venv\Scripts\python.exe -m pytest python/tests -v
```

Generated git-ignored outputs under `outputs/m1c/`: `summary_metrics.json`, `m1c_coverage_table.csv`, `m1c_ticker_summary.csv`, `m1c_sector_summary.csv`, `m1c_contract_results.csv`, `m1c_schedule_log.csv`, and `m1c_high_low_contrast.png`.
