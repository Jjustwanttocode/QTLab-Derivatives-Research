# M2B Empirical Study Report: Causal EWMA Historical Volatility vs. 60d/20d Baselines

- **Tasks:** `M2B-DATA` (full cached run, verification, Markdown & PDF reports, `PROP-M2B-RESULT`; parent `M2B-001`, workstream `trading-research`), `M2B-IMPL` (pure EWMA engine, CLI, regression guards & tests @ `10112a44736e`; chart label refresh @ `d184492daef1`), governed by frozen pre-analysis spec [docs/m2b_spec.md](m2b_spec.md)
- **Branch:** `trading-research/M2B-ewma-volatility-study` (isolated sibling clone `repo-m2b`; `repo` kept read-only)
- **Benchmark Label:** **European BSM benchmark for American-style equity/ETF options**
- **Reference Artifacts:** `outputs/m2b/` (gitignored; 13 CSVs, finite `summary_metrics.json`, 4 PNG charts) and [docs/reports/2026-12-22_m2b_ewma_volatility_study_report.pdf](reports/2026-12-22_m2b_ewma_volatility_study_report.pdf)
- **Incremental Cash Data Budget:** `$0` (`52` cached input files + `2` corporate-action files SHA-256 hashed in `summary_metrics.json`; `13,799` real C++ `bsm_pricer_cli.exe` calls + `2,084` exact memo hits)
- **All 4 Regression Guards:** `Track 1A SPY` (`match`, `max_abs_diff = 0.0`), `M1B SPY` (`match`, `0.0`), `M1C original_9+SPY` (`match`, `0.0`), `M1D combined_15+SPY` (`match`, `0.0`)

> [!IMPORTANT]
> **Framing Disclaimer & Non-Claim Guardrail.** Every Track 2 price, error, and hypothesis test compares a **European Black–Scholes–Merton (BSM) benchmark** fed with **causal historical close-to-close volatility** against **American-style EOD option bid/ask quotes of unknown quote-update timestamp** (`last_quote_time = "unknown"`, `quote_age_seconds = null`, `quote_freshness_status = "unknown"`). DoltHub single-name equity chains omit quote sizes (`quote_size_present = False` on all `2,084` equity legs; `SPY` OptionsDX includes quote sizes on `185` legs). Differences reflect variance risk premia (VRP), scheduled earnings implied-volatility cycles, volatility regime transitions, discrete dividend timing, and European-vs.-American exercise structure. M2B makes **no** fair-value, implied-volatility, VRP, arbitrage, or tradable-mispricing claim. **Same-sample disclosure:** the `2022–2025` `SPY` bars and `2024–2025` `combined_15` option quotes were previously inspected in M1A–M1D for `20d` vs. `60d` (never for EWMA). Primary parameter `lambda = 0.94` is fixed a priori from RiskMetrics (1996); `lambda_pre` is calibrated strictly on `2022-01..2023-11` (`max_target_end_date = 2023-12-29`).

---

## 1. Executive Summary & Bottom Line

> [!NOTE]
> **Bottom line — Primary `H1` (`EWMA(0.94)` vs. `60d` on `combined_15`) is statistically indistinguishable from zero (`-0.15 bps`, 95% CI `[-14.21, +11.62]`, two-sided `p = 0.981`), NOT because exponential weighting failed, but because `lambda = 0.94` conflates *decay shape* with *shorter horizon*.** Across `combined_15`, RiskMetrics `EWMA(0.94)` (center-of-mass lag `15.7` sessions vs. `60d`'s `29.5`) gains during post-spike `cooldown` episodes (`S1`: `-10.63 bps`; Track 1B: `-1.966 vol pts`) but gives back those gains by overshooting during `rising_or_flat` episodes (`S1`: `+14.17 bps`; Track 1B: `+1.795 vol pts`). In the pre-registered secondary **shape-vs.-horizon grid (`S3`)**, **exponential weighting beats equal-weight boxcars at BOTH matched horizons** in both Track 1 and Track 2 — and the strictly pre-2024 calibrated equity decay (`lambda_pre^eq = 0.97`, `CoM = 32.3` vs. `60d`'s `29.5`) beats `60d` on `combined_15` by **`-7.25 bps`** (`95% CI [-14.57, -0.96]`, `p = 0.036`, pooled `-7.96 bps`) in Track 2 and **`-0.989 vol pts`** (`p = 0.020`) in Track 1B OOS (`2024–2025`). However, **secondary tests `S1–S4` are unadjusted diagnostics**, and the Track 2 economic effect is modest against total `77–85 bps` historical-vol BSM error (**equal-stock-weighted:** `-7.25 bps`, `$1.61 -> $1.47/sh`, `-$0.14/sh`, `8.6%` relative; **pooled paired-leg:** `-7.96 bps`, `$1.63 -> $1.48/sh`, `-$0.15/sh`, `9.3%` relative).

### Headline Scorecard (Sign Convention: Negative Favors First Estimator / EWMA)

| Evaluation | Primary / Key Contrast | Point Est. | 95% Block-Bootstrap CI | Two-Sided `p` | Dir. `p(<0)` | Wins / Losses / Ties | Interpretation (Direction / CI / Magnitude) |
| :--- | :--- | --: | :---: | --: | --: | :---: | :--- |
| **Track 2 `H1` (Primary)** | `combined_15`: `EWMA(0.94) - 60d` (`14` stocks, `955` wks) | **`-0.15 bps`** | `[-14.21, +11.62]` (`L=6`) | `0.981` | `0.468` | `409 / 501 / 45` | Favors EWMA slightly; CI spans 0; **null** |
| Track 2 Secondary Baseline | `combined_15`: `EWMA(0.94) - 20d` | **`-19.35 bps`** | `[-25.26, -13.93]` (`L=6`) | `0.0001` | `0.0001` | `617 / 287 / 51` | Strongly favors EWMA; CI < 0; robust all `L`/LOO |
| Track 2 Anchor (M1D) | `combined_15`: `20d - 60d` (`D_bps`) | **`+19.20 bps`** | `[+2.17, +34.48]` (`L=6`) | `0.020` | `0.994` | `350 / 576 / 29` | Favors `60d` (`14/14` equities > 0); CI > 0 |
| Track 2 `S1` Contrast | `combined_15`: `cooldown - rising/flat` (`0.94 vs 60d`) | **`-24.80 bps`** | `[-48.70, -0.39]` (`L=6`) | `0.045` | `0.022` | — | Cooldown shift; nominal at `L=6`, weakens `L>=8` |
| Track 2 `S1` (`add_6`) | `additional_6`: `cooldown - rising/flat` (`0.94 vs 60d`) | **`-51.53 bps`** | `[-91.43, -7.18]` (`L=6`) | `0.014` | `0.0047` | — | Strong cooldown shift; `p < 0.05` all `L` |
| **Track 2 `S3` Long Shape** | `combined_15`: `EWMA(0.97) [=pre] - 60d` | **`-7.25 bps`** | `[-14.57, -0.96]` (`L=6`) | `0.036` | `0.026` | `494 / 405 / 56` | Secondary: favors EWMA; CI < 0 all `L`; modest |
| **Track 2 `S3` Short Shape** | `combined_15`: `EWMA(0.90) - 20d` | **`-11.19 bps`** | `[-18.62, -4.91]` (`L=6`) | `0.0035` | `0.0035` | `529 / 384 / 42` | Secondary: favors EWMA (`14/14` stocks); CI < 0 |
| Track 2 `S3` Centering | `combined_15`: `EWMA(0.94, dem) - EWMA(0.94)` | `+0.09 bps` | `[-0.67, +0.92]` (`L=6`) | `0.821` | `0.597` | `448 / 415 / 92` | Negligible; zero-mean RiskMetrics validated |
| Track 1A (`SPY`, `48` mo) | `EWMA(0.94) - 60d` (vol pts) | `-1.029` | `[-1.961, -0.334]` (`L=3`) | `0.016` | `0.016` | `28 / 20 / 0` | Favors EWMA across `L in {1,2,3,6}`; OOS noisy |
| Track 1B (`combined_15`, `705`) | `EWMA(0.94) - 60d` (vol pts) | `-0.343` | `[-1.253, +0.440]` (`L=3`) | `0.421` | `0.207` | `355 / 350 / 0` | Null overall (cooldown vs. rising cancel) |
| Track 1B Long Shape (`705`) | `EWMA(0.97) [=pre] - 60d` (vol pts) | **`-0.712`** | `[-1.315, -0.178]` (`L=3`) | `0.015` | `0.011` | `372 / 333 / 0` | Favors EWMA; OOS `-0.989` (`p=0.020`) |
| Track 1B Short Shape (`705`) | `EWMA(0.90) - 20d` (vol pts) | **`-1.312`** | `[-2.205, -0.586]` (`L=3`) | `0.0024` | `0.0024` | `376 / 329 / 0` | Favors EWMA; robust all `L` & OOS |

**Plain-English takeaway:** On raw `H1` (`EWMA(0.94)` vs. `60d`), we **cannot reject zero** — so M2B does **not** claim RiskMetrics `0.94` dominates `60d` overall. What the data *does* reveal consistently across both realized-vol forecasting and option-quote benchmarking is a clean **horizon-vs.-shape decomposition**: smooth exponential decay reduces cliff-edge ghost-spike lag relative to equal-weight boxcars of the *same effective horizon* (`0.90` vs. `20d`, `0.97` vs. `60d`). The causal pre-2024 equity decay (`0.97`) preserves `60d`'s low overshoot on rising volatility while capturing cooldown benefits, making `EWMA(0.97)` the strongest candidate baseline upgrade for future **out-of-time (`2026+`) confirmation**.

---

## 2. Regression Verification, Data Coverage & Split-Basis Audit

### 2.1 Baseline Regression Guards (All `status = "match"`, `max_abs_diff = 0.0`)

| Anchor | Reference Source | Tickers Checked | Rows Matched | Tolerance | Max Abs. Diff | Status |
| :--- | :--- | :--- | --: | --: | --: | :---: |
| **Track 1A `SPY`** | In-process `volatility_study.compute_study` & `outputs/m1/spy_vol_forecasts.csv` | `SPY` | `48 / 48` (both) | `0.0` / `<= 1e-12` | **`0.0`** | **`match`** |
| **Track 2 `SPY` (M1B)** | In-process `m1b_quotes_study.run_schedule` & `outputs/m1b/spy_m1b_contract_results.csv` | `SPY` | `185 / 185` (both) | `0.0` / `<= 1e-12` | **`0.0`** | **`match`** |
| **Track 2 M1C** | `outputs/m1c/m1c_contract_results.csv` | `original_9 + SPY` (`10`) | `1,559 / 1,559` | `<= 1e-12` | **`0.0`** | **`match`** |
| **Track 2 M1D** | `outputs/m1d/m1d_contract_results.csv` | `14` equities + `SPY` (`15`) | `2,269 / 2,269` | `0.0` | **`0.0`** | **`match`** |

Additional integrity checks verified programmatically on `outputs/m2b/`:
- **Schedule grid:** `16 x 96 = 1,536` ticker-week log rows (`ok = 1,047`, `partial_single_leg = 175`, `excluded = 314`); DTE range `[25, 32]` days (inside frozen `[21, 45]` DTE window).
- **Option contract rows:** `2,269` valid legs (`2,084` single-name equity legs across `955` paired ticker-weeks + `174` single-leg dates; `185` `SPY` legs across `92` paired weeks + `1` single-leg date).
- **Split-basis & put lower-bound flags:** `n_split_basis_flagged_dates = 0` across all 16 tickers (`0` duplicate collisions, `0` non-standard roots); `put_early_exercise_bound_flag = 0` (`20d/60d`) and `put_early_exercise_bound_flag_ewma = 0` (`EWMA`).
- **EWMA contiguous span & exact sign identity:** Track 1A `N in [104, 1,087]`, Track 1B eligible `N in [104, 1,065]`, Track 2 `N in [629, 1,086]`. Manual recomputation of `10,000 * (|P_A - Mid| - |P_B - Mid|) / S` matches CSV columns `D_ewma094_60`, `D_ewma_097_60`, and `D_ewma_090_20` to `0.0` max absolute difference; `D_ewma_pre_60 == D_ewma_097_60` on all equity rows (`0.0` diff).
- **Quote metadata:** `last_quote_time = "unknown"` and `quote_age_seconds = null` on all `2,269` legs; `quote_size_present = False` on all `2,084` DoltHub equity legs and `True` on all `185` OptionsDX `SPY` legs.

### 2.2 Complete 16-Ticker Track 1 & Track 2 Coverage Table (`m2b_coverage_table.csv`)

| Ticker | Cohort | Track 1 Elig. / Excl. | Track 2 Status | Paired (of 96) | Single-Leg | Excluded (Arch / Miss / Filt) | Valid Legs | Paired % | Cool / Rise Wks | Splits | Basis Flags | `lambda_pre` |
| :--- | :--- | :---: | :---: | --: | --: | :---: | --: | --: | :---: | :---: | --: | --: |
| **NVDA** | `original_9` | `47 / 1` | `ok` | 88 | 4 | 4 (4/0/0) | 180 | 91.67% | `51 / 37` | 2024-06-10:x10 | 0 | `0.97` |
| **MSFT** | `original_9` | `47 / 1` | `ok` | 80 | 11 | 5 (4/0/1) | 171 | 83.33% | `46 / 34` | — | 0 | `0.97` |
| **AAPL** | `original_9` | `47 / 1` | `ok` | 91 | 1 | 4 (4/0/0) | 183 | 94.79% | `48 / 43` | — | 0 | `0.97` |
| **PG** | `original_9` | `47 / 1` | `ok` | 50 | 29 | 17 (4/0/13) | 129 | 52.08% | `27 / 23` | — | 0 | `0.97` |
| **KO** | `original_9` | `47 / 1` | `ok` | 62 | 23 | 11 (5/0/6) | 147 | 64.58% | `38 / 24` | — | 0 | `0.97` |
| **PEP** | `original_9` | `47 / 1` | `ok` | 68 | 18 | 10 (4/0/6) | 154 | 70.83% | `37 / 31` | — | 0 | `0.97` |
| **JNJ** | `original_9` | `47 / 1` | `ok` | 48 | 29 | 19 (4/0/15) | 125 | 50.00% | `23 / 25` | — | 0 | `0.97` |
| **MRK** | `original_9` | `47 / 1` | `ok` | 54 | 28 | 14 (4/0/10) | 136 | 56.25% | `31 / 23` | — | 0 | `0.97` |
| **ABBV** | `original_9` | `47 / 1` | `ok` | 64 | 21 | 11 (4/0/7) | 149 | 66.67% | `39 / 25` | — | 0 | `0.97` |
| **AMD** | `additional_6` | `47 / 1` | `ok` | 91 | 1 | 4 (4/0/0) | 183 | 94.79% | `50 / 41` | — | 0 | `0.97` |
| **TSLA** | `additional_6` | `47 / 1` | `ok` | 92 | 0 | 4 (4/0/0) | 184 | 95.83% | `57 / 35` | 2022-08-25:x3 | 0 | `0.97` |
| **COIN** | `additional_6` | `47 / 1` | `ok` | 30 | 1 | 65 (65/0/0) | 61 | 31.25% | `16 / 14` | — | 0 | `0.97` |
| **PLTR** | `additional_6` | `47 / 1` | `ok` | 66 | 0 | 30 (30/0/0) | 132 | 68.75% | `41 / 25` | — | 0 | `0.97` |
| **MSTR** | `additional_6` | `47 / 1` | **`no_data`** | 0 | 0 | 96 (0/96/0) | 0 | 0.00% | `0 / 0` | 2024-08-08:x10 | 0 | `0.97` |
| **MARA** | `additional_6` | `47 / 1` | `ok` | 71 | 8 | 17 (17/0/0) | 150 | 73.96% | `48 / 23` | — | 0 | `0.97` |
| *SPY (Ref.)* | `reference` | `48 / 0` | `ok` | 92 | 1 | 3 (3/0/0) | 185 | 95.83% | `47 / 45` | — | 0 | `0.88` |
| **15-Stock Total** | **`combined_15`** | **`705 / 15`** | `14 ok / 1 no_data` | **955** | **174** | **311 (157/96/58)** | **2,084** | **66.32%** | `552 / 403` | `3` | **0** | `0.97` |

*`MSTR` note:* `MSTR` participates fully in Track 1B (`47/48` months; `adj-all` bars adjust its `2024-08-08` 10-for-1 split) and in `lambda_pre^eq` calibration, but remains permanently visible as `no_data` (`0/96` rows in DoltHub) in Track 2. All `15` Track 1B exclusions are deterministically `2025-12` (`insufficient_forward_returns(k+20=1107>M-1=1089)`).

---

## 3. Track 1: Realized-Volatility Forecasting (`2022–2025`)

![M2B Track 1 Realized Volatility Comparison](../outputs/m2b/m2b_track1_vol_comparison.png)

*Figure 1 (`outputs/m2b/m2b_track1_vol_comparison.png`, gitignored): Track 1A `SPY` month-end volatility trajectories (left), Track 1B `combined_15` `dMAE = EWMA(0.94) - 60d` across overall/annual/OOS/regimes with `L_month = 3` 95% CIs (center), and strictly pre-2024 `lambda` calibration curves (right).*

### 3.1 Strictly Pre-2024 Causal Decay Calibration (`m2b_track1_lambda_calibration.csv`)

Window: **`2022-01-31` to `2023-11-30`** (`23` month-ends; `max_target_end_date = 2023-12-29`). `2023-12-29` is excluded so zero `2024` closes enter `lambda_pre`. `SPY` calibrates separately (`23` obs); `combined_15` calibrates equal-stock-weighted across all `15` equities incl. `MSTR` (`345` stock-months). No ties occurred (`tie_broken = False` for both scopes).

| `lambda` | Half-Life (sess.) | `CoM_inf` (sess.) | `N_eff_inf` | `SPY` Pre-2024 MAE (vol pts) | `SPY` Selected | `combined_15` Pre-2024 MAE (vol pts) | `combined_15` Selected |
| --: | --: | --: | --: | --: | :---: | --: | :---: |
| **`0.88`** | `5.42` | `7.33` | `15.67` | `2.8530` | **YES** | `12.4995` | no |
| **`0.90`** | `6.58` | `9.00` | `19.00` | `2.9474` | no | `12.2881` | no |
| **`0.92`** | `8.31` | `11.50` | `24.00` | `3.1127` | no | `12.0066` | no |
| **`0.94`** | `11.20` | `15.67` | `32.33` | `3.3500` | no | `11.6525` | no |
| **`0.96`** | `16.98` | `24.00` | `49.00` | `3.6906` | no | `11.4300` | no |
| **`0.97`** | `22.76` | `32.33` | `65.67` | `3.9270` | no | `11.3436` | **YES** |
| **`0.98`** | `34.31` | `49.00` | `99.00` | `4.4622` | no | `11.4214` | no |

Notice the structural contrast: `SPY` selected the **lower grid boundary** `lambda_pre^SPY = 0.88` (rapidly mean-reverting index shocks during `2022–2023`), whereas `combined_15` selected an **interior minimum** `lambda_pre^eq = 0.97` (`11.3436` vs. `11.6525` at `0.94` and `11.4214` at `0.98`) matching `60d`'s effective horizon (`CoM = 32.3` vs. `29.5` sessions).

### 3.2 Panel 1A: `SPY` Monthly Realized-Vol Benchmark (`48/48` Months, `2022-01..2025-12`)

| Period / Regime | Comparison | `N` | MAE A | MAE B | Diff (A−B) | Naive SE / `t` | W / L / T | 95% CI (`L_mo=3`) | `p_2s` | `p_dir(<0)` | In-Sample Calib.? |
| :--- | :--- | --: | --: | --: | --: | :---: | :---: | :---: | --: | --: | :---: |
| `overall_2022_2025` / `all` | `20d_minus_60d` | 48 | `4.716` | `5.627` | **`-0.911`** | `0.800 / -1.14` | `28 / 20 / 0` | `[-2.199, +0.148]` | `0.119` | `0.072` | `False` |
| `overall_2022_2025` / `all` | `ewma_094_minus_60d` | 48 | `4.598` | `5.627` | **`-1.029`** | `0.458 / -2.25` | `28 / 20 / 0` | `[-1.961, -0.334]` | `0.016` | `0.016` | `False` |
| `overall_2022_2025` / `all` | `ewma_094_minus_20d` | 48 | `4.598` | `4.716` | **`-0.118`** | `0.413 / -0.29` | `27 / 21 / 0` | `[-0.660, +0.376]` | `0.631` | `0.306` | `False` |
| `overall_2022_2025` / `all` | `ewma_090_minus_20d` | 48 | `4.220` | `4.716` | **`-0.497`** | `0.404 / -1.23` | `26 / 22 / 0` | `[-1.202, +0.050]` | `0.118` | `0.075` | `False` |
| `overall_2022_2025` / `all` | `ewma_097_minus_60d` | 48 | `5.085` | `5.627` | **`-0.542`** | `0.314 / -1.73` | `30 / 18 / 0` | `[-1.115, -0.102]` | `0.037` | `0.030` | `False` |
| `overall_2022_2025` / `all` | `ewma_pre_minus_60d` | 48 | `4.101` | `5.627` | **`-1.527`** | `0.655 / -2.33` | `30 / 18 / 0` | `[-2.953, -0.417]` | `0.020` | `0.018` | `False` |
| `overall_2022_2025` / `all` | `ewma_094_dem_minus_60d` | 48 | `4.611` | `5.627` | **`-1.016`** | `0.467 / -2.18` | `29 / 19 / 0` | `[-1.946, -0.308]` | `0.018` | `0.017` | `False` |
| `oos_2024_2025` / `all` | `ewma_094_minus_60d` | 24 | `5.950` | `6.996` | **`-1.047`** | `0.864 / -1.21` | `12 / 12 / 0` | `[-2.841, +0.182]` | `0.177` | `0.110` | `False` |
| `oos_2024_2025` / `all` | `ewma_090_minus_20d` | 24 | `5.610` | `6.252` | **`-0.642`** | `0.737 / -0.87` | `14 / 10 / 0` | `[-1.949, +0.329]` | `0.293` | `0.147` | `False` |
| `oos_2024_2025` / `all` | `ewma_097_minus_60d` | 24 | `6.332` | `6.996` | **`-0.665`** | `0.603 / -1.10` | `13 / 11 / 0` | `[-1.769, +0.137]` | `0.158` | `0.102` | `False` |
| `oos_2024_2025` / `all` | `ewma_pre_minus_60d` | 24 | `5.461` | `6.996` | **`-1.535`** | `1.202 / -1.28` | `13 / 11 / 0` | `[-4.327, +0.438]` | `0.212` | `0.117` | `False` |
| `calib_2022_01_2023_11` / `all` | `ewma_pre_minus_60d` | 23 | `2.853` | `4.339` | **`-1.486`** | `0.578 / -2.57` | `16 / 7 / 0` | `[-2.499, -0.448]` | `0.0030` | `0.0015` | `True` |
| `year_2022` / `all` | `ewma_094_minus_60d` | 12 | `4.075` | `5.654` | **`-1.579`** | `0.522 / -3.02` | `9 / 3 / 0` | `[-2.137, -0.927]` | `0.0001` | `0.0001` | `False` |
| `year_2023` / `all` | `ewma_094_minus_60d` | 12 | `2.419` | `2.863` | **`-0.444`** | `0.375 / -1.18` | `7 / 5 / 0` | `[-1.113, +0.115]` | `0.159` | `0.086` | `False` |
| `year_2024` / `all` | `ewma_094_minus_60d` | 12 | `2.912` | `3.182` | **`-0.270`** | `0.521 / -0.52` | `6 / 6 / 0` | `[-1.151, +0.554]` | `0.540` | `0.272` | `False` |
| `year_2025` / `all` | `ewma_094_minus_60d` | 12 | `8.987` | `10.811` | **`-1.824`** | `1.655 / -1.10` | `6 / 6 / 0` | `[-5.018, +0.347]` | `0.200` | `0.115` | `False` |
| `overall_2022_2025` / `cooldown` | `ewma_094_minus_60d` | 23 | `3.777` | `5.507` | **`-1.730`** | `0.853 / -2.03` | `16 / 7 / 0` | `[-3.689, -0.301]` | `0.042` | `0.038` | `False` |
| `overall_2022_2025` / `rising_or_flat` | `ewma_094_minus_60d` | 25 | `5.354` | `5.738` | **`-0.385`** | `0.375 / -1.03` | `12 / 13 / 0` | `[-0.978, +0.329]` | `0.246` | `0.108` | `False` |

*Note:* Track 1A `SPY` `cooldown - rising_or_flat` contrast (`ewma_094_minus_60d`) = **`-1.345 vol pts`** (`95% CI [-3.612, +0.348]`, `p_2s = 0.183`). Across `L_month in {1,2,3,6}`, full-sample `SPY` `ewma_094_minus_60d` keeps 95% CI strictly below zero (`L=1: [-1.992, -0.246] (p2=0.023) | L=2: [-2.100, -0.293] (p2=0.029) | L=3: [-1.961, -0.334] (p2=0.016) | L=6: [-1.831, -0.361] (p2=0.0076)`), whereas OOS `2024–2025` (`N = 24`) spans zero across all `L`. Naive paired `t`-stats are indicative only due to serial dependence.

### 3.3 Panel 1B: `combined_15`, `original_9` & `additional_6` (`47` Months, `2022-01..2025-11`, `MSTR` Included)

Because the Track 1B panel is perfectly balanced (`47` eligible months per stock x `15` stocks = `705` stock-months), equal-stock-weighted and pooled means coincide identically on overall/annual/OOS slices (they differ slightly on regime subsets because each stock's cooldown count varies).

| Cohort | Period / Regime | Comparison | `N` (StksxMo) | MAE A | MAE B | Eq-Wt Diff (Pooled) | W / L / T | 95% CI (`L_mo=3`) | `p_2s` | `p_dir(<0)` |
| :--- | :--- | :--- | --: | --: | --: | :---: | :---: | :---: | --: | --: |
| `combined_15` | `overall_2022_2025` / `all` | `20d_minus_60d` | 705 | `13.658` | `12.197` | **+1.461** (+1.461) | `311 / 394 / 0` | `[+0.262, +2.632]` | `0.017` | `0.992` |
| `combined_15` | `overall_2022_2025` / `all` | `ewma_094_minus_60d` | 705 | `11.854` | `12.197` | **-0.343** (-0.343) | `355 / 350 / 0` | `[-1.253, +0.440]` | `0.421` | `0.207` |
| `combined_15` | `overall_2022_2025` / `all` | `ewma_094_minus_20d` | 705 | `11.854` | `13.658` | **-1.804** (-1.804) | `426 / 279 / 0` | `[-2.491, -1.262]` | `0.0001` | `0.0001` |
| `combined_15` | `overall_2022_2025` / `all` | `ewma_090_minus_60d` | 705 | `12.346` | `12.197` | **+0.149** (+0.149) | `331 / 374 / 0` | `[-1.032, +1.198]` | `0.791` | `0.588` |
| `combined_15` | `overall_2022_2025` / `all` | `ewma_090_minus_20d` | 705 | `12.346` | `13.658` | **-1.312** (-1.312) | `376 / 329 / 0` | `[-2.205, -0.586]` | `0.0024` | `0.0024` |
| `combined_15` | `overall_2022_2025` / `all` | `ewma_097_minus_60d` | 705 | `11.485` | `12.197` | **-0.712** (-0.712) | `372 / 333 / 0` | `[-1.315, -0.178]` | `0.015` | `0.011` |
| `combined_15` | `overall_2022_2025` / `all` | `ewma_094_dem_minus_60d` | 705 | `11.976` | `12.197` | **-0.222** (-0.222) | `345 / 360 / 0` | `[-1.135, +0.580]` | `0.608` | `0.295` |
| `combined_15` | `oos_2024_2025` / `all` | `ewma_094_minus_60d` | 345 | `12.272` | `12.860` | **-0.588** (-0.588) | `176 / 169 / 0` | `[-2.064, +0.675]` | `0.416` | `0.205` |
| `combined_15` | `oos_2024_2025` / `all` | `ewma_090_minus_20d` | 345 | `12.597` | `13.942` | **-1.345** (-1.345) | `183 / 162 / 0` | `[-2.475, -0.500]` | `0.012` | `0.012` |
| `combined_15` | `oos_2024_2025` / `all` | `ewma_097_minus_60d` | 345 | `11.871` | `12.860` | **-0.989** (-0.989) | `184 / 161 / 0` | `[-1.895, -0.227]` | `0.020` | `0.017` |
| `combined_15` | `calib_2022_01_2023_11` / `all` *(IS)* | `ewma_pre_minus_60d` | 345 | `11.344` | `11.755` | **-0.411** (-0.411) | `176 / 169 / 0` | `[-1.249, +0.260]` | `0.297` | `0.147` |
| `combined_15` | `year_2022` / `all` | `ewma_094_minus_60d` | 180 | `12.582` | `13.276` | **-0.695** (-0.695) | `93 / 87 / 0` | `[-2.488, +0.831]` | `0.419` | `0.205` |
| `combined_15` | `year_2023` / `all` | `ewma_094_minus_60d` | 180 | `10.325` | `9.848` | **+0.477** (+0.477) | `86 / 94 / 0` | `[-0.110, +1.082]` | `0.130` | `0.930` |
| `combined_15` | `year_2024` / `all` | `ewma_094_minus_60d` | 180 | `12.116` | `11.563` | **+0.553** (+0.553) | `81 / 99 / 0` | `[-0.722, +1.582]` | `0.349` | `0.818` |
| `combined_15` | `year_2025` / `all` | `ewma_094_minus_60d` | 165 | `12.442` | `14.275` | **-1.833** (-1.833) | `95 / 70 / 0` | `[-3.911, -0.166]` | `0.058` | `0.043` |
| `combined_15` | `overall_2022_2025` / `cooldown` | `ewma_094_minus_60d` | 393 | `11.345` | `13.311` | **-1.966** (-1.904) | `231 / 162 / 0` | `[-3.112, -0.780]` | `0.0009` | `0.0005` |
| `combined_15` | `overall_2022_2025` / `rising_or_flat` | `ewma_094_minus_60d` | 312 | `12.454` | `10.659` | **+1.795** (+1.623) | `124 / 188 / 0` | `[+0.795, +2.983]` | `0.0019` | `0.998` |
| `original_9` | `overall_2022_2025` / `all` | `ewma_094_minus_60d` | 423 | `6.635` | `6.517` | **+0.119** (+0.119) | `199 / 224 / 0` | `[-0.632, +0.743]` | `0.728` | `0.619` |
| `original_9` | `overall_2022_2025` / `all` | `ewma_097_minus_60d` | 423 | `6.322` | `6.517` | **-0.194** (-0.194) | `212 / 211 / 0` | `[-0.607, +0.169]` | `0.327` | `0.167` |
| `original_9` | `oos_2024_2025` / `all` | `ewma_097_minus_60d` | 207 | `6.829` | `7.261` | **-0.432** (-0.432) | `105 / 102 / 0` | `[-1.093, +0.132]` | `0.172` | `0.096` |
| `additional_6` | `overall_2022_2025` / `all` | `ewma_094_minus_60d` | 282 | `19.681` | `20.718` | **-1.036** (-1.036) | `156 / 126 / 0` | `[-2.657, +0.379]` | `0.179` | `0.096` |
| `additional_6` | `overall_2022_2025` / `all` | `ewma_097_minus_60d` | 282 | `19.230` | `20.718` | **-1.488** (-1.488) | `160 / 122 / 0` | `[-2.620, -0.483]` | `0.0069` | `0.0057` |
| `additional_6` | `oos_2024_2025` / `all` | `ewma_097_minus_60d` | 138 | `19.434` | `21.258` | **-1.824** (-1.824) | `79 / 59 / 0` | `[-3.495, -0.255]` | `0.026` | `0.017` |

*(IS) = in-sample calibration window for `ewma_pre` (`lambda_pre^eq = 0.97`). `ewma_pre_minus_60d` is bit-identical to `ewma_097_minus_60d` on all `combined_15` rows; only `oos_2024_2025` is out-of-sample for `ewma_pre`.*

**Track 1B within-stock regime contrast (`cooldown - rising_or_flat`, `overall_eligible`):**
- `combined_15`: `EWMA(0.94) - 60d` = **`-3.761`** (`[-5.456, -2.133]`, `p_2s = 0.0001`); `EWMA(0.97) - 60d` = `-2.049` (`p_2s = 0.0001`); `20d - 60d` = `-5.859` (`p_2s = 0.0002`).
- `original_9`: `EWMA(0.94) - 60d` = **`-2.062`** (`[-3.385, -0.966]`, `p_2s = 0.0016`); `EWMA(0.97) - 60d` = `-0.951` (`p_2s = 0.0070`); `20d - 60d` = `-2.701` (`p_2s = 0.015`).
- `additional_6`: `EWMA(0.94) - 60d` = **`-6.309`** (`[-9.623, -3.049]`, `p_2s = 0.0003`); `EWMA(0.97) - 60d` = `-3.696` (`p_2s = 0.0001`); `20d - 60d` = `-10.597` (`p_2s = 0.0003`).

**Track 1B `L_month in {1, 2, 3, 6}` sensitivity (`combined_15`):**
- `overall_2022_2025` `ewma_094_minus_60d`: L=1: [-1.167, +0.448] (p2=0.415) | L=2: [-1.298, +0.481] (p2=0.445) | L=3: [-1.253, +0.440] (p2=0.421) | L=6: [-1.263, +0.497] (p2=0.452)
- `overall_2022_2025` `ewma_097_minus_60d`: L=1: [-1.258, -0.201] (p2=0.0080) | L=2: [-1.349, -0.170] (p2=0.019) | L=3: [-1.315, -0.178] (p2=0.015) | L=6: [-1.342, -0.126] (p2=0.022)
- `oos_2024_2025` `ewma_097_minus_60d`: L=1: [-1.868, -0.197] (p2=0.021) | L=2: [-1.950, -0.186] (p2=0.028) | L=3: [-1.895, -0.227] (p2=0.020) | L=6: [-1.916, -0.139] (p2=0.025)
- `overall_2022_2025` `ewma_090_minus_20d`: L=1: [-2.164, -0.554] (p2=0.0017) | L=2: [-2.180, -0.573] (p2=0.0028) | L=3: [-2.205, -0.586] (p2=0.0024) | L=6: [-2.125, -0.597] (p2=0.0012)

**Track 1B per-stock summary (`47` eligible months each, incl. `MSTR`):**

| Ticker | Cohort | `20d` MAE | `60d` MAE | `EWMA(0.94)` MAE | `EWMA(0.97)` MAE | `0.94 - 60d` | `0.97 - 60d` | Cool / Rise Mo. |
| :--- | :--- | --: | --: | --: | --: | --: | --: | :---: |
| **AMD** | `additional_6` | `16.689` | `14.096` | `13.556` | `13.071` | `-0.540` | `-1.025` | `26 / 21` |
| **COIN** | `additional_6` | `23.849` | `22.545` | `20.187` | `19.838` | `-2.357` | `-2.707` | `25 / 22` |
| **MARA** | `additional_6` | `31.374` | `26.366` | `26.283` | `24.769` | `-0.084` | `-1.597` | `30 / 17` |
| **MSTR** | `additional_6` | `26.485` | `27.153` | `22.793` | `23.765` | `-4.360` | `-3.387` | `24 / 23` |
| **PLTR** | `additional_6` | `26.231` | `19.314` | `21.127` | `20.211` | `+1.813` | `+0.897` | `31 / 16` |
| **TSLA** | `additional_6` | `15.333` | `14.834` | `14.143` | `13.725` | `-0.691` | `-1.109` | `23 / 24` |
| **AAPL** | `original_9` | `8.057` | `9.029` | `7.646` | `8.086` | `-1.383` | `-0.943` | `24 / 23` |
| **ABBV** | `original_9` | `8.714` | `7.230` | `7.508` | `7.092` | `+0.278` | `-0.138` | `28 / 19` |
| **JNJ** | `original_9` | `5.633` | `4.705` | `5.202` | `4.800` | `+0.497` | `+0.095` | `28 / 19` |
| **KO** | `original_9` | `4.606` | `4.169` | `3.948` | `3.848` | `-0.221` | `-0.321` | `26 / 21` |
| **MRK** | `original_9` | `6.749` | `5.556` | `6.141` | `5.327` | `+0.585` | `-0.229` | `22 / 25` |
| **MSFT** | `original_9` | `6.203` | `6.087` | `6.080` | `6.003` | `-0.007` | `-0.084` | `26 / 21` |
| **NVDA** | `original_9` | `14.961` | `13.044` | `14.218` | `13.132` | `+1.174` | `+0.088` | `28 / 19` |
| **PEP** | `original_9` | `5.807` | `4.830` | `5.015` | `4.712` | `+0.185` | `-0.118` | `27 / 20` |
| **PG** | `original_9` | `4.181` | `3.999` | `3.960` | `3.900` | `-0.039` | `-0.099` | `25 / 22` |

---

## 4. Track 2 Primary Result (`H1`) & Cohort Baselines (`2024-03..2025-12`)

![M2B Track 2 Primary and Cooldown](../outputs/m2b/m2b_track2_primary_and_cooldown.png)

*Figure 2 (`outputs/m2b/m2b_track2_primary_and_cooldown.png`, gitignored): Track 2 cohort comparison of `EWMA(0.94)` vs. `60d`, `EWMA(0.94)` vs. `20d`, and retained M1D anchor `20d` vs. `60d` (left), plus per-stock `S1` `cooldown` vs. `rising_or_flat` means (right; `MSTR = no_data`, single centered `n/a`).*

### 4.1 Primary `H1` & Cohort Comparison (`m2b_cohort_summary.csv`)

| Cohort | Score | Stks | Paired Wks (Cal.) | Eq-Wt Mean (bps) | Pooled (bps) | W / L / T (% W) | MAE A (`$` / bps) | MAE B (`$` / bps) | Bias A / B (`$`) | Inside Sprd A / B | 95% CI (`L=6`) | `p_2s` | `p_dir(<0)` |
| :--- | :--- | --: | :---: | --: | --: | :---: | :---: | :---: | :---: | :---: | :---: | --: | --: |
| **`combined_15`** | `D_ewma094_60` | 14 | 955 (92) | **`-0.15`** | `+0.01` | `409 / 501 / 45` (42.8%) | `$1.60` / `85.45` | `$1.63` / `85.44` | `+0.16` / `+0.35` | `7.6%` / `9.0%` | `[-14.21, +11.62]` | `0.981` | `0.468` |
| `original_9` | `D_ewma094_60` | 9 | 605 (92) | **`+1.97`** | `+1.25` | `245 / 318 / 42` (40.5%) | `$1.33` / `61.06` | `$1.30` / `59.81` | `-0.16` / `-0.06` | `9.2%` / `10.2%` | `[-7.07, +8.93]` | `0.642` | `0.648` |
| `additional_6` | `D_ewma094_60` | 5 | 350 (92) | **`-3.98`** | `-2.13` | `164 / 183 / 3` (46.9%) | `$2.05` / `127.62` | `$2.20` / `129.75` | `+0.73` / `+1.07` | `5.0%` / `6.7%` | `[-28.50, +18.67]` | `0.734` | `0.358` |
| `SPY` | `D_ewma094_60` | 1 | 92 (92) | **`-4.55`** | `-4.55` | `41 / 42 / 9` (44.6%) | `$2.34` / `40.35` | `$2.66` / `44.90` | `+0.09` / `+0.32` | `2.7%` / `3.8%` | `[-24.53, +11.48]` | `0.630` | `0.294` |
| `combined_15` | `D_ewma094_20` | 14 | 955 (92) | **`-19.35`** | `-19.71` | `617 / 287 / 51` (64.6%) | `$1.60` / `85.45` | `$1.93` / `105.16` | `+0.16` / `+0.02` | `7.6%` / `7.3%` | `[-25.26, -13.93]` | `0.0001` | `0.0001` |
| `original_9` | `D_ewma094_20` | 9 | 605 (92) | **`-13.23`** | `-13.82` | `393 / 167 / 45` (65.0%) | `$1.33` / `61.06` | `$1.61` / `74.88` | `-0.16` / `-0.25` | `9.2%` / `8.5%` | `[-18.26, -8.71]` | `0.0001` | `0.0001` |
| `additional_6` | `D_ewma094_20` | 5 | 350 (92) | **`-30.38`** | `-29.90` | `224 / 120 / 6` (64.0%) | `$2.05` / `127.62` | `$2.48` / `157.51` | `+0.73` / `+0.49` | `5.0%` / `5.3%` | `[-43.03, -19.44]` | `0.0002` | `0.0002` |
| `SPY` | `D_ewma094_20` | 1 | 92 (92) | **`-7.89`** | `-7.89` | `61 / 25 / 6` (66.3%) | `$2.34` / `40.35` | `$2.79` / `48.24` | `+0.09` / `-0.29` | `2.7%` / `1.6%` | `[-16.17, +1.81]` | `0.081` | `0.030` |
| `combined_15` | `D_bps` | 14 | 955 (92) | **`+19.20`** | `+19.72` | `350 / 576 / 29` (36.6%) | `$1.93` / `105.16` | `$1.63` / `85.44` | `+0.02` / `+0.35` | `7.3%` / `9.0%` | `[+2.17, +34.48]` | `0.020` | `0.994` |
| `original_9` | `D_bps` | 9 | 605 (92) | **`+15.21`** | `+15.07` | `209 / 371 / 25` (34.5%) | `$1.61` / `74.88` | `$1.30` / `59.81` | `-0.25` / `-0.06` | `8.5%` / `10.2%` | `[+4.54, +25.24]` | `0.0061` | `1.000` |
| `additional_6` | `D_bps` | 5 | 350 (92) | **`+26.39`** | `+27.76` | `141 / 205 / 4` (40.3%) | `$2.48` / `157.51` | `$2.20` / `129.75` | `+0.49` / `+1.07` | `5.3%` / `6.7%` | `[-4.72, +55.77]` | `0.089` | `0.959` |
| `SPY` | `D_bps` | 1 | 92 (92) | **`+3.34`** | `+3.34` | `32 / 53 / 7` (34.8%) | `$2.79` / `48.24` | `$2.66` / `44.90` | `-0.29` / `+0.32` | `1.6%` / `3.8%` | `[-24.23, +26.35]` | `0.798` | `0.576` |

*Basis note (Tables 4.1 vs. 4.3):* Table 4.1 (`m2b_cohort_summary.csv`) reports `MAE ($ / bps)` over **paired-date legs only** (e.g., `SPY` `60d` = `44.90 bps`), whereas Table 4.3 (`m2b_ticker_summary.csv`) reports `MAE (bps)` over **all valid legs including single-leg dates** (e.g., `SPY` `60d` = `44.70 bps`; `NVDA` `115.39` vs. `114.58 bps` paired).

### 4.2 Block-Length Sensitivity (`L in {2, 4, 6, 8, 12}` Calendar Weeks, `10,000` Joint Resamples)

| Cohort | Score | Point (bps) | `L = 2` | `L = 4` | **`L = 6` (Primary)** | `L = 8` | `L = 12` |
| :--- | :--- | --: | :---: | :---: | :---: | :---: | :---: |
| `combined_15` | `D_ewma094_60` | `-0.15` | [-9.80, +8.80]; p2=0.977 / pd=0.474 | [-12.84, +10.88]; p2=0.982 / pd=0.470 | **[-14.21, +11.62]; p2=0.981 / pd=0.468** | [-14.48, +11.49]; p2=0.984 / pd=0.465 | [-14.14, +11.81]; p2=0.982 / pd=0.485 |
| `original_9` | `D_ewma094_60` | `+1.97` | [-4.83, +8.01]; p2=0.554 / pd=0.711 | [-6.59, +9.09]; p2=0.630 / pd=0.664 | **[-7.07, +8.93]; p2=0.642 / pd=0.648** | [-6.86, +8.44]; p2=0.640 / pd=0.643 | [-6.00, +8.14]; p2=0.605 / pd=0.671 |
| `additional_6` | `D_ewma094_60` | `-3.98` | [-20.72, +12.61]; p2=0.650 / pd=0.316 | [-25.81, +16.49]; p2=0.710 / pd=0.346 | **[-28.50, +18.67]; p2=0.734 / pd=0.358** | [-29.13, +19.08]; p2=0.750 / pd=0.366 | [-29.38, +20.47]; p2=0.747 / pd=0.383 |
| `SPY` | `D_ewma094_60` | `-4.55` | [-18.18, +8.28]; p2=0.491 / pd=0.244 | [-21.98, +11.10]; p2=0.587 / pd=0.281 | **[-24.53, +11.48]; p2=0.630 / pd=0.294** | [-25.21, +11.00]; p2=0.639 / pd=0.290 | [-23.67, +9.43]; p2=0.625 / pd=0.281 |
| `combined_15` | `D_ewma094_20` | `-19.35` | [-25.39, -13.59]; p2=0.0001 / pd=0.0001 | [-25.51, -13.66]; p2=0.0001 / pd=0.0001 | **[-25.26, -13.93]; p2=0.0001 / pd=0.0001** | [-25.25, -14.21]; p2=0.0002 / pd=0.0002 | [-25.95, -14.13]; p2=0.0003 / pd=0.0003 |
| `combined_15` | `D_bps` | `+19.20` | [+6.44, +31.61]; p2=0.0034 / pd=0.999 | [+3.20, +34.17]; p2=0.015 / pd=0.995 | **[+2.17, +34.48]; p2=0.020 / pd=0.994** | [+2.13, +34.35]; p2=0.018 / pd=0.996 | [+3.50, +34.88]; p2=0.020 / pd=0.990 |
| `combined_15` | `D_ewma_097_60` | `-7.25` | [-12.42, -2.23]; p2=0.0053 / pd=0.0034 | [-13.91, -1.45]; p2=0.023 / pd=0.017 | **[-14.57, -0.96]; p2=0.036 / pd=0.026** | [-14.88, -0.81]; p2=0.044 / pd=0.031 | [-14.65, -0.56]; p2=0.043 / pd=0.028 |
| `original_9` | `D_ewma_097_60` | `-4.92` | [-8.65, -1.58]; p2=0.0078 / pd=0.0066 | [-9.62, -1.12]; p2=0.023 / pd=0.020 | **[-9.98, -0.98]; p2=0.031 / pd=0.028** | [-9.99, -1.02]; p2=0.034 / pd=0.029 | [-9.99, -0.87]; p2=0.033 / pd=0.029 |
| `additional_6` | `D_ewma_097_60` | `-11.44` | [-20.50, -2.13]; p2=0.014 / pd=0.0064 | [-22.82, -0.72]; p2=0.044 / pd=0.025 | **[-23.80, -0.02]; p2=0.060 / pd=0.035** | [-24.45, +0.33]; p2=0.071 / pd=0.041 | [-23.62, +0.49]; p2=0.064 / pd=0.033 |
| `combined_15` | `D_ewma_090_20` | `-11.19` | [-18.48, -4.65]; p2=0.0022 / pd=0.0020 | [-18.49, -4.92]; p2=0.0032 / pd=0.0032 | **[-18.62, -4.91]; p2=0.0035 / pd=0.0035** | [-19.48, -5.35]; p2=0.0092 / pd=0.0092 | [-20.78, -5.41]; p2=0.016 / pd=0.016 |
| `combined_15` | `D_ewma_pre_vs_094` | `-7.09` | [-12.33, -1.65]; p2=0.0100 / pd=0.0040 | [-13.53, -0.17]; p2=0.038 / pd=0.015 | **[-13.82, +0.48]; p2=0.052 / pd=0.019** | [-13.63, +0.33]; p2=0.047 / pd=0.016 | [-13.53, -0.02]; p2=0.040 / pd=0.016 |

### 4.3 Per-Ticker Summary Table (`m2b_ticker_summary.csv`, All 16 Tickers)

| Ticker | Cohort | Paired Wks | `D_ewma094_60` (W/L/T) | `D_ewma094_20` (W/L/T) | `D_bps` (`20d−60d`) | MAE `60d` / `0.94` / `0.97` (bps) | `Cool` Mean | `Rise/Flat` Mean | Contrast (`C−R`) |
| :--- | :--- | --: | :---: | :---: | --: | :---: | --: | --: | --: |
| **NVDA** | `original_9` | 88 | `-15.66` (45 / 41 / 2) | `-23.44` (56 / 30 / 2) | `+7.78` | `115.39` / `100.22` / `94.05` | `-30.60` | `+4.94` | `-35.54` |
| **MSFT** | `original_9` | 80 | `+5.33` (31 / 48 / 1) | `-10.39` (52 / 26 / 2) | `+15.72` | `64.68` / `69.76` / `61.29` | `+5.46` | `+5.16` | `+0.29` |
| **AAPL** | `original_9` | 91 | `-0.17` (38 / 52 / 1) | `-16.26` (63 / 28 / 0) | `+16.09` | `61.23` / `60.98` / `52.60` | `-16.55` | `+18.12` | `-34.67` |
| **PG** | `original_9` | 50 | `+1.10` (21 / 23 / 6) | `-9.50` (31 / 12 / 7) | `+10.61` | `39.01` / `41.04` / `35.35` | `-0.18` | `+2.61` | `-2.79` |
| **KO** | `original_9` | 62 | `+3.48` (16 / 31 / 15) | `-5.58` (37 / 12 / 13) | `+9.06` | `33.64` / `37.58` / `33.00` | `+7.00` | `-2.10` | `+9.10` |
| **PEP** | `original_9` | 68 | `+14.51` (16 / 41 / 11) | `-10.81` (45 / 16 / 7) | `+25.32` | `34.92` / `49.83` / `40.58` | `+15.72` | `+13.06` | `+2.66` |
| **JNJ** | `original_9` | 48 | `+2.35` (19 / 27 / 2) | `-13.01` (29 / 12 / 7) | `+15.35` | `39.49` / `44.03` / `38.08` | `+3.23` | `+1.53` | `+1.71` |
| **MRK** | `original_9` | 54 | `+8.15` (25 / 27 / 2) | `-12.10` (33 / 17 / 4) | `+20.25` | `54.81` / `61.93` / `52.37` | `+6.05` | `+10.98` | `-4.94` |
| **ABBV** | `original_9` | 64 | `-1.33` (34 / 28 / 2) | `-17.99` (47 / 14 / 3) | `+16.66` | `63.30` / `65.05` / `56.70` | `-11.23` | `+14.12` | `-25.35` |
| **AMD** | `additional_6` | 91 | `-8.31` (40 / 50 / 1) | `-18.48` (59 / 31 / 1) | `+10.17` | `109.18` / `101.44` / `94.35` | `-40.06` | `+30.42` | `-70.48` |
| **TSLA** | `additional_6` | 92 | `-1.49` (46 / 45 / 1) | `-29.86` (60 / 30 / 2) | `+28.36` | `121.61` / `120.12` / `112.89` | `-31.55` | `+47.45` | `-79.00` |
| **COIN** | `additional_6` | 30 | `-25.45` (16 / 13 / 1) | `-29.09` (18 / 11 / 1) | `+3.64` | `158.33` / `133.80` / `148.15` | `-42.71` | `-5.72` | `-36.99` |
| **PLTR** | `additional_6` | 66 | `+35.79` (24 / 42 / 0) | `-24.71` (36 / 29 / 1) | `+60.50` | `131.68` / `167.47` / `141.86` | `-3.43` | `+100.12` | `-103.56` |
| **MSTR** | `additional_6` | **0** | `no_data` | `no_data` | `no_data` | — | — | — | — |
| **MARA** | `additional_6` | 71 | `-20.45` (38 / 33 / 0) | `-49.74` (51 / 19 / 1) | `+29.29` | `152.56` / `132.17` / `121.52` | `-9.96` | `-42.33` | `+32.37` |
| *SPY (Ref.)* | `reference` | 92 | `-4.55` (41 / 42 / 9) | `-7.89` (61 / 25 / 6) | `+3.34` | `44.70` / `40.20` / `39.21` | `-14.02` | `+5.34` | `-19.36` |

---

## 5. Pre-Registered Secondary Diagnostics (`S1–S4`, Unadjusted)

All `S1–S4` `p`-values are **unadjusted diagnostic checks** (`docs/m2b_spec.md` §4.4–4.5), not Holm-adjusted confirmatory tests.

### 5.1 `S1`: Ghost-Spike Contrast — `cooldown` (`vol_20d < vol_60d`) vs. `rising_or_flat` (`vol_20d >= vol_60d`)

| Cohort | Score | Stks | `Cooldown` Wks / Mean (CI; `p_2s`) | `Rising/Flat` Wks / Mean (CI; `p_2s`) | Within-Stock Contrast `C − R` (bps) | 95% CI (`L=6`) | `p_2s` | `p_dir(<0)` | `L=8` / `L=12` `p_2s` |
| :--- | :--- | --: | :---: | :---: | --: | :---: | --: | --: | :---: |
| `combined_15` | `D_ewma094_60` | 14 | 552: `-10.63` ([-29.69, +6.73]; `0.271`) | 403: `+14.17` ([-0.07, +27.57]; `0.044`) | **`-24.80`** | `[-48.70, -0.39]` | `0.045` | `0.022` | `0.060` / `0.096` |
| `combined_15` | `D_ewma094_20` | 14 | 552: `-14.18` ([-20.88, -5.99]; `0.0007`) | 403: `-25.78` ([-40.92, -12.04]; `0.0003`) | **`+11.61`** | `[-5.49, +31.95]` | `0.216` | `0.881` | `0.239` / `0.267` |
| `combined_15` | `D_bps` | 14 | 552: `+3.55` ([-22.40, +26.28]; `0.782`) | 403: `+39.95` ([+13.89, +65.09]; `0.0012`) | **`-36.40`** | `[-77.56, +3.18]` | `0.080` | `0.044` | `0.102` / `0.143` |
| `original_9` | `D_ewma094_60` | 9 | 340: `-2.35` ([-17.22, +9.60]; `0.745`) | 265: `+7.60` ([+0.04, +15.92]; `0.060`) | **`-9.95`** | `[-28.61, +5.99]` | `0.257` | `0.135` | `0.296` / `0.351` |
| `original_9` | `D_ewma094_20` | 9 | 340: `-11.10` ([-16.51, -5.04]; `0.0003`) | 265: `-15.90` ([-26.80, -6.40]; `0.0022`) | **`+4.80`** | `[-7.18, +18.57]` | `0.474` | `0.753` | `0.475` / `0.472` |
| `original_9` | `D_bps` | 9 | 340: `+8.75` ([-8.36, +22.43]; `0.282`) | 265: `+23.50` ([+6.91, +42.22]; `0.0082`) | **`-14.75`** | `[-43.04, +10.00]` | `0.277` | `0.150` | `0.316` / `0.360` |
| `additional_6` | `D_ewma094_60` | 5 | 212: `-25.54` ([-54.43, +4.39]; `0.089`) | 138: `+25.99` ([-3.56, +53.78]; `0.076`) | **`-51.53`** | `[-91.43, -7.18]` | `0.014` | `0.0047` | `0.023` / `0.034` |
| `additional_6` | `D_ewma094_20` | 5 | 212: `-19.72` ([-35.96, -2.31]; `0.021`) | 138: `-43.57` ([-73.01, -17.11]; `0.0026`) | **`+23.85`** | `[-9.80, +62.61]` | `0.192` | `0.896` | `0.212` / `0.246` |
| `additional_6` | `D_bps` | 5 | 212: `-5.82` ([-50.34, +37.27]; `0.792`) | 138: `+69.56` ([+20.12, +113.89]; `0.0033`) | **`-75.38`** | `[-146.69, -0.68]` | `0.042` | `0.018` | `0.055` / `0.079` |
| `SPY` | `D_ewma094_60` | 1 | 47: `-14.02` ([-46.13, +10.72]; `0.392`) | 45: `+5.34` ([-8.76, +25.84]; `0.591`) | **`-19.36`** | `[-57.91, +13.29]` | `0.307` | `0.142` | `0.344` / `0.410` |
| `SPY` | `D_ewma094_20` | 1 | 47: `-2.77` ([-16.97, +18.07]; `0.771`) | 45: `-13.23` ([-30.04, -1.54]; `0.059`) | **`+10.47`** | `[-12.14, +41.90]` | `0.481` | `0.780` | `0.521` / `0.548` |
| `SPY` | `D_bps` | 1 | 47: `-11.25` ([-57.85, +23.65]; `0.617`) | 45: `+18.58` ([-6.66, +54.63]; `0.254`) | **`-29.83`** | `[-92.94, +22.48]` | `0.337` | `0.158` | `0.385` / `0.445` |

Every equity and `SPY` had paired weeks in *both* regimes (`stocks_missing_a_regime = {}` across all cohorts). For `D_ewma094_60`, `combined_15` shows a `-24.80 bps` within-stock cooldown shift (`p_2s = 0.0446` at `L=6`, drifting to `0.0605` at `L=8` and `0.0960` at `L=12`), driven strongly by `additional_6` (`-51.53 bps`, `p_2s = 0.0145`, remaining `< 0.05` across every `L in {2,4,6,8,12}`: `L=12` CI `[-98.62, -2.30]`, `p_2s = 0.0337`), while `original_9` (`-9.95 bps`) and `SPY` (`-19.36 bps`) point in the same direction with wide CIs.

![M2B Track 2 Buckets and Lambda](../outputs/m2b/m2b_track2_buckets_and_lambda.png)

*Figure 3 (`outputs/m2b/m2b_track2_buckets_and_lambda.png`, gitignored): `S2` `D_ewma094_60` across the 4 fixed causal `vol_120d` buckets with `!` marking sparsity/concentration flags (left), and `S3` orthogonal shape-vs.-horizon & centering contrasts on `combined_15` (right).*

### 5.2 `S2`: Four Fixed Causal `vol_120d` Volatility Buckets (`m2b_bucket_summary.csv`)

| Cohort | Bucket | Stks | Wks (Cal.) | Eq-Wt `0.94−60d` (bps) | Pooled | W / L / T | 95% CI (`L=6`) | `p_2s` | `0.94−20d` Eq-Wt | `20d−60d` Eq-Wt (Pooled) | Sparsity / Conc. Flags |
| :--- | :--- | --: | :---: | --: | --: | :---: | :---: | --: | --: | :---: | :--- |
| `additional_6` | `below_20pct` | 0 | 0 (0) | **`—`** | `—` | `0 / 0 / 0` | `—` | `—` | `—` | `—` (`—`) | `no_observations;sparse_stocks(<3);sparse_ticker_weeks(<15);sparse_calendar_weeks(<10)` |
| `additional_6` | `20_to_40pct` | 0 | 0 (0) | **`—`** | `—` | `0 / 0 / 0` | `—` | `—` | `—` | `—` (`—`) | `no_observations;sparse_stocks(<3);sparse_ticker_weeks(<15);sparse_calendar_weeks(<10)` |
| `additional_6` | `40_to_60pct` | 4 | 147 (92) | **`-12.13`** | `+8.92` | `61 / 85 / 1` | `[-33.18, +54.74]` | `0.549` | `-45.89` | `+33.76` (`+35.47`) | `concentrated_single_ticker(>50pct);min_ticker_weeks_below_5` |
| `additional_6` | `at_least_60pct` | 5 | 203 (77) | **`-26.37`** | `-10.13` | `103 / 98 / 2` | `[-64.19, +9.76]` | `0.170` | `-14.42` | `-11.95` (`+22.18`) | `min_ticker_weeks_below_5` |
| `original_9` | `below_20pct` | 8 | 242 (84) | **`+2.10`** | `+4.01` | `86 / 127 / 29` | `[-2.16, +7.26]` | `0.361` | `-4.74` | `+6.84` (`+10.26`) | `*(none)*` |
| `original_9` | `20_to_40pct` | 9 | 276 (85) | **`+0.80`** | `+6.99` | `114 / 151 / 11` | `[-8.45, +12.66]` | `0.893` | `-12.98` | `+13.78` (`+24.88`) | `min_ticker_weeks_below_5` |
| `original_9` | `40_to_60pct` | 2 | 68 (66) | **`-39.12`** | `-7.33` | `31 / 35 / 2` | `[-74.70, +20.12]` | `0.169` | `-3.11` | `-36.00` (`+9.30`) | `sparse_stocks(<3);concentrated_single_ticker(>50pct)` |
| `original_9` | `at_least_60pct` | 1 | 19 (19) | **`-86.49`** | `-86.49` | `14 / 5 / 0` | `[-152.42, +17.80]` | `0.046` | `-40.93` | `-45.56` (`-45.56`) | `sparse_stocks(<3);concentrated_single_ticker(>50pct)` |
| `combined_15` | `below_20pct` | 8 | 242 (84) | **`+2.10`** | `+4.01` | `86 / 127 / 29` | `[-2.16, +7.26]` | `0.361` | `-4.74` | `+6.84` (`+10.26`) | `*(none)*` |
| `combined_15` | `20_to_40pct` | 9 | 276 (85) | **`+0.80`** | `+6.99` | `114 / 151 / 11` | `[-8.45, +12.66]` | `0.893` | `-12.98` | `+13.78` (`+24.88`) | `min_ticker_weeks_below_5` |
| `combined_15` | `40_to_60pct` | 6 | 215 (92) | **`-21.12`** | `+3.78` | `92 / 120 / 3` | `[-41.72, +29.12]` | `0.266` | `-31.63` | `+10.51` (`+27.20`) | `min_ticker_weeks_below_5` |
| `combined_15` | `at_least_60pct` | 6 | 222 (77) | **`-36.39`** | `-16.67` | `117 / 103 / 2` | `[-72.45, +3.47]` | `0.062` | `-18.84` | `-17.55` (`+16.38`) | `min_ticker_weeks_below_5` |

*`S2` reading:* In calm regimes (`<20%`, `20–40%`), `EWMA(0.94)` is flat to slightly worse than `60d` (`+2.10` / `+0.80 bps`). In high volatility (`>=60%`), unlike M1D's `20d vs. 60d` (where pooled `combined_15` stayed `+16.38 bps` favoring `60d`), `EWMA(0.94)` turns **negative on both equal-weight (`-36.39 bps`) and pooled (`-16.67 bps`) bases** (`117/103/2` wins, `p_2s = 0.0618`, `p_dir = 0.0242`), though every `>=60%` cell carries sparsity/concentration flags (`AMD` = `3` weeks; `NVDA` lone `original_9` stock). *Bootstrap validity note:* `original_9 / at_least_60pct` (`NVDA`, `19` cal. wks) has **`n_valid_resamples = 9,983`** across all 3 scores (`17` of `10,000` resamples drew zero `NVDA` weeks); all other rows across M2B summary CSVs have `10,000`.

### 5.3 `S3`: `lambda` Horizon vs. Shape Grid & Demeaned Check (`m2b_lambda_grid_summary.csv`)

| Cohort | Score | Orthogonal Role | Eq-Wt (bps) | Pooled (bps) | W / L / T | 95% CI (`L=6`) | `p_2s` | `p_dir(<0)` | `Cooldown` Mean (`p_2s`) | `Rising/Flat` Mean (`p_2s`) |
| :--- | :--- | :--- | --: | --: | :---: | :---: | --: | --: | :---: | :---: |
| `combined_15` | `D_ewma_090_60` | `decay_short_vs_60d` | **`+8.01`** | `+8.55` | `393 / 530 / 32` | `[-11.02, +23.78]` | `0.375` | `0.808` | `-2.64` (`0.836`) | `+22.84` (`0.013`) |
| `combined_15` | **`D_ewma_090_20`** | `shape_short_horizon` | **`-11.19`** | `-11.18` | `529 / 384 / 42` | `[-18.62, -4.91]` | `0.0035` | `0.0035` | `-6.19` (`0.0085`) | `-17.11` (`0.033`) |
| `combined_15` | `D_ewma094_60` | `primary_riskmetrics_vs_60d` | **`-0.15`** | `+0.01` | `409 / 501 / 45` | `[-14.21, +11.62]` | `0.981` | `0.468` | `-10.63` (`0.271`) | `+14.17` (`0.044`) |
| `combined_15` | `D_ewma094_20` | `secondary_riskmetrics_vs_20d` | **`-19.35`** | `-19.71` | `617 / 287 / 51` | `[-25.26, -13.93]` | `0.0001` | `0.0001` | `-14.18` (`0.0007`) | `-25.78` (`0.0003`) |
| `combined_15` | **`D_ewma_097_60`** | `shape_long_horizon` | **`-7.25`** | `-7.96` | `494 / 405 / 56` | `[-14.57, -0.96]` | `0.036` | `0.026` | `-13.85` (`0.0041`) | `+1.89` (`0.668`) |
| `combined_15` | `D_ewma_097_20` | `decay_long_vs_20d` | **`-26.45`** | `-27.68` | `620 / 294 / 41` | `[-36.65, -15.83]` | `0.0001` | `0.0001` | `-17.39` (`0.031`) | `-38.06` (`0.0001`) |
| `combined_15` | `D_ewma_pre_60` | `causal_tuned_vs_60d` | **`-7.25`** | `-7.96` | `494 / 405 / 56` | `[-14.57, -0.96]` | `0.036` | `0.026` | `-13.85` (`0.0041`) | `+1.89` (`0.668`) |
| `combined_15` | `D_ewma_pre_20` | `causal_tuned_vs_20d` | **`-26.45`** | `-27.68` | `620 / 294 / 41` | `[-36.65, -15.83]` | `0.0001` | `0.0001` | `-17.39` (`0.031`) | `-38.06` (`0.0001`) |
| `combined_15` | `D_ewma_094_dem_60` | `demeaned_vs_60d` | **`-0.06`** | `+0.36` | `407 / 504 / 44` | `[-14.13, +11.59]` | `0.992` | `0.471` | `-10.42` (`0.285`) | `+13.94` (`0.057`) |
| `combined_15` | **`D_ewma_094_dem_vs_094`** | `centering` | **`+0.09`** | `+0.35` | `448 / 415 / 92` | `[-0.67, +0.92]` | `0.821` | `0.597` | `+0.21` (`0.590`) | `-0.23` (`0.802`) |
| `combined_15` | **`D_ewma_pre_vs_094`** | `causal_tuning` | **`-7.09`** | `-7.97` | `544 / 347 / 64` | `[-13.82, +0.48]` | `0.052` | `0.019` | `-3.22` (`0.524`) | `-12.28` (`0.0014`) |
| `original_9` | `D_ewma_090_20` | `shape_short_horizon` | **`-7.61`** | `-7.86` | `338 / 230 / 37` | `[-12.64, -3.33]` | `0.0018` | `0.0018` | `-5.25` (`0.0023`) | `-10.59` (`0.038`) |
| `original_9` | `D_ewma094_60` | `primary_riskmetrics_vs_60d` | **`+1.97`** | `+1.25` | `245 / 318 / 42` | `[-7.07, +8.93]` | `0.642` | `0.648` | `-2.35` (`0.745`) | `+7.60` (`0.060`) |
| `original_9` | `D_ewma_097_60` | `shape_long_horizon` | **`-4.92`** | `-5.72` | `307 / 245 / 53` | `[-9.98, -0.98]` | `0.031` | `0.028` | `-8.51` (`0.021`) | `-0.25` (`0.898`) |
| `original_9` | `D_ewma_094_dem_vs_094` | `centering` | **`-0.20`** | `-0.21` | `298 / 222 / 85` | `[-0.77, +0.42]` | `0.494` | `0.255` | `-0.43` (`0.115`) | `+0.09` (`0.855`) |
| `original_9` | `D_ewma_pre_vs_094` | `causal_tuning` | **`-6.89`** | `-6.98` | `352 / 193 / 60` | `[-10.94, -2.26]` | `0.0027` | `0.0001` | `-6.17` (`0.097`) | `-7.86` (`0.0018`) |
| `additional_6` | `D_ewma_090_20` | `shape_short_horizon` | **`-17.63`** | `-16.91` | `191 / 154 / 5` | `[-33.25, -4.82]` | `0.017` | `0.015` | `-7.88` (`0.203`) | `-28.85` (`0.070`) |
| `additional_6` | `D_ewma094_60` | `primary_riskmetrics_vs_60d` | **`-3.98`** | `-2.13` | `164 / 183 / 3` | `[-28.50, +18.67]` | `0.734` | `0.358` | `-25.54` (`0.089`) | `+25.99` (`0.076`) |
| `additional_6` | `D_ewma_097_60` | `shape_long_horizon` | **`-11.44`** | `-11.83` | `187 / 160 / 3` | `[-23.80, -0.02]` | `0.060` | `0.035` | `-23.46` (`0.0016`) | `+5.74` (`0.558`) |
| `additional_6` | `D_ewma_094_dem_vs_094` | `centering` | **`+0.63`** | `+1.32` | `150 / 193 / 7` | `[-1.45, +2.58]` | `0.542` | `0.725` | `+1.36` (`0.185`) | `-0.81` (`0.708`) |
| `additional_6` | `D_ewma_pre_vs_094` | `causal_tuning` | **`-7.46`** | `-9.69` | `192 / 154 / 4` | `[-21.77, +7.04]` | `0.312` | `0.157` | `+2.09` (`0.808`) | `-20.24` (`0.0094`) |
| `SPY` | `D_ewma_090_60` | `decay_short_vs_60d` | **`-2.61`** | `-2.61` | `38 / 49 / 5` | `[-28.38, +18.28]` | `0.828` | `0.385` | `-11.93` (`0.566`) | `+7.12` (`0.591`) |
| `SPY` | `D_ewma_090_20` | `shape_short_horizon` | **`-5.95`** | `-5.95` | `55 / 31 / 6` | `[-10.98, -1.50]` | `0.015` | `0.011` | `-0.68` (`0.858`) | `-11.46` (`0.065`) |
| `SPY` | `D_ewma094_60` | `primary_riskmetrics_vs_60d` | **`-4.55`** | `-4.55` | `41 / 42 / 9` | `[-24.53, +11.48]` | `0.630` | `0.294` | `-14.02` (`0.392`) | `+5.34` (`0.591`) |
| `SPY` | `D_ewma094_20` | `secondary_riskmetrics_vs_20d` | **`-7.89`** | `-7.89` | `61 / 25 / 6` | `[-16.17, +1.81]` | `0.081` | `0.030` | `-2.77` (`0.771`) | `-13.23` (`0.059`) |
| `SPY` | `D_ewma_097_60` | `shape_long_horizon` | **`-5.51`** | `-5.51` | `42 / 32 / 18` | `[-16.98, +3.45]` | `0.299` | `0.153` | `-10.24` (`0.281`) | `-0.56` (`0.884`) |
| `SPY` | `D_ewma_097_20` | `decay_long_vs_20d` | **`-8.84`** | `-8.84` | `54 / 29 / 9` | `[-24.70, +8.28]` | `0.279` | `0.137` | `+1.01` (`0.945`) | `-19.13` (`0.106`) |
| `SPY` | `D_ewma_pre_60` | `causal_tuned_vs_60d` | **`-1.80`** | `-1.80` | `39 / 49 / 4` | `[-28.40, +19.88]` | `0.889` | `0.411` | `-10.61` (`0.623`) | `+7.41` (`0.586`) |
| `SPY` | `D_ewma_pre_20` | `causal_tuned_vs_20d` | **`-5.13`** | `-5.13` | `48 / 39 / 5` | `[-11.52, -0.11]` | `0.074` | `0.052` | `+0.64` (`0.768`) | `-11.17` (`0.109`) |
| `SPY` | `D_ewma_094_dem_60` | `demeaned_vs_60d` | **`-4.06`** | `-4.06` | `42 / 40 / 10` | `[-24.12, +11.99]` | `0.671` | `0.313` | `-13.33` (`0.416`) | `+5.62` (`0.580`) |
| `SPY` | `D_ewma_094_dem_vs_094` | `centering` | **`+0.48`** | `+0.48` | `37 / 42 / 13` | `[-0.05, +1.10]` | `0.099` | `0.943` | `+0.68` (`0.099`) | `+0.28` (`0.531`) |
| `SPY` | `D_ewma_pre_vs_094` | `causal_tuning` | **`+2.75`** | `+2.75` | `32 / 54 / 6` | `[-7.48, +10.61]` | `0.553` | `0.702` | `+3.41` (`0.671`) | `+2.07` (`0.648`) |

**Key orthogonal `S3` takeaways:**
1. **Short-horizon shape (`EWMA(0.90)` vs. `20d`, `CoM = 9.0` vs. `9.5`):** Exponential decay beats the flat `20d` boxcar across **all 3 cohorts and `SPY`** (`combined_15 = -11.19 bps`, `p_2s = 0.0035`; `original_9 = -7.61`, `p_2s = 0.0018`; `additional_6 = -17.63`, `p_2s = 0.0173`; `SPY = -5.95`, `p_2s = 0.0152`).
2. **Long-horizon shape (`EWMA(0.97)` vs. `60d`, `CoM = 32.3` vs. `29.5`):** Exponential decay beats the flat `60d` boxcar in `combined_15` (`-7.25 bps`, CI `[-14.57, -0.96]`, `p_2s = 0.0359`, all `L in {2..12}` CIs `< 0`) and `original_9` (`-4.92 bps`, `p_2s = 0.0310`), with matching direction in `additional_6` (`-11.44 bps`, CI `[-23.80, -0.02]`, `p_2s = 0.0596`) and `SPY` (`-5.51 bps`, `p_2s = 0.299`). Crucially, `EWMA(0.97)` gains in `cooldown` (`-13.85 bps`, `p_2s = 0.0041`) without giving it back in `rising_or_flat` (`+1.89 bps`, `p_2s = 0.668`).
3. **Centering (`ewma_094_dem` vs. `ewma_094`):** Essentially zero everywhere (`combined_15 = +0.09 bps`, `p_2s = 0.821`; `original_9 = -0.20 bps`; `additional_6 = +0.63 bps`; `SPY = +0.48 bps`).
4. **Causal pre-2024 tuning (`ewma_pre` vs. `ewma_094`):** Helped equities (`combined_15 = -7.09 bps`, `p_2s = 0.0518`, `p_dir = 0.0195`; `original_9 = -6.89 bps`, `p_2s = 0.0027`) because `lambda_pre^eq = 0.97` matched the long horizon, whereas `SPY`'s boundary pick `lambda_pre^SPY = 0.88` slightly hurt Track 2 `SPY` (`+2.75 bps`, `p_2s = 0.553`).

### 5.4 `S4`: Leave-One-Stock-Out Influence (`m2b_leave_one_out.csv`, `L = 6`)

![M2B Leave-One-Out](../outputs/m2b/m2b_leave_one_out.png)

*Figure 4 (`outputs/m2b/m2b_leave_one_out.png`, gitignored): `S4` leave-one-stock-out influence with `L = 6` 95% CIs for `D_ewma094_60` (left) and `D_ewma094_20` (right).*

| Cohort | Omitted | `n` Stks | `D_ewma094_60` (bps) | `Delta` vs. Full | 95% CI (`L=6`) | Width | SE | `p_2s` | `p_dir(<0)` |
| :--- | :--- | --: | --: | --: | :---: | --: | --: | --: | --: |
| `combined_15` | **None (Full)** | 14 | `-0.15` | `+0.00` | `[-14.21, +11.62]` | `25.83` | `6.65` | `0.981` | `0.468` |
| `combined_15` | `-NVDA` | 13 | `+1.04` | `+1.19` | `[-12.28, +12.31]` | `24.59` | `6.36` | `0.868` | `0.548` |
| `combined_15` | `-MSFT` | 13 | `-0.58` | `-0.42` | `[-15.08, +11.58]` | `26.66` | `6.88` | `0.929` | `0.443` |
| `combined_15` | `-AAPL` | 13 | `-0.15` | `+0.00` | `[-13.52, +11.56]` | `25.09` | `6.46` | `0.983` | `0.474` |
| `combined_15` | `-PG` | 13 | `-0.25` | `-0.10` | `[-15.01, +12.10]` | `27.11` | `6.99` | `0.970` | `0.462` |
| `combined_15` | `-KO` | 13 | `-0.43` | `-0.28` | `[-15.58, +12.31]` | `27.89` | `7.18` | `0.951` | `0.453` |
| `combined_15` | `-PEP` | 13 | `-1.28` | `-1.13` | `[-16.50, +11.50]` | `28.00` | `7.20` | `0.855` | `0.405` |
| `combined_15` | `-JNJ` | 13 | `-0.35` | `-0.19` | `[-14.92, +11.86]` | `26.78` | `6.91` | `0.959` | `0.458` |
| `combined_15` | `-MRK` | 13 | `-0.79` | `-0.64` | `[-15.77, +11.59]` | `27.35` | `7.06` | `0.907` | `0.429` |
| `combined_15` | `-ABBV` | 13 | `-0.06` | `+0.09` | `[-14.86, +11.90]` | `26.76` | `6.90` | `0.993` | `0.476` |
| `combined_15` | `-AMD` | 13 | `+0.47` | `+0.63` | `[-12.69, +11.61]` | `24.31` | `6.24` | `0.941` | `0.508` |
| `combined_15` | `-TSLA` | 13 | `-0.05` | `+0.10` | `[-13.27, +10.73]` | `24.01` | `6.22` | `0.994` | `0.474` |
| `combined_15` | `-COIN` | 13 | `+1.79` | `+1.95` | `[-13.00, +14.08]` | `27.08` | `6.95` | `0.799` | `0.573` |
| `combined_15` | `-PLTR` | 13 | `-2.92` | `-2.76` | `[-15.46, +7.31]` | `22.77` | `5.87` | `0.626` | `0.292` |
| `combined_15` | `-MARA` | 13 | `+1.41` | `+1.56` | `[-12.50, +13.39]` | `25.89` | `6.69` | `0.830` | `0.569` |
| `original_9` | **None (Full)** | 9 | `+1.97` | `+0.00` | `[-7.07, +8.93]` | `16.00` | `4.18` | `0.642` | `0.648` |
| `original_9` | `-NVDA` | 8 | `+4.18` | `+2.20` | `[-3.13, +10.20]` | `13.33` | `3.42` | `0.216` | `0.898` |
| `original_9` | `-MSFT` | 8 | `+1.55` | `-0.42` | `[-7.58, +8.79]` | `16.37` | `4.22` | `0.719` | `0.605` |
| `original_9` | `-AAPL` | 8 | `+2.24` | `+0.27` | `[-5.13, +8.54]` | `13.67` | `3.51` | `0.524` | `0.721` |
| `original_9` | `-PG` | 8 | `+2.08` | `+0.11` | `[-7.38, +9.50]` | `16.88` | `4.39` | `0.641` | `0.648` |
| `original_9` | `-KO` | 8 | `+1.79` | `-0.19` | `[-8.50, +9.70]` | `18.20` | `4.74` | `0.713` | `0.608` |
| `original_9` | `-PEP` | 8 | `+0.41` | `-1.57` | `[-10.00, +8.28]` | `18.28` | `4.73` | `0.931` | `0.496` |
| `original_9` | `-JNJ` | 8 | `+1.93` | `-0.05` | `[-7.34, +8.94]` | `16.28` | `4.25` | `0.656` | `0.640` |
| `original_9` | `-MRK` | 8 | `+1.20` | `-0.77` | `[-8.87, +8.65]` | `17.52` | `4.55` | `0.798` | `0.563` |
| `original_9` | `-ABBV` | 8 | `+2.39` | `+0.41` | `[-7.20, +9.50]` | `16.70` | `4.31` | `0.586` | `0.679` |
| `additional_6` | **None (Full)** | 5 | `-3.98` | `+0.00` | `[-28.50, +18.67]` | `47.17` | `11.97` | `0.734` | `0.358` |
| `additional_6` | `-AMD` | 4 | `-2.90` | `+1.08` | `[-27.09, +20.51]` | `47.60` | `12.17` | `0.811` | `0.404` |
| `additional_6` | `-TSLA` | 4 | `-4.60` | `-0.62` | `[-28.93, +17.50]` | `46.43` | `11.82` | `0.687` | `0.338` |
| `additional_6` | `-COIN` | 4 | `+1.39` | `+5.37` | `[-27.68, +27.67]` | `55.36` | `14.01` | `0.917` | `0.527` |
| `additional_6` | `-PLTR` | 4 | `-13.92` | `-9.94` | `[-36.86, +7.62]` | `44.48` | `11.30` | `0.207` | `0.106` |
| `additional_6` | `-MARA` | 4 | `+0.14` | `+4.12` | `[-27.13, +27.18]` | `54.31` | `13.87` | `0.992` | `0.509` |

*Summary for `D_ewma094_20` (`S4`):* `combined_15` stays in `[-20.41, -17.02] bps` (full `-19.35`, max `p_2s = 0.0001`, max CI upper `-12.30`); `original_9` stays in `[-14.19, -11.96]` (max `p_2s = 0.0001`); `additional_6` stays in `[-33.35, -25.53]` (max `p_2s = 0.0009`).

---

## 6. Exploratory (Post-Hoc) Diagnostics & Ghost-Spike Episodes (`exploratory = true`)

> [!WARNING]
> **Exploratory (Post-Hoc) — Not Pre-Registered Confirmatory Evidence.** Per `docs/m2b_spec.md` §4.5, the per-stock `S3` counts, `AMD` late-2025 walkthrough, and `SPY` Apr–Jul 2025 ghost-spike inspection below were computed from paired ticker-dates (`955` equity, `92` `SPY`) after reviewing primary M2B tables to illustrate mechanism.

### 6.1 Cross-Stock Breadth of Matched-Horizon Shape Wins (`exploratory = true`)
- **Equities with negative mean score (favoring first estimator):** `D_ewma_090_20`: **`14 / 14`** (every single equity + `SPY`!); `D_ewma_097_60`: **`12 / 14`** (only `PEP +5.82` and `PLTR +10.19` positive; plus `SPY -5.51`); `D_ewma094_60`: `7 / 14`; `D_bps` (`20d−60d`): `0 / 14`.
- **Descriptive LOO point range (no bootstrap):** `D_ewma_097_60` full `-7.25 bps` spans `-8.59` (`-PLTR`) to `-5.33` (`-MARA`); `D_ewma_090_20` spans `-11.90` to `-10.10`. Inside `>=60%`, `5/6` stocks favor `EWMA(0.94)` over `60d` and `5/6` favor `EWMA(0.97)` over `60d` (only `PLTR` positive: `+20.74` / `+4.97 bps`).

### 6.2 `AMD` Late-2025 `>=60%` Cooldown & `2025-12-23` Dollar Walkthrough (`exploratory = true`)

| Date | Spot (`$`) | `vol_20d` | `vol_60d` | `EWMA(0.94)` | `EWMA(0.97)` | `D_bps` (`20−60`) | `D_94_60` | `D_97_60` |
| :---: | --: | --: | --: | --: | --: | --: | --: | --: |
| `2025-11-26` | `214.24` | `67.65%` | `74.08%` | `73.18%` | `70.87%` | `-73.07` | `-10.24` | `-36.52` |
| `2025-12-03` | `217.60` | `68.51%` | `73.06%` | `66.92%` | `67.86%` | `-51.88` | `-70.05` | `-59.32` |
| `2025-12-23` | `214.90` | `47.18%` | `75.19%` | `55.85%` | `60.73%` | `-323.88` | `-223.49` | `-167.05` |
| **3-Wk Mean** | — | — | — | — | — | `-149.61` | **`-101.26`** | **`-87.63`** |

On `2025-12-23` (`$215` Call, exp `2026-01-23`, `31` DTE, bid/ask `$11.00 / $11.19`, mid `$11.095`), `BSM(20d) = $12.048` (`err $0.953`), `BSM(EWMA 0.94) = $14.206` (`err $3.111`), `BSM(EWMA 0.97) = $15.419` (`err $4.324`), vs. `BSM(60d) = $19.009` (`err $7.914`). Exponential weighting cut `60d`'s ghost-spike overpricing error by `$4.80/sh` (`0.94`) and `$3.59/sh` (`0.97`).

### 6.3 `SPY` Apr–Jul 2025 Tariff-Shock Ghost-Spike Plateau (`exploratory = true`)

Over `2025-04-02..2025-06-25` (`n = 13` paired wks), `SPY` averaged `D_ewma094_60 = -24.54 bps` and `D_ewma_097_60 = -27.95 bps` (vs. outside those 13 weeks, `n = 79`: `-1.26` and `-1.81 bps`). During the 8-week post-tariff cooldown (`2025-05-14..2025-07-02`), `vol_60d` stayed pinned at `30.48%–34.19%` while `vol_20d` fell to `9.91%`, then plunged cliff-edge from **`30.48%` (`2025-07-02`) to `18.60%` (`2025-07-09`)** in a single week. Over those 8 cooldown weeks, `EWMA(0.94)` beat `60d` by `-116.28 bps` and `EWMA(0.97)` beat `60d` by `-75.36 bps` — while during the Apr 16 spike week `EWMA(0.97)` reduced `EWMA(0.94)`'s overshoot from `+179.17 bps` to `+66.68 bps`!

---

## 7. Material Limitations, Caveats & Reproduction

1. **Same-sample & multiple-testing disclosures:** `2022–2025` bars and `2024–2025` quotes were inspected in M1A–M1D for `20d` vs. `60d`. Only `H1` (`EWMA(0.94)` vs. `60d`) is primary; `S1–S4` and Track 1 carry unadjusted `p`-values. Thus `EWMA(0.97)`'s advantage is compelling *secondary* evidence motivating **prospective `2026+` out-of-time confirmation**, not confirmatory proof.
2. **Modest economic magnitude vs. total BSM error:** Replacing `60d` with `EWMA(0.97)` cuts `combined_15` paired-leg MAE by **`7.25 bps` (`$1.61 -> $1.47/sh`, `-$0.14/sh`, `8.6%` relative) equal-stock-weighted**, or **`7.96 bps` (`85.44 -> 77.48 bps`, `$1.63 -> $1.48/sh`, `-$0.15/sh`, `9.3%` relative) pooled**, leaving `~91%` of EOD option pricing gaps driven by VRP, earnings IV, skew, discrete dividends, and American exercise.
3. **Quote timing, missing sizes & `MSTR` absence:** DoltHub EOD snapshots have unknown capture timestamps and no quote sizes (`SPY` OptionsDX includes quote sizes on `185` legs; timestamps still unknown); `MSTR` has `0/96` DoltHub rows (Alpaca OPRA returns HTTP 403); `COIN` (`30` paired wks) and `PLTR` (`66` wks) start after S&P 1500 index addition.
4. **Boundary calibration on `SPY`:** `lambda_pre^SPY = 0.88` hit the lower edge of `Lambda` and slightly underperformed `0.94` in Track 2 (`+2.75 bps`).
5. **Zero-mean vs. demeaned & scope:** Centering changed Track 2 means by `< 0.7 bps` across cohorts, confirming zero-mean RiskMetrics is adequate. Note that `m2b_leave_one_out.csv` covers `EWMA(0.94)` only (pre-registered `S4`).

### Exact Windows Cached Reproduction Command

```powershell
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = ".\python"
$env:QTLAB_PRICER_BIN = ".\build\Release\bsm_pricer_cli.exe"
$env:QTLAB_REQUIRE_REAL_PRICER = "1"
& ".\.venv\Scripts\python.exe" -m qtlab_research.m2b_ewma_study `
  --use-cache `
  --data-dir ".\data\raw" `
  --output-dir ".\outputs\m2b" `
  --m1a-results ".\outputs\m1\spy_vol_forecasts.csv" `
  --m1b-results ".\outputs\m1b\spy_m1b_contract_results.csv" `
  --m1c-results ".\outputs\m1c\m1c_contract_results.csv" `
  --m1d-results ".\outputs\m1d\m1d_contract_results.csv"
```

*(Note: the archived PDF `docs/reports/2026-12-22_m2b_ewma_volatility_study_report.pdf` p. 7 retains the original `a51d3e8` local-path wording verbatim to preserve the frozen report blob.)*

Runtime on Windows: `6m03s` (`exit 0`). All `4` regression checks passed with `max_abs_diff = 0.0`.
