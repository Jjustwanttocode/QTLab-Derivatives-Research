# M2A Empirical Study Report — American CRR Early-Exercise Premium vs. Implied–Realised Volatility Spread (2024–2025)

- **Tasks:** `M2A-SPEC` (frozen pre-analysis spec [docs/m2a_spec.md](m2a_spec.md), `researcher-10`), `M2A-CPP` (C++17 CRR American tree, Brent IV solver, backward-compatible CLI & `--batch-stdin` NDJSON, `builder-10`, commit `78d6b51`), `M2A-PY` (Python `BatchPricerBridge`, `m2a_vrp_study.py`, offline fixture & tests, `builder-aux-2`, commit `0be45f8`), and `M2A-DATA` (cached real-data execution, verification, report & PDF, `researcher-10`)
- **Benchmark Label:** **American CRR tree + implied volatility vs EOD option mids (continuous-`q`, cached M1B–M1D legs)**
- **VRP Label:** **`IV - RV60 spread (VRP proxy)`** *(backward-looking implied volatility of market mid minus causal trailing 60-session realised volatility — **not** the forward-looking variance risk premium)*
- **Reference Implementation & Binary:** `python/qtlab_research/m2a_vrp_study.py` + `python/qtlab_research/pricer_bridge.py` (`BatchPricerBridge`) + compiled C++17 `build/Release/bsm_pricer_cli.exe` (`SHA-256: 897819058cc3e8e052add504db057cb7cfb60fd7df976081ab4e4a385b5a0723`)
- **Charts & PDF:** `outputs/m2a/m2a_eep_by_dividend_class.png`, `outputs/m2a/m2a_vrp_by_bucket.png`, and `outputs/m2a/m2a_abs_err_euro_vs_amer.png` (git-ignored generated artifacts reproduced by §11 and embedded in [docs/reports/2026-12-22_m2a_american_tree_iv_vrp_report.pdf](reports/2026-12-22_m2a_american_tree_iv_vrp_report.pdf))
- **Verification & Regression Gate:** Integrated build passed `4/4` CTest suites (`0` compiler warnings, `19,622` C++ assertions) and `205/205` pytest tests (`QTLAB_REQUIRE_REAL_PRICER=1`); runtime `$0`-budget cached run passed **all** §3.8 regression checks with **`max_abs_diff = 0.0`** (`M1A` `48/48`, `M1B` `185/185`, `M1C` `1,559/1,559`, `M1D` `2,269/2,269`, and `CLI_legacy` bitwise equality).
- **Out of Scope (Explicit):** **`M2B` (EWMA volatility)** and **`M2C` (SPY post-shock reversal)** remain strictly out of scope and untouched.

> [!NOTE]
> All statistics below are **ex-post descriptive decompositions** of **`2,269` quote-filter-passing EOD ATM option legs** (`2,084` across `14` covered single-name equities in `combined_15` + `185` in separate reference `SPY`; `MSTR` remains permanently visible with status `no_data`), spanning **`1,047` Call+Put paired ticker-weeks** (`955` in `combined_15` + `92` in `SPY`) plus **`175` single-leg ticker-weeks** (`174` + `1`) = **`1,222` total ticker-weeks** (`1,129` `combined_15` + `93` `SPY`) over `2024-03-06..2025-12-31`. Every number was computed **100% offline from already-cached `data/raw/` files (`$0` cash budget, zero network calls, zero synthetic substitution)**. Nothing in this report is a mispricing claim, trading recommendation, or forward-looking variance risk premium estimate.

---

## 1. Executive Summary: Plain-English Answers (`H1`–`H3`, Holm–Bonferroni `m = 3`)

> [!IMPORTANT]
> **Bottom line — The `44–135 bps` gap between `BSM(sigma_60)` and EOD market option mids is overwhelmingly a volatility-input gap (`IV` vs. trailing `RV60`), NOT a European-vs.-American exercise-style error.**
> - Across `combined_15` (`14` covered equities, `2,084` legs), the continuous-`q` American early-exercise premium at `sigma_60` averages just **`0.831 bps`** of spot (`$0.0173/sh`; **`1.698 bps`** on puts and **`0.003 bps`** on calls) against an equal-stock European MAE of **`84.29 bps`** (`$1.56/sh` pooled).
> - Switching from European BSM to American CRR does **not** reduce overall absolute pricing error (**`H1` not rejected**: equal-stock $\Delta AE = \mathbf{+0.065\text{ bps}}$, `95% CI [-0.113, +0.242]`, directional `p = 0.759`, Holm-adjusted `p = 1.000`).
> - Overall `combined_15` backward-looking **`IV - RV60` is NOT reliably positive** (**`H2` not rejected**: equal-stock **`-1.61 vol pts`**, `95% CI [-4.69, +1.22]`, directional `p = 0.856`, Holm-adjusted `p = 1.000`) because two strong, opposite-signed volatility regimes offset each other: in calm markets (`< 20%` trailing 120d vol), market IV sits **`+2.38 vol pts` (`+15.20%`) ABOVE `RV60`**, whereas in extreme volatility (`>= 60%`), market IV sits **`-11.66 vol pts` (`-15.33%`) BELOW `RV60`** as options price volatility mean-reversion.
> - That within-stock regime shift IS highly significant (**`H3` REJECTED under Holm–Bonferroni**): when the same stock moves from `40–60%` to `>= 60%` trailing 120d volatility (`5` qualifying stocks), its relative `IV - RV60` spread drops by **`-18.08` percentage points** (`-1.16%` $\to$ `-19.24%`, `95% CI [-30.67%, -12.05%]`, two-sided **`p = 0.0029`**, Holm-adjusted **`p = 0.0087`**).

### 1.1 Pre-Registered Primary Confirmatory Family (`outputs/m2a/m2a_primary_tests.csv`, `alpha = 0.05`, `m = 3`)

All three confirmatory tests use equal-stock weighting over `combined_15`, both option types, and the joint calendar-week circular moving-block bootstrap (`10,000` resamples, `seed = 20260301`, primary block length `L = 6` on the 96-week master grid; `B_valid = 10,000` for all three; `flags = none`; `exploratory = false`).

| Hyp. | Estimand (`combined_15`, equal-stock, `both`) | Direction | Stocks (`TW` / Legs) | Point Estimate | 95% CI (`L = 6`) | Boot SE | Raw $p$ (Test) | Holm Rank / Thr. | Holm Adj. $p$ | Decision (`alpha = 0.05`) |
| :--- | :--- | :---: | :---: | --: | :---: | --: | --: | :---: | --: | :--- |
| **`H3`** | Within-stock `>=60%` minus `40–60%` step in `vrp_amer_rel_pct` | Two-sided | `5` (`360` / `714`) | **`-18.08%`** | **`[-30.67%, -12.05%]`** | `4.84%` | **`0.0029`** | `1` / `0.0167` | **`0.0087`** | **Reject $H_0$** |
| **`H1`** | Overall mean $\Delta AE = |P_A - \text{Mid}| - |P_E - \text{Mid}|$ (`bps`) | `< 0` | `14` (`1,129` / `2,084`) | **`+0.065 bps`** | `[-0.113, +0.242]` | `0.091` | `0.7590` *(dir)* / `0.4791` *(2s)* | `2` / `0.0250` | `1.0000` | Fail to reject $H_0$ |
| **`H2`** | Overall mean `vrp_amer_volpts` = $100(\hat{\sigma}_A - \sigma_{60})$ (`vol pts`) | `> 0` | `14` (`1,129` / `2,084`) | **`-1.61 pts`** | `[-4.69, +1.22]` | `1.50` | `0.8563` *(dir)* / `0.2834` *(2s)* | `3` / `0.0500` | `1.0000` | Fail to reject $H_0$ |

### 1.2 Plain-English Explanation of Each Confirmatory Outcome

1. **Why did `H1` fail (and even turn slightly positive, `+0.065 bps`)?**
   - American CRR adds an unconditionally non-negative early-exercise premium (`EEP >= 0` bitwise on all `2,269` legs). On ATM ~30-DTE options in 2024–2025, continuous-`q` EEP is small (`0.831 bps` overall; `1.698 bps` on puts; `0.003 bps` on calls) — less than **1%** of the `84.29 bps` equal-stock MAE of `BSM(sigma_60)`.
   - Crucially, adding positive EEP only *reduces* $|P - \text{Mid}|$ when `BSM(sigma_60)` sits **below** market mid (`P_E < Mid`). In `combined_15`, `BSM(sigma_60)` actually sits **above** market mid on **`51.2%`** of put legs (`527/1,030`; and `62.9%` of `additional_6` puts!), so adding `+1.70 bps` of put EEP reduces error on `48.3%` of puts (mostly in the calm `< 20%` regime, where `dAE = -0.348 bps`, `95% CI [-0.547, -0.123]`) but **widens** error in high-volatility regimes (`>= 60%`: `dAE = +0.614 bps`, `[+0.372, +0.803]`). Across all 14 equities, those two regimes nearly cancel out (`+0.065 bps`).
2. **Why did `H2` fail (`-1.61 vol pts`, `95% CI [-4.69, +1.22]`)?**
   - `IV - RV60` is **regime-dependent**, not uniformly positive. In calm equity markets (`< 20%` trailing 120d vol, `8` stocks), options trade at a clear positive spread over trailing 60-day realized volatility (**`+2.38 vol pts`**, `95% CI [+1.00, +4.05]`; `+15.20%` relative; `SPY < 20%`: `+1.47 vol pts`, `[+0.61, +2.42]`).
   - Once trailing volatility rises into `40–60%` (`-4.13 vol pts`) and `>= 60%` (`-11.66 vol pts`, `[-15.91, -6.04]`), 60-day realized volatility lags behind volatility spikes (post-spike cooldowns and forward mean-reversion expectations), dragging `additional_6` to **`-4.48 vol pts`** (`[-9.99, +0.91]`) and `combined_15` to **`-1.61 vol pts`** (even though `original_9` alone is flat at `-0.02 vol pts` and `+5.19%` relative, with median `+0.88 vol pts`).
3. **Why did `H3` reject cleanly (`-18.08%`, `p = 0.0029`, Holm-adjusted `p = 0.0087`)?**
   - Five stocks (`NVDA`, `AMD`, `TSLA`, `COIN`, `PLTR`) have valid `iv_amer` observations in **both** `40–60%` and `>= 60%` (`AAPL` lacks `>= 60%`; `MARA` lacks `40–60%`; `MSTR` has `no_data`).
   - **Four of five stocks — including every well-covered name — shift sharply negative** upon entering `>= 60%`:
     - **`NVDA`**: `+6.81%` (`60` wks) $\to$ `-26.93%` (`19` wks), step **`-33.74%`**
     - **`AMD`**: `-4.67%` (`89` wks) $\to$ `-35.51%` (`3` wks), step **`-30.84%`**
     - **`PLTR`**: `+10.76%` (`25` wks) $\to$ `-9.76%` (`41` wks), step **`-20.52%`**
     - **`TSLA`**: `+0.95%` (`33` wks) $\to$ `-11.93%` (`59` wks), step **`-12.88%`**
     - **`COIN`** *(only 1 week in `40–60%`)*: `-19.64%` (`1` wk) $\to$ `-12.05%` (`30` wks), step **`+7.59%`**
   - Unlike M1D's fragile `>= 60%` `20d`-vs.-`60d` result (which flipped sign when `AMD`'s 3 weeks were dropped), `H3` is **consistent across all well-covered names** and survives every block length `L in {2, 4, 6, 8, 12}` (`p <= 0.0075`; see §5.2 and exploratory sensitivity in §9).

---

## 2. Leg-Level Decomposition Part (a): American Early-Exercise Premium (EEP) & MAE Impact

### 2.1 Overall Cohort $\times$ Option-Type Decomposition (`outputs/m2a/m2a_cell_summary.csv`, `vol_bucket = all`, `L = 6`)

| Cohort | Option Type | Stocks (`TW` / Legs) | Equal-Stock EEP (`$` / `bps`) | EEP 95% CI (`bps`) | Pooled EEP (`bps`) | MAE Euro `BSM(60)` (`bps`) | MAE Amer `CRR(60)` (`bps`) | Equal-Stock $\Delta AE$ (`bps`) | $\Delta AE$ 95% CI (`bps`) | Pooled $\Delta AE$ (`bps`) | Signed Err $P_E - \text{Mid}$ (`bps`) | EEP @ `IV_Amer` (`bps`) |
| :--- | :--- | :---: | :---: | :---: | --: | --: | --: | --: | :---: | --: | --: | --: |
| **`original_9`** | `both` | `9` (`769` / `1,374`) | `$0.0160` / `0.683` | `[0.589, 0.785]` | `0.698` | `56.30` | `56.23` | `-0.069` | `[-0.206, +0.074]` | `-0.069` | `-0.41` | `0.683` |
| **`original_9`** | `call` | `9` (`697` / `697`) | `$0.0001` / `0.005` | `[0.002, 0.008]` | `0.004` | `56.73` | `56.73` | `-0.000` | `[-0.003, +0.002]` | `-0.000` | `-2.07` | `0.005` |
| **`original_9`** | `put` | `9` (`677` / `677`) | `$0.0336` / `1.406` | `[1.226, 1.602]` | `1.473` | `55.84` | `55.72` | `-0.129` | `[-0.420, +0.174]` | `-0.128` | `+2.49` | `1.406` |
| **`additional_6`** | `both` | `5` (`360` / `710`) | `$0.0196` / `1.098` | `[1.054, 1.148]` | `1.119` | `134.66` | `134.97` | **`+0.306`** | `[+0.002, +0.593]` | `+0.287` | `+49.57` | `1.102` |
| **`additional_6`** | `call` | `5` (`357` / `357`) | `$0.0000` / `0.000` | `[0.000, 0.000]` | `0.000` | `132.78` | `132.78` | `0.000` | `[0.000, 0.000]` | `0.000` | `+45.19` | `0.000` |
| **`additional_6`** | `put` | `5` (`353` / `353`) | `$0.0398` / `2.224` | `[2.133, 2.325]` | `2.263` | `136.61` | `137.23` | **`+0.614`** | `[+0.001, +1.195]` | `+0.575` | `+53.54` | `2.233` |
| **`combined_15`** | **`both`** | **`14` (`1,129` / `2,084`)** | **`$0.0173` / `0.831`** | **`[0.758, 0.912]`** | **`0.832`** | **`84.29`** | **`84.35`** | **`+0.065`** | **`[-0.113, +0.242]`** | **`+0.044`** | **`+17.44`** | **`0.833`** |
| **`combined_15`** | `call` | `14` (`1,054` / `1,054`) | `$0.0000` / `0.003` | `[0.001, 0.005]` | `0.003` | `83.89` | `83.89` | `-0.000` | `[-0.002, +0.001]` | `-0.000` | `+14.81` | `0.003` |
| **`combined_15`** | `put` | `14` (`1,030` / `1,030`) | `$0.0358` / `1.698` | `[1.557, 1.852]` | `1.744` | `84.69` | `84.83` | `+0.136` | `[-0.235, +0.508]` | `+0.113` | `+20.72` | `1.701` |
| *`SPY` (Ref.)* | *`both`* | *`1` (`93` / `185`)* | *`$0.0621` / `1.067`* | *`[0.975, 1.163]`* | *`1.067`* | *`44.51`* | *`44.35`* | *`-0.164`* | *`[-0.456, +0.120]`* | *`-0.164`* | *`+5.79`* | *`1.061`* |
| *`SPY` (Ref.)* | *`call`* | *`1` (`92` / `92`)* | *`$0.0000` / `0.000`* | *`[0.000, 0.000]`* | *`0.000`* | *`45.58`* | *`45.58`* | *`0.000`* | *`[0.000, 0.000]`* | *`0.000`* | *`+4.35`* | *`0.000`* |
| *`SPY` (Ref.)* | *`put`* | *`1` (`93` / `93`)* | *`$0.1229` / `2.114`* | *`[1.928, 2.309]`* | *`2.114`* | *`43.84`* | *`43.49`* | *`-0.349`* | *`[-0.921, +0.215]`* | *`-0.349`* | *`+7.17`* | *`2.101`* |

- **Pooled dollar MAE check:** `original_9`: `$1.2441` (Euro) $\to$ `$1.2424` (Amer, `-$0.0017`); `additional_6`: `$2.1814` $\to$ `$2.1877` (`+$0.0063`); `combined_15`: `$1.5634` $\to$ `$1.5644` (`+$0.0010`); `SPY`: `$2.6481` $\to$ `$2.6372` (`-$0.0110`). Across all four cohorts, `gap_share` = $\overline{\text{EEP}} / \overline{(\text{Mid} - P_E)}$ is flagged **`unstable_ratio = true`** (`summary_metrics.json`) because every denominator 95% CI straddles zero (`combined_15`: `0.831 / (-17.441) = -4.76%`, denominator CI `[-52.20, +14.64]` bps; `SPY`: `1.067 / (-5.786) = -18.45%`, CI `[-40.72, +20.90]` bps).
- **Zero intrinsic-floor bindings & exact non-negativity:** `early_exercise_floor_binding_legs = 0` out of `2,269`; `eep_60_bps >= 0` holds bitwise on `2,269/2,269` legs (`1,123/1,123` puts have strictly positive EEP, max `4.353 bps`; `168/1,146` calls have strictly positive EEP, max `0.173 bps`). Evaluating EEP at market `IV_Amer` instead of `sigma_60` barely changes its scale (`0.833 bps` vs. `0.831 bps` on `combined_15`; `1.061` vs. `1.067 bps` on `SPY`).

### 2.2 Pre-Registered Dividend Classes & `dividend_class_mismatch` Audit

Dividend classes were fixed by ticker prior to seeing outputs (`docs/m2a_spec.md` §3.4). The runtime audit found **`0` mismatches out of `2,269` legs** (`dividend_class_mismatch.n_legs = 0`): every leg in `zero_dividend_extension` had exact `q == 0.00%`, and every leg in the three dividend-paying classes had strictly `q > 0`.

| Fixed Dividend Class (Tickers) | Med. `q` / Med. `(r - q)` | Option Type | Stocks (`TW` / Legs) | Equal-Stock EEP (`$` / `bps`) | EEP 95% CI (`bps`) | MAE Euro $\to$ Amer (`bps`) | $\Delta AE$ (`bps`) [95% CI] | `VRP_Amer` (`vol pts`) [95% CI] | Euro IV Bias (`vol pts`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | --: |
| **`dividend_staples_healthcare`** (`PG,KO,PEP,JNJ,MRK,ABBV`) | `3.00%` / `1.49%` | `call` | `6` (`424` / `424`) | `$0.0001` / `0.0073` | `[0.0027, 0.0125]` | `45.45` $\to$ `45.45` | `-0.0007` `[-0.0040, +0.0032]` | `+0.37` `[-0.82, +1.55]` | `+0.0007` |
| **`dividend_staples_healthcare`** | `3.00%` / `1.49%` | `put` | `6` (`416` / `416`) | `$0.0133` / **`0.9424`** | `[0.7546, 1.1452]` | `42.99` $\to$ `42.88` | `-0.1103` `[-0.3325, +0.1028]` | `+0.01` `[-1.00, +1.04]` | `+0.0836` |
| **`dividend_staples_healthcare`** | `3.00%` / `1.49%` | `both` | `6` (`494` / `840`) | `$0.0065` / `0.4647` | `[0.3682, 0.5689]` | `43.95` $\to$ `43.88` | `-0.0670` `[-0.1754, +0.0354]` | `+0.28` `[-0.77, +1.31]` | `+0.0412` |
| **`modest_dividend_tech`** (`NVDA,MSFT,AAPL`) | `0.44%` / `4.12%` | `call` | `3` (`273` / `273`) | `$0.0000` / `0.0000` | `[0.0000, 0.0000]` | `79.29` $\to$ `79.29` | `0.0000` `[0.0000, 0.0000]` | `-0.18` `[-3.93, +2.97]` | `0.0000` |
| **`modest_dividend_tech`** | `0.44%` / `4.12%` | `put` | `3` (`261` / `261`) | `$0.0741` / **`2.3343`** | `[2.1593, 2.5265]` | `81.54` $\to$ `81.38` | `-0.1658` `[-0.7477, +0.4289]` | `-1.04` `[-4.67, +2.18]` | `+0.2050` |
| **`modest_dividend_tech`** | `0.44%` / `4.12%` | `both` | `3` (`275` / `534`) | `$0.0350` / `1.1183` | `[1.0173, 1.2293]` | `81.01` $\to$ `80.94` | `-0.0726` `[-0.3500, +0.2099]` | `-0.63` `[-4.35, +2.58]` | `+0.0982` |
| **`zero_dividend_extension`** (`AMD,TSLA,COIN,PLTR,MSTR*,MARA`) | `0.00%` / `4.29%` | `call` | `5` (`357` / `357`) | `$0.0000` / `0.0000` | `[0.0000, 0.0000]` | `132.78` $\to$ `132.78` | `0.0000` `[0.0000, 0.0000]` | `-3.99` `[-9.55, +1.39]` | `0.0000` |
| **`zero_dividend_extension`** | `0.00%` / `4.29%` | `put` | `5` (`353` / `353`) | `$0.0398` / **`2.2239`** | `[2.1328, 2.3255]` | `136.61` $\to$ `137.23` | `+0.6140` `[+0.0014, +1.1950]` | `-4.93` `[-10.47, +0.47]` | `+0.1968` |
| **`zero_dividend_extension`** | `0.00%` / `4.29%` | `both` | `5` (`360` / `710`) | `$0.0196` / `1.0980` | `[1.0540, 1.1480]` | `134.66` $\to$ `134.97` | `+0.3058` `[+0.0023, +0.5928]` | `-4.48` `[-9.99, +0.91]` | `+0.0971` |
| *`etf_reference` (`SPY`)* ¹ | *`1.20%` / `3.22%`* | *`put`* | *`1` (`93` / `93`)* | *`$0.1229` / **`2.1140`*** | *`[1.9279, 2.3090]`* | *`43.84` $\to$ `43.49`* | *`-0.3494` `[-0.9205, +0.2148]`* | *`-0.81` `[-3.87, +1.52]`* | *`+0.1847`* |

\* `MSTR` has `0` legs (`no_data`). ¹ `SPY` cells carry flags `sparse_stocks(<3);concentrated_single_ticker(>50pct)` as a single-ticker reference; `SPY` call EEP is `0.0000 bps`.

- **Economic intuition (why Dividend Staples/Healthcare has LOWER put EEP):** American put early exercise is driven by the interest earned on receiving strike cash $K$ early net of foregone underlying carry — governed by $r - q$. During 2024–2025, 1M Treasury rates were elevated (`r` median `4.33%`, range `3.58%–5.37%`). For `modest_dividend_tech` (`q` median `0.44%`), `zero_dividend_extension` (`q = 0.00%`), and `SPY` (`q` median `1.20%`), $r - q$ stayed wide (`3.22%–4.29%`), producing `2.11–2.33 bps` of put EEP. For `dividend_staples_healthcare` (`q` median `3.00%`, max `4.21%`), $r - q$ narrowed to `1.49%`, cutting put EEP more than in half to **`0.942 bps`**. Conversely, because continuous $q < r$ on `1,143` of `1,146` call legs (only `3` `PEP` calls had $q > r$, plus `2` `PEP` puts), continuous-`q` call EEP is near zero (`0.0073 bps` in Staples/Healthcare, `0.0000 bps` elsewhere).

### 2.3 Ex-Dividend Window Split for Calls (Continuous-`q` Diagnostic)

| Cohort | Ex-Dividend Call Split (`ex_dividend_in_window_flag`) | Stocks (`TW` / Legs) | Continuous-`q` Call EEP (`$` / `bps`) [95% CI] | $\Delta AE$ (`bps`) | Signed Err $P_E - \text{Mid}$ (`bps`) | `VRP_Amer` (`vol pts`) [95% CI] | Pooled `VRP_Amer` (`vol pts`) | Flags |
| :--- | :--- | :---: | :---: | --: | --: | :---: | --: | :--- |
| **`combined_15`** | `ex_div_in_window` (`True`) | `9` (`227` / `227`) | `$0.00004` / `0.00385` `[0.00026, 0.00926]` | `+0.00320` | `+10.15` | `-0.90` `[-2.90, +0.85]` | `-0.63` | *(none)* |
| **`combined_15`** | `no_ex_div_in_window` (`False`) | `14` (`827` / `827`) | `$0.00004` / `0.00345` `[0.00135, 0.00566]` | `-0.00155` | `+11.10` | `-0.98` `[-4.05, +1.84]` | `-1.14` | *(none)* |
| *`SPY`* | *`ex_div_in_window` (`True`)* | *`1` (`36` / `36`)* | *`$0.00000` / `0.00000` `[0.00000, 0.00000]`* | *`0.00000`* | *`+21.35`* | *`-1.88` `[-6.77, +1.32]`* | *`-1.88`* | *`sparse_stocks(<3);concentrated(>50pct)`* |
| *`SPY`* | *`no_ex_div_in_window` (`False`)* | *`1` (`56` / `56`)* | *`$0.00000` / `0.00000` `[0.00000, 0.00000]`* | *`0.00000`* | *`-6.58`* | *`+0.58` `[-2.11, +2.78]`* | *`+0.58`* | *`sparse_stocks(<3);concentrated(>50pct)`* |

- **Disclosure:** Under a continuous dividend yield $q$, the model cannot see whether a quarterly cash ex-dividend falls inside the 21–45 day option life — hence `ex_div_in_window` and `no_ex_div_in_window` calls show virtually identical `0.00385` vs. `0.00345 bps` continuous-`q` EEP! Notice, however, that `SPY` calls spanning a quarterly ex-dividend date trade noticeably *lower* relative to continuous-`q` BSM (`signed_err = +21.35 bps`, `VRP_Amer = -1.88 vol pts`) than non-ex-dividend `SPY` calls (`-6.58 bps`, `+0.58 vol pts`), because continuous-`q` smears ~1.2% annual yield evenly across the year instead of concentrating ~0.3% of spot on the actual ex-date (making continuous-`q` overestimate spot forward value when an ex-date actually falls inside the option window). Modeling discrete cash dividends on an escrowed/recombining lattice is a natural future enhancement outside M2A.

---

## 3. Leg-Level Decomposition Part (b): `IV - RV60 Spread (VRP Proxy)`, Naive European IV Bias, & IV Exclusion Audit

### 3.1 Cohort Summary of `IV - RV60` Spread & Naive European IV Bias (`vol_bucket = all`, `L = 6`)

| Cohort | Option Type | Equal-Stock `VRP_Amer` (`vol pts`) [95% CI] | Pooled `VRP_Amer` (`vol pts`) | Median `VRP_Amer` (`vol pts`) | Equal-Stock `VRP_Amer` Rel. (`%`) | Equal-Stock `VRP_Euro` (`vol pts`) | Naive Euro IV Bias $\hat{\sigma}_E - \hat{\sigma}_A$ (`vol pts`) |
| :--- | :--- | :---: | --: | --: | --: | --: | --: |
| **`original_9`** | `both` | `-0.02` `[-1.83, +1.59]` | `-0.05` | `+0.88` | `+5.19%` | `+0.04` | `+0.0602` |
| **`original_9`** | `call` / `put` | `+0.19` / `-0.34` | `+0.15` / `-0.43` | `+0.87` / `+0.51` | `+6.04%` / `+3.92%` | `+0.19` / `-0.22` | `+0.0005` / **`+0.1241`** |
| **`additional_6`** | `both` | `-4.48` `[-9.99, +0.91]` | `-3.83` | `-3.64` | `-4.61%` | `-4.38` | `+0.0971` |
| **`additional_6`** | `call` / `put` | `-3.99` / `-4.93` | `-3.33` / `-4.42` | `-3.27` / `-4.19` | `-3.86%` / `-5.31%` | `-3.99` / `-4.73` | `0.0000` / **`+0.1968`** |
| **`combined_15`** | **`both`** | **`-1.61` `[-4.69, +1.22]`** | **`-1.25`** | **`+0.05`** | **`+1.69%`** | **`-1.54`** | **`+0.0734`** |
| **`combined_15`** | `call` / `put` | `-1.31` / `-1.98` | `-1.03` / `-1.80` | `+0.26` / `-0.29` | `+2.50%` / `+0.62%` | `-1.31` / `-1.83` | `+0.0003` / **`+0.1500`** |
| *`SPY` (Ref.)* | *`both`* | *`-0.60` `[-3.67, +1.75]`* | *`-0.60`* | *`+0.60`* | *`+6.40%`* | *`-0.51`* | *`+0.0933`* |
| *`SPY` (Ref.)* | *`call` / `put`* | *`-0.38` / `-0.81`* | *`-0.38` / `-0.81`* | *`+0.72` / `+0.08`* | *`+8.21%` / `+4.75%`* | *`-0.38` / `-0.63`* | *`0.0000` / **`+0.1847`*** |

- **Naive European IV bias ($\hat{\sigma}_E - \hat{\sigma}_A$):** Inverting American-style option mids with a European BSM formula forces the positive early-exercise premium into implied volatility, inflating put IV by **`+0.150 vol pts`** on average across `combined_15` puts (`+0.197` on `additional_6` puts, `+0.205` on `modest_dividend_tech` puts, `+0.185` on `SPY` puts, `+0.084` on `dividend_staples_healthcare` puts; leg-level maximum **`+0.409 vol pts`**), while call bias is negligible (`+0.0003 vol pts`) under continuous `q`. Notice also that `iv_amer` for puts is systematically slightly *lower* than `iv_amer` for calls on the same strike (`-1.98` vs `-1.31 vol pts` in `combined_15`; `-0.81` vs `-0.38` in `SPY`), reflecting small put–call parity residuals from unknown EOD snapshot timing, discrete dividend timing, and zero borrow-cost modeling.

### 3.2 Complete 16-Ticker IV Solver Pass / No-Arbitrage Exclusion & Per-Ticker Summary (`m2a_iv_exclusions.csv` & `m2a_ticker_summary.csv`)

- **100% IV convergence across all `2,269` valid legs (`2,269/2,269` European `OK`, `2,269/2,269` American `OK`, `2,269/2,269` common `OK`):** Across all `12` non-`OK` rejection codes (`NONFINITE_PRICE`, `NONPOSITIVE_PRICE`, `EXPIRED`, `SUB_INTRINSIC`, `BELOW_LOWER_BOUND`, `AT_LOWER_BOUND`, `ABOVE_UPPER_BOUND`, `AT_UPPER_BOUND`, `BELOW_SIGMA_FLOOR`, `ABOVE_SIGMA_CAP`, `NUMERICAL_FAILURE`, `NO_CONVERGENCE`), **every single rejection count is `0`** for both European and American inversion across all 16 tickers (`1,222` rows in `m2a_iv_exclusions.csv` retain all 13 codes explicitly, including zeros and `MSTR`).
- **Why zero rejections occurred on the M1B–M1D ATM universe:** All `2,269` legs are ATM (`21–45` DTE) quotes that already passed M1B–M1D quote-quality filters (`bid > 0`, `ask > bid`, `mid >= $0.10`, relative spread `<= 25%`) and split/parity verification; ATM options carry substantial time value well inside `(LB, UB)`. Brent converged rapidly on every leg (`3–7` iterations European, median `4`; `3–6` iterations American, median `4`; max American `sigma_lo = 0.00138`; `steps_effective = 500` on `2,269/2,269` legs).
- **Ordering invariant check (§2.6):** `0` violations of $\hat{\sigma}_E \ge \hat{\sigma}_A - 10^{-6}$ (`min(iv_euro - iv_amer) = -2.40e-11`, purely floating-point solver tolerance `tol_sigma = 1e-10`).

| Ticker | Cohort | Dividend Class | Status | Legs (`C` / `P`) | `TW` | IV Pass (`Euro` / `Amer`) | Non-`OK` Rejects | Mean Call / Put EEP (`bps`) | Mean Put $\Delta AE$ (`bps`) | Mean `VRP_Amer` `C` / `P` (`vol pts`) | Med. `VRP_Amer` `C` / `P` (`vol pts`) | Put Euro IV Bias (`vol pts`) | Div. Mismatch |
| :--- | :--- | :--- | :---: | :---: | --: | :---: | --: | :---: | --: | :---: | :---: | --: | --: |
| **NVDA** | `original_9` | `modest_div_tech` | `ok` | `180` (`91`/`89`) | `92` | `100%` / `100%` | `0` | `0.000` / `2.357` | `+0.197` | `-1.13` / `-2.71` | `+0.45` / `-0.99` | `+0.209` | `0` |
| **MSFT** | `original_9` | `modest_div_tech` | `ok` | `171` (`90`/`81`) | `91` | `100%` / `100%` | `0` | `0.000` / `2.233` | `-0.715` | `+1.92` / `+1.70` | `+2.97` / `+2.91` | `+0.194` | `0` |
| **AAPL** | `original_9` | `modest_div_tech` | `ok` | `183` (`92`/`91`) | `92` | `100%` / `100%` | `0` | `0.000` / `2.413` | `+0.020` | `-1.33` / `-2.13` | `+0.32` / `-0.35` | `+0.213` | `0` |
| **PG** | `original_9` | `div_staples_hc` | `ok` | `129` (`69`/`60`) | `79` | `100%` / `100%` | `0` | `0.000` / `1.269` | `+0.027` | `+0.44` / `+0.35` | `+1.07` / `+0.60` | `+0.115` | `0` |
| **KO** | `original_9` | `div_staples_hc` | `ok` | `147` (`73`/`74`) | `85` | `100%` / `100%` | `0` | `0.000` / `1.038` | `-0.554` | `+1.40` / `+1.44` | `+1.03` / `+1.84` | `+0.090` | `0` |
| **PEP** | `original_9` | `div_staples_hc` | `ok` | `154` (`77`/`77`) | `86` | `100%` / `100%` | `0` | `0.019` / `0.808` | `+0.058` | `+0.25` / `+0.29` | `-0.29` / `-0.03` | `+0.072` | `0` |
| **JNJ** | `original_9` | `div_staples_hc` | `ok` | `125` (`65`/`60`) | `77` | `100%` / `100%` | `0` | `0.000` / `0.947` | `-0.020` | `+0.80` / `-0.49` | `+0.87` / `-0.29` | `+0.084` | `0` |
| **MRK** | `original_9` | `div_staples_hc` | `ok` | `136` (`66`/`70`) | `82` | `100%` / `100%` | `0` | `0.023` / `0.833` | `-0.238` | `-0.06` / `-0.17` | `+0.49` / `+0.93` | `+0.074` | `0` |
| **ABBV** | `original_9` | `div_staples_hc` | `ok` | `149` (`74`/`75`) | `85` | `100%` / `100%` | `0` | `0.001` / `0.760` | `+0.065` | `-0.62` / `-1.37` | `+0.13` / `-1.06` | `+0.066` | `0` |
| **AMD** | `additional_6` | `zero_div_ext` | `ok` | `183` (`92`/`91`) | `92` | `100%` / `100%` | `0` | `0.000` / `2.380` | `+0.648` | `-3.99` / `-5.30` | `-1.86` / `-3.96` | `+0.211` | `0` |
| **TSLA** | `additional_6` | `zero_div_ext` | `ok` | `184` (`92`/`92`) | `92` | `100%` / `100%` | `0` | `0.000` / `2.322` | `+0.798` | `-5.45` / `-6.70` | `-5.13` / `-6.57` | `+0.206` | `0` |
| **COIN** | `additional_6` | `zero_div_ext` | `ok` | `61` (`31`/`30`) | `31` | `100%` / `100%` | `0` | `0.000` / `2.022` | `+1.072` | `-9.98` / `-9.95` | `-12.60` / `-11.30` | `+0.179` | `0` |
| **PLTR** | `additional_6` | `zero_div_ext` | `ok` | `132` (`66`/`66`) | `66` | `100%` / `100%` | `0` | `0.000` / `2.173` | `+0.286` | `-3.18` / `-4.22` | `-3.15` / `-3.19` | `+0.191` | `0` |
| **MSTR** | `additional_6` | `zero_div_ext` | **`no_data`** | **`0` (`0`/`0`)** | **`0`** | *n/a* | `0` | *n/a* | *n/a* | *n/a* | *n/a* | *n/a* | `0` |
| **MARA** | `additional_6` | `zero_div_ext` | `ok` | `150` (`76`/`74`) | `79` | `100%` / `100%` | `0` | `0.000` / `2.224` | `+0.266` | `+2.64` / `+1.54` | `+0.60` / `-1.38` | `+0.197` | `0` |
| **`combined_15`** | **`15` eq. (`14` cov.)** | — | — | **`2,084` (`1,054`/`1,030`)** | **`1,129`** | **`100%` / `100%`** | **`0`** | `0.003` / `1.698` *(eq)* | `+0.136` *(eq)* | `-1.31` / `-1.98` *(eq)* | — | `+0.150` *(eq)* | **`0`** |
| *SPY (Ref.)* | *`SPY`* | *`etf_reference`* | *`ok`* | *`185` (`92`/`93`)* | *`93`* | *`100%` / `100%`* | *`0`* | *`0.000` / `2.114`* | *`-0.349`* | *`-0.38` / `-0.81`* | *`+0.72` / `+0.08`* | *`+0.185`* | *`0`* |
| **GRAND TOTAL** | **All `16` tickers** | — | — | **`2,269` (`1,146`/`1,123`)** | **`1,222`** | **`2,269/2,269`** | **`0`** | — | — | — | — | — | **`0`** |

*(Note on `TW` vs. M1D paired weeks: `1,222` is total distinct ticker-weeks with $\ge 1$ valid leg — `1,047` Call+Put paired ticker-weeks [`955` `combined_15` + `92` `SPY`] plus `175` single-leg weeks [`174` + `1`]. In `summary_metrics.json`, `counts.n_paired_ticker_weeks` records `1,222`, matching `m2a_cell_summary.csv`'s `n_ticker_weeks` across all `2,269` legs.)*

---

## 4. Breakdown Across the 4 Causal Trailing-120d-Volatility Buckets (`outputs/m2a/m2a_cell_summary.csv`)

Every leg is assigned causally via $\hat{\sigma}_{120}(i, d^-)$ (121 contiguous `adj-all` sessions ending strictly before $d$). Table shows `option_type = both`, equal-stock primary estimates (`L = 6`, `10,000` resamples) alongside pooled diagnostics and exact M1D sparsity flags.

| Cohort | Bucket ($\hat{\sigma}_{120}$) | Stocks (`TW` / Cal / Legs; Max Sh.) | EEP (`bps`) | $\Delta AE$ (`bps`) [95% CI] *(Pool)* | `VRP_Amer` (`vol pts`) [95% CI] *(Pool; Med)* | `VRP_Amer` Rel. (`%`) [95% CI] *(Pool)* | `VRP_Euro` (`vol pts`) | Euro IV Bias (`vol pts`) | Sparsity / Concentration Flags |
| :--- | :--- | :---: | --: | :---: | :---: | :---: | --: | --: | :--- |
| **`original_9`** | `< 20%` | `8` (`334`/`87`/`576`; `24.6%`) | `0.833` | **`-0.348`** `[-0.547,-0.123]` *(-0.225)* | **`+2.38`** `[+1.00,+4.05]` *(+1.89; +1.95)* | **`+15.20%`** `[+6.95,+25.24]` *(+13.35%)* | `+2.45` | `+0.072` | *(none)* |
| **`original_9`** | `20–40%` | `9` (`344`/`85`/`620`; `20.9%`) | `0.532` | `+0.004` `[-0.160,+0.164]` *(-0.001)* | `-0.60` `[-2.52,+1.65]` *(-0.64; -0.21)* | `-1.83%` `[-8.49,+7.08]` *(-0.18%)* | `-0.55` | `+0.047` | `min_ticker_weeks_below_5` |
| **`original_9`** | `40–60%` | `2` (`72`/`70`/`140`; `83.3%`) | `1.079` | `+0.190` `[-0.611,+0.628]` *(+0.043)* | `-6.69` `[-12.55,+2.23]` *(-1.55; +0.76)* | `-10.06%` `[-23.10,+9.47]` *(+1.19%)* | `-6.60` | `+0.096` | `sparse_stocks(<3); concentrated(>50pct)` |
| **`original_9`** | `>= 60%` | `1` (`19`/`19`/`38`; `100%`) | `1.118` | `+1.014` `[+0.701,+1.260]` *(+1.014)* | **`-17.62`** `[-21.21,-10.84]` *(-17.62; -18.35)* | **`-26.93%`** `[-32.88,-16.63]` *(-26.93%)* | `-17.52` | `+0.101` | `sparse_stocks(<3); concentrated(>50pct)` |
| **`additional_6`** | `< 20%` | `0` (`0`/`0`/`0`) | — | — | — | — | — | — | `no_observations; sparse_*` |
| **`additional_6`** | `20–40%` | `0` (`0`/`0`/`0`) | — | — | — | — | — | — | `no_observations; sparse_*` |
| **`additional_6`** | `40–60%` | `4` (`148`/`92`/`295`; `60.1%`) | `1.089` | `+0.211` `[-0.367,+0.516]` *(+0.129)* | `-2.84` `[-6.21,+4.45]` *(-1.70; -1.64)* | `-3.15%` `[-9.77,+11.14]` *(-0.91%)* | `-2.74` | `+0.096` | `concentrated(>50pct); min_tw<5` |
| **`additional_6`** | `>= 60%` | `5` (`212`/`79`/`415`; `37.3%`) | `1.051` | **`+0.534`** `[+0.229,+0.750]` *(+0.398)* | **`-10.46`** `[-15.35,-3.77]` *(-5.31; -5.65)* | **`-13.01%`** `[-19.09,-3.74]` *(-5.84%)* | `-10.37` | `+0.094` | `min_ticker_weeks_below_5` |
| **`combined_15`** | `< 20%` | `8` (`334`/`87`/`576`; `24.6%`) | `0.833` | **`-0.348`** `[-0.547,-0.123]` *(-0.225)* | **`+2.38`** `[+1.00,+4.05]` *(+1.89; +1.95)* | **`+15.20%`** `[+6.95,+25.24]` *(+13.35%)* | `+2.45` | `+0.072` | *(none)* |
| **`combined_15`** | `20–40%` | `9` (`344`/`85`/`620`; `20.9%`) | `0.532` | `+0.004` `[-0.160,+0.164]` *(-0.001)* | `-0.60` `[-2.52,+1.65]` *(-0.64; -0.21)* | `-1.83%` `[-8.49,+7.08]` *(-0.18%)* | `-0.55` | `+0.047` | `min_ticker_weeks_below_5` |
| **`combined_15`** | `40–60%` | `6` (`220`/`92`/`435`; `40.5%`) | `1.086` | `+0.204` `[-0.254,+0.461]` *(+0.100)* | `-4.13` `[-7.27,+1.65]` *(-1.65; -1.10)* | `-5.45%` `[-12.15,+6.46]` *(-0.22%)* | `-4.03` | `+0.096` | `min_ticker_weeks_below_5` |
| **`combined_15`** | `>= 60%` | `6` (`231`/`79`/`453`; `34.2%`) | `1.062` | **`+0.614`** `[+0.372,+0.803]` *(+0.449)* | **`-11.66`** `[-15.91,-6.04]` *(-6.32; -6.35)* | **`-15.33%`** `[-20.77,-7.54]` *(-7.58%)* | `-11.56` | `+0.095` | `min_ticker_weeks_below_5` |
| *`SPY` (Ref.)* | *`< 20%`* | *`1` (`68`/`68`/`135`; `100%`)* | *`1.132`* | *`-0.260` `[-0.538,-0.004]`* | *`+1.47` `[+0.61,+2.42]`* *(med +0.75)* | *`+12.92%` `[+5.50,+21.42]`* | *`+1.56`* | *`+0.098`* | *`sparse_stocks(<3); concentrated(>50pct)`* |
| *`SPY` (Ref.)* | *`20–40%`* | *`1` (`25`/`25`/`50`; `100%`)* | *`0.890`* | *`+0.096` `[-0.834,+0.797]`* | *`-6.23` `[-14.62,+2.42]`* *(med -3.46)* | *`-11.32%` `[-43.53,+26.45]`* | *`-6.15`* | *`+0.080`* | *`sparse_stocks(<3); concentrated(>50pct)`* |
| *`SPY` (Ref.)* | *`40–60%` / `>=60%`* | *`0` (`0`/`0`/`0`)* | *—* | *—* | *—* | *—* | *—* | *—* | *`no_observations; sparse_*`* |

- **Monotone staircase across both Calls and Puts in `combined_15`:** In `< 20%`, both Calls (`+2.67 pts` / `+16.62%`) and Puts (`+2.17 pts` / `+13.98%`) trade well above `RV60`, so put EEP (`1.641 bps`) cuts put error (`dAE = -0.672 bps`). In `>= 60%`, both Calls (`-11.21 pts` / `-14.72%`) and Puts (`-12.07 pts` / `-15.87%`) trade deeply below `RV60`, so put EEP (`2.144 bps`) adds to the overshoot (`dAE = +1.228 bps`).
- **Equal-stock vs. pooled divergence in `>= 60%`:** Equal-stock `VRP_Amer` (`-11.66 pts` / `-15.33%`) is more negative than pooled (`-6.32 pts` / `-7.58%`) because `AMD` (`3` weeks, `-35.51%`) and `NVDA` (`19` weeks, `-26.93%`) carry equal weight alongside `MARA` (`79` weeks, overall positive VRP `+2.64 / +1.54 pts`). Crucially, **both** equal-stock (`-11.66 pts`) and pooled (`-6.32 pts`, median `-6.35 pts`) are decisively negative in `>= 60%`!

---

## 5. Block-Length Sensitivity (`L in {2, 4, 6, 8, 12}` Weeks; `outputs/m2a/m2a_block_sensitivity.csv`)

Every confirmatory decision (`H1`, `H2`, `H3`) and both descriptive `combined_15` EEP estimates are completely invariant to block length across `L in {2, 4, 6, 8, 12}` (`10,000` joint calendar-week resamples, `seed = 20260301`, `B_valid = 10,000` for every row):

| Estimand (`combined_15`, equal-stock) | Point Est. | $L = 2$ (95% CI; $p$) | $L = 4$ (95% CI; $p$) | **$L = 6$ Primary** (95% CI; $p$) | $L = 8$ (95% CI; $p$) | $L = 12$ (95% CI; $p$) |
| :--- | --: | :---: | :---: | :---: | :---: | :---: |
| **`H1`**: $\Delta AE$ (`bps`, `p_dir < 0`) | `+0.065` | `[-0.064, +0.193]`; `0.842` | `[-0.098, +0.228]`; `0.786` | **`[-0.113, +0.242]`; `0.759`** | `[-0.116, +0.253]`; `0.749` | `[-0.107, +0.259]`; `0.743` |
| **`H2`**: `vrp_amer_volpts` (`p_dir > 0`) | `-1.61` | `[-3.54, +0.27]`; `0.947` | `[-4.21, +0.88]`; `0.895` | **`[-4.69, +1.22]`; `0.856`** | `[-4.98, +1.34]`; `0.837` | `[-5.37, +1.41]`; `0.808` |
| **`H3`**: `>=60% − 40–60%` rel. VRP (`p_2s`) | **`-18.08%`** | `[-29.12, -13.52]`; `0.0002` | `[-30.27, -12.64]`; `0.0016` | **`[-30.67, -12.05]`; `0.0029`** | `[-31.16, -11.48]`; `0.0041` | `[-32.29, -10.37]`; `0.0075` |
| *Desc.* Call EEP (`bps`, `p_2s`) | `0.0031` | `[0.0017, 0.0046]` | `[0.0014, 0.0050]` | **`[0.0012, 0.0053]`** | `[0.0010, 0.0055]` | `[0.0008, 0.0058]` |
| *Desc.* Put EEP (`bps`, `p_2s`) | `1.698` | `[1.605, 1.795]` | `[1.577, 1.831]` | **`[1.557, 1.852]`** | `[1.541, 1.873]` | `[1.518, 1.903]` |

Even at the longest block length (`L = 12` weeks, ~1 quarter), `H3` remains strongly significant (`p = 0.0075`, Holm-adjusted `p = 0.0225 < 0.05`, 95% CI `[-32.29%, -10.37%]` far below zero).

---

## 6. C++17 American CRR Convergence Summary (`N in {100, 200, 500, 1000}`; `outputs/m2a/m2a_convergence.csv`)

### 6.1 Synthetic Reference Vectors (`V1`–`V7`, `docs/m2a_spec.md` §1.10)

| Vector (`type, S, K, T, r, q, sigma`) | `N = 100` $|e|$ vs `N20000` | `N = 200` $|e|$ | **`N = 500` Price** | `N = 500` $|e|$ vs `N20000` | `N = 500` vs Spec | `N = 1000` $|e|$ |
| :--- | --: | --: | --: | --: | --: | --: |
| **V1** (`put, 100, 100, 1.0, 0.05, 0, 0.2`) | `4.37e-3` | `2.19e-3` | `6.091294261529497` | `8.99e-4` | `0.0` | `4.42e-4` |
| **V2** (`call, 100, 100, 1.0, 0.05, 0, 0.2`) | `0.0` | `0.0` | `10.450583572185565` | `0.0` | `0.0` | `0.0` |
| **V3** (`call, 100, 100, 1.0, 0.03, 0.07, 0.3`) | `5.86e-3` | `3.08e-3` | `10.041775504676730` | `1.24e-3` | `0.0` | `6.08e-4` |
| **V4** (`put, 100, 100, 30/365, 0.05, 0.03, 0.25`) | `8.48e-4` | `4.30e-4` | `2.779347539179352` | `1.70e-4` | `0.0` | `8.27e-5` |
| **V5** (`call, 100, 95, 30/365, 0.05, 0.04, 0.2`) | `1.26e-7` | `6.36e-8` | `5.611374015081366` | `2.53e-8` | `1.42e-14` | `1.24e-8` |
| **V6** (`put, 100, 110, 0.5, 0.05, 0, 0.3`) | `2.28e-3` | `1.48e-3` | `13.389433817936427` | `1.14e-3` | `0.0` | `3.99e-4` |
| **V7** (`put, 40, 40, 0.5, 0, 0, 0.3`) | `1.78e-15` | `3.11e-15` | `3.378801064929125` | `4.44e-15` | `0.0` | `1.51e-14` |

### 6.2 Empirical Study Legs (`2,269` Legs at `sigma_60`, $|P_N - P_{1000}|$ in `bps` of Spot)

| Step Count `N` vs. `N = 1000` | Legs | Median $|P_N - P_{1000}|$ (`bps`) | 95th Pct. (`bps`) | Max (`bps`) | `convergence_warning` (`> 0.05 bps` at `N = 500`) |
| :--- | --: | --: | --: | --: | --: |
| **`N = 100`** | `2,269` | `0.00455` | `0.15253` | `0.21464` | — |
| **`N = 200`** | `2,269` | `0.00195` | `0.06820` | `0.09533` | — |
| **`N = 500` (Primary)** | `2,269` | **`0.00054`** | **`0.01785`** | **`0.02855`** | **`0` / `2,269`** |
| **`N = 1000`** | `2,269` | `0.00000` | `0.00000` | `0.00000` | — |

At default `N = 500`, the worst-case lattice discretization shift vs. `N = 1000` across all `2,269` real legs is just **`0.0286 bps`** (median `0.00054 bps`), roughly **3,000× smaller** than the `84 bps` empirical pricing gap — confirming `N = 500` is fully converged with zero warnings.

---

## 7. Worked Real-Data Dollar Examples (`outputs/m2a/m2a_leg_results.csv`)

### 7.1 Calm Dividend-Paying Equity (`PG`, `2024-07-17` — Positive `IV - RV60`, Small Helpful Put EEP, Continuous-`q` Call Limitation)
- **Inputs:** `PG` (`dividend_staples_healthcare`, `below_20pct`), expiry `2024-08-16` (`30` DTE, $T = 0.082192$), $S = \$169.44$, $K = \$170.00$, $r = 5.335\%$, $q = 2.234\%$, `ex_dividend_in_window_flag = True`, $\hat{\sigma}_{120} = 11.75\%$, $\hat{\sigma}_{60} = 12.06\%$.

| Leg | Bid / Ask (`Mid`) | `BSM(60)` | `Amer(60)` | EEP (`$` / `bps`) | Abs Err Euro $\to$ Amer (`$`; `bps`) | $\Delta AE$ (`bps`) | `IV_Euro` | `IV_Amer` | Euro Bias (`vol pts`) | `VRP_Amer` (`vol pts` / `%`) |
| :--- | :---: | --: | --: | :---: | :---: | --: | --: | --: | --: | :---: |
| **`$170` Call** | `$2.92 / $3.05` (`$2.985`) | `$2.2698` | `$2.2698` | `$0.0000` (`0.000`) | `$0.715` $\to$ `$0.715` (`42.21` $\to$ `42.21`) | `0.000` | `15.75%` | `15.75%` | `0.000` | `+3.70` (`+30.67%`) |
| **`$170` Put** | `$3.75 / $3.95` (`$3.850`) | `$2.3969` | `$2.4355` | **`$0.0386`** (`2.281`) | `$1.453` $\to$ `$1.415` (`85.76` $\to$ `83.48`) | **`-2.281`** | `19.57%` | `19.39%` | `+0.175` | **`+7.34`** (`+60.86%`) |

- **Reading:** Because `PG` was in a calm `< 20%` regime (`RV60 = 12.06%`), market mids priced much higher implied volatility (`15.75%` call, `19.39%` put). Adding `$0.0386/sh` (`2.281 bps`) of put EEP moved the American price closer to the `$3.850` mid, yet resolved only **2.7%** of the `$1.453` European error; the remaining `$1.415` is the `+7.34 vol pt` IV–RV60 gap. Meanwhile the call shows `$0.0000` continuous-`q` EEP even though an ex-dividend falls inside the 30-day window (`q = 2.23% < r = 5.34%`).

### 7.2 High-Yield Dividend Equity (`MRK`, `2025-05-28` — Non-Zero Continuous-`q` Call EEP When `q` Approaches `r`)
- **Inputs:** `MRK` (`dividend_staples_healthcare`, `20_to_40pct`), expiry `2025-06-27` (`30` DTE), $S = \$76.17$, $K = \$76.00$, $r = 4.258\%$, $q = 4.065\%$ (`r - q = 0.19%`), `ex_dividend_in_window_flag = True`, $\hat{\sigma}_{60} = 35.24\%$.
- **`$76` Call (`mid $2.960`):** `BSM(60) = $3.1465`, `Amer(60) = $3.1475` (`EEP = $0.0010` / `0.131 bps` — among the largest continuous-`q` call EEPs in the dataset), `IV_Amer = 33.08%`, `IV_Euro = 33.09%` (`bias = +0.011 pts`), `VRP_Amer = -2.16 pts`.
- **`$76` Put (`mid $3.425`):** `BSM(60) = $2.9651`, `Amer(60) = $2.9671` (`EEP = $0.0020` / `0.262 bps`, tiny because `r - q` is only `0.19%`), `IV_Amer = 40.53%`, `VRP_Amer = +5.29 pts`.

### 7.3 High-Volatility Extension Contracts (`TSLA`, `2024-12-31` & `PLTR`, `2025-05-07` — Negative `IV - RV60`, Unhelpful Put EEP)
- **`TSLA` on `2024-12-31`** *(same contract as M1D report §7.1; `zero_dividend_extension`, `>= 60%`)*: expiry `2025-01-31` (`31` DTE), $S = \$403.84$, $K = \$405.00$, $r = 4.335\%$, $q = 0.000\%$, $\hat{\sigma}_{120} = 70.43\%$, $\hat{\sigma}_{60} = 76.27\%$.
  - **`$405` Call (`mid $34.075`):** `BSM = Amer = $35.8873` (`EEP = $0.0000`, exact zero-dividend call identity), `IV_Amer = IV_Euro = 72.39%` (`VRP_Amer = -3.88 pts`, `-5.09%`).
  - **`$405` Put (`mid $33.700`):** `BSM = $35.5590`, `Amer = $35.6526` (`EEP = $0.0936/sh` / `2.317 bps`). Because `BSM(60)` already overshot market mid by `+$1.859` (`46.03 bps`), adding positive put EEP pushed `Amer(60)` further above mid (`+$1.953` / `48.35 bps`, **`dAE = +2.317 bps`**). `IV_Amer = 72.09%` vs. `IV_Euro = 72.29%` (`bias = +0.201 pts`, `VRP_Amer = -4.19 pts` / `-5.49%`).
- **`PLTR` on `2025-05-07`** *(`zero_dividend_extension`, `>= 60%`, post-spike mean-reversion pricing)*: expiry `2025-06-06` (`30` DTE), $S = \$110.48$, $K = \$110.00$, $r = 4.277\%$, $q = 0.000\%$, $\hat{\sigma}_{120} = 83.20\%$, $\hat{\sigma}_{60} = 91.73\%$.
  - **`$110` Put (`mid $7.100`):** `BSM = $11.0847`, `Amer = $11.1076` (`EEP = $0.0229` / `2.072 bps` vs. `$3.985` / `360.67 bps` European overshoot $\implies$ `dAE = +2.072 bps` to `362.74 bps`). Market `IV_Amer = 59.68%` (`VRP_Amer = -32.05 vol pts`, **`-34.94%`**; `$110` Call identical story: `IV_Amer = 59.73%`, `VRP_Amer = -32.00 pts`). The option market priced strong volatility mean-reversion well below the lagging 60-day historical window.

---

## 8. Mandatory Runtime Regression Verification (`outputs/m2a/m2a_regression_report.json`)

Every §3.8 regression guard ran automatically inside `m2a_vrp_study.py` **before** any M2A estimate was computed, with hard tolerance `0.0`:

| Check | Baseline Reference File (SHA-256 Prefix) | Rows Compared | `max_abs_diff` | Status | Notes |
| :--- | :--- | --: | --: | :---: | :--- |
| **`M1A`** | `outputs/m1/spy_vol_forecasts.csv` (`d6ad9280...`) & `summary_metrics.json` (`5a452ed3...`) | `48 / 48` | **`0.0`** | **`match`** | `N_eligible = 48`, `MAE_20d = 4.7161`, `MAE_60d = 5.6274`, `diff = -0.9113` exact |
| **`M1B`** | `outputs/m1b/spy_m1b_contract_results.csv` (`c9edc4b6...`) | `185 / 185` | **`0.0`** | **`match`** | Exact match across all 19 `REGRESSION_COLUMNS` on `SPY` |
| **`M1C`** | `outputs/m1c/m1c_contract_results.csv` (`076cf648...`) | `1,559 / 1,559` | **`0.0`** | **`match`** | Exact match across all 10 tickers (`original_9 + SPY`) |
| **`M1D`** | `outputs/m1d/m1d_contract_results.csv` (`c2c64adc...`) | `2,269 / 2,269` | **`0.0`** | **`match`** | All 34 numeric columns `0.0` + all string columns identical on `(ticker, week_wednesday, option_type)` |
| **`CLI_legacy`** | `--batch-stdin` (`4,538` unique Euro requests) vs. M1D `model_20d`/`model_60d`, American `bsm_european_price`, & `25`-call single-process legacy CLI spot-check | `2,269` legs (`25` CLI spot) | **`0.0`** | **`match`** | Bitwise equality between batch mode, American response BSM leg, M1D outputs, and legacy single-call CLI |
| **`C++` Binary** | `build/Release/bsm_pricer_cli.exe` (`89781905...`) | `4/4` CTest (`19,622` checks) | — | **`recorded`** | Passed CTest + `205/205` pytest (`QTLAB_REQUIRE_REAL_PRICER=1`) prior to `M2A-DATA` |

---

## 9. Exploratory (Post-Hoc) Robustness Check on `H3` (`exploratory = true`)

> [!WARNING]
> **Exploratory (Post-Hoc) — Not Pre-Registered Confirmatory Evidence (`exploratory = true`).** Per `docs/m2a_spec.md` §3.11, the checks below were computed **after** viewing M2A outputs to verify whether `H3` (`-18.08%`, `5` stocks) was driven by sparse small-cell stocks (`AMD` with `3` high-vol weeks; `COIN` with `1` low-vol week), as happened in M1D. They must never be reported as pre-registered confirmatory tests.

- **Leave-one-stock-out on `H3` (`vrp_amer_rel_pct` step, `exploratory = true`):**
  - Full 5 stocks (`NVDA`, `AMD`, `TSLA`, `COIN`, `PLTR`): **`-18.08%`**
  - Omit `AMD` (`3` weeks in `>= 60%`): `4` stocks, mean **`-14.89%`**
  - Omit `COIN` (`1` week in `40–60%`): `4` stocks, mean **`-24.49%`**
  - Omit `NVDA`: `4` stocks, mean **`-14.16%`**
  - Omit `PLTR`: `4` stocks, mean **`-17.47%`**
  - Omit `TSLA`: `4` stocks, mean **`-19.38%`**
  - **Well-covered stocks only (`>= 15` weeks in BOTH buckets: `NVDA`, `TSLA`, `PLTR`):** `3` stocks, mean **`-22.38%`** (`-33.74%`, `-12.88%`, `-20.52%`)!
- **Same step in absolute volatility points (`vrp_amer_volpts`, `exploratory = true`):** Mean **`-12.33 vol pts`** (`NVDA -18.64`, `AMD -22.48`, `PLTR -13.09`, `TSLA -9.18`, `COIN +1.74`).
- **Takeaway (`exploratory = true`):** Unlike M1D's fragile `-11.95 bps` `>= 60%` signal, `H3`'s negative volatility-spread shift is **not** an artifact of `AMD` or `COIN` — dropping either or both small-cell stocks leaves the step firmly between **`-14.16%` and `-24.49%`**.

---

## 10. Material Limitations & Methodological Guardrails

1. **Continuous-`q` vs. discrete cash dividends:** `div_yield_q` is the trailing-12-month continuous yield; real American call early exercise clusters immediately before discrete ex-dividend dates. Consequently, our continuous-`q` CRR tree **under-states** call EEP on legs containing a discrete ex-date (`227` equity calls, `36` `SPY` calls) and slightly **over-states** call EEP when no ex-date falls inside the option life (and shifts forward spot alignment across ex-dividend windows, as visible in `SPY`'s `+21.35` vs. `-6.58 bps` call signed error in §2.3).
2. **Backward-looking `IV - RV60` is NOT the forward variance risk premium:** Comparing implied volatility against trailing 60-day realized volatility conflates true forward risk premia with volatility mean-reversion and post-spike lag in the 60-day rolling window (which directly explains why `IV - RV60` turns strongly negative above `60%` trailing volatility).
3. **Unknown EOD quote freshness & absent sizes:** DoltHub EOD snapshots carry `last_quote_time = "unknown"`, `quote_age_seconds = null`, and `quote_size_present = False`; intraday moves between the option snapshot and the 16:00 ET SIP equity close add put–call parity noise and contaminate IV comparisons on fast days.
4. **No borrow / hard-to-borrow costs, flat 1M rate, single ATM strike:** High-volatility names (`TSLA`, `COIN`, `MARA`, `MSTR`) can carry non-zero stock borrow fees that shift synthetic forwards and put–call implied-vol differentials; our pricer uses a flat 1M Treasury rate and evaluates one ATM strike per ticker-week (no skew or term structure).
5. **American lattice IV identifiability & discretization:** Deep inside the early-exercise region, American option prices flatten with respect to $\sigma$ (weak IV identifiability; `docs/m2a_spec.md` §2.4/§2.6). While all `2,269` ATM legs were well-identified (`3–6` Brent iterations, max lattice shift `0.029 bps` at `N = 500`), deep-ITM extensions would require explicit vega-floor filtering.
6. **Coverage & shared 2024–2025 calendar:** `MSTR` has `0/96` rows in DoltHub (`no_data`), `COIN` (`31` wks), `PLTR` (`66` wks), and `MARA` (`79` wks) enter only after S&P 1500 inclusion, high-volatility buckets carry M1D sparsity flags (`min_ticker_weeks_below_5`), and all 16 tickers share the same 2024–2025 macroeconomic shock calendar.
7. **Scope boundary:** **`M2B` (EWMA volatility)** and **`M2C` (SPY post-shock reversal)** remain explicitly out of scope for M2A.

---

## 11. Exact Reproduction Command (Windows PowerShell, `$0` Offline Cache)

All `outputs/m2a/` CSVs, JSONs, and PNG charts are reproduced deterministically offline from local `data/raw/` caches using the compiled C++17 binary:

```powershell
$env:PYTHONPATH="$PWD\python"; .\.venv\Scripts\python.exe -m qtlab_research.m2a_vrp_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m2a --pricer-bin .\build\Release\bsm_pricer_cli.exe
```

Generated artifacts under git-ignored `outputs/m2a/`:
- `m2a_leg_results.csv` (`2,269` rows, `61` columns), `m2a_cell_summary.csv`, `m2a_primary_tests.csv`, `m2a_block_sensitivity.csv`, `m2a_iv_exclusions.csv` (`1,222` rows), `m2a_ticker_summary.csv` (`32` rows across all `16` tickers), `m2a_convergence.csv` (`32` rows), `m2a_regression_report.json`, `summary_metrics.json`, and 3 charts (`m2a_eep_by_dividend_class.png`, `m2a_vrp_by_bucket.png`, `m2a_abs_err_euro_vs_amer.png`).
