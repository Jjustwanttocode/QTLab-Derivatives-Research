# OE-21 Research Note: Matched 2×2 Exercise × Volatility Experiment (Exploratory Reanalysis)

- **Task:** `OE-21-30-DOC` (documenting `OE-21-BLD` outputs under `outputs/oe21/`, governed by frozen [docs/oe21_spec.md](oe21_spec.md)). **Workstream:** `trading-research`
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Status:** **`exploratory = true`**, **`promotion_of_097_authorized = false`**
- **Source Provenance (`outputs/oe21/summary_metrics.json`):**
  - M2A legs (`..\repo\outputs\m2a\m2a_leg_results.csv`): SHA-256 `0ac353be42aea98de06ee386ce82cfeee979885e4bd869de8f05a18f0e0b8525` (`2,269` rows)
  - M2B contracts (`..\repo-m2b\outputs\m2b\m2b_contract_results.csv`): SHA-256 `c13de29c52c136f9cd77000e31e66f51deaf91218bc8e8c9f4fa8ef09193b2fe` (`2,269` rows)
  - Pricer binary (`bsm_pricer_cli.exe`, `N=500` American CRR / BSM, `13` batch subprocess calls): SHA-256 `7d627d04efee511d6610cf49a4ee9cc7694a6cf85ab67a2aa1f9cc593f64bb50`

> [!WARNING]
> **Exploratory (Post-Hoc) Reanalysis — No Promotion of `EWMA(0.97)`.** The `2024–2025` quotes and underlying bars were previously inspected across M1B–M1D, M2A, and M2B. Every estimate, confidence interval, and p-value below carries `exploratory = true`. `EWMA(0.97)` is **not** promoted to a default; confirmatory testing is reserved for the sealed prospective protocol in §7 (`status = "pending_data"`).

---

## 1. Executive Summary

Holding contract inputs, dates, quotes, and the C++17 pricer strictly identical across all **`2,269` matched legs** (`1,047` paired ticker-weeks = `955` equity + `92` SPY primary; `175` single-leg weeks separate; `MSTR` visible as `no_data`), the 2×2 crossing of `{European BSM, American CRR N=500}` × `{RV60, EWMA(0.97)}` separates the volatility-input effect from the exercise-style effect:

1. **The volatility-input effect dominates by ~70–100×.** On `combined_15` (`14` covered equities, `955` paired weeks), replacing `RV60` with `EWMA(0.97)` reduces equal-stock paired MAE by **`-7.247 bps`** under European exercise (`V_E`, 95% CI `[-14.574, -0.958]`, two-sided `p = 0.0359`; pooled `-7.960 bps`) and **`-7.212 bps`** under American exercise (`V_A`, 95% CI `[-14.540, -0.932]`, `p = 0.0368`; pooled `-7.921 bps`), lifting inside-spread hit rate from `8.95%` (`E60`) / `8.80%` (`A60`) to `9.84%` (`E97`) / `10.21%` (`A97`).
2. **The exercise-style effect is near zero on ATM 21–45 DTE options.** Moving European → American changes equal-stock MAE by **`+0.073 bps`** at `RV60` (`X60`, CI `[-0.116, +0.265]`, `p = 0.4542`) and **`+0.109 bps`** at `EWMA(0.97)` (`X97`, CI `[-0.077, +0.291]`, `p = 0.2608`).
3. **Overall exercise × volatility interaction `INT` is negligible and statistically indistinguishable from zero.** `INT = V_A - V_E = X97 - X60 = +0.0354 bps` equal-stock (95% CI `[-0.0368, +0.1155]`, `p = 0.3589`; pooled `+0.0389 bps`, `[-0.0432, +0.1303]`). All 14 leave-one-stock-out CIs span zero (`[+0.0252, +0.0464]` bps).
4. **Anchor check (`EWMA(0.94)`):** Consistent with M2B H1, `V_E_94 = -0.153 bps` (`[-14.212, +11.618]`) and `V_A_94 = -0.216 bps` (`[-14.292, +11.542]`) remain null, with `INT_94 = -0.0634 bps` (`[-0.1340, +0.0045]`, `p = 0.0730`).
5. **Informational Holm adjustment (`m = 5` family `{X60, X97, V_E, V_A, INT}`):** No estimand has Holm-adjusted `p < 0.05` on `combined_15` (`V_E` and `V_A` both `p_holm = 0.1795`; `INT`, `X60`, `X97` `p_holm = 0.7823`).

---

## 2. Join Reconciliation, Regression Guards, Anchors & Causality Audit

### 2.1 Attrition & Strict 6-Key Join (`oe21_attrition.csv`, `reconciliation`)

Joined on `(ticker, week_wednesday, date, option_type, strike, expiry)` with exact float strike comparison:
- **Rows:** `2,269` M2A = `2,269` M2B = **`2,269` matched** (`0` duplicates in either file, `0` unmatched rows, `0` silent exclusions).
- **Input identity:** `max_abs_delta = 0.0` (bitwise) across all 9 fields: `spot`, `T_years`, `rate_r`, `div_yield_q`, `vol_60d`, `bid`, `ask`, `mid`, and `A.euro_bsm_60` vs `B.model_60d`.
- **Sample partition:** `2,269` legs (`2,084` equity + `185` SPY) across `1,222` ticker-weeks = **`1,047` paired ticker-weeks** (`955` equity + `92` SPY; `2,094` paired legs, `0` `paired_date` disagreements) + **`175` single-leg weeks** (`174` equity + `1` SPY). `MSTR` remains visible with `status = "no_data"` (`0` rows).

### 2.2 Bitwise Regression Guards & Algebraic Identities

- **Pricer recomputation (`pricer_bitwise_max_abs_diff`):** `E60 vs A.euro_bsm_60 = 0.0`, `A60 vs A.amer_60 = 0.0`, `E97 vs B.model_ewma_097 = 0.0`, `E94 vs B.model_ewma_094 = 0.0`.
- **Volatility recomputation (`2,269/2,269` legs, tol `1e-12`):** `max_abs_diff = 0.0` on `vol_60d`, `vol_ewma_097`, and `vol_ewma_094` (fixed `lambda = 0.97` applied to every ticker including `SPY`).
- **Per-leg identities:** `INT = V_A - V_E` (`max_abs_diff = 0.0`), `INT = X97 - X60` (`2.49e-14`), `BEST = X60 + V_E + INT` (`2.84e-14`), `V_E` vs M2B `D_ewma_097_60` (`5.68e-14`), `X60` vs M2A `delta_abs_err_bps` (`5.15e-14`).

### 2.3 Frozen §7 Parity Anchors (All 4 `status = "pass"`)

| Anchor | Frozen Target (bps) | Observed (bps) | `|Diff|` (bps) | 95% CI (`L=6`) Parity |
| :--- | --: | --: | --: | :---: |
| **M2A H1** (`X60`, all `2,084` `combined_15` legs, eq-wt) | `+0.06492896735162254` (`+0.065`) | `+0.06492896735162253` | `1.39e-17` | `[-0.113, +0.242]` (match) |
| **M2B S3** (`V_E`, `955` paired equity wks, eq-wt) | `-7.246964530920648` (`-7.25`) | `-7.246964530920650` | `1.78e-15` | `[-14.574, -0.958]` (match) |
| **M2B H1** (`V_E_94`, `955` paired equity wks, eq-wt) | `-0.15305920908621115` (`-0.15`) | `-0.15305920908621065` | `5.00e-16` | `[-14.212, +11.618]` (match) |
| **M1D `D_bps`** (`20d - 60d`, `955` paired equity wks, eq-wt) | `+19.201391254639702` (`+19.20`) | `+19.201391254639702` | `0.0` | `[+2.167, +34.477]` (match) |

### 2.4 Causality Mutation & `d^-` Power Audit (`causality_audit: pass`)

Rule enforced: `adj-all` volatility closes strictly through `d^- = previous_expected(d)`; raw close `S_d` used only as valuation-date spot; lagged Treasury and TTM dividends strictly `<= d`. Tested across 4 ticker-dates (`SPY 2025-01-22`, `KO 2025-02-05`, `NVDA 2025-02-12`, `AMD 2025-02-12`):
- **Future mutation invariance:** mutating `225–277` `adj-all` rows (`>= d`), `224–239` raw rows (`> d`), and `220–235` Treasury rows (`> d`) produced **`future_mutation_bitwise_equal = true`** on all 4 checks.
- **Power check (`d^-` mutation):** perturbing `prev_expected_date` (`2025-01-21`, `2025-02-04`, `2025-02-11`) shifted `vol_60d` by `0.42–0.72`, `vol_ewma_097` by `0.63–1.01`, and `vol_ewma_094` by `1.00–1.47` (`power_check_passed = true` on all 4).

---

## 3. Primary 2×2 Decision Table & Arm Diagnostics (`paired`, `both`, `L=6`, `exploratory = true`)

### 3.1 Per-Arm MAE, Inside-Spread Rate & Distance Outside Spread (`oe21_arm_diagnostics.csv` & `oe21_ticker_summary.csv`)

| Cohort (Paired Wks / Legs) | Arm | Eq-Wt MAE (bps) | Pooled MAE (bps / `$`) | Pooled Bias (bps) | Inside Spread (%) | Dist Outside All (bps) | Dist Outside When Outside (bps) |
| :--- | :-: | --: | --: | --: | --: | --: | --: |
| **`combined_15`** (`955` / `1,910`) | `E60` | `84.294` | `85.441` / `$1.6276` | `+17.188` | `8.95%` | `75.482` | `82.905` |
| **`combined_15`** | `A60` | `84.368` | `85.511` / `$1.6289` | `+18.088` | `8.80%` | `75.550` | `82.836` |
| **`combined_15`** | `E97` | `77.047` | `77.481` / `$1.4753` | `+16.725` | `9.84%` | `67.554` | `74.929` |
| **`combined_15`** | `A97` | `77.156` | `77.589` / `$1.4774` | `+17.623` | `10.21%` | `67.674` | `75.369` |
| **`combined_15`** *(anchor)* | `E94` / `A94` | — | `85.454` / `85.460` | `+6.345` / `+7.248` | `7.64%` / `7.91%` | `75.369` / `75.380` | `81.607` / `81.851` |
| `original_9` (`605` / `1,210`) | `E60` / `A60` | `56.304` / `56.250` | `59.809` / `59.754` | `+2.116` / `+2.882` | `10.25%` / `10.25%` | `51.110` / `51.064` | `56.946` / `56.894` |
| `original_9` | `E97` / `A97` | `51.386` / `51.363` | `54.085` / `54.070` | `+1.829` / `+2.593` | `11.24%` / `11.57%` | `45.462` / `45.460` | `51.219` / `51.408` |
| `additional_6` (`350` / `700`) | `E60` / `A60` | `134.677` / `134.980` | `129.749` / `130.034` | `+43.242` / `+44.372` | `6.71%` / `6.29%` | `117.612` / `117.876` | `126.077` / `125.783` |
| `additional_6` | `E97` / `A97` | `123.237` / `123.583` | `117.923` / `118.245` | `+42.474` / `+43.604` | `7.43%` / `7.86%` | `105.741` / `106.073` | `114.226` / `115.118` |
| *`SPY` (Ref.)* (`92` / `184`) | `E60` / `A60` | `44.897` / `44.710` | `44.897` / `44.710` | `+5.748` / `+6.806` | `3.80%` / `4.89%` | `43.910` / `43.707` | `45.647` / `45.955` |
| *`SPY` (Ref.)* | `E97` / `A97` | `39.392` / `39.311` | `39.392` / `39.311` | `+9.893` / `+10.942` | `1.09%` / `1.63%` | `38.195` / `38.105` | `38.615` / `38.737` |
| *`SPY` (Ref., anchor)* | `E94` / `A94` | `40.350` / `40.074` | `40.350` / `40.074` | `+2.664` / `+3.725` | `2.72%` / `2.17%` | `39.201` / `38.932` | `40.296` / `39.797` |

### 3.2 Matched Arm Contrasts & Interaction (`oe21_decision_table.csv`, `B = 10,000`, `seed = 20260301`, `L = 6`)

| Cohort | Estimand | Eq-Wt (bps) | Eq-Wt 95% CI (`L=6`) | Eq-Wt `p_2s` (`p_holm` info) | Pooled (bps) | Pooled 95% CI (`L=6`) | Pooled `p_2s` |
| :--- | :--- | --: | :---: | --: | --: | :---: | --: |
| **`combined_15`** | `X60` (`A60-E60`) | `+0.0733` | `[-0.1158, +0.2646]` | `0.4542` (`0.7823`) | `+0.0695` | `[-0.1225, +0.2654]` | `0.4854` |
| **`combined_15`** | `X97` (`A97-E97`) | `+0.1087` | `[-0.0775, +0.2907]` | `0.2608` (`0.7823`) | `+0.1084` | `[-0.0808, +0.2946]` | `0.2686` |
| **`combined_15`** | `V_E` (`E97-E60`) | **`-7.2470`** | `[-14.5735, -0.9576]` | `0.0359` (`0.1795`) | `-7.9601` | `[-16.1983, -0.8149]` | `0.0421` |
| **`combined_15`** | `V_A` (`A97-A60`) | **`-7.2115`** | `[-14.5398, -0.9321]` | `0.0368` (`0.1795`) | `-7.9212` | `[-16.1482, -0.7854]` | `0.0426` |
| **`combined_15`** | **`INT`** (`V_A-V_E`) | **`+0.0354`** | **`[-0.0368, +0.1155]`** | **`0.3589`** (`0.7823`) | **`+0.0389`** | **`[-0.0432, +0.1303]`** | **`0.3751`** |
| **`combined_15`** | `BEST` (`A97-E60`) | `-7.1382` | `[-14.3763, -0.8768]` | `0.0378` | `-7.8517` | `[-16.0072, -0.7235]` | `0.0436` |
| **`combined_15`** | `V_E_94` / `V_A_94` | `-0.1531` / `-0.2164` | `[-14.21, +11.62]` / `[-14.29, +11.54]` | `0.9809` / `0.9737` | `+0.0126` / `-0.0508` | `[-15.82, +13.37]` / `[-15.93, +13.33]` | `0.9986` / `0.9942` |
| **`combined_15`** | `INT_94` | `-0.0634` | `[-0.1340, +0.0045]` | `0.0730` | `-0.0635` | `[-0.1399, +0.0097]` | `0.0990` |
| `original_9` | `X60` / `X97` | `-0.0543` / `-0.0228` | `[-0.206, +0.107]` / `[-0.166, +0.126]` | `0.5067` / `0.7633` | `-0.0551` / `-0.0153` | `[-0.220, +0.124]` / `[-0.166, +0.144]` | `0.5330` / `0.8547` |
| `original_9` | `V_E` / `V_A` | `-4.9176` / `-4.8861` | `[-9.985, -0.980]` / `[-9.956, -0.975]` | `0.0310` / `0.0320` | `-5.7236` / `-5.6837` | `[-11.387, -1.253]` / `[-11.343, -1.241]` | `0.0264` / `0.0275` |
| `original_9` | `INT` | `+0.0315` | `[-0.0303, +0.1022]` | `0.3623` (`1.000`) | `+0.0399` | `[-0.0295, +0.1221]` | `0.3074` |
| `additional_6` | `X60` / `X97` | `+0.3030` / `+0.3455` | `[-0.003, +0.590]` / `[+0.048, +0.616]` | `0.0440` / `0.0161` | `+0.2850` / `+0.3222` | `[+0.008, +0.554]` / `[+0.047, +0.580]` | `0.0403` / `0.0182` |
| `additional_6` | `V_E` / `V_A` | `-11.4398` / `-11.3973` | `[-23.798, -0.019]` / `[-23.827, +0.017]` | `0.0596` / `0.0618` | `-11.8261` / `-11.7888` | `[-25.458, +1.119]` / `[-25.468, +1.148]` | `0.0796` / `0.0812` |
| `additional_6` | `INT` | `+0.0425` | `[-0.0716, +0.1549]` | `0.4664` (`0.4664`) | `+0.0373` | `[-0.0897, +0.1602]` | `0.5620` |
| *`SPY` (Ref.)* ¹ | `X60` / `X97` | `-0.1871` / `-0.0806` | `[-0.470, +0.097]` / `[-0.426, +0.260]` | `0.1965` / `0.6454` | `-0.1871` / `-0.0806` | *(identical; 1 ticker)* | `0.1965` / `0.6454` |
| *`SPY` (Ref.)* ¹ | `V_E` / `V_A` | `-5.5053` / `-5.3988` | `[-16.976, +3.455]` / `[-16.886, +3.507]` | `0.2994` / `0.3097` | `-5.5053` / `-5.3988` | *(identical)* | `0.2994` / `0.3097` |
| *`SPY` (Ref.)* ¹ | `INT` | `+0.1065` | `[-0.1524, +0.4014]` | `0.4474` (`1.000`) | `+0.1065` | *(identical)* | `0.4474` |

¹ `SPY` carries flags `sparse_stocks(<3);concentrated_single_ticker(>50pct)` as a single-ticker reference.

---

## 4. Block-Length Sensitivity, Single-Leg Sensitivity & LOSO

### 4.1 Block-Length Sensitivity (`combined_15`, paired, equal-stock, `L in {2, 4, 6, 8, 12}`)

| Estimand | Point (bps) | `L = 2` (CI; `p_2s`) | `L = 4` (CI; `p_2s`) | **`L = 6`** (CI; `p_2s`) | `L = 8` (CI; `p_2s`) | `L = 12` (CI; `p_2s`) |
| :--- | --: | :---: | :---: | :---: | :---: | :---: |
| `X60` | `+0.0733` | `[-0.064, +0.210]`; `0.294` | `[-0.100, +0.249]`; `0.406` | `[-0.116, +0.265]`; `0.454` | `[-0.119, +0.280]`; `0.469` | `[-0.112, +0.288]`; `0.479` |
| `X97` | `+0.1087` | `[-0.033, +0.250]`; `0.130` | `[-0.070, +0.284]`; `0.219` | `[-0.077, +0.291]`; `0.261` | `[-0.082, +0.297]`; `0.269` | `[-0.066, +0.300]`; `0.256` |
| `V_E` | `-7.2470` | `[-12.42, -2.23]`; `0.0053` | `[-13.91, -1.45]`; `0.0231` | `[-14.57, -0.96]`; `0.0359` | `[-14.88, -0.81]`; `0.0445` | `[-14.65, -0.56]`; `0.0435` |
| `V_A` | `-7.2115` | `[-12.41, -2.17]`; `0.0056` | `[-13.87, -1.41]`; `0.0243` | `[-14.54, -0.93]`; `0.0368` | `[-14.81, -0.79]`; `0.0454` | `[-14.62, -0.58]`; `0.0437` |
| **`INT`** | **`+0.0354`** | `[-0.017, +0.093]`; `0.205` | `[-0.031, +0.106]`; `0.306` | **`[-0.037, +0.116]`; `0.359`** | `[-0.040, +0.118]`; `0.387` | `[-0.048, +0.123]`; `0.428` |
| `INT_94` | `-0.0634` | `[-0.121, -0.006]`; `0.0297` | `[-0.129, +0.001]`; `0.0565` | `[-0.134, +0.005]`; `0.0730` | `[-0.135, +0.003]`; `0.0686` | `[-0.132, -0.001]`; `0.0590` |

Qualitative conclusions are invariant across all 5 block lengths: `V_E` and `V_A` remain negative with 95% CIs below 0, while `X60`, `X97`, and `INT` span 0 at every `L`.

### 4.2 Leave-One-Stock-Out (LOSO) for `INT` (`combined_15`, paired, `L = 6`)

Across all 14 omissions (`n_contributing_stocks = 13`, `B_valid = 10,000`), `INT` stays within **`[+0.0252, +0.0464]` bps** (min omitting `PLTR`: `+0.0252`, CI `[-0.0438, +0.0972]`, `p = 0.479`; max omitting `MARA`: `+0.0464`, CI `[-0.0185, +0.1224]`, `p = 0.191`). Every LOSO 95% CI spans zero.

### 4.3 Separate Single-Leg Sensitivity (`175` ticker-weeks; never pooled into primary)

- **`combined_15` (`174` single-leg weeks across `12` stocks, flag `min_ticker_weeks_below_5`):** equal-stock `V_E = +2.178 bps` (`[-12.805, +9.113]`, `p = 0.721`), `V_A = +2.220 bps` (`[-12.742, +9.170]`, `p = 0.717`), `INT = +0.0420 bps` (`[+0.0077, +0.0922]`, `p = 0.0579`); pooled `V_E = -1.333`, `V_A = -1.253`, `INT = +0.0803 bps` (`p = 0.0428`). Notice the equal-stock vs pooled sign split in `V_E`/`V_A` is driven by only `10` single-leg weeks in `additional_6` (`3` stocks, `V_A = +34.56 bps` eq-wt vs `+2.68 bps` pooled; `original_9` `164` weeks has `V_A = -8.56 bps` eq-wt).
- **`SPY` (`1` single-leg week; `B_valid = 6,432`, all 5 sparsity flags):** `X60 = +1.927`, `X97 = +1.933`, `V_E = -2.863`, `V_A = -2.857`, `INT = +0.0064` bps (`SE = 0`, single observation).

---

## 5. Subgroups, Mechanism & Sparse-Cell Disclosures (`AMD`, `COIN`, `MSTR`)

### 5.1 Pre-Registered Groupings (`combined_15`, paired, equal-stock, `L = 6`)

| Grouping | Cell | Stks (`TW`) | `X60` (bps) | `X97` (bps) | `V_E` (bps) | `V_A` (bps) | `INT` (bps) [95% CI] | Flags |
| :--- | :--- | :---: | --: | --: | --: | --: | :---: | :--- |
| Option type | `call` | `14` (`955`) | `-0.0005` | `-0.0004` | `-7.2695` | `-7.2695` | `+0.0000` `[-0.0001, +0.0002]` | *(none)* |
| Option type | `put` | `14` (`955`) | `+0.1470` | `+0.2179` | `-7.2244` | `-7.1535` | `+0.0709` `[-0.0736, +0.2309]` | *(none)* |
| Vol bucket | `< 20%` | `8` (`242`) | `-0.3266` | `-0.3635` | `-1.5077` | `-1.5447` | `-0.0369` `[-0.1003, +0.0280]` | *(none)* |
| Vol bucket | `20–40%` | `9` (`276`) | `+0.0344` | `+0.0121` | `-5.1178` | `-5.1402` | `-0.0224` `[-0.1149, +0.0611]` | `min_tw<5` |
| Vol bucket | `40–60%` | `6` (`215`) | `+0.1980` | `+0.3441` | `-19.0139` | `-18.8678` | `+0.1461` `[-0.0114, +0.4527]` | `min_tw<5` |
| Vol bucket | `>= 60%` | `6` (`222`) | `+0.6108` | `+0.6520` | `-29.6298` | `-29.5886` | `+0.0412` `[-0.0736, +0.1752]` | `min_tw<5` |
| Regime | `cooldown` | `14` (`552`) | `+0.0937` | `+0.0273` | `-13.8483` | `-13.9146` | **`-0.0663`** `[-0.1318, -0.0008]` | *(none)* |
| Regime | `rising_or_flat` | `14` (`403`) | `+0.0435` | `+0.2205` | `+1.8891` | `+2.0661` | **`+0.1770`** `[+0.0726, +0.3017]` | *(none)* |
| Contrast | `cool - rise/flat` | `14` (`955`) | `+0.0502` | `-0.1932` | `-15.7374` | `-15.9807` | **`-0.2433`** `[-0.3458, -0.1493]` | *(none)* |

**Economic mechanism for the small regime-dependent interaction:** Continuous-`q` calls have near-zero EEP (`INT = +0.0000 bps`), so all interaction lives in puts (`INT = +0.0709 bps`). In `cooldown`, `EWMA(0.97)` responds faster downward than `RV60`, reducing put overshoot so positive American EEP is slightly less harmful (`INT = -0.0663 bps`, `p = 0.0477`). In `rising_or_flat`, `EWMA(0.97)` sits higher than `RV60`, making puts overshoot mid more frequently so positive EEP adds slightly more error (`INT = +0.1770 bps`, `p = 0.0049`). Even the `cooldown - rising/flat` contrast in `INT` (`-0.243 bps`, `p = 0.0002`) is ~65× smaller than the `-15.98 bps` volatility-input contrast.

### 5.2 Explicit Sparse-Cell Spotlight (`oe21_spotlight_cells.csv`: `AMD`, `COIN`, `MSTR`)

| Ticker | Vol Bucket | Paired Wks (Single / Legs) | `E60` / `A60` MAE (bps) | `E97` / `A97` MAE (bps) | `X60` / `X97` (bps) | `V_E` / `V_A` (bps) | `INT` (bps) | Flags |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | --: | :--- |
| **`AMD`** | `at_least_60pct` | **`3`** (`0` / `6`) | `301.29` / `302.28` | `213.66` / `214.65` | `+0.991` / `+0.997` | `-87.63` / `-87.62` | `+0.0067` | all 5 sparsity flags |
| `AMD` | `all` | `91` (`1` / `182`) | `109.69` / `110.01` | `94.44` / `94.90` | `+0.324` / `+0.461` | `-15.25` / `-15.11` | `+0.1371` | `sparse_stocks; conc(>50%)` |
| **`COIN`** | `40_to_60pct` | **`1`** (`0` / `2`) | `132.12` / `132.96` | `93.98` / `94.81` | `+0.833` / `+0.834` | `-38.14` / `-38.14` | `+0.0010` | all 5 sparsity flags |
| `COIN` | `at_least_60pct` | `29` (`1` / `58`) | `159.13` / `159.66` | `148.82` / `149.41` | `+0.526` / `+0.596` | `-10.32` / `-10.25` | `+0.0702` | `sparse_stocks; conc(>50%)` |
| `COIN` | `all` | `30` (`1` / `60`) | `158.23` / `158.77` | `146.99` / `147.59` | `+0.536` / `+0.604` | `-11.24` / `-11.18` | `+0.0678` | `sparse_stocks; conc(>50%)` |
| **`MSTR`** | `all` | **`0`** (`0` / `0`) | `no_data` | `no_data` | — | — | — | `no_data` (always visible) |

---

## 6. Per-Ticker Paired Summary (`oe21_ticker_summary.csv`, All 16 Tickers)

| Ticker | Cohort | Paired Wks (Single) | `E60` MAE (bps) | `A60` MAE (bps) | `E97` MAE (bps) | `A97` MAE (bps) | `X60` | `X97` | `V_E` | `V_A` | `INT` |
| :--- | :--- | :---: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| NVDA | `original_9` | `88` (`4`) | `114.58` | `114.67` | `94.09` | `94.26` | `+0.088` | `+0.170` | `-20.49` | `-20.41` | `+0.082` |
| MSFT | `original_9` | `80` (`11`) | `63.71` | `63.37` | `60.30` | `60.02` | `-0.343` | `-0.281` | `-3.41` | `-3.35` | `+0.062` |
| AAPL | `original_9` | `91` (`1`) | `61.12` | `61.13` | `52.54` | `52.71` | `+0.010` | `+0.164` | `-8.57` | `-8.42` | `+0.154` |
| PG | `original_9` | `50` (`29`) | `40.36` | `40.37` | `36.17` | `36.24` | `+0.017` | `+0.072` | `-4.19` | `-4.14` | `+0.055` |
| KO | `original_9` | `62` (`23`) | `34.47` | `34.19` | `33.85` | `33.56` | `-0.282` | `-0.284` | `-0.62` | `-0.62` | `-0.002` |
| PEP | `original_9` | `68` (`18`) | `34.40` | `34.44` | `40.22` | `40.22` | `+0.042` | `-0.000` | `+5.82` | `+5.78` | `-0.042` |
| JNJ | `original_9` | `48` (`29`) | `36.82` | `36.80` | `34.30` | `34.32` | `-0.021` | `+0.016` | `-2.52` | `-2.48` | `+0.037` |
| MRK | `original_9` | `54` (`28`) | `58.09` | `58.07` | `55.68` | `55.62` | `-0.022` | `-0.060` | `-2.41` | `-2.45` | `-0.038` |
| ABBV | `original_9` | `64` (`21`) | `63.18` | `63.21` | `55.32` | `55.32` | `+0.023` | `-0.003` | `-7.86` | `-7.89` | `-0.026` |
| AMD | `additional_6` | `91` (`1`) | `109.69` | `110.01` | `94.44` | `94.90` | `+0.324` | `+0.461` | `-15.25` | `-15.11` | `+0.137` |
| TSLA | `additional_6` | `92` (`0`) | `121.61` | `122.01` | `112.89` | `113.24` | `+0.399` | `+0.344` | `-8.72` | `-8.78` | `-0.055` |
| COIN | `additional_6` | `30` (`1`) | `158.23` | `158.77` | `146.99` | `147.59` | `+0.536` | `+0.604` | `-11.24` | `-11.18` | `+0.068` |
| PLTR | `additional_6` | `66` (`0`) | `131.68` | `131.82` | `141.86` | `142.17` | `+0.143` | `+0.312` | `+10.19` | `+10.36` | `+0.169` |
| MSTR | `additional_6` | `0` (`0`) | `no_data` | `no_data` | `no_data` | `no_data` | — | — | — | — | — |
| MARA | `additional_6` | `71` (`8`) | `152.17` | `152.29` | `120.00` | `120.01` | `+0.113` | `+0.006` | `-32.17` | `-32.28` | `-0.107` |
| *SPY* | *`reference`* | *`92` (`1`)* | *`44.90`* | *`44.71`* | *`39.39`* | *`39.31`* | *`-0.187`* | *`-0.081`* | *`-5.51`* | *`-5.40`* | *`+0.107`* |

---

## 7. Sealed Prospective Protocol (`status = "pending_data"`) & Limitations

- **Seal:** `docs/oe21_spec.md` §8 LF UTF-8 SHA-256 (lines 107–115, i.e., lines 107–114 + trailing LF, verified at runtime via `verify_sealed_protocol_s8()`) = **`feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88`**.[^seal-correction]

[^seal-correction]: Supersedes the earlier PowerShell 5.1 cp1252-decoded/UTF-8-reencoded mojibake digest `88d9a583e6e91b41dfc88ab9b236d4d2ec2a291317b2bf4f25198d12f20dbc5d` (`OE-21-CORR-R1`, `REV-OE-21-DOM` D1); `docs/oe21_spec.md` itself was never modified.
- **Window:** First 52 schedule Wednesdays strictly after `2025-12-31` under the frozen M2B holiday/early-close rule. Because the local cache ends `2025-12-31` and no network fetch is authorized, validation remains **`pending_data`**.
- **Pre-registered promotion gate:** `lambda = 0.97` may be proposed for promotion **only** if `V_A < 0` with its 95% CI excluding `0` **and** `INT`'s 95% CI includes `0` or lies `< 0` on those genuinely unseen dates — and even then requires separate Lead/user approval.
- **Limitations:** (1) `exploratory = true` same-sample reuse (`2024–2025`); (2) continuous-`q` American model omits discrete cash ex-dividend timing on calls (see OE-50); (3) EOD quotes have `last_quote_time = "unknown"` and DoltHub equity legs lack quote sizes (`quote_size_present = False`); (4) `lambda = 0.97` was selected inside the same research programme (M2B Track 1 pre-2024 calibration).
