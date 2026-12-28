# OE-30 Research Note: Offline Chain Eligibility Report & Held-Out Strike Feasibility

- **Task:** `OE-21-30-DOC` (documenting `OE-30-BLD` outputs under `outputs/oe30/`, governed by frozen [docs/oe30_spec.md](oe30_spec.md)). **Workstream:** `trading-research`
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Implementation revision:** `3f9f715` (`python/qtlab_research/oe30_chain_report.py`, `oe30_fixture.py`, `python/tests/test_oe30_chain_report.py`; `12` pytest tests passing with `QTLAB_REQUIRE_REAL_PRICER=1`, covering offline fixture determinism, all 16 injected defect/flag states, vendor-column mutation invariance, unknown metadata, hold-out arithmetic, and real-cache census reconciliation).
- **Inputs:** Read-only cached option chains (`..\repo\data\raw\{m1c,m1d}\options\*.parquet`, `14` covered equities + `MSTR` visible as `no_data`), raw underlying bars, `us_treasury_par_yields_2023_2025.csv`, and corporate-actions JSONs (all 32 file SHA-256 hashes recorded in `outputs/oe30/oe30_census_reconciliation.json`).

---

## 1. Census Reconciliation & Data-Integrity Guardrails

### 1.1 Exact §3 Baseline Census Reconciliation (`status = "pass"`, `mismatches = {}`)

Every frozen baseline figure from `PROP-OE00-BASELINE` and `docs/oe30_spec.md` §3 reproduced with **zero mismatches**:

| Stage / Metric | Frozen Target | Observed | Match |
| :--- | --: | --: | :---: |
| Tickers with cached option files (`MSTR` status) | `14` (`no_data`) | `14` (`no_data`) | exact |
| Rows loaded / standard rows (`other_symbol`, `adjusted_or_other_root`) | `63,362` / `63,362` (`0`, `0`) | `63,362` / `63,362` (`0`, `0`) | exact |
| Duplicate-key rows `(date, expiry, strike, cp)` | `0` | `0` | exact |
| Frozen M1B quote filter: **pass** | **`48,135`** | **`48,135`** | exact |
| … `bid_not_positive` | `3,885` | `3,885` | exact |
| … `ask_not_above_bid` (crossed/locked) | `2` | `2` | exact |
| … `midpoint_below_0.10` only / `mid<0.10 + spread>25%` / `spread>25%` only | `158` / `1,359` / `9,823` | `158` / `1,359` / `9,823` | exact |
| Ticker-dates / ticker-date-expiries (max raw expiries/date) | `1,187` / `1,629` (`2`) | `1,187` / `1,629` (`2`) | exact |
| Expiries with `>= 5` passing strikes on **each** side | `1,592` | `1,592` | exact |
| Ticker-dates by count of qualifying expiries `{0, 1, 2}` | `{0: 15, 1: 752, 2: 420}` | `{0: 15, 1: 752, 2: 420}` | exact |

### 1.2 Metadata & Zero Vendor-Leakage Guardrails

- **Unknown metadata preserved:** The DoltHub option cache has no quote-size or quote-timestamp columns. Every row in `outputs/oe30/oe30_row_ledger.parquet` preserves `quote_size = "unknown"`, `last_quote_time = "unknown"`, `quote_age_seconds = null`, and `quote_freshness_status = "unknown"` (never imputed as `0`; `size_below_1` fires `0` times).
- **Zero vendor IV/Greeks leakage:** Raw parquet columns `vol, delta, gamma, theta, vega, rho` are dropped at `m1b_data.load_options` and never read downstream; verified by the 6-column vendor-mutation test asserting bitwise-identical outputs.

---

## 2. Exact 11-Stage Row-Conservation Waterfall (`63,362` Rows)

Every input row maps to **exactly one** terminal state (`45,185 retained + 18,177 excluded = 63,362`):

| Order | Terminal State | Frozen or New | Rows | Share of 63,362 |
| :-: | :--- | :--- | --: | --: |
| 1 | `excluded:other_symbol` / `excluded:adjusted_or_other_root` | frozen (M1C) | `0` | `0.00%` |
| 2 | `excluded:duplicate_key` | frozen (M1C) | `0` | `0.00%` |
| 3a | `excluded:quote:non_finite_quote` | frozen (M1B) | `0` | `0.00%` |
| 3b | `excluded:quote:bid_not_positive` | frozen (M1B) | `3,885` | `6.13%` |
| 3c | `excluded:quote:ask_not_above_bid` | frozen (M1B) | `2` | `0.00%` |
| 3d | `excluded:quote:midpoint_below_0.10` *(incl. `1,359` also wide-spread)* | frozen (M1B) | `1,517` | `2.39%` |
| 3e | `excluded:quote:relative_spread_above_25pct` | frozen (M1B) | `9,823` | `15.50%` |
| 3f | `excluded:quote:size_below_1` *(no size col on cache)* | frozen (M1B) | `0` | `0.00%` |
| 4–6 | `excluded:missing_asof_input` / `split_basis` / `expiry_out_of_range` | new explicit | `0` | `0.00%` |
| 7 | `excluded:mid_below_american_intrinsic` | **new** (static Amer. arb.) | **`2,529`** | `3.99%` |
| 10a | `excluded:iv_mid:BELOW_LOWER_BOUND` | **new** (Stage 10 IV) | **`374`** | `0.59%` |
| 10b | `excluded:iv_mid:AT_LOWER_BOUND` | **new** (Stage 10 IV) | **`47`** | `0.07%` |
| 10c | `excluded:iv_unidentified` (`oe10.v1`) | **new** (Stage 10 `oe10.v1`) | **`0`** | `0.00%` |
| — | **`retained`** *(carries Stage 8/9/10 flags where applicable)* | terminal | **`45,185`** | **`71.31%`** |
| **Sum** | **Total accounted** | — | **`63,362`** | **`100.00%`** |

### 2.1 Separate New-Filter Effects on the Frozen `48,135` Pass-Quote Base

Reported independently so the frozen M1B census stays completely separable from OE-30's additions:

| New Stage / Flag | Count on `48,135` Base | Share of `48,135` | Effect |
| :--- | --: | --: | :--- |
| `stage4_missing_asof_input` | `0` | `0.00%` | exclude |
| `stage5_split_basis` | `0` | `0.00%` | exclude |
| `stage6_expiry_out_of_range` | `0` | `0.00%` | exclude |
| `stage7_mid_below_american_intrinsic` | `2,529` | `5.25%` | exclude |
| `stage8_flag_stale_looking` | **`1`** | `0.00%` | flag only (`KO 2025-07-16`, `2025-08-15` `62.5` put, bid/ask `0.17/0.20`, `S=69.27`, retained & `reliable`) |
| `stage9_flag_unpaired_strike` | `12,503` *(10,575 among retained; 10,910 across Stage-7 survivors prior to Stage 10, as 335 of the 421 Stage-10-excluded rows carried the flag)* | `25.97%` | flag only (excludes strike from OE-31 paired set `P`) |
| `stage10_iv_mid_not_ok` | `421` (`374` `BELOW_LOWER_BOUND`, `47` `AT_LOWER_BOUND`) | `0.87%` | exclude (`not_applicable` in `oe10.v1`) |
| `stage10_iv_unidentified` | **`0`** | `0.00%` | exclude |
| `stage10_flag_iv_weak` | **`123`** (`114` `QUOTE_SENSITIVE`, `9` `QUOTE_SENSITIVE;LOW_VEGA`) | `0.26%` | flag only (excluded from primary `P`, included in sensitivity) |
| `stage10_flag_iv_bid_or_ask_not_ok` | **`8,163`** (all on `bid`: `6,924` `SUB_INTRINSIC`, `1,208` `BELOW_LOWER_BOUND`, `31` `AT_LOWER_BOUND`; `ask` is `45,185/45,185` `OK`) | `16.96%` | flag only (omitted from valid IV band width & OE-31 weights) |

---

## 3. Stage 10 American IV (`N=500`, `oe10.v1`) & Bid/Ask IV Band Widths

- **Evaluated universe:** All `45,606` Stage-7 survivors were inverted at `mid` with `exercise="american"`, `steps=500`, and `diagnostics=True` (`17,756` rows excluded at Stages 1–7 were `not_evaluated`).
- **`oe10.v1` identifiability breakdown (`45,606` evaluated):**
  - **`reliable`: `45,062`** (`98.81%`)
  - **`weak`: `123`** (`0.27%`; `114` `QUOTE_SENSITIVE`, `9` `QUOTE_SENSITIVE;LOW_VEGA`; concentrated in low-vol dividend names: `KO` 23, `JNJ` 19, `MRK` 17, `AAPL` 15, `MARA` 14, `PEP` 13, `PG` 9, `ABBV` 6, `NVDA` 3, `AMD` 2, `MSFT` 2; `0` in `TSLA`, `COIN`, `PLTR`)
  - **`unidentified`: `0`** (`0.00%`)
  - **`not_applicable`: `421`** (`0.92%`; `374` `BELOW_LOWER_BOUND` + `47` `AT_LOWER_BOUND`)
- **Bid/ask IV inversion (`45,185` retained rows, `diagnostics=False`):**
  - `iv_ask` succeeded (`OK`) on **`45,185 / 45,185` (`100.0%`)** of retained rows.
  - `iv_bid` succeeded (`OK`) on **`37,022 / 45,185` (`81.93%`)** of retained rows; the remaining `8,163` had bids below intrinsic (`6,924` `SUB_INTRINSIC`), below lower bound (`1,208`), or at lower bound (`31`) — common for deep-ITM EOD bids.
  - **Valid IV band width (`iv_ask - iv_bid`, `n = 37,022`):** **median `1.6714` vol pts**, **p95 `17.8949` vol pts**, max `103.96` vol pts.

---

## 4. Per-Ticker Funnel, Coverage & Held-Out Strike Feasibility for OE-31 (§6)

Feasibility requires `|P| >= 7` paired retained strikes (`>= 2` strictly below `S`, `>= 2` strictly above `S`), yielding `n_holdout = floor((|P| - 4)/3) >= 1` held-out strike (`>= 2` legs) and `n_train >= 6` (wings preserved in training).

| Ticker | Status | Loaded | Frozen Pass | Retained | Dates | Slices | Primary (`reliable`) Feasible / Thin / Empty | Sens. (`rel ∪ weak`) Feasible | Dates `>=1` Feas. (%) | Med. `|P|` (Max) | Weak Legs | Valid Band `n` (Med / p95 vol pts) |
| :--- | :---: | --: | --: | --: | --: | --: | :---: | --: | :---: | :---: | --: | :---: |
| **TSLA** | `ok` | `5,668` | `5,652` | `5,635` | `92` | `126` | **`126` / `0` / `0`** | `126` | `92/92` (`100.0%`) | `23.0` (`27`) | `0` | `5,429` (`0.85` / `13.26`) |
| **AMD** | `ok` | `4,712` | `4,595` | `4,539` | `92` | `126` | **`125` / `1` / `0`** | `125` | `92/92` (`100.0%`) | `18.0` (`27`) | `2` | `4,204` (`1.21` / `14.71`) |
| **NVDA** | `ok` | `5,304` | `5,068` | `4,971` | `92` | `126` | **`124` / `2` / `0`** | `124` | `92/92` (`100.0%`) | `19.0` (`27`) | `3` | `4,633` (`1.09` / `15.61`) |
| **AAPL** | `ok` | `5,388` | `4,653` | `4,267` | `92` | `126` | **`122` / `2` / `2`** | `122` | `92/92` (`100.0%`) | `15.0` (`23`) | `15` | `3,351` (`0.78` / `11.24`) |
| **MSFT** | `ok` | `5,798` | `4,614` | `4,209` | `92` | `125` | **`111` / `12` / `2`** | `111` | `83/92` (`90.2%`) | `13.0` (`26`) | `2` | `3,267` (`1.17` / `12.62`) |
| **MARA** | `ok` | `3,282` | `2,881` | `2,872` | `79` | `112` | **`96` / `14` / `2`** | `98` | `71/79` (`89.9%`) | `12.0` (`21`) | `14` | `2,821` (`5.03` / `34.18`) |
| **PLTR** | `ok` | `3,422` | `3,323` | `3,307` | `66` | `92` | **`90` / `1` / `1`** | `90` | `66/66` (`100.0%`) | `18.0` (`25`) | `0` | `3,190` (`1.81` / `15.47`) |
| **COIN** | `ok` | `2,062` | `1,829` | `1,821` | `31` | `47` | **`43` / `3` / `1`** | `43` | `31/31` (`100.0%`) | `18.0` (`27`) | `0` | `1,713` (`4.11` / `22.34`) |
| **ABBV** | `ok` | `4,760` | `2,941` | `2,636` | `92` | `125` | **`37` / `75` / `13`** | `37` | `34/92` (`37.0%`) | `4.0` (`12`) | `6` | `1,689` (`3.77` / `22.11`) |
| **MRK** | `ok` | `4,540` | `2,607` | `2,353` | `92` | `125` | **`34` / `70` / `21`** | `35` | `29/92` (`31.5%`) | `4.0` (`15`) | `17` | `1,650` (`3.25` / `21.68`) |
| **PEP** | `ok` | `4,788` | `2,839` | `2,503` | `92` | `125` | **`31` / `84` / `10`** | `31` | `28/92` (`30.4%`) | `4.0` (`13`) | `13` | `1,607` (`2.22` / `19.20`) |
| **KO** | `ok` | `4,640` | `2,224` | `1,911` | `91` | `124` | **`16` / `96` / `12`** | `16` | `13/91` (`14.3%`) | `4.0` (`12`) | `23` | `1,416` (`1.95` / `22.77`) |
| **PG** | `ok` | `4,400` | `2,400` | `2,031` | `92` | `125` | **`8` / `88` / `29`** | `8` | `8/92` (`8.7%`) | `2.0` (`10`) | `9` | `948` (`2.27` / `17.83`) |
| **JNJ** | `ok` | `4,598` | `2,509` | `2,130` | `92` | `125` | **`6` / `87` / `32`** | `6` | `6/92` (`6.5%`) | `2.0` (`8`) | `19` | `1,104` (`2.64` / `22.01`) |
| **MSTR** | **`no_data`** | `0` | `0` | `0` | `0` | `0` | `0` / `0` / `0` | `0` | `0/0` | — | `0` | `0` |
| **TOTAL** | — | **`63,362`** | **`48,135`** | **`45,185`** | **`1,187`** | **`1,629`** | **`969` / `535` / `125`** | **`972`** | **`737/1,187` (`62.09%`)** | — | **`123`** | **`37,022` (`1.67` / `17.89`)** |

*Sensitivity (`reliable ∪ weak`):* adds only **`3` feasible slices** (`+2` `MARA`, `+1` `MRK` → `972` feasible / `532` thin / `125` empty; `739/1,187 = 62.26%` ticker-dates), showing that `oe10.v1` `weak` flags barely affect slice eligibility.

---

## 5. Implications for OE-31 Single-Expiry Smile Fitting

1. **Sharp liquidity bifurcation across tickers:** All `14` covered equities have at least `6` feasible slices (`0` covered tickers have zero; `MSTR` has `no_data`), so every covered stock contributes to OE-31's equal-stock score — **but coverage is highly uneven**:
   - **High-liquidity / high-vol names (`8` stocks, `837/969 = 86.4%` of feasible slices):** `TSLA` (`126`), `AMD` (`125`), `NVDA` (`124`), `AAPL` (`122`), `MSFT` (`111`), `MARA` (`96`), `PLTR` (`90`), and `COIN` (`43`, `100%` of its 31 archived dates) have median `12–23` paired reliable strikes per slice and `90–100%` date coverage.
   - **Sparse dividend staples/healthcare (`6` stocks, only `132/969 = 13.6%` of feasible slices):** **`JNJ` (`6` feasible slices across `6/92` dates, `6.5%`)**, **`PG` (`8` slices across `8/92` dates, `8.7%`)**, and **`KO` (`16` slices across `13/91` dates, `14.3%`)** are heavily pruned by wide spreads, `bid = 0`, sub-intrinsic mids, and unpaired strikes (`unpaired_strike` flags `972–1,472` retained rows per name), with `PEP` (`31`), `MRK` (`34`), and `ABBV` (`37`) in the `30–37%` date-coverage tier.
2. **Equal-stock vs pooled sensitivity in OE-31:** Because `JNJ` (`6` slices) and `PG` (`8` slices) receive the same equal-stock weight as `TSLA` (`126` slices), OE-31 MUST inspect sparsity flags and report both equal-stock and pooled-slice averages side-by-side (and note `JNJ`/`PG`/`KO` small slice counts explicitly).
3. **Additional OE-31 paired-band attrition:** OE-30 §6 defines `P` using retained `reliable` paired strikes (`969` feasible slices), whereas OE-31 §2 additionally requires valid `OK` bid/ask IV bands on the OTM leg for spread weighting. Because `8,163` retained rows carry `flag:iv_bid_or_ask_not_ok` (mostly ITM bids `SUB_INTRINSIC`, while OTM bids have positive time value), OE-31 should report the exact slice count before and after the bid/ask-band requirement.
4. **No term structure possible:** Every ticker-date holds at most `2` raw expiries (`1,629` slices across `1,187` dates), confirming OE-31 is strictly single-expiry on this archive and calendar-arbitrage checks remain synthetic-only.
5. **Wide bands on high-vol names:** `MARA` (`median 5.03`, `p95 34.18` vol pts) and `COIN` (`4.11` / `22.34` vol pts) have far wider IV bands than `AAPL` (`0.78`) or `TSLA` (`0.85`), validating OE-31's inverse-band-width-squared weighting and inside-spread evaluation.
