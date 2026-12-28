# OE-30 Frozen Pre-Analysis Specification: Offline Chain Eligibility Report

- **Task:** `OE-21-30-SPEC` (feeds `OE-30`, then `OE-31`). **Workstream:** `trading-research`
- **Base:** `shared/OE-00-local-integration` (`ab16b94`). The cache is read-only: `..\repo\data\raw\{m1c,m1d}\options\*.parquet`.
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Status:** **Proposed frozen pre-analysis specification.** It takes effect when Lead accepts `PROP-OE30-SPEC`.
- **Freeze statement:** Written before any OE-30 code. The only counts cited are (i) the OE-00 census (`PROP-OE00-BASELINE`) and (ii) a read-only extension of that census run by the author with the frozen M1B/M1C helpers (`scratch/oe30_census.py`, not committed). Both are row counts only: no pricing, no IV and no smile fitting were done.

---

## 1. Purpose

Account for **every** cached option row of the 14 stocks, ending at either a retained row or one exact exclusion reason. Report coverage by ticker, date and expiry. Decide, per (ticker, date, expiry) slice, whether OE-31 can fit a smile with **held-out strikes**. Once OE-10 and OE-11 are available, add bid/mid/ask American IV inversion with `oe10.v1` quality flags.

## 2. Inputs and reused functions (frozen)

| Function | Role |
| :- | :- |
| `m1b_data.load_options(path)` | Loads parquet and normalises to columns `date, expiry, strike, cp, bid, ask, symbol`. |
| `m1c_data.standard_ticker_chain(frame, ticker)` | Keeps standard roots: `symbol == ticker` and OCC root == ticker; `1NVDA…`-style adjusted roots are excluded and counted. |
| `m1c_data.duplicate_key_rows(chain)` | Counts rows sharing `(date, expiry, strike, cp)`. |
| `m1b_quotes_study.quote_reasons(bid, ask, size=None)` | The frozen M1B quote filter: finite; bid > 0; ask > bid; mid ≥ 0.10; (ask − bid)/mid ≤ 0.25; size ≥ 1 when present. |
| As-of inputs (same as M1D/M2A) | raw close S_d; lagged 1M Treasury r(d) (≤ 7 calendar days stale); split-normalised TTM dividend yield q(d); `m1d_extreme_vol_study.verify_split_basis` (`BASIS_TOL = 0.10`). |

**Vendor IV and Greeks are forbidden as inputs.** The raw parquet carries `vol, delta, gamma, theta, vega, rho` (DoltHub), as observed in the census. They MUST NOT be read past `load_options`. A **mutation test** perturbs those six columns (e.g. ×10, NaN) and asserts that the outputs are bitwise identical.

**Unknown metadata stays unknown.** The cache has **no size column** and no quote timestamp. Outputs carry `quote_size = "unknown"`, `last_quote_time = "unknown"`, `quote_age_seconds = null` and `quote_freshness_status = "unknown"`, never 0 or an imputed value. The `size_below_1` reason therefore never fires on this cache, and the report says so.

## 3. Baseline census (author-run, read-only, reproducible)

| Stage | Count |
| :- | -: |
| Files / tickers | 14 (m1c: AAPL ABBV JNJ KO MRK MSFT NVDA PEP PG; m1d: AMD COIN MARA PLTR TSLA). **MSTR**: no file, so it is listed as `no_data`. |
| Rows loaded (`n_option_rows_loaded`) | **63,362** |
| Excluded `other_symbol` / `adjusted_or_other_root` | 0 / 0 |
| Standard rows | **63,362** |
| Duplicate-key rows | 0 (every ticker) |
| Quote filter: **pass** | **48,135** |
| … `bid_not_positive` | 3,885 |
| … `ask_not_above_bid` (crossed or locked) | 2 |
| … `midpoint_below_0.10` only | 158 |
| … `midpoint_below_0.10` + `relative_spread_above_25pct` | 1,359 |
| … `relative_spread_above_25pct` only | 9,823 |
| Ticker-dates | **1,187** (92 for most tickers; KO 91; COIN 31 from 2025-06-04; MARA 79 from 2024-06-05; PLTR 66 from 2024-10-02) |
| Ticker-date-expiries; max raw expiries per date | **1,629**; 2 |
| Expiries with ≥ 5 passing strikes on **each** side | **1,592** |
| Ticker-dates by number of such expiries | 2 → **420**, 1 → **752**, 0 → **15** |

The pass and fail rows sum to 63,362 exactly. Per-ticker loaded rows: AAPL 5,388; ABBV 4,760; JNJ 4,598; KO 4,640; MRK 4,540; MSFT 5,798; NVDA 5,304; PEP 4,788; PG 4,400; AMD 4,712; COIN 2,062; MARA 3,282; PLTR 3,422; TSLA 5,668.

**Coverage caveat:** the cache holds at most 2 expiries per ticker-date and only the expiries fetched for the M1C/M1D weekly schedule. OE-31 is therefore single-expiry by construction. No term structure is possible.

## 4. Row funnel (ordered precedence; exactly one terminal state per row)

| Order | Stage / reason code | Frozen or new |
| :-: | :- | :- |
| 0 | `loaded` (file SHA-256 recorded) | — |
| 1 | `excluded:other_symbol`, `excluded:adjusted_or_other_root` | frozen (M1C) |
| 2 | `excluded:duplicate_key` (all rows of a colliding key) | frozen (M1C) |
| 3 | `excluded:quote:<first reason>`, precedence non_finite_quote > bid_not_positive > ask_not_above_bid > midpoint_below_0.10 > relative_spread_above_25pct > size_below_1. The full reason list is also stored. | frozen (M1B) |
| 4 | `excluded:missing_asof_input` (no raw close on d, rate stale > 7 d, missing q) | frozen inputs, new explicit code |
| 5 | `excluded:split_basis` (`verify_split_basis` flag on (ticker, d)) | frozen check, new code |
| 6 | `excluded:expiry_out_of_range` (calendar DTE < 1, or T ≤ 0) | **new** |
| 7 | `excluded:mid_below_american_intrinsic` (mid < max(±(S−K), 0) − 1e-12·max(S,K)) | **new** (static no-arbitrage, American representation) |
| 8 | `flag:stale_looking`: identical (bid, ask) to the same contract's previous cached date **and** \|ΔS/S\| ≥ 2%. Flag only; the row is retained. | **new** |
| 9 | `flag:unpaired_strike`: no opposite-type contract passes stages 1–7 at the same (ticker, d, expiry, strike) | **new** |
| 10 | IV quality (after OE-10/OE-11). American IV at N = 500 of bid, mid and ask, each with `oe10.v1` diagnostics. `excluded:iv_mid:<reason_code>` if mid is not `OK`; `excluded:iv_unidentified` if mid is `unidentified`; `flag:iv_weak`; `flag:iv_bid_or_ask_not_ok:<code>`. The **band width** `iv_ask − iv_bid` (vol pts) is reported for every retained row. | **new** |
| — | Terminal: `retained` (with flags) | — |

Each **new** stage (4–10) MUST also be reported as a **separate** "would-exclude" count on the frozen 48,135 pass-quote base. The frozen census then stays reproducible on its own, and the effect of each new filter is visible (roadmap: "document any new filter separately").

## 5. Coverage outputs (`outputs/oe30/`, gitignored)

| File | Content |
| :- | :- |
| `oe30_row_ledger.parquet` | One row per loaded input row: key, ticker, file, terminal state, full reason list, all flags, as-of inputs, IVs and diagnostics once available. |
| `oe30_funnel.csv` | Counts per stage × ticker plus a grand total; the totals MUST equal 63,362 and the frozen pass count 48,135. |
| `oe30_coverage_ticker_date_expiry.csv` | Per (ticker, d, expiry): raw strikes per side, passing strikes per side, paired strikes, retained, `iv_reliable` count, band-width median/p95, feasibility (§6). |
| `oe30_census_reconciliation.json` | The §3 numbers recomputed and compared exactly; any mismatch is an error. |
| `oe30_summary.md` | Human-readable funnel, coverage per ticker (MSTR `no_data`), and new-filter effects. |

## 6. Held-out strike feasibility for OE-31 (frozen)

On each (ticker, d, expiry) slice, let 𝒫 be the **paired strikes**: both call and put are retained and mid-IV is `reliable` (or `reliable ∪ weak` as a reported sensitivity).

- **Feasible (`holdout_feasible = true`)** iff |𝒫| ≥ 7 **and** at least 2 paired strikes lie strictly below S_d **and** at least 2 strictly above.
- **Frozen hold-out rule for OE-31:** sort 𝒫 by strike. Always keep the two outermost strikes on each side in training (wing policy). Among the remaining interior strikes, hold out every 3rd (indices 2, 5, 8, … counted from the lowest interior strike). Both the call and the put at a held-out strike are withheld. This requires ≥ 2 held-out and ≥ 5 training strikes, which the ≥ 7 threshold ensures.
- **Thin-chain fallback:** slices with 1 ≤ |𝒫| < 7 are `thin` (OE-31 uses only the flat-ATM baseline). Slices with |𝒫| = 0 are `empty`.
- **Reported counts:** feasible / thin / empty slices per ticker and in total, and the share of ticker-dates with ≥ 1 feasible expiry.

## 7. Tests and deterministic fixture

- **Fixture:** `python/qtlab_research/oe30_fixture.py` (seeded and offline) builds a small synthetic chain for 2 tickers × 3 dates × 2 expiries with known terminal states. The report MUST run on it without the private cache, and two runs MUST produce bitwise-identical output hashes.
- **Injected bad rows:** each must land in exactly its expected state, and rows in must equal rows out.

  | Injected defect | Expected state |
  | :- | :- |
  | duplicate key | `duplicate_key` |
  | `1XYZ` adjusted root | `adjusted_or_other_root` |
  | other symbol | `other_symbol` |
  | NaN ask | `non_finite_quote` |
  | bid = 0 | `bid_not_positive` |
  | ask = bid | `ask_not_above_bid` |
  | ask < bid | `ask_not_above_bid` |
  | mid = 0.05 | `midpoint_below_0.10` |
  | spread 40% | `relative_spread_above_25pct` |
  | missing rate day | `missing_asof_input` |
  | split-basis date | `split_basis` |
  | expiry = d | `expiry_out_of_range` |
  | put mid < K − S | `mid_below_american_intrinsic` |
  | repeated quote with a 3% spot move | `stale_looking` flag |
  | call without put | `unpaired_strike` flag |
  | named OE-10 case quote | `iv_unidentified`, once OE-10 is available |
- **Vendor-column mutation test** (§2) and **unknown-metadata test**: no size column gives `quote_size = "unknown"`.
- **Census reconciliation test** on the real cache, skipped when the cache is absent and never faked: the §3 numbers must match exactly.

## 8. Ownership, exclusions, exit

- **Own:** `python/qtlab_research/oe30_chain_report.py`, `python/qtlab_research/oe30_fixture.py`, `python/tests/test_oe30_chain_report.py`, `docs/oe30_note.md`.
- **Must not:** modify the reused M1B/M1C/M1D functions, modify the cache, fetch data, or use vendor IV/Greeks.
- **Exit:**
  - every one of the 63,362 rows is accounted for, and the frozen census is reproduced exactly;
  - coverage by ticker/date/expiry is reported;
  - held-out feasibility is reported;
  - new filters are documented separately;
  - unstable roots are rejected and band widths reported once OE-10/OE-11 land;
  - injected-row and fixture tests pass.

## 9. Limitations

1. EOD quotes have unknown timestamps. `stale_looking` is a heuristic flag, not proof of staleness.
2. At most 2 expiries per date: no calendar-arbitrage or term-structure checks are possible.
3. Continuous-q American representation. Static bounds use the American intrinsic only; European bounds belong to OE-31's European representation.
4. IV stages depend on OE-10/OE-11 being merged. Until then stage 10 is reported as `not_run`.
