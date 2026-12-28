# OE-21 Frozen Pre-Analysis Specification: Matched 2×2 Exercise × Volatility Experiment (Exploratory Reanalysis)

- **Task:** `OE-21-30-SPEC` (feeds `OE-21`). **Workstream:** `trading-research`
- **Base:** `shared/OE-00-local-integration` (proposals accepted at `ab16b94`). Inputs are read-only `..\repo` (M2A `c08d53c`) and `..\repo-m2b` (M2B `a51d3e8`) outputs and caches.
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Status:** **Proposed frozen pre-analysis specification** (pending Lead acceptance of `PROP-OE21-SPEC`).
- **Freeze statement:** Written before any OE-21 arm, difference or interaction was computed. The only numbers cited are already-published M2A/M2B anchors (`docs/m2a_study_report.md`, `docs/m2b_study_report.md`) and the OE-00 join audit (`PROP-OE00-BASELINE`).
- > [!WARNING]
  > **Exploratory (Post-Hoc).** The 2024–2025 sample has already been inspected by M1B–M1D, M2A and M2B: σ60 vs mid, EWMA(0.97) vs 60d, and American vs European. Every OE-21 result on these dates MUST be labelled `exploratory = true`. Nothing in OE-21 may promote λ = 0.97 or American pricing to a default. Confirmation is reserved for the sealed prospective protocol in §8, whose status is `pending_data`.

---

## 1. Question

Holding every other input fixed, consider European vs American exercise (CRR, N = 500) crossed with trailing volatility input σ ∈ {RV60, EWMA(0.97)}. How large are the two main effects on |model − mid|, and do they **interact**? That is, does the exercise effect depend on which σ is used, and vice versa? EWMA(0.94), the M2B primary, is kept as the original anchor check (§4.4).

## 2. Data, join and reconciliation (abort on any failure)

| Source | File | Rows |
| :- | :- | -: |
| A (M2A) | `..\repo\outputs\m2a\m2a_leg_results.csv` | 2,269 |
| B (M2B) | `..\repo-m2b\outputs\m2b\m2b_contract_results.csv` | 2,269 |

1. **Strict key:** `(ticker, week_wednesday, date, option_type, strike, expiry)`, with strike parsed as float and compared exactly.
   - A duplicate key in either file aborts.
   - A row present in only one file aborts with `unmatched_rows` listed. No silent drops.
2. **Input identity:** on every joined row, `spot, T_years, rate_r, div_yield_q, vol_60d, bid, ask, mid` MUST be bitwise equal, and `A.euro_bsm_60 == B.model_60d` bitwise. The OE-00 baseline measured `max_abs_delta = 0.0` on all nine fields, with 2,269/2,269 common rows. Any nonzero difference aborts.
3. **Reconciliation targets** (asserted, never hard-coded into estimates):
   - 2,269 legs = 2,084 equity + 185 SPY.
   - 1,222 ticker-weeks = **1,047 paired** (955 equity + 92 SPY) + **175 single-leg** (174 equity + 1 SPY).
   - `paired_date` agrees between A and B on all rows (OE-00: 0 disagreements; 2,094 paired legs).
   - `MSTR` is present in every per-ticker table with status `no_data`.
4. **Provenance:** record the SHA-256 of both CSVs, of the binary, and of the cached bar/rate/dividend files used to recompute σ (§3).

## 3. Arms (identical rows; only σ and exercise vary)

| Arm | Definition | Source |
| :- | :- | :- |
| E60 | European BSM at `vol_60d` | `A.euro_bsm_60` (= `B.model_60d`) |
| A60 | American CRR, N = 500, at `vol_60d` | `A.amer_60` |
| E97 | European BSM at `vol_ewma_097` | `B.model_ewma_097` |
| **A97** | American CRR, N = 500, at `vol_ewma_097` | **new**: the unchanged M2A binary in `--batch-stdin` (`exercise = american`, `steps = 500`) |
| E94 / A94 | the same at `vol_ewma_094` (anchor) | `B.model_ewma_094` / new American call |

**Regression guards (abort before any estimate):**
- Recomputing E97 and E94 in batch reproduces `B.model_ewma_097/094` bitwise.
- Recomputing A60 reproduces `A.amer_60` bitwise.
- Recomputing `vol_60d`, `vol_ewma_097` and `vol_ewma_094` from cached closes with the frozen M2B estimator (`docs/m2b_spec.md` §2.2, closes through session d, N ≥ 120 contiguous returns, 252-day annualisation) reproduces B's columns to ≤ 1e-12. The fixed λ = 0.97 is used for **all** tickers including SPY (not `ewma_pre`).

**Causal information set:** every input at date d uses only data available by the 16:00 ET close of d: raw close S_d, rate r(d) with ≤ 7-day lag, TTM dividends through d, and σ from closes through d.

**Future-data mutation test (MUST pass on the fixture and on the cache in memory):**
- Multiply every close strictly after d by 1.5, insert a fake dividend after d, and shift every rate after d by +100 bp. All arms and inputs at d must stay **bitwise** unchanged.
- Power check: the same mutation applied at d−1 MUST change `vol_*` at d.

## 4. Scores and estimands

Per leg, in basis points of spot: $AE_k = 10^4\,|P_k - \text{mid}|/S$ for $k \in \{E60, A60, E97, A97\}$.

| Estimand | Leg score | Meaning |
| :- | :- | :- |
| X60 | $AE_{A60} - AE_{E60}$ | exercise effect at RV60 (= M2A ΔAE) |
| X97 | $AE_{A97} - AE_{E97}$ | exercise effect at EWMA(0.97) |
| V_E | $AE_{E97} - AE_{E60}$ | σ effect under European exercise (= M2B `D_ewma_097_60` per leg) |
| V_A | $AE_{A97} - AE_{A60}$ | σ effect under American exercise |
| **INT** | $(AE_{A97} - AE_{A60}) - (AE_{E97} - AE_{E60}) = V_A - V_E = X97 - X60$ | **interaction** |
| BEST | $AE_{A97} - AE_{E60}$ | combined change vs the M1D baseline |

Negative values favour the first arm. The same estimands are computed with 0.94 in place of 0.97 (`*_94`) as the anchor check.

**Per-arm diagnostics:**
- MAE in $ and bps; signed bias $P - \text{mid}$.
- **Inside-spread rate**: share of legs with bid ≤ P ≤ ask.
- **Distance outside the spread**: $10^4\max(\text{bid} - P,\ P - \text{ask},\ 0)/S$, averaged over all legs and over outside-only legs.

These follow `m1b_quotes_study.estimator_metrics`.

## 5. Samples, aggregation and groupings

- **Primary sample:** the 1,047 paired ticker-weeks. The ticker-week score is the mean of call and put, as in M2B §4.2.
- **Sensitivity:** the 175 single-leg ticker-weeks, analysed separately and never pooled into primary.
- **Equal-stock estimate:** for `combined_15`, average each stock's mean over its ticker-weeks, then average across the 14 contributing stocks (MSTR `no_data`). The **pooled** ticker-week mean is reported alongside, never merged. `original_9` and `additional_6` are also reported. **SPY** is always a separate reference row.
- **Groupings:**
  - option type (call, put, both);
  - causal `vol_120d` bucket (`below_20pct`, `20_to_40pct`, `40_to_60pct`, `at_least_60pct`);
  - M2A dividend class;
  - M2B regime (`cooldown` vs `rising_or_flat`).
- **Sparse-cell flags** (M1D §3.4, verbatim): `no_observations`, `sparse_stocks(<3)`, `sparse_ticker_weeks(<15)`, `sparse_calendar_weeks(<10)`, `concentrated_single_ticker(>50pct)`, `min_ticker_weeks_below_5`. The per-stock cells for **AMD** (3 weeks ≥ 60%) and **COIN** (1 week in 40–60%; 31 weeks overall) MUST be printed explicitly with their week counts. Leave-one-stock-out tables are reported for INT.

## 6. Inference (frozen, reusing M2B machinery)

- Joint calendar-week circular moving-block bootstrap on the 96-week master grid (`m1c_stocks_study._CountsCache` / `_infer`).
- B = 10,000; `seed = 20260301`; primary L = 6; sensitivity L ∈ {2, 4, 6, 8, 12}.
- Whole weeks are resampled across all stocks and both legs. A stock absent from a replicate drops out of that replicate's equal weighting, and $B_{\rm valid}$ is reported.
- Report: estimate, 95% percentile CI, bootstrap SE, and the **two-sided** centred p-value (M2B §4.3 formula).
- **No directional hypotheses and no confirmatory decisions.** Holm adjustment across {X60, X97, V_E, V_A, INT} is shown for information only. Each row carries `exploratory = true`.

## 7. Frozen anchors (parity checks; any mismatch aborts)

| Anchor | Required reproduction |
| :- | :- |
| M2A H1 | X60 on M2A's own sample and aggregation (all 2,084 combined_15 legs, ticker-week = mean of the cell's legs, L = 6) = **+0.065 bps**, CI [−0.113, +0.242], to 1e-12 on the point estimate |
| M2B S3 long shape | V_E on the 955 paired equity weeks, equal-stock = **−7.25 bps**, CI [−14.57, −0.96] |
| M2B H1 | V_E with 0.94 = **−0.15 bps**, CI [−14.21, +11.62] |
| M1D anchor | M2B `D_bps` (20d − 60d) = **+19.20 bps** reproduced from the joined rows |

## 8. Sealed prospective protocol (status: `pending_data`)

The cache ends at **2025-12-31** for option quotes, so no genuinely unseen dates are available locally. Fetching is **not authorized**, so validation stays pending and OE-21 moves on. The protocol is sealed now:

- **Window:** the first 52 schedule Wednesdays strictly after 2025-12-31, using the M2B holiday and early-close rule, with the identical contract selection, filters, arms and regression guards.
- **Primary confirmatory estimand:** INT on `combined_15` paired weeks, equal-stock, two-sided, α = 0.05, L = 6. **Secondary:** V_A (direction pre-registered as < 0, from the M2B S3 finding).
- **Decision rule:** λ = 0.97 may be proposed for promotion only if V_A < 0 with its 95% CI excluding 0 **and** INT's CI includes 0 or is < 0. Even then promotion needs a separate Lead/user decision.
- **Seal:** Lead records the SHA-256 of this §8 text in the ledger at acceptance. Any later edit voids the seal.

## 9. Deliverables and tests (OE-21 implementation)

- New `python/qtlab_research/oe21_matched_study.py`, an offline fixture `python/qtlab_research/oe21_fixture.py`, `python/tests/test_oe21_matched_study.py`, a research note `docs/oe21_note.md`, and outputs under `outputs/oe21/` (gitignored).
- **Tests:**
  - the join rejects duplicates, unmatched rows and input mismatches;
  - the interaction identity INT = V_A − V_E = X97 − X60 holds to 1e-12 per leg;
  - the future-data mutation test and its power check pass;
  - regression guards fail loudly when a value is perturbed;
  - output is deterministic (bitwise across two runs);
  - the fixture runs without the private cache.
- **Exit:** anchors in §7 reproduced, attrition table (2,269 → 2,269, every exclusion 0 and listed), one decision table (2×2 cell MAE plus X60/X97/V_E/V_A/INT with CIs, per cohort, SPY separate), and the §8 seal recorded.

## 10. Limitations

1. Exploratory: same-sample reuse (see the warning above).
2. Continuous-q American model. Discrete ex-dividend timing (calls) is not modelled.
3. Quote timestamps and sizes are unknown (`unknown`), not zero.
4. EWMA(0.97) was chosen post hoc. It is the M2B calibrated equity λ, but it comes from the same research programme.
