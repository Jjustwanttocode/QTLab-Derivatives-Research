# OE-10 IV Quality Note: Confirmatory Stress Results, Historical Audit and the M2A §2.6 Erratum

- **Task:** `OE-10-NOTE` (parent `OE-10`). **Workstream:** `options-pricing`
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Revision measured:** `shared/OE-00-local-integration` @ `7fb62ed`. This includes OE-10 (`3f8b467`, cherry-picked from `2544408`), OE-10-WIRE (`cbea38a`) and OE-11-CORR-R1 (`ea65f1e`).[^oe10-note-polish]
- **RC1 provenance note (2026-12-28):** Release candidate branch `shared/RC1-001-m2a-oe11-oe10` replays `OE-11` (`e70e68f`, `ea65f1e`) and `OE-10` (`3f8b467`, `cbea38a`) directly onto `M2A` (`c08d53c`), omitting `M2B` and `OE-20..OE-60` (subsequent releases; see [docs/release_replay_plan.md](release_replay_plan.md)). All original `2026-12-27` confirmatory results, untuned `T5` (`27.79%`) and `T8` disclosures, `MSTR (no_data, 0 legs)` historical audit note, and `docs/m2a_spec.md` §2.6 erratum below are preserved verbatim. Independent exact-head review of this release candidate is tracked under `REV-RC1-*` (prior rehearsal-head reviews do not substitute for exact-head review of RC1).
- **Binary:** a local Release build (MSVC + CMake + Ninja, 0 warnings) in the ignored `build/oe10-bin`, since removed. `bsm_pricer_cli.exe` SHA-256 is `3986B412D96A5263F07652DCF909C77E23CD58BE947CCA2FFD490A506AA82232`.
- **Frozen specification:** [docs/oe10_spec.md](oe10_spec.md) (`oe10.v1`, accepted as `PROP-OE10-SPEC`). **No threshold was changed** after any outcome was seen.

---

## 1. Commands run

| Step | Command | Result |
| :- | :- | :- |
| Build | `VsDevCmd.bat -arch=x64` → `cmake -S . -B build/oe10-bin -G Ninja -DCMAKE_BUILD_TYPE=Release` → `cmake --build build/oe10-bin --parallel 4` | OK, 0 warnings |
| Confirmatory tests | `build/oe10-bin/test_oe10_diagnostics.exe` | **90 checks, 0 failures**; stress run 236.3 s; the `[T5-OVERALL-GATE-MISSED]` disclosure is printed (§2.2) |
| Legacy grid | `build/oe10-bin/test_iv.exe` | **6,894 checks, 0 failures** (the 6,879 legacy checks plus 15 §2.6 pins) |
| Historical audit | `scratch/oe10_leg_audit.py`: 2,269 legs × {American N=500, European} with `"diagnostics": true` through one `--batch-stdin` process | 4,538 replies, all `ok` (§3) |

---

## 2. Confirmatory results (frozen `oe10.v1`; stress grid of `docs/oe10_spec.md` §5.3)

### 2.1 Named case and controls (T1–T3, T9, T10)

**T1 (named case).** Put S=100, K=108, T=1, r=0.05, q=0, σ=0.10, N=500, quoted at P=8.000676238435329.
- Legacy result: `OK`, iv=0.011281143445097307.
- Class **`unidentified`**, flags `EXERCISE_REGION, MULTIPLE_ROOTS, GRID_UNSTABLE, SIGNAL_BELOW_NOISE, GRID_SENSITIVE, QUOTE_SENSITIVE`.
- D1: A_N = I and A_{N+1} = I, both true.
- D3 (cv shift) = 6.7624e-4.
- D4: iv at N=1000 is 0.0808082, a gap of 0.0695271.
- D7: 3 sign changes, spread 0.0905.
- D8: iv_minus = `SUB_INTRINSIC`, iv_plus = 0.1043662.
- D9: FD vega 0.0020358.

**T2 (controls).** All six are **`reliable`** with no flags: V1 put, the 30-day put with q=0.03, the zero-dividend call, and the K = 104, 106 and 107 puts at σ = 0.10.

**T3 (adjacent strikes).** K = 109, 110 and 112 at σ = 0.10 are all **`unidentified`**.

**T9 (mechanism).** The ambiguous band $\max_{\sigma\le0.09}(\text{BSM}-\bar E)$ is 3.198e-3 (N=500), 1.586e-3 (1000), 7.969e-4 (2000) and 3.983e-4 (4000). It decreases strictly, about as 1/N. The §2.3 derivation is **confirmed**.

**T10 (determinism).** The JSON is bitwise identical across 3 runs (sequential, threaded, sequential).

**Not-applicable contract.** Rejected prices (`SUB_INTRINSIC`, `NONPOSITIVE_PRICE`, `BELOW_LOWER_BOUND`, `EXPIRED`) give class `not_applicable`, `flags: []` and all D-fields null.

### 2.2 Stress grid, American (primary; 2,940 points, N=500; label: recoverable iff |σ̂ − σ_true| ≤ 1e-3)

There were 2,940 points with 0 excluded. 890 had a legacy reason other than `OK` (`AT_LOWER_BOUND` 765, `NONPOSITIVE_PRICE` 119, `BELOW_SIGMA_FLOOR` 6), leaving **1,961 recoverable**.

| Test | Pre-registered limit | Observed | Verdict |
| :- | :- | :- | :- |
| **T4** false-accept rate of `reliable` | ≤ 0.5%, and max accepted error ≤ 1e-2 | **0 / 1,416 (0%)**; max accepted error **7.24e-11** | **PASS** |
| **T5** false alarms (not reliable ∧ recoverable) | ≤ 10% overall; ≤ 1% near-ATM | **545 / 1,961 = 27.79%** overall; **0 / 445** near-ATM | **FAIL (overall)** / PASS (near-ATM) |
| **T6** reliable share of recoverable | ≥ 50% | **72.21%** | **PASS** |
| **T7 / H-OE10** multi-signal vs naive vega gate B0 | multi-signal false accepts strictly below B0's | **0** vs B0 **23** (B0 max accepted error **0.2160**; B0 accepted 1,565; B0 false alarms 419; near-ATM 0/445) | **SUPPORTED** |

**Class by label (recoverable / not):** `reliable` 1,416 / 0, `weak` 434 / 0, `unidentified` 111 / 89, `not_applicable` 0 / 890.

**Flag counts over all valid points:**

| Flag | Count |
| :- | -: |
| QUOTE_SENSITIVE | 634 |
| LOW_VEGA | 485 |
| SLOPE_INCONSISTENT | 247 |
| SIGNAL_BELOW_NOISE | 197 |
| EXERCISE_REGION | 185 |
| GRID_SENSITIVE | 172 |
| GRID_UNSTABLE | 93 |
| MULTIPLE_ROOTS | 49 |

**Flags among the 545 false alarms:**

| Flag | Count |
| :- | -: |
| QUOTE_SENSITIVE | 545 |
| LOW_VEGA | 419 |
| SLOPE_INCONSISTENT | 185 |
| SIGNAL_BELOW_NOISE | 111 |
| EXERCISE_REGION | 110 |
| GRID_SENSITIVE | 101 |
| GRID_UNSTABLE | 38 |
| MULTIPLE_ROOTS | 5 |

**Cross-grid (descriptive).** The fixed quote was inverted again at N=1000 and N=2000. The IV moved by more than 1e-2 for 93 and 124 of 2,050 points respectively (maximum |Δiv| 0.186). **None** of those points is classed `reliable`.

> [!IMPORTANT]
> **Why T5 overall is missed, honestly stated (no tuning).** The pre-registered 10% false-alarm limit is exceeded (27.79%). The rule was **not** re-tuned, and the miss is recorded as a confirmatory finding. It breaks down as follows:
> - **434 of the 545 (79.6%) are `weak`, not abstentions.** Every one is flagged `QUOTE_SENSITIVE`: a ±$0.005 half-tick moves the IV by more than 2 vol pts, or one side of the interval is not `OK`. Most are also `LOW_VEGA`. Each carries its `iv_interval`, so consumers receive an IV with an honest band rather than nothing.
> - **Only 111 (5.66% of recoverable) are `unidentified` abstentions.** These are mostly exercise-region or signal-below-noise points where the round trip happened to land on σ_true.
> - **Near-ATM false alarms are 0/445.**
> - **Post-hoc and exploratory only (not a gate):** accepting `weak` as well would give 1,850 accepted, 0 false accepts, max error 3.19e-4, and 111/1,961 = 5.66% false alarms. Any change to the operating point (for example, treating `weak` plus its interval as usable) needs a **new pre-registered evaluation on a fresh grid**. It cannot be adopted from this run.

### 2.3 T8: quote-noise label (secondary, not gating; P′ = P ± 0.005; recoverable iff |σ̂ − σ_true| ≤ 1e-2)

| Style | Valid / recoverable | `reliable` accepted | False accepts (rate; max error) | False alarms (overall; near-ATM) | B0: false accepts (max error) |
| :- | :- | -: | :- | :- | :- |
| American | 5,202 / 2,871 (678 skipped because P′ ≤ 0) | 2,882 | **36 (1.25%; 0.1212)** | 25/2,871 = 0.87%; 1/891 | **994 (0.7839)** |
| European | 5,198 / 3,036 (682 skipped) | 3,042 | **28 (0.92%; 0.0160)** | 22/3,036 = 0.72%; 0/896 | 880 (0.5439) |

**Worst American T8 case:** put K=115, T=0.5, r=0.08, q=0, σ_true=0.08, P′=15.00581406. Legacy `OK`, σ̂=0.201156 (|err| = 0.1212), classed **`reliable`** with no flags; B0 also accepts it.

The other top American false accepts follow the same pattern: deep-ITM puts (K=108/140) and K=90 calls at low σ_true, with P′ ≈ intrinsic + ~0.005–0.011. A noisy quote landing just above intrinsic, on a near-flat price curve, inverts to a well-identified but **wrong** σ. The noiseless diagnostics at that σ̂ look clean, so the rule cannot detect the noise. This limitation is recorded, and B0 does far worse on the same points (994 false accepts).

### 2.4 European secondary (stress grid, noiseless label)

There were 2,940 points. 882 had a legacy reason other than `OK` (`AT_LOWER_BOUND` 763, `NONPOSITIVE_PRICE` 119), leaving 2,056 recoverable.

- **Multi-signal:** 1,498 reliable, **0 false accepts** (max accepted error 7.1e-11), false alarms 558/2,056 = 27.14% (near-ATM 0/448). All false alarms carry `QUOTE_SENSITIVE`; 422 carry `LOW_VEGA` and 146 `SLOPE_INCONSISTENT`.
- **B0:** 1,634 accepted, 0 false accepts, 422 false alarms.

For European options BSM is strictly monotone, so B0 and the multi-signal rule both avoid false accepts. The extra false alarms of the multi-signal rule are sub-penny quote-sensitivity flags on far-OTM or near-zero-premium points.

---

## 3. Historical M2A audit (exploratory; 2,269 cached legs)

**Input:** `..\repo\outputs\m2a\m2a_leg_results.csv`, read-only (SHA-256 `0ac353be42aea98de06ee386ce82cfeee979885e4bd869de8f05a18f0e0b8525`). Each leg was sent as `mode:"iv"` with `market_price = mid`, `diagnostics:true` and the frozen M2A inputs (spot, strike, T_years, rate_r, div_yield_q), once as American N=500 and once as European. Payload SHA-256: `b39980b340226f7249ee11e9d216790c38f08fe7a87e30eda5c5b927a97b87cc`.

**Default-path parity (the opt-in diagnostics must not change legacy values):**

| Field | Bitwise or exact agreement with the M2A CSV |
| :- | -: |
| `iv_amer` | **2,269 / 2,269** |
| `iv_amer_reason` | **2,269 / 2,269** |
| `iv_euro` | **2,269 / 2,269** |
| `iv_euro_reason` | **2,269 / 2,269** |

**Classification by cohort and type:**

| Cohort | Type | Legs | American: reliable / weak / unidentified | European: reliable / weak / unidentified | Flags triggered |
| :- | :- | -: | :- | :- | -: |
| `original_9` | call | 697 | 697 / 0 / 0 | 697 / 0 / 0 | 0 |
| `original_9` | put | 677 | 677 / 0 / 0 | 677 / 0 / 0 | 0 |
| `additional_6` *(incl. `MSTR`: `no_data`, `0` legs)* | call | 357 | 357 / 0 / 0 | 357 / 0 / 0 | 0 |
| `additional_6` | put | 353 | 353 / 0 / 0 | 353 / 0 / 0 | 0 |
| **`combined_15`** | both | **2,084** | **2,084 / 0 / 0** | **2,084 / 0 / 0** | **0** |
| `SPY` (reference) | call / put | 92 / 93 | 185 / 0 / 0 | 185 / 0 / 0 | 0 |
| **All** | | **2,269** | **2,269 / 0 / 0** | **2,269 / 0 / 0** | **0** |

**Margins on the American side** (descriptive):

| Quantity | Median | Maximum or minimum |
| :- | -: | :- |
| 2N refinement gap | 4.1e-7 | max 2.40e-5 (MARA 2024-08-14 put); the W1 threshold is 1e-3 |
| ±0.005 interval width | 0.00052 | max 0.00981 (MARA 2025-12-31 call, mid $0.86); the W4 threshold is 0.02 |
| FD vega at σ̂ | 0.192 | min 0.0102; the legacy gate is 0.001 |

**Reading.** The historical study legs are 21–45 DTE ATM quotes that passed the quote filter, so they lie well inside the identifiable region. **No historical leg is affected** by the OE-10 rule, and no M2A estimate would change. This is consistent with the M2A report (§3.2): 2,269/2,269 `OK`, with 3–7 Brent iterations. The named failure mode is confined to deep-ITM, low-vol and exercise-region quotes, which the ATM study design never selected. The audit is **exploratory** and makes no confirmatory claim.

---

## 4. Dated erratum: `docs/m2a_spec.md` §2.6 (2026-12-27)

**Observed** in a fresh run on this binary (`test_iv.exe`: 6,894 checks, 0 failures; the counts are pinned in `cpp/tests/test_iv.cpp` by OE-10):
- **European:** 640 points; 552 identifiable and 88 not. Of the 88: **44 `OK`, 44 `AT_LOWER_BOUND`**, 0 `BELOW_SIGMA_FLOOR`, 0 other. Worst |σ err| = 4.83e-11, worst residual = 8.57e-10.
- **American:** 640 points; 541 identifiable and 99 not. Of the 99: **57 `OK`, 42 `AT_LOWER_BOUND`**, 0 `BELOW_SIGMA_FLOOR`, 0 other. Worst |σ err| = 2.19e-10, worst residual = 7.88e-10.
- **Ordering** (iv_euro ≥ iv_amer − 1e-6): **0 violations in 540 identifiable pairs**. Of the 58 non-identifiable pairs, **6 differ on a flat price plateau**.

> **Erratum.** On the non-identifiable domain, a round-trip point MAY return `AT_LOWER_BOUND`, because §2.3 evaluates rule 6 before rule 9. The accepted set is therefore {`OK` with residual ≤ 1e-10·S, `BELOW_SIGMA_FLOOR`, `AT_LOWER_BOUND`}. The ordering invariant is **asserted** only on identifiable pairs where both styles are `OK`. On non-identifiable pairs it is **reported, not asserted**, because both IVs are roots of flat price functions. The frozen M2A history and its outputs are unchanged. This note and the `test_iv.cpp` pins are the record.

---

## 5. Conclusions

1. **The named example is flagged.** Its returned IV of 1.13% is classed `unidentified`, for six independent reasons. The mechanism is confirmed: the control-variate noise in the exercise region is the European lattice error, and the ambiguous band shrinks as 1/N.
2. **No false accepts on the confirmatory grid.** The frozen rule accepted 0 wrong IVs on the noiseless stress grid, against 23 for the naive vega gate, whose worst accepted error was 21.6 vol pts. Near-ATM controls remain fully usable (0 false alarms).
3. **The overall false-alarm limit is missed.** The rate is 27.79% against a 10% limit, driven by sub-penny quote sensitivity on low-vega points. It is reported as a confirmatory miss, without tuning. 80% of those points still return an IV, classed `weak` and carrying an interval.
4. **Noisy quotes near intrinsic remain a known blind spot.** The worst case is the K=115 put, with an error of 12.1 vol pts despite `reliable`. Consumers should combine `oe10.v1` with quote-level checks; OE-30 stage 10 uses bid, mid and ask IVs and their band width.
5. **The historical M2A study is unaffected.** All 2,269 legs are `reliable` in both styles, and default-path values agree bitwise.

## 6. Limitations

- The ground truth is synthetic round-trip recovery under the M2A model.
- The stress grid covers N=500 only.
- The diagnostics cost about 150–300 extra evaluations per quote (OE-11 measures throughput).
- The T5 miss and the T8 blind spot are open items. Changing the operating point needs a fresh pre-registered evaluation.

[^oe10-note-polish]: *Dated polish (`OE-60-BLD`, 2026-12-27):* `OE10-2` `W4` checks `std::fabs(iv_plus - iv_minus) > 2e-2` in `cpp/src/iv_diagnostics.cpp` (integrated commits `3f8b467` / `cbea38a`); in the §3 historical M2A cohort table, `additional_6` explicitly includes `MSTR (no_data, 0 legs)`.
