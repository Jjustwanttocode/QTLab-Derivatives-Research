# OE-40 Frozen Pre-Analysis Specification: Offline Portfolio Risk and Scenario Engine

- **Task:** `OE-31-40-SPEC` (feeds `OE-40`). **Workstream:** `options-pricing`
- **Base:** `shared/OE-00-local-integration` (`e0ce2e6`). This spec uses the existing pricing engine unchanged (M1 BSM, M2A CRR American N = 500) through the OE-11 `BatchPricerBridge` / `PersistentPricerBridge`.
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Status:** **Proposed frozen pre-analysis specification**, pending Lead acceptance of `PROP-OE40-SPEC`.
- **Freeze statement:** All tolerances, shock grids and invariants below were set before any portfolio code was written or run. Positions are synthetic only, and no market data is used.

---

## 1. Scope

The engine aggregates value, delta, gamma and vega (per +0.01 vol) for a book of option and stock positions. It reprices the book exactly under spot shocks, parallel volatility shocks and joint shocks, and compares that full repricing with a Greek (Taylor) approximation. It also enforces structural invariants. Smile-driven marks are added only after OE-31 (§7).

## 2. Position and market schema (JSON; strict validation, unknown keys rejected)

```json
{"valuation_label":"SYN-2026-12-27","currency":"USD",
 "markets":{"SYN_A":{"spot":100.0,"rate":0.05,"dividend":0.0},
            "SYN_B":{"spot":250.0,"rate":0.05,"dividend":0.02}},
 "positions":[
  {"id":"p1","underlying":"SYN_A","instrument":"option","type":"put","exercise":"american",
   "strike":100.0,"expiry":0.25,"vol":0.20,"steps":500,"quantity":-10,"multiplier":100},
  {"id":"h1","underlying":"SYN_A","instrument":"stock","quantity":-450}]}
```

- `quantity` is a signed number of contracts (or shares for stock). It is positive for long and negative for short, MUST be finite, and may be fractional only for stock.
- `multiplier` is a positive integer with default 100 (contracts). Stock uses a multiplier of 1, which is implied.
- `expiry` is a year fraction T (ACT/365 convention as in M1/M2A). It MUST be ≥ 0. `vol` is an annual decimal and MUST be ≥ 0.
- `rate` and `dividend` are continuously compounded per underlying. `steps` is a true integer in [2, 20000] and is accepted only for American options.
- One `markets` entry is required per underlying. A position whose underlying is missing gives `INVALID_BOOK`.

## 3. Units and aggregation (incompatible underlyings never mixed)

Per option position *i*, with engine outputs price $V$, $\Delta$, $\Gamma$ and vega $\nu$ (per 0.01), and $n_i = q_i \cdot M_i$:

| Exposure | Unit | Formula |
| :- | :- | :- |
| `value_usd` | USD | $n_i V$ |
| `delta_shares` | shares of the underlying | $n_i \Delta$ (stock: $q_i$) |
| `delta_usd` | USD per +100% relative move (dollar delta) | $n_i \Delta S$ |
| `gamma_shares_per_usd` | shares per $1 move of the underlying | $n_i \Gamma$ (stock: 0) |
| `gamma_pnl_1pct_usd` | USD of second-order P&L for a 1% move | $\tfrac12 n_i \Gamma (0.01S)^2$ |
| `vega_usd_per_volpt` | USD per +0.01 vol | $n_i \nu$ (stock: 0) |

**Aggregation rules:**
- `delta_shares`, `gamma_shares_per_usd` and per-underlying scenario P&L are summed **only within one underlying**.
- Cross-underlying totals are reported only for `value_usd`, scenario P&L (USD), `delta_usd`, `gamma_pnl_1pct_usd` and `vega_usd_per_volpt`. They are tagged `cross_underlying_usd_total = true`, and the vega total carries the note "parallel vol shock across underlyings; not a hedge ratio".
- Summing share-denominated quantities across tickers is an error that tests MUST catch.

**Missingness:**
- A Greek the engine returns as null (M1/M2A null semantics: T = 0 kink, σ = 0 American vega, Case B kinks) stays null. It is never set to 0.
- A total containing any null component is `null` with `incomplete_components = <n>`.
- Pricing failures (`NUMERICAL_FAILURE`, e.g. lattice instability at very low σ) mark the affected scenario cell `pricing_failure` and make the totals for that cell `null`. They are never dropped silently.

## 4. Shock matrix (instantaneous; T, r, q unchanged; no theta)

- **Spot shocks** are multiplicative, $S' = S(1+s)$, with $s \in \{-10\%, -5\%, -1\%, 0, +1\%, +5\%, +10\%\}$.
- **Volatility shocks** are additive and parallel, $\sigma' = \sigma + \Delta\sigma/100$, with $\Delta\sigma \in \{-5, -1, 0, +1, +5\}$ vol pts.
- The **full joint grid** of 7 × 5 = **35 scenarios** includes the base (0, 0). Each scenario is applied (i) to all underlyings simultaneously and (ii) to each underlying in isolation, with the others held at base, for decomposition.
- **Invalid and edge flags (per position × scenario):**
  - `invalid_vol_shock` if σ′ < 0. The scenario is not priced, and the totals are `null` with the reason recorded.
  - `zero_vol_boundary` if σ′ = 0. The scenario is priced with exact boundary semantics; the Greeks may be null.
  - `invalid_spot` if S′ ≤ 0. This cannot happen on this grid, but it is validated.
  - `expired_position` if T = 0. The value is intrinsic, and delta/gamma are null at the S = K kink.
  - `undefined_greek` whenever an engine Greek is null.
  - `pricing_failure` on an engine error.

## 5. Exact repricing vs Taylor approximation

- Exact scenario P&L is $\Delta V^{\rm exact}_i = n_i[V(S', \sigma') - V(S, \sigma)]$, with stock P&L $q_i(S'-S)$. Every reprice is a full engine call with identical steps.
- The second-order Taylor approximation uses base Greeks, with $dS = S' - S$ and $d\sigma = \sigma' - \sigma$:
  $$\Delta V^{\rm Taylor}_i = n_i\Big[\Delta\,dS + \tfrac12\Gamma\,dS^2 + \nu\,(100\,d\sigma)\Big].$$
  The first-order variant drops the Γ term and is also reported.
- **Residual:** $\varepsilon = \Delta V^{\rm exact} - \Delta V^{\rm Taylor}$ per position, per underlying and in total, in USD and relative $|\varepsilon| / \max(|\Delta V^{\rm exact}|,\ 10^{-8}\sum_i |n_i| S)$.
- Large-shock residuals (|s| = 10% and |Δσ| = 5) are **reported, not gated**. They are expected because there are no vanna/volga terms. Positions with any null base Greek are excluded from Taylor and listed.

## 6. Mandatory invariants and frozen tolerances

Let $A = \sum_i |\text{term}_i|$ be the absolute magnitude of the summed terms.

| ID | Invariant | Tolerance |
| :- | :- | :- |
| INV-1 | **Offsetting trades net to zero.** For book ⊕ (−book), every exposure and every scenario P&L total is 0. | $|x| \le 10^{-12} A$ (summation-order rounding only). Each position pair (q, −q) MUST be exactly 0. |
| INV-2 | **Doubling doubles.** Every quantity ×2 gives every exposure and scenario P&L ×2. | Exact (bitwise; multiplication by 2 is exact in IEEE 754). |
| INV-3 | **Zero shock gives zero P&L.** Scenario (0, 0): exact P&L = 0. | Exactly 0.0 (deterministic engine, identical inputs). |
| INV-4 | **FD Greek agreement in the smooth region** (§6.1). | European (BSM): central FD with $h_S = 10^{-4}S$ and $h_\sigma = 10^{-4}$. $|\Delta - \Delta^{FD}| \le 10^{-6}$; $|\Gamma - \Gamma^{FD}|\,S \le 10^{-4}$; $|\nu - \nu^{FD}| \le 10^{-6} S$. American (CRR N = 500, lattice noise): $h_S = 10^{-2}S$. $|\Delta - \Delta^{FD}| \le 2\times10^{-3}$; $|\Gamma - \Gamma^{FD}|\,S \le \max(2\times10^{-2}|\Gamma S|,\ 2\times10^{-3})$; vega equals the engine's own FD ($h = \min(0.01, \sigma/2)$), so $|\nu - \nu^{FD}| \le 10^{-12} S$. |
| INV-5 | **Exact repricing reconciles to the sum of legs.** The book scenario value equals the sum of independently priced legs (separate engine calls, each leg alone). | $\le 10^{-12} A$. |

### 6.1 Smooth-region definition (for INV-4 only)
|ln(S/K)| ≤ 0.3, T ≥ 7/365, 0.10 ≤ σ ≤ 1.0, and for American options $V - \text{intrinsic} \ge 10^{-3}S$ (outside the exercise region; see OE-10 §2). Points outside the region are reported with FD differences but are non-gating.

## 7. Optional smile-mark hook (after OE-31 only)

- Each position gets `vol_source ∈ {"flat", "smile:<slice_id>"}`, with `"flat"` as the default.
- A smile source evaluates σ(K) from the accepted OE-31 slice fit, with QTV or FLAT fallback as recorded there.
- Under spot shocks the hook uses **sticky-strike** (σ(K) unchanged) by default; `sticky_moneyness` is an explicit alternative flag. Vol shocks add in parallel to σ(K).
- Positions marked from a `thin` slice or outside the training k-range carry `smile_extrapolated = true`.
- The hook is disabled, and the call rejected, until OE-31 is accepted.

## 8. CLI, sample book and outputs

- **Module:** `python/qtlab_research/oe40_risk.py`. Invocation: `python -m qtlab_research.oe40_risk --book <json> --out <dir> [--pricer-bin <exe>]`. It is offline, deterministic, and needs no credentials.
- **Synthetic sample book** at `python/tests/fixtures/oe40_sample_book.json`:
  - **SYN_A** (S = 100, r = 0.05, q = 0): a long European ATM call, a short American put at K = 95, a short ATM straddle (European call plus European put), and a stock delta hedge;
  - **SYN_B** (S = 250, r = 0.05, q = 0.02): a long American call at K = 260 and a short European put at K = 230;
  - one expired position (T = 0) and one σ = 0 position, to exercise the null and flag paths.
- **Outputs:**
  - `oe40_positions.csv`: per position, inputs, base Greeks, exposures and flags;
  - `oe40_risk_table.md` and `.csv`: per underlying and cross-USD, with units and missingness counts;
  - `oe40_scenarios.csv`: 35 scenarios × {joint, per-underlying} × {exact, taylor1, taylor2, residual};
  - `oe40_invariants.json`: INV-1..5 pass/fail with the measured maxima.

## 9. Tests (`python/tests/test_oe40_risk.py`)

- INV-1..INV-5 on the sample book and on 3 seeded random books (≤ 12 positions, both underlyings).
- **Schema rejections:** unknown key, non-integer steps, multiplier ≤ 0, missing market, negative expiry or vol, steps on a European option.
- A cross-underlying share-delta summation attempt is rejected or flagged.
- The flags `invalid_vol_shock` (σ = 0.03 with Δσ = −5), `zero_vol_boundary`, `expired_position`, `undefined_greek` and `pricing_failure` (forced through an unstable lattice) are each triggered and the totals become `null`.
- On the sample book the Taylor residual at the ±1% / ±1 vol-pt corners is smaller than at the ±10% / ±5 vol-pt corners (reported, monotonicity asserted).
- **Determinism:** bitwise-identical outputs over two runs, and identical results between `BatchPricerBridge` and `PersistentPricerBridge`.

## 10. Ownership, exit, limitations

- **Own:** `python/qtlab_research/oe40_risk.py`, `python/tests/test_oe40_risk.py`, `python/tests/fixtures/oe40_sample_book.json` and `docs/oe40_note.md`.
- **Do not modify:** the engine or bridges. Use them through public APIs only.
- **Exit:**
  - offsetting trades net to zero;
  - doubling doubles;
  - zero shocks give zero P&L;
  - FD agreement within the §6 smooth-region tolerances;
  - exact repricing reconciles to the sum of legs;
  - the large-shock Taylor residual is shown;
  - one reproducible CLI example and a compact risk table with units and missingness.
- **Limitations:**
  - no theta, rate or dividend shocks;
  - parallel vol shocks only, so no skew dynamics before OE-31;
  - American Greeks inherit the CRR lattice noise and the OE-10 exercise-region caveats;
  - continuous dividend yield.

---

## 11. OE-70 Reliability Addendum Reference

Durable immutable smile-slice binding (`BoundSmileSlice`, `oe40.book.v2` canonical serialization + SHA-256 digests, `SmileBindingMismatchError`), strict underlying/date/maturity/market/forward/parameter binding checks, no-clamping raw `w(k)` evaluation (`unusable_model_input`), per-position scenario curve diagnostics (`scenario_positions`, optional `--write-scenario-positions`), base/shocked extrapolation & thin-slice propagation across `risk_table`/`scenarios`/Markdown warnings, and `INV-6` model-binding verification are specified in [docs/oe70_spec.md](oe70_spec.md) and extend §2, §4, §6, §7, and §8 above without altering frozen `INV-1..5` tolerances or default flat-book semantics.

---

## 12. OE-80 Multi-Expiry Surface Addendum Reference

Immutable multi-expiry European option surface binding (`BoundSurface`, `vol_source="surface:<surface_id>"`, `--surfaces`, `oe40.book.v3` canonical serialization + SHA-256 digests, `SurfaceBindingMismatchError`), explicit `price_only` / `unusable_vol_shock_unidentified_iv` / `outside_surface_support` / `invalid_stressed_surface` stress semantics with zero silent repair, shared-variable signed book LP uncertainty bounds, and `INV-7..9` surface invariants are specified in [docs/oe80_spec.md](oe80_spec.md) and extend §2, §4, §6, §7, and §8 above without altering frozen `INV-1..6` tolerances or default flat/`oe40.book.v2` semantics.
