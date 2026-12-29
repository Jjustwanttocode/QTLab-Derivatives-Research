# QTLab Derivatives Research — Roadmap

This roadmap organizes the repository's two connected workstreams — `options-pricing` (C++17 numerical & analytical engines) and `trading-research` (Python empirical market-data research) — across four core quantitative capability pillars.

**Active Workstream (`OE-80` Multi-Expiry Surface Engine + `OE-90` Synthetic Dynamic Hedging Study on merged `RC1`–`RC6` + `OE-70` `main` @ `83969e3`):** `RC1`–`RC6` (`PR #8`–`PR #13`) and **`OE-70`** (`83969e3`) are **merged on `main`**, delivering **`M1/M1B–M1D + M2A + OE-11 + OE-10 + M2B + OE-20 + OE-50 + OE-51 + OE-21 + OE-30 + OE-40 + OE-31 + OE-60 + OE-70`**. **`OE-80`** adds a pure-NumPy arbitrage-free multi-expiry European surface engine (`CNCS`, `SSVI`, `OE31_LINEARTOTALVAR`), `oe40.book.v3` surface-bound portfolio stress (`INV-7..9`), benchmark/falsification harness, and self-contained offline HTML explorer on local branch `options-pricing/OE-80-multi-expiry-surface-and-stress` (local only, not pushed / no PR; [docs/oe80_spec.md](docs/oe80_spec.md), [docs/oe40_note.md](docs/oe40_note.md) §8). **`OE-90`** adds a pre-registered synthetic dynamic hedging study under multi-expiry surfaces and transaction costs (`oe90_ledger`, `oe90_dynamics`, `oe90_policies`, `oe90_validator`, `oe90_experiment`, `oe90_explorer`) as a local research study on `options-pricing/OE-90-dynamic-hedging` (local only, not pushed / no PR; [docs/oe90_spec.md](docs/oe90_spec.md), [docs/oe90_math_report.md](docs/oe90_math_report.md)). **`M2C` (SPY post-shock reversal) remains queued/backlog and not started.** See [docs/release_replay_plan.md](docs/release_replay_plan.md).

---

## Capability Pillars

### 1. Pricing Models (`options-pricing`)
- **[M1 — MERGED ON `main`] European Analytical Pricing**
  - C++17 Black-Scholes-Merton (BSM) library and `bsm_pricer_cli` supporting European calls and puts with continuous dividend yield $q$, strict domain validation, exact boundary handling ($T = 0$, $\sigma = 0$), and JSON stdout interface.
- **[M2A + OE-11 — MERGED ON `main` (PR #8)] American Binomial Trees & Persistent Batch Engine**
  - Cox-Ross-Rubinstein (CRR) lattice with odd/even `(N, N+1)` smoothing, BSM control variate, ultra-low-vol stability guard, exact `T = 0` / `sigma = 0` boundaries, convergence analysis (`N in {100, 200, 500, 1000}`), and American vs. European boundary checks ([docs/m2a_spec.md](docs/m2a_spec.md) §1), plus `OE-11` non-blocking open-pipe `--batch-stdin`, `PersistentPricerBridge`, style-mismatch rejection, and zero-tolerance lower-bound validation ([docs/oe11_batch_benchmark.md](docs/oe11_batch_benchmark.md)).
- **[OE-20 + OE-50 + OE-51 — MERGED ON `main` (PR #10)] Independent FD Reference, Discrete Cash Dividends, & Deterministic Monte Carlo**
  - Independent Rannacher Crank–Nicolson + PSOR American FD reference solver with pinned QuantLib `d3c77695` verification and 1,800-point CRR benchmark (`OE-20`, [docs/oe20_benchmark_report.md](docs/oe20_benchmark_report.md)), event-aligned discrete cash-dividend FD solver with upwind M-matrix guarantee (`OE-50`, [docs/oe50_note.md](docs/oe50_note.md)), and deterministic European/Asian Monte Carlo engine with `AS 241` + `OE51-E1` stream seeding and explicit NO American MC claim (`OE-51`, [docs/oe51_note.md](docs/oe51_note.md)).

### 2. Risk (`options-pricing` & `shared`)
- **[M1 — MERGED ON `main`] Single-Option Greeks & Volatility Scenarios**
  - Analytical Delta, Gamma, and Vega (scaled per $+0.01$ volatility point) for single European options, plus integrated volatility-scenario repricing comparing exact $\Delta C$ against first-order Vega approximation and second-order Vomma convexity.
- **[OE-40 + OE-31 + OE-70 — MERGED ON `main`; OE-80 — LOCAL BRANCH] Portfolio Exposure, Durable Smile/Surface Binding & Stress Diagnostics**
  - Multi-position aggregation across strikes, expiries, and underlyings with strict underlying-separated share exposures, 35-scenario spot×vol stress grid, Taylor P&L attribution residuals, `INV-1..6` invariants, immutable `BoundSmileSlice` (`oe40.book.v2`) and `BoundSurface` (`oe40.book.v3`, `INV-7..9`, shared-variable LP book bounds) binding, and explicit base/shocked extrapolation, `price_only`, `outside_surface_support`, & `invalid_stressed_surface` diagnostics ([docs/oe40_spec.md](docs/oe40_spec.md), [docs/oe70_spec.md](docs/oe70_spec.md), [docs/oe80_spec.md](docs/oe80_spec.md), [docs/oe40_note.md](docs/oe40_note.md)).
- **[OE-90 — LOCAL RESEARCH STUDY (`options-pricing/OE-90-dynamic-hedging`)] Dynamic Hedging & Transaction-Cost Attribution**
  - Pre-registered synthetic European dynamic hedging study (`R1`–`R5`, single options + 3-leg multi-tenor book, exact 8-stage causal ledger `L1`–`L6`, analytic SSVI MV/SM total delta, rolling real `OE-80` `SSVI`/`CNCS` calibration cache, Whalley–Wilmott & fixed no-trade bands, Holm–Bonferroni paired bootstrap, independent validator, deterministic replay, and zero-URL offline HTML5 explorer; [docs/oe90_spec.md](docs/oe90_spec.md), [docs/oe90_math_report.md](docs/oe90_math_report.md)).

### 3. Volatility (`trading-research` & `options-pricing`)
- **[M1 — MERGED ON `main`] Historical Volatility Estimates**
  - Chronological evaluation of 20-day vs. 60-day trailing close-to-close log-return volatility (`ddof=1`, annualised by $\sqrt{252}$) against subsequent 20-day realised volatility on `SPY` (monthly forecast dates Jan 2022 – Dec 2025, scored by MAE in annualised volatility percentage points).
- **[M2B — MERGED ON `main` (PR #9)] Causal EWMA Volatility (`M2B`)**
  - Causal finite-sample normalized RiskMetrics EWMA (`lambda = 0.94` primary, `{0.90, 0.97}` sensitivity grid, demeaned `0.94`, strictly pre-2024 `lambda_pre`) benchmarked against rolling `20d`/`60d` baselines across Track 1 realised volatility and Track 2 EOD option quotes ([docs/m2b_spec.md](docs/m2b_spec.md), [docs/m2b_study_report.md](docs/m2b_study_report.md), [PDF](docs/reports/2026-12-22_m2b_ewma_volatility_study_report.pdf)).
- **[M2A + OE-10 — MERGED ON `main` (PR #8)] Single-Strike Implied Volatility & Identifiability Diagnostics**
  - Bracketed Brent root-finding inversion from European BSM and American CRR option prices with exact no-arbitrage bounds and deterministic 12-code rejection semantics ([docs/m2a_spec.md](docs/m2a_spec.md) §2), plus opt-in `oe10.v1` IV identifiability diagnostics (`implied_vol_diagnostics`, `--iv-diagnostics`, `"diagnostics": true`, [docs/oe10_spec.md](docs/oe10_spec.md), [docs/oe10_iv_quality_note.md](docs/oe10_iv_quality_note.md)).
- **[OE-21 + OE-30 — MERGED ON `main` (PR #11)] Exercise×Vol 2×2 Reanalysis & Option-Chain Eligibility**
  - Exploratory matched 2×2 `{Euro, Amer} × {RV60, EWMA(0.97)}` reanalysis with runtime-verified §8 prospective seal (`OE-21`, [docs/oe21_spec.md](docs/oe21_spec.md), [docs/oe21_note.md](docs/oe21_note.md)) and 11-stage option-chain eligibility census covering all 16 bad-row/flag states & held-out strike feasibility (`OE-30`, [docs/oe30_spec.md](docs/oe30_spec.md), [docs/oe30_note.md](docs/oe30_note.md)).
- **[OE-31 — MERGED ON `main` (PR #12)] Single-Expiry Smiles (`FLAT`, `QTV`, `SVI`) & No-Arbitrage Audit**
  - Pure-NumPy single-expiry smile fitting with held-out interior scoring, observed vs fitted `C^E(K)` arbitrage separation, and `RC5` solver hardening ([docs/oe31_spec.md](docs/oe31_spec.md), [docs/oe31_note.md](docs/oe31_note.md)).
- **[OE-60 — MERGED ON `main` (PR #13)] Integrated Offline Release Demo & Consolidated Release Report**
  - Single bitwise-deterministic offline end-to-end demo (`qtlab_research.oe60_release_demo`, `data_provenance = "synthetic_offline_only"`) and final consolidated release report ([docs/oe60_release_report.md](docs/oe60_release_report.md), [docs/oe00_release_map.md](docs/oe00_release_map.md)).
- **[OE-80 — LOCAL BRANCH (`options-pricing/OE-80-multi-expiry-surface-and-stress`)] Arbitrage-Free Multi-Expiry European Option Surface Engine & Offline Explorer**
  - Pure-NumPy LP/QP interior-point & Two-Phase Simplex solvers with Farkas infeasibility certificates (`oe80_lp_qp`), Convex Nonparametric Call Surface (`CNCS`) with Stage 1 feasibility/opt-in repair, Stage 2 smoothness QP, and shared-variable LP book bounds (`oe80_surface`), Gatheral–Jacquier modified power-law `SSVI` Theorem 4.1/4.2 challenger, read-only `OE31_LINEARTOTALVAR` baseline, independent cell/quote validator (`oe80_validator`), `F1..F6` DEV/VAL fixtures & benchmark (`oe80_fixtures`, `oe80_benchmark`), and zero-URL offline HTML5 explorer (`oe80_explorer`; [docs/oe80_spec.md](docs/oe80_spec.md)).

### 4. Trading Research (`trading-research`)
- **[M1 — ACTIVE / CURRENT] Dated Market-Data Pipeline & Chronological Evaluation Conventions**
  - Reproducible Alpaca REST v2 daily bar ingestion (`adjustment=all`, `feed=sip` with documented fallback to `feed=iex`, offline fixture fallback), provenance logging, strict no-lookahead windowing, and secret/data hygiene (`.env`, `data/raw/`, `outputs/` excluded from git).
- **[Backlog] Mean Reversion**
  - Short-horizon return reversal studies with explicit signal timing, execution assumptions, and robustness checks.
- **[Backlog] Momentum & Trend Following**
  - Time-series and cross-sectional momentum baselines under strict chronological splits.
- **[Backlog] Execution-Cost Sensitivity**
  - Spread, slippage, commission, and turnover-drag stress testing across candidate trading rules.

---

## Milestone & Release Candidate Summary

| Deliverable | Owner Workstream | Status | Specification / Docs |
| :--- | :--- | :--- | :--- |
| Roadmap & M1 Shared Interface Spec | `shared` | Completed on `main` (`7c39619`) | `ROADMAP.md`, [docs/m1_spec.md](docs/m1_spec.md) |
| C++17 BSM Library & `bsm_pricer_cli` | `options-pricing` | Completed on `main` (`7c39619`) | [docs/m1_spec.md](docs/m1_spec.md) §2 |
| SPY 20d vs. 60d Historical Vol Study | `trading-research` | Completed on `main` (`7c39619`) | [docs/m1_spec.md](docs/m1_spec.md) §3, [docs/m1_study_report.md](docs/m1_study_report.md) |
| Integrated Volatility Scenario Demo | `shared` | Completed on `main` (`7c39619`) | [docs/m1_spec.md](docs/m1_spec.md) §4 |
| **M1B** EOD SPY option quotes vs 20d/60d-vol European BSM benchmark (96 weekly dates, block-bootstrap inference; NYSE missing-session fix) | `shared` | Completed on `main` (`7c39619`) | [docs/m1b_study_report.md](docs/m1b_study_report.md); see README §4 |
| **M1C** Nine stocks + SPY M1B-regression reference: EOD option quotes vs 20d/60d-vol European BSM benchmark (split-safe inputs, joint calendar-week block bootstrap, equal-ticker weights) | `shared` | Completed on `main` (`7c39619`, PR #6) | [docs/m1c_study_report.md](docs/m1c_study_report.md); see README §5 |
| **M1D** Extreme-volatility extension (`combined_15` + SPY reference, fixed trailing-120d vol buckets, step contrast, leave-one-stock-out) | `shared` | Completed on `main` (`7c39619`, PR #7) | [docs/m1d_spec.md](docs/m1d_spec.md), [docs/m1d_study_report.md](docs/m1d_study_report.md); see README §6 |
| **M2A** American CRR binomial tree (`N = 500`, `(N, N+1)` smoothing + BSM control variate), European & American Brent IV solver (`--batch-stdin` NDJSON, legacy M1 CLI preserved byte-for-byte), and `$0`-budget cached M1B–M1D pricing-gap decomposition (EEP + IV − RV60 spread proxy, H1–H3 Holm-Bonferroni `m = 3`, mandatory M1A–M1D regressions) | `shared` | **Merged on `main` (`5db560f`, PR #8)** | [docs/m2a_spec.md](docs/m2a_spec.md), [docs/m2a_study_report.md](docs/m2a_study_report.md), [PDF](docs/reports/2026-12-22_m2a_american_tree_iv_vrp_report.pdf); see README §7 |
| **OE-11** Non-blocking open-pipe `--batch-stdin`, strict bridge validation (style mismatch, true-integer `steps`, zero-tolerance American lower bounds) & `PersistentPricerBridge` | `options-pricing` | **Merged on `main` (`5db560f`, PR #8)** | [docs/oe11_batch_benchmark.md](docs/oe11_batch_benchmark.md); see README §8 |
| **OE-10** Opt-in `oe10.v1` IV identifiability diagnostics (`implied_vol_diagnostics`, `--iv-diagnostics`, `"diagnostics": true`), M2A audit & §2.6 erratum pins | `options-pricing` | **Merged on `main` (`5db560f`, PR #8)** | [docs/oe10_spec.md](docs/oe10_spec.md), [docs/oe10_iv_quality_note.md](docs/oe10_iv_quality_note.md); see README §8 |
| **M2B** Causal EWMA historical volatility forecasting benchmark vs rolling 20d/60d (Track 1 `2022–2025` realised vol + Track 2 `96`-week `[21, 45]` DTE European BSM option benchmark, `S1–S4`, mandatory Track 1A/M1B/M1C/M1D regression guards) | `trading-research` | **Merged on `main` (`06dbcd4`, PR #9)** | [docs/m2b_spec.md](docs/m2b_spec.md), [docs/m2b_study_report.md](docs/m2b_study_report.md), [PDF](docs/reports/2026-12-22_m2b_ewma_volatility_study_report.pdf); see README §9 |
| **OE-20** Independent Rannacher CN + PSOR American FD reference solver, pinned QuantLib `d3c77695` vectors & 1,800-point CRR benchmark | `options-pricing` | **Merged on `main` (`97f74b6`, PR #10)** | [docs/oe20_spec.md](docs/oe20_spec.md), [docs/oe20_benchmark_report.md](docs/oe20_benchmark_report.md); see README §10 |
| **OE-50** Event-aligned discrete cash-dividend FD solver (`R1–R10` gates, upwind M-matrix, exact `sigma = 0` trajectory, retrospective call sensitivity) | `options-pricing` | **Merged on `main` (`97f74b6`, PR #10)** | [docs/oe50_spec.md](docs/oe50_spec.md), [docs/oe50_note.md](docs/oe50_note.md); see README §10 |
| **OE-51** Deterministic European/Asian Monte Carlo engine (`AS 241`, `OE51-E1..E3`, strict CLI & `uniform01_from_u64` hardening; explicitly NO American MC claim) | `options-pricing` | **Merged on `main` (`97f74b6`, PR #10)** | [docs/oe51_spec.md](docs/oe51_spec.md), [docs/oe51_note.md](docs/oe51_note.md); see README §10 |
| **OE-21** Exploratory matched 2×2 `{Euro, Amer} × {RV60, EWMA(0.97)}` reanalysis, `d^-` causality audit & runtime-verified §8 prospective seal (`exploratory = true`, `promotion_of_097_authorized = false`) | `trading-research` | **Merged on `main` (`d6dd556`, PR #11)** | [docs/oe21_spec.md](docs/oe21_spec.md), [docs/oe21_note.md](docs/oe21_note.md); see README §11 |
| **OE-30** 11-stage offline option-chain eligibility census (all 16 bad-row/flag states, `MSTR` `no_data`, unknown timestamps/sizes preserved) & held-out strike feasibility | `trading-research` | **Merged on `main` (`d6dd556`, PR #11)** | [docs/oe30_spec.md](docs/oe30_spec.md), [docs/oe30_note.md](docs/oe30_note.md); see README §11 |
| **OE-40** Multi-underlying offline portfolio risk, 35-scenario stress grid, Taylor residuals, `INV-1..5` & opt-in §7 smile-mark hook | `options-pricing` | **Merged on `main` (`1ef11c0`, PR #12)** | [docs/oe40_spec.md](docs/oe40_spec.md), [docs/oe40_note.md](docs/oe40_note.md); see README §12 |
| **OE-31** Single-expiry smile fitting (`FLAT`, `QTV`, `SVI`), arbitrage audit (`QTV` 10 / `SVI-OK` 183 wing-mono), `H-OE31-1` & `RC5` solver hardening | `trading-research` | **Merged on `main` (`1ef11c0`, PR #12)** | [docs/oe31_spec.md](docs/oe31_spec.md), [docs/oe31_note.md](docs/oe31_note.md); see README §12 |
| **OE-60** Single offline end-to-end release demo (`data_provenance = "synthetic_offline_only"`) & consolidated release report | `shared` | **Merged on `main` (`67a749e`, PR #13)** | [docs/oe60_release_report.md](docs/oe60_release_report.md), [docs/oe00_release_map.md](docs/oe00_release_map.md); see README §13 |
| **OE-70** Durable immutable smile-slice binding (`BoundSmileSlice`, `oe40.book.v2`), no-clamping curve diagnostics (`scenario_positions`), `INV-6` model-binding verification & `OE-60` reporting | `options-pricing` | **Merged on `main` (`83969e3`)** | [docs/oe70_spec.md](docs/oe70_spec.md), [docs/oe40_note.md](docs/oe40_note.md) §7, [docs/oe60_release_report.md](docs/oe60_release_report.md) §6; see README §12 |
| **OE-80** Arbitrage-free multi-expiry European option surface engine (`CNCS`, `SSVI`, `OE31_LINEARTOTALVAR`), `oe40.book.v3` surface stress (`BoundSurface`, `INV-7..9`, shared LP book bounds), benchmark & offline HTML explorer | `options-pricing` | **Active (`options-pricing/OE-80-multi-expiry-surface-and-stress`, base `83969e3`; local only, not pushed / no PR)** | [docs/oe80_spec.md](docs/oe80_spec.md), [docs/oe40_note.md](docs/oe40_note.md) §8, [docs/oe60_release_report.md](docs/oe60_release_report.md) §7; see README §14 |
| **OE-90** Pre-registered synthetic dynamic hedging study under multi-expiry surfaces & transaction costs (`oe90_ledger`, `oe90_dynamics`, `oe90_policies`, `oe90_validator`, `oe90_experiment`, `oe90_explorer`) | `options-pricing` | **Local research study (`options-pricing/OE-90-dynamic-hedging`; local only, not pushed / no PR)** | [docs/oe90_spec.md](docs/oe90_spec.md), [docs/oe90_math_report.md](docs/oe90_math_report.md); see README §15 |
| **M2C** SPY post-shock short-horizon reversal after trading costs (backlog candidate below) | `trading-research` | Queued / Backlog (not started) | TBD; not authorized |

> **`RC1`–`RC6` (`PR #8`–`PR #13`) and `OE-70` (`83969e3`) are merged on `main`. `OE-80` (`options-pricing/OE-80-multi-expiry-surface-and-stress`) and `OE-90` (`options-pricing/OE-90-dynamic-hedging`) are local branches (local only, not pushed / no PR).** **M2C (SPY post-shock reversal) remains queued/backlog and is not started.**

---

## Next Trading Study Candidate (Backlog — Unspecified)

> **"After a large negative daily return, does SPY exhibit positive short-horizon reversal after trading costs?"**

*Status: Recorded as a backlog candidate only. Exact research specification — including shock threshold definition, holding horizon, execution timing, transaction-cost model, sample period, and statistical evaluation protocol — will be chosen later after M1 completes.*
