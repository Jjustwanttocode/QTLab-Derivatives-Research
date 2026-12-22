# QTLab Derivatives Research — Roadmap

This roadmap organizes the repository's two connected workstreams — `options-pricing` (C++17 numerical & analytical engines) and `trading-research` (Python empirical market-data research) — across four core quantitative capability pillars.

**Active Milestone:** **Milestone 2A (M2A)** extends the validated M1/M1B–M1D baseline with a C++17 American CRR binomial pricer, a bracketed Brent implied-volatility solver (European & American) with `--batch-stdin` NDJSON support, and a `$0`-budget empirical pricing-gap decomposition (early-exercise premium + IV − RV60 spread) on the cached M1B–M1D option legs. Detailed interfaces, invariants, and pre-registered hypotheses live in [docs/m2a_spec.md](docs/m2a_spec.md) (M1 baseline spec in [docs/m1_spec.md](docs/m1_spec.md)).

---

## Capability Pillars

### 1. Pricing Models (`options-pricing`)
- **[M1 — ACTIVE / CURRENT] European Analytical Pricing**
  - C++17 Black-Scholes-Merton (BSM) library and `bsm_pricer_cli` supporting European calls and puts with continuous dividend yield $q$, strict domain validation, exact boundary handling ($T = 0$, $\sigma = 0$), and JSON stdout interface.
- **[M2A — ACTIVE / IN PROGRESS] American Binomial Trees**
  - Cox-Ross-Rubinstein (CRR) lattice with odd/even `(N, N+1)` smoothing, BSM control variate, ultra-low-vol stability guard, exact `T = 0` / `sigma = 0` boundaries, convergence analysis (`N in {100, 200, 500, 1000}`), and American vs. European boundary checks ([docs/m2a_spec.md](docs/m2a_spec.md) §1).
- **[Backlog] Monte Carlo Pricing**
  - Path simulation, variance reduction (antithetic variates, control variates), path-dependent payoffs, and standard-error reporting.

### 2. Risk (`options-pricing` & `shared`)
- **[M1 — ACTIVE / CURRENT] Single-Option Greeks & Volatility Scenarios**
  - Analytical Delta, Gamma, and Vega (scaled per $+0.01$ volatility point) for single European options, plus integrated volatility-scenario repricing comparing exact $\Delta C$ against first-order Vega approximation and second-order Vomma convexity.
- **[Backlog] Portfolio Exposure**
  - Multi-position aggregation across strikes, expiries, and underlyings; net Greek profiles and stress-grid scenario tables.
- **[Backlog] Hedging & P&L Attribution**
  - Discrete delta/gamma hedging simulations, transaction-cost impact, and Taylor-expansion P&L attribution (delta, gamma, vega, theta, residual).

### 3. Volatility (`trading-research` & `options-pricing`)
- **[M1 — ACTIVE / CURRENT] Historical Volatility Estimates**
  - Chronological evaluation of 20-day vs. 60-day trailing close-to-close log-return volatility (`ddof=1`, annualised by $\sqrt{252}$) against subsequent 20-day realised volatility on `SPY` (monthly forecast dates Jan 2022 – Dec 2025, scored by MAE in annualised volatility percentage points).
- **[Queued / Backlog — M2B] EWMA Volatility**
  - Exponentially weighted moving average (RiskMetrics / decay-factor sensitivity) forecasts benchmarked against rolling-window baselines.
- **[M2A — ACTIVE / IN PROGRESS] Single-Strike Implied Volatility (Smiles/Surfaces Remain Backlog)**
  - Bracketed Brent root-finding inversion from European BSM and American CRR option prices with exact no-arbitrage bounds and deterministic 12-code rejection semantics ([docs/m2a_spec.md](docs/m2a_spec.md) §2); smile/skew parameterization and term-structure surfaces remain backlog.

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

## Milestone 1 (M1) Summary

| Deliverable | Owner Workstream | Status | Specification |
| :--- | :--- | :--- | :--- |
| Roadmap & M1 Shared Interface Spec | `shared` | Active (M1-SPEC) | `ROADMAP.md`, `docs/m1_spec.md` |
| C++17 BSM Library & `bsm_pricer_cli` | `options-pricing` | Planned in M1 | [docs/m1_spec.md](docs/m1_spec.md) §2 |
| SPY 20d vs. 60d Historical Vol Study | `trading-research` | Planned in M1 | [docs/m1_spec.md](docs/m1_spec.md) §3 |
| Integrated Volatility Scenario Demo | `shared` | Planned in M1 | [docs/m1_spec.md](docs/m1_spec.md) §4 |
| **M1B** EOD SPY option quotes vs 20d/60d-vol European BSM benchmark (96 weekly dates, block-bootstrap inference; NYSE missing-session fix) | `shared` | Implemented (`qtlab_research.m1b_quotes_study`) | `docs/m1b_study_report.md`; reproduce from cache (Windows): `$env:PYTHONPATH="$PWD\python"; .\.venv\Scripts\python.exe -m qtlab_research.m1b_quotes_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1b` |
| **M1C** Nine stocks (Technology NVDA/MSFT/AAPL, Consumer Staples PG/KO/PEP, Healthcare JNJ/MRK/ABBV) + SPY M1B-regression reference: EOD option quotes vs 20d/60d-vol European BSM benchmark; does the 20d-vs-60d ranking depend on each stock's own 120d-vol regime vs its frozen 2022-03..2024-02 median? (split-safe inputs, joint calendar-week block bootstrap, equal-ticker weights) | `shared` | Implemented (`qtlab_research.m1c_stocks_study`); real-data run and `docs/m1c_study_report.md` owned by the research workstream | reproduce from cache (Windows): `$env:PYTHONPATH="$PWD\python"; .\.venv\Scripts\python.exe -m qtlab_research.m1c_stocks_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1c`; see README §5 |
| **M1D** Extreme-volatility extension: M1C's 9 stocks + 6 `Extension` equities (AMD, TSLA, COIN, PLTR, MSTR, MARA; `combined_15`) + SPY reference. Does the 20d-vs-60d ranking change when a stock's causal trailing 120d volatility is `>= 60%`? Fixed buckets `<20%`/`20-40%`/`40-60%`/`>=60%`, equal-stock weights, joint calendar-week block bootstrap, within-stock `40-60%` to `>=60%` step contrast, leave-one-stock-out influence, split + stock-dividend safe inputs, M1B (SPY) and M1C (`original_9`) regressions | `shared` | Completed (`qtlab_research.m1d_extreme_vol_study`, `docs/m1d_study_report.md`) | reproduce from cache (Windows): `$env:PYTHONPATH="$PWD\python"; .\.venv\Scripts\python.exe -m qtlab_research.m1d_extreme_vol_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1d`; see README section 6 |
| **M2A** American CRR binomial tree (`N = 500`, `(N, N+1)` smoothing + BSM control variate), European & American Brent IV solver (`--batch-stdin` NDJSON, legacy M1 CLI preserved byte-for-byte), and `$0`-budget cached M1B–M1D pricing-gap decomposition (EEP + IV − RV60 spread proxy, H1–H3 Holm-Bonferroni `m = 3`, mandatory M1A–M1D regressions) | `shared` | In progress (`M2A-CPP` C++ engine + `M2A-PY` `BatchPricerBridge` & `qtlab_research.m2a_vrp_study`; empirical cached run & `docs/m2a_study_report.md` next) | [docs/m2a_spec.md](docs/m2a_spec.md); reproduce from cache (Windows): `$env:PYTHONPATH="$PWD\python"; .\.venv\Scripts\python.exe -m qtlab_research.m2a_vrp_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m2a`; see README §7 |
| **M2B** EWMA volatility forecasting benchmark (RiskMetrics / decay-factor sensitivity vs rolling 20d/60d) | `trading-research` | Queued / Backlog (not started) | TBD after M2A |
| **M2C** SPY post-shock short-horizon reversal after trading costs (backlog candidate below) | `trading-research` | Queued / Backlog (not started) | TBD after M2A/M2B |

> **M2B (EWMA) and M2C (SPY post-shock reversal) remain queued/backlog** while M2A is completed and reviewed; neither is started.

---

## Next Trading Study Candidate (Backlog — Unspecified)

> **"After a large negative daily return, does SPY exhibit positive short-horizon reversal after trading costs?"**

*Status: Recorded as a backlog candidate only. Exact research specification — including shock threshold definition, holding horizon, execution timing, transaction-cost model, sample period, and statistical evaluation protocol — will be chosen later after M1 completes.*
