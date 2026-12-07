# QTLab Derivatives Research — Roadmap

This roadmap organizes the repository's two connected workstreams — `options-pricing` (C++17 numerical & analytical engines) and `trading-research` (Python empirical market-data research) — across four core quantitative capability pillars.

**Active Milestone:** **Milestone 1 (M1)** establishes the vertical slice connecting a validated C++17 Black-Scholes-Merton analytical pricer/CLI with a chronological SPY historical volatility research pipeline and an integrated volatility-scenario demonstration. Detailed M1 interfaces, mathematical conventions, and acceptance criteria live in [docs/m1_spec.md](docs/m1_spec.md).

---

## Capability Pillars

### 1. Pricing Models (`options-pricing`)
- **[M1 — ACTIVE / CURRENT] European Analytical Pricing**
  - C++17 Black-Scholes-Merton (BSM) library and `bsm_pricer_cli` supporting European calls and puts with continuous dividend yield $q$, strict domain validation, exact boundary handling ($T = 0$, $\sigma = 0$), and JSON stdout interface.
- **[Backlog] American Binomial Trees**
  - Cox-Ross-Rubinstein (CRR) and related lattice schemes for early-exercise pricing, convergence analysis, and American vs. European boundary checks.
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
- **[Backlog] EWMA Volatility**
  - Exponentially weighted moving average (RiskMetrics / decay-factor sensitivity) forecasts benchmarked against rolling-window baselines.
- **[Backlog] Implied Volatility & Volatility Surfaces**
  - Root-finding inversion from market option prices, arbitrage checks, smile/skew parameterization, and term-structure surfaces.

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
| **M1D** Extreme-volatility extension: M1C's 9 stocks + 6 `Extension` equities (AMD, TSLA, COIN, PLTR, MSTR, MARA; `combined_15`) + SPY reference. Does the 20d-vs-60d ranking change when a stock's causal trailing 120d volatility is `>= 60%`? Fixed buckets `<20%`/`20-40%`/`40-60%`/`>=60%`, equal-stock weights, joint calendar-week block bootstrap, within-stock `40-60%` to `>=60%` step contrast, leave-one-stock-out influence, split + stock-dividend safe inputs, M1B (SPY) and M1C (`original_9`) regressions | `shared` | Implemented (`qtlab_research.m1d_extreme_vol_study`) against the frozen `docs/m1d_spec.md`; real-data run and `docs/m1d_study_report.md` owned by the research workstream | reproduce from cache (Windows): `$env:PYTHONPATH="$PWD\python"; .\.venv\Scripts\python.exe -m qtlab_research.m1d_extreme_vol_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1d`; see README section 6 |

> **M2 remains paused** until the M1C and M1D results are reviewed and accepted; the backlog candidate below is not started.

---

## Next Trading Study Candidate (Backlog — Unspecified)

> **"After a large negative daily return, does SPY exhibit positive short-horizon reversal after trading costs?"**

*Status: Recorded as a backlog candidate only. Exact research specification — including shock threshold definition, holding horizon, execution timing, transaction-cost model, sample period, and statistical evaluation protocol — will be chosen later after M1 completes.*
