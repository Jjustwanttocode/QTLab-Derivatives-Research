# QTLab-Derivatives-Research

Derivatives pricing & trading research: a C++17 Black-Scholes-Merton / American CRR pricer with implied-volatility
identifiability diagnostics (`options-pricing`) and a Python SPY/equity volatility & pricing-gap study suite
(`trading-research`), joined by subprocess/NDJSON bridges. See [ROADMAP.md](ROADMAP.md), the
[M1 spec](docs/m1_spec.md) / [math reference](docs/m1_math_reference.md), the [M2A study report](docs/m2a_study_report.md)
([PDF](docs/reports/2026-12-22_m2a_american_tree_iv_vrp_report.pdf)), the [M2B study report](docs/m2b_study_report.md)
([PDF](docs/reports/2026-12-22_m2b_ewma_volatility_study_report.pdf)), and the
[release replay plan](docs/release_replay_plan.md).

> **Options-Engine Release Series (`RC1`–`RC6` + `OE-70` MERGED on `main`) + `OE-80` Multi-Expiry Surface Engine (Local Branch):** `RC1` (`M1/M1B–M1D + M2A + OE-11 + OE-10`,
> `5db560f`, PR #8), `RC2` (`M2B` causal EWMA volatility study, `06dbcd4`, PR #9), `RC3` (`OE-20 + OE-50 + OE-51`
> FD, discrete-dividend, and deterministic Monte Carlo engines, `97f74b6`, PR #10), `RC4` (`OE-21 + OE-30`
> exercise×vol 2×2 & chain eligibility studies, `d6dd556`, PR #11), `RC5` (`OE-40 + OE-31` portfolio risk,
> single-expiry smiles & pure-NumPy solver hardening, `1ef11c0`, PR #12), `RC6` (`OE-60` integrated offline
> end-to-end release demo & consolidated release report, `67a749e`, PR #13), and **`OE-70`** (durable immutable
> smile-slice binding `oe40.book.v2`, no-clamping curve/stress diagnostics, and `INV-6`, `83969e3`) are **merged on `main`**.
> **`OE-80`** adds a pure-NumPy arbitrage-free multi-expiry European surface engine (`CNCS` LP/QP, `SSVI` challenger,
> `OE-31` baseline, `oe40.book.v3` surface stress with `INV-7..9`, benchmark harness, and self-contained offline HTML
> explorer) on local branch `options-pricing/OE-80-multi-expiry-surface-and-stress` (local only, not pushed / no PR; see
> [docs/oe80_spec.md](docs/oe80_spec.md) and [docs/oe40_note.md](docs/oe40_note.md) §8).
> **`OE-90`** adds a pre-registered synthetic dynamic hedging study under multi-expiry surfaces and transaction costs
> (`oe90_ledger`, `oe90_dynamics`, `oe90_policies`, `oe90_validator`, `oe90_experiment`, and zero-URL offline HTML5
> `oe90_explorer`) as a local research study on `options-pricing/OE-90-dynamic-hedging` (local only, not pushed / no PR;
> see [docs/oe90_spec.md](docs/oe90_spec.md) and [docs/oe90_math_report.md](docs/oe90_math_report.md)).
> `M2C` (SPY post-shock reversal) remains queued/backlog and not started.

## Milestone 1 & RC1–RC6 features

| Area | What it does |
| :-- | :-- |
| `bsm_pricer_cli` (C++17) | European BSM call/put with continuous dividend yield; price, delta, gamma, vega (`per_0.01_vol`); exact `T==0` / `sigma==0` boundary semantics (`null` + warnings); strict JSON on stdout, exit `2` + `{"ok":false,...}` on bad input. |
| `qtlab_research.alpaca_client` | Alpaca Market Data v2 SPY `1Day` bars (`adjustment=all`, 2021-09-01..2026-02-28, paginated), `feed=sip` with automatic `iex` fallback on HTTP 403/entitlement errors, full provenance (feed, UTC->US/Eastern date convention, fetch time, min/max date, session count, duplicate/non-positive and missing-session diagnostics), raw cache under `data/raw/`, credentials read at runtime from `.env` and never printed. Deterministic **synthetic** offline fixture labelled `source="offline_fixture"`. |
| `qtlab_research.volatility_study` | Month-end (2022-01..2025-12, 48 dates) trailing 20d/60d volatility (log returns, sample std `ddof=1`, x sqrt(252)) vs. the subsequent 20-day realised volatility; paired eligibility; MAE in vol percentage points; annual 2022-2025 breakdown; CSV + JSON + PNG outputs. Strictly no look-ahead (bitwise regression test). |
| `qtlab_research.nyse_calendar` | NYSE full-day closures, scheduled **13:00 ET early closes** (July 3, day after Thanksgiving, Dec 24; `2026-07-03` is a full closure), `last_expected_session_of_month`, preceding-full-session helpers. `volatility_study.compute_study(enforce_calendar=True)` now marks a forecast date ineligible when the archive misses the true month-end session or any expected session inside the 60-return trailing / 20-return forward window (`missing_month_end_session`, `missing_expected_trailing_session`, `missing_expected_forward_session`). |
| `qtlab_research.m1b_quotes_study` (M1B) | **European BSM benchmark for American-style SPY options**: 96 weekly dates (2024-03-01..2025-12-31, Wednesdays, holiday/early-close moved to the preceding full session), deterministic 21-45 DTE contract selection nearest 30 DTE and strike nearest the unadjusted close, bid/ask quality filters, causal inputs (lagged 1M Treasury rate, TTM dividend yield, 20d/60d adjusted-close vol through the previous session), pricing by the C++ CLI with *only* `--vol` varied, spread-aware scoring, date-level paired comparison with circular block bootstrap + Newey-West. A separate Cboe 2023-08-25 15:45 ET example is never pooled. |
| `qtlab_research.m1c_stocks_study` (M1C) | **European BSM benchmark for American-style equity/ETF options** on nine stocks (Technology NVDA/MSFT/AAPL, Consumer Staples PG/KO/PEP, Healthcare JNJ/MRK/ABBV) with SPY as an M1B-regression reference (excluded from pooled metrics): same 96 weekly dates, contract selection and quote filters as M1B (standard-root contracts only), split-safe inputs (raw spot, `adjustment=all` vols, split-normalised TTM dividends, ATM/put-call-parity basis check), a causal 120d-vol yardstick vs each stock's frozen 2022-03..2024-02 median, per-contract `D = 1e4(\|e20\|-\|e60\|)/S` bps, equal-ticker-weight high-vs-low-vol contrast with a joint calendar-week block bootstrap. |
| `qtlab_research.pricer_bridge` | Subprocess wrappers for `bsm_pricer_cli`: `PricerBridge` (legacy single-call), `BatchPricerBridge` (whole-batch NDJSON `--batch-stdin`), and opt-in `PersistentPricerBridge` (`OE-11`: long-lived open-pipe `--batch-stdin`, ~63× faster than process-per-call). Enforces strict JSON parsing, 1:1 `line`/`id` ordering, true-integer `steps`, style-mismatch rejection, zero-tolerance American lower bounds (`price >= bsm`, `price >= intrinsic`), and opt-in `oe10.v1` `diagnostics` passthrough ([docs/oe11_batch_benchmark.md](docs/oe11_batch_benchmark.md)). |
| `implied_vol_diagnostics` (`OE-10`) | Opt-in `oe10.v1` IV identifiability diagnostics in C++ (`cpp/src/iv_diagnostics.cpp`), CLI (`--iv-diagnostics` with `--mode iv`), NDJSON (`"diagnostics": true`), and Python bridges. Flags flat exercise-region / multi-root American IV artifacts (e.g., named `K=108` put) as `unidentified` (`0 / 1,416` stress false accepts vs `23` for naive vega gate B0) while keeping legacy M1/M2A default output byte-identical ([docs/oe10_spec.md](docs/oe10_spec.md), [docs/oe10_iv_quality_note.md](docs/oe10_iv_quality_note.md)). |
| `qtlab_research.m2a_vrp_study` (M2A) | **American CRR early-exercise premium, implied volatility, and IV - RV60 spread (VRP proxy)** on the cached M1B–M1D legs (15 equities + SPY reference, zero network calls): mandatory M1A/M1B/M1C/M1D/legacy-CLI regression guards (`max_abs_diff = 0.0`), CRR odd/even smoothed control-variate American pricing (`N = 500`, convergence `N in {100,200,500,1000}`), European & American Brent IV with full 12-code exclusion audit, fixed dividend-class & ex-dividend splits, joint calendar-week moving-block bootstrap (`L = 6`, sensitivity `L in {2,4,6,8,12}`), and Holm-Bonferroni (`m = 3`) H1–H3 tests ([docs/m2a_study_report.md](docs/m2a_study_report.md), [PDF](docs/reports/2026-12-22_m2a_american_tree_iv_vrp_report.pdf)). |
| `qtlab_research.m2b_ewma_study` (M2B) | **Causal EWMA historical volatility vs. rolling `20d`/`60d` baselines** (Track 1 `2022–2025` realised-vol forecasting on `SPY` + `combined_15`, incl. `MSTR`; Track 2 `96`-week `[21, 45]` DTE European BSM benchmark for American-style equity/ETF options via unchanged `bsm_pricer_cli.exe`): finite-sample normalized zero-mean RiskMetrics `lambda=0.94` primary, `{0.90, 0.97}` sensitivity grid, demeaned `0.94`, strictly pre-2024 `lambda_pre`, `S1–S4` diagnostics, and mandatory Track 1A/M1B/M1C/M1D regression guards (`max_abs_diff = 0.0`; [docs/m2b_spec.md](docs/m2b_spec.md), [docs/m2b_study_report.md](docs/m2b_study_report.md), [PDF](docs/reports/2026-12-22_m2b_ewma_volatility_study_report.pdf)). |
| `fd_reference` & `qtlab_research.oe20_benchmark` (`OE-20`) | **Independent Rannacher Crank–Nicolson + PSOR American FD reference solver** (`cpp/src/fd_reference.cpp`), pinned QuantLib `d3c77695` reference vectors (`tests/fixtures/oe20/`), Richardson extrapolation, and 1,800-point CRR benchmark (`H-OE20-1..4` supported; [docs/oe20_spec.md](docs/oe20_spec.md), [docs/oe20_benchmark_report.md](docs/oe20_benchmark_report.md)). |
| `discrete_div_fd` & `qtlab_research.oe50_discrete_div` (`OE-50`) | **Event-aligned discrete cash-dividend American/European FD solver** (`cpp/src/discrete_div_fd.cpp`) with upwind M-matrix guarantee, exact `sigma = 0` trajectory, `R1–R10` verification gates (`H-OE50-1` supported), and retrospective call sensitivity ([docs/oe50_spec.md](docs/oe50_spec.md), [docs/oe50_note.md](docs/oe50_note.md)). |
| `oe51_mc_cli` & `qtlab_research.oe51_mc_study` (`OE-51`) | **Deterministic European & discrete arithmetic Asian Monte Carlo engine** (`cpp/src/mc.cpp`, `cpp/src/oe51_mc_cli.cpp`): `mt19937_64` + open-interval `uniform01_from_u64` + Wichura `AS 241` + `OE51-E1` stream seeding, bitwise thread-invariant (`1` vs `8` threads), `H-OE51-1/2` supported, strict CLI validation, and **explicit NO American MC claim (`T10`)** ([docs/oe51_spec.md](docs/oe51_spec.md), [docs/oe51_note.md](docs/oe51_note.md)). |
| `qtlab_research.oe21_matched_study` (`OE-21`) | **Exploratory matched 2×2 `{Euro, Amer} × {RV60, EWMA(0.97)}` reanalysis** (`exploratory = true`, `promotion_of_097_authorized = false`): strict 6-key M2A/M2B join, `d^-` causality mutation audit, two-sided centered block bootstrap (`L = 6`, sensitivity `L in {2,4,6,8,12}`), runtime-verified UTF-8 LF §8 prospective seal (`feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88`, `status = pending_data`; [docs/oe21_spec.md](docs/oe21_spec.md), [docs/oe21_note.md](docs/oe21_note.md)). |
| `qtlab_research.oe30_chain_report` (`OE-30`) | **11-stage offline option-chain eligibility census & held-out strike feasibility** (`63,362 = 45,185 retained + 18,177 excluded` on full cache; all 16 bad-row/flag states covered with strict `rows_in == rows_out` conservation; `MSTR` visible as `no_data`; unknown quote timestamps/sizes preserved verbatim; 6 vendor columns unused; [docs/oe30_spec.md](docs/oe30_spec.md), [docs/oe30_note.md](docs/oe30_note.md)). |
| `qtlab_research.oe40_risk` (`OE-40` / `OE-70`) | **Offline multi-underlying portfolio risk & 35-scenario spot×vol stress engine**: strict underlying-separated share exposures, null propagation on failures, 1st/2nd-order Taylor P&L attribution residuals, immutable `BoundSmileSlice` binding (`oe40.book.v2`, `SmileBindingMismatchError`), no-clamping raw `w(k)` curve diagnostics (`scenario_positions`, optional `--write-scenario-positions`), and `INV-1..6` invariants ([docs/oe40_spec.md](docs/oe40_spec.md), [docs/oe70_spec.md](docs/oe70_spec.md), [docs/oe40_note.md](docs/oe40_note.md)). |
| `qtlab_research.oe31_smile` (`OE-31`) | **Single-expiry smile fitting (`FLAT`, `QTV`, `SVI`) & no-arbitrage audit** (`H-OE31-1` supported: `QTV - FLAT = -5.328 bps` with `0` QTV butterfly failures; `SVI - QTV = +0.035 bps` null; observed vs fitted arbitrage strictly separated; pure-NumPy Zeliade/Nelder–Mead solver hardened in `RC5`; [docs/oe31_spec.md](docs/oe31_spec.md), [docs/oe31_note.md](docs/oe31_note.md)). |
| `qtlab_research.oe60_release_demo` (`OE-60`) | **Integrated offline end-to-end release demo** (`data_provenance = "synthetic_offline_only"`, zero network/credentials/paid data, bitwise deterministic): exercises `OE-11` bridge parity, `OE-10` `K=108` IV flagging, `OE-30` chain eligibility, `OE-31` smile fitting, `OE-40`/`OE-70` portfolio risk + durable smile binding (`INV-1..6`), and optional `OE-20`/`OE-50`/`OE-51` engines, with strictly separate `--compare-cache` summary ([docs/oe60_release_report.md](docs/oe60_release_report.md)). |
| `qtlab_research.oe80_*` (`OE-80`, local branch) | **Arbitrage-free multi-expiry European option surface engine & offline explorer** (pure NumPy, zero `scipy`/`cvxpy`): `oe80_lp_qp` (Mehrotra IPM LP/QP + Two-Phase Simplex with Farkas certificates), `oe80_surface` (`CNCS` strict Stage 1 feasibility / opt-in repair + Stage 2 smoothness QP + shared-variable book LP bounds, `SSVI` Theorem 4.1/4.2 challenger, read-only `OE31_LINEARTOTALVAR` baseline), `oe80_validator`, `oe80_fixtures` (`F1..F6` DEV/VAL), `oe80_benchmark` (dual qualification, 2-underlying `oe40.book.v3` 35-shock stress `INV-1..9`, 5 falsification traps), and `oe80_explorer` (zero-URL offline HTML5 explorer; [docs/oe80_spec.md](docs/oe80_spec.md)). |
| `qtlab_research.oe90_*` (`OE-90`, local research study) | **Pre-registered synthetic dynamic hedging study under multi-expiry surfaces & transaction costs** (pure NumPy, zero `scipy`/`cvxpy`, `data_provenance = "synthetic_offline_only"`): `oe90_ledger` (exact 8-stage causal ledger, `L1`–`L6` proofs, delayed fill & `hold_last`), `oe90_dynamics` (`R1`–`R5` regimes, Albrecher-Heston CF & Merton jump pricers, withheld strike/maturity chain quotes), `oe90_policies` (analytic SSVI MV/SM total delta, `SurfaceCalibrationCache`, WW/fixed no-trade bands), `oe90_validator` (independent reconciler, 5 bug traps, Simpson/trapezoidal Heston & C++ BSM parity checks), `oe90_experiment` (`DEV` pilot sizing + clean `VAL` run + Holm–Bonferroni paired bootstrap + deterministic `replay`), and `oe90_explorer` (zero-URL offline HTML5 explorer; [docs/oe90_spec.md](docs/oe90_spec.md), [docs/oe90_math_report.md](docs/oe90_math_report.md)). |
| `qtlab_research.demo_m1` | Prices an ATM 30-day call at the last forecast date using the 60d and 20d vol estimates ("Theoretical Scenario Values"), compares exact repricing with first-order Vega + Vomma convexity, and keeps realised-vol results in a separate "Retrospective Evaluation" section. |

## Repository map

```
CMakeLists.txt            C++17 build (library, bsm_pricer_cli, oe51_mc_cli, 8 CTest suites: test_bsm, test_american, test_iv, test_cli_m2a, test_oe10_diagnostics, test_oe20_benchmark, test_oe50_discrete_div, test_oe51_mc)
cpp/                      include/qtlab/{bsm,american,implied_vol,iv_diagnostics,fd_reference,discrete_div_fd,mc}.hpp, src/{bsm,american,implied_vol,iv_diagnostics,bsm_cli,fd_reference,discrete_div_fd,mc,oe51_mc_cli}.cpp, tests/{test_bsm,test_american,test_iv,test_cli_m2a,test_oe10_diagnostics,test_oe20_benchmark,test_oe50_discrete_div,test_oe51_mc}.cpp
pyproject.toml            Python package `qtlab-research` (src layout: python/)
python/qtlab_research/    alpaca_client, volatility_study, pricer_bridge, demo_m1, nyse_calendar, m1b_*, m1c_*, m1d_*, m2a_*, m2b_*, oe20_benchmark, oe21_*, oe30_*, oe31_*, oe40_risk, oe50_discrete_div, oe51_mc_study, oe60_release_demo, oe80_{lp_qp,surface,validator,fixtures,benchmark,explorer}, oe90_{ledger,dynamics,policies,validator,experiment,explorer}, fixtures/
python/tests/             pytest suite (M1/M1B–M1D, M2A, M2B, OE-11/OE-10, OE-20/OE-50/OE-51, OE-21/OE-30, OE-40/OE-31, OE-60 offline release demo, OE-70 reliability, OE-80 multi-expiry surface & portfolio stress, OE-90 dynamic hedging & offline explorer, real-binary integration)
tests/fixtures/oe20/      pinned upstream QuantLib d3c77695 reference vectors (LF-pinned via .gitattributes)
python/scripts/           make_offline_fixture.py, make_m1b_offline_fixture.py (regenerate the synthetic fixtures)
docs/                     m1_*, m1b/m1c/m1d, m2a_*, m2b_*, oe00_release_map.md, oe11_batch_benchmark.md, oe10_*, oe20_*, oe21_*, oe30_*, oe31_*, oe40_*, oe50_*, oe51_*, oe60_release_report.md, release_replay_plan.md, reports/*.pdf
data/raw/                 cached Alpaca bars & option archives (git-ignored)
outputs/                  generated tables/charts (never commit)
.workflow/, .agents/      multi-agent workflow state and rules (see AGENTS.md)
```

## Windows PowerShell quick start

All commands run from the repository root. Requires CMake, a C++17 compiler (MSVC / Visual Studio Build Tools) and
Python >= 3.10 (3.12 tested).

### 1. Build the C++ pricer and run `ctest`

```powershell
cmake -S . -B build                                   # or: cmake -G "Visual Studio 18 2026" -A x64 -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\bsm_pricer_cli.exe --type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2
```

Outside a Visual Studio developer shell, plain `cmake -S . -B build` may pick NMake; pass the Visual Studio generator
explicitly if so. Single-config generators (Ninja/Makefiles) place the binary at `build\bsm_pricer_cli(.exe)`.

### 2. Create the Python environment and run `pytest`

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib pytest requests setuptools wheel
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
$env:QTLAB_REQUIRE_REAL_PRICER = "1"        # make the real-binary integration tests mandatory (CI does this)
$env:QTLAB_PRICER_BIN = "$PWD\build\Release\bsm_pricer_cli.exe"   # optional; auto-discovered from build\ otherwise
.\.venv\Scripts\python.exe -m pytest python/tests -v
```

Without `QTLAB_REQUIRE_REAL_PRICER=1` the real-binary tests are skipped (not failed) when the binary is absent; the
rest of the suite uses the offline fixture and a pure-Python stub CLI, so it needs no network and no credentials.

### 3. Run the volatility study / integrated demo

Credentials live only in a git-ignored `.env` (see `.env.example`: `ALPACA_API_KEY`, `ALPACA_API_SECRET`) or the
process environment; values are never printed or written to outputs. Env-file resolution order: `--env-file`,
`QTLAB_ENV_FILE`, `.\.env`.

```powershell
# Live Alpaca SPY (sip, fallback iex), writes outputs\m1\ and caches data\raw\
.\.venv\Scripts\python.exe -m qtlab_research.demo_m1 --env-file .\.env
# Re-use cached bars (no network)
.\.venv\Scripts\python.exe -m qtlab_research.demo_m1 --use-cache
# Offline synthetic fixture (labelled source=offline_fixture, writes outputs\m1_offline\)
.\.venv\Scripts\python.exe -m qtlab_research.demo_m1 --offline-fixture --pricer-bin .\build\Release\bsm_pricer_cli.exe
# Study only
.\.venv\Scripts\python.exe -m qtlab_research.volatility_study --env-file .\.env
```

Pricer binary discovery: `--pricer-bin`, then `QTLAB_PRICER_BIN`, then `build\Release\bsm_pricer_cli.exe`,
`build\bsm_pricer_cli(.exe)`.

Outputs (`outputs/m1/`): `spy_vol_forecasts.csv`, `summary_metrics.json` (provenance, `N_eligible`, exclusions,
MAE, annual breakdown, interpretation), `spy_vol_comparison.png`, `demo_m1_results.json`.

### 4. Reproduce M1B (SPY EOD option quotes vs 20d/60d-vol BSM benchmark)

Inputs live in git-ignored `data\raw\` (`options_dataset_hist\options_2024.parquet`, `options_2025.parquet`,
`SPY_1Day_sip_adj-raw_*.json`, `SPY_1Day_sip_adj-all_*.json`, `us_treasury_par_yields_2023_2025.csv`,
`SPY_cash_dividends_2022_2026.json`, `cboe_2023_08_25_spy_441_pair.json`; hashes are recorded in
`outputs\m1b\summary_metrics.json`). Requires `pyarrow` for the parquet archive.

```powershell
.\.venv\Scripts\python.exe -m pip install pyarrow
$env:PYTHONPATH = "$PWD\python"
# From the cache (no network): needs build\Release\bsm_pricer_cli.exe (or --pricer-bin / QTLAB_PRICER_BIN)
.\.venv\Scripts\python.exe -m qtlab_research.m1b_quotes_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1b
# Entirely offline on a local options file (.parquet or .csv, or a directory of them) + the other cached inputs
.\.venv\Scripts\python.exe -m qtlab_research.m1b_quotes_study --options-path D:\path\to\options_2024.parquet --data-dir .\data\raw
# Download the public archive (pinned commit), Treasury and Alpaca raw bars/dividends first (needs .env for Alpaca)
.\.venv\Scripts\python.exe -m qtlab_research.m1b_quotes_study --fetch --env-file .\.env
# Synthetic committed fixture (labelled source=offline_fixture, writes outputs\m1b_offline\)
.\.venv\Scripts\python.exe -m qtlab_research.m1b_quotes_study --offline-fixture
```

Outputs (`outputs\m1b\`): `spy_m1b_contract_results.csv` (one row per valid leg, both vols), `spy_m1b_schedule_log.csv`
(every scheduled date, selected contracts, exclusion reason), `cboe_2023_08_25_1545_example.json` (separate intraday
example), `summary_metrics.json` (per-estimator and calls/puts bias, MAE in $ and bps of spot, inside-spread rate, distance
outside the spread; date-level paired difference with 95% block-bootstrap CI, p-value, Newey-West check, block-length
sensitivity, N_eff, worked dollar example), `spy_m1b_comparison.png`. The EOD archive carries no quote timestamps, so
`last_quote_time="unknown"` / `quote_freshness_status="unknown"`.

### 5. Reproduce M1C (nine stocks + SPY reference; stock EOD option quotes vs 20d/60d-vol BSM benchmark)

Cache layout (all git-ignored under `data\raw\`): `m1c\options\<TICKER>_options_2024_2025.(parquet|csv)`,
`m1c\<TICKER>_1Day_sip_adj-raw_2023-11-01_2026-01-05.json`, `m1c\<TICKER>_1Day_sip_adj-all_2021-09-01_2026-01-05.json`
(globs `*_1Day_*_adj-{raw,all}_*.json` are accepted), `m1c\corporate_actions_2021_2026.json` (`cash_dividends` plus
`forward_splits`/`reverse_splits`), and the M1B files reused for the Treasury curve and the SPY reference
(`us_treasury_par_yields_2023_2025.csv`, `options_dataset_hist\`, `SPY_1Day_*`, `SPY_cash_dividends_2022_2026.json`).
Tickers whose files are missing stay visible (zero coverage) in every table. The SPY reference path is re-run through the
unmodified M1B pipeline (and compared with `outputs\m1b\spy_m1b_contract_results.csv` when present) and the study aborts
with `RegressionError` on any difference; `--m1b-results none` skips only the CSV comparison.

```powershell
$env:PYTHONPATH = "$PWD\python"
# Full study from the cache (needs build\Release\bsm_pricer_cli.exe or --pricer-bin / QTLAB_PRICER_BIN)
.\.venv\Scripts\python.exe -m qtlab_research.m1c_stocks_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1c
# Subset of tickers, options in a different directory
.\.venv\Scripts\python.exe -m qtlab_research.m1c_stocks_study --tickers NVDA,SPY --options-dir D:\path\to\options --data-dir .\data\raw
# Synthetic committed fixture (labelled source=offline_fixture, writes outputs\m1c_offline\, never mixed with real results)
.\.venv\Scripts\python.exe -m qtlab_research.m1c_stocks_study --offline-fixture --pricer-bin .\build\Release\bsm_pricer_cli.exe
# M1C tests (real C++ CLI required in CI): offline fixture + stub BSM, plus real-binary checks
$env:QTLAB_REQUIRE_REAL_PRICER = "1"; .\.venv\Scripts\python.exe -m pytest python\tests\test_m1c_stocks_study.py python\tests\test_real_pricer_integration.py -v
```

Outputs (`outputs\m1c\`): `summary_metrics.json` (cross-section with `m_i`, mean `D_i`, % weeks favouring 20d, dollar MAEs,
Spearman/Pearson of `(m_i, D_i)`; primary within-stock high-vs-low-vol contrast with joint week-block bootstrap CI and
block-length sensitivity, within-sample-median and common-date sensitivities, secondary rising-vs-falling-vol check, SPY
regression status), `m1c_coverage_table.csv`, `m1c_contract_results.csv`, `m1c_schedule_log.csv`, `m1c_ticker_summary.csv`,
`m1c_sector_summary.csv`, `m1c_high_low_contrast.png`. Negative `D`/contrast favours the 20d window. EOD quotes carry no
timestamps (`last_quote_time="unknown"`, `quote_freshness_status="unknown"`), and quote sizes may be absent
(`quote_size_present=False`). Results are a European benchmark for American-style options, not a mispricing claim.

M1C summary notes: `20d`/`60d` win counts use a floating-point tie tolerance (`config.tie_tolerance_bps = 1e-9`; per-ticker
`n_weeks_favoring_20d/60d`, `n_weeks_tied` and matching `pct_*` columns), so `|D| <= 1e-9` bps is a tie, not a `20d` win.
Regime tests report both `n_paired_ticker_weeks_available` (all paired stock-weeks) and `n_paired_ticker_weeks_contributing`
(only stocks with both regimes; equals `n_paired_ticker_weeks`). `hypothesis_primary.leave_nvda_out_diagnostic` is an
exploratory, inference-free recomputation of the equal-weight contrast without NVDA. The `60d` window is the preferred
baseline across all nine stocks; any `20d` advantage in extreme volatility remains exploratory (see `docs/m1c_study_report.md`).

### 6. Reproduce M1D (extreme-volatility extension: 15 equities + SPY reference)

Frozen specification: `docs/m1d_spec.md`. Cohorts: `original_9` (M1C stocks), `additional_6` = `AMD,TSLA,COIN,PLTR,MSTR,MARA`
(group `Extension`), `combined_15`; `SPY` is a reference only (never in a cohort/bucket). Cache (git-ignored, `data\raw\`):
`original_9` under `m1c\` exactly as in section 5; `additional_6` under `m1d\` (`options\<TICKER>_options_2024_2025.(parquet|csv)`,
`<TICKER>_1Day_*_adj-{raw,all}_*.json`, `corporate_actions_m1d_2021_2026.json`, merged with the `m1c\` corporate actions);
Treasury and SPY files are reused from `data\raw\`. Splits come from `forward_splits`/`reverse_splits`/`splits`/`unit_splits`/
`stock_splits` **and** `stock_dividends` (`new_rate/old_rate`, else `1 + rate`: a 9-for-1 stock dividend is a 10x split, e.g. MSTR
2024-08-08), de-duplicated. All 16 tickers stay visible in every table even without data. The run aborts with `RegressionError`
if SPY no longer reproduces `outputs\m1b\spy_m1b_contract_results.csv` or if SPY + `original_9` no longer reproduce
`outputs\m1c\m1c_contract_results.csv` (`0.0` max difference; `--m1b-results none` / `--m1c-results none` skip only the CSV comparisons).

```powershell
$env:PYTHONPATH = "$PWD\python"
# Full study from the cache (needs build\Release\bsm_pricer_cli.exe or --pricer-bin / QTLAB_PRICER_BIN)
.\.venv\Scripts\python.exe -m qtlab_research.m1d_extreme_vol_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m1d
# Subset of tickers / a single options directory for all tickers
.\.venv\Scripts\python.exe -m qtlab_research.m1d_extreme_vol_study --tickers MSTR,MARA,SPY --options-dir D:\path\to\options
# Synthetic committed fixture (labelled source=offline_fixture, writes outputs\m1d_offline\, never mixed with real results)
.\.venv\Scripts\python.exe -m qtlab_research.m1d_extreme_vol_study --offline-fixture --pricer-bin .\build\Release\bsm_pricer_cli.exe
# M1D tests (real C++ CLI required in CI): offline fixture + stub BSM, plus real-binary checks
$env:QTLAB_REQUIRE_REAL_PRICER = "1"; .\.venv\Scripts\python.exe -m pytest python\tests\test_m1d_extreme_vol_study.py python\tests\test_real_pricer_integration.py -v
```

Outputs (`outputs\m1d\`): `summary_metrics.json`, `m1d_coverage_table.csv`, `m1d_bucket_summary.csv` (cohort x fixed trailing-120d
volatility bucket `<20%`, `20-40%`, `40-60%`, `>=60%`: equal-stock-weight mean `D`, pooled mean, MAEs, win/loss/tie counts,
joint calendar-week block-bootstrap CI/SE/`p` at `L=6` plus `L in {2,4,6,8,12}` sensitivity, sparsity flags),
`m1d_step_contrast.csv` (within-stock `40-60%` to `>=60%` contrast), `m1d_leave_one_out_m1c.csv`, `m1d_leave_one_out_60plus.csv`,
`m1d_ticker_summary.csv`, `m1d_contract_results.csv`, `m1d_schedule_log.csv`, `m1d_bucket_comparison.png`, `m1d_leave_one_out.png`.
Negative `D` favours the 20d window. Any post-hoc threshold/subgroup must be labelled exploratory; the benchmark remains a European
BSM benchmark for American-style options, not a mispricing claim.

### 7. Reproduce M2A (American CRR tree, implied volatility, and M1B–M1D VRP decomposition)

Frozen specification: `docs/m2a_spec.md`. Reuses ONLY the already-cached `2024-03..2025-12` inputs under `data\raw\` (zero
network calls, zero credentials; all 16 tickers stay visible, with `MSTR` reported as `no_data` if its options archive is
empty). Every C++ evaluation goes through `BatchPricerBridge` (`bsm_pricer_cli --batch-stdin` NDJSON) while keeping legacy
M1 European CLI output byte-for-byte unchanged. Before any M2A estimate is computed or written, `--use-cache` runs all
mandatory §3.8 regression checks against `outputs\m1\`, `outputs\m1b\`, `outputs\m1c\`, and `outputs\m1d\` (plus bitwise
batch-vs-legacy European checks) and aborts with `RegressionError` on any drift.

```powershell
$env:PYTHONPATH = "$PWD\python"
# Full cached M2A study (zero network calls; requires M2A-capable build\Release\bsm_pricer_cli.exe or --pricer-bin)
.\.venv\Scripts\python.exe -m qtlab_research.m2a_vrp_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m2a
# Committed synthetic offline fixture (labelled source=offline_fixture, writes outputs\m2a_offline\, never market data)
.\.venv\Scripts\python.exe -m qtlab_research.m2a_vrp_study --offline-fixture --skip-regressions --output-dir .\outputs\m2a_offline
# Offline fixture routed through the real compiled C++ binary
.\.venv\Scripts\python.exe -m qtlab_research.m2a_vrp_study --offline-fixture --skip-regressions --pricer-bin .\build\Release\bsm_pricer_cli.exe --output-dir .\outputs\m2a_offline
# M2A Python unit + real-binary integration tests (set QTLAB_REQUIRE_REAL_PRICER=1 to require the C++ binary)
$env:QTLAB_REQUIRE_REAL_PRICER = "1"; .\.venv\Scripts\python.exe -m pytest python\tests\test_m2a_batch_bridge.py python\tests\test_m2a_vrp_study.py python\tests\test_real_pricer_integration.py -v
```

Outputs (`outputs\m2a\`): `m2a_leg_results.csv` (61 per-leg columns: CRR American prices at `N in {100,200,500,1000}`,
`eep_60_usd`/`bps`, `delta_abs_err_bps`, European & American IVs + reason codes, `vrp_amer_*`, `vrp_euro_*`,
`euro_iv_bias_volpts`, `eep_at_iv_amer_*`, `dividend_class_mismatch`), `m2a_cell_summary.csv` (equal-stock & pooled
estimates with joint calendar-week moving-block bootstrap 95% CIs at `L = 6` and M1D sparsity flags across cohorts,
volatility buckets, option types, fixed dividend classes, and ex-dividend call splits; `exploratory = false`),
`m2a_primary_tests.csv` (H1–H3 confirmatory family with Holm-Bonferroni `m = 3`), `m2a_block_sensitivity.csv`
(`L in {2,4,6,8,12}`), `m2a_iv_exclusions.csv` (all 16 tickers + cohort/grand totals across all 13 IV reason codes),
`m2a_ticker_summary.csv`, `m2a_convergence.csv` (V1–V7 + study-leg convergence vs `N = 1000`),
`m2a_regression_report.json` (M1A–M1D & legacy-CLI status + SHA-256 hashes), `summary_metrics.json`, and charts
`m2a_eep_by_dividend_class.png`, `m2a_vrp_by_bucket.png`, `m2a_abs_err_euro_vs_amer.png`.

Important disclosures: the spread is an **"IV - RV60 spread (VRP proxy)"** (backward-looking, not the forward variance risk
premium); dividends use continuous TTM yield `q` (so call EEP is under-stated when a discrete ex-date falls inside the
option's life and over-stated otherwise — see the ex-dividend split); and quotes are EOD mids of unknown freshness.
Empirical findings are documented in [docs/m2a_study_report.md](docs/m2a_study_report.md)
([PDF](docs/reports/2026-12-22_m2a_american_tree_iv_vrp_report.pdf)).

### 8. OE-11 persistent open-pipe batch bridge & OE-10 opt-in IV diagnostics (`RC1`)

`RC1` adds two hardened `options-pricing` capabilities on top of M2A while preserving legacy M1/M2A default output
byte-for-byte:

- **`OE-11` (`docs/oe11_batch_benchmark.md`):** Non-blocking open-pipe `--batch-stdin` reader (`_read`/`read`), strict
  response validation (style-mismatch rejection, true-integer `steps`, zero-tolerance American bounds `price >= bsm` and
  `price >= intrinsic`), and opt-in `PersistentPricerBridge` (~63× faster than process-per-call for serial callers).
- **`OE-10` (`docs/oe10_spec.md`, `docs/oe10_iv_quality_note.md`):** Opt-in `oe10.v1` IV identifiability diagnostics
  (`implied_vol_diagnostics`) exposed via `--iv-diagnostics` (only with `--mode iv`) and NDJSON `"diagnostics": true`
  (only when `mode == "iv"`), plus `docs/m2a_spec.md` §2.6 erratum pins in `test_iv`.

```powershell
# Single-call CLI with opt-in oe10.v1 IV diagnostics (named K=108 American put -> identifiability: "unidentified")
.\build\Release\bsm_pricer_cli.exe --mode iv --exercise american --type put --spot 100 --strike 108 --expiry 1 --rate 0.05 --dividend 0 --market-price 8.000676238435329 --steps 500 --iv-diagnostics

# NDJSON batch request with opt-in diagnostics
'{"id":"1","mode":"iv","exercise":"american","type":"put","spot":100,"strike":108,"expiry":1,"rate":0.05,"dividend":0,"market_price":8.000676238435329,"steps":500,"diagnostics":true}' | .\build\Release\bsm_pricer_cli.exe --batch-stdin

# Targeted RC1 bridge, open-pipe, diagnostics, and real-binary pytest checks
$env:PYTHONPATH = "$PWD\python"
$env:QTLAB_REQUIRE_REAL_PRICER = "1"
$env:QTLAB_PRICER_BIN = "$PWD\build\Release\bsm_pricer_cli.exe"
.\.venv\Scripts\python.exe -m pytest python\tests\test_oe11_persistent_batch.py python\tests\test_m2a_batch_bridge.py python\tests\test_real_pricer_integration.py -v
```

### 9. Reproduce M2B (causal EWMA volatility vs. 20d/60d baselines; Track 1 + Track 2, `RC2`)

Frozen pre-analysis specification: [docs/m2b_spec.md](docs/m2b_spec.md). Reuses cached M1A/M1B/M1C/M1D inputs under
`data\raw\` and the unchanged C++17 `bsm_pricer_cli.exe` engine (`$0` incremental data budget):

- **Track 1 (realised-volatility forecasting, `2022-01..2025-12`):** Panel 1A (`SPY`, `48` month-ends) and Panel 1B
  (`combined_15` single-name equities including `MSTR`, excluding `SPY`; `2025-12` deterministically excluded by cache end,
  yielding `47` eligible month-ends `2022-01..2025-11` on full cache). Finite-sample normalized zero-mean RiskMetrics EWMA
  (`lambda = 0.94` primary; `0.90`/`0.97` horizon-matched sensitivity grid; demeaned `0.94`; causally calibrated `lambda_pre`
  over strictly pre-2024 target windows `dates[k+20] <= 2023-12-31`, i.e. `2022-01..2023-11`). Circular month-block bootstrap
  (`L_month = 3`, sensitivity `{1,2,3,6}`, `B = 10,000`, `seed = 20260301`).
- **Track 2 (EOD option-quote European BSM benchmark, `96` weekly dates, `[21, 45]` DTE):** Exact M1D contract selection,
  quote filters, Treasury lag, and split/stock-dividend basis verification across all `7` `VOL_KEYS` with exact price
  memoization (`MSTR` remains visible as `no_data`). Primary `H1`: equal-stock-weighted `D_ewma094_60 < 0` on `combined_15`
  (`L = 6`, sensitivity `{2,4,6,8,12}`). Secondary diagnostics `S1` (`cooldown` `vol_20d < vol_60d` vs. `rising_or_flat`),
  `S2` (four fixed `vol_120d` buckets), `S3` (`lambda` horizon-vs-shape and demeaned checks), and `S4` (leave-one-stock-out).
- **Regression guards:** Aborts with `RegressionError` on drift vs. Track 1A `SPY` (`volatility_study.compute_study` `0.0`,
  `--m1a-results` `<= 1e-12`), M1B `SPY` (`0.0` in-process, `--m1b-results` `<= 1e-12`), M1C `original_9 + SPY`
  (`--m1c-results` `<= 1e-12`), or M1D `combined_15 + SPY` (`--m1d-results` `0.0` round-trip).

```powershell
$env:PYTHONPATH = "$PWD\python"
$env:QTLAB_PRICER_BIN = "$PWD\build\Release\bsm_pricer_cli.exe"
$env:QTLAB_REQUIRE_REAL_PRICER = "1"
# Synthetic offline fixture (labelled source=offline_fixture, writes outputs\m2b_offline\)
.\.venv\Scripts\python.exe -m qtlab_research.m2b_ewma_study --offline-fixture --output-dir .\outputs\m2b_offline
# Full cached study (Stage 2B empirical run; writes outputs\m2b\)
.\.venv\Scripts\python.exe -m qtlab_research.m2b_ewma_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m2b
# M2B tests (real C++ CLI enforced)
.\.venv\Scripts\python.exe -m pytest python\tests\test_m2b_ewma_study.py -v
```

Outputs (`outputs\m2b\` / `outputs\m2b_offline\`): 13 CSV tables (`m2b_track1_spy_forecasts.csv`,
`m2b_track1_equities_forecasts.csv`, `m2b_track1_summary.csv`, `m2b_track1_lambda_calibration.csv`,
`m2b_contract_results.csv`, `m2b_schedule_log.csv`, `m2b_coverage_table.csv`, `m2b_ticker_summary.csv`,
`m2b_cohort_summary.csv`, `m2b_regime_cooldown_summary.csv`, `m2b_bucket_summary.csv`,
`m2b_lambda_grid_summary.csv`, `m2b_leave_one_out.csv`), `summary_metrics.json` (strictly finite JSON), and 4 PNG charts
(`m2b_track1_vol_comparison.png`, `m2b_track2_primary_and_cooldown.png`, `m2b_track2_buckets_and_lambda.png`,
`m2b_leave_one_out.png`). Negative scores favor the first estimator. Empirical findings are documented in
[docs/m2b_study_report.md](docs/m2b_study_report.md)
([PDF](docs/reports/2026-12-22_m2b_ewma_volatility_study_report.pdf)): primary `H1` `EWMA(0.94)` vs. `60d` on
`combined_15` = `-0.15 bps` (95% CI `[-14.21, +11.62]`, `p = 0.981` null); unadjusted secondary `S3` `EWMA(0.97)` vs.
`60d` = `-7.25 bps` (95% CI `[-14.57, -0.96]`, `p = 0.036`); all 4 regression guards (`Track 1A SPY`, `M1B SPY`,
`M1C original_9 + SPY`, `M1D combined_15 + SPY`) match with `0.0` max abs diff.

### 10. OE-20 independent FD reference, OE-50 discrete cash dividends & OE-51 deterministic Monte Carlo (`RC3`)

`RC3` adds three opt-in C++17 pricing/verification engines and Python study drivers while leaving M1/M2A/M2B default
outputs unchanged:

- **`OE-20` (`docs/oe20_spec.md`, `docs/oe20_benchmark_report.md`):** Independent Rannacher Crank–Nicolson + PSOR
  American FD reference solver (`test_oe20_benchmark`), pinned QuantLib `d3c77695` fixtures (`tests/fixtures/oe20/`),
  and 1,800-point CRR accuracy benchmark (`qtlab_research.oe20_benchmark`).
- **`OE-50` (`docs/oe50_spec.md`, `docs/oe50_note.md`):** Event-aligned discrete cash-dividend FD solver
  (`test_oe50_discrete_div`) with upwind M-matrix guarantee and exact `sigma = 0` active trajectory
  (`qtlab_research.oe50_discrete_div`).
- **`OE-51` (`docs/oe51_spec.md`, `docs/oe51_note.md`):** Deterministic European & discrete arithmetic Asian Monte Carlo
  CLI (`oe51_mc_cli`, `test_oe51_mc`, `qtlab_research.oe51_mc_study`). **Explicit non-claim: NO American MC simulation.**

```powershell
# Run the 3 RC3 CTest suites (all 8 CTest suites pass on Release)
ctest --test-dir build -C Release -R "test_oe20_benchmark|test_oe50_discrete_div|test_oe51_mc" --output-on-failure

# Targeted RC3 pytest checks (real C++ binaries required)
$env:PYTHONPATH = "$PWD\python"
$env:QTLAB_REQUIRE_REAL_PRICER = "1"
$env:QTLAB_PRICER_BIN = "$PWD\build\Release\bsm_pricer_cli.exe"
.\.venv\Scripts\python.exe -m pytest python\tests\test_oe20_benchmark.py python\tests\test_oe50_discrete_div.py python\tests\test_oe51_mc.py -v
```

### 11. OE-21 exploratory exercise×vol 2×2 study & OE-30 chain eligibility report (`RC4`)

`RC4` adds two offline `trading-research` studies on top of merged `RC1`–`RC3`:

- **`OE-21` (`docs/oe21_spec.md`, `docs/oe21_note.md`):** Exploratory matched 2×2 `{Euro, Amer} × {RV60, EWMA(0.97)}`
  reanalysis (`exploratory = true`, `promotion_of_097_authorized = false`) with strict 6-key join, `d^-` causality
  audit, and runtime-verified UTF-8 LF §8 prospective seal (`feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88`).
- **`OE-30` (`docs/oe30_spec.md`, `docs/oe30_note.md`):** 11-stage option-chain eligibility census & held-out strike
  feasibility covering all 16 bad-row/flag states with exact row conservation, preserving `MSTR` (`no_data`) and
  unknown quote timestamps/sizes without imputation.

```powershell
$env:PYTHONPATH = "$PWD\python"
$env:QTLAB_REQUIRE_REAL_PRICER = "1"
$env:QTLAB_PRICER_BIN = "$PWD\build\Release\bsm_pricer_cli.exe"
# Offline synthetic fixtures (zero network, zero private cache required)
.\.venv\Scripts\python.exe -m qtlab_research.oe21_matched_study --offline-fixture --output-dir .\outputs\oe21_offline
.\.venv\Scripts\python.exe -m qtlab_research.oe30_chain_report --offline-fixture --out .\outputs\oe30_offline
# Targeted RC4 pytest checks (optional private-cache tests use QTLAB_OE21_M2A_CSV / QTLAB_OE21_M2B_CSV / QTLAB_PRIVATE_DATA_DIR)
.\.venv\Scripts\python.exe -m pytest python\tests\test_oe21_matched_study.py python\tests\test_oe30_chain_report.py -v
```

### 12. OE-40 / OE-70 portfolio risk engine & OE-31 single-expiry smile fitting (`RC5` + `OE-70`)

`RC5` adds multi-underlying portfolio risk evaluation and single-expiry smile fitting, and `OE-70` hardens smile binding and stress-curve reliability:

- **`OE-40` / `OE-70` (`docs/oe40_spec.md`, `docs/oe70_spec.md`, `docs/oe40_note.md`):** Multi-underlying book valuation, 35-scenario spot×vol stress grid, 1st/2nd-order Taylor P&L attribution residuals, immutable `BoundSmileSlice` binding (`oe40.book.v2`, `SmileBindingMismatchError`), no-clamping `w(k)` diagnostics (`--write-scenario-positions`), and `INV-1..6` invariants.
- **`OE-31` (`docs/oe31_spec.md`, `docs/oe31_note.md`):** Pure-NumPy single-expiry smile fitting (`FLAT`, `QTV`,
  Zeliade Raw `SVI` with strict Nelder–Mead budget & exact boundary optimality), held-out interior scoring, and
  de-Americanised `C^E(K)` arbitrage diagnostics.

```powershell
$env:PYTHONPATH = "$PWD\python"
$env:QTLAB_REQUIRE_REAL_PRICER = "1"
$env:QTLAB_PRICER_BIN = "$PWD\build\Release\bsm_pricer_cli.exe"
# Offline OE-40 sample book, OE-70 multi-slice fixture & OE-31 synthetic smile fixture
.\.venv\Scripts\python.exe -m qtlab_research.oe40_risk --book python\tests\fixtures\oe40_sample_book.json --out .\outputs\oe40_offline
.\.venv\Scripts\python.exe -m qtlab_research.oe40_risk --book python\tests\fixtures\oe70_multi_slice_book.json --smile-slices python\tests\fixtures\oe70_multi_slice_registry.json --write-scenario-positions --out .\outputs\oe70_offline
.\.venv\Scripts\python.exe -m qtlab_research.oe31_smile --offline-fixture --out .\outputs\oe31_offline
# Targeted OE-40 / OE-70 / OE-31 pytest checks (pure NumPy, zero scipy required)
.\.venv\Scripts\python.exe -m pytest python\tests\test_oe40_risk.py python\tests\test_oe70_reliability.py python\tests\test_oe31_smile.py -v
```

### 13. Run OE-60 integrated offline release demo (`RC6`)

`OE-60` provides a single bitwise-deterministic offline end-to-end demonstration across the full options-engine stack
with zero network calls, zero credentials, and zero paid market data (`data_provenance = "synthetic_offline_only"`):

```powershell
$env:PYTHONPATH = "$PWD\python"
$env:QTLAB_REQUIRE_REAL_PRICER = "1"
$env:QTLAB_PRICER_BIN = "$PWD\build\Release\bsm_pricer_cli.exe"
# Offline end-to-end demo (writes outputs\oe60_demo\demo_summary.json, demo_report.md, oe40_risk_table.md, oe31_offline_slice_registry.json)
.\.venv\Scripts\python.exe -B -m qtlab_research.oe60_release_demo --output-dir .\outputs\oe60_demo
# Optional separate summary of local cached empirical outputs (never mixed with offline demo)
.\.venv\Scripts\python.exe -B -m qtlab_research.oe60_release_demo --output-dir .\outputs\oe60_demo --compare-cache
# OE-60 offline release demo pytest suite
.\.venv\Scripts\python.exe -m pytest python\tests\test_oe60_release_demo.py -v
```

See [docs/oe60_release_report.md](docs/oe60_release_report.md) for the consolidated module ledger, mandatory
methodological disclosures, and intentional delta classification against the local rehearsal baseline.

### 14. Run OE-80 arbitrage-free multi-expiry surface engine & offline explorer (Local Branch `options-pricing/OE-80-multi-expiry-surface-and-stress`)

`OE-80` adds pure-NumPy arbitrage-free multi-expiry European surface calibration (`CNCS`, `SSVI`, `OE31_LINEARTOTALVAR`),
`oe40.book.v3` surface-bound portfolio stress testing (`INV-1..9`), a DEV/VAL benchmark & falsification harness, and a
100% self-contained offline HTML5 explorer (zero external URLs, `data_provenance = "synthetic_offline_only"`):

```powershell
$env:PYTHONPATH = "$PWD\python"
$env:QTLAB_REQUIRE_REAL_PRICER = "1"
$env:QTLAB_PRICER_BIN = "$PWD\build\Release\bsm_pricer_cli.exe"
# Calibrate, query, explain, or compute signed shared-variable LP book bounds
.\.venv\Scripts\python.exe -B -m qtlab_research.oe80_surface calibrate --bundle <quotes.json> --out .\outputs\oe80\surface.json --model CNCS
.\.venv\Scripts\python.exe -B -m qtlab_research.oe80_surface query --surface .\outputs\oe80\surface.json --strike 100 --T 0.25 --bounds --iv
.\.venv\Scripts\python.exe -B -m qtlab_research.oe80_surface explain --surface .\outputs\oe80\surface.json --strike 100 --T 0.25
.\.venv\Scripts\python.exe -B -m qtlab_research.oe80_surface portfolio --surface .\outputs\oe80\surface.json --holdings <holdings.json>
# Full offline DEV+VAL benchmark (F1..F6, tiny exact, non-unique wide, 14x35 scaling, 2-underlying portfolio stress, 5 traps)
.\.venv\Scripts\python.exe -B -m qtlab_research.oe80_surface benchmark --out .\outputs\oe80_bench --splits DEV,VAL
# Generate 100% offline HTML explorer (zero http/https URLs) from benchmark checkpoints
.\.venv\Scripts\python.exe -B -m qtlab_research.oe80_surface explorer --data-dir .\outputs\oe80_bench --out .\outputs\oe80_explorer
# OE-80 verification & portfolio stress pytest suites
.\.venv\Scripts\python.exe -B -m pytest python\tests\test_oe80_handchecks_and_validator.py python\tests\test_oe80_surface_and_portfolio.py -v
```

> **Branch status:** `OE-80` is implemented on local branch `options-pricing/OE-80-multi-expiry-surface-and-stress` (base `main` @ `83969e3`, local only — not pushed / no PR). See [docs/oe80_spec.md](docs/oe80_spec.md) and [docs/oe40_note.md](docs/oe40_note.md) §8.

### 15. Run OE-90 synthetic dynamic hedging study & offline explorer (Local Research Study)

`OE-90` evaluates forecast-free dynamic hedging policies (`BSM_OBSERVED_IV`, `SURFACE_SSVI_TOTAL_DELTA`,
`SURFACE_SSVI_STICKY_MONEYNESS`, `CNCS_KNOT_DIAGNOSTIC`, `DEV_MINVAR_SURFACE`, plus isolated `ORACLE_REFERENCE`) across
five synthetic regimes (`R1`–`R5`), single options and a 3-leg multi-tenor portfolio, transaction-cost sweeps, and
DEV-selected Whalley–Wilmott / fixed no-trade bands (`data_provenance = "synthetic_offline_only"`, zero `scipy`/`cvxpy`):

```powershell
$env:PYTHONPATH = "$PWD\python"
$env:OMP_NUM_THREADS = "2"; $env:OPENBLAS_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
# Smoke or full pre-registered DEV->VAL research run
.\.venv\Scripts\python.exe -B -m qtlab_research.oe90_experiment --config smoke --out .\outputs\oe90_experiment
# Deterministic single-path replay against frozen manifest.json
.\.venv\Scripts\python.exe -B -m qtlab_research.oe90_experiment replay --manifest .\outputs\oe90_experiment\manifest.json --path-id 0 --regime R3_HESTON_SV --policy SURFACE_SSVI_TOTAL_DELTA
# Generate 100% self-contained offline HTML5 explorer (zero http/https URLs)
.\.venv\Scripts\python.exe -B -m qtlab_research.oe90_explorer --data-dir .\outputs\oe90_experiment --out .\outputs\oe90_explorer
# OE-90 ledger, dynamics, validator, experiment & explorer pytest suites
.\.venv\Scripts\python.exe -B -m pytest python\tests\test_oe90_ledger_and_dynamics.py python\tests\test_oe90_hedging_and_explorer.py -v
```

> **Branch status:** `OE-90` is a local research study on `options-pricing/OE-90-dynamic-hedging` (local only — not pushed / no PR). See [docs/oe90_spec.md](docs/oe90_spec.md) and [docs/oe90_math_report.md](docs/oe90_math_report.md). All prior `OE-10`–`OE-80` methodological disclosures remain intact.

## Safety and scope notes

- `.env`, `data/raw/` and `outputs/` must never be committed; offline-fixture and `OE-60` demo results carry
  `source="offline_fixture"` / `data_provenance="synthetic_offline_only"` and must never be reported as market quotes
  or validated trading edge.
- Demo option prices are *theoretical scenario values* from historical volatility, not market quotes or implied vols.
- BSM assumes constant volatility/rates and lognormal dynamics; `main` + `RC6` completes the `M1/M1B–M1D`, `M2A`,
  `M2B`, and `OE-10..OE-60` release series (`OE-51` explicitly makes NO American MC simulation claim; `OE-21` is
  strictly exploratory with sealed §8 prospective protocol; `OE-31` is single-expiry only; `OE-50` retrospective call
  sensitivity is non-PIT). **`M2C` (SPY post-shock reversal) remains queued/backlog and is not started.**
