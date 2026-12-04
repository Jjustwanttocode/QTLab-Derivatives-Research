# QTLab-Derivatives-Research

Derivatives pricing & trading research: a C++17 Black-Scholes-Merton pricer (`options-pricing`) and a Python SPY
volatility study (`trading-research`), joined by a subprocess/JSON demo. See [ROADMAP.md](ROADMAP.md) and the
[M1 spec](docs/m1_spec.md) / [math reference](docs/m1_math_reference.md); empirical results are in the
[M1 study report](docs/m1_study_report.md).

## Milestone 1 features

| Area | What it does |
| :-- | :-- |
| `bsm_pricer_cli` (C++17) | European BSM call/put with continuous dividend yield; price, delta, gamma, vega (`per_0.01_vol`); exact `T==0` / `sigma==0` boundary semantics (`null` + warnings); strict JSON on stdout, exit `2` + `{"ok":false,...}` on bad input. |
| `qtlab_research.alpaca_client` | Alpaca Market Data v2 SPY `1Day` bars (`adjustment=all`, 2021-09-01..2026-02-28, paginated), `feed=sip` with automatic `iex` fallback on HTTP 403/entitlement errors, full provenance (feed, UTC->US/Eastern date convention, fetch time, min/max date, session count, duplicate/non-positive and missing-session diagnostics), raw cache under `data/raw/`, credentials read at runtime from `.env` and never printed. Deterministic **synthetic** offline fixture labelled `source="offline_fixture"`. |
| `qtlab_research.volatility_study` | Month-end (2022-01..2025-12, 48 dates) trailing 20d/60d volatility (log returns, sample std `ddof=1`, x sqrt(252)) vs. the subsequent 20-day realised volatility; paired eligibility; MAE in vol percentage points; annual 2022-2025 breakdown; CSV + JSON + PNG outputs. Strictly no look-ahead (bitwise regression test). |
| `qtlab_research.pricer_bridge` | Subprocess wrapper for `bsm_pricer_cli` with binary discovery, strict JSON parsing and descriptive errors. |
| `qtlab_research.demo_m1` | Prices an ATM 30-day call at the last forecast date using the 60d and 20d vol estimates ("Theoretical Scenario Values"), compares exact repricing with first-order Vega + Vomma convexity, and keeps realised-vol results in a separate "Retrospective Evaluation" section. |

## Repository map

```
CMakeLists.txt            C++17 build (library, bsm_pricer_cli, test_bsm)
cpp/                      include/qtlab/bsm.hpp, src/{bsm.cpp,bsm_cli.cpp}, tests/test_bsm.cpp
pyproject.toml            Python package `qtlab-research` (src layout: python/)
python/qtlab_research/    alpaca_client, volatility_study, pricer_bridge, demo_m1, nyse_calendar, fixtures/
python/tests/             pytest suite (unit, no-lookahead, stub-CLI demo, real-binary integration)
python/scripts/           make_offline_fixture.py (regenerates the synthetic fixture)
docs/                     m1_spec.md, m1_math_reference.md, m1_study_report.md
data/raw/                 cached Alpaca bars (git-ignored)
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

## Safety and scope notes

- `.env`, `data/raw/` and `outputs/` must never be committed; offline-fixture results are synthetic and must not be
  reported as SPY results.
- Demo option prices are *theoretical scenario values* from historical volatility, not market quotes or implied vols.
- BSM assumes constant volatility/rates and lognormal dynamics; volatility smiles and early exercise are later milestones.
