# OE-60 Consolidated Research Release Report (`OE-00`–`OE-60` / `RC1`–`RC6`)

- **Task:** `OE-60-BLD` + `OE-60-DOC-R1` (`bd3ba23`) + `RC6-BLD` (`shared/RC6-oe60-offline-demo-release`)
- **Original Sprint Audit Date:** 2026-12-27 | **RC6 Final Release Reconciliation:** 2026-12-28
- **Publication state:** **`RC1`–`RC6` MERGED ON `main`** (`RC1` PR #8 `5db560f`, `RC2` PR #9 `06dbcd4`, `RC3` PR #10 `97f74b6`, `RC4` PR #11 `d6dd556`, `RC5` PR #12 `1ef11c0`, `RC6` PR #13 `67a749e`); **`OE-70`** (durable smile-slice binding, curve diagnostics & `INV-6` reliability hardening; see §6 and [docs/oe70_spec.md](oe70_spec.md)) extends `OE-40` and `OE-60` on top of `67a749e`. The original local rehearsal branch `shared/OE-00-local-integration @ d886908` remains **local-only and unpublished** (never pushed). See §5, [docs/oe00_release_map.md](oe00_release_map.md), and [docs/release_replay_plan.md](release_replay_plan.md).

> [!NOTE]
> **Rehearsal Clean-Build Full-Suite Audit (`build/oe60-clean` on `d7ad4bc`, total duration `828.23s`; `REV-OE-60-DOM-R1` closed `pass` on `d886908`):**
> - **Toolchain & Build:** MSVC `19.52.37029.0` / CMake / Ninja Release `/W4 /fp:precise` -> **`31/31` targets built with 0 warnings** (`77.74s`, incl. `.workflow/scripts/verify-setup.ps1` -> `ALL WORKFLOW SETUP CHECKS PASSED`).
> - **Clean binary SHA-256s (`build/oe60-clean/`):**
>   - `bsm_pricer_cli.exe`: `7979C127E9846CB777518E9677150B0FAB057CFE20CAC48875B995329F583FE9`
>   - `test_oe20_benchmark.exe`: `4D102B3359F5E8E12540D7884F27855F24AC93B7AD0CFA6E00FAF25E5CCFAE05`
>   - `test_oe50_discrete_div.exe`: `8900FB4F047F90E325C4AF6F770B0D8387A7F5994E18A5D5C81857782BB67496`
>   - `oe51_mc_cli.exe`: `C5AE4EB1F57EE6874D2D0DCD24F1E08F8958BD1EB83BF3D5FC6D76AF2B6276DE`
> - **`ctest --test-dir build/oe60-clean --output-on-failure`:** **`8/8 passed (100%, 382.52s real / 387.15s total)`** — `test_bsm` (`1.51s`), `test_american` (`13.70s`), `test_iv` (`14.48s`), `test_cli_m2a` (`6.27s`), `test_oe10_diagnostics` (`245.76s`), `test_oe50_discrete_div` (`30.65s`), `test_oe51_mc` (`57.92s`), `test_oe20_benchmark` (`10.08s`).
> - **`pytest python/tests -q -ra` (`QTLAB_REQUIRE_REAL_PRICER=1`, all 4 clean binaries set):** **`431 passed in 413.73s (0 failed, 0 skipped)`**.
> - **Public release verification (`RC1`–`RC5`):** Every merged public release (`PR #8`–`PR #12`) additionally passed independent `REV-RC{1..5}-{IMPL,DOM}` exact-head reviews and GitHub Actions CI before squash-merge into `main`; `RC6` undergoes its own fresh clean-build, `ctest`, `pytest`, and `REV-RC6-{IMPL,DOM}` review on the exact `RC6` head.

---

## 1. Environment & Binary / CLI Contract

- **Toolchain:** Windows 11 (`x64`), MSVC (Visual Studio 18 Community, `/W4 /fp:precise`, Release `/O2`, verified **0 compiler warnings** across all C++17 targets), CMake + Ninja, CPython `3.12.10` (`numpy`, `pandas`, `pyarrow`, `matplotlib`, `pytest`; zero `scipy` dependency).
- **C++17 Targets (`CMakeLists.txt`):**
  - `bsm_pricer_cli` (links `qtlab_options`): legacy M1 European single-call CLI preserved byte-for-byte; M2A `--mode`/`--exercise`/`--steps`/`--market-price`/`--batch-stdin` NDJSON; `OE-11` non-blocking open-pipe `LineReader`; opt-in `OE-10` `--iv-diagnostics` / `"diagnostics":true`.
  - `test_oe20_benchmark` (links **only** `qtlab_fd_reference` + `Threads`, zero link dependency on `qtlab_options`): independent log-spot Crank–Nicolson + Rannacher + PSOR / Brennan–Schwartz FD reference (`oe20.fd.v1`) and `--ref-batch` driver.
  - `test_oe50_discrete_div` (links `qtlab_discrete_div` + `Threads`): opt-in event-aligned uniform-`S` discrete cash-dividend FD solver (`oe50.discdiv.v1`) and `--batch` driver.
  - `oe51_mc_cli` (links `qtlab_mc` + `Threads`): opt-in deterministic Monte Carlo CLI (`oe51.mc.v1`, European vanilla + discrete arithmetic Asian calls only; strict `RC3` flag/token parser and `uniform01_from_u64` endpoint guard; **explicitly rejects `exercise:"american"` with `"no American simulation"`**).
- **Single Offline End-to-End Demo Command (zero credentials, zero paid data, zero network):**
  ```powershell
  $env:PYTHONPATH = "$PWD\python"; $env:QTLAB_REQUIRE_REAL_PRICER = "1"
  $env:QTLAB_PRICER_BIN = "$PWD\build\Release\bsm_pricer_cli.exe"
  .\.venv\Scripts\python.exe -B -m qtlab_research.oe60_release_demo --output-dir outputs\oe60_demo
  ```
  All offline demo artifacts carry `data_provenance = "synthetic_offline_only"` and are strictly separated from local empirical cache summaries (optional `--compare-cache` writes separate `empirical_cache_summary.json` / `empirical_cache_report.md`).

---

## 2. Module-by-Module Verified Results & Independent Review Ledger (`OE-00`–`OE-60`)

All modules (`OE-00` through `OE-60`) were independently reviewed during the local rehearsal (`REV-OE-*`) and re-verified on each public release candidate (`REV-RC1..5-{IMPL,DOM}`, with `REV-RC6-*` verifying this final `RC6` head):

| Job | Rehearsal Commit(s) / Public PR | Independent Reviews | Key Verified Outcomes |
| :-- | :-- | :-- | :-- |
| **OE-00** | `3096a4e` *(rehearsal)* | `REV-OE-00-IMPL` (`pass_with_notes`), `REV-OE-00-DOM` (`pass_with_notes`) | Reconciled M2A (`c08d53c`) + M2B (`a51d3e8`) on never-pushed rehearsal branch; `266/266` baseline pytest + both offline fixtures pass. |
| **OE-11** | `e70e68f`, `ea65f1e` / **RC1 PR #8 (`5db560f`)** | `REV-OE-11-IMPL`, `REV-OE-11-DOM-R1`, `REV-RC1-IMPL/DOM`, `REV-RC1-PUB-IMPL/DOM` (`pass_with_notes`) | Fixed open-pipe `LineReader` blocking (`_read`/`read`), rejected swapped American/European replies, enforced true-integer steps & zero-tolerance lower bounds (`price < bsm`, `price < intrinsic`), added `PersistentPricerBridge` (~63× faster than process-per-call; `0` mismatches). |
| **OE-10** | `3f8b467`, `cbea38a`, `136efc1` / **RC1 PR #8 (`5db560f`)** | `REV-OE-10-IMPL/DOM`, `REV-RC1-IMPL/DOM`, `REV-RC1-PUB-IMPL/DOM` (`pass_with_notes`) | Opt-in `oe10.v1` flags named `K=108` put (`raw_iv = 1.13%`) as `unidentified` (6 flags); **0 / 1,416 false accepts** vs B0's `23` (`H-OE10` supported); `2,269 / 2,269` historical M2A legs `reliable` with bitwise legacy parity. **Disclosed untuned misses:** `T5` overall false-alarm rate `27.79%` (vs `10%` limit; `0/445` near-ATM; `79.6%` are `weak` with intervals) and `T8` quote-noise blind spot (`36` American false accepts, worst `0.1212` on deep-ITM `K=115` put). |
| **OE-20** | `ef5d813`, `088c54d` / **RC3 PR #10 (`97f74b6`)** | `REV-OE-20-IMPL-R1` (`pass`), `REV-OE-20-DOM-R1` (`pass_with_notes`), `REV-RC3-IMPL/DOM` (`pass_with_notes`) | Independent FD solver (`104/104` C++ checks, `0` `/W4` warnings, `.gitattributes` LF pin for QuantLib `d3c77695`, `6/6` pytest, `0` `unstable_lcp` after R1 per-node floor; `Q4a/Q4b/Q8/Q12` reclassified non-gating `QdPlusAmericanEngine` approximations while `Q1–Q3, Q5–Q7, Q9, Q10` remain strictly gating). **`H-OE20-1..4` ALL SUPPORTED:** `1,044/1,044` (`100%`) stable `R1/R2/R5` pass `N=500` budget (`95` unstable excluded); `R1` medians strictly decrease with `N`; `K=108` `V_R = 8.0` exact with `P_500 - V_R == cv_shift` bitwise (`R3` Spearman `rho = +0.8513`); `295/300` stable ZDC match BSM. |
| **OE-21** | `9029b6b`, `4d6d6cc`, `3d24f20` / **RC4 PR #11 (`d6dd556`)** | `REV-OE-21-IMPL/DOM-R1`, `REV-RC4-IMPL/DOM` (`pass_with_notes`) | **Exploratory (`exploratory = true`, `promotion_of_097_authorized = false`):** `2,269/2,269` strict 6-key join (`0.0` delta), all 4 §7 anchors (`<= 1.78e-15`), `d^-` causality audit pass. On `combined_15` (`955` paired weeks, `L=6`): `V_E = -7.247`, `V_A = -7.212`, `X60 = +0.073`, `X97 = +0.109`, **`INT = +0.0354 bps`** (`[-0.0368, +0.1155]`, `p = 0.359`; all 14 LOSO CIs span 0). Runtime-verified §8 seal SHA-256 `feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88` (`status = pending_data`). |
| **OE-30** | `3f9f715`, `4d6d6cc`, `3b84919` / **RC4 PR #11 (`d6dd556`)** | `REV-OE-30-IMPL` (`pass_with_notes`), `REV-OE-30-DOM-R1` (`pass`), `REV-RC4-IMPL/DOM` (`pass_with_notes`) | Exact §3 census (`mismatches: {}`): `63,362 = 45,185 retained + 18,177 excluded` (`45,062 reliable`, `123 weak`, `421` `BELOW/AT_LOWER_BOUND`, `0` `unidentified`; `37,022` valid bid/ask IV bands, median `1.6714` vol pts). Feasibility (`1,629` slices): **`969` feasible / `535` thin / `125` empty** (`737/1,187 = 62.09%` dates; `MSTR` `no_data`; unknown timestamps/sizes preserved; 6 vendor columns unused). `RC4` added offline `enforce_census=True` pass/fail tests and opt-in env-var hygiene. |
| **OE-31** | `fcfb5a7`, `3b84919`, `1d204dc` / **RC5 PR #12 (`1ef11c0`)** | `REV-OE-31-IMPL/DOM`, `REV-RC5-IMPL/DOM` (`pass_with_notes`) | **Prior-date disclosure (`dates_previously_inspected = true`):** `969` feasible / `535` thin (`FLAT`-only) / `125` empty. **`H-OE31-1` SUPPORTED:** equal-stock `QTV - FLAT = -5.328 bps` (`L=6` CI `[-6.435, -4.355]`, `p = 1e-4`, invariant across `L in {2,4,6,8,12}`, beats `FLAT` on `14/14` stocks) with **0 QTV butterfly failures**. Matched `SVI - QTV = +0.035 bps` (`p = 0.612`, null; `fcfb5a7` snapshot: `41/969` SVI fit failures = `39` butterfly + `2` `w<=0`). Observed (`422` mid / `40` robust) vs fitted (`FLAT=0`, `QTV=10` [`2`L/`5`R/`3`B], `SVI=222 = 39 dense-grid g < -1e-10 + 183 SVI-OK wing-mono` [`133`L/`50`R] across `967` evaluated curves + `2` pre-failed `w_nonpositive` slices = `224` affected) arbitrage strictly separated; `23` PNGs saved. **`RC5` (`8645c0c` / `1ef11c0`) solver hardening note:** pure-NumPy strict `_nelder_mead_2d` budget + exact `_zeliade_inner_solve` closed-form `alpha*` & 1-D `rho` profile additionally recovers `MSFT_2025-05-21_2025-06-20` from `w_nonpositive` to `ok=True` (`min_w = 0.001329`, `min_g = 0.1360`), while `NVDA_2025-02-26_2025-03-28` remains `w_nonpositive` and `FLAT`/`QTV` (`H-OE31-1 = -5.328 bps`) are unaffected. |
| **OE-40** | `708a3cc`, `fcfb5a7`, `3b84919` / **RC5 PR #12 (`1ef11c0`)** | `REV-OE-40-IMPL/DOM`, `REV-RC5-IMPL/DOM` (`pass_with_notes`) | Multi-underlying portfolio engine enforcing strict underlying-separated share exposures, null propagation, 35-scenario spot×vol grid with Taylor residuals, `INV-1..5` invariants (`all_passed`), and opt-in `--smile-slices` mark hook (`sticky_strike` default + `sticky_moneyness`; `SmileHookDisabledError` when registry omitted). |
| **OE-50** | `93de077`, `deeb798`, `40cee45`, `1d204dc` / **RC3 PR #10 (`97f74b6`)** | `REV-OE-50-IMPL-R1/DOM-R1`, `REV-RC3-IMPL/DOM` (`pass_with_notes`) | Event-aligned discrete cash-dividend FD solver (`72/72` C++ checks, `6/6` pytest, `0` `/W4` warnings). `R1–R10` pass (`504/504` active synthetic cases pass strict upwind `m_matrix_ok` and `R7` `min lb_e = -8.740e-9 >= -1e-8`; `max lcp/scale = 9.467e-11`); **`H-OE50-1` SUPPORTED** (`6/6`). Retrospective non-PIT call sensitivity (`227` `combined_15`, `36` `SPY`) carries mandatory §8 warning header (`retrospective=true, exploratory=true`). |
| **OE-51** | `51f652c`, `3b84919` / **RC3 PR #10 (`97f74b6`)** | `REV-OE-51-IMPL/DOM`, `REV-RC3-IMPL/DOM` (`pass_with_notes`) | Deterministic `mt19937_64` + open-interval `uniform01_from_u64` (`RC3` upper-endpoint guard) + AS241 (`1.11e-16`) + SplitMix64/Weyl (`OE51-E1`, `0/1,715` collisions) MC engine with strict `RC3` CLI/batch validation (`T1` bitwise 1-vs-8 threads unchanged, `T3` `47..50/50`, `T8` `44..49/50`, `T4` untuned single-seed disclosure `17/18` Euro & `22/24` Asian + orthogonal 10-seed RMS-SE `-0.4938/-0.4975/-0.4924`). **`H-OE51-1` (`eff = 8.53–9.44 >= 2.0`) & `H-OE51-2` (`VRF = 882.17 >= 10`) SUPPORTED.** **Explicit non-claim: NO American MC simulation (`T10`).** |
| **OE-60** | `d7ad4bc`, `bd3ba23` (`d886908`) / **RC6 (`shared/RC6-oe60-offline-demo-release`)** | `REV-OE-60-IMPL` (`pass_with_notes`, 0 defects), `REV-OE-60-DOM-R1` (`pass`, closed on `d886908`); `RC6` exact-head review tracked under `REV-RC6-*` | Single offline end-to-end release demo (`data_provenance = "synthetic_offline_only"`, bitwise deterministic across runs, separate `--compare-cache`), clean-build full-suite audit (`0` warnings, `8/8` CTest, `431/431` pytest), doc polish & final consolidated release report. |

---

## 3. Mandatory Methodological Disclosures & Non-Claims

1. **`OE-10` untuned operating point (`T5` & `T8`):** Pre-registered `T5` overall false-alarm rate (`27.79% > 10%`; `0/445` near-ATM) and `T8` quote-noise false-accept blind spot on deep-ITM low-vol puts (`36` American false accepts, worst `0.1212` on `K=115` put) are disclosed without post-hoc threshold tuning (`weak` carries `iv_interval`, `unidentified` abstains); any operating-point change requires a new pre-registered grid.
2. **Continuous dividend-yield ($q$) assumption:** M1/M2A/M2B/OE-10/OE-20/OE-21/OE-30/OE-31/OE-40/OE-51 model dividends via continuous trailing yield $q$ (with `OE-50` providing an opt-in event-aligned discrete cash-dividend FD solver separately). Continuous $q$ under-states call EEP when an ex-date falls inside the option's life and over-states it otherwise.
3. **`OE-21` strictly exploratory & sealed prospective status:** All `2024–2025` results carry `exploratory = true` and `promotion_of_097_authorized = false`. Confirmatory testing of `EWMA(0.97)` is sealed in `docs/oe21_spec.md` §8 (LF UTF-8 SHA-256 `feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88`, `status = "pending_data"`).
4. **`OE-31` prior-date inspection, single-expiry scope & wing hazard:** Off-ATM strikes were first used in `OE-31`, but the `2024–2025` dates were previously inspected (`dates_previously_inspected = true`). The archive contains at most 2 expiries per ticker-date, so `OE-31` is strictly single-expiry (no full term-structure surface claim). Wing extrapolation outside $[k_{\min}, k_{\max}]$ can violate butterfly/monotonicity bounds (`SVI` `222` = `39` dense-grid $g<-10^{-10}$ + `183` `SVI-OK` wing-mono across `967` evaluated + `2` pre-failed `w_nonpositive` -> `224` affected on the `fcfb5a7` snapshot; `RC5` `8645c0c` hardened solver additionally recovers `MSFT_2025-05-21_2025-06-20` to `ok=True`, `min_w = 0.001329`, `min_g = 0.1360`).
5. **`OE-50` mandatory non-PIT warning (`deeb798` / `40cee45`):** *"Ex-dates and amounts are taken from the cache after the fact; announcement timing is unverified; not a point-in-time result."* All empirical rows carry `retrospective = true, exploratory = true`.
6. **`OE-51` explicit non-claim (`T10`) & `RC3` hardening:** OE-51 supports European vanilla and discretely sampled arithmetic Asian fixed-strike calls under constant-parameter GBM only (with `RC3` strict CLI/batch validation and `uniform01_from_u64` upper-endpoint guard). **It makes NO American Monte Carlo simulation claim** and explicitly rejects `exercise:"american"` (`T10`).
7. **Data gaps & research-only framing:** `MSTR` has `0` cached option rows (`no_data` across M1D–OE-31); historical EOD option caches lack quote timestamps (`last_quote_time = "unknown"`) and DoltHub equity legs lack quote sizes (`quote_size = "unknown"`). Theoretical / offline scenario values (`data_provenance = "synthetic_offline_only"`) are **never** executable market quotes, and empirical pricing-gap results are **never** a validated trading edge.

---

## 4. Residual Limitations

- **Coverage gaps:** `MSTR` has `0` cached option rows (`no_data` across M1D–OE-31); consumer staples / healthcare chains (`JNJ 6`, `PG 8`, `KO 16` feasible slices) are sparse for smile fitting.
- **High-vol / small-$\sigma\sqrt{T}$ FD grid resolution:** `98/1,800` OE-20 grid points (`59` `e_ref_exceeds_quarter_budget` at `L3=800`, `0` `unstable_lcp`) and `115/720` OE-50 synthetic / `93/227` `combined_15` retrospective points carry `reference_unstable` flags rather than masked errors.
- **Model scope:** Constant-parameter GBM throughout (no stochastic volatility, jumps, or term-structure calendar surfaces); `OE-50` discrete dividends are deterministic cash amounts.
- **Cross-compiler MC replay:** `OE-51` bit-identical replay is guaranteed per compiled binary across runs and thread counts (`T1`), not across distinct compilers/libm implementations.

---

## 5. Public Release Series (`RC1`–`RC6`) & Intentional Delta Classification vs. `d886908`

The local rehearsal branch `shared/OE-00-local-integration @ d886908` was **never pushed** and remains preserved locally for archival provenance. Clean release candidates were replayed sequentially onto `main` (`7c39619`) with fresh builds, CI, independent `REV-RC*` reviews, and GitHub no-reply commit identity:

| Release | Branch | PR | `main` Squash Commit | Scope |
| :-- | :-- | :-: | :-- | :-- |
| **`RC1`** | `shared/RC1-PUB-m2a-oe11-oe10` | **PR #8** | `5db560f` (**MERGED**) | `M2A + OE-11 + OE-10` + root `.gitattributes` (`*.pdf binary`) |
| **`RC2`** | `trading-research/RC2-m2b-ewma-volatility` | **PR #9** | `06dbcd4` (**MERGED**) | `M2B` causal EWMA volatility study (Track 1 + Track 2) |
| **`RC3`** | `options-pricing/RC3-oe20-oe50-oe51-solvers` | **PR #10** | `97f74b6` (**MERGED**) | `OE-20 + OE-50 + OE-51` solvers + `OE-51` CLI / `uniform01_from_u64` hardening |
| **`RC4`** | `trading-research/RC4-oe21-oe30-exercise-chains` | **PR #11** | `d6dd556` (**MERGED**) | `OE-21 + OE-30` studies + opt-in env-var hygiene & offline `enforce_census=True` tests |
| **`RC5`** | `shared/RC5-oe40-oe31-risk-smile` | **PR #12** | `1ef11c0` (**MERGED**) | `OE-40 + OE-31` risk/smile + §7 hook (once) + pure-NumPy solver hardening |
| **`RC6`** | `shared/RC6-oe60-offline-demo-release` | **PR #13** | `67a749e` (**MERGED**) | `OE-60` offline end-to-end release demo & final consolidated documentation |

### RC1–RC6 Intentional Delta Classification vs. `d886908` (All Non-`.workflow/` Files)

Comparing the `RC6` tree against the local rehearsal head `d886908` (`git diff --name-status d886908 HEAD -- ':!.workflow'`) yields **26 intentionally changed/added files** and **zero unintended omissions or duplicates**:

| Release | File(s) | Status vs `d886908` | Intentional Classification |
| :-- | :-- | :-: | :-- |
| **RC1** | `.gitattributes` | `M` | Added `*.pdf binary` in `RC1-PUB` and preserved `tests/fixtures/oe20/** -text` in `RC3` so PDFs and pinned QuantLib fixtures never suffer CRLF corruption. |
| **RC1–RC6** | `docs/release_replay_plan.md` | `A` | New release replay plan documenting exact `RC1`–`RC6` dependency order, scratch byte-parity verification, and carried-forward note resolutions. |
| **RC1** | `docs/oe10_spec.md`, `docs/oe10_iv_quality_note.md`, `docs/oe11_batch_benchmark.md` | `M` | Added dated `RC1` provenance notes and clean bottom footnote placement while preserving all `2026-12-27` frozen specs, measurements, and `bd3ba23` fixes. |
| **RC2** | `docs/m2b_study_report.md` | `M` | Scrubbed personal absolute local paths in reproduction command block to repo-relative paths (+ PDF p. 7 archival note); all numbers/methodology unchanged. |
| **RC2** | `python/tests/test_m2b_ewma_study.py` | `M` | Enforced `pytest.fail` instead of `pytest.skip` when `QTLAB_REQUIRE_REAL_PRICER=1` and `bsm_pricer_cli` is missing. |
| **RC3** | `cpp/include/qtlab/mc.hpp`, `cpp/src/mc.cpp`, `cpp/tests/test_oe51_mc.cpp` | `M` | Resolved carried-forward `OE-51` note: exposed `uniform01_from_u64` clamping `u >= 1.0` to `std::nextafter(1.0, 0.0)`, updated stale `OE51-E1` header comment, added endpoint unit test (`T1` hashes unchanged). |
| **RC3** | `cpp/src/oe51_mc_cli.cpp` | `M` | Resolved carried-forward `OE-51` note: strict CLI flag whitelist, duplicate/missing-value/mixed-`--batch-stdin` rejection, strict full-token numeric parsers, and 17-token batch validation with live-pipe recovery. |
| **RC3** | `python/qtlab_research/oe51_mc_study.py` | `M` | Added `QTLAB_PRICER_BIN` sibling directory discovery fallback to `find_mc_cli()`. |
| **RC3** | `python/tests/test_oe20_benchmark.py`, `python/tests/test_oe50_discrete_div.py`, `python/tests/test_oe51_mc.py` | `M` | Enforced `pytest.fail` under `QTLAB_REQUIRE_REAL_PRICER=1` when drivers/CLI are absent, and added `test_cli_strict_parsing_and_batch_recovery` regression tests. |
| **RC3** | `docs/oe51_note.md` | `M` | Appended dated §7 `RC3` hardening note documenting `uniform01_from_u64` and strict `oe51_mc_cli` validation. |
| **RC4** | `python/tests/test_oe21_matched_study.py`, `python/tests/test_oe30_chain_report.py` | `M` | Scrubbed hardcoded developer-local cache paths to opt-in env vars (`QTLAB_OE21_M2A_CSV`, `QTLAB_OE21_M2B_CSV`, `QTLAB_PRIVATE_DATA_DIR`) and added deterministic offline `enforce_census=True` pass/fail tests. |
| **RC5** | `python/qtlab_research/oe31_smile.py`, `python/tests/test_oe31_smile.py` | `M` | Resolved carried-forward `OE-31` notes (pure NumPy, zero `scipy`): strict `_nelder_mead_2d` eval budget (`<= max_evals`), exact closed-form `_opt_alpha` + 65-point 1-D `rho` profile & golden-section refinement in `_zeliade_inner_solve`, plus 3 pure-NumPy KKT/budget/boundary regression tests. |
| **RC5** | `docs/oe31_note.md`, `docs/oe40_note.md` | `M` | Appended dated §6 `RC5` solver-hardening note to `docs/oe31_note.md`; minor grammar/test-count polish in `docs/oe40_note.md` §6 smile-hook addendum. |
| **RC6** | `README.md`, `ROADMAP.md`, `docs/oe00_release_map.md`, `docs/oe60_release_report.md` | `M` | Reconciled full `RC1`–`RC5` merged history, closed `REV-OE-60-DOM-R1`, `OE-60` offline demo documentation, and this intentional delta audit table. |

---

## 6. Post-RC6 Update Note (`OE-70` Reliability Hardening — Base `67a749e`)

All historical `RC1`–`RC6` rehearsal and merged numbers in §§1–5 above are preserved verbatim. Following the merge of `RC6` (`67a749e`, PR #13), **`OE-70`** ([docs/oe70_spec.md](oe70_spec.md), [docs/oe40_note.md](oe40_note.md) §7) hardens `qtlab_research.oe40_risk` and `qtlab_research.oe60_release_demo` with zero changes to C++ binaries or `oe31_smile.py`:

- **Durable smile binding (`BoundSmileSlice` & `oe40.book.v2`):** Eliminates silent `sticky_moneyness` -> `sticky_strike` fallback when `smile_slices` is omitted downstream, enforces immutable `MappingProxyType` snapshots with deterministic SHA-256 digests, validates underlying/date/maturity/market/forward/QTV/SVI invariants at bind time, and rejects mutated external registries or forged `BookSpec` objects via `SmileBindingMismatchError` before any pricer call.
- **No-clamping curve diagnostics & `INV-6`:** Evaluates raw total variance `w(k)` without `max(w, 1e-12)` clamping (`w(k) <= 0` -> `unusable_model_input`, `exact_pnl_usd = None`, `scenario_status = "incomplete"`), surfaces base/shocked extrapolation and thin-slice flags/IDs across `positions`, `risk_table`, `scenarios`, `scenario_positions` (opt-in CSV via `--write-scenario-positions`), and Markdown warning blocks, and adds `INV-6` (`_check_inv6_model_binding`) + `curve_status_summary`.
- **`OE-60` demo reporting:** `demo_summary.json` preserves all existing keys verbatim and adds OE-70 curve-reliability and `INV-6` fields under `oe40_portfolio_risk` (`base_curve_status`, `valuation_date_verified`, `n_base_smile_extrapolated`, `n_shocked_smile_extrapolated_scenarios`, `shocked_extrapolated_position_ids`, `model_binding_verified`, `invariants.INV-6`, and extreme scenario `scenario_status` / `flags` / affected counts), surfaced in `demo_report.md`.

---

## 7. Post-OE-70 Update Note (`OE-80` Arbitrage-Free Multi-Expiry Surface & Portfolio Stress — Local Branch `options-pricing/OE-80-multi-expiry-surface-and-stress`)

All historical `RC1`–`RC6` and `OE-70` numbers in §§1–6 above are preserved verbatim. Following the merge of `OE-70` (`83969e3`), **`OE-80`** ([docs/oe80_spec.md](oe80_spec.md), [docs/oe40_note.md](oe40_note.md) §8) adds a pure-NumPy arbitrage-free multi-expiry European option surface engine (`oe80_lp_qp`, `oe80_surface`, `oe80_validator`, `oe80_fixtures`, `oe80_benchmark`, `oe80_explorer`) and opt-in `oe40.book.v3` surface stress integration (`BoundSurface`, `INV-7..9`, shared-variable book LP bounds, and self-contained offline HTML explorer) with zero changes to C++ binaries or `oe31_smile.py`. This workstream currently resides on local branch `options-pricing/OE-80-multi-expiry-surface-and-stress` (not pushed / no PR).
