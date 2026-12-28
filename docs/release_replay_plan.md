# QTLab Release Replay Plan (`RC1` & Subsequent Releases)

- **Date:** 2026-12-28
- **Merged releases on `main`:**
  - **`RC1`:** `shared/RC1-PUB-m2a-oe11-oe10` (`M1/M1B-M1D + M2A + OE-11 + OE-10` + root `.gitattributes` `*.pdf binary`) **MERGED** via squash into `main` at **`5db560f`** (PR #8).
  - **`RC2`:** `trading-research/RC2-m2b-ewma-volatility` (`M2B` causal EWMA volatility study) **MERGED** via squash into `main` at **`06dbcd4`** (PR #9).
  - **`RC3`:** `options-pricing/RC3-oe20-oe50-oe51-solvers` (`OE-20 + OE-50 + OE-51` FD, discrete cash dividends, deterministic MC + `OE-51` CLI / `uniform01_from_u64` hardening) **MERGED** via squash into `main` at **`97f74b6`** (PR #10).
  - **`RC4`:** `trading-research/RC4-oe21-oe30-exercise-chains` (`OE-21` exploratory matched 2×2 study + `OE-30` offline chain eligibility report, opt-in env-var hygiene & offline `enforce_census=True` tests) **MERGED** via squash into `main` at **`d6dd556`** (PR #11).
  - **`RC5`:** `shared/RC5-oe40-oe31-risk-smile` (`OE-40` portfolio risk core + `OE-31` single-expiry smile fitting & §7 smile-mark hook + pure-NumPy solver hardening) **MERGED** via squash into `main` at **`1ef11c0`** (PR #12).
- **Active final release candidate (`RC6`):** `shared/RC6-oe60-offline-demo-release` (`OE-60` offline end-to-end release demo & final consolidated release documentation onto `main` @ `1ef11c0`).
- **Publication state:** `RC1`–`RC5` (PR #8–#12) merged on `main`; `RC6` completes the `OE-00`–`OE-60` release series (original rehearsal `shared/OE-00-local-integration @ d886908` remains local-only and never pushed).

---

## 1. Corrected Source Replay Dependency Order

The local rehearsal branch `shared/OE-00-local-integration` (final rehearsal head `d886908`) is **never pushed**. Clean release candidates are replayed sequentially onto `main` (`7c39619`) in the verified dependency order below:

| Release Stage | Scope | Source Commits / Replay Order | Dependency & Publication Notes |
| :-- | :-- | :-- | :-- |
| **1. First Candidate (`RC1`)** | `M2A + OE-11 + OE-10` | `c08d53c` (full M2A from `main@7c39619`) → `e70e68f` → `3f8b467` → `cbea38a` → `ea65f1e` (+ focused RC1 docs commit & root `.gitattributes`) | **MERGED on `main` (`5db560f`, PR #8).** Clean publication branch `shared/RC1-PUB-m2a-oe11-oe10` replayed reviewed `d39849a` with GitHub no-reply author & committer identity and root `.gitattributes` (`*.pdf binary`). |
| **2. `M2B` (`RC2`)** | Causal EWMA volatility study | `a51d3e8` (full M2B from `main@7c39619`, ported onto `main@5db560f`) | **MERGED on `main` (`06dbcd4`, PR #9).** Reconciled `README.md`, `ROADMAP.md`, and `docs/release_replay_plan.md` cleanly on top of merged `RC1` (`5db560f`), scrubbed local paths in `docs/m2b_study_report.md`, and enforced `pytest.fail` under `QTLAB_REQUIRE_REAL_PRICER=1`. |
| **3. FD, Dividends & MC (`RC3`: `OE-20` + `OE-50` + `OE-51`)** | Independent FD reference, discrete cash-dividend FD solver, European/Asian MC engine | `ef5d813` → `93de077` → `51f652c` → `088c54d` → `40cee45` (+ RC3 `OE-51` hardening & docs commit) | **MERGED on `main` (`97f74b6`, PR #10; branch `options-pricing/RC3-oe20-oe50-oe51-solvers`).** Preserved exact `CMakeLists.txt` dependency order (`088c54d` after `93de077` + `51f652c`), appended `tests/fixtures/oe20/** -text` to root `.gitattributes` (preserving `*.pdf binary`), resolved carried-forward `OE-51` CLI & `uniform01_from_u64` notes, and enforced `pytest.fail` under `QTLAB_REQUIRE_REAL_PRICER=1`. |
| **4. Exercise Study (`RC4`: `OE-21`)** | Matched 2×2 `{Euro, Amer} × {RV60, EWMA(0.97)}` exploratory reanalysis | `9029b6b` → `3d24f20` (+ RC4 hygiene & docs commit) | **MERGED on `main` (`d6dd556`, PR #11; branch `trading-research/RC4-oe21-oe30-exercise-chains`).** Hardcoded local cache paths scrubbed to opt-in env vars (`QTLAB_OE21_M2A_CSV`, `QTLAB_OE21_M2B_CSV`, `QTLAB_PRIVATE_DATA_DIR`); exploratory framing & UTF-8 LF §8 seal preserved. |
| **5. Chain Eligibility (`RC4`: `OE-30`)** | 11-stage option-chain eligibility census & held-out strike feasibility | `3f9f715` (+ RC4 hygiene & docs commit) | **MERGED on `main` (`d6dd556`, PR #11; branch `trading-research/RC4-oe21-oe30-exercise-chains`).** Hardcoded local cache path scrubbed to opt-in `QTLAB_PRIVATE_DATA_DIR`; deterministic offline `enforce_census=True` tests added. |
| **6. Portfolio Risk Core (`RC5`: `OE-40`)** | Multi-underlying portfolio risk engine, stress grid, Taylor residuals & `INV-1..5` | `708a3cc` (landed before `fcfb5a7`) | **MERGED on `main` (`1ef11c0`, PR #12; branch `shared/RC5-oe40-oe31-risk-smile`).** Landed before `OE-31` (`fcfb5a7`) so the §7 smile-mark hook applied cleanly once. |
| **7. Smile & Risk Hook (`RC5`: `OE-31` + `OE-40` §7)** | Single-expiry smile fitting (`FLAT`, `QTV`, `SVI`), arbitrage audit & opt-in smile-mark hook | `fcfb5a7` (+ RC5 solver-hardening & docs commit) | **MERGED on `main` (`1ef11c0`, PR #12; branch `shared/RC5-oe40-oe31-risk-smile`).** Resolved carried-forward `_nelder_mead_2d` eval budget & `_zeliade_inner_solve` boundary optimality notes (pure NumPy, zero `scipy`) with KKT tests. |
| **8. Offline Demo & Final Release Docs (`RC6`: `OE-60`)** | Single offline end-to-end demo & consolidated release report | `d7ad4bc` + `bd3ba23` (`REV-OE-60-DOM-R1` closed `pass` on `d886908`) + `RC6` reconciliation | **Active final release candidate (`shared/RC6-oe60-offline-demo-release`).** Adds `oe60_release_demo.py`, reconciles `README.md` / `ROADMAP.md` / `docs/oe00_release_map.md` / `docs/oe60_release_report.md`, and documents the complete `RC1`–`RC6` intentional delta classification vs. `d886908`. |

---

## 2. Scratch Replay Baseline Verification

Starting from `main` (`7c39619`), replaying the sequence in §1 in an isolated scratch verification matched **all 92 files** under `cpp/`, `python/`, `CMakeLists.txt`, `.gitattributes`, and `pyproject.toml` at `d886908` **byte for byte** (excluding documentation files and `.workflow/` state).

- Milestone entries (`c08d53c` for M2A, `a51d3e8` for M2B) represent the **full milestone history from `main`**, not blind single-commit cherry-picks of mixed-purpose commits.
- Every subsequent release candidate must undergo its own fresh clean Release build, `ctest`, `pytest`, independent exact-head review (`REV-RC*`), and explicit user approval on the exact PR revision prior to merge.

---

## 3. Carried-Forward Reviewer Notes (ALL RESOLVED ACROSS `RC3` & `RC5`)

1. **`OE-51` Monte Carlo Engine (Stage 3 — RESOLVED IN `RC3`, merged PR #10):**
   - `cpp/src/oe51_mc_cli.cpp`: resolved via strict CLI flag whitelist, duplicate/missing-value/mixed-`--batch-stdin` rejection, and strict full-token numeric parsers (`parse_u64_strict`, `parse_int_strict`, `parse_double_strict`) in both single-shot and `--batch-stdin` modes.
   - `cpp/src/mc.cpp`: resolved via `uniform01_from_u64` clamping `u >= 1.0` to `std::nextafter(1.0, 0.0)` so draws stay strictly in `(0, 1)` with unchanged `T1` hashes.
2. **`OE-31` Single-Expiry Smile Fitting (Stage 7 — RESOLVED IN `RC5`, merged PR #12):**
   - `python/qtlab_research/oe31_smile.py`: resolved `_nelder_mead_2d` eval budget overshoot (`actual_calls == reported_evals <= max_evals` for all `max_evals >= 1`, `ValueError` for `<= 0`) and hardened `_zeliade_inner_solve` with closed-form `_opt_alpha` on all clamped faces/vertices plus 65-point 1-D `rho` profile scan and golden-section refinement (`1e-13`) on both cone-boundary and general-ray objectives (pure NumPy, zero `scipy`).
