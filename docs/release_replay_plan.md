# QTLab Release Replay Plan (`RC1` & Subsequent Releases)

- **Date:** 2026-12-28
- **Merged `RC1`:** `shared/RC1-PUB-m2a-oe11-oe10` (`M1/M1B-M1D + M2A + OE-11 + OE-10` + root `.gitattributes` `*.pdf binary`) **MERGED** via squash into `main` at **`5db560f`** (PR #8).
- **Active release candidate (`RC2`):** `trading-research/RC2-m2b-ewma-volatility` (`M2B` causal EWMA volatility study replayed from `7c39619..a51d3e8` onto `main` @ `5db560f`).
- **Publication state:** `RC1` merged on `main` (`5db560f`, PR #8); `RC2` in release-candidate verification prior to PR/CI/merge. Subsequent stages (`OE-20..OE-60`) remain local-only until their candidate branches are prepared and reviewed.

---

## 1. Corrected Source Replay Dependency Order

The local rehearsal branch `shared/OE-00-local-integration` (final rehearsal head `d886908`) is **never pushed**. Clean release candidates are replayed sequentially onto `main` (`7c39619`) in the verified dependency order below:

| Release Stage | Scope | Source Commits / Replay Order | Dependency & Publication Notes |
| :-- | :-- | :-- | :-- |
| **1. First Candidate (`RC1`)** | `M2A + OE-11 + OE-10` | `c08d53c` (full M2A from `main@7c39619`) → `e70e68f` → `3f8b467` → `cbea38a` → `ea65f1e` (+ focused RC1 docs commit & root `.gitattributes`) | **MERGED on `main` (`5db560f`, PR #8).** Clean publication branch `shared/RC1-PUB-m2a-oe11-oe10` replayed reviewed `d39849a` with GitHub no-reply author & committer identity and root `.gitattributes` (`*.pdf binary`). |
| **2. `M2B` (`RC2`)** | Causal EWMA volatility study | `a51d3e8` (full M2B from `main@7c39619`, ported onto `main@5db560f`) | **Active release candidate (`trading-research/RC2-m2b-ewma-volatility`).** Reconciles `README.md`, `ROADMAP.md`, and `docs/release_replay_plan.md` cleanly on top of merged `RC1` (`5db560f`), scrubs local paths in `docs/m2b_study_report.md`, and enforces `pytest.fail` under `QTLAB_REQUIRE_REAL_PRICER=1`. |
| **3. FD, Dividends & MC (`OE-20` + `OE-50` + `OE-51`)** | Independent FD reference, discrete cash-dividend FD solver, European/Asian MC engine | `ef5d813` → `93de077` → `51f652c` → `088c54d` → `40cee45` | **Not in RC1. Ordering warning:** `088c54d` (`OE-20-CORR-R1`) edits a `CMakeLists.txt` target list that already includes `OE-50` (`93de077`) and `OE-51` (`51f652c`). Direct application immediately after `ef5d813` failed; either group these dependent changes in the exact order shown above or deliberately port `088c54d` to the earlier `CMakeLists.txt` base and retest. **`.gitattributes` note:** Stage 3 (`OE-20`) **appends** `tests/fixtures/oe20/** -text` to the existing root `.gitattributes` introduced in `RC1-PUB` (preserving `*.pdf binary`). |
| **4. Exercise Study (`OE-21`)** | Matched 2×2 `{Euro, Amer} × {RV60, EWMA(0.97)}` exploratory reanalysis | `9029b6b` → `3d24f20` | **Not in RC1. Pre-publication hygiene:** scrub developer-local cache fallback paths in `python/tests/test_oe21_matched_study.py` before publication. |
| **5. Chain Eligibility (`OE-30`)** | 11-stage option-chain eligibility census & held-out strike feasibility | `3f9f715` | **Not in RC1. Pre-publication hygiene:** scrub developer-local cache fallback path in `python/tests/test_oe30_chain_report.py` before publication. |
| **6. Portfolio Risk Core (`OE-40`)** | Multi-underlying portfolio risk engine, stress grid, Taylor residuals & `INV-1..5` | `708a3cc` | **Not in RC1. Ordering requirement:** MUST land before `fcfb5a7`. |
| **7. Smile & Risk Hook (`OE-31` + `OE-40` §7)** | Single-expiry smile fitting (`FLAT`, `QTV`, `SVI`), arbitrage audit & opt-in smile-mark hook | `fcfb5a7` | **Not in RC1. Ordering warning:** `fcfb5a7` edits two files first created by `OE-40` (`708a3cc`): `python/qtlab_research/oe40_risk.py` and `python/tests/test_oe40_risk.py`. Land risk core (`708a3cc`) first and include the hook once. |
| **8. Offline Demo & Final Release Docs (`OE-60`)** | Single offline end-to-end demo & consolidated sprint report | `d7ad4bc` + final documentation fixes (`bd3ba23`) and review state (`REV-OE-60-DOM-R1`) | **Not in RC1.** Correct stale `OE-60` pending-review wording in the eventual release documentation to reflect closed `REV-OE-60-DOM-R1`. |

---

## 2. Scratch Replay Baseline Verification

Starting from `main` (`7c39619`), replaying the sequence in §1 in an isolated scratch verification matched **all 92 files** under `cpp/`, `python/`, `CMakeLists.txt`, `.gitattributes`, and `pyproject.toml` at `d886908` **byte for byte** (excluding documentation files and `.workflow/` state).

- Milestone entries (`c08d53c` for M2A, `a51d3e8` for M2B) represent the **full milestone history from `main`**, not blind single-commit cherry-picks of mixed-purpose commits.
- Every subsequent release candidate must undergo its own fresh clean Release build, `ctest`, `pytest`, independent exact-head review (`REV-RC*`), and explicit user approval on the exact PR revision prior to merge.

---

## 3. Unresolved Later-Stage Reviewer Notes (Carried Forward — Outside RC1)

The following non-blocking reviewer findings from the local sprint apply only to **subsequent releases** (`OE-31` and `OE-51`, neither of which is in `RC1`) and are tracked here so they are not lost before those releases are prepared:

1. **`OE-51` Monte Carlo Engine (Stage 3):**
   - `cpp/src/oe51_mc_cli.cpp`: negative numeric arguments can wrap via `std::stoull` on `--paths`, `--steps`, and `--seed`; unknown CLI flags are silently ignored rather than rejected with exit code `2`.
   - `cpp/src/mc.cpp`: IEEE-754 `2^-53` tie-to-even rounding can produce `U = 1.0`, which is currently clamped inside `inv_norm_cdf` rather than avoided in the uniform mapper.
2. **`OE-31` Single-Expiry Smile Fitting (Stage 7):**
   - `python/qtlab_research/oe31_smile.py`: `_nelder_mead_2d` can overshoot `max_evals` by `+2` evaluations, and `_zeliade_inner_solve` should be checked/hardened on low-variance or steep-skew boundary faces (`|rho| -> 1` or tiny `m`).
