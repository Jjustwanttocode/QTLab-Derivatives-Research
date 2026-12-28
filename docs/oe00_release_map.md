# OE-00 Release Map (local integration rehearsal)

Task `OE-00` (workstream `shared`): preserve, combine and verify the two locally completed milestones (`M2A` and `M2B`),
and record the base/branch map for sequential public publication.

> **Release status update (2026-12-28, `RC6`):** The original frozen local bases (`c08d53c`, `a51d3e8`) and local rehearsal
> branch `shared/OE-00-local-integration @ d886908` remain **intact, local-only, and never pushed**. Clean release candidates
> replayed from those verified commits have been published and merged sequentially onto `main`: **`RC1`** (PR #8, `5db560f`),
> **`RC2`** (PR #9, `06dbcd4`), **`RC3`** (PR #10, `97f74b6`), **`RC4`** (PR #11, `d6dd556`), and **`RC5`** (PR #12, `1ef11c0`),
> with **`RC6`** (`shared/RC6-oe60-offline-demo-release`) completing the series (see [docs/release_replay_plan.md](release_replay_plan.md)
> and [docs/oe60_release_report.md](oe60_release_report.md)).

## 1. Frozen bases

| Ref | Exact commit | State |
| :-- | :-- | :-- |
| `main` | `7c39619` | Baseline: M1 + M1B + M1C (PR #6) + M1D (PR #7) merged. |
| `shared/M2A-american-tree-iv-vrp` | `c08d53c` | **M2A complete locally.** C++17 American CRR tree, Brent IV solver (European and American), `--batch-stdin` NDJSON CLI, `BatchPricerBridge`, VRP decomposition study, report + PDF. `REV-M2A-IMPL` and `REV-M2A-DOM` `pass_with_notes`, 0 defects. **Not pushed, no PR (release hold).** |
| `trading-research/M2B-ewma-volatility-study` | `a51d3e8` | **M2B complete locally.** Causal EWMA volatility study (Track 1 + Track 2), offline fixture, tests, report + PDF. `REV-M2B-IMPL-R2` and `REV-M2B-DOM-R2` `pass`, 0 defects. **Not pushed, no PR (release hold).** |

Both original heads must remain intact; the original checkouts (`..\repo`, `..\repo-m2b`) are read-only for OE work.

## 2. Local rehearsal integration branch

`shared/OE-00-local-integration` starts at `main` (`7c39619`) and merges, in order:

1. M2A `c08d53c` (merge commit `d1b30d8`),
2. M2B `a51d3e8` (merge commit `0f26afa`).

The two deltas touch four common paths (`README.md`, `ROADMAP.md`, `.workflow/DASHBOARD.md`,
`.workflow/memory/SHARED_MEMORY.md`). `README.md` and `ROADMAP.md` are reconciled semantically in the `OE-00-BLD`
commit (both milestones documented, README M2A = section 7, M2B = section 8); the generated workflow views are
regenerated separately by the Lead via `workflow.ps1 render`.

**This branch is a rehearsal only. It is NEVER pushed**, never opened as a PR and never merged into `main`. It exists so that
follow-on `OE-*` work starts from a validated combined baseline while release approval is pending.

## 3. Executed public release / PR series & local rehearsal commit map

Clean release candidates replayed onto `main` (`7c39619`) without ever pushing `shared/OE-00-local-integration`:

1. **`RC1` (`M2A + OE-11 + OE-10`):** `shared/RC1-PUB-m2a-oe11-oe10` -> **MERGED** via squash into `main` at `5db560f` (PR #8).
2. **`RC2` (`M2B`):** `trading-research/RC2-m2b-ewma-volatility` -> **MERGED** via squash into `main` at `06dbcd4` (PR #9).
3. **`RC3` (`OE-20 + OE-50 + OE-51`):** `options-pricing/RC3-oe20-oe50-oe51-solvers` -> **MERGED** via squash into `main` at `97f74b6` (PR #10).
4. **`RC4` (`OE-21 + OE-30`):** `trading-research/RC4-oe21-oe30-exercise-chains` -> **MERGED** via squash into `main` at `d6dd556` (PR #11).
5. **`RC5` (`OE-40 + OE-31`):** `shared/RC5-oe40-oe31-risk-smile` -> **MERGED** via squash into `main` at `1ef11c0` (PR #12).
6. **`RC6` (`OE-60`):** `shared/RC6-oe60-offline-demo-release` -> active final release candidate (see [docs/release_replay_plan.md](release_replay_plan.md)).

### Local `OE-00..OE-60` rehearsal commit map (`shared/OE-00-local-integration @ d886908`, preserved local-only — never pushed)

| Job | Workstream | Local branch (and exact cherry-pick notes) | Integration commit(s) (`shared/OE-00-local-integration`) | Independent reviews |
| :-- | :-- | :-- | :-- | :-- |
| `OE-00` | `shared` | `shared/OE-00-local-integration` | `3096a4e` | `REV-OE-00-IMPL` (`pass_with_notes`), `REV-OE-00-DOM` (`pass_with_notes`) |
| `OE-11` | `options-pricing` | `options-pricing/OE-11-batch-reliability-speed` @ `b1db4fe` (`e70e68f` only); **also cherry-pick** `OE-11-CORR-R1` (`ea65f1e`, from `53e0986`) on `shared/OE-00-local-integration` | `e70e68f`, `ea65f1e` (R1) | `REV-OE-11-IMPL` (`pass_with_notes`), `REV-OE-11-DOM-R1` (`pass_with_notes`) |
| `OE-10` | `options-pricing` | `options-pricing/OE-10-american-iv-quality` (points to `cbea38a` directly on `shared/OE-00-local-integration`; also pick `136efc1` note) | `3f8b467`, `cbea38a`, `136efc1` | `REV-OE-10-IMPL` (`pass_with_notes`), `REV-OE-10-DOM` (`pass_with_notes`) |
| `OE-20` | `options-pricing` | `options-pricing/OE-20-independent-fd-benchmark` | `ef5d813`, `088c54d` (R1) | `REV-OE-20-IMPL-R1` (`pass`), `REV-OE-20-DOM-R1` (`pass_with_notes`) |
| `OE-21` | `trading-research` | `trading-research/OE-21-exercise-vol-2x2` | `9029b6b`, `4d6d6cc`, `3d24f20` (R1) | `REV-OE-21-IMPL` (`pass_with_notes`), `REV-OE-21-DOM-R1` (`pass_with_notes`) |
| `OE-30` | `trading-research` | `trading-research/OE-30-chain-eligibility` | `3f9f715`, `4d6d6cc`, `3b84919` (R1) | `REV-OE-30-IMPL` (`pass_with_notes`), `REV-OE-30-DOM-R1` (`pass`) |
| `OE-31` | `trading-research` | `trading-research/OE-31-single-expiry-smile` (`cf8b9ad`; carries OE-40 §7 smile-mark hook) | `fcfb5a7`, `3b84919`, `1d204dc` (R1) | `REV-OE-31-IMPL` (`pass_with_notes`), `REV-OE-31-DOM` (`pass_with_notes`) |
| `OE-40` | `options-pricing` | Core `options-pricing/OE-40-portfolio-risk` (`e14bdf6` / `708a3cc`); §7 smile-mark hook landed with `OE-31` on `fcfb5a7` (`cf8b9ad` / `trading-research/OE-31-single-expiry-smile`) | `708a3cc`, `fcfb5a7` (§7 hook), `3b84919` | `REV-OE-40-IMPL` (`pass_with_notes`), `REV-OE-40-DOM` (`pass_with_notes`) |
| `OE-50` | `options-pricing` | `options-pricing/OE-50-discrete-dividends` (note commit `deeb798`, R1 code `40cee45` from `a17fbd3`, R1 note `1d204dc`) | `93de077`, `deeb798`, `40cee45` (R1), `1d204dc` (R1) | `REV-OE-50-IMPL-R1` (`pass_with_notes`), `REV-OE-50-DOM-R1` (`pass_with_notes`) |
| `OE-51` | `options-pricing` | `options-pricing/OE-51-monte-carlo` | `51f652c`, `3b84919` | `REV-OE-51-IMPL` (`pass_with_notes`), `REV-OE-51-DOM` (`pass_with_notes`) |
| `OE-60` | `shared` | `oe60-release` (`d90c403` integrated as `d7ad4bc`) + `oe60-doc-r1` (`c79f31d` integrated as `bd3ba23`, rehearsal head `d886908`) | `d7ad4bc`, `bd3ba23` (`d886908`) | `REV-OE-60-IMPL` (`pass_with_notes`, 0 defects), `REV-OE-60-DOM-R1` (`pass`, closed on `d886908`); `RC6` exact-head review under `REV-RC6-*` |

Merging requires the user's explicit approval per PR revision; internal agent reviews are not GitHub approvals.

## 4. Local handoff files excluded from git

These exist only on the local machine, are untracked, and must never be staged or committed:

- `OPTIONS_ENGINE_ROADMAP.md` (sprint plan / handoff)
- `.agents/skills/qtlab-engine/` (sprint skill and diagnostic scripts)

Also never stage `build/`, `outputs/`, `data/`, or `.env` (credentials and restricted market data are git-ignored).

## 5. Known starting baseline defects

Recorded in the local sprint plan (`OPTIONS_ENGINE_ROADMAP.md`, untracked) and to be reproduced before any code change.
The frozen M2A/M2B contracts and historical outputs must be preserved.

- **OE-10 - a root is not always a reliable American IV** (owns `cpp/src/american.cpp`, `cpp/src/implied_vol.cpp`).
  Example: put `S=100, K=108, T=1, r=5%, q=0, sigma=10%` at `N=500` prices at `8.000676238435329`; inverting that same
  price at `N=500, 1000, 2000` returned IV `1.1281%`, `8.0808%`, `10.2613%` although the input vega clears the existing
  `0.001` threshold. The existing IV grid tests also accept `AT_LOWER_BOUND` for non-identifiable points, which needs an
  explicit, dated resolution against the frozen spec.
- **OE-11 - batch pricing reliability and speed** (owns `cpp/src/bsm_cli.cpp`, `cpp/tests/test_cli_m2a.cpp`,
  `python/qtlab_research/pricer_bridge.py`). Reported issues: an open-pipe delay in `LineReader::next` (a flushed line gets no
  reply until EOF), and the bridge accepting a swapped American reply to a European request (`6.091294` accepted instead of
  `5.573526`), plus missing strict validation of step counts, premiums, IV brackets and IDs.

## 6. Verification record

Durable `OE-00` verification evidence (build, `ctest`, binary SHA-256, `pytest python/tests` 266 passed, and offline-fixture runs) is recorded in `.workflow/memory/reviews/REV-OE-00-IMPL.json` and `.workflow/memory/reviews/REV-OE-00-DOM.json`. Consolidated end-to-end verification across `OE-00..OE-60` is documented in [docs/oe60_release_report.md](oe60_release_report.md).
