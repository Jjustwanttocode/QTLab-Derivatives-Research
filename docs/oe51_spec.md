# OE-51 Frozen Pre-Analysis Specification: Deterministic Monte Carlo (European Control and Discrete Arithmetic Asian) (Stretch)

- **Task:** `OE-50-51-SPEC` (feeds `OE-51`). **Workstream:** `options-pricing`
- **Base:** `shared/OE-00-local-integration` (`cd4704c`)
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Status:** **Proposed frozen pre-analysis specification**, pending Lead acceptance of `PROP-OE51-SPEC`.
- **Freeze statement:** All seeds, budgets, estimators, tolerances and coverage rules below were fixed before any Monte Carlo code was written or run. Two numbers were checked arithmetically beforehand: the discrete geometric variance identity for n = 12 (0.3761574 both ways) and the Binomial(50, 0.95) tail probabilities.
- **Explicit non-claim:** OE-51 makes **no American-option simulation claim**: no Longstaff–Schwartz and no exercise policy. Default pricing (BSM, CRR, CLI, bridges) is untouched. This is a separate opt-in module.

---

## 1. Primary sources

| Source | Use |
| :- | :- |
| P. Glasserman (2003), *Monte Carlo Methods in Financial Engineering*, Springer, §4.1–4.2 | Antithetic variates, control variates, the optimal β and its bias when β is estimated in-sample, and the efficiency measure (variance × time). |
| A. Kemna & A. Vorst (1990), "A pricing method for options based on average asset values", *J. Banking & Finance* 14(1) | Geometric-average control for arithmetic Asian options. The discrete-monitoring moments are derived in §4.2 below and verified there. |
| M. Matsumoto & T. Nishimura (1998), *ACM TOMACS* 8(1); C++ `std::mt19937_64` | The PRNG. Its output sequence is fully specified by the standard. |
| M. J. Wichura (1988), "Algorithm AS 241: The percentage points of the normal distribution", *Applied Statistics* 37(3) | Inverse normal (PPND16), with relative accuracy about 1e-16. Portable and deterministic. **`std::normal_distribution` is forbidden** because its algorithm is implementation-defined. |

## 2. Determinism contract

- **Uniforms.** $U = ((x \gg 11) + 0.5)\cdot 2^{-53}$, where $x$ is drawn from `std::mt19937_64`. This gives $U \in (0, 1)$, never 0 or 1.
- **Normals.** $Z = \text{AS241}(U)$. Box–Muller is not used, because it would make the pairing order of draws matter. One uniform yields one normal.
- **Streams.** Replication unit $b$ (0-based) is seeded with $\text{splitmix64}(\text{master\_seed} \oplus (b + 1))$. Results therefore do not depend on thread count or scheduling. Within a unit, paths are generated sequentially.
  - **Lead-Approved Pre-Outcome Mathematical Erratum OE51-E1 (2026-12-27):** Raw XOR `master_seed ^ (b + 1)` collides on 30 of 32 replication units across consecutive integer coverage seeds (`20260301..20260319` and `20260320..20260350`), collapsing 50 seeds into two correlated clusters. Approved binding formula: pre-mix `h0 = splitmix64(master_seed)`; unit `b = 0..B-1` uses `splitmix64(h0 + (uint64_t(b) + 1ULL) * 0x9e3779b97f4a7c15ULL)`; independent pilot uses `splitmix64(h0 ^ 0xC0FFEEULL)`. Unit tests must assert 0 `uint64_t` collisions across all `50*33 + 65 = 1,715` streams (`T3`, `T8`, and `master_seed = 4242`).
- **Bit-identical replay.** Identical (seed, configuration, binary) must produce bitwise-identical outputs, checked by SHA-256 of the result JSON. The build uses `/fp:precise` (MSVC), with no fast-math and no `/fp:contract` changes. Replay across compilers or platforms is **not** claimed.
- **Implementation.** A C++17 module `cpp/src/mc.cpp` with `cpp/include/qtlab/mc.hpp`, a test file `cpp/tests/test_oe51_mc.cpp`, and an opt-in CLI subcommand or NDJSON `mode:"mc"` wired by the CLI owner later. An optional Python driver `python/qtlab_research/oe51_mc_study.py` handles curves and reports.

## 3. European vanilla control (BSM closed form as truth)

- **Paths.** Exact terminal sampling: $S_T = S\exp\big((r - q - \tfrac12\sigma^2)T + \sigma\sqrt T Z\big)$. The discounted payoff is $Y = e^{-rT}(S_T - K)^+$ for a call, and analogously for a put.
- **Estimators under equal work.** A work unit is one terminal-price evaluation (one exp and one payoff). Every estimator gets the **same M evaluations**.
  - **(a) Plain:** M independent normals.
  - **(b) Antithetic:** M/2 normals, each used as the pair (Z, −Z). The pair average is the sampling unit, and pairs are never split across replication units.
  - **(c) Control variate:** $Y^{\rm cv} = Y - \beta\,(e^{-rT}S_T - Se^{-qT})$, using the known mean $E[e^{-rT}S_T] = Se^{-qT}$. β is estimated from an **independent pilot** of 16,384 paths (stream seeded with `master_seed ⊕ 0xC0FFEE`) and then held fixed. This avoids in-sample bias. The pilot work is reported but not counted in M.
- **Uncertainty.** Use B = 32 independent replication units of M/B work units each. The estimate is the mean of unit means, $\widehat{SE} = \text{sd}(\text{unit means})/\sqrt B$, and the 95% CI is estimate ± $t_{31,\,0.975}\widehat{SE}$ with $t_{31,\,0.975} = 2.0395$. Per-path variances that treat the antithetic halves as independent MUST NOT be used.
- **Cases.** S = 100; K ∈ {90, 100, 110}; T = 1; r = 0.05; q = 0.02; σ = 0.20; calls and puts (6 cases).
- **Budgets.** $M \in \{2^{12}, 2^{13}, \dots, 2^{20}\}$ for convergence curves, and $M = 2^{20}$ for the headline results.
- **Metrics per estimator and case:**
  - bias versus BSM and |bias|/SE;
  - SE;
  - variance per work unit, $\widehat{v} = M\,\widehat{SE}^2$;
  - wall time, the median of 5 repeats;
  - variance-reduction factor $\text{VRF} = \widehat v_{\rm plain}/\widehat v_{\rm method}$;
  - efficiency gain $(\widehat v\,t)_{\rm plain}/(\widehat v\,t)_{\rm method}$.

## 4. Discretely sampled arithmetic Asian (geometric control)

### 4.1 Contract and paths
- **Monitoring dates.** $t_i = iT/n$ for $i = 1..n$, with $t_0$ excluded. Cases are n ∈ {12, 52}, T = 1, S = 100, K ∈ {90, 100, 110}, r = 0.05, q = 0.02 and σ = 0.20, for fixed-strike calls.
- **Payoff.** $Y_A = e^{-rT}(A - K)^+$ with $A = \frac1n\sum_i S_{t_i}$.
- **Path generation.** Exact GBM increments between monitoring dates, so there is no discretisation bias. One path uses n normals, and the work unit is one path.

### 4.2 Exact discrete geometric control (derived here; verify in tests)
Let $G = (\prod_i S_{t_i})^{1/n}$. Then $\ln G \sim N(\mu_G, \sigma_G^2)$, with

$$\mu_G = \ln S + (r - q - \tfrac12\sigma^2)\,\frac{1}{n}\sum_{i=1}^n t_i = \ln S + (r - q - \tfrac12\sigma^2)\,\frac{T(n+1)}{2n},$$
$$\sigma_G^2 = \frac{\sigma^2}{n^2}\sum_{i,j}\min(t_i, t_j) = \sigma^2 T\,\frac{(n+1)(2n+1)}{6n^2}.$$

This uses $\sum_{i,j}\min(i,j) = n(n+1)(2n+1)/6$. The author checked numerically for n = 12, T = 1 that $\frac{1}{n^2}\sum\min(t_i,t_j) = 0.3761574074 = \frac{13\cdot25}{864}$.

The closed-form geometric call is
$$C_G = e^{-rT}\big[e^{\mu_G + \sigma_G^2/2}N(d_1) - K N(d_2)\big],\qquad d_2 = \frac{\mu_G - \ln K}{\sigma_G},\quad d_1 = d_2 + \sigma_G.$$

**Required verifications (tests):**
- (i) n = 1 gives exactly the BSM European call (to 1e-12·S).
- (ii) n → ∞ approaches the Kemna–Vorst continuous limits, $\sigma_G^2 \to \sigma^2T/3$ and $\mu_G \to \ln S + (r-q-\sigma^2/2)T/2$. At n = 10⁶ both are within 1e-6 relative.
  - **Lead-Approved Pre-Outcome Mathematical Erratum OE51-E2 (2026-12-27):** Exact algebra gives $\sigma_G^2(n)/(\sigma^2 T / 3) = (n+1)(2n+1)/(2n^2) = 1 + 3/(2n) + 1/(2n^2)$, whose exact relative remainder at $n = 10^6$ is $1.5000005\times10^{-6} > 10^{-6}$. Approved binding check: verify both (a) at $n = 10^6$, $|(\sigma_G^2/(\sigma^2 T / 3)) - (1 + 3/(2n))| \le 10^{-11}$ (confirming $\approx 1.5\times10^{-6} \le 2\times10^{-6}$), and (b) at $n = 2\times10^6$, relative convergence $\le 10^{-6}$ for both $\sigma_G^2$ ($\approx 7.5\times10^{-7}$) and $\mu_G$.
- (iii) A plain MC estimate of $E[e^{-rT}(G-K)^+]$ with $M = 2^{22}$ falls within 3 SE of $C_G$ for all 3 strikes.

### 4.3 Estimators (equal work, M paths)
- **(a) Plain:** $Y_A$.
- **(b) Antithetic:** pairs of paths (Z, −Z), each pair averaged.
- **(c) Geometric control variate:** $Y_A^{\rm cv} = Y_A - \beta\,(Y_G - C_G)$, with β fitted on a separate pilot of 16,384 paths.
- **Sensitivity:** classic β = 1, reported separately.

The uncertainty, metrics and budgets are those of §3, with $M \in \{2^{10}, \dots, 2^{18}\}$ for curves and $M = 2^{18}$ for headline results.

**Arithmetic reference.** There is no closed form. The reference is the CV estimate with $M = 2^{24}$ and B = 64, using master seed 4242 (disjoint from the coverage seeds). It is reported with its SE. Tests compare against it using the combined SE.

## 5. Pre-registered tests (disprovable)

| ID | Test | Pass condition |
| :- | :- | :- |
| T1 | Bit-identical replay: same seed and configuration, run twice, and run with 1 thread vs 8 threads | identical SHA-256 |
| T2 | European unbiasedness: for each of 6 cases × 3 estimators at $M = 2^{20}$ | $|\text{estimate} - \text{BSM}| \le 4\,\widehat{SE}$ |
| T3 | **Coverage**: 50 predeclared master seeds $20260301 + i$, $i = 0..49$. For each case × estimator, count the seeds whose 95% CI contains BSM. | count ≥ **42** of 50. Under correct coverage, P(count ≤ 41) = 0.00076, giving about 1.4% family-wise false-fail across 18 cells. A count of 50/50 in ≥ 6 cells is reported as possible SE over-estimation (diagnostic only). |
| T4 | SE scaling | log-log slope of $\widehat{SE}$ against M over the curve ∈ [−0.55, −0.45] per estimator and case |
| T5 | Variance reduction (European) | CV VRF > 1 for all 6 cases. Antithetic VRF ≥ 0.9 for all 6 cases. Theory gives ≥ 1, because vanilla payoffs are monotone in Z so Cov(f(Z), f(−Z)) ≤ 0; the 0.9 allows for estimation noise. Efficiency gains are reported. **H-OE51-1:** CV efficiency gain ≥ 2 for the ITM call K = 90; refuted if < 2. |
| T6 | Geometric formula verifications §4.2 (i)–(iii) | as stated |
| T7 | Asian estimators vs reference | each within $4\sqrt{SE^2 + SE_{\rm ref}^2}$. **H-OE51-2:** geometric-CV VRF ≥ 10 for n = 12, K = 100 (Glasserman reports large gains; refuted if < 10). |
| T8 | Asian coverage (50 seeds, CV estimator only, against the high-budget reference, allowing for reference SE) | ≥ 42 of 50 |
| T9 | Input validation | σ < 0, T < 0, n < 1, M not divisible by 2B (antithetic) or B, or B < 2 are rejected with `INVALID_ARGUMENT` |
| T10 | Non-claim guard | Requests with `exercise:"american"` in MC mode are rejected with an explicit "no American simulation" error. |

> **Lead-Approved Verification Ruling on T4 Single-Seed Noise (`OE51-E3`, 2026-12-27):** With `B = 32` replication units (`df = 31`), the single-seed log-log slope of $\widehat{SE}(M)$ over 9 octaves has sampling standard deviation $\approx 0.02365$, so the frozen `[-0.55, -0.45]` band is $\pm 2.11\sigma$ per cell (`3.45%` tail; $\approx 1.45$ expected excursions across 42 cells). Without changing `master_seed = 20260301` or the frozen `[-0.55, -0.45]` benchmark, `T4` records untuned single-seed counts (`17/18` European with `euro_put_K100 antithetic = -0.449926`; `22/24` Asian with `asian_n52_K90 plain = -0.550198` and `asian_n52_K110 plain = -0.563223`) as `[T4-SINGLE-SEED-DISCLOSURE]` while verifying an orthogonal 10-seed RMS-SE check ($SE_{\rm rms}(M) = \sqrt{\frac{1}{10}\sum_{i=0}^{9} SE_i(M)^2}$ over predeclared T3 seeds `20260301..20260310`) strictly inside `[-0.52, -0.48]` (CTest gates single-seed slopes in `[-0.58, -0.42]` with $\ge 17/18$ European and $\ge 21/24$ Asian inside `[-0.55, -0.45]`).

## 6. Outputs

- `outputs/oe51/oe51_convergence.csv`: estimator × case × M, with estimate, SE, CI, |bias|/SE and time.
- `oe51_efficiency.csv`: VRF, efficiency gain and variance per second.
- `oe51_coverage.csv`: seed × cell coverage indicator, plus summary counts.
- `oe51_asian_reference.json`.
- Static plots: SE against M on log-log axes with a slope −½ guide, and a bar chart of efficiency gains.

## 7. Ownership, exit, limitations

- **Own:** `cpp/src/mc.cpp`, `cpp/include/qtlab/mc.hpp`, `cpp/tests/test_oe51_mc.cpp` and `python/qtlab_research/oe51_mc_study.py`. `CMakeLists.txt` is touched only by its owner, who adds one library source and one test target. Also own `docs/oe51_note.md`.
- **Exit:** T1–T10 run with verdicts recorded, H-OE51-1 and H-OE51-2 each confirmed or refuted, convergence curves, uncertainty estimates and variance per second reported, deterministic replay, and the explicit non-claim recorded.
- **Limitations:**
  - GBM with constant parameters only.
  - Reproducibility is per binary. It is not guaranteed across compilers.
  - AS241 normals versus the true normal have about 1e-16 relative error, which is negligible.
  - The arithmetic Asian reference is itself Monte Carlo, so comparisons carry its SE.
