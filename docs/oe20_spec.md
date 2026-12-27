# OE-20 Frozen Pre-Analysis Specification: Independent Finite-Difference Benchmark for the American CRR Pricer

- **Task:** `OE-00-RES` (parent `OE-00`), feeding `OE-20`. **Workstream:** `options-pricing`
- **Branch / base revision:** `shared/OE-00-local-integration` @ `f05316a` (M2A `c08d53c` + M2B `a51d3e8`)
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Status:** **Proposed frozen pre-analysis specification.** It takes effect when Lead accepts `PROP-OE20-SPEC`.
- **Freeze statement:** All grids, refinement levels, error budgets, stability criteria and gating rules below were written **before** any CRR-vs-reference comparison was run. The author did **not** price any §4 vector or §6 grid point with the M2A CRR pricer. The only CRR numbers cited are the pre-existing M2A spec/report anchors (`docs/m2a_spec.md` §1.9–§1.10, `docs/m2a_study_report.md` §6) and the OE-10 named-case diagnostics (`docs/oe10_spec.md` §2), which are used only to motivate hypotheses H-OE20-2/3.
- **Principle (roadmap):** a finer run of the same CRR implementation cannot validate the algorithm. The reference MUST be an algorithmically independent solver, cross-checked against an external, pinned, freely available source.

---

## 1. Primary sources (pinned)

| Ref | Source | Pin |
| :- | :- | :- |
| QL-T | QuantLib `test-suite/americanoption.cpp` | GitHub `lballabio/QuantLib` commit **`d3c77695ff50ca0aa5b6cd0f84ab43574d049928`** (2026-12-02T21:28:22Z; the latest commit touching the file when fetched on 2026-12-27). File SHA-256 `6CEDAE7C0A80908C710EF0F8C05A59C12F2BE4DAC957650B5EC4C6EB237DC5E5`, 136,963 bytes. |
| QL-U | QuantLib `test-suite/utilities.hpp` (same commit) | SHA-256 `72D830C5E827FE1B41B7B721ECB6148ECC010A3D4F589B777E351CFD729592CC`. `timeToDays(t, daysPerYear=360) = lround(t·360)` (lines 151–153). |
| QL-E | QuantLib `ql/pricingengines/vanilla/fdblackscholesvanillaengine.hpp` (same commit) | SHA-256 `C4758ECC3AF00FA932425A35E4FC6DCD5A375AC64A54A8D80D10FA190E5A15C0`. Defaults `tGrid=100, xGrid=100, dampingSteps=0, FdmSchemeDesc::Douglas()`. This is a design comparison only; QuantLib is **not** linked. |
| AL | L. Andersen, M. Lake, D. Offengenden (2015), "High Performance American Option Pricing", SSRN 2547027 | Values as transcribed in QL-T lines 2170–2263. |
| CN-R | R. Rannacher (1984), *Numer. Math.* 43:309–327; M. Giles & R. Carter (2006), *J. Comput. Finance* 9(4) | CN startup damping with implicit-Euler half-steps. |
| PVF | D. Pooley, K. Vetzal, P. Forsyth (2003), *J. Comput. Finance* 6(4), "Convergence remedies for non-smooth payoffs" | Cell-averaged initial data to restore second order. |
| BS-LCP | M. Brennan & E. Schwartz (1977), *J. Finance* 32(2); P. Jaillet, D. Lamberton, B. Lapeyre (1990), *Acta Appl. Math.* 21; C. Cryer (1971), *SIAM J. Control* 9 (PSOR) | Projected methods for the American linear complementarity problem. |

The fetched files are kept as local scratch evidence (`brain/.../scratch/ql_*`). The OE-20 builder MUST re-fetch at the pinned SHA, verify these hashes, and store a copy under `tests/fixtures/oe20/quantlib_d3c77695/` together with QuantLib's BSD-3 licence header. Any hash mismatch blocks the use of QL vectors.

---

## 2. Conventions alignment (frozen)

| Item | M2A / OE-20 harness | QuantLib test (QL-T) | Alignment rule |
| :- | :- | :- | :- |
| Rates r, q | continuously compounded, annualised | `flatRate(today, r, dc)` → `FlatForward` | QL's `FlatForward` default is Continuous compounding. **Pending:** confirm in `test-suite/utilities.cpp` at the pinned SHA (the header only declares `flatRate`). Until confirmed, QL-vector status is `pending_convention_check` and the vectors do not gate. |
| Time T | year fraction double | (a) Haug/Ju/`testFdValues`: `Actual360`, `exDate = today + timeToDays(t)` with 360 days per year; (b) QD+/AL: `Actual365Fixed`, days from dates | (a) $T = \text{lround}(t\cdot360)/360$; e.g. Ju t=0.0833 → 30/360 = 0.083333…. (b) $T = \text{days}/365$; e.g. 3650 d → 10.0. Today→+1Y = 365 days for 2022-07-25 and 2022-06-01, so T = 1.0. |
| Dividends | continuous yield q | continuous yield `qTS` | identical (no cash dividends; OE-50 out of scope) |
| Exercise | American from t=0 to T inclusive | `AmericanExercise(today, exDate)` | identical |
| T = 0 | M2A Case A: price = intrinsic | `{Put,100,120,0 days,…}` expects **0.0** (expired-option convention) | **Convention mismatch**: excluded from comparison and listed (§4, Q11). |
| σ = 0 | M2A Case B closed form (max over {0, T, τ*}) | QD+ zero-vol vectors | compared with OE-20's own independent closed form (§3.6), not the PDE |

---

## 3. Independent reference solver (frozen algorithm)

The reference is implemented from scratch as a stand-alone harness, either Python/NumPy `python/qtlab_research/oe20_fd_reference.py` or a C++ test-only file `cpp/tests/oe20_fd_reference.cpp`. Lead chooses the file ownership in the OE-20 task record. It MUST NOT include, call or copy `cpp/src/american.cpp`, `implied_vol.cpp` or any lattice code. It may use the M1 BSM closed form only for the European parity checks in §5. External libraries (QuantLib) MUST stay optional and out of the core build.

### 3.1 PDE and variables
With $x = \ln S$ and $\tau = T - t$:
$$V_\tau = \tfrac12\sigma^2 V_{xx} + \mu V_x - rV,\qquad \mu = r - q - \tfrac12\sigma^2.$$
The American problem is the LCP $\min(V_\tau - \mathcal L V,\ V - g) = 0$ with $g(x) = \max(\pm(e^x - K), 0)$.

### 3.2 Grid
- The spot is placed exactly on the centre node: $x_j = \ln S + (j - J)\Delta x$, $j = 0..2J$.
- Half-width $W = \max\big(6\sigma\sqrt T,\ |\ln(K/S)| + 4\sigma\sqrt T\big)$ and $\Delta x = W/J$.
- Uniform time steps $\Delta\tau = T/M$.
- **Three refinement levels:** L1 $(J, M) = (200, 200)$, L2 $(400, 400)$, L3 $(800, 800)$. Each level halves both Δx and Δτ, which is consistent with second order in both.

### 3.3 Discretisation
- Second-order central differences in x.
- The cell Péclet number $|\mu|\Delta x/\sigma^2$ MUST be ≤ 1 at L1. Otherwise the reference is `unstable_peclet`. No upwind switching is allowed, so the scheme stays fixed.
- **Rannacher startup:** the first 2 CN steps are replaced by 4 fully implicit Euler steps of size Δτ/2. Crank–Nicolson (θ = ½) is used thereafter.
- **Initial data:** cell average of the payoff over $[x_j - \Delta x/2,\ x_j + \Delta x/2]$, computed analytically (PVF). The obstacle $g_j$ is the **pointwise** payoff at the node.
- **Dirichlet boundaries:**
  - Put: at $x_0$, American $\max(K - S_0,\ Ke^{-r\tau} - S_0e^{-q\tau})$ and European $Ke^{-r\tau} - S_0e^{-q\tau}$; at $x_{2J}$, 0.
  - Call: at $x_0$, 0; at $x_{2J}$, American $\max(S_{2J} - K,\ S_{2J}e^{-q\tau} - Ke^{-r\tau})$ and European $S_{2J}e^{-q\tau} - Ke^{-r\tau}$.

### 3.4 Complementarity solvers (two independent ones, which must agree)
- **Primary: PSOR** (Cryer). Relaxation ω = 1.2; starting value $\max(V^{n}, g)$; stop when $\max_j|V^{(k+1)} - V^{(k)}| \le 10^{-12}\max(S,K)$; at most 20,000 sweeps. Non-convergence at any step makes the reference `unstable_psor`.
- **Cross-check: Brennan–Schwartz** direct tridiagonal elimination with projection. The elimination direction is chosen so the projected back-substitution starts inside the exercise region: low S for puts, high S for calls (Jaillet–Lamberton–Lapeyre conditions).
- Both are solved at every level. Gate: $\max_j |V_{PSOR} - V_{BS}| \le 10^{-9}\max(S,K)$ at maturity τ = T. Otherwise the reference is `unstable_lcp`.
- The European reference runs the same solver without projection.

### 3.5 Values and Greeks
- The price is $V_J$ at the spot node, which needs no interpolation.
- $\Delta = (V_{J+1} - V_{J-1})/(S_{J+1} - S_{J-1})$.
- $\Gamma = 2\big[(V_{J+1} - V_J)/(S_{J+1} - S_J) - (V_J - V_{J-1})/(S_J - S_{J-1})\big]/(S_{J+1} - S_{J-1})$.
- Vega per 0.01 is $[V(\sigma+h) - V(\sigma-h)]/(2h)\cdot0.01$ with $h = \min(0.01, \sigma/2)$. All three solves use the **unbumped** grid (W, Δx, Δτ), which is held fixed.
- **Reference value:** Richardson $V_R = V_3 + (V_3 - V_2)/3$, with error estimate $e_{\rm ref} = |V_3 - V_2|$ (conservative) and observed order $p = \log_2(|V_1 - V_2|/|V_2 - V_3|)$. The same is done for every Greek.

### 3.6 Exact boundary references (no PDE)
- **T = 0:** payoff. Delta and gamma are undefined at S = K, matching the M2A null semantics.
- **σ = 0, T > 0:** $\max_{\tau\in\{0,T,\tau^*\}}$ of the discounted exercise value, written independently from the formula ($\tau^* = \ln(rK/(qS))/(r - q)$ when $rq > 0$, $r \ne q$, $0 < \tau^* < T$) and checked against the QL zero-vol vectors (Q5–Q7).
- **σ < 0.02:** the PDE is not used. The point goes to regime R4, where it is reported and non-gating.

### 3.7 Reference stability (a reference is `stable` only if **all** of the following hold; otherwise `reference_unstable:<reason>`, excluded from pass/fail and listed)
(a) $|V_2 - V_3| \le |V_1 - V_2|$, or $|V_1 - V_2| \le 10^{-8}S$ (already converged).
(b) $p \in [1.0, 3.0]$ whenever $|V_1 - V_2| > 10^{-8}S$.
(c) $e_{\rm ref} \le \tfrac14 \times$ the regime's **N=500** price budget (§6.3), so the reference is at least 4× tighter than the primary budget it judges. N=1000 verdicts on points with $e_{\rm ref} > \tfrac14\cdot10^{-5}S$ are reported as `reference_too_coarse_for_N1000`.
(d) PSOR converged and agrees with Brennan–Schwartz (§3.4).
(e) The Péclet condition holds.
(f) For Greeks, the same tests are applied separately; an unstable Greek excludes only that Greek.

---

## 4. Pinned external reference vectors (QL-T @ `d3c77695`)

These vectors validate the **reference solver**, not CRR.

| ID | Inputs (type, S, K, T, σ, r, q) | QL expected | QL test / precision | Use |
| :- | :- | :- | :- | :- |
| Q1 | put, 100, 100, 1.0, 0.25, 0.05, 0.05 | EEP = American − European: FP-A `0.1069527028247546`, FP-B `0.1069526779971959` (AL scheme (65,8,32)) | `testAndersenLakeHighPrecisionExample`, tol 1e-11 | **gating** |
| Q2 | put, 100, 100, 1.0, 0.25, 0.075, 0.05 | EEP: FP-A `0.3671112309062572`, FP-B `0.3671111267813689` (65,8,32) | same | **gating** |
| Q3 | put, 100, 95, 1.0, 0.25, 0.075, 0.05 | EEP: FP-A `0.2386475283369327`, FP-B `0.2386596962737606` (QdFpLegendreScheme(32,2,15,48)) | `testQdEngineStandardExample`, tol 7e-15 is engine reproducibility only; FP-A vs FP-B differ by 1.2e-5 | **gating** with tolerance ≥ 1.2e-5 |
| Q4a/b | put, 100, 120, 10.0 (3650 d/365), 0.25, 0.10, 0.03; call, 120, 100, 10.0, 0.25, 0.03, 0.10 | `22.97383256003585` (both; McDonald–Schroder symmetry) | `testQdAmericanEngines` edge case, precision 1e-8 | **gating** (R1-long) and symmetry check |
| Q5 | call, 100, 50, 1.0, σ=0, 0.05, 0.01 | `51.4435121498811085` | edge case, 1e-10 | exact-boundary check |
| Q6 | put, 100, 120, 1.0, σ=0, 0.05, 0.01 | `20.0` | edge case, 1e-12 | exact-boundary check |
| Q7 | put, 100, 120, 1.0, σ=0, 0.00, 0.05 | `24.8770575499286082` | edge case, 1e-10 | exact-boundary check |
| Q8 | call, 100, 100, 1.0, 0.25, 0.00, 0.025 | `8.871505915120776` | edge case, 1e-8 | **gating** |
| Q9 | call, 100, 100, 1.0, 0.25, 0.05, 0.00 | `12.3359989303687243` (= BSM; no early exercise) | edge case, 1e-8 | **gating** and I-ZDC check |
| Q10 | put, 100, 120, 1/365, 0.25, 0.05, 0.00 | `20.0` | edge case, 1e-10 | **gating** (R2, deep ITM) |
| Q11 | put, 100, 120, T=0 | QL `0.0` | edge case, 1e-14 | **excluded**: QL treats it as expired, M2A Case A gives intrinsic 20 (§2) |
| Q12 | call, 100, 100, 1.0, 0.25, 0.10, q=10.0 | `0.1159627202107989` | edge case, 1e-8 | R4 stress, non-gating |
| GJ1–27 | put, S=40, K∈{35,40,45}, T∈{1/12, 4/12, 7/12} (via timeToDays/360), σ∈{0.2,0.3,0.4}, r=0.0488, q=0 | 3-decimal values, QL `juValues` lines 470–499 | `testJuValues` (Ju engine tol 1e-3); `testFdValues` (QL FD(100,400) tol 8e-2) | **non-gating sanity only**, ±1e-2. **Pending verification:** whether these are converged "true" values from Geske–Johnson (1984) Table I or Ju (1999) approximation outputs. Recalled GJ "true" values (e.g. K=40, σ=0.2, T=4/12 ≈ 1.580) differ from QL's 1.576, which suggests approximation outputs. |
| JU6-1–20 | Ju Exhibit 6 long-dated calls, T=3 | 3-decimal values | same | non-gating sanity, ±1e-2, same pending note |
| BAW | Haug (1998) p.24 Barone-Adesi–Whaley values | approximation outputs ("replicated only up to the second digit") | `testBaroneAdesiWhaleyValues` | **excluded**: these are not reference values |

**Gating tolerance for the FD reference against QL (Q1–Q4, Q8–Q10):**
$$|V_R^{\rm (EEP\ or\ price)} - V_{QL}| \le \max\big(2\times10^{-6}S,\ 2e_{\rm ref},\ |{\rm FP\text{-}A} - {\rm FP\text{-}B}|\big),$$
using the FP-A value as $V_{QL}$ where two schemes are given. For EEP vectors, $\text{EEP}_{FD} = V_{R,\rm amer} - \text{BSM}(\cdot)$ with the M1 closed form. Failure on any gating vector blocks every CRR verdict until it is resolved: the reference is not trusted.

---

## 5. Reference invariance checks (on L3 and on $V_R$; gating for the reference)

| ID | Check | Tolerance |
| :- | :- | :- |
| I-EU | European FD vs BSM closed form | $|V_{R,\rm euro} - \text{BSM}| \le 10^{-6}S$; L3 alone ≤ $10^{-5}S$ |
| I-PCP | European put–call parity on FD | $|C - P - (Se^{-qT} - Ke^{-rT})| \le 10^{-6}S$ |
| I-LB | American ≥ max(intrinsic, European) at every node of every level | intrinsic: exact (projection); European: ≥ $-10^{-10}S$ |
| I-ZDC | Call with q ≤ 0 and r ≥ 0: American FD = European FD (no binding) | ≤ $10^{-8}S$, with 0 projected nodes away from the boundary |
| I-PUT0 | Put with r ≤ 0 and q ≥ 0: American FD = European FD | ≤ $10^{-8}S$ |
| I-SYM | McDonald–Schroder: $C(S,K,r,q) = P(K,S,q,r)$, American | ≤ $2\max(e_{\rm ref,C}, e_{\rm ref,P})$ |
| I-MONO | American price non-decreasing in σ on L3: $V(\sigma+0.01) \ge V(\sigma) - 10^{-8}S$ | grid in §6 |
| I-KINK | Expiry kink: T = 1/365, S = K; finite FD gamma and price within 2e-5·S of the Rannacher-damped L3 → V_R trend | reported; non-gating |
| I-ZV | σ = 0 closed form vs Q5–Q7 | relative 1e-12 |

---

## 6. CRR comparison design (budgets frozen before comparison)

### 6.1 Benchmark grid (synthetic, frozen)
S = 100; call/put; K ∈ {80, 90, 100, 110, 120}; T ∈ {1/365, 7/365, 30/365, 0.25, 1.0, 2.0}; (r,q) ∈ {(0.05,0), (0.05,0.03), (0.03,0.07), (0,0), (−0.01,0), (0.02,0.08)}; σ ∈ {0.05, 0.10, 0.20, 0.40, 0.80}. That is 2 × 5 × 6 × 6 × 5 = **1,800 points**. M2A V1–V7 (`docs/m2a_spec.md` §1.10), the OE-10 named case (put 100/108/1/0.05/0/0.10) and its K ∈ {104,…,112} neighbours are added. CRR is evaluated at **N ∈ {100, 200, 500, 1000}** (500 primary) through the unchanged M2A binary in batch mode.

### 6.2 Regimes (assigned from inputs and the reference only, before the CRR comparison)
- **R1 standard:** T ≥ 7/365, 0.10 ≤ σ ≤ 0.80, |ln(K/S)| ≤ 0.25, not R3.
- **R2 short-dated:** T < 7/365, not R3.
- **R3 exercise-dominated:** $V_R - \text{intrinsic} \le 10^{-6}S$ (S inside the reference exercise region), **or** |ln(K/S)| > 0.25 with an ITM American put or call.
- **R4 low-vol / high-carry:** σ < 0.10, or $|r-q|/\sigma > 1$, or q ≥ 1. Reported and **non-gating**.
- **R5 nonpositive rate:** r ≤ 0, otherwise R1/R2 rules. It gates like R1.

### 6.3 Error budgets for CRR minus reference (absolute; S-scaled; frozen)

The price budgets are M2A's **own documented accuracy claims** (`docs/m2a_spec.md` I5, CRR vs anchor), now tested against an independent reference. Greek budgets are widened from I6/I7 because the comparison is now across methods.

| Metric | N=100 | N=200 | N=500 (primary) | N=1000 |
| :- | -: | -: | -: | -: |
| price, all gating regimes | 1e-4·S | 5e-5·S | **2e-5·S** | 1e-5·S |
| delta (R1, R5) | — | — | 5e-4 | 3e-4 |
| delta (R2, R3) | — | — | 1e-3 | 5e-4 |
| gamma·S (R1, R5) | — | — | max(5e-3, 0.01·Γ_ref·S) | max(3e-3, 0.01·Γ_ref·S) |
| gamma·S (R2, R3) | — | — | max(2e-2, 0.02·Γ_ref·S) | max(1e-2, 0.02·Γ_ref·S) |
| vega per 0.01 (R1–R3, R5) | — | — | max(1e-5·S, 5e-3·vega_ref) | max(1e-5·S, 3e-3·vega_ref) |

A point **passes** a metric iff $|\text{CRR} - V_R| \le \text{budget} + e_{\rm ref}$. Each metric is reported per regime: pass count, fail count, unstable-reference count, max |error|, signed residual distribution (median, p5, p95) and the 10 worst cases with full inputs.

**Pre-registered hypotheses (disprovable):**
- **H-OE20-1:** at N = 500, ≥ 99% of stable R1/R2/R5 points pass the price budget. A lower pass rate refutes M2A's I5 claim off its own anchors.
- **H-OE20-2:** the CRR price error in R1 decreases with N: the median |error| at N=1000 is below that at N=500, which is below N=200. Non-monotonic medians refute this.
- **H-OE20-3 (from OE-10):** in R3, the CRR price exceeds the reference by about the control-variate shift. For the named case at σ = 0.10, $V_R = 8.0$ to within $e_{\rm ref}$, and $P_{500} - V_R$ lies within 10% of $\text{BSM} - \bar E = 6.762\times10^{-4}$. Generally in R3, the signed residual is ≥ 0 and correlates positively (Spearman ρ > 0.5) with $\text{BSM} - \bar E$. If the reference shows $V_R - 8 > 2e_{\rm ref}$ at σ = 0.10, the OE-10 claim "converged value = intrinsic" is refuted.
- **H-OE20-4:** zero-dividend calls with r ≥ 0 give CRR = BSM to within 1e-12·S (M2A I3), and the reference agrees with BSM within I-EU.

Unstable references are **unresolved**, never passes.

---

## 7. Acceptance criteria (OE-20 exit)

1. QL-T pin re-verified by hash. The convention check on `utilities.cpp` (continuous compounding) is done or its pending status is recorded.
2. All gating QL vectors (Q1–Q4, Q8–Q10) and all §5 invariants pass on the reference.
3. Three refinements are reported for every grid point, with $V_1, V_2, V_3, V_R, e_{\rm ref}, p$ and the stability verdict.
4. The CRR comparison table by regime × N × metric follows §6.3, with worst cases and signed residuals. H-OE20-1…4 each come with a verdict and supporting evidence.
5. The harness is deterministic and offline; an optional QuantLib cross-run may be added only behind a flag.
6. Existing CTest/pytest suites are unchanged and passing. The core build gains no new required dependency.

## 8. Assumptions and limitations
1. A constant-coefficient Black–Scholes PDE with continuous yield matches the M2A model exactly. Discrete dividends are out of scope (OE-50).
2. Richardson extrapolation assumes the asymptotic regime. The stability rules in §3.7 detect violations but cannot prove convergence.
3. The QL vectors are literature/engine values transcribed in a test file and depend on QL's convention choices (Actual360/365F, expired-at-T=0). The alignment in §2 is required, and Q11 is excluded.
4. The GJ/Ju 3-decimal vectors have uncertain provenance (pending), so they are non-gating.
5. PSOR cost grows with J. L3 (1,601 × 800) per point × 1,800 points × (price + 2 vega bumps) is a heavy batch, so OE-20 SHOULD cache by (inputs, level, solver version).

---

## 9. Dated Errata & Verification Addendum (`OE-20-CORR-R1`, 2026-12-27)

1. **QuantLib `d3c77695` `QdPlusAmericanEngine` separation (`§4`, `§7` item 2):** Inspection of pinned `test-suite/americanoption.cpp:1899-2142` (`testQdAmericanEngines`) confirmed that `edgeTestCases[]` (`Q4a`, `Q4b`, `Q8`, `Q12`) are cached outputs of `QdPlusAmericanEngine` (an analytical boundary approximation, line 2099), not the converged fixed-point engine `QdFpAmericanEngine`. Accordingly, `Q4a`, `Q4b`, `Q8`, and `Q12` are **non-gating** approximation outputs (reported quantitatively with solver health checks); the strictly **gating** QuantLib vectors are `Q1–Q3`, `Q9`, `Q10`, and exact boundaries `Q5–Q7` (`Q11` remains excluded for the `T = 0` convention mismatch).
2. **QuantLib compounding convention (`§2`, `§7` item 1):** **Verified** against pinned `test-suite/utilities.cpp:75-97` and `ql/termstructures/yield/flatforward.hpp:41-61` (`Compounding compounding = Continuous` default across all `FlatForward` constructors), matching M2A/OE-20 continuous `r` and `q` exactly.
3. **GJ/Ju provenance (`§4`, `§8` item 4):** **Verified** in pinned `test-suite/americanoption.cpp:463-468` (Ju 1999 analytical approximation); remains **untested and non-gating** in OE-20.
4. **Regime precedence & negative-rate M-matrix check (`REV-OE-00-DOM`, `§3.3`, `§6.2`):** Regime assignment follows strict precedence `R4 (low-vol/high-carry) > R3 (exercise-dominated) > R5 (nonpositive rate: R5-short T < 7/365 vs R5-std T >= 7/365) > R2 (short-dated T < 7/365) > R1 (standard)`. The explicit M-matrix check `1 + theta * dtau * r > 0` flags `unstable_m_matrix` and early-aborts PSOR if violated (or if `|r*T| > 200` / `|q*T| > 200` overflows discount factors).
5. **PSOR stopping guard (`D1`, `§3.5`):** Keeping `omega = 1.2` and `tol = 1e-12 * max(S, K)` unchanged, PSOR applies a **per-node** sub-ULP rounding filter (`32 * eps * max(|nv|, K)`) so large far-field call values (`S_{2J} ~ 8.9e4`) cannot prematurely halt convergence near spot, paired with consecutive-sweep Aitken hysteresis (`sweeps >= 2`, `rho = max(rho_curr, rho_prev)`).
