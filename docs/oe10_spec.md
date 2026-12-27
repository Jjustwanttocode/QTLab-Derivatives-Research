# OE-10 Frozen Pre-Analysis Specification: Telling an American IV Root Apart from a Reliable IV

- **Task:** `OE-00-RES` (parent `OE-00`), feeding `OE-10`. **Workstream:** `options-pricing`
- **Branch / base revision:** `shared/OE-00-local-integration` @ `f05316a` (M2A `c08d53c` + M2B `a51d3e8`)
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Status:** **Proposed frozen pre-analysis specification.** It takes effect when Lead accepts `PROP-OE10-SPEC`.
- **Freeze statement:** This document was written before any OE-10 code and before the stress grid in §5.3 was run. Its only numerical inputs are the named failing case, its adjacent strikes, six controls and the existing `test_iv` grid. These ran against the unchanged M2A binary (`SHA-256 897819058cc3e8e052add504db057cb7cfb60fd7df976081ab4e4a385b5a0723`) and are listed in §2 and §6. A throwaway dev-only prototype of the §4 rule was also run on those same cases (§6.1). No market data was read, and no stress-grid outcome was computed. Thresholds in §4 change only through a dated Lead-approved amendment made **before** the stress grid is run.
- **Out of scope:** changing the M2A pricing estimator, Brent constants, bracket rules, reason codes, or any default output byte. The CLI/bridge wiring belongs to OE-11 (`bsm_cli.cpp`, `pricer_bridge.py`), and OE-10 coordinates with it.
- **RC1 provenance note (2026-12-28):** Release candidate branch `shared/RC1-001-m2a-oe11-oe10` replays `OE-11` (`e70e68f`, `ea65f1e`) and `OE-10` (`3f8b467`, `cbea38a`) directly onto `M2A` (`c08d53c`), without `M2B` or `OE-20..OE-60` (which remain subsequent releases; see [docs/release_replay_plan.md](release_replay_plan.md)). All original `2026-12-27` frozen `oe10.v1` thresholds, methodology, and `[^oe10-w4-note]` disclosures below are preserved verbatim; exact-head review of RC1 is tracked under `REV-RC1-*`.

Normative keywords **MUST / MUST NOT / SHOULD** follow RFC 2119. Notation follows `docs/m2a_spec.md`: $A_n, E_n$ are the raw CRR American/European root values, and $\bar A,\bar E$ are the $(N,N+1)$ averages. $P_N(\sigma)=\max(\text{BSM}(\sigma)+\bar A-\bar E,\ \text{intrinsic})$ is the M2A estimator. Vega is quoted per 0.01 vol.

---

## 1. Primary sources and the question

| Source | What it establishes for OE-10 |
| :- | :- |
| SciPy `scipy.optimize.brentq` reference documentation | Brent's method needs a continuous `f` with `f(a)` and `f(b)` of opposite signs. That condition guarantees convergence to **a** root in `[a,b]`, but it does not make the root unique. Convergence is judged in `x` (`xtol + rtol·|x|`). |
| R. P. Brent (1973), *Algorithms for Minimization without Derivatives*, ch. 4; Numerical Recipes `zbrent` | `cpp/src/implied_vol.cpp` lines 179–244 implement this form. `OK` means `|xm| <= tol1` or `|f(b)| <= 1e-10`. That is a statement about **numerical convergence**, not about economic identification. |
| `docs/m2a_spec.md` §1.4, §2.4 (monotonicity caveat), §2.6 | The American estimator is only "near-monotone". Where the lattice is flat, σ is weakly identified. The identifiability domain is defined only on synthetic grids as `vega(σ_true) >= 1e-5·S`, which is unknown for a market quote. |
| `cpp/src/american.cpp` lines 173–185 | $P_N = \max(\text{BSM} + \tfrac12[(A_N-E_N)+(A_{N+1}-E_{N+1})],\ I)$. |
| F. Diener & M. Diener (2004), *Mathematical Finance* 14(2); D. Leisen & M. Reimer (1996), *Applied Math. Finance* 3 | The CRR European error $\text{BSM}-E_n$ is $O(1/n)$ and **oscillates**. Its sign and size depend on where the strike falls relative to the lattice nodes, a phase that varies continuously with σ. This is the second, analytic derivation in §2.3. |

**Question.** The baseline example is a put with S=100, K=108, T=1, r=0.05, q=0 and σ=0.10. It prices at $P_{500}=8.000676238435329$, and inverting that price gives `OK` with IV 1.1281% (N=500), 8.0808% (N=1000) or 10.2613% (N=2000). The input vega of 0.02353 per point clears the legacy `1e-5·S = 0.001` threshold. Why does this happen, and which observable signals separate such roots from reliable IVs?

---

## 2. Root-cause analysis (reproduced; all values from the M2A binary)

### 2.1 Baseline probe (exact `check_baseline.py --cache` output)

Command: `..\repo\.venv\Scripts\python.exe -B .\.agents\skills\qtlab-engine\scripts\check_baseline.py --cache` from `repo-oe`. It exited with code 0.

| Item | Value |
| :- | :- |
| target `price` (σ=0.10, N=500) / `intrinsic` / `vega` | `8.000676238435329` / `8.0` / `0.02353376007315955` |
| IV N=500 / 1000 / 2000 (all `OK`) | `0.011281143445097307` / `0.08080820536766321` / `0.10261340020840226` |
| residuals | `-2.55e-11` / `-5.95e-12` / `-5.38e-11` |
| Brent iterations; σ_lo | 23 / 19 / 25; `0.0044721` / `0.0031623` / `0.0022361`; σ_hi = 5.0 |

### 2.2 Decomposing the estimator at the target and at the returned root (N=500)

| Quantity | σ = 0.10 (input) | σ̂ = 0.0112811 (returned root) |
| :- | --: | --: |
| `crr_american_price` $\bar A$ | **8.0 (= intrinsic, bitwise)** | **8.0 (= intrinsic, bitwise)** |
| `crr_european_price` $\bar E$ | 5.553861080099306 | 2.7353079738587 |
| `bsm_european_price` | 5.554537318534635 | 2.735984212268491 |
| CV shift $\text{BSM}-\bar E$ | **6.76238435329e-4** | **6.76238409792e-4** |
| $P_N - I$ (time value above intrinsic) | 6.76238435329e-4 | 6.76238409792e-4 |
| `intrinsic_floor_applied` | false | false |
| FD vega (per 0.01) | 0.02353 | **0.002036 (also passes 0.001)** |

**Finding F1 (exercise region).** At both σ values the raw root node of **both** lattices $N$ and $N+1$ is exercised ($\bar A = I$ bitwise). The estimator then reduces exactly to
$$P_N(\sigma) = I + \underbrace{\big(\text{BSM}(\sigma) - \bar E(\sigma)\big)}_{\varepsilon_E(\sigma,N)}.$$
The whole "time value" of 6.76e-4 is the European lattice discretization error added by the control variate. It carries no information about early-exercise value.

**Finding F2 (it is noise, not value).** At σ = 0.10 the time value shrinks with N as 6.762e-4 (N=500), 2.595e-4 (1000), 1.098e-4 (2000), 4.33e-5 (5000) and 2.14e-5 (20000). $\bar A = 8.0$ exactly at every N. The input sits in the lattice immediate-exercise region for all σ ≤ σ_ex(N), where σ_ex = 0.1030 at N=500, 0.1025 at 1000 and 0.1020 at 2000 (0.0005 scan). This agrees with S=100 lying inside the continuous-time exercise region for σ ≲ 0.102, so the converged American value would be exactly intrinsic. OE-20's independent FD reference MUST confirm this (hypothesis `H-OE20-3`).

**Finding F3 (multiple roots).** Scanning σ ∈ [0.0025, 0.2] in steps of 0.0005, $f(\sigma) = P_N(\sigma) - 8.000676238435329$ changes sign **9 times at N=500**, **21 times at N=1000** and **7 times at N=2000**. At N=500 the brackets are 0.0110–0.0115, then eight between 0.0875 and 0.1035. Over σ ≤ 0.09 the CV shift ranges over [−1.8e-11, 3.20e-3] at N=500, [−1.8e-11, 1.59e-3] at N=1000 and [8.4e-12, 7.97e-4] at N=2000. The amplitude halves as N doubles, as the $O(1/N)$ theory predicts. Brent's bracket $[\sigma_{lo}, 5]$ satisfies the sign condition, so the method converges legitimately to **whichever** crossing its iterates reach first. Same-grid inversion (N=500 quote at N=500) does **not** recover σ_true = 0.10: it returns 0.01128.

**Finding F4 (why the vega gate passes).** The FD vega uses $h=\min(0.01,\sigma/2)$. At σ = 0.10 the up-bump σ+h = 0.11 lies **outside** the exercise region and the down-bump 0.09 lies inside, so the central difference measures the kink at σ_ex ≈ 0.103, not a slope in the flat region. Adjacent strikes confirm that the gate's outcome is decided by where the bump window falls:

| K (σ=0.10, N=500) | $P-I$ | $\bar A=I$? | vega (per 0.01) | IV N=500 / 1000 / 2000 | legacy vega ≥ 0.001? |
| --: | --: | :-: | --: | :- | :-: |
| 104 | 6.27e-1 | no | 0.2892 | 0.100000 / 0.099999 / 0.099998 | yes (correct) |
| 106 | 1.47e-1 | no | 0.1697 | 0.100000 / 0.100014 / 0.100008 | yes (correct) |
| 107 | 2.97e-2 | no | 0.08345 | 0.100000 / 0.099994 / 0.099961 | yes (correct) |
| **108** | **6.76e-4** | **yes** | **0.02353** | **0.011281 / 0.080808 / 0.102613** | **yes (false accept)** |
| 109 | 6.92e-4 | yes | −0.000247 | 0.015746 / 0.110509 / 0.110118 | no |
| 110 | 7.61e-4 | yes | −0.000269 | 0.020693 / 0.026637 / 0.117557 | no |
| 112 | 9.68e-4 | yes | −0.0000335 | 0.032427 / 0.131928 / 0.131680 | no |

At the returned root the FD vega is 0.002036, so a gate applied at σ̂ (the only σ known for a market quote) also accepts.

**Finding F5 (quote sensitivity at a fixed grid, N=500).** Half-cent and smaller perturbations of the quote move the IV by up to 9.3 vol points:

| ΔP | −6e-4 | −5e-4 | −1e-4 | +1e-4 | +5e-4 | +1e-3 | +5e-3 | +1e-2 | +5e-2 |
| :- | -: | -: | -: | -: | -: | -: | -: | -: | -: |
| IV | 0.83887% | 0.91841% | 1.09465% | 1.16078% | 8.53998% | 10.35714% | 10.43662% | 10.52746% | 11.02482% |

Local slope at σ̂ by bump h (per 0.01): 0.002209 (h=1e-5), 0.002786 (1e-4), 0.002967 (1e-3) and 0.002154 (5e-3). The slope is positive but small, and it changes by 35% across bump sizes.

**Finding F6 (general mechanism; controls).** The same signature, $\bar A = I$ and $P-I = \text{BSM}-\bar E$ bitwise, appears in a deep-ITM call (S=100, K=80, T=1, r=0.02, q=0.08, σ=0.10): IV 0.1151 / 0.2264 / 0.2259. It also appears in a negative-rate call (K=80, r=−0.01, q=0: 0.1034 / 0.1283 / 0.1314) and a 7-day put (K=108, σ=0.25: 0.2469 / 0.2637 / 0.2639). None of the controls is in the exercise region, and each has refinement gaps ≤ 2e-5. The controls are the M2A V1 put (0.2 / 0.200012 / 0.200018), a 30-day put with q=0.03 (0.25 / 0.250008 / 0.250011) and a zero-dividend call with r≥0 (exactly 0.2 at every N).

### 2.3 Second, independent derivation

The result follows from algebra alone, independently of the numbers above. In the immediate-exercise region $A_N = A_{N+1} = I$, so $P_N - I = \text{BSM} - \bar E = \varepsilon_E$. By Diener & Diener (2004), $\varepsilon_E(\sigma, n) = \frac{1}{n}\,g\big(\sigma, \{\phi_n(\sigma)\}\big) + O(n^{-3/2})$, where $\{\phi_n\}$ is the fractional position of $\ln(K/S)$ on the node lattice ($\propto \ln(K/S)/(2\sigma\sqrt{T/n})$). Smoothing over $(N, N+1)$ damps but does not remove the dependence on that phase. As σ varies, $\{\phi_n(\sigma)\}$ sweeps through [0,1) many times, so $\varepsilon_E$ oscillates in σ with amplitude $O(1/N)$. Any quote $P \in (I,\ I + \max_\sigma \varepsilon_E]$ therefore has several roots in the flat region, and their locations depend on $N$. **Prediction:** the ambiguous band above intrinsic shrinks about as $1/N$, consistent with F3's measured 3.20e-3, 1.59e-3 and 7.97e-4. The prediction would be **disproved** if refinement left the band constant or increased it.

### 2.4 Conclusion

Here, `OK` certifies only that Brent found a sign change of the **discrete** estimator. In the immediate-exercise region the converged American price is flat in σ, so σ is **not identified**: every σ ≤ σ_ex gives value $I$. The lattice adds an $O(1/N)$ oscillating control-variate artifact, and Brent inverts that artifact. The legacy vega gate passes or fails depending on whether the FD bump straddles σ_ex. It therefore cannot detect the problem, whether it is evaluated at σ_true or at σ̂.

---

## 3. Candidate methods compared

| Method | Verdict | Counterexample / reason |
| :- | :- | :- |
| **B0 Naive vega gate**: accept iff FD vega(σ̂) ≥ 1e-5·S | Baseline only. MUST be reported alongside every result. | False-accepts K=108 at σ̂ (0.002036) and at σ_true (0.02353). False-rejects nothing in F6's controls. Its outcome depends on where the bump falls relative to the kink at σ_ex (F4). |
| B1 Raise the vega threshold (e.g. 0.03) | Rejected | K=108 still passes at 0.02 but fails at 0.03. A threshold tuned to one case is not a rule. It also rejects legitimate low-vega short-dated near-ATM quotes. |
| B2 Restrict the bracket to exclude σ < σ_lo′ | Rejected | It changes default M2A behaviour (frozen) and does not address roots at 0.0875–0.1035. |
| B3 Remove the control variate in the exercise region | Out of scope for OE-10 (estimator change, frozen contract) | It would make $P_N \equiv I$ there and turn the case into `AT_LOWER_BOUND`/`BELOW_SIGMA_FLOOR`. It is candidate input for a later versioned estimator. OE-20 measures the bias first (H-OE20-3). |
| **M1 Multi-signal diagnostic (§4)** | **Chosen**, opt-in only | It combines the structural signal F1 (exercise region at σ̂), uniqueness (F3), cross-grid stability (F2/F3), consistency across bump sizes (F5) and quote sensitivity (F5). Each targets a mechanism derived in §2, not a fitted cutoff. |

---

## 4. Frozen diagnostic definition (`oe10.v1`)

### 4.1 Computed quantities

These are computed only when diagnostics are requested and the legacy result is `OK`. Inputs are style, type, S, K, T, r, q, P, N and the legacy result (σ̂, σ_lo, σ_hi, LB, intrinsic I). Every model call uses the **unchanged** M2A functions.

| ID | Field | Definition |
| :- | :- | :- |
| D1 | `exercise_region_at_iv` | American: `true` iff the raw root values satisfy $A_{N_{\rm eff}}(\hat\sigma) = I$ **and** $A_{N_{\rm eff}+1}(\hat\sigma) = I$ exactly, tested individually (not via the average). European: `null`. |
| D2 | `time_value`, `lower_bound_gap` | $P - I$; $P - LB$. |
| D3 | `cv_shift_at_iv` | American: $\text{BSM}(\hat\sigma) - \bar E(\hat\sigma)$. European: `null`. |
| D4 | `iv_refined`, `iv_refined_reason`, `iv_refined_steps`, `iv_refinement_gap` | American: legacy `implied_vol` on the **same P** with $N_r = \min(2N, 20000)$; if $N = 20000$, then $N_r = 10000$ and flag `REFINED_COARSER`. Gap = $|\hat\sigma_{N_r} - \hat\sigma|$, or `null` if the refined result is not `OK`. European: `null`. |
| D5 | `model_gap_refined` | American: $|P_{N_r}(\hat\sigma) - P|$. European: `null`. |
| D6 | `slopes_per_volpt` | $0.01\,[m(\hat\sigma+h) - m(\hat\sigma-h)]/(2h)$ for $h \in \{10^{-4}, 10^{-3}, 10^{-2}\}$, with each $h$ clipped to $\le \hat\sigma/2$; also `slope_min`, `slope_max`. Here $m$ is the style's model (BSM or $P_N$). |
| D7 | `scan_sign_changes`, `scan_root_brackets`, `scan_roots_spread` | Evaluate $f(\sigma) = m(\sigma) - P$ on the fixed grid $G = \{\sigma_{lo}(\sigma_{hi}/\sigma_{lo})^{k/127}: k=0..127\}$, which spans the legacy final bracket. Count sign changes (a value exactly 0 counts as its own root). List the first 8 bracketing intervals. The spread is the largest bracket midpoint minus the smallest. |
| D8 | `iv_interval` | Legacy `implied_vol` at $P-\delta$ and $P+\delta$ with $\delta = 0.005$ (half of a $0.01 tick): `{"delta":0.005,"iv_minus":…,"reason_minus":…,"iv_plus":…,"reason_plus":…}`. |
| D9 | `fd_vega_at_iv` | American: `american_crr_evaluate(..., σ̂, N).vega`. European: BSM vega. Per 0.01. |

### 4.2 Frozen classification (`identifiability`)

The thresholds are justified as follows. 1e-3 (0.1 vol pt) is the IV resolution that matters in this project; M2A's naive-European put bias is +0.15 vol pt. 1e-2 (1 vol pt) is an error large enough to change the VRP-scale conclusions of M2A H2/H3. δ = 0.005 is half a tick. The factor 4 in U4 requires the price signal to exceed the measured grid noise by a margin.

1. **`unidentified`** if **any** of:
   - **U1 `EXERCISE_REGION`**: D1 true (American).
   - **U2 `MULTIPLE_ROOTS`**: D7 sign changes ≥ 3 **and** spread > 1e-2.
   - **U3 `GRID_UNSTABLE`**: American and (refined reason ≠ `OK` or refinement gap > 1e-2).
   - **U4 `SIGNAL_BELOW_NOISE`**: American and `lower_bound_gap` ≤ 4 × `model_gap_refined`.
2. else **`weak`** if **any** of:
   - **W1 `GRID_SENSITIVE`**: refinement gap > 1e-3.
   - **W2 `NEARBY_ROOTS`**: sign changes ≥ 3 and spread ≤ 1e-2.
   - **W3 `SLOPE_INCONSISTENT`**: `slope_min` ≤ 0 or `slope_max` > 2 × `slope_min`.
   - **W4 `QUOTE_SENSITIVE`**: either side of D8 not `OK`, or `iv_plus − iv_minus` > 2e-2.[^oe10-w4-note]
   - **W5 `LOW_VEGA`**: D9 < 1e-5·S (the legacy gate, kept as one signal).
   - **W6 `REFINED_COARSER`**: from D4.
3. else **`reliable`**.
4. If the legacy reason is not `OK`, the classification is **`not_applicable`** and all fields D1–D9 are `null`.

`flags` lists every triggered code in the order above. Consumers, including smile and risk, MUST treat `unidentified` as an abstention (no IV). They SHOULD carry `weak` together with its `iv_interval`.

Prediction for the named case, which must hold (test T1): U1 = true, U3 = true (gap 0.0695), U2 = true (expected), U4 = true (6.76e-4 ≤ 4 × 3.28e-4), so the class is `unidentified`. Prediction for V1 (test T2): U1 false, 1 sign change, gap 1.8e-5, consistent slopes, and interval width ≈ 2·0.005/0.375 vol pt ≈ 2.7e-4 < 2e-2, so the class is `reliable`.

### 4.3 Opt-in interface; default output 100% unchanged

- **C++ API (new, additive):** `IvDiagnostics implied_vol_diagnostics(ExerciseStyle, OptionType, S, K, T, r, q, P, int steps, const ImpliedVolResult& legacy);`. It is a separate function in a separate translation unit (`cpp/src/iv_diagnostics.cpp`, `cpp/include/qtlab/iv_diagnostics.hpp`). `implied_vol(...)`, `american_crr_price(...)`, `american_crr_evaluate(...)` and `ImpliedVolResult` MUST stay unchanged in signature and bitwise behaviour. D1 needs the raw $A_N, A_{N+1}$, so OE-10 adds an internal, header-private accessor (`american_crr_raw(...)`) that reuses `crr_lattice` without changing any existing output.
- **CLI (OE-11 wires it):** a new flag `--iv-diagnostics` (no value) is allowed only with `--mode iv` and is otherwise `ok:false`, exit 2. Without the flag, stdout is byte-identical to M2A.
- **NDJSON:** a new optional key `"diagnostics"` takes a JSON boolean and is allowed only when `mode == "iv"`. `false` or absent means the legacy line. Any other type or mode is `INVALID_REQUEST`.
- **Response:** the exact legacy IV object, byte-identical through `"warnings":[...]`, followed by one appended key:
  ```json
  "diagnostics":{"version":"oe10.v1","identifiability":"unidentified","flags":["EXERCISE_REGION","MULTIPLE_ROOTS","GRID_UNSTABLE","SIGNAL_BELOW_NOISE","GRID_SENSITIVE","QUOTE_SENSITIVE"],"exercise_region_at_iv":true,"time_value":0.000676238435329,"lower_bound_gap":0.000676238435329,"cv_shift_at_iv":0.000676238409792,"iv_refined":0.08080820536766321,"iv_refined_reason":"OK","iv_refined_steps":1000,"iv_refinement_gap":0.06952706192256591,"model_gap_refined":0.0003276833558292225,"slopes_per_volpt":{"h_1e-4":0.0027855726886905074,"h_1e-3":0.0029669787194830377,"h_1e-2":0.0020357852494613956},"slope_min":0.0020357852494613956,"slope_max":0.0029669787194830377,"scan_sign_changes":3,"scan_root_brackets":[[…],[…],[…]],"scan_roots_spread":0.09046127586080724,"iv_interval":{"delta":0.005,"iv_minus":null,"reason_minus":"SUB_INTRINSIC","iv_plus":0.10436621663566639,"reason_plus":"OK"},"fd_vega_at_iv":0.0020357852494613956}
  ```
  The values come from the dev-only prototype in §6.1. Only the key order is normative. The `h_1e-2` key holds the slope at the clipped bump h = σ̂/2 = 0.00564, so the key names the *requested* h.
- **Reason codes:** the 13 legacy `reason_code` strings and their precedence MUST be unchanged. Diagnostics never turn `OK` into another code.
- **Cost bound:** at most 2 refined plus 2 interval inversions, 128 scan evaluations, 6 slope evaluations and 1 vega evaluation per request. These are reported in the OE-11 timing harness.

---

## 5. Grids (frozen before any outcome on them is viewed)

### 5.1 Ground-truth labels (independent of the rule's internals)

- **Round-trip (primary):** $P = P_{500}(\sigma_{\rm true})$ for American, or BSM for European. $\hat\sigma$ is the legacy IV at N=500. The point is **`recoverable`** iff the legacy result is `OK` and $|\hat\sigma - \sigma_{\rm true}| \le 10^{-3}$. The rule never sees σ_true.
- **Quote-noise (secondary):** $P' = P \pm 0.005$ (skipped if $P' \le 0$). The point is recoverable iff $|\hat\sigma(P') - \sigma_{\rm true}| \le 10^{-2}$.
- **Same-grid vs cross-grid (reported separately, as the roadmap requires):** same-grid recovery is defined above. For cross-grid, the fixed quote $P_{500}(\sigma_{\rm true})$ is inverted at N ∈ {1000, 2000}, and $|\hat\sigma_N - \hat\sigma_{500}|$ is reported. This is descriptive only, because it shares ingredients with D4.

### 5.2 Development grid (calibration and debugging; thresholds may change only by Lead amendment before §5.3 runs)

The grid is the existing `docs/m2a_spec.md` §2.6 grid: S=100; call/put; K ∈ {80,95,100,105,120}; T ∈ {7/365, 30/365, 45/365, 1.0}; (r,q) ∈ {(0.05,0),(0.05,0.04),(0,0),(0.02,0.08)}; σ ∈ {0.10,0.25,0.60,1.20}. That is 640 points per style at N=500. The named case and K ∈ {104,106,107,109,110,112} at σ=0.10 (T=1, r=0.05, q=0) are added.

### 5.3 Stress grid (confirmatory; disjoint from §5.2 in every axis)

S=100; call/put; **K ∈ {70, 90, 98, 103, 108, 115, 140}**; **T ∈ {1/365, 3/365, 14/365, 0.25, 0.5, 2.0}**; **(r,q) ∈ {(0.06,0), (0,0.03), (−0.01,0), (−0.005,0.02), (0.08,0), (0.03,0.06), (0.045,0.045)}**; **σ ∈ {0.03, 0.08, 0.15, 0.35, 0.80}**. That is 2 × 7 × 6 × 7 × 5 = **2,940 points per style**, with American primary and European secondary, all at N=500. The grid covers calls, puts, short maturities, dividends (including q > r and q = r), nonpositive rates, and deep ITM/OTM strikes. Points where the price itself fails (`NUMERICAL_FAILURE`, e.g. a lattice-stability cap) are excluded and counted by reason.

### 5.4 Historical legs

The rule is run on the 2,269 cached M2A legs (`outputs/m2a/m2a_leg_results.csv`, inputs as frozen there). Counts by class and flag are reported per cohort and type, labelled **exploratory**. No study estimate is changed.

---

## 6. Pre-registered tests and acceptance criteria (disprovable)

| ID | Test | Pass condition |
| :- | :- | :- |
| T1 | Named case (S=100, K=108, T=1, r=0.05, q=0, σ=0.10, N=500, P=8.000676238435329) | `identifiability = unidentified`, with `EXERCISE_REGION` and `GRID_UNSTABLE` in the flags. |
| T2 | Controls: V1 put; 30-day put with q=0.03; zero-dividend call; K=104/106/107 at σ=0.10 | all `reliable`. |
| T3 | Legacy invariance | All existing CTest suites pass unchanged (`test_iv` 6,879 checks; 640-point grids; identifiable tolerances). The M1 golden vector and the M2A CLI goldens are byte-identical without the flag. A batch line without `diagnostics` is byte-identical to M2A. |
| T4 | Stress, primary label: multi-signal `reliable` | false-accept rate (accepted ∧ ¬recoverable) / accepted ≤ **0.5%**, **and** max accepted $|\hat\sigma - \sigma_{\rm true}|$ ≤ **1e-2**. |
| T5 | Stress: false alarms | (¬reliable ∧ recoverable) / recoverable ≤ **10%** overall and ≤ **1%** on the near-ATM subset (|ln K/S| ≤ 0.05, T ≥ 14/365, σ ≥ 0.08). |
| T6 | Not a reject-all rule | `reliable` ≥ **50%** of recoverable points. |
| T7 | Versus baseline B0 on the same points | Report the B0 false-accept count, false-alarm count and max accepted error. **H-OE10**: the multi-signal false-accept count is strictly below B0's. If both are 0, the result is recorded as the valid negative finding "naive gate sufficient on this grid". If multi-signal ≥ B0 > 0, H-OE10 is **refuted**. |
| T8 | Quote-noise label (secondary) | Report the same metrics; not gating. |
| T9 | Mechanism check (§2.3 prediction) | The ambiguous band $\max_{\sigma\le0.09}(\text{BSM}-\bar E)$ for the named case decreases monotonically over N ∈ {500, 1000, 2000, 4000}. A non-decrease refutes the derivation. |
| T10 | Determinism | Bitwise-identical diagnostics across runs and between single and batch modes. |

Every report MUST list accepted errors, rejected cases, false alarms and the worst cases (inputs, σ_true, σ̂, flags).

### 6.1 Dev-only prototype (named case and §5.2 extras; the stress grid was not touched)

A throwaway Python prototype of §4 drove the unchanged M2A binary through `--batch-stdin` (`scratch/oe10_proto_dev.py`, not committed). For D1 it used the smoothed `crr_american_price == intrinsic`; the implementation MUST test the raw $A_N, A_{N+1}$ individually. Results at N=500, from the round trip at σ_true:

| Case | σ̂ | class | flags | refinement gap | scan sign changes / spread | `iv_interval` (±0.005) |
| :- | -: | :- | :- | -: | :- | :- |
| **Named put K=108** | 0.011281 | **unidentified** | EXERCISE_REGION, MULTIPLE_ROOTS, GRID_UNSTABLE, SIGNAL_BELOW_NOISE, GRID_SENSITIVE, QUOTE_SENSITIVE | 0.069527 | 3 / 0.0905 | `SUB_INTRINSIC` / 0.104366 |
| put K=104 | 0.100000 | reliable | — | 9.0e-7 | 1 / 0 | 0.099828 / 0.100171 |
| put K=106 | 0.100000 | reliable | — | 1.44e-5 | 1 / 0 | 0.099731 / 0.100266 |
| put K=107 | 0.100000 | reliable | — | 6.2e-6 | 1 / 0 | 0.099506 / 0.100471 |
| put K=109 | 0.015746 | unidentified | EXERCISE_REGION, MULTIPLE_ROOTS, GRID_UNSTABLE, SIGNAL_BELOW_NOISE, … | 0.094763 | 3 / 0.0980 | `SUB_INTRINSIC` / 0.111989 |
| put K=110 | 0.020693 | unidentified | EXERCISE_REGION, MULTIPLE_ROOTS, SIGNAL_BELOW_NOISE, GRID_SENSITIVE, QUOTE_SENSITIVE, LOW_VEGA | 0.005944 | 3 / 0.0995 | `SUB_INTRINSIC` / 0.119359 |
| put K=112 | 0.032427 | unidentified | EXERCISE_REGION, MULTIPLE_ROOTS, GRID_UNSTABLE, SIGNAL_BELOW_NOISE, …, LOW_VEGA | 0.099501 | 3 / 0.1003 | `SUB_INTRINSIC` / 0.133411 |
| V1 put (σ=0.2) | 0.200000 | reliable | — | 1.22e-5 | 1 / 0 | 0.199867 / 0.200133 |
| 30-day put q=0.03 (σ=0.25) | 0.250000 | reliable | — | 7.6e-6 | 1 / 0 | 0.249561 / 0.250439 |
| call q=0 r=0.05 (σ=0.2) | 0.200000 | reliable | — | 2.2e-13 | 1 / 0 | 0.199867 / 0.200133 |

Compared with B0 (FD vega at σ̂ ≥ 0.001): B0 accepts K=108 (0.002036) and K=109 (0.001269), both false accepts, and correctly rejects K=110 and K=112. Several signals hit each unidentified case independently, so the rule does not hang on a single threshold. This dev evidence calibrates nothing beyond confirming the predictions in §4.2. T4–T7 are decided only on §5.3.

**Counterexamples the rule may face, to be reported and not tuned away:**
- (a) A legitimate deep-ITM quote just outside the exercise region with tiny time value. U4 may abstain; that is correct behaviour when signal ≤ noise.
- (b) Short-dated near-ATM quotes where 2N refinement moves σ̂ by between 1e-3 and 1e-2 because of lattice convergence, without non-uniqueness. These are classed `weak`, not `unidentified`.
- (c) Zero-dividend calls with r ≥ 0. The American price equals BSM (I3), so diagnostics must be `reliable` whenever BSM vega is adequate.
- (d) r < 0 calls and q > r puts with genuine early exercise.

---

## 7. `test_iv.cpp` vs `docs/m2a_spec.md` §2.6 discrepancy (dated note, 2026-12-27)

**Observed** in a fresh run of `..\repo\build\Release\test_iv.exe`, the M2A build that matches binary SHA `897819…0723`. The run exited 0 with 6,879 checks and 0 failures:

- European: 640 points, 552 identifiable, 88 non-identifiable. Of the non-identifiable points, **44 are `OK` and 44 are `AT_LOWER_BOUND`**; 0 are `BELOW_SIGMA_FLOOR` and 0 are other codes. Worst |σ err| = 4.83e-11, worst residual = 8.57e-10, max iterations = 20.
- American: 640 points, 541 identifiable, 99 non-identifiable. Of the non-identifiable points, **57 are `OK` and 42 are `AT_LOWER_BOUND`**; 0 are `BELOW_SIGMA_FLOOR`. Worst |σ err| = 2.19e-10, worst residual = 7.88e-10, max iterations = 20.
- Ordering `iv_euro ≥ iv_amer − 1e-6`: 540 identifiable pairs compared with **0 violations**. On the non-identifiable domain, 58 pairs were compared and **6 differed** on a flat price region (`plateau-diffs`).

**Spec text (§2.6) says:** non-identifiable points MUST return `OK` with residual ≤ 1e-10·S, **or** `BELOW_SIGMA_FLOOR`. The prototype reported 12/640 (Euro) and 8/640 (Amer) `BELOW_SIGMA_FLOOR`. The ordering invariant is stated for **every** leg where both are `OK`, with violations reported.

**Explanation.** For deep-ITM grid points the model price at the input σ carries no representable time value, so P ≤ LB + tol_b. §2.3 precedence evaluates rule 6 (`AT_LOWER_BOUND`) **before** rule 9 (`BELOW_SIGMA_FLOOR`). The implementation follows §2.3 correctly, and the test (lines 380–383) accepts `AT_LOWER_BOUND` with that justification. The §2.6 sentence was written from a prototype that apparently did not apply rule 6 first. For ordering, the test enforces the invariant only on the identifiable domain (lines 416–438) and prints non-identifiable diffs without asserting them.

**Proposed contract note (amendment text for Lead review; the frozen M2A history is not rewritten):**
> *M2A §2.6 erratum (2026-12-27, OE-10):* On the non-identifiable domain a round-trip point MAY also return `AT_LOWER_BOUND` (rule 6 precedes rule 9 under §2.3). The accepted set is {`OK` with residual ≤ 1e-10·S, `BELOW_SIGMA_FLOOR`, `AT_LOWER_BOUND`}. The invariant $\hat\sigma_E \ge \hat\sigma_A - 10^{-6}$ is **asserted** on pairs where both styles are identifiable and both are `OK`. On non-identifiable pairs it is **reported, not asserted**, because both IVs are then roots of flat or plateau price functions. Reference counts: Euro 44/88 and Amer 42/99 `AT_LOWER_BOUND`; ordering 0/540 identifiable violations and 6/58 non-identifiable plateau diffs.

OE-10 MUST add a CTest assertion that pins these exact counts, so that any drift is visible. It MUST NOT change the legacy test's pass criteria.

---

## 8. Assumptions and limitations

1. The ground truth is synthetic round-trip recovery under the M2A model. It does not show that a market quote's "true" σ exists.
2. The thresholds in §4.2 are chosen a priori from the mechanisms in §2, not optimised. A threshold change requires a dated amendment **before** §5.3 runs.
3. Continuous q, as in M2A. Discrete dividends are out of scope (OE-50).
4. Diagnostics cost about 150–300 extra lattice evaluations per quote and are opt-in. Throughput is measured under OE-11.
5. F2's statement that the converged value at σ=0.10 is exactly intrinsic is a lattice-based inference pending the OE-20 FD confirmation (H-OE20-3).

[^oe10-w4-note]: *Dated note (`OE-60-BLD`, 2026-12-27):* Implementation `OE10-2` (`cpp/src/iv_diagnostics.cpp`, integrated commits `3f8b467` & `cbea38a`) guards against non-monotone American exercise-region quote inversions via `std::fabs(iv_plus - iv_minus) > 2e-2`; historical M2A audit (`docs/oe10_iv_quality_note.md` §3) retains `MSTR` as `no_data` (`0` legs).
