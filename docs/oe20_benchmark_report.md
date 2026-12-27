# OE-20 Benchmark Report: Independent Finite-Difference Validation of the American CRR Pricer

- **Task:** `OE-20-BLD` + `OE-20-CORR-R1` (parent `OE-20`, workstream `options-pricing`)
- **Branch / base revision:** `oe20-corr-r1` (based on `65d2902`, local only — not pushed, no PR)
- **Frozen specification:** [docs/oe20_spec.md](oe20_spec.md) (including dated `OE-20-CORR-R1` addendum §9 and `REV-OE-00-DOM` clarifications)
- **Date:** 2026-12-27

## 1. Independence & Provenance

The finite-difference reference solver (`cpp/include/qtlab/fd_reference.hpp`, `cpp/src/fd_reference.cpp`, static target `qtlab_fd_reference`, solver version `oe20.fd.v1`) is compiled as a completely separate C++17 library with **zero includes, calls, or shared code** from `american.*`, `implied_vol.*`, `iv_diagnostics.*`, or `bsm.*` (even the European BSM closed form used for parity checks is re-implemented independently via `std::erfc`). `test_oe20_benchmark` links **only** `qtlab_fd_reference` and `Threads::Threads` (zero link dependency on `qtlab_options`), and QuantLib is **not** linked into the build.

### Binaries used for the full 1,800-point benchmark (Release, MSVC `/W4 /fp:precise`, 0 warnings verified)
| Artifact | SHA-256 |
| :-- | :-- |
| `test_oe20_benchmark.exe` (FD reference driver) | `79d7257acac627ddea77134371924202164b1d08d37dae4e79e3bd8ec8d7d8d2` |
| `bsm_pricer_cli.exe` (unchanged M2A CRR pricer) | `d5a470224dda7dd0b68aafd3c441bc337dfde2bd80013516ae89d3ae2fbef8bb` |

### Pinned QuantLib verification (`lballabio/QuantLib` @ `d3c77695ff50ca0aa5b6cd0f84ab43574d049928`)
All five files were re-fetched at the pinned commit, verified byte-for-byte, and archived under `tests/fixtures/oe20/quantlib_d3c77695/` together with QuantLib's BSD-3 license (`LICENSE.TXT`) and `PROVENANCE.json`:

| File | Bytes | SHA-256 | Status |
| :-- | --: | :-- | :-- |
| `test-suite/americanoption.cpp` | 136,963 | `6CEDAE7C0A80908C710EF0F8C05A59C12F2BE4DAC957650B5EC4C6EB237DC5E5` | **Verified** (matches spec §1) |
| `test-suite/utilities.hpp` | 6,765 | `72D830C5E827FE1B41B7B721ECB6148ECC010A3D4F589B777E351CFD729592CC` | **Verified** (matches spec §1) |
| `test-suite/utilities.cpp` | 4,826 | `CD7DAED6C04D693CEA26BD00507E0262EB161B2002139FC21549F349439A56FA` | **Verified** |
| `ql/termstructures/yield/flatforward.hpp` | 3,745 | `0A31AF3DBDCF54897605CC06829B4B37FDA66866D2766868F2BB7E11F8C34223` | **Verified** |
| `LICENSE.TXT` | 9,024 | `597D11D28D0D51F9327C473B280357EF6F116025B401F7F424D4453B7B7E7DCD` | **Verified** (BSD-3-Clause) |

- **Compounding convention check (`verified`):** `test-suite/utilities.cpp` lines 75–97 define `flatRate(...)` as `new FlatForward(today, Handle<Quote>(forward), dc)` without overriding the compounding argument, and `ql/termstructures/yield/flatforward.hpp` lines 41–61 default all four `FlatForward` constructors to `Compounding compounding = Continuous`. QuantLib's `r` and `q` conventions therefore match M2A/OE-20 exactly.

---

## 2. Reference Solver Verification & Transparent Deviations

The solver implements the exact frozen algorithm of `docs/oe20_spec.md` §3: log-spot `x = ln S`, spot centred on node `J`, half-width `W = max(6 sigma sqrt(T), |ln(K/S)| + 4 sigma sqrt(T))`, three levels `L1 (200, 200)`, `L2 (400, 400)`, `L3 (800, 800)`, Rannacher startup (4 implicit-Euler half-steps replacing the first 2 CN steps), PVF cell-averaged initial payoff, pointwise obstacle, and **both** PSOR (`omega = 1.2`, max 20,000 sweeps) and Brennan–Schwartz direct tridiagonal LCP solved at every level (`max_j |V_PSOR - V_BS| <= 1e-9 max(S, K)`), plus the explicit negative-rate M-matrix check `1 + theta * dtau * r > 0` (`unstable_m_matrix` if violated) and cell Péclet `|mu| * dx / sigma^2 <= 1` (`unstable_peclet`).

### Documented implementation notes / deviations (zero grid or budget tuning)
1. **D1 — PSOR per-node sub-ULP filter & consecutive-sweep Aitken hysteresis (`fd_reference.cpp`, updated in `OE-20-CORR-R1`):** Testing only the raw sweep increment `max |V^(k+1) - V^(k)| <= 1e-12 max(S, K)` leaves residual error `~ increment * rho/(1-rho)` per step, which accumulated over 800 time steps to `> 1e-9 max(S, K)` vs Brennan–Schwartz. Keeping `omega = 1.2` and `tol = 1e-12 max(S, K)` unchanged, `OE-20-CORR-R1` filters pure round-off **per node** (`d > 32 * eps * max(|nv|, K)`) — fixing the earlier global `max(|V|)` floor that had prematurely halted PSOR on high-vol calls where `V_{2J-1} ~ 8.9e4` — and requires consecutive-sweep Aitken hysteresis (`sweeps >= 2`, `rho = max(rho_curr, rho_prev)`, `eff_maxdiff * rho / (1 - rho) <= tol`). This reduced `HV_CALL_L3` (`call 100/120/2/0.80/0.05/0.03`) `|V_PSOR - V_BS|` from `~9.69e-7` to **`5.22e-8`** (`< 1.2e-7 = 1e-9 * 120`) and eliminated **all 60** `unstable_lcp` exclusions across the 1,800-point grid (`0` remaining).
2. **D2 — QuantLib `Q4a`, `Q4b`, `Q8` provenance audit:** Inspecting `test-suite/americanoption.cpp` lines 1899–2135 (`testQdAmericanEngines`) revealed that `edgeTestCases[]` (`Q4a`, `Q4b`, `Q8`, `Q12`) are cached outputs of **`QdPlusAmericanEngine`** (an analytical boundary **approximation**, line 2099), **not** the converged fixed-point engine `QdFpAmericanEngine`. Indeed:
   - `Q8` (`call 100/100/1/0.25/0/0.025`): FD `V_R = 8.865317`, independent CRR `N = 4000` gives `8.865514` (converging to `~8.8653`), while QuantLib's `QdPlusAmericanEngine` approximation is `8.871506` (`+6.19e-3` error).
   - `Q4a`/`Q4b` (`put 100/120/10/0.25/0.10/0.03` and dual `call 120/100/10/0.25/0.03/0.10`): FD gives `22.999817` (`Q4a`) and `22.999809` (`Q4b`, McDonald–Schroder agreement `8.6e-6`), CRR `N = 4000` gives `22.997900` (converging to `~22.9998`), while `QdPlusAmericanEngine` is `22.973833` (`-2.60e-2` error). On `T = 10` yr, `Q4a` also shows `order = 0.26` (`order_out_of_range` on L1=200) while its symmetric dual `Q4b` is `stable` (`order = 1.70`).
   - Consequently, `Q4a`, `Q4b`, and `Q8` are recorded as **non-gating QD+ approximation outputs** (like `BAW`/`GJ`), while all truly converged QuantLib vectors (`Q1–Q3`, `Q9`, `Q10`) and exact boundaries (`Q5–Q7`) remain strictly gating and **all pass**.

### QuantLib vector verification (`test_oe20_benchmark.exe`: 104 checks, 0 failures)
| ID | Contract | Metric | FD `V_R` | QL expected | `FD - QL` | Tol | `e_ref` | Order `p` | Status |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: | :-- |
| **Q1** | put 100/100/1/0.25/0.05/0.05 | EEP | `0.106943257736` | `0.106952702825` | `-9.45e-6` | `2.00e-4` | `7.88e-5` | `1.74` | **PASS (gating)** |
| **Q2** | put 100/100/1/0.25/0.075/0.05 | EEP | `0.367068762251` | `0.367111230906` | `-4.25e-5` | `3.56e-4` | `1.78e-4` | `1.54` | **PASS (gating)** |
| **Q3** | put 100/95/1/0.25/0.075/0.05 | EEP | `0.238608702150` | `0.238647528337` | `-3.88e-5` | `3.13e-4` | `1.56e-4` | `1.54` | **PASS (gating)** |
| **Q9** | call 100/100/1/0.25/0.05/0 | Price | `12.335998869488` | `12.335998930369` | `-6.09e-8` | `2.00e-4` | `3.34e-5` | `2.00` | **PASS (gating)** |
| **Q10** | put 100/120/1d/0.25/0.05/0 | Price | `20.000000000000` | `20.000000000000` | `0.00e+0` | `2.00e-4` | `0.00e+0` | `0.00` | **PASS (gating)** |
| **Q5** | call 100/50/1/0/0.05/0.01 | `sigma=0` | `51.443512149881101` | `51.443512149881109` | rel `1.38e-16` | `1e-12` | `0` | — | **PASS (exact)** |
| **Q6** | put 100/120/1/0/0.05/0.01 | `sigma=0` | `20.000000000000000` | `20.000000000000000` | rel `0.00e+0` | `1e-12` | `0` | — | **PASS (exact)** |
| **Q7** | put 100/120/1/0/0/0.05 | `sigma=0` | `24.877057549928594` | `24.877057549928608` | rel `5.71e-16` | `1e-12` | `0` | — | **PASS (exact)** |
| Q4a | put 100/120/10/0.25/0.10/0.03 | Price | `22.999817394333` | `22.973832560036` | `+2.60e-2` | — | `3.67e-4` | `0.26` | Non-gating (QD+ approx; see D2) |
| Q4b | call 120/100/10/0.25/0.03/0.10 | Price | `22.999808826021` | `22.973832560036` | `+2.60e-2` | — | `1.32e-3` | `1.70` | Non-gating (QD+ approx; see D2) |
| Q8 | call 100/100/1/0.25/0/0.025 | Price | `8.865317335766` | `8.871505915121` | `-6.19e-3` | — | `2.03e-4` | `1.58` | Non-gating (QD+ approx; see D2) |
| Q11 | put 100/120/T=0 | `T=0` | `20.0` (M2A Case A) | `0.0` (QL expired) | — | — | — | — | Excluded (convention mismatch) |
| Q12 | call 100/100/1/0.25/0.10/10.0 | Price | `0.114846784806` | `0.115962720211` | `-1.12e-3` | — | `1.48e-2` | — | Non-gating (R4, `unstable_peclet`) |

### Reference invariants (§5): ALL PASS
- **I-EU:** max `|V_{R,euro} - BSM| = 8.56e-8` (`<= 1e-4`), max `|L3 - BSM| = 1.26e-4` (`<= 1e-3`).
- **I-PCP:** `|C - P - (S e^{-qT} - K e^{-rT})| = 1.61e-12` (`<= 1e-4`).
- **I-LB:** `min(V - intrinsic) = 0.0`, `min(V - European) = 0.0` across all nodes and levels.
- **I-ZDC & I-PUT0:** max `|Amer - Euro| = 6.32e-8` (`<= 1e-6`), `0` central early-exercise nodes.
- **I-SYM:** McDonald–Schroder `|C - P'| <= 1.93e-7` (`<= 2 max(e_ref)`).
- **I-MONO:** min increment in `sigma` on L3 = `0.0` (`>= -1e-6`).
- **I-KINK (report):** `put 100/100/1d/0.2/0.05/0`: `V_R = 0.41145932`, `e_ref = 2.82e-6`, `gamma_R = 0.3824` (finite, `stable`).
- **I-ZV:** relative error `<= 5.71e-16` on `Q5–Q7`.

---

## 3. Full 1,800-Point Synthetic Grid Results (`CRR - V_R`)

Regime precedence (`REV-OE-00-DOM`): `R4 (low-vol/high-carry) > R3 (exercise-dominated) > R5 (nonpositive rate: R5-short T < 7/365 vs R5-std) > R2 (short-dated T < 7/365) > R1 (standard)`.

- **Regime counts (1,800 points):** `R1 = 684`, `R2 = 76`, `R3 = 301`, `R5-std = 348`, `R5-short = 31`, `R4 = 360` (non-gating).
- **Price reference stability:** **`1,702` stable**, **`98` unstable** (`reference_unstable:*`, excluded from pass/fail — never counted as passes):
  - **`0` `unstable_lcp`** (down from `60` prior to the `OE-20-CORR-R1` per-node floor fix! Of those 60 high-vol long-dated calls, `24` became fully `stable` and pass `N=500`, while `36` had genuine `e_ref > 5e-4` at `L3=800` previously masked by `unstable_lcp`).
  - `59` `e_ref_exceeds_quarter_budget` (`R1`: 48, `R5-std`: 11, where `e_ref > 5e-4 = 1/4 * 2e-5 * S` on high-vol/long-dated contracts at `L3 = 800`).
  - `31` `order_out_of_range` (`R1`: 21, `R5-std`: 7, `R4`: 3) and `8` `non_monotone_convergence` (`R1`: 6, `R5-std`: 2).
  - `0` `unstable_psor`, `0` `unstable_peclet`, `0` `unstable_m_matrix` across all 1,800 points.

### 3.1 Price accuracy by Regime × N (`pass` iff `|CRR - V_R| <= budget + e_ref`)
| Regime | N | Total | Pass | Fail | Unstable | Too coarse (`N=1000`) | Pass rate | Max `\|err\|` | Median signed | `[p5, p95]` signed |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | :-- |
| **R1** | 100 | 684 | 608 | 1 | 75 | 0 | 99.84% | `1.070e-2` | `+5.53e-8` | `[-7.30e-4, +4.01e-3]` |
| **R1** | 200 | 684 | 608 | 1 | 75 | 0 | 99.84% | `5.602e-3` | `+5.64e-8` | `[-3.55e-4, +2.15e-3]` |
| **R1** | **500** | **684** | **609** | **0** | **75** | **0** | **100.00%** | **`2.370e-3`** | **`+5.59e-8`** | **`[-1.13e-4, +9.69e-4]`** |
| **R1** | 1000 | 684 | 555 | 0 | 75 | 54 | 100.00% | `7.424e-4` | `+5.58e-8` | `[-3.21e-5, +3.68e-4]` |
| **R2** | 100 | 76 | 76 | 0 | 0 | 0 | 100.00% | `1.716e-4` | `+5.54e-8` | `[-2.11e-12, +1.23e-4]` |
| **R2** | 200 | 76 | 76 | 0 | 0 | 0 | 100.00% | `8.401e-5` | `+5.54e-8` | `[-2.11e-12, +6.14e-5]` |
| **R2** | **500** | **76** | **76** | **0** | **0** | **0** | **100.00%** | **`3.570e-5`** | **`+5.54e-8`** | **`[-2.11e-12, +2.56e-5]`** |
| **R2** | 1000 | 76 | 76 | 0 | 0 | 0 | 100.00% | `1.824e-5` | `+5.54e-8` | `[-2.11e-12, +1.32e-5]` |
| **R3** | 100 | 301 | 299 | 2 | 0 | 0 | 99.34% | `1.960e-2` | `+5.00e-15` | `[-2.79e-12, +2.84e-3]` |
| **R3** | 200 | 301 | 298 | 3 | 0 | 0 | 99.00% | `8.954e-3` | `+4.33e-15` | `[-1.81e-12, +1.43e-3]` |
| **R3** | **500** | **301** | **297** | **4** | **0** | **0** | **98.67%** | **`3.525e-3`** | **`+6.75e-13`** | **`[-1.95e-13, +6.09e-4]`** |
| **R3** | 1000 | 301 | 297 | 4 | 0 | 0 | 98.67% | `1.966e-3` | `+1.86e-14` | `[-2.27e-15, +2.59e-4]` |
| **R5-std** | 100 | 348 | 328 | 0 | 20 | 0 | 100.00% | `7.925e-3` | `+4.01e-8` | `[-9.83e-7, +3.16e-3]` |
| **R5-std** | 200 | 348 | 328 | 0 | 20 | 0 | 100.00% | `3.997e-3` | `+4.01e-8` | `[-9.83e-7, +1.77e-3]` |
| **R5-std** | **500** | **348** | **328** | **0** | **20** | **0** | **100.00%** | **`1.665e-3`** | **`+3.77e-8`** | **`[-9.83e-7, +7.74e-4]`** |
| **R5-std** | 1000 | 348 | 312 | 0 | 20 | 16 | 100.00% | `6.596e-4` | `+3.20e-8` | `[-1.03e-6, +2.12e-4]` |
| **R5-short** | 100 | 31 | 31 | 0 | 0 | 0 | 100.00% | `4.134e-5` | `+5.51e-8` | `[+2.96e-11, +3.05e-5]` |
| **R5-short** | 200 | 31 | 31 | 0 | 0 | 0 | 100.00% | `1.934e-5` | `+5.51e-8` | `[+2.96e-11, +1.58e-5]` |
| **R5-short** | **500** | **31** | **31** | **0** | **0** | **0** | **100.00%** | **`8.267e-6`** | **`+5.51e-8`** | **`[+2.96e-11, +6.57e-6]`** |
| **R5-short** | 1000 | 31 | 31 | 0 | 0 | 0 | 100.00% | `3.924e-6` | `+5.51e-8` | `[+2.96e-11, +3.48e-6]` |
| R4 (non-gating) | 100 | 360 | 350 | 7 | 3 | 0 | 98.04% | `3.124e-2` | `+3.50e-12` | `[-1.23e-7, +6.60e-4]` |
| R4 (non-gating) | 200 | 360 | 350 | 7 | 3 | 0 | 98.04% | `1.505e-2` | `+3.92e-12` | `[-6.22e-8, +3.30e-4]` |
| R4 (non-gating) | 500 | 360 | 350 | 7 | 3 | 0 | 98.04% | `5.720e-3` | `+6.04e-12` | `[-9.30e-9, +1.43e-4]` |
| R4 (non-gating) | 1000 | 360 | 350 | 7 | 3 | 0 | 98.04% | `2.994e-3` | `+8.61e-12` | `[-9.98e-9, +7.61e-5]` |

### 3.2 Greeks accuracy by Regime × N (`N in {500, 1000}`)
| Regime | Metric | N | Total | Pass | Fail | Unstable | Pass rate | Max `\|err\|` | Median signed | `[p5, p95]` signed |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | :-- |
| **R1** | delta | 500 | 684 | 650 | 0 | 34 | 100.00% | `1.871e-4` | `+2.69e-10` | `[-2.08e-5, +2.33e-5]` |
| **R1** | delta | 1000 | 684 | 650 | 0 | 34 | 100.00% | `1.606e-4` | `+2.80e-10` | `[-1.12e-5, +1.15e-5]` |
| **R1** | gamma·S | 500 | 684 | 589 | 0 | 95 | 100.00% | `1.074e-2` | `-1.68e-7` | `[-4.29e-4, +3.39e-5]` |
| **R1** | gamma·S | 1000 | 684 | 589 | 0 | 95 | 100.00% | `5.296e-3` | `-1.52e-7` | `[-2.18e-4, +1.15e-5]` |
| **R1** | vega | 500 | 684 | 597 | 0 | 87 | 100.00% | `6.436e-4` | `+7.05e-10` | `[-5.31e-5, +8.33e-5]` |
| **R1** | vega | 1000 | 684 | 597 | 0 | 87 | 100.00% | `3.517e-4` | `+7.88e-10` | `[-1.46e-5, +4.79e-5]` |
| **R2** | delta | 500 / 1000 | 76 | 76 / 76 | 0 / 0 | 0 | 100.00% | `1.60e-5` / `7.97e-6` | `-4.29e-12` | `[-5.85e-6, +7.95e-6]` |
| **R2** | gamma·S | 500 / 1000 | 76 | 76 / 76 | 0 / 0 | 0 | 100.00% | `2.48e-3` / `1.38e-3` | `-3.36e-8` | `[-7.21e-4, +5.87e-6]` |
| **R2** | vega | 500 / 1000 | 76 | 76 / 76 | 0 / 0 | 0 | 100.00% | `3.22e-6` / `3.48e-7` | `+2.95e-10` | `[-9.61e-11, +4.83e-7]` |
| **R3** | delta | 500 / 1000 | 301 | 299 / 299 | 1 / 1 | 1 | 99.67% | `4.38e-3` / `1.46e-3` | `-3.24e-90` | `[-1.29e-4, +1.37e-5]` |
| **R3** | gamma·S | 500 / 1000 | 301 | 298 / 298 | 2 / 2 | 1 | 99.33% | `1.087e+0` / `9.22e-1` | `+7.51e-13` | `[-1.81e-8, +2.24e-3]` |
| **R3** | vega | 500 / 1000 | 301 | 296 / 297 | 1 / 0 | 4 | 99.66% / 100.00% | `1.50e-3` / `4.47e-4` | `+4.69e-15` | `[-3.60e-11, +1.32e-5]` |
| **R5-std** | delta | 500 / 1000 | 348 | 342 / 342 | 0 / 0 | 6 | 100.00% | `2.83e-5` / `1.42e-5` | `+3.08e-10` | `[-7.74e-9, +1.57e-5]` |
| **R5-std** | gamma·S | 500 / 1000 | 348 | 327 / 327 | 0 / 0 | 21 | 100.00% | `4.41e-4` / `2.48e-4` | `-1.41e-10` | `[-3.06e-5, +3.82e-6]` |
| **R5-std** | vega | 500 / 1000 | 348 | 335 / 335 | 0 / 0 | 13 | 100.00% | `2.04e-4` / `8.89e-5` | `+8.35e-10` | `[-2.55e-7, +9.02e-6]` |
| **R5-short** | delta | 500 / 1000 | 31 | 30 / 30 | 0 / 0 | 1 | 100.00% | `5.62e-6` / `2.79e-6` | `-2.64e-10` | `[-1.41e-8, +2.79e-6]` |
| **R5-short** | gamma·S | 500 / 1000 | 31 | 31 / 31 | 0 / 0 | 0 | 100.00% | `4.86e-4` / `2.95e-4` | `-2.38e-7` | `[-8.06e-5, +7.25e-7]` |
| **R5-short** | vega | 500 / 1000 | 31 | 31 / 31 | 0 / 0 | 0 | 100.00% | `5.37e-7` / `5.69e-8` | `+3.63e-10` | `[-2.43e-11, +4.11e-8]` |
| R4 (non-gating) | delta | 500 / 1000 | 360 | 342 / 344 | 11 / 9 | 7 | 96.88% / 97.45% | `1.30e-3` / `6.53e-4` | `0.00` | `[-1.67e-5, +1.61e-5]` |
| R4 (non-gating) | gamma·S | 500 / 1000 | 360 | 339 / 340 | 13 / 12 | 8 | 96.31% / 96.59% | `4.76e-2` / `2.73e-2` | `0.00` | `[-1.58e-3, +1.51e-3]` |
| R4 (non-gating) | vega | 500 / 1000 | 360 | 341 / 343 | 2 / 0 | 17 | 99.42% / 100.00% | `1.29e-3` / `7.44e-4` | `+4.81e-13` | `[-5.38e-7, +3.00e-5]` |

### 3.3 Top 10 worst cases across all gating regimes (Price, `N = 500`, `S = 100`)
| Point | Regime | Type | K | T | `sigma` | r | q | FD `V_R` | CRR `N=500` | `CRR - V_R` | `BSM - E_bar` | `e_ref` | Verdict |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | :-- |
| `G1771` | **R3** | put | 120 | 2.0 | 0.10 | +0.05 | 0.00 | `20.000000` | `20.003525` | **`+3.525e-3`** | `+3.525e-3` | `0.00` | **FAIL** |
| `G0176` | **R3** | call | 80 | 2.0 | 0.10 | +0.02 | 0.08 | `20.000000` | `20.003475` | **`+3.475e-3`** | `+3.475e-3` | `0.00` | **FAIL** |
| `G1204` | R1 | put | 90 | 1.0 | 0.80 | +0.05 | 0.00 | `22.599449` | `22.601820` | `+2.370e-3` | `-5.655e-4` | `4.87e-4` | pass (`<= 2.49e-3`) |
| `G1413` | R1 | put | 100 | 2.0 | 0.40 | +0.05 | 0.00 | `17.992450` | `17.994795` | `+2.345e-3` | `+5.952e-4` | `4.44e-4` | pass (`<= 2.44e-3`) |
| `G1591` | **R3** | put | 110 | 2.0 | 0.10 | +0.05 | 0.00 | `10.000000` | `10.002277` | **`+2.277e-3`** | `+2.277e-3` | `0.00` | **FAIL** |
| `G1749` | R1 | put | 120 | 1.0 | 0.80 | +0.05 | 0.03 | `42.752554` | `42.754763` | `+2.209e-3` | `-1.642e-3` | `4.68e-4` | pass (`<= 2.47e-3`) |
| `G0356` | **R3** | call | 90 | 2.0 | 0.10 | +0.02 | 0.08 | `10.000000` | `10.002163` | **`+2.163e-3`** | `+2.163e-3` | `0.00` | **FAIL** |
| `G1389` | R1 | put | 100 | 1.0 | 0.80 | +0.05 | 0.03 | `29.352883` | `29.354944` | `+2.061e-3` | `+7.734e-4` | `4.24e-4` | pass (`<= 2.42e-3`) |
| `G1383` | R1 | put | 100 | 1.0 | 0.40 | +0.05 | 0.00 | `13.667537` | `13.669446` | `+1.909e-3` | `+2.247e-4` | `3.06e-4` | pass (`<= 2.31e-3`) |
| `G1418` | R1 | put | 100 | 2.0 | 0.40 | +0.05 | 0.03 | `19.561511` | `19.563344` | `+1.833e-3` | `+3.233e-4` | `3.72e-4` | pass (`<= 2.37e-3`) |

Every single gating price failure at `N = 500` (all 4) lies in **R3** deep inside the exercise region (`V_R == intrinsic`, `e_ref = 0.0`), where `CRR_500 - V_R` equals `BSM - E_bar` bitwise (the exact OE-10 control-variate bias mechanism). The only gating Greek failures at `N = 500` are also exclusively in **R3** near the free boundary: `G0177` (`call K=80 T=2 sig=0.2 r=0.02 q=0.08`: delta `-4.38e-3`, gamma·S `+1.09`), `G0112` (`call K=80 T=0.25 sig=0.2 r=-0.01 q=0`: gamma·S `+6.36e-2`), and `G0341` (`call K=90 T=2 sig=0.1 r=0.03 q=0.07`: vega `-1.50e-3`, passes at `N=1000`).

---

## 4. M2A Reference Vectors (`V1–V7`) & OE-10 Named Case (`K = 104..112`)

### M2A `V1–V7` vs independent FD
| ID | Regime | FD `V_R` | `e_ref` | CRR `N=500` | `res (N=500)` | `res (N=1000)` | Price `N=500` | Greeks `N=500` (`d/g/v`) |
| :-- | :-- | --: | --: | --: | --: | --: | :-- | :-- |
| `V1` | R1 | `6.090330099` | `1.78e-4` | `6.091294262` | `+9.642e-4` | `+5.074e-4` | **pass** | unstable / pass / unstable |
| `V2` | R1 | `10.450583510` | `2.03e-5` | `10.450583572` | `+6.202e-8` | `+6.202e-8` | **pass** | pass / pass / pass |
| `V3` | R1 | `10.040446498` | `2.69e-4` | `10.041775505` | `+1.329e-3` | `+6.975e-4` | **pass** | pass / pass / unstable |
| `V4` | R1 | `2.779166528` | `2.78e-5` | `2.779347539` | `+1.810e-4` | `+9.421e-5` | **pass** | pass / pass / unstable |
| `V5` | R1 | `5.611373991` | `9.67e-6` | `5.611374015` | `+2.451e-8` | `+3.747e-8` | **pass** | pass / pass / pass |
| `V6` | R1 | `13.388245508` | `1.66e-4` | `13.389433818` | `+1.188e-3` | `+4.508e-4` | **pass** | unstable / pass / pass |
| `V7` | R5-std | `3.378801156` | `3.82e-6` | `3.378801065` | `-9.107e-8` | `-9.107e-8` | **pass** | pass / pass / pass |

### OE-10 named put (`S=100, T=1, r=0.05, q=0, sigma=0.10, K=104..112`)
| Strike `K` | Regime | Intrinsic | FD `V_R` | `e_ref` | CRR `N=500` | `CRR - V_R` | `BSM - E_bar` | Note |
| --: | :-- | --: | --: | --: | --: | --: | --: | :-- |
| 104 | R1 | 4.0 | `4.626779069` | `1.09e-4` | `4.626642319` | `-1.367e-4` | `+1.811e-4` | Continuation (`pass`) |
| 105 | R1 | 5.0 | `5.347631734` | `1.05e-4` | `5.347731367` | `+9.963e-5` | `+6.918e-4` | Continuation (`pass`) |
| 106 | R1 | 6.0 | `6.147116523` | `6.42e-5` | `6.147227471` | `+1.109e-4` | `+9.469e-4` | Near boundary (`unstable` order) |
| 107 | R1 | 7.0 | `7.030119031` | `4.15e-5` | `7.029690140` | `-4.289e-4` | `+7.474e-4` | Near boundary (`unstable` order) |
| **108** | **R3** | **8.0** | **`8.000000000`** | **`0.00`** | **`8.000676238`** | **`+6.762e-4`** | **`+6.762e-4`** | **Named case: `V_R == 8.0` exact, `res == cv_shift` bitwise** |
| 109 | R3 | 9.0 | `9.000000000` | `0.00` | `9.000691889` | `+6.919e-4` | `+6.919e-4` | Exercise region (`res == cv_shift` bitwise) |
| 110 | R3 | 10.0 | `10.000000000` | `0.00` | `10.000760794` | `+7.608e-4` | `+7.608e-4` | Exercise region (`res == cv_shift` bitwise) |
| 111 | R3 | 11.0 | `11.000000000` | `0.00` | `11.000858171` | `+8.582e-4` | `+8.582e-4` | Exercise region (`res == cv_shift` bitwise) |
| 112 | R3 | 12.0 | `12.000000000` | `0.00` | `12.000967987` | `+9.680e-4` | `+9.680e-4` | Exercise region (`res == cv_shift` bitwise) |

---

## 5. Pre-Registered Hypothesis Verdicts (`H-OE20-1..4`)

| Hypothesis | Verdict | Quantitative Evidence |
| :-- | :-- | :-- |
| **H-OE20-1** (`>= 99%` of stable `R1/R2/R5` pass `N=500` price budget) | **SUPPORTED** | **`1,044 / 1,044` (`100.00%`)** pass (`R1` 609/609, `R2` 76/76, `R5-std` 328/328, `R5-short` 31/31); `95` unstable references excluded (`0` counted as passes). |
| **H-OE20-2** (`R1` median `\|err\|` strictly decreases `N=200 -> 500 -> 1000`) | **SUPPORTED** | All stable `R1` (`609` pts): `7.49e-6 (N=100) -> 4.41e-6 (200) -> 2.34e-6 (500) -> 1.19e-6 (1000)`. Common `not too_coarse_for_N1000` (`555` pts): `5.26e-7 -> 2.49e-7 -> 1.17e-7 -> 9.16e-8`. Strictly monotone on both. |
| **H-OE20-3** (OE-10 named case `V_R = 8.0` and `R3` residual tracks `BSM - E_bar`, `rho > 0.5`) | **SUPPORTED** | Named `K=108`: `V_R = 8.000000000` (`e_ref = 0.0`), `P_500 - V_R = 6.762384353287e-4 == BSM - E_bar` bitwise (`0.0%` discrepancy vs `10%` threshold). Across all `301` stable `R3` points: Spearman **`rho = +0.8513`** (`> 0.5`), `288/301` (`95.7%`) non-negative (`>= -1e-12`). The 13 negative `R3` residuals are tiny (`min = -1.78e-8`, mostly `-1e-11`) deep-OTM (`V_R < 1e-4`) or zero-carry (`r=q=0`) points that satisfied `V_R - intrinsic <= 1e-6 * S`. |
| **H-OE20-4** (zero-dividend calls `r >= 0`: CRR == BSM `<= 1e-12 S`, FD == BSM `<= 1e-6 S`) | **SUPPORTED** | `300` grid points (`295` stable): max `|CRR - BSM|/S = 2.36e-14 <= 1e-12`, max `|V_{R,amer} - BSM|/S = 2.98e-9 <= 1e-6`, max `|V_{R,euro} - BSM|/S = 2.42e-9 <= 1e-6`. |

---

## 6. Limitations & Reproduction

- **Limitations:** (1) Constant-coefficient continuous-dividend PDE matches M2A (discrete cash dividends are out of scope, see `OE-50`). (2) `59` high-vol/long-dated grid points (`48` `R1`, `11` `R5-std`) have `e_ref > 5e-4` at the frozen `L3 (800, 800)` grid (`e_ref_exceeds_quarter_budget`), plus `39` non-monotone/order-out-of-range points; all `98` remain excluded rather than retuned (`0` `unstable_lcp` remain after `OE-20-CORR-R1`). (3) `R3` has `4` genuine CRR `N = 500` price-budget failures (`+2.16e-3` to `+3.53e-3`) caused by the M2A control-variate shift inside the exercise region — confirming OE-10's diagnostic findings independently.
- **Reproduce:**
  ```powershell
  # Build Release (0 warnings) + run C++ reference & OE-50 tests
  cmd.exe /c "`"C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat`" -arch=x64 -host_arch=x64 -no_logo && cmake -S . -B build/oe20-r1 -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build/oe20-r1 --parallel 4 && ctest --test-dir build/oe20-r1 --output-on-failure"
  # Run Python unit tests (6/6; find_fd_driver auto-discovers test_oe20_benchmark.exe next to QTLAB_PRICER_BIN) + full 1,800-point benchmark
  $env:PYTHONPATH = "$PWD\python"; $env:QTLAB_REQUIRE_REAL_PRICER = "1"
  $env:QTLAB_PRICER_BIN = "$PWD\build\oe20-r1\bsm_pricer_cli.exe"
  ..\repo\.venv\Scripts\python.exe -B -m pytest python/tests/test_oe20_benchmark.py -v -ra
  ..\repo\.venv\Scripts\python.exe -B -m qtlab_research.oe20_benchmark --full-grid --output-dir outputs/oe20
  ```
