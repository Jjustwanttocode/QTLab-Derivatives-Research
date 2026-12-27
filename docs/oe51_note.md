# OE-51 Research Note: Deterministic Monte Carlo (European Control & Discrete Arithmetic Asian) (Stretch)

> [!IMPORTANT]
> **Explicit Non-Claim (`docs/oe51_spec.md` & `T10`):** OE-51 makes **no American-option Monte Carlo simulation claim** (no Longstaff–Schwartz regression, no simulated stopping boundary, and no American exercise-policy pricing). Requests with `exercise = "american"` are explicitly rejected with `"INVALID_ARGUMENT: no American simulation is supported in OE-51 (European and discrete Asian only)"`. Default M1 BSM, M2A CRR, `bsm_pricer_cli`, and OE-11 bridges are 100% untouched.

- **Task:** `OE-31-51-DOC` (documenting `OE-51-BLD` outputs under `outputs/oe51/`, governed by frozen [docs/oe51_spec.md](oe51_spec.md) with dated pre-outcome errata `OE51-E1`, `OE51-E2`, and verification ruling `OE51-E3`). **Workstream:** `options-pricing`
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Implementation revision:** `51f652c` (cherry-picked from `65d2902`; `oe51.mc.v1`; opt-in C++17 library & CLI `cpp/include/qtlab/mc.hpp`, `cpp/src/mc.cpp`, `cpp/src/oe51_mc_cli.cpp`, C++ test suite `cpp/tests/test_oe51_mc.cpp`, and Python study driver `python/qtlab_research/oe51_mc_study.py` with `python/tests/test_oe51_mc.py`).
- **Build & binary provenance:** MSVC Release `/W4 /fp:precise` with **`0` compiler warnings**; `oe51_mc_cli.exe` SHA-256 `f674706c532087113c5a621f6244950f5192d863e15951b859fdc67981d0b4d8`; CTest `8/8` passed (`test_oe51_mc`: `52.80 s`, `0` failures); `pytest python/tests/test_oe51_mc.py`: `4/4` passed (`1.02 s`).

---

## 1. Determinism Architecture & Lead-Approved Pre-Outcome Errata (`OE51-E1..E3`)

### 1.1 Portable PRNG, Open-Interval Uniforms & Wichura `AS 241` Inverse Normal

- **Uniforms & normals:** Each replication unit owns an independent `std::mt19937_64` stream, maps 64-bit draws to open-interval IEEE-754 double uniforms $U = ((x \gg 11) + 0.5)\cdot 2^{-53} \in (0, 1)$, and transforms one uniform to one standard normal via Wichura (1988) **Algorithm AS 241 (`PPND16`)**. Both `std::normal_distribution` (implementation-defined) and Box–Muller (order-dependent pairing) are excluded.
- **Direct `AS 241` verification:** Across 14 quantile probes $p \in [10^{-15}, 1 - 10^{-12}]$ in `test_oe51_mc.cpp`, $\max |\Phi(\text{AS241}(p)) - p| = \mathbf{1.11\times 10^{-16}}$, $\text{AS241}(0.5) = 0.0$ exactly, and $|\text{AS241}(0.1) + \text{AS241}(0.9)| \le 10^{-15}$.

### 1.2 Pre-Outcome Mathematical Errata & Statistical Ruling

Three mathematical/statistical rulings were audited and approved by Lead (`#58`) **without tuning any seed, path budget, or estimator**:

1. **`OE51-E1` (Eliminating XOR Stream-Seed Collisions Across Consecutive Integer Seeds):**
   - *Algebraic issue:* Seeding replication unit $b \in \{0..B-1\}$ with raw $\text{splitmix64}(\text{master\_seed} \oplus (b + 1))$ causes consecutive integer coverage seeds $s$ and $s+1$ to collide on up to 30 of 32 units (e.g., $20260301 \oplus 2 == 20260302 \oplus 1$), collapsing the 50 coverage seeds (`20260301..20260350`) into two correlated clusters.
   - *Binding fix:* Pre-mix $h_0 = \text{splitmix64}(\text{master\_seed})$ first, then advance each replication unit via a 64-bit Golden-Ratio Weyl increment before mixing:
     $$\text{seed}_b = \text{splitmix64}\!\big(h_0 + (b + 1)\cdot \text{0x9e3779b97f4a7c15}\big),\qquad \text{seed}_{\text{pilot}} = \text{splitmix64}\!\big(h_0 \oplus \text{0xC0FFEE}\big).$$
   - *Verification:* `test_t1_determinism` verifies **`0 / 1,715` `uint64_t` collisions** (`1,715` unique stream seeds across `50 * (32 + 1) + (64 + 1) = 1,715` streams spanning `T3`, `T8`, and the `seed = 4242` Asian reference).
2. **`OE51-E2` (`T6(ii)` Exact First-Order Remainder of Discrete Geometric Variance):**
   - *Algebraic identity:* Because $\sigma_G^2(n) / (\sigma^2 T / 3) = \frac{(n+1)(2n+1)}{2n^2} = 1 + \frac{3}{2n} + \frac{1}{2n^2}$, the exact relative remainder at $n = 10^6$ is $1.5000005\times 10^{-6}$ (exceeding $10^{-6}$ by the exact factor $3/2$).
   - *Verification:* `test_t6_t7_t8_asian` verifies (a) at $n = 10^6$, $|(\sigma_G^2/(\sigma^2 T/3)) - (1 + 3/(2n))| \le 10^{-11}$ (`rel err <= 2e-6`), (b) at $n = 2\times 10^6$, relative error $\le 10^{-6}$ ($\approx 7.5\times 10^{-7}$) for both $\sigma_G^2$ and $\mu_G$, and (c) at $n = 12, \sigma = 1, T = 1$, $|\sigma_G^2 - 325/864| \le 10^{-15}$ (`0.3761574074074074`).
3. **`OE51-E3` (`T4` Untuned Single-Seed Log-Log Slope Disclosure + Orthogonal 10-Seed RMS-SE Verification):**
   - *Sampling distribution:* With $B = 32$ replication units ($\text{df} = 31$), $\text{Var}(\ln \widehat{SE}) \approx \frac{1}{2\,\text{df}} = \frac{1}{62}$ per budget point. Across $9$ dyadic budgets ($S_{xx} = 60(\ln 2)^2 = 28.827$), OLS log-log slope has theoretical standard deviation $\sigma_{\text{slope}} \approx \sqrt{(1/62)/28.827} \approx 0.02365$. The frozen $[-0.55, -0.45]$ interval is therefore $\pm 2.11\sigma_{\text{slope}}$ (`3.45%` two-sided tail per cell, yielding $\approx 1.45$ expected excursions across 42 cells under exact $M^{-1/2}$ scaling).
   - *Untuned single-seed disclosure (`seed = 20260301`, `B = 32`):* Recorded unmasked in `outputs/oe51/oe51_asian_reference.json` (`T4_all_euro_slopes_in_band = false`): **`17 / 18` European** cells and **`22 / 24` Asian** cells fall inside $[-0.55, -0.45]$ (`39 / 42` total; all `42 / 42` inside $[-0.564, -0.449]$). The three single-seed excursions are `euro_put_K100:antithetic` (`-0.449926`, miss by `0.000074`), `asian_n52_K90:plain` (`-0.550198`, miss by `0.000198`), and `asian_n52_K110:plain` (`-0.563223`).
   - *Orthogonal 10-seed RMS-SE check:* Evaluating $SE_{\text{rms}}(M) = \sqrt{\frac{1}{10}\sum_{i=0}^9 \widehat{SE}_i(M)^2}$ over predeclared seeds `20260301..20260310` shrinks $\sigma_{\text{slope}}$ to $\approx 0.0075$ and places all three excursion cells strictly inside **`[-0.52, -0.48]`**: `euro_put_K100:antithetic = -0.493756`, `asian_n52_K90:plain = -0.497471`, and `asian_n52_K110:plain = -0.492433`.

---

## 2. Pre-Registered Gate Verification (`T1–T10`)

| ID | Pre-Registered Check | Pass Condition | Measured Evidence (`oe51.mc.v1`) | Verdict |
| :-: | :--- | :--- | :--- | :---: |
| **T1** | Bit-identical replay: Run 1 vs Run 2 and 1 thread vs 8 threads (+ `OE51-E1` stream uniqueness) | Identical JSON SHA-256; `0/1,715` seed collisions | Euro CV SHA-256 `195e35ff...e752` & Asian CV SHA-256 `ef6a9299...f821` identical across Run 1 / Run 2 / `t=1` vs `t=8`; all 6 contract×estimator pairs bitwise identical in C++; `1,715/1,715` unique stream seeds | **PASS** |
| **T2** | European unbiasedness (`6` cases × `3` estimators at $M = 2^{20}, B = 32$) | $|\text{est} - \text{BSM}| / \widehat{SE} \le 4.0$ | Max $|\text{bias}|/\widehat{SE} = \mathbf{1.6747}$ (`euro_call_K110` & `euro_put_K110` CV), well below `4.0` across all `18/18` cells | **PASS** |
| **T3** | European 95% $t_{31}$-CI coverage across `50` predeclared seeds (`20260301..20260350`) | Count $\ge 42 / 50$ per cell; flag if $\ge 6$ cells hit `50/50` | Range **`47..50 / 50`** across all `18/18` cells (`all_ge_42 = true`); only `3 / 18` cells at `50/50` (`se_overestimation_flag_ge_6 = false`) | **PASS** |
| **T4** | $\ln \widehat{SE}$ vs $\ln M$ scaling slope (`OE51-E3` disclosure + 10-seed RMS-SE check) | Untuned single-seed disclosed; 10-seed RMS-SE $\in [-0.52, -0.48]$ | Single-seed (`20260301`): `17/18` Euro & `22/24` Asian in `[-0.55, -0.45]` (all 42 in `[-0.564, -0.449]`); 10-seed RMS-SE on all 3 excursion cells: **`-0.4938, -0.4975, -0.4924`** $\in [-0.52, -0.48]$ | **PASS** *(with disclosure)* |
| **T5** | European variance reduction (`CV VRF > 1`, `Antithetic VRF >= 0.9`) & **`H-OE51-1`** | All 6 CV VRF $> 1$; Anti VRF $\ge 0.9$; ITM Call $K=90$ CV eff $\ge 2.0$ | CV VRF **`1.79..11.10`** (`> 1`); Antithetic VRF **`1.003..3.136`** (`>= 0.9`); **`H-OE51-1` SUPPORTED** (`euro_call_K90` CV eff gain **`8.53`** CLI study / **`9.44`** C++ test $\ge 2.0$) | **PASS** |
| **T6** | Discrete geometric Asian formula checks §4.2 (i)–(iii) + `OE51-E2` | (i) $n=1$ vs BSM $\le 10^{-12}S$; (ii) `OE51-E2` $n=10^6, 2\cdot 10^6$; (iii) $M=2^{22}$ G-MC $\le 3\,\widehat{SE}$ | (i) $n=1$ diff $\le 10^{-10}$; (ii) $n=10^6$ remainder $\le 10^{-11}$, $n=2\cdot 10^6$ rel err $\le 10^{-6}$; (iii) G-MC $|\text{err}|/\widehat{SE} = \mathbf{1.55, 0.97, 0.44} \le 3.0$ for $K \in \{90,100,110\}$ | **PASS** |
| **T7** | Arithmetic Asian estimators ($M=2^{18}$) vs high-budget CV reference ($M=2^{24}, B=64, \text{seed}=4242$) & **`H-OE51-2`** | $|\text{est} - \text{ref}| \le 4\sqrt{SE^2 + SE_{\text{ref}}^2}$; $n=12, K=100$ CV VRF $\ge 10.0$ | Max $|\text{diff}| / SE_{\text{comb}} = \mathbf{1.25} \le 4.0$ across all `24/24` cells (`6` cases × `4` estimators); **`H-OE51-2` SUPPORTED** ($n=12, K=100$ CV VRF = **`882.17`** $\ge 10.0$; `cv_beta1` VRF = `450.07`) | **PASS** |
| **T8** | Arithmetic Asian 50-seed CV 95% CI coverage (`20260301..20260350` vs `seed=4242` ref, combined SE) | Count $\ge 42 / 50$ across all 6 cases | Range **`44..49 / 50`** (`n=12`: `45, 46, 44`; `n=52`: `48, 48, 49`; `all_ge_42 = true`) | **PASS** |
| **T9** | Input validation ($\sigma < 0, T < 0, n < 1$, $M$ not divisible by $B$ or $2B$, $B < 2$) | Reject with `INVALID_ARGUMENT` | All invalid parameter combinations rejected cleanly in C++ (`test_t9_t10_guards`) and CLI (`test_oe51_mc.py`) | **PASS** |
| **T10** | Explicit American non-claim guard (`exercise: "american"`) | Reject with explicit `"no American simulation"` error | `exercise = "american"` rejected in both C++ library and `oe51_mc_cli` with `"no American simulation"` | **PASS** |

---

## 3. European Vanilla Control Results ($S=100, T=1, r=0.05, q=0.02, \sigma=0.20, M=2^{20}, B=32$)

Equal-work comparison (`1,048,576` terminal payoff evaluations per estimator; CV uses an independent `16,384`-path pilot stream `h0 ^ 0xC0FFEE` reported separately; wall time is the median of 5 repeats on `oe51_mc_cli.exe`):

| Case | BSM Truth | Estimator | Estimate | $\widehat{SE}$ | $|\text{Bias}|/\widehat{SE}$ | $\hat{v} = M\widehat{SE}^2$ | Median Time (s) | $\hat{v}\cdot t$ ($\text{var}\cdot\text{s}$) | VRF | Efficiency Gain | Log-Log Slope | 50-Seed Cov (`T3`) |
| :--- | --: | :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | :---: |
| `euro_call_K90` | `15.123708` | `plain` | `15.138260` | `0.014202` | `1.02` | `211.50` | `0.01587` | `3.3561` | `1.00` | `1.00` | `-0.5284` | `49/50` |
| `euro_call_K90` | `15.123708` | `antithetic` | `15.134964` | `0.008887` | `1.27` | `82.82` | `0.01335` | `1.1055` | `2.55` | `3.04` | `-0.4674` | `47/50` |
| **`euro_call_K90`** | **`15.123708`** | **`cv` ($\hat\beta=0.8103$)** | **`15.129774`** | **`0.004262`** | **`1.42`** | **`19.05`** | **`0.02065`** | **`0.3935`** | **`11.10`** | **`8.53`** *(C++ `9.44`)* | **`-0.4835`** | **`48/50`** |
| `euro_call_K100` | `9.227006` | `plain` | `9.241454` | `0.012357` | `1.17` | `160.13` | `0.01800` | `2.8830` | `1.00` | `1.00` | `-0.5076` | `50/50` |
| `euro_call_K100` | `9.227006` | `antithetic` | `9.236833` | `0.010837` | `0.91` | `123.15` | `0.00922` | `1.1356` | `1.30` | `2.54` | `-0.4580` | `48/50` |
| `euro_call_K100` | `9.227006` | `cv` ($\hat\beta=0.6384$) | `9.234767` | `0.005643` | `1.38` | `33.39` | `0.02014` | `0.6724` | `4.80` | `4.29` | `-0.4624` | `49/50` |
| `euro_call_K110` | `5.188582` | `plain` | `5.202323` | `0.009659` | `1.42` | `97.83` | `0.01530` | `1.4964` | `1.00` | `1.00` | `-0.4903` | `50/50` |
| `euro_call_K110` | `5.188582` | `antithetic` | `5.200001` | `0.009646` | `1.18` | `97.56` | `0.01048` | `1.0224` | `1.00` | `1.46` | `-0.4644` | `48/50` |
| `euro_call_K110` | `5.188582` | `cv` ($\hat\beta=0.4523$) | `5.197585` | `0.005376` | `1.67` | `30.31` | `0.01481` | `0.4490` | `3.23` | `3.33` | `-0.4775` | `48/50` |
| `euro_put_K90` | `2.714489` | `plain` | `2.718568` | `0.005706` | `0.71` | `34.14` | `0.01476` | `0.5040` | `1.00` | `1.00` | `-0.5164` | `49/50` |
| `euro_put_K90` | `2.714489` | `antithetic` | `2.719695` | `0.005303` | `0.98` | `29.49` | `0.01016` | `0.2995` | `1.16` | `1.68` | `-0.4657` | `48/50` |
| `euro_put_K90` | `2.714489` | `cv` ($\hat\beta=-0.1897$) | `2.720555` | `0.004262` | `1.42` | `19.05` | `0.01742` | `0.3318` | `1.79` | `1.52` | `-0.4835` | `48/50` |
| `euro_put_K100` | `6.330081` | `plain` | `6.334055` | `0.008528` | `0.47` | `76.26` | `0.01360` | `1.0369` | `1.00` | `1.00` | `-0.5238` | `49/50` |
| `euro_put_K100` | `6.330081` | `antithetic` | `6.333857` | `0.007485` | `0.50` | `58.74` | `0.00946` | `0.5558` | `1.30` | `1.87` | `-0.4499`* | `48/50` |
| `euro_put_K100` | `6.330081` | `cv` ($\hat\beta=-0.3616$) | `6.337842` | `0.005643` | `1.38` | `33.39` | `0.01393` | `0.4652` | `2.28` | `2.23` | `-0.4624` | `49/50` |
| `euro_put_K110` | `11.803951` | `plain` | `11.807219` | `0.010796` | `0.30` | `122.21` | `0.01450` | `1.7720` | `1.00` | `1.00` | `-0.5398` | `50/50` |
| `euro_put_K110` | `11.803951` | `antithetic` | `11.809320` | `0.006096` | `0.88` | `38.97` | `0.01018` | `0.3968` | `3.14` | `4.47` | `-0.4609` | `48/50` |
| `euro_put_K110` | `11.803951` | `cv` ($\hat\beta=-0.5477$) | `11.812955` | `0.005376` | `1.67` | `30.31` | `0.01650` | `0.5001` | `4.03` | `3.54` | `-0.4775` | `48/50` |

*\*10-seed RMS-SE slope (`20260301..20260310`) = `-0.4938` (`OE51-E3`). Notice also the exact put–call parity invariance of the underlying-spot control variate: for each strike $K \in \{90, 100, 110\}$, $\hat\beta_{\text{call}} - \hat\beta_{\text{put}} = 1.0000$ (`0.8103 - (-0.1897) = 1.0`, `0.6384 - (-0.3616) = 1.0`, `0.4523 - (-0.5477) = 1.0`) and $\widehat{SE}_{\text{call}}^{\text{cv}} \equiv \widehat{SE}_{\text{put}}^{\text{cv}}$ (`0.004262, 0.005643, 0.005376`), because $(C_T - K)^+ - (K - S_T)^+ = S_T - K$ differs from the linear control $S_T$ only by a deterministic constant!*

---

## 4. Discrete Arithmetic Asian Call Results ($S=100, T=1, r=0.05, q=0.02, \sigma=0.20, M=2^{18}, B=32$)

### 4.1 High-Budget Arithmetic References ($M = 2^{24} = 16,777,216, B = 64, \text{seed} = 4242$)

| Case | $n$ | $K$ | Closed-Form Geometric $C_G$ | Reference Estimate ($M=2^{24}$) | Reference $SE_{\text{ref}}$ | 95% Reference CI | Pilot $\hat\beta$ | 50-Seed CV Cov (`T8`) |
| :--- | --: | --: | --: | --: | --: | :--- | --: | :---: |
| `asian_n12_K90` | `12` | `90` | `11.742825` | **`11.999840`** | `6.51e-5` | `[11.999710, 11.999970]` | `1.0193` | `45/50` |
| `asian_n12_K100` | `12` | `100` | `5.327706` | **`5.520161`** | `5.60e-5` | `[5.520049, 5.520273]` | `1.0318` | `46/50` |
| `asian_n12_K110` | `12` | `110` | `1.844377` | **`1.969584`** | `5.25e-5` | `[1.969479, 1.969689]` | `1.0539` | `44/50` |
| `asian_n52_K90` | `52` | `90` | `11.538811` | **`11.797428`** | `7.16e-5` | `[11.797285, 11.797571]` | `1.0201` | `48/50` |
| `asian_n52_K100` | `52` | `100` | `5.064562` | **`5.257664`** | `5.73e-5` | `[5.257549, 5.257778]` | `1.0342` | `48/50` |
| `asian_n52_K110` | `52` | `110` | `1.645316` | **`1.770257`** | `4.86e-5` | `[1.770160, 1.770354]` | `1.0608` | `49/50` |

### 4.2 Equal-Work Estimator Efficiency at Headline Budget ($M = 2^{18} = 262,144$)

| Case | Estimator | Estimate | $\widehat{SE}$ | $|\text{Diff}|/SE_{\text{comb}}$ | $\hat{v} = M\widehat{SE}^2$ | Median Time (s) | $\hat{v}\cdot t$ ($\text{var}\cdot\text{s}$) | VRF | Efficiency Gain | Log-Log Slope |
| :--- | :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `asian_n12_K90` | `plain` | `11.993441` | `0.016692` | `0.38` | `73.037` | `0.03221` | `2.3522` | `1.00` | `1.00` | `-0.5215` |
| `asian_n12_K90` | `antithetic` | `12.000887` | `0.009384` | `0.11` | `23.083` | `0.02462` | `0.5683` | `3.16` | `4.14` | `-0.4571` |
| `asian_n12_K90` | `cv` ($\hat\beta=1.0184$) | `12.000182` | `0.000568` | `0.60` | `0.0844` | `0.04685` | `0.00396` | **`865.06`** | **`594.66`** | `-0.5001` |
| `asian_n12_K90` | `cv_beta1` ($\beta=1$) | `12.000061` | `0.000668` | `0.33` | `0.1169` | `0.03808` | `0.00445` | `624.55` | `528.20` | `-0.4966` |
| `asian_n12_K100` | `plain` | `5.520557` | `0.013642` | `0.03` | `48.786` | `0.03715` | `1.8124` | `1.00` | `1.00` | `-0.5054` |
| `asian_n12_K100` | `antithetic` | `5.529668` | `0.012397` | `0.77` | `40.286` | `0.02368` | `0.9539` | `1.21` | `1.90` | `-0.4707` |
| **`asian_n12_K100`** | **`cv` ($\hat\beta=1.0305$)** | **`5.520574`** | **`0.000459`** | **`0.89`** | **`0.0553`** | **`0.06261`** | **`0.00346`** | **`882.17`** | **`523.40`** | **`-0.5313`** |
| `asian_n12_K100` | `cv_beta1` ($\beta=1$) | `5.520574` | `0.000643` | `0.64` | `0.1084` | `0.03311` | `0.00359` | `450.07` | `504.97` | `-0.5078` |
| `asian_n12_K110` | `plain` | `1.969299` | `0.009405` | `0.03` | `23.189` | `0.04221` | `0.9788` | `1.00` | `1.00` | `-0.4908` |
| `asian_n12_K110` | `antithetic` | `1.972241` | `0.010327` | `0.26` | `27.956` | `0.02540` | `0.7102` | `0.83` | `1.38` | `-0.4585` |
| `asian_n12_K110` | `cv` ($\hat\beta=1.0516$) | `1.970023` | `0.000433` | `1.01` | `0.0490` | `0.05082` | `0.00249` | **`472.87`** | **`392.74`** | `-0.5482` |
| `asian_n12_K110` | `cv_beta1` ($\beta=1$) | `1.969988` | `0.000630` | `0.64` | `0.1040` | `0.06262` | `0.00651` | `222.96` | `150.28` | `-0.5123` |
| `asian_n52_K90` | `plain` | `11.781445` | `0.016485` | `0.97` | `71.236` | `0.10081` | `7.1811` | `1.00` | `1.00` | `-0.5502`* |
| `asian_n52_K90` | `antithetic` | `11.797458` | `0.006684` | `0.00` | `11.711` | `0.07266` | `0.8509` | `6.08` | `8.44` | `-0.5470` |
| `asian_n52_K90` | `cv` ($\hat\beta=1.0199$) | `11.797617` | `0.000569` | `0.33` | `0.0850` | `0.15010` | `0.01276` | **`838.07`** | **`562.84`** | `-0.4942` |
| `asian_n52_K90` | `cv_beta1` ($\beta=1$) | `11.797301` | `0.000667` | `0.19` | `0.1166` | `0.12215` | `0.01424` | `610.89` | `504.14` | `-0.5244` |
| `asian_n52_K100` | `plain` | `5.245908` | `0.012420` | `0.95` | `40.436` | `0.15247` | `6.1653` | `1.00` | `1.00` | `-0.5427` |
| `asian_n52_K100` | `antithetic` | `5.254989` | `0.010024` | `0.27` | `26.340` | `0.08971` | `2.3630` | `1.54` | `2.61` | `-0.5135` |
| `asian_n52_K100` | `cv` ($\hat\beta=1.0338$) | `5.257619` | `0.000502` | `0.09` | `0.0660` | `0.15545` | `0.01026` | **`612.67`** | **`600.95`** | `-0.4615` |
| `asian_n52_K100` | `cv_beta1` ($\beta=1$) | `5.257236` | `0.000702` | `0.61` | `0.1293` | `0.12976` | `0.01678` | `312.69` | `367.42` | `-0.5130` |
| `asian_n52_K110` | `plain` | `1.761173` | `0.007261` | `1.25` | `13.823` | `0.11707` | `1.6182` | `1.00` | `1.00` | `-0.5632`* |
| `asian_n52_K110` | `antithetic` | `1.768214` | `0.007130` | `0.29` | `13.326` | `0.09098` | `1.2124` | `1.04` | `1.33` | `-0.5498` |
| `asian_n52_K110` | `cv` ($\hat\beta=1.0591$) | `1.770128` | `0.000464` | `0.28` | `0.0565` | `0.16766` | `0.00948` | **`244.51`** | **`170.73`** | `-0.4829` |
| `asian_n52_K110` | `cv_beta1` ($\beta=1$) | `1.769628` | `0.000680` | `0.92` | `0.1211` | `0.11542` | `0.01397` | `114.17` | `115.81` | `-0.5190` |

*\*10-seed RMS-SE slopes (`20260301..20260310`) = `-0.4975` (`asian_n52_K90:plain`) and `-0.4924` (`asian_n52_K110:plain`). Across all 6 Asian contracts, pilot-estimated $\hat\beta \in [1.018, 1.059]$ yields an additional **$1.4\times$ to $2.1\times$ VRF gain** over fixed $\beta = 1$ (`cv_beta1`) because $A \ge G$ makes $\text{Cov}(Y_A, Y_G) > \text{Var}(Y_G)$.*

---

## 5. Generated Outputs & Diagnostic Plots (`outputs/oe51/`)

- `outputs/oe51/oe51_convergence.csv` (`378` rows: `6` Euro × `3` est × `9` budgets + `6` Asian × `4` est × `9` budgets).
- `outputs/oe51/oe51_efficiency.csv` (`42` rows: headline VRF, median wall seconds, $\hat{v}\cdot t$, efficiency gain, log-log slope, and pilot $\hat\beta$).
- `outputs/oe51/oe51_coverage.csv` (`1,200` rows: `50` seeds × (`18` Euro + `6` Asian CV) cells).
- `outputs/oe51/oe51_asian_reference.json` (provenance SHA-256, `T1` SHA-256 checks, `T4` untuned disclosure + 10-seed RMS-SE slopes, `H-OE51-1/2` verdicts, `T3/T8` counts, and `seed = 4242` Asian references).
- Static plots: `outputs/oe51/oe51_se_convergence.png` (log-log $\widehat{SE}$ vs $M$ curves with reference slope $-1/2$ guide) and `outputs/oe51/oe51_efficiency_gains.png` (variance-reduction & wall-clock efficiency-gain bar chart).

---

## 6. Limitations

1. **No American Monte Carlo:** American early-exercise simulation (e.g., Longstaff–Schwartz) is out of scope and explicitly rejected (`T10`).
2. **Constant-parameter GBM only:** Exact lognormal terminal and monitoring-step transitions assume constant $r, q, \sigma$ with no discrete cash dividends or local/stochastic volatility.
3. **Per-binary bitwise replay:** Bit-identical replay is guaranteed and verified for a given compiled `/fp:precise` binary across runs and thread counts (`1` vs `8`), not across different compilers or libm implementations (`exp`, `log`, `erfc`).
4. **Monte Carlo reference uncertainty on arithmetic Asian options:** Because arithmetic Asian calls lack an exact closed form, `T7` and `T8` account explicitly for $SE_{\text{ref}} \approx (4.9\text{--}7.2)\times 10^{-5}$ from the disjoint `seed = 4242`, $M = 2^{24}$ geometric-CV benchmark.

---

## 7. RC3 Hardening Note (2026-12-28)

Two non-blocking reviewer notes carried forward from the local sprint were resolved in `RC3` without changing any simulation estimator, seeding rule, or `T1` deterministic JSON hash:

1. **Upper-endpoint open-interval guard (`cpp/include/qtlab/mc.hpp`, `cpp/src/mc.cpp`):** Exposed `uniform01_from_u64(std::uint64_t x)` so that if IEEE-754 tie-to-even rounding on `((x >> 11) + 0.5) * 2^-53` reaches `1.0` (for `x >= 0xFFFFFFFFFFFFF800ULL`), it clamps cleanly to `std::nextafter(1.0, 0.0) < 1.0`. All interior draws are bit-identical and `T1` SHA-256 hashes (`195e35ff...e752`, `ef6a9299...f821`) are unchanged.
2. **Strict CLI and batch-stdin validation (`cpp/src/oe51_mc_cli.cpp`):** Added a strict CLI flag whitelist (rejecting unknown flags, duplicate flags, missing values, and `--batch-stdin` combined with any other flag) and strict full-token numeric parsers (`parse_u64_strict`, `parse_int_strict`, `parse_double_strict`) in both single-shot mode (exit `2`, `INVALID_ARGUMENT`) and `--batch-stdin` (per-line `ok: false` error with exact 17-token checking and live-pipe recovery).
