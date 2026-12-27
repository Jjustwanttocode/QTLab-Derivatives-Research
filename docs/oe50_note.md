# OE-50 Research Note: Event-Aligned Discrete Cash-Dividend Finite-Difference Model (Stretch)

> [!WARNING]
> Ex-dates and amounts are taken from the cache after the fact; announcement timing is unverified; not a point-in-time result.

- **Task:** `OE-50-31-DOC-R1` (updating `OE-50-DOC` for `OE-50-CORR-R1` commit `40cee45`, cherry-picked from `a17fbd3`, and refreshed `outputs/oe50/`, governed by frozen [docs/oe50_spec.md](oe50_spec.md)). **Workstream:** `options-pricing`
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Implementation revision:** `40cee45` (cherry-picked from `a17fbd3`, `OE-50-CORR-R1` on `93de077`/`f98f2d7`; opt-in C++17 library `qtlab_discrete_div` in `cpp/include/qtlab/discrete_div_fd.hpp` & `cpp/src/discrete_div_fd.cpp`, C++ gate/batch binary `cpp/tests/test_oe50_discrete_div.cpp`, and Python runner `python/qtlab_research/oe50_discrete_div.py` with `python/tests/test_oe50_discrete_div.py`).
- **Binary & test provenance:** MSVC Release `/W4 /fp:precise` with **`0` compiler warnings**; `test_oe50_discrete_div.exe` SHA-256 `24f5aff56f56c447b833ee3c5ef10670859443fbe145a500a2b295569226135a`; **`72/72` C++ checks passed** (`0` failures); `pytest python/tests/test_oe50_discrete_div.py`: **`6/6` passed** (`QTLAB_REQUIRE_REAL_PRICER=1`).
- **Default pricing untouched:** M1 BSM, M2A CRR (`american.cpp`, `implied_vol.cpp`), CLI, and NDJSON bridge are 100% unchanged; `qtlab_discrete_div` links `qtlab_fd_reference` (OE-20) read-only.

---

## 1. Mathematical & Implementation Verification

Direct code audit of `cpp/src/discrete_div_fd.cpp` and `python/qtlab_research/oe50_discrete_div.py` (`40cee45` / `a17fbd3`) against [docs/oe50_spec.md](oe50_spec.md) §§2–4 confirms exact adherence to all frozen equations, boundary regimes, and invariants:

1. **Domain validation, schedule semantics & no-double-counting (§2):**
   - `validate_params` runs at the entry of `price_discrete_div` and `solve_level_price` (before schedule normalization or boundary branches), rejecting non-finite `S, K, T, sigma, r, q` or `S <= 0, K <= 0, T < 0, sigma < 0` with `INVALID_ARGUMENT` (plus `!std::isfinite(u)` guard in `interp_uniform` and JSON escaping of `id`/`error` in `--batch`).
   - Non-finite event times/amounts or $D_k < 0$ (and $\delta_k \ge 1$ under proportional test dynamics) raise `INVALID_SCHEDULE`.
   - Dated ex-dividend timestamps map to year fractions via $t_k = (\text{ex\_date}\ 09{:}30\ \text{ET} - \text{val\_date}\ 16{:}00\ \text{ET}) / (365 \cdot 86400)$, keeping valuation-date ex-dates at $-6.5/(365\cdot 24) < 0$ (`dividend_before_valuation`) and expiry-date open ex-dates at $T - 6.5/(365\cdot 24) < T$ (active).
   - Horizon filtering retains strictly $0 < t_k < T$, records every excluded event (`dividend_before_valuation`, `dividend_at_or_after_expiry`, `zero_amount`), merges shared-$t_k$ cash jumps additively (and proportional test jumps multiplicatively via $1 - \prod (1-\delta_k)$), and sorts active jumps in strictly increasing time.
   - Supplying $q \neq 0$ alongside any active discrete dividend (or supplying out-of-scope `residual_yield`) raises `INVALID_ARGUMENT`.
2. **Exact deterministic boundary handling ($T = 0$ or $\sigma = 0$ with active jumps):**
   - At $T = 0$, both European and American values return exact `intrinsic`.
   - At $\sigma = 0, T > 0$ with active discrete dividends ($q = 0$ between events), `price_discrete_div` evolves the exact deterministic jump trajectory $S(t_k^-) = S(t_{k-1}^+) e^{r(t_k - t_{k-1})}$ and $S(t_k^+) = \max(S(t_k^-) - D_k, 0)$ (or $(1 - \delta_k)S(t_k^-)$) down to $S(T) = S(t_m^+) e^{r(T - t_m)}$, returning $V_{\text{Euro}} = e^{-rT}\text{payoff}(S(T))$ and $V_{\text{Amer}} = \max_{u \in \{0, t_1^-, t_1^+, \dots, t_m^-, t_m^+, T\}} e^{-ru}\text{payoff}(S(u))$ (`status = "exact_boundary"`, `e_ref = 0.0`, Greeks `NaN` / `undefined_at_boundary`).
3. **Nested uniform-$S$ grids, upwind M-matrix guarantee, Rannacher damping & jump projection (§3):**
   - At coarse level `L1` $(J, M) = (400, 400)$, $S_{\max}^{(0)} = \max(S, K)\max(4, e^{6\sigma\sqrt{T}})$, $j_0^{(1)} = \text{round}(J_1 S / S_{\max}^{(0)})$, $\Delta S_1 = S / j_0^{(1)}$, and $S_{\max} = J_1 \Delta S_1$. Finer levels `L2` $(800, 800)$ and `L3` $(1600, 1600)$ force $j_0^{(\ell)} = 2^{\ell-1} j_0^{(1)}$ over the identical $S_{\max}$, so $\Delta S$ halves exactly and spot $S$ sits on an exact grid node at every refinement level.
   - Each inter-event time segment $[t_{\text{lo}}, t_{\text{hi}}]$ receives $m_{\text{seg}}$ steps (`L1` $\max(4, \text{round}(M \cdot \Delta t_{\text{seg}} / T))$, scaled by `mult` $\in \{1, 2, 4\}$ on `L2`/`L3` so $\Delta t$ halves identically across levels) and starts with `4` implicit-Euler Rannacher half-steps ($\Delta t / 2$) at terminal payoff **and** immediately after every jump before resuming Crank–Nicolson.
   - Spatial discretization uses second-order central differences wherever $\sigma^2 j \ge |r|$ and switches to first-order forward ($r > 0$) or backward ($r < 0$) upwind drift at boundary-adjacent uniform-$S$ nodes near $S = 0$ where $\sigma^2 j < |r|$; `m_matrix_ok` directly verifies tridiagonal M-matrix signs (`lo[k] <= 0 && up[k] <= 0 && di[k] > 0 && di[k] + lo[k] + up[k] > 0`) at every interior node (`504 / 504` active synthetic cases pass).
   - Across each active ex-date $t_k$, backward jump mapping evaluates $S^+ = \max(S_j - D_k, 0)$ via 4-point cubic Lagrange interpolation on uniform-$S$ post-jump values (switching to linear in boundary-adjacent cells $u < 1$ or $u \ge J - 1$, clamping $S^+ = 0$ to the absorbing $S = 0$ boundary), followed for American options by pre-jump cum-dividend projection $V(S_j, t_k^-) = \max(V_{\text{interp}}, \text{payoff}(S_j))$.
   - Upper boundary $S_{\max}$ discounts only remaining future dividends strictly inside $(t, T)$: $S_{\max} - \sum_{t_m > t} D_m e^{-r(t_m - t)} - K e^{-r(T - t)}$ (and $\max(\cdot, S_{\max} - K)$ for American calls).
   - Every level solves PSOR ($\omega = 1.2$, `kPsorTolRel = 1e-13`, $\text{tol} = 10^{-13}\max(S, K)$, per-node sub-ULP floor $16\,\varepsilon\max(|v_j|, K)$, and 2-sweep consecutive Aitken hysteresis), Brennan–Schwartz projected tridiagonal elimination, and European Thomas elimination, checking $|V^{\text{PSOR}} - V^{\text{BS}}|_\infty \le 10^{-9}\max(S, K)$ (`kLcpAgreementRel = 1e-9`; measured worst-case across all `504` active synthetic cases is **`9.467e-11 * max(S, K)`**).
4. **Independent HHL Gauss–Hermite benchmark (§4 R5/R6):**
   - Orthonormal Golub–Welsch symmetric tridiagonal QL diagonalization ($d_i = 0$, $e_i = \sqrt{i/2}$, nodes $z_i = \sqrt{2}\lambda_i$, standard-normal probability weights $q_{0,i}^2$ summing to $1$) evaluates 1-D (256 vs 512 nodes) and nested 2-D ($128^2$ vs $256^2$ nodes) Haug–Haug–Lewis European spot-jump integrals with exact $S^+ = 0$ payoff handling ($K e^{-r(T - t_k)}$ for puts, $0$ for calls).

---

## 2. Gate Verification Table (`R1–R10`)

All ten pre-frozen gates in [docs/oe50_spec.md](oe50_spec.md) §4 pass (`72/72` C++ checks in `test_oe50_discrete_div.cpp`, plus all `720` synthetic grid cases in `outputs/oe50/oe50_synthetic_comparison.csv`):

| Gate | Specification Check | Pre-Frozen Tolerance | Measured Evidence (`oe50.discdiv.v1`, `40cee45` / `a17fbd3`) | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **R1** | Empty schedule delegates directly to OE-20 reference solver on OE-20 log-spot grid | Bitwise equal (`diff == 0.0`) | `delegated_to_oe20 = true`; `price`, `euro`, `delta`, `gamma`, `vega` bitwise identical across calls/puts and `72/72` `empty` grid rows (`0.0`) | **PASS** |
| **R2** | All-zero or out-of-horizon schedules drop events and match R1 bitwise | Bitwise equal (`diff == 0.0`) | `delegated_to_oe20 = true`; `max |disc - cont| = 0.0` across all `144` `out_of_horizon` + `zero_amount` grid rows (`216/216` total with R1) | **PASS** |
| **R3** | Event-aligned uniform-$S$ grid with $D = 0$ forced through jump & cubic-Lagrange code (`t_1 = 0.5T`) | $|V_R - V_R^{\text{OE20}}| \le \max(2\times 10^{-6}S, 2e_{\text{ref}})$ | $|V_R - V_R^{\text{OE20}}| = 2.91\times 10^{-5} \le 5.71\times 10^{-4}$ (`status = "stable"`) | **PASS** |
| **R4** | Proportional-dividend European FD vs exact $\text{BSM}(S\prod_k(1-\delta_k), q=0)$ | $|V_R - V^{\text{BSM}}| \le 10^{-6}S$ (`1e-4`); L3 $\le 10^{-5}S$ (`1e-3`) | 1-div call ($\delta_1=0.03$): $|V_R - \text{BSM}| = 6.58\times 10^{-9}$; 2-div put ($\delta=(0.02,0.025)$): $|V_R - \text{BSM}| = 1.90\times 10^{-8}$ (both `stable`) | **PASS** |
| **R5** | 1-cash-div European FD ($S=100, T=1, r=0.05, \sigma=0.25, t_1=0.5, D_1=2$; call $K=100$, put $K=105$) vs 256-node HHL (checked vs 512-node) | $|V_{256}-V_{512}| \le 10^{-10}S$; $|V_R - V^{\text{HHL}}| \le \max(2\times 10^{-6}S, 2e_{\text{ref}})$ | $|V_{256}-V_{512}| \le 3.20\times 10^{-14}$; call ($K=100$) $|V_R - V^{\text{HHL}}| = 1.48\times 10^{-8}$, put ($K=105$) $1.97\times 10^{-8}$ (both $\ll 2\times 10^{-4}$, `stable`; all `432` active 1-div synthetic rows $\le 1.921\times 10^{-6}$) | **PASS** |
| **R6** | 2-cash-div European FD ($(0.3, 1.0), (0.8, 1.0)$; call $K=100$, put $K=105$) vs $128\times 128$ 2-D HHL (checked vs $256\times 256$) | $|V_{128}-V_{256}| \le 10^{-10}S$; $|V_R - V^{\text{HHL}}| \le \max(2\times 10^{-6}S, 2e_{\text{ref}})$ | $|V_{128}-V_{256}| \le 1.60\times 10^{-14}$; call ($K=100$) $|V_R - V^{\text{HHL}}| = 1.20\times 10^{-8}$, put ($K=105$) $2.57\times 10^{-8}$ (both $\ll 2\times 10^{-4}$, `stable`; all `72` active 2-div synthetic rows $\le 2.00\times 10^{-6}$) | **PASS** |
| **R7** | American $\ge \max(\text{intrinsic}, \text{European})$ at every spatial node and level | Exact (`>= 0`) vs intrinsic; $\ge -10^{-10}S$ (`-1e-8`) vs European | `lb_min_vs_intrinsic >= 0.0` exact; across all **`504/504` active synthetic cases**, **`min lb_min_vs_european = -8.740e-9 >= -1e-8`** (`504/504` PASS) | **PASS** |
| **R8** | Merton (1973) call structure ($q=0, r \ge 0$): early exercise binds only at jump steps $t_k^-$ away from $S_{\max}$ | `non_jump_interior_binding_nodes == 0` | `0` interior non-jump bindings across unit gates and all `252/252` active synthetic call cases (`jump_binding_nodes = 1,235` at $t_1^- = 0.95$ on $K=90$ call) | **PASS** |
| **R9** | Monotonicity in $D_1 \in \{0, 0.5, 1.0, 2.0, 4.0\}$ on frozen L2 $(800, 800)$ grid | Put step $\ge -10^{-8}S$; call step $\le +10^{-8}S$ | All put increments strictly positive; all call increments strictly negative (`min step >= 0.0` in required direction) | **PASS** |
| **R10** | 3-level refinement stability (`L1/L2/L3` + OE-20 §3.7 rules) audited unmasked on every case | Unstable cases flagged `reference_unstable:<reasons>`, never masked | Enforced across all `720` synthetic cases (`605` `stable`, `115` `reference_unstable`) and `263` retrospective legs (`144` `stable`, `119` `reference_unstable`) | **PASS** |

Unit checks in `test_oe50_discrete_div.cpp` (`72/72`) and `test_oe50_discrete_div.py` (`6/6`) additionally verify `INVALID_ARGUMENT` on `spot <= 0` / `strike <= 0` / `T < 0` / `sigma < 0` / `NaN` / `Inf`, exact deterministic $\sigma = 0$ active-jump trajectories (`call 100/95/1/0.05/0/0.5/2 -> 7.682584848376`, `put 100/100/1/0/0/0.5/2 -> 2.0`, `put 100/100/1/0.05/0/0.5/10 -> Amer 7.284090323117 > Euro 4.876041570355`), `INVALID_SCHEDULE` on negative/NaN schedule entries, exclusion tags on $t_k \le 0$, $t_k \ge T$, and $D_k = 0$, additive merging + unsorted permutation invariance, `INVALID_ARGUMENT` rejection when $q \neq 0$ or `residual_yield` is passed, Black (1975) escrowed contrast separation from spot-jump HHL (`|escrowed - HHL| > 1e-3`), and bitwise determinism.

---

## 3. Three-Level Convergence (`L1 / L2 / L3`) & `reference_unstable` Disclosure

Every active discrete-dividend run executes `L1 = (400, 400)`, `L2 = (800, 800)`, and `L3 = (1600, 1600)` on nested uniform-$S$ grids ($\Delta S$ and $\Delta t$ halved at each step) using `qtlab::fdref::richardson` (OE-20 §3.5: $V_R = V_3 + (V_3 - V_2)/3$ with $p_{\text{eff}} = 2$ when monotone and apparent order $p = \log_2(|V_2 - V_1|/|V_3 - V_2|) \in [1.0, 3.0]$, fallback $V_R = V_3$ otherwise, and conservative error estimator **$e_{\text{ref}} = |V_3 - V_2|$**) together with OE-20 §3.7 stability gates (PSOR convergence, strict tridiagonal M-matrix signs, PSOR vs Brennan–Schwartz LCP agreement $\le 10^{-9}\max(S,K)$, monotone refinement $(V_2 - V_1)(V_3 - V_2) > 0$, $p \in [1.0, 3.0]$, and quarter-budget rule $e_{\text{ref}} \le 0.25 \times 2\times 10^{-5} S = 5\times 10^{-6} S$):

- **Hard PDE/LCP health (`100%` pass):** Across all `720` synthetic cases (`504` active) and all `263` retrospective M2A call legs, **zero** cases fail `unstable_psor`, `unstable_lcp` (`max lcp_max_diff / scale = 9.467e-11`), or `unstable_m_matrix` (`504/504` active pass).
- **Active stable synthetic convergence (`395 / 504` active-dividend cases; `605 / 720` overall `stable` including `210 / 216` delegated R1/R2 cases):**
  - On the **`395` active `stable`** synthetic cases ($S = 100$, where `$1.00 = 100 bps` and `$0.01 = 1 bp`): median apparent convergence order is **$p = 2.002$** (interquartile range **`[1.885, 2.130]`**, matching second-order CN–Rannacher + cubic-Lagrange convergence), with **median $e_{\text{ref}} = 1.136\times 10^{-4}$ USD (`0.0114 bps` of spot)** and maximum $e_{\text{ref}} = 4.908\times 10^{-4}$ USD (`0.0491 bps`, below the `$0.0005 = 0.0500 bps` quarter-budget threshold).
  - Across all **`605` `stable`** synthetic cases (`395` active + `210` OE-20-delegated zero-dividend rows): median $e_{\text{ref}} = 6.659\times 10^{-5}$ USD (`0.0067 bps` of spot).
- **Transparent breakdown of the `115 / 720` synthetic `reference_unstable` cases:**
  - `64` `unstable_price:order_out_of_range`, `28` `unstable_price:non_monotone_convergence`, `20` `e_ref_exceeds_quarter_budget`, and `3` `unstable_price:order_out_of_range,e_ref_exceeds_quarter_budget` (by comparison, the log-spot OE-20 continuous-$q_{\text{eq}}$ baseline has `688` `stable` and `32` `reference_unstable`).
  - Concentration: `43/115` occur on the two near-expiry jump schedules `1div_t0.95_D2.0` (`21` calls, `4` puts) and `1div_t0.95_D0.5` (`14` calls, `4` puts), where only $0.05T$ separates the terminal payoff kink at $K$ from the cubic-Lagrange jump shift and pre-jump call exercise kink at $K + D_1$, causing minor phase oscillation in $V_2 - V_1$ vs $V_3 - V_2$ across $\Delta S$. Even across all `115` flagged synthetic cases, median $e_{\text{ref}}$ is `$6.470\times 10^{-5}` (`0.0065 bps`) and worst-case $e_{\text{ref}}$ is `$1.164\times 10^{-3}` (**`0.1164 bps`** of spot).
- **Transparent breakdown of retrospective `reference_unstable` flags (`93 / 227` in `combined_15`, `26 / 36` in `SPY`):**
  - Driven by `order_out_of_range` (`65` `combined_15`, `12` `SPY`), `non_monotone_convergence` (`14` `combined_15`, `9` `SPY`), `order_out_of_range,e_ref_exceeds_quarter_budget` (`9` `combined_15`), `non_monotone_convergence,e_ref_exceeds_quarter_budget` (`3` `combined_15`), and `e_ref_exceeds_quarter_budget` (`2` `combined_15`, `5` `SPY`).
  - Root cause matches [docs/oe50_spec.md](oe50_spec.md) §9 item 3: M2A call legs are short-dated (`T ~ 30/365 yr`) with moderate-to-low equity/ETF $\sigma_{60}$ (`SPY` $\sigma_{60} \approx 0.10\text{--}0.15$, low-vol dividend stocks `KO/PEP/PG/JNJ/MRK` $\sigma_{60} \approx 0.12\text{--}0.20$), so $\sigma\sqrt{T}$ is small (`0.03–0.06`) while the uniform-$S$ domain spans $S_{\max} \ge 4\max(S, K)$, placing fewer spatial nodes across the local diffusion width than a log-spot grid.
  - Absolute discretization error remains tiny even on flagged legs: across all `227` `combined_15` legs, median $e_{\text{ref}}$ is **`0.0026 bps`** of spot and max $e_{\text{ref}}$ is **`0.1550 bps`** (`$0.00191`); across all `36` `SPY` legs, median $e_{\text{ref}}$ is **`0.0059 bps`** and max $e_{\text{ref}}$ is **`0.2161 bps`** (`$0.01379`).

---

## 4. Synthetic Comparison (`720` Cases) & Hypothesis `H-OE50-1`

### 4.1 Continuous Equivalent Yield ($q_{\text{eq}}$) vs Discrete Cash Jump by Schedule (`S = 100`)

For each of the `72` base contracts ($K \in \{90, 100, 110\}$, $T \in \{30/365, 0.25, 1.0\}$, $r \in \{0.0, 0.05\}$, $\sigma \in \{0.20, 0.40\}$, call & put) and `10` schedules (`720` pairs), $q_{\text{eq}}$ matches dividend PV via $S(1 - e^{-q_{\text{eq}}T}) = \sum_k D_k e^{-r t_k}$ (`bps` = $10^4 / S$):

| Schedule | Option | Cases (`stable`) | Mean $\Delta_{\text{Amer}}$ (bps) | Min / Max $\Delta_{\text{Amer}}$ (bps) | Mean $\Delta_{\text{Euro}}$ (bps) | Mean $\Delta\text{EEP}$ (bps) | Max $e_{\text{ref}}$ ($) |
| :--- | :---: | :---: | --: | --: | --: | --: | --: |
| `empty` | call / put | `36 (36)` / `36 (34)` | `+0.00` / `+0.00` | `[+0.00, +0.00]` / `[+0.00, +0.00]` | `+0.00` | `+0.00` / `+0.00` | `3.26e-4` |
| `out_of_horizon` ($1.1T$) | call / put | `36 (36)` / `36 (34)` | `+0.00` / `+0.00` | `[+0.00, +0.00]` / `[+0.00, +0.00]` | `+0.00` | `+0.00` / `+0.00` | `3.26e-4` |
| `zero_amount` ($D=0$) | call / put | `36 (36)` / `36 (34)` | `+0.00` / `+0.00` | `[+0.00, +0.00]` / `[+0.00, +0.00]` | `+0.00` | `+0.00` / `+0.00` | `3.26e-4` |
| `1div_t0.10_D0.5` | call | `36 (32)` | `-1.64` | `[-10.93, +2.23]` | `+0.31` | `-1.95` | `4.55e-4` |
| `1div_t0.10_D0.5` | put | `36 (30)` | `+4.08` | `[+0.02, +30.48]` | `+0.31` | `+3.77` | `1.08e-3` |
| `1div_t0.10_D2.0` | call | `36 (31)` | `-7.87` | `[-34.21, +3.70]` | `+1.26` | `-9.13` | `4.64e-4` |
| `1div_t0.10_D2.0` | put | `36 (31)` | `+11.08` | `[+0.06, +72.57]` | `+1.26` | `+9.82` | `1.11e-3` |
| `1div_t0.50_D0.5` | call | `36 (27)` | `+2.28` | `[+0.04, +19.03]` | `+1.55` | `+0.73` | `4.57e-4` |
| `1div_t0.50_D0.5` | put | `36 (31)` | `+3.34` | `[+0.12, +18.26]` | `+1.55` | `+1.78` | `1.09e-3` |
| `1div_t0.50_D2.0` | call | `36 (27)` | `+13.80` | `[+0.20, +58.23]` | `+6.26` | `+7.54` | `7.22e-4` |
| `1div_t0.50_D2.0` | put | `36 (32)` | `+12.76` | `[+0.32, +44.22]` | `+6.26` | `+6.49` | `1.13e-3` |
| `1div_t0.95_D0.5` | call | `36 (22)` | `+16.82` | `[+1.39, +38.27]` | `+2.94` | `+13.88` | `7.32e-4` |
| `1div_t0.95_D0.5` | put | `36 (32)` | `+0.53` | `[-9.71, +7.54]` | `+2.94` | `-2.41` | `9.13e-4` |
| `1div_t0.95_D2.0` | call | `36 (15)` | **`+66.83`** | **`[+5.46, +128.09]`** | `+11.77` | **`+55.05`** | `1.16e-3` |
| `1div_t0.95_D2.0` | put | `36 (32)` | `+8.46` | `[-24.41, +30.13]` | `+11.77` | `-3.32` | `6.60e-4` |
| `2div_t0.3_0.8_D1.0` | call | `36 (22)` | `+13.25` | `[+0.22, +37.82]` | `+6.85` | `+6.39` | `4.28e-4` |
| `2div_t0.3_0.8_D1.0` | put | `36 (31)` | `+8.99` | `[+0.35, +21.58]` | `+6.85` | `+2.14` | `8.79e-4` |

**Economic mechanisms observed:**
1. **European variance effect ($\Delta_{\text{Euro}} > 0$, identical for calls and puts by PV-matched put–call parity):** Under spot-jump dynamics with constant $\sigma$, the full spot $S_t$ diffuses at $\sigma S_t$ until $t_k^-$ before shifting downward by $D_k$, giving slightly larger terminal variance than continuous yield $q_{\text{eq}}$ (`+0.31 bps` at $t_1 = 0.10T, D=0.5$ up to `+11.77 bps` at $t_1 = 0.95T, D=2.0$).
2. **Timing asymmetry for American exercise:** An **early** dividend ($t_1 = 0.10T, D=2.0$) raises American **put** value (`+11.08 bps`, max `+72.57 bps`) because post-jump puts can be exercised immediately after the cash drop, while slightly lowering American **call** value (`-7.87 bps`) relative to high-$q_{\text{eq}}$ early exercise because exercising at $0.10T^-$ forfeits $90\%$ of remaining time value. Conversely, a **late** dividend ($t_1 = 0.95T, D=2.0$) lets an ITM American **call** capture almost the entire option life with zero dividend leakage and then exercise cum-dividend at $0.95T^-$ (`+66.83 bps` mean across all 36 calls, up to `+128.09 bps`).

### 4.2 Pre-Registered Hypothesis `H-OE50-1` Verdict: **`SUPPORTED`** (`6 / 6` Cases)

Pre-registered test ([docs/oe50_spec.md](oe50_spec.md) §5): for all `6` American call cases with $S = 100, K = 90, r = 0.05, t_1 = 0.95T, D = 2.0$, $V_{\text{Amer}}^{\text{disc}} - V_{\text{Amer}}^{\text{cont}}(q_{\text{eq}}) > 2 \max(e_{\text{ref}}^{\text{disc}}, e_{\text{ref}}^{\text{cont}})$:

| Case | $T$ (yr) | $\sigma$ | $q_{\text{eq}}$ | $V_{\text{Amer}}^{\text{disc}}$ ($) | $V_{\text{Amer}}^{\text{cont}}$ ($) | $\Delta_{\text{Amer}}$ ($) | $\Delta_{\text{Amer}}$ (bps) | $2\max(e_{\text{ref}})$ ($) | Ratio $\Delta / 2e_{\text{ref}}$ | FD Status (`R8` non-jump / jump binds) |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | :--- |
| `S0026` | `0.08219` | `0.20` | `0.2448` | `10.401399` | `10.000000` | **`+0.401399`** | **`+40.14`** | `0.000169` | `2,378x` | `stable` (`0` / `1,240`) |
| `S0036` | `0.08219` | `0.40` | `0.2448` | `11.276817` | `10.331599` | **`+0.945218`** | **`+94.52`** | `0.000490` | `1,928x` | `stable` (`0` / `1,239`) |
| `S0066` | `0.25000` | `0.20` | `0.0798` | `11.578275` | `10.297339` | **`+1.280936`** | **`+128.09`** | `0.000570` | `2,248x` | `reference_unstable:non_monotone` (`0` / `1,240`) |
| `S0076` | `0.25000` | `0.40` | `0.0798` | `14.189163` | `13.063850` | **`+1.125314`** | **`+112.53`** | `0.000197` | `5,707x` | `reference_unstable:non_monotone` (`0` / `1,235`) |
| `S0106` | `1.00000` | `0.20` | `0.0193` | `16.439583` | `15.180719` | **`+1.258864`** | **`+125.89`** | `0.000236` | `5,324x` | `reference_unstable:order_out_of_range` (`0` / `1,235`) |
| `S0116` | `1.00000` | `0.40` | `0.0193` | `22.690230` | `21.624899` | **`+1.065332`** | **`+106.53`** | `0.000127` | `8,400x` | `reference_unstable:order_out_of_range` (`0` / `1,463`) |

All `6/6` cases exceed $2\max(e_{\text{ref}})$ by **`1,928x` to `8,400x`** (`+40.14 bps` to `+128.09 bps`). Both strictly `stable` $T = 30/365$ cases (`S0026`, `S0036`) confirm the effect cleanly, and on the four $T \in \{0.25, 1.0\}$ cases flagged `reference_unstable` due to near-expiry kink phase, raw level prices `L1/L2/L3` move by at most `$0.00045` (`0.045 bps`) compared to `+$1.065` to `+$1.281` (`+106.5` to `+128.1 bps`) of discrete-vs-continuous price difference.

---

## 5. Retrospective Ex-Dividend Call Sensitivity (`docs/oe50_spec.md` §8 — Exploratory, Not Point-in-Time)

> [!WARNING]
> Ex-dates and amounts are taken from the cache after the fact; announcement timing is unverified; not a point-in-time result.

### 5.1 Sample, Split-Basis Hygiene & Flag Provenance

- **Sample (`outputs/oe50/oe50_retrospective_exdiv_calls.csv`):** All M2A call legs with `ex_dividend_in_window_flag == True` from frozen `m2a_leg_results.csv`: **`227` legs across `9` dividend-paying stocks** in `combined_15` (`AAPL, ABBV, JNJ, KO, MRK, MSFT, NVDA, PEP, PG`; the 6 non-payers in `combined_15` have 0 ex-div legs) plus **`36` legs in `SPY`** (`263` legs total). Every output row carries `retrospective = True` and `exploratory = True`.
- **Zero missing schedules & split-basis alignment:** `n_zero_cash_found = 0` (`100%` of flagged legs matched $\ge 1$ cached cash dividend in $(t_{\text{val}}, T]$). Exactly **`4` legs spanned a stock split** between valuation and ex-date (`NVDA` valuation dates `2024-05-15 K=945`, `2024-05-22 K=950`, `2024-05-29 K=1150`, and `2024-06-05 K=1220`, spanning NVDA's `2024-06-10` 10-for-1 split before its `2024-06-11` ex-date); `spot_basis_dividend_schedule` multiplied the post-split `$0.01` dividend by `10.0` to `$0.10` on the pre-split valuation spot basis (`S ~ $946–$1,224`).

### 5.2 Descriptive Sensitivity Summary (No Hypothesis Test)

Unlike §4 (where $q_{\text{eq}}$ was matched to the in-window discrete dividend PV), M2A's `amer_60` and `euro_bsm_60` use a **trailing-twelve-month annualized continuous yield $q$**, which leaks only $\approx (T/1\text{ yr})\times \text{annual dividend} \approx \frac{1}{12}$ of annual dividends over a ~30-day option window (`17.23 bps` of spot equal-stock mean on `combined_15`, `9.42 bps` on `SPY`). Conditioning on `ex_dividend_in_window_flag == True` selects the ~30-day windows containing a **full quarterly cash dividend** (`56.01 bps` of spot equal-stock mean on `combined_15`, `30.56 bps` on `SPY` — roughly $3.25\times$ the 30-day TTM continuous leakage). Consequently:
1. **European call values drop** by **`-18.87 bps`** equal-stock mean on `combined_15` (`-10.85 bps` on `SPY`) when replacing smooth TTM $q$ with the actual in-window quarterly cash drop ($q = 0$).
2. **American call values drop by substantially less** (**`-11.42 bps`** equal-stock mean on `combined_15`, **`-6.82 bps`** on `SPY`) because discrete cash jumps generate **`+7.45 bps`** of pre-ex-date American call early-exercise premium (`+4.03 bps` on `SPY`), whereas continuous-$q$ call EEP on these legs was `0.00 bps`.

| Group / Ticker | Legs (`stable`) | Split Legs | Cash Div / Spot (bps) | M2A $1-e^{-qT}$ (bps) | Mean $\Delta_{\text{Amer}}$ (bps) | Mean $\Delta_{\text{Euro}}$ (bps) | Mean $\text{EEP}_{\text{cont}} \to \text{EEP}_{\text{disc}}$ (bps) | Mean $|\text{Amer}-\text{mid}|$ Cont vs Disc (bps) | Mean $|\text{Euro}-\text{mid}|$ Cont vs Disc (bps) |
| :--- | :---: | :---: | --: | --: | --: | --: | --: | --: | --: |
| `AAPL` | `28 (25)` | `0` | `11.90` | `3.80` | `-3.36` | `-3.95` | `0.00 -> 0.59` | `62.10` vs `63.62` | `62.10` vs `64.11` |
| `ABBV` | `20 (8)` | `0` | `82.90` | `25.80` | `-15.45` | `-27.32` | `0.00 -> 11.87` | `60.00` vs `64.83` | `60.00` vs `65.35` |
| `JNJ` | `16 (8)` | `0` | `79.69` | `24.20` | `-14.84` | `-26.65` | `0.00 -> 11.81` | `44.97` vs `40.75` | `44.97` vs `36.48` |
| `KO` | `27 (8)` | `0` | `73.51` | `23.06` | `-15.36` | `-24.10` | `0.00 -> 8.74` | `24.12` vs `21.64` | `24.12` vs `22.16` |
| `MRK` | `24 (11)` | `0` | `82.41` | `25.63` | `-16.66` | `-27.81` | `0.02 -> 11.17` | `54.28` vs `48.99` | `54.27` vs `51.37` |
| `MSFT` | `31 (23)` | `0` | `18.50` | `5.56` | `-4.93` | `-6.64` | `0.00 -> 1.71` | `74.35` vs `74.49` | `74.35` vs `76.12` |
| `NVDA` | `32 (27)` | `4` | `0.72` | `0.18` | `-0.27` | `-0.27` | `0.00 -> 0.00` | `100.33` vs `100.33` | `100.33` vs `100.33` |
| `PEP` | `26 (13)` | `0` | `90.23` | `27.20` | `-16.27` | `-30.43` | `0.01 -> 14.17` | `43.62` vs `32.04` | `43.61` vs `23.12` |
| `PG` | `23 (11)` | `0` | `64.20` | `19.61` | `-15.61` | `-22.62` | `0.00 -> 7.01` | `34.41` vs `44.25` | `34.41` vs `44.93` |
| **`combined_15` equal-stock (`9` stocks)** | **`227 (134)`** | **`4`** | **`56.01`** | **`17.23`** | **`-11.42`** | **`-18.87`** | **`0.00 -> 7.45`** | **`55.35` vs `54.55`** | **`55.35` vs `53.77`** |
| *`combined_15` pooled (`227` legs)* | *`227 (134)`* | *`4`* | *`51.31`* | *`15.79`* | *`-10.57`* | *`-17.30`* | *`0.00 -> 6.74`* | *`57.50` vs `56.66`* | *`57.50` vs `56.04`* |
| *`combined_15` `stable`-only equal-stock (`9` stocks)* | *`134 (134)`* | *`4`* | *`55.41`* | *`17.07`* | *`-13.20`* | *`-18.32`* | *`0.00 -> 5.13`* | *`55.52` vs `53.06`* | *`55.52` vs `50.91`* |
| **`SPY` (`1` ETF)** | **`36 (10)`** | **`0`** | **`30.56`** | **`9.42`** | **`-6.82`** | **`-10.85`** | **`0.00 -> 4.03`** | **`47.38` vs `47.28`** | **`47.38` vs `47.50`** |
| *`SPY` `stable`-only* | *`10 (10)`* | *`0`* | *`29.73`* | *`9.47`* | *`-8.35`* | *`-10.31`* | *`0.00 -> 1.96`* | *`74.49` vs `76.33`* | *`74.49` vs `76.64`* |

Note that distance to market `mid` (`~55 bps` on `combined_15`, `~47 bps` on `SPY`) is dominated by the historical $\sigma_{60}$ vs implied-volatility spread rather than the dividend convention (`-0.80 bps` equal-stock change on `combined_15`, `-0.10 bps` on `SPY`), and per §8 no point-in-time claim or hypothesis test is made on these retrospective figures.

---

## 6. Limitations

1. **Retrospective corporate-actions cache (not point-in-time):** Cached ex-dividend dates and cash amounts in `data/raw/` carry no declaration/announcement timestamps; §5 above is strictly exploratory sensitivity analysis after the fact and cannot be used for point-in-time trading or forecast claims without a dated dividend-announcement feed.
2. **Spot-jump dynamics with constant $\sigma$:** Between jumps, $S_t$ follows geometric Brownian motion with constant $\sigma$ (not rescaled when $S$ drops by $D_k$, unlike Black's escrowed-spot model).
3. **Deterministic cash dividends:** Dividend size and timing uncertainty, special-dividend surprises, and dividend cuts/suspensions are not modeled.
4. **Uniform-$S$ grid resolution at very small $\sigma\sqrt{T}$:** Because cash shifts require translation-friendly uniform-$S$ spacing across $[0, S_{\max}]$ with $S_{\max} \ge 4\max(S, K)$, short-dated low-volatility contracts (small $\sigma\sqrt{T}$) place fewer nodes across the local diffusion zone and near-expiry kink phase, yielding `reference_unstable` order/monotonicity flags on `115/720` synthetic cases and `119/263` ~30d retrospective legs even though worst-case $e_{\text{ref}}$ stays $\le 0.12\text{ bps}$ (synthetic) and $\le 0.22\text{ bps}$ (retrospective). Stretched/sinh spatial meshes around $S$ and $K$ would reduce kink-phase oscillation if discrete dividends are promoted beyond stretch scope.
5. **Spot floor convention $\max(S - D_k, 0)$:** Capping a cash dividend at the pre-jump spot preserves non-negativity and absorbing $S = 0$ boundary consistency; OCC contract-adjustment rules for extraordinary special dividends follow separate exchange rules not modeled here.
