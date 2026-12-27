# M2A Frozen Pre-Analysis Specification — American CRR Tree, Implied-Volatility Solver, and M1B–M1D Pricing-Gap Decomposition

- **Task ID:** `M2A-SPEC` (parent `M2A-001`) · **Workstream:** `shared` (`options-pricing` §1–§2, `trading-research` §3)
- **Branch / base revision:** `shared/M2A-american-tree-iv-vrp` @ `7c39619a8150aedd6a49aa2178b20400ef199f51`
- **Author:** `researcher-10` · **Status:** **Proposed frozen pre-analysis specification** (pending Lead acceptance of `PROP-M2A-SPEC`)
- **Freeze statement:** Written **before** any Stage 2 code and **before** any M2A empirical run. The author did **not** read `outputs/m1d/` (or any `outputs/` file) and did not compute any American price, implied volatility, or pricing error on market data. Numerical tolerances and reference vectors in §1–§2 were calibrated **only** on synthetic inputs with a throwaway NumPy prototype of exactly the algorithm frozen below (no market data touched).
- **Out of scope (explicit):** M2B EWMA volatility; M2C SPY post-shock reversal; volatility smiles/surfaces; discrete-dividend lattices; Monte Carlo; any paid or new data fetch; any change to M1 European numerics.

Normative keywords: **MUST / MUST NOT / SHOULD** as in RFC 2119. All formulas use $S$ spot, $K$ strike, $T$ years, $r$, $q$ continuously compounded annualised decimals, $\sigma$ annualised decimal volatility, exactly as in `docs/m1_spec.md` §2.

---

## 1. C++17 American CRR Binomial Pricer (`options-pricing`)

### 1.1 Library API (new files; `bsm.hpp` / `bsm.cpp` numerics MUST stay byte-identical)

```cpp
// cpp/include/qtlab/american.hpp
namespace qtlab {
constexpr int kDefaultSteps = 500;   // default N
constexpr int kMinSteps     = 2;     // Gamma needs tree level 2
constexpr int kMaxSteps     = 20000; // hard cap on N_eff (the smoothing partner N_eff+1 is allowed)
struct AmericanResult {
  double price, delta, gamma, vega;   // vega per +0.01 vol; NaN == JSON null exactly where §1.7 says
  bool   exact_boundary;              // true for T == 0 or sigma == 0 (no lattice used)
  int    steps_effective;             // N_eff (0 when exact_boundary)
  double crr_american_price;          // smoothed raw CRR American (NaN when exact_boundary)
  double crr_european_price;          // smoothed CRR European on the same lattice (NaN when exact_boundary)
  double bsm_european_price;          // qtlab::bsm_evaluate(...).price, unchanged M1 code path
  double early_exercise_premium;      // price - bsm_european_price (>= 0 exactly, §1.9)
  double intrinsic;                   // max(S-K,0) or max(K-S,0)
  bool   intrinsic_floor_applied;     // §1.4
  double exercise_time;               // years; NaN (null) unless §1.7 defines it
  std::vector<std::string> warnings;
};
AmericanResult american_crr_evaluate(OptionType type, double spot, double strike, double expiry,
                                     double rate, double dividend, double sigma,
                                     int steps = kDefaultSteps);
}
```

Input validation is identical to `bsm_evaluate` (finite inputs, `S > 0`, `K > 0`, `T >= 0`, `sigma >= 0`) plus `kMinSteps <= steps <= kMaxSteps`; violations throw `std::invalid_argument`.

### 1.2 Exact CRR parameterisation (interior domain $T > 0$, $\sigma > 0$)

For a lattice with $n$ steps:

$$\Delta t = T/n,\quad a = \sigma\sqrt{\Delta t},\quad u = e^{a},\quad d = 1/u = e^{-a},\quad g = e^{(r-q)\Delta t},\quad p = \frac{g - d}{u - d},\quad p_d = 1 - p,\quad \text{disc} = e^{-r\Delta t}.$$

- Implementation constants: `u = std::exp(a)`, `d = std::exp(-a)` (not `1.0/u`), `g = std::exp((r-q)*dt)`, `p = (g-d)/(u-d)`, `pd = 1.0 - p`, `disc = std::exp(-r*dt)`; Greeks use `S*u`, `S*d`, `S*std::exp(2*a)`, `S*std::exp(-2*a)`.
- Node price at level $i \in \{0..n\}$, index $j \in \{0..i\}$: $S_{i,j} = S \cdot \exp\big((2j - i)\,a\big)$, taken from a table `pw[k] = S * std::exp(k * a)` for $k = -(n+1) .. (n+1)$ (one `exp` per distinct $k$; **no** repeated multiplication by $u$).
- Terminal values: $V^A_{n,j} = V^E_{n,j} = \text{payoff}(S_{n,j})$, payoff $= \max(S-K,0)$ (call) / $\max(K-S,0)$ (put).
- Backward induction, $i = n-1, \dots, 0$, with this exact operation order:
  `cE = disc * (p * VE[j+1] + pd * VE[j]); VE[j] = cE;`
  `cA = disc * (p * VA[j+1] + pd * VA[j]); VA[j] = std::max(cA, payoff(S_{i,j}));`
- Both value arrays (American `VA`, European `VE`) are advanced in the **same** pass. Levels 1 and 2 are retained for Greeks (§1.5).

### 1.3 Ultra-low-volatility stability boundary (no silent degeneration)

$0 < p < 1 \iff |r-q|\,\Delta t < \sigma\sqrt{\Delta t} \iff n > (r-q)^2 T/\sigma^2$. M2A freezes a **margin-2 rule** $|r-q|\sqrt{\Delta t} \le \sigma/2$ (keeps $p$ roughly within $[0.25, 0.75]$):

1. $N_{\text{stab}} = \lceil 4 (r-q)^2 T / \sigma^2 \rceil$ (0 when $r = q$).
2. $N_{\text{eff}} = \max(N_{\text{req}}, N_{\text{stab}})$. The smoothing pair is $(N_{\text{eff}}, N_{\text{eff}}+1)$; the larger partner is automatically stable.
3. If $N_{\text{eff}} > 20000$ (`kMaxSteps`): throw `std::invalid_argument("lattice unstable: ...")` (CLI: `{"ok":false,...}` exit 2; batch `error_code = "NUMERICAL_FAILURE"`). No clamping of $p$, no fallback lattice.
4. After building each lattice the implementation MUST also assert `p > 0 && p < 1 && std::isfinite(p)` in floating point (defensive; unreachable under rule 1–2) and fail the same way otherwise.
5. When $N_{\text{eff}} > N_{\text{req}}$ append the warning `"steps raised from <N_req> to <N_eff> for lattice stability (|r-q|*sqrt(dt) <= sigma/2)"` and report `steps_effective`.

**Overflow guard:** if any `pw[k]` or any value is non-finite, fail with `NUMERICAL_FAILURE` (`"lattice overflow"`). (For the M2A study, $T \le 45/365$ and $\sigma \le 20$ give $\sigma\sqrt{T(N+1)} \le 157$, far from overflow.)

### 1.4 Odd/even smoothing and control-variate estimator (frozen choice)

Let $A_n, E_n$ be the raw CRR American/European root values with $n$ steps. With $N = N_{\text{eff}}$:

$$\bar A = \tfrac12(A_N + A_{N+1}),\qquad \bar E = \tfrac12(E_N + E_{N+1}),\qquad \text{EEP}_{\text{lat}} = \tfrac12\big[(A_N - E_N) + (A_{N+1} - E_{N+1})\big] \;(\ge 0 \text{ exactly}),$$

$$\boxed{P_{\text{Amer}} = \max\big(\text{BSM}_{\text{Euro}} + \text{EEP}_{\text{lat}},\ \text{intrinsic}\big)}\qquad (\texttt{intrinsic\_floor\_applied} = [\text{BSM}+\text{EEP}_{\text{lat}} < \text{intrinsic}]).$$

`crr_american_price` $= \bar A$, `crr_european_price` $= \bar E$, `bsm_european_price` $=$ M1 `bsm_evaluate` price, `early_exercise_premium` $= P_{\text{Amer}} - \text{BSM}_{\text{Euro}}$.

**Justification (calibrated on synthetic vectors, §1.10):**

| Option | Verdict | Reason |
| :--- | :--- | :--- |
| Raw CRR, single $N$ | Rejected | Odd/even sawtooth; across V1–V7 at $N=500$ the unsmoothed error is 1.6–228× the smoothed error (e.g. V2: $-3.99\times10^{-3}$ vs $-2.4\times10^{-4}$); a single $N$ can be accidentally closer at a specific $N$ (V6 at $N=1000$), which is exactly the parity instability being removed. |
| **Average $N$ and $N+1$** | **Chosen** | Convex (positive-weight) combination of two monotone backward operators ⇒ preserves every order invariant exactly ($\bar A \ge \bar E$, $\bar A \ge$ intrinsic) and continuity in $\sigma$; on a 0.005-step $\sigma$ scan it halved the non-monotone steps and cut the largest $\sigma$-decrease 4.5× (−1.75e-4 → −3.9e-5) and the FD-vega error ~2× vs raw. |
| BBSR (BS-smoothed last step + Richardson $2P_{2N}-P_N$) | Rejected for M2A | Faster convergence, but Richardson has a negative weight: the order invariants ($P_A \ge P_E$, $P_A \ge$ intrinsic) and local $\sigma$-monotonicity needed by the IV root-finder are no longer guaranteed; adds a second analytic insertion point. |
| Leisen–Reimer / Tian | Rejected | Different lattice than the requested CRR; out of M2A scope. |
| **Control variate** $(\text{BSM} - \bar E)$ | **Chosen on top of averaging** | Removes the European lattice bias; makes $P_A \ge \text{BSM}$ hold **bitwise**; makes the no-early-exercise identities (§1.9 I3) hold to ~1e-14, so zero-dividend calls show EEP $= 0$ instead of lattice noise. Its American error at $N=500$ is the same order as raw smoothed CRR (V1: 9.0e-4 vs 6.6e-4; V4 short-dated: 1.7e-4 vs 1.7e-4). |

`N = 500` is the default: for 21–45 DTE study legs the American error is ~$2\times10^{-4}$ per \$100 spot (≈0.02 bps), two to three orders below the bps-scale market gaps under study, at an expected cost of order 1 ms per price in C++ (estimate; to be measured in Stage 2).

### 1.5 Greeks (interior domain)

Per raw lattice $n$ (American and European separately, levels 1–2):

$$\Delta_n = \frac{V_{1,1} - V_{1,0}}{S u - S d},\qquad \Gamma_n = \frac{\dfrac{V_{2,2}-V_{2,1}}{S u^2 - S} - \dfrac{V_{2,1}-V_{2,0}}{S - S d^2}}{\tfrac12\,(S u^2 - S d^2)}$$

with $S u^2 = S e^{2a}$, $S d^2 = S e^{-2a}$. Smoothed $\bar\Delta^{A}, \bar\Gamma^{A}, \bar\Delta^{E}, \bar\Gamma^{E}$ are the $(N, N+1)$ averages. Reported (control-variate) Greeks:

- `delta` $= \bar\Delta^{A} - \bar\Delta^{E} + \Delta_{\text{BSM}}$, `gamma` $= \bar\Gamma^{A} - \bar\Gamma^{E} + \Gamma_{\text{BSM}}$; if `intrinsic_floor_applied`: `delta` $= +1$ (call) / $-1$ (put), `gamma` $= 0$.
- `vega` (per $+0.01$ vol, `"vega_unit":"per_0.01_vol"`): central difference of the full estimator $P_{\text{Amer}}$ with $h = \min(0.01, \sigma/2)$: $\text{vega} = 0.01\,[P(\sigma+h) - P(\sigma-h)]/(2h)$; each bumped price uses the same $N_{\text{req}}$ (its own $N_{\text{eff}}$). If a bumped evaluation fails (§1.3), `vega = null` with a warning; the price is still returned.
- Interior Greeks are always finite (never `null`).

### 1.6 Precedence

`T == 0` (Case A) takes precedence over `sigma == 0` (Case B), as in M1 §2.5. Otherwise the lattice is used.

### 1.7 Exact boundary values (no lattice)

**Case A — `T == 0`:** identical to M1 Case A: price = intrinsic, `vega = 0.0`; $S \ne K$: `delta` $\in\{1,0\}$ (call) / $\{0,-1\}$ (put), `gamma = 0.0`; $S == K$: `delta = gamma = null` + the M1 warning text. `exercise_time = 0.0` if intrinsic $> 0$ else `null`. `bsm_european_price` = M1 value (= intrinsic), so EEP $= 0$.

**Case B — `sigma == 0, T > 0` (deterministic path $S_t = S e^{(r-q)t}$):** the exercise value at time $\tau$ discounted to 0 is
$f_{\text{call}}(\tau) = S e^{-q\tau} - K e^{-r\tau}$, $f_{\text{put}}(\tau) = -f_{\text{call}}(\tau)$. Since $f'(\tau) = 0 \iff e^{(q-r)\tau} = qS/(rK)$ has at most one root, the maximum over $[0,T]$ lies in the candidate set
$\mathcal{C} = \{0, T\} \cup \{\tau^*\}$ where $\tau^* = \ln\!\big(rK/(qS)\big)/(r-q)$ is included **only if** $r\,q > 0$, $r \ne q$ and $0 < \tau^* < T$.
Let $f_{\max} = \max_{c\in\mathcal{C}} f(c)$ and $\text{tol}_k = 10^{-14}\max(S, K)$.

- `price` $= \max(0, f_{\max})$; `bsm_european_price` $= \max(0, f(T))$ (M1 Case B value), EEP = price − that.
- If $|f_{\max}| \le \text{tol}_k$ (zero-payoff kink): `delta = gamma = null`, warning; `exercise_time = null`.
- If $f_{\max} < -\text{tol}_k$: `delta = gamma = 0.0`, `exercise_time = null`.
- Else: tied set $\mathcal{T} = \{c : f(c) \ge f_{\max} - \text{tol}_k\}$, `exercise_time` $t^* = \min \mathcal{T}$ (deterministic, earliest). If $\mathcal{T}$ contains candidates with different $e^{-qc}$ (non-unique optimal exercise with different $S$-sensitivities): `delta = gamma = null` + warning. Otherwise `delta` $= \pm e^{-q t^*}$ (+ call / − put) and `gamma` $= q e^{-q t^*}/(S\,|r-q|)$ if $t^* = \tau^*$ (interior; envelope theorem with $d\tau^*/dS = -1/(S(r-q))$), else `gamma = 0.0`.
- `vega = null` always in Case B, with warning `"American vega at sigma == 0, T > 0 is not defined as a two-sided derivative; returned as null"` (deliberate difference from M1 European Case B, where the one-sided limit is provably 0; for the American free boundary that limit is not established here).

### 1.8 CLI ownership note

The CLI contract shared by §1 and §2 is frozen in §2.5 (single binary `bsm_pricer_cli`).

### 1.9 Invariants and tolerances (MUST be automated in `ctest`)

| ID | Invariant | Tolerance |
| :--- | :--- | :--- |
| I1 | $A_n \ge E_n$ for every raw lattice; $\bar A \ge \bar E$ | exact (bitwise; IEEE ops are monotone for $p, p_d, \text{disc} \ge 0$) |
| I2 | $P_{\text{Amer}} \ge \text{intrinsic}$ and $P_{\text{Amer}} \ge \text{BSM}_{\text{Euro}}$; EEP $\ge 0$ | exact (bitwise) |
| I3 | No-early-exercise identities: call with $q \le 0$ **and** $r \ge 0$; put with $r \le 0$ **and** $q \ge 0$: $P_{\text{Amer}}$, `delta`, `gamma` equal BSM | $|\Delta P| \le 10^{-12}\max(S,K)$, $|\Delta\delta| \le 10^{-12}$, $|\Delta\Gamma| \le 10^{-12}/S$ (note: $q = 0$ alone is **not** sufficient — with $r < 0$ early exercise of a call can be optimal) |
| I4 | Same-algorithm regression vectors (§1.10, N = 500) | price, delta, gamma, vega within $10^{-9}$ absolute |
| I5 | Convergence vs anchors (§1.10, $P_{\text{ref}}$ = N=20000 estimator) | $|P_{100}-P_{\text{ref}}| \le 1\times10^{-2}$, $|P_{200}-P_{\text{ref}}| \le 5\times10^{-3}$, $|P_{500}-P_{\text{ref}}| \le 2\times10^{-3}$, $|P_{1000}-P_{\text{ref}}| \le 1\times10^{-3}$ (S = 100 scale) and $|e_{1000}| < |e_{100}|$ whenever $|e_{100}| > 10^{-10}$ |
| I6 | Greeks at N = 500 vs anchors | $|\delta-\delta_{\text{ref}}| \le 1\times10^{-4}$, $|\Gamma-\Gamma_{\text{ref}}| \le 2\times10^{-5}$ |
| I7 | FD vega accuracy | no-early-exercise cases: $|\text{vega}-\text{vega}_{\text{BSM}}| \le 5\times10^{-4}\,\text{vega}_{\text{BSM}}$; early-exercise cases: vs N=3000 FD vega relative $\le 2\times10^{-3}$ |
| I8 | Near-monotonicity in $\sigma$ (grid: $S=100$; $K\in\{90,97.5,100,103,110\}$; $T\in\{30/365, 45/365\}$; $(r,q)\in\{(0.05,0),(0.05,0.02),(0.045,0.06)\}$; calls and puts; $\sigma = 0.05,0.06,\dots,1.20$) | $P(\sigma+0.01) - P(\sigma) \ge -10^{-5}S$ (strict monotonicity is **not** guaranteed for a fixed lattice; on exactly this grid the prototype found 6 of 60 curves with a decrease, worst $-1.06\times10^{-4}$ at $S = 100$ for put $K=110$, $T=45/365$, $(0.05, 0)$, $\sigma = 0.16 \to 0.17$ — ~9× inside the tolerance) |
| I9 | Stability rule (§1.3) | `call S=K=100,T=1,r=0.05,q=0,sigma=0.001,steps=500` ⇒ `steps_effective == 10000` + warning, price = BSM within $10^{-12}\cdot100$; `sigma=0.0001` ⇒ error (`N_stab = 1,000,000 > 20000`) |
| I10 | Boundaries (§1.7) | exact equality to the closed forms in §1.10 B-vectors ($10^{-12}$ relative); kink/null semantics exact |
| I11 | Determinism | identical inputs ⇒ bitwise-identical JSON across runs, single vs batch mode |

### 1.10 Reference vectors

**Same-algorithm regression vectors (N = 500, I4)** and **convergence anchors (N = 20000, I5/I6)** — prototype values, $S$-scale 100:

| ID | type, S, K, T, r, q, σ | P_Amer (N=500) | delta | gamma | vega (per 0.01) | crr_american / crr_european / BSM (N=500) | P_ref (N=20000) | δ_ref | Γ_ref |
| :- | :- | :- | :- | :- | :- | :- | :- | :- | :- |
| V1 | put,100,100,1,0.05,0,0.2 | 6.091294261529497 | −0.4110441008869169 | 0.02298537092424646 | 0.3749116472606344 | 6.091044596878332 / 5.573276357605804 / 5.573526022256971 | 6.090395354790001 | −0.41105868086161457 | 0.022988570290168597 |
| V2 | call,100,100,1,0.05,0,0.2 | 10.450583572185565 | 0.6368306511756191 | 0.018762017345846895 | 0.3752098305590863 | 10.450333907538733 / 10.450333907538733 / 10.450583572185565 | 10.450583572185565 | 0.6368306511756191 | 0.018762017345846895 |
| V3 | call,100,100,1,0.03,0.07,0.3 | 10.04177550467673 | 0.5067324926076561 | 0.014128583648063036 | 0.37534033372888587 | 10.041630414845734 / 9.541477794541123 / 9.541622884372117 | 10.040535776033568 | 0.5067320854681976 | 0.014131130940552336 |
| V4 | put,100,100,30/365,0.05,0.03,0.25 | 2.779347539179352 | −0.4780161730099435 | 0.055959249657436545 | 0.1138902858316504 | 2.779345116219055 / 2.7681605230947888 / 2.768162946055085 | 2.7791780318191055 | −0.47800370533377634 | 0.05596059027007875 |
| V5 | call,100,95,30/365,0.05,0.04,0.2 | 5.61137401508138 | 0.8230595247134089 | 0.044684618482357025 | 0.07339904246743112 | 5.611188259802605 / 5.611187388809741 / 5.6113731440885175 | 5.611374040399637 | 0.823059543333134 | 0.04468463064439924 |
| V6 | put,100,110,0.5,0.05,0,0.3 | 13.389433817936427 | −0.6256887277626153 | 0.020747128709840277 | 0.2609449475803771 | 13.389295809866201 / 12.871046100671986 / 12.871184108742213 | 13.388296834744203 | −0.6257089091514407 | 0.020750143784039426 |
| V7 | put,40,40,0.5,0,0,0.3 | 3.3788010649291254 | −0.4577649866883863 | 0.046752077173643394 | 0.11220475408659157 | 3.378793498376939 / 3.378793498376935 / 3.378801064929121 | 3.378801064929121 | −0.45776498668838594 | 0.04675207717364376 |

Cross-checks: V1's anchor (6.09040) matches the widely quoted converged American put value 6.0904 for these inputs; V2 reproduces the M1 golden vector bitwise (price/delta/gamma; I3); V7 ($r = q = 0$ put) satisfies I3 to $1.5\times10^{-14}$. `30/365` MUST be passed as the double `0.0821917808219178`.

**Exact boundary vectors (I10):**

| ID | Case | Inputs (type,S,K,T,r,q,σ) | price | delta | gamma | vega | exercise_time |
| :- | :- | :- | :- | :- | :- | :- | :- |
| B1 | σ=0 interior τ* (call) | call,100,60,5,0.10,0.05,0 | 41.66666666666667 | 0.8333333333333334 | 0.008333333333333335 | null | 3.6464311358790917 (= ln 1.2 / 0.05) |
| B2 | σ=0 interior τ* (put) | put,100,181,5,0.05,0.10,0 | 81.9025 (= 181·0.905 − 100·0.819025, since $e^{-0.05\tau^*} = 0.905$) | −0.819025 | 0.0163805 | null | 1.996406705644218 (= −ln 0.905 / 0.05) |
| B3 | σ=0, optimum at T | call,100,100,1,0.05,0.02,0 | 2.896924880604118 | 0.9801986733067553 | 0.0 | null | 1.0 |
| B4 | σ=0, immediate exercise | put,100,105,1,0.05,0,0 | 5.0 | −1.0 | 0.0 | null | 0.0 |
| B5 | σ=0, zero-payoff kink | call,100,100,1,0,0,0 | 0.0 | null | null | null | null |
| B6 | T=0 kink | put,100,100,0,0.05,0,0.2 | 0.0 | null | null | 0.0 | null |
| B7 | T=0 ITM | put,90,100,0,0.05,0,0.2 | 10.0 | −1.0 | 0.0 | 0.0 | 0.0 |

Tests compare B1–B5 against the §1.7 closed forms evaluated in double precision (relative tolerance $10^{-12}$); B1 uses $e^{-0.05\tau^*} = 1/1.2$, so price $= 100/1.2 - 60/1.44$.

### 1.11 Convergence schedule

`N ∈ {100, 200, 500, 1000}` for: (a) V1–V7 in `ctest` (I5); (b) every study leg at $\sigma_{60}$ (§3.9 `m2a_convergence.csv`). The study reports per-leg $|P_N - P_{1000}|$ in bps of spot and flags `convergence_warning` when $|P_{500} - P_{1000}| > 0.05$ bps of spot (flag only; no exclusion).

---

## 2. C++17 Implied-Volatility Solver (`options-pricing`)

### 2.1 API

```cpp
// cpp/include/qtlab/implied_vol.hpp
namespace qtlab {
enum class ExerciseStyle { European, American };
enum class IvReason { Ok, NonfinitePrice, NonpositivePrice, Expired, SubIntrinsic, BelowLowerBound,
                      AtLowerBound, AboveUpperBound, AtUpperBound, BelowSigmaFloor, AboveSigmaCap,
                      NoConvergence, NumericalFailure };
const char* to_string(IvReason);  // the exact strings in §2.3
struct ImpliedVolResult {
  double iv;                 // NaN (JSON null) unless reason == Ok
  IvReason reason;
  int iterations;            // Brent iterations (0 if rejected before solving)
  double residual;           // model(iv) - market_price; NaN unless Ok
  double sigma_lo, sigma_hi; // final bracket; NaN if not reached
  double lower_bound, upper_bound, intrinsic;  // §2.2; bounds NaN when T == 0
  int steps_effective;       // American only (N used at sigma_lo); 0 for European
  std::vector<std::string> warnings;
};
ImpliedVolResult implied_vol(ExerciseStyle style, OptionType type, double spot, double strike,
                             double expiry, double rate, double dividend, double market_price,
                             int steps = kDefaultSteps);
}
```

The model price function is exactly `bsm_evaluate(...).price` (European) or `american_crr_evaluate(..., steps).price` (American, §1.4 estimator). `S, K, T, r, q` and `steps` are validated as in §1.1 (`std::invalid_argument` ⇒ CLI `ok:false`). The market price is **never** validated by throwing: every finite or non-finite value yields a structured `IvReason`.

### 2.2 Exact no-arbitrage bounds ($T > 0$, continuous $q$)

| Style / type | Lower bound $LB$ (infimum over σ ≥ 0) | Upper bound $UB$ (supremum) |
| :--- | :--- | :--- |
| European call | $\max(0,\ S e^{-qT} - K e^{-rT})$ (= M1 Case B value) | $S e^{-qT}$ |
| European put | $\max(0,\ K e^{-rT} - S e^{-qT})$ | $K e^{-rT}$ |
| American call | $V_A(\sigma{=}0)$ from §1.7 Case B ($\ge \max(S-K,\,Se^{-qT}-Ke^{-rT},\,0)$) | $S\cdot\max(1, e^{-qT})$ |
| American put | $V_A(\sigma{=}0)$ from §1.7 Case B ($\ge \max(K-S,\,Ke^{-rT}-Se^{-qT},\,0)$) | $K\cdot\max(1, e^{-rT})$ |

$LB < UB$ strictly in all four rows (because $K e^{-r\tau} > 0$, $S e^{-q\tau} > 0$). Bound tolerance $\text{tol}_b = 10^{-12}\max(S, K)$ (absorbs decimal-representation noise such as `mid = 1.37` vs `101.37 - 100 = 1.3700000000000045`).

### 2.3 Deterministic rejection precedence and `reason_code` enum (no silent clamping)

Evaluated in this order; the first matching rule wins:

| # | `reason_code` | Condition |
| :- | :- | :- |
| 1 | `NONFINITE_PRICE` | market price is NaN/±Inf (e.g. CLI token `1e999`, JSON `1e999`) |
| 2 | `NONPOSITIVE_PRICE` | $P \le 0$ |
| 3 | `EXPIRED` | $T == 0$ (IV not identifiable) |
| 4 | `SUB_INTRINSIC` | American only: $P <$ intrinsic $- \text{tol}_b$ |
| 5 | `BELOW_LOWER_BOUND` | $P < LB - \text{tol}_b$ |
| 6 | `AT_LOWER_BOUND` | $P \le LB + \text{tol}_b$ |
| 7 | `ABOVE_UPPER_BOUND` | $P > UB + \text{tol}_b$ |
| 8 | `AT_UPPER_BOUND` | $P \ge UB - \text{tol}_b$ |
| 9 | `BELOW_SIGMA_FLOOR` | $\text{model}(\sigma_{lo}) - P \ge 0$ |
| 10 | `ABOVE_SIGMA_CAP` | $\text{model}(\sigma_{cap}) - P \le 0$ after expansion (§2.4) |
| 11 | `NUMERICAL_FAILURE` | any model evaluation throws / is non-finite during bracketing or solving |
| 12 | `NO_CONVERGENCE` | `max_iter` exhausted |
| — | `OK` | converged; `iv` is a finite number in $[\sigma_{lo}, \sigma_{hi}]$ |

Notes: a European IV for an **American** market quote can legitimately be `ABOVE_UPPER_BOUND` (deep-ITM American puts may trade above $K e^{-rT}$); this is the "naive European IV" failure mode and MUST be tabulated, not hidden (§3.7).

### 2.4 Bracket and Brent solver (frozen constants)

- $\sigma_{lo}$: European `1e-4`; American $\max\big(10^{-4},\ 2(1+10^{-9})\,|r-q|\sqrt{T/N_{\text{req}}}\big)$ — the smallest σ at which §1.3 keeps $N_{\text{eff}} = N_{\text{req}}$ (≤ 0.0019 for every study leg).
- $\sigma_{hi}$: start `5.0`; while $\text{model}(\sigma_{hi}) - P \le 0$ and $\sigma_{hi} < \sigma_{cap}$: $\sigma_{hi} \leftarrow \min(2\sigma_{hi}, \sigma_{cap})$ (at most 2 expansions: 5 → 10 → 20). $\sigma_{cap}$ = `20.0` (European); American $\min\big(20,\ 600/\sqrt{T(N_{\text{req}}+1)}\big)$ (overflow guard).
- Root-finder: classic **Brent (1973) zero-in** in the Numerical-Recipes `zbrent` form (inverse quadratic / secant with bisection safeguard), started on $[\sigma_{lo}, \sigma_{hi}]$ with $f(\sigma) = \text{model}(\sigma) - P$, $f(\sigma_{lo}) < 0 < f(\sigma_{hi})$ guaranteed by rules 9–10.
- Termination: `tol1 = 2*DBL_EPSILON*|b| + 0.5*tol_sigma`; stop with `OK` when `|xm| <= tol1` **or** `|f(b)| <= tol_price`, where **`tol_sigma = 1e-10`**, **`tol_price = 1e-10`** (absolute, price units), **`max_iter = 100`**. Return `iv = b`, `residual = f(b)`.
- Determinism: single-threaded; no random starts; identical inputs ⇒ bitwise-identical result.
- Monotonicity caveat (honest): the European model is strictly increasing in σ (unique root). The American lattice estimator is continuous but only near-monotone (I8); Brent returns **a** root of a continuous function in the bracket, deterministic, with residual ≤ `tol_price`-scale, but where the lattice is locally flat (deep in the exercise region) σ is weakly identified — hence the vega-based identifiability domain in §2.6.

### 2.5 Backward-compatible CLI contract (`bsm_pricer_cli`)

**Flags.** Legacy (unchanged): `--type --spot --strike --expiry --rate --dividend --vol`. New optional: `--mode <price|iv>` (default `price`), `--exercise <european|american>` (default `european`), `--steps <N>` (decimal integer token `^[0-9]+$`, $2 \le N \le 20000$, default 500), `--market-price <P>` (same numeric token grammar as M1 `parse_double`), `--batch-stdin` (no value). Existing strictness (unknown/duplicate/missing flag, missing value, malformed token ⇒ `{"ok":false,"error":"..."}` exit 2) applies to every flag.

**Mode matrix (anything else ⇒ `ok:false`, exit 2):**

| Mode | Required | Forbidden | Output |
| :- | :- | :- | :- |
| European price (legacy) | the 7 legacy flags | `--steps`, `--market-price` | **M1 legacy JSON, byte-for-byte** (also when `--mode price` / `--exercise european` are given explicitly) |
| American price | 7 legacy flags + `--exercise american` | `--market-price` | American JSON below |
| IV (European or American) | `--mode iv`, `--type --spot --strike --expiry --rate --dividend --market-price` | `--vol`; `--steps` unless `--exercise american` | IV JSON below |
| Batch | `--batch-stdin` alone | every other flag | NDJSON, below |

**Legacy preservation (hard requirement):** for every invocation valid under M1, stdout bytes and exit code MUST be identical to the M1 binary (golden vector in `docs/m1_spec.md` §2.3; M1 boundary/kink and error cases). M1 error messages for invocations that remain invalid stay identical. Number formatting reuses `json_number`; integer fields (`steps`, `steps_effective`, `iterations`, `line`) serialise as plain decimal integers (no `.0`).

**American price JSON (exact key order; exit 0):**

```json
{"ok":true,"mode":"price","exercise":"american","inputs":{"type":"put","spot":100.0,"strike":100.0,"expiry":1.0,"rate":0.05,"dividend":0.0,"vol":0.2,"steps":500},"price":6.091294261529497,"delta":-0.4110441008869169,"gamma":0.02298537092424646,"vega":0.3749116472606344,"vega_unit":"per_0.01_vol","model":"crr_binomial","smoothing":"average_n_n_plus_1","estimator":"control_variate_bsm","steps_effective":500,"crr_american_price":6.091044596878332,"crr_european_price":5.573276357605804,"bsm_european_price":5.573526022256971,"early_exercise_premium":0.5177682392725265,"intrinsic":0.0,"intrinsic_floor_applied":false,"exercise_time":null,"warnings":[]}
```

(Values illustrate V1; tests compare numerically per I4, not as a literal string.) For Case A/B: `"model":"exact_boundary"`, `"smoothing":null`, `"estimator":null`, `"steps_effective":0`, `crr_*` `null`.

**IV JSON (exit 0 for every well-formed request, including rejections):**

```json
{"ok":true,"mode":"iv","exercise":"american","inputs":{"type":"put","spot":100.0,"strike":100.0,"expiry":1.0,"rate":0.05,"dividend":0.0,"market_price":6.091294261529497,"steps":500},"iv":0.2,"reason_code":"OK","iterations":9,"residual":1e-13,"sigma_lo":0.004472135959,"sigma_hi":5.0,"lower_bound":0.0,"upper_bound":100.0,"intrinsic":0.0,"steps_effective":500,"warnings":[]}
```

(Illustrative: `iterations`, `residual`, the final bracket and the exact `iv` digits are whatever the frozen algorithm produces; `lower_bound` = $V_A(0) = 0$ here because $f_{\text{put}}(\tau) = 100e^{-0.05\tau} - 100 \le 0$; `sigma_lo` $= 2(1+10^{-9})\cdot0.05\sqrt{1/500}$.)

European IV omits `"steps"` from `inputs` and reports `"steps_effective":null`; American price/IV `inputs.steps` echoes the requested $N$ (500 when `--steps` is omitted). Rejected requests: `"iv":null`, `"reason_code":"<code>"`, `"iterations":0` (or `max_iter` for `NO_CONVERGENCE`), `"residual":null`, `sigma_lo/sigma_hi` `null` when not reached, bounds `null` when $T == 0$.

**Error-class distinction:** malformed/invalid **arguments** (bad flags, tokens, $S \le 0$, $K \le 0$, $T < 0$, non-finite $S,K,T,r,q,\sigma$, steps out of range, lattice unstable) ⇒ `{"ok":false,"error":"..."}` exit 2 (legacy shape). Valid requests whose **quote** is not invertible ⇒ `ok:true`, `iv:null`, specific `reason_code`, exit 0.

**`--batch-stdin` NDJSON:** read stdin line by line (strip trailing `\r`; lines ≤ 65,536 bytes). **Every** input line (including blank ones) produces exactly one output line, in order, flushed after each line. Each request is a flat JSON object with keys from `{id, mode, exercise, type, spot, strike, expiry, rate, dividend, vol, market_price, steps}`; `id` optional JSON string (≤ 256 chars, echoed; `null` if absent); `mode` default `"price"`, `exercise` default `"european"`; numeric fields MUST be JSON numbers (strings/`null`/booleans rejected); `steps` a JSON integer (no fraction/exponent); `vol` required iff price mode; `market_price` required iff iv mode; same forbidden combinations as the mode matrix; unknown or duplicate keys rejected. Response = `{"id":<string|null>,"line":<1-based int>,` followed by the single-mode object **from `"ok"` onward** (European price lines therefore carry the legacy fields with identical number formatting). Per-line failures: `{"id":...,"line":k,"ok":false,"error_code":"INVALID_REQUEST"|"INVALID_ARGUMENT"|"NUMERICAL_FAILURE","error":"..."}` — `INVALID_REQUEST` = JSON/keys/types/combination, `INVALID_ARGUMENT` = domain (as `ok:false` above), `NUMERICAL_FAILURE` = lattice unstable/overflow. Processing never aborts on a bad line; exit 0 after EOF; exit 2 (legacy error JSON, no stdin read) if `--batch-stdin` is combined with any other flag.

### 2.6 Round-trip accuracy requirements (MUST be automated)

Grid: `S = 100`; `type ∈ {call, put}`; `K ∈ {80, 95, 100, 105, 120}`; `T ∈ {7/365, 30/365, 45/365, 1.0}`; `(r, q) ∈ {(0.05,0), (0.05,0.04), (0,0), (0.02,0.08)}`; `σ ∈ {0.10, 0.25, 0.60, 1.20}` (640 points per style). For each point: $P = \text{model}(\sigma)$, $\hat\sigma = \text{iv}(P)$.

- **Identifiable domain** (where accuracy is asserted): European `vega_BSM(σ) ≥ 1e-5·S`; American: the American FD `vega(σ)` of §1.5 `≥ 1e-5·S` (the BSM vega is **not** a valid proxy: deep-ITM American puts in the exercise region have BSM vega 0.18 but American vega ≈ 0, and the prototype's σ error there reached 0.083).
- **European:** every identifiable point returns `OK` with $|\hat\sigma - \sigma| \le 10^{-8}$ and $|\text{model}(\hat\sigma) - P| \le 10^{-10}S$ (prototype worst: 4.8e-11 and 8.6e-10 at S = 100). Non-identifiable points MUST return either `OK` with $|\text{model}(\hat\sigma) - P| \le 10^{-10}S$ or `BELOW_SIGMA_FLOOR` (prototype: 12/640 deep-ITM points have zero representable time value).
- **American (N = 500):** every identifiable point returns `OK` with $|\hat\sigma - \sigma| \le 10^{-7}$ and $|\text{model}(\hat\sigma) - P| \le 10^{-10}S$ (prototype worst: 2.2e-10 and 7.9e-10 at S = 100; max 26 Brent iterations). Non-identifiable points MUST return `OK` with $|\text{model}(\hat\sigma) - P| \le 10^{-10}S$ (σ itself not asserted) or `BELOW_SIGMA_FLOOR` (prototype: 8/640).
- Rejection unit tests (both styles): one vector per `reason_code` 1–10 (e.g. `P = intrinsic − 0.01` ⇒ `SUB_INTRINSIC` (American) / `BELOW_LOWER_BOUND` when also below $LB$; `P = UB + 0.01`; `P = LB` exactly ⇒ `AT_LOWER_BOUND`; `T = 0` ⇒ `EXPIRED`; `P = 0` and `P = -1` ⇒ `NONPOSITIVE_PRICE`; `1e999` ⇒ `NONFINITE_PRICE`; a European ATM call `S=K=100, T=7/365, r=q=0` quoted at its BSM value for σ = 25 (≈ 91.6, distinguishable from both `model(20)` ≈ 83.4 and `UB = 100`) ⇒ `ABOVE_SIGMA_CAP`).
- Invariant: for the same leg, $\hat\sigma_{\text{Euro}} \ge \hat\sigma_{\text{Amer}} - 10^{-6}$ whenever both are `OK` (because $P_{\text{Amer}}(\sigma) \ge \text{BSM}(\sigma)$ bitwise); violations are reported, never silently fixed.

---

## 3. Empirical `$0`-Budget M2A Decomposition (`trading-research`)

### 3.1 Data, universe and budget

- **Cache only:** `--use-cache --data-dir data/raw`; the study MUST NOT call Alpaca or any network endpoint, MUST NOT need credentials, and MUST fail loudly if a required cached file is missing. No synthetic substitution in the real-data run (offline fixtures only for tests, labelled `source = "offline_fixture"`).
- **Universe (all 16 tickers stay visible):** `SPY` (M1B, reference only); `original_9` (NVDA MSFT AAPL / PG KO PEP / JNJ MRK ABBV; M1C); `additional_6` (AMD TSLA COIN PLTR MSTR MARA; M1D; `MSTR` visible with status `no_data` if it has no valid legs); `combined_15` = `original_9 + additional_6`. Window: the 96 weekly dates `2024-03..2025-12` of `docs/m1d_spec.md` §2.
- **Leg universe:** every row of the M1D contract-results table regenerated in-process by the M1D pipeline (one row = one quote-filter-passing leg; frozen M1B/M1C/M1D selection, filters, split/stock-dividend safety). The Lead brief cites `1,047` paired stock/ETF-weeks and `2,269+` legs; the study MUST report actual counts and they MUST equal the regenerated (and regression-verified, §3.8) M1D table, not a hard-coded number.

### 3.2 Pricing inputs (reused verbatim from M1D; nothing re-estimated)

Per leg: `option_type`, `spot` (raw close), `strike`, `T_years`, `rate_r`, `div_yield_q` (continuous TTM yield), `vol_20d`, `vol_60d`, `vol_120d`, `bid`, `ask`, `mid`, `ex_dividend_in_window_flag`, `paired_date`. All C++ calls go through one `--batch-stdin` process per batch (new `BatchPricerBridge` added to `python/qtlab_research/pricer_bridge.py`; the existing `PricerBridge` API/behaviour MUST remain unchanged). Calls per leg: European price at σ20 and σ60 (regression only, §3.8); American price at σ60 with `steps ∈ {100, 200, 500, 1000}` (500 primary); European IV and American IV (steps 500) of `mid`; American price at $\hat\sigma_{\text{Amer}}$ (steps 500) when IV is `OK`.

### 3.3 Leg-level quantities (frozen formulas; bps = $10^4 \times \$/S$; vol pts = $100\times\Delta\sigma$)

- (a) **Early-exercise premium at σ60:** $P_E = \text{BSM}(\sigma_{60})$ (MUST equal M1D `model_60d` bitwise); $P_A = P_{\text{Amer}}(\sigma_{60}, N{=}500)$; $\text{EEP} = P_A - P_E$ (\$ and bps; ≥ 0 exactly; equals $\text{EEP}_{\text{lat}}$ unless `eep_floor_binding`). Absolute errors $AE_E = |P_E - \text{Mid}|$, $AE_A = |P_A - \text{Mid}|$; **$\Delta AE = AE_A - AE_E$** (bps; negative ⇒ American closer to mid); signed errors $P_\cdot - \text{Mid}$ (bps). Gap share (descriptive ratio of means): $\overline{\text{EEP}} / \overline{(\text{Mid} - P_E)}$, flagged `unstable_ratio` when the denominator's 95% CI contains 0.
- (b) **Implied minus trailing-60d realised volatility:** $\hat\sigma_A$ = American IV(Mid), $\hat\sigma_E$ = European IV(Mid). `vrp_amer_volpts` $= 100(\hat\sigma_A - \sigma_{60})$, `vrp_amer_rel_pct` $= 100(\hat\sigma_A/\sigma_{60} - 1)$, same for Euro; naive-European bias `euro_iv_bias_volpts` $= 100(\hat\sigma_E - \hat\sigma_A)$. Market-implied EEP `eep_at_iv_amer` $= P_{\text{Amer}}(\hat\sigma_A) - \text{BSM}(\hat\sigma_A)$ (descriptive). Terminology: this is an *implied-minus-trailing-realised spread*, **not** the forward-looking variance risk premium; it is labelled "IV − RV60 spread (VRP proxy)" everywhere.
- Samples: ΔAE/EEP use all valid legs; Amer-VRP uses legs with American IV `OK` (`iv_amer_sample`); Euro-VRP its own sample; bias and the common-sample sensitivity use legs with both `OK` (`iv_common_sample`).

### 3.4 Groupings (all pre-registered)

- **Cohorts:** `original_9`, `additional_6`, `combined_15`, and `SPY` (separate reference; never pooled into cohorts).
- **Volatility buckets** (causal $\hat\sigma_{120}(i, d^-)$, M1D §3.3): `below_20pct`, `20_to_40pct`, `40_to_60pct`, `at_least_60pct`, plus `all`.
- **Option type:** `call`, `put`, `both`.
- **Dividend class (fixed by ticker, assigned now):** `dividend_staples_healthcare` = PG KO PEP JNJ MRK ABBV; `modest_dividend_tech` = NVDA MSFT AAPL; `zero_dividend_extension` = AMD TSLA COIN PLTR MSTR MARA; `etf_reference` = SPY. Runtime check: any leg in `zero_dividend_extension` with $q > 0$, or in the other classes with $q = 0$, sets `dividend_class_mismatch = true` and is counted in `summary_metrics.json` (never reassigned).
- **Ex-dividend split (calls):** `ex_dividend_in_window_flag` (computed by the existing `ex_dividend_in_window(dividends, d, expiry)`: an ex-date inside the option's life) true vs false, for `combined_15` and `SPY`.

### 3.5 Aggregation, weights and sparsity flags

For leg set $\mathcal{L}$ in a cell: ticker-week value $x_{i,w}$ = mean over the cell's legs of ticker $i$ in week $w$ (so `both` gives each ticker-week weight 1); stock mean $\bar x_i$ = mean over its ticker-weeks; **equal-stock estimate** = mean of $\bar x_i$ over contributing stocks (≥ 1 ticker-week); **pooled** = mean over all ticker-weeks; also median, $n$ legs, ticker-weeks, distinct calendar weeks, contributing stocks, max single-ticker week share. Flags exactly as M1D §3.4: `no_observations`, `sparse_stocks(<3)`, `sparse_ticker_weeks(<15)`, `sparse_calendar_weeks(<10)`, `concentrated_single_ticker(>50pct)`, `min_ticker_weeks_below_5`.

Cells: every §3.3 metric × {4 cohorts} × {4 buckets + all} × {call, put, both}; plus `combined_15`/`SPY` × dividend class × option type (bucket `all`); plus the ex-dividend call split.

### 3.6 Inference (pre-registered)

- **Bootstrap:** joint calendar-week circular moving-block bootstrap over the 96-week master grid, reusing the M1C/M1D generator (`m1c_stocks_study.week_block_counts` via `_CountsCache(96, 10000, BOOT_SEED = 20260301)`, the same generator and seed M1D uses); whole weeks resampled jointly across all tickers and both legs; replicate stock means are count-weighted; a stock absent from a replicate is dropped from that replicate's equal-stock mean; a replicate with no contributing stock is invalid ($B_{\text{valid}}$ reported). Primary $L = 6$; sensitivity $L \in \{2, 4, 6, 8, 12\}$ for H1–H3 and for put/call EEP in `combined_15`.
- **Reported per cell:** estimate, 95% percentile CI, bootstrap SE, two-sided centred p $=\frac{1+\#\{|\hat\mu^*-\hat\mu| \ge |\hat\mu| - 10^{-15}\}}{B_{\text{valid}}+1}$, and directional p where a direction is pre-registered.
- **Primary confirmatory family (Holm–Bonferroni, α = 0.05, m = 3):**
  - **H1** (`combined_15`, all buckets, `both`, equal-stock): mean $\Delta AE < 0$ bps — moving European → American at σ60 reduces $|$model − mid$|$. $p_{\text{dir}} = \frac{1+\#\{(\hat\mu^*-\hat\mu) \le \hat\mu + 10^{-15}\}}{B_{\text{valid}}+1}$.
  - **H2** (`combined_15`, all buckets, `both`, `iv_amer_sample`, equal-stock): mean `vrp_amer_volpts` $> 0$. $p_{\text{dir}} = \frac{1+\#\{(\hat\mu^*-\hat\mu) \ge \hat\mu - 10^{-15}\}}{B_{\text{valid}}+1}$.
  - **H3** (`combined_15`, `both`, `iv_amer_sample`): within-stock step $\Delta_i = \overline{\text{vrp\_amer\_rel\_pct}}_{i,\,\ge60\%} - \overline{\text{vrp\_amer\_rel\_pct}}_{i,\,40\text{–}60\%}$ over stocks with ≥ 1 week in both buckets, equal-stock mean, **two-sided** p (no direction pre-registered); ≥ 2 qualifying stocks required, else reported `not_estimable`.
- Everything else (EEP magnitudes — sign-definite by construction, so not tested; bucket/cohort/dividend breakdowns; Euro-IV bias — sign-definite by I2) is **descriptive** with unadjusted 95% CIs.

### 3.7 IV pass / exclusion table

`m2a_iv_exclusions.csv`: one row per (ticker incl. MSTR, cohort, option_type, method ∈ {euro, amer}, reason_code) with `n_legs`, `share_of_ticker_type_legs`, plus per-cohort and grand `TOTAL` rows; every §2.3 code appears for each method even when 0. No excluded leg is dropped from ΔAE/EEP statistics.

### 3.8 Mandatory runtime regression checks (fail loudly; abort before any M2A estimate is written)

| Check | Requirement |
| :- | :- |
| M1A | Regenerate the SPY 20d/60d vol study from the cached `data/raw/SPY_1Day_sip_adj-all_2021-09-01_2026-02-28.json`; all numeric columns equal `outputs/m1/spy_vol_forecasts.csv` with `max_abs_diff = 0.0`; `N_eligible` and MAEs equal `outputs/m1/summary_metrics.json`. |
| M1B | SPY legs reproduce `outputs/m1b/spy_m1b_contract_results.csv`: 185/185 rows, `max_abs_diff = 0.0` on `REGRESSION_COLUMNS`. |
| M1C | `original_9 + SPY` reproduce `outputs/m1c/m1c_contract_results.csv`: 1,559/1,559 rows, `max_abs_diff = 0.0`. |
| M1D | `combined_15 + SPY` regenerated table equals `outputs/m1d/m1d_contract_results.csv` exactly: same row count and keys (`ticker, week_wednesday, option_type`), numeric `max_abs_diff = 0.0`, strings identical. |
| CLI legacy | M1 golden vector JSON byte-identical (in `ctest`); batch European price at σ20 and σ60 equals M1D `model_20d` / `model_60d` **bitwise** for every leg. |
| C++ | `ctest` (all §1.9 and §2.6 tests) passes on the exact binary used; its path and SHA-256 recorded. |

Results go to `outputs/m2a/m2a_regression_report.json` (each check: status, rows compared, max_abs_diff, baseline file SHA-256).

### 3.9 Output artifacts (`outputs/m2a/`, gitignored)

| File | Content (one row per …) / key columns |
| :- | :- |
| `m2a_leg_results.csv` | leg: `ticker, cohort, sector, dividend_class, week_wednesday, date, week_index, option_type, expiry, dte_days, paired_date, ex_dividend_in_window_flag, spot, strike, T_years, rate_r, div_yield_q, vol_20d, vol_60d, vol_120d, vol_bucket, bid, ask, mid, rel_spread, euro_bsm_60, amer_60, amer_crr_raw_60, euro_crr_60, amer_steps_effective, eep_60_usd, eep_60_bps, eep_floor_binding, abs_err_euro_bps, abs_err_amer_bps, delta_abs_err_bps, signed_err_euro_bps, signed_err_amer_bps, amer_60_N100, amer_60_N200, amer_60_N500, amer_60_N1000, conv_absdiff_500_1000_bps, convergence_warning, iv_euro, iv_euro_reason, iv_euro_iterations, iv_amer, iv_amer_reason, iv_amer_iterations, iv_amer_sigma_lo, vrp_amer_volpts, vrp_amer_rel_pct, vrp_euro_volpts, vrp_euro_rel_pct, euro_iv_bias_volpts, iv_amer_sample, iv_common_sample, eep_at_iv_amer_usd, eep_at_iv_amer_bps, dividend_class_mismatch` |
| `m2a_cell_summary.csv` | cell × estimator: `metric, sample, cohort, vol_bucket, dividend_class, ex_div_split, option_type, estimator (equal_stock/pooled), estimate, ci_low, ci_high, boot_se, p_two_sided, p_dir, dir_hypothesis, block_L, B_valid, n_stocks, n_ticker_weeks, n_legs, n_calendar_weeks, max_single_ticker_week_share, median, flags, exploratory` |
| `m2a_primary_tests.csv` | H1–H3: estimate, CI, SE, p, Holm-adjusted decision, `n_stocks`, flags |
| `m2a_block_sensitivity.csv` | estimand × L ∈ {2,4,6,8,12} |
| `m2a_iv_exclusions.csv` | §3.7 |
| `m2a_ticker_summary.csv` | ticker × option_type (all 16 tickers; MSTR `no_data` if empty): leg counts, IV pass rates, mean/median EEP, ΔAE, VRP |
| `m2a_convergence.csv` | reference vectors V1–V7 at N ∈ {100,200,500,1000} and study-leg aggregates (median/p95/max $|P_N - P_{1000}|$ bps, `convergence_warning` count) |
| `m2a_regression_report.json` | §3.8 |
| `summary_metrics.json` | provenance (git SHA, binary path + SHA-256, cache file list + SHA-256, `source`), frozen parameters (N, smoothing, estimator, tolerances, σ brackets, seed, L), counts by cohort/type/bucket, H1–H3 + Holm, flags, limitations |
| `m2a_eep_by_dividend_class.png`, `m2a_vrp_by_bucket.png`, `m2a_abs_err_euro_vs_amer.png` | bar/point charts with 95% CIs |

The written report `docs/m2a_study_report.md` is produced in Stage 2 by the research workstream.

### 3.10 Limitations that MUST be disclosed in outputs and report

1. **Continuous-q vs discrete dividends:** $q$ is the trailing-12-month continuous yield; real early exercise of calls clusters just before discrete ex-dates, so the model **under**-states call EEP for legs with an ex-date inside the option life and **over**-states it otherwise; mitigated only descriptively by the ex-dividend split (§3.4).
2. IV − RV60 is backward-looking (not the forward variance risk premium).
3. EOD quotes with unknown freshness; mids may be stale relative to the close used as spot.
4. No borrow/hard-to-borrow cost (relevant for TSLA, COIN, MARA, MSTR); flat 1M Treasury rate; single ATM strike per leg (no smile).
5. American lattice IV is weakly identified deep in the exercise region (§2.4, §2.6); lattice error ~0.02 bps per leg at N = 500.
6. Small cross-sections in high-vol buckets (sparsity flags); `additional_6` exposed to shared 2024–2025 events.

### 3.11 Exploratory guardrail

Any threshold, subgroup, alternative σ (e.g. σ20-based VRP), alternative N or estimator chosen after viewing M2A outputs MUST carry `exploratory = true` / **Exploratory (Post-Hoc)** and never be presented as confirmatory.

---

## 4. Acceptance Criteria (Stage 2 completion evidence)

1. **C++:** clean C++17 build (MSVC `/W4`, GCC/Clang `-Wall -Wextra`), new library sources + tests registered in CMake; `ctest` green covering I1–I11, §2.3 per-code vectors, §2.6 round-trip grid, legacy byte-identity, mode-matrix rejections and batch-mode framing (blank line, malformed JSON, unknown key, mixed valid/invalid lines, CRLF).
2. **Python:** `BatchPricerBridge` with strict JSON parsing and 1:1 `line`/`id` validation; existing `PricerBridge` tests unchanged and passing; new unit tests with an offline stub plus one real-binary integration test.
3. **Study:** `python -m qtlab_research.m2a_vrp_study --use-cache --data-dir .\data\raw --output-dir .\outputs\m2a` runs offline, passes all §3.8 checks, writes every §3.9 artifact, and reproduces bitwise on rerun (same seed).
4. **Review:** independent `impl-test-reviewer` and `domain-evidence-reviewer` initial reviews submitted before cross-reading.

## 5. Advisory file ownership for Stage 2 (Lead decides)

- Builder (`options-pricing`): `cpp/include/qtlab/american.hpp`, `cpp/src/american.cpp`, `cpp/include/qtlab/implied_vol.hpp`, `cpp/src/implied_vol.cpp`, `cpp/src/bsm_cli.cpp`, `cpp/tests/test_american.cpp`, `cpp/tests/test_iv.cpp`, `cpp/tests/test_cli_m2a.cpp`, `CMakeLists.txt`. `cpp/src/bsm.cpp` / `bsm.hpp` read-only.
- Builder/Researcher (`trading-research`): `python/qtlab_research/m2a_vrp_study.py`, `python/qtlab_research/pricer_bridge.py` (append-only), `tests/test_m2a_*.py`, `docs/m2a_study_report.md`, README/ROADMAP rows.

## 6. Verified facts, hypotheses and alternatives

- **Verified (this spec):** current CLI accepts only the 7 M1 flags and formats numbers via shortest-round-trip `json_number`; `PricerBridge` spawns one process per price (too slow for ~2.3k legs × multi-call ⇒ batch mode); M1C exposes `week_block_counts`; M1A/M1B/M1C/M1D output file names as listed in §3.8 (from source code, not from reading outputs). Reference numbers in §1.10/§2.6 come from the synthetic-input prototype.
- **Hypotheses (to be tested, not assumed):** H1 (American EEP narrows the σ60 gap), H2 (positive IV − RV60 spread), H3 (relative spread changes between the 40–60% and ≥ 60% buckets).
- **Alternatives considered:** BBSR / Leisen–Reimer (rejected §1.4); Newton–Brent hybrid (rejected: needs reliable American vega; pure Brent is derivative-free and deterministic); `ok:false` for no-arbitrage rejections (rejected: conflates bad requests with valid-but-non-invertible quotes); ticker-level vs leg-level dividend classes (ticker-level chosen: fixed before data, matches the brief's sector framing; leg-level `q` mismatch audited).
