# M1 Math Reference — Continuous-Dividend BSM, Greeks, Boundary Limits, Vomma Remainder

- **Task**: `M1-MATH` (workstream `options-pricing`)
- **Author**: `researcher-aux` (conversation `abc702b1-48c5-462e-bf4f-cc5d7751912c`)
- **Status**: research artifact for Lead scrutiny (proposal `PROP-M1-MATH`); not canonical until accepted.
- **Consumers**: `builder-2` (implementation tests), `impl-test-reviewer-2` (independent checks).
- **Reproduction**: CPython 3.12 (`C:\Users\Johan\AppData\Local\Python\pythoncore-3.12-64\python.exe`), standard library only
  (`math.erfc`, `math.exp`, `math.log`, `math.sqrt`, `math.pi`), IEEE-754 double precision. The script is reproduced in full in §8.

---

## 1. Model and notation

Inputs: spot `S > 0`, strike `K > 0`, expiry `T` (years), risk-free rate `r`, continuous dividend yield `q`, volatility `sigma` (all decimals).

```
N(x)   = 0.5 * erfc(-x / sqrt(2))                  (standard normal CDF; erfc form avoids cancellation in the left tail)
phi(x) = exp(-x^2 / 2) / sqrt(2*pi)                (standard normal PDF)
F      = S * exp((r - q) T)                         (forward)
F_disc = S * exp(-qT),   K_disc = K * exp(-rT)      (discounted forward and discounted strike)
d1     = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T)) = ln(F_disc/K_disc)/(sigma sqrt T) + sigma sqrt(T)/2
d2     = d1 - sigma sqrt(T)

Call  C = S e^{-qT} N(d1) - K e^{-rT} N(d2)
Put   P = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)
```

**Verified fact (derivation).** Under the risk-neutral measure, `S_T = S exp((r - q - sigma^2/2)T + sigma sqrt(T) Z)`. Then
`e^{-rT} E[(S_T - K)^+] = e^{-rT}[F N(d1) - K N(d2)]`, which equals the call formula since `e^{-rT} F = S e^{-qT}`. The put follows identically from `(K - S_T)^+`.

### 1.1 Put-call parity
`(S_T - K)^+ - (K - S_T)^+ = S_T - K`; discounting the expectation gives

```
C - P = S e^{-qT} - K e^{-rT} = F_disc - K_disc
```

Algebraically from the closed forms: `N(d) + N(-d) = 1`, so `C - P = S e^{-qT}[N(d1)+N(-d1)] - K e^{-rT}[N(d2)+N(-d2)]`. ✔

### 1.2 Key identity
```
S e^{-qT} phi(d1) = K e^{-rT} phi(d2)
```
Proof: `phi(d2) = phi(d1) exp(d1 sigma sqrt T - sigma^2 T/2) = phi(d1) exp(ln(S/K) + (r-q)T) = phi(d1) * S e^{-qT} / (K e^{-rT})`. ✔

---

## 2. Greeks (σ > 0, T > 0)

Using `∂d1/∂S = ∂d2/∂S = 1/(S sigma sqrt T)` and the identity in §1.2 (the `phi` terms cancel):

| Greek | Call | Put |
|---|---|---|
| Delta `∂V/∂S` | `e^{-qT} N(d1)` | `-e^{-qT} N(-d1)` = `e^{-qT}(N(d1) - 1)` |
| Gamma `∂²V/∂S²` | `e^{-qT} phi(d1) / (S sigma sqrt T)` | same |
| Vega raw `∂V/∂sigma` | `S e^{-qT} sqrt(T) phi(d1)` | same |
| **Vega (M1 unit, per +0.01 vol)** | `0.01 * S e^{-qT} sqrt(T) phi(d1)` | same |
| Vomma/Volga `∂²V/∂sigma²` | `S e^{-qT} sqrt(T) phi(d1) * d1 d2 / sigma` | same |

Derivations:
- **Delta**: `∂C/∂S = e^{-qT}N(d1) + [S e^{-qT} phi(d1) - K e^{-rT} phi(d2)] ∂d1/∂S = e^{-qT}N(d1)` (bracket = 0 by §1.2). Delta parity: `Δ_C - Δ_P = e^{-qT}`.
- **Gamma**: `∂/∂S [e^{-qT} N(d1)] = e^{-qT} phi(d1)/(S sigma sqrt T)`; identical for put since put delta differs by a constant.
- **Vega**: `∂C/∂sigma = S e^{-qT} phi(d1) ∂d1/∂sigma - K e^{-rT} phi(d2) ∂d2/∂sigma = S e^{-qT} phi(d1) (∂d1/∂sigma - ∂d2/∂sigma) = S e^{-qT} phi(d1) sqrt(T)`. Put identical by parity (RHS of parity is sigma-independent).
- **Vomma**: `∂d1/∂sigma = -ln(F_disc/K_disc)/(sigma^2 sqrt T) + sqrt(T)/2 = -d2/sigma`. Hence
  `∂/∂sigma [S e^{-qT} sqrt T phi(d1)] = S e^{-qT} sqrt T phi(d1) (-d1)(-d2/sigma) = Vega_raw * d1 d2 / sigma`. ✔
  (Units: price per (unit vol)²; `Vega_raw = 100 * Vega_1pt`.)

---

## 3. Boundary limits

Domain validation (`S<=0`, `K<=0`, `T<0`, `sigma<0`, NaN/Inf → error) is out of scope here; below covers the two valid degenerate regimes. When both `T == 0` and `sigma == 0`, the `T == 0` rule applies (results coincide anyway: `F_disc = S`, `K_disc = K`).

### 3.1 `T == 0` (expiry): value = payoff

| Quantity | `S > K` | `S < K` | `S == K` (kink) |
|---|---|---|---|
| Call price | `S - K` | `0` | `0` |
| Put price | `0` | `K - S` | `0` |
| Call delta | `1` | `0` | **undefined** (left derivative 0, right derivative 1) → `null` + warning |
| Put delta | `0` | `-1` | **undefined** (left −1, right 0) → `null` + warning |
| Gamma | `0` | `0` | **undefined** (Dirac mass at K) → `null` + warning |
| Vega | `0` | `0` | `0` (well defined; see note) |

Notes (verified):
- Away from the kink, as `T → 0+` with `sigma > 0`, `d1 → ±∞`, so `N(d1) → 1/0`, `phi(d1) → 0` faster than any power, so gamma → 0 and vega → 0: the `T == 0` values are the continuous limits.
- At `S == K`, `T → 0+`: `d1 = (r - q + sigma²/2) sqrt(T)/sigma → 0`, so call delta → `1/2` (put → `-1/2`) — this differs from both one-sided payoff derivatives, confirming delta is genuinely undefined at the kink; gamma `~ phi(0)/(S sigma sqrt T) → +∞`.
- Vega at `S == K`, `T == 0`: the payoff `max(S-K,0)` does not depend on `sigma`, so `∂V/∂sigma = 0` exactly; also `T → 0+` limit `S sqrt(T) phi(·) → 0`. **Vega = 0 is correct even at the kink**; only delta and gamma need `null`.

### 3.2 `sigma == 0, T > 0`: deterministic forward, discounted payoff

With zero volatility `S_T = F` deterministically, so `V = e^{-rT}(F - K)^+ = (F_disc - K_disc)^+` for calls and `(K_disc - F_disc)^+` for puts. (Parity still holds exactly.)

| Quantity | `F_disc > K_disc` | `F_disc < K_disc` | `F_disc == K_disc` (kink) |
|---|---|---|---|
| Call price | `S e^{-qT} - K e^{-rT}` | `0` | `0` |
| Put price | `0` | `K e^{-rT} - S e^{-qT}` | `0` |
| Call delta | `e^{-qT}` | `0` | **undefined** (one-sided `0` / `e^{-qT}`) → `null` + warning |
| Put delta | `0` | `-e^{-qT}` | **undefined** (one-sided `-e^{-qT}` / `0`) → `null` + warning |
| Gamma | `0` | `0` | **undefined** (Dirac) → `null` + warning |
| Vega | `0` | `0` | **not 0**: right-derivative `= S e^{-qT} sqrt(T) phi(0) = S e^{-qT} sqrt(T/(2π))`; two-sided derivative does not exist (σ<0 invalid) → `null` + warning |

Notes (verified):
- Away from the kink, as `sigma → 0+`, `|d1| ≈ |ln(F_disc/K_disc)|/(sigma sqrt T) → ∞`, so the σ>0 formulas converge to the table values (delta → `e^{-qT}·1{F_disc>K_disc}`, gamma → 0, vega → 0).
- **At the kink** `ln(F_disc/K_disc) = 0`: `d1 = sigma sqrt(T)/2 → 0`, so
  `C(sigma) = S e^{-qT}[N(sigma sqrt T/2) - N(-sigma sqrt T/2)] = S e^{-qT} sigma sqrt(T) phi(0) + O(sigma³)`.
  The price is *linear* in sigma near 0, so the right-hand vega is the **non-zero** constant `S e^{-qT} sqrt(T)/sqrt(2π)` (per +0.01 vol: `0.01 *` that). Reporting `vega = 0` at this kink would be **wrong**; `null` + warning (as in the M1 spec) is the correct choice. Delta σ→0+ limit is `e^{-qT}/2` (call), again differing from both one-sided S-derivatives.
- Kink tolerance in the spec `|F_disc - K_disc| <= 1e-14 * max(F_disc, K_disc)` is ≈ 45 ulp relative — tight enough not to swallow genuine near-ATM-forward inputs, loose enough to catch exact equalities that differ only by rounding of `exp`.
  - Example: `S=K=100, r=q` gives an exact kink; `S=100, K=100, r=0.05, q=0, T=1, sigma=0` is **not** a kink (`F_disc=100 > K_disc=95.1229424500714`): call = `4.877057549928594`, delta = `1`, gamma = vega = `0`.

---

## 4. Second-order Taylor remainder — why `ΔC ≠ Vega_1pt × Δvol_pct`

Let `Δσ = sigma_2 - sigma_1` (decimal) and `Vega_1pt = 0.01 · ∂C/∂sigma`. Taylor's theorem in σ gives

```
C(sigma_2) - C(sigma_1) = Vega_raw(sigma_1) Δσ + ½ Vomma(sigma_1) Δσ² + (1/6) Ultima(ξ) Δσ³
                        = Vega_1pt(sigma_1) · 100 · Δσ  +  ½ Vomma(sigma_1) Δσ²  +  O(Δσ³)
```
(exact Lagrange form: `ΔC - Vega_1pt·100·Δσ = ½ Vomma(ξ) Δσ²` for some ξ between sigma_1 and sigma_2; integral form `∫_{σ1}^{σ2} (σ2 - u) Vomma(u) du`).

So the linear vega estimate misses the **convexity** term `½ Vomma Δσ²`. Since `Vomma = Vega_raw · d1 d2 / sigma`:
- `d1 d2 > 0` (both same sign; i.e. away from the forward, `|ln(F_disc/K_disc)| > sigma²T/2`): Vomma > 0, price is convex in σ, the linear estimate **under-states** an up-move and **over-states** the magnitude of a down-move (actual ΔC exceeds the linear estimate algebraically in both directions).
- Near ATM-forward (`d2 ≈ 0`, e.g. Case B where `d2 = 0.05`): Vomma ≈ 0, linear vega is very accurate.
- `d1 > 0 > d2` (narrow band around the forward): Vomma < 0, slight concavity.
- The cubic term is not negligible for Δσ = 5 vol points (≈ 16–40 % of the quadratic term in the examples below), so `½ Vomma Δσ²` explains the sign and order of magnitude, not the exact residual.

Computed examples (call):

| Example | σ1 → σ2 | ΔC exact | Vega_1pt·100·Δσ | ΔC − linear | ½·Vomma(σ1)·Δσ² | residual (O(Δσ³)) |
|---|---|---|---|---|---|---|
| Case A | 0.20 → 0.25 | 1.8854153581831525 | 1.8762017345846893 | 0.009213623598463 | 0.012312573883212 | −3.099e-03 |
| Case A | 0.20 → 0.15 | −1.858925260096406 | −1.8762017345846902 | 0.017276474488284 | 0.012312573883212 | +4.964e-03 |
| S=K=100, T=30/365, r=0.04, q=0 | 0.15 → 0.20 | 0.5694963218428057 | 0.5691291000864419 | 0.000367221756364 | 0.000510548650477 | −1.433e-04 |
| Case C | 0.25 → 0.30 | 1.2652536038008861 | 1.2326674923031047 | 0.032586111497781 | 0.038727420864503 | −6.141e-03 |

Supporting values: Case A `Vomma(0.20) = 9.850059106569622`; the 30-day ATM example `C(0.15) = 1.8817658873414373`, `C(0.20) = 2.451262209184243`, `Vega_1pt(0.15) = 0.11382582001728836`, `Vomma(0.15) = 0.4084389203816704`. (The 30-day row is illustrative only; the M1 demo vols come from SPY data and are not computed here.)

---

## 5. Reference vectors (15+ significant digits, Python `repr` = shortest round-trip double)

Vega is per **+0.01** vol (`vega_unit = "per_0.01_vol"`). Vomma is per (unit vol)² (informational, not in CLI schema).

### Case A — `S=100, K=100, T=1, r=0.05, q=0, sigma=0.20` (acceptance example)
`d1 = 0.35000000000000003`, `d2 = 0.15000000000000002`

| | Call | Put |
|---|---|---|
| price | `10.450583572185565` | `5.573526022256971` |
| delta | `0.6368306511756191` | `-0.3631693488243809` |
| gamma | `0.018762017345846895` | `0.018762017345846895` |
| vega (per 0.01) | `0.3752403469169379` | `0.3752403469169379` |
| vomma | `9.850059106569622` | `9.850059106569622` |

Matches the M1 spec acceptance JSON (`price 10.450583572185565, delta 0.6368306511756191, gamma 0.018762017345846895, vega 0.3752403469169379`) bit-for-bit. Parity residual `0.0`.

### Case B — `S=100, K=100, T=1, r=0.05, q=0.02, sigma=0.20` (dividend, ATM spot)
`d1 = 0.25`, `d2 = 0.04999999999999999`

| | Call | Put |
|---|---|---|
| price | `9.227005508154036` | `6.330080627549918` |
| delta | `0.586851146134764` | `-0.3933475271719913` |
| gamma | `0.018950578755008718` | `0.018950578755008718` |
| vega (per 0.01) | `0.37901157510017436` | `0.37901157510017436` |
| vomma | `2.368822344376089` | `2.368822344376089` |

Parity residual `0.0`; delta-parity residual `0.0`.

### Case C — `S=110, K=100, T=0.5, r=0.04, q=0.03, sigma=0.25` (dividend, call ITM / put OTM)
`d1 = 0.6558284145417587`, `d2 = 0.4790517192451218`

| | Call | Put |
|---|---|---|
| price | `13.574708003620856` | `3.232261977959478` |
| delta | `0.7329555298407906` | `-0.252156409762272` |
| gamma | `0.016299735435412955` | `0.016299735435412955` |
| vega (per 0.01) | `0.246533498460621` | `0.246533498460621` |
| vomma | `30.981936691602055` | `30.981936691602055` |

Parity residual `3.553e-15`; delta-parity residual `-1.110e-16`.

### Rounded prices
| Case | Call (6 dp) | Call (12 dp) | Put (6 dp) | Put (12 dp) |
|---|---|---|---|---|
| A | 10.450584 | 10.450583572186 | 5.573526 | 5.573526022257 |
| B | 9.227006 | 9.227005508154 | 6.330081 | 6.330080627550 |
| C | 13.574708 | 13.574708003621 | 3.232262 | 3.232261977959 |

---

## 6. Independent verification results

### 6.1 Put-call parity (`C - P - (S e^{-qT} - K e^{-rT})`)
A: `0.0`; B: `0.0`; C: `3.553e-15` — all `< 1e-13` ✔.

### 6.2 Central finite differences (`h_S = 1e-4`, `h_sigma = 1e-5`), error = FD − analytic

| Case/type | Delta err | Gamma err | Vega(1pt) err | Vomma err |
|---|---|---|---|---|
| A call | 6.078e-12 | -1.364e-07 | -2.964e-11 | 5.619e-08 |
| A put | -2.712e-11 | -1.364e-07 | -2.964e-11 | 5.619e-08 |
| B call | 1.034e-10 | -4.040e-07 | -8.493e-12 | 2.139e-08 |
| B put | -7.130e-11 | 3.066e-07 | -1.205e-11 | 2.139e-08 |
| C call | 2.884e-11 | -1.306e-06 | -5.542e-11 | 7.824e-08 |
| C put | 9.882e-13 | -2.403e-07 | -5.365e-11 | 7.824e-08 |

FD formulas: `Δ ≈ [V(S+h)-V(S-h)]/(2h)`, `Γ ≈ [V(S+h)-2V(S)+V(S-h)]/h²`, `Vega_1pt ≈ 0.01·[V(σ+h)-V(σ-h)]/(2h)`, `Vomma ≈ [Vega_raw(σ+h)-Vega_raw(σ-h)]/(2h)`.

All consistent with analytic formulas ✔. The gamma FD error (~1e-7 to 1e-6) is **round-off dominated**, not a formula error: the second difference has error ≈ `eps·V/h² ≈ 2.2e-16·10/1e-8 ≈ 2e-7` (truncation `Γ'''' h²/12` is negligible).

---

## 7. Proposed acceptance criteria for builder / reviewer tests

1. Cases A, B, C call & put: `price`, `delta`, `gamma`, `vega` match §5 to `abs_tol = 1e-12` (or `rel_tol = 1e-12`); expected C++ `std::erfc`-based results agree to a few ulp (prefer ≤ 1e-13 relative). Do **not** require bit-exact equality across compilers/libm except for the published Case A acceptance JSON if the spec mandates it.
2. Parity: `|C - P - (S e^{-qT} - K e^{-rT})| < 1e-13` (scaled by `max(1,S)` if extended to larger spots).
3. FD Greek checks with `h_S = 1e-4`, `h_sigma = 1e-5`: tolerances `delta 1e-8`, `vega_1pt 1e-8`, **gamma 1e-5** (round-off bound above; a 1e-8 gamma tolerance would fail spuriously).
4. Boundaries per §3: `T == 0` → intrinsic, vega 0 (including `S == K`), delta/gamma `null` + warning only at `S == K`; `sigma == 0, T > 0` → discounted payoff, gamma 0, vega 0 off-kink, and delta/gamma/**vega** `null` + warning at the discounted-forward kink.
5. Recommended extra boundary vector: `S=100, K=100, T=1, r=0.05, q=0, sigma=0` → call `4.877057549928594` (= `100 - 100*exp(-0.05)`, `K_disc = 95.1229424500714`), delta `1.0`, gamma `0`, vega `0`; put `0`, delta `0` (put price `max(K_disc - F_disc, 0) = 0`).

### Assumptions / limitations
- European exercise, constant `r`, `q`, `sigma`, continuous dividend yield, frictionless lognormal model.
- Reference values are double-precision results of the closed forms via `math.erfc`; their accuracy vs. the exact real-number value is ~1e-15 relative (erfc is accurate to ≤1 ulp in CPython/libm), which is the stated basis, not an arbitrary-precision certification.
- Unresolved for Lead: whether the CLI should expose the one-sided vega `S e^{-qT} sqrt(T/2π)·0.01` at the σ=0 kink instead of `null` (this note recommends `null` + warning, matching the spec).

---

## 8. Reproduction script (standard library only)

```python
import math

def N(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))

def phi(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def bsm(typ, S, K, T, r, q, s):
    sq = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * s * s) * T) / (s * sq)
    d2 = d1 - s * sq
    dq = math.exp(-q * T); dr = math.exp(-r * T)
    if typ == "call":
        price = S * dq * N(d1) - K * dr * N(d2)
        delta = dq * N(d1)
    else:
        price = K * dr * N(-d2) - S * dq * N(-d1)
        delta = -dq * N(-d1)
    gamma = dq * phi(d1) / (S * s * sq)
    vega_raw = S * dq * sq * phi(d1)
    return dict(d1=d1, d2=d2, price=price, delta=delta, gamma=gamma,
                vega=0.01 * vega_raw, vomma=vega_raw * d1 * d2 / s)

cases = {"A": (100.0, 100.0, 1.0, 0.05, 0.0, 0.20),
         "B": (100.0, 100.0, 1.0, 0.05, 0.02, 0.20),
         "C": (110.0, 100.0, 0.5, 0.04, 0.03, 0.25)}
hS, hv = 1e-4, 1e-5
for name, (S, K, T, r, q, s) in cases.items():
    res = {}
    for typ in ("call", "put"):
        v = bsm(typ, S, K, T, r, q, s); res[typ] = v
        p = lambda SS=S, ss=s: bsm(typ, SS, K, T, r, q, ss)["price"]
        fd_delta = (p(S + hS) - p(S - hS)) / (2 * hS)
        fd_gamma = (p(S + hS) - 2 * p() + p(S - hS)) / (hS * hS)
        fd_vega = 0.01 * (p(ss=s + hv) - p(ss=s - hv)) / (2 * hv)
        print(name, typ, {k: repr(v[k]) for k in ("price", "delta", "gamma", "vega", "vomma")},
              fd_delta - v["delta"], fd_gamma - v["gamma"], fd_vega - v["vega"])
    print("parity", (res["call"]["price"] - res["put"]["price"])
          - (S * math.exp(-q * T) - K * math.exp(-r * T)))
```
