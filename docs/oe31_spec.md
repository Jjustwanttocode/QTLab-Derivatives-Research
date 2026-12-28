# OE-31 Frozen Pre-Analysis Specification: Fitting a Single-Expiry Smile and Testing It on Held-Out Strikes

- **Task:** `OE-31-40-SPEC` (feeds `OE-31`). **Workstream:** `trading-research`
- **Base:** `shared/OE-00-local-integration` (OE-21/OE-30 specs accepted at `e0ce2e6`). Builds on the opt-in `oe10.v1` diagnostics (OE-10), the batch/persistent bridges (OE-11) and the OE-30 eligibility ledger.
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Status:** **Proposed frozen pre-analysis specification.** It becomes binding when Lead accepts `PROP-OE31-SPEC`.
- **Freeze statement:** written before any smile was fitted, before any off-ATM IV was computed on cached data, and before any held-out error was seen. No market outcome informed these choices.
- **Data-reuse disclosure:** M1C/M1D/M2A/M2B loaded these chains but evaluated only ATM legs. Off-ATM strikes have never been priced or inverted. OE-31's primary comparison is therefore a *first use* of those strikes. The dates themselves are not new, so the report carries `dates_previously_inspected = true`.

---

## 1. Primary sources

| Source | Use |
| :- | :- |
| J. Gatheral & A. Jacquier (2014), "Arbitrage-free SVI volatility surfaces", *Quantitative Finance* 14(1); arXiv:1204.0646 | Raw SVI parameterisation $w(k) = a + b\{\rho(k-m) + \sqrt{(k-m)^2 + \sigma^2}\}$ with $k = \ln(K/F)$ and $w = \sigma_{\rm imp}^2 T$. The slice is free of butterfly arbitrage iff $g(k) \ge 0$ for all $k$ and $d_+(k) \to -\infty$ as $k \to +\infty$, where $g(k) = \big(1 - \tfrac{k w'}{2w}\big)^2 - \tfrac{w'^2}{4}\big(\tfrac1w + \tfrac14\big) + \tfrac{w''}{2}$. Calendar arbitrage is absent iff $\partial_t w(k,t) \ge 0$. Their counterexample, **Example 3.1** ("From Axel Vogt on wilmott.com", eq. (3.8), p. 10 of arXiv:1204.0646v4, 21 Mar 2013), uses $(a, b, m, \rho, \sigma) = (-0.0410, 0.1331, 0.3586, 0.3060, 0.4153)$ with $t = 1$ and has $g<0$. This was **verified on 2026-12-27** against the downloaded PDF (SHA-256 `D4F938B8B988DBD594160A791DF5EF5DD9A1740287F26F6F8034258E3C21C7CC`). The paper's Example 5.1 gives the minimum variance $\tilde v_t = 0.0116249$, which matches the author's computed $\min w = 0.0116249$. |
| R. Lee (2004), "The moment formula for implied volatility at extreme strikes", *Math. Finance* 14(3) | Wing-slope bound $\limsup |w'(k)| \le 2$, which for raw SVI means $b(1+|\rho|) \le 2$. |
| Zeliade Systems (2009), "Quasi-explicit calibration of Gatheral's SVI model", Zeliade white paper (cited as [27] in Gatheral & Jacquier) | Reduces the fit to a 2-D search over $(m, \sigma)$, with $(a, b\rho, b)$ solved by constrained linear least squares for each fixed $(m,\sigma)$. Deterministic. |
| Breeden & Litzenberger (1978) | Butterfly convexity of European call prices in K implies a non-negative density. Used for the discrete checks in §5. |

## 2. Inputs and slices (from OE-30)

- **Slice:** (ticker, date d, expiry E) with OE-30 `holdout_feasible = true`.
- **Paired set 𝒫:** strikes where both the call and the put are retained and both mid-IVs are `oe10.v1` `reliable`. Strikes that are `weak` or `unidentified` are excluded from 𝒫 and counted per slice.
- **IVs:** American CRR, N = 500, continuous q, from the OE-30 ledger: σ_bid, σ_mid, σ_ask per leg, with as-of S, r, q, T. Vendor IV/Greeks are never used.
- **Forward and log-moneyness:** $F = S e^{(r-q)T}$ and $k = \ln(K/F)$.
- **Target IV per paired strike:** the mid-IV of the **out-of-the-money leg**, which is the put if $K < F$ and the call if $K \ge F$. The in-the-money leg's IV is kept for a parity-residual diagnostic, $\sigma_{\rm call} - \sigma_{\rm put}$.
- **Weights:** $\omega_i = 1/\max(\sigma_{\rm ask} - \sigma_{\rm bid},\ 0.0025)^2$ on the OTM leg, normalised to mean 1 and capped at 10× the slice median. The floor of 0.25 vol pt and the cap stop near-zero bands from dominating. If either band end is not `OK`, the strike is not in 𝒫.

## 3. Hold-out rule (frozen; OE-30 §6 with Lead's arithmetic correction at `e0ce2e6`)

1. **Feasibility.** A slice is feasible iff |𝒫| ≥ 7, with ≥ 2 paired strikes strictly below S and ≥ 2 strictly above.
2. **Ordering and wings.** Sort 𝒫 by strike. The two lowest and two highest strikes always stay in training. The remaining interior strikes are indexed 0..m−1, where m = |𝒫| − 4.
3. **Held-out set.** Hold out interior indices **2, 5, 8, …**. That gives $n_{\rm holdout} = \lfloor (|𝒫|-4)/3 \rfloor \ge 1$ held-out strikes (≥ 2 option legs, since the call and the put are withheld together) and $n_{\rm train} = |𝒫| - n_{\rm holdout} \ge 6$.
4. **Thin chains.** If 1 ≤ |𝒫| < 7, the slice is `thin`: only the flat-ATM baseline is fitted, and it is reported separately. If |𝒫| = 0 the slice is `empty`. Neither enters the model comparison.
5. **Wing policy.** Curves are evaluated only on $[k_{\min}, k_{\max}]$ of the training strikes. Held-out strikes are interior by construction, so no extrapolation is scored. Any wing extrapolation used in plots is drawn dashed and flagged.

## 4. Models (exact comparison)

| ID | Model | Fit |
| :- | :- | :- |
| **(a) FLAT** | $\sigma(k) = \sigma_{\rm ATM}$ | Mean of the call and put mid-IV at the training strike nearest to F (ties go to the lower strike). There is no optimisation. |
| **(b) QTV** | Constrained total-variance quadratic $w(k) = c_0 + c_1 k + c_2 k^2$ | Weighted least squares on $w$. The weights are converted with $\omega_i^{(w)} = \omega_i/(2\sigma_i T)^2$, a delta-method change of variables from IV to total variance. Constraints: $c_2 \ge 0$ (convex in k) and $w(k) > 0$ on the training range. It is solved as a 3-parameter QP with an active set, giving a deterministic closed form. |
| **(c) SVI** | Raw SVI (§1) | Quasi-explicit Zeliade fit. A 21 × 21 grid covers $m \in [k_{\min} - 0.5\Delta,\ k_{\max} + 0.5\Delta]$ (Δ = $k_{\max} - k_{\min}$) and $\sigma \in$ 21 log-spaced points on $[10^{-3}, 1]$. For each grid point $(a, b\rho, b)$ is solved by constrained linear least squares. The best grid point is then polished with Nelder–Mead on (m, σ) for at most 2,000 evaluations. Constraints: $b \ge 0$, $|\rho| < 1$, $\sigma > 0$, $a + b\sigma\sqrt{1-\rho^2} \ge 0$ (so $w \ge 0$), and $b(1+|\rho|) \le 2$ (Lee). Training needs ≥ 6 strikes, which §3 guarantees. |

**SVI fit failures** are counted by reason:
- `nonconvergence`;
- `constraint_violation`;
- `w_nonpositive`;
- `butterfly_violation`: $\min g < -10^{-10}$ on 1,001 equally spaced k in $[k_{\min} - 0.5\Delta,\ k_{\max} + 0.5\Delta]$;
- `insufficient_points`.

On failure the slice falls back to (b) for the "best available" summary. The **SVI column records it as a failure; nothing is imputed**. If (b) also fails, the fallback is (a).

## 5. Exercise and dividend conventions; observed vs fitted violations

- **American convention for scoring.** Held-out errors are measured against American quotes. For each held-out leg, the American price at the fitted IV is $P^{\rm fit} = P_{\rm Amer}(S, K, T, r, q, \sigma_{\rm fit}(k), N=500)$, computed with the unchanged engine. It is compared with the leg's bid, mid and ask.
- **European representation for no-arbitrage checks.** Each American IV is mapped to a European call price, $C^E(K) = \text{BSM}_{\rm call}(S, K, T, r, q, \sigma(K))$, where σ(K) is the OTM-leg IV (observed) or the fitted IV (fitted). European bounds, strike monotonicity and convexity are applied **only** to this European representation, never to American prices.
- **Observed quote violations** use mid, bid and ask IVs at retained strikes on a de-Americanised basis:
  - bounds: $\max(Se^{-qT} - Ke^{-rT}, 0) \le C^E \le Se^{-qT}$;
  - monotonicity: $-e^{-rT} \le \Delta C^E/\Delta K \le 0$;
  - convexity: on unevenly spaced strikes, the slopes must be non-decreasing.
  - Each violation is reported as `mid` (mid-IV based) and as `robust` (it persists in the least-favourable direction inside the bands; e.g. for a butterfly, $C^E_{\rm bid}(K_i) > \lambda C^E_{\rm ask}(K_{i-1}) + (1-\lambda) C^E_{\rm ask}(K_{i+1})$). The numerical slack is $10^{-12}S$.
- **Fitted curve violations:**
  - $g(k) \ge 0$ on the dense grid, for both (b) and (c);
  - discrete convexity and monotonicity of $C^E$ on the dense grid;
  - (a) is arbitrage-free by construction because it uses a constant σ.
- **Calendar.** This is not applicable to the cached data, which has at most 2 expiries per date and only single-expiry fits. It is tested only on synthetic multi-maturity slices (§7 S5), where $w(k, t_2) < w(k, t_1)$ at any grid k must be flagged.

## 6. Metrics and inference (pre-registered)

- **Per held-out leg:**
  - IV error $|\sigma_{\rm fit}(k) - \sigma_{\rm mid}|$ in vol pts;
  - price error $10^4|P^{\rm fit} - \text{mid}|/S$ in bps;
  - inside-spread indicator, $\text{bid} \le P^{\rm fit} \le \text{ask}$;
  - distance outside the spread in bps.
- **Aggregation.** Leg values are averaged within each slice, then over each ticker's slices, then equally across tickers (equal-stock). Pooled-slice means are reported separately.
- **Primary (H-OE31-1):** the equal-stock held-out price error of (b) QTV minus (a) FLAT, with two-sided p.
- **Secondary:** (c) − (b) and (c) − (a), the inside-spread rate per model, the fit-failure counts, and the observed and fitted violation counts.
- **Bootstrap.** Joint calendar-week circular block bootstrap on the 96-week grid: B = 10,000, seed = 20260301, L = 6, with L ∈ {2,4,6,8,12} as sensitivity. Slices are mapped to their schedule week, and slices off the weekly schedule are excluded from inference but listed. M1D sparse-cell flags apply.
- **Valid outcomes.** "FLAT is not beaten" is a valid result and MUST be reported as such. Nothing is tuned after held-out errors are seen.
- **Coverage report:**
  - retained slice count per ticker (feasible, thin and empty);
  - legs excluded by the oe10 class;
  - parity-residual distribution.

## 7. Tests (synthetic first, fully offline)

| ID | Test | Pass |
| :- | :- | :- |
| S1 | Flat smile (σ = 0.25, T = 30/365, 11 strikes, noise-free American quotes from the CRR engine) | All three models give held-out IV error ≤ 1e-6. SVI is either not a failure, or fails only with `butterfly_violation` false; it must reduce to $b \approx 0$. |
| S2 | Skewed, arbitrage-free SVI truth ($a=0.02$, $b=0.10$, $\rho=-0.5$, $m=0.0$, $\sigma=0.15$, T = 0.25). The author checked numerically: $\min w = 0.03299$ and $\min g = 0.2718$ on $k \in [-1.5, 1.5]$. | SVI recovers $w$ within 1e-8 on the training range (gated). The QTV and FLAT errors and the ranking are reported only; the expected ranking is SVI ≤ QTV ≤ FLAT. |
| S3 | S2 plus deterministic band noise (±0.5 vol pt bid/ask, mids shifted by a seeded ±0.2 vol pt) | Runs deterministically. All metrics are finite. Coverage is reported. |
| S4 | G&J/Vogt butterfly-arbitrage slice: Example 3.1, parameters verified against the paper. The author found $\min g = -0.03286$ at $k \approx 0.879$ and $\min w = 0.0116249 > 0$. | `butterfly_violation` is detected ($\min g < 0$). The fitted-violation counter is ≥ 1. |
| S5 | Two-maturity synthetic slices with crossing $w$ | Calendar violation detected. |
| S6 | Thin chain (|𝒫| = 5) | FLAT-only fallback, labelled `thin`, excluded from the comparison. |
| S7 | Hold-out arithmetic for |𝒫| ∈ {7, …, 20} | $n_{\rm holdout} = \lfloor(|𝒫|-4)/3\rfloor$, $n_{\rm train} \ge 6$, and the wings are always trained. |
| S8 | American ↔ European conversion (American quotes from a known σ(K) curve, then inverted) | Recovered σ(K) within 1e-7 on reliable points. Observed-violation counters are 0 on the arbitrage-free truth. |
| S9 | Determinism | Bitwise-identical outputs across 2 runs. |

## 8. Static diagnostic plot (one PNG per sampled slice; deterministic)

- **Axes:** x is log-moneyness k with a secondary strike axis; y is IV in vol pts.
- **Quotes:** vertical bid–ask IV bars with mid markers, distinguishing calls from puts and OTM from ITM.
- **Training and held-out strikes:** training points are filled, held-out points are hollow and ringed.
- **Excluded rows:** an × marker with a short reason code (`weak`, `unidentified`, `quote:*`, `unpaired`).
- **Curves:** (a), (b) and (c) solid on the training range, dashed outside it.
- **Sub-panel:** g(k) for (b) and (c) with a zero line.
- **Title:** ticker, date, expiry, |𝒫|, n_holdout, and the model errors.
- **Sampling:** the first slice of each ticker, plus the 5 worst held-out slices per model. The production term surface is deferred.

## 9. Ownership and exit

- **Own:**
  - `python/qtlab_research/oe31_smile.py`
  - `python/qtlab_research/oe31_fixture.py`
  - `python/tests/test_oe31_smile.py`
  - `docs/oe31_note.md`
  - `outputs/oe31/` (gitignored)
- **No changes to:** `cpp/`, OE-30 code, or the frozen helpers.
- **Exit:**
  - held-out scores per model with CIs;
  - retained slice count;
  - observed vs fitted violations;
  - fit-failure counts;
  - an explicit thin-chain fallback;
  - the plots;
  - S1–S9 passing.

## 10. Limitations

1. EOD quotes of unknown time, and continuous q. Discrete-dividend skews from ex-dates inside the option's life are not modelled.
2. The OTM-leg convention avoids most early-exercise distortion, but American IVs of deep-ITM legs remain weakly identified (OE-10). Those legs are excluded through the oe10 class.
3. A single expiry per slice, so no term surface. The calendar test is synthetic only.
4. The de-Americanised European representation is a modelling convention, not an observed European price.
