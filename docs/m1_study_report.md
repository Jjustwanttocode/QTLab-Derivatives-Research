# M1 SPY Volatility Study Report

- **Task:** `M1-PY` (workstream `trading-research`) — author: `builder-aux`
- **Spec:** [m1_spec.md](m1_spec.md) §3–§4; math: [m1_math_reference.md](m1_math_reference.md)
- **Reproduce:** `python -m qtlab_research.demo_m1 --env-file .\.env` (see [README](../README.md)); numbers below come from the live run described in §1 and are regenerated into git-ignored `outputs/m1/`.

> [!NOTE]
> All results are **ex-post statistics on one instrument over one period**; nothing here is a trading recommendation. Option values in §5 are *theoretical scenario values* from historical volatility, not market quotes or implied vols.

## 1. Data provenance (verified from the live run)

| Field | Value |
| :-- | :-- |
| Source | Alpaca Market Data REST v2, `SPY`, `1Day` bars (`source = alpaca_live`) |
| **Feed used** | **`sip`** (no fallback to `iex` was needed; `feed_fallback_log = []`) |
| Adjustment | `all` (splits + dividends) |
| Request window | 2021-09-01 .. 2026-02-28 (inclusive), paginated via `next_page_token` |
| Fetched at (UTC) | 2026-12-04T17:34:39Z (later runs reload the raw cache `data/raw/SPY_1Day_sip_adj-all_2021-09-01_2026-02-28.json`, `source = alpaca_live_cache`) |
| Observed `min_date` / `max_date` | 2021-09-01 / 2026-02-27 (2026-02-28 is a Saturday) |
| Session count | **1127** |
| Timestamp convention | Alpaca bar `t` is UTC (04:00Z summer / 05:00Z winter = 00:00 US/Eastern); mapped to the US/Eastern calendar date = NYSE session date |
| Duplicates / non-positive closes | 0 / 0; dates strictly ascending |
| Missing expected sessions | **0** of 1127 expected (internal NYSE full-day-closure calendar, diagnostic only; 0 unexpected non-session dates) |

Credentials were read at runtime from the local `.env`; a post-run scan of `data/`, `outputs/` and `python/` found neither the key nor the secret.

## 2. Method (fixed before looking at results)

- Log returns `r_i = ln(C_i / C_{i-1})` on strictly ascending adjusted closes.
- Forecast dates: last available session of each month, 2022-01 .. 2025-12 (**48** dates), formed after the close.
- Estimators: trailing 20d and 60d sample std (`ddof=1`) of `r_{k-W+1..k}` × √252; target: sample std of the *next* 20 returns `r_{k+1..k+20}` × √252 (first target return = `ln(C_{k+1}/C_k)`).
- Paired eligibility (`k >= 60`, `k + 20 <= M-1`): **N_eligible = 48 / 48**, no exclusions.
- Metric: MAE in annualised volatility percentage points, `mean(100·|σ̂_W − σ_real|)`. Windows, horizon, dates and metric were not tuned.
- No look-ahead: a regression test mutates every close after `t_k` (5× shock and random perturbation) and asserts the 20d/60d estimates at `t_k` (and all earlier month-ends) are bitwise identical.

## 3. Empirical results (live SPY, sip)

| Metric | 20-day trailing | 60-day trailing | 20d − 60d |
| :-- | --: | --: | --: |
| **MAE (vol pts), N = 48** | **4.716** | **5.627** | **−0.911** |

Paired monthly difference `d_k = err_20d − err_60d`: mean −0.911 pts, SE 0.800, **t = −1.14**; the 20d window had the smaller error in 28 of 48 months (median `d_k` = −0.58).

### Annual subperiods (12 months each)

| Year | MAE 20d | MAE 60d | 20d − 60d | Lower error |
| :-- | --: | --: | --: | :-- |
| 2022 | 4.050 | 5.654 | −1.604 | 20d |
| 2023 | 2.310 | 2.863 | −0.553 | 20d |
| 2024 | 3.212 | 3.182 | +0.030 | 60d (essentially tied) |
| 2025 | 9.293 | 10.811 | −1.518 | 20d |

Monthly detail: `outputs/m1/spy_vol_forecasts.csv`; chart: `outputs/m1/spy_vol_comparison.png` (trailing 20d, trailing 60d, subsequent 20d realised volatility).

## 4. Interpretation

- **Point estimate favours the 20-day window by ~0.9 vol points (~16 % lower MAE), but the evidence is weak.** t ≈ −1.1 on 48 monthly points is not distinguishable from zero at conventional levels, and that naive t is optimistic because windows and volatility regimes are serially dependent. The data therefore do **not** establish that 20d beats 60d; the honest reading is "small difference, possibly null".
- **Regime and outlier dependence.** The 2025 error level (≈9–11 pts) is ~3× other years and is driven by the March–June 2025 volatility spike (e.g. 2025-03-31: realised 53.3 % vs trailing 20.6 %/16.4 %; 2025-04-30: trailing 20d 53.3 % vs next-20d realised 17.2 %; the 60d window then over-forecasts for two more months). Those four months contribute about −23.4 of the total −43.7 summed monthly difference in favour of the 20d window. *Exploratory, post-hoc (not a change to the fixed study):* excluding them gives MAE_20d 3.34 vs MAE_60d 3.80 (difference −0.46, t ≈ −1.2) — same sign, even smaller and still not significant.
- **Year ranking is not stable in magnitude:** 20d is lower in 2022, 2023 and 2025, and tied/slightly worse in 2024. A shorter window reacts faster after regime changes (helping at turning points such as mid-2022 or mid-2025) but is noisier in calm markets (e.g. 2024-06-28: trailing 20d 6.7 % vs realised 13.9 %).
- **Limitations:** single instrument and sample; `ddof=1` close-to-close estimator only (no EWMA/range estimators); monthly sampling; evaluation against realised, not implied, volatility; ex-post adjusted SIP closes.

## 5. Integrated demo on `2025-12-31` (Theoretical Scenario Values)

Inputs to `bsm_pricer_cli`: `call`, `S=K=100`, `T=30/365`, `r=0.04`, `q=0`, `sigma ∈ {σ̂_60, σ̂_20}` on the last eligible forecast date. Run on 2026-12-04 with the live-SIP cached bars and the C++ binary built from `builder-2`'s commit `7e733c5` (the later CI-only commit `cca07e0` leaves `cpp/` identical, so the integrated M1 build is the same C++ code).

| forecast_date | estimator | vol_pct | call_price | delta | gamma | vega (per 0.01 vol) |
| :-- | :-- | --: | --: | --: | --: | --: |
| 2025-12-31 | 60d | 13.0076 | 1.655077 | 0.542529 | 0.106370 | 0.113723 |
| 2025-12-31 | 20d | 8.9411 | 1.193419 | 0.556094 | 0.154093 | 0.113241 |

**Exact repricing vs first-order Vega** (base σ̂_60; Δσ = −4.0665 vol pts):

| Quantity | Value |
| :-- | --: |
| ΔC exact = C(σ̂_20) − C(σ̂_60) | −0.46165836 |
| ΔC vega = Vega_1pt(σ̂_60) · 100·(σ̂_20 − σ̂_60) | −0.46245220 |
| Residual (exact − vega) | +7.938e-04 (0.17 % of ΔC) |
| ½·Vomma·Δσ² (Vomma = 0.649123; d1 = 0.1068, d2 = 0.0695) | +5.367e-04 |
| Higher-order remainder | +2.571e-04 |

For a short-dated ATM call `d1·d2 = (r² − σ⁴/4)·T/σ²` is near zero (positive for σ < √(2r) ≈ 28.3 %), so the price is almost linear in σ: the Vega approximation is very close, and the small positive residual is the Vomma convexity term plus higher-order terms.

**Retrospective Evaluation** (post-hoc, *not* available on 2025-12-31): realised next-20-day volatility σ_real = 10.3073 %, call price at σ_real = 1.348290. Vol error (estimate − realised): 20d −1.366 pts, 60d +2.700 pts; price error vs C(σ_real): 20d −0.1549, 60d +0.3068. This single date illustrates, but does not support any general claim about, the estimators.

## 6. Verification status

- `pytest python/tests -v` (offline fixture + stub CLI + real-binary integration) — see the completion message for the exact output; the real-binary tests are mandatory in CI via `QTLAB_REQUIRE_REAL_PRICER=1`.
- Offline fixture results are labelled `source = offline_fixture` (synthetic GARCH-type data) and are never reported here.
- Independent review (`impl-test-reviewer`, `domain-evidence-reviewer`): conducted on the Lead-integrated `shared/M1-volatility-option-pricing` branch (not on this builder-local commit); their IDs are recorded in the PR description.
