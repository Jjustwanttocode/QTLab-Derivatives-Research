# OE-31 Research Note: Single-Expiry Smile Fitting, Held-Out Strike Evaluation & No-Arbitrage Diagnostics

> [!NOTE]
> **Data-Reuse & First-Use Strike Disclosure (`docs/oe31_spec.md`):** `dates_previously_inspected = true`. M1C/M1D/M2A/M2B loaded these cached 14-stock option chains on the same 2024–2025 dates for ATM legs only; off-ATM strikes were never inverted, fitted, or scored prior to `OE-31`, and **zero post-hoc parameter or grid tuning** was performed after held-out errors were observed.

- **Task:** `OE-31-51-DOC` (documenting `OE-31-BLD` outputs under `outputs/oe31/`, governed by frozen [docs/oe31_spec.md](oe31_spec.md)). **Workstream:** `trading-research`
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-27
- **Implementation revision:** `fcfb5a7` (on integration branch, cherry-picked from `cf8b9ad`; `python/qtlab_research/oe31_smile.py`, `python/qtlab_research/oe31_fixture.py`, `python/tests/test_oe31_smile.py`, plus optional §7 smile-mark hook in `python/qtlab_research/oe40_risk.py` & `python/tests/test_oe40_risk.py`; **`32/32` pytest tests passing** with `QTLAB_REQUIRE_REAL_PRICER=1`, covering `22` OE-31 `S1–S9` tests and `10` OE-40 tests).
- **Inputs & pricing engine:** OE-30 row ledger (`outputs/oe30/oe30_row_ledger.parquet`, zero vendor IV/Greeks leakage) and unchanged C++17 `bsm_pricer_cli` American CRR ($N = 500$, continuous $q$, opt-in `oe10.v1` identifiability classes).

---

## 1. Slice Coverage, OE-10 Identifiability Filtering & Put–Call Parity Diagnostics

### 1.1 Universe Slice Census (`1,629` Total Expiries Across `14` Contributing Equities; `MSTR` `no_data`)

Following the frozen §3 feasibility rule ($|\mathcal{P}| \ge 7$ paired strikes where both call and put are retained, both `oe10.v1` mid-IVs are `reliable`, and both bid/ask IV endpoints are `OK`, with $\ge 2$ strikes strictly below $S$ and $\ge 2$ strictly above $S$; wings `0, 1, |P|-2, |P|-1` always trained; interior indices `2, 5, 8, ...` held out so $n_{\text{holdout}} = \lfloor(|\mathcal{P}|-4)/3\rfloor \ge 1$ and $n_{\text{train}} \ge 6$):

- **Slice breakdown (`1,629` total):** **`969` `feasible`** (`100%` on the 96-week Wednesday schedule; `0` off-schedule feasible slices; **`3,559` held-out strikes = `7,118` held-out option legs**), **`535` `thin`** ($1 \le |\mathcal{P}| < 7$, assigned `FLAT`-only fallback and excluded from model comparison), and **`125` `empty`** ($|\mathcal{P}| = 0$). `oe31_slice_registry.json` serializes all `1,504` non-empty (`969` `feasible` + `535` `thin`) slices for downstream `OE-40` consumption.
- **OE-10 identifiability & bound exclusions (`oe10_exclusions`):** **`421`** pass-quote legs excluded for `iv_mid_not_ok` (`374` `BELOW_LOWER_BOUND` + `47` `AT_LOWER_BOUND`, matching `OE-30` Stage 10 exactly), **`0`** `iv_unidentified`, and **`123`** `iv_weak_excluded_from_P` (`oe10.v1` `weak` near-intrinsic ITM legs excluded from paired strike set $\mathcal{P}$).
- **American put–call IV parity residuals ($\sigma_{\text{call}}^{\text{Amer}} - \sigma_{\text{put}}^{\text{Amer}}$ across `17,245` paired strikes):** mean **`+1.027` vol pts**, median **`+0.822` vol pts**, median $|\sigma_{\text{call}} - \sigma_{\text{put}}| =$ **`1.313` vol pts**, `[p05, p95] = [-4.734, +6.079]` vol pts (reflecting early-exercise & continuous-vs-discrete dividend wedges on ITM American legs, motivating the §2 OTM-leg target convention).

### 1.2 Per-Ticker Coverage & Held-Out Price MAE Summary (`bps` of Spot)

| Ticker | Total Slices | `feasible` | `thin` | `empty` | `SVI` OK / Feasible (`fail`) | `FLAT` MAE (`n=feas`) | `QTV` MAE (`n=feas`) | `SVI` MAE (`n=svi_ok`) | `BEST` MAE (`n=feas`) | `QTV - FLAT` (bps) | `SVI - QTV` (`n=svi_ok`, bps) |
| :--- | --: | --: | --: | --: | :---: | --: | --: | --: | --: | --: | --: |
| `AAPL` | `126` | `122` | `2` | `2` | `120 / 122 (2)` | `17.55` | `7.13` | `6.82` | `6.91` | `-10.42` | `-0.22` |
| `ABBV` | `125` | `37` | `75` | `13` | `36 / 37 (1)` | `19.26` | `16.22` | `16.66` | `16.28` | `-3.03` | `+0.05` |
| `AMD` | `126` | `125` | `1` | `0` | `123 / 125 (2)` | `15.02` | `9.98` | `8.00` | `9.97` | `-5.04` | `-0.02` |
| `COIN` | `47` | `43` | `3` | `1` | `40 / 43 (3)` | `20.43` | `15.21` | `15.92` | `15.51` | `-5.22` | `+0.32` |
| `JNJ` | `125` | `6` | `87` | `32` | `5 / 6 (1)` | `20.46` | `17.30` | `15.80` | `17.30` | `-3.16` | `-0.00` |
| `KO` | `124` | `16` | `96` | `12` | `15 / 16 (1)` | `17.32` | `16.07` | `15.85` | `15.92` | `-1.25` | `-0.17` |
| `MARA` | `112` | `96` | `14` | `2` | `87 / 96 (9)` | `28.07` | `17.84` | `17.79` | `18.03` | `-10.23` | `+0.22` |
| `MRK` | `125` | `34` | `70` | `21` | `32 / 34 (2)` | `24.09` | `20.82` | `21.64` | `21.29` | `-3.28` | `+0.50` |
| `MSFT` | `125` | `111` | `12` | `2` | `108 / 111 (3)` | `14.49` | `7.47` | `7.07` | `7.75` | `-7.03` | `+0.29` |
| `NVDA` | `126` | `124` | `2` | `0` | `116 / 124 (8)` | `19.95` | `10.33` | `7.43` | `10.01` | `-9.62` | `-0.34` |
| `PEP` | `125` | `31` | `84` | `10` | `29 / 31 (2)` | `23.77` | `23.38` | `23.69` | `23.43` | `-0.39` | `+0.06` |
| `PG` | `125` | `8` | `88` | `29` | `8 / 8 (0)` | `19.03` | `18.04` | `17.97` | `17.97` | `-0.99` | `-0.07` |
| `PLTR` | `92` | `90` | `1` | `1` | `87 / 90 (3)` | `18.57` | `10.10` | `7.29` | `10.06` | `-8.47` | `-0.03` |
| `TSLA` | `126` | `126` | `0` | `0` | `122 / 126 (4)` | `15.47` | `8.19` | `5.75` | `8.20` | `-7.27` | `+0.01` |
| `MSTR` | `0` | `0` | `0` | `0` | `no_data` | — | — | — | — | — | — |
| **Total / Eq-Stock** | **`1,629`** | **`969`** | **`535`** | **`125`** | **`928 / 969 (41)`** | **`19.535`** | **`14.148`** | **`13.407`** | **`14.188`** | **`-5.386`** *(slice)* | **`+0.043`** *(slice)* |

*(Note: In column `SVI MAE`, the raw un-imputed ticker average across the `928` `SVI-OK` slices appears slightly lower on high-volatility tickers like `NVDA/TSLA/AMD` only because `SVI` drops `41` noisy/extreme-wing slices where `butterfly_violation` or `w_nonpositive` occurs; on the matched `928` `SVI-OK` slices, paired `SVI - QTV` is **`+0.035 bps`** week-mean / **`+0.043 bps`** slice-mean!)*

---

## 2. Held-Out Model Performance & Pre-Registered Inference (`H-OE31-1`)

### 2.1 Per-Model Held-Out Accuracy (`7,118` Held-Out American Option Legs, $N = 500$)

Per §4, **nothing is imputed** in the `SVI` row (`n = 928` succeeded slices out of `969`); `BEST` implements the pre-registered `SVI -> QTV -> FLAT` fallback across all `969` feasible slices:

| Model | Slices (`Tickers`) | Equal-Stock Price MAE (bps) | Pooled-Slice Price MAE (bps) | Equal-Stock IV MAE (vol pts) | Pooled-Slice IV MAE (vol pts) | Equal-Stock Inside-Spread (%) | Pooled-Slice Inside-Spread (%) | Equal-Stock Dist Outside (bps) | Pooled-Slice Dist Outside (bps) |
| :--- | :---: | --: | --: | --: | --: | --: | --: | --: | --: |
| **`FLAT`** ($\sigma_{\text{ATM}}$) | `969 (14)` | `19.535` | `18.695` | `1.973` | `2.091` | `34.00%` | `38.97%` | `10.939` | `9.685` |
| **`QTV`** ($c_0 + c_1 k + c_2 k^2, c_2 \ge 0$) | `969 (14)` | **`14.148`** | **`11.427`** | **`1.311`** | **`1.135`** | **`48.49%`** | **`63.96%`** | **`6.741`** | **`4.243`** |
| **`SVI`** *(no imputation)* | `928 (14)` | `13.407` | `10.117` | `1.241` | `1.007` | `50.78%` | `67.47%` | `6.078` | `3.076` |
| **`BEST`** (`SVI -> QTV -> FLAT`) | `969 (14)` | `14.188` | `11.437` | `1.315` | `1.136` | `50.74%` | `67.31%` | `6.801` | `4.233` |

### 2.2 Joint Calendar-Week Block Bootstrap (`B = 10,000, seed = 20260301`) & Block Sensitivity

| Contrast | Role | Slices (`Ticker-Weeks`, `Cal Weeks`) | Eq-Stock Week Mean (bps) | Eq-Stock Slice Mean (bps) | Pooled-Slice Mean (bps) | Primary `L=6` SE (bps) | Primary `L=6` 95% CI (bps) | Two-Sided $p$ (`L=6`) | Verdict / Interpretation |
| :--- | :--- | :---: | --: | --: | --: | --: | :---: | --: | :--- |
| **`QTV - FLAT`** | **Primary (`H-OE31-1`)** | `969 (737, 92)` | **`-5.328`** | `-5.386` | `-7.268` | `0.522` | **`[-6.435, -4.355]`** | **`1.00e-4`** | **`H-OE31-1` SUPPORTED** (`QTV` beats `FLAT` on all `14/14` stocks) |
| **`SVI - QTV`** | Secondary *(matched `SVI-OK`)* | `928 (710, 92)` | **`+0.035`** | `+0.043` | `+0.011` | `0.072` | `[-0.111, +0.171]` | `0.6120` | **Indistinguishable from 0** (`SVI` does not beat `QTV`) |
| **`SVI - FLAT`** | Secondary *(matched `SVI-OK`)* | `928 (710, 92)` | **`-5.582`** | `-5.584` | `-7.530` | `0.658` | `[-7.072, -4.450]` | `1.00e-4` | `SVI` beats `FLAT` by the same margin as `QTV` |

**Block-length sensitivity ($L \in \{2, 4, 6, 8, 12\}$ weeks, `B = 10,000`):**
- **`QTV - FLAT` (`-5.328 bps`):** `L=2` CI `[-6.225, -4.562]` ($SE = 0.428$); `L=4` `[-6.308, -4.487]` ($SE = 0.463$); `L=6` `[-6.435, -4.355]` ($SE = 0.522$); `L=8` `[-6.471, -4.319]` ($SE = 0.550$); `L=12` `[-6.489, -4.265]` ($SE = 0.571$) — **all five block lengths give two-sided $p = 1.00\times 10^{-4}$** (`1 / (B + 1)`).
- **`SVI - QTV` (`+0.035 bps`):** `L=2` CI `[-0.090, +0.165]` ($p = 0.5867$); `L=4` `[-0.104, +0.176]` ($p = 0.6159$); `L=6` `[-0.111, +0.171]` ($p = 0.6120$); `L=8` `[-0.114, +0.163]` ($p = 0.5954$); `L=12` `[-0.100, +0.146]` ($p = 0.5803$) — **null across every block length**.
- **`SVI - FLAT` (`-5.582 bps`):** `95%` CI upper bound $\le -4.354\text{ bps}$ and $p = 1.00\times 10^{-4}$ across all $L \in \{2, 4, 6, 8, 12\}$.
- **M1D sparsity audit:** `flags = []` (`14` contributing stocks, `737` / `710` ticker-weeks, `92` calendar weeks).

### 2.3 Key Research Takeaway

A simple **3-parameter convex quadratic in total variance (`QTV`)** captures the entire measurable single-expiry smile improvement over flat-ATM volatility on held-out interior equity strikes (**`-5.33 bps`** equal-stock week-mean price MAE reduction, **`-7.27 bps`** pooled, raising inside-spread hit rates from **`34.0%` to `48.5%`** equal-stock and **`39.0%` to `64.0%`** pooled) with **`0 / 969` fit or dense-grid butterfly failures**. By contrast, unregularized 5-parameter **Raw SVI** fails to fit cleanly on **`41 / 969` (`4.23%`)** slices (`39` `butterfly_violation` + `2` `w_nonpositive`), exhibits `183` additional far-wing monotonicity flags (§3.2), and yields **no held-out accuracy advantage over `QTV`** (`+0.035 bps`, $p = 0.6120$; `BEST` fallback `14.188 bps` vs pure `QTV` `14.148 bps`).

---

## 3. Fit Failures & Observed vs. Fitted No-Arbitrage Diagnostics

### 3.1 SVI vs. QTV Fit-Failure Audit (`969` Feasible Slices)

- **`FLAT`:** `969 / 969` succeeded (`0` failures).
- **`QTV`:** `969 / 969` succeeded (`0` `w_nonpositive`, `0` dense-grid $g(k) < -10^{-10}$ failures).
- **`SVI`:** `928 / 969` succeeded, **`41 / 969` failed**:
  - `butterfly_violation` ($\min g(k) < -10^{-10}$ on the 1,001-point dense grid $[k_{\min}-0.5\Delta, k_{\max}+0.5\Delta]$): **`39`** slices;
  - `w_nonpositive`: **`2`** slices;
  - `constraint_violation`, `nonconvergence`, `insufficient_points`: **`0`** slices each.

### 3.2 Separation of Observed Quote Violations vs. Fitted Curve Violations

Per §5, all static no-arbitrage checks are evaluated on the **de-Americanised European call representation** $C^E(K) = \text{BSM}_{\text{call}}(S, K, T, r, q, \sigma(K))$ (never on raw American prices):

| Surface / Representation | Slices Audited | Slices w/ Any Violation | Bounds Violations | Monotonicity Violations | Convexity / Butterfly Violations | Notes |
| :--- | --: | --: | --: | --: | --: | :--- |
| **Observed quotes (`mid` IV)** | `969` | **`422`** (`43.55%`) | `0` | `14` pairs | `811` strike triples | Mid-quote microstructure & discrete-tick noise |
| **Observed quotes (`robust` bid–ask)** | `969` | **`40`** (`4.13%`) | `0` | `9` pairs | `39` strike triples | Persists even across worst-case bid/ask IV bands (EOD asynchronous quotes + unmodeled discrete ex-divs) |
| **Fitted `FLAT`** | `969` | **`0`** (`0.00%`) | `0` | `0` | `0` | Constant $\sigma_{\text{ATM}} > 0$ is BSM arbitrage-free globally |
| **Fitted `QTV`** *(1,001-pt dense grid)* | `969` | **`10`** (`1.03%`) | `0` | `10` slices *(`2` left, `5` right, `3` both)* | `0` (`0` $g<0$, `0` $\Delta^2 C^E < 0$) | All `969` have $g(k) \ge 0$ & convex $C^E$ on dense grid; `10` flag discrete wing-edge monotonicity (`2` left-edge $-\Delta C^E/\Delta K > e^{-rT}$, `5` right-wing $\Delta C^E > 0$, `3` both) |
| **Fitted `SVI`** *(`967` curve-evaluated; `2` `w<=0` pre-failed)* | `969` | **`222`** (`39` + `183`) | `0` *(on `967` evaluated)* | `183` `SVI-OK` *(`133` left, `50` right)* | `39` (`g < -1e-10` fit failures) | `222` in `oe31_summary.json` = `39` dense-grid $g<-10^{-10}$ + `183` `SVI-OK` wing-slope flags (`133` left-edge, `50` right-wing); the `2` `w_nonpositive` slices failed prior to `C^E` curve evaluation (`222 + 2 = 224` total affected of `969`) |

**Mathematical explanation of the `183` `SVI-OK` (`133` left-edge + `50` right-wing) and `10` `QTV` (`2` left-edge + `5` right-wing + `3` both) discrete wing-monotonicity flags:**
Differentiating $C^E(K) = F e^{-rT} N(d_1) - K e^{-rT} N(d_2)$ along an implied-volatility smile $w(k) = \sigma(k)^2 T$ gives
$$e^{rT}\frac{\partial C^E}{\partial K} = -N(d_2) + \frac{\phi(d_2)}{2\sqrt{w(k)}}\,w'(k),\qquad e^{rT}\frac{\partial^2 C^E}{\partial K^2} = \frac{1}{K\sqrt{2\pi w(k)}} e^{-d_2^2/2}\,g(k).$$
On the 1,001-point dense grid $[k_{\min}-0.5\Delta, k_{\max}+0.5\Delta]$, all `928` `SVI-OK` slices (and all `969` `QTV` slices) satisfy $g(k) \ge -10^{-10}$, so $\partial^2 C^E / \partial K^2 \ge 0$ holds everywhere **inside** that finite window (`0` dense-grid convexity violations). However, when fitting 6–12 discrete equity strikes with steep skew, unconstrained wing slopes can violate monotonicity at either outer wing of $[k_{\min}-0.5\Delta, k_{\max}+0.5\Delta]$: (i) on the **left wing** (`133` `SVI-OK`, `2+3` `QTV`; e.g., `AAPL_2024-04-10_2024-05-10` with SVI $b = 1.0162, \rho = -0.9681$, dense-grid $\min g = +0.2348 > 0$), strongly negative $w'(k) < 0$ where $N(d_2) \approx 1$ pushes $e^{rT}\partial C^E/\partial K < -1$ ($-\Delta C^E/\Delta K > e^{-rT}$), and (ii) on the **right wing** (`50` `SVI-OK`, `5+3` `QTV`), steep positive $w'(k) > 0$ where $N(d_2)$ is small pushes $e^{rT}\partial C^E/\partial K > 0$ ($\Delta C^E > 10^{-12} S$). By the Fundamental Theorem of Calculus, having $e^{rT}\partial C^E/\partial K \notin [-1, 0]$ at a dense-grid wing edge while $\partial^2 C^E/\partial K^2 \ge 0$ inside the grid proves that **$g(k)$ turns negative (or violates Lee's linear wing bound, as $w(k) \sim c_2 k^2$ does for `QTV`) further out in the unseen extrapolated tail** outside $[k_{\min}-0.5\Delta, k_{\max}+0.5\Delta]$ (verified directly on `AAPL_2024-04-10_2024-05-10`, where $g(k)$ drops to $-1.185$ at $k = -0.941$). Because §3 item 5 restricts scoring strictly to interior held-out strikes inside $[k_{\min}, k_{\max}]$, no extrapolated wing is ever scored, and `OE-40` explicitly flags `smile_extrapolated = true` outside $[k_{\min}, k_{\max}]$.

---

## 4. Synthetic Gate Suite (`S1–S9`) & Diagnostic Plots (`23` PNGs)

- **Offline synthetic tests (`S1–S9`, `22/22` pytest tests passing in `python/tests/test_oe31_smile.py`):**
  - `S1` (flat $\sigma = 0.25$, 11 strikes, CRR $N=500$ quotes): `FLAT`, `QTV`, and `SVI` recover held-out IV within $\le 10^{-6}$ decimal vol (`10^{-4}` vol pts) with $b < 10^{-3}$.
  - `S2` (arbitrage-free skewed SVI truth $a=0.02, b=0.10, \rho=-0.5, m=0, \sigma=0.15, T=0.25$; verified $\min w = 0.03299$, $\min g = 0.2718$): Zeliade + Nelder–Mead recovers $w(k)$ within $\le 10^{-8}$ across $[k_{\min}, k_{\max}]$ with `SVI <= QTV <= FLAT`.
  - `S3` (`S2` + seeded $\pm 0.5$ vol-pt bands and $\pm 0.2$ vol-pt mid shifts): deterministic, all metrics finite.
  - `S4` (verified Gatheral–Jacquier 2014 / Axel Vogt Example 3.1 counterexample `(a,b,m,rho,sigma) = (-0.0410, 0.1331, 0.3586, 0.3060, 0.4153), T=1`): reproduces $\min w = 0.0116249 > 0$ and $\min g = -0.03286$ at $k \approx 0.879$, triggering both `butterfly_violation = True` and `ce_convex_viol >= 1`.
  - `S5` (crossing two-maturity total-variance slices): `calendar_violation = True` detected cleanly.
  - `S6` (`|P| = 5` thin chain): `status = "thin"`, `FLAT`-only fallback, `0` held-out comparison rows.
  - `S7` (`|P| in {7..20}`): exact hold-out arithmetic $n_{\text{holdout}} = \lfloor(|\mathcal{P}|-4)/3\rfloor$, $n_{\text{train}} \ge 6$, all 4 wing strikes retained in training.
  - `S8` (American CRR quote generation -> inversion -> de-Americanised `C^E` check): recovers $\sigma(K)$ within $\le 10^{-7}$ on all `reliable` legs with `0` observed `mid` or `robust` violations.
  - `S9` (determinism): bitwise-identical CSVs, JSON summaries, slice registries, and PNG plot bytes across two independent multi-worker runs.
- **Static diagnostic plots (`23` deterministic PNGs in `outputs/oe31/plots/`):** `14` first-feasible-slice plots (one per contributing stock: `AAPL, ABBV, AMD, COIN, JNJ, KO, MARA, MRK, MSFT, NVDA, PEP, PG, PLTR, TSLA`) plus `9` deduplicated worst held-out slices across `FLAT`, `QTV`, and `SVI` (`{NVDA, TSLA, PLTR, AMD, MARA}_2025-03-26_2025-04-25`, `{COIN, AMD}_2025-11-19_2025-12-19`, `{COIN, AMD}_2025-11-19_2026-01-02`), each showing bid–ask IV bars, filled training vs hollow-ringed held-out strikes, `×` excluded markers, solid in-range / dashed wing curves, and the lower $g(k)$ butterfly-density panel.

---

## 5. Limitations

1. **Single-expiry fits only (no joint term surface):** Cached chains have at most 2 expiries per ticker-date, so `OE-31` fits each `(ticker, date, expiry)` slice independently without cross-maturity SSVI/surface calendar constraints (`S5` tests calendar-arbitrage detection synthetically).
2. **EOD quotes of unknown timestamp & continuous $q$:** As documented in `OE-30`, the DoltHub cache lacks quote timestamps/sizes and uses trailing continuous dividend yield $q$; asynchronous EOD bid/ask snapshots and unmodeled discrete ex-dividend jumps contribute to the `40` `robust` observed quote violations and parity residuals.
3. **De-Americanised $C^E(K)$ convention:** Mapping American OTM CRR IVs into European BSM call prices is a standard single-slice diagnostic convention rather than directly traded European equity option quotes.
4. **Wing extrapolation hazard:** Raw SVI and quadratic total-variance curves fit to bounded training ranges $[k_{\min}, k_{\max}]$ can violate wing density/slope bounds outside the observed strike window (§3.2) and must not be extrapolated unflagged into far wings.

---

## 6. RC5 Solver-Hardening Note (2026-12-28)

Two carried-forward non-blocking reviewer notes in `python/qtlab_research/oe31_smile.py` were resolved in `RC5` (pure NumPy, zero external optimizer dependencies):

1. **Strict `_nelder_mead_2d` evaluation budget:** Rejects `max_evals <= 0` with `ValueError`, evaluates initial simplex vertices one by one up to `max_evals`, and guards every reflection, expansion, contraction, and shrink evaluation with `evals >= max_evals` so `actual_calls == reported_evals <= max_evals` holds strictly for all `max_evals >= 1`.
2. **`_zeliade_inner_solve` exact boundary optimality:** Uses closed-form `_opt_alpha(beta, gamma)` on all clamped faces and feasible triangle vertices `(0, 0)` and `(±SVI_RHO_CAP * g_v, g_v)`, and replaces the single-ray non-negativity step with a deterministic 65-point 1-D profile scan + golden-section refinement (`1e-13`) over `rho in [-SVI_RHO_CAP, +SVI_RHO_CAP]` for both the cone boundary (`alpha = -gamma * sqrt(1 - rho^2)`) and the general feasible ray. Verified by pure-NumPy KKT and boundary-case regression tests in `python/tests/test_oe31_smile.py`.
