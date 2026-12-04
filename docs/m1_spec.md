# Milestone 1 (M1) Shared Interface & Research Specification

- **Task ID:** `M1-SPEC`
- **Workstream:** `shared` (`options-pricing` + `trading-research`)
- **Status:** Proposed canonical interface specification (pending Lead acceptance of `PROP-M1-SPEC`)

---

## 1. Scope & Shared Architecture

Milestone 1 delivers a verified vertical slice across both workstreams:

1. **`options-pricing` (C++17):** A Black-Scholes-Merton (BSM) European option pricing library and standalone CLI binary (`bsm_pricer_cli`) outputting strict JSON on `stdout`.
2. **`trading-research` (Python):** A reproducible `SPY` daily market-data ingestion and historical volatility forecasting study comparing 20-day vs. 60-day trailing realised volatility against subsequent 20-day realised volatility over Jan 2022 – Dec 2025.
3. **Integrated Scenario Demo (`shared`):** A Python driver invoking `bsm_pricer_cli` as a subprocess with the last eligible forecast date's trailing 20-day and 60-day volatility estimates to price a hypothetical European call, compare exact repricing against the first-order Vega approximation, and quantify second-order Vomma convexity.

### Security & Repository Hygiene Boundaries
- Local Alpaca credentials live only in repository-root `.env` (gitignored) or process environment variables at runtime. Secrets must **never** be committed, logged, or echoed to stdout/stderr/reports.
- Raw downloaded market data (`data/raw/`) and generated run outputs (`outputs/`) must remain gitignored. *(Implementation note: `.gitignore` currently excludes `data/raw/`; M1 implementation must also add `outputs/` to `.gitignore`.)*
- Protected evaluation assets under `.workflow/memory/protected_eval/` remain strictly excluded from git and builder access.

---

## 2. C++17 Black-Scholes-Merton Pricer & CLI (`bsm_pricer_cli`)

### 2.1 CLI Invocation

```text
bsm_pricer_cli --type <call|put> --spot <S> --strike <K> --expiry <T> --rate <r> --dividend <q> --vol <sigma>
```

- **Required flags:** All seven flags are mandatory; flag order is arbitrary.
- **Units & types:**
  - `--type`: exact lowercase string `"call"` or `"put"`.
  - `--spot <S>`, `--strike <K>`: strictly positive finite real numbers.
  - `--expiry <T>`: non-negative finite real number in **years** (e.g., `1.0`, `30/365` passed as decimal `0.0821917808219178`).
  - `--rate <r>`, `--dividend <q>`: finite real numbers expressed as **continuously compounded annualised decimals** (e.g., `0.05` = 5%; negative and zero values are permitted).
  - `--vol <sigma>`: non-negative finite real number expressed as **annualised volatility in decimal form** (e.g., `0.2` = 20%).
- **Strict CLI parsing:** Reject missing required flags, duplicate flags, unknown flags, or malformed numeric tokens (including trailing non-numeric characters) with exit code `2` and error JSON.

### 2.2 Mathematical Specification (Interior Domain: $S > 0, K > 0, T > 0, \sigma > 0$)

Let $\Phi(x) = \tfrac{1}{2}\operatorname{erfc}\!\left(-x / \sqrt{2}\right)$ and $\phi(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2 / 2}$ denote the standard normal CDF and PDF, respectively.

$$d_1 = \frac{\ln(S / K) + \left(r - q + \tfrac{1}{2}\sigma^2\right)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

- **Option prices:**
  $$C = S e^{-qT}\Phi(d_1) - K e^{-rT}\Phi(d_2)$$
  $$P = K e^{-rT}\Phi(-d_2) - S e^{-qT}\Phi(-d_1)$$
  *(Satisfies put-call parity $C - P = S e^{-qT} - K e^{-rT}$.)*
- **First- and second-order Greeks:**
  - **Delta:**
    $$\Delta_{\text{call}} = e^{-qT}\Phi(d_1), \qquad \Delta_{\text{put}} = e^{-qT}\left(\Phi(d_1) - 1\right) = -e^{-qT}\Phi(-d_1)$$
  - **Gamma (call and put identical):**
    $$\Gamma = \frac{e^{-qT}\phi(d_1)}{S\sigma\sqrt{T}}$$
  - **Vega (per 1 percentage-point / $+0.01$ volatility increase, call and put identical):**
    $$\text{Vega}_{1\text{pt}} = 0.01 \cdot S e^{-qT}\sqrt{T}\phi(d_1)$$
    The output JSON MUST explicitly tag this convention via `"vega_unit": "per_0.01_vol"`.

### 2.3 JSON Output Contract (`stdout`, Exit Code `0`)

On valid inputs, `bsm_pricer_cli` exits with code `0` and writes exactly one valid JSON object to `stdout` (no extra banner or debug output on `stdout`).

**Reference golden test vector** (`--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2`):

```json
{"ok":true,"inputs":{"type":"call","spot":100.0,"strike":100.0,"expiry":1.0,"rate":0.05,"dividend":0.0,"vol":0.2},"price":10.450583572185565,"delta":0.6368306511756191,"gamma":0.018762017345846895,"vega":0.3752403469169379,"vega_unit":"per_0.01_vol","warnings":[]}
```

**Schema rules:**
- `ok`: boolean `true`.
- `inputs`: object echoing parsed values (`type`, `spot`, `strike`, `expiry`, `rate`, `dividend`, `vol`).
- `price`: always a finite JSON number (never `NaN`/`Infinity`).
- `delta`, `gamma`, `vega`: finite JSON numbers, or JSON `null` strictly at defined payoff kinks (§2.5: at `T == 0, S == K`, `delta` and `gamma` are `null` while `vega` stays `0.0`; at the `sigma == 0, T > 0` discounted-forward kink, `delta`, `gamma`, and `vega` are all `null`).
- `vega_unit`: exact string `"per_0.01_vol"`.
- `warnings`: JSON array of human-readable strings (`[]` when no boundary warning applies).
- Floating-point numbers should serialize with full double-precision accuracy (e.g., 17 significant digits or shortest IEEE-754 round-trip representation).

### 2.4 Domain Validation & Error Handling

- **Invalid inputs:**
  - Any numeric input (`S`, `K`, `T`, `r`, `q`, `sigma`) is `NaN`, `+Inf`, or `-Inf`.
  - `S <= 0` or `K <= 0`.
  - `T < 0` or `sigma < 0`.
  - `type` is not `"call"` or `"put"`.
- **C++ library contract:** Throw `std::invalid_argument` with a clear diagnostic message.
- **CLI contract:** Catch argument/parse/domain errors, write valid JSON to `stdout`:
  ```json
  {"ok":false,"error":"<descriptive error message>"}
  ```
  and exit with status code **`2`**.

### 2.5 Exact Boundary Semantics

#### Case A: At Expiry (`T == 0`, for any finite `sigma >= 0`)
- `price`: intrinsic value — $\max(S - K, 0)$ for call; $\max(K - S, 0)$ for put.
- `vega`: `0.0`.
- Strict moneyness ($S \ne K$):
  - If $S > K$: call `delta = 1.0`, put `delta = 0.0`, `gamma = 0.0`, `warnings = []`.
  - If $S < K$: call `delta = 0.0`, put `delta = -1.0`, `gamma = 0.0`, `warnings = []`.
- At-the-money kink ($S == K$):
  - `delta = null`, `gamma = null`, `vega = 0.0`.
  - `warnings` MUST contain a non-empty descriptive warning explaining that `delta` and `gamma` are undefined at the `T == 0, S == K` payoff kink.

#### Case B: Zero Volatility Before Expiry (`sigma == 0` and `T > 0`)
Define discounted spot and discounted strike:

$$F_{\text{disc}} = S e^{-qT}, \qquad K_{\text{disc}} = K e^{-rT}$$

- `price`: discounted deterministic payoff — $\max(F_{\text{disc}} - K_{\text{disc}}, 0)$ for call; $\max(K_{\text{disc}} - F_{\text{disc}}, 0)$ for put.
- Let the kink tolerance be:
  $$\left|F_{\text{disc}} - K_{\text{disc}}\right| \le 10^{-14} \cdot \max(F_{\text{disc}}, K_{\text{disc}})$$
- Outside the kink tolerance:
  - If $F_{\text{disc}} > K_{\text{disc}}$: call `delta = exp(-qT)`, put `delta = 0.0`, `gamma = 0.0`, `vega = 0.0`, `warnings = []`.
  - If $F_{\text{disc}} < K_{\text{disc}}$: call `delta = 0.0`, put `delta = -exp(-qT)`, `gamma = 0.0`, `vega = 0.0`, `warnings = []`.
- Within the kink tolerance ($\left|F_{\text{disc}} - K_{\text{disc}}\right| \le 10^{-14} \cdot \max(F_{\text{disc}}, K_{\text{disc}})$):
  - `delta = null`, `gamma = null`, `vega = null` (as $\sigma \to 0^+$ at $F_{\text{disc}} = K_{\text{disc}}$ with $T > 0$, the right-hand vega limit is nonzero: $0.01 \cdot S e^{-qT}\sqrt{T / (2\pi)}$ per $+0.01$ vol, so a two-sided derivative does not exist).
  - `warnings` MUST contain a non-empty descriptive warning explaining that `delta`, `gamma`, and `vega` are undefined at the `sigma == 0, T > 0` discounted-forward payoff kink.

*(Note: When both `T == 0` and `sigma == 0`, Case A applies: `vega = 0.0` is well-defined because $\sqrt{T} = 0$, while `delta` and `gamma` are `null` when $S == K$.)*

---

## 3. SPY Historical Volatility Research Specification (`trading-research`)

### 3.1 Market Data Acquisition & Provenance
- **Source:** Alpaca Market Data REST API v2 daily bars (`1Day`) for symbol `SPY`.
- **Corporate action adjustment:** `adjustment=all` (adjusted for splits and dividends).
- **Feed policy:** Request `feed=sip` first. If the API returns HTTP `403` or an entitlement/subscription-limit error, fall back automatically to `feed=iex` and log the fallback explicitly.
- **Fetch date window:** `2021-09-01` through `2026-02-28` (inclusive).
  - Pre-buffer (`2021-09-01` – `2021-12-31`) provides $\ge 60$ trailing daily returns before the first forecast date (`2022-01-31`).
  - Post-buffer (`2026-01-01` – `2026-02-28`) provides $\ge 20$ subsequent daily returns after the last forecast date (`2025-12-31`).
- **Required provenance record** (written to run metadata JSON and summary report):
  - Actual `feed` used (`sip`, `iex`, or `offline_fixture`).
  - `adjustment` parameter (`all`).
  - Timestamp convention (Alpaca bar UTC timestamp and mapping to US/Eastern trading session date).
  - Fetch timestamp (UTC), observed `min_date` and `max_date`, total session count, duplicate/non-positive close checks, and any missing expected US equity trading sessions.
- **Caching & output directories:** Save raw downloaded bars under `data/raw/` and generated tables/charts/reports under `outputs/` (both gitignored).
- **Offline fixture fallback:** If live Alpaca fetch is blocked (e.g., no network or missing credentials in CI/sandbox), provide an explicit offline fixture mode that loads a deterministic local fixture and clearly labels all outputs with `source = "offline_fixture"` so offline runs are never confused with live Alpaca results.

### 3.2 Chronological Return, Estimator & Target Conventions
Let trading sessions be sorted strictly ascending $t_0 < t_1 < \dots < t_{M-1}$ with validated adjusted closes $C_{t_i} > 0$.

1. **Daily log returns** ($i = 1, \dots, M-1$):
   $$r_i = \ln\!\left(\frac{C_{t_i}}{C_{t_{i-1}}}\right)$$
2. **Forecast dates:** The **last trading session of each calendar month from January 2022 through December 2025** (48 monthly dates). Each forecast at date $t_k$ is formed strictly **after market close** on $t_k$.
3. **Trailing volatility estimates** for window $W \in \{20, 60\}$ at forecast date index $k$:
   - Uses strictly the $W$ trailing log returns ending on $t_k$: $\{r_{k-W+1}, \dots, r_k\}$.
   - Sample standard deviation (`ddof=1`) annualised by $\sqrt{252}$:
     $$\hat{\sigma}_{W}(t_k) = \sqrt{252} \cdot \sqrt{\frac{1}{W - 1}\sum_{j=k-W+1}^{k}\left(r_j - \bar{r}_{W,k}\right)^2}$$
4. **Subsequent 20-day realised volatility target** at forecast date index $k$:
   - Uses strictly the next 20 daily log returns after $t_k$: $\{r_{k+1}, \dots, r_{k+20}\}$, where the first target return is $r_{k+1} = \ln(C_{t_{k+1}} / C_{t_k})$ (from forecast-date close to the next session close).
   - Sample standard deviation (`ddof=1`) annualised by $\sqrt{252}$:
     $$\sigma_{\text{real}}(t_k) = \sqrt{252} \cdot \sqrt{\frac{1}{19}\sum_{j=k+1}^{k+20}\left(r_j - \bar{r}_{\text{fwd},k}\right)^2}$$
5. **Paired eligibility:** Both $\hat{\sigma}_{20}$ and $\hat{\sigma}_{60}$ MUST be evaluated on the **exact same set of eligible forecast dates** $\mathcal{E}$ (requiring $k \ge 60$ and $k + 20 \le M - 1$, yielding $N_{\text{eligible}} = 48$ on a complete 2021-09-01..2026-02-28 series). Any excluded date must be logged with its exact cause.

### 3.3 Evaluation Metric & Required Outputs
- **Primary metric:** Mean Absolute Error (MAE) in **annualised volatility percentage points**:
  $$\text{MAE}_{W} = \frac{1}{N_{\text{eligible}}}\sum_{k \in \mathcal{E}} 100 \cdot \left|\hat{\sigma}_{W}(t_k) - \sigma_{\text{real}}(t_k)\right|$$
- **Required output artifacts** (under `outputs/`):
  1. **CSV table:** Per-month rows with `forecast_date`, `sigma_hat_20d`, `sigma_hat_60d`, `sigma_real_20d`, `abs_err_20d_pct_pts`, `abs_err_60d_pct_pts`, `eligible`, and `exclusion_reason`.
  2. **Summary report / JSON:** Provenance metadata, `N_eligible`, exclusions list, overall `MAE_20d` and `MAE_60d` (in percentage points) plus their difference, **annual subperiod MAE breakdown** (`2022`, `2023`, `2024`, `2025`), and an explicit statistical/economic interpretation noting whether the difference is small or effectively null given $N \le 48$ monthly observations and regime shifts across years.
  3. **Chart (PNG):** Time-series visual comparing trailing 20-day, trailing 60-day, and subsequent 20-day realised annualised volatility (in %) across the 2022–2025 evaluation dates.

---

## 4. Integrated Volatility Scenario Demo (`shared`)

### 4.1 Scenario Specification
- **Evaluation date:** Last eligible forecast date (`2025-12-31` on the full SPY series).
- **Hypothetical contract:** European call option with:
  - `type = "call"`
  - `spot = 100.0`
  - `strike = 100.0`
  - `expiry = 30 / 365` ($\approx 0.0821917808219178$ years)
  - `rate = 0.04`
  - `dividend = 0.0`
- **Inputs to `bsm_pricer_cli`:** Run the compiled C++17 `bsm_pricer_cli` binary via Python subprocess for both ex-ante volatility estimates on `2025-12-31`:
  1. Baseline scenario: $\sigma = \hat{\sigma}_{60}(t_{\text{last}})$
  2. Comparison scenario: $\sigma = \hat{\sigma}_{20}(t_{\text{last}})$

### 4.2 Labelling & Anti-Lookahead Separation
- All prices and Greeks computed in this demo MUST be explicitly labelled as **Theoretical Scenario Values** (hypothetical ATM contract priced under historical volatility inputs — not market option quotes or implied volatilities).
- Any option value computed using the subsequent 20-day realised volatility $\sigma_{\text{real}}(t_{\text{last}})$ MUST be placed in a clearly separated **Retrospective Evaluation** section marked as post-hoc information unavailable on `2025-12-31`.

### 4.3 First-Order Vega Approximation vs. Exact Repricing & Vomma Convexity
Using $\hat{\sigma}_{60}$ as the base volatility and $\Delta\sigma_{\text{pct}} = 100 \cdot (\hat{\sigma}_{20} - \hat{\sigma}_{60})$ (in volatility percentage points):
- **Exact repricing change:**
  $$\Delta C_{\text{exact}} = C(\hat{\sigma}_{20}) - C(\hat{\sigma}_{60})$$
- **First-order Vega approximation:**
  $$\Delta C_{\text{vega}} = \text{Vega}_{1\text{pt}}(\hat{\sigma}_{60}) \cdot \Delta\sigma_{\text{pct}}$$
- **Convexity residual & Vomma explanation:**
  - Report $\text{Residual} = \Delta C_{\text{exact}} - \Delta C_{\text{vega}}$ alongside the second-order Taylor term $\tfrac{1}{2}\,\text{Vomma}\cdot(\hat{\sigma}_{20} - \hat{\sigma}_{60})^2$, where:
    $$\text{Vomma} = \frac{\partial^2 C}{\partial \sigma^2} = \text{Vega}_{\text{raw}} \cdot \frac{d_1 d_2}{\sigma}, \qquad \text{Vega}_{\text{raw}} = 100 \cdot \text{Vega}_{1\text{pt}}$$
  - For this short-dated ATM call ($S = K = 100, q = 0, r = 0.04, T = 30/365$), $d_1 d_2 = \frac{(r^2 - \frac{1}{4}\sigma^4)T}{\sigma^2}$ is close to zero (small positive when $\sigma < \sqrt{2r} \approx 28.28\%$, small negative when $\sigma > 28.28\%$). Consequently, $C(\sigma)$ is nearly linear in $\sigma$ at the money, so $\Delta C_{\text{vega}}$ closely approximates $\Delta C_{\text{exact}}$ with a small Vomma-driven convexity residual (in contrast to deep OTM/ITM strikes where $d_1 d_2 \gg 0$ produces substantial positive Vomma convexity).

---

## 5. Verified Facts vs. Hypotheses, Assumptions & Alternatives

### Verified Facts (in this specification)
- The golden BSM reference vector (`S=100, K=100, T=1, r=0.05, q=0, sigma=0.2`, call) evaluates analytically to `price=10.450583572185565`, `delta=0.6368306511756191`, `gamma=0.018762017345846895`, `vega=0.3752403469169379` (`per_0.01_vol`).
- `.gitignore` currently excludes `.env` and `data/raw/`, and does not yet list `outputs/` (verified from `.gitignore`).

### Research Hypotheses (to be tested empirically in M1)
- *Hypothesis H1:* Over Jan 2022 – Dec 2025 on `SPY`, 20-day vs. 60-day trailing historical volatility may show differing MAE against subsequent 20-day realised volatility depending on volatility-clustering vs. estimation-noise trade-offs across regimes; any observed difference may be modest or statistically indistinguishable from zero on $N = 48$ monthly points.

### Key Assumptions & Scope Boundaries
- BSM assumes constant volatility, constant continuous rates $r$ and $q$, frictionless trading, and lognormal underlying dynamics (appropriate as a baseline analytical engine; volatility smiles and early exercise belong to later milestones).
- Annualisation uses a fixed 252 trading-day convention for volatility estimation and `30/365` calendar-year fraction for the hypothetical 30-day option demo.
- Forecast formation occurs after close on the last trading session of each month; no intraday timing or execution slippage is modelled in M1.

### Alternatives Considered & Trade-Offs
| Design Choice | Chosen for M1 | Alternative Considered | Rationale |
| :--- | :--- | :--- | :--- |
| C++ ↔ Python boundary | Subprocess CLI (`bsm_pricer_cli`) + JSON stdout | `pybind11` / `ctypes` shared library | Zero ABI/compiler-binding friction on Windows; trivially testable in isolation and language-agnostic. |
| Vega scaling | `per_0.01_vol` (+1 vol point) | Raw `per_1.00_vol` | Matches trading desk convention and avoids 100× interpretation errors when paired with percentage-point vol changes. |
| Historical vol estimator | Sample std (`ddof=1`) of daily log returns $\times \sqrt{252}$ | Zero-mean RMS or OHLC range (Parkinson/Garman-Klass) | Standard textbook baseline; clean comparability before adding EWMA or range estimators in backlog. |
| Evaluation cadence | Monthly (month-end, 48 dates) | Daily overlapping 20-day windows | Nearly non-overlapping 20-trading-day horizons (~21 trading days/month), reducing severe serial autocorrelation in MAE summaries. |
| Market data feed | Alpaca `sip` with explicit fallback to `iex` | Hard-fail on SIP 403 | Keeps pipeline usable on free/paper Alpaca tiers while recording exact feed provenance. |

---

## 6. Acceptance Criteria

### A. C++17 `bsm_pricer_cli` (`options-pricing`)
1. Clean C++17 build (CMake or documented build command) producing library + `bsm_pricer_cli` executable and automated unit/CLI test suite.
2. Golden reference case matches `price`, `delta`, `gamma`, and `vega` within `1e-12` absolute tolerance and matches exact JSON schema (`ok`, `inputs`, `vega_unit: "per_0.01_vol"`, `warnings: []`).
3. Put-call parity ($C - P = S e^{-qT} - K e^{-rT}$) and finite-difference Greek checks (Delta, Gamma, Vega) pass across diverse ITM/ATM/OTM, positive/negative $r$, and $q > 0$ cases.
4. Boundary cases pass exact rules for `T == 0` ($S > K$, $S < K$, and $S == K$ with `delta = null`, `gamma = null`, `vega = 0.0` + non-empty `warnings`) and `sigma == 0, T > 0` ($F_{\text{disc}} > K_{\text{disc}}$, $F_{\text{disc}} < K_{\text{disc}}$ with `vega = 0.0`, and within $10^{-14}\max(F_{\text{disc}}, K_{\text{disc}})$ kink tolerance returning `delta = null`, `gamma = null`, `vega = null` + non-empty `warnings`).
5. Invalid inputs (`NaN`, `Inf`, `S<=0`, `K<=0`, `T<0`, `sigma<0`, bad `--type`, missing/malformed args) throw `std::invalid_argument` in C++ and exit `2` with valid `{"ok":false,"error":"..."}` JSON in CLI.

### B. SPY Volatility Pipeline & Integrated Demo (`trading-research` & `shared`)
1. `.gitignore` excludes `.env`, `data/raw/`, and `outputs/`; no secrets or raw data committed or printed.
2. Live Alpaca v2 client requests `SPY` `1Day` bars (`adjustment=all`, `2021-09-01`..`2026-02-28`), attempts `feed=sip` with documented `feed=iex` fallback on 403/entitlement limit, and records full provenance metadata; offline fixture fallback works cleanly and labels provenance explicitly.
3. Unit tests verify strict no-lookahead slicing (exact trailing $W \in \{20, 60\}$ returns up to $t_k$; forward 20 returns starting at $r_{k+1} = \ln(C_{t_{k+1}}/C_{t_k})$), `ddof=1` annualised by $\sqrt{252}$, identical paired eligible date set, and MAE calculation in annualised percentage points.
4. Outputs include per-date CSV, summary report/JSON (with `N_eligible`, exclusions, overall MAE, annual 2022–2025 MAE breakdown, and balanced null/small-difference interpretation), and time-series PNG chart.
5. Integrated demo invokes compiled `bsm_pricer_cli` via subprocess on the last eligible forecast date (`2025-12-31`) for `S=K=100, T=30/365, r=0.04, q=0`, labels outputs **Theoretical Scenario Values**, segregates any $\sigma_{\text{real}}$ comparison under **Retrospective Evaluation**, and verifies exact $\Delta C$ vs. `vega_1pt * delta_vol_pct` with Vomma convexity explanation.

---

## 7. Feasibility Risks & Open Notes
- **`.gitignore` gap:** `outputs/` is not yet listed in `.gitignore` and must be added before writing generated reports/charts.
- **SIP vs. IEX bar differences:** If the runtime Alpaca subscription triggers fallback from `sip` to `iex`, IEX-only closing prints can differ marginally from consolidated SIP closes; provenance logging makes this transparent and auditable.
- **Sample-size power:** With $N = 48$ monthly forecast points (2022–2025), small MAE differences between 20-day and 60-day estimators may be dominated by a handful of volatility spikes; reporting annual subperiods prevents over-interpreting aggregate noise.
- **Offline/sandbox execution:** In sandboxed environments without outbound network access, automated test suites must pass using the offline fixture while live Alpaca ingestion runs in an authorized network-enabled execution step.
