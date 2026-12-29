# OE-80 Frozen Pre-Analysis Specification: Multi-Expiry Arbitrage-Free Call Surface, LP/QP Calibration & Uncertainty Bounds, and Stressed Portfolio Integration

- **Task:** `OE-80-SPEC` (parent `OE-80-001`). **Workstream:** `options-pricing`
- **Base:** `83969e3fbd9a74a35d1010ae66875145a13482da` (`main` + `OE-70`), branch `options-pricing/OE-80-multi-expiry-surface-and-stress`
- **Extends:** `docs/oe40_spec.md` & `docs/oe70_spec.md` (opt-in `oe40.book.v3` surface consumer + `INV-7..9`, while keeping all `v1`/`v2` flat and single-expiry smile books **100% bitwise unchanged**).
- **Unchanged Engines & Dependencies:** C++17 `bsm_pricer_cli --batch-stdin` (`cpp/` untouched), `python/qtlab_research/oe31_smile.py` untouched (read-only import for the unconstrained baseline only), pure `numpy` + Python stdlib + `pandas` (zero `scipy`, zero `cvxpy`).
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-28
- **Status:** **Proposed frozen pre-analysis specification**, paired with shared-memory proposal `PROP-OE80-SPEC`.
- **Freeze statement:** Every mathematical model equation, rejection rule, solver status contract, literature qualification criterion, `oe40.book.v3` consumer invariant (`INV-7..9`), `DEV`/`VAL` random seed, 6-family benchmark design, tolerance, retention rule, and mutation trap below is frozen prior to benchmark execution. All synthetic bundles and tests run offline with zero credentials or network calls.

---

## 1. Lineage Audit (`OE-10 -> OE-30 -> OE-31 -> OE-70 -> OE-80`)

### 1.1 Trace of Prior Milestones and Carried-Over Controls

| Milestone | Scope & Artifact Lineage | Verified Facts & Disclosed Limits Carried Forward |
| :- | :- | :- |
| **`OE-10`** (`docs/oe10_spec.md`) | Opt-in `oe10.v1` American IV identifiability diagnostics (`reliable`, `weak`, `unidentified`, `failed`) on unchanged M2A CRR $N=500$ + Brent solver. | `0/1,416` false accepts vs `23` for legacy vega gate (`H-OE10` supported); `2,269/2,269` historical M2A legs `reliable`. **Preserved untuned disclosures:** `T5` overall false-alarm rate `27.79% > 10%` (`0/445` near-ATM; `79.6%` are `weak` with intervals) and `T8` quote-noise blind spot (`36/2,882 = 1.25%` American, worst `0.1212` on `K=115` put). |
| **`OE-30`** (`docs/oe30_spec.md`, `docs/oe60_release_report.md`) | 14-stock equity chain eligibility ledger (`MSTR` `no_data`; unknown `quote_size` & `last_quote_time`; zero vendor IV/Greeks leakage). | Exact row conservation `63,362 = 45,185 retained + 18,177 excluded`; `45,062 reliable`, `123 weak`, `421 BELOW/AT_LOWER_BOUND`, `0 unidentified`; `1,629` slices = `969 feasible / 535 thin / 125 empty` (at most 2 expiries per ticker-date). |
| **`OE-31`** (`docs/oe31_spec.md`, `docs/oe31_note.md`) | **Strictly single-expiry** smile fits (`FLAT`, `QTV`, `SVI`) on paired OTM American IVs mapped to de-Americanised $C^E(K)$ for static arbitrage checks; `dates_previously_inspected = true`. | `H-OE31-1` supported (`QTV - FLAT = -5.328 bps`, $p = 10^{-4}$, `0/969` QTV butterfly failures); matched `SVI - QTV = +0.035 bps` ($p = 0.612$, null; `RC5` pure-NumPy hardening recovered `MSFT_2025-05-21_2025-06-20`). Observed (`422` mid / `40` robust) vs fitted (`QTV=10`, `SVI=222 + 2 = 224` affected) violations strictly separated. No multi-expiry surface fitting. |
| **`OE-70`** (`docs/oe70_spec.md`, `docs/oe40_spec.md` §11) | Durable immutable binding of **independent single-expiry** OE-31 slices inside `oe40_risk.py` (`BoundSmileSlice`, canonical SHA-256, `MappingProxyType`, `oe40.book.v2`, `SmileBindingMismatchError`, no-clamping raw $w(k)$ evaluation, `scenario_positions`, `INV-6`). | Eliminated silent `sticky_moneyness` -> `sticky_strike` drift (`-$31.05` on RC6 probe), discarded extrapolation flags, and unvalidated cross-underlying/maturity bindings. Multiple expiries may coexist in one book, but **zero calendar constraints or cross-maturity interpolation** exist in `OE-70`. |

### 1.2 Independent Single-Expiry Slices (`OE-31`/`OE-70`) vs. Multi-Expiry Surface (`OE-80`)

| Dimension | `OE-31` / `OE-70` (Single-Expiry Slices) | `OE-80` (Multi-Expiry Arbitrage-Free Surface) |
| :- | :- | :- |
| **Mathematical object** | Independent per-expiry total-variance curves $w_m(k)$ (`FLAT`, `QTV`, `SVI`) with no cross-maturity coupling. | Joint normalized European call surface $c(x, T)$ over a common normalized-strike mesh $\mathcal{X} \times \mathcal{T}$ satisfying simultaneous bound, vertical-spread, butterfly, and calendar-spread inequalities. |
| **Carries over unchanged** | `oe10.v1` IV identifiability taxonomy; `oe31_smile.py` untouched; `oe40.book.v1`/`v2` flat & smile behavior **100% bitwise identical**; `INV-1..6`; immutable SHA-256 snapshots; zero silent variance clamping; zero `scipy`. | Same C++ `bsm_pricer_cli` binary; same pre-pricer binding verification ethos; same strict separation of priceable vs unpriceable states and exact repricing vs Taylor approximations. |
| **New claims in `OE-80`** | *(None — single-expiry only)* | (1) Exact Stage 1 joint static-arbitrage feasibility certification with localized witnesses & Farkas certificates; (2) opt-in Stage 2 minimum-relaxation repair + strictly convex QP smoothness; (3) proven global cell-preserving bilinear $(x, \sqrt{T})$ and $(x, T)$ interpolation on $[0, x_N] \times [T_1, T_M]$; (4) tight per-query and shared-variable book-level LP uncertainty intervals; (5) `oe40.book.v3` (`BoundSurface`, `price_only` vs `oe10.v1` IV separation, zero-silent-repair stressed-surface audit, `INV-7..9`). |
| **Assumptions that would invalidate `OE-80` claims** | N/A | **American early exercise** (put–call parity becomes an inequality and fixed-$x$ European calendar ordering does not hold for raw American calls/puts); **discrete cash dividends** (jump discontinuities in forward $F(T)$ break continuous-carry monotonicity); **unadjusted stock splits**; **stochastic interest rates/dividends**; **asynchronous bid/ask timestamps**; **extrapolation outside $[x_1, x_N] \times [T_1, T_M]$** (finite-domain tail truncation). |

---

## 2. Section A — Mathematical Reference Model

### 2.1 Normalized European Call Representation and Domain Contracts

Fix a single underlying `ticker` and a single strict ISO `YYYY-MM-DD` valuation date `valuation_date` (`day_count = "ACT/365"`, `exercise = "european"`, `dividend_model = "continuous_yield"`, `split_basis_status in {"verified", "verified_raw_basis"}`). For each strictly ordered expiry $0 < T_1 < T_2 < \dots < T_M$ with $T_m = (\text{expiry\_date}_m - \text{valuation\_date}).\text{days} / 365.0$:

- **Deterministic continuous carry:** discount factor $D(T_m) = e^{-r(T_m) T_m} > 0$ and forward price $F(T_m) = S_0 e^{(r(T_m) - q(T_m)) T_m} > 0$, where $S_0 > 0$ is spot and $r(T_m), q(T_m) \in \mathbb{R}$ are finite annualized continuously compounded decimals.
- **Units:** raw option prices (`bid`, `ask`, `price_usd`) are in `currency` (`USD`); implied volatilities are annualized decimals; `T_years` is in ACT/365 years.
- **Forward-normalized coordinates:** define normalized strike (forward moneyness) and normalized European call price:
  $$x := \frac{K}{F(T)} > 0, \qquad c(x, T) := \frac{C^E(K, T)}{D(T) F(T)} = \mathbb{E}^{\mathbb{Q}_T}\!\left[(M_T - x)^+\right],$$
  where $M_T := S_T / F(T)$ satisfies $M_T \ge 0$ and $\mathbb{E}^{\mathbb{Q}}[M_T] = 1$. Under deterministic interest rates and continuous dividend yields, $(M_T)_{T \ge 0}$ is a non-negative martingale. By Jensen's inequality applied to the convex payoff $y \mapsto (y - x)^+$ (Carr & Madan 2005; Davis & Hobson 2007), for any fixed $x \ge 0$ and $0 < T_1 < T_2$:
  $$c(x, T_2) = \mathbb{E}\!\left[(M_{T_2} - x)^+\right] \ge \mathbb{E}\!\left[\left(\mathbb{E}[M_{T_2} \mid \mathcal{F}_{T_1}] - x\right)^+\right] = \mathbb{E}\!\left[(M_{T_1} - x)^+\right] = c(x, T_1).$$
- **Why fixed-$x$ comparison is valid while raw-strike $K$ is misleading (in BOTH directions):**
  - Comparing raw $C^E(K, T_2)$ vs. $C^E(K, T_1)$ at fixed $K$ confounds volatility accrual with the deterministic drift of $D(T)F(T) = S_0 e^{-q T}$ and $F(T) = S_0 e^{(r-q)T}$:
    1. When $q > r$ (decaying forward $F(T_2) < F(T_1)$), a completely arbitrage-free flat-vol BSM surface can have $C^E(K, T_2) < C^E(K, T_1)$ (**false calendar alarm**; Hand Check 4a).
    2. When $r > q$ (growing forward $F(T_2) > F(T_1)$), a genuinely calendar-arbitrageable surface with falling total variance $w(T_2) < w(T_1)$ can still have $C^E(K, T_2) > C^E(K, T_1)$ (**hidden true calendar arbitrage**; Hand Check 4b).
  - Fixed-$x$ normalized comparison $c(x, T_2) \ge c(x, T_1)$ removes carry drift exactly and isolates true convex-order martingale monotonicity.

### 2.2 Put–Call Parity with Bid/Ask Direction Preserved

For European options sharing $(T, K, D(T), F(T))$ under continuous carry, put–call parity reads
$$C^E(K, T) - P^E(K, T) = D(T)\big(F(T) - K\big) \iff c(x, T) - p(x, T) = 1 - x, \qquad p(x, T) := \frac{P^E(K, T)}{D(T) F(T)}.$$
Because $p \mapsto p + 1 - x$ is strictly increasing with slope $+1$, converting a put bid–ask quote $[P_{\text{bid}}, P_{\text{ask}}]$ into an equivalent normalized call bid–ask interval **preserves bid/ask direction**:
$$c_{\text{bid}} = \frac{P_{\text{bid}}}{D(T) F(T)} + 1 - x, \qquad c_{\text{ask}} = \frac{P_{\text{ask}}}{D(T) F(T)} + 1 - x.$$
When both a call and a put are quoted at the same $(T, x)$, any arbitrage-free normalized call $c(x, T)$ must lie in the intersection $[\max(c_{\text{bid}}^C, c_{\text{bid}}^P), \min(c_{\text{ask}}^C, c_{\text{ask}}^P)]$. If $\max(c_{\text{bid}}^C, c_{\text{bid}}^P) > \min(c_{\text{ask}}^C, c_{\text{ask}}^P) + \text{tol}_{\text{parity}}$ (`parity_tol = 1e-11`), the quotes contain a direct put–call parity arbitrage and are rejected/witnessed as `parity_conflict`.

### 2.3 Canonical Quote Bundle Schema and Explicit Rejections

`oe80_validator.py` and `oe80_surface.py` share the canonical JSON bundle schema:
- Top-level: `surface_id`, `ticker`, `valuation_date` (strict ISO `YYYY-MM-DD`), `currency`, `spot > 0`, `day_count = "ACT/365"`, `exercise = "european"`, `dividend_model = "continuous_yield"`, `split_basis_status in {"verified", "verified_raw_basis"}`, `expiries` (strictly ascending `T_years > 0` with `expiry_date > valuation_date`, `rate`, `dividend`, `D = exp(-r T) > 0`, `F = S exp((r-q)T) > 0`), and `quotes` (`quote_id`, `expiry_date`, `option_type in {"call", "put"}`, `exercise`, `strike > 0`, finite `bid >= 0`, finite `ask >= bid`, plus optional per-quote metadata fields checked against bundle metadata).

**Explicit rejections (never silently approximated or coerced):**

| Rejection Code | Trigger Condition |
| :- | :- |
| `unsupported_exercise` | Bundle or any quote specifies `exercise != "european"` (e.g., `"american"`). |
| `discrete_dividend_rejected` | `dividend_model != "continuous_yield"` or non-empty `cash_dividends` present — **never** silently converted to continuous yield $q$. |
| `unknown_split_basis` | `split_basis_status` missing or not in `{"verified", "verified_raw_basis"}` (e.g., `"unknown"`, `"unadjusted"`). |
| `mixed_ticker` | Any quote overrides `ticker != bundle["ticker"]`. |
| `mixed_date` | Any quote overrides `valuation_date != bundle["valuation_date"]` or references an `expiry_date` absent from `expiries` / not `> valuation_date`. |
| `invalid_domain` | Non-positive `spot`, `strike`, `T_years`, `D`, `F`, bad ISO date, non-monotone `expiries`, ACT/365 or $D/F$ inconsistency, or unknown `option_type`. |
| `non_finite` | Any `NaN`, `+Inf`, or `-Inf` numeric input. |
| `crossed_quotes` | Any quote with `bid > ask` (or negative `bid`/`ask`). |
| `parity_conflict` | Call and put quotes at the same `(expiry_date, x)` have empty normalized-call intersection beyond `parity_tol = 1e-11`. |
| `sub_intrinsic_or_super_upper` | Normalized call ask lies below intrinsic $(1 - x)^+ - 10^{-11}$, or normalized call bid exceeds upper bound $1 + 10^{-11}$. |
| `thin_expiry` | Any expiry has fewer than `min_strikes_per_expiry = 3` distinct normalized strikes. |

### 2.4 Common Strike Mesh, Affine Operator $E$, and Exact Static No-Arbitrage System

1. **Common normalized-strike mesh $\mathcal{X} = \{x_1 < x_2 < \dots < x_N\}$:**
   - Collect all unique normalized strikes $x_q = K_q / F(T_q)$ across all expiries (sorted ascending, order-invariant).
   - Merge neighboring strikes strictly closer than `dx_min = 0.005` while preserving: (i) global endpoints $\min_q x_q$ and $\max_q x_q$, (ii) per-expiry endpoints whenever $\ge \Delta x_{\min}$ from existing knots, and (iii) the ATM forward point $x = 1.0$ whenever $x_1 < 1.0 < x_N$ and its insertion respects $\Delta x_{\min}$ (or snaps an existing cluster containing $1.0$).
   - **Affine quote interpolation operator $E$:** Every raw normalized quote $q$ at `(m, x_q)` has unique bracketing knots $x_j \le x_q \le x_{j+1}$ (with exact knot weight $1$ if $x_q = x_j$). Define $\theta_q = \frac{x_q - x_j}{x_{j+1} - x_j} \in [0, 1]$ and $(E c)_q := (1 - \theta_q) c_{m,j} + \theta_q c_{m,j+1}$. Every quote (including duplicates at the same `(m, x_q)`) receives its own row in $E$; calibration is invariant to input quote ordering.
2. **Exact linear static no-arbitrage inequalities $A_{\text{arb}} c \le b_{\text{arb}}$:**
   - Introduce the fixed **left anchor** $(x_0, c_{m,0}) := (0, 1.0)$ for every $m = 1, \dots, M$, representing $c(0, T) = \mathbb{E}[M_T] = 1$.
   - Define secant slopes $s_{m,0} := \frac{c_{m,1} - 1}{x_1}$ and $s_{m,j} := \frac{c_{m,j+1} - c_{m,j}}{x_{j+1} - x_j}$ for $j = 1, \dots, N-1$.
   - A grid vector $c = (c_{m,j})_{m=1..M,\; j=1..N} \in \mathbb{R}^{MN}$ satisfies static no-arbitrage on $\mathcal{X} \times \mathcal{T}$ iff:
     1. **Bounds:** $(1 - x_j)^+ \le c_{m,j} \le 1$ for all $m = 1..M,\; j = 1..N$.
     2. **Vertical slopes:** $-1 \le s_{m,0} \le 0$ and $-1 \le s_{m,j} \le 0$ for all $m = 1..M,\; j = 1..N-1$. *(Note: $-1 \le s_{m,0}$ together with $s_{m,0} \le s_{m,1} \le \dots \le s_{m,N-1} \le 0$ already implies all slope bounds and $c_{m,j} \ge (1 - x_j)^+$ and $c_{m,j} \le 1$, except $c_{m,N} \ge 0$; retaining all explicit inequalities makes localized violation reporting and Farkas witnesses direct and transparent.)*
     3. **Unequal-spacing strike convexity (butterfly):** $s_{m,j-1} \le s_{m,j}$ for all $m = 1..M,\; j = 1..N-1$, i.e.
        $$\frac{c_{m,j} - c_{m,j-1}}{x_j - x_{j-1}} \le \frac{c_{m,j+1} - c_{m,j}}{x_{j+1} - x_j} \quad \text{(with } x_0 = 0,\; c_{m,0} = 1\text{)}.$$
     4. **Fixed-$x$ calendar monotonicity:** $c_{m+1,j} - c_{m,j} \ge 0$ for all $m = 1..M-1,\; j = 1..N$.

### 2.5 Cell-Preserving Bilinear Interpolation in $(x, \tau)$ ($\tau = \sqrt{T}$ and $\tau = T$) — Proof

Let $\tau: (0, \infty) \to (0, \infty)$ be any strictly increasing time coordinate (primary: $\tau(T) = \sqrt{T}$, matching diffusive time-value scaling $\propto \sqrt{T}$; alternative: $\tau(T) = T$). For any $(x, T) \in [0, x_N] \times [T_1, T_M]$ lying in cell $[x_j, x_{j+1}] \times [T_m, T_{m+1}]$ ($j \in \{0, \dots, N-1\}$, $m \in \{1, \dots, M-1\}$), define
$$\alpha := \frac{x - x_j}{x_{j+1} - x_j} \in [0, 1], \qquad \beta := \frac{\tau(T) - \tau(T_m)}{\tau(T_{m+1}) - \tau(T_m)} \in [0, 1],$$
$$\hat{c}(x, T) := (1 - \beta)\big[(1 - \alpha) c_{m,j} + \alpha c_{m,j+1}\big] + \beta\big[(1 - \alpha) c_{m+1,j} + \alpha c_{m+1,j+1}\big].$$

**Theorem (Global Static No-Arbitrage Preservation on $[0, x_N] \times [T_1, T_M]$):** *If $c$ satisfies the discrete inequalities (1)–(4) in §2.4, then $\hat{c}(x, T)$ satisfies bounds, vertical-slope bounds, strike convexity across unequal spacings and knots, and fixed-$x$ calendar monotonicity at EVERY point of $[0, x_N] \times [T_1, T_M]$.*

*Proof:*
1. **Bounds:** At every knot, $(1 - x_j)^+ \le c_{m,j} \le 1$. Because $\hat{c}(x, T)$ is a convex combination (weights $(1-\beta)(1-\alpha), (1-\beta)\alpha, \beta(1-\alpha), \beta\alpha \ge 0$ summing to $1$) of values $\le 1$, we have $\hat{c}(x, T) \le 1$. Conversely, since $x \mapsto (1 - x)^+$ is convex on $[0, \infty)$,
   $$(1 - x)^+ \le (1 - \alpha)(1 - x_j)^+ + \alpha(1 - x_{j+1})^+ \le (1 - \beta)\big[(1-\alpha)c_{m,j} + \alpha c_{m,j+1}\big] + \beta\big[(1-\alpha)c_{m+1,j} + \alpha c_{m+1,j+1}\big] = \hat{c}(x, T).$$
2. **Vertical slopes:** On every cell interior $x \in (x_j, x_{j+1})$, $\partial_x \hat{c}(x, T) = (1 - \beta) s_{m,j} + \beta s_{m+1,j}$. Since $s_{m,j}, s_{m+1,j} \in [-1, 0]$ and $\beta \in [0, 1]$, we have $\partial_x \hat{c}(x, T) \in [-1, 0]$. At each knot $x_j$, both one-sided derivatives lie in $[-1, 0]$.
3. **Strike convexity across unequal spacings and across knots:** For any fixed $T \in [T_m, T_{m+1}]$, let $\hat{c}_m(x)$ denote the piecewise-linear interpolant of $\{(x_j, c_{m,j})\}_{j=0}^N$ on $[0, x_N]$. Its right derivative is the step function $x \mapsto s_{m,j}$ on $[x_j, x_{j+1})$, which is non-decreasing across every knot $x_j$ ($j = 1, \dots, N-1$) by inequality (3) ($s_{m,j-1} \le s_{m,j}$), regardless of unequal spacings $x_j - x_{j-1} \ne x_{j+1} - x_j$. Hence $\hat{c}_m$ and $\hat{c}_{m+1}$ are globally convex on $[0, x_N]$. Because $\hat{c}(\cdot, T) = (1 - \beta)\hat{c}_m(\cdot) + \beta\hat{c}_{m+1}(\cdot)$ is a non-negative linear combination of two convex functions, $\hat{c}(\cdot, T)$ is convex on the entire domain $[0, x_N]$, with non-negative second-derivative measure $(1-\beta)(s_{m,j} - s_{m,j-1}) + \beta(s_{m+1,j} - s_{m+1,j-1}) \ge 0$ at every knot $x_j$ and $0$ on cell interiors.
4. **Fixed-$x$ calendar monotonicity:** Fix any $x \in [x_j, x_{j+1}]$. Within a maturity strip $T \in [T_m, T_{m+1}]$,
   $$\frac{\partial \hat{c}(x, T)}{\partial \tau} = \frac{(1 - \alpha)(c_{m+1,j} - c_{m,j}) + \alpha(c_{m+1,j+1} - c_{m,j+1})}{\tau(T_{m+1}) - \tau(T_m)} \ge 0$$
   by inequality (4) ($c_{m+1,j} \ge c_{m,j}$, $c_{m+1,j+1} \ge c_{m,j+1}$) and $\tau(T_{m+1}) > \tau(T_m)$. Since $\tau(T)$ is strictly increasing (both $\sqrt{T}$ and $T$) and $\hat{c}(x, T)$ is continuous at every maturity knot $T_m$, $\hat{c}(x, T_b) \ge \hat{c}(x, T_a)$ for all $T_1 \le T_a \le T_b \le T_M$. $\square$

### 2.6 Supported Domain Definitions and Finite-Domain Tail Caveat

Every query $(x, T)$ receives an explicit `domain_status` from a 4-value enum (never silently extrapolated):
- **`in_common_support`**: $T_1 \le T \le T_M$ AND $x$ lies inside the observed strike span of both bracketing expiries $[x_{\min}(T_m), x_{\max}(T_m)] \cap [x_{\min}(T_{m+1}), x_{\max}(T_{m+1})]$ (or $[x_{\min}(T_m), x_{\max}(T_m)]$ when $T = T_m$). Query metadata additionally reports `in_rectangular_common_support` ($x \in [\max_m x_{\min}(T_m), \min_m x_{\max}(T_m)]$).
- **`outside_bracket_support`**: $T_1 \le T \le T_M$ and $x \in [x_1, x_N]$, but $x$ falls outside the observed strike span of at least one bracketing expiry (requires cross-maturity completion on the common mesh; flagged explicitly).
- **`outside_maturity_range`**: $T < T_1$ or $T > T_M$ (`abstained = True` by default).
- **`outside_strike_mesh`**: $x < x_1$ or $x > x_N$ (`abstained = True` by default).

**Finite-domain tail and total-mass caveat:** On the finite strike mesh $[0, x_N]$, the left anchor $(0, 1)$ with $-1 \le s_{m,0}$ ensures $\mathbb{P}(M_{T_m} \ge 0) = 1$ and total expectation $\mathbb{E}[M_{T_m}] = 1$, while the right-most knot leaves unallocated tail mass $-s_{m,N-1} = \mathbb{P}(M_{T_m} > x_N) \ge 0$ and tail expectation $c_{m,N} = \mathbb{E}[(M_{T_m} - x_N)^+] \ge 0$. Satisfying §2.4 (1)–(4) guarantees existence of a valid martingale measure extension on $[0, \infty)$ (Carr & Madan 2005; Davis & Hobson 2007), but the tail distribution for $x > x_N$ is **not uniquely identified** by finite-mesh quotes. Accordingly, OE-80 never extrapolates queries beyond $[x_1, x_N] \times [T_1, T_M]$.

### 2.7 Worked Numerical Hand Checks (Independently Verified)

1. **Negative butterfly with valid bounds and slopes:** $x = (0.9, 1.0, 1.1)$, $c = (0.13, 0.10, 0.04)$ with left anchor $(x_0, c_0) = (0, 1.0)$:
   - Bounds: $0.13 \ge 0.10$, $0.10 \ge 0.00$, $0.04 \ge 0.00$, all $\le 1.0$ (**PASS**).
   - Slopes: $s_0 = (0.13 - 1)/0.9 = -0.9666666667$, $s_1 = (0.10 - 0.13)/0.1 = -0.30$, $s_2 = (0.04 - 0.10)/0.1 = -0.60$, all $\in [-1, 0]$ (**PASS**).
   - Butterfly: $s_1 - s_0 = +0.6666666667 \ge 0$, but $s_2 - s_1 = -0.60 - (-0.30) = \mathbf{-0.30 < 0}$ (equivalently $c_1 - 2c_2 + c_3 = 0.13 - 0.20 + 0.04 = \mathbf{-0.03 < 0}$) -> **FAIL (`butterfly_conflict`)**.
2. **Calendar infeasibility and exact minimum widening:** Fixed $x = 1.0$, $T_1: [0.060, 0.062]$, $T_2: [0.055, 0.057]$ ($T_2 > T_1$):
   - Infeasible calendar gap: $c_{\text{bid}}(T_1) - c_{\text{ask}}(T_2) = 0.060 - 0.057 = \mathbf{0.003 > 0}$ (**INFEASIBLE**).
   - Minimum symmetric widening of $T_2$ only: $\delta_2 = \mathbf{0.003}$, widening $T_2$ to $[0.052, 0.060]$, met uniquely at $c_1 = c_2 = 0.060$.
   - Minimum joint equal widening of both intervals: $\delta = 0.003 / 2 = \mathbf{0.0015}$, widening $T_1 \to [0.0585, 0.0635]$ and $T_2 \to [0.0535, 0.0585]$, met uniquely at $c_1 = c_2 = 0.0585$.
3. **Valid uneven strike grid:** $x = (0.85, 0.95, 1.20)$, $c = (0.18, 0.10, 0.02)$ with left anchor $(0, 1.0)$:
   - Bounds: $0.18 \ge 0.15$, $0.10 \ge 0.05$, $0.02 \ge 0.00$, all $\le 1.0$ (**PASS**).
   - Slopes: $s_0 = -0.82/0.85 = -0.9647058824$, $s_1 = -0.08/0.10 = -0.80$, $s_2 = -0.08/0.25 = -0.32$, all $\in [-1, 0]$ (**PASS**).
   - Uneven convexity: $s_1 - s_0 = +0.1647058824 > 0$, $s_2 - s_1 = +0.48 > 0$ (**PASS**).
4. **Forward-shift raw-strike traps (both directions):**
   - **(i) False alarm in raw $K$ ($q = 0.08 > r = 0.01$, flat $\sigma = 0.20$, $S = 100$):** Between $T_1 = 0.25$ ($F_1 = 98.265224$) and $T_2 = 1.0$ ($F_2 = 93.239382$), raw ITM calls decrease ($K = 85$: $C_1 = 13.530846 \to C_2 = 11.842712$, $\Delta C = \mathbf{-1.688134 < 0}$; $K = 90$: $C_1 = 9.223472 \to C_2 = 8.941234$, $\Delta C = \mathbf{-0.282238 < 0}$), falsely triggering a raw-$K$ calendar alarm even though flat BSM is globally arbitrage-free and fixed-$x$ normalized calls strictly increase ($x = 0.90$: $c(0.90, 0.25) = 0.107124 \to c(0.90, 1.0) = 0.135891$, $\Delta c = \mathbf{+0.028767 > 0}$).
   - **(ii) Hidden true calendar arbitrage in raw $K$ ($r = 0.12 > q = 0.0$, $S = K = 100$):** Take $T_1 = 0.5, \sigma_1 = 0.25$ ($w_1 = 0.031250$) vs. $T_2 = 1.0, \sigma_2 = 0.15$ ($w_2 = 0.022500 < w_1$, genuine calendar arbitrage!). Growing forwards ($F_1 = 106.183655 \to F_2 = 112.749685$) lift the raw call price ($C_1 = 10.138866 \to C_2 = 13.003245$, $\Delta C = \mathbf{+2.864379 > 0}$), masking the arbitrage in raw $K$, while fixed-$x$ normalized calls expose it immediately ($x = 1.0$: $c(1.0, 0.5) = 0.070432 \to c(1.0, 1.0) = 0.059785$, $\Delta c = \mathbf{-0.010647 < 0}$).

### 2.8 Unsafe Interpolation Counterexamples (Independently Verified)

1. **Natural cubic spline across strikes breaks butterfly convexity inside cells:** Fitting a standard natural cubic spline ($c''(x_1) = c''(x_N) = 0$) through exact, strictly convex BSM normalized calls at $T = 0.25, \sigma = 0.15$ on uneven knots $x = [0.50, 0.80, 0.95, 1.00, 1.05, 1.15, 1.50]$ yields $\min c''(x) = \mathbf{-0.199939 < 0}$ at $x = 0.80$ (with negative $c''(x)$ throughout the adjacent cell interiors); at $T = 0.05, \sigma = 0.10$ on $[0.50, 0.90, 0.99, 1.00, 1.01, 1.10, 1.50]$, $\min c''(x) = \mathbf{-0.604637 < 0}$.
2. **Linear total-variance interpolation $w(k, T)$ across maturities breaks butterfly density $g(k) \ge 0$:** Because Gatheral & Jacquier's butterfly density function $g(k) = (1 - \frac{k w'}{2w})^2 - \frac{(w')^2}{4}(\frac{1}{w} + \frac{1}{4}) + \frac{1}{2}w''$ is non-concave in $(w, w', w'')$ (strictly convex in $w'$ whenever $4k^2 > 4w + w^2$), convex combinations of two individually butterfly-free slices can violate $g(k) \ge 0$ at intermediate maturities. Verified concrete twisted-skew SVI pair on $k \in [-3, 3]$ ($x = e^k \in [0.0498, 20.09]$):
   - Slice 1 ($T_1$): $(a_1, b_1, \rho_1, m_1, \sigma_1) = (-0.0700, 0.2115, -0.3017, 1.3444, 0.3525)$ -> $\min w_1 = 0.001080 > 0$, $\min g_1 = \mathbf{+0.004582 > 0}$.
   - Slice 2 ($T_2$): $(a_2, b_2, \rho_2, m_2, \sigma_2) = (+0.2988, 0.3561, +0.4118, 1.3561, 0.2778)$ -> $\min w_2 = 0.388948 > 0$, $\min g_2 = \mathbf{+0.002008 > 0}$, and strictly calendar-ordered ($\min(w_2 - w_1) = +0.085297 > 0$ on $[-3, 3]$).
   - Midpoint linear total variance $w_{\text{mid}}(k) = \frac{1}{2}(w_1(k) + w_2(k))$: $\min w_{\text{mid}} = 0.199708 > 0$, yet $\min g_{\text{mid}}(k) = \mathbf{-0.020981 < 0}$ at $k = 2.1310$.

---

## 3. Section B — Solvers, Feasibility/Repair, Uncertainty, Literature, and Smooth Challenger

### 3.1 Strict Separation of Stage 1 Feasibility and Opt-In Stage 2 Repair

- **Stage 1 — Exact Feasibility (`repair=False`, default):**
  Tests whether the static-arbitrage polytope consistent with all input quotes is non-empty:
  $$\mathcal{P}_{\text{feas}} := \left\{ c \in \mathbb{R}^{MN} : A_{\text{arb}} c \le b_{\text{arb}},\; c_{\text{bid}} \le E c \le c_{\text{ask}} \right\}.$$
  - If $\mathcal{P}_{\text{feas}} = \emptyset$: returns `status = "infeasible"` with **no fitted surface** and structured localized witnesses distinguishing `crossed_quotes`, `parity_conflict`, `sub_intrinsic_or_super_upper`, `vertical_spread_conflict`, `butterfly_conflict`, `calendar_conflict`, and `joint_farkas_conflict` (carrying a verifiable Farkas infeasibility certificate $y \ge 0,\; A^\top y = 0,\; b^\top y < 0$ from Revised Two-Phase Simplex).
  - If the solver encounters numerical ill-conditioning or nonconvergence without a verified primal point or Farkas certificate: returns `status = "indeterminate_numerical"` (NEVER silently relabeled as `"optimal"` or `"infeasible"`).
- **Stage 2 — Opt-In Minimum Relaxation (`repair=True`) & Strictly Convex Smoothness QP:**
  - **Stage 2A (minimum quote-band relaxation):** introduces $u^-, u^+ \ge 0$ with $c_{\text{bid}} - u^- \le E c \le c_{\text{ask}} + u^+$ and $A_{\text{arb}} c \le b_{\text{arb}}$, minimizing one of three caller-chosen metrics (with spread floor $s_{\text{floor}} = 10^{-8}$):
    - `spread_l1` *(default)*: $\sum_q \frac{u_q^- + u_q^+}{\max(s_q, s_{\text{floor}})}$, where $s_q = c_{\text{ask}, q} - c_{\text{bid}, q}$;
    - `dollar_l1`: $\sum_q D(T_q) F(T_q) (u_q^- + u_q^+)$;
    - `spread_linf`: $\min t$ subject to $u_q^- \le t \max(s_q, s_{\text{floor}})$ and $u_q^+ \le t \max(s_q, s_{\text{floor}})$.
  - **Stage 2B (secondary strictly convex QP on $\mathcal{P}_{\text{feas}}$ or the Stage 2A relaxed polytope):**
    $$\min_{c} \; \frac{1}{2}\sum_q w_q \big((Ec)_q - c_{\text{mid},q}\big)^2 + \frac{\lambda_{\text{strike}}}{2}\sum_{m=1}^M \sum_{j=1}^{N-1} (s_{m,j} - s_{m,j-1})^2 + \frac{\lambda_{\text{time}}}{2}\sum_{m=1}^{M-1}\sum_{j=1}^N \left(\frac{c_{m+1,j} - c_{m,j}}{\tau_{m+1} - \tau_m}\right)^2 + \frac{\epsilon_{\text{reg}}}{2}\|c\|_2^2,$$
    with frozen defaults `reg_strike = 1e-4`, `reg_time = 1e-4`. Records original quotes, adjusted marks, dollar & spread distances, active/binding constraints, solver status, condition estimate, and primal/dual/complementarity KKT residuals.

### 3.2 Pure-NumPy LP/QP Solver Architecture (`oe80_lp_qp.py` & `oe80_validator.py`)

Zero `scipy` or `cvxpy` dependencies are permitted. Three independent solver implementations enable cross-verification:
1. **`solve_lp_ipm(c, A_ub, b_ub, ...)`**: Mehrotra predictor-corrector primal-dual interior-point LP solver with vectorized normal equations (`A.T @ (d * A)`), condition-number estimation (`cond_est`), analytical Slater warm start (`flat_bsm_c_grid(sigma=0.30)`), and honest `SolverResult` statuses (`"optimal"`, `"infeasible"`, `"ill_conditioned"`, `"nonconvergence"`).
2. **`solve_qp_ipm(H, g, A_ub, b_ub, ...)`**: Mehrotra primal-dual interior-point solver for strictly convex QP $\min \frac{1}{2} x^\top H x + g^\top x$ s.t. $A_{\text{ub}} x \le b_{\text{ub}}$.
3. **`solve_lp_simplex(c, A_ub, b_ub, ...)`**: Revised Two-Phase Simplex LP solver returning exact extreme-point vertices, dual multipliers `y_ub`, and verifiable Farkas certificates ($y \ge 0,\; A_{\text{ub}}^\top y = 0,\; b_{\text{ub}}^\top y < 0$) when infeasible.
4. **`enumerate_lp_vertices(A_ub, b_ub, c_obj, tol=1e-10)`** (in dependency-free `oe80_validator.py`): exact combinatorial vertex enumerator (`itertools.combinations`) for tiny systems ($n_{\text{vars}} \le 8$, e.g. $2 \times 3 = 6$ grid variables) providing an independent ground-truth oracle.

### 3.3 Per-Query and Shared-Variable Book-Level Uncertainty Bounds

Because wide bid–ask spreads admit a non-singleton arbitrage-free polytope $\mathcal{P}_{\text{feas}}$, point marks alone conceal model/quote-band uncertainty:
- **Per-query LP bounds:** For any supported query $(x, T)$, define the linear evaluation functional $\ell_{x,T}^\top c = \hat{c}(x, T)$ and solve $c_{\text{lo}} = \min_{c \in \mathcal{P}_{\text{feas}}} \ell_{x,T}^\top c$ and $c_{\text{hi}} = \max_{c \in \mathcal{P}_{\text{feas}}} \ell_{x,T}^\top c$, yielding $c_{\text{lo}} \le \hat{c} \le c_{\text{hi}}$ and dollar bounds $[D F c_{\text{lo}}, D F c_{\text{hi}}]$.
- **Shared-variable book-level LP interval (`book_lp_bounds`):** For a European portfolio $\{(n_i, x_i, T_i, D_i, F_i)\}$ on one surface, let $v_{\text{book}} = \sum_i n_i D_i F_i \ell_{x_i, T_i}$ and solve **one** shared-variable min/max LP over the same $c \in \mathcal{P}_{\text{feas}}$:
  $$V_{\text{lo}}^{\text{shared}} = \min_{c \in \mathcal{P}_{\text{feas}}} v_{\text{book}}^\top c, \qquad V_{\text{hi}}^{\text{shared}} = \max_{c \in \mathcal{P}_{\text{feas}}} v_{\text{book}}^\top c,$$
  reported alongside the naive sum of independent per-leg extremes $[V_{\text{lo}}^{\text{naive}}, V_{\text{hi}}^{\text{naive}}]$:
  - Always satisfies $V_{\text{lo}}^{\text{naive}} \le V_{\text{lo}}^{\text{shared}} \le V_{\text{mark}} \le V_{\text{hi}}^{\text{shared}} \le V_{\text{hi}}^{\text{naive}}$.
  - On equal-and-opposite holdings `(+q, -q)` at identical `(x, T)`, $v_{\text{book}} \equiv 0$, yielding **exact `[0.0, 0.0]`** (even when $[V_{\text{lo}}^{\text{naive}}, V_{\text{hi}}^{\text{naive}}]$ is wide).
  - **Conditioning disclosure:** if either endpoint solve returns `ill_conditioned` or `nonconvergence`, the bound is flagged uncertified rather than treated as exact.

### 3.4 Primary-Source Literature Citations (Verified Locators)

1. **Carr, P., & Madan, D. B. (2005).** *"A note on sufficient conditions for no arbitrage."* ***Finance Research Letters***, Vol. 2, No. 3, pp. 125–130 (DOI: `10.1016/j.frl.2005.04.005`). *(Bibliographic note: published in *Finance Research Letters*, not *Journal of Computational Finance*, where Carr & Madan published their 1999 FFT pricing paper.)* Establishes that non-negative vertical spreads, butterfly spreads, and calendar spreads across a finite strike–maturity call matrix are sufficient to guarantee the existence of a discrete arbitrage-free martingale pricing measure.
2. **Davis, M. H. A., & Hobson, D. G. (2007).** *"The Range of Traded Option Prices."* ***Mathematical Finance***, Vol. 17, No. 1, pp. 1–14. Establishes **Theorem 3.1** (single-maturity trichotomy: absence of arbitrage, weak arbitrage, and model-independent arbitrage), **Theorem 4.1** (Sherman–Stein–Blackwell convex order characterization), and **Theorem 4.2** (necessary and sufficient conditions for multi-maturity consistency and exact model-independent pricing bounds).
3. **Fengler, M. R. (2009).** *"Arbitrage-free smoothing of the implied volatility surface."* ***Quantitative Finance***, Vol. 9, No. 4, pp. 417–428 (DOI: `10.1080/14697680802595585`). Formulates forward-moneyness call-price smoothing via shape-constrained natural smoothing splines under linear static no-arbitrage constraints solved via quadratic programming.
4. **Glaser, J., & Heider, P. (2012).** *"Arbitrage-free approximation of call price surfaces and input data risk."* ***Quantitative Finance***, Vol. 12, No. 1, pp. 61–73. Formulates locally constrained least-squares QP approximation of call-price surfaces under linear static no-arbitrage inequalities and quantifies bid–ask / input-data valuation risk.
5. **Gatheral, J., & Jacquier, A. (2014).** *"Arbitrage-free SVI volatility surfaces."* ***Quantitative Finance***, Vol. 14, No. 1, pp. 59–71 (preprint `arXiv:1204.0646`):
   - **Definition 4.1 & Eq. (4.1):** SSVI total variance surface $w(k, \theta_t) = \frac{\theta_t}{2}\big[1 + \rho\varphi(\theta_t)k + \sqrt{(\varphi(\theta_t)k + \rho)^2 + 1 - \rho^2}\big]$, with $\theta_t > 0$, $\rho \in (-1, 1)$, and $\lim_{\theta \to 0^+} \theta\varphi(\theta) \in \mathbb{R}$.
   - **Theorem 4.1 (calendar-spread arbitrage):** Free of calendar-spread arbitrage iff (i) $\partial_t \theta_t \ge 0$ and (ii) $0 \le \partial_\theta(\theta\varphi(\theta)) \le \frac{1}{\rho^2}(1 + \sqrt{1 - \rho^2})\varphi(\theta)$ for all $\theta > 0$.
   - **Theorem 4.2 (butterfly arbitrage):** Sufficient conditions for butterfly-arbitrage freedom are (i) **strict** $\theta\varphi(\theta)(1 + |\rho|) < 4$ and (ii) $\theta\varphi(\theta)^2(1 + |\rho|) \le 4$ for all $\theta > 0$.
   - **Example 4.1, Example 4.2 & Corollary 4.1 (power-law & modified power-law $\varphi(\theta)$):** For the modified power-law $\varphi(\theta) = \frac{\eta}{\theta^\gamma (1+\theta)^{1-\gamma}}$ with $\gamma \in (0, 1/2]$, $\eta > 0$, $|\rho| < 1$, and $\eta(1+|\rho|) \le 2$:
     - $\partial_\theta(\theta\varphi(\theta)) = \frac{1-\gamma}{1+\theta}\varphi(\theta) \in (0, \varphi(\theta)) \subset (0, \frac{1}{\rho^2}(1+\sqrt{1-\rho^2})\varphi(\theta))$ -> **Theorem 4.1 holds globally** whenever $\partial_t \theta_t \ge 0$.
     - $\theta\varphi(\theta)(1+|\rho|) = \eta(\frac{\theta}{1+\theta})^{1-\gamma}(1+|\rho|) < \eta(1+|\rho|) \le 2 < 4$ (strict!) and $\theta\varphi(\theta)^2(1+|\rho|) = \eta^2(1+|\rho|)\frac{\theta^{1-2\gamma}}{(1+\theta)^{2-2\gamma}} \le \eta^2(1+|\rho|) \le \frac{4}{1+|\rho|} \le 4$ for all $\theta > 0$ (whereas $\gamma > 1/2$ diverges as $\theta \to 0^+$) -> **Theorem 4.2 holds globally**!

### 3.5 Certification Hierarchy, Smooth Challenger (`SSVI`), Baseline (`OE31_LINEARTOTALVAR`), and Strict Dual Qualification Gate

OE-80 strictly distinguishes three levels of no-arbitrage evidence (never conflated):
1. **Analytical global proof:** Proven theorem over the full domain (CNCS bilinear $(x, \sqrt{T})$ / $(x, T)$ cell preservation on $[0, x_N] \times [T_1, T_M]$; SSVI `analytical_sufficient_theorem41_42` when $\gamma \in (0, 1/2], \eta(1+|\rho|) \le 2, \partial_t\theta_t \ge 0$).
2. **Exact knot certification:** Direct verification of all discrete inequalities in §2.4 on the mesh $\mathcal{X} \times \mathcal{T}$ (`tol = 1e-10`).
3. **Sampled dense-grid diagnostics:** Interior cell audit (`audit_interpolated_cells`, `n_sub = 5`) and Gatheral–Jacquier $g(k)$ checks — necessary diagnostic checks, NEVER claimed as a global proof.

**Challenger & Baseline:**
- **`SSVI` (`calibrate_ssvi`):** Modified power-law $\varphi(\theta) = \frac{\eta}{\theta^\gamma(1+\theta)^{1-\gamma}}$, $\gamma \in (0, 1/2]$, $\eta > 0$, $|\rho| < 1$, monotone $0 < \theta_1 \le \dots \le \theta_M$ linearly interpolated in $T$; enforces Theorem 4.1 & 4.2, explicitly reporting `proof_level`, knot certification, dense-grid audit, and bid–ask honor.
- **`OE31_LINEARTOTALVAR` (`calibrate_oe31_baseline`):** Reuses `oe31_smile.fit_flat`/`fit_qtv`/`fit_svi` (read-only) per expiry + linear total-variance $w(k, T)$ interpolation in $T$ at fixed $k = \ln(x)$; explicitly audited for calendar/butterfly violations and bid–ask honor.
- **Strict Dual Qualification Gate:** A smooth challenger/baseline qualifies ONLY if it simultaneously satisfies (a) zero static no-arbitrage violations (`<= 1e-10`) AND (b) full bid–ask band honor (`<= 1e-9`) on a feasible bundle. **Neither smooth method is required to qualify** (e.g., on `F4_MERTON_JUMP_DIFFUSION` or `F5_SPARSE_IRREGULAR_WIDE_SPREAD`, SSVI may fail bid–ask honor and `OE31_LINEARTOTALVAR` may fail arbitrage or bid–ask honor, leaving CNCS as the sole qualified arbitrage-free surface).

---

## 4. Section C — Consumer Integration (`oe40.book.v3` and `INV-7..9`)

### 4.1 Backward Compatibility and `BoundSurface` Contract

- **100% bitwise `v1`/`v2` parity:** Books containing no `vol_source = "surface:<surface_id>"` positions and no `bound_surfaces` retain `schema_version = "oe40.book.v2"`, do NOT inject `INV-7..9` into `oe40_invariants.json`, and produce **100% bitwise-identical** outputs to OE-70.
- **`oe40.book.v3` additions in `python/qtlab_research/oe40_risk.py`:**
  - `SURFACE_BOOK_SCHEMA_VERSION = "oe40.book.v3"`, `SurfaceHookDisabledError(InvalidBookError)`, `SurfaceBindingMismatchError(InvalidBookError)`.
  - Frozen `BoundSurface` value object binding `surface_id`, `model`, `ticker`, `valuation_date`, `day_count`, `exercise`, `dividend_model`, `split_basis_status`, `spot`, `rate`, `dividend`, `T_grid`, `x_grid`, `c_grid`/params, `support`, `interpolation_method`, `repair_applied`, and canonical `sha256` digest; exposed on `BookSpec.bound_surfaces` via `MappingProxyType`.
  - `vol_source = "surface:<surface_id>"` is accepted **only** for `exercise == "european"` (American options referencing `surface:*` raise `InvalidBookError`), unlocked via `--surfaces <json>` / `surfaces=...` or embedded `v3` `bound_surfaces` + `bound_surface_digests`.
  - **Pre-pricer binding verification:** Omitting `surfaces=None` after `validate_book` uses `BoundSurface` authoritatively; passing a mutated, missing, or mismatched external `surfaces` dict, tampered `v3` digest, or manually forged `BookSpec` raises `SurfaceBindingMismatchError` **before any pricer call**.

### 4.2 Separation of Price Feasibility from `oe10.v1` IV Identifiability

- A calibrated surface delivers an arbitrage-free normalized call price $\hat{c}(x, T)$ and dollar price $C^E(K, T) = D(T) F(T) \hat{c}(x, T)$ directly, independent of whether implied volatility is numerically identifiable at that strike/maturity (e.g., low-vega deep wings).
- When opt-in `oe10.v1` diagnostics classify the inverted IV as `unidentified` or `failed`, base valuation remains valid and is tagged **`price_only`** (`iv_status = "price_only"`, base mark sourced from the surface price).
- Under any **non-zero volatility shock** ($\Delta\sigma \ne 0$), a `price_only` leg CANNOT apply a parallel vol shock and is explicitly marked **`unusable_vol_shock_unidentified_iv`** (`ok = False`, `value_usd = None`, `exact_pnl_usd = None`, `scenario_status = "incomplete"` — never guessed or zero-filled).

### 4.3 Stressed-Surface No-Arbitrage Audit (Zero Silent Repair), Repriced-Mark Cohort Audit, and Support Crossings

- Across all 35 `(spot_shock_pct, vol_shock_pts)` scenarios (`sticky_strike` and `sticky_moneyness`) and direct stressed batch evaluations:
  1. **Convention- and spot-aware knot-grid audit (`_audit_stressed_surface`):** Under `sticky_moneyness`, `s_ratio = 1.0` and the knot grid is audited whenever $\Delta\sigma \ne 0$. Under `sticky_strike`, spot shocks shift knot normalized strikes to $x_{\text{sh}} = x_{\text{grid}} / (S_{\text{sh}} / S_0)$ while holding knot IVs fixed before adding $\Delta\sigma$, so the shifted knot grid `(x_sh, T_grid, c_sh)` is audited whenever $\Delta\sigma \ne 0$ **or** $S_{\text{sh}} \ne S_0$. Stressed-surface cache keys include `(surface_id, surface_sha256, round(s_ratio, 12), vol_pts, stickiness)` to prevent cross-spot or cross-convention pollution.
  2. **Post-pricing repriced-mark cohort audit (`_audit_repriced_surface_cohorts`):** Piecewise-linear call interpolation between CNCS knots can induce concave local IV on off-grid strikes even when stressed knots pass `audit_normalized_call_grid`. Therefore, after pricer responses arrive for any shocked underlying, all `ok` `surface:*` option legs are grouped by `(surface_id, surface_sha256, underlying, stickiness, spot_shocked, rate, dividend)` (strictly independent of position IDs, strike ordering, row order, or signed quantities), converted via shocked forward $F_{\text{sh}} = S_{\text{sh}} e^{(r-q)T}$ and shocked put–call parity into normalized call coordinates $(x_{\text{sh}}, c_{\text{sh}})$, and audited (`tol = 1e-7`) for:
     - pointwise bounds $\max(0, 1 - x_{\text{sh}}) \le c_{\text{sh}} \le 1$;
     - duplicate-strike & call–put parity consistency ($|x_a - x_b| \le 10^{-12} \Rightarrow |c_a - c_b| \le \text{tol}$);
     - adjacent vertical slopes including left anchor $(0, 1)$;
     - unequal-spacing butterfly chord convexity on every consecutive triple including $(0, 1)$ ($c_{\text{mid}} - c_{\text{chord}} \le \text{tol}$);
     - cross-expiry fixed-$x$ calendar monotonicity ($|x_a - x_b| \le 10^{-9}$) and convex-chord calendar dominance ($c_a \le c_{b,\text{chord}}$).
  3. **Localized invalidation & zero silent repair:** Any knot or repriced-cohort violation flags affected positions/expiries (and both $T_a, T_b$ on calendar violations) as **`invalid_stressed_surface`** (`ok = False`, `unit_price = None`, `value_usd = None`, `exact_pnl_usd = None`, batch Greeks `None`, `scenario_status = "incomplete"`, localized witness recorded in `shocked_reason`/`error`) while keeping `vol_shocked` intact (strictly separating Greek Taylor diagnostics from exact repricing) and leaving unaffected underlyings/expiries `ok`.
  4. **Explicit finite-set domain & query-dependence disclosure:** The post-pricing cohort audit certifies the **delivered finite set of repriced portfolio marks** in each shocked cohort and **does NOT claim continuous $(x, T)$ no-arbitrage certification** of stressed surfaces between unqueried off-grid strikes. Because off-grid repriced checks evaluate the queried strikes in a cohort, adding an off-grid strike triple can localize a stressed butterfly violation that was invisible on the knot grid alone.
  - Any shocked query crossing outside the surface's supported domain flags **`outside_surface_support`** (`ok = False`, `value_usd = None`, `exact_pnl_usd = None`, `scenario_status = "incomplete"`, strictly distinct from `0.0`).
  - Greek Taylor approximations remain strictly separate from exact repricing (never backfilling missing exact P&L).

### 4.4 Surface Invariants (`INV-7..9`)

Executed automatically when `book.bound_surfaces` is non-empty (and omitted for non-surface `v1`/`v2` books):
- **`INV-7` (Equal-and-opposite surface cancellation):** `(+q, -q)` European holdings on the same surface yield exact `0.0` base value, exact `0.0` scenario P&L across all 35 scenarios, and exact `[0.0, 0.0]` shared-variable `book_lp_bounds` interval.
- **`INV-8` (Calendar & butterfly spread bounds + independent repriced output audit):** Non-negative calendar, slope, and butterfly bounds on every bound surface's static grid (`tol = 1e-8`) **and** independent output-price cohort verification across all 35 scenarios via `oe80_validator.audit_repriced_scenario_outputs(..., tol=1e-7)` so no `ok` scenario can return marks violating the checked finite-set no-arbitrage inequalities.
- **`INV-9` (Quote-unit, reordering, `v3` round-trip, and SHA-256 determinism):** Exact price-unit identity (`price_usd == D * F * c_norm`), quote-permutation invariance of calibrated surface & `sha256`, `oe40.book.v3` serialization round-trip with `surfaces=None`, and bitwise-identical SHA-256 across repeated runs.

---

## 5. Section D — Frozen Benchmark Protocol, Tolerances, Retention Rules, and Mutation Traps

### 5.1 Disjoint Splits and 6 Benchmark Families (`oe80_fixtures.py`)

- **Frozen disjoint seeds:** `DEV_SEED = 20260801` (development/diagnostics) and `VAL_SEED = 20260901` (held-out validation; strictly zero tuning against `VAL`).
- **6 controlled synthetic families** (every `F1`–`F5` bundle exports BOTH held-out strike groups AND an entire held-out interior expiry for **leave-one-expiry-out** evaluation):
  1. **`F1_FLAT_BSM`:** Constant vol `0.22`, varied carry, tight spreads, 8 expiries.
  2. **`F2_COHERENT_SKEW_SSVI`:** Exact arbitrage-free Gatheral–Jacquier SSVI ($\gamma = 0.5, \eta(1+|\rho|) \le 2$), 8 expiries, paired calls & puts.
  3. **`F3_TERM_STRUCTURE_REGIME`:** Monotone piecewise-increasing forward-vol regime (high short vol -> lower long vol with strictly increasing total variance), shifted forwards, near-expiry (`7d`), low-vega wings, 8 expiries.
  4. **`F4_MERTON_JUMP_DIFFUSION`:** Independent Merton jump-diffusion ($\lambda, \mu_J, \sigma_J$, exact Poisson-weighted BSM series with `n_terms = 60` — strictly **outside** both CNCS piecewise-linear and SSVI parametric families!), 8 expiries.
  5. **`F5_SPARSE_IRREGULAR_WIDE_SPREAD`:** Irregular strikes, missing middle maturity, wide bid–ask spreads (non-unique feasible fits), shifted forwards ($r \ne q$), near-expiry, low-vega wings, 6 expiries.
  6. **`F6_DELIBERATE_INCONSISTENCY`:** 10 negative sub-cases: `crossed_quotes`, `parity_conflict`, `negative_butterfly`, `calendar_inversion`, `american_exercise`, `discrete_cash_dividend`, `unknown_split_basis`, `mixed_ticker`, `mixed_dates`, `thin_expiry`.
- **Auxiliary bundles:** `generate_tiny_exact_bundle()` ($2 \times 3 = 6$ variables, solvable by `enumerate_lp_vertices`), `generate_nonunique_wide_bundle()`, and `generate_scaling_bundle(n_expiries=14, n_strikes=35)` (`490` variables, `~2,000` inequalities).

### 5.2 Common-Query Metrics, Abstention Disclosure, Frozen Tolerances, and Retention Rules

- **Metrics reported per family × model (`CNCS_SQRT_T`, `CNCS_LINEAR_T`, `SSVI`, `OE31_LINEARTOTALVAR`):**
  1. Static no-arbitrage certification (`max_bound_viol`, `max_slope_viol`, `max_butterfly_viol`, `max_calendar_viol`, plus interior cell audit `audit_interpolated_cells`).
  2. Bid–ask band honor (`coverage_frac`, max miss in normalized, dollar, and spread units) and dual qualification flag (`qualified = arb_ok and bid_ask_ok`).
  3. **Common-query held-out strike MAE/RMSE** and **leave-one-expiry-out MAE/RMSE** (normalized & dollar) computed over the identical intersection of supported queries, **paired with mandatory abstention/rejection counts and rates** (preventing cherry-picking by dropping hard queries), plus LP-bound truth coverage (`truth in [c_lo, c_hi]`).
  4. Solver telemetry: wall-time, iterations, condition estimate, max KKT residual, peak RAM (`< 500 MB`, `<= 2` BLAS threads).
- **Frozen tolerances:**
  - Static no-arbitrage grid & interior cell certification: `1e-10`.
  - Bid–ask quote fit honor: `1e-9` (normalized call).
  - Put–call parity intersection tolerance: `1e-11`.
  - Cross-solver IPM vs Simplex objective agreement: `1e-8`; tiny-system exact vertex oracle agreement: `1e-9`.
- **Retention rule:** A calibration method is retained as a qualified multi-expiry arbitrage-free surface iff it achieves zero static arbitrage (`<= 1e-10`) on knots and cell interiors, honors bid–ask bands (`<= 1e-9`) on feasible bundles (`F1`–`F5`), rejects all `10/10` `F6` sub-cases honestly with zero silent repair, and passes `INV-7..9` deterministically.

### 5.3 Five Mandatory Mutation Traps (Anti-Regression Fault Injection)

1. **Trap 1 — Silent Repair Trap:** Inject a `0.003` calendar inversion on a feasible bundle; `calibrate_cncs(..., repair=False)` MUST return `status = "infeasible"` with a calendar witness and **no** fitted surface (never silently widens quotes).
2. **Trap 2 — Bidirectional Forward-Shift Raw-Strike Trap:** Inject (a) decaying forward (`q=0.08, r=0.01`, flat $\sigma=0.20$) -> MUST pass feasibility (no false alarm), and (b) growing forward (`r=0.12, q=0.0`, $w_2 < w_1$) -> MUST fail feasibility with a calendar witness (not masked by growing $F(T)$).
3. **Trap 3 — Broken-Interpolator Trap:** Substitute natural cubic spline across strikes or linear-$w$ midpoint across twisted-skew SVI slices; `audit_interpolated_cells` MUST detect negative butterfly density inside cells.
4. **Trap 4 — Durable Binding & Zero-Silent-Repair Stressed-Surface Trap:** Omitting `surfaces=None` on a validated `v3` book MUST keep pricing bitwise identical; passing a mutated external `surfaces` dict MUST raise `SurfaceBindingMismatchError` with zero pricer calls; applying a vol shock that violates stressed static no-arbitrage MUST emit `invalid_stressed_surface` and `exact_pnl_usd = None` with zero silent repair.
5. **Trap 5 — Shared-Variable Cancellation & `price_only` Vol-Shock Trap:** On wide-spread `F5` / `nonunique_wide` quotes, equal-and-opposite holdings `(+q, -q)` MUST yield exact `[0.0, 0.0]` shared-variable `book_lp_bounds` (strictly tighter than naive independent extremes), and a `price_only` (unidentified-IV) leg MUST price cleanly at base while blocking any non-zero vol shock with `unusable_vol_shock_unidentified_iv` and `exact_pnl_usd = None`.

---

## 6. Preserved Disclosures and Scope Boundaries

- All prior `OE-10` (`T5`/`T8`), `OE-21` (exploratory / §8 seal), `OE-30` (`MSTR` `no_data`, unknown sizes/timestamps), `OE-31` (`dates_previously_inspected = true`, single-expiry scope, `SVI` failure accounting), `OE-40`/`OE-70` (instantaneous shocks only, continuous $q$, CRR $N=500$ American lattice noise), `OE-50` (non-PIT discrete dividends), and `OE-51` (no American MC) disclosures remain intact and untouched.
- `OE-80` applies strictly to **European** options under **deterministic continuous carry** with verified split basis; it makes no American multi-expiry surface claim, no discrete-dividend surface claim, and no fair-value or trading-edge claim.
