# OE-40 Implementation & Verification Note: Offline Portfolio Risk and Scenario Engine

- **Task:** `OE-40-BLD` (parent `OE-40`, workstream `options-pricing`)
- **Specification:** `docs/oe40_spec.md` (frozen pre-analysis specification)
- **Implementation:** `python/qtlab_research/oe40_risk.py`
- **Sample Book:** `python/tests/fixtures/oe40_sample_book.json` (synthetic only; zero market data)
- **Tests:** `python/tests/test_oe40_risk.py`
- **Pricing Engine:** Unchanged C++17 `bsm_pricer_cli --batch-stdin` via public OE-11 `BatchPricerBridge` and `PersistentPricerBridge`

---

## 1. Reproducible CLI Command

```powershell
$env:PYTHONPATH = "$PWD\python"
python -B -m qtlab_research.oe40_risk `
  --book python/tests/fixtures/oe40_sample_book.json `
  --out outputs/oe40_sample `
  --pricer-bin build/Release/bsm_pricer_cli.exe `
  --bridge batch
```

Pass `--bridge persistent` to route every request through `PersistentPricerBridge`; both bridge modes produce bitwise-identical outputs across all five generated files (`oe40_positions.csv`, `oe40_risk_table.csv`, `oe40_risk_table.md`, `oe40_scenarios.csv`, `oe40_invariants.json`).

---

## 2. Sample Book Risk Table (`SYN-2026-12-27`, USD)

The synthetic sample book holds 9 positions across `SYN_A` ($S=100, r=0.05, q=0$) and `SYN_B` ($S=250, r=0.05, q=0.02$), including two deliberate edge positions: `a_expired_call` ($T=0, K=100$ payoff kink -> null $\Delta, \Gamma$) and `b_zero_vol_put` ($\sigma=0, T=0.25$ American put -> null $\nu$).

| Scope | Underlying | Positions | Value (USD) | Delta (shares) | Delta (USD) | Gamma (shares/$) | Gamma 1% P&L (USD) | Vega (USD/vol pt) | Incomplete | Cross-USD | Flags | Notes |
| :- | :- | -: | -: | -: | -: | -: | -: | -: | -: | :- | :- | :- |
| `UNDERLYING` | `SYN_A` | 6 | -38,692.65 | null | null | null | null | -276.61 | 1 | `false` | `expired_position;undefined_greek` | - |
| `UNDERLYING` | `SYN_B` | 3 | 8,891.81 | 389.0310 | 97,257.74 | 0.9656 | 3.02 | null | 1 | `false` | `undefined_greek;zero_vol_boundary` | - |
| `CROSS_UNDERLYING_USD` | `ALL` | 9 | -29,800.84 | null | null | null | null | null | 1 | `true` | `expired_position;undefined_greek;zero_vol_boundary` | parallel vol shock across underlyings; not a hedge ratio; `not_applicable_incompatible_underlyings` |

**Unit & Missingness Controls Verified:**
- Share-denominated exposures (`delta_shares`, `gamma_shares_per_usd`) are summed strictly within a single underlying; calling `sum_share_exposure` across mixed underlyings raises `ValueError`.
- Null engine Greeks remain `null` (never coerced to 0), propagating `null` to affected totals with exact `incomplete_components` counts (`1` on `SYN_A` delta/gamma due to `a_expired_call`; `1` on `SYN_B` vega due to `b_zero_vol_put`).
- Optional §7 `vol_source` defaults to `"flat"` and explicitly rejects `"smile:<slice_id>"` (`SmileHookDisabledError`) until `OE-31` is accepted.

---

## 3. Mandatory Invariants (`INV-1..5`) — Measured Maxima (`oe40_sample_book.json`)

| ID | Invariant | Frozen Tolerance | Measured Maximum | Status |
| :- | :- | :- | :- | :- |
| `INV-1` | Offsetting trades `book + (-book)` net to zero | Pair exact `0.0`; total $\le 10^{-12} A$ | Pair `0.0`; total rel `0.0` | **PASS** |
| `INV-2` | Doubling quantities doubles all exposures & P&L | Exact bitwise (`0.0`) | `0.0` | **PASS** |
| `INV-3` | Zero shock `(0%, 0 vol pt)` gives zero P&L | Exact `0.0` | `0.0` | **PASS** |
| `INV-4` | Smooth-region FD Greek agreement (6 smooth, 2 non-smooth reported non-gating) | Euro: $\Delta \le 10^{-6}$, $\Gamma S \le 10^{-4}$, $\nu/S \le 10^{-6}$; Amer: $\Delta \le 2\times 10^{-3}$, $\Gamma S \le \max(2\%|\Gamma S|, 2\times 10^{-3})$, $\nu/S \le 10^{-12}$ | Euro: $\Delta = 2.24\times 10^{-8}$, $\Gamma S = 1.58\times 10^{-7}$, $\nu/S = 3.57\times 10^{-11}$; Amer: $\Delta = 1.29\times 10^{-4}$, $\Gamma S = 1.58\times 10^{-2}$ (tol $4.23\times 10^{-2}$), $\nu/S = 0.0$ | **PASS** |
| `INV-5` | Exact repricing reconciles to sum of independently priced legs (21 valid joint scenarios; 14 negative-vol scenarios agree on `null`) | $\le 10^{-12} A$ | `0.0` USD (`0.0` rel) | **PASS** |

All five invariants also pass across 3 seeded random multi-underlying books ($\le 12$ positions each) in `python/tests/test_oe40_risk.py`.

> [!NOTE]
> **American CRR $N=500$ FD-gamma lattice-phase observation:** At high $\sigma\sqrt{T}$ where the CRR node spacing $a = \sigma\sqrt{T/N}$ exceeds the frozen `INV-4` external FD bump $h_S/S = 0.01$ (e.g., an American put with $S=128.55, K=120.87, T=0.5474, \sigma=0.6279, N=500$, where $a \approx 0.0208$), the C++ engine's control-variate gamma stays accurate ($\Gamma_{\rm CLI} S = 0.802747$ vs $0.802766$ at $N=2000$), while the external $h_S=1\%$ second difference of $N=500$ prices picks up $0.051$ strike-vs-node phase oscillation (collapsing to $6.7\times 10^{-5}$ at $N=2000$). Frozen §6 tolerances are kept strictly unchanged.

---

## 4. Exact Repricing vs. Taylor Approximation & Large-Shock Residuals

On the 35-scenario joint grid (`spot_shock_pct` $\in \{-10,-5,-1,0,1,5,10\}$ $\times$ `vol_shock_pts` $\in \{-5,-1,0,1,5\}$), `a_expired_call` and `b_zero_vol_put` are excluded from Taylor (null base Greeks) and listed explicitly in `taylor_excluded_ids`. Negative vol shocks trigger `invalid_vol_shock` on `b_zero_vol_put` ($\sigma' < 0$), setting whole-book `exact_pnl_usd` to `null` while reporting Taylor-eligible exact P&L and residuals on the 7 smooth/stock positions:

| Spot Shock | Vol Shock (pts) | Whole-Book Exact P&L (USD) | Taylor-Eligible Exact P&L (USD) | Taylor 1st-Order (USD) | Taylor 2nd-Order (USD) | Residual 2nd-Order (USD) | Residual 2nd-Order (Rel) | Flags |
| --: | --: | --: | --: | --: | --: | --: | --: | :- |
| `-1%` | `0` | `-1,347.78` | `-1,347.78` | `-1,345.29` | `-1,347.44` | `-0.34` | `0.025%` | `expired_position;undefined_greek;zero_vol_boundary` |
| `+1%` | `0` | `+1,543.34` | `+1,343.34` | `+1,345.29` | `+1,343.14` | `+0.20` | `0.015%` | `expired_position;undefined_greek;zero_vol_boundary` |
| `-1%` | `-1` | `null` | `-1,323.04` | `-1,334.35` | `-1,336.50` | `+13.46` | `1.018%` | `expired_position;invalid_vol_shock` |
| `-1%` | `+1` | `-1,375.36` | `-1,375.36` | `-1,356.23` | `-1,358.38` | `-16.97` | `1.234%` | `expired_position` |
| `+1%` | `-1` | `null` | `+1,336.79` | `+1,356.23` | `+1,354.08` | `-17.30` | `1.294%` | `expired_position;invalid_vol_shock` |
| `+1%` | `+1` | `+1,545.21` | `+1,345.21` | `+1,334.35` | `+1,332.20` | `+13.01` | `0.967%` | `expired_position` |
| `-10%` | `-5` | `null` | `-13,297.80` | `-13,398.21` | `-13,613.19` | `+315.39` | `2.372%` | `expired_position;invalid_vol_shock` |
| `-10%` | `+5` | `-10,103.42` | `-14,603.48` | `-13,507.63` | `-13,722.61` | `-880.86` | `6.032%` | `expired_position` |
| `+10%` | `-5` | `null` | `+12,722.59` | `+13,507.63` | `+13,292.65` | `-570.06` | `4.481%` | `expired_position;invalid_vol_shock` |
| `+10%` | `+5` | `+15,944.20` | `+13,944.20` | `+13,398.21` | `+13,183.23` | `+760.97` | `5.457%` | `expired_position` |

As expected without vanna/volga cross-terms, 2nd-order Taylor residuals are small at the `±1% / ±1 pt` corners (`$13.01–$17.30`) and grow substantially at the `±10% / ±5 pt` corners (`$315.39–$880.86`, `2.4%–6.0%` relative).

---

## 5. Limitations

1. Instantaneous shocks only: no theta decay, interest-rate shocks, or dividend shocks.
2. Parallel volatility shocks only: no skew/smile dynamics until `OE-31` enables `vol_source = "smile:<slice_id>"` (see §6 Addendum below).
3. American CRR Greeks inherit $N=500$ lattice noise and `OE-10` exercise-region caveats.
4. Continuous dividend yield ($q$) only; discrete ex-dividend schedules are not modelled.

---

## 6. Addendum (2026-12-27, OE-31 Integration at `fcfb5a7`, cherry-picked from `cf8b9ad`): Optional §7 Smile-Mark Hook

Following completion of `OE-31` (`python/qtlab_research/oe31_smile.py`, commit `fcfb5a7`, cherry-picked from `cf8b9ad`), the pre-specified optional §7 smile-mark hook in `python/qtlab_research/oe40_risk.py` is active on a strictly opt-in basis while keeping default `"flat"` books 100% unchanged:

- **Opt-in activation & backward-compatible guard:** Passing `--smile-slices <oe31_slice_registry.json>` on the CLI (or `smile_slices = load_smile_slices(path)` to `load_book` / `validate_book` / `evaluate_book`) unlocks option positions with `vol_source = "smile:<slice_id>"` (where `vol` may be omitted in the input JSON and resolved directly from the OE-31 slice curve at $k = \ln(K / (S e^{(r-q)T}))$). When `--smile-slices` / `smile_slices` is omitted (`None`), any `"smile:<slice_id>"` position continues to raise `SmileHookDisabledError` verbatim; referencing a missing `<slice_id>` raises `InvalidBookError`.
- **Stickiness dynamics (`smile_stickiness`):**
  - `"sticky_strike"` *(default)*: resolves base $\sigma_0(K)$ at base forward $F_0 = S_0 e^{(r-q)T}$ and holds $\sigma_0(K)$ fixed across spot shocks while applying parallel `vol_shock_pts` ($\sigma_{\text{shock}} = \sigma_0(K) + \Delta\sigma$).
  - `"sticky_moneyness"`: under each spot shock $S_{\text{shock}} > 0$, re-evaluates the slice curve at shocked log-moneyness $k_{\text{shock}} = \ln(K / (S_{\text{shock}} e^{(r-q)T}))$ before adding parallel `vol_shock_pts`.
- **Extrapolation & thin-slice disclosure (`smile_extrapolated`):** `oe40_positions.csv` exports `vol_source`, `smile_stickiness`, and `smile_extrapolated`, setting `smile_extrapolated = true` whenever the referenced OE-31 slice has `feasibility == "thin"` (FLAT-only fallback) or base $k \notin [k_{\min}, k_{\max}]$ of the slice's training strikes.
- **Invariants & verification:** All five mandatory invariants (`INV-1..5`) propagate `smile_slices` and `smile_stickiness` across both `"sticky_strike"` and `"sticky_moneyness"` positions. Verified with `QTLAB_REQUIRE_REAL_PRICER=1` across `python/tests/test_oe40_risk.py` and `python/tests/test_oe31_smile.py`, including loading the full real-cache `outputs/oe31/oe31_slice_registry.json` (`1,504` entries: `969` `feasible` + `535` `thin`).

---

## 7. Addendum (2026-12-28, OE-70 Reliability Hardening): Durable Smile Binding, Curve Diagnostics & `INV-6`

Building on `docs/oe70_spec.md` (base `main` @ `67a749e`), `python/qtlab_research/oe40_risk.py` hardens the §7 smile-mark integration against silent model fallback, cross-slice misbinding, and hidden shocked extrapolation while keeping all default flat-book outputs and `INV-1..5` tolerances intact:

- **Immutable bound slice snapshots (`BoundSmileSlice`) & `oe40.book.v2`:** Every `vol_source = "smile:<slice_id>"` option binds a frozen `BoundSmileSlice` carrying canonical SHA-256 digest and immutable `MappingProxyType` parameter maps (`qtv_params`, `svi_params`), plus `BookSpec.bound_smile_slices`. `serialize_book` / `save_book` export self-contained `oe40.book.v2` JSON with `bound_smile_slices` and `bound_smile_digests`; `load_book` / `validate_book` verify digests and cross-check any external `smile_slices` registry.
- **Authoritative binding & pre-pricer drift guard (`SmileBindingMismatchError`):** `_evaluate_positions_batch`, `run_scenarios`, and `evaluate_book` run `_verify_book_smile_bindings` before any pricer call. Omitting `smile_slices` during downstream evaluation continues to price `sticky_moneyness` positions authoritatively from `pos.bound_smile` (eliminating silent sticky-strike fallback), while mutated/conflicting external registries or manually forged `BookSpec` objects fail fast with `SmileBindingMismatchError`.
- **Strict binding & parameter validation:** Enforces registry key == `slice_id`, `ticker == underlying`, `T > 0` (`T=0` remains flat-only), `|pos.expiry - T_years| <= 1e-6`, strict ISO `date`/`expiry` with ACT/365 consistency (`<= 1/365`), single consistent slice `date` across a book, explicit optional `valuation_date` (`valuation_date_verified`, never inferred from `valuation_label`), optional `expiry_date`, market `spot`/`rate`/`dividend`/`F` tolerances, `feasibility in {"feasible", "thin"}` (`thin` requires `FLAT`), QTV `c2 >= -1e-12`, SVI `b >= 0, |rho| < 1, sigma > 0, b*(1+|rho|) <= 2 + 1e-9`, explicit-`vol` / `flat + sticky_moneyness` conflict rejection, and raw base `w(k_base) > 0`.
- **No silent clamping & complete diagnostics:** `BoundSmileSlice.evaluate_at_k(k)` evaluates raw total variance `w(k)` directly with zero `max(w, 1e-12)` clamping; non-positive or non-finite shocked `w(k)` yields `unusable_model_input`, `ok = False`, `exact_pnl_usd = None`, and `scenario_status = "incomplete"` (keeping Taylor approximations strictly separate). Exact boundaries `k == k_min` / `k == k_max` are `in_support`; `k < k_min` or `k > k_max` emit `outside_support` + `smile_extrapolated`. `OE40Output.scenario_positions` (opt-in `oe40_scenario_positions.csv` via `--write-scenario-positions`, keeping the default 5-file output set unchanged) and `scenarios` / `risk_table` / Markdown warning summaries propagate affected counts and sorted position IDs selectively across `joint_total`, `joint_underlying`, and `isolated_total` (even when offsetting P&L nets to `0.0`).
- **Mandatory `INV-6` (`_check_inv6_model_binding`):** Added alongside `INV-1..5` (and gated in `all_passed`) together with `invariants["curve_status_summary"]`, verifying bound-slice digest integrity and bitwise shocked-vol/status parity when `smile_slices=None`. Covered by the controlled multi-slice fixture (`python/tests/fixtures/oe70_multi_slice_book.json`, `oe70_multi_slice_registry.json`) and falsification suite (`python/tests/test_oe70_reliability.py`).

---

## 8. Addendum (2026-12-28, OE-80 Multi-Expiry Arbitrage-Free Surface & Portfolio Stress): `BoundSurface`, `oe40.book.v3` & `INV-7..9`

Building on [docs/oe80_spec.md](oe80_spec.md) (local branch `options-pricing/OE-80-multi-expiry-surface-and-stress`, base `main` @ `83969e3`), `python/qtlab_research/oe40_risk.py` adds opt-in multi-expiry European surface binding while preserving all `oe40.book.v1`/`v2` flat and OE-70 smile behavior unchanged:

- **Immutable bound multi-expiry surfaces (`BoundSurface`) & `oe40.book.v3`:** European option positions with `vol_source = "surface:<surface_id>"` bind a frozen `BoundSurface` carrying a canonical SHA-256 digest (`load_surfaces`, `--surfaces`), serialized alongside `bound_surfaces` and `bound_surface_digests` in `oe40.book.v3`. Pre-pricer `_verify_book_surface_bindings` rejects switched tickers, spot/date mismatches, American exercise, or tampered digests via `SurfaceBindingMismatchError`.
- **Honest stress semantics (zero silent repair):** Base marks with unidentifiable IV stay `price_only` (priceable at zero vol shock; nonzero vol shocks emit `unusable_vol_shock_unidentified_iv` and `value_usd = None`). `sticky_moneyness` shocks moving outside `[x_mesh_min, x_mesh_max]` emit `outside_surface_support` (`value_usd = None`), and parallel vol shifts creating negative knot volatility or static arbitrage emit `invalid_stressed_surface` (`value_usd = None`) with zero silent clamping.
- **Additional surface invariants (`INV-7..9`):** Books with bound surfaces automatically run `INV-7` (exact `[0.0, 0.0]` shared-variable LP cancellation on offsetting holdings via `oe80_surface.book_lp_bounds`), `INV-8` (static bound/slope/butterfly/calendar audit of every bound surface grid), and `INV-9` (`oe40.book.v3` serialization round-trip and position-reordering digest determinism). Covered by `python/tests/test_oe80_surface_and_portfolio.py` and `python/qtlab_research/oe80_benchmark.py`.
