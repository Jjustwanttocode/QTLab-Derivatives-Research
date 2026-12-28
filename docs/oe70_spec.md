# OE-70 Frozen Pre-Analysis Specification: Durable Smile Binding, Shocked-Curve Visibility, and Model-Consistency Verification

- **Task:** `OE-70-RES` (parent `OE-70-001`). **Workstream:** `options-pricing`
- **Base:** `main` (`67a749e2069b21878193d6de861ab9cf81652594`, post-RC6), branch `options-pricing/OE-70-portfolio-risk-reliability`
- **Amends:** `docs/oe40_spec.md` §7 (and corresponding schema, invariant, and output interfaces in §2, §6, and §8). All existing `docs/oe40_spec.md` §1–§6, §8–§10 contracts for `"flat"` books, `docs/oe31_spec.md`, `docs/oe10_spec.md`, and prior milestone locks remain unchanged.
- **Unchanged Engines & Dependencies:** C++17 `bsm_pricer_cli --batch-stdin` via `BatchPricerBridge` / `PersistentPricerBridge` (`cpp/` untouched), `python/qtlab_research/oe31_smile.py` untouched, pure `numpy` + Python stdlib + `pandas` (zero `scipy`).
- **Author:** `researcher` (swarm run `f0581531-0fdb-4bcd-8096-cf2f29537320`). **Date:** 2026-12-28
- **Status:** **Proposed frozen pre-analysis specification**, paired with shared-memory proposal `PROP-OE70-SPEC`.
- **Freeze statement:** Every tolerance, exception type, canonical schema field, curve-status label, invariant predicate, and falsification test below is frozen prior to modifying `python/qtlab_research/oe40_risk.py` or `python/qtlab_research/oe60_release_demo.py`. All test portfolios are synthetic and offline; no market credentials or network calls are required.

---

## 1. Motivation and Reproduced RC6 Baseline Defects

On the merged post-RC6 baseline (`67a749e`), three silent reliability defects were reproduced against the compiled `bsm_pricer_cli` binary in the optional `docs/oe40_spec.md` §7 smile-mark hook of `python/qtlab_research/oe40_risk.py`.

### 1.1 Defect 1 — Silent Model Switch (`sticky_moneyness` -> `sticky_strike`) When `smile_slices` Is Omitted

Consider a 1-contract long European call ($M = 100$, $S_0 = K = 100$, $r = q = 0$, $T = 0.25$) marked with `vol_source = "smile:<slice_id>"`, `smile_stickiness = "sticky_moneyness"`, and a feasible QTV total-variance slice $w(k) = 0.01 - 0.02 k + 0.05 k^2$ on training support $[k_{\min}, k_{\max}] = [-0.05, +0.05]$, where $k = \ln(K / F)$ and $F = S e^{(r-q)T}$:

- **Base state (`0%` spot, `0` vol pts):** $F_0 = 100$, $k_0 = 0$, $w(0) = 0.01$, $\sigma_0 = \sqrt{w(0)/T} = 0.200000$, base value $V_0 = \$398.7761167674492$.
- **Shocked state (`+10%` spot, `0` vol pts):** $S' = F' = 110$, $k' = \ln(100/110) = -0.0953101798043249$, $w(k') = 0.012360405114803135$, $\sigma' = \sqrt{w(k')/0.25} = 0.22235471764550566$.
- **Reproduced RC6 outputs on compiled `bsm_pricer_cli` (with independent closed-form BSM cross-check):**

| Call Pattern on Validated `BookSpec` | Effective Shocked IV | Compiled `bsm_pricer_cli` Exact P&L (USD) | Closed-Form BSM Reference (USD) | `INV-1..5` Result |
| :- | --: | --: | --: | :- |
| `evaluate_book(book, bridge, smile_slices=slices)` | `0.22235471764550566` | `+$727.6677063148243` | `+$727.6677063148229` | **ALL PASS** |
| `evaluate_book(book, bridge)` (`smile_slices=None`) | `0.20000000000000000` | `+$696.6186224182750` | `+$696.6186224182750` | **ALL PASS** |
| **Silent Drift** | **`-2.2355 vol pts`** | **`-$31.0490838965493` (`-4.27%`)** | **`-$31.0490838965479`** | **Uncaught** |

**Root cause:** `validate_book(raw, smile_slices=slices)` resolved only the scalar base `pos.vol` and dropped the slice definition; `_shocked_position_vol()` then gated `sticky_moneyness` re-evaluation on `and smile_slices is not None`. Because `evaluate_book()` and `run_scenarios()` both default to `smile_slices=None`, omitting the registry silently downgraded `sticky_moneyness` to `sticky_strike` with zero error, zero warning, and all five structural invariants (`INV-1..5`) still passing (each invariant checked self-consistency within the same downgraded regime). Similarly, mutating the caller's `smile_slices` dictionary in place after `validate_book()` silently mutated scenario pricing.

### 1.2 Defect 2 — Discarded Shocked Extrapolation Status and Silent Variance Clamping

1. At the `+10%` spot shock above, $k' = -0.0953101798043249$ lies outside the training support $[-0.05, +0.05]$, yet RC6 `_shocked_position_vol()` explicitly discarded the extrapolation flag (`base_v, _ = _resolve_smile_vol(...)`), leaving `flags == ""` in `oe40_scenarios.csv` and hiding the fact that the scenario P&L relied on wing extrapolation.
2. RC6 `_resolve_smile_vol()` delegated directly to `oe31_smile.eval_slice_sigma()`, which clamps total variance via `max(float(w), 1e-12)`. Under a shock that drives raw $w(k') \le 0$ (e.g., an extrapolated QTV curve with $c_2 = 0$ and large $|c_1|$), silent clamping fabricates a tiny positive volatility $\sigma' = \sqrt{10^{-12}/T}$ instead of reporting an unusable curve evaluation.

### 1.3 Defect 3 — Unvalidated Cross-Underlying, Cross-Maturity, Market, and Parameter Bindings

RC6 `validate_book()` checked only `slice_id in smile_slices`. A 1-year option on `SYN_B` linked to a 0.25-year slice for `SYN_A` (`IV = 0.20`) passed validation without error. Registry key mismatches, ticker mismatches, expiry/date mismatches, inconsistent `spot`/`rate`/`dividend`/`F`, `"empty"` slices, non-FLAT `"thin"` slices, inverted `[k_min, k_max]`, malformed QTV/SVI parameter keys, Lee wing-bound violations, concave QTV (`c2 < 0`), non-finite parameters, zero-tenor smile slices, and non-positive raw $w(k_{\text{base}})$ were not rejected.

---

## 2. Durable Binding and Immutability Contract

### 2.1 New Exception Hierarchy

```python
class InvalidBookError(ValueError): ...
class SmileHookDisabledError(InvalidBookError): ...
class SmileBindingMismatchError(InvalidBookError): ...
```

`SmileBindingMismatchError` is a dedicated subclass of `InvalidBookError` raised whenever:
- an external `smile_slices` registry passed to `evaluate_book`, `run_scenarios`, `_evaluate_positions_batch`, or `validate_book` (on a `v2` serialized book) omits a bound `slice_id`, fails validation, or differs in canonical SHA-256 fingerprint from the bound `BoundSmileSlice`;
- embedded `bound_smile_digests` in a serialized `oe40.book.v2` document disagree with the recomputed canonical SHA-256 digest of `bound_smile_slices`; or
- a manually constructed/forged `PositionSpec` or `BookSpec` declares `vol_source = "smile:<slice_id>"` without a matching valid `BoundSmileSlice` on both `pos.bound_smile` and `book.bound_smile_slices[slice_id]` (or attaches a stray `bound_smile` to a `"flat"` position).

### 2.2 Frozen `BoundSmileSlice` Value Object and Canonical SHA-256 Fingerprint

`BoundSmileSlice` is a frozen dataclass (`@dataclass(frozen=True)`) storing an immutable, validated snapshot of one OE-31 single-expiry slice:

| Field | Type | Constraints |
| :- | :- | :- |
| `slice_id` | `str` | Non-empty string; must equal its registry key |
| `ticker` | `str` | Non-empty string; must equal `pos.underlying` |
| `date` | `str` | Strict ISO `YYYY-MM-DD` valuation date of the slice |
| `expiry` | `str` | Strict ISO `YYYY-MM-DD` expiry date; strictly `expiry > date` |
| `spot` | `float` | Finite, `> 0` |
| `rate` | `float` | Finite annualized continuous decimal |
| `dividend` | `float` | Finite annualized continuous decimal |
| `T_years` | `float` | Finite, `> 0` (ACT/365 year fraction) |
| `F` | `float` | Finite, `> 0`; consistent with $S e^{(r-q)T}$ |
| `k_min` | `float` | Finite; `k_min <= k_max` (`k_min < k_max` for `"feasible"`) |
| `k_max` | `float` | Finite |
| `feasibility` | `str` | `"feasible"` or `"thin"` only |
| `model_selected` | `str` | `"FLAT"`, `"QTV"`, or `"SVI"` (`"thin"` requires `"FLAT"`) |
| `flat_sigma` | `Optional[float]` | Required finite `> 0` when `model_selected == "FLAT"` (optional finite `> 0` or `None` otherwise) |
| `qtv_params` | `Optional[Mapping[str, float]]` | Read-only `MappingProxyType` with exact keys `{"c0", "c1", "c2"}` when `model_selected == "QTV"`, else `None` or validated immutable mapping |
| `svi_params` | `Optional[Mapping[str, float]]` | Read-only `MappingProxyType` with exact keys `{"a", "b", "rho", "m", "sigma"}` when `model_selected == "SVI"`, else `None` or validated immutable mapping |
| `sha256` | `str` | Deterministic 64-char lowercase hex SHA-256 of canonical JSON payload |

**Canonical fingerprinting (`sha256`):**
- Canonical payload dictionary `to_dict()` contains the 16 validated slice fields above (all numeric fields normalized to IEEE-754 `float` with `-0.0` normalized to `0.0`, nested parameter dicts sorted by key, `None` preserved).
- Canonical JSON serialization uses `json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")`.
- `sha256 = hashlib.sha256(canonical_bytes).hexdigest()`.
- Equality of bound snapshots is verified by both canonical field equality and exact `sha256` equality.

**Direct raw-variance evaluation (`BoundSmileSlice.evaluate_at_k(k: float)`):**
- Does **NOT** call `oe31_smile.eval_slice_sigma()` and performs **NO** `max(w, 1e-12)` clamping.
- Returns a 4-tuple `(sigma_or_None, status, extrapolated_bool, reason)`:
  1. If `not math.isfinite(k)` or `T_years <= 0.0` or `not math.isfinite(T_years)`: return `(None, "unusable_model_input", True, "non_finite_k_or_nonpositive_T")`.
  2. Support classification (exact closed interval): `in_support = (self.k_min <= k <= self.k_max)`.
  3. Raw curve evaluation:
     - `model_selected == "FLAT"`: check `flat_sigma` is finite and `> 0`; if not, return `(None, "unusable_model_input", True, "invalid_flat_sigma")`; otherwise `sigma = float(flat_sigma)` (with raw $w = \sigma^2 T > 0$).
     - `model_selected == "QTV"`: compute raw $w = c_0 + c_1 k + c_2 k^2$. If `not math.isfinite(w)` or `w <= 0.0`, return `(None, "unusable_model_input", True, f"nonpositive_total_variance: w({k:.6g})={w:.6g}")`. Else `sigma = math.sqrt(w / self.T_years)`.
     - `model_selected == "SVI"`: compute $u = k - m$, raw $w = a + b(\rho u + \sqrt{u^2 + \sigma_{\text{svi}}^2})$. If `not math.isfinite(w)` or `w <= 0.0`, return `(None, "unusable_model_input", True, f"nonpositive_total_variance: w({k:.6g})={w:.6g}")`. Else `sigma = math.sqrt(w / self.T_years)`.
     - If `not math.isfinite(sigma)` or `sigma <= 0.0`: return `(None, "unusable_model_input", True, "nonpositive_or_nonfinite_sigma")`.
  4. Status and extrapolation flag assignment for valid `sigma > 0`:
     - If `self.feasibility == "thin"`:
       - `status = "thin_slice"` if `in_support` else `"thin_slice_outside_support"`
       - `extrapolated = True` (thin slices are ALWAYS flagged extrapolated per `docs/oe40_spec.md` §7)
     - Else (`self.feasibility == "feasible"`):
       - If `in_support`: `status = "in_support"`, `extrapolated = False`, `reason = ""`
       - Else: `status = "outside_support"`, `extrapolated = True`, `reason = f"k={k:.6g} outside [{self.k_min:.6g}, {self.k_max:.6g}]"`

### 2.3 Immutable `PositionSpec` and `BookSpec` Contracts

- **`PositionSpec` additions** (preserving all existing fields and defaults):
  - `expiry_date: Optional[str] = None`
  - `bound_smile: Optional[BoundSmileSlice] = None`
  - `base_k: Optional[float] = None`
  - `base_curve_status: str = "flat"` (options with `vol_source="flat"` use `"flat"`; stock positions use `"flat"` or `"not_applicable"` — specifically stock rows carry `"not_applicable"` in curve-diagnostic columns and `"flat"` default on the dataclass if unset; smile options carry `"in_support"`, `"outside_support"`, `"thin_slice"`, or `"thin_slice_outside_support"`).
  - `base_curve_reason: str = ""`
- **`BookSpec` additions** (preserving positional compatibility for existing fields `valuation_label`, `currency`, `markets`, `positions`):
  - `valuation_date: Optional[str] = None`
  - `valuation_date_verified: bool = False`
  - `schema_version: str = BOOK_SCHEMA_VERSION`
  - `markets: Mapping[str, MarketSpec]` — wrapped in `types.MappingProxyType(dict(markets))` inside `__post_init__` via `object.__setattr__`, so caller dict mutation cannot mutate `book.markets` and `book.markets[k] = ...` raises `TypeError`.
  - `bound_smile_slices: Mapping[str, BoundSmileSlice]` — default empty `MappingProxyType({})`, wrapped in `types.MappingProxyType(dict(bound_smile_slices))` inside `__post_init__`.
  - `BookSpec.to_dict() -> Dict[str, Any]` delegating to `serialize_book(self)`.

### 2.4 Authoritative Bound Snapshot and Pre-Pricing Guard (`_verify_book_smile_bindings`)

`_verify_book_smile_bindings(book: BookSpec, smile_slices: Optional[Mapping[str, Mapping[str, Any]]] = None) -> None` MUST execute at entry to `evaluate_book`, `run_scenarios`, and `_evaluate_positions_batch` **before any pricer request is built or sent**:

1. **Forged / incomplete `BookSpec` detection:**
   - For every position with `instrument == "option"` and `vol_source.startswith("smile:")`:
     - Extract `slice_id = vol_source[len("smile:"):]`.
     - Require `isinstance(pos.bound_smile, BoundSmileSlice)` and `pos.bound_smile.slice_id == slice_id`.
     - Require `slice_id in book.bound_smile_slices` and `book.bound_smile_slices[slice_id] == pos.bound_smile` and `book.bound_smile_slices[slice_id].sha256 == pos.bound_smile.sha256`.
     - Recompute the canonical SHA-256 of `pos.bound_smile` and confirm it matches `pos.bound_smile.sha256`.
     - Confirm `pos.bound_smile.ticker == pos.underlying` and `pos.expiry is not None and pos.expiry > 0.0 and abs(pos.expiry - pos.bound_smile.T_years) <= SMILE_T_ABS_TOL`.
     - Any violation raises `SmileBindingMismatchError` before any pricer call.
   - For every position with `vol_source == "flat"` (or `instrument == "stock"`):
     - Require `pos.bound_smile is None`; otherwise raise `SmileBindingMismatchError`.
2. **Authoritative evaluation when `smile_slices is None`:**
   - Omitting `smile_slices` (`smile_slices=None`) uses `pos.bound_smile` / `book.bound_smile_slices` authoritatively. It NEVER alters `sticky_moneyness` pricing or falls back to `sticky_strike`.
3. **Strict cross-check when external `smile_slices` IS provided:**
   - For every `slice_id` referenced by any position in `book` (and every key in `book.bound_smile_slices`):
     - Require `slice_id in smile_slices`; if missing, raise `SmileBindingMismatchError`.
     - Validate and normalize `smile_slices[slice_id]` into a candidate `BoundSmileSlice` (for the referencing underlying's `MarketSpec` and position metadata); if invalid or if `candidate.sha256 != bound.sha256`, raise `SmileBindingMismatchError` before any pricer call.
4. **Preservation in invariant builders:**
   - `_check_inv1_offsetting` and `_check_inv2_doubling` MUST copy `expiry_date`, `bound_smile`, `base_k`, `base_curve_status`, `base_curve_reason` on every derived `PositionSpec`, and copy `valuation_date`, `valuation_date_verified`, `schema_version`, and `bound_smile_slices` onto the derived `BookSpec`.

---

## 3. Units, Day Count, Metadata, Market Consistency, and Frozen Validation Tolerances

### 3.1 Units and Mathematical Conventions

All inputs and derived quantities follow the repository's existing conventions (`docs/oe40_spec.md` §2–§3, `docs/oe31_spec.md` §1):
- **Time to expiry (`expiry`, `T_years`):** annualized year fraction under ACT/365 (`(expiry_date - date).days / 365.0`).
- **Interest rate (`rate`) and dividend yield (`dividend`):** annualized continuously compounded decimals.
- **Implied volatility (`vol`, `flat_sigma`, `sigma(k)`):** annualized volatility decimal; volatility shocks `vol_shock_pts` are in volatility points (`pts / 100.0`).
- **Currency:** all monetary exposures and scenario P&L values are in `book.currency` (e.g., `USD`).
- **Forward price and log-moneyness:**
  $$F = S e^{(r - q)T}, \qquad k = \ln\!\left(\frac{K}{F}\right), \qquad w(k) = \sigma(k)^2 T.$$

### 3.2 Frozen Validation Tolerance Constants

The following constants are frozen in `python/qtlab_research/oe40_risk.py` before implementation:

| Constant Name | Frozen Value | Validation Rule |
| :- | --: | :- |
| `BOOK_SCHEMA_VERSION` | `"oe40.book.v2"` | Canonical version tag for serialized books |
| `SMILE_T_ABS_TOL` | `1e-6` | `abs(pos.expiry - entry["T_years"]) <= SMILE_T_ABS_TOL` |
| `SMILE_DATE_T_TOL` | `1.0 / 365.0` | `abs(entry["T_years"] - (expiry_date - date).days / 365.0) <= SMILE_DATE_T_TOL` |
| `SMILE_SPOT_REL_TOL` | `1e-8` | `abs(mkt.spot - entry["spot"]) <= SMILE_SPOT_REL_TOL * max(1.0, abs(mkt.spot))` |
| `SMILE_RATE_ABS_TOL` | `1e-8` | `abs(mkt.rate - entry["rate"]) <= SMILE_RATE_ABS_TOL` and `abs(mkt.dividend - entry["dividend"]) <= SMILE_RATE_ABS_TOL` |
| `SMILE_F_REL_TOL` | `1e-6` | `abs(entry["F"] - F_exp) <= SMILE_F_REL_TOL * max(1.0, abs(F_exp))`, where `F_exp = S * exp((r - q) * T)` |
| `SMILE_QTV_C2_TOL` | `-1e-12` | `qtv_params["c2"] >= SMILE_QTV_C2_TOL` |
| `SMILE_SVI_LEE_TOL` | `1e-9` | `b * (1.0 + abs(rho)) <= 2.0 + SMILE_SVI_LEE_TOL` |

### 3.3 Complete Slice Binding Validation Rules (Executed in `validate_book`)

Every option position referencing `vol_source = "smile:<slice_id>"` MUST pass **all** checks below or raise `InvalidBookError` (or `SmileBindingMismatchError` where specified in §2.1):

1. **Registry key & identity:**
   - `slice_id` exists in the active registry (`smile_slices` or `v2` `bound_smile_slices`).
   - `entry` is a JSON object (`dict`).
   - `entry["slice_id"] == slice_id` (exact string equality between registry key and inner `slice_id`).
   - `entry["ticker"] == pos.underlying` (exact string equality; cross-underlying binding is strictly prohibited).
2. **Positive maturity & tenor agreement:**
   - `entry["T_years"]` is a finite number `> 0.0`.
   - `pos.expiry > 0.0` (zero-tenor `T = 0` options cannot bind to a smile slice; `"flat"` `T = 0` expired-option behavior is preserved unchanged).
   - `abs(pos.expiry - entry["T_years"]) <= SMILE_T_ABS_TOL` (`1e-6`).
3. **Strict ISO calendar dates & ACT/365 consistency:**
   - Helper `_parse_strict_iso_date(s)` accepts ONLY exact 10-character `YYYY-MM-DD` strings (`re.fullmatch(r"\d{4}-\d{2}-\d{2}", s)`) that parse as a valid calendar date via `datetime.date.fromisoformat(s)`.
   - `entry["date"]` and `entry["expiry"]` must both be strict ISO dates with `expiry_date > date` (strictly positive calendar days).
   - ACT/365 consistency: `abs(entry["T_years"] - (expiry_date - date).days / 365.0) <= SMILE_DATE_T_TOL` (`1.0 / 365.0`).
   - Optional top-level `book.valuation_date`:
     - If provided (not `None`), must be a strict ISO `YYYY-MM-DD` date; sets `book.valuation_date_verified = True`; every bound slice MUST satisfy `entry["date"] == valuation_date`.
     - If omitted (`None`), `book.valuation_date_verified = False`. **`valuation_label` is purely descriptive and is NEVER parsed as or equated to `valuation_date`.**
   - Single-date book consistency: even when `valuation_date` is omitted, all bound slices referenced in one book MUST share a single identical `entry["date"]`. Mixing slices from different valuation dates in one book raises `InvalidBookError`.
   - Optional per-position `pos.expiry_date`:
     - If provided on any option, must be a strict ISO `YYYY-MM-DD` date (and if `valuation_date` is also provided on a `"flat"` option, `pos.expiry_date >= valuation_date`).
     - If provided on a `"smile:<slice_id>"` option, MUST equal `entry["expiry"]` exactly.
4. **Market consistency:**
   - `entry["spot"]`, `entry["rate"]`, `entry["dividend"]`, and `entry["F"]` must all be finite numbers with `entry["spot"] > 0.0` and `entry["F"] > 0.0`.
   - Against `mkt = book.markets[pos.underlying]`:
     - `abs(mkt.spot - entry["spot"]) <= SMILE_SPOT_REL_TOL * max(1.0, abs(mkt.spot))`
     - `abs(mkt.rate - entry["rate"]) <= SMILE_RATE_ABS_TOL`
     - `abs(mkt.dividend - entry["dividend"]) <= SMILE_RATE_ABS_TOL`
     - With $F_{\exp} = S_{\text{entry}} \exp((r_{\text{entry}} - q_{\text{entry}}) T_{\text{entry}})$: `abs(entry["F"] - F_exp) <= SMILE_F_REL_TOL * max(1.0, abs(F_exp))`.
5. **Feasibility, support interval, and model validity:**
   - `entry["feasibility"]` MUST be `"feasible"` or `"thin"`. `"empty"` or any unknown value raises `InvalidBookError`.
   - If `entry["feasibility"] == "thin"`, `entry["model_selected"]` MUST be `"FLAT"`.
   - `entry["model_selected"]` MUST be in `("FLAT", "QTV", "SVI")`.
   - `entry["k_min"]` and `entry["k_max"]` must be finite numbers satisfying `k_min <= k_max`, and strictly `k_min < k_max` when `feasibility == "feasible"`.
   - Model parameters:
     - **`FLAT`:** `entry["flat_sigma"]` is a finite number `> 0.0`.
     - **`QTV`:** `entry["qtv_params"]` is a `dict` with exact key set `{"c0", "c1", "c2"}`, all finite numbers, and `c2 >= SMILE_QTV_C2_TOL` (`-1e-12`).
     - **`SVI`:** `entry["svi_params"]` is a `dict` with exact key set `{"a", "b", "rho", "m", "sigma"}`, all finite numbers, `b >= 0.0`, `abs(rho) < 1.0`, `sigma > 0.0`, and `b * (1.0 + abs(rho)) <= 2.0 + SMILE_SVI_LEE_TOL` (`2.0 + 1e-9`).
6. **Strict base variance positivity (no silent clamping):**
   - Compute $F_{\text{base}} = S_{\text{mkt}} \exp((r_{\text{mkt}} - q_{\text{mkt}}) T_{\text{pos}})$ and $k_{\text{base}} = \ln(K / F_{\text{base}})$.
   - Evaluate `bound_slice.evaluate_at_k(k_base)`: raw $w(k_{\text{base}})$ MUST be finite and strictly `> 0.0` (so returned `sigma` is not `None` and `> 0.0`). Otherwise raise `InvalidBookError`.

---

## 4. Ambiguous Legacy Inputs and Versioned Book Serialization (`oe40.book.v2`)

### 4.1 Schema Evolution and Backward Compatibility

Top-level JSON keys accepted by `validate_book`:
- **Required (v1 & v2):** `valuation_label`, `currency`, `markets`, `positions`.
- **Optional (v2 / OE-70):** `schema_version`, `valuation_date`, `bound_smile_slices`, `bound_smile_digests`.
- **Unknown top-level keys remain strictly rejected (`InvalidBookError`).**
- **Optional per-position option key added:** `expiry_date` (unknown position keys remain strictly rejected).

Accepted `schema_version` values:
- Omitted (legacy v1): accepted for flat books and documented smile books (requiring external `smile_slices` if any position uses `vol_source = "smile:<slice_id>"`).
- `"oe40.book.v2"`: accepted for both flat books and self-contained smile books embedding `bound_smile_slices` and `bound_smile_digests`.
- Any other value (including non-string or unknown version string): raises `InvalidBookError`.

### 4.2 Serialization API (`serialize_book`, `save_book`, `BookSpec.to_dict`)

- `serialize_book(book: BookSpec) -> Dict[str, Any]` returns a deterministic JSON-serializable dictionary with:
  - `schema_version = BOOK_SCHEMA_VERSION` (`"oe40.book.v2"`),
  - `valuation_label`, `valuation_date` (when present), `currency`, `markets`, `positions`,
  - for each option with `vol_source = "smile:<slice_id>"`, `"vol"` is **omitted** in the serialized position object (so reloading never collides with the explicit-`vol` ambiguity rule), while `"vol_source"`, `"smile_stickiness"`, and optional `"expiry_date"` are preserved,
  - `bound_smile_slices`: `{slice_id: bound_slice.to_dict()}` (sorted by `slice_id`),
  - `bound_smile_digests`: `{slice_id: bound_slice.sha256}` (sorted by `slice_id`).
- `save_book(book: BookSpec, path: Path | str) -> Path` writes UTF-8 LF-normalized JSON (`indent=2, sort_keys=True, allow_nan=False`).
- **Digest & external-registry verification on `v2` load:**
  - If `bound_smile_slices` or `bound_smile_digests` is present, both must be dicts with matching keys for all embedded slices; each embedded slice is validated, converted to `BoundSmileSlice`, and its recomputed `sha256` must match `bound_smile_digests[slice_id]` (any tamper raises `SmileBindingMismatchError`).
  - If `smile_slices` is ALSO passed alongside a `v2` book with embedded slices, every bound slice must exist in `smile_slices` and yield an identical canonical `sha256` (any mismatch raises `SmileBindingMismatchError`).
  - Reloading a saved `v2` book with `load_book(path)` (`smile_slices=None`) restores the identical `BookSpec`, `BoundSmileSlice` objects, `valuation_date_verified`, and bitwise-identical pricing and scenario outputs.

### 4.3 Ambiguous Input Precedence Rules (Frozen Order)

For each option position in `validate_book`:
1. **`SmileHookDisabledError` checked FIRST:** If `vol_source` starts with `"smile:"` and neither external `smile_slices` nor embedded `v2` `bound_smile_slices` is available, raise `SmileHookDisabledError` **before** checking explicit-`vol` conflict. This preserves backward compatibility with existing tests verifying that `"smile:<slice_id>"` is rejected with `SmileHookDisabledError` when the registry is omitted.
2. **Explicit `"vol"` with `vol_source = "smile:<slice_id>"` rejected:** Once the smile hook is active, supplying an explicit `"vol"` field on a `"smile:<slice_id>"` option raises `InvalidBookError` (prevents silent conflict between manual flat vol and curve-resolved vol).
3. **`vol_source = "flat"` with `smile_stickiness = "sticky_moneyness"` rejected:** Raises `InvalidBookError` (moneyness stickiness requires a smile curve).

---

## 5. Curve Status, Shocked Extrapolation, and Partial-Result Visibility

### 5.1 Distinct Curve-Status and Failure Taxonomy

Every position × scenario evaluation tracks **base curve status** and **shocked curve status** separately and NEVER conflates priceable stress estimates with unpriceable failures:

| Category | `base_curve_status` / `shocked_curve_status` | Position/Scenario `flags` | `priceable_status` | `ok` | Exact Repricing Behavior |
| :- | :- | :- | :- | :- | :- |
| Stock | `not_applicable` | *(none unless `invalid_spot`)* | `priceable` | `True` | Priced at $q_i S'$ |
| Flat option (valid) | `flat` | *(edge flags e.g. `expired_position`, `zero_vol_boundary`, `undefined_greek`)* | `priceable` | `True` | Priced via C++ engine |
| Feasible smile, $k \in [k_{\min}, k_{\max}]$ | `in_support` | *(none from curve)* | `priceable` | `True` | Priced via C++ engine |
| Feasible smile, $k \notin [k_{\min}, k_{\max}]$ with raw $w(k) > 0$ | `outside_support` | `smile_extrapolated` | `priceable` | `True` | Priced via C++ engine; flagged stress estimate (`flagged_stress_estimate_ids`) |
| Thin slice (`FLAT`), $k \in [k_{\min}, k_{\max}]$ | `thin_slice` | `thin_slice`, `smile_extrapolated` | `priceable` | `True` | Priced via C++ engine; flagged stress estimate (`flagged_stress_estimate_ids`) |
| Thin slice (`FLAT`), $k \notin [k_{\min}, k_{\max}]$ | `thin_slice_outside_support` | `thin_slice`, `smile_extrapolated` | `priceable` | `True` | Priced via C++ engine; flagged stress estimate (`flagged_stress_estimate_ids`) |
| Raw $w(k) \le 0$ or non-finite curve eval under shock | `unusable_model_input` | `unusable_model_input` | `unusable_model_input` | `False` | **Not priced**; `value_usd=None`, `exact_pnl_usd=None`, `scenario_status="incomplete"` |
| Parallel shock drives $\sigma' < 0$ | *(base/shocked curve status preserved)* | `invalid_vol_shock` | `invalid_vol_shock` | `False` | **Not priced**; `value_usd=None`, `exact_pnl_usd=None`, `scenario_status="incomplete"` |
| $S' \le 0$ or non-finite | *(unchanged / `invalid_spot`)* | `invalid_spot` | `invalid_spot` | `False` | **Not priced**; `value_usd=None`, `exact_pnl_usd=None`, `scenario_status="incomplete"` |
| Engine returns `ok=False` | *(curve status preserved)* | `pricing_failure` | `pricing_failure` | `False` | `value_usd=None`, `exact_pnl_usd=None`, `scenario_status="incomplete"` |

`priceable_status` takes values strictly in `{"priceable", "unusable_model_input", "invalid_vol_shock", "invalid_spot", "pricing_failure"}`. Flagged stress estimates (`outside_support`, `thin_slice`, `thin_slice_outside_support`) remain `priceable_status = "priceable"` and are explicitly tracked through `flags`, `n_flagged_stress_estimates`, and `flagged_stress_estimate_ids`.

**Key boundary rules:**
- Exact endpoints `k == k_min` and `k == k_max` are **`in_support`** on a `"feasible"` slice (closed interval `[k_min, k_max]`). `k_min - 1e-9` and `k_max + 1e-9` are **`outside_support`**.
- Under `sticky_strike`, shocked curve evaluation holds $\sigma_0(K)$ fixed at $k_{\text{base}}$ (so `k_shocked = k_base` and `shocked_curve_status = base_curve_status`), then applies additive parallel `vol_shock_pts`.
- Under `sticky_moneyness`, whenever $S' \ne S_0$ (including `explicit_spot_override` in `_evaluate_positions_batch`), the bound slice is re-evaluated at $k_{\text{shocked}} = \ln(K / (S' e^{(r-q)T}))$ via `pos.bound_smile.evaluate_at_k(k_shocked)` BEFORE applying additive parallel `vol_shock_pts`. If `evaluate_at_k` returns `None`, the position is immediately marked `unusable_model_input` (`ok = False`) rather than clamped or priced.
- **Base-extrapolated position moving back into support under shock:** When a `sticky_moneyness` position starts `outside_support` at base and moves `in_support` under a spot shock, `n_base_smile_extrapolated` and `base_smile_extrapolated_ids` preserve the base-mark extrapolation disclosure while `scenario_status` and `flags` reflect the shocked evaluation state; downstream consumers evaluating scenario P&L (`V_shocked - V_base`) should therefore inspect `n_base_smile_extrapolated` alongside `scenario_status`.

### 5.2 Propagation Across All Outputs

1. **Base Positions (`oe40_positions.csv`) and Risk Table (`oe40_risk_table.csv` / `.md`):**
   - `_evaluate_positions_batch` emits `"smile_extrapolated"` and `"thin_slice"` into position `flags` and records `base_k`, `base_curve_status`, and `base_curve_reason`.
   - `build_risk_table` adds per-underlying and cross-underlying columns: `n_smile_extrapolated`, `smile_extrapolated_ids`, `n_thin_slice`, `thin_slice_ids`, `n_unreliable_marks`, `unreliable_mark_ids` (where an unreliable/flagged mark is any base position with `smile_extrapolated`, `thin_slice`, or `not ok`).
   - `render_risk_table_markdown` appends a clear Markdown warning summary section whenever any base mark is flagged or incomplete.
2. **Per-Position Scenario Diagnostics (`OE40Output.scenario_positions`):**
   - `OE40Output` adds `scenario_positions: pd.DataFrame` containing one row per `(spot_shock_pct, vol_shock_pts, position)` with columns including:
     `spot_shock_pct`, `vol_shock_pts`, `id`, `underlying`, `instrument`, `slice_id`, `stickiness_rule`, `k_base`, `k_shocked`, `k_min`, `k_max`, `vol_base`, `vol_shocked`, `base_curve_status`, `shocked_curve_status`, `reason`, `priceable_status`, `flags`, `ok`.
   - `write_outputs(out, out_dir, include_scenario_positions: bool = False)` continues to emit the exact 5 standard files by default (`oe40_positions.csv`, `oe40_risk_table.csv`, `oe40_risk_table.md`, `oe40_scenarios.csv`, `oe40_invariants.json`) to preserve existing file-set and bitwise-determinism tests; CLI flag `--write-scenario-positions` (or `include_scenario_positions=True`) additionally writes `oe40_scenario_positions.csv`.
3. **Scenario Aggregates (`oe40_scenarios.csv`) Across `joint_total`, `joint_underlying`, and `isolated_total`:**
   - Every scenario aggregate row carries:
     - `n_base_smile_extrapolated`, `base_smile_extrapolated_ids`
     - `n_shocked_smile_extrapolated`, `shocked_smile_extrapolated_ids`
     - `n_thin_slice`, `thin_slice_ids`
     - `n_unusable_model_inputs`, `unusable_model_input_ids`
     - `n_pricing_failures`, `pricing_failure_ids`
     - `n_invalid_vol_shocks`, `invalid_vol_shock_ids`
     - `n_flagged_stress_estimates`, `flagged_stress_estimate_ids`
     - `scenario_status` (`"ok" | "flagged" | "incomplete"`: `"incomplete"` if any position in the slice has `ok=False`, else `"flagged"` if any shocked position is flagged extrapolated/thin, else `"ok"`)
     - `curve_diagnostics_json` (canonical sorted JSON object summarizing affected counts and IDs)
   - **Isolation rule:** In `joint_underlying`, only the underlying owning the affected position(s) carries its flags/IDs. In `isolated_total` (`shocked_underlying = u`), unshocked underlyings $v \ne u$ are held at base `(0, 0)`, so shocked extrapolation on $v$ NEVER leaks into $u$'s isolated shock (and shocked extrapolation on $u$ appears ONLY when $u$ is shocked).
   - **Non-cancellation rule:** Offsetting long/short positions whose P&L nets to exact `0.0` MUST STILL propagate all warning flags, counts, and affected position IDs into `oe40_scenarios.csv` and `oe40_risk_table.csv`.
   - **Partial-result & Taylor separation rule:** If any component fails (`unusable_model_input`, `invalid_vol_shock`, `invalid_spot`, `pricing_failure`), whole-slice `exact_pnl_usd = None` and `scenario_status = "incomplete"` (never zero-filled). Taylor columns (`taylor1_pnl_usd`, `taylor2_pnl_usd`, `exact_pnl_taylor_eligible_usd`) remain strictly separate and never fill in for missing exact repricing; any position with `vol_shocked is None` is excluded from Taylor and listed in `taylor_excluded_ids`.
4. **Integrated Release Demo (`oe60_release_demo.py`):**
   - Preserves every existing key in `demo_summary.json` and adds under `oe40_portfolio_risk`: `base_curve_status`, `valuation_date`, `valuation_date_verified`, `n_base_smile_extrapolated`, `n_shocked_smile_extrapolated_scenarios`, `shocked_extrapolated_position_ids`, `model_binding_verified`, `invariants.INV-6` (nested under `invariants`, matching `oe60_release_demo.py` and `docs/oe60_release_report.md` §6), and on each extreme scenario entry: `flags`, `scenario_status`, and affected counts. `demo_report.md` renders these fields explicitly.

---

## 6. Model-Consistency Invariant (`INV-6`)

All five original invariants (`INV-1..5`) remain intact with unchanged frozen tolerances (`docs/oe40_spec.md` §6). OE-70 adds **`INV-6` (`_check_inv6_model_binding`)**, recorded in `invariants["INV-6"]` and included in `invariants["all_passed"]`:

1. **Binding integrity check:** Verifies `_verify_book_smile_bindings(book, smile_slices=smile_slices)` succeeds, every `smile:*` position has a valid `BoundSmileSlice` whose recomputed SHA-256 equals `bound_smile.sha256` and matches `book.bound_smile_slices[slice_id].sha256`, and no `flat`/stock position carries a `bound_smile`.
2. **Omitted-registry parity check (`smile_slices=None`):** Re-resolves shocked volatilities and curve statuses across all 35 `(spot_shock_pct, vol_shock_pts)` scenarios using ONLY `book` (`smile_slices=None`) and compares every position × scenario against the primary `run_scenarios` outputs:
   - Exact volatility parity: `max_vol_abs_diff == 0.0` (tolerance `0.0`), including exact agreement on `None` (`unusable_model_input`) states.
   - Exact curve-status and flag parity (`shocked_curve_status`, `priceable_status`, `smile_extrapolated`).
3. **Anti-silent-downgrade check:** For any `sticky_moneyness` smile position where a non-zero spot shock produces a distinct valid `vol_shocked != _shocked_vol(pos.vol, vol_pts)` on the bound curve, verifies that the evaluated scenario row actually used the bound curve's shocked vol rather than reverting to `sticky_strike` (directly catching Defect 1 even when `INV-1..5` all pass).
4. **Summary metadata:** `invariants["curve_status_summary"]` records `valuation_date`, `valuation_date_verified`, `n_bound_slices`, bound slice digests, base curve status counts/IDs, and shocked extrapolation / unusable-input counts/IDs across the 35-scenario grid.

---

## 7. Pre-Frozen Falsification and Verification Plan (`python/tests/test_oe70_reliability.py`)

Implementation follows a **Red-First** discipline: before modifying `oe40_risk.py`, tests reproducing Defects 1–3 MUST run and fail against unmodified RC6 (`67a749e`), with the exact failing output recorded.

### 7.1 Controlled Multi-Slice Offline Fixture (`oe70_multi_slice_book.json` + `oe70_multi_slice_registry.json`)

- Two underlyings (`SYN_A`, `SYN_B`) with a single consistent slice valuation date and explicit `valuation_date`.
- At least **two independent single-expiry slices** for `SYN_A` ($T = 0.25$ and $T = 0.50$, explicitly **no** multi-expiry surface fitting or interpolation across expiries).
- Required position roles in one book:
  1. At least one `"flat"` position on `SYN_B` (isolates unshocked/flat underlying behavior).
  2. At least one short smile position on `SYN_A` (verifies signed-quantity P&L and offsetting behavior).
  3. At least one smile position starting `in_support` at base ($k_0 \in [k_{\min}, k_{\max}]$) and crossing to `outside_support` **only after a spot shock**.
  4. At least one `sticky_moneyness` position staying `in_support` under a spot shock whose shocked P&L would silently drift if `smile_slices=None` dropped the curve.

### 7.2 Mandatory Test Matrix (Gating on Real Compiled `bsm_pricer_cli`, `QTLAB_REQUIRE_REAL_PRICER=1`)

| Test ID | Target Contract | Expected Outcome |
| :- | :- | :- |
| `T-OE70-01` | RC6 probe (`S=K=100, T=0.25`, QTV `0.01-0.02k+0.05k^2`, `[-0.05,0.05]`, `sticky_moneyness`) with `smile_slices=None` | Exact P&L at `+10%/0` equals `+$727.667706...` (matches analytic BSM within `1e-10`), NOT `+$696.618622...`; `"smile_extrapolated"` surfaced in `scenarios` and `scenario_positions` |
| `T-OE70-02` | Independent closed-form European BSM cross-check across all 35 scenarios | Matches compiled `bsm_pricer_cli` across all 35 scenarios on European smile + flat positions within `1e-10` USD |
| `T-OE70-03` | `BatchPricerBridge` vs `PersistentPricerBridge` parity + position permutation invariance | Bitwise-identical aggregate P&L, risk table, and sorted warning IDs/counts |
| `T-OE70-04` | Post-validation mutation of caller `smile_slices` / `markets` dicts | Pricing unchanged when `smile_slices=None`; raises `SmileBindingMismatchError` when mutated `smile_slices` is passed; `book.markets[k] = ...` raises `TypeError` |
| `T-OE70-05` | `oe40.book.v2` `serialize_book` / `save_book` / `load_book` round trip | Reloads with `smile_slices=None` with identical digests and bitwise-identical outputs; tampered slice or digest raises `SmileBindingMismatchError`; mismatched external `smile_slices` raises `SmileBindingMismatchError` |
| `T-OE70-06` | Cross-underlying, cross-maturity, registry-key, date, ACT/365, and market tolerance rejections | All mismatches beyond frozen tolerances raise `InvalidBookError` (`SYN_B` 1y -> `SYN_A` 0.25y rejected; mixed slice dates rejected) |
| `T-OE70-07` | Explicit `valuation_date` vs purely descriptive `valuation_label` + `pos.expiry_date` | `valuation_label="2025-01-08"` without `valuation_date` sets `valuation_date_verified=False`; mismatched `valuation_date` or `pos.expiry_date` raises `InvalidBookError` |
| `T-OE70-08` | Ambiguous inputs & precedence | `smile:*` without registry raises `SmileHookDisabledError` even if `"vol"` is also present; `smile:*` with registry + explicit `"vol"` raises `InvalidBookError`; `flat` + `sticky_moneyness` raises `InvalidBookError`; `T=0` smile raises `InvalidBookError` (`T=0` flat still accepted) |
| `T-OE70-09` | Support boundary precision | Exact `k == k_min` and `k == k_max` -> `in_support` (`extrapolated=False`); `k_min - 1e-9` and `k_max + 1e-9` -> `outside_support` (`extrapolated=True`) |
| `T-OE70-10` | `thin`, `empty`, invalid QTV/SVI params, non-finite inputs, raw $w(k_{\text{base}}) \le 0$ | `thin` with `FLAT` accepted & always flagged `thin_slice` + `smile_extrapolated` (`thin_slice` vs `thin_slice_outside_support`); `empty`, `thin` with `QTV`/`SVI`, `c2 < -1e-12`, SVI Lee/domain violations, extra/missing param keys, NaN/Inf, and $w(k_{\text{base}}) \le 0$ all raise `InvalidBookError` |
| `T-OE70-11` | Shocked raw $w(k') \le 0$ (`unusable_model_input`) | NOT clamped to `1e-12`; sets `ok=False`, `value_usd=None`, `exact_pnl_usd=None`, `scenario_status="incomplete"`, `unusable_model_input_ids` populated; Taylor remains separate |
| `T-OE70-12` | Selective shock isolation & offsetting-P&L non-cancellation | `joint_underlying` and `isolated_total` flag ONLY affected underlyings/groups; offsetting `(+q, -q)` with `exact_pnl_usd == 0.0` still propagates all warning flags/counts/IDs |
| `T-OE70-13` | Manually forged `BookSpec` / `PositionSpec` rejection | `PositionSpec(..., vol_source="smile:...", bound_smile=None)` rejected with `SmileBindingMismatchError` before any pricer call |
| `T-OE70-14` | `INV-6` model-consistency check & `OE-60` demo propagation | `INV-6` passes on valid books, fails if shocked outputs drift from bound curve (even when `INV-1..5` pass); `oe60_release_demo` preserves all prior keys and surfaces new OE-70 reliability fields |

---

## 8. Preserved Disclosures, Scope Boundaries, and Limitations

1. **Single-expiry scope only:** Multiple independent single-expiry slices for the same underlying (e.g., $T = 0.25$ and $T = 0.50$) may coexist in one book, each strictly bound to positions matching its exact maturity and expiry date. OE-70 does **not** perform calendar interpolation, multi-expiry surface fitting, or local-volatility calibration.
2. **Preserved OE-40 limitations:** Instantaneous spot and parallel volatility shocks only (no theta decay, rate shocks, or dividend shocks); continuous dividend yield; American CRR $N=500$ lattice noise and `INV-4` smooth-region caveats remain as documented in `docs/oe40_spec.md` and `docs/oe40_note.md`.
3. **Preserved cross-milestone disclosures (unchanged by OE-70):**
   - `OE-10`: untuned `T5` overall false-alarm miss (`545/1,961 = 27.79% > 10%`; `0/445` near-ATM) and `T8` quote-noise blind spot (`36/2,882 = 1.25%` American).
   - `OE-31`: `dates_previously_inspected = true`, single-expiry scope, `SVI` failure accounting (`222 + 2 = 224` affected), zero `scipy`.
   - `OE-21`: strictly exploratory status (`promotion_of_097_authorized = false`, §8 seal `feae6d3372a754c7e8914f64b40038f56f39bc04eea86bae109314a9e1df7b88`).
   - `OE-30`: `MSTR` `no_data`, unknown `quote_size`/`last_quote_time`, zero vendor IV/Greeks leakage.
   - `OE-50` / `OE-51`: non-PIT discrete-dividend disclosure and explicit no-American-MC boundary (`T10`).
   - No fair-value or trading-edge claim is made.
