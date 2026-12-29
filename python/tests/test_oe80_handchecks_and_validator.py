"""Comprehensive pytest suite for OE-80 independent validator, exact vertex enumerator,
Section A.3 hand checks, interpolation counterexamples, and 6-family benchmark fixtures.
"""

from __future__ import annotations

import copy
import inspect
import json
import math

import numpy as np
import pytest

from qtlab_research import oe80_fixtures as fix
from qtlab_research import oe80_validator as val


# ---------------------------------------------------------------------------
# 1. Dependency Isolation & Hygiene
# ---------------------------------------------------------------------------

def test_validator_is_strictly_dependency_free():
    src = inspect.getsource(val)
    forbidden = (
        "import scipy",
        "from scipy",
        "import cvxpy",
        "from cvxpy",
        "oe80_surface",
        "oe80_lp_qp",
        "oe40_risk",
        "oe31_smile",
    )
    for token in forbidden:
        # Check non-docstring lines so docstring comments mentioning exclusion don't false-trigger
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                assert token not in stripped, f"Forbidden import {token!r} in oe80_validator.py: {stripped}"

    src_fix = inspect.getsource(fix)
    for line in src_fix.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import ", "from ")):
            for pkg in ("scipy", "cvxpy", "oe80_surface", "oe80_lp_qp", "oe40_risk"):
                assert pkg not in stripped, f"Forbidden import {pkg!r} in oe80_fixtures.py: {stripped}"


# ---------------------------------------------------------------------------
# 2. Independent Reference Pricers (BSM & Merton Jump-Diffusion)
# ---------------------------------------------------------------------------

def test_bsm_reference_pricer_identities_and_no_arbitrage():
    assert val.bsm_norm_call(0.0, 0.5, 0.25) == 1.0
    assert val.bsm_norm_call(0.85, 0.0, 0.25) == pytest.approx(0.15, abs=1e-15)
    assert val.bsm_norm_call(1.15, 0.0, 0.25) == 0.0
    assert val.bsm_norm_call(1.0, 1.0, 0.0) == 0.0

    # Put-call parity check in dollars: C - P = D*(F - K)
    S, K, T, r, q, sigma = 123.4, 115.0, 0.75, 0.045, 0.018, 0.27
    D = math.exp(-r * T)
    F = S * math.exp((r - q) * T)
    C = val.bsm_call_price(S, K, T, r, q, sigma)
    P = val.bsm_put_price(S, K, T, r, q, sigma)
    assert (C - P) == pytest.approx(D * (F - K), abs=1e-12)

    # Full grid zero-arbitrage check
    x_grid = np.linspace(0.55, 1.65, 25)
    T_grid = np.array([7 / 365, 30 / 365, 90 / 365, 180 / 365, 365 / 365, 730 / 365])
    c_grid = np.array([[val.bsm_norm_call(float(x), float(t), 0.22) for x in x_grid] for t in T_grid])
    audit = val.audit_call_grid(x_grid, T_grid, c_grid)
    assert audit["ok"] is True
    assert audit["max_total_viol"] <= 1e-12


def test_merton_jump_diffusion_identities_and_no_arbitrage():
    # Reduces identically to BSM when lam = 0
    for x in (0.75, 1.0, 1.25):
        c_m = val.merton_jump_norm_call(x, 0.5, 0.20, lam=0.0, mu_j=-0.1, sigma_j=0.15)
        c_b = val.bsm_norm_call(x, 0.5, 0.20)
        assert c_m == pytest.approx(c_b, abs=1e-14)

    # Martingale property at x = 0: c(0, T) = 1.0
    assert val.merton_jump_norm_call(0.0, 1.0, 0.16, 1.2, -0.12, 0.18) == 1.0
    assert val.merton_jump_norm_call(0.85, 0.0, 0.16, 1.2, -0.12, 0.18) == pytest.approx(0.15, abs=1e-15)

    # Strictly arbitrage-free across wide strike & maturity grid
    x_grid = np.linspace(0.55, 1.65, 25)
    T_grid = np.array([14 / 365, 35 / 365, 90 / 365, 180 / 365, 365 / 365, 540 / 365])
    c_grid = np.array([
        [val.merton_jump_norm_call(float(x), float(t), 0.16, 1.2, -0.12, 0.18, n_terms=60) for x in x_grid]
        for t in T_grid
    ])
    audit = val.audit_call_grid(x_grid, T_grid, c_grid)
    assert audit["ok"] is True
    assert audit["max_total_viol"] <= 1e-12

    # Distinct from flat BSM: ATM matched BSM cannot match deep OTM wing
    c_atm = val.merton_jump_norm_call(1.0, 0.25, 0.16, 1.2, -0.12, 0.18)
    # Find flat BSM sigma matching ATM
    lo, hi = 0.05, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if val.bsm_norm_call(1.0, 0.25, mid) < c_atm:
            lo = mid
        else:
            hi = mid
    sig_atm = 0.5 * (lo + hi)
    c_wing_merton = val.merton_jump_norm_call(0.75, 0.25, 0.16, 1.2, -0.12, 0.18)
    c_wing_bsm = val.bsm_norm_call(0.75, 0.25, sig_atm)
    assert abs(c_wing_merton - c_wing_bsm) > 1e-3


# ---------------------------------------------------------------------------
# 3. Put-Call Parity Bid/Ask Direction & All 11 Validator Rejection Reasons
# ---------------------------------------------------------------------------

def test_put_call_parity_preserves_bid_ask_direction():
    bundle, _ = fix.generate_tiny_exact_bundle()
    res = val.validate_quote_bundle_and_normalize(bundle)
    assert res["ok"] is True

    puts = [q for q in res["normalized_quotes"] if q["option_type"] == "put"]
    assert len(puts) > 0
    for q in puts:
        df = q["D"] * q["F"]
        expected_c_bid = q["bid"] / df + 1.0 - q["x"]
        expected_c_ask = q["ask"] / df + 1.0 - q["x"]
        assert q["c_bid"] == pytest.approx(expected_c_bid, abs=1e-14)
        assert q["c_ask"] == pytest.approx(expected_c_ask, abs=1e-14)
        assert q["c_bid"] <= q["c_ask"]


def test_validator_rejects_all_required_error_categories():
    base_bundle, _ = fix.generate_tiny_exact_bundle()
    assert val.validate_quote_bundle_and_normalize(base_bundle)["ok"] is True

    # 1. unsupported_exercise
    b = copy.deepcopy(base_bundle)
    b["exercise"] = "american"
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "unsupported_exercise"

    # 2. discrete_dividend_rejected (both dividend_model and cash_dividends)
    b = copy.deepcopy(base_bundle)
    b["dividend_model"] = "discrete_cash"
    b["cash_dividends"] = [{"ex_date": "2025-04-01", "amount": 1.0}]
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "discrete_dividend_rejected"

    # 3. unknown_split_basis
    b = copy.deepcopy(base_bundle)
    b["split_basis_status"] = "unknown"
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "unknown_split_basis"

    # 4. mixed_ticker
    b = copy.deepcopy(base_bundle)
    b["quotes"][0]["ticker"] = "DIFFERENT"
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "mixed_ticker"

    # 5. mixed_date
    b = copy.deepcopy(base_bundle)
    b["quotes"][0]["valuation_date"] = "2025-03-15"
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "mixed_date"

    # 6. crossed_quotes
    b = copy.deepcopy(base_bundle)
    b["quotes"][0]["bid"] = b["quotes"][0]["ask"] + 0.25
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "crossed_quotes"

    # 7. parity_conflict
    b = copy.deepcopy(base_bundle)
    # Shift put quote way above paired call at same (expiry, strike)
    b["quotes"][1]["bid"] += 5.0
    b["quotes"][1]["ask"] += 5.0
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "parity_conflict"

    # 8a. sub_intrinsic_or_super_upper (ask below intrinsic for ITM call x=0.90)
    b = copy.deepcopy(base_bundle)
    b["quotes"][0]["bid"] = 1.0
    b["quotes"][0]["ask"] = 2.0  # intrinsic is ~10.0!
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "sub_intrinsic_or_super_upper"

    # 8b. sub_intrinsic_or_super_upper (bid above D*F upper bound)
    b = copy.deepcopy(base_bundle)
    df0 = b["expiries"][0]["D"] * b["expiries"][0]["F"]
    b["quotes"][0]["bid"] = df0 * 1.05
    b["quotes"][0]["ask"] = df0 * 1.10
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "sub_intrinsic_or_super_upper"

    # 9. thin_expiry
    b = copy.deepcopy(base_bundle)
    e0 = b["expiries"][0]["expiry_date"]
    drop_k = b["quotes"][0]["strike"]
    b["quotes"] = [q for q in b["quotes"] if not (q["expiry_date"] == e0 and q["strike"] == drop_k)]
    r = val.validate_quote_bundle_and_normalize(b, min_strikes_per_expiry=3)
    assert not r["ok"] and r["rejection_reason"] == "thin_expiry"

    # 10. non_finite
    b = copy.deepcopy(base_bundle)
    b["quotes"][0]["ask"] = float("nan")
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "non_finite"

    # 11. invalid_domain (bad ISO date, unsorted expiries, wrong currency)
    b = copy.deepcopy(base_bundle)
    b["valuation_date"] = "03/14/2025"
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "invalid_domain"

    b = copy.deepcopy(base_bundle)
    b["expiries"] = list(reversed(b["expiries"]))
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "invalid_domain"

    b = copy.deepcopy(base_bundle)
    b["currency"] = "EUR"
    r = val.validate_quote_bundle_and_normalize(b)
    assert not r["ok"] and r["rejection_reason"] == "invalid_domain"


# ---------------------------------------------------------------------------
# 4. Grid, Cell, and Quote-Fit Auditors
# ---------------------------------------------------------------------------

def test_audit_call_grid_catches_each_violation_type_with_exact_locators():
    x = np.array([0.85, 1.00, 1.15])
    T = np.array([0.25, 0.50])
    c_clean = np.array([[val.bsm_norm_call(float(xv), float(tv), 0.25) for xv in x] for tv in T])
    assert val.audit_call_grid(x, T, c_clean)["ok"] is True

    # Bound violation (below intrinsic at m=0, j=0 where intrinsic=0.15)
    c_bad = c_clean.copy()
    c_bad[0, 0] = 0.14
    aud = val.audit_call_grid(x, T, c_bad)
    assert not aud["ok"]
    assert aud["max_bound_viol"] == pytest.approx(0.01, abs=1e-12)
    assert (0, 0) in [(v["m"], v["j"]) for v in aud["bound_violations"]]

    # Left-anchor slope violation: c[0, 0] > 1.0 gives positive anchor slope > 0
    c_bad = c_clean.copy()
    c_bad[0, 0] = 1.02
    aud = val.audit_call_grid(x, T, c_bad)
    assert not aud["ok"]
    assert aud["max_slope_viol"] > 0.02
    assert (0, 0) in [(v["m"], v["j"]) for v in aud["slope_violations"]]

    # Calendar violation: c[1, 1] < c[0, 1]
    c_bad = c_clean.copy()
    c_bad[1, 1] = c_bad[0, 1] - 0.005
    aud = val.audit_call_grid(x, T, c_bad)
    assert not aud["ok"]
    assert aud["max_calendar_viol"] == pytest.approx(0.005, abs=1e-12)
    assert (0, 1) in [(v["m"], v["j"]) for v in aud["calendar_violations"]]


def test_audit_interpolated_cells_and_quote_fit():
    # Bilinear interpolation in (x, sqrt(T)) of convex BSM knots must pass dense cell audit!
    x_grid = np.array([0.80, 0.90, 1.00, 1.10, 1.25])
    T_grid = np.array([0.10, 0.30, 0.70, 1.20])
    sT_grid = np.sqrt(T_grid)
    c_grid = np.array([[val.bsm_norm_call(float(xv), float(tv), 0.25) for xv in x_grid] for tv in T_grid])

    def bilinear_sqrtT(xv: float, tv: float) -> float:
        st = math.sqrt(tv)
        m = int(np.searchsorted(sT_grid, st, side="right")) - 1
        m = max(0, min(len(T_grid) - 2, m))
        j = int(np.searchsorted(x_grid, xv, side="right")) - 1
        j = max(0, min(len(x_grid) - 2, j))
        wt = (st - sT_grid[m]) / (sT_grid[m + 1] - sT_grid[m])
        wx = (xv - x_grid[j]) / (x_grid[j + 1] - x_grid[j])
        return float(
            (1 - wt) * ((1 - wx) * c_grid[m, j] + wx * c_grid[m, j + 1])
            + wt * ((1 - wx) * c_grid[m + 1, j] + wx * c_grid[m + 1, j + 1])
        )

    cell_aud = val.audit_interpolated_cells(x_grid, T_grid, bilinear_sqrtT, n_sub=5, tol=1e-10)
    assert cell_aud["ok"] is True
    assert cell_aud["max_total_viol"] <= 1e-12

    # Quote-fit auditor: exact truth gets 100% coverage; shifted eval catches misses in norm/usd/spread
    bundle, truth = fix.generate_tiny_exact_bundle()
    norm = val.validate_quote_bundle_and_normalize(bundle)
    sig = truth["params"]["sigma"]
    fit_ok = val.audit_quote_fit(norm["normalized_quotes"], lambda xv, tv: val.bsm_norm_call(xv, tv, sig))
    assert fit_ok["ok"] is True
    assert fit_ok["coverage_fraction"] == 1.0
    assert fit_ok["max_miss_norm"] == 0.0

    fit_bad = val.audit_quote_fit(norm["normalized_quotes"], lambda xv, tv: val.bsm_norm_call(xv, tv, sig) + 0.05)
    assert fit_bad["ok"] is False
    assert fit_bad["n_violations"] == len(norm["normalized_quotes"])
    assert fit_bad["max_miss_norm"] > 0.04
    assert fit_bad["max_miss_usd"] > 3.5
    assert fit_bad["max_miss_spread"] > 4.0


# ---------------------------------------------------------------------------
# 5. Exact Combinatorial Vertex Enumerator
# ---------------------------------------------------------------------------

def test_vertex_enumerator_analytic_2d_infeasible_and_unbounded():
    # 2D LP: min -3x - 2y s.t. x + y <= 4, x <= 3, y <= 3, x >= 0, y >= 0
    # Optimum at (3, 1) with obj = -11; 5 distinct vertices: (0,0), (3,0), (3,1), (1,3), (0,3)
    A = np.array([
        [ 1.0,  1.0],
        [ 1.0,  0.0],
        [ 0.0,  1.0],
        [-1.0,  0.0],
        [ 0.0, -1.0],
    ])
    b = np.array([4.0, 3.0, 3.0, 0.0, 0.0])
    c = np.array([-3.0, -2.0])
    status, opt_val, opt_vtx, n_vtx, vtxs = val.enumerate_lp_vertices(A, b, c)
    assert status == "optimal"
    assert n_vtx == 5
    assert len(vtxs) == 5
    assert opt_val == pytest.approx(-11.0, abs=1e-12)
    assert np.allclose(opt_vtx, [3.0, 1.0], atol=1e-12)

    # Infeasible LP: x >= 2 and x <= 1
    st_i, ov_i, vx_i, nv_i, vs_i = val.enumerate_lp_vertices(
        np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]]),
        np.array([-2.0, 1.0, 0.0, 1.0]),
        np.array([1.0, 1.0]),
    )
    assert st_i == "infeasible" and ov_i is None and vx_i is None and nv_i == 0 and vs_i == []

    # Unbounded LP: min -x - y s.t. x >= 0, y >= 0
    st_u, ov_u, vx_u, _, _ = val.enumerate_lp_vertices(
        np.array([[-1.0, 0.0], [0.0, -1.0]]),
        np.array([0.0, 0.0]),
        np.array([-1.0, -1.0]),
    )
    assert st_u == "unbounded" and ov_u == -math.inf and vx_u is None

    # Rejects n_vars > 8
    with pytest.raises(ValueError):
        val.enumerate_lp_vertices(np.eye(9), np.ones(9), np.ones(9))

    # 1D LP: min -2x s.t. 1 <= x <= 5 => opt = -10 at x = 5
    st_1, ov_1, vx_1, nv_1, _ = val.enumerate_lp_vertices(
        np.array([[-1.0], [1.0]]), np.array([-1.0, 5.0]), np.array([-2.0])
    )
    assert st_1 == "optimal" and nv_1 == 2 and ov_1 == pytest.approx(-10.0) and vx_1[0] == pytest.approx(5.0)


def _build_cncs_grid_lp(
    x_grid: np.ndarray,
    T_grid: np.ndarray,
    intervals_by_m_j: dict[tuple[int, int], tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Helper constructing exact CNCS linear inequality matrix ``A_ub x <= b_ub`` for tiny grids."""
    M, N = len(T_grid), len(x_grid)
    n_vars = M * N
    rows: list[np.ndarray] = []
    rhs: list[float] = []

    def idx(m: int, j: int) -> int:
        return m * N + j

    # Bounds + quote intervals
    for m in range(M):
        for j in range(N):
            lb = max(0.0, 1.0 - float(x_grid[j]))
            ub = 1.0
            if (m, j) in intervals_by_m_j:
                q_lo, q_hi = intervals_by_m_j[(m, j)]
                lb = max(lb, q_lo)
                ub = min(ub, q_hi)
            r_lo = np.zeros(n_vars); r_lo[idx(m, j)] = -1.0
            rows.append(r_lo); rhs.append(-lb)
            r_hi = np.zeros(n_vars); r_hi[idx(m, j)] = 1.0
            rows.append(r_hi); rhs.append(ub)

    # Slopes: -1 <= (c[m,j] - c[m,j-1]) / dx <= 0
    for m in range(M):
        # Anchor segment [0, x_0]: -1 <= (c[m,0] - 1)/x_0 <= 0  <=> 1 - x_0 <= c[m,0] <= 1 (already in bounds)
        for j in range(1, N):
            dx = float(x_grid[j] - x_grid[j - 1])
            # c[m,j] - c[m,j-1] <= 0
            r_u = np.zeros(n_vars); r_u[idx(m, j)] = 1.0; r_u[idx(m, j - 1)] = -1.0
            rows.append(r_u); rhs.append(0.0)
            # -(c[m,j] - c[m,j-1]) <= dx
            r_l = np.zeros(n_vars); r_l[idx(m, j)] = -1.0; r_l[idx(m, j - 1)] = 1.0
            rows.append(r_l); rhs.append(dx)

    # Convexity: s_{m,j} - s_{m,j-1} >= 0 <=> s_{m,j-1} - s_{m,j} <= 0
    for m in range(M):
        # At j=0 (anchor to x_0 vs x_0 to x_1): (c[m,0]-1)/x_0 - (c[m,1]-c[m,0])/(x_1-x_0) <= 0
        dx0 = float(x_grid[0])
        dx1 = float(x_grid[1] - x_grid[0])
        r0 = np.zeros(n_vars)
        r0[idx(m, 0)] = 1.0 / dx0 + 1.0 / dx1
        r0[idx(m, 1)] = -1.0 / dx1
        rows.append(r0); rhs.append(1.0 / dx0)
        for j in range(1, N - 1):
            dxl = float(x_grid[j] - x_grid[j - 1])
            dxr = float(x_grid[j + 1] - x_grid[j])
            r_b = np.zeros(n_vars)
            r_b[idx(m, j - 1)] = -1.0 / dxl
            r_b[idx(m, j)] = 1.0 / dxl + 1.0 / dxr
            r_b[idx(m, j + 1)] = -1.0 / dxr
            rows.append(r_b); rhs.append(0.0)

    # Calendar: c[m, j] - c[m+1, j] <= 0
    for m in range(M - 1):
        for j in range(N):
            rc = np.zeros(n_vars); rc[idx(m, j)] = 1.0; rc[idx(m + 1, j)] = -1.0
            rows.append(rc); rhs.append(0.0)

    return np.vstack(rows), np.array(rhs, dtype=float)


def test_vertex_enumerator_solves_tiny_exact_bundle_6var_lp():
    bundle, _ = fix.generate_tiny_exact_bundle()
    norm = val.validate_quote_bundle_and_normalize(bundle)
    assert norm["ok"] is True

    expiries = norm["expiries"]
    T_grid = np.array([e["T_years"] for e in expiries])
    x_grid = np.array([item["x"] for item in norm["intervals_by_expiry_x"][expiries[0]["expiry_date"]]])
    assert len(T_grid) == 2 and len(x_grid) == 3

    iv_map = {}
    for m, e in enumerate(expiries):
        for j, item in enumerate(norm["intervals_by_expiry_x"][e["expiry_date"]]):
            iv_map[(m, j)] = (item["c_bid"], item["c_ask"])

    A, b = _build_cncs_grid_lp(x_grid, T_grid, iv_map)
    # Minimize and maximize ATM call at T1 (variable index 1)
    c_min = np.zeros(6); c_min[1] = 1.0
    c_max = np.zeros(6); c_max[1] = -1.0

    st_lo, val_lo, vtx_lo, n_vtx, _ = val.enumerate_lp_vertices(A, b, c_min)
    st_hi, val_hi, vtx_hi, _, _ = val.enumerate_lp_vertices(A, b, c_max)

    assert st_lo == "optimal" and st_hi == "optimal"
    assert n_vtx > 0
    assert val_lo < -val_hi  # non-trivial feasible interval

    # Both optimal extreme surfaces must pass full static no-arbitrage grid audit!
    for vtx in (vtx_lo, vtx_hi):
        aud = val.audit_call_grid(x_grid, T_grid, vtx.reshape(2, 3), tol=1e-9)
        assert aud["ok"] is True


# ---------------------------------------------------------------------------
# 6. Section A.3 Hand Checks & Interpolation Counterexamples
# ---------------------------------------------------------------------------

def test_verify_hand_checks_exact_numbers():
    hc = val.verify_hand_checks()
    assert hc["ok"] is True

    # Hand check 1: negative butterfly
    nb = hc["negative_butterfly"]
    assert nb["ok"] is True
    assert nb["second_diff"] == pytest.approx(-0.03, abs=1e-12)
    assert nb["slope_diff"] == pytest.approx(-0.30, abs=1e-12)
    assert nb["max_butterfly_viol"] == pytest.approx(0.30, abs=1e-12)
    assert nb["audit"]["max_bound_viol"] <= 1e-12
    assert nb["audit"]["max_slope_viol"] <= 1e-12

    # Hand check 2: calendar infeasibility & widening
    cw = hc["calendar_widening"]
    assert cw["ok"] is True
    assert cw["infeasible_status"] == "infeasible"
    assert cw["infeasible_gap"] == pytest.approx(0.003, abs=1e-12)
    assert cw["t2_only_min_widening"] == pytest.approx(0.003, abs=1e-12)
    assert cw["t2_only_interval"] == pytest.approx([0.052, 0.060], abs=1e-12)
    assert cw["t2_only_point"] == pytest.approx([0.060, 0.060], abs=1e-12)
    assert cw["joint_min_widening"] == pytest.approx(0.0015, abs=1e-12)
    assert cw["joint_point"] == pytest.approx([0.0585, 0.0585], abs=1e-12)

    # Hand check 3: valid uneven grid
    ug = hc["uneven_valid_grid"]
    assert ug["ok"] is True
    assert ug["audit"]["ok"] is True
    assert ug["audit"]["max_total_viol"] <= 1e-12

    # Hand check 4(i): decaying forward raw-strike false alarm
    t1 = hc["forward_shift_trap_false_alarm"]
    assert t1["ok"] is True
    assert t1["C_raw_T2"] < t1["C_raw_T1"]
    assert t1["c_norm_x1_T2"] > t1["c_norm_x1_T1"]

    # Hand check 4(ii): growing forward hidden calendar arbitrage
    t2 = hc["forward_shift_trap_hidden_arb"]
    assert t2["ok"] is True
    assert t2["C_raw_T2"] > t2["C_raw_T1"]
    assert t2["c_norm_x1_T2"] < t2["c_norm_x1_T1"]


def test_interpolation_counterexamples():
    ce = val.build_interpolation_counterexamples()
    assert ce["ok"] is True

    # (a) Natural cubic spline across convex BSM knots yields negative butterfly density inside a cell
    sp = ce["natural_cubic_spline_butterfly"]
    assert sp["ok"] is True
    assert sp["knots_ok"] is True
    assert sp["cells_ok"] is False
    assert sp["min_second_derivative"] < -0.1
    assert sp["max_cell_butterfly_viol"] > 0.01

    # (b) Linear total-variance interpolation across maturities yields negative g(k) < 0 and butterfly viol
    ltv = ce["linear_total_variance_butterfly"]
    assert ltv["ok"] is True
    assert ltv["endpoints_ok"] is True
    assert ltv["min_g1_analytic"] > 0.0
    assert ltv["min_calendar_w_diff"] > 0.0
    assert ltv["min_g_mid"] < -0.1
    assert ltv["linear_w_mid_ok"] is False
    assert ltv["linear_w_max_butterfly_viol"] > 0.0
    assert ltv["linear_price_mid_ok"] is True


# ---------------------------------------------------------------------------
# 7. Six-Family Benchmark Fixtures (DEV & VAL Disjointness, Determinism, Truth Audits)
# ---------------------------------------------------------------------------

def test_frozen_seeds_and_determinism():
    assert fix.DEV_SEED == 20260801
    assert fix.VAL_SEED == 20260901
    assert fix.DEV_SEED != fix.VAL_SEED

    for family in fix.FAMILIES[:5]:
        b1, t1, h1 = fix.generate_family_bundle(family, split="DEV")
        b2, t2, h2 = fix.generate_family_bundle(family, split="DEV")
        assert json.dumps(b1, sort_keys=True) == json.dumps(b2, sort_keys=True)
        assert json.dumps(t1, sort_keys=True) == json.dumps(t2, sort_keys=True)
        assert json.dumps(h1, sort_keys=True) == json.dumps(h2, sort_keys=True)


@pytest.mark.parametrize("family", fix.FAMILIES[:5])
def test_dev_and_val_splits_strictly_disjoint(family):
    b_dev, t_dev, h_dev = fix.generate_family_bundle(family, split="DEV")
    b_val, t_val, h_val = fix.generate_family_bundle(family, split="VAL")

    assert b_dev["valuation_date"] != b_val["valuation_date"]
    assert b_dev["spot"] != b_val["spot"]
    assert b_dev["ticker"] != b_val["ticker"]
    assert t_dev["seed"] != t_val["seed"]
    assert t_dev["held_out_expiry_date"] != t_val["held_out_expiry_date"]
    assert {q["quote_id"] for q in b_dev["quotes"]}.isdisjoint({q["quote_id"] for q in b_val["quotes"]})
    assert {q["query_id"] for q in h_dev}.isdisjoint({q["query_id"] for q in h_val})


@pytest.mark.parametrize("split", ("DEV", "VAL"))
@pytest.mark.parametrize("family", fix.FAMILIES[:5])
def test_f1_to_f5_bundles_valid_zero_arbitrage_and_holdouts(family, split):
    bundle, truth, holdouts = fix.generate_family_bundle(family, split=split)

    # 1. Canonical validator must pass cleanly
    norm = val.validate_quote_bundle_and_normalize(bundle)
    assert norm["ok"] is True, f"{family}/{split} failed validation: {norm['conflicts']}"
    assert norm["rejection_reason"] is None

    # 2. Expected observed expiry counts (8 for F1-F4, 6 for F5)
    expected_n_exp = 6 if family == "F5_SPARSE_IRREGULAR_WIDE_SPREAD" else 8
    assert len(bundle["expiries"]) == expected_n_exp

    # 3. Underlying truth grid across ALL expiries (observed + holdout) has ZERO static arbitrage!
    tg = truth["truth_grid"]
    grid_audit = val.audit_call_grid(tg["x_grid"], tg["T_grid"], tg["c_grid"], tol=1e-10)
    assert grid_audit["ok"] is True, f"{family}/{split} truth grid failed audit: {grid_audit['max_total_viol']}"

    # 4. Exact truth grid encloses every normalized quote (100% feasible witness!)
    x_arr = np.asarray(tg["x_grid"], dtype=float)
    T_arr = np.asarray(tg["T_grid"], dtype=float)
    c_arr = np.asarray(tg["c_grid"], dtype=float)
    for q in norm["normalized_quotes"]:
        m_i = int(np.argmin(np.abs(T_arr - q["T_years"])))
        j_i = int(np.argmin(np.abs(x_arr - q["x"])))
        assert abs(T_arr[m_i] - q["T_years"]) < 1e-12
        assert abs(x_arr[j_i] - q["x"]) < 1e-5
        c_true = float(c_arr[m_i, j_i])
        assert q["c_bid"] - 1e-9 <= c_true <= q["c_ask"] + 1e-9

    # 5. Holdout queries contain BOTH held_out_strike AND leave_one_expiry_out!
    ho_types = {h["holdout_type"] for h in holdouts}
    assert "held_out_strike" in ho_types
    assert "leave_one_expiry_out" in ho_types

    obs_dates = {e["expiry_date"] for e in bundle["expiries"]}
    T_obs = [e["T_years"] for e in bundle["expiries"]]
    loeo = [h for h in holdouts if h["holdout_type"] == "leave_one_expiry_out"]
    assert len(loeo) >= 5
    for h in loeo:
        assert h["expiry_date"] not in obs_dates
        assert min(T_obs) < h["T_years"] < max(T_obs)


@pytest.mark.parametrize("split", ("DEV", "VAL"))
@pytest.mark.parametrize("subcase", fix.F6_SUBCASES)
def test_f6_deliberate_inconsistency_subcases(subcase, split):
    bundle, truth, holdouts = fix.generate_family_bundle(
        "F6_DELIBERATE_INCONSISTENCY", split=split, subcase=subcase
    )
    assert holdouts == []
    res = val.validate_quote_bundle_and_normalize(bundle)

    if truth["expected_validator_ok"]:
        # negative_butterfly and calendar_inversion pass single-quote checks,
        # and are strictly infeasible under static no-arbitrage LP constraints!
        assert res["ok"] is True
        expiries = res["expiries"]
        if subcase == "negative_butterfly":
            # Single-expiry 3-strike LP on expiry 0 must be infeasible!
            e0 = expiries[0]
            items = res["intervals_by_expiry_x"][e0["expiry_date"]]
            x_g = np.array([it["x"] for it in items])
            T_g = np.array([e0["T_years"]])
            iv_map = {(0, j): (it["c_bid"], it["c_ask"]) for j, it in enumerate(items)}
            A, b = _build_cncs_grid_lp(x_g, T_g, iv_map)
            st, _, _, nv, _ = val.enumerate_lp_vertices(A, b, np.zeros(len(x_g)))
            assert st == "infeasible" and nv == 0
        elif subcase == "calendar_inversion":
            # 2-expiry x 3-strike LP on expiries 0 and 1 must be infeasible!
            e0, e1 = expiries[0], expiries[1]
            items0 = res["intervals_by_expiry_x"][e0["expiry_date"]]
            items1 = res["intervals_by_expiry_x"][e1["expiry_date"]]
            x_g = np.array([it["x"] for it in items0])
            T_g = np.array([e0["T_years"], e1["T_years"]])
            iv_map = {}
            for j, it in enumerate(items0):
                iv_map[(0, j)] = (it["c_bid"], it["c_ask"])
            for j, it in enumerate(items1):
                iv_map[(1, j)] = (it["c_bid"], it["c_ask"])
            A, b = _build_cncs_grid_lp(x_g, T_g, iv_map)
            st, _, _, nv, _ = val.enumerate_lp_vertices(A, b, np.zeros(2 * len(x_g)))
            assert st == "infeasible" and nv == 0
    else:
        assert res["ok"] is False
        assert res["rejection_reason"] == truth["expected_rejection_reason"]


def test_specialized_bundles_nonunique_wide_and_scaling():
    # Non-unique wide bundle admits BOTH sigma=0.18 and sigma=0.28 flat BSM surfaces!
    b_wide, t_wide = fix.generate_nonunique_wide_bundle()
    norm_w = val.validate_quote_bundle_and_normalize(b_wide)
    assert norm_w["ok"] is True
    sig_lo = t_wide["params"]["sigma_lo"]
    sig_hi = t_wide["params"]["sigma_hi"]
    fit_lo = val.audit_quote_fit(norm_w["normalized_quotes"], lambda x, T: val.bsm_norm_call(x, T, sig_lo))
    fit_hi = val.audit_quote_fit(norm_w["normalized_quotes"], lambda x, T: val.bsm_norm_call(x, T, sig_hi))
    assert fit_lo["ok"] is True and fit_lo["coverage_fraction"] == 1.0
    assert fit_hi["ok"] is True and fit_hi["coverage_fraction"] == 1.0
    # Verify the two feasible surfaces are materially different!
    assert abs(val.bsm_norm_call(1.0, 0.5, sig_hi) - val.bsm_norm_call(1.0, 0.5, sig_lo)) > 0.02

    # Scaling bundle (14 x 35 = 490 grid vars)
    b_scale, t_scale = fix.generate_scaling_bundle(n_expiries=14, n_strikes=35)
    assert len(b_scale["expiries"]) == 14
    assert t_scale["n_grid_vars"] == 490
    norm_s = val.validate_quote_bundle_and_normalize(b_scale)
    assert norm_s["ok"] is True
    tg = t_scale["truth_grid"]
    aud_s = val.audit_call_grid(tg["x_grid"], tg["T_grid"], tg["c_grid"])
    assert aud_s["ok"] is True


def test_family_structural_characteristics_and_hygiene():
    # F2 SSVI satisfies Gatheral-Jacquier Theorem 4.1 & 4.2 bounds
    _, t2, _ = fix.generate_family_bundle("F2_COHERENT_SKEW_SSVI", split="DEV")
    assert t2["params"]["gamma"] == 0.5
    assert t2["params"]["eta_one_plus_abs_rho"] <= 2.0

    # F3 has near-expiry 7d, shifted forwards (r != q), declining vol term structure with rising total variance
    b3, t3, _ = fix.generate_family_bundle("F3_TERM_STRUCTURE_REGIME", split="DEV")
    assert round(b3["expiries"][0]["T_years"] * 365.0) == 7
    assert b3["expiries"][-1]["F"] != pytest.approx(b3["spot"], rel=1e-2)
    knots = t3["params"]["fwd_knots"]
    assert knots[0][1] > knots[-1][1]  # high short vol -> lower long vol

    # F4 is genuine Merton jump-diffusion (lam > 0, sigma_j > 0)
    _, t4, _ = fix.generate_family_bundle("F4_MERTON_JUMP_DIFFUSION", split="DEV")
    assert t4["params"]["lam"] > 0.0 and t4["params"]["sigma_j"] > 0.0

    # F5 has irregular per-expiry strike sets, wide spreads, 7d near-expiry, and missing middle maturity
    b5, _, _ = fix.generate_family_bundle("F5_SPARSE_IRREGULAR_WIDE_SPREAD", split="DEV")
    norm5 = val.validate_quote_bundle_and_normalize(b5)
    assert round(b5["expiries"][0]["T_years"] * 365.0) == 7
    x_sets = [
        tuple(round(it["x"], 3) for it in norm5["intervals_by_expiry_x"][e["expiry_date"]])
        for e in b5["expiries"]
    ]
    assert len(set(x_sets)) == len(b5["expiries"])  # every expiry has a distinct irregular strike set
    dte_gaps = np.diff([round(e["T_years"] * 365.0) for e in b5["expiries"]])
    assert int(np.max(dte_gaps)) >= 150  # missing middle maturity gap

    # Hygiene check: no private user paths or emails in validator or fixtures
    for mod in (val, fix):
        src = inspect.getsource(mod)
        for bad in ("C:\\Users", "OneDrive", "AppData", "@gmail.com", "@users.noreply"):
            assert bad not in src


# ---------------------------------------------------------------------------
# 8. Independent Output-Price Static No-Arbitrage Auditor (OE-80.1)
# ---------------------------------------------------------------------------

def _make_bsm_repriced_records(
    S: float = 150.0,
    r: float = 0.04,
    q: float = 0.01,
    sigma: float = 0.22,
    strikes=(135.0, 150.0, 165.0),
    expiries=(0.15, 0.40),
):
    recs = []
    idx = 0
    for T in expiries:
        for K in strikes:
            for opt in ("call", "put"):
                p = val.bsm_call_price(S, K, T, r, q, sigma) if opt == "call" else val.bsm_put_price(S, K, T, r, q, sigma)
                recs.append({
                    "scenario_key": (0, 0),
                    "id": f"leg_{idx}",
                    "surface_id": "SURF_TEST",
                    "underlying": "SYN_A",
                    "stickiness_rule": "sticky_strike",
                    "option_type": opt,
                    "strike": float(K),
                    "expiry": float(T),
                    "spot_shocked": float(S),
                    "rate": float(r),
                    "dividend": float(q),
                    "unit_price": float(p),
                    "ok": True,
                })
                idx += 1
    return recs


def test_audit_repriced_scenario_outputs_clean_and_order_invariant():
    recs = _make_bsm_repriced_records()
    rep = val.audit_repriced_scenario_outputs(recs, tol=1e-7)
    assert rep["ok"] is True
    assert rep["n_cohorts_checked"] == 1
    assert rep["n_records_checked"] == len(recs)
    assert rep["max_total_viol"] <= 1e-12

    # Shuffled order & renamed IDs yield identical pass
    rev = [dict(r, id=f"renamed_{i}") for i, r in enumerate(reversed(recs))]
    rep_rev = val.audit_repriced_scenario_outputs(rev, tol=1e-7)
    assert rep_rev["ok"] is True
    assert rep_rev["max_total_viol"] <= 1e-12


def test_audit_repriced_scenario_outputs_catches_all_five_arbitrage_classes():
    # 1. Pointwise bound violation (below intrinsic)
    recs_b = _make_bsm_repriced_records(strikes=(120.0, 150.0), expiries=(0.25,))
    recs_b = [r for r in recs_b if r["option_type"] == "call"]
    recs_b[0]["unit_price"] = 10.0  # deep ITM call priced below intrinsic (~30)
    rep_b = val.audit_repriced_scenario_outputs(recs_b, tol=1e-7)
    assert rep_b["ok"] is False
    assert any(v["type"] == "bound" for v in rep_b["violations"])

    # 2. Call-put parity conflict at identical strike/expiry
    recs_p = _make_bsm_repriced_records(strikes=(150.0,), expiries=(0.25,))
    recs_p[1]["unit_price"] += 0.25  # perturb put relative to call
    rep_p = val.audit_repriced_scenario_outputs(recs_p, tol=1e-7)
    assert rep_p["ok"] is False
    assert any(v["type"] == "duplicate_or_parity" for v in rep_p["violations"])

    # 3. Adjacent vertical slope violation (higher strike call priced above lower strike call)
    recs_s = [r for r in _make_bsm_repriced_records(strikes=(145.0, 155.0), expiries=(0.25,)) if r["option_type"] == "call"]
    recs_s[1]["unit_price"] = recs_s[0]["unit_price"] + 0.50
    rep_s = val.audit_repriced_scenario_outputs(recs_s, tol=1e-7)
    assert rep_s["ok"] is False
    assert any(v["type"] == "vertical_slope" for v in rep_s["violations"])

    # 4. Unequal-spacing butterfly convexity violation
    recs_bf = [r for r in _make_bsm_repriced_records(strikes=(140.0, 148.0, 165.0), expiries=(0.25,)) if r["option_type"] == "call"]
    recs_bf[1]["unit_price"] += 2.50
    rep_bf = val.audit_repriced_scenario_outputs(recs_bf, tol=1e-7)
    assert rep_bf["ok"] is False
    assert any(v["type"] == "butterfly" for v in rep_bf["violations"])

    # 5a. Fixed-x calendar inversion (same strike with r=q=0 so x matches)
    recs_cf = [r for r in _make_bsm_repriced_records(r=0.0, q=0.0, strikes=(150.0,), expiries=(0.15, 0.40)) if r["option_type"] == "call"]
    recs_cf[0]["unit_price"] = recs_cf[1]["unit_price"] + 0.30
    rep_cf = val.audit_repriced_scenario_outputs(recs_cf, tol=1e-7)
    assert rep_cf["ok"] is False
    assert any(v["type"] == "calendar_fixed_x" for v in rep_cf["violations"])

    # 5b. Convex-chord calendar dominance with shifted forward (r != q so x_a lies strictly between T_b strikes)
    recs_cc = [
        r for r in _make_bsm_repriced_records(r=0.06, q=0.01, strikes=(135.0, 150.0, 175.0), expiries=(0.15, 0.50))
        if r["option_type"] == "call"
    ]
    # Keep only K=150 on T=0.15 and K=135,175 on T=0.50, then lift T=0.15 above T=0.50 chord
    recs_cc = [r for r in recs_cc if (r["expiry"] == 0.15 and r["strike"] == 150.0) or (r["expiry"] == 0.50 and r["strike"] in (135.0, 175.0))]
    recs_cc[0]["unit_price"] += 12.0
    rep_cc = val.audit_repriced_scenario_outputs(recs_cc, tol=1e-7)
    assert rep_cc["ok"] is False
    assert any(v["type"] == "calendar_chord" for v in rep_cc["violations"])


@pytest.mark.parametrize("bad_price", [None, float("nan"), float("inf"), float("-inf")])
def test_audit_repriced_scenario_outputs_flags_nonfinite_or_missing_price_when_ok(bad_price):
    recs = [r for r in _make_bsm_repriced_records(strikes=(150.0,), expiries=(0.25,)) if r["option_type"] == "call"]
    recs[0]["ok"] = True
    recs[0]["unit_price"] = bad_price
    rep = val.audit_repriced_scenario_outputs(recs, tol=1e-7)
    assert rep["ok"] is False
    assert rep["n_records_checked"] == 1
    assert any(v["type"] == "nonfinite_or_missing_price" for v in rep["violations"])
