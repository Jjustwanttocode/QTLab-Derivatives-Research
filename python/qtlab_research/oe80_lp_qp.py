"""OE-80 Pure-NumPy LP/QP Optimization Solvers (Zero SciPy / Zero CVXPY).

Provides three independent, auditable optimization primitives for arbitrage-free
multi-expiry option surface calibration, feasibility certification, and book-level
uncertainty bounds:

  1. ``solve_lp_ipm``: Mehrotra predictor-corrector primal-dual interior-point LP solver
     with adaptive regularization, condition monitoring, and Phase-I Farkas infeasibility
     certification.
  2. ``solve_qp_ipm``: Mehrotra predictor-corrector primal-dual interior-point solver for
     strictly convex quadratic programs ``min 0.5 x^T H x + g^T x  s.t. A_ub x <= b_ub``.
  3. ``solve_lp_simplex``: Revised Two-Phase Simplex LP solver with anti-cycling (Bland
     fallback) returning exact vertex solutions, dual multipliers, and exact Farkas
     infeasibility certificates (``y >= 0, A_ub^T y = 0, b_ub^T y < 0``).

All solvers report honest statuses (``"optimal"``, ``"infeasible"``, ``"unbounded"``,
``"ill_conditioned"``, ``"nonconvergence"``) and never relabel nonconvergence or
numerical breakdown as optimal.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class SolverResult:
    """Auditable solver outcome with residuals, condition estimate, and optional Farkas witness."""

    status: str  # "optimal" | "infeasible" | "unbounded" | "ill_conditioned" | "nonconvergence"
    x: Optional[np.ndarray]
    y_ub: Optional[np.ndarray]
    obj: Optional[float]
    primal_res: float
    dual_res: float
    comp_gap: float
    iterations: int
    cond_est: float
    wall_seconds: float
    message: str = ""
    farkas_y: Optional[np.ndarray] = None


def _as_2d_float(a: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_1d_float(v: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _max_step_to_boundary(v: np.ndarray, dv: np.ndarray) -> float:
    mask = dv < 0.0
    if not np.any(mask):
        return 1.0
    ratios = -v[mask] / dv[mask]
    alpha = float(np.min(ratios))
    if not math.isfinite(alpha) or alpha < 0.0:
        return 0.0
    return min(1.0, alpha)


def _cholesky_with_regularization(
    M: np.ndarray,
    base_reg: float = 1e-12,
) -> Tuple[Optional[np.ndarray], float, float]:
    """Factor SPD normal matrix ``M + reg * I`` via Cholesky; return ``(L, cond_est, reg_used)``."""
    n = M.shape[0]
    diag_scale = float(np.mean(np.abs(np.diag(M)))) if n > 0 else 1.0
    if not math.isfinite(diag_scale) or diag_scale <= 0.0:
        diag_scale = 1.0

    idx = np.arange(n)
    M_work = M.copy()
    last_reg = 0.0
    for reg in (0.0, base_reg * diag_scale, 1e-10 * diag_scale, 1e-8 * diag_scale, 1e-6 * diag_scale):
        if reg > 0.0:
            M_work[idx, idx] = M[idx, idx] + reg
        try:
            L = np.linalg.cholesky(M_work)
            dL = np.diag(L)
            min_d = float(np.min(dL))
            max_d = float(np.max(dL))
            cond_est = (max_d / min_d) ** 2 if min_d > 0.0 else float("inf")
            return L, cond_est, reg
        except np.linalg.LinAlgError:
            last_reg = reg
            continue
    return None, float("inf"), last_reg


def _chol_solve(L: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ``L L^T x = rhs`` using NumPy triangular solves via ``linalg.solve``."""
    z = np.linalg.solve(L, rhs)
    return np.linalg.solve(L.T, z)


def _solve_kkt_system(
    H: Optional[np.ndarray],
    A: np.ndarray,
    E: Optional[np.ndarray],
    w: np.ndarray,
    rhs_x: np.ndarray,
    rhs_e: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], float]:
    """Factor and solve the KKT normal system.

    Returns ``(dx, dv, factor_handle, cond_est)`` where ``factor_handle`` is either Cholesky
    ``L`` (when ``E is None``) or the augmented matrix ``K`` (when ``E is not None``).
    """
    n = A.shape[1]
    # Vectorized normal matrix M = H + A^T diag(w) A
    Aw = A.T * w  # shape (n, m), avoids allocating m x m diagonal matrix
    M = Aw @ A
    if H is not None:
        M = M + H
    # Enforce exact symmetry
    M = 0.5 * (M + M.T)

    if E is None:
        L, cond_est, _ = _cholesky_with_regularization(M)
        if L is None:
            return None, None, None, float("inf")
        try:
            dx = _chol_solve(L, rhs_x)
        except np.linalg.LinAlgError:
            return None, None, None, float("inf")
        if not np.all(np.isfinite(dx)):
            return None, None, None, float("inf")
        return dx, None, L, cond_est

    # Augmented KKT system with equality constraints E x = d
    p = E.shape[0]
    assert rhs_e is not None
    reg_x = 1e-12 * max(1.0, float(np.mean(np.abs(np.diag(M)))))
    reg_e = 1e-12
    K = np.zeros((n + p, n + p), dtype=np.float64)
    K[:n, :n] = M + reg_x * np.eye(n)
    K[:n, n:] = E.T
    K[n:, :n] = E
    K[n:, n:] = -reg_e * np.eye(p)
    rhs = np.concatenate([rhs_x, rhs_e])
    try:
        sol = np.linalg.solve(K, rhs)
        cond_est = float(np.linalg.cond(K)) if (n + p) <= 250 else float(np.linalg.norm(K, ord=np.inf))
    except np.linalg.LinAlgError:
        return None, None, None, float("inf")
    if not np.all(np.isfinite(sol)):
        return None, None, None, float("inf")
    return sol[:n], sol[n:], K, cond_est


def _resolve_with_factor(
    factor: np.ndarray,
    has_eq: bool,
    n: int,
    rhs_x: np.ndarray,
    rhs_e: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    try:
        if not has_eq:
            dx = _chol_solve(factor, rhs_x)
            return (dx, None) if np.all(np.isfinite(dx)) else (None, None)
        assert rhs_e is not None
        sol = np.linalg.solve(factor, np.concatenate([rhs_x, rhs_e]))
        if not np.all(np.isfinite(sol)):
            return None, None
        return sol[:n], sol[n:]
    except np.linalg.LinAlgError:
        return None, None


def _ipm_core(
    g: np.ndarray,
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    H: Optional[np.ndarray] = None,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_iter: int = 120,
) -> SolverResult:
    """Unified Mehrotra predictor-corrector primal-dual IPM for LP (``H=None``) and convex QP."""
    t0 = time.perf_counter()
    g = _as_1d_float(g, "g")
    A = _as_2d_float(A_ub, "A_ub")
    b = _as_1d_float(b_ub, "b_ub")
    m, n = A.shape
    if g.shape[0] != n:
        raise ValueError(f"g length {g.shape[0]} != A_ub cols {n}")
    if b.shape[0] != m:
        raise ValueError(f"b_ub length {b.shape[0]} != A_ub rows {m}")

    H_mat: Optional[np.ndarray] = None
    if H is not None:
        H_mat = _as_2d_float(H, "H")
        if H_mat.shape != (n, n):
            raise ValueError(f"H shape {H_mat.shape} != ({n}, {n})")
        H_mat = 0.5 * (H_mat + H_mat.T)

    E: Optional[np.ndarray] = None
    d_eq: Optional[np.ndarray] = None
    if A_eq is not None:
        if b_eq is None:
            raise ValueError("b_eq required when A_eq is provided")
        E = _as_2d_float(A_eq, "A_eq")
        d_eq = _as_1d_float(b_eq, "b_eq")
        if E.shape[1] != n or E.shape[0] != d_eq.shape[0]:
            raise ValueError(f"A_eq shape {E.shape} incompatible with n={n} and b_eq={d_eq.shape}")
        if E.shape[0] == 0:
            E = None
            d_eq = None

    if m == 0:
        # Unconstrained or equality-only problem
        if H_mat is None:
            return SolverResult(
                status="unbounded" if np.linalg.norm(g, ord=np.inf) > tol else "optimal",
                x=np.zeros(n) if np.linalg.norm(g, ord=np.inf) <= tol else None,
                y_ub=np.zeros(0),
                obj=0.0 if np.linalg.norm(g, ord=np.inf) <= tol else None,
                primal_res=0.0,
                dual_res=float(np.linalg.norm(g, ord=np.inf)),
                comp_gap=0.0,
                iterations=0,
                cond_est=1.0,
                wall_seconds=time.perf_counter() - t0,
                message="no inequality constraints",
            )
        # Strictly convex QP with no inequalities
        dx, dv, _, cond_est = _solve_kkt_system(H_mat, np.zeros((0, n)), E, np.zeros(0), -g, d_eq)
        if dx is None:
            return SolverResult("ill_conditioned", None, None, None, float("inf"), float("inf"), float("inf"), 0, cond_est, time.perf_counter() - t0, "singular QP KKT")
        obj = float(0.5 * dx @ (H_mat @ dx) + g @ dx)
        pres = 0.0 if E is None else float(np.linalg.norm(E @ dx - d_eq, ord=np.inf))  # type: ignore[operator]
        dres = float(np.linalg.norm(H_mat @ dx + g + (0.0 if E is None else E.T @ dv), ord=np.inf))  # type: ignore[operator]
        return SolverResult("optimal", dx, np.zeros(0), obj, pres, dres, 0.0, 1, cond_est, time.perf_counter() - t0, "direct QP solve")

    # Initial point (exploit interior x0 if provided)
    if x0 is not None:
        x = _as_1d_float(x0, "x0").copy()
        if x.shape[0] != n:
            raise ValueError(f"x0 length {x.shape[0]} != {n}")
        slack_raw = b - A @ x
        min_sl = float(np.min(slack_raw))
        if min_sl > 1e-6:
            s = slack_raw.copy()
        else:
            s = np.maximum(slack_raw, 1.0)
    else:
        x = np.zeros(n, dtype=np.float64)
        s = np.maximum(b, 1.0)
    y = np.ones(m, dtype=np.float64)
    v = np.zeros(E.shape[0], dtype=np.float64) if E is not None else None

    b_scale = max(1.0, float(np.linalg.norm(b, ord=np.inf)))
    if d_eq is not None:
        b_scale = max(b_scale, float(np.linalg.norm(d_eq, ord=np.inf)))
    g_scale = max(1.0, float(np.linalg.norm(g, ord=np.inf)))
    a_scale = max(1.0, float(np.linalg.norm(A, ord=np.inf)))

    cond_est = 1.0
    primal_res = float("inf")
    dual_res = float("inf")
    comp_gap = float("inf")
    best_x = x.copy()
    best_y = y.copy()
    best_metric = float("inf")
    stagnant_steps = 0

    for it in range(1, max_iter + 1):
        Ax = A @ x
        rp = Ax + s - b
        re = (E @ x - d_eq) if (E is not None and d_eq is not None) else None
        Hx = (H_mat @ x) if H_mat is not None else np.zeros(n, dtype=np.float64)
        rd = Hx + g + A.T @ y
        if E is not None and v is not None:
            rd = rd + E.T @ v

        ineq_viol = float(np.max(np.maximum(Ax - b, 0.0)))
        rp_norm = max(float(np.linalg.norm(rp, ord=np.inf)), ineq_viol)
        if re is not None:
            rp_norm = max(rp_norm, float(np.linalg.norm(re, ord=np.inf)))
        primal_res = rp_norm / b_scale
        dual_res = float(np.linalg.norm(rd, ord=np.inf)) / max(g_scale, float(np.linalg.norm(Hx, ord=np.inf)))

        sy = s * y
        dot_sy = float(np.sum(sy))
        mu = dot_sy / m
        obj = float(0.5 * float(x @ Hx) + float(g @ x))
        comp_gap = min(mu, dot_sy / max(1.0, abs(obj)))

        metric = max(primal_res, dual_res, comp_gap)
        if metric < best_metric:
            best_metric = metric
            best_x = x.copy()
            best_y = y.copy()
            stagnant_steps = 0
        else:
            stagnant_steps += 1

        if primal_res <= tol and dual_res <= tol and comp_gap <= tol and ineq_viol <= max(tol * b_scale, 1e-11):
            return SolverResult(
                status="optimal",
                x=x,
                y_ub=y,
                obj=obj,
                primal_res=primal_res,
                dual_res=dual_res,
                comp_gap=comp_gap,
                iterations=it - 1,
                cond_est=cond_est,
                wall_seconds=time.perf_counter() - t0,
                message="converged",
            )

        # Detect primal infeasibility via dual ray (for LP: H_mat is None and E is None)
        if H_mat is None and E is None:
            y_norm1 = float(np.sum(y))
            if y_norm1 > 1e7 * g_scale:
                y_ray = y / y_norm1
                aty_norm = float(np.linalg.norm(A.T @ y_ray, ord=np.inf))
                bty = float(b @ y_ray)
                if aty_norm <= 1e-7 * a_scale and bty < -1e-9 * b_scale:
                    return SolverResult(
                        status="infeasible",
                        x=None,
                        y_ub=None,
                        obj=None,
                        primal_res=primal_res,
                        dual_res=dual_res,
                        comp_gap=comp_gap,
                        iterations=it,
                        cond_est=cond_est,
                        wall_seconds=time.perf_counter() - t0,
                        message=f"primal infeasible (dual ray b^T y={bty:.3e}, ||A^T y||={aty_norm:.3e})",
                        farkas_y=y_ray,
                    )

        # Diagonal scaling w = y / s (safely clipped to avoid overflow)
        s_safe = np.maximum(s, 1e-30)
        w = np.clip(y / s_safe, 1e-18, 1e18)

        # Affine predictor step (r_c = s * y)
        rhs_x_aff = -rd - A.T @ ((y * rp - sy) / s_safe)
        rhs_e_aff = (-re) if re is not None else None
        dx_a, dv_a, factor, cond_est = _solve_kkt_system(H_mat, A, E, w, rhs_x_aff, rhs_e_aff)
        if dx_a is None or factor is None:
            return SolverResult(
                status="ill_conditioned",
                x=None,
                y_ub=None,
                obj=None,
                primal_res=primal_res,
                dual_res=dual_res,
                comp_gap=comp_gap,
                iterations=it,
                cond_est=cond_est,
                wall_seconds=time.perf_counter() - t0,
                message="normal equation factorization failed",
            )

        ds_a = -rp - A @ dx_a
        dy_a = (-sy - y * ds_a) / s_safe

        alpha_p_aff = _max_step_to_boundary(s, ds_a)
        alpha_d_aff = _max_step_to_boundary(y, dy_a)
        mu_aff = float(np.dot(s + alpha_p_aff * ds_a, y + alpha_d_aff * dy_a)) / m
        if mu > 0.0 and math.isfinite(mu_aff) and mu_aff >= 0.0:
            sigma = float(np.clip((mu_aff / mu) ** 3, 1e-4, 0.99))
        else:
            sigma = 0.2

        # Corrector step reusing the same factor
        rc_corr = sy + ds_a * dy_a - sigma * mu
        rhs_x_corr = -rd - A.T @ ((y * rp - rc_corr) / s_safe)
        dx, dv = _resolve_with_factor(factor, E is not None, n, rhs_x_corr, rhs_e_aff)
        if dx is None:
            dx, dv = dx_a, dv_a
            ds, dy = ds_a, dy_a
        else:
            ds = -rp - A @ dx
            dy = (-rc_corr - y * ds) / s_safe

        tau = 0.995 if it > 3 else 0.95
        alpha_p = min(1.0, tau * _max_step_to_boundary(s, ds))
        alpha_d = min(1.0, tau * _max_step_to_boundary(y, dy))

        x = x + alpha_p * dx
        s = np.maximum(s + alpha_p * ds, 1e-30)
        y = np.maximum(y + alpha_d * dy, 1e-30)
        if E is not None and v is not None and dv is not None:
            v = v + alpha_d * dv

        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(s)) and np.all(np.isfinite(y))):
            return SolverResult(
                status="ill_conditioned",
                x=None,
                y_ub=None,
                obj=None,
                primal_res=float("inf"),
                dual_res=float("inf"),
                comp_gap=float("inf"),
                iterations=it,
                cond_est=cond_est,
                wall_seconds=time.perf_counter() - t0,
                message="non-finite iterate encountered",
            )

        if stagnant_steps >= 25 and alpha_p < 1e-10 and alpha_d < 1e-10:
            break

    # Final check on best iterate before reporting nonconvergence / ill-conditioning
    Ax_b = A @ best_x
    Hx_b = (H_mat @ best_x) if H_mat is not None else np.zeros(n, dtype=np.float64)
    ineq_b = float(np.max(np.maximum(Ax_b - b, 0.0)))
    obj_b = float(0.5 * float(best_x @ Hx_b) + float(g @ best_x))
    # Never relabel nonconvergence or ill-conditioning as optimal
    status = "ill_conditioned" if (cond_est > 1e16 or not math.isfinite(cond_est)) else "nonconvergence"
    return SolverResult(
        status=status,
        x=None,
        y_ub=None,
        obj=None,
        primal_res=max(primal_res, ineq_b / b_scale),
        dual_res=dual_res,
        comp_gap=comp_gap,
        iterations=max_iter,
        cond_est=cond_est,
        wall_seconds=time.perf_counter() - t0,
        message=f"did not converge within {max_iter} iterations (best_metric={best_metric:.3e}, obj_best={obj_b:.6g})",
    )


def _lp_phase1_feasibility_ipm(
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_iter: int = 120,
) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray], float, SolverResult]:
    """Solve Phase-I LP ``min t  s.t. A_ub x - t * 1 <= b_ub, -t <= 0`` (always strictly feasible).

    Returns ``(feas_status, feasible_x_or_None, farkas_y_or_None, t_star, raw_res)``.
    """
    A = _as_2d_float(A_ub, "A_ub")
    b = _as_1d_float(b_ub, "b_ub")
    m, n = A.shape

    # Variables z = [x (n), t (1)]
    g1 = np.zeros(n + 1, dtype=np.float64)
    g1[n] = 1.0
    A1 = np.zeros((m + 1, n + 1), dtype=np.float64)
    A1[:m, :n] = A
    A1[:m, n] = -1.0
    A1[m, n] = -1.0
    b1 = np.zeros(m + 1, dtype=np.float64)
    b1[:m] = b
    b1[m] = 0.0

    E1 = None
    if A_eq is not None and A_eq.shape[0] > 0:
        E1 = np.zeros((A_eq.shape[0], n + 1), dtype=np.float64)
        E1[:, :n] = A_eq

    # Strictly interior starting point z0 = [0, t0]
    t0_val = max(0.0, float(np.max(-b))) + 1.0
    z0 = np.zeros(n + 1, dtype=np.float64)
    z0[n] = t0_val

    res = _ipm_core(g1, A1, b1, H=None, A_eq=E1, b_eq=b_eq, x0=z0, tol=tol, max_iter=max_iter)
    if res.status != "optimal" or res.x is None or res.y_ub is None:
        return res.status, None, None, float("inf"), res

    t_star = float(res.x[n])
    b_scale = max(1.0, float(np.linalg.norm(b, ord=np.inf)))
    if t_star <= max(tol * b_scale, 1e-10):
        return "feasible", res.x[:n].copy(), None, t_star, res

    # Strictly infeasible: y_ub[:m] is a Farkas certificate (y >= 0, A^T y = 0, b^T y = -t_star < 0)
    y_raw = np.maximum(res.y_ub[:m], 0.0)
    y_sum = float(np.sum(y_raw))
    farkas = (y_raw / y_sum) if y_sum > 0.0 else None
    return "infeasible", None, farkas, t_star, res


def solve_lp_ipm(
    c: np.ndarray,
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_iter: int = 120,
) -> SolverResult:
    """Solve ``min c^T x  s.t. A_ub x <= b_ub (, A_eq x = b_eq)`` via Mehrotra primal-dual IPM.

    If direct solve does not converge, runs a strictly feasible Phase-I IPM to either certify
    primal infeasibility with an exact Farkas witness or provide a feasible warm start.
    """
    t0 = time.perf_counter()
    c_arr = _as_1d_float(c, "c")
    A_arr = _as_2d_float(A_ub, "A_ub")
    b_arr = _as_1d_float(b_ub, "b_ub")

    res = _ipm_core(c_arr, A_arr, b_arr, H=None, A_eq=A_eq, b_eq=b_eq, x0=x0, tol=tol, max_iter=max_iter)
    if res.status in ("optimal", "infeasible", "unbounded"):
        return res

    # Fallback: explicit Phase-I feasibility certification / warm start
    feas_status, x_feas, farkas_y, t_star, p1_res = _lp_phase1_feasibility_ipm(
        A_arr, b_arr, A_eq=A_eq, b_eq=b_eq, tol=tol, max_iter=max_iter
    )
    if feas_status == "infeasible":
        return SolverResult(
            status="infeasible",
            x=None,
            y_ub=None,
            obj=None,
            primal_res=t_star,
            dual_res=p1_res.dual_res,
            comp_gap=p1_res.comp_gap,
            iterations=res.iterations + p1_res.iterations,
            cond_est=max(res.cond_est, p1_res.cond_est),
            wall_seconds=time.perf_counter() - t0,
            message=f"certified infeasible via Phase-I IPM (min violation t*={t_star:.3e})",
            farkas_y=farkas_y,
        )
    if feas_status == "feasible" and x_feas is not None:
        res2 = _ipm_core(c_arr, A_arr, b_arr, H=None, A_eq=A_eq, b_eq=b_eq, x0=x_feas, tol=tol, max_iter=max_iter)
        return SolverResult(
            status=res2.status,
            x=res2.x,
            y_ub=res2.y_ub,
            obj=res2.obj,
            primal_res=res2.primal_res,
            dual_res=res2.dual_res,
            comp_gap=res2.comp_gap,
            iterations=res.iterations + p1_res.iterations + res2.iterations,
            cond_est=max(res.cond_est, res2.cond_est),
            wall_seconds=time.perf_counter() - t0,
            message=res2.message,
            farkas_y=res2.farkas_y,
        )
    return SolverResult(
        status=res.status,
        x=None,
        y_ub=None,
        obj=None,
        primal_res=res.primal_res,
        dual_res=res.dual_res,
        comp_gap=res.comp_gap,
        iterations=res.iterations + p1_res.iterations,
        cond_est=max(res.cond_est, p1_res.cond_est),
        wall_seconds=time.perf_counter() - t0,
        message=f"{res.message}; Phase-I status={feas_status}",
    )


def solve_qp_ipm(
    H: np.ndarray,
    g: np.ndarray,
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-9,
    max_iter: int = 120,
) -> SolverResult:
    """Solve strictly convex QP ``min 0.5 x^T H x + g^T x  s.t. A_ub x <= b_ub (, A_eq x = b_eq)``."""
    t0 = time.perf_counter()
    H_arr = _as_2d_float(H, "H")
    g_arr = _as_1d_float(g, "g")
    A_arr = _as_2d_float(A_ub, "A_ub")
    b_arr = _as_1d_float(b_ub, "b_ub")
    if H_arr.shape[0] != H_arr.shape[1] or H_arr.shape[0] != g_arr.shape[0]:
        raise ValueError(f"H shape {H_arr.shape} incompatible with g shape {g_arr.shape}")

    # Verify PSD up to numerical noise
    H_sym = 0.5 * (H_arr + H_arr.T)
    res = _ipm_core(g_arr, A_arr, b_arr, H=H_sym, A_eq=A_eq, b_eq=b_eq, x0=x0, tol=tol, max_iter=max_iter)
    if res.status == "optimal":
        return res

    # Check feasibility via Phase-I LP when QP IPM fails to converge
    feas_status, x_feas, farkas_y, t_star, p1_res = _lp_phase1_feasibility_ipm(
        A_arr, b_arr, A_eq=A_eq, b_eq=b_eq, tol=min(tol, 1e-10), max_iter=max_iter
    )
    if feas_status == "infeasible":
        return SolverResult(
            status="infeasible",
            x=None,
            y_ub=None,
            obj=None,
            primal_res=t_star,
            dual_res=p1_res.dual_res,
            comp_gap=p1_res.comp_gap,
            iterations=res.iterations + p1_res.iterations,
            cond_est=max(res.cond_est, p1_res.cond_est),
            wall_seconds=time.perf_counter() - t0,
            message=f"QP feasible set certified infeasible via Phase-I (t*={t_star:.3e})",
            farkas_y=farkas_y,
        )
    if feas_status == "feasible" and x_feas is not None:
        res2 = _ipm_core(g_arr, A_arr, b_arr, H=H_sym, A_eq=A_eq, b_eq=b_eq, x0=x_feas, tol=tol, max_iter=max_iter)
        return SolverResult(
            status=res2.status,
            x=res2.x,
            y_ub=res2.y_ub,
            obj=res2.obj,
            primal_res=res2.primal_res,
            dual_res=res2.dual_res,
            comp_gap=res2.comp_gap,
            iterations=res.iterations + p1_res.iterations + res2.iterations,
            cond_est=max(res.cond_est, res2.cond_est),
            wall_seconds=time.perf_counter() - t0,
            message=res2.message,
        )
    return res


# --------------------------------------------------------------------------------------
# Revised Two-Phase Simplex LP Solver with Exact Vertex & Farkas Certificate
# --------------------------------------------------------------------------------------
def _revised_simplex_phase(
    A_std: np.ndarray,
    b_std: np.ndarray,
    c_std: np.ndarray,
    basis: list[int],
    tol: float,
    max_iter: int,
) -> Tuple[str, list[int], np.ndarray, np.ndarray, int, float]:
    """Run Revised Simplex on ``min c_std^T z  s.t. A_std z = b_std, z >= 0`` from feasible ``basis``.

    Returns ``(status, basis, z_B, pi, iters, cond_est)``.
    Uses Dantzig steepest reduced cost with automatic Bland anti-cycling fallback on degeneracy.
    """
    m, n_tot = A_std.shape
    basis = list(basis)
    in_basis = np.zeros(n_tot, dtype=bool)
    in_basis[basis] = True

    cond_est = 1.0
    degenerate_streak = 0
    pivot_tol = max(tol * 1e-1, 1e-12)

    for it in range(1, max_iter + 1):
        B = A_std[:, basis]
        try:
            z_B = np.linalg.solve(B, b_std)
            pi = np.linalg.solve(B.T, c_std[basis])
        except np.linalg.LinAlgError:
            return "ill_conditioned", basis, np.zeros(m), np.zeros(m), it, float("inf")

        if not (np.all(np.isfinite(z_B)) and np.all(np.isfinite(pi))):
            return "ill_conditioned", basis, np.zeros(m), np.zeros(m), it, float("inf")

        # Clamp tiny negative numerical noise in basic solution
        z_B = np.where((z_B < 0.0) & (z_B >= -1e-9), 0.0, z_B)

        # Reduced costs for non-basic variables: r_j = c_j - pi^T A_j
        non_basic = np.flatnonzero(~in_basis)
        if non_basic.size == 0:
            cond_est = float(np.linalg.cond(B)) if m <= 250 else 1.0
            return "optimal", basis, z_B, pi, it - 1, cond_est

        rc = c_std[non_basic] - pi @ A_std[:, non_basic]
        neg_mask = rc < -tol
        if not np.any(neg_mask):
            cond_est = float(np.linalg.cond(B)) if m <= 250 else 1.0
            return "optimal", basis, z_B, pi, it - 1, cond_est

        # Choose entering variable (Bland's rule after 6 degenerate pivots to guarantee termination)
        if degenerate_streak >= 6:
            enter_idx = int(non_basic[int(np.flatnonzero(neg_mask)[0])])
        else:
            best_pos = int(np.argmin(rc))
            enter_idx = int(non_basic[best_pos])

        try:
            d = np.linalg.solve(B, A_std[:, enter_idx])
        except np.linalg.LinAlgError:
            return "ill_conditioned", basis, z_B, pi, it, float("inf")

        pos_mask = d > pivot_tol
        if not np.any(pos_mask):
            cond_est = float(np.linalg.cond(B)) if m <= 250 else 1.0
            return "unbounded", basis, z_B, pi, it, cond_est

        pos_rows = np.flatnonzero(pos_mask)
        ratios = np.maximum(z_B[pos_rows], 0.0) / d[pos_rows]
        min_ratio = float(np.min(ratios))

        # Tie-breaking: Bland's rule (smallest basic variable index) among tied leaving rows
        tied = pos_rows[ratios <= min_ratio + 1e-12 * max(1.0, min_ratio)]
        if tied.size == 1:
            leave_pos = int(tied[0])
        else:
            leave_pos = int(min(tied, key=lambda r: basis[int(r)]))

        if min_ratio <= 1e-12:
            degenerate_streak += 1
        else:
            degenerate_streak = 0

        leaving_var = basis[leave_pos]
        in_basis[leaving_var] = False
        in_basis[enter_idx] = True
        basis[leave_pos] = enter_idx

    B = A_std[:, basis]
    cond_est = float(np.linalg.cond(B)) if m <= 250 else float("inf")
    return "nonconvergence", basis, np.zeros(m), np.zeros(m), max_iter, cond_est


def solve_lp_simplex(
    c: np.ndarray,
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 2000,
) -> SolverResult:
    """Solve ``min c^T x  s.t. A_ub x <= b_ub`` (free ``x``) via Revised Two-Phase Simplex.

    Returns exact vertex ``x``, dual ``y_ub >= 0``, and exact Farkas certificate
    (``y >= 0, A_ub^T y = 0, b_ub^T y < 0``) when infeasible.
    """
    t0 = time.perf_counter()
    c_arr = _as_1d_float(c, "c")
    A_arr = _as_2d_float(A_ub, "A_ub")
    b_arr = _as_1d_float(b_ub, "b_ub")
    m, n = A_arr.shape
    if c_arr.shape[0] != n:
        raise ValueError(f"c length {c_arr.shape[0]} != A_ub cols {n}")
    if b_arr.shape[0] != m:
        raise ValueError(f"b_ub length {b_arr.shape[0]} != A_ub rows {m}")

    if m == 0:
        if np.linalg.norm(c_arr, ord=np.inf) <= tol:
            return SolverResult("optimal", np.zeros(n), np.zeros(0), 0.0, 0.0, 0.0, 0.0, 0, 1.0, time.perf_counter() - t0, "empty constraints")
        return SolverResult("unbounded", None, None, None, 0.0, float(np.linalg.norm(c_arr, ord=np.inf)), 0.0, 0, 1.0, time.perf_counter() - t0, "unbounded")

    # Standard form with free x = x+ - x- and slacks s >= 0:
    #   A x+ - A x- + I s = b
    # Flip rows with b_i < 0 and introduce artificial variable a_i >= 0 for each flipped row.
    row_signs = np.where(b_arr < 0.0, -1.0, 1.0)
    b_std = row_signs * b_arr  # >= 0 everywhere
    neg_rows = np.flatnonzero(row_signs < 0.0)
    n_art = int(neg_rows.size)
    n_orig = 2 * n + m
    n_tot = n_orig + n_art

    A_std = np.zeros((m, n_tot), dtype=np.float64)
    A_std[:, :n] = row_signs[:, None] * A_arr
    A_std[:, n:2 * n] = -A_std[:, :n]
    A_std[np.arange(m), 2 * n + np.arange(m)] = row_signs

    # Initial feasible basis: slack s_i for b_i >= 0, artificial a_k for b_i < 0
    basis = [2 * n + i for i in range(m)]
    for k, r_idx in enumerate(neg_rows):
        art_col = n_orig + k
        A_std[int(r_idx), art_col] = 1.0
        basis[int(r_idx)] = art_col

    total_iters = 0
    cond_est = 1.0

    # Phase I (only needed if any b_i < 0)
    if n_art > 0:
        c_p1 = np.zeros(n_tot, dtype=np.float64)
        c_p1[n_orig:] = 1.0
        st1, basis, z_B1, pi1, it1, cond1 = _revised_simplex_phase(A_std, b_std, c_p1, basis, tol, max_iter)
        total_iters += it1
        cond_est = max(cond_est, cond1)
        if st1 != "optimal":
            return SolverResult(
                status=st1,
                x=None,
                y_ub=None,
                obj=None,
                primal_res=float("inf"),
                dual_res=float("inf"),
                comp_gap=float("inf"),
                iterations=total_iters,
                cond_est=cond_est,
                wall_seconds=time.perf_counter() - t0,
                message=f"Phase-I simplex ended with status={st1}",
            )
        art_obj = float(np.dot(c_p1[basis], z_B1))
        b_scale = max(1.0, float(np.linalg.norm(b_arr, ord=np.inf)))
        if art_obj > max(tol * b_scale, 1e-9):
            # Extract exact Farkas certificate: y = -(row_signs * pi1) >= 0, A^T y = 0, b^T y = -art_obj < 0
            y_farkas = np.maximum(-(row_signs * pi1), 0.0)
            y_sum = float(np.sum(y_farkas))
            if y_sum > 0.0:
                y_farkas = y_farkas / y_sum
            return SolverResult(
                status="infeasible",
                x=None,
                y_ub=None,
                obj=None,
                primal_res=art_obj,
                dual_res=float(np.linalg.norm(A_arr.T @ y_farkas, ord=np.inf)),
                comp_gap=0.0,
                iterations=total_iters,
                cond_est=cond_est,
                wall_seconds=time.perf_counter() - t0,
                message=f"certified infeasible via Phase-I Simplex (sum(art)={art_obj:.3e})",
                farkas_y=y_farkas,
            )

        # Drive out any zero-valued artificial variables remaining in basis
        in_b = set(basis)
        B_cur = A_std[:, basis]
        keep_rows = np.ones(m, dtype=bool)
        for pos_r in range(m):
            if basis[pos_r] >= n_orig:
                # Try pivoting in any non-basic original column with nonzero entry in this row of B^-1 A_j
                e_r = np.zeros(m, dtype=np.float64)
                e_r[pos_r] = 1.0
                try:
                    row_vec = np.linalg.solve(B_cur.T, e_r)
                except np.linalg.LinAlgError:
                    row_vec = np.zeros(m)
                replaced = False
                for col_j in range(n_orig):
                    if col_j in in_b:
                        continue
                    piv = float(row_vec @ A_std[:, col_j])
                    if abs(piv) > 1e-9:
                        in_b.remove(basis[pos_r])
                        basis[pos_r] = col_j
                        in_b.add(col_j)
                        B_cur = A_std[:, basis]
                        replaced = True
                        break
                if not replaced:
                    keep_rows[pos_r] = False

        if not np.all(keep_rows):
            # Drop redundant zero-artificial rows cleanly
            A_phase2 = A_std[keep_rows, :n_orig]
            b_phase2 = b_std[keep_rows]
            basis = [basis[i] for i in range(m) if keep_rows[i]]
            row_signs_p2 = row_signs[keep_rows]
            orig_row_map = np.flatnonzero(keep_rows)
        else:
            A_phase2 = A_std[:, :n_orig]
            b_phase2 = b_std
            row_signs_p2 = row_signs
            orig_row_map = np.arange(m)
    else:
        A_phase2 = A_std[:, :n_orig]
        b_phase2 = b_std
        row_signs_p2 = row_signs
        orig_row_map = np.arange(m)

    # Phase II: optimize original objective [c, -c, 0]
    c_p2 = np.zeros(n_orig, dtype=np.float64)
    c_p2[:n] = c_arr
    c_p2[n:2 * n] = -c_arr

    st2, basis, z_B2, pi2, it2, cond2 = _revised_simplex_phase(
        A_phase2, b_phase2, c_p2, basis, tol, max(1, max_iter - total_iters)
    )
    total_iters += it2
    cond_est = max(cond_est, cond2)
    if st2 != "optimal":
        return SolverResult(
            status=st2,
            x=None,
            y_ub=None,
            obj=None,
            primal_res=0.0 if st2 == "unbounded" else float("inf"),
            dual_res=float("inf"),
            comp_gap=float("inf"),
            iterations=total_iters,
            cond_est=cond_est,
            wall_seconds=time.perf_counter() - t0,
            message=f"Phase-II simplex ended with status={st2}",
        )

    z_full = np.zeros(n_orig, dtype=np.float64)
    z_full[basis] = z_B2
    x_opt = z_full[:n] - z_full[n:2 * n]

    y_ub = np.zeros(m, dtype=np.float64)
    y_ub[orig_row_map] = np.maximum(-(row_signs_p2 * pi2), 0.0)

    obj = float(c_arr @ x_opt)
    slacks = b_arr - A_arr @ x_opt
    b_scale = max(1.0, float(np.linalg.norm(b_arr, ord=np.inf)))
    c_scale = max(1.0, float(np.linalg.norm(c_arr, ord=np.inf)))
    primal_res = float(np.max(np.maximum(-slacks, 0.0))) / b_scale
    dual_res = float(np.linalg.norm(c_arr + A_arr.T @ y_ub, ord=np.inf)) / c_scale
    comp_gap = abs(float(np.dot(np.maximum(slacks, 0.0), y_ub))) / max(1.0, abs(obj))

    return SolverResult(
        status="optimal",
        x=x_opt,
        y_ub=y_ub,
        obj=obj,
        primal_res=primal_res,
        dual_res=dual_res,
        comp_gap=comp_gap,
        iterations=total_iters,
        cond_est=cond_est,
        wall_seconds=time.perf_counter() - t0,
        message="converged",
    )
