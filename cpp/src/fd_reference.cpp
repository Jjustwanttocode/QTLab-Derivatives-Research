// OE-20 independent finite-difference reference (docs/oe20_spec.md section 3). See the header for the
// independence statement: nothing here includes or calls the CRR / IV code.

#include "qtlab/fd_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace qtlab {
namespace fdref {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kMaxAbsRateExpiry = 200.0;

void validate_params(const Params& p, bool allow_zero_expiry_or_sigma) {
    if (!std::isfinite(p.spot) || !(p.spot > 0.0)) {
        throw std::invalid_argument("fdref: spot S must be finite and > 0");
    }
    if (!std::isfinite(p.strike) || !(p.strike > 0.0)) {
        throw std::invalid_argument("fdref: strike K must be finite and > 0");
    }
    if (!std::isfinite(p.rate) || !std::isfinite(p.dividend)) {
        throw std::invalid_argument("fdref: rate r and dividend q must be finite");
    }
    if (!std::isfinite(p.expiry) || (allow_zero_expiry_or_sigma ? (p.expiry < 0.0) : !(p.expiry > 0.0))) {
        throw std::invalid_argument(allow_zero_expiry_or_sigma ? "fdref: expiry T must be finite and >= 0"
                                                               : "fdref: expiry T must be finite and > 0");
    }
    if (!std::isfinite(p.sigma) || (allow_zero_expiry_or_sigma ? (p.sigma < 0.0) : !(p.sigma > 0.0))) {
        throw std::invalid_argument(allow_zero_expiry_or_sigma ? "fdref: sigma must be finite and >= 0"
                                                               : "fdref: sigma must be finite and > 0");
    }
}

double ncdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

double payoff(Type t, double s, double k) { return t == Type::Call ? std::max(s - k, 0.0) : std::max(k - s, 0.0); }

// Exact average of the payoff over the cell [xa, xb] in x = ln S (pre-/post-kink / straddling cases).
double cell_average(Type t, double k, double xa, double xb) {
    const double lk = std::log(k);
    const double dx = xb - xa;
    if (t == Type::Call) {
        if (xb <= lk) return 0.0;
        if (xa >= lk) return (std::exp(xb) - std::exp(xa)) / dx - k;
        return (std::exp(xb) - k - k * (xb - lk)) / dx;
    }
    if (xa >= lk) return 0.0;
    if (xb <= lk) return k - (std::exp(xb) - std::exp(xa)) / dx;
    return (k * (lk - xa) - (k - std::exp(xa))) / dx;
}

struct Boundary {
    // Dirichlet data at the two far nodes at time-to-maturity tau (spec 3.3).
    const Params& p;
    bool american;
    double s_lo, s_hi;
    double low(double tau) const {
        if (p.type == Type::Call) return 0.0;
        const double eu = p.strike * std::exp(-p.rate * tau) - s_lo * std::exp(-p.dividend * tau);
        return american ? std::max(p.strike - s_lo, eu) : eu;
    }
    double high(double tau) const {
        if (p.type == Type::Put) return 0.0;
        const double eu = s_hi * std::exp(-p.dividend * tau) - p.strike * std::exp(-p.rate * tau);
        return american ? std::max(s_hi - p.strike, eu) : eu;
    }
};

}  // namespace

// ---------------------------------------------------------------------------------------------------
// elementary helpers
// ---------------------------------------------------------------------------------------------------
double bsm_price(const Params& p) {
    validate_params(p, false);
    const double sq = p.sigma * std::sqrt(p.expiry);
    const double d1 = (std::log(p.spot / p.strike) + (p.rate - p.dividend + 0.5 * p.sigma * p.sigma) * p.expiry) / sq;
    const double d2 = d1 - sq;
    const double df = std::exp(-p.rate * p.expiry), dq = std::exp(-p.dividend * p.expiry);
    if (p.type == Type::Call) return p.spot * dq * ncdf(d1) - p.strike * df * ncdf(d2);
    return p.strike * df * ncdf(-d2) - p.spot * dq * ncdf(-d1);
}

double intrinsic(const Params& p) { return payoff(p.type, p.spot, p.strike); }

double half_width(const Params& p) {
    validate_params(p, true);
    const double sq = p.sigma * std::sqrt(p.expiry);
    return std::max(6.0 * sq, std::fabs(std::log(p.strike / p.spot)) + 4.0 * sq);
}

double zero_vol_american(const Params& p) {
    validate_params(p, true);
    // Deterministic spot S e^{(r-q)t}; value = max_{t in [0,T]} e^{-rt} payoff. The discounted exercise value
    // f(t) = +-(S e^{-qt} - K e^{-rt}) is smooth, so the maximum is at t in {0, T, t*}, t* = ln(rK/(qS))/(r-q).
    auto f = [&](double t) {
        const double v = p.type == Type::Call ? p.spot * std::exp(-p.dividend * t) - p.strike * std::exp(-p.rate * t)
                                              : p.strike * std::exp(-p.rate * t) - p.spot * std::exp(-p.dividend * t);
        return std::max(v, 0.0);
    };
    double best = std::max(f(0.0), f(p.expiry));
    if (p.rate * p.dividend > 0.0 && p.rate != p.dividend) {
        const double ts = std::log(p.rate * p.strike / (p.dividend * p.spot)) / (p.rate - p.dividend);
        if (ts > 0.0 && ts < p.expiry) best = std::max(best, f(ts));
    }
    return best;
}

double node_spot(const Params& p, int J, double W, int j) {
    if (j == J) return p.spot;
    return std::exp(std::log(p.spot) + (j - J) * (W / J));
}

// ---------------------------------------------------------------------------------------------------
// one PDE solve
// ---------------------------------------------------------------------------------------------------
SolveResult solve(const Params& p, bool american, Lcp lcp, int J, int M, double W) {
    if (J < 2 || M < 2) throw std::invalid_argument("fd solve needs J >= 2 and M >= 2");
    if (!std::isfinite(W) || !(W > 0.0)) {
        throw std::invalid_argument("fd solve needs finite half-width W > 0");
    }
    validate_params(p, false);
    const int n = 2 * J + 1;
    const double dx = W / J;
    const double s2 = p.sigma * p.sigma;
    const double mu = p.rate - p.dividend - 0.5 * s2;
    const double ca = 0.5 * s2 / (dx * dx) - mu / (2.0 * dx);   // coefficient of V_{j-1}
    const double cc = 0.5 * s2 / (dx * dx) + mu / (2.0 * dx);   // coefficient of V_{j+1}
    const double cb = -s2 / (dx * dx) - p.rate;                 // coefficient of V_j
    const double x0 = std::log(p.spot);

    SolveResult out;
    out.peclet = std::fabs(mu) * dx / s2;

    std::vector<double> s(static_cast<std::size_t>(n)), g(static_cast<std::size_t>(n)), v(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j) {
        const double x = x0 + (j - J) * dx;
        s[static_cast<std::size_t>(j)] = (j == J) ? p.spot : std::exp(x);
        g[static_cast<std::size_t>(j)] = payoff(p.type, s[static_cast<std::size_t>(j)], p.strike);
    }
    for (int j = 1; j < n - 1; ++j) {
        const double x = x0 + (j - J) * dx;
        v[static_cast<std::size_t>(j)] = cell_average(p.type, p.strike, x - 0.5 * dx, x + 0.5 * dx);
    }
    v[0] = g[0];
    v[static_cast<std::size_t>(n - 1)] = g[static_cast<std::size_t>(n - 1)];

    const Boundary bd{p, american, s[0], s[static_cast<std::size_t>(n - 1)]};
    const double dt = p.expiry / M;
    const double tol = kPsorTolRel * std::max(p.spot, p.strike);
    std::vector<double> rhs(static_cast<std::size_t>(n)), dp(static_cast<std::size_t>(n)), rp(static_cast<std::size_t>(n));

    double tau = 0.0;
    const int n_steps = 4 + (M - 2);
    const double eps = std::numeric_limits<double>::epsilon();
    if (std::fabs(p.rate * p.expiry) > kMaxAbsRateExpiry || std::fabs(p.dividend * p.expiry) > kMaxAbsRateExpiry) {
        // Extreme |r*T| or |q*T| overflows discount factors / violates M-matrix; abort cleanly instead of stalling PSOR.
        out.m_matrix_ok = false;
        out.converged = false;
        out.v = std::move(v);
        return out;
    }
    for (int step = 0; step < n_steps; ++step) {
        const bool euler = step < 4;                    // Rannacher start-up: 4 half-size implicit-Euler steps
        const double theta = euler ? 1.0 : 0.5;
        const double h = euler ? 0.5 * dt : dt;
        if (!(1.0 + theta * h * p.rate > 0.0)) {
            out.m_matrix_ok = false;
            out.converged = false;
            break;
        }
        const double lo = -theta * h * ca, di = 1.0 - theta * h * cb, up = -theta * h * cc;
        const double w = (1.0 - theta) * h;
        for (int i = 1; i < n - 1; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            rhs[k] = v[k] + w * (ca * v[k - 1] + cb * v[k] + cc * v[k + 1]);
        }
        tau += h;
        v[0] = bd.low(tau);
        v[static_cast<std::size_t>(n - 1)] = bd.high(tau);
        if (!std::isfinite(v[0]) || !std::isfinite(v[static_cast<std::size_t>(n - 1)])) {
            out.m_matrix_ok = false;
            out.converged = false;
            break;
        }

        if (lcp == Lcp::Psor) {
            double* const vp = v.data();
            const double* const gp = g.data();
            double* const rhs_ptr = rhs.data();
            // Exact algebraic hoisting of the constant step coefficients out of the inner PSOR sweep:
            //   y = (rhs[k] - lo*v[k-1] - up*v[k+1]) / di
            //   nv = v[k] + omega*(y - v[k]) = (omega/di)*rhs[k] + (1-omega)*v[k] - (omega*lo/di)*v[k-1] - (omega*up/di)*v[k+1]
            const double w_inv_di = kPsorOmega / di;
            const double a_coef = lo * w_inv_di;
            const double b_coef = up * w_inv_di;
            const double c_coef = 1.0 - kPsorOmega;
            for (int i = 1; i < n - 1; ++i) {
                if (vp[i] < gp[i]) vp[i] = gp[i];
                rhs_ptr[i] *= w_inv_di;
            }
            bool done = false;
            int sweeps = 0;
            // Stopping rule (OE-20-CORR-R1 D1, see docs/oe20_benchmark_report.md section 2):
            // 1. Per-node sub-ULP rounding filter: ignore increments <= 32*eps*max(|nv|, K) at each node so large far-field
            //    call values (S_{2J} ~ 8.9e4) cannot inflate the floor and halt convergence near spot/ATM.
            // 2. Consecutive-sweep Aitken hysteresis (sweeps >= 2, rho = max(rho_curr, rho_prev)) bounds the remaining
            //    linear-convergence error <= tol without single-sweep ratio dips.
            double prev_diff = 0.0;
            double prev_rho = 0.999999;
            while (sweeps < kPsorMaxSweeps) {
                ++sweeps;
                double eff_maxdiff = 0.0;
                double prev_v = vp[0];
                bool nonfinite = false;
                for (int i = 1; i < n - 1; ++i) {
                    const double old_v = vp[i];
                    double nv = (rhs_ptr[i] + c_coef * old_v - b_coef * vp[i + 1]) - a_coef * prev_v;
                    if (nv < gp[i]) nv = gp[i];
                    if (!std::isfinite(nv)) {
                        nonfinite = true;
                        break;
                    }
                    const double d = std::fabs(nv - old_v);
                    const double node_floor = 32.0 * eps * std::max(std::fabs(nv), p.strike);
                    if (d > node_floor && d > eff_maxdiff) eff_maxdiff = d;
                    vp[i] = nv;
                    prev_v = nv;
                }
                if (nonfinite) {
                    out.converged = false;
                    out.m_matrix_ok = false;
                    break;
                }
                if (eff_maxdiff == 0.0) {
                    done = true;
                    break;
                }
                if (sweeps >= 2) {
                    const double rho_curr = (prev_diff > 0.0) ? std::min(eff_maxdiff / prev_diff, 0.999999) : 0.999999;
                    const double rho = std::max(rho_curr, prev_rho);
                    if (eff_maxdiff <= tol && eff_maxdiff * rho / (1.0 - rho) <= tol) {
                        done = true;
                        break;
                    }
                    prev_rho = rho_curr;
                }
                prev_diff = eff_maxdiff;
            }
            if (!done) out.converged = false;
            out.max_sweeps = std::max(out.max_sweeps, sweeps);
            out.total_sweeps += sweeps;
            if (!out.m_matrix_ok) break;
            continue;
        }

        // Direct tridiagonal solves (constant coefficients; elimination recomputed per step, O(n)).
        const bool put_bs = (lcp == Lcp::BrennanSchwartz && p.type == Type::Put);
        if (put_bs) {
            // Eliminate from the top so the projected back-substitution starts at low S (exercise region).
            rhs[static_cast<std::size_t>(n - 2)] -= up * v[static_cast<std::size_t>(n - 1)];
            dp[static_cast<std::size_t>(n - 2)] = di;
            rp[static_cast<std::size_t>(n - 2)] = rhs[static_cast<std::size_t>(n - 2)];
            for (int i = n - 3; i >= 1; --i) {
                const std::size_t k = static_cast<std::size_t>(i);
                const double m = up / dp[k + 1];
                dp[k] = di - m * lo;
                rp[k] = rhs[k] - m * rp[k + 1];
            }
            for (int i = 1; i < n - 1; ++i) {
                const std::size_t k = static_cast<std::size_t>(i);
                const double val = (rp[k] - lo * v[k - 1]) / dp[k];
                v[k] = std::max(val, g[k]);
            }
        } else {
            // Forward elimination from low S, back-substitution from high S (projected for a call BS).
            rhs[1] -= lo * v[0];
            dp[1] = di;
            rp[1] = rhs[1];
            for (int i = 2; i < n - 1; ++i) {
                const std::size_t k = static_cast<std::size_t>(i);
                const double m = lo / dp[k - 1];
                dp[k] = di - m * up;
                rp[k] = rhs[k] - m * rp[k - 1];
            }
            const bool project = (lcp == Lcp::BrennanSchwartz);
            for (int i = n - 2; i >= 1; --i) {
                const std::size_t k = static_cast<std::size_t>(i);
                const double val = (rp[k] - up * v[k + 1]) / dp[k];
                v[k] = project ? std::max(val, g[k]) : val;
            }
        }
    }
    out.v = std::move(v);
    return out;
}

// ---------------------------------------------------------------------------------------------------
// three-level reference
// ---------------------------------------------------------------------------------------------------
Quantity richardson(const double v[kLevels], double scale) {
    Quantity q;
    for (int i = 0; i < kLevels; ++i) q.v[i] = v[i];
    const double d12 = std::fabs(v[0] - v[1]);
    const double d23 = std::fabs(v[1] - v[2]);
    q.v_r = v[2] + (v[2] - v[1]) / 3.0;
    q.e_ref = d23;
    const double eps = 1e-8 * scale;
    q.order = (d23 > 0.0 && d12 > 0.0) ? std::log2(d12 / d23) : 0.0;
    q.stable = true;
    for (int i = 0; i < kLevels; ++i) {
        if (!std::isfinite(v[i])) {
            q.stable = false;
            q.why = "nonfinite";
            return q;
        }
    }
    if (!(d23 <= d12 || d12 <= eps)) {
        q.stable = false;
        q.why = "non_monotone_convergence";
    } else if (d12 > eps && d23 > 1e-14 * scale && !(q.order >= 1.0 && q.order <= 3.0)) {
        q.stable = false;
        q.why = "order_out_of_range";
    }
    return q;
}

namespace {

struct LevelValues {
    double price = kNaN, delta = kNaN, gamma = kNaN, vega = kNaN, euro = kNaN;
};

void greeks_at_centre(const Params& p, int J, double W, const std::vector<double>& v, double& delta, double& gamma) {
    const double sm = node_spot(p, J, W, J - 1), s0 = p.spot, sp = node_spot(p, J, W, J + 1);
    const double vm = v[static_cast<std::size_t>(J - 1)], v0 = v[static_cast<std::size_t>(J)],
                 vp = v[static_cast<std::size_t>(J + 1)];
    delta = (vp - vm) / (sp - sm);
    gamma = 2.0 * ((vp - v0) / (sp - s0) - (v0 - vm) / (s0 - sm)) / (sp - sm);
}

}  // namespace

Reference reference(const Params& p, bool with_vega) {
    // Validate domain and finiteness BEFORE any exact_boundary short-circuit (OE-20-CORR-R1).
    validate_params(p, true);
    Reference ref;
    ref.params = p;
    ref.intrinsic = intrinsic(p);
    if (p.expiry == 0.0 || p.sigma == 0.0) {
        ref.exact_boundary = true;
        ref.boundary_kind = (p.expiry == 0.0) ? "expired" : "zero_vol";
        const double val = (p.expiry == 0.0) ? ref.intrinsic : zero_vol_american(p);
        for (Quantity* q : {&ref.price, &ref.euro}) {
            for (double& x : q->v) x = val;
            q->v_r = val;
            q->e_ref = 0.0;
            q->stable = true;
        }
        for (Quantity* q : {&ref.delta, &ref.gamma, &ref.vega}) {
            for (double& x : q->v) x = kNaN;
            q->v_r = kNaN;
            q->stable = false;
            q->why = "undefined_at_boundary";
        }
        ref.bsm = (p.expiry > 0.0 && p.sigma > 0.0) ? bsm_price(p) : kNaN;
        ref.status = "exact_boundary";
        return ref;
    }

    ref.bsm = bsm_price(p);
    const double W = half_width(p);
    double price[kLevels], delta[kLevels], gamma[kLevels], vega[kLevels], euro[kLevels];
    ref.lb_min_vs_intrinsic = std::numeric_limits<double>::infinity();
    ref.lb_min_vs_european = std::numeric_limits<double>::infinity();
    const double hv = std::min(0.01, 0.5 * p.sigma);
    const double scale = std::max(p.spot, p.strike);

    for (int lev = 0; lev < kLevels; ++lev) {
        const int J = kLevelJ[lev], M = kLevelM[lev];
        const SolveResult ps = solve(p, true, Lcp::Psor, J, M, W);
        const SolveResult bs = solve(p, true, Lcp::BrennanSchwartz, J, M, W);
        const SolveResult eu = solve(p, false, Lcp::Linear, J, M, W);
        if (lev == 0) ref.peclet = ps.peclet;
        if (!ps.converged) ref.psor_converged = false;
        if (!ps.m_matrix_ok || !bs.m_matrix_ok || !eu.m_matrix_ok) ref.m_matrix_ok = false;
        ref.max_sweeps = std::max(ref.max_sweeps, ps.max_sweeps);

        double diff = 0.0, lb_i = std::numeric_limits<double>::infinity(), lb_e = std::numeric_limits<double>::infinity();
        int central = 0;
        for (std::size_t j = 0; j < ps.v.size(); ++j) {
            diff = std::max(diff, std::fabs(ps.v[j] - bs.v[j]));
            const double sj = node_spot(p, J, W, static_cast<int>(j));
            lb_i = std::min(lb_i, ps.v[j] - payoff(p.type, sj, p.strike));
            lb_e = std::min(lb_e, ps.v[j] - eu.v[j]);
            if (std::abs(static_cast<int>(j) - J) <= J / 2 && ps.v[j] - eu.v[j] > 1e-8 * p.spot) ++central;
        }
        ref.lcp_max_diff = std::max(ref.lcp_max_diff, diff);
        if (diff > kLcpAgreementRel * scale) ref.lcp_ok = false;
        ref.lb_min_vs_intrinsic = std::min(ref.lb_min_vs_intrinsic, lb_i);
        ref.lb_min_vs_european = std::min(ref.lb_min_vs_european, lb_e);
        if (lev == kLevels - 1) ref.central_early_exercise_nodes = central;

        price[lev] = ps.v[static_cast<std::size_t>(J)];
        euro[lev] = eu.v[static_cast<std::size_t>(J)];
        greeks_at_centre(p, J, W, ps.v, delta[lev], gamma[lev]);
        vega[lev] = kNaN;
        if (with_vega) {
            Params up = p, dn = p;
            up.sigma = p.sigma + hv;
            dn.sigma = p.sigma - hv;
            const SolveResult su = solve(up, true, Lcp::Psor, J, M, W);   // unbumped grid (W, dx, dt held fixed)
            const SolveResult sd = solve(dn, true, Lcp::Psor, J, M, W);
            if (!su.converged || !sd.converged) ref.psor_converged = false;
            ref.max_sweeps = std::max(ref.max_sweeps, std::max(su.max_sweeps, sd.max_sweeps));
            vega[lev] = (su.v[static_cast<std::size_t>(J)] - sd.v[static_cast<std::size_t>(J)]) / (2.0 * hv) * 0.01;
        }
    }
    ref.price = richardson(price, p.spot);
    ref.euro = richardson(euro, p.spot);
    ref.delta = richardson(delta, 1.0);
    ref.gamma = richardson(gamma, 1.0 / p.spot);
    if (with_vega) ref.vega = richardson(vega, p.spot);
    else ref.vega.why = "not_computed";

    std::string reasons;
    auto add = [&](const std::string& r) { reasons += (reasons.empty() ? "" : ",") + r; };
    if (!ref.psor_converged) add("unstable_psor");
    if (!ref.lcp_ok) add("unstable_lcp");
    if (ref.peclet > 1.0) {
        ref.peclet_ok = false;
        add("unstable_peclet");
    }
    if (!ref.m_matrix_ok) add("unstable_m_matrix");
    if (!ref.price.stable) add("unstable_price:" + ref.price.why);
    ref.status = reasons.empty() ? "stable" : "reference_unstable:" + reasons;
    return ref;
}

}  // namespace fdref
}  // namespace qtlab
