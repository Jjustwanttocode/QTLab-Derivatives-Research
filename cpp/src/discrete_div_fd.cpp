// OE-50: Event-aligned discrete cash-dividend finite-difference pricer (docs/oe50_spec.md).

#include "qtlab/discrete_div_fd.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace qtlab {
namespace discdiv {

namespace {

using qtlab::fdref::Lcp;
using qtlab::fdref::Params;
using qtlab::fdref::Quantity;
using qtlab::fdref::Reference;
using qtlab::fdref::Type;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

void validate_params(const Params& p, bool allow_zero_expiry_or_sigma) {
    if (!std::isfinite(p.spot) || !(p.spot > 0.0)) {
        throw std::invalid_argument("INVALID_ARGUMENT: spot S must be finite and > 0");
    }
    if (!std::isfinite(p.strike) || !(p.strike > 0.0)) {
        throw std::invalid_argument("INVALID_ARGUMENT: strike K must be finite and > 0");
    }
    if (!std::isfinite(p.rate) || !std::isfinite(p.dividend)) {
        throw std::invalid_argument("INVALID_ARGUMENT: rate r and dividend q must be finite");
    }
    if (!std::isfinite(p.expiry) || (allow_zero_expiry_or_sigma ? (p.expiry < 0.0) : !(p.expiry > 0.0))) {
        throw std::invalid_argument(allow_zero_expiry_or_sigma ? "INVALID_ARGUMENT: expiry T must be finite and >= 0"
                                                               : "INVALID_ARGUMENT: expiry T must be finite and > 0");
    }
    if (!std::isfinite(p.sigma) || (allow_zero_expiry_or_sigma ? (p.sigma < 0.0) : !(p.sigma > 0.0))) {
        throw std::invalid_argument(allow_zero_expiry_or_sigma ? "INVALID_ARGUMENT: sigma must be finite and >= 0"
                                                               : "INVALID_ARGUMENT: sigma must be finite and > 0");
    }
}

double payoff(Type t, double s, double k) { return t == Type::Call ? std::max(s - k, 0.0) : std::max(k - s, 0.0); }

// Exact PVF cell average of linear payoff in S over [a, b].
double cell_average_s(Type t, double k, double a, double b) {
    const double ds = b - a;
    if (t == Type::Call) {
        if (b <= k) return 0.0;
        if (a >= k) return 0.5 * (a + b) - k;
        const double d = b - k;
        return 0.5 * d * d / ds;
    }
    if (a >= k) return 0.0;
    if (b <= k) return k - 0.5 * (a + b);
    const double d = k - a;
    return 0.5 * d * d / ds;
}

// 4-point cubic Lagrange interpolation on uniform grid v[0..J] at fractional index u = S_q / dS,
// switching to linear in the two boundary cells (i == 0 and i == J - 1).
double interp_uniform(const std::vector<double>& v, double u) {
    if (v.size() < 2 || !std::isfinite(u)) {
        throw std::invalid_argument("INVALID_ARGUMENT: non-finite interpolation coordinate or invalid grid");
    }
    const int J = static_cast<int>(v.size()) - 1;
    if (u <= 0.0) return v[0];
    if (u >= static_cast<double>(J)) return v[static_cast<std::size_t>(J)];
    int i = static_cast<int>(std::floor(u));
    if (i >= J) i = J - 1;
    const double xi = u - static_cast<double>(i);
    if (i == 0 || i == J - 1) {
        return (1.0 - xi) * v[static_cast<std::size_t>(i)] + xi * v[static_cast<std::size_t>(i + 1)];
    }
    const double wm1 = -xi * (1.0 - xi) * (2.0 - xi) / 6.0;
    const double w0 = (1.0 + xi) * (1.0 - xi) * (2.0 - xi) / 2.0;
    const double w1 = (1.0 + xi) * xi * (2.0 - xi) / 2.0;
    const double w2 = -(1.0 + xi) * xi * (1.0 - xi) / 6.0;
    return wm1 * v[static_cast<std::size_t>(i - 1)] + w0 * v[static_cast<std::size_t>(i)] +
           w1 * v[static_cast<std::size_t>(i + 1)] + w2 * v[static_cast<std::size_t>(i + 2)];
}

struct UniformGrid {
    int J = 0;
    int j0 = 0;
    double ds = 0.0;
    double smax = 0.0;
};

UniformGrid make_grid(const Params& p, int J, double fixed_smax = 0.0, int forced_j0 = 0) {
    UniformGrid g;
    g.J = J;
    if (forced_j0 > 0) {
        g.j0 = forced_j0;
    } else {
        const double target_smax =
            (fixed_smax > 0.0) ? fixed_smax
                               : std::max(p.spot, p.strike) * std::max(4.0, std::exp(6.0 * p.sigma * std::sqrt(p.expiry)));
        long long j0 = std::llround(static_cast<double>(J) * p.spot / target_smax);
        if (j0 < 2) j0 = 2;
        if (j0 > J - 2) j0 = J - 2;
        g.j0 = static_cast<int>(j0);
    }
    g.ds = p.spot / static_cast<double>(g.j0);
    g.smax = static_cast<double>(J) * g.ds;
    return g;
}

struct StepResult {
    std::vector<double> v;
    bool converged = true;
    bool m_matrix_ok = true;
    int max_sweeps = 0;
    int non_jump_interior_binding = 0;
    int jump_binding = 0;
};

// Boundary values at forward time t in [0, T], given active events strictly after t (index >= next_evt).
void boundary_values(const Params& p, bool american, Dynamics dyn, double smax, double t,
                     const std::vector<DividendEvent>& active, std::size_t next_evt, double& v_lo, double& v_hi) {
    const double tau = p.expiry - t;
    const double df = std::exp(-p.rate * tau);
    if (p.type == Type::Put) {
        v_lo = american ? p.strike : p.strike * df;
        v_hi = 0.0;
        return;
    }
    v_lo = 0.0;
    double eu_hi = 0.0;
    if (dyn == Dynamics::CashJump) {
        double pv = 0.0;
        for (std::size_t k = next_evt; k < active.size(); ++k) {
            pv += active[k].amount * std::exp(-p.rate * (active[k].time - t));
        }
        eu_hi = std::max(0.0, smax - pv - p.strike * df);
    } else {
        double prod = 1.0;
        for (std::size_t k = next_evt; k < active.size(); ++k) prod *= (1.0 - active[k].amount);
        eu_hi = std::max(0.0, smax * prod - p.strike * df);
    }
    v_hi = american ? std::max(smax - p.strike, eu_hi) : eu_hi;
}

StepResult solve_uniform_s(const Params& p, const std::vector<DividendEvent>& active, bool american, Lcp lcp,
                           const UniformGrid& grid, int M_total, Dynamics dyn, int refine_mult = 1) {
    const int J = grid.J;
    const int n = J + 1;
    const double s2 = p.sigma * p.sigma;
    const double r = p.rate;
    const double tol = kPsorTolRel * std::max(p.spot, p.strike);
    const double omega = qtlab::fdref::kPsorOmega;
    const double eps = std::numeric_limits<double>::epsilon();
    const double eps_bind = 1e-10 * p.spot;
    const int interior_hi = (3 * J) / 4;

    std::vector<double> g(static_cast<std::size_t>(n)), v(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j) {
        const double sj = (j == grid.j0) ? p.spot : static_cast<double>(j) * grid.ds;
        g[static_cast<std::size_t>(j)] = payoff(p.type, sj, p.strike);
    }
    for (int j = 1; j < J; ++j) {
        const double sj = static_cast<double>(j) * grid.ds;
        v[static_cast<std::size_t>(j)] = cell_average_s(p.type, p.strike, sj - 0.5 * grid.ds, sj + 0.5 * grid.ds);
    }
    v[0] = g[0];
    v[static_cast<std::size_t>(J)] = g[static_cast<std::size_t>(J)];

    // Spatial operator coefficients ca[j], cb[j], cc[j] for j = 1..J-1 (q = 0 between events).
    // Use central differencing everywhere s2 * j >= |r|; switch to first-order upwind drift at the
    // few boundary-adjacent nodes near S = 0 where s2 * j < |r| so ca[j] >= 0 and cc[j] >= 0 hold strictly
    // (preserving the M-matrix property for I - theta * h * L whenever 1 + theta * h * r > 0).
    std::vector<double> ca(static_cast<std::size_t>(n)), cb(static_cast<std::size_t>(n)), cc(static_cast<std::size_t>(n));
    for (int j = 1; j < J; ++j) {
        const double jf = static_cast<double>(j);
        const double j2 = jf * jf;
        const std::size_t k = static_cast<std::size_t>(j);
        if (s2 * jf >= std::fabs(r)) {
            ca[k] = 0.5 * s2 * j2 - 0.5 * r * jf;
            cb[k] = -s2 * j2 - r;
            cc[k] = 0.5 * s2 * j2 + 0.5 * r * jf;
        } else if (r > 0.0) {
            // Forward upwind drift: r * S_j * (V_{j+1} - V_j) / dS
            ca[k] = 0.5 * s2 * j2;
            cb[k] = -s2 * j2 - r * jf - r;
            cc[k] = 0.5 * s2 * j2 + r * jf;
        } else {
            // Backward upwind drift (r < 0): r * S_j * (V_j - V_{j-1}) / dS
            ca[k] = 0.5 * s2 * j2 - r * jf;
            cb[k] = -s2 * j2 + r * jf - r;
            cc[k] = 0.5 * s2 * j2;
        }
    }

    // Event-aligned forward-time knots: knots[0]=0, knots[1]=t_1, ..., knots[m]=t_m, knots[m+1]=T.
    std::vector<double> knots;
    knots.push_back(0.0);
    for (const auto& ev : active) knots.push_back(ev.time);
    knots.push_back(p.expiry);

    std::vector<double> rhs(static_cast<std::size_t>(n)), dp(static_cast<std::size_t>(n)), rp(static_cast<std::size_t>(n));
    std::vector<double> lo(static_cast<std::size_t>(n)), di(static_cast<std::size_t>(n)), up(static_cast<std::size_t>(n));
    std::vector<double> a_c(static_cast<std::size_t>(n)), b_c(static_cast<std::size_t>(n)), w_inv(static_cast<std::size_t>(n));
    std::vector<double> v_tmp(static_cast<std::size_t>(n));

    StepResult out;
    const int n_seg = static_cast<int>(knots.size()) - 1;
    // March backward from segment n_seg - 1 down to 0.
    for (int seg = n_seg - 1; seg >= 0; --seg) {
        const double t_hi = knots[static_cast<std::size_t>(seg + 1)];
        const double t_lo = knots[static_cast<std::size_t>(seg)];
        const double seg_len = t_hi - t_lo;
        // Dividends strictly after any t inside (t_lo, t_hi): active[seg..m-1].
        const std::size_t next_evt = static_cast<std::size_t>(seg);
        const int base_m = M_total / refine_mult;
        const int m_seg_base = std::max(4, static_cast<int>(std::llround(static_cast<double>(base_m) * seg_len / p.expiry)));
        const int m_seg = m_seg_base * refine_mult;
        const double dt = seg_len / static_cast<double>(m_seg);
        const int n_steps = 4 + (m_seg - 2);   // 4 Rannacher implicit-Euler half-steps + (m_seg - 2) CN steps

        auto prep_phase = [&](double theta, double h) {
            if (!(1.0 + theta * h * r > 0.0)) out.m_matrix_ok = false;
            for (int j = 1; j < J; ++j) {
                const std::size_t k = static_cast<std::size_t>(j);
                lo[k] = -theta * h * ca[k];
                di[k] = 1.0 - theta * h * cb[k];
                up[k] = -theta * h * cc[k];
                if (!(lo[k] <= 0.0 && up[k] <= 0.0 && di[k] > 0.0 && (di[k] + lo[k] + up[k]) > 0.0)) {
                    out.m_matrix_ok = false;
                }
                w_inv[k] = omega / di[k];
                a_c[k] = lo[k] * w_inv[k];
                b_c[k] = up[k] * w_inv[k];
            }
        };

        double t_cur = t_hi;
        for (int step = 0; step < n_steps; ++step) {
            const bool euler = (step < 4);
            const double theta = euler ? 1.0 : 0.5;
            const double h = euler ? 0.5 * dt : dt;
            if (step == 0 || step == 4) {
                prep_phase(theta, h);
                if (!out.m_matrix_ok) {
                    out.converged = false;
                    break;
                }
            }

            const double w = (1.0 - theta) * h;
            for (int j = 1; j < J; ++j) {
                const std::size_t k = static_cast<std::size_t>(j);
                rhs[k] = v[k] + w * (ca[k] * v[k - 1] + cb[k] * v[k] + cc[k] * v[k + 1]);
            }
            t_cur = (step + 1 == n_steps) ? t_lo : (t_cur - h);
            double b_lo = 0.0, b_hi = 0.0;
            boundary_values(p, american, dyn, grid.smax, t_cur, active, next_evt, b_lo, b_hi);
            v[0] = b_lo;
            v[static_cast<std::size_t>(J)] = b_hi;

            if (lcp == Lcp::Psor) {
                double* const vp = v.data();
                const double* const gp = g.data();
                double* const rhp = rhs.data();
                const double c_coef = 1.0 - omega;
                for (int j = 1; j < J; ++j) {
                    if (vp[j] < gp[j]) vp[j] = gp[j];
                    rhp[j] *= w_inv[static_cast<std::size_t>(j)];
                }
                bool done = false;
                int sweeps = 0;
                double prev_diff = 0.0;
                double prev_rho = 0.999999;
                int last_bind = 0;
                while (sweeps < qtlab::fdref::kPsorMaxSweeps) {
                    ++sweeps;
                    double eff_maxdiff = 0.0;
                    double prev_v = vp[0];
                    last_bind = 0;
                    bool nonfinite = false;
                    for (int j = 1; j < J; ++j) {
                        const double old_v = vp[j];
                        const double raw = (rhp[j] + c_coef * old_v - b_c[static_cast<std::size_t>(j)] * vp[j + 1]) -
                                           a_c[static_cast<std::size_t>(j)] * prev_v;
                        double nv = raw;
                        if (nv < gp[j]) {
                            if (j <= interior_hi && (gp[j] - raw) > eps_bind) ++last_bind;
                            nv = gp[j];
                        }
                        if (!std::isfinite(nv)) {
                            nonfinite = true;
                            break;
                        }
                        const double d = std::fabs(nv - old_v);
                        const double node_floor = 16.0 * eps * std::max(std::fabs(nv), p.strike);
                        if (d > node_floor && d > eff_maxdiff) eff_maxdiff = d;
                        vp[j] = nv;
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
                out.non_jump_interior_binding += last_bind;
                if (!out.m_matrix_ok) break;
                continue;
            }

            // Direct tridiagonal solve (Brennan-Schwartz for American, Thomas for European).
            const bool put_bs = (lcp == Lcp::BrennanSchwartz && p.type == Type::Put);
            if (put_bs) {
                rhs[static_cast<std::size_t>(J - 1)] -= up[static_cast<std::size_t>(J - 1)] * v[static_cast<std::size_t>(J)];
                dp[static_cast<std::size_t>(J - 1)] = di[static_cast<std::size_t>(J - 1)];
                rp[static_cast<std::size_t>(J - 1)] = rhs[static_cast<std::size_t>(J - 1)];
                for (int j = J - 2; j >= 1; --j) {
                    const std::size_t k = static_cast<std::size_t>(j);
                    const double m = up[k] / dp[k + 1];
                    dp[k] = di[k] - m * lo[k + 1];
                    rp[k] = rhs[k] - m * rp[k + 1];
                }
                for (int j = 1; j < J; ++j) {
                    const std::size_t k = static_cast<std::size_t>(j);
                    const double val = (rp[k] - lo[k] * v[k - 1]) / dp[k];
                    v[k] = std::max(val, g[k]);
                }
            } else {
                rhs[1] -= lo[1] * v[0];
                dp[1] = di[1];
                rp[1] = rhs[1];
                for (int j = 2; j < J; ++j) {
                    const std::size_t k = static_cast<std::size_t>(j);
                    const double m = lo[k] / dp[k - 1];
                    dp[k] = di[k] - m * up[k - 1];
                    rp[k] = rhs[k] - m * rp[k - 1];
                }
                const bool project = (lcp == Lcp::BrennanSchwartz);
                for (int j = J - 1; j >= 1; --j) {
                    const std::size_t k = static_cast<std::size_t>(j);
                    const double val = (rp[k] - up[k] * v[k + 1]) / dp[k];
                    v[k] = project ? std::max(val, g[k]) : val;
                }
            }
        }

        if (!out.m_matrix_ok) break;

        // Apply dividend jump at t_lo = t_{seg} (converting t_k^+ to t_k^-) if seg > 0.
        if (seg > 0) {
            const DividendEvent& ev = active[static_cast<std::size_t>(seg - 1)];
            for (int j = 0; j < n; ++j) {
                const double sj = static_cast<double>(j) * grid.ds;
                const double sq = (dyn == Dynamics::CashJump) ? std::max(sj - ev.amount, 0.0)
                                                              : (1.0 - ev.amount) * sj;
                double val = interp_uniform(v, sq / grid.ds);
                if (american && val < g[static_cast<std::size_t>(j)]) {
                    if (g[static_cast<std::size_t>(j)] - val > eps_bind) ++out.jump_binding;
                    val = g[static_cast<std::size_t>(j)];
                }
                v_tmp[static_cast<std::size_t>(j)] = val;
            }
            v.swap(v_tmp);
        }
    }
    out.v = std::move(v);
    return out;
}

// ---- Exact Golub-Welsch Gauss-Hermite nodes & weights for E[f(Z)], Z ~ N(0, 1) (R5, R6) ----
// Symmetric tridiagonal Jacobi matrix: diagonal d_i = 0, off-diagonal e_i = sqrt(i / 2) for i = 1..n-1.
// Implicit-shift QL diagonalization tracking only the first row q0[i] of the eigenvector matrix gives
// nodes z_i = sqrt(2) * lambda_i and exact probability weights w_i / sqrt(pi) = q0[i]^2 (sum = 1).
std::vector<std::pair<double, double>> gauss_hermite_standard_normal(int n) {
    std::vector<double> d(static_cast<std::size_t>(n), 0.0);
    std::vector<double> e(static_cast<std::size_t>(n), 0.0);
    std::vector<double> q0(static_cast<std::size_t>(n), 0.0);
    q0[0] = 1.0;
    for (int i = 1; i < n; ++i) e[static_cast<std::size_t>(i - 1)] = std::sqrt(0.5 * static_cast<double>(i));

    auto pythag = [](double a, double b) {
        const double aa = std::fabs(a), bb = std::fabs(b);
        if (aa > bb) {
            const double r = bb / aa;
            return aa * std::sqrt(1.0 + r * r);
        }
        if (bb == 0.0) return 0.0;
        const double r = aa / bb;
        return bb * std::sqrt(1.0 + r * r);
    };

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        for (;;) {
            int m = l;
            for (; m < n - 1; ++m) {
                const double dd = std::fabs(d[static_cast<std::size_t>(m)]) + std::fabs(d[static_cast<std::size_t>(m + 1)]);
                if (std::fabs(e[static_cast<std::size_t>(m)]) + dd == dd) break;
            }
            if (m == l) break;
            if (++iter > 100) throw std::runtime_error("Golub-Welsch QL did not converge");
            double g = (d[static_cast<std::size_t>(l + 1)] - d[static_cast<std::size_t>(l)]) /
                       (2.0 * e[static_cast<std::size_t>(l)]);
            double r = pythag(g, 1.0);
            g = d[static_cast<std::size_t>(m)] - d[static_cast<std::size_t>(l)] +
                e[static_cast<std::size_t>(l)] / (g + std::copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            int i = m - 1;
            for (; i >= l; --i) {
                const std::size_t ui = static_cast<std::size_t>(i);
                double f = s * e[ui];
                const double b = c * e[ui];
                r = pythag(f, g);
                e[ui + 1] = r;
                if (r == 0.0) {
                    d[ui + 1] -= p;
                    e[static_cast<std::size_t>(m)] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[ui + 1] - p;
                r = (d[ui] - g) * s + 2.0 * c * b;
                p = s * r;
                d[ui + 1] = g + p;
                g = c * r - b;
                const double t0 = q0[ui + 1];
                q0[ui + 1] = s * q0[ui] + c * t0;
                q0[ui] = c * q0[ui] - s * t0;
            }
            if (r == 0.0 && i >= l) continue;
            d[static_cast<std::size_t>(l)] -= p;
            e[static_cast<std::size_t>(l)] = g;
            e[static_cast<std::size_t>(m)] = 0.0;
        }
    }

    const double sqrt2 = std::sqrt(2.0);
    std::vector<std::pair<double, double>> out;
    out.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        out.emplace_back(sqrt2 * d[ui], q0[ui] * q0[ui]);
    }
    return out;
}

double bsm_or_zero_spot(Type t, double s, double k, double tau, double r, double sigma) {
    if (s <= 0.0) return (t == Type::Put) ? k * std::exp(-r * tau) : 0.0;
    Params p;
    p.type = t;
    p.spot = s;
    p.strike = k;
    p.expiry = tau;
    p.sigma = sigma;
    p.rate = r;
    p.dividend = 0.0;
    return qtlab::fdref::bsm_price(p);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// Schedule normalization & HHL quadrature
// ---------------------------------------------------------------------------------------------------
NormalizedSchedule normalize_schedule(const std::vector<DividendEvent>& raw, double expiry, Dynamics dyn) {
    if (!std::isfinite(expiry) || expiry < 0.0) {
        throw std::invalid_argument("INVALID_SCHEDULE: expiry must be finite and >= 0");
    }
    NormalizedSchedule out;
    std::map<double, double> merged;
    for (const auto& ev : raw) {
        if (!std::isfinite(ev.time) || !std::isfinite(ev.amount)) {
            throw std::invalid_argument("INVALID_SCHEDULE: dividend time and amount must be finite");
        }
        if (ev.amount < 0.0) {
            throw std::invalid_argument("INVALID_SCHEDULE: dividend amount must be >= 0");
        }
        if (dyn == Dynamics::Proportional && ev.amount >= 1.0) {
            throw std::invalid_argument("INVALID_SCHEDULE: proportional dividend yield must be < 1");
        }
        if (ev.time <= 0.0) {
            out.excluded.push_back({ev.time, ev.amount, "dividend_before_valuation"});
            continue;
        }
        if (ev.time >= expiry) {
            out.excluded.push_back({ev.time, ev.amount, "dividend_at_or_after_expiry"});
            continue;
        }
        if (ev.amount == 0.0) {
            out.excluded.push_back({ev.time, ev.amount, "zero_amount"});
            continue;
        }
        if (dyn == Dynamics::Proportional) {
            // Multiple proportional jumps on same date combine multiplicatively: 1 - (1-d1)(1-d2).
            auto it = merged.find(ev.time);
            if (it == merged.end()) merged[ev.time] = ev.amount;
            else it->second = 1.0 - (1.0 - it->second) * (1.0 - ev.amount);
        } else {
            merged[ev.time] += ev.amount;
        }
    }
    for (const auto& kv : merged) out.active.push_back({kv.first, kv.second});
    return out;
}

double hhl_european_1div(Type type, double spot, double strike, double expiry, double rate, double sigma,
                         double t1, double d1, int n_nodes) {
    if (!(t1 > 0.0 && t1 < expiry)) throw std::invalid_argument("hhl_european_1div requires 0 < t1 < T");
    const auto quad = gauss_hermite_standard_normal(n_nodes);
    const double drift = (rate - 0.5 * sigma * sigma) * t1;
    const double vol_sq = sigma * std::sqrt(t1);
    const double rem = expiry - t1;
    double acc = 0.0;
    for (const auto& zw : quad) {
        const double s1 = spot * std::exp(drift + vol_sq * zw.first);
        const double s_post = std::max(s1 - d1, 0.0);
        acc += zw.second * bsm_or_zero_spot(type, s_post, strike, rem, rate, sigma);
    }
    return std::exp(-rate * t1) * acc;
}

double hhl_european_2div(Type type, double spot, double strike, double expiry, double rate, double sigma,
                         double t1, double d1, double t2, double d2, int n_nodes) {
    if (!(t1 > 0.0 && t1 < t2 && t2 < expiry)) {
        throw std::invalid_argument("hhl_european_2div requires 0 < t1 < t2 < T");
    }
    const auto quad = gauss_hermite_standard_normal(n_nodes);
    const double drift1 = (rate - 0.5 * sigma * sigma) * t1;
    const double vol1 = sigma * std::sqrt(t1);
    const double dt12 = t2 - t1;
    const double drift2 = (rate - 0.5 * sigma * sigma) * dt12;
    const double vol2 = sigma * std::sqrt(dt12);
    const double rem = expiry - t2;
    const double zero_val = bsm_or_zero_spot(type, 0.0, strike, rem, rate, sigma);

    double acc = 0.0;
    for (const auto& z1 : quad) {
        const double s1_post = std::max(spot * std::exp(drift1 + vol1 * z1.first) - d1, 0.0);
        if (s1_post <= 0.0) {
            acc += z1.second * zero_val;
            continue;
        }
        double inner = 0.0;
        for (const auto& z2 : quad) {
            const double s2_post = std::max(s1_post * std::exp(drift2 + vol2 * z2.first) - d2, 0.0);
            inner += z2.second * bsm_or_zero_spot(type, s2_post, strike, rem, rate, sigma);
        }
        acc += z1.second * inner;
    }
    return std::exp(-rate * t2) * acc;
}

double continuous_equivalent_yield(double spot, double expiry, double rate,
                                   const std::vector<DividendEvent>& active) {
    if (!(spot > 0.0 && expiry > 0.0)) return 0.0;
    double pv = 0.0;
    for (const auto& ev : active) pv += ev.amount * std::exp(-rate * ev.time);
    if (pv <= 0.0) return 0.0;
    if (pv >= spot) throw std::invalid_argument("PV of dividends >= spot; no finite continuous equivalent yield");
    return -std::log(1.0 - pv / spot) / expiry;
}

// ---------------------------------------------------------------------------------------------------
// Main 3-level pricer
// ---------------------------------------------------------------------------------------------------
double solve_level_price(const Params& p, const std::vector<DividendEvent>& active, bool american, int J, int M,
                         Dynamics dyn) {
    validate_params(p, false);
    if (J < 4 || M < 4) {
        throw std::invalid_argument("INVALID_ARGUMENT: solve_level_price requires J >= 4 and M >= 4");
    }
    if (p.dividend != 0.0 && !active.empty()) {
        throw std::invalid_argument("INVALID_ARGUMENT: nonzero continuous yield q forbidden with active discrete dividends");
    }
    const UniformGrid grid = make_grid(p, J);
    const Lcp lcp = american ? Lcp::Psor : Lcp::Linear;
    const StepResult r = solve_uniform_s(p, active, american, lcp, grid, M, dyn);
    return r.v[static_cast<std::size_t>(grid.j0)];
}

DiscreteDivResult price_discrete_div(const Params& p, const std::vector<DividendEvent>& raw_schedule,
                                     bool with_vega, Dynamics dyn,
                                     const std::vector<double>& force_zero_jump_times) {
    // Validate domain and finiteness BEFORE any schedule normalization or boundary branch (OE-50-CORR-R1).
    validate_params(p, true);
    DiscreteDivResult res;
    res.params = p;
    res.dynamics = dyn;
    res.intrinsic = qtlab::fdref::intrinsic(p);
    res.schedule = normalize_schedule(raw_schedule, p.expiry, dyn);

    if (p.dividend != 0.0 && (!res.schedule.active.empty() || !force_zero_jump_times.empty())) {
        throw std::invalid_argument(
            "INVALID_ARGUMENT: nonzero continuous dividend yield q is forbidden when a discrete dividend schedule is active");
    }

    // Escrowed-dividend contrast model (Black 1975): no-jump PDE on S* = S - PV(D), q = 0.
    if (dyn == Dynamics::Escrowed) {
        double pv = 0.0;
        for (const auto& ev : res.schedule.active) pv += ev.amount * std::exp(-p.rate * ev.time);
        Params esc = p;
        esc.spot = std::max(1e-12, p.spot - pv);
        esc.dividend = 0.0;
        const Reference r = qtlab::fdref::reference(esc, with_vega);
        res.price = r.price;
        res.delta = r.delta;
        res.gamma = r.gamma;
        res.vega = r.vega;
        res.euro = r.euro;
        res.psor_converged = r.psor_converged;
        res.lcp_ok = r.lcp_ok;
        res.m_matrix_ok = r.m_matrix_ok;
        res.lcp_max_diff = r.lcp_max_diff;
        res.max_sweeps = r.max_sweeps;
        res.status = r.status;
        return res;
    }

    // R1 / R2: Empty or all-dropped schedule delegates directly to OE-20 reference (bitwise identical).
    if (res.schedule.active.empty() && force_zero_jump_times.empty()) {
        const Reference r = qtlab::fdref::reference(p, with_vega);
        res.delegated_to_oe20 = true;
        res.price = r.price;
        res.delta = r.delta;
        res.gamma = r.gamma;
        res.vega = r.vega;
        res.euro = r.euro;
        res.psor_converged = r.psor_converged;
        res.lcp_ok = r.lcp_ok;
        res.m_matrix_ok = r.m_matrix_ok;
        res.lcp_max_diff = r.lcp_max_diff;
        res.max_sweeps = r.max_sweeps;
        res.lb_min_vs_intrinsic = r.lb_min_vs_intrinsic;
        res.lb_min_vs_european = r.lb_min_vs_european;
        res.status = r.status;
        return res;
    }

    // Build effective active event list (including R3 forced zero-jump times if provided).
    std::vector<DividendEvent> eff = res.schedule.active;
    if (!force_zero_jump_times.empty()) {
        for (double t : force_zero_jump_times) {
            if (!(t > 0.0 && t < p.expiry)) {
                throw std::invalid_argument("INVALID_SCHEDULE: forced zero-jump time must satisfy 0 < t < T");
            }
            eff.push_back({t, 0.0});
        }
        std::sort(eff.begin(), eff.end(), [](const DividendEvent& a, const DividendEvent& b) { return a.time < b.time; });
    }

    if (p.expiry == 0.0 || p.sigma == 0.0) {
        double euro_val = res.intrinsic;
        double amer_val = res.intrinsic;
        if (p.expiry > 0.0) {
            // Exact deterministic zero-vol trajectory (q = 0 between events):
            //   S(t_k^-) = S(t_{k-1}^+) * exp(r * (t_k - t_{k-1}))
            //   S(t_k^+) = max(S(t_k^-) - D_k, 0)  [CashJump] or (1 - D_k) * S(t_k^-) [Proportional]
            // On each dividend-free segment, exp(-r*u) * payoff(S(u)) is monotone in u, so the
            // exact American value is the max over {0, t_1^-, t_1^+, ..., t_m^-, t_m^+, T}.
            double s_cur = p.spot;
            double t_prev = 0.0;
            amer_val = payoff(p.type, s_cur, p.strike);
            for (const auto& ev : eff) {
                const double s_pre = s_cur * std::exp(p.rate * (ev.time - t_prev));
                const double disc = std::exp(-p.rate * ev.time);
                amer_val = std::max(amer_val, disc * payoff(p.type, s_pre, p.strike));
                const double s_post =
                    (dyn == Dynamics::CashJump) ? std::max(s_pre - ev.amount, 0.0) : (1.0 - ev.amount) * s_pre;
                amer_val = std::max(amer_val, disc * payoff(p.type, s_post, p.strike));
                s_cur = s_post;
                t_prev = ev.time;
            }
            const double s_T = s_cur * std::exp(p.rate * (p.expiry - t_prev));
            euro_val = std::exp(-p.rate * p.expiry) * payoff(p.type, s_T, p.strike);
            amer_val = std::max(amer_val, euro_val);
        }
        res.status = "exact_boundary";
        for (double& x : res.price.v) x = amer_val;
        res.price.v_r = amer_val;
        res.price.e_ref = 0.0;
        res.price.stable = true;
        for (double& x : res.euro.v) x = euro_val;
        res.euro.v_r = euro_val;
        res.euro.e_ref = 0.0;
        res.euro.stable = true;
        for (Quantity* q : {&res.delta, &res.gamma, &res.vega}) {
            for (double& x : q->v) x = kNaN;
            q->v_r = kNaN;
            q->stable = false;
            q->why = "undefined_at_boundary";
        }
        res.lb_min_vs_intrinsic = amer_val - res.intrinsic;
        res.lb_min_vs_european = amer_val - euro_val;
        return res;
    }

    const double base_smax = std::max(p.spot, p.strike) * std::max(4.0, std::exp(6.0 * p.sigma * std::sqrt(p.expiry)));
    const UniformGrid grid_l1 = make_grid(p, kLevelJ[0], base_smax);
    const double hv = std::min(0.01, 0.5 * p.sigma);
    const double scale = std::max(p.spot, p.strike);

    double price[kLevels], delta[kLevels], gamma[kLevels], vega[kLevels], euro[kLevels];
    res.lb_min_vs_intrinsic = std::numeric_limits<double>::infinity();
    res.lb_min_vs_european = std::numeric_limits<double>::infinity();

    for (int lev = 0; lev < kLevels; ++lev) {
        const int J = kLevelJ[lev], M = kLevelM[lev];
        const int mult = J / kLevelJ[0];  // 1, 2, 4 -> nested grids (ds and dt halve identically)
        const UniformGrid grid = make_grid(p, J, base_smax, grid_l1.j0 * mult);
        const StepResult ps = solve_uniform_s(p, eff, true, Lcp::Psor, grid, M, dyn, mult);
        const StepResult bs = solve_uniform_s(p, eff, true, Lcp::BrennanSchwartz, grid, M, dyn, mult);
        const StepResult eu = solve_uniform_s(p, eff, false, Lcp::Linear, grid, M, dyn, mult);

        if (!ps.converged) res.psor_converged = false;
        if (!ps.m_matrix_ok || !bs.m_matrix_ok || !eu.m_matrix_ok) res.m_matrix_ok = false;
        res.max_sweeps = std::max(res.max_sweeps, ps.max_sweeps);
        if (lev == kLevels - 1) {
            res.non_jump_interior_binding_nodes = ps.non_jump_interior_binding;
            res.jump_binding_nodes = ps.jump_binding;
        }

        double diff = 0.0;
        double lb_i = std::numeric_limits<double>::infinity();
        double lb_e = std::numeric_limits<double>::infinity();
        for (int j = 0; j <= J; ++j) {
            const std::size_t k = static_cast<std::size_t>(j);
            diff = std::max(diff, std::fabs(ps.v[k] - bs.v[k]));
            const double sj = (j == grid.j0) ? p.spot : static_cast<double>(j) * grid.ds;
            lb_i = std::min(lb_i, ps.v[k] - payoff(p.type, sj, p.strike));
            lb_e = std::min(lb_e, ps.v[k] - eu.v[k]);
        }
        res.lcp_max_diff = std::max(res.lcp_max_diff, diff);
        if (diff > qtlab::fdref::kLcpAgreementRel * scale) res.lcp_ok = false;
        res.lb_min_vs_intrinsic = std::min(res.lb_min_vs_intrinsic, lb_i);
        res.lb_min_vs_european = std::min(res.lb_min_vs_european, lb_e);

        const std::size_t j0 = static_cast<std::size_t>(grid.j0);
        price[lev] = ps.v[j0];
        euro[lev] = eu.v[j0];
        delta[lev] = (ps.v[j0 + 1] - ps.v[j0 - 1]) / (2.0 * grid.ds);
        gamma[lev] = (ps.v[j0 + 1] - 2.0 * ps.v[j0] + ps.v[j0 - 1]) / (grid.ds * grid.ds);
        vega[lev] = kNaN;
        if (with_vega) {
            Params up = p, dn = p;
            up.sigma = p.sigma + hv;
            dn.sigma = p.sigma - hv;
            // Frozen grid (same grid, same M) per spec section 3.
            const StepResult su = solve_uniform_s(up, eff, true, Lcp::Psor, grid, M, dyn, mult);
            const StepResult sd = solve_uniform_s(dn, eff, true, Lcp::Psor, grid, M, dyn, mult);
            if (!su.converged || !sd.converged) res.psor_converged = false;
            res.max_sweeps = std::max(res.max_sweeps, std::max(su.max_sweeps, sd.max_sweeps));
            vega[lev] = (su.v[j0] - sd.v[j0]) / (2.0 * hv) * 0.01;
        }
    }

    res.price = qtlab::fdref::richardson(price, p.spot);
    res.euro = qtlab::fdref::richardson(euro, p.spot);
    res.delta = qtlab::fdref::richardson(delta, 1.0);
    res.gamma = qtlab::fdref::richardson(gamma, 1.0 / p.spot);
    if (with_vega) res.vega = qtlab::fdref::richardson(vega, p.spot);
    else res.vega.why = "not_computed";

    std::string reasons;
    auto add = [&](const std::string& r) { reasons += (reasons.empty() ? "" : ",") + r; };
    if (!res.psor_converged) add("unstable_psor");
    if (!res.lcp_ok) add("unstable_lcp");
    if (!res.m_matrix_ok) add("unstable_m_matrix");
    if (!res.price.stable) add("unstable_price:" + res.price.why);
    if (res.price.e_ref > 0.25 * 2e-5 * p.spot) add("e_ref_exceeds_quarter_budget");
    res.status = reasons.empty() ? "stable" : "reference_unstable:" + reasons;
    return res;
}

}  // namespace discdiv
}  // namespace qtlab
