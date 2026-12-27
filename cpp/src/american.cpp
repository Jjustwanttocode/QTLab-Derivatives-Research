#include "qtlab/american.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace qtlab {

namespace {

constexpr double kKinkRelTol = 1e-14;

double quiet_nan() { return std::numeric_limits<double>::quiet_NaN(); }

void require_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be a finite number");
    }
}

void validate_inputs(double spot, double strike, double expiry, double rate, double dividend,
                     double sigma, int steps) {
    require_finite(spot, "spot");
    require_finite(strike, "strike");
    require_finite(expiry, "expiry");
    require_finite(rate, "rate");
    require_finite(dividend, "dividend");
    require_finite(sigma, "vol");
    if (spot <= 0.0) throw std::invalid_argument("spot must be > 0");
    if (strike <= 0.0) throw std::invalid_argument("strike must be > 0");
    if (expiry < 0.0) throw std::invalid_argument("expiry must be >= 0");
    if (sigma < 0.0) throw std::invalid_argument("vol must be >= 0");
    if (steps < kMinSteps || steps > kMaxSteps) {
        throw std::invalid_argument("steps must be between " + std::to_string(kMinSteps) +
                                    " and " + std::to_string(kMaxSteps));
    }
}

inline double payoff(bool is_call, double s, double strike) {
    return is_call ? std::max(s - strike, 0.0) : std::max(strike - s, 0.0);
}

// Root values and level-1/2 Greeks of one raw CRR lattice (American and European together).
struct RawLattice {
    double A = 0.0, E = 0.0;
    double delta_a = 0.0, gamma_a = 0.0;
    double delta_e = 0.0, gamma_e = 0.0;
};

RawLattice crr_lattice(bool is_call, double spot, double strike, double expiry, double rate,
                       double dividend, double sigma, int n, bool want_greeks) {
    const double dt = expiry / n;
    const double a = sigma * std::sqrt(dt);
    const double u = std::exp(a);
    const double d = std::exp(-a);
    const double g = std::exp((rate - dividend) * dt);
    const double p = (g - d) / (u - d);
    const double pd = 1.0 - p;
    const double disc = std::exp(-rate * dt);
    if (!(std::isfinite(p) && p > 0.0 && p < 1.0) || !std::isfinite(pd) || !std::isfinite(disc)) {
        throw NumericalFailure("lattice unstable: risk-neutral probability p is outside (0, 1) for n = " +
                               std::to_string(n));
    }

    // pw[k + n + 1] = S * exp(k * a), k = -(n+1) .. (n+1); one exp per distinct k.
    const int offset = n + 1;
    std::vector<double> pw(static_cast<std::size_t>(2 * n + 3));
    for (int k = -(n + 1); k <= n + 1; ++k) {
        const double v = spot * std::exp(static_cast<double>(k) * a);
        if (!std::isfinite(v)) throw NumericalFailure("lattice overflow");
        pw[static_cast<std::size_t>(k + offset)] = v;
    }

    std::vector<double> va(static_cast<std::size_t>(n + 1)), ve(static_cast<std::size_t>(n + 1));
    for (int j = 0; j <= n; ++j) {
        const double v = payoff(is_call, pw[static_cast<std::size_t>(2 * j - n + offset)], strike);
        va[static_cast<std::size_t>(j)] = v;
        ve[static_cast<std::size_t>(j)] = v;
    }

    double a1[2] = {0.0, 0.0}, e1[2] = {0.0, 0.0};
    double a2[3] = {0.0, 0.0, 0.0}, e2[3] = {0.0, 0.0, 0.0};
    auto save_levels = [&](int level) {
        if (level == 2) {
            for (int j = 0; j <= 2; ++j) {
                a2[j] = va[static_cast<std::size_t>(j)];
                e2[j] = ve[static_cast<std::size_t>(j)];
            }
        } else if (level == 1) {
            for (int j = 0; j <= 1; ++j) {
                a1[j] = va[static_cast<std::size_t>(j)];
                e1[j] = ve[static_cast<std::size_t>(j)];
            }
        }
    };
    if (n == 2) save_levels(2);

    for (int i = n - 1; i >= 0; --i) {
        for (int j = 0; j <= i; ++j) {
            const std::size_t uj = static_cast<std::size_t>(j);
            const double cE = disc * (p * ve[uj + 1] + pd * ve[uj]);
            ve[uj] = cE;
            const double cA = disc * (p * va[uj + 1] + pd * va[uj]);
            va[uj] = std::max(cA, payoff(is_call, pw[static_cast<std::size_t>(2 * j - i + offset)], strike));
        }
        if (i == 2 || i == 1) save_levels(i);
    }

    RawLattice out;
    out.A = va[0];
    out.E = ve[0];
    if (!std::isfinite(out.A) || !std::isfinite(out.E)) throw NumericalFailure("lattice overflow");

    if (want_greeks) {
        const double su = spot * u;
        const double sd = spot * d;
        const double su2 = spot * std::exp(2 * a);
        const double sd2 = spot * std::exp(-2 * a);
        auto delta_of = [&](const double* l1) { return (l1[1] - l1[0]) / (su - sd); };
        auto gamma_of = [&](const double* l2) {
            return ((l2[2] - l2[1]) / (su2 - spot) - (l2[1] - l2[0]) / (spot - sd2)) /
                   (0.5 * (su2 - sd2));
        };
        out.delta_a = delta_of(a1);
        out.delta_e = delta_of(e1);
        out.gamma_a = gamma_of(a2);
        out.gamma_e = gamma_of(e2);
        if (!std::isfinite(out.delta_a) || !std::isfinite(out.delta_e) ||
            !std::isfinite(out.gamma_a) || !std::isfinite(out.gamma_e)) {
            throw NumericalFailure("lattice overflow");
        }
    }
    return out;
}

struct Estimate {
    double price = 0.0;
    double delta = 0.0;
    double gamma = 0.0;
    int steps_effective = 0;
    double crr_a = 0.0, crr_e = 0.0;
    double bsm_price = 0.0;
    double intrinsic = 0.0;
    bool floor_applied = false;
    std::vector<std::string> warnings;
};

// Interior domain (T > 0, sigma > 0): stability rule, smoothed lattices, control variate.
Estimate estimate_interior(bool is_call, double spot, double strike, double expiry, double rate,
                           double dividend, double sigma, int steps_req, bool want_greeks) {
    // Margin-2 stability rule: N_stab = ceil(4 ((r-q)/sigma)^2 T).
    // Computing (r-q)/sigma before squaring avoids intermediate underflow/overflow and preserves
    // exact integer ratios such as (0.05 / 0.001) == 50.0 => N_stab == 10000.
    int n_eff = steps_req;
    if (rate != dividend) {
        const double ratio = (rate - dividend) / sigma;
        const double n_stab = std::ceil(4.0 * ratio * ratio * expiry);
        if (!std::isfinite(n_stab) || n_stab > static_cast<double>(kMaxSteps)) {
            throw NumericalFailure(
                "lattice unstable: |r-q|*sqrt(dt) <= sigma/2 would require more than " +
                std::to_string(kMaxSteps) + " steps");
        }
        if (n_stab > static_cast<double>(n_eff)) n_eff = static_cast<int>(n_stab);
    }
    if (n_eff > kMaxSteps) {
        throw NumericalFailure("lattice unstable: effective steps exceed " + std::to_string(kMaxSteps));
    }

    const OptionType type = is_call ? OptionType::Call : OptionType::Put;
    const BsmResult bsm = bsm_evaluate(type, spot, strike, expiry, rate, dividend, sigma);

    const RawLattice l0 = crr_lattice(is_call, spot, strike, expiry, rate, dividend, sigma, n_eff, want_greeks);
    const RawLattice l1 = crr_lattice(is_call, spot, strike, expiry, rate, dividend, sigma, n_eff + 1, want_greeks);

    Estimate out;
    out.steps_effective = n_eff;
    out.crr_a = 0.5 * (l0.A + l1.A);
    out.crr_e = 0.5 * (l0.E + l1.E);
    out.bsm_price = bsm.price;
    out.intrinsic = payoff(is_call, spot, strike);
    const double eep_lat = 0.5 * ((l0.A - l0.E) + (l1.A - l1.E));
    const double cv = bsm.price + eep_lat;
    out.floor_applied = cv < out.intrinsic;
    out.price = std::max(cv, out.intrinsic);
    if (!std::isfinite(out.price)) throw NumericalFailure("lattice overflow");

    if (n_eff > steps_req) {
        out.warnings.push_back("steps raised from " + std::to_string(steps_req) + " to " +
                               std::to_string(n_eff) +
                               " for lattice stability (|r-q|*sqrt(dt) <= sigma/2)");
    }

    if (want_greeks) {
        if (out.floor_applied) {
            out.delta = is_call ? 1.0 : -1.0;
            out.gamma = 0.0;
        } else {
            const double da = 0.5 * (l0.delta_a + l1.delta_a);
            const double de = 0.5 * (l0.delta_e + l1.delta_e);
            const double ga = 0.5 * (l0.gamma_a + l1.gamma_a);
            const double ge = 0.5 * (l0.gamma_e + l1.gamma_e);
            out.delta = da - de + bsm.delta;
            out.gamma = ga - ge + bsm.gamma;
        }
        if (!std::isfinite(out.delta) || !std::isfinite(out.gamma)) {
            throw NumericalFailure("lattice overflow");
        }
    }
    return out;
}

AmericanResult boundary_case_a(OptionType type, double spot, double strike, double expiry,
                               double rate, double dividend, double sigma) {
    const BsmResult bsm = bsm_evaluate(type, spot, strike, expiry, rate, dividend, sigma);
    const bool is_call = (type == OptionType::Call);
    AmericanResult out;
    out.exact_boundary = true;
    out.price = bsm.price;
    out.delta = bsm.delta;
    out.gamma = bsm.gamma;
    out.vega = bsm.vega;  // 0.0
    out.steps_effective = 0;
    out.crr_american_price = quiet_nan();
    out.crr_european_price = quiet_nan();
    out.bsm_european_price = bsm.price;
    out.intrinsic = payoff(is_call, spot, strike);
    out.early_exercise_premium = out.price - out.bsm_european_price;
    out.intrinsic_floor_applied = false;
    out.exercise_time = out.intrinsic > 0.0 ? 0.0 : quiet_nan();
    out.warnings = bsm.warnings;
    return out;
}

AmericanResult boundary_case_b(OptionType type, double spot, double strike, double expiry,
                               double rate, double dividend, double sigma) {
    const BsmResult bsm = bsm_evaluate(type, spot, strike, expiry, rate, dividend, sigma);
    const bool is_call = (type == OptionType::Call);
    const double sign = is_call ? 1.0 : -1.0;
    auto f = [&](double tau) {
        const double fc = spot * std::exp(-dividend * tau) - strike * std::exp(-rate * tau);
        return sign * fc;
    };

    // Candidate set {0, T} U {tau*}.
    std::vector<double> cand = {0.0, expiry};
    bool tau_star_in = false;
    double tau_star = quiet_nan();
    if (rate * dividend > 0.0 && rate != dividend) {
        const double t = std::log(rate * strike / (dividend * spot)) / (rate - dividend);
        if (std::isfinite(t) && t > 0.0 && t < expiry) {
            tau_star = t;
            tau_star_in = true;
            cand.push_back(t);
        }
    }
    std::vector<double> fv;
    double fmax = -std::numeric_limits<double>::infinity();
    for (double c : cand) {
        fv.push_back(f(c));
        fmax = std::max(fmax, fv.back());
    }
    const double tol_k = kKinkRelTol * std::max(spot, strike);

    AmericanResult out;
    out.exact_boundary = true;
    out.steps_effective = 0;
    out.crr_american_price = quiet_nan();
    out.crr_european_price = quiet_nan();
    out.bsm_european_price = bsm.price;
    out.price = std::max(0.0, fmax);
    out.early_exercise_premium = out.price - out.bsm_european_price;
    out.intrinsic = payoff(is_call, spot, strike);
    out.intrinsic_floor_applied = false;
    out.exercise_time = quiet_nan();
    out.vega = quiet_nan();
    if (!std::isfinite(out.price)) {
        throw std::invalid_argument("inputs produce a non-finite price (numerical overflow)");
    }

    if (std::fabs(fmax) <= tol_k) {
        out.delta = quiet_nan();
        out.gamma = quiet_nan();
        out.warnings.push_back(
            "delta and gamma are undefined at the sigma == 0, T > 0 zero-payoff kink "
            "(maximum discounted exercise value is 0); returned as null");
    } else if (fmax < -tol_k) {
        out.delta = 0.0;
        out.gamma = 0.0;
    } else {
        double t_star = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < cand.size(); ++i) {
            if (fv[i] >= fmax - tol_k) t_star = std::min(t_star, cand[i]);
        }
        bool different_sens = false;
        const double ref = std::exp(-dividend * t_star);
        for (std::size_t i = 0; i < cand.size(); ++i) {
            if (fv[i] >= fmax - tol_k && std::exp(-dividend * cand[i]) != ref) different_sens = true;
        }
        out.exercise_time = t_star;
        if (different_sens) {
            out.delta = quiet_nan();
            out.gamma = quiet_nan();
            out.warnings.push_back(
                "delta and gamma are undefined: the optimal exercise time is not unique and the "
                "tied candidates have different spot sensitivities; returned as null");
        } else {
            const double dq = std::exp(-dividend * t_star);
            out.delta = sign * dq;
            if (tau_star_in && t_star == tau_star) {
                out.gamma = std::fabs(dividend) * dq / (spot * std::fabs(rate - dividend));
            } else {
                out.gamma = 0.0;
            }
        }
    }
    out.warnings.push_back(
        "American vega at sigma == 0, T > 0 is not defined as a two-sided derivative; returned as null");
    return out;
}

}  // namespace

double american_crr_price(OptionType type, double spot, double strike, double expiry, double rate,
                          double dividend, double sigma, int steps, int* steps_effective) {
    validate_inputs(spot, strike, expiry, rate, dividend, sigma, steps);
    if (expiry == 0.0 || sigma == 0.0) {
        if (steps_effective != nullptr) *steps_effective = 0;
        return american_crr_evaluate(type, spot, strike, expiry, rate, dividend, sigma, steps).price;
    }
    const Estimate e = estimate_interior(type == OptionType::Call, spot, strike, expiry, rate,
                                         dividend, sigma, steps, false);
    if (steps_effective != nullptr) *steps_effective = e.steps_effective;
    return e.price;
}

AmericanRaw american_crr_raw(OptionType type, double spot, double strike, double expiry,
                             double rate, double dividend, double sigma, int steps) {
    validate_inputs(spot, strike, expiry, rate, dividend, sigma, steps);
    if (expiry == 0.0 || sigma == 0.0) {
        throw std::invalid_argument("american_crr_raw requires expiry > 0 and vol > 0");
    }
    // Same N_eff rule as estimate_interior (duplicated on purpose so the frozen pricer path is
    // untouched; test_american checks the two agree bitwise).
    int n_eff = steps;
    if (rate != dividend) {
        const double ratio = (rate - dividend) / sigma;
        const double n_stab = std::ceil(4.0 * ratio * ratio * expiry);
        if (!std::isfinite(n_stab) || n_stab > static_cast<double>(kMaxSteps)) {
            throw NumericalFailure(
                "lattice unstable: |r-q|*sqrt(dt) <= sigma/2 would require more than " +
                std::to_string(kMaxSteps) + " steps");
        }
        if (n_stab > static_cast<double>(n_eff)) n_eff = static_cast<int>(n_stab);
    }
    if (n_eff > kMaxSteps) {
        throw NumericalFailure("lattice unstable: effective steps exceed " + std::to_string(kMaxSteps));
    }
    const bool is_call = (type == OptionType::Call);
    const RawLattice l0 = crr_lattice(is_call, spot, strike, expiry, rate, dividend, sigma, n_eff, false);
    const RawLattice l1 = crr_lattice(is_call, spot, strike, expiry, rate, dividend, sigma, n_eff + 1, false);
    AmericanRaw out;
    out.a_n = l0.A;
    out.a_n1 = l1.A;
    out.e_n = l0.E;
    out.e_n1 = l1.E;
    out.intrinsic = payoff(is_call, spot, strike);
    out.steps_effective = n_eff;
    return out;
}

AmericanResult american_crr_evaluate(OptionType type, double spot, double strike, double expiry,
                                     double rate, double dividend, double sigma, int steps) {
    validate_inputs(spot, strike, expiry, rate, dividend, sigma, steps);
    if (expiry == 0.0) return boundary_case_a(type, spot, strike, expiry, rate, dividend, sigma);
    if (sigma == 0.0) return boundary_case_b(type, spot, strike, expiry, rate, dividend, sigma);

    const bool is_call = (type == OptionType::Call);
    const Estimate e = estimate_interior(is_call, spot, strike, expiry, rate, dividend, sigma, steps, true);

    AmericanResult out;
    out.price = e.price;
    out.delta = e.delta;
    out.gamma = e.gamma;
    out.exact_boundary = false;
    out.steps_effective = e.steps_effective;
    out.crr_american_price = e.crr_a;
    out.crr_european_price = e.crr_e;
    out.bsm_european_price = e.bsm_price;
    out.early_exercise_premium = e.price - e.bsm_price;
    out.intrinsic = e.intrinsic;
    out.intrinsic_floor_applied = e.floor_applied;
    out.exercise_time = quiet_nan();
    out.warnings = e.warnings;

    // Vega: central difference of the full estimator, h = min(0.01, sigma/2).
    const double h = std::min(0.01, sigma / 2.0);
    try {
        const Estimate up = estimate_interior(is_call, spot, strike, expiry, rate, dividend, sigma + h, steps, false);
        const Estimate dn = estimate_interior(is_call, spot, strike, expiry, rate, dividend, sigma - h, steps, false);
        out.vega = 0.01 * (up.price - dn.price) / (2.0 * h);
        if (!std::isfinite(out.vega)) throw NumericalFailure("non-finite vega");
    } catch (const std::invalid_argument& ex) {
        out.vega = quiet_nan();
        out.warnings.push_back(std::string("vega finite difference failed (") + ex.what() +
                               "); returned as null");
    }
    return out;
}

}  // namespace qtlab
