// OE-51: Deterministic Monte Carlo engine (docs/oe51_spec.md).
// Explicitly NO std::normal_distribution, NO Box-Muller, NO American simulation.

#include "qtlab/mc.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>

namespace qtlab {
namespace mc {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;  // 2^-53

double ncdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

inline double draw_uniform(std::mt19937_64& rng) { return uniform01_from_u64(rng()); }

inline double draw_normal(std::mt19937_64& rng) { return as241_inv_normal(draw_uniform(rng)); }

inline double payoff_vanilla(OptionType type, double s_t, double k) {
    return type == OptionType::Call ? std::max(s_t - k, 0.0) : std::max(k - s_t, 0.0);
}

std::string json_num(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

template <class F>
void run_units(int B, int threads, F fn) {
    const int n_threads = std::max(1, std::min(threads, B));
    if (n_threads == 1) {
        for (int b = 0; b < B; ++b) fn(b);
        return;
    }
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        pool.emplace_back([&]() {
            for (;;) {
                const int b = next.fetch_add(1);
                if (b >= B) return;
                fn(b);
            }
        });
    }
    for (auto& th : pool) th.join();
}

}  // namespace

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Lead-approved Erratum OE51-E1 (2026-12-27): pre-mix master_seed with splitmix64 before
// combining with unit index / pilot mask so consecutive integer seeds never collide on XOR.
std::uint64_t unit_stream_seed(std::uint64_t master_seed, int unit_index) {
    const std::uint64_t h0 = splitmix64(master_seed);
    return splitmix64(h0 + (static_cast<std::uint64_t>(unit_index) + 1ULL) * 0x9e3779b97f4a7c15ULL);
}

std::uint64_t pilot_stream_seed(std::uint64_t master_seed) {
    const std::uint64_t h0 = splitmix64(master_seed);
    return splitmix64(h0 ^ kPilotSeedMask);
}

double uniform01_from_u64(std::uint64_t x) {
    double u = (static_cast<double>(x >> 11) + 0.5) * kInv2Pow53;
    if (u >= 1.0) u = std::nextafter(1.0, 0.0);
    return u;
}

// Wichura (1988), Algorithm AS 241: "The Percentage Points of the Normal Distribution",
// Applied Statistics 37(3):477-484, double-precision PPND16 (~1e-16 relative accuracy).
double as241_inv_normal(double p) {
    if (!(p > 0.0 && p < 1.0)) {
        throw std::invalid_argument("as241_inv_normal requires 0 < p < 1");
    }
    const double q = p - 0.5;
    if (std::fabs(q) <= 0.425) {
        const double r = 0.180625 - q * q;
        static constexpr double a0 = 3.3871328727963666080e+0;
        static constexpr double a1 = 1.3314166789178437745e+2;
        static constexpr double a2 = 1.9715909503065514427e+3;
        static constexpr double a3 = 1.3731693765509461125e+4;
        static constexpr double a4 = 4.5921953931549871457e+4;
        static constexpr double a5 = 6.7265770927008700853e+4;
        static constexpr double a6 = 3.3430575583588128105e+4;
        static constexpr double a7 = 2.5090809287301226727e+3;
        static constexpr double b1 = 4.2313330701600911252e+1;
        static constexpr double b2 = 6.8718700749205790830e+2;
        static constexpr double b3 = 5.3941960214247511077e+3;
        static constexpr double b4 = 2.1213794301586595867e+4;
        static constexpr double b5 = 3.9307895800092710610e+4;
        static constexpr double b6 = 2.8729085735721942674e+4;
        static constexpr double b7 = 5.2264952788528545610e+3;
        const double num = (((((((a7 * r + a6) * r + a5) * r + a4) * r + a3) * r + a2) * r + a1) * r + a0);
        const double den = (((((((b7 * r + b6) * r + b5) * r + b4) * r + b3) * r + b2) * r + b1) * r + 1.0);
        return q * num / den;
    }
    double r = (q < 0.0) ? p : (1.0 - p);
    r = std::sqrt(-std::log(r));
    double val = 0.0;
    if (r <= 5.0) {
        r -= 1.6;
        static constexpr double c0 = 1.42343711074968357734e+0;
        static constexpr double c1 = 4.63033784615654529590e+0;
        static constexpr double c2 = 5.76949722146069140550e+0;
        static constexpr double c3 = 3.64784832476320460504e+0;
        static constexpr double c4 = 1.27045825245236838258e+0;
        static constexpr double c5 = 2.41780725177450611770e-1;
        static constexpr double c6 = 2.27238449892691845833e-2;
        static constexpr double c7 = 7.74545014278341407640e-4;
        static constexpr double d1 = 2.05319162663775882187e+0;
        static constexpr double d2 = 1.67638483018380384940e+0;
        static constexpr double d3 = 6.89767334985100004550e-1;
        static constexpr double d4 = 1.48103976427480074590e-1;
        static constexpr double d5 = 1.51986665636164571966e-2;
        static constexpr double d6 = 5.47593808499534494600e-4;
        static constexpr double d7 = 1.05075007164441684324e-9;
        const double num = (((((((c7 * r + c6) * r + c5) * r + c4) * r + c3) * r + c2) * r + c1) * r + c0);
        const double den = (((((((d7 * r + d6) * r + d5) * r + d4) * r + d3) * r + d2) * r + d1) * r + 1.0);
        val = num / den;
    } else {
        r -= 5.0;
        static constexpr double e0 = 6.65790464350110377720e+0;
        static constexpr double e1 = 5.46378491116411436990e+0;
        static constexpr double e2 = 1.78482653991729133580e+0;
        static constexpr double e3 = 2.96560571828504891230e-1;
        static constexpr double e4 = 2.65321895265761230930e-2;
        static constexpr double e5 = 1.24266094738807843860e-3;
        static constexpr double e6 = 2.71155556874348757815e-5;
        static constexpr double e7 = 2.01033439929228813265e-7;
        static constexpr double f1 = 5.99832206555887937690e-1;
        static constexpr double f2 = 1.36929880922735805310e-1;
        static constexpr double f3 = 1.48753612908506148525e-2;
        static constexpr double f4 = 7.86869131145613259100e-4;
        static constexpr double f5 = 1.84631831751005468180e-5;
        static constexpr double f6 = 1.42151175831644588870e-7;
        static constexpr double f7 = 2.04426310338993978564e-15;
        const double num = (((((((e7 * r + e6) * r + e5) * r + e4) * r + e3) * r + e2) * r + e1) * r + e0);
        const double den = (((((((f7 * r + f6) * r + f5) * r + f4) * r + f3) * r + f2) * r + f1) * r + 1.0);
        val = num / den;
    }
    return (q < 0.0) ? -val : val;
}

double bsm_european_price(OptionType type, double spot, double strike, double expiry, double rate,
                          double dividend, double sigma) {
    if (expiry == 0.0) return payoff_vanilla(type, spot, strike);
    const double df = std::exp(-rate * expiry);
    const double dq = std::exp(-dividend * expiry);
    if (sigma == 0.0) {
        const double fwd = spot * dq - strike * df;
        return type == OptionType::Call ? std::max(fwd, 0.0) : std::max(-fwd, 0.0);
    }
    const double sq = sigma * std::sqrt(expiry);
    const double d1 = (std::log(spot / strike) + (rate - dividend + 0.5 * sigma * sigma) * expiry) / sq;
    const double d2 = d1 - sq;
    if (type == OptionType::Call) return spot * dq * ncdf(d1) - strike * df * ncdf(d2);
    return strike * df * ncdf(-d2) - spot * dq * ncdf(-d1);
}

GeometricMoments discrete_geometric_asian_call(double spot, double strike, double expiry, double rate,
                                               double dividend, double sigma, int n_steps) {
    if (n_steps < 1) throw std::invalid_argument("INVALID_ARGUMENT: n_steps must be >= 1");
    GeometricMoments g;
    const double dn = static_cast<double>(n_steps);
    const double mu_t = expiry * (dn + 1.0) / (2.0 * dn);
    const double var_t = expiry * (dn + 1.0) * (2.0 * dn + 1.0) / (6.0 * dn * dn);
    g.mu_g = std::log(spot) + (rate - dividend - 0.5 * sigma * sigma) * mu_t;
    g.sigma_g2 = sigma * sigma * var_t;
    g.sigma_g = std::sqrt(g.sigma_g2);
    const double df = std::exp(-rate * expiry);
    if (expiry == 0.0 || g.sigma_g == 0.0) {
        g.price = df * std::max(std::exp(g.mu_g) - strike, 0.0);
        return g;
    }
    const double d2 = (g.mu_g - std::log(strike)) / g.sigma_g;
    const double d1 = d2 + g.sigma_g;
    g.price = df * (std::exp(g.mu_g + 0.5 * g.sigma_g2) * ncdf(d1) - strike * ncdf(d2));
    return g;
}

double student_t_975(int df) {
    if (df == 31) return kT31_975;       // Exact frozen constant from docs/oe51_spec.md section 3
    if (df == 63) return 1.9983405417721956;
    // Cornish-Fisher expansion for t_{df, 0.975} (accurate to ~1e-6 for df >= 10)
    const double z = 1.9599639845400542;
    const double z2 = z * z;
    const double d = static_cast<double>(df);
    const double g1 = (z2 + 1.0) * z / 4.0;
    const double g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0;
    const double g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0;
    return z + g1 / d + g2 / (d * d) + g3 / (d * d * d);
}

void validate_request(const McRequest& req) {
    // T10: explicit non-claim guard checked FIRST
    if (req.exercise == Exercise::American) {
        throw std::invalid_argument(
            "INVALID_ARGUMENT: no American simulation is supported in OE-51 (European and discrete Asian only)");
    }
    if (!std::isfinite(req.spot) || req.spot <= 0.0) {
        throw std::invalid_argument("INVALID_ARGUMENT: spot must be finite and > 0");
    }
    if (!std::isfinite(req.strike) || req.strike <= 0.0) {
        throw std::invalid_argument("INVALID_ARGUMENT: strike must be finite and > 0");
    }
    if (!std::isfinite(req.expiry) || req.expiry < 0.0) {
        throw std::invalid_argument("INVALID_ARGUMENT: expiry T must be finite and >= 0");
    }
    if (!std::isfinite(req.rate) || !std::isfinite(req.dividend)) {
        throw std::invalid_argument("INVALID_ARGUMENT: rate and dividend must be finite");
    }
    if (!std::isfinite(req.sigma) || req.sigma < 0.0) {
        throw std::invalid_argument("INVALID_ARGUMENT: sigma must be finite and >= 0");
    }
    if (req.contract == Contract::Asian && req.n_steps < 1) {
        throw std::invalid_argument("INVALID_ARGUMENT: Asian monitoring dates n must be >= 1");
    }
    if (req.contract == Contract::Asian && req.type != OptionType::Call) {
        throw std::invalid_argument("INVALID_ARGUMENT: OE-51 discrete Asian supports fixed-strike calls only");
    }
    if (req.contract == Contract::European &&
        (req.estimator == Estimator::ControlVariateBeta1 || req.estimator == Estimator::PlainGeometric)) {
        throw std::invalid_argument("INVALID_ARGUMENT: cv_beta1 and plain_geom estimators are Asian-only");
    }
    if (req.units < 2) {
        throw std::invalid_argument("INVALID_ARGUMENT: replication units B must be >= 2");
    }
    if (req.threads < 1) {
        throw std::invalid_argument("INVALID_ARGUMENT: threads must be >= 1");
    }
    const std::uint64_t ub = static_cast<std::uint64_t>(req.units);
    if (req.paths == 0 || (req.paths % ub) != 0) {
        throw std::invalid_argument("INVALID_ARGUMENT: paths M must be positive and divisible by B");
    }
    if (req.estimator == Estimator::Antithetic && (req.paths % (2ULL * ub)) != 0) {
        throw std::invalid_argument("INVALID_ARGUMENT: antithetic paths M must be divisible by 2*B");
    }
}

namespace {

double fit_pilot_beta_european(const McRequest& req, double df, double ctrl_mean) {
    std::mt19937_64 rng(pilot_stream_seed(req.master_seed));
    const double drift = (req.rate - req.dividend - 0.5 * req.sigma * req.sigma) * req.expiry;
    const double vol_sq = req.sigma * std::sqrt(req.expiry);
    double sum_y = 0.0, sum_x = 0.0, sum_xx = 0.0, sum_xy = 0.0;
    for (std::uint64_t i = 0; i < kPilotPaths; ++i) {
        const double z = draw_normal(rng);
        const double st = req.spot * std::exp(drift + vol_sq * z);
        const double y = df * payoff_vanilla(req.type, st, req.strike);
        const double x = df * st - ctrl_mean;
        sum_y += y;
        sum_x += x;
        sum_xx += x * x;
        sum_xy += x * y;
    }
    const double n = static_cast<double>(kPilotPaths);
    const double mx = sum_x / n, my = sum_y / n;
    const double cov = sum_xy - n * mx * my;
    const double var = sum_xx - n * mx * mx;
    return (var > 0.0) ? (cov / var) : 0.0;
}

double fit_pilot_beta_asian(const McRequest& req, double df, double c_g) {
    std::mt19937_64 rng(pilot_stream_seed(req.master_seed));
    const int n_steps = req.n_steps;
    const double inv_n = 1.0 / static_cast<double>(n_steps);
    const double dt = req.expiry * inv_n;
    const double drift = (req.rate - req.dividend - 0.5 * req.sigma * req.sigma) * dt;
    const double vol_sq = req.sigma * std::sqrt(dt);
    const double log_s0 = std::log(req.spot);

    double sum_y = 0.0, sum_x = 0.0, sum_xx = 0.0, sum_xy = 0.0;
    for (std::uint64_t i = 0; i < kPilotPaths; ++i) {
        double log_s = log_s0;
        double s_cur = req.spot;
        double sum_s = 0.0, sum_log = 0.0;
        for (int k = 0; k < n_steps; ++k) {
            const double inc = drift + vol_sq * draw_normal(rng);
            log_s += inc;
            s_cur *= std::exp(inc);
            sum_s += s_cur;
            sum_log += log_s;
        }
        const double avg_a = sum_s * inv_n;
        const double avg_g = std::exp(sum_log * inv_n);
        const double ya = df * std::max(avg_a - req.strike, 0.0);
        const double xg = df * std::max(avg_g - req.strike, 0.0) - c_g;
        sum_y += ya;
        sum_x += xg;
        sum_xx += xg * xg;
        sum_xy += xg * ya;
    }
    const double n = static_cast<double>(kPilotPaths);
    const double mx = sum_x / n, my = sum_y / n;
    const double cov = sum_xy - n * mx * my;
    const double var = sum_xx - n * mx * mx;
    return (var > 0.0) ? (cov / var) : 0.0;
}

}  // namespace

McResult run_mc(const McRequest& req) {
    validate_request(req);
    const auto t0 = std::chrono::steady_clock::now();

    McResult res;
    res.t_crit = student_t_975(req.units - 1);
    res.control_mean = kNaN;
    res.closed_form = kNaN;
    res.unit_means.assign(static_cast<std::size_t>(req.units), 0.0);

    const double df = std::exp(-req.rate * req.expiry);
    const std::uint64_t m_per_unit = req.paths / static_cast<std::uint64_t>(req.units);

    if (req.contract == Contract::European) {
        res.closed_form = bsm_european_price(req.type, req.spot, req.strike, req.expiry, req.rate, req.dividend, req.sigma);
        const double ctrl_mean = req.spot * std::exp(-req.dividend * req.expiry);
        double beta = 0.0;
        if (req.estimator == Estimator::ControlVariate) {
            beta = fit_pilot_beta_european(req, df, ctrl_mean);
            res.beta = beta;
            res.pilot_paths = kPilotPaths;
            res.control_mean = ctrl_mean;
        }
        const double drift = (req.rate - req.dividend - 0.5 * req.sigma * req.sigma) * req.expiry;
        const double vol_sq = req.sigma * std::sqrt(req.expiry);

        run_units(req.units, req.threads, [&](int b) {
            std::mt19937_64 rng(unit_stream_seed(req.master_seed, b));
            double acc = 0.0;
            if (req.estimator == Estimator::Antithetic) {
                const std::uint64_t pairs = m_per_unit / 2ULL;
                for (std::uint64_t i = 0; i < pairs; ++i) {
                    const double z = draw_normal(rng);
                    const double sp = req.spot * std::exp(drift + vol_sq * z);
                    const double sm = req.spot * std::exp(drift - vol_sq * z);
                    acc += 0.5 * df * (payoff_vanilla(req.type, sp, req.strike) + payoff_vanilla(req.type, sm, req.strike));
                }
                res.unit_means[static_cast<std::size_t>(b)] = acc / static_cast<double>(pairs);
            } else if (req.estimator == Estimator::ControlVariate) {
                for (std::uint64_t i = 0; i < m_per_unit; ++i) {
                    const double z = draw_normal(rng);
                    const double st = req.spot * std::exp(drift + vol_sq * z);
                    const double y = df * payoff_vanilla(req.type, st, req.strike);
                    acc += y - beta * (df * st - ctrl_mean);
                }
                res.unit_means[static_cast<std::size_t>(b)] = acc / static_cast<double>(m_per_unit);
            } else {
                for (std::uint64_t i = 0; i < m_per_unit; ++i) {
                    const double z = draw_normal(rng);
                    const double st = req.spot * std::exp(drift + vol_sq * z);
                    acc += df * payoff_vanilla(req.type, st, req.strike);
                }
                res.unit_means[static_cast<std::size_t>(b)] = acc / static_cast<double>(m_per_unit);
            }
        });
    } else {
        // Discrete Arithmetic (or Geometric verification) Asian fixed-strike call
        const GeometricMoments gm =
            discrete_geometric_asian_call(req.spot, req.strike, req.expiry, req.rate, req.dividend, req.sigma, req.n_steps);
        const double c_g = gm.price;
        if (req.estimator == Estimator::PlainGeometric) res.closed_form = c_g;
        double beta = 0.0;
        if (req.estimator == Estimator::ControlVariate) {
            beta = fit_pilot_beta_asian(req, df, c_g);
            res.beta = beta;
            res.pilot_paths = kPilotPaths;
            res.control_mean = c_g;
        } else if (req.estimator == Estimator::ControlVariateBeta1) {
            beta = 1.0;
            res.beta = 1.0;
            res.control_mean = c_g;
        }
        const int n_steps = req.n_steps;
        const double inv_n = 1.0 / static_cast<double>(n_steps);
        const double dt = req.expiry * inv_n;
        const double drift = (req.rate - req.dividend - 0.5 * req.sigma * req.sigma) * dt;
        const double vol_sq = req.sigma * std::sqrt(dt);
        const double log_s0 = std::log(req.spot);

        run_units(req.units, req.threads, [&](int b) {
            std::mt19937_64 rng(unit_stream_seed(req.master_seed, b));
            double acc = 0.0;
            if (req.estimator == Estimator::Antithetic) {
                const std::uint64_t pairs = m_per_unit / 2ULL;
                for (std::uint64_t i = 0; i < pairs; ++i) {
                    double sp = req.spot, sm = req.spot;
                    double sump = 0.0, summ = 0.0;
                    for (int k = 0; k < n_steps; ++k) {
                        const double vz = vol_sq * draw_normal(rng);
                        sp *= std::exp(drift + vz);
                        sm *= std::exp(drift - vz);
                        sump += sp;
                        summ += sm;
                    }
                    const double yp = df * std::max(sump * inv_n - req.strike, 0.0);
                    const double ym = df * std::max(summ * inv_n - req.strike, 0.0);
                    acc += 0.5 * (yp + ym);
                }
                res.unit_means[static_cast<std::size_t>(b)] = acc / static_cast<double>(pairs);
            } else if (req.estimator == Estimator::ControlVariate || req.estimator == Estimator::ControlVariateBeta1) {
                for (std::uint64_t i = 0; i < m_per_unit; ++i) {
                    double log_s = log_s0, s_cur = req.spot;
                    double sum_s = 0.0, sum_log = 0.0;
                    for (int k = 0; k < n_steps; ++k) {
                        const double inc = drift + vol_sq * draw_normal(rng);
                        log_s += inc;
                        s_cur *= std::exp(inc);
                        sum_s += s_cur;
                        sum_log += log_s;
                    }
                    const double ya = df * std::max(sum_s * inv_n - req.strike, 0.0);
                    const double yg = df * std::max(std::exp(sum_log * inv_n) - req.strike, 0.0);
                    acc += ya - beta * (yg - c_g);
                }
                res.unit_means[static_cast<std::size_t>(b)] = acc / static_cast<double>(m_per_unit);
            } else if (req.estimator == Estimator::PlainGeometric) {
                for (std::uint64_t i = 0; i < m_per_unit; ++i) {
                    double log_s = log_s0, sum_log = 0.0;
                    for (int k = 0; k < n_steps; ++k) {
                        log_s += drift + vol_sq * draw_normal(rng);
                        sum_log += log_s;
                    }
                    acc += df * std::max(std::exp(sum_log * inv_n) - req.strike, 0.0);
                }
                res.unit_means[static_cast<std::size_t>(b)] = acc / static_cast<double>(m_per_unit);
            } else {
                for (std::uint64_t i = 0; i < m_per_unit; ++i) {
                    double s_cur = req.spot, sum_s = 0.0;
                    for (int k = 0; k < n_steps; ++k) {
                        s_cur *= std::exp(drift + vol_sq * draw_normal(rng));
                        sum_s += s_cur;
                    }
                    acc += df * std::max(sum_s * inv_n - req.strike, 0.0);
                }
                res.unit_means[static_cast<std::size_t>(b)] = acc / static_cast<double>(m_per_unit);
            }
        });
    }

    // Fixed-order reduction over units b = 0..B-1 guarantees bit-identical output across thread counts.
    double mean = 0.0;
    for (double u : res.unit_means) mean += u;
    mean /= static_cast<double>(req.units);
    double ss = 0.0;
    for (double u : res.unit_means) {
        const double d = u - mean;
        ss += d * d;
    }
    const double s2 = ss / static_cast<double>(req.units - 1);
    res.estimate = mean;
    res.se = std::sqrt(s2 / static_cast<double>(req.units));
    res.ci_low = res.estimate - res.t_crit * res.se;
    res.ci_high = res.estimate + res.t_crit * res.se;
    res.var_per_work = static_cast<double>(req.paths) * res.se * res.se;
    res.wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

std::string to_string(Contract c) { return c == Contract::European ? "european" : "asian"; }
std::string to_string(OptionType t) { return t == OptionType::Call ? "call" : "put"; }
std::string to_string(Estimator e) {
    switch (e) {
        case Estimator::Plain: return "plain";
        case Estimator::Antithetic: return "antithetic";
        case Estimator::ControlVariate: return "cv";
        case Estimator::ControlVariateBeta1: return "cv_beta1";
        case Estimator::PlainGeometric: return "plain_geom";
    }
    return "plain";
}

std::string mc_result_json(const McRequest& req, const McResult& res, bool include_timing) {
    std::string s = "{\"ok\":true,\"version\":\"" + res.version + "\",\"contract\":\"" + to_string(req.contract) +
                    "\",\"exercise\":\"european\",\"type\":\"" + to_string(req.type) + "\",\"estimator\":\"" +
                    to_string(req.estimator) + "\",\"spot\":" + json_num(req.spot) + ",\"strike\":" +
                    json_num(req.strike) + ",\"expiry\":" + json_num(req.expiry) + ",\"rate\":" + json_num(req.rate) +
                    ",\"dividend\":" + json_num(req.dividend) + ",\"sigma\":" + json_num(req.sigma);
    if (req.contract == Contract::Asian) s += ",\"n_steps\":" + std::to_string(req.n_steps);
    s += ",\"paths\":" + std::to_string(req.paths) + ",\"units\":" + std::to_string(req.units) +
         ",\"master_seed\":" + std::to_string(req.master_seed) + ",\"estimate\":" + json_num(res.estimate) +
         ",\"se\":" + json_num(res.se) + ",\"ci_low\":" + json_num(res.ci_low) + ",\"ci_high\":" +
         json_num(res.ci_high) + ",\"t_crit\":" + json_num(res.t_crit) + ",\"var_per_work\":" +
         json_num(res.var_per_work) + ",\"beta\":" + json_num(res.beta) + ",\"pilot_paths\":" +
         std::to_string(res.pilot_paths) + ",\"control_mean\":" + json_num(res.control_mean) +
         ",\"closed_form\":" + json_num(res.closed_form);
    if (include_timing) s += ",\"wall_seconds\":" + json_num(res.wall_seconds);
    s += "}";
    return s;
}

}  // namespace mc
}  // namespace qtlab
