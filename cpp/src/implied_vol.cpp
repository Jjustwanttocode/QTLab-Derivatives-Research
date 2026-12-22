#include "qtlab/implied_vol.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace qtlab {

namespace {

constexpr double kBoundTolRel = 1e-12;
constexpr double kSigmaFloor = 1e-4;
constexpr double kSigmaStartHi = 5.0;
constexpr double kSigmaCapMax = 20.0;

double quiet_nan() { return std::numeric_limits<double>::quiet_NaN(); }

struct ModelFailure {};  // any model evaluation throwing / returning a non-finite price

void require_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be a finite number");
    }
}

}  // namespace

const char* to_string(IvReason reason) {
    switch (reason) {
        case IvReason::Ok: return "OK";
        case IvReason::NonfinitePrice: return "NONFINITE_PRICE";
        case IvReason::NonpositivePrice: return "NONPOSITIVE_PRICE";
        case IvReason::Expired: return "EXPIRED";
        case IvReason::SubIntrinsic: return "SUB_INTRINSIC";
        case IvReason::BelowLowerBound: return "BELOW_LOWER_BOUND";
        case IvReason::AtLowerBound: return "AT_LOWER_BOUND";
        case IvReason::AboveUpperBound: return "ABOVE_UPPER_BOUND";
        case IvReason::AtUpperBound: return "AT_UPPER_BOUND";
        case IvReason::BelowSigmaFloor: return "BELOW_SIGMA_FLOOR";
        case IvReason::AboveSigmaCap: return "ABOVE_SIGMA_CAP";
        case IvReason::NoConvergence: return "NO_CONVERGENCE";
        case IvReason::NumericalFailure: return "NUMERICAL_FAILURE";
    }
    return "NUMERICAL_FAILURE";
}

const char* to_string(ExerciseStyle style) {
    return style == ExerciseStyle::European ? "european" : "american";
}

ImpliedVolResult implied_vol(ExerciseStyle style, OptionType type, double spot, double strike,
                             double expiry, double rate, double dividend, double market_price,
                             int steps) {
    require_finite(spot, "spot");
    require_finite(strike, "strike");
    require_finite(expiry, "expiry");
    require_finite(rate, "rate");
    require_finite(dividend, "dividend");
    if (spot <= 0.0) throw std::invalid_argument("spot must be > 0");
    if (strike <= 0.0) throw std::invalid_argument("strike must be > 0");
    if (expiry < 0.0) throw std::invalid_argument("expiry must be >= 0");
    if (steps < kMinSteps || steps > kMaxSteps) {
        throw std::invalid_argument("steps must be between " + std::to_string(kMinSteps) + " and " +
                                    std::to_string(kMaxSteps));
    }

    const bool is_call = (type == OptionType::Call);
    const bool american = (style == ExerciseStyle::American);
    const double nan = quiet_nan();

    ImpliedVolResult res;
    res.iv = nan;
    res.reason = IvReason::NumericalFailure;
    res.iterations = 0;
    res.residual = nan;
    res.sigma_lo = nan;
    res.sigma_hi = nan;
    res.lower_bound = nan;
    res.upper_bound = nan;
    res.intrinsic = is_call ? std::max(spot - strike, 0.0) : std::max(strike - spot, 0.0);
    res.steps_effective = 0;

    const double tol_b = kBoundTolRel * std::max(spot, strike);

    // ---- Section 2.2 bounds (T > 0 only; computed up front so rejections can report them). ----
    bool bounds_ok = false;
    if (expiry > 0.0) {
        try {
            double lb;
            double ub;
            if (american) {
                lb = american_crr_evaluate(type, spot, strike, expiry, rate, dividend, 0.0, steps).price;
                ub = is_call ? spot * std::max(1.0, std::exp(-dividend * expiry))
                             : strike * std::max(1.0, std::exp(-rate * expiry));
            } else {
                lb = bsm_evaluate(type, spot, strike, expiry, rate, dividend, 0.0).price;
                ub = is_call ? spot * std::exp(-dividend * expiry) : strike * std::exp(-rate * expiry);
            }
            if (std::isfinite(lb) && std::isfinite(ub)) {
                res.lower_bound = lb;
                res.upper_bound = ub;
                bounds_ok = true;
            }
        } catch (const std::exception&) {
            bounds_ok = false;
        }
    }

    auto reject = [&](IvReason reason) -> ImpliedVolResult {
        res.reason = reason;
        return res;
    };

    // ---- Section 2.3 deterministic rejection precedence. ----
    if (!std::isfinite(market_price)) return reject(IvReason::NonfinitePrice);
    if (market_price <= 0.0) return reject(IvReason::NonpositivePrice);
    if (expiry == 0.0) return reject(IvReason::Expired);
    if (american && market_price < res.intrinsic - tol_b) return reject(IvReason::SubIntrinsic);
    if (!bounds_ok) {
        res.warnings.push_back("no-arbitrage bounds could not be evaluated (numerical failure)");
        return reject(IvReason::NumericalFailure);
    }
    if (market_price < res.lower_bound - tol_b) return reject(IvReason::BelowLowerBound);
    if (market_price <= res.lower_bound + tol_b) return reject(IvReason::AtLowerBound);
    if (market_price > res.upper_bound + tol_b) return reject(IvReason::AboveUpperBound);
    if (market_price >= res.upper_bound - tol_b) return reject(IvReason::AtUpperBound);

    // ---- Section 2.4 bracket. ----
    double sigma_lo = kSigmaFloor;
    double sigma_cap = kSigmaCapMax;
    if (american) {
        sigma_lo = std::max(kSigmaFloor, 2.0 * (1.0 + 1e-9) * std::fabs(rate - dividend) *
                                             std::sqrt(expiry / static_cast<double>(steps)));
        sigma_cap = std::min(kSigmaCapMax, 600.0 / std::sqrt(expiry * (static_cast<double>(steps) + 1.0)));
    }
    if (!(sigma_lo < sigma_cap)) {
        res.warnings.push_back("sigma floor is not below sigma cap for these inputs");
        return reject(IvReason::NumericalFailure);
    }

    int last_steps_eff = 0;
    auto model = [&](double sigma) -> double {
        try {
            double v;
            if (american) {
                v = american_crr_price(type, spot, strike, expiry, rate, dividend, sigma, steps,
                                       &last_steps_eff);
            } else {
                v = bsm_evaluate(type, spot, strike, expiry, rate, dividend, sigma).price;
            }
            if (!std::isfinite(v)) throw ModelFailure{};
            return v;
        } catch (const ModelFailure&) {
            throw;
        } catch (const std::exception&) {
            throw ModelFailure{};
        }
    };

    try {
        const double f_lo = model(sigma_lo) - market_price;
        res.sigma_lo = sigma_lo;
        res.steps_effective = american ? last_steps_eff : 0;
        if (f_lo >= 0.0) return reject(IvReason::BelowSigmaFloor);

        double sigma_hi = std::min(kSigmaStartHi, sigma_cap);
        if (sigma_hi <= sigma_lo) sigma_hi = std::min(2.0 * sigma_lo, sigma_cap);
        double f_hi = model(sigma_hi) - market_price;
        while (f_hi <= 0.0 && sigma_hi < sigma_cap) {
            sigma_hi = std::min(2.0 * sigma_hi, sigma_cap);
            f_hi = model(sigma_hi) - market_price;
        }
        res.sigma_hi = sigma_hi;
        if (f_hi <= 0.0) return reject(IvReason::AboveSigmaCap);

        // ---- Brent (1973) zero-in, Numerical Recipes zbrent form. ----
        double a = sigma_lo, b = sigma_hi, c = sigma_hi;
        double fa = f_lo, fb = f_hi, fc = f_hi;
        double d = 0.0, e = 0.0;
        for (int iter = 0; iter <= kIvMaxIter; ++iter) {
            if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
                c = a;
                fc = fa;
                e = d = b - a;
            }
            if (std::fabs(fc) < std::fabs(fb)) {
                a = b;
                b = c;
                c = a;
                fa = fb;
                fb = fc;
                fc = fa;
            }
            const double tol1 = 2.0 * DBL_EPSILON * std::fabs(b) + 0.5 * kIvTolSigma;
            const double xm = 0.5 * (c - b);
            if (std::fabs(xm) <= tol1 || std::fabs(fb) <= kIvTolPrice) {
                res.iv = b;
                res.residual = fb;
                res.iterations = iter;
                res.reason = IvReason::Ok;
                return res;
            }
            if (iter == kIvMaxIter) break;
            if (std::fabs(e) >= tol1 && std::fabs(fa) > std::fabs(fb)) {
                double p, q;
                const double s = fb / fa;
                if (a == c) {
                    p = 2.0 * xm * s;
                    q = 1.0 - s;
                } else {
                    const double qq = fa / fc;
                    const double rr = fb / fc;
                    p = s * (2.0 * xm * qq * (qq - rr) - (b - a) * (rr - 1.0));
                    q = (qq - 1.0) * (rr - 1.0) * (s - 1.0);
                }
                if (p > 0.0) q = -q;
                p = std::fabs(p);
                const double min1 = 3.0 * xm * q - std::fabs(tol1 * q);
                const double min2 = std::fabs(e * q);
                if (2.0 * p < std::min(min1, min2)) {
                    e = d;
                    d = p / q;
                } else {
                    d = xm;
                    e = d;
                }
            } else {
                d = xm;
                e = d;
            }
            a = b;
            fa = fb;
            if (std::fabs(d) > tol1) {
                b += d;
            } else {
                b += (xm >= 0.0 ? std::fabs(tol1) : -std::fabs(tol1));
            }
            fb = model(b) - market_price;
        }
        res.iterations = kIvMaxIter;
        return reject(IvReason::NoConvergence);
    } catch (const ModelFailure&) {
        res.iv = nan;
        res.residual = nan;
        return reject(IvReason::NumericalFailure);
    }
}

}  // namespace qtlab
