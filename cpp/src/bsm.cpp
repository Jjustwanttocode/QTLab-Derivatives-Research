#include "qtlab/bsm.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace qtlab {

namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;
constexpr double kKinkRelTol = 1e-14;

double quiet_nan() { return std::numeric_limits<double>::quiet_NaN(); }

void require_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be a finite number");
    }
}

void require_finite_result(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string("inputs produce a non-finite ") + name +
                                    " (numerical overflow)");
    }
}

}  // namespace

double normal_cdf(double x) { return 0.5 * std::erfc(-x * kInvSqrt2); }

double normal_pdf(double x) { return kInvSqrt2Pi * std::exp(-0.5 * x * x); }

OptionType parse_option_type(const std::string& text) {
    if (text == "call") return OptionType::Call;
    if (text == "put") return OptionType::Put;
    throw std::invalid_argument("option type must be exactly \"call\" or \"put\"");
}

const char* to_string(OptionType type) { return type == OptionType::Call ? "call" : "put"; }

BsmResult bsm_evaluate(const std::string& type, double spot, double strike, double expiry,
                       double rate, double dividend, double sigma) {
    return bsm_evaluate(parse_option_type(type), spot, strike, expiry, rate, dividend, sigma);
}

BsmResult bsm_evaluate(OptionType type, double spot, double strike, double expiry,
                       double rate, double dividend, double sigma) {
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

    const bool is_call = (type == OptionType::Call);
    BsmResult out;

    // ---- Boundary case A: T == 0 (intrinsic value; takes precedence over sigma == 0). ----
    if (expiry == 0.0) {
        out.price = is_call ? std::max(spot - strike, 0.0) : std::max(strike - spot, 0.0);
        out.vega = 0.0;
        if (spot == strike) {
            out.delta = quiet_nan();
            out.gamma = quiet_nan();
            out.warnings.push_back(
                "delta and gamma are undefined at the T == 0, S == K payoff kink "
                "(returned as null); vega is 0.0");
        } else {
            const bool in_the_money = is_call ? (spot > strike) : (spot < strike);
            out.delta = in_the_money ? (is_call ? 1.0 : -1.0) : 0.0;
            out.gamma = 0.0;
        }
        require_finite_result(out.price, "price");
        return out;
    }

    const double dq = std::exp(-dividend * expiry);  // e^{-qT}
    const double dr = std::exp(-rate * expiry);      // e^{-rT}
    const double f_disc = spot * dq;                 // S e^{-qT}
    const double k_disc = strike * dr;               // K e^{-rT}
    require_finite_result(dq, "dividend discount factor");
    require_finite_result(dr, "rate discount factor");
    require_finite_result(f_disc, "discounted spot");
    require_finite_result(k_disc, "discounted strike");

    // ---- Boundary case B: sigma == 0, T > 0 (discounted deterministic payoff). ----
    if (sigma == 0.0) {
        out.price = is_call ? std::max(f_disc - k_disc, 0.0) : std::max(k_disc - f_disc, 0.0);
        const double scale = std::max(f_disc, k_disc);
        if (std::fabs(f_disc - k_disc) <= kKinkRelTol * scale) {
            out.delta = quiet_nan();
            out.gamma = quiet_nan();
            out.vega = quiet_nan();
            out.warnings.push_back(
                "delta, gamma and vega are undefined at the sigma == 0, T > 0 "
                "discounted-forward payoff kink (S*exp(-qT) == K*exp(-rT)); returned as null");
        } else {
            const bool forward_above = f_disc > k_disc;
            const bool in_the_money = is_call ? forward_above : !forward_above;
            out.delta = in_the_money ? (is_call ? dq : -dq) : 0.0;
            out.gamma = 0.0;
            out.vega = 0.0;
        }
        require_finite_result(out.price, "price");
        return out;
    }

    // ---- Interior domain: S > 0, K > 0, T > 0, sigma > 0. ----
    const double sqrt_t = std::sqrt(expiry);
    const double vol_sqrt_t = sigma * sqrt_t;
    if (!(vol_sqrt_t >= DBL_MIN)) {
        throw std::invalid_argument(
            "vol * sqrt(expiry) underflows; use vol == 0 or expiry == 0 for the degenerate limits");
    }
    double log_moneyness = std::log(spot / strike);
    if (!std::isfinite(log_moneyness)) log_moneyness = std::log(spot) - std::log(strike);

    const double d1 =
        (log_moneyness + (rate - dividend + 0.5 * sigma * sigma) * expiry) / vol_sqrt_t;
    const double d2 = d1 - vol_sqrt_t;
    if (std::isnan(d1) || std::isnan(d2)) {  // infinite d1/d2 is a valid saturated limit
        throw std::invalid_argument("inputs produce an undefined d1/d2 (numerical overflow)");
    }

    const double pdf_d1 = normal_pdf(d1);
    if (is_call) {
        out.price = f_disc * normal_cdf(d1) - k_disc * normal_cdf(d2);
        out.delta = dq * normal_cdf(d1);
    } else {
        out.price = k_disc * normal_cdf(-d2) - f_disc * normal_cdf(-d1);
        out.delta = -dq * normal_cdf(-d1);
    }
    out.price = std::max(out.price, 0.0);  // guard against sub-ulp negative cancellation
    out.gamma = dq * pdf_d1 / (spot * vol_sqrt_t);
    out.vega = 0.01 * spot * dq * sqrt_t * pdf_d1;

    require_finite_result(out.price, "price");
    require_finite_result(out.delta, "delta");
    require_finite_result(out.gamma, "gamma");
    require_finite_result(out.vega, "vega");
    return out;
}

}  // namespace qtlab
