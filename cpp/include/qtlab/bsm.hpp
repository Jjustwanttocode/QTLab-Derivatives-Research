#pragma once
// Continuous-dividend Black-Scholes-Merton pricer for European options.
// Semantics follow docs/m1_spec.md (section 2) and docs/m1_math_reference.md.

#include <string>
#include <vector>

namespace qtlab {

enum class OptionType { Call, Put };

// Parses the exact lowercase strings "call" / "put"; throws std::invalid_argument otherwise.
OptionType parse_option_type(const std::string& text);
const char* to_string(OptionType type);

struct BsmResult {
    double price = 0.0;
    // delta / gamma / vega are quiet NaN exactly where the quantity is undefined
    // (payoff kinks, see docs/m1_spec.md section 2.5); use std::isnan to test.
    double delta = 0.0;
    double gamma = 0.0;
    double vega = 0.0;  // per +0.01 volatility ("per_0.01_vol")
    std::vector<std::string> warnings;
};

// Prices a European option and its Greeks.
//   spot, strike > 0; expiry >= 0 (years); sigma >= 0 (annualised, decimal);
//   rate, dividend: continuously compounded annualised decimals (any finite sign).
// Throws std::invalid_argument for NaN/Inf inputs, spot <= 0, strike <= 0,
// expiry < 0, sigma < 0, or inputs whose result would not be finite.
BsmResult bsm_evaluate(OptionType type, double spot, double strike, double expiry,
                       double rate, double dividend, double sigma);

// Convenience overload; throws std::invalid_argument if `type` is not "call"/"put".
BsmResult bsm_evaluate(const std::string& type, double spot, double strike, double expiry,
                       double rate, double dividend, double sigma);

// Standard normal CDF (erfc form) and PDF, exposed for testing.
double normal_cdf(double x);
double normal_pdf(double x);

}  // namespace qtlab
