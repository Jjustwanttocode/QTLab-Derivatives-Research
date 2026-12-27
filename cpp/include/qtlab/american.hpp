#pragma once
// American option pricer: Cox-Ross-Rubinstein binomial lattice with odd/even (N, N+1)
// smoothing and a Black-Scholes-Merton control variate.
// Semantics are frozen in docs/m2a_spec.md section 1.

#include <stdexcept>
#include <string>
#include <vector>

#include "qtlab/bsm.hpp"

namespace qtlab {

constexpr int kDefaultSteps = 500;    // default N
constexpr int kMinSteps = 2;          // Gamma needs tree level 2
constexpr int kMaxSteps = 20000;      // hard cap on N_eff (the smoothing partner N_eff+1 is allowed)

// Thrown (as a std::invalid_argument subclass) when the lattice itself cannot be built
// reliably: unstable risk-neutral probability, N_eff above kMaxSteps, or numerical overflow.
// Plain std::invalid_argument is thrown for ordinary domain violations. The CLI batch mode
// maps this class to NUMERICAL_FAILURE and the other to INVALID_ARGUMENT.
class NumericalFailure : public std::invalid_argument {
public:
    explicit NumericalFailure(const std::string& what) : std::invalid_argument(what) {}
};

struct AmericanResult {
    double price = 0.0;
    double delta = 0.0;
    double gamma = 0.0;
    double vega = 0.0;  // per +0.01 vol; quiet NaN == JSON null exactly where spec section 1.7 says
    bool exact_boundary = false;       // true for T == 0 or sigma == 0 (no lattice used)
    int steps_effective = 0;           // N_eff (0 when exact_boundary)
    double crr_american_price = 0.0;   // smoothed raw CRR American (NaN when exact_boundary)
    double crr_european_price = 0.0;   // smoothed CRR European on the same lattice (NaN when exact_boundary)
    double bsm_european_price = 0.0;   // qtlab::bsm_evaluate(...).price, unchanged M1 code path
    double early_exercise_premium = 0.0;  // price - bsm_european_price (>= 0 exactly)
    double intrinsic = 0.0;            // max(S-K,0) or max(K-S,0)
    bool intrinsic_floor_applied = false;
    double exercise_time = 0.0;        // years; NaN (null) unless spec section 1.7 defines it
    std::vector<std::string> warnings;
};

// Prices an American option (continuous dividend yield) and its Greeks.
// Validation is identical to bsm_evaluate plus kMinSteps <= steps <= kMaxSteps; violations
// throw std::invalid_argument (NumericalFailure for lattice instability / overflow).
AmericanResult american_crr_evaluate(OptionType type, double spot, double strike, double expiry,
                                     double rate, double dividend, double sigma,
                                     int steps = kDefaultSteps);

// Price-only entry point; bitwise identical to american_crr_evaluate(...).price but skips the
// Greeks and the vega finite difference (used by the implied-volatility solver).
// If steps_effective != nullptr it receives N_eff (0 for the exact boundary cases).
double american_crr_price(OptionType type, double spot, double strike, double expiry,
                          double rate, double dividend, double sigma, int steps = kDefaultSteps,
                          int* steps_effective = nullptr);

// Raw (un-smoothed) CRR root values of the interior domain (T > 0, sigma > 0), for the OE-10
// implied-volatility diagnostics (docs/oe10_spec.md section 4.1, D1/D3). Purely additive: it uses
// the same N_eff rule and the same lattice builder as the pricer but changes no existing output.
//   a_n / a_n1 : raw American roots of the N_eff and N_eff + 1 lattices
//   e_n / e_n1 : raw European roots of the same two lattices
// Smoothed estimator: crr_american_price = 0.5*(a_n + a_n1), crr_european_price = 0.5*(e_n + e_n1).
// Same validation / exception contract as american_crr_price; additionally throws
// std::invalid_argument when expiry == 0 or sigma == 0 (no lattice is used there).
struct AmericanRaw {
    double a_n = 0.0, a_n1 = 0.0;
    double e_n = 0.0, e_n1 = 0.0;
    double intrinsic = 0.0;
    int steps_effective = 0;
};
AmericanRaw american_crr_raw(OptionType type, double spot, double strike, double expiry,
                             double rate, double dividend, double sigma,
                             int steps = kDefaultSteps);

}  // namespace qtlab
