#pragma once
// Implied-volatility solver (Brent root-finder) for European (BSM) and American (CRR lattice
// estimator) option prices. Semantics are frozen in docs/m2a_spec.md section 2.

#include <string>
#include <vector>

#include "qtlab/american.hpp"
#include "qtlab/bsm.hpp"

namespace qtlab {

enum class ExerciseStyle { European, American };

enum class IvReason {
    Ok,
    NonfinitePrice,
    NonpositivePrice,
    Expired,
    SubIntrinsic,
    BelowLowerBound,
    AtLowerBound,
    AboveUpperBound,
    AtUpperBound,
    BelowSigmaFloor,
    AboveSigmaCap,
    NoConvergence,
    NumericalFailure
};

// Exact reason_code strings of docs/m2a_spec.md section 2.3 ("OK", "NONFINITE_PRICE", ...).
const char* to_string(IvReason reason);
const char* to_string(ExerciseStyle style);

struct ImpliedVolResult {
    double iv;                 // NaN (JSON null) unless reason == Ok
    IvReason reason;
    int iterations;            // Brent iterations (0 if rejected before solving; max_iter on NO_CONVERGENCE)
    double residual;           // model(iv) - market_price; NaN unless Ok
    double sigma_lo, sigma_hi; // solver bracket after expansion (sigma_hi possibly expanded); NaN if not reached
    double lower_bound, upper_bound, intrinsic;  // section 2.2; bounds NaN when T == 0
    int steps_effective;       // American only (N used at sigma_lo); 0 for European / not reached
    std::vector<std::string> warnings;
};

constexpr double kIvTolSigma = 1e-10;
constexpr double kIvTolPrice = 1e-10;
constexpr int kIvMaxIter = 100;

// Inverts the model price for sigma. S, K, T, r, q and steps are validated as in
// american_crr_evaluate (std::invalid_argument on violation). The market price is never
// validated by throwing: every value yields a structured IvReason.
ImpliedVolResult implied_vol(ExerciseStyle style, OptionType type, double spot, double strike,
                             double expiry, double rate, double dividend, double market_price,
                             int steps = kDefaultSteps);

}  // namespace qtlab
