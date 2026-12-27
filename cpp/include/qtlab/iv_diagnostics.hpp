#pragma once
// OE-10 implied-volatility identifiability diagnostics ("oe10.v1").
// Frozen definition: docs/oe10_spec.md section 4. Opt-in, additive: implied_vol(),
// american_crr_price() and american_crr_evaluate() are unchanged. Every model call here uses
// those unchanged functions (plus the raw-root accessor american_crr_raw for D1/D3).

#include <string>
#include <utility>
#include <vector>

#include "qtlab/american.hpp"
#include "qtlab/bsm.hpp"
#include "qtlab/implied_vol.hpp"

namespace qtlab {

constexpr const char* kIvDiagnosticsVersion = "oe10.v1";

// Frozen constants of docs/oe10_spec.md section 4 (not tunable without a dated Lead amendment).
constexpr int kIvScanPoints = 128;             // D7 grid size (k = 0..127)
constexpr int kIvScanMaxBrackets = 8;          // D7 listed brackets
constexpr double kIvQuoteDelta = 0.005;        // D8 half tick
constexpr double kIvSpreadThreshold = 1e-2;    // U2 / W2
constexpr double kIvGridUnstableGap = 1e-2;    // U3
constexpr double kIvGridSensitiveGap = 1e-3;   // W1
constexpr double kIvNoiseFactor = 4.0;         // U4
constexpr double kIvQuoteSensitiveWidth = 2e-2;  // W4 (|iv_plus - iv_minus|, OE-10 amendment OE10-2)
constexpr double kIvVegaFloorRel = 1e-5;       // W5: D9 < 1e-5 * S

struct IvIntervalDiag {
    double delta = kIvQuoteDelta;
    double iv_minus = 0.0;  // NaN when the inversion at P - delta is not OK
    IvReason reason_minus = IvReason::NumericalFailure;
    double iv_plus = 0.0;   // NaN when the inversion at P + delta is not OK
    IvReason reason_plus = IvReason::NumericalFailure;
};

// NaN doubles serialise as JSON null. `applicable == false` (legacy reason != Ok) means the class
// is "not_applicable" and every D1-D9 field is null.
struct IvDiagnostics {
    bool applicable = false;
    bool american = false;
    std::string identifiability = "not_applicable";  // reliable | weak | unidentified | not_applicable
    std::vector<std::string> flags;                  // triggered codes in spec order U1..U4, W1..W6

    // D1 (American only)
    bool has_exercise_region = false;     // false => JSON null
    bool exercise_region_at_iv = false;
    bool raw_a_n_is_intrinsic = false;    // individual raw tests behind D1 (reported to tests only)
    bool raw_a_n1_is_intrinsic = false;
    // D2
    double time_value = 0.0;
    double lower_bound_gap = 0.0;
    // D3 (American only)
    double cv_shift_at_iv = 0.0;
    // D4 (American only)
    double iv_refined = 0.0;
    std::string iv_refined_reason;        // empty => JSON null
    int iv_refined_steps = 0;             // 0 => JSON null
    double iv_refinement_gap = 0.0;       // NaN when the refined inversion is not OK
    // D5 (American only)
    double model_gap_refined = 0.0;
    // D6
    double slopes_per_volpt[3] = {0.0, 0.0, 0.0};  // h = 1e-4, 1e-3, 1e-2 (clipped to iv/2)
    double slope_min = 0.0, slope_max = 0.0;
    // D7
    int scan_sign_changes = 0;
    std::vector<std::pair<double, double>> scan_root_brackets;  // first kIvScanMaxBrackets
    double scan_roots_spread = 0.0;
    // D8
    IvIntervalDiag iv_interval;
    // D9
    double fd_vega_at_iv = 0.0;
};

// Computes the oe10.v1 diagnostics for a quote whose legacy inversion at `steps` is `legacy`.
// `legacy` MUST be the result of implied_vol(style, type, spot, strike, expiry, rate, dividend,
// market_price, steps). Non-OK legacy results give a not_applicable record. Inputs are validated as
// in implied_vol (std::invalid_argument). Model failures inside a diagnostic never throw: the
// affected quantity becomes null and the classification treats it conservatively (see .cpp).
IvDiagnostics implied_vol_diagnostics(ExerciseStyle style, OptionType type, double spot,
                                      double strike, double expiry, double rate, double dividend,
                                      double market_price, int steps,
                                      const ImpliedVolResult& legacy);

// Deterministic JSON object (no trailing newline), key order exactly as docs/oe10_spec.md 4.3:
// {"version":...,"identifiability":...,"flags":[...],"exercise_region_at_iv":...,...,
//  "fd_vega_at_iv":...}. Numbers use the shortest round-trip decimal form shared with bsm_cli.
std::string iv_diagnostics_json(const IvDiagnostics& d);

}  // namespace qtlab
