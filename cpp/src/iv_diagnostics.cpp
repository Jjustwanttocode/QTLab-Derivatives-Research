#include "qtlab/iv_diagnostics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

// OE-10 diagnostics, frozen in docs/oe10_spec.md section 4 ("oe10.v1").
//
// Conservative handling of model failures (the spec is silent; recorded here, not tuned):
//  * a model evaluation that throws is a NaN sample, never an exception;
//  * D7 scan: NaN samples are skipped and break adjacency (no sign change is inferred across them);
//  * D6: if any of the three slopes is not computable, W3 SLOPE_INCONSISTENT is raised;
//  * D5 not computable for an American quote -> U3 GRID_UNSTABLE (stability cannot be verified);
//  * D9 not computable / NaN -> W5 LOW_VEGA;
//  * D1 not computable -> reported null and U1 not raised.
// The D7 spread is taken over ALL detected brackets (only the first 8 are listed).

namespace qtlab {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Model m(sigma): the style's price at the quote's grid size; NaN on any model failure.
struct Model {
    ExerciseStyle style;
    OptionType type;
    double spot, strike, expiry, rate, dividend;
    int steps;

    double operator()(double sigma) const {
        return price_at(sigma, steps);
    }
    double price_at(double sigma, int n) const {
        try {
            double v;
            if (style == ExerciseStyle::American) {
                v = american_crr_price(type, spot, strike, expiry, rate, dividend, sigma, n, nullptr);
            } else {
                v = bsm_evaluate(type, spot, strike, expiry, rate, dividend, sigma).price;
            }
            return std::isfinite(v) ? v : kNaN;
        } catch (const std::exception&) {
            return kNaN;
        }
    }
};

ImpliedVolResult safe_implied_vol(ExerciseStyle style, OptionType type, double spot, double strike,
                                  double expiry, double rate, double dividend, double price,
                                  int steps, bool* threw) {
    *threw = false;
    try {
        return implied_vol(style, type, spot, strike, expiry, rate, dividend, price, steps);
    } catch (const std::exception&) {
        *threw = true;
        ImpliedVolResult r;
        r.iv = kNaN;
        r.reason = IvReason::NumericalFailure;
        r.iterations = 0;
        r.residual = kNaN;
        r.sigma_lo = r.sigma_hi = r.lower_bound = r.upper_bound = kNaN;
        r.intrinsic = kNaN;
        r.steps_effective = 0;
        return r;
    }
}

// Shortest round-trip decimal form (identical algorithm to bsm_cli's json_number).
std::string json_number(double value) {
    if (!std::isfinite(value)) return "null";
    char buf[64];
    int precision = 1;
    for (; precision <= 17; ++precision) {
        std::snprintf(buf, sizeof(buf), "%.*g", precision, value);
        if (std::strtod(buf, nullptr) == value) break;
    }
    const double mag = std::fabs(value);
    if (std::string(buf).find('e') != std::string::npos && mag >= 1e-4 && mag < 1e16) {
        const int exp10 = static_cast<int>(std::floor(std::log10(mag)));
        for (int decimals = std::max(0, precision - 1 - exp10); decimals <= 25; ++decimals) {
            std::snprintf(buf, sizeof(buf), "%.*f", decimals, value);
            if (std::strtod(buf, nullptr) == value) break;
        }
    }
    std::string text(buf);
    if (text.find_first_of(".eE") == std::string::npos) text += ".0";
    return text;
}

std::string json_bool(bool v) { return v ? "true" : "false"; }

}  // namespace

IvDiagnostics implied_vol_diagnostics(ExerciseStyle style, OptionType type, double spot,
                                      double strike, double expiry, double rate, double dividend,
                                      double market_price, int steps,
                                      const ImpliedVolResult& legacy) {
    if (!std::isfinite(spot) || !std::isfinite(strike) || !std::isfinite(expiry) ||
        !std::isfinite(rate) || !std::isfinite(dividend)) {
        throw std::invalid_argument("inputs must be finite numbers");
    }
    if (spot <= 0.0) throw std::invalid_argument("spot must be > 0");
    if (strike <= 0.0) throw std::invalid_argument("strike must be > 0");
    if (expiry < 0.0) throw std::invalid_argument("expiry must be >= 0");
    if (steps < kMinSteps || steps > kMaxSteps) {
        throw std::invalid_argument("steps must be between " + std::to_string(kMinSteps) + " and " +
                                    std::to_string(kMaxSteps));
    }

    IvDiagnostics d;
    d.american = (style == ExerciseStyle::American);
    d.time_value = d.lower_bound_gap = d.cv_shift_at_iv = kNaN;
    d.iv_refined = d.iv_refinement_gap = d.model_gap_refined = kNaN;
    d.slopes_per_volpt[0] = d.slopes_per_volpt[1] = d.slopes_per_volpt[2] = kNaN;
    d.slope_min = d.slope_max = d.scan_roots_spread = d.fd_vega_at_iv = kNaN;
    d.iv_interval.iv_minus = d.iv_interval.iv_plus = kNaN;

    if (legacy.reason != IvReason::Ok) {
        d.applicable = false;
        d.identifiability = "not_applicable";
        return d;  // all D1-D9 null
    }
    d.applicable = true;

    const double iv = legacy.iv;
    const Model model{style, type, spot, strike, expiry, rate, dividend, steps};

    // ---- D1 / D3 (American only): raw roots at the legacy IV. ----
    if (d.american) {
        try {
            const AmericanRaw raw = american_crr_raw(type, spot, strike, expiry, rate, dividend, iv, steps);
            d.has_exercise_region = true;
            d.raw_a_n_is_intrinsic = (raw.a_n == raw.intrinsic);
            d.raw_a_n1_is_intrinsic = (raw.a_n1 == raw.intrinsic);
            d.exercise_region_at_iv = d.raw_a_n_is_intrinsic && d.raw_a_n1_is_intrinsic;
            const double bsm = bsm_evaluate(type, spot, strike, expiry, rate, dividend, iv).price;
            d.cv_shift_at_iv = bsm - 0.5 * (raw.e_n + raw.e_n1);
        } catch (const std::exception&) {
            d.has_exercise_region = false;
            d.cv_shift_at_iv = kNaN;
        }
    }

    // ---- D2 ----
    d.time_value = market_price - legacy.intrinsic;
    d.lower_bound_gap = market_price - legacy.lower_bound;

    // ---- D4 / D5 (American only): refinement on the same quote. ----
    bool refined_comparable = false;
    if (d.american) {
        const int n_r = (steps == kMaxSteps) ? kMaxSteps / 2 : std::min(2 * steps, kMaxSteps);
        d.iv_refined_steps = n_r;
        bool threw = false;
        const ImpliedVolResult ref = safe_implied_vol(style, type, spot, strike, expiry, rate,
                                                      dividend, market_price, n_r, &threw);
        d.iv_refined_reason = to_string(ref.reason);
        if (ref.reason == IvReason::Ok) {
            d.iv_refined = ref.iv;
            d.iv_refinement_gap = std::fabs(ref.iv - iv);
            refined_comparable = true;
        }
        const Model refined_model{style, type, spot, strike, expiry, rate, dividend, n_r};
        const double p_r = refined_model(iv);
        d.model_gap_refined = std::isfinite(p_r) ? std::fabs(p_r - market_price) : kNaN;
    }

    // ---- D6: central FD slopes per 0.01 vol, h clipped to <= iv/2. ----
    {
        const double hs[3] = {1e-4, 1e-3, 1e-2};
        double lo = std::numeric_limits<double>::infinity();
        double hi = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < 3; ++i) {
            const double h = std::min(hs[i], iv / 2.0);
            const double up = model(iv + h);
            const double dn = model(iv - h);
            const double s = 0.01 * (up - dn) / (2.0 * h);
            d.slopes_per_volpt[i] = std::isfinite(s) ? s : kNaN;
            if (std::isfinite(s)) {
                lo = std::min(lo, s);
                hi = std::max(hi, s);
            }
        }
        d.slope_min = std::isfinite(lo) ? lo : kNaN;
        d.slope_max = std::isfinite(hi) ? hi : kNaN;
        // non-computable slopes stay NaN and are caught by W3 in the classification
    }

    // ---- D7: 128-point log-spaced scan over the legacy final bracket. ----
    {
        const double lo = legacy.sigma_lo;
        const double hi = legacy.sigma_hi;
        const double ratio = hi / lo;
        bool have_prev = false;
        double prev_s = 0.0, prev_f = 0.0;
        double mid_min = std::numeric_limits<double>::infinity();
        double mid_max = -std::numeric_limits<double>::infinity();
        auto add_bracket = [&](double a, double b) {
            ++d.scan_sign_changes;
            if (static_cast<int>(d.scan_root_brackets.size()) < kIvScanMaxBrackets) {
                d.scan_root_brackets.emplace_back(a, b);
            }
            const double mid = 0.5 * (a + b);
            mid_min = std::min(mid_min, mid);
            mid_max = std::max(mid_max, mid);
        };
        for (int k = 0; k < kIvScanPoints; ++k) {
            double s;
            if (k == 0) {
                s = lo;
            } else if (k == kIvScanPoints - 1) {
                s = hi;
            } else {
                s = lo * std::pow(ratio, static_cast<double>(k) / static_cast<double>(kIvScanPoints - 1));
            }
            const double m = model(s);
            if (!std::isfinite(m)) {
                have_prev = false;
                continue;
            }
            const double f = m - market_price;
            if (f == 0.0) {
                add_bracket(s, s);  // an exact zero is its own root
                have_prev = false;
                continue;
            }
            if (have_prev && ((prev_f < 0.0) != (f < 0.0))) add_bracket(prev_s, s);
            have_prev = true;
            prev_s = s;
            prev_f = f;
        }
        d.scan_roots_spread = (d.scan_sign_changes > 0) ? (mid_max - mid_min) : 0.0;
    }

    // ---- D8: iv_interval at P -/+ delta. ----
    {
        d.iv_interval.delta = kIvQuoteDelta;
        bool threw = false;
        const ImpliedVolResult lo_r = safe_implied_vol(style, type, spot, strike, expiry, rate, dividend,
                                                       market_price - kIvQuoteDelta, steps, &threw);
        const ImpliedVolResult hi_r = safe_implied_vol(style, type, spot, strike, expiry, rate, dividend,
                                                       market_price + kIvQuoteDelta, steps, &threw);
        d.iv_interval.reason_minus = lo_r.reason;
        d.iv_interval.reason_plus = hi_r.reason;
        d.iv_interval.iv_minus = (lo_r.reason == IvReason::Ok) ? lo_r.iv : kNaN;
        d.iv_interval.iv_plus = (hi_r.reason == IvReason::Ok) ? hi_r.iv : kNaN;
    }

    // ---- D9 ----
    if (d.american) {
        try {
            d.fd_vega_at_iv = american_crr_evaluate(type, spot, strike, expiry, rate, dividend, iv, steps).vega;
        } catch (const std::exception&) {
            d.fd_vega_at_iv = kNaN;
        }
    } else {
        try {
            d.fd_vega_at_iv = bsm_evaluate(type, spot, strike, expiry, rate, dividend, iv).vega;
        } catch (const std::exception&) {
            d.fd_vega_at_iv = kNaN;
        }
    }
    if (!std::isfinite(d.fd_vega_at_iv)) d.fd_vega_at_iv = kNaN;

    // ---- Section 4.2 classification (frozen). ----
    const bool u1 = d.american && d.has_exercise_region && d.exercise_region_at_iv;
    const bool u2 = d.scan_sign_changes >= 3 && d.scan_roots_spread > kIvSpreadThreshold;
    const bool u3 = d.american && (!refined_comparable || !(d.iv_refinement_gap <= kIvGridUnstableGap) ||
                                   !std::isfinite(d.model_gap_refined));
    const bool u4 = d.american && std::isfinite(d.model_gap_refined) &&
                    d.lower_bound_gap <= kIvNoiseFactor * d.model_gap_refined;
    const bool w1 = d.american && refined_comparable && d.iv_refinement_gap > kIvGridSensitiveGap;
    const bool w2 = d.scan_sign_changes >= 3 && d.scan_roots_spread <= kIvSpreadThreshold;
    const bool slopes_ok = std::isfinite(d.slopes_per_volpt[0]) && std::isfinite(d.slopes_per_volpt[1]) &&
                           std::isfinite(d.slopes_per_volpt[2]);
    const bool w3 = !slopes_ok || d.slope_min <= 0.0 || d.slope_max > 2.0 * d.slope_min;
    const bool w4 = d.iv_interval.reason_minus != IvReason::Ok || d.iv_interval.reason_plus != IvReason::Ok ||
                    std::fabs(d.iv_interval.iv_plus - d.iv_interval.iv_minus) > kIvQuoteSensitiveWidth;
    const bool w5 = !std::isfinite(d.fd_vega_at_iv) || d.fd_vega_at_iv < kIvVegaFloorRel * spot;
    const bool w6 = d.american && steps == kMaxSteps;

    struct Flag {
        bool on;
        const char* name;
    };
    const Flag flags[] = {{u1, "EXERCISE_REGION"}, {u2, "MULTIPLE_ROOTS"},    {u3, "GRID_UNSTABLE"},
                          {u4, "SIGNAL_BELOW_NOISE"}, {w1, "GRID_SENSITIVE"}, {w2, "NEARBY_ROOTS"},
                          {w3, "SLOPE_INCONSISTENT"}, {w4, "QUOTE_SENSITIVE"}, {w5, "LOW_VEGA"},
                          {w6, "REFINED_COARSER"}};
    for (const Flag& f : flags) {
        if (f.on) d.flags.emplace_back(f.name);
    }
    if (u1 || u2 || u3 || u4) {
        d.identifiability = "unidentified";
    } else if (w1 || w2 || w3 || w4 || w5 || w6) {
        d.identifiability = "weak";
    } else {
        d.identifiability = "reliable";
    }
    return d;
}

std::string iv_diagnostics_json(const IvDiagnostics& d) {
    std::string s;
    s.reserve(1024);
    s += "{\"version\":\"";
    s += kIvDiagnosticsVersion;
    s += "\",\"identifiability\":\"" + d.identifiability + "\",\"flags\":[";
    for (std::size_t i = 0; i < d.flags.size(); ++i) {
        if (i > 0) s += ",";
        s += "\"" + d.flags[i] + "\"";
    }
    s += "]";

    if (!d.applicable) {
        s += ",\"exercise_region_at_iv\":null,\"time_value\":null,\"lower_bound_gap\":null,"
             "\"cv_shift_at_iv\":null,\"iv_refined\":null,\"iv_refined_reason\":null,"
             "\"iv_refined_steps\":null,\"iv_refinement_gap\":null,\"model_gap_refined\":null,"
             "\"slopes_per_volpt\":null,\"slope_min\":null,\"slope_max\":null,"
             "\"scan_sign_changes\":null,\"scan_root_brackets\":null,\"scan_roots_spread\":null,"
             "\"iv_interval\":null,\"fd_vega_at_iv\":null}";
        return s;
    }

    s += ",\"exercise_region_at_iv\":";
    s += (d.american && d.has_exercise_region) ? json_bool(d.exercise_region_at_iv) : "null";
    s += ",\"time_value\":" + json_number(d.time_value);
    s += ",\"lower_bound_gap\":" + json_number(d.lower_bound_gap);
    s += ",\"cv_shift_at_iv\":" + (d.american ? json_number(d.cv_shift_at_iv) : std::string("null"));
    s += ",\"iv_refined\":" + (d.american ? json_number(d.iv_refined) : std::string("null"));
    s += ",\"iv_refined_reason\":";
    s += (d.american && !d.iv_refined_reason.empty()) ? "\"" + d.iv_refined_reason + "\"" : std::string("null");
    s += ",\"iv_refined_steps\":";
    s += (d.american && d.iv_refined_steps > 0) ? std::to_string(d.iv_refined_steps) : std::string("null");
    s += ",\"iv_refinement_gap\":" + (d.american ? json_number(d.iv_refinement_gap) : std::string("null"));
    s += ",\"model_gap_refined\":" + (d.american ? json_number(d.model_gap_refined) : std::string("null"));
    s += ",\"slopes_per_volpt\":{\"h_1e-4\":" + json_number(d.slopes_per_volpt[0]) +
         ",\"h_1e-3\":" + json_number(d.slopes_per_volpt[1]) +
         ",\"h_1e-2\":" + json_number(d.slopes_per_volpt[2]) + "}";
    s += ",\"slope_min\":" + json_number(d.slope_min);
    s += ",\"slope_max\":" + json_number(d.slope_max);
    s += ",\"scan_sign_changes\":" + std::to_string(d.scan_sign_changes);
    s += ",\"scan_root_brackets\":[";
    for (std::size_t i = 0; i < d.scan_root_brackets.size(); ++i) {
        if (i > 0) s += ",";
        s += "[" + json_number(d.scan_root_brackets[i].first) + "," +
             json_number(d.scan_root_brackets[i].second) + "]";
    }
    s += "]";
    s += ",\"scan_roots_spread\":" + json_number(d.scan_roots_spread);
    s += ",\"iv_interval\":{\"delta\":" + json_number(d.iv_interval.delta) +
         ",\"iv_minus\":" + json_number(d.iv_interval.iv_minus) + ",\"reason_minus\":\"" +
         to_string(d.iv_interval.reason_minus) + "\",\"iv_plus\":" + json_number(d.iv_interval.iv_plus) +
         ",\"reason_plus\":\"" + to_string(d.iv_interval.reason_plus) + "\"}";
    s += ",\"fd_vega_at_iv\":" + json_number(d.fd_vega_at_iv);
    s += "}";
    return s;
}

}  // namespace qtlab
