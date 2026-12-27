// Unit tests for the American CRR pricer (docs/m2a_spec.md section 1): invariants I1-I10,
// regression vectors V1-V7, exact boundary vectors B1-B7, stability rule, validation.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qtlab/american.hpp"
#include "qtlab/bsm.hpp"

using qtlab::AmericanResult;
using qtlab::OptionType;
using qtlab::american_crr_evaluate;
using qtlab::american_crr_price;
using qtlab::bsm_evaluate;

namespace {

int g_checks = 0;
int g_failures = 0;

void report_failure(const char* file, int line, const std::string& message) {
    ++g_failures;
    std::cerr << file << ":" << line << ": FAIL: " << message << std::endl;
}

#define CHECK(cond)                                                \
    do {                                                           \
        ++g_checks;                                                \
        if (!(cond)) report_failure(__FILE__, __LINE__, #cond);    \
    } while (0)

#define CHECK_NEAR(actual, expected, tol)                                          \
    do {                                                                           \
        ++g_checks;                                                                \
        const double a_ = (actual);                                                \
        const double e_ = (expected);                                              \
        if (!(std::fabs(a_ - e_) <= (tol))) {                                      \
            std::ostringstream os_;                                                \
            os_.precision(17);                                                     \
            os_ << #actual << " = " << a_ << ", expected " << e_ << " (tol " << (tol) \
                << ")";                                                            \
            report_failure(__FILE__, __LINE__, os_.str());                         \
        }                                                                          \
    } while (0)

#define CHECK_REL(actual, expected, rel)                                           \
    do {                                                                           \
        ++g_checks;                                                                \
        const double a_ = (actual);                                                \
        const double e_ = (expected);                                              \
        if (!(std::fabs(a_ - e_) <= (rel) * std::max(std::fabs(e_), 1e-300))) {    \
            std::ostringstream os_;                                                \
            os_.precision(17);                                                     \
            os_ << #actual << " = " << a_ << ", expected " << e_ << " (rel " << (rel) \
                << ")";                                                            \
            report_failure(__FILE__, __LINE__, os_.str());                         \
        }                                                                          \
    } while (0)

#define CHECK_NAN(x)                                                               \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!std::isnan(x)) report_failure(__FILE__, __LINE__, #x " expected NaN (null)"); \
    } while (0)

#define CHECK_THROWS_INVALID(expr)                                                 \
    do {                                                                           \
        ++g_checks;                                                                \
        bool thrown_ = false;                                                      \
        try {                                                                      \
            (void)(expr);                                                          \
        } catch (const std::invalid_argument&) {                                   \
            thrown_ = true;                                                        \
        } catch (...) {                                                            \
        }                                                                          \
        if (!thrown_) report_failure(__FILE__, __LINE__, "expected invalid_argument: " #expr); \
    } while (0)

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kT30 = 0.0821917808219178;  // 30/365 as the CLI double

AmericanResult am(OptionType t, double S, double K, double T, double r, double q, double sig,
                  int n = 500) {
    return american_crr_evaluate(t, S, K, T, r, q, sig, n);
}

bool has_warning(const AmericanResult& r, const char* fragment) {
    for (const std::string& w : r.warnings) {
        if (w.find(fragment) != std::string::npos) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// I4 / I5 / I6 / I7: reference vectors (docs/m2a_spec.md section 1.10).
// ---------------------------------------------------------------------------
struct Vec {
    const char* id;
    OptionType type;
    double S, K, T, r, q, sigma;
    double price, delta, gamma, vega, crr_a, crr_e, bsm;
    double p_ref, d_ref, g_ref;
    bool early_exercise;  // vega checked against N = 3000 FD (true) or BSM (false)
};

const Vec kVectors[] = {
    {"V1", OptionType::Put, 100, 100, 1.0, 0.05, 0.0, 0.2, 6.091294261529497, -0.4110441008869169,
     0.02298537092424646, 0.3749116472606344, 6.091044596878332, 5.573276357605804,
     5.573526022256971, 6.090395354790001, -0.41105868086161457, 0.022988570290168597, true},
    {"V2", OptionType::Call, 100, 100, 1.0, 0.05, 0.0, 0.2, 10.450583572185565, 0.6368306511756191,
     0.018762017345846895, 0.3752098305590863, 10.450333907538733, 10.450333907538733,
     10.450583572185565, 10.450583572185565, 0.6368306511756191, 0.018762017345846895, false},
    {"V3", OptionType::Call, 100, 100, 1.0, 0.03, 0.07, 0.3, 10.04177550467673, 0.5067324926076561,
     0.014128583648063036, 0.37534033372888587, 10.041630414845734, 9.541477794541123,
     9.541622884372117, 10.040535776033568, 0.5067320854681976, 0.014131130940552336, true},
    {"V4", OptionType::Put, 100, 100, kT30, 0.05, 0.03, 0.25, 2.779347539179352,
     -0.4780161730099435, 0.055959249657436545, 0.1138902858316504, 2.779345116219055,
     2.7681605230947888, 2.768162946055085, 2.7791780318191055, -0.47800370533377634,
     0.05596059027007875, true},
    {"V5", OptionType::Call, 100, 95, kT30, 0.05, 0.04, 0.2, 5.61137401508138, 0.8230595247134089,
     0.044684618482357025, 0.07339904246743112, 5.611188259802605, 5.611187388809741,
     5.6113731440885175, 5.611374040399637, 0.823059543333134, 0.04468463064439924, true},
    {"V6", OptionType::Put, 100, 110, 0.5, 0.05, 0.0, 0.3, 13.389433817936427, -0.6256887277626153,
     0.020747128709840277, 0.2609449475803771, 13.389295809866201, 12.871046100671986,
     12.871184108742213, 13.388296834744203, -0.6257089091514407, 0.020750143784039426, true},
    {"V7", OptionType::Put, 40, 40, 0.5, 0.0, 0.0, 0.3, 3.3788010649291254, -0.4577649866883863,
     0.046752077173643394, 0.11220475408659157, 3.378793498376939, 3.378793498376935,
     3.378801064929121, 3.378801064929121, -0.45776498668838594, 0.04675207717364376, false},
};

void test_regression_vectors() {
    for (const Vec& v : kVectors) {
        const AmericanResult r = am(v.type, v.S, v.K, v.T, v.r, v.q, v.sigma, 500);
        CHECK_NEAR(r.price, v.price, 1e-9);
        CHECK_NEAR(r.delta, v.delta, 1e-9);
        CHECK_NEAR(r.gamma, v.gamma, 1e-9);
        CHECK_NEAR(r.vega, v.vega, 1e-9);
        CHECK_NEAR(r.crr_american_price, v.crr_a, 1e-9);
        CHECK_NEAR(r.crr_european_price, v.crr_e, 1e-9);
        CHECK_NEAR(r.bsm_european_price, v.bsm, 1e-9);
        CHECK_NEAR(r.early_exercise_premium, v.price - v.bsm, 1e-9);
        CHECK(!r.exact_boundary);
        CHECK(r.steps_effective == 500);
        CHECK(std::isnan(r.exercise_time));
        CHECK(r.warnings.empty());
        // bsm_european_price is the unchanged M1 code path
        CHECK(r.bsm_european_price == bsm_evaluate(v.type, v.S, v.K, v.T, v.r, v.q, v.sigma).price);
    }
    // V2 reproduces the M1 golden vector bitwise (price/delta/gamma) through the control variate.
    const AmericanResult v2 = am(OptionType::Call, 100, 100, 1.0, 0.05, 0.0, 0.2);
    const qtlab::BsmResult b2 = bsm_evaluate(OptionType::Call, 100, 100, 1.0, 0.05, 0.0, 0.2);
    CHECK(v2.price == b2.price);
    CHECK(v2.delta == b2.delta);
    CHECK(v2.gamma == b2.gamma);
}

void test_convergence_and_greek_anchors() {
    const int ns[4] = {100, 200, 500, 1000};
    const double tols[4] = {1e-2, 5e-3, 2e-3, 1e-3};
    for (const Vec& v : kVectors) {
        double err100 = 0.0, err1000 = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double p = american_crr_price(v.type, v.S, v.K, v.T, v.r, v.q, v.sigma, ns[i]);
            const double e = p - v.p_ref;
            CHECK(std::fabs(e) <= tols[i]);
            if (i == 0) err100 = std::fabs(e);
            if (i == 3) err1000 = std::fabs(e);
        }
        if (err100 > 1e-10) CHECK(err1000 < err100);
        const AmericanResult r = am(v.type, v.S, v.K, v.T, v.r, v.q, v.sigma, 500);
        CHECK(std::fabs(r.delta - v.d_ref) <= 1e-4);  // I6
        CHECK(std::fabs(r.gamma - v.g_ref) <= 2e-5);
    }
    // The N = 20000 anchors themselves (price only; each is ~1 s) for three representative vectors.
    for (const char* id : {"V1", "V3", "V6"}) {
        for (const Vec& v : kVectors) {
            if (std::strcmp(v.id, id) != 0) continue;
            const double p = american_crr_price(v.type, v.S, v.K, v.T, v.r, v.q, v.sigma, 20000);
            CHECK_NEAR(p, v.p_ref, 1e-9);
        }
    }
}

void test_vega_accuracy() {
    for (const Vec& v : kVectors) {
        const AmericanResult r = am(v.type, v.S, v.K, v.T, v.r, v.q, v.sigma, 500);
        if (!v.early_exercise) {
            const double vb = bsm_evaluate(v.type, v.S, v.K, v.T, v.r, v.q, v.sigma).vega;
            CHECK(std::fabs(r.vega - vb) <= 5e-4 * vb);
        } else {
            const AmericanResult ref = am(v.type, v.S, v.K, v.T, v.r, v.q, v.sigma, 3000);
            CHECK(std::fabs(r.vega - ref.vega) <= 2e-3 * ref.vega);
        }
    }
}

// ---------------------------------------------------------------------------
// I1 / I2: exact order invariants over a broad grid.
// ---------------------------------------------------------------------------
void test_order_invariants() {
    const double strikes[] = {70, 90, 100, 110, 140};
    const double expiries[] = {7.0 / 365, kT30, 0.5, 2.0};
    const double rqs[][2] = {{0.05, 0.0}, {0.05, 0.04}, {0.0, 0.0}, {0.02, 0.08}, {-0.02, 0.01}};
    const double sigmas[] = {0.1, 0.3, 0.9};
    int floor_count = 0;
    for (OptionType t : {OptionType::Call, OptionType::Put}) {
        for (double K : strikes) {
            for (double T : expiries) {
                for (const auto& rq : rqs) {
                    for (double sig : sigmas) {
                        const AmericanResult r = am(t, 100, K, T, rq[0], rq[1], sig, 200);
                        CHECK(r.crr_american_price >= r.crr_european_price);  // I1 (smoothed)
                        CHECK(r.price >= r.intrinsic);                        // I2
                        CHECK(r.price >= r.bsm_european_price);
                        CHECK(r.early_exercise_premium >= 0.0);
                        CHECK(std::isfinite(r.delta) && std::isfinite(r.gamma) && std::isfinite(r.vega));
                        if (r.intrinsic_floor_applied) {
                            ++floor_count;
                            CHECK(r.price == r.intrinsic);
                            CHECK(r.delta == (t == OptionType::Call ? 1.0 : -1.0));
                            CHECK(r.gamma == 0.0);
                        }
                    }
                }
            }
        }
    }
    // The intrinsic floor must be reachable (deep ITM American options); report if never exercised.
    std::cout << "intrinsic-floor cases in grid: " << floor_count << std::endl;
}

// ---------------------------------------------------------------------------
// I3: no-early-exercise identities (and the r < 0 caveat).
// ---------------------------------------------------------------------------
void test_no_early_exercise() {
    const double strikes[] = {60, 100, 150};
    const double expiries[] = {kT30, 1.0, 3.0};
    const double sigmas[] = {0.15, 0.4};
    // Calls: q <= 0 and r >= 0.
    const double call_rq[][2] = {{0.05, 0.0}, {0.0, 0.0}, {0.03, -0.01}};
    // Puts: r <= 0 and q >= 0.
    const double put_rq[][2] = {{0.0, 0.0}, {-0.02, 0.0}, {-0.01, 0.03}, {0.0, 0.05}};
    auto check = [&](OptionType t, double K, double T, double r, double q, double sig,
                     bool check_gamma_strict) {
        const AmericanResult a = am(t, 100, K, T, r, q, sig, 500);
        const qtlab::BsmResult b = bsm_evaluate(t, 100, K, T, r, q, sig);
        const double scale = std::max(100.0, K);
        CHECK(std::fabs(a.price - b.price) <= 1e-12 * scale);
        CHECK(std::fabs(a.delta - b.delta) <= 1e-12);
        if (check_gamma_strict) {
            CHECK(std::fabs(a.gamma - b.gamma) <= 1e-12 / 100.0);
        } else {
            // Short-dated (30/365) deep-ITM (9.4 sigma) r=q=0 put: 1 ULP of backward-induction
            // payoff rounding divided by (su2 - S)^2 ~ 0.15 yields ~2.4e-14 in Gamma.
            CHECK(std::fabs(a.gamma - b.gamma) <= 1e-13);
        }
    };
    for (double K : strikes)
        for (double T : expiries)
            for (double sig : sigmas) {
                for (const auto& rq : call_rq) check(OptionType::Call, K, T, rq[0], rq[1], sig, true);
                for (const auto& rq : put_rq) {
                    const bool deep_short_zero =
                        (rq[0] == 0.0 && rq[1] == 0.0 && K > 100.0 && T < 0.1 && sig <= 0.15);
                    check(OptionType::Put, K, T, rq[0], rq[1], sig, !deep_short_zero);
                }
            }

    // Caveat: q == 0 alone is NOT sufficient; with r < 0 early exercise of a call can be optimal.
    const AmericanResult neg = am(OptionType::Call, 100, 60, 2.0, -0.1, 0.0, 0.3, 500);
    CHECK(neg.early_exercise_premium > 1e-3);
    const AmericanResult neg_put = am(OptionType::Put, 100, 140, 2.0, 0.05, 0.0, 0.3, 500);
    CHECK(neg_put.early_exercise_premium > 1e-3);  // r > 0 put: early exercise
}

// ---------------------------------------------------------------------------
// I8: near-monotonicity in sigma on the frozen grid.
// ---------------------------------------------------------------------------
void test_sigma_near_monotonicity() {
    const double strikes[] = {90, 97.5, 100, 103, 110};
    const double expiries[] = {30.0 / 365.0, 45.0 / 365.0};
    const double rqs[][2] = {{0.05, 0.0}, {0.05, 0.02}, {0.045, 0.06}};
    int curves = 0;
    double worst = 0.0;
    for (OptionType t : {OptionType::Call, OptionType::Put}) {
        for (double K : strikes) {
            for (double T : expiries) {
                for (const auto& rq : rqs) {
                    ++curves;
                    double prev = american_crr_price(t, 100, K, T, rq[0], rq[1], 0.05);
                    for (int i = 1; i <= 115; ++i) {
                        const double sig = 0.05 + 0.01 * i;
                        const double cur = american_crr_price(t, 100, K, T, rq[0], rq[1], sig);
                        worst = std::min(worst, cur - prev);
                        CHECK(cur - prev >= -1e-5 * 100.0);
                        prev = cur;
                    }
                }
            }
        }
    }
    CHECK(curves == 60);
    std::cout << "I8 worst sigma-step decrease: " << worst << std::endl;
}

// ---------------------------------------------------------------------------
// I9: ultra-low-vol stability rule.
// ---------------------------------------------------------------------------
void test_stability_rule() {
    const AmericanResult r = am(OptionType::Call, 100, 100, 1.0, 0.05, 0.0, 0.001, 500);
    CHECK(r.steps_effective == 10000);
    CHECK(has_warning(r, "steps raised from 500 to 10000 for lattice stability"));
    CHECK(r.warnings.size() >= 1);
    const qtlab::BsmResult b = bsm_evaluate(OptionType::Call, 100, 100, 1.0, 0.05, 0.0, 0.001);
    CHECK(std::fabs(r.price - b.price) <= 1e-12 * 100.0);
    // Bumped lower evaluation uses sigma - h = 0.0005 => N_stab = 40000 > 20000, so per section 1.5
    // vega is returned as NaN (null) with a warning while the price itself succeeds.
    CHECK_NAN(r.vega);
    CHECK(has_warning(r, "vega finite difference failed"));
    // sigma = 0.0001: N_stab = 1,000,000 > 20000 => error (NumericalFailure is an invalid_argument).
    bool threw = false;
    bool numerical = false;
    try {
        (void)am(OptionType::Call, 100, 100, 1.0, 0.05, 0.0, 0.0001, 500);
    } catch (const qtlab::NumericalFailure& e) {
        threw = true;
        numerical = std::string(e.what()).find("lattice unstable") != std::string::npos;
    } catch (...) {
    }
    CHECK(threw);
    CHECK(numerical);
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 100, 1.0, 0.05, 0.0, 0.0001, 500));
    // No stability raise when r == q.
    const AmericanResult flat = am(OptionType::Put, 100, 100, 1.0, 0.03, 0.03, 0.001, 50);
    CHECK(flat.steps_effective == 50);
    CHECK(flat.warnings.empty());
}

// ---------------------------------------------------------------------------
// I10: exact boundary vectors B1-B7.
// ---------------------------------------------------------------------------
void test_boundaries() {
    {  // B1: sigma = 0, interior tau* (call).
        const AmericanResult r = am(OptionType::Call, 100, 60, 5, 0.10, 0.05, 0.0);
        const double tau = std::log(1.2) / 0.05;
        CHECK(r.exact_boundary);
        CHECK(r.steps_effective == 0);
        CHECK_NAN(r.crr_american_price);
        CHECK_NAN(r.crr_european_price);
        CHECK_REL(r.price, 100.0 / 1.2 - 60.0 / 1.44, 1e-12);
        CHECK_REL(r.price, 41.66666666666667, 1e-12);
        CHECK_REL(r.delta, 1.0 / 1.2, 1e-12);
        CHECK_REL(r.gamma, 0.05 * (1.0 / 1.2) / (100.0 * 0.05), 1e-12);
        CHECK_REL(r.gamma, 0.008333333333333335, 1e-12);
        CHECK_NAN(r.vega);
        CHECK_REL(r.exercise_time, tau, 1e-12);
        CHECK_REL(r.exercise_time, 3.6464311358790917, 1e-12);
        CHECK(has_warning(r, "American vega at sigma == 0, T > 0 is not defined as a two-sided derivative; returned as null"));
        CHECK_NEAR(r.bsm_european_price, std::max(0.0, 100 * std::exp(-0.05 * 5) - 60 * std::exp(-0.10 * 5)), 1e-12);
        CHECK(r.early_exercise_premium > 0.0);
    }
    {  // B2: sigma = 0, interior tau* (put).
        const AmericanResult r = am(OptionType::Put, 100, 181, 5, 0.05, 0.10, 0.0);
        CHECK_REL(r.price, 181.0 * 0.905 - 100.0 * 0.819025, 1e-12);
        CHECK_REL(r.price, 81.9025, 1e-12);
        CHECK_REL(r.delta, -0.819025, 1e-12);
        CHECK_REL(r.gamma, 0.0163805, 1e-12);
        CHECK_NAN(r.vega);
        CHECK_REL(r.exercise_time, 1.996406705644218, 1e-12);
        CHECK_REL(r.exercise_time, -std::log(0.905) / 0.05, 1e-12);
    }
    {  // B3: sigma = 0, optimum at T.
        const AmericanResult r = am(OptionType::Call, 100, 100, 1, 0.05, 0.02, 0.0);
        const double f = 100 * std::exp(-0.02) - 100 * std::exp(-0.05);
        CHECK_REL(r.price, f, 1e-12);
        CHECK_REL(r.price, 2.896924880604118, 1e-12);
        CHECK_REL(r.delta, std::exp(-0.02), 1e-12);
        CHECK_REL(r.delta, 0.9801986733067553, 1e-12);
        CHECK(r.gamma == 0.0);
        CHECK_NAN(r.vega);
        CHECK(r.exercise_time == 1.0);
        CHECK_NEAR(r.early_exercise_premium, 0.0, 1e-12);
    }
    {  // B4: sigma = 0, immediate exercise.
        const AmericanResult r = am(OptionType::Put, 100, 105, 1, 0.05, 0.0, 0.0);
        CHECK_REL(r.price, 5.0, 1e-12);
        CHECK(r.delta == -1.0);
        CHECK(r.gamma == 0.0);
        CHECK_NAN(r.vega);
        CHECK(r.exercise_time == 0.0);
        CHECK(r.early_exercise_premium > 0.0);
    }
    {  // B5: sigma = 0, zero-payoff kink.
        const AmericanResult r = am(OptionType::Call, 100, 100, 1, 0.0, 0.0, 0.0);
        CHECK(r.price == 0.0);
        CHECK_NAN(r.delta);
        CHECK_NAN(r.gamma);
        CHECK_NAN(r.vega);
        CHECK_NAN(r.exercise_time);
        CHECK(!r.warnings.empty());
    }
    {  // B6: T = 0 kink.
        const AmericanResult r = am(OptionType::Put, 100, 100, 0, 0.05, 0.0, 0.2);
        CHECK(r.price == 0.0);
        CHECK_NAN(r.delta);
        CHECK_NAN(r.gamma);
        CHECK(r.vega == 0.0);
        CHECK_NAN(r.exercise_time);
        CHECK(r.exact_boundary);
        CHECK(!r.warnings.empty());
    }
    {  // B7: T = 0 ITM.
        const AmericanResult r = am(OptionType::Put, 90, 100, 0, 0.05, 0.0, 0.2);
        CHECK(r.price == 10.0);
        CHECK(r.delta == -1.0);
        CHECK(r.gamma == 0.0);
        CHECK(r.vega == 0.0);
        CHECK(r.exercise_time == 0.0);
        CHECK(r.early_exercise_premium == 0.0);
        CHECK(r.steps_effective == 0);
        CHECK_NAN(r.crr_american_price);
    }
    {  // T = 0 call OTM / ITM
        const AmericanResult o = am(OptionType::Call, 90, 100, 0, 0.05, 0.0, 0.2);
        CHECK(o.price == 0.0 && o.delta == 0.0 && o.gamma == 0.0);
        CHECK_NAN(o.exercise_time);
        const AmericanResult i = am(OptionType::Call, 110, 100, 0, 0.05, 0.0, 0.2);
        CHECK(i.price == 10.0 && i.delta == 1.0 && i.gamma == 0.0 && i.exercise_time == 0.0);
    }
    {  // Precedence: T == 0 takes precedence over sigma == 0.
        const AmericanResult r = am(OptionType::Put, 90, 100, 0, 0.05, 0.0, 0.0);
        CHECK(r.price == 10.0);
        CHECK(r.vega == 0.0);  // Case A vega (not the Case B null)
        CHECK(r.exercise_time == 0.0);
    }
    {  // sigma == 0, out-of-the-money forever: price 0, delta = gamma = 0.
        const AmericanResult r = am(OptionType::Put, 100, 80, 1, 0.0, 0.0, 0.0);
        CHECK(r.price == 0.0);
        CHECK(r.delta == 0.0);
        CHECK(r.gamma == 0.0);
        CHECK_NAN(r.vega);
        CHECK_NAN(r.exercise_time);
    }
    {  // sigma == 0, immediate exercise when r == 0, q > 0.
        const AmericanResult r = am(OptionType::Call, 100, 50, 1, 0.0, 0.05, 0.0);
        CHECK(r.exercise_time == 0.0);
        CHECK(r.delta == 1.0);
        CHECK(r.gamma == 0.0);
    }
    {  // sigma == 0, tied {0, T} with r == q == 0 (equal sensitivities exp(0) == 1) => deterministic earliest t* = 0.
        const AmericanResult r = am(OptionType::Call, 110, 100, 1, 0.0, 0.0, 0.0);
        CHECK_REL(r.price, 10.0, 1e-12);
        CHECK(r.exercise_time == 0.0);
        CHECK(r.delta == 1.0);
        CHECK(r.gamma == 0.0);
        CHECK_NAN(r.vega);
    }
    {  // sigma == 0, tied {0, tau*} with q > 0 (different sensitivities exp(0) != exp(-q*tau*)) => null delta/gamma + warning.
        const double K_tie = 50.0 * std::exp(5e-8);  // tau* = 1e-6 in (0, 5), f(tau*) - f(0) ~ 1.25e-13 <= tol_k
        const AmericanResult r = am(OptionType::Call, 100, K_tie, 5, 0.10, 0.05, 0.0);
        CHECK(r.exercise_time == 0.0);
        CHECK_NAN(r.delta);
        CHECK_NAN(r.gamma);
        CHECK_NAN(r.vega);
        CHECK(has_warning(r, "optimal exercise time is not unique"));
    }
}

// ---------------------------------------------------------------------------
// I11 determinism and validation.
// ---------------------------------------------------------------------------
void test_determinism_and_validation() {
    const AmericanResult a = am(OptionType::Put, 100, 100, kT30, 0.05, 0.03, 0.25);
    const AmericanResult b = am(OptionType::Put, 100, 100, kT30, 0.05, 0.03, 0.25);
    CHECK(std::memcmp(&a.price, &b.price, sizeof(double)) == 0);
    CHECK(std::memcmp(&a.delta, &b.delta, sizeof(double)) == 0);
    CHECK(std::memcmp(&a.gamma, &b.gamma, sizeof(double)) == 0);
    CHECK(std::memcmp(&a.vega, &b.vega, sizeof(double)) == 0);
    // american_crr_price is bitwise identical to the evaluate price
    int n_eff = -1;
    const double p = american_crr_price(OptionType::Put, 100, 100, kT30, 0.05, 0.03, 0.25, 500, &n_eff);
    CHECK(std::memcmp(&p, &a.price, sizeof(double)) == 0);
    CHECK(n_eff == 500);

    CHECK_THROWS_INVALID(am(OptionType::Call, 0, 100, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(am(OptionType::Call, -1, 100, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 0, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 100, -1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 100, 1, 0.05, 0, -0.2));
    CHECK_THROWS_INVALID(am(OptionType::Call, kNaN, 100, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 100, 1, std::numeric_limits<double>::infinity(), 0, 0.2));
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 100, 1, 0.05, kNaN, 0.2));
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 100, 1, 0.05, 0, kNaN));
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 100, 1, 0.05, 0, 0.2, 1));
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 100, 1, 0.05, 0, 0.2, 20001));
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 100, 0, 0.05, 0, 0.2, 0));  // steps validated even for T == 0
    CHECK_THROWS_INVALID(am(OptionType::Call, 100, 100, 1, 0.05, 0, 0.0, -5));
    // minimum / maximum accepted steps
    const AmericanResult mn = am(OptionType::Put, 100, 100, 1, 0.05, 0, 0.2, 2);
    CHECK(mn.steps_effective == 2 && std::isfinite(mn.price) && std::isfinite(mn.gamma));
    // Overflow guard: absurd volatility / expiry => NumericalFailure, never garbage.
    bool failed = false;
    try {
        (void)am(OptionType::Call, 100, 100, 1.0, 0.05, 0.0, 1e6, 50);
    } catch (const std::invalid_argument&) {
        failed = true;
    }
    CHECK(failed);
}

// OE-10: american_crr_raw is purely additive and must agree bitwise with the frozen pricer.
void test_raw_accessor() {
    struct Case { OptionType t; double S, K, T, r, q, sig; int n; };
    const Case cases[] = {
        {OptionType::Put, 100, 100, 1.0, 0.05, 0.0, 0.2, 500},
        {OptionType::Put, 100, 108, 1.0, 0.05, 0.0, 0.10, 500},   // exercise region (A == I)
        {OptionType::Call, 100, 80, 1.0, 0.02, 0.08, 0.10, 500},
        {OptionType::Put, 100, 95, 30.0 / 365.0, 0.0, 0.03, 0.25, 200},
        {OptionType::Call, 100, 100, 0.5, 0.20, 0.0, 0.05, 100},   // stability rule raises N_eff
    };
    for (const Case& c : cases) {
        const qtlab::AmericanRaw raw =
            qtlab::american_crr_raw(c.t, c.S, c.K, c.T, c.r, c.q, c.sig, c.n);
        const AmericanResult ev = american_crr_evaluate(c.t, c.S, c.K, c.T, c.r, c.q, c.sig, c.n);
        CHECK(raw.steps_effective == ev.steps_effective);
        CHECK(0.5 * (raw.a_n + raw.a_n1) == ev.crr_american_price);
        CHECK(0.5 * (raw.e_n + raw.e_n1) == ev.crr_european_price);
        CHECK(raw.intrinsic == ev.intrinsic);
        int n_eff = 0;
        (void)american_crr_price(c.t, c.S, c.K, c.T, c.r, c.q, c.sig, c.n, &n_eff);
        CHECK(raw.steps_effective == n_eff);
    }
    CHECK_THROWS_INVALID(qtlab::american_crr_raw(OptionType::Put, 100, 100, 0.0, 0.05, 0.0, 0.2, 500));
    CHECK_THROWS_INVALID(qtlab::american_crr_raw(OptionType::Put, 100, 100, 1.0, 0.05, 0.0, 0.0, 500));
    CHECK_THROWS_INVALID(qtlab::american_crr_raw(OptionType::Put, 100, 100, 1.0, 0.05, 0.0, 0.2, 1));
}

}  // namespace

int main() {
    try {
        test_regression_vectors();
        test_convergence_and_greek_anchors();
        test_vega_accuracy();
        test_order_invariants();
        test_no_early_exercise();
        test_sigma_near_monotonicity();
        test_stability_rule();
        test_boundaries();
        test_determinism_and_validation();
        test_raw_accessor();
    } catch (const std::exception& e) {
        std::cerr << "unexpected exception: " << e.what() << std::endl;
        ++g_failures;
    }
    std::cout << "test_american: " << g_checks << " checks, " << g_failures << " failures" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
