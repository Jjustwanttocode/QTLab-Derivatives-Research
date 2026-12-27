// Tests for the Brent implied-volatility solver (docs/m2a_spec.md section 2): per-code rejection
// vectors for both exercise styles, bracket constants, the 640-point round-trip grids of section 2.6
// and the European >= American IV ordering invariant.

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
#include "qtlab/implied_vol.hpp"

using qtlab::ExerciseStyle;
using qtlab::ImpliedVolResult;
using qtlab::IvReason;
using qtlab::OptionType;
using qtlab::american_crr_evaluate;
using qtlab::american_crr_price;
using qtlab::bsm_evaluate;
using qtlab::implied_vol;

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

#define CHECK_MSG(cond, msg)                                       \
    do {                                                           \
        ++g_checks;                                                \
        if (!(cond)) {                                             \
            std::ostringstream os_;                                \
            os_.precision(17);                                     \
            os_ << #cond << " :: " << msg;                         \
            report_failure(__FILE__, __LINE__, os_.str());         \
        }                                                          \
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
const double kInf = std::numeric_limits<double>::infinity();
const double kT7 = 7.0 / 365.0;
const double kT30 = 30.0 / 365.0;
const double kT45 = 45.0 / 365.0;

const ExerciseStyle kStyles[2] = {ExerciseStyle::European, ExerciseStyle::American};

double model_price(ExerciseStyle st, OptionType t, double S, double K, double T, double r, double q,
                   double sigma, int steps = 500) {
    if (st == ExerciseStyle::European) return bsm_evaluate(t, S, K, T, r, q, sigma).price;
    return american_crr_price(t, S, K, T, r, q, sigma, steps);
}

ImpliedVolResult iv(ExerciseStyle st, OptionType t, double S, double K, double T, double r, double q,
                    double P, int steps = 500) {
    return implied_vol(st, t, S, K, T, r, q, P, steps);
}

std::string style_name(ExerciseStyle st) { return st == ExerciseStyle::European ? "european" : "american"; }

// ---------------------------------------------------------------------------
// Section 2.3: one vector per reason code 1-10, both styles.
// ---------------------------------------------------------------------------
void expect_rejected(const ImpliedVolResult& r, IvReason reason, const std::string& label) {
    CHECK_MSG(r.reason == reason, label << ": got " << qtlab::to_string(r.reason) << " expected "
                                         << qtlab::to_string(reason));
    CHECK_MSG(std::isnan(r.iv), label << ": iv must be NaN on rejection");
    CHECK_MSG(std::isnan(r.residual), label << ": residual must be NaN on rejection");
}

void test_rejection_codes() {
    for (ExerciseStyle st : kStyles) {
        const std::string n = style_name(st);
        // 1 NONFINITE_PRICE
        for (double p : {kNaN, kInf, -kInf}) {
            const ImpliedVolResult r = iv(st, OptionType::Call, 100, 100, 1, 0.05, 0.0, p);
            expect_rejected(r, IvReason::NonfinitePrice, n + " nonfinite");
            CHECK(r.iterations == 0);
            CHECK(std::isnan(r.sigma_lo) && std::isnan(r.sigma_hi));
        }
        // 2 NONPOSITIVE_PRICE
        for (double p : {0.0, -1.0, -0.0}) {
            expect_rejected(iv(st, OptionType::Put, 100, 100, 1, 0.05, 0.0, p), IvReason::NonpositivePrice,
                            n + " nonpositive");
        }
        // 3 EXPIRED (T == 0): bounds NaN, intrinsic reported, takes precedence over bounds.
        {
            const ImpliedVolResult r = iv(st, OptionType::Call, 110, 100, 0.0, 0.05, 0.0, 10.5);
            expect_rejected(r, IvReason::Expired, n + " expired");
            CHECK(std::isnan(r.lower_bound) && std::isnan(r.upper_bound));
            CHECK(r.intrinsic == 10.0);
            CHECK(r.iterations == 0);
        }
        // 4 SUB_INTRINSIC (American only); the European model has no such rule.
        if (st == ExerciseStyle::American) {
            const ImpliedVolResult r = iv(st, OptionType::Put, 90, 100, 1, 0.05, 0.0, 9.99);
            expect_rejected(r, IvReason::SubIntrinsic, "american sub-intrinsic");
            CHECK(r.intrinsic == 10.0);
        } else {
            // 9.99 is above the European put lower bound K e^{-rT} - S = 5.12 => solvable, not rejected
            const ImpliedVolResult r = iv(st, OptionType::Put, 90, 100, 1, 0.05, 0.0, 9.99);
            CHECK(r.reason == IvReason::Ok);
        }
        // 5 BELOW_LOWER_BOUND / 6 AT_LOWER_BOUND (call with q > 0: LB = 2.8969 at sigma = 0)
        {
            const double lb = (st == ExerciseStyle::European)
                                  ? bsm_evaluate(OptionType::Call, 100, 100, 1, 0.05, 0.02, 0.0).price
                                  : american_crr_evaluate(OptionType::Call, 100, 100, 1, 0.05, 0.02, 0.0).price;
            CHECK_NEAR(lb, 2.896924880604118, 1e-12);
            const ImpliedVolResult below = iv(st, OptionType::Call, 100, 100, 1, 0.05, 0.02, 1.0);
            expect_rejected(below, IvReason::BelowLowerBound, n + " below LB");
            CHECK_NEAR(below.lower_bound, lb, 1e-15);
            CHECK(below.upper_bound > below.lower_bound);
            expect_rejected(iv(st, OptionType::Call, 100, 100, 1, 0.05, 0.02, lb - 0.011),
                            IvReason::BelowLowerBound, n + " below LB -0.011");
            expect_rejected(iv(st, OptionType::Call, 100, 100, 1, 0.05, 0.02, lb), IvReason::AtLowerBound,
                            n + " at LB exact");
            expect_rejected(iv(st, OptionType::Call, 100, 100, 1, 0.05, 0.02, lb + 5e-11), IvReason::AtLowerBound,
                            n + " at LB + 0.5 tol");
            expect_rejected(iv(st, OptionType::Call, 100, 100, 1, 0.05, 0.02, lb - 5e-11), IvReason::AtLowerBound,
                            n + " at LB - 0.5 tol");
            // just outside the tolerance band => no longer AT_LOWER_BOUND
            CHECK(iv(st, OptionType::Call, 100, 100, 1, 0.05, 0.02, lb + 1e-9).reason != IvReason::AtLowerBound);
        }
        // 7 ABOVE_UPPER_BOUND / 8 AT_UPPER_BOUND (call, q = 0: UB = S = 100)
        {
            const ImpliedVolResult above = iv(st, OptionType::Call, 100, 100, 1, 0.05, 0.0, 100.01);
            expect_rejected(above, IvReason::AboveUpperBound, n + " above UB");
            CHECK_NEAR(above.upper_bound, 100.0, 1e-12);
            expect_rejected(iv(st, OptionType::Call, 100, 100, 1, 0.05, 0.0, 100.0), IvReason::AtUpperBound,
                            n + " at UB");
            expect_rejected(iv(st, OptionType::Call, 100, 100, 1, 0.05, 0.0, 100.0 - 5e-11),
                            IvReason::AtUpperBound, n + " at UB - 0.5 tol");
            // put upper bound: European K e^{-rT}; American K * max(1, e^{-rT}) = K
            const double put_ub = (st == ExerciseStyle::European) ? 100.0 * std::exp(-0.05) : 100.0;
            const ImpliedVolResult pu = iv(st, OptionType::Put, 100, 100, 1, 0.05, 0.0, put_ub + 0.01);
            expect_rejected(pu, IvReason::AboveUpperBound, n + " put above UB");
            CHECK_NEAR(pu.upper_bound, put_ub, 1e-12);
        }
        // 9 BELOW_SIGMA_FLOOR: ATM call r = q = 0, model(1e-4) = 0.00399 > 0.001 > LB = 0
        {
            const ImpliedVolResult r = iv(st, OptionType::Call, 100, 100, 1, 0.0, 0.0, 0.001);
            expect_rejected(r, IvReason::BelowSigmaFloor, n + " below sigma floor");
            CHECK(r.sigma_lo == 1e-4);
            CHECK(std::isnan(r.sigma_hi));
            CHECK(r.iterations == 0);
        }
        // 10 ABOVE_SIGMA_CAP: BSM(sigma = 25) for the 7-day ATM call ~ 91.6 > model(20) ~ 83.4, < UB = 100
        {
            const double p25 = bsm_evaluate(OptionType::Call, 100, 100, kT7, 0.0, 0.0, 25.0).price;
            const double p20 = bsm_evaluate(OptionType::Call, 100, 100, kT7, 0.0, 0.0, 20.0).price;
            CHECK(p25 > 91.0 && p25 < 92.0 && p20 > 83.0 && p20 < 84.0);
            const ImpliedVolResult r = iv(st, OptionType::Call, 100, 100, kT7, 0.0, 0.0, p25);
            expect_rejected(r, IvReason::AboveSigmaCap, n + " above sigma cap");
            CHECK(r.sigma_hi == 20.0);
            CHECK(r.sigma_lo == 1e-4);
        }
    }
    // Precedence: price rules fire before the expiry rule, expiry before bound rules.
    CHECK(iv(ExerciseStyle::European, OptionType::Call, 100, 100, 0.0, 0.05, 0, kNaN).reason == IvReason::NonfinitePrice);
    CHECK(iv(ExerciseStyle::European, OptionType::Call, 100, 100, 0.0, 0.05, 0, -1).reason == IvReason::NonpositivePrice);
    CHECK(iv(ExerciseStyle::American, OptionType::Call, 100, 100, 0.0, 0.05, 0, 1e9).reason == IvReason::Expired);

    // A European IV for an American-style quote can be ABOVE_UPPER_BOUND (naive-European failure mode).
    {
        const ImpliedVolResult e = iv(ExerciseStyle::European, OptionType::Put, 4, 100, 1, 0.05, 0.0, 96.5);
        CHECK(e.reason == IvReason::AboveUpperBound);
        CHECK_NEAR(e.upper_bound, 100.0 * std::exp(-0.05), 1e-12);
        const ImpliedVolResult a = iv(ExerciseStyle::American, OptionType::Put, 4, 100, 1, 0.05, 0.0, 96.5);
        CHECK(a.reason != IvReason::AboveUpperBound && a.reason != IvReason::Expired);
        if (a.reason == IvReason::Ok) {
            CHECK(std::fabs(american_crr_price(OptionType::Put, 4, 100, 1, 0.05, 0.0, a.iv) - 96.5) <= 1e-8);
        }
    }

    // to_string covers every enum value with the exact section 2.3 strings.
    CHECK(std::strcmp(qtlab::to_string(IvReason::Ok), "OK") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::NonfinitePrice), "NONFINITE_PRICE") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::NonpositivePrice), "NONPOSITIVE_PRICE") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::Expired), "EXPIRED") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::SubIntrinsic), "SUB_INTRINSIC") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::BelowLowerBound), "BELOW_LOWER_BOUND") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::AtLowerBound), "AT_LOWER_BOUND") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::AboveUpperBound), "ABOVE_UPPER_BOUND") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::AtUpperBound), "AT_UPPER_BOUND") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::BelowSigmaFloor), "BELOW_SIGMA_FLOOR") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::AboveSigmaCap), "ABOVE_SIGMA_CAP") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::NoConvergence), "NO_CONVERGENCE") == 0);
    CHECK(std::strcmp(qtlab::to_string(IvReason::NumericalFailure), "NUMERICAL_FAILURE") == 0);
}

// ---------------------------------------------------------------------------
// Brackets, constants, determinism, validation.
// ---------------------------------------------------------------------------
void test_brackets_and_validation() {
    // American V1 round trip: bracket and bounds follow section 2.4 / 2.2.
    {
        const ImpliedVolResult r =
            iv(ExerciseStyle::American, OptionType::Put, 100, 100, 1, 0.05, 0.0, 6.091294261529497);
        CHECK(r.reason == IvReason::Ok);
        CHECK_NEAR(r.iv, 0.2, 1e-7);
        CHECK(r.iterations > 0 && r.iterations <= 100);
        CHECK(std::fabs(r.residual) <= 1e-10);
        CHECK(r.sigma_lo == std::max(1e-4, 2.0 * (1.0 + 1e-9) * 0.05 * std::sqrt(1.0 / 500.0)));
        CHECK(r.sigma_hi == 5.0);
        CHECK(r.lower_bound == 0.0);
        CHECK_NEAR(r.upper_bound, 100.0, 1e-12);
        CHECK(r.intrinsic == 0.0);
        CHECK(r.steps_effective == 500);
        CHECK(r.warnings.empty());
    }
    // European: sigma_lo = 1e-4, no lattice.
    {
        const double p = bsm_evaluate(OptionType::Call, 100, 100, 1, 0.05, 0.0, 0.2).price;
        const ImpliedVolResult r = iv(ExerciseStyle::European, OptionType::Call, 100, 100, 1, 0.05, 0.0, p);
        CHECK(r.reason == IvReason::Ok);
        CHECK_NEAR(r.iv, 0.2, 1e-9);
        CHECK(r.sigma_lo == 1e-4 && r.sigma_hi == 5.0);
        CHECK(r.steps_effective == 0);
        CHECK_NEAR(r.lower_bound, std::max(0.0, 100.0 - 100.0 * std::exp(-0.05)), 1e-12);
        CHECK_NEAR(r.upper_bound, 100.0, 1e-12);
    }
    // sigma_hi doubling: 5 -> 10 -> 20.
    for (ExerciseStyle st : kStyles) {
        const double p7 = bsm_evaluate(OptionType::Call, 100, 100, kT7, 0.0, 0.0, 7.0).price;
        const ImpliedVolResult a = iv(st, OptionType::Call, 100, 100, kT7, 0.0, 0.0, p7);
        CHECK(a.reason == IvReason::Ok && a.sigma_hi == 10.0);
        CHECK_NEAR(a.iv, 7.0, 1e-7);
        const double p12 = bsm_evaluate(OptionType::Call, 100, 100, kT7, 0.0, 0.0, 12.0).price;
        const ImpliedVolResult b = iv(st, OptionType::Call, 100, 100, kT7, 0.0, 0.0, p12);
        CHECK(b.reason == IvReason::Ok && b.sigma_hi == 20.0);
        CHECK_NEAR(b.iv, 12.0, 1e-7);
    }
    // Steps: American honours the requested N (and its stability raise); European ignores it.
    {
        const double p = american_crr_price(OptionType::Put, 100, 100, kT30, 0.05, 0.03, 0.25, 200);
        const ImpliedVolResult r = iv(ExerciseStyle::American, OptionType::Put, 100, 100, kT30, 0.05, 0.03, p, 200);
        CHECK(r.reason == IvReason::Ok && r.steps_effective == 200);
        CHECK_NEAR(r.iv, 0.25, 1e-7);
    }
    // Determinism (bitwise).
    {
        const ImpliedVolResult a = iv(ExerciseStyle::American, OptionType::Put, 100, 100, kT45, 0.05, 0.02, 2.5);
        const ImpliedVolResult b = iv(ExerciseStyle::American, OptionType::Put, 100, 100, kT45, 0.05, 0.02, 2.5);
        CHECK(a.reason == IvReason::Ok);
        CHECK(std::memcmp(&a.iv, &b.iv, sizeof(double)) == 0);
        CHECK(std::memcmp(&a.residual, &b.residual, sizeof(double)) == 0);
        CHECK(a.iterations == b.iterations);
    }
    // Argument validation throws; the market price never does.
    CHECK_THROWS_INVALID(iv(ExerciseStyle::European, OptionType::Call, 0, 100, 1, 0.05, 0, 5));
    CHECK_THROWS_INVALID(iv(ExerciseStyle::European, OptionType::Call, 100, -1, 1, 0.05, 0, 5));
    CHECK_THROWS_INVALID(iv(ExerciseStyle::European, OptionType::Call, 100, 100, -1, 0.05, 0, 5));
    CHECK_THROWS_INVALID(iv(ExerciseStyle::European, OptionType::Call, kNaN, 100, 1, 0.05, 0, 5));
    CHECK_THROWS_INVALID(iv(ExerciseStyle::European, OptionType::Call, 100, 100, kInf, 0.05, 0, 5));
    CHECK_THROWS_INVALID(iv(ExerciseStyle::American, OptionType::Call, 100, 100, 1, kNaN, 0, 5));
    CHECK_THROWS_INVALID(iv(ExerciseStyle::American, OptionType::Call, 100, 100, 1, 0.05, kInf, 5));
    CHECK_THROWS_INVALID(iv(ExerciseStyle::American, OptionType::Call, 100, 100, 1, 0.05, 0, 5, 1));
    CHECK_THROWS_INVALID(iv(ExerciseStyle::American, OptionType::Call, 100, 100, 1, 0.05, 0, 5, 20001));
    // American lattice cannot be stable: |r-q| huge => sigma_lo above cap or lattice failure, never a crash.
    {
        bool ok = true;
        try {
            const ImpliedVolResult r = iv(ExerciseStyle::American, OptionType::Call, 100, 100, 1, 5.0, 0.0, 50.0);
            ok = (r.reason != IvReason::Ok) || std::fabs(r.residual) <= 1e-8;
        } catch (...) {
            ok = false;
        }
        CHECK(ok);
    }
}

// ---------------------------------------------------------------------------
// Section 2.6: 640-point round-trip grids (per style) and Euro >= Amer IV ordering.
// ---------------------------------------------------------------------------
struct GridStats {
    int points = 0, identifiable = 0, non_identifiable = 0;
    int ok_ident = 0, nonident_ok = 0, nonident_floor = 0, nonident_at_lb = 0, nonident_other = 0;
    double worst_sigma_err = 0.0, worst_residual = 0.0;
    int max_iter = 0;
};

void test_round_trip_grid() {
    const double Ks[] = {80, 95, 100, 105, 120};
    const double Ts[] = {7.0 / 365.0, 30.0 / 365.0, 45.0 / 365.0, 1.0};
    const double rqs[][2] = {{0.05, 0.0}, {0.05, 0.04}, {0.0, 0.0}, {0.02, 0.08}};
    const double sigmas[] = {0.10, 0.25, 0.60, 1.20};
    const double S = 100.0;

    for (ExerciseStyle st : kStyles) {
        GridStats g;
        for (OptionType t : {OptionType::Call, OptionType::Put}) {
            for (double K : Ks) {
                for (double T : Ts) {
                    for (const auto& rq : rqs) {
                        for (double sigma : sigmas) {
                            ++g.points;
                            const double r = rq[0], q = rq[1];
                            const double P = model_price(st, t, S, K, T, r, q, sigma);
                            double vega;
                            if (st == ExerciseStyle::European) {
                                vega = bsm_evaluate(t, S, K, T, r, q, sigma).vega;
                            } else {
                                vega = american_crr_evaluate(t, S, K, T, r, q, sigma, 500).vega;
                            }
                            const bool identifiable = vega >= 1e-5 * S;
                            const ImpliedVolResult res = iv(st, t, S, K, T, r, q, P);
                            const double sigma_tol = (st == ExerciseStyle::European) ? 1e-8 : 1e-7;
                            std::ostringstream label;
                            label << style_name(st) << (t == OptionType::Call ? " call" : " put") << " K=" << K
                                  << " T=" << T << " r=" << r << " q=" << q << " sigma=" << sigma << " P=" << P
                                  << " -> " << qtlab::to_string(res.reason) << " iv=" << res.iv;
                            if (identifiable) {
                                ++g.identifiable;
                                CHECK_MSG(res.reason == IvReason::Ok, label.str());
                                if (res.reason == IvReason::Ok) {
                                    ++g.ok_ident;
                                    const double err = std::fabs(res.iv - sigma);
                                    const double resid = std::fabs(model_price(st, t, S, K, T, r, q, res.iv) - P);
                                    g.worst_sigma_err = std::max(g.worst_sigma_err, err);
                                    g.worst_residual = std::max(g.worst_residual, resid);
                                    g.max_iter = std::max(g.max_iter, res.iterations);
                                    CHECK_MSG(err <= sigma_tol, label.str() << " sigma err " << err);
                                    CHECK_MSG(resid <= 1e-10 * S, label.str() << " residual " << resid);
                                    CHECK_MSG(std::fabs(res.residual) <= 1e-10 * S, label.str());
                                    CHECK(res.iv >= res.sigma_lo && res.iv <= res.sigma_hi);
                                    CHECK(res.iterations >= 0 && res.iterations <= 100);
                                }
                            } else {
                                ++g.non_identifiable;
                                if (res.reason == IvReason::Ok) {
                                    ++g.nonident_ok;
                                    const double resid = std::fabs(model_price(st, t, S, K, T, r, q, res.iv) - P);
                                    CHECK_MSG(resid <= 1e-10 * S, label.str() << " residual " << resid);
                                } else if (res.reason == IvReason::BelowSigmaFloor) {
                                    ++g.nonident_floor;
                                } else if (res.reason == IvReason::AtLowerBound) {
                                    // zero representable time value: P <= LB + tol_b (rule 6 precedes rule 9)
                                    ++g.nonident_at_lb;
                                } else {
                                    ++g.nonident_other;
                                    CHECK_MSG(false, label.str());
                                }
                            }
                        }
                    }
                }
            }
        }
        CHECK(g.points == 640);
        // OE-10 (docs/oe10_spec.md section 7) pin of the observed section 2.6 reference counts, so any
        // drift in the non-identifiable reason mix is visible. The legacy assertions above are unchanged.
        if (st == ExerciseStyle::European) {
            CHECK(g.identifiable == 552);
            CHECK(g.non_identifiable == 88);
            CHECK(g.nonident_ok == 44);
            CHECK(g.nonident_at_lb == 44);
        } else {
            CHECK(g.identifiable == 541);
            CHECK(g.non_identifiable == 99);
            CHECK(g.nonident_ok == 57);
            CHECK(g.nonident_at_lb == 42);
        }
        CHECK(g.nonident_floor == 0);
        CHECK(g.nonident_other == 0);
        std::cout << "round-trip grid [" << style_name(st) << "]: points=" << g.points
                  << " identifiable=" << g.identifiable << " non-identifiable=" << g.non_identifiable
                  << " (ok=" << g.nonident_ok << ", below_sigma_floor=" << g.nonident_floor
                  << ", at_lower_bound=" << g.nonident_at_lb << ", other=" << g.nonident_other << ")"
                  << " worst|sigma err|=" << g.worst_sigma_err << " worst|resid|=" << g.worst_residual
                  << " max_iter=" << g.max_iter << std::endl;
    }

    // Invariant: iv_euro >= iv_amer - 1e-6 whenever both are OK on the identifiable domain
    // (on non-identifiable points with vega < 1e-5*S, P ~ 1e-10 is comparable to tol_price = 1e-10,
    // so Brent stops on the flat price plateau where sigma is unidentifiable; report transparently).
    int ident_compared = 0, ident_violations = 0;
    int nonident_compared = 0, nonident_violations = 0;
    double worst_ident_gap = -1e9;
    for (OptionType t : {OptionType::Call, OptionType::Put}) {
        for (double K : Ks) {
            for (double T : Ts) {
                for (const auto& rq : rqs) {
                    for (double sigma : sigmas) {
                        const double P = american_crr_price(t, S, K, T, rq[0], rq[1], sigma, 500);
                        const ImpliedVolResult ea = iv(ExerciseStyle::American, t, S, K, T, rq[0], rq[1], P);
                        const ImpliedVolResult ee = iv(ExerciseStyle::European, t, S, K, T, rq[0], rq[1], P);
                        if (ea.reason == IvReason::Ok && ee.reason == IvReason::Ok) {
                            const double v_am = american_crr_evaluate(t, S, K, T, rq[0], rq[1], sigma, 500).vega;
                            const double v_eu = bsm_evaluate(t, S, K, T, rq[0], rq[1], sigma).vega;
                            if (v_am >= 1e-5 * S && v_eu >= 1e-5 * S) {
                                ++ident_compared;
                                worst_ident_gap = std::max(worst_ident_gap, ea.iv - ee.iv);
                                if (!(ee.iv >= ea.iv - 1e-6)) ++ident_violations;
                            } else {
                                ++nonident_compared;
                                if (!(ee.iv >= ea.iv - 1e-6)) ++nonident_violations;
                            }
                        }
                    }
                }
            }
        }
    }
    std::cout << "iv_euro >= iv_amer - 1e-6 [identifiable]: compared=" << ident_compared
              << " violations=" << ident_violations << " worst(iv_amer-iv_euro)=" << worst_ident_gap
              << " [non-identifiable: compared=" << nonident_compared
              << " plateau-diffs=" << nonident_violations << "]" << std::endl;
    CHECK(ident_compared > 500);
    CHECK(ident_violations == 0);
    // OE-10 pin (docs/oe10_spec.md section 7): 540 identifiable pairs / 0 violations; 58 non-identifiable
    // pairs of which 6 differ on a flat price plateau (reported, deliberately not asserted to be 0).
    CHECK(ident_compared == 540);
    CHECK(nonident_compared == 58);
    CHECK(nonident_violations == 6);
}

}  // namespace

int main() {
    try {
        test_rejection_codes();
        test_brackets_and_validation();
        test_round_trip_grid();
    } catch (const std::exception& e) {
        std::cerr << "unexpected exception: " << e.what() << std::endl;
        ++g_failures;
    }
    std::cout << "test_iv: " << g_checks << " checks, " << g_failures << " failures" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
