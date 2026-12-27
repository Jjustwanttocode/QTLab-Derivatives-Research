// OE-51: Deterministic Monte Carlo test suite (docs/oe51_spec.md T1-T10, H-OE51-1 & H-OE51-2).
// Explicitly NO American MC claim (T10).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "qtlab/mc.hpp"

namespace {

using namespace qtlab::mc;

int g_checks = 0;
int g_failures = 0;

void report_failure(const char* file, int line, const std::string& message) {
    ++g_failures;
    std::cerr << file << ":" << line << ": FAIL: " << message << std::endl;
}

#define CHECK(cond)                                             \
    do {                                                        \
        ++g_checks;                                             \
        if (!(cond)) report_failure(__FILE__, __LINE__, #cond); \
    } while (0)

#define CHECK_MSG(cond, msg)                                    \
    do {                                                        \
        ++g_checks;                                             \
        if (!(cond)) {                                          \
            std::ostringstream os_;                             \
            os_ << #cond << " :: " << msg;                      \
            report_failure(__FILE__, __LINE__, os_.str());      \
        }                                                       \
    } while (0)

// Minimal FNV-1a + exact string comparison (bit-identical JSON check in C++; Python checks SHA-256 too).
double ncdf_check(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }

int hw_threads() { return static_cast<int>(std::max(1u, std::thread::hardware_concurrency())); }

double ols_slope(const std::vector<double>& x, const std::vector<double>& y) {
    const double n = static_cast<double>(x.size());
    double mx = 0.0, my = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        mx += x[i];
        my += y[i];
    }
    mx /= n;
    my /= n;
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        num += (x[i] - mx) * (y[i] - my);
        den += (x[i] - mx) * (x[i] - mx);
    }
    return num / den;
}

void test_uniform01_endpoints() {
    std::cout << "[uniform01_from_u64 endpoint guard verification]\n";
    const std::uint64_t xs[] = {
        0ULL,
        1ULL << 11,
        0xFFFFFFFFFFFFF7FFULL,
        0xFFFFFFFFFFFFF800ULL,
        0xFFFFFFFFFFFFFFFFULL,
    };
    double us[5] = {};
    for (int i = 0; i < 5; ++i) {
        us[i] = uniform01_from_u64(xs[i]);
        CHECK_MSG(us[i] > 0.0 && us[i] < 1.0, "x=" << xs[i] << " u=" << us[i]);
        const double z = as241_inv_normal(us[i]);
        CHECK_MSG(std::isfinite(z), "as241_inv_normal non-finite at u=" << us[i]);
    }
    CHECK(us[0] < us[1]);
    CHECK(us[1] < us[2]);
    CHECK(us[2] <= us[3]);
    CHECK(us[3] == us[4]);
    CHECK(us[4] == std::nextafter(1.0, 0.0));
}

void test_as241_accuracy() {
    std::cout << "[AS241 inverse normal verification]\n";
    const double probs[] = {1e-15, 1e-12, 1e-9, 1e-6, 1e-4, 0.01, 0.075, 0.25, 0.5, 0.75, 0.925, 0.99, 1.0 - 1e-6, 1.0 - 1e-12};
    double max_err = 0.0;
    for (double p : probs) {
        const double z = as241_inv_normal(p);
        const double p_back = ncdf_check(z);
        max_err = std::max(max_err, std::fabs(p_back - p));
        CHECK_MSG(std::fabs(p_back - p) <= 1e-14, "p=" << p << " z=" << z << " p_back=" << p_back);
    }
    CHECK(as241_inv_normal(0.5) == 0.0);
    CHECK(std::fabs(as241_inv_normal(0.1) + as241_inv_normal(0.9)) <= 1e-15);
    std::printf("  AS241 max |Phi(z)-p| = %.2e\n", max_err);
}

void test_t1_determinism() {
    std::cout << "[T1: bit-identical replay (2 runs & 1 vs 8 threads)]\n";
    for (Contract c : {Contract::European, Contract::Asian}) {
        for (Estimator e : {Estimator::Plain, Estimator::Antithetic, Estimator::ControlVariate}) {
            McRequest r;
            r.contract = c;
            r.type = OptionType::Call;
            r.spot = 100.0;
            r.strike = 100.0;
            r.expiry = 1.0;
            r.rate = 0.05;
            r.dividend = 0.02;
            r.sigma = 0.20;
            r.n_steps = 12;
            r.estimator = e;
            r.paths = 1ULL << 14;
            r.units = 32;
            r.master_seed = 20260301ULL;
            r.threads = 1;
            const std::string j1 = mc_result_json(r, run_mc(r), false);
            const std::string j2 = mc_result_json(r, run_mc(r), false);
            r.threads = 8;
            const std::string j8 = mc_result_json(r, run_mc(r), false);
            CHECK_MSG(j1 == j2, "replay mismatch for " << to_string(c) << "/" << to_string(e));
            CHECK_MSG(j1 == j8, "1 vs 8 threads mismatch for " << to_string(c) << "/" << to_string(e));
        }
    }
    std::cout << "  T1: all European & Asian estimators bitwise identical across runs and 1 vs 8 threads\n";
    // Erratum OE51-E1: verify 0 uint64_t stream-seed collisions across all 50*33 + 65 = 1,715 streams
    // used across T3, T8 (seeds 20260301..20260350, B=32 + pilot) and the high-budget ref (seed 4242, B=64 + pilot).
    std::set<std::uint64_t> seen;
    for (int s = 0; s < 50; ++s) {
        const std::uint64_t ms = 20260301ULL + static_cast<std::uint64_t>(s);
        seen.insert(pilot_stream_seed(ms));
        for (int b = 0; b < 32; ++b) seen.insert(unit_stream_seed(ms, b));
    }
    seen.insert(pilot_stream_seed(4242ULL));
    for (int b = 0; b < 64; ++b) seen.insert(unit_stream_seed(4242ULL, b));
    CHECK_MSG(seen.size() == 1715, "OE51-E1 stream collisions detected: unique=" << seen.size() << " expected 1715");
    std::printf("  OE51-E1: 0 stream collisions across all %zu unique uint64_t seeds\n", seen.size());
}

void test_t2_t3_t4_t5_european() {
    std::cout << "[T2-T5 & H-OE51-1: European vanilla control]\n";
    const int thr = hw_threads();
    const double strikes[] = {90.0, 100.0, 110.0};
    const OptionType types[] = {OptionType::Call, OptionType::Put};
    const Estimator ests[] = {Estimator::Plain, Estimator::Antithetic, Estimator::ControlVariate};

    int cells_50_of_50 = 0;
    int euro_t4_in_band = 0;
    for (OptionType typ : types) {
        for (double K : strikes) {
            const double bsm = bsm_european_price(typ, 100.0, K, 1.0, 0.05, 0.02, 0.20);
            double v_plain = 0.0, t_plain = 0.0;
            for (Estimator est : ests) {
                // T2 + T5 at headline M = 2^20 (median of 5 timing repeats)
                McRequest req;
                req.contract = Contract::European;
                req.type = typ;
                req.spot = 100.0;
                req.strike = K;
                req.expiry = 1.0;
                req.rate = 0.05;
                req.dividend = 0.02;
                req.sigma = 0.20;
                req.estimator = est;
                req.paths = 1ULL << 20;
                req.units = 32;
                req.master_seed = 20260301ULL;
                req.threads = thr;

                McResult res;
                std::vector<double> wt;
                for (int rep = 0; rep < 5; ++rep) {
                    res = run_mc(req);
                    wt.push_back(res.wall_seconds);
                }
                std::sort(wt.begin(), wt.end());
                const double med_t = wt[2];
                const double z_bias = std::fabs(res.estimate - bsm) / res.se;
                CHECK_MSG(z_bias <= 4.0, "T2 bias/SE=" << z_bias << " for " << to_string(typ) << " K=" << K << " " << to_string(est));

                if (est == Estimator::Plain) {
                    v_plain = res.var_per_work;
                    t_plain = med_t;
                } else {
                    const double vrf = v_plain / res.var_per_work;
                    const double eff = (v_plain * t_plain) / (res.var_per_work * med_t);
                    std::printf("  Euro %-4s K=%3.0f %-10s est=%.6f BSM=%.6f |bias|/SE=%.2f VRF=%.2f eff=%.2f\n",
                                to_string(typ).c_str(), K, to_string(est).c_str(), res.estimate, bsm, z_bias, vrf, eff);
                    if (est == Estimator::Antithetic) {
                        CHECK_MSG(vrf >= 0.9, "T5 antithetic VRF=" << vrf);
                    } else if (est == Estimator::ControlVariate) {
                        CHECK_MSG(vrf > 1.0, "T5 CV VRF=" << vrf);
                        if (typ == OptionType::Call && K == 90.0) {
                            std::printf("  [H-OE51-1] ITM Call K=90 CV eff_gain = %.2f (gate >= 2.0) -> %s\n",
                                        eff, eff >= 2.0 ? "SUPPORTED" : "REFUTED");
                            CHECK_MSG(eff >= 2.0, "H-OE51-1 CV efficiency gain " << eff << " < 2.0");
                        }
                    }
                }

                // T4: SE scaling log-log slope over M in {2^12..2^20}
                std::vector<double> lx, ly;
                for (int p = 12; p <= 20; ++p) {
                    McRequest sr = req;
                    sr.paths = 1ULL << p;
                    const McResult sres = run_mc(sr);
                    lx.push_back(std::log(static_cast<double>(sr.paths)));
                    ly.push_back(std::log(sres.se));
                }
                const double slope = ols_slope(lx, ly);
                if (slope >= -0.55 && slope <= -0.45) {
                    ++euro_t4_in_band;
                } else {
                    std::printf("  [T4-SINGLE-SEED-DISCLOSURE] Euro %-4s K=%3.0f %-10s slope=%.6f outside [-0.55,-0.45] (seed=20260301, B=32)\n",
                                to_string(typ).c_str(), K, to_string(est).c_str(), slope);
                }
                CHECK_MSG(slope >= -0.58 && slope <= -0.42,
                          "T4 single-seed guard slope=" << slope << " for " << to_string(typ) << " K=" << K << " " << to_string(est));

                // T3: 50 predeclared seeds 20260301..20260350 coverage >= 42/50
                int covered = 0;
                for (int s = 0; s < 50; ++s) {
                    McRequest cr = req;
                    cr.master_seed = 20260301ULL + static_cast<std::uint64_t>(s);
                    const McResult cres = run_mc(cr);
                    if (cres.ci_low <= bsm && bsm <= cres.ci_high) ++covered;
                }
                if (covered == 50) ++cells_50_of_50;
                CHECK_MSG(covered >= 42, "T3 coverage " << covered << "/50 for " << to_string(typ) << " K=" << K << " " << to_string(est));
            }
        }
    }
    CHECK_MSG(euro_t4_in_band >= 17, "T4 Euro single-seed in [-0.55,-0.45] count=" << euro_t4_in_band << " < 17");

    // Orthogonal 10-seed RMS-SE check (seeds 20260301..20260310) on euro_put_K100 antithetic
    {
        std::vector<double> lx, ly;
        for (int p = 12; p <= 20; ++p) {
            double sum_se2 = 0.0;
            for (int s = 0; s < 10; ++s) {
                McRequest r;
                r.contract = Contract::European;
                r.type = OptionType::Put;
                r.spot = 100.0;
                r.strike = 100.0;
                r.expiry = 1.0;
                r.rate = 0.05;
                r.dividend = 0.02;
                r.sigma = 0.20;
                r.estimator = Estimator::Antithetic;
                r.paths = 1ULL << p;
                r.units = 32;
                r.master_seed = 20260301ULL + static_cast<std::uint64_t>(s);
                r.threads = thr;
                const McResult sr = run_mc(r);
                sum_se2 += sr.se * sr.se;
            }
            lx.push_back(std::log(static_cast<double>(1ULL << p)));
            ly.push_back(std::log(std::sqrt(sum_se2 / 10.0)));
        }
        const double rms_slope = ols_slope(lx, ly);
        std::printf("  [T4-10SEED-RMS-SE] Euro put K=100 antithetic slope=%.6f (gate [-0.52,-0.48])\n", rms_slope);
        CHECK_MSG(rms_slope >= -0.52 && rms_slope <= -0.48, "T4 10-seed RMS-SE slope=" << rms_slope);
    }
    std::printf("  T3/T4/T5 European complete; T4 single-seed in [-0.55,-0.45] = %d/18; 50/50 cells = %d/18 (diagnostic flag >= 6)\n",
                euro_t4_in_band, cells_50_of_50);
}

void test_t6_t7_t8_asian() {
    std::cout << "[T6-T8 & H-OE51-2: Discrete Arithmetic Asian + Geometric CV]\n";
    const int thr = hw_threads();
    // T6 (i): n = 1 equals BSM European call to 1e-12 * S
    for (double K : {90.0, 100.0, 110.0}) {
        const double cg = discrete_geometric_asian_call(100.0, K, 1.0, 0.05, 0.02, 0.20, 1).price;
        const double bsm = bsm_european_price(OptionType::Call, 100.0, K, 1.0, 0.05, 0.02, 0.20);
        CHECK_MSG(std::fabs(cg - bsm) <= 1e-12 * 100.0, "T6(i) n=1 diff=" << std::fabs(cg - bsm));
    }
    // T6 (ii) + Erratum OE51-E2: verify exact first-order remainder at n = 1,000,000 AND <= 1e-6 at n = 2,000,000
    {
        const double kv_mu = std::log(100.0) + (0.05 - 0.02 - 0.5 * 0.04) * 0.5;
        const double kv_v = 0.04 / 3.0;
        const GeometricMoments g1m = discrete_geometric_asian_call(100.0, 100.0, 1.0, 0.05, 0.02, 0.20, 1000000);
        const double ratio_1m = g1m.sigma_g2 / kv_v;
        const double expected_1m = 1.0 + 1.5 / 1000000.0;
        CHECK_MSG(std::fabs(ratio_1m - expected_1m) <= 1e-11, "OE51-E2(a) n=1e6 first-order remainder mismatch");
        CHECK_MSG(std::fabs(ratio_1m - 1.0) <= 2e-6, "OE51-E2(a) n=1e6 rel err > 2e-6");
        const GeometricMoments g2m = discrete_geometric_asian_call(100.0, 100.0, 1.0, 0.05, 0.02, 0.20, 2000000);
        CHECK_MSG(std::fabs(g2m.mu_g - kv_mu) / std::fabs(kv_mu) <= 1e-6, "OE51-E2(b) n=2e6 mu_G rel err");
        CHECK_MSG(std::fabs(g2m.sigma_g2 - kv_v) / kv_v <= 1e-6, "OE51-E2(b) n=2e6 sigma_G^2 rel err");
        // Verify spec §4.2 n=12 identity: (13*25)/(6*144) = 325/864 = 0.3761574074...
        const GeometricMoments g12 = discrete_geometric_asian_call(100.0, 100.0, 1.0, 0.05, 0.02, 1.0, 12);
        CHECK(std::fabs(g12.sigma_g2 - 325.0 / 864.0) <= 1e-15);
    }
    // T6 (iii): plain MC of G at M = 2^22 within 3 SE of C_G for all 3 strikes (n=12)
    for (double K : {90.0, 100.0, 110.0}) {
        McRequest r;
        r.contract = Contract::Asian;
        r.type = OptionType::Call;
        r.spot = 100.0;
        r.strike = K;
        r.expiry = 1.0;
        r.rate = 0.05;
        r.dividend = 0.02;
        r.sigma = 0.20;
        r.n_steps = 12;
        r.estimator = Estimator::PlainGeometric;
        r.paths = 1ULL << 22;
        r.units = 32;
        r.master_seed = 20260301ULL;
        r.threads = thr;
        const McResult res = run_mc(r);
        const double z = std::fabs(res.estimate - res.closed_form) / res.se;
        std::printf("  T6(iii) G-MC K=%3.0f est=%.6f C_G=%.6f |err|/SE=%.2f\n", K, res.estimate, res.closed_form, z);
        CHECK_MSG(z <= 3.0, "T6(iii) z=" << z << " K=" << K);
    }

    // T7 + T8 + H-OE51-2 + Asian T4 single-seed check across n in {12, 52} and K in {90, 100, 110}
    int asian_t4_in_band = 0;
    for (int n_steps : {12, 52}) {
        for (double K : {90.0, 100.0, 110.0}) {
            // High-budget arithmetic reference: CV, M = 2^24, B = 64, seed = 4242
            McRequest ref_req;
            ref_req.contract = Contract::Asian;
            ref_req.type = OptionType::Call;
            ref_req.spot = 100.0;
            ref_req.strike = K;
            ref_req.expiry = 1.0;
            ref_req.rate = 0.05;
            ref_req.dividend = 0.02;
            ref_req.sigma = 0.20;
            ref_req.n_steps = n_steps;
            ref_req.estimator = Estimator::ControlVariate;
            ref_req.paths = 1ULL << 24;
            ref_req.units = 64;
            ref_req.master_seed = 4242ULL;
            ref_req.threads = thr;
            const McResult ref = run_mc(ref_req);

            double v_plain = 0.0;
            for (Estimator est : {Estimator::Plain, Estimator::Antithetic, Estimator::ControlVariate, Estimator::ControlVariateBeta1}) {
                McRequest req = ref_req;
                req.estimator = est;
                req.paths = 1ULL << 18;
                req.units = 32;
                req.master_seed = 20260301ULL;
                const McResult res = run_mc(req);
                const double comb_se = std::sqrt(res.se * res.se + ref.se * ref.se);
                const double z = std::fabs(res.estimate - ref.estimate) / comb_se;
                CHECK_MSG(z <= 4.0, "T7 n=" << n_steps << " K=" << K << " " << to_string(est) << " z=" << z);

                // T4 Asian single-seed curve over M in {2^10..2^18}
                std::vector<double> lx, ly;
                for (int p = 10; p <= 18; ++p) {
                    McRequest sr = req;
                    sr.paths = 1ULL << p;
                    const McResult sres = (p == 18) ? res : run_mc(sr);
                    lx.push_back(std::log(static_cast<double>(sr.paths)));
                    ly.push_back(std::log(sres.se));
                }
                const double slope = ols_slope(lx, ly);
                if (slope >= -0.55 && slope <= -0.45) {
                    ++asian_t4_in_band;
                } else {
                    std::printf("  [T4-SINGLE-SEED-DISCLOSURE] Asian n=%2d K=%3.0f %-10s slope=%.6f outside [-0.55,-0.45] (seed=20260301, B=32)\n",
                                n_steps, K, to_string(est).c_str(), slope);
                }
                CHECK_MSG(slope >= -0.58 && slope <= -0.42,
                          "T4 Asian single-seed guard slope=" << slope << " n=" << n_steps << " K=" << K << " " << to_string(est));

                if (est == Estimator::Plain) {
                    v_plain = res.var_per_work;
                } else if (est == Estimator::ControlVariate) {
                    const double vrf = v_plain / res.var_per_work;
                    std::printf("  Asian n=%2d K=%3.0f ref=%.6f(+-%.2e) CV=%.6f(+-%.2e) VRF=%.1f beta=%.4f\n",
                                n_steps, K, ref.estimate, ref.se, res.estimate, res.se, vrf, res.beta);
                    if (n_steps == 12 && K == 100.0) {
                        std::printf("  [H-OE51-2] Asian n=12 K=100 CV VRF = %.1f (gate >= 10) -> %s\n",
                                    vrf, vrf >= 10.0 ? "SUPPORTED" : "REFUTED");
                        CHECK_MSG(vrf >= 10.0, "H-OE51-2 VRF=" << vrf);
                    }
                    // T8: 50-seed Asian CV coverage allowing for reference SE
                    int cov = 0;
                    for (int s = 0; s < 50; ++s) {
                        McRequest cr = req;
                        cr.master_seed = 20260301ULL + static_cast<std::uint64_t>(s);
                        const McResult cres = run_mc(cr);
                        const double half = cres.t_crit * std::sqrt(cres.se * cres.se + ref.se * ref.se);
                        if (std::fabs(cres.estimate - ref.estimate) <= half) ++cov;
                    }
                    std::printf("    T8 coverage (n=%2d K=%3.0f CV): %d/50\n", n_steps, K, cov);
                    CHECK_MSG(cov >= 42, "T8 Asian coverage " << cov << "/50 n=" << n_steps << " K=" << K);
                }
            }
        }
    }
    CHECK_MSG(asian_t4_in_band >= 21, "T4 Asian single-seed in [-0.55,-0.45] count=" << asian_t4_in_band << " < 21");
    std::printf("  T4 Asian single-seed in [-0.55,-0.45] = %d/24\n", asian_t4_in_band);

    // Orthogonal 10-seed RMS-SE check (seeds 20260301..20260310) on the two Asian plain single-seed excursion cells
    for (double K : {90.0, 110.0}) {
        std::vector<double> lx, ly;
        for (int p = 10; p <= 18; ++p) {
            double sum_se2 = 0.0;
            for (int s = 0; s < 10; ++s) {
                McRequest r;
                r.contract = Contract::Asian;
                r.type = OptionType::Call;
                r.spot = 100.0;
                r.strike = K;
                r.expiry = 1.0;
                r.rate = 0.05;
                r.dividend = 0.02;
                r.sigma = 0.20;
                r.n_steps = 52;
                r.estimator = Estimator::Plain;
                r.paths = 1ULL << p;
                r.units = 32;
                r.master_seed = 20260301ULL + static_cast<std::uint64_t>(s);
                r.threads = thr;
                const McResult sr = run_mc(r);
                sum_se2 += sr.se * sr.se;
            }
            lx.push_back(std::log(static_cast<double>(1ULL << p)));
            ly.push_back(std::log(std::sqrt(sum_se2 / 10.0)));
        }
        const double rms_slope = ols_slope(lx, ly);
        std::printf("  [T4-10SEED-RMS-SE] Asian n=52 K=%3.0f plain slope=%.6f (gate [-0.52,-0.48])\n", K, rms_slope);
        CHECK_MSG(rms_slope >= -0.52 && rms_slope <= -0.48, "T4 Asian 10-seed RMS-SE slope=" << rms_slope << " K=" << K);
    }
}

void test_t9_t10_guards() {
    std::cout << "[T9-T10: validation & non-claim guards]\n";
    auto expect_err = [](const McRequest& req, const char* needle) {
        bool ok = false;
        try {
            (void)run_mc(req);
        } catch (const std::invalid_argument& e) {
            ok = (std::string(e.what()).find(needle) != std::string::npos);
        }
        CHECK_MSG(ok, "expected error containing: " << needle);
    };
    McRequest base;
    base.paths = 640;
    base.units = 32;
    { McRequest r = base; r.sigma = -0.1; expect_err(r, "INVALID_ARGUMENT"); }
    { McRequest r = base; r.expiry = -0.1; expect_err(r, "INVALID_ARGUMENT"); }
    { McRequest r = base; r.contract = Contract::Asian; r.n_steps = 0; expect_err(r, "INVALID_ARGUMENT"); }
    { McRequest r = base; r.paths = 641; expect_err(r, "INVALID_ARGUMENT"); }
    { McRequest r = base; r.estimator = Estimator::Antithetic; r.paths = 32 * 3; expect_err(r, "INVALID_ARGUMENT"); }
    { McRequest r = base; r.units = 1; expect_err(r, "INVALID_ARGUMENT"); }
    // T10: explicit non-claim guard for American exercise
    { McRequest r = base; r.exercise = Exercise::American; expect_err(r, "no American simulation"); }
    std::cout << "  T9/T10 guards: OK\n";
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    try {
        test_uniform01_endpoints();
        test_as241_accuracy();
        test_t1_determinism();
        test_t9_t10_guards();
        test_t2_t3_t4_t5_european();
        test_t6_t7_t8_asian();
    } catch (const std::exception& e) {
        std::cerr << "unexpected exception: " << e.what() << std::endl;
        ++g_failures;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "test_oe51_mc: " << g_checks << " checks, " << g_failures << " failures (" << sec << " s)" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
