// OE-50: Event-aligned discrete cash-dividend FD tests (gates R1-R10, schedule rules, H-OE50-1)
// and multi-threaded `--batch` driver for python/qtlab_research/oe50_discrete_div.py.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "qtlab/discrete_div_fd.hpp"
#include "qtlab/fd_reference.hpp"

namespace {

using qtlab::discdiv::DiscreteDivResult;
using qtlab::discdiv::DividendEvent;
using qtlab::discdiv::Dynamics;
using qtlab::discdiv::NormalizedSchedule;
using qtlab::fdref::Params;
using qtlab::fdref::Quantity;
using qtlab::fdref::Reference;
using qtlab::fdref::Type;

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

Params mk(Type t, double s, double k, double T, double sig, double r, double q = 0.0) {
    Params p;
    p.type = t;
    p.spot = s;
    p.strike = k;
    p.expiry = T;
    p.sigma = sig;
    p.rate = r;
    p.dividend = q;
    return p;
}

template <class F>
void parallel_for(std::size_t n, F fn) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::min<std::size_t>(hw, n); ++t) {
        pool.emplace_back([&]() {
            for (;;) {
                const std::size_t i = next.fetch_add(1);
                if (i >= n) return;
                fn(i);
            }
        });
    }
    for (auto& th : pool) th.join();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string num(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

std::string qty_json(const Quantity& q) {
    return "{\"v\":[" + num(q.v[0]) + "," + num(q.v[1]) + "," + num(q.v[2]) + "],\"v_r\":" + num(q.v_r) +
           ",\"e_ref\":" + num(q.e_ref) + ",\"order\":" + num(q.order) +
           ",\"stable\":" + (q.stable ? "true" : "false") + ",\"why\":\"" + q.why + "\"}";
}

std::string result_json(const std::string& id, const DiscreteDivResult& r, double sec) {
    std::string act = "[";
    for (std::size_t i = 0; i < r.schedule.active.size(); ++i) {
        if (i) act += ",";
        act += "{\"time\":" + num(r.schedule.active[i].time) + ",\"amount\":" + num(r.schedule.active[i].amount) + "}";
    }
    act += "]";
    std::string exc = "[";
    for (std::size_t i = 0; i < r.schedule.excluded.size(); ++i) {
        if (i) exc += ",";
        exc += "{\"time\":" + num(r.schedule.excluded[i].time) + ",\"amount\":" + num(r.schedule.excluded[i].amount) +
               ",\"reason\":\"" + r.schedule.excluded[i].reason + "\"}";
    }
    exc += "]";
    return "{\"id\":\"" + id + "\",\"solver\":\"" + qtlab::discdiv::kSolverVersion + "\",\"status\":\"" + r.status +
           "\",\"delegated_to_oe20\":" + (r.delegated_to_oe20 ? "true" : "false") +
           ",\"intrinsic\":" + num(r.intrinsic) + ",\"price\":" + qty_json(r.price) +
           ",\"euro\":" + qty_json(r.euro) + ",\"delta\":" + qty_json(r.delta) +
           ",\"gamma\":" + qty_json(r.gamma) + ",\"vega\":" + qty_json(r.vega) +
           ",\"active\":" + act + ",\"excluded\":" + exc +
           ",\"psor_converged\":" + (r.psor_converged ? "true" : "false") +
           ",\"lcp_ok\":" + (r.lcp_ok ? "true" : "false") + ",\"m_matrix_ok\":" + (r.m_matrix_ok ? "true" : "false") +
           ",\"lcp_max_diff\":" + num(r.lcp_max_diff) + ",\"max_sweeps\":" + std::to_string(r.max_sweeps) +
           ",\"lb_min_vs_intrinsic\":" + num(r.lb_min_vs_intrinsic) +
           ",\"lb_min_vs_european\":" + num(r.lb_min_vs_european) +
           ",\"non_jump_interior_binding_nodes\":" + std::to_string(r.non_jump_interior_binding_nodes) +
           ",\"jump_binding_nodes\":" + std::to_string(r.jump_binding_nodes) +
           ",\"seconds\":" + num(sec) + "}";
}

int run_batch_driver() {
    struct Job {
        std::string id;
        Params p;
        bool with_vega = false;
        Dynamics dyn = Dynamics::CashJump;
        std::vector<DividendEvent> sched;
        std::string error;
    };
    std::vector<Job> jobs;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") == std::string::npos) continue;
        std::istringstream in(line);
        Job j;
        std::string type, dyn_s;
        double s, k, t, sig, r, q;
        int wv = 0, nev = 0;
        if (!(in >> j.id >> type >> s >> k >> t >> sig >> r >> q >> wv >> dyn_s >> nev) ||
            (type != "call" && type != "put")) {
            j.error = "malformed batch line";
        } else {
            j.p = mk(type == "call" ? Type::Call : Type::Put, s, k, t, sig, r, q);
            j.with_vega = (wv != 0);
            if (dyn_s == "cash") j.dyn = Dynamics::CashJump;
            else if (dyn_s == "prop") j.dyn = Dynamics::Proportional;
            else if (dyn_s == "escrowed") j.dyn = Dynamics::Escrowed;
            else j.error = "unknown dynamics: " + dyn_s;
            for (int i = 0; i < nev && j.error.empty(); ++i) {
                double tk = 0.0, dk = 0.0;
                if (!(in >> tk >> dk)) j.error = "truncated schedule";
                else j.sched.push_back({tk, dk});
            }
        }
        jobs.push_back(j);
    }
    std::vector<std::string> out(jobs.size());
    parallel_for(jobs.size(), [&](std::size_t i) {
        if (!jobs[i].error.empty()) {
            out[i] = "{\"id\":\"" + json_escape(jobs[i].id) + "\",\"status\":\"error\",\"error\":\"" +
                     json_escape(jobs[i].error) + "\"}";
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        try {
            const DiscreteDivResult r = qtlab::discdiv::price_discrete_div(jobs[i].p, jobs[i].sched, jobs[i].with_vega, jobs[i].dyn);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            out[i] = result_json(json_escape(jobs[i].id), r, sec);
        } catch (const std::exception& e) {
            out[i] = "{\"id\":\"" + json_escape(jobs[i].id) + "\",\"status\":\"error\",\"error\":\"" +
                     json_escape(std::string(e.what())) + "\"}";
        }
    });
    for (const std::string& s : out) std::fwrite((s + "\n").data(), 1, s.size() + 1, stdout);
    return 0;
}

// ------------------------------------------------------------------------------------------------
// Schedule rules + R1-R10 gates
// ------------------------------------------------------------------------------------------------
void test_schedule_rules() {
    std::cout << "[schedule rules]\n";
    // Out-of-horizon, zero-amount, shared-date merging, ordering.
    const std::vector<DividendEvent> raw = {
        {0.8, 0.5}, {-0.01, 1.0}, {0.0, 2.0}, {0.3, 0.4}, {0.3, 0.6}, {0.5, 0.0}, {1.0, 1.5}, {1.2, 2.0},
    };
    const NormalizedSchedule s = qtlab::discdiv::normalize_schedule(raw, 1.0);
    CHECK(s.active.size() == 2);
    CHECK(s.active[0].time == 0.3 && std::fabs(s.active[0].amount - 1.0) <= 1e-15);
    CHECK(s.active[1].time == 0.8 && s.active[1].amount == 0.5);
    CHECK(s.excluded.size() == 5);
    int n_before = 0, n_after = 0, n_zero = 0;
    for (const auto& e : s.excluded) {
        if (e.reason == "dividend_before_valuation") ++n_before;
        else if (e.reason == "dividend_at_or_after_expiry") ++n_after;
        else if (e.reason == "zero_amount") ++n_zero;
    }
    CHECK(n_before == 2 && n_after == 2 && n_zero == 1);

    // Invalid schedule rejections (NaN, Inf, negative D).
    auto expect_throw = [](auto fn, const char* needle) {
        bool caught = false;
        try {
            fn();
        } catch (const std::invalid_argument& e) {
            caught = (std::string(e.what()).find(needle) != std::string::npos);
        }
        CHECK_MSG(caught, "expected throw containing: " << needle);
    };
    expect_throw([]() { qtlab::discdiv::normalize_schedule({{0.5, -0.1}}, 1.0); }, "INVALID_SCHEDULE");
    expect_throw([]() { qtlab::discdiv::normalize_schedule({{std::numeric_limits<double>::quiet_NaN(), 1.0}}, 1.0); },
                 "INVALID_SCHEDULE");
    expect_throw([]() { qtlab::discdiv::normalize_schedule({{0.5, std::numeric_limits<double>::infinity()}}, 1.0); },
                 "INVALID_SCHEDULE");

    // No double counting: q != 0 with active cash schedule must throw INVALID_ARGUMENT.
    expect_throw(
        []() { qtlab::discdiv::price_discrete_div(mk(Type::Call, 100, 100, 1.0, 0.2, 0.05, 0.02), {{0.5, 1.0}}, false); },
        "INVALID_ARGUMENT");

    // OE-50-CORR-R1: Domain & finiteness rejections (no spot=0 crash or silent spot<0)
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    expect_throw([]() { qtlab::discdiv::price_discrete_div(mk(Type::Call, 0.0, 100.0, 1.0, 0.25, 0.05, 0.0), {{0.5, 1.0}}, false); }, "INVALID_ARGUMENT");
    expect_throw([]() { qtlab::discdiv::price_discrete_div(mk(Type::Call, -10.0, 100.0, 1.0, 0.25, 0.05, 0.0), {{0.5, 1.0}}, false); }, "INVALID_ARGUMENT");
    expect_throw([&]() { qtlab::discdiv::price_discrete_div(mk(Type::Call, nan, 100.0, 1.0, 0.25, 0.05, 0.0), {{0.5, 1.0}}, false); }, "INVALID_ARGUMENT");
    expect_throw([&]() { qtlab::discdiv::price_discrete_div(mk(Type::Call, 100.0, 0.0, 1.0, 0.25, 0.05, 0.0), {{0.5, 1.0}}, false); }, "INVALID_ARGUMENT");
    expect_throw([&]() { qtlab::discdiv::price_discrete_div(mk(Type::Call, 100.0, 100.0, 1.0, 0.25, inf, 0.0), {{0.5, 1.0}}, false); }, "INVALID_ARGUMENT");
    expect_throw([&]() { qtlab::discdiv::price_discrete_div(mk(Type::Call, 100.0, 100.0, 1.0, -0.1, 0.05, 0.0), {{0.5, 1.0}}, false); }, "INVALID_ARGUMENT");
    expect_throw([]() { qtlab::discdiv::solve_level_price(mk(Type::Call, 0.0, 100.0, 1.0, 0.25, 0.05, 0.0), {{0.5, 1.0}}, true, 100, 100); }, "INVALID_ARGUMENT");
    expect_throw([&]() { qtlab::discdiv::solve_level_price(mk(Type::Call, 100.0, 100.0, 1.0, nan, 0.05, 0.0), {{0.5, 1.0}}, true, 100, 100); }, "INVALID_ARGUMENT");

    // OE-50-CORR-R1: Exact deterministic sigma=0 active-dividend trajectories
    {
        // (call, S=100, K=95, T=1, r=0.05, sigma=0, t1=0.5, D=2) -> ~7.682582419754275
        const DiscreteDivResult c0 = qtlab::discdiv::price_discrete_div(
            mk(Type::Call, 100.0, 95.0, 1.0, 0.0, 0.05, 0.0), {{0.5, 2.0}}, false);
        const double exp_c0 = std::exp(-0.05) * ((100.0 * std::exp(0.025) - 2.0) * std::exp(0.025) - 95.0);
        CHECK_MSG(c0.status == "exact_boundary" && std::fabs(c0.euro.v_r - exp_c0) <= 1e-12,
                  "sigma=0 call euro=" << c0.euro.v_r << " expected=" << exp_c0);
        CHECK_MSG(std::fabs(c0.price.v_r - exp_c0) <= 1e-12,
                  "sigma=0 call amer=" << c0.price.v_r << " expected=" << exp_c0);

        // (put, S=100, K=100, T=1, r=0, sigma=0, t1=0.5, D=2) -> 2.0
        const DiscreteDivResult p0 = qtlab::discdiv::price_discrete_div(
            mk(Type::Put, 100.0, 100.0, 1.0, 0.0, 0.0, 0.0), {{0.5, 2.0}}, false);
        CHECK_MSG(p0.status == "exact_boundary" && std::fabs(p0.euro.v_r - 2.0) <= 1e-12 &&
                      std::fabs(p0.price.v_r - 2.0) <= 1e-12,
                  "sigma=0 put r=0 amer=" << p0.price.v_r << " euro=" << p0.euro.v_r);

        // (put, S=100, K=100, T=1, r=0.05, sigma=0, t1=0.5, D=10) -> amer > euro (early exercise right after drop at t1^+)
        const DiscreteDivResult p1 = qtlab::discdiv::price_discrete_div(
            mk(Type::Put, 100.0, 100.0, 1.0, 0.0, 0.05, 0.0), {{0.5, 10.0}}, false);
        const double s_post = 100.0 * std::exp(0.025) - 10.0;
        const double exp_p1_euro = std::exp(-0.05) * (100.0 - s_post * std::exp(0.025));
        const double exp_p1_amer = std::exp(-0.025) * (100.0 - s_post);
        CHECK_MSG(p1.status == "exact_boundary" && std::fabs(p1.euro.v_r - exp_p1_euro) <= 1e-12,
                  "sigma=0 put r=0.05 euro=" << p1.euro.v_r << " expected=" << exp_p1_euro);
        CHECK_MSG(std::fabs(p1.price.v_r - exp_p1_amer) <= 1e-12 && p1.price.v_r > p1.euro.v_r + 1.0,
                  "sigma=0 put r=0.05 amer=" << p1.price.v_r << " euro=" << p1.euro.v_r);
    }
    std::cout << "  schedule validation, domain guards, sigma=0 active trajectories, no-double-counting: OK\n";
}

void test_r1_r2_r3() {
    std::cout << "[R1-R3: empty / dropped / zero-jump hook vs OE-20]\n";
    const Params p = mk(Type::Put, 100, 100, 1.0, 0.25, 0.05, 0.0);
    const Reference oe20 = qtlab::fdref::reference(p, false);
    // R1: empty schedule -> bitwise identical to OE-20
    const DiscreteDivResult r1 = qtlab::discdiv::price_discrete_div(p, {}, false);
    CHECK(r1.delegated_to_oe20);
    CHECK(r1.price.v[0] == oe20.price.v[0] && r1.price.v[1] == oe20.price.v[1] && r1.price.v[2] == oe20.price.v[2]);
    CHECK(r1.price.v_r == oe20.price.v_r && r1.euro.v_r == oe20.euro.v_r);
    // R2: all-zero + out-of-horizon schedule -> bitwise identical to R1
    const DiscreteDivResult r2 = qtlab::discdiv::price_discrete_div(p, {{-0.1, 1.0}, {0.5, 0.0}, {1.0, 2.0}, {1.2, 1.0}}, false);
    CHECK(r2.delegated_to_oe20 && r2.schedule.active.empty() && r2.schedule.excluded.size() == 4);
    CHECK(r2.price.v_r == r1.price.v_r && r2.euro.v_r == r1.euro.v_r);
    // R3: forced D = 0 jump through uniform-S event-aligned code
    const DiscreteDivResult r3 = qtlab::discdiv::price_discrete_div(p, {}, false, Dynamics::CashJump, {0.5});
    const double tol = std::max(2e-6 * p.spot, 2.0 * std::max(r3.price.e_ref, oe20.price.e_ref));
    const double diff = std::fabs(r3.price.v_r - oe20.price.v_r);
    std::printf("  R1/R2 bitwise=1 | R3 |V_R - OE20|=%.3e tol=%.3e e_ref=%.2e status=%s sweeps=%d\n", diff, tol,
                r3.price.e_ref, r3.status.c_str(), r3.max_sweeps);
    CHECK(!r3.delegated_to_oe20 && r3.status == "stable");
    CHECK_MSG(diff <= tol, "R3 diff " << diff << " > tol " << tol);
}

void test_r4_proportional() {
    std::cout << "[R4: proportional-dividend European vs exact BSM]\n";
    const Params pts[] = {mk(Type::Call, 100, 100, 1.0, 0.25, 0.05, 0.0), mk(Type::Put, 100, 105, 0.5, 0.30, 0.04, 0.0)};
    const std::vector<DividendEvent> scheds[] = {{{0.4, 0.03}}, {{0.2, 0.02}, {0.35, 0.025}}};
    for (int i = 0; i < 2; ++i) {
        const DiscreteDivResult r = qtlab::discdiv::price_discrete_div(pts[i], scheds[i], false, Dynamics::Proportional);
        double factor = 1.0;
        for (const auto& ev : scheds[i]) factor *= (1.0 - ev.amount);
        Params exact_p = pts[i];
        exact_p.spot *= factor;
        const double bsm = qtlab::fdref::bsm_price(exact_p);
        const double err_r = std::fabs(r.euro.v_r - bsm);
        const double err_l3 = std::fabs(r.euro.v[2] - bsm);
        std::printf("  R4[%d] FD_euro=%.10f exact_BSM=%.10f |V_R-BSM|=%.2e |L3-BSM|=%.2e status=%s\n", i, r.euro.v_r, bsm,
                    err_r, err_l3, r.status.c_str());
        CHECK_MSG(err_r <= 1e-6 * pts[i].spot, "R4 V_R err " << err_r);
        CHECK_MSG(err_l3 <= 1e-5 * pts[i].spot, "R4 L3 err " << err_l3);
        CHECK(r.psor_converged && r.lcp_ok && r.m_matrix_ok);
    }
}

void test_r5_r6_hhl() {
    std::cout << "[R5-R6: 1-div and 2-div European spot-jump FD vs HHL quadrature]\n";
    // R5: 1 cash dividend (call + put)
    const Params p1c = mk(Type::Call, 100, 100, 1.0, 0.25, 0.05, 0.0);
    const Params p1p = mk(Type::Put, 100, 105, 1.0, 0.25, 0.05, 0.0);
    const double t1 = 0.5, d1 = 2.0;
    for (const Params& p : {p1c, p1p}) {
        const double h256 = qtlab::discdiv::hhl_european_1div(p.type, p.spot, p.strike, p.expiry, p.rate, p.sigma, t1, d1, 256);
        const double h512 = qtlab::discdiv::hhl_european_1div(p.type, p.spot, p.strike, p.expiry, p.rate, p.sigma, t1, d1, 512);
        CHECK_MSG(std::fabs(h256 - h512) <= 1e-10 * p.spot, "HHL1 256 vs 512 diff " << std::fabs(h256 - h512));
        const DiscreteDivResult r = qtlab::discdiv::price_discrete_div(p, {{t1, d1}}, false);
        const double err = std::fabs(r.euro.v_r - h256);
        const double tol = std::max(2e-6 * p.spot, 2.0 * r.euro.e_ref);
        std::printf("  R5 %-4s FD=%.10f HHL256=%.10f |256-512|=%.2e |FD-HHL|=%.2e tol=%.2e %s\n",
                    p.type == Type::Call ? "call" : "put", r.euro.v_r, h256, std::fabs(h256 - h512), err, tol, r.status.c_str());
        CHECK_MSG(err <= tol, "R5 err " << err << " > tol " << tol);
        CHECK(r.status == "stable");
    }
    // R6: 2 cash dividends (call + put)
    const double ta = 0.3, da = 1.0, tb = 0.8, db = 1.0;
    for (const Params& p : {p1c, p1p}) {
        const double h128 = qtlab::discdiv::hhl_european_2div(p.type, p.spot, p.strike, p.expiry, p.rate, p.sigma, ta, da, tb, db, 128);
        const double h256 = qtlab::discdiv::hhl_european_2div(p.type, p.spot, p.strike, p.expiry, p.rate, p.sigma, ta, da, tb, db, 256);
        CHECK_MSG(std::fabs(h128 - h256) <= 1e-10 * p.spot, "HHL2 128 vs 256 diff " << std::fabs(h128 - h256));
        const DiscreteDivResult r = qtlab::discdiv::price_discrete_div(p, {{ta, da}, {tb, db}}, false);
        const double err = std::fabs(r.euro.v_r - h128);
        const double tol = std::max(2e-6 * p.spot, 2.0 * r.euro.e_ref);
        std::printf("  R6 %-4s FD=%.10f HHL128=%.10f |128-256|=%.2e |FD-HHL|=%.2e tol=%.2e %s\n",
                    p.type == Type::Call ? "call" : "put", r.euro.v_r, h128, std::fabs(h128 - h256), err, tol, r.status.c_str());
        CHECK_MSG(err <= tol, "R6 err " << err << " > tol " << tol);
        CHECK(r.status == "stable");
    }
}

void test_r7_r8_r9_r10_and_h_oe50_1() {
    std::cout << "[R7-R10 & H-OE50-1: lower bounds, Merton structure, monotonicity in D, H-OE50-1]\n";
    // R7 + R8: American call with discrete dividends, q = 0, r >= 0 -> projection binds ONLY at t_k^-!
    const Params c_merton = mk(Type::Call, 100, 90, 1.0, 0.20, 0.05, 0.0);
    const DiscreteDivResult rc = qtlab::discdiv::price_discrete_div(c_merton, {{0.95, 2.0}}, false);
    std::printf("  R7/R8 call K=90 t1=0.95 D=2: Amer=%.8f Euro=%.8f lb_i=%.2e lb_e=%.2e non_jump_bind=%d jump_bind=%d %s\n",
                rc.price.v_r, rc.euro.v_r, rc.lb_min_vs_intrinsic, rc.lb_min_vs_european,
                rc.non_jump_interior_binding_nodes, rc.jump_binding_nodes, rc.status.c_str());
    CHECK(rc.lb_min_vs_intrinsic >= 0.0);
    CHECK(rc.lb_min_vs_european >= -1e-10 * c_merton.spot);
    CHECK_MSG(rc.non_jump_interior_binding_nodes == 0, "R8 Merton violation: non_jump_interior_binding=" << rc.non_jump_interior_binding_nodes);
    CHECK(rc.jump_binding_nodes > 0);
    CHECK(rc.psor_converged && rc.lcp_ok && rc.m_matrix_ok);
    // R10 + R8 stability check on an interior ex-date call with active early exercise at t1 = 0.5
    const Params c_mid = mk(Type::Call, 100, 100, 1.0, 0.25, 0.05, 0.0);
    const DiscreteDivResult rm = qtlab::discdiv::price_discrete_div(c_mid, {{0.5, 2.0}}, false);
    std::printf("  R10   call K=100 t1=0.5 D=2: Amer=%.8f e_ref=%.2e order=%.2f non_jump=%d %s\n",
                rm.price.v_r, rm.price.e_ref, rm.price.order, rm.non_jump_interior_binding_nodes, rm.status.c_str());
    CHECK(rm.status == "stable" && rm.non_jump_interior_binding_nodes == 0);

    // H-OE50-1 check: American call K=90, T=1, r=0.05, sigma=0.20, t1=0.95, D=2 vs continuous q_eq!
    const double q_eq = qtlab::discdiv::continuous_equivalent_yield(100.0, 1.0, 0.05, {{0.95, 2.0}});
    const Reference cont = qtlab::fdref::reference(mk(Type::Call, 100, 90, 1.0, 0.20, 0.05, q_eq), false);
    const double diff_h = rc.price.v_r - cont.price.v_r;
    const double bound_h = 2.0 * std::max(rc.price.e_ref, cont.price.e_ref);
    std::printf("  H-OE50-1 (T=1, sig=0.20): disc=%.8f cont(q_eq=%.6f)=%.8f diff=%+.6f (2*e_ref=%.2e)\n",
                rc.price.v_r, q_eq, cont.price.v_r, diff_h, bound_h);
    CHECK(diff_h > bound_h);

    // R9: Monotonicity in D1 in {0, 0.5, 1, 2, 4} on L2 (fast & crisp): put non-decreasing, call non-increasing.
    const double ds[] = {0.0, 0.5, 1.0, 2.0, 4.0};
    double prev_put = -1.0, prev_call = 1e9;
    double worst_put = 0.0, worst_call = 0.0;
    for (double d : ds) {
        std::vector<DividendEvent> sch;
        if (d > 0.0) sch.push_back({0.5, d});
        const double vp = qtlab::discdiv::solve_level_price(mk(Type::Put, 100, 100, 1.0, 0.25, 0.05, 0.0), sch, true, 800, 800);
        const double vc = qtlab::discdiv::solve_level_price(mk(Type::Call, 100, 100, 1.0, 0.25, 0.05, 0.0), sch, true, 800, 800);
        if (prev_put >= 0.0) worst_put = std::min(worst_put, vp - prev_put);
        if (prev_call < 1e8) worst_call = std::min(worst_call, prev_call - vc);
        prev_put = vp;
        prev_call = vc;
    }
    std::printf("  R9 monotonicity: min put step=%+.3e, min (-call) step=%+.3e\n", worst_put, worst_call);
    CHECK(worst_put >= -1e-8 * 100.0);
    CHECK(worst_call >= -1e-8 * 100.0);

    // OE-50-CORR-R1: Verify strict R7 (lb_min_vs_european >= -1e-10*S), M-matrix (with upwind at j=1),
    // and LCP agreement across challenging active synthetic cases (incl. S0181 and sigma=0.20, r=0.05 where r > s2*1).
    const struct {
        const char* tag;
        Params p;
        std::vector<DividendEvent> sch;
    } r7_cases[] = {
        {"S0181_call_K100_T0.25_r0_sig0.20_1div", mk(Type::Call, 100, 100, 0.25, 0.20, 0.0, 0.0), {{0.025, 0.5}}},
        {"upwind_j1_call_K100_T1_r0.05_sig0.20_2div", mk(Type::Call, 100, 100, 1.0, 0.20, 0.05, 0.0), {{0.3, 1.0}, {0.8, 1.0}}},
        {"highvol_put_K110_T1_r0.05_sig0.40_2div", mk(Type::Put, 100, 110, 1.0, 0.40, 0.05, 0.0), {{0.3, 1.0}, {0.8, 1.0}}},
        {"highvol_call_K90_T1_r0_sig0.40_1div", mk(Type::Call, 100, 90, 1.0, 0.40, 0.0, 0.0), {{0.95, 2.0}}},
    };
    for (const auto& tc : r7_cases) {
        const DiscreteDivResult r = qtlab::discdiv::price_discrete_div(tc.p, tc.sch, false);
        const double scale = std::max(tc.p.spot, tc.p.strike);
        std::printf("  R7-check %-42s lcp=%.2e lb_e=%.2e m_ok=%d %s\n",
                    tc.tag, r.lcp_max_diff / scale, r.lb_min_vs_european, static_cast<int>(r.m_matrix_ok), r.status.c_str());
        CHECK_MSG(r.m_matrix_ok, tc.tag << " m_matrix_ok=false");
        CHECK_MSG(r.lcp_ok, tc.tag << " lcp_max_diff=" << r.lcp_max_diff);
        CHECK_MSG(r.lb_min_vs_intrinsic >= 0.0, tc.tag << " lb_i=" << r.lb_min_vs_intrinsic);
        CHECK_MSG(r.lb_min_vs_european >= -1e-10 * tc.p.spot, tc.tag << " lb_e=" << r.lb_min_vs_european);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--batch") return run_batch_driver();
    if (argc >= 2) {
        std::cerr << "usage: test_oe50_discrete_div [--batch]\n";
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    try {
        test_schedule_rules();
        test_r1_r2_r3();
        test_r4_proportional();
        test_r5_r6_hhl();
        test_r7_r8_r9_r10_and_h_oe50_1();
    } catch (const std::exception& e) {
        std::cerr << "unexpected exception: " << e.what() << std::endl;
        ++g_failures;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "test_oe50_discrete_div: " << g_checks << " checks, " << g_failures << " failures (" << sec << " s)" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
