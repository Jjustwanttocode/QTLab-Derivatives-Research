// OE-20 benchmark test + driver for the independent finite-difference reference (docs/oe20_spec.md).
//
// Default mode (CTest): verifies the reference solver itself
//   - pinned QuantLib d3c77695 vectors Q1-Q4, Q8-Q10 (gating), exact-boundary Q5-Q7, non-gating Q12,
//   - the reference invariants I-EU, I-PCP, I-LB, I-ZDC, I-PUT0, I-SYM, I-MONO, I-KINK (report), I-ZV,
//   - a representative subset of the synthetic benchmark grid (stability verdicts printed).
// Driver mode:  test_oe20_benchmark --ref-batch   reads "id type S K T sigma r q" lines on stdin, writes one
// JSON object per line (three-level reference, spec 3.5-3.7) using all hardware threads; used by
// python/qtlab_research/oe20_benchmark.py for the full 1,800-point grid.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "qtlab/fd_reference.hpp"

namespace {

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

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

Params mk(Type t, double s, double k, double T, double sigma, double r, double q) {
    Params p;
    p.type = t;
    p.spot = s;
    p.strike = k;
    p.expiry = T;
    p.sigma = sigma;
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

// ------------------------------------------------------------------------------------------------
// JSON emission for the driver
// ------------------------------------------------------------------------------------------------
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

std::string quantity_json(const Quantity& q) {
    std::string s = "{\"v\":[" + num(q.v[0]) + "," + num(q.v[1]) + "," + num(q.v[2]) + "],\"v_r\":" + num(q.v_r) +
                    ",\"e_ref\":" + num(q.e_ref) + ",\"order\":" + num(q.order) +
                    ",\"stable\":" + (q.stable ? "true" : "false") + ",\"why\":\"" + json_escape(q.why) + "\"}";
    return s;
}

std::string reference_json(const std::string& id, const Reference& r, double seconds) {
    std::string s = "{\"id\":\"" + json_escape(id) + "\",\"solver\":\"" + qtlab::fdref::kSolverVersion +
                    "\",\"status\":\"" + json_escape(r.status) +
                    "\",\"exact_boundary\":" + (r.exact_boundary ? "true" : "false") +
                    ",\"boundary_kind\":\"" + json_escape(r.boundary_kind) + "\",\"intrinsic\":" + num(r.intrinsic) +
                    ",\"bsm\":" + num(r.bsm) + ",\"price\":" + quantity_json(r.price) +
                    ",\"delta\":" + quantity_json(r.delta) + ",\"gamma\":" + quantity_json(r.gamma) +
                    ",\"vega\":" + quantity_json(r.vega) + ",\"euro\":" + quantity_json(r.euro) +
                    ",\"psor_converged\":" + (r.psor_converged ? "true" : "false") +
                    ",\"peclet\":" + num(r.peclet) + ",\"peclet_ok\":" + (r.peclet_ok ? "true" : "false") +
                    ",\"m_matrix_ok\":" + (r.m_matrix_ok ? "true" : "false") +
                    ",\"lcp_ok\":" + (r.lcp_ok ? "true" : "false") + ",\"lcp_max_diff\":" + num(r.lcp_max_diff) +
                    ",\"max_sweeps\":" + std::to_string(r.max_sweeps) +
                    ",\"lb_min_vs_intrinsic\":" + num(r.lb_min_vs_intrinsic) +
                    ",\"lb_min_vs_european\":" + num(r.lb_min_vs_european) +
                    ",\"central_early_exercise_nodes\":" + std::to_string(r.central_early_exercise_nodes) +
                    ",\"seconds\":" + num(seconds) + "}";
    return s;
}

int run_driver() {
    struct Job {
        std::string id;
        Params p;
        std::string error;
    };
    std::vector<Job> jobs;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") == std::string::npos) continue;
        std::istringstream in(line);
        Job j;
        std::string type;
        double s, k, t, sg, r, q;
        if (!(in >> j.id >> type >> s >> k >> t >> sg >> r >> q) || (type != "call" && type != "put")) {
            j.error = "malformed request line";
        } else {
            j.p = mk(type == "call" ? Type::Call : Type::Put, s, k, t, sg, r, q);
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
            const Reference ref = qtlab::fdref::reference(jobs[i].p, true);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            out[i] = reference_json(jobs[i].id, ref, sec);
        } catch (const std::exception& e) {
            out[i] = "{\"id\":\"" + json_escape(jobs[i].id) + "\",\"status\":\"error\",\"error\":\"" +
                     json_escape(std::string(e.what())) + "\"}";
        }
    });
    for (const std::string& s : out) std::fwrite((s + "\n").data(), 1, s.size() + 1, stdout);
    return 0;
}

// ------------------------------------------------------------------------------------------------
// Tests
// ------------------------------------------------------------------------------------------------
std::string label(const Params& p) {
    std::ostringstream os;
    os << (p.type == Type::Call ? "call" : "put") << " S=" << p.spot << " K=" << p.strike << " T=" << p.expiry
       << " sig=" << p.sigma << " r=" << p.rate << " q=" << p.dividend;
    return os.str();
}

void expect_stable(const Reference& r, const Params& p) {
    CHECK_MSG(r.status == "stable", label(p) << " -> " << r.status);
}

struct QlVector {
    const char* id;
    Params p;
    bool eep;          // compare EEP = V_R - BSM instead of the price
    double expected;   // FP-A (or the QL value)
    double fp_b;       // second scheme (== expected when only one is given)
    bool gating;       // false: QL value is a cached QdPlusAmericanEngine (QD+ approximation) output, see below
};

void test_quantlib_vectors() {
    const QlVector vecs[] = {
        {"Q1", mk(Type::Put, 100, 100, 1.0, 0.25, 0.05, 0.05), true, 0.1069527028247546, 0.1069526779971959, true},
        {"Q2", mk(Type::Put, 100, 100, 1.0, 0.25, 0.075, 0.05), true, 0.3671112309062572, 0.3671111267813689, true},
        {"Q3", mk(Type::Put, 100, 95, 1.0, 0.25, 0.075, 0.05), true, 0.2386475283369327, 0.2386596962737606, true},
        // Q4a/Q4b/Q8 are cached outputs of QuantLib's QdPlusAmericanEngine (QD+ boundary APPROXIMATION,
        // testQdAmericanEngines line 2099), not converged values: reported, non-gating (deviation D2).
        {"Q4a", mk(Type::Put, 100, 120, 10.0, 0.25, 0.10, 0.03), false, 22.97383256003585, 22.97383256003585, false},
        {"Q4b", mk(Type::Call, 120, 100, 10.0, 0.25, 0.03, 0.10), false, 22.97383256003585, 22.97383256003585, false},
        {"Q8", mk(Type::Call, 100, 100, 1.0, 0.25, 0.00, 0.025), false, 8.871505915120776, 8.871505915120776, false},
        {"Q9", mk(Type::Call, 100, 100, 1.0, 0.25, 0.05, 0.00), false, 12.3359989303687243, 12.3359989303687243, true},
        {"Q10", mk(Type::Put, 100, 120, 1.0 / 365.0, 0.25, 0.05, 0.00), false, 20.0, 20.0, true},
    };
    std::vector<Reference> refs(sizeof(vecs) / sizeof(vecs[0]));
    parallel_for(refs.size(), [&](std::size_t i) { refs[i] = qtlab::fdref::reference(vecs[i].p, false); });
    std::cout << "[QL gating vectors] tol = max(2e-6 S, 2 e_ref, |FP-A - FP-B|)\n";
    for (std::size_t i = 0; i < refs.size(); ++i) {
        const QlVector& v = vecs[i];
        const Reference& r = refs[i];
        const double value = v.eep ? r.price.v_r - r.bsm : r.price.v_r;
        const double tol = std::max({2e-6 * v.p.spot, 2.0 * r.price.e_ref, std::fabs(v.expected - v.fp_b)});
        const double err = value - v.expected;
        std::printf("  %-4s %-48s FD=%.12f QL=%.12f err=%+.3e tol=%.3e e_ref=%.2e order=%.2f %s%s\n", v.id,
                    label(v.p).c_str(), value, v.expected, err, tol, r.price.e_ref, r.price.order, r.status.c_str(),
                    v.gating ? "" : "  [QD+ approximation output: NON-GATING]");
        if (v.gating) {
            expect_stable(r, v.p);
            CHECK_MSG(std::fabs(err) <= tol, v.id << " FD " << value << " vs QL " << v.expected << " err " << err << " tol " << tol);
        } else {
            // Non-gating QD+ approximation output: require clean LCP/PSOR/Peclet/M-matrix health and
            // quantify the QD+ discrepancy without falsely gating on QD+'s approximation error or T=10 L1 phase.
            CHECK_MSG(r.psor_converged && r.lcp_ok && r.peclet_ok && r.m_matrix_ok,
                      v.id << " solver health failed: " << r.status);
            CHECK_MSG(std::fabs(err) <= 5e-2, v.id << " sanity bound |FD - QD+| <= 0.05, got " << err);
        }
    }
    // Q4a/Q4b McDonald-Schroder symmetry on the reference itself.
    CHECK(std::fabs(refs[3].price.v_r - refs[4].price.v_r) <= 2.0 * std::max(refs[3].price.e_ref, refs[4].price.e_ref) + 1e-9);
    // Q9 / I-ZDC: no early exercise, American == European == BSM.
    CHECK(std::fabs(refs[6].price.v_r - refs[6].bsm) <= 1e-6 * 100.0);

    // Exact-boundary vectors Q5-Q7 (closed form, I-ZV relative 1e-12) and the expired convention.
    struct Zv {
        const char* id;
        Params p;
        double expected;
    };
    const Zv zv[] = {{"Q5", mk(Type::Call, 100, 50, 1.0, 0.0, 0.05, 0.01), 51.4435121498811085},
                     {"Q6", mk(Type::Put, 100, 120, 1.0, 0.0, 0.05, 0.01), 20.0},
                     {"Q7", mk(Type::Put, 100, 120, 1.0, 0.0, 0.00, 0.05), 24.8770575499286082}};
    for (const Zv& z : zv) {
        const double got = qtlab::fdref::zero_vol_american(z.p);
        const double rel = std::fabs(got - z.expected) / std::max(1.0, std::fabs(z.expected));
        std::printf("  %-4s %-48s closed form=%.15f QL=%.15f rel=%.2e\n", z.id, label(z.p).c_str(), got, z.expected, rel);
        CHECK_MSG(rel <= 1e-12, z.id << " zero-vol closed form " << got << " vs " << z.expected);
        const Reference r = qtlab::fdref::reference(z.p, false);
        CHECK(r.exact_boundary && r.boundary_kind == "zero_vol" && r.status == "exact_boundary" && r.price.v_r == got);
    }
    // Q11 (T = 0) is a documented convention mismatch: the reference returns the intrinsic value (M2A Case A),
    // QuantLib 0.0; excluded from every comparison.
    const Reference q11 = qtlab::fdref::reference(mk(Type::Put, 100, 120, 0.0, 0.25, 0.05, 0.0), false);
    CHECK(q11.exact_boundary && q11.boundary_kind == "expired" && q11.price.v_r == 20.0);
    CHECK(std::isnan(q11.delta.v_r) && std::isnan(q11.gamma.v_r));
    // Q12 (r = 0.10, q = 10.0): R4 stress vector, non-gating, printed for the report.
    const Params q12 = mk(Type::Call, 100, 100, 1.0, 0.25, 0.10, 10.0);
    const Reference r12 = qtlab::fdref::reference(q12, false);
    std::printf("  Q12  %-48s FD=%.12f QL=0.1159627202107989 (non-gating, R4) status=%s e_ref=%.2e\n", label(q12).c_str(),
                r12.price.v_r, r12.status.c_str(), r12.price.e_ref);
}

void test_invariants() {
    std::cout << "[reference invariants]\n";
    // I-EU and I-PCP on a few standard points (European FD vs the independent closed form).
    const Params eu_pts[] = {mk(Type::Call, 100, 100, 1.0, 0.2, 0.05, 0.02), mk(Type::Put, 100, 110, 0.25, 0.4, 0.03, 0.07),
                             mk(Type::Put, 100, 90, 2.0, 0.8, -0.01, 0.0),   mk(Type::Call, 100, 120, 30.0 / 365.0, 0.1, 0.0, 0.0)};
    std::vector<Reference> er(sizeof(eu_pts) / sizeof(eu_pts[0]));
    parallel_for(er.size(), [&](std::size_t i) { er[i] = qtlab::fdref::reference(eu_pts[i], false); });
    for (std::size_t i = 0; i < er.size(); ++i) {
        const double S = eu_pts[i].spot;
        const double d_r = std::fabs(er[i].euro.v_r - er[i].bsm), d_l3 = std::fabs(er[i].euro.v[2] - er[i].bsm);
        std::printf("  I-EU  %-48s |V_R-BSM|=%.2e |L3-BSM|=%.2e\n", label(eu_pts[i]).c_str(), d_r, d_l3);
        CHECK_MSG(d_r <= 1e-6 * S, label(eu_pts[i]) << " V_R-BSM " << d_r);
        CHECK_MSG(d_l3 <= 1e-5 * S, label(eu_pts[i]) << " L3-BSM " << d_l3);
    }
    {
        Params c = mk(Type::Call, 100, 105, 0.5, 0.3, 0.04, 0.02), pp = c;
        pp.type = Type::Put;
        const Reference rc = qtlab::fdref::reference(c, false), rp = qtlab::fdref::reference(pp, false);
        const double parity = c.spot * std::exp(-c.dividend * c.expiry) - c.strike * std::exp(-c.rate * c.expiry);
        const double dev = std::fabs(rc.euro.v_r - rp.euro.v_r - parity);
        std::printf("  I-PCP %-48s |C-P-parity|=%.2e\n", label(c).c_str(), dev);
        CHECK(dev <= 1e-6 * c.spot);
    }
    // I-LB (all nodes, all levels), I-ZDC, I-PUT0.
    const Params lb_pts[] = {mk(Type::Put, 100, 100, 1.0, 0.25, 0.05, 0.05), mk(Type::Call, 100, 100, 1.0, 0.25, 0.0, 0.025),
                             mk(Type::Put, 100, 120, 0.25, 0.2, 0.05, 0.0),  mk(Type::Call, 100, 80, 2.0, 0.4, 0.02, 0.08)};
    std::vector<Reference> lr(sizeof(lb_pts) / sizeof(lb_pts[0]));
    parallel_for(lr.size(), [&](std::size_t i) { lr[i] = qtlab::fdref::reference(lb_pts[i], false); });
    for (std::size_t i = 0; i < lr.size(); ++i) {
        const double S = lb_pts[i].spot;
        std::printf("  I-LB  %-48s min(V-intrinsic)=%.2e min(V-European)=%.2e\n", label(lb_pts[i]).c_str(),
                    lr[i].lb_min_vs_intrinsic, lr[i].lb_min_vs_european);
        CHECK_MSG(lr[i].lb_min_vs_intrinsic >= 0.0, label(lb_pts[i]) << " intrinsic margin " << lr[i].lb_min_vs_intrinsic);
        CHECK_MSG(lr[i].lb_min_vs_european >= -1e-10 * S, label(lb_pts[i]) << " european margin " << lr[i].lb_min_vs_european);
    }
    const Params zdc[] = {mk(Type::Call, 100, 100, 1.0, 0.25, 0.05, 0.0), mk(Type::Call, 100, 90, 0.5, 0.3, 0.0, 0.0),
                          mk(Type::Call, 100, 110, 2.0, 0.2, 0.02, -0.01)};
    const Params put0[] = {mk(Type::Put, 100, 100, 1.0, 0.25, 0.0, 0.03), mk(Type::Put, 100, 110, 0.5, 0.3, -0.01, 0.0),
                           mk(Type::Put, 100, 95, 2.0, 0.2, -0.02, 0.02)};
    std::vector<Reference> zr(6);
    parallel_for(6, [&](std::size_t i) { zr[i] = qtlab::fdref::reference(i < 3 ? zdc[i] : put0[i - 3], false); });
    for (std::size_t i = 0; i < 6; ++i) {
        const Params& p = i < 3 ? zdc[i] : put0[i - 3];
        const double d = std::fabs(zr[i].price.v_r - zr[i].euro.v_r);
        std::printf("  %s %-48s |Amer-Euro|=%.2e central early-exercise nodes=%d\n", i < 3 ? "I-ZDC " : "I-PUT0", label(p).c_str(), d,
                    zr[i].central_early_exercise_nodes);
        CHECK_MSG(d <= 1e-8 * p.spot, label(p) << " |Amer-Euro| " << d);
        CHECK_MSG(zr[i].central_early_exercise_nodes == 0, label(p) << " central exercise nodes " << zr[i].central_early_exercise_nodes);
    }
    // I-SYM: McDonald-Schroder C(S,K,r,q) = P(K,S,q,r), American.
    const Params sym_c[] = {mk(Type::Call, 100, 100, 1.0, 0.25, 0.03, 0.07), mk(Type::Call, 120, 100, 0.5, 0.3, 0.02, 0.08)};
    for (const Params& c : sym_c) {
        const Params pp = mk(Type::Put, c.strike, c.spot, c.expiry, c.sigma, c.dividend, c.rate);
        Reference rc, rp;
        std::thread th([&]() { rc = qtlab::fdref::reference(c, false); });
        rp = qtlab::fdref::reference(pp, false);
        th.join();
        const double d = std::fabs(rc.price.v_r - rp.price.v_r), tol = 2.0 * std::max(rc.price.e_ref, rp.price.e_ref);
        std::printf("  I-SYM %-48s |C-P'|=%.2e tol=%.2e\n", label(c).c_str(), d, tol);
        CHECK_MSG(d <= tol + 1e-9, label(c) << " symmetry " << d << " tol " << tol);
    }
    // I-MONO: American price is non-decreasing in sigma on L3.
    const Params mono[] = {mk(Type::Put, 100, 105, 0.5, 0.10, 0.05, 0.02), mk(Type::Call, 100, 95, 1.0, 0.10, 0.02, 0.06)};
    for (const Params& base : mono) {
        const double W = qtlab::fdref::half_width(mk(base.type, base.spot, base.strike, base.expiry, 0.60, base.rate, base.dividend));
        double prev = -1.0;
        double worst = 0.0;
        for (int k = 0; k <= 6; ++k) {
            Params p = base;
            p.sigma = base.sigma + 0.01 * k * 5;   // 0.10, 0.15, ..., 0.40
            const auto sr = qtlab::fdref::solve(p, true, qtlab::fdref::Lcp::Psor, 800, 800, W);   // fixed grid across sigma
            const double v = sr.v[800];
            if (prev >= 0.0) worst = std::min(worst, v - prev);
            prev = v;
        }
        std::printf("  I-MONO %-47s min increment=%.2e\n", label(base).c_str(), worst);
        CHECK_MSG(worst >= -1e-8 * base.spot, label(base) << " non-monotone in sigma, worst " << worst);
    }
    // I-KINK (report only): T = 1/365, S = K.
    const Params kink = mk(Type::Put, 100, 100, 1.0 / 365.0, 0.2, 0.05, 0.0);
    const Reference rk = qtlab::fdref::reference(kink, true);
    std::printf("  I-KINK %-47s V_R=%.8f e_ref=%.2e gamma_R=%.4f finite=%d status=%s\n", label(kink).c_str(), rk.price.v_r,
                rk.price.e_ref, rk.gamma.v_r, static_cast<int>(std::isfinite(rk.gamma.v_r)), rk.status.c_str());
    CHECK(std::isfinite(rk.gamma.v_r) && std::isfinite(rk.price.v_r));
}

void test_solver_structure() {
    std::cout << "[solver structure]\n";
    // Two independent complementarity solvers agree on a standard point at every level.
    const Params p = mk(Type::Put, 100, 100, 1.0, 0.25, 0.05, 0.05);
    const double W = qtlab::fdref::half_width(p);
    const auto a = qtlab::fdref::solve(p, true, qtlab::fdref::Lcp::Psor, 200, 200, W);
    const auto b = qtlab::fdref::solve(p, true, qtlab::fdref::Lcp::BrennanSchwartz, 200, 200, W);
    double d = 0.0;
    for (std::size_t j = 0; j < a.v.size(); ++j) d = std::max(d, std::fabs(a.v[j] - b.v[j]));
    std::printf("  PSOR vs Brennan-Schwartz (put, L1): max diff %.2e, max sweeps %d, converged=%d\n", d, a.max_sweeps,
                static_cast<int>(a.converged));
    CHECK(a.converged && d <= 1e-9 * 100.0);
    const Params c = mk(Type::Call, 100, 100, 1.0, 0.25, 0.02, 0.08);
    const auto ca = qtlab::fdref::solve(c, true, qtlab::fdref::Lcp::Psor, 200, 200, qtlab::fdref::half_width(c));
    const auto cb = qtlab::fdref::solve(c, true, qtlab::fdref::Lcp::BrennanSchwartz, 200, 200, qtlab::fdref::half_width(c));
    double dc = 0.0;
    for (std::size_t j = 0; j < ca.v.size(); ++j) dc = std::max(dc, std::fabs(ca.v[j] - cb.v[j]));
    std::printf("  PSOR vs Brennan-Schwartz (call, L1): max diff %.2e\n", dc);
    CHECK(ca.converged && dc <= 1e-9 * 100.0);
    // Negative-rate M-matrix condition 1 + theta*dt*r > 0 (spec REV-OE-00-DOM): violated only for absurd steps.
    const Params neg = mk(Type::Put, 100, 100, 2.0, 0.2, -0.01, 0.0);
    CHECK(qtlab::fdref::solve(neg, true, qtlab::fdref::Lcp::Psor, 200, 200, qtlab::fdref::half_width(neg)).m_matrix_ok);
    Params bad = neg;
    bad.rate = -250.0;   // dt = 2/200 = 0.01 => 1 + 0.5*0.01*(-250) = -0.25 < 0 (flag unstable_m_matrix)
    CHECK(!qtlab::fdref::solve(bad, true, qtlab::fdref::Lcp::Psor, 200, 200, qtlab::fdref::half_width(bad)).m_matrix_ok);
    // Peclet number is reported at the requested level.
    const auto pe = qtlab::fdref::solve(p, true, qtlab::fdref::Lcp::Psor, 200, 200, W);
    CHECK(pe.peclet > 0.0 && pe.peclet < 1.0);

    // OE-20-CORR-R1 regression 1: high-vol long-dated call (HV_CALL_L3) per-node round_floor + Aitken hysteresis
    {
        const Params hv = mk(Type::Call, 100.0, 120.0, 2.0, 0.80, 0.05, 0.03);
        const Reference r = qtlab::fdref::reference(hv, false);
        std::printf("  HV_CALL_L3 call 100/120/2/0.80/0.05/0.03: status=%s lcp_max_diff=%.3e (tol %.3e) sweeps=%d\n",
                    r.status.c_str(), r.lcp_max_diff, 1e-9 * 120.0, r.max_sweeps);
        CHECK_MSG(r.lcp_ok && r.lcp_max_diff < 1e-9 * 120.0, "HV_CALL_L3 lcp_max_diff=" << r.lcp_max_diff);
        CHECK_MSG(r.status == "stable", "HV_CALL_L3 status=" << r.status);
    }

    // OE-20-CORR-R1 regression 2: MM_ZERO overflowing r*T=-400 early-aborts cleanly (no hang)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const Params mm = mk(Type::Put, 100.0, 100.0, 0.02, 0.20, -20000.0, 0.0);
        const Reference r = qtlab::fdref::reference(mm, true);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  MM_ZERO r=-20000,T=0.02: m_matrix_ok=%d status=%s elapsed=%.4fs\n",
                    static_cast<int>(r.m_matrix_ok), r.status.c_str(), sec);
        CHECK_MSG(!r.m_matrix_ok, "MM_ZERO should fail m_matrix_ok");
        CHECK_MSG(r.status.find("unstable_m_matrix") != std::string::npos, "MM_ZERO status=" << r.status);
        CHECK_MSG(sec < 2.0, "MM_ZERO early-abort took " << sec << "s");
    }

    // OE-20-CORR-R1 regression 3: domain & finiteness validation BEFORE exact_boundary short-circuit + solve/helpers
    {
        auto expect_ref_throws = [](const Params& bad_p, const char* tag) {
            bool threw = false;
            try { (void)qtlab::fdref::reference(bad_p, false); } catch (const std::invalid_argument&) { threw = true; }
            CHECK_MSG(threw, "reference() failed to throw for " << tag);
        };
        const double inf = std::numeric_limits<double>::infinity();
        expect_ref_throws(mk(Type::Put, -10.0, 100.0, 0.0, 0.2, 0.05, 0.0), "S=-10,T=0");
        expect_ref_throws(mk(Type::Put, 100.0, 0.0, 0.0, 0.2, 0.05, 0.0), "K=0,T=0");
        expect_ref_throws(mk(Type::Put, kNaN, 100.0, 0.0, 0.2, 0.05, 0.0), "S=NaN,T=0");
        expect_ref_throws(mk(Type::Put, 100.0, 100.0, -1.0, 0.0, 0.05, 0.0), "T=-1,sigma=0");
        expect_ref_throws(mk(Type::Put, 100.0, 100.0, 0.0, -0.2, 0.05, 0.0), "T=0,sigma=-0.2");
        expect_ref_throws(mk(Type::Put, inf, 100.0, 1.0, 0.2, 0.05, 0.0), "S=inf");
        expect_ref_throws(mk(Type::Put, 100.0, 100.0, 1.0, 0.2, kNaN, 0.0), "r=NaN");
        expect_ref_throws(mk(Type::Put, 100.0, 100.0, 1.0, 0.2, 0.05, inf), "q=inf");

        auto expect_solve_throws = [](const Params& sp, double sw, const char* tag) {
            bool threw = false;
            try { (void)qtlab::fdref::solve(sp, true, qtlab::fdref::Lcp::Psor, 20, 20, sw); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK_MSG(threw, "solve() failed to throw for " << tag);
        };
        expect_solve_throws(mk(Type::Put, inf, 100.0, 1.0, 0.2, 0.05, 0.0), 2.0, "solve S=inf");
        expect_solve_throws(mk(Type::Put, 100.0, 100.0, 1.0, 0.2, kNaN, 0.0), 2.0, "solve r=NaN");
        expect_solve_throws(mk(Type::Put, 100.0, 100.0, 1.0, 0.2, 0.05, inf), 2.0, "solve q=inf");
        expect_solve_throws(p, 0.0, "solve W=0");
        expect_solve_throws(p, kNaN, "solve W=NaN");
        expect_solve_throws(p, -1.0, "solve W=-1");

        bool bsm_threw = false;
        try { (void)qtlab::fdref::bsm_price(mk(Type::Call, -1.0, 100.0, 1.0, 0.2, 0.05, 0.0)); }
        catch (const std::invalid_argument&) { bsm_threw = true; }
        CHECK(bsm_threw);

        bool zv_threw = false;
        try { (void)qtlab::fdref::zero_vol_american(mk(Type::Put, 100.0, 100.0, -1.0, 0.0, 0.05, 0.0)); }
        catch (const std::invalid_argument&) { zv_threw = true; }
        CHECK(zv_threw);
    }

    // OE-20-CORR-R1 regression 4: JSON escaping for special characters in id/error
    CHECK(json_escape("bad\"id") == "bad\\\"id");
    CHECK(json_escape("a\\b\nc") == "a\\\\b\\nc");
}

void test_representative_subset() {
    std::cout << "[representative benchmark subset: three-level reference]\n";
    const Params pts[] = {
        mk(Type::Put, 100, 100, 1.0, 0.20, 0.05, 0.0),       mk(Type::Put, 100, 110, 0.25, 0.40, 0.03, 0.07),
        mk(Type::Call, 100, 90, 1.0, 0.20, 0.03, 0.07),      mk(Type::Put, 100, 90, 2.0, 0.80, 0.0, 0.0),
        mk(Type::Call, 100, 100, 30.0 / 365.0, 0.20, 0.02, 0.08), mk(Type::Put, 100, 100, 7.0 / 365.0, 0.40, -0.01, 0.0),
        mk(Type::Put, 100, 108, 1.0, 0.10, 0.05, 0.0),       mk(Type::Put, 100, 120, 1.0 / 365.0, 0.20, 0.05, 0.03),
    };
    std::vector<Reference> refs(sizeof(pts) / sizeof(pts[0]));
    parallel_for(refs.size(), [&](std::size_t i) { refs[i] = qtlab::fdref::reference(pts[i], true); });
    for (std::size_t i = 0; i < refs.size(); ++i) {
        const Reference& r = refs[i];
        std::printf("  %-50s V1=%.8f V2=%.8f V3=%.8f V_R=%.8f e_ref=%.2e p=%.2f vega_R=%.6f %s sweeps=%d\n",
                    label(pts[i]).c_str(), r.price.v[0], r.price.v[1], r.price.v[2], r.price.v_r, r.price.e_ref,
                    r.price.order, r.vega.v_r, r.status.c_str(), r.max_sweeps);
        CHECK_MSG(std::isfinite(r.price.v_r) && r.price.v_r >= r.intrinsic - 1e-9, label(pts[i]));
        CHECK_MSG(r.psor_converged && r.lcp_ok && r.m_matrix_ok, label(pts[i]) << " " << r.status);
    }
    // OE-10 named case (S=100, K=108, T=1, r=5%, q=0, sigma=10%): hypothesis H-OE20-3 evidence (reported only here).
    std::printf("  named case V_R - 8.0 = %+.3e (e_ref = %.2e)\n", refs[6].price.v_r - 8.0, refs[6].price.e_ref);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--ref-batch") return run_driver();
    if (argc >= 2) {
        std::cerr << "usage: test_oe20_benchmark [--ref-batch]\n";
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    try {
        test_solver_structure();
        test_quantlib_vectors();
        test_invariants();
        test_representative_subset();
    } catch (const std::exception& e) {
        std::cerr << "unexpected exception: " << e.what() << std::endl;
        ++g_failures;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "test_oe20_benchmark: " << g_checks << " checks, " << g_failures << " failures (" << sec << " s)" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
