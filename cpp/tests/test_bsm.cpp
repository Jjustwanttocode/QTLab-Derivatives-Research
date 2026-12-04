// Unit, reference, finite-difference, boundary, and CLI subprocess tests for qtlab BSM.
// Plain assert-style harness (no external framework); exits non-zero on any failure.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#endif

#include "qtlab/bsm.hpp"

#ifndef BSM_CLI_PATH
#error "BSM_CLI_PATH must be defined by the build system"
#endif

using qtlab::BsmResult;
using qtlab::OptionType;
using qtlab::bsm_evaluate;

namespace {

int g_checks = 0;
int g_failures = 0;

void report_failure(const char* file, int line, const std::string& message) {
    ++g_failures;
    std::cerr << file << ":" << line << ": FAIL: " << message << std::endl;
}

#define CHECK(cond)                                                      \
    do {                                                                 \
        ++g_checks;                                                      \
        if (!(cond)) report_failure(__FILE__, __LINE__, #cond);          \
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

template <typename Fn>
bool throws_invalid_argument(Fn fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

#define CHECK_THROWS_INVALID(expr)                                         \
    do {                                                                   \
        ++g_checks;                                                        \
        if (!throws_invalid_argument([&]() { (void)(expr); }))             \
            report_failure(__FILE__, __LINE__, "expected invalid_argument: " #expr); \
    } while (0)

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

BsmResult call(double S, double K, double T, double r, double q, double s) {
    return bsm_evaluate(OptionType::Call, S, K, T, r, q, s);
}
BsmResult put(double S, double K, double T, double r, double q, double s) {
    return bsm_evaluate(OptionType::Put, S, K, T, r, q, s);
}

// ---------------------------------------------------------------------------
// Reference vectors from docs/m1_math_reference.md section 5.
// ---------------------------------------------------------------------------
struct RefCase {
    const char* name;
    double S, K, T, r, q, sigma;
    double call_price, call_delta, put_price, put_delta, gamma, vega;
};

const RefCase kRefCases[] = {
    {"A", 100, 100, 1.0, 0.05, 0.0, 0.20, 10.450583572185565, 0.6368306511756191,
     5.573526022256971, -0.3631693488243809, 0.018762017345846895, 0.3752403469169379},
    {"B", 100, 100, 1.0, 0.05, 0.02, 0.20, 9.227005508154036, 0.586851146134764,
     6.330080627549918, -0.3933475271719913, 0.018950578755008718, 0.37901157510017436},
    {"C", 110, 100, 0.5, 0.04, 0.03, 0.25, 13.574708003620856, 0.7329555298407906,
     3.232261977959478, -0.252156409762272, 0.016299735435412955, 0.246533498460621},
};

void test_reference_vectors() {
    for (const RefCase& c : kRefCases) {
        const BsmResult cr = call(c.S, c.K, c.T, c.r, c.q, c.sigma);
        const BsmResult pr = put(c.S, c.K, c.T, c.r, c.q, c.sigma);
        CHECK_NEAR(cr.price, c.call_price, 1e-12);
        CHECK_NEAR(cr.delta, c.call_delta, 1e-12);
        CHECK_NEAR(cr.gamma, c.gamma, 1e-12);
        CHECK_NEAR(cr.vega, c.vega, 1e-12);
        CHECK_NEAR(pr.price, c.put_price, 1e-12);
        CHECK_NEAR(pr.delta, c.put_delta, 1e-12);
        CHECK_NEAR(pr.gamma, c.gamma, 1e-12);
        CHECK_NEAR(pr.vega, c.vega, 1e-12);
        CHECK(cr.warnings.empty() && pr.warnings.empty());
    }
    // Golden acceptance example, rounded values quoted in the task.
    const BsmResult g = call(100, 100, 1, 0.05, 0.0, 0.20);
    CHECK_NEAR(g.price, 10.4506, 5e-5);
    CHECK_NEAR(put(100, 100, 1, 0.05, 0.0, 0.20).price, 5.5735, 5e-5);
}

// ---------------------------------------------------------------------------
// Independent numerical reference: discounted expected payoff under the
// risk-neutral lognormal density, integrated by composite Simpson. Uses neither
// the normal CDF nor d1/d2, so it cross-checks the closed form independently.
//   V = e^{-rT} * integral payoff(S exp((r-q-s^2/2)T + s sqrt(T) z)) phi(z) dz
// The payoff kink sits at z* (S_T == K); we integrate each smooth piece separately.
// ---------------------------------------------------------------------------
double simpson(const std::function<double(double)>& f, double a, double b, int n) {
    if (n % 2 != 0) ++n;
    const double h = (b - a) / n;
    double sum = f(a) + f(b);
    for (int i = 1; i < n; ++i) sum += f(a + i * h) * ((i % 2) ? 4.0 : 2.0);
    return sum * h / 3.0;
}

double quadrature_price(bool is_call, double S, double K, double T, double r, double q,
                        double sigma) {
    const double sq = std::sqrt(T);
    const double mu = (r - q - 0.5 * sigma * sigma) * T;
    const double z_star = (std::log(K / S) - mu) / (sigma * sq);
    const double z_lo = -14.0, z_hi = 14.0;
    const double inv_sqrt_2pi = 0.3989422804014327;
    auto density = [](double z, double c) { return c * std::exp(-0.5 * z * z); };
    auto spot_T = [&](double z) { return S * std::exp(mu + sigma * sq * z); };
    double integral = 0.0;
    if (is_call) {
        if (z_star < z_hi) {
            const double a = std::max(z_star, z_lo);
            integral = simpson([&](double z) { return (spot_T(z) - K) * density(z, inv_sqrt_2pi); },
                               a, z_hi, 40000);
        }
    } else {
        if (z_star > z_lo) {
            const double b = std::min(z_star, z_hi);
            integral = simpson([&](double z) { return (K - spot_T(z)) * density(z, inv_sqrt_2pi); },
                               z_lo, b, 40000);
        }
    }
    return std::exp(-r * T) * integral;
}

void test_quadrature_reference() {
    struct Q { double S, K, T, r, q, sigma; };
    const Q cases[] = {
        {100, 100, 1.0, 0.05, 0.00, 0.20},   // Case A
        {100, 100, 1.0, 0.05, 0.02, 0.20},   // Case B
        {110, 100, 0.5, 0.04, 0.03, 0.25},   // Case C
        {80, 100, 0.25, 0.01, 0.04, 0.35},   // OTM call / ITM put
        {120, 100, 2.0, -0.01, 0.00, 0.15},  // negative rate
        {100, 130, 0.1, 0.03, 0.02, 0.40},   // short, deep OTM call
        {50, 45, 3.0, 0.06, 0.05, 0.60},     // long, high vol
    };
    for (const Q& c : cases) {
        const double qc = quadrature_price(true, c.S, c.K, c.T, c.r, c.q, c.sigma);
        const double qp = quadrature_price(false, c.S, c.K, c.T, c.r, c.q, c.sigma);
        CHECK_NEAR(call(c.S, c.K, c.T, c.r, c.q, c.sigma).price, qc, 1e-9);
        CHECK_NEAR(put(c.S, c.K, c.T, c.r, c.q, c.sigma).price, qp, 1e-9);
    }
}

// ---------------------------------------------------------------------------
// Put-call parity with dividends across a grid.
// ---------------------------------------------------------------------------
void test_put_call_parity_grid() {
    const double spots[] = {100.0, 37.5};
    const double strikes[] = {50, 80, 100, 120, 200};
    const double rates[] = {-0.02, 0.0, 0.03, 0.08};
    const double divs[] = {0.0, 0.02, 0.05};
    const double expiries[] = {1.0 / 365.0, 0.25, 1.0, 5.0};
    const double vols[] = {0.1, 0.3, 0.8};
    int combos = 0;
    for (double S : spots)
        for (double K : strikes)
            for (double r : rates)
                for (double q : divs)
                    for (double T : expiries)
                        for (double s : vols) {
                            const double c = call(S, K, T, r, q, s).price;
                            const double p = put(S, K, T, r, q, s).price;
                            const double rhs = S * std::exp(-q * T) - K * std::exp(-r * T);
                            const double scale = std::max(1.0, std::max(S, K));
                            CHECK_NEAR(c - p, rhs, 1e-13 * scale);
                            ++combos;
                        }
    CHECK(combos == 2 * 5 * 4 * 3 * 4 * 3);
}

// ---------------------------------------------------------------------------
// Central finite-difference Greek checks (tolerances per math reference section 7).
// ---------------------------------------------------------------------------
void test_finite_difference_greeks() {
    struct G { double S, K, T, r, q, sigma; };
    const G cases[] = {
        {100, 100, 1.0, 0.05, 0.00, 0.20}, {100, 100, 1.0, 0.05, 0.02, 0.20},
        {110, 100, 0.5, 0.04, 0.03, 0.25}, {80, 100, 0.25, 0.01, 0.04, 0.35},
        {120, 100, 2.0, -0.01, 0.00, 0.15}, {100, 105, 0.75, 0.03, 0.01, 0.30},
        {60, 55, 1.5, -0.02, 0.03, 0.45},
    };
    const double hS = 1e-4, hv = 1e-5;
    for (const G& c : cases) {
        for (OptionType type : {OptionType::Call, OptionType::Put}) {
            auto price = [&](double S, double s) {
                return bsm_evaluate(type, S, c.K, c.T, c.r, c.q, s).price;
            };
            const BsmResult an = bsm_evaluate(type, c.S, c.K, c.T, c.r, c.q, c.sigma);
            const double fd_delta =
                (price(c.S + hS, c.sigma) - price(c.S - hS, c.sigma)) / (2.0 * hS);
            const double fd_gamma = (price(c.S + hS, c.sigma) - 2.0 * price(c.S, c.sigma) +
                                     price(c.S - hS, c.sigma)) /
                                    (hS * hS);
            const double fd_vega =
                0.01 * (price(c.S, c.sigma + hv) - price(c.S, c.sigma - hv)) / (2.0 * hv);
            CHECK_NEAR(fd_delta, an.delta, 1e-8);
            CHECK_NEAR(fd_gamma, an.gamma, 1e-5);
            CHECK_NEAR(fd_vega, an.vega, 1e-8);
        }
        // Delta parity: delta_C - delta_P = e^{-qT}.
        CHECK_NEAR(call(c.S, c.K, c.T, c.r, c.q, c.sigma).delta -
                       put(c.S, c.K, c.T, c.r, c.q, c.sigma).delta,
                   std::exp(-c.q * c.T), 1e-13);
    }
}

// ---------------------------------------------------------------------------
// Boundary semantics (docs/m1_spec.md section 2.5).
// ---------------------------------------------------------------------------
void test_expiry_boundary() {
    // S > K
    BsmResult c = call(110, 100, 0.0, 0.05, 0.02, 0.3);
    BsmResult p = put(110, 100, 0.0, 0.05, 0.02, 0.3);
    CHECK(c.price == 10.0 && c.delta == 1.0 && c.gamma == 0.0 && c.vega == 0.0 && c.warnings.empty());
    CHECK(p.price == 0.0 && p.delta == 0.0 && p.gamma == 0.0 && p.vega == 0.0 && p.warnings.empty());
    // S < K
    c = call(90, 100, 0.0, 0.05, 0.02, 0.3);
    p = put(90, 100, 0.0, 0.05, 0.02, 0.3);
    CHECK(c.price == 0.0 && c.delta == 0.0 && c.gamma == 0.0 && c.vega == 0.0 && c.warnings.empty());
    CHECK(p.price == 10.0 && p.delta == -1.0 && p.gamma == 0.0 && p.vega == 0.0 && p.warnings.empty());
    // S == K kink (also with sigma == 0: T == 0 rule applies)
    for (double sigma : {0.3, 0.0}) {
        for (OptionType type : {OptionType::Call, OptionType::Put}) {
            const BsmResult k = bsm_evaluate(type, 100, 100, 0.0, 0.05, 0.02, sigma);
            CHECK(k.price == 0.0);
            CHECK(std::isnan(k.delta));
            CHECK(std::isnan(k.gamma));
            CHECK(k.vega == 0.0);
            CHECK(k.warnings.size() == 1 && !k.warnings[0].empty());
        }
    }
    // T == 0 with sigma == 0 away from the kink.
    c = call(110, 100, 0.0, 0.05, 0.0, 0.0);
    CHECK(c.price == 10.0 && c.delta == 1.0 && c.vega == 0.0);
}

void test_zero_vol_boundary() {
    // Case from the math reference: S=K=100, r=0.05, q=0, T=1, sigma=0 is NOT a kink.
    const double k_disc = 100.0 * std::exp(-0.05);
    BsmResult c = call(100, 100, 1.0, 0.05, 0.0, 0.0);
    BsmResult p = put(100, 100, 1.0, 0.05, 0.0, 0.0);
    CHECK_NEAR(c.price, 100.0 - k_disc, 1e-13);
    CHECK_NEAR(c.price, 4.877057549928594, 1e-12);
    CHECK(c.delta == 1.0 && c.gamma == 0.0 && c.vega == 0.0 && c.warnings.empty());
    CHECK(p.price == 0.0 && p.delta == 0.0 && p.gamma == 0.0 && p.vega == 0.0 && p.warnings.empty());

    // F_disc < K_disc.
    c = call(90, 100, 1.0, 0.0, 0.0, 0.0);
    p = put(90, 100, 1.0, 0.0, 0.0, 0.0);
    CHECK(c.price == 0.0 && c.delta == 0.0 && c.gamma == 0.0 && c.vega == 0.0 && c.warnings.empty());
    CHECK_NEAR(p.price, 10.0, 1e-13);
    CHECK_NEAR(p.delta, -1.0, 1e-15);
    CHECK(p.gamma == 0.0 && p.vega == 0.0 && p.warnings.empty());

    // With dividends delta carries e^{-qT}.
    c = call(100, 90, 2.0, 0.0, 0.03, 0.0);
    CHECK_NEAR(c.delta, std::exp(-0.06), 1e-15);
    p = put(100, 120, 2.0, 0.0, 0.03, 0.0);
    CHECK_NEAR(p.delta, -std::exp(-0.06), 1e-15);

    // Exact kink: S == K, r == q.
    for (OptionType type : {OptionType::Call, OptionType::Put}) {
        const BsmResult k = bsm_evaluate(type, 100, 100, 1.0, 0.03, 0.03, 0.0);
        CHECK(k.price == 0.0);
        CHECK(std::isnan(k.delta) && std::isnan(k.gamma) && std::isnan(k.vega));
        CHECK(k.warnings.size() == 1 && !k.warnings[0].empty());
    }
    // Kink via rounding: S*exp(-qT) vs K*exp(-rT) agree to ~1 ulp but are not bit-equal.
    const double T = 0.7, rate = 0.0371, div = 0.0123;
    const double K = 100.0 * std::exp(-div * T) / std::exp(-rate * T);  // F_disc ~= K_disc
    const BsmResult k = call(100, K, T, rate, div, 0.0);
    CHECK(std::isnan(k.delta) && std::isnan(k.gamma) && std::isnan(k.vega));
    CHECK(!k.warnings.empty());
    // Just outside the 1e-14 tolerance: not a kink.
    const BsmResult out = call(100, 100.0 * (1.0 + 1e-12), 1.0, 0.0, 0.0, 0.0);
    CHECK(!std::isnan(out.delta) && out.delta == 0.0 && out.vega == 0.0 && out.warnings.empty());
}

void test_interior_extremes() {
    // Deep ITM/OTM must saturate gracefully rather than produce NaN.
    const BsmResult deep_itm = call(1000, 1, 0.01, 0.0, 0.0, 0.05);
    CHECK_NEAR(deep_itm.delta, 1.0, 1e-15);
    CHECK_NEAR(deep_itm.gamma, 0.0, 1e-300);
    const BsmResult deep_otm = call(1, 1000, 0.01, 0.0, 0.0, 0.05);
    CHECK(deep_otm.price == 0.0 && deep_otm.delta == 0.0 && deep_otm.vega == 0.0);
    CHECK_NEAR(put(1, 1000, 0.01, 0.0, 0.0, 0.05).price, 999.0, 1e-12);
    // Tiny positive sigma, not a kink.
    const BsmResult tiny = call(110, 100, 1.0, 0.0, 0.0, 1e-8);
    CHECK_NEAR(tiny.price, 10.0, 1e-9);
    CHECK_NEAR(tiny.delta, 1.0, 1e-15);
}

// ---------------------------------------------------------------------------
// Domain validation.
// ---------------------------------------------------------------------------
void test_invalid_inputs() {
    CHECK_THROWS_INVALID(call(kNaN, 100, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, kNaN, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, 100, kNaN, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, 100, 1, kNaN, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, 100, 1, 0.05, kNaN, 0.2));
    CHECK_THROWS_INVALID(call(100, 100, 1, 0.05, 0, kNaN));
    CHECK_THROWS_INVALID(call(kInf, 100, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, -kInf, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, 100, kInf, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, 100, 1, kInf, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, 100, 1, 0.05, -kInf, 0.2));
    CHECK_THROWS_INVALID(call(100, 100, 1, 0.05, 0, kInf));
    CHECK_THROWS_INVALID(call(0.0, 100, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(-1.0, 100, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, 0.0, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, -5.0, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, 100, -0.001, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(call(100, 100, 1, 0.05, 0, -0.2));
    CHECK_THROWS_INVALID(call(100, 100, 0.0, 0.05, 0, -0.2));  // T == 0 still validates sigma
    CHECK_THROWS_INVALID(bsm_evaluate(std::string("straddle"), 100, 100, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(bsm_evaluate(std::string("Call"), 100, 100, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(bsm_evaluate(std::string(""), 100, 100, 1, 0.05, 0, 0.2));
    CHECK_THROWS_INVALID(qtlab::parse_option_type("CALL"));
    CHECK_THROWS_INVALID(call(100, 100, 1, -1e5, 0, 0.2));  // exp overflow -> non-finite
    CHECK(!throws_invalid_argument([] { (void)bsm_evaluate(std::string("put"), 100, 100, 1, -0.01, 0.01, 0.2); }));
}

// ---------------------------------------------------------------------------
// Minimal strict JSON (RFC 8259) parser used to validate CLI output.
// ---------------------------------------------------------------------------
struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
    const Json* get(const std::string& key) const {
        for (const auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}
    bool parse(Json& out) {
        try {
            skip_ws();
            out = value();
            skip_ws();
            return pos_ == s_.size();
        } catch (const std::exception&) {
            return false;
        }
    }

private:
    const std::string& s_;
    size_t pos_ = 0;
    [[noreturn]] void fail() { throw std::runtime_error("json"); }
    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) ++pos_;
    }
    char peek() { if (pos_ >= s_.size()) fail(); return s_[pos_]; }
    void expect(char c) { if (peek() != c) fail(); ++pos_; }
    void literal(const char* lit) {
        for (const char* p = lit; *p; ++p) expect(*p);
    }
    Json value() {
        Json j;
        const char c = peek();
        if (c == '{') {
            ++pos_; j.kind = Json::Object; skip_ws();
            if (peek() == '}') { ++pos_; return j; }
            for (;;) {
                skip_ws();
                std::string key = string_token();
                skip_ws(); expect(':'); skip_ws();
                j.obj.emplace_back(key, value());
                skip_ws();
                if (peek() == ',') { ++pos_; continue; }
                expect('}');
                return j;
            }
        }
        if (c == '[') {
            ++pos_; j.kind = Json::Array; skip_ws();
            if (peek() == ']') { ++pos_; return j; }
            for (;;) {
                skip_ws();
                j.arr.push_back(value());
                skip_ws();
                if (peek() == ',') { ++pos_; continue; }
                expect(']');
                return j;
            }
        }
        if (c == '"') { j.kind = Json::String; j.str = string_token(); return j; }
        if (c == 't') { literal("true"); j.kind = Json::Bool; j.b = true; return j; }
        if (c == 'f') { literal("false"); j.kind = Json::Bool; j.b = false; return j; }
        if (c == 'n') { literal("null"); j.kind = Json::Null; return j; }
        j.kind = Json::Number; j.num = number_token();
        return j;
    }
    std::string string_token() {
        expect('"');
        std::string out;
        for (;;) {
            if (pos_ >= s_.size()) fail();
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20) fail();
            if (c == '\\') {
                const char e = peek(); ++pos_;
                switch (e) {
                    case '"': out += '"'; break; case '\\': out += '\\'; break;
                    case '/': out += '/'; break; case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break; case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break; case 't': out += '\t'; break;
                    case 'u':
                        for (int i = 0; i < 4; ++i) {
                            if (!std::isxdigit(static_cast<unsigned char>(peek()))) fail();
                            ++pos_;
                        }
                        out += '?';
                        break;
                    default: fail();
                }
            } else {
                out += static_cast<char>(c);
            }
        }
    }
    double number_token() {
        const size_t start = pos_;
        if (peek() == '-') ++pos_;
        if (peek() == '0') { ++pos_; }
        else if (peek() >= '1' && peek() <= '9') { while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_; }
        else fail();
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (!(pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])))) fail();
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (!(pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])))) fail();
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        return std::strtod(s_.substr(start, pos_ - start).c_str(), nullptr);
    }
};

// ---------------------------------------------------------------------------
// CLI subprocess helpers.
// ---------------------------------------------------------------------------
struct CliRun {
    int exit_code = -1;
    std::string out;
};

CliRun run_cli(const std::string& args) {
    std::string cmd = std::string("\"") + BSM_CLI_PATH + "\" " + args;
#ifdef _WIN32
    cmd = "\"" + cmd + "\"";  // cmd.exe /c strips one outer quote pair
    FILE* pipe = _popen(cmd.c_str(), "r");
#else
    FILE* pipe = popen(cmd.c_str(), "r");
#endif
    CliRun run;
    if (!pipe) return run;
    char buf[512];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) run.out.append(buf, n);
#ifdef _WIN32
    run.exit_code = _pclose(pipe);
#else
    const int status = pclose(pipe);
    run.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    return run;
}

// Strip exactly one trailing newline (LF or CRLF); the rest must be single-line.
bool single_line(std::string& s) {
    if (!s.empty() && s.back() == '\n') s.pop_back(); else return false;
    if (!s.empty() && s.back() == '\r') s.pop_back();
    return s.find('\n') == std::string::npos && s.find('\r') == std::string::npos;
}

const char* kGoldenArgs =
    "--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2";

void expect_cli_error(const std::string& args, const char* label) {
    CliRun run = run_cli(args);
    ++g_checks;
    if (run.exit_code != 2) {
        report_failure(__FILE__, __LINE__, std::string(label) + ": exit code " + std::to_string(run.exit_code) + " != 2");
        return;
    }
    if (!single_line(run.out)) { report_failure(__FILE__, __LINE__, std::string(label) + ": not single-line"); return; }
    Json j;
    ++g_checks;
    if (!JsonParser(run.out).parse(j) || j.kind != Json::Object) {
        report_failure(__FILE__, __LINE__, std::string(label) + ": invalid JSON: " + run.out);
        return;
    }
    const Json* ok = j.get("ok");
    const Json* err = j.get("error");
    CHECK(ok && ok->kind == Json::Bool && !ok->b);
    CHECK(err && err->kind == Json::String && !err->str.empty());
    CHECK(j.obj.size() == 2);
}

void test_cli_golden() {
    CliRun run = run_cli(kGoldenArgs);
    CHECK(run.exit_code == 0);
    CHECK(single_line(run.out));
    const std::string prefix =
        "{\"ok\":true,\"inputs\":{\"type\":\"call\",\"spot\":100.0,\"strike\":100.0,"
        "\"expiry\":1.0,\"rate\":0.05,\"dividend\":0.0,\"vol\":0.2},\"price\":";
    const std::string suffix = ",\"vega_unit\":\"per_0.01_vol\",\"warnings\":[]}";
    CHECK(run.out.compare(0, prefix.size(), prefix) == 0);
    CHECK(run.out.size() > suffix.size() &&
          run.out.compare(run.out.size() - suffix.size(), suffix.size(), suffix) == 0);
    Json j;
    CHECK(JsonParser(run.out).parse(j));
    if (j.kind != Json::Object) return;
    CHECK(j.get("ok") && j.get("ok")->b);
    CHECK_NEAR(j.get("price")->num, 10.450583572185565, 1e-12);
    CHECK_NEAR(j.get("delta")->num, 0.6368306511756191, 1e-12);
    CHECK_NEAR(j.get("gamma")->num, 0.018762017345846895, 1e-12);
    CHECK_NEAR(j.get("vega")->num, 0.3752403469169379, 1e-12);
    CHECK(j.get("vega_unit")->str == "per_0.01_vol");
    CHECK(j.get("warnings")->kind == Json::Array && j.get("warnings")->arr.empty());
    const Json* in = j.get("inputs");
    CHECK(in && in->get("type")->str == "call" && in->get("spot")->num == 100.0 && in->get("vol")->num == 0.2);
}

void test_cli_order_dividend_and_roundtrip() {
    // Arbitrary flag order + Case B dividend; full-precision round trip vs library.
    CliRun run = run_cli("--vol 0.2 --dividend 0.02 --rate 0.05 --expiry 1 --strike 100 --spot 100 --type put");
    CHECK(run.exit_code == 0);
    CHECK(single_line(run.out));
    Json j;
    CHECK(JsonParser(run.out).parse(j));
    if (j.kind != Json::Object) return;
    const BsmResult lib = put(100, 100, 1, 0.05, 0.02, 0.2);
    CHECK(j.get("price")->num == lib.price);  // shortest round-trip serialization is exact
    CHECK(j.get("delta")->num == lib.delta);
    CHECK(j.get("gamma")->num == lib.gamma);
    CHECK(j.get("vega")->num == lib.vega);
    CHECK_NEAR(j.get("price")->num, 6.330080627549918, 1e-12);
    // Negative rate/dividend and exponent notation are accepted.
    run = run_cli("--type call --spot 1e2 --strike 100 --expiry 3E-1 --rate -0.01 --dividend -0.005 --vol 2e-1");
    CHECK(run.exit_code == 0);
    CHECK(JsonParser(run.out).parse(j));
    // Number formatting across magnitudes must stay valid JSON and round-trip exactly.
    run = run_cli("--type call --spot 123456789.125 --strike 0.0001 --expiry 0.0821917808219178 --rate 0.04 --dividend 0 --vol 0.35");
    CHECK(run.exit_code == 0);
    CHECK(single_line(run.out));
    CHECK(JsonParser(run.out).parse(j));
    if (j.kind == Json::Object) {
        const Json* in = j.get("inputs");
        CHECK(in && in->get("spot")->num == 123456789.125 && in->get("strike")->num == 0.0001 &&
              in->get("expiry")->num == 0.0821917808219178);
    }
}

void test_cli_boundaries_null() {
    CliRun run = run_cli("--type call --spot 100 --strike 100 --expiry 0 --rate 0.05 --dividend 0 --vol 0.2");
    CHECK(run.exit_code == 0);
    single_line(run.out);
    Json j;
    CHECK(JsonParser(run.out).parse(j));
    if (j.kind == Json::Object) {
        CHECK(j.get("price")->num == 0.0);
        CHECK(j.get("delta")->kind == Json::Null);
        CHECK(j.get("gamma")->kind == Json::Null);
        CHECK(j.get("vega")->kind == Json::Number && j.get("vega")->num == 0.0);
        CHECK(j.get("warnings")->arr.size() == 1 && !j.get("warnings")->arr[0].str.empty());
    }
    run = run_cli("--type put --spot 100 --strike 100 --expiry 1 --rate 0.03 --dividend 0.03 --vol 0");
    CHECK(run.exit_code == 0);
    single_line(run.out);
    CHECK(JsonParser(run.out).parse(j));
    if (j.kind == Json::Object) {
        CHECK(j.get("delta")->kind == Json::Null);
        CHECK(j.get("gamma")->kind == Json::Null);
        CHECK(j.get("vega")->kind == Json::Null);
        CHECK(j.get("warnings")->arr.size() == 1);
    }
    run = run_cli("--type put --spot 90 --strike 100 --expiry 1 --rate 0 --dividend 0 --vol 0");
    CHECK(run.exit_code == 0);
    single_line(run.out);
    CHECK(JsonParser(run.out).parse(j));
    if (j.kind == Json::Object) {
        CHECK_NEAR(j.get("price")->num, 10.0, 1e-13);
        CHECK_NEAR(j.get("delta")->num, -1.0, 1e-15);
        CHECK(j.get("gamma")->num == 0.0 && j.get("vega")->num == 0.0);
        CHECK(j.get("warnings")->arr.empty());
    }
}

void test_cli_errors() {
    const std::string base = "--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2";
    expect_cli_error("", "no args");
    expect_cli_error("--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0", "missing --vol");
    expect_cli_error(base + " --vol 0.3", "duplicate flag");
    expect_cli_error(base + " --bogus 1", "unknown flag");
    expect_cli_error(base + " extra", "trailing positional");
    expect_cli_error(base + " --type", "dangling flag");
    expect_cli_error("--type call --spot 100abc --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2", "trailing garbage");
    expect_cli_error("--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0x1p-2", "hex float");
    expect_cli_error("--type call --spot  --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2", "flag as value");
    expect_cli_error("--type call --spot nan --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2", "NaN token");
    expect_cli_error("--type call --spot inf --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2", "Inf token");
    expect_cli_error("--type call --spot 1e999 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2", "overflow token");
    expect_cli_error("--type straddle --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2", "bad type");
    expect_cli_error("--type CALL --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2", "uppercase type");
    expect_cli_error("--type call --spot 0 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2", "S == 0");
    expect_cli_error("--type call --spot -3 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2", "S < 0");
    expect_cli_error("--type call --spot 100 --strike 0 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2", "K == 0");
    expect_cli_error("--type call --spot 100 --strike 100 --expiry -1 --rate 0.05 --dividend 0 --vol 0.2", "T < 0");
    expect_cli_error("--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol -0.2", "sigma < 0");
}

}  // namespace

int main() {
    test_reference_vectors();
    test_quadrature_reference();
    test_put_call_parity_grid();
    test_finite_difference_greeks();
    test_expiry_boundary();
    test_zero_vol_boundary();
    test_interior_extremes();
    test_invalid_inputs();
    test_cli_golden();
    test_cli_order_dividend_and_roundtrip();
    test_cli_boundaries_null();
    test_cli_errors();
    std::cout << g_checks << " checks, " << g_failures << " failures" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
