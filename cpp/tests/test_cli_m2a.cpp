// Subprocess tests for the extended bsm_pricer_cli (docs/m2a_spec.md section 2.5): legacy M1
// byte-identity, mode-matrix rejections, American price / IV JSON contracts and --batch-stdin
// NDJSON framing.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "qtlab/american.hpp"
#include "qtlab/bsm.hpp"
#include "qtlab/implied_vol.hpp"

#ifndef BSM_CLI_PATH
#error "BSM_CLI_PATH must be defined by the build system"
#endif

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
            os_ << #cond << " :: " << msg;                         \
            report_failure(__FILE__, __LINE__, os_.str());         \
        }                                                          \
    } while (0)

#define CHECK_EQ_STR(actual, expected)                                             \
    do {                                                                           \
        ++g_checks;                                                                \
        const std::string a_ = (actual);                                           \
        const std::string e_ = (expected);                                         \
        if (a_ != e_) {                                                            \
            report_failure(__FILE__, __LINE__,                                     \
                           std::string("\n  actual:   ") + a_ + "\n  expected: " + e_); \
        }                                                                          \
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

// ---------------------------------------------------------------------------
// Process helpers
// ---------------------------------------------------------------------------
struct CliRun {
    int exit_code = -1;
    std::string out;  // raw bytes
};

CliRun run_command(const std::string& command_tail) {
    std::string cmd = std::string("\"") + BSM_CLI_PATH + "\" " + command_tail;
#ifdef _WIN32
    cmd = "\"" + cmd + "\"";  // cmd.exe /c strips one outer quote pair
    FILE* pipe = _popen(cmd.c_str(), "rb");
#else
    FILE* pipe = popen(cmd.c_str(), "r");
#endif
    CliRun run;
    if (!pipe) return run;
    char buf[4096];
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

CliRun run_cli(const std::string& args) { return run_command(args); }

int g_tmp_counter = 0;

// Runs `--batch-stdin` with the given raw bytes on stdin (via a temporary file redirect).
CliRun run_batch(const std::string& input, const std::string& extra_args = "") {
    const std::string path = "m2a_batch_input_" + std::to_string(g_tmp_counter++) + ".tmp";
    {
        std::ofstream f(path, std::ios::binary);
        if (!f) return CliRun{};
        f.write(input.data(), static_cast<std::streamsize>(input.size()));
    }
    CliRun run = run_command("--batch-stdin" + extra_args + " < \"" + path + "\"");
    std::remove(path.c_str());
    return run;
}

std::string normalize_newlines(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') continue;
        out += s[i];
    }
    return out;
}

// Splits on '\n'; the input must be '\n'-terminated.
std::vector<std::string> split_lines(const std::string& raw) {
    std::vector<std::string> lines;
    size_t start = 0;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\n') {
            lines.push_back(raw.substr(start, i - start));
            start = i + 1;
        }
    }
    if (start != raw.size()) lines.push_back(raw.substr(start));  // unterminated tail (a failure)
    return lines;
}

// Minimal scalar extraction for the flat/known JSON the CLI emits.
std::string raw_field(const std::string& json, const std::string& key, size_t from = 0) {
    const std::string needle = "\"" + key + "\":";
    size_t pos = from;
    for (;;) {
        pos = json.find(needle, pos);
        if (pos == std::string::npos) return "<missing>";
        if (pos == 0 || json[pos - 1] == ',' || json[pos - 1] == '{') break;
        pos += needle.size();
    }
    size_t b = pos + needle.size();
    size_t e = b;
    if (b < json.size() && json[b] == '"') {
        e = json.find('"', b + 1);
        return json.substr(b, e - b + 1);
    }
    if (b < json.size() && (json[b] == '[' || json[b] == '{')) {
        int depth = 0;
        for (e = b; e < json.size(); ++e) {
            if (json[e] == '[' || json[e] == '{') ++depth;
            if (json[e] == ']' || json[e] == '}') {
                if (--depth == 0) { ++e; break; }
            }
        }
        return json.substr(b, e - b);
    }
    while (e < json.size() && json[e] != ',' && json[e] != '}') ++e;
    return json.substr(b, e - b);
}

double num_field(const std::string& json, const std::string& key) {
    const std::string raw = raw_field(json, key);
    if (raw == "null" || raw == "<missing>") return std::numeric_limits<double>::quiet_NaN();
    return std::strtod(raw.c_str(), nullptr);
}

bool keys_in_order(const std::string& json, const std::vector<std::string>& keys) {
    size_t pos = 0;
    for (const std::string& k : keys) {
        const std::string needle = "\"" + k + "\":";
        const size_t f = json.find(needle, pos);
        if (f == std::string::npos) return false;
        pos = f + needle.size();
    }
    return true;
}

const std::vector<std::string> kAmericanPriceKeys = {
    "ok", "mode", "exercise", "inputs", "type", "spot", "strike", "expiry", "rate", "dividend", "vol",
    "steps", "price", "delta", "gamma", "vega", "vega_unit", "model", "smoothing", "estimator",
    "steps_effective", "crr_american_price", "crr_european_price", "bsm_european_price",
    "early_exercise_premium", "intrinsic", "intrinsic_floor_applied", "exercise_time", "warnings"};

const std::vector<std::string> kIvKeys = {
    "ok", "mode", "exercise", "inputs", "type", "spot", "strike", "expiry", "rate", "dividend",
    "market_price", "iv", "reason_code", "iterations", "residual", "sigma_lo", "sigma_hi", "lower_bound",
    "upper_bound", "intrinsic", "steps_effective", "warnings"};

const char* kV1 = "--type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2";

bool is_error_json(const std::string& out) {
    return out.rfind("{\"ok\":false,\"error\":\"", 0) == 0;
}

void expect_arg_error(const std::string& args, const std::string& label) {
    const CliRun r = run_cli(args);
    CHECK_MSG(r.exit_code == 2, label << ": exit " << r.exit_code << " out=" << r.out);
    CHECK_MSG(is_error_json(r.out), label << ": " << r.out);
    CHECK_MSG(std::count(r.out.begin(), r.out.end(), '\n') == 1, label);
}

// ---------------------------------------------------------------------------
// Legacy byte-identity (goldens generated by the unmodified M1 binary).
// ---------------------------------------------------------------------------
struct Golden {
    const char* args;
    int exit_code;
    const char* out;
};

const Golden kLegacyGoldens[] = {
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"call","spot":100.0,"strike":100.0,"expiry":1.0,"rate":0.05,"dividend":0.0,"vol":0.2},"price":10.450583572185565,"delta":0.6368306511756191,"gamma":0.018762017345846895,"vega":0.3752403469169379,"vega_unit":"per_0.01_vol","warnings":[]})OUT"},
    {R"ARGS(--vol 0.2 --dividend 0.02 --rate 0.05 --expiry 1 --strike 100 --spot 100 --type put)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"put","spot":100.0,"strike":100.0,"expiry":1.0,"rate":0.05,"dividend":0.02,"vol":0.2},"price":6.3300806275499255,"delta":-0.3933475271719913,"gamma":0.018950578755008714,"vega":0.3790115751001743,"vega_unit":"per_0.01_vol","warnings":[]})OUT"},
    {R"ARGS(--type call --spot 1e2 --strike 100 --expiry 3E-1 --rate -0.01 --dividend -0.005 --vol 2e-1)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"call","spot":100.0,"strike":100.0,"expiry":0.3,"rate":-0.01,"dividend":-0.005,"vol":0.2},"price":4.303090985795606,"delta":0.5171587750864567,"gamma":0.03644218836039333,"vega":0.21865313016235993,"vega_unit":"per_0.01_vol","warnings":[]})OUT"},
    {R"ARGS(--type call --spot 123456789.125 --strike 0.0001 --expiry 0.0821917808219178 --rate 0.04 --dividend 0 --vol 0.35)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"call","spot":123456789.125,"strike":0.0001,"expiry":0.0821917808219178,"rate":0.04,"dividend":0.0,"vol":0.35},"price":123456789.12490033,"delta":1.0,"gamma":0.0,"vega":0.0,"vega_unit":"per_0.01_vol","warnings":[]})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 0 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"call","spot":100.0,"strike":100.0,"expiry":0.0,"rate":0.05,"dividend":0.0,"vol":0.2},"price":0.0,"delta":null,"gamma":null,"vega":0.0,"vega_unit":"per_0.01_vol","warnings":["delta and gamma are undefined at the T == 0, S == K payoff kink (returned as null); vega is 0.0"]})OUT"},
    {R"ARGS(--type put --spot 90 --strike 100 --expiry 0 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"put","spot":90.0,"strike":100.0,"expiry":0.0,"rate":0.05,"dividend":0.0,"vol":0.2},"price":10.0,"delta":-1.0,"gamma":0.0,"vega":0.0,"vega_unit":"per_0.01_vol","warnings":[]})OUT"},
    {R"ARGS(--type put --spot 100 --strike 100 --expiry 1 --rate 0.03 --dividend 0.03 --vol 0)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"put","spot":100.0,"strike":100.0,"expiry":1.0,"rate":0.03,"dividend":0.03,"vol":0.0},"price":0.0,"delta":null,"gamma":null,"vega":null,"vega_unit":"per_0.01_vol","warnings":["delta, gamma and vega are undefined at the sigma == 0, T > 0 discounted-forward payoff kink (S*exp(-qT) == K*exp(-rT)); returned as null"]})OUT"},
    {R"ARGS(--type put --spot 90 --strike 100 --expiry 1 --rate 0 --dividend 0 --vol 0)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"put","spot":90.0,"strike":100.0,"expiry":1.0,"rate":0.0,"dividend":0.0,"vol":0.0},"price":10.0,"delta":-1.0,"gamma":0.0,"vega":0.0,"vega_unit":"per_0.01_vol","warnings":[]})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 0 --rate 0 --dividend 0 --vol 0)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"call","spot":100.0,"strike":100.0,"expiry":0.0,"rate":0.0,"dividend":0.0,"vol":0.0},"price":0.0,"delta":null,"gamma":null,"vega":0.0,"vega_unit":"per_0.01_vol","warnings":["delta and gamma are undefined at the T == 0, S == K payoff kink (returned as null); vega is 0.0"]})OUT"},
    {R"ARGS(--type put --spot 100 --strike 105 --expiry 0.0821917808219178 --rate 0.05 --dividend 0.03 --vol 0.25)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"put","spot":100.0,"strike":105.0,"expiry":0.0821917808219178,"rate":0.05,"dividend":0.03,"vol":0.25},"price":5.937952768720706,"delta":-0.7312117934094122,"gamma":0.04575979962725751,"vega":0.09402698553546063,"vega_unit":"per_0.01_vol","warnings":[]})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 1e-300)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"call","spot":100.0,"strike":100.0,"expiry":1.0,"rate":0.05,"dividend":0.0,"vol":1e-300},"price":4.877057549928594,"delta":1.0,"gamma":0.0,"vega":0.0,"vega_unit":"per_0.01_vol","warnings":[]})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 1e-300 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"call","spot":100.0,"strike":100.0,"expiry":1e-300,"rate":0.05,"dividend":0.0,"vol":0.2},"price":0.0,"delta":0.5,"gamma":1.9947114020071632e+148,"vega":3.989422804014327e-151,"vega_unit":"per_0.01_vol","warnings":[]})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 30 --rate 1000 --dividend 0 --vol 0.2)ARGS", 0, R"OUT({"ok":true,"inputs":{"type":"call","spot":100.0,"strike":100.0,"expiry":30.0,"rate":1000.0,"dividend":0.0,"vol":0.2},"price":100.0,"delta":1.0,"gamma":0.0,"vega":0.0,"vega_unit":"per_0.01_vol","warnings":[]})OUT"},
    {R"ARGS(--type call --spot 1e999 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 2, R"OUT({"ok":false,"error":"spot must be a finite number"})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry -1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 2, R"OUT({"ok":false,"error":"expiry must be >= 0"})OUT"},
    {R"ARGS(--type call --spot -100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 2, R"OUT({"ok":false,"error":"spot must be > 0"})OUT"},
    {R"ARGS(--type call --spot 100 --strike 0 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 2, R"OUT({"ok":false,"error":"strike must be > 0"})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol -0.2)ARGS", 2, R"OUT({"ok":false,"error":"vol must be >= 0"})OUT"},
    {R"ARGS(--type CALL --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 2, R"OUT({"ok":false,"error":"option type must be exactly \"call\" or \"put\""})OUT"},
    {R"ARGS(--type call --spot abc --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 2, R"OUT({"ok":false,"error":"malformed numeric value for --spot: 'abc'"})OUT"},
    {R"ARGS(--type call --spot nan --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 2, R"OUT({"ok":false,"error":"malformed numeric value for --spot: 'nan'"})OUT"},
    {R"ARGS(--type call --spot 1e --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 2, R"OUT({"ok":false,"error":"malformed numeric value for --spot: '1e'"})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0)ARGS", 2, R"OUT({"ok":false,"error":"missing required flag: --vol"})OUT"},
    {R"ARGS(--spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 2, R"OUT({"ok":false,"error":"missing required flag: --type"})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2 --bogus 1)ARGS", 2, R"OUT({"ok":false,"error":"unknown or unexpected argument: '--bogus'"})OUT"},
    {R"ARGS(--type call --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2)ARGS", 2, R"OUT({"ok":false,"error":"duplicate flag: --type"})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol)ARGS", 2, R"OUT({"ok":false,"error":"missing value for --vol"})OUT"},
    {R"ARGS(--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2 stray)ARGS", 2, R"OUT({"ok":false,"error":"unknown or unexpected argument: 'stray'"})OUT"},
    {R"ARGS()ARGS", 2, R"OUT({"ok":false,"error":"missing required flag: --type"})OUT"},
};

void test_legacy_byte_identity() {
    for (const Golden& g : kLegacyGoldens) {
        const CliRun r = run_cli(g.args);
        const std::string actual = normalize_newlines(r.out);
        const std::string expected = std::string(g.out) + "\n";
        CHECK_MSG(r.exit_code == g.exit_code, "legacy args [" << g.args << "] exit " << r.exit_code);
        CHECK_MSG(actual == expected, "legacy args [" << g.args << "]\n  actual:   " << actual << "  expected: " << expected);
    }
    // Explicit --mode price / --exercise european reproduces the legacy bytes exactly.
    const std::string golden_args = kLegacyGoldens[0].args;
    const std::string golden_out = normalize_newlines(run_cli(golden_args).out);
    CHECK(!golden_out.empty());
    CHECK_EQ_STR(normalize_newlines(run_cli(golden_args + " --mode price").out), golden_out);
    CHECK_EQ_STR(normalize_newlines(run_cli(golden_args + " --exercise european").out), golden_out);
    CHECK_EQ_STR(normalize_newlines(run_cli("--exercise european --mode price " + golden_args).out), golden_out);
    // Legacy output carries no new keys.
    CHECK(golden_out.find("\"mode\"") == std::string::npos);
    CHECK(golden_out.find("\"exercise\"") == std::string::npos);
    CHECK(golden_out.rfind("{\"ok\":true,\"inputs\":{\"type\":\"call\"", 0) == 0);
    // Spec M1 golden vector (docs/m1_spec.md): call 100/100/1/0.05/0/0.2
    const std::string spot = "\"price\":10.450583572185565";
    CHECK(golden_out.find(spot) != std::string::npos);

    // Explicit flags on the T == 0 kink and sigma == 0 legacy cases.
    const std::string kink_args = "--type call --spot 100 --strike 100 --expiry 0 --rate 0.05 --dividend 0 --vol 0.2";
    const std::string kink_out = normalize_newlines(run_cli(kink_args).out);
    CHECK_EQ_STR(normalize_newlines(run_cli(kink_args + " --mode price --exercise european").out), kink_out);
    const std::string s0_args = "--type put --spot 100 --strike 100 --expiry 1 --rate 0.03 --dividend 0.03 --vol 0";
    CHECK_EQ_STR(normalize_newlines(run_cli(s0_args + " --exercise european --mode price").out),
                 normalize_newlines(run_cli(s0_args).out));
}

// ---------------------------------------------------------------------------
// Mode-matrix rejections (exit 2, legacy error shape).
// ---------------------------------------------------------------------------
void test_mode_matrix_rejections() {
    const std::string legacy = kV1;
    const std::string iv_base = "--mode iv --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --market-price 6.09";
    // Invalid flag values
    expect_arg_error(legacy + " --mode foo", "bad mode");
    expect_arg_error(legacy + " --mode", "mode missing value");
    expect_arg_error(legacy + " --mode PRICE", "mode case-sensitive");
    expect_arg_error(legacy + " --exercise bermudan", "bad exercise");
    expect_arg_error(legacy + " --mode price --mode price", "duplicate mode");
    expect_arg_error(legacy + " --exercise american --exercise american", "duplicate exercise");
    // Forbidden combinations
    expect_arg_error(legacy + " --market-price 5", "price mode with market-price");
    expect_arg_error(legacy + " --exercise american --market-price 5", "american price with market-price");
    expect_arg_error(legacy + " --steps 500", "european price with steps");
    expect_arg_error(legacy + " --mode price --exercise european --steps 500", "explicit european price with steps");
    expect_arg_error(iv_base + " --vol 0.2", "iv with vol");
    expect_arg_error(iv_base + " --steps 500", "european iv with steps");
    expect_arg_error(iv_base + " --exercise european --steps 500", "explicit european iv with steps");
    // Missing required
    expect_arg_error("--mode iv --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0", "iv without market-price");
    expect_arg_error("--mode iv --exercise american --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --market-price 5", "iv without dividend");
    expect_arg_error("--mode iv --exercise american --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --market-price 5", "iv without type");
    expect_arg_error("--exercise american --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0", "american price without vol");
    // --steps token grammar and range
    for (const char* bad : {"1", "0", "20001", "abc", "5.0", "-3", "+5", "1e3", "0x10", "99999999999999999999", " 500"}) {
        expect_arg_error(legacy + " --exercise american --steps " + std::string(bad == std::string(" 500") ? "\" 500\"" : bad),
                         std::string("bad steps ") + bad);
    }
    expect_arg_error(legacy + " --exercise american --steps 500 --steps 500", "duplicate steps");
    expect_arg_error(legacy + " --exercise american --steps", "steps missing value");
    expect_arg_error(iv_base + " --exercise american --steps 20001", "iv steps range");
    // Malformed market price token / unknown flag
    expect_arg_error("--mode iv --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --market-price abc", "bad market-price");
    expect_arg_error("--mode iv --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --market-price nan", "nan market-price token");
    expect_arg_error(legacy + " --batch-stdin-x", "unknown near-flag");
    // Argument-domain errors are ok:false (not quote rejections)
    expect_arg_error("--mode iv --type put --spot -100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --market-price 5", "iv spot<=0");
    expect_arg_error("--mode iv --type put --spot 100 --strike 100 --expiry -1 --rate 0.05 --dividend 0 --market-price 5", "iv expiry<0");
    expect_arg_error("--mode iv --exercise american --steps 500 --type bogus --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --market-price 5", "iv bad type");
    expect_arg_error("--exercise american --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol -0.2", "american vol<0");
    // Lattice unstable => ok:false exit 2 (sigma = 1e-4 needs N_stab = 1,000,000 > 20000)
    {
        const CliRun r = run_cli("--exercise american --type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.0001");
        CHECK(r.exit_code == 2 && is_error_json(r.out));
        CHECK(r.out.find("lattice unstable") != std::string::npos);
    }
    // --batch-stdin combined with any other flag: legacy error JSON, exit 2, no stdin read.
    expect_arg_error("--batch-stdin --mode price", "batch + mode");
    expect_arg_error(std::string(kV1) + " --batch-stdin", "batch + legacy flags");
    expect_arg_error("--batch-stdin --batch-stdin", "duplicate batch flag");
    expect_arg_error("--batch-stdin --steps 500", "batch + steps");
}

// ---------------------------------------------------------------------------
// American price JSON.
// ---------------------------------------------------------------------------
void test_american_price_json() {
    const CliRun r = run_cli(std::string(kV1) + " --exercise american");
    CHECK(r.exit_code == 0);
    const std::string out = normalize_newlines(r.out);
    CHECK(!out.empty() && out.back() == '\n' && std::count(out.begin(), out.end(), '\n') == 1);
    CHECK(keys_in_order(out, kAmericanPriceKeys));
    CHECK(out.rfind("{\"ok\":true,\"mode\":\"price\",\"exercise\":\"american\",\"inputs\":{\"type\":\"put\","
                    "\"spot\":100.0,\"strike\":100.0,\"expiry\":1.0,\"rate\":0.05,\"dividend\":0.0,\"vol\":0.2,"
                    "\"steps\":500},\"price\":",
                    0) == 0);
    CHECK(out.find(",\"vega_unit\":\"per_0.01_vol\",\"model\":\"crr_binomial\",\"smoothing\":\"average_n_n_plus_1\","
                   "\"estimator\":\"control_variate_bsm\",\"steps_effective\":500,\"crr_american_price\":") !=
          std::string::npos);
    CHECK(out.find("\"steps_effective\":500,") != std::string::npos);  // integer, no ".0"
    CHECK(out.find("\"steps\":500}") != std::string::npos);
    CHECK(out.find(",\"intrinsic_floor_applied\":false,\"exercise_time\":null,\"warnings\":[]}\n") != std::string::npos);
    // I4 vectors through the CLI (V1)
    CHECK_NEAR(num_field(out, "price"), 6.091294261529497, 1e-9);
    CHECK_NEAR(num_field(out, "delta"), -0.4110441008869169, 1e-9);
    CHECK_NEAR(num_field(out, "gamma"), 0.02298537092424646, 1e-9);
    CHECK_NEAR(num_field(out, "vega"), 0.3749116472606344, 1e-9);
    CHECK_NEAR(num_field(out, "crr_american_price"), 6.091044596878332, 1e-9);
    CHECK_NEAR(num_field(out, "crr_european_price"), 5.573276357605804, 1e-9);
    CHECK_NEAR(num_field(out, "bsm_european_price"), 5.573526022256971, 1e-9);
    CHECK_NEAR(num_field(out, "early_exercise_premium"), 6.091294261529497 - 5.573526022256971, 1e-9);
    CHECK(raw_field(out, "intrinsic") == "0.0");
    // Same bits as the library (determinism, I11): CLI numbers are shortest round-trip.
    const qtlab::AmericanResult lib =
        qtlab::american_crr_evaluate(qtlab::OptionType::Put, 100, 100, 1.0, 0.05, 0.0, 0.2, 500);
    CHECK(std::strtod(raw_field(out, "price").c_str(), nullptr) == lib.price);
    CHECK(std::strtod(raw_field(out, "vega").c_str(), nullptr) == lib.vega);

    // Explicit --steps echoed in inputs; reflected in effective steps.
    const std::string s200 = normalize_newlines(run_cli(std::string(kV1) + " --exercise american --steps 200").out);
    CHECK(s200.find("\"steps\":200}") != std::string::npos);
    CHECK(s200.find("\"steps_effective\":200,") != std::string::npos);
    // Identical result with explicit default steps
    CHECK_EQ_STR(normalize_newlines(run_cli(std::string(kV1) + " --exercise american --steps 500 --mode price").out), out);

    // Stability raise: warnings + steps_effective
    const std::string raised = normalize_newlines(
        run_cli("--exercise american --type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.001").out);
    CHECK(raised.find("\"steps\":500}") != std::string::npos);
    CHECK(raised.find("\"steps_effective\":10000,") != std::string::npos);
    CHECK(raised.find("steps raised from 500 to 10000 for lattice stability") != std::string::npos);

    // Exact boundary: Case B (B1) and Case A (B6/B7).
    const std::string b1 = normalize_newlines(
        run_cli("--exercise american --type call --spot 100 --strike 60 --expiry 5 --rate 0.10 --dividend 0.05 --vol 0").out);
    CHECK(keys_in_order(b1, kAmericanPriceKeys));
    CHECK(b1.find(",\"model\":\"exact_boundary\",\"smoothing\":null,\"estimator\":null,\"steps_effective\":0,"
                  "\"crr_american_price\":null,\"crr_european_price\":null,") != std::string::npos);
    CHECK(raw_field(b1, "vega") == "null");
    CHECK_NEAR(num_field(b1, "price"), 41.66666666666667, 1e-12 * 41.7);
    CHECK_NEAR(num_field(b1, "exercise_time"), 3.6464311358790917, 1e-12 * 3.65);
    CHECK(b1.find("American vega at sigma == 0, T > 0 is not defined as a two-sided derivative; returned as null") !=
          std::string::npos);
    const std::string b6 = normalize_newlines(
        run_cli("--exercise american --type put --spot 100 --strike 100 --expiry 0 --rate 0.05 --dividend 0 --vol 0.2").out);
    CHECK(raw_field(b6, "price") == "0.0");
    CHECK(raw_field(b6, "delta") == "null" && raw_field(b6, "gamma") == "null");
    CHECK(raw_field(b6, "vega") == "0.0");
    CHECK(raw_field(b6, "exercise_time") == "null");
    CHECK(raw_field(b6, "model") == "\"exact_boundary\"");
    const std::string b7 = normalize_newlines(
        run_cli("--exercise american --type put --spot 90 --strike 100 --expiry 0 --rate 0.05 --dividend 0 --vol 0.2").out);
    CHECK(raw_field(b7, "price") == "10.0" && raw_field(b7, "delta") == "-1.0" && raw_field(b7, "exercise_time") == "0.0");
}

// ---------------------------------------------------------------------------
// IV JSON.
// ---------------------------------------------------------------------------
void test_iv_json() {
    const std::string common = "--mode iv --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 ";
    // American IV of the V1 price recovers sigma = 0.2.
    {
        const CliRun r = run_cli(common + "--exercise american --market-price 6.091294261529497");
        CHECK(r.exit_code == 0);
        const std::string out = normalize_newlines(r.out);
        CHECK(keys_in_order(out, kIvKeys));
        CHECK(out.rfind("{\"ok\":true,\"mode\":\"iv\",\"exercise\":\"american\",\"inputs\":{\"type\":\"put\","
                        "\"spot\":100.0,\"strike\":100.0,\"expiry\":1.0,\"rate\":0.05,\"dividend\":0.0,"
                        "\"market_price\":6.091294261529497,\"steps\":500},\"iv\":",
                        0) == 0);
        CHECK_NEAR(num_field(out, "iv"), 0.2, 1e-7);
        CHECK(raw_field(out, "reason_code") == "\"OK\"");
        const double it = num_field(out, "iterations");
        CHECK(it > 0 && it <= 100 && out.find("\"iterations\":" + std::to_string(static_cast<int>(it)) + ",") != std::string::npos);
        CHECK(std::fabs(num_field(out, "residual")) <= 1e-10);
        CHECK_NEAR(num_field(out, "sigma_lo"), 2.0 * (1.0 + 1e-9) * 0.05 * std::sqrt(1.0 / 500.0), 1e-15);
        CHECK(raw_field(out, "sigma_hi") == "5.0");
        CHECK(raw_field(out, "lower_bound") == "0.0");
        CHECK_NEAR(num_field(out, "upper_bound"), 100.0, 1e-12);
        CHECK(raw_field(out, "intrinsic") == "0.0");
        CHECK(out.find(",\"steps_effective\":500,\"warnings\":[]}\n") != std::string::npos);
        // Determinism: identical rerun
        CHECK_EQ_STR(normalize_newlines(run_cli(common + "--exercise american --market-price 6.091294261529497").out), out);
        // explicit --steps echo
        const std::string s300 = normalize_newlines(run_cli(common + "--exercise american --steps 300 --market-price 6.09").out);
        CHECK(s300.find("\"market_price\":6.09,\"steps\":300}") != std::string::npos);
        CHECK(s300.find("\"steps_effective\":300,") != std::string::npos);
    }
    // European IV: no "steps" in inputs, steps_effective null.
    {
        const double p = qtlab::bsm_evaluate(qtlab::OptionType::Put, 100, 100, 1.0, 0.05, 0.0, 0.2).price;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", p);
        const std::string out = normalize_newlines(run_cli(common + "--market-price " + buf).out);
        CHECK(out.rfind("{\"ok\":true,\"mode\":\"iv\",\"exercise\":\"european\",\"inputs\":{\"type\":\"put\"", 0) == 0);
        CHECK(keys_in_order(out, kIvKeys));
        CHECK(out.find("\"steps\"") == std::string::npos);  // neither in inputs nor elsewhere
        CHECK(raw_field(out, "steps_effective") == "null");
        CHECK_NEAR(num_field(out, "iv"), 0.2, 1e-9);
        CHECK(raw_field(out, "sigma_lo") == "0.0001");
        const std::string explicit_eu = normalize_newlines(run_cli(common + "--exercise european --market-price " + buf).out);
        CHECK_EQ_STR(explicit_eu, out);
    }
    // Quote rejections are ok:true, iv:null, exit 0.
    struct Rej {
        const char* tail;
        const char* code;
    };
    const Rej rejections[] = {
        {"--market-price 1e999", "NONFINITE_PRICE"},
        {"--market-price 0", "NONPOSITIVE_PRICE"},
        {"--market-price -1", "NONPOSITIVE_PRICE"},
        {"--market-price 100.01", "ABOVE_UPPER_BOUND"},
        {"--market-price 0.0000000000001", "AT_LOWER_BOUND"},
    };
    for (const char* ex : {"european", "american"}) {
        for (const Rej& rj : rejections) {
            const CliRun r = run_cli(common + "--exercise " + ex + " " + rj.tail);
            const std::string out = normalize_newlines(r.out);
            CHECK_MSG(r.exit_code == 0, ex << " " << rj.tail << " exit " << r.exit_code << " " << out);
            CHECK_MSG(keys_in_order(out, kIvKeys), out);
            CHECK_MSG(raw_field(out, "iv") == "null", out);
            CHECK_MSG(raw_field(out, "reason_code") == std::string("\"") + rj.code + "\"" ||
                          std::string(rj.code) == "ABOVE_UPPER_BOUND",
                      ex << " " << rj.tail << " -> " << out);
            CHECK(raw_field(out, "residual") == "null");
        }
    }
    {
        const std::string out = normalize_newlines(run_cli(common + "--market-price 1e999").out);
        CHECK(raw_field(out, "reason_code") == "\"NONFINITE_PRICE\"");
        CHECK(out.find("\"market_price\":null") != std::string::npos);
        CHECK(raw_field(out, "iterations") == "0");
        CHECK(raw_field(out, "sigma_lo") == "null" && raw_field(out, "sigma_hi") == "null");
    }
    {  // T == 0 => EXPIRED with null bounds, exit 0
        const CliRun r = run_cli("--mode iv --exercise american --type call --spot 110 --strike 100 --expiry 0 --rate 0.05 --dividend 0 --market-price 10");
        const std::string out = normalize_newlines(r.out);
        CHECK(r.exit_code == 0);
        CHECK(raw_field(out, "reason_code") == "\"EXPIRED\"");
        CHECK(raw_field(out, "lower_bound") == "null" && raw_field(out, "upper_bound") == "null");
        CHECK(raw_field(out, "intrinsic") == "10.0");
        CHECK(raw_field(out, "iv") == "null");
    }
    {  // American SUB_INTRINSIC
        const CliRun r = run_cli("--mode iv --exercise american --type put --spot 90 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --market-price 9.99");
        const std::string out = normalize_newlines(r.out);
        CHECK(r.exit_code == 0);
        CHECK(raw_field(out, "reason_code") == "\"SUB_INTRINSIC\"");
    }
    {  // European-IV of a deep-ITM American-style quote
        const CliRun r = run_cli("--mode iv --type put --spot 4 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --market-price 96.5");
        CHECK(r.exit_code == 0);
        CHECK(raw_field(normalize_newlines(r.out), "reason_code") == "\"ABOVE_UPPER_BOUND\"");
    }
}

// ---------------------------------------------------------------------------
// Batch NDJSON.
// ---------------------------------------------------------------------------
const char* kAmPriceReq =
    "{\"id\":\"a1\",\"mode\":\"price\",\"exercise\":\"american\",\"type\":\"put\",\"spot\":100,\"strike\":100,"
    "\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2,\"steps\":500}";
const char* kEuPriceReq =
    "{\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}";
const char* kIvReq =
    "{\"id\":\"iv1\",\"mode\":\"iv\",\"exercise\":\"american\",\"type\":\"put\",\"spot\":100,\"strike\":100,"
    "\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"market_price\":6.091294261529497}";

bool has_error(const std::string& line, const char* code, long long lineno, const std::string& id_json) {
    return line.rfind("{\"id\":" + id_json + ",\"line\":" + std::to_string(lineno) +
                          ",\"ok\":false,\"error_code\":\"" + code + "\",\"error\":\"",
                      0) == 0 &&
           line.back() == '}';
}

void test_batch_framing() {
    // --- A mix of valid and invalid lines; every input line yields exactly one output line. ---
    std::vector<std::string> in;
    in.push_back(kAmPriceReq);                                                           // 1 ok
    in.push_back("");                                                                    // 2 blank
    in.push_back("{\"spot\":");                                                          // 3 malformed
    in.push_back("{\"id\":\"u\",\"bogus\":1,\"type\":\"call\"}");                         // 4 unknown key
    in.push_back("{\"id\":\"d\",\"spot\":1,\"spot\":2}");                                 // 5 duplicate key
    in.push_back(kEuPriceReq);                                                           // 6 european legacy
    in.push_back(kIvReq);                                                                // 7 iv
    in.push_back("{\"id\":\"neg\",\"type\":\"call\",\"spot\":-1,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}");  // 8 domain
    in.push_back("{\"id\":\"unst\",\"exercise\":\"american\",\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.0001}");  // 9 numerical
    in.push_back("{\"id\":\"str\",\"type\":\"call\",\"spot\":\"100\",\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}");  // 10 type error
    in.push_back("{\"id\":\"fr\",\"exercise\":\"american\",\"steps\":500.5,\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}");  // 11
    in.push_back("{\"id\":\"rng\",\"exercise\":\"american\",\"steps\":1,\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}");  // 12 range
    in.push_back("{\"id\":\"ivvol\",\"mode\":\"iv\",\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2,\"market_price\":5}");  // 13 forbidden
    in.push_back("{\"id\":\"prmp\",\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2,\"market_price\":5}");  // 14 forbidden
    in.push_back("{\"id\":\"eust\",\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2,\"steps\":500}");  // 15 forbidden
    in.push_back("{\"id\":\"novol\",\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0}");  // 16 missing
    in.push_back(std::string("{\"id\":\"") + std::string(257, 'x') + "\",\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}");  // 17 long id
    in.push_back("{\"id\":123,\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}");  // 18 non-string id
    in.push_back("{\"id\":\"nul\",\"type\":\"call\",\"spot\":null,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}");  // 19 null number
    in.push_back("{\"id\":\"bool\",\"type\":\"call\",\"spot\":true,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}");  // 20 bool number
    in.push_back("[]");                                                                  // 21 not an object
    in.push_back(std::string(kEuPriceReq) + " x");                                        // 22 trailing garbage
    in.push_back("{\"id\":\"p\",\"mode\":\"iv\",\"type\":\"put\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"market_price\":1e999}");  // 23 nonfinite quote -> ok
    in.push_back("{\"id\":\"nest\",\"type\":{\"a\":1},\"spot\":100}");                    // 24 nested
    in.push_back("{\"id\":\"mode\",\"mode\":\"greeks\",\"type\":\"call\"}");              // 25 bad mode
    in.push_back("{\"id\":\"bt\",\"type\":\"straddle\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}");  // 26 bad type value
    in.push_back("{\"id\":\"\\u00e9\\ud83d\\ude00\",\"type\":\"call\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2}");  // 27 unicode id
    in.push_back(std::string(70000, ' ') + kEuPriceReq);                                  // 28 oversized
    in.push_back("   ");                                                                  // 29 whitespace-only
    in.push_back(kEuPriceReq);                                                           // 30 ok after oversized (line numbering intact)

    std::string input;
    for (size_t i = 0; i < in.size(); ++i) {
        input += in[i];
        // line 7 uses CRLF; the final line has no terminator at all
        if (i + 1 < in.size()) input += (i == 6 || i == 14) ? "\r\n" : "\n";
    }
    const CliRun run = run_batch(input);
    CHECK(run.exit_code == 0);
    CHECK_MSG(run.out.find('\r') == std::string::npos, "batch output must use bare LF framing");
    CHECK(!run.out.empty() && run.out.back() == '\n');
    const std::vector<std::string> out = split_lines(run.out);
    CHECK_MSG(out.size() == in.size(), "output lines " << out.size() << " vs input lines " << in.size());
    if (out.size() != in.size()) return;
    for (size_t i = 0; i < out.size(); ++i) {
        const std::string prefix_any = "{\"id\":";
        CHECK_MSG(out[i].rfind(prefix_any, 0) == 0 && out[i].find(",\"line\":" + std::to_string(i + 1) + ",") != std::string::npos,
                  "line " << i + 1 << ": " << out[i]);
    }

    // 1: American price, id echoed, bit-identical to the single-shot CLI output (I11).
    const std::string single = normalize_newlines(run_cli(std::string(kV1) + " --exercise american").out);
    CHECK_EQ_STR(out[0] + "\n", "{\"id\":\"a1\",\"line\":1," + single.substr(1));
    CHECK(keys_in_order(out[0], kAmericanPriceKeys));
    // 2: blank line
    CHECK(has_error(out[1], "INVALID_REQUEST", 2, "null"));
    // 3-5
    CHECK(has_error(out[2], "INVALID_REQUEST", 3, "null"));
    CHECK(has_error(out[3], "INVALID_REQUEST", 4, "\"u\""));
    CHECK(out[3].find("bogus") != std::string::npos);
    CHECK(has_error(out[4], "INVALID_REQUEST", 5, "null"));
    // 6: European price line carries the legacy fields after "ok" (no id => null)
    const std::string legacy = normalize_newlines(run_cli("--type call --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2").out);
    CHECK_EQ_STR(out[5] + "\n", "{\"id\":null,\"line\":6," + legacy.substr(1));
    // 7: CRLF line, IV
    CHECK(out[6].rfind("{\"id\":\"iv1\",\"line\":7,{", 0) != 0);
    CHECK(out[6].rfind("{\"id\":\"iv1\",\"line\":7,\"ok\":true,\"mode\":\"iv\",\"exercise\":\"american\"", 0) == 0);
    CHECK(raw_field(out[6], "reason_code") == "\"OK\"");
    CHECK_NEAR(num_field(out[6], "iv"), 0.2, 1e-7);
    // 8-9: domain vs numerical
    CHECK(has_error(out[7], "INVALID_ARGUMENT", 8, "\"neg\""));
    CHECK(has_error(out[8], "NUMERICAL_FAILURE", 9, "\"unst\""));
    // 10-16: request-shape errors keep the id when it is valid
    CHECK(has_error(out[9], "INVALID_REQUEST", 10, "\"str\""));
    CHECK(has_error(out[10], "INVALID_REQUEST", 11, "\"fr\""));
    CHECK(has_error(out[11], "INVALID_ARGUMENT", 12, "\"rng\""));
    CHECK(has_error(out[12], "INVALID_REQUEST", 13, "\"ivvol\""));
    CHECK(has_error(out[13], "INVALID_REQUEST", 14, "\"prmp\""));
    CHECK(has_error(out[14], "INVALID_REQUEST", 15, "\"eust\""));  // CRLF line as well
    CHECK(has_error(out[15], "INVALID_REQUEST", 16, "\"novol\""));
    // 17-20: invalid id / types
    CHECK(has_error(out[16], "INVALID_REQUEST", 17, "null"));
    CHECK(has_error(out[17], "INVALID_REQUEST", 18, "null"));
    CHECK(has_error(out[18], "INVALID_REQUEST", 19, "\"nul\""));
    CHECK(has_error(out[19], "INVALID_REQUEST", 20, "\"bool\""));
    CHECK(has_error(out[20], "INVALID_REQUEST", 21, "null"));
    CHECK(has_error(out[21], "INVALID_REQUEST", 22, "null"));
    // 23: non-finite quote is a valid request with a rejected quote (ok:true, iv:null)
    CHECK(out[22].rfind("{\"id\":\"p\",\"line\":23,\"ok\":true,\"mode\":\"iv\",\"exercise\":\"european\"", 0) == 0);
    CHECK(raw_field(out[22], "iv") == "null");
    CHECK(raw_field(out[22], "reason_code") == "\"NONFINITE_PRICE\"");
    CHECK(out[22].find("\"market_price\":null") != std::string::npos);
    // 24-26
    CHECK(has_error(out[23], "INVALID_REQUEST", 24, "\"nest\""));
    CHECK(has_error(out[24], "INVALID_REQUEST", 25, "\"mode\""));
    CHECK(has_error(out[25], "INVALID_ARGUMENT", 26, "\"bt\""));
    // 27: non-ASCII id echoed as UTF-8
    CHECK(out[26].rfind("{\"id\":\"\xC3\xA9\xF0\x9F\x98\x80\",\"line\":27,\"ok\":true,\"inputs\":", 0) == 0);
    // 28-30: oversized line rejected, whitespace-only rejected, framing intact afterwards
    CHECK(has_error(out[27], "INVALID_REQUEST", 28, "null"));
    CHECK(has_error(out[28], "INVALID_REQUEST", 29, "null"));
    CHECK_EQ_STR(out[29] + "\n", "{\"id\":null,\"line\":30," + legacy.substr(1));  // unterminated final line

    // --- Edge framing ---
    {
        const CliRun empty = run_batch("");
        CHECK(empty.exit_code == 0 && empty.out.empty());
        const CliRun nl = run_batch("\n");
        CHECK(nl.exit_code == 0);
        const std::vector<std::string> l = split_lines(nl.out);
        CHECK(l.size() == 1 && has_error(l[0], "INVALID_REQUEST", 1, "null"));
        const CliRun crlf = run_batch(std::string(kEuPriceReq) + "\r\n\r\n" + kEuPriceReq + "\r\n");
        const std::vector<std::string> c = split_lines(crlf.out);
        CHECK(crlf.exit_code == 0 && c.size() == 3);
        if (c.size() == 3) {
            CHECK(c[0].rfind("{\"id\":null,\"line\":1,\"ok\":true", 0) == 0);
            CHECK(has_error(c[1], "INVALID_REQUEST", 2, "null"));
            CHECK(c[2].rfind("{\"id\":null,\"line\":3,\"ok\":true", 0) == 0);
        }
        CHECK(crlf.out.find('\r') == std::string::npos);
        // Exactly 65,536 bytes is accepted; 65,537 is not.
        std::string pad_ok = std::string(kEuPriceReq);
        pad_ok += std::string(65536 - pad_ok.size(), ' ');
        std::string pad_bad = pad_ok + " ";
        const CliRun lim = run_batch(pad_ok + "\n" + pad_bad + "\n" + pad_ok + "\r\n");
        const std::vector<std::string> ll = split_lines(lim.out);
        CHECK(ll.size() == 3);
        if (ll.size() == 3) {
            CHECK(ll[0].rfind("{\"id\":null,\"line\":1,\"ok\":true", 0) == 0);
            CHECK(has_error(ll[1], "INVALID_REQUEST", 2, "null"));
            CHECK(ll[2].rfind("{\"id\":null,\"line\":3,\"ok\":true", 0) == 0);
        }
    }
    // --- Batch results equal single-shot results (I11), and are deterministic across runs. ---
    {
        const std::string req = std::string(kAmPriceReq) + "\n" + kIvReq + "\n";
        const CliRun a = run_batch(req);
        const CliRun b = run_batch(req);
        CHECK_EQ_STR(a.out, b.out);
        const std::vector<std::string> l = split_lines(a.out);
        CHECK(l.size() == 2);
        const std::string single_iv = normalize_newlines(
            run_cli("--mode iv --exercise american --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --market-price 6.091294261529497").out);
        if (l.size() == 2) CHECK_EQ_STR(l[1] + "\n", "{\"id\":\"iv1\",\"line\":2," + single_iv.substr(1));
    }
    // --- Integer fields stay integers in batch ---
    {
        const CliRun r = run_batch(std::string(kAmPriceReq) + "\n");
        CHECK(r.out.find("\"steps\":500}") != std::string::npos);
        CHECK(r.out.find("\"steps_effective\":500,") != std::string::npos);
        CHECK(r.out.find("\"line\":1,") != std::string::npos);
    }
    // --- Batch with other flags exits 2 without reading stdin ---
    {
        const CliRun r = run_batch(std::string(kEuPriceReq) + "\n", " --mode price");
        CHECK(r.exit_code == 2 && is_error_json(r.out));
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// OE-10 wiring: opt-in `--iv-diagnostics` / NDJSON `"diagnostics"` (docs/oe10_spec.md section 4.3).
// ---------------------------------------------------------------------------
namespace {

const char* const kNamedIvArgs =
    "--mode iv --exercise american --type put --spot 100 --strike 108 --expiry 1 --rate 0.05 --dividend 0 "
    "--market-price 8.000676238435329 --steps 500";
const char* const kV1IvArgs =
    "--mode iv --exercise american --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 "
    "--market-price 6.091294261529497 --steps 500";
const char* const kEuIvArgs =
    "--mode iv --exercise european --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 "
    "--market-price 5.573526022256971";
const char* const kSubIntrinsicArgs =
    "--mode iv --exercise american --type put --spot 80 --strike 100 --expiry 1 --rate 0.05 --dividend 0 "
    "--market-price 1.0 --steps 500";

std::string iv_request_line(const std::string& id, const std::string& args_json_body, const std::string& extra) {
    return "{\"id\":\"" + id + "\"," + args_json_body + extra + "}";
}

const char* const kNamedIvJson =
    "\"mode\":\"iv\",\"exercise\":\"american\",\"type\":\"put\",\"spot\":100,\"strike\":108,\"expiry\":1,"
    "\"rate\":0.05,\"dividend\":0,\"market_price\":8.000676238435329,\"steps\":500";
const char* const kV1IvJson =
    "\"mode\":\"iv\",\"exercise\":\"american\",\"type\":\"put\",\"spot\":100,\"strike\":100,\"expiry\":1,"
    "\"rate\":0.05,\"dividend\":0,\"market_price\":6.091294261529497,\"steps\":500";
const char* const kEuIvJson =
    "\"mode\":\"iv\",\"exercise\":\"european\",\"type\":\"put\",\"spot\":100,\"strike\":100,\"expiry\":1,"
    "\"rate\":0.05,\"dividend\":0,\"market_price\":5.573526022256971";

std::string strip_final_brace_newline(const std::string& s) {
    return s.size() >= 2 && s.compare(s.size() - 2, 2, "}\n") == 0 ? s.substr(0, s.size() - 2) : s;
}

// Single-shot stdout is a text-mode pipe on Windows (CRLF); batch output is binary (LF). Compare after LF-normalising.
CliRun run_cli_lf(const std::string& args) {
    CliRun r = run_cli(args);
    r.out = normalize_newlines(r.out);
    return r;
}

void test_iv_diagnostics_wiring() {
    // --- Single-shot: mode matrix ---
    expect_arg_error(std::string("--type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 --vol 0.2 "
                                 "--iv-diagnostics"),
                     "--iv-diagnostics without --mode iv (european price)");
    expect_arg_error(std::string("--mode price --exercise american --type put --spot 100 --strike 100 --expiry 1 "
                                 "--rate 0.05 --dividend 0 --vol 0.2 --iv-diagnostics"),
                     "--iv-diagnostics with --mode price (american)");
    expect_arg_error(std::string(kV1IvArgs) + " --iv-diagnostics true", "--iv-diagnostics takes no value");
    expect_arg_error(std::string(kV1IvArgs) + " --iv-diagnostics --iv-diagnostics", "duplicate --iv-diagnostics");
    {
        const CliRun r = run_cli_lf("--mode price --type put --spot 100 --strike 100 --expiry 1 --rate 0.05 --dividend 0 "
                                 "--vol 0.2 --iv-diagnostics");
        CHECK(r.exit_code == 2 && is_error_json(r.out));
        CHECK(r.out.find("--iv-diagnostics is only allowed with --mode iv") != std::string::npos);
    }
    {
        const CliRun r = run_batch(std::string(kEuPriceReq) + "\n", " --iv-diagnostics");
        CHECK(r.exit_code == 2 && is_error_json(r.out));
    }

    // --- Single-shot: default output unchanged, flag appends exactly one key ---
    struct Case {
        const char* label;
        const char* args;
        const char* json;
        const char* cls;
    };
    const Case cases[] = {{"named K=108", kNamedIvArgs, kNamedIvJson, "unidentified"},
                          {"M2A V1 control", kV1IvArgs, kV1IvJson, "reliable"},
                          {"European IV", kEuIvArgs, kEuIvJson, "reliable"},
                          {"sub-intrinsic", kSubIntrinsicArgs, nullptr, "not_applicable"}};
    std::string named_diag_single;
    for (const Case& c : cases) {
        const CliRun plain = run_cli_lf(c.args);
        const CliRun diag = run_cli_lf(std::string(c.args) + " --iv-diagnostics");
        CHECK_MSG(plain.exit_code == 0 && diag.exit_code == 0, c.label);
        CHECK_MSG(plain.out.find("diagnostics") == std::string::npos, c.label);
        const std::string prefix = strip_final_brace_newline(plain.out);
        CHECK_MSG(diag.out.rfind(prefix + ",\"diagnostics\":{\"version\":\"oe10.v1\",\"identifiability\":\"" + c.cls +
                                     "\",\"flags\":[",
                                 0) == 0,
                  c.label << ": " << diag.out);
        CHECK_MSG(diag.out.size() > 2 && diag.out.compare(diag.out.size() - 3, 3, "}}\n") == 0, c.label);
        CHECK_MSG(std::count(diag.out.begin(), diag.out.end(), '\n') == 1, c.label);
        if (std::string(c.cls) == "not_applicable") {
            CHECK(diag.out.find("\"flags\":[],\"exercise_region_at_iv\":null,\"time_value\":null") != std::string::npos);
            CHECK(diag.out.find("\"iv_interval\":null,\"fd_vega_at_iv\":null}}") != std::string::npos);
        }
        if (std::string(c.label) == "named K=108") named_diag_single = strip_final_brace_newline(diag.out) + "}";
    }
    CHECK(named_diag_single.find("\"flags\":[\"EXERCISE_REGION\",\"MULTIPLE_ROOTS\",\"GRID_UNSTABLE\","
                                 "\"SIGNAL_BELOW_NOISE\"") != std::string::npos);
    CHECK(named_diag_single.find("\"exercise_region_at_iv\":true") != std::string::npos);
    {
        // European: American-only fields are null, class is decided by the shared (slope / interval) diagnostics.
        const CliRun eu = run_cli_lf(std::string(kEuIvArgs) + " --iv-diagnostics");
        CHECK(eu.out.find("\"exercise_region_at_iv\":null") != std::string::npos);
        CHECK(eu.out.find("\"cv_shift_at_iv\":null,\"iv_refined\":null") != std::string::npos);
    }

    // --- NDJSON: byte parity with single-shot, legacy line when absent/false ---
    const std::string named_plain = run_cli_lf(kNamedIvArgs).out;
    const std::string v1_plain = run_cli_lf(kV1IvArgs).out;
    {
        const std::string input = iv_request_line("n0", kNamedIvJson, "") + "\n" +
                                  iv_request_line("n1", kNamedIvJson, ",\"diagnostics\":false") + "\n" +
                                  iv_request_line("n2", kNamedIvJson, ",\"diagnostics\":true") + "\n" +
                                  iv_request_line("v2", kV1IvJson, ",\"diagnostics\":true") + "\n" +
                                  iv_request_line("v3", kV1IvJson, "") + "\n";
        const CliRun r = run_batch(input);
        const std::vector<std::string> out = split_lines(r.out);
        CHECK(r.exit_code == 0 && out.size() == 5);
        if (out.size() == 5) {
            // absent / false => exact legacy IV line (header + single-shot body)
            CHECK_EQ_STR(out[0] + "\n", "{\"id\":\"n0\",\"line\":1," + named_plain.substr(1));
            CHECK_EQ_STR(out[1] + "\n", "{\"id\":\"n1\",\"line\":2," + named_plain.substr(1));
            CHECK_EQ_STR(out[4] + "\n", "{\"id\":\"v3\",\"line\":5," + v1_plain.substr(1));
            // true => byte-identical to the single-shot --iv-diagnostics output
            CHECK_EQ_STR(out[2] + "\n", "{\"id\":\"n2\",\"line\":3," + run_cli_lf(std::string(kNamedIvArgs) +
                                                                          " --iv-diagnostics").out.substr(1));
            CHECK_EQ_STR(out[3] + "\n", "{\"id\":\"v2\",\"line\":4," + run_cli_lf(std::string(kV1IvArgs) +
                                                                          " --iv-diagnostics").out.substr(1));
            CHECK(out[2].find("\"identifiability\":\"unidentified\"") != std::string::npos);
            CHECK(out[3].find("\"identifiability\":\"reliable\"") != std::string::npos);
        }
    }

    // --- NDJSON: wrong type / wrong mode => INVALID_REQUEST, framing intact ---
    {
        const std::string eu_price =
            "\"type\":\"put\",\"spot\":100,\"strike\":100,\"expiry\":1,\"rate\":0.05,\"dividend\":0,\"vol\":0.2";
        const std::string input =
            iv_request_line("s", kV1IvJson, ",\"diagnostics\":\"yes\"") + "\n" +
            iv_request_line("i", kV1IvJson, ",\"diagnostics\":1") + "\n" +
            iv_request_line("z", kV1IvJson, ",\"diagnostics\":null") + "\n" +
            iv_request_line("a", kV1IvJson, ",\"diagnostics\":[true]") + "\n" +
            iv_request_line("p", eu_price, ",\"diagnostics\":true") + "\n" +
            iv_request_line("q", eu_price, ",\"diagnostics\":false") + "\n" +
            iv_request_line("ok", eu_price, "") + "\n";
        const CliRun r = run_batch(input);
        const std::vector<std::string> out = split_lines(r.out);
        CHECK(r.exit_code == 0 && out.size() == 7);
        if (out.size() == 7) {
            for (int i = 0; i < 6; ++i) {
                CHECK_MSG(out[static_cast<size_t>(i)].find("\"ok\":false,\"error_code\":\"INVALID_REQUEST\"") !=
                              std::string::npos,
                          "line " << i + 1 << ": " << out[static_cast<size_t>(i)]);
                CHECK(out[static_cast<size_t>(i)].find("\"line\":" + std::to_string(i + 1) + ",") != std::string::npos);
            }
            CHECK(out[0].find("diagnostics must be a JSON boolean") != std::string::npos);
            CHECK(out[4].find("diagnostics is only allowed in iv mode") != std::string::npos);
            CHECK(out[6].find("\"ok\":true") != std::string::npos && out[6].find("diagnostics") == std::string::npos);
        }
    }
}

}  // namespace

int main() {
    try {
        test_legacy_byte_identity();
        test_mode_matrix_rejections();
        test_american_price_json();
        test_iv_json();
        test_batch_framing();
        test_iv_diagnostics_wiring();
    } catch (const std::exception& e) {
        std::cerr << "unexpected exception: " << e.what() << std::endl;
        ++g_failures;
    }
    std::cout << "test_cli_m2a: " << g_checks << " checks, " << g_failures << " failures" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
