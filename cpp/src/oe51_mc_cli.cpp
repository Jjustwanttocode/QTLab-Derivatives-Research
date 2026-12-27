// Standalone opt-in CLI for OE-51 Deterministic Monte Carlo (European vanilla + discrete Asian).
// Explicitly leaves bsm_pricer_cli untouched. Rejects exercise=american with "no American simulation".
//
// Single-shot:
//   oe51_mc_cli --contract <european|asian> [--exercise european] --type <call|put>
//               --spot S --strike K --expiry T --rate r --dividend q --vol sigma
//               [--steps n] --estimator <plain|antithetic|cv|cv_beta1|plain_geom>
//               --paths M [--units B] [--seed SEED] [--threads T] [--include-timing]
// Batch stdin (space-delimited job lines for Python study driver):
//   oe51_mc_cli --batch-stdin
//   line: id contract exercise type S K T r q sigma n_steps estimator paths units seed threads repeats

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qtlab/mc.hpp"

namespace {

using namespace qtlab::mc;

std::string json_escape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c >= 0x20 && c < 0x80) out += static_cast<char>(c);
    }
    return out;
}

bool is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

std::uint64_t parse_u64_strict(const std::string& s, const char* name) {
    if (s.empty()) {
        throw std::invalid_argument("INVALID_ARGUMENT: empty unsigned integer for " + std::string(name));
    }
    for (unsigned char c : s) {
        if (c < '0' || c > '9') {
            throw std::invalid_argument("INVALID_ARGUMENT: invalid unsigned integer for " + std::string(name) +
                                        ": '" + s + "'");
        }
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno == ERANGE || end != s.c_str() + s.size()) {
        throw std::invalid_argument("INVALID_ARGUMENT: unsigned integer out of range for " + std::string(name) +
                                    ": '" + s + "'");
    }
    return static_cast<std::uint64_t>(v);
}

int parse_int_strict(const std::string& s, const char* name) {
    if (s.empty()) {
        throw std::invalid_argument("INVALID_ARGUMENT: empty integer for " + std::string(name));
    }
    std::size_t idx = 0;
    if (s[0] == '-' || s[0] == '+') idx = 1;
    if (idx >= s.size()) {
        throw std::invalid_argument("INVALID_ARGUMENT: invalid integer for " + std::string(name) + ": '" + s + "'");
    }
    for (; idx < s.size(); ++idx) {
        const unsigned char c = static_cast<unsigned char>(s[idx]);
        if (c < '0' || c > '9') {
            throw std::invalid_argument("INVALID_ARGUMENT: invalid integer for " + std::string(name) + ": '" + s + "'");
        }
    }
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno == ERANGE || end != s.c_str() + s.size() || v < static_cast<long long>(INT_MIN) ||
        v > static_cast<long long>(INT_MAX)) {
        throw std::invalid_argument("INVALID_ARGUMENT: integer out of range for " + std::string(name) + ": '" + s + "'");
    }
    return static_cast<int>(v);
}

double parse_double_strict(const std::string& s, const char* name) {
    if (s.empty() || is_ascii_space(static_cast<unsigned char>(s.front())) ||
        is_ascii_space(static_cast<unsigned char>(s.back()))) {
        throw std::invalid_argument("INVALID_ARGUMENT: invalid number for " + std::string(name) + ": '" + s + "'");
    }
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (errno == ERANGE || end != s.c_str() + s.size() || !std::isfinite(v)) {
        throw std::invalid_argument("INVALID_ARGUMENT: invalid finite number for " + std::string(name) + ": '" + s + "'");
    }
    return v;
}

Contract parse_contract(const std::string& s) {
    if (s == "european") return Contract::European;
    if (s == "asian") return Contract::Asian;
    throw std::invalid_argument("INVALID_ARGUMENT: contract must be 'european' or 'asian', got '" + s + "'");
}

Exercise parse_exercise(const std::string& s) {
    if (s == "european") return Exercise::European;
    if (s == "american") return Exercise::American;
    throw std::invalid_argument("INVALID_ARGUMENT: unknown exercise '" + s + "'");
}

OptionType parse_type(const std::string& s) {
    if (s == "call") return OptionType::Call;
    if (s == "put") return OptionType::Put;
    throw std::invalid_argument("INVALID_ARGUMENT: type must be 'call' or 'put', got '" + s + "'");
}

Estimator parse_estimator(const std::string& s) {
    if (s == "plain") return Estimator::Plain;
    if (s == "antithetic") return Estimator::Antithetic;
    if (s == "cv") return Estimator::ControlVariate;
    if (s == "cv_beta1") return Estimator::ControlVariateBeta1;
    if (s == "plain_geom") return Estimator::PlainGeometric;
    throw std::invalid_argument("INVALID_ARGUMENT: unknown estimator '" + s + "'");
}

int run_batch() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") == std::string::npos) continue;
        std::istringstream in(line);
        std::vector<std::string> toks;
        std::string tok;
        while (in >> tok) toks.push_back(tok);
        const std::string id = toks.empty() ? std::string() : toks[0];
        try {
            if (toks.size() != 17) {
                throw std::invalid_argument("INVALID_ARGUMENT: malformed batch line (expected 17 tokens, got " +
                                            std::to_string(toks.size()) + ")");
            }
            McRequest req;
            req.contract = parse_contract(toks[1]);
            req.exercise = parse_exercise(toks[2]);
            req.type = parse_type(toks[3]);
            req.spot = parse_double_strict(toks[4], "spot");
            req.strike = parse_double_strict(toks[5], "strike");
            req.expiry = parse_double_strict(toks[6], "expiry");
            req.rate = parse_double_strict(toks[7], "rate");
            req.dividend = parse_double_strict(toks[8], "dividend");
            req.sigma = parse_double_strict(toks[9], "vol");
            req.n_steps = parse_int_strict(toks[10], "steps");
            req.estimator = parse_estimator(toks[11]);
            req.paths = parse_u64_strict(toks[12], "paths");
            req.units = parse_int_strict(toks[13], "units");
            req.master_seed = parse_u64_strict(toks[14], "seed");
            req.threads = parse_int_strict(toks[15], "threads");
            const int repeats = parse_int_strict(toks[16], "repeats");
            if (repeats < 1) throw std::invalid_argument("INVALID_ARGUMENT: repeats must be >= 1");
            validate_request(req);
            McResult res;
            std::vector<double> times;
            times.reserve(static_cast<std::size_t>(repeats));
            for (int r = 0; r < repeats; ++r) {
                res = run_mc(req);
                times.push_back(res.wall_seconds);
            }
            std::sort(times.begin(), times.end());
            const double med = (repeats % 2 == 1)
                                   ? times[static_cast<std::size_t>(repeats / 2)]
                                   : 0.5 * (times[static_cast<std::size_t>(repeats / 2 - 1)] +
                                            times[static_cast<std::size_t>(repeats / 2)]);
            std::string body = mc_result_json(req, res, false);
            char tbuf[64];
            std::snprintf(tbuf, sizeof(tbuf), "%.17g", med);
            std::string out = "{\"id\":\"" + json_escape(id) + "\"," + body.substr(1, body.size() - 2) +
                              ",\"median_wall_seconds\":" + std::string(tbuf) + ",\"repeats\":" +
                              std::to_string(repeats) + "}\n";
            std::fwrite(out.data(), 1, out.size(), stdout);
            std::fflush(stdout);
        } catch (const std::exception& e) {
            std::string out = "{\"id\":\"" + json_escape(id) + "\",\"ok\":false,\"error\":\"" +
                              json_escape(e.what()) + "\"}\n";
            std::fwrite(out.data(), 1, out.size(), stdout);
            std::fflush(stdout);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        static const std::set<std::string> kValueFlags = {
            "--contract", "--exercise", "--type", "--spot", "--strike", "--expiry", "--rate", "--dividend",
            "--vol",      "--steps",    "--estimator", "--paths", "--units", "--seed", "--threads",
        };
        bool batch = false;
        bool include_timing = false;
        std::map<std::string, std::string> kv;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--batch-stdin") {
                if (batch) throw std::invalid_argument("INVALID_ARGUMENT: duplicate flag --batch-stdin");
                batch = true;
                continue;
            }
            if (a == "--include-timing") {
                if (include_timing) throw std::invalid_argument("INVALID_ARGUMENT: duplicate flag --include-timing");
                include_timing = true;
                continue;
            }
            if (!kValueFlags.count(a)) {
                throw std::invalid_argument("INVALID_ARGUMENT: unknown flag '" + a + "'");
            }
            if (kv.count(a)) {
                throw std::invalid_argument("INVALID_ARGUMENT: duplicate flag '" + a + "'");
            }
            if (i + 1 >= argc) throw std::invalid_argument("INVALID_ARGUMENT: missing value for " + a);
            kv[a] = argv[++i];
        }
        if (batch) {
            if (include_timing || !kv.empty()) {
                throw std::invalid_argument("INVALID_ARGUMENT: --batch-stdin cannot be combined with other flags");
            }
            return run_batch();
        }

        McRequest req;
        if (kv.count("--contract")) req.contract = parse_contract(kv["--contract"]);
        if (kv.count("--exercise")) req.exercise = parse_exercise(kv["--exercise"]);
        if (kv.count("--type")) req.type = parse_type(kv["--type"]);
        if (kv.count("--spot")) req.spot = parse_double_strict(kv["--spot"], "--spot");
        if (kv.count("--strike")) req.strike = parse_double_strict(kv["--strike"], "--strike");
        if (kv.count("--expiry")) req.expiry = parse_double_strict(kv["--expiry"], "--expiry");
        if (kv.count("--rate")) req.rate = parse_double_strict(kv["--rate"], "--rate");
        if (kv.count("--dividend")) req.dividend = parse_double_strict(kv["--dividend"], "--dividend");
        if (kv.count("--vol")) req.sigma = parse_double_strict(kv["--vol"], "--vol");
        if (kv.count("--steps")) req.n_steps = parse_int_strict(kv["--steps"], "--steps");
        if (kv.count("--estimator")) req.estimator = parse_estimator(kv["--estimator"]);
        if (kv.count("--paths")) req.paths = parse_u64_strict(kv["--paths"], "--paths");
        if (kv.count("--units")) req.units = parse_int_strict(kv["--units"], "--units");
        if (kv.count("--seed")) req.master_seed = parse_u64_strict(kv["--seed"], "--seed");
        if (kv.count("--threads")) req.threads = parse_int_strict(kv["--threads"], "--threads");

        const McResult res = run_mc(req);
        std::cout << mc_result_json(req, res, include_timing) << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cout << "{\"ok\":false,\"error\":\"" << json_escape(e.what()) << "\"}\n";
        return 2;
    }
}
