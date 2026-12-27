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
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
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
        std::string id, c_s, ex_s, t_s, est_s;
        McRequest req;
        int repeats = 1;
        try {
            if (!(in >> id >> c_s >> ex_s >> t_s >> req.spot >> req.strike >> req.expiry >> req.rate >> req.dividend >>
                  req.sigma >> req.n_steps >> est_s >> req.paths >> req.units >> req.master_seed >> req.threads >>
                  repeats)) {
                throw std::invalid_argument("INVALID_ARGUMENT: malformed batch line");
            }
            req.contract = parse_contract(c_s);
            req.exercise = parse_exercise(ex_s);
            req.type = parse_type(t_s);
            req.estimator = parse_estimator(est_s);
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
        bool batch = false;
        bool include_timing = false;
        std::map<std::string, std::string> kv;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--batch-stdin") {
                batch = true;
                continue;
            }
            if (a == "--include-timing") {
                include_timing = true;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument("INVALID_ARGUMENT: missing value for " + a);
            kv[a] = argv[++i];
        }
        if (batch) return run_batch();

        McRequest req;
        if (kv.count("--contract")) req.contract = parse_contract(kv["--contract"]);
        if (kv.count("--exercise")) req.exercise = parse_exercise(kv["--exercise"]);
        if (kv.count("--type")) req.type = parse_type(kv["--type"]);
        if (kv.count("--spot")) req.spot = std::stod(kv["--spot"]);
        if (kv.count("--strike")) req.strike = std::stod(kv["--strike"]);
        if (kv.count("--expiry")) req.expiry = std::stod(kv["--expiry"]);
        if (kv.count("--rate")) req.rate = std::stod(kv["--rate"]);
        if (kv.count("--dividend")) req.dividend = std::stod(kv["--dividend"]);
        if (kv.count("--vol")) req.sigma = std::stod(kv["--vol"]);
        if (kv.count("--steps")) req.n_steps = std::stoi(kv["--steps"]);
        if (kv.count("--estimator")) req.estimator = parse_estimator(kv["--estimator"]);
        if (kv.count("--paths")) req.paths = std::stoull(kv["--paths"]);
        if (kv.count("--units")) req.units = std::stoi(kv["--units"]);
        if (kv.count("--seed")) req.master_seed = std::stoull(kv["--seed"]);
        if (kv.count("--threads")) req.threads = std::stoi(kv["--threads"]);

        const McResult res = run_mc(req);
        std::cout << mc_result_json(req, res, include_timing) << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cout << "{\"ok\":false,\"error\":\"" << json_escape(e.what()) << "\"}\n";
        return 2;
    }
}
