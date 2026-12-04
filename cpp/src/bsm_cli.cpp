// bsm_pricer_cli: strict JSON command-line front end for the qtlab BSM library.
//   bsm_pricer_cli --type <call|put> --spot <S> --strike <K> --expiry <T>
//                  --rate <r> --dividend <q> --vol <sigma>
// Success: one-line JSON on stdout, exit 0.  Failure: {"ok":false,"error":"..."}, exit 2.

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

#include "qtlab/bsm.hpp"

namespace {

std::string json_escape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 2);
    for (unsigned char c : text) {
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
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else if (c >= 0x80) {
                    out += '?';  // keep output valid UTF-8 regardless of raw argv bytes
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

std::string json_string(const std::string& text) { return "\"" + json_escape(text) + "\""; }

// Shortest decimal representation (<= 17 significant digits) that round-trips the double.
// NaN/Inf serialize as null (RFC 8259 has no representation for them).
std::string json_number(double value) {
    if (!std::isfinite(value)) return "null";
    char buf[64];
    int precision = 1;
    for (; precision <= 17; ++precision) {
        std::snprintf(buf, sizeof(buf), "%.*g", precision, value);
        if (std::strtod(buf, nullptr) == value) break;
    }
    // %g switches to exponent form for e.g. 100 at 1 digit ("1e+02"); prefer plain decimals
    // for moderate magnitudes (still valid RFC 8259 either way).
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

double parse_double(const std::string& flag, const std::string& token) {
    if (token.empty() ||
        token.find_first_not_of("0123456789+-.eE") != std::string::npos) {
        throw std::invalid_argument("malformed numeric value for " + flag + ": '" + token + "'");
    }
    const char* begin = token.c_str();
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(begin, &end);
    if (end == begin || *end != '\0') {
        throw std::invalid_argument("malformed numeric value for " + flag + ": '" + token + "'");
    }
    return value;
}

int fail(const std::string& message) {
    std::cout << "{\"ok\":false,\"error\":" << json_string(message) << "}\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        static const char* const kFlags[] = {"--type",   "--spot", "--strike", "--expiry",
                                             "--rate",   "--dividend", "--vol"};
        std::map<std::string, std::string> values;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            bool known = false;
            for (const char* flag : kFlags) known = known || (arg == flag);
            if (!known) {
                throw std::invalid_argument("unknown or unexpected argument: '" + arg + "'");
            }
            if (values.count(arg) != 0) throw std::invalid_argument("duplicate flag: " + arg);
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
            values[arg] = argv[++i];
        }
        for (const char* flag : kFlags) {
            if (values.count(flag) == 0) {
                throw std::invalid_argument(std::string("missing required flag: ") + flag);
            }
        }

        const qtlab::OptionType type = qtlab::parse_option_type(values["--type"]);
        const double spot = parse_double("--spot", values["--spot"]);
        const double strike = parse_double("--strike", values["--strike"]);
        const double expiry = parse_double("--expiry", values["--expiry"]);
        const double rate = parse_double("--rate", values["--rate"]);
        const double dividend = parse_double("--dividend", values["--dividend"]);
        const double vol = parse_double("--vol", values["--vol"]);

        const qtlab::BsmResult r = qtlab::bsm_evaluate(type, spot, strike, expiry, rate, dividend, vol);

        std::string json = "{\"ok\":true,\"inputs\":{\"type\":" + json_string(qtlab::to_string(type)) +
                           ",\"spot\":" + json_number(spot) + ",\"strike\":" + json_number(strike) +
                           ",\"expiry\":" + json_number(expiry) + ",\"rate\":" + json_number(rate) +
                           ",\"dividend\":" + json_number(dividend) + ",\"vol\":" + json_number(vol) +
                           "},\"price\":" + json_number(r.price) + ",\"delta\":" + json_number(r.delta) +
                           ",\"gamma\":" + json_number(r.gamma) + ",\"vega\":" + json_number(r.vega) +
                           ",\"vega_unit\":\"per_0.01_vol\",\"warnings\":[";
        for (std::size_t i = 0; i < r.warnings.size(); ++i) {
            if (i != 0) json += ",";
            json += json_string(r.warnings[i]);
        }
        json += "]}\n";
        std::cout << json;
        std::cout.flush();
        return 0;
    } catch (const std::exception& e) {
        return fail(e.what());
    } catch (...) {
        return fail("unknown internal error");
    }
}
