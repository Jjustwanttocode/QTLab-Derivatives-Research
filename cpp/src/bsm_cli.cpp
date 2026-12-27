// bsm_pricer_cli: strict JSON command-line front end for the qtlab option library.
//
// Legacy (M1) European price mode, output byte-for-byte unchanged:
//   bsm_pricer_cli --type <call|put> --spot <S> --strike <K> --expiry <T>
//                  --rate <r> --dividend <q> --vol <sigma>
// M2A extensions (docs/m2a_spec.md section 2.5):
//   --mode <price|iv> (default price)   --exercise <european|american> (default european)
//   --steps <N> (American only)         --market-price <P> (iv mode only)
//   --batch-stdin                       NDJSON request/response over stdin/stdout
// OE-10 opt-in (docs/oe10_spec.md section 4.3): --iv-diagnostics (no value, --mode iv only) and the NDJSON
//   key "diagnostics" (JSON boolean, iv mode only) append the oe10.v1 identifiability object to the IV
//   response; without them the output is byte-identical to M2A / OE-11.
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
#include <utility>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#include "qtlab/american.hpp"
#include "qtlab/bsm.hpp"
#include "qtlab/implied_vol.hpp"
#include "qtlab/iv_diagnostics.hpp"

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

// Like json_string but passes already-validated UTF-8 through (used only for echoed batch ids).
std::string json_string_utf8(const std::string& text) {
    std::string out = "\"";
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
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += "\"";
    return out;
}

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

std::string json_int(int value) { return std::to_string(value); }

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

// ---------------------------------------------------------------------------------------------
// Shared request model + response builders (single-shot CLI and batch mode).
// ---------------------------------------------------------------------------------------------

struct Request {
    bool iv_mode = false;
    bool american = false;
    qtlab::OptionType type = qtlab::OptionType::Call;
    double spot = 0.0, strike = 0.0, expiry = 0.0, rate = 0.0, dividend = 0.0;
    double vol = 0.0;           // price mode
    double market_price = 0.0;  // iv mode
    int steps = qtlab::kDefaultSteps;
    bool diagnostics = false;   // OE-10: append the oe10.v1 object to an IV response (iv mode only)
};

std::string json_warnings(const std::vector<std::string>& warnings) {
    std::string out = "[";
    for (std::size_t i = 0; i < warnings.size(); ++i) {
        if (i != 0) out += ",";
        out += json_string(warnings[i]);
    }
    out += "]";
    return out;
}

std::string common_inputs(const Request& q) {
    return "{\"type\":" + json_string(qtlab::to_string(q.type)) + ",\"spot\":" + json_number(q.spot) +
           ",\"strike\":" + json_number(q.strike) + ",\"expiry\":" + json_number(q.expiry) +
           ",\"rate\":" + json_number(q.rate) + ",\"dividend\":" + json_number(q.dividend);
}

// Legacy M1 European price JSON (byte-for-byte as the original CLI). No trailing newline.
std::string european_price_json(const Request& q) {
    const qtlab::BsmResult r =
        qtlab::bsm_evaluate(q.type, q.spot, q.strike, q.expiry, q.rate, q.dividend, q.vol);
    std::string json = "{\"ok\":true,\"inputs\":{\"type\":" + json_string(qtlab::to_string(q.type)) +
                       ",\"spot\":" + json_number(q.spot) + ",\"strike\":" + json_number(q.strike) +
                       ",\"expiry\":" + json_number(q.expiry) + ",\"rate\":" + json_number(q.rate) +
                       ",\"dividend\":" + json_number(q.dividend) + ",\"vol\":" + json_number(q.vol) +
                       "},\"price\":" + json_number(r.price) + ",\"delta\":" + json_number(r.delta) +
                       ",\"gamma\":" + json_number(r.gamma) + ",\"vega\":" + json_number(r.vega) +
                       ",\"vega_unit\":\"per_0.01_vol\",\"warnings\":[";
    for (std::size_t i = 0; i < r.warnings.size(); ++i) {
        if (i != 0) json += ",";
        json += json_string(r.warnings[i]);
    }
    json += "]}";
    return json;
}

std::string american_price_json(const Request& q) {
    const qtlab::AmericanResult r = qtlab::american_crr_evaluate(
        q.type, q.spot, q.strike, q.expiry, q.rate, q.dividend, q.vol, q.steps);
    std::string json = "{\"ok\":true,\"mode\":\"price\",\"exercise\":\"american\",\"inputs\":" +
                       common_inputs(q) + ",\"vol\":" + json_number(q.vol) +
                       ",\"steps\":" + json_int(q.steps) + "},\"price\":" + json_number(r.price) +
                       ",\"delta\":" + json_number(r.delta) + ",\"gamma\":" + json_number(r.gamma) +
                       ",\"vega\":" + json_number(r.vega) + ",\"vega_unit\":\"per_0.01_vol\"";
    if (r.exact_boundary) {
        json += ",\"model\":\"exact_boundary\",\"smoothing\":null,\"estimator\":null";
    } else {
        json += ",\"model\":\"crr_binomial\",\"smoothing\":\"average_n_n_plus_1\","
                "\"estimator\":\"control_variate_bsm\"";
    }
    json += ",\"steps_effective\":" + json_int(r.steps_effective) +
            ",\"crr_american_price\":" + json_number(r.crr_american_price) +
            ",\"crr_european_price\":" + json_number(r.crr_european_price) +
            ",\"bsm_european_price\":" + json_number(r.bsm_european_price) +
            ",\"early_exercise_premium\":" + json_number(r.early_exercise_premium) +
            ",\"intrinsic\":" + json_number(r.intrinsic) +
            ",\"intrinsic_floor_applied\":" + (r.intrinsic_floor_applied ? "true" : "false") +
            ",\"exercise_time\":" + json_number(r.exercise_time) +
            ",\"warnings\":" + json_warnings(r.warnings) + "}";
    return json;
}

std::string iv_json(const Request& q) {
    const qtlab::ExerciseStyle style =
        q.american ? qtlab::ExerciseStyle::American : qtlab::ExerciseStyle::European;
    const qtlab::ImpliedVolResult r = qtlab::implied_vol(style, q.type, q.spot, q.strike, q.expiry,
                                                         q.rate, q.dividend, q.market_price, q.steps);
    std::string json = std::string("{\"ok\":true,\"mode\":\"iv\",\"exercise\":\"") +
                       qtlab::to_string(style) + "\",\"inputs\":" + common_inputs(q) +
                       ",\"market_price\":" + json_number(q.market_price);
    if (q.american) json += ",\"steps\":" + json_int(q.steps);
    json += "},\"iv\":" + json_number(r.iv) + ",\"reason_code\":" + json_string(qtlab::to_string(r.reason)) +
            ",\"iterations\":" + json_int(r.iterations) + ",\"residual\":" + json_number(r.residual) +
            ",\"sigma_lo\":" + json_number(r.sigma_lo) + ",\"sigma_hi\":" + json_number(r.sigma_hi) +
            ",\"lower_bound\":" + json_number(r.lower_bound) +
            ",\"upper_bound\":" + json_number(r.upper_bound) + ",\"intrinsic\":" + json_number(r.intrinsic) +
            ",\"steps_effective\":" +
            ((q.american && r.steps_effective > 0) ? json_int(r.steps_effective) : std::string("null")) +
            ",\"warnings\":" + json_warnings(r.warnings);
    if (q.diagnostics) {
        // The legacy object is emitted unchanged through "warnings":[...]; one key is appended.
        json += ",\"diagnostics\":" +
                qtlab::iv_diagnostics_json(qtlab::implied_vol_diagnostics(
                    style, q.type, q.spot, q.strike, q.expiry, q.rate, q.dividend, q.market_price, q.steps, r));
    }
    json += "}";
    return json;
}

// Evaluates the request. Throws std::invalid_argument (domain) / qtlab::NumericalFailure.
// Returns the single-mode JSON object starting at "ok" (no trailing newline).
std::string run_request(const Request& q) {
    if (q.iv_mode) return iv_json(q);
    return q.american ? american_price_json(q) : european_price_json(q);
}

constexpr int kMaxCliSteps = qtlab::kMaxSteps;

int parse_steps_token(const std::string& token) {
    if (token.empty() || token.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("malformed integer value for --steps: '" + token + "'");
    }
    long long value = 0;
    for (char c : token) {
        value = value * 10 + (c - '0');
        if (value > kMaxCliSteps) break;
    }
    if (value < qtlab::kMinSteps || value > kMaxCliSteps) {
        throw std::invalid_argument("--steps must be between " + std::to_string(qtlab::kMinSteps) +
                                    " and " + std::to_string(kMaxCliSteps));
    }
    return static_cast<int>(value);
}

// ---------------------------------------------------------------------------------------------
// Minimal strict JSON parser (RFC 8259 subset: one flat request object per NDJSON line).
// ---------------------------------------------------------------------------------------------

class RequestError : public std::runtime_error {
public:
    explicit RequestError(const std::string& what) : std::runtime_error(what) {}
};

struct JsonValue {
    enum Kind { Null, Bool, Number, String, Nested } kind = Null;
    std::string text;  // raw token for Number; decoded UTF-8 for String; "true"/"false" for Bool
};

bool valid_utf8(const std::string& s) {
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            ++i;
            continue;
        }
        int len;
        unsigned int cp;
        if (c >= 0xC2 && c <= 0xDF) {
            len = 2;
            cp = c & 0x1F;
        } else if (c >= 0xE0 && c <= 0xEF) {
            len = 3;
            cp = c & 0x0F;
        } else if (c >= 0xF0 && c <= 0xF4) {
            len = 4;
            cp = c & 0x07;
        } else {
            return false;
        }
        if (i + static_cast<std::size_t>(len) > n) return false;
        for (int k = 1; k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + static_cast<std::size_t>(k)]);
            if ((cc & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (len == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) return false;
        if (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) return false;
        i += static_cast<std::size_t>(len);
    }
    return true;
}

std::size_t utf8_length(const std::string& s) {
    std::size_t count = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) ++count;
    }
    return count;
}

void append_utf8(std::string& out, unsigned int cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : s_(text) {}

    // Parses exactly one flat top-level object; trailing non-whitespace is an error.
    std::vector<std::pair<std::string, JsonValue>> parse_object() {
        std::vector<std::pair<std::string, JsonValue>> members;
        skip_ws();
        expect('{', "request must be a JSON object");
        skip_ws();
        if (peek() == '}') {
            ++pos_;
        } else {
            for (;;) {
                skip_ws();
                if (peek() != '"') throw RequestError("malformed JSON: expected object key string");
                std::string key = parse_string();
                for (const auto& m : members) {
                    if (m.first == key) throw RequestError("duplicate key: " + key);
                }
                skip_ws();
                expect(':', "malformed JSON: expected ':' after key");
                skip_ws();
                JsonValue value = parse_value(0);
                members.emplace_back(std::move(key), std::move(value));
                skip_ws();
                const int c = peek();
                if (c == ',') {
                    ++pos_;
                    continue;
                }
                if (c == '}') {
                    ++pos_;
                    break;
                }
                throw RequestError("malformed JSON: expected ',' or '}'");
            }
        }
        skip_ws();
        if (pos_ != s_.size()) throw RequestError("malformed JSON: trailing characters after object");
        return members;
    }

private:
    const std::string& s_;
    std::size_t pos_ = 0;

    int peek() const { return pos_ < s_.size() ? static_cast<unsigned char>(s_[pos_]) : -1; }

    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    void expect(char c, const char* message) {
        if (peek() != static_cast<unsigned char>(c)) throw RequestError(message);
        ++pos_;
    }

    bool consume_literal(const char* lit) {
        const std::string l(lit);
        if (s_.compare(pos_, l.size(), l) == 0) {
            pos_ += l.size();
            return true;
        }
        return false;
    }

    unsigned int parse_hex4() {
        if (pos_ + 4 > s_.size()) throw RequestError("malformed JSON: bad \\u escape");
        unsigned int v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<unsigned int>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned int>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned int>(c - 'A' + 10);
            else throw RequestError("malformed JSON: bad \\u escape");
        }
        return v;
    }

    std::string parse_string() {
        ++pos_;  // opening quote
        std::string out;
        for (;;) {
            if (pos_ >= s_.size()) throw RequestError("malformed JSON: unterminated string");
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20) throw RequestError("malformed JSON: control character in string");
            if (c != '\\') {
                out += static_cast<char>(c);
                continue;
            }
            if (pos_ >= s_.size()) throw RequestError("malformed JSON: unterminated escape");
            const char e = s_[pos_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned int cp = parse_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            const unsigned int lo = parse_hex4();
                            if (lo < 0xDC00 || lo > 0xDFFF) {
                                throw RequestError("malformed JSON: invalid surrogate pair");
                            }
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else {
                            throw RequestError("malformed JSON: lone surrogate");
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        throw RequestError("malformed JSON: lone surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: throw RequestError("malformed JSON: invalid escape");
            }
        }
    }

    std::string parse_number_token() {
        const std::size_t start = pos_;
        if (peek() == '-') ++pos_;
        if (peek() == '0') {
            ++pos_;
        } else if (peek() >= '1' && peek() <= '9') {
            while (peek() >= '0' && peek() <= '9') ++pos_;
        } else {
            throw RequestError("malformed JSON: invalid number");
        }
        if (peek() == '.') {
            ++pos_;
            if (!(peek() >= '0' && peek() <= '9')) throw RequestError("malformed JSON: invalid number");
            while (peek() >= '0' && peek() <= '9') ++pos_;
        }
        if (peek() == 'e' || peek() == 'E') {
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            if (!(peek() >= '0' && peek() <= '9')) throw RequestError("malformed JSON: invalid number");
            while (peek() >= '0' && peek() <= '9') ++pos_;
        }
        return s_.substr(start, pos_ - start);
    }

    JsonValue parse_value(int depth) {
        if (depth > 32) throw RequestError("malformed JSON: nesting too deep");
        JsonValue v;
        const int c = peek();
        if (c == '"') {
            v.kind = JsonValue::String;
            v.text = parse_string();
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            v.kind = JsonValue::Number;
            v.text = parse_number_token();
        } else if (c == 't') {
            if (!consume_literal("true")) throw RequestError("malformed JSON: invalid literal");
            v.kind = JsonValue::Bool;
            v.text = "true";
        } else if (c == 'f') {
            if (!consume_literal("false")) throw RequestError("malformed JSON: invalid literal");
            v.kind = JsonValue::Bool;
            v.text = "false";
        } else if (c == 'n') {
            if (!consume_literal("null")) throw RequestError("malformed JSON: invalid literal");
            v.kind = JsonValue::Null;
        } else if (c == '{' || c == '[') {
            v.kind = JsonValue::Nested;
            skip_nested(depth);
        } else {
            throw RequestError("malformed JSON: unexpected token");
        }
        return v;
    }

    // Validates (and discards) a nested object/array so syntax errors are still reported.
    void skip_nested(int depth) {
        const char open = s_[pos_++];
        const char close = (open == '{') ? '}' : ']';
        skip_ws();
        if (peek() == static_cast<unsigned char>(close)) {
            ++pos_;
            return;
        }
        for (;;) {
            skip_ws();
            if (open == '{') {
                if (peek() != '"') throw RequestError("malformed JSON: expected object key string");
                parse_string();
                skip_ws();
                expect(':', "malformed JSON: expected ':' after key");
                skip_ws();
            }
            parse_value(depth + 1);
            skip_ws();
            const int c = peek();
            if (c == ',') {
                ++pos_;
                continue;
            }
            if (c == static_cast<unsigned char>(close)) {
                ++pos_;
                return;
            }
            throw RequestError("malformed JSON: expected ',' or closing bracket");
        }
    }
};

// ---------------------------------------------------------------------------------------------
// Batch (NDJSON) mode.
// ---------------------------------------------------------------------------------------------

constexpr std::size_t kMaxLineBytes = 65536;

class LineReader {
public:
    // Returns false at EOF with no pending characters. A final line without '\n' still counts.
    bool read(std::string& line, bool& too_long) {
        line.clear();
        too_long = false;
        bool any = false;
        for (;;) {
            const int c = next();
            if (c < 0) return any;
            any = true;
            if (c == '\n') return true;
            if (line.size() < kMaxLineBytes + 2) {
                line.push_back(static_cast<char>(c));
            } else {
                too_long = true;
            }
        }
    }

private:
    char buf_[1 << 16];
    std::size_t len_ = 0, pos_ = 0;
    bool eof_ = false;

    // OE-11: stdio fread() blocks until the whole buffer is full or EOF, so on an open pipe a
    // short flushed request line got no reply until the client closed stdin. A raw read()
    // returns as soon as ANY bytes are available, so each '\n'-terminated line is answered
    // immediately while the byte-exact framing (65,536-byte limit, CRLF, overflow recovery) is
    // unchanged. Returns the byte count, 0 at EOF/error.
    static std::size_t read_available(char* dst, std::size_t cap) {
#ifdef _WIN32
        const int n = _read(_fileno(stdin), dst, static_cast<unsigned int>(cap));
        return n > 0 ? static_cast<std::size_t>(n) : 0;
#else
        for (;;) {
            const ssize_t n = ::read(STDIN_FILENO, dst, cap);
            if (n >= 0) return static_cast<std::size_t>(n);
            if (errno != EINTR) return 0;
        }
#endif
    }

    int next() {
        if (pos_ >= len_) {
            if (eof_) return -1;
            len_ = read_available(buf_, sizeof(buf_));
            pos_ = 0;
            if (len_ == 0) {
                eof_ = true;
                return -1;
            }
        }
        return static_cast<unsigned char>(buf_[pos_++]);
    }
};

double json_to_double(const JsonValue& v, const char* name) {
    if (v.kind != JsonValue::Number) throw RequestError(std::string(name) + " must be a JSON number");
    return std::strtod(v.text.c_str(), nullptr);
}

int json_to_steps(const JsonValue& v) {
    if (v.kind != JsonValue::Number) throw RequestError("steps must be a JSON integer");
    std::size_t i = (!v.text.empty() && v.text[0] == '-') ? 1 : 0;
    if (v.text.find_first_not_of("0123456789", i) != std::string::npos) {
        throw RequestError("steps must be a JSON integer (no fraction or exponent)");
    }
    const bool negative = (i == 1);
    long long value = 0;
    for (; i < v.text.size(); ++i) {
        value = value * 10 + (v.text[i] - '0');
        if (value > kMaxCliSteps) break;
    }
    if (negative) value = -value;
    if (value < qtlab::kMinSteps || value > kMaxCliSteps) {
        throw std::invalid_argument("steps must be between " + std::to_string(qtlab::kMinSteps) +
                                    " and " + std::to_string(kMaxCliSteps));
    }
    return static_cast<int>(value);
}

std::string batch_error(const std::string& id_json, long long line, const char* code,
                        const std::string& message) {
    return "{\"id\":" + id_json + ",\"line\":" + std::to_string(line) +
           ",\"ok\":false,\"error_code\":\"" + code + "\",\"error\":" + json_string(message) + "}";
}

std::string handle_batch_line(std::string line, bool too_long, long long lineno) {
    std::string id_json = "null";
    try {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (too_long || line.size() > kMaxLineBytes) {
            throw RequestError("request line exceeds " + std::to_string(kMaxLineBytes) + " bytes");
        }
        if (line.find_first_not_of(" \t") == std::string::npos) throw RequestError("blank request line");
        if (!valid_utf8(line)) throw RequestError("request line is not valid UTF-8");

        JsonParser parser(line);
        const std::vector<std::pair<std::string, JsonValue>> members = parser.parse_object();

        // Extract a valid id first so even unknown-key errors can echo it.
        for (const auto& m : members) {
            if (m.first == "id") {
                if (m.second.kind != JsonValue::String || utf8_length(m.second.text) > 256) {
                    throw RequestError("id must be a string of at most 256 characters");
                }
                id_json = json_string_utf8(m.second.text);
                break;
            }
        }

        static const char* const kKeys[] = {"id",     "mode",     "exercise", "type",
                                            "spot",   "strike",   "expiry",   "rate",
                                            "dividend", "vol",    "market_price", "steps",
                                            "diagnostics"};
        std::map<std::string, JsonValue> kv;
        for (const auto& m : members) {
            bool known = false;
            for (const char* k : kKeys) known = known || (m.first == k);
            if (!known) throw RequestError("unknown key: " + m.first);
            kv[m.first] = m.second;
        }

        Request q;
        std::string mode = "price";
        std::string exercise = "european";
        if (kv.count("mode") != 0) {
            if (kv["mode"].kind != JsonValue::String) throw RequestError("mode must be a string");
            mode = kv["mode"].text;
        }
        if (kv.count("exercise") != 0) {
            if (kv["exercise"].kind != JsonValue::String) throw RequestError("exercise must be a string");
            exercise = kv["exercise"].text;
        }
        if (mode != "price" && mode != "iv") throw RequestError("mode must be \"price\" or \"iv\"");
        if (exercise != "european" && exercise != "american") {
            throw RequestError("exercise must be \"european\" or \"american\"");
        }
        q.iv_mode = (mode == "iv");
        q.american = (exercise == "american");

        // Mode matrix (shared with the CLI): required / forbidden keys.
        if (q.iv_mode) {
            if (kv.count("vol") != 0) throw RequestError("vol is not allowed in iv mode");
            if (kv.count("market_price") == 0) throw RequestError("missing required key: market_price");
        } else {
            if (kv.count("market_price") != 0) throw RequestError("market_price is only allowed in iv mode");
            if (kv.count("vol") == 0) throw RequestError("missing required key: vol");
        }
        if (kv.count("steps") != 0 && !q.american) {
            throw RequestError("steps is only allowed with exercise \"american\"");
        }
        if (kv.count("diagnostics") != 0) {
            if (kv["diagnostics"].kind != JsonValue::Bool) throw RequestError("diagnostics must be a JSON boolean");
            if (!q.iv_mode) throw RequestError("diagnostics is only allowed in iv mode");
            q.diagnostics = (kv["diagnostics"].text == "true");
        }
        for (const char* k : {"type", "spot", "strike", "expiry", "rate", "dividend"}) {
            if (kv.count(k) == 0) throw RequestError(std::string("missing required key: ") + k);
        }
        if (kv["type"].kind != JsonValue::String) throw RequestError("type must be a string");
        q.spot = json_to_double(kv["spot"], "spot");
        q.strike = json_to_double(kv["strike"], "strike");
        q.expiry = json_to_double(kv["expiry"], "expiry");
        q.rate = json_to_double(kv["rate"], "rate");
        q.dividend = json_to_double(kv["dividend"], "dividend");
        if (q.iv_mode) {
            q.market_price = json_to_double(kv["market_price"], "market_price");
        } else {
            q.vol = json_to_double(kv["vol"], "vol");
        }
        bool steps_ok = true;
        int steps = qtlab::kDefaultSteps;
        std::string steps_error;
        if (kv.count("steps") != 0) {
            // Type errors are INVALID_REQUEST; range errors are INVALID_ARGUMENT (below).
            const JsonValue& sv = kv["steps"];
            if (sv.kind != JsonValue::Number) throw RequestError("steps must be a JSON integer");
            std::size_t i = (!sv.text.empty() && sv.text[0] == '-') ? 1 : 0;
            if (sv.text.find_first_not_of("0123456789", i) != std::string::npos) {
                throw RequestError("steps must be a JSON integer (no fraction or exponent)");
            }
            try {
                steps = json_to_steps(sv);
            } catch (const std::invalid_argument& e) {
                steps_ok = false;
                steps_error = e.what();
            }
        }

        // ---- Domain stage (INVALID_ARGUMENT / NUMERICAL_FAILURE). ----
        q.type = qtlab::parse_option_type(kv["type"].text);
        if (!steps_ok) throw std::invalid_argument(steps_error);
        q.steps = steps;
        const std::string body = run_request(q);
        return "{\"id\":" + id_json + ",\"line\":" + std::to_string(lineno) + "," + body.substr(1);
    } catch (const RequestError& e) {
        return batch_error(id_json, lineno, "INVALID_REQUEST", e.what());
    } catch (const qtlab::NumericalFailure& e) {
        return batch_error(id_json, lineno, "NUMERICAL_FAILURE", e.what());
    } catch (const std::invalid_argument& e) {
        return batch_error(id_json, lineno, "INVALID_ARGUMENT", e.what());
    } catch (const std::exception& e) {
        return batch_error(id_json, lineno, "INVALID_ARGUMENT", e.what());
    }
}

int run_batch() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);   // no CRLF translation / Ctrl-Z EOF: framing is byte exact
    _setmode(_fileno(stdout), _O_BINARY);  // NDJSON lines end in a bare '\n'
#endif
    LineReader reader;
    std::string line;
    bool too_long = false;
    long long lineno = 0;
    while (reader.read(line, too_long)) {
        ++lineno;
        std::string out = handle_batch_line(line, too_long, lineno);
        out += '\n';
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        static const char* const kFlags[] = {"--type",   "--spot", "--strike", "--expiry",
                                             "--rate",   "--dividend", "--vol"};
        static const char* const kNewFlags[] = {"--mode", "--exercise", "--steps", "--market-price"};
        std::map<std::string, std::string> values;
        bool batch = false;
        bool iv_diagnostics = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--batch-stdin") {
                if (batch) throw std::invalid_argument("duplicate flag: " + arg);
                batch = true;
                continue;
            }
            if (arg == "--iv-diagnostics") {   // boolean flag: takes no value
                if (iv_diagnostics) throw std::invalid_argument("duplicate flag: " + arg);
                iv_diagnostics = true;
                continue;
            }
            bool known = false;
            for (const char* flag : kFlags) known = known || (arg == flag);
            for (const char* flag : kNewFlags) known = known || (arg == flag);
            if (!known) {
                throw std::invalid_argument("unknown or unexpected argument: '" + arg + "'");
            }
            if (values.count(arg) != 0) throw std::invalid_argument("duplicate flag: " + arg);
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
            values[arg] = argv[++i];
        }
        if (batch) {
            if (!values.empty() || iv_diagnostics) {
                throw std::invalid_argument("--batch-stdin cannot be combined with any other flag");
            }
            return run_batch();
        }

        Request q;
        std::string mode = "price";
        std::string exercise = "european";
        if (values.count("--mode") != 0) {
            mode = values["--mode"];
            if (mode != "price" && mode != "iv") {
                throw std::invalid_argument("invalid --mode '" + mode + "': must be 'price' or 'iv'");
            }
        }
        if (values.count("--exercise") != 0) {
            exercise = values["--exercise"];
            if (exercise != "european" && exercise != "american") {
                throw std::invalid_argument("invalid --exercise '" + exercise +
                                            "': must be 'european' or 'american'");
            }
        }
        q.iv_mode = (mode == "iv");
        q.american = (exercise == "american");

        // Mode matrix: forbidden flags first, then required flags.
        if (iv_diagnostics && !q.iv_mode) {
            throw std::invalid_argument("--iv-diagnostics is only allowed with --mode iv");
        }
        q.diagnostics = iv_diagnostics;
        if (q.iv_mode) {
            if (values.count("--vol") != 0) throw std::invalid_argument("--vol is not allowed with --mode iv");
        } else {
            if (values.count("--market-price") != 0) {
                throw std::invalid_argument("--market-price is only allowed with --mode iv");
            }
        }
        if (values.count("--steps") != 0 && !q.american) {
            throw std::invalid_argument("--steps is only allowed with --exercise american");
        }
        for (const char* flag : kFlags) {
            if (q.iv_mode && std::string(flag) == "--vol") continue;
            if (values.count(flag) == 0) {
                throw std::invalid_argument(std::string("missing required flag: ") + flag);
            }
        }
        if (q.iv_mode && values.count("--market-price") == 0) {
            throw std::invalid_argument("missing required flag: --market-price");
        }

        q.type = qtlab::parse_option_type(values["--type"]);
        q.spot = parse_double("--spot", values["--spot"]);
        q.strike = parse_double("--strike", values["--strike"]);
        q.expiry = parse_double("--expiry", values["--expiry"]);
        q.rate = parse_double("--rate", values["--rate"]);
        q.dividend = parse_double("--dividend", values["--dividend"]);
        if (q.iv_mode) {
            q.market_price = parse_double("--market-price", values["--market-price"]);
        } else {
            q.vol = parse_double("--vol", values["--vol"]);
        }
        if (values.count("--steps") != 0) q.steps = parse_steps_token(values["--steps"]);

        const std::string json = run_request(q) + "\n";
        std::cout << json;
        std::cout.flush();
        return 0;
    } catch (const std::exception& e) {
        return fail(e.what());
    } catch (...) {
        return fail("unknown internal error");
    }
}
