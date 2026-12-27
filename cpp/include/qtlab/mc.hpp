#pragma once
// OE-51: Deterministic Monte Carlo engine for European vanilla (BSM control) and discretely
// sampled arithmetic Asian calls with exact geometric control variate (docs/oe51_spec.md).
//
// EXPLICIT NON-CLAIM: OE-51 makes NO American-option simulation claim (no Longstaff-Schwartz,
// no exercise policy). Any request with Exercise::American is rejected with an explicit
// "no American simulation" INVALID_ARGUMENT error.
//
// Determinism contract (docs/oe51_spec.md section 2 + Erratum OE51-E1):
// - PRNG: std::mt19937_64; uniform01_from_u64(x) maps x -> ((x >> 11) + 0.5) * 2^-53
//   clamped strictly inside (0, 1) via std::nextafter(1.0, 0.0) if tie-to-even rounds to 1.0.
// - Inverse normal: Wichura (1988) Algorithm AS 241 (PPND16, as241_inv_normal);
//   std::normal_distribution and Box-Muller are forbidden.
// - Per-unit stream seeding (Erratum OE51-E1): h0 = splitmix64(master_seed);
//   unit b: splitmix64(h0 + (b + 1) * 0x9e3779b97f4a7c15ULL), b = 0..B-1;
//   pilot stream: splitmix64(h0 ^ 0xC0FFEEULL) with 16,384 pilot paths.
// - Bitwise identical across thread counts (1 vs N threads) on the same binary.

#include <cstdint>
#include <string>
#include <vector>

namespace qtlab {
namespace mc {

constexpr const char* kEngineVersion = "oe51.mc.v1";
constexpr std::uint64_t kPilotSeedMask = 0xC0FFEEULL;
constexpr std::uint64_t kPilotPaths = 16384ULL;
constexpr int kDefaultUnits = 32;
constexpr double kT31_975 = 2.0395;  // Frozen t_{31, 0.975} per docs/oe51_spec.md section 3

enum class Contract { European, Asian };
enum class Exercise { European, American };
enum class OptionType { Call, Put };
enum class Estimator { Plain, Antithetic, ControlVariate, ControlVariateBeta1, PlainGeometric };

// Deterministic RNG & inverse normal primitives (exposed for T1/AS241/OE51-E1 unit tests).
std::uint64_t splitmix64(std::uint64_t x);
std::uint64_t unit_stream_seed(std::uint64_t master_seed, int unit_index);
std::uint64_t pilot_stream_seed(std::uint64_t master_seed);
double uniform01_from_u64(std::uint64_t x);
double as241_inv_normal(double p);

// Exact closed-form analytical references (independent of M2A CRR).
double bsm_european_price(OptionType type, double spot, double strike, double expiry, double rate,
                          double dividend, double sigma);

struct GeometricMoments {
    double mu_g = 0.0;
    double sigma_g2 = 0.0;
    double sigma_g = 0.0;
    double price = 0.0;
};
GeometricMoments discrete_geometric_asian_call(double spot, double strike, double expiry, double rate,
                                               double dividend, double sigma, int n_steps);

// Student-t 97.5% quantile (returns frozen 2.0395 for df == 31, high-precision approximation otherwise).
double student_t_975(int df);

struct McRequest {
    Contract contract = Contract::European;
    Exercise exercise = Exercise::European;
    OptionType type = OptionType::Call;
    double spot = 100.0;
    double strike = 100.0;
    double expiry = 1.0;
    double rate = 0.05;
    double dividend = 0.02;
    double sigma = 0.20;
    int n_steps = 12;              // monitoring dates for Asian (must be >= 1)
    Estimator estimator = Estimator::Plain;
    std::uint64_t paths = 1ULL << 16;  // M total work units
    int units = kDefaultUnits;         // B independent replication units (>= 2)
    std::uint64_t master_seed = 20260301ULL;
    int threads = 1;                   // >= 1; output is bit-identical across thread counts
};

struct McResult {
    std::string version = kEngineVersion;
    double estimate = 0.0;
    double se = 0.0;
    double ci_low = 0.0;
    double ci_high = 0.0;
    double t_crit = kT31_975;
    double var_per_work = 0.0;     // M * se^2
    double beta = 0.0;             // fitted pilot beta (or 1.0 for cv_beta1, 0.0 otherwise)
    std::uint64_t pilot_paths = 0; // 16,384 when pilot used, 0 otherwise
    double control_mean = 0.0;     // Se^{-qT} for European CV, C_G for Asian CV, NaN otherwise
    double closed_form = 0.0;      // BSM for European, C_G for PlainGeometric, NaN for Arithmetic Asian
    double wall_seconds = 0.0;     // elapsed time (not included in deterministic hash)
    std::vector<double> unit_means;
};

// Validate request (throws std::invalid_argument with "INVALID_ARGUMENT: ..." or "no American simulation").
void validate_request(const McRequest& req);

// Run Monte Carlo simulation deterministically.
McResult run_mc(const McRequest& req);

// Deterministic JSON representation (omits wall_seconds so SHA-256 is bit-identical across runs & threads).
std::string mc_result_json(const McRequest& req, const McResult& res, bool include_timing = false);

std::string to_string(Contract c);
std::string to_string(OptionType t);
std::string to_string(Estimator e);

}  // namespace mc
}  // namespace qtlab
