#pragma once
// OE-20 independent finite-difference reference for American / European vanilla options with a
// continuous dividend yield (docs/oe20_spec.md section 3, frozen).
//
// INDEPENDENCE: this header and cpp/src/fd_reference.cpp do NOT include, call or copy anything from
// american.*, implied_vol.*, iv_diagnostics.* or any lattice code. Even the European closed form
// used for the parity checks is re-implemented here (std::erfc), so the reference shares no
// numerical code with the CRR pricer it judges.
//
// Algorithm (frozen): log-spot PDE  V_tau = 1/2 sigma^2 V_xx + mu V_x - r V,  mu = r - q - sigma^2/2,
// uniform grid centred exactly on ln S, second-order central differences, Crank-Nicolson time
// stepping with Rannacher start-up (the first two CN steps are replaced by four implicit-Euler
// half-steps), pointwise-payoff obstacle, cell-averaged (PVF) initial data, and TWO independent
// complementarity solvers that must agree: projected SOR (primary) and Brennan-Schwartz direct
// elimination with projection (cross-check).

#include <string>
#include <vector>

namespace qtlab {
namespace fdref {

constexpr const char* kSolverVersion = "oe20.fd.v1";
constexpr double kPsorOmega = 1.2;
constexpr double kPsorTolRel = 1e-12;        // x max(S, K)
constexpr int kPsorMaxSweeps = 20000;
constexpr double kLcpAgreementRel = 1e-9;    // x max(S, K), PSOR vs Brennan-Schwartz at maturity
constexpr int kLevels = 3;                   // L1 (200,200), L2 (400,400), L3 (800,800)
constexpr int kLevelJ[kLevels] = {200, 400, 800};
constexpr int kLevelM[kLevels] = {200, 400, 800};

enum class Type { Call, Put };
enum class Lcp { Psor, BrennanSchwartz, Linear };  // Linear = European (no projection)

struct Params {
    Type type = Type::Put;
    double spot = 100.0, strike = 100.0, expiry = 1.0, sigma = 0.2, rate = 0.0, dividend = 0.0;
};

// ---- elementary helpers (independent re-implementations) ---------------------------------------
double bsm_price(const Params& p);               // European closed form, needs expiry > 0 and sigma > 0
double intrinsic(const Params& p);               // max(+-(S - K), 0)
double half_width(const Params& p);              // W = max(6 s sqrt(T), |ln(K/S)| + 4 s sqrt(T))
double zero_vol_american(const Params& p);       // exact sigma = 0, T > 0: max over {0, T, tau*} (spec 3.6)

// ---- one PDE solve at fixed (J, M, W) -----------------------------------------------------------
struct SolveResult {
    std::vector<double> v;        // final values V(x_0..x_2J) at tau = T
    bool converged = true;        // PSOR met its tolerance at every step (always true for direct solvers)
    int max_sweeps = 0;           // worst PSOR sweep count over the time steps
    long total_sweeps = 0;
    bool m_matrix_ok = true;      // 1 + theta*dt*r > 0 for every step (spec: unstable_m_matrix otherwise)
    double peclet = 0.0;          // |mu| dx / sigma^2
};
SolveResult solve(const Params& p, bool american, Lcp lcp, int J, int M, double W);

// Spot at grid node j (centre node J is exactly S).
double node_spot(const Params& p, int J, double W, int j);

// ---- three-level reference ------------------------------------------------------------------------
struct Quantity {
    double v[kLevels] = {0.0, 0.0, 0.0};
    double v_r = 0.0;           // Richardson V3 + (V3 - V2)/3
    double e_ref = 0.0;         // |V3 - V2|
    double order = 0.0;         // log2(|V1-V2| / |V2-V3|), 0 when undefined
    bool stable = false;        // spec 3.7 (a),(b) for this quantity
    std::string why;            // empty when stable
};

struct Reference {
    Params params;
    bool exact_boundary = false;        // T == 0 or sigma == 0: closed form, no PDE
    std::string boundary_kind;          // "expired" | "zero_vol" | ""
    Quantity price, delta, gamma, vega; // American (vega per +0.01 vol, h = min(0.01, sigma/2))
    Quantity euro;                      // European price from the same grids
    double intrinsic = 0.0;
    double bsm = 0.0;                   // closed-form European price
    // reference-level diagnostics (spec 3.3, 3.4, 3.7)
    bool psor_converged = true;
    bool peclet_ok = true;
    bool m_matrix_ok = true;
    bool lcp_ok = true;                 // PSOR vs Brennan-Schwartz <= 1e-9 max(S,K) at every level
    double lcp_max_diff = 0.0;
    int max_sweeps = 0;
    double peclet = 0.0;
    // I-LB (per level, worst case over nodes): American - intrinsic and American - European
    double lb_min_vs_intrinsic = 0.0;
    double lb_min_vs_european = 0.0;
    // number of central-region nodes (|x - ln S| <= W/2) where American - European > 1e-8 S (I-ZDC support)
    int central_early_exercise_nodes = 0;
    std::string status;                 // "stable" | "reference_unstable:<reason>[,<reason>]" | "exact_boundary"
};
Reference reference(const Params& p, bool with_vega = true);

// Richardson / stability bookkeeping shared by Reference and tests (scale = natural unit of the quantity).
Quantity richardson(const double v[kLevels], double scale);

}  // namespace fdref
}  // namespace qtlab
