#pragma once
// OE-50: Event-aligned discrete cash-dividend finite-difference pricer (docs/oe50_spec.md, frozen).
//
// Opt-in module: leaves M1 BSM, M2A CRR, CLI, bridge, and OE-20 fd_reference completely untouched.
// Empty / all-zero / out-of-horizon schedules delegate directly to qtlab::fdref::reference(...)
// so R1 and R2 are bitwise identical to OE-20.

#include <string>
#include <vector>

#include "qtlab/fd_reference.hpp"

namespace qtlab {
namespace discdiv {

constexpr const char* kSolverVersion = "oe50.discdiv.v1";
constexpr int kLevels = qtlab::fdref::kLevels;
constexpr int kLevelJ[kLevels] = {400, 800, 1600};
constexpr int kLevelM[kLevels] = {400, 800, 1600};
// Tighter PSOR stopping tolerance (OE-50-CORR-R1) so accumulated PSOR-vs-Thomas error across
// event-aligned uniform-S steps satisfies R7 (lb_min_vs_european >= -1e-10 * S) on all active schedules.
constexpr double kPsorTolRel = 1e-13;

enum class Dynamics {
    CashJump,      // Production OE-50 model: S(t_k^+) = max(S(t_k^-) - D_k, 0), q forced to 0
    Proportional,  // Validation-only (R4): S(t_k^+) = (1 - D_k) * S(t_k^-), where D_k in [0, 1)
    Escrowed       // Contrast-only (Black 1975): no-jump PDE at S* = S - sum D_k e^{-r t_k}
};

struct DividendEvent {
    double time = 0.0;    // t_k in years from valuation
    double amount = 0.0;  // D_k >= 0 (cash per share, or yield fraction for Proportional)
};

struct ExcludedEvent {
    double time = 0.0;
    double amount = 0.0;
    std::string reason;   // "dividend_before_valuation" | "dividend_at_or_after_expiry" | "zero_amount"
};

struct NormalizedSchedule {
    std::vector<DividendEvent> active;      // sorted strictly increasing 0 < t_k < T, merged same-t_k, D_k > 0
    std::vector<ExcludedEvent> excluded;    // every dropped/excluded input event
};

// Validate and normalize a dividend schedule per docs/oe50_spec.md section 2.
// Throws std::invalid_argument("INVALID_SCHEDULE: ...") on non-finite time/amount or negative amount
// (or amount >= 1 for Proportional).
NormalizedSchedule normalize_schedule(const std::vector<DividendEvent>& raw, double expiry,
                                      Dynamics dyn = Dynamics::CashJump);

// Independent Haug-Haug-Lewis (2003) quadrature references for European spot-jump options (R5, R6).
// Uses orthonormal Gauss-Hermite quadrature in ln(S_t).
double hhl_european_1div(qtlab::fdref::Type type, double spot, double strike, double expiry, double rate,
                         double sigma, double t1, double d1, int n_nodes = 256);
double hhl_european_2div(qtlab::fdref::Type type, double spot, double strike, double expiry, double rate,
                         double sigma, double t1, double d1, double t2, double d2, int n_nodes = 128);

// Exact continuous equivalent yield q_eq satisfying S*(1 - exp(-q_eq * T)) = sum D_k exp(-r t_k).
double continuous_equivalent_yield(double spot, double expiry, double rate,
                                   const std::vector<DividendEvent>& active);

struct DiscreteDivResult {
    qtlab::fdref::Params params;
    Dynamics dynamics = Dynamics::CashJump;
    NormalizedSchedule schedule;
    bool delegated_to_oe20 = false;          // true for empty / all-dropped schedules (R1, R2)

    qtlab::fdref::Quantity price, delta, gamma, vega;
    qtlab::fdref::Quantity euro;
    double intrinsic = 0.0;

    // Stability & structural diagnostics (OE-20 3.7 + OE-50 R7/R8)
    bool psor_converged = true;
    bool lcp_ok = true;
    bool m_matrix_ok = true;
    double lcp_max_diff = 0.0;
    int max_sweeps = 0;
    double lb_min_vs_intrinsic = 0.0;
    double lb_min_vs_european = 0.0;
    int non_jump_interior_binding_nodes = 0;  // R8 Merton check (away from S_max on non-jump PDE steps)
    int jump_binding_nodes = 0;               // nodes where pre-jump early exercise bound at t_k^-
    std::string status;                       // "stable" | "reference_unstable:<reasons>" | "exact_boundary"
};

// Price an American + European option under discrete dividends across the 3 refinement levels.
// No-double-counting: throws std::invalid_argument("INVALID_ARGUMENT: ...") if p.dividend != 0
// when any discrete dividend is active (unless dyn == Escrowed where q must also be 0).
// `force_zero_jump_times`: test-only hook for R3 (forces event-aligned uniform-S grid with D=0 jumps).
DiscreteDivResult price_discrete_div(const qtlab::fdref::Params& p, const std::vector<DividendEvent>& raw_schedule,
                                     bool with_vega = true, Dynamics dyn = Dynamics::CashJump,
                                     const std::vector<double>& force_zero_jump_times = {});

// Single-level solve exposed for monotonicity / diagnostic tests (returns American or European V at node j0).
double solve_level_price(const qtlab::fdref::Params& p, const std::vector<DividendEvent>& active,
                         bool american, int J, int M, Dynamics dyn = Dynamics::CashJump);

}  // namespace discdiv
}  // namespace qtlab
