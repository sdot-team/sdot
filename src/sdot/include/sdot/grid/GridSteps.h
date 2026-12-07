#pragma once

// THE STEPS OF THE GRID SOLVERS' NEWTON, the same for the CPU ( `GridNewton2D.h::newton`, `solve` ) and the card
// ( `gpu/GridNewton2D.cuh` ): what an iteration reduces from the masses ( `StepErr` ), its right-hand side for the residual in use,
// the first `tau` it tries, and the drivers of the width continuation and of the fallback of a level. The rules are those of every
// Newton of the library ( `sdotplan/NewtonRules.h` ): the crush-driven log residual, the far stagnation.
//
// = The residual ( `sdotplan/Newton.h` ): LIN `t - m`, or LOG `m ( c - log( m / t ) )` with `c = sum m log( m / t ) / sum m` ( the
//   rhs sums to zero ); the merit of the damping `| m - t |_2` ( LIN ) or `| log( m / t ) - mean |_2` ( LOG ). Chosen at the start of
//   each iteration by `ResidualRule`, WITHOUT ITS START PHASE ( `NO_START_PHASE` ): only the iterations where a cell holds under 1e-2
//   of its target. The start phase ( log until `max |m - t| / t <= 2` ) is worse on the grids: measured 2026-11-04 ( cold starts 20
//   -> 35 steps ) and 2026-11-30 ( the sharp rings of `tests/test_SumOfDiracsOnAGrid.py`: 18 steps -> 139 without converging ); the
//   coarse levels give the fine ones a start whose cells are all within a few times their targets. The logs are only taken in the
//   iterations that speak LOG ( `StepErr::add< true >` ): a pass of logs on 1e6 cells is ~20 ms on one thread.
// = The first trial: `min( 1, 4 tau_last )`, as `sdotplan/Newton.h` ( `mult_ok` ): a sharp target keeps `tau` small for several
//   iterations, and each of them paid one or two refused trials at `tau = 1` before.
// = A level that FAILED ( `level_failed` ): stuck far from the tolerance ( `far_stagnation` ), out of iterations, or out of rings.
//   The solve then runs the width continuation from the level's start, and keeps the better of the two ( `GridNewton2D.h::solve` );
//   what still fails goes to the generic solver ( `SdotPlanNd._build_grid` ).

#include "../sdotplan/NewtonRules.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#if defined( __CUDACC__ )
#define SDOT_GS_HD __host__ __device__ __forceinline__
#else
#define SDOT_GS_HD inline
#endif

namespace sdot {
namespace grid {

/// `SDOT_SOLVE_TRACE`: the traces of the grid solvers on the host ( set: the levels; 2: the Newton steps too ), read once ( getenv takes a lock )
inline int grid_trace() {
    static const int t = [] { const char *e = std::getenv( "SDOT_SOLVE_TRACE" ); return e ? std::max( 1, std::atoi( e ) ) : 0; }();
    return t;
}

constexpr int RES_LIN = 0, RES_LOG = 1;                  ///< the residual kinds ( those of `sdotplan::NewtonOptions` )
constexpr double NO_START_PHASE = 1e300;                 ///< `ResidualRule::switch_residual`: the start phase ends at once
constexpr int ST_CONVERGED = 1, ST_MAX_ITER = 2, ST_STAGNATION = 3, ST_FAILURE = 6;

SDOT_GS_HD double log_of( double x ) {
#if defined( __CUDA_ARCH__ )
    return ::log( x > 1e-300 ? x : 1e-300 );
#else
    return std::log( x > 1e-300 ? x : 1e-300 );
#endif
}

/// WHAT AN ITERATION READS FROM THE MASSES `m` AND THE TARGETS `t`: the largest absolute and relative errors, the squared L2 norm, the
/// smallest mass and the smallest ratio `m / t`; with `LOG`, the sums of the log residual ( its `c` and its merit )
struct StepErr {
    double rel, abs, l2, mmin, xmin, sm, smg, sg, sg2, n;
    bool log;                                            ///< the log sums are there

    SDOT_GS_HD static StepErr identity( bool log = false ) { return { 0.0, 0.0, 0.0, 1e300, 1e300, 0.0, 0.0, 0.0, 0.0, 0.0, log }; }

    template<bool LOG>
    SDOT_GS_HD void add( double m, double t ) {
        const double d = m > t ? m - t : t - m;
        abs = d > abs ? d : abs;
        const double r = t > 0 ? d / t : d > 0 ? 1e300 : 0.0;
        rel = r > rel ? r : rel;
        l2 += d * d;
        mmin = m < mmin ? m : mmin;
        if ( t > 0 ) {
            const double x = m / t;
            xmin = x < xmin ? x : xmin;
            if constexpr ( LOG ) {
                const double g = log_of( x );
                sm += m; smg += m * g; sg += g; sg2 += g * g; n += 1;
            }
        }
    }
    SDOT_GS_HD void combine( const StepErr &o ) {
        rel = o.rel > rel ? o.rel : rel;
        abs = o.abs > abs ? o.abs : abs;
        l2 += o.l2;
        mmin = o.mmin < mmin ? o.mmin : mmin;
        xmin = o.xmin < xmin ? o.xmin : xmin;
        sm += o.sm; smg += o.smg; sg += o.sg; sg2 += o.sg2; n += o.n;
    }

    /// the constant of the log rhs ( it sums to zero )
    SDOT_GS_HD double c() const { return sm > 0 ? smg / sm : 0.0; }
    /// the merit of the damping for the residual `res`
    double merit( int res ) const {
        if ( res == RES_LOG && n > 0 ) return std::sqrt( std::max( 0.0, sg2 - sg * sg / n ) );
        return std::sqrt( l2 );
    }
};

/// the right-hand side of a cell for the residual `res` ( `c`: `StepErr::c` of the masses )
SDOT_GS_HD double rhs_of( int res, double m, double t, double c ) { return res == RES_LOG && t > 0 ? m * ( c - log_of( m / t ) ) : t - m; }

/// THE FIRST `tau` OF AN ITERATION: `min( 1, 4 tau_last )` ( 1 at each level's start )
struct FirstStep {
    bool on = true;
    double next = 1;
    double first() const { return on ? next : 1.0; }
    void accepted( double tau ) { next = std::min( 1.0, 4 * tau ); }
};

/// THE STEP OF AN ITERATION ( `sdotplan/NewtonRules.h::StepKind`, the rule of `sdotplan/Newton.h` on the grids' cells ):
///   - TRIALS: `FirstStep`, halved while refused ( KMT );
///   - LIMITS: a trial that leaves cells under the floor brings `tau` under their exact crossing ( their edges frozen as in the
///     accepted diagram, bisected: `tau_limit` of the solvers ), `0.9` of it; halved otherwise ( the grids' step until 2026-12-01 );
///   - SEARCH: the same crossing, then `StepSearch::next`: the dual's secant where the trial overshot the dual's maximum along `dx`,
///     clamped to `[ tau / 32, 0.75 tau ]` but never above the exact crossing ( `floor_hard` ) -- no blind halving;
///   - OPTIMAL: SEARCH, its first trial `min( 1, 0.9 alpha* )` when the level is STUCK ( its first iteration if a cell holds under
///     `start_xmin` of its target, a last step under 1, or a last iteration that met the floor ): `alpha*` the first crossing of the
///     floor along `dx` of EVERY cell, its edges frozen as in the accepted diagram ( bisected to 5 % ). Measured ( `fix-grid-steps.md`,
///     `experiments/grid_robust` ): on the contrasted images 10-45 % less time than LIMITS / SEARCH, the backtracks nearly gone; the cells
///     a full step crushes are squeezed by their neighbours ( second order: a linear model `m + tau ( H dx )` never picked them ); the
///     gate at a level's start keeps the smooth images at their former time ( the pass is ~0.3 diagram ).
/// The caller owns the passes over the cells ( `tau_limit`, `alpha*`, the dual's slopes `< t - m, dx >` ); this says what they mean.
struct GridStep {
    int kind = sdotplan::STEP_OPTIMAL;
    sdotplan::StepSearch search;
    FirstStep first;
    bool met_floor = false;                              ///< the last iteration had a trial under the floor
    bool level_start = true;

    GridStep() { search.floor_hard = true; }             ///< ( the frozen cells' crossing is exact: `StepSearch::floor_hard` )

    bool exact_floor() const { return kind != sdotplan::STEP_TRIALS; }
    bool dual() const { return kind == sdotplan::STEP_SEARCH || kind == sdotplan::STEP_OPTIMAL; }
    double start_xmin = 0.5;                             ///< a level's first iteration: `alpha*` when a cell holds under this of its target
    /// `alpha*` before the first trial of this iteration ( `xmin`: the smallest mass / target of its start )
    bool wants_alpha( double xmin ) const {
        return kind == sdotplan::STEP_OPTIMAL && ( ( level_start && xmin < start_xmin ) || first.next < 1 || met_floor );
    }
    /// the first trial: `FirstStep`, or `min( 1, 0.9 alpha* )` when `alpha*` was computed ( `alpha < 0`: not computed, or not usable )
    double first_trial( double alpha, double tau_min ) const {
        const double t = first.first();
        if ( alpha < 0 ) return t;
        const double ta = alpha >= 1 ? 1.0 : search.factor * alpha;
        return ta >= tau_min ? ta : t;
    }
    /// the next trial after a refused one at `tau`: `t_floor` the crossing of the cells it left under the floor ( 1e300: none known ),
    /// `g0`, `g1` the dual's slopes `< t - m, dx >` at 0 and at `tau`
    double next( double tau, double t_floor, double g0, double g1 ) const {
        if ( kind == sdotplan::STEP_TRIALS ) return tau / 2;
        if ( kind == sdotplan::STEP_LIMITS ) return t_floor < 1e300 ? search.factor * t_floor : tau / 2;
        return search.next( tau, t_floor, dual() ? g0 : 0.0, dual() ? g1 : 0.0 );
    }
    void accepted( double tau, bool floor_met ) { first.accepted( tau ); met_floor = floor_met; level_start = false; }
};

/// the status of a level stuck with no step ( `stuck` ) or out of rings ( `exhausted` ): a FAILURE when far from the tolerance or out
/// of rings, a STAGNATION at the floor of the doubles otherwise; CONVERGED / MAX_ITER else
inline int level_status( bool done, bool stuck, bool exhausted, double residual, double residual_rel, double tol_abs, double tol_rel ) {
    if ( exhausted ) return ST_FAILURE;
    if ( stuck ) return sdotplan::far_stagnation( residual, residual_rel, tol_abs, tol_rel ) ? ST_FAILURE : ST_STAGNATION;
    return done ? ST_CONVERGED : ST_MAX_ITER;
}

/// a level whose result calls for the fallback: a failure, or out of iterations far from the tolerance
inline bool level_failed( int status, double residual, double residual_rel, double tol_abs, double tol_rel ) {
    if ( status == ST_CONVERGED || status == ST_STAGNATION ) return false;
    return status == ST_FAILURE || sdotplan::far_stagnation( residual, residual_rel, tol_abs, tol_rel );
}

/// THE WIDTH CONTINUATION ON ONE LEVEL ( `sdotplan/Solve.h`'s adaptive descent ): the density blurred by a gaussian of `b`, from the
/// narrowest width of the ladder `side / sqrt 2 / 4^k` where the weights are admissible ( `threshold` ); after each solved width, the
/// density itself as soon as the weights are admissible for it ( the caller's level then ), `b / 4`, `b / 2`, `b / sqrt 2` otherwise ( the
/// first that is admissible -- for `sqrt 2`, that leaves no cell empty -- and solved ), down to `s_min`. `ratio( b )`: the smallest
/// mass / target of the weights at the width `b` ( 0: the density ); `stage( b )`: Newton at `b` from the weights, true when it
/// converged; `save()` / `restore()` the weights ( a width abandoned ). Returns the number of stages.
template<class Ratio,class Stage,class Save,class Restore>
int width_continuation( double side, double s_min, double threshold, Ratio &&ratio, Stage &&stage, Save &&save, Restore &&restore ) {
    std::vector<double> ladder;                          // ( decreasing )
    for ( double b = side / std::sqrt( 2.0 ); b >= s_min; b /= 4 ) ladder.push_back( b );
    if ( ladder.empty() ) ladder.push_back( s_min );
    size_t k = ladder.size() - 1;
    while ( k > 0 && ratio( ladder[ k ] ) < threshold ) --k;
    double b = ladder[ k ];
    stage( b );
    int nb_stages = 1;
    while ( b > s_min && ratio( 0.0 ) < threshold ) {
        bool moved = false;
        for ( double r : { 4.0, 2.0, std::sqrt( 2.0 ) } ) {
            const double nb = std::max( b / r, s_min );
            if ( ! ( nb < b ) || ! ( ratio( nb ) >= ( r > 1.5 ? threshold : 1e-300 ) ) ) continue;
            save();
            ++nb_stages;
            if ( stage( nb ) ) { b = nb; moved = true; break; }
            restore();                                   // ( abandoned: the solved weights again )
        }
        if ( ! moved ) break;
    }
    return nb_stages;
}

/// THE ROBUSTNESS OF THE GRID SOLVERS, bit by bit ( `Options::robust`; all on by default, off: the solvers as of 2026-11-29, for the
/// measures of `experiments/grid_robust` )
enum Robust : int {
    R_LOG      = 1,                                      ///< the log residual ( `ResidualRule` ), when the tuning asks for it
    R_STEP     = 2,                                      ///< the first `tau` from the last one ( `FirstStep` )
    R_FALLBACK = 4,                                      ///< a failed fine level: the width continuation from its start
    R_WARM     = 8,                                      ///< a warm start under the threshold that the repair cannot take: the continuation
    R_CELLS    = 16,                                     ///< the sdot cells blurred through `sdotplan::Convolved` ( P1 images, gaussians > 8 ): OFF
                                                         ///< by default -- the P1 star 128 ( `experiments/grid_robust` ): its widest stage leaves
                                                         ///< the CG at 20000 iterations, where the generic solver converges in 53 steps
    R_GENERIC  = 32,                                     ///< ( Python ) what still fails: the generic solver
    R_CARD_IMAGE = 64,                                   ///< the card's images ( degree 0 and 1 ): the Voronoi test and the continuation of the CPU
    R_ALL      = 1 | 2 | 4 | 8 | 32 | 64                 ///< ( the default )
};

} // namespace grid
} // namespace sdot
