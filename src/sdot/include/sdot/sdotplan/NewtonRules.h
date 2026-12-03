#pragma once

// THE RULES OF A NEWTON LOOP that every solver shares ( `Newton.h` on the CPU, `gpu/Newton2D.cuh` on the card, the grid solvers
// later ): which residual an iteration speaks, and when a stagnation is a failure. Decisions only, on numbers the solver has
// already reduced ( `max |a - nu| / nu`, `min a / nu` ): no loop, no measure, nothing that costs a pass over the cells.

#include <algorithm>
#include <cmath>

#if defined( __CUDACC__ )
#define SDOT_NR_HD __host__ __device__ inline
#else
#define SDOT_NR_HD inline
#endif

namespace sdot {
namespace sdotplan {

/// the crushed cells: the log residual is used in any iteration where a cell holds less than this fraction of its target
constexpr double CRUSH_RESIDUAL = 1e-2;

/// THE RESIDUAL OF EACH ITERATION ( see the head of `Newton.h` ). The residual kinds are the solvers' ( `0` is LIN everywhere ):
///   - WIDE: `residual` until `max |a - nu| / nu <= switch_residual` is seen once ( latched: `worst_rel` is not monotone );
///   - CRUSHED: `residual` again in any iteration where `min a / nu < crush` ( re-entrant );
///   - LIN otherwise.
/// A log step refused by the damping ( `refused` ) is done again in LIN in the same iteration; the start phase ends there, and the
/// crushed trigger waits until a cell sinks ten times deeper than at that refusal, or until the cells all recover above `crush`.
/// `crush = 0` is the former rule ( log, then lin for good ).
struct ResidualRule {
    static constexpr int LIN = 0;
    int    residual        = LIN;      ///< the residual asked for ( LIN: LIN throughout )
    double switch_residual = 2;        ///< ( 0: the start phase never ends )
    double crush           = CRUSH_RESIDUAL;
    bool   wide_done       = false;
    bool   redo_lin        = false;    ///< the iteration is done again in LIN ( its log step was refused )
    double x_refused       = 1e300;    ///< `min a / nu` at the last refused log step

    ResidualRule( int residual, double switch_residual, double crush ) :
        residual( residual ), switch_residual( switch_residual ), crush( crush ), wide_done( residual == LIN ) {}

    /// the residual of the iteration that starts, from its `max |a - nu| / nu` and its `min a / nu`
    int choose( double worst_rel, double x_min ) {
        if ( residual == LIN )
            return LIN;
        if ( ! wide_done && switch_residual > 0 && worst_rel <= switch_residual )
            wide_done = true;
        if ( x_min >= crush )
            x_refused = 1e300;                           // ( the crushed cells recovered: a later crush starts afresh )
        const bool crushed = crush > 0 && x_min < std::min( crush, 0.1 * x_refused );
        const int r = ! redo_lin && ( ! wide_done || crushed ) ? residual : LIN;
        redo_lin = false;
        return r;
    }

    /// a step of the log residual refused by the damping at `min a / nu = x_min`: the iteration again in LIN
    void refused( double x_min ) {
        wide_done = true;
        x_refused = x_min;
        redo_lin = true;
    }
};

/// THE CRUSHED TRIGGER OF A STAGE: `crush` for the plain Newton alone, 0 ( off ) in the stages of a width continuation. There, each
/// narrower width crushes the cells at the foot of the density BY CONSTRUCTION ( `min a / nu` ~1e-3 at the start of a stage,
/// transiently ), and the log residual then holds the steps at 1e-4 .. 1e-3 for hundreds of iterations, where the lin one goes on
/// ( gauss4 sigma 0.02, 1e5 seeds: 807 iterations and a linear failure on the CPU, 2610 on the card, against 133 / 144 with the
/// trigger off ); the continuation is already the remedy for the crushed cells. `nb_planned`: the argument of the solvers'
/// `run_stage` ( `Solve.h`, `gpu/Newton2D.cuh` ): 1 for the plain Newton, the number of stages of a fixed ladder, 0 for the
/// adaptive descent and the smoothed stages of a surprise
SDOT_NR_HD double crush_of_stage( double crush, int nb_planned ) {
    return nb_planned == 1 ? crush : 0.0;
}

/// A STAGNATION FAR FROM THE TOLERANCE: the plain Newton got stuck early ( a step the damping refuses while the masses are still
/// off by more than 1e-3 of their targets, and the tolerance not nearly met ), not at the numerical floor. The stage logic then
/// treats it as a failure of the plain Newton ( the width continuation from the start, when it can run ); a stagnation near the
/// tolerance stays what it was: the floor of the doubles, kept as is
inline bool far_stagnation( double worst, double worst_rel, double tol_abs, double tol_rel ) {
    if ( worst <= 10 * tol_abs || worst_rel <= 1e-3 )
        return false;
    return ! ( tol_rel > 0 && worst_rel <= 1e3 * tol_rel );
}

/// THE STEP OF A NEWTON ITERATION ( `NewtonOptions::step`, the card's `StepKind` keeps the first two ):
///   - TRIALS: the KMT damping, `t` from `mult_ok` times the last accepted step, HALVED while refused;
///   - LIMITS: the trial at `beta`, the exact limits of the cells it found under the floor ( `Bounds.h`, 2D ), then the halving;
///   - SEARCH: the trials' first step, then each refused trial says where the next one goes ( `StepSearch` ): the cells it found
///     under the floor give where they cross it ( their cells rebuilt along the direction, `Bounds.h::BoundsForward`, or
///     `floor_crossing` from their masses alone ), and the dual's secant where the trial overshot -- no blind halving;
///   - OPTIMAL: SEARCH, its first trial the largest step that keeps every cell above the floor ( `alpha*`, computed up front for
///     every cell along the direction: `Bounds.h::BoundsForward` ), capped at 1 -- when the solve is stuck ( the first iteration, a
///     last step under 1, or a last iteration that met the floor; at every iteration: the same diagrams, no faster, measured).
enum StepKind : int { STEP_TRIALS = 0, STEP_LIMITS = 1, STEP_SEARCH = 2, STEP_OPTIMAL = 3 };

/// where a cell crosses the floor `eps` between `0` and a refused trial `t`: its mass `a0 > eps` at 0, `slope` at 0 ( the linear
/// model's: `( L d )_i = b_i` ), `at < eps` at `t`. The parabola through the three ( EXACT for an area in 2D as long as the cell keeps
/// its edges, `Bounds.h::CellPolynomial` ), its first root in `( 0, t )`; the chord when it has none there
/// ( host and device: the card's step reduces it over the cells, `gpu/Newton2D.cuh::FloorCrossing` )
SDOT_NR_HD double floor_crossing( double a0, double slope, double at, double t, double eps ) {
    const double k = a0 - eps;
    if ( ! ( k > 0 ) || ! ( t > 0 ) )
        return 0;
    const double c = ( at - a0 - slope * t ) / ( t * t );
    double s = -1;
    if ( ( c < 0 ? -c : c ) * t * t <= 1e-12 * ( ( slope < 0 ? -slope : slope ) * t + k ) ) {
        if ( slope < 0 ) s = -k / slope;
    } else {                                             // `c s^2 + slope s + k = 0`
        const double disc = slope * slope - 4 * c * k;
        if ( disc >= 0 ) {
            const double sq = sqrt( disc ), q = -0.5 * ( slope + ( slope >= 0 ? sq : -sq ) );
            double r1 = q / c, r2 = q != 0 ? k / q : r1;
            if ( r1 > r2 ) { const double u = r1; r1 = r2; r2 = u; }
            s = r1 > 0 ? r1 : r2;
        }
    }
    if ( ! ( s > 0 && s < t ) )
        s = at < a0 ? t * k / ( a0 - at ) : 0.5 * t;      // ( the chord )
    return s;
}

/// `floor_crossing` where the cells cannot be rebuilt along the direction ( the card's 3D, a sink, a periodicity; the 3D grid ): an
/// EMPTY cell at `t` says only that it crossed before ( the parabola through 0 sits just under `t`: measured on the card's sink, the
/// proposals 0.92 t, 0.95 t .. clamped to 0.75 t each, 62 diagrams against 44 for the halving ), so it proposes half the trial
SDOT_NR_HD double floor_crossing_or_half( double a0, double slope, double at, double t, double eps ) {
    return at > 0 ? floor_crossing( a0, slope, at, t, eps ) : 0.5 * t;
}

/// THE NEXT TRIAL after a refused one ( SEARCH, OPTIMAL ): what the refused trial at `t` says, instead of `t / 2`.
///   - under the floor: `factor` times the smallest crossing of the cells it found there ( `t_floor`: `floor_crossing`, or their cells
///     rebuilt along `d`, `Bounds.h::BoundsForward` );
///   - THE DUAL ( `dual` ): `Phi` is concave along `d`; when the trial overshot its maximum ( its slope `Phi'( s ) = < nu - a( s ), d >`
///     went from `g0 > 0` to `g1 < 0` ), the zero of the secant of that slope.
/// The smallest of what applies ( `t / 2` when nothing does ), kept in `[ lo t, hi t ]`. Measured against the minimum of the merit's
/// parabola instead of the dual's secant ( `| r |^2` from `nr^2`, its slope `-2 nr^2` and `n2r^2` ): shorter steps, 1.2 to 2x the
/// iterations ( `exp_bilan_step_cases.py`, `fix-step.md` ). The refusals are for the floor in nearly every case.
/// `floor_hard`: `t_floor` is EXACT ( the cells' crossing with their edges frozen, bisected or a root: the grid solvers, the card's
/// `AlphaBackward` ), a bound the clamp does not lift -- on the grids' contrasted images ( star 64 ) the crossings sit at 1e-2 of a
/// refused full step, and the clamp's `t / 32` was refused again ( `grid/GridSteps.h`, 2026-12-01 ).
struct StepSearch {
    double factor = 0.9;
    double lo     = 1.0 / 32;
    double hi     = 0.75;
    bool   dual   = true;
    bool   floor_hard = false;

    double next( double t, double t_floor, double g0, double g1 ) const {
        double s = 1e300;
        if ( t_floor < 1e300 )
            s = factor * t_floor;
        if ( dual && g0 > 0 && g1 < 0 )
            s = std::min( s, t * g0 / ( g0 - g1 ) );
        if ( ! ( s < 1e300 ) )
            s = 0.5 * t;
        s = std::clamp( s, lo * t, hi * t );
        return floor_hard && t_floor < 1e300 ? std::min( s, factor * t_floor ) : s;
    }
};

/// INEXACT NEWTON: the accuracy of each linear solve ( the card's Newton, `gpu/Newton2D.cuh`; measured on lmo 2026-12-02,
/// `carte-lineaire-2d.md` ). Two phases:
///   - FAR ( the log residual, a damped last step, the first iteration of a stage ): a relative tolerance `far`. Looser fails:
///     at 1e-3 the lines Voronoi stagnates ( the step limits read the worst cell along `d`, and a recycled start that already
///     meets the tolerance gives back the previous direction );
///   - LOCAL ( the linear residual after a full step ): Eisenstat-Walker's choice 2, `eta = gamma ( |F_k| / |F_k-1| )^2`, safeguarded
///     by `gamma eta_k-1^2` when that is above 0.1, at most `eta_max`, and an absolute residual `theta` times the masses' tolerance
///     is enough whatever `eta` says ( in 2-norm, which bounds the max: the step needs no more to reach the tolerance ).
/// `next` is called once per direction, `reset` at the start of a stage.
struct ForcingRule {
    double eta_max = 0.1, far = 1e-4, gamma = 0.9, theta = 0.5;
    double nr_prev = -1, eta_prev = 0;
    int    res_prev = -1;

    void reset() { nr_prev = -1; eta_prev = 0; res_prev = -1; }

    /// the direction of an iterate of merit `nr` in the residual `res` ( `ResidualRule::LIN` = 0 ), after a step `t_last`; `thr`
    /// the masses' tolerance ( absolute ). Out: `rel` the relative tolerance, `enough` an absolute residual that suffices ( 0: none )
    void next( double nr, int res, double t_last, double thr, double &rel, double &enough ) {
        const bool local = res == ResidualRule::LIN && nr_prev > 0 && res_prev == res && t_last >= 1;
        if ( local ) {
            const double q = nr / nr_prev, s = gamma * eta_prev * eta_prev;
            rel = std::min( eta_max, s > 0.1 ? std::max( gamma * q * q, s ) : gamma * q * q );
            enough = theta * thr;
        } else {
            rel = far;
            enough = 0;
        }
        eta_prev = local ? rel : eta_max;
        nr_prev = nr;
        res_prev = res;
    }
};

} // namespace sdotplan
} // namespace sdot
