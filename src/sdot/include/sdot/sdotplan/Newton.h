#pragma once

// =====================================================================================
// THE SEMI-DISCRETE TRANSPORT, SOLVED: find `w` such that `mass( Lag_i( w ) ) = nu_i` for every `i`.
// The damped Newton of `solvers_des_familles` ( `src/solver/Newton.h`, README § 3, § 7, § 10 ), which
// won against everything that was tried -- L-BFGS and conjugate gradient on the dual ( 2 to 4x more
// diagrams ), series continuation, multiscale, the barrier -- taken up here on the
// diagrams of `Sweep.h`.
//
// = The dual, and why Newton
//
//     Phi( w ) = integral min_i ( |x - p_i|^2 - w_i ) rho( x ) dx + sum_i w_i nu_i
//
// is CONCAVE, with gradient `nu_i - mass( Lag_i( w ) )`, and its hessian is, up to sign, the
// laplacian of the Laguerre graph ( `Laplacian.h` ). Its kernel is the constants: we fix `w_0 = 0`.
//
// = The damping ( Kitagawa-Merigot-Thibert ), and what it protects
//
// The hessian is only defined as long as no cell is empty. The trial step must therefore
// keep every mass above a floor `eps` fixed at the start ( half the smallest
// mass, initial or target ), and decrease the residual by at least `1 - t / 2`. The start must
// be admissible ( no empty cell ): that is the caller's business ( `Solve.h` ).
//
// The decrease is required STRICT ( `n2 < nr` ): without that, a step that tends to zero passes
// the test by equality as soon as `t` is negligible, and Newton spins in place forever
// ( measured: 54 diagrams per iteration at constant residual ). We then exit in STAGNATION -- the
// numerical floor, not a failure, and the difference is read on `residual`.
//
// = The trial step
//
// TRIALS: `t` restarts from `mult_ok` times the last accepted step ( capped at 1 ), and is halved
// as long as the step is refused. Restarting from 1 at each iteration cost ten diagrams per
// step in the linear phase ( `t ~ 1e-3`, nearly empty cells ) only to fall back to the same `t`.
//
// LIMITS ( 2D ): the trial `t = beta` first; if some cells fall below `eps` there, their
// LIMITS along `d` ( `Bounds.h`: one exact cell per round, warm, the polynomial or the
// mass bisection ), the step brought back under the smallest, and we start again. The best step
// measured ( -37 % of diagrams on the lines, the backtracks disappear on the densities ); it
// requires a limits pass that only 2D knows how to do today.
//
// SEARCH, OPTIMAL ( any dimension, a sink too; `NewtonRules.h::StepSearch`, `Bounds.h::BoundsForward` ): what the refusals are
// made of, measured ( `exp_bilan_step_cases.py` ): THE FLOOR, nearly always -- a cell that the step would take under `eps`, not a
// merit that does not decrease. So:
//   - a refused trial says where the next one goes instead of `t / 2`: the cells it found under the floor, rebuilt from their
//     neighbours along `d`, give where they cross it ( regula falsi on their masses; from the masses alone,
//     `floor_crossing`, when the cells cannot be rebuilt ), and when the trial overshot the maximum of the dual along `d`
//     ( `< nu - a( t ), d > < 0 < < nu - a, d >` ), the zero of the secant of that slope;
//   - OPTIMAL: when the solve is stuck ( first iteration, a last step under 1, or a last iteration that met the floor ), the
//     first trial is `0.9 alpha*`, `alpha*` the first step where ANY cell crosses the floor ( every cell, up front: the card's
//     `AlphaForward` on the CPU's cells, any dimension ), capped at 1.
// The judge stays the KMT test ( floor + merit ): the dual only proposes. With the groups, the cells out of the aggregates are
// rebuilt from their neighbours' outer weights ( linear in the unknowns ), the members cross from their masses, and the dual's slope
// reads the outer weights' moves ( `seed_move` ). No `alpha*` with a periodicity ( the laplacian forgets the images: SEARCH from the
// masses alone ).
//
// = The residual ( `solvers_des_familles` § 24.5, `NewtonOptions::residual` )
//
// The Newton system and the merit of the damping can be written on `g( a_i / nu_i )` instead of
// `a_i - nu_i`: the same solution, another Newton and another judge. With the power family
//
//     g_p( x ) = ( x^p - 1 ) / p,   g_p'( x ) = x^( p - 1 ),   g_0 = log,   x = a_i / nu_i ( floored at 1e-300 )
//
// `p = 1` is LIN ( up to the sign ), `p = 0` is LOG. The direction solves `L d = b` with
// `b_i = ( nu_i / g'( x_i ) ) ( c - g( x_i ) )`, `c` the weighted mean that makes `b` sum to zero ( the
// gauge deletes a row: without it that row would carry the whole inconsistency ), and the merit is the
// dimensionless norm `| g( a / nu ) - mean |_2` ( LIN: `| a - nu |_2`, the reference numbers ).
// A starving cell ( `x << 1` ) then asks for a fraction of its logarithmic gap only, which is what the
// wide dynamic of `a / nu` ( 1 to 2000 ) of the first iterations needs: -50 % of the diagrams on the
// hard 2D cases, -37 % in 3D ( README § 24 ). LIN is the true Newton and the one that converges
// quadratically at the end. The residual of an iteration is chosen at its start, before `b` and the merit
// ( so that `b`, `nr` and the trials' `n2r` all speak the same residual ):
//   - WIDE: `residual` until `max |a - nu| / nu <= switch_residual` ( 2 ) is seen once ( latched: `worst_rel` is not
//     monotone ), the start phase where some cells hold far more than their target;
//   - CRUSHED: `residual` again in any iteration where a cell holds less than `crush_residual` ( 1e-2 ) of its target
//     ( `min a / nu`, re-entrant: a cell crushed late in the solve -- sharp densities, near-duplicates, a sink -- is asked
//     for a fraction of its logarithmic gap, not for its whole gap that the damping then refuses ) -- for the plain Newton only:
//     OFF in the stages of a width continuation, which crush the cells at the foot by construction ( `NewtonRules.h::crush_of_stage` );
//   - LIN otherwise: near the solution every residual gives the same direction.
// A step of the log residual REFUSED by the damping ( a cell under 1e-8 of its target, whose request the linear solver
// loses ) is done again in LIN in the same iteration; the start phase ends there, and the crushed trigger waits until a
// cell sinks ten times deeper than at that refusal ( or the cells all recover above `crush_residual` ): without that wait,
// each iteration would pay the refused log trials again. `crush_residual = 0` is the former rule ( log, then lin for good ),
// `residual = LIN` the previous behaviour. The rule itself is `NewtonRules.h::ResidualRule`, shared with the card.
//
// = The surprise ( `surprise`, read by `Solve.h` )
//
// The masses of the first accepted step against the linear model: `| a( w + t d ) - a - t b |_2 / | t b |_2` ( `L d = b` ). On a
// smooth density it is of order `t` -- the curvature of the masses -- and the step that the damping keeps is that of the
// curvature. On a density with KINKS ( a piecewise constant image, many cells per pixel ) it stays near 1 at any `t`: a cell
// that straddles a pixel edge gains mass at the rate of the jump as it slides, the linear model takes that rate for a
// sensitivity and asks for a squeeze to compensate, and once the cell has crossed, the squeeze crushes it. The step is then
// limited by those cells to about a spacing over the way of the cells -- measured: 0.05 at 512^2 diracs on a 24^2 image, and
// iterations growing as the side of the cloud. With `surprise > 0`, such a first step ( surprise above the threshold, step
// under `surprise_step` ) is not taken: Newton stops at the start ( SURPRISED ) and the caller smooths the density.
//
// = What an iteration costs
//
// ONE diagram per trial step, and nothing more: the accepted step delivers both the measures ( the
// residual ) and the facets ( the next hessian ). Time is counted per item -- majorants,
// diagrams, assembly, solve -- because it is the BREAKDOWN we want to read.
// =====================================================================================

#include "Sweep.h"
#include "Linear.h"
#include "Report.h"
#include "NewtonRules.h"
#include "Aggregation.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

namespace sdot {
namespace sdotplan {

struct NewtonOptions {
    double tol_abs    = 1e-8;    ///< stop: `max_i |a_i - nu_i| <= tol_abs` ...
    double tol_rel    = 0;       ///< ... or `max_i |a_i - nu_i| / nu_i <= tol_rel` ( 0: never )
    int    maxit      = 100;
    int    max_backtracks = 60; ///< halvings of the step, at most, per iteration
    double t_min      = 1e-10;   ///< below this, we declare STAGNATION
    double mult_ok    = 4;       ///< TRIALS: the next trial starts from `mult_ok * t` ( capped at 1 )
    bool   trace      = false;
    enum Step : int { TRIALS = 0, LIMITS = 1, SEARCH = 2, OPTIMAL = 3 };   ///< ( `NewtonRules.h::StepKind` )
    int    step       = TRIALS;
    double factor     = 0.9;     ///< LIMITS: `t = factor * alpha*`
    double beta0      = 0.25;    ///< LIMITS: the very first trial
    double mult_lim   = 2;       ///< LIMITS: after a trial that passed DIRECTLY, `beta *= mult_lim`
    double confidence = 0;       ///< LIMITS: after a CORRECTED step, the next trial is at least `confidence * t`
    enum Residual : int { LIN = 0, LOG = 1, POWER = 2 };
    int    residual   = LOG;     ///< the residual `g` of the direction and of the merit ( see the head of the file )
    double power      = 0.5;     ///< POWER: the exponent `p` of `g_p` ( LOG is `p = 0`, LIN `p = 1` )
    double switch_residual = 2;  ///< back to LIN once `max |a - nu| / nu <= switch_residual` ( 0: never )
    double crush_residual = CRUSH_RESIDUAL; ///< ... but `residual` again in any iteration where `min a / nu < crush_residual` ( 0: never )
    double surprise   = 0;       ///< > 0: the first iteration stops ( SURPRISED ) if the masses of its step miss the linear model
                                 ///< by more than this ( relative, `| a( w + t d ) - a - t b |_2 / | t b |_2` ) ...
    double surprise_step = SurpriseRule::STEP;  ///< ... and that step is under this ( see the head of the file )
    bool   mixed      = false;   ///< the FLOAT kernel of a mixed solve: the loop stops ( SWITCH ) when `NewtonRules.h::MixedRule` hands
                                 ///< over to the double kernel ( `Solve.h::solve_mixed` )
    /// called after each ACCEPTED step ( and at the start, `it = 0` ): `w` and `a` are those of the step
    std::function<void( int it, double t, int nb_evals )> after_step;
};

static_assert( NewtonOptions::LIN == ResidualRule::LIN, "the residual kinds of `NewtonRules.h`" );
static_assert( int( NewtonOptions::SEARCH ) == int( STEP_SEARCH ) && int( NewtonOptions::OPTIMAL ) == int( STEP_OPTIMAL ), "the step kinds of `NewtonRules.h`" );

struct NewtonStats {
    int    status = 0;              ///< why the loop stopped ( `Status` )
    enum Status : int { RUNNING = 0, CONVERGED = 1, MAX_ITERATIONS = 2, STAGNATION = 3, LINEAR_FAILURE = 4, SURPRISED = 8, SWITCH = 9 };   // ( 8, 9: never a `SolveStatus`, they do not leave `Solve.h` )
    double residual  = 0;           ///< the `max_i |a_i - nu_i|` reached
    double residual0 = 0;           ///< the same AT THE START
    double residual_rel = 0;        ///< the `max_i |a_i - nu_i| / nu_i` reached ( `NewtonRules.h::far_stagnation` )
    double eps    = 0;           ///< the mass floor of the damping
    int    nb_iter = 0, nb_backtracks = 0;
    int    it_switch = -1;       ///< the iteration where the residual FIRST switched to LIN ( -1: never, or LIN from the start )
    int    nb_log_iter = 0;      ///< iterations accepted with the log ( or power ) residual
    SI     nb_cell_lim = 0;      ///< cells computed by the limits passes, in all
    int    nb_limit_rounds = 0;   ///< LIMITS: trials corrected by local limits
    int    nb_refused_floor = 0, nb_refused_merit = 0;   ///< refused trials: a cell under the floor, or the merit ( and no cell )
    int    nb_forward = 0;       ///< OPTIMAL: the passes of `alpha*`
    double t_asm = 0, t_lin = 0, t_lim = 0;
    double surprise = -1;        ///< the surprise of the first accepted step ( -1: not measured ), and that step
    double t_surprise = 0;
    int    nb_polish = 0;        ///< diagrams of the re-splitting of the clusters ( `Aggregation.h` )
    const char *switch_why = nullptr;   ///< SWITCH: the rule of `MixedRule` that handed over to the double kernel
    static const char *text( int status ) {
        switch ( status ) {
            case CONVERGED:      return "CONVERGED";
            case MAX_ITERATIONS: return "MAX ITERATIONS";
            case STAGNATION:     return "STAGNATION";
            case LINEAR_FAILURE: return "LINEAR SOLVER FAILURE";
            case SURPRISED:      return "SURPRISED";
            case SWITCH:         return "SWITCH";
            default:             return "?";
        }
    }
};

/// WHAT A LIMITS PASS returns to Newton ( `Bounds.h`, 2D ): `alpha` per requested cell.
/// A `Sweep` that has none ( `bounds == nullptr` ) takes the step by TRIALS.
struct LocalBounds {
    /// the limits of the `bad_cells` ( bad ) cells ( identifiers ) along `d` from `w`, under
    /// `horizon`, at level `eps`; returns `min_i alpha_i` and the number of cells computed
    std::function<double( const std::vector<double> &w, const std::vector<double> &d, const std::vector<SI> &bad_cells,
                          double horizon, double eps, const Laplacian &L, SI &nb_cells )> alpha_min;
    /// SEARCH, OPTIMAL ( `Bounds.h::BoundsForward`, any dimension ): the first `s` in `( 0, horizon ]` where one of `cells` ( null: every
    /// cell, `alpha*` ) falls under `eps` along `d` from `w` ( masses `a`, slopes `b` ), each cell rebuilt from its neighbours in `L`
    /// ( `horizon` or more: none ). Empty: the crossings come from the masses alone ( `NewtonRules.h::floor_crossing` ), no `alpha*`
    std::function<double( const std::vector<double> &w, const std::vector<double> &d, const std::vector<double> &a, const std::vector<double> &b,
                          const std::vector<SI> *cells, double horizon, double eps, const Laplacian &L, SI &nb_cells )> crossing;
};

template<class Bal>
struct Newton {
    Bal                &bal;
    LinearSolver    &lin;
    NewtonOptions       o;
    const LocalBounds *bounds = nullptr;

    std::vector<double> nu;      ///< the target mass, per seed
    std::vector<double> w;       ///< the current weights, `w[ anchor ] == 0`
    std::vector<double> a;       ///< the current masses
    std::vector<double> d;       ///< the last Newton direction ( `d[ anchor ] == 0` )
    std::vector<Facet> fa;     ///< the facets of the current diagram ( that of `w` )
    NewtonStats         st;
    double              t_last = 1;   ///< the last accepted step
    int                 nb_evals_last = 0;
    int                 res_cur = NewtonOptions::LIN;   ///< the residual IN USE ( `switch_residual` changes it )
    double              beta;            ///< LIMITS: the next trial -- KEPT from one `solves` to the next ( the
                                         ///< steps of a continuation: a close start accepts `t = 1` right away )
    Aggregation         agg;             ///< the clusters of near-coincident seeds ( `Aggregation.h` ): the tests read their masses
    /// THE ANCHOR of the weights: the seed whose weight is kept at 0 during the loop ( `w[ anchor ] == 0`, `d[ anchor ] == 0` ), seed 0
    /// unless the cells span decades ( `NewtonRules.h::rows_scaled` ): then the SMALLEST cell. The weights are known up to a constant,
    /// and a double resolves them to `ulp( |w| )`: the plane between two seeds `delta` apart moves by `ulp( |w| ) / delta`, the width
    /// of a cell 1e-9 wide when `|w|` is 1e-2 -- the weights of the smallest cells, near 0 in their own gauge, keep their digits.
    /// Measured: a 2D cloud over 6 decades of radii, 3e5 seeds, stagnated at 1e-2 with seed 0 at the rim, converged with it at the
    /// centre. Not with groups nor a ground ( their gauge is seed 0's ). The weights `Solve.h` writes out are put back in seed 0's gauge
    SI                  anchor = 0;

    Newton( Bal &bal, LinearSolver &lin, NewtonOptions o = {} ) : bal( bal ), lin( lin ), o( o ), beta( o.beta0 ) {}

    /// an unknown the gauge moves: an outer weight ( a root's, not a virtual weight of a tree of aggregates )
    bool level0( SI i ) const {
        if constexpr ( requires { bal.grp; } ) return bal.grp.level0( i );
        else return true;
    }

    /// a member of an aggregate of the groups ( `Groups.h` ), not a cell of its own at the outer level
    bool in_aggregate( SI i ) const {
        if constexpr ( requires { bal.grp; } ) return bal.grp.active && bal.grp.parent[ i ] >= 0;
        else return false;
    }

    /// the move of seed `i`'s weight along the direction `d` ( Newton's unknowns ): with the groups, its OUTER weight, linear in
    /// the unknowns ( `Groups.h::outer` ) -- the dual is concave in them too, its slope along `d` is `< nu - a, outer( d ) >`
    double seed_move( const std::vector<double> &dd, SI i ) const {
        if constexpr ( requires { bal.grp; } ) if ( bal.grp.active ) return bal.grp.outer( dd, i );
        return dd[ i ];
    }

    static double norm2( const std::vector<double> &v ) {
        double s = 0;
        for ( double x : v ) s += x * x;
        return std::sqrt( s );
    }

    /// `g( x )` and `g'( x )` of the residual `r`, `x = a / nu` floored away from zero. The floor only keeps an EMPTY cell finite
    /// ( `log 1e-300 = -691` ): at 1e-8 the merit was flat for the cells under 1e-8 of their target, and judged their steps blind
    static double g_of( double x, int r, double p ) {
        x = std::max( x, 1e-300 );
        if ( r == NewtonOptions::POWER ) return p == 0 ? std::log( x ) : ( std::pow( x, p ) - 1 ) / p;
        return r == NewtonOptions::LOG ? std::log( x ) : x - 1;
    }
    static double gp_of( double x, int r, double p ) {
        x = std::max( x, 1e-300 );
        if ( r == NewtonOptions::POWER ) return std::pow( x, p - 1 );
        return r == NewtonOptions::LOG ? 1 / x : 1;
    }

    /// the right-hand side of Newton for the residual in use: `b_i = nu_i / g'( x_i ) ( c - g( x_i ) )`;
    /// LIN gives `nu - a`
    void rhs( const std::vector<double> &A, std::vector<double> &b ) const {
        if ( agg.has_dups() ) { rhs_on( A, agg.nu_e, b ); return; }
        rhs_on( A, nu, b );
    }
    /// ... for the targets `N` ( `N_i = 0`: an exact duplicate, whose weight follows its representative: `b_i = 0` )
    void rhs_on( const std::vector<double> &A, const std::vector<double> &N, std::vector<double> &b ) const {
        const SI n = SI( A.size() );
        b.assign( n, 0.0 );
        if ( res_cur == NewtonOptions::LIN ) {
            for ( SI i = 0; i < n; ++i ) b[ i ] = N[ i ] > 0 ? N[ i ] - A[ i ] : 0.0;
            return;
        }
        double su = 0, sug = 0;
        for ( SI i = 0; i < n; ++i ) {
            if ( ! ( N[ i ] > 0 ) ) continue;
            const double x = A[ i ] / N[ i ], u = N[ i ] / gp_of( x, res_cur, o.power );
            su += u;
            sug += u * g_of( x, res_cur, o.power );
        }
        const double c = sug / su;
        for ( SI i = 0; i < n; ++i ) {
            if ( ! ( N[ i ] > 0 ) ) continue;
            const double x = A[ i ] / N[ i ];
            b[ i ] = N[ i ] / gp_of( x, res_cur, o.power ) * ( c - g_of( x, res_cur, o.power ) );
        }
    }

    /// `L d = b` is solvable only if `b` sums to zero ( the kernel of `L` is the constants ). The log residual sums to zero by
    /// construction; `nu - a` only up to rounding and to the conservation of the sweep -- and the solvers that strike seed 0 out
    /// ( the gauge ) dump that remainder as a POINT SOURCE on seed 0, whose response the next diagram sees. Measured: at n = 5e5 ( 2D
    /// and 3D ) Cholesky and AMG stagnate at 6.5e-6 -- 44 diagrams, 34 backtracks -- and converge in 10 diagrams ( 2D ) once `b` is
    /// projected. The multigrid, whose gauge is the zero mean, always did.
    /// The remainder goes to the rows IN PROPORTION TO THEIR SCALES ( `scale`, the one of the linear solve: the masses for the log
    /// residual, `nu` for the lin one ), not evenly: it is the rounding of a sum over the large cells ( 1e-17 for cells of 0.05 ),
    /// the whole right-hand side of a cell 1e-12 smaller -- spread evenly over 2000 seeds, measured, it asked the smallest cells of
    /// a 3D cloud over 6 decades of radii for 30 times their mass, and the steps were refused down to 1e-10
    /// ( `scale`: null, evenly, see `NewtonRules.h::rows_scaled` )
    static void project_on_range( std::vector<double> &b, const std::vector<double> *scale ) {
        if ( b.empty() )
            return;
        double s = 0, z = 0;
        for ( double v : b ) s += v;
        if ( scale )
            for ( PI i = 0; i < b.size(); ++i ) z += ( *scale )[ i ] > 0 ? ( *scale )[ i ] : 0.0;
        if ( ! ( z > 0 ) ) {
            s /= double( b.size() );
            for ( double &v : b ) v -= s;
            return;
        }
        for ( PI i = 0; i < b.size(); ++i ) b[ i ] -= ( *scale )[ i ] > 0 ? s * ( *scale )[ i ] / z : 0.0;
    }

    /// the merit of the damping: `| a - nu |_2` for LIN, `| g( a / nu ) - mean |_2` otherwise
    double merit( const std::vector<double> &A ) const {
        const SI n = SI( A.size() );
        double s = 0;
        if ( res_cur == NewtonOptions::LIN ) {
            for ( SI i = 0; i < n; ++i ) s += ( nu[ i ] - A[ i ] ) * ( nu[ i ] - A[ i ] );
            return std::sqrt( s );
        }
        double m = 0;
        for ( SI i = 0; i < n; ++i ) m += g_of( A[ i ] / nu[ i ], res_cur, o.power );
        m /= double( n );
        for ( SI i = 0; i < n; ++i ) { const double e = g_of( A[ i ] / nu[ i ], res_cur, o.power ) - m; s += e * e; }
        return std::sqrt( s );
    }

    /// THE MEASURES AND THE FACETS for the weights `W` ( the exact duplicates' weights tied to their representatives' first )
    /// ( `floor > 0`: a trial, refused if a mass is under `floor` -- then only the list of those masses is needed, `Rings2D::floor` )
    void measures_and_facets( std::vector<double> &W, std::vector<double> &res, std::vector<Facet> &f, double floor = 0 ) {
        agg.tie( W );
        bal.set_weights( W );
        if constexpr ( requires { bal.reject_floor; } ) bal.reject_floor = agg.any() || agg.has_dups() ? 0 : floor;
        bal.measures( res, &f );
        if constexpr ( requires { bal.reject_floor; } ) bal.reject_floor = 0;
    }

    /// THE LOOP, from `w_init` ( `a` and `fa` ALREADY computed for `w_init` if `already_measured` ).
    /// Returns `true` if the stopping criterion is reached. The diagram carries the ACCEPTED weights on output.
    bool solves( const std::vector<double> &w_init, bool already_measured = false ) {
        const SI n = bal.n();
        std::vector<double> a2, b, w2, ae, ae2;
        std::vector<SI> bad;
        std::vector<Facet> fa2, fa_lin;
        Laplacian L;
        agg.prepare( nu );

        w = w_init;
        const double gauge = w[ anchor ];               // ( the last call's anchor: the weights of a stage come in its gauge )
        for ( SI i = 0; i < n; ++i )                     // the gauge, imposed here and maintained by
            if ( level0( i ) )                           // `d[ anchor ] = 0` afterwards ( on the outer weights: a group's gaps stay )
                w[ i ] -= gauge;
        if ( ! already_measured )
            measures_and_facets( w, a, fa );
        choose_anchor();
        t_last = 1;
        nb_evals_last = 1;
        if ( o.after_step ) o.after_step( 0, 0, 1 );

        double eps = 0;
        // THE RESIDUAL OF EACH ITERATION ( see the head of the file ): the start phase ( latched ), the crushed cells ( re-entrant )
        res_cur = o.residual;
        ResidualRule rule( o.residual, o.switch_residual, o.crush_residual );   // ( `NewtonRules.h`, shared with the card )
        double x_min = 1e300;
        bool floor_refused_last = false;               // ( OPTIMAL: the last iteration found a cell at the floor )
        constexpr SI first = [] { if constexpr ( requires { Bal::ground; } ) return SI( Bal::ground ? 1 : 0 ); else return SI( 0 ); }();
        for ( int it = 0; it < o.maxit; ++it ) {
            // the tests read the masses of the CLUSTERS when there are some ( `Aggregation.h`: each member's share )
            const std::vector<double> &A = agg.shares( a, nu, ae );
            double worst = 0, worst_rel = 0;
            SI nb_empty = 0;
            x_min = 1e300;
            for ( SI i = 0; i < n; ++i ) {
                nb_empty += ! ( a[ i ] > 0 );
                worst = std::max( worst, std::fabs( nu[ i ] - A[ i ] ) );
                worst_rel = std::max( worst_rel, std::fabs( nu[ i ] - A[ i ] ) / nu[ i ] );
                // ( the ground of a sink or of a radial integrand is not a cell: its mass is what the cells leave; the members of an
                //   aggregate of the groups share their root's cell, whose blocks split it -- the log asks a crushed member for
                //   next to nothing there, measured: 8 iterations instead of 6 on an aligned triple 1e-10 apart )
                if ( i >= first && nu[ i ] > 0 && ! agg.is_dup( i ) && ! in_aggregate( i ) )
                    x_min = std::min( x_min, A[ i ] / nu[ i ] );
            }
            st.residual_rel = worst_rel;
            // MIXED ( the float kernel ): the double one takes over here when `MixedRule` says so ( `Solve.h::solve_mixed` )
            if ( o.mixed ) {
                bool grouped_now = false;
                if constexpr ( requires { bal.grp; } ) grouped_now = bal.grp.active;
                double s_lo = 1e300, s_hi = 0;
                if ( nb_empty > 0 )
                    for ( SI i = 0; i < n; ++i ) if ( a[ i ] > 0 ) { s_lo = std::min( s_lo, a[ i ] ); s_hi = std::max( s_hi, a[ i ] ); }
                if ( const char *why = MixedRule::at_iteration( agg.any(), grouped_now, nb_empty, s_lo, s_hi ) ) {
                    st.residual = worst;
                    return switch_to_double( why );
                }
            }
            // THE RESIDUAL, decided BEFORE the right-hand side and the merit so that `b`, `nr` and `n2r` all speak the same one
            if ( o.residual != NewtonOptions::LIN ) {
                const bool redo = rule.redo_lin;
                const int r = rule.choose( worst_rel, x_min );
                if ( r != res_cur && o.trace && ! redo ) {
                    if ( r == NewtonOptions::LIN )
                        std::printf( "      switch: residual -> lin ( max|a-nu|/nu %.3e, min a/nu %.3e )\n", worst_rel, x_min );
                    else
                        std::printf( "      switch: residual -> log ( a crushed cell, min a/nu %.3e < %.3e )\n", x_min, o.crush_residual );
                }
                if ( r == NewtonOptions::LIN && st.it_switch < 0 )
                    st.it_switch = it;
                res_cur = r;
            }
            rhs( a, b );
            // the scales of the rows ( `NewtonRules.h::rows_scaled` ): the masses for the log residual, the targets for the lin one
            const std::vector<double> &row_sc = res_cur == NewtonOptions::LIN ? nu : a;
            double sc_min = 1e300, sc_max = 0;
            for ( SI i = 0; i < n; ++i ) if ( row_sc[ i ] > 0 ) { sc_min = std::min( sc_min, row_sc[ i ] ); sc_max = std::max( sc_max, row_sc[ i ] ); }
            const bool scaled = rows_scaled( sc_min, sc_max );
            project_on_range( b, scaled ? &row_sc : nullptr );
            if ( it == 0 ) {                             // the mass floor of the damping
                double am = agg.floor_min( a ), nm = nu[ 0 ];
                for ( SI i = 0; i < n; ++i ) nm = std::min( nm, nu[ i ] );
                eps = 0.5 * std::min( nm, am );
                st.eps = eps;
                st.residual0 = worst;
            }
            double nr = merit( A );
            st.residual = worst;

            if ( worst <= o.tol_abs || ( o.tol_rel > 0 && worst_rel <= o.tol_rel ) ) {
                if ( o.trace )
                    std::printf( "    it %2d  |r|_2 %.3e  max|a-nu| %.3e  CONVERGED%s\n", it, nr, worst, agg.any() ? " ( aggregated )" : "" );
                st.status = NewtonStats::CONVERGED;
                resplit();
                return true;
            }
            ++st.nb_iter;
            const int g0 = bal.nb_diag;

            double t0 = now();
            bool grouped = false;
            if constexpr ( requires { bal.grp; } ) grouped = bal.grp.active;
            if ( grouped ) {                             // GROUPS ( `Groups.h` ): the root level, then the aggregates' blocks
                if constexpr ( requires { bal.grp; } ) {
                    const std::vector<SI> *by_rank = nullptr;
                    if constexpr ( requires { bal.rank_of; } ) if ( lin.wants_rank( n ) ) by_rank = &bal.rank_of;
                    if ( ! bal.grp.direction( fa, b, d, lin, st.t_asm, st.t_lin, &now, by_rank, &L ) ) {   // ( `L`: its storage )
                        st.status = NewtonStats::LINEAR_FAILURE;
                        return false;
                    }
                    // the neighbours for the crossings ( `BoundsForward`: the cells out of the aggregates ): the root level's `L` as
                    // it is when the trees are small ( a root stands for its seeds there ), else the seed-level pattern in its arrays
                    // ( a chain of 1e4 members: each neighbour's cell rebuilt against all of them )
                    if ( ( o.step == NewtonOptions::SEARCH || o.step == NewtonOptions::OPTIMAL ) && bounds && bounds->crossing &&
                         ! bal.grp.expand_roots() ) {
                        t0 = now();
                        L.assemble( n, fa, by_rank, false );
                        st.t_asm += now() - t0;
                    }
                }
            } else {
                // BY RANK when the solver asks ( the multigrid: its gathers follow the tree, no copy of the matrix ); the readers of `L`
                // ( aggregation, limits ) go through `Laplacian::row_of` / `seed_of`
                const std::vector<SI> *by_rank = nullptr;
                if constexpr ( requires { bal.rank_of; } ) if ( lin.wants_rank( n ) ) by_rank = &bal.rank_of;
                if ( agg.has_dups() ) {                      // ( the duplicates' rows linked to their representatives )
                    agg.link_duplicates( fa, fa_lin );
                    L.assemble( n, fa_lin, by_rank );
                } else
                    L.assemble( n, fa, by_rank );
                // the pairs whose plane the doubles can no longer place are merged ( `Aggregation.h` ): the merit then reads
                // their clusters from this iteration on
                if ( agg.detect( L, w, nu ) ) {
                    nr = merit( agg.shares( a, nu, ae ) );
                    if ( o.trace )
                        std::printf( "      aggregation: %d clusters, %d seeds ( |r|_2 %.3e )\n", int( agg.nb_clusters() ), int( agg.nb_aggregated() ), nr );
                }
                st.t_asm += now() - t0;
                t0 = now();
                // each row solved RELATIVELY to its cell ( `LinearSolver::row_scale` ): the log residual asks every cell for a relative
                // change of its mass, so its rows scale with the masses; the lin one asks `nu - a`, rows on the scale of `nu`
                lin.row_scale = scaled ? &row_sc : nullptr;
                const bool solved = lin.solves( L, b, d );
                lin.row_scale = nullptr;
                if ( solved && anchor != 0 ) {          // ( the solvers' gauge is `d[ 0 ] = 0`: shifted to the anchor's )
                    const double dk = d[ anchor ];
                    for ( SI i = 0; i < n; ++i ) d[ i ] -= dk;
                }
                st.t_lin += now() - t0;
                if ( ! solved ) {
                    st.status = NewtonStats::LINEAR_FAILURE;
                    return false;
                }
            }

            // ---- THE TRIAL THEN THE LOCAL LIMITS: the diagram of the step first, and if some cells
            // fall below `eps` there, their limits ( on their own ), the step brought back under the
            // smallest, and we start again -- non-monotonicity may reveal others
            double t = std::min( 1.0, o.mult_ok * t_last );
            bool already = false;                           // the diagram at `t` is already done
            double alpha_lim = -1;
            int nb_evals = 0;
            const int step_kind = o.step;
            // ( the groups: the cells out of the aggregates are rebuilt along `d` from their neighbours' outer weights, the members'
            //   crossings come from their masses, and the dual's slope reads the outer weights' moves, `seed_move`. Without the
            //   rebuilt cells -- the crossings from the masses alone -- it cost more trials than the halving: 11 diagrams instead of 7
            //   on `groups2d`, so a grouped solve without `BoundsForward` keeps the halving )
            const bool searching = ( step_kind == NewtonOptions::SEARCH || step_kind == NewtonOptions::OPTIMAL ) &&
                                   ( ! grouped || ( bounds && bounds->crossing ) );
            const bool stuck = it == 0 || t_last < 1 || floor_refused_last;   // ( the last step was cut, or found a cell at the floor )
            if ( step_kind == NewtonOptions::OPTIMAL && bounds && bounds->crossing && stuck ) {
                // ---- OPTIMAL: the first trial is the largest step that keeps every cell above the floor ( `alpha*`, every cell, up
                // front ), capped at 1; a zero limit ( a cell already at the floor ) leaves the trials' first step
                t0 = now();
                SI nb_cel = 0;
                const double al = bounds->crossing( w, d, a, b, nullptr, 1.0, eps, L, nb_cel );
                ++st.nb_forward;
                st.nb_cell_lim += nb_cel;
                st.t_lim += now() - t0;
                const double tf = al >= 1 ? 1.0 : o.factor * al;
                if ( tf >= o.t_min ) t = tf;
                alpha_lim = al;
            }
            if ( step_kind == NewtonOptions::LIMITS && bounds ) {
                t = beta;
                std::vector<SI> bad_cells;
                w2.resize( n );
                double t_done = -1;                      // the step whose diagram is in `a2`
                for ( int limit_round = 0; limit_round < 8; ++limit_round ) {
                    for ( SI i = 0; i < n; ++i ) w2[ i ] = w[ i ] + t * d[ i ];
                    w2[ anchor ] = 0;
                    measures_and_facets( w2, a2, fa2, eps );
                    ++nb_evals;
                    t_done = t;
                    bad_cells.clear();
                    for ( SI i = 0; i < n; ++i ) if ( a2[ i ] < eps && ! agg.is_dup( i ) ) bad_cells.push_back( i );
                    if ( bad_cells.empty() ) break;
                    ++st.nb_limit_rounds;
                    t0 = now();
                    bal.set_weights( w );
                    SI nb_cel = 0;
                    const double al = std::min( t, bounds->alpha_min( w, d, bad_cells, t, eps, L, nb_cel ) );
                    st.nb_cell_lim += nb_cel;
                    st.t_lim += now() - t0;
                    if ( o.trace )
                        std::printf( "      trial t %.3e : %d cells below eps, local limit %.3e ( %lld cells computed )\n",
                                     t, int( bad_cells.size() ), al, ( long long ) nb_cel );
                    t = o.factor * al;
                    if ( t < o.t_min ) break;
                }
                // a zero limit is no reason to stagnate: we hand back to the trials,
                // from half of the last computed step
                if ( t < o.t_min ) t = t_done / 2;
                already = t == t_done;
                alpha_lim = t;
                const bool direct = t >= beta;
                beta = std::min( 1.0, std::max( direct ? o.mult_lim * beta : beta, o.confidence * t ) );
            }

            // ---- THE DAMPING ( SEARCH, OPTIMAL: each refused trial says where the next one goes, `NewtonRules.h::StepSearch` )
            bool taken = false;
            const double t_lim0 = t;
            HopelessDamping hope;                         // ( `Report.h` )
            StepSearch search;
            search.factor = o.factor;
            search.dual = true;                          // ( the groups: through the outer weights, `seed_move` )
            double s0 = 0;                               // the dual's slope at 0, `< nu - a, d >`
            const int refused_floor0 = st.nb_refused_floor, refused_merit0 = st.nb_refused_merit;
            if ( search.dual )
                for ( SI i = 0; i < n; ++i ) if ( ! agg.is_dup( i ) ) s0 += ( nu[ i ] - a[ i ] ) * seed_move( d, i );
            w2.resize( n );
            for ( int trial = 0; trial < o.max_backtracks; ++trial ) {
                if ( ! ( trial == 0 && already ) ) {        // otherwise, already done at `t`
                    for ( SI i = 0; i < n; ++i ) w2[ i ] = w[ i ] + t * d[ i ];
                    w2[ anchor ] = 0;                    // the gauge, imposed and not hoped for
                    measures_and_facets( w2, a2, fa2, eps );
                    ++nb_evals;
                }
                const double m2 = agg.floor_min( a2 );   // the `eps` floor is an ABSOLUTE mass
                const double n2r = merit( agg.shares( a2, nu, ae2 ) );
                if ( m2 >= eps && std::isfinite( n2r ) && n2r <= ( 1 - t / 2 ) * nr && n2r < nr ) { taken = true; break; }
                const bool hopeless = hope.refused( t, n2r, nr, m2 >= eps && std::isfinite( n2r ) );
                ( m2 >= eps ? st.nb_refused_merit : st.nb_refused_floor ) += 1;
                if ( searching ) {
                    // where the cells under the floor cross it ( their masses at 0 and `t`, the slope `b` of the linear model ),
                    // and the merit's ( or the dual's ) own proposal
                    double t_floor = 1e300, t_members = 1e300, g1 = 0;   // ( `t_members`: the cells `crossing` does not rebuild )
                    if ( ! ( m2 >= eps ) ) {
                        bad.clear();
                        for ( SI i = 0; i < n; ++i )
                            if ( a2[ i ] < eps && ! agg.is_dup( i ) ) {
                                bad.push_back( i );
                                // ( a member: its cell is not rebuilt, and an empty one says only that it crossed before -- a pair
                                //   1e-11 apart in `groups2d_blobs`, a member at 4e-4 empty at every trial down to 4e-3: the chord
                                //   proposed 0.75 t each time, 19 refusals where the halving pays 8 )
                                const bool member = in_aggregate( i );
                                const double tf = member ? floor_crossing_or_half( a[ i ], b[ i ], a2[ i ], t, eps )
                                                         : floor_crossing( a[ i ], b[ i ], a2[ i ], t, eps );
                                t_floor = std::min( t_floor, tf );
                                if ( member ) t_members = std::min( t_members, tf );
                            }
                        if ( bounds && bounds->crossing ) {     // ( their cells along `d`: an empty cell's mass says little )
                            t0 = now();
                            SI nb_cel = 0;
                            const double tc = bounds->crossing( w, d, a, b, &bad, t, eps, L, nb_cel );
                            st.nb_cell_lim += nb_cel;
                            st.t_lim += now() - t0;
                            if ( tc < t ) t_floor = std::min( tc, t_members );
                        }
                    }
                    if ( search.dual )
                        for ( SI i = 0; i < n; ++i ) if ( ! agg.is_dup( i ) ) g1 += ( nu[ i ] - a2[ i ] ) * seed_move( d, i );
                    const double tn = search.next( t, t_floor, s0, g1 );
                    if ( o.trace )
                        std::printf( "      refused t %.3e ( min mass %.3e, eps %.3e, merit %.3e / %.3e ): floor crossing %.3e, dual %.3e %.3e -> %.3e\n",
                                     t, m2, eps, n2r, nr, t_floor, s0, g1, tn );
                    t = tn;
                } else
                    t /= 2;
                ++st.nb_backtracks;
                if ( t < o.t_min || hopeless )
                    break;
            }
            if ( o.trace ) {
                std::printf( "    it %2d  |r|_2 %.3e  max|a-nu| %.3e  %lld empty  step %.2e  %d diag  [majorant %.2f  diag %.2f  asm %.2f  lin %.2f]",
                             it, nr, worst, ( long long ) nb_empty, t, bal.nb_diag - g0, bal.t_majorant, bal.t_diag, st.t_asm, lin.st.total() );
                if ( alpha_lim >= 0 )
                    std::printf( "  alpha* %.2e%s", alpha_lim, t < t_lim0 ? " REFUSED" : "" );
                std::printf( "  %s  min a/nu %.2e  refused %d floor %d merit\n", res_cur == NewtonOptions::LIN ? "lin" : "log", x_min,
                             st.nb_refused_floor - refused_floor0, st.nb_refused_merit - refused_merit0 );
                std::fflush( stdout );
            }
            // A REFUSED STEP OF THE LOG RESIDUAL is no stagnation yet: a cell far under its target asks for `a_i ( c - log x_i )`,
            // which the linear solver may lose next to the other cells' requests -- three seeds 1e-10 apart, the middle cell
            // at 5e-9 of its target, at the Voronoi start where the aggregation cannot see them ( weights 0 ) -- and the merit,
            // which does see that cell, refuses the step. LIN asks for the whole gap: the iteration is done again with it
            // ( the start phase ends here, and the crushed trigger waits for a cell ten times deeper: see the head of the file )
            if ( ! taken && o.mixed ) {                  // MIXED: the float step stagnates, the iteration again in double
                bal.set_weights( w );
                --st.nb_iter;
                st.residual = worst;
                return switch_to_double( "the float step stagnates" );
            }
            if ( ! taken && res_cur != NewtonOptions::LIN ) {
                bal.set_weights( w );
                res_cur = NewtonOptions::LIN;
                rule.refused( x_min );
                if ( st.it_switch < 0 ) st.it_switch = it;
                --st.nb_iter;
                --it;
                if ( o.trace )
                    std::printf( "      switch: residual -> lin ( the step of the log residual is refused, min a/nu %.3e )\n", x_min );
                continue;
            }
            if ( ! taken ) {
                bal.set_weights( w );                    // the diagram takes the accepted weights back
                st.status = NewtonStats::STAGNATION;        // the numerical floor, not a failure
                return false;
            }
            // THE SURPRISE of the first step: how far its masses are from the linear model `a + t b` ( `L d = b` )
            if ( it == 0 && st.surprise < 0 ) {
                double se = 0, sp = 0;
                for ( SI i = 0; i < n; ++i ) { const double p = t * b[ i ], e = a2[ i ] - a[ i ] - p; se += e * e; sp += p * p; }
                st.surprise = sp > 0 ? std::sqrt( se / sp ) : 0;
                st.t_surprise = t;
                if ( o.trace )
                    std::printf( "      surprise of the first step: %.3e at t %.3e\n", st.surprise, t );
                if ( o.surprise > 0 && st.surprise > o.surprise && t < o.surprise_step ) {
                    bal.set_weights( w );                // the diagram takes the start back; `d` and `fa` are those of the start
                    st.status = NewtonStats::SURPRISED;
                    return false;
                }
            }
            floor_refused_last = st.nb_refused_floor > refused_floor0;
            st.nb_log_iter += res_cur != NewtonOptions::LIN;
            t_last = t;
            nb_evals_last = nb_evals;
            w.swap( w2 );
            a.swap( a2 );
            fa.swap( fa2 );
            if ( o.after_step ) o.after_step( it + 1, t, nb_evals );
            if ( o.mixed && t < 1 ) {                    // MIXED: a short float step near the solution, the double kernel from here
                double mr = 0;
                const std::vector<double> &A2 = agg.shares( a, nu, ae );
                for ( SI i = 0; i < n; ++i ) if ( nu[ i ] > 0 ) mr = std::max( mr, std::fabs( nu[ i ] - A2[ i ] ) / nu[ i ] );
                const char *why = MixedRule::short_step_near( t, mr ) ? "a short float step near the solution"
                                : MixedRule::crawls( t, nr, merit( A2 ) ) ? "the float step crawls" : nullptr;
                if ( why ) {
                    st.residual = 0;
                    for ( SI i = 0; i < n; ++i ) st.residual = std::max( st.residual, std::fabs( nu[ i ] - A2[ i ] ) );
                    return switch_to_double( why );
                }
            }
        }
        // the last point: what it is worth
        const std::vector<double> &A = agg.shares( a, nu, ae );
        double worst = 0, worst_rel = 0;
        for ( SI i = 0; i < n; ++i ) {
            worst = std::max( worst, std::fabs( nu[ i ] - A[ i ] ) );
            worst_rel = std::max( worst_rel, std::fabs( nu[ i ] - A[ i ] ) / nu[ i ] );
        }
        st.residual = worst;
        st.residual_rel = worst_rel;
        st.status = NewtonStats::MAX_ITERATIONS;
        return false;
    }

    /// MIXED: the loop hands over to the double kernel ( `w`, `a`, `fa`: the accepted step, measured by the float one )
    bool switch_to_double( const char *why ) {
        if ( o.trace ) std::printf( "      switch: kernel float -> double ( %s )\n", why );
        st.status = NewtonStats::SWITCH;
        st.switch_why = why;
        return false;
    }

    /// the ANCHOR ( see `anchor` ), from the masses `a` of `w`; `w` shifted to it ( the diagram does not change )
    void choose_anchor() {
        const SI n = bal.n();
        const SI before = anchor;                        // ( the gauge `w` came in: the last call's anchor )
        anchor = 0;
        bool grouped = false;
        if constexpr ( requires { bal.grp; } ) grouped = bal.grp.active;
        bool ground = false;
        if constexpr ( requires { Bal::ground; } ) ground = Bal::ground;
        if ( ! grouped && ! ground && n >= 2 ) {
            double x_lo = 1e300, x_hi = 0;
            for ( SI i = 0; i < n; ++i ) {
                if ( ! ( nu[ i ] > 0 ) || ! ( a[ i ] > 0 ) || agg.is_dup( i ) ) continue;
                const double x = a[ i ] / nu[ i ];
                if ( x < x_lo ) { x_lo = x; anchor = i; }
                x_hi = std::max( x_hi, x );
            }
            if ( ! rows_scaled( x_lo, x_hi ) )
                anchor = 0;
        }
        if ( anchor == before )
            return;
        // ( a new anchor, seed 0 again included: the weights shifted to it, the trials impose `w2[ anchor ] = 0` )
        const double wk = w[ anchor ];
        for ( SI i = 0; i < n; ++i ) if ( level0( i ) ) w[ i ] -= wk;
        bal.set_weights( w );
    }

    /// THE RE-SPLITTING, once the aggregated problem has converged ( `Aggregation.h` ): local Newton steps on the members of
    /// the clusters ( the rest of the diagram fixed ), one diagram each, kept while their residual decreases and the
    /// aggregated test still passes. Stops as soon as the full problem passes the test, or at the floor of the doubles.
    void resplit() {
        if ( ! agg.any() )
            return;
        const SI n = bal.n();
        Laplacian L;
        std::vector<double> dw, a2, w2, ae;
        std::vector<Facet> fa2;
        for ( int round = 0; round < 4; ++round ) {
            double wf, wfr;
            agg.full_residual( a, nu, wf, wfr );
            if ( agg.converged( wf, wfr ) )
                return;
            L.assemble( n, fa );
            const double before = agg.local_step( L, a, nu, dw );
            const double d0 = dw[ anchor ];              // the gauge `w_anchor = 0`, kept by a shift of everyone
            w2.resize( n );
            for ( SI i = 0; i < n; ++i ) w2[ i ] = w[ i ] + dw[ i ] - d0;
            measures_and_facets( w2, a2, fa2 );
            ++st.nb_polish;
            const double after = agg.members_residual( a2, nu );
            const std::vector<double> &A2 = agg.shares( a2, nu, ae );
            double worst = 0, worst_rel = 0;
            for ( SI i = 0; i < n; ++i ) {
                worst = std::max( worst, std::fabs( nu[ i ] - A2[ i ] ) );
                worst_rel = std::max( worst_rel, std::fabs( nu[ i ] - A2[ i ] ) / nu[ i ] );
            }
            if ( o.trace )
                std::printf( "      re-splitting: members' residual %.3e -> %.3e, aggregated %.3e\n", before, after, worst );
            if ( ! ( after < before ) || ! ( agg.floor_min( a2 ) > 0 ) || ! agg.converged( worst, worst_rel ) ) {
                bal.set_weights( w );                    // the diagram takes the accepted weights back
                return;
            }
            w.swap( w2 );
            a.swap( a2 );
            fa.swap( fa2 );
            st.residual = worst;
        }
    }
};

} // namespace sdotplan
} // namespace sdot
