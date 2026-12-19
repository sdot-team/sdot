#pragma once

// =====================================================================================
// THE SOLVER'S ENTRY POINT ( what `SdotPlanNd.py` calls, in ONE `driver.call` ): the starting point, the
// width continuation if one is needed, Newton at each step, and what comes out.
//
// = The starting point
//
// Newton ( KMT ) requires an ADMISSIBLE start: no empty cell. We start from the given weights
// ( `w0`: the weights of a neighboring fit, which a reconstruction lives on ) or from zero -- the
// Voronoi, none of whose cells is empty as long as every seed is in the domain. A warm start
// that EMPTIES a cell ( weights inherited from other positions ) is worse than the Voronoi: the
// theory starts from a strictly positive floor, and an empty cell crawls back to it ( its
// gradient is constant, its hessian row zero ). The cells it empties are first REPAIRED ( `WarmRepair.h`:
// near-coincident pairs, each emptied cell searching its own weight at the scale of the pair ), and
// we restart from zero if the warm start still does worse than it.
// ( reviving the empty cells by steps sized on the spacing, and a multiscale start, were tried and
// rejected -- both cascade, see `solvers_des_familles` README § 8 and `WarmRepair.h`. )
//
// And the Voronoi itself can leave empty cells ( seeds OUTSIDE the domain ): then the
// weights of a SIMILITUDE that brings the cloud back into the domain -- the Voronoi of the translated and
// contracted cloud is written as a power diagram of the original cloud, `w_i = |p_i|^2 - |a p_i +
// b|^2 / a`, and its cells are all fed.
//
// = With a sink ( partial transport )
//
// The sink is seed 0 of Newton ( `Sweep.h` ): its target is what the density keeps beyond the seeds' masses, its weight the gauge.
// The start is not the Voronoi -- balls of radius 0 hold nothing -- but BALLS: `w_i = nu_i / ( 2 pi rho )`, `rho` the mean
// density of the domain ( half of what the cell would hold alone, so that the sink keeps some mass ). A light seed in the ball of
// a heavy one has an empty cell: the radii are then drawn towards their mean ( `w_i = m + t ( b_i - m )`, `t` halved until no
// cell is under a tenth of its target; at `t = 0` the diagram is the Voronoi, every cell of which holds its seed ), and if a cell
// is still empty ( no density around its seed ), every radius^2 grown by the same amount, which leaves the diagram as it is. No
// continuation, no rescaling of the targets.
//
// = With a radial integrand ( `PowerDiagram( radial_func = ... )` )
//
// A ground for Newton, as the sink ( `Sweep.h` ). The masses are no longer a partition of the density: no rescaling of the targets,
// no width continuation. Every start is RAISED -- the same constant added to all the weights -- so that the integrand weighs the
// targets.
//
// = The width continuation ( `Continuation.h` )
//
// There remains the case where cells have no mass because the DENSITY has none where they are
// ( narrow bumps, deserts ): neither a geometric start nor the damping can do anything about it,
// and direct Newton stagnates ( README § 9.1 ). We then first solve for the density convolved
// by a wide gaussian ( positive everywhere ), then narrower and narrower, each step starting from
// the weights of the previous one. `AUTO` triggers it when the best start still leaves a
// cell under `continuation_threshold` times the smallest target mass, or, from that same start, when the plain Newton
// fails ( a start that passes the threshold and cells that lose their mass on the way ). It then starts at the narrowest width
// where the start leaves no cell under that threshold ( a start almost admissible needs little smoothing ), and
// goes down adaptively: to the density itself as soon as the solved weights are admissible for it, by narrower
// widths otherwise, a width where Newton fails being abandoned for a wider one. `ALWAYS` runs the fixed
// ladder of widths, from half the diameter of the domain.
//
// = The surprise continuation ( `surprise` ): the JUMPS of the density
//
// A density positive everywhere can still be hard: an image with coarse pixels against many cells, whose jumps break the
// linear model as soon as the cells move ( `Newton.h`, the surprise ). `AUTO` watches the first step of the plain Newton; when
// it is surprised, the start's direction says how far the cells have to go -- `D`, the root mean square of the displacement of
// the facets for the full step -- and stages run on a regularized density, solved loosely ( `surprise_rtol`, or half the final
// tolerance when that is looser: `SurpriseRule::ATOL` ), each one starting
// the next. For an image ( constant per pixel, `p` its pixel ), the path is `R_eps B_s`: `B_s` the blur of the values on the
// grid, `R_eps` the RAMPS ( `Image.h`, `ramp` ): each jump a linear ramp of half-width `eps` across the pixel edge, cut on the
// fly into sub-boxes of degree 1 ( `Image.cxx` ), `R_{ p / 2 }` the P1 interpolation of the pixel centres. A blur alone keeps the
// jumps -- they are what hurts. So:
//
//   * `( s, eps ) = ( D / 4, p / 2 )` if the way is longer than a pixel ( `D / 4 >= p` ), `( 0, min( p / 2, D / 4 ) )` otherwise;
//   * then the image itself, the surprise still watched: the way left is short. Surprised again, `D` is measured again and a
//     narrower ramp `min( eps / 2, D / 4 )` is inserted ( 6 rounds at most; a ramp under a quarter of the width of the thinnest
//     cells is not seen: the plain Newton then ).
//
// The width of the thinnest cells is measured a posteriori, on the diagram at hand ( `thin_width`: `2 D a_i / sum_j m_ij`, the
// side of a cube for any density, its 1 % quantile ), not taken from the mean spacing: the cells that cross the jumps may end
// much thinner than the average. Another distribution follows its blur `at( s )`
// alone ( kept above its own scale ). Measured on 24^2 pixels, rtol 1e-6: 9 iterations from 128^2 to 1024^2 diracs, on the grid or
// jittered, instead of 8 / 14 / 26 / 49 ( 1024^2: 5.7 s instead of 29 s ); 48^2 pixels at 1024^2 ( the blurred stage ): 9 instead
// of 32. Smooth targets are never surprised ( the cases of `bench/bench_newton.py`: the same iterations ).
//
// = The target mass
//
// The cells PARTITION the domain: their masses sum to the mass of the density in the
// domain, whatever the weights. A density that the domain truncates ( gaussians in
// a box ) does not weigh 1 there: the target masses `nu` are rescaled to it, at each step,
// without which the residual can never vanish. What comes out is the transport towards the density
// RESTRICTED to the domain, normalized -- which is what is meant when a domain is given.
// =====================================================================================

#include "Continuation.h"
#include "Bounds.h"
#include "Newton.h"
#include "spread/SpreadNewton.h"
#include "Report.h"
#include "StartRules.h"
#include "WarmRepair.h"
#include <optional>

namespace sdot {
namespace sdotplan {

struct SolverOptions {
    NewtonOptions newton;
    Lin    lin = Lin::AUTO;
    LinearOptions lin_options;       ///< the tolerance, the AMG variant ( defaults: those of the solver )
    SI     cap0 = 64;                ///< vertices per local cell, at the start
    enum Continuation : int { NEVER = 0, AUTO = 1, ALWAYS = 2 };
    int    continuation = AUTO;
    double continuation_threshold = 1e-2; ///< AUTO: a cell under this factor of the smallest target triggers it
    double conv_s0 = 0;              ///< the first width ( 0: half the diameter of the domain )
    double conv_ratio = 1.4142135623730951;
    double conv_min = 0;             ///< the last width before 0 ( 0: the scale of the distribution )
    double agg_margin = 0;           ///< the aggregation of near-coincident seeds ( `Aggregation.h` ): `kappa`, 0 to switch it off
    double agg_gap = 0;              ///< ... `w_dup = w_rep - gap` for the exact duplicates
    SI     agg_nb_dups = 0;          ///< ... how many rows of `dups_in` are exact duplicates
    bool   keep_start = false;       ///< the given weights are kept even if they empty a cell ( a stage of a continuation run by the caller )
    double surprise = 0.5;           ///< AUTO: the surprise that sends the plain Newton to a smoothed stage ( `Newton.h`, 0: never )
    SpreadOptions spread;            ///< Newton with the matrix of a SPREAD density instead of all of the above ( `spread/SpreadNewton.h` ), where the types allow it
    double surprise_width = SurpriseRule::WIDTH;  ///< ... the width of that stage ( blur or ramp ), in displacements of the full step
    double surprise_rtol = SurpriseRule::RTOL;    ///< ... the relative tolerance of the smoothed stages
};

/// MIXED PRECISION ( `solve_mixed` ): what the float kernel's solve hands over to the double one's -- its weights, and its counters
/// for the stats and the history of the whole solve. The float solve fills it ( `second == false` ), the double one reads it
struct MixedHandOver {
    bool                second = false;  ///< the double kernel's solve, which adds the float one's counters to its own
    std::vector<double> w;               ///< the float kernel's weights, user order, seed 0's gauge
    int                 status = 0;      ///< ( `NewtonStats::SWITCH`, or how the float solve ended )
    const char         *why = nullptr;
    int                 nb_iter = 0, nb_backtracks = 0, nb_diag = 0, nb_limit_rounds = 0, nb_steps = 0, it_switch = -1;
    SI                  nb_cell_lim = 0;
    double              t_majorant = 0, t_diag = 0, t_asm = 0, t_lin = 0, t_lim = 0, t_total = 0, residual0 = 0, min_start_mass = 0;
    int                 start = 0;
};

/// the given weights of `solve` from a host array ( the double kernel's start in `solve_mixed` )
struct HostWeights {
    static constexpr bool is_valid = true;
    const double *p;
    double operator()( SI i ) const { return p[ i ]; }
};

/// the weights of the Voronoi of a SIMILITUDE of the cloud that fits it in the box `[ lo, hi ]`: the box
/// of the cloud is contracted ( never dilated ) and translated into the box reduced by a margin
template<int D>
void similarity( const auto &pd, const double *lo, const double *hi, std::vector<double> &w, double margin = 0.1 ) {
    const SI n = pd.nb_seeds();
    double p_lo[ D ], p_hi[ D ];
    for ( int d = 0; d < D; ++d ) { p_lo[ d ] = 1e300; p_hi[ d ] = -1e300; }
    for ( SI k = 0; k < n; ++k ) {
        const auto p = pd.point( k );
        for ( int d = 0; d < D; ++d ) { p_lo[ d ] = std::min( p_lo[ d ], double( p[ d ] ) ); p_hi[ d ] = std::max( p_hi[ d ], double( p[ d ] ) ); }
    }
    double a = 1;
    for ( int d = 0; d < D; ++d ) {
        const double span_dom = ( hi[ d ] - lo[ d ] ) * ( 1 - 2 * margin );
        const double span_pts = std::max( p_hi[ d ] - p_lo[ d ], 1e-300 );
        a = std::min( a, span_dom / span_pts );
    }
    double b[ D ];
    for ( int d = 0; d < D; ++d )                        // the center of the contracted cloud on the center of the domain
        b[ d ] = ( lo[ d ] + hi[ d ] ) / 2 - a * ( p_lo[ d ] + p_hi[ d ] ) / 2;
    w.assign( n, 0.0 );
    for ( SI k = 0; k < n; ++k ) {
        const auto p = pd.point( k );
        double pp = 0, qq = 0;
        for ( int d = 0; d < D; ++d ) {
            const double q = a * double( p[ d ] ) + b[ d ];
            pp += double( p[ d ] ) * double( p[ d ] );
            qq += q * q;
        }
        w[ pd.user_id( k ) ] = pp - qq / a;
    }
}

/// the densities `spread/SpreadNewton.h` takes ( `convolved/Image.h::can_spread` ). ( Not `requires { requires C::can_spread; }`: gcc
/// found it false where clang found it true )
template<class C>
constexpr bool spreadable() {
    if constexpr ( requires { C::can_spread; } ) return C::can_spread;
    else return false;
}

inline double minimum( const std::vector<double> &v ) {
    double m = v.empty() ? 0 : v[ 0 ];
    for ( double x : v ) m = std::min( m, x );
    return m;
}

/// THE SOLVER. `pd` carries WRITABLE weights and majorants ( `with_weights` ); `nu` and `w0`
/// are in user order. `start_box_in` ( `2 D + 1` values: a flag, `lo`, `hi` ): a box inside the support of the density, where the
/// similarity packs the cloud ( flag 0: the box of the domain ). `dups_in` ( `2 k` values, the first `o.agg_nb_dups` pairs ): the exact duplicates, `( dup, rep )`.
/// `weights` ( user order ), `hist` ( `nb_steps`, `rows [ step,
/// NB_HIST ]`, `weights [ step, n ]` optional ), `stats`, `masses [ n ]`, `bary [ n, D ]`,
/// `cost` ( cost ) and `clusters [ n ]` ( the representative of each seed's cluster, itself if alone ) are the outputs.
template<class TK>
void solve( const CpuQueue &queue, auto &pd, const auto &pd_in, const auto &dom, const auto &dist, const auto &nu_in, const auto &w0_in,
            const auto &dups_in, const auto &start_box_in, const SolverOptions &o, auto &&weights, auto &&hist, auto &&stats, auto &&masses, auto &&bary, auto &&cost,
            auto &&clusters, MixedHandOver *mx = nullptr ) {
    using PD = DECAYED_TYPE_OF( pd );
    using Dist = DECAYED_TYPE_OF( dist );
    constexpr int D = PD::ct_dim;
    const SI n = pd.nb_seeds();
    const double t_begin = now();

    Convolved<Dist> conv( dist );
    Sweep<PD,DECAYED_TYPE_OF( dom ),Dist,TK> bal( queue, pd, pd_in, dom, dist, o.cap0 );
    constexpr bool sink = decltype( bal )::sink;
    constexpr bool radial = decltype( bal )::radial;     // ( a radial integrand: a ground for Newton, as a sink -- `Sweep.h` )
    constexpr bool ground = decltype( bal )::ground;
    constexpr SI off = decltype( bal )::off;            // the user's seeds are `off .. off + n - 1` for Newton ( the sink is 0 )
    const SI nn = n + off;
    if constexpr ( sink )
        bal.total_mass = bal.domain_mass();
    auto lin = linear_solver( o.lin, n, D, o.lin_options );
    lin->order( bal.rank_of );                           // the tree order, for the aggregation of the multigrid
    Newton<decltype( bal )> newton( bal, *lin, o.newton );
    // ( a plain 2D transport towards an image of degree 0; not with exact duplicates, whose cells stay empty )
    constexpr bool can_spread = spreadable<DECAYED_TYPE_OF( conv )>() && ! ground && ! decltype( bal )::groups;
    const bool spreading = can_spread && o.spread.on && o.agg_nb_dups == 0 && ! mx;
    if ( o.spread.on && ! spreading && o.newton.trace )
        std::printf( "  spread matrix asked, not possible here ( types %d, duplicates %lld, mixed %d )\n", int( can_spread ), ( long long ) o.agg_nb_dups, int( mx != nullptr ) );
    newton.o.mixed = mx && ! mx->second;                 // ( the float kernel of a mixed solve: `MixedRule`, `solve_mixed` )
    // ---- the aggregation ( `Aggregation.h` ): its settings, the exact duplicates given by the caller
    newton.agg.init( nn );
    newton.agg.margin = o.agg_margin;
    newton.agg.gap = o.agg_gap;
    newton.agg.tol_abs = o.newton.tol_abs;
    newton.agg.tol_rel = o.newton.tol_rel;
    if ( o.agg_nb_dups > 0 ) {
        std::vector<SI> dup( o.agg_nb_dups ), rep( o.agg_nb_dups );
        for ( SI k = 0; k < o.agg_nb_dups; ++k ) { dup[ k ] = off + SI( dups_in( 2 * k ) ); rep[ k ] = off + SI( dups_in( 2 * k + 1 ) ); }
        newton.agg.set_duplicates( dup, rep );
    }

    // ---- the history, one row per accepted step
    SI nb_steps = mx && mx->second ? SI( mx->nb_steps ) : 0;
    int nb_steps_before = mx && mx->second ? mx->nb_iter : 0;   // the steps of the previous stages ( and of a mixed solve's float kernel )
    double s_current = 0;
    const SI cap_steps = SI( hist.rows.shape( 0 ) );
    newton.o.after_step = [&]( int it, double t, int nb_evals ) {
        if ( nb_steps >= cap_steps ) return;
        const auto &A = newton.a;
        double mn = A.empty() ? 0 : A[ 0 ], mx = 0, l2 = 0;
        for ( SI i = 0; i < nn; ++i ) {
            mn = std::min( mn, A[ i ] );
            mx = std::max( mx, std::fabs( A[ i ] - newton.nu[ i ] ) );
            l2 += ( A[ i ] - newton.nu[ i ] ) * ( A[ i ] - newton.nu[ i ] );
        }
        hist.rows( nb_steps, int( H_STEP ) ) = double( nb_steps_before + it );
        hist.rows( nb_steps, int( H_T ) ) = t;
        hist.rows( nb_steps, int( H_RESIDUAL_L2 ) ) = std::sqrt( l2 );
        hist.rows( nb_steps, int( H_MIN_MASS ) ) = mn;
        hist.rows( nb_steps, int( H_MAX_RESIDUAL ) ) = mx;
        hist.rows( nb_steps, int( H_NB_DIAG ) ) = double( bal.nb_diag );
        hist.rows( nb_steps, int( H_NB_EVALS ) ) = double( nb_evals );
        hist.rows( nb_steps, int( H_S ) ) = s_current;
        if constexpr ( DECAYED_TYPE_OF( hist.weights )::is_valid )
            for ( SI i = 0; i < n; ++i )
                hist.weights( nb_steps, i ) = newton.w[ off + i ] - ( newton.anchor != 0 ? newton.w[ 0 ] : 0.0 );   // ( seed 0's gauge )
        ++nb_steps;
    };

    // ---- the target, and the start ( on the widest density if the continuation is forced )
    std::vector<double> nu( nn ), w( nn, 0.0 );
    for ( SI i = 0; i < n; ++i ) nu[ off + i ] = double( nu_in( i ) );
    if constexpr ( ground ) {                            // the sink keeps what the seeds do not take ( the ground: `Sweep::radial` )
        double s = 0;
        for ( SI i = 0; i < n; ++i ) s += nu[ off + i ];
        if constexpr ( radial )
            bal.total_mass = 2 * s;
        nu[ 0 ] = bal.total_mass - s;
    }
    bool given = false;
    if constexpr ( DECAYED_TYPE_OF( w0_in )::is_valid ) {
        for ( SI i = 0; i < n; ++i ) { w[ off + i ] = double( w0_in( i ) ); given |= w[ off + i ] != 0; }
    }
    int start = given ? START_GIVEN : START_VORONOI;
    // GROUPS ( `Groups.h` ): the weights seed by seed are turned into Newton's unknowns, the diagram's virtual weights kept as they are
    auto as_unknowns = [&]( std::vector<double> &W, bool precise ) {
        if constexpr ( decltype( bal )::groups ) {
            if ( bal.grp.active ) {
                std::vector<double> x;
                bal.grp.unknowns_of( W, x, precise );
                W.swap( x );
            }
        }
    };
    as_unknowns( w, true );
    const double gauge = w[ 0 ];
    for ( SI i = 0; i < n; ++i ) if ( newton.level0( i ) ) w[ i ] -= gauge;

    // the stages of the continuation: the list of widths, `0` last
    double s0 = o.conv_s0;
    if ( s0 <= 0 ) {                                     // half the diameter of the domain, or of the cloud
        double lo[ D ], hi[ D ];
        for ( int d = 0; d < D; ++d ) { lo[ d ] = 1e300; hi[ d ] = -1e300; }
        if constexpr ( DECAYED_TYPE_OF( pd.box_min )::is_valid ) {
            for ( int d = 0; d < D; ++d ) { lo[ d ] = double( pd.box_min( d ) ); hi[ d ] = double( pd.box_max( d ) ); }
        } else {
            for ( SI k = 0; k < n; ++k ) {
                const auto p = pd.point( k );
                for ( int d = 0; d < D; ++d ) { lo[ d ] = std::min( lo[ d ], double( p[ d ] ) ); hi[ d ] = std::max( hi[ d ], double( p[ d ] ) ); }
            }
        }
        double diam2 = 0;
        for ( int d = 0; d < D; ++d ) diam2 += ( hi[ d ] - lo[ d ] ) * ( hi[ d ] - lo[ d ] );
        s0 = 0.5 * std::sqrt( diam2 );
    }
    const double s_min = o.conv_min > 0 ? o.conv_min : conv.min_scale( s0 );
    std::vector<double> scales = ( ! ground && o.continuation == SolverOptions::ALWAYS && Convolved<Dist>::possible ) ? continuation_steps( s0, o.conv_ratio, s_min )
                                                                                                                   : std::vector<double>{ 0.0 };

    std::vector<double> a;
    std::vector<Facet> fa;
    s_current = scales[ 0 ];
    bal.dist = &conv.at( s_current );
    if constexpr ( sink ) {
        if ( ! given ) {                                 // the start by BALLS ( see the head of the file )
            double area = 1;
            if constexpr ( DECAYED_TYPE_OF( pd.box_min )::is_valid )
                for ( int d = 0; d < D; ++d ) area *= std::max( double( pd.box_max( d ) ) - double( pd.box_min( d ) ), 1e-300 );
            const double rho = bal.total_mass / area;
            std::vector<double> balls( nn, 0.0 );
            double mean = 0;
            for ( SI i = 0; i < n; ++i ) {
                // half the squared radius of the ball of mass `nu`: `nu / ( 2 pi rho )` in 2D, `( 3 nu / ( 4 pi rho ) )^( 2 / 3 ) / 2` in 3D
                if constexpr ( D == 2 ) balls[ off + i ] = nu[ off + i ] / ( 2 * M_PI * rho );
                else                    balls[ off + i ] = std::pow( 3 * nu[ off + i ] / ( 4 * M_PI * rho ), 2.0 / 3 ) / 2;
                mean += balls[ off + i ] / n;
            }
            // `t` from the balls ( 1 ) to equal radii ( 0 ), `shift` added to every radius^2 ( which leaves the diagram as it is )
            auto ball_start = [&]( double t, double shift ) {
                for ( SI i = 0; i < n; ++i ) w[ off + i ] = mean + t * ( balls[ off + i ] - mean ) + shift;
                as_unknowns( w, false );
                newton.measures_and_facets( w, a, fa );
            };
            // ( the smallest ratio cell mass / target, the exact duplicates left out )
            auto worst = [&]() { double r = 1e300; for ( SI i = 0; i < n; ++i ) if ( ! newton.agg.is_dup( off + i ) ) r = std::min( r, a[ off + i ] / nu[ off + i ] ); return r; };
            // a light seed in the ball of a heavy one has an EMPTY cell: the radii are then drawn towards their mean -- equal
            // radii make the Voronoi, every cell of which holds its seed. ( growing the emptied balls instead cascades: each one
            // grown empties its neighbors )
            double t = 1, best_t = 1, best = -1;
            for ( int k = 0; ; ++k, t *= 0.5 ) {
                if ( k == 6 ) t = 0;
                ball_start( t, 0 );
                const double r = worst();
                if ( r > best ) { best = r; best_t = t; }
                if ( r >= 0.1 || t == 0 ) break;
            }
            if ( best_t != t ) ball_start( best_t, 0 );
            // still an empty cell ( no density around its seed ): every ball grown by the same `radius^2`, until each meets the density
            for ( double shift = mean; ! ( worst() > 0 ) && shift < 1e300; shift *= 4 )
                ball_start( best_t, shift );
            start = START_BALLS;
        }
    }
    // RADIAL: a start RAISED so that the integrand weighs the targets -- the same constant added to every weight multiplies it by
    // `exp( c / ( 2 eps ) )` and leaves the cells as they are ( the ground keeps its weight: the gauge )
    auto raised = [&]( std::vector<double> &W, std::vector<double> &A, std::vector<Facet> &F ) {
        if constexpr ( radial ) {
            double sa = 0, sn = 0;
            for ( SI i = 0; i < n; ++i ) { sa += A[ off + i ]; sn += nu[ off + i ]; }
            if ( sa > 0 && sn > 0 && sa != sn ) {
                const double c = - 2 * double( pd.radial() ) * std::log( sa / sn );
                for ( SI i = 0; i < n; ++i ) W[ off + i ] += c;
                newton.measures_and_facets( W, A, F );
            }
        }
    };
    if ( ! ( sink && ! given ) ) {
        newton.measures_and_facets( w, a, fa );
        raised( w, a, fa );
    }
    const double nu_min = minimum( nu );
    // ( the smallest masses below leave the exact duplicates out: their cells are empty by construction )
    auto min_mass = [&]( const std::vector<double> &m ) { return newton.agg.floor_min( m ); };
    bool groups_on = false;
    if constexpr ( decltype( bal )::groups ) groups_on = bal.grp.active;
    // the squared spacing of the seeds, `( |box| / n )^( 2 / D )` ( the box of the domain, or of the cloud )
    auto spacing2 = [&]() {
        double vol = 1;
        if constexpr ( DECAYED_TYPE_OF( pd.box_min )::is_valid ) {
            for ( int d = 0; d < D; ++d ) vol *= std::max( double( pd.box_max( d ) ) - double( pd.box_min( d ) ), 1e-300 );
        } else {
            double lo[ D ], hi[ D ];
            for ( int d = 0; d < D; ++d ) { lo[ d ] = 1e300; hi[ d ] = -1e300; }
            for ( SI k = 0; k < n; ++k ) {
                const auto p = pd.point( k );
                for ( int d = 0; d < D; ++d ) { lo[ d ] = std::min( lo[ d ], double( p[ d ] ) ); hi[ d ] = std::max( hi[ d ], double( p[ d ] ) ); }
            }
            for ( int d = 0; d < D; ++d ) vol *= std::max( hi[ d ] - lo[ d ], 1e-300 );
        }
        return std::pow( vol / double( std::max<SI>( n, 1 ) ), 2.0 / D );
    };
    if ( ! sink && given && ! o.keep_start && ! groups_on && min_mass( a ) < 1e-3 * nu_min ) {   // a warm start that empties a cell: its repair ( `WarmRepair.h` )
        const double l2 = spacing2();
        std::vector<double> w1( w ), a1( a ), lo( nn ), hi( nn ), step( nn ), touched( nn );
        std::vector<Facet> fa1;
        for ( SI i = 0; i < nn; ++i )
            warm_repair_init( lo[ i ], hi[ i ], step[ i ], touched[ i ], l2, newton.agg.is_dup( i ) );
        SI nb_small = 0;
        for ( SI i = 0; i < nn; ++i ) nb_small += touched[ i ] >= 0 && a1[ i ] < WarmRepair::LO * nu[ i ];
        for ( int round = 0; round < WarmRepair::MAX_ROUNDS && WarmRepair::worth( nb_small, n ); ++round ) {
            bool moved = false;
            for ( SI i = 0; i < nn; ++i )
                moved |= warm_repair_cell( a1[ i ], nu[ i ], w1[ i ], lo[ i ], hi[ i ], step[ i ], touched[ i ], l2 );
            if ( ! moved ) break;
            newton.measures_and_facets( w1, a1, fa1 );
            if ( o.newton.trace ) {
                SI nb = 0;
                for ( SI i = 0; i < nn; ++i ) nb += a1[ i ] < WarmRepair::LO * nu[ i ];
                std::printf( "  warm repair, round %d: %lld cells under %.2g of their targets ( %lld at the start ), smallest mass %.3e\n", round,
                             ( long long ) nb, WarmRepair::LO, ( long long ) nb_small, min_mass( a1 ) );
            }
        }
        if ( min_mass( a1 ) > min_mass( a ) ) { w.swap( w1 ); a.swap( a1 ); fa.swap( fa1 ); }
        else newton.bal.set_weights( w );
    }
    if ( ! sink && given && ! o.keep_start && min_mass( a ) < 1e-3 * nu_min ) {      // a warm start still empty somewhere: the Voronoi, if it does better
        std::vector<double> w0( n, 0.0 ), a0;
        std::vector<Facet> fa0;
        newton.measures_and_facets( w0, a0, fa0 );
        raised( w0, a0, fa0 );
        if ( min_mass( a0 ) > min_mass( a ) ) { w.swap( w0 ); a.swap( a0 ); fa.swap( fa0 ); start = START_VORONOI; }
        else newton.bal.set_weights( w );
    }
    // SEEDS OUTSIDE THE SUPPORT ( outside the domain, in a hole, beyond the convex zone of the density ): the similarity packs the
    // cloud into a box inside the support ( `start_box_in`, the target's inscribed box, else the box of the domain ), where every cell
    // holds a neighbourhood of its seed, hence mass. Tried on an EMPTY cell, and on a cell under the threshold of AUTO when no blur
    // can bring it mass ( a distribution without `Convolved`, AUTO off ); kept when it does better: a larger smallest mass, or as
    // large with fewer cells under the threshold. Any domain: without a box, the inscribed box alone
    {
        constexpr bool has_box = DECAYED_TYPE_OF( pd.box_min )::is_valid;
        const SimilarityRule rule{ o.continuation_threshold * nu_min, ! ground && o.continuation == SolverOptions::AUTO && Convolved<Dist>::possible };
        const double small = rule.small;
        const bool boxed = has_box || double( start_box_in( 0 ) ) > 0;
        if ( boxed && ! sink && ! spreading && rule.tried( min_mass( a ) ) && ! ( given && o.keep_start ) ) {
            double lo[ D ], hi[ D ];
            if constexpr ( has_box )
                for ( int d = 0; d < D; ++d ) { lo[ d ] = double( pd.box_min( d ) ); hi[ d ] = double( pd.box_max( d ) ); }
            if ( double( start_box_in( 0 ) ) > 0 )       // the density is not positive on all the domain: its inscribed box
                for ( int d = 0; d < D; ++d ) { lo[ d ] = double( start_box_in( 1 + d ) ); hi[ d ] = double( start_box_in( 1 + D + d ) ); }
            std::vector<double> w1, a1;
            std::vector<Facet> fa1;
            similarity<D>( pd, lo, hi, w1 );
            as_unknowns( w1, false );
            newton.measures_and_facets( w1, a1, fa1 );
            raised( w1, a1, fa1 );
            auto nb_small = [&]( const std::vector<double> &m ) {
                SI r = 0;
                for ( PI i = 0; i < m.size(); ++i ) r += ! newton.agg.is_dup( i ) && m[ i ] < small;
                return r;
            };
            double m0 = min_mass( a ), m1 = min_mass( a1 );
            // ( a tie with a blur: the two starts judged on the WIDEST stage, where the continuation would start -- seeds outside
            //   the convex envelope of a mesh have no mass at any width from the Voronoi, and some from the similarity in it )
            if ( rule.wide_tie( m1, m0 ) ) {
                std::vector<double> aw;
                std::vector<Facet> fw;
                bal.dist = &conv.at( s0 );
                newton.measures_and_facets( w, aw, fw );
                m0 = min_mass( aw );
                newton.measures_and_facets( w1, aw, fw );
                m1 = min_mass( aw );
                bal.dist = &conv.at( s_current );
            }
            if ( SimilarityRule::kept( m1, m0, nb_small( a1 ), nb_small( a ) ) ) { w.swap( w1 ); a.swap( a1 ); fa.swap( fa1 ); start = START_SIMILARITY; }
            else newton.bal.set_weights( w );
        }
    }
    const double min_start_mass = min_mass( a );
    // AUTO: the density is missing where cells are -> the continuation, from the same start. It starts at the NARROWEST width
    // where every cell of the start has mass ( a bisection among `s_min 4^k` ), not at the widest one: a start that is almost
    // admissible ( the barycenters of a Lloyd step, next to a density carried by a surface ) needs little smoothing. And it goes
    // down ADAPTIVELY ( see the stages below )
    bool adaptive = false;
    const double admissible = o.continuation_threshold * nu_min;
    // ( and when the start passes but the plain Newton fails on it -- cells that keep a little mass at the start and lose it on the
    //   way, a density with deep valleys -- the continuation runs from the same start after it, see the stages below )
    const bool can_continue = ! ground && ! spreading && o.continuation == SolverOptions::AUTO && Convolved<Dist>::possible && scales.size() == 1;
    auto enter_continuation = [&]() {
        adaptive = true;
        std::vector<double> ladder = continuation_steps( s0, 4.0, s_min );     // ( decreasing, 0 last )
        ladder.pop_back();
        if ( ladder.empty() ) ladder.push_back( s0 );
        std::reverse( ladder.begin(), ladder.end() );                         // ( increasing: s_min ... s0 )
        auto mass_at = [&]( double s, std::vector<double> &W, std::vector<double> &A, std::vector<Facet> &F ) {
            bal.dist = &conv.at( s );
            newton.measures_and_facets( W, A, F );
            return min_mass( A );
        };
        // ( a warm start can empty a cell GEOMETRICALLY ( a power cell of no volume, without mass at any width ): measured on the
        //   widest width, where the density is positive everywhere, the Voronoi instead if it does better there. Without a warm start,
        //   the widest width is the last resort of the bisection, measured only if it is the one chosen )
        PI lo = 0, hi = ladder.size() - 1;
        std::vector<double> a_hi, a_try;
        std::vector<Facet> fa_hi, fa_try;
        if ( given && ! o.keep_start && mass_at( ladder[ hi ], w, a_hi, fa_hi ) < admissible ) {
            std::vector<double> w0( n, 0.0 ), a0;
            std::vector<Facet> fa0;
            if ( mass_at( ladder[ hi ], w0, a0, fa0 ) > min_mass( a_hi ) ) { w.swap( w0 ); a_hi.swap( a0 ); fa_hi.swap( fa0 ); start = START_VORONOI; }
        }
        while ( lo < hi ) {                              // ( the smallest index whose width is admissible )
            const PI mid = ( lo + hi ) / 2;
            if ( mass_at( ladder[ mid ], w, a_try, fa_try ) >= admissible ) { hi = mid; a_hi.swap( a_try ); fa_hi.swap( fa_try ); }
            else lo = mid + 1;
        }
        s_current = ladder[ hi ];
        if ( a_hi.empty() ) mass_at( s_current, w, a_hi, fa_hi );
        bal.dist = &conv.at( s_current );
        newton.bal.set_weights( w );
        a.swap( a_hi );
        fa.swap( fa_hi );
        scales.assign( { s_current } );
    };
    if ( can_continue && min_start_mass < admissible )
        enter_continuation();
    const std::vector<double> w_start = can_continue && ! adaptive ? w : std::vector<double>{};

    // ---- the stages
    // a trace is read WHILE the solve runs ( and above all when it hangs ): the C stdio of a pipe or a file is block-buffered, and
    // the lines would only come out at the end, if ever
    if ( o.newton.trace )
        std::setvbuf( stdout, nullptr, _IOLBF, 0 );
    NewtonStats total;
    double domain_mass = 0;
    auto target_of_stage = [&]() {
        // the target mass, at the scale of what the domain contains of THIS density
        std::vector<double> nu_s = nu;
        double nu_mass = 0;
        domain_mass = 0;
        for ( SI i = 0; i < nn; ++i ) { domain_mass += a[ i ]; nu_mass += nu[ i ]; }
        if ( ! ground && domain_mass > 0 && nu_mass > 0 && domain_mass != nu_mass )
            for ( SI i = 0; i < n; ++i ) nu_s[ i ] *= domain_mass / nu_mass;
        newton.nu = nu_s;
        newton.a = a;
        newton.fa = fa;
    };
    PI nb_stages = 0;
    double last_surprise = -1, last_t_surprise = 0;     // ( the surprise of the last stage's first step, `Newton.h` )
    bool far_stagnated = false;                         // ( the last stage stagnated far from the tolerance: `NewtonRules.h::far_stagnation` )
    // the counters of a stage ( a stage tried and abandoned costs as much as an accepted one )
    auto account = [&]() {
        nb_steps_before = nb_steps > 0 ? int( double( hist.rows( nb_steps - 1, int( H_STEP ) ) ) ) + 1 : 0;
        total.nb_iter += newton.st.nb_iter;
        total.nb_backtracks += newton.st.nb_backtracks;
        total.nb_cell_lim += newton.st.nb_cell_lim;
        total.nb_limit_rounds += newton.st.nb_limit_rounds;
        total.t_asm += newton.st.t_asm;
        total.t_lim += newton.st.t_lim;
        total.nb_polish += newton.st.nb_polish;
        if ( nb_stages == 0 ) { total.residual0 = newton.st.residual0; total.eps = newton.st.eps; total.it_switch = newton.st.it_switch; }
        total.status = newton.st.status;
        if ( newton.st.status == NewtonStats::SWITCH ) total.switch_why = newton.st.switch_why;
        total.residual = newton.st.residual;
        ++nb_stages;
        const bool ok = newton.st.status == NewtonStats::CONVERGED || newton.st.status == NewtonStats::STAGNATION;
        far_stagnated = newton.st.status == NewtonStats::STAGNATION &&
                        far_stagnation( newton.st.residual, newton.st.residual_rel, newton.o.tol_abs, newton.o.tol_rel );
        if ( o.newton.trace && far_stagnated )
            std::printf( "  stagnation far from the tolerance ( max|a-nu| %.3e, relative %.3e )\n", newton.st.residual, newton.st.residual_rel );
        last_surprise = newton.st.surprise;
        last_t_surprise = newton.st.t_surprise;
        newton.st = NewtonStats{};
        return ok;
    };
    // one stage: Newton at `s_current`, from `w`, whose measures at `s_current` are `a`, `fa`; what it leaves is in `newton`
    auto run_stage = [&]( int nb_planned ) {
        target_of_stage();
        newton.o.crush_residual = crush_of_stage( o.newton.crush_residual, nb_planned );   // ( off in a width continuation: `NewtonRules.h` )
        if ( o.newton.trace && nb_planned > 0 )
            std::printf( "  stage %d / %d : s = %.4e, domain mass %.6f, smallest mass %.3e\n",
                         int( nb_stages + 1 ), nb_planned, s_current, domain_mass, minimum( a ) );
        else if ( o.newton.trace )
            std::printf( "  stage %d ( adaptive ) : s = %.4e, domain mass %.6f, smallest mass %.3e\n",
                         int( nb_stages + 1 ), s_current, domain_mass, minimum( a ) );

        // the passes of the step along the direction, plugged into Newton when the step asks for them: the limits ( 2D, `Bounds2D` ),
        // the crossings of the floor ( any dimension, `BoundsForward`: SEARCH, OPTIMAL )
        using Bal = DECAYED_TYPE_OF( bal );
        const int step_kind = o.newton.step;
        LocalBounds ll;
        std::optional<BoundsForward<Bal>> fwd;
        if constexpr ( BoundsForward<Bal>::possible ) {
            if ( step_kind == NewtonOptions::SEARCH || step_kind == NewtonOptions::OPTIMAL ) {
                fwd.emplace( bal );
                ll.crossing = [&]( const std::vector<double> &W, const std::vector<double> &Dd, const std::vector<double> &A, const std::vector<double> &B,
                                   const std::vector<SI> *cells, double horizon, double eps, const Laplacian &L, SI &nb_cells ) {
                    return fwd->crossing( W, Dd, A, B, cells, horizon, eps, L, nb_cells );
                };
            }
        }
        if constexpr ( D == 2 && ! ground ) {
            Bounds2D<Bal> lim( bal );
            ll.alpha_min = [&]( const std::vector<double> &W, const std::vector<double> &Dd, const std::vector<SI> &bad_cells,
                                double horizon, double eps, const Laplacian &L, SI &nb_cells ) {
                bal.ensure_majorants();                  // ( the limits walk the tree at `w + alpha d`: the majorants of `w` plus those of `d` )
                return lim.alpha_min( W, Dd, bad_cells, horizon, eps, L, nb_cells );
            };
            newton.bounds = step_kind == NewtonOptions::LIMITS || ll.crossing ? &ll : nullptr;
            newton.solves( w, true );
        } else {
            newton.bounds = ll.crossing ? &ll : nullptr;
            newton.solves( w, true );
        }
        newton.bounds = nullptr;
        return account();
    };
    // ... or the Newton of two densities, in one stage
    auto run_spread = [&]() {
        target_of_stage();
        if constexpr ( can_spread ) {
            SpreadOptions so = o.spread;
            so.from_environment();
            SpreadNewton<DECAYED_TYPE_OF( bal ),DECAYED_TYPE_OF( conv )> two{ newton, conv, so, s_current };
            two.solves( w );
        }
        s_current = 0;
        return account();
    };
    auto accept = [&]() { w = newton.w; a = newton.a; fa = newton.fa; };

    // ---- THE SURPRISE ( `Newton.h`, `surprise` ): the first step of the plain Newton missed the linear model and stayed short --
    // the kinks of the density ( the pixel edges of an image ) that the cells cross on their way. A stage on the density
    // SMOOTHED at the scale of that way, then the density again, the surprise watched at each return ( see the head of the file )
    const bool can_surprise = can_continue && o.surprise > 0 && ! groups_on && n > 1;
    // the width of the THINNEST cells of the current diagram ( `newton.a`, `newton.fa` ), a posteriori: `2 D a_i / sum_j m_ij`,
    // `m_ij = 2 c_ij | p_i - p_j |` the masses of its facets ( the side of a cube, whatever the density ), its 1 % quantile
    // ( a single crushed cell does not decide ). The faces on the border of the domain are not facets: these cells come out
    // wider, which a low quantile does not see
    auto thin_width = [&]() {
        std::vector<double> pos( PI( nn * D ), 0.0 ), per( nn, 0.0 );
        for ( SI k = 0; k < n; ++k ) {
            const auto p = pd.point( k );
            for ( int d = 0; d < D; ++d ) pos[ PI( ( off + pd.user_id( k ) ) * D + d ) ] = double( p[ d ] );
        }
        for ( const Facet &f : newton.fa ) {
            if ( f.i < off || f.j < off ) continue;
            double l2 = 0;
            for ( int d = 0; d < D; ++d ) { const double e = pos[ PI( f.i * D + d ) ] - pos[ PI( f.j * D + d ) ]; l2 += e * e; }
            per[ f.i ] += 2 * f.c * std::sqrt( l2 );          // ( each cell lists its own facets: `( i, j )` and `( j, i )` )
        }
        std::vector<double> wid;
        for ( SI i = off; i < nn; ++i )
            if ( newton.a[ i ] > 0 && per[ i ] > 0 && ! newton.agg.is_dup( i ) )
                wid.push_back( 2 * D * newton.a[ i ] / per[ i ] );
        if ( wid.empty() ) return std::sqrt( spacing2() );
        const auto q = wid.begin() + std::ptrdiff_t( 0.01 * double( wid.size() - 1 ) );
        std::nth_element( wid.begin(), q, wid.end() );
        return *q;
    };
    // the typical way of the cells over the full step `d`: the displacement of each facet `| d_i - d_j | / ( 2 | p_i - p_j | )`,
    // their root mean square weighted by the mass of the facet ( `c_ij | p_i - p_j |` )
    auto displacement = [&]() {
        std::vector<double> pos( PI( nn * D ), 0.0 );
        for ( SI k = 0; k < n; ++k ) {
            const auto p = pd.point( k );
            for ( int d = 0; d < D; ++d ) pos[ PI( ( off + pd.user_id( k ) ) * D + d ) ] = double( p[ d ] );
        }
        double num = 0, den = 0;
        for ( const Facet &f : newton.fa ) {
            if ( f.i < off || f.j < off ) continue;
            double l2 = 0;
            for ( int d = 0; d < D; ++d ) { const double e = pos[ PI( f.i * D + d ) ] - pos[ PI( f.j * D + d ) ]; l2 += e * e; }
            const double l = std::sqrt( l2 );
            if ( ! ( l > 0 ) ) continue;
            const double dis = std::fabs( newton.d[ f.i ] - newton.d[ f.j ] ) / ( 2 * l );
            num += f.c * l * dis * dis;
            den += f.c * l;
        }
        return den > 0 ? std::sqrt( num / den ) : 0.0;
    };
    // the stages: an image ( `at( s, eps )` ) follows `R_eps B_s`: blurred and P1 ( `eps = p / 2` ) if the way is longer than a
    // pixel, then the ramps tightening towards the jumps; another distribution its blur `s` alone, kept above its own scale
    // ( under it, `at` smooths nothing )
    // ( not under a radial integrand nor with a sink: their pieces take a constant density only, `integration/RadialExp.h`, `InBall.h` )
    constexpr bool ramps = requires { conv.at( 0.0, 0.0 ); } && ! radial && ! sink;
    auto run_surprised = [&]() {
        const NewtonOptions plain = newton.o;
        double s_prev = 1e300, e_prev = 1e300;
        for ( int round = 0; round < SurpriseRule::MAX_ROUNDS; ++round ) {
            const double dis = displacement();
            const double h = thin_width();
            double s = 0, e = 0;
            if constexpr ( ramps ) {
                const double p = conv.pixel();
                if ( round == 0 && o.surprise_width * dis >= p ) { s = o.surprise_width * dis; e = p / 2; }
                else e = std::min( { p / 2, o.surprise_width * dis, e_prev / 2 } );
                if ( s == 0 && e < h / 4 ) break;               // ( under the width of the thinnest cells, a ramp is not seen )
            } else {
                s = std::max( std::min( o.surprise_width * dis, s_prev / 2 ), o.conv_ratio * s_min );
                if ( ! ( s < s_prev ) || ! ( s > 0 ) ) break;
            }
            if ( o.newton.trace )
                std::printf( "  surprise %.3e at step %.3e: smoothed stage, displacement %.3e, thinnest cells %.3e, s = %.4e, ramp %.4e\n",
                             last_surprise, last_t_surprise, dis, h, s, e );
            // the smoothed stage, solved loosely: the next one restarts from it
            s_current = s;
            const double t_smooth = now();
            if constexpr ( ramps ) bal.dist = &conv.at( s, e );
            else                   bal.dist = &conv.at( s );
            const double t_meas = now();
            newton.measures_and_facets( w, a, fa );
            if ( o.newton.trace )
                std::printf( "  ( smoothed density built in %.3f s, measured in %.3f s )\n", t_meas - t_smooth, now() - t_meas );
            newton.o = plain;
            newton.o.surprise = 0;
            newton.o.tol_abs = SurpriseRule::ATOL * plain.tol_abs;   // ( and never tighter than half the final tolerance )
            newton.o.tol_rel = std::max( plain.tol_rel, o.surprise_rtol );
            const bool ok = run_stage( 0 );
            newton.o = plain;
            if ( total.status == NewtonStats::SWITCH ) { accept(); return false; }   // ( MIXED: the double kernel takes it from here )
            if ( ! ok ) break;
            accept();
            // the density itself, the surprise watched
            s_current = 0;
            bal.dist = &conv.at( 0 );
            newton.measures_and_facets( w, a, fa );
            newton.o.surprise = o.surprise;
            const bool done = run_stage( 0 );
            newton.o = plain;
            if ( total.status != NewtonStats::SURPRISED ) { accept(); return done; }
            s_prev = s > 0 ? s : s_prev;
            e_prev = e;
        }
        // ( no smoothing helps: the plain Newton, from where we are )
        newton.o = plain;
        s_current = 0;
        bal.dist = &conv.at( 0 );
        newton.measures_and_facets( w, a, fa );
        const bool done = run_stage( 0 );
        accept();
        return done;
    };

    auto run_adaptive = [&]() {
        if ( run_stage( 0 ) ) {
            // ADAPTIVE: after each solved width `s`, the density itself ( `0` ) if the solved weights are admissible for it, otherwise
            // `s / r`, `r` taken from the last width that worked and squared after two successes in a row ( at most 16 ), its square
            // root after a failure ( at least `conv_ratio` ), and never under `s_min` ( a try costs a sweep of the smoothed density ).
            // At `r = conv_ratio`, the step of the fixed ladder, a width is tried as long as no cell is empty: the threshold only
            // spares the wider steps a Newton that would fail, and the descent is never worse than the ladder. A width is tried only if the solved weights leave no cell
            // under the threshold there, and abandoned ( back to the solved weights ) if Newton does not converge on it
            accept();
            double r = 16;
            int nb_ok = 0;
            auto try_width = [&]( double s, bool forced ) {
                std::vector<double> a1;
                std::vector<Facet> fa1;
                bal.dist = &conv.at( s );
                newton.measures_and_facets( w, a1, fa1 );
                if ( forced ? ! ( min_mass( a1 ) > 0 ) : min_mass( a1 ) < admissible ) {
                    if ( o.newton.trace ) std::printf( "  ( s = %.4e: a cell under the threshold, %.3e )\n", s, min_mass( a1 ) );
                    return false;
                }
                const double s_prev = s_current;
                s_current = s;
                a.swap( a1 );
                fa.swap( fa1 );
                if ( run_stage( 0 ) || total.status == NewtonStats::SWITCH ) { accept(); return true; }   // ( MIXED: the double kernel from here )
                if ( o.newton.trace ) std::printf( "  ( s = %.4e: abandoned )\n", s );
                s_current = s_prev;                         // ( abandoned: the solved weights and their measures again )
                a.swap( a1 );
                fa.swap( fa1 );
                return false;
            };
            while ( s_current > 0 && total.status != NewtonStats::SWITCH ) {
                // ( from `s_min`, the narrowest width, the density itself is tried even with cells under the threshold, as long as none is
                //   empty: this is the last stage of the fixed ladder, and Newton passes it -- the layers of cells along M that wider
                //   widths leave have all crossed it by then )
                if ( try_width( 0, s_current <= s_min * ( 1 + 1e-12 ) ) )
                    break;
                if ( total.status == NewtonStats::SWITCH ) break;
                bool moved = false;
                while ( ! moved ) {
                    const double s = std::max( s_current / r, s_min );
                    if ( s < s_current * ( 1 - 1e-12 ) && try_width( s, r <= o.conv_ratio * ( 1 + 1e-12 ) ) ) {
                        moved = true;
                        if ( ++nb_ok >= 2 ) { r = std::min( r * r, 16.0 ); nb_ok = 0; }
                        break;
                    }
                    nb_ok = 0;
                    if ( r <= o.conv_ratio * ( 1 + 1e-12 ) ) break;
                    r = std::max( std::sqrt( r ), o.conv_ratio );
                }
                if ( ! moved ) {                            // ( no narrower width works: the solve stops at `s_current`, not on the density )
                    bal.dist = &conv.at( s_current );
                    newton.bal.set_weights( w );
                    total.status = decltype( total.status )( S_FAILURE );
                    break;
                }
            }
        } else
            accept();
    };
    if ( spreading ) {
        run_spread();
        accept();
    } else if ( ! adaptive ) {
        // the given widths, one after the other
        bool ok = true;
        for ( PI step = 0; step < scales.size(); ++step ) {
            s_current = scales[ step ];
            if ( step > 0 ) {                           // the next density: the measures of the start have to be redone
                bal.dist = &conv.at( s_current );
                newton.measures_and_facets( w, a, fa );
            }
            if ( can_surprise ) newton.o.surprise = o.surprise;
            ok = run_stage( int( scales.size() ) );
            newton.o.surprise = 0;
            accept();
            if ( total.status == NewtonStats::SWITCH )   // ( MIXED: the double kernel takes it from here, `solve_mixed` )
                break;
            if ( total.status == NewtonStats::SURPRISED )
                ok = run_surprised();
            if ( total.status == NewtonStats::LINEAR_FAILURE )
                break;
        }
        // AUTO, the plain Newton failed -- or STAGNATED FAR from the tolerance ( `NewtonRules.h::far_stagnation`: stuck early, not at the
        // floor of the doubles ): the continuation, from the same start
        if ( ( ! ok || far_stagnated ) && can_continue && total.status != NewtonStats::SWITCH ) {
            if ( o.newton.trace ) std::printf( "  the plain Newton did not converge: width continuation from the start\n" );
            // ( a stagnated plain Newton is kept if the continuation does no better: it is on the density itself )
            const bool keep_plain = ok;
            std::vector<double> w_plain, a_plain;
            std::vector<Facet> fa_plain;
            const NewtonStats st_plain = total;
            if ( keep_plain ) { w_plain = w; a_plain = a; fa_plain = fa; }
            w = w_start;
            enter_continuation();
            run_adaptive();
            if ( keep_plain && total.status != NewtonStats::CONVERGED && total.status != NewtonStats::SWITCH &&
                 ( s_current > 0 || ! ( total.residual < st_plain.residual ) ) ) {
                if ( o.newton.trace ) std::printf( "  ( the continuation does no better: the stagnated plain Newton is kept )\n" );
                w.swap( w_plain );
                a.swap( a_plain );
                fa.swap( fa_plain );
                s_current = 0;
                bal.dist = &conv.at( 0 );
                newton.bal.set_weights( w );
                total.status = st_plain.status;
                total.residual = st_plain.residual;
            }
        }
    } else
        run_adaptive();
    scales.resize( nb_stages );                         // ( for the stats: the stages actually run )

    // MIXED, the float kernel: whatever it reached goes to the double kernel ( `solve_mixed` ), which writes every output -- a float
    // solve that converged is checked by a diagram in double, and its moments are the double kernel's
    if ( mx && ! mx->second ) {
        std::vector<double> w_out = w;
        if ( newton.anchor != 0 )
            for ( double &x : w_out ) x -= w[ 0 ];
        if constexpr ( decltype( bal )::groups )
            bal.grp.weights_of( w, w_out );
        mx->w.assign( w_out.begin() + off, w_out.begin() + off + n );
        mx->status = total.status;
        mx->why = total.switch_why;
        mx->nb_iter = total.nb_iter;
        mx->nb_backtracks = total.nb_backtracks;
        mx->nb_diag = bal.nb_diag;
        mx->nb_limit_rounds = total.nb_limit_rounds;
        mx->nb_cell_lim = total.nb_cell_lim;
        mx->nb_steps = int( nb_steps );
        mx->it_switch = total.it_switch;
        mx->t_majorant = bal.t_majorant;
        mx->t_diag = bal.t_diag;
        mx->t_asm = total.t_asm;
        mx->t_lin = lin->st.total();
        mx->t_lim = total.t_lim;
        mx->residual0 = total.residual0;
        mx->min_start_mass = min_start_mass;
        mx->start = start;
        mx->t_total = now() - t_begin;
        return;
    }
    hist.nb_steps.set( nb_steps );

    // THE FULL PROBLEM'S RESIDUAL, and the status when only the aggregated problem passed the test
    double full = total.residual, full_rel = 0;
    if ( newton.agg.any() ) {
        newton.agg.full_residual( a, newton.nu, full, full_rel );
        if ( total.status == NewtonStats::CONVERGED && ! newton.agg.converged( full, full_rel ) )
            total.status = S_CONVERGED_AGGREGATED;
    }
    std::vector<SI> group_reps;                          // ( with groups: the smallest seed of each one's root aggregate )
    if constexpr ( decltype( bal )::groups )
        if ( bal.grp.active ) group_reps = bal.grp.root_of;
    for ( SI i = 0; i < n; ++i ) {
        const SI j = off + i;
        SI r = newton.agg.any() && newton.agg.cluster_of[ j ] >= 0 ? newton.agg.cl_members[ newton.agg.cl_begin[ newton.agg.cluster_of[ j ] ] ] : j;
        if ( ! group_reps.empty() ) r = group_reps[ j ];
        clusters( i ) = r >= off ? r - off : i;
    }

    // the weights seed by seed ( with groups: `groups.py`'s weights; the precise virtual weights are in the diagram's views )
    std::vector<double> w_out = w;
    if ( newton.anchor != 0 )                            // ( Newton's gauge was its anchor's, `Newton::anchor`: seed 0's again )
        for ( double &x : w_out ) x -= w[ 0 ];
    if constexpr ( decltype( bal )::groups )
        bal.grp.weights_of( w, w_out );
    for ( SI i = 0; i < n; ++i )
        weights( i ) = w_out[ off + i ];

    // the moments sweep below is not a RESIDUAL EVALUATION: the diagram count
    // the caller reads must remain that of the descent, otherwise two versions of the code
    // can no longer be compared
    const int nb_diag_descent = bal.nb_diag;

    // ---- THE MOMENTS, on the TRUE density and at the fitted weights
    // One more sweep, and that is all that the transport cost, the barycenters and the cell
    // masses require: Python no longer has to rebuild a diagram to get them. On `conv.at(
    // 0 )` explicitly -- a solve that stopped midway through the continuation would otherwise leave
    // moments of a CONVOLVED density, which are not the ones that were asked for.
    // the MASS of a cell is the one Newton measured -- not that of the moments sweep,
    // which uses quadrature where the measure has a closed form ( see `Sweep::moments` ).
    for ( SI i = 0; i < n; ++i )
        masses( i ) = a[ off + i ];
    {
        bal.dist = &conv.at( 0 );
        bal.set_weights( w );
        std::vector<double> bc;
        double c = 0;
        bal.moments( bc, c );
        for ( SI i = 0; i < n; ++i )
            for ( int d = 0; d < D; ++d )
                bary( i, d ) = bc[ size_t( i ) * D + d ];
        cost = c;
    }

    auto put = [&]( int i, double v ) { stats( i ) = v; };
    const MixedHandOver f0{};                            // ( MIXED, the double kernel: the float kernel's counters added )
    const MixedHandOver &f = mx && mx->second ? *mx : f0;
    put( STATUS, double( total.status ) );
    put( RESIDUAL, total.residual );
    put( RESIDUAL0, f.second ? f.residual0 : total.residual0 );
    put( NB_ITER, double( total.nb_iter + f.nb_iter ) );
    put( NB_DIAG, double( nb_diag_descent + f.nb_diag ) );
    put( NB_BACKTRACKS, double( total.nb_backtracks + f.nb_backtracks ) );
    put( T_MAJORANT, bal.t_majorant + f.t_majorant );
    put( T_DIAG, bal.t_diag + f.t_diag );
    put( T_ASM, total.t_asm + f.t_asm );
    put( T_LIN, lin->st.total() + f.t_lin );
    put( T_LIM, total.t_lim + f.t_lim );
    put( EPS, total.eps );
    put( DOMAIN_MASS, domain_mass );
    put( NB_OVERFLOWED, double( bal.nb_overflowed ) );
    put( NB_CELL_LIM, double( total.nb_cell_lim + f.nb_cell_lim ) );
    put( NB_LIMIT_ROUNDS, double( total.nb_limit_rounds + f.nb_limit_rounds ) );
    put( LIN_NB_HIERARCHIES, double( lin->st.nb_hierarchies ) );
    put( LIN_NB_ITER, double( lin->st.nb_iter ) );
    put( LIN_WORST, lin->st.worst );
    put( START, double( f.second ? f.start : start ) );
    put( T_TOTAL, now() - t_begin + f.t_total );
    put( NB_CONTINUATION_STEPS, double( scales.size() ) );
    put( MIN_START_MASS, f.second ? f.min_start_mass : min_start_mass );
    put( IT_SWITCH, double( f.second && f.it_switch >= 0 ? f.it_switch : total.it_switch >= 0 ? total.it_switch + f.nb_iter : -1 ) );
    put( IT_DOUBLE, double( f.nb_iter ) );               // ( the iteration where a mixed solve went to the double kernel; 0: one kernel )
    put( SCRATCH_BYTES, 0 );                             // ( the card's pool only )
    put( NB_CLUSTERS, double( newton.agg.nb_clusters() ) );
    put( NB_AGGREGATED, double( newton.agg.nb_aggregated() ) );
    put( NB_DUPLICATES, double( newton.agg.dups.size() ) );
    if constexpr ( decltype( bal )::groups ) {          // ( the tree of aggregates: its roots, their seeds, the duplicates )
        if ( bal.grp.active ) {
            double r, mm, dd;
            bal.grp.counts( r, mm, dd );
            put( NB_CLUSTERS, r ); put( NB_AGGREGATED, mm ); put( NB_DUPLICATES, dd );
        }
    }
    put( RESIDUAL_FULL, full );
    put( NB_POLISH, double( total.nb_polish ) );
}

/// MIXED PRECISION ( `precision = "mixed"`, the card's `gpu/Newton2D.cuh` alike ): the FLOAT kernel ( `solve<float>` on `dom_f` ) until
/// `NewtonRules.h::MixedRule` hands over, then the DOUBLE one ( `solve<double>` on `dom_d` ) from the weights it reached -- a start of
/// its own ( its smallest cells, its anchor, a full first step; the continuation if the float weights leave a cell under its threshold
/// in double ) with the iterations left. The outputs are the double kernel's, the counters both kernels' ( `it_double`: the float
/// kernel's iterations ).
void solve_mixed( const CpuQueue &queue, auto &pd, const auto &pd_in, const auto &dom_f, const auto &dom_d, const auto &dist, const auto &nu_in,
                  const auto &w0_in, const auto &dups_in, const auto &start_box_in, const SolverOptions &o, auto &&weights, auto &&hist, auto &&stats,
                  auto &&masses, auto &&bary, auto &&cost, auto &&clusters ) {
    MixedHandOver mx;
    solve<float>( queue, pd, pd_in, dom_f, dist, nu_in, w0_in, dups_in, start_box_in, o, weights, hist, stats, masses, bary, cost, clusters, &mx );
    if ( o.newton.trace )
        std::printf( "  kernel float -> double after %d iterations ( %s )\n", mx.nb_iter, mx.why ? mx.why : NewtonStats::text( mx.status ) );
    SolverOptions od = o;
    od.newton.maxit = std::max( 1, o.newton.maxit - mx.nb_iter );
    mx.second = true;
    solve<double>( queue, pd, pd_in, dom_d, dist, nu_in, HostWeights{ mx.w.data() }, dups_in, start_box_in, od, weights, hist, stats, masses, bary, cost,
                   clusters, &mx );
}

} // namespace sdotplan
} // namespace sdot
