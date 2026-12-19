#pragma once

// =====================================================================================
// NEWTON WITH TWO DENSITIES ( `Tuning( spread_matrix = True )` ), for the targets that the usual Newton and its width continuation
// hardly solve: mass on pixels, lines, narrow bumps, nothing elsewhere.
//
//     M( sigma ) d = nu - a( w ),        w <- w + t d
//
//   - the RIGHT-HAND SIDE has the masses `a` of the exact target: there is one problem, not a ladder of them;
//   - the MATRIX has a density blurred by `sigma` plus a floor: positive everywhere, it sees the mass that a cell will meet on its
//     way. Any such matrix gives an ascent direction of the dual `Phi` ( concave, `grad Phi = nu - a` );
//   - the WIDTH follows the way left ( `WidthRule` ), hence goes to nothing: the last iterations are the ones of Newton;
//   - the STEP is judged on the slope of `Phi` along `d` ( `SlopeSearch` ), not on the masses: a cell may go empty. Its weight is then
//     raised until it touches the target again ( `EmptyCells.h` ), and its Voronoi neighbours guide it ( `SpreadMatrix.h` ).
//
// An iteration costs a sweep of the spread density ( the matrix ) and one sweep of the exact one per step tried.
// =====================================================================================

#include "../Newton.h"
#include "SpreadMatrix.h"
#include "EmptyCells.h"
#include "Dump.h"

namespace sdot {
namespace sdotplan {

/// works on the state of `newton` ( weights, masses, direction, counters, stopping criterion ), which the caller reads as after `Newton::solves`.
/// `Density`: `exact()`, `spread( sigma, floor )`, `uniform()`, `support()`, `side()` ( `convolved/Image.h` )
template<class Bal,class Density>
struct SpreadNewton {
    Newton<Bal>         &newton;
    Density             &density;
    const SpreadOptions &o;
    double              &sigma;                          ///< the current width ( read by the history )
    SpreadMatrix         matrix;
    EmptyCells           lost;                           ///< the cells with no geometry any more
    Blocking             blocking;                       ///< the cells that empty again and again ( `SpreadOptions::block_grow` )
    std::vector<char>    emptied;                        ///< by the last step
    std::vector<double>  b, w_try, a_try, floor_mass, judged_at_0, judged_try;

    /// from the weights `w`; `true` if the criterion is reached
    bool solves( const std::vector<double> &w ) {
        NewtonStats &st = newton.st;
        prepare( w );
        WidthRule rule{ o.start * density.side(), o.forget };
        for ( int it = 0; ; ++it ) {
            const bool done = converged();
            if ( it == 0 ) st.residual0 = st.residual;
            if ( done ) return ends( NewtonStats::CONVERGED );
            if ( it == newton.o.maxit ) return ends( NewtonStats::MAX_ITERATIONS );
            ++st.nb_iter;

            sigma = rule.width();
            if ( ! direction() ) return ends( NewtonStats::LINEAR_FAILURE );
            rule.asked( matrix.displacement( newton.d, o.way ) );
            const double g0 = slope( newton.a );
            if ( ! ( g0 > 0 ) ) return ends( NewtonStats::STAGNATION );
            const SlopeSearch s = search( g0 );
            trace( it, s );
            spread_dump( it, s.step(), sigma, newton.w, newton.d, newton.a, a_try, matrix.fill, matrix.need, lost.empty, matrix.pos );
            if ( ! ( s.step() > 0 ) ) return ends( NewtonStats::STAGNATION );
            note_emptied();
            newton.w.swap( w_try );
            newton.a.swap( a_try );
            if ( newton.o.after_step ) newton.o.after_step( it + 1, s.step(), s.nb_trials );
        }
    }

private:
    Bal &bal() { return newton.bal; }

    void measure( const auto &dist, const std::vector<double> &w, std::vector<double> &a, std::vector<Facet> *walls ) {
        bal().dist = &dist;
        bal().set_weights( w );
        bal().measures( a, walls );
    }

    void prepare( const std::vector<double> &w ) {
        const auto &pd = bal().pd;
        constexpr int D = Bal::D;
        matrix.dim = D;
        matrix.pos.resize( PI( pd.nb_seeds() * D ) );
        for ( SI k = 0; k < pd.nb_seeds(); ++k ) {
            const auto p = pd.point( k );
            for ( int c = 0; c < D; ++c ) matrix.pos[ PI( pd.user_id( k ) * D + c ) ] = double( p[ c ] );
        }
        lost.support = density.support();
        lost.by_capacity = o.raise_mode == 1;
        measure( density.uniform(), std::vector<double>( w.size(), 0.0 ), a_try, &matrix.voronoi );
        newton.w = w;
        measure( target(), newton.w, newton.a, nullptr );
        if ( newton.o.after_step ) newton.o.after_step( 0, 0, 1 );
    }

    bool converged() {
        double worst = 0, worst_rel = 0;
        for ( PI i = 0; i < newton.nu.size(); ++i ) {
            const double e = std::fabs( newton.nu[ i ] - newton.a[ i ] );
            worst = std::max( worst, e );
            worst_rel = std::max( worst_rel, e / newton.nu[ i ] );
        }
        newton.st.residual = worst;
        newton.st.residual_rel = worst_rel;
        return worst <= newton.o.tol_abs || ( newton.o.tol_rel > 0 && worst_rel <= newton.o.tol_rel );
    }

    /// `newton.d`, from the matrix at the width `sigma`
    bool direction() {
        const std::vector<double> &nu = newton.nu;
        const auto &wide = density.spread( sigma, o.floor, o.at_least_exact );
        measure( wide, newton.w, matrix.fill, &matrix.walls );
        if ( lost.raise( bal().queue, bal().nt, matrix.walls, matrix.pos, newton.w, newton.nu ) > 0 ) {
            // ( a raised cell touches the support at one point, but may spread where there is nothing: new walls. Its exact mass is still
            //   next to nothing: `newton.a` is not measured again )
            measure( wide, newton.w, matrix.fill, &matrix.walls );
        }
        if ( o.block_grow > 0 ) {
            emptied.resize( nu.size(), 0 );
            if ( o.block_raised ) for ( SI i : lost.empty ) emptied[ i ] = 1;
            blocking.emptied( emptied, o.block_grow, o.block_decay, o.block_max );
        }
        const double t0 = now();
        matrix.assemble( nu, o, lost.empty, blocking.strength, newton.lin.wants_rank( SI( nu.size() ) ) ? &bal().rank_of : nullptr );
        newton.st.t_asm += now() - t0;
        b.resize( nu.size() );
        for ( PI i = 0; i < nu.size(); ++i ) b[ i ] = nu[ i ] - newton.a[ i ];
        newton.project_on_range( b, &nu );
        return newton.lin.solves( matrix.L, b, newton.d );
    }

    /// the slope of the dual along `newton.d`, where the masses are `a`
    double slope( const std::vector<double> &a ) const {
        double s = 0;
        for ( PI i = 0; i < a.size(); ++i ) s += ( newton.nu[ i ] - a[ i ] ) * newton.d[ i ];
        return s;
    }

    /// the step along `newton.d`; the weights and the masses there are in `w_try`, `a_try`
    SlopeSearch search( double g0 ) {
        SlopeSearch s{ g0, o.slope_tol };
        set_floor();
        double measured;
        for ( bool over = false; ! over; ) {
            measure_at( measured = s.next() );
            const double crossing = floor_crossing( measured );
            over = crossing < measured ? s.refused( crossing ) : s.tried( slope( a_try ) );
        }
        newton.st.nb_backtracks += s.nb_trials - 1;
        if ( s.step() != measured ) measure_at( s.step() );
        return s;
    }

    /// `SpreadOptions::keep`: what each cell must keep ( 0 for those that hold nothing )
    void set_floor() {
        floor_mass.assign( newton.a.size(), 0.0 );
        if ( ! ( o.keep > 0 ) ) return;
        if ( o.keep_floor > 0 ) {
            measure( density.floored( o.keep_floor ), newton.w, judged_at_0, nullptr );
            for ( PI i = 0; i < floor_mass.size(); ++i ) floor_mass[ i ] = o.keep * std::min( judged_at_0[ i ], newton.nu[ i ] );
            return;
        }
        for ( PI i = 0; i < floor_mass.size(); ++i ) floor_mass[ i ] = o.keep * std::min( newton.a[ i ], newton.nu[ i ] );
    }

    /// the step where the first cell crosses its floor, guessed linearly from its masses at 0 and `t` ( > t: none crosses )
    double floor_crossing( double t ) const {
        const bool floored = o.keep_floor > 0;
        const std::vector<double> &at_0 = floored ? judged_at_0 : newton.a, &at_t = floored ? judged_try : a_try;
        double res = 2 * t;
        PI worst = 0, nb_under = 0;
        for ( PI i = 0; i < floor_mass.size(); ++i )
            if ( floor_mass[ i ] > 0 && at_t[ i ] < floor_mass[ i ] ) {
                ++nb_under;
                const double c = t * ( at_0[ i ] - floor_mass[ i ] ) / ( at_0[ i ] - at_t[ i ] );
                if ( c < res ) { res = c; worst = i; }
            }
        if ( nb_under && std::getenv( "SDOT_SPREAD_FLOOR_TRACE" ) )   // EXPERIMENT
            std::printf( "      t %.2e: %d cells under the floor; first %d: judged %.2e -> %.2e, a %.2e -> %.2e, nu %.2e, d %.2e\n", t, int( nb_under ), int( worst ),
                         at_0[ worst ], at_t[ worst ], newton.a[ worst ], a_try[ worst ], newton.nu[ worst ], newton.d[ worst ] );
        return res;
    }

    /// the cells that the step `newton.a -> a_try` emptied ( under a tenth of what they held and of their target )
    void note_emptied() {
        if ( ! ( o.block_grow > 0 ) ) return;
        emptied.assign( newton.a.size(), 0 );
        for ( PI i = 0; i < emptied.size(); ++i )
            emptied[ i ] = newton.a[ i ] > 0 && a_try[ i ] < 0.1 * std::min( newton.a[ i ], newton.nu[ i ] );
    }

    void measure_at( double t ) {
        w_try.resize( newton.w.size() );
        for ( PI i = 0; i < w_try.size(); ++i ) w_try[ i ] = newton.w[ i ] + t * newton.d[ i ];
        measure( target(), w_try, a_try, nullptr );
        if ( o.keep > 0 && o.keep_floor > 0 ) measure( density.floored( o.keep_floor ), w_try, judged_try, nullptr );
    }

    /// the density of the right-hand side and of the steps: the exact one ( EXPERIMENT: with ramps, `SpreadOptions::ramp` )
    const auto &target() { return o.ramp > 0 ? density.ramped( o.ramp * density.pixel() ) : density.exact(); }

    void trace( int it, const SlopeSearch &s ) const {
        if ( newton.o.trace )
            std::printf( "    it %2d  width %.3e  max|a-nu| %.3e  relative %.3e  raised %d  blocked %d  held walls %.1f %%  step %.2e  ( %d tried )\n", it, sigma, newton.st.residual,
                         newton.st.residual_rel, int( lost.empty.size() ), int( std::count_if( blocking.strength.begin(), blocking.strength.end(), []( double v ) { return v > 0; } ) ), 100.0 * double( matrix.held.size() ) / double( std::max<PI>( matrix.voronoi.size(), 1 ) ), s.step(), s.nb_trials );
    }

    bool ends( int status ) {
        if ( o.ramp > 0 ) measure( density.exact(), newton.w, newton.a, nullptr );   // ( the masses of the true target, not the ramped one )
        bal().dist = &density.exact();
        bal().set_weights( newton.w );
        newton.st.status = status;
        return status == NewtonStats::CONVERGED;
    }
};

} // namespace sdotplan
} // namespace sdot
