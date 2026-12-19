#pragma once

// THE RULES OF `SpreadNewton.h`: how wide the density of the matrix is, which cells are held by the Voronoi graph, and how far to
// go along a direction. Decisions only, on numbers the solver has already reduced. The measures behind each value are in
// `experiments/spread_matrix/`.

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace sdot {
namespace sdotplan {

struct SpreadOptions {
    bool   on            = false;
    double start         = 0.25;   ///< the first width, and the largest one ( in sides of the image )
    double forget        = 0.5;    ///< what a past displacement keeps of its weight at each iteration
    double floor         = 1e-2;   ///< added to the density of the matrix ( in mean densities )
    double crushed_under = 0.3;    ///< a cell with less than this part of its target in the SPREAD density is held by its Voronoi neighbours
    double slope_tol     = 0.5;    ///< the step is taken when the slope of the dual has lost this part ( the exact optimum does worse )
    /// how the way asked by a direction is read off the walls ( `SpreadMatrix::displacement` ): WALLS, their mean weighted by the
    /// coefficients ( the cells already in place weigh most ); CELLS, each cell's farthest wall, every cell the same weight
    enum Way : int { WALLS = 0, CELLS = 1 };
    int    way           = WALLS;
    double voronoi_part  = 1;      ///< the Voronoi walls of the crushed cells, times this
    double raised_part   = 1;      ///< ... and for the cells with no geometry, times this too
    int    raise_mode    = 0;      ///< EXPERIMENT: 0 every empty cell at once, 1 in turn with the room of the pixels ( `EmptyCells.h` )
    double keep          = 0;      ///< > 0: a step may not take a cell that holds mass under this part of `min( a, nu )` ( exact density )
    double keep_floor    = 0;      ///< > 0: ... of what it held, in the exact density PLUS this many mean densities ( Hugo: high, the area )
    int    at_least_exact = 0;     ///< 1: the density of the matrix is `max( exact, blurred + floor )` ( the cells on narrow peaks )
    double ramp          = 0;      ///< EXPERIMENT > 0: the target with its jumps as ramps of this many pixels ( 0.5: P1 ), for `a` and the steps
    double block_grow    = 0;      ///< > 0: a cell that empties is held by its Voronoi walls, this many times harder each time ( `Blocking` )
    double block_decay   = 0.5;    ///< ... and that hold is multiplied by this at each step where it does not empty
    int    block_ring    = 0;      ///< 1: its Voronoi neighbours are held too, at half
    int    block_raised  = 1;      ///< 1: a cell with no geometry left counts as emptied ( 0: only a step that took its mass )
    double block_max     = 1e300;  ///< the strength, at most

    /// EXPERIMENT ONLY ( to be removed ): `SDOT_SPREAD="forget=0.8 floor=0.01 ..."` overrides the fields
    void from_environment() {
        const char *e = std::getenv( "SDOT_SPREAD" );
        if ( ! e ) return;
        std::istringstream in( e );
        for ( std::string kv; in >> kv; ) {
            const auto eq = kv.find( '=' );
            const std::string k = kv.substr( 0, eq );
            const double v = std::stod( kv.substr( eq + 1 ) );
            if ( k == "start" ) start = v; else if ( k == "forget" ) forget = v; else if ( k == "floor" ) floor = v;
            else if ( k == "crushed" ) crushed_under = v; else if ( k == "slope" ) slope_tol = v; else if ( k == "way" ) way = int( v );
            else if ( k == "voronoi" ) voronoi_part = v; else if ( k == "raised" ) raised_part = v; else if ( k == "raise" ) raise_mode = int( v );
            else if ( k == "keep" ) keep = v; else if ( k == "grow" ) block_grow = v; else if ( k == "decay" ) block_decay = v; else if ( k == "ring" ) block_ring = int( v );
            else if ( k == "kfloor" ) keep_floor = v; else if ( k == "ramp" ) ramp = v; else if ( k == "max" ) at_least_exact = int( v );
            else if ( k == "braised" ) block_raised = int( v ); else if ( k == "bmax" ) block_max = v;
        }
    }
};

/// THE WIDTH FOLLOWS THE WAY LEFT, guessed from the ways asked so far: their maximum, each forgotten as the iterations go
struct WidthRule {
    double largest, forget;
    double way = -1;                                     ///< ( -1: nothing asked yet )

    double width() const { return way < 0 ? largest : std::min( way, largest ); }
    void asked( double displacement ) { way = way < 0 ? displacement : std::max( displacement, forget * way ); }
};

/// how much a cell needs its Voronoi neighbours ( 0: not at all, 1: it holds nothing ), from its mass in the spread density
inline double need_of_neighbours( double mass, double target, double crushed_under ) {
    return target > 0 ? std::clamp( 1 - mass / ( crushed_under * target ), 0.0, 1.0 ) : 0.0;
}

/// THE STEP ALONG A DIRECTION: the dual is concave, its slope decreases from `g0 > 0`. `next()` is the step to try, `tried( g )` takes
/// the slope there and says whether the search is over; `step()` is then the answer ( the last step tried, unless the bracket closed on a
/// jump of the slope: its lower end )
struct SlopeSearch {
    static constexpr double LARGEST = 1e4, CLOSED = 0.1, MARGIN = 0.02;
    static constexpr int MAX_TRIALS = 40;

    double g0, tol;
    double t = 1, lo = 0, g_lo = g0, hi = -1, g_hi = 0;
    double cap = -1;                                     ///< the smallest step that took a cell under the floor ( -1: none )
    int    side = 0, nb_trials = 0;

    double next() const { return t; }
    double step() const { return t; }

    bool tried( double g ) {
        ++nb_trials;
        if ( std::max( g, -g ) <= tol * g0 || ( g > 0 && hi < 0 && t >= LARGEST ) || ( g > 0 && cap > 0 ) )
            return true;                                 // ( under a floor refusal, the first step that keeps the cells: as sdot )
        if ( g > 0 ) bracket_from_below( g );
        else         bracket_from_above( g );
        if ( hi < 0 ) { t *= 4; return false; }
        if ( hi - lo <= CLOSED * tol * hi || nb_trials >= MAX_TRIALS ) { t = lo; return true; }
        const double secant = ( hi * g_lo - lo * g_hi ) / ( g_lo - g_hi ), margin = MARGIN * ( hi - lo );
        t = std::clamp( secant, lo + margin, hi - margin );
        return false;
    }

    /// the step tried took a cell under the floor, which it would cross at `crossing` ( linear guess ): the search stays under
    bool refused( double crossing ) {
        ++nb_trials;
        cap = t;
        t = std::clamp( 0.9 * crossing, t / 16, t / 2 );
        if ( t <= lo ) t = ( lo + cap ) / 2;
        return nb_trials >= MAX_TRIALS;
    }

private:
    // ( Illinois: the end that does not move twice in a row counts for half )
    void bracket_from_below( double g ) { if ( side > 0 ) g_hi /= 2; lo = t; g_lo = g; side = 1; }
    void bracket_from_above( double g ) { if ( side < 0 ) g_lo /= 2; hi = t; g_hi = g; side = -1; }
};

/// THE CELLS THAT EMPTY, HELD HARDER EACH TIME ( Hugo, 2026-12-18 ): a strength per cell, multiplied by `grow` when the cell empties
/// ( a step took it under a tenth of what it held, or it had no geometry left ), by `decay` otherwise. Its Voronoi walls count that
/// many times in the matrix ( `SpreadMatrix::assemble` ): the cell moves with its neighbours instead of sinking under them
struct Blocking {
    std::vector<double> strength;

    void emptied( const std::vector<char> &is_emptied, double grow, double decay, double largest ) {
        strength.resize( is_emptied.size(), 0.0 );
        for ( std::size_t i = 0; i < strength.size(); ++i ) {
            double &s = strength[ i ];
            s = is_emptied[ i ] ? std::min( largest, grow * std::max( s, 1.0 ) ) : decay * s;
            if ( s < 1e-2 ) s = 0;
        }
    }
};

} // namespace sdotplan
} // namespace sdot
