#pragma once

// THE CELLS WITH NO GEOMETRY: the steps of `SpreadNewton.h` are free, and a weight can sink until its cell disappears -- no wall, hence
// nothing in the matrix about where its mass is. Its weight is raised until the cell touches the SUPPORT of the target:
//
//     w_i = min_{y in support} |y - x_i|^2 - p( y ),        p( y ) = min_j |y - x_j|^2 - w_j   ( on the cells that are there )
//
// The cell holds nothing yet, so its mass does not change and the dual climbs by `nu_i` times the raise: a step of its own, which
// costs no diagram. Without it, `bumps` takes 140 to 190 matrices instead of 21 to 29.
//
// `p` on the points of the support: from one point to the next along a row, a walk on the walls of the diagram towards the nearest
// seed ( no local minimum: `|y|^2 - p( y )` is convex ). The minimum over a row: that function is convex along it, a bisection.

#include "../Laplacian.h"
#include <algorithm>
#include <utility>
#include <vector>

namespace sdot {
namespace sdotplan {

/// points where the target has mass, in rows: the points of a row are aligned, in order
struct SupportRows {
    std::vector<double> x, y;
    std::vector<double> mass;                            ///< of the pixel of each point
    std::vector<SI>     begin{ 0 };                      ///< of each row, and the end
    SI nb_rows() const { return SI( begin.size() ) - 1; }
};

struct EmptyCells {
    SupportRows         support;
    std::vector<double> power;                           ///< `p`, per point of the support
    std::vector<SI>     first, last;                     ///< the walls of each cell
    std::vector<SI>     empty;

    bool by_capacity = false;                            ///< EXPERIMENT: `raise_in_turn` instead of all at once

    /// the cells without a wall raised in `w`. `walls`: those of the diagram, cell by cell; `pos`: the seeds ( 2D ); returns how many
    SI raise( const auto &queue, int nb_threads, const std::vector<Facet> &walls, const std::vector<double> &pos, std::vector<double> &w, const std::vector<double> &nu ) {
        find( walls, SI( w.size() ) );
        if ( empty.empty() || empty.size() == w.size() || support.x.empty() ) return 0;
        auto parallel = [&]( SI n, auto &&slice ) {
            queue.run_threads( nb_threads, [&]( int t ) { slice( n * t / nb_threads, n * ( t + 1 ) / nb_threads ); } );
        };
        power.resize( support.x.size() );
        parallel( support.nb_rows(), [&]( SI b, SI e ) { measure_power( b, e, walls, pos, w ); } );
        if ( by_capacity ) { raise_in_turn( pos, w, nu ); return SI( empty.size() ); }
        std::vector<double> raised( empty.size() );
        parallel( SI( empty.size() ), [&]( SI b, SI e ) { for ( SI k = b; k < e; ++k ) raised[ k ] = touching_weight( &pos[ 2 * empty[ k ] ] ); } );
        for ( PI k = 0; k < empty.size(); ++k ) w[ empty[ k ] ] = raised[ k ];
        return SI( empty.size() );
    }

    /// the empty cells one after the other, each on the point that costs it least among those whose pixel still has room: a pixel
    /// takes as many raised cells as its mass holds targets ( all at once, they piled up on the same pixel centres: 8357 cells on
    /// 1307 points, bumps at 3e4, and 85 % of them stayed empty )
    void raise_in_turn( const std::vector<double> &pos, std::vector<double> &w, const std::vector<double> &nu ) {
        std::vector<double> room = support.mass;
        for ( SI i : empty ) {
            const double *p = &pos[ 2 * i ];
            double best = 1e300;
            SI at = -1;
            for ( PI k = 0; k < room.size(); ++k ) {
                if ( ! ( room[ k ] > 0 ) ) continue;
                const double v = squared_distance( support.x[ k ], support.y[ k ], p ) - power[ k ];
                if ( v < best ) { best = v; at = SI( k ); }
            }
            if ( at < 0 ) return;
            w[ i ] = best;
            room[ at ] -= nu[ i ];
        }
    }

private:
    void find( const std::vector<Facet> &walls, SI n ) {
        first.assign( n, 0 );
        last.assign( n, 0 );
        for ( SI k = 0, e = SI( walls.size() ); k < e; ) {
            const SI i = walls[ k ].i;
            first[ i ] = k;
            while ( k < e && walls[ k ].i == i ) ++k;
            last[ i ] = k;
        }
        empty.clear();
        for ( SI i = 0; i < n; ++i ) if ( first[ i ] == last[ i ] ) empty.push_back( i );
    }

    static double squared_distance( double x, double y, const double *p ) { return ( x - p[ 0 ] ) * ( x - p[ 0 ] ) + ( y - p[ 1 ] ) * ( y - p[ 1 ] ); }

    /// `p` on the rows `[ b, e )`
    void measure_power( SI b, SI e, const std::vector<Facet> &walls, const std::vector<double> &pos, const std::vector<double> &w ) {
        SI near = walls.front().i;
        for ( SI k = support.begin[ b ]; k < support.begin[ e ]; ++k ) {
            auto power_of = [&]( SI j ) { return squared_distance( support.x[ k ], support.y[ k ], &pos[ 2 * j ] ) - w[ j ]; };
            double best = power_of( near );
            for ( bool moved = true; moved; ) {
                moved = false;
                for ( SI f = first[ near ], l = last[ near ]; f < l; ++f )
                    if ( const double p = power_of( walls[ f ].j ); p < best ) { best = p; near = walls[ f ].j; moved = true; break; }
            }
            power[ k ] = best;
        }
    }

    /// the weight with which the cell of a seed at `p` touches its first point of the support
    double touching_weight( const double *p ) const {
        auto needed = [&]( SI k ) { return squared_distance( support.x[ k ], support.y[ k ], p ) - power[ k ]; };
        double res = 1e300;
        for ( SI r = 0; r < support.nb_rows(); ++r ) {
            SI lo = support.begin[ r ], hi = support.begin[ r + 1 ] - 1;
            if ( lo > hi ) continue;
            while ( lo < hi ) {
                const SI mid = ( lo + hi ) / 2;
                if ( needed( mid ) <= needed( mid + 1 ) ) hi = mid;
                else lo = mid + 1;
            }
            res = std::min( res, needed( lo ) );
        }
        return res;
    }
};

} // namespace sdotplan
} // namespace sdot
