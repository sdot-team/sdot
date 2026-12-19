#pragma once

// THE MATRIX OF `SpreadNewton.h`: the laplacian of the CURRENT diagram with a spread density, plus the laplacian of the VORONOI
// diagram with a uniform density around the cells that the first one hardly holds ( crushed cells, or cells with no geometry any
// more: they have no wall, hence no row, and only their Voronoi neighbours can bring them back ).

#include "../Laplacian.h"
#include "SpreadRules.h"
#include <cmath>

namespace sdot {
namespace sdotplan {

struct SpreadMatrix {
    std::vector<double> pos;       ///< the seeds, `dim` coordinates each, by identifier
    int                 dim = 0;
    std::vector<Facet>  voronoi;   ///< the walls of the Voronoi diagram with a uniform density, measured once
    std::vector<Facet>  walls;     ///< the walls of the current diagram with the spread density
    std::vector<double> fill;      ///< the mass of each cell in the spread density
    std::vector<double> need;      ///< `need_of_neighbours`, per cell
    std::vector<Facet>  held;      ///< the walls of `voronoi` that count now
    Laplacian           L;

    /// `raised`: the cells that had no geometry; `block`: the strength of `Blocking`, per cell ( empty: none )
    void assemble( const std::vector<double> &nu, const SpreadOptions &o, const std::vector<SI> &raised, const std::vector<double> &block, const std::vector<SI> *by_rank ) {
        const SI n = SI( nu.size() );
        need.resize( n );
        for ( SI i = 0; i < n; ++i ) need[ i ] = o.voronoi_part * need_of_neighbours( fill[ i ], nu[ i ], o.crushed_under );
        for ( SI i : raised ) need[ i ] *= o.raised_part;
        if ( ! block.empty() ) hold_harder( block, o.block_ring );
        held.clear();
        for ( const Facet &f : voronoi )
            if ( const double s = std::max( need[ f.i ], need[ f.j ] ); s > 0 ) held.push_back( { f.i, f.j, s * f.c } );
        Laplacian::Merge more;
        more.extra = &held;
        L.assemble( n, walls, by_rank, true, &more );
    }

    /// how far the direction `d` moves the walls, `| d_i - d_j | / ( 2 | p_i - p_j | )`: a root mean square ( `SpreadOptions::Way` )
    double displacement( const std::vector<double> &d, int way ) const { return way == SpreadOptions::CELLS ? farthest_by_cell( d ) : by_coefficient( d ); }

    /// ... weighted by the coefficients
    double by_coefficient( const std::vector<double> &d ) const {
        double num = 0, den = 0;
        for ( const Facet &f : walls ) {
            const double l2 = squared_distance( f.i, f.j );
            if ( ! ( l2 > 0 ) ) continue;
            const double gap = d[ f.i ] - d[ f.j ];
            num += f.c * gap * gap / ( 4 * l2 );
            den += f.c;
        }
        return den > 0 ? std::sqrt( num / den ) : 0.0;
    }

    /// ... of each cell's farthest wall, every cell with walls the same weight
    double farthest_by_cell( const std::vector<double> &d ) const {
        double sum = 0;
        SI nb = 0;
        for ( SI k = 0, e = SI( walls.size() ); k < e; ) {
            const SI i = walls[ k ].i;
            double far = 0;
            for ( ; k < e && walls[ k ].i == i; ++k ) {
                const double l2 = squared_distance( i, walls[ k ].j );
                if ( l2 > 0 ) far = std::max( far, ( d[ i ] - d[ walls[ k ].j ] ) * ( d[ i ] - d[ walls[ k ].j ] ) / ( 4 * l2 ) );
            }
            sum += far;
            ++nb;
        }
        return nb ? std::sqrt( sum / double( nb ) ) : 0.0;
    }

private:
    /// `need` raised to the strength of `Blocking`, and with `ring`, to half the strength of a Voronoi neighbour
    void hold_harder( const std::vector<double> &block, int ring ) {
        for ( PI i = 0; i < need.size(); ++i ) need[ i ] = std::max( need[ i ], block[ i ] );
        if ( ring )
            for ( const Facet &f : voronoi ) need[ f.i ] = std::max( need[ f.i ], 0.5 * block[ f.j ] );
    }

    double squared_distance( SI i, SI j ) const {
        double s = 0;
        for ( int c = 0; c < dim; ++c ) { const double e = pos[ PI( i * dim + c ) ] - pos[ PI( j * dim + c ) ]; s += e * e; }
        return s;
    }
};

} // namespace sdotplan
} // namespace sdot
