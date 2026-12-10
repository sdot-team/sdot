#pragma once

// =====================================================================================
// THE GRAPH OF THE PREVIOUS DIAGRAM, FROM OUTSIDE ( `PowerDiagram_Bsp._measures_by_sweep`: a lone diagram keeps it from one
// `measures` to the next ).
//
// The rings ( `Rings2D.h`, `Rings3D.h` ) keep the graph of their last sweep in `off / nb` ( CSR, cell `i`'s neighbours
// `nb[ off[ i ] ... off[ i + 1 ] ]`, identifiers as the cells' cuts give them ), and with it what the next sweep may skip:
// `lvlp`, `slackp` and the weights `Wp` they were made at. Inside a solve none of it leaves them; between two calls it goes
// out in five tensors, the same CSR and the three hints ( 4 + 4 + 8 bytes per cell: loom has no 8-bit integers ):
//
//   `load_memo`: the padded neighbour memory a per-cell kernel wrote on the first call ( no hints ).
//   `load`: the tensors of the previous call into the rings. A cell with an empty range has no guess: the rings send it to
//           the walk.
//   `save`: the rings' state into the tensors of this call. `nb` has a capacity, chosen by the caller from what the last call
//           needed; past it the ranges are cut ( the cells beyond get a partial or empty guess ), and `need` says how much
//           there was, for the next call. Nothing is lost but time.
//
// Whatever the guess and the hints, the zones prove the cells ( `Zones2D.h`, `Zones3D.h` ).
// =====================================================================================

#include <algorithm>
#include <vector>

namespace sdot {
namespace sdotplan {

struct GraphGuess {
    template<class R>
    static void load( R &rings, const auto &off, const auto &nb, const auto &lvl, const auto &slack, const auto &wprev, const auto &queue, int nt ) {
        const SI n = rings.n, c = SI( off( n ) );
        auto range = [&]( int t, SI m, SI &b, SI &e ) { b = SI( ( long long ) m * t / nt ); e = SI( ( long long ) m * ( t + 1 ) / nt ); };
        rings.off.resize( n + 1 );
        rings.nb.resize( c );
        rings.lvlp.resize( n );
        rings.slackp.resize( n );
        rings.Wp.resize( n );
        queue.run_threads( nt, [&]( int t ) {
            SI b, e;
            range( t, n + 1, b, e );
            for ( SI i = b; i < e; ++i )
                rings.off[ i ] = int( off( i ) );
            range( t, c, b, e );
            for ( SI q = b; q < e; ++q )
                rings.nb[ q ] = int( nb( q ) );
            range( t, n, b, e );
            for ( SI i = b; i < e; ++i ) {
                rings.lvlp[ i ] = ( unsigned char )( lvl( i ) );
                rings.slackp[ i ] = float( slack( i ) );
                rings.Wp[ i ] = double( wprev( i ) );
            }
        } );
        rings.have = c > 0;
    }

    /// the graph from a padded neighbour memory ( `memo_nbrs [ n, K ]`, `memo_counts [ n ]`: what the per-cell kernel wrote on
    /// the first call ), without hints. A count above `K` or not positive: no guess for that cell
    template<class R>
    static void load_memo( R &rings, const auto &nbrs, const auto &counts, const auto &queue, int nt ) {
        const SI n = rings.n, K = SI( nbrs.shape( 1 ) );
        rings.off.resize( n + 1 );
        SI c = 0;
        for ( SI i = 0; i < n; ++i ) {
            rings.off[ i ] = int( c );
            const SI m = SI( counts( i ) );
            c += m > 0 && m <= K ? m : 0;
        }
        rings.off[ n ] = int( c );
        rings.nb.resize( c );
        rings.lvlp.resize( n );
        rings.slackp.resize( n );
        rings.Wp.resize( n );
        queue.run_threads( nt, [&]( int t ) {
            for ( SI i = SI( ( long long ) n * t / nt ), e = SI( ( long long ) n * ( t + 1 ) / nt ); i < e; ++i ) {
                for ( SI q = 0, o = rings.off[ i ]; o < rings.off[ i + 1 ]; ++q, ++o )
                    rings.nb[ o ] = int( nbrs( i, q ) );
                rings.lvlp[ i ] = 2;                     // ( level 2: no skipping )
                rings.slackp[ i ] = 0.0f;
                rings.Wp[ i ] = 0.0;
            }
        } );
        rings.have = c > 0;
    }

    template<class R>
    static void save( const R &rings, auto &&off, auto &&nb, auto &&lvl, auto &&slack, auto &&wprev, auto &&need, const auto &queue, int nt ) {
        const SI n = rings.n, cap = SI( nb.shape( 0 ) ), c = SI( rings.off[ n ] );
        const bool hints = SI( rings.lvlp.size() ) == n && SI( rings.slackp.size() ) == n && SI( rings.Wp.size() ) == n;
        auto range = [&]( int t, SI m, SI &b, SI &e ) { b = SI( ( long long ) m * t / nt ); e = SI( ( long long ) m * ( t + 1 ) / nt ); };
        need( 0 ) = int( c );
        queue.run_threads( nt, [&]( int t ) {
            SI b, e;
            range( t, n + 1, b, e );
            for ( SI i = b; i < e; ++i )
                off( i ) = int( std::min<SI>( rings.off[ i ], cap ) );
            range( t, std::min( c, cap ), b, e );
            for ( SI q = b; q < e; ++q )
                nb( q ) = rings.nb[ q ];
            range( t, n, b, e );
            for ( SI i = b; i < e; ++i ) {
                lvl( i ) = hints ? int( rings.lvlp[ i ] ) : 2;      // ( level 2: no skipping )
                slack( i ) = hints ? rings.slackp[ i ] : 0.0f;
                wprev( i ) = hints ? rings.Wp[ i ] : 0.0;
            }
        } );
    }
};

} // namespace sdotplan
} // namespace sdot
