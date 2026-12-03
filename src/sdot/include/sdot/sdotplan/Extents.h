#pragma once

// =====================================================================================
// EXPERIMENT ( `SDOT_RINGS_EXT` ): THE CANDIDATES OF A CELL FROM THE EXTENTS OF THE OTHERS. Each `S_i` contains the true cell `C_i`. A neighbour `j` of `i` in the true
// diagram has `C_j` touching `C_i`, hence the boxes of `S_i` and `S_j` meet: cutting `S_i` by every `j` whose box meets the one of the cell in progress gives
// `C_i`. No bound on the weights is needed, and an empty `S_j` is nobody's neighbour.
//
// The seeds in tree order, by groups of `G`; a binary tree over the boxes of the groups. The boxes are those of the pass: following
// the cells made again was measured useless ( and the writes cost with threads ).
// =====================================================================================

#include "Images.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace sdot {
namespace sdotplan {

template<int D,bool PER>
struct Extents {
    static constexpr int G = 16, M = 2 * D;
    long long n = 0;
    int P = 1, ng = 0;
    bool own = true;                                     ///< a box per cell ( else: per group )
    std::vector<float> bx, gb;                           ///< `[ ng, lo... hi..., G ]`, `[ 2 P, lo... hi... ]`: heap

    static float dn( double v ) { return std::nextafter( float( v - 4e-15 * std::fabs( v ) ), -std::numeric_limits<float>::infinity() ); }
    static float up( double v ) { return std::nextafter( float( v + 4e-15 * std::fabs( v ) ), std::numeric_limits<float>::infinity() ); }
    void reset( long long n_ ) {
        n = n_; ng = int( ( n + G - 1 ) / G ); P = 1;
        while ( P < ng ) P *= 2;
        bx.resize( size_t( ng ) * G * M ); gb.resize( size_t( 2 * P ) * M );
    }
    float &at( long long i, int d ) { return bx[ size_t( i / G ) * G * M + size_t( d ) * G + size_t( i % G ) ]; }
    void set( long long i, const double *lo, const double *hi ) { for ( int d = 0; d < D; ++d ) { at( i, d ) = dn( lo[ d ] ); at( i, D + d ) = up( hi[ d ] ); } }
    void set_empty( long long i ) { for ( int d = 0; d < D; ++d ) { at( i, d ) = std::numeric_limits<float>::infinity(); at( i, D + d ) = -std::numeric_limits<float>::infinity(); } }
    void group( int g ) {
        if ( g == ng - 1 ) for ( long long i = n; i < ( long long )( ng ) * G; ++i ) set_empty( i );
        for ( int d = 0; d < M; ++d ) {
            float b = d < D ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
            if ( g < ng ) for ( int q = 0; q < G; ++q ) { const float v = bx[ ( size_t( g ) * M + d ) * G + q ]; b = d < D ? std::min( b, v ) : std::max( b, v ); }
            gb[ size_t( P + g ) * M + d ] = b;
        }
    }
    void node( int k ) { for ( int d = 0; d < D; ++d ) {
        gb[ size_t( k ) * M + d ] = std::min( gb[ size_t( 2 * k ) * M + d ], gb[ size_t( 2 * k + 1 ) * M + d ] );
        gb[ size_t( k ) * M + D + d ] = std::max( gb[ size_t( 2 * k ) * M + D + d ], gb[ size_t( 2 * k + 1 ) * M + D + d ] ); } }
    void build( const auto &queue, int nt ) {
        queue.run_threads( nt, [&]( int t ) { for ( int g = int( ( long long )( t ) * P / nt ); g < int( ( long long )( t + 1 ) * P / nt ); ++g ) group( g ); } );   // ( past `ng`: empty )
        for ( int k = P; --k; ) node( k );
    }
    static bool meet( const float *a, const float *lo, const float *hi ) {
        bool r = true;
        for ( int d = 0; d < D; ++d ) r &= ( a[ d ] <= hi[ d ] ) & ( a[ D + d ] >= lo[ d ] );
        return r;
    }
    struct Stats { long long nodes = 0, groups = 0, cells = 0, cuts = 0; };
    /// `box( lo, hi )`: the one of the cell now; `test( id )`: the candidate ( cuts or not ). The groups near the seed first
    template<class Box,class Test> void candidates( const Images<D,PER> &img, long long i, const double *p, Stats &st, Box &&box, Test &&test ) const {
        float lo[ D ], hi[ D ];
        double dlo[ D ], dhi[ D ];
        for ( int t = 0; t < img.nI; ++t ) {
            double q[ D ];
            // the box and the seed seen from the seeds of the image `t`
            auto pull = [&] {
                if ( ! box( dlo, dhi ) ) return false;
                double c[ D ], h[ D ];
                for ( int d = 0; d < D; ++d ) { c[ d ] = ( dlo[ d ] + dhi[ d ] ) / 2; h[ d ] = ( dhi[ d ] - dlo[ d ] ) / 2; }
                if constexpr ( PER ) if ( t ) {
                    double c2[ D ], h2[ D ];
                    for ( int d = 0; d < D; ++d ) { c2[ d ] = h2[ d ] = 0; for ( int r = 0; r < D; ++r ) { const double L = img.L[ ( t * D + r ) * D + d ]; c2[ d ] += L * ( c[ r ] - img.s[ t * D + r ] ); h2[ d ] += std::fabs( L ) * h[ r ]; } }
                    for ( int d = 0; d < D; ++d ) { c[ d ] = c2[ d ]; h[ d ] = h2[ d ] + 1e-13 * ( std::fabs( c2[ d ] ) + h2[ d ] + std::fabs( img.s[ t * D + d ] ) ); }
                }
                for ( int d = 0; d < D; ++d ) { lo[ d ] = dn( c[ d ] - h[ d ] ); hi[ d ] = up( c[ d ] + h[ d ] ); }
                return true;
            };
            for ( int d = 0; d < D; ++d ) q[ d ] = p[ d ];
            if constexpr ( PER ) if ( t ) for ( int d = 0; d < D; ++d ) { q[ d ] = 0; for ( int r = 0; r < D; ++r ) q[ d ] += img.L[ ( t * D + r ) * D + d ] * ( p[ r ] - img.s[ t * D + r ] ); }
            if ( ! pull() ) return;
            auto dist = [&]( int k ) { double s = 0; for ( int d = 0; d < D; ++d ) { const double u = q[ d ] - ( double( gb[ size_t( k ) * M + d ] ) + double( gb[ size_t( k ) * M + D + d ] ) ) / 2; s += u * u; } return s; };
            int stack[ 64 ], ns = 0;
            stack[ ns++ ] = 1;
            while ( ns ) {
                const int k = stack[ --ns ];
                ++st.nodes;
                if ( ! meet( &gb[ size_t( k ) * M ], lo, hi ) ) continue;
                if ( k < P ) {
                    const bool f = dist( 2 * k ) <= dist( 2 * k + 1 );
                    stack[ ns++ ] = f ? 2 * k + 1 : 2 * k; stack[ ns++ ] = f ? 2 * k : 2 * k + 1;
                    continue;
                }
                ++st.groups;
                bool any = false;
                const long long b0 = ( long long )( k - P ) * G, nk = std::min( n - b0, ( long long ) G );
                std::int32_t in[ G ];
                for ( int q = 0; q < G; ++q ) in[ q ] = 1;
                if ( own ) {
                    const float *__restrict b = &bx[ size_t( b0 ) * M ];
                    for ( int d = 0; d < D; ++d )
                        #pragma GCC ivdep
                        for ( int q = 0; q < G; ++q ) in[ q ] &= ( b[ d * G + q ] <= hi[ d ] ) & ( b[ ( D + d ) * G + q ] >= lo[ d ] );
                }
                for ( long long j = b0; j < b0 + nk; ++j ) {
                    if ( ! in[ j - b0 ] || ( j == i && t == 0 ) ) continue;
                    ++st.cells;
                    if ( test( int( j + ( long long )( t ) * n ) ) ) { any = true; ++st.cuts; }
                }
                if ( any && ! pull() ) return;
            }
        }
    }
};

} // namespace sdotplan
} // namespace sdot
