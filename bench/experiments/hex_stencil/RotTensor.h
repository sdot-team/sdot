// Rotated tent blurs, switched on locally: the 45 degree family for a square grid ( the cells' anisotropy along the diagonals,
// which the axis conductances k_a, k_b cannot see: a diagonal face counts the same on both axes ).
//
// The N x N grid is embedded in the rotated grid G' ( u = a + b, v = a - b + N - 1, ( 2N - 1 )^2 points, a checkerboard half
// occupied ). On G': separable vertex-centred tents of widths 2^lu, 2^lv; conductances ku = sum w du^2, kv = sum w dv^2
// ( du = oa + ob, dv = oa - ob: a diagonal face is du = +-2, dv = 0 ); D = act * balance( Eu, Ev ) / ( Eu + Ev ) as the axis tensor,
// on the ANISOTROPIC subspaces only ( lu != lv: the isotropic ones double the axis family's ), act a ramp of the share of the
// weight on the diagonal faces, restricted like the conductances ( 0 below `t0`, 1 above `t1` ).
//     z_rot = E^T ( sum_{ lu != lv } P D R ) E r      ( added to the axis tensor blur )
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace hexgrid {

struct RotTensor {
    using T = double;
    int N = 0, NG = 0, L = 0;
    T c = T( 2 ) / 3, pw = T( 0.5 ), t0 = 0.15, t1 = 0.35;
    bool all = false;                              // ( true: every cell, no activation )
    std::vector<int> ns;                           // sizes per level
    std::vector<std::vector<T>> g, Di;
    int gi( int lu, int lv ) const { return lu * ( L + 1 ) + lv; }
    int gidx( int a, int b ) const { return ( a + b ) * NG + ( a - b + N - 1 ); }

    static int half( int n ) { return ( n + 1 ) / 2; }
    static void restr( const T *f, int n, int sf, T *cc, int sc ) {
        const int m = half( n );
        for( int A = 0; A < m; ++A ) {
            T s = f[ 2 * A * sf ];
            if( 2 * A + 1 < n ) s += ( A + 1 < m ? T( 0.5 ) : T( 1 ) ) * f[ ( 2 * A + 1 ) * sf ];
            if( 2 * A - 1 >= 0 ) s += T( 0.5 ) * f[ ( 2 * A - 1 ) * sf ];
            cc[ A * sc ] = s;
        }
    }
    static void prol_add( const T *cc, int m, int sc, T *f, int n, int sf ) {
        for( int A = 0; A < m; ++A ) f[ 2 * A * sf ] += cc[ A * sc ];
        for( int A = 0; 2 * A + 1 < n; ++A ) f[ ( 2 * A + 1 ) * sf ] += A + 1 < m ? T( 0.5 ) * ( cc[ A * sc ] + cc[ ( A + 1 ) * sc ] ) : cc[ A * sc ];
    }
    // ( rows: u, columns: v )
    void restrict_u( int lu, int lv ) { const int A = ns[ lu ], Bn = ns[ lv ]; T *f = g[ gi( lu, lv ) ].data(), *cg = g[ gi( lu + 1, lv ) ].data(); for( int b = 0; b < Bn; ++b ) restr( f + b, A, Bn, cg + b, Bn ); }
    void restrict_v( int lu, int lv ) { const int A = ns[ lu ], Bn = ns[ lv ], m = ns[ lv + 1 ]; T *f = g[ gi( lu, lv ) ].data(), *cg = g[ gi( lu, lv + 1 ) ].data(); for( int a = 0; a < A; ++a ) restr( f + a * Bn, Bn, 1, cg + a * m, 1 ); }
    void prolong_u( int lu, int lv ) { const int A = ns[ lu ], Bn = ns[ lv ]; T *f = g[ gi( lu, lv ) ].data(), *cg = g[ gi( lu + 1, lv ) ].data(); for( int b = 0; b < Bn; ++b ) prol_add( cg + b, ns[ lu + 1 ], Bn, f + b, A, Bn ); }
    void prolong_v( int lu, int lv ) { const int A = ns[ lu ], Bn = ns[ lv ], m = ns[ lv + 1 ]; T *f = g[ gi( lu, lv ) ].data(), *cg = g[ gi( lu, lv + 1 ) ].data(); for( int a = 0; a < A; ++a ) prol_add( cg + a * m, m, 1, f + a * Bn, Bn, 1 ); }
    void restrict_tree() { for( int l = 0; l < L; ++l ) restrict_u( l, 0 ); for( int lu = 0; lu <= L; ++lu ) for( int lv = 0; lv < L; ++lv ) restrict_v( lu, lv ); }
    void prolong_tree() { for( int lu = 0; lu <= L; ++lu ) for( int lv = L - 1; lv >= 0; --lv ) prolong_v( lu, lv ); for( int l = L - 1; l >= 0; --l ) prolong_u( l, 0 ); }

    void inject( const std::vector<T> &cell ) {
        std::fill( g[ 0 ].begin(), g[ 0 ].end(), T( 0 ) );
        for( int a = 0; a < N; ++a ) for( int b = 0; b < N; ++b ) g[ 0 ][ gidx( a, b ) ] = cell[ a * N + b ];
    }

    /// per cell: ku, kv ( rotated conductances ), the weight on the diagonal faces and the diagonal of H
    void build( int N_, const std::vector<T> &ku, const std::vector<T> &kv, const std::vector<T> &wdiag, const std::vector<T> &dg ) {
        if( N != N_ ) {
            N = N_; NG = 2 * N - 1;
            ns = { NG }; while( ns.back() > 2 ) ns.push_back( half( ns.back() ) ); L = int( ns.size() ) - 1;
            g.assign( ( L + 1 ) * ( L + 1 ), {} ); Di.assign( g.size(), {} );
            for( int lu = 0; lu <= L; ++lu ) for( int lv = 0; lv <= L; ++lv ) g[ gi( lu, lv ) ].assign( size_t( ns[ lu ] ) * ns[ lv ], 0 );
        }
        std::vector<std::vector<T>> E( 4 );         // restricted ku, kv, wdiag, dg on every grid
        const std::vector<T> *src[ 4 ] = { &ku, &kv, &wdiag, &dg };
        for( int f = 0; f < 4; ++f ) {
            inject( *src[ f ] ); restrict_tree();
            for( int lu = 0; lu <= L; ++lu ) for( int lv = 0; lv <= L; ++lv ) {
                if( lu == lv ) continue;
                auto &D = Di[ gi( lu, lv ) ]; const auto &v = g[ gi( lu, lv ) ];
                if( f == 0 ) D.assign( v.size() * 4, 0 );
                for( size_t q = 0; q < v.size(); ++q ) D[ 4 * q + f ] = v[ q ];
            }
        }
        for( int lu = 0; lu <= L; ++lu ) for( int lv = 0; lv <= L; ++lv ) {
            if( lu == lv ) continue;
            auto &D = Di[ gi( lu, lv ) ];
            const size_t nq = D.size() / 4;
            std::vector<T> out( nq );
            const T su = c / T( 1 << lu ) / T( 1 << lu ), sv = c / T( 1 << lv ) / T( 1 << lv );
            for( size_t q = 0; q < nq; ++q ) {
                const T eu = su * D[ 4 * q ], ev = sv * D[ 4 * q + 1 ], d = eu + ev, lo = std::min( eu, ev ), hi = std::max( eu, ev );
                const T bal = hi > 0 ? std::pow( lo / hi, pw ) : 0;
                const T share = D[ 4 * q + 3 ] > 0 ? D[ 4 * q + 2 ] / D[ 4 * q + 3 ] : 0;
                const T act = all ? T( 1 ) : std::clamp( ( share - t0 ) / ( t1 - t0 ), T( 0 ), T( 1 ) );
                out[ q ] = d > 0 ? act * bal / d : 0;
            }
            D.swap( out );
        }
        if( std::getenv( "ROT_DBG" ) ) { // ( the share of active coarse points per level pair )
            for( int lu = 0; lu <= L; ++lu ) for( int lv = 0; lv <= L; ++lv ) {
                if( lu == lv || ( lu > 2 && lv > 2 ) ) continue;
                const auto &D = Di[ gi( lu, lv ) ]; size_t na = 0; for( T v : D ) na += v > 0;
                std::fprintf( stderr, "( %d, %d ) active %.3f  ", lu, lv, double( na ) / D.size() );
            }
            std::fprintf( stderr, "\n" );
        }
    }
    void apply_add( const T *r, T *z, T w ) {
        std::fill( g[ 0 ].begin(), g[ 0 ].end(), T( 0 ) );
        for( int a = 0; a < N; ++a ) for( int b = 0; b < N; ++b ) g[ 0 ][ gidx( a, b ) ] = r[ a * N + b ];
        restrict_tree();
        for( size_t q = 0; q < g.size(); ++q ) {
            auto &v = g[ q ];
            if( Di[ q ].empty() ) { std::fill( v.begin(), v.end(), T( 0 ) ); continue; }
            for( size_t k = 0; k < v.size(); ++k ) v[ k ] *= Di[ q ][ k ];
        }
        prolong_tree();
        for( int a = 0; a < N; ++a ) for( int b = 0; b < N; ++b ) z[ a * N + b ] += w * g[ 0 ][ gidx( a, b ) ];
    }
};

} // namespace hexgrid
