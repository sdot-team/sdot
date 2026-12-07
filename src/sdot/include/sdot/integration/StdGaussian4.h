#pragma once

// =====================================================================================
// THE STANDARD NORMAL OF R^4 over a 4-simplex, by SLICES: `phi_4( y ) = phi_1( y_0 ) phi_3( y_1, y_2, y_3 )`, so that
//
//     Int_T phi_4 = Int phi_1( t ) A( t ) dt,       A( t ) = the 3D standard measure of the slice `T ∩ { y_0 = t }`,
//
// and the slice of a simplex is a tetrahedron or a triangular prism ( three tetrahedra ), integrated EXACTLY by the faces
// ( `StdGaussian3.h`, `std_tet3` ). `A` is smooth between the heights of the vertices ( a polynomial in `t` near the ends ): Gauss-
// Legendre on panels of one standard unit at most, between consecutive heights, inside `|t| < 9` ( beyond, `phi_1 < 1e-18` ), is
// exact to rounding. The moments come with the slices: `Int y_0 phi = Int t phi_1 A`, `Int y_c phi = Int phi_1 N_c( t )`,
// `Int |y|^2 phi = Int phi_1 ( t^2 A + Y2( t ) )`, `N` and `Y2` the 3D moments of the slice.
//
// It replaces the adaptive quadrature of a 4D gaussian ( `HighOrderPointwiseDensity` ), which needs thousands of leaves per
// simplex on a cell twice as wide as the gaussian.
// =====================================================================================

#include "StdGaussian3.h"

namespace sdot {
namespace integration {

/// the slice `y_0 = t` of the simplex `Y` ( standard frame ), as tetrahedra of `( y_1, y_2, y_3 )`: `func( Z )` for each
template<class TF>
HD void std_slice4( const TF ( &Y )[ 5 ][ 4 ], const int ( &o )[ 5 ], int nb_below, TF t, auto &&func ) {
    auto edge = [&]( int a, int b, TF *z ) {
        const TF ha = Y[ a ][ 0 ], hb = Y[ b ][ 0 ];
        const TF f = hb != ha ? ( t - ha ) / ( hb - ha ) : TF( 0.5 );
        for ( int c = 0; c < 3; ++c )
            z[ c ] = Y[ a ][ c + 1 ] + f * ( Y[ b ][ c + 1 ] - Y[ a ][ c + 1 ] );
    };
    TF Z[ 4 ][ 3 ];
    if ( nb_below == 1 || nb_below == 4 ) {                       // a tetrahedron: the edges from the lonely vertex
        const int lone = nb_below == 1 ? o[ 0 ] : o[ 4 ];
        int k = 0;
        for ( int j = 0; j < 5; ++j )
            if ( o[ j ] != lone )
                edge( lone, o[ j ], Z[ k++ ] );
        func( Z );
        return;
    }
    // a prism: the two triangles of the side of two vertices, matched by the vertices of the other side
    const bool two_below = nb_below == 2;
    const int s0 = two_below ? o[ 0 ] : o[ 3 ], s1 = two_below ? o[ 1 ] : o[ 4 ];
    int other[ 3 ], k = 0;
    for ( int j = 0; j < 5; ++j )
        if ( o[ j ] != s0 && o[ j ] != s1 )
            other[ k++ ] = o[ j ];
    TF P[ 3 ][ 3 ], Q[ 3 ][ 3 ];
    for ( int j = 0; j < 3; ++j ) {
        edge( s0, other[ j ], P[ j ] );
        edge( s1, other[ j ], Q[ j ] );
    }
    auto tet = [&]( const TF *a, const TF *b, const TF *c, const TF *d ) {
        for ( int q = 0; q < 3; ++q ) { Z[ 0 ][ q ] = a[ q ]; Z[ 1 ][ q ] = b[ q ]; Z[ 2 ][ q ] = c[ q ]; Z[ 3 ][ q ] = d[ q ]; }
        func( Z );
    };
    tet( P[ 0 ], P[ 1 ], P[ 2 ], Q[ 0 ] );
    tet( P[ 1 ], P[ 2 ], Q[ 0 ], Q[ 1 ] );
    tet( P[ 2 ], Q[ 0 ], Q[ 1 ], Q[ 2 ] );
}

/// the simplex `Y` ( standard frame of R^4 ): its mass `M`, `N = Int y phi`, `Y2 = Int |y|^2 phi`
template<class TF>
HD void std_simplex4( const TF ( &Y )[ 5 ][ 4 ], TF &M, TF ( &N )[ 4 ], TF &Y2 ) {
    M = Y2 = 0;
    for ( int c = 0; c < 4; ++c ) N[ c ] = 0;
    int o[ 5 ] = { 0, 1, 2, 3, 4 };                  // the vertices by their height `y_0`
    for ( int i = 1; i < 5; ++i )
        for ( int j = i; j > 0 && Y[ o[ j ] ][ 0 ] < Y[ o[ j - 1 ] ][ 0 ]; --j ) { const int t = o[ j ]; o[ j ] = o[ j - 1 ]; o[ j - 1 ] = t; }
    const TF cut = 9, inv_sq_2pi = TF( 0.39894228040143267794 );
    const double *gx = detail::g3_gl_x[ 5 ], *gw = detail::g3_gl_w[ 5 ];    // ( 8 points )
    for ( int j = 0; j < 4; ++j ) {
        const TF lo = sdot::fmax( Y[ o[ j ] ][ 0 ], -cut ), hi = sdot::fmin( Y[ o[ j + 1 ] ][ 0 ], cut );
        if ( ! ( hi > lo ) )
            continue;
        const int np = int( sdot::fmin( sdot::fmax( sdot::ceil( hi - lo ), TF( 1 ) ), TF( 18 ) ) );
        const TF hw = ( hi - lo ) / ( 2 * np );
        for ( int p = 0; p < np; ++p ) {
            const TF mid = lo + TF( 2 * p + 1 ) * hw;
            for ( int q = 0; q < 8; ++q ) {
                const TF t = mid + hw * TF( gx[ q ] ), wt = hw * TF( gw[ q ] ) * inv_sq_2pi * sdot::exp( - t * t / 2 );
                TF A = 0, Ns[ 3 ] = { 0, 0, 0 }, Q2 = 0;
                std_slice4<TF>( Y, o, j + 1, t, [&]( const TF ( &Z )[ 4 ][ 3 ] ) {
                    TF Mt, Nv[ 3 ], Yt2;
                    StdFace3<TF> F[ 4 ];
                    std_tet3<TF>( Z, 0, F, Mt, Nv, Yt2 );
                    A += Mt;
                    for ( int c = 0; c < 3; ++c ) Ns[ c ] += Nv[ c ];
                    Q2 += Yt2;
                } );
                M += wt * A;
                N[ 0 ] += wt * t * A;
                for ( int c = 0; c < 3; ++c ) N[ c + 1 ] += wt * Ns[ c ];
                Y2 += wt * ( t * t * A + Q2 );
            }
        }
    }
}

} // namespace integration
} // namespace sdot
