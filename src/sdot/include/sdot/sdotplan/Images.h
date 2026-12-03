#pragma once

// =====================================================================================
// THE IMAGES OF THE SEEDS, for the sweeps from the previous diagram ( `Rings2D.h`, `Kinetic.h` ): image `t` maps `x` to
// `L_t x + s_t`, whatever the group ( translations, rotations, symmetries; a lattice or not ), and the seed `j` through it is
// `j + n t`. The only things asked of the group: to compose two images and to take the inverse of one, inside the table.
// Without periodicity ( `PER == false` ): the identity, nothing at run time.
// =====================================================================================

#include <algorithm>
#include <cmath>
#include <vector>

namespace sdot {
namespace sdotplan {

template<int D,bool PER>
struct Images {
    long long n = 0;
    int nI = 1;
    std::vector<double> s, L, det;                       ///< `[ nI, D ]`, `[ nI, D, D ]`, `[ nI ]`
    std::vector<int> comp, inv;                          ///< `comp[ a nI + b ]`: `a o b`, `inv[ a ]` ( -1: not in the table )

    /// `map( t, r, c )`: the linear part ( `c < D` ) and the shift ( `c == D` )
    void setup( long long n_, int nb, auto &&map ) {
        n = n_; nI = nb;
        if constexpr ( PER ) {
            s.resize( size_t( nb ) * D ); L.resize( size_t( nb ) * D * D ); det.assign( nb, 1 );
            double big = 1e-300;
            for ( int t = 0; t < nb; ++t ) for ( int r = 0; r < D; ++r ) {
                s[ t * D + r ] = map( t, r, D ); big = std::max( big, std::fabs( s[ t * D + r ] ) );
                for ( int c = 0; c < D; ++c ) L[ ( t * D + r ) * D + c ] = map( t, r, c );
            }
            for ( int t = 0; t < nb; ++t ) {             // ( Gauss )
                double M[ D ][ D ];
                for ( int r = 0; r < D; ++r ) for ( int c = 0; c < D; ++c ) M[ r ][ c ] = L[ ( t * D + r ) * D + c ];
                for ( int r = 0; r < D; ++r ) {
                    int b = r;
                    for ( int q = r + 1; q < D; ++q ) if ( std::fabs( M[ q ][ r ] ) > std::fabs( M[ b ][ r ] ) ) b = q;
                    if ( b != r ) { for ( int c = 0; c < D; ++c ) std::swap( M[ r ][ c ], M[ b ][ c ] ); det[ t ] = - det[ t ]; }
                    det[ t ] *= M[ r ][ r ];
                    for ( int q = r + 1; q < D; ++q ) { const double f = M[ q ][ r ] / M[ r ][ r ]; for ( int c = r; c < D; ++c ) M[ q ][ c ] -= f * M[ r ][ c ]; }
                }
            }
            // a map found by a projection of its coefficients, sorted, then compared in full
            constexpr int NC = D * ( D + 1 );
            double pr[ NC ];
            for ( int k = 0; k < NC; ++k ) pr[ k ] = std::fmod( 0.6180339887498949 * ( k + 1 ), 1.0 ) + 0.1;
            auto coefs = [&]( int t, double *v ) { for ( int r = 0; r < D; ++r ) { for ( int c = 0; c < D; ++c ) v[ r * ( D + 1 ) + c ] = L[ ( t * D + r ) * D + c ]; v[ r * ( D + 1 ) + D ] = s[ t * D + r ] / big; } };
            auto proj = [&]( const double *v ) { double a = 0; for ( int k = 0; k < NC; ++k ) a += pr[ k ] * v[ k ]; return a; };
            std::vector<std::pair<double,int>> key( nb );
            for ( int t = 0; t < nb; ++t ) { double v[ NC ]; coefs( t, v ); key[ t ] = { proj( v ), t }; }
            std::sort( key.begin(), key.end() );
            constexpr double TOL = 1e-7;
            auto find = [&]( const double *v ) {
                const double p = proj( v );
                for ( auto it = std::lower_bound( key.begin(), key.end(), std::pair<double,int>{ p - 2 * NC * TOL, -1 } ); it != key.end() && it->first <= p + 2 * NC * TOL; ++it ) {
                    double w[ NC ], e = 0;
                    coefs( it->second, w );
                    for ( int k = 0; k < NC; ++k ) e = std::max( e, std::fabs( v[ k ] - w[ k ] ) );
                    if ( e < TOL ) return it->second;
                }
                return -1;
            };
            comp.assign( size_t( nb ) * nb, -1 ); inv.assign( nb, -1 );
            for ( int a = 0; a < nb; ++a ) for ( int b = 0; b < nb; ++b ) {
                double v[ NC ];
                for ( int r = 0; r < D; ++r ) {
                    double o = s[ a * D + r ];
                    for ( int c = 0; c < D; ++c ) o += L[ ( a * D + r ) * D + c ] * s[ b * D + c ];
                    v[ r * ( D + 1 ) + D ] = o / big;
                    for ( int c = 0; c < D; ++c ) {
                        double m = 0;
                        for ( int q = 0; q < D; ++q ) m += L[ ( a * D + r ) * D + q ] * L[ ( b * D + q ) * D + c ];
                        v[ r * ( D + 1 ) + c ] = m;
                    }
                }
                const int f = find( v );
                comp[ size_t( a ) * nb + b ] = f;
                if ( f == 0 ) inv[ a ] = b;
            }
        }
    }

    int seed_of( int id ) const { if constexpr ( PER ) return id < n ? id : int( id % n ); else return id; }
    int image_of( int id ) const { if constexpr ( PER ) return id < n ? 0 : int( id / n ); else return 0; }
    /// the image `t` of the point `x` / of the vector `x`
    void point( int t, const double *x, double *y ) const {
        vec( t, x, y );
        if constexpr ( PER ) if ( t ) for ( int r = 0; r < D; ++r ) y[ r ] += s[ t * D + r ];
    }
    void vec( int t, const double *x, double *y ) const {
        if constexpr ( PER ) if ( t ) {
            for ( int r = 0; r < D; ++r ) { double v = 0; for ( int c = 0; c < D; ++c ) v += L[ ( t * D + r ) * D + c ] * x[ c ]; y[ r ] = v; }
            return;
        }
        for ( int r = 0; r < D; ++r ) y[ r ] = x[ r ];
    }
    bool flips( int t ) const { if constexpr ( PER ) return det[ t ] < 0; else return false; }
    /// `id`, seen from a seed, as it is seen from the image `t` of this one ( -1: not in the table )
    int through( int t, int id ) const {
        if constexpr ( PER ) {
            if ( t == 0 ) return id;
            const int u = image_of( id ), c = comp[ size_t( t ) * nI + u ];
            return c < 0 ? -1 : int( id - u * n + c * n );
        } else return id;
    }
    /// what the seed of `id` calls `i`, when `i` calls it `id` ( -1: not in the table )
    int back( int i, int id ) const {
        if constexpr ( PER ) { const int v = inv[ image_of( id ) ]; return v < 0 ? -1 : int( i + n * v ); }
        else return i;
    }
};

} // namespace sdotplan
} // namespace sdot
