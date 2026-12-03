#pragma once

// THE BLUR OF AN IMAGE'S VALUES, for the width continuation of the grid solvers ( `GridDensities.h::ImageCells` on the CPU, the
// images of `gpu/GridNewton2D.cuh` blurred on the host ): a gaussian of `sx`, `sy` pixels, three box filters per axis, running sums on
// the lines mirrored at the edges ( the mass stays inside the image ). Host code.

#include <cmath>
#include <vector>

namespace sdot {
namespace grid {

/// `v`: nx x ny pixels ( C order, x the slowest ), `K` interleaved values per pixel blurred each as its own image ( the 4 Bernstein
/// coefficients of a pixel of degree 1 )
inline void blur_image_values( double *v, int nx, int ny, double sx, double sy, int K = 1 ) {
    auto widths = []( double sg, int ( &r )[ 3 ] ) {
        const double wi = std::sqrt( 12 * sg * sg / 3 + 1 );
        int wl = int( std::floor( wi ) );
        if( wl % 2 == 0 ) --wl;
        const int wu = wl + 2, m = int( std::lround( ( 12 * sg * sg - 3. * wl * wl - 12. * wl - 9 ) / ( -4. * wl - 4 ) ) );
        for( int k = 0; k < 3; ++k ) r[ k ] = ( ( k < m ? wl : wu ) - 1 ) / 2;
    };
    auto mirror = []( long i, long n ) { i %= 2 * n; if( i < 0 ) i += 2 * n; return i < n ? i : 2 * n - 1 - i; };
    auto line = [&]( double *x, int n, long stride, int r, std::vector<double> &tmp, std::vector<double> &pre ) {
        if( r <= 0 ) return;
        tmp.resize( n );
        pre.assign( size_t( n ) + 2 * r + 1, 0.0 );
        for( long k = -r; k < n + r; ++k ) pre[ k + r + 1 ] = pre[ k + r ] + x[ mirror( k, n ) * stride ];
        for( int i = 0; i < n; ++i ) tmp[ i ] = ( pre[ i + 2 * r + 1 ] - pre[ i ] ) / ( 2 * r + 1 );
        for( int i = 0; i < n; ++i ) x[ i * stride ] = tmp[ i ];
    };
    int rx[ 3 ], ry[ 3 ];
    widths( sx, rx );
    widths( sy, ry );
    std::vector<double> tmp, pre;
    for( int c = 0; c < K; ++c )
        for( int k = 0; k < 3; ++k ) {
            for( int j = 0; j < ny; ++j ) line( v + size_t( j ) * K + c, nx, long( ny ) * K, rx[ k ], tmp, pre );
            for( int i = 0; i < nx; ++i ) line( v + size_t( i ) * ny * K + c, ny, K, ry[ k ], tmp, pre );
        }
}

} // namespace grid
} // namespace sdot
