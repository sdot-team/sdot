#pragma once

// =====================================================================================
// THE INTEGRALS OF THE KANTOROVICH POTENTIAL AGAINST THE BASIS OF A P1 IMAGE, cell by cell ( `PowerDiagram.potential_integrals`
// for an `Image( degree = 1 )`, from the cells that the grid solvers have at hand ): for each pixel that the cell of a seed
// meets, `int ( |x - seed|^2 - w ) B_ab` over the piece, `B_ab` the bilinear Bernstein functions of the pixel ( a along x,
// b along y, `a * 2 + b` ). One rule for the CPU ( `GridNewton2D.h` ) and the card ( `gpu/GridNewton2D.cuh` ).
//
// Index units of the seeds, relative to the seed: a physical value is `h^4` times what comes out of here.
// The integrand is a polynomial of total degree 4: a fan of triangles and the 6 points rule of that degree, exact.
// =====================================================================================

#include "GridSteps.h"                                   // ( `SDOT_GS_HD` )

namespace sdot::grid {

/// where the potential integrals of a solve go: the pixels of the image ( physical ), `[ nx, ny, 4 ]` values, x the slowest.
/// `out == nullptr`: not asked for
struct PixelPotential {
    int     nx = 0, ny = 0;
    double  x0 = 0, y0 = 0, hx = 1, hy = 1;
    double *out = nullptr;
};

constexpr int POTENTIAL_VERTICES = 72;                   ///< a cell ( 64 vertices at most ) clipped by the 4 sides of a pixel

/// the part of the polygon with `s ( x_axis ) <= s c`, `s` +1 or -1: the number of vertices
SDOT_GS_HD int potential_clip( int n, const double *px, const double *py, double *qx, double *qy, int axis, double s, double c ) {
    int m = 0;
    for ( int e = 0; e < n; ++e ) {
        const int f = e + 1 == n ? 0 : e + 1;
        const double de = s * ( ( axis ? py[ e ] : px[ e ] ) - c ), df = s * ( ( axis ? py[ f ] : px[ f ] ) - c );
        if ( de <= 0 && m < POTENTIAL_VERTICES ) { qx[ m ] = px[ e ]; qy[ m ] = py[ e ]; ++m; }
        if ( ( de <= 0 ) != ( df <= 0 ) && m < POTENTIAL_VERTICES ) {
            const double t = de / ( de - df );
            qx[ m ] = px[ e ] + t * ( px[ f ] - px[ e ] ); qy[ m ] = py[ e ] + t * ( py[ f ] - py[ e ] ); ++m;
        }
    }
    return m;
}

/// `v[ a * 2 + b ] += int_polygon ( x^2 + y^2 - w ) B_ab`, the pixel from `( X, Y )`, sides `( HX, HY )`
SDOT_GS_HD void potential_piece( int n, const double *px, const double *py, double w, double X, double Y, double HX, double HY, double *v ) {
    for ( int k = 1; k + 1 < n; ++k ) {
        const double ax = px[ 0 ], ay = py[ 0 ], ux = px[ k ] - ax, uy = py[ k ] - ay, vx = px[ k + 1 ] - ax, vy = py[ k + 1 ] - ay;
        const double area = ( ux * vy - uy * vx ) / 2;
        for ( int q = 0; q < 6; ++q ) {
            const double a = q < 3 ? 0.445948490915965 : 0.091576213509771;
            const double g = q < 3 ? 0.223381589678011 : 0.109951743655322;
            const double l1 = q % 3 == 1 ? 1 - 2 * a : a, l2 = q % 3 == 2 ? 1 - 2 * a : a;
            const double x = ax + l1 * ux + l2 * vx, y = ay + l1 * uy + l2 * vy;
            const double f = g * area * ( x * x + y * y - w ), s = ( x - X ) / HX, t = ( y - Y ) / HY;
            v[ 0 ] += f * ( 1 - s ) * ( 1 - t );
            v[ 1 ] += f * ( 1 - s ) * t;
            v[ 2 ] += f * s * ( 1 - t );
            v[ 3 ] += f * s * t;
        }
    }
}

/// every piece of the cell ( vertices relative to its seed, counterclockwise ) on the pixels from `( X0, Y0 )` ( relative to
/// the seed too ): `add( i, j, v )` with the 4 integrals of pixel `( i, j )`
#if defined( __CUDACC__ )
#pragma nv_exec_check_disable
#endif
template<class Add>
SDOT_GS_HD void potential_of_cell( int n, const double *px, const double *py, double w, double X0, double Y0, double HX, double HY, int nx, int ny, Add &&add ) {
    if ( n < 3 )
        return;
    double x0 = px[ 0 ], x1 = px[ 0 ], y0 = py[ 0 ], y1 = py[ 0 ];
    for ( int e = 1; e < n; ++e ) {
        x0 = px[ e ] < x0 ? px[ e ] : x0; x1 = px[ e ] > x1 ? px[ e ] : x1;
        y0 = py[ e ] < y0 ? py[ e ] : y0; y1 = py[ e ] > y1 ? py[ e ] : y1;
    }
    auto pixel = []( double u, int m ) { return u < 0 ? 0 : u >= m ? m - 1 : int( u ); };
    const int i0 = pixel( ( x0 - X0 ) / HX, nx ), i1 = pixel( ( x1 - X0 ) / HX, nx );
    const int j0 = pixel( ( y0 - Y0 ) / HY, ny ), j1 = pixel( ( y1 - Y0 ) / HY, ny );
    double ax[ POTENTIAL_VERTICES ], ay[ POTENTIAL_VERTICES ], bx[ POTENTIAL_VERTICES ], by[ POTENTIAL_VERTICES ];
    double cx[ POTENTIAL_VERTICES ], cy[ POTENTIAL_VERTICES ];
    for ( int i = i0; i <= i1; ++i ) {
        const double X = X0 + i * HX;
        int m = potential_clip( n, px, py, ax, ay, 0, -1.0, X );
        m = potential_clip( m, ax, ay, bx, by, 0, 1.0, X + HX );
        if ( m < 3 )
            continue;
        for ( int j = j0; j <= j1; ++j ) {
            const double Y = Y0 + j * HY;
            int l = potential_clip( m, bx, by, ax, ay, 1, -1.0, Y );
            l = potential_clip( l, ax, ay, cx, cy, 1, 1.0, Y + HY );
            if ( l < 3 )
                continue;
            double v[ 4 ] = { 0, 0, 0, 0 };
            potential_piece( l, cx, cy, w, X, Y, HX, HY, v );
            add( i, j, v );
        }
    }
}

} // namespace sdot::grid
