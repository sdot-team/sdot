#pragma once

// =====================================================================================
// THE DENSITIES THE CARD'S CELLS INTEGRATE ( 2D ): what `Cell2D.cuh::finish_cell` and the step of `Newton2D.cuh` call, EDGE
// BY EDGE, on the polygon of a cell -- the mass, the integral along each facet ( the laplacian's `c_ij` ) and the moments.
//
//   * `DensConst`  a constant ( `Problem::rho` ): the cells' own closed forms, the code of before -- nothing here;
//   * `DensImage`  a piecewise-constant image on a regular grid ( `Image` with a diagonal frame and uniform knots );
//   * `DensGauss`  a sum of isotropic gaussians ( `SumOfGaussians`, 2D ), possibly convolved ( the width continuation );
//   * `DensMesh`   a continuous piecewise linear density on a triangle mesh ( `Mesh`, 2D ), or a `CodimMesh` ( `DensCodim2D.cuh` );
//   * `DensImage1` an image of degree 1, bilinear on each pixel ( `Image( degree = 1 )`, `SplineGrid( degree = 1 )` ).
//
// Everything is a CIRCULATION on the boundary of the cell, so a cell is never cut ( the old campaigns: `gpu_des_familles`
// doc/08, `solvers_des_familles` § 9 and § 12 ). The sums are accumulated as if the polygon were counterclockwise; the
// caller multiplies by the sign of its area ( `DensSums` ).
//
// = The image: Green on the rows ( `solvers_des_familles/src/solver/Image.h::arete` )
//
//     mass( P ) = int_P rho = circ_{dP} F0( x, y ) dy,   F0( x, y ) = int_{x0}^{x} rho( t, y ) dt
//
// On row `j`, `rho` does not depend on `y`: `F0 = s0[ j ][ i ] + v[ j ][ i ] ( x - i hx )` with `s0` the prefix sum of the row
// ( made once per density, `DensityHost2D.cuh` ). On a piece of an edge that stays in one pixel, `F0` is affine in `x`: its
// integral in `y` is exact at the middle. The walk is an Amanatides-Woo in the grid, and the same piece gives `int rho ds`
// ( the facet ). A constant subtracted from `F0` changes nothing on a closed polygon: the value at the first vertex is, which
// keeps the terms at the scale of the cell's mass ( three digits otherwise lost ). The moments are the same circulations of
// `F1 = int t rho dt`, `F2 = int t^2 rho dt` ( prefix sums `s1`, `s2` ) and of `y F0`, `y^2 F0`, cubic at most on a piece:
// two Gauss points are exact.
//
// = The gaussians: the polar corner and the boundary fluxes ( `SumOfGaussians.cxx` )
//
// The mass of a polygon is the sum over its edges of the signed standard-normal measure of the corner ( centre, a, b ) --
// `SumOfGaussians::wedge_measure`, the same code; the facet is an `erf` ( `facet_mass` ); the moments are boundary fluxes
// too: `int ( x - c ) phi = -s^2 circ phi n ds` and `int |x - c|^2 phi = 2 s^2 m - s^2 circ ( ( x - c ) . n ) phi ds`, each
// edge's `int phi ds` being the facet's `erf` -- closed forms, where the CPU uses an adaptive quadrature ( the moments only:
// barycentres and cost agree with the CPU to its quadrature, ~1e-4 relative on a narrow gaussian ).
//
// = Inside a ball ( a sink, partial transport: `Cell2D.cuh::finish_in_ball` )
//
// The cell of seed `p` integrated inside `|x - p|^2 <= r2` only, a constant or the mesh: the triangles `( p, a, b )` of its edges
// inter the disc, and the arcs of the sphere inside it ( `integration/InBall.h`'s `DiscMoments` and `ArcTrig`, the CPU's closed
// forms ), the mesh's triangles cutting each one first ( `mesh_triangle_in_ball` ).
// =====================================================================================

#include <loom/support/common_types.h>
#include "../integration/InBall.h"
#include <cuda_runtime.h>
#include <cmath>

namespace sdot::gpu2d {

/// the constant density: the cells' own closed forms ( `Problem::rho` / `rho_dev` )
struct DensConst {};

/// a piecewise-constant image: pixel `( i, j )` is `[ x0 + i hx, x0 + ( i + 1 ) hx ] x [ y0 + j hy, ... ]`
struct DensImage {
    double        x0, y0, hx, hy;
    SI            nx, ny;
    const double *v;                                     ///< `v[ j * nx + i ]`
    const double *s0;                                    ///< `s0[ j * ( nx + 1 ) + i ] = hx sum_{k < i} v`
    const double *s1, *s2;                               ///< the same of `X`, `X^2` ( `X = x - x0` ): the moments ( may be null )
};

/// a sum of isotropic gaussians, `w_g` the mass of gaussian `g`, `s_g` its width ( convolved: `sqrt( sigma^2 + s^2 )` )
struct DensGauss {
    SI            nb;
    const double *cx, *cy, *s, *w;
};

/// a piecewise linear density on a triangle mesh ( `Mesh`, DG1 ): the nodes, the values at the corners, the triangles ( node indices ),
/// the gradients of their barycentric coordinates, and the bounding volume hierarchy that finds the triangles a region meets
/// ( `distributions/Mesh.py` ). Everything in doubles.
struct DensMesh {
    SI            nt = 0, nb = 0;                        ///< triangles, hierarchy nodes
    const double *px = nullptr, *py = nullptr;           ///< the nodes
    const double *val = nullptr;                         ///< `val[ 3 e + i ]`: the value of triangle `e` at its corner `i`
    const int    *tri = nullptr;                         ///< `tri[ 3 e + i ]`: the node of corner `i` of triangle `e`
    const double *grad = nullptr;                        ///< `grad[ 6 e + 2 i + c ]`: component `c` of the gradient of `lambda_i`
    const double *blo = nullptr, *bhi = nullptr;         ///< `[ nb, 2 ]`: the boxes of the hierarchy
    const int    *links = nullptr;                       ///< `[ nb, 4 ]`: left, right, begin, end ( a leaf: left < 0 )

    /// A `CodimMesh` ( `DensCodim2D.cuh` ): `codim = 1` a stage of its continuation on the envelope ( the triangles above ), `norm rho
    /// exp( -d^2 / s^2 ) + back`, `dist` the distance to M at the corners; `codim = 2` the measure on the segments of M; `0` a plain mesh
    int           codim = 0;
    const double *dist = nullptr;
    double        inv_s = 0, norm = 1, back = 0;
    SI            mnb = 0;                               ///< M: its hierarchy's nodes, its nodes, `rho` at them, its segments, the hierarchy
    const double *mx = nullptr, *my = nullptr, *mrho = nullptr;
    const int    *mseg = nullptr;
    const double *mblo = nullptr, *mbhi = nullptr;
    const int    *mlinks = nullptr;
};

/// what a cell accumulates, counterclockwise: the mass, and for the moments `int ( x - p ) rho`, `int |x - p|^2 rho` ( `p`
/// the seed ) -- or, for the image, about the image's corner ( `finish` brings them to the seed )
struct DensSums {
    double m = 0, mx = 0, my = 0, m2 = 0;
};

// ---- the image ------------------------------------------------------------------------------------------------------

/// where the references of a cell are read: the pixel of `( X, Y )` ( image frame ), clamped
__device__ __forceinline__ SI image_col( const DensImage &im, double X ) { const double u = floor( X / im.hx ); return u < 0 ? 0 : ( u >= double( im.nx ) ? im.nx - 1 : SI( u ) ); }
__device__ __forceinline__ SI image_row( const DensImage &im, double Y ) { const double u = floor( Y / im.hy ); return u < 0 ? 0 : ( u >= double( im.ny ) ? im.ny - 1 : SI( u ) ); }

/// the constants subtracted from `F0`, `F1`, `F2` for a cell: their values at the pixel of its first vertex
struct ImageRefs {
    double r0 = 0, r1 = 0, r2 = 0;
    bool   set = false;
};

/// ONE EDGE `( X0, Y0 ) -> ( X1, Y1 )` in the image's frame ( `X = x - x0` ): its share of the circulations into `acc`, and
/// `int rho ds` along it ( returned ). `MOM`: the moments too ( about the image's corner ).
template<bool MOM>
__device__ __forceinline__ double image_edge( const DensImage &im, ImageRefs &ref, double X0, double Y0, double X1, double Y1, DensSums &acc ) {
    if ( ! ref.set ) {
        const SI i = image_col( im, X0 ), j = image_row( im, Y0 ), o = j * ( im.nx + 1 ) + i;
        ref.r0 = im.s0[ o ];
        if constexpr ( MOM ) { ref.r1 = im.s1[ o ]; ref.r2 = im.s2[ o ]; }
        ref.set = true;
    }
    const double dX = X1 - X0, dY = Y1 - Y0;
    const double L = sqrt( dX * dX + dY * dY );
    if ( ! ( L > 0 ) )
        return 0;
    const double INF = 1e300;
    const double u0 = X0 / im.hx, w0 = Y0 / im.hy, du = dX / im.hx, dw = dY / im.hy;
    SI i = image_col( im, X0 ), j = image_row( im, Y0 );
    const SI si = du > 0 ? 1 : -1, sj = dw > 0 ? 1 : -1;
    double tx = du == 0 ? INF : ( double( du > 0 ? i + 1 : i ) - u0 ) / du;
    double ty = dw == 0 ? INF : ( double( dw > 0 ? j + 1 : j ) - w0 ) / dw;
    const double ax = du == 0 ? INF : fabs( 1 / du ), ay = dw == 0 ? INF : fabs( 1 / dw );
    tx = tx < 0 ? 0 : tx;
    ty = ty < 0 ? 0 : ty;
    double tp = 0, Xp = X0, line = 0;
    const SI guard = im.nx + im.ny + 4;
    for ( SI g = 0; g < guard; ++g ) {
        const bool by_x = tx < ty;
        double tn = by_x ? tx : ty;
        const bool last = ! ( tn < 1 );
        if ( last ) tn = 1;
        const double Xc = X0 + dX * tn;
        const SI o = j * ( im.nx + 1 ) + i;
        const double v = im.v[ j * im.nx + i ], dt = tn - tp, bx = double( i ) * im.hx;
        // `( xp + xc ) / 2 - i hx` as two differences: the cancellation happens term by term ( the old `arete` )
        acc.m += dt * dY * ( im.s0[ o ] - ref.r0 + v * 0.5 * ( ( Xp - bx ) + ( Xc - bx ) ) );
        line += dt * L * v;
        if constexpr ( MOM ) {
            // two Gauss points on the piece: `F1` is quadratic, `F2` and `y^2 F0` cubic in the parameter
            const double g1 = 0.21132486540518711775, g2 = 0.78867513459481288225;
            const double dYp = dt * dY;
            for ( int q = 0; q < 2; ++q ) {
                const double tau = tp + dt * ( q ? g2 : g1 );
                const double X = X0 + dX * tau, Y = Y0 + dY * tau, xi = X - bx;
                const double F0 = im.s0[ o ] - ref.r0 + v * xi;
                const double F1 = im.s1[ o ] - ref.r1 + v * xi * 0.5 * ( X + bx );
                const double F2 = im.s2[ o ] - ref.r2 + v * xi * ( X * X + X * bx + bx * bx ) / 3;
                acc.mx += 0.5 * dYp * F1;
                acc.my += 0.5 * dYp * Y * F0;
                acc.m2 += 0.5 * dYp * ( F2 + Y * Y * F0 );
            }
        }
        if ( last )
            break;
        if ( by_x ) { i += si; i = i < 0 ? 0 : ( i >= im.nx ? im.nx - 1 : i ); tx += ax; }
        else        { j += sj; j = j < 0 ? 0 : ( j >= im.ny ? im.ny - 1 : j ); ty += ay; }
        tp = tn;
        Xp = Xc;
    }
    return line;
}

// ---- the image of degree 1 ------------------------------------------------------------------------------------------

/// AN IMAGE OF DEGREE 1 ( `Image( degree = 1 )`, what `SplineGrid( degree = 1 )` makes: the bilinear interpolation of pixel values ):
/// on pixel ( i, j ), `rho = sum_ab c_ab B_a( u ) B_b( v )`, `B_0( t ) = 1 - t`, `B_1( t ) = t`, `( u, v )` the place in the pixel. Any
/// knots, relative to the image's corner `( x0, y0 )` ( `kx[ 0 ] = ky[ 0 ] = 0` ): physical units in the generic solve, index units of
/// the level in the grid's ( `GridNewton2D.cuh`, the coefficients scaled to the level ).
///
/// Green on the rows, as the constant image: `F0( x, y ) = int_0^x rho( t, y ) dt` is `P0_i( v ) + hx_i G0( u, v )` in pixel i, with
/// `P0_i` the prefix of the whole pixels to its left -- affine in `v` on the row: its values at `v = 0` and `v = 1` are tabulated
/// ( `p` ), with those of `F1 = int t rho dt` and `F2 = int t^2 rho dt` for the moments. On a piece of an edge in one pixel, everything
/// is a polynomial of degree <= 5 in the parameter: 3 Gauss points are exact.
///
/// ANY DEGREE `P` up to 3 ( `deg`: `Image( degree = P )`, `SplineGrid( degree = 3 )` ): the same tables, `c[ ( i * ny + j ) ( P + 1 )^2 + a ( P + 1 )
/// + b ]` the Bernstein coefficients ( `PolynomialPixel.h`'s order ), and the prefix `P_m` of a row, a polynomial of degree `P` in `v`, held by
/// its `P + 1` Bernstein coefficients `p[ ( j * ( nx + 1 ) + i ) * 3 ( P + 1 ) + m ( P + 1 ) + b ]` ( for `P = 1`, its values at `v = 0, 1`: the
/// layout above ). A piece of an edge is a polynomial of degree `2 P + 3`: `P + 2` Gauss points ( `imagep_edge` ).
struct DensImage1 {
    SI            nx, ny;
    double        x0, y0;
    const double *kx, *ky;                               ///< `nx + 1`, `ny + 1` knots
    const double *c;                                     ///< `c[ ( i * ny + j ) * 4 + a * 2 + b ]`, scaled to the level
    const double *p;                                     ///< `p[ ( j * ( nx + 1 ) + i ) * 6 + 2 m + e ]`: the prefix of `F_m` at `v = e`
    int           deg = 1;                               ///< the degree along each axis ( 1, 2 or 3 )
};

/// the pixel of `X` along knots `k` ( n pixels ), clamped
__device__ __forceinline__ SI knot_cell( const double *k, SI n, double X ) {
    SI lo = 0, hi = n;                                   // ( the last knot <= X )
    while ( hi - lo > 1 ) { const SI m = ( lo + hi ) / 2; if ( k[ m ] <= X ) lo = m; else hi = m; }
    return lo;
}

/// `G0, G1, G2` of a pixel: `int_0^u s^m rho( s, v ) ds`, `rho = al ( 1 - s ) + be s`
__device__ __forceinline__ void q1_partials( double al, double be, double u, double &g0, double &g1, double &g2 ) {
    const double u2 = u * u, u3 = u2 * u, u4 = u3 * u;
    g0 = al * ( u - u2 / 2 ) + be * u2 / 2;
    g1 = al * ( u2 / 2 - u3 / 3 ) + be * u3 / 3;
    g2 = al * ( u3 / 3 - u4 / 4 ) + be * u4 / 4;
}

// ---- any degree P ( the same walk, the polynomials of `PolynomialPixel.h` ) ---------------------------------------------------

/// `C( n, k )`
__host__ __device__ __forceinline__ constexpr double binom_d( int n, int k ) {
    double r = 1;
    for ( int q = 1; q <= k; ++q ) r = r * double( n - k + q ) / double( q );
    return r;
}

/// `B_{ a, P }( t )`, `a = 0 .. P`
template<int P>
__host__ __device__ __forceinline__ void bern1( double t, double ( &b )[ P + 1 ] ) {
    double tp[ P + 1 ], up[ P + 1 ];
    tp[ 0 ] = up[ 0 ] = 1;
    for ( int i = 1; i <= P; ++i ) { tp[ i ] = tp[ i - 1 ] * t; up[ i ] = up[ i - 1 ] * ( 1 - t ); }
    for ( int i = 0; i <= P; ++i ) b[ i ] = binom_d( P, i ) * tp[ i ] * up[ P - i ];
}

/// `int_0^1 s^m B_{ a, P }( s ) ds = C( P, a ) ( a + m )! ( P - a )! / ( P + m + 1 )!`
__host__ __device__ __forceinline__ constexpr double bern_moment( int P, int a, int m ) {
    double r = binom_d( P, a );
    for ( int q = 1; q <= a + m; ++q ) r *= q;
    for ( int q = 1; q <= P - a; ++q ) r *= q;
    for ( int q = 1; q <= P + m + 1; ++q ) r /= q;
    return r;
}

/// `G0, G1, G2` of a pixel: `int_0^u s^m rho( s ) ds`, `rho = sum_a al[ a ] B_{ a, P }( s )`, and `rho( u )`
template<int P>
__host__ __device__ __forceinline__ void qp_partials( const double ( &al )[ P + 1 ], double u, double &g0, double &g1, double &g2, double &ru ) {
    // the monomial coefficients `e_k` of `rho`: `B_{ a, P }( s ) = C( P, a ) sum_{ k >= a } C( P - a, k - a ) ( -1 )^{ k - a } s^k`
    double e[ P + 1 ];
    for ( int k = 0; k <= P; ++k ) {
        double s = 0;
        for ( int a = 0; a <= k; ++a )
            s += al[ a ] * binom_d( P, a ) * binom_d( P - a, k - a ) * ( ( k - a ) & 1 ? -1.0 : 1.0 );
        e[ k ] = s;
    }
    g0 = g1 = g2 = ru = 0;
    double uk = 1;                                       // ( `u^k` )
    for ( int k = 0; k <= P; ++k ) {
        ru += e[ k ] * uk;
        const double u1 = uk * u, u2 = u1 * u, u3 = u2 * u;
        g0 += e[ k ] * u1 / ( k + 1 );
        g1 += e[ k ] * u2 / ( k + 2 );
        g2 += e[ k ] * u3 / ( k + 3 );
        uk = u1;
    }
}

/// Gauss-Legendre on `[ 0, 1 ]`, `N` points ( 3, 4 or 5 ), into the caller's arrays ( device code takes no static array )
template<int N>
__host__ __device__ __forceinline__ void gauss_leg01( double ( &t )[ N ], double ( &w )[ N ] ) {
    static_assert( N >= 3 && N <= 5 );
    if constexpr ( N == 3 ) {
        t[ 0 ] = 0.11270166537925831148; t[ 1 ] = 0.5; t[ 2 ] = 0.88729833462074168852;
        w[ 0 ] = 5.0 / 18; w[ 1 ] = 8.0 / 18; w[ 2 ] = 5.0 / 18;
    } else if constexpr ( N == 4 ) {
        t[ 0 ] = 0.069431844202973712388; t[ 1 ] = 0.33000947820757186760; t[ 2 ] = 0.66999052179242813240; t[ 3 ] = 0.93056815579702628761;
        w[ 0 ] = 0.17392742256872692869; w[ 1 ] = 0.32607257743127307131; w[ 2 ] = 0.32607257743127307131; w[ 3 ] = 0.17392742256872692869;
    } else {
        t[ 0 ] = 0.046910077030668003601; t[ 1 ] = 0.23076534494715845448; t[ 2 ] = 0.5; t[ 3 ] = 0.76923465505284154552;
        t[ 4 ] = 0.95308992296933199640;
        w[ 0 ] = 0.11846344252809454376; w[ 1 ] = 0.23931433524968323402; w[ 2 ] = 0.28444444444444444444; w[ 3 ] = 0.23931433524968323402;
        w[ 4 ] = 0.11846344252809454376;
    }
}

/// the prefixes of row `j` at degree `P` ( `DensImage1::p`, Bernstein in `v` ): pixel `( i, j )` adds, for `F_m`, `h sum_a c_ab J_m( a )`
/// to the coefficient `b`, `J_m( a ) = int_0^1 ( k + h s )^m B_a( s ) ds`
template<int P>
__device__ __forceinline__ void imagep_prefix_row( SI nx, SI ny, SI j, const double *kx, const double *c, double *p ) {
    constexpr int Q = P + 1;
    double acc[ 3 * Q ];
    for ( int q = 0; q < 3 * Q; ++q ) acc[ q ] = 0;
    for ( SI i = 0; i <= nx; ++i ) {
        for ( int q = 0; q < 3 * Q; ++q ) p[ ( j * ( nx + 1 ) + i ) * 3 * Q + q ] = acc[ q ];
        if ( i == nx )
            break;
        const double k = kx[ i ], h = kx[ i + 1 ] - k, *cc = c + ( i * ny + j ) * Q * Q;
        for ( int a = 0; a < Q; ++a ) {
            const double i0 = bern_moment( P, a, 0 ), i1 = bern_moment( P, a, 1 ), i2 = bern_moment( P, a, 2 );
            const double j0 = h * i0, j1 = h * ( k * i0 + h * i1 ), j2 = h * ( k * k * i0 + 2 * k * h * i1 + h * h * i2 );
            for ( int b = 0; b < Q; ++b ) {
                const double cab = cc[ a * Q + b ];
                acc[ b ] += cab * j0;
                acc[ Q + b ] += cab * j1;
                acc[ 2 * Q + b ] += cab * j2;
            }
        }
    }
}

/// ONE EDGE of an image of degree `P` ( `image1_edge`, the same walk and the same terms; `P + 2` Gauss points per piece )
template<int P,bool MOM>
__device__ __forceinline__ double imagep_edge( const DensImage1 &im, ImageRefs &ref, double X0, double Y0, double X1, double Y1, DensSums &acc ) {
    constexpr int Q = P + 1, NG = P + 2;
    double gt[ NG ], gw[ NG ];
    gauss_leg01<NG>( gt, gw );
    const double dX = X1 - X0, dY = Y1 - Y0;
    SI i = knot_cell( im.kx, im.nx, X0 ), j = knot_cell( im.ky, im.ny, Y0 );
    if ( ! ref.set ) {
        const double *pp = im.p + ( j * ( im.nx + 1 ) + i ) * 3 * Q;          // ( the Bernstein coefficient 0: the value at `v = 0` )
        ref.r0 = pp[ 0 ];
        if constexpr ( MOM ) { ref.r1 = pp[ Q ]; ref.r2 = pp[ 2 * Q ]; }
        ref.set = true;
    }
    const double L = sqrt( dX * dX + dY * dY );
    if ( ! ( L > 0 ) )
        return 0;
    if ( dX == 0 && dY > 0 && i > 0 && X0 == im.kx[ i ] ) --i;
    if ( dY == 0 && dX < 0 && j > 0 && Y0 == im.ky[ j ] ) --j;
    const double INF = 1e300;
    auto next_x = [&]() { return dX > 0 ? ( i + 1 < im.nx ? ( im.kx[ i + 1 ] - X0 ) / dX : INF ) : dX < 0 ? ( i > 0 ? ( im.kx[ i ] - X0 ) / dX : INF ) : INF; };
    auto next_y = [&]() { return dY > 0 ? ( j + 1 < im.ny ? ( im.ky[ j + 1 ] - Y0 ) / dY : INF ) : dY < 0 ? ( j > 0 ? ( im.ky[ j ] - Y0 ) / dY : INF ) : INF; };
    double tx = fmax( next_x(), 0.0 ), ty = fmax( next_y(), 0.0 ), tp = 0, line = 0;
    const SI guard = 2 * ( im.nx + im.ny ) + 4;
    for ( SI g = 0; g < guard; ++g ) {
        const bool by_x = tx < ty;
        double tn = by_x ? tx : ty;
        const bool last = ! ( tn < 1 );
        if ( last ) tn = 1;
        const double dt = tn - tp;
        if ( dt > 0 ) {
            const double kx = im.kx[ i ], hx = im.kx[ i + 1 ] - kx, ky = im.ky[ j ], hy = im.ky[ j + 1 ] - ky;
            const double *c = im.c + ( i * im.ny + j ) * Q * Q, *pp = im.p + ( j * ( im.nx + 1 ) + i ) * 3 * Q;
            for ( int q = 0; q < NG; ++q ) {
                const double tau = tp + dt * gt[ q ], X = X0 + dX * tau, Y = Y0 + dY * tau;
                const double u = ( X - kx ) / hx, v = ( Y - ky ) / hy;
                double bv[ Q ], al[ Q ];
                bern1<P>( v, bv );
                double P0 = 0, P1 = 0, P2 = 0;
                for ( int a = 0; a < Q; ++a ) {
                    double s = 0;
                    for ( int b = 0; b < Q; ++b ) s += c[ a * Q + b ] * bv[ b ];
                    al[ a ] = s;
                    P0 += pp[ a ] * bv[ a ];
                    if constexpr ( MOM ) { P1 += pp[ Q + a ] * bv[ a ]; P2 += pp[ 2 * Q + a ] * bv[ a ]; }
                }
                double g0, g1, g2, ru;
                qp_partials<P>( al, u, g0, g1, g2, ru );
                const double F0 = P0 - ref.r0 + hx * g0, w = gw[ q ] * dt;
                acc.m += w * dY * F0;
                line += w * L * ru;
                if constexpr ( MOM ) {
                    const double F1 = P1 - ref.r1 + hx * ( kx * g0 + hx * g1 );
                    const double F2 = P2 - ref.r2 + hx * ( kx * kx * g0 + 2 * kx * hx * g1 + hx * hx * g2 );
                    acc.mx += w * dY * F1;
                    acc.my += w * dY * Y * F0;
                    acc.m2 += w * dY * ( F2 + Y * Y * F0 );
                }
            }
        }
        if ( last )
            break;
        if ( by_x ) { i += dX > 0 ? 1 : -1; tx = next_x(); }
        else        { j += dY > 0 ? 1 : -1; ty = next_y(); }
        tp = tn;
    }
    return line;
}

/// ONE EDGE of the degree-1 image ( image frame ): its share of the circulations into `acc` ( mass, and the moments about the image's
/// corner for `MOM` ), `int rho ds` returned. An edge along a line of the pixels takes the pixels on the side of its cell ( `GridNewton2D.cuh::grid_image_edge` ).
/// ( Degree 3: `imagep_edge< 3 >` )
template<bool MOM>
__device__ __forceinline__ double image1_edge( const DensImage1 &im, ImageRefs &ref, double X0, double Y0, double X1, double Y1, DensSums &acc ) {
    if ( im.deg == 2 )
        return imagep_edge<2,MOM>( im, ref, X0, Y0, X1, Y1, acc );
    if ( im.deg == 3 )
        return imagep_edge<3,MOM>( im, ref, X0, Y0, X1, Y1, acc );
    const double dX = X1 - X0, dY = Y1 - Y0;
    SI i = knot_cell( im.kx, im.nx, X0 ), j = knot_cell( im.ky, im.ny, Y0 );
    if ( ! ref.set ) {
        ref.r0 = im.p[ ( j * ( im.nx + 1 ) + i ) * 6 ];
        if constexpr ( MOM ) { ref.r1 = im.p[ ( j * ( im.nx + 1 ) + i ) * 6 + 2 ]; ref.r2 = im.p[ ( j * ( im.nx + 1 ) + i ) * 6 + 4 ]; }
        ref.set = true;
    }
    const double L = sqrt( dX * dX + dY * dY );
    if ( ! ( L > 0 ) )
        return 0;
    if ( dX == 0 && dY > 0 && i > 0 && X0 == im.kx[ i ] ) --i;
    if ( dY == 0 && dX < 0 && j > 0 && Y0 == im.ky[ j ] ) --j;
    const double INF = 1e300;
    auto next_x = [&]() { return dX > 0 ? ( i + 1 < im.nx ? ( im.kx[ i + 1 ] - X0 ) / dX : INF ) : dX < 0 ? ( i > 0 ? ( im.kx[ i ] - X0 ) / dX : INF ) : INF; };
    auto next_y = [&]() { return dY > 0 ? ( j + 1 < im.ny ? ( im.ky[ j + 1 ] - Y0 ) / dY : INF ) : dY < 0 ? ( j > 0 ? ( im.ky[ j ] - Y0 ) / dY : INF ) : INF; };
    double tx = fmax( next_x(), 0.0 ), ty = fmax( next_y(), 0.0 ), tp = 0, line = 0;
    const double gt[ 3 ] = { 0.11270166537925831148, 0.5, 0.88729833462074168852 }, gw[ 3 ] = { 5.0 / 18, 8.0 / 18, 5.0 / 18 };
    const SI guard = 2 * ( im.nx + im.ny ) + 4;
    for ( SI g = 0; g < guard; ++g ) {
        const bool by_x = tx < ty;
        double tn = by_x ? tx : ty;
        const bool last = ! ( tn < 1 );
        if ( last ) tn = 1;
        const double dt = tn - tp;
        if ( dt > 0 ) {
            const double kx = im.kx[ i ], hx = im.kx[ i + 1 ] - kx, ky = im.ky[ j ], hy = im.ky[ j + 1 ] - ky;
            const double *c = im.c + ( i * im.ny + j ) * 4, *pp = im.p + ( j * ( im.nx + 1 ) + i ) * 6;
            for ( int q = 0; q < 3; ++q ) {
                const double tau = tp + dt * gt[ q ], X = X0 + dX * tau, Y = Y0 + dY * tau;
                const double u = ( X - kx ) / hx, v = ( Y - ky ) / hy;
                const double al = c[ 0 ] * ( 1 - v ) + c[ 1 ] * v, be = c[ 2 ] * ( 1 - v ) + c[ 3 ] * v;
                double g0, g1, g2;
                q1_partials( al, be, u, g0, g1, g2 );
                const double F0 = pp[ 0 ] * ( 1 - v ) + pp[ 1 ] * v - ref.r0 + hx * g0, w = gw[ q ] * dt;
                acc.m += w * dY * F0;
                line += w * L * ( al * ( 1 - u ) + be * u );
                if constexpr ( MOM ) {
                    const double F1 = pp[ 2 ] * ( 1 - v ) + pp[ 3 ] * v - ref.r1 + hx * ( kx * g0 + hx * g1 );
                    const double F2 = pp[ 4 ] * ( 1 - v ) + pp[ 5 ] * v - ref.r2 + hx * ( kx * kx * g0 + 2 * kx * hx * g1 + hx * hx * g2 );
                    acc.mx += w * dY * F1;
                    acc.my += w * dY * Y * F0;
                    acc.m2 += w * dY * ( F2 + Y * Y * F0 );
                }
            }
        }
        if ( last )
            break;
        if ( by_x ) { i += dX > 0 ? 1 : -1; tx = next_x(); }
        else        { j += dY > 0 ? 1 : -1; ty = next_y(); }
        tp = tn;
    }
    return line;
}

/// the prefixes of row `j` ( `DensImage1::p` ): `F_m` of the whole pixels left of i, at `v = 0` and `v = 1` ( one thread per row ).
/// `deg = 2, 3`: `imagep_prefix_row< deg >`
__device__ __forceinline__ void image1_prefix_row( SI nx, SI ny, SI j, const double *kx, const double *c, double *p, int deg = 1 ) {
    if ( deg == 2 ) {
        imagep_prefix_row<2>( nx, ny, j, kx, c, p );
        return;
    }
    if ( deg == 3 ) {
        imagep_prefix_row<3>( nx, ny, j, kx, c, p );
        return;
    }
    double a[ 6 ] = { 0, 0, 0, 0, 0, 0 };
    for ( SI i = 0; i <= nx; ++i ) {
        for ( int q = 0; q < 6; ++q ) p[ ( j * ( nx + 1 ) + i ) * 6 + q ] = a[ q ];
        if ( i == nx )
            break;
        const double k = kx[ i ], h = kx[ i + 1 ] - k, *cc = c + ( i * ny + j ) * 4;
        for ( int e = 0; e < 2; ++e ) {
            const double al = cc[ e ], be = cc[ 2 + e ];           // ( v = e )
            double g0, g1, g2;
            q1_partials( al, be, 1.0, g0, g1, g2 );
            a[ e ] += h * g0;
            a[ 2 + e ] += h * ( k * g0 + h * g1 );
            a[ 4 + e ] += h * ( k * k * g0 + 2 * k * h * g1 + h * h * g2 );
        }
    }
}

// ---- the gaussians ( `SumOfGaussians.cxx`, the same formulas ) ------------------------------------------------------------

/// the signed standard normal measure of the triangle `( 0, P, Q )`, given by the line of `P Q`: `p` its signed distance to `0`
/// ( positive: `0` on the inner side of the edge, the triangle counterclockwise ), `t0`, `t1` the abscissae of `P`, `Q` along it
/// from the foot of `0` -- what a face of a 3D cell needs too ( `Density3D.cuh::gauss3_cell` )
__device__ __forceinline__ double gauss_wedge_pt( double p, double t0, double t1 ) {
    const double two_pi = 6.283185307179586476925286766559, tail_cut = 8;
    const double ap = fabs( p );
    if ( ! ( ap > 0 ) )
        return 0;
    double acc = 0;
    if ( ap >= tail_cut ) {
        acc = atan( t1 / ap ) - atan( t0 / ap );
    } else {
        if ( t0 < -tail_cut ) {
            const double e = t1 < -tail_cut ? t1 : -tail_cut;
            acc += atan( e / ap ) - atan( t0 / ap );
        }
        if ( t1 > tail_cut ) {
            const double b = t0 > tail_cut ? t0 : tail_cut;
            acc += atan( t1 / ap ) - atan( b / ap );
        }
        const double c0 = t0 > -tail_cut ? t0 : -tail_cut, c1 = t1 < tail_cut ? t1 : tail_cut;
        if ( c1 > c0 ) {
            // composite Gauss-Legendre, 8 points per panel. The CPU takes 4 panels on the core whatever its length; here
            // panels of at most half a ( normalized ) unit, up to the CPU's 4: the same panels on the long edges, ONE ( 8
            // exponentials instead of 32 ) on the short edges of a fine diagram -- whose core is short, so a narrower panel
            // than the CPU's ( measured: one panel of up to 4 units lost 1e-8 of a cell's mass )
            const double gx[ 4 ] = { 0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363 };
            const double gw[ 4 ] = { 0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763 };
            const int np = min( 4, int( ceil( ( c1 - c0 ) * 2 ) ) );   // 1 .. 4
            const double h = ( c1 - c0 ) / ( 2 * np );           // the half-width of a panel
            for ( int k = 0; k < np; ++k ) {
                const double m = c0 + ( 2 * k + 1 ) * h;
#pragma unroll
                for ( int q = 0; q < 4; ++q ) {
#pragma unroll
                    for ( int sg = -1; sg <= 1; sg += 2 ) {
                        const double t = m + sg * h * gx[ q ];
                        const double r2 = ap * ap + t * t;
                        acc += h * gw[ q ] * ( 1 - exp( -r2 / 2 ) ) * ap / r2;
                    }
                }
            }
        }
    }
    return ( p < 0 ? -acc : acc ) / two_pi;
}

/// the signed standard normal measure of the triangle `( 0, P, Q )` ( `SumOfGaussians::wedge_measure` )
__device__ __forceinline__ double gauss_wedge( double Px, double Py, double Qx, double Qy ) {
    const double dx = Qx - Px, dy = Qy - Py;
    const double L = sqrt( dx * dx + dy * dy );
    if ( ! ( L > 0 ) )
        return 0;
    const double ux = dx / L, uy = dy / L, nx = uy, ny = -ux;
    return gauss_wedge_pt( nx * Px + ny * Py, ux * Px + uy * Py, ux * Qx + uy * Qy );
}

/// the corners of an edge `a -> b` ( seed's frame, the seed at `( ox, oy )` ): `sum_g w_g wedge_g`, SIGNED ( counterclockwise
/// positive ) -- what the frozen cells of the step sum ( `Newton2D.cuh::frozen_mass` )
__device__ __forceinline__ double gauss_corners( const DensGauss &g, double ox, double oy, double ax, double ay, double bx, double by ) {
    double res = 0;
    for ( SI q = 0; q < g.nb; ++q ) {
        const double s = g.s[ q ], cx = g.cx[ q ] - ox, cy = g.cy[ q ] - oy;
        res += g.w[ q ] * gauss_wedge( ( ax - cx ) / s, ( ay - cy ) / s, ( bx - cx ) / s, ( by - cy ) / s );
    }
    return res;
}

/// `int rho ds` along the edge `a -> b` ( `SumOfGaussians::facet_mass` ), and for `MOM` the boundary fluxes of the moments into
/// `acc` ( `mx`, `my`, `m2`; the corners' share is the caller's, per gaussian: `gauss_cell` )
template<bool MOM>
__device__ __forceinline__ double gauss_lines( const DensGauss &g, double ox, double oy, double ax, double ay, double bx, double by, DensSums &acc ) {
    const double ex = bx - ax, ey = by - ay;
    const double L = sqrt( ex * ex + ey * ey );
    if ( ! ( L > 0 ) )
        return 0;
    const double ux = ex / L, uy = ey / L;
    const double nx = uy, ny = -ux;                      // outward, the polygon counterclockwise
    double line = 0;
    for ( SI q = 0; q < g.nb; ++q ) {
        const double s = g.s[ q ], w = g.w[ q ];
        const double cx = g.cx[ q ] - ox, cy = g.cy[ q ] - oy;   // the centre in the seed's frame
        const double Ax = ax - cx, Ay = ay - cy;          // the edge from the centre
        const double d = Ax * ( -uy ) + Ay * ux;           // the signed distance from the centre to the line
        const double t0 = Ax * ux + Ay * uy, t1 = t0 + L;
        const double qq = d * d / ( 2 * s * s );
        if ( qq > 700 )
            continue;                                    // nothing, up to rounding
        const double is2 = 0.70710678118654752440 / s;
        const double u0 = t0 * is2, u1 = t1 * is2;
        if ( u0 > 6.5 || u1 < -6.5 )
            continue;                                    // `erf` is +-1 to the last bit on both ends: `J = 0` exactly
        const double J = w * exp( -qq ) * ( erf( u1 ) - erf( u0 ) ) / ( 2 * s * 2.50662827463100050242 );
        line += J;
        if constexpr ( MOM ) {
            // `int ( x - c ) phi = -s^2 circ phi n ds`, `int |x - c|^2 phi = 2 s^2 m - s^2 circ ( ( x - c ) . n ) phi ds`, brought
            // to the seed ( `c - p` the centre in its frame ): the fluxes here, the `m` terms in `gauss_cell`
            const double s2 = s * s, pe = Ax * nx + Ay * ny;
            acc.mx -= s2 * nx * J;
            acc.my -= s2 * ny * J;
            acc.m2 -= s2 * J * ( pe + 2 * ( cx * nx + cy * ny ) );
        }
    }
    return line;
}

/// THE CORNERS OF A WHOLE CELL, gaussian by gaussian ( `edges( f )` visits its edges `f( ax, ay, bx, by )` in order, seed's
/// frame ): the mass of gaussian `g` is `w_g | sum_edges wedge_g |` -- never negative, as the CPU's `| sum |` per triangle of
/// the fan ( the cells far from a narrow bump weigh `1e-22`: their noise must not be a negative mass ). Adds the masses and,
/// for `MOM`, their share of the moments about the seed to `acc` ( sign of the cell's orientation `sg` for the fluxes already
/// there ).
template<bool MOM,class Edges>
__device__ __forceinline__ void gauss_cell( const DensGauss &g, double ox, double oy, const Edges &edges, DensSums &acc ) {
    for ( SI q = 0; q < g.nb; ++q ) {
        const double s = g.s[ q ], cx = g.cx[ q ] - ox, cy = g.cy[ q ] - oy;
        double W = 0;
        edges( [&]( double ax, double ay, double bx, double by ) {
            W += gauss_wedge( ( ax - cx ) / s, ( ay - cy ) / s, ( bx - cx ) / s, ( by - cy ) / s );
        } );
        const double m = g.w[ q ] * fabs( W );
        acc.m += m;
        if constexpr ( MOM ) {
            acc.mx += cx * m;
            acc.my += cy * m;
            acc.m2 += ( 2 * s * s + cx * cx + cy * cy ) * m;
        }
    }
}

// ---- the mesh ( `Mesh.h`, the same formulas ) ------------------------------------------------------------------------------

/// `lambda_i( x, y )` of triangle `e`
__device__ __forceinline__ double mesh_lambda( const DensMesh &m, SI e, int i, double x, double y ) {
    const int n0 = m.tri[ 3 * e ];
    return ( i == 0 ? 1.0 : 0.0 ) + m.grad[ 6 * e + 2 * i ] * ( x - m.px[ n0 ] ) + m.grad[ 6 * e + 2 * i + 1 ] * ( y - m.py[ n0 ] );
}

/// the pieces `T INTERSECT triangle e` of the polygon `( qx, qy )` ( `nq` vertices, counterclockwise, GLOBAL coordinates ) and
/// their integrals, with the moments about the seed `( ox, oy )` for `MOM`: each convex piece is cut by the three half-planes
/// of the triangle, then split in a fan whose triangles integrate the affine density in closed form
/// the polygon `( qx0, qy0 )` ( `nq0 <= 3` vertices, counterclockwise, GLOBAL coordinates ) cut by the three half-planes of
/// triangle `e`, into `( ax, ay )`: its number of vertices ( at most 6 )
__device__ __forceinline__ int mesh_clip( const DensMesh &m, SI e, const double *qx0, const double *qy0, int nq0, double ( &ax )[ 8 ], double ( &ay )[ 8 ] ) {
    double bx[ 8 ], by[ 8 ];
    int nq = nq0;
    for ( int j = 0; j < nq; ++j ) { ax[ j ] = qx0[ j ]; ay[ j ] = qy0[ j ]; }
    for ( int i = 0; i < 3 && nq >= 3; ++i ) {
        int nn = 0;
        double sj = mesh_lambda( m, e, i, ax[ 0 ], ay[ 0 ] );
        for ( int j = 0; j < nq; ++j ) {
            const int k = j + 1 < nq ? j + 1 : 0;
            const double sk = mesh_lambda( m, e, i, ax[ k ], ay[ k ] );
            if ( sj >= 0 ) { bx[ nn ] = ax[ j ]; by[ nn ] = ay[ j ]; ++nn; }
            if ( ( sj >= 0 ) != ( sk >= 0 ) ) {
                const double t = sj / ( sj - sk );
                bx[ nn ] = ax[ j ] + t * ( ax[ k ] - ax[ j ] );
                by[ nn ] = ay[ j ] + t * ( ay[ k ] - ay[ j ] );
                ++nn;
            }
            sj = sk;
        }
        nq = nn;
        for ( int j = 0; j < nq; ++j ) { ax[ j ] = bx[ j ]; ay[ j ] = by[ j ]; }
    }
    return nq;
}

template<bool MOM>
__device__ __forceinline__ void mesh_element( const DensMesh &m, SI e, const double *qx0, const double *qy0, int nq0, double ox, double oy, double sgn, DensSums &acc ) {
    double ax[ 8 ], ay[ 8 ];
    const int nq = mesh_clip( m, e, qx0, qy0, nq0, ax, ay );
    if ( nq < 3 )
        return;

    // the density: `f( x ) = v_0 + grad f . ( x - x_0 )`, `grad f = sum_i v_i G_i`
    const int *t = m.tri + 3 * e;
    const double x0 = m.px[ t[ 0 ] ], y0 = m.py[ t[ 0 ] ], v0 = m.val[ 3 * e ];
    double gfx = 0, gfy = 0;
    for ( int i = 0; i < 3; ++i ) {
        gfx += m.val[ 3 * e + i ] * m.grad[ 6 * e + 2 * i ];
        gfy += m.val[ 3 * e + i ] * m.grad[ 6 * e + 2 * i + 1 ];
    }
    for ( int j = 1; j + 1 < nq; ++j ) {
        const int id[ 3 ] = { 0, j, j + 1 };
        double X[ 3 ], Y[ 3 ], f[ 3 ];
        for ( int c = 0; c < 3; ++c ) {
            X[ c ] = ax[ id[ c ] ] - ox;
            Y[ c ] = ay[ id[ c ] ] - oy;
            f[ c ] = v0 + gfx * ( ax[ id[ c ] ] - x0 ) + gfy * ( ay[ id[ c ] ] - y0 );
        }
        const double T = sgn * 0.5 * ( ( X[ 1 ] - X[ 0 ] ) * ( Y[ 2 ] - Y[ 0 ] ) - ( X[ 2 ] - X[ 0 ] ) * ( Y[ 1 ] - Y[ 0 ] ) );
        const double sf = f[ 0 ] + f[ 1 ] + f[ 2 ];
        acc.m += T * sf / 3;
        if constexpr ( MOM ) {
            // `int lambda_i lambda_j = ( 1 + [ i == j ] ) |T| / 12`, `int lambda_i lambda_j lambda_k = ( 6, 2, 1 ) |T| / 60`
            for ( int a = 0; a < 3; ++a ) {
                acc.mx += T / 12 * X[ a ] * ( sf + f[ a ] );
                acc.my += T / 12 * Y[ a ] * ( sf + f[ a ] );
            }
            double s2 = 0;
            for ( int a = 0; a < 3; ++a )
                for ( int b = 0; b < 3; ++b ) {
                    const double ab = X[ a ] * X[ b ] + Y[ a ] * Y[ b ];
                    for ( int c = 0; c < 3; ++c ) {
                        const int same = ( a == b ) + ( b == c ) + ( a == c );
                        s2 += ab * f[ c ] * ( same == 3 ? 6.0 : same == 1 ? 2.0 : 1.0 );
                    }
                }
            acc.m2 += T / 60 * s2;
        }
    }
}

/// the hierarchy walked with the box `[ lo, hi ]`: `body( e )` for each triangle in a leaf it meets
template<class F>
__device__ __forceinline__ void mesh_walk( const DensMesh &m, double lox, double loy, double hix, double hiy, F &&body ) {
    if ( m.nb == 0 )
        return;
    // the box a little WIDER: a triangle that only touches the region -- along a side it may own ( `mesh_owns` ) -- must not be
    // lost to a rounding of the region's coordinates
    const double mx = 1e-9 * ( hix - lox ) + 1e-12 * fmax( fabs( lox ), fabs( hix ) ), my = 1e-9 * ( hiy - loy ) + 1e-12 * fmax( fabs( loy ), fabs( hiy ) );
    lox -= mx; hix += mx; loy -= my; hiy += my;
    SI stack[ 64 ];
    int top = 0;
    stack[ top++ ] = 0;
    while ( top ) {
        const SI n = stack[ --top ];
        if ( m.bhi[ 2 * n ] < lox || m.blo[ 2 * n ] > hix || m.bhi[ 2 * n + 1 ] < loy || m.blo[ 2 * n + 1 ] > hiy )
            continue;
        const int left = m.links[ 4 * n ];
        if ( left >= 0 ) {
            stack[ top++ ] = m.links[ 4 * n + 1 ];
            stack[ top++ ] = left;
            continue;
        }
        for ( SI e = m.links[ 4 * n + 2 ]; e < m.links[ 4 * n + 3 ]; ++e )
            body( e );
    }
}

// ( a `CodimMesh`: `DensCodim2D.cuh` )
template<bool MOM>
__device__ __forceinline__ void codim_triangle( const DensMesh &m, double ox, double oy, double Xa, double Ya, double Xb, double Yb, double Xc, double Yc, DensSums &acc );
__device__ __forceinline__ double codim_line( const DensMesh &m, double ox, double oy, double ax, double ay, double bx, double by );

/// THE TRIANGLE `( a, b, c )` ( the seed's frame, the seed at `( ox, oy )` ) against the mesh: its SIGNED share of the mass
/// ( the sign of its orientation ) and, for `MOM`, of the moments about the seed, into `acc`
template<bool MOM>
__device__ __forceinline__ void mesh_triangle( const DensMesh &m, double ox, double oy, double Xa, double Ya, double Xb, double Yb, double Xc, double Yc, DensSums &acc ) {
    if ( m.codim ) {
        codim_triangle<MOM>( m, ox, oy, Xa, Ya, Xb, Yb, Xc, Yc, acc );
        return;
    }
    double sgn = 1;
    const double area2 = ( Xb - Xa ) * ( Yc - Ya ) - ( Xc - Xa ) * ( Yb - Ya );
    if ( ! ( area2 != 0 ) )
        return;
    if ( area2 < 0 ) {
        const double tx = Xb, ty = Yb;
        Xb = Xc; Yb = Yc; Xc = tx; Yc = ty;
        sgn = -1;
    }
    const double qx[ 3 ] = { ox + Xa, ox + Xb, ox + Xc }, qy[ 3 ] = { oy + Ya, oy + Yb, oy + Yc };
    mesh_walk( m, fmin( qx[ 0 ], fmin( qx[ 1 ], qx[ 2 ] ) ), fmin( qy[ 0 ], fmin( qy[ 1 ], qy[ 2 ] ) ),
                  fmax( qx[ 0 ], fmax( qx[ 1 ], qx[ 2 ] ) ), fmax( qy[ 0 ], fmax( qy[ 1 ], qy[ 2 ] ) ),
               [&]( SI e ) { mesh_element<MOM>( m, e, qx, qy, 3, ox, oy, sgn, acc ); } );
}

/// WHO COUNTS AN EDGE THAT LIES ON A SIDE OF TRIANGLE `e` ( `Mesh.h::owns_facet`, the same rule ): the edge is held by the triangle
/// across that side as well, and is counted once, decided on the NODES with one strict inequality -- a node is outside the edge's line
/// when `n . x - off > 0`, inside otherwise, the normal in a canonical orientation. The triangle counts the edge iff the line separates
/// its nodes: 1 or 0, never one half
__device__ __forceinline__ bool mesh_owns( const DensMesh &m, SI e, double Ax, double Ay, double Bx, double By ) {
    double nx = By - Ay, ny = Ax - Bx;                   // the normal of the line
    const double nn = sqrt( nx * nx + ny * ny );
    const double sg = fabs( nx ) > 1e-9 * nn ? ( nx < 0 ? -1.0 : 1.0 ) : ( ny < 0 ? -1.0 : 1.0 );
    const double off = nx * Ax + ny * Ay;
    double s[ 3 ], scale = fabs( off );
    const int *t = m.tri + 3 * e;
    for ( int i = 0; i < 3; ++i ) {
        const double dot = nx * m.px[ t[ i ] ] + ny * m.py[ t[ i ] ];
        s[ i ] = sg * ( dot - off );
        scale = fmax( scale, fabs( dot ) );
    }
    const double tol = 1e-11 * scale;
    bool out = false, in = false;
    for ( int i = 0; i < 3; ++i ) {
        out = out || s[ i ] > tol;
        in  = in  || ! ( s[ i ] > tol );
    }
    return out && in;
}

/// `int rho ds` along the edge `a -> b` ( the seed's frame ): the segment cut by each triangle, `f` affine on each piece. An
/// edge ON the boundary of two triangles ( on a mesh line ) is in both, and counted by one of them ( `mesh_owns` )
__device__ __forceinline__ double mesh_line( const DensMesh &m, double ox, double oy, double ax, double ay, double bx, double by ) {
    if ( m.codim )
        return codim_line( m, ox, oy, ax, ay, bx, by );
    const double Ax = ox + ax, Ay = oy + ay, Bx = ox + bx, By = oy + by;
    const double L = sqrt( ( bx - ax ) * ( bx - ax ) + ( by - ay ) * ( by - ay ) );
    if ( ! ( L > 0 ) )
        return 0;
    const double eps = 1e-10;
    double res = 0;
    mesh_walk( m, fmin( Ax, Bx ), fmin( Ay, By ), fmax( Ax, Bx ), fmax( Ay, By ), [&]( SI e ) {
        double t0 = 0, t1 = 1, w = 1;
        for ( int i = 0; i < 3 && t0 < t1; ++i ) {
            const double sa = mesh_lambda( m, e, i, Ax, Ay ), sb = mesh_lambda( m, e, i, Bx, By );
            if ( sa < 0 && sb < 0 ) { t1 = t0; break; }
            if ( fabs( sa ) < eps && fabs( sb ) < eps ) w = mesh_owns( m, e, Ax, Ay, Bx, By ) ? 1.0 : 0.0;   // the segment is on this side
            else if ( sa < 0 )  t0 = fmax( t0, sa / ( sa - sb ) );
            else if ( sb < 0 )  t1 = fmin( t1, sa / ( sa - sb ) );
        }
        if ( ! ( t1 > t0 ) )
            return;
        const int *t = m.tri + 3 * e;
        const double x0 = m.px[ t[ 0 ] ], y0 = m.py[ t[ 0 ] ];
        double gfx = 0, gfy = 0;
        for ( int i = 0; i < 3; ++i ) {
            gfx += m.val[ 3 * e + i ] * m.grad[ 6 * e + 2 * i ];
            gfy += m.val[ 3 * e + i ] * m.grad[ 6 * e + 2 * i + 1 ];
        }
        const double fa = m.val[ 3 * e ] + gfx * ( Ax + t0 * ( Bx - Ax ) - x0 ) + gfy * ( Ay + t0 * ( By - Ay ) - y0 );
        const double fb = m.val[ 3 * e ] + gfx * ( Ax + t1 * ( Bx - Ax ) - x0 ) + gfy * ( Ay + t1 * ( By - Ay ) - y0 );
        res += w * L * ( t1 - t0 ) * 0.5 * ( fa + fb );
    } );
    return res;
}

// ---- inside a ball ( a sink ) ------------------------------------------------------------------------------------------

/// what a cell accumulates inside its ball: `DensSums`, and `sph`, the sphere's share of `d m / d r2` ( `int_{arc} rho ds / 2 r` )
struct BallSums {
    double m = 0, mx = 0, my = 0, m2 = 0, sph = 0;

    /// a region of moments `R`, arcs `J` ( about the center ), times `sgn`, for the affine density `r0 + gx y_x + gy y_y`
    __device__ __forceinline__ void add( const sdot::integration::DiscMoments<double> &R, const sdot::integration::ArcTrig<double> &J,
                                         double r0, double gx, double gy, double r, double sgn ) {
        const auto &M = R.M;
        m   += sgn * ( r0 * M[ 0 ][ 0 ] + gx * M[ 1 ][ 0 ] + gy * M[ 0 ][ 1 ] );
        mx  += sgn * ( r0 * M[ 1 ][ 0 ] + gx * M[ 2 ][ 0 ] + gy * M[ 1 ][ 1 ] );
        my  += sgn * ( r0 * M[ 0 ][ 1 ] + gx * M[ 1 ][ 1 ] + gy * M[ 0 ][ 2 ] );
        m2  += sgn * ( r0 * ( M[ 2 ][ 0 ] + M[ 0 ][ 2 ] ) + gx * ( M[ 3 ][ 0 ] + M[ 1 ][ 2 ] ) + gy * ( M[ 2 ][ 1 ] + M[ 0 ][ 3 ] ) );
        sph += sgn * 0.5 * ( r0 * J.J[ 0 ][ 0 ] + r * ( gx * J.J[ 1 ][ 0 ] + gy * J.J[ 0 ][ 1 ] ) );
    }
};

/// the triangle `( 0, a, b )` ( the center's frame ) inter the disc `|y|^2 <= r2`: its moments into `R`, the arcs of its edge `[ a, b ]`
/// into `J` ( those of the sectors: where the edge leaves the disc ), signed by its orientation
__device__ __forceinline__ void edge_in_ball( double ax, double ay, double bx, double by, double r2,
                                             sdot::integration::DiscMoments<double> &R, sdot::integration::ArcTrig<double> &J ) {
    namespace ig = sdot::integration;
    ig::add_edge_in_disc( R, ax, ay, bx, by, r2, 1.0 );
    double t0, t1;
    if ( ! ig::clip_segment( ax, ay, bx, by, r2, t0, t1 ) ) {
        J.add_between( ax, ay, bx, by, 1.0 );
        return;
    }
    if ( t0 > 0 ) J.add_between( ax, ay, ax + t0 * ( bx - ax ), ay + t0 * ( by - ay ), 1.0 );
    if ( t1 < 1 ) J.add_between( ax + t1 * ( bx - ax ), ay + t1 * ( by - ay ), bx, by, 1.0 );
}

/// THE TRIANGLE `( 0, a, b )` of the seed's frame ( the seed `( ox, oy )`, the center of the ball ) against the mesh, INSIDE the ball:
/// each element cuts it ( `mesh_clip` ), and the piece is a polygon inter the disc with an affine density. Signed by the orientation
/// of the triangle, as `mesh_triangle`
__device__ __forceinline__ void mesh_triangle_in_ball( const DensMesh &m, double ox, double oy, double Xb, double Yb, double Xc, double Yc, double r2, BallSums &acc ) {
    namespace ig = sdot::integration;
    double sgn = 1;
    const double area2 = Xb * Yc - Xc * Yb;
    if ( ! ( area2 != 0 ) || ! ( r2 > 0 ) )
        return;
    if ( area2 < 0 ) {
        const double tx = Xb, ty = Yb;
        Xb = Xc; Yb = Yc; Xc = tx; Yc = ty;
        sgn = -1;
    }
    const double r = sqrt( r2 );
    const double qx[ 3 ] = { ox, ox + Xb, ox + Xc }, qy[ 3 ] = { oy, oy + Yb, oy + Yc };
    // ( the box of the triangle inter that of the ball )
    const double lox = fmax( fmin( qx[ 0 ], fmin( qx[ 1 ], qx[ 2 ] ) ), ox - r ), hix = fmin( fmax( qx[ 0 ], fmax( qx[ 1 ], qx[ 2 ] ) ), ox + r );
    const double loy = fmax( fmin( qy[ 0 ], fmin( qy[ 1 ], qy[ 2 ] ) ), oy - r ), hiy = fmin( fmax( qy[ 0 ], fmax( qy[ 1 ], qy[ 2 ] ) ), oy + r );
    if ( ! ( lox <= hix ) || ! ( loy <= hiy ) )
        return;
    mesh_walk( m, lox, loy, hix, hiy, [&]( SI e ) {
        double ax[ 8 ], ay[ 8 ];
        const int nq = mesh_clip( m, e, qx, qy, 3, ax, ay );
        if ( nq < 3 )
            return;
        ig::DiscMoments<double> R;
        ig::ArcTrig<double> J;
        for ( int j = 0; j < nq; ++j ) {
            const int k = j + 1 < nq ? j + 1 : 0;
            edge_in_ball( ax[ j ] - ox, ay[ j ] - oy, ax[ k ] - ox, ay[ k ] - oy, r2, R, J );
        }
        // the density about the center: `f( o + y ) = f( o ) + grad f . y`
        const int *t = m.tri + 3 * e;
        double gfx = 0, gfy = 0;
        for ( int i = 0; i < 3; ++i ) {
            gfx += m.val[ 3 * e + i ] * m.grad[ 6 * e + 2 * i ];
            gfy += m.val[ 3 * e + i ] * m.grad[ 6 * e + 2 * i + 1 ];
        }
        const double r0 = m.val[ 3 * e ] + gfx * ( ox - m.px[ t[ 0 ] ] ) + gfy * ( oy - m.py[ t[ 0 ] ] );
        acc.add( R, J, r0, gfx, gfy, r, sgn );
    } );
}

// ---- the dispatch: one edge of a cell, whatever the density ------------------------------------------------------------

/// what a cell keeps from one edge to the next ( the image's references )
template<class D> struct DensState {};
template<> struct DensState<DensImage> { ImageRefs ref; };
template<> struct DensState<DensImage1> { ImageRefs ref; };
/// the mesh: the first vertex of the cell, the apex of the fan of triangles that its mass is made of
template<> struct DensState<DensMesh> { double x0 = 0, y0 = 0; bool set = false; };

/// ONE EDGE of a FROZEN cell ( the step ) of the seed `( ox, oy )`, `a -> b` in the seed's frame: its SIGNED share of the mass
/// ( counterclockwise positive: a cell that turns inside out weighs less than nothing )
template<class D>
__device__ __forceinline__ void density_edge_mass( const D &dens, DensState<D> &st, double ox, double oy, double ax, double ay, double bx, double by,
                                                   DensSums &acc ) {
    if constexpr ( std::is_same_v<D,DensImage> ) {
        const double Ox = ox - dens.x0, Oy = oy - dens.y0;
        image_edge<false>( dens, st.ref, Ox + ax, Oy + ay, Ox + bx, Oy + by, acc );
    } else if constexpr ( std::is_same_v<D,DensImage1> ) {
        const double Ox = ox - dens.x0, Oy = oy - dens.y0;
        image1_edge<false>( dens, st.ref, Ox + ax, Oy + ay, Ox + bx, Oy + by, acc );
    } else if constexpr ( std::is_same_v<D,DensMesh> ) {
        if ( ! st.set ) { st.x0 = ax; st.y0 = ay; st.set = true; }
        mesh_triangle<false>( dens, ox, oy, st.x0, st.y0, ax, ay, bx, by, acc );
    } else
        acc.m += gauss_corners( dens, ox, oy, ax, ay, bx, by );
}

/// THE IMAGE'S sums of a counterclockwise walk turned into the cell's: `sg` the sign of its area; the moments about the seed
/// ( `mx`, `my`, `m2` = the cost of the cell ). Either image ( `DensImage`, `DensImage1` ).
template<class Im>
__device__ __forceinline__ DensSums image_finish( const Im &dens, DensSums acc, double sg, double ox, double oy ) {
    DensSums r;
    r.m = sg * acc.m;
    // about the image's corner -> about the seed `P`
    const double Px = ox - dens.x0, Py = oy - dens.y0;
    const double mx = sg * acc.mx, my = sg * acc.my, m2 = sg * acc.m2;
    r.mx = mx - Px * r.m;
    r.my = my - Py * r.m;
    r.m2 = m2 - 2 * ( Px * mx + Py * my ) + ( Px * Px + Py * Py ) * r.m;
    return r;
}

} // namespace sdot::gpu2d

#include "DensCodim2D.cuh"
