#pragma once

// =====================================================================================
// A `CodimMesh` ON THE CARD, 2D ( segments ): what `Density2D.cuh::mesh_triangle` and `mesh_line` do when the `DensMesh` they are
// given says `codim` ( `DensityHost2D.cuh::CodimDensityHost` fills it ). The same walks as a triangle mesh, the CPU's integrals
// ( `CodimMesh.h` ):
//
//   * `codim = 1`, A STAGE OF THE CONTINUATION ( `sdotplan/convolved/CodimMesh.h` ): on the ENVELOPE of M ( the `DensMesh`'s triangles,
//     where `d` and `rho` are affine: `dist` and `val` at the corners ), `norm rho exp( -d^2 / s^2 )`, integrated in closed form on
//     each piece of a fan triangle cut by an element ( `integration/GaussDividedDifferences.h`, `CodimMeshElementDensity`'s
//     formulas: the mass, the moments, the facets ), plus the constant `back` everywhere ( the blend );
//   * `codim = 2`, THE MEASURE ON M ( the last stage ): `rho` on the segments of M, each clipped by the fan triangles ( the mass and the
//     moments, two Gauss points: `rho x` is quadratic, `rho |x|^2` cubic ), and on a facet the mass a unit move of it sweeps,
//     `sum rho / | u . n |` at the crossings of M ( `CodimMeasureDensity::facet_part`: a crossing decided on the nodes of M, counted once ).
//
// The elements whose distance is over `8 s` are skipped, as on the CPU ( `CodimMesh::negligible` ).
// =====================================================================================

#include "../integration/GaussDividedDifferences.h"

namespace sdot::gpu2d {

/// `sum_q f_q G( 0, u_0 .. u_n, u_q, extra... )` pieces: `G` of the `n + 1` corners plus `k` repeated ones ( `idx` )
__device__ __forceinline__ double codim_g( int n, const double *u, int k, const int *idx ) {
    double x[ sdot::gauss_dd::MAX_NODES ];
    for ( int i = 0; i <= n; ++i ) x[ i ] = u[ i ];
    for ( int j = 0; j < k; ++j ) x[ n + 1 + j ] = u[ idx[ j ] ];
    return sdot::gauss_dd::G<8>( 0, x, n + k );          // ( at most 4 corners and 3 repeated: 7 nodes )
}

/// the affine `rho` ( `val`, times `norm` ) and `d / s` of element `e` at `( x, y )`
__device__ __forceinline__ void codim_fields( const DensMesh &m, SI e, double x, double y, double &f, double &u ) {
    f = 0; u = 0;
    for ( int i = 0; i < 3; ++i ) {
        const double l = mesh_lambda( m, e, i, x, y );
        f += l * m.val[ 3 * e + i ];
        u += l * m.dist[ 3 * e + i ];
    }
    f *= m.norm;
    u *= m.inv_s;
}

/// a constant `f` on the triangle `( X, Y )` ( the seed's frame ) of signed area `T`
template<bool MOM>
__device__ __forceinline__ void codim_const_triangle( double T, const double ( &X )[ 3 ], const double ( &Y )[ 3 ], double f, DensSums &acc ) {
    const double m = T * f;
    acc.m += m;
    if constexpr ( MOM ) {
        acc.mx += m * ( X[ 0 ] + X[ 1 ] + X[ 2 ] ) / 3;
        acc.my += m * ( Y[ 0 ] + Y[ 1 ] + Y[ 2 ] ) / 3;
        double s = 0;
        for ( int a = 0; a < 3; ++a )
            for ( int b = a; b < 3; ++b )
                s += X[ a ] * X[ b ] + Y[ a ] * Y[ b ];
        acc.m2 += m * s / 6;
    }
}

/// THE SMOOTHED DENSITY ON ONE ELEMENT: the polygon `( qx0, qy0 )` ( `nq0 <= 3`, counterclockwise, global ) cut by element `e`, its
/// fan integrated in closed form ( `CodimMeshElementDensity::integrate_moments_over_simplex`, `D = 2` ), times `sgn`
template<bool MOM>
__device__ __forceinline__ void codim_element( const DensMesh &m, SI e, const double *qx0, const double *qy0, int nq0, double ox, double oy, double sgn, DensSums &acc ) {
    double ax[ 8 ], ay[ 8 ];
    const int nq = mesh_clip( m, e, qx0, qy0, nq0, ax, ay );
    if ( nq < 3 )
        return;
    double f0, u0;
    codim_fields( m, e, ax[ 0 ], ay[ 0 ], f0, u0 );
    for ( int j = 1; j + 1 < nq; ++j ) {
        const int id[ 3 ] = { 0, j, j + 1 };
        double X[ 3 ], Y[ 3 ], f[ 3 ], u[ 3 ];
        for ( int c = 0; c < 3; ++c ) {
            X[ c ] = ax[ id[ c ] ] - ox;
            Y[ c ] = ay[ id[ c ] ] - oy;
            if ( c == 0 ) { f[ 0 ] = f0; u[ 0 ] = u0; }
            else codim_fields( m, e, ax[ id[ c ] ], ay[ id[ c ] ], f[ c ], u[ c ] );
        }
        const double det = ( X[ 1 ] - X[ 0 ] ) * ( Y[ 2 ] - Y[ 0 ] ) - ( X[ 2 ] - X[ 0 ] ) * ( Y[ 1 ] - Y[ 0 ] );
        const double ad = sgn * fabs( det );
        if ( ! ( ad != 0 ) )
            continue;
        for ( int q = 0; q < 3; ++q ) {
            const int e1[ 1 ] = { q };
            acc.m += ad * f[ q ] * codim_g( 2, u, 1, e1 );
            if constexpr ( MOM ) {
                for ( int r = 0; r < 3; ++r ) {
                    const int e2[ 2 ] = { q, r };
                    const double g2 = ad * f[ q ] * ( q == r ? 2.0 : 1.0 ) * codim_g( 2, u, 2, e2 );
                    acc.mx += g2 * X[ r ];
                    acc.my += g2 * Y[ r ];
                    for ( int t = 0; t < 3; ++t ) {
                        const int e3[ 3 ] = { q, r, t };
                        const int same = ( q == r ) + ( r == t ) + ( q == t );
                        acc.m2 += ad * f[ q ] * ( X[ r ] * X[ t ] + Y[ r ] * Y[ t ] ) * ( same == 3 ? 6.0 : same == 1 ? 2.0 : 1.0 ) * codim_g( 2, u, 3, e3 );
                    }
                }
            }
        }
    }
}

/// whether element `e` is under `exp( -64 )` everywhere ( `CodimMesh::negligible` )
__device__ __forceinline__ bool codim_negligible( const DensMesh &m, SI e ) {
    const double d = fmin( m.dist[ 3 * e ], fmin( m.dist[ 3 * e + 1 ], m.dist[ 3 * e + 2 ] ) );
    return d * m.inv_s > 8;
}

/// the walk of a hierarchy of boxes ( `[ nb, 2 ]` boxes, `[ nb, 4 ]` links ) with the box `[ lo, hi ]` widened a little ( `mesh_walk` )
template<class F>
__device__ __forceinline__ void codim_walk( SI nb, const double *blo, const double *bhi, const int *links, double lox, double loy, double hix, double hiy, F &&body ) {
    if ( nb == 0 )
        return;
    const double mx = 1e-9 * ( hix - lox ) + 1e-12 * fmax( fabs( lox ), fabs( hix ) ), my = 1e-9 * ( hiy - loy ) + 1e-12 * fmax( fabs( loy ), fabs( hiy ) );
    lox -= mx; hix += mx; loy -= my; hiy += my;
    SI stack[ 64 ];
    int top = 0;
    stack[ top++ ] = 0;
    while ( top ) {
        const SI n = stack[ --top ];
        if ( bhi[ 2 * n ] < lox || blo[ 2 * n ] > hix || bhi[ 2 * n + 1 ] < loy || blo[ 2 * n + 1 ] > hiy )
            continue;
        const int left = links[ 4 * n ];
        if ( left >= 0 ) {
            stack[ top++ ] = links[ 4 * n + 1 ];
            stack[ top++ ] = left;
            continue;
        }
        for ( SI e = links[ 4 * n + 2 ]; e < links[ 4 * n + 3 ]; ++e )
            body( e );
    }
}

/// THE MEASURE ON M in the counterclockwise triangle `( qx, qy )` ( global ), times `sgn`: each segment of M clipped by its three sides
template<bool MOM>
__device__ __forceinline__ void codim_measure_triangle( const DensMesh &m, const double ( &qx )[ 3 ], const double ( &qy )[ 3 ], double ox, double oy, double sgn, DensSums &acc ) {
    codim_walk( m.mnb, m.mblo, m.mbhi, m.mlinks, fmin( qx[ 0 ], fmin( qx[ 1 ], qx[ 2 ] ) ), fmin( qy[ 0 ], fmin( qy[ 1 ], qy[ 2 ] ) ),
                fmax( qx[ 0 ], fmax( qx[ 1 ], qx[ 2 ] ) ), fmax( qy[ 0 ], fmax( qy[ 1 ], qy[ 2 ] ) ), [&]( SI e ) {
        const int n0 = m.mseg[ 2 * e ], n1 = m.mseg[ 2 * e + 1 ];
        const double Ax = m.mx[ n0 ], Ay = m.my[ n0 ], Bx = m.mx[ n1 ], By = m.my[ n1 ];
        double t0 = 0, t1 = 1;
        for ( int i = 0; i < 3 && t0 < t1; ++i ) {
            const int k = i + 1 < 3 ? i + 1 : 0;
            const double ex = qx[ k ] - qx[ i ], ey = qy[ k ] - qy[ i ];
            const double sa = ex * ( Ay - qy[ i ] ) - ey * ( Ax - qx[ i ] ), sb = ex * ( By - qy[ i ] ) - ey * ( Bx - qx[ i ] );
            if ( sa < 0 && sb < 0 ) { t1 = t0; break; }
            if ( sa < 0 )      t0 = fmax( t0, sa / ( sa - sb ) );
            else if ( sb < 0 ) t1 = fmin( t1, sa / ( sa - sb ) );
        }
        if ( ! ( t1 > t0 ) )
            return;
        const double L = sqrt( ( Bx - Ax ) * ( Bx - Ax ) + ( By - Ay ) * ( By - Ay ) ), ra = m.mrho[ n0 ], rb = m.mrho[ n1 ];
        const double w = sgn * L * ( t1 - t0 );
        const double r0 = ra + t0 * ( rb - ra ), r1 = ra + t1 * ( rb - ra );
        acc.m += w * 0.5 * ( r0 + r1 );
        if constexpr ( MOM ) {
            // two Gauss points on `[ t0, t1 ]`: `rho x` quadratic, `rho |x|^2` cubic
            const double g[ 2 ] = { 0.21132486540518711775, 0.78867513459481288225 };
            for ( int q = 0; q < 2; ++q ) {
                const double tau = t0 + ( t1 - t0 ) * g[ q ];
                const double X = Ax + tau * ( Bx - Ax ) - ox, Y = Ay + tau * ( By - Ay ) - oy, r = ra + tau * ( rb - ra );
                acc.mx += 0.5 * w * r * X;
                acc.my += 0.5 * w * r * Y;
                acc.m2 += 0.5 * w * r * ( X * X + Y * Y );
            }
        }
    } );
}

/// THE TRIANGLE `( a, b, c )` ( the seed's frame ) against a `CodimMesh` ( `mesh_triangle` for `m.codim` )
template<bool MOM>
__device__ __forceinline__ void codim_triangle( const DensMesh &m, double ox, double oy, double Xa, double Ya, double Xb, double Yb, double Xc, double Yc, DensSums &acc ) {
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
    if ( m.codim == 2 ) {
        codim_measure_triangle<MOM>( m, qx, qy, ox, oy, sgn, acc );
        return;
    }
    mesh_walk( m, fmin( qx[ 0 ], fmin( qx[ 1 ], qx[ 2 ] ) ), fmin( qy[ 0 ], fmin( qy[ 1 ], qy[ 2 ] ) ),
                  fmax( qx[ 0 ], fmax( qx[ 1 ], qx[ 2 ] ) ), fmax( qy[ 0 ], fmax( qy[ 1 ], qy[ 2 ] ) ),
               [&]( SI e ) { if ( ! codim_negligible( m, e ) ) codim_element<MOM>( m, e, qx, qy, 3, ox, oy, sgn, acc ); } );
    if ( m.back != 0 ) {                                 // ( the blend's background, on the whole cell )
        const double X[ 3 ] = { Xa, Xb, Xc }, Y[ 3 ] = { Ya, Yb, Yc };
        codim_const_triangle<MOM>( 0.5 * area2, X, Y, m.back, acc );
    }
}

/// `int rho ds` along the edge `a -> b` ( the seed's frame ) of a `CodimMesh` ( `mesh_line` for `m.codim` ): a stage, the smoothed density
/// on the pieces of the edge in the elements ( the rule of `mesh_owns` for an edge on a side ) plus the background; the measure, the
/// mass a unit move of the facet sweeps
__device__ __forceinline__ double codim_line( const DensMesh &m, double ox, double oy, double ax, double ay, double bx, double by ) {
    const double Ax = ox + ax, Ay = oy + ay, Bx = ox + bx, By = oy + by;
    const double L = sqrt( ( bx - ax ) * ( bx - ax ) + ( by - ay ) * ( by - ay ) );
    if ( ! ( L > 0 ) )
        return 0;
    double res = 0;
    if ( m.codim == 2 ) {
        // ( `CodimMeasureDensity::facet_part`: the nodes of M on either side of the facet's line, `s > tol` outside, a canonical normal )
        double nx = By - Ay, ny = Ax - Bx;
        const double nn = sqrt( nx * nx + ny * ny );
        const double sg = fabs( nx ) > 1e-9 * nn ? ( nx < 0 ? -1.0 : 1.0 ) : ( ny < 0 ? -1.0 : 1.0 );
        const double off = nx * Ax + ny * Ay, ux = ( Bx - Ax ) / L, uy = ( By - Ay ) / L;
        codim_walk( m.mnb, m.mblo, m.mbhi, m.mlinks, fmin( Ax, Bx ), fmin( Ay, By ), fmax( Ax, Bx ), fmax( Ay, By ), [&]( SI e ) {
            const int nd[ 2 ] = { m.mseg[ 2 * e ], m.mseg[ 2 * e + 1 ] };
            double s[ 2 ], scale = fabs( off );
            for ( int i = 0; i < 2; ++i ) {
                const double dot = nx * m.mx[ nd[ i ] ] + ny * m.my[ nd[ i ] ];
                s[ i ] = sg * ( dot - off );
                scale = fmax( scale, fabs( dot ) );
            }
            const double tol = 1e-11 * scale;
            const bool out0 = s[ 0 ] > tol, out1 = s[ 1 ] > tol;
            if ( out0 == out1 )
                return;
            const int o = out0 ? 0 : 1, in = 1 - o;
            const double t = s[ in ] > -tol ? 1.0 : s[ o ] / ( s[ o ] - s[ in ] );
            const double x = m.mx[ nd[ o ] ] + t * ( m.mx[ nd[ in ] ] - m.mx[ nd[ o ] ] ), y = m.my[ nd[ o ] ] + t * ( m.my[ nd[ in ] ] - m.my[ nd[ o ] ] );
            const double r = m.mrho[ nd[ o ] ] + t * ( m.mrho[ nd[ in ] ] - m.mrho[ nd[ o ] ] );
            // on the facet itself: its abscissa along `a -> b`
            const double tau = ( ( x - Ax ) * ux + ( y - Ay ) * uy ) / L, ttol = 1e-12;
            if ( tau < -ttol || tau > 1 + ttol )
                return;
            const double dx = m.mx[ nd[ 1 ] ] - m.mx[ nd[ 0 ] ], dy = m.my[ nd[ 1 ] ] - m.my[ nd[ 0 ] ], dl = sqrt( dx * dx + dy * dy );
            const double un = fabs( ( dx * nx + dy * ny ) / ( dl * nn ) );
            if ( un > 0 )
                res += r / un;
        } );
        return res;
    }
    const double eps = 1e-10;
    mesh_walk( m, fmin( Ax, Bx ), fmin( Ay, By ), fmax( Ax, Bx ), fmax( Ay, By ), [&]( SI e ) {
        if ( codim_negligible( m, e ) )
            return;
        double t0 = 0, t1 = 1, w = 1;
        for ( int i = 0; i < 3 && t0 < t1; ++i ) {
            const double sa = mesh_lambda( m, e, i, Ax, Ay ), sb = mesh_lambda( m, e, i, Bx, By );
            if ( sa < 0 && sb < 0 ) { t1 = t0; break; }
            if ( fabs( sa ) < eps && fabs( sb ) < eps ) w = mesh_owns( m, e, Ax, Ay, Bx, By ) ? 1.0 : 0.0;
            else if ( sa < 0 )  t0 = fmax( t0, sa / ( sa - sb ) );
            else if ( sb < 0 )  t1 = fmin( t1, sa / ( sa - sb ) );
        }
        if ( ! ( t1 > t0 ) || w == 0 )
            return;
        double f[ 2 ], u[ 2 ];
        codim_fields( m, e, Ax + t0 * ( Bx - Ax ), Ay + t0 * ( By - Ay ), f[ 0 ], u[ 0 ] );
        codim_fields( m, e, Ax + t1 * ( Bx - Ax ), Ay + t1 * ( By - Ay ), f[ 1 ], u[ 1 ] );
        double g = 0;
        for ( int q = 0; q < 2; ++q ) {
            const int e1[ 1 ] = { q };
            g += f[ q ] * codim_g( 1, u, 1, e1 );
        }
        res += w * L * ( t1 - t0 ) * g;
    } );
    return res + m.back * L;
}

} // namespace sdot::gpu2d
