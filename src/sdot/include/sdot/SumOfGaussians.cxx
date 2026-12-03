#pragma once

#include <loom/support/common_macros.h>
#include <loom/support/containers/Vector.h>
#include "SumOfGaussians.h"
#include <loom/support/math.h>
#include "integration/StdGaussian2.h"
#include <algorithm>

// Mathematics goes through `sdot::` (`loom/support/math.h`), NEVER through `std::`.
//
// It is not a style preference: `std::exp` / `std::atan` / `std::erf` on a `float`
// do not exist in CUDA device code (they lower to intrinsics that the device compiler
// cannot resolve), whereas the toolkit's overloads do exist. `sdot::` designates
// one or the other depending on the target, in a single place.
//
// `sqrt` is included even though it works everywhere (it is a native instruction): a rule that
// tolerates an exception is not a rule that gets followed.

#define UTP SDOT_TEMPLATE_DECL_FOR_SumOfGaussians
#define DTP SumOfGaussians<SDOT_TEMPLATE_ARGS_FOR_SumOfGaussians>

namespace sdot {

UTP HD auto DTP::kernel_at( SI i, const auto &x ) const {
    struct Kernel { TF phi; TF r2; TF s; };

    const TF s = sigma_of( i );
    TF r2 = 0;
    for ( PI c = 0; c < ct_dim; ++c ) {
        const TF e = TF( x[ c ] ) - center_of( i, c );
        r2 += e * e;
    }

    // `( 2 pi s^2 ) ^ ( -d/2 )`, written as an integer power of `1 / ( s sqrt( 2 pi ) )`: d
    // multiplications instead of a `pow`, and `ct_dim` being known at compile time the loop
    // disappears.
    const TF two_pi = TF( 6.283185307179586476925286766559 );
    const TF inv = TF( 1 ) / ( s * sdot::sqrt( two_pi ) );
    TF norm = 1;
    for ( int k = 0; k < ct_dim; ++k )
        norm *= inv;

    return Kernel{ norm * sdot::exp( - r2 / ( 2 * s * s ) ), r2, s };
}

UTP HD typename DTP::TF DTP::value_at( const auto &x ) const {
    const SI n = nb_terms();
    TF res = 0;
    for ( SI i = 0; i < n; ++i )
        res += weight_of( i ) * kernel_at( i, x ).phi;
    return res;
}

UTP HD auto DTP::gradient_at( const auto &x ) const {
    // `d/dx exp( -r^2 / 2s^2 ) = - ( x - c ) / s^2 * ...`: the gradient of a gaussian points towards
    // its center, with the factor `1 / s^2`.
    const SI n = nb_terms();
    auto res = Vector<TF,ct_dim>::zeros();
    for ( SI i = 0; i < n; ++i ) {
        const auto k = kernel_at( i, x );
        const TF f = weight_of( i ) * k.phi / ( k.s * k.s );
        for ( PI c = 0; c < ct_dim; ++c )
            res[ c ] -= f * ( TF( x[ c ] ) - center_of( i, c ) );
    }
    return res;
}

UTP HD void DTP::add_value_grad_at( auto &&grad_dist, const auto &x, TF g ) const {
    auto add_to = []( auto &&dst, TF v ) {
        if constexpr ( ! DECAYED_TYPE_OF( dst )::surely_null )
            atomic_add( dst.ref(), v );
    };

    // nothing requested: not a read, not an exponential. The test is at COMPILE time, so
    // a pure forward does not pay for the existence of this block.
    if constexpr ( DECAYED_TYPE_OF( grad_dist.weights )::surely_null
                && DECAYED_TYPE_OF( grad_dist.positions )::surely_null
                && DECAYED_TYPE_OF( grad_dist.sigmas )::surely_null ) {
        return;
    } else {
        const SI n = nb_gaussians;
        for ( SI i = 0; i < n; ++i ) {
            const auto k = kernel_at( i, x );
            const TF w = TF( weights( i ) );

            // d rho / d w_i = the normalized kernel
            add_to( grad_dist.weights( i ), g * k.phi );

            // d rho / d c_i = w_i * phi * ( x - c_i ) / s^2   ( the gradient AT x, sign flipped )
            if constexpr ( ! DECAYED_TYPE_OF( grad_dist.positions )::surely_null ) {
                const TF f = g * w * k.phi / ( k.s * k.s );
                for ( PI c = 0; c < ct_dim; ++c )
                    add_to( grad_dist.positions( i, c ), f * ( TF( x[ c ] ) - TF( positions( i, c ) ) ) );
            }

            // d rho / d s_i = w_i * phi * ( r^2 / s^3 - d / s ): the first term comes from
            // the exponential, the second from the normalization constant `s^-d`.
            add_to( grad_dist.sigmas( i ),
                    g * w * k.phi * ( k.r2 / ( k.s * k.s * k.s ) - TF( ct_dim ) / k.s ) * ( TF( sigmas( i ) ) / k.s ) );
        }
    }
}

// ---- exact integration in 2D ------------------------------------------------------------------
// See `SumOfGaussians.h` for the reduction. The corner, the triangle and the edge in the standard frame are
// `integration/StdGaussian2.h`'s; here, the methods.

UTP HD typename DTP::TF DTP::facet_mass( const auto &pc, int cut ) const requires ( ct_dim == 2 || ct_dim == 3 ) {
    if constexpr ( ct_dim == 2 )
        return facet_mass_2d( pc, cut );
    else
        return facet_mass_3d( pc, cut );
}

UTP HD typename DTP::TF DTP::facet_mass_2d( const auto &pc, int cut ) const {
    const int nb = pc.nb_vertices();
    const int j = cut + 1 < nb ? cut + 1 : 0;
    const TF ax = TF( pc.coord( cut, 0 ) ), ay = TF( pc.coord( cut, 1 ) );
    const TF ex = TF( pc.coord( j, 0 ) ) - ax, ey = TF( pc.coord( j, 1 ) ) - ay;
    const TF L = sdot::sqrt( ex * ex + ey * ey );
    if ( ! ( L > 0 ) )
        return 0;
    const TF ux = ex / L, uy = ey / L;                    // the tangent, and a normal
    const TF nx = -uy, ny = ux;
    TF res = 0;
    const SI ng = nb_terms();
    for ( SI i = 0; i < ng; ++i ) {
        const TF s = sigma_of( i ), m = weight_of( i );
        const TF px = ax - center_of( i, 0 ), py = ay - center_of( i, 1 );
        const TF d = px * nx + py * ny;                   // the signed distance from the center to the line
        const TF t0 = px * ux + py * uy, t1 = t0 + L;
        const TF q = d * d / ( 2 * s * s );
        if ( q > TF( 700 ) )
            continue;                                    // nothing, up to rounding
        const TF is2 = TF( 0.70710678118654752440 ) / s;
        const TF E = sdot::erf( t1 * is2 ) - sdot::erf( t0 * is2 );
        res += m * sdot::exp( -q ) * E / ( 2 * s * TF( 2.50662827463100050242 ) );   // `sqrt( 2 pi )`
    }
    return res;
}

UTP HD typename DTP::TF DTP::facet_mass_3d( const auto &pc, int cut ) const {
    // the unit normal of the face: the sum of the cross products of its fan, all of the same orientation ( a convex face )
    const auto pt = [&]( int i ) { return Vector<TF,3>( Function(), [&]( PI c ) { return TF( pc.coord( i, int( c ) ) ); } ); };
    TF N[ 3 ] = { 0, 0, 0 };
    int o0 = -1;                                         // a vertex of the face: the distance to its plane is read there
    pc.for_each_facet_triangle( cut, [&]( int o, int a, int b ) {
        o0 = o;
        const auto O = pt( o ), A = pt( a ), B = pt( b );
        const TF ax = A[ 0 ] - O[ 0 ], ay = A[ 1 ] - O[ 1 ], az = A[ 2 ] - O[ 2 ];
        const TF bx = B[ 0 ] - O[ 0 ], by = B[ 1 ] - O[ 1 ], bz = B[ 2 ] - O[ 2 ];
        TF cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
        if ( N[ 0 ] * cx + N[ 1 ] * cy + N[ 2 ] * cz < 0 ) { cx = -cx; cy = -cy; cz = -cz; }
        N[ 0 ] += cx; N[ 1 ] += cy; N[ 2 ] += cz;
    } );
    const TF nn = sdot::sqrt( N[ 0 ] * N[ 0 ] + N[ 1 ] * N[ 1 ] + N[ 2 ] * N[ 2 ] );
    if ( ! ( nn > 0 ) )
        return 0;
    const TF n[ 3 ] = { N[ 0 ] / nn, N[ 1 ] / nn, N[ 2 ] / nn };

    // an orthonormal frame `( u, w )` of the plane: `u` from the axis `n` is the least aligned with
    const TF an[ 3 ] = { sdot::fabs( n[ 0 ] ), sdot::fabs( n[ 1 ] ), sdot::fabs( n[ 2 ] ) };
    const int k = an[ 0 ] < an[ 1 ] ? ( an[ 0 ] < an[ 2 ] ? 0 : 2 ) : ( an[ 1 ] < an[ 2 ] ? 1 : 2 );
    TF u[ 3 ] = { -n[ k ] * n[ 0 ], -n[ k ] * n[ 1 ], -n[ k ] * n[ 2 ] };
    u[ k ] += 1;
    const TF nu = sdot::sqrt( u[ 0 ] * u[ 0 ] + u[ 1 ] * u[ 1 ] + u[ 2 ] * u[ 2 ] );
    for ( int c = 0; c < 3; ++c )
        u[ c ] /= nu;
    const TF w[ 3 ] = { n[ 1 ] * u[ 2 ] - n[ 2 ] * u[ 1 ], n[ 2 ] * u[ 0 ] - n[ 0 ] * u[ 2 ], n[ 0 ] * u[ 1 ] - n[ 1 ] * u[ 0 ] };

    // `rho = w_i * phi_1( d / s ) / s * phi_2( y / s ) / s^2`: the 1D factor across the plane, times the 2D standard measure of
    // the face in the scaled in-plane coordinates -- the sum over the fan, each triangle positive
    const auto P0 = pt( o0 );
    TF res = 0;
    const SI ng = nb_terms();
#if ! defined( __CUDA_ARCH__ )
    // on the host, the measure of the face is the sum of the corners of its EDGES, each once and counterclockwise ( the corners of the fan
    // cancel along its inner edges ): the edges are listed once per facet, in the absolute in-plane coordinates `( u . x, w . x )`,
    // instead of a walk over the cell for each gaussian and three corners per triangle ( `ed[ 4 * e + ... ]`: `A_u, A_w, B_u, B_w` )
    thread_local std::vector<TF> ed;
    ed.clear();
    TF gu = 0, gw = 0, lo[ 3 ], hi[ 3 ];
    for ( int d = 0; d < 3; ++d ) lo[ d ] = hi[ d ] = P0[ d ];
    pc.for_each_facet_triangle( cut, [&]( int, int a, int b ) {
        for ( int v : { a, b } ) {
            const auto P = pt( v );
            const TF pu = P[ 0 ] * u[ 0 ] + P[ 1 ] * u[ 1 ] + P[ 2 ] * u[ 2 ], pw = P[ 0 ] * w[ 0 ] + P[ 1 ] * w[ 1 ] + P[ 2 ] * w[ 2 ];
            ed.push_back( pu );
            ed.push_back( pw );
            gu += pu;
            gw += pw;
            for ( int d = 0; d < 3; ++d ) { lo[ d ] = sdot::fmin( lo[ d ], P[ d ] ); hi[ d ] = sdot::fmax( hi[ d ], P[ d ] ); }
        }
    } );
    const std::size_t ne = ed.size() / 4;
    if ( ne == 0 )
        return 0;
    gu /= TF( 2 * ne );
    gw /= TF( 2 * ne );                                  // ( the mean of the ends: inside the convex face )
    for ( std::size_t e = 0; e < ne; ++e ) {             // the right normal of each edge out of the face
        TF *E = ed.data() + 4 * e;
        if ( ( E[ 3 ] - E[ 1 ] ) * ( E[ 0 ] - gu ) - ( E[ 2 ] - E[ 0 ] ) * ( E[ 1 ] - gw ) < 0 ) {
            std::swap( E[ 0 ], E[ 2 ] );
            std::swap( E[ 1 ], E[ 3 ] );
        }
    }
    for ( SI i = 0; i < ng; ++i ) {
        const TF s = sigma_of( i ), is = 1 / s;
        const TF c[ 3 ] = { center_of( i, 0 ), center_of( i, 1 ), center_of( i, 2 ) };
        TF d2 = 0;                                       // ( farther than `9 s` from the box of the face: nothing, as `far3` )
        for ( int d = 0; d < 3; ++d ) {
            const TF e = sdot::fmax( sdot::fmax( lo[ d ] - c[ d ], c[ d ] - hi[ d ] ), TF( 0 ) );
            d2 += e * e;
        }
        if ( ! ( d2 < 81 * s * s ) )
            continue;
        const TF d = ( P0[ 0 ] - c[ 0 ] ) * n[ 0 ] + ( P0[ 1 ] - c[ 1 ] ) * n[ 1 ] + ( P0[ 2 ] - c[ 2 ] ) * n[ 2 ];
        const TF cu = c[ 0 ] * u[ 0 ] + c[ 1 ] * u[ 1 ] + c[ 2 ] * u[ 2 ], cw = c[ 0 ] * w[ 0 ] + c[ 1 ] * w[ 1 ] + c[ 2 ] * w[ 2 ];
        TF acc = 0;
        for ( std::size_t e = 0; e < ne; ++e ) {
            const TF *E = ed.data() + 4 * e;
            acc += wedge_measure( Vector<TF,2>( Values(), ( E[ 0 ] - cu ) * is, ( E[ 1 ] - cw ) * is ),
                                  Vector<TF,2>( Values(), ( E[ 2 ] - cu ) * is, ( E[ 3 ] - cw ) * is ) );
        }
        res += weight_of( i ) * sdot::exp( - d * d / ( 2 * s * s ) ) * ( acc < 0 ? -acc : acc ) / ( s * TF( 2.50662827463100050242 ) );
    }
#else
    for ( SI i = 0; i < ng; ++i ) {
        const TF s = sigma_of( i );
        const TF c[ 3 ] = { center_of( i, 0 ), center_of( i, 1 ), center_of( i, 2 ) };
        const TF d = ( P0[ 0 ] - c[ 0 ] ) * n[ 0 ] + ( P0[ 1 ] - c[ 1 ] ) * n[ 1 ] + ( P0[ 2 ] - c[ 2 ] ) * n[ 2 ];
        const TF q = d * d / ( 2 * s * s );
        if ( q > TF( 700 ) )
            continue;                                    // nothing, up to rounding
        const auto proj = [&]( int v ) {
            const auto P = pt( v );
            const TF e[ 3 ] = { P[ 0 ] - c[ 0 ], P[ 1 ] - c[ 1 ], P[ 2 ] - c[ 2 ] };
            return Vector<TF,2>( Values(), ( e[ 0 ] * u[ 0 ] + e[ 1 ] * u[ 1 ] + e[ 2 ] * u[ 2 ] ) / s,
                                           ( e[ 0 ] * w[ 0 ] + e[ 1 ] * w[ 1 ] + e[ 2 ] * w[ 2 ] ) / s );
        };
        TF acc = 0;
        pc.for_each_facet_triangle( cut, [&]( int o, int a, int b ) {
            acc += std_triangle_measure( Vector<Vector<TF,2>,3>( Values(), proj( o ), proj( a ), proj( b ) ) );
        } );
        res += weight_of( i ) * sdot::exp( -q ) * acc / ( s * TF( 2.50662827463100050242 ) );   // `sqrt( 2 pi )`
    }
#endif
    return res;
}

UTP HD typename DTP::TF DTP::wedge_measure( const auto &P, const auto &Q ) const {
    return integration::std_wedge_measure<TF>( P, Q, tail_cut, nb_panels );      // ( `integration/StdGaussian2.h` )
}

UTP HD typename DTP::TF DTP::std_triangle_measure( const auto &ys ) const {
    return integration::std_triangle_measure<TF>( ys, tail_cut, nb_panels );
}

UTP HD typename DTP::EdgeInfo DTP::edge_info( const auto &A, const auto &B, const auto &C ) const {
    const auto e = integration::std_edge_info<TF>( A, B, C );
    return EdgeInfo{ e.n, e.p, e.j0, e.j1a };
}

UTP HD typename DTP::TF DTP::integrate_over_simplex( const auto &pts ) const {
    static_assert( ct_dim == 2 || ct_dim == 3, "the exact path is 2D and 3D; beyond that we go through PointwiseDensity" );
    if constexpr ( ct_dim == 3 )
        return moment3<4>( pts );
    else {

    // the diameter of the triangle, for the choice of the rule ( during a continuation only: at `s = 0` the integral is exact )
    TF diam2 = 0;
    if ( terms && conv_s > 0 )
        for ( int a = 0; a < 3; ++a )
            for ( int b = a + 1; b < 3; ++b ) {
                const TF dx = pts[ a ][ 0 ] - pts[ b ][ 0 ], dy = pts[ a ][ 1 ] - pts[ b ][ 1 ];
                diam2 = sdot::fmax( diam2, dx * dx + dy * dy );
            }

    const SI n = nb_terms();
    TF res = 0;
    for ( SI i = 0; i < n; ++i ) {
        const TF s = sigma_of( i );
        if ( diam2 > 0 && s * s > quadrature_ratio * quadrature_ratio * diam2 ) {
            res += quadrature_term( i, pts );
            continue;
        }
        const auto ys = Vector<Vector<TF,2>,3>( Function(), [&]( PI k ) {
            return Vector<TF,2>( Function(), [&]( PI c ) { return ( pts[ k ][ c ] - center_of( i, c ) ) / s; } );
        } );
        res += weight_of( i ) * std_triangle_measure( ys );
    }
    return res;
    }
}

UTP template<int K> HD typename DTP::TF DTP::integrate_moment_over_simplex( const auto &pts ) const requires ( ct_dim == 2 || ct_dim == 3 ) {
    if constexpr ( ct_dim == 3 )
        return moment3<K>( pts );
    else {
    const SI n = nb_terms();
    TF res = 0;
    for ( SI i = 0; i < n; ++i ) {
        const TF s = sigma_of( i );
        const TF c[ 2 ] = { center_of( i, 0 ), center_of( i, 1 ) };
        const auto ys = Vector<Vector<TF,2>,3>( Function(), [&]( PI k ) {
            return Vector<TF,2>( Function(), [&]( PI d ) { return ( pts[ k ][ d ] - c[ d ] ) / s; } );
        } );
        const TF M = std_triangle_measure( ys );
        if constexpr ( K == 3 ) {
            res += weight_of( i ) * M;
            continue;
        }

        TF N[ 2 ] = { 0, 0 }, P = 0;      // sum_e n_e J_e, sum_e p_e J_e
        for ( int k = 0; k < 3; ++k ) {
            const auto ei = edge_info( ys[ k ], ys[ ( k + 1 ) % 3 ], ys[ ( k + 2 ) % 3 ] );
            N[ 0 ] += ei.n[ 0 ] * ei.j0;
            N[ 1 ] += ei.n[ 1 ] * ei.j0;
            P += ei.p * ei.j0;
        }
        if constexpr ( K < 2 )
            res += weight_of( i ) * ( c[ K ] * M - s * N[ K ] );
        else
            res += weight_of( i ) * ( ( c[ 0 ] * c[ 0 ] + c[ 1 ] * c[ 1 ] ) * M - 2 * s * ( c[ 0 ] * N[ 0 ] + c[ 1 ] * N[ 1 ] )
                                      + s * s * ( 2 * M - P ) );
    }
    return res;
    }
}

UTP HD typename DTP::TF DTP::quadrature_term( SI i, const auto &pts ) const {
    // Dunavant's degree 5 rule: the centroid, and two orbits of three points ( barycentric `( a, b, b )` )
    const TF ax = pts[ 1 ][ 0 ] - pts[ 0 ][ 0 ], ay = pts[ 1 ][ 1 ] - pts[ 0 ][ 1 ];
    const TF bx = pts[ 2 ][ 0 ] - pts[ 0 ][ 0 ], by = pts[ 2 ][ 1 ] - pts[ 0 ][ 1 ];
    TF area = ( ax * by - ay * bx ) / 2;
    area = area < 0 ? -area : area;
    const TF s = sigma_of( i );
    const TF cx = center_of( i, 0 ), cy = center_of( i, 1 );
    auto f = [&]( TF l0, TF l1, TF l2 ) {
        const TF x = l0 * pts[ 0 ][ 0 ] + l1 * pts[ 1 ][ 0 ] + l2 * pts[ 2 ][ 0 ] - cx;
        const TF y = l0 * pts[ 0 ][ 1 ] + l1 * pts[ 1 ][ 1 ] + l2 * pts[ 2 ][ 1 ] - cy;
        return sdot::exp( - ( x * x + y * y ) / ( 2 * s * s ) );
    };
    const TF a1 = TF( 0.059715871789770 ), b1 = TF( 0.470142064105115 );
    const TF a2 = TF( 0.797426985353087 ), b2 = TF( 0.101286507323456 );
    const TF acc = TF( 0.225 ) * f( TF( 1 ) / 3, TF( 1 ) / 3, TF( 1 ) / 3 )
                 + TF( 0.132394152788506 ) * ( f( a1, b1, b1 ) + f( b1, a1, b1 ) + f( b1, b1, a1 ) )
                 + TF( 0.125939180544827 ) * ( f( a2, b2, b2 ) + f( b2, a2, b2 ) + f( b2, b2, a2 ) );
    return weight_of( i ) * area * acc / ( TF( 6.283185307179586476925286766559 ) * s * s );
}

UTP HD void DTP::integrate_over_simplex_bwd( const auto &pts, TF g, auto &&grad_pts, auto &&grad_dist ) const {
    static_assert( ct_dim == 2 || ct_dim == 3, "the exact path is 2D and 3D; beyond that we go through PointwiseDensity" );
    if constexpr ( ct_dim == 3 )
        moment3_bwd<4>( pts, g, grad_pts, grad_dist );
    else {

    auto add_to = []( auto &&dst, TF v ) {
        if constexpr ( ! DECAYED_TYPE_OF( dst )::surely_null )
            atomic_add( dst.ref(), v );
    };

    const SI n = nb_gaussians;
    for ( SI i = 0; i < n; ++i ) {
        const TF s = sigma_of( i );
        const TF w = TF( weights( i ) );
        const auto ys = Vector<Vector<TF,2>,3>( Function(), [&]( PI k ) {
            return Vector<TF,2>( Function(), [&]( PI c ) { return ( pts[ k ][ c ] - TF( positions( i, c ) ) ) / s; } );
        } );

        // one pass over the three edges: each one pays into its TWO vertices (with the
        // barycentric weight that is 1 at one and 0 at the other), and into sigma via `y . n`.
        auto dm = Vector<Vector<TF,2>,3>( Function(), []( PI ) { return Vector<TF,2>::zeros(); } );
        TF dsig = 0;
        for ( SI k = 0; k < 3; ++k ) {
            const SI k1 = ( k + 1 ) % 3, k2 = ( k + 2 ) % 3;
            const auto ei = edge_info( ys[ k ], ys[ k1 ], ys[ k2 ] );
            for ( PI c = 0; c < 2; ++c ) {
                dm[ k  ][ c ] += ei.j1a * ei.n[ c ];
                dm[ k1 ][ c ] += ( ei.j0 - ei.j1a ) * ei.n[ c ];
            }
            dsig += ei.p * ei.j0;
        }

        // the vertices, then the center -- which is MINUS their sum (translating the triangle and the
        // gaussian together changes nothing), which avoids a second differentiation.
        const TF f = g * w / s;
        auto dc = Vector<TF,2>::zeros();
        for ( SI k = 0; k < 3; ++k ) {
            for ( PI c = 0; c < 2; ++c ) {
                grad_pts[ k ][ c ] += f * dm[ k ][ c ];
                dc[ c ] -= f * dm[ k ][ c ];
            }
        }

        if constexpr ( ! DECAYED_TYPE_OF( grad_dist.positions )::surely_null )
            for ( PI c = 0; c < 2; ++c )
                add_to( grad_dist.positions( i, c ), dc[ c ] );

        add_to( grad_dist.sigmas( i ), - f * dsig * ( TF( sigmas( i ) ) / s ) );   // `d sigma' / d sigma`
        add_to( grad_dist.weights( i ), g * std_triangle_measure( ys ) );
    }
    }
}

UTP HD typename DTP::EdgeMoments DTP::edge_moments( const auto &A, const auto &B, const auto &C ) const {
    const auto e = integration::std_edge_moments<TF>( A, B, C );      // ( `integration/StdGaussian2.h` )
    EdgeMoments res{ e.n, e.p, {}, {} };
    for ( int q = 0; q < 4; ++q ) { res.j[ q ] = e.j[ q ]; res.ja[ q ] = e.ja[ q ]; }
    return res;
}

UTP template<int K> HD void DTP::integrate_moment_over_simplex_bwd( const auto &pts, TF g, auto &&grad_pts, auto &&grad_dist ) const requires ( ct_dim == 2 || ct_dim == 3 ) {
    if constexpr ( ct_dim == 3 )
        moment3_bwd<K>( pts, g, grad_pts, grad_dist );
    else {
    auto add_to = []( auto &&dst, TF v ) {
        if constexpr ( ! DECAYED_TYPE_OF( dst )::surely_null )
            atomic_add( dst.ref(), v );
    };

    const SI n = nb_gaussians;
    for ( SI i = 0; i < n; ++i ) {
        const TF s = sigma_of( i );
        const TF w = TF( weights( i ) );
        const TF c[ 2 ] = { TF( positions( i, 0 ) ), TF( positions( i, 1 ) ) };
        const auto ys = Vector<Vector<TF,2>,3>( Function(), [&]( PI k ) {
            return Vector<TF,2>( Function(), [&]( PI d ) { return ( pts[ k ][ d ] - c[ d ] ) / s; } );
        } );

        // the moment's polynomial in the standard frame, `p( c + s y )`, on the basis `1, y_0, y_1, |y|^2`
        TF a[ 4 ] = { 0, 0, 0, 0 };
        if constexpr ( K < 2 ) {
            a[ 0 ] = c[ K ];
            a[ 1 + K ] = s;
        } else if constexpr ( K == 2 ) {
            a[ 0 ] = c[ 0 ] * c[ 0 ] + c[ 1 ] * c[ 1 ];
            a[ 1 ] = 2 * s * c[ 0 ];
            a[ 2 ] = 2 * s * c[ 1 ];
            a[ 3 ] = s * s;
        } else {
            a[ 0 ] = 1;
        }

        // the vertices ( standard frame: `d / d y_k`, without `w` ), and `N = sum_e n_e J_e`, `Pp = sum_e p_e J_e`
        auto dm = Vector<Vector<TF,2>,3>( Function(), []( PI ) { return Vector<TF,2>::zeros(); } );
        TF N[ 2 ] = { 0, 0 }, Pp = 0;
        for ( SI k = 0; k < 3; ++k ) {
            const SI k1 = ( k + 1 ) % 3, k2 = ( k + 2 ) % 3;
            const auto em = edge_moments( ys[ k ], ys[ k1 ], ys[ k2 ] );
            TF ja = 0, jb = 0;
            for ( int q = 0; q < 4; ++q ) {
                ja += a[ q ] * em.ja[ q ];
                jb += a[ q ] * ( em.j[ q ] - em.ja[ q ] );
            }
            for ( PI d = 0; d < 2; ++d ) {
                dm[ k  ][ d ] += ja * em.n[ d ];
                dm[ k1 ][ d ] += jb * em.n[ d ];
                N[ d ] += em.n[ d ] * em.j[ 0 ];
            }
            Pp += em.p * em.j[ 0 ];
        }
        const TF M = std_triangle_measure( ys );

        // `I / w`, `Int_T grad p rho / w` ( G ) and `Int_T grad p . ( x - c ) rho / w` ( H ), from the exact moments:
        // `Int y phi = - N`, `Int |y|^2 phi = 2 M - Pp`
        TF Iw = 0, G[ 2 ] = { 0, 0 }, H = 0;
        if constexpr ( K < 2 ) {
            Iw = c[ K ] * M - s * N[ K ];
            G[ K ] = M;
            H = - s * N[ K ];
        } else if constexpr ( K == 2 ) {
            const TF cN = c[ 0 ] * N[ 0 ] + c[ 1 ] * N[ 1 ], y2 = 2 * M - Pp;
            Iw = ( c[ 0 ] * c[ 0 ] + c[ 1 ] * c[ 1 ] ) * M - 2 * s * cN + s * s * y2;
            for ( int d = 0; d < 2; ++d )
                G[ d ] = 2 * ( c[ d ] * M - s * N[ d ] );
            H = 2 * ( - s * cN + s * s * y2 );
        } else {
            Iw = M;
        }

        // `d I / d P_k = w dm_k / s`; the center gets `w G - sum_k d I / d P_k`, sigma `( w H - w sum_k dm_k . y_k ) / s`
        const TF f = g * w / s;
        TF dc[ 2 ] = { g * w * G[ 0 ], g * w * G[ 1 ] }, ds = g * w * H;
        for ( SI k = 0; k < 3; ++k )
            for ( PI d = 0; d < 2; ++d ) {
                grad_pts[ k ][ d ] += f * dm[ k ][ d ];
                dc[ d ] -= f * dm[ k ][ d ];
                ds -= g * w * dm[ k ][ d ] * ys[ k ][ d ];
            }

        if constexpr ( ! DECAYED_TYPE_OF( grad_dist.positions )::surely_null )
            for ( PI d = 0; d < 2; ++d )
                add_to( grad_dist.positions( i, d ), dc[ d ] );
        add_to( grad_dist.sigmas( i ), ds / s * ( TF( sigmas( i ) ) / s ) );   // `d sigma' / d sigma`
        add_to( grad_dist.weights( i ), g * Iw );
    }
    }
}

// ---- exact integration in 3D ------------------------------------------------------------------
// See `SumOfGaussians.h` ( `face3` ): every integral over a tetrahedron goes to its four faces, in the standard frame of
// the gaussian -- the mass by the cones from the center ( the sibling of the 2D corners, `gpu/Density3D.cuh` ), the moments
// and the adjoints by divergence and Reynolds, whose face integrals split into `phi_1( h )` times 2D moments of the face.

namespace detail {
    LOOM_CONSTANT( double sqrt_2_over_pi ) = 0.79788456080286535588;

    /// `Phi3( x ) / x`, `x >= 0`, `Phi3( r ) = P( |X| <= r )` for the standard normal of R^3 ( its series below 0.5 )
    template<class TF> HD TF g3_phi3_over_x( TF x ) {
        if ( x < TF( 0.5 ) ) {
            const TF y = -x * x / 2;
            TF s = 0, t = 1;
            for ( int k = 0; k < 30; ++k ) {
                const TF term = t / TF( 2 * k + 3 );
                s += term;
                if ( sdot::fabs( term ) < TF( 1e-18 ) )
                    break;
                t *= y / TF( k + 1 );
            }
            return TF( sqrt_2_over_pi ) * x * x * s;
        }
        return ( sdot::erf( x * TF( 0.70710678118654752440 ) ) - TF( sqrt_2_over_pi ) * x * sdot::exp( -x * x / 2 ) ) / x;
    }

    /// THE CONE OF A FACE, the per-face part of `g3_cone_edge`: `Psi( R ) / rho^2`, `Psi( R ) = Int_h^R Phi3( r ) / r^2 dr = erf( h' ) / h -
    /// erf( R' ) / R` ( `x' = x / sqrt 2` ), `R^2 = h^2 + rho^2`, `h >= 0` the distance from the center to the face's plane -- what does not
    /// depend on the edge is computed once per face, and `K( rho2 )` at each node is a few operations or one `erfc`:
    ///   * `R <= 2`: the series `sum_k a_k ( R^2(k+1) - h^2(k+1) ) / ( R^2 - h^2 ) = sum_j B_j( h^2 ) R^2j`, a polynomial in `R^2` whose
    ///     coefficients `B_j = a_j + h^2 B_( j+1 )` are the face's ( 28 terms: past them, below 1e-22 for `R <= 2` );
    ///   * `R > 2`, `rho^2 < 0.05`: the Taylor series of `Psi` in `delta = R - h = rho^2 / ( R + h ) < 0.0127`, `Psi / rho^2 = sum_m D_m
    ///     delta^m / ( R + h )`, `D_m = f^( m )( h ) / ( m + 1 )!`, `f = Phi3 / r^2` ( by Leibniz, `Phi3'` from the Hermite polynomials );
    ///   * elsewhere the closed form, one `erfc` -- for `h >= 1` as `erf( h' ) / ( h R ( R + h ) ) + ( erfc( R' ) - erfc( h' ) ) / ( R
    ///     rho^2 )`, whose difference cancels only as `erfc( h' )`: `( erf( h' ) / h - erf( R' ) / R ) / rho^2` lost `2 h^2 eps / rho^2`,
    ///     3e-11 on the edges of a face 7 widths away.
    /// The three agree to rounding where they meet ( the regions are those of the series and quadrature they replace ).
    template<class TF> struct G3Face {
        static constexpr int NB = 28, ND = 12;
        TF h, inf, erf_h, erfc_h;
        TF B[ NB ], D[ ND ];
        bool has_B = false, has_D = false;

        HD void set( TF h_ ) {
            h = h_;
            // ( one special function: `erfc_h` is read for `h >= 1` only, where `erf_h = 1 - erfc_h` is exact to `eps` )
            if ( h >= 1 ) {
                erfc_h = sdot::erfc( h * TF( 0.70710678118654752440 ) );
                erf_h = 1 - erfc_h;
                inf = erf_h / h;
            } else if ( h >= TF( 0.5 ) ) {
                erf_h = sdot::erf( h * TF( 0.70710678118654752440 ) );
                erfc_h = 1 - erf_h;
                inf = erf_h / h;
            } else {
                inf = g3_phi3_over_x( h ) + TF( sqrt_2_over_pi ) * sdot::exp( -h * h / 2 );
                erf_h = inf * h;
                erfc_h = 1 - erf_h;
            }
            has_B = has_D = false;
        }

        HD void make_B() {
            const double a[ NB ] = {
                1.32980760133810882e-01, -1.99471140200716338e-02, 2.37465643096090862e-03, -2.30869375232310584e-04, 1.88893125190072293e-05,
                -1.33193870326333027e-06, 8.24533482972537809e-08, -4.54705964874561297e-09, 2.26023432832384253e-10, -1.02248695805126212e-11,
                4.24352294843409193e-13, -1.62668379689973509e-14, 5.79303346474264631e-16, -1.92625496980358946e-17, 6.00660151874237533e-19,
                -1.76330158220656871e-20, 4.88982791704342561e-22, -1.28486469291681598e-23, 3.20782683116883871e-25, -7.62836868387711691e-27,
                1.73180019955128348e-28, -3.76098023134874675e-30, 7.82812721603578270e-32, -1.56429412905476924e-33, 3.00589852249740011e-35,
                -5.56243921071725002e-37, 9.92623832215536160e-39, -1.71034808182501519e-40 };   // `sqrt( 2 / pi ) ( -1/2 )^k / k! / ( ( 2k+3 ) ( 2k+2 ) )`
            const TF y = h * h;
            B[ NB - 1 ] = TF( a[ NB - 1 ] );
            for ( int j = NB - 2; j >= 0; --j )
                B[ j ] = TF( a[ j ] ) + y * B[ j + 1 ];
            has_B = true;
        }

        HD void make_D() {
            const TF y = h * h, e = sdot::exp( -y / 2 );
            TF He[ ND + 1 ];                             // `( d/dr )^k exp( -r^2 / 2 ) = ( -1 )^k He_k( r ) exp( -r^2 / 2 )`
            He[ 0 ] = 1;
            He[ 1 ] = h;
            for ( int k = 1; k < ND; ++k )
                He[ k + 1 ] = h * He[ k ] - TF( k ) * He[ k - 1 ];
            auto ed = [&]( int k ) { return k < 0 ? TF( 0 ) : ( k & 1 ? -He[ k ] : He[ k ] ) * e; };
            TF P[ ND ];                                  // `Phi3^( i )( h )`: `Phi3' = sqrt( 2 / pi ) r^2 exp( -r^2 / 2 )`
            P[ 0 ] = erf_h - TF( sqrt_2_over_pi ) * h * e;
            for ( int i = 1; i < ND; ++i ) {
                const int k = i - 1;
                P[ i ] = TF( sqrt_2_over_pi ) * ( y * ed( k ) + TF( 2 * k ) * h * ed( k - 1 ) + TF( k * ( k - 1 ) ) * ed( k - 2 ) );
            }
            TF Rm[ ND ];                                 // `( r^-2 )^( j ) = ( -1 )^j ( j + 1 )! r^-( j + 2 )`
            TF g = 1 / y;
            for ( int j = 0; j < ND; ++j ) {
                Rm[ j ] = g;
                g *= - TF( j + 2 ) / h;
            }
            TF fact = 1;
            for ( int m = 0; m < ND; ++m ) {
                fact *= TF( m + 1 );
                TF s = 0, C = 1;                         // `C( m, i )`
                for ( int i = 0; i <= m; ++i ) {
                    s += C * P[ i ] * Rm[ m - i ];
                    C = C * TF( m - i ) / TF( i + 1 );
                }
                D[ m ] = s / fact;
            }
            has_D = true;
        }

        /// `Psi( R ) / rho^2`
        HD TF K( TF rho2 ) {
            const TF x = h * h + rho2;
            if ( x <= 4 ) {
                if ( ! has_B )
                    make_B();
                TF s = B[ NB - 1 ];
                for ( int j = NB - 2; j >= 0; --j )
                    s = B[ j ] + x * s;
                return s;
            }
            const TF R = sdot::sqrt( x );
            if ( rho2 < TF( 0.05 ) ) {
                if ( ! has_D )
                    make_D();
                const TF d = rho2 / ( R + h );
                TF s = D[ ND - 1 ];
                for ( int m = ND - 2; m >= 0; --m )
                    s = D[ m ] + d * s;
                return s / ( R + h );
            }
            if ( h >= 1 )
                return erf_h / ( h * R * ( R + h ) ) + ( sdot::erfc( R * TF( 0.70710678118654752440 ) ) - erfc_h ) / ( R * rho2 );
            return ( inf - sdot::erf( R * TF( 0.70710678118654752440 ) ) / R ) / rho2;
        }
    };

    /// the Gauss-Legendre rules of 3 to 8 nodes on `[ -1, 1 ]`, and the one a panel of half-width `hw` ( standard units ) takes: the fewest
    /// nodes whose error is at rounding there ( measured, `exp_cone_edge_bench.cpp`: 3e-15 relative on the edges at the bounds, so that a
    /// change of rule as an edge moves is no jump past rounding )
    LOOM_CONSTANT( double g3_gl_x[ 6 ][ 8 ] ) = {
        { -7.74596669241483404e-01, 0, 7.74596669241483404e-01 },
        { -8.61136311594052573e-01, -3.39981043584856257e-01, 3.39981043584856257e-01, 8.61136311594052573e-01 },
        { -9.06179845938663964e-01, -5.38469310105683108e-01, 0, 5.38469310105683108e-01, 9.06179845938663964e-01 },
        { -9.32469514203152050e-01, -6.61209386466264482e-01, -2.38619186083196905e-01, 2.38619186083196905e-01, 6.61209386466264482e-01, 9.32469514203152050e-01 },
        { -9.49107912342758486e-01, -7.41531185599394460e-01, -4.05845151377397184e-01, 0, 4.05845151377397184e-01, 7.41531185599394460e-01, 9.49107912342758486e-01 },
        { -9.60289856497536287e-01, -7.96666477413626728e-01, -5.25532409916328991e-01, -1.83434642495649808e-01, 1.83434642495649808e-01, 5.25532409916328991e-01, 7.96666477413626728e-01, 9.60289856497536287e-01 } };
    LOOM_CONSTANT( double g3_gl_w[ 6 ][ 8 ] ) = {
        { 5.55555555555555580e-01, 8.88888888888888840e-01, 5.55555555555555580e-01 },
        { 3.47854845137453850e-01, 6.52145154862546095e-01, 6.52145154862546095e-01, 3.47854845137453850e-01 },
        { 2.36926885056189085e-01, 4.78628670499366471e-01, 5.68888888888888888e-01, 4.78628670499366471e-01, 2.36926885056189085e-01 },
        { 1.71324492379170357e-01, 3.60761573048138606e-01, 4.67913934572691037e-01, 4.67913934572691037e-01, 3.60761573048138606e-01, 1.71324492379170357e-01 },
        { 1.29484966168869703e-01, 2.79705391489276645e-01, 3.81830050505118923e-01, 4.17959183673469403e-01, 3.81830050505118923e-01, 2.79705391489276645e-01, 1.29484966168869703e-01 },
        { 1.01228536290376259e-01, 2.22381034453374482e-01, 3.13706645877887269e-01, 3.62683783378361990e-01, 3.62683783378361990e-01, 3.13706645877887269e-01, 2.22381034453374482e-01, 1.01228536290376259e-01 } };
    template<class TF> HD int g3_nodes_for( TF hw ) {
        return hw <= TF( 0.02 ) ? 3 : hw <= TF( 0.07 ) ? 4 : hw <= TF( 0.2 ) ? 5 : hw <= TF( 0.3 ) ? 6 : hw <= TF( 0.5 ) ? 7 : 8;
    }

    /// an edge's share of the cone of a face: `sign( p ) Int_t0^t1 |p| Psi( R ) / rho^2 dt` ( `rho^2 = p^2 + t^2` ), `F` the face ( its `h`
    /// ), `p`, `t0`, `t1` the edge's line as in `wedge_measure`. Past `R = 8`, `Psi = Psi_inf - 1 / R` to the last bits, and its integral is
    /// closed -- for a piece of two units at least: a shorter one is a difference of close values of the antiderivative ( 4e-11 on a piece
    /// of 0.002 ), the quadrature takes it with the rest
    template<class TF> HD TF g3_cone_edge( G3Face<TF> &F, TF p, TF t0, TF t1 ) {
        const TF h = F.h, ap = p < 0 ? -p : p;
        if ( ! ( ap > 0 ) )
            return 0;
        const TF q2 = h * h + p * p, inf = F.inf;
        auto T = [&]( TF t ) {
            const TF S = sdot::sqrt( q2 + t * t );
            return h > TF( 1e-12 ) ? sdot::atan( h * t / ( ap * S ) ) / h : t / ( ap * S );
        };
        auto tail = [&]( TF a, TF b ) { return inf * ( sdot::atan( b / ap ) - sdot::atan( a / ap ) ) - T( b ) + T( a ); };
        const TF tc = sdot::sqrt( sdot::fmax( 64 - q2, TF( 0 ) ) );
        TF acc = 0, c0 = t0, c1 = t1;
        if ( sdot::fmin( t1, -tc ) - t0 >= 2 ) {
            c0 = sdot::fmin( t1, -tc );
            acc += tail( t0, c0 );
        }
        if ( t1 - sdot::fmax( t0, tc ) >= 2 ) {
            c1 = sdot::fmax( t0, tc );
            acc += tail( c1, t1 );
        }
        if ( c1 > c0 ) {
            // ( panels of at most two units: against panels of one, 3e-14 relative on the cells -- four units lose 3e-10 )
            const int nc = int( sdot::ceil( ( c1 - c0 ) / 2 ) ), np = nc < 1 ? 1 : ( nc > 8 ? 8 : nc );
            const TF hw = ( c1 - c0 ) / ( 2 * np );
            const int nn = g3_nodes_for( hw );
            const double *gx = g3_gl_x[ nn - 3 ], *gw = g3_gl_w[ nn - 3 ];
            for ( int k = 0; k < np; ++k ) {
                const TF m = c0 + TF( 2 * k + 1 ) * hw;
                for ( int j = 0; j < nn; ++j ) {
                    const TF t = m + hw * TF( gx[ j ] );
                    acc += hw * TF( gw[ j ] ) * ap * F.K( p * p + t * t );
                }
            }
        }
        return p < 0 ? -acc : acc;
    }

    /// ( the same, for one edge: its face's part computed for it )
    template<class TF> HD TF g3_cone_edge( TF h, TF p, TF t0, TF t1 ) {
        G3Face<TF> F;
        F.set( h );
        return g3_cone_edge( F, p, t0, t1 );
    }

    /// `Phi( u1 ) - Phi( u0 )`, `u0 <= u1`, without the cancellation of two values near 1 ( or 0 ) in a tail
    template<class TF> HD TF g3_cdf_diff( TF u0, TF u1 ) {
        const TF r = TF( 0.70710678118654752440 );
        if ( u0 > 0 ) return ( sdot::erfc( u0 * r ) - sdot::erfc( u1 * r ) ) / 2;
        if ( u1 < 0 ) return ( sdot::erfc( -u1 * r ) - sdot::erfc( -u0 * r ) ) / 2;
        return ( sdot::erf( u1 * r ) - sdot::erf( u0 * r ) ) / 2;
    }

    /// `J[ a ] = Int_T P phi_2 lambda_a dA` over a THIN triangle `q` ( standard in-plane frame, `phi_2` the standard normal of R^2,
    /// `P = Q0 + Qu u + Qv v + Q2 ( u^2 + v^2 )` ), by quadrature: the longest edge `( b, c )` as the base, `D` the foot of the apex `a` on
    /// it, the two halves `( b, D, a )` and `( c, D, a )` collapsed at their end on the base -- the lines across, `width` long at most, take
    /// 8 Gauss points, the base panels of at most two units ( as `g3_cone_edge` ). The barycentric coordinates are the map's, with no
    /// `1 / width`
    template<class TF> HD void g3_thin_face( const TF ( &q )[ 3 ][ 2 ], TF Q0, TF Qu, TF Qv, TF Q2, TF ( &J )[ 3 ] ) {
        J[ 0 ] = J[ 1 ] = J[ 2 ] = 0;
        int a = 0;
        TF L2 = -1;
        for ( int k = 0; k < 3; ++k ) {
            const int b = ( k + 1 ) % 3, c = ( k + 2 ) % 3;
            const TF dx = q[ c ][ 0 ] - q[ b ][ 0 ], dy = q[ c ][ 1 ] - q[ b ][ 1 ], l2 = dx * dx + dy * dy;
            if ( l2 > L2 ) { L2 = l2; a = k; }
        }
        const int b = ( a + 1 ) % 3, c = ( a + 2 ) % 3;
        const TF L = sdot::sqrt( L2 );
        if ( ! ( L > 0 ) )
            return;
        const TF tx = ( q[ c ][ 0 ] - q[ b ][ 0 ] ) / L, ty = ( q[ c ][ 1 ] - q[ b ][ 1 ] ) / L;
        const TF ax = q[ a ][ 0 ] - q[ b ][ 0 ], ay = q[ a ][ 1 ] - q[ b ][ 1 ];
        const TF lb = sdot::fmin( sdot::fmax( ax * tx + ay * ty, TF( 0 ) ), L );    // `| b D |`
        const TF hh = ax * ty - ay * tx;                  // the height, signed: `A = D + hh ( ty, -tx )`
        const TF tau = lb / L;
        const TF D[ 2 ] = { q[ b ][ 0 ] + lb * tx, q[ b ][ 1 ] + lb * ty };
        const TF inv_2pi = TF( 0.15915494309189533577 );
        for ( int half = 0; half < 2; ++half ) {
            const int e = half ? c : b;
            const TF len = half ? L - lb : lb;
            if ( ! ( len > 0 ) )
                continue;
            const int np = int( sdot::fmin( sdot::fmax( sdot::ceil( len / 2 ), TF( 1 ) ), TF( 32 ) ) );
            const TF jac = len * ( hh < 0 ? -hh : hh );   // `x = E + u ( D - E ) + u v ( A - D )`: `u len |hh|`
            for ( int k = 0; k < np; ++k )
                for ( int i = 0; i < 8; ++i ) {
                    const TF u = ( TF( k ) + ( 1 + ( i < 4 ? -1 : 1 ) * TF( gl8_x[ i & 3 ] ) ) / 2 ) / TF( np ), wu = TF( gl8_w[ i & 3 ] ) / ( 2 * np );
                    const TF Bx = q[ e ][ 0 ] + u * ( D[ 0 ] - q[ e ][ 0 ] ), By = q[ e ][ 1 ] + u * ( D[ 1 ] - q[ e ][ 1 ] );
                    for ( int j = 0; j < 8; ++j ) {
                        const TF v = ( 1 + ( j < 4 ? -1 : 1 ) * TF( gl8_x[ j & 3 ] ) ) / 2, wv = TF( gl8_w[ j & 3 ] ) / 2;
                        const TF x = Bx + u * v * hh * ty, y = By - u * v * hh * tx, r2 = x * x + y * y;
                        const TF g = wu * wv * u * jac * ( Q0 + Qu * x + Qv * y + Q2 * r2 ) * sdot::exp( -r2 / 2 ) * inv_2pi;
                        // ( the point is `( 1 - u ) E + u ( 1 - v ) D + u v A`, `D = ( 1 - tau ) b + tau c` )
                        const TF la = u * v, lD = u * ( 1 - v ), le = 1 - u;
                        J[ a ] += g * la;
                        J[ b ] += g * ( half ? lD * ( 1 - tau ) : le + lD * ( 1 - tau ) );
                        J[ c ] += g * ( half ? le + lD * tau : lD * tau );
                    }
                }
        }
    }
}

UTP HD void DTP::face3( const TF ( &Y )[ 4 ][ 3 ], int opp, int deg, Face3 &f ) const {
    const TF inv_4pi = TF( 0.079577471545947667884 ), two_pi = TF( 6.283185307179586476925286766559 );
    const TF sq_2pi = TF( 2.5066282746310005024157652848110 );
    for ( int q = 0; q < 10; ++q ) f.M[ q ] = 0;
    f.h = f.cone = f.phi1 = 0;
    int v[ 3 ], nv = 0;
    for ( int k = 0; k < 4; ++k )
        if ( k != opp )
            v[ nv++ ] = k;
    auto sub = [&]( int a, int b, int c ) { return Y[ a ][ c ] - Y[ b ][ c ]; };
    TF N[ 3 ] = { sub( v[ 1 ], v[ 0 ], 1 ) * sub( v[ 2 ], v[ 0 ], 2 ) - sub( v[ 1 ], v[ 0 ], 2 ) * sub( v[ 2 ], v[ 0 ], 1 ),
                  sub( v[ 1 ], v[ 0 ], 2 ) * sub( v[ 2 ], v[ 0 ], 0 ) - sub( v[ 1 ], v[ 0 ], 0 ) * sub( v[ 2 ], v[ 0 ], 2 ),
                  sub( v[ 1 ], v[ 0 ], 0 ) * sub( v[ 2 ], v[ 0 ], 1 ) - sub( v[ 1 ], v[ 0 ], 1 ) * sub( v[ 2 ], v[ 0 ], 0 ) };
    const TF nn = sdot::sqrt( N[ 0 ] * N[ 0 ] + N[ 1 ] * N[ 1 ] + N[ 2 ] * N[ 2 ] );
    for ( int a = 0; a < 3; ++a ) f.vid[ a ] = v[ a ];
    if ( ! ( nn > 0 ) ) {
        for ( int c = 0; c < 3; ++c ) f.n[ c ] = 0;
        for ( int a = 0; a < 3; ++a ) for ( int c = 0; c < 3; ++c ) f.lam[ a ][ c ] = 0;
        for ( int a = 0; a < 3; ++a ) f.q[ a ][ 0 ] = f.q[ a ][ 1 ] = 0;
        f.width = 0;
        return;                                          // a flat face: nothing on it
    }
    // OUTWARD ( away from the opposite vertex ), the face's vertices counterclockwise about it
    TF n[ 3 ] = { N[ 0 ] / nn, N[ 1 ] / nn, N[ 2 ] / nn };
    if ( n[ 0 ] * sub( opp, v[ 0 ], 0 ) + n[ 1 ] * sub( opp, v[ 0 ], 1 ) + n[ 2 ] * sub( opp, v[ 0 ], 2 ) > 0 ) {
        for ( int c = 0; c < 3; ++c ) n[ c ] = -n[ c ];
        const int t = v[ 1 ]; v[ 1 ] = v[ 2 ]; v[ 2 ] = t;
    }
    for ( int a = 0; a < 3; ++a ) f.vid[ a ] = v[ a ];
    for ( int c = 0; c < 3; ++c ) f.n[ c ] = n[ c ];
    f.h = n[ 0 ] * Y[ v[ 0 ] ][ 0 ] + n[ 1 ] * Y[ v[ 0 ] ][ 1 ] + n[ 2 ] * Y[ v[ 0 ] ][ 2 ];
    f.phi1 = sdot::exp( -f.h * f.h / 2 ) / sq_2pi;

    // the frame of the plane: `y = h n + u e1 + v e2`, `n = e1 x e2`, the foot of the center at `( 0, 0 )`
    TF L01 = 0;
    for ( int c = 0; c < 3; ++c ) L01 += sub( v[ 1 ], v[ 0 ], c ) * sub( v[ 1 ], v[ 0 ], c );
    L01 = sdot::sqrt( L01 );
    for ( int c = 0; c < 3; ++c ) f.e1[ c ] = sub( v[ 1 ], v[ 0 ], c ) / L01;
    f.e2[ 0 ] = n[ 1 ] * f.e1[ 2 ] - n[ 2 ] * f.e1[ 1 ];
    f.e2[ 1 ] = n[ 2 ] * f.e1[ 0 ] - n[ 0 ] * f.e1[ 2 ];
    f.e2[ 2 ] = n[ 0 ] * f.e1[ 1 ] - n[ 1 ] * f.e1[ 0 ];
    TF Q[ 3 ][ 2 ];
    for ( int a = 0; a < 3; ++a ) {
        Q[ a ][ 0 ] = f.e1[ 0 ] * Y[ v[ a ] ][ 0 ] + f.e1[ 1 ] * Y[ v[ a ] ][ 1 ] + f.e1[ 2 ] * Y[ v[ a ] ][ 2 ];
        Q[ a ][ 1 ] = f.e2[ 0 ] * Y[ v[ a ] ][ 0 ] + f.e2[ 1 ] * Y[ v[ a ] ][ 1 ] + f.e2[ 2 ] * Y[ v[ a ] ][ 2 ];
    }

    // the barycentric coordinates of the face's vertices, affine in `( u, v )`
    const TF ar = ( Q[ 1 ][ 0 ] - Q[ 0 ][ 0 ] ) * ( Q[ 2 ][ 1 ] - Q[ 0 ][ 1 ] ) - ( Q[ 1 ][ 1 ] - Q[ 0 ][ 1 ] ) * ( Q[ 2 ][ 0 ] - Q[ 0 ][ 0 ] );
    TF lmax = 0;                                         // ( the smallest height: twice the area over the longest edge )
    for ( int a = 0; a < 3; ++a ) {
        const int b = ( a + 1 ) % 3;
        f.q[ a ][ 0 ] = Q[ a ][ 0 ];
        f.q[ a ][ 1 ] = Q[ a ][ 1 ];
        lmax = sdot::fmax( lmax, ( Q[ b ][ 0 ] - Q[ a ][ 0 ] ) * ( Q[ b ][ 0 ] - Q[ a ][ 0 ] ) + ( Q[ b ][ 1 ] - Q[ a ][ 1 ] ) * ( Q[ b ][ 1 ] - Q[ a ][ 1 ] ) );
    }
    f.width = ( ar < 0 ? -ar : ar ) / sdot::sqrt( lmax );
    for ( int a = 0; a < 3; ++a ) {
        const int b = ( a + 1 ) % 3, c = ( a + 2 ) % 3;
        f.lam[ a ][ 0 ] = ( Q[ b ][ 0 ] * Q[ c ][ 1 ] - Q[ b ][ 1 ] * Q[ c ][ 0 ] ) / ar;
        f.lam[ a ][ 1 ] = ( Q[ b ][ 1 ] - Q[ c ][ 1 ] ) / ar;
        f.lam[ a ][ 2 ] = ( Q[ c ][ 0 ] - Q[ b ][ 0 ] ) / ar;
    }

    // the edges, counterclockwise: the cone, the 2D measure ( the corners ), and for the moments the edge integrals
    // `E_ab = Int_e u^a v^b phi_2 ds`, `a + b <= 2`, of the outward normal `( t_v, -t_u )`
    TF cone = 0, M00 = 0, S[ 2 ][ 6 ] = {};             // `S[ c ][ ab ] = sum_e n_e[ c ] E_ab`
    detail::G3Face<TF> G;                                // ( the face's part of the cone, once for its three edges )
    if ( f.h != 0 )
        G.set( f.h < 0 ? -f.h : f.h );
    for ( int a = 0; a < 3; ++a ) {
        const int b = ( a + 1 ) % 3;
        const TF dx = Q[ b ][ 0 ] - Q[ a ][ 0 ], dy = Q[ b ][ 1 ] - Q[ a ][ 1 ];
        const TF L = sdot::sqrt( dx * dx + dy * dy );
        if ( ! ( L > 0 ) )
            continue;
        const TF tu = dx / L, tv = dy / L, nu = tv, nv_ = -tu;
        const TF p = nu * Q[ a ][ 0 ] + nv_ * Q[ a ][ 1 ];
        const TF t0 = tu * Q[ a ][ 0 ] + tv * Q[ a ][ 1 ], t1 = tu * Q[ b ][ 0 ] + tv * Q[ b ][ 1 ];
        if ( f.h != 0 )
            cone += detail::g3_cone_edge( G, p, t0, t1 );
        M00 += wedge_measure( Vector<TF,2>( Values(), Q[ a ][ 0 ], Q[ a ][ 1 ] ), Vector<TF,2>( Values(), Q[ b ][ 0 ], Q[ b ][ 1 ] ) );
        if ( deg >= 1 ) {
            // along the edge `y = F + t tau`, `F = p n_e`, `phi_2 = exp( -p^2 / 2 ) exp( -t^2 / 2 ) / 2pi`: `G_m = Int t^m exp( -t^2/2 )`
            const TF e0 = sdot::exp( -t0 * t0 / 2 ), e1 = sdot::exp( -t1 * t1 / 2 );
            const TF G0 = sq_2pi * detail::g3_cdf_diff( t0, t1 ), G1 = e0 - e1, G2 = G0 + t0 * e0 - t1 * e1;
            const TF E = sdot::exp( -p * p / 2 ) / two_pi;
            const TF Fu = p * nu, Fv = p * nv_;
            const TF Eab[ 6 ] = { E * G0, E * ( Fu * G0 + tu * G1 ), E * ( Fv * G0 + tv * G1 ),
                                  E * ( Fu * Fu * G0 + 2 * Fu * tu * G1 + tu * tu * G2 ),
                                  E * ( Fu * Fv * G0 + ( Fu * tv + Fv * tu ) * G1 + tu * tv * G2 ),
                                  E * ( Fv * Fv * G0 + 2 * Fv * tv * G1 + tv * tv * G2 ) };
            for ( int q = 0; q < 6; ++q ) {
                S[ 0 ][ q ] += nu * Eab[ q ];
                S[ 1 ][ q ] += nv_ * Eab[ q ];
            }
        }
    }
    f.cone = f.h * inv_4pi * cone;
    // `Int u q phi = Int d_u q phi - sum_e n_u Int_e q phi`, the moments of `phi_2` up to degree 3: `M[ 00, 10, 01, 20, 11, 02, 30, 21, 12, 03 ]`
    f.M[ 0 ] = M00;
    if ( deg >= 1 ) {
        f.M[ 1 ] = -S[ 0 ][ 0 ];
        f.M[ 2 ] = -S[ 1 ][ 0 ];
    }
    if ( deg >= 2 ) {
        f.M[ 3 ] = M00 - S[ 0 ][ 1 ];
        f.M[ 4 ] = -S[ 0 ][ 2 ];
        f.M[ 5 ] = M00 - S[ 1 ][ 2 ];
    }
    if ( deg >= 3 ) {
        f.M[ 6 ] = 2 * f.M[ 1 ] - S[ 0 ][ 3 ];
        f.M[ 7 ] = f.M[ 2 ] - S[ 0 ][ 4 ];
        f.M[ 8 ] = f.M[ 1 ] - S[ 1 ][ 4 ];
        f.M[ 9 ] = 2 * f.M[ 2 ] - S[ 1 ][ 5 ];
    }
}

UTP HD void DTP::tet3( SI i, const auto &pts, int deg, TF ( &Y )[ 4 ][ 3 ], Face3 ( &F )[ 4 ], TF &Mt, TF ( &Nv )[ 3 ], TF &Y2 ) const {
    const TF s = sigma_of( i );
    for ( int k = 0; k < 4; ++k )
        for ( int c = 0; c < 3; ++c )
            Y[ k ][ c ] = ( TF( pts[ k ][ c ] ) - center_of( i, c ) ) / s;
    TF W = 0, H = 0;
    for ( int c = 0; c < 3; ++c ) Nv[ c ] = 0;
    for ( int j = 0; j < 4; ++j ) {
        face3( Y, j, deg, F[ j ] );
        W += F[ j ].cone;
        const TF Ff = F[ j ].phi1 * F[ j ].M[ 0 ];        // `Int_face phi`
        for ( int c = 0; c < 3; ++c ) Nv[ c ] -= F[ j ].n[ c ] * Ff;
        H += F[ j ].h * Ff;
    }
    // ( every face outward: the sum is the mass whatever the orientation; `| . |` only against the rounding of a far tetrahedron )
    Mt = W < 0 ? -W : W;
    Y2 = 3 * Mt - H;                                     // `Int y phi = Nv`, `Int |y|^2 phi = 3 M - sum_f h_f Int_f phi`
}

UTP HD bool DTP::far3( SI i, const auto &pts ) const {
    const TF s = sigma_of( i );
    TF d2 = 0;
    for ( int c = 0; c < 3; ++c ) {
        const TF cc = center_of( i, c );
        TF lo = TF( pts[ 0 ][ c ] ), hi = lo;
        for ( int k = 1; k < 4; ++k ) { lo = sdot::fmin( lo, TF( pts[ k ][ c ] ) ); hi = sdot::fmax( hi, TF( pts[ k ][ c ] ) ); }
        const TF e = sdot::fmax( sdot::fmax( lo - cc, cc - hi ), TF( 0 ) );
        d2 += e * e;
    }
    return ! ( d2 < 81 * s * s );
}

UTP template<int K> HD typename DTP::TF DTP::moment3( const auto &pts ) const {
    const SI n = nb_terms();
    TF res = 0;
    for ( SI i = 0; i < n; ++i ) {
        if ( far3( i, pts ) )
            continue;
        const TF s = sigma_of( i );
        const TF c[ 3 ] = { center_of( i, 0 ), center_of( i, 1 ), center_of( i, 2 ) };
        TF Y[ 4 ][ 3 ], Mt, Nv[ 3 ], Y2;
        Face3 F[ 4 ];
        tet3( i, pts, 0, Y, F, Mt, Nv, Y2 );
        if constexpr ( K < 3 )
            res += weight_of( i ) * ( c[ K ] * Mt + s * Nv[ K ] );
        else if constexpr ( K == 3 )
            res += weight_of( i ) * ( ( c[ 0 ] * c[ 0 ] + c[ 1 ] * c[ 1 ] + c[ 2 ] * c[ 2 ] ) * Mt + 2 * s * ( c[ 0 ] * Nv[ 0 ] + c[ 1 ] * Nv[ 1 ] + c[ 2 ] * Nv[ 2 ] )
                                      + s * s * Y2 );
        else
            res += weight_of( i ) * Mt;
    }
    return res;
}

UTP HD void DTP::moments3( const auto &pts, TF &m, auto &mx, TF &m2 ) const {
    const SI n = nb_terms();
    for ( SI i = 0; i < n; ++i ) {
        if ( far3( i, pts ) )
            continue;
        const TF s = sigma_of( i ), w = weight_of( i );
        const TF c[ 3 ] = { center_of( i, 0 ), center_of( i, 1 ), center_of( i, 2 ) };
        TF Y[ 4 ][ 3 ], Mt, Nv[ 3 ], Y2;
        Face3 F[ 4 ];
        tet3( i, pts, 0, Y, F, Mt, Nv, Y2 );
        m += w * Mt;
        for ( int d = 0; d < 3; ++d )
            mx[ d ] += w * ( c[ d ] * Mt + s * Nv[ d ] );
        m2 += w * ( ( c[ 0 ] * c[ 0 ] + c[ 1 ] * c[ 1 ] + c[ 2 ] * c[ 2 ] ) * Mt + 2 * s * ( c[ 0 ] * Nv[ 0 ] + c[ 1 ] * Nv[ 1 ] + c[ 2 ] * Nv[ 2 ] ) + s * s * Y2 );
    }
}

UTP template<class TI> HD bool DTP::integrate_cell( const auto &cell, auto &/*ws*/, TI &sum ) const requires ( ct_dim == 3 ) {
#if defined( __CUDA_ARCH__ )
    return false;
#else
    TF m, mx[ 3 ], m2;
    if ( ! cell_integrals<false>( cell, m, mx, m2 ) )
        return false;
    sum = m;
    return true;
#endif
}

UTP HD bool DTP::integrate_moments_cell( const auto &cell, auto &/*ws*/, TF &m, auto &mx, TF &m2 ) const requires ( ct_dim == 3 ) {
#if defined( __CUDA_ARCH__ )
    return false;
#else
    TF x[ 3 ];
    if ( ! cell_integrals<true>( cell, m, x, m2 ) )
        return false;
    for ( int d = 0; d < 3; ++d )
        mx[ d ] = x[ d ];
    return true;
#endif
}

UTP template<bool with_moments> bool DTP::cell_integrals( const auto &cell, TF &m, TF ( &mx )[ 3 ], TF &m2 ) const {
    m = m2 = 0;
    for ( int d = 0; d < 3; ++d )
        mx[ d ] = 0;
    if ( ! cell.bounded() )
        return false;
    const int nv = cell.nb_vertices(), nc = cell.nb_cuts();
    if ( nv < 4 )
        return true;

    TF lo[ 3 ], hi[ 3 ], g[ 3 ] = { 0, 0, 0 };
    for ( int d = 0; d < 3; ++d ) { lo[ d ] = TF( cell.coord( 0, d ) ); hi[ d ] = lo[ d ]; }
    for ( int v = 0; v < nv; ++v )
        for ( int d = 0; d < 3; ++d ) {
            const TF x = TF( cell.coord( v, d ) );
            lo[ d ] = sdot::fmin( lo[ d ], x );
            hi[ d ] = sdot::fmax( hi[ d ], x );
            g[ d ] += x / TF( nv );
        }

    // the terms of the cell, when a tree carries them ( as `for_each_piece` )
    if ( tree && ! terms ) {
        double dlo[ 3 ], dhi[ 3 ];
        for ( int d = 0; d < 3; ++d ) { dlo[ d ] = double( lo[ d ] ); dhi[ d ] = double( hi[ d ] ); }
        thread_local std::vector<Term> buf;
        tree->gather( dlo, dhi, double( conv_s ), buf );
        SumOfGaussians local( *this );
        local.terms = buf.data();
        local.nb_local = SI( buf.size() );
        return local.template cell_integrals<with_moments>( cell, m, mx, m2 );
    }

    // THE FACES, each as the CYCLE of its vertices, walked through the topology ( `vertex_cut`, `vertex_neighbor` ): the edges of a face
    // are its consecutive vertices, the cycle gives them ONE orientation, and nothing is decided edge by edge. ( Deciding each edge's
    // side against the face's centroid, as before, has nothing to hold on to on a face of zero width; and the normal is not always there:
    // `plane` reads the cut's plane back off its vertices, and gives nothing for a face thinner than about 1e-6 of its length -- a cell
    // whose planes came corners first has such slivers, along its edges, and a sliver of no area still has its cone from the center,
    // a pyramid as tall as the distance to the gaussian: 3e-5 of the mass on a grid cell, and a derivative of the wrong sign. )
    //
    // `face[ 7 * k + ... ]`: the outward unit normal ( the area vector of the cycle, turned away from the centroid of the cell ), the mean
    // of its vertices, their count ( `0`: no face ). `cyc[ beg[ k ] .. beg[ k ] + count )`:
    // the cycle, counterclockwise about the normal.
    thread_local std::vector<TF> face;
    thread_local std::vector<int> cyc, beg;
    face.assign( std::size_t( 7 ) * nc, TF( 0 ) );
    beg.assign( nc, -1 );
    cyc.clear();
    for ( int v = 0; v < nv; ++v )
        for ( int r = 0; r < 3; ++r ) {
            const int k = cell.vertex_cut( v, r );
            TF *f = face.data() + 7 * k;
            for ( int d = 0; d < 3; ++d )
                f[ 3 + d ] += TF( cell.coord( v, d ) );
            f[ 6 ] += 1;
            if ( beg[ k ] < 0 )
                beg[ k ] = -2 - v;                       // ( a vertex of the face, to start its walk )
        }
    const auto pt = [&]( int v, TF *P ) { for ( int d = 0; d < 3; ++d ) P[ d ] = TF( cell.coord( v, d ) ); };
    for ( int k = 0; k < nc; ++k ) {
        TF *f = face.data() + 7 * k;
        if ( ! ( f[ 6 ] >= 3 ) ) {
            f[ 6 ] = 0;
            continue;                                    // no face
        }
        for ( int d = 0; d < 3; ++d )
            f[ 3 + d ] /= f[ 6 ];

        // the walk: from a vertex of the face, to the neighbor on the face that is not the previous one, until the start
        const int v0 = -2 - beg[ k ], b0 = int( cyc.size() );
        beg[ k ] = b0;
        for ( int u = v0, prev = -1;; ) {
            if ( int( cyc.size() ) - b0 > nv )
                return false;                            // ( a topology this walk does not understand: the simplices then )
            cyc.push_back( u );
            int ru = -1;
            for ( int r = 0; r < 3; ++r )
                if ( cell.vertex_cut( u, r ) == k )
                    ru = r;
            if ( ru < 0 )
                return false;
            const int c1 = cell.vertex_neighbor( u, ru == 0 ? 1 : 0 ), c2 = cell.vertex_neighbor( u, ru == 2 ? 1 : 2 );
            const int nxt = prev < 0 || c2 == prev ? c1 : c1 == prev ? c2 : -1;
            if ( nxt < 0 )
                return false;
            if ( nxt == v0 )
                break;
            prev = u;
            u = nxt;
        }
        if ( int( cyc.size() ) - b0 != int( f[ 6 ] ) )
            return false;                                // ( a face in several pieces )

        // the area vector of the cycle ( twice the area, along the normal the walk turns about ), from its first vertex
        TF P0[ 3 ], area[ 3 ] = { 0, 0, 0 };
        pt( v0, P0 );
        for ( int q = b0 + 1; q + 1 < int( cyc.size() ); ++q ) {
            TF A[ 3 ], B[ 3 ];
            pt( cyc[ q ], A );
            pt( cyc[ q + 1 ], B );
            for ( int d = 0; d < 3; ++d ) { A[ d ] -= P0[ d ]; B[ d ] -= P0[ d ]; }
            area[ 0 ] += A[ 1 ] * B[ 2 ] - A[ 2 ] * B[ 1 ];
            area[ 1 ] += A[ 2 ] * B[ 0 ] - A[ 0 ] * B[ 2 ];
            area[ 2 ] += A[ 0 ] * B[ 1 ] - A[ 1 ] * B[ 0 ];
        }

        // the normal: the area vector itself, good to rounding / width even on a sliver ( `plane` re-reads the cut off its vertices from
        // the first two it meets, which a vertex where more than three planes meet makes two copies of the same point: a normal tilted by
        // their rounding, 1e-9 of the mass )
        TF l = 0;
        for ( int d = 0; d < 3; ++d ) l += area[ d ] * area[ d ];
        if ( ! ( l > 0 ) ) {
            f[ 6 ] = 0;                                  // no area at all: the edges of its cycle cancel two by two
            continue;
        }
        l = sdot::sqrt( l );
        TF sg = 0;
        for ( int d = 0; d < 3; ++d ) sg += area[ d ] * ( f[ 3 + d ] - g[ d ] );
        for ( int d = 0; d < 3; ++d )
            f[ d ] = ( sg < 0 ? -area[ d ] : area[ d ] ) / l;
        if ( sg < 0 )                                    // counterclockwise about the outward normal
            std::reverse( cyc.begin() + b0 + 1, cyc.end() );
    }

    // THE EDGES, once per face, along its cycle: the start point `a`, the direction `t`, the in-plane normal `m = t x n` that points out of
    // the face ( the polygon counterclockwise about `n` ), the length ( `edge[ 13 * e + ... ]`: `a[ 3 ], t[ 3 ], m[ 3 ], n[ 3 ], L` )
    // ( `fe[ 2 * k ], fe[ 2 * k + 1 ]`: the range of face `k`'s edges, which follow one another )
    thread_local std::vector<TF> edge;
    thread_local std::vector<int> fe;
    edge.clear();
    fe.assign( 2 * std::size_t( nc ), 0 );
    for ( int k = 0; k < nc; ++k ) {
        const TF *f = face.data() + 7 * k;
        fe[ 2 * k ] = fe[ 2 * k + 1 ] = int( edge.size() / 13 );
        if ( ! ( f[ 6 ] > 0 ) )
            continue;
        const int b0 = beg[ k ], len = int( f[ 6 ] );
        for ( int q = 0; q < len; ++q ) {
            TF A[ 3 ], B[ 3 ], L = 0;
            pt( cyc[ b0 + q ], A );
            pt( cyc[ b0 + ( q + 1 < len ? q + 1 : 0 ) ], B );
            for ( int d = 0; d < 3; ++d )
                L += ( B[ d ] - A[ d ] ) * ( B[ d ] - A[ d ] );
            L = sdot::sqrt( L );
            if ( ! ( L > 0 ) )
                continue;
            TF t[ 3 ];
            for ( int d = 0; d < 3; ++d ) t[ d ] = ( B[ d ] - A[ d ] ) / L;
            for ( int d = 0; d < 3; ++d ) edge.push_back( A[ d ] );
            for ( int d = 0; d < 3; ++d ) edge.push_back( t[ d ] );
            edge.push_back( t[ 1 ] * f[ 2 ] - t[ 2 ] * f[ 1 ] );
            edge.push_back( t[ 2 ] * f[ 0 ] - t[ 0 ] * f[ 2 ] );
            edge.push_back( t[ 0 ] * f[ 1 ] - t[ 1 ] * f[ 0 ] );
            for ( int d = 0; d < 3; ++d ) edge.push_back( f[ d ] );
            edge.push_back( L );
        }
        fe[ 2 * k + 1 ] = int( edge.size() / 13 );
    }

    // THE TERMS, each in its standard frame: per face, `h = n . y` ( at the mean of its vertices ) and the face's part of the cone
    // ( `detail::G3Face` ); per edge of the face, `p = m . y`, `t0 = t . y` at the start point
    const TF inv_4pi = TF( 0.079577471545947667884 ), inv_sq_2pi = TF( 0.39894228040143267794 );
    const SI n = nb_terms();
    detail::G3Face<TF> G;
    for ( SI i = 0; i < n; ++i ) {
        const TF s = sigma_of( i ), w = weight_of( i ), is = 1 / s;
        const TF c[ 3 ] = { center_of( i, 0 ), center_of( i, 1 ), center_of( i, 2 ) };
        TF d2 = 0;                                       // ( farther than `9 s` from the box of the cell: nothing, as `far3` )
        for ( int d = 0; d < 3; ++d ) {
            const TF e = sdot::fmax( sdot::fmax( lo[ d ] - c[ d ], c[ d ] - hi[ d ] ), TF( 0 ) );
            d2 += e * e;
        }
        if ( ! ( d2 < 81 * s * s ) )
            continue;
        TF W = 0, Nv[ 3 ] = { 0, 0, 0 }, H = 0;
        for ( int k = 0; k < nc; ++k ) {
            if ( fe[ 2 * k ] == fe[ 2 * k + 1 ] )
                continue;
            const TF *f = face.data() + 7 * k;
            const TF h = ( f[ 0 ] * ( f[ 3 ] - c[ 0 ] ) + f[ 1 ] * ( f[ 4 ] - c[ 1 ] ) + f[ 2 ] * ( f[ 5 ] - c[ 2 ] ) ) * is;
            if ( h != 0 )
                G.set( h < 0 ? -h : h );
            TF Wf = 0, Ff = 0;
            for ( int e = fe[ 2 * k ]; e < fe[ 2 * k + 1 ]; ++e ) {
                const TF *E = edge.data() + 13 * e;
                const TF y[ 3 ] = { ( E[ 0 ] - c[ 0 ] ) * is, ( E[ 1 ] - c[ 1 ] ) * is, ( E[ 2 ] - c[ 2 ] ) * is };
                const TF t0 = E[ 3 ] * y[ 0 ] + E[ 4 ] * y[ 1 ] + E[ 5 ] * y[ 2 ];
                const TF p  = E[ 6 ] * y[ 0 ] + E[ 7 ] * y[ 1 ] + E[ 8 ] * y[ 2 ];
                const TF t1 = t0 + E[ 12 ] * is;
                if ( h != 0 )
                    Wf += detail::g3_cone_edge( G, p, t0, t1 );
                if constexpr ( with_moments )
                    Ff += wedge_measure( Vector<TF,2>( Values(), p, t0 ), Vector<TF,2>( Values(), p, t1 ) );
            }
            W += h * Wf;
            if constexpr ( with_moments ) {
                Ff *= sdot::exp( -h * h / 2 ) * inv_sq_2pi;
                for ( int d = 0; d < 3; ++d )
                    Nv[ d ] -= f[ d ] * Ff;
                H += h * Ff;
            }
        }
        const TF Mt = ( W < 0 ? -W : W ) * inv_4pi;
        m += w * Mt;
        if constexpr ( with_moments ) {
            for ( int d = 0; d < 3; ++d )
                mx[ d ] += w * ( c[ d ] * Mt + s * Nv[ d ] );
            m2 += w * ( ( c[ 0 ] * c[ 0 ] + c[ 1 ] * c[ 1 ] + c[ 2 ] * c[ 2 ] ) * Mt + 2 * s * ( c[ 0 ] * Nv[ 0 ] + c[ 1 ] * Nv[ 1 ] + c[ 2 ] * Nv[ 2 ] )
                        + s * s * ( 3 * Mt - H ) );
        }
    }
    return true;
}

UTP template<int K> HD void DTP::moment3_bwd( const auto &pts, TF g, auto &&grad_pts, auto &&grad_dist ) const {
    auto add_to = []( auto &&dst, TF v ) {
        if constexpr ( ! DECAYED_TYPE_OF( dst )::surely_null )
            atomic_add( dst.ref(), v );
    };
    constexpr int deg = K < 3 ? 2 : K == 3 ? 3 : 1;     // the degree of `p lambda` on a face
    const SI n = nb_gaussians;
    for ( SI i = 0; i < n; ++i ) {
        if ( far3( i, pts ) )
            continue;
        const TF s = sigma_of( i );
        const TF w = TF( weights( i ) );
        const TF c[ 3 ] = { TF( positions( i, 0 ) ), TF( positions( i, 1 ) ), TF( positions( i, 2 ) ) };
        TF Y[ 4 ][ 3 ], Mt, Nv[ 3 ], Y2;
        Face3 F[ 4 ];
        tet3( i, pts, deg, Y, F, Mt, Nv, Y2 );

        // the moment's polynomial in the standard frame, `p( c + s y )`, on the basis `1, y_0, y_1, y_2, |y|^2`
        TF a[ 5 ] = { 0, 0, 0, 0, 0 };
        if constexpr ( K < 3 ) {
            a[ 0 ] = c[ K ];
            a[ 1 + K ] = s;
        } else if constexpr ( K == 3 ) {
            a[ 0 ] = c[ 0 ] * c[ 0 ] + c[ 1 ] * c[ 1 ] + c[ 2 ] * c[ 2 ];
            for ( int d = 0; d < 3; ++d ) a[ 1 + d ] = 2 * s * c[ d ];
            a[ 4 ] = s * s;
        } else {
            a[ 0 ] = 1;
        }

        // REYNOLDS: moving vertex `k` sweeps its three faces, `d / d y_k = sum_{f ∋ k} n_f Int_f p phi lambda_k dA` -- on a face,
        // `p = Q0 + Qu u + Qv v + Q2 ( u^2 + v^2 )`, times `lambda = l0 + l1 u + l2 v`, against the moments of `phi_2`
        TF dm[ 4 ][ 3 ] = {};
        for ( int j = 0; j < 4; ++j ) {
            const Face3 &f = F[ j ];
            if ( f.phi1 == 0 )
                continue;
            TF Q0 = a[ 0 ] + a[ 4 ] * f.h * f.h, Qu = 0, Qv = 0;
            for ( int d = 0; d < 3; ++d ) {
                Q0 += a[ 1 + d ] * f.h * f.n[ d ];
                Qu += a[ 1 + d ] * f.e1[ d ];
                Qv += a[ 1 + d ] * f.e2[ d ];
            }
            const TF Q2 = a[ 4 ];
            if ( f.width < thin_width ) {                // ( a thin face: by quadrature across, see `Face3` )
                TF J[ 3 ];
                detail::g3_thin_face( f.q, Q0, Qu, Qv, Q2, J );
                for ( int q = 0; q < 3; ++q )
                    for ( int d = 0; d < 3; ++d )
                        dm[ f.vid[ q ] ][ d ] += f.phi1 * J[ q ] * f.n[ d ];
                continue;
            }
            const TF *M = f.M;
            for ( int q = 0; q < 3; ++q ) {
                const TF l0 = f.lam[ q ][ 0 ], l1 = f.lam[ q ][ 1 ], l2 = f.lam[ q ][ 2 ];
                TF J = Q0 * l0 * M[ 0 ] + ( Q0 * l1 + Qu * l0 ) * M[ 1 ] + ( Q0 * l2 + Qv * l0 ) * M[ 2 ];
                if constexpr ( deg >= 2 )
                    J += Qu * l1 * M[ 3 ] + ( Qu * l2 + Qv * l1 ) * M[ 4 ] + Qv * l2 * M[ 5 ];
                if constexpr ( deg >= 3 )
                    J += Q2 * ( l0 * ( M[ 3 ] + M[ 5 ] ) + l1 * ( M[ 6 ] + M[ 8 ] ) + l2 * ( M[ 7 ] + M[ 9 ] ) );
                J *= f.phi1;
                for ( int d = 0; d < 3; ++d )
                    dm[ f.vid[ q ] ][ d ] += J * f.n[ d ];
            }
        }

        // `I / w`, `Int_T grad p rho / w` ( G ) and `Int_T grad p . ( x - c ) rho / w` ( H ), from the exact moments
        TF Iw = 0, G[ 3 ] = { 0, 0, 0 }, H = 0;
        if constexpr ( K < 3 ) {
            Iw = c[ K ] * Mt + s * Nv[ K ];
            G[ K ] = Mt;
            H = s * Nv[ K ];
        } else if constexpr ( K == 3 ) {
            const TF cN = c[ 0 ] * Nv[ 0 ] + c[ 1 ] * Nv[ 1 ] + c[ 2 ] * Nv[ 2 ];
            Iw = ( c[ 0 ] * c[ 0 ] + c[ 1 ] * c[ 1 ] + c[ 2 ] * c[ 2 ] ) * Mt + 2 * s * cN + s * s * Y2;
            for ( int d = 0; d < 3; ++d )
                G[ d ] = 2 * ( c[ d ] * Mt + s * Nv[ d ] );
            H = 2 * ( s * cN + s * s * Y2 );
        } else {
            Iw = Mt;
        }

        // `d I / d P_k = w dm_k / s`; the center gets `w G - sum_k d I / d P_k`, sigma `( w H - w sum_k dm_k . y_k ) / s`
        const TF f = g * w / s;
        TF dc[ 3 ] = { g * w * G[ 0 ], g * w * G[ 1 ], g * w * G[ 2 ] }, ds = g * w * H;
        for ( int k = 0; k < 4; ++k )
            for ( int d = 0; d < 3; ++d ) {
                grad_pts[ k ][ d ] += f * dm[ k ][ d ];
                dc[ d ] -= f * dm[ k ][ d ];
                ds -= g * w * dm[ k ][ d ] * Y[ k ][ d ];
            }
        if constexpr ( ! DECAYED_TYPE_OF( grad_dist.positions )::surely_null )
            for ( int d = 0; d < 3; ++d )
                add_to( grad_dist.positions( i, d ), dc[ d ] );
        add_to( grad_dist.sigmas( i ), ds / s * ( TF( sigmas( i ) ) / s ) );   // `d sigma' / d sigma`
        add_to( grad_dist.weights( i ), g * Iw );
    }
}

#undef UTP
#undef DTP

}
