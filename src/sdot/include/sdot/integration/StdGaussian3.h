#pragma once

// =====================================================================================
// THE STANDARD NORMAL OF SPACE over a tetrahedron, by its faces -- the exact 3D reduction of `SumOfGaussians` ( see
// `SumOfGaussians.h`, `face3` ), as free functions of the STANDARD FRAME `y = ( x - c ) / s`: what a gaussian of the distribution
// and the gaussian factor of a radial integrand ( `RadialExp.h` ) both integrate, whatever carries them ( the sibling of
// `StdGaussian2.h` ).
//
//   * the MASS is the sum of the signed cones from the center over the faces ( outward normals ): a face at the distance `h`
//     gives `h / 4pi Int_face Phi3( r ) / r^3 dA`, whose radial integral is closed -- one smooth integral along each edge is left
//     ( `detail::g3_cone_edge` );
//   * on a face, `phi = phi_1( h ) phi_2( u, v )` ( `y = h n + u e1 + v e2` ): its integrals are 2D moments of the face, from its
//     corners ( `std_wedge_measure` ) and `erf`s along its edges ( `std_face3`, up to degree 3 );
//   * the MOMENTS by divergence: `Int y phi = - sum_f n_f Int_f phi`, `Int |y|^2 phi = 3 M - sum_f h_f Int_f phi` ( `std_tet3` ).
// =====================================================================================

#include "StdGaussian2.h"

namespace sdot {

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

namespace integration {

/// a face of a tetrahedron in the standard frame ( `std_face3` ): its outward normal `n`, its in-plane frame `e1, e2`, its distance
/// `h` to the center and `phi1 = phi_1( h )`, its share of the cone `cone`, the moments `M[ 00, 10, 01, 20, 11, 02, 30, 21, 12, 03 ]`
/// of `phi_2` over it, the barycentric coordinates `lam` of its vertices `vid` ( affine in `( u, v )` ), its corners `q` in the plane
/// and its smallest height `width`
template<class TF>
struct StdFace3 { TF n[ 3 ]; TF e1[ 3 ]; TF e2[ 3 ]; TF h; TF phi1; TF cone; TF M[ 10 ]; TF lam[ 3 ][ 3 ]; int vid[ 3 ]; TF q[ 3 ][ 2 ]; TF width; };

/// the face opposite to vertex `opp` of the tetrahedron `Y` ( standard frame ), its moments up to degree `deg`
template<class TF>
HD void std_face3( const TF ( &Y )[ 4 ][ 3 ], int opp, int deg, StdFace3<TF> &f ) {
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
        M00 += std_wedge_measure<TF>( Vector<TF,2>( Values(), Q[ a ][ 0 ], Q[ a ][ 1 ] ), Vector<TF,2>( Values(), Q[ b ][ 0 ], Q[ b ][ 1 ] ), TF( 8 ), 4 );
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

/// the tetrahedron `Y` ( standard frame ): its four faces ( `F`, moments up to `deg` ), its mass `Mt`, `Nv = Int y phi` and
/// `Y2 = Int |y|^2 phi`
template<class TF>
HD void std_tet3( const TF ( &Y )[ 4 ][ 3 ], int deg, StdFace3<TF> ( &F )[ 4 ], TF &Mt, TF ( &Nv )[ 3 ], TF &Y2 ) {
    TF W = 0, H = 0;
    for ( int c = 0; c < 3; ++c ) Nv[ c ] = 0;
    for ( int j = 0; j < 4; ++j ) {
        std_face3<TF>( Y, j, deg, F[ j ] );
        W += F[ j ].cone;
        const TF Ff = F[ j ].phi1 * F[ j ].M[ 0 ];        // `Int_face phi`
        for ( int c = 0; c < 3; ++c ) Nv[ c ] -= F[ j ].n[ c ] * Ff;
        H += F[ j ].h * Ff;
    }
    // ( every face outward: the sum is the mass whatever the orientation; `| . |` only against the rounding of a far tetrahedron )
    Mt = W < 0 ? -W : W;
    Y2 = 3 * Mt - H;                                     // `Int y phi = Nv`, `Int |y|^2 phi = 3 M - sum_f h_f Int_f phi`
}

} // namespace integration
} // namespace sdot
