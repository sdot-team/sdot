#pragma once

// =====================================================================================
// A DENSITY ON THE LINE for the transports solved by their cell bounds ( `bounds_1d.h` ): affine pieces between sorted edges
// ( an `Image` of degree 0 or 1, a `Box` ) plus isotropic gaussians truncated to a support `[ lo, hi ]` ( `SumOfGaussians` ).
//
//     rho( y ) = L_k + ( R_k - L_k ) ( y - e_k ) / h_k             on piece k = [ e_k, e_k+1 ],  h_k = e_k+1 - e_k
//              + sum_g W_g exp( -( y - c_g )^2 / 2 s_g^2 ) / ( sqrt( 2 pi ) s_g )     on [ lo, hi ]
//
// What a solver asks of it: the cumulative mass `cdf( y )` and its inverse, the value at a point ( the hessian ), the moments
// of order 0, 1, 2 about a point over an interval ( mass, barycenter, cost ), and, for the derivatives by the envelope theorem,
// the integrals of a quadratic potential `psi( y ) = ( y - x )^2 - w` against the derivative of the density with respect to each
// of its parameters: the two end values of each piece ( `L_k`, `R_k`: the Bernstein coefficients of an `Image( degree = 1 )`,
// both the value of an `Image( degree = 0 )` ), the mass, centre and deviation of each gaussian. Closed forms everywhere: the
// pieces in their local coordinate, the gaussians by `erf`.
//
// Host only ( the solvers that read it are sequential ).
// =====================================================================================

#include <algorithm>
#include <cmath>
#include <vector>

namespace sdot {
namespace ot1d {

struct Density1d {
    std::vector<double> e, L, R;                        ///< the pieces: `e` ( K + 1 sorted edges ), the end values of each piece
    std::vector<double> pre;                            ///< `pre[ k ]`: the mass of the pieces before `k` ( K + 1 entries )
    std::vector<double> c, s, W;                        ///< the gaussians
    double lo = -INFINITY, hi = INFINITY;                ///< where the gaussians are integrated

    static constexpr double inv_sqrt_2   = 0.70710678118654752440;
    static constexpr double inv_sqrt_2pi = 0.39894228040143267794;

    static double Phi( double t ) { return 0.5 * std::erfc( - t * inv_sqrt_2 ); }
    static double phi( double t ) { return inv_sqrt_2pi * std::exp( - 0.5 * t * t ); }

    void finish() {
        const int K = nb_pieces();
        pre.assign( K + 1, 0.0 );
        for ( int k = 0; k < K; ++k )
            pre[ k + 1 ] = pre[ k ] + 0.5 * ( L[ k ] + R[ k ] ) * ( e[ k + 1 ] - e[ k ] );
    }

    int    nb_pieces   () const { return e.empty() ? 0 : int( e.size() ) - 1; }
    int    nb_gaussians() const { return int( c.size() ); }
    double total_mass  () const { return cdf( INFINITY ); }

    /// the piece holding `y` ( the last one whose low edge is `<= y` ), -1 before the first one
    int piece_of( double y ) const {
        const int K = nb_pieces();
        if ( K == 0 || y < e[ 0 ] )
            return -1;
        return std::min( K - 1, int( std::upper_bound( e.begin(), e.end(), y ) - e.begin() ) - 1 );
    }

    /// `int_{ e_k }^{ e_k + t } rho_k`, `0 <= t <= h_k`
    double piece_cdf( int k, double t ) const {
        const double h = e[ k + 1 ] - e[ k ];
        return h > 0 ? L[ k ] * t + 0.5 * ( R[ k ] - L[ k ] ) * t * t / h : 0.0;
    }

    double value( double y ) const {
        double r = 0;
        const int k = piece_of( y );
        if ( k >= 0 && y <= e[ k + 1 ] ) {
            const double h = e[ k + 1 ] - e[ k ];
            r += h > 0 ? L[ k ] + ( R[ k ] - L[ k ] ) * ( y - e[ k ] ) / h : 0.0;
        }
        if ( y >= lo && y <= hi )
            for ( int g = 0; g < nb_gaussians(); ++g )
                r += W[ g ] * phi( ( y - c[ g ] ) / s[ g ] ) / s[ g ];
        return r;
    }

    double cdf( double y ) const {
        double r = 0;
        const int K = nb_pieces();
        if ( K && y > e[ 0 ] ) {
            if ( y >= e[ K ] )
                r += pre[ K ];
            else {
                const int k = piece_of( y );
                r += pre[ k ] + piece_cdf( k, y - e[ k ] );
            }
        }
        if ( nb_gaussians() && y > lo ) {
            const double yc = std::min( y, hi );
            for ( int g = 0; g < nb_gaussians(); ++g )
                r += W[ g ] * ( Phi( ( yc - c[ g ] ) / s[ g ] ) - Phi( ( lo - c[ g ] ) / s[ g ] ) );
        }
        return r;
    }

    /// the lowest and the highest points where the density can be non zero
    double support_lo() const {
        double r = INFINITY;
        if ( nb_pieces() ) r = e[ 0 ];
        if ( nb_gaussians() ) {
            double g = INFINITY;
            for ( int i = 0; i < nb_gaussians(); ++i ) g = std::min( g, c[ i ] - 40 * s[ i ] );
            r = std::min( r, std::max( lo, g ) );
        }
        return r;
    }
    double support_hi() const {
        double r = -INFINITY;
        if ( nb_pieces() ) r = e.back();
        if ( nb_gaussians() ) {
            double g = -INFINITY;
            for ( int i = 0; i < nb_gaussians(); ++i ) g = std::max( g, c[ i ] + 40 * s[ i ] );
            r = std::max( r, std::min( hi, g ) );
        }
        return r;
    }

    /// the smallest `y` with `cdf( y ) >= m` ( `m` clamped to the total mass ): exact in a piece ( a quadratic ), bisected +
    /// Newton for the gaussians
    double inv_cdf( double m ) const {
        double a = support_lo(), b = support_hi();
        if ( m <= 0 )
            return a;
        if ( m >= total_mass() )
            return b;
        if ( nb_gaussians() == 0 ) {
            // the piece where the cumulated mass reaches `m`
            const int K = nb_pieces();
            int k = int( std::lower_bound( pre.begin(), pre.end(), m ) - pre.begin() ) - 1;
            k = std::max( 0, std::min( K - 1, k ) );
            const double r = m - pre[ k ], h = e[ k + 1 ] - e[ k ], q = ( R[ k ] - L[ k ] ) / h;
            // `L t + q t^2 / 2 = r`, the root in [ 0, h ] ( written without cancellation )
            double t = std::abs( q ) * h <= 1e-14 * std::abs( L[ k ] ) ? r / L[ k ] : 2 * r / ( L[ k ] + std::sqrt( std::max( 0.0, L[ k ] * L[ k ] + 2 * q * r ) ) );
            if ( ! ( t >= 0 ) ) t = 0;
            return e[ k ] + std::min( t, h );
        }
        // the gaussians ( and pieces ): a safeguarded Newton on the bracket
        double y = 0.5 * ( a + b );
        for ( int it = 0; it < 200; ++it ) {
            const double f = cdf( y ) - m;
            if ( f > 0 ) b = y; else a = y;
            const double d = value( y );
            double z = d > 0 ? y - f / d : 0.5 * ( a + b );
            if ( ! ( z > a && z < b ) )
                z = 0.5 * ( a + b );
            if ( std::abs( z - y ) <= 1e-15 * ( 1 + std::abs( y ) ) || b - a <= 1e-15 * ( 1 + std::abs( y ) ) )
                return z;
            y = z;
        }
        return y;
    }

    /// `int_u^v ( y - x )^j rho( y ) dy` for j = 0, 1, 2 into `m[ 3 ]` ( `u <= v` )
    void moments( double u, double v, double x, double *m ) const {
        m[ 0 ] = m[ 1 ] = m[ 2 ] = 0;
        if ( ! ( v > u ) )
            return;
        const int K = nb_pieces();
        if ( K && v > e[ 0 ] && u < e[ K ] ) {
            for ( int k = std::max( 0, piece_of( u ) ); k < K && e[ k ] < v; ++k ) {
                const double h = e[ k + 1 ] - e[ k ];
                if ( h <= 0 )
                    continue;
                // local coordinate `t = y - e_k` on [ t0, t1 ], `rho = L + q t`, `y - x = t + d`
                const double t0 = std::max( u, e[ k ] ) - e[ k ], t1 = std::min( v, e[ k + 1 ] ) - e[ k ];
                if ( t1 <= t0 )
                    continue;
                const double q = ( R[ k ] - L[ k ] ) / h, d = e[ k ] - x;
                double T[ 4 ];                               // int t^i, i = 0..3
                for ( int i = 0; i < 4; ++i )
                    T[ i ] = ( std::pow( t1, i + 1 ) - std::pow( t0, i + 1 ) ) / ( i + 1 );
                // int ( t + d )^j ( L + q t )
                const double I0 = L[ k ] * T[ 0 ] + q * T[ 1 ];
                const double I1 = L[ k ] * T[ 1 ] + q * T[ 2 ];
                const double I2 = L[ k ] * T[ 2 ] + q * T[ 3 ];
                m[ 0 ] += I0;
                m[ 1 ] += I1 + d * I0;
                m[ 2 ] += I2 + 2 * d * I1 + d * d * I0;
            }
        }
        if ( nb_gaussians() ) {
            const double a = std::max( u, lo ), b = std::min( v, hi );
            if ( b > a )
                for ( int g = 0; g < nb_gaussians(); ++g ) {
                    double J[ 5 ];
                    gauss_moments( ( a - c[ g ] ) / s[ g ], ( b - c[ g ] ) / s[ g ], J, 2 );
                    // y - x = s t + ( c - x )
                    const double d = c[ g ] - x, sg = s[ g ];
                    m[ 0 ] += W[ g ] * J[ 0 ];
                    m[ 1 ] += W[ g ] * ( sg * J[ 1 ] + d * J[ 0 ] );
                    m[ 2 ] += W[ g ] * ( sg * sg * J[ 2 ] + 2 * sg * d * J[ 1 ] + d * d * J[ 0 ] );
                }
        }
    }

    /// `J[ i ] = int_ta^tb t^i phi( t ) dt`, i = 0..n
    static void gauss_moments( double ta, double tb, double *J, int n ) {
        J[ 0 ] = Phi( tb ) - Phi( ta );
        if ( n >= 1 ) J[ 1 ] = phi( ta ) - phi( tb );
        const double pa = std::isfinite( ta ) ? phi( ta ) : 0.0, pb = std::isfinite( tb ) ? phi( tb ) : 0.0;
        double ta_k = std::isfinite( ta ) ? ta : 0.0, tb_k = std::isfinite( tb ) ? tb : 0.0;    // t^( i - 1 )
        for ( int i = 2; i <= n; ++i ) {
            J[ i ] = ta_k * pa - tb_k * pb + ( i - 1 ) * J[ i - 2 ];
            ta_k *= std::isfinite( ta ) ? ta : 0.0;
            tb_k *= std::isfinite( tb ) ? tb : 0.0;
        }
    }

    /// the derivatives of `int_u^v psi rho`, `psi( y ) = ( y - x )^2 - w`, with respect to the parameters, ADDED to
    /// `gL[ K ]`, `gR[ K ]` ( the end values of the pieces ), `gW`, `gc`, `gs` ( the gaussians )
    void add_potential_grads( double u, double v, double x, double w, double *gL, double *gR, double *gW, double *gc, double *gs ) const {
        if ( ! ( v > u ) )
            return;
        const int K = nb_pieces();
        if ( K && v > e[ 0 ] && u < e[ K ] ) {
            for ( int k = std::max( 0, piece_of( u ) ); k < K && e[ k ] < v; ++k ) {
                const double h = e[ k + 1 ] - e[ k ];
                if ( h <= 0 )
                    continue;
                const double t0 = std::max( u, e[ k ] ) - e[ k ], t1 = std::min( v, e[ k + 1 ] ) - e[ k ];
                if ( t1 <= t0 )
                    continue;
                const double d = e[ k ] - x;
                double T[ 4 ];
                for ( int i = 0; i < 4; ++i )
                    T[ i ] = ( std::pow( t1, i + 1 ) - std::pow( t0, i + 1 ) ) / ( i + 1 );
                // psi = t^2 + 2 d t + d^2 - w; the basis: 1 - t / h ( L ), t / h ( R )
                const double P0 = T[ 2 ] + 2 * d * T[ 1 ] + ( d * d - w ) * T[ 0 ];          // int psi
                const double P1 = T[ 3 ] + 2 * d * T[ 2 ] + ( d * d - w ) * T[ 1 ];          // int psi t
                gL[ k ] += P0 - P1 / h;
                gR[ k ] += P1 / h;
            }
        }
        if ( nb_gaussians() ) {
            const double a = std::max( u, lo ), b = std::min( v, hi );
            if ( b > a )
                for ( int g = 0; g < nb_gaussians(); ++g ) {
                    double J[ 5 ];
                    gauss_moments( ( a - c[ g ] ) / s[ g ], ( b - c[ g ] ) / s[ g ], J, 4 );
                    // psi( c + s t ) = s^2 t^2 + 2 s d t + d^2 - w, d = c - x
                    const double sg = s[ g ], d = c[ g ] - x;
                    const double p2 = sg * sg, p1 = 2 * sg * d, p0 = d * d - w;
                    const double I0 = p2 * J[ 2 ] + p1 * J[ 1 ] + p0 * J[ 0 ];               // int psi phi
                    const double I1 = p2 * J[ 3 ] + p1 * J[ 2 ] + p0 * J[ 1 ];               // int psi t phi
                    const double I2 = p2 * J[ 4 ] + p1 * J[ 3 ] + p0 * J[ 2 ];               // int psi t^2 phi
                    gW[ g ] += I0;
                    // d rho / d c = W rho_g ( y - c ) / s^2, d rho / d s = W rho_g ( ( y - c )^2 / s^3 - 1 / s ); rho_g dy = phi dt
                    gc[ g ] += W[ g ] * I1 / sg;
                    gs[ g ] += W[ g ] * ( I2 - I0 ) / sg;
                }
        }
    }
};

} // namespace ot1d
} // namespace sdot
