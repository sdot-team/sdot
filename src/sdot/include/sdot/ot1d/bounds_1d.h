#pragma once

// =====================================================================================
// THE 1D TRANSPORT SOLVED BY ITS CELL BOUNDS: diracs `x_i` of masses `m_i` against a density on the line ( `Density1d.h` ), the
// cell of each dirac an interval `[ a_i, b_i ]`.
//
// * BALANCED: the cells tile the support in the order of the diracs, `b_i = F^-1( m_0 + ... + m_i )` -- the inversion of the
//   cumulative mass, exact. The potentials follow by continuity of `psi( y ) = ( y - x_i )^2 - w_i` across each bound.
// * PARTIAL ( the source lighter than the target, the rest to a sink of weight 0 ): the cell of `i` is its power cell capped by
//   the ball `| y - x_i | <= sqrt( w_i )`. In 1D the transported diracs gather in CLUSTERS of consecutive diracs whose cells tile an
//   interval `[ A, B ]` in their order, separated by gaps that go to the sink. With `t_u = F( a_u ) - C_u` ( `C_u` the mass of
//   the diracs before `u` ), the cells do not overlap iff `t` is non decreasing, and each term of the cost depends on its own
//   `t_u` only: an ISOTONIC problem, solved by thresholds ( Hochbaum, Queyranne ) -- for `theta`, the diracs whose `t` exceeds it
//   are the suffix of least sum of the derivatives at `theta`, and each side is solved again in its half of the range: about 50
//   levels of O( n log K ). A cluster ( a run of equal `t` ) has its potential vanishing at both ends ( the ends of the balls ),
//   or reaching into the void beyond an end of the support.
//
// Exact duplicates are merged ( one cell, their summed mass ) and share it in proportion to their masses.
//
// What comes out, beside the cells: the cost ( `sum int_cell ( y - x_i )^2 rho` ), the barycenters, and the derivatives of the
// cost by the envelope theorem -- `2 m_i ( x_i - b_i )` for the positions, `w_i` for the masses, `int psi d rho / d theta` for the
// parameters of the density ( `Density1d::add_potential_grads` ). Host only, sequential.
// =====================================================================================

#include "Density1d.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace sdot {
namespace ot1d {

/// what `solve_bounds_1d` writes, all in the ORIGINAL order of the diracs
struct Bounds1dOut {
    double *w, *a, *b, *mass, *bary, *gx;                // [ n ]
    double *gL, *gR;                                     // [ K ]
    double *gW, *gc, *gs;                                // [ G ]
    double  cost = 0;
    int     nb_iter = 0, status = 0;                     ///< status: 0 converged, 1 masses off by more than `tol`; `nb_iter`: the splits
    double  residual = 0;
};


/// see the header. `x`, `m`: `[ n ]`; `partial`: the cells capped by balls ( a sink of weight 0 ), else the balanced inversion.
/// `tol`: on the masses, relative to each target mass.
inline void solve_bounds_1d( const Density1d &rho, const double *x_in, const double *m_in, int n, bool partial, double tol,
                             Bounds1dOut &out ) {
    const int K = rho.nb_pieces(), G = rho.nb_gaussians();
    for ( int k = 0; k < K; ++k ) out.gL[ k ] = out.gR[ k ] = 0;
    for ( int g = 0; g < G; ++g ) out.gW[ g ] = out.gc[ g ] = out.gs[ g ] = 0;
    out.cost = 0;
    out.nb_iter = 0;
    out.status = 0;
    out.residual = 0;
    if ( n == 0 )
        return;

    // the sorted diracs, the exact duplicates merged
    std::vector<int> order( n );
    std::iota( order.begin(), order.end(), 0 );
    std::stable_sort( order.begin(), order.end(), [&]( int i, int j ) { return x_in[ i ] < x_in[ j ]; } );
    std::vector<double> x, ms;
    std::vector<int> unique_of( n );
    for ( int q = 0; q < n; ++q ) {
        const int i = order[ q ];
        if ( x.empty() || x_in[ i ] != x.back() ) {
            x.push_back( x_in[ i ] );
            ms.push_back( 0.0 );
        }
        ms.back() += m_in[ i ];
        unique_of[ i ] = int( x.size() ) - 1;
    }
    const int nu = int( x.size() );
    std::vector<double> w( nu, 0.0 ), a( nu ), b( nu ), mass( nu, 0.0 );

    if ( ! partial ) {
        // BALANCED: the inversion of the cumulated mass
        double cum = 0;
        for ( int u = 0; u < nu; ++u ) {
            a[ u ] = u ? b[ u - 1 ] : rho.support_lo();
            cum += ms[ u ];
            b[ u ] = u + 1 < nu ? rho.inv_cdf( cum ) : rho.support_hi();
            b[ u ] = std::max( b[ u ], a[ u ] );
            if ( u )
                w[ u ] = w[ u - 1 ] + ( a[ u ] - x[ u ] ) * ( a[ u ] - x[ u ] ) - ( a[ u ] - x[ u - 1 ] ) * ( a[ u ] - x[ u - 1 ] );
            if ( ! std::isfinite( w[ u ] ) )
                w[ u ] = u ? w[ u - 1 ] : 0.0;
        }
    } else {
        // PARTIAL: the clusters ( see the header )
        const double T = rho.total_mass();
        std::vector<double> C( nu + 1, 0.0 );                // the cumulated masses of the sorted diracs
        for ( int u = 0; u < nu; ++u ) C[ u + 1 ] = C[ u ] + ms[ u ];
        // `t_u` ( the mass before the cell of `u`, minus `C_u` ): non decreasing, in [ 0, T - S ]. Each term of the cost is a function
        // of its own `t_u`, of derivative `g_u( t ) = ( F^-1( t + C_u+1 ) - x_u )^2 - ( F^-1( t + C_u ) - x_u )^2`: an ISOTONIC problem.
        // Its solution by thresholds ( Hochbaum, Queyranne ): for a threshold `theta`, the diracs whose `t` exceeds it are the
        // suffix of least sum of `g_u( theta )` -- a split of the chain, each side solved again in its half of the range.
        std::vector<double> tk( nu, 0.0 );
        const double S = C[ nu ], range = std::max( 0.0, T - S ), eps_t = 4 * std::numeric_limits<double>::epsilon() * std::max( T, 1e-300 );
        struct Task { int f, l; double lo, hi; };
        std::vector<Task> todo{ Task{ 0, nu - 1, 0.0, range } };
        std::vector<double> dk( nu );
        while ( ! todo.empty() ) {
            const Task tk_ = todo.back();
            todo.pop_back();
            if ( tk_.f > tk_.l )
                continue;
            if ( tk_.hi - tk_.lo <= eps_t ) {
                for ( int u = tk_.f; u <= tk_.l; ++u )
                    tk[ u ] = tk_.lo == 0 ? 0.0 : tk_.hi == range ? range : 0.5 * ( tk_.lo + tk_.hi );
                continue;
            }
            ++out.nb_iter;
            const double theta = 0.5 * ( tk_.lo + tk_.hi );
            double q = rho.inv_cdf( theta + C[ tk_.f ] );
            for ( int u = tk_.f; u <= tk_.l; ++u ) {
                const double r = rho.inv_cdf( theta + C[ u + 1 ] );
                dk[ u ] = ( r - x[ u ] ) * ( r - x[ u ] ) - ( q - x[ u ] ) * ( q - x[ u ] );
                q = r;
            }
            // the suffix of least sum ( the empty one: 0 )
            int j = tk_.l + 1;
            double sum = 0, best = 0;
            for ( int u = tk_.l; u >= tk_.f; --u ) {
                sum += dk[ u ];
                if ( sum < best ) { best = sum; j = u; }
            }
            todo.push_back( Task{ tk_.f, j - 1, tk_.lo, theta } );
            todo.push_back( Task{ j, tk_.l, theta, tk_.hi } );
        }

        // the cells, and the weights: the clusters are the runs of equal `t`; `psi( A ) = 0` ( `psi( B ) = 0` for a cluster held
        // against the low end of the support, where its first ball reaches beyond, into the void ), `psi` continuous inside
        double rmax = 0;
        for ( int f = 0; f < nu; ) {
            int l = f;
            while ( l + 1 < nu && tk[ l + 1 ] == tk[ f ] )
                ++l;
            for ( int u = f; u <= l; ++u ) {
                a[ u ] = u > f ? b[ u - 1 ] : rho.inv_cdf( tk[ u ] + C[ u ] );
                b[ u ] = std::max( a[ u ], rho.inv_cdf( tk[ u ] + C[ u + 1 ] ) );
                mass[ u ] = rho.cdf( b[ u ] ) - rho.cdf( a[ u ] );
                rmax = std::max( rmax, std::abs( mass[ u ] - ms[ u ] ) / ms[ u ] );
            }
            if ( tk[ f ] > 0 || range == 0 ) {
                w[ f ] = ( a[ f ] - x[ f ] ) * ( a[ f ] - x[ f ] );
                for ( int u = f; u < l; ++u )
                    w[ u + 1 ] = w[ u ] + ( b[ u ] - x[ u + 1 ] ) * ( b[ u ] - x[ u + 1 ] ) - ( b[ u ] - x[ u ] ) * ( b[ u ] - x[ u ] );
            } else {
                w[ l ] = ( b[ l ] - x[ l ] ) * ( b[ l ] - x[ l ] );
                for ( int u = l; u > f; --u )
                    w[ u - 1 ] = w[ u ] + ( a[ u ] - x[ u - 1 ] ) * ( a[ u ] - x[ u - 1 ] ) - ( a[ u ] - x[ u ] ) * ( a[ u ] - x[ u ] );
            }
            f = l + 1;
        }
        // ( the precision of the inversion: a few ulps of the total mass, relative to the lightest dirac )
        double min_m = INFINITY;
        for ( int u = 0; u < nu; ++u ) min_m = std::min( min_m, ms[ u ] );
        out.residual = rmax;
        out.status = rmax <= std::max( tol, 256 * std::numeric_limits<double>::epsilon() * T / min_m ) ? 0 : 1;
    }

    // the moments of the cells, the cost and the derivatives
    std::vector<double> m0( nu ), m1( nu ), m2( nu );
    for ( int u = 0; u < nu; ++u ) {
        double mo[ 3 ];
        if ( b[ u ] > a[ u ] )
            rho.moments( a[ u ], b[ u ], x[ u ], mo );
        else
            mo[ 0 ] = mo[ 1 ] = mo[ 2 ] = 0;
        m0[ u ] = mo[ 0 ]; m1[ u ] = mo[ 1 ]; m2[ u ] = mo[ 2 ];
        out.cost += mo[ 2 ];
        if ( b[ u ] > a[ u ] )
            rho.add_potential_grads( a[ u ], b[ u ], x[ u ], w[ u ], out.gL, out.gR, out.gW, out.gc, out.gs );
    }
    for ( int i = 0; i < n; ++i ) {
        const int u = unique_of[ i ];
        const double share = ms[ u ] > 0 ? m_in[ i ] / ms[ u ] : 0.0;
        out.w[ i ] = w[ u ];
        out.a[ i ] = a[ u ];
        out.b[ i ] = b[ u ];
        out.mass[ i ] = m0[ u ] * share;
        out.bary[ i ] = m0[ u ] > 0 ? x[ u ] + m1[ u ] / m0[ u ] : x[ u ];
        out.gx[ i ] = - 2 * m1[ u ] * share;             // 2 int ( x - y ) rho, the share of the dirac
    }
}

} // namespace ot1d
} // namespace sdot
