#pragma once

#include <loom/support/common_macros.h>
#include <loom/support/containers/Matrix.h>
#include <loom/support/containers/Vector.h>
#include <loom/support/math.h>
#include "integration/SimplexRule.h"

namespace sdot {

// A SMOOTH black-box density, integrated by an adaptive quadrature of HIGH DEGREE -- what a density that has no closed form
// beyond 3D ( `SumOfGaussians` in 4D and more ) is wrapped in, instead of `PointwiseDensity`.
//
// `PointwiseDensity` takes the rule of degree 2 on a simplex and bisects it while the rule and its two halves differ by more than
// `1e-5` relatively, 8 levels at most. In 4D, 8 Maubach bisections only halve the size twice: on a cell as wide as the gaussians
// the masses came out 1e-3 off ( the domain's mass 0.99958 by `measures`, 0.99823 by the sweep of Newton ), and the solve stagnated
// at 1e-2 -- no step can bring masses closer than they are computed. Tightening the bisection ( `4 d` levels ) cost 30 times as much
// for an error still of 8e-5.
//
// Here the rule is GRUNDMANN-MOLLER ( `integration/SimplexRule.h` ) of degree `2 S + 1` ( `S = 4`: degree 9, 126 nodes in 4D ),
// and its error is ESTIMATED on the same simplex by the rule of degree `2 S - 1`: a smooth integrand converges like the degree, so
// that the gap between the two bounds the error of the coarser one -- the finer one is kept. A simplex is accepted when that gap is
// under `rtol` of its value ( `1e-6` ) or under `atol` ( `1e-11`, absolute: the density's mass is normalized, and a simplex in the tail of a gaussian
// has nothing relative to keep ); otherwise it is bisected ( Maubach, as `PointwiseDensity`: an index rule, each sub-simplex
// an affine function of the original vertices ), down to `max_depth` levels.
//
// The derivative is that of what is computed, on the same leaves ( the criterion is deterministic ): the volume of each leaf with
// its vertices ( cofactors ), each node a fixed barycentric combination of them. A refinement that flips changes the value by less
// than the error of the finer rule, under the tolerances: invisible to Newton and to a finite difference of reasonable step.
//
// What it asks of `D`: `value_at( x )`, `gradient_at( x )`, `add_value_grad_at( gd, x, g )` ( as `PointwiseDensity` ).
template<class D>
struct HighOrderPointwiseDensity {
    using TF = typename D::TF;
    static constexpr int ct_dim = D::ct_dim;
    static constexpr bool is_constant = false;

    static constexpr int S         = 4;                 ///< the index of the rule kept ( degree `2 S + 1` )
    static constexpr int degree    = 2 * S + 1;          ///< ( read by the facets of the hessian, `sdotplan/Sweep.h` )
    static constexpr int max_depth = 3 * ct_dim;         ///< bisections: the size divided by 8 at most
    static constexpr TF  rtol      = 1e-6;               ///< on `| Q_9 - Q_7 |`: the error of `Q_9` is far below ( `( h / scale )^2` less )
    static constexpr TF  atol      = 1e-11;

    D dens;

    using Bary = Vector<Vector<TF,ct_dim+1>,ct_dim+1>;

    HD static Bary whole() {
        return Bary( Function(), []( PI k ) { return Vector<TF,ct_dim+1>( Function(), [&]( PI j ) { return TF( j == k ); } ); } );
    }

    HD static auto points_of( const Bary &b, const auto &pts ) {
        return Vector<Vector<TF,ct_dim>,ct_dim+1>( Function(), [&]( PI k ) {
            return Vector<TF,ct_dim>( Function(), [&]( PI c ) {
                TF s = 0;
                for ( SI j = 0; j <= ct_dim; ++j )
                    s += b[ k ][ j ] * TF( pts[ j ][ c ] );
                return s;
            } );
        } );
    }

    /// Maubach: the edge `( 0, d )` is cut, the new vertex second in both children ( see `PointwiseDensity::bisect` )
    HD static void bisect( const Bary &b, Bary &lo, Bary &hi ) {
        Vector<TF,ct_dim+1> mid;
        for ( SI j = 0; j <= ct_dim; ++j )
            mid[ j ] = ( b[ 0 ][ j ] + b[ ct_dim ][ j ] ) / 2;
        lo[ 0 ] = b[ 0 ];
        hi[ 0 ] = b[ ct_dim ];
        lo[ 1 ] = mid;
        hi[ 1 ] = mid;
        for ( SI k = 1; k < ct_dim; ++k ) {
            lo[ k + 1 ] = b[ k ];
            hi[ k + 1 ] = b[ k ];
        }
    }

    HD static TF factorial() {
        TF res = 1;
        for ( int i = 2; i <= ct_dim; ++i )
            res *= i;
        return res;
    }

    HD static auto edge_matrix( const auto &P ) {
        return Matrix<TF,ct_dim>::with_func( [&]( auto r, auto c ) { return P[ c + 1 ][ r ] - P[ 0 ][ r ]; } );
    }

    HD static TF volume( const auto &P ) {
        const TF det = edge_matrix( P ).determinant();
        return ( det < 0 ? -det : det ) / factorial();
    }

    /// `func( x, w, bary )` for the nodes of the rule of degree `deg` on the simplex `P`: `sum w f( x )` is its integral
    HD static void for_each_node( const auto &P, int deg, auto &&func ) {
        const TF vol = volume( P );
        integration::for_each_simplex_node<ct_dim,TF>( deg, [&]( const TF *bary, TF w ) {
            const auto x = Vector<TF,ct_dim>( Function(), [&]( PI c ) {
                TF s = 0;
                for ( int k = 0; k <= ct_dim; ++k )
                    s += bary[ k ] * P[ k ][ c ];
                return s;
            } );
            func( x, vol * w, bary );
        } );
    }

    HD TF rule( const auto &P, int deg ) const {
        TF s = 0;
        for_each_node( P, deg, [&]( const auto &x, TF w, const TF * ) { s += w * TF( dens.value_at( x ) ); } );
        return s;
    }

    /// the leaves of the subdivision, `func( leaf, value )` ( the forward sums them, the backward differentiates them again )
    HD void for_each_leaf( const auto &pts, auto &&func ) const {
        Vector<Bary,max_depth+2> stack;
        Vector<int,max_depth+2>  depth;
        SI top = 0;
        stack[ 0 ] = whole();
        depth[ 0 ] = 0;
        while ( top >= 0 ) {
            const Bary b = stack[ top ];
            const int dp = depth[ top ];
            --top;
            const auto P = points_of( b, pts );
            const TF fine = rule( P, degree ), coarse = rule( P, degree - 2 );
            const TF diff = fine > coarse ? fine - coarse : coarse - fine, mag = fine < 0 ? -fine : fine;
            if ( dp >= max_depth || diff <= rtol * mag || diff <= atol ) {
                func( b, fine );
                continue;
            }
            Bary lo, hi;
            bisect( b, lo, hi );
            ++top; stack[ top ] = lo; depth[ top ] = dp + 1;
            ++top; stack[ top ] = hi; depth[ top ] = dp + 1;
        }
    }

    HD TF integrate_over_simplex( const auto &pts ) const {
        TF res = 0;
        for_each_leaf( pts, [&]( const Bary &, TF v ) { res += v; } );
        return res;
    }

    HD void integrate_moments_over_simplex( const auto &pts, TF &m, auto &mx, TF &m2 ) const {
        for_each_leaf( pts, [&]( const Bary &b, TF ) {
            for_each_node( points_of( b, pts ), degree, [&]( const auto &x, TF w, const TF * ) {
                const TF r = w * TF( dens.value_at( x ) );
                m += r;
                for ( int c = 0; c < ct_dim; ++c )
                    mx[ c ] += r * x[ c ];
                m2 += r * norm_2_p2( x );
            } );
        } );
    }

    HD void integrate_over_simplex_bwd( const auto &pts, TF g, auto &&grad_pts, auto &&grad_dist ) const {
        for_each_leaf( pts, [&]( const Bary &b, TF ) {
            const auto P = points_of( b, pts );
            auto gl = Vector<Vector<TF,ct_dim>,ct_dim+1>( Function(), []( PI ) { return Vector<TF,ct_dim>::zeros(); } );

            // the volume: `d |det| / d M = sign( det ) cofactor( M )`, the first vertex taking minus the sum of the columns
            const auto M = edge_matrix( P );
            const TF det = M.determinant(), vol = ( det < 0 ? -det : det ) / factorial();
            TF s = 0;
            for_each_node( P, degree, [&]( const auto &x, TF w, const TF * ) { s += w * TF( dens.value_at( x ) ); } );
            const TF gv = ( det < 0 ? -g : g ) * ( vol > 0 ? s / vol : TF( 0 ) ) / factorial();
            for ( PI r = 0; r < ct_dim; ++r ) {
                TF row_sum = 0;
                for ( PI c = 0; c < ct_dim; ++c ) {
                    const TF minor = M.without_row_and_col( r, c ).determinant();
                    const TF cof = ( ( r + c ) % 2 ? -minor : minor ) * gv;
                    gl[ c + 1 ][ r ] += cof;
                    row_sum += cof;
                }
                gl[ 0 ][ r ] -= row_sum;
            }

            // the nodes, and the parameters of the density at them
            for_each_node( P, degree, [&]( const auto &x, TF w, const TF *bary ) {
                const auto gr = dens.gradient_at( x );
                for ( int k = 0; k <= ct_dim; ++k )
                    for ( int c = 0; c < ct_dim; ++c )
                        gl[ k ][ c ] += g * w * TF( gr[ c ] ) * bary[ k ];
                dens.add_value_grad_at( grad_dist, x, g * w );
            } );

            // vertex `k` of the leaf is `sum_j b[ k ][ j ] pts[ j ]`
            for ( SI k = 0; k <= ct_dim; ++k )
                for ( SI j = 0; j <= ct_dim; ++j )
                    for ( PI c = 0; c < ct_dim; ++c )
                        grad_pts[ j ][ c ] += b[ k ][ j ] * gl[ k ][ c ];
        } );
    }
};

} // namespace sdot
