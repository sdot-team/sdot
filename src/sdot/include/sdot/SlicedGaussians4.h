#pragma once

#include <loom/support/common_macros.h>
#include <loom/support/containers/Vector.h>
#include <loom/support/math.h>
#include "HighOrderPointwiseDensity.h"
#include "integration/StdGaussian4.h"
#if ! defined( __CUDACC__ )
#include <algorithm>
#include <vector>
#endif

namespace sdot {

// The gaussians of a `SumOfGaussians` in 4D, on one piece: each simplex integrated by SLICES ( `integration/StdGaussian4.h`: 3D
// tetrahedra integrated exactly by their faces, times `phi_1` across, Gauss-Legendre along ), each facet of the hessian exactly
// ( the 3D standard measure of its tetrahedra in its hyperplane, times `phi_1` of its distance ). A gaussian farther than `9 s` from
// the simplex is nothing ( as `SumOfGaussians::far3` ).
//
// The adjoint ( derivatives with respect to the vertices and the parameters ) is that of the adaptive quadrature of degree 9
// ( `HighOrderPointwiseDensity` ): the same integral within its tolerances, not the derivative of the slices.
//
// THE WHOLE PIECE AT ONCE ( `integrate_piece`, `integrate_moments_piece`: `diagram/Ops.h` takes them before the simplices; CPU only ):
// the same slices `y_0 = t`, but of the PIECE, a convex polytope -- its slice is a convex polyhedron whose faces are the slices of its
// facets, integrated by the cones of its faces from the center ( `std_face3`'s formulas on polygons: the cone, and the 2D measure
// for the moments ). `A( t )` is smooth between the heights of the piece's vertices: Gauss-Legendre there, on panels of one standard
// unit at most, with fewer points on a short panel ( `gl_points` ). A cell of the fan had hundreds of simplices, each sliced at 32
// heights at least into tetrahedra of 12 edges; a slice of the cell has a few dozen edges.
template<class G>
struct SlicedGaussians4 {
    using TF = typename G::TF;
    static constexpr int ct_dim = 4;
    static constexpr bool is_constant = false;

    G dens;

    HD auto value_at( const auto &x ) const { return dens.value_at( x ); }
    HD auto gradient_at( const auto &x ) const { return dens.gradient_at( x ); }
    HD void add_value_grad_at( auto &&grad_dist, const auto &x, TF g ) const { dens.add_value_grad_at( grad_dist, x, g ); }

    /// `true` when gaussian `i` is farther than `9 s` from the box of the points `P[ 0 .. nb )`
    HD bool far( SI i, const auto &P, int nb ) const {
        const TF s = dens.sigma_of( i );
        TF d2 = 0;
        for ( int c = 0; c < 4; ++c ) {
            const TF cc = dens.center_of( i, c );
            TF lo = TF( P[ 0 ][ c ] ), hi = lo;
            for ( int k = 1; k < nb; ++k ) { lo = sdot::fmin( lo, TF( P[ k ][ c ] ) ); hi = sdot::fmax( hi, TF( P[ k ][ c ] ) ); }
            const TF e = sdot::fmax( sdot::fmax( lo - cc, cc - hi ), TF( 0 ) );
            d2 += e * e;
        }
        return ! ( d2 < 81 * s * s );
    }

    /// `func( w, s, c, M, N, Y2 )` for each gaussian near the simplex `pts`: its standard moments over it
    HD void for_each_term( const auto &pts, auto &&func ) const {
        const SI n = dens.nb_terms();
        for ( SI i = 0; i < n; ++i ) {
            if ( far( i, pts, 5 ) )
                continue;
            const TF s = dens.sigma_of( i ), is = 1 / s;
            TF c[ 4 ], Y[ 5 ][ 4 ];
            for ( int d = 0; d < 4; ++d ) c[ d ] = dens.center_of( i, d );
            for ( int k = 0; k < 5; ++k )
                for ( int d = 0; d < 4; ++d )
                    Y[ k ][ d ] = ( TF( pts[ k ][ d ] ) - c[ d ] ) * is;
            TF M, N[ 4 ], Y2;
            integration::std_simplex4<TF>( Y, M, N, Y2 );
            func( dens.weight_of( i ), s, c, M, N, Y2 );
        }
    }

    HD TF integrate_over_simplex( const auto &pts ) const {
        TF res = 0;
        for_each_term( pts, [&]( TF w, TF, const TF *, TF M, const TF *, TF ) { res += w * M; } );
        return res;
    }

    HD void integrate_moments_over_simplex( const auto &pts, TF &m, auto &mx, TF &m2 ) const {
        for_each_term( pts, [&]( TF w, TF s, const TF *c, TF M, const TF *N, TF Y2 ) {
            TF cN = 0, c2 = 0;
            for ( int d = 0; d < 4; ++d ) { cN += c[ d ] * N[ d ]; c2 += c[ d ] * c[ d ]; }
            m += w * M;
            for ( int d = 0; d < 4; ++d )
                mx[ d ] += w * ( c[ d ] * M + s * N[ d ] );
            m2 += w * ( c2 * M + 2 * s * cN + s * s * Y2 );
        } );
    }

    /// `Int_facet rho`: per gaussian, `w phi_1( d / s ) / s` times the 3D standard measure of the facet's tetrahedra, in an
    /// orthonormal frame of its hyperplane scaled by `1 / s`
    HD TF facet_mass( const auto &pc, int cut ) const {
        // the hyperplane: its unit normal and an orthonormal frame, from the first simplex of the fan ( Gram-Schmidt )
        TF base[ 4 ][ 4 ], o[ 4 ];
        bool has = false;
        pc.template for_each_facet_simplex<TF>( cut, [&]( const auto &p, TF ) {
            if ( has )
                return;
            TF e[ 4 ][ 4 ] = {};
            for ( int k = 0; k < 3; ++k )
                for ( int d = 0; d < 4; ++d )
                    e[ k ][ d ] = p[ k + 1 ][ d ] - p[ 0 ][ d ];
            // a fourth direction, the axis least spanned, then Gram-Schmidt: `base[ 0..2 ]` the plane, `base[ 3 ]` the normal
            for ( int d = 0; d < 4; ++d ) e[ 3 ][ d ] = 0;
            int best = 0;
            TF bv = 1e300;
            for ( int a = 0; a < 4; ++a ) {
                TF s = 0;
                for ( int k = 0; k < 3; ++k ) s += e[ k ][ a ] * e[ k ][ a ];
                if ( s < bv ) { bv = s; best = a; }
            }
            e[ 3 ][ best ] = 1;
            for ( int k = 0; k < 4; ++k ) {
                TF v[ 4 ];
                for ( int d = 0; d < 4; ++d ) v[ d ] = e[ k ][ d ];
                for ( int j = 0; j < k; ++j ) {
                    TF dot = 0;
                    for ( int d = 0; d < 4; ++d ) dot += v[ d ] * base[ j ][ d ];
                    for ( int d = 0; d < 4; ++d ) v[ d ] -= dot * base[ j ][ d ];
                }
                TF l = 0;
                for ( int d = 0; d < 4; ++d ) l += v[ d ] * v[ d ];
                l = sdot::sqrt( l );
                if ( ! ( l > 0 ) )
                    return;
                for ( int d = 0; d < 4; ++d ) base[ k ][ d ] = v[ d ] / l;
            }
            for ( int d = 0; d < 4; ++d ) o[ d ] = p[ 0 ][ d ];
            has = true;
        } );
        if ( ! has )
            return 0;
        TF res = 0;
        const SI n = dens.nb_terms();
        for ( SI i = 0; i < n; ++i ) {
            const TF s = dens.sigma_of( i ), is = 1 / s;
            TF c[ 4 ];
            for ( int d = 0; d < 4; ++d ) c[ d ] = dens.center_of( i, d );
            TF h = 0;
            for ( int d = 0; d < 4; ++d ) h += ( o[ d ] - c[ d ] ) * base[ 3 ][ d ];
            if ( h * h > 81 * s * s )
                continue;
            TF acc = 0;
            pc.template for_each_facet_simplex<TF>( cut, [&]( const auto &p, TF ) {
                TF Z[ 4 ][ 3 ];
                for ( int k = 0; k < 4; ++k )
                    for ( int j = 0; j < 3; ++j ) {
                        TF z = 0;
                        for ( int d = 0; d < 4; ++d ) z += ( p[ k ][ d ] - c[ d ] ) * base[ j ][ d ];
                        Z[ k ][ j ] = z * is;
                    }
                TF Mt, Nv[ 3 ], Y2;
                integration::StdFace3<TF> F[ 4 ];
                integration::std_tet3<TF>( Z, 0, F, Mt, Nv, Y2 );
                acc += Mt;
            } );
            res += dens.weight_of( i ) * sdot::exp( - h * h / ( 2 * s * s ) ) * acc / ( s * TF( 2.50662827463100050242 ) );
        }
        return res;
    }

#if ! defined( __CUDACC__ )
    /// the Gauss-Legendre points for a panel of `w` standard units ( an analytic integrand of scale 1, `phi_1` times the slices: the
    /// error of `n` points goes as `( w / 2 )^{ 2 n } / sqrt( ( 2 n )! )`, kept under 1e-17 )
    static int gl_points( TF w ) {
        return w > TF( 0.30 ) ? 8 : w > TF( 0.18 ) ? 7 : w > TF( 0.087 ) ? 6 : w > TF( 0.028 ) ? 5 : w > TF( 0.0035 ) ? 4 : 3;
    }

    /// `func( w, s, c, M, N, Y2 )` for each gaussian near the piece `pc` ( a convex polytope of simple vertices, `LocalN` ): its
    /// standard moments over it, by slices of the whole piece. `false` when the piece is not one it can read ( the simplices then )
    template<class PC>
    bool for_each_term_piece( const PC &pc, auto &&func ) const {
        if ( ! pc.bounded() )
            return false;
        const int nv = pc.nb_vertices(), nc = pc.nb_cuts();
        if ( nv < 5 )
            return false;
        thread_local std::vector<int> e_a, e_b, f_beg, f_edge, cut_slot;
        thread_local std::vector<TF> X, pl, hgt, P;
        thread_local std::vector<int> crossing;
        // the vertices, the edges ( each once: its two ends, its three carrying cuts ), the planes of the cuts
        X.resize( 4 * nv );
        for ( int i = 0; i < nv; ++i )
            for ( int d = 0; d < 4; ++d )
                X[ 4 * i + d ] = TF( pc.coord( i, d ) );
        e_a.clear(); e_b.clear();
        thread_local std::vector<int> e_cut;
        e_cut.clear();
        for ( int i = 0; i < nv; ++i )
            for ( int r = 0; r < 4; ++r ) {
                const int j = pc.vertex_neighbor( i, r );
                if ( j < 0 || j >= nv )
                    return false;
                if ( j <= i )
                    continue;
                e_a.push_back( i ); e_b.push_back( j );
                for ( int q = 0; q < 4; ++q )
                    if ( q != r )
                        e_cut.push_back( pc.vertex_cut( i, q ) );
            }
        const int ne = int( e_a.size() );
        // the faces: per cut, its edges ( CSR ), its outward plane ( global coordinates )
        cut_slot.assign( nc, -1 );
        int nf = 0;
        for ( int q = 0; q < 3 * ne; ++q ) {
            const int k = e_cut[ q ];
            if ( k < 0 || k >= nc )
                return false;
            if ( cut_slot[ k ] < 0 )
                cut_slot[ k ] = nf++;
        }
        f_beg.assign( nf + 1, 0 );
        for ( int q = 0; q < 3 * ne; ++q ) ++f_beg[ cut_slot[ e_cut[ q ] ] + 1 ];
        for ( int f = 0; f < nf; ++f ) f_beg[ f + 1 ] += f_beg[ f ];
        f_edge.resize( 3 * ne );
        {
            thread_local std::vector<int> fill;
            fill.assign( f_beg.begin(), f_beg.end() - 1 );
            for ( int q = 0; q < 3 * ne; ++q ) f_edge[ fill[ cut_slot[ e_cut[ q ] ] ]++ ] = q / 3;
        }
        pl.assign( 5 * nf, 0 );
        for ( int k = 0; k < nc; ++k ) {
            const int f = cut_slot[ k ];
            if ( f < 0 )
                continue;
            typename PC::TKernel dir[ 4 ], off;
            if ( ! pc.plane_of_cut( k, dir, off ) )
                pl[ 5 * f + 4 ] = std::numeric_limits<TF>::quiet_NaN();   // ( a degenerate face: skipped )
            else {
                for ( int d = 0; d < 4; ++d ) pl[ 5 * f + d ] = TF( dir[ d ] );
                pl[ 5 * f + 4 ] = TF( off );
            }
        }
        // the box of the piece ( the far gaussians )
        TF lo[ 4 ], hi[ 4 ];
        for ( int d = 0; d < 4; ++d ) { lo[ d ] = hi[ d ] = X[ d ]; }
        for ( int i = 1; i < nv; ++i )
            for ( int d = 0; d < 4; ++d ) { lo[ d ] = std::min( lo[ d ], X[ 4 * i + d ] ); hi[ d ] = std::max( hi[ d ], X[ 4 * i + d ] ); }

        const TF inv_4pi = TF( 0.079577471545947667884 ), sq_2pi = TF( 2.5066282746310005024157652848110 ), inv_sq_2pi = TF( 0.39894228040143267794 );
        const SI n = dens.nb_terms();
        for ( SI g = 0; g < n; ++g ) {
            const TF s = dens.sigma_of( g ), is = 1 / s;
            TF c[ 4 ], d2 = 0;
            for ( int d = 0; d < 4; ++d ) {
                c[ d ] = dens.center_of( g, d );
                const TF e = std::max( std::max( lo[ d ] - c[ d ], c[ d ] - hi[ d ] ), TF( 0 ) );
                d2 += e * e;
            }
            if ( ! ( d2 < 81 * s * s ) )
                continue;
            // the heights of the vertices, sorted
            hgt.resize( nv );
            for ( int i = 0; i < nv; ++i ) hgt[ i ] = ( X[ 4 * i ] - c[ 0 ] ) * is;
            thread_local std::vector<TF> sorted;
            sorted.assign( hgt.begin(), hgt.end() );
            std::sort( sorted.begin(), sorted.end() );
            TF M = 0, N[ 4 ] = { 0, 0, 0, 0 }, Y2 = 0;
            const TF cut = 9;
            P.resize( 3 * ne );
            crossing.resize( ne );
            for ( int j = 0; j + 1 < nv; ++j ) {
                const TF a = std::max( sorted[ j ], -cut ), b = std::min( sorted[ j + 1 ], cut );
                if ( ! ( b > a ) )
                    continue;
                const int np = int( std::min( std::max( std::ceil( b - a ), TF( 1 ) ), TF( 18 ) ) );
                const TF hw = ( b - a ) / ( 2 * np );
                const int nn = gl_points( 2 * hw );
                const double *gx = sdot::detail::g3_gl_x[ nn - 3 ], *gw = sdot::detail::g3_gl_w[ nn - 3 ];
                for ( int p = 0; p < np; ++p ) {
                    const TF mid = a + TF( 2 * p + 1 ) * hw;
                    for ( int q = 0; q < nn; ++q ) {
                        const TF t = mid + hw * TF( gx[ q ] ), wt = hw * TF( gw[ q ] ) * inv_sq_2pi * std::exp( - t * t / 2 );
                        // the slice: the crossing of each edge, in the standard 3D frame
                        for ( int e = 0; e < ne; ++e ) {
                            const TF ha = hgt[ e_a[ e ] ], hb = hgt[ e_b[ e ] ];
                            crossing[ e ] = ( ha < t ) != ( hb < t );
                            if ( ! crossing[ e ] )
                                continue;
                            const TF fr = ( t - ha ) / ( hb - ha );
                            for ( int d = 0; d < 3; ++d )
                                P[ 3 * e + d ] = ( X[ 4 * e_a[ e ] + d + 1 ] + fr * ( X[ 4 * e_b[ e ] + d + 1 ] - X[ 4 * e_a[ e ] + d + 1 ] ) - c[ d + 1 ] ) * is;
                        }
                        // its faces: the cones from the center ( `std_face3` on a polygon ), and `Int_face phi` for the moments
                        TF W = 0, H = 0, Nv[ 3 ] = { 0, 0, 0 };
                        for ( int f = 0; f < nf; ++f ) {
                            const TF *L = &pl[ 5 * f ];
                            if ( L[ 4 ] != L[ 4 ] )
                                continue;
                            TF nrm = std::sqrt( L[ 1 ] * L[ 1 ] + L[ 2 ] * L[ 2 ] + L[ 3 ] * L[ 3 ] );
                            const TF full = std::sqrt( nrm * nrm + L[ 0 ] * L[ 0 ] );
                            if ( ! ( nrm > TF( 1e-12 ) * full ) )
                                continue;                // ( a facet parallel to the slices: no area in them )
                            constexpr int CAP = 64;
                            TF Q[ CAP ][ 2 ], ang[ CAP ];
                            int nq = 0;
                            TF nv3[ 3 ] = { L[ 1 ] / nrm, L[ 2 ] / nrm, L[ 3 ] / nrm };
                            const TF rhs = ( L[ 4 ] - L[ 0 ] * c[ 0 ] - L[ 1 ] * c[ 1 ] - L[ 2 ] * c[ 2 ] - L[ 3 ] * c[ 3 ] ) * is - L[ 0 ] * t;
                            const TF h = rhs / nrm;
                            // the in-plane frame: `e1` toward the farthest crossing from the first, `e2 = n x e1`
                            int first = -1, far_ = -1;
                            TF best = 0;
                            for ( int k = f_beg[ f ]; k < f_beg[ f + 1 ]; ++k ) {
                                const int e = f_edge[ k ];
                                if ( ! crossing[ e ] )
                                    continue;
                                if ( first < 0 ) { first = e; continue; }
                                TF dd = 0;
                                for ( int d = 0; d < 3; ++d ) dd += ( P[ 3 * e + d ] - P[ 3 * first + d ] ) * ( P[ 3 * e + d ] - P[ 3 * first + d ] );
                                if ( dd > best ) { best = dd; far_ = e; }
                            }
                            if ( far_ < 0 || ! ( best > 0 ) )
                                continue;
                            TF e1[ 3 ], e2[ 3 ], dot = 0;
                            for ( int d = 0; d < 3; ++d ) { e1[ d ] = P[ 3 * far_ + d ] - P[ 3 * first + d ]; dot += e1[ d ] * nv3[ d ]; }
                            for ( int d = 0; d < 3; ++d ) e1[ d ] -= dot * nv3[ d ];
                            const TF l1 = std::sqrt( e1[ 0 ] * e1[ 0 ] + e1[ 1 ] * e1[ 1 ] + e1[ 2 ] * e1[ 2 ] );
                            if ( ! ( l1 > 0 ) )
                                continue;
                            for ( int d = 0; d < 3; ++d ) e1[ d ] /= l1;
                            e2[ 0 ] = nv3[ 1 ] * e1[ 2 ] - nv3[ 2 ] * e1[ 1 ];
                            e2[ 1 ] = nv3[ 2 ] * e1[ 0 ] - nv3[ 0 ] * e1[ 2 ];
                            e2[ 2 ] = nv3[ 0 ] * e1[ 1 ] - nv3[ 1 ] * e1[ 0 ];
                            TF cu = 0, cv = 0;
                            for ( int k = f_beg[ f ]; k < f_beg[ f + 1 ] && nq < CAP; ++k ) {
                                const int e = f_edge[ k ];
                                if ( ! crossing[ e ] )
                                    continue;
                                Q[ nq ][ 0 ] = e1[ 0 ] * P[ 3 * e ] + e1[ 1 ] * P[ 3 * e + 1 ] + e1[ 2 ] * P[ 3 * e + 2 ];
                                Q[ nq ][ 1 ] = e2[ 0 ] * P[ 3 * e ] + e2[ 1 ] * P[ 3 * e + 1 ] + e2[ 2 ] * P[ 3 * e + 2 ];
                                cu += Q[ nq ][ 0 ]; cv += Q[ nq ][ 1 ];
                                ++nq;
                            }
                            if ( nq < 3 )
                                continue;
                            cu /= nq; cv /= nq;
                            for ( int k = 0; k < nq; ++k ) ang[ k ] = std::atan2( Q[ k ][ 1 ] - cv, Q[ k ][ 0 ] - cu );
                            for ( int k = 1; k < nq; ++k )   // ( counterclockwise about `n`: the polygon is convex )
                                for ( int r = k; r > 0 && ang[ r - 1 ] > ang[ r ]; --r ) {
                                    std::swap( ang[ r ], ang[ r - 1 ] ); std::swap( Q[ r ][ 0 ], Q[ r - 1 ][ 0 ] ); std::swap( Q[ r ][ 1 ], Q[ r - 1 ][ 1 ] );
                                }
                            sdot::detail::G3Face<TF> GF;
                            if ( h != 0 )
                                GF.set( h < 0 ? -h : h );
                            TF cone = 0, M00 = 0;
                            for ( int k = 0; k < nq; ++k ) {
                                const int l = k + 1 < nq ? k + 1 : 0;
                                const TF dx = Q[ l ][ 0 ] - Q[ k ][ 0 ], dy = Q[ l ][ 1 ] - Q[ k ][ 1 ];
                                const TF len = std::sqrt( dx * dx + dy * dy );
                                if ( ! ( len > 0 ) )
                                    continue;
                                const TF tu = dx / len, tv = dy / len, nu = tv, nw = -tu;
                                const TF pp = nu * Q[ k ][ 0 ] + nw * Q[ k ][ 1 ];
                                const TF t0 = tu * Q[ k ][ 0 ] + tv * Q[ k ][ 1 ], t1 = tu * Q[ l ][ 0 ] + tv * Q[ l ][ 1 ];
                                if ( h != 0 )
                                    cone += sdot::detail::g3_cone_edge( GF, pp, t0, t1 );
                                M00 += integration::std_wedge_measure<TF>( Vector<TF,2>( Values(), Q[ k ][ 0 ], Q[ k ][ 1 ] ), Vector<TF,2>( Values(), Q[ l ][ 0 ], Q[ l ][ 1 ] ), TF( 8 ), 4 );
                            }
                            W += h * inv_4pi * cone;
                            const TF Ff = std::exp( - h * h / 2 ) / sq_2pi * M00;
                            for ( int d = 0; d < 3; ++d ) Nv[ d ] -= nv3[ d ] * Ff;
                            H += h * Ff;
                        }
                        const TF A = W < 0 ? -W : W, Q2 = 3 * A - H;
                        M += wt * A;
                        N[ 0 ] += wt * t * A;
                        for ( int d = 0; d < 3; ++d ) N[ d + 1 ] += wt * Nv[ d ];
                        Y2 += wt * ( t * t * A + Q2 );
                    }
                }
            }
            func( dens.weight_of( g ), s, c, M, N, Y2 );
        }
        return true;
    }

    /// `Int_piece rho` ( `diagram::integrate_into` ), `false`: by the simplices
    template<class PC>
    bool integrate_piece( const PC &pc, TF &res ) const {
        TF sum = 0;
        if ( ! for_each_term_piece( pc, [&]( TF w, TF, const TF *, TF M, const TF *, TF ) { sum += w * M; } ) )
            return false;
        res += sum;
        return true;
    }

    /// the moments of the piece ( `diagram::integrate_moments_into` ), `false`: by the simplices
    template<class PC>
    bool integrate_moments_piece( const PC &pc, TF &m, auto &mx, TF &m2 ) const {
        return for_each_term_piece( pc, [&]( TF w, TF s, const TF *c, TF M, const TF *N, TF Y2 ) {
            TF cN = 0, c2 = 0;
            for ( int d = 0; d < 4; ++d ) { cN += c[ d ] * N[ d ]; c2 += c[ d ] * c[ d ]; }
            m += w * M;
            for ( int d = 0; d < 4; ++d )
                mx[ d ] += w * ( c[ d ] * M + s * N[ d ] );
            m2 += w * ( c2 * M + 2 * s * cN + s * s * Y2 );
        } );
    }
#endif

    HD void integrate_over_simplex_bwd( const auto &pts, TF g, auto &&grad_pts, auto &&grad_dist ) const {
        HighOrderPointwiseDensity<G>{ dens }.integrate_over_simplex_bwd( pts, g, grad_pts, grad_dist );
    }
};

} // namespace sdot
