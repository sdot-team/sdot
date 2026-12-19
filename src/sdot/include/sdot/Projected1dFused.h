#pragma once

// =====================================================================================
// THE LOSS OF BALLS ON 1D DETECTORS IN ONE PASS: for each view, the deposit of the balls on the cells of the detector,
// the squared Wasserstein distance between that image and the data ( diracs at the centres of the cells ), and the
// derivative of that distance with respect to the centres ( and the radii, the masses ) of the balls, in ONE call,
// without the image or its potential going through anything else. On the card, three kernels ( the SPLIT path, the
// default: a deposit and a gather as parallel as `Projected1d.h`'s, the rows in a global scratch that stays in the L2
// cache, the transport a thread per row ), or one ( TILE < 0: a block per tile of views, its rows in shared memory --
// slower, its threads wait for their balls ); on the CPU, the rows split between the threads.
//
//   loss( b, a )            W2^2( normalized image of view a, normalized data of view a )
//   grad_points( b, i, : )  d sum_a loss( b, a ) / d point i
//   grad_radii( b, i )      d sum_a loss( b, a ) / d radius i       ( MODE 2 only: at fixed mass )
//   grad_masses( b, i )     d sum_a loss( b, a ) / d mass i         ( MODE 2 only )
//
// THE GEOMETRY is a parameter ( `Geometry` ): what a view does to a point, `( s, scale )` -- where its centre falls on
// the detector, and the factor of its width there -- with their derivatives. `Parallel`: s = p . n_a, scale = 1. Other
// geometries ( a sample that moves during the acquisition, a fan or a cone beam: a magnification ) give the same three
// things; the profile, the transport and the gather do not change.
//
// THE BALLS: MODE = 0, one radius for all ( `radii( b, 0 )` ) and equal masses ( 1 / n ); 1, a radius and a mass each
// ( `radii( b, i )`, `masses( b, i )`: sized balls, the mass following the size ), fixed; 2, the same, with the
// derivatives of the loss with respect to them ( the caller chains them to its parameters ). The profile is that of `Projected1d.h`: a dome ( 1 - t^2 )^K ( K = 0: the half
// power, a disc ), G its cumulative. `params`: [ s_min, h, max_w, background, c, a_0 .. a_K ]; the image is lifted by
// `background` times its mean before the transport ( as `loss.Model.finish`, no blur ), the data are taken as given.
//
// THE TRANSPORT of a row: the image is uniform inside each cell, the data are diracs at the centres y_i of the cells. In
// 1D the plan is monotone; with T the map and phi the potential ( phi' = 2 ( x - T( x ) ) ),
//     W2^2 = sum of int ( x - y_i )^2 f( x ) dx over the pieces where T = y_i,
//     d W2^2 / d ( normalized mass of cell c ) = the mean of phi over the cell ( Phi_c ),
// one sweep over the cells, in double; then the normalization and the background by the chain rule.
// =====================================================================================

#include <loom/support/common_macros.h>
#include <loom/support/kernels/CpuQueue.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#if defined( __CUDACC__ )
#ifndef CCCL_DISABLE_CTK_COMPATIBILITY_CHECK
#define CCCL_DISABLE_CTK_COMPATIBILITY_CHECK    // ( see `ContinuousOtPlan1d.h` )
#endif
#include <cub/cub.cuh>
#define SDOT_P1F_HD __host__ __device__ __forceinline__
#else
#define SDOT_P1F_HD inline
#endif

namespace sdot {
namespace projected1d_fused {

/// a strided view ( byte strides ), readable on the host and on the card
template<class T,int N>
struct View {
    char *p = nullptr;
    SI    s[ N ] = {};
    SDOT_P1F_HD T &operator()( SI i ) const { return *reinterpret_cast<T *>( p + i * s[ 0 ] ); }
    SDOT_P1F_HD T &operator()( SI i, SI j ) const { return *reinterpret_cast<T *>( p + i * s[ 0 ] + j * s[ 1 ] ); }
    SDOT_P1F_HD T &operator()( SI i, SI j, SI k ) const { return *reinterpret_cast<T *>( p + i * s[ 0 ] + j * s[ 1 ] + k * s[ 2 ] ); }
};

template<class V>
auto view( const V &v ) {
    using T = std::remove_const_t<typename std::decay_t<V>::TF>;
    constexpr int N = std::decay_t<V>::ct_rank;
    View<T,N> res;
    res.p = reinterpret_cast<char *>( const_cast<T *>( v.data().raw ) );
    [&]<int... I>( std::integer_sequence<int,I...> ) {
        ( ( res.s[ I ] = SI( v._strides[ Ct<int,I>() ] ) ), ... );
    }( std::make_integer_sequence<int,N>() );
    return res;
}

constexpr int MAX_K = 8;

/// the profile and the grid
struct Profile {
    double s_min, h, ih, max_w, bg, c, a[ MAX_K + 1 ];
    float  cf, af[ MAX_K + 1 ];                               ///< the same, in float ( `PRECISION` )
    SI     M;
    int    K;

    /// G and f in the float `T` ( `double`, or `float` for the profile at `PRECISION` >= 1 )
    template<class T>
    SDOT_P1F_HD T Gt( T t ) const {
        if constexpr ( std::is_same_v<T,double> ) {
            return G( t );
        } else {
            if ( t <= T( -1 ) ) return T( 0 );
            if ( t >= T( 1 ) ) return T( 1 );
            if ( K == 0 )
                return T( 0.5 ) + cf / 2 * ( t * sqrtf( 1 - t * t ) + asinf( t ) );
            const T t2 = t * t;
            T s = T( 0.5 ), p = t;
            for ( int j = 0; j <= K; ++j ) {
                s += af[ j ] * p;
                p *= t2;
            }
            return s;
        }
    }
    template<class T>
    SDOT_P1F_HD T ft( T t ) const {
        if constexpr ( std::is_same_v<T,double> ) {
            return f( t );
        } else {
            const T v = 1 - t * t;
            if ( ! ( v > 0 ) )
                return T( 0 );
            if ( K == 0 )
                return cf * sqrtf( v );
            T r = cf;
            for ( int j = 0; j < K; ++j )
                r *= v;
            return r;
        }
    }

    /// the cumulative of the profile at t ( exactly 0 / 1 beyond the support )
    SDOT_P1F_HD double G( double t ) const {
        if ( t <= -1 ) return 0;
        if ( t >= 1 ) return 1;
        if ( K == 0 )
            return 0.5 + c / 2 * ( t * sqrt( 1 - t * t ) + asin( t ) );
        const double t2 = t * t;
        double s = 0.5, p = t;
        for ( int j = 0; j <= K; ++j ) {
            s += a[ j ] * p;
            p *= t2;
        }
        return s;
    }

    /// the profile at t
    SDOT_P1F_HD double f( double t ) const {
        const double v = 1 - t * t;
        if ( ! ( v > 0 ) )
            return 0;
        if ( K == 0 )
            return c * sqrt( v );
        double r = c;
        for ( int j = 0; j < K; ++j )
            r *= v;
        return r;
    }

    /// the cells a support [ s - w, s + w ] meets: the first one, their number ( clamped to the grid: what leaves it
    /// stays in the border cells, the two extreme edges being at -inf / +inf )
    SDOT_P1F_HD SI cells( double s, double w, SI &j0 ) const {
        const double u = ( s - s_min ) * ih, wc = w * ih;
        SI j1 = SI( floor( u + wc ) );
        j0 = SI( floor( u - wc ) );
        j0 = j0 < 0 ? 0 : ( j0 > M - 1 ? M - 1 : j0 );
        j1 = j1 < j0 ? j0 : ( j1 > M - 1 ? M - 1 : j1 );
        return j1 - j0 + 1;
    }

    /// the parameter of edge e for a ball at s ( `iw`: 1 / its half-width )
    SDOT_P1F_HD double edge_t( SI e, double s, double iw ) const {
        return e == 0 ? -2.0 : ( e == M ? 2.0 : ( s_min + double( e ) * h - s ) * iw );
    }
};

template<class VP>
SDOT_P1F_HD Profile read_profile( const VP &params, SI M, int K ) {
    Profile pr;
    pr.s_min = params( 0 ); pr.h = params( 1 ); pr.max_w = params( 2 ); pr.bg = params( 3 ); pr.c = params( 4 );
    for ( int j = 0; j <= MAX_K; ++j )
        pr.a[ j ] = j <= K ? params( 5 + j ) : 0.0;
    pr.ih = 1 / pr.h;
    pr.cf = float( pr.c );
    for ( int j = 0; j <= MAX_K; ++j )
        pr.af[ j ] = float( pr.a[ j ] );
    pr.M = M;
    pr.K = K;
    return pr;
}

// ── the geometries ────────────────────────────────────────────────────────────

/// PARALLEL beams: view a sees p at s = p . n_a + o_a, at its own width. The offset o_a, a third column of `normals`
/// when there is one, is a detector that is not where it is assumed: an axis of rotation off its centre ( the same o_a
/// for every view ), or a sample that moves during the acquisition by a translation T_a ( o_a = T_a . n_a )
struct Parallel {
    View<double,2> normals;                                   ///< [ A, 2 ] or [ A, 3 ]: the detector axis of each view, and its offset
    bool           offsets = false;                           ///< `normals` has the third column

    /// `( s, scale )` of the point p in view a, and their derivatives with respect to p
    SDOT_P1F_HD void project( SI a, double px, double py, double &s, double &scale, double ds[ 2 ], double dscale[ 2 ] ) const {
        const double nx = normals( a, 0 ), ny = normals( a, 1 );
        s = px * nx + py * ny + ( offsets ? normals( a, 2 ) : 0.0 );
        scale = 1;
        ds[ 0 ] = nx; ds[ 1 ] = ny;
        dscale[ 0 ] = 0; dscale[ 1 ] = 0;
    }
};

// ── one ball, one view ────────────────────────────────────────────────────────

/// PRECISION P ( as `Projected1d.h` ): 0, everything in double; 1, the PROFILE in float ( the parameters t of the
/// edges, from the offset of the first one in double, by steps of h / w, and G, f of them ); 2, the SUMS too ( along a
/// window: the differences of g taken in double, then in float; over the views ). The projection, the window and the
/// cells always in double. ( `Projected1d.h`'s level 3, the projection in float too, is not offered here )
template<int P>
struct Prec {
    using T = std::conditional_t<( P >= 1 ),float,double>;   ///< the profile
    using A = std::conditional_t<( P >= 2 ),float,double>;   ///< the sums
};

/// the masses of a ball at s, of half-width w ( `iw` = 1 / w ), added to the row by `add( cell, mass )`
template<int P,class Add>
SDOT_P1F_HD void deposit_ball( const Profile &pr, Add &&add, double s, double w, double iw, double mass ) {
    using T = typename Prec<P>::T;
    using A = typename Prec<P>::A;
    SI j0;
    const SI n = pr.cells( s, w, j0 );
    const T t0 = T( ( pr.s_min + double( j0 ) * pr.h - s ) * iw ), dt = T( pr.h * iw );
    T G_prev = j0 == 0 ? T( 0 ) : pr.Gt<T>( t0 );
    for ( SI l = 0; l < n; ++l ) {
        const T G_next = j0 + l + 1 == pr.M ? T( 1 ) : pr.Gt<T>( t0 + T( l + 1 ) * dt );
        const double m = double( A( G_next - G_prev ) * A( mass ) );
        G_prev = G_next;
        if ( m != 0 )
            add( j0 + l, m );
    }
}

/// over the edges of the window of a ball at s, with g the derivative of the loss with respect to the cell masses
/// ( `g( c )`, c = 0 .. M - 1, in double ): ds = sum_e f( t_e ) dg_e and dw = sum_e t_e f( t_e ) dg_e ( dg_e = g_e -
/// g_e-1, 0 on the two end edges ), what the derivatives with respect to s and w of sum_l g_l m_l are made of; with
/// MASS, dm = sum_l g_l x the share of cell l, summed BY PARTS ( g_last G_n - g_first G_0 - sum_e G_e dg_e ), in double
/// ( the normalization of the masses takes a mean off it: its errors count 1e4 times more ), G as the deposit took it
template<int P,bool MASS,class Gr,class A>
SDOT_P1F_HD void gather_ball( const Profile &pr, const Gr &g, double s, double w, double iw, A &ds, A &dw, double &dm ) {
    using T = typename Prec<P>::T;
    SI j0;
    const SI n = pr.cells( s, w, j0 );
    const T t0 = T( ( pr.s_min + double( j0 ) * pr.h - s ) * iw ), dt = T( pr.h * iw );
    ds = 0;
    dw = 0;
    double sum_Gdg = 0;
    for ( SI l = 0; l <= n; ++l ) {
        const SI e = j0 + l;
        if ( e == 0 || e == pr.M )
            continue;
        const T t = t0 + T( l ) * dt;
        const double dd = g( e ) - g( e - 1 );
        // dm: EVERY inner edge, with the G the deposit took there ( a t rounded onto the support's end in float must not
        // drop a term: G is 1 or 0 there, not its derivative )
        if ( MASS && l > 0 && l < n )
            sum_Gdg += double( pr.Gt<T>( t ) ) * dd;
        if ( ! ( t > T( -1 ) && t < T( 1 ) ) )
            continue;
        const A d = A( dd );
        const T fv = pr.ft<T>( t );
        ds += d * A( fv );
        dw += d * A( t * fv );
    }
    if ( MASS ) {                                              // ( the G of the two ends as the deposit took them )
        const double G0 = j0 == 0 ? 0.0 : double( pr.Gt<T>( t0 ) );
        const double Gn = j0 + n == pr.M ? 1.0 : double( pr.Gt<T>( t0 + T( n ) * dt ) );
        dm = g( j0 + n - 1 ) * Gn - g( j0 ) * G0 - sum_Gdg;
    } else {
        dm = 0;
    }
}

// ── one row: the transport ────────────────────────────────────────────────────

/// `row [ M ]` holds the deposit of the view; `nu( i )` the data. Returns W2^2 between the two, normalized, the image
/// lifted by `bg` times its mean, and leaves in `row` the derivative of W2^2 with respect to the deposit
template<class Row,class Nu>
SDOT_P1F_HD double transport_row( const Profile &pr, Row &&row, const Nu &nu ) {
    const SI M = pr.M;
    const double h = pr.h;
    double S0 = 0, Sn = 0;
    for ( SI c = 0; c < M; ++c ) {
        S0 += row( c );
        Sn += nu( c );
    }
    const double lift = pr.bg * S0 / double( M ), S = S0 * ( 1 + pr.bg ), iS = 1 / S, iSn = 1 / Sn;

    // the sweep: the potential phi ( 0 at the start of the grid ), its mean over each cell into row( c )
    double loss = 0, phi = 0, F = 0, Cn = nu( 0 ) * iSn, sum_Phi_m = 0;
    SI k = 0;
    for ( SI c = 0; c < M; ++c ) {
        const double m = ( row( c ) + lift ) * iS, f = m / h, x1 = double( c + 1 ) * h;
        double x = double( c ) * h, int_phi = 0;
        if ( ! ( m > 0 ) )
            while ( k < M - 1 && Cn <= F ) { ++k; Cn += nu( k ) * iSn; }
        while ( true ) {
            double xe = x1;
            const bool cut = m > 0 && k < M - 1 && Cn < F + m;
            if ( cut )
                xe = double( c ) * h + ( Cn - F ) / f;
            xe = xe < x ? x : ( xe > x1 ? x1 : xe );
            const double y = ( double( k ) + 0.5 ) * h, a = x - y, b = xe - y;
            const double cube = ( b * b * b - a * a * a ) / 3;
            loss += f * cube;
            int_phi += ( phi - a * a ) * ( xe - x ) + cube;
            phi += b * b - a * a;
            x = xe;
            if ( ! cut )
                break;
            ++k;
            Cn += nu( k ) * iSn;
        }
        F += m;
        const double Phi = int_phi / h;
        row( c ) = Phi;
        sum_Phi_m += Phi * m;
    }

    // d W2^2 / d deposit: the normalization ( by S ), then the background ( lift = bg S0 / M )
    double sum_g = 0;
    for ( SI c = 0; c < M; ++c ) {
        const double g = ( row( c ) - sum_Phi_m ) * iS;
        row( c ) = g;
        sum_g += g;
    }
    const double extra = pr.bg / double( M ) * sum_g;
    for ( SI c = 0; c < M; ++c )
        row( c ) += extra;
    return loss;
}

// ── one ball over the views of a tile: what it gathers ────────────────────────

/// MODE 0: one radius ( `R( b, 0 )` ), masses 1 / n; 1: a radius and a mass each ( `R( b, i )`, `Ms( b, i )` ), fixed;
/// 2: the same, with the derivatives with respect to them
template<int MODE>
struct Ball {
    double px, py, r, rc, mass;
    template<class VP,class VR,class VM>
    SDOT_P1F_HD Ball( const Profile &pr, const VP &P, const VR &R, const VM &Ms, SI b, SI i, SI N ) {
        px = P( b, i, 0 ); py = P( b, i, 1 );
        r = MODE == 0 ? R( b, 0 ) : R( b, i );
        rc = r < pr.max_w ? r : pr.max_w;
        mass = MODE == 0 ? 1.0 / double( N ) : Ms( b, i );
    }
};

/// adds to `o [ 3 ]` ( d/dx, d/dy, d/dr ) and `om` ( d/dmass ) what the row `g` of view a gives the ball ( `O`: the float
/// of the sums over the views )
template<int P,int MODE,class Geo,class Gr,class O>
SDOT_P1F_HD void gather_view( const Profile &pr, const Geo &geo, SI a, const Ball<MODE> &bl, const Gr &g, O *o, double &om ) {
    using A = typename Prec<P>::A;
    double s, scale, ds[ 2 ], dsc[ 2 ];
    geo.project( a, bl.px, bl.py, s, scale, ds, dsc );
    const double w = bl.rc * scale, iw = 1 / w;
    A gs, gw;
    double gm;
    gather_ball<P,MODE == 2>( pr, g, s, w, iw, gs, gw, gm );
    const A sc = A( bl.mass * iw ), dLds = gs * sc, dLdw = gw * sc;       // ( d/ds of the masses of the cells: - f / w )
    o[ 0 ] += O( dLds * A( ds[ 0 ] ) + dLdw * A( bl.rc * dsc[ 0 ] ) );
    o[ 1 ] += O( dLds * A( ds[ 1 ] ) + dLdw * A( bl.rc * dsc[ 1 ] ) );
    o[ 2 ] += O( dLdw * A( scale ) );
    om += gm;                                                 // ( in double: the normalization of the masses takes a mean off )
}

// ── CPU ───────────────────────────────────────────────────────────────────────
//
// points [ B, n, 2 ], radii [ B, n ] ( or [ B, 1 ] ), masses [ B, n ] ( MODE 0: unused ), data [ B, A, M ],
// loss [ B, A ], grad_points [ B, n, 2 ], grad_radii and grad_masses [ B, n ] ( MODE 2 ). The rows split between the
// threads, each with its own row and its own gradients, added at the end.

template<int K,int MODE,int P = 0,int BLOCK = 256,int TILE = 0,int DEBUG = 0>
void loss_balls( const CpuQueue &queue, const auto &points, const auto &radii, const auto &masses, const auto &normals, const auto &params,
                 const auto &data, auto &&loss, auto &&grad_points, auto &&grad_radii, auto &&grad_masses, auto && /* rows: the card's */ ) {
    const auto Pt = view( points );
    const auto R = view( radii );
    const auto Ms = view( masses );
    const auto D = view( data );
    const auto L = view( loss );
    const auto GP = view( grad_points );
    const auto GR = view( grad_radii );
    const auto GM = view( grad_masses );
    const SI B = points.shape( 0 ), N = points.shape( 1 ), A = normals.shape( 0 ), M = data.shape( 2 );
    const Profile pr = read_profile( view( params ), M, K );
    const Parallel geo{ view( normals ), normals.shape( 1 ) > 2 };
    const SI rows = B * A;
    const int nt = int( std::min<SI>( std::max( queue.nb_workers(), 1 ), std::max<SI>( rows, 1 ) ) );
    std::vector<std::vector<double>> acc( nt, std::vector<double>( size_t( B * N * 4 ), 0.0 ) );
    queue.run_threads( nt, [&]( int th ) {
        std::vector<double> row( static_cast<size_t>( M ), 0.0 );
        auto &g = acc[ th ];
        for ( SI r = rows * th / nt; r < rows * ( th + 1 ) / nt; ++r ) {
            const SI b = r / A, a = r % A;
            std::fill( row.begin(), row.end(), 0.0 );
            for ( SI i = 0; i < N; ++i ) {
                const Ball<MODE> bl( pr, Pt, R, Ms, b, i, N );
                double s, scale, ds[ 2 ], dsc[ 2 ];
                geo.project( a, bl.px, bl.py, s, scale, ds, dsc );
                const double w = bl.rc * scale;
                deposit_ball<P>( pr, [&]( SI j, double m ) { row[ j ] += m; }, s, w, 1 / w, bl.mass );
            }
            L( b, a ) = transport_row( pr, [&]( SI j ) -> double & { return row[ j ]; }, [&]( SI j ) { return double( D( b, a, j ) ); } );
            for ( SI i = 0; i < N; ++i ) {
                double *o = &g[ size_t( 4 * ( b * N + i ) ) ];
                gather_view<P>( pr, geo, a, Ball<MODE>( pr, Pt, R, Ms, b, i, N ), [&]( SI e ) { return row[ e ]; }, o, o[ 3 ] );
            }
        }
    } );
    for ( SI q = 0; q < B * N; ++q ) {
        double o[ 4 ] = { 0, 0, 0, 0 };
        for ( auto &g : acc )
            for ( int c = 0; c < 4; ++c )
                o[ c ] += g[ size_t( 4 * q + c ) ];
        const SI b = q / N, i = q % N;
        GP( b, i, 0 ) = o[ 0 ];
        GP( b, i, 1 ) = o[ 1 ];
        if constexpr ( MODE == 2 ) {
            GR( b, i ) = R( b, i ) < pr.max_w ? o[ 2 ] : 0.0;
            GM( b, i ) = o[ 3 ];
        }
    }
}

/// the room left to a ball: brought back inside the centred ball of radius `limit - r`
SDOT_P1F_HD void keep_inside( double limit, double r, double &px, double &py ) {
    const double room = limit - r > 0 ? limit - r : 0.0, d = sqrt( px * px + py * py );
    if ( d > room ) { const double f = room / d; px *= f; py *= f; }
}

// ── ORDERED SUBSETS: whole passes in one call ( CPU ) ─────────────────────────
//
// Balls moved by ordered subsets of views: for each subset ( the views `order( s, : )` ), the loss of those views, then
// each ball moved by - step / mass times its gradient ( the Newton step of a dirac of that mass: the hessian of the
// transport is about 2 m sum_v n n^T ) and brought back where it stays inside the centred ball of radius `limit`
// ( `opts`: [ step, limit, passes ] ), the next subset seeing the moved balls. MODE 0: one radius ( `radii( 0, 0 )` ),
// masses 1 / n; 1: a radius and a mass each ( `radii( 0, i )`, `masses( 0, i )`, normalized, kept ). `points [ 1, n, 2 ]`
// the start, `out [ 1, n, 2 ]` the end, `loss [ passes x S ]` the loss of each subset when it was taken ( the mean over its views ). Three launches
// of the pool per subset: the deposit ( the balls split between the threads, a row each per view ), the transport ( a
// row a thread ), the gather with the move ( the balls split again: each its own gradient, no sum between threads ).
// `pad`: the detector extended by that many cells on each side ( `params` give its first edge ), the data its WINDOW
// ( `data [ 1, V, W ]` ): the deposit on the whole detector, the transport on the window only ( each view normalized
// there: a ball out of the window in a view is free in it ), the derivative 0 beyond, and times the mass of the window
// ( lifted ): the gradient of a view grows as 1 / that mass, the step of a dirac of mass m must not ( it overshoots
// else: the cloud is torn ).

template<int K,int P = 0,int MODE = 0>
void pass_balls( const CpuQueue &queue, const auto &points, const auto &radii, const auto &masses, const auto &normals, const auto &params,
                 const auto &data, const auto &order, const auto &opts, auto &&out, auto &&loss, SI pad = 0 ) {
    const auto Pt = view( points );
    const auto R = view( radii );
    const auto Ms = view( masses );
    const auto D = view( data );
    const auto O = view( order );
    const auto OP = view( opts );
    const auto X = view( out );
    const auto L = view( loss );
    const SI N = points.shape( 1 ), W = data.shape( 2 ), M = W + 2 * pad, S = order.shape( 0 ), VS = order.shape( 1 );
    const Profile pr = read_profile( view( params ), M, K );
    Profile prw = pr;                                         // ( the window, for the transport )
    prw.M = W;
    const Parallel geo{ view( normals ), normals.shape( 1 ) > 2 };
    const double step = OP( 0 ), limit = OP( 1 );
    const SI passes = SI( OP( 2 ) );
    // ( 4 slices of balls per worker: the pool steals, so that slower cores -- a Mac's efficiency cores -- are not waited for )
    const int nt = int( std::max<SI>( 1, std::min<SI>( 4 * SI( queue.nb_workers() ), ( N + 255 ) / 256 ) ) );
    auto radius = [&]( SI i ) { return MODE == 0 ? double( R( 0, 0 ) ) : double( R( 0, i ) ); };
    auto mass = [&]( SI i ) { return MODE == 0 ? 1.0 / double( N ) : double( Ms( 0, i ) ); };
    auto inside = [&]( SI i, double &px, double &py ) {
        const double room = std::max( limit - radius( i ), 0.0 ), d = std::sqrt( px * px + py * py );
        if ( d > room ) { const double f = room / d; px *= f; py *= f; }
    };

    std::vector<double> x( size_t( 2 * N ) );
    for ( SI i = 0; i < N; ++i ) {
        double px = Pt( 0, i, 0 ), py = Pt( 0, i, 1 );
        inside( i, px, py );
        x[ 2 * i ] = px; x[ 2 * i + 1 ] = py;
    }
    auto ball = [&]( SI i ) {
        return Ball<MODE>( pr, [&]( SI, SI q, int c ) { return x[ 2 * q + c ]; }, [&]( SI, SI q ) { return radius( q ); },
                           [&]( SI, SI q ) { return mass( q ); }, 0, i, N );
    };
    std::vector<double> part( size_t( nt ) * VS * M ), rows( size_t( VS ) * M );
    std::vector<SI> views( VS );
    std::vector<double> vloss( static_cast<size_t>( VS ) );
    for ( SI pass = 0; pass < passes; ++pass ) {
        for ( SI s = 0; s < S; ++s ) {
            for ( SI j = 0; j < VS; ++j )
                views[ j ] = SI( O( s, j ) );
            // the deposit
            queue.run_threads( nt, [&]( int th ) {
                double *pt = &part[ size_t( th ) * VS * M ];
                std::fill( pt, pt + VS * M, 0.0 );
                for ( SI i = N * th / nt; i < N * ( th + 1 ) / nt; ++i ) {
                    const Ball<MODE> bl = ball( i );
                    for ( SI j = 0; j < VS; ++j ) {
                        double sp, scale, ds[ 2 ], dsc[ 2 ];
                        geo.project( views[ j ], bl.px, bl.py, sp, scale, ds, dsc );
                        const double w = bl.rc * scale;
                        double *row = pt + j * M;
                        deposit_ball<P>( pr, [&]( SI c, double m ) { row[ c ] += m; }, sp, w, 1 / w, bl.mass );
                    }
                }
            } );
            // the transport, a row a thread
            queue.run_threads( int( VS ), [&]( int j ) {
                double *row = &rows[ size_t( j ) * M ];
                for ( SI c = 0; c < M; ++c ) {
                    double v = 0;
                    for ( int th = 0; th < nt; ++th )
                        v += part[ ( size_t( th ) * VS + j ) * M + c ];
                    row[ c ] = v;
                }
                double Sw = 0;
                for ( SI c = 0; c < W; ++c )
                    Sw += row[ pad + c ];
                vloss[ j ] = transport_row( prw, [&]( SI c ) -> double & { return row[ pad + c ]; }, [&]( SI c ) { return double( D( 0, views[ j ], c ) ); } );
                if ( pad ) {
                    for ( SI c = 0; c < W; ++c )
                        row[ pad + c ] *= Sw * ( 1 + pr.bg );
                    for ( SI c = 0; c < pad; ++c )
                        row[ c ] = row[ M - 1 - c ] = 0;
                }
            } );
            double e = 0;
            for ( SI j = 0; j < VS; ++j )
                e += vloss[ j ];
            L( pass * S + s ) = e / double( VS );
            // the gather, the move, the projection
            queue.run_threads( nt, [&]( int th ) {
                for ( SI i = N * th / nt; i < N * ( th + 1 ) / nt; ++i ) {
                    const Ball<MODE> bl = ball( i );
                    double o[ 3 ] = { 0, 0, 0 }, om = 0;
                    for ( SI j = 0; j < VS; ++j ) {
                        const double *row = &rows[ size_t( j ) * M ];
                        gather_view<P>( pr, geo, views[ j ], bl, [&]( SI e ) { return row[ e ]; }, o, om );
                    }
                    const double f = step / bl.mass;
                    double px = x[ 2 * i ] - f * o[ 0 ], py = x[ 2 * i + 1 ] - f * o[ 1 ];
                    inside( i, px, py );
                    x[ 2 * i ] = px; x[ 2 * i + 1 ] = py;
                }
            } );
        }
    }
    for ( SI i = 0; i < N; ++i ) {
        X( 0, i, 0 ) = x[ 2 * i ];
        X( 0, i, 1 ) = x[ 2 * i + 1 ];
    }
}

// ── ORDERED SUBSETS OF DIRACS: whole passes in one call ( CPU ) ───────────────
//
// n diracs of mass 1 / n against the profiles: in view v, the dirac of RANK k ( its projection the k-th smallest ) goes
// to `targets( v, k )`, the barycentre of the k-th slice of mass 1 / n of the profile. For each subset of views
// ( `order( s, : )` ), the exact Newton step of the piece ( 2 / |S| sum_v n_v ( target - n_v . x ) ), the next subset
// seeing the moved diracs. `opts`: [ passes, relax ] ( relax: the fraction of the step, 1 by default ). `points [ 1, n, 2 ]` the start, `out [ 1, n, 2 ]` the end, `loss
// [ passes x S ]` the moving part of W2^2 of each subset when it was taken ( mean over its views ). Two launches of the
// pool per subset: the sorts ( a view a thread; each view keeps its order from its last visit, so that a sort of keys
// nearly in order is nearly a pass ), then the steps ( the diracs split between the threads ).

template<class Key>
void sort_nearly_sorted( std::vector<Key> &v ) {
    // insertion sort while it stays cheap, else the full sort
    SI moves = 0;
    const SI n = SI( v.size() ), budget = 8 * n;
    for ( SI i = 1; i < n; ++i ) {
        Key k = v[ i ];
        SI j = i - 1;
        while ( j >= 0 && k.first < v[ j ].first ) {
            v[ j + 1 ] = v[ j ];
            --j;
            if ( ++moves > budget ) {
                v[ j + 1 ] = k;
                std::sort( v.begin(), v.end(), []( const Key &a, const Key &b ) { return a.first < b.first; } );
                return;
            }
        }
        v[ j + 1 ] = k;
    }
}

void pass_diracs( const CpuQueue &queue, const auto &points, const auto &normals, const auto &targets, const auto &order, const auto &opts,
                  auto &&out, auto &&loss ) {
    const auto Pt = view( points );
    const auto NV = view( normals );
    const auto B = view( targets );
    const auto O = view( order );
    const auto OP = view( opts );
    const auto X = view( out );
    const auto L = view( loss );
    const SI N = points.shape( 1 ), V = normals.shape( 0 ), S = order.shape( 0 ), VS = order.shape( 1 ), passes = SI( OP( 0 ) );
    const double relax = opts.shape( 0 ) > 1 ? OP( 1 ) : 1.0;     // the fraction of the Newton step
    const int nt = int( std::max<SI>( 1, std::min<SI>( 4 * SI( queue.nb_workers() ), ( N + 1023 ) / 1024 ) ) );

    using Key = std::pair<double,int>;
    std::vector<double> x( size_t( 2 * N ) ), tgt( size_t( VS ) * N );
    for ( SI i = 0; i < N; ++i ) {
        x[ 2 * i ] = Pt( 0, i, 0 );
        x[ 2 * i + 1 ] = Pt( 0, i, 1 );
    }
    std::vector<std::vector<int>> perm( static_cast<size_t>( V ) );          // the order of each view at its last visit
    std::vector<std::vector<Key>> keys( static_cast<size_t>( VS ) );
    std::vector<SI> views( VS );
    std::vector<double> err( static_cast<size_t>( VS ) );
    for ( SI pass = 0; pass < passes; ++pass ) {
        for ( SI s = 0; s < S; ++s ) {
            for ( SI j = 0; j < VS; ++j )
                views[ j ] = SI( O( s, j ) );
            queue.run_threads( int( VS ), [&]( int j ) {
                const SI v = views[ j ];
                const double nx = NV( v, 0 ), ny = NV( v, 1 );
                auto &k = keys[ j ];
                auto &p = perm[ v ];
                k.resize( size_t( N ) );
                if ( p.empty() ) {
                    for ( SI i = 0; i < N; ++i )
                        k[ i ] = { x[ 2 * i ] * nx + x[ 2 * i + 1 ] * ny, int( i ) };
                    std::sort( k.begin(), k.end(), []( const Key &a, const Key &b ) { return a.first < b.first; } );
                    p.resize( size_t( N ) );
                } else {
                    for ( SI r = 0; r < N; ++r ) {
                        const SI i = p[ r ];
                        k[ r ] = { x[ 2 * i ] * nx + x[ 2 * i + 1 ] * ny, int( i ) };
                    }
                    sort_nearly_sorted( k );
                }
                double e = 0;
                double *t = &tgt[ size_t( j ) * N ];
                for ( SI r = 0; r < N; ++r ) {
                    p[ r ] = k[ r ].second;
                    const double d = B( v, r ) - k[ r ].first;
                    t[ k[ r ].second ] = d;                      // ( the target less the projection )
                    e += d * d;
                }
                err[ j ] = e;
            } );
            double e = 0;
            for ( SI j = 0; j < VS; ++j )
                e += err[ j ];
            L( pass * S + s ) = e / double( VS * N );
            const double f = relax * 2.0 / double( VS );
            queue.run_threads( nt, [&]( int th ) {
                for ( SI i = N * th / nt; i < N * ( th + 1 ) / nt; ++i ) {
                    double dx = 0, dy = 0;
                    for ( SI j = 0; j < VS; ++j ) {
                        const double r = tgt[ size_t( j ) * N + i ];
                        dx += r * NV( views[ j ], 0 );
                        dy += r * NV( views[ j ], 1 );
                    }
                    x[ 2 * i ] += f * dx;
                    x[ 2 * i + 1 ] += f * dy;
                }
            } );
        }
    }
    for ( SI i = 0; i < N; ++i ) {
        X( 0, i, 0 ) = x[ 2 * i ];
        X( 0, i, 1 ) = x[ 2 * i + 1 ];
    }
}

// ── DIRACS ON A WINDOW ( an object bigger than the field ) ────────────────────
//
// The same passes when the data of a view is its WINDOW [ e0, e0 + W h ] only, normalized there ( as the loss of the
// balls with `pad` ): in view v, the diracs whose projection falls in the window are a range of ranks [ lo, hi ), and
// the one of rank lo + k goes to the barycentre of the k-th slice of mass 1 / ( hi - lo ) of the window's profile; the
// others are free in that view ( no step from it ). The targets come from `cumul [ V, W + 1, 2 ]`: per view, at each
// edge, the mass ( normalized: 0 to 1 ) and the first moment of the profile before it. `opts`: [ passes, relax, e0, h,
// limit ], each dirac brought back inside the centred ball of radius `limit` after each step.

/// the first moment of the window's profile below its quantile c ( `F`, `G`: the cumulated mass and moment at the
/// W + 1 edges, the profile constant in each cell )
template<class Cu>
SDOT_P1F_HD double window_moment( const Cu &cumul, SI v, SI W, double e0, double h, double c ) {
    SI lo = 0, hi = W - 1;                                     // the last cell j with F_j <= c
    while ( lo < hi ) {
        const SI mid = ( lo + hi + 1 ) / 2;
        if ( double( cumul( v, mid, 0 ) ) <= c ) lo = mid; else hi = mid - 1;
    }
    const double Fj = cumul( v, lo, 0 ), f = ( double( cumul( v, lo + 1, 0 ) ) - Fj ) / h, ej = e0 + double( lo ) * h;
    double q = f > 0 ? ej + ( c - Fj ) / f : ej;
    q = q < ej ? ej : ( q > ej + h ? ej + h : q );
    return double( cumul( v, lo, 1 ) ) + f * ( q * q - ej * ej ) / 2;
}

/// the target of the dirac of rank r in a view whose window holds the ranks [ lo, hi ), less its projection p ( 0 out of it )
template<class Cu>
SDOT_P1F_HD double window_target( const Cu &cumul, SI v, SI W, double e0, double h, SI r, SI lo, SI hi, double p ) {
    if ( r < lo || r >= hi )
        return 0;
    const double k = double( hi - lo ), c0 = double( r - lo ) / k, c1 = double( r - lo + 1 ) / k;
    return ( window_moment( cumul, v, W, e0, h, c1 ) - window_moment( cumul, v, W, e0, h, c0 ) ) * k - p;
}

void pass_diracs_window( const CpuQueue &queue, const auto &points, const auto &normals, const auto &cumul, const auto &order, const auto &opts,
                         auto &&out, auto &&loss ) {
    const auto Pt = view( points );
    const auto NV = view( normals );
    const auto Cu = view( cumul );
    const auto O = view( order );
    const auto OP = view( opts );
    const auto X = view( out );
    const auto L = view( loss );
    const SI N = points.shape( 1 ), V = normals.shape( 0 ), W = cumul.shape( 1 ) - 1, S = order.shape( 0 ), VS = order.shape( 1 ), passes = SI( OP( 0 ) );
    const double relax = OP( 1 ), e0 = OP( 2 ), h = OP( 3 ), limit = OP( 4 ), e1 = e0 + double( W ) * h;
    const int nt = int( std::max<SI>( 1, std::min<SI>( 4 * SI( queue.nb_workers() ), ( N + 1023 ) / 1024 ) ) );

    using Key = std::pair<double,int>;
    std::vector<double> x( size_t( 2 * N ) ), tgt( size_t( VS ) * N );
    for ( SI i = 0; i < N; ++i ) {
        double px = Pt( 0, i, 0 ), py = Pt( 0, i, 1 );
        keep_inside( limit, 0.0, px, py );
        x[ 2 * i ] = px;
        x[ 2 * i + 1 ] = py;
    }
    std::vector<std::vector<int>> perm( static_cast<size_t>( V ) );
    std::vector<std::vector<Key>> keys( static_cast<size_t>( VS ) );
    std::vector<SI> views( VS );
    std::vector<double> err( static_cast<size_t>( VS ) );
    for ( SI pass = 0; pass < passes; ++pass ) {
        for ( SI s = 0; s < S; ++s ) {
            for ( SI j = 0; j < VS; ++j )
                views[ j ] = SI( O( s, j ) );
            queue.run_threads( int( VS ), [&]( int j ) {
                const SI v = views[ j ];
                const double nx = NV( v, 0 ), ny = NV( v, 1 );
                auto &k = keys[ j ];
                auto &p = perm[ v ];
                k.resize( size_t( N ) );
                if ( p.empty() ) {
                    for ( SI i = 0; i < N; ++i )
                        k[ i ] = { x[ 2 * i ] * nx + x[ 2 * i + 1 ] * ny, int( i ) };
                    std::sort( k.begin(), k.end(), []( const Key &a, const Key &b ) { return a.first < b.first; } );
                    p.resize( size_t( N ) );
                } else {
                    for ( SI r = 0; r < N; ++r ) {
                        const SI i = p[ r ];
                        k[ r ] = { x[ 2 * i ] * nx + x[ 2 * i + 1 ] * ny, int( i ) };
                    }
                    sort_nearly_sorted( k );
                }
                const SI lo = SI( std::lower_bound( k.begin(), k.end(), e0, []( const Key &a, double b ) { return a.first < b; } ) - k.begin() );
                const SI hi = SI( std::upper_bound( k.begin(), k.end(), e1, []( double b, const Key &a ) { return b < a.first; } ) - k.begin() );
                double e = 0;
                double *t = &tgt[ size_t( j ) * N ];
                for ( SI r = 0; r < N; ++r ) {
                    p[ r ] = k[ r ].second;
                    const double d = window_target( Cu, v, W, e0, h, r, lo, hi, k[ r ].first );
                    t[ k[ r ].second ] = d;
                    e += d * d;
                }
                err[ j ] = e;
            } );
            double e = 0;
            for ( SI j = 0; j < VS; ++j )
                e += err[ j ];
            L( pass * S + s ) = e / double( VS * N );
            const double f = relax * 2.0 / double( VS );
            queue.run_threads( nt, [&]( int th ) {
                for ( SI i = N * th / nt; i < N * ( th + 1 ) / nt; ++i ) {
                    double dx = 0, dy = 0;
                    for ( SI j = 0; j < VS; ++j ) {
                        const double r = tgt[ size_t( j ) * N + i ];
                        dx += r * NV( views[ j ], 0 );
                        dy += r * NV( views[ j ], 1 );
                    }
                    double px = x[ 2 * i ] + f * dx, py = x[ 2 * i + 1 ] + f * dy;
                    keep_inside( limit, 0.0, px, py );
                    x[ 2 * i ] = px;
                    x[ 2 * i + 1 ] = py;
                }
            } );
        }
    }
    for ( SI i = 0; i < N; ++i ) {
        X( 0, i, 0 ) = x[ 2 * i ];
        X( 0, i, 1 ) = x[ 2 * i + 1 ];
    }
}

// ── FIELDS: what the views ask of each ball ( to colour the shapes with; `otrec.loss.fields` ) ──────────────────────
//
// For each ball, over the views: sum delta n ( `fb [ B, n, 2 ]` ), sum delta^2 ( `fs [ B, n, 0 ]` ), sum of what the data
// see under it against what the balls put there ( `fs [ B, n, 1 ]` ), and the number of views where that is under 0.25
// ( `fs [ B, n, 2 ]` ). delta = - ( d loss / d u ) S / ( 2 m ): the move the view asks of the ball along its axis ( S
// the mass of the lifted image of the view ). In double. The rows: the derivative g ( `H` ), the image before the
// transport ( `I` ), and per row S0, Sn ( the masses of the image and of the data, `RS` ).

/// the sums of one ball over one view ( the row a: g, image, data, and its masses S0, Sn )
template<int MODE,class Geo,class Gr,class Im,class Da>
SDOT_P1F_HD void fields_view( const Profile &pr, const Geo &geo, SI a, const Ball<MODE> &bl, const Gr &g, const Im &img, const Da &dat, double S0, double Sn,
                              double *fb, double *fs ) {
    double s, scale, ds[ 2 ], dsc[ 2 ];
    geo.project( a, bl.px, bl.py, s, scale, ds, dsc );
    const double w = bl.rc * scale, iw = 1 / w, S = S0 * ( 1 + pr.bg ), lift = pr.bg * S0 / double( pr.M );
    double gs, gw, gm;
    gather_ball<0,false>( pr, g, s, w, iw, gs, gw, gm );
    const double delta = - gs * iw * S / 2;
    fb[ 0 ] += delta * ds[ 0 ];
    fb[ 1 ] += delta * ds[ 1 ];
    fs[ 0 ] += delta * delta;
    SI j0;
    const SI n = pr.cells( s, w, j0 );
    double G_prev = pr.G( pr.edge_t( j0, s, iw ) ), seen = 0;
    for ( SI l = 0; l < n; ++l ) {
        const double G_next = pr.G( pr.edge_t( j0 + l + 1, s, iw ) );
        seen += ( G_next - G_prev ) * ( dat( j0 + l ) / Sn ) / ( ( img( j0 + l ) + lift ) / S );
        G_prev = G_next;
    }
    fs[ 1 ] += seen;
    fs[ 2 ] += seen < 0.25 ? 1.0 : 0.0;
}

template<int K,int MODE>
void fields_balls( const CpuQueue &queue, const auto &points, const auto &radii, const auto &masses, const auto &normals, const auto &params,
                   const auto &data, auto &&fb, auto &&fs, auto && /* rows: the card's */, auto && /* image */, auto && /* row sums */ ) {
    const auto Pt = view( points );
    const auto R = view( radii );
    const auto Ms = view( masses );
    const auto D = view( data );
    const auto FB = view( fb );
    const auto FS = view( fs );
    const SI B = points.shape( 0 ), N = points.shape( 1 ), A = normals.shape( 0 ), M = data.shape( 2 );
    const Profile pr = read_profile( view( params ), M, K );
    const Parallel geo{ view( normals ), normals.shape( 1 ) > 2 };
    const SI rows = B * A;
    const int nt = int( std::min<SI>( std::max( queue.nb_workers(), 1 ), std::max<SI>( rows, 1 ) ) );
    std::vector<std::vector<double>> acc( nt, std::vector<double>( size_t( B * N * 5 ), 0.0 ) );
    queue.run_threads( nt, [&]( int th ) {
        std::vector<double> row( static_cast<size_t>( M ), 0.0 ), img( static_cast<size_t>( M ), 0.0 );
        auto &o = acc[ th ];
        for ( SI r = rows * th / nt; r < rows * ( th + 1 ) / nt; ++r ) {
            const SI b = r / A, a = r % A;
            std::fill( row.begin(), row.end(), 0.0 );
            for ( SI i = 0; i < N; ++i ) {
                const Ball<MODE> bl( pr, Pt, R, Ms, b, i, N );
                double s, scale, ds[ 2 ], dsc[ 2 ];
                geo.project( a, bl.px, bl.py, s, scale, ds, dsc );
                const double w = bl.rc * scale;
                deposit_ball<0>( pr, [&]( SI j, double m ) { row[ j ] += m; }, s, w, 1 / w, bl.mass );
            }
            img = row;
            double S0 = 0, Sn = 0;
            for ( SI c = 0; c < M; ++c ) { S0 += row[ c ]; Sn += double( D( b, a, c ) ); }
            transport_row( pr, [&]( SI j ) -> double & { return row[ j ]; }, [&]( SI j ) { return double( D( b, a, j ) ); } );
            for ( SI i = 0; i < N; ++i ) {
                double *q = &o[ size_t( 5 * ( b * N + i ) ) ];
                fields_view( pr, geo, a, Ball<MODE>( pr, Pt, R, Ms, b, i, N ), [&]( SI e ) { return row[ e ]; }, [&]( SI j ) { return img[ j ]; },
                             [&]( SI j ) { return double( D( b, a, j ) ); }, S0, Sn, q, q + 2 );
            }
        }
    } );
    for ( SI q = 0; q < B * N; ++q ) {
        double o[ 5 ] = { 0, 0, 0, 0, 0 };
        for ( auto &g : acc )
            for ( int c = 0; c < 5; ++c )
                o[ c ] += g[ size_t( 5 * q + c ) ];
        const SI b = q / N, i = q % N;
        FB( b, i, 0 ) = o[ 0 ]; FB( b, i, 1 ) = o[ 1 ];
        FS( b, i, 0 ) = o[ 2 ]; FS( b, i, 1 ) = o[ 3 ]; FS( b, i, 2 ) = o[ 4 ];
    }
}

// ── CUDA ──────────────────────────────────────────────────────────────────────
#if defined( __CUDACC__ )

/// a block: one problem b and a tile of `TA` views ( its rows in shared memory, `M` each )
/// DEBUG ( timing only, results wrong ): 1, no transport; 2, no gather; 4, the deposit without atomics ( racy )
template<int K,int MODE,int P,int BLOCK,int DEBUG,class VP,class VR,class VM,class VD,class VL,class VGP,class VGR,class VGM>
__global__ void __launch_bounds__( BLOCK ) loss_balls_kernel( View<double,1> PP, Parallel geo, SI N, SI A, SI M, int TA, VP Pt, VR R, VM Ms, VD D,
                                                              VL L, VGP GP, VGR GR, VGM GM ) {
    extern __shared__ double rows[];
    const Profile pr = read_profile( PP, M, K );
    const SI tiles = ( A + TA - 1 ) / TA, b = blockIdx.x / tiles, a0 = SI( blockIdx.x % tiles ) * TA;
    const int ta = int( A - a0 < TA ? A - a0 : TA );
    for ( SI q = threadIdx.x; q < SI( ta ) * M; q += blockDim.x )
        rows[ q ] = 0;
    __syncthreads();

    // the deposit of every ball in the rows of the tile
    for ( SI i = threadIdx.x; i < N; i += blockDim.x ) {
        const Ball<MODE> bl( pr, Pt, R, Ms, b, i, N );
        for ( int t = 0; t < ta; ++t ) {
            double s, scale, ds[ 2 ], dsc[ 2 ];
            geo.project( a0 + t, bl.px, bl.py, s, scale, ds, dsc );
            const double w = bl.rc * scale;
            double *row = rows + t * M;
            if constexpr ( DEBUG & 4 )
                deposit_ball<P>( pr, [&]( SI j, double m ) { row[ j ] += m; }, s, w, 1 / w, bl.mass );
            else
                deposit_ball<P>( pr, [&]( SI j, double m ) { atomicAdd( row + j, m ); }, s, w, 1 / w, bl.mass );
        }
    }
    __syncthreads();

    // the transport of each row ( a thread each )
    if ( ! ( DEBUG & 1 ) && threadIdx.x < ta ) {
        double *row = rows + threadIdx.x * M;
        const SI a = a0 + threadIdx.x;
        L( b, a ) = transport_row( pr, [&]( SI j ) -> double & { return row[ j ]; }, [&]( SI j ) { return double( D( b, a, j ) ); } );
    }
    __syncthreads();

    // what each ball receives, over the views of the tile
    if constexpr ( DEBUG & 2 )
        return;
    for ( SI i = threadIdx.x; i < N; i += blockDim.x ) {
        const Ball<MODE> bl( pr, Pt, R, Ms, b, i, N );
        typename Prec<P>::A o[ 3 ] = { 0, 0, 0 };
        double om = 0;
        for ( int t = 0; t < ta; ++t ) {
            const double *row = rows + t * M;
            gather_view<P>( pr, geo, a0 + t, bl, [&]( SI e ) { return row[ e ]; }, o, om );
        }
        atomicAdd( &GP( b, i, 0 ), double( o[ 0 ] ) );
        atomicAdd( &GP( b, i, 1 ), double( o[ 1 ] ) );
        if constexpr ( MODE == 2 ) {
            if ( bl.r < pr.max_w )
                atomicAdd( &GR( b, i ), double( o[ 2 ] ) );
            atomicAdd( &GM( b, i ), om );
        }
    }
}

// THE SPLIT PATH ( the default on the card ): three kernels in the same call, the rows in GLOBAL memory ( `rows`, a
// scratch output [ B, A, M ], a few MB: in the L2 cache ). The deposit and the gather are then as parallel as the
// separate kernels of `Projected1d.h` ( a thread per ball and per tile of views, ~ 4096 blocks: each thread keeps its
// ball over many views ), the transport a thread per row. Measured ( 2080 Ti, 100k balls, 768 x 512, PRECISION 2 ): the
// tiles in shared memory above take 28.5 ms ( deposit 15, transport 1, gather 12.6: their ~ 50k threads reload a ball
// every few views, and wait for it ), the three kernels of the separate path 22 ms with the transport in torch.

/// the views a thread goes through: enough blocks to fill the card ( ~ 4096 ), never more tiles than views
inline SI view_tiles( SI nb_ball_blocks, SI A ) {
    const SI want = ( 4096 + nb_ball_blocks - 1 ) / nb_ball_blocks;
    return std::max<SI>( 1, std::min<SI>( A, want ) );
}

template<int K,int MODE,int P,int BLOCK,class VP,class VR,class VM,class VH>
__global__ void __launch_bounds__( BLOCK ) split_deposit_kernel( View<double,1> PP, Parallel geo, SI N, SI A, SI M, SI nbb, SI tiles, VP Pt, VR R, VM Ms, VH H ) {
    const Profile pr = read_profile( PP, M, K );
    const SI q = blockIdx.x, ob = q % nbb, tile = ( q / nbb ) % tiles, b = q / ( nbb * tiles ), i = ob * BLOCK + threadIdx.x;
    if ( i >= N )
        return;
    const Ball<MODE> bl( pr, Pt, R, Ms, b, i, N );
    for ( SI a = A * tile / tiles; a < A * ( tile + 1 ) / tiles; ++a ) {
        double s, scale, ds[ 2 ], dsc[ 2 ];
        geo.project( a, bl.px, bl.py, s, scale, ds, dsc );
        const double w = bl.rc * scale;
        deposit_ball<P>( pr, [&]( SI j, double m ) { atomicAdd( &H( b, a, j ), m ); }, s, w, 1 / w, bl.mass );
    }
}

template<class VH,class VD,class VL>
__global__ void split_transport_kernel( View<double,1> PP, SI A, SI M, int K, VH H, VD D, VL L, SI rows ) {
    const SI r = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( r >= rows )
        return;
    const Profile pr = read_profile( PP, M, K );
    const SI b = r / A, a = r % A;
    L( b, a ) = transport_row( pr, [&]( SI j ) -> double & { return H( b, a, j ); }, [&]( SI j ) { return double( D( b, a, j ) ); } );
}

template<int K,int MODE,int P,int BLOCK,class VP,class VR,class VM,class VH,class VGP,class VGR,class VGM>
__global__ void __launch_bounds__( BLOCK ) split_gather_kernel( View<double,1> PP, Parallel geo, SI N, SI A, SI M, SI nbb, SI tiles, VP Pt, VR R, VM Ms, VH H,
                                                                VGP GP, VGR GR, VGM GM ) {
    const Profile pr = read_profile( PP, M, K );
    const SI q = blockIdx.x, ob = q % nbb, tile = ( q / nbb ) % tiles, b = q / ( nbb * tiles ), i = ob * BLOCK + threadIdx.x;
    if ( i >= N )
        return;
    const Ball<MODE> bl( pr, Pt, R, Ms, b, i, N );
    typename Prec<P>::A o[ 3 ] = { 0, 0, 0 };
    double om = 0;
    for ( SI a = A * tile / tiles; a < A * ( tile + 1 ) / tiles; ++a )
        gather_view<P>( pr, geo, a, bl, [&]( SI e ) { return H( b, a, e ); }, o, om );
    atomicAdd( &GP( b, i, 0 ), double( o[ 0 ] ) );
    atomicAdd( &GP( b, i, 1 ), double( o[ 1 ] ) );
    if constexpr ( MODE == 2 ) {
        if ( bl.r < pr.max_w )
            atomicAdd( &GR( b, i ), double( o[ 2 ] ) );
        atomicAdd( &GM( b, i ), om );
    }
}

/// `rows [ B, A, M ]`: a scratch, zeroed by the caller ( TILE < 0: the tiles in shared memory instead, `-TILE` views each )
template<int K,int MODE,int P = 0,int BLOCK = 256,int TILE = 0,int DEBUG = 0,class Queue> requires ( ! std::is_same_v<Queue,CpuQueue> )
void loss_balls( const Queue &queue, const auto &points, const auto &radii, const auto &masses, const auto &normals, const auto &params,
                 const auto &data, auto &&loss, auto &&grad_points, auto &&grad_radii, auto &&grad_masses, auto &&rows ) {
    const SI B = points.shape( 0 ), N = points.shape( 1 ), A = normals.shape( 0 ), M = data.shape( 2 );
    const auto Pt = view( points );
    const auto R = view( radii );
    const auto Ms = view( masses );
    const auto D = view( data );
    const auto L = view( loss );
    const auto GP = view( grad_points );
    const auto GR = view( grad_radii );
    const auto GM = view( grad_masses );
    const auto PP = view( params );
    const Parallel geo{ view( normals ), normals.shape( 1 ) > 2 };
    if constexpr ( TILE < 0 ) {
        // the tiles: `-TILE` views a block, their rows in shared memory, never more than 48 kB of them
        const int TA = int( std::max<SI>( 1, std::min<SI>( -TILE, ( 48 * 1024 ) / ( 8 * M ) ) ) );
        launch_kernel( queue, &loss_balls_kernel<K,MODE,P,BLOCK,DEBUG,decltype( Pt ),decltype( R ),decltype( Ms ),decltype( D ),decltype( L ),decltype( GP ),decltype( GR ),decltype( GM )>,
                       int( B * ( ( A + TA - 1 ) / TA ) ), BLOCK, int( TA * M * sizeof( double ) ),
                       PP, geo, N, A, M, TA, Pt, R, Ms, D, L, GP, GR, GM );
    } else {
        const auto H = view( rows );
        const SI nbb = ( N + BLOCK - 1 ) / BLOCK, tiles = TILE > 0 ? std::min<SI>( TILE, A ) : view_tiles( nbb * B, A );
        launch_kernel( queue, &split_deposit_kernel<K,MODE,P,BLOCK,decltype( Pt ),decltype( R ),decltype( Ms ),decltype( H )>,
                       int( B * nbb * tiles ), BLOCK, 0, PP, geo, N, A, M, nbb, tiles, Pt, R, Ms, H );
        launch_kernel( queue, &split_transport_kernel<decltype( H ),decltype( D ),decltype( L )>,
                       int( ( B * A + 63 ) / 64 ), 64, 0, PP, A, M, K, H, D, L, B * A );
        launch_kernel( queue, &split_gather_kernel<K,MODE,P,BLOCK,decltype( Pt ),decltype( R ),decltype( Ms ),decltype( H ),decltype( GP ),decltype( GR ),decltype( GM )>,
                       int( B * nbb * tiles ), BLOCK, 0, PP, geo, N, A, M, nbb, tiles, Pt, R, Ms, H, GP, GR, GM );
    }
}

// ── ORDERED SUBSETS ON THE CARD ───────────────────────────────────────────────
//
// The same passes as on the CPU, a kernel per phase and per subset, all on the card's stream ( nothing comes back to
// the host between two subsets ). The number of passes is taken from the shape of `loss` ( `opts` stays on the card,
// read by the kernels ). Scratches by `cudaMallocAsync` on the stream.
//
// BALLS: a block per slice of `BLOCK` balls deposits them over the views of the subset in shared memory ( the rows of
// the subset, when they fit in 48 kB; else straight in the global rows ), then adds its rows to the global ones; the
// transport, a block of a thread per view ( the deposit copied to the potential, the deposit zeroed for the next
// subset ); the gather with the move, a thread per ball over the views of the subset.
//
// DIRACS: the keys ( the view of the subset in the high bits, the order-preserving bits of the float projection ),
// ONE radix sort of all of them ( `cub::DeviceRadixSort` ), the target less the exact projection of the dirac of each
// rank ( with the error, summed by blocks ), then the steps, a thread per dirac.


template<int MODE,class VR>
SDOT_P1F_HD double radius_of( const VR &R, SI i ) { return MODE == 0 ? double( R( 0, 0 ) ) : double( R( 0, i ) ); }

template<class VL>
__global__ void zero_loss_kernel( VL L, SI n ) {
    const SI q = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( q < n )
        L( q ) = 0;
}

template<int MODE,class VP,class VR>
__global__ void pass_init_kernel( VP Pt, VR R, View<double,1> OP, View<double,3> X, SI N ) {
    const SI i = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( i >= N )
        return;
    double px = Pt( 0, i, 0 ), py = Pt( 0, i, 1 );
    keep_inside( OP( 1 ), radius_of<MODE>( R, i ), px, py );
    X( 0, i, 0 ) = px;
    X( 0, i, 1 ) = py;
}

template<int K,int MODE,int P,int BLOCK,bool SHARED,class VR,class VM,class VO>
__global__ void __launch_bounds__( BLOCK ) pass_deposit_kernel( View<double,1> PP, Parallel geo, SI N, SI M, SI VS, SI s, View<double,3> X, VR R, VM Ms,
                                                                VO O, double *H ) {
    extern __shared__ double srows[];
    const Profile pr = read_profile( PP, M, K );
    if constexpr ( SHARED ) {
        for ( SI q = threadIdx.x; q < VS * M; q += BLOCK )
            srows[ q ] = 0;
        __syncthreads();
    }
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i < N ) {
        const Ball<MODE> bl( pr, X, R, Ms, 0, i, N );
        for ( SI j = 0; j < VS; ++j ) {
            double sp, scale, ds[ 2 ], dsc[ 2 ];
            geo.project( SI( O( s, j ) ), bl.px, bl.py, sp, scale, ds, dsc );
            const double w = bl.rc * scale;
            double *row = ( SHARED ? srows : H ) + j * M;
            deposit_ball<P>( pr, [&]( SI c, double m ) { atomicAdd( row + c, m ); }, sp, w, 1 / w, bl.mass );
        }
    }
    if constexpr ( SHARED ) {
        __syncthreads();
        for ( SI q = threadIdx.x; q < VS * M; q += BLOCK )
            if ( srows[ q ] != 0 )
                atomicAdd( H + q, srows[ q ] );
    }
}

/// a block per view of the subset, `T` threads, a slice of consecutive cells each: `transport_row` with its sums by
/// block scans ( the masses of the image and of the data before each slice, the potential where each slice starts ),
/// each slice walked from the data cell where it starts ( found by bisection on the cumulated data, in shared memory ).
/// The potential of each row in `G`, the deposit `H` zeroed for the next subset, the mean of the losses added to `L( li )`
template<int T,class VD,class VO,class VL>
__global__ void __launch_bounds__( T ) pass_transport_kernel( View<double,1> PP, SI M, int K, SI VS, SI s, VO O, VD D, double *H, double *G, VL L, SI li, SI pad ) {
    using Scan = cub::BlockScan<double,T>;
    using Red = cub::BlockReduce<double,T>;
    __shared__ union { typename Scan::TempStorage scan; typename Red::TempStorage red; } tmp;
    __shared__ double bcast;
    extern __shared__ double C[];                                  // the data, cumulated ( not normalized )
    const Profile pr = read_profile( PP, M, K );
    const SI j = blockIdx.x, v = SI( O( s, j ) ), ch = ( M + T - 1 ) / T;
    const SI c0 = SI( threadIdx.x ) * ch < M ? SI( threadIdx.x ) * ch : M, c1 = c0 + ch < M ? c0 + ch : M;
    double *h = H + j * ( M + 2 * pad ) + pad, *g = G + j * ( M + 2 * pad ) + pad;   // ( M: the window )
    for ( SI c = threadIdx.x; c < pad; c += T ) {             // beyond the window: no transport, no derivative
        h[ -1 - c ] = h[ M + c ] = 0;
        g[ -1 - c ] = g[ M + c ] = 0;
    }
    const double hc = pr.h;

    // the masses before the slice, and in all
    double sn = 0, s0 = 0;
    for ( SI c = c0; c < c1; ++c ) {
        sn += double( D( 0, v, c ) );
        s0 += h[ c ];
    }
    double sn_pre, Sn, s0_pre, S0;
    Scan( tmp.scan ).ExclusiveSum( sn, sn_pre, Sn );
    __syncthreads();
    Scan( tmp.scan ).ExclusiveSum( s0, s0_pre, S0 );
    __syncthreads();
    for ( SI c = c0; c < c1; ++c ) {
        sn_pre += double( D( 0, v, c ) );
        C[ c ] = sn_pre;
    }
    __syncthreads();
    const double lift = pr.bg * S0 / double( M ), S = S0 * ( 1 + pr.bg ), iS = 1 / S, iSn = 1 / Sn;

    // the walk of the slice, the potential from 0 where it starts
    double F = ( s0_pre + lift * double( c0 ) ) * iS, loss = 0, phi = 0, sPm = 0, sm = 0;
    SI k = 0;
    if ( c0 < c1 ) {
        SI lo = 0, hi = M - 1;                                     // the first k with C_k > F, at most M - 1
        while ( lo < hi ) {
            const SI mid = ( lo + hi ) / 2;
            if ( C[ mid ] * iSn > F ) hi = mid; else lo = mid + 1;
        }
        k = lo;
    }
    double Cn = C[ k < M ? k : M - 1 ] * iSn;
    for ( SI c = c0; c < c1; ++c ) {
        const double m = ( h[ c ] + lift ) * iS, f = m / hc, x1 = double( c + 1 ) * hc;
        h[ c ] = 0;
        double x = double( c ) * hc, int_phi = 0;
        if ( ! ( m > 0 ) )
            while ( k < M - 1 && Cn <= F ) { ++k; Cn = C[ k ] * iSn; }
        while ( true ) {
            double xe = x1;
            const bool cut = m > 0 && k < M - 1 && Cn < F + m;
            if ( cut )
                xe = double( c ) * hc + ( Cn - F ) / f;
            xe = xe < x ? x : ( xe > x1 ? x1 : xe );
            const double y = ( double( k ) + 0.5 ) * hc, a = x - y, b = xe - y;
            const double cube = ( b * b * b - a * a * a ) / 3;
            loss += f * cube;
            int_phi += ( phi - a * a ) * ( xe - x ) + cube;
            phi += b * b - a * a;
            x = xe;
            if ( ! cut )
                break;
            ++k;
            Cn = C[ k ] * iSn;
        }
        F += m;
        const double Phi = int_phi / hc;                           // ( without the potential where the slice starts )
        g[ c ] = Phi;
        sPm += Phi * m;
        sm += m;
    }

    // the potential where each slice starts, then the derivatives as `transport_row`
    double phi0;
    Scan( tmp.scan ).ExclusiveSum( phi, phi0 );
    __syncthreads();
    const double sum_Phi_m = Red( tmp.red ).Sum( sPm + phi0 * sm );
    if ( threadIdx.x == 0 ) bcast = sum_Phi_m;
    __syncthreads();
    const double sPhm = bcast;
    double sg = 0;
    for ( SI c = c0; c < c1; ++c ) {
        const double gv = ( g[ c ] + phi0 - sPhm ) * iS;
        g[ c ] = gv;
        sg += gv;
    }
    __syncthreads();
    const double sum_g = Red( tmp.red ).Sum( sg );
    if ( threadIdx.x == 0 ) bcast = sum_g;
    __syncthreads();
    const double extra = pr.bg / double( M ) * bcast, scale = pad ? S : 1.0;   // ( the window: times its mass, see the CPU pass )
    for ( SI c = c0; c < c1; ++c )
        g[ c ] = ( g[ c ] + extra ) * scale;
    __syncthreads();
    const double tl = Red( tmp.red ).Sum( loss );
    if ( threadIdx.x == 0 )
        atomicAdd( &L( li ), tl / double( VS ) );
}

template<int K,int MODE,int P,int BLOCK,class VR,class VM,class VO>
__global__ void __launch_bounds__( BLOCK ) pass_move_kernel( View<double,1> PP, View<double,1> OP, Parallel geo, SI N, SI M, SI VS, SI s, View<double,3> X,
                                                             VR R, VM Ms, VO O, const double *G ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= N )
        return;
    const Profile pr = read_profile( PP, M, K );
    const Ball<MODE> bl( pr, X, R, Ms, 0, i, N );
    typename Prec<P>::A o[ 3 ] = { 0, 0, 0 };
    double om = 0;
    for ( SI j = 0; j < VS; ++j ) {
        const double *row = G + j * M;
        gather_view<P>( pr, geo, SI( O( s, j ) ), bl, [&]( SI e ) { return row[ e ]; }, o, om );
    }
    const double f = OP( 0 ) / bl.mass;
    double px = bl.px - f * double( o[ 0 ] ), py = bl.py - f * double( o[ 1 ] );
    keep_inside( OP( 1 ), bl.r, px, py );
    X( 0, i, 0 ) = px;
    X( 0, i, 1 ) = py;
}

template<int K,int P = 0,int MODE = 0,class Queue> requires ( ! std::is_same_v<Queue,CpuQueue> )
void pass_balls( const Queue &queue, const auto &points, const auto &radii, const auto &masses, const auto &normals, const auto &params,
                 const auto &data, const auto &order, const auto &opts, auto &&out, auto &&loss, SI pad = 0 ) {
    constexpr int BLOCK = 256;
    const auto Pt = view( points );
    const auto R = view( radii );
    const auto Ms = view( masses );
    const auto D = view( data );
    const auto O = view( order );
    const auto OP = view( opts );
    const auto X = view( out );
    const auto L = view( loss );
    const auto PP = view( params );
    const Parallel geo{ view( normals ), normals.shape( 1 ) > 2 };
    const SI N = points.shape( 1 ), W = data.shape( 2 ), M = W + 2 * pad, S = order.shape( 0 ), VS = order.shape( 1 ), nl = loss.shape( 0 ), passes = nl / S;
    cudaStream_t stream = queue.stream;
    double *H = nullptr;
    cudaMallocAsync( &H, size_t( 2 * VS * M ) * sizeof( double ), stream );
    cudaMemsetAsync( H, 0, size_t( 2 * VS * M ) * sizeof( double ), stream );
    double *G = H + VS * M;
    const int nbb = int( ( N + BLOCK - 1 ) / BLOCK );
    const bool shared = VS * M * SI( sizeof( double ) ) <= 48 * 1024;
    launch_kernel( queue, &zero_loss_kernel<decltype( L )>, int( ( nl + 255 ) / 256 ), 256, 0, L, nl );
    launch_kernel( queue, &pass_init_kernel<MODE,decltype( Pt ),decltype( R )>, nbb, BLOCK, 0, Pt, R, OP, X, N );
    constexpr int TT = 128;                                       // ( the threads of a transport )
    for ( SI pass = 0; pass < passes; ++pass ) {
        for ( SI s = 0; s < S; ++s ) {
            if ( shared )
                launch_kernel( queue, &pass_deposit_kernel<K,MODE,P,BLOCK,true,decltype( R ),decltype( Ms ),decltype( O )>, nbb, BLOCK,
                               int( VS * M * sizeof( double ) ), PP, geo, N, M, VS, s, X, R, Ms, O, H );
            else
                launch_kernel( queue, &pass_deposit_kernel<K,MODE,P,BLOCK,false,decltype( R ),decltype( Ms ),decltype( O )>, nbb, BLOCK, 0,
                               PP, geo, N, M, VS, s, X, R, Ms, O, H );
            launch_kernel( queue, &pass_transport_kernel<TT,decltype( D ),decltype( O ),decltype( L )>, int( VS ), TT, int( W * sizeof( double ) ),
                           PP, W, K, VS, s, O, D, H, G, L, pass * S + s, pad );
            launch_kernel( queue, &pass_move_kernel<K,MODE,P,BLOCK,decltype( R ),decltype( Ms ),decltype( O )>, nbb, BLOCK, 0,
                           PP, OP, geo, N, M, VS, s, X, R, Ms, O, ( const double * )G );
        }
    }
    cudaFreeAsync( H, stream );
}

/// an order-preserving 32-bit key of a position, as a float
__device__ __forceinline__ std::uint32_t dirac_float_key( double x ) {
    const std::uint32_t u = __float_as_uint( float( x ) );
    return ( u & 0x80000000u ) ? ~u : ( u | 0x80000000u );
}

/// the key of dirac i in the view j of the subset: j in the high bits, then the order-preserving bits of its float
/// projection ( 64 bits: all 32 of them; 32 bits: the `32 - sb` highest, sb the bits of j -- 20 bits of mantissa or more
/// for a subset of 64 views at most, ties then a few 1e-6 apart, far below the spacing of the diracs )
template<class Key,class VN,class VO>
__global__ void dirac_keys_kernel( View<double,3> X, VN NV, VO O, SI s, SI N, SI VS, int sb, Key *keys, int *ids ) {
    const SI q = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( q >= VS * N )
        return;
    const SI j = q / N, i = q % N, v = SI( O( s, j ) );
    const std::uint32_t f = dirac_float_key( X( 0, i, 0 ) * NV( v, 0 ) + X( 0, i, 1 ) * NV( v, 1 ) );
    if constexpr ( sizeof( Key ) == 8 )
        keys[ q ] = ( std::uint64_t( j ) << 32 ) | f;
    else
        keys[ q ] = sb ? ( std::uint32_t( j ) << ( 32 - sb ) ) | ( f >> sb ) : f;
    ids[ q ] = int( i );
}

template<int BLOCK,class VN,class VB,class VO,class VL>
__global__ void __launch_bounds__( BLOCK ) dirac_targets_kernel( View<double,3> X, VN NV, VB TB, VO O, SI s, SI N, SI VS, const int *sids, double *tgt,
                                                                 VL L, SI li, double inv ) {
    using Reduce = cub::BlockReduce<double,BLOCK>;
    __shared__ typename Reduce::TempStorage tmp;
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    double e = 0;
    if ( q < VS * N ) {
        const SI j = q / N, r = q % N, i = sids[ q ], v = SI( O( s, j ) );
        const double d = TB( v, r ) - ( X( 0, i, 0 ) * NV( v, 0 ) + X( 0, i, 1 ) * NV( v, 1 ) );
        tgt[ j * N + i ] = d;
        e = d * d;
    }
    e = Reduce( tmp ).Sum( e );
    if ( threadIdx.x == 0 )
        atomicAdd( &L( li ), e * inv );
}

template<class VN,class VO>
__global__ void dirac_step_kernel( View<double,3> X, VN NV, VO O, View<double,1> OP, bool has_relax, SI s, SI N, SI VS, const double *tgt ) {
    const SI i = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( i >= N )
        return;
    double dx = 0, dy = 0;
    for ( SI j = 0; j < VS; ++j ) {
        const SI v = SI( O( s, j ) );
        const double r = tgt[ j * N + i ];
        dx += r * NV( v, 0 );
        dy += r * NV( v, 1 );
    }
    const double f = ( has_relax ? OP( 1 ) : 1.0 ) * 2.0 / double( VS );
    X( 0, i, 0 ) += f * dx;
    X( 0, i, 1 ) += f * dy;
}

template<class VP>
__global__ void dirac_copy_kernel( VP Pt, View<double,3> X, SI N ) {
    const SI i = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( i < N ) {
        X( 0, i, 0 ) = Pt( 0, i, 0 );
        X( 0, i, 1 ) = Pt( 0, i, 1 );
    }
}

template<class Key,class Queue>
void pass_diracs_card( const Queue &queue, const auto &points, const auto &normals, const auto &targets, const auto &order, const auto &opts,
                       auto &&out, auto &&loss, int sb ) {
    constexpr int BLOCK = 256;
    const auto Pt = view( points );
    const auto NV = view( normals );
    const auto TB = view( targets );
    const auto O = view( order );
    const auto OP = view( opts );
    const auto X = view( out );
    const auto L = view( loss );
    const SI N = points.shape( 1 ), S = order.shape( 0 ), VS = order.shape( 1 ), nl = loss.shape( 0 ), passes = nl / S, Q = VS * N;
    const bool has_relax = opts.shape( 0 ) > 1;
    const int end_bit = sizeof( Key ) == 8 ? 32 + sb : 32;
    cudaStream_t stream = queue.stream;
    Key *keys = nullptr;
    int *ids = nullptr;
    double *tgt = nullptr;
    char *tmp = nullptr;
    std::size_t bytes = 0;
    cub::DeviceRadixSort::SortPairs( nullptr, bytes, keys, keys + Q, ids, ids + Q, int( Q ), 0, end_bit, stream );
    cudaMallocAsync( &keys, size_t( 2 * Q ) * sizeof( Key ), stream );
    cudaMallocAsync( &ids, size_t( 2 * Q ) * sizeof( int ), stream );
    cudaMallocAsync( &tgt, size_t( Q ) * sizeof( double ), stream );
    cudaMallocAsync( &tmp, bytes, stream );
    const int nq = int( ( Q + BLOCK - 1 ) / BLOCK ), nn = int( ( N + BLOCK - 1 ) / BLOCK );
    launch_kernel( queue, &zero_loss_kernel<decltype( L )>, int( ( nl + 255 ) / 256 ), 256, 0, L, nl );
    launch_kernel( queue, &dirac_copy_kernel<decltype( Pt )>, nn, BLOCK, 0, Pt, X, N );
    for ( SI pass = 0; pass < passes; ++pass ) {
        for ( SI s = 0; s < S; ++s ) {
            launch_kernel( queue, &dirac_keys_kernel<Key,decltype( NV ),decltype( O )>, nq, BLOCK, 0, X, NV, O, s, N, VS, sb, keys, ids );
            cub::DeviceRadixSort::SortPairs( tmp, bytes, keys, keys + Q, ids, ids + Q, int( Q ), 0, end_bit, stream );
            launch_kernel( queue, &dirac_targets_kernel<BLOCK,decltype( NV ),decltype( TB ),decltype( O ),decltype( L )>, nq, BLOCK, 0,
                           X, NV, TB, O, s, N, VS, ( const int * )( ids + Q ), tgt, L, pass * S + s, 1.0 / double( Q ) );
            launch_kernel( queue, &dirac_step_kernel<decltype( NV ),decltype( O )>, nn, BLOCK, 0, X, NV, O, OP, has_relax, s, N, VS, ( const double * )tgt );
        }
    }
    cudaFreeAsync( keys, stream );
    cudaFreeAsync( ids, stream );
    cudaFreeAsync( tgt, stream );
    cudaFreeAsync( tmp, stream );
}

/// 32-bit keys for a subset of 64 views at most ( 4 passes of the radix sort, half the bytes ), else 64 bits
template<class Queue> requires ( ! std::is_same_v<Queue,CpuQueue> )
void pass_diracs( const Queue &queue, const auto &points, const auto &normals, const auto &targets, const auto &order, const auto &opts,
                  auto &&out, auto &&loss ) {
    const SI VS = order.shape( 1 );
    int sb = 0;
    while ( ( SI( 1 ) << sb ) < VS )
        ++sb;
    if ( sb <= 6 )
        pass_diracs_card<std::uint32_t>( queue, points, normals, targets, order, opts, out, loss, sb );
    else
        pass_diracs_card<std::uint64_t>( queue, points, normals, targets, order, opts, out, loss, sb );
}



// diracs on a window, on the card: the keys and the sort as above, then per view the range of ranks in the window
// ( a bisection on the projections in sorted order ), the targets from `cumul`, the steps brought back inside `limit`

template<class VN,class VO>
__global__ void dirac_window_bounds_kernel( View<double,3> X, VN NV, VO O, View<double,1> OP, SI s, SI N, SI VS, SI W, const int *sids, int *bounds ) {
    const SI q = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( q >= 2 * VS )
        return;
    const SI j = q / 2, v = SI( O( s, j ) );
    const double e = q % 2 == 0 ? OP( 2 ) : OP( 2 ) + double( W ) * OP( 3 );
    const int *ids = sids + j * N;
    auto proj = [&]( SI r ) { const SI i = ids[ r ]; return X( 0, i, 0 ) * NV( v, 0 ) + X( 0, i, 1 ) * NV( v, 1 ); };
    SI lo = 0, hi = N;                                         // the first rank whose projection is >= e ( lo end ) or > e ( hi end )
    while ( lo < hi ) {
        const SI mid = ( lo + hi ) / 2;
        if ( q % 2 == 0 ? proj( mid ) < e : proj( mid ) <= e ) lo = mid + 1; else hi = mid;
    }
    bounds[ q ] = int( lo );
}

template<int BLOCK,class VN,class VC,class VO,class VL>
__global__ void __launch_bounds__( BLOCK ) dirac_window_targets_kernel( View<double,3> X, VN NV, VC Cu, VO O, View<double,1> OP, SI s, SI N, SI VS, SI W,
                                                                        const int *sids, const int *bounds, double *tgt, VL L, SI li, double inv ) {
    using Reduce = cub::BlockReduce<double,BLOCK>;
    __shared__ typename Reduce::TempStorage tmp;
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    double e = 0;
    if ( q < VS * N ) {
        const SI j = q / N, r = q % N, i = sids[ q ], v = SI( O( s, j ) );
        const double p = X( 0, i, 0 ) * NV( v, 0 ) + X( 0, i, 1 ) * NV( v, 1 );
        const double d = window_target( Cu, v, W, OP( 2 ), OP( 3 ), r, SI( bounds[ 2 * j ] ), SI( bounds[ 2 * j + 1 ] ), p );
        tgt[ j * N + i ] = d;
        e = d * d;
    }
    e = Reduce( tmp ).Sum( e );
    if ( threadIdx.x == 0 )
        atomicAdd( &L( li ), e * inv );
}

template<class VN,class VO>
__global__ void dirac_window_step_kernel( View<double,3> X, VN NV, VO O, View<double,1> OP, SI s, SI N, SI VS, const double *tgt ) {
    const SI i = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( i >= N )
        return;
    double dx = 0, dy = 0;
    for ( SI j = 0; j < VS; ++j ) {
        const SI v = SI( O( s, j ) );
        const double r = tgt[ j * N + i ];
        dx += r * NV( v, 0 );
        dy += r * NV( v, 1 );
    }
    const double f = OP( 1 ) * 2.0 / double( VS );
    double px = X( 0, i, 0 ) + f * dx, py = X( 0, i, 1 ) + f * dy;
    keep_inside( OP( 4 ), 0.0, px, py );
    X( 0, i, 0 ) = px;
    X( 0, i, 1 ) = py;
}

template<class Key,class Queue>
void pass_diracs_window_card( const Queue &queue, const auto &points, const auto &normals, const auto &cumul, const auto &order, const auto &opts,
                              auto &&out, auto &&loss, int sb ) {
    constexpr int BLOCK = 256;
    const auto Pt = view( points );
    const auto NV = view( normals );
    const auto Cu = view( cumul );
    const auto O = view( order );
    const auto OP = view( opts );
    const auto X = view( out );
    const auto L = view( loss );
    const SI N = points.shape( 1 ), W = cumul.shape( 1 ) - 1, S = order.shape( 0 ), VS = order.shape( 1 ), nl = loss.shape( 0 ), passes = nl / S, Q = VS * N;
    const int end_bit = sizeof( Key ) == 8 ? 32 + sb : 32;
    cudaStream_t stream = queue.stream;
    Key *keys = nullptr;
    int *ids = nullptr, *bounds = nullptr;
    double *tgt = nullptr;
    char *tmp = nullptr;
    std::size_t bytes = 0;
    cub::DeviceRadixSort::SortPairs( nullptr, bytes, keys, keys + Q, ids, ids + Q, int( Q ), 0, end_bit, stream );
    cudaMallocAsync( &keys, size_t( 2 * Q ) * sizeof( Key ), stream );
    cudaMallocAsync( &ids, size_t( 2 * Q ) * sizeof( int ), stream );
    cudaMallocAsync( &bounds, size_t( 2 * VS ) * sizeof( int ), stream );
    cudaMallocAsync( &tgt, size_t( Q ) * sizeof( double ), stream );
    cudaMallocAsync( &tmp, bytes, stream );
    const int nq = int( ( Q + BLOCK - 1 ) / BLOCK ), nn = int( ( N + BLOCK - 1 ) / BLOCK );
    launch_kernel( queue, &zero_loss_kernel<decltype( L )>, int( ( nl + 255 ) / 256 ), 256, 0, L, nl );
    launch_kernel( queue, &dirac_copy_kernel<decltype( Pt )>, nn, BLOCK, 0, Pt, X, N );
    for ( SI pass = 0; pass < passes; ++pass ) {
        for ( SI s = 0; s < S; ++s ) {
            launch_kernel( queue, &dirac_keys_kernel<Key,decltype( NV ),decltype( O )>, nq, BLOCK, 0, X, NV, O, s, N, VS, sb, keys, ids );
            cub::DeviceRadixSort::SortPairs( tmp, bytes, keys, keys + Q, ids, ids + Q, int( Q ), 0, end_bit, stream );
            launch_kernel( queue, &dirac_window_bounds_kernel<decltype( NV ),decltype( O )>, int( ( 2 * VS + 63 ) / 64 ), 64, 0,
                           X, NV, O, OP, s, N, VS, W, ( const int * )( ids + Q ), bounds );
            launch_kernel( queue, &dirac_window_targets_kernel<BLOCK,decltype( NV ),decltype( Cu ),decltype( O ),decltype( L )>, nq, BLOCK, 0,
                           X, NV, Cu, O, OP, s, N, VS, W, ( const int * )( ids + Q ), ( const int * )bounds, tgt, L, pass * S + s, 1.0 / double( Q ) );
            launch_kernel( queue, &dirac_window_step_kernel<decltype( NV ),decltype( O )>, nn, BLOCK, 0, X, NV, O, OP, s, N, VS, ( const double * )tgt );
        }
    }
    cudaFreeAsync( keys, stream );
    cudaFreeAsync( ids, stream );
    cudaFreeAsync( bounds, stream );
    cudaFreeAsync( tgt, stream );
    cudaFreeAsync( tmp, stream );
}

template<class Queue> requires ( ! std::is_same_v<Queue,CpuQueue> )
void pass_diracs_window( const Queue &queue, const auto &points, const auto &normals, const auto &cumul, const auto &order, const auto &opts,
                         auto &&out, auto &&loss ) {
    const SI VS = order.shape( 1 );
    int sb = 0;
    while ( ( SI( 1 ) << sb ) < VS )
        ++sb;
    if ( sb <= 6 )
        pass_diracs_window_card<std::uint32_t>( queue, points, normals, cumul, order, opts, out, loss, sb );
    else
        pass_diracs_window_card<std::uint64_t>( queue, points, normals, cumul, order, opts, out, loss, sb );
}

// fields on the card: the deposit of the split path, a transport that keeps the image and the masses of each row, and
// a kernel a thread per ball and per tile of views

template<class VH,class VD,class VL,class VI,class VS>
__global__ void fields_transport_kernel( View<double,1> PP, SI A, SI M, int K, VH H, VD D, VI I, VS RS, SI rows ) {
    const SI r = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( r >= rows )
        return;
    const Profile pr = read_profile( PP, M, K );
    const SI b = r / A, a = r % A;
    double S0 = 0, Sn = 0;
    for ( SI c = 0; c < M; ++c ) {
        const double v = H( b, a, c );
        I( b, a, c ) = v;
        S0 += v;
        Sn += double( D( b, a, c ) );
    }
    RS( b, a, 0 ) = S0;
    RS( b, a, 1 ) = Sn;
    transport_row( pr, [&]( SI j ) -> double & { return H( b, a, j ); }, [&]( SI j ) { return double( D( b, a, j ) ); } );
}

template<int K,int MODE,int BLOCK,class VP,class VR,class VM,class VH,class VI,class VD,class VS,class VFB,class VFS>
__global__ void __launch_bounds__( BLOCK ) fields_kernel( View<double,1> PP, Parallel geo, SI N, SI A, SI M, SI nbb, SI tiles, VP Pt, VR R, VM Ms,
                                                          VH H, VI I, VD D, VS RS, VFB FB, VFS FS ) {
    const Profile pr = read_profile( PP, M, K );
    const SI q = blockIdx.x, ob = q % nbb, tile = ( q / nbb ) % tiles, b = q / ( nbb * tiles ), i = ob * BLOCK + threadIdx.x;
    if ( i >= N )
        return;
    const Ball<MODE> bl( pr, Pt, R, Ms, b, i, N );
    double fb[ 2 ] = { 0, 0 }, fs[ 3 ] = { 0, 0, 0 };
    for ( SI a = A * tile / tiles; a < A * ( tile + 1 ) / tiles; ++a )
        fields_view( pr, geo, a, bl, [&]( SI e ) { return H( b, a, e ); }, [&]( SI j ) { return I( b, a, j ); }, [&]( SI j ) { return double( D( b, a, j ) ); },
                     RS( b, a, 0 ), RS( b, a, 1 ), fb, fs );
    atomicAdd( &FB( b, i, 0 ), fb[ 0 ] ); atomicAdd( &FB( b, i, 1 ), fb[ 1 ] );
    atomicAdd( &FS( b, i, 0 ), fs[ 0 ] ); atomicAdd( &FS( b, i, 1 ), fs[ 1 ] ); atomicAdd( &FS( b, i, 2 ), fs[ 2 ] );
}

/// `rows`, `image [ B, A, M ]` and `sums [ B, A, 2 ]`: scratches, zeroed by the caller
template<int K,int MODE,class Queue> requires ( ! std::is_same_v<Queue,CpuQueue> )
void fields_balls( const Queue &queue, const auto &points, const auto &radii, const auto &masses, const auto &normals, const auto &params,
                   const auto &data, auto &&fb, auto &&fs, auto &&rows, auto &&image, auto &&sums ) {
    constexpr int BLOCK = 256;
    const SI B = points.shape( 0 ), N = points.shape( 1 ), A = normals.shape( 0 ), M = data.shape( 2 );
    const auto Pt = view( points );
    const auto R = view( radii );
    const auto Ms = view( masses );
    const auto D = view( data );
    const auto H = view( rows );
    const auto I = view( image );
    const auto RS = view( sums );
    const auto FB = view( fb );
    const auto FS = view( fs );
    const auto PP = view( params );
    const Parallel geo{ view( normals ), normals.shape( 1 ) > 2 };
    const SI nbb = ( N + BLOCK - 1 ) / BLOCK, tiles = view_tiles( nbb * B, A );
    launch_kernel( queue, &split_deposit_kernel<K,MODE,0,BLOCK,decltype( Pt ),decltype( R ),decltype( Ms ),decltype( H )>,
                   int( B * nbb * tiles ), BLOCK, 0, PP, geo, N, A, M, nbb, tiles, Pt, R, Ms, H );
    launch_kernel( queue, &fields_transport_kernel<decltype( H ),decltype( D ),void,decltype( I ),decltype( RS )>,
                   int( ( B * A + 63 ) / 64 ), 64, 0, PP, A, M, K, H, D, I, RS, B * A );
    launch_kernel( queue, &fields_kernel<K,MODE,BLOCK,decltype( Pt ),decltype( R ),decltype( Ms ),decltype( H ),decltype( I ),decltype( D ),decltype( RS ),decltype( FB ),decltype( FS )>,
                   int( B * nbb * tiles ), BLOCK, 0, PP, geo, N, A, M, nbb, tiles, Pt, R, Ms, H, I, D, RS, FB, FS );
}

#endif

} // namespace projected1d_fused
} // namespace sdot
