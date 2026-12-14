#pragma once

// =====================================================================================
// THE DIRACS OF A 2D GRID SOLVED ON THE CARD ( `SumOfDiracsOnAGrid`, `SdotPlanNd._build_grid_card` ): the dedicated solver of
// `grid/GridNewton2D.h`, step for step, in ONE ffi call whose handler drives the loops on the call's stream. Na x Nb seeds at the
// centres of the square cells of a grid ( any sizes ), the domain the box of the grid; everything in INDEX UNITS ( seed `( a, b )`
// at `( a, b )`, the domain `[ -1/2, Na - 1/2 ] x [ -1/2, Nb - 1/2 ]`, `psi = w / h^2` ), physical units only at the edges.
//
//   geometry   ring-1 stencil, one thread per cell, into SoA planes ( `ring1_kernel`, the tables of `grid/StencilTables.h` folded
//              at compile time ), its certificate ( `certify1_kernel` ); on the flagged cells ( a list ): ring 2, the
//              cross-level certificate on their 3 x 3 neighbourhoods, the exact clipping on what is left ( `exact_kernel`, the
//              port of `grid/ExactKernel.h` )
//   integrals  the density on the edges of each cell, the card's closed forms ( `Density2D.cuh` ): a constant ( shoelace and
//              lengths ), an `Image` on a regular grid ( Green on its rows ), isotropic gaussians ( polar corners, `erf`s ) --
//              the CPU cuts the cells by the pixels and runs quadratures, both exact to rounding ( or to 1e-14 )
//   linear     H = dm / dpsi, matrix-free: 8 planes of weights toward the ring-1 neighbours, plus the faces toward the seeds out of
//              ring 1 ( ring-2 and exact cells: a short list, merged on the host as the CPU does ). PCG preconditioned by the
//              weighted semi-coarsened tent blurs ( `TensorPrecond` of the CPU ): the tree of the ( la, lb ) grids made by one
//              launch per level along the first axis and ONE launch for all the levels along the second ( a block per row )
//   start      coarse to fine: level l has ceil( Na / 2^l ) x ceil( Nb / 2^l ) cells of side 2^l h over the same box ( `Dims` ),
//              from a longest side of n0 or under to the grid, each level from the cubic interpolation of the previous psi; the
//              gaussians first on the coarsest level through their widening ( the CPU's width continuation )
//   damping    sharp targets, as the CPU: the line search on the residual, `tau` brought under the limit of the cells that a trial
//              left under the floor ( `tau_limit` ), the cells that remain empty repaired one by one ( `repair` )
//
// The host reads back SCALARS where it decides: the counts of the flagged cells ( one read when there is none ), the residual of
// each diagram, the residual of each CG iteration. The reductions are those of `Reduce.cuh` ( a fixed tree: the same number at
// every run ); the lists of flagged cells are made by atomics ( their order changes, nothing computed from them does: the faces
// out of ring 1 are sorted on the card, by their weight then by ( i, j ), `merge_extras` ).
// =====================================================================================

#include "Reduce.cuh"
// ( as `ContinuousOtPlan1d.h`: the pip wheels of CUDA may pair an nvcc with the runtime headers of the next minor version )
#ifndef CCCL_DISABLE_CTK_COMPATIBILITY_CHECK
#define CCCL_DISABLE_CTK_COMPATIBILITY_CHECK
#endif
#include <cub/cub.cuh>
#include "../grid/StencilTables.h"
#include "../grid/GridSteps.h"
#include "../grid/PotentialPixels.h"
#include "../grid/BlurValues.h"
#include "../ZoneCertificate.h"
#include "../sdotplan/Report.h"
#include "../sdotplan/WarmRepair.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sdot::gpu2d::grid {

namespace sp = sdot::sdotplan;

constexpr int    C    = 128;                             ///< the vertices of a cell of the exact path ( `ExactKernel::C` )
constexpr int    RB   = 24;                              ///< the rings of the exact path's offsets at the start ( they grow on demand, `Solver::grow_rings` )
constexpr int    MAXL = 15;                              ///< the levels of the preconditioner's trees ( sides up to 2^16; past it the coarsest grids are left out )
constexpr double TOL  = 1e-9;                            ///< the certificates' tolerance ( index units, the CPU's )

/// THE GRID OF A LEVEL, in its index units: `na x nb` seeds ( seed `( a, b )` at `( a, b )`, flat index `a nb + b` ), the box
/// `[ -1/2, ha - 1/2 ] x [ -1/2, hb - 1/2 ]`. Level l of an `Na x Nb` grid: `na = ceil( Na / 2^l )`, cells of side `2^l h`, `ha = Na / 2^l`
/// ( real ): an odd count overhangs the box, its last seed up to 1/2 out of it
struct Dims {
    int na = 0, nb = 0;
    double ha = 0, hb = 0;
    __host__ __device__ SI nn() const { return SI( na ) * nb; }
    __host__ __device__ bool in( int a, int b ) const { return a >= 0 && a < na && b >= 0 && b < nb; }
    static Dims level( int Na, int Nb, int l ) { const int f = 1 << l; return Dims{ ( Na + f - 1 ) / f, ( Nb + f - 1 ) / f, double( Na ) / f, double( Nb ) / f }; }
};

// ================================================================================================
// the tables of the stencils
// ================================================================================================
/// `grid/StencilTables.h` as a value, plus what the certificates derive from it ( `opp`, `back`, `dir_of`, `dir1` )
template<int R>
struct Tab {
    using Tb = sdot::grid::StencilTables<R>;
    static constexpr int D = Tb::D, NO = Tb::nb_offsets, NP = Tb::nb_pairs;
    double dir_x[ D ] = {}, dir_y[ D ] = {}, dir_inv_norm[ D ] = {}, off_m[ NO ] = {}, off_sqn[ NO ] = {};
    double pair_lam[ NP ] = {}, pair_mu[ NP ] = {}, vinv[ 4 * D ] = {};
    int    off_dir[ NO ] = {}, off_x[ NO ] = {}, off_y[ NO ] = {}, pair_beg[ D + 1 ] = {}, pair_j[ NP ] = {}, pair_l[ NP ] = {};
    int    opp[ D ] = {};                                ///< the direction opposite to k
    int    back[ NO ] = {};                              ///< the offset opposite to o
    int    dir_of[ 25 ] = {};                            ///< `( dx + 2 ) * 5 + dy + 2` -> the direction of that normal ( -1: none )
    int    dir1[ 9 ] = {};                               ///< `( dx + 1 ) * 3 + dy + 1` -> the ring-1 direction of that offset ( -1: none )
    int    dir_px = 0, dir_mx = 0, dir_py = 0, dir_my = 0;
};

/// ( a constant expression wherever it is called: the device's ring 1 folds it, the host copies it into `c_tab*` )
template<int R>
constexpr __host__ __device__ Tab<R> make_tab() {
    using Tb = sdot::grid::StencilTables<R>;
    using T1 = sdot::grid::StencilTables<1>;
    Tab<R> t;
    for ( int k = 0; k < t.D; ++k ) {
        t.dir_x[ k ] = Tb::dir_x[ k ]; t.dir_y[ k ] = Tb::dir_y[ k ]; t.dir_inv_norm[ k ] = Tb::dir_inv_norm[ k ];
        for ( int q = 0; q < 4; ++q ) t.vinv[ 4 * k + q ] = Tb::vinv[ 4 * k + q ];
    }
    for ( int k = 0; k <= t.D; ++k ) t.pair_beg[ k ] = Tb::pair_beg[ k ];
    for ( int o = 0; o < t.NO; ++o ) {
        t.off_dir[ o ] = Tb::off_dir[ o ]; t.off_x[ o ] = Tb::off_x[ o ]; t.off_y[ o ] = Tb::off_y[ o ];
        t.off_m[ o ] = Tb::off_m[ o ]; t.off_sqn[ o ] = Tb::off_sqn[ o ];
    }
    for ( int p = 0; p < t.NP; ++p ) {
        t.pair_j[ p ] = Tb::pair_j[ p ]; t.pair_l[ p ] = Tb::pair_l[ p ]; t.pair_lam[ p ] = Tb::pair_lam[ p ]; t.pair_mu[ p ] = Tb::pair_mu[ p ];
    }
    for ( int k = 0; k < t.D; ++k )
        for ( int l = 0; l < t.D; ++l )
            if ( Tb::dir_x[ l ] == -Tb::dir_x[ k ] && Tb::dir_y[ l ] == -Tb::dir_y[ k ] ) t.opp[ k ] = l;
    for ( int o = 0; o < t.NO; ++o )
        for ( int p = 0; p < t.NO; ++p )
            if ( Tb::off_x[ p ] == -Tb::off_x[ o ] && Tb::off_y[ p ] == -Tb::off_y[ o ] ) t.back[ o ] = p;
    for ( int q = 0; q < 25; ++q ) t.dir_of[ q ] = -1;
    for ( int k = 0; k < t.D; ++k ) t.dir_of[ int( Tb::dir_x[ k ] + 2 ) * 5 + int( Tb::dir_y[ k ] + 2 ) ] = k;
    for ( int q = 0; q < 9; ++q ) t.dir1[ q ] = -1;
    for ( int k = 0; k < T1::D; ++k ) t.dir1[ ( T1::off_x[ k ] + 1 ) * 3 + T1::off_y[ k ] + 1 ] = k;
    t.dir_px = Tb::dir_px; t.dir_mx = Tb::dir_mx; t.dir_py = Tb::dir_py; t.dir_my = Tb::dir_my;
    return t;
}

/// the tables read at RUNTIME indices ( the rare paths: ring 2, the cross-level certificate, the faces of the flagged cells ),
/// copied at the start of each solve
static __constant__ Tab<1> c_tab1;
static __constant__ Tab<2> c_tab2;

inline double grid_now() {
    using namespace std::chrono;
    return duration<double>( steady_clock::now().time_since_epoch() ).count();
}

__device__ __forceinline__ double inf_d() { return __longlong_as_double( 0x7ff0000000000000LL ); }

/// THE RING-R CELL of seed `( a, b )` ( `StencilKernel::row_block`, one lane ): the offsets merged per direction ( the argmin kept as
/// owner, -1 the box ), tightened by the pairs, one vertex per pair of consecutive directions ( vertex k ends edge k ). Ring 1:
/// `t` a constant expression and every loop unrolled ( registers ); ring 2: the tables in constant memory.
template<int R,class Tb>
__device__ __forceinline__ void stencil( const Tb &t, Dims G, const double *psi, int a, int b, double *vx, double *vy, signed char *ow ) {
    constexpr int D = Tab<R>::D, NO = Tab<R>::NO, UR = R == 1 ? 64 : 1;
    const double inf = inf_d();
    double h[ D ], ht[ D ];
#pragma unroll
    for ( int d = 0; d < D; ++d ) { h[ d ] = inf; ow[ d ] = -1; }
    const double pi = psi[ SI( a ) * G.nb + b ];
#pragma unroll UR
    for ( int o = 0; o < NO; ++o ) {
        const int na = a + t.off_x[ o ], nb = b + t.off_y[ o ];
        if ( ! G.in( na, nb ) )
            continue;                                    // ( the CPU's padding: -inf, an offset of +inf )
        const int d = t.off_dir[ o ];
        const double hk = ( t.off_sqn[ o ] + ( pi - psi[ SI( na ) * G.nb + nb ] ) ) * ( 0.5 / t.off_m[ o ] );
        if ( hk < h[ d ] ) { h[ d ] = hk; ow[ d ] = ( signed char ) o; }
    }
    // the box
    const double hpx = G.ha - 0.5 - a, hmx = a + 0.5, hpy = G.hb - 0.5 - b, hmy = b + 0.5;
    if ( hpx <= h[ t.dir_px ] ) { h[ t.dir_px ] = hpx; ow[ t.dir_px ] = -1; }
    if ( hmx <= h[ t.dir_mx ] ) { h[ t.dir_mx ] = hmx; ow[ t.dir_mx ] = -1; }
    if ( hpy <= h[ t.dir_py ] ) { h[ t.dir_py ] = hpy; ow[ t.dir_py ] = -1; }
    if ( hmy <= h[ t.dir_my ] ) { h[ t.dir_my ] = hmy; ow[ t.dir_my ] = -1; }
    // the tightening ( one pass on the raw offsets is exact: optimal LP bases have 2 elements )
#pragma unroll
    for ( int k = 0; k < D; ++k ) {
        double v = h[ k ];
#pragma unroll UR
        for ( int p = t.pair_beg[ k ]; p < t.pair_beg[ k + 1 ]; ++p )
            v = fmin( v, t.pair_lam[ p ] * h[ t.pair_j[ p ] ] + t.pair_mu[ p ] * h[ t.pair_l[ p ] ] );
        ht[ k ] = v;
    }
#pragma unroll
    for ( int k = 0; k < D; ++k ) {
        const int k1 = ( k + 1 ) % D;
        vx[ k ] = t.vinv[ 4 * k + 0 ] * ht[ k ] + t.vinv[ 4 * k + 1 ] * ht[ k1 ];
        vy[ k ] = t.vinv[ 4 * k + 2 ] * ht[ k ] + t.vinv[ 4 * k + 3 ] * ht[ k1 ];
    }
}

/// `f( std::integral_constant<int,I>() )` for I in [ 0, M ): the index a constant expression in `f`
template<int M,class F>
__device__ __forceinline__ void unroll( F &&f ) {
    [&]<int... I>( std::integer_sequence<int,I...> ) { ( f( std::integral_constant<int,I>() ), ... ); }( std::make_integer_sequence<int,M>() );
}

/// the pair of the tightening that `p` is in ( a constant expression )
template<int R>
constexpr __host__ __device__ int pair_dir( int p ) {
    const Tab<R> t = make_tab<R>();
    int k = 0;
    while ( t.pair_beg[ k + 1 ] <= p ) ++k;
    return k;
}

/// `stencil< 1 >` with every entry of the tables a constant of the code ( no table in memory: the cells' hot loop )
__device__ __forceinline__ void stencil1( Dims G, const double *psi, int a, int b, double *vx, double *vy, signed char *ow ) {
    constexpr Tab<1> T = make_tab<1>();
    const double inf = inf_d();
    double h[ 8 ], ht[ 8 ];
#pragma unroll
    for ( int d = 0; d < 8; ++d ) { h[ d ] = inf; ow[ d ] = -1; }
    const double pi = psi[ SI( a ) * G.nb + b ];
    unroll<8>( [&]( auto O ) {
        constexpr int o = decltype( O )::value, d = T.off_dir[ o ], dx = T.off_x[ o ], dy = T.off_y[ o ];
        constexpr double c = T.off_sqn[ o ], sc = 0.5 / T.off_m[ o ];
        const int na = a + dx, nb = b + dy;
        if ( ! G.in( na, nb ) )
            return;
        const double hk = ( c + ( pi - psi[ SI( na ) * G.nb + nb ] ) ) * sc;
        if ( hk < h[ d ] ) { h[ d ] = hk; ow[ d ] = ( signed char ) o; }
    } );
    const double hpx = G.ha - 0.5 - a, hmx = a + 0.5, hpy = G.hb - 0.5 - b, hmy = b + 0.5;
    if ( hpx <= h[ T.dir_px ] ) { h[ T.dir_px ] = hpx; ow[ T.dir_px ] = -1; }
    if ( hmx <= h[ T.dir_mx ] ) { h[ T.dir_mx ] = hmx; ow[ T.dir_mx ] = -1; }
    if ( hpy <= h[ T.dir_py ] ) { h[ T.dir_py ] = hpy; ow[ T.dir_py ] = -1; }
    if ( hmy <= h[ T.dir_my ] ) { h[ T.dir_my ] = hmy; ow[ T.dir_my ] = -1; }
#pragma unroll
    for ( int k = 0; k < 8; ++k ) ht[ k ] = h[ k ];
    unroll<Tab<1>::NP>( [&]( auto P ) {
        constexpr int p = decltype( P )::value, k = pair_dir<1>( p ), j = T.pair_j[ p ], l = T.pair_l[ p ];
        constexpr double lam = T.pair_lam[ p ], mu = T.pair_mu[ p ];
        ht[ k ] = fmin( ht[ k ], lam * h[ j ] + mu * h[ l ] );
    } );
    unroll<8>( [&]( auto K ) {
        constexpr int k = decltype( K )::value, k1 = ( k + 1 ) % 8;
        constexpr double m0 = T.vinv[ 4 * k ], m1 = T.vinv[ 4 * k + 1 ], m2 = T.vinv[ 4 * k + 2 ], m3 = T.vinv[ 4 * k + 3 ];
        vx[ k ] = m0 * ht[ k ] + m1 * ht[ k1 ];
        vy[ k ] = m2 * ht[ k ] + m3 * ht[ k1 ];
    } );
}

// ================================================================================================
// the geometry
// ================================================================================================
/// the ring-1 planes: `vx[ k * nn + i ]`, vertex k of cell i ( relative to its seed ), `ow` the owner of edge k
__global__ void __launch_bounds__( BLOCK ) ring1_kernel( Dims G, const double *psi, double *vx, double *vy, signed char *ow ) {
    const SI nn = G.nn(), i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= nn )
        return;
    double px[ 8 ], py[ 8 ];
    signed char o[ 8 ];
    stencil1( G, psi, int( i / G.nb ), int( i % G.nb ), px, py, o );
#pragma unroll
    for ( int k = 0; k < 8; ++k ) { vx[ k * nn + i ] = px[ k ]; vy[ k * nn + i ] = py[ k ]; ow[ k * nn + i ] = o[ k ]; }
}

/// what the passes of one diagram count ( zeroed at its start, read back by the host )
struct Counts {
    unsigned n1;                                         ///< the flagged cells ( `list1` )
    unsigned nchk;                                       ///< the cells of their neighbourhoods ( `check` )
    unsigned nex;                                        ///< the cells of the exact path ( `exl` )
    unsigned nx;                                         ///< the faces out of ring 1 ( `extras` )
    unsigned exhausted;                                  ///< a cell of the exact path wider than its rings, or with too many vertices
    unsigned nbad;                                       ///< the cells under the floor ( `tau_limit` )
    unsigned nfell;                                      ///< those that fall at the `tau` tried
    unsigned nzbad;                                      ///< the zone certificate: the bad zones of the last table
    unsigned nrl;                                        ///< the cells that touch them ( `check` )
    unsigned nlive;                                      ///< those of them rebuilt ( not exact yet )
    unsigned nslot;                                      ///< the polygons in `ep` ( the rebuilt cells and the empty ones )
};

/// THE RING-1 CERTIFICATE ( `StencilKernel::certify_row` ): every positive edge k of cell i ( owner j ) must be edge opp( k ) of
/// cell j, owned by i, with the same endpoints; a cell that fails goes to `list1`
__global__ void __launch_bounds__( BLOCK ) certify1_kernel( Dims G, const double *vx, const double *vy, const signed char *ow,
                                                            unsigned char *flag1, int *list1, Counts *cnt ) {
    const SI nn = G.nn(), i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= nn )
        return;
    const Tab<1> &T = c_tab1;                            // ( constant memory: a constexpr local here was copied to local memory )
    bool bad = false;
#pragma unroll
    for ( int k = 0; k < 8; ++k ) {
        const int km = ( k + 7 ) % 8, q = T.opp[ k ], qm = ( q + 7 ) % 8;
        if ( ow[ k * nn + i ] < 0 )                      // ( ring 1: the owner of edge k is offset k, or the box )
            continue;
        const double ivx = vx[ k * nn + i ], ivy = vy[ k * nn + i ], imx = vx[ km * nn + i ], imy = vy[ km * nn + i ];
        if ( fabs( ivx - imx ) + fabs( ivy - imy ) <= TOL )
            continue;
        const int dx = T.off_x[ k ], dy = T.off_y[ k ];
        const SI j = i + SI( dx ) * G.nb + dy;
        const bool same = ow[ q * nn + j ] == T.back[ k ]
            && fabs( imx - vx[ q * nn + j ] - dx ) <= TOL && fabs( imy - vy[ q * nn + j ] - dy ) <= TOL
            && fabs( ivx - vx[ qm * nn + j ] - dx ) <= TOL && fabs( ivy - vy[ qm * nn + j ] - dy ) <= TOL;
        bad |= ! same;
    }
    flag1[ i ] = bad;
    if ( bad )
        list1[ atomicAdd( &cnt->n1, 1u ) ] = int( i );
}

/// the ring-2 planes of the flagged cells, at their place in `list1` ( `pos2` )
struct Planes2 {
    double      *vx = nullptr, *vy = nullptr;
    signed char *ow = nullptr;
    SI           cap = 0;
};

__global__ void __launch_bounds__( BLOCK ) ring2_kernel( Dims G, const double *psi, const int *list1, SI n1, Planes2 p2, int *pos2 ) {
    const SI p = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( p >= n1 )
        return;
    const int i = list1[ p ];
    double px[ 16 ], py[ 16 ];
    signed char o[ 16 ];
    stencil<2>( c_tab2, G, psi, i / G.nb, i % G.nb, px, py, o );
    for ( int k = 0; k < 16; ++k ) { p2.vx[ k * p2.cap + p ] = px[ k ]; p2.vy[ k * p2.cap + p ] = py[ k ]; p2.ow[ k * p2.cap + p ] = o[ k ]; }
    pos2[ i ] = int( p );
}

/// the 3 x 3 neighbourhoods of the flagged cells, each cell once ( `mark` ), into `check`
__global__ void __launch_bounds__( BLOCK ) neighbourhood_kernel( Dims G, const int *list1, SI n1, unsigned *mark, int *check, Counts *cnt ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= 9 * n1 )
        return;
    const int i = list1[ q / 9 ], d = int( q % 9 ), a = i / G.nb + d / 3 - 1, b = i % G.nb + d % 3 - 1;
    if ( ! G.in( a, b ) )
        return;
    const int j = a * G.nb + b;
    if ( atomicExch( &mark[ j ], 1u ) == 0u )
        check[ atomicAdd( &cnt->nchk, 1u ) ] = j;
}

/// what a cell's planes are, ring 1 or ring 2 as `flag1` says
struct RingView {
    const double *vx, *vy;
    const signed char *ow;
    SI plane, at;                                        ///< `vx[ k * plane + at ]`
    bool l2;
};

__device__ __forceinline__ RingView ring_of( SI i, SI nn, const unsigned char *flag1, const double *vx1, const double *vy1, const signed char *ow1,
                                             const Planes2 &p2, const int *pos2 ) {
    if ( flag1[ i ] ) return RingView{ p2.vx, p2.vy, p2.ow, p2.cap, SI( pos2[ i ] ), true };
    return RingView{ vx1, vy1, ow1, nn, i, false };
}

/// THE CROSS-LEVEL CERTIFICATE of cell i ( `Evaluator::cell_ok` ): its positive edges seen from their owners, whatever ring each
/// side was built with
__device__ bool cell_ok( Dims G, SI i, const unsigned char *flag1, const double *vx1, const double *vy1, const signed char *ow1,
                         const Planes2 &p2, const int *pos2 ) {
    const SI nn = G.nn();
    const RingView ri = ring_of( i, nn, flag1, vx1, vy1, ow1, p2, pos2 );
    const int D = ri.l2 ? 16 : 8;
    for ( int k = 0; k < D; ++k ) {
        const int km = ( k + D - 1 ) % D, o = ri.ow[ k * ri.plane + ri.at ];
        const double ex = ri.vx[ k * ri.plane + ri.at ] - ri.vx[ km * ri.plane + ri.at ], ey = ri.vy[ k * ri.plane + ri.at ] - ri.vy[ km * ri.plane + ri.at ];
        if ( o < 0 || fabs( ex ) + fabs( ey ) <= TOL )
            continue;
        const int dx = ri.l2 ? c_tab2.off_x[ o ] : c_tab1.off_x[ o ], dy = ri.l2 ? c_tab2.off_y[ o ] : c_tab1.off_y[ o ];
        const SI j = i + SI( dx ) * G.nb + dy;
        const RingView rj = ring_of( j, nn, flag1, vx1, vy1, ow1, p2, pos2 );
        const int ndx = -int( ri.l2 ? c_tab2.dir_x[ k ] : c_tab1.dir_x[ k ] ), ndy = -int( ri.l2 ? c_tab2.dir_y[ k ] : c_tab1.dir_y[ k ] );
        const int q = rj.l2 ? c_tab2.dir_of[ ( ndx + 2 ) * 5 + ndy + 2 ] : c_tab1.dir_of[ ( ndx + 2 ) * 5 + ndy + 2 ];
        if ( q < 0 )
            return false;
        const int Dj = rj.l2 ? 16 : 8, qm = ( q + Dj - 1 ) % Dj;
        const int o2 = rj.ow[ q * rj.plane + rj.at ];
        if ( o2 < 0 )
            return false;
        if ( ( rj.l2 ? c_tab2.off_x[ o2 ] : c_tab1.off_x[ o2 ] ) != -dx || ( rj.l2 ? c_tab2.off_y[ o2 ] : c_tab1.off_y[ o2 ] ) != -dy )
            return false;
        if ( fabs( ri.vx[ km * ri.plane + ri.at ] - rj.vx[ q * rj.plane + rj.at ] - dx ) > TOL || fabs( ri.vy[ km * ri.plane + ri.at ] - rj.vy[ q * rj.plane + rj.at ] - dy ) > TOL )
            return false;
        if ( fabs( ri.vx[ k * ri.plane + ri.at ] - rj.vx[ qm * rj.plane + rj.at ] - dx ) > TOL || fabs( ri.vy[ k * ri.plane + ri.at ] - rj.vy[ qm * rj.plane + rj.at ] - dy ) > TOL )
            return false;
    }
    return true;
}

__global__ void __launch_bounds__( BLOCK ) cell_ok_kernel( Dims G, const int *check, SI nchk, const unsigned char *flag1, const double *vx1, const double *vy1,
                                                           const signed char *ow1, Planes2 p2, const int *pos2, unsigned char *flag2 ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= nchk )
        return;
    const int i = check[ q ];
    flag2[ i ] = ! cell_ok( G, i, flag1, vx1, vy1, ow1, p2, pos2 );
}

/// a ring-1 cell that fails the cross-level check takes the exact path too ( into `list1` ); the marks cleared
__global__ void __launch_bounds__( BLOCK ) promote_kernel( const int *check, SI nchk, unsigned *mark, const unsigned char *flag2, unsigned char *flag1,
                                                           int *list1, Counts *cnt ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= nchk )
        return;
    const int i = check[ q ];
    mark[ i ] = 0u;
    if ( flag2[ i ] && ! flag1[ i ] ) {
        flag1[ i ] = 1;
        list1[ atomicAdd( &cnt->n1, 1u ) ] = i;
    }
}

/// the cells of the exact path ( flagged twice ), into `exl` ( `expos`: their place there )
__global__ void __launch_bounds__( BLOCK ) exact_list_kernel( const int *list1, const Counts *cnt, const unsigned char *flag2, int *exl, int *expos, Counts *cnt_out ) {
    const SI n1 = cnt->n1;
    for ( SI p = SI( blockIdx.x ) * BLOCK + threadIdx.x; p < n1; p += SI( gridDim.x ) * BLOCK ) {
        const int i = list1[ p ];
        if ( flag2[ i ] ) {
            const unsigned e = atomicAdd( &cnt_out->nex, 1u );
            exl[ e ] = i;
            expos[ i ] = int( e );
        }
    }
}

/// the polygons of the exact path: `px[ p * C + e ]`, edge e toward `nb[ p * C + e ]` ( -1: the box ), `n[ p ]` vertices
struct ExactPolys {
    double *px = nullptr, *py = nullptr;
    int    *nb = nullptr, *n = nullptr;
    SI      cap = 0;
};

/// the offsets of the exact path sorted by distance ( `ExactKernel`'s list )
struct ExactOffsets {
    const int    *ox = nullptr, *oy = nullptr;
    const double *nk = nullptr;
    int           nb = 0;
};

/// THE EXACT CELL ( `ExactKernel::clip` ): the box clipped by the neighbours by increasing distance, up to the security radius
__global__ void __launch_bounds__( BLOCK ) exact_kernel( Dims G, const double *psi, const double *pmax_, const int *exl, SI nex, ExactOffsets eo,
                                                         ExactPolys ep, Counts *cnt ) {
    const SI p = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( p >= nex )
        return;
    const int i = exl[ p ], a = i / G.nb, b = i % G.nb;
    const double pmax = *pmax_;
    double px[ C ], py[ C ], qx[ C ], qy[ C ], s[ C ];
    int pl[ C ], ql[ C ];
    int n = 4;
    px[ 0 ] = -a - 0.5;    py[ 0 ] = -b - 0.5;    pl[ 0 ] = -1;
    px[ 1 ] = G.ha - 0.5 - a; py[ 1 ] = -b - 0.5;    pl[ 1 ] = -1;
    px[ 2 ] = G.ha - 0.5 - a; py[ 2 ] = G.hb - 0.5 - b; pl[ 2 ] = -1;
    px[ 3 ] = -a - 0.5;    py[ 3 ] = G.hb - 0.5 - b; pl[ 3 ] = -1;
    const double pi = psi[ i ];
    double R2 = 0;
    for ( int e = 0; e < n; ++e ) R2 = fmax( R2, px[ e ] * px[ e ] + py[ e ] * py[ e ] );
    bool done = false;
    for ( int o = 0; o < eo.nb; ++o ) {
        const double R = sqrt( R2 ), k = eo.nk[ o ];
        if ( k >= R && k * k - 2 * k * R + pi - pmax > 0 ) { done = true; break; }
        if ( n + 1 >= C ) break;                         // ( a cut adds one vertex at most )
        const int na = a + eo.ox[ o ], nb = b + eo.oy[ o ];
        if ( ! G.in( na, nb ) )
            continue;
        const double kx = eo.ox[ o ], ky = eo.oy[ o ];
        const double c = ( kx * kx + ky * ky + ( pi - psi[ SI( na ) * G.nb + nb ] ) ) / 2;
        bool out = false;
        for ( int e = 0; e < n; ++e ) { s[ e ] = kx * px[ e ] + ky * py[ e ] - c; out |= s[ e ] > 0; }
        if ( ! out )
            continue;
        int m = 0;
        for ( int e = 0; e < n && m < C - 1; ++e ) {
            const int f = e + 1 == n ? 0 : e + 1;
            if ( s[ e ] <= 0 ) {
                qx[ m ] = px[ e ]; qy[ m ] = py[ e ]; ql[ m++ ] = pl[ e ];
                if ( s[ f ] > 0 ) {
                    const double t = s[ e ] / ( s[ e ] - s[ f ] );
                    qx[ m ] = px[ e ] + t * ( px[ f ] - px[ e ] ); qy[ m ] = py[ e ] + t * ( py[ f ] - py[ e ] ); ql[ m++ ] = o;
                }
            } else if ( s[ f ] <= 0 ) {
                const double t = s[ e ] / ( s[ e ] - s[ f ] );
                qx[ m ] = px[ e ] + t * ( px[ f ] - px[ e ] ); qy[ m ] = py[ e ] + t * ( py[ f ] - py[ e ] ); ql[ m++ ] = pl[ e ];
            }
        }
        n = m;
        R2 = 0;
        for ( int e = 0; e < n; ++e ) { px[ e ] = qx[ e ]; py[ e ] = qy[ e ]; pl[ e ] = ql[ e ]; R2 = fmax( R2, px[ e ] * px[ e ] + py[ e ] * py[ e ] ); }
        if ( n == 0 ) { done = true; break; }
    }
    if ( ! done )
        atomicOr( &cnt->exhausted, 1u );
    ep.n[ p ] = n;
    for ( int e = 0; e < n; ++e ) {
        ep.px[ p * C + e ] = px[ e ];
        ep.py[ p * C + e ] = py[ e ];
        ep.nb[ p * C + e ] = pl[ e ] < 0 ? -1 : i + eo.ox[ pl[ e ] ] * G.nb + eo.oy[ pl[ e ] ];
    }
}

/// THE POLYGON OF A FLAGGED CELL ( relative to its seed ): vertex e, edge e from vertex e to e+1 toward `nbr[ e ]` ( -1: the box );
/// the exact path's or the ring-2 planes', as the certificates decided ( `Evaluator::polygon` )
__device__ __forceinline__ int flagged_polygon( Dims G, int i, const unsigned char *flag2, const int *pos2, const int *expos, const Planes2 &p2,
                                                const ExactPolys &ep, double *px, double *py, int *nbr ) {
    if ( flag2[ i ] ) {
        const SI p = expos[ i ];
        const int n = ep.n[ p ];
        for ( int e = 0; e < n; ++e ) { px[ e ] = ep.px[ p * C + e ]; py[ e ] = ep.py[ p * C + e ]; nbr[ e ] = ep.nb[ p * C + e ]; }
        return n;
    }
    const SI p = pos2[ i ];
    for ( int e = 0; e < 16; ++e ) {
        const int v = ( e + 15 ) % 16;                   // ( vertex e = plane vertex e - 1: edge e is direction e )
        px[ e ] = p2.vx[ v * p2.cap + p ];
        py[ e ] = p2.vy[ v * p2.cap + p ];
        const int o = p2.ow[ e * p2.cap + p ];
        nbr[ e ] = o < 0 ? -1 : i + c_tab2.off_x[ o ] * G.nb + c_tab2.off_y[ o ];
    }
    return 16;
}

// ================================================================================================
// THE ZONE CERTIFICATE ( `grid/GridNewton2D.h::Evaluator::geometry_zones` ): a cell built from fewer seeds contains the true one,
// so on a zone Z of the grid E_Z = sum_i |C_i n Z| - |Z| >= 0, and E_Z = 0 proves every cell exact in Z -- no radius of security, no
// psi_max. Ring 1 on every cell ( ring 2 on those the local certificate flags: a guess ) fills a table of `ZONE0`-pixel zones; the
// cells that touch a bad zone are rebuilt with the seeds within twice their radius ( into `ep` ) and fill a table of the halves of
// the bad zones, and so on until no zone is bad. Past the rings of `eo`, the exact clipping with psi_max, once. The tables are
// dense ( a zone per place of the grid of side s ), summed by atomics: the order of the sums changes from a run to the next, so may
// a decision at the tolerance -- which cells are rebuilt, not what they are.
// ================================================================================================
constexpr int ZONE0 = 8;                                 ///< the side of the zones of the first table, in pixels
constexpr int ZMIN  = 1;                                 ///< the zones halve down to this side

/// THE AREA OF A POLYGON INSIDE A BOX, streamed: its vertices go through the four clips of Sutherland-Hodgman one after the other and
/// the last one feeds a shoelace, with no array ( a polygon of the exact path may have 128 vertices: arrays of them in every thread
/// cost the card its local memory ). The frame is centred on the box.
struct RectClip {
    double x0, x1, y0, y1;
    double fx[ 5 ], fy[ 5 ], qx[ 5 ], qy[ 5 ];           ///< per stage ( 4: the shoelace ): its first vertex, its previous one
    bool   started[ 5 ] = { false, false, false, false, false };
    double area = 0;
    // ( stage K keeps kx x + ky y <= c: x >= x0, x <= x1, y >= y0, y <= y1; the stages are templates, so the indices fold and
    // nothing goes to the stack )
    template<int K> __device__ double side( double x, double y ) const {
        if constexpr ( K == 0 ) return x0 - x; else if constexpr ( K == 1 ) return x - x1; else if constexpr ( K == 2 ) return y0 - y; else return y - y1;
    }
    template<int K> __device__ void edge( double ax, double ay, double bx, double by ) {
        const double s0 = side<K>( ax, ay ), s1 = side<K>( bx, by );
        if ( ( s0 <= 0 ) != ( s1 <= 0 ) ) { const double u = s0 / ( s0 - s1 ); push<K + 1>( ax + u * ( bx - ax ), ay + u * ( by - ay ) ); }
        if ( s1 <= 0 ) push<K + 1>( bx, by );
    }
    template<int K> __device__ void push( double x, double y ) {
        if constexpr ( K == 4 ) {
            if ( ! started[ 4 ] ) { started[ 4 ] = true; fx[ 4 ] = x; fy[ 4 ] = y; }
            else area += qx[ 4 ] * y - qy[ 4 ] * x;
            qx[ 4 ] = x; qy[ 4 ] = y;
        } else {
            if ( ! started[ K ] ) { started[ K ] = true; fx[ K ] = x; fy[ K ] = y; qx[ K ] = x; qy[ K ] = y; return; }
            const double px = qx[ K ], py = qy[ K ];
            qx[ K ] = x; qy[ K ] = y;
            edge<K>( px, py, x, y );
        }
    }
    __device__ double close() {
        if ( started[ 0 ] ) edge<0>( qx[ 0 ], qy[ 0 ], fx[ 0 ], fy[ 0 ] );
        if ( started[ 1 ] ) edge<1>( qx[ 1 ], qy[ 1 ], fx[ 1 ], fy[ 1 ] );
        if ( started[ 2 ] ) edge<2>( qx[ 2 ], qy[ 2 ], fx[ 2 ], fy[ 2 ] );
        if ( started[ 3 ] ) edge<3>( qx[ 3 ], qy[ 3 ], fx[ 3 ], fy[ 3 ] );
        if ( started[ 4 ] ) area += qx[ 4 ] * fy[ 4 ] - qy[ 4 ] * fx[ 4 ];
        return area / 2;
    }
};

/// the area of the polygon ( vertex e: `vert( e, x, y )`, n of them ) inside the box [ x0, x1 ] x [ y0, y1 ] ( same frame )
template<class V>
__device__ __forceinline__ double rect_area( const V &vert, auto nv, double x0, double x1, double y0, double y1 ) {
    const int n = nv;                                    // ( `std::integral_constant`: the loop unrolled, the vertices stay in registers )
    const double cx = ( x0 + x1 ) / 2, cy = ( y0 + y1 ) / 2;
    RectClip rc{ x0 - cx, x1 - cx, y0 - cy, y1 - cy };
#pragma unroll
    for ( int e = 0; e < n; ++e ) { double x, y; vert( e, x, y ); rc.push<0>( x - cx, y - cy ); }
    return rc.close();
}

/// the zones of a table: side `s`, `nza x nzb` of them ( `z = u nzb + v` ); a zone counts when its parent ( side `s * ratio` ) is bad
/// in `mask` ( null: all; `mask_nzb` zones per row )
struct ZoneTable {
    double s;
    int nza, nzb;
    const unsigned char *mask;
    int mask_nzb, ratio;
    double *E;                                           ///< `E[ 2 z ]` the sum of the pieces, `E[ 2 z + 1 ]` the squares of their tolerances
    __device__ bool in( int u, int v ) const { return ! mask || mask[ SI( u / ratio ) * mask_nzb + v / ratio ]; }
    __device__ int zof( double x, int nz ) const { const int u = int( floor( ( x + 0.5 ) * ( 1 / s ) ) ); return u < 0 ? 0 : u >= nz ? nz - 1 : u; }   // ( s: a power of two, its inverse exact )
    /// the zones of side `s` over the box of `G` ( s an integer: ceil( ha / s ) = ceil( na / s ) )
    static int count( int n, int s ) { return ( n + s - 1 ) / s; }
};

/// the pieces of a cell ( n vertices `vert( e, x, y )`, relative to its seed `i` ) in the zones of `zt` it meets; its box into `bx`. A
/// cell in one zone only, when `defer`, gives its piece back ( `z0`, `pc0`, `tz0` ) instead of adding it
template<class V>
__device__ __forceinline__ void cell_pieces( Dims G, SI i, const V &vert, auto nv, const ZoneTable &zt, float *bx, bool defer,
                                             SI &z0, double &pc0, double &tz0, double seed_reach ) {
    const int n = nv;                                    // ( `std::integral_constant` for ring 1: unrolled, the polygon in registers )
    const int a = int( i ) / G.nb, b = int( i ) - a * G.nb;   // ( 32-bit: a 64-bit division is emulated on the card )
    double bb0 = 1e300, bb1 = -1e300, bb2 = 1e300, bb3 = -1e300, ar = 0, x0, y0;
    vert( 0, x0, y0 );
    double x = x0, y = y0;
#pragma unroll
    for ( int e = 0; e < n; ++e ) {
        double xn = x0, yn = y0;
        if ( e + 1 < n ) vert( e + 1, xn, yn );
        bb0 = fmin( bb0, x ); bb1 = fmax( bb1, x ); bb2 = fmin( bb2, y ); bb3 = fmax( bb3, y );
        ar += x * yn - y * xn;
        x = xn; y = yn;
    }
    ar /= 2;
    bb0 += a; bb1 += a; bb2 += b; bb3 += b;
    // ( a cell that only touches a zone line, past it by rounding, is in one zone: the pixel cells of a grid end on the lines of the
    // zones; what it leaves out, 1e-13 times its height, is below what the tolerance of the zone lets pass )
    const double sn = 1e-13;
    // ( its box, kept in floats rounded outward: what tells the next rounds which zones it meets )
    bx[ 4 * i ] = __double2float_rd( bb0 + sn ); bx[ 4 * i + 1 ] = __double2float_ru( bb1 - sn );
    bx[ 4 * i + 2 ] = __double2float_rd( bb2 + sn ); bx[ 4 * i + 3 ] = __double2float_ru( bb3 - sn );
    const double lo = -0.5, hia = G.ha - 0.5, hib = G.hb - 0.5, s = zt.s;
    const int u0 = zt.zof( bb0 + sn, zt.nza ), u1 = zt.zof( bb1 - sn, zt.nza ), v0 = zt.zof( bb2 + sn, zt.nzb ), v1 = zt.zof( bb3 - sn, zt.nzb );
    // ( over 2 x 2 zones at most: the pieces by differences of the parts in x <= X, y <= Y, X and Y the lines between them )
    const bool small = u1 - u0 <= 1 && v1 - v0 <= 1 && ! ( u0 == u1 && v0 == v1 );
    double AL = 0, AB = 0, ALB = 0;
    if ( small ) {
        const double X = lo + ( u0 + 1 ) * s - a, Y = lo + ( v0 + 1 ) * s - b;
        if ( u1 > u0 && v1 > v0 ) { AL = quad_area<true,false>( vert, nv, X, Y ); AB = quad_area<false,true>( vert, nv, X, Y ); ALB = quad_area<true,true>( vert, nv, X, Y ); }
        else if ( u1 > u0 ) AL = quad_area<true,false>( vert, nv, X, Y );
        else AB = quad_area<false,true>( vert, nv, X, Y );
    }
    for ( int u = u0; u <= u1; ++u )
        for ( int v = v0; v <= v1; ++v ) {
            if ( ! zt.in( u, v ) )
                continue;
            const double r0 = lo + u * s, r1 = fmin( hia, lo + ( u + 1 ) * s ), r2 = lo + v * s, r3 = fmin( hib, lo + ( v + 1 ) * s );
            const bool one = u0 == u1 && v0 == v1;
            double pc;
            if ( one ) pc = ar;
            else if ( small ) {
                const bool lu = u == u0, lv = v == v0;
                if ( u1 > u0 && v1 > v0 ) pc = lu ? ( lv ? ALB : AL - ALB ) : ( lv ? AB - ALB : ar - AL - AB + ALB );
                else if ( u1 > u0 ) pc = lu ? AL : ar - AL;
                else pc = lv ? AB : ar - AB;
            } else
                pc = rect_area( vert, nv, r0 - a, r1 - a, r2 - b, r3 - b );
            const double cx = ( r0 + r1 ) / 2, cy = ( r2 + r3 ) / 2;
            // ( the rounding: the edges move by ~ eps ( reach + seed_reach ), reach the distance to the centre of the zone ( the
            // clipping by its lines ), seed_reach the distance from the seed ( the vertices are relative to it, from offsets
            // ( |k|^2 + ( psi_i - psi_j ) ) / 2 ~ k . x ); along the perimeter of the cell, bounded by its box: `ZoneCertificate.h` )
            const double reach = fmax( fmax( fabs( bb0 - cx ), fabs( bb1 - cx ) ), fmax( fabs( bb2 - cy ), fabs( bb3 - cy ) ) ) + seed_reach;
            const double tol = zone_piece_tol( reach, ( bb1 - bb0 ) + ( bb3 - bb2 ), 1.0 ), bound = tol * tol;
            const SI z = SI( u ) * zt.nzb + v;
            if ( defer && one ) { z0 = z; pc0 = pc; tz0 = bound; continue; }
            atomicAdd( &zt.E[ 2 * z ], pc );
            atomicAdd( &zt.E[ 2 * z + 1 ], bound );
        }
}

/// the bad zones of a table ( `bad`, dense ), counted
__global__ void __launch_bounds__( BLOCK ) zone_bad_kernel( Dims G, ZoneTable zt, unsigned char *bad, Counts *cnt ) {
    const SI z = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( z >= SI( zt.nza ) * zt.nzb )
        return;
    const int u = int( z / zt.nzb ), v = int( z % zt.nzb );
    bool b = false;
    if ( zt.in( u, v ) ) {
        const double lo = -0.5, hia = G.ha - 0.5, hib = G.hb - 0.5;
        const double r0 = lo + u * zt.s, r1 = fmin( hia, lo + ( u + 1 ) * zt.s ), r2 = lo + v * zt.s, r3 = fmin( hib, lo + ( v + 1 ) * zt.s );
        const double az = ( r1 - r0 ) * ( r3 - r2 );
        b = zt.E[ 2 * z ] - az > zone_tolerance<2>( zt.E[ 2 * z + 1 ], az, zone_area_c( true ) );   // ( `ZoneCertificate.h`, as the CPU's )
    }
    bad[ z ] = b;
    if ( b )
        atomicAdd( &cnt->nzbad, 1u );
}

/// the cells whose box ( `bx`, kept by the tables ) meets a bad zone, into `rl`
__global__ void __launch_bounds__( BLOCK ) zone_touch_kernel( Dims G, const float *bx, double s, int nza, int nzb, const unsigned char *bad, int *rl, Counts *cnt ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= G.nn() || bx[ 4 * i ] > bx[ 4 * i + 1 ] )   // ( an empty cell: an inverted box )
        return;
    const double is = 1 / s;
    auto zof = [&]( double x, int nz ) { const int u = int( floor( ( x + 0.5 ) * is ) ); return u < 0 ? 0 : u >= nz ? nz - 1 : u; };
    const int u0 = zof( bx[ 4 * i ], nza ), u1 = zof( bx[ 4 * i + 1 ], nza ), v0 = zof( bx[ 4 * i + 2 ], nzb ), v1 = zof( bx[ 4 * i + 3 ], nzb );
    for ( int u = u0; u <= u1; ++u )
        for ( int v = v0; v <= v1; ++v )
            if ( bad[ SI( u ) * nzb + v ] ) { rl[ atomicAdd( &cnt->nrl, 1u ) ] = int( i ); return; }
}

/// THE CELL OF SEED i AT LEVEL lv, relative to its seed, edge e toward `nbr[ e ]` ( -1: the box ): 1 the ring-1 stencil, 2.. the seeds
/// within sqrt( 2 ) 2^( lv - 1 ) clipped from the box, 255 the exact clipping with psi_max ( `pmax` ). False when it outgrows `CR`
/// vertices, or the exact path its rings
template<int CR>
__device__ bool build_cell( Dims G, const double *psi, double pmax, const ExactOffsets &eo, int rb, int i, int lv, double *px, double *py, int *nbr, int &n ) {
    const int a = i / G.nb, b = i - a * G.nb;
    if ( lv <= 1 ) {
        double vx[ 8 ], vy[ 8 ];
        signed char o[ 8 ];
        stencil1( G, psi, a, b, vx, vy, o );
        n = 8;
        for ( int e = 0; e < 8; ++e ) {
            px[ e ] = vx[ ( e + 7 ) & 7 ]; py[ e ] = vy[ ( e + 7 ) & 7 ];
            nbr[ e ] = o[ e ] < 0 ? -1 : i + c_tab1.off_x[ o[ e ] ] * G.nb + c_tab1.off_y[ o[ e ] ];
        }
        return true;
    }
    const bool last = lv == 255;
    int nmax = eo.nb;
    if ( ! last ) {                                      // ( the offsets within R: `eo` sorted by distance )
        const double R = 1.4142135623730951 * double( 1 << ( lv - 1 < 20 ? lv - 1 : 20 ) );
        int lo = 0, hi = eo.nb;
        while ( lo < hi ) { const int m = ( lo + hi ) / 2; if ( eo.nk[ m ] <= R * ( 1 + 1e-12 ) ) lo = m + 1; else hi = m; }
        nmax = lo;
    }
    const double pi = psi[ i ];
    double qx[ CR ], qy[ CR ];
    int ql[ CR ];
    n = 4;
    px[ 0 ] = -a - 0.5;    py[ 0 ] = -b - 0.5;    nbr[ 0 ] = -1;
    px[ 1 ] = G.ha - 0.5 - a; py[ 1 ] = -b - 0.5;    nbr[ 1 ] = -1;
    px[ 2 ] = G.ha - 0.5 - a; py[ 2 ] = G.hb - 0.5 - b; nbr[ 2 ] = -1;
    px[ 3 ] = -a - 0.5;    py[ 3 ] = G.hb - 0.5 - b; nbr[ 3 ] = -1;
    double R2 = 0;
    for ( int e = 0; e < n; ++e ) R2 = fmax( R2, px[ e ] * px[ e ] + py[ e ] * py[ e ] );
    bool done = ! last;
    for ( int o = 0; o < nmax; ++o ) {
        if ( last ) {
            const double Rc = sqrt( R2 ), k = eo.nk[ o ];
            if ( k >= Rc && k * k - 2 * k * Rc + pi - pmax > 0 ) { done = true; break; }
        }
        if ( n + 1 >= CR ) { done = false; break; }
        const int na = a + eo.ox[ o ], nb = b + eo.oy[ o ];
        if ( ! G.in( na, nb ) )
            continue;
        const double kx = eo.ox[ o ], ky = eo.oy[ o ];
        const double c = ( kx * kx + ky * ky + ( pi - psi[ SI( na ) * G.nb + nb ] ) ) / 2;
        bool out = false;
        for ( int e = 0; e < n; ++e ) out |= kx * px[ e ] + ky * py[ e ] - c > 0;
        if ( ! out )
            continue;
        const int j = na * G.nb + nb;
        int m = 0;
        for ( int e = 0; e < n && m < CR - 1; ++e ) {   // ( the signs computed again: no array of them )
            const int f = e + 1 == n ? 0 : e + 1;
            const double se = kx * px[ e ] + ky * py[ e ] - c, sf = kx * px[ f ] + ky * py[ f ] - c;
            if ( se <= 0 ) {
                qx[ m ] = px[ e ]; qy[ m ] = py[ e ]; ql[ m++ ] = nbr[ e ];
                if ( sf > 0 ) { const double t = se / ( se - sf ); qx[ m ] = px[ e ] + t * ( px[ f ] - px[ e ] ); qy[ m ] = py[ e ] + t * ( py[ f ] - py[ e ] ); ql[ m++ ] = j; }
            } else if ( sf <= 0 ) {
                const double t = se / ( se - sf ); qx[ m ] = px[ e ] + t * ( px[ f ] - px[ e ] ); qy[ m ] = py[ e ] + t * ( py[ f ] - py[ e ] ); ql[ m++ ] = nbr[ e ];
            }
        }
        n = m;
        R2 = 0;
        for ( int e = 0; e < n; ++e ) { px[ e ] = qx[ e ]; py[ e ] = qy[ e ]; nbr[ e ] = ql[ e ]; R2 = fmax( R2, px[ e ] * px[ e ] + py[ e ] * py[ e ] ); }
        if ( n == 0 ) { done = true; break; }
    }
    return done;
}

/// the level after lv: ring 1 -> the seeds within 2 sqrt( 2 ) -> ... ; past the rings of `eo` ( `rb` ), the exact path ( 255, kept )
__device__ __forceinline__ int next_level( int lv, int rb ) {
    if ( lv == 255 ) return 255;
    const int nl = ( lv < 1 ? 1 : lv ) + 1;
    return 1.4142135623730951 * double( 1 << ( nl - 1 < 20 ? nl - 1 : 20 ) ) > rb ? 255 : nl;
}

// ================================================================================================
// the densities, in the index units of a level ( `rho_idx( u ) = Na Nb h^2 rho( x )`, the area of the box times rho, `x = o + h_n ( u + 1/2 )` )
// ================================================================================================
struct GUnit  { static constexpr bool exact = true; };
struct GImage { static constexpr bool exact = false; DensImage im; };
struct GGauss { static constexpr bool exact = false; DensGauss g; };

struct GImage1 { static constexpr bool exact = false; DensImage1 im; };

/// the prefixes of a row ( `DensImage1::p`, `Density2D.cuh::image1_prefix_row` )
__global__ void __launch_bounds__( BLOCK ) grid_image1_prefix( SI nx, SI ny, const double *kx, const double *c, double *p ) {
    const SI j = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( j < ny )
        image1_prefix_row( nx, ny, j, kx, c, p );
}

/// ONE EDGE of the image ( `Density2D.cuh::image_edge` ), but an edge ALONG a line of the pixels takes the pixels on the side of its
/// cell ( the left of the walk: the cells are counterclockwise ) for `int rho ds`, as the CPU does -- `floor` takes the right or the
/// upper one, and the two faces of a pixel's edge would then both see the same pixel ( the mean the laplacian makes of them would
/// not be the CPU's ). The mass is the same either way ( `F0` is continuous across a column; a row's edge has `dY = 0` ).
template<bool MOM>
__device__ __forceinline__ double grid_image_edge( const DensImage &im, ImageRefs &ref, double X0, double Y0, double X1, double Y1, DensSums &acc ) {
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
    if ( du == 0 && dw > 0 && u0 == floor( u0 ) ) { i = SI( u0 ) - 1; i = i < 0 ? 0 : ( i >= im.nx ? im.nx - 1 : i ); }
    if ( dw == 0 && du < 0 && w0 == floor( w0 ) ) { j = SI( w0 ) - 1; j = j < 0 ? 0 : ( j >= im.ny ? im.ny - 1 : j ); }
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
        acc.m += dt * dY * ( im.s0[ o ] - ref.r0 + v * 0.5 * ( ( Xp - bx ) + ( Xc - bx ) ) );
        line += dt * L * v;
        if constexpr ( MOM ) {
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

/// THE INTEGRALS OF A CELL of seed `( sa, sb )`: `edges( f )` visits its edges `f( e, ax, ay, bx, by )` in order ( seed's frame,
/// counterclockwise ), `face( e, int rho ds )` gets each edge's line integral; returns the mass and, for `MOM`, the moments about
/// the seed ( `mx`, `my`, `m2` )
template<bool MOM,class Edges,class Face>
__device__ __forceinline__ DensSums cell_sums( const GUnit &, double, double, const Edges &edges, Face &&face ) {
    DensSums r;
    edges( [&]( int e, double x0, double y0, double x1, double y1 ) {
        const double c = x0 * y1 - x1 * y0;
        r.m += c / 2;
        if constexpr ( MOM ) {
            r.mx += c * ( x0 + x1 ) / 6;
            r.my += c * ( y0 + y1 ) / 6;
            r.m2 += c * ( x0 * x0 + x0 * x1 + x1 * x1 + y0 * y0 + y0 * y1 + y1 * y1 ) / 12;
        }
        face( e, sqrt( ( x1 - x0 ) * ( x1 - x0 ) + ( y1 - y0 ) * ( y1 - y0 ) ) );
    } );
    return r;
}

template<bool MOM,class Edges,class Face>
__device__ __forceinline__ DensSums cell_sums( const GImage &d, double sa, double sb, const Edges &edges, Face &&face ) {
    DensSums acc;
    ImageRefs ref;
    double a2 = 0;
    const double Ox = sa - d.im.x0, Oy = sb - d.im.y0;
    edges( [&]( int e, double ax, double ay, double bx, double by ) {
        a2 += ax * by - bx * ay;
        face( e, grid_image_edge<MOM>( d.im, ref, Ox + ax, Oy + ay, Ox + bx, Oy + by, acc ) );
    } );
    return image_finish( d.im, acc, a2 < 0 ? -1.0 : 1.0, sa, sb );
}

template<bool MOM,class Edges,class Face>
__device__ __forceinline__ DensSums cell_sums( const GImage1 &d, double sa, double sb, const Edges &edges, Face &&face ) {
    DensSums acc;
    ImageRefs ref;
    double a2 = 0;
    const double Ox = sa - d.im.x0, Oy = sb - d.im.y0;
    edges( [&]( int e, double ax, double ay, double bx, double by ) {
        a2 += ax * by - bx * ay;
        face( e, image1_edge<MOM>( d.im, ref, Ox + ax, Oy + ay, Ox + bx, Oy + by, acc ) );
    } );
    // about the image's corner -> about the seed ( `image_finish` )
    const double sg = a2 < 0 ? -1.0 : 1.0, mx = sg * acc.mx, my = sg * acc.my, m2 = sg * acc.m2;
    DensSums r;
    r.m = sg * acc.m;
    r.mx = mx - Ox * r.m;
    r.my = my - Oy * r.m;
    r.m2 = m2 - 2 * ( Ox * mx + Oy * my ) + ( Ox * Ox + Oy * Oy ) * r.m;
    return r;
}

template<bool MOM,class Edges,class Face>
__device__ __forceinline__ DensSums cell_sums( const GGauss &d, double sa, double sb, const Edges &edges, Face &&face ) {
    DensSums acc;
    double a2 = 0;
    edges( [&]( int e, double ax, double ay, double bx, double by ) {
        a2 += ax * by - bx * ay;
        face( e, gauss_lines<MOM>( d.g, sa, sb, ax, ay, bx, by, acc ) );
    } );
    const double sg = a2 < 0 ? -1.0 : 1.0;
    DensSums r;
    r.mx = sg * acc.mx; r.my = sg * acc.my; r.m2 = sg * acc.m2;
    gauss_cell<MOM>( d.g, sa, sb, [&]( auto &&f ) { edges( [&]( int, double ax, double ay, double bx, double by ) { f( ax, ay, bx, by ); } ); }, r );
    return r;
}

/// the ring-1 polygon of cell i from the planes: vertex e = plane vertex e - 1, so that edge e is direction e
struct Ring1Poly {
    double px[ 8 ], py[ 8 ];
    signed char ow[ 8 ];
    __device__ __forceinline__ void load( SI nn, SI i, const double *vx, const double *vy, const signed char *ow1 ) {
#pragma unroll
        for ( int e = 0; e < 8; ++e ) {
            px[ e ] = vx[ ( ( e + 7 ) % 8 ) * nn + i ];
            py[ e ] = vy[ ( ( e + 7 ) % 8 ) * nn + i ];
            ow[ e ] = ow1[ e * nn + i ];
        }
    }
    template<class F>
    __device__ __forceinline__ void operator()( F &&f ) const {
#pragma unroll
        for ( int e = 0; e < 8; ++e ) f( e, px[ e ], py[ e ], px[ ( e + 1 ) % 8 ], py[ ( e + 1 ) % 8 ] );
    }
};

/// a ring-2 cell's planes, in registers ( the 16 directions of `c_tab2`: vertex e = plane vertex e - 1, edge e is direction e )
struct Ring2Poly {
    double px[ 16 ], py[ 16 ];
    signed char ow[ 16 ];
    __device__ __forceinline__ void load( const Planes2 &p2, SI p ) {
#pragma unroll
        for ( int e = 0; e < 16; ++e ) {
            px[ e ] = p2.vx[ SI( ( e + 15 ) % 16 ) * p2.cap + p ];
            py[ e ] = p2.vy[ SI( ( e + 15 ) % 16 ) * p2.cap + p ];
            ow[ e ] = p2.ow[ SI( e ) * p2.cap + p ];
        }
    }
    template<class F>
    __device__ __forceinline__ void operator()( F &&f ) const {
#pragma unroll
        for ( int e = 0; e < 16; ++e ) f( e, px[ e ], py[ e ], px[ ( e + 1 ) % 16 ], py[ ( e + 1 ) % 16 ] );
    }
};

/// a polygon of `n` vertices in local memory ( the flagged cells )
struct AnyPoly {
    const double *px, *py;
    int n;
    template<class F>
    __device__ __forceinline__ void operator()( F &&f ) const {
        for ( int e = 0; e < n; ++e ) { const int g = e + 1 == n ? 0 : e + 1; f( e, px[ e ], py[ e ], px[ g ], py[ g ] ); }
    }
};

/// the faces out of ring 1 ( ring-2 and exact cells ), `( i, j, w )`
struct Extras {
    int    *i = nullptr, *j = nullptr;
    double *w = nullptr;
    unsigned char *l = nullptr;                          ///< ( the zones: the level of the cell that wrote it -- a cell rebuilt later wrote again )
    SI      cap = 0;
};

/// THE RING-1 CELLS ( not flagged ): the mass, the weights toward the 8 neighbours ( `L / ( 2 |k| )` )
template<class Dn>
__global__ void __launch_bounds__( BLOCK ) integrate1_kernel( Dims G, Dn dens, const double *vx, const double *vy, const signed char *ow,
                                                              const unsigned char *flag1, double *mass, double *W ) {
    const SI nn = G.nn(), i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= nn || flag1[ i ] )
        return;
    constexpr Tab<1> T = make_tab<1>();
    Ring1Poly poly;
    poly.load( nn, i, vx, vy, ow );
    double w[ 8 ];
    const DensSums r = cell_sums<false>( dens, double( i / G.nb ), double( i % G.nb ), poly, [&]( int e, double line ) { w[ e ] = line; } );
    mass[ i ] = r.m;
#pragma unroll
    for ( int k = 0; k < 8; ++k ) W[ k * nn + i ] = poly.ow[ k ] >= 0 ? w[ k ] * 0.5 * T.dir_inv_norm[ k ] : 0.0;
}

/// THE RING-2 CELLS ( flagged, not rebuilt ): as `integrate1_kernel`, their 16 planes in registers; the faces out of ring 1 to `extras`
template<class Dn>
__global__ void __launch_bounds__( BLOCK ) integrate2_kernel( Dims G, Dn dens, const int *list1, SI n1, const unsigned char *flag2, const int *pos2,
                                                              Planes2 p2, double *mass, double *W, Extras ex, Counts *cnt ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= n1 )
        return;
    const int i = list1[ q ];
    if ( flag2[ i ] )
        return;
    const SI nn = G.nn();
    const int a = i / G.nb, b = i - a * G.nb;
    Ring2Poly poly;
    poly.load( p2, pos2[ i ] );
    double w[ 16 ];
    const DensSums r = cell_sums<false>( dens, double( a ), double( b ), poly, [&]( int e, double line ) { w[ e ] = line; } );
    mass[ i ] = r.m;
    double w1[ 8 ] = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
    for ( int e = 0; e < 16; ++e ) {
        const int o = poly.ow[ e ];
        if ( o < 0 || w[ e ] == 0 )
            continue;
        const int da = c_tab2.off_x[ o ], db = c_tab2.off_y[ o ];
        const double wf = w[ e ] * ( 0.5 / sqrt( c_tab2.off_sqn[ o ] ) );   // ( L / ( 2 |k| ), as the flagged path )
        const int k = ( da >= -1 && da <= 1 && db >= -1 && db <= 1 ) ? c_tab1.dir1[ ( da + 1 ) * 3 + db + 1 ] : -1;
        if ( k >= 0 ) { w1[ k ] += wf; continue; }
        const unsigned qx = atomicAdd( &cnt->nx, 1u );
        if ( qx < ex.cap ) { ex.i[ qx ] = i; ex.j[ qx ] = i + da * G.nb + db; ex.w[ qx ] = wf; }
    }
#pragma unroll
    for ( int k = 0; k < 8; ++k ) W[ k * nn + i ] = w1[ k ];
}

/// THE FLAGGED CELLS ( ring 2 or exact ): the mass, the weights toward the ring-1 neighbours in the planes, the others to `extras`
template<class Dn>
__global__ void __launch_bounds__( BLOCK ) integrate_flagged_kernel( Dims G, Dn dens, const int *list1, SI n1, const unsigned char *flag2, const int *pos2,
                                                                     const int *expos, Planes2 p2, ExactPolys ep, double *mass, double *W, Extras ex, Counts *cnt ) {
    const SI p = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( p >= n1 )
        return;
    const SI nn = G.nn();
    const int i = list1[ p ], a = i / G.nb, b = i % G.nb;
    if ( ! flag2[ i ] )                                  // ( ring 2: `integrate2_kernel` )
        return;
    double px[ C ], py[ C ];
    int nbr[ C ];
    const int n = flagged_polygon( G, i, flag2, pos2, expos, p2, ep, px, py, nbr );
    for ( int k = 0; k < 8; ++k ) W[ k * nn + i ] = 0;
    const DensSums r = cell_sums<false>( dens, double( a ), double( b ), AnyPoly{ px, py, n }, [&]( int e, double line ) {
        const int j = nbr[ e ];
        if ( j < 0 || line == 0 )
            return;
        const int da = j / G.nb - a, db = j % G.nb - b;
        const double w = line / ( 2 * sqrt( double( da * da + db * db ) ) );
        const int k = ( da >= -1 && da <= 1 && db >= -1 && db <= 1 ) ? c_tab1.dir1[ ( da + 1 ) * 3 + db + 1 ] : -1;
        if ( k >= 0 ) {
            W[ k * nn + i ] = w;
            return;
        }
        const unsigned q = atomicAdd( &cnt->nx, 1u );
        if ( q < ex.cap ) { ex.i[ q ] = i; ex.j[ q ] = j; ex.w[ q ] = w; }
    } );
    mass[ i ] = r.m;
}

/// THE SAME WEIGHT SEEN FROM BOTH SIDES ( `Evaluator::symmetrize` ): the mean of the two, for the densities whose faces are not
/// exact ( a face on the edge of a pixel )
__global__ void __launch_bounds__( BLOCK ) symmetrize_kernel( Dims G, double *W ) {
    const SI nn = G.nn(), i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= nn )
        return;
    // ( direction k + 4 is the opposite of k: each pair ( i, i + off_k ), k < 4, is visited once )
    for ( int k = 0; k < 4; ++k ) {
        const int a2 = int( i / G.nb ) + c_tab1.off_x[ k ], b2 = int( i % G.nb ) + c_tab1.off_y[ k ];
        if ( ! G.in( a2, b2 ) )
            continue;
        const SI j = SI( a2 ) * G.nb + b2;
        double &wi = W[ k * nn + i ], &wj = W[ ( k + 4 ) * nn + j ];
        wi = wj = ( wi + wj ) / 2;
    }
}

/// the moments of the cells ( relative to the seed, index units ): `bx`, `by` the barycentre, `m2` the second moment about the seed
template<class Dn>
__global__ void __launch_bounds__( BLOCK ) moments1_kernel( Dims G, Dn dens, const double *vx, const double *vy, const signed char *ow,
                                                            const unsigned char *flag1, double *bx, double *by, double *m2 ) {
    const SI nn = G.nn(), i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= nn || flag1[ i ] )
        return;
    Ring1Poly poly;
    poly.load( nn, i, vx, vy, ow );
    const DensSums r = cell_sums<true>( dens, double( i / G.nb ), double( i % G.nb ), poly, []( int, double ) {} );
    bx[ i ] = r.m > 0 ? r.mx / r.m : 0;
    by[ i ] = r.m > 0 ? r.my / r.m : 0;
    m2[ i ] = r.m2;
}

template<class Dn>
__global__ void __launch_bounds__( BLOCK ) moments_flagged_kernel( Dims G, Dn dens, const int *list1, SI n1, const unsigned char *flag2, const int *pos2,
                                                                   const int *expos, Planes2 p2, ExactPolys ep, double *bx, double *by, double *m2 ) {
    const SI p = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( p >= n1 )
        return;
    const int i = list1[ p ];
    double px[ C ], py[ C ];
    int nbr[ C ];
    const int n = flagged_polygon( G, i, flag2, pos2, expos, p2, ep, px, py, nbr );
    const DensSums r = cell_sums<true>( dens, double( i / G.nb ), double( i % G.nb ), AnyPoly{ px, py, n }, []( int, double ) {} );
    bx[ i ] = r.m > 0 ? r.mx / r.m : 0;
    by[ i ] = r.m > 0 ? r.my / r.m : 0;
    m2[ i ] = r.m2;
}

// ================================================================================================
// THE ZONE CERTIFICATE, FUSED: each cell built, integrated and added to the zones of its table in one go; what a cell keeps is its
// level ( `lvl` ) and its box ( floats ): its polygon is built again where it is needed ( the moments, the faces of the repair )
// ================================================================================================
__device__ __forceinline__ void empty_box( float *bx, SI i ) { bx[ 4 * i ] = 1.f; bx[ 4 * i + 1 ] = 0.f; }

/// the mass and the weights of H of a polygon cell ( toward the ring-1 neighbours in `W`, the others to `ex`, tagged `lv` )
template<class Dn>
__device__ __forceinline__ void integrate_poly( Dims G, const Dn &dens, int i, const double *px, const double *py, const int *nbr, int n, int lv,
                                                double *mass, double *W, Extras &ex, Counts *cnt ) {
    const SI nn = G.nn();
    const int a = i / G.nb, b = i - a * G.nb;
    for ( int k = 0; k < 8; ++k ) W[ k * nn + i ] = 0;
    if ( n < 3 ) { mass[ i ] = 0; return; }
    const DensSums r = cell_sums<false>( dens, double( a ), double( b ), AnyPoly{ px, py, n }, [&]( int e, double line ) {
        const int j = nbr[ e ];
        if ( j < 0 || line == 0 )
            return;
        const int da = j / G.nb - a, db = j % G.nb - b;
        const double w = line / ( 2 * sqrt( double( da * da + db * db ) ) );
        const int k = ( da >= -1 && da <= 1 && db >= -1 && db <= 1 ) ? c_tab1.dir1[ ( da + 1 ) * 3 + db + 1 ] : -1;
        if ( k >= 0 ) { W[ k * nn + i ] = w; return; }
        const unsigned q = atomicAdd( &cnt->nx, 1u );
        if ( q < ex.cap ) { ex.i[ q ] = i; ex.j[ q ] = j; ex.w[ q ] = w; ex.l[ q ] = ( unsigned char ) lv; }
    } );
    mass[ i ] = r.m;
}

/// RING 1 ON EVERY CELL, in registers: the stencil, the mass and the weights ( `integrate1_kernel` ), the pieces of the first table
/// ( 8 cells of a row in one zone: one atomic ), the box; an inverted cell is empty ( mass 0, an inverted box )
template<class Dn>
__global__ void __launch_bounds__( BLOCK ) zones1_kernel( Dims G, Dn dens, const double *psi, ZoneTable zt, float *bx, double *mass, double *W,
                                                          int *pred, Counts *cnt, int f32 ) {
    const SI nn = G.nn(), i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    const unsigned lane = threadIdx.x & 31;
    double pc0 = 0, tz0 = 0;
    SI z0 = -1;
    if ( i < nn ) {
        const int a = int( i ) / G.nb, b = int( i ) - a * G.nb;
        double vx[ 8 ], vy[ 8 ];
        signed char o[ 8 ];
        stencil1( G, psi, a, b, vx, vy, o );
        Ring1Poly poly;
        double sc = 1;
#pragma unroll
        for ( int e = 0; e < 8; ++e ) {
            poly.px[ e ] = vx[ ( e + 7 ) & 7 ]; poly.py[ e ] = vy[ ( e + 7 ) & 7 ]; poly.ow[ e ] = o[ e ];
            sc = fmax( sc, fabs( poly.px[ e ] ) + fabs( poly.py[ e ] ) );
        }
        bool inv = false;
#pragma unroll
        for ( int e = 0; e < 8; ++e ) {
            const int f = ( e + 1 ) & 7;
            inv |= -c_tab1.dir_y[ e ] * ( poly.px[ f ] - poly.px[ e ] ) + c_tab1.dir_x[ e ] * ( poly.py[ f ] - poly.py[ e ] ) < -1e-9 * sc;
        }
        // ( THE PREDICTION: a seed of ring 2 cuts the cell iff 2 h( k ) > |k|^2 + psi_i - psi_j, h( k ) = max_v k . v its support -- then
        // it goes to level 2 at once, `zones_rebuild_kernel` on `pred`, into this table )
        bool cut2 = false;
        if ( ! inv && pred && ( f32 & 1 ) ) {
            // ( the same test in floats, biased to "cut": a cut it misses is one the double test would miss too, up to the margin
            // `del`, which bounds the rounding of the floats ( vertices and psi_i - psi_j rounded once to float, h a max of products )
            // with a factor ~ 3 to spare; a cut of ring 2 it does miss leaves an excess the zone certificate catches )
            float fx[ 8 ], fy[ 8 ];
#pragma unroll
            for ( int e = 0; e < 8; ++e ) { fx[ e ] = float( poly.px[ e ] ); fy[ e ] = float( poly.py[ e ] ); }
            const float scf = float( sc );
            const double pi = psi[ i ];
            for ( int o = 0; o < 24 && ! cut2; ++o ) {
                const int dx = c_tab2.off_x[ o ], dy = c_tab2.off_y[ o ];
                if ( ( dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1 ) || ! G.in( a + dx, b + dy ) )
                    continue;
                const float fdx = float( dx ), fdy = float( dy );
                float h = -3e38f;
#pragma unroll
                for ( int e = 0; e < 8; ++e ) h = fmaxf( h, fdx * fx[ e ] + fdy * fy[ e ] );
                const float dp = float( pi - psi[ SI( a + dx ) * G.nb + b + dy ] ), k2 = fdx * fdx + fdy * fdy;
                const float del = 4e-7f * ( ( fabsf( fdx ) + fabsf( fdy ) ) * scf + k2 + fabsf( dp ) );
                cut2 = 2 * h > k2 + dp - del;
            }
        } else if ( ! inv && pred ) {
            const double pi = psi[ i ];
            for ( int o = 0; o < 24 && ! cut2; ++o ) {
                const int dx = c_tab2.off_x[ o ], dy = c_tab2.off_y[ o ];
                if ( ( dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1 ) || ! G.in( a + dx, b + dy ) )
                    continue;
                double h = -1e300;
#pragma unroll
                for ( int e = 0; e < 8; ++e ) h = fmax( h, dx * poly.px[ e ] + dy * poly.py[ e ] );
                cut2 = 2 * h > dx * dx + dy * dy + ( pi - psi[ SI( a + dx ) * G.nb + b + dy ] );
            }
        }
        if ( cut2 ) {
            pred[ atomicAdd( &cnt->n1, 1u ) ] = int( i );
            bx[ 4 * i ] = 1.f; bx[ 4 * i + 1 ] = 0.f;
        } else if ( inv ) {
            mass[ i ] = 0;
#pragma unroll
            for ( int k = 0; k < 8; ++k ) W[ k * nn + i ] = 0;
            empty_box( bx, i );
        } else {
            constexpr Tab<1> T = make_tab<1>();
            double w[ 8 ];
            if ( f32 & 64 ) {                            // ( timing only: no integration, the cell's x as its mass )
#pragma unroll
                for ( int e = 0; e < 8; ++e ) w[ e ] = 0;
                mass[ i ] = poly.px[ 0 ];
            } else
                mass[ i ] = cell_sums<false>( dens, double( a ), double( b ), poly, [&]( int e, double line ) { w[ e ] = line; } ).m;
#pragma unroll
            for ( int k = 0; k < 8; ++k ) W[ k * nn + i ] = poly.ow[ k ] >= 0 ? w[ k ] * 0.5 * T.dir_inv_norm[ k ] : 0.0;
            if ( ! ( f32 & 32 ) )                        // ( timing only: 32 leaves the table out )
            cell_pieces( G, i, [&]( int e, double &x, double &y ) { x = poly.px[ e ]; y = poly.py[ e ]; }, std::integral_constant<int,8>(), zt, bx, true, z0, pc0, tz0, sc );   // ( the rounding scale: the distance from the seed to the cell, `sc` bounds it; see `zone_psi_tol` on CPU )
        }
    }
    // ( every lane of the warp is here: the grid of the launch covers whole warps )
    const SI zl = __shfl_sync( 0xffffffffu, z0, lane & ~7u );
    const unsigned same = __ballot_sync( 0xffffffffu, z0 >= 0 && z0 == zl );
    const bool grouped = ( ( same >> ( lane & ~7u ) ) & 0xffu ) == 0xffu;
    double sp = pc0, st = tz0;
    for ( int off = 4; off; off >>= 1 ) { sp += __shfl_down_sync( 0xffffffffu, sp, off, 8 ); st += __shfl_down_sync( 0xffffffffu, st, off, 8 ); }
    if ( grouped ) {
        if ( ( lane & 7u ) == 0 ) { atomicAdd( &zt.E[ 2 * z0 ], sp ); atomicAdd( &zt.E[ 2 * z0 + 1 ], st ); }
    } else if ( z0 >= 0 ) {
        atomicAdd( &zt.E[ 2 * z0 ], pc0 ); atomicAdd( &zt.E[ 2 * z0 + 1 ], tz0 );
    }
}

/// THE CELLS OF THE BAD ZONES ( `rl` ) REBUILT a level further, integrated, and added to the next table
template<class Dn>
__global__ void __launch_bounds__( BLOCK ) zones_rebuild_kernel( Dims G, Dn dens, const double *psi, const double *pmax_, const int *rl, SI nrl,
                                                                 ExactOffsets eo, int rb, unsigned char *lvl, ZoneTable zt, float *bx, double *mass,
                                                                 double *W, Extras ex, Counts *cnt ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= nrl )
        return;
    constexpr int CR = 64;                               // ( the vertices of a rebuilt cell: past them, `exhausted` )
    const int i = rl[ q ], nl = next_level( lvl[ i ], rb );
    double px[ CR ], py[ CR ];
    int nbr[ CR ], n;
    if ( ! build_cell<CR>( G, psi, nl == 255 ? *pmax_ : 0.0, eo, rb, i, nl, px, py, nbr, n ) )
        atomicOr( &cnt->exhausted, 1u );
    if ( lvl[ i ] != 255 ) atomicAdd( &cnt->nlive, 1u );
    lvl[ i ] = ( unsigned char ) nl;
    integrate_poly( G, dens, i, px, py, nbr, n, nl, mass, W, ex, cnt );
    SI z0; double pc0, tz0;
    if ( n >= 3 ) {
        double sr = 0;                                   // ( the rounding scale: the distance from the seed to the cell, see `zone_psi_tol` on CPU )
        for ( int e = 0; e < n; ++e ) sr = fmax( sr, fmax( fabs( px[ e ] ), fabs( py[ e ] ) ) );
        cell_pieces( G, i, [&]( int e, double &x, double &y ) { x = px[ e ]; y = py[ e ]; }, n, zt, bx, false, z0, pc0, tz0, sr );
    }
    else empty_box( bx, i );
}

/// the faces written by a cell that was rebuilt afterwards: dropped ( `i = -1` )
__global__ void __launch_bounds__( BLOCK ) zones_stale_extras( SI nx, Extras ex, const unsigned char *lvl ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q < nx && ex.i[ q ] >= 0 && ex.l[ q ] != ( lvl[ ex.i[ q ] ] < 1 ? 1 : lvl[ ex.i[ q ] ] ) )
        ex.i[ q ] = -1;
}

/// the moments of every cell, built again at its level
template<class Dn>
__global__ void __launch_bounds__( BLOCK ) zones_moments_kernel( Dims G, Dn dens, const double *psi, const double *pmax_, ExactOffsets eo, int rb,
                                                                 const unsigned char *lvl, double *bx, double *by, double *m2 ) {
    const SI nn = G.nn(), i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= nn )
        return;
    constexpr int CR = 64;
    double px[ CR ], py[ CR ];
    int nbr[ CR ], n;
    const int lv = lvl[ i ];
    build_cell<CR>( G, psi, lv == 255 ? *pmax_ : 0.0, eo, rb, int( i ), lv, px, py, nbr, n );
    if ( lv <= 1 ) {                                     // ( an inverted ring-1 cell is empty )
        double sc = 1;
        bool inv = false;
        for ( int e = 0; e < 8; ++e ) sc = fmax( sc, fabs( px[ e ] ) + fabs( py[ e ] ) );
        for ( int e = 0; e < 8; ++e ) { const int f = ( e + 1 ) & 7; inv |= -c_tab1.dir_y[ e ] * ( px[ f ] - px[ e ] ) + c_tab1.dir_x[ e ] * ( py[ f ] - py[ e ] ) < -1e-9 * sc; }
        if ( inv ) n = 0;
    }
    if ( n < 3 ) { bx[ i ] = by[ i ] = m2[ i ] = 0; return; }
    const DensSums r = cell_sums<true>( dens, double( int( i ) / G.nb ), double( int( i ) % G.nb ), AnyPoly{ px, py, n }, []( int, double ) {} );
    bx[ i ] = r.m > 0 ? r.mx / r.m : 0;
    by[ i ] = r.m > 0 ? r.my / r.m : 0;
    m2[ i ] = r.m2;
}

/// the potential integrals of every cell, built again at its level, added to the pixels of the image ( `PotentialPixels.h` )
__global__ void __launch_bounds__( BLOCK ) zones_potential_kernel( Dims G, const double *psi, const double *pmax_, ExactOffsets eo, int rb,
                                                                   const unsigned char *lvl, double ox, double oy, double h, sdot::grid::PixelPotential pot ) {
    const SI nn = G.nn(), i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= nn )
        return;
    constexpr int CR = 64;
    double px[ CR ], py[ CR ];
    int nbr[ CR ], n;
    const int lv = lvl[ i ];
    build_cell<CR>( G, psi, lv == 255 ? *pmax_ : 0.0, eo, rb, int( i ), lv, px, py, nbr, n );
    if ( lv <= 1 ) {                                     // ( an inverted ring-1 cell is empty )
        double sc = 1;
        bool inv = false;
        for ( int e = 0; e < 8; ++e ) sc = fmax( sc, fabs( px[ e ] ) + fabs( py[ e ] ) );
        for ( int e = 0; e < 8; ++e ) { const int f = ( e + 1 ) & 7; inv |= -c_tab1.dir_y[ e ] * ( px[ f ] - px[ e ] ) + c_tab1.dir_x[ e ] * ( py[ f ] - py[ e ] ) < -1e-9 * sc; }
        if ( inv ) n = 0;
    }
    const double h4 = h * h * h * h;
    sdot::grid::potential_of_cell( n, px, py, psi[ i ] - psi[ 0 ], ( pot.x0 - ox ) / h - double( int( i ) / G.nb ) - 0.5,
                                   ( pot.y0 - oy ) / h - double( int( i ) % G.nb ) - 0.5, pot.hx / h, pot.hy / h, pot.nx, pot.ny,
                                   [&]( int a, int b, const double *v ) {
        for ( int k = 0; k < 4; ++k ) atomicAdd( &pot.out[ ( SI( a ) * pot.ny + b ) * 4 + k ], h4 * v[ k ] );
    } );
}

// ================================================================================================
// the image of a level: its prefix sums ( `DensityHost2D.cuh::image_prefix`, the input read where it is, C order x the slowest )
// ================================================================================================
template<class TF>
__global__ void __launch_bounds__( BLOCK ) grid_image_values( SI nx, SI ny, Strided<TF,1> prm, SI first, double scale, double *v ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q < nx * ny ) {
        const SI i = q / ny, j = q % ny;                 // ( the input: x the slowest; `DensImage`: rows of y )
        v[ j * nx + i ] = scale * double( prm( first + q ) );
    }
}

template<class TF>
__global__ void __launch_bounds__( BLOCK ) grid_scaled_values( SI n, Strided<TF,1> prm, SI first, double scale, double *v ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q < n ) v[ q ] = scale * double( prm( first + q ) );
}

__global__ void __launch_bounds__( BLOCK ) grid_image_prefix( SI nx, SI ny, double hx, const double *v, double *s0, double *s1, double *s2 ) {
    const SI j = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( j >= ny )
        return;
    double a0 = 0, a1 = 0, a2 = 0;
    const double h2 = hx * hx, h3 = h2 * hx;
    for ( SI i = 0; i < nx; ++i ) {
        const SI o = j * ( nx + 1 ) + i;
        const double vv = v[ j * nx + i ], di = double( i );
        s0[ o ] = a0; s1[ o ] = a1; s2[ o ] = a2;
        a0 += vv * hx;
        a1 += vv * h2 * ( 2 * di + 1 ) * 0.5;
        a2 += vv * h3 * ( 3 * di * di + 3 * di + 1 ) / 3;
    }
    const SI o = j * ( nx + 1 ) + nx;
    s0[ o ] = a0; s1[ o ] = a1; s2[ o ] = a2;
}

// ================================================================================================
// the preconditioner: the weighted semi-coarsened tent blurs ( `GridNewton2D.h::TensorPrecond` )
// ================================================================================================
/// the ( la, lb ) grids of a level, `sa[ la ] x sb[ lb ]` each ( `sa[ 0 ] = na`, `sa[ l + 1 ] = ( sa[ l ] + 1 ) / 2` down to 2: any
/// size, each axis its own number of levels `La`, `Lb` -- 0 for a side of 1 or 2 ), la-major in one buffer
struct TreeLayout {
    int na = 0, nb = 0, La = 0, Lb = 0;
    int sa[ MAXL + 2 ] = {}, sb[ MAXL + 2 ] = {};
    SI  off[ MAXL + 2 ][ MAXL + 1 ] = {};                ///< `off[ La + 1 ][ 0 ]`: the total
    SI  rows = 0;                                        ///< the rows of the ( la, 0 ) grids, all la

    static void halvings( int n, int *sz, int &L ) {
        sz[ 0 ] = n;
        L = 0;
        while ( L < MAXL && ( sz[ L ] + 1 ) / 2 >= 2 ) { sz[ L + 1 ] = ( sz[ L ] + 1 ) / 2; ++L; }
    }
    static TreeLayout of( int na, int nb ) {
        TreeLayout t;
        t.na = na; t.nb = nb;
        halvings( na, t.sa, t.La );
        halvings( nb, t.sb, t.Lb );
        SI o = 0;
        for ( int la = 0; la <= t.La; ++la ) {
            for ( int lb = 0; lb <= t.Lb; ++lb ) { t.off[ la ][ lb ] = o; o += SI( t.sa[ la ] ) * t.sb[ lb ]; }
            t.rows += t.sa[ la ];
        }
        t.off[ t.La + 1 ][ 0 ] = o;
        return t;
    }
    __host__ __device__ SI total() const { return off[ La + 1 ][ 0 ]; }
    __host__ __device__ SI first() const { return SI( na ) * nb; }   ///< the end of ( 0, 0 ): the grids that are scaled
    bool coarse() const { return La > 0 || Lb > 0; }
    static SI total_for( int na, int nb ) { return of( na, nb ).total(); }
};

/// t( B ) of R f ( a tent restriction of nf values to m = ( nf + 1 ) / 2: `GridNewton2D.h::Tents`, any nf )
__device__ __forceinline__ double restrict_at( const double *f, int nf, int B, SI stride ) {
    const int m = ( nf + 1 ) / 2;
    double r = ( B == 0 ? 1.0 : 0.75 ) * f[ ( 2 * B ) * stride ];
    if ( 2 * B + 1 < nf ) r += ( B == m - 1 ? 1.0 : 0.75 ) * f[ ( 2 * B + 1 ) * stride ];
    if ( B >= 1 ) r += 0.25 * f[ ( 2 * B - 1 ) * stride ];
    if ( 2 * B + 2 < nf ) r += 0.25 * f[ ( 2 * B + 2 ) * stride ];
    return r;
}

/// ( P t )( X ), t of ( nf + 1 ) / 2 values, X < nf
__device__ __forceinline__ double prolong_at( const double *t, int nf, int X, SI stride ) {
    const int m = ( nf + 1 ) / 2, B = X / 2;
    if ( X % 2 == 0 ) return ( B == 0 ? 1.0 : 0.75 ) * t[ B * stride ] + ( B == 0 ? 0.0 : 0.25 * t[ ( B - 1 ) * stride ] );
    return ( B == m - 1 ? 1.0 : 0.75 ) * t[ B * stride ] + ( B == m - 1 ? 0.0 : 0.25 * t[ ( B + 1 ) * stride ] );
}

/// ( la, 0 ) from ( la - 1, 0 ): along the first axis
__global__ void __launch_bounds__( BLOCK ) restrict_a_kernel( TreeLayout t, double *g, int la ) {
    const int m = t.sa[ la ], nb = t.nb;
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= SI( m ) * nb )
        return;
    const int A = int( q / nb ), b = int( q % nb );
    g[ t.off[ la ][ 0 ] + q ] = restrict_at( g + t.off[ la - 1 ][ 0 ] + b, t.sa[ la - 1 ], A, nb );
}

/// ( la - 1, 0 ) += P ( la, 0 )
__global__ void __launch_bounds__( BLOCK ) prolong_a_kernel( TreeLayout t, double *g, int la ) {
    const int nf = t.sa[ la - 1 ], nb = t.nb;
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= SI( nf ) * nb )
        return;
    const int X = int( q / nb ), b = int( q % nb );
    g[ t.off[ la - 1 ][ 0 ] + q ] += prolong_at( g + t.off[ la ][ 0 ] + b, nf, X, nb );
}

/// the row r of all the ( la, 0 ) grids: `la`, and its row `a` there
__device__ __forceinline__ void row_of( const TreeLayout &t, SI r, int &la, int &a ) {
    la = 0;
    while ( r >= SI( t.sa[ la ] ) ) { r -= t.sa[ la ]; ++la; }
    a = int( r );
}

/// ONE BLOCK PER ROW of the ( la, 0 ) grids: the restrictions along the second axis ( la, 1 ), ..., ( la, L ) of that row, then,
/// given `D`, every grid of the row but ( 0, 0 ) scaled
__global__ void __launch_bounds__( BLOCK ) pyramid_kernel( TreeLayout t, double *g, const double *D ) {
    int la, a;
    row_of( t, blockIdx.x, la, a );
    for ( int lb = 1; lb <= t.Lb; ++lb ) {
        const int nb = t.sb[ lb - 1 ], m = t.sb[ lb ];
        const double *f = g + t.off[ la ][ lb - 1 ] + SI( a ) * nb;
        double *c = g + t.off[ la ][ lb ] + SI( a ) * m;
        for ( int B = threadIdx.x; B < m; B += blockDim.x ) c[ B ] = restrict_at( f, nb, B, 1 );
        __syncthreads();
    }
    if ( D )
        for ( int lb = la ? 0 : 1; lb <= t.Lb; ++lb ) {
            const int m = t.sb[ lb ];
            const SI o = t.off[ la ][ lb ] + SI( a ) * m;
            for ( int B = threadIdx.x; B < m; B += blockDim.x ) g[ o + B ] *= D[ o + B ];
        }
}

/// ONE BLOCK PER ROW of the ( la, 0 ) grids: ( la, lb - 1 ) += P ( la, lb ) from lb = L down, into ( la, 0 ) -- into ( 0, 1 ) for
/// la = 0 ( ( 0, 0 ) is the residual itself: `final_kernel` adds the last step to z )
__global__ void __launch_bounds__( BLOCK ) prolong_b_kernel( TreeLayout t, double *g ) {
    int la, a;
    row_of( t, blockIdx.x, la, a );
    for ( int lb = t.Lb; lb >= ( la ? 1 : 2 ); --lb ) {
        const int m = t.sb[ lb ], nf = t.sb[ lb - 1 ];
        const double *c = g + t.off[ la ][ lb ] + SI( a ) * m;
        double *f = g + t.off[ la ][ lb - 1 ] + SI( a ) * nf;
        for ( int X = threadIdx.x; X < nf; X += blockDim.x ) f[ X ] += prolong_at( c, nf, X, 1 );
        __syncthreads();
    }
}

/// z += P_b ( 0, 1 ) + P_a ( 1, 0 ) ( those that exist: a side of 1 or 2 has no coarser grid )
__global__ void __launch_bounds__( BLOCK ) final_kernel( TreeLayout t, const double *g, double *z ) {
    const int na = t.na, nb = t.nb;
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= SI( na ) * nb )
        return;
    const int a = int( q / nb ), b = int( q % nb );
    double v = 0;
    if ( t.Lb ) v += prolong_at( g + t.off[ 0 ][ 1 ] + SI( a ) * t.sb[ 1 ], nb, b, 1 );
    if ( t.La ) v += prolong_at( g + t.off[ 1 ][ 0 ] + b, na, a, nb );
    z[ q ] += v;
}

/// the conductances of the faces: `d0` ( the diagonal ), `Da`, `Db` ( weighted by the offsets along each axis )
__global__ void __launch_bounds__( BLOCK ) conductances_kernel( Dims G, const double *W, double *d0, double *Da, double *Db ) {
    const SI nn = G.nn(), i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= nn )
        return;
    constexpr Tab<1> T = make_tab<1>();
    double d = 0, da = 0, db = 0;
#pragma unroll
    for ( int k = 0; k < 8; ++k ) {
        const double w = W[ k * nn + i ];
        d += w;
        da += T.off_x[ k ] ? w : 0.0;
        db += T.off_y[ k ] ? w : 0.0;
    }
    d0[ i ] = d; Da[ i ] = da; Db[ i ] = db;
}

/// the faces out of ring 1, by row of the operator: `rows[ r ]`, its entries `[ beg[ r ], beg[ r + 1 ] )` ( `cols`, `w` )
struct ExRows {
    const int    *rows = nullptr, *beg = nullptr, *cols = nullptr;
    const double *w = nullptr;
    SI            nr = 0;
};

/// THE FACES OUT OF RING 1 TO ROWS, on the card ( `Solver::merge_extras` ): the live faces ( `i >= 0` ) as keys ( i, j ) and the
/// bits of their weights ( positive: the bits sort as the weights ), twice when the matrix is symmetrized ( ( i, j, w / 2 ) and
/// ( j, i, w / 2 ): the rows sum them, as the host's merge of the two sides )
__global__ void __launch_bounds__( BLOCK ) ex_keys_kernel( SI nx, Extras ex, bool sym, unsigned long long *key, unsigned long long *wb, unsigned *cnt ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= nx || ex.i[ q ] < 0 )
        return;
    const unsigned i = unsigned( ex.i[ q ] ), j = unsigned( ex.j[ q ] );
    const double w = sym ? ex.w[ q ] / 2 : ex.w[ q ];
    const unsigned k = atomicAdd( cnt, sym ? 2u : 1u );
    key[ k ] = ( ( unsigned long long ) i << 32 ) | j; wb[ k ] = __double_as_longlong( w );
    if ( sym ) { key[ k + 1 ] = ( ( unsigned long long ) j << 32 ) | i; wb[ k + 1 ] = __double_as_longlong( w ); }
}

/// the heads of the rows of sorted keys ( 1 where the row changes )
__global__ void __launch_bounds__( BLOCK ) ex_heads_kernel( SI ne, const unsigned long long *key, int *head ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q < ne ) head[ q ] = q == 0 || ( key[ q ] >> 32 ) != ( key[ q - 1 ] >> 32 );
}

/// the rows ( `rows`, `beg` from the scan of the heads ), the columns and the weights
__global__ void __launch_bounds__( BLOCK ) ex_rows_kernel( SI ne, const unsigned long long *key, const unsigned long long *wb, const int *head,
                                                           const int *pos, int *rows, int *beg, int *cols, double *w, int *nr ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= ne )
        return;
    if ( head[ q ] ) { rows[ pos[ q ] ] = int( key[ q ] >> 32 ); beg[ pos[ q ] ] = int( q ); }
    cols[ q ] = int( key[ q ] & 0xffffffffull ); w[ q ] = __longlong_as_double( wb[ q ] );
    if ( q == ne - 1 ) { const int r = pos[ q ] + head[ q ]; beg[ r ] = int( ne ); *nr = r; }
}

__global__ void __launch_bounds__( BLOCK ) ex_conductances_kernel( Dims G, ExRows ex, double *d0, double *Da, double *Db ) {
    const SI r = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( r >= ex.nr )
        return;
    const int i = ex.rows[ r ];
    double d = 0, da = 0, db = 0;
    for ( int e = ex.beg[ r ]; e < ex.beg[ r + 1 ]; ++e ) {
        const int j = ex.cols[ e ];
        d += ex.w[ e ];
        da += abs( j / G.nb - i / G.nb ) * ex.w[ e ];
        db += abs( j % G.nb - i % G.nb ) * ex.w[ e ];
    }
    d0[ i ] += d; Da[ i ] += da; Db[ i ] += db;
}

__global__ void __launch_bounds__( BLOCK ) inverse_kernel( SI n, const double *d0, double *id0 ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i < n ) id0[ i ] = d0[ i ] > 0 ? 1 / d0[ i ] : 0;
}

/// the scaling of each grid but ( 0, 0 ): `balance( Ea, Eb ) / ( Ea + Eb )`, `Ea = c R ka / 4^la`, `Eb = c R kb / 4^lb`, the balance
/// `( min / max )^0.75` ( `TensorPrecond::build`, `pw = 0.75`, every subspace kept )
__global__ void __launch_bounds__( BLOCK ) scaling_kernel( TreeLayout t, const double *ta, const double *tb, double *D ) {
    const SI q = t.first() + SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= t.total() )
        return;
    int la = 0;
    while ( q >= t.off[ la + 1 ][ 0 ] ) ++la;
    int lb = t.Lb;
    while ( q < t.off[ la ][ lb ] ) --lb;
    const double c = 2.0 / 3.0, ea = c / double( 1 << la ) / double( 1 << la ) * ta[ q ], eb = c / double( 1 << lb ) / double( 1 << lb ) * tb[ q ];
    const double d = ea + eb, lo = fmin( ea, eb ), hi = fmax( ea, eb );
    D[ q ] = d > 0 ? ( hi == 0 ? 0.0 : pow( lo / hi, 0.75 ) ) / d : 0.0;      // ( the balance exponent of the CPU, 0.75 )
}

// ================================================================================================
// CG on the card
// ================================================================================================
/// the scalars of the iteration, kept on the card ( the host reads `rr` only )
struct CgScalars {
    double rz, beta, s, alpha;
};

/// x = 0, r = b, p = 0, z = r / diag, g( 0, 0 ) = r; `| b |^2`
struct CgInitFn {
    const double *b, *id0;
    double *x, *r, *z, *p, *g00;
    __device__ void operator()( SI i, Sum1 &acc ) const {
        const double v = b[ i ];
        x[ i ] = 0; r[ i ] = v; p[ i ] = 0; z[ i ] = v * id0[ i ]; g00[ i ] = v;
        acc.s += v * v;
    }
};

/// q = H p ( the ring-1 planes ), `p . q`
struct MatvecFn {
    Dims G;
    const double *W, *p;
    double *q;
    __device__ void operator()( SI i, Sum1 &acc ) const {
        constexpr Tab<1> T = make_tab<1>();
        const SI nn = G.nn();
        const int a = int( i / G.nb ), b = int( i % G.nb );
        const double vi = p[ i ];
        double s = 0;
#pragma unroll
        for ( int k = 0; k < 8; ++k ) {
            const int a2 = a + T.off_x[ k ], b2 = b + T.off_y[ k ];
            const SI j = ( ! G.in( a2, b2 ) ) ? i : SI( a2 ) * G.nb + b2;
            s += W[ k * nn + i ] * ( vi - p[ j ] );
        }
        q[ i ] = s;
        acc.s += vi * s;
    }
};

/// q += the faces out of ring 1, `p . ( that part )`
struct MatvecExFn {
    ExRows ex;
    const double *p;
    double *q;
    __device__ void operator()( SI r, Sum1 &acc ) const {
        const int i = ex.rows[ r ];
        double d = 0;
        for ( int e = ex.beg[ r ]; e < ex.beg[ r + 1 ]; ++e ) d += ex.w[ e ] * ( p[ i ] - p[ ex.cols[ e ] ] );
        q[ i ] += d;
        acc.s += p[ i ] * d;
    }
};

/// x += alpha p, r -= alpha q, z = r / diag, g( 0, 0 ) = r; `| r |^2`
struct CgUpdateFn {
    const CgScalars *cs;
    const double *p, *q, *id0;
    double *x, *r, *z, *g00;
    __device__ void operator()( SI i, Sum1 &acc ) const {
        const double al = cs->alpha;
        x[ i ] += al * p[ i ];
        const double ri = r[ i ] - al * q[ i ];
        r[ i ] = ri; z[ i ] = ri * id0[ i ]; g00[ i ] = ri;
        acc.s += ri * ri;
    }
};

/// `sum z`, `r . z`, `sum r` ( the mean projection folded in )
struct CgPassCFn {
    const double *r, *z;
    __device__ void operator()( SI i, Sum3 &acc ) const { acc.s0 += z[ i ]; acc.s1 += r[ i ] * z[ i ]; acc.s2 += r[ i ]; }
};

__global__ void cg_alpha_kernel( CgScalars *cs, const Sum1 *pq, const Sum1 *pq_ex ) {
    cs->alpha = cs->rz / ( pq->s + ( pq_ex ? pq_ex->s : 0.0 ) );
}

__global__ void cg_beta_kernel( CgScalars *cs, const Sum3 *c, double nn, int first ) {
    const double s = c->s0 / nn, rz2 = c->s1 - s * c->s2;
    cs->s = s;
    cs->beta = first ? 0.0 : rz2 / cs->rz;
    cs->rz = rz2;
}

__global__ void __launch_bounds__( BLOCK ) cg_direction_kernel( SI n, const CgScalars *cs, const double *z, double *p ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i < n ) p[ i ] = z[ i ] - cs->s + cs->beta * p[ i ];
}

// ================================================================================================
// small kernels of Newton
// ================================================================================================
/// the residual of the masses ( `grid/GridSteps.h::StepErr`, the CPU's ): the largest relative and absolute errors, the L2 norm
/// ( squared ), the smallest mass and ratio; with `log`, the sums of the log residual
using Err = sdot::grid::StepErr;

/// bytes per block of the partials of a reduction: at least the largest accumulator, `Err`
constexpr SI RED_SLOT = 128;

struct ErrFn {
    const double *m, *t;
    bool log;
    __device__ void operator()( SI i, Err &e ) const {
        if ( log ) e.add<true>( m[ i ], t[ i ] );
        else       e.add<false>( m[ i ], t[ i ] );
    }
};

/// a maximum, from -inf
struct MaxV {
    double m;
    __host__ __device__ static MaxV identity() { return { -1e308 }; }
    __device__ void combine( const MaxV &o ) { m = fmax( m, o.m ); }
};
struct MaxOfFn {
    const double *x;
    __device__ void operator()( SI i, MaxV &acc ) const { acc.m = fmax( acc.m, x[ i ] ); }
};

struct MinOfFn {
    const double *x;
    __device__ void operator()( SI i, Min1 &acc ) const { acc.m = fmin( acc.m, x[ i ] ); }
};

__global__ void copy_max( const MaxV *m, double *out ) { *out = m->m; }

template<class TF>
__global__ void __launch_bounds__( BLOCK ) write_values( SI n, const double *src, StridedOut<TF,1> dst ) {
    const SI k = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( k < n ) dst( k ) = TF( src[ k ] );
}

struct Sum2Fn {
    const double *x, *y;
    __device__ void operator()( SI i, Sum2 &acc ) const { acc.s0 += x[ i ]; acc.s1 += y[ i ]; }
};

/// b = t - m ( LIN ) or m ( c - log( m / t ) ) ( LOG, `grid/GridSteps.h::rhs_of` ), `sum b`
struct RhsFn {
    const double *t, *m;
    double *b;
    int res;
    double c;
    __device__ void operator()( SI i, Sum1 &acc ) const { const double v = sdot::grid::rhs_of( res, m[ i ], t[ i ], c ); b[ i ] = v; acc.s += v; }
};

__global__ void __launch_bounds__( BLOCK ) sub_mean_kernel( SI n, double *b, const Sum1 *s ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i < n ) b[ i ] -= s->s / double( n );
}

/// the cells that a trial left under the floor, in any order ( nothing computed from them depends on it )
__global__ void __launch_bounds__( BLOCK ) under_floor_kernel( SI n, const double *mass, double eps0, int *bad, Counts *cnt ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i < n && mass[ i ] <= eps0 )
        bad[ atomicAdd( &cnt->nbad, 1u ) ] = int( i );
}

/// the dual's slope along `x`: `< t - m, x >`
struct DualSlopeFn {
    const double *t, *m, *x;
    __device__ void operator()( SI i, Sum1 &acc ) const { acc.s += ( t[ i ] - m[ i ] ) * x[ i ]; }
};

/// the neighbours of cell `i` in the diagram that is there ( at most `C`, into `out` ); `any`: it has a polygon
__device__ inline int frozen_faces_of( const Dims &G, int i, const unsigned char *flag1, const unsigned char *flag2, const signed char *ow1,
                                       const int *pos2, const int *expos, const Planes2 &p2, const ExactPolys &ep, int *out, bool &any ) {
    const SI nn = G.nn();
    int m = 0;
    any = true;
    if ( flag1[ i ] ) {
        double px[ C ], py[ C ];
        int nbr[ C ];
        const int n = flagged_polygon( G, i, flag2, pos2, expos, p2, ep, px, py, nbr );
        any = n > 0;
        for ( int e = 0; e < n; ++e ) if ( nbr[ e ] >= 0 ) out[ m++ ] = nbr[ e ];
    } else
        for ( int e = 0; e < 8; ++e ) {
            const int o = ow1[ e * nn + i ];
            if ( o >= 0 ) out[ m++ ] = i + c_tab1.off_x[ o ] * G.nb + c_tab1.off_y[ o ];
        }
    return m;
}

/// the neighbours of the cells `bad` in the diagram that is there ( `C` places each ); `active`: those with a polygon
__global__ void __launch_bounds__( BLOCK ) frozen_faces_kernel( Dims G, const int *bad, SI nb, const unsigned char *flag1, const unsigned char *flag2, const signed char *ow1,
                                                                const int *pos2, const int *expos, Planes2 p2, ExactPolys ep, int *faces, int *nfaces, unsigned char *active ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= nb )
        return;
    bool any;
    nfaces[ q ] = frozen_faces_of( G, bad[ q ], flag1, flag2, ow1, pos2, expos, p2, ep, faces + q * C, any );
    active[ q ] = any;
}

/// the same for the zones: cell `i` built again at its level
__device__ inline int zones_frozen_faces_of( const Dims &G, const double *psi, const double *pmax_, const ExactOffsets &eo, int rb, const unsigned char *lvl, int i,
                                             int *out, bool &any ) {
    constexpr int CR = 64;
    const int lv = lvl[ i ];
    double px[ CR ], py[ CR ];
    int nbr[ CR ], n;
    build_cell<CR>( G, psi, lv == 255 ? *pmax_ : 0.0, eo, rb, i, lv, px, py, nbr, n );
    any = n >= 3;
    if ( lv <= 1 ) {
        double sc = 1;
        for ( int e = 0; e < 8; ++e ) sc = fmax( sc, fabs( px[ e ] ) + fabs( py[ e ] ) );
        for ( int e = 0; e < 8; ++e ) { const int f = ( e + 1 ) & 7; any &= ! ( -c_tab1.dir_y[ e ] * ( px[ f ] - px[ e ] ) + c_tab1.dir_x[ e ] * ( py[ f ] - py[ e ] ) < -1e-9 * sc ); }
    }
    int m = 0;
    if ( any ) for ( int e = 0; e < n && m < C; ++e ) if ( nbr[ e ] >= 0 ) out[ m++ ] = nbr[ e ];
    return m;
}

__global__ void __launch_bounds__( BLOCK ) zones_frozen_faces_kernel( Dims G, const double *psi, const double *pmax_, ExactOffsets eo, int rb, const unsigned char *lvl,
                                                                      const int *bad, SI nb, int *faces, int *nfaces, unsigned char *active ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= nb )
        return;
    bool any;
    nfaces[ q ] = zones_frozen_faces_of( G, psi, pmax_, eo, rb, lvl, bad[ q ], faces + q * C, any );
    active[ q ] = any;
}

/// THE MASS OF CELL `i` AT `psi + s x`, ITS EDGES FROZEN ( `Evaluator::frozen_mass` ): only its `nf` neighbours `faces` cut it
template<class Dn>
__device__ inline double frozen_mass_of( const Dims &G, const Dn &dens, int i, const int *faces, int nf, const double *psi, const double *x, double s ) {
    const int a = i / G.nb, b = i % G.nb;
    double px[ C ], py[ C ], qx[ C ], qy[ C ];
    px[ 0 ] = -a - 0.5;    py[ 0 ] = -b - 0.5;
    px[ 1 ] = G.ha - 0.5 - a; py[ 1 ] = -b - 0.5;
    px[ 2 ] = G.ha - 0.5 - a; py[ 2 ] = G.hb - 0.5 - b;
    px[ 3 ] = -a - 0.5;    py[ 3 ] = G.hb - 0.5 - b;
    int n = 4;
    const double pi = psi[ i ] + s * x[ i ];
    for ( int f = 0; f < nf && n; ++f ) {
        const int j = faces[ f ];
        const double kx = j / G.nb - a, ky = j % G.nb - b, c = ( kx * kx + ky * ky + pi - psi[ j ] - s * x[ j ] ) / 2;
        int m = 0;
        for ( int v = 0; v < n && m + 2 < C; ++v ) {
            const int w = v + 1 == n ? 0 : v + 1;
            const double s0 = kx * px[ v ] + ky * py[ v ] - c, s1 = kx * px[ w ] + ky * py[ w ] - c;
            if ( s0 <= 0 ) { qx[ m ] = px[ v ]; qy[ m ] = py[ v ]; ++m; }
            if ( ( s0 < 0 && s1 > 0 ) || ( s0 > 0 && s1 < 0 ) ) {
                const double u = s0 / ( s0 - s1 );
                qx[ m ] = px[ v ] + u * ( px[ w ] - px[ v ] ); qy[ m ] = py[ v ] + u * ( py[ w ] - py[ v ] ); ++m;
            }
        }
        for ( int v = 0; v < m; ++v ) { px[ v ] = qx[ v ]; py[ v ] = qy[ v ]; }
        n = m;
    }
    return n >= 3 ? cell_sums<false>( dens, double( a ), double( b ), AnyPoly{ px, py, n }, [&]( int, double ) {} ).m : 0.0;
}

/// THE MASSES OF THE CELLS `bad` AT `psi + s x`, THEIR EDGES FROZEN: `below` those of `active` that fall under the floor
template<class Dn>
__global__ void __launch_bounds__( BLOCK ) frozen_mass_kernel( Dims G, Dn dens, const int *bad, SI nb, const int *faces, const int *nfaces, const double *psi, const double *x,
                                                               double s, double eps0, const unsigned char *active, unsigned char *below, Counts *cnt ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= nb )
        return;
    below[ q ] = 0;
    if ( ! active[ q ] )
        return;
    if ( frozen_mass_of( G, dens, bad[ q ], faces + q * C, nfaces[ q ], psi, x, s ) <= eps0 ) {
        below[ q ] = 1;
        atomicAdd( &cnt->nfell, 1u );
    }
}

/// `alpha*` ( OPTIMAL, `grid/GridSteps.h::GridStep` ): every cell of the diagram of `psi`, its edges frozen, its first crossing of the floor
/// in `( 0, tau ]` along `x` ( bisected to 5 %, its admissible end ), the smallest; nothing stored per cell
template<class Dn>
struct AlphaGridFn {
    Dims G;
    Dn dens;
    const double *psi, *x;
    double tau, eps0;
    bool zones;
    // ( the diagram's faces: the zones' or the former certificates' )
    const double *pmax;
    ExactOffsets eo;
    int rb;
    const unsigned char *lvl, *flag1, *flag2;
    const signed char *ow1;
    const int *pos2, *expos;
    Planes2 p2;
    ExactPolys ep;
    __device__ void operator()( SI k, Min1 &acc ) const {
        const int i = int( k );
        int faces[ C ];
        bool any;
        const int nf = zones ? zones_frozen_faces_of( G, psi, pmax, eo, rb, lvl, i, faces, any )
                             : frozen_faces_of( G, i, flag1, flag2, ow1, pos2, expos, p2, ep, faces, any );
        if ( ! any || frozen_mass_of( G, dens, i, faces, nf, psi, x, tau ) > eps0 )
            return;
        double lo = 0, hi = tau;
        for ( int r = 0; r < 48 && hi > 1e-10 && ! ( lo > 0 && hi - lo <= 0.05 * hi ); ++r ) {
            const double mid = 0.5 * ( lo + hi );
            if ( frozen_mass_of( G, dens, i, faces, nf, psi, x, mid ) > eps0 ) lo = mid;
            else hi = mid;
        }
        acc.m = fmin( acc.m, lo );
    }
};

/// the cells at or under the floor
struct FloorCountFn {
    const double *m;
    double eps0;
    __device__ void operator()( SI i, Sum1 &acc ) const { acc.s += m[ i ] <= eps0 ? 1.0 : 0.0; }
};

/// the state of the repair of each cell ( `sdotplan/WarmRepair.h`, in squared spacings: index units )
struct RepairState { double *lo, *hi, *step, *touched; };

__global__ void __launch_bounds__( BLOCK ) repair_init_kernel( SI n, RepairState rs ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i < n )
        sp::warm_repair_init( rs.lo[ i ], rs.hi[ i ], rs.step[ i ], rs.touched[ i ], 1.0, false );
}

__global__ void __launch_bounds__( BLOCK ) repair_round_kernel( SI n, const double *mass, const double *target, double *ps, RepairState rs, double *moved ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i < n )
        moved[ i ] = sp::warm_repair_cell( mass[ i ], target[ i ], ps[ i ], rs.lo[ i ], rs.hi[ i ], rs.step[ i ], rs.touched[ i ], 1.0 ) ? 1.0 : 0.0;
}

/// the cells under `LO` of their target
struct SmallFn {
    const double *m, *t;
    __device__ void operator()( SI i, Sum1 &acc ) const { acc.s += m[ i ] < sp::WarmRepair::LO * t[ i ] ? 1.0 : 0.0; }
};

__global__ void __launch_bounds__( BLOCK ) axpy_kernel( SI n, const double *x, double t, const double *d, double *y ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i < n ) y[ i ] = x[ i ] + t * d[ i ];
}

__global__ void __launch_bounds__( BLOCK ) scale_kernel( SI n, const double *x, double f, double *y ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i < n ) y[ i ] = f * x[ i ];
}

/// the masses of the next coarser level ( `c` of `f`'s `( na + 1 ) / 2 x ( nb + 1 ) / 2` ): the sums of the 2 x 2 blocks, the fine cells
/// that exist ( an odd side: the last coarse cells overhang the box, `Dims` )
__global__ void __launch_bounds__( BLOCK ) coarsen_kernel( Dims f, const double *fm, double *c ) {
    const int ma = ( f.na + 1 ) / 2, mb = ( f.nb + 1 ) / 2;
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= SI( ma ) * mb )
        return;
    const int A = int( q / mb ), B = int( q % mb );
    double s = 0;
    for ( int x = 2 * A; x < 2 * A + 2 && x < f.na; ++x )
        for ( int y = 2 * B; y < 2 * B + 2 && y < f.nb; ++y )
            s += fm[ SI( x ) * f.nb + y ];
    c[ q ] = s;
}

/// the Lagrange weights at the fine centre `a` ( at `( a - 1/2 ) / 2` in coarse units: the coarse cell of side 2 starts with the fine
/// one ) on the `K = min( n, 4 )` coarse values from `j0`, clamped to the coarse grid of `n` values ( cubic from 4 )
__device__ __forceinline__ int lagrange_weights( int n, int a, int &j0, double ( &w )[ 4 ] ) {
    const int K = n < 4 ? n : 4;
    const double u = ( a - 0.5 ) / 2;
    j0 = int( floor( u ) ) - ( K - 1 ) / 2;
    j0 = j0 < 0 ? 0 : ( j0 > n - K ? n - K : j0 );
#pragma unroll
    for ( int k = 0; k < 4; ++k ) {
        double l = k < K ? 1.0 : 0.0;
#pragma unroll
        for ( int m = 0; m < 4; ++m ) if ( m != k && m < K && k < K ) l *= ( u - j0 - m ) / double( k - m );
        w[ k ] = l;
    }
    return K;
}

/// psi on the coarse grid `c` -> psi on the fine grid `f` ( `c` = the level of `f` after it ), separable Lagrange ( `refine_psi` ):
/// `psi_f = 4 psi_c` ( index units of each level )
__global__ void __launch_bounds__( BLOCK ) refine_kernel( Dims c, const double *pc, Dims f, double *pf ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= f.nn() )
        return;
    const int a = int( q / f.nb ), b = int( q % f.nb );
    int ja, jb;
    double wa[ 4 ], wb[ 4 ];
    const int Ka = lagrange_weights( c.na, a, ja, wa ), Kb = lagrange_weights( c.nb, b, jb, wb );
    double v = 0;
    for ( int l = 0; l < Kb; ++l ) {
        double t = 0;
        for ( int k = 0; k < Ka; ++k ) t += wa[ k ] * pc[ SI( ja + k ) * c.nb + jb + l ];
        v += wb[ l ] * t;
    }
    pf[ q ] = 4 * v;
}

template<class TF>
__global__ void __launch_bounds__( BLOCK ) read_input( SI n, Strided<TF,1> src, double f, double *dst ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i < n ) dst[ i ] = f * double( src( i ) );
}

/// the outputs, physical: the weights ( `w[ 0 ] = 0` ), the masses, the barycentres; the cost's terms into `c`
template<class TF>
__global__ void __launch_bounds__( BLOCK ) outputs_kernel( Dims G, double ox, double oy, double h, double S, const double *psi, const double *mass,
                                                           const double *bx, const double *by, const double *m2, StridedOut<TF,1> w, StridedOut<TF,1> m,
                                                           StridedOut<TF,2> bary, double *c ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= G.nn() )
        return;
    w( i ) = TF( h * h * ( psi[ i ] - psi[ 0 ] ) );
    m( i ) = TF( mass[ i ] / S );
    bary( i, 0 ) = TF( ox + h * ( double( i / G.nb ) + 0.5 + bx[ i ] ) );
    bary( i, 1 ) = TF( oy + h * ( double( i % G.nb ) + 0.5 + by[ i ] ) );
    c[ i ] = h * h * m2[ i ] / S;
}

template<class TF>
__global__ void write_sum( const Sum1 *s, TF *dst ) { *dst = TF( s->s ); }

// ================================================================================================
// the solver
// ================================================================================================
struct Options {
    double tol_abs = 0, tol_rel = 1e-9;                  ///< stop when max | m - t | <= tol_abs ( mass units ) or max | m - t | / t <= tol_rel
    double ctol = 1e-2;                                  ///< the relative tolerance of the coarse levels
    int    n0 = 64;                                      ///< the coarsest level
    int    max_iter = 50;
    double cg_rtol = 1e-2;
    bool   trace = false;                                ///< the phases' times on stdout
    bool   zones = true;                                 ///< the zone certificate ( false: the former certificates, psi_max )
    double conv_threshold = 1e-2;                        ///< the width continuation when a start leaves a cell under this times its target ( 0: never )
    int    residual = sdot::grid::RES_LOG;               ///< the residual asked for ( `grid/GridSteps.h`: in the iterations that crush a cell only )
    int    robust = sdot::grid::R_ALL;                   ///< `grid/GridSteps.h::Robust`
    int    step = sdot::sdotplan::STEP_OPTIMAL;          ///< `grid/GridSteps.h::GridStep`
    sdot::grid::PixelPotential pot;                      ///< the potential integrals on a P1 image, at the solution ( `pot.out` on the card )
};

struct Stats {
    int status = 0, nb_iter = 0, nb_diag = 0, nb_backtracks = 0, lin_nb_iter = 0, nb_levels = 0;
    int nb_log_iter = 0, nb_fallbacks = 0;               ///< the iterations in the log residual; the levels solved again by the width continuation
    int nb_alpha = 0;                                    ///< OPTIMAL: the passes of `alpha*`
    double domain_mass = 1;
    double residual = 0, residual_rel = 0, residual0 = -1, t_diag = 0, t_lin = 0, t_total = 0;
    bool exhausted = false;
    bool failed = false;                                 ///< the pool refused memory
};

/// the input density of the solve, physical ( from the call's `dens_prm` ): its kind and what the host needs of it
struct DensityIn {
    int kind = 0;                                        ///< 0 uniform, 1 image, 2 gaussians, 3 image of degree 1
    // the image: `nx x ny` pixels from ( x0, y0 ), of side ( hx, hy ); its values in the input from `first`
    SI nx = 0, ny = 0, first = 0;
    double x0 = 0, y0 = 0, hx = 1, hy = 1;
    // the gaussians: ( cx, cy, sigma, mass ) each
    std::vector<double> g;
    // the image of degree 1: its knots ( physical ), its coefficients in the input from `first`
    std::vector<double> kx, ky;
};

/// THE CARD'S SOLVER of one call: the buffers, taken once for the finest level and used by every level
template<class Alloc>
struct Solver {
    const CudaQueue &queue;
    Alloc &allocator;
    Dims Gf;                                             ///< the finest level
    SI nnf;
    std::vector<Dims> levels;                            ///< the levels, finest first ( `prepare` )
    bool ok = true;

    // the vectors of a level ( na x nb, the finest's room )
    double *psi, *trial, *target, *mass, *dx, *rhs, *x, *r, *z, *p, *q, *id0, *d0;
    // geometry
    double *vx1, *vy1;
    signed char *ow1;
    unsigned char *flag1, *flag2;
    unsigned *mark;
    int *pos2, *expos, *list1, *check, *exl;
    Planes2 p2;
    ExactPolys ep;
    // the zone certificate ( `zones`, the default; false: the former certificates and the exact path with psi_max )
    bool zones = true;
    bool zone_predict = true;                            ///< ring 2 at once on the cells a seed of ring 2 cuts ( their support, `zones1_kernel` )
    int zone_f32 = 1;                                    ///< bit 0 ( the default ): the prediction of `zones1_kernel` in floats ( biased to "cut", exact by construction; 2080 Ti sharp 1024 14.0 -> 8.4 ns/seed ); ( timing only ) 32: no zone table in ring 1, 64: no integration in ring 1
    unsigned char *lvl, *zbadA, *zbadB;                  ///< the level of each cell ( 0, 1: ring 1 ); the bad zones of the last two tables
    float *zbx;                                          ///< the boxes of the cells ( floats rounded outward )
    double *zE;                                          ///< the sums of a table ( 2 per zone, side 1 at most )
    int zrounds = 0;                                     ///< the rounds of the last diagram
    bool ztrace = false;                                 ///< the phases of the zone certificate on stdout ( synchronized: slower )
    double *W;
    Extras xs;
    Counts *cnt;
    Counts hc{};
    // the faces out of ring 1, merged ( `ExRows` ) -- the host's copy and the card's
    ExRows exr;
    int *exr_buf = nullptr;
    double *exr_w = nullptr;
    SI exr_cap = 0;
    // ( the card's merge: room for `exm_cap` entries, the keys and weights twice ( the sorts ), the heads and their scan, cub's room )
    unsigned long long *exm_k = nullptr, *exm_w = nullptr;
    int *exm_h = nullptr;
    void *exm_tmp = nullptr;
    size_t exm_tmp_bytes = 0;
    SI exm_cap = 0;
    bool merge_check = false;                            ///< ( experiment ) the host's merge too, the rows compared ( stdout )
    // the exact path
    ExactOffsets eo;
    int rb = RB;                                         ///< the rings of `eo`
    double *pmax;
    // the cells under the floor ( `tau_limit` )
    int *bad = nullptr, *faces = nullptr, *nfaces = nullptr;
    unsigned char *active = nullptr, *below = nullptr;
    SI bad_cap = 0;
    // the preconditioner's trees
    double *g, *tb, *Di;
    // the reductions
    void *partials;
    Sum1 *s1a, *s1b;
    Sum2 *s2;
    Sum3 *s3;
    Err *err;
    MaxV *mx;
    Min1 *mn;
    CgScalars *cs;
    // the density of the current level
    int kind = 0;
    GImage gim{};
    GGauss gga{};
    GImage1 gi1{};
    double *i1_c = nullptr, *i1_k = nullptr, *i1_p = nullptr;
    double *img_v = nullptr, *img_s0 = nullptr, *img_s1 = nullptr, *img_s2 = nullptr, *gauss_d = nullptr;
    // timings
    double t_geom = 0, t_int = 0;

    Solver( const CudaQueue &queue, Alloc &allocator, int Na, int Nb ) : queue( queue ), allocator( allocator ), Gf( Dims::level( Na, Nb, 0 ) ), nnf( SI( Na ) * Nb ) {}

    template<class T>
    T *grab( SI count ) {
        if ( ! ok ) return nullptr;
        const SI bytes = ( SI( sizeof( T ) ) * std::max<SI>( count, 1 ) + 255 ) & ~SI( 255 );
        if ( measuring ) { arena_bytes += bytes; return reinterpret_cast<T *>( std::uintptr_t( 256 ) ); }
        if ( arena ) { T *res = reinterpret_cast<T *>( arena + arena_used ); arena_used += bytes; return res; }
        T *res = static_cast<T *>( take( allocator, bytes ) );
        if ( ! res ) ok = false;
        return res;
    }
    // ONE request to the pool for every buffer of fixed size ( `prepare` runs its requests twice: sized, then carved ) -- XLA's
    // allocator was seen to abort on freeing the fifty pieces of a call ( `bfc_allocator.cc`, once, not reproduced )
    bool measuring = false;
    unsigned char *arena = nullptr;
    SI arena_bytes = 0, arena_used = 0;
    std::vector<double *> nus;                           ///< the masses of the levels, finest first


    bool prepare( const std::vector<Dims> &lv, const DensityIn &din ) {
        const SI nn = nnf;
        levels = lv;
        measuring = true;
        buffers( din );
        measuring = false;
        arena = static_cast<unsigned char *>( take( allocator, arena_bytes ) );
        if ( ! arena ) return ok = false;
        buffers( din );
        arena = nullptr;
        if ( ! zones ) {
            zero_fill( queue, mark, SI( sizeof( unsigned ) ) * nn );
            zero_fill( queue, flag1, nn );
            zero_fill( queue, flag2, nn );
        }
        // the tables of the rare paths, and the exact path's offsets ( sorted by distance, `ExactKernel` )
        const Tab<1> t1 = make_tab<1>();
        const Tab<2> t2 = make_tab<2>();
        cuda_check( cudaMemcpyToSymbolAsync( c_tab1, &t1, sizeof( t1 ), 0, cudaMemcpyHostToDevice, queue.stream ), "copy of the ring-1 tables" );
        cuda_check( cudaMemcpyToSymbolAsync( c_tab2, &t2, sizeof( t2 ), 0, cudaMemcpyHostToDevice, queue.stream ), "copy of the ring-2 tables" );
        load_rings();
        return true;
    }

    /// the exact path's offsets of `rb` rings, sorted by distance ( `ExactKernel` )
    void load_rings() {
        std::vector<int> ox, oy;
        for ( int a = -rb; a <= rb; ++a ) for ( int b = -rb; b <= rb; ++b ) if ( a || b ) { ox.push_back( a ); oy.push_back( b ); }
        std::vector<int> ord( ox.size() );
        for ( size_t i = 0; i < ord.size(); ++i ) ord[ i ] = int( i );
        std::stable_sort( ord.begin(), ord.end(), [&]( int i, int j ) { return ox[ i ] * ox[ i ] + oy[ i ] * oy[ i ] < ox[ j ] * ox[ j ] + oy[ j ] * oy[ j ]; } );
        std::vector<int> sx, sy;
        std::vector<double> nk;
        for ( int i : ord ) { sx.push_back( ox[ i ] ); sy.push_back( oy[ i ] ); nk.push_back( std::hypot( double( ox[ i ] ), double( oy[ i ] ) ) ); }
        upload( const_cast<int *>( eo.ox ), sx.data(), SI( sx.size() ) ); upload( const_cast<int *>( eo.oy ), sy.data(), SI( sy.size() ) );
        upload( const_cast<double *>( eo.nk ), nk.data(), SI( nk.size() ) );
    }

    /// cells that outgrow the rings ( thin parts of the masses: they reach across seeds of almost no mass ): twice as many rings
    bool grow_rings( int n ) {
        rb = std::min( 2 * rb, n );
        const SI ne = SI( 2 * rb + 1 ) * ( 2 * rb + 1 ) - 1;
        eo = ExactOffsets{ grab<int>( ne ), grab<int>( ne ), grab<double>( ne ), int( ne ) };
        if ( ! ok ) return false;
        load_rings();
        return true;
    }

    /// every buffer of fixed size ( twice: `measuring`, then carved from `arena` )
    void buffers( const DensityIn &din ) {
        const SI nn = nnf;
        p2 = Planes2{}; ep = ExactPolys{}; xs = Extras{};
        for ( double **v : { &psi, &trial, &target, &mass, &dx, &rhs, &x, &r, &z, &p, &q, &id0, &d0 } ) *v = grab<double>( nn );
        W = grab<double>( 8 * nn );
        check = grab<int>( nn );
        if ( zones ) {                                   // ( a level and a box per cell, the tables: no plane, no polygon kept )
            lvl = grab<unsigned char>( nn ); zbadA = grab<unsigned char>( nn ); zbadB = grab<unsigned char>( nn );
            zbx = grab<float>( 4 * nn ); zE = grab<double>( 2 * nn );
        } else {
            vx1 = grab<double>( 8 * nn ); vy1 = grab<double>( 8 * nn ); ow1 = grab<signed char>( 8 * nn );
            flag1 = grab<unsigned char>( nn ); flag2 = grab<unsigned char>( nn ); mark = grab<unsigned>( nn );
            pos2 = grab<int>( nn ); expos = grab<int>( nn ); list1 = grab<int>( nn ); exl = grab<int>( nn );
        }
        const SI tot = TreeLayout::total_for( Gf.na, Gf.nb );
        g = grab<double>( tot ); tb = grab<double>( tot ); Di = grab<double>( tot );
        partials = grab<unsigned char>( SI( RED_GRID ) * RED_SLOT );
        s1a = grab<Sum1>( 1 ); s1b = grab<Sum1>( 1 ); s2 = grab<Sum2>( 1 ); s3 = grab<Sum3>( 1 ); err = grab<Err>( 1 ); mx = grab<MaxV>( 1 ); mn = grab<Min1>( 1 );
        cs = grab<CgScalars>( 1 ); cnt = grab<Counts>( 1 ); pmax = grab<double>( 1 );
        const SI ne = SI( 2 * RB + 1 ) * ( 2 * RB + 1 ) - 1;
        eo = ExactOffsets{ grab<int>( ne ), grab<int>( ne ), grab<double>( ne ), int( ne ) };
        // the lists of the flagged cells: room for a sixteenth of the cells in ring 2, grown when needed
        if ( ! zones ) { grow_ring2( std::max<SI>( nn / 16, 1024 ) ); grow_exact( 1024 ); }
        grow_extras( 16 * 1024 );
        // the masses of the levels; the density
        nus.clear();
        for ( const Dims &l : levels ) nus.push_back( grab<double>( l.nn() ) );
        if ( din.kind == 1 ) {
            const SI np = din.nx * din.ny, nt = ( din.nx + 1 ) * din.ny;
            img_v = grab<double>( np ); img_s0 = grab<double>( nt ); img_s1 = grab<double>( nt ); img_s2 = grab<double>( nt );
        }
        if ( din.kind == 2 ) gauss_d = grab<double>( SI( din.g.size() ) );
        if ( din.kind == 3 ) {
            i1_c = grab<double>( 4 * din.nx * din.ny ); i1_k = grab<double>( din.nx + din.ny + 2 ); i1_p = grab<double>( 6 * ( din.nx + 1 ) * din.ny );
        }
        exr_cap = 0;
        exm_cap = 0;
    }

    template<class T>
    void upload( T *dst, const T *src, SI n ) {
        if ( n > 0 ) cuda_check( cudaMemcpyAsync( dst, src, sizeof( T ) * n, cudaMemcpyHostToDevice, queue.stream ), "copy to the card ( grid solver )" );
        cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( grid solver upload )" );
    }
    template<class T>
    void down( T *dst, const T *src, SI n ) { if ( n > 0 ) read_back( queue, dst, src, n ); }

    // ( the lists of the flagged cells: `false` when the pool has no room, nothing changed and the solve going on -- `run` rejects the diagram )
    bool room() { const bool r = ok; ok = true; return r; }
    bool grow_ring2( SI cap ) {
        if ( cap <= p2.cap ) return true;
        Planes2 g = p2;
        g.vx = grab<double>( 16 * cap ); g.vy = grab<double>( 16 * cap ); g.ow = grab<signed char>( 16 * cap );
        g.cap = cap;
        if ( ! room() ) return false;
        p2 = g;
        return true;
    }
    bool grow_exact( SI cap ) {
        if ( cap <= ep.cap ) return true;
        ExactPolys g = ep;
        g.px = grab<double>( C * cap ); g.py = grab<double>( C * cap ); g.nb = grab<int>( C * cap ); g.n = grab<int>( cap );
        g.cap = cap;
        if ( ! room() ) return false;
        ep = g;
        return true;
    }
    bool grow_bad( SI cap ) {
        if ( cap <= bad_cap ) return true;
        bad = grab<int>( cap ); faces = grab<int>( C * cap ); nfaces = grab<int>( cap );
        active = grab<unsigned char>( cap ); below = grab<unsigned char>( cap );
        bad_cap = cap;
        return ok;
    }
    bool grow_extras( SI cap ) {
        if ( cap <= xs.cap ) return true;
        Extras g = xs;
        g.i = grab<int>( cap ); g.j = grab<int>( cap ); g.w = grab<double>( cap ); g.l = grab<unsigned char>( cap );
        g.cap = cap;
        if ( ! room() ) return false;
        xs = g;
        return true;
    }

    template<class Acc,class F>
    void red( SI n, const F &f, Acc *out ) {
        static_assert( sizeof( Acc ) <= RED_SLOT, "a reduction result larger than its slot in `partials`" );
        reduce( queue, n, f, static_cast<Acc *>( partials ), out );
    }

    // ---- the density of a level -----------------------------------------------------------------------------------
    /// the image of a level ( side `hl` ): its frame in index units, its values `Sh2 rho` ( `Sh2` the area of the box, physical:
    /// `na nb h^2` of the finest level, the same on every level ), its prefix sums
    /// `blur` > 0: the values blurred by a gaussian of that width ( physical ), on the host ( `grid/BlurValues.h`, the CPU's
    /// `ImageCells` ) -- the width continuation
    template<class TFP>
    bool image_level( const DensityIn &din, Strided<TFP,1> prm, double Sh2, double ox, double oy, double hl, double blur = 0 ) {
        const SI np = din.nx * din.ny, nt = ( din.nx + 1 ) * din.ny;
        ( void ) nt;
        const double hx = din.hx / hl, hy = din.hy / hl;
        if ( blur > 0 ) {
            const std::vector<double> v = blurred( din, prm, img_v, np, 1, blur / din.hx, blur / din.hy );
            std::vector<double> u( np );
            for ( SI i = 0; i < din.nx; ++i ) for ( SI j = 0; j < din.ny; ++j ) u[ j * din.nx + i ] = Sh2 * v[ i * din.ny + j ];   // ( `DensImage`: rows of y )
            upload( img_v, u.data(), np );
        } else
            launch_kernel( queue, &grid_image_values<TFP>, blocks_for( np ), BLOCK, 0, din.nx, din.ny, prm, din.first, Sh2, img_v );
        launch_kernel( queue, &grid_image_prefix, blocks_for( din.ny ), BLOCK, 0, din.nx, din.ny, hx, ( const double * ) img_v, img_s0, img_s1, img_s2 );
        gim.im = DensImage{ ( din.x0 - ox ) / hl - 0.5, ( din.y0 - oy ) / hl - 0.5, hx, hy, din.nx, din.ny, img_v, img_s0, img_s1, img_s2 };
        kind = 1;
        return true;
    }
    /// the gaussians of a level, widened by `blur` ( the continuation ): centres, widths in index units, masses `Sh2 / hl^2 m` ( the
    /// area of the box in index units )
    bool gauss_level( const DensityIn &din, double Sh2, double ox, double oy, double hl, double blur ) {
        const SI k = SI( din.g.size() / 4 );
        std::vector<double> h( 4 * k );
        for ( SI q = 0; q < k; ++q ) {
            const double *pr = din.g.data() + 4 * q, s = std::sqrt( pr[ 2 ] * pr[ 2 ] + blur * blur );
            h[ q ] = ( pr[ 0 ] - ox ) / hl - 0.5;
            h[ k + q ] = ( pr[ 1 ] - oy ) / hl - 0.5;
            h[ 2 * k + q ] = s / hl;
            h[ 3 * k + q ] = Sh2 / ( hl * hl ) * pr[ 3 ];
        }
        upload( gauss_d, h.data(), 4 * k );
        gga.g = DensGauss{ k, gauss_d, gauss_d + k, gauss_d + 2 * k, gauss_d + 3 * k };
        kind = 2;
        return true;
    }
    /// the image of degree 1 on a level: its knots in index units from its corner, its coefficients `Sh2 rho`, the prefixes
    /// the input's values of an image ( `K` per pixel, x the slowest ), read back once ( through `dev`, `K np` doubles ), blurred by
    /// `sx`, `sy` pixels ( each of the `K` as its own image: the Bernstein coefficients of degree 1 stay positive, their sum too )
    std::vector<double> img_host;
    template<class TFP>
    std::vector<double> blurred( const DensityIn &din, Strided<TFP,1> prm, double *dev, SI np, int K, double sx, double sy ) {
        if ( img_host.empty() ) {
            launch_kernel( queue, &grid_scaled_values<TFP>, blocks_for( K * np ), BLOCK, 0, K * np, prm, din.first, 1.0, dev );
            img_host.resize( K * np );
            down( img_host.data(), ( const double * ) dev, K * np );
        }
        std::vector<double> v = img_host;
        sdot::grid::blur_image_values( v.data(), int( din.nx ), int( din.ny ), sx, sy, K );
        return v;
    }
    /// the narrowest width of the continuation ( physical ): a quarter of the narrowest pixel, of the narrowest gaussian
    static double blur_min( const DensityIn &din ) {
        if ( din.kind == 1 ) return std::min( din.hx, din.hy ) / 4;
        if ( din.kind == 3 ) return std::min( ( din.kx.back() - din.kx[ 0 ] ) / double( din.nx ), ( din.ky.back() - din.ky[ 0 ] ) / double( din.ny ) ) / 4;
        double s = 1e300;
        for ( size_t q = 0; q < din.g.size() / 4; ++q ) s = std::min( s, din.g[ 4 * q + 2 ] );
        return s / 4;
    }

    template<class TFP>
    bool image1_level( const DensityIn &din, Strided<TFP,1> prm, double Sh2, double ox, double oy, double hl, double blur = 0 ) {
        const SI nx = din.nx, ny = din.ny;
        const double x0 = ( din.kx[ 0 ] - ox ) / hl - 0.5, y0 = ( din.ky[ 0 ] - oy ) / hl - 0.5;
        std::vector<double> k( nx + ny + 2 );
        for ( SI q = 0; q <= nx; ++q ) k[ q ] = ( din.kx[ q ] - din.kx[ 0 ] ) / hl;
        for ( SI q = 0; q <= ny; ++q ) k[ nx + 1 + q ] = ( din.ky[ q ] - din.ky[ 0 ] ) / hl;
        upload( i1_k, k.data(), nx + ny + 2 );
        if ( blur > 0 ) {
            std::vector<double> v = blurred( din, prm, i1_c, nx * ny, 4, blur * double( nx ) / ( din.kx.back() - din.kx[ 0 ] ), blur * double( ny ) / ( din.ky.back() - din.ky[ 0 ] ) );
            for ( double &c : v ) c *= Sh2;
            upload( i1_c, v.data(), 4 * nx * ny );
        } else
            launch_kernel( queue, &grid_scaled_values<TFP>, blocks_for( 4 * nx * ny ), BLOCK, 0, 4 * nx * ny, prm, din.first, Sh2, i1_c );
        launch_kernel( queue, &grid_image1_prefix, blocks_for( ny ), BLOCK, 0, nx, ny, ( const double * ) i1_k, ( const double * ) i1_c, i1_p );
        gi1.im = DensImage1{ nx, ny, x0, y0, i1_k, i1_k + nx + 1, i1_c, i1_p };
        kind = 3;
        return true;
    }

    template<class F>
    void with_density( F &&f ) {
        if ( kind == 3 ) f( gi1 );
        else if ( kind == 1 ) f( gim );
        else if ( kind == 2 ) f( gga );
        else f( GUnit{} );
    }

    // ---- one diagram ----------------------------------------------------------------------------------------------
    bool exhausted = false;
    SI n1 = 0;                                           ///< the flagged cells of the last diagram

    /// THE DIAGRAM OF `ps` on level n ( `Evaluator::run` ): the geometry, the masses, the weights of H
    bool run( const Dims &G, const double *ps, bool integrate = true ) {
        if ( zones ) return run_zones( G, ps );
        const SI nn = G.nn();
        const double t0 = grid_now();
        exhausted = false;
        launch_kernel( queue, &ring1_kernel, blocks_for( nn ), BLOCK, 0, G, ps, vx1, vy1, ow1 );
        zero_fill( queue, cnt, sizeof( Counts ) );
        launch_kernel( queue, &certify1_kernel, blocks_for( nn ), BLOCK, 0, G, ( const double * ) vx1, ( const double * ) vy1, ( const signed char * ) ow1,
                       flag1, list1, cnt );
        down( &hc, cnt, 1 );
        n1 = hc.n1;
        zero_fill( queue, flag2, nn );
        SI nex = 0;
        // ( a diagram whose flagged cells do not fit in the pool counts as exhausted: the trial is rejected like one out of the exact
        // path's reach, rather than the call refused. Doubled when there is room, else what this diagram needs )
        auto no_room = [&]() { exhausted = true; n1 = 0; return true; };
        if ( n1 ) {
            if ( n1 > p2.cap && ! grow_ring2( std::min( std::max( n1, 2 * p2.cap ), nnf ) ) && ! grow_ring2( n1 ) ) return no_room();
            launch_kernel( queue, &ring2_kernel, blocks_for( n1 ), BLOCK, 0, G, ps, ( const int * ) list1, n1, p2, pos2 );
            launch_kernel( queue, &neighbourhood_kernel, blocks_for( 9 * n1 ), BLOCK, 0, G, ( const int * ) list1, n1, mark, check, cnt );
            down( &hc, cnt, 1 );
            const SI nchk = hc.nchk;
            launch_kernel( queue, &cell_ok_kernel, blocks_for( nchk ), BLOCK, 0, G, ( const int * ) check, nchk, ( const unsigned char * ) flag1,
                           ( const double * ) vx1, ( const double * ) vy1, ( const signed char * ) ow1, p2, ( const int * ) pos2, flag2 );
            launch_kernel( queue, &promote_kernel, blocks_for( nchk ), BLOCK, 0, ( const int * ) check, nchk, mark, ( const unsigned char * ) flag2, flag1, list1, cnt );
            launch_kernel( queue, &exact_list_kernel, std::min<int>( blocks_for( nn ), 1024 ), BLOCK, 0, ( const int * ) list1, ( const Counts * ) cnt,
                           ( const unsigned char * ) flag2, exl, expos, cnt );
            down( &hc, cnt, 1 );
            n1 = hc.n1;
            nex = hc.nex;
            if ( nex ) {
                if ( nex > ep.cap && ! grow_exact( std::min( std::max( nex, 2 * ep.cap ), nnf ) ) && ! grow_exact( nex ) ) return no_room();
                red( nn, MaxOfFn{ ps }, mx );
                launch_kernel( queue, &copy_max, 1, 1, 0, ( const MaxV * ) mx, pmax );
                launch_kernel( queue, &exact_kernel, blocks_for( nex ), BLOCK, 0, G, ps, ( const double * ) pmax, ( const int * ) exl, nex, eo, ep, cnt );
                down( &hc, cnt, 1 );
                if ( hc.exhausted && rb < std::max( G.na, G.nb ) )
                    return grow_rings( std::max( G.na, G.nb ) ) && run( G, ps, integrate );
            }
            // ( a flagged cell has at most 16 faces in ring 2, `C` exact )
            const SI nxm = 16 * ( n1 - nex ) + SI( C ) * nex;
            if ( nxm > xs.cap && ! grow_extras( std::max( nxm, 2 * xs.cap ) ) && ! grow_extras( nxm ) ) return no_room();
        }
        if ( ! integrate )
            return true;
        const double t1 = grid_now();
        with_density( [&]( const auto &dens ) {
            using Dn = std::decay_t<decltype( dens )>;
            launch_kernel( queue, &integrate1_kernel<Dn>, blocks_for( nn ), BLOCK, 0, G, dens, ( const double * ) vx1, ( const double * ) vy1,
                           ( const signed char * ) ow1, ( const unsigned char * ) flag1, mass, W );
            if ( n1 )
                launch_kernel( queue, &integrate2_kernel<Dn>, blocks_for( n1 ), BLOCK, 0, G, dens, ( const int * ) list1, n1, ( const unsigned char * ) flag2,
                               ( const int * ) pos2, p2, mass, W, xs, cnt );
            if ( n1 )
                launch_kernel( queue, &integrate_flagged_kernel<Dn>, blocks_for( n1 ), BLOCK, 0, G, dens, ( const int * ) list1, n1, ( const unsigned char * ) flag2,
                               ( const int * ) pos2, ( const int * ) expos, p2, ep, mass, W, xs, cnt );
            if ( ! Dn::exact )
                launch_kernel( queue, &symmetrize_kernel, blocks_for( nn ), BLOCK, 0, G, W );
        } );
        exr.nr = 0;
        if ( n1 ) {
            down( &hc, cnt, 1 );
            exhausted = hc.exhausted != 0;
            if ( hc.nx > xs.cap ) { std::fprintf( stderr, "sdot grid solver ( card ): %u faces out of ring 1 for %lld places\n", hc.nx, ( long long ) xs.cap ); exhausted = true; }
            if ( hc.nx && ! merge_extras( G, std::min<SI>( hc.nx, xs.cap ) ) ) return false;
        }
        cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( grid diagram )" );   // ( the timing; the residual reads it back next )
        t_geom += t1 - t0;
        t_int += grid_now() - t1;
        return true;
    }

    /// THE DIAGRAM OF `ps` BY THE ZONE CERTIFICATE, fused: ring 1 on every cell ( built, integrated, into the first table ), then the
    /// cells of the bad zones rebuilt a level further, integrated again and into the table of the halves of the bad zones, until no
    /// zone is bad; the faces out of ring 1 merged at the end
    bool run_zones( const Dims &G, const double *ps ) {
        const SI nn = G.nn();
        const double t0 = grid_now();
        exhausted = false;
        n1 = 0;
        zero_fill( queue, cnt, sizeof( Counts ) );
        zero_fill( queue, lvl, nn );
        auto zero = [&]( unsigned *f ) { zero_fill( queue, f, sizeof( unsigned ) ); };
        double tz = grid_now();
        auto lap = [&]( const char *w ) {
            if ( ! ztrace ) return;
            cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( zones trace )" );
            const double t = grid_now(); std::printf( "    zones %-12s %8.3f ms\n", w, 1e3 * ( t - tz ) ); std::fflush( stdout ); tz = t;
        };
        int s = ZONE0, nza = ZoneTable::count( G.na, s ), nzb = ZoneTable::count( G.nb, s );
        zero_fill( queue, zE, sizeof( double ) * 2 * SI( nza ) * nzb );
        const ZoneTable zt0{ double( s ), nza, nzb, nullptr, 0, 1, zE };
        with_density( [&]( const auto &dens ) {
            using Dn = std::decay_t<decltype( dens )>;
            launch_kernel( queue, &zones1_kernel<Dn>, blocks_for( nn ), BLOCK, 0, G, dens, ps, zt0, zbx, mass, W, zone_predict ? check : nullptr, cnt, zone_f32 );
        } );
        lap( "ring 1" );
        down( &hc, cnt, 1 );
        bool pm = false;
        if ( hc.n1 ) {                                   // ( the predicted cells: level 2 at once, into the first table )
            const SI np = hc.n1;
            if ( SI( 64 ) * np > xs.cap ) {
                if ( ! grow_extras( std::max( 128 * np, 2 * xs.cap ) ) && ! grow_extras( 64 * np ) ) { exhausted = true; return true; }
                return run_zones( G, ps );
            }
            red( nn, MaxOfFn{ ps }, mx ); launch_kernel( queue, &copy_max, 1, 1, 0, ( const MaxV * ) mx, pmax ); pm = true;
            with_density( [&]( const auto &dens ) {
                using Dn = std::decay_t<decltype( dens )>;
                launch_kernel( queue, &zones_rebuild_kernel<Dn>, blocks_for( np ), BLOCK, 0, G, dens, ps, ( const double * ) pmax, ( const int * ) check, np,
                               eo, rb, lvl, zt0, zbx, mass, W, xs, cnt );
            } );
            lap( "predicted" );
        }
        n1 = hc.n1;
        unsigned char *bad = zbadA, *prev = zbadB;
        launch_kernel( queue, &zone_bad_kernel, blocks_for( SI( nza ) * nzb ), BLOCK, 0, G, zt0, bad, cnt );
        down( &hc, cnt, 1 );
        lap( "bad 0" );
        zrounds = 0;
        while ( hc.nzbad && zrounds < 64 ) {
            zero( &cnt->nrl ); zero( &cnt->nlive ); zero( &cnt->nzbad );
            launch_kernel( queue, &zone_touch_kernel, blocks_for( nn ), BLOCK, 0, G, ( const float * ) zbx, double( s ), nza, nzb, ( const unsigned char * ) bad, check, cnt );
            down( &hc, cnt, 1 );
            const SI nrl = hc.nrl;
            lap( "touch" );
            if ( ! nrl ) break;
            // ( room for the faces out of ring 1: a grown list loses the faces there, the diagram starts again )
            const SI need = SI( hc.nx ) + 64 * nrl;
            if ( need > xs.cap ) {
                if ( ! grow_extras( std::max( 2 * need, 2 * xs.cap ) ) && ! grow_extras( need ) ) { exhausted = true; return true; }
                return run_zones( G, ps );
            }
            if ( ! pm ) { red( nn, MaxOfFn{ ps }, mx ); launch_kernel( queue, &copy_max, 1, 1, 0, ( const MaxV * ) mx, pmax ); pm = true; }
            const int s2 = s / 2 >= ZMIN ? s / 2 : s, nz2a = ZoneTable::count( G.na, s2 ), nz2b = ZoneTable::count( G.nb, s2 );
            zero_fill( queue, zE, sizeof( double ) * 2 * SI( nz2a ) * nz2b );
            const ZoneTable zt{ double( s2 ), nz2a, nz2b, bad, nzb, s / s2, zE };
            with_density( [&]( const auto &dens ) {
                using Dn = std::decay_t<decltype( dens )>;
                launch_kernel( queue, &zones_rebuild_kernel<Dn>, blocks_for( nrl ), BLOCK, 0, G, dens, ps, ( const double * ) pmax, ( const int * ) check, nrl,
                               eo, rb, lvl, zt, zbx, mass, W, xs, cnt );
            } );
            lap( "rebuild" );
            std::swap( bad, prev );
            launch_kernel( queue, &zone_bad_kernel, blocks_for( SI( nz2a ) * nz2b ), BLOCK, 0, G, zt, bad, cnt );
            down( &hc, cnt, 1 );
            lap( "table" );
            if ( ztrace ) std::printf( "    zones round %d: %lld cells, %u live, %u bad zones\n", zrounds, ( long long ) nrl, hc.nlive, hc.nzbad );
            if ( ztrace && zrounds >= 3 && hc.nzbad ) {      // ( the first bad zones: their sums against their areas )
                std::vector<unsigned char> hb( SI( nz2a ) * nz2b );
                std::vector<double> he( 2 * SI( nz2a ) * nz2b );
                down( hb.data(), bad, SI( hb.size() ) ); down( he.data(), zE, SI( he.size() ) );
                int shown = 0;
                for ( SI z = 0; z < SI( hb.size() ) && shown < 6; ++z ) if ( hb[ z ] ) {
                    std::printf( "      zone ( %lld, %lld ) side %d: sum %.17g, tol scale %.3g\n", ( long long ) ( z / nz2b ), ( long long ) ( z % nz2b ), s2, he[ 2 * z ], he[ 2 * z + 1 ] );
                    ++shown;
                }
                std::vector<int> hr( nrl ); down( hr.data(), check, nrl );
                std::printf( "      cells:" ); for ( SI q = 0; q < std::min<SI>( nrl, 12 ); ++q ) std::printf( " ( %d, %d )", hr[ q ] / G.nb, hr[ q ] % G.nb ); std::printf( "\n" );
            }
            ++zrounds;
            if ( hc.exhausted ) { if ( rb < std::max( G.na, G.nb ) ) return grow_rings( std::max( G.na, G.nb ) ) && run_zones( G, ps ); break; }
            if ( ! hc.nlive ) break;                     // ( every cell of the bad zones exact: rounding )
            s = s2; nza = nz2a; nzb = nz2b;
        }
        exhausted = hc.exhausted != 0;
        nrebuilt = 0;
        with_density( [&]( const auto &dens ) {
            using Dn = std::decay_t<decltype( dens )>;
            if ( ! Dn::exact )
                launch_kernel( queue, &symmetrize_kernel, blocks_for( nn ), BLOCK, 0, G, W );
        } );
        exr.nr = 0;
        if ( hc.nx ) {
            const SI nx = std::min<SI>( hc.nx, xs.cap );
            launch_kernel( queue, &zones_stale_extras, blocks_for( nx ), BLOCK, 0, nx, xs, ( const unsigned char * ) lvl );
            if ( ! merge_extras( G, nx ) ) return false;
        }
        lap( "extras" );
        if ( ztrace ) std::printf( "    zones faces out of ring 1: %u\n", hc.nx );
        cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( grid diagram )" );
        t_geom += grid_now() - t0;
        return true;
    }
    SI nrebuilt = 0;

    /// THE FACES OUT OF RING 1, on the host ( `Evaluator::gather_extras` + `symmetrize` ): sorted by ( i, j ); for a density whose
    /// faces are not exact, each pair once per side at the mean of what both saw ( a face seen from one side only counts half );
    /// then by row for the card
    /// the faces out of ring 1 as rows ( `exr` ), on the card: the live ones as ( i, j ) keys ( twice when symmetrized ), sorted by
    /// weight then ( stable ) by key -- a fixed order, whatever the order the atomics wrote them in --, then the heads of the rows
    /// scanned. Two reads back: the number of entries, the number of rows
    bool merge_extras( const Dims &G, SI nx ) {
        const bool sym = kind != 0;
        const SI M = sym ? 2 * nx : nx;
        if ( M > exm_cap || 3 * M + 1 > exr_cap ) {
            const SI cap = 2 * M;
            size_t b0 = 0, b1 = 0;
            cub::DoubleBuffer<unsigned long long> dk( nullptr, nullptr ), dv( nullptr, nullptr );
            cub::DeviceRadixSort::SortPairs( nullptr, b0, dk, dv, int( cap ), 0, 64, queue.stream );
            cub::DeviceScan::ExclusiveSum( nullptr, b1, ( int * ) nullptr, ( int * ) nullptr, int( cap ), queue.stream );
            exm_tmp_bytes = std::max( b0, b1 );
            exm_k = grab<unsigned long long>( 2 * cap ); exm_w = grab<unsigned long long>( 2 * cap );
            exm_h = grab<int>( 2 * cap + 1 ); exm_tmp = grab<unsigned char>( SI( exm_tmp_bytes ) );
            exr_cap = 3 * cap + 1;
            exr_buf = grab<int>( exr_cap ); exr_w = grab<double>( cap );
            if ( ! room() ) return false;
            exm_cap = cap;
        }
        unsigned *ne_d = reinterpret_cast<unsigned *>( exm_h + 2 * exm_cap );
        zero_fill( queue, ne_d, sizeof( unsigned ) );
        launch_kernel( queue, &ex_keys_kernel, blocks_for( nx ), BLOCK, 0, nx, xs, sym, exm_k, exm_w, ne_d );
        unsigned ne_h = 0;
        down( &ne_h, ( const unsigned * ) ne_d, 1 );
        const SI ne = ne_h;
        if ( ! ne ) { exr.nr = 0; return true; }
        // ( by weight, the keys along; then by key, stable: a fixed order )
        cub::DoubleBuffer<unsigned long long> K( exm_k, exm_k + exm_cap ), W( exm_w, exm_w + exm_cap );
        size_t bytes = exm_tmp_bytes;
        cuda_check( cub::DeviceRadixSort::SortPairs( exm_tmp, bytes, W, K, int( ne ), 0, 64, queue.stream ), "sort of the faces ( weights )" );
        int top = 1;                                     // ( the bits of the largest index: i, j < na nb )
        while ( ( SI( 1 ) << top ) < G.nn() ) ++top;
        bytes = exm_tmp_bytes;
        cuda_check( cub::DeviceRadixSort::SortPairs( exm_tmp, bytes, K, W, int( ne ), 0, 32 + top, queue.stream ), "sort of the faces ( keys )" );
        int *head = exm_h, *pos = exm_h + exm_cap;
        launch_kernel( queue, &ex_heads_kernel, blocks_for( ne ), BLOCK, 0, ne, ( const unsigned long long * ) K.Current(), head );
        bytes = exm_tmp_bytes;
        cuda_check( cub::DeviceScan::ExclusiveSum( exm_tmp, bytes, head, pos, int( ne ), queue.stream ), "scan of the rows of the faces" );
        int *rows = exr_buf, *beg = exr_buf + ne, *cols = exr_buf + 2 * ne + 1;
        int *nr_d = reinterpret_cast<int *>( ne_d );
        launch_kernel( queue, &ex_rows_kernel, blocks_for( ne ), BLOCK, 0, ne, ( const unsigned long long * ) K.Current(), ( const unsigned long long * ) W.Current(),
                       ( const int * ) head, ( const int * ) pos, rows, beg, cols, exr_w, nr_d );
        int nr = 0;
        down( &nr, ( const int * ) nr_d, 1 );
        exr = ExRows{ rows, beg, cols, exr_w, SI( nr ) };
        if ( merge_check ) check_merge( G, nx, ne );
        return true;
    }

    /// ( `merge_check` ) the host's former merge of the same faces: per row, sum w, sum w i and sum w j against the card's rows
    void check_merge( const Dims &G, SI nx, SI ne ) {
        std::vector<int> hi( nx ), hj( nx );
        std::vector<double> hw( nx );
        down( hi.data(), xs.i, nx ); down( hj.data(), xs.j, nx ); down( hw.data(), xs.w, nx );
        const SI nr = exr.nr;
        std::vector<int> rows( nr ), beg( nr + 1 ), cols( ne );
        std::vector<double> w( ne );
        down( rows.data(), exr.rows, nr ); down( beg.data(), exr.beg, nr + 1 ); down( cols.data(), exr.cols, ne ); down( w.data(), exr.w, ne );
        const bool sym = kind != 0;
        std::vector<double> a( 3 * G.nn(), 0.0 ), b( 3 * G.nn(), 0.0 );
        for ( SI q = 0; q < nx; ++q ) {
            if ( hi[ q ] < 0 ) continue;
            const double v = sym ? hw[ q ] / 2 : hw[ q ];
            auto add = [&]( int i, int j ) { a[ 3 * SI( i ) ] += v; a[ 3 * SI( i ) + 1 ] += v * ( j / G.nb ); a[ 3 * SI( i ) + 2 ] += v * ( j % G.nb ); };
            add( hi[ q ], hj[ q ] ); if ( sym ) add( hj[ q ], hi[ q ] );
        }
        bool sorted = true;
        for ( SI r = 0; r < nr; ++r ) {
            if ( r && rows[ r ] <= rows[ r - 1 ] ) sorted = false;
            for ( int e = beg[ r ]; e < beg[ r + 1 ]; ++e ) {
                const int i = rows[ r ], j = cols[ e ];
                b[ 3 * SI( i ) ] += w[ e ]; b[ 3 * SI( i ) + 1 ] += w[ e ] * ( j / G.nb ); b[ 3 * SI( i ) + 2 ] += w[ e ] * ( j % G.nb );
            }
        }
        double dm = 0, am = 0;
        for ( size_t k = 0; k < a.size(); ++k ) { dm = std::max( dm, std::abs( a[ k ] - b[ k ] ) ); am = std::max( am, std::abs( a[ k ] ) ); }
        std::printf( "    merge check: %lld faces, %lld entries, %lld rows, rows sorted %d, max |host - card| %.2e ( max %.2e )\n",
                     ( long long ) nx, ( long long ) ne, ( long long ) nr, int( sorted ), dm, am );
        std::fflush( stdout );
    }

    // ---- the linear system ------------------------------------------------------------------------------------------
    TreeLayout tl;

    /// the preconditioner of the last diagram's H
    void build_precond( const Dims &G ) {
        const SI nn = G.nn();
        tl = TreeLayout::of( G.na, G.nb );
        launch_kernel( queue, &conductances_kernel, blocks_for( nn ), BLOCK, 0, G, ( const double * ) W, d0, g, tb );
        if ( exr.nr )
            launch_kernel( queue, &ex_conductances_kernel, blocks_for( exr.nr ), BLOCK, 0, G, exr, d0, g, tb );
        launch_kernel( queue, &inverse_kernel, blocks_for( nn ), BLOCK, 0, nn, ( const double * ) d0, id0 );
        if ( ! tl.coarse() )                             // ( sides of 1 or 2: no coarser grid, Jacobi alone )
            return;
        for ( double *t : { g, tb } ) {
            for ( int la = 1; la <= tl.La; ++la )
                launch_kernel( queue, &restrict_a_kernel, blocks_for( SI( tl.sa[ la ] ) * G.nb ), BLOCK, 0, tl, t, la );
            launch_kernel( queue, &pyramid_kernel, int( tl.rows ), BLOCK, 0, tl, t, ( const double * ) nullptr );
        }
        launch_kernel( queue, &scaling_kernel, blocks_for( tl.total() - tl.first() ), BLOCK, 0, tl, ( const double * ) g, ( const double * ) tb, Di );
    }

    /// z += the coarse part of M r ( `g( 0, 0 )` holds r )
    void apply_precond( const Dims &G ) {
        if ( ! tl.coarse() )
            return;
        for ( int la = 1; la <= tl.La; ++la )
            launch_kernel( queue, &restrict_a_kernel, blocks_for( SI( tl.sa[ la ] ) * G.nb ), BLOCK, 0, tl, g, la );
        launch_kernel( queue, &pyramid_kernel, int( tl.rows ), BLOCK, 0, tl, g, ( const double * ) Di );
        launch_kernel( queue, &prolong_b_kernel, int( tl.rows ), BLOCK, 0, tl, g );
        for ( int la = tl.La; la >= 2; --la )
            launch_kernel( queue, &prolong_a_kernel, blocks_for( SI( tl.sa[ la - 1 ] ) * G.nb ), BLOCK, 0, tl, g, la );
        launch_kernel( queue, &final_kernel, blocks_for( G.nn() ), BLOCK, 0, tl, ( const double * ) g, z );
    }

    /// PCG on `H x = b` ( `pcg_fused` ): the iterates at zero mean, stopped on `| r | <= rtol | b |`. Returns the iterations.
    int pcg( const Dims &G, const double *b, double rtol, int maxit ) {
        const SI nn = G.nn();
        Sum1 h1;
        red( nn, CgInitFn{ b, id0, x, r, z, p, g }, s1a );
        down( &h1, s1a, 1 );
        const double nb = std::sqrt( h1.s );
        if ( nb == 0 ) return 0;
        apply_precond( G );
        red( nn, CgPassCFn{ r, z }, s3 );
        launch_kernel( queue, &cg_beta_kernel, 1, 1, 0, cs, ( const Sum3 * ) s3, double( nn ), 1 );
        int it = 0;
        for ( ; it < maxit; ++it ) {
            launch_kernel( queue, &cg_direction_kernel, blocks_for( nn ), BLOCK, 0, nn, ( const CgScalars * ) cs, ( const double * ) z, p );
            red( nn, MatvecFn{ G, W, p, q }, s1a );
            if ( exr.nr ) red( exr.nr, MatvecExFn{ exr, p, q }, s1b );
            launch_kernel( queue, &cg_alpha_kernel, 1, 1, 0, cs, ( const Sum1 * ) s1a, ( const Sum1 * ) ( exr.nr ? s1b : nullptr ) );
            red( nn, CgUpdateFn{ cs, p, q, id0, x, r, z, g }, s1a );
            down( &h1, s1a, 1 );
            if ( std::sqrt( h1.s ) <= rtol * nb ) { ++it; break; }
            apply_precond( G );
            red( nn, CgPassCFn{ r, z }, s3 );
            launch_kernel( queue, &cg_beta_kernel, 1, 1, 0, cs, ( const Sum3 * ) s3, double( nn ), 0 );
        }
        return it;
    }

    // ---- Newton ----------------------------------------------------------------------------------------------------
    Err err_of( SI nn, const double *t, bool log = false ) {
        Err e;
        red( nn, ErrFn{ mass, t, log }, err );
        down( &e, err, 1 );
        e.log = log;
        return e;
    }

    /// THE CELLS THAT A START OR A STEP LEFT ( NEARLY ) EMPTY ( `newton::repair` of the CPU ): each one searches its own psi, one
    /// diagram per round ( the state in the CG's vectors, free between two solves ). On return the diagram is that of `ps`
    bool repair( const Dims &G, double *ps, Stats &st ) {
        const SI nn = G.nn();
        red( nn, SmallFn{ mass, target }, s1a );
        Sum1 small;
        down( &small, s1a, 1 );
        if ( ! sp::WarmRepair::worth( small.s, double( nn ) ) )
            return true;
        RepairState rs{ r, z, p, q };
        launch_kernel( queue, &repair_init_kernel, blocks_for( nn ), BLOCK, 0, nn, rs );
        for ( int round = 0; round < sp::WarmRepair::MAX_ROUNDS; ++round ) {
            launch_kernel( queue, &repair_round_kernel, blocks_for( nn ), BLOCK, 0, nn, ( const double * ) mass, ( const double * ) target, ps, rs, rhs );
            red( nn, SumOf{ rhs }, s1a );
            Sum1 moved;
            down( &moved, s1a, 1 );
            if ( moved.s == 0 )
                break;
            if ( ! run( G, ps ) ) return false;
            ++st.nb_diag;
            if ( exhausted )
                break;
        }
        return true;
    }

    /// THE LIMIT OF THE STEP ( `newton::tau_limit` of the CPU, `sdotplan/Bounds.h` ): the trial at `tau` left cells under the floor.
    /// Each one, its edges frozen as in the accepted diagram ( put back for that ), bisected on `tau`: `res` the largest `tau` that
    /// keeps them all above the floor, 0 when they do not fall with their edges frozen. An edge may still appear before: the trial checks
    /// ( `res = -1`: none of them falls at `tau` )
    bool crossing( const Dims &G, double tau, double eps0, double &res ) {
        const SI nn = G.nn();
        res = -1;
        zero_fill( queue, cnt, sizeof( Counts ) );
        if ( ! grow_bad( std::max<SI>( nnf / 32, 1024 ) ) ) return false;
        // ( as many as the room: a step that empties more cells than that is left to the damping alone )
        red( nn, FloorCountFn{ mass, eps0 }, s1a );
        Sum1 nbs;
        down( &nbs, s1a, 1 );
        const SI nb = SI( nbs.s );
        if ( nb > bad_cap || nb == 0 )
            return true;
        launch_kernel( queue, &under_floor_kernel, blocks_for( nn ), BLOCK, 0, nn, ( const double * ) mass, eps0, bad, cnt );
        if ( ! run( G, psi, false ) ) return false;
        if ( exhausted )
            return true;
        if ( zones )
            launch_kernel( queue, &zones_frozen_faces_kernel, blocks_for( nb ), BLOCK, 0, G, psi, ( const double * ) pmax, eo, rb, ( const unsigned char * ) lvl,
                           ( const int * ) bad, nb, faces, nfaces, active );
        else
            launch_kernel( queue, &frozen_faces_kernel, blocks_for( nb ), BLOCK, 0, G, ( const int * ) bad, nb, ( const unsigned char * ) flag1, ( const unsigned char * ) flag2,
                           ( const signed char * ) ow1, ( const int * ) pos2, ( const int * ) expos, p2, ep, faces, nfaces, active );
        auto falling = [&]( double s ) {
            zero_fill( queue, cnt, sizeof( Counts ) );
            with_density( [&]( const auto &dens ) {
                using Dn = std::decay_t<decltype( dens )>;
                launch_kernel( queue, &frozen_mass_kernel<Dn>, blocks_for( nb ), BLOCK, 0, G, dens, ( const int * ) bad, nb, ( const int * ) faces, ( const int * ) nfaces,
                               ( const double * ) psi, ( const double * ) x, s, eps0, ( const unsigned char * ) active, below, cnt );
            } );
            down( &hc, cnt, 1 );
            return hc.nfell != 0;
        };
        if ( ! falling( tau ) )
            return true;
        std::swap( active, below );
        double lo = 0, hi = tau;
        for ( int round = 0; round < 48 && hi > 1e-10 && ! ( lo > 0 && hi - lo <= 0.05 * hi ); ++round ) {
            const double mid = ( lo + hi ) / 2;
            if ( ! falling( mid ) ) lo = mid;
            else { hi = mid; std::swap( active, below ); }
        }
        res = lo;
        return true;
    }
    bool tau_limit( const Dims &G, double tau, double eps0, double &res ) {
        if ( ! crossing( G, tau, eps0, res ) ) return false;
        res = std::max( res, 0.0 );
        return true;
    }
    /// `alpha*` along `x` from `psi` ( the diagram of `psi` there ): every cell, frozen ( `AlphaGridFn` ); `tau` when none falls
    bool alpha_star( const Dims &G, double tau, double eps0, double &res ) {
        const SI nn = G.nn();
        with_density( [&]( const auto &dens ) {
            using Dn = std::decay_t<decltype( dens )>;
            red( nn, AlphaGridFn<Dn>{ G, dens, psi, x, tau, eps0, zones, pmax, eo, rb, lvl, flag1, flag2, ow1, pos2, expos, p2, ep }, mn );
        } );
        Min1 h;
        down( &h, mn, 1 );
        res = h.m < tau ? h.m : tau;
        return true;
    }
    double dual_slope( SI nn ) {
        red( nn, DualSlopeFn{ target, mass, x }, s1b );
        Sum1 h;
        down( &h, s1b, 1 );
        return h.s;
    }

    /// DAMPED NEWTON on level n ( `GridNewton2D.h::newton` ): `target` the masses in index units, `psi` the start and the solution.
    /// `domain`: what the domain holds, from the coarsest level ( a start interpolated across very sharp masses can have cells that a
    /// far seed should cut and that the certificates of the rings let through )
    void newton( const Dims &G, double tol_rel, double tol_abs, double S, const Options &o, Stats &st, double domain = 0, bool repair_start = true,
                 bool at_psi = false ) {
        const SI nn = G.nn();
        auto done = [&]( const Err &e ) { return e.rel <= tol_rel || e.abs <= tol_abs * S; };
        if ( ! at_psi ) {                                // ( `at_psi`: the caller has just run the diagram of `psi` )
            if ( ! run( G, psi ) ) { st.failed = true; return; }
            ++st.nb_diag;
        }
        // the targets scaled to what the domain holds ( a density with mass outside of it ), as `sdotplan/Solve.h` does
        {
            Sum2 h2;
            red( nn, Sum2Fn{ mass, target }, s2 );
            down( &h2, s2, 1 );
            const double sm = domain > 0 ? domain * S : h2.s0;
            launch_kernel( queue, &scale_kernel, blocks_for( nn ), BLOCK, 0, nn, ( const double * ) target, sm / h2.s1, target );
            st.domain_mass = sm / S;
        }
        Err e = err_of( nn, target );
        if ( st.residual0 < 0 ) st.residual0 = e.abs / S;
        double min_t;
        {
            Min1 h1;
            red( nn, MinOfFn{ target }, mn );
            down( &h1, mn, 1 );
            min_t = h1.m;
        }
        if ( repair_start && e.mmin < sp::WarmRepair::LO * min_t ) {
            if ( ! repair( G, psi, st ) ) { st.failed = true; return; }
            e = err_of( nn, target );
            if ( ! ( e.mmin > 0 ) ) {                    // ( too many cells, or a search that failed: the last resort is the Voronoi )
                zero_fill( queue, psi, SI( sizeof( double ) ) * nn );
                if ( ! run( G, psi ) ) { st.failed = true; return; }
                ++st.nb_diag;
                e = err_of( nn, target );
            }
        }
        const double eps0 = 0.5 * std::min( e.mmin, sp::WarmRepair::LO * min_t );
        bool stuck = false;
        // the residual of each iteration ( `sdotplan/NewtonRules.h` ), the first `tau` of each ( `grid/GridSteps.h` )
        namespace gs = sdot::grid;
        sp::ResidualRule rule( o.robust & gs::R_LOG ? o.residual : gs::RES_LIN, gs::NO_START_PHASE, sp::CRUSH_RESIDUAL );
        gs::GridStep step;
        step.kind = o.step;
        step.first.on = o.robust & gs::R_STEP;
        for ( int it = 1; it <= o.max_iter && ! done( e ) && ! exhausted; ++it ) {
            const int res = rule.choose( e.rel, e.xmin );
            if ( res == gs::RES_LOG && ! e.log ) e = err_of( nn, target, true );
            const double nr = e.merit( res );
            const double tl0 = grid_now();
            build_precond( G );
            red( nn, RhsFn{ target, mass, rhs, res, e.c() }, s1b );
            launch_kernel( queue, &sub_mean_kernel, blocks_for( nn ), BLOCK, 0, nn, rhs, ( const Sum1 * ) s1b );
            st.lin_nb_iter += pcg( G, rhs, o.cg_rtol, 20000 );
            st.t_lin += grid_now() - tl0;
            // the damping ( `grid/GridSteps.h::GridStep` ): each refused trial says where the next one goes
            double tau_min = 1e-6, alpha = -1;
            if ( step.wants_alpha( e.xmin ) ) {
                if ( ! alpha_star( G, step.first.first(), eps0, alpha ) ) { st.failed = true; return; }
                ++st.nb_alpha;
            }
            double tau = step.first_trial( alpha, tau_min );
            const double g0 = step.dual() ? dual_slope( nn ) : 0.0;
            int limit_rounds = 0;
            bool redo = false, floor_met = false;
            while ( true ) {
                launch_kernel( queue, &axpy_kernel, blocks_for( nn ), BLOCK, 0, nn, ( const double * ) psi, tau, ( const double * ) x, trial );
                if ( ! run( G, trial ) ) { st.failed = true; return; }
                ++st.nb_diag;
                Err e2 = err_of( nn, target, res == gs::RES_LOG );
                const double g1 = step.dual() ? dual_slope( nn ) : 0.0;
                double t_floor = 1e300;
                if ( ! exhausted && e2.mmin <= eps0 ) {
                    floor_met = true;
                    if ( step.exact_floor() && limit_rounds < 8 ) {
                        ++limit_rounds;
                        double al;
                        if ( ! tau_limit( G, tau, eps0, al ) ) { st.failed = true; return; }
                        if ( ! ( al > 0 ) ) {
                            limit_rounds = 8;            // ( no limit: the damping alone -- on the trial again when its merit may let the repair take it )
                            if ( ! exhausted && e2.merit( res ) <= ( 1 - tau / 2 ) * nr )
                                continue;
                        } else
                            t_floor = al;
                    }
                }
                // ( a trial whose cells outgrow the exact path is rejected like one that empties a cell; TRIALS: the floor refuses )
                const bool floor_refused = t_floor < 1e300 || ( ! step.exact_floor() && e2.mmin <= eps0 );
                if ( ! floor_refused && ! exhausted && e2.merit( res ) <= ( 1 - tau / 2 ) * nr ) {
                    if ( e2.mmin <= eps0 ) {
                        if ( ! repair( G, trial, st ) ) { st.failed = true; return; }
                        e2 = err_of( nn, target, res == gs::RES_LOG );
                    }
                    if ( ! exhausted && e2.mmin > eps0 && e2.merit( res ) <= ( 1 - tau / 2 ) * nr ) { e = e2; break; }
                }
                const double tn = step.next( tau, t_floor, g0, g1 );
                if ( t_floor < 1e300 ) tau_min = std::min( tau_min, tn / 64 );
                tau = tn;
                ++st.nb_backtracks;
                if ( tau < tau_min ) {
                    // ( a refused step of the log residual: the iteration again in LIN, `ResidualRule` )
                    if ( res == gs::RES_LOG ) { rule.refused( e.xmin ); redo = true; }
                    else stuck = true;
                    break;
                }
            }
            // ( no step: the last accepted weights stay, with their outputs )
            if ( stuck || redo ) {
                if ( ! run( G, psi ) ) { st.failed = true; return; }
                ++st.nb_diag;
                if ( redo ) { e = err_of( nn, target ); --it; continue; }
                break;
            }
            step.accepted( tau, floor_met );
            st.nb_log_iter += res == gs::RES_LOG;
            std::swap( psi, trial );
            ++st.nb_iter;
        }
        st.residual = e.abs / S;
        st.residual_rel = e.rel;
        st.exhausted = st.exhausted || exhausted;
        st.status = sdot::grid::level_status( done( e ), stuck, exhausted, st.residual, st.residual_rel, tol_abs, tol_rel );
    }

    /// the potential integrals of the last diagram ( zones only: the former certificates keep their cells elsewhere -- NaN,
    /// said by the output )
    void potential( const Dims &G, double ox, double oy, double h, const sdot::grid::PixelPotential &pot ) {
        const SI nv = SI( pot.nx ) * pot.ny * 4;
        zero_fill( queue, pot.out, SI( sizeof( double ) ) * nv );
        if ( zones )
            launch_kernel( queue, &zones_potential_kernel, blocks_for( G.nn() ), BLOCK, 0, G, ( const double * ) psi, ( const double * ) pmax, eo, rb,
                           ( const unsigned char * ) lvl, ox, oy, h, pot );
        else
            cuda_check( cudaMemsetAsync( pot.out, 0xff, sizeof( double ) * size_t( nv ), queue.stream ), "potential integrals: not available" );
    }

    /// the moments of the last diagram ( level n ) into `dx` ( bx ), `rhs` ( by ), `trial` ( m2 )
    void moments( const Dims &G ) {
        const SI nn = G.nn();
        with_density( [&]( const auto &dens ) {
            using Dn = std::decay_t<decltype( dens )>;
            if ( zones ) {
                launch_kernel( queue, &zones_moments_kernel<Dn>, blocks_for( nn ), BLOCK, 0, G, dens, ( const double * ) psi, ( const double * ) pmax, eo, rb,
                               ( const unsigned char * ) lvl, dx, rhs, trial );
                return;
            }
            launch_kernel( queue, &moments1_kernel<Dn>, blocks_for( nn ), BLOCK, 0, G, dens, ( const double * ) vx1, ( const double * ) vy1,
                           ( const signed char * ) ow1, ( const unsigned char * ) flag1, dx, rhs, trial );
            if ( n1 )
                launch_kernel( queue, &moments_flagged_kernel<Dn>, blocks_for( n1 ), BLOCK, 0, G, dens, ( const int * ) list1, n1, ( const unsigned char * ) flag2,
                               ( const int * ) pos2, ( const int * ) expos, p2, ep, dx, rhs, trial );
        } );
    }

};

/// THE SOLVE ( `GridNewton2D.h::solve` ): `nu` the masses of the diracs ( C order ), `w0` a start ( physical weights ) or none,
/// the outputs physical. Returns the stats. The width continuation as the CPU's ( `grid/GridSteps.h::width_continuation`, on the
/// finest level ): an image whose Voronoi leaves a cell under `conv_threshold`, a warm start that does the same on more cells than the
/// repair takes, a finest level that failed ( from its start, the better of the two kept ).
template<class Alloc,class TFN,class TFW,class TFP,class TFO>
Stats solve( const CudaQueue &queue, Alloc &allocator, int Na, int Nb, double ox, double oy, double h, const DensityIn &din, Strided<TFP,1> prm,
             Strided<TFN,1> nu_in, Strided<TFW,1> w0_in, bool has_w0, const Options &o,
             StridedOut<TFO,1> weights, StridedOut<TFO,1> masses, StridedOut<TFO,2> bary, TFO *cost ) {
    namespace gs = sdot::grid;
    Stats st;
    const double t0 = grid_now();
    Solver<Alloc> sv( queue, allocator, Na, Nb );
    sv.zones = o.zones;
    // THE LEVELS: level l has ceil( Na / 2^l ) x ceil( Nb / 2^l ) cells of side 2^l h over the same box ( `Dims` ), down to a
    // longest side of n0 or under
    const int Nm = std::max( Na, Nb ), n0r = has_w0 ? Nm : std::min( std::max( o.n0, 32 ), Nm );
    std::vector<Dims> lv{ Dims::level( Na, Nb, 0 ) };
    while ( std::max( lv.back().na, lv.back().nb ) > n0r && int( lv.size() ) < 30 ) lv.push_back( Dims::level( Na, Nb, int( lv.size() ) ) );
    const double Sh2 = double( Na ) * Nb * h * h;        // ( the area of the box, physical )
    if ( ! sv.prepare( lv, din ) ) { st.failed = true; return st; }
    auto trace = [&]( const char *what ) {
        if ( ! o.trace ) return;
        cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( trace )" );
        std::printf( "  grid card: %-28s %8.4f s ( diagrams %.4f, linear %.4f )\n", what, grid_now() - t0, sv.t_geom + sv.t_int, st.t_lin );
        std::fflush( stdout );
    };
    trace( "buffers" );
    const SI nnf = SI( Na ) * Nb;
    // the masses of each level: sums over the blocks of the finest ( normalized to 1 ), coarsest last
    const std::vector<double *> &nus = sv.nus;
    {
        double *f = nus[ 0 ];
        launch_kernel( queue, &read_input<TFN>, blocks_for( nnf ), BLOCK, 0, nnf, nu_in, 1.0, f );
        Sum1 h1;
        sv.red( nnf, SumOf{ f }, sv.s1a );
        sv.down( &h1, sv.s1a, 1 );
        launch_kernel( queue, &scale_kernel, blocks_for( nnf ), BLOCK, 0, nnf, ( const double * ) f, 1 / h1.s, f );
        for ( size_t l = 0; l + 1 < lv.size(); ++l )
            launch_kernel( queue, &coarsen_kernel, blocks_for( lv[ l + 1 ].nn() ), BLOCK, 0, lv[ l ], ( const double * ) nus[ l ], nus[ l + 1 ] );
    }
    trace( "masses of the levels" );
    auto density = [&]( double hl, double blur ) {
        if ( din.kind == 1 ) return sv.image_level( din, prm, Sh2, ox, oy, hl, blur );
        if ( din.kind == 2 ) return sv.gauss_level( din, Sh2, ox, oy, hl, blur );
        if ( din.kind == 3 ) return sv.image1_level( din, prm, Sh2, ox, oy, hl, blur );
        sv.kind = 0;
        return true;
    };
    auto add = [&]( const Stats &sl ) {
        st.nb_iter += sl.nb_iter; st.nb_diag += sl.nb_diag; st.nb_backtracks += sl.nb_backtracks; st.lin_nb_iter += sl.lin_nb_iter;
        st.nb_log_iter += sl.nb_log_iter; st.nb_alpha += sl.nb_alpha; st.t_lin += sl.t_lin; ++st.nb_levels;
        if ( st.residual0 < 0 ) st.residual0 = sl.residual0;
        st.failed = st.failed || sl.failed;
        st.exhausted = st.exhausted || sl.exhausted;
    };
    auto level_of = [&]( int l, double blur ) {          // ( the density of level `l` at the width `blur`, its targets in index units )
        const Dims &G = lv[ l ];
        if ( ! density( h * double( 1 << l ), blur ) ) { st.failed = true; return false; }
        launch_kernel( queue, &scale_kernel, blocks_for( G.nn() ), BLOCK, 0, G.nn(), ( const double * ) nus[ l ], G.ha * G.hb, sv.target );
        return true;
    };
    // the smallest ratio mass / target ( the targets scaled to what the domain holds ) of `sv.psi` on level `l` at the width `b`;
    // `nlo`: the cells under `WarmRepair::LO` of their targets
    struct Ratio { double r = 0, nlo = 0; };
    auto ratio_at = [&]( int l, double b ) {
        Ratio r;
        const Dims &G = lv[ l ];
        if ( st.failed || ! level_of( l, b ) || ! sv.run( G, sv.psi ) ) { st.failed = true; return r; }
        ++st.nb_diag;
        Sum2 h2;
        sv.red( G.nn(), Sum2Fn{ sv.mass, sv.target }, sv.s2 );
        sv.down( &h2, sv.s2, 1 );
        const Err e = sv.err_of( G.nn(), sv.target );
        Sum1 small;
        sv.red( G.nn(), SmallFn{ sv.mass, sv.target }, sv.s1a );
        sv.down( &small, sv.s1a, 1 );
        r.r = h2.s0 > 0 ? e.xmin * h2.s1 / h2.s0 : 0.0;
        r.nlo = small.s;
        return r;
    };
    // THE WIDTH CONTINUATION OF A LEVEL from `sv.psi`, at the tolerances of the finest level ( the weights kept on the host when a
    // width is tried: the pool of the card has no vector to spare )
    auto run_blur = [&]( int l ) {
        const Dims &G = lv[ l ];
        const double S = G.ha * G.hb;
        std::vector<double> keep( G.nn() );
        gs::width_continuation( h * Nm, Solver<Alloc>::blur_min( din ), o.conv_threshold,
            [&]( double b ) { return ratio_at( l, b ).r; },
            [&]( double b ) {
                if ( st.failed || ! level_of( l, b ) ) return false;
                Stats sl;
                sv.newton( G, o.tol_rel, o.tol_abs, S, o, sl, 0.0, false );
                add( sl );
                if ( o.trace ) std::printf( "  grid card: continuation b %.4e: status %d, %d steps\n", b, sl.status, sl.nb_iter );
                return sl.status == gs::ST_CONVERGED && ! sl.failed;
            },
            [&] { sv.down( keep.data(), ( const double * ) sv.psi, G.nn() ); },
            [&] { sv.upload( sv.psi, keep.data(), G.nn() ); } );
    };
    const bool can_blur = din.kind != 0 && o.conv_threshold > 0;
    bool blur_cont = false;
    bool at_psi = false;
    if ( has_w0 ) {
        launch_kernel( queue, &read_input<TFW>, blocks_for( nnf ), BLOCK, 0, nnf, w0_in, 1 / ( h * h ), sv.psi );
        // ( a warm start that leaves cells under `conv_threshold`, more than the repair takes: the width continuation from it; else
        //   Newton starts from this diagram, `at_psi` )
        if ( can_blur && ( o.robust & gs::R_WARM ) ) {
            const Ratio r = ratio_at( 0, 0.0 );
            blur_cont = r.r < o.conv_threshold && ! sp::WarmRepair::worth( r.nlo, double( nnf ) );
            at_psi = ! blur_cont && ! st.failed;
        }
    } else {
        // ( an image whose Voronoi leaves a cell under `conv_threshold` of its target: the width continuation on the finest level alone
        //   -- the levels refined from a coarse solution stall on the jumps as the Voronoi does )
        if ( can_blur && din.kind != 2 && ( o.robust & gs::R_CARD_IMAGE ) ) {
            zero_fill( queue, sv.psi, SI( sizeof( double ) ) * nnf );
            blur_cont = ratio_at( 0, 0.0 ).r < o.conv_threshold;
            if ( blur_cont ) lv.erase( lv.begin() + 1, lv.end() );
        }
        zero_fill( queue, sv.psi, SI( sizeof( double ) ) * lv.back().nn() );
    }
    const Dims G0 = lv.back();                           // ( the coarsest level )
    // THE WIDTH CONTINUATION ( gaussians, no start given ): on the coarsest level, the density widened by `b` ( from half the grid
    // down by halves ), then the density itself
    if ( din.kind == 2 && ! has_w0 ) {
        const double smin = 4 * Solver<Alloc>::blur_min( din );
        const double hl = h * double( 1 << ( lv.size() - 1 ) ), S = G0.ha * G0.hb;
        for ( double b = h * Nm / 2; b > smin / 4; b /= 2 ) {
            if ( ! density( hl, b ) ) { st.failed = true; break; }
            launch_kernel( queue, &scale_kernel, blocks_for( G0.nn() ), BLOCK, 0, G0.nn(), ( const double * ) nus[ lv.size() - 1 ], S, sv.target );
            Stats sl;
            sv.newton( G0, std::max( o.tol_rel, o.ctol ), 0.0, S, o, sl );
            add( sl );
            trace( "width continuation stage" );
            if ( sl.failed ) break;
        }
    }
    if ( blur_cont && ! st.failed )
        run_blur( int( lv.size() ) - 1 );
    const bool can_fallback = can_blur && ( o.robust & gs::R_FALLBACK );
    double domain = 0;                                   // ( what the domain holds, from the coarsest level )
    for ( int l = int( lv.size() ) - 1; l >= 0 && ! st.failed; --l ) {
        const Dims &G = lv[ l ];
        if ( l + 1 < int( lv.size() ) ) {
            launch_kernel( queue, &refine_kernel, blocks_for( G.nn() ), BLOCK, 0, lv[ l + 1 ], ( const double * ) sv.psi, G, sv.trial );
            std::swap( sv.psi, sv.trial );
        }
        const double S = G.ha * G.hb;
        if ( ! at_psi && ! level_of( l, 0.0 ) ) break;  // ( `at_psi`: the warm start's diagram is that of this level, its targets there )
        Stats sl;
        const bool fine = l == 0;
        const double domain_in = domain;
        std::vector<double> start;
        if ( fine && can_fallback ) { start.resize( G.nn() ); sv.down( start.data(), ( const double * ) sv.psi, G.nn() ); }
        sv.newton( G, fine ? o.tol_rel : std::max( o.tol_rel, o.ctol ), fine ? o.tol_abs : 0.0, S, o, sl, domain_in, ! blur_cont, at_psi );
        at_psi = false;
        domain = sl.domain_mass;
        add( sl );
        if ( o.trace ) { char w[ 64 ]; std::snprintf( w, 64, "level %d x %d ( %d its )", G.na, G.nb, sl.nb_iter ); trace( w ); }
        if ( sl.failed ) break;
        if ( ! fine ) continue;                          // ( a level that failed still gives a start )
        // THE FALLBACK: a finest level stuck far from its tolerance, out of iterations or of rings, solved again by the width
        // continuation from its start; the better of the two kept
        if ( can_fallback && gs::level_failed( sl.status, sl.residual, sl.residual_rel, o.tol_abs, o.tol_rel ) ) {
            if ( o.trace ) std::printf( "  grid card: fallback, status %d, residual %.3e ( rel %.3e )\n", sl.status, sl.residual, sl.residual_rel );
            std::vector<double> best( G.nn() );
            sv.down( best.data(), ( const double * ) sv.psi, G.nn() );
            ++st.nb_fallbacks;
            sv.upload( sv.psi, start.data(), G.nn() );
            run_blur( 0 );
            if ( st.failed || ! level_of( 0, 0.0 ) ) break;
            Stats s2;
            sv.newton( G, o.tol_rel, o.tol_abs, S, o, s2, domain_in, false );
            add( s2 );
            if ( st.failed ) break;
            if ( s2.status == gs::ST_CONVERGED || s2.residual < sl.residual ) sl = s2;
            else {
                sv.upload( sv.psi, best.data(), G.nn() );
                if ( ! sv.run( G, sv.psi ) ) { st.failed = true; break; }
                ++st.nb_diag;
            }
        }
        st.status = sl.status;
        st.residual = sl.residual;
        st.residual_rel = sl.residual_rel;
        st.domain_mass = sl.domain_mass;
        // the outputs, physical
        sv.moments( G );
        if ( o.pot.out ) sv.potential( G, ox, oy, h, o.pot );
        launch_kernel( queue, &outputs_kernel<TFO>, blocks_for( nnf ), BLOCK, 0, G, ox, oy, h, S, ( const double * ) sv.psi, ( const double * ) sv.mass,
                       ( const double * ) sv.dx, ( const double * ) sv.rhs, ( const double * ) sv.trial, weights, masses, bary, sv.q );
        sv.red( nnf, SumOf{ sv.q }, sv.s1a );
        launch_kernel( queue, &write_sum<TFO>, 1, 1, 0, ( const Sum1 * ) sv.s1a, cost );
        trace( "moments and outputs" );
    }
    st.t_diag = sv.t_geom + sv.t_int;
    if ( st.failed ) st.status = 6;
    cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( grid solver )" );
    st.t_total = grid_now() - t0;
    if ( o.trace ) std::printf( "  grid card: status %d, %d steps ( %d in log ), %d diagrams, %d fallbacks\n", st.status, st.nb_iter, st.nb_log_iter, st.nb_diag, st.nb_fallbacks );
    return st;
}

/// THE HANDLER'S BODY ( `SdotPlanNd._build_grid_card` ): the options and the density read back, the solve, the stats written
template<class Alloc>
void solve_call( const CudaQueue &queue, Alloc &allocator, const auto &nu, const auto &w0, const auto &opts_in, const auto &dens_prm,
                 auto &&weights, auto &&masses, auto &&bary, auto &&cost, auto &&stats, auto &&potential ) {
    using TFO = std::remove_const_t<typename std::decay_t<decltype( weights )>::TF>;
    if constexpr ( requires { allocator.why; } )
        allocator.why = "It was the card's grid solve of " + std::to_string( SI( nu.shape( 0 ) ) ) + " diracs ( `SdotPlanNd._build_grid_card`, "
                        "`gpu/GridNewton2D.cuh` ). Solve a smaller grid, give XLA more of the card ( XLA_PYTHON_CLIENT_MEM_FRACTION ), or solve "
                        "on the CPU ( LOOM_DEVICE=cpu )";
    // the options ( `SdotPlanNd._build_grid_card` ): N, ox, oy, h, tol_abs, tol_rel, ctol, n0, max_iter, cg_rtol, has_w0, kind, the
    // image's x0, y0, hx, hy, nx, ny, trace, Nb ( the grid is N x Nb; N x N without it ), then ( experiment ) zones, then conv_threshold,
    // residual, robust, step ( `grid/GridSteps.h` ), then the pixels of the potential integrals: x0, y0, hx, hy, nx, ny ( nx = 0: not asked )
    const SI no = SI( opts_in.shape( 0 ) ), np = SI( dens_prm.shape( 0 ) );
    std::vector<double> op( no );
    {
        double *tmp = static_cast<double *>( take( allocator, SI( sizeof( double ) ) * std::max<SI>( no, 1 ) ) );
        if ( ! tmp ) return;
        using TO = std::remove_const_t<typename std::decay_t<decltype( opts_in )>::TF>;
        launch_kernel( queue, &read_input<TO>, 1, BLOCK, 0, no, strided( opts_in ), 1.0, tmp );
        read_back( queue, op.data(), ( const double * ) tmp, no );
    }
    const int N = int( op[ 0 ] ), Nb = no > 19 ? int( op[ 19 ] ) : N;
    Options o;
    o.trace = no > 18 && op[ 18 ] != 0;
    o.zones = no <= 20 || op[ 20 ] != 0;
    o.tol_abs = op[ 4 ]; o.tol_rel = op[ 5 ]; o.ctol = op[ 6 ]; o.n0 = int( op[ 7 ] ); o.max_iter = int( op[ 8 ] ); o.cg_rtol = op[ 9 ];
    if ( no > 23 ) { o.conv_threshold = op[ 21 ]; o.residual = int( op[ 22 ] ); o.robust = int( op[ 23 ] ); }
    if ( no > 24 ) o.step = int( op[ 24 ] );
    DensityIn din;
    din.kind = int( op[ 11 ] );
    if ( din.kind == 1 ) {
        din.x0 = op[ 12 ]; din.y0 = op[ 13 ]; din.hx = op[ 14 ]; din.hy = op[ 15 ]; din.nx = SI( op[ 16 ] ); din.ny = SI( op[ 17 ] );
        din.first = 0;
    } else if ( din.kind == 3 ) {
        // the image of degree 1: `prm` = its knots ( read back, small ), then its coefficients ( read where they are )
        din.nx = SI( op[ 16 ] ); din.ny = SI( op[ 17 ] );
        const SI nk = din.nx + din.ny + 2;
        double *tmp = static_cast<double *>( take( allocator, SI( sizeof( double ) ) * nk ) );
        if ( ! tmp ) return;
        using TP = std::remove_const_t<typename std::decay_t<decltype( dens_prm )>::TF>;
        launch_kernel( queue, &read_input<TP>, blocks_for( nk ), BLOCK, 0, nk, strided( dens_prm ), 1.0, tmp );
        std::vector<double> h( nk );
        read_back( queue, h.data(), ( const double * ) tmp, nk );
        din.kx.assign( h.begin(), h.begin() + din.nx + 1 );
        din.ky.assign( h.begin() + din.nx + 1, h.end() );
        din.first = nk;
    } else if ( din.kind == 2 ) {
        // the gaussians: small, read back
        double *tmp = static_cast<double *>( take( allocator, SI( sizeof( double ) ) * std::max<SI>( np, 1 ) ) );
        if ( ! tmp ) return;
        using TP = std::remove_const_t<typename std::decay_t<decltype( dens_prm )>::TF>;
        launch_kernel( queue, &read_input<TP>, blocks_for( np ), BLOCK, 0, np, strided( dens_prm ), 1.0, tmp );
        std::vector<double> h( np );
        read_back( queue, h.data(), ( const double * ) tmp, np );
        din.g.assign( h.begin() + 1, h.begin() + 1 + 4 * SI( h[ 0 ] ) );   // ( `prm`: k, then cx, cy, sigma, mass for each )
    }
    const SI nv = no > 30 ? SI( op[ 29 ] ) * SI( op[ 30 ] ) * 4 : 0;
    if ( nv > 0 ) {
        double *out = static_cast<double *>( take( allocator, SI( sizeof( double ) ) * nv ) );
        if ( ! out ) return;
        zero_fill( queue, out, SI( sizeof( double ) ) * nv );
        o.pot = { int( op[ 29 ] ), int( op[ 30 ] ), op[ 25 ], op[ 26 ], op[ 27 ], op[ 28 ], out };
    }
    const Stats st = solve( queue, allocator, N, Nb, op[ 1 ], op[ 2 ], op[ 3 ], din, strided( dens_prm ), strided( nu ), strided( w0 ), op[ 10 ] != 0, o,
                            strided_out<TFO,1>( weights ), strided_out<TFO,1>( masses ), strided_out<TFO,2>( bary ),
                            const_cast<TFO *>( cost.data().raw ) );
    if ( st.failed && ! st.nb_diag )
        return;                                          // ( the pool said no: loom reports it )
    if ( nv > 0 )
        launch_kernel( queue, &write_values<TFO>, blocks_for( nv ), BLOCK, 0, nv, ( const double * ) o.pot.out, strided_out<TFO,1>( potential ) );
    std::vector<double> s( sp::NB_STATS, 0.0 );
    s[ sp::STATUS ] = st.status;
    s[ sp::RESIDUAL ] = st.residual;
    s[ sp::RESIDUAL0 ] = st.residual0;
    s[ sp::NB_ITER ] = st.nb_iter;
    s[ sp::NB_DIAG ] = st.nb_diag;
    s[ sp::NB_BACKTRACKS ] = st.nb_backtracks;
    s[ sp::T_DIAG ] = st.t_diag;
    s[ sp::T_LIN ] = st.t_lin;
    s[ sp::DOMAIN_MASS ] = st.domain_mass;
    s[ sp::LIN_NB_ITER ] = st.lin_nb_iter;
    s[ sp::T_TOTAL ] = st.t_total;
    s[ sp::NB_CONTINUATION_STEPS ] = st.nb_levels;
    s[ sp::RESIDUAL_FULL ] = st.residual;
    if constexpr ( requires { allocator.taken; } )
        s[ sp::SCRATCH_BYTES ] = double( allocator.taken );
    double *tmp = static_cast<double *>( take( allocator, SI( sizeof( double ) ) * sp::NB_STATS ) );
    if ( ! tmp ) return;
    cuda_check( cudaMemcpyAsync( tmp, s.data(), sizeof( double ) * sp::NB_STATS, cudaMemcpyHostToDevice, queue.stream ), "copy of the stats" );
    launch_kernel( queue, &write_values<TFO>, 1, BLOCK, 0, SI( sp::NB_STATS ), ( const double * ) tmp, strided_out<TFO,1>( stats ) );
    cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( stats )" );
}

template<class Alloc>
/// ONE DIAGRAM AT FIXED WEIGHTS ( `bench/bench_grid_diagram.py --device=default` ): `psi` the N x N weights in index units, `opts` =
/// N, zones, reps; `masses` the areas ( index units, Lebesgue ), `times` = the smallest geometry and geometry + areas over `reps`
/// ( seconds, after a warm-up ), the flagged cells, the rebuilt ones, the rounds, exhausted
void diagram_call( const CudaQueue &queue, Alloc &allocator, const auto &psi_in, const auto &opts_in, auto &&masses, auto &&times ) {
    using TFO = std::remove_const_t<typename std::decay_t<decltype( masses )>::TF>;
    const SI no = SI( opts_in.shape( 0 ) );
    std::vector<double> op( std::max<SI>( no, 4 ), 0.0 );
    {
        double *tmp = static_cast<double *>( take( allocator, SI( sizeof( double ) ) * no ) );
        if ( ! tmp ) return;
        using TO = std::remove_const_t<typename std::decay_t<decltype( opts_in )>::TF>;
        launch_kernel( queue, &read_input<TO>, 1, BLOCK, 0, no, strided( opts_in ), 1.0, tmp );
        read_back( queue, op.data(), ( const double * ) tmp, no );
    }
    const int N = int( op[ 0 ] ), reps = std::max( int( op[ 2 ] ), 1 );
    const SI nn = SI( N ) * N;
    Solver<Alloc> sv( queue, allocator, N, N );
    const Dims G = Dims::level( N, N, 0 );
    sv.zones = op[ 1 ] != 0;
    if ( no > 4 ) { const int fl = int( op[ 4 ] ); sv.zone_f32 = fl & ( 1 | 32 | 64 ); sv.zone_predict = ! ( fl & 4 ); sv.merge_check = fl & 8; }   // ( experiment flags )
    if ( ! sv.prepare( { G }, DensityIn{} ) ) return;
    sv.kind = 0;
    using TP = std::remove_const_t<typename std::decay_t<decltype( psi_in )>::TF>;
    launch_kernel( queue, &read_input<TP>, blocks_for( nn ), BLOCK, 0, nn, strided( psi_in ), 1.0, sv.psi );
    sv.run( G, sv.psi, true );                           // ( warm-up: the lists grow there )
    if ( op[ 3 ] != 0 ) {
        cudaFuncAttributes fa{};
        if ( cudaFuncGetAttributes( &fa, ( const void * ) &zones1_kernel<GUnit> ) == cudaSuccess )
            std::printf( "  zones1_kernel<GUnit>: %d registers, %zu bytes of local memory, max %d threads per block\n", fa.numRegs, fa.localSizeBytes, fa.maxThreadsPerBlock );
        sv.ztrace = true; std::printf( "  traced diagram\n" ); sv.run( G, sv.psi, true ); sv.ztrace = false;
    }
    double tg = 1e300, tt = 1e300;
    for ( int r = 0; r < reps; ++r ) {
        cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( grid diagram )" );
        double t0 = grid_now();
        sv.run( G, sv.psi, false );
        cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( grid diagram )" );
        tg = std::min( tg, grid_now() - t0 );
        t0 = grid_now();
        sv.run( G, sv.psi, true );
        cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( grid diagram )" );
        tt = std::min( tt, grid_now() - t0 );
    }
    std::vector<double> t = { tg, tt, double( sv.n1 ), double( sv.hc.nrl ), double( sv.zrounds ), double( sv.exhausted ) };
    double *tmp = static_cast<double *>( take( allocator, SI( sizeof( double ) ) * 6 ) );
    if ( ! tmp ) return;
    cuda_check( cudaMemcpyAsync( tmp, t.data(), sizeof( double ) * 6, cudaMemcpyHostToDevice, queue.stream ), "copy of the times" );
    launch_kernel( queue, &write_values<TFO>, 1, BLOCK, 0, SI( 6 ), ( const double * ) tmp, strided_out<TFO,1>( times ) );
    launch_kernel( queue, &write_values<TFO>, blocks_for( nn ), BLOCK, 0, nn, ( const double * ) sv.mass, strided_out<TFO,1>( masses ) );
    cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( grid diagram )" );
}

} // namespace sdot::gpu2d::grid
