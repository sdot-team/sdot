#pragma once

// THE RULES OF THE CLASSICAL COARSENING ( PMIS + extended+i ) that the CPU multigrid ( `Multigrid.h` ) and the card's
// ( `gpu/Linear2D.cuh`, `LinOptions::classical` ) share: the strength of a connection, the tie-breaker of PMIS, and the
// extended+i interpolation of an F point. Pure functions of a row and its neighbours' rows: each solver brings its own
// storage ( dense accumulators per thread on the CPU, a short list per thread on the card ) and its own loops.

#include <cstdint>

#if defined( __CUDACC__ )
#define SDOT_AMG_HD __host__ __device__ inline
#else
#define SDOT_AMG_HD inline
#endif

namespace sdot {
namespace sdotplan {

/// strength: `j` strongly influences `i` when `c_ij >= AMG_THETA max_k c_ik` ( the off-diagonals of a laplacian are `-c`; a
/// non-positive `c`, possible on a coarse level, is never strong )
constexpr double AMG_THETA = 0.25;
/// entries kept per row of `P` ( the largest weights, rescaled to sum to one: the constants stay in the range of `P` )
constexpr int AMG_PMAX = 3;

/// `c` is strong in a row whose largest coupling times `AMG_THETA` is `row_max_theta`
template<class T>
SDOT_AMG_HD bool amg_strong( T c, T row_max_theta ) { return c > 0 && c >= row_max_theta; }

/// a number in `[ 0, 1 )` drawn from `x` ( splitmix64 ): the tie-breaker of PMIS, the same for any number of threads and on the card
SDOT_AMG_HD double amg_unit_hash( std::uint64_t x ) {
    x += 0x9e3779b97f4a7c15ull;
    x = ( x ^ ( x >> 30 ) ) * 0xbf58476d1ce4e5b9ull;
    x = ( x ^ ( x >> 27 ) ) * 0x94d049bb133111ebull;
    x ^= x >> 31;
    return double( x >> 11 ) * 0x1p-53;
}

/// THE EXTENDED+I ROW of the F point `i`. For `C^_i` = its strong C neighbours and those of its strong F neighbours, and `a = -c`
/// the matrix entries, `a-` their negative part:
///     w_ik = -( a_ik + sum_{ j in F_i^s } a_ij a-_jk / D_j ) / a~_ii,    D_j = a-_ji + sum_{ l in C^_i } a-_jl
///     a~_ii = a_ii + sum_{ n weak, not in C^_i } a_in + sum_{ j in F_i^s } a_ij a-_ji / D_j
/// This builds `C^_i` in `h` and accumulates the numerators `a_ik + ...` per coarse point; it returns `a~_ii` ( the weights are
/// `-acc / a~_ii` ).
///   `g`: `beg( i )`, `end( i )`, `col( e )`, `c( e )` ( the coupling ), `dia( i )`, `strong( i, e )` ( `col( e )` strongly influences
///        `i`, `e` in the row of `i` ), `is_c( j )`, `coarse( j )` ( the coarse number of a C point )
///   `h`: `add( a )` ( into `C^_i`, a no-op if there or if the set is full ), `has( a )`, `acc( a, v )` ( `a` in the set )
template<class G,class H>
SDOT_AMG_HD double amg_ext_i( const G &g, std::int64_t i, H &h ) {
    for ( auto e = g.beg( i ); e < g.end( i ); ++e ) {
        if ( ! g.strong( i, e ) ) continue;
        const auto j = g.col( e );
        if ( g.is_c( j ) ) { h.add( g.coarse( j ) ); continue; }
        for ( auto f = g.beg( j ); f < g.end( j ); ++f )
            if ( g.strong( j, f ) && g.is_c( g.col( f ) ) ) h.add( g.coarse( g.col( f ) ) );
    }
    auto in_hat = [&]( auto k ) { return g.is_c( k ) && h.has( g.coarse( k ) ); };
    double dg = g.dia( i );
    for ( auto e = g.beg( i ); e < g.end( i ); ++e ) {
        const auto j = g.col( e );
        const double aij = - double( g.c( e ) );
        if ( in_hat( j ) ) { h.acc( g.coarse( j ), aij ); continue; }
        if ( ! g.is_c( j ) && g.strong( i, e ) ) {          // a strong F neighbour: distributed over `C^_i` and `i`
            double D = aij;                              // `a-_ji = a_ij`: strong, so negative ( symmetric matrix )
            for ( auto f = g.beg( j ); f < g.end( j ); ++f )
                if ( in_hat( g.col( f ) ) ) { const double a = - double( g.c( f ) ); D += a < 0 ? a : 0.0; }
            if ( D < 0 ) {
                const double s = aij / D;
                for ( auto f = g.beg( j ); f < g.end( j ); ++f )
                    if ( in_hat( g.col( f ) ) ) { const double a = - double( g.c( f ) ); h.acc( g.coarse( g.col( f ) ), s * ( a < 0 ? a : 0.0 ) ); }
                dg += s * aij;
                continue;
            }
        }
        dg += aij;                                       // weak, or nowhere to go: lumped on the diagonal
    }
    return dg;
}

} // namespace sdotplan
} // namespace sdot
