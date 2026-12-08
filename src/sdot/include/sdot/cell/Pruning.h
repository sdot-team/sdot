#pragma once

#include <loom/support/common_macros.h> // HD

// =====================================================================================
// THE PRUNING TEST, ONCE AND FOR ALL.
//
//     can a seed `q` of the box `B`, with weight bounded by `w( q ) <= a . q + b`, still
//     remove anything from the cell of `( p0, w0 )` ?
//
// If `q` cuts the cell, it removes at least one VERTEX from it, and this vertex satisfies
// `|v - q|^2 - w( q ) < |v - p0|^2 - w0`. We therefore reject `B` as soon as ALL the vertices have
//
//     min_{ q in B } ( |v - q|^2 - a . q - b )  >=  |v - p0|^2 - w0
//
// and this is EXACT in the sense that the minimum is computed, not bounded : `|v - q|^2 - a . q` is separable
// per axis, its free minimum is at `q = v + a / 2`, and a per-axis `clamp` gives it. The constant
// majorant is the case `a = 0` and costs no less. This is what separates this test from a
// first version that compared the cell's BOX to the node's : 280 candidates per
// cell where 26 suffice, a box bounding a convex polygon very poorly.
//
// `<= 0` and not `< 0` : a plane that passes exactly through a vertex removes nothing, so admitting it
// costs a useless cut where rejecting it on a rounding would lose a TRUE cut.
//
// THE SIMD IS HERE AND NOT IN THE KERNEL : the vertices belong to it and arrive in registers
// in 2D ( `StateReg` ), the provider reads them as they are -- two `max`, two `fma`, one
// comparison, whatever their number. In memory ( `StateMem*` ) it is a loop.
// =====================================================================================

#include <asimd/asimd.h>
#include "State.h"
#include "PruningTol.h"                                // Box, vertex_may_go_tol

namespace sdot {


/// the test, for a state in MEMORY ( `nb` vertices, `D` arrays ): eight vertices per step, in
/// registers, and out as soon as ONE block holds a vertex that can be cut. The tail is loaded
/// PARTIALLY and its dead lanes are masked ( a stale `s` would otherwise give up a legitimate pruning ).
template<bool WEIGHTED,class TK,int D,bool QUAD = false>
HD inline bool can_cut_box( int nb, const TK *const *v, const TK *p0, TK w0, const Box<TK,D> &B ) {
#ifdef __CUDACC__
    const TK cb = WEIGHTED ? w0 - B.b : TK( 0 );         // the GPU has no register kernel: the plain loop
    for ( int i = 0; i < nb; ++i ) {
        TK s = cb;
        for ( int d = 0; d < D; ++d ) {
            const TK x = v[ d ][ i ];
            TK y = x + ( WEIGHTED ? B.a[ d ] / 2 : TK( 0 ) );
            if constexpr ( QUAD ) y = ( y - B.cm[ d ] ) * B.inv[ d ];
            y = y < B.lo[ d ] ? B.lo[ d ] : ( y > B.hi[ d ] ? B.hi[ d ] : y );
            const TK u = y - x, f = x - p0[ d ];
            s += u * u - f * f;
            if constexpr ( WEIGHTED ) s -= B.a[ d ] * y;
            if constexpr ( QUAD ) { const TK g = y - B.m[ d ]; s -= B.c[ d ] * g * g; }
        }
        if ( s <= 0 )
            return true;
    }
    return false;
#else
    using V = asimd::SimdVec<TK,8>;
    V lo[ D ], hi[ D ], a[ D ], half[ D ], c[ D ], qc[ D ], qm[ D ], qinv[ D ];
    for ( int d = 0; d < D; ++d ) {
        lo[ d ] = V( B.lo[ d ] );
        hi[ d ] = V( B.hi[ d ] );
        c [ d ] = V( p0[ d ] );
        if constexpr ( WEIGHTED ) {
            a   [ d ] = V( B.a[ d ] );
            half[ d ] = V( QUAD ? B.a[ d ] / 2 - B.cm[ d ] : B.a[ d ] / 2 );
        }
        if constexpr ( QUAD ) {
            qc  [ d ] = V( B.c[ d ] );
            qm  [ d ] = V( B.m[ d ] );
            qinv[ d ] = V( B.inv[ d ] );
        }
    }
    const V cb( WEIGHTED ? w0 - B.b : TK( 0 ) ), zero( TK( 0 ) );

    // `s = min_q ( |x - q|^2 - a . q ) - |x - p0|^2 + w0 - b`, for eight vertices
    auto balance = [&]( auto load ) {
        V s = cb;
        for ( int d = 0; d < D; ++d ) {
            const V x = load( d );
            V y = x;
            if constexpr ( WEIGHTED ) y = y + half[ d ];
            if constexpr ( QUAD ) y = y * qinv[ d ];
            y = asimd::min( asimd::max( y, lo[ d ] ), hi[ d ] );
            const V u = y - x, f = x - c[ d ];
            s = asimd::fma( u, u, s ) - f * f;
            if constexpr ( WEIGHTED ) s = s - a[ d ] * y;
            if constexpr ( QUAD ) { const V g = y - qm[ d ]; s = s - qc[ d ] * g * g; }
        }
        return s;
    };

    const int full = nb & ~7;
    int i = 0;
    for ( ; i < full; i += 8 )
        if ( asimd::to_bits( asimd::ge( zero, balance( [&]( int d ) { return V::load_unaligned( v[ d ] + i ); } ) ) ) )
            return true;
    if ( i < nb ) {
        const auto q = asimd::LaneRange<0>( nb - i );
        return asimd::to_bits( asimd::ge( zero, balance( [&]( int d ) { return V::load_partial( v[ d ] + i, q ); } ) ), q ) != 0;
    }
    return false;
#endif
}

/// the same test, on the eight lanes of an `StateReg` ( 2D, registers )
template<bool WEIGHTED,class TK,bool QUAD = false,class State>
inline bool can_cut_box_reg( const State &e, const TK *p0, TK w0, const Box<TK,2> &B ) {
    using V = asimd::SimdVec<TK,8>;
    // the point of the box closest to the vertex, SHIFTED by half a slope
    V y0 = e.vx, y1 = e.vy;
    if constexpr ( WEIGHTED ) {
        y0 = y0 + V( QUAD ? B.a[ 0 ] / 2 - B.cm[ 0 ] : B.a[ 0 ] / 2 );
        y1 = y1 + V( QUAD ? B.a[ 1 ] / 2 - B.cm[ 1 ] : B.a[ 1 ] / 2 );
    }
    if constexpr ( QUAD ) {
        y0 = y0 * V( B.inv[ 0 ] );
        y1 = y1 * V( B.inv[ 1 ] );
    }
    y0 = asimd::min( asimd::max( y0, V( B.lo[ 0 ] ) ), V( B.hi[ 0 ] ) );
    y1 = asimd::min( asimd::max( y1, V( B.lo[ 1 ] ) ), V( B.hi[ 1 ] ) );

    const V g0 = y0 - e.vx, f0 = e.vx - V( p0[ 0 ] );
    const V g1 = y1 - e.vy, f1 = e.vy - V( p0[ 1 ] );
    V s = asimd::fma( g0, g0, g1 * g1 ) - asimd::fma( f0, f0, f1 * f1 );
    if constexpr ( WEIGHTED )
        s = s + V( w0 - B.b ) - asimd::fma( V( B.a[ 0 ] ), y0, V( B.a[ 1 ] ) * y1 );
    if constexpr ( QUAD ) {
        const V h0 = y0 - V( B.m[ 0 ] ), h1 = y1 - V( B.m[ 1 ] );
        s = s - asimd::fma( V( B.c[ 0 ] ) * h0, h0, V( B.c[ 1 ] ) * h1 * h1 );
    }
    const unsigned m = unsigned( asimd::to_bits( asimd::ge( V( TK( 0 ) ), s ) ) );
    return ( m & ( ( 1u << State::nb ) - 1 ) ) != 0;
}

/// THE SINGLE GATE : whatever the state, the same question. `QUAD`: the box carries the quadratic majorant ( `Box::c`, at
/// compile time: a tree without one pays nothing )
template<bool WEIGHTED,class TK,int D,bool QUAD = false,class State>
HD inline bool can_cut( const State &e, const TK *p0, TK w0, const Box<TK,D> &B ) {
    // an UNBOUNDED cell is a replacement simplex whose corners are made up : nothing
    // to prune against, and the honest answer is "maybe". The accelerator then degenerates into
    // a full sweep, which is the right answer and not a slow path that someone chose.
    if constexpr ( requires { e.bounded; } )
        if ( ! e.bounded )
            return true;
    if constexpr ( requires { e.vx + e.vx; } ) {
        static_assert( D == 2 );
        return can_cut_box_reg<WEIGHTED,TK,QUAD>( e, p0, w0, B );
    } else if constexpr ( requires { e.vy; } ) {
        const TK *v[ 2 ] = { e.vx, e.vy };
        return can_cut_box<WEIGHTED,TK,2,QUAD>( e.nb, v, p0, w0, B );
    } else {
        return can_cut_box<WEIGHTED,TK,D,QUAD>( e.nb, e.v, p0, w0, B );
    }
}

/// THE SAME TEST, WITH THE ROUNDINGS ON THE SIDE OF "MAYBE": a box is rejected only when each vertex's balance `s` is above
/// `64 eps` times the sum of the magnitudes it was computed from ( the squares, the weights, the slope terms ). What the members
/// of a large group need ( `ProviderBsp`, `gwalk` ): their planes are computed in their aggregate's frame, and the box's
/// majorant knows their outer weights only to the roundings of `W_root + s^2 v` -- the plain test, exact on the stored numbers,
/// could reject a member whose true plane cuts the cell by less than those roundings. A scalar loop: it runs only on the boxes
/// the plain test rejected, for the cells of such members.
template<bool WEIGHTED,class TK,int D,class State>
HD inline bool can_cut_tol( const State &e, const TK *p0, TK w0, const Box<TK,D> &B ) {
    if constexpr ( requires { e.bounded; } )
        if ( ! e.bounded )
            return true;
    const TK wm = w0 < 0 ? -w0 : w0;                     // ( the vertex test is `cell/PruningTol.h`'s, shared with the card )
    auto test = [&]( int nb, auto &&vtx ) {
        for ( int i = 0; i < nb; ++i )
            if ( vertex_may_go_tol<WEIGHTED,TK,D>( [&]( int d ) { return vtx( d, i ); }, p0, w0, wm, B ) )
                return true;
        return false;
    };
    if constexpr ( requires { e.vx + e.vx; } ) {         // ( registers: the lanes to memory )
        alignas( 64 ) TK x[ 8 ], y[ 8 ];
        e.vx.store_aligned( x );
        e.vy.store_aligned( y );
        return test( State::nb, [&]( int d, int i ) { return d ? y[ i ] : x[ i ]; } );
    } else if constexpr ( requires { e.vy; } ) {
        return test( e.nb, [&]( int d, int i ) { return d ? e.vy[ i ] : e.vx[ i ]; } );
    } else {
        return test( e.nb, [&]( int d, int i ) { return e.v[ d ][ i ]; } );
    }
}

} // namespace sdot
