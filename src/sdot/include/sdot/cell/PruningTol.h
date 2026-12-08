#pragma once

#include <loom/support/common_macros.h> // HD

// =====================================================================================
// THE PRUNING TEST OF ONE VERTEX WITH THE ROUNDINGS ON THE SIDE OF "MAYBE" ( `cell/Pruning.h` for the test itself ), the same
// rule on the CPU ( `can_cut_tol`, the members of a large group, `cell/GroupWalk.h` ) and on the card ( `gpu/Cell2D.cuh`,
// `gpu/Cell3D.cuh`: the walks of the members of a large group, whose float pruning cannot tell their group-mates apart ).
//
// A seed `q` of the box `B` ( weight bounded by `w( q ) <= a . q + b` ) may remove the vertex `x` from the cell of `( p0, w0 )`
// iff `s = ( w0 - b ) + sum ( u^2 - f^2 - a . y ) <= 0`, `y` the minimizer of `|x - q|^2 - a . q` in `B`, `u = y - x`,
// `f = x - p0`. Rejected only when `s` is above `64 eps` times the sum of the magnitudes it is made of ( `wm`: the magnitude of
// `w0`'s own terms, `|w0|` when it is read as such ).
// =====================================================================================

namespace sdot {

/// a box of seeds and the affine majorant of their weights, in the kernel float
template<class TK,int D>
struct Box {
    TK lo[ D ], hi[ D ];
    TK a[ D ], b;                                        ///< `w( q ) <= a . q + b`
    /// QUAD ( `AaBsp.node_wc`, `cell/Pruning.h` only ): `w( q ) <= a . q + b + sum_d c_d ( q_d - m_d )^2`, `b` then the LOWERED
    /// constant. Per axis the minimum of `( q - x )^2 - a q - c ( q - m )^2` is at `q = ( x + a / 2 - c m ) / ( 1 - c )`:
    /// `cm = c m`, `inv = 1 / ( 1 - c )`. Not read by `vertex_may_go_tol`: give it the affine box ( `b` raised back by `wq` )
    TK c[ D ], m[ D ], cm[ D ], inv[ D ];
};

/// `vtx( d )`: coordinate `d` of the vertex. `true`: a seed of `B` may remove it
template<bool WEIGHTED,class TK,int D,class Vtx>
HD inline bool vertex_may_go_tol( const Vtx &vtx, const TK *p0, TK w0, TK wm, const Box<TK,D> &B ) {
    constexpr TK tol = TK( 64 ) * ( sizeof( TK ) == 8 ? TK( 2.220446049250313e-16 ) : TK( 1.1920929e-07 ) );
    TK s = WEIGHTED ? w0 - B.b : TK( 0 );
    TK m = WEIGHTED ? wm + ( B.b < 0 ? -B.b : B.b ) : TK( 0 );
    for ( int d = 0; d < D; ++d ) {
        const TK x = vtx( d );
        TK y = x + ( WEIGHTED ? B.a[ d ] / 2 : TK( 0 ) );
        y = y < B.lo[ d ] ? B.lo[ d ] : ( y > B.hi[ d ] ? B.hi[ d ] : y );
        const TK u = y - x, f = x - p0[ d ];
        s += u * u - f * f;
        m += u * u + f * f;
        if constexpr ( WEIGHTED ) {
            const TK ay = B.a[ d ] * y;
            s -= ay;
            m += ay < 0 ? -ay : ay;
        }
    }
    return s <= tol * m;
}

} // namespace sdot
