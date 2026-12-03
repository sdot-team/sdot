#pragma once

// THE RING-1 CELL OF A 3D GRID BY ITS 8 OCTANT PIECES ( `GridNewton3D.h` ): the volume and the area of each face, without a branch on the
// shape. Everything in INDEX UNITS: the seed at the origin, the plane toward the neighbour e in { -1, 0, 1 }^3 is e . x <= H_e =
// ( |e|^2 + psi_0 - psi_e ) / 2, and the box of the grid gives a wall per side.
//
// THE CENTRE. A linear part of psi only translates the cell ( by several cells on real solves ): the pieces are taken around c, the
// middle of the two face planes ( or walls ) of each axis, and every offset is seen from there ( H_e - e . c ).
//
// AN OCTANT. With u = sigma ( x - c ) >= 0 in the octant of signs sigma, the planes whose normal has the signs of sigma ( on its non-zero
// axes ) read u( S ) <= h_S for the 7 non-empty subsets S of { 1, 2, 3 } ( the faces 1, 2, 3, the edges 12, 13, 23, the corner 123 ). The
// piece is DOWN-CLOSED ( with u, all of [ 0, u ] ), so it is the piece of these 7 planes iff no other plane cuts it: a plane of MIXED
// signs n ( P its axes along sigma, M those against ) has max( n . u ) = max u( P ) = f( P ) on the piece, so the test is f( P ) <= H_n,
// comparisons only. A mixed plane that cuts sends the cell to the clipping ( `clip_cell` ).
//
// THE MAXIMA. f( S ) = max u( S ) on the piece, by the tightening ( each min is a valid bound, and each is reached ):
//     f_i = min( h_i, h_ij, h_ik, h_123 ),  f_ij = min( h_ij, h_123, f_i + f_j ),
//     f_123 = min( h_123, f_ij + f_k ( 3 ), ( f_12 + f_13 + f_23 ) / 2 )
// ( the half sum: the dual vertex 1/2 on the three edges, reached when the three edge planes meet without the corner one ).
//
// THE FACES. When f is SUBMODULAR the piece is a polymatroid: its face u( S ) = f( S ) is the base polytope of f restricted to S times the
// polymatroid of f contracted by S, hence closed forms. Otherwise, with v_i = f_i + f_123 - f_ij - f_ik ( > 0: submodularity fails at i,
// which is what crossed curvatures sigma_j sigma_k d_jk psi of the wrong sign do to 3 octants of 8 ), the faces keep their planes and lose
// TRIANGLES: the edge faces ij and ik meet in an edge and each loses a triangle of side v_i, the corner face and the face i lose the
// corresponding terms. With x_+ = max( x, 0 ):
//     A_i   = ( f_ij - f_i ) ( f_ik - f_i ) - ( -v_i )_+^2 / 2                                     ( the face i: a 2D polymatroid )
//     A_ij  = sqrt 2 [ ( f_i + f_j - f_ij ) ( f_123 - f_ij ) - ( v_i )_+^2 / 2 - ( v_j )_+^2 / 2 ]   ( a segment times a height, cut )
//     A_123 = sqrt 3 / 2 [ T^2 - sum_i ( -v_i )_+^2 ],  T = f_12 + f_13 + f_23 - 2 f_123             ( a triangle less its corners )
//     V     = [ sum_i f_i A_i + sum_ij f_ij A_ij / sqrt 2 + f_123 A_123 / sqrt 3 ] / 3                ( the divergence: the walls of the
//                                                                                                      octant go through c, they add 0 )
// Derived for one failing axis; VERIFIED, NOT PROVEN for two or three ( `bench/grid3d/geom.cpp`: exact to 1e-14 on ~1e6 octants of real
// and random fields, thousands with 2 or 3 failing axes ). A face of zero area is still there, formally: the shape never has to be known.
// A face of an octant goes to its neighbour, or to the wall when the wall is nearer ( h_i = min( neighbour, wall ) ).

#include "../sdotplan/Cell3.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace sdot {
namespace grid {

/// the neighbour e of the 26 ( and 13: the seed itself )
constexpr int dir3( int ea, int eb, int ec ) { return ( ea + 1 ) * 9 + ( eb + 1 ) * 3 + ( ec + 1 ); }
constexpr double OCT_INF = 1e300;

/// what a cell gives: its volume, the area of its face toward each neighbour ( `dir3` ), and toward each wall ( 2 d + ( + side ) )
struct Cell3Out {
    double vol = 0;
    double area[ 27 ];
    double wall[ 6 ];
    double lo[ 3 ], hi[ 3 ];                             ///< the box of the cell, relative to the seed
    void clear() { vol = 0; std::memset( area, 0, sizeof area ); std::memset( wall, 0, sizeof wall ); }
};

/// THE CELL BY ITS OCTANTS. `H`: the 27 offsets ( `dir3`, `OCT_INF` where there is no seed, H[ 13 ] unused ), `wlo`, `whi`: the distances
/// from the seed to the walls below and above along each axis ( `OCT_INF`: none ). `false`: the formula does not apply ( a mixed plane
/// cuts, or a piece is empty: the seed's cell has no room on that side ) -- `o` is then garbage. `tol`: the slack of the mixed test.
inline bool octant_cell( const double *H, const double *wlo, const double *whi, Cell3Out &o, double tol = 1e-12 ) {
    // the centre: the middle of the face planes ( or walls ) of each axis
    double hp[ 3 ], hm[ 3 ], c[ 3 ];
    for( int d = 0; d < 3; ++d ) {
        const int ep = dir3( d == 0, d == 1, d == 2 ), em = dir3( -( d == 0 ), -( d == 1 ), -( d == 2 ) );
        hp[ d ] = std::min( H[ ep ], whi[ d ] );
        hm[ d ] = std::min( H[ em ], wlo[ d ] );
        c[ d ] = 0.5 * ( hp[ d ] - hm[ d ] );
    }
    double G[ 27 ];                                      // ( the offsets seen from the centre )
    for( int ea = -1; ea <= 1; ++ea ) for( int eb = -1; eb <= 1; ++eb ) for( int ec = -1; ec <= 1; ++ec ) {
        const int k = dir3( ea, eb, ec );
        G[ k ] = H[ k ] >= OCT_INF ? OCT_INF : H[ k ] - ( ea * c[ 0 ] + eb * c[ 1 ] + ec * c[ 2 ] );
    }
    o.clear();
    for( int d = 0; d < 3; ++d ) o.lo[ d ] = o.hi[ d ] = c[ d ];
    const double r2 = std::sqrt( 2.0 ), r3 = std::sqrt( 3.0 );
    auto pp = []( double x ) { return x > 0 ? x : 0.0; };
    for( int oc = 0; oc < 8; ++oc ) {
        const int s0 = oc & 1 ? 1 : -1, s1 = oc & 2 ? 1 : -1, s2 = oc & 4 ? 1 : -1;
        const int s[ 3 ] = { s0, s1, s2 };
        auto D = [&]( int m ) { return dir3( m & 1 ? s0 : 0, m & 2 ? s1 : 0, m & 4 ? s2 : 0 ); };   // ( m: the subset, as bits )
        double wl[ 3 ];                                  // ( the walls of this octant, from the centre )
        for( int d = 0; d < 3; ++d ) wl[ d ] = s[ d ] > 0 ? whi[ d ] - c[ d ] : wlo[ d ] + c[ d ];
        const double g1 = G[ D( 1 ) ], g2 = G[ D( 2 ) ], g3 = G[ D( 4 ) ];
        const double h1 = std::min( g1, wl[ 0 ] ), h2 = std::min( g2, wl[ 1 ] ), h3 = std::min( g3, wl[ 2 ] );
        const double h12 = G[ D( 3 ) ], h13 = G[ D( 5 ) ], h23 = G[ D( 6 ) ], h123 = G[ D( 7 ) ];
        const double f1 = std::min( std::min( h1, h12 ), std::min( h13, h123 ) );
        const double f2 = std::min( std::min( h2, h12 ), std::min( h23, h123 ) );
        const double f3 = std::min( std::min( h3, h13 ), std::min( h23, h123 ) );
        if( ! ( f1 >= 0 && f2 >= 0 && f3 >= 0 ) )
            return false;
        const double f12 = std::min( std::min( h12, h123 ), f1 + f2 );
        const double f13 = std::min( std::min( h13, h123 ), f1 + f3 );
        const double f23 = std::min( std::min( h23, h123 ), f2 + f3 );
        const double f123 = std::min( std::min( std::min( h123, f12 + f3 ), std::min( f13 + f2, f23 + f1 ) ), 0.5 * ( f12 + f13 + f23 ) );
        {                                                // ( the box: f_i is the reach of the piece along its axis i )
            const double fd[ 3 ] = { f1, f2, f3 };
            for( int d = 0; d < 3; ++d ) { if( s[ d ] > 0 ) o.hi[ d ] = std::max( o.hi[ d ], c[ d ] + fd[ d ] ); else o.lo[ d ] = std::min( o.lo[ d ], c[ d ] - fd[ d ] ); }
        }
        // the mixed planes: max of n . u on the piece is f( P )
        const double F[ 8 ] = { 0, f1, f2, f12, f3, f13, f23, f123 };
        for( int ea = -1; ea <= 1; ++ea ) for( int eb = -1; eb <= 1; ++eb ) for( int ec = -1; ec <= 1; ++ec ) {
            const int P = ( ea == s0 ) | ( eb == s1 ) << 1 | ( ec == s2 ) << 2, M = ( ea == -s0 ) | ( eb == -s1 ) << 1 | ( ec == -s2 ) << 2;
            if( P && M && F[ P ] > G[ dir3( ea, eb, ec ) ] + tol * ( 1 + F[ P ] ) )
                return false;
        }
        const double v1 = f1 + f123 - f12 - f13, v2 = f2 + f123 - f12 - f23, v3 = f3 + f123 - f13 - f23;
        const double w1 = pp( -v1 ), w2 = pp( -v2 ), w3 = pp( -v3 ), q1 = pp( v1 ), q2 = pp( v2 ), q3 = pp( v3 );
        const double A1 = ( f12 - f1 ) * ( f13 - f1 ) - 0.5 * w1 * w1;
        const double A2 = ( f12 - f2 ) * ( f23 - f2 ) - 0.5 * w2 * w2;
        const double A3 = ( f13 - f3 ) * ( f23 - f3 ) - 0.5 * w3 * w3;
        const double A12 = r2 * ( ( f1 + f2 - f12 ) * ( f123 - f12 ) - 0.5 * ( q1 * q1 + q2 * q2 ) );
        const double A13 = r2 * ( ( f1 + f3 - f13 ) * ( f123 - f13 ) - 0.5 * ( q1 * q1 + q3 * q3 ) );
        const double A23 = r2 * ( ( f2 + f3 - f23 ) * ( f123 - f23 ) - 0.5 * ( q2 * q2 + q3 * q3 ) );
        const double T = f12 + f13 + f23 - 2 * f123;
        const double A123 = 0.5 * r3 * ( T * T - w1 * w1 - w2 * w2 - w3 * w3 );
        o.vol += ( f1 * A1 + f2 * A2 + f3 * A3 + ( f12 * A12 + f13 * A13 + f23 * A23 ) / r2 + f123 * A123 / r3 ) / 3;
        const double gf[ 3 ] = { g1, g2, g3 }, Af[ 3 ] = { A1, A2, A3 };
        for( int d = 0; d < 3; ++d ) {
            if( wl[ d ] < gf[ d ] ) o.wall[ 2 * d + ( s[ d ] > 0 ) ] += Af[ d ];
            else o.area[ D( 1 << d ) ] += Af[ d ];
        }
        o.area[ D( 3 ) ] += A12; o.area[ D( 5 ) ] += A13; o.area[ D( 6 ) ] += A23; o.area[ D( 7 ) ] += A123;
    }
    return true;
}

/// THE PIECE OF A CELL IN AN AXIS BOX ( the zone certificate ): the volume of the ring-1 cell inside [ lo, hi ] ( relative to the seed ), by the
/// octant pieces. Along each axis the interval is either around the centre of the cell ( two more walls ) or a difference of two half-lines
/// that hold the centre ( [ A, B ] = ( -inf, B ] - ( -inf, A ) when the centre is below A ): at most 8 cells by `octant_cell`, with walls.
/// `false`: one of them refused ( a mixed plane, an empty side ): clip instead.
inline bool octant_piece( const double *H, const double *wlo, const double *whi, const double *lo, const double *hi, double &vol, double tol = 1e-12 ) {
    double c[ 3 ];
    for( int d = 0; d < 3; ++d ) {
        const int ep = dir3( d == 0, d == 1, d == 2 ), em = dir3( -( d == 0 ), -( d == 1 ), -( d == 2 ) );
        c[ d ] = 0.5 * ( std::min( H[ ep ], whi[ d ] ) - std::min( H[ em ], wlo[ d ] ) );
    }
    // per axis, the terms: ( sign, lower wall, upper wall ), walls as positions relative to the seed
    struct Term { double s, a, b; };
    Term t[ 3 ][ 2 ];
    int nt[ 3 ];
    for( int d = 0; d < 3; ++d ) {
        const double A = std::max( lo[ d ], -wlo[ d ] ), B = std::min( hi[ d ], whi[ d ] );
        if( ! ( A < B ) ) { vol = 0; return true; }
        if( A <= c[ d ] && c[ d ] <= B ) { t[ d ][ 0 ] = { 1, A, B }; nt[ d ] = 1; }
        else if( c[ d ] < A ) { t[ d ][ 0 ] = { 1, -wlo[ d ], B }; t[ d ][ 1 ] = { -1, -wlo[ d ], A }; nt[ d ] = 2; }
        else { t[ d ][ 0 ] = { 1, A, whi[ d ] }; t[ d ][ 1 ] = { -1, B, whi[ d ] }; nt[ d ] = 2; }
    }
    vol = 0;
    Cell3Out o;
    for( int i = 0; i < nt[ 0 ]; ++i ) for( int j = 0; j < nt[ 1 ]; ++j ) for( int k = 0; k < nt[ 2 ]; ++k ) {
        const Term *q[ 3 ] = { &t[ 0 ][ i ], &t[ 1 ][ j ], &t[ 2 ][ k ] };
        double wl[ 3 ], wh[ 3 ];
        for( int d = 0; d < 3; ++d ) { wl[ d ] = -q[ d ]->a; wh[ d ] = q[ d ]->b; }
        if( ! octant_cell( H, wl, wh, o, tol ) ) return false;
        vol += q[ 0 ]->s * q[ 1 ]->s * q[ 2 ]->s * o.vol;
    }
    return true;
}

/// THE CELL BY CLIPPING ( `sdotplan::Cell3` ): the box of the walls and of the axis planes ( tight: a huge box cut down to a far cell makes
/// Cell3 fail ), cut by the other planes e . x <= h, `ne` of them ( `e` 3 ints each, `id` where its area goes ), relative to the seed.
/// `false`: Cell3 failed; `empty`: no cell
inline bool build_clip_once( sdotplan::Cell3 &cell, const double *wlo, const double *whi, int ne, const int *e, const double *h, const int *id, bool &empty,
                             bool reverse, double push ) {
    double lo[ 3 ] = { -wlo[ 0 ], -wlo[ 1 ], -wlo[ 2 ] }, hi[ 3 ] = { whi[ 0 ], whi[ 1 ], whi[ 2 ] };
    int lo_id[ 3 ] = { -1, -3, -5 }, hi_id[ 3 ] = { -2, -4, -6 };
    for( int k = 0; k < ne; ++k ) {
        const int *f = e + 3 * k;
        if( ( f[ 0 ] != 0 ) + ( f[ 1 ] != 0 ) + ( f[ 2 ] != 0 ) != 1 ) continue;
        const int d = f[ 0 ] ? 0 : f[ 1 ] ? 1 : 2, sg = f[ d ];
        const double x = h[ k ] / std::abs( sg );
        if( sg > 0 && x < hi[ d ] ) { hi[ d ] = x; hi_id[ d ] = id[ k ]; }
        if( sg < 0 && -x > lo[ d ] ) { lo[ d ] = -x; lo_id[ d ] = id[ k ]; }
    }
    empty = false;
    for( int d = 0; d < 3; ++d ) if( ! ( lo[ d ] < hi[ d ] ) ) { empty = true; cell.nv = 0; cell.np = 0; cell.fail = false; return true; }
    cell.box( lo, hi );
    for( int d = 0; d < 3; ++d ) { cell.id[ 2 * d ] = lo_id[ d ]; cell.id[ 2 * d + 1 ] = hi_id[ d ]; }
    for( int q = 0; q < ne; ++q ) {
        const int k = reverse ? ne - 1 - q : q, *f = e + 3 * k;
        if( ( f[ 0 ] != 0 ) + ( f[ 1 ] != 0 ) + ( f[ 2 ] != 0 ) == 1 ) continue;
        cell.cut( f[ 0 ], f[ 1 ], f[ 2 ], h[ k ] + push * ( 1 + std::abs( h[ k ] ) ), id[ k ] );
    }
    if( cell.nv == 0 ) empty = true;
    return ! cell.fail;
}

/// `build_clip_once`, again when Cell3 fails ( the signs of a cut are noise when many planes go through a point: the uniform grid is the
/// worst case ): the cuts in the other order, then the planes pushed out by 1e-14 ( relative ), what no mass sees
inline bool build_clip( sdotplan::Cell3 &cell, const double *wlo, const double *whi, int ne, const int *e, const double *h, const int *id, bool &empty ) {
    if( build_clip_once( cell, wlo, whi, ne, e, h, id, empty, false, 0.0 ) ) return true;
    if( build_clip_once( cell, wlo, whi, ne, e, h, id, empty, true, 0.0 ) ) return true;
    for( double push : { 1e-14, 1e-13, 1e-12 } )
        if( build_clip_once( cell, wlo, whi, ne, e, h, id, empty, false, push ) ) return true;
    return false;
}

/// `build_clip`, then the volume, the areas by id ( `nid` of them; ids < 0 or >= nid go nowhere ) and the walls ( 2 d + ( + side ) )
inline bool clip_cell( sdotplan::Cell3 &cell, const double *wlo, const double *whi, int ne, const int *e, const double *h, const int *id,
                       double &vol, double *area, int nid, double *wall ) {
    for( int k = 0; k < nid; ++k ) area[ k ] = 0;
    for( int d = 0; d < 6; ++d ) wall[ d ] = 0;
    vol = 0;
    bool empty;
    if( ! build_clip( cell, wlo, whi, ne, e, h, id, empty ) ) return false;
    if( empty ) return true;
    vol = cell.measure();
    for( int k = 0; k < cell.np; ++k ) {
        const double ar = 0.5 * std::sqrt( cell.Sx[ k ] * cell.Sx[ k ] + cell.Sy[ k ] * cell.Sy[ k ] + cell.Sz[ k ] * cell.Sz[ k ] );
        const int w = cell.id[ k ];
        if( w >= 0 ) { if( w < nid ) area[ w ] += ar; }
        else if( w >= -6 ) wall[ -1 - w ] += ar;         // ( `Cell3::box`: wall d = axis d / 2, the upper one when d & 1 )
    }
    return true;
}

} // namespace grid
} // namespace sdot
