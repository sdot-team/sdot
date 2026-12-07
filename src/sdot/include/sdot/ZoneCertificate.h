#pragma once

// =====================================================================================
// THE ARITHMETIC OF A ZONE CERTIFICATE, shared by the rings of the solver ( `sdotplan/Zones2D.h`, `Zones3D.h` ) and the dedicated grid
// solvers ( `grid/GridNewton2D.h`, `gpu/GridNewton2D.cuh` ): host and device.
//
// A certificate sums the areas of the pieces of the cells in a zone and compares the sum to the area of the zone: cells cut by fewer
// planes than the true ones are larger, so a sum past the area says that some cell is too large. What is left is rounding: each piece
// carries a tolerance `t` ( `zone_piece_tol` ), and a zone is judged against `K sqrt( sum t^2 ) + c az` ( `zone_tolerance` ) -- the
// roundings of the pieces taken as independent, `K` the margin ( 4 in 2D, 6 in 3D ), `c az` the rounding of the zone's own area. A
// tolerance too small costs cells made again; too large, it lets a cell pass that is too large by more than it.
//
// `quad_area`: the area of a polygon in a quadrant, what splits a cell between the 2 x 2 zones it meets ( by differences ): the rings'
// and the card's ( the CPU grid keeps `GridNewton2D::quad_areas`, which shares a cut between the three areas: 4 % faster there ).
// =====================================================================================

#include <loom/support/common_macros.h> // HD
#include <cmath>

#ifdef __CUDACC__
#define SDOT_ZONE_INLINE __forceinline__
#else
#define SDOT_ZONE_INLINE inline
#endif

namespace sdot {

/// the rounding of the area of ONE piece of a cell: its edges move by about `eps` times how far they are from where their
/// coordinates were computed ( `reach`: from the seed, from the centre of the zone ), all along its perimeter. `scale`: the length
/// below which distances do not count ( the half side of a zone for the rings, one index unit for the grids ). Plus the shoelace's
/// own rounding: its products, taken from the seed, are of size `reach^2` and cancel down to the area, each rounded by `eps reach^2`
/// -- 30x the edge term for a small cell far from its seed ( sharp gaussians on a grid: perimeter 0.3-1.6 px, seeds 100-320 px away;
/// `5e-17 reach^2` is just enough there, `2e-16` keeps a 4x margin; `fix-majorants-tolerance.md` §4 ). `F`: a float or a SIMD vector
/// of them
template<class F>
HD SDOT_ZONE_INLINE F zone_piece_tol( F reach, F perimeter, F scale ) {
    return F( 2e-15 ) * ( reach + scale ) * ( perimeter + scale ) + F( 2e-16 ) * reach * reach;
}

/// `c` of `zone_tolerance`: the relative rounding of the area of a zone, for a box ( a few products of its sides ) and otherwise
HD SDOT_ZONE_INLINE double zone_area_c( bool box ) {
    return box ? 4e-16 : 1e-15;
}

/// THE TOLERANCE OF A ZONE of area ( volume ) `az`, `sum_t2` the sum of the squares of the tolerances of its pieces
template<int D>
HD SDOT_ZONE_INLINE double zone_tolerance( double sum_t2, double az, double c ) {
    return ( D == 2 ? 4 : 6 ) * sqrt( sum_t2 ) + c * az;
}

/// THE AREA OF THE POLYGON ( `nv` vertices, `vert( e, x, y )` ) in `x <= X` ( when `CX` ) and `y <= Y` ( when `CY` ): one pass, the
/// clipped polygon's shoelace on the fly, in coordinates centred on `( X, Y )`. `nv` may be a `std::integral_constant` ( unrolled )
template<bool CX,bool CY,class V>
HD SDOT_ZONE_INLINE double quad_area( const V &vert, auto nv, double X, double Y ) {
    const int n = nv;
    double fx[ 2 ], fy[ 2 ], qx[ 2 ], qy[ 2 ], gx = 0, gy = 0, px = 0, py = 0, area = 0;
    bool st[ 3 ] = { false, false, false };
    auto out = [&]( double x, double y ) {               // ( the last stage: the shoelace )
        if ( ! st[ 2 ] ) { st[ 2 ] = true; gx = x; gy = y; } else area += px * y - py * x;
        px = x; py = y;
    };
    auto stage1 = [&]( double x, double y ) {            // ( y <= 0 )
        if constexpr ( ! CY ) { out( x, y ); return; }
        if ( ! st[ 1 ] ) { st[ 1 ] = true; fx[ 1 ] = qx[ 1 ] = x; fy[ 1 ] = qy[ 1 ] = y; return; }
        const double ax = qx[ 1 ], ay = qy[ 1 ];
        qx[ 1 ] = x; qy[ 1 ] = y;
        if ( ( ay <= 0 ) != ( y <= 0 ) ) { const double u = ay / ( ay - y ); out( ax + u * ( x - ax ), 0.0 ); }
        if ( y <= 0 ) out( x, y );
    };
    auto stage0 = [&]( double x, double y ) {            // ( x <= 0 )
        if constexpr ( ! CX ) { stage1( x, y ); return; }
        if ( ! st[ 0 ] ) { st[ 0 ] = true; fx[ 0 ] = qx[ 0 ] = x; fy[ 0 ] = qy[ 0 ] = y; return; }
        const double ax = qx[ 0 ], ay = qy[ 0 ];
        qx[ 0 ] = x; qy[ 0 ] = y;
        if ( ( ax <= 0 ) != ( x <= 0 ) ) { const double u = ax / ( ax - x ); stage1( 0.0, ay + u * ( y - ay ) ); }
        if ( x <= 0 ) stage1( x, y );
    };
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for ( int e = 0; e < n; ++e ) { double x, y; vert( e, x, y ); stage0( x - X, y - Y ); }
    // ( closing: the first stage's last edge, then the second's, then the shoelace )
    if constexpr ( CX ) if ( st[ 0 ] ) {
        const double ax = qx[ 0 ], ay = qy[ 0 ], x = fx[ 0 ], y = fy[ 0 ];
        if ( ( ax <= 0 ) != ( x <= 0 ) ) { const double u = ax / ( ax - x ); stage1( 0.0, ay + u * ( y - ay ) ); }
        if ( x <= 0 ) stage1( x, y );
    }
    if constexpr ( CY ) if ( st[ 1 ] ) {
        const double ax = qx[ 1 ], ay = qy[ 1 ], x = fx[ 1 ], y = fy[ 1 ];
        if ( ( ay <= 0 ) != ( y <= 0 ) ) { const double u = ay / ( ay - y ); out( ax + u * ( x - ax ), 0.0 ); }
        if ( y <= 0 ) out( x, y );
    }
    if ( st[ 2 ] ) area += px * gy - py * gx;
    return area / 2;
}

/// THE 3D SIBLING OF `quad_area`, a face at a time: the face of a convex cell ( its vertices `push`ed in cycle order, counted from a
/// corner `C` ) clipped to `x <= 0` ( when `cx` ), `y <= 0`, `z <= 0`, and `close()` the sum `q_0 . ( q_a x q_b )` over the fan of what
/// is left: six times the signed volume of the pyramid from `C`. Summed over the faces of the cell ( each oriented outward ), six times
/// the volume of the cell in the octant `x <= C_x, y <= C_y, z <= C_z` -- the faces the octant adds pass through `C` and count for
/// nothing. A cell over `2 x 2 x 2` zones ( or more, `gpu/Rings3D.cuh` ) gives its pieces by differences of these volumes.
struct OctFan {
    bool   cx, cy, cz;
    bool   st[ 3 ] = { false, false, false };
    double f[ 3 ][ 3 ], q[ 3 ][ 3 ];                     ///< per stage: its first point, its last one
    double g[ 3 ], p[ 3 ], acc = 0;
    int    nout = 0;

    HD SDOT_ZONE_INLINE OctFan( bool cx_, bool cy_, bool cz_ ) : cx( cx_ ), cy( cy_ ), cz( cz_ ) {}

    HD SDOT_ZONE_INLINE void out( double x, double y, double z ) {
        if ( nout == 0 ) { g[ 0 ] = x; g[ 1 ] = y; g[ 2 ] = z; }
        else if ( nout >= 2 ) acc += g[ 0 ] * ( p[ 1 ] * z - p[ 2 ] * y ) + g[ 1 ] * ( p[ 2 ] * x - p[ 0 ] * z ) + g[ 2 ] * ( p[ 0 ] * y - p[ 1 ] * x );
        p[ 0 ] = x; p[ 1 ] = y; p[ 2 ] = z;
        ++nout;
    }
    /// the edge from the last point of stage `S` to `( x, y, z )`, clipped to coordinate `S <= 0`
    template<int S>
    HD SDOT_ZONE_INLINE void edge( const double *a, double x, double y, double z ) {
        const double b[ 3 ] = { x, y, z };
        const double ua = a[ S ], ub = b[ S ];
        if ( ( ua <= 0 ) != ( ub <= 0 ) ) {
            const double u = ua / ( ua - ub );
            double m[ 3 ] = { a[ 0 ] + u * ( b[ 0 ] - a[ 0 ] ), a[ 1 ] + u * ( b[ 1 ] - a[ 1 ] ), a[ 2 ] + u * ( b[ 2 ] - a[ 2 ] ) };
            m[ S ] = 0;
            next<S + 1>( m[ 0 ], m[ 1 ], m[ 2 ] );
        }
        if ( ub <= 0 ) next<S + 1>( x, y, z );
    }
    template<int S>
    HD SDOT_ZONE_INLINE void next( double x, double y, double z ) {
        if constexpr ( S == 3 ) {
            out( x, y, z );
        } else {
            if ( ! ( S == 0 ? cx : S == 1 ? cy : cz ) ) { next<S + 1>( x, y, z ); return; }
            if ( ! st[ S ] ) { st[ S ] = true; f[ S ][ 0 ] = q[ S ][ 0 ] = x; f[ S ][ 1 ] = q[ S ][ 1 ] = y; f[ S ][ 2 ] = q[ S ][ 2 ] = z; return; }
            const double a[ 3 ] = { q[ S ][ 0 ], q[ S ][ 1 ], q[ S ][ 2 ] };
            q[ S ][ 0 ] = x; q[ S ][ 1 ] = y; q[ S ][ 2 ] = z;
            edge<S>( a, x, y, z );
        }
    }
    HD SDOT_ZONE_INLINE void push( double x, double y, double z ) { next<0>( x, y, z ); }
    template<int S>
    HD SDOT_ZONE_INLINE void close_stage() {
        if ( ( S == 0 ? cx : S == 1 ? cy : cz ) && st[ S ] ) {
            const double a[ 3 ] = { q[ S ][ 0 ], q[ S ][ 1 ], q[ S ][ 2 ] };
            edge<S>( a, f[ S ][ 0 ], f[ S ][ 1 ], f[ S ][ 2 ] );
        }
    }
    /// the closing edges, stage by stage, then the fan's sum
    HD SDOT_ZONE_INLINE double close() {
        close_stage<0>();
        close_stage<1>();
        close_stage<2>();
        return acc;
    }
};

} // namespace sdot
