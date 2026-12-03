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

} // namespace sdot
