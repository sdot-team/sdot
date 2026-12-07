#pragma once

// =====================================================================================
// THE RINGS OF THE CARD, 3D ( the default where they apply, `Tuning( card_rings = False )` for the walk ): the sweeps of a card Newton after its first
// diagram, cut from the graph of the accepted diagram instead of walked down the tree -- `sdotplan/Rings3D.h`'s plan on the card.
//
//   * RING 1: the cell of `k` cut by the rows of the CSR of the accepted laplacian ( `Laplacian2D.cuh`, ranks, sorted by column ),
//     the nearest planes first ( a warp sort of 32 keys ); RING 2: the rows of those neighbours, each candidate kept if it is not
//     in ring 1 ( a binary search in the sorted row ), not seen yet ( a list in shared memory ) and its plane meets the sphere of
//     the cell; then cut. A cell of no neighbour, past the registers ( 64 vertices ), or fine ( `local_radius3` ): the walk.
//   * THE PROOF is the zones' ( `ZoneCertificate.h`, as on the CPU ): a grid of boxes over the domain box, each cell's PIECES in the
//     zones it meets ( at most 3 per axis ) by differences of its volumes in octants ( `OctFan` ), on the re-solved double vertices,
//     added by atomics with their tolerances. Facets prove nothing. A zone whose sum is past its volume by more than its tolerance
//     has its cells made again by THE WALK ( the existing passes on a list ); their facets already in the COO are taken out first
//     ( the COO compacted in place ). The cells the ring pass could not do are walked BEFORE the judgement, their pieces added.
//   * THE GRID adapts to the cells: per axis, a zone at least half the largest extent of the cells of the last ring sweep ( a
//     histogram of their extents ), about `per_zone` ( 512 ) cells each otherwise.
//
// Not here: groups, periodicity, densities, domains other than a box ( the Newton keeps the walk for them ).
// =====================================================================================

#include "Cell3D.cuh"
#include "../ZoneCertificate.h"
#include "../sdotplan/Cell3.h"
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <chrono>

namespace sdot::gpu3d {

constexpr int RINGS_KMAX = 2;                            ///< zone lines a cell may cross per axis ( 3 zones )
constexpr int RINGS_NE   = ( RINGS_KMAX + 1 ) * ( RINGS_KMAX + 1 ) * ( RINGS_KMAX + 1 );
constexpr int RINGS_HB   = 64;                           ///< bins of the histogram of the extents ( half octaves of the domain's side )
constexpr int RINGS_CAND = 128;                          ///< ring-2 candidates held at once per warp
constexpr int RINGS_R1   = 64;                           ///< the row of the cell held in shared memory ( ring 1, for the membership test )
constexpr int RINGS_SH   = 768;                          ///< bytes per warp past a register pass's ( candidates and ring 1, then the octant volumes )

/// what a cell is to the zones ( `RingWork::span` ): a ring cell `z0 | k_x << 26 | k_y << 28 | k_z << 30` ( `z0` its lowest zone,
/// `k` the lines it crosses ), bit 25 when it is exact ( walked ); or one of these
constexpr unsigned SPAN_LOOSE = 0xffffffffu;             ///< the ring pass could not do it, nothing written: walked before the judgement
constexpr unsigned SPAN_KILL  = 0xfffffffeu;             ///< written, to be made again ( its facets taken out of the COO )
constexpr unsigned SPAN_EMPTY = 0xfffffffdu;             ///< empty: exact
constexpr unsigned SPAN_NODEP = 0xfffffffcu;             ///< exact, but over too many zones to give its pieces
constexpr unsigned SPAN_EXACT = 1u << 25;

struct RingCounters {
    unsigned long long nlist, nbad, nredo, nkill, ndead, holes, movers, nloose, nring2, nempty, npieces, nfull, nr2eff, pad[ 3 ];   ///< ( `npieces`, `nfull`: the pieces, the zones not empty )
    unsigned hist[ 3 ][ RINGS_HB ];
};

/// the grid of zones: lines `lo + i h`, the last one `hi`, along the axes of the box
struct RingZones {
    double lo[ 3 ], hi[ 3 ], h[ 3 ], hs, size;
    int    G[ 3 ];
    SI     NZ;
    __host__ __device__ double line( int a, int i ) const { return i >= G[ a ] ? hi[ a ] : lo[ a ] + i * h[ a ]; }
    /// a vector in the frame of the zones ( the box's: a copy )
    __host__ __device__ void to( double x, double y, double z, double *u ) const { u[ 0 ] = x; u[ 1 ] = y; u[ 2 ] = z; }
};

template<class TR>
struct RingWork {
    const SI     *row = nullptr;                         ///< the CSR of the accepted diagram ( ranks )
    const TR     *col = nullptr;
    unsigned     *span = nullptr;                        ///< per cell
    double       *E = nullptr, *T = nullptr;             ///< per zone: the sum of the pieces, of the squares of their tolerances
    double        fband = 0;                             ///< a float sweep: eps_f, its cells judged at the float walk's own precision ( `RingFuse::end` )
    unsigned char *bad = nullptr;                        ///< per zone
    RingCounters *rc = nullptr;
    RingZones     z;
    bool          skip2 = false;                         ///< this sweep without ring 2 ( `RingHost::r2auto` )
};

// ---- device helpers -----------------------------------------------------------------------------------------------------

/// the 32 keys of a warp sorted ( bitonic ), each with the lane it came from: lane `i` ends with the `i`-th smallest
__device__ __forceinline__ void warp_sort( float &key, int &src ) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for ( int k = 2; k <= 32; k <<= 1 )
#pragma unroll
        for ( int j = k >> 1; j > 0; j >>= 1 ) {
            const float ok = __shfl_xor_sync( FULL, key, j );
            const int   oi = __shfl_xor_sync( FULL, src, j );
            const bool up = ( lane & k ) == 0, low = ( lane & j ) == 0;
            const bool other_less = ok < key || ( ok == key && oi < src );
            if ( low == up ? other_less : ! other_less ) { key = ok; src = oi; }
        }
}

template<class TR>
__device__ __forceinline__ bool in_sorted( const TR *col, SI b, SI e, TR m ) {
    while ( b < e ) {
        const SI mid = ( b + e ) >> 1;
        const TR c = col[ mid ];
        if ( c == m ) return true;
        if ( c < m ) b = mid + 1; else e = mid;
    }
    return false;
}

/// the planes held by the lanes ( `valid` ), cut nearest first. `false`: the cell is empty or overflowed ( `state` )
template<class TK,class TR,int S>
__device__ __forceinline__ bool cut_sorted( RegCell<TK,TR,S> &cell, const Plane<TK> &P, TR id, bool valid, int *done = nullptr ) {
    const int lane = threadIdx.x & 31;
    float key = INFINITY;
    if ( valid ) {
        const float d2 = float( P.dx * P.dx + P.dy * P.dy + P.dz * P.dz );
        key = d2 > 0 ? float( P.off ) * rsqrtf( d2 ) : -INFINITY;
    }
    int src = lane;
    warp_sort( key, src );
    const int nq = __popc( __ballot_sync( FULL, valid ) );
    for ( int jj = 0; jj < nq; ++jj ) {
        const int s = __shfl_sync( FULL, src, jj );
        Plane<TK> pj;
        pj.dx = __shfl_sync( FULL, P.dx, s );
        pj.dy = __shfl_sync( FULL, P.dy, s );
        pj.dz = __shfl_sync( FULL, P.dz, s );
        pj.off = __shfl_sync( FULL, P.off, s );
        pj.tol = __shfl_sync( FULL, P.tol, s );
        const TR c = __shfl_sync( FULL, id, s );
        const int r = cell.cut( pj, c );
        if ( done ) *done += r == CUT_DONE;
        if ( r == CUT_EMPTY || r == CUT_OVERFLOW ) {
            cell.state = r;
            return false;
        }
    }
    return true;
}

/// WHERE A FINISHED CELL LIES among the zones ( every lane, uniform ): its lowest zone `a0`, the lines it crosses per axis `kk`, its
/// reach `r` ( for the tolerances ), its code for `span`; the histogram of its extents ( for the next grid ). `false`: settled by
/// `code` alone ( empty, or over too many zones )
struct RingLoc { int a0[ 3 ], kk[ 3 ], NE; double r, band = 0; SI z0; unsigned code; };
template<class TR,class Topo>
__device__ __forceinline__ bool rings_locate( const RingWork<TR> &rw, const Fin<TR,Topo> &c, const Origin &o, bool exact, RingLoc &L ) {
    const int lane = threadIdx.x & 31;
    const int nv = c.nv;
    if ( nv == 0 ) {
        L.code = SPAN_EMPTY;
        return false;
    }
    const RingZones &z = rw.z;
    double lo[ 3 ] = { 1e300, 1e300, 1e300 }, hi[ 3 ] = { -1e300, -1e300, -1e300 }, r2 = 0;
    for ( int i = lane; i < nv; i += 32 ) {
        double v[ 3 ];
        z.to( c.vx[ i ], c.vy[ i ], c.vz[ i ], v );
        for ( int d = 0; d < 3; ++d ) { lo[ d ] = fmin( lo[ d ], v[ d ] ); hi[ d ] = fmax( hi[ d ], v[ d ] ); }
        r2 = fmax( r2, v[ 0 ] * v[ 0 ] + v[ 1 ] * v[ 1 ] + v[ 2 ] * v[ 2 ] );
    }
#pragma unroll
    for ( int s = 16; s; s >>= 1 ) {
        for ( int d = 0; d < 3; ++d ) {
            lo[ d ] = fmin( lo[ d ], __shfl_xor_sync( FULL, lo[ d ], s ) );
            hi[ d ] = fmax( hi[ d ], __shfl_xor_sync( FULL, hi[ d ], s ) );
        }
        r2 = fmax( r2, __shfl_xor_sync( FULL, r2, s ) );
    }
    double P[ 3 ];
    z.to( o.x, o.y, o.z, P );
    for ( int d = 0; d < 3; ++d ) {
        // ( widened: a cell past a line by the rounding counts as crossing it, its piece beyond is ~0 )
        const double e = 1e-13 * ( fabs( P[ d ] ) + hi[ d ] - lo[ d ] );
        const double ul = ( lo[ d ] + P[ d ] - e - z.lo[ d ] ) / z.h[ d ], uh = ( hi[ d ] + P[ d ] + e - z.lo[ d ] ) / z.h[ d ];
        const int a = ::min( ::max( int( floor( ul ) ), 0 ), z.G[ d ] - 1 ), b = ::min( ::max( int( floor( uh ) ), 0 ), z.G[ d ] - 1 );
        L.a0[ d ] = a;
        L.kk[ d ] = b - a;
    }
    if ( lane < 3 ) {                                    // ( the extents, for the next grid )
        const double e = lane == 0 ? hi[ 0 ] - lo[ 0 ] : lane == 1 ? hi[ 1 ] - lo[ 1 ] : hi[ 2 ] - lo[ 2 ];
        const double Lz = z.hi[ lane ] - z.lo[ lane ];
        const int b = e > 0 ? ::min( ::max( int( -2 * log2( e / Lz ) ), 0 ), RINGS_HB - 1 ) : RINGS_HB - 1;
        atomicAdd( &rw.rc->hist[ lane ][ b ], 1u );
    }
    if ( L.kk[ 0 ] > RINGS_KMAX || L.kk[ 1 ] > RINGS_KMAX || L.kk[ 2 ] > RINGS_KMAX ) {
        L.code = exact ? SPAN_NODEP : SPAN_KILL;
        return false;
    }
    L.NE = ( L.kk[ 0 ] + 1 ) * ( L.kk[ 1 ] + 1 ) * ( L.kk[ 2 ] + 1 );
    L.r = sqrt( r2 ) + z.hs;
    L.z0 = SI( L.a0[ 0 ] ) + SI( z.G[ 0 ] ) * ( SI( L.a0[ 1 ] ) + SI( z.G[ 1 ] ) * SI( L.a0[ 2 ] ) );
    L.code = unsigned( L.z0 ) | ( exact ? SPAN_EXACT : 0u ) | ( unsigned( L.kk[ 0 ] ) << 26 ) | ( unsigned( L.kk[ 1 ] ) << 28 ) | ( unsigned( L.kk[ 2 ] ) << 30 );
    return true;
}

/// ( within the rounding of the zones: they would not see it, `Rings3D.h` )
__device__ __forceinline__ bool rings_too_thin( const RingLoc &L, double vol ) { return ! ( vol > 64 * 6e-16 * L.r * L.r * L.r ); }

/// a piece of `L`'s cell in zone `a0 + ( ia, ib, ic )`, with its tolerance ( `Zones3D.h::put`: `6e-16 r^3`, and the lines' rounding when
/// the cell crosses some; the differences of up to 8 volumes )
template<class TR>
__device__ __forceinline__ void rings_put( const RingWork<TR> &rw, const RingLoc &L, int ia, int ib, int ic, double piece ) {
    const RingZones &z = rw.z;
    const double r = L.r;
    const double tol = ( L.NE == 1 ? 6e-16 * r * r * r : 4 * 6e-16 * r * r * r + 2e-16 * z.size * r * r ) + L.band;
    const SI zz = SI( L.a0[ 0 ] + ia ) + SI( z.G[ 0 ] ) * ( SI( L.a0[ 1 ] + ib ) + SI( z.G[ 1 ] ) * SI( L.a0[ 2 ] + ic ) );
    atomicAdd( rw.E + zz, piece );
    atomicAdd( rw.T + zz, tol * tol );
}

/// THE PIECES OF A LOCATED CELL by the faces walked again, an octant after the other ( every lane; `V`: `RINGS_NE` doubles of the
/// warp's ): any `kk <= RINGS_KMAX`. Its code for `span`
template<class TR,class Topo>
__device__ __forceinline__ unsigned rings_octants( const RingWork<TR> &rw, const Fin<TR,Topo> &c, const Origin &o, const RingLoc &L, double vol, double *V, bool exact ) {
    const int lane = threadIdx.x & 31;
    const int nv = c.nv, nc = c.nc;
    const RingZones &z = rw.z;
    double P[ 3 ];
    z.to( o.x, o.y, o.z, P );
    const int n0 = L.kk[ 0 ] + 1, n1 = L.kk[ 1 ] + 1, NE = L.NE;
    // the faces of the lane ( `f = lane + 32 q` ): their lowest vertex and their number of vertices, once ( the tables of a global
    // cell, or a scan of the vertices )
    auto face_of = [&]( int f, int &v0, int &cnt ) {
        if ( c.first ) { v0 = c.first[ f ]; cnt = c.count[ f ]; return; }
        v0 = INT_MAX;
        cnt = 0;
        for ( int a = nv - 1; a >= 0; --a ) {
            const bool on = c.topo.cut( a, 0 ) == f || c.topo.cut( a, 1 ) == f || c.topo.cut( a, 2 ) == f;
            v0 = on ? a : v0;
            cnt += on;
        }
    };
    int fv0[ 2 ] = { INT_MAX, INT_MAX }, fcnt[ 2 ] = { 0, 0 };
#pragma unroll
    for ( int q = 0; q < 2; ++q )
        if ( lane + 32 * q < nc ) face_of( lane + 32 * q, fv0[ q ], fcnt[ q ] );
    // the volumes in the octants but the last ( nothing clipped: `vol` )
    for ( int e = 0; e < NE - 1; ++e ) {
        const int jx = e % n0 + 1, jy = ( e / n0 ) % n1 + 1, jz = e / ( n0 * n1 ) + 1;   // ( `k + 1`: that axis not clipped )
        const bool cx = jx <= L.kk[ 0 ], cy = jy <= L.kk[ 1 ], cz = jz <= L.kk[ 2 ];
        const double X = cx ? z.line( 0, L.a0[ 0 ] + jx ) - P[ 0 ] : 0.0;
        const double Y = cy ? z.line( 1, L.a0[ 1 ] + jy ) - P[ 1 ] : 0.0;
        const double Z = cz ? z.line( 2, L.a0[ 2 ] + jz ) - P[ 2 ] : 0.0;
        double acc = 0;
        bool broken = false;
        for ( int f = lane; f < nc; f += 32 ) {
            int v0, cnt;
            if ( f < 64 ) { v0 = f < 32 ? fv0[ 0 ] : fv0[ 1 ]; cnt = f < 32 ? fcnt[ 0 ] : fcnt[ 1 ]; }
            else face_of( f, v0, cnt );
            if ( v0 == INT_MAX )
                continue;
            const double nx = c.pl[ 4 * f ], ny = c.pl[ 4 * f + 1 ], nz = c.pl[ 4 * f + 2 ];
            OctFan of( cx, cy, cz );
            double nw = 0;
            int last = v0;
            auto put = [&]( int a ) {
                double u[ 3 ];
                z.to( c.vx[ a ], c.vy[ a ], c.vz[ a ], u );
                of.push( u[ 0 ] - X, u[ 1 ] - Y, u[ 2 ] - Z );
                const int b = last;                      // ( Newell, the edge b -> a )
                nw += nx * ( c.vy[ b ] - c.vy[ a ] ) * ( c.vz[ b ] + c.vz[ a ] ) + ny * ( c.vz[ b ] - c.vz[ a ] ) * ( c.vx[ b ] + c.vx[ a ] )
                    + nz * ( c.vx[ b ] - c.vx[ a ] ) * ( c.vy[ b ] + c.vy[ a ] );
                last = a;
            };
            const int io = cut_slot( c.topo, v0, f );
            int prev = v0, at = c.topo.nbr( v0, io == 0 ? 1 : 0 ), seen = 2;
            put( v0 );
            put( at );
            for ( int step = 0; step < nv; ++step ) {
                const int i1 = cut_slot( c.topo, at, f ), q = nbr_slot( c.topo, at, prev );
                const int nxt = c.topo.nbr( at, 3 - i1 - q );
                if ( nxt == v0 )
                    break;
                put( nxt );
                ++seen;
                prev = at;
                at = nxt;
            }
            put( v0 );                                   // ( Newell's closing edge; the fan's is nothing, `OctFan::out` keeps the first )
            broken |= seen != cnt;
            const double fan = of.close();
            acc += nw < 0 ? -fan : fan;
        }
        if ( __any_sync( FULL, broken ) )                // ( a face in several cycles: the walk )
            return exact ? SPAN_NODEP : SPAN_KILL;
        const double v = warp_sum( acc ) / 6;
        if ( lane == 0 ) V[ e ] = v;
    }
    if ( lane == 0 ) V[ NE - 1 ] = vol;
    __syncwarp();
    if ( lane < NE ) {
        const int ia = lane % n0, ib = ( lane / n0 ) % n1, ic = lane / ( n0 * n1 );
        auto at = [&]( int jx, int jy, int jz ) { return jx == 0 || jy == 0 || jz == 0 ? 0.0 : V[ ( jx - 1 ) + n0 * ( ( jy - 1 ) + n1 * ( jz - 1 ) ) ]; };
        const double piece = at( ia + 1, ib + 1, ic + 1 ) - at( ia, ib + 1, ic + 1 ) - at( ia + 1, ib, ic + 1 ) - at( ia + 1, ib + 1, ic )
                           + at( ia, ib, ic + 1 ) + at( ia, ib + 1, ic ) + at( ia + 1, ib, ic ) - at( ia, ib, ic );
        rings_put( rw, L, ia, ib, ic, piece );
    }
    __syncwarp();                                        // ( `V` is the next cell's )
    return L.code;
}

/// THE PIECES OF A FINISHED CELL ( every lane; `V`: `RINGS_NE` doubles of the warp's ) in the zones, added to their sums; its code
/// for `span` ( uniform ). `exact`: a walked cell
template<class TR,class Topo>
__device__ __forceinline__ unsigned rings_pieces( const RingWork<TR> &rw, const Fin<TR,Topo> &c, const Origin &o, double vol, double *V, bool exact ) {
    RingLoc L;
    if ( ! rings_locate( rw, c, o, exact, L ) )
        return L.code;
    if ( ! exact && rings_too_thin( L, vol ) )
        return SPAN_KILL;
    if ( L.NE == 1 ) {                                   // ( in one zone: the cell is its piece )
        if ( ( threadIdx.x & 31 ) == 0 ) rings_put( rw, L, 0, 0, 0, vol );
        return L.code;
    }
    return rings_octants( rw, c, o, L, vol, V, exact );
}

/// THE PIECES FUSED INTO THE WALK OF THE FACES ( `finish_warp`, `NoZones3` ), for a cell over at most 2 zones per axis ( the common
/// case: one line crossed ): each face, as `finish_warp` walks it, is placed against the lines ( all its vertices below, all above );
/// in an octant it does not cross, its share of the cell's volume there is a pyramid from the corner `C`, `( v0 - C ) . N` ( `N` the
/// sum of the fan's cross products: no walk ), and only the faces a line cuts are walked again, by `OctFan`. The rest ( 3 zones on an
/// axis ) by `rings_octants` after the finish. Every lane, `mode` uniform
template<class TR>
struct RingFuse {
    static constexpr bool ON = true;
    const RingWork<TR> &rw;
    bool    exact;
    double *V;                                           ///< the warp's doubles ( `rings_octants` )
    RingLoc L;
    int     mode = 0;                                    ///< 0 settled ( `L.code` ), 1 fused, 2 `rings_octants` after, 3 one zone
    unsigned cross = 0;                                  ///< bit `d`: one line crossed on axis `d`, at `X[ d ]` ( seed's frame )
    double  X[ 3 ] = { 0, 0, 0 };
    double  acc[ 7 ] = { 0, 0, 0, 0, 0, 0, 0 };          ///< per lane: 6 x the volume in the octant clipped on the axes `m` ( `acc[ m - 1 ]` )
    bool    broken = false;

    template<class Topo>
    __device__ __forceinline__ void begin( const Fin<TR,Topo> &c, const Origin &o ) {
        if ( ! rings_locate( rw, c, o, exact, L ) ) { mode = 0; return; }
        if ( L.NE == 1 ) { mode = 3; return; }
        if ( L.kk[ 0 ] > 1 || L.kk[ 1 ] > 1 || L.kk[ 2 ] > 1 ) { mode = 2; return; }
        mode = 1;
        double P[ 3 ];
        rw.z.to( o.x, o.y, o.z, P );
#pragma unroll
        for ( int d = 0; d < 3; ++d )
            if ( L.kk[ d ] ) { cross |= 1u << d; X[ d ] = rw.z.line( d, L.a0[ d ] + 1 ) - P[ d ]; }
    }
    struct Face { unsigned le = 7, gt = 7; };            ///< bit `d`: all the vertices of the face below the line of `d`, all above
    __device__ __forceinline__ Face face() const { return Face{}; }
    __device__ __forceinline__ void vertex( Face &fs, double x, double y, double z ) const {
        if ( mode != 1 ) return;
        double v[ 3 ];
        rw.z.to( x, y, z, v );
#pragma unroll
        for ( int d = 0; d < 3; ++d )
            if ( ( cross >> d ) & 1u ) {
                const bool in = v[ d ] - X[ d ] <= 0;    // ( `OctFan`'s test )
                fs.le &= in ? 7u : ~( 1u << d );
                fs.gt &= in ? ~( 1u << d ) : 7u;
            }
    }
    template<class Again>
    __device__ __forceinline__ void face_end( const Face &fs, const double *pl, double ox, double oy, double oz, double nx, double ny, double nz, bool one_cycle,
                                              Again &&again ) {
        if ( mode == 0 ) return;
        if ( mode != 1 ) return;
        if ( ! one_cycle ) { broken = true; return; }
        const double s = pl[ 0 ] * nx + pl[ 1 ] * ny + pl[ 2 ] * nz < 0 ? -1.0 : 1.0;   // ( outward: Newell's sign )
        double u0[ 3 ], N[ 3 ];                          // ( in the frame of the zones )
        rw.z.to( ox, oy, oz, u0 );
        rw.z.to( nx, ny, nz, N );
#pragma unroll
        for ( int m = 1; m < 8; ++m ) {
            if ( ( unsigned( m ) & ~cross ) || ( fs.gt & unsigned( m ) ) )   // ( not an octant of the cell; the face beyond a line of it )
                continue;
            const double Cx = m & 1 ? X[ 0 ] : 0.0, Cy = m & 2 ? X[ 1 ] : 0.0, Cz = m & 4 ? X[ 2 ] : 0.0;
            if ( ( fs.le & unsigned( m ) ) == unsigned( m ) )
                acc[ m - 1 ] += s * ( ( u0[ 0 ] - Cx ) * N[ 0 ] + ( u0[ 1 ] - Cy ) * N[ 1 ] + ( u0[ 2 ] - Cz ) * N[ 2 ] );
            else {
                OctFan of( m & 1, m & 2, m & 4 );
                again( [&]( double x, double y, double z ) { double u[ 3 ]; rw.z.to( x, y, z, u ); of.push( u[ 0 ] - Cx, u[ 1 ] - Cy, u[ 2 ] - Cz ); } );
                acc[ m - 1 ] += s * of.close();
            }
        }
    }
    /// after `finish_warp` ( every lane ): the pieces to the zones, the code for `span`
    template<class Topo>
    __device__ __forceinline__ unsigned end( const Fin<TR,Topo> &c, const Origin &o, double vol ) {
        const int lane = threadIdx.x & 31;
        if ( mode == 0 )
            return L.code;
        if ( ! exact && rings_too_thin( L, vol ) )
            return SPAN_KILL;
        // A FLOAT SWEEP, judged at the float walk's own precision: its cuts decided in float, a piece is trusted to `eps_f |vol|` ( the
        // float walk's cells are off by ~1e-7 of the mean against the rings' ), a rounding like the others, independent from a cell to the
        // next. ( Measured 03/12, slab 1e5: `widen`'s band over the surface of the cell let through cells 18 % off summed outright, 0.8 %
        // in squares; `eps_f r^3` cells 1.4 % off -- a needle's `r^3` is thousands of times its volume )
        if ( rw.fband > 0 )
            L.band = rw.fband * fabs( vol );
        if ( mode == 3 ) {
            if ( lane == 0 ) rings_put( rw, L, 0, 0, 0, vol );
            return L.code;
        }
        if ( mode == 2 )
            return rings_octants( rw, c, o, L, vol, V, exact );
        if ( __any_sync( FULL, broken ) )                // ( a face in several cycles: the walk )
            return exact ? SPAN_NODEP : SPAN_KILL;
        double W[ 8 ];                                   // ( the volume in the octant clipped on `m`; nothing clipped: the cell )
        W[ 0 ] = vol;
#pragma unroll
        for ( int m = 1; m < 8; ++m )
            W[ m ] = ( unsigned( m ) & ~cross ) ? 0.0 : warp_sum( acc[ m - 1 ] ) / 6;
        // the piece on the high side of the lines `h` ( a subset of `cross` ), the low side of the others: inclusion-exclusion over `h`
        const unsigned h = unsigned( lane );
        if ( lane < 8 && ! ( h & ~cross ) ) {
            const unsigned lo = cross & ~h;
            double piece = 0;
#pragma unroll
            for ( int t = 0; t < 8; ++t ) {
                if ( unsigned( t ) & ~h ) continue;
                const unsigned m = lo | unsigned( t );
                double w = 0;
#pragma unroll
                for ( int j = 0; j < 8; ++j ) w = m == unsigned( j ) ? W[ j ] : w;
                piece += __popc( t ) & 1 ? -w : w;
            }
            rings_put( rw, L, int( h & 1u ), int( ( h >> 1 ) & 1u ), int( ( h >> 2 ) & 1u ), piece );
        }
        return L.code;
    }
};

/// what the cells do once finished: their pieces, fused into the walk of their faces ( `RingFuse` ); `exact`: walked
template<class TR>
struct RingPost {
    RingWork<TR> rw;
    double      *V;
    bool         exact;
    __device__ __forceinline__ RingFuse<TR> fused() const { return RingFuse<TR>{ rw, exact, V }; }
    template<class Topo>
    __device__ __forceinline__ void operator()( TR k, const Fin<TR,Topo> &fin, const Origin &o, double vol, RingFuse<TR> &zn ) const {
        const unsigned s = zn.end( fin, o, vol );
        if ( ( threadIdx.x & 31 ) == 0 ) rw.span[ k ] = s;
    }
};

// ---- the kernels --------------------------------------------------------------------------------------------------------

/// THE RING PASS: every cell, a warp each ( `S1` registers ); what it cannot do goes to `list` ( `rc->nlist` )
template<class Pb>
__global__ void __launch_bounds__( BLOCK, first_blocks<typename Pb::TK> ) rings_pass3( Pb pb, RingWork<typename Pb::TR> rw, typename Pb::TR *list ) {
    using TK = typename Pb::TK;
    using TR = typename Pb::TR;
    extern __shared__ __align__( 16 ) unsigned char shared_bytes_[];
    unsigned char *sh = shared_bytes_ + ( threadIdx.x >> 5 ) * ( reg_shared_bytes<TR,S1>() + RINGS_SH );
    static_assert( ( RINGS_CAND + RINGS_R1 ) * sizeof( TR ) <= RINGS_SH && RINGS_NE * 8 <= RINGS_SH, "the warp's bytes past the register pass's" );
    TR *cand = reinterpret_cast<TR *>( sh + reg_shared_bytes<TR,S1>() ), *ring1 = cand + RINGS_CAND;
    double *V = reinterpret_cast<double *>( sh + reg_shared_bytes<TR,S1>() );
    const int lane = threadIdx.x & 31;
    const unsigned long long gwarp = ( SI( blockIdx.x ) * blockDim.x + threadIdx.x ) >> 5, nwarps = ( SI( gridDim.x ) * blockDim.x ) >> 5;
    for ( unsigned long long i = gwarp; i < ( unsigned long long ) pb.n; i += nwarps ) {
        const TR k = TR( i );
        auto loose = [&] {
            if ( lane == 0 ) {
                rw.span[ k ] = SPAN_LOOSE;
                list[ atomicAdd( &rw.rc->nlist, 1ull ) ] = k;
            }
        };
        const SI r0 = rw.row[ k ], r1 = rw.row[ k + 1 ];
        if ( r1 - r0 < 1 ) { loose(); continue; }
        const typename Pb::SeedT f = pb.seeds[ k ];
        RegCell<TK,TR,S1> cell;
        {
            TK b[ 6 ];
            start3( pb, k, b );
            if ( local_radius3( pb, k, lane, b ) > 0.f ) { loose(); continue; }
            cell.init( lane, b );
        }
        bool alive = start_or_cut3( pb, k, cell );
        // RING 1: the row of `k`, 32 at a time, the nearest first
        for ( SI base = r0; alive && base < r1; base += 32 ) {
            const SI q = base + lane;
            const TR j = q < r1 ? rw.col[ q ] : k;
            Plane<TK> P{};
            if ( j != k ) {
                P = bisector<Pb::W>( f, pb.seeds[ j ] );
                widen( P, cell.L );
            }
            alive = cut_sorted( cell, P, j, j != k );
        }
        // RING 2: the rows of the neighbours, what meets the sphere of the cell and is not in ring 1
        if ( alive && ! rw.skip2 ) {
            TK R2 = 0;
#pragma unroll
            for ( int s = 0; s < S1; ++s )
                if ( s * 32 + lane < cell.nv )
                    R2 = ::max( R2, cell.x[ s ] * cell.x[ s ] + cell.y[ s ] * cell.y[ s ] + cell.z[ s ] * cell.z[ s ] );
#pragma unroll
            for ( int s = 16; s; s >>= 1 ) R2 = ::max( R2, __shfl_xor_sync( FULL, R2, s ) );
            const TK R = sqrt( R2 ) * TK( 1 + 1e-5 );
            int nc2 = 0;
            unsigned long long tried = 0;
            int done2 = 0;                               // ( the cuts of ring 2 that changed the cell: `RingHost::skip_next` )
            auto flush = [&] {                          // ( the candidates held, cut nearest first )
                for ( int b = 0; alive && b < nc2; b += 32 ) {
                    const TR e = b + lane < nc2 ? cand[ b + lane ] : k;
                    const bool has = b + lane < nc2;
                    const TR m = has ? e : k;
                    Plane<TK> P{};
                    if ( has ) { P = bisector<Pb::W>( f, pb.seeds[ m ] ); widen( P, cell.L ); }
                    tried += __popc( __ballot_sync( FULL, has ) );
                    alive = cut_sorted( cell, P, m, has, &done2 );
                }
                nc2 = 0;
                __syncwarp();
            };
            // ( ring 1 in shared memory for the membership test, when it fits )
            const int deg = int( r1 - r0 );
            const bool r1_sh = deg <= RINGS_R1;
            if ( r1_sh )
                for ( int b = lane; b < deg; b += 32 ) ring1[ b ] = rw.col[ r0 + b ];
            __syncwarp();
            for ( SI cb = r0; alive && cb < r1; cb += 32 ) {
              // ( the rows of 32 neighbours at once: their bounds read by the lanes together )
              const SI ql = cb + lane;
              const TR jl = ql < r1 ? rw.col[ ql ] : k;
              const SI s0l = jl != k ? rw.row[ jl ] : 0, s1l = jl != k ? rw.row[ jl + 1 ] : 0;
              const int nj = int( ::min( SI( 32 ), r1 - cb ) );
              for ( int jj = 0; alive && jj < nj; ++jj ) {
                const TR j = __shfl_sync( FULL, jl, jj );
                if ( j == k ) continue;
                const SI s0 = __shfl_sync( FULL, s0l, jj ), s1 = __shfl_sync( FULL, s1l, jj );
                for ( SI base = s0; base < s1; base += 32 ) {
                    const SI q = base + lane;
                    const TR m = q < s1 ? rw.col[ q ] : k;
                    bool keep = m != k && ! ( r1_sh ? in_sorted( ring1, SI( 0 ), SI( deg ), m ) : in_sorted( rw.col, r0, r1, m ) );
                    if ( keep ) {
                        Plane<TK> P = bisector<Pb::W>( f, pb.seeds[ m ] );
                        widen( P, cell.L );
                        const TK d = sqrt( P.dx * P.dx + P.dy * P.dy + P.dz * P.dz );
                        keep = P.off <= d * R + P.tol;
                    }
                    for ( int u = 0; keep && u < nc2; ++u ) {
                        const TR e = cand[ u ];
                        keep = e != m;
                    }
                    const unsigned bal = __ballot_sync( FULL, keep );
                    const int cnt = __popc( bal );
                    if ( nc2 + cnt > RINGS_CAND ) {
                        flush();
                        if ( ! alive ) break;
                    }
                    if ( keep ) cand[ nc2 + __popc( bal & ( ( 1u << lane ) - 1 ) ) ] = m;
                    nc2 += cnt;
                    __syncwarp();
                }
              }
            }
            if ( alive ) flush();
            if ( lane == 0 ) atomicAdd( &rw.rc->nring2, tried );
            if ( lane == 0 && done2 ) atomicAdd( &rw.rc->nr2eff, 1ull );
        }
        if ( cell.state == CUT_OVERFLOW || cell.state == CUT_BROKEN ) { loose(); continue; }
        __syncwarp();                                    // ( the candidates' bytes are the octant volumes' from here )
        finish_regs<Pb,S1>( pb, k, cell, sh, NoProbe3{}, RingPost<TR>{ rw, V, false } );
    }
}

/// THE JUDGEMENT of the zones ( `ZoneCertificate.h`, the CPU's tolerance )
__global__ void __launch_bounds__( BLOCK ) rings_judge3( RingZones z, const double *E, const double *T, unsigned char *bad, RingCounters *rc ) {
    const SI i = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( i >= z.NZ )
        return;
    const int a = int( i % z.G[ 0 ] ), b = int( ( i / z.G[ 0 ] ) % z.G[ 1 ] ), c = int( i / ( SI( z.G[ 0 ] ) * z.G[ 1 ] ) );
    const double za = ( z.line( 0, a + 1 ) - z.line( 0, a ) ) * ( z.line( 1, b + 1 ) - z.line( 1, b ) ) * ( z.line( 2, c + 1 ) - z.line( 2, c ) );
    const bool bd = ! ( fabs( E[ i ] - za ) <= zone_tolerance<3>( T[ i ], za, zone_area_c( true ) ) );
    bad[ i ] = bd;
    if ( bd ) atomicAdd( &rc->nbad, 1ull );
    if ( E[ i ] != 0 ) atomicAdd( &rc->nfull, 1ull );
}

/// the ring cells with a piece in a bad zone, and those written but not proven: `list` ( made again ), `SPAN_KILL`
template<class TR>
__global__ void __launch_bounds__( BLOCK ) rings_touch3( SI n, RingZones z, unsigned *span, const unsigned char *bad, TR *list, RingCounters *rc ) {
    const SI k = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    const unsigned s = k < n ? span[ k ] : SPAN_EMPTY;
    {                                                    // ( the pieces a zone holds, for the trace )
        unsigned long long ne = s < SPAN_NODEP ? ( ( ( s >> 26 ) & 3 ) + 1 ) * ( ( ( s >> 28 ) & 3 ) + 1 ) * ( ( ( s >> 30 ) & 3 ) + 1 ) : 0;
        for ( int o = 16; o; o >>= 1 ) ne += __shfl_xor_sync( FULL, ne, o );
        if ( ( threadIdx.x & 31 ) == 0 && ne ) atomicAdd( &rc->npieces, ne );
    }
    if ( k >= n )
        return;
    bool redo = false;
    if ( s == SPAN_KILL ) {
        redo = true;
        atomicAdd( &rc->nkill, 1ull );
    } else if ( s < SPAN_NODEP && ! ( s & SPAN_EXACT ) ) {
        const SI z0 = SI( s & ( SPAN_EXACT - 1 ) );
        const int kx = ( s >> 26 ) & 3, ky = ( s >> 28 ) & 3, kz = ( s >> 30 ) & 3;
        for ( int c = 0; c <= kz && ! redo; ++c )
            for ( int b = 0; b <= ky && ! redo; ++b )
                for ( int a = 0; a <= kx && ! redo; ++a )
                    redo = bad[ z0 + a + SI( z.G[ 0 ] ) * ( b + SI( z.G[ 1 ] ) * c ) ];
        if ( redo ) {
            span[ k ] = SPAN_KILL;
            atomicAdd( &rc->nredo, 1ull );
        }
    }
    if ( redo )
        list[ atomicAdd( &rc->nlist, 1ull ) ] = TR( k );
}

/// THE COO WITHOUT THE FACETS OF THE CELLS MADE AGAIN ( their writer is `fi`: no groups here ): counted, then compacted in place --
/// the holes below the new size ( into `holes` ) filled by the live entries above it
template<class TR>
__global__ void __launch_bounds__( BLOCK ) rings_count_dead( const TR *fi, const Counters *cnt, unsigned long long cap, const unsigned *span, RingCounters *rc ) {
    const unsigned long long m = gpu2d::coo_size( cnt, cap );
    unsigned long long d = 0;
    for ( unsigned long long e = SI( blockIdx.x ) * blockDim.x + threadIdx.x; e < m; e += SI( gridDim.x ) * blockDim.x )
        d += span[ fi[ e ] ] == SPAN_KILL;
    for ( int o = 16; o; o >>= 1 ) d += __shfl_xor_sync( FULL, d, o );
    if ( ( threadIdx.x & 31 ) == 0 && d ) atomicAdd( &rc->ndead, d );
}
template<class TR>
__global__ void __launch_bounds__( BLOCK ) rings_holes( const TR *fi, const Counters *cnt, unsigned long long cap, const unsigned *span, RingCounters *rc, TR *holes ) {
    const unsigned long long m = gpu2d::coo_size( cnt, cap ), m2 = m - rc->ndead;
    for ( unsigned long long e = SI( blockIdx.x ) * blockDim.x + threadIdx.x; e < m2; e += SI( gridDim.x ) * blockDim.x )
        if ( span[ fi[ e ] ] == SPAN_KILL )
            holes[ atomicAdd( &rc->holes, 1ull ) ] = TR( e );
}
template<class TR>
__global__ void __launch_bounds__( BLOCK ) rings_movers( TR *fi, TR *fj, double *fc, const Counters *cnt, unsigned long long cap, const unsigned *span,
                                                         RingCounters *rc, const TR *holes ) {
    const unsigned long long m = gpu2d::coo_size( cnt, cap ), m2 = m - rc->ndead;
    for ( unsigned long long e = m2 + SI( blockIdx.x ) * blockDim.x + threadIdx.x; e < m; e += SI( gridDim.x ) * blockDim.x )
        if ( span[ fi[ e ] ] != SPAN_KILL ) {
            const TR h = holes[ atomicAdd( &rc->movers, 1ull ) ];
            fi[ h ] = fi[ e ]; fj[ h ] = fj[ e ]; fc[ h ] = fc[ e ];
        }
}
__global__ void rings_set_facets( Counters *cnt, unsigned long long cap, const RingCounters *rc ) {
    if ( cnt->nb_facets <= cap )                         // ( past the capacity the call runs again: left as it is )
        cnt->nb_facets -= rc->ndead;
}

/// THE WALK OF A LIST ( `count` on the card ): the register passes and the global one of `Cell3D.cuh`, `post` after each cell
template<class Pb,int S,class TR,bool DEP>
__global__ void __launch_bounds__( BLOCK ) rings_walk_regs( Pb pb, const TR *list, const unsigned long long *count, TR *ovf, int ovf_counter,
                                                            RingWork<TR> rw ) {
    extern __shared__ __align__( 16 ) unsigned char shared_bytes_[];
    unsigned char *sh = shared_bytes_ + ( threadIdx.x >> 5 ) * ( reg_shared_bytes<TR,S>() + RINGS_SH );
    if constexpr ( DEP )
        reg_cells<Pb,S>( pb, list, *count, ovf, ovf_counter, sh, RingPost<TR>{ rw, reinterpret_cast<double *>( sh + reg_shared_bytes<TR,S>() ), true } );
    else
        reg_cells<Pb,S>( pb, list, *count, ovf, ovf_counter, sh );
}
template<class Pb,class EB,class TR,bool DEP>
__global__ void __launch_bounds__( BLOCK ) rings_walk_mem( Pb pb, const TR *list, unsigned char *slots, int capv, int capc, EB errors, RingWork<TR> rw ) {
    extern __shared__ __align__( 16 ) unsigned char shared_bytes_[];
    double *V = reinterpret_cast<double *>( shared_bytes_ + ( threadIdx.x >> 5 ) * RINGS_SH );
    if constexpr ( DEP )
        third_cells( pb, list, pb.counters->ovf[ 1 ], slots, capv, capc, errors, RingPost<TR>{ rw, V, true } );
    else
        third_cells( pb, list, pb.counters->ovf[ 1 ], slots, capv, capc, errors );
}

// ---- the check ( `Tuning( card_rings = "check" )` ): the rings' cells against the walk's -----------------------------------------------

/// the sum of each row of the COO ( both cells of a facet )
template<class TR>
__global__ void __launch_bounds__( BLOCK ) rings_row_sums( const TR *fi, const TR *fj, const double *fc, const Counters *cnt, unsigned long long cap, double *rs ) {
    const unsigned long long m = gpu2d::coo_size( cnt, cap );
    for ( unsigned long long e = SI( blockIdx.x ) * blockDim.x + threadIdx.x; e < m; e += SI( gridDim.x ) * blockDim.x ) {
        atomicAdd( rs + fi[ e ], fc[ e ] );
        atomicAdd( rs + fj[ e ], fc[ e ] );
    }
}
__device__ __forceinline__ void atomic_max_pos( double *a, double v ) {   // ( v >= 0: the bits order as the values )
    atomicMax( reinterpret_cast<unsigned long long *>( a ), ( unsigned long long ) __double_as_longlong( v ) );
}
/// `out`: max |a - b|, max |ra - rb|, sum |a|, sum |ra|, then ( integers ) the cells off by more than 1e-10 of their measure, by more
/// than 1e-6 of the mean measure `mean`
__global__ void __launch_bounds__( BLOCK ) rings_compare( SI n, const double *a, const double *b, const double *ra, const double *rb, double mean, double *out ) {
    const SI i = SI( blockIdx.x ) * blockDim.x + threadIdx.x;
    if ( i >= n )
        return;
    const double da = fabs( a[ i ] - b[ i ] ), dr = fabs( ra[ i ] - rb[ i ] );
    atomic_max_pos( out, da );
    atomic_max_pos( out + 1, dr );
    atomicAdd( out + 2, fabs( b[ i ] ) );
    atomicAdd( out + 3, fabs( rb[ i ] ) );
    if ( da > 1e-10 * fabs( b[ i ] ) + 1e-300 ) atomicAdd( reinterpret_cast<unsigned long long *>( out + 4 ), 1ull );
    if ( da > 1e-6 * mean ) atomicAdd( reinterpret_cast<unsigned long long *>( out + 5 ), 1ull );
}

// ---- the host side --------------------------------------------------------------------------------------------------------

/// what the solve keeps for the rings ( `Newton2D.cuh`: taken once, when the rings apply to the solve )
template<class TR>
struct RingHost {
    /// THE FLOAT BAND: a sweep of the float kernel judges its zones at `FBAND` times the float's epsilon on each piece's volume
    /// ( `RingFuse::end`, summed in squares with the double tolerance of `rings_put` ); the double sweeps keep the double judgement.
    /// Measured ( notes 03/12 §8.1, slab 1e5 mixed, against the float walk ): 0.1 lets no cell more than 1e-6 of the mean mass off
    /// through; 0.3 and 1 let cells 4e-5 off through; the double tolerance alone refuses ~20 % of the zones at 1e6 ( a fallback to
    /// the walk at every float sweep )
    static constexpr double FBAND = 0.1;

    int           mode = 0;                              ///< `Tuning.card_rings` ( option `O_RINGS` ): 0 off, 1 on, 2 on and checked against the walk
    bool          keep = false;                          ///< `card_rings = "always"` ( option 3 ): never cut off
    bool          cut = false;                           ///< the rest of the solve walks ( `cut_off` )
    bool          trace = false;                         ///< `SDOT_CARD_RINGS_TRACE` ( measures only ): a line per diagram
    double        fband = FBAND;
    static constexpr double per_zone = 512;              ///< cells per zone
    int           r2auto = 0;                            ///< `Tuning.card_rings_r2auto` ( option `O_RINGS_R2AUTO` ): ring 2 left out of a sweep when the last one says it would change little
    bool          skip_next = false;
    RingWork<TR>  rw;
    SI            n = 0, nz_cap = 0;
    double        blo[ 3 ], bhi[ 3 ];
    bool          have_hist = false;
    RingCounters  last{};
    double       *chk = nullptr;                         ///< the check: 4 n doubles and 4 more
    // ( totals over the solve, printed at the end )
    long long     nb_ring = 0, nb_fallback = 0, tot_redo = 0, tot_list = 0, tot_bad = 0;
    double        tot_ms = 0;

    /// `mode_` and `r2auto_` from the call's options ( `Newton2D.cuh` ); `false`: the pool said no
    bool prepare( auto &allocator, SI n_, const double *lo, const double *hi, int mode_, int r2auto_ ) {
        keep = mode_ == 3;
        mode = keep ? 1 : mode_;
        r2auto = r2auto_;
        const char *t = std::getenv( "SDOT_CARD_RINGS_TRACE" );
        trace = t && *t != '0';
        n = n_;
        for ( int d = 0; d < 3; ++d ) { blo[ d ] = lo[ d ]; bhi[ d ] = hi[ d ]; }
        nz_cap = std::max<SI>( 64, SI( 4.0 * double( n ) / per_zone ) + 64 );
        rw.span = static_cast<unsigned *>( take( allocator, SI( sizeof( unsigned ) ) * std::max<SI>( n, 1 ) ) );
        rw.E = static_cast<double *>( take( allocator, SI( 16 ) * nz_cap ) );
        rw.T = rw.E + nz_cap;
        rw.bad = static_cast<unsigned char *>( take( allocator, nz_cap ) );
        rw.rc = static_cast<RingCounters *>( take( allocator, SI( sizeof( RingCounters ) ) ) );
        if ( mode == 2 ) chk = static_cast<double *>( take( allocator, SI( 8 ) * ( 4 * n + 8 ) ) );
        return rw.span && rw.E && rw.bad && rw.rc && ( mode != 2 || chk );
    }

    /// THE CUT-OFF ( page 11, 2026-12-04; its numbers measured 2026-12-05 ): once `CUT_AFTER` sweeps went by the rings, more than
    /// `CUT_SHARE` of them fallen back to the walk means the rings cost more than they save on this solve ( a fallback is a ring pass
    /// plus the whole walk ): the walk for the rest of the solve. Not in the check ( 2 ) nor with `"always"`. The rule of page 11
    /// ( half, after 3 ) cut every solve whose first steps are large -- the first sweeps fall back, the later ones hold: lmo 1e5,
    /// t_diag slab 0.96 -> 1.68 s mixed, 1.82 -> 3.31 s fp64, blobs3 fp64 0.99 -> 1.22 s; only spike3 mixed gained ( 24.5 -> 14.1 s,
    /// 47 fallbacks in 52 sweeps ). With 3 / 4 after 8, only spike3 mixed is cut ( slab 6 / 13, blobs3 3 / 9, spike3 fp64 16 / 41 )
    static constexpr int CUT_AFTER = 8;
    static constexpr double CUT_SHARE = 0.75;
    bool active() {
        if ( mode == 1 && ! keep && ! cut && nb_ring >= CUT_AFTER && double( nb_fallback ) > CUT_SHARE * double( nb_ring ) )
            cut = true;
        return mode > 0 && ! cut;
    }

    /// the grid of this sweep: ~`per_zone` cells a zone, each side at least half the largest extent of the last sweep ( + 25 % )
    void choose_grid() {
        RingZones &z = rw.z;
        double L[ 3 ], need[ 3 ] = { 0, 0, 0 }, vol = 1;
        for ( int d = 0; d < 3; ++d ) { z.lo[ d ] = blo[ d ]; z.hi[ d ] = bhi[ d ]; L[ d ] = bhi[ d ] - blo[ d ]; vol *= L[ d ]; }
        if ( have_hist )
            for ( int d = 0; d < 3; ++d )
                for ( int b = 0; b < RINGS_HB; ++b )
                    if ( last.hist[ d ][ b ] ) { need[ d ] = 0.5 * 1.25 * L[ d ] * std::exp2( -0.5 * b ); break; }
        const double s0 = std::cbrt( vol * per_zone / double( n ) );
        double s[ 3 ];
        bool fixed[ 3 ];
        int nfree = 0;
        double fixed_prod = 1;
        for ( int d = 0; d < 3; ++d ) { fixed[ d ] = need[ d ] > s0; s[ d ] = fixed[ d ] ? need[ d ] : s0; if ( fixed[ d ] ) fixed_prod *= s[ d ]; else ++nfree; }
        if ( nfree && nfree < 3 ) {                      // ( the other axes finer: still ~`per_zone` cells a zone )
            const double f = std::pow( s0 * s0 * s0 / fixed_prod, 1.0 / nfree );
            for ( int d = 0; d < 3; ++d ) if ( ! fixed[ d ] ) s[ d ] = std::max( f, need[ d ] );
        }
        SI NZ = 1;
        for ( int d = 0; d < 3; ++d ) {
            z.G[ d ] = int( std::max( 1.0, std::min( 1e6, std::floor( L[ d ] / s[ d ] ) ) ) );
            z.h[ d ] = L[ d ] / z.G[ d ];
            NZ *= z.G[ d ];
        }
        while ( NZ > nz_cap || NZ >= SI( SPAN_EXACT ) ) {  // ( never past what was taken )
            int d = 0;
            for ( int e = 1; e < 3; ++e ) if ( z.G[ e ] > z.G[ d ] ) d = e;
            z.G[ d ] = std::max( 1, z.G[ d ] / 2 );
            z.h[ d ] = L[ d ] / z.G[ d ];
            NZ = SI( z.G[ 0 ] ) * z.G[ 1 ] * z.G[ 2 ];
        }
        z.NZ = NZ;
        z.hs = std::cbrt( vol / double( n ) );
        z.size = L[ 0 ] + L[ 1 ] + L[ 2 ];
    }
};

/// THE DIAGRAM BY THE RINGS on `card` ( its `pb` set as for `run` ): the ring pass, the walk of what it could not do, the zones, the
/// cells of the bad ones walked again. `row`, `col`: the CSR of the accepted diagram. Falls back on `card.run` past a quarter of the
/// cells to make again.
template<class C,class EB>
void run_rings( C &card, const CudaQueue &queue, const EB &errors, RingHost<typename C::TR> &rh, const SI *row, const typename C::TR *col ) {
    using Pb = typename C::Pb;
    using TR = typename C::TR;
    const SI n = SI( card.pb.n );
    auto now = [] { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); };
    const double t0 = rh.trace ? now() : 0.0;
    zero_fill( queue, card.counters, SI( sizeof( Counters ) ) );
    if ( n == 0 )
        return;
    rh.choose_grid();
    RingWork<TR> rw = rh.rw;
    rw.skip2 = rh.skip_next;
    rw.fband = sizeof( typename C::TK ) == 4 ? rh.fband * 1.1920929e-7 : 0.0;
    rw.row = row;
    rw.col = col;
    const SI NZ = rw.z.NZ;
    zero_fill( queue, rw.E, SI( 8 ) * NZ );
    zero_fill( queue, rw.T, SI( 8 ) * NZ );
    zero_fill( queue, rw.rc, SI( sizeof( RingCounters ) ) );
    TR *list1 = card.lists, *list2 = card.lists + n;
    constexpr int W1 = ( reg_shared_bytes<TR,S1>() + RINGS_SH ) * ( BLOCK / 32 ), W2 = ( reg_shared_bytes<TR,S2>() + RINGS_SH ) * ( BLOCK / 32 );
    constexpr int WM = RINGS_SH * ( BLOCK / 32 );
    // the walk of `list` ( count on the card ), into the slots and lists of the card: `DEP` adds the pieces of the cells
    auto walk = [&]<bool DEP>( const TR *list, const unsigned long long *count ) {
        zero_fill( queue, card.counters->ovf, SI( sizeof( card.counters->ovf ) ) );
        static const int g1 = resident_grid( &rings_walk_regs<Pb,S1,TR,DEP>, BLOCK, W1 );
        static const int g2 = resident_grid( &rings_walk_regs<Pb,S2,TR,DEP>, BLOCK, W2 );
        launch_kernel( queue, &rings_walk_regs<Pb,S1,TR,DEP>, g1, BLOCK, W1, card.pb, list, count, list1, 0, rw );
        launch_kernel( queue, &rings_walk_regs<Pb,S2,TR,DEP>, g2, BLOCK, W2, card.pb, ( const TR * ) list1, ( const unsigned long long * ) &card.counters->ovf[ 0 ],
                       list2, 1, rw );
        launch_kernel( queue, &rings_walk_mem<Pb,EB,TR,DEP>, card.slots.warps * 32 / BLOCK, BLOCK, WM, card.pb, ( const TR * ) list2, card.slots.ptr,
                       card.slots.capv, card.slots.capc, errors, rw );
    };
    cudaEvent_t ev[ 5 ] = {};
    if ( rh.trace ) { for ( auto &e : ev ) cudaEventCreate( &e ); cudaEventRecord( ev[ 0 ], queue.stream ); }

    // 1. THE RING PASS, its leftovers in `list2` ( `nlist` )
    launch_kernel( queue, &rings_pass3<Pb>, int( ( n + BLOCK / 32 - 1 ) / ( BLOCK / 32 ) ), BLOCK, W1, card.pb, rw, list2 );
    if ( rh.trace ) cudaEventRecord( ev[ 1 ], queue.stream );
    // 2. the leftovers walked, their pieces added ( the first walk pass reads `list2` before the second one writes it )
    walk.template operator()<true>( ( const TR * ) list2, ( const unsigned long long * ) &rw.rc->nlist );
    if ( rh.trace ) cudaEventRecord( ev[ 2 ], queue.stream );
    // 3. the zones judged, the cells to make again into `list2`, the dead facets counted; one read back
    cudaMemcpyAsync( &rw.rc->nloose, &rw.rc->nlist, sizeof( unsigned long long ), cudaMemcpyDeviceToDevice, queue.stream );
    zero_fill( queue, &rw.rc->nlist, SI( sizeof( unsigned long long ) ) );
    launch_kernel( queue, &rings_judge3, blocks_for( NZ ), BLOCK, 0, rw.z, ( const double * ) rw.E, ( const double * ) rw.T, rw.bad, rw.rc );
    launch_kernel( queue, &rings_touch3<TR>, blocks_for( n ), BLOCK, 0, n, rw.z, rw.span, ( const unsigned char * ) rw.bad, list2, rw.rc );
    static const int gc = resident_grid( &rings_count_dead<TR>, BLOCK );
    launch_kernel( queue, &rings_count_dead<TR>, gc, BLOCK, 0, ( const TR * ) card.pb.fi, ( const Counters * ) card.counters, ( unsigned long long ) card.pb.fcap,
                   ( const unsigned * ) rw.span, rw.rc );
    RingCounters h;
    read_back( queue, &h, ( const RingCounters * ) rw.rc, 1 );
    if ( rh.trace ) cudaEventRecord( ev[ 3 ], queue.stream );
    rh.last = h;
    rh.have_hist = true;
    // RING 2 LEFT OUT ( `r2auto` ): the cells that ring 2 changed are those it would leave wrong, each costing a zone made again by the
    // walk ( a zone ~ 1.7 n / NZ ring cells, ring 2 ~ 0.4 n of them, measured 03/12 ): left out of the next sweep while that is under a
    // quarter of the zones, and while the zones it leaves bad stay so few
    if ( rh.r2auto )
        rh.skip_next = rw.skip2 ? SI( h.nbad ) * 4 <= NZ : SI( h.nr2eff ) * 4 <= NZ;
    ++rh.nb_ring;
    rh.tot_redo += SI( h.nlist );
    rh.tot_bad += SI( h.nbad );
    bool fell = false;
    if ( h.nlist > 0 ) {
        if ( SI( h.nlist ) > n / 4 || SI( h.ndead ) > n ) {   // ( too much to make again: the walk, all of it )
            fell = true;
            ++rh.nb_fallback;
            card.run( queue, errors );
        } else {
            // 4. the COO without the facets of the cells made again ( holes listed in `list1` ), then their walk
            launch_kernel( queue, &rings_holes<TR>, gc, BLOCK, 0, ( const TR * ) card.pb.fi, ( const Counters * ) card.counters, ( unsigned long long ) card.pb.fcap,
                           ( const unsigned * ) rw.span, rw.rc, list1 );
            launch_kernel( queue, &rings_movers<TR>, gc, BLOCK, 0, card.pb.fi, card.pb.fj, card.pb.fc, ( const Counters * ) card.counters, ( unsigned long long ) card.pb.fcap,
                           ( const unsigned * ) rw.span, rw.rc, ( const TR * ) list1 );
            launch_kernel( queue, &rings_set_facets, 1, 1, 0, card.counters, ( unsigned long long ) card.pb.fcap, ( const RingCounters * ) rw.rc );
            walk.template operator()<false>( ( const TR * ) list2, ( const unsigned long long * ) &rw.rc->nlist );
        }
    }
    if ( rh.trace ) {
        cudaEventRecord( ev[ 4 ], queue.stream );
        cudaEventSynchronize( ev[ 4 ] );
        float ms[ 4 ];
        for ( int p = 0; p < 4; ++p ) cudaEventElapsedTime( ms + p, ev[ p ], ev[ p + 1 ] );
        for ( auto &e : ev ) cudaEventDestroy( e );
        const double tt = 1e3 * ( now() - t0 );
        rh.tot_ms += tt;
        std::printf( "RINGS3 tk %s n %lld G %d %d %d NZ %lld pz %.0f r2 %d eff %llu | loose %llu | bad %llu redo %llu kill %llu ndead %llu ring2 %.1f | fallback %d | ms ring %.3f loose %.3f judge %.3f redo %.3f total %.3f\n",
                     sizeof( typename C::TK ) == 4 ? "float" : "double", ( long long ) n, rw.z.G[ 0 ], rw.z.G[ 1 ], rw.z.G[ 2 ], ( long long ) NZ, h.nfull ? double( h.npieces ) / double( h.nfull ) : 0.0, int( ! rw.skip2 ), h.nr2eff,
                     h.nloose, h.nbad, h.nredo, h.nkill, h.ndead, double( h.nring2 ) / double( n ), int( fell ),
                     ms[ 0 ], ms[ 1 ], ms[ 2 ], ms[ 3 ], tt );
        std::fflush( stdout );
    }
}

} // namespace sdot::gpu3d
