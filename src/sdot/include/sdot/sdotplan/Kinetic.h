#pragma once

// =====================================================================================
// EXPERIMENT ( `SDOT_KINETIC=1`, off by default ): THE SWEEPS OF A SOLVE IN DIMENSION D >= 3 FROM THE TOPOLOGY OF THE PREVIOUS DIAGRAM.
//
// A cell keeps its topology ( `LocalN`: the cuts and the neighbours of its vertices ). At the next weights the vertices are solved from
// the new planes, and each edge must still go strictly inside the cut it leaves: then this is the polytope of these planes. A cell
// that fails -- or has no topology -- is made by the usual walk, which is exact.
//
// NOT A PROOF ( D >= 4 only: 2D and 3D have their zones, `Rings2D.h`, `Rings3D.h` ). A cell cut by fewer planes contains the true one, and
// facets equal from both sides say that the number of cells over a point is constant, NOT that it is 1: two interleaved families of
// seeds, each cut by its own family only, pass the test. The volumes are summed nowhere here. Only facets are compared: those of the
// walked cells, by the generators of their vertices; a kept cell with a facet that differs is walked too, and so on.
// =====================================================================================

#include <loom/support/kernels/CpuQueue.h>
#include "../cell/LocalN.h"
#include "Images.h"
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sdot {
namespace sdotplan {

template<int D,bool PER>
struct Kinetic {
    Images<D,PER> img;                                   ///< ( a neighbour is an image `j + n t`, kept as it is )
    struct Topo { std::vector<int> cid; std::vector<std::uint16_t> ix; int nv = 0; };   ///< `ix`: the `D nv` cuts, then the `D nv` neighbours
    std::vector<Topo> topo;
    std::vector<std::atomic<char>> state;                ///< 0: kept, 1: walked, 2: to be walked again
    std::vector<std::atomic<char>> loose;                ///< a facet differs from the other side: cannot be kept
    static constexpr int WALL = -1000;
    std::vector<int> wall_ids;                           ///< the walls of the domain, identifiers and planes
    std::vector<double> wall_planes;
    std::atomic<long long> bytes{ 0 };
    static constexpr long long MAX_BYTES = 4ll << 30;    ///< ( a cell that does not fit is always walked )
    bool ready = false;
    long long nb_walked = 0, nb_again = 0;

    static std::uint64_t mix( std::uint64_t x ) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27; x *= 0x94d049bb133111ebull; return x ^ ( x >> 31 ); }
    static std::uint64_t gen( int id ) { return mix( std::uint64_t( std::uint32_t( id ) ) + 0x9e3779b97f4a7c15ull ); }

    /// the walls of the loaded domain `c` ( they may share their identifier: a kept cut of wall `s` is named `WALL - s` )
    template<class Local>
    bool set_walls( const Local &c, int n ) {
        if ( c.unbounded ) return false;
        std::vector<int> ids;
        std::vector<double> pl;
        for ( int k = 0; k < c.nc; ++k ) {
            double dir[ D ], off;
            if ( c.cid[ k ] >= 0 || ! c.plane_of_cut( k, dir, off ) ) return false;
            ids.push_back( c.cid[ k ] );
            double nn = 0; for ( int d = 0; d < D; ++d ) nn += dir[ d ] * dir[ d ];
            nn = 1 / std::sqrt( nn );
            for ( int d = 0; d < D; ++d ) pl.push_back( dir[ d ] * nn );
            pl.push_back( off * nn );
        }
        if ( ids != wall_ids || pl != wall_planes || int( topo.size() ) != n ) {
            wall_ids = ids; wall_planes = pl;
            topo.assign( n, {} );
            state = std::vector<std::atomic<char>>( n );
            loose = std::vector<std::atomic<char>>( n );
            bytes = 0;
            ready = false;
        }
        return true;
    }

    template<class Local>
    void store( const Local &c, SI k ) {
        Topo &T = topo[ k ];
        T.nv = 0;
        loose[ k ].store( 0, std::memory_order_relaxed );
        T.cid.assign( c.cid, c.cid + ( c.nv ? c.nc : 0 ) );      // ( kept even when the topology is not: its neighbours must know )
        if ( c.unbounded || c.nv < D + 1 || c.nv > 65535 || c.nc > 65535 ) return;
        const size_t need = size_t( 2 * D ) * c.nv;
        if ( need > T.ix.capacity() ) {
            const long long add = 2ll * ( long long )( need - T.ix.capacity() );
            if ( bytes.fetch_add( add ) + add > MAX_BYTES ) { bytes -= add; return; }
        }
        T.ix.resize( need );
        T.nv = c.nv;
        for ( int q = 0; q < c.nc; ++q ) if ( T.cid[ q ] < 0 ) {    // which wall ? by its plane
            double dir[ D ], of, nn = 0;
            int s = -1, nb = 0;
            if ( c.plane_of_cut( q, dir, of ) ) {
                double ext = 0;
                for ( int d = 0; d < D; ++d ) nn += dir[ d ] * dir[ d ];
                nn = 1 / std::sqrt( nn );
                for ( double v : wall_planes ) ext = std::fmax( ext, std::fabs( v ) );
                for ( int w = 0; w < int( wall_ids.size() ); ++w ) {
                    const double *p = &wall_planes[ size_t( w ) * ( D + 1 ) ];
                    double e = std::fabs( of * nn - p[ D ] ) / ext;
                    for ( int d = 0; d < D; ++d ) e = std::fmax( e, std::fabs( dir[ d ] * nn - p[ d ] ) );
                    if ( wall_ids[ w ] == T.cid[ q ] && e < 1e-6 ) { s = w; ++nb; }
                }
            }
            if ( nb != 1 ) { T.nv = 0; return; }
            T.cid[ q ] = WALL - s;
        }
        std::uint16_t *p = T.ix.data();
        for ( int d = 0; d < D; ++d, p += c.nv ) for ( int v = 0; v < c.nv; ++v ) p[ v ] = std::uint16_t( c.vk[ d ][ v ] );
        for ( int d = 0; d < D; ++d, p += c.nv ) for ( int v = 0; v < c.nv; ++v ) p[ v ] = std::uint16_t( c.vn[ d ][ v ] );
    }

    /// the cell `k` in `c`, with the topology kept; `false`: it has changed ( or `c` is too small )
    template<class Local>
    bool solve( Local &c, SI k, const auto &pd ) const {
        const Topo &T = topo[ k ];
        const int nv = T.nv, nc = int( T.cid.size() );
        if ( nv < D + 1 || nv > c.cap || nc > c.cap ) return false;
        double x0[ D ];
        { const auto p = pd.point( k ); for ( int d = 0; d < D; ++d ) x0[ d ] = double( p[ d ] ); }
        const double w0 = double( pd.weight( k ) );
        double *const *a = c.pd, *o = c.po;              // unit planes, relative to the seed
        for ( int q = 0; q < nc; ++q ) {
            const int j = T.cid[ q ];
            if ( j >= 0 ) {
                const auto p = pd.point( j );
                double d2 = 0;
                for ( int d = 0; d < D; ++d ) { const double e = double( p[ d ] ) - x0[ d ]; a[ d ][ q ] = e; d2 += e * e; }
                const double r = 1 / std::sqrt( d2 );
                if ( ! ( d2 > 0 ) ) return false;
                for ( int d = 0; d < D; ++d ) a[ d ][ q ] *= r;
                o[ q ] = ( d2 + ( w0 - double( pd.weight( j ) ) ) ) * r / 2;
            } else {
                const int s = WALL - j;
                const double *p = &wall_planes[ size_t( s ) * ( D + 1 ) ];
                double t = p[ D ];
                for ( int d = 0; d < D; ++d ) { a[ d ][ q ] = p[ d ]; t -= p[ d ] * x0[ d ]; }
                o[ q ] = t;
            }
        }
        { const std::uint16_t *p = T.ix.data();
          for ( int d = 0; d < D; ++d, p += nv ) for ( int v = 0; v < nv; ++v ) c.vk[ d ][ v ] = p[ v ];
          for ( int d = 0; d < D; ++d, p += nv ) for ( int v = 0; v < nv; ++v ) c.vn[ d ][ v ] = p[ v ]; }
        int bad = 0;
        double reach = 0;
        if constexpr ( D == 3 ) {
            double *__restrict x = c.v[ 0 ], *__restrict y = c.v[ 1 ], *__restrict z = c.v[ 2 ];
            const double *A = a[ 0 ], *B = a[ 1 ], *C = a[ 2 ];
            const int *k0 = c.vk[ 0 ], *k1 = c.vk[ 1 ], *k2 = c.vk[ 2 ];
            #pragma GCC ivdep
            for ( int v = 0; v < nv; ++v ) {
                const int p = k0[ v ], q = k1[ v ], s = k2[ v ];
                const double a0 = A[ p ], b0 = B[ p ], d0 = C[ p ], a1 = A[ q ], b1 = B[ q ], d1 = C[ q ], a2 = A[ s ], b2 = B[ s ], d2 = C[ s ];
                const double o0 = o[ p ], o1 = o[ q ], o2 = o[ s ];
                const double c0 = b1 * d2 - d1 * b2, c1 = d1 * a2 - a1 * d2, c2 = a1 * b2 - b1 * a2;
                const double e0 = b2 * d0 - d2 * b0, e1 = d2 * a0 - a2 * d0, e2 = a2 * b0 - b2 * a0;
                const double f0 = b0 * d1 - d0 * b1, f1 = d0 * a1 - a0 * d1, f2 = a0 * b1 - b0 * a1;
                const double det = a0 * c0 + b0 * c1 + d0 * c2, id = 1 / det;
                bad += ! ( std::fabs( det ) > 1e-7 );
                x[ v ] = ( o0 * c0 + o1 * e0 + o2 * f0 ) * id; y[ v ] = ( o0 * c1 + o1 * e1 + o2 * f1 ) * id; z[ v ] = ( o0 * c2 + o1 * e2 + o2 * f2 ) * id;
            }
        } else {
            for ( int v = 0; v < nv; ++v ) {             // ( Gauss, partial pivoting )
                double M[ D ][ D + 1 ], det = 1;
                for ( int r = 0; r < D; ++r ) { const int q = c.vk[ r ][ v ]; for ( int d = 0; d < D; ++d ) M[ r ][ d ] = a[ d ][ q ]; M[ r ][ D ] = o[ q ]; }
                for ( int r = 0; r < D; ++r ) {
                    int b = r;
                    for ( int s = r + 1; s < D; ++s ) if ( std::fabs( M[ s ][ r ] ) > std::fabs( M[ b ][ r ] ) ) b = s;
                    if ( b != r ) for ( int d = 0; d <= D; ++d ) { const double t = M[ r ][ d ]; M[ r ][ d ] = M[ b ][ d ]; M[ b ][ d ] = t; }
                    det *= M[ r ][ r ];
                    if ( ! ( std::fabs( det ) > 1e-9 ) ) return false;
                    const double ip = 1 / M[ r ][ r ];
                    for ( int s = r + 1; s < D; ++s ) { const double t = M[ s ][ r ] * ip; for ( int d = r; d <= D; ++d ) M[ s ][ d ] -= t * M[ r ][ d ]; }
                }
                for ( int r = D - 1; r >= 0; --r ) {
                    double t = M[ r ][ D ];
                    for ( int d = r + 1; d < D; ++d ) t -= M[ r ][ d ] * c.v[ d ][ v ];
                    c.v[ r ][ v ] = t / M[ r ][ r ];
                }
            }
        }
        if ( bad ) return false;
        for ( int d = 0; d < D; ++d ) for ( int v = 0; v < nv; ++v ) { const double t = std::fabs( c.v[ d ][ v ] ); reach = t > reach ? t : reach; }
        const double tol = 1e-11 * reach;
        for ( int r = 0; r < D; ++r ) {
            const int *kk = c.vk[ r ], *uu = c.vn[ r ];
            #pragma GCC ivdep
            for ( int v = 0; v < nv; ++v ) {
                const int q = kk[ v ], u = uu[ v ];
                double t = - o[ q ];
                for ( int d = 0; d < D; ++d ) t += a[ d ][ q ] * c.v[ d ][ u ];
                bad += ! ( t < - tol );
            }
        }
        if ( bad ) return false;
        for ( int d = 0; d < D; ++d ) for ( int v = 0; v < nv; ++v ) c.v[ d ][ v ] += x0[ d ];
        for ( int q = 0; q < nc; ++q ) c.cid[ q ] = T.cid[ q ] >= 0 ? T.cid[ q ] : wall_ids[ WALL - T.cid[ q ] ];
        c.nv = nv; c.nc = nc; c.unbounded = false; c.has_planes = false;
        return true;
    }

    template<class Local>
    bool keeps( Local &c, SI k, const auto &pd ) const { return ! loose[ k ].load( std::memory_order_relaxed ) && solve( c, k, pd ); }

    void check_fit( int k ) {
        const Topo &T = topo[ k ];
        for ( int id : T.cid )
            if ( id >= 0 && ! same( k, id ) ) {
                loose[ k ].store( 1, std::memory_order_relaxed );
                loose[ img.seed_of( id ) ].store( 1, std::memory_order_relaxed );
            }
    }

    /// is the facet of `i` with `id` the same from the other side ? ( `sees`: does `j`, whose name for `i` mirrors `id`, have it at all )
    bool same( int i, int id ) const {
        const int me = img.back( i, id );
        if ( me < 0 ) return false;
        return facet_hash_with( i, id, PER ? img.image_of( me ) : 0 ) == facet_hash_with( img.seed_of( id ), me, 0 );
    }
    bool sees( int j, int i, int id ) const { const int me = img.back( i, id ); return me < 0 || facet_hash_with( j, me, 0 ) != 0; }

    /// the facet of `i` on cut `q`, by the generators of its vertices as they are seen through the image `g` ( 0: no vertex )
    std::uint64_t facet_hash( int i, int q, int g ) const {
        const Topo &T = topo[ i ];
        std::uint64_t h = 0;
        for ( int r = 0; r < D; ++r ) for ( int v = 0; v < T.nv; ++v ) {
            if ( T.ix[ size_t( r ) * T.nv + v ] != q ) continue;
            std::uint64_t s = 0;
            for ( int t = 0; t < D; ++t ) if ( t != r ) {
                int id = T.cid[ T.ix[ size_t( t ) * T.nv + v ] ];
                if constexpr ( PER ) id = id < 0 ? WALL : img.through( g, id );   // ( the group may exchange walls )
                s += gen( id );
            }
            h += mix( s ) | 1;
        }
        return h;
    }
    std::uint64_t facet_hash_with( int i, int j, int g ) const {
        const Topo &T = topo[ i ];
        for ( size_t q = 0; q < T.cid.size(); ++q ) if ( T.cid[ q ] == j ) return facet_hash( i, int( q ), g );
        return 0;
    }
};

} // namespace sdotplan
} // namespace sdot
