#pragma once

#include "ParFor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace sdot {
namespace groups {

/// A K-D TREE of points of dimension `D`, for the separation of scales of a cloud ( `SeparatedNodes` ): the points copied in the
/// order of the tree ( a SLOT per point, `pts[ s ].id` its index in the cloud ), split at the median of the widest coordinate
/// of each node until `LEAF` points. Implicit: the children of node `i` are `2 i + 1` and `2 i + 2`, every node has the box of its
/// points.
///
/// THE DISTANCES are `sqrt( dist2 )`, with the squares accumulated one coordinate after the other, with a fused multiply-add when
/// `FUSED` ( what scipy's `cKDTree` does on the machine: `groups._dist_fused` ), so that the joins are those of the reference path
/// to the bit. Every comparison of the separation of scales reads these values.
template<int D,bool FUSED>
class KdTree {
public:
    static constexpr int LEAF = 8;
    struct Pt   { double x[ D ]; std::int32_t id; };
    struct Node { double lo[ D ], hi[ D ]; std::int32_t begin, end; };

    /// `v` as it is rounded: an empty register barrier, so that no fused multiply-add takes in the product that made it
    static void keep_rounded( double &v ) {
#if defined( __GNUC__ ) && ( defined( __x86_64__ ) || defined( __i386__ ) )
        __asm__( "" : "+x"( v ) );
#elif defined( __GNUC__ ) && defined( __aarch64__ )
        __asm__( "" : "+w"( v ) );
#else
        ( void )v;
#endif
    }

    static double dist2( const double *a, const double *b ) {
        double s = 0;
        for ( int c = 0; c < D; ++c ) {
            const double t = a[ c ] - b[ c ];
            if constexpr ( FUSED ) {
                s = c ? std::fma( t, t, s ) : t * t;
            } else {
                double p = t * t;
                keep_rounded( p );                              // ( GCC contracts across statements under -march=native )
                s = s + p;
            }
        }
        return s;
    }

    /// a lower bound of `dist2( x, q )` for the points `q` of node `n`
    double box2( const double *x, std::int32_t n ) const {
        const Node &nd = nodes[ n ];
        double s = 0;
        for ( int c = 0; c < D; ++c ) {
            const double t = std::max( { nd.lo[ c ] - x[ c ], x[ c ] - nd.hi[ c ], 0.0 } );
            const double p = t * t;
            s = s + p;
        }
        return s;
    }

    bool leaf( std::int32_t n ) const { return nodes[ n ].end - nodes[ n ].begin <= LEAF; }

    /// the tree of the points `coord( ids[ t ], c )`, `t < n` ( `coord( t, c )` when `ids` is null )
    template<class Coord>
    KdTree( const CpuQueue &queue, SI n, const Coord &coord, const std::int32_t *ids = nullptr ) {
        pts.resize( n );
        par_for( queue, n, [&]( SI t ) {
            const std::int32_t i = ids ? ids[ t ] : std::int32_t( t );
            for ( int c = 0; c < D; ++c )
                pts[ t ].x[ c ] = coord( i, c );
            pts[ t ].id = i;
        }, 1 << 14 );
        nodes.resize( 1 );
        nodes[ 0 ].begin = 0;
        nodes[ 0 ].end = std::int32_t( n );
        std::vector<std::int32_t> cur{ 0 }, nxt, small;
        std::vector<Pt> buf;                                    // ( the large nodes: split by all the threads, through `buf` )
        while ( ! cur.empty() ) {
            levels.push_back( cur );
            small.clear();
            for ( std::int32_t i : cur ) {               // ( fewer nodes than threads: the large ones by all the threads )
                if ( nodes[ i ].end - nodes[ i ].begin >= BIG && SI( cur.size() ) < queue.nb_workers() ) {
                    if ( buf.empty() )
                        buf.resize( n );
                    split_big( queue, i, buf );
                } else
                    small.push_back( i );
            }
            par_for( queue, SI( small.size() ), [&]( SI j ) { split( small[ j ] ); }, 1 );
            nxt.clear();
            for ( std::int32_t i : cur )
                if ( ! leaf( i ) )
                    nxt.insert( nxt.end(), { 2 * i + 1, 2 * i + 2 } );
            if ( ! nxt.empty() && SI( nodes.size() ) <= nxt.back() )
                nodes.resize( nxt.back() + 1, Node{ {}, {}, 0, 0 } );
            for ( std::int32_t i : cur ) {
                if ( leaf( i ) )
                    continue;
                const std::int32_t b = nodes[ i ].begin, e = nodes[ i ].end, m = b + ( e - b ) / 2;
                nodes[ 2 * i + 1 ].begin = b; nodes[ 2 * i + 1 ].end = m;
                nodes[ 2 * i + 2 ].begin = m; nodes[ 2 * i + 2 ].end = e;
            }
            std::swap( cur, nxt );
        }
    }

    /// the `K` nearest other points of slot `s` ( `K <= size - 1` ), by increasing `dist2`
    void knn( SI s, int K, double *d2, std::int32_t *nb ) const {
        const double *x = pts[ s ].x;
        int cnt = 0;
        Entry st[ 128 ];
        int top = 0;
        st[ top++ ] = { 0, 0.0 };
        while ( top ) {
            const Entry e = st[ --top ];
            if ( cnt == K && e.b > d2[ K - 1 ] * ( 1 + 1e-12 ) )   // ( the box bound is not fused: a margin for the last bits )
                continue;
            if ( leaf( e.n ) ) {
                for ( std::int32_t t = nodes[ e.n ].begin; t < nodes[ e.n ].end; ++t ) {
                    if ( t == s )
                        continue;
                    const double v = dist2( x, pts[ t ].x );
                    if ( cnt == K && v >= d2[ K - 1 ] )
                        continue;
                    int j = cnt < K ? cnt++ : K - 1;
                    for ( ; j > 0 && d2[ j - 1 ] > v; --j ) {
                        d2[ j ] = d2[ j - 1 ];
                        nb[ j ] = nb[ j - 1 ];
                    }
                    d2[ j ] = v;
                    nb[ j ] = t;
                }
                continue;
            }
            push_children( st, top, x, e.n, cnt == K ? d2[ K - 1 ] * ( 1 + 1e-12 ) : INF );
        }
    }

    /// the nearest point to `x` whose label `lab[ slot ]` is not `own`, if closer than `( bd2, bid )` ( `dist2`, then `id` ):
    /// updates `bd2`, `bid` ( its id ) and `bslot`. `nlab[ node ]`: the label of all the points of a node, or -1
    void nearest_other( const double *x, std::int32_t own, const std::int32_t *lab, const std::int32_t *nlab, double &bd2,
                        std::int32_t &bid, std::int32_t &bslot ) const {
        Entry st[ 128 ];
        int top = 0;
        if ( nlab[ 0 ] == own )
            return;
        st[ top++ ] = { 0, box2( x, 0 ) };
        while ( top ) {
            const Entry e = st[ --top ];
            if ( e.b > bd2 * ( 1 + 1e-12 ) )                    // ( the box bound is not fused: a margin for the last bits )
                continue;
            if ( leaf( e.n ) ) {
                for ( std::int32_t t = nodes[ e.n ].begin; t < nodes[ e.n ].end; ++t ) {
                    if ( lab[ t ] == own )
                        continue;
                    const double v = dist2( x, pts[ t ].x );
                    if ( v < bd2 || ( v == bd2 && pts[ t ].id < bid ) ) {
                        bd2 = v;
                        bid = pts[ t ].id;
                        bslot = t;
                    }
                }
                continue;
            }
            const std::int32_t c0 = 2 * e.n + 1, c1 = 2 * e.n + 2;
            const double b0 = nlab[ c0 ] == own ? INF : box2( x, c0 );
            const double b1 = nlab[ c1 ] == own ? INF : box2( x, c1 );
            const double lim = bd2 * ( 1 + 1e-12 );
            if ( b0 <= b1 ) {
                if ( b1 <= lim ) st[ top++ ] = { c1, b1 };
                if ( b0 <= lim ) st[ top++ ] = { c0, b0 };
            } else {
                if ( b0 <= lim ) st[ top++ ] = { c0, b0 };
                if ( b1 <= lim ) st[ top++ ] = { c1, b1 };
            }
        }
    }

    /// `nlab`: per node, the label `lab[ slot ]` of all its points, -1 when they differ ( bottom-up )
    void node_labels( const CpuQueue &queue, const std::int32_t *lab, std::vector<std::int32_t> &nlab ) const {
        nlab.resize( nodes.size() );
        for ( SI lv = SI( levels.size() ) - 1; lv >= 0; --lv ) {
            const std::vector<std::int32_t> &L = levels[ lv ];
            par_for( queue, SI( L.size() ), [&]( SI j ) {
                const std::int32_t n = L[ j ];
                if ( leaf( n ) ) {
                    std::int32_t l = nodes[ n ].end > nodes[ n ].begin ? lab[ nodes[ n ].begin ] : -1;
                    for ( std::int32_t t = nodes[ n ].begin + 1; t < nodes[ n ].end && l >= 0; ++t )
                        if ( lab[ t ] != l )
                            l = -1;
                    nlab[ n ] = l;
                } else {
                    const std::int32_t a = nlab[ 2 * n + 1 ], b = nlab[ 2 * n + 2 ];
                    nlab[ n ] = a == b ? a : -1;
                }
            }, 4096 );
        }
    }

    SI size() const { return SI( pts.size() ); }

    std::vector<Pt>                         pts;
    std::vector<Node>                       nodes;
    std::vector<std::vector<std::int32_t>>  levels;     ///< the nodes by depth ( for the bottom-up passes )

private:
    static constexpr double INF = std::numeric_limits<double>::infinity();
    struct Entry { std::int32_t n; double b; };

    static constexpr SI BIG = SI( 1 ) << 15;

    /// `split` of a large node by all the threads: its box by chunks; then its points in three bands of the widest coordinate,
    /// below, between and above two quantiles of a sample around the median ( a parallel partition through `buf` ); the median
    /// is in the middle band ( a few % of the points ) but for an unlucky sample, which `nth_element` then does whole
    void split_big( const CpuQueue &queue, std::int32_t i, std::vector<Pt> &buf ) {
        Node &nd = nodes[ i ];
        const SI b = nd.begin, e = nd.end, n = e - b;
        const int nt = std::max( queue.nb_workers(), 1 );
        const SI nch = SI( nt ) * 4;
        std::vector<Node> part( nch );
        queue.run_threads( int( nch ), [&]( int t ) {
            Node &p = part[ t ];
            for ( int c = 0; c < D; ++c ) {
                p.lo[ c ] = INF;
                p.hi[ c ] = -INF;
            }
            for ( SI j = b + n * t / nch; j < b + n * ( t + 1 ) / nch; ++j )
                for ( int c = 0; c < D; ++c ) {
                    p.lo[ c ] = std::min( p.lo[ c ], pts[ j ].x[ c ] );
                    p.hi[ c ] = std::max( p.hi[ c ], pts[ j ].x[ c ] );
                }
        } );
        for ( int c = 0; c < D; ++c ) {
            nd.lo[ c ] = INF;
            nd.hi[ c ] = -INF;
            for ( const Node &p : part ) {
                nd.lo[ c ] = std::min( nd.lo[ c ], p.lo[ c ] );
                nd.hi[ c ] = std::max( nd.hi[ c ], p.hi[ c ] );
            }
        }
        int w = 0;
        for ( int c = 1; c < D; ++c )
            if ( nd.hi[ c ] - nd.lo[ c ] > nd.hi[ w ] - nd.lo[ w ] )
                w = c;
        const SI m = b + n / 2;
        auto by_w = [w]( const Pt &x, const Pt &y ) { return x.x[ w ] < y.x[ w ]; };
        // the band: quantiles of a sample, 4 standard deviations on each side of the median
        const SI S = std::min<SI>( n, 1 << 12 );
        std::vector<double> smp( S );
        for ( SI j = 0; j < S; ++j )
            smp[ j ] = pts[ b + j * n / S ].x[ w ];
        const SI r = 2 * SI( std::sqrt( double( S ) ) ) + 1;
        const SI qlo = std::max<SI>( 0, S / 2 - r ), qhi = std::min<SI>( S - 1, S / 2 + r );
        std::nth_element( smp.begin(), smp.begin() + qhi, smp.end() );
        const double hi = smp[ qhi ];
        std::nth_element( smp.begin(), smp.begin() + qlo, smp.begin() + qhi );
        const double lo = smp[ qlo ];
        std::vector<SI> cnt( 3 * nch, 0 );
        queue.run_threads( int( nch ), [&]( int t ) {
            for ( SI j = b + n * t / nch; j < b + n * ( t + 1 ) / nch; ++j ) {
                const double v = pts[ j ].x[ w ];
                ++cnt[ 3 * t + ( v < lo ? 0 : v > hi ? 2 : 1 ) ];
            }
        } );
        SI tot[ 3 ] = { 0, 0, 0 };
        for ( SI t = 0; t < nch; ++t )
            for ( int k = 0; k < 3; ++k )
                tot[ k ] += cnt[ 3 * t + k ];
        SI start[ 3 ] = { b, b + tot[ 0 ], b + tot[ 0 ] + tot[ 1 ] };
        for ( SI t = 0; t < nch; ++t )                          // ( the start of each chunk in each band )
            for ( int k = 0; k < 3; ++k ) {
                const SI c = cnt[ 3 * t + k ];
                cnt[ 3 * t + k ] = start[ k ];
                start[ k ] += c;
            }
        queue.run_threads( int( nch ), [&]( int t ) {
            SI at[ 3 ] = { cnt[ 3 * t ], cnt[ 3 * t + 1 ], cnt[ 3 * t + 2 ] };
            for ( SI j = b + n * t / nch; j < b + n * ( t + 1 ) / nch; ++j ) {
                const double v = pts[ j ].x[ w ];
                buf[ at[ v < lo ? 0 : v > hi ? 2 : 1 ]++ ] = pts[ j ];
            }
        } );
        queue.run_threads( int( nch ), [&]( int t ) {
            std::copy( buf.begin() + b + n * t / nch, buf.begin() + b + n * ( t + 1 ) / nch, pts.begin() + b + n * t / nch );
        } );
        const SI p1 = b + tot[ 0 ], p2 = p1 + tot[ 1 ];
        if ( p1 <= m && m < p2 )
            std::nth_element( pts.begin() + p1, pts.begin() + m, pts.begin() + p2, by_w );
        else
            std::nth_element( pts.begin() + b, pts.begin() + m, pts.begin() + e, by_w );
    }

    /// the box of node `i` and, when it is not a leaf, its points split at the median of its widest coordinate
    void split( std::int32_t i ) {
        Node &nd = nodes[ i ];
        for ( int c = 0; c < D; ++c ) {
            nd.lo[ c ] = INF;
            nd.hi[ c ] = -INF;
        }
        for ( std::int32_t t = nd.begin; t < nd.end; ++t )
            for ( int c = 0; c < D; ++c ) {
                nd.lo[ c ] = std::min( nd.lo[ c ], pts[ t ].x[ c ] );
                nd.hi[ c ] = std::max( nd.hi[ c ], pts[ t ].x[ c ] );
            }
        if ( nd.end - nd.begin <= LEAF )
            return;
        int w = 0;
        for ( int c = 1; c < D; ++c )
            if ( nd.hi[ c ] - nd.lo[ c ] > nd.hi[ w ] - nd.lo[ w ] )
                w = c;
        const std::int32_t m = nd.begin + ( nd.end - nd.begin ) / 2;
        std::nth_element( pts.begin() + nd.begin, pts.begin() + m, pts.begin() + nd.end,
                          [w]( const Pt &a, const Pt &b ) { return a.x[ w ] < b.x[ w ]; } );
    }

    void push_children( Entry *st, int &top, const double *x, std::int32_t n, double lim ) const {
        const std::int32_t c0 = 2 * n + 1, c1 = 2 * n + 2;
        const double b0 = box2( x, c0 ), b1 = box2( x, c1 );
        if ( b0 <= b1 ) {
            if ( b1 <= lim ) st[ top++ ] = { c1, b1 };
            st[ top++ ] = { c0, b0 };
        } else {
            if ( b0 <= lim ) st[ top++ ] = { c0, b0 };
            st[ top++ ] = { c1, b1 };
        }
    }
};

} // namespace groups
} // namespace sdot
