#pragma once

#include "../cell/Plane.h"
#include "../cell/Pruning.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

// EXPERIMENT: the first sweep ( equal weights, a Voronoi diagram ) from a MORTON SORT.
//
// Build ( parallel ): Morton keys on a common square grid ( 2D: 32 bits per axis, 3D: 21 ), then a most-significant-digit radix sort that
// STOPS as soon as a bucket holds at most `leaf` seeds ( a leaf needs no order ): uniform clouds need two passes, concentrated ones go
// deeper only where the seeds are. Big buckets are shared by all the threads, the others are tasks of one thread. Then the binary radix
// tree of the keys ( a node = the seeds sharing a prefix; children = the next differing bit: squares and 2:1 rectangles, never medians ),
// in preorder, with the tight box of its seeds ( or, `SQUARES`, the square of its prefix, computed from the key ).
// Walk: the one of `ProviderBsp` ( bottom-up start, siblings stacked, nearest child pushed last ), on this tree.

namespace sdot {
namespace sdotplan {

/// an array whose pages are NOT touched at allocation: the first write places them ( NUMA first touch, by the thread that will read them )
template<class T>
struct UninitBuf {
    std::unique_ptr<T[]> p;
    size_t n = 0;
    void resize( size_t m ) { p.reset( m ? new T[ m ] : nullptr ); n = m; }   // ( `new T[ m ]`, trivial T: default-initialized, untouched )
    void clear() { p.reset(); n = 0; }
    size_t size() const { return n; }
    T *data() { return p.get(); }
    const T *data() const { return p.get(); }
    T &operator[]( size_t i ) { return p[ i ]; }
    const T &operator[]( size_t i ) const { return p[ i ]; }
    const T *begin() const { return p.get(); }
    const T *end() const { return p.get() + n; }
};

/// the binary radix tree of the Morton keys of a cloud
template<class TK,int D>
struct MortonTree {
    static constexpr int B = 64 / D;                     ///< bits per axis
    struct Node { TK lo[ D ], hi[ D ]; int beg, end, right, level; };   ///< `right < 0`: a leaf; `level`: the bit the node splits on
    int leaf = 8;
    double lo[ D ] = {}, scale = 1, slop = 0;            ///< quantization: `q = ( x - lo ) * scale`
    UninitBuf<double> pos[ D ];                          ///< the seeds, sorted
    UninitBuf<int> rank;                                 ///< input index of a sorted position
    UninitBuf<uint64_t> key;                             ///< sorted ( down to the leaves )
    UninitBuf<Node> nodes;                               ///< preorder: left child = n + 1
    int depth = 0;
    double t_keys = 0, t_sort = 0, t_tree = 0;           ///< ( measures )
    int sort_mode = 1;                                   ///< 0: the first version of the shared passes ( all the threads, sequential prefix )
    int passes = 0;                                      ///< ( measures ) shared passes of the last sort
    std::atomic<int> rekeys{ 0 };                        ///< ( measures ) runs of equal keys requantized in the sort
    const double *const *xin = nullptr;                  ///< ( during `build` ) the input positions

    /// LOCAL REQUANTIZATION. A run `[ b, e )` of more than `leaf` seeds whose keys are all equal ( the bits are spent: a
    /// cloud spread over more decades than `B` bits ) gets new keys on the same square grid of `B` bits per axis, but
    /// over its own tight box: every such run regains `B` bits, where they are needed only. The keys never decide a cell
    /// ( boxes and planes come from the positions ), so only the shape of the tree depends on them. The sort and the tree
    /// call this on the same runs ( same seeds, same box, same keys ); the sort then puts back the run's common key, so
    /// that the keys stay sorted for the tree, and the tree requantizes the run again when it reaches it.
    /// `x( d, i )`: coordinate `d` of the `i`-th seed of the run. False when the seeds are all at one place ( one leaf ).
    template<class X>
    static bool local_keys( int b, int e, X &&x, uint64_t *k ) {
        double l[ D ], ext = 0;
        for ( int d = 0; d < D; ++d ) {
            double a = x( d, b ), z = a;
            for ( int i = b + 1; i < e; ++i ) { const double v = x( d, i ); a = std::min( a, v ); z = std::max( z, v ); }
            l[ d ] = a; ext = std::max( ext, z - a );
        }
        if ( ! ( ext > 0 ) ) return false;
        const double top = double( ( uint64_t( 1 ) << B ) - 1 ), sc = top / ext;
        for ( int i = b; i < e; ++i ) {
            uint64_t kv = 0;
            for ( int d = 0; d < D; ++d ) { const double q = ( x( d, i ) - l[ d ] ) * sc; kv |= spread( uint64_t( q < top ? q : top ) ) << d; }
            k[ i ] = kv;
        }
        return true;
    }

    static uint64_t spread( uint64_t v ) {
        if constexpr ( D == 2 ) {
            v &= 0xFFFFFFFFull;
            v = ( v | v << 16 ) & 0x0000FFFF0000FFFFull; v = ( v | v << 8 ) & 0x00FF00FF00FF00FFull; v = ( v | v << 4 ) & 0x0F0F0F0F0F0F0F0Full;
            v = ( v | v << 2 ) & 0x3333333333333333ull; v = ( v | v << 1 ) & 0x5555555555555555ull;
        } else if constexpr ( D == 3 ) {
            v &= 0x1FFFFFull;
            v = ( v | v << 32 ) & 0x1F00000000FFFFull; v = ( v | v << 16 ) & 0x1F0000FF0000FFull; v = ( v | v << 8 ) & 0x100F00F00F00F00Full;
            v = ( v | v << 4 ) & 0x10C30C30C30C30C3ull; v = ( v | v << 2 ) & 0x1249249249249249ull;
        } else {                                         // ( any D: bit i to bit D i )
            uint64_t r = 0;
            for ( int i = 0; i < B; ++i ) r |= ( ( v >> i ) & 1 ) << ( D * i );
            v = r;
        }
        return v;
    }
    static uint64_t compact( uint64_t v ) {
        if constexpr ( D == 2 ) {
            v &= 0x5555555555555555ull; v = ( v | v >> 1 ) & 0x3333333333333333ull; v = ( v | v >> 2 ) & 0x0F0F0F0F0F0F0F0Full;
            v = ( v | v >> 4 ) & 0x00FF00FF00FF00FFull; v = ( v | v >> 8 ) & 0x0000FFFF0000FFFFull; v = ( v | v >> 16 ) & 0xFFFFFFFFull;
        } else if constexpr ( D == 3 ) {
            v &= 0x1249249249249249ull; v = ( v | v >> 2 ) & 0x10C30C30C30C30C3ull; v = ( v | v >> 4 ) & 0x100F00F00F00F00Full;
            v = ( v | v >> 8 ) & 0x1F0000FF0000FFull; v = ( v | v >> 16 ) & 0x1F00000000FFFFull; v = ( v | v >> 32 ) & 0x1FFFFFull;
        } else {
            uint64_t r = 0;
            for ( int i = 0; i < B; ++i ) r |= ( ( v >> ( D * i ) ) & 1 ) << i;
            v = r;
        }
        return v;
    }
    static int msb( uint64_t v ) { return 63 - __builtin_clzll( v ); }

    size_t bytes() const { return nodes.size() * sizeof( Node ) + rank.size() * 4 + key.size() * 8 + size_t( D ) * pos[ 0 ].size() * 8; }

    /// `run( nt, job )` calls `job( t )` for `t < nt` and waits; `x[ d ][ i ]`: the input, `n` seeds
    template<class Run,class Now>
    void build( Run &&run, Now &&now, int nt, int n, const double *const *x ) {
        const double t0 = now();
        // ---- bounding box
        std::vector<double> mm( size_t( nt ) * 2 * D );
        run( nt, [&]( int t ) {
            double *m = mm.data() + 2 * D * t;
            for ( int d = 0; d < D; ++d ) { m[ d ] = std::numeric_limits<double>::infinity(); m[ D + d ] = -m[ d ]; }
            for ( int i = int( int64_t( n ) * t / nt ), e = int( int64_t( n ) * ( t + 1 ) / nt ); i < e; ++i )
                for ( int d = 0; d < D; ++d ) { m[ d ] = std::min( m[ d ], x[ d ][ i ] ); m[ D + d ] = std::max( m[ D + d ], x[ d ][ i ] ); }
        } );
        double ext = 0;
        for ( int d = 0; d < D; ++d ) {
            double a = mm[ d ], b = mm[ D + d ];
            for ( int t = 1; t < nt; ++t ) { a = std::min( a, mm[ 2 * D * t + d ] ); b = std::max( b, mm[ 2 * D * t + D + d ] ); }
            lo[ d ] = a; ext = std::max( ext, b - a );
        }
        const double top = double( ( uint64_t( 1 ) << B ) - 1 );
        scale = ext > 0 ? top / ext : 0;
        slop = ext * 1e-12 + 1e-300;
        // ---- keys
        UninitBuf<uint64_t> k1; k1.resize( n );
        UninitBuf<int> r1; r1.resize( n );
        key.resize( n ); rank.resize( n );
        run( nt, [&]( int t ) {
            for ( int i = int( int64_t( n ) * t / nt ), e = int( int64_t( n ) * ( t + 1 ) / nt ); i < e; ++i ) {
                uint64_t k = 0;
                for ( int d = 0; d < D; ++d ) {
                    const double q = ( x[ d ][ i ] - lo[ d ] ) * scale;
                    k |= spread( uint64_t( q < top ? q : top ) ) << d;
                }
                key[ i ] = k; rank[ i ] = i;
            }
        } );
        const double t1 = now();
        xin = x; rekeys = 0;
        sort( run, nt, n, k1, r1 );
        xin = nullptr;
        const double t2 = now();
        // ---- the positions, sorted ( gather )
        for ( int d = 0; d < D; ++d ) pos[ d ].resize( n );
        run( nt, [&]( int t ) {
            for ( int q = int( int64_t( n ) * t / nt ), e = int( int64_t( n ) * ( t + 1 ) / nt ); q < e; ++q )
                for ( int d = 0; d < D; ++d ) pos[ d ][ q ] = x[ d ][ rank[ q ] ];
        } );
        k1.clear(); r1.clear();
        tree( run, nt, n );
        const double t3 = now();
        t_keys = t1 - t0; t_sort = t2 - t1; t_tree = t3 - t2;
    }

    // ============================== the sort ==============================
    struct Range { int b, e, buf; };

    /// one thread: `[ b, e )` in buffer `buf` sorted down to the leaves, the result in buffer 0
    void sort_small( int b, int e, int buf, uint64_t *K[ 2 ], int *R[ 2 ], std::vector<int> &cnt, int lvl ) {
        const int m = e - b;
        auto home = [&] { if ( buf ) { std::copy( K[ 1 ] + b, K[ 1 ] + e, K[ 0 ] + b ); std::copy( R[ 1 ] + b, R[ 1 ] + e, R[ 0 ] + b ); } };
        if ( m <= leaf ) { home(); return; }
        uint64_t *k = K[ buf ];
        int *r = R[ buf ];
        uint64_t a = k[ b ], z = k[ b ];
        for ( int i = b + 1; i < e; ++i ) { a = std::min( a, k[ i ] ); z = std::max( z, k[ i ] ); }
        if ( a == z ) {                                  // ( the bits are spent: local requantization, see `local_keys` )
            if ( ! local_keys( b, e, [&]( int d, int i ) { return xin[ d ][ r[ i ] ]; }, k ) ) { home(); return; }   // ( one place: one leaf )
            rekeys.fetch_add( 1, std::memory_order_relaxed );
            sort_small( b, e, buf, K, R, cnt, lvl + 1 );
            std::fill( K[ 0 ] + b, K[ 0 ] + e, a );
            return;
        }
        if ( m <= 48 ) {                                 // ( insertion, every bit )
            for ( int i = b + 1; i < e; ++i ) {
                const uint64_t kv = k[ i ]; const int rv = r[ i ];
                int j = i;
                for ( ; j > b && k[ j - 1 ] > kv; --j ) { k[ j ] = k[ j - 1 ]; r[ j ] = r[ j - 1 ]; }
                k[ j ] = kv; r[ j ] = rv;
            }
            home();
            for ( int i = b, j; i < e; i = j ) {         // ( runs of equal keys longer than a leaf: requantized like a bucket )
                for ( j = i + 1; j < e && K[ 0 ][ j ] == K[ 0 ][ i ]; ++j ) {}
                if ( j - i > leaf ) sort_small( i, j, 0, K, R, cnt, lvl + 1 );
            }
            return;
        }
        const int hb = msb( a ^ z );
        const int R0 = std::min( hb + 1, std::clamp( msb( uint64_t( m ) ), 2, 11 ) ), sh = hb + 1 - R0, nb = 1 << R0;
        if ( int( cnt.size() ) < ( lvl + 1 ) * 2049 ) cnt.resize( ( lvl + 1 ) * 2049 );
        int *c = cnt.data() + lvl * 2049;
        std::fill( c, c + nb + 1, 0 );
        const uint64_t mask = uint64_t( nb - 1 );
        for ( int i = b; i < e; ++i ) ++c[ ( ( k[ i ] >> sh ) & mask ) + 1 ];
        c[ 0 ] = b;
        for ( int g = 0; g < nb; ++g ) c[ g + 1 ] += c[ g ];
        uint64_t *ko = K[ 1 - buf ];
        int *ro = R[ 1 - buf ];
        for ( int i = b; i < e; ++i ) { const int g = int( ( k[ i ] >> sh ) & mask ); const int o = c[ g ]++; ko[ o ] = k[ i ]; ro[ o ] = r[ i ]; }
        // ( `c[ g ]` is now the end of bucket `g` )
        int s = b;
        for ( int g = 0; g < nb; ++g ) {
            const int f = cnt[ lvl * 2049 + g ];
            if ( f > s ) sort_small( s, f, 1 - buf, K, R, cnt, lvl + 1 );
            s = f;
        }
    }

    template<class Run>
    void sort( Run &&run, int nt, int n, UninitBuf<uint64_t> &k1, UninitBuf<int> &r1 ) {
        uint64_t *K[ 2 ] = { key.data(), k1.data() };
        int *R[ 2 ] = { rank.data(), r1.data() };
        std::vector<Range> big, tasks;
        const int64_t thr = std::max<int64_t>( 65536, int64_t( n ) / ( 4 * nt ) );
        ( nt > 1 && n > thr ? big : tasks ).push_back( { 0, n, 0 } );
        std::vector<uint64_t> mm( size_t( nt ) * 2 );
        std::vector<int> hist, tot;
        passes = 0;
        while ( ! big.empty() ) {                        // all the threads on one big bucket
            const Range rg = big.back(); big.pop_back();
            ++passes;
            const int m = rg.e - rg.b;
            // ( `sort_mode` 1 ) threads in proportion to the bucket: a pass has a fixed cost per thread ( a histogram row, a launch )
            const int np = sort_mode ? int( std::clamp<int64_t>( m / 16384, 1, nt ) ) : nt;
            uint64_t *k = K[ rg.buf ];
            int *r = R[ rg.buf ];
            run( np, [&]( int t ) {
                uint64_t a = ~0ull, z = 0;
                for ( int i = rg.b + int( int64_t( m ) * t / np ), e = rg.b + int( int64_t( m ) * ( t + 1 ) / np ); i < e; ++i ) { a = std::min( a, k[ i ] ); z = std::max( z, k[ i ] ); }
                mm[ 2 * t ] = a; mm[ 2 * t + 1 ] = z;
            } );
            uint64_t a = ~0ull, z = 0;
            for ( int t = 0; t < np; ++t ) { a = std::min( a, mm[ 2 * t ] ); z = std::max( z, mm[ 2 * t + 1 ] ); }
            if ( a == z ) { tasks.push_back( rg ); continue; }
            const int hb = msb( a ^ z ), R0 = std::min( hb + 1, 11 ), sh = hb + 1 - R0, nb = 1 << R0;
            const uint64_t mask = uint64_t( nb - 1 );
            std::vector<int> ends( nb );
            if ( sort_mode ) {
                hist.resize( std::max( hist.size(), size_t( np ) * nb ) );
                tot.resize( nb + 1 );
                run( np, [&]( int t ) {                  // ( each thread zeroes its own row )
                    int *h = hist.data() + size_t( t ) * nb;
                    std::fill( h, h + nb, 0 );
                    for ( int i = rg.b + int( int64_t( m ) * t / np ), e = rg.b + int( int64_t( m ) * ( t + 1 ) / np ); i < e; ++i ) ++h[ ( k[ i ] >> sh ) & mask ];
                } );
                run( np, [&]( int t ) {                  // bucket totals, by slices of buckets
                    for ( int g = nb * t / np; g < nb * ( t + 1 ) / np; ++g ) { int c = 0; for ( int u = 0; u < np; ++u ) c += hist[ size_t( u ) * nb + g ]; tot[ g ] = c; }
                } );
                int o = rg.b;
                for ( int g = 0; g < nb; ++g ) { const int c = tot[ g ]; tot[ g ] = o; o += c; ends[ g ] = o; }
                run( np, [&]( int t ) {                  // per-thread offsets, by slices of buckets
                    for ( int g = nb * t / np; g < nb * ( t + 1 ) / np; ++g ) { int q = tot[ g ]; for ( int u = 0; u < np; ++u ) { int &h = hist[ size_t( u ) * nb + g ]; const int c = h; h = q; q += c; } }
                } );
            } else {
                hist.assign( size_t( np ) * nb, 0 );
                run( np, [&]( int t ) {
                    int *h = hist.data() + size_t( t ) * nb;
                    for ( int i = rg.b + int( int64_t( m ) * t / np ), e = rg.b + int( int64_t( m ) * ( t + 1 ) / np ); i < e; ++i ) ++h[ ( k[ i ] >> sh ) & mask ];
                } );
                int o = rg.b;
                for ( int g = 0; g < nb; ++g ) for ( int t = 0; t < np; ++t ) { const int c = hist[ size_t( t ) * nb + g ]; hist[ size_t( t ) * nb + g ] = o; o += c; if ( t == np - 1 ) ends[ g ] = o; }
            }
            uint64_t *ko = K[ 1 - rg.buf ];
            int *ro = R[ 1 - rg.buf ];
            run( np, [&]( int t ) {
                int *h = hist.data() + size_t( t ) * nb;
                for ( int i = rg.b + int( int64_t( m ) * t / np ), e = rg.b + int( int64_t( m ) * ( t + 1 ) / np ); i < e; ++i ) { const int q = h[ ( k[ i ] >> sh ) & mask ]++; ko[ q ] = k[ i ]; ro[ q ] = r[ i ]; }
            } );
            int s = rg.b;
            for ( int g = 0; g < nb; ++g ) {
                if ( ends[ g ] > s ) ( ends[ g ] - s > thr ? big : tasks ).push_back( { s, ends[ g ], 1 - rg.buf } );
                s = ends[ g ];
            }
        }
        std::sort( tasks.begin(), tasks.end(), []( const Range &u, const Range &v ) { return u.e - u.b > v.e - v.b; } );
        std::atomic<int> next{ 0 };
        run( nt, [&]( int ) {
            std::vector<int> cnt( 2049 * 8 );
            for ( int i; ( i = next.fetch_add( 1, std::memory_order_relaxed ) ) < int( tasks.size() ); )
                sort_small( tasks[ i ].b, tasks[ i ].e, tasks[ i ].buf, K, R, cnt, 0 );
        } );
    }

    // ============================== the tree ==============================
    /// first index of `[ b, e )` whose key has bit `j` ( sorted on it )
    int split_of( int b, int e, int j ) const {
        const uint64_t bit = uint64_t( 1 ) << j;
        int lo_ = b, hi_ = e;
        while ( lo_ < hi_ ) { const int m = ( lo_ + hi_ ) / 2; if ( key[ m ] & bit ) hi_ = m; else lo_ = m + 1; }
        return lo_;
    }
    bool is_leaf( int b, int e ) const { return e - b <= leaf || key[ b ] == key[ e - 1 ]; }
    /// a run of equal keys: new keys, as the sort made them ( see `local_keys` ); false: one leaf
    bool requantize( int b, int e ) { return e - b > leaf && local_keys( b, e, [&]( int d, int q ) { return pos[ d ][ q ]; }, key.data() ); }

    /// the subtree of `[ b, e )`, appended to `out` in preorder; its depth
    int sub( int b, int e, std::vector<Node> &out ) {
        const int me = int( out.size() );
        out.emplace_back();
        Node nd; nd.beg = b; nd.end = e; nd.right = -1; nd.level = -1;
        int dp = 1;
        if ( is_leaf( b, e ) && ! ( key[ b ] == key[ e - 1 ] && requantize( b, e ) ) ) {
            for ( int d = 0; d < D; ++d ) {
                double a = pos[ d ][ b ], z = a;
                for ( int q = b + 1; q < e; ++q ) { a = std::min( a, pos[ d ][ q ] ); z = std::max( z, pos[ d ][ q ] ); }
                nd.lo[ d ] = TK( a ); nd.hi[ d ] = TK( z );
            }
        } else {
            const int j = msb( key[ b ] ^ key[ e - 1 ] ), s = split_of( b, e, j );
            nd.level = j;
            const int dl = sub( b, s, out );
            nd.right = int( out.size() );
            const int dr = sub( s, e, out );
            dp = 1 + std::max( dl, dr );
            const Node &l = out[ me + 1 ], &r = out[ nd.right ];
            for ( int d = 0; d < D; ++d ) { nd.lo[ d ] = std::min( l.lo[ d ], r.lo[ d ] ); nd.hi[ d ] = std::max( l.hi[ d ], r.hi[ d ] ); }
        }
        out[ me ] = nd;
        return dp;
    }

    template<class Run>
    void tree( Run &&run, int nt, int n ) {
        // the top, sequential, down to ranges of at most `n / ( 8 nt )` seeds: those are tasks
        struct Top { int b, e, left = -1, right = -1, task = -1, level = -1; };
        std::vector<Top> top;
        std::vector<std::pair<int,int>> tasks;
        const int lim = std::max( 4096, n / ( 8 * nt ) );
        auto mk = [&]( auto &&self, int b, int e ) -> int {
            const int me = int( top.size() );
            top.push_back( { b, e } );
            if ( nt == 1 || e - b <= lim || is_leaf( b, e ) ) { top[ me ].task = int( tasks.size() ); tasks.push_back( { b, e } ); return me; }
            const int j = msb( key[ b ] ^ key[ e - 1 ] ), s = split_of( b, e, j );
            top[ me ].level = j;
            const int l = self( self, b, s );
            const int r = self( self, s, e );
            top[ me ].left = l; top[ me ].right = r;
            return me;
        };
        if ( n ) mk( mk, 0, n );
        std::vector<std::vector<Node>> outs( tasks.size() );
        std::vector<int> deps( tasks.size() );
        std::atomic<int> next{ 0 };
        run( nt, [&]( int ) {
            for ( int i; ( i = next.fetch_add( 1, std::memory_order_relaxed ) ) < int( tasks.size() ); ) {
                outs[ i ].reserve( size_t( 3 ) * ( tasks[ i ].second - tasks[ i ].first ) / std::max( 1, leaf / 2 ) + 4 );
                deps[ i ] = sub( tasks[ i ].first, tasks[ i ].second, outs[ i ] );
            }
        } );
        // the layout: sizes, offsets in preorder
        std::vector<int> size( top.size() ), off( top.size() ), dep( top.size() );
        for ( int i = int( top.size() ) - 1; i >= 0; --i ) {
            if ( top[ i ].task >= 0 ) { size[ i ] = int( outs[ top[ i ].task ].size() ); dep[ i ] = deps[ top[ i ].task ]; }
            else { size[ i ] = 1 + size[ top[ i ].left ] + size[ top[ i ].right ]; dep[ i ] = 1 + std::max( dep[ top[ i ].left ], dep[ top[ i ].right ] ); }
        }
        depth = top.empty() ? 0 : dep[ 0 ];
        for ( size_t i = 0; i < top.size(); ++i ) if ( top[ i ].task < 0 ) { off[ top[ i ].left ] = off[ i ] + 1; off[ top[ i ].right ] = off[ i ] + 1 + size[ top[ i ].left ]; }
        nodes.resize( top.empty() ? 0 : size[ 0 ] );
        const int64_t nn = int64_t( nodes.size() );
        run( nt, [&]( int t ) {                          // ( by contiguous slices of nodes: each page first touched by the thread that walks its cells )
            const int64_t s0 = nn * t / nt, s1 = nn * ( t + 1 ) / nt;
            for ( size_t i = 0; i < top.size(); ++i ) {
                if ( top[ i ].task < 0 ) continue;
                const auto &o = outs[ top[ i ].task ];
                const int64_t a = std::max<int64_t>( s0, off[ i ] ), b = std::min<int64_t>( s1, off[ i ] + int64_t( o.size() ) );
                for ( int64_t q = a; q < b; ++q ) { Node nd = o[ q - off[ i ] ]; if ( nd.right >= 0 ) nd.right += off[ i ]; nodes[ q ] = nd; }
            }
            for ( size_t i = 0; i < top.size(); ++i ) if ( top[ i ].task < 0 && off[ i ] >= s0 && off[ i ] < s1 ) nodes[ off[ i ] ].right = -2;   // ( placeholder, filled below )
        } );
        for ( int i = int( top.size() ) - 1; i >= 0; --i ) {   // ( the top nodes, children first )
            if ( top[ i ].task >= 0 ) continue;
            Node &nd = nodes[ off[ i ] ];
            const Node &l = nodes[ off[ top[ i ].left ] ], &r = nodes[ off[ top[ i ].right ] ];
            nd.beg = top[ i ].b; nd.end = top[ i ].e; nd.right = off[ top[ i ].right ]; nd.level = top[ i ].level;
            for ( int d = 0; d < D; ++d ) { nd.lo[ d ] = std::min( l.lo[ d ], r.lo[ d ] ); nd.hi[ d ] = std::max( l.hi[ d ], r.hi[ d ] ); }
        }
    }

    /// ( `SQUARES` ) the box of the prefix of node `n`: bits above the parent's split level, i.e. the cell of the quantized grid
    /// that the node's prefix designates ( the leaves, their tight box )
    void square( const Node &nd, int parent_level, Box<TK,D> &bx ) const {
        const uint64_t k = key[ nd.beg ];
        for ( int d = 0; d < D; ++d ) {
            // axis bits at interleaved positions `d + D i`; those below `parent_level` are free
            const int free_bits = parent_level > d ? ( parent_level - d + D - 1 ) / D : 0;
            const uint64_t c = ( compact( k >> d ) >> free_bits ) << free_bits;
            const double a = lo[ d ] + double( c ) / scale, z = lo[ d ] + double( c + ( uint64_t( 1 ) << free_bits ) ) / scale;
            bx.lo[ d ] = TK( a - slop ); bx.hi[ d ] = TK( z + slop );
        }
    }
};

/// the walk of `ProviderBsp` without weights, on a `MortonTree`; `q` = the sorted position of the seed, planes identified by `rank`.
/// `V & 1`: square boxes ( from the keys ) for the internal nodes instead of the tight ones
template<class TK,int D,int V = 0>
struct ProviderMorton {
    struct Local { unsigned stack[ 192 ]; int top = 0, k = 0, stop = 0; bool started = false; };
    using Tree = MortonTree<TK,D>;
    const Tree &t;
    const int *ids;                                      ///< plane identifier of a sorted position
    int q0;
    double p0[ D ];
    TK c0[ D ];
    ProviderMorton( const Tree &t, const int *ids, int q0 ) : t( t ), ids( ids ), q0( q0 ) { for ( int d = 0; d < D; ++d ) { p0[ d ] = t.pos[ d ][ q0 ]; c0[ d ] = TK( p0[ d ] ); } }

    TK proximity( const typename Tree::Node &nd ) const {
        TK r = 0;
        for ( int d = 0; d < D; ++d ) { TK e = nd.lo[ d ] - c0[ d ]; const TK f = c0[ d ] - nd.hi[ d ]; e = f > e ? f : e; e = e > 0 ? e : TK( 0 ); r += e * e; }
        return r;
    }

    template<class State> bool next( const State &e, Local &l, Plane<TK,D> &p ) {
        const auto *nodes = t.nodes.data();
        if ( ! l.started ) {
            int n = 0;
            while ( nodes[ n ].right >= 0 ) {
                const int lc = n + 1, rc = nodes[ n ].right;
                if ( q0 < nodes[ lc ].end ) { l.stack[ l.top++ ] = bool( V & 1 ) ? unsigned( rc ) | unsigned( nodes[ n ].level ) << 26 : unsigned( rc ); n = lc; }
                else                        { l.stack[ l.top++ ] = bool( V & 1 ) ? unsigned( lc ) | unsigned( nodes[ n ].level ) << 26 : unsigned( lc ); n = rc; }
            }
            l.k = nodes[ n ].beg; l.stop = nodes[ n ].end;
            l.started = true;
        }
        for ( ;; ) {
            while ( l.k < l.stop ) {
                const int q = l.k++;
                if ( q == q0 ) continue;
                double p1[ D ];
                for ( int d = 0; d < D; ++d ) p1[ d ] = t.pos[ d ][ q ];
                p = bisector<TK,D>( p0, 0.0, p1, 0.0, ids[ q ] );
                return true;
            }
            if ( l.top == 0 ) return false;
            const unsigned en = l.stack[ --l.top ];
            const int n = int( bool( V & 1 ) ? en & 0x3FFFFFFu : en );
            const auto &nd = nodes[ n ];
            Box<TK,D> bx;
            if constexpr ( bool( V & 1 ) ) {
                if ( nd.right >= 0 ) t.square( nd, int( en >> 26 ), bx );
                else for ( int d = 0; d < D; ++d ) { bx.lo[ d ] = nd.lo[ d ]; bx.hi[ d ] = nd.hi[ d ]; }
            } else
                for ( int d = 0; d < D; ++d ) { bx.lo[ d ] = nd.lo[ d ]; bx.hi[ d ] = nd.hi[ d ]; }
            if ( ! can_cut<false,TK,D>( e, c0, TK( 0 ), bx ) ) continue;
            if ( nd.right < 0 ) { l.k = nd.beg; l.stop = nd.end; continue; }
            const int lc = n + 1, rc = nd.right;
            const unsigned tag = bool( V & 1 ) ? unsigned( nd.level ) << 26 : 0u;
            if ( proximity( nodes[ lc ] ) <= proximity( nodes[ rc ] ) ) { l.stack[ l.top++ ] = unsigned( rc ) | tag; l.stack[ l.top++ ] = unsigned( lc ) | tag; }
            else                                                        { l.stack[ l.top++ ] = unsigned( lc ) | tag; l.stack[ l.top++ ] = unsigned( rc ) | tag; }
        }
    }
};

} // namespace sdotplan
} // namespace sdot
