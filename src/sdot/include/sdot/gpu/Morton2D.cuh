#pragma once

// =====================================================================================
// THE MORTON TREE BUILT ON THE CARD ( the card's twin of `sdotplan/Morton.h` ): a binary RADIX tree on the Morton keys
// of the seeds ( Karras 2012 ), every node holding the seeds of a common key prefix, its two children split on the first
// bit that differs, TIGHT boxes. For the walk of the FIRST SWEEP ( equal weights: Voronoi ), where the CPU's Morton tree
// proposes ~24 planes per cell against 25-34 for the median tree, and builds in a fraction of its time.
//
// = HOW ( a fixed number of launches, every size a function of `n`: it runs under `jax.jit` like `Bsp2D.cuh` )
//
//   1. the BOUNDING BOX ( atomic min / max of the ordered-integer image of the coordinates ), then the KEYS: the
//      coordinates quantized on a common square grid of `64 / D` bits per axis, interleaved;
//   2. the keys SORTED with the seeds' indices ( `Bsp2D.cuh`'s stable LSD radix sort, 8 passes of 8 bits );
//   3. the INTERNAL NODES, a thread each ( Karras ): node `i` finds the direction and the far end of its range from the
//      common prefixes with its neighbours, then its split by a binary search. Equal keys are told apart by their rank
//      ( `64 + clz( i ^ j )` ), so the tree always has `n - 1` internal nodes and `n` single-seed leaves: the node
//      count `2 n - 1` is a function of `n` only;
//   4. the BOXES, from the leaves up ( Apetrei 2014 ): a thread per seed climbs to its parent; the first of the two
//      children to arrive stops ( an atomic counter ), the second one has both boxes and goes on. The HEIGHTS ride along
//      ( a node of at most `leaf` seeds counts as a leaf: the walk stops there ), and the root's is the walk's depth,
//      as do the COUNTS of the records below each node;
//   5. the RECORDS, in preorder ( `morton_place` ): a thread per node, its index climbed from its parents.
//
// = THE TREE'S TENSORS ( those of `AaBsp`, `node_left` / `node_right` now read by the walk )
//
// In preorder, the root first, as in `Bsp2D.cuh` ( the left child of a node is the next record ), but only the nodes the
// walk can reach: the root and the children of a node of more than `leaf` seeds; a node of at most `leaf` seeds has
// `left = right = -1` ( the walk takes its seeds there ). The tensors have `2 n - 1` rows, the records fill the first
// ones ( fewer than `n` ), the rest is never read. `seed_indices[ k ]`: the user index of the `k`-th seed in key order;
// `rank_of` its inverse.
//
// The keys only shape the tree: the boxes are computed on the positions, so a key with too few bits gives larger
// leaves, never a wrong cell ( 2D: 32 bits per axis, ~9.6 decades; the CPU requantizes exhausted runs locally, not this
// build yet ).
// =====================================================================================

#include "Bsp2D.cuh"

namespace sdot::gpu2d {

/// the double of an ordered-integer image ( `ord_key` reversed )
__device__ __forceinline__ double ord_val( unsigned long long u ) {
    return __longlong_as_double( ( long long ) ( ( u >> 63 ) ? ( u & 0x7fffffffffffffffull ) : ~u ) );
}

template<int D>
__device__ __forceinline__ unsigned long long morton_spread( unsigned long long v ) {
    if constexpr ( D == 2 ) {
        v &= 0xFFFFFFFFull;
        v = ( v | v << 16 ) & 0x0000FFFF0000FFFFull; v = ( v | v << 8 ) & 0x00FF00FF00FF00FFull; v = ( v | v << 4 ) & 0x0F0F0F0F0F0F0F0Full;
        v = ( v | v << 2 ) & 0x3333333333333333ull; v = ( v | v << 1 ) & 0x5555555555555555ull;
        return v;
    } else if constexpr ( D == 3 ) {
        v &= 0x1FFFFFull;
        v = ( v | v << 32 ) & 0x1F00000000FFFFull; v = ( v | v << 16 ) & 0x1F0000FF0000FFull; v = ( v | v << 8 ) & 0x100F00F00F00F00Full;
        v = ( v | v << 4 ) & 0x10C30C30C30C30C3ull; v = ( v | v << 2 ) & 0x1249249249249249ull;
        return v;
    } else {
        unsigned long long r = 0;
        for ( int i = 0; i < 64 / D; ++i ) r |= ( ( v >> i ) & 1ull ) << ( D * i );
        return r;
    }
}

/// `bb[ d ]` = min, `bb[ D + d ]` = max of axis `d`, as ordered integers ( `bb` set to ( ~0, 0 ) before )
template<int D,class TF>
__global__ void __launch_bounds__( BLOCK ) morton_bbox( SI n, Strided<TF,2> pos, unsigned long long *bb ) {
    unsigned long long a[ D ], z[ D ];
    for ( int d = 0; d < D; ++d ) { a[ d ] = ~0ull; z[ d ] = 0; }
    for ( SI k = SI( blockIdx.x ) * BLOCK + threadIdx.x; k < n; k += SI( gridDim.x ) * BLOCK )
        for ( int d = 0; d < D; ++d ) {
            const unsigned long long u = ord_key( double( pos( k, d ) ) );
            a[ d ] = u < a[ d ] ? u : a[ d ];
            z[ d ] = u > z[ d ] ? u : z[ d ];
        }
    for ( int d = 0; d < D; ++d ) {
        for ( int o = 16; o; o >>= 1 ) {
            const unsigned long long u = __shfl_down_sync( 0xffffffffu, a[ d ], o ), v = __shfl_down_sync( 0xffffffffu, z[ d ], o );
            a[ d ] = u < a[ d ] ? u : a[ d ];
            z[ d ] = v > z[ d ] ? v : z[ d ];
        }
        if ( ( threadIdx.x & 31 ) == 0 ) {
            atomicMin( bb + d, a[ d ] );
            atomicMax( bb + D + d, z[ d ] );
        }
    }
}

template<int D>
__global__ void morton_bbox_init( unsigned long long *bb ) {
    for ( int d = 0; d < D; ++d ) { bb[ d ] = ~0ull; bb[ D + d ] = 0; }
}

/// the keys ( `keys[ k ]` ) and the indices they carry
template<int D,class TF,class TI>
__global__ void __launch_bounds__( BLOCK ) morton_keys( SI n, Strided<TF,2> pos, const unsigned long long *bb, unsigned long long *keys, TI *vals ) {
    const SI k = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( k >= n )
        return;
    constexpr int B = 64 / D;
    const double top = double( ( 1ull << B ) - 1 );
    double lo[ D ], ext = 0;
    for ( int d = 0; d < D; ++d ) {
        lo[ d ] = ord_val( bb[ d ] );
        ext = fmax( ext, ord_val( bb[ D + d ] ) - lo[ d ] );
    }
    const double scale = ext > 0 ? top / ext : 0;
    unsigned long long key = 0;
    for ( int d = 0; d < D; ++d ) {
        const double q = ( double( pos( k, d ) ) - lo[ d ] ) * scale;
        key |= morton_spread<D>( ( unsigned long long ) ( q < top ? q : top ) ) << d;
    }
    keys[ k ] = key;
    vals[ k ] = TI( k );
}

/// the length of the common prefix of sorted keys `i` and `j` ( -1 out of range; equal keys: told apart by the rank )
__device__ __forceinline__ int morton_delta( const unsigned long long *keys, SI n, SI i, SI j ) {
    if ( j < 0 || j >= n )
        return -1;
    const unsigned long long a = keys[ i ], b = keys[ j ];
    return a != b ? __clzll( ( long long ) ( a ^ b ) ) : 64 + __clzll( ( long long ) ( ( unsigned long long ) i ^ ( unsigned long long ) j ) );
}

/// the internal node `i` ( Karras ): its range, its two children ( `cl`, `cr`: node ids ), their parent
template<class TI>
__global__ void __launch_bounds__( BLOCK ) morton_internal( SI n, const unsigned long long *keys, TI *beg, TI *end, TI *cl, TI *cr, TI *parent ) {
    const SI i = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( i >= n - 1 )
        return;
    const SI dir = morton_delta( keys, n, i, i + 1 ) > morton_delta( keys, n, i, i - 1 ) ? 1 : -1;
    const int dmin = morton_delta( keys, n, i, i - dir );
    SI lmax = 2;
    while ( morton_delta( keys, n, i, i + lmax * dir ) > dmin )
        lmax *= 2;
    SI l = 0;
    for ( SI t = lmax / 2; t >= 1; t /= 2 )
        if ( morton_delta( keys, n, i, i + ( l + t ) * dir ) > dmin )
            l += t;
    const SI j = i + l * dir;
    const int dnode = morton_delta( keys, n, i, j );
    SI s = 0, t = l;                                     // the split: the last position sharing more than `dnode` with `i`
    do {
        t = ( t + 1 ) / 2;
        if ( morton_delta( keys, n, i, i + ( s + t ) * dir ) > dnode )
            s += t;
    } while ( t > 1 );
    const SI gamma = i + s * dir + ( dir < 0 ? -1 : 0 );
    const SI first = dir > 0 ? i : j, last = dir > 0 ? j : i;
    const SI lc = first == gamma ? n - 1 + gamma : gamma, rc = last == gamma + 1 ? n - 1 + gamma + 1 : gamma + 1;
    beg[ i ] = TI( first );
    end[ i ] = TI( last + 1 );
    cl[ i ] = TI( lc );
    cr[ i ] = TI( rc );
    parent[ lc ] = TI( i );
    parent[ rc ] = TI( i );
}

/// the boxes, heights and record counts, from the leaves up ( `visits` zeroed before ), and the order's tensors. The
/// climbing thread holds its own child's box, reads the sibling's ( a seed's position for a single-seed leaf: nothing is
/// stored for those ). `height`: a node of at most `leaf` seeds counts as a leaf ( the walk stops there ), the root's is
/// the walk's depth. `cnt`: the records of the subtree the walk can reach ( 1 for a small node ), for the preorder.
template<int D,class TF,class TI,class TO>
__global__ void __launch_bounds__( BLOCK ) morton_up( SI n, SI leaf, Strided<TF,2> pos, const TI *vals, const TI *beg, const TI *end,
                                                     const TI *cl, const TI *cr, const TI *parent, unsigned *visits, double *box,
                                                     int *height, TI *cnt, StridedOut<TO,1> seed_indices, StridedOut<TO,1> rank_of, int *depth ) {
    const SI k = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( k >= n )
        return;
    const TI u = vals[ k ];
    seed_indices( k ) = TO( u );
    rank_of( SI( u ) ) = TO( k );
    double lo[ D ], hi[ D ];
    for ( int d = 0; d < D; ++d )
        lo[ d ] = hi[ d ] = double( pos( SI( u ), d ) );
    SI nd = n - 1 + k;
    int h = 1;
    TI c = 1;
    while ( nd != 0 ) {
        const SI child = nd;
        nd = SI( parent[ nd ] );
        __threadfence();                                 // ( this child's box, height and count, seen before the count )
        if ( atomicAdd( visits + nd, 1u ) == 0 )         // the sibling is not done: it will go on
            return;
        __threadfence();
        const SI a = SI( cl[ nd ] ), sib = a == child ? SI( cr[ nd ] ) : a;
        int sh_h = 1;
        TI sc = 1;
        if ( sib >= n - 1 ) {
            for ( int d = 0; d < D; ++d ) {
                const double v = double( pos( SI( vals[ sib - ( n - 1 ) ] ), d ) );
                lo[ d ] = fmin( lo[ d ], v ); hi[ d ] = fmax( hi[ d ], v );
            }
        } else {
            for ( int d = 0; d < D; ++d ) {              // ( `__ldcg`: past L1, written by another block )
                lo[ d ] = fmin( lo[ d ], __ldcg( box + ( 2 * sib ) * D + d ) );
                hi[ d ] = fmax( hi[ d ], __ldcg( box + ( 2 * sib + 1 ) * D + d ) );
            }
            sh_h = __ldcg( height + sib );
            sc = __ldcg( cnt + sib );
        }
        for ( int d = 0; d < D; ++d ) {
            box[ ( 2 * nd ) * D + d ] = lo[ d ]; box[ ( 2 * nd + 1 ) * D + d ] = hi[ d ];
        }
        const bool small = SI( end[ nd ] ) - SI( beg[ nd ] ) <= leaf;
        h = small ? 1 : 1 + ::max( h, sh_h );
        c = small ? 1 : 1 + c + sc;
        height[ nd ] = h;
        cnt[ nd ] = c;
    }
    *depth = h;
}

/// THE RECORDS, in PREORDER ( the layout of `Bsp2D.cuh`: a node's left child is the next record ), a thread per node of the
/// radix tree: only the nodes the walk reaches ( the root, and the children of a node of more than `leaf` seeds ) get one.
/// The preorder index climbs the parents: one per ancestor, plus the records of the left sibling at each right turn.
template<int D,class TF,class TI,class TO>
__global__ void __launch_bounds__( BLOCK ) morton_place( SI n, SI leaf, Strided<TF,2> pos, const TI *vals, const TI *beg, const TI *end,
                                                        const TI *cl, const TI *cr, const TI *parent, const double *box, const TI *cnt,
                                                        StridedOut<TO,1> obeg, StridedOut<TO,1> oend, StridedOut<TO,1> oleft,
                                                        StridedOut<TO,1> oright, StridedOut<TF,3> obox ) {
    const SI nd = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( nd >= 2 * n - 1 )
        return;
    auto size = [&]( SI x ) -> SI { return x >= n - 1 ? 1 : SI( end[ x ] ) - SI( beg[ x ] ); };
    auto count = [&]( SI x ) -> SI { return x >= n - 1 ? 1 : SI( cnt[ x ] ); };
    if ( nd != 0 && size( SI( parent[ nd ] ) ) <= leaf )
        return;
    SI id = 0;
    for ( SI x = nd; x != 0; ) {
        const SI p = SI( parent[ x ] );
        id += 1 + ( SI( cr[ p ] ) == x ? count( SI( cl[ p ] ) ) : 0 );
        x = p;
    }
    const bool is_leaf = nd >= n - 1;
    const SI b = is_leaf ? nd - ( n - 1 ) : SI( beg[ nd ] ), e = is_leaf ? b + 1 : SI( end[ nd ] );
    obeg( id ) = TO( b ); oend( id ) = TO( e );
    const bool big = e - b > leaf;
    oleft( id ) = big ? TO( id + 1 ) : TO( -1 );
    oright( id ) = big ? TO( id + 1 + count( SI( cl[ nd ] ) ) ) : TO( -1 );
    for ( int d = 0; d < D; ++d ) {
        const double l = is_leaf ? double( pos( SI( vals[ b ] ), d ) ) : box[ ( 2 * nd ) * D + d ];
        const double h = is_leaf ? l : box[ ( 2 * nd + 1 ) * D + d ];
        obox( id, 0, d ) = TF( l ); obox( id, 1, d ) = TF( h );
    }
}

/// THE BUILD ( see the header ). `positions`: `[ n, D ]` in the user's order; the outputs have `2 n - 1` nodes ( `max( 1, .. )` );
/// `depth`: one int, the walk's depth. `TI`: the index type of the work. Nothing is read back.
template<int D,class TI>
void build_morton_tree( const CudaQueue &queue, const auto &positions, SI leaf, auto &&seed_indices, auto &&rank_of,
                        auto &&node_begin, auto &&node_end, auto &&node_left, auto &&node_right, auto &&node_box, auto &&depth,
                        auto &allocator, int stop = 99 ) {
    using TF = std::remove_const_t<typename std::decay_t<decltype( positions )>::TF>;
    using TO = std::remove_const_t<typename std::decay_t<decltype( seed_indices )>::TF>;
    using TK = unsigned long long;
    const SI n = SI( positions.shape( 0 ) );
    if ( n == 0 )
        return;
    const SI nn = 2 * n - 1, nb_tiles = ( n + RADIX_TILE - 1 ) / RADIX_TILE, nb_hist = RADIX_BINS * nb_tiles;
    TK *keys[ 2 ] = { static_cast<TK *>( take( allocator, SI( sizeof( TK ) ) * n ) ), static_cast<TK *>( take( allocator, SI( sizeof( TK ) ) * n ) ) };
    TI *vals[ 2 ] = { static_cast<TI *>( take( allocator, SI( sizeof( TI ) ) * n ) ), static_cast<TI *>( take( allocator, SI( sizeof( TI ) ) * n ) ) };
    TI *hist = static_cast<TI *>( take( allocator, SI( sizeof( TI ) ) * nb_hist ) );
    TI *sums = static_cast<TI *>( take( allocator, SI( sizeof( TI ) ) * scan_sums_size( nb_hist ) ) );
    TI *ibeg = static_cast<TI *>( take( allocator, SI( sizeof( TI ) ) * n ) ), *iend = static_cast<TI *>( take( allocator, SI( sizeof( TI ) ) * n ) );
    TI *cl = static_cast<TI *>( take( allocator, SI( sizeof( TI ) ) * n ) ), *cr = static_cast<TI *>( take( allocator, SI( sizeof( TI ) ) * n ) );
    TI *parent = static_cast<TI *>( take( allocator, SI( sizeof( TI ) ) * nn ) );
    auto *visits = static_cast<unsigned *>( take( allocator, SI( sizeof( unsigned ) ) * n ) );
    auto *box = static_cast<double *>( take( allocator, SI( sizeof( double ) ) * 2 * D * nn ) );
    auto *height = static_cast<int *>( take( allocator, SI( sizeof( int ) ) * nn ) );
    TI *cnt = static_cast<TI *>( take( allocator, SI( sizeof( TI ) ) * nn ) );
    auto *bb = static_cast<TK *>( take( allocator, SI( sizeof( TK ) ) * 2 * D ) );
    if ( ! keys[ 0 ] || ! keys[ 1 ] || ! vals[ 0 ] || ! vals[ 1 ] || ! hist || ! sums || ! ibeg || ! iend || ! cl || ! cr || ! parent
         || ! visits || ! box || ! height || ! cnt || ! bb )
        return;
    const auto pos = strided( positions );

    // ---- 1. the keys
    launch_kernel( queue, &morton_bbox_init<D>, 1, 1, 0, bb );
    launch_kernel( queue, &morton_bbox<D,TF>, int( std::min<SI>( blocks_for( n ), 1024 ) ), BLOCK, 0, n, pos, bb );
    launch_kernel( queue, &morton_keys<D,TF,TI>, blocks_for( n ), BLOCK, 0, n, pos, ( const TK * ) bb, keys[ 0 ], vals[ 0 ] );

    if ( stop <= 1 ) return;                             // ( `stop`: timings of the stages )

    // ---- 2. the sort ( keys kept: the nodes read them )
    for ( int pass = 0; pass < 8; ++pass ) {
        const int src = pass & 1, dst = src ^ 1;
        launch_kernel( queue, &radix_count<TK,TI>, int( nb_tiles ), RADIX_BLOCK, 0, ( const TK * ) keys[ src ], n, pass * RADIX_BITS, nb_tiles, hist );
        exclusive_scan( queue, sums, ( const TI * ) hist, hist, nb_hist );
        launch_kernel( queue, &radix_scatter<TK,TI>, int( nb_tiles ), RADIX_BLOCK, 0, ( const TK * ) keys[ src ], ( const TI * ) vals[ src ],
                       keys[ dst ], vals[ dst ], n, pass * RADIX_BITS, nb_tiles, ( const TI * ) hist, true );
    }

    if ( stop <= 2 ) return;

    // ---- 3. the internal nodes, 4. the boxes from the leaves up
    if ( n > 1 )
        launch_kernel( queue, &morton_internal<TI>, blocks_for( n - 1 ), BLOCK, 0, n, ( const TK * ) keys[ 0 ], ibeg, iend, cl, cr, parent );
    if ( stop <= 3 ) return;
    zero_fill( queue, visits, SI( sizeof( unsigned ) ) * n );
    launch_kernel( queue, &morton_up<D,TF,TI,TO>, blocks_for( n ), BLOCK, 0, n, leaf, pos, ( const TI * ) vals[ 0 ], ( const TI * ) ibeg,
                   ( const TI * ) iend, ( const TI * ) cl, ( const TI * ) cr, ( const TI * ) parent, visits, box, height, cnt,
                   strided_out<TO,1>( seed_indices ), strided_out<TO,1>( rank_of ), reinterpret_cast<int *>( depth.data().raw ) );
    if ( stop <= 4 ) return;
    launch_kernel( queue, &morton_place<D,TF,TI,TO>, blocks_for( 2 * n - 1 ), BLOCK, 0, n, leaf, pos, ( const TI * ) vals[ 0 ], ( const TI * ) ibeg,
                   ( const TI * ) iend, ( const TI * ) cl, ( const TI * ) cr, ( const TI * ) parent, ( const double * ) box, ( const TI * ) cnt,
                   strided_out<TO,1>( node_begin ), strided_out<TO,1>( node_end ), strided_out<TO,1>( node_left ),
                   strided_out<TO,1>( node_right ), strided_out<TF,3>( node_box ) );
}

} // namespace sdot::gpu2d
