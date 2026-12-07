#pragma once

// =====================================================================================
// THE SEPARATION OF SCALES of a cloud of distinct positions ( `groups.find_groups`, the reference being `groups._separated_nodes` ):
// the nodes `C` of its single-linkage tree with `h( C ) <= kappa J( C )`, `h` the longest edge of the minimum spanning tree inside
// `C` ( its linkage height ) and `J` its distance to the rest ( the height at which it joins its parent ).
//
// The nodes are unique whatever the ties: `C` is a component of the graph of the edges `<= t` for `t` in `[ h, J )`. Only the
// short edges are needed:
//   1. THE NEAR NEIGHBOURS ( `K = 2 D + 1` per point, a k-d tree ) and their components; when there are several, an exact
//      spanning tree of the components on a sample of each ( Boruvka ): with the near-neighbour edges, a spanning tree whose
//      longest edge `L` bounds the longest one of the minimum spanning tree, so every join;
//   2. `T = kappa L`: a node has `h <= kappa J <= T`, so its points are ACTIVE ( their nearest neighbour within `T` ), and its edges
//      are those of the minimum spanning forest of the edges `<= T` ( Boruvka, cut at `T`: on the active points only );
//   3. KRUSKAL on that forest: a component that merges at `l` has `J = l` ( cut property ), its `h` the edge that made it;
//   4. the components `D` left at `T`: `J( D )` is their exact distance to the rest ( the shortest edge out, Boruvka's query ).
// The nodes are numbered by increasing join ( then smallest index ), each one's parent being the next node that holds it.
// =====================================================================================

#include "AtomicUnionFind.h"
#include "Boruvka.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace sdot {
namespace groups {

template<int D,bool FUSED>
class SeparatedNodes {
public:
    using Tree = KdTree<D,FUSED>;
    using Bor  = Boruvka<D,FUSED>;
    using Edge = typename Bor::Edge;

    /// the nodes of the `k` distinct positions `coord( i, c )` ( `k >= 3` ), separated by `kappa`. Written through
    /// `nearest_out( i, v )` ( the distance from position `i` to its nearest other one ) and `inner_out( i, a )` ( its innermost
    /// node, -1 ); the nodes in `parent` and `join`
    template<class Coord,class NearestOut,class InnerOut>
    SeparatedNodes( const CpuQueue &queue, SI k, const Coord &coord, double kappa, NearestOut &&nearest_out, InnerOut &&inner_out ) {
        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();
        auto lap = [&]( int i ) { auto t = clk::now(); times[ i ] = std::chrono::duration<double>( t - t0 ).count(); t0 = t; };

        // 1. the near neighbours, their components, the bound `L` of the joins
        const Tree tree( queue, k, coord );
        lap( 0 );
        const int K = int( std::min<SI>( k - 1, 2 * D + 1 ) );
        std::vector<std::int32_t> nb( k * K );
        std::vector<double> lk2( k ), nn2( k );
        par_for( queue, k, [&]( SI s ) {
            double d2[ 2 * D + 1 ];
            tree.knn( s, K, d2, nb.data() + s * K );
            lk2[ s ] = d2[ K - 1 ];
            nn2[ s ] = d2[ 0 ];
            nearest_out( tree.pts[ s ].id, std::sqrt( d2[ 0 ] ) );
        }, 512 );
        double L2 = *std::max_element( lk2.begin(), lk2.end() );
        lap( 1 );
        {
            const AtomicUnionFind ufk{ std::int32_t( k ) };
            par_for( queue, k, [&]( SI s ) {
                for ( int j = 0; j < K; ++j )
                    ufk.unite( std::int32_t( s ), nb[ s * K + j ] );
            }, 4096 );
            nb_components = 0;
            for ( SI s = 0; s < k; ++s )
                nb_components += ufk.is_root( std::int32_t( s ) );
            if ( nb_components > 1 )
                L2 = std::max( L2, sample_bound( queue, k, coord, tree, ufk ) );
        }
        const double T = kappa * std::sqrt( L2 );
        lap( 2 );

        // 2. the minimum spanning forest of the edges `<= T`, on the active points ( indexed by rank from now on )
        std::vector<std::int32_t> work;
        for ( SI s = 0; s < k; ++s )
            if ( std::sqrt( nn2[ s ] ) <= T )
                work.push_back( std::int32_t( s ) );
        std::vector<double>().swap( nn2 );
        const SI m = SI( work.size() );
        nb_active = m;
        std::vector<std::int32_t> rank_inner( m, -1 );
        if ( m ) {
            UnionFind uf{ std::int32_t( m ) };
            Bor bor( queue, tree, work, uf, nb.data(), K, lk2.data() );
            std::vector<Edge> edges;
            bor.forest( T, edges );
            nb_edges = SI( edges.size() );
            lap( 3 );

            // 3. Kruskal on the forest, by groups of equal lengths
            std::sort( edges.begin(), edges.end(), [&]( const Edge &x, const Edge &y ) { return bor.less( x, y ); } );
            UnionFind uk{ std::int32_t( m ) };
            std::vector<double> h( m, 0.0 );
            std::vector<std::int32_t> minid( m ), next_pt( m, -1 ), head_pt( m ), tail_pt( m ), head_nd( m, -1 ), tail_nd( m, -1 ), mark( m, -1 ), next_nd;
            for ( SI w = 0; w < m; ++w ) {
                minid[ w ] = tree.pts[ work[ w ] ].id;
                head_pt[ w ] = tail_pt[ w ] = std::int32_t( w );
            }
            auto report = [&]( std::int32_t r, double J ) {
                const std::int32_t id = std::int32_t( nodes.size() );
                nodes.push_back( { J, minid[ r ], -1 } );
                next_nd.push_back( -1 );
                for ( std::int32_t t = head_nd[ r ]; t >= 0; t = next_nd[ t ] )
                    nodes[ t ].parent = id;
                head_nd[ r ] = tail_nd[ r ] = id;
                for ( std::int32_t p = head_pt[ r ]; p >= 0; p = next_pt[ p ] )
                    rank_inner[ p ] = id;
                head_pt[ r ] = tail_pt[ r ] = -1;
            };
            auto splice = []( std::vector<std::int32_t> &nx, std::vector<std::int32_t> &hd, std::vector<std::int32_t> &tl, std::int32_t r, std::int32_t o ) {
                if ( hd[ o ] < 0 )
                    return;
                if ( hd[ r ] < 0 )
                    hd[ r ] = hd[ o ];
                else
                    nx[ tl[ r ] ] = hd[ o ];
                tl[ r ] = tl[ o ];
                hd[ o ] = tl[ o ] = -1;
            };
            for ( SI i = 0, g = 0; i < SI( edges.size() ); ++g ) {
                SI j = i;
                const double l = std::sqrt( edges[ i ].d2 );
                while ( j < SI( edges.size() ) && std::sqrt( edges[ j ].d2 ) == l )
                    ++j;
                for ( SI e = i; e < j; ++e )                    // ( the components before the group: their join is `l` )
                    for ( std::int32_t s : { edges[ e ].a, edges[ e ].b } ) {
                        const std::int32_t r = uk.find( bor.loc[ s ] );
                        if ( mark[ r ] == g )
                            continue;
                        mark[ r ] = std::int32_t( g );
                        if ( uk.size[ r ] > 1 && h[ r ] <= kappa * l )
                            report( r, l );
                    }
                for ( SI e = i; e < j; ++e ) {
                    const std::int32_t ra = uk.find( bor.loc[ edges[ e ].a ] ), rb = uk.find( bor.loc[ edges[ e ].b ] );
                    if ( ra == rb )
                        continue;
                    const std::int32_t r = uk.unite_roots( ra, rb ), o = r == ra ? rb : ra;
                    splice( next_pt, head_pt, tail_pt, r, o );
                    splice( next_nd, head_nd, tail_nd, r, o );
                    minid[ r ] = std::min( minid[ r ], minid[ o ] );
                    h[ r ] = l;
                }
                i = j;
            }
            std::vector<Edge>().swap( edges );
            lap( 4 );

            // 4. the components left: their distance to the rest ( `bor`'s components are the same sets )
            std::vector<std::int32_t> big, roots;
            for ( SI w = 0; w < m; ++w ) {
                const SI sz = uf.size[ bor.lab[ work[ w ] ] ];
                if ( sz > 1 && sz < k )
                    big.push_back( std::int32_t( w ) );
            }
            if ( ! big.empty() ) {
                tree.node_labels( queue, bor.lab.data(), bor.nlab );
                bor.shortest_out( big, std::numeric_limits<double>::infinity(), roots );
                for ( std::int32_t r : roots ) {
                    const Edge &b = bor.best[ r ];
                    if ( b.a < 0 )
                        continue;
                    const double J = std::sqrt( b.d2 );
                    const std::int32_t rk = uk.find( r );
                    if ( h[ rk ] <= kappa * J )
                        report( rk, J );
                }
            }
            lap( 5 );
        } else
            lap( 3 );

        // the numbering: by increasing join, then smallest index
        const SI na = SI( nodes.size() );
        std::vector<std::int32_t> order( na ), new_id( na );
        std::iota( order.begin(), order.end(), 0 );
        std::sort( order.begin(), order.end(), [&]( std::int32_t x, std::int32_t y ) {
            return nodes[ x ].join != nodes[ y ].join ? nodes[ x ].join < nodes[ y ].join : nodes[ x ].minid < nodes[ y ].minid;
        } );
        for ( SI i = 0; i < na; ++i )
            new_id[ order[ i ] ] = std::int32_t( i );
        parent.resize( na );
        join.resize( na );
        for ( SI i = 0; i < na; ++i ) {
            const Rec &nd = nodes[ order[ i ] ];
            join[ i ] = nd.join;
            parent[ i ] = nd.parent >= 0 ? new_id[ nd.parent ] : -1;
        }
        par_for( queue, k, [&]( SI s ) { inner_out( tree.pts[ s ].id, -1 ); }, 1 << 14 );
        for ( SI w = 0; w < m; ++w )
            if ( rank_inner[ w ] >= 0 )
                inner_out( tree.pts[ work[ w ] ].id, new_id[ rank_inner[ w ] ] );
        lap( 6 );
    }

    std::vector<std::int32_t> parent;               ///< per node: the next node that holds it, -1
    std::vector<double>       join;                 ///< per node: its distance to the rest
    SI                        nb_components = 0, nb_active = 0, nb_edges = 0;
    double                    times[ 7 ] = {};      ///< seconds: tree, near neighbours, bound, forest, Kruskal, last joins, numbering

private:
    struct Rec { double join; std::int32_t minid, parent; };
    std::vector<Rec> nodes;

    /// the square of the longest edge of an exact spanning tree of the components of `ufk` on a sample of each ( about
    /// `min( 256, k / 16 / nc )` points, one at least )
    template<class Coord>
    static double sample_bound( const CpuQueue &queue, SI k, const Coord &coord, const Tree &tree, const AtomicUnionFind &ufk ) {
        std::vector<std::int32_t> comp( k ), cnt( k, 0 ), size( k, 0 );
        par_for( queue, k, [&]( SI s ) { comp[ s ] = ufk.find( std::int32_t( s ) ); }, 1 << 14 );
        SI nc = 0;
        for ( SI s = 0; s < k; ++s )
            nc += ++size[ comp[ s ] ] == 1;
        const SI per = std::max<SI>( 1, std::min<SI>( 256, k / 16 / nc ) );
        std::vector<std::int32_t> pick, pick_comp;
        for ( SI s = 0; s < k; ++s ) {
            const std::int32_t c = comp[ s ];
            const SI step = std::max<SI>( 1, ( size[ c ] + per - 1 ) / per );
            if ( cnt[ c ]++ % step == 0 ) {
                pick.push_back( tree.pts[ s ].id );
                pick_comp.push_back( c );
            }
        }
        const Tree st( queue, SI( pick.size() ), coord, pick.data() );
        std::vector<std::int32_t> comp_of_id( k, -1 );        // ( the component of each picked position )
        for ( SI i = 0; i < SI( pick.size() ); ++i )
            comp_of_id[ pick[ i ] ] = pick_comp[ i ];
        UnionFind us{ std::int32_t( pick.size() ) };
        std::vector<std::int32_t> first( k, -1 );
        for ( SI t = 0; t < st.size(); ++t ) {
            const std::int32_t c = comp_of_id[ st.pts[ t ].id ];
            if ( first[ c ] < 0 )
                first[ c ] = std::int32_t( t );
            else
                us.unite_roots( us.find( first[ c ] ), us.find( std::int32_t( t ) ) );
        }
        std::vector<std::int32_t> all( st.size() );
        std::iota( all.begin(), all.end(), 0 );
        Bor bs( queue, st, all, us );
        std::vector<Edge> edges;
        bs.forest( std::numeric_limits<double>::infinity(), edges );
        double L2 = 0;
        for ( const Edge &e : edges )
            L2 = std::max( L2, e.d2 );
        return L2;
    }
};

/// the entry of `groups.find_groups`: `positions` `[ k, D ]`, `params = [ kappa ]`; out: `inner` `[ k ]`, `parent` and `join` the
/// first `count[ 0 ]` of `[ k ]`, `nearest` `[ k ]`, `count = [ nb nodes, nb components, nb active, nb edges ]`, `times` `[ 7 ]`
template<int D,bool FUSED>
void separated_nodes( const CpuQueue &queue, const auto &positions, const auto &params, auto &&inner, auto &&parent, auto &&join,
                      auto &&nearest, auto &&count, auto &&times ) {
    const SI k = SI( positions.shape( 0 ) );
    const SeparatedNodes<D,FUSED> sn( queue, k, [&]( SI i, int c ) { return double( positions( i, c ) ); }, double( params( 0 ) ),
                                      [&]( SI i, double v ) { nearest( i ) = v; }, [&]( SI i, std::int32_t a ) { inner( i ) = a; } );
    for ( SI i = 0; i < SI( sn.join.size() ); ++i ) {
        parent( i ) = sn.parent[ i ];
        join( i ) = sn.join[ i ];
    }
    count( 0 ) = SI( sn.join.size() );
    count( 1 ) = sn.nb_components;
    count( 2 ) = sn.nb_active;
    count( 3 ) = sn.nb_edges;
    for ( int i = 0; i < 7; ++i )
        times( i ) = sn.times[ i ];
}

} // namespace groups
} // namespace sdot
