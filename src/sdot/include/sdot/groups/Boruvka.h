#pragma once

#include "KdTree.h"
#include "UnionFind.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace sdot {
namespace groups {

/// BORUVKA on some points of a k-d tree ( `SeparatedNodes` ): the minimum spanning forest of their edges up to a length, from
/// components given by a `UnionFind` over the points, and the shortest edge out of each component.
///
/// The points are `work` ( slots of the tree ); everything is indexed by their rank in it ( the `UnionFind` too ), but `lab`,
/// the root of each slot ( -1 for the slots out of `work` ). The shortest edge out of a component is the smallest, over its
/// points, of the nearest point of another component:
///   * read first in the point's list of near neighbours when there is one ( `nb`, `K` slots per slot by increasing distance,
///     `lk2` the square of the last ): the first entry of another component is the exact nearest one, since every closer point
///     is in the list. A point whose list holds its own component only has none closer than `lk2`;
///   * otherwise a query of the tree, bounded by the best edge of the component found so far, that skips the nodes whose points
///     are all in the component ( `nlab` ). One point per component first ( its bound is then that of the others ).
/// A point out of `work` is another component for every point ( a near neighbour out of `work` is beyond any cut asked ). Ties
/// between equal lengths are broken by the indices of the points ( `id`s ): the forest does not depend on the threads.
template<int D,bool FUSED>
class Boruvka {
public:
    using Tree = KdTree<D,FUSED>;
    struct Edge { double d2; std::int32_t a, b; };            ///< `dist2` and two slots ( `a` in the component, `b` out )

    Boruvka( const CpuQueue &queue, const Tree &tree, const std::vector<std::int32_t> &work, UnionFind &uf, const std::int32_t *nb = nullptr,
             int K = 0, const double *lk2 = nullptr )
        : queue( queue ), tree( tree ), work( work ), uf( uf ), nb( nb ), K( K ), lk2( lk2 ), lab( tree.size(), -1 ), loc( tree.size(), -1 ),
          best( work.size() ), stamp( work.size(), -1 ) {
        par_for( queue, SI( work.size() ), [&]( SI w ) { loc[ work[ w ] ] = std::int32_t( w ); }, 1 << 14 );
        relabel( nullptr );
    }

    /// `lab` of the points of `sel` ( ranks; all when null ) from `uf` ( whose paths are compressed )
    void relabel( const std::vector<std::int32_t> *sel ) {
        const SI n = sel ? SI( sel->size() ) : SI( work.size() );
        tmp.resize( n );
        par_for( queue, n, [&]( SI j ) { tmp[ j ] = uf.root_of( sel ? ( *sel )[ j ] : std::int32_t( j ) ); }, 1 << 12 );
        par_for( queue, n, [&]( SI j ) {
            const std::int32_t w = sel ? ( *sel )[ j ] : std::int32_t( j );
            uf.parent[ w ] = tmp[ j ];
            lab[ work[ w ] ] = tmp[ j ];
        }, 1 << 12 );
    }

    /// appends to `edges` the minimum spanning forest of the components of the points by the edges of length
    /// `sqrt( d2 ) <= cut`. The components that end with no such edge out are left in `uf` as they are
    void forest( double cut, std::vector<Edge> &edges ) {
        const double cut2 = std::isfinite( cut ) ? cut * cut * ( 1 + 1e-12 ) : INF;
        std::vector<Edge> chosen;
        std::vector<std::int32_t> alive( work.size() ), roots, keep;
        std::iota( alive.begin(), alive.end(), 0 );
        while ( ! alive.empty() ) {
            tree.node_labels( queue, lab.data(), nlab );
            shortest_out( alive, cut2, roots );
            chosen.clear();
            for ( std::int32_t r : roots )
                if ( best[ r ].a >= 0 && std::sqrt( best[ r ].d2 ) <= cut )
                    chosen.push_back( best[ r ] );
            if ( chosen.empty() )
                break;
            std::sort( chosen.begin(), chosen.end(), [&]( const Edge &x, const Edge &y ) { return less( x, y ); } );
            for ( const Edge &e : chosen ) {
                const std::int32_t ra = uf.find( loc[ e.a ] ), rb = uf.find( loc[ e.b ] );
                if ( ra == rb )
                    continue;
                uf.unite_roots( ra, rb );
                edges.push_back( e );
            }
            // the components with no edge out are done ( none other is within `cut` of them either )
            for ( std::int32_t r : roots )
                stamp[ r ] = best[ r ].a >= 0 && std::sqrt( best[ r ].d2 ) <= cut ? -2 : -3;
            keep.clear();
            for ( std::int32_t w : alive )
                if ( stamp[ lab[ work[ w ] ] ] == -2 )
                    keep.push_back( w );
            for ( std::int32_t r : roots )
                stamp[ r ] = -1;
            std::swap( alive, keep );
            relabel( &alive );                              // ( the labels of the points still at work: the others did not move )
        }
    }

    /// `best[ r ]` for the roots `r` of the points `sel` ( ranks, listed in `roots` ): the shortest edge out of each, of
    /// `dist2 <= cut2` ( `a < 0`: none ). `lab` and `nlab` have to be those of `uf`
    void shortest_out( const std::vector<std::int32_t> &sel, double cut2, std::vector<std::int32_t> &roots ) {
        const SI nw = SI( sel.size() );
        roots.clear();
        for ( std::int32_t w : sel ) {
            const std::int32_t r = lab[ work[ w ] ];
            if ( stamp[ r ] != -1 )
                continue;
            stamp[ r ] = 0;
            roots.push_back( r );
            best[ r ] = { cut2, -1, -1 };
        }
        for ( std::int32_t r : roots )
            stamp[ r ] = -1;
        cand.resize( nw );
        // the lists of near neighbours
        par_for( queue, nw, [&]( SI j ) {
            const std::int32_t s = work[ sel[ j ] ], own = lab[ s ];
            cand[ j ] = { INF, -1, -1 };
            if ( ! nb )
                return;
            for ( int i = 0; i < K; ++i ) {
                const std::int32_t q = nb[ SI( s ) * K + i ];
                if ( lab[ q ] != own ) {
                    cand[ j ] = { Tree::dist2( tree.pts[ s ].x, tree.pts[ q ].x ), s, q };
                    return;
                }
            }
        }, 1 << 12 );
        reduce( nullptr, nw );
        // the tree: one point per component first, then the others whose list does not rule them out
        std::vector<std::int32_t> &first = pend[ 0 ], &rest = pend[ 1 ];
        first.clear();
        rest.clear();
        for ( SI j = 0; j < nw; ++j ) {
            if ( cand[ j ].a >= 0 )
                continue;
            const std::int32_t s = work[ sel[ j ] ], r = lab[ s ];
            if ( nb && lk2[ s ] > best[ r ].d2 )
                continue;
            if ( stamp[ r ] == -1 ) {
                stamp[ r ] = 0;
                first.push_back( std::int32_t( j ) );
            } else
                rest.push_back( std::int32_t( j ) );
        }
        for ( std::int32_t j : first )
            stamp[ lab[ work[ sel[ j ] ] ] ] = -1;
        for ( int pass = 0; pass < 2; ++pass ) {
            const std::vector<std::int32_t> &P = pend[ pass ];
            par_for( queue, SI( P.size() ), [&]( SI i ) {
                const std::int32_t j = P[ i ], s = work[ sel[ j ] ], r = lab[ s ];
                if ( pass && nb && lk2[ s ] > best[ r ].d2 )
                    return;
                double bd2 = best[ r ].d2;
                std::int32_t bid = std::numeric_limits<std::int32_t>::max(), bs = -1;
                tree.nearest_other( tree.pts[ s ].x, r, lab.data(), nlab.data(), bd2, bid, bs );
                if ( bs >= 0 )
                    cand[ j ] = { bd2, s, bs };
            }, pass ? 256 : 16 );
            reduce( &P, SI( P.size() ) );
        }
    }

    /// whether edge `x` is shorter than `y` ( then by the ids of their ends )
    bool less( const Edge &x, const Edge &y ) const {
        if ( x.d2 != y.d2 )
            return x.d2 < y.d2;
        const std::int32_t xa = tree.pts[ x.a ].id, xb = tree.pts[ x.b ].id, ya = tree.pts[ y.a ].id, yb = tree.pts[ y.b ].id;
        const std::int32_t x0 = std::min( xa, xb ), x1 = std::max( xa, xb ), y0 = std::min( ya, yb ), y1 = std::max( ya, yb );
        return x0 != y0 ? x0 < y0 : x1 < y1;
    }

    const CpuQueue                  &queue;
    const Tree                      &tree;
    const std::vector<std::int32_t> &work;          ///< the points ( slots ), by rank
    UnionFind                       &uf;            ///< over the ranks
    const std::int32_t              *nb;
    int                              K;
    const double                    *lk2;
    std::vector<std::int32_t>        lab, nlab;     ///< per slot, the rank of its root ( -1 out of `work` ); per node, the common one ( -1 )
    std::vector<std::int32_t>        loc;           ///< per slot, its rank ( -1 out of `work` )
    std::vector<Edge>                best;          ///< per root: the shortest edge out found ( `shortest_out` )

private:
    static constexpr double INF = std::numeric_limits<double>::infinity();

    /// `best` updated by the candidates `cand[ sel[ i ] ]` ( `cand[ i ]` when `sel` is null ), `i < n`
    void reduce( const std::vector<std::int32_t> *sel, SI n ) {
        for ( SI i = 0; i < n; ++i ) {
            const Edge &c = cand[ sel ? ( *sel )[ i ] : i ];
            if ( c.a < 0 )
                continue;
            Edge &b = best[ lab[ c.a ] ];
            if ( b.a < 0 ? c.d2 <= b.d2 : less( c, b ) )
                b = c;
        }
    }

    std::vector<std::int32_t> stamp;                ///< per root: -1, or a mark during a pass
    std::vector<Edge>         cand;                 ///< per point of a `shortest_out`: its nearest point of another component
    std::vector<std::int32_t> pend[ 2 ], tmp;
};

} // namespace groups
} // namespace sdot
