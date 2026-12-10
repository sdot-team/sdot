#pragma once

#include "bsp_build_level.h"
#include "BspWideReduce.h"
#include <algorithm>
#include <atomic>

namespace sdot {

// THE MAJORANTS OF EVERY NODE on fresh weights, on the CPU ( host code: it takes the `queue` ). Node `m` covers the seeds
// `[ begin( m ), end( m ) )` of `pos` / `w` ( the tree's order ) and gets `wa( m )` / `wb( m )`, by `bsp_weight_majorant`'s rule.
//
// A node costs its slice, and the slices of one level sum to the whole cloud: the root alone is as much work as a whole
// level. Dealt in contiguous ranges of nodes, the first worker got the root and the top levels -- 2.2e6 of the 3e6 seeds
// read at 2e5 seeds on 14 workers, 29 ms where the work is 3 ms ( 2026-12-08 ). So the nodes larger than a worker's share
// ( `total / ( 2 nt )` seeds ) are made one after the other, each one by every worker ( `BspWideReduce` ), and the others
// are taken in turn from a shared counter, a few at a time.
template<int D>
void bsp_refresh_majorants( const auto &queue, int nt, const auto &pos, const auto &w, SI nb_nodes,
                            const auto &begin, const auto &end, const auto &wa, const auto &wb ) {
    nt = std::max( nt, 1 );
    long long total = 0;
    for ( SI m = 0; m < nb_nodes; ++m )
        total += std::max<SI>( SI( end( m ) ) - SI( begin( m ) ), 0 );
    const long long wide = std::max<long long>( total / ( 2 * nt ), 4096 );

    auto empty = [&]( SI m ) {
        decltype( auto ) a = wa( m );
        for ( int d = 0; d < D; ++d )
            a( d ) = 0;
        wb( m ) = 0;
    };
    auto is_wide = [&]( SI m ) { return nt > 1 && SI( end( m ) ) - SI( begin( m ) ) > wide; };

    // ---- the wide nodes, every worker on each
    for ( SI m = 0; m < nb_nodes; ++m ) {
        if ( ! is_wide( m ) )
            continue;
        const SI b = SI( begin( m ) ), e = SI( end( m ) );
        decltype( auto ) a = wa( m );
        bsp_weight_majorant_with<D>( pos, w, b, e, a, wb( m ), BspWideReduce<DECAYED_TYPE_OF( queue )>{ queue, nt, b, e } );
    }

    // ---- the others, a few at a time from a shared counter
    constexpr SI chunk = 8;
    std::atomic<SI> next{ 0 };
    queue.run_threads( nt, [&]( int ) {
        for ( ;; ) {
            const SI m0 = next.fetch_add( chunk, std::memory_order_relaxed );
            if ( m0 >= nb_nodes )
                return;
            for ( SI m = m0; m < std::min( m0 + chunk, nb_nodes ); ++m ) {
                if ( is_wide( m ) )
                    continue;
                const SI b = SI( begin( m ) ), e = SI( end( m ) );
                if ( e <= b ) {
                    empty( m );
                    continue;
                }
                decltype( auto ) a = wa( m );
                bsp_weight_majorant<D>( pos, w, b, e, a, wb( m ) );
            }
        }
    } );
}

} // namespace sdot
