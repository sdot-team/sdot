#pragma once

#include <loom/support/common_macros.h>
#include <loom/support/kernels/CpuQueue.h>

#include <algorithm>
#include <atomic>

namespace sdot {
namespace groups {

/// `f( i )` for `i` in `[ 0, n )` on the threads of `queue`, by chunks of `grain` taken in turn ( the costs of the items of the
/// separation of scales vary a lot: a k-d tree query in a cluster or in the open )
template<class F>
void par_for( const CpuQueue &queue, SI n, F &&f, SI grain = 1024 ) {
    const int nt = int( std::min<SI>( std::max( queue.nb_workers(), 1 ), ( n + grain - 1 ) / std::max<SI>( grain, 1 ) ) );
    if ( nt <= 1 ) {
        for ( SI i = 0; i < n; ++i )
            f( i );
        return;
    }
    std::atomic<SI> next{ 0 };
    queue.run_threads( nt, [&]( int ) {
        for ( SI b = next.fetch_add( grain ); b < n; b = next.fetch_add( grain ) )
            for ( SI i = b, e = std::min( n, b + grain ); i < e; ++i )
                f( i );
    } );
}

} // namespace groups
} // namespace sdot
