#pragma once

#include <loom/support/common_macros.h>
#include <vector>

namespace sdot {

/// A REDUCTION over the slice `[ b, e )` dealt to `nt` workers of `queue`: each one runs `step( acc, k )` over its contiguous
/// part, from its own copy of `acc`, and the parts are merged IN THEIR ORDER ( `merge( acc, part )` ). The same call as
/// `BspSerialReduce`, for a node of the tree too large for one worker ( `bsp_refresh_majorants.h` ). Host only.
template<class Queue>
struct BspWideReduce {
    template<class Acc>
    Acc operator()( Acc acc, const auto &step, const auto &merge ) const {
        std::vector<Acc> parts( nt, acc );
        queue.run_threads( nt, [&]( int t ) {
            const SI k0 = b + SI( ( long long )( e - b ) * t / nt ), k1 = b + SI( ( long long )( e - b ) * ( t + 1 ) / nt );
            for ( SI k = k0; k < k1; ++k )
                step( parts[ t ], k );
        } );
        for ( int t = 0; t < nt; ++t )
            merge( acc, parts[ t ] );
        return acc;
    }

    const Queue &queue;
    int          nt;
    SI           b, e;
};

} // namespace sdot
