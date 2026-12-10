#pragma once

#include <loom/support/common_macros.h>

namespace sdot {

/// A REDUCTION over the slice `[ b, e )` in one sweep, in order: `reduce( acc, step, merge )` runs `step( acc, k )` for each
/// `k` and gives `acc` back ( `merge` is not needed: there is one part ). The per-node rule of `bsp_weight_majorant_with`
/// goes through it; `BspWideReduce` deals the same slice to several workers.
struct BspSerialReduce {
    template<class Acc>
    HD Acc operator()( Acc acc, const auto &step, const auto & ) const {
        for ( SI k = b; k < e; ++k )
            step( acc, k );
        return acc;
    }

    SI b, e;
};

} // namespace sdot
