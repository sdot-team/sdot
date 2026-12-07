#pragma once

#include "../cell/Providers.h"

namespace sdot {
namespace sdotplan {

/// THE STORAGE, ITS WEIGHTS FORGOTTEN: the cells of a diagram whose weights are all equal ( the first sweep of Newton ) by the tree
/// walked without majorants ( `Sweep::make_cell` ) -- the same planes, the same cells as the weighted walk, without its majorants
template<class PD>
struct UnweightedSeeds : PD {
    static constexpr bool has_weights = false;
    using TF = typename PD::TF;
    TF weight( SI ) const { return TF( 0 ); }
    template<class TK> auto provider( SI k0 ) const { return ProviderBsp<UnweightedSeeds,TK,PD::ct_dim,false,false>( *this, k0 ); }
};

} // namespace sdotplan
} // namespace sdot
