#pragma once

#include <loom/support/common_macros.h> // HD

// =====================================================================================
// HOW THE CELL OF A MEMBER OF A GROUP MEETS ITS GROUP-MATES ( `groups.py`, `diagram/Common.h::group_plane` ), the same rule on
// the CPU ( `cell/Providers.h::ProviderBsp` ) and on the card ( `gpu/Cell2D.cuh::group_pass`, `gpu/Cell3D.cuh::group_pass3` ).
//
// The planes between two members are computed in the frame of their lowest common aggregate, and the tree's majorants only know
// the members' OUTER weights ( `W_root + s^2 v`, rounded ). A SMALL group ( `small_group` members at most ) cuts each member's
// cell by all its other members first, then walks the tree without them. A LARGE one ( a chain of close diracs ) cannot: N^2
// planes per diagram. Its members are met by the walk like any seed ( their plane read from the group, not the bisector of the
// rounded outer weights ), with a pruning whose roundings are on the side of "maybe". A member of a SITE of exact duplicates keeps
// the pre-pass: its site-mates' planes ( the fan of `dirs` ) are not bisectors of the positions.
// =====================================================================================

namespace sdot {

/// the largest group whose members are all cut first
inline constexpr int small_group = 64;

/// whether the cell of the member `k0` meets the other members of its group through the walk ( `false`: all of them first, or
/// not a member ). `next( k )`: the next member of the group of `k` ( a cycle, `k` itself when alone ); `in_dup_site`: `k0`'s
/// aggregate is a site of exact duplicates. Reads `next` at most `small_group` times.
template<class SI,class Next>
HD inline bool member_met_by_walk( SI k0, const Next &next, bool in_dup_site ) {
    SI j = next( k0 );
    for ( int c = 1; j != k0 && c < small_group; ++c )
        j = next( j );
    return j != k0 && ! in_dup_site;
}

} // namespace sdot
