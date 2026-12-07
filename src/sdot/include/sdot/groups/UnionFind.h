#pragma once

#include <cstdint>
#include <numeric>
#include <vector>

namespace sdot {
namespace groups {

/// DISJOINT SETS of `[ 0, n )`, by size, with path halving. `root_of` reads without writing ( for several threads at once,
/// between two series of `unite` ).
class UnionFind {
public:
    explicit UnionFind( std::int32_t n ) : parent( n ), size( n, 1 ) { std::iota( parent.begin(), parent.end(), 0 ); }

    std::int32_t find( std::int32_t i ) {
        while ( parent[ i ] != i ) {
            parent[ i ] = parent[ parent[ i ] ];
            i = parent[ i ];
        }
        return i;
    }

    std::int32_t root_of( std::int32_t i ) const {
        while ( parent[ i ] != i )
            i = parent[ i ];
        return i;
    }

    /// the root of the union of the sets of roots `a != b` ( the larger one, the smaller index between equals )
    std::int32_t unite_roots( std::int32_t a, std::int32_t b ) {
        if ( size[ a ] < size[ b ] || ( size[ a ] == size[ b ] && b < a ) )
            std::swap( a, b );
        parent[ b ] = a;
        size[ a ] += size[ b ];
        return a;
    }

    std::vector<std::int32_t> parent, size;
};

} // namespace groups
} // namespace sdot
