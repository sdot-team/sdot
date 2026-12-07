#pragma once

#include <atomic>
#include <cstdint>
#include <memory>

namespace sdot {
namespace groups {

/// DISJOINT SETS of `[ 0, n )` for several threads at once: a set is linked under the one of smaller index ( no cycle ), the
/// paths halved by compare-and-swap ( a parent replaced by an ancestor: still a path to the root ). The root of a set is its
/// smallest index.
class AtomicUnionFind {
public:
    explicit AtomicUnionFind( std::int32_t n ) : parent( new std::atomic<std::int32_t>[ n ] ) {
        for ( std::int32_t i = 0; i < n; ++i )
            parent[ i ].store( i, std::memory_order_relaxed );
    }

    std::int32_t find( std::int32_t x ) const {
        while ( true ) {
            std::int32_t p = parent[ x ].load( std::memory_order_relaxed );
            if ( p == x )
                return x;
            const std::int32_t g = parent[ p ].load( std::memory_order_relaxed );
            if ( g == p )
                return p;
            parent[ x ].compare_exchange_weak( p, g, std::memory_order_relaxed );
            x = g;
        }
    }

    void unite( std::int32_t a, std::int32_t b ) const {
        while ( true ) {
            a = find( a );
            b = find( b );
            if ( a == b )
                return;
            if ( a < b )
                std::swap( a, b );
            std::int32_t e = a;
            if ( parent[ a ].compare_exchange_strong( e, b, std::memory_order_relaxed ) )
                return;
        }
    }

    bool is_root( std::int32_t i ) const { return parent[ i ].load( std::memory_order_relaxed ) == i; }

private:
    std::unique_ptr<std::atomic<std::int32_t>[]> parent;
};

} // namespace groups
} // namespace sdot
