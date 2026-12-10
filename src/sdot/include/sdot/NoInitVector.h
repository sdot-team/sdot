#pragma once

#include <memory>
#include <utility>
#include <vector>

namespace sdot {

/// an allocator that leaves its values uninitialized: a buffer of a few hundred megabytes is then neither zeroed by one thread
/// nor committed where it is never written ( the threads that fill it first place its pages )
template<class V>
struct NoInitAlloc : std::allocator<V> {
    template<class U> struct rebind { using other = NoInitAlloc<U>; };
    NoInitAlloc() = default;
    template<class U> NoInitAlloc( const NoInitAlloc<U> & ) {}
    template<class U> void construct( U *p ) noexcept { ::new( static_cast<void *>( p ) ) U; }
    template<class U, class... A> void construct( U *p, A &&...a ) { ::new( static_cast<void *>( p ) ) U( std::forward<A>( a )... ); }
};
template<class V> using NoInitVector = std::vector<V, NoInitAlloc<V>>;

} // namespace sdot
