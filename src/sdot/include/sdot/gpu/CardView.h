#pragma once

// A TENSOR OF A CALL WITHOUT ITS CALL'S TYPE: a pointer, its byte strides and its extents, the element type and the rank in the
// type and nothing else. The heavy code of the card ( the solve, `Newton2D.cuh` ) is written against what a view offers
// ( `data().raw`, `_strides[ i ]`, `shape( i )`, `TF`, `ct_rank` ), and loom's views carry the call in their type ( the names of
// their axes, their static extents ): instantiated on them, the solve was compiled again for every call that differed by an axis
// name. Instantiated on `CView`, it is compiled once per dimension, density and precision ( `CardSolveArgs.h` ).
//
// `present`: an argument of the call may be absent ( loom's `NoneTensor`: no periodicity, no groups, no history of the weights ); a
// `CView` of it is there with `present == false`, and the code reads it under `present( v )` ( below ), which says `true` for any
// loom view that has data and `false` for one that has none -- the same code serves both.

#include <loom/support/common_macros.h>
#include <loom/support/common_types.h>
#include <loom/support/Ct.h>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace sdot::gpu2d {

template<class T,int N>
struct CView {
    using TF = T;
    static constexpr int  ct_rank  = N;
    static constexpr bool is_valid = true;               ///< ( a history of the weights may be absent: see `present` )

    struct Data { T *raw; };
    struct Strides {
        SI s[ N > 0 ? N : 1 ];
        HD SI operator[]( auto i ) const { return s[ int( i ) ]; }
    };

    T      *raw     = nullptr;
    Strides _strides{};
    SI      extents[ N > 0 ? N : 1 ] = {};
    bool    present = false;

    HD Data data() const { return { raw }; }
    HD SI   shape( auto i ) const { return extents[ int( i ) ]; }
};

/// whether the argument `v` is there: a `CView` says it, a loom view with data is, one without ( `NoneTensor` ) is not
template<class V>
HD bool present( const V &v ) {
    if constexpr ( requires { v.present; } )
        return v.present;
    else if constexpr ( requires { v.data().raw; } )
        return true;
    else
        return false;
}

/// the `CView< T, rank >` of a loom view ( or of an absent one: `present == false` ). `T` is the element type the heavy code is
/// built for; the view's must have its size ( `long` and `long long` are the same 64 bits )
template<class T,class View>
CView<T,std::decay_t<View>::ct_rank> cview( const View &v ) {
    constexpr int N = std::decay_t<View>::ct_rank;
    CView<T,N> res;
    if constexpr ( requires { v.data().raw; } ) {
        using E = std::remove_const_t<typename std::decay_t<View>::TF>;
        static_assert( sizeof( E ) == sizeof( T ) && std::is_floating_point_v<E> == std::is_floating_point_v<T>,
                       "sdot: a tensor of the card's call has not the element type its heavy unit was built for ( `CardSolveArgs.h` )" );
        res.raw = reinterpret_cast<T *>( const_cast<E *>( v.data().raw ) );
        [&]<int... I>( std::integer_sequence<int,I...> ) {
            ( ( res._strides.s[ I ] = SI( v._strides[ Ct<int,I>() ] ), res.extents[ I ] = SI( v.shape( Ct<int,I>() ) ) ), ... );
        }( std::make_integer_sequence<int,N>() );
        res.present = true;
    }
    return res;
}

/// ... with the element type of the view ( the density's tensors: their types are the call's, `SdotPlanNd.card_density_call` )
template<class View>
auto cview( const View &v ) {
    return cview<std::remove_const_t<typename std::decay_t<View>::TF>>( v );
}

} // namespace sdot::gpu2d
