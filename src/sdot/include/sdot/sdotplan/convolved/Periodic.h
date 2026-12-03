#pragma once

// `Convolved` of a periodic distribution ( see `sdotplan/Convolved.h`, `Periodic.h` ): the distribution blurred by its own
// `Convolved`, then made periodic again with the same images. Included at the end of `Periodic.h`.
//
// The blur of the distribution itself is periodic when it knows how: an image whose side is a translation of the group blurs
// AROUND along that axis ( `Convolved<Image>::wrap_axes` ), and its stages tend to the constant of the torus. Otherwise its own
// blur, renormalized at its border: positive on its box, a continuation all the same.
#include <optional>
#include "../Convolved.h"

namespace sdot {

template<class Dist,class Shifts,class Linear> struct PeriodicDist;

namespace sdotplan {

template<class Dist,class Shifts,class Linear>
struct Convolved<PeriodicDist<Dist,Shifts,Linear>> {
    using PD = PeriodicDist<Dist,Shifts,Linear>;
    const PD &dist;
    Convolved<Dist> inner;
    std::optional<PD> current;
    static constexpr bool possible = Convolved<Dist>::possible;
    static constexpr bool ramps = requires( Convolved<Dist> &c ) { c.at( 0.0, 0.0 ); c.pixel(); };

    Convolved( const PD &dist ) : dist( dist ), inner( dist.dist ) {
        if constexpr ( requires { inner.wrap_axes( dist.shifts, dist.linear ); } )
            inner.wrap_axes( dist.shifts, dist.linear );
    }

    double min_scale( double s0 ) const { return inner.min_scale( s0 ); }

    const PD &at( double s ) {
        if ( s <= 0 ) return dist;
        current.emplace( PD{ inner.at( s ), dist.shifts, dist.linear } );
        return *current;
    }

    /// the jump continuation of an image ( `Solve.h`, the surprise ), when the distribution has one
    const PD &at( double s, double eps ) requires ramps {
        if ( ! ( s > 0 ) && ! ( eps > 0 ) ) return dist;
        current.emplace( PD{ inner.at( s, eps ), dist.shifts, dist.linear } );
        return *current;
    }
    double pixel() const requires ramps { return inner.pixel(); }
};

} // namespace sdotplan
} // namespace sdot
