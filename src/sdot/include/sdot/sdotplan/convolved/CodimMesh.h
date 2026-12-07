#pragma once

// `Convolved` of a codimension >= 1 mesh ( see `sdotplan/Convolved.h` ). Included at the end of `CodimMesh.h`.
#include <cmath>
#include <optional>
#include "../Convolved.h"

namespace sdot {
namespace sdotplan {

/// the same envelope, the width set to the stage: `rho exp( -d^2 / s^2 ) / ( sqrt( pi ) s )^k` ( `k` the codimension of M,
/// `CodimMesh::stage_norm`: every stage has the mass of the measure ) is the smoothing itself, nothing to compute. The last stage
/// ( `s = 0` ) is the measure, and the smallest scale of the continuation is `params( 0 )`, the width.
///
/// THE BLEND ( `params( 3 ) != 0`, the default ): each stage ALSO has a constant background on the box of the envelope, `conv_t`,
/// with `t |box| = T0 ( 2 s / diag ) mass( M )` ( `T0()` ). The smoothed stages are optimal in LAYERS as long as `s` is over about
/// `nu^2 / d` ( `nu` the length of M per seed, `d` the distance of the seeds to M: two seeds along a normal of M share the band
/// by a power line parallel to it, which costs less than sharing M by a line across it ), so the continuation has to go down to
/// widths of that order before the jump to the measure leaves no cell without M. On the way, the cells of the outer layers sit
/// in the tails of the gaussian: a narrower stage leaves them with no mass at all ( under `exp( -64 )` ), and Newton cannot move
/// them. The background keeps a little mass in every cell, small next to the band at every stage ( `2 T0 s / diag` of it ).

template<class... T>
struct Convolved<CodimMesh<T...>> {
    using Dist = CodimMesh<T...>;
    const Dist &dist;
    std::optional<Dist> current;
    static constexpr bool possible = true;
    /// `t |box| / mass( M )` at `s = diag / 2`: 10 for lines, 1 for surfaces ( their layers go at `nu^2 / d` with `nu = sqrt( area /
    /// n )`, wide: a strong background only slows the first stages -- the torus of the matrix, 2000 seeds: 114 Newton steps at 10,
    /// 73 at 1, and the mixed precision ran out of its 100 steps; 1e4 seeds around a circle stagnate at 1.07e-8 at 1, converge at 10 )
    double T0() const { return int( dist.m_simplices.shape( 1 ) ) == 2 ? 10.0 : 1.0; }

    Convolved( const Dist &dist ) : dist( dist ) {}

    /// the diagonal and the volume of the box of the envelope ( the root of its hierarchy ), the mass of M
    void box_and_mass( double &diag, double &vol, double &mass ) const {
        constexpr int D = Dist::ct_dim;
        diag = 0; vol = 1;
        for ( int c = 0; c < D; ++c ) {
            const double l = double( dist.bvh_hi( 0, c ) ) - double( dist.bvh_lo( 0, c ) );
            diag += l * l;
            vol *= l;
        }
        diag = std::sqrt( diag );
        mass = 0;
        const SI ne = SI( dist.m_simplices.shape( 0 ) );
        for ( SI e = 0; e < ne; ++e )
            mass += double( CodimMeasureDensity<Dist>{ &dist, e }.integrate_whole() );
    }

    const Dist &at( double s ) {
        if ( ! ( s > double( dist.params( 0 ) ) ) ) return dist;
        current.emplace( dist );
        current->conv_s = typename Dist::TF( s );
        current->whole = std::make_shared<std::vector<std::atomic<double>>>( std::size_t( dist.simplices.shape( 0 ) ) );   // ( a new width )
        for ( auto &v : *current->whole ) v.store( std::numeric_limits<double>::quiet_NaN(), std::memory_order_relaxed );
        if ( dist.blended() ) {
            double diag, vol, mass;
            box_and_mass( diag, vol, mass );
            current->conv_t = typename Dist::TF( T0() * 2 * s / diag * mass / vol );
        }
        return *current;
    }
    double min_scale( double ) const { return double( dist.params( 0 ) ); }
};

} // namespace sdotplan
} // namespace sdot
