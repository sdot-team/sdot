#pragma once

// THE PATH OF A MESH, host code shared by the CPU ( `Convolved< Mesh >`, `convolved/Mesh.h` ) and the card ( `gpu/DensityHost2D.cuh` ).
//
// A mesh has no grid to blur on. Its stages are the MIXTURE
//
//     rho_s = ( 1 - t ) A_k rho + t c 1_H,
//
//   * `A_k` the corner averages ( `CornerAverages.h` ): the density spread on its own mesh, the mass and the positivity kept, `A_0`
//     the density itself;
//   * `H` the CONVEX ENVELOPE of its support, which Python stores with the mesh ( `envelope_data`, `distributions/Mesh.py`: the
//     convex hull of the simplices with mass, the box of the mesh under a periodicity, covered by simplices with their own
//     hierarchy; nothing when the support is convex ), `c` the constant of the same mass. A seed in a hole or in a concavity has
//     no mass at any `k`, and has some as soon as `t > 0`.
//
// One parameter drives both, the width `s` of the solver's ladder ( `Solve.h`, the card's `Newton2D.cuh` ): with `s_ref` half the
// diameter of the box of the mesh, `k0` the first power of 2 whose spread density is under `flatness` times its mean, and
// `L = max( log( k0 + 1 ), log( 1 / t_min ) )` ( the second with an envelope only ),
//
//     sigma = rate log( s_ref / s ) in [ 0, L ],      k = ( k0 + 1 )^( 1 - sigma / L ) - 1,      t = t_min^( sigma / L ).
//
// `s >= s_ref` is the flat start ( `k0`, `t = 1`: uniform on `H` ), `s_min = s_ref e^{-L / rate}` ( `min_scale` ) the narrowest stage ( `k = 0`,
// `t = t_min` ), `s = 0` the mesh itself, at no cost. A stage is the SAME `Mesh` type: the union of the mesh and of `H`, built once
// ( overlapping simplices only add up: the pieces, the facets and the moments sum them ), with the values of the stage.
//
// The path is host code shared by the CPU ( `Convolved< Mesh >`, on the views of the call ) and the card ( `gpu/DensityHost2D.cuh`,
// `MeshDensityHostT`, on host copies of its buffers ): `MeshPath` gives the values of a stage, `MeshEnvelope` reads what Python
// packed, `MeshUnion` builds the union.
#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <utility>
#include <vector>
#include "../../CornerAverages.h"

namespace sdot {
namespace sdotplan {

/// a matrix `[ rows, cols ]` of host memory, row by row: what `MeshPath` reads on the card's host copies
template<class T>
struct FlatMatrix {
    const T *p    = nullptr;
    SI       rows = 0, cols = 0;
    T  operator()( SI i, SI j ) const { return p[ i * cols + j ]; }
    SI shape( int d ) const { return d ? cols : rows; }
};

/// THE CONVEX ENVELOPE of a mesh, as Python packs it into ONE array of reals ( `Mesh._envelope_data` ):
///
///     [ fill, Nh, H, Bh, nodes [ Nh, D ], simplices [ H, D + 1 ], grads [ H, D + 1, D ], bvh_lo [ Bh, D ], bvh_hi [ Bh, D ], bvh_links [ Bh, 4 ] ]
///
/// `H = 0`: no envelope ( a convex support ). `fill` is the volume of the mesh over that of the envelope: `c = fill * mean`, the mean
/// being the mass over the volume of the mesh -- exact for the mesh, and for the copies of a periodicity ( `Mesh.periodized` ) the
/// density of the repeated box.
template<int D>
struct MeshEnvelope {
    static constexpr int K = D + 1;
    double              fill = 1;
    SI                  Nh = 0, H = 0, Bh = 0;
    std::vector<double> nodes, grads, lo, hi;
    std::vector<SI>     sx, links;

    MeshEnvelope() = default;

    /// `data( i )`, `i` in `[ 0, size )`
    template<class Data>
    MeshEnvelope( const Data &data, SI size ) {
        if ( size < 4 )
            return;
        fill = double( data( 0 ) );
        Nh = SI( double( data( 1 ) ) ); H = SI( double( data( 2 ) ) ); Bh = SI( double( data( 3 ) ) );
        if ( size < 4 + Nh * D + H * K + H * K * D + 2 * Bh * D + 4 * Bh ) { Nh = H = Bh = 0; return; }
        SI o = 4;
        auto take = [&]( auto &v, SI n ) {
            v.resize( PI( n ) );
            for ( SI i = 0; i < n; ++i ) v[ PI( i ) ] = typename std::decay_t<decltype( v )>::value_type( double( data( o + i ) ) );
            o += n;
        };
        take( nodes, Nh * D ); take( sx, H * K ); take( grads, H * K * D ); take( lo, Bh * D ); take( hi, Bh * D ); take( links, Bh * 4 );
    }
};

/// THE UNION of a mesh and of its envelope, flat ( row by row ): the nodes of the mesh then those of the envelope, the same for the
/// simplices ( the envelope's renumbered ), their gradients and corner weights, and ONE hierarchy whose root has the two as children
/// ( the mesh's from node 1, the envelope's after it; the leaves of the envelope range over its simplices, after the mesh's )
template<int D>
struct MeshUnion {
    static constexpr int K = D + 1;
    SI                  N = 0, E = 0, B = 0;             ///< nodes, simplices, nodes of the hierarchy of the union
    std::vector<double> nodes, grads, weights, lo, hi;
    std::vector<SI>     sx, links;

    /// `node( n, c )`, `simplex( e, i )`, `grad( e, i, c )`, `weight( e, i )`, `box_lo( n, c )`, `box_hi( n, c )`, `link( n, j )`:
    /// the mesh, `N0` nodes, `E0` simplices, `B0` nodes of hierarchy
    void build( SI N0, SI E0, SI B0, auto &&node, auto &&simplex, auto &&grad, auto &&weight, auto &&box_lo, auto &&box_hi,
                auto &&link, const MeshEnvelope<D> &env ) {
        N = N0 + env.Nh; E = E0 + env.H; B = 1 + B0 + env.Bh;
        nodes.resize( PI( N * D ) );
        for ( SI n = 0; n < N0; ++n ) for ( int c = 0; c < D; ++c ) nodes[ PI( n * D + c ) ] = double( node( n, c ) );
        for ( SI n = 0; n < env.Nh * D; ++n ) nodes[ PI( N0 * D + n ) ] = env.nodes[ PI( n ) ];
        sx.resize( PI( E * K ) );
        grads.resize( PI( E * K * D ) );
        weights.resize( PI( E * K ) );
        for ( SI e = 0; e < E0; ++e )
            for ( int i = 0; i < K; ++i ) {
                sx[ PI( e * K + i ) ] = SI( simplex( e, i ) );
                weights[ PI( e * K + i ) ] = double( weight( e, i ) );
                for ( int c = 0; c < D; ++c ) grads[ PI( ( e * K + i ) * D + c ) ] = double( grad( e, i, c ) );
            }
        double fact = 1;
        for ( int i = 2; i <= D; ++i ) fact *= i;
        for ( SI h = 0; h < env.H; ++h ) {
            const SI e = E0 + h;
            for ( int i = 0; i < K; ++i ) {
                sx[ PI( e * K + i ) ] = N0 + env.sx[ PI( h * K + i ) ];
                for ( int c = 0; c < D; ++c ) grads[ PI( ( e * K + i ) * D + c ) ] = env.grads[ PI( ( h * K + i ) * D + c ) ];
            }
            // ( `|e| / ( D + 1 )`: the volume from the edges of the simplex )
            double a[ D ][ D ];
            const SI p0 = env.sx[ PI( h * K ) ];
            for ( int r = 0; r < D; ++r )
                for ( int c = 0; c < D; ++c )
                    a[ r ][ c ] = env.nodes[ PI( env.sx[ PI( h * K + r + 1 ) ] * D + c ) ] - env.nodes[ PI( p0 * D + c ) ];
            const double det = D == 2 ? a[ 0 ][ 0 ] * a[ 1 ][ 1 ] - a[ 0 ][ 1 ] * a[ 1 ][ 0 ]
                                      : a[ 0 ][ 0 ] * ( a[ 1 ][ 1 ] * a[ D - 1 ][ D - 1 ] - a[ 1 ][ D - 1 ] * a[ D - 1 ][ 1 ] )
                                      - a[ 0 ][ 1 ] * ( a[ 1 ][ 0 ] * a[ D - 1 ][ D - 1 ] - a[ 1 ][ D - 1 ] * a[ D - 1 ][ 0 ] )
                                      + a[ 0 ][ D - 1 ] * ( a[ 1 ][ 0 ] * a[ D - 1 ][ 1 ] - a[ 1 ][ 1 ] * a[ D - 1 ][ 0 ] );
            for ( int i = 0; i < K; ++i ) weights[ PI( e * K + i ) ] = std::fabs( det ) / fact / K;
        }

        // the hierarchy: the root, the mesh's from 1, the envelope's from `1 + B0`
        lo.resize( PI( B * D ) );
        hi.resize( PI( B * D ) );
        links.resize( PI( B * 4 ) );
        for ( int c = 0; c < D; ++c ) { lo[ PI( c ) ] = 1e300; hi[ PI( c ) ] = -1e300; }
        auto put = [&]( SI dst, double l, double h, int c ) {
            lo[ PI( dst * D + c ) ] = l; hi[ PI( dst * D + c ) ] = h;
            lo[ PI( c ) ] = std::min( lo[ PI( c ) ], l ); hi[ PI( c ) ] = std::max( hi[ PI( c ) ], h );
        };
        for ( SI n = 0; n < B0; ++n ) {
            for ( int c = 0; c < D; ++c ) put( 1 + n, double( box_lo( n, c ) ), double( box_hi( n, c ) ), c );
            for ( int j = 0; j < 4; ++j ) {
                const SI l = SI( link( n, j ) );
                links[ PI( ( 1 + n ) * 4 + j ) ] = j < 2 && l >= 0 ? l + 1 : l;
            }
        }
        for ( SI n = 0; n < env.Bh; ++n ) {
            for ( int c = 0; c < D; ++c ) put( 1 + B0 + n, env.lo[ PI( n * D + c ) ], env.hi[ PI( n * D + c ) ], c );
            for ( int j = 0; j < 4; ++j ) {
                const SI l = env.links[ PI( n * 4 + j ) ];
                links[ PI( ( 1 + B0 + n ) * 4 + j ) ] = j < 2 ? ( l >= 0 ? l + 1 + B0 : l ) : l + E0;
            }
        }
        links[ 0 ] = 1; links[ 1 ] = 1 + B0; links[ 2 ] = 0; links[ 3 ] = E;
    }
};

/// THE PATH OF A MESH ( see the head of the file ): `( k, t )` at a width, and the values of the stage. `nodes( n, c )`,
/// `simplices( e, i )`, `values( e, i )` ( DG1 ) are read where they are; `H` the simplices of the envelope, `fill` its `fill`.
/// What it needs is computed at the first question ( `min_scale`, a stage ): the averager, the mean, `k0`.
template<int D,class Nodes,class Simplices,class Values>
struct MeshPath {
    static constexpr int    K        = D + 1;
    static constexpr double t_min    = 1e-3;             ///< the weight of the envelope at the narrowest stage, before the mesh itself
    static constexpr double flatness = 3.0;              ///< `k0`: the first power of 2 whose spread density is under this times its mean
    static constexpr double eps      = 1e-8;             ///< the relative precision of the Chebyshev series of the spreading
    /// `sigma` per unit of `log( s_ref / s )`: the solver's widths go down by up to 16 at a stage ( `Solve.h`, adaptive ), and the path
    /// in `( k, t )` wants smaller steps ( measured on the annulus probe, `exp_blur_convex_probe.py`: 1 -> 1200 Newton iterations,
    /// 0.5 -> 998, 0.35 -> 863, 0.25 -> 870 )
    static constexpr double rate     = 0.35;
    using Averager = corner_averages::Averager<D,Nodes,Simplices>;

    const Nodes     &nodes;
    const Simplices &simplices;
    const Values    &values;
    SI               H;
    double           fill;
    CpuQueue         queue;
    std::optional<Averager> av;
    double           s_ref = 0, mean = 0, c = 0, L = -1;
    SI               k0 = 0;
    std::vector<double> tmp;

    MeshPath( const Nodes &nodes, const Simplices &simplices, const Values &values, SI H, double fill ) :
            nodes( nodes ), simplices( simplices ), values( values ), H( H ), fill( fill ) {
        const SI N = SI( nodes.shape( 0 ) );
        double d2 = 0;
        for ( int c = 0; c < D && N; ++c ) {
            double lo = double( nodes( 0, c ) ), hi = lo;
            for ( SI n = 1; n < N; ++n ) { const double x = double( nodes( n, c ) ); lo = std::min( lo, x ); hi = std::max( hi, x ); }
            d2 += ( hi - lo ) * ( hi - lo );
        }
        s_ref = 0.5 * std::sqrt( d2 );
    }

    SI nb_elems() const { return SI( simplices.shape( 0 ) ); }

    /// the averager, the mean, `k0`, `L`: once
    void prepare() {
        if ( L >= 0 )
            return;
        av.emplace( queue, nodes, simplices );
        const SI E = av->E;
        double m = 0, v = 0;
        for ( SI e = 0; e < E; ++e ) {
            double s = 0;
            for ( int i = 0; i < K; ++i ) s += double( values( e, i ) );
            m += av->w[ PI( e ) ] * s;
            v += K * av->w[ PI( e ) ];
        }
        mean = v > 0 ? m / v : 0;
        c = mean * fill;
        k0 = 0;
        if ( mean > 0 ) {
            tmp.resize( PI( E * K ) );
            for ( k0 = 1; k0 < ( SI( 1 ) << 22 ); k0 *= 2 ) {
                spread( double( k0 ), tmp.data() );
                if ( *std::max_element( tmp.begin(), tmp.end() ) <= flatness * mean )
                    break;
            }
        }
        L = mean > 0 ? std::max( std::log( double( k0 ) + 1 ), H > 0 ? std::log( 1 / t_min ) : 0.0 ) : 0.0;
    }

    /// `A_k rho`, `[ E, K ]`, into `out`
    void spread( double k, double *out ) {
        av->states( values, 1, [&]( SI ) { return k; }, 1, eps, [&]( SI, SI e, int i, double v ) { out[ e * K + i ] = v; } );
    }

    /// there is a path ( a density with mass )
    bool smooths() { prepare(); return L > 0; }

    /// the narrowest stage
    double min_scale() { prepare(); return L > 0 ? s_ref * std::exp( -L / rate ) : 0.0; }

    /// `( k, t )` at the width `s`
    std::pair<double,double> stage( double s ) {
        prepare();
        if ( ! ( s > 0 ) || ! ( L > 0 ) )
            return { 0.0, 0.0 };
        const double u = std::clamp( rate * std::log( s_ref / s ), 0.0, L ) / L;
        return { std::pow( double( k0 ) + 1, 1 - u ) - 1, H > 0 ? std::exp( - u * std::log( 1 / t_min ) ) : 0.0 };
    }

    /// the values of the stage at `s`, `[ E + H, K ]`: `( 1 - t ) A_k rho`, then `t c` on the simplices of the envelope
    void stage_values( double s, std::vector<double> &out ) {
        const auto [ k, t ] = stage( s );
        const SI E = nb_elems();
        out.resize( PI( ( E + H ) * K ) );
        if ( k > 1e-12 )
            spread( k, out.data() );
        else
            for ( SI e = 0; e < E; ++e ) for ( int i = 0; i < K; ++i ) out[ PI( e * K + i ) ] = double( values( e, i ) );
        for ( SI q = 0; q < E * K; ++q ) out[ PI( q ) ] *= 1 - t;
        for ( SI q = E * K; q < ( E + H ) * K; ++q ) out[ PI( q ) ] = t * c;
    }
};

} // namespace sdotplan
} // namespace sdot
