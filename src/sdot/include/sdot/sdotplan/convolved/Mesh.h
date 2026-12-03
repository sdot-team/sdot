#pragma once

// `Convolved` of a mesh ( see `sdotplan/Convolved.h` ): the path of `MeshPath.h`, its stages as copies of the mesh. Included at the
// end of `Mesh.h`.
#include <memory>
#include <optional>
#include <vector>
#include "../Convolved.h"
#include "MeshPath.h"

namespace sdot {
namespace sdotplan {

namespace mesh_detail {
    /// a view of the type of `like` on the contiguous `data`, of shape `shape`
    template<class V>
    V view_like( const V &, auto *data, const typename V::Shape &shape ) {
        using TF = typename V::TF;
        return tensor_view<typename V::MemorySpace>( const_cast<TF *>( data ), shape, typename V::AxisNames{} );
    }
    /// `member` now viewing what `view` views ( the `=` of a view copies the ELEMENTS: the member is constructed again )
    template<class V>
    void reseat( V &member, const V &view ) { std::destroy_at( &member ); std::construct_at( &member, view ); }
    /// `v` as a vector of `T`
    template<class T>
    std::vector<T> as( const auto &v ) { return std::vector<T>( v.begin(), v.end() ); }
}

/// a mesh ( see the head of the file ): the stage at `s` is a copy of the mesh whose views are on buffers of our own
template<class... T>
struct Convolved<Mesh<T...>> {
    using Dist = Mesh<T...>;
    static constexpr int D = Dist::ct_dim;
    static constexpr int K = D + 1;
    static constexpr bool possible = true;
    template<class V> using ElemOf = std::remove_const_t<typename std::decay_t<V>::TF>;
    using NodesV = std::decay_t<decltype( std::declval<const Dist &>().nodes )>;
    using SimplicesV = std::decay_t<decltype( std::declval<const Dist &>().simplices )>;
    using ValuesV = std::decay_t<decltype( std::declval<const Dist &>().values )>;
    using Path = MeshPath<D,NodesV,SimplicesV,ValuesV>;

    const Dist           &dist;
    MeshEnvelope<D>       env;
    mutable Path          path;
    std::optional<Dist>   current;
    std::vector<double>   stage;
    std::vector<ElemOf<ValuesV>> vals;
    // the union with the envelope ( once, at the first stage that needs it )
    bool                  united = false;
    std::vector<ElemOf<decltype( dist.nodes )>>          u_nodes;
    std::vector<ElemOf<decltype( dist.simplices )>>      u_sx;
    std::vector<ElemOf<decltype( dist.grads )>>          u_grads;
    std::vector<ElemOf<decltype( dist.corner_weights )>> u_weights;
    std::vector<ElemOf<decltype( dist.bvh_lo )>>         u_lo;
    std::vector<ElemOf<decltype( dist.bvh_hi )>>         u_hi;
    std::vector<ElemOf<decltype( dist.bvh_links )>>      u_links;

    Convolved( const Dist &dist ) : dist( dist ), env( dist.envelope_data, SI( dist.envelope_data.shape( 0 ) ) ),
                                    path( dist.nodes, dist.simplices, dist.values, env.H, env.fill ) {}

    double min_scale( double ) const { return path.min_scale(); }

    const Dist &at( double s ) {
        using namespace mesh_detail;
        if ( ! ( s > 0 ) || ! path.smooths() )
            return dist;
        const SI E = path.nb_elems();
        path.stage_values( s, stage );
        vals = as<ElemOf<ValuesV>>( stage );
        current.emplace( dist );
        auto vsh = dist.values.shape();
        vsh.set( 0, E + env.H );
        reseat( current->values, view_like( dist.values, vals.data(), vsh ) );
        if ( env.H > 0 ) {
            unite();
            const SI N = SI( u_nodes.size() ) / D, EU = E + env.H, B = SI( u_lo.size() ) / D;
            auto sh_n = dist.nodes.shape();          sh_n.set( 0, N );
            auto sh_s = dist.simplices.shape();      sh_s.set( 0, EU );
            auto sh_g = dist.grads.shape();          sh_g.set( 0, EU );
            auto sh_w = dist.corner_weights.shape(); sh_w.set( 0, EU );
            auto sh_l = dist.bvh_lo.shape();         sh_l.set( 0, B );
            auto sh_h = dist.bvh_hi.shape();         sh_h.set( 0, B );
            auto sh_k = dist.bvh_links.shape();      sh_k.set( 0, B );
            reseat( current->nodes, view_like( dist.nodes, u_nodes.data(), sh_n ) );
            reseat( current->simplices, view_like( dist.simplices, u_sx.data(), sh_s ) );
            reseat( current->grads, view_like( dist.grads, u_grads.data(), sh_g ) );
            reseat( current->corner_weights, view_like( dist.corner_weights, u_weights.data(), sh_w ) );
            reseat( current->bvh_lo, view_like( dist.bvh_lo, u_lo.data(), sh_l ) );
            reseat( current->bvh_hi, view_like( dist.bvh_hi, u_hi.data(), sh_h ) );
            reseat( current->bvh_links, view_like( dist.bvh_links, u_links.data(), sh_k ) );
        }
        return *current;
    }

    void unite() {
        using namespace mesh_detail;
        if ( united )
            return;
        united = true;
        MeshUnion<D> u;
        u.build( SI( dist.nodes.shape( 0 ) ), SI( dist.simplices.shape( 0 ) ), SI( dist.bvh_lo.shape( 0 ) ),
                 [&]( SI n, int c ) { return dist.nodes( n, c ); }, [&]( SI e, int i ) { return dist.simplices( e, i ); },
                 [&]( SI e, int i, int c ) { return dist.grads( e, i, c ); }, [&]( SI e, int i ) { return dist.corner_weights( e, i ); },
                 [&]( SI n, int c ) { return dist.bvh_lo( n, c ); }, [&]( SI n, int c ) { return dist.bvh_hi( n, c ); },
                 [&]( SI n, int j ) { return dist.bvh_links( n, j ); }, env );
        u_nodes = as<typename decltype( u_nodes )::value_type>( u.nodes );
        u_sx = as<typename decltype( u_sx )::value_type>( u.sx );
        u_grads = as<typename decltype( u_grads )::value_type>( u.grads );
        u_weights = as<typename decltype( u_weights )::value_type>( u.weights );
        u_lo = as<typename decltype( u_lo )::value_type>( u.lo );
        u_hi = as<typename decltype( u_hi )::value_type>( u.hi );
        u_links = as<typename decltype( u_links )::value_type>( u.links );
    }
};

} // namespace sdotplan
} // namespace sdot
