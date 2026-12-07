#pragma once

// WHAT CROSSES FROM A CALL'S HANDLER TO THE CARD'S SOLVE, in types that do not depend on the call.
//
// The solve ( `Newton2D.cuh::solve` ) is compiled in a unit of its own, once per dimension, density and precision ( a heavy unit:
// `SdotPlanNd._card_solve_unit` writes it ), and every call's handler -- a light unit, a few seconds of nvcc -- turns its arguments
// into a `CardSolveArgs` ( `card_solve_args` ) and calls it. Before, the handler instantiated the solve itself, on the types of the
// call's views: a different axis name, an absent periodicity, groups or not, a history of the weights or not, the limits of the
// cells written in the text -- each was a new unit of 2 to 12 minutes of nvcc ( `compilation-carte.md` ).
//
// Everything is a `CView` ( `CardView.h` ), an absent tensor one with `present == false`; the error buffer and the two counts are
// loom's own types, which do not depend on the call; the memory pool is loom's `Scratch`. Groups are a run-time property here
// ( `CardPd::groups` ): the heavy unit has their code, and runs it when the diagram has them.

#include "CardView.h"
#include <loom/support/containers/TensorView.h>
#include <loom/support/containers/ErrorBuffer.h>
#include <loom/support/containers/ShapeVarView.h>
#include <loom/support/kernels/CudaQueue.h>
#include <loom/support/kernels/Scratch.h>
#include <cstdint>

namespace sdot::gpu2d {

using CardTI = std::int64_t;                             ///< the tree's ranks and seed indices ( loom's `IntTensor` )
using CardTCl = std::int64_t;                            ///< the clusters' output

/// the call's error buffer ( where a cell past its limit and a capacity overflow are recorded )
using CardErrors = DECAYED_TYPE_OF( make_error_buffer( tensor_view<CudaGlobalMemorySpace>( ( std::int32_t * ) nullptr, tuple( SI( 0 ) ) ), SI( 0 ) ) );
/// a count of the call's outputs with its capacity ( `history.nb_steps`, `work.nb_facets` )
using CardCount = DECAYED_TYPE_OF( make_shape_var_view( tensor_view<CudaGlobalMemorySpace>( ( std::int32_t * ) nullptr, tuple(), tuple() ), SI( 0 ),
                                                        std::declval<CardErrors>(), SI( 0 ) ) );

/// THE DIAGRAM ( `PowerDiagram_Bsp.h` and its tree `AaBsp.h` ), as the card's solve reads it
template<int DIM>
struct CardPd {
    using TF = double;
    static constexpr int  ct_dim      = DIM;
    static constexpr bool has_weights = true;
    static constexpr bool has_groups  = true;            ///< ( the code: whether this diagram has them is `groups` )

    struct Tree {
        CView<CardTI,1> seed_indices, node_left, node_right, node_begin, node_end;
        CView<double,3> node_box;
        CView<double,2> node_wa;
        CView<double,1> node_wb;
    };

    SI              n = 0;
    bool            groups = false;
    Tree            tree;
    CView<double,2> sorted_positions;
    CView<double,1> sorted_weights;
    CView<double,1> box_min, box_max;
    CView<double,2> bnd_directions;
    CView<double,1> bnd_offsets;
    CView<double,2> start_vertices;
    CView<std::int32_t,2> start_topo;
    CView<double,2> periodic_shifts;
    CView<std::int32_t,1> group_rep, group_next, group_parent, group_agg_parent;
    CView<double,1> group_vweights, group_agg_scale, group_agg_outer, group_agg_vweights;
    CView<double,2> group_dirs, group_agg_center;

    HD SI nb_seeds() const { return n; }
};

/// THE HISTORY ( `SdotPlanNd._History` ): the rows, the weights of each step if they are kept, the number of steps
struct CardHistory {
    CView<double,2> rows;
    CView<double,2> weights;
    CardCount       nb_steps;
};

/// what the solve writes besides its results ( `SdotPlanNd._CardSolveWork` )
struct CardWork {
    CardCount nb_facets;
};

/// EVERYTHING but the density ( a struct of the heavy unit, `SdotPlanNd._card_solve_unit` )
template<int DIM>
struct CardSolveArgs {
    CardPd<DIM>     pd;
    CView<double,1> nu, w0;
    CView<CardTI,1> dups;
    CView<double,1> options;
    CView<double,1> weights;
    CardHistory     hist;
    CView<double,1> stats, masses;
    CView<double,2> bary;
    CView<double,0> cost;
    CView<CardTCl,1> clusters;
    CView<double,1> sorted_weights_out;
    CView<double,2> node_wa_out;
    CView<double,1> node_wb_out;
    CardWork        work;
    CardErrors      errors;
    Scratch<CudaGlobalMemorySpace> *allocator = nullptr;
    int             max_vertices = 0, overflow_warps = 0;
    CView<double,1> group_v_out, group_agg_v_out;
};

/// the call's error buffer as `CardErrors`
inline CardErrors card_errors( const auto &e ) {
    return make_error_buffer( tensor_view<CudaGlobalMemorySpace>( const_cast<std::int32_t *>( reinterpret_cast<const std::int32_t *>( e.view.data().raw ) ),
                                                                  tuple( SI( e.view.shape( Ct<int,0>() ) ) ) ), SI( e.max_records ) );
}

/// a count of the call as `CardCount`
inline CardCount card_count( const auto &sv, const CardErrors &errors ) {
    return make_shape_var_view( tensor_view<CudaGlobalMemorySpace>( const_cast<std::int32_t *>( reinterpret_cast<const std::int32_t *>( sv.view.data().raw ) ),
                                                                    tuple(), tuple() ), SI( sv.max ), errors, SI( sv.id ) );
}

/// the diagram `pd` of the call ( a loom `PowerDiagram_Bsp` ) as `CardPd`
template<int DIM>
CardPd<DIM> card_pd( const auto &pd ) {
    using PD = std::decay_t<decltype( pd )>;
    static_assert( PD::ct_dim == DIM, "sdot: the card's solve unit is not of the diagram's dimension" );
    static_assert( ! requires { pd.periodic_linear.data().raw; }, "sdot: the card's cells take translations only ( `PowerDiagram_Bsp._card_takes` )" );
    CardPd<DIM> r;
    r.n = SI( pd.nb_seeds() );
    r.groups = PD::has_groups;
    r.tree.seed_indices = cview<CardTI>( pd.tree.seed_indices );
    r.tree.node_left    = cview<CardTI>( pd.tree.node_left );
    r.tree.node_right   = cview<CardTI>( pd.tree.node_right );
    r.tree.node_begin   = cview<CardTI>( pd.tree.node_begin );
    r.tree.node_end     = cview<CardTI>( pd.tree.node_end );
    r.tree.node_box     = cview<double>( pd.tree.node_box );
    r.tree.node_wa      = cview<double>( pd.tree.node_wa );
    r.tree.node_wb      = cview<double>( pd.tree.node_wb );
    r.sorted_positions  = cview<double>( pd.sorted_positions );
    r.sorted_weights    = cview<double>( pd.sorted_weights );
    r.box_min           = cview<double>( pd.box_min );
    r.box_max           = cview<double>( pd.box_max );
    r.bnd_directions    = cview<double>( pd.bnd_directions );
    r.bnd_offsets       = cview<double>( pd.bnd_offsets );
    r.start_vertices    = cview<double>( pd.start_vertices );
    r.start_topo        = cview<std::int32_t>( pd.start_topo );
    r.periodic_shifts   = cview<double>( pd.periodic_shifts );
    r.group_rep         = cview<std::int32_t>( pd.group_rep );
    r.group_next        = cview<std::int32_t>( pd.group_next );
    r.group_parent      = cview<std::int32_t>( pd.group_parent );
    r.group_agg_parent  = cview<std::int32_t>( pd.group_agg_parent );
    r.group_vweights    = cview<double>( pd.group_vweights );
    r.group_agg_scale   = cview<double>( pd.group_agg_scale );
    r.group_agg_outer   = cview<double>( pd.group_agg_outer );
    r.group_agg_vweights= cview<double>( pd.group_agg_vweights );
    r.group_dirs        = cview<double>( pd.group_dirs );
    r.group_agg_center  = cview<double>( pd.group_agg_center );
    return r;
}

/// THE ARGUMENTS of a call of the card's solve, from its handler's ( what `SdotPlanNd._build_card` names )
template<int DIM>
CardSolveArgs<DIM> card_solve_args( const auto &pd, const auto &nu, const auto &w0, const auto &dups, const auto &options,
                                    const auto &weights, const auto &hist, const auto &stats, const auto &masses, const auto &bary,
                                    const auto &cost, const auto &clusters, const auto &sorted_weights_out, const auto &node_wa_out,
                                    const auto &node_wb_out, const auto &work, const auto &errors, auto &allocator,
                                    SI max_vertices, SI overflow_warps, const auto &group_v_out, const auto &group_agg_v_out ) {
    // ( built in one go: the error buffer and the counts hold loom views, whose assignment would copy their CONTENT )
    const CardErrors errs = card_errors( errors );
    const auto opt = []( const auto &v ) {
        if constexpr ( requires { v.data().raw; } ) return cview<double>( v );
        else return CView<double,1>{};
    };
    return CardSolveArgs<DIM>{
        card_pd<DIM>( pd ), cview<double>( nu ), cview<double>( w0 ), cview<CardTI>( dups ), cview<double>( options ),
        cview<double>( weights ),
        CardHistory{ cview<double>( hist.rows ), cview<double>( hist.weights ), card_count( hist.nb_steps, errs ) },
        cview<double>( stats ), cview<double>( masses ), cview<double>( bary ), cview<double>( cost ), cview<CardTCl>( clusters ),
        cview<double>( sorted_weights_out ), cview<double>( node_wa_out ), cview<double>( node_wb_out ),
        CardWork{ card_count( work.nb_facets, errs ) },
        errs, &allocator, int( max_vertices ), int( overflow_warps ), opt( group_v_out ), opt( group_agg_v_out ) };
}

} // namespace sdot::gpu2d
