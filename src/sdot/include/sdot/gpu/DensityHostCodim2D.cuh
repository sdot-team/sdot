#pragma once

// =====================================================================================
// A 2D `CodimMesh` AS THE DENSITY OF A CARD SOLVE, on the host side ( `DensityHost2D.cuh` says what a density's host class does ):
// its envelope as a triangle mesh ( `DensMesh`, with the distances to M at the corners ) and M itself, gathered as doubles once;
// a stage of the continuation sets the width ( `DensCodim2D.cuh` ):
//
//   * `s > width`: the smoothed stage, `rho exp( -d^2 / s^2 ) / ( sqrt( pi ) s )` ( every stage has the mass of the measure:
//     `CodimMesh::stage_norm` ), plus, for the blend, the background `t = T0 ( 2 s / diag ) mass( M ) / |box|`
//     ( `sdotplan/convolved/CodimMesh.h`: `geom[ 3 ]` is `T0 2 mass( M ) / ( diag |box| )`, read on the host by Python );
//   * `s <= width`: the measure on M; or, with `smoothed` ( `params[ 2 ]` ), the smoothed density at `width`, unnormalized ( a check ).
//
// `geom = ( width, smoothed, blend factor, - )`. The width's floor is `width` ( `Convolved< CodimMesh >::min_scale` ).
// =====================================================================================

#include "DensityHost2D.cuh"

namespace sdot::gpu2d {

/// a 2D `CodimMesh`: the envelope as `MeshIn` ( nodes `[ nn, 2 ]`, values `[ ne, 3 ]`, triangles, gradients `[ ne, 6 ]`, its hierarchy ),
/// the distances `[ ne, 3 ]`, M ( nodes `[ mn, 2 ]`, `rho` `[ mn ]`, segments `[ me, 2 ]`, its hierarchy ), `geom` ( see the header )
template<class N,class V,class T,class G,class L,class H,class K,class DI,class MN,class MR,class MS,class ML,class MH,class MK,class GE>
struct CodimIn {
    const N &nodes; const V &values; const T &tri; const G &grad; const L &lo; const H &hi; const K &links; const DI &dists;
    const MN &m_nodes; const MR &m_rho; const MS &m_seg; const ML &m_lo; const MH &m_hi; const MK &m_links; const GE &geom;
};
template<class N,class V,class T,class G,class L,class H,class K,class DI,class MN,class MR,class MS,class ML,class MH,class MK,class GE>
CodimIn<N,V,T,G,L,H,K,DI,MN,MR,MS,ML,MH,MK,GE> codim_in( const N &nodes, const V &values, const T &tri, const G &grad, const L &lo, const H &hi,
                                                          const K &links, const DI &dists, const MN &m_nodes, const MR &m_rho, const MS &m_seg,
                                                          const ML &m_lo, const MH &m_hi, const MK &m_links, const GE &geom ) {
    return { nodes, values, tri, grad, lo, hi, links, dists, m_nodes, m_rho, m_seg, m_lo, m_hi, m_links, geom };
}

struct CodimDensityHost {
    using Dev = DensMesh;
    static constexpr bool possible = true;
    Dev    dev{}, base{};
    double width = 0, blend = 0;
    bool   smoothed = false;

    template<class In>
    bool prepare( const CudaQueue &queue, auto &allocator, const In &in, const double * ) {
        auto vec = [&]( SI m ) { return static_cast<double *>( take( allocator, SI( sizeof( double ) ) * std::max<SI>( m, 1 ) ) ); };
        auto ivec = [&]( SI m ) { return static_cast<int *>( take( allocator, SI( sizeof( int ) ) * std::max<SI>( m, 1 ) ) ); };
        auto tf = []( const auto &x ) { return std::type_identity<std::remove_const_t<typename std::decay_t<decltype( x )>::TF>>{}; };
        auto mat = [&]( const auto &x, SI rows, SI cols, auto *dst ) {
            using TS = typename decltype( tf( x ) )::type;
            using TD = std::remove_pointer_t<decltype( dst )>;
            launch_kernel( queue, &gather_matrix<TS,TD>, blocks_for( rows * cols ), BLOCK, 0, rows, cols, strided( x ), dst );
        };
        const SI nn = SI( in.nodes.shape( 0 ) ), ne = SI( in.tri.shape( 0 ) ), nb = SI( in.lo.shape( 0 ) );
        const SI mn = SI( in.m_nodes.shape( 0 ) ), me = SI( in.m_seg.shape( 0 ) ), mb = SI( in.m_lo.shape( 0 ) );
        double *px = vec( nn ), *py = vec( nn ), *val = vec( 3 * ne ), *dist = vec( 3 * ne ), *grad = vec( 6 * ne ), *blo = vec( 2 * nb ), *bhi = vec( 2 * nb );
        int *tri = ivec( 3 * ne ), *links = ivec( 4 * nb );
        double *mx = vec( mn ), *my = vec( mn ), *mrho = vec( mn ), *mblo = vec( 2 * mb ), *mbhi = vec( 2 * mb ), *g = vec( 4 );
        int *mseg = ivec( 2 * me ), *mlinks = ivec( 4 * mb );
        if ( ! px || ! py || ! val || ! dist || ! grad || ! blo || ! bhi || ! tri || ! links || ! mx || ! my || ! mrho || ! mblo || ! mbhi || ! g || ! mseg || ! mlinks )
            return false;
        using TN = typename decltype( tf( in.nodes ) )::type;
        using TM = typename decltype( tf( in.m_nodes ) )::type;
        using TR = typename decltype( tf( in.m_rho ) )::type;
        using TG = typename decltype( tf( in.geom ) )::type;
        launch_kernel( queue, &gather_columns2<TN>, blocks_for( nn ), BLOCK, 0, nn, strided( in.nodes ), px, py );
        mat( in.values, ne, 3, val ); mat( in.dists, ne, 3, dist ); mat( in.tri, ne, 3, tri ); mat( in.grad, ne, 6, grad );
        mat( in.lo, nb, 2, blo ); mat( in.hi, nb, 2, bhi ); mat( in.links, nb, 4, links );
        launch_kernel( queue, &gather_columns2<TM>, blocks_for( mn ), BLOCK, 0, mn, strided( in.m_nodes ), mx, my );
        launch_kernel( queue, &gather_doubles<TR>, blocks_for( mn ), BLOCK, 0, mn, strided( in.m_rho ), mrho );
        mat( in.m_seg, me, 2, mseg ); mat( in.m_lo, mb, 2, mblo ); mat( in.m_hi, mb, 2, mbhi ); mat( in.m_links, mb, 4, mlinks );
        launch_kernel( queue, &gather_doubles<TG>, 1, BLOCK, 0, SI( 4 ), strided( in.geom ), g );
        double h[ 4 ];
        read_back( queue, h, ( const double * ) g, 4 );
        width = h[ 0 ]; smoothed = h[ 1 ] != 0; blend = h[ 2 ];
        base = Dev{ ne, nb, px, py, val, tri, grad, blo, bhi, links };
        base.dist = dist;
        base.mnb = mb; base.mx = mx; base.my = my; base.mrho = mrho; base.mseg = mseg; base.mblo = mblo; base.mbhi = mbhi; base.mlinks = mlinks;
        at( queue, 0, false );
        return true;
    }

    double min_scale( const CudaQueue & ) const { return width; }

    void at( const CudaQueue &, double s, bool ) {
        dev = base;
        if ( s > width ) {                               // a stage: normalized, the background of the blend
            dev.codim = 1;
            dev.inv_s = 1 / s;
            dev.norm = 1 / ( 1.7724538509055160273 * s );
            dev.back = blend * s;
        } else if ( smoothed ) {                         // the smoothed density at `width`, as it is
            dev.codim = 1;
            dev.inv_s = 1 / width;
            dev.norm = 1;
            dev.back = 0;
        } else
            dev.codim = 2;                               // the measure on M
    }
};

template<class N,class V,class T,class G,class L,class H,class K,class DI,class MN,class MR,class MS,class ML,class MH,class MK,class GE>
struct DensityHostOf<CodimIn<N,V,T,G,L,H,K,DI,MN,MR,MS,ML,MH,MK,GE>> { using type = CodimDensityHost; };

} // namespace sdot::gpu2d
