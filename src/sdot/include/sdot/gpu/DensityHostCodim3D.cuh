#pragma once

// =====================================================================================
// A 3D `CodimMesh` AS THE DENSITY OF A CARD SOLVE, on the host side ( `DensityHostCodim2D.cuh`, the same in 3D ): its envelope as a
// tetrahedral mesh ( `DensCodim3D.cuh::DensCodim3` ) and M ( segments or triangles ), gathered as doubles once; a stage of the
// continuation sets the width:
//
//   * `s > width`: the smoothed stage, `rho exp( -d^2 / s^2 ) / ( sqrt( pi ) s )^k` ( `k` the codimension; every stage has the mass of the measure:
//     `CodimMesh::stage_norm` ), plus, for the blend, the background `t = T0 ( 2 s / diag ) mass( M ) / |box|`
//     ( `sdotplan/convolved/CodimMesh.h`: `geom[ 3 ]` is `T0 2 mass( M ) / ( diag |box| )`, read on the host by Python );
//   * `s <= width`: the measure on M; or, with `smoothed` ( `params[ 2 ]` ), the smoothed density at `width`, unnormalized ( a check ).
//
// `geom = ( width, smoothed, blend factor, k )`. The width's floor is `width` ( `Convolved< CodimMesh >::min_scale` ).
// =====================================================================================

#include "DensityHostCodim2D.cuh"

namespace sdot::gpu2d {

/// a 3D `CodimMesh`: the envelope ( nodes `[ nn, 3 ]`, values `[ ne, 4 ]`, tetrahedra, gradients `[ ne, 12 ]`, its hierarchy `[ nb, 3 ]` ),
/// the distances `[ ne, 4 ]`, M ( nodes `[ mn, 3 ]`, `rho` `[ mn ]`, elements `[ me, K ]`, its hierarchy ), `geom` ( see the header )
template<class N,class V,class T,class G,class L,class H,class K,class DI,class MN,class MR,class MS,class ML,class MH,class MK,class GE>
struct Codim3In {
    const N &nodes; const V &values; const T &tri; const G &grad; const L &lo; const H &hi; const K &links; const DI &dists;
    const MN &m_nodes; const MR &m_rho; const MS &m_seg; const ML &m_lo; const MH &m_hi; const MK &m_links; const GE &geom;
};
template<class N,class V,class T,class G,class L,class H,class K,class DI,class MN,class MR,class MS,class ML,class MH,class MK,class GE>
Codim3In<N,V,T,G,L,H,K,DI,MN,MR,MS,ML,MH,MK,GE> codim3_in( const N &nodes, const V &values, const T &tri, const G &grad, const L &lo, const H &hi,
                                                          const K &links, const DI &dists, const MN &m_nodes, const MR &m_rho, const MS &m_seg,
                                                          const ML &m_lo, const MH &m_hi, const MK &m_links, const GE &geom ) {
    return { nodes, values, tri, grad, lo, hi, links, dists, m_nodes, m_rho, m_seg, m_lo, m_hi, m_links, geom };
}

struct Codim3DensityHost {
    using Dev = gpu3d::DensCodim3;
    static constexpr bool possible = true;
    Dev    dev{}, base{};
    double width = 0, blend = 0;
    bool   smoothed = false;
    int    k = 1;                                        ///< the codimension ( the stages' norm )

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
        const SI mn = SI( in.m_nodes.shape( 0 ) ), me = SI( in.m_seg.shape( 0 ) ), mb = SI( in.m_lo.shape( 0 ) ), K = SI( in.m_seg.shape( 1 ) );
        double *pn = vec( 3 * nn ), *val = vec( 4 * ne ), *dist = vec( 4 * ne ), *grad = vec( 12 * ne ), *blo = vec( 3 * nb ), *bhi = vec( 3 * nb );
        int *tet = ivec( 4 * ne ), *links = ivec( 4 * nb );
        double *mpn = vec( 3 * mn ), *mrho = vec( mn ), *mblo = vec( 3 * mb ), *mbhi = vec( 3 * mb ), *g = vec( 4 );
        int *mel = ivec( K * me ), *mlinks = ivec( 4 * mb );
        if ( ! pn || ! val || ! dist || ! grad || ! blo || ! bhi || ! tet || ! links || ! mpn || ! mrho || ! mblo || ! mbhi || ! g || ! mel || ! mlinks )
            return false;
        using TR = typename decltype( tf( in.m_rho ) )::type;
        using TG = typename decltype( tf( in.geom ) )::type;
        mat( in.nodes, nn, 3, pn ); mat( in.values, ne, 4, val ); mat( in.dists, ne, 4, dist ); mat( in.tri, ne, 4, tet ); mat( in.grad, ne, 12, grad );
        mat( in.lo, nb, 3, blo ); mat( in.hi, nb, 3, bhi ); mat( in.links, nb, 4, links );
        mat( in.m_nodes, mn, 3, mpn );
        launch_kernel( queue, &gather_doubles<TR>, blocks_for( mn ), BLOCK, 0, mn, strided( in.m_rho ), mrho );
        mat( in.m_seg, me, K, mel ); mat( in.m_lo, mb, 3, mblo ); mat( in.m_hi, mb, 3, mbhi ); mat( in.m_links, mb, 4, mlinks );
        launch_kernel( queue, &gather_doubles<TG>, 1, BLOCK, 0, SI( 4 ), strided( in.geom ), g );
        double h[ 4 ];
        read_back( queue, h, ( const double * ) g, 4 );
        width = h[ 0 ]; smoothed = h[ 1 ] != 0; blend = h[ 2 ]; k = int( h[ 3 ] );
        base.env = gpu3d::DensMesh3{ ne, nb, pn, val, tet, grad, blo, bhi, links };
        base.dist = dist;
        base.K = int( K ); base.mnb = mb; base.mpn = mpn; base.mrho = mrho; base.mel = mel; base.mblo = mblo; base.mbhi = mbhi; base.mlinks = mlinks;
        at( queue, 0, false );
        return true;
    }

    double min_scale( const CudaQueue & ) const { return width; }

    void at( const CudaQueue &, double s, bool ) {
        dev = base;
        if ( s > width ) {                               // a stage: normalized, the background of the blend
            dev.codim = 1;
            dev.inv_s = 1 / s;
            dev.norm = 1;
            for ( int q = 0; q < k; ++q ) dev.norm /= 1.7724538509055160273 * s;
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
struct DensityHostOf<Codim3In<N,V,T,G,L,H,K,DI,MN,MR,MS,ML,MH,MK,GE>> { using type = Codim3DensityHost; };

} // namespace sdot::gpu2d
