#pragma once

// =====================================================================================
// `ContinuousOtPlan1d` between TWO IMAGES ( `sdot::image_ot_1d`, what the call's handler runs ): pixels of degree 0 or 1
// on both sides. No sort: the pixels of each image are already in increasing x, and the generic transport
// ( `ot1d::transport_1d` ) merges the two streams of pieces, O( pixels of both ) per item. The forward only.
//   * host: the items split between the threads;
//   * card: device-wide launches -- the masses of the pixels of both images, their prefix and suffix scans per item ( a
//     point of mass is read from the nearer end, `MassPoint` ), then one thread per
//     window of mass between two consecutive chunk starts ( `CHUNK` pixels ) of EITHER image, merged: at most `CHUNK`
//     pixels of each side per thread, which finds where its window starts on both sides ( binary searches on the cumulated
//     masses ) and runs the transport there; the costs by a segmented reduction.
// =====================================================================================

#include <sdot/ot1d/transport_1d.h>

#include <algorithm>
#include <type_traits>

namespace sdot {

namespace ot1d_image {

/// the pixels of a 1D image ( with its defaults ) as a stream of pieces, in physical coordinates, its density divided by
/// its mass ( `transport_1d` wants mass 1 )
template<class Img>
struct ImagePieces1d {
    static constexpr bool affine = std::decay_t<Img>::is_polynomial;
    using TF = typename std::decay_t<Img>::TF;                // ( float images: the transport in single precision )
    using Piece = ot1d::PolyPiece1d<TF, affine ? 1 : 0>;

    const Img &img;
    double inv_mass;
    SI c = 0;
    SI end = -1;    // ( -1: the last pixel )

    HD bool next( Piece &p ) {
        if ( c >= ( end < 0 ? img.udp_nb_cells() : end ) )
            return false;
        const TF sc = TF( img.frame( 0, 0 ) ), of = TF( img.origin( 0 ) );
        p.x0 = of + sc * TF( img.knots( 0, c ) );
        p.x1 = of + sc * TF( img.knots( 0, c + 1 ) );
        p.c[ 0 ] = TF( TF( img.udp_left( c ) ) * inv_mass );
        if constexpr ( affine )
            p.c[ 1 ] = TF( TF( img.udp_slope( c ) ) * inv_mass );
        ++c;
        return true;
    }
};

template<class Img>
HD double mass_of( const Img &img ) {
    double m = 0;
    for ( SI c = 0; c < img.udp_nb_cells(); ++c )
        m += double( img.udp_cell_mass( c ) );
    return m;
}

/// the transport of one item: W2^2 between its two images. Against an affine target the map is not a polynomial ( its
/// cross term with the source integrates a square root of a quadratic: a closed form with an arcsinh, unstable when a
/// slope vanishes ): 7 points of Gauss-Legendre per merged piece, below the rounding at a pixel's scale
HD double item_cost( auto &&item ) {
    double cost = 0;
    item.src_dist.with_defaults( [&]( auto &&src ) {
        item.dst_dist.with_defaults( [&]( auto &&dst ) {
            ImagePieces1d<DECAYED_TYPE_OF( src )> s{ src, 1 / mass_of( src ) };
            ImagePieces1d<DECAYED_TYPE_OF( dst )> d{ dst, 1 / mass_of( dst ) };
            cost = double( ot1d::transport_1d<7>( s, d, []( int, const auto & ) {} ).cost );
        } );
    } );
    return cost;
}

HD void write_item( auto &&item, double cost ) {
    using TF = typename std::decay_t<decltype( item )>::TF;
    item.nb_diracs.set( item.src_dist.udp_nb_cells() );
    item.cost = TF( cost );
}

} // namespace ot1d_image

/// host: the items split between the threads
template<class Grad>
void image_ot_1d( const CpuQueue &queue, const auto &batch, auto &&plan, Grad &&, auto & ) {
    const SI nb_items = SI( batch.size() );
    if ( nb_items == 0 )
        return;
    const int nt = int( std::min<SI>( std::max( queue.nb_workers(), 1 ), nb_items ) );
    auto body = [&]( int t ) {
        for ( SI v = nb_items * t / nt; v < nb_items * ( t + 1 ) / nt; ++v ) {
            auto item = plan( batch[ v ] );
            ot1d_image::write_item( item, ot1d_image::item_cost( item ) );
        }
    };
    if ( nt <= 1 )
        body( 0 );
    else
        queue.run_threads( nt, body );
}

#if defined( __CUDACC__ )
namespace ot1d_image_card {

constexpr int BLOCK = 256;
constexpr int CHUNK = 64;   // source pixels per thread

inline int blocks_for( SI n ) { return int( ( n + BLOCK - 1 ) / BLOCK ); }

/// the masses of the pixels of the items' source ( `SIDE` 0 ) or target ( 1 ), in order and reversed within each item
/// ( `rmass`, what the suffix scan reads ), and the item of each ( the keys of the scans )
template<int SIDE,class Plan,class Batch>
__global__ void __launch_bounds__( BLOCK ) masses_kernel( Plan plan, Batch batch, SI v0, SI V, SI P, double *mass, double *rmass, int *key ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q >= V * P )
        return;
    const SI v = q / P, i = q - v * P;
    auto item = plan( batch[ v0 + v ] );
    auto at = [&]( auto &&img ) { mass[ q ] = rmass[ v * P + P - 1 - i ] = double( img.udp_cell_mass( i ) ); };
    if constexpr ( SIDE == 0 ) item.src_dist.with_defaults( at );
    else                       item.dst_dist.with_defaults( at );
    key[ q ] = int( v );
}

/// the pieces of `stream` ( of mass 1 in all ) between the cumulated masses `lo` and `lo + len`: those whose start is
/// passed are dropped, the first one kept is cut where `lo` falls in it, the last one where `lo + len` does ( pieces of
/// degree 0 or 1: cutting one shifts its origin, `c0 += c1 u` )
template<class Stream>
struct MassWindow1d {
    using Piece = typename Stream::Piece;
    Stream s;
    double skip;    // the mass still to drop before the window
    double left;    // the mass of the window still to give

    HD bool next( Piece &p ) {
        while ( left > 0 && s.next( p ) ) {
            double m = double( p.mass() );
            if ( skip > 0 ) {
                if ( skip >= m ) { skip -= m; continue; }
                const auto u = p.inv_cdf( decltype( p.x0 )( skip ) );
                p.x0 += u;
                if constexpr ( Piece::degree == 1 )
                    p.c[ 0 ] += p.c[ 1 ] * u;
                m = double( p.mass() );
                skip = 0;
            }
            if ( m >= left ) {
                p.x1 = p.x0 + p.inv_cdf( decltype( p.x0 )( left ) );
                left = 0;
            } else
                left -= m;
            return true;
        }
        return false;
    }
};

/// a point of an image's mass, from whichever end is nearer: `F` the mass before it ( `up` false, `F <= 1/2` ) or `R` the
/// mass after it ( `up` true ), normalized. Near the end, `F` would be 1 - R rounded: the chunks of a tail of pixels of 1e-30
/// would all start at the same double, and one thread would walk the whole tail
struct MassPoint {
    bool up;
    double m;
    HD bool operator<( const MassPoint &o ) const { return up != o.up ? o.up : ( up ? m > o.m : m < o.m ); }
    HD bool operator<=( const MassPoint &o ) const { return !( o < *this ); }
};

/// the prefix ( `F[ i ]`, mass before pixel i ) and suffix ( `R[ i ]`, mass from pixel i on ) scans of one image of one view
struct Cumul {
    const double *F, *Rrev;   // ( `Rrev`: the inclusive scan of the reversed masses )
    SI P;
    double inv;               // 1 / the image's mass
    HD double R( SI i ) const { return i >= P ? 0.0 : Rrev[ P - 1 - i ]; }
    HD MassPoint at( SI i ) const {                       // the start of pixel i
        const double f = F[ i ] * inv;
        return f <= 0.5 ? MassPoint{ false, f } : MassPoint{ true, R( i ) * inv };
    }
    /// the pixel that holds the point `p` ( the first whose end passes it ), and the mass of it before `p`
    HD SI find( MassPoint p, double &before ) const {
        SI a = 0, b = P - 1;
        while ( a < b ) {
            const SI mid = ( a + b ) / 2;
            if ( p < at( mid + 1 ) ) b = mid; else a = mid + 1;
        }
        before = p.up ? R( a ) * inv - p.m : p.m - F[ a ] * inv;
        if ( !( before > 0 ) ) before = 0;
        return a;
    }
};

/// the mass between two points ( `lo <= hi` )
HD inline double mass_between( MassPoint lo, MassPoint hi ) {
    if ( !lo.up && !hi.up ) return hi.m - lo.m;
    if ( lo.up && hi.up )   return lo.m - hi.m;
    return 1 - lo.m - hi.m;
}

/// thread ( v, k ) transports the mass between the k-th and the ( k + 1 )-th of the starts of the chunks of `CHUNK` pixels
/// of BOTH images, merged: at most `CHUNK` pixels of each side, whatever the images. Cut at the source's chunks only, a chunk
/// in front of a near-empty tail of the target would walk most of it on one thread, the kernel waiting for it
template<class Plan,class Batch>
__global__ void __launch_bounds__( BLOCK ) chunks_kernel( Plan plan, Batch batch, SI v0, SI V, SI Ps, SI Pd, SI ncs, SI ncd,
                                                       const double *scum, const double *srev, const double *dcum, const double *drev,
                                                       double *part, int *off ) {
    const SI nk = ncs + ncd, q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q <= V )
        off[ q ] = int( q * nk );
    if ( q >= V * nk )
        return;
    const SI v = q / nk, k = q - v * nk;
    const double *sr = srev + v * Ps, *dr = drev + v * Pd;
    const Cumul S{ scum + v * Ps, sr, Ps, 1 / sr[ Ps - 1 ] }, D{ dcum + v * Pd, dr, Pd, 1 / dr[ Pd - 1 ] };

    // the k-th of the chunk starts of both sides, merged ( a merge path: lo = the number of the source's among the first kk )
    auto merged = [&]( SI kk ) {
        SI lo = kk > ncd ? kk - ncd : 0, hi = kk < ncs ? kk : ncs;
        while ( lo < hi ) {
            const SI i = ( lo + hi ) / 2;
            if ( S.at( i * CHUNK ) <= D.at( ( kk - i - 1 ) * CHUNK ) ) lo = i + 1; else hi = i;
        }
        const SI ib = kk - lo;
        if ( lo < ncs && ( ib >= ncd || S.at( lo * CHUNK ) <= D.at( ib * CHUNK ) ) )
            return S.at( lo * CHUNK );
        return ib < ncd ? D.at( ib * CHUNK ) : MassPoint{ true, 0.0 };
    };
    const MassPoint lo = merged( k ), hi = k + 1 < nk ? merged( k + 1 ) : MassPoint{ true, 0.0 };
    const double len = mass_between( lo, hi );
    double cost = 0;
    if ( len > 0 ) {
        double ds0, dd0;
        const SI as = S.find( lo, ds0 ), ad = D.find( lo, dd0 );
        auto item = plan( batch[ v0 + v ] );
        item.src_dist.with_defaults( [&]( auto &&src ) {
            item.dst_dist.with_defaults( [&]( auto &&dst ) {
                using SS = ot1d_image::ImagePieces1d<DECAYED_TYPE_OF( src )>;
                MassWindow1d<SS> s{ SS{ src, S.inv, as, -1 }, ds0, len };
                ot1d_image::ImagePieces1d<DECAYED_TYPE_OF( dst )> d{ dst, D.inv, ad, -1 };
                cost = double( ot1d::transport_1d<7>( s, d, []( int, const auto & ) {}, dd0 ).cost );
            } );
        } );
    }
    part[ q ] = cost;
}

template<class Plan,class Batch>
__global__ void __launch_bounds__( BLOCK ) write_kernel( Plan plan, Batch batch, SI v0, SI V, const double *costs ) {
    const SI v = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( v < V )
        ot1d_image::write_item( plan( batch[ v0 + v ] ), costs[ v ] );
}

struct SameInt {
    __host__ __device__ bool operator()( int a, int b ) const { return a == b; }
};

} // namespace ot1d_image_card

/// card: device-wide launches ( see the header ), by blocks of views whose scratch fits in `SCRATCH_BYTES` ( about 28
/// bytes per pixel of both images: 256 views of 1e6 pixels would want 5 GB ) and whose pixels count in an `int` ( CUB )
template<class Queue,class Grad> requires ( ! std::is_same_v<Queue,CpuQueue> )
void image_ot_1d( const Queue &queue, const auto &batch, auto &&plan, Grad &&, auto &allocator ) {
    using namespace ot1d_image_card;
    constexpr std::size_t SCRATCH_BYTES = std::size_t( 1 ) << 30;
    const SI V = SI( batch.size() );
    if ( V == 0 )
        return;
    const auto item0 = plan( batch[ 0 ] );
    const SI Ps = item0.src_dist.udp_nb_cells(), Pd = item0.dst_dist.udp_nb_cells();
    const SI ncs = ( Ps + CHUNK - 1 ) / CHUNK, ncd = ( Pd + CHUNK - 1 ) / CHUNK, nch = ncs + ncd;
    const std::size_t per_view = std::size_t( Ps + Pd ) * ( 3 * sizeof( double ) + sizeof( int ) ) + std::size_t( nch + 3 ) * sizeof( double );
    SI Vb = std::max<SI>( 1, std::min<SI>( V, SI( SCRATCH_BYTES / per_view ) ) );
    Vb = std::max<SI>( 1, std::min<SI>( Vb, SI( 0x7fffffff ) / std::max<SI>( std::max( Ps, Pd ), nch ) ) );
    cudaStream_t stream = queue.stream;
    double *smass = allocator.template raw<double>( Vb * Ps ), *scum = allocator.template raw<double>( Vb * Ps );
    double *dmass = allocator.template raw<double>( Vb * Pd ), *dcum = allocator.template raw<double>( Vb * Pd );
    double *srev  = allocator.template raw<double>( Vb * Ps ), *drev = allocator.template raw<double>( Vb * Pd );   // ( reversed masses )
    int    *skey  = allocator.template raw<int>( Vb * Ps ), *dkey = allocator.template raw<int>( Vb * Pd );
    double *part  = allocator.template raw<double>( Vb * nch ), *costs = allocator.template raw<double>( Vb );
    int    *off   = allocator.template raw<int>( Vb + 1 );
    std::size_t b_s = 0, b_d = 0, b_r = 0;
    cub::DeviceScan::ExclusiveSumByKey( nullptr, b_s, skey, smass, scum, int( Vb * Ps ), SameInt{}, stream );
    cub::DeviceScan::ExclusiveSumByKey( nullptr, b_d, dkey, dmass, dcum, int( Vb * Pd ), SameInt{}, stream );
    cub::DeviceSegmentedReduce::Sum( nullptr, b_r, part, costs, int( Vb ), off, off + 1, stream );
    std::size_t b_rs = 0, b_rd = 0;
    cub::DeviceScan::InclusiveSumByKey( nullptr, b_rs, skey, srev, smass, int( Vb * Ps ), SameInt{}, stream );
    cub::DeviceScan::InclusiveSumByKey( nullptr, b_rd, dkey, drev, dmass, int( Vb * Pd ), SameInt{}, stream );
    const std::size_t b_tmp = std::max( { b_s, b_d, b_r, b_rs, b_rd } );
    char *tmp = allocator.template raw<char>( SI( b_tmp ) );
    if ( allocator.failed )
        return;

    const auto kplan  = kernel_form( queue, MutList(), plan );
    const auto kbatch = kernel_form( queue, MutList(), batch );
    using PlanT = std::decay_t<decltype( kplan )>;
    using BatchT = std::decay_t<decltype( kbatch )>;
    for ( SI v0 = 0; v0 < V; v0 += Vb ) {
        const SI Vc = std::min( Vb, V - v0 );
        launch_kernel( queue, &masses_kernel<0,PlanT,BatchT>, blocks_for( Vc * Ps ), BLOCK, 0, kplan, kbatch, v0, Vc, Ps, smass, srev, skey );
        launch_kernel( queue, &masses_kernel<1,PlanT,BatchT>, blocks_for( Vc * Pd ), BLOCK, 0, kplan, kbatch, v0, Vc, Pd, dmass, drev, dkey );
        // the prefix scans, then the suffix ones, written over the masses ( read no more )
        std::size_t bytes = b_tmp;
        cub::DeviceScan::ExclusiveSumByKey( tmp, bytes, ( const int * )skey, ( const double * )smass, scum, int( Vc * Ps ), SameInt{}, stream );
        bytes = b_tmp;
        cub::DeviceScan::ExclusiveSumByKey( tmp, bytes, ( const int * )dkey, ( const double * )dmass, dcum, int( Vc * Pd ), SameInt{}, stream );
        bytes = b_tmp;
        cub::DeviceScan::InclusiveSumByKey( tmp, bytes, ( const int * )skey, ( const double * )srev, smass, int( Vc * Ps ), SameInt{}, stream );
        bytes = b_tmp;
        cub::DeviceScan::InclusiveSumByKey( tmp, bytes, ( const int * )dkey, ( const double * )drev, dmass, int( Vc * Pd ), SameInt{}, stream );
        launch_kernel( queue, &chunks_kernel<PlanT,BatchT>, blocks_for( std::max( Vc * nch, Vc + 1 ) ), BLOCK, 0, kplan, kbatch, v0, Vc, Ps, Pd, ncs, ncd,
                       ( const double * )scum, ( const double * )smass, ( const double * )dcum, ( const double * )dmass, part, off );
        bytes = b_tmp;
        cub::DeviceSegmentedReduce::Sum( tmp, bytes, ( const double * )part, costs, int( Vc ), ( const int * )off, ( const int * )off + 1, stream );
        launch_kernel( queue, &write_kernel<PlanT,BatchT>, blocks_for( Vc ), BLOCK, 0, kplan, kbatch, v0, Vc, ( const double * )costs );
    }
}
#endif

}
