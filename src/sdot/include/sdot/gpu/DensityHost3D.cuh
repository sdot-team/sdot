#pragma once

// =====================================================================================
// A 3D `Image` AS THE DENSITY OF A CARD SOLVE, on the host side ( `DensityHost2D.cuh` says what a density's host class does ):
// the pixels read where the call holds them ( `DensImage3D.cuh::DensImage3`, any strides, doubles ), their knots in global
// coordinates, and for degree 0 THE WIDTH CONTINUATION of the CPU ( `sdotplan/convolved/Image.h::Convolved< Image >::at` ): the
// values blurred on the grid by a separable gaussian of `s / step` pixels per axis, truncated at four standard deviations and
// renormalized at the edge, axis 0 then 1 then 2, each output the same sum in the same order as the CPU's. The blur takes two
// images of doubles, allocated only when the solve may continue ( `geom[ 3 ]`, decided in Python from the free memory of the card:
// `PowerDiagram_Bsp._card_solve_density` ). An image of degree 1 does not continue on the card ( the CPU coarsens it,
// `Convolved< polynomial Image >` ): `possible` is false.
// =====================================================================================

#include "DensityHost2D.cuh"
#include "DensImage3D.cuh"

namespace sdot::gpu2d {

/// a 3D image: `values` `[ nx, ny, nz ]` ( degree 0 ) or `[ nx, ny, nz, ( P + 1 )^3 ]` ( degree `P` = 1 or 3, Bernstein ), `knots` the `nx + 1`, `ny + 1`,
/// `nz + 1` knots in global coordinates, `geom` `( nx, ny, nz, blur )`
template<int DEG,class V,class K,class G>
struct Image3In { const V &values; const K &knots; const G &geom; };
template<class V,class K,class G>
Image3In<0,V,K,G> image3_in( const V &values, const K &knots, const G &geom ) { return { values, knots, geom }; }
template<class V,class K,class G>
Image3In<1,V,K,G> image3p1_in( const V &coeffs, const K &knots, const G &geom ) { return { coeffs, knots, geom }; }
template<class V,class K,class G>
Image3In<2,V,K,G> image3p2_in( const V &coeffs, const K &knots, const G &geom ) { return { coeffs, knots, geom }; }
template<class V,class K,class G>
Image3In<3,V,K,G> image3p3_in( const V &coeffs, const K &knots, const G &geom ) { return { coeffs, knots, geom }; }

/// one axis of the 3D blur ( `blur_axis` in 3D ): `dst = sum_k ker src( . + k e_axis ) / wsum`, `src( i, j, l )` the input
template<class Src>
__global__ void __launch_bounds__( BLOCK ) blur_axis3( SI n0, SI n1, SI n2, int axis, SI r, const double *ker, const double *wsum, Src src, double *dst ) {
    const SI flat = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( flat >= n0 * n1 * n2 )
        return;
    const SI l = flat % n2, q = flat / n2, j = q % n1, i = q / n1;
    const SI p = axis == 0 ? i : axis == 1 ? j : l, len = axis == 0 ? n0 : axis == 1 ? n1 : n2;
    const SI lo = -r > -p ? -r : -p, hi = r < len - 1 - p ? r : len - 1 - p;
    double s = 0;
    for ( SI k = lo; k <= hi; ++k )
        s += ker[ k + r ] * double( src( i + ( axis == 0 ) * k, j + ( axis == 1 ) * k, l + ( axis == 2 ) * k ) );
    dst[ flat ] = s / wsum[ p ];
}

/// a buffer of doubles `[ n0, n1, n2 ]`, C order, read as the input
struct FlatDoubles3 {
    const double *p;
    SI n1, n2;
    __device__ __forceinline__ double operator()( SI i, SI j, SI l ) const { return p[ ( i * n1 + j ) * n2 + l ]; }
};

/// the image's values as given ( doubles, strides in doubles ), read as the input of the blur
struct Base3 {
    const double *p;
    SI s0, s1, s2;
    __device__ __forceinline__ double operator()( SI i, SI j, SI l ) const { return p[ i * s0 + j * s1 + l * s2 ]; }
};

/// the input's values as doubles, contiguous ( the input is not doubles: a copy )
template<class TF,int R>
__global__ void __launch_bounds__( BLOCK ) gather_values3( SI n0, SI n1, SI n2, SI nc, Strided<TF,R> src, double *dst ) {
    const SI flat = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( flat >= n0 * n1 * n2 * nc )
        return;
    const SI c = flat % nc, q = flat / nc, l = q % n2, q2 = q / n2, j = q2 % n1, i = q2 / n1;
    const char *p = src.p + i * src.s[ 0 ] + j * src.s[ 1 ] + l * src.s[ 2 ];
    if constexpr ( R == 4 ) p += c * src.s[ 3 ];
    dst[ flat ] = double( *reinterpret_cast<const TF *>( p ) );
}

/// a 3D image ( see the header )
template<int DEG,class TFV>
struct Image3DensityHost {
    static constexpr int R = DEG == 0 ? 3 : 4;
    using Dev = gpu3d::DensImage3<DEG>;
    Dev     dev{}, base{};
    bool    possible = false;
    SI      n[ 3 ] = {};
    std::vector<double> h_knots;
    double *knots = nullptr, *own = nullptr, *buf[ 2 ] = {}, *ker = nullptr, *wsum = nullptr;
    double  cur = 0;

    template<class In>
    bool prepare( const CudaQueue &queue, auto &allocator, const In &in, const double * ) {
        auto vec = [&]( SI m ) { return static_cast<double *>( take( allocator, SI( sizeof( double ) ) * std::max<SI>( m, 1 ) ) ); };
        using TG = std::remove_const_t<typename std::decay_t<decltype( in.geom )>::TF>;
        using TK = std::remove_const_t<typename std::decay_t<decltype( in.knots )>::TF>;
        double g[ 4 ];
        double *tg = vec( 4 );
        if ( ! tg )
            return false;
        launch_kernel( queue, &gather_doubles<TG>, 1, BLOCK, 0, SI( 4 ), strided( in.geom ), tg );
        read_back( queue, g, ( const double * ) tg, 4 );
        for ( int a = 0; a < 3; ++a ) n[ a ] = SI( g[ a ] );
        const SI nk = n[ 0 ] + n[ 1 ] + n[ 2 ] + 3, np = n[ 0 ] * n[ 1 ] * n[ 2 ];
        knots = vec( nk );
        if ( ! knots )
            return false;
        launch_kernel( queue, &gather_doubles<TK>, blocks_for( nk ), BLOCK, 0, nk, strided( in.knots ), knots );
        h_knots.resize( PI( nk ) );
        read_back( queue, h_knots.data(), ( const double * ) knots, nk );
        base.nx = n[ 0 ]; base.ny = n[ 1 ]; base.nz = n[ 2 ];
        base.kx = knots; base.ky = knots + n[ 0 ] + 1; base.kz = knots + n[ 0 ] + n[ 1 ] + 2;
        // the values where they are ( doubles ), or a copy in doubles
        const auto src = strided( in.values );
        if constexpr ( std::is_same_v<TFV,double> ) {
            bool aligned = true;
            for ( int a = 0; a < R; ++a ) aligned = aligned && src.s[ a ] % SI( sizeof( double ) ) == 0;
            if ( aligned ) {
                base.v = reinterpret_cast<const double *>( src.p );
                base.s0 = src.s[ 0 ] / 8; base.s1 = src.s[ 1 ] / 8; base.s2 = src.s[ 2 ] / 8;
                if constexpr ( R == 4 ) base.s3 = src.s[ 3 ] / 8;
            }
        }
        if ( ! base.v ) {
            const SI nc = ( DEG + 1 ) * ( DEG + 1 ) * ( DEG + 1 );
            own = vec( np * nc );
            if ( ! own )
                return false;
            launch_kernel( queue, &gather_values3<TFV,R>, blocks_for( np * nc ), BLOCK, 0, n[ 0 ], n[ 1 ], n[ 2 ], nc, src, own );
            base.v = own;
            base.s0 = n[ 1 ] * n[ 2 ] * nc; base.s1 = n[ 2 ] * nc; base.s2 = nc; base.s3 = 1;
        }
        dev = base;
        // the continuation's buffers ( degree 0, when Python said the card has room )
        if constexpr ( DEG == 0 ) {
            if ( g[ 3 ] != 0 ) {
                const SI m = std::max( n[ 0 ], std::max( n[ 1 ], n[ 2 ] ) );
                buf[ 0 ] = vec( np ); buf[ 1 ] = vec( np ); ker = vec( 2 * m + 1 ); wsum = vec( m );
                if ( ! buf[ 0 ] || ! buf[ 1 ] || ! ker || ! wsum )
                    return false;
                possible = true;
            }
        }
        return true;
    }

    /// the step along axis `a` ( the mean spacing of its knots )
    double step( int a ) const {
        const SI off = a == 0 ? 0 : a == 1 ? n[ 0 ] + 1 : n[ 0 ] + n[ 1 ] + 2;
        return ( h_knots[ PI( off + n[ a ] ) ] - h_knots[ PI( off ) ] ) / double( std::max<SI>( n[ a ], 1 ) );
    }

    /// `Convolved< Image >::min_scale`: the smallest step over 4
    double min_scale( const CudaQueue & ) const { return std::min( step( 0 ), std::min( step( 1 ), step( 2 ) ) ) / 4; }

    void at( const CudaQueue &queue, double s, bool ) {
        if constexpr ( DEG == 0 ) {
            if ( ! possible || ! ( s > 0 ) ) { dev = base; cur = 0; return; }
            if ( s == cur )
                return;
            cur = s;
            const SI np = n[ 0 ] * n[ 1 ] * n[ 2 ];
            int q = 0;                                   // ( the axes blurred so far: the output of the last one is `buf[ ( q - 1 ) & 1 ]` )
            for ( int a = 0; a < 3; ++a ) {
                const double sp = s / step( a );
                if ( ! ( sp > 1e-3 ) )
                    continue;
                const SI r = std::min<SI>( SI( std::ceil( 4 * sp ) ), n[ a ] );
                launch_kernel( queue, &blur_taps, blocks_for( 2 * r + 1 ), BLOCK, 0, r, sp, ker );
                launch_kernel( queue, &blur_norms, blocks_for( n[ a ] ), BLOCK, 0, n[ a ], r, ( const double * ) ker, wsum );
                double *dst = buf[ q & 1 ];
                if ( q == 0 )
                    launch_kernel( queue, &blur_axis3<Base3>, blocks_for( np ), BLOCK, 0, n[ 0 ], n[ 1 ], n[ 2 ], a, r, ( const double * ) ker,
                                   ( const double * ) wsum, Base3{ base.v, base.s0, base.s1, base.s2 }, dst );
                else
                    launch_kernel( queue, &blur_axis3<FlatDoubles3>, blocks_for( np ), BLOCK, 0, n[ 0 ], n[ 1 ], n[ 2 ], a, r, ( const double * ) ker,
                                   ( const double * ) wsum, FlatDoubles3{ buf[ ( q - 1 ) & 1 ], n[ 1 ], n[ 2 ] }, dst );
                ++q;
            }
            dev = base;
            if ( q > 0 ) {
                dev.v = buf[ ( q - 1 ) & 1 ];
                dev.s0 = n[ 1 ] * n[ 2 ]; dev.s1 = n[ 2 ]; dev.s2 = 1;
            }
        } else
            dev = base;
    }
};

template<int DEG,class V,class K,class G> struct DensityHostOf<Image3In<DEG,V,K,G>> {
    using type = Image3DensityHost<DEG,std::remove_const_t<typename V::TF>>;
};

} // namespace sdot::gpu2d
